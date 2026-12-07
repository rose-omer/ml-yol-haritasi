# Derin Öğrenme 5.8 — Çoklu nesne takibi, metrik öğrenme ve ReID: Kalman, SORT, ReID, ByteTrack

Derin Öğrenme Türkçe · Aşama 5 · Ders 5.8 · Okuma süresi: yaklaşık 373 dk

**Bu dersin sonunda:**

- Kalman filtresini durum uzayı modelinden türetir, kazancı sonsal kovaryansın izini en küçükleyerek bulur, SORT durumunu ve Mahalanobis yasaklamasını kurarsın.
- SORT'un Kalman, Macar ve IoU maliyetini, iz yaşam döngüsünü ve MOTA, IDF1, HOTA metriklerini yazar, üçünün aynı izde nasıl ayrıştığını gösterirsin.
- Üçlü kaybı, batch-hard madenciliği, CosFace ve ArcFace marjlarını türetir, Recall@K ve mAP@R ile gömmeyi değerlendirirsin.
- ReID problemini, CMC ve mAP metriklerini, BNNeck'i ve güçlü temel çizgi reçetesini açıklar, kamera kaymasını ve yeniden sıralamayı yorumlarsın.
- DeepSORT'un görünüm ve hareket birleşimini, ByteTrack'in düşük skorlu kutularla iki aşamalı ilişkilendirmesini açıklarsın.
- BoT-SORT'un kamera hareketi telafisini, OC-SORT'un ORU, OCM ve OCR bileşenlerini açıklar, sahneye göre takipçi seçersin.
- Kendi kayıtlarında iki takipçiyi aynı tespitle karşılaştırır, eşikleri doğrulama dizisinde ayarlar, IDF1, HOTA ve kimlik değişimi tablosunu çıkarırsın.
- Kalman, SORT, MOTA, IDF1, üçlü kayıp, ArcFace, CMC, ByteTrack ilişkilendirmesi, kamera hareketi telafisi ve ORU kodlarını yazar, TrackEval ile karşılaştırırsın.

## Bu derste

- Konu 1: Kalman filtresinin türetilmesi
- Konu 2: SORT ve takip metrikleri: MOTA, IDF1, HOTA
- Konu 3: Metrik öğrenme: üçlü kayıp ve açısal marj
- Konu 4: Yeniden tanıma (ReID)
- Konu 5: DeepSORT ve ByteTrack
- Konu 6: BoT-SORT ve OC-SORT
- Konu 7: Proje: ByteTrack ve OC-SORT ile takip

## Konu 1: Kalman filtresinin türetilmesi

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 0008).** ortak Gauss (*x*₁, *x*₂) için *p*(*x*₁ | *x*₂)'nin ortalaması ve kovaryansı nedir?

**Soru 2.** Soru 2 (olasılık): `x ∼ N(μ, Σ)` ve *A* sabit matris ise *Ax* neye dağılır? Bağımsız *x* ve *w*'nin toplamı?

**Soru 3 (Ders 0001).** tr(*AB*) = tr(*BA*) ve ∂ tr(*KSK*ᵀ)/∂*K* nedir (*S* simetrik)?

### Neden gerekli

Takip (tracking) modülünün (Ders 0028-0034) her algoritması aynı soruya cevap arar: nesne bu karede nerede olacak, ve tespitlerden hangisi onun? SORT ve DeepSORT bu cevabı Kalman filtresiyle verir (SORT §3.2; DeepSORT §2.1). Filtre üç iş yapar:

- **Gürültü azaltma.** Dedektörün kutusu kareden kareye titrer. Filtre, hareket modeliyle ölçümü birleştirir ve titremeyi azaltır.
- **Tahmin.** Ölçüm yokken (örtülme, kaçan tespit) durumu ileri taşır. Tahmin, Macar eşlemesinin (Ders 0018) 1 − IoU maliyetini kurar (Ders 0029).
- **Belirsizlik.** Filtre yalnız bir konum değil, konum çevresinde bir olasılık bulutu (kovaryans) taşır. Mahalanobis kapısı (DeepSORT (1)-(2)) bu bulutla kurulur.

Kalman filtresi sihir değildir: doğrusal Gauss modelde Bayes kuralının kapalı biçimli uygulamasıdır. PML1 bu türetmeyi yapmaz; Şekil 3.9 yakınında okuru bir sonraki kitaba yollar. MML ise (6.66)-(6.67)'den sonraki notta filtrenin "Gauss koşullamadan başka bir şey yapmadığını" söyler. Bu derste türetmeyi tam yapıyoruz ve ikinci bir yoldan doğruluyoruz.

### Sezgi

Filtre iki adımı sonsuza dek tekrarlar. **Tahmin:** hareket modeliyle durumu ileri taşı; belirsizlik büyür (model kusurludur: *Q* eklenir). **Güncelleme:** ölçüm gelince tahminle ölçümü, ikisinin güvenilirliğine göre karıştır; belirsizlik küçülür.

![Kalman filtresi döngüsü: tahmin, güncelleme, gözlem yoksa güncellemeyi atla](gorsel/k1-sek-01.png)

*Şekil 1. Kalman döngüsü. Her karede tahmin çalışır. Tespit eşleştiyse güncelleme de çalışır; eşleşmediyse kesikli yol izlenir ve yalnız tahmin kalır (Bölüm 9). Ölçüm *z* bu derste kutu tespitidir.*

Karıştırma oranı kazançtır (gain) *K*. Tek boyutlu, *H* = 1 durumunda *K* = *P*⁻/(*P*⁻ + *R*): tahmin belirsizse (*P*⁻ büyük) ölçüme, ölçüm gürültülüyse (*R* büyük) tahmine güvenilir. Şekil 2 Bölüm "Elle örnek"in 1. adımını gösterir: tahmin `N(1,0; 2,05)`, ölçüm `N(1,4; 1,0)`, sonsal `N(1,2689; 0,6721)`. Sonsal, ikisinden de dardır: iki bilgi birleşince belirsizlik azalır.

![Tahmin, ölçüm ve sonsal yoğunluk: konum bileşeni](gorsel/k1-sek-02.png)

*Şekil 2. Elle örneğin 1. adımında konum bileşeni. Mavi: tahmin (ortalama 1,0; varyans 2,05). Turuncu: ölçüm olabilirliği (1,4; 1,0). Yeşil: sonsal (1,268852; 0,672131). Yatay eksen konumdur; eğrilerin yüksekliği yoğunluktur. Sonsal ortalama, kesinliklerle (varyansın tersi) ağırlıklı ortalamadır: 1/0,672131 = 1/2,05 + 1/1,0.*

Hız ölçülmez, ama ölçüm hızı da düzeltir. Neden? Tahmin kovaryansında konum ile hız ilişkilidir (*P*ₓᵥ⁻ = 1,1). Konumda +0,4 yenilik görmek, hızın da biraz yüksek olduğuna işaret eder. Filtre bunu kazancın ikinci elemanıyla uygular: *K*ᵥ = *P*ₓᵥ⁻/*S* = 0,360656. Hız bilgisi, kovaryansın köşegen dışı terimlerinden gelir.

### Matematik: adım adım

**Gösterim.** `x_t ∈ ℝ^n` durum, `z_t ∈ ℝ^m` ölçüm. `x̂_(t|t−1)` ve `P_(t|t−1)`: `z_(1:t−1)` görüldükten sonra *x*ₜ'nin ortalaması ve kovaryansı. Kısaca *x*⁻, *P*⁻. `x̂_(t|t)` ve `P_(t|t)`: *z*ₜ'yi de gördükten sonra; kısaca *x*⁺, *P*⁺. *K* kazançtır; Aşama 3 simge tablosundaki "*K* kullanılmaz" kuralı sınıf sayısı içindir, burada *K* Kalman kazancıdır (*C* sınıf sayısı olarak kalır). `N(μ, Σ)`'da ikinci terim kovaryanstır (standart sapma değil).

#### 1. Model ve varsayımlar

![Formül: x_t = F x_{t-1} + w_t,\quad w_t \sim \mathcal N(0, Q); \qquad z_t = H x_t + v_t,\quad v_t \sim \mathcal N(0, R).](gorsel/k1-form-01.png)

Varsayımlar: (i) `x_0 ∼ N(x̂_0, P_0)`; (ii) *w*ₜ, *v*ₜ ve *x*₀ karşılıklı bağımsız ve zamanda beyazdır; (iii) *F* (*n*×*n*), *H* (*m*×*n*), `Q \succeq 0`, `R \succ 0` bilinir. Sonuç: *x*ₜ Markov'dur, ve *z*ₜ, *x*ₜ verilince geçmiş ölçümlerden bağımsızdır. Bayes özyinelemesi için iki bağımsızlık gerekir:

![Formül: p(x_t \mid z_{1:t-1}) = \int p(x_t \mid x_{t-1})\,p(x_{t-1} \mid z_{1:t-1})\,dx_{t-1}, \qquad p(x_t \mid z_{1:t}) \propto p(z_t \mid x_t)\,p(x_t \mid z_{1:t-1}).](gorsel/k1-form-02.png)

Birinci denklem tahmin, ikincisi güncellemedir (Bayes kuralı, Ders 0008 Bölüm 1). Teori: `p(x_(t−1) | z_(1:t−1))` Gauss ise ikisinin de sonucu Gauss'tur. Tümevarım için *p*(*x*₀) Gauss'tur; yani bütün sonsallar Gauss'tur ve ortalama ile kovaryansı izlemek yeter.

#### 2. Tahmin adımı

Varsayım: `x_(t−1) | z_(1:t−1) ∼ N(x^(+), P^(+))`. Hedef: *x*ₜ = *Fx*ₜ₋₁ + *w*ₜ'nin dağılımı.

![Türetme kartı: 2. Tahmin adımı](gorsel/k1-tur-01.png)

*Türetme kartı: Tahmin adımı (adımlar numaralı).*

![Formül: x^- = F x^+, \qquad P^- = F P^+ F^\top + Q. \qquad \text{(SORT §3.2 ve DeepSORT §2.1'in "tahmin" adımı)}](gorsel/k1-form-03.png)

*Q* her adımda belirsizliği büyütür: `P^(−) \succeq FP^(+)F^ᵀ`. Model mükemmel (*Q* = 0) olsa bile *F* kovaryansı yayabilir (Bölüm 9).

#### 3. Güncelleme adımı: Gauss koşullamasıyla

Varsayım: `x_t | z_(1:t−1) ∼ N(x^(−), P^(−))`. Yeni ölçüm *z*ₜ = *Hx*ₜ + *v*ₜ. Bayes güncellemesi `p(x_t | z_(1:t))`'yi, *z*ₜ'ye koşullanmış dağılım olarak verir. Bunu Ders 0008'in koşullu Gauss formülüyle çözeriz.

![Türetme kartı: 3. Güncelleme adımı: Gauss koşullamasıyla](gorsel/k1-tur-02.png)

*Türetme kartı: Güncelleme adımı: Gauss koşullamasıyla (adımlar numaralı).*

![Formül: \binom{x_t}{z_t} \sim \mathcal N\!\left(\binom{x^-}{Hx^-},\ \begin{pmatrix}P^-&P^-H^\top\\HP^-&S\end{pmatrix}\right), \qquad S = HP^-H^\top + R.](gorsel/k1-form-04.png)

![Türetme kartı: 3. Güncelleme adımı: Gauss koşullamasıyla](gorsel/k1-tur-03.png)

*Türetme kartı: Güncelleme adımı: Gauss koşullamasıyla (adımlar numaralı).*

![Formül: P^+ = P^- - KSK^\top = (I - KH)P^-.](gorsel/k1-form-05.png)

Son eşitlik: (*I* − *KH*)*P*⁻ = *P*⁻ − *KHP*⁻ ve *KHP*⁻ = *P*⁻*H*ᵀ*S*⁻¹*HP*⁻. Bu üç denklem (kazanç, ortalama, kovaryans) Kalman güncellemesidir. Önemli sonuç: kovaryans güncellemesi *z*ₜ'nin *değerine* bağlı değildir. Yalnız *H*, *R*, *P*⁻ gerekir. Kovaryanslar çevrimdışı bile hesaplanabilir.

**Yenilik ve *S*.** *y* = *H*(*x*ₜ − *x*⁻) + *v*ₜ, sıfır ortalamalı ve Cov(*y*) = *HP*⁻*H*ᵀ + *R* = *S*. Yani `y ∼ N(0, S)` ve *S*, "ölçümü ne kadar şaşırtıcı bulmalıyım" ölçeğidir.

#### 4. İkinci yol: kazancı sonsal kovaryansın izini en küçükleyerek bulmak

Bölüm 3 Gauss varsayımına dayandı. Şimdi yalnız ilk iki momenti (ortalama, kovaryans) bildiğimizi ve doğrusal, yansız bir güncelleme aradığımızı varsayalım: *x*⁺ = *x*⁻ + *K*(*z*ₜ − *Hx*⁻), *K* herhangi bir *n*×*m* matris. Bu aynı sonuca götürür.

![Türetme kartı: 4. İkinci yol: kazancı sonsal kovaryansın izini en küçükleyerek bulmak](gorsel/k1-tur-04.png)

*Türetme kartı: İkinci yol: kazancı sonsal kovaryansın izini en küçükleyerek bulmak (adımlar numaralı).*

**İki yolun bağı.** Gauss'ta koşullu ortalama, ortalama kare hatayı en küçükleyen kestiricidir (Bölüm 3). Gauss olmayan gürültüde, doğrusal kestiriciler arasında aynı `K^(⋆)` en iyidir (BLUE); ama koşullu ortalamanın kendisi doğrusal olmayabilir. Kalman filtresi Gauss'ta bütün kestiriciler arasında, Gauss olmayanda doğrusal kestiriciler arasında en iyidir.

#### 5. Joseph biçimi ve sayısal kararlılık

*P*⁺ = (*I* − *KH*)*P*⁻ yalnız `K = K^(⋆)` iken geçerlidir (Bölüm 3, adım 5'te *KS* = *P*⁻*H*ᵀ kullandık). Bölüm 4, adım 2'deki Joseph biçimi her *K* için doğrudur:

![Formül: P^+ = (I-KH)P^-(I-KH)^\top + KRK^\top.](gorsel/k1-form-06.png)

Üç fark:

- **Kasıtlı en iyi olmayan *K*.** Kazancı elle küçültür ya da kırparsan basit biçim yanlış kovaryans verir; Joseph doğru verir (kod, Bölüm 3: `K = 0,5K^(⋆)`'da izler 12,5846 Joseph, 14,3065 basit; 2 milyon örnekli ölçüm 12,5815).
- **Pozitif yarı tanımlılık.** Joseph biçimi iki PSD terimin toplamıdır: `(I−KH)P^(−)(I−KH)^ᵀ \succeq 0` ve `KRK^ᵀ \succeq 0`. Yuvarlama hatası olsa bile toplam büyük ölçüde PSD kalır. Basit biçim çıkarmadır (*P*⁻ − …); *P*⁻'nin kötü koşullu olduğu ve *R*'nin çok küçük olduğu durumda büyük sayılar birbirini götürür ve sonuç negatif özdeğerli çıkabilir.
- **Maliyet.** Joseph biçimi birkaç matris çarpımı daha ister. SORT'un 7 boyutunda önemsizdir.

Kodun 4. bölümü float32'de ölçer: koşul sayısı 10⁸ olan *P* ve *R* = 10⁻⁶ ile 300 denemede basit biçim 51, Joseph 24 kez negatif özdeğerli *P* üretti. Yani Joseph yardım eder ama tam çare değildir. Koşul sayısı 10⁶'da fark 1'e 0'dır. Asimetri iki biçimde de ∼ 10⁻⁶ kalır; her adımda *P* ← (*P* + *P*ᵀ)/2 yap ya da kare kök (UD, Cholesky) biçimine geç. Float64 kullanmak çoğu zaman yeter.

#### 6. Yenilik, Mahalanobis uzaklığı ve kapı (gating)

Bölüm 3'te `y ∼ N(0, S)` bulduk. *S* = *LL*ᵀ (Cholesky) olsun. *ỹ* = *L*⁻¹*y* için Cov(*ỹ*) = *L*⁻¹*SL*⁻ᵀ = *I*: *ỹ*, *m* bağımsız standart normaldir. Bu durumda

![Formül: d^2 = y^\top S^{-1} y = \tilde y^\top\tilde y = \sum_{i=1}^{m}\tilde y_i^2 \sim \chi^2_m.](gorsel/k1-form-07.png)

DeepSORT bu miktarı (kareli) Mahalanobis uzaklığı olarak kullanır: *d*⁽¹⁾(*i*, *j*) = (*d*ⱼ − *y*ᵢ)ᵀ*S*ᵢ⁻¹(*d*ⱼ − *y*ᵢ) (DeepSORT (1)); tespit *j*, iz *i*'nin tahmin dağılımının *χ*ₘ² %95 aralığındaysa kabul edilir: `b^((1))_(i,j) = 𝟙[d^((1))(i,j) ≤ t^((1))]` (DeepSORT (2)). Ölçüm 4 boyutlu olduğundan eşik *t*⁽¹⁾ = 9,4877'dir (DeepSORT §2.2). Doğrulama: *χ*₄²'ün %95 noktası; kodun 8. bölümü 9,4877 verir. Serbestlik derecesi önemlidir:

![Tablo](gorsel/k1-tab-01.png)

Kapı neden gereklidir? Macar eşlemesi (Ders 0018) tüm iz-tespit çiftlerini atar; mesafesi çok büyük çiftleri yasaklamak (büyük sabit *M* maliyeti) yanlış eşleşmeyi önler. Kapı *S*'e göre ölçeklendiği için belirsizlik büyüdükçe kapı da büyür (Bölüm 9). Ölçülen sonuç: 7 boyutlu SORT modelinde, kendi modelinden üretilmiş 22 000 ölçümde ortalama *d*² = 3,992 (kuram: *m* = 4) ve kapı içi oranı 0,9524 (kuram 0,95). Ortalama *d*²'yi izlemek (NIS) *Q* ve *R* ayarında tanı aracıdır: *m*'den belirgin büyükse model fazla güvenli, küçükse fazla temkinlidir.

#### 7. Görüntüde sabit hız modeli: SORT durumu

SORT her hedefi 7 boyutlu durumla gösterir (SORT §3.2):

![Formül: x = [u,\ v,\ s,\ r,\ \dot u,\ \dot v,\ \dot s]^\top.](gorsel/k1-form-08.png)

*u*, *v* kutu merkezi, *s* alan, *r* en-boy oranı; *r* sabit kabul edilir, bu yüzden *r*'nin hızı yoktur (makale: "aspect ratio is considered to be constant"). Bu derste *u*, *v* yerine *x*, *y* yazıyoruz (müfredat gösterimi). Model doğrusal ve hız sabittir: kareler arası Δ*t* = 1 için

![Formül: F = I_7 + e_1e_5^\top + e_2e_6^\top + e_3e_7^\top,\qquad H = \begin{pmatrix}I_4 & 0\end{pmatrix}\ (4\times7).](gorsel/k1-form-09.png)

*F*, birim matrise üç kayma terimi ekler: *F*₁₅ = *F*₂₆ = *F*₃₇ = 1. *r*'nin (4. satır) hızı olmadığından satırı yalnız kendini taşır.

Yani *x*ₜ = *x*ₜ₋₁ + *ẋ*ₜ₋₁, *y*ₜ = *y*ₜ₋₁ + *ẏ*ₜ₋₁, *s*ₜ = *s*ₜ₋₁ + *ṡ*ₜ₋₁, *r*ₜ = *r*ₜ₋₁ ve hızlar sabit. Ölçüm, kutudan gelir: köşe kutusu (*x*₁, *y*₁, *x*₂, *y*₂), *w* = *x*₂ − *x*₁, *h* = *y*₂ − *y*₁ için

![Formül: z = [x_c,\ y_c,\ s,\ r]^\top,\quad x_c = x_1 + w/2,\ y_c = y_1 + h/2,\ s = wh,\ r = w/h.](gorsel/k1-form-10.png)

Geri dönüşüm: *w* = √(*sr*), *h* = *s*/*w*. Kodun 5. bölümünde (100, 200, 140, 300) kutusu *z* = (120, 250, 4000, 0,4) olur ve geri dönüşümde fark 0'dır.

**Matrisler.** Makale *Q*, *R*, *P*₀'ın sayısal değerlerini vermez; eğitim bölmesinde "ayarlandığını" söyler (SORT §4). Aşağıdaki değerler SORT'un yayımlanmış açık kodundaki yaygın uygulama değerleridir ve bu derste "ders seçimi" olarak kullanılır: *R* = diag(1, 1, 10, 10) (ölçüm gürültüsü, alan ve oran için 10 kat daha büyük); *Q* = diag(1, 1, 1, 1, 0,01, 0,01, 0,0001) (hızlar çok yavaş değişir); *P*₀ = diag(10, 10, 10, 10, 10⁴, 10⁴, 10⁴) (hız hiç bilinmez: çok büyük belirsizlik). Küçük değerli *Q* hız satırında, filtreyi "hız neredeyse sabit" diye yapılandırır.

Kodda ölçülen: kutu (100, 200, 140, 300) iken ilk güncellemeden sonra kutu (3, 2) piksel kayıyor; tek güncellemeden sonra hız *ẋ* = 2,9964, *ẏ* = 1,9976, *ṡ* = 0. *P*₀'daki hız belirsizliği (10⁴) bu yüzden tek ölçümde hızı neredeyse tam öğrenmeye izin verir (`K_(ẋ,x) = 0,9988`). DeepSORT'un durumu farklıdır: (*u*, *v*, *γ*, *h*) ve dört hız, 8 boyut; *γ* en-boy oranı, *h* yükseklik (DeepSORT §2.1). BoT-SORT (*x*, *y*, *w*, *h*) kullanır (Ders 0033).

#### 8. *Q* ve *R*'nin seçimi ve etkisi

Kazanç *Q*/*R* oranına bağlıdır. Skaler rastgele yürüyüşte (*F* = *H* = 1) durağan durum çıkar. *P*⁺ = (1 − *K*)*P*⁻ ve *K* = *P*⁻/(*P*⁻ + *R*) birleşince *P*⁺ = *P*⁻*R*/(*P*⁻ + *R*). Tahmin adımı *P*ₛₒₙᵣₐₖᵢ⁻ = *P*⁺ + *Q*. Durağanlıkta *P*⁻ = *P*⁻*R*/(*P*⁻ + *R*) + *Q*, yani

![Formül: P^{-2} - QP^- - QR = 0 \;\Rightarrow\; P^- = \frac{Q + \sqrt{Q^2 + 4QR}}{2},\qquad K = \frac{P^-}{P^-+R}.](gorsel/k1-form-11.png)

- *Q* = *R* = 1: *P*⁻ = (1 + √5)/2 = 1,618034 (altın oran), *K* = 0,618034. Kod aynı yineleme sonucunu verir.
- *Q* ≪ *R* (*Q*/*R* = 0,01): *K* = 0,095125 ≈ √(*Q*/*R*) = 0,1. Filtre ölçüme az güvenir; ağır yumuşatır, gecikir.
- *Q* ≫ *R* (*Q*/*R* = 100): *K* = 0,990195 → 1. Filtre ölçümü neredeyse olduğu gibi alır: yumuşatma yok.

Sabit hız modelinde (konum-hız) durağan kazanç Riccati yinelemesiyle çıkar. Kodun 7. bölümünde *q*/*σ*² (*q*: ivme ölçeği, *R* = *σ*²*I*, *σ* = 2 piksel) 10⁻⁶'dan 10³'e taranır; 30 tohumla konum RMSE'si:

![Tablo](gorsel/k1-tab-02.png)

Okuma: ham ölçüm RMSE'si 2√2 = 2,828. Çok küçük *q* filtreyi modele hapseder (RMSE 23): model "tam sabit hız" der ve ölçümleri yok sayar; yörüngenin gerçek eğrisini izleyemez. Çok büyük *q* ham ölçüme dönüştürür (2,805). Ortada bir en iyi var: *q*/*σ*² = 10⁻²; uyumlu yörüngenin gerçek oranı 0,0125 idi. Bu yüzden *Q* fiziksel bir ivme belirsizliği olarak seçilir, *R* dedektörün piksel hatasından gelir.

#### 9. Gözlem kaçınca: yalnız tahmin

Eşleşen tespit yoksa güncelleme atlanır. Bayes dilinde: koşullanacak yeni ölçüm yoktur, sonsal = tahmin: *x*⁺ = *x*⁻, *P*⁺ = *P*⁻. Bir sonraki karede tekrar tahmin gelir ve belirsizlik büyümeye devam eder. *k* adım üst üste gözlemsiz kalırsa

![Formül: P_{t+k} = F^kP_t(F^k)^\top + \sum_{j=0}^{k-1}F^jQ(F^j)^\top.](gorsel/k1-form-12.png)

1B sabit hızda `F^k = [1 k; 0 1]`. *Q* = 0 ise konum varyansı *P*ₓₓ + 2*kP*ₓᵥ + *k*²*P*ᵥᵥ. Hız belirsizliği *P*ᵥᵥ konuma *k*² ile taşar: standart sapma yaklaşık *k* *σ*ᵥ ile doğrusal büyür. *Q* buna ek terimler katar. Kodun 9. bölümünde 10 adımda *P*ₓₓ = 112,0000 ve formül 2 + 2·10·0,5 + 100·1 = 112 çıkar.

Şekil 5 ölçüm: gözlem kareleri 100-119'da kesilir. Konum standart sapması 1,227'den 14,969'a büyür (12,2 kat), kapının *x*-yarıçapı 7,23'ten 46,52 piksele çıkar. Gözlem kare 120'de dönünce, tek güncellemede standart sapma 1,984'e iner. Sonuç: örtülme uzadıkça kapı genişler; başka bir nesnenin tespiti kapıya girebilir ve kimlik karışır (ID switch, Ders 0029). Bu yüzden SORT *T*ₗₒₛₜ (maksimum yaş) sınırı koyar ve kaybolan izi siler (SORT §3.4; DeepSORT *A*ₘₐₓ, §2.1).

### Elle örnek

1B sabit hız modeli. Durum *x* = (*p*, *v*)ᵀ (konum, hız). Δ*t* = 1.

![Formül: F = \begin{pmatrix}1&1\\0&1\end{pmatrix},\quad H = \begin{pmatrix}1&0\end{pmatrix},\quad Q = \begin{pmatrix}0{,}05&0{,}10\\0{,}10&0{,}20\end{pmatrix},\quad R = 1.](gorsel/k1-form-13.png)

*Q*, *q* = 0,2 ile beyaz ivme gürültüsüdür: `q[1/4 1/2; 1/2 1]`. Başlangıç: *x*₀ = (0, 1)ᵀ, *P*₀ = *I*. Ölçümler *z*₁ = 1,4, *z*₂ = 2,3.

#### Adım 1: tahmin

- *x*⁻ = *Fx*₀ = (0 + 1, 1)ᵀ = (1; 1)ᵀ.
- `FP_0F^ᵀ = FF^ᵀ = [2 1; 1 1]`. `P^(−) = FF^ᵀ + Q = [2,05 1,10; 1,10 1,20]`.

#### Adım 1: güncelleme

- Yenilik: *y* = *z*₁ − *Hx*⁻ = 1,4 − 1 = 0,4.
- *S* = *HP*⁻*H*ᵀ + *R* = 2,05 + 1 = 3,05.
- *K* = *P*⁻*H*ᵀ/*S* = (2,05; 1,10)ᵀ/3,05 = (0,672131; 0,360656)ᵀ.
- *x*⁺ = *x*⁻ + *Ky* = (1 + 0,672131·0,4; 1 + 0,360656·0,4) = (1,268852; 1,144262).
- *P*⁺ = *P*⁻ − *KSK*ᵀ = (*I* − *KH*)*P*⁻: *P*ₚₚ⁺ = 2,05 − 2,05²/3,05 = 0,672131; *P*ₚᵥ⁺ = 1,10 − 2,05·1,10/3,05 = 0,360656; *P*ᵥᵥ⁺ = 1,20 − 1,10²/3,05 = 0,803279.
- Joseph ile denetim: `I − KH = [0,327869 0; −0,360656 1]`. `(I−KH)P^(−)(I−KH)^ᵀ = [0,220371 0,118248; 0,118248 0,673206]`; `KRK^ᵀ = [0,451760 0,242408; 0,242408 0,130073]`. Toplam: `[0,672131 0,360656; 0,360656 0,803279]`: basit biçimle aynı (`K = K^(⋆)` olduğu için).
- Mahalanobis: *d*² = *y*²/*S* = 0,16/3,05 = 0,052459; kapı eşiği 9,4877'nin çok altında (Bölüm 6).

Ölçüm konumu 0,4 yukarı çekti: hız tahmini 1'den 1,144'e çıktı, çünkü *P*ₚᵥ⁻ > 0. Konum belirsizliği 2,05'ten 0,672'e indi.

#### Adım 2: tahmin ve güncelleme

- *x*⁻ = *Fx*⁺ = (1,268852 + 1,144262; 1,144262) = (2,413115; 1,144262).
- `FP^(+) = [1,032787 1,163934; 0,360656 0,803279]`; `FP^(+)F^ᵀ = [2,196721 1,163934; 1,163934 0,803279]`. `P^(−) = FP^(+)F^ᵀ + Q = [2,246721 1,263934; 1,263934 1,003279]`.
- *y* = 2,3 − 2,413115 = −0,113115; *S* = 2,246721 + 1 = 3,246721.
- *K* = (2,246721; 1,263934)ᵀ/3,246721 = (0,691997; 0,389296)ᵀ.
- *x*⁺ = (2,413115 − 0,691997·0,113115; 1,144262 − 0,389296·0,113115) = (2,334840; 1,100227).
- `P^(+) = [0,691997 0,389296; 0,389296 0,511235]`. Konum varyansı ve kazanç artık yakın: *K*ₚ 0,6721'den 0,6920'ye geldi; filtre durağan değere yaklaşıyor.
- *d*² = 0,113115²/3,246721 = 0,003941.

#### Adım 3: gözlem yok

- *x*⁻ = (2,334840 + 1,100227; 1,100227) = (3,435067; 1,100227); *x*⁺ = *x*⁻.
- `P^(−) = FP^(+)F^ᵀ + Q = [2,031823 1,000530; 1,000530 0,711235]`; *P*⁺ = *P*⁻.
- Konum standart sapması √(0,691997) = 0,8319'dan √(2,031823) = 1,4254'e çıktı: bir kare gözlemsiz kalmak belirsizliği 1,7 kat büyüttü.

Gauss koşullama ile (Bölüm 3) aynı hesap, aynı sayıları verir: kodda 1. adım için fark 1,1×10⁻¹⁶.

### Kod: sıfırdan ve doğrulama

Dosya: `asama-5/kod/0028_kalman_filtresi.py`. Çalıştırma: `asama-5\.venv-gpu\Scripts\python.exe -X utf8 asama-5\kod\0028_kalman_filtresi.py > asama-5\kod\cikti\0028_cikti.txt`. Yalnız CPU (NumPy, SciPy'nin yalnız `chi2.ppf`'i, Matplotlib), birkaç saniye. GPU kullanılmaz. Tohum sabit; dış veri yok. Filtre çekirdeği iki fonksiyondur:

```
def tahmin(x, P, F, Q):
    """x- = F x ; P- = F P F^T + Q."""
    return F @ x, F @ P @ F.T + Q


def guncelle(x, P, z, H, R, joseph=True, K=None):
    """Yenilik y = z - H x; S = H P H^T + R; K = P H^T S^-1; x+ = x + K y.
    joseph=True: P+ = (I-KH) P (I-KH)^T + K R K^T; False: P+ = (I-KH) P.
    K verilirse (en iyi olmayan kazanç) o kullanılır."""
    y = z - H @ x
    S = H @ P @ H.T + R
    if K is None:
        K = P @ H.T @ np.linalg.inv(S)
    I = np.eye(len(x), dtype=P.dtype)
    xn = x + K @ y
    if joseph:
        A = I - K @ H
        Pn = A @ P @ A.T + K @ R @ K.T
    else:
        Pn = (I - K @ H) @ P
    return xn, Pn, y, S, K
```

Gauss koşullama yolu (Bölüm 3'ün ikinci hesabı):

```
def kosullama(x_on, P_on, z, H, R):
    """Ortak Gauss (x, z): mu = (x-, H x-), Sigma = [[P, P H^T],[H P, S]].
    Ders 0008: mu_1|2 = mu_1 + S12 S22^-1 (z - mu_2); S_1|2 = S11 - S12 S22^-1 S21."""
    mu2 = H @ x_on
    S11, S12 = P_on, P_on @ H.T
    S22 = H @ P_on @ H.T + R
    mu = x_on + S12 @ np.linalg.solve(S22, z - mu2)
    Sg = S11 - S12 @ np.linalg.solve(S22, S12.T)
    return mu, Sg
```

SORT kutu dönüşümü:

```
def kutu_to_z(b):
    """b = (x1, y1, x2, y2) -> z = (x, y, s, r); s = w*h, r = w/h."""
    w, h = b[2] - b[0], b[3] - b[1]
    return np.array([b[0] + w / 2, b[1] + h / 2, w * h, w / h])


def x_to_kutu(x):
    w = np.sqrt(x[2] * x[3]); h = x[2] / w
    return np.array([x[0] - w / 2, x[1] - h / 2, x[0] + w / 2, x[1] + h / 2])
```

**Bölümler.**

1. Elle örnek: iki adım ve gözlemsiz üçüncü adım; her ara sayı, basit ve Joseph biçimi, Joseph parçaları.
2. Gauss koşullama: 1B örnek ve 1000 rastgele 7B durum / 4B ölçüm.
3. İz en küçükleme: `K^(⋆)`'da gradyan, analitik ve sayısal gradyan, 2000 rastgele *K*, `tr[(K−K^(⋆))S(K−K^(⋆))^ᵀ]` formülü; `K = 0,5K^(⋆)` ile 2 milyon örnekli Monte Carlo.
4. Joseph ve float32 kararlılığı: koşul sayısı 10⁶ ve 10⁸.
5. SORT durumu: *F*, *H*, *Q*, *R*, *P*₀; kutu dönüşümü; bir güncellemede hız; negatif alan uyarısı.
6. Gürültülü 2B yörünge: ham ve filtreli RMSE (50 tohum); uyumlu ve manevralı yörünge.
7. *Q*/*R* taraması: RMSE, durağan kazanç (Riccati), skaler kapalı biçim.
8. Mahalanobis kapısı: ki-kare eşikleri, 22 000 ölçümde kapsama, yenilik büyüklüğüne göre karar.
9. Gözlem kaçınca: belirsizlik, kapı yarıçapı, gerçek hata; *F*ᵏ formülü.

**Gerçek çıktı** (`kod/cikti/0028_cikti.txt`, birebir):

```
=== 1. Elle örnek: 1B sabit hız, iki adım ===
F = [[1.0, 1.0], [0.0, 1.0]]  H = [[1.0, 0.0]]  Q = [[0.05, 0.1], [0.1, 0.2]]  R = [[1.0]]
x0 = [0. 1.]  P0 = [[1.0, 0.0], [0.0, 1.0]]
-- adım 1: z = 1.4
   x-  = [1. 1.]
   P-  = [[2.05, 1.1], [1.1, 1.2]]
   y   = [0.4]   S = [[3.05]]
   K   = [0.672131 0.360656]
   x+  = [1.268852 1.144262]
   P+ (basit)  = [[0.6721311475409836, 0.3606557377049181], [0.3606557377049181, 0.80327868852459]]
   P+ (Joseph) = [[0.6721311475409836, 0.3606557377049181], [0.3606557377049181, 0.80327868852459]]
   |basit - Joseph| = 0.0
   Joseph parçaları: I-KH = [[0.3278688524590164, 0.0], [-0.3606557377049181, 1.0]]
     (I-KH) P- (I-KH)^T = [[0.22037086804622413, 0.11824778285407153], [0.11824778285407152, 0.6732061273851113]]
     K R K^T            = [[0.45176027949475944, 0.24240795485084657], [0.24240795485084657, 0.13007256113947868]]
   d^2 (Mahalanobis) = 0.0524590163934426
-- adım 2: z = 2.3
   x-  = [2.413115 1.144262]
   P-  = [[2.2467213114754094, 1.263934426229508], [1.263934426229508, 1.00327868852459]]
   y   = [-0.113115]   S = [[3.2467213114754094]]
   K   = [0.691997 0.389296]
   x+  = [2.33484  1.100227]
   P+ (basit)  = [[0.6919969704620044, 0.3892956324160564], [0.38929563241605647, 0.5112345367331479]]
   P+ (Joseph) = [[0.6919969704620045, 0.38929563241605647], [0.3892956324160565, 0.5112345367331479]]
   |basit - Joseph| = 1.1102230246251565e-16
   d^2 (Mahalanobis) = 0.003940882621957555
-- adım 3: gözlem yok, yalnız tahmin (x+ = x-, P+ = P-)
   x-  = [3.435067 1.100227]
   P-  = [[2.031822772027265, 1.0005301691492043], [1.0005301691492043, 0.7112345367331478]]
   konum sd: adım 2 sonu 0.8319 -> adım 3 tahmini 1.4254

=== 2. Gauss koşullamasıyla aynı sonuç ===
1B örnek, adım 1: Kalman x+ = [1.268852 1.144262]  koşullama = [1.268852 1.144262]
                  Kalman P+ = [[0.6721311475409836, 0.3606557377049181], [0.3606557377049181, 0.80327868852459]]
                  koşullama = [[0.6721311475409837, 0.3606557377049181], [0.3606557377049181, 0.80327868852459]]
                  en büyük fark = 1.11e-16
1000 rastgele 7B durum / 4B ölçüm, en büyük göreli fark: 2.32e-15

=== 3. Kazancın izi en küçükleyişi ===
tr P(K*)           = 10.862707
|grad tr P| (K*)   = 1.78e-15
sayısal gradyan (K*): 0.00e+00
analitik gradyan - sayısal gradyan (rastgele K'da): 1.75e-08
2000 rastgele K: iz farkı < 0 olan sayısı = 0
tr P(K) - tr P(K*) = tr[(K-K*) S (K-K*)^T] formülü, en büyük göreli sapma: 2.53e-10
K = 0,5 K*, 2000000 örnek: Joseph ile ampirik farkı = 0.0052
                      basit (I-KH)P ile ampirik farkı = 1.0757
                      tr: ampirik 12.5815, Joseph 12.5846, basit 14.3065, en iyi K* 10.8627

=== 4. Joseph biçimi ve sayısal kararlılık (float32) ===
float32, P0 koşul sayısı 1e+06, R = 1e-6, 50 güncelleme, 300 deneme:
  basit biçim  : negatif özdeğerli P sayısı = 1, en büyük asimetri = 1.42e-06
  Joseph biçimi: negatif özdeğerli P sayısı = 0, en büyük asimetri = 1.51e-06
float32, P0 koşul sayısı 1e+08, R = 1e-6, 50 güncelleme, 300 deneme:
  basit biçim  : negatif özdeğerli P sayısı = 51, en büyük asimetri = 3.27e-06
  Joseph biçimi: negatif özdeğerli P sayısı = 24, en büyük asimetri = 2.03e-06

=== 5. SORT durumu: (x, y, s, r, vx, vy, vs) ===
F (7x7) birim + üç kayma terimi: F[0,4] = F[1,5] = F[2,6] = 1
H = [I4 | 0]; R = diag [ 1.  1. 10. 10.]
Q = diag [1.     1.     1.     1.     0.01   0.01   0.0001]
P0 = diag [   10.    10.    10.    10. 10000. 10000. 10000.]
kutu [100. 200. 140. 300.] -> z = [ 120.   250.  4000.     0.4] (s = 40*100 = 4000, r = 0,4)
z -> kutu geri dönüşüm farkı: 0.00e+00
1. güncelleme sonrası hız (vx, vy, vs) = [2.996404 1.997603 0.      ]  (gerçek kayma (3, 2, 0))
kazanç K[4,0] (vx <- x yeniliği) = 0.9988 ; K[0,0] = 0.9999
sonraki kutu tahmini: [105.996105 203.997403 145.996105 303.997403]
uyarı: s = 100, vs = -150 ise tahmin s = -50 < 0 (kök alınamaz)

=== 6. Gürültülü 2B yörünge: filtreli ve filtresiz RMSE ===
uyumlu  : ham ölçüm RMSE = 2.833, filtreli RMSE = 1.768 (ortalama, 50 tohum); oran 0.624
manevra : ham ölçüm RMSE = 2.807, filtreli RMSE = 1.678 (ortalama, 50 tohum); oran 0.598
kuram: ham RMSE = sigma*sqrt(2) = 2.828

=== 7. Q/R oranı taraması ===
q/sigma^2      RMSE(uyumlu)  RMSE(manevra)  K_konum  K_hiz
  1.00e-06       23.033         30.225    0.0437   0.0010
  3.16e-06       16.372         24.021    0.0579   0.0017
  1.00e-05       11.280         17.102    0.0764   0.0030
  3.16e-05        7.633         11.177    0.1006   0.0053
  1.00e-04        5.115          6.871    0.1319   0.0093
  3.16e-04        3.454          4.109    0.1718   0.0162
  1.00e-03        2.440          2.552    0.2222   0.0279
  3.16e-03        1.921          1.852    0.2846   0.0476
  1.00e-02        1.758          1.685    0.3600   0.0800
  3.16e-02        1.804          1.764    0.4480   0.1321
  1.00e-01        1.944          1.929    0.5462   0.2130
  3.16e-01        2.120          2.119    0.6495   0.3329
  1.00e+00        2.301          2.308    0.7500   0.5000
  3.16e+00        2.468          2.479    0.8383   0.7150
  1.00e+01        2.603          2.617    0.9068   0.9653
  3.16e+01        2.700          2.715    0.9526   1.2241
  1.00e+02        2.759          2.775    0.9787   1.4590
  3.16e+02        2.791          2.805    0.9914   1.6467
  1.00e+03        2.805          2.819    0.9968   1.7811
en iyi oran: uyumlu 1.00e-02 (gerçek q/sigma^2 = 1.25e-02); manevra 1.00e-02
ham ölçüm RMSE = 2.828
skaler Q = 1, R = 1: yineleme P- = 1.618034, kapalı biçim 1.618034; K = 0.618034; sqrt(Q/R) = 1.0000
skaler Q = 0.01, R = 1: yineleme P- = 0.105125, kapalı biçim 0.105125; K = 0.095125; sqrt(Q/R) = 0.1000
skaler Q = 100, R = 1: yineleme P- = 100.990195, kapalı biçim 100.990195; K = 0.990195; sqrt(Q/R) = 10.0000

=== 8. Mahalanobis kapısı ve ki-kare eşiği ===
ki-kare ters CDF(0,95; sd = 1) = 3.8415
ki-kare ters CDF(0,95; sd = 2) = 5.9915
ki-kare ters CDF(0,95; sd = 3) = 7.8147
ki-kare ters CDF(0,95; sd = 4) = 9.4877
ki-kare ters CDF(0,95; sd = 7) = 14.0671
DeepSORT eşiği (makale): 9,4877; hesaplanan: 9.4877
7B SORT modeli, 22000 ölçüm: ortalama d^2 = 3.992 (kuram 4), kapı içi oranı = 0.9524 (kuram 0,95)
10 sabit gözlemden sonra tahmin: S köşegeni = [ 3.013969  3.013969 16.176689 13.707841]
  x yeniliği  0 piksel: d^2 =   0.000 -> kapı içi
  x yeniliği  2 piksel: d^2 =   1.327 -> kapı içi
  x yeniliği  5 piksel: d^2 =   8.295 -> kapı içi
  x yeniliği 10 piksel: d^2 =  33.179 -> yasak
  x yeniliği 20 piksel: d^2 = 132.715 -> yasak

=== 9. Gözlem kaçınca: yalnız tahmin ===
kare 99 (son gözlemden önce): sd_x = 1.227, kapı yarıçapı (x ekseni) = 7.23 piksel
kare 100: sd_x =   1.553, kapı yarıçapı =    7.80, gerçek hata =    3.72
kare 105: sd_x =   4.011, kapı yarıçapı =   13.80, gerçek hata =    5.90
kare 110: sd_x =   7.359, kapı yarıçapı =   23.49, gerçek hata =    8.86
kare 115: sd_x =  11.363, kapı yarıçapı =   35.54, gerçek hata =   10.04
kare 119: sd_x =  14.969, kapı yarıçapı =   46.52, gerçek hata =   10.78
kare 120: sd_x =   1.984, kapı yarıçapı =    8.68, gerçek hata =    3.85
kare 121: sd_x =   1.474, kapı yarıçapı =    7.65, gerçek hata =    0.79
kare 125: sd_x =   1.285, kapı yarıçapı =    7.32, gerçek hata =    1.22
gözlem 20 kare kesilince sd_x 12.2 kat büyüdü (1.227 -> 14.969)
kapı yarıçapı gözlem döndükten 3 kare sonra: 7.32 piksel
Q = 0, 10 adım yalnız tahmin: P_xx = 112.0000, formül Pxx + 2k Pxv + k^2 Pvv = 112.0000
PNG: 0028_yorunge.png, 0028_qr_tarama.png, 0028_gozlem_kacirma.png
```

**Çıktıyı oku.**

- **1. bölüm:** elle hesaptaki her sayı çıkar. Basit ve Joseph biçimi 1. adımda birebir aynı (`K = K^(⋆)`); 2. adımda fark 1,1×10⁻¹⁶. Adım 3'te konum standart sapması 0,8319'dan 1,4254'e çıkar.
- **2. bölüm:** Kalman güncellemesi ile Gauss koşullama aynı sonucu verir: 1B örnekte fark 1,11×10⁻¹⁶; 1000 rastgele 7B/4B durumda en büyük göreli fark 2,3×10⁻¹⁵.
- **3. bölüm:** `K^(⋆)`'da gradyan 1,8×10⁻¹⁵ (sıfır); analitik ve sayısal gradyan 1,75×10⁻⁸ fark eder (merkezi fark, *ε* = 10⁻⁶). 2000 rastgele *K*'dan hiçbirinde iz `trP^(+)(K^(⋆))`'nın altına inmez (0 kez). İz farkı formülü 2,5×10⁻¹⁰ göreli sapmayla tutar. Monte Carlo: `K = 0,5K^(⋆)` ile ampirik kovaryans Joseph'e 0,0052 ile uyar; basit (*I* − *KH*)*P*'ye 1,0757 uzak. İzler: ampirik 12,5815, Joseph 12,5846, basit 14,3065, en iyi `K^(⋆)` 10,8627. Basit biçim yalnız kovaryansı yanlış bildirmekle kalmaz, *K* en iyi değilken hatayı *fazla* bildirir.
- **4. bölüm:** float32, koşul sayısı 10⁶: basit 1, Joseph 0 negatif özdeğerli *P* (300 denemede). Koşul sayısı 10⁸: basit 51, Joseph 24. Asimetri iki biçimde de ∼ 10⁻⁶. Joseph bir iyileştirmedir, tam garanti değil.
- **5. bölüm:** kutu (100, 200, 140, 300) → *z* = (120, 250, 4000, 0,4) ve geri dönüş farkı 0. (3, 2) kaymada ilk güncellemeden sonra hız (2,996; 1,998; 0). *s* = 100, *ṡ* = −150 ise *s* tahmini −50: kök alınamaz (Hata 4).
- **6. bölüm:** uyumlu yörüngede ham RMSE 2,833 (kuram 2,828), filtreli 1,768: oran 0,624. Manevralı yörüngede 2,807 ve 1,678: oran 0,598. *q* = 0,05 iki durumda da fiilen iyi bir seçimdir.
- **7. bölüm:** en iyi *q*/*σ*² = 10⁻² iki yörüngede de. Uçlarda RMSE 23,03 ve 2,805. Skalerde yineleme ve kapalı biçim aynı (*K* = 0,618034, 0,095125, 0,990195).
- **8. bölüm:** ki-kare %95 noktası *m* = 4 için 9,4877; makale ile aynı. 22 000 ölçümde ortalama *d*² = 3,992, kapı içi oranı 0,9524. 10 gözlemden sonra *S* köşegeni (3,01; 3,01; 16,18; 13,71): 5 piksellik *x* yeniliği *d*² = 8,295 ile içeride, 10 piksel 33,18 ile yasak.
- **9. bölüm:** 20 gözlemsiz karede *σ*ₓ 12,2 kat (1,227 → 14,969), kapı yarıçapı 7,23 → 46,52 piksel. Gerçek hata 10,78 piksel: *σ*ₓ (14,97) ile aynı mertebede. Gözlem dönünce kare 120'de *σ*ₓ = 1,984; kare 125'te 1,285. *Q* = 0, 10 adım: *P*ₓₓ = 112 formülle aynı.

![Gürültülü 2B yörünge, ölçüm, gerçek ve filtreli iz](gorsel/k1-sek-03.png)

*Şekil 3. Tek tohumda (1000) ölçüm (gri nokta), gerçek yörünge (mavi) ve Kalman izi (turuncu). Solda model gerçeğe uyumlu (RMSE 2,83 → 1,77 ortalaması); sağda gerçek yörünge sinüsle eğrilir ve sabit hız modeli yalnız yaklaşıktır, yine de *q* yeterince büyük olduğundan filtre izi takip eder.*

![Q/R oranı taraması: RMSE ve durağan kazanç](gorsel/k1-sek-04.png)

*Şekil 4. Sol: *q*/*R* oranına göre konum RMSE'si (log-log). Gri kesikli: ham ölçüm 2,83. Mavi noktalı dikey çizgi: uyumlu yörüngenin gerçek oranı. Sağda: durağan konum ve hız kazancı. *q*/*R* küçükken kazanç sıfıra gider (filtre ölçümü yok sayar), büyükken konum kazancı 1'e gider (ölçüm olduğu gibi alınır). Hız kazancı 1'i aşabilir: birim "piksel/kare" olduğu için boyutsuz bir oran değildir.*

![Gözlem kaçınca konum belirsizliği ve kapı yarıçapı](gorsel/k1-sek-05.png)

*Şekil 5. Gözlem kare 100-119 arasında yok (gri bant). Solda: *P*'den okunan *σ*ₓ (mavi) ve gerçek hata (turuncu), log ölçek. Sağda: 9,4877 eşiğiyle kapı yarıçapı (*x* ekseni). Bant içinde ikisi de hızla büyür; gözlem dönünce tek güncelleme ikisini de aşağı çeker.*

### Sık yapılan hatalar

**Hata 1: Her yerde P⁺ = (I − KH)P⁻ yazmak.** Belirti: *K*'yı elle ölçekleyince ya da kırpınca *P* gerçek hatayı yansıtmaz; kod çıktısında `K = 0,5K^(⋆)`'da basit biçim iz 14,31, Joseph 12,58, ölçülen 12,58. Neden: kısa biçim *KS* = *P*⁻*H*ᵀ varsayar (yalnız `K = K^(⋆)`). Düzeltme: Joseph biçimini kullan; sonucu (*P* + *P*ᵀ)/2 ile simetrik tut.

**Hata 2: Q ve R'yi gelişigüzel seçmek.** Belirti: iz ölçüme yapışır (gürültü azalmaz) ya da geriden gelir ve dönüşlerde ıskalar. Neden: kazanç *Q*/*R*'ye bağlıdır. Kodda *q*/*σ*² = 10⁻⁶ RMSE 23,03 verir, 10³ ham ölçüme (2,805) iner, en iyi 10⁻²'de 1,758. Düzeltme: *R*'yi dedektörün piksel hatasından, *Q*'yu beklenen ivmeden çıkar; sonra ortalama *d*²'yi (*m*'e yakın olmalı) ve RMSE'yi tara.

**Hata 3: Standart sapmayı varyans yerine yazmak.** Belirti: kapı beklenenden çok dar ya da çok geniş. Neden: *R* ve *Q* kovaryanstır; piksel *σ* değil *σ*² girer. Piksel hatası 2 ise *R* = 4, 2 değil. Düzeltme: birimleri yaz: *R* birimi (piksel)^2.

**Hata 4: Alanı negatif bırakmak.** Belirti: kutuya geri dönüşte NaN. Neden: *s* doğrusal modelde *s* + *ṡ* ile yürür; *ṡ* büyük negatifse *s* ≤ 0 olur ve *w* = √(*sr*) tanımsızdır (kod: *s* = 100, *ṡ* = −150 için −50). Düzeltme: tahminden önce *s* + *ṡ* ≤ 0 ise *ṡ* = 0 yap ya da *s*'yi küçük pozitif değerle kırp.

**Hata 5: Kapı eşiğini boyuta uydurmamak.** Belirti: kapı fazla geniş ya da dar. Neden: 9,4877 yalnız *m* = 4 içindir. Yalnız konuma (*m* = 2) kapı koyarsan eşik 5,9915; 7 boyutta 14,0671. Düzeltme: *χ*ₘ² ters CDF'ini (`scipy.stats.chi2.ppf(0.95, m)`) boyuta göre çağır.

**Hata 6: Gözlemsiz karede güncelleme çalıştırmak ya da P'yi dondurmak.** Belirti: örtülme sırasında kapı büyümez; iz kaçan nesneyi bir daha yakalayamaz ya da *P* sıfıra gider. Neden: güncelleme sahte ölçümle çalışırsa filtre güveni artar; tahmini atlarsan belirsizlik büyümez. Düzeltme: gözlem yoksa her karede tahmin et, güncellemeyi atla (*x*⁺ = *x*⁻, *P*⁺ = *P*⁻); *T*ₗₒₛₜ sınırından sonra izi sil.

**Hata 7: P₀'da hız belirsizliğini küçük bırakmak.** Belirti: nesne hareket ederken ilk karelerde iz geride kalır. Neden: ilk hız bilinmez; *P*₀ küçükse filtre "hız sıfır" varsayımına güvenir. Düzeltme: hız bloğuna büyük belirsizlik ver (SORT değerlerinde 10⁴); kodda tek güncellemede `K_(ẋ,x) = 0,9988` ve hız 2,996'ya oturur.

**Hata 8: Kare atlayınca F'yi değiştirmemek.** Belirti: video kare düşürürse iz sistematik geriden gelir. Neden: *F*'deki kayma terimi Δ*t*'dir; 2 kare atlandıysa Δ*t* = 2 olmalı. Düzeltme: *F* ve *Q*'yu gerçek zaman farkıyla kur (`beyaz_ivme_Q(boyut, q, dt)`).

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** *P*⁺(*K*) = (*I* − *KH*)*P*⁻(*I* − *KH*)ᵀ + *KRK*ᵀ ifadesinin izini *K*'ya göre en küçükleyen kazanç hangisidir? (*S* = *HP*⁻*H*ᵀ + *R*)

a) *K* = *P*⁻*H*ᵀ*R*⁻¹

b) *K* = *HP*⁻*S*⁻¹

c) *K* = *P*⁻*H*ᵀ*S*⁻¹

d) *K* = *R* *S*⁻¹

**Soru 2.** Bir iz için yalnız konuma (*x*, *y*, yani *m* = 2) Mahalanobis kapısı koyuyorsun, %95 güvenle. Eşik nedir? Yenilik *y* = (5, 0), *S* = diag(4, 9) olan tespit kapıdan geçer mi?

a) Eşik 9,4877; geçer (*d*² = 6,25)

b) Eşik 5,9915; geçmez (*d*² = 6,25)

c) Eşik 5,9915; geçer (*d*² = 2,5)

d) Eşik 3,8415; geçmez (*d*² = 6,25)

**Soru 3.** Bir izin 20 karelik gözlemi kayboldu; bu sürede yalnız tahmin çalıştı. Hangisi doğrudur?

a) *P* sabit kalır; yalnız ortalama ilerler

b) *P* küçülür, çünkü hareket modeli ölçümden daha güvenilirdir

c) *P* yalnız *Q* kadar büyür, *F*'nin etkisi yoktur

d) *P* büyür; hız belirsizliği konuma *F*ᵏ ile taşar, kapı genişler

**Soru 4.** Skaler rastgele yürüyüş (*F* = *H* = 1), *Q* = *R* = 1. Durağan tahmin varyansı *P*⁻ ve kazanç *K* nedir?

a) *P*⁻ = 1, *K* = 0,5

b) *P*⁻ ≈ 1,618, *K* ≈ 0,618

c) *P*⁻ ≈ 1,618, *K* ≈ 0,382

d) *P*⁻ = 2, *K* = 0,667

**Soru 5.** Hangisi Joseph biçimi için doğrudur?

a) Her *K* için doğru kovaryansı verir ve iki PSD terimin toplamıdır

b) Yalnız `K = K^(⋆)` iken doğru kovaryansı verir

c) *P*'nin simetrik kalmasını float32'de bile kesin garanti eder

d) *R* bilinmiyorsa *R*'yi kendisi öğrenir

### Kendin yap

1. **Küçük *R*.** Elle örneğin 1. adımını *R* = 0,25 ile tekrarla (*x*⁻, *P*⁻, *z*₁ aynı). *S*, *K*, *x*⁺, *P*⁺'yı bul ve *R* = 1 sonucuyla karşılaştır. **Cevap:**  *S* = 2,05 + 0,25 = 2,30. *K* = (2,05; 1,10)ᵀ/2,30 = (0,891304; 0,478261)ᵀ. *x*⁺ = (1 + 0,891304·0,4; 1 + 0,478261·0,4) = (1,356522; 1,191304). *P*ₚₚ⁺ = 2,05·0,25/2,30 = 0,222826; *P*ₚᵥ⁺ = 1,10 − 2,05·1,10/2,30 = 0,119565; *P*ᵥᵥ⁺ = 1,20 − 1,21/2,30 = 0,673913. Yorum: ölçüm daha güvenilir olduğundan kazanç 0,672'den 0,891'e çıktı; konum 1,269'dan ölçüme (1,4) doğru 1,357'ye gitti. Konum varyansı 0,672'den 0,223'e indi. Hız bilgisi de daha çok güncellendi (1,144 → 1,191). Sınır *R* → 0: *K*ₚ → 1, *x*ₚ⁺ → *z*.
2. **Kapı hesabı.** Bir izin tahmin edilen ölçüm kovaryansı *S* = diag(4, 9) (yalnız *x*, *y*, *m* = 2). Tespit *y* = (3, 4) ve *y* = (5, 0) ise hangileri %95 kapıdan geçer? Aynı iki tespit 4 boyutlu kapıda ve diğer iki bileşen yeniliği sıfır iken ne olur? **Cevap:**  *d*²(3, 4) = 9/4 + 16/9 = 2,25 + 1,778 = 4,028 ve *d*²(5, 0) = 25/4 = 6,25. Eşik *m* = 2 için 5,9915: birinci geçer, ikincisi geçmez. *m* = 4 ve diğer bileşenler sıfırsa *d*² değişmez ama eşik 9,4877'dir: ikisi de geçer. Ders: eşik boyuta bağlıdır; ek boyutlar (alan, oran) kapıyı gevşetir. Kontrol: `chi2.ppf(0.95, 2)` 5,9915 verir.
3. **Gözlemsiz büyüme.** `P = [2 0,5; 0,5 1]`, `F = [1 1; 0 1]`, *Q* = 0. 10 adım yalnız tahmin sonrası *P*ₓₓ nedir? Standart sapma kaç kat büyür? Kod, 9. bölümün son satırıyla karşılaştır. **Cevap:**  `F^(10) = [1 10; 0 1]`. *P*ₓₓ(10) = *P*ₓₓ + 2·10·*P*ₓᵥ + 100*P*ᵥᵥ = 2 + 10 + 100 = 112. Standart sapma √2 = 1,414'ten √(112) = 10,583'e: 7,48 kat. Çıktının son satırı 112,0000 verir. Hız bloğu *P*ᵥᵥ değişmez (*Q* = 0); konum belirsizliğini *k*²*P*ᵥᵥ terimi yönetir. *Q* > 0 ek olarak Σ *F*ʲ*Q*(*F*ʲ)ᵀ ekler.

**Medium yazısı fikri.** Başlık: "Kalman filtresini iki yoldan türetmek: Gauss koşullama ve en küçük iz". Üç şekil: (1) Şekil 2 gibi tahmin, ölçüm ve sonsal yoğunlukları; (2) Şekil 4 gibi *q*/*R* taraması; (3) Şekil 5 gibi gözlem kaçınca büyüyen kapı.

## Konu 2: SORT ve takip metrikleri: MOTA, IDF1, HOTA

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 0018).** *n* satır ve *m* sütunlu bir maliyet matrisinde Macar algoritması ne verir? *n* ≠ *m* ise ne olur?

**Soru 2 (Ders 0014).** iki kutunun IoU'su nedir? Kutular (0, 0, 10, 10) ve (5, 0, 15, 10) ise kaç çıkar?

**Soru 3 (Ders 0028).** Kalman filtresi gözlem gelmeyen karede ne yapar? İlk karede hız belirsizliği neden büyük başlar?

### Neden gerekli

Çoklu nesne takibi (multi-object tracking, MOT) iki soruyu birlikte sorar: her karede nesneler nerede, ve karelerdeki kutulardan hangisi aynı nesnedir? Tespit ile takip düzeni ilk soruyu bir dedektöre (Ders 0014-0021) bırakır. İkinci soru bir ilişkilendirme problemidir: önceki karedeki izler ile bu karedeki tespitler arasında birebir eşleme. Macar algoritması (Ders 0018) bu eşlemeyi çözer; Kalman filtresi (Ders 0028) iz kutusunu yeni kareye taşır.

SORT (Simple Online and Realtime Tracking) bu düzenin en yalın hâlidir: yalnız kutu geometrisi kullanır, görünüm özniteliği yoktur (§3). Yalın olduğu için hata türlerini açıkça gösterir. DeepSORT (Ders 0032), ByteTrack (Ders 0032) ve OC-SORT (Ders 0033) SORT'un bir eksiğini kapatır. Bu derste SORT'un kendi hatalarını tanıyoruz.

İkinci yarı: bir takipçinin iyi olduğunu nasıl söyleriz? Tek sayı yeterli değildir. Bir takipçi nesneleri bulabilir ama kimlikleri karıştırabilir; ya da kimlikleri korur ama nesnelerin yarısını kaçırır. Üç metrik üç ayrı tercihi ölçer:

- **MOTA** kare başına hataları sayar; ağırlığı tespite verir.
- **IDF1** kimliğin iz boyunca korunmasını ölçer (küresel eşleme).
- **HOTA** tespit, ilişkilendirme ve konum doğruluğunu ayrı ayrı verir ve dengeler (HOTA makalesi §5-§6).

Bir makalede "MOTA 52" ya da "HOTA 47" gördüğünde ne ölçüldüğünü bilmek zorundasın. Aynı iz bu üç metrikte farklı sıralanır; Bölüm "Elle örnek"te sayıyla göreceksin.

### Sezgi

Her karede aynı beş iş yapılır: (1) dedektör kutuları verir; (2) her iz Kalman filtresiyle yeni karedeki kutusunu tahmin eder; (3) tahmin kutuları ile tespitler arasında 1 − IoU maliyetiyle Macar eşlemesi çözülür; (4) IoU eşiğinin altındaki çiftler atılır; (5) eşleşen izler güncellenir, eşleşmeyen tespitler yeni iz açar, eşleşmeyen izler yaşlanır.

![SORT bir kare: tespit, Kalman tahmini, 1-IoU maliyeti ve Macar, eşik, ardından güncelle, yeni iz aç, yaşlandır](gorsel/k2-sek-01.png)

*Şekil 1. SORT'un bir karesi. Tahmin her iz için çalışır; güncelleme yalnız eşleşen izde çalışır (Ders 0028, Şekil 1). Çıktıya yalnız bu karede eşleşmiş ve onaylı izler girer (Bölüm 4).*

İzin yaşam döngüsü üç durumdan oluşur. Her yeni tespit **aday** iz açar. Aday, `min_hits` ardışık eşleşme biriktirince **onaylı** olur ve çıktıya girer. Eşleşme kesilirse iz tahminle yaşar (kayıp); `max_age` kareden uzun kalırsa **silinir**. Silinen iz geri dönemez: aynı nesne yeniden görünürse yeni kimlik alır. SORT makalesi bunu açıkça kabul eder (§3.4).

![İz yaşam döngüsü: aday, onaylı, kayıp, silinmiş](gorsel/k2-sek-02.png)

*Şekil 2. İz yaşam döngüsü. Kayıp bir iz yeniden eşleşirse `seri` sıfırlanmıştır; çıktıya dönmek için `min_hits` eşleşme daha gerekir. Bu, boşluktan sonra iki üç karelik fazladan FN üretir (Bölüm 3'ün oyuncağı).*

Metrik tarafı için tek bir sezgi yeter: *hangi hatanın hangi sayıyı ne kadar bozduğu*. Tek nesneli, 20 karelik bir GT düşün. Üç takipçi: A kimliği ortada değiştirir (10 + 10); B kimliği sonda değiştirir (18 + 2); C ilk 10 kareyi izler, sonra nesneyi kaybeder.

![Üç takipçi zaman çizelgesi: A ortada kimlik değiştirir, B sonda, C yarıda kaybeder](gorsel/k2-sek-03.png)

*Şekil 3. Aynı GT, üç takipçi. A ve B için MOTA aynıdır (tek kimlik değişimi); IDF1 ve HOTA değişimin yerini görür. A ve C için MOTA ile IDF1 ters sıralanır: MOTA A'yı, IDF1 C'yi üstün sayar; HOTA A'yı üstün sayar. Sayıların hesabı "Elle örnek" bölümündedir.*

### Matematik: adım adım

**Gösterim.** *t* kare numarası. *D*ₜ = {*d*ⱼ} kare *t*'deki tespit kutuları; *b̂*ᵢ iz *i*'nin Kalman tahmin kutusu; *b* = (*x*₁, *y*₁, *x*₂, *y*₂) köşe gösterimi. GT için *g*, takipçi için *z* iz kimliğidir; |*g*| GT izinin toplam kutu sayısı, |*z*| takipçi izinin toplam kutu sayısıdır. `N_gt` ve `N_iz` bütün kutuların toplamı. Benzerlik *S* = IoU; değerlendirme eşiği *α*.

#### 1. Durum ve tahmin (Ders 0028'den, SORT §3.2)

SORT her nesneyi yedi boyutlu durumla izler: *x* = [*u*, *v*, *s*, *r*, *u̇*, *v̇*, *ṡ*]ᵀ. *u*, *v* kutu merkezi, *s* = *wh* alan, *r* = *w*/*h* en-boy oranı; oran sabit kabul edilir (*ṙ* durumda yoktur). Köşe gösteriminden ölçüme: *z* = (*x*₁ + *w*/2, *y*₁ + *h*/2, *wh*, *w*/*h*). Geri dönüşüm: *w* = √(*sr*), *h* = *s*/*w*. Model sabit hızdır:

![Formül: F = I_7 + E,\quad E_{15} = E_{26} = E_{37} = 1\ \text{(diğer girdiler 0; } r \text{ için kayma yok)}, \qquad H = [\,I_4 \mid 0\,].](gorsel/k2-form-01.png)

Ders 0028'in bölüm 5 sabitleri: *R* = diag(1, 1, 10, 10), *Q* = diag(1, 1, 1, 1, 0,01, 0,01, 0,0001), *P*₀ = diag(10, 10, 10, 10, 10⁴, 10⁴, 10⁴). Her karede *x̂*⁻ = *Fx*⁺, *P*⁻ = *FP*⁺*F*ᵀ + *Q* hesaplanır. Tahmin kutusu *b̂*ᵢ = kutu(*x̂*⁻). Önce *s* + *ṡ* ≤ 0 ise *ṡ* = 0 yapılır (alan negatif olamaz, Ders 0028 Hata 4).

#### 2. IoU ve maliyet matrisi (SORT §3.3)

İki kutunun kesişimi, yatay ve dikey örtüşmenin çarpımıdır:

![Formül: w_\cap = \max\big(0,\ \min(x_2, x_2') - \max(x_1, x_1')\big),\quad h_\cap = \max\big(0,\ \min(y_2, y_2') - \max(y_1, y_1')\big),\quad |A\cap B| = w_\cap h_\cap.](gorsel/k2-form-02.png)

|*A* ∪ *B*| = |*A*| + |*B*| − |*A* ∩ *B*|. IoU = |*A* ∩ *B*|/|*A* ∪ *B*| ∈ [0, 1]. *n* iz ve *m* tespit için maliyet matrisi

![Formül: C_{ij} = 1 - \mathrm{IoU}(\hat b_i, d_j) \in [0, 1].](gorsel/k2-form-03.png)

SORT neden IoU kullanır? Makale (§3.3) şunu söyler: bir hedef başka bir nesnenin arkasında kalırsa yalnız örten nesne tespit edilir. IoU uzaklığı benzer ölçekli kutuyu tercih eder; örten nesnenin tespiti örten nesnenin izini düzeltir, örtülen iz eşleşmeden kalır. Mesafe tabanlı bir maliyet bu ayrımı yapamazdı.

#### 3. Macar eşlemesi ve eşik

Eşleme *π* (iz *i* → tespit *π*(*i*)) toplam maliyeti en küçükler:

![Formül: \pi^\star = \arg\min_{\pi\ \text{birebir}} \sum_i C_{i,\pi(i)} = \arg\max_{\pi} \sum_i \mathrm{IoU}(\hat b_i, d_{\pi(i)}).](gorsel/k2-form-04.png)

Yani Macar, *toplam IoU'yu* en büyükler. Eşikten sonra: `IoU(b̂_i, d_(π(i))) \lt IoU_(min)` olan çiftler atılır (§3.3). Makale IoUₘᵢₙ değerini vermez; ayarlandığını söyler (§4). Bu derste 0,3 kullanıyoruz (yaygın uygulama değeri). Sıralama önemlidir: önce eşle sonra at ile önce yasakla sonra eşle farklı sonuç verebilir. IoU matrisi `[0,95 0,31; 0,31 0,20]` ve eşik 0,3 için önce eşle: toplam IoU 0,95 + 0,20 = 1,15 en büyüktür; ikinci çift (0,20) atılır, bir eşleme kalır. Önce yasakla (0,20 için büyük maliyet): tek geçerli birebir eşleme 0,31 + 0,31'dir; iki eşleme kalır. Kod iki yolu da çalıştırır (Bölüm 2).

#### 4. İz yaşam döngüsü: kesin kurallar

Her izde üç sayaç vardır: `gecen` (son güncellemeden beri kare), `isabet` (toplam eşleşme), `seri` (ardışık eşleşme). Her karede:

1. Her izde tahmin: eğer `gecen > 0` ise `seri = 0`; sonra `gecen += 1`.
2. İlişkilendirme (Bölüm 2-3). Eşleşen izde güncelleme: `gecen = 0`, `isabet += 1`, `seri += 1`.
3. Eşleşmeyen her tespit için yeni iz: `seri = 1`.
4. Çıktı: `gecen < 1` (yani bu karede eşleşti) ve (`seri ≥ min_hits` ya da kare numarası ≤ `min_hits`).
5. Silme: `gecen > max_age`.

İki ayrıntı sonuçları belirler. (a) Kare numarası ≤ `min_hits` iken yeni izler doğrudan çıktıya girer: dizinin ilk karelerinde onay beklenmez. (b) Boşluktan dönen izde `seri` 1'den başlar. Boşluk `g` kare sürüyorsa iz silinmesin diye `max_age` ≥ *g* gerekir (`gecen` en çok *g*'ye çıkar ve `g \gt` `max_age` olunca silinir). Dönüşte `min_hits - 1` kare daha çıktı dışı kalır: *g* karelik örtülme *g*+ `min_hits` −1 FN üretir.

#### 5. SORT'un hata türleri

- **FN (kaçırılan):** dedektör kaçırdı, ya da iz onaylı değil, ya da silinmişti.
- **FP (sahte):** dedektörün sahte kutusu onaylı iz oldu.
- **Kimlik değişimi (IDSW):** aynı nesne farklı kimlikle sürer. SORT'ta tipik neden: boşluk `max_age`'den uzun, iz silindi, nesne yeni kimlik aldı (makale §3.4). İkinci neden: iki nesne yaklaşınca Macar kutuları takas eder.
- **Parçalanma (fragmentation):** iz ortada kesilir, sonra aynı GT nesnesi yeniden izlenir. Kimlik korunsa da korunmasa da sayılır.

Sabit hız modeli, nesne ivmelenirken ya da dönerken örtülme sırasında yanlış yere gider. IoU eşiği bu yanlış tahmini reddeder ve iz kaybolur. Ders 0032-0033 bu eksikleri görünüm özniteliği, düşük puanlı kutular ve gözlem merkezli düzeltmelerle kapatır.

#### 6. Değerlendirme: birebir eşleme ve TP, FP, FN

Her üç metrik de (HOTA makalesi §3, "Bijective Matching") GT kutuları ile takipçi kutularını birebir eşler; *S* ≥ *α* olmayan çift eşleşemez. Eşleşenler TP, eşleşmeyen takipçi kutuları FP, eşleşmeyen GT kutuları FN olur. Fark, eşlemenin *nerede* yapıldığındadır: MOTA kare başına, IDF1 iz başına küresel, HOTA her *α* için kare başına ama küresel hizalama skoruyla.

#### 7. MOTA (CLEAR MOT, HOTA makalesi §4.1, denklem (2))

![Formül: \mathrm{MOTA} = 1 - \frac{|FN| + |FP| + |IDSW|}{|gtDet|}.](gorsel/k2-form-05.png)

IDSW: bir GT kimliği *g* için bu karedeki TP'nin takipçi kimliği, *g*'nin *bir önceki TP'sindeki* takipçi kimliğinden farklıysa bir IDSW sayılır. Aradaki kareler FN olsa da ilk kimlik hatırlanır. Aynı takipçi kimliğinin başka bir GT nesnesine geçmesi (ID transfer) sayılmaz.

Kare başına eşleme kimlik sürekliliğini korumaya çalışır (makale §4.1, "Matching to Optimise MOTA": önce IDSW doğurmayan eşleşmeler sabitlenir, sonra TP sayısı, sonra ortalama *S* en büyüklenir). TrackEval bunu şöyle uygular: bir önceki karede eşleşen (*g*, *z*) çiftine eşleme skorunda +1000 verilir; Macar önce bu çiftleri tutar, sonra IoU'yu en büyükler. Özellikleri:

- Üst sınır 1. Alt sınır yok: |*FP*| sınırsızdır, MOTA negatif olabilir.
- Üç hata türü eşit ağırlıklıdır: bir FN, bir FP ve bir IDSW aynı kadar düşürür. GT kutu sayısı çok daha büyük olduğundan tespit hataları sonucu belirler. Aşağıdaki gerçek veride 228 IDSW'ye karşılık 40850 FN vardır.
- MOTP `= (1/|TP|) Σ_TP S` konumu ayrı bir sayıyla verir (denklem (3)); MOTA konum hatasını yalnız `S \lt α` olup eşleşmeme yoluyla görür.

#### 8. IDF1 (HOTA makalesi §4.2, denklem (4)-(6))

IDF1 eşlemeyi kutular arasında değil, *izler arasında* tek seferde yapar. GT izi *g* ile takipçi izi *z* için ortak kare sayısı `c_gz = #{t: ikisi de t'de var, S ≥ α}` olsun. *g* ile *z* eşleşirse `c_gz` kutu IDTP olur. Eşleşmeyen *g*'nin bütün |*g*| kutusu IDFN, eşleşmeyen *z*'nin bütün |*z*| kutusu IDFP'dir. Bir eşleme *μ* için:

![Formül: IDTP = \sum_{(g,z)\in\mu} c_{gz},\qquad IDFN = N_{gt} - IDTP,\qquad IDFP = N_{iz} - IDTP.](gorsel/k2-form-06.png)

Eşlemeyi IDFN + IDFP'yi en küçükleyecek seçeriz. Ama IDFN + IDFP `= N_gt + N_iz − 2 IDTP`: toplam, yalnız IDTP'ye bağlıdır. Yani eşleme, `Σ c_gz` toplamını en büyükleyen birebir eşlemedir. TrackEval bunu (*G* + *Z*)×(*G* + *Z*) bir maliyet matrisiyle Macar'a verir; sahte satır ve sütunlar eşleşmeyen izleri temsil eder (*g* için maliyet |*g*|, *z* için |*z*|). Sonra:

![Formül: IDP = \frac{IDTP}{IDTP + IDFP},\quad IDR = \frac{IDTP}{IDTP + IDFN},\quad IDF1 = \frac{IDTP}{IDTP + \tfrac12 IDFP + \tfrac12 IDFN} = \frac{2\,IDTP}{N_{gt} + N_{iz}}.](gorsel/k2-form-07.png)

Son eşitlik `IDTP + IDFN = N_gt` ve `IDTP + IDFP = N_iz` olmasından gelir. IDF1, kutu başına bir F1'dir; ama eşleme küreseldir. Kimlik değişimi iz yarısını eşleşmeyen yapar, bu yüzden çok pahalıdır.

#### 9. HOTA (HOTA makalesi §5-§6, denklem (13)-(21))

Belirli bir *α* için kare başına birebir eşleme yapılır; TP, FN, FP bulunur. Her TP *c* için üç ilişkilendirme kümesi vardır (makale (10)-(12)):

- *TPA*(*c*): *c* ile aynı GT kimliği ve aynı takipçi kimliğini paylaşan TP'ler (*c* dahil).
- *FNA*(*c*): *c* ile aynı GT kimliğine sahip, ama başka takipçi kimliğiyle eşleşmiş ya da eşleşmemiş GT kutuları.
- *FPA*(*c*): *c* ile aynı takipçi kimliğine sahip, ama başka GT kimliğiyle eşleşmiş ya da eşleşmemiş takipçi kutuları.

![Formül: A(c) = \frac{|TPA(c)|}{|TPA(c)| + |FNA(c)| + |FPA(c)|},\qquad \mathrm{HOTA}_\alpha = \sqrt{\frac{\sum_{c\in TP} A(c)}{|TP| + |FN| + |FP|}} .](gorsel/k2-form-08.png)

Bu "çifte Jaccard"dır: pay, TP'lerin ilişkilendirme Jaccard'larının toplamı; payda tespit Jaccard'ının paydasıdır. Ayrıştırma (denklem (18)-(21)):

![Formül: \mathrm{DetA}_\alpha = \frac{|TP|}{|TP| + |FN| + |FP|},\qquad \mathrm{AssA}_\alpha = \frac{1}{|TP|}\sum_{c\in TP} A(c),\qquad \mathrm{HOTA}_\alpha = \sqrt{\mathrm{DetA}_\alpha\cdot\mathrm{AssA}_\alpha}.](gorsel/k2-form-09.png)

`|TP| + |FN| = N_gt` ve `|TP| + |FP| = N_iz` olduğundan `DetA = |TP|/(N_gt + N_iz − |TP|)`: kutu kümelerinin Jaccard indeksi.

**A(c)'yi sayaçlarla yazmak.** *c*, (*g*, *z*) çiftinin eşleşmesi olsun. *g*'nin toplam |*g*| kutusundan `m_gz` tanesi *z* ile eşleşti. O zaman `|TPA(c)| = m_gz`, `|FNA(c)| = |g| − m_gz`, `|FPA(c)| = |z| − m_gz`. Dolayısıyla

![Formül: A(c) = \frac{m_{gz}}{|g| + |z| - m_{gz}},\qquad \sum_{c} A(c) = \sum_{(g,z)} m_{gz}\cdot\frac{m_{gz}}{|g| + |z| - m_{gz}}.](gorsel/k2-form-10.png)

Aynı çiftin `m_gz` tane TP'si aynı *A* değerini taşır; bu yüzden toplam çiftler üzerinden yazılır. Kodda `esl * ass` bu toplamdır. |*g*| ve |*z*| *α*'dan bağımsızdır (bütün kutular); yalnız `m_gz` *α*'ya bağlıdır.

***α* üzerinden ortalama (denklem (16)).** Konum doğruluğunu da ölçmek için HOTA, *α* ∈ {0,05; 0,10; …; 0,95} 19 değer için hesaplanıp ortalanır:

![Formül: \mathrm{HOTA} = \frac{1}{19}\sum_{\alpha}\mathrm{HOTA}_\alpha,\qquad \mathrm{LocA} = \frac{1}{19}\sum_\alpha \frac{1}{|TP_\alpha|}\sum_{c\in TP_\alpha} S(c)\ \ \text{(denklem (17))}.](gorsel/k2-form-11.png)

Kök, ortalamadan *önce* alınır: `HOTA ≠ √(overline(DetA)·overline(AssA))` (Bölüm 9'daki çıktıda fark küçük ama sıfırdan farklıdır). Konum kötüleşince *α* büyüdükçe TP kaybolur; bu, HOTA'yı konum hatasına duyarlı yapar. MOTA ve IDF1 tek eşikle (0,5) çalışır ve 0,5'in üstündeki konum hatasını görmez.

**Eşleme.** Makale (15) *α* için eşleme skorunu *MS* = 1/*ε* + *A*ₘₐₓ + *εS* (*S* ≥ *α* ise, yoksa 0) diye kurar; *ε* küçüktür, bileşenler farklı büyüklüktedir: önce TP sayısı, sonra *A*, sonra *S*. *A* eşlemeye bağlı olduğundan doğrusal atamayla en iyilenemez; *A*ₘₐₓ yerine geçer. TrackEval kodu *A*ₘₐₓ yerine *küresel hizalama skorunu* kullanır: `J_gz/(|g| + |z| − J_gz)`, burada `J_gz = Σ_t S_gz/(Σ_(z′) S_(gz′) + Σ_(g′) S_(g′z) − S_gz)` kare başına benzerlik-ağırlıklı Jaccard'ların toplamıdır. Eşleme skoru bu değerin *S* ile çarpımıdır. Biz de aynısını yaptık; böylece sayılar TrackEval ile birebir tutar.

#### 10. Üç metrik, tek takipçi: A, B, C

GT tek nesne, 20 kare, konum kusursuz (*S* = 1, bütün *α* için aynı sonuç). A: kimlik 1 on kare, sonra kimlik 2 on kare. B: kimlik 1 on sekiz kare, kimlik 2 iki kare. C: kimlik 1 yalnız ilk on karede. Sayılar "Elle örnek" bölümünde adım adım hesaplandı. Sonuç:

![Tablo](gorsel/k2-tab-01.png)

MOTA, A ile B'yi ayıramaz: ikisinde de tek IDSW var. IDF1, A'yı C'nin altına koyar; çünkü A'da yarı kutuyu sayamıyor. HOTA, A'yı C'nin üstüne koyar: A'nın tespiti kusursuzdur (DetA = 1), C'nin tespit ve ilişkilendirmesi yarıdır. Üç metrik üç farklı soruya cevap verir. Hangisinin sorunu sorduğunu bilmeden sıralama yapma.

#### 11. MOTChallenge biçimi ve TrackEval

MOT17 GT dosyası `gt/gt.txt`: `kare, kimlik, x, y, w, h, bayrak, sınıf, görünürlük`. (*x*, *y*) sol üst köşe. `bayrak = 0` kutuyu değerlendirmeden çıkarır; `sınıf` 1 yayadır. Takipçi dosyası: `kare, kimlik, x, y, w, h, puan, -1, -1, -1`, aynı karede kimlik tekrar etmez. Dedektör dosyası `det/det.txt` aynı biçimdedir (kimlik −1).

MOT17 ön işleme (TrackEval, `MotChallenge2DBox`): (1) takipçi kutuları bütün GT'ye (sınıfa bakmadan) *S* ≥ 0,5 ile eşlenir; distraktör sınıfına (otomobildeki kişi, durağan kişi, distraktör, yansıma) eşleşen takipçi kutuları atılır; (2) GT'den yalnız yaya sınıfı ve bayrağı 1 olanlar kalır. Bu iki adım olmadan bu kutulara denk gelen izler FP sayılırdı. Birleşik sonuçta (`COMBINED_SEQ`) sayaçlar toplanır; AssA ve LocA, TP ile ağırlıklı ortalanır.

### Elle örnek

#### A. Bir kare: IoU, maliyet, Macar, eşik

İki iz tahmini ve üç tespit (piksel): *b̂*₁ = (100, 100, 140, 200), *b̂*₂ = (200, 100, 240, 200); *d*₁ = (104, 102, 144, 202), *d*₂ = (210, 100, 250, 200), *d*₃ = (400, 300, 430, 360). *b̂*₁ ve *b̂*₂ 40 × 100 = 4000 alanlıdır; *d*₁ ve *d*₂ de 4000.

- *b̂*₁-*d*₁: `w_(∩) = min(140, 144) − max(100, 104) = 36`; `h_(∩) = min(200, 202) − max(100, 102) = 98`; kesişim = 3528; birleşim = 8000 − 3528 = 4472; IoU = 0,788909.
- *b̂*₂-*d*₂: `w_(∩) = 240 − 210 = 30`; `h_(∩) = 100`; kesişim 3000; birleşim 5000; IoU = 0,6.
- Öteki çiftlerde yatay örtüşme yok (*b̂*₁-*d*₂: `140 \lt 210`; *d*₃ hepsinden uzak): IoU = 0.
- Maliyet `C = 1 − IoU = [0,2111 1 1; 1 0,4 1]` (satır iz, sütun tespit).
- Macar: *b̂*₁ → *d*₁, *b̂*₂ → *d*₂; toplam maliyet 0,2111 + 0,4 = 0,6111. Öteki seçeneklerde en az bir çift 1 maliyetlidir.
- Eşik 0,3: iki çift de geçer (0,789 ve 0,6). *d*₃ eşleşmedi: yeni iz (aday).
- *d*₂ 22 piksel kayık olsaydı (*d*₂ = (222, 100, 262, 200)): `w_(∩) = 240 − 222 = 18`; kesişim 1800; birleşim 8000 − 1800 = 6200; `IoU = 0,290323 \lt 0,3`. Çift atılır; *b̂*₂ eşleşmeden kalır (`gecen = 1`), *d*₂ yeni iz açar.

#### B. Yeni izin ilk güncellemesi

İz 1 yeni açıldı: durum *x* = (*z*, 0, 0, 0), kovaryans *P*₀. Tahmin kutusu *b̂*₁ ile aynıdır (hız 0). Merkezler: *b̂*₁ için (120, 150), *d*₁ için (124, 152).

- Tahmin: *x*₀ = (120, 150, 4000, 0,4, 0, 0, 0). `P_uu^(−) = P_uu + P_(u̇u̇) + Q_uu = 10 + 10^4 + 1 = 10011`; `P_(uu̇)^(−) = P_(u̇u̇) = 10^4`.
- Yenilik: *y*ᵤ = 124 − 120 = 4. *S*ᵤᵤ = 10011 + *R*ᵤᵤ = 10012.
- Kazanç: *K*ᵤᵤ = 10011/10012 = 0,99990; `K_(u̇u) = 10^4/10012 = 0,99880`.
- *u*⁺ = 120 + 0,9999·4 = 123,9996; *u̇*⁺ = 0,9988·4 = 3,9952. *v* için *y*ᵥ = 2: *v̇*⁺ = 1,9976. *s* ve *r* yenilik sıfır: değişmez.
- Bir sonraki tahmin kutusu: merkez *u* = 123,9996 + 3,9952 = 127,9948; genişlik 40 aynı: (107,9948; 103,9974; 147,9948; 203,9974).

Hız ilk ölçümden ≈ 4 olarak okundu; çünkü iz hızını bilmediğini *P*₀ ile söylemişti. Kod aynı sayıları verir (Bölüm 2).

#### C. Üç metrik, A, B, C takipçileri

GT: 1 nesne, 20 kare, `N_gt = 20`. Konum kusursuz, *S* = 1.

**A** (kimlik 1: kare 0-9; kimlik 2: kare 10-19). *TP* = 20, *FP* = *FN* = 0.

- MOTA: kare 10'da takipçi kimliği 1'den 2'ye geçer: *IDSW* = 1. MOTA = 1 − 1/20 = 0,95.
- IDF1: `c_g1 = 10`, `c_g2 = 10`. *g* birini seçer; *IDTP* = 10. *IDFN* = 20 − 10 = 10; *IDFP* = 20 − 10 = 10. IDF1 = 2·10/(20 + 20) = 0,5.
- HOTA: DetA = 20/(20 + 0 + 0) = 1. Her TP için `m_gz = 10`, |*g*| = 20, |*z*| = 10: *A* = 10/(20 + 10 − 10) = 0,5. AssA = 0,5. HOTA = √(1·0,5) = 0,7071.

**B** (kimlik 1: 0-17; kimlik 2: 18-19). *IDSW* = 1; MOTA = 0,95.

- IDF1: *g* kimlik 1 ile eşleşir; *IDTP* = 18; *IDFN* = 2; *IDFP* = 2 (kimlik 2'nin iki kutusu). IDF1 = 36/40 = 0,9.
- HOTA: kimlik 1'in 18 TP'si için *A* = 18/(20 + 18 − 18) = 0,9; kimlik 2'nin 2 TP'si için *A* = 2/(20 + 2 − 2) = 0,1. AssA = (18·0,9 + 2·0,1)/20 = 16,4/20 = 0,82. HOTA = √(0,82) = 0,9055.

**C** (kimlik 1: yalnız kare 0-9). *TP* = 10, *FN* = 10, *FP* = 0, *IDSW* = 0.

- MOTA: 1 − 10/20 = 0,5.
- IDF1: *IDTP* = 10, *IDFN* = 10, *IDFP* = 0. IDF1 = 20/(20 + 10) = 0,6667.
- HOTA: DetA = 10/(10 + 10 + 0) = 0,5. `m_gz = 10`, |*g*| = 20, |*z*| = 10: *A* = 10/20 = 0,5 (kaçan 10 GT kutusu FNA'dır). AssA = 0,5. HOTA = √(0,25) = 0,5.

Sıralamalar: MOTA `A = B \gt C`. IDF1 `B \gt C \gt A`. HOTA `B \gt A \gt C`. A ile C arasında MOTA A'yı, IDF1 C'yi, HOTA A'yı seçer. Hangisi "doğrudur"? Hiçbiri: her biri farklı bir hatayı farklı ağırlıkla sayar.

***α* etkisi (D).** B'nin kutuları 9 piksel genişliğinde ve her biri 1 piksel kaydırılmışsa her TP için *S* = 8/10 = 0,8. *α* ≤ 0,80 için 16 değerde eşleşme var (0,05 ... 0,80); *α* = 0,85, 0,90, 0,95 için TP yok, `HOTA_α = 0`. HOTA = (16/19)·0,9055 = 0,7626. LocA = 0,8. MOTA ve IDF1 değişmez (0,95 ve 0,9): ikisi tek eşikle 0,5'te çalışır.

#### D. Örtülme oyuncağı

İki nesne, 40 kare, `N_gt = 80`. A sağa 8 piksel/kare gider; kare 20-24'te (5 kare) örtülüdür, dedektör görmez. B sola 5 piksel/kare gider. Tespitlere 1 piksel gürültü eklenir. `max_age` 1 ya da 4 ise A'nın izi boşlukta silinir (`g = 5 \gt` `max_age`); A yeni kimlik alır: *IDSW* = 1, MOTA = 1 − (7 + 0 + 1)/80 = 0,9. `max_age = 5` ise iz yaşar; sabit hız tahmini nesnenin döndüğü yere düşer; kimlik korunur: *IDSW* = 0, MOTA = 1 − 7/80 = 0,9125. Yedi FN: 5 örtülme karesi ve `seri` sıfırlandığı için yeniden onay beklenen 2 kare (Bölüm 4). `min_hits = 1` ile 2 kare geri kazanılır: *FN* = 5, MOTA = 0,9375. Kod çıktısı bunu doğrular.

### Kod: sıfırdan ve doğrulama

Dosya: `asama-5/kod/0029_sort_takip_metrikleri.py`. Çalıştırma: `asama-5\.venv-gpu\Scripts\python.exe -X utf8 asama-5\kod\0029_sort_takip_metrikleri.py > asama-5\kod\cikti\0029_cikti.txt`. Yalnız CPU (NumPy, SciPy'nin `linear_sum_assignment`'ı yalnız metriklerde, Matplotlib); yaklaşık bir dakika. Veri: `asama-5/veri/MOT17/train` (GT, `det.txt`). TrackEval: `git clone https://github.com/JonathonLuiten/TrackEval asama-5/veri/TrackEval`; yeni NumPy'de kalkmış `np.int`, `np.float`, `np.bool` takma adlarını betik çalışma anında ekler; TrackEval dosyalarına dokunulmaz.

Önceki dersleri *içe aktarıyoruz*: Ders 0018'den `macar_n3` (SORT'un ilişkilendirmesi), Ders 0028'den `tahmin`, `guncelle`, `kutu_to_z`, `x_to_kutu`. Bu betikler import edilince kendi deneylerini koşturduğundan, betik yalnız işlev tanımlarını AST ile çeker (`cek`); dosyalar değişmez. Yeni yazılanlar: IoU, ilişkilendirme, iz ve SORT sınıfı, MOT17 okuma, üç metrik.

İlişkilendirme (satır iz, sütun tespit; maliyet 1 − IoU; Macar; eşik):

```
def iliskilendir(iz_kutu, tespit, esik):
    """Satır = iz, sütun = tespit. Maliyet 1-IoU; Macar (Ders 0018); IoU < esik olan çiftler atılır.
    Dönüş: eşleşen (iz, tespit) çiftleri, eşleşmeyen izler, eşleşmeyen tespitler."""
    n, m = len(iz_kutu), len(tespit)
    if n == 0 or m == 0:
        return [], list(range(n)), list(range(m))
    iou = iou_matris(iz_kutu, tespit)
    es = macar_n3(1.0 - iou)[0]
    cift = [(i, int(es[i])) for i in range(n) if es[i] >= 0 and iou[i, es[i]] >= esik]
    kul_i = {i for i, _ in cift}; kul_j = {j for _, j in cift}
    return cift, [i for i in range(n) if i not in kul_i], [j for j in range(m) if j not in kul_j]
```

İz ve SORT sınıfı (Bölüm 4'ün kuralları):

```
class Iz:
    def __init__(self, kutu, kimlik):
        self.x = np.r_[kutu_to_z(kutu), 0.0, 0.0, 0.0]
        self.P = P7.copy()
        self.id = kimlik
        self.gecen = 0      # son güncellemeden beri kare (time_since_update)
        self.isabet = 0     # toplam eşleşme
        self.seri = 0       # ardışık eşleşme (hit_streak)

    def tahmin_et(self):
        if self.x[6] + self.x[2] <= 0:      # alan negatife gitmesin (Ders 0028, Hata 4)
            self.x[6] = 0.0
        self.x, self.P = tahmin(self.x, self.P, F7, Q7)
        if self.gecen > 0:
            self.seri = 0
        self.gecen += 1
        return x_to_kutu(self.x)

    def guncelle(self, kutu):
        self.x, self.P = guncelle(self.x, self.P, kutu_to_z(kutu), H7, R7)[:2]
        self.gecen = 0
        self.isabet += 1
        self.seri += 1


class Sort:
    def __init__(self, max_age=1, min_hits=3, iou_esik=0.3):
        self.max_age, self.min_hits, self.iou_esik = max_age, min_hits, iou_esik
        self.izler, self.kare, self.sayac = [], 0, 0

    def adim(self, tespit):
        """tespit (n,4) xyxy -> satırlar (x1,y1,x2,y2,id)."""
        self.kare += 1
        tespit = np.asarray(tespit, float).reshape(-1, 4)
        tah = np.array([iz.tahmin_et() for iz in self.izler]).reshape(-1, 4)
        gecerli = np.isfinite(tah).all(1)
        self.izler = [iz for iz, g in zip(self.izler, gecerli) if g]; tah = tah[gecerli]
        cift, _, bos_t = iliskilendir(tah, tespit, self.iou_esik)
        for i, j in cift:
            self.izler[i].guncelle(tespit[j])
        for j in bos_t:
            self.sayac += 1
            iz = Iz(tespit[j], self.sayac)
            iz.isabet = iz.seri = 1             # ilk tespit de bir isabettir
            self.izler.append(iz)
        cikis = []
        for iz in self.izler:
            if iz.gecen < 1 and (iz.seri >= self.min_hits or self.kare <= self.min_hits):
                cikis.append([*x_to_kutu(iz.x), iz.id])
        self.izler = [iz for iz in self.izler if iz.gecen <= self.max_age]
        return np.array(cikis).reshape(-1, 5)
```

MOTA (CLEAR): kare başına eşleme, +1000 süreklilik, IDSW ve parçalanma:

```
def clear(v, esik=0.5):
    """CLEAR MOT (HOTA makalesi §4.1): kare başına Macar eşlemesi; bir önceki karedeki eşleşme +1000 ile korunur."""
    G = v["G"]
    son_iz = np.full(G, np.nan)          # her GT kimliğinin son eşleştiği iz (IDSW için)
    onceki = np.full(G, np.nan)          # bir önceki karedeki eşleşme (süreklilik ödülü)
    sayi = np.zeros(G); esl = np.zeros(G); parca = np.zeros(G)
    r = dict(TP=0, FP=0, FN=0, IDSW=0, motp=0.0)
    for gi, ti, S in zip(v["gt"], v["iz"], v["S"]):
        if len(gi) == 0:
            r["FP"] += len(ti); continue
        if len(ti) == 0:
            r["FN"] += len(gi); sayi[gi] += 1; continue
        M = 1000.0 * (ti[None, :] == onceki[gi[:, None]]) + S
        M[S < esik - EPS] = 0
        a, b = linear_sum_assignment(-M)
        ok = M[a, b] > EPS
        a, b = a[ok], b[ok]
        mg, mt = gi[a], ti[b]
        r["IDSW"] += int(np.sum(~np.isnan(son_iz[mg]) & (son_iz[mg] != mt)))
        sayi[gi] += 1; esl[mg] += 1
        yeni = np.isnan(onceki)
        son_iz[mg] = mt
        onceki[:] = np.nan; onceki[mg] = mt
        parca += yeni & ~np.isnan(onceki)
        r["TP"] += len(mg); r["FN"] += len(gi) - len(mg); r["FP"] += len(ti) - len(mg)
        r["motp"] += S[a, b].sum()
    r["Frag"] = int(np.sum(parca[parca > 0] - 1))
    r["gt"] = r["TP"] + r["FN"]
    return clear_son(r)


def clear_son(r):
    gt = max(1, r["TP"] + r["FN"])
    r["MOTA"] = (r["TP"] - r["FP"] - r["IDSW"]) / gt
    r["MOTP"] = r["motp"] / max(1, r["TP"])
    return r
```

IDF1: küresel iz-iz eşlemesi. (*G* + *Z*)×(*G* + *Z*) maliyet; sahte satır ve sütun eşleşmeyen izi temsil eder:

```
def kimlik(v, esik=0.5):
    """IDF1 (HOTA makalesi §4.2): küresel iz-iz Macar eşlemesi; maliyet = IDFN + IDFP."""
    G, Z = v["G"], v["Z"]
    ortak = np.zeros((G, Z)); gs = np.zeros(G); zs = np.zeros(Z)
    for gi, ti, S in zip(v["gt"], v["iz"], v["S"]):
        a, b = np.nonzero(S >= esik)
        ortak[gi[a], ti[b]] += 1
        gs[gi] += 1; zs[ti] += 1
    fp = np.zeros((G + Z, G + Z)); fn = np.zeros((G + Z, G + Z))
    fp[G:, :Z] = 1e10; fn[:G, Z:] = 1e10
    for g in range(G):
        fn[g, :Z] = gs[g]; fn[g, Z + g] = gs[g]
    for z in range(Z):
        fp[:G, z] = zs[z]; fp[z + G, z] = zs[z]
    fn[:G, :Z] -= ortak; fp[:G, :Z] -= ortak
    r_, c_ = linear_sum_assignment(fn + fp)
    IDFN = int(fn[r_, c_].sum()); IDFP = int(fp[r_, c_].sum()); IDTP = int(gs.sum()) - IDFN
    return kimlik_son(dict(IDTP=IDTP, IDFP=IDFP, IDFN=IDFN))
```

HOTA: küresel hizalama skoru, kare başına tek Macar, 19 *α*, *A*(*c*) toplamı (`esl * ass`):

```
def hota(v):
    """HOTA (makale (13)-(21)); eşleme küresel hizalama skoru x benzerlik ile (TrackEval uygulaması)."""
    G, Z, A = v["G"], v["Z"], len(ALFA)
    pot = np.zeros((G, Z)); gs = np.zeros((G, 1)); zs = np.zeros((1, Z))
    for gi, ti, S in zip(v["gt"], v["iz"], v["S"]):
        den = S.sum(0)[None, :] + S.sum(1)[:, None] - S
        sj = np.zeros_like(S); mk = den > EPS
        sj[mk] = S[mk] / den[mk]
        pot[gi[:, None], ti[None, :]] += sj
        gs[gi] += 1; zs[0, ti] += 1
    glob = pot / (gs + zs - pot)
    esl = [np.zeros((G, Z)) for _ in ALFA]
    TP = np.zeros(A); FN = np.zeros(A); FP = np.zeros(A); loc = np.zeros(A)
    for gi, ti, S in zip(v["gt"], v["iz"], v["S"]):
        if len(gi) == 0:
            FP += len(ti); continue
        if len(ti) == 0:
            FN += len(gi); continue
        a, b = linear_sum_assignment(-(glob[gi[:, None], ti[None, :]] * S))
        for k, al in enumerate(ALFA):
            ok = S[a, b] >= al - EPS
            aa, bb = a[ok], b[ok]
            TP[k] += len(aa); FN[k] += len(gi) - len(aa); FP[k] += len(ti) - len(aa)
            if len(aa):
                loc[k] += S[aa, bb].sum()
                esl[k][gi[aa], ti[bb]] += 1
    assa = np.zeros(A)
    for k in range(A):
        ass = esl[k] / np.maximum(1, gs + zs - esl[k])
        assa[k] = (esl[k] * ass).sum() / max(1.0, TP[k])
    loca = np.maximum(1e-10, loc) / np.maximum(1e-10, TP)
    return hota_son(dict(TP=TP, FN=FN, FP=FP, AssA=assa, LocA=loca))
```

Çıktı, bölüm bölüm. Bütün sayılar bu betiğin gerçek çıktısıdır (`asama-5/kod/cikti/0029_cikti.txt`). Önce çekirdek denetimi ve elle örnek:

```
=== 1. Çekirdek denetimi ===
macar_n3 (Ders 0018) ve scipy: 400 rastgele dikdörtgen matris; en büyük maliyet farkı = 4.44e-16
Ders 0028'den: kutu_to_z((100,200,140,300)) = [ 120.   250.  4000.     0.4] ; x_to_kutu geri = [100. 200. 140. 300.]
iou_matris ve çift döngü: en büyük fark = 0.00e+00

=== 2. Elle örnek: bir karede ilişkilendirme ===
tahmin kutuları: T1 = [100. 100. 140. 200.]  T2 = [200. 100. 240. 200.]
tespitler: D1 = [104. 102. 144. 202.]  D2 = [210. 100. 250. 200.]  D3 = [400. 300. 430. 360.]
T1-D1: kesişim = 3528 ; birleşim = 4472 ; IoU = 0.788909
T2-D2: kesişim = 3000 ; birleşim = 5000 ; IoU = 0.600000
IoU matrisi (satır iz, sütun tespit):
[[0.7889 0.     0.    ]
 [0.     0.6    0.    ]]
maliyet 1-IoU:
[[0.2111 1.     1.    ]
 [1.     0.4    1.    ]]
Macar eşlemesi (iz -> tespit): [0 1] ; toplam maliyet = 0.611091
eşik 0,3: eşleşen (iz, tespit) = [(0, 0), (1, 1)] ; eşleşmeyen iz = [] ; eşleşmeyen tespit = [2] -> D3 için yeni iz
D2 22 piksel kayarsa: IoU(T2,D2) = 0.290323 (= 18*100/(8000-1800) = 0.290323) ; eşik 0,3 -> eşleşen = [(0, 0)] ; eşleşmeyen iz = [1]
IoU = [[0,95; 0,31]; [0,31; 0,20]], eşik 0,3. Önce eşle sonra at: eşleşme [0 1], geçerli 1 ; önce yasakla sonra eşle: eşleşme [1 0], geçerli 2
yeni iz, ilk tahmin kutusu (hız 0): [100. 100. 140. 200.]
D1 ile güncelleme sonrası durum x = [ 123.9996  151.9998 4000.        0.4       3.9952    1.9976    0.    ] ; sonraki tahmin: [107.9948 103.9974 147.9948 203.9974]
```

- **1. bölüm:** `macar_n3` ile SciPy 400 rastgele dikdörtgen matriste aynı en küçük maliyeti verir (fark 4,4×10⁻¹⁶). IoU matrisi çift döngüyle aynı (fark 0).
- **2. bölüm:** elle örneğin IoU'ları (0,788909; 0,6), Macar eşlemesi (iz 1 → tespit 1, iz 2 → tespit 2), *d*₃'ün yeni iz olması. *d*₂ 22 piksel kayınca IoU 0,290323: iz 2 eşleşmeden kalır. Önce eşle sonra at: 1 geçerli eşleme; önce yasakla sonra eşle: 2 geçerli eşleme. İlk güncelleme sonrası hız (3,9952; 1,9976), sonraki tahmin kutusu (107,9948; 103,9974; 147,9948; 203,9974): elle sayılarla aynı.

Örtülme oyuncağı ve üç metrik örneği:

```
=== 3. Örtülme oyuncağı: max_age, min_hits, kimlik değişimi ===
A: 8 piksel/kare sağa; B: 5 piksel/kare sola; A, 0 tabanlı kare 20-24'te (5 kare) örtülü; tespit gürültüsü 1 piksel
max_age=1,min_hits=3   TP  73 FP  0 FN  7 IDSW 1 Frag 1 | MOTA 0.9000 IDF1 0.7843 HOTA 0.8199 | iz kimlikleri k19:[1, 2] k20:[2] k25:[2] k26:[2] k27:[2, 3] k28:[2, 3]
max_age=4,min_hits=3   TP  73 FP  0 FN  7 IDSW 1 Frag 1 | MOTA 0.9000 IDF1 0.7843 HOTA 0.8199 | iz kimlikleri k19:[1, 2] k20:[2] k25:[2] k26:[2] k27:[2, 3] k28:[2, 3]
max_age=5,min_hits=3   TP  73 FP  0 FN  7 IDSW 0 Frag 1 | MOTA 0.9125 IDF1 0.9542 HOTA 0.9122 | iz kimlikleri k19:[1, 2] k20:[2] k25:[2] k26:[2] k27:[1, 2] k28:[1, 2]
max_age=5,min_hits=1   TP  75 FP  0 FN  5 IDSW 0 Frag 1 | MOTA 0.9375 IDF1 0.9677 HOTA 0.9349 | iz kimlikleri k19:[1, 2] k20:[2] k25:[1, 2] k26:[1, 2] k27:[1, 2] k28:[1, 2]
```

```
=== 4. Aynı izde üç metrik: A, B, C ve alfa ===
GT: tek nesne, 20 kare, kutu 9x9, sürekli; iz A: kimlik 1 (10 kare) sonra 2 (10 kare); B: 1 (18) sonra 2 (2); C: yalnız ilk 10 karede, kimlik 1; D = B + kutular 1 piksel kayık (IoU = 8/10)
A: TP 20 FP  0 FN  0 IDSW 1 | MOTA 0.9500 | IDTP 10 IDFP 10 IDFN 10 IDF1 0.5000 | DetA(0.5) 1.0000 AssA(0.5) 0.5000 HOTA(0.5) 0.7071 | LocA 1.0000 HOTA 0.7071
B: TP 20 FP  0 FN  0 IDSW 1 | MOTA 0.9500 | IDTP 18 IDFP  2 IDFN  2 IDF1 0.9000 | DetA(0.5) 1.0000 AssA(0.5) 0.8200 HOTA(0.5) 0.9055 | LocA 1.0000 HOTA 0.9055
C: TP 10 FP  0 FN 10 IDSW 0 | MOTA 0.5000 | IDTP 10 IDFP  0 IDFN 10 IDF1 0.6667 | DetA(0.5) 0.5000 AssA(0.5) 0.5000 HOTA(0.5) 0.5000 | LocA 1.0000 HOTA 0.5000
D: TP 20 FP  0 FN  0 IDSW 1 | MOTA 0.9500 | IDTP 18 IDFP  2 IDFN  2 IDF1 0.9000 | DetA(0.5) 1.0000 AssA(0.5) 0.8200 HOTA(0.5) 0.9055 | LocA 0.8000 HOTA 0.7626
D: HOTA_alfa (alfa 0,05 ... 0,95): [0.9055 0.9055 0.9055 0.9055 0.9055 0.9055 0.9055 0.9055 0.9055 0.9055 0.9055 0.9055 0.9055 0.9055 0.9055 0.9055 0.     0.
 0.    ]
D: HOTA_alfa > 0 olan alfa sayısı = 16 ; HOTA = (16/19) x HOTA_alfa(0.8) = 0.8421 x 0.9055 = 0.7626
B için elle: AssA = (18 x 18/20 + 2 x 2/20)/20 = 0.8200 ; HOTA = sqrt(1 x AssA) = 0.9055
```

- **3. bölüm:** `max_age` 1 ve 4: boşluk (5 kare) iz ömründen uzun; *IDSW* = 1, MOTA 0,9000, IDF1 0,7843, HOTA 0,8199. `max_age = 5`: *IDSW* = 0, MOTA 0,9125, IDF1 0,9542, HOTA 0,9122. `min_hits = 1`: *FN* = 5, MOTA 0,9375. MOTA'nın `max_age = 1` ile `5` arasındaki farkı 0,0125 (tek IDSW); IDF1 farkı 0,17: IDF1 kimlik hatasına çok daha duyarlı.
- **4. bölüm:** A, B, C sayıları elle örnekle aynı: MOTA 0,95 / 0,95 / 0,50; IDF1 0,50 / 0,90 / 0,667; HOTA 0,7071 / 0,9055 / 0,5. D'de LocA = 0,8 ve *α* 0,05-0,80 için HOTA\_*α* = 0,9055, sonrası 0; HOTA = 16/19×0,9055 = 0,7626.

MOT17 üzerinde SORT ve TrackEval karşılaştırması:

```
=== 5. MOT17 FRCNN: SORT, kendi metriklerimiz ve TrackEval ===
MOT17-02-FRCNN: 600 kare, GT yaya kutusu 18581, distraktör kutusu 8020
MOT17-04-FRCNN: 1050 kare, GT yaya kutusu 47557, distraktör kutusu 4798
MOT17-05-FRCNN: 837 kare, GT yaya kutusu 6917, distraktör kutusu 339
MOT17-09-FRCNN: 525 kare, GT yaya kutusu 5325, distraktör kutusu 4036
-02-FRCNN              MOTA  31.634  IDF1  36.153  HOTA  31.074  DetA  29.021  AssA  33.624  LocA  89.352  IDSW    69  FP     89  FN  12545
-04-FRCNN              MOTA  53.376  IDF1  56.657  HOTA  49.815  DetA  48.548  AssA  51.266  LocA  91.081  IDSW    78  FP     10  FN  22085
-05-FRCNN              MOTA  44.976  IDF1  53.766  HOTA  42.255  DetA  38.426  AssA  46.543  LocA  85.781  IDSW    50  FP     33  FN   3723
-09-FRCNN              MOTA  52.376  IDF1  54.748  HOTA  46.249  DetA  48.629  AssA  44.021  LocA  91.850  IDSW    31  FP      8  FN   2497
BİRLEŞİK               MOTA  47.413  IDF1  51.905  HOTA  45.169  DetA  42.996  AssA  47.630  LocA  90.420  IDSW   228  FP    140  FN  40850
SORT + okuma + metrik süresi: 2.6 s, 3012 kare (SORT tek başına yaklaşık 1159 kare/s)
dedektör tavanı (tespit puanı >= 0.5, kimlikler yok sayılır): TP 38392 FP 266 FN 39988 ; MODA 48.643 ; SORT'un FN fazlası = 862
izci dosyası (MOT17-09-FRCNN.txt) ilk 3 satır:
  1,1,1691.70,383.50,169.90,358.10,1,-1,-1,-1
  1,2,257.70,452.00,104.80,258.40,1,-1,-1,-1
  1,3,1292.90,461.50,71.10,198.80,1,-1,-1,-1
TrackEval süresi: 2.2 s
dizi                   alan            bizim    TrackEval         fark
-05-FRCNN              MOTA        44.976146    44.976146     0.00e+00
-05-FRCNN              IDF1        53.765773    53.765773     0.00e+00
-05-FRCNN              HOTA        42.254678    42.254678     0.00e+00
-05-FRCNN              DetA        38.426254    38.426254     0.00e+00
-05-FRCNN              AssA        46.542952    46.542952     0.00e+00
-05-FRCNN              LocA        85.780862    85.780862     0.00e+00
-05-FRCNN              IDSW        50.000000    50.000000     0.00e+00
-05-FRCNN              FP          33.000000    33.000000     0.00e+00
-05-FRCNN              FN        3723.000000  3723.000000     0.00e+00
-05-FRCNN              IDTP      2727.000000  2727.000000     0.00e+00
BİRLEŞİK               MOTA        47.412605    47.412605     0.00e+00
BİRLEŞİK               IDF1        51.905213    51.905213     0.00e+00
BİRLEŞİK               HOTA        45.169373    45.169373     0.00e+00
BİRLEŞİK               DetA        42.996244    42.996244     0.00e+00
BİRLEŞİK               AssA        47.629907    47.629907     0.00e+00
BİRLEŞİK               LocA        90.420005    90.420005     0.00e+00
BİRLEŞİK               IDSW       228.000000   228.000000     0.00e+00
BİRLEŞİK               FP         140.000000   140.000000     0.00e+00
BİRLEŞİK               FN       40850.000000 40850.000000     0.00e+00
BİRLEŞİK               IDTP     30118.000000 30118.000000     0.00e+00
5 dizi/alan karşılaştırmasında en büyük mutlak fark (oran birimi) = 0.00e+00
```

- **5. bölüm:** kendi MOTA, IDF1, HOTA, DetA, AssA, LocA, IDSW, FP, FN, IDTP değerlerimiz TrackEval ile **aynıdır**: dört dizide ve birleşik sonuçta en büyük mutlak fark 0,00. (Tabloda yalnız 05 ve birleşik satırlar gösterilir; fark 4 dizi ve birleşik için hesaplanıp en büyüğü yazılır.)
- Birleşik: MOTA 47,413; IDF1 51,905; HOTA 45,169. `N_gt = 78380`; FN 40850 (%52,1). Dedektör tavanı (kimlikleri yok sayarsak) FN 39988: SORT dedektörün kaçırdığına yalnız 862 FN ekler. MOTA'nın tavanı (MODA) 48,643; SORT 47,413'te: MOTA neredeyse tamamen dedektörün kalitesidir.
- 04 dizisi (kalabalık, çok kutu) ve 02 (çok distraktör) en farklı sonuçları verir: MOTA 53,4 ve 31,6. Dizi ortalaması 45,59 (dört MOTA'nın düz ortalaması); birleşik 47,41: birleşik sonuç büyük dizilere ağırlık verir (Hata 6).

Parametre taraması ve dedektör etkisi:

```
=== 6. max_age ve min_hits taraması (4 dizi birleşik) ===
max_age=1 min_hits=3   MOTA  47.413  IDF1  51.905  HOTA  45.169  DetA  42.996  AssA  47.630  LocA  90.420  IDSW   228  FP    140  FN  40850  Frag 254
max_age=1 min_hits=1   MOTA  48.327  IDF1  52.168  HOTA  45.532  DetA  43.825  AssA  47.498  LocA  90.218  IDSW   294  FP    242  FN  39965  Frag 338
max_age=3 min_hits=3   MOTA  47.420  IDF1  52.068  HOTA  45.299  DetA  42.982  AssA  47.915  LocA  90.415  IDSW   215  FP    141  FN  40856  Frag 258
max_age=5 min_hits=3   MOTA  47.420  IDF1  51.968  HOTA  45.256  DetA  42.978  AssA  47.831  LocA  90.416  IDSW   211  FP    141  FN  40860  Frag 259
max_age=10 min_hits=3  MOTA  47.451  IDF1  52.980  HOTA  46.194  DetA  42.947  AssA  49.849  LocA  90.412  IDSW   184  FP    134  FN  40870  Frag 259
max_age=30 min_hits=3  MOTA  47.475  IDF1  56.199  HOTA  47.928  DetA  42.911  AssA  53.691  LocA  90.416  IDSW   146  FP    133  FN  40890  Frag 264

=== 7. Tespit kalitesi: DPM, FRCNN, SDP (aynı SORT, aynı 0,5 eşik; 02, 05, 09) ===
DPM                    MOTA  17.396  IDF1  20.673  HOTA  18.624  DetA  14.444  AssA  24.060  LocA  80.829  IDSW   213  FP    105  FN  25143
FRCNN                  MOTA  38.212  IDF1  43.835  HOTA  36.884  DetA  34.495  AssA  39.635  LocA  89.021  IDSW   150  FP    130  FN  18765
SDP                    MOTA  46.391  IDF1  45.420  HOTA  37.460  DetA  40.642  AssA  34.720  LocA  86.511  IDSW   350  FP    311  FN  15863
```

- **6. bölüm:** `max_age` 1'den 30'a çıkınca MOTA 47,413'ten 47,475'e (yalnız +0,06) çıkar; IDSW 228'den 146'ya iner; IDF1 51,905'ten 56,199'a, HOTA 45,169'dan 47,928'e çıkar. AssA 47,6'dan 53,7'ye; DetA 43,0'dan 42,9'a. Tespit hiç değişmez, ilişkilendirme düzelir; MOTA bunu göremez. `min_hits = 1`: FN azalır (39965) ama FP 140'tan 242'ye, IDSW 228'den 294'e çıkar.
- **7. bölüm:** dedektör kalitesi sıralaması DPM `\lt` FRCNN `\lt` SDP (DetA 14,4; 34,5; 40,6). MOTA 17,4; 38,2; 46,4. IDF1 ve HOTA'da FRCNN ile SDP yakındır (HOTA 36,9 ve 37,5); SDP daha çok tespit verdiğinden IDSW 350'dir (FRCNN'de 150). MOTA tespite çok güvenir; kimlik karışıklığını (IDSW 350) bastırır. (DPM puanları başka ölçektedir; aynı 0,5 eşiği DPM için adil değildir, yalnız sıralamayı gösterir.)

Kontrollü bozma (05 dizisinin GT'si iz olarak) ve HOTA'nın *α* eğrisi, ardından alıştırma ve sınav denetimi:

```
=== 8. Metrik duyarlılığı: 05 dizisinin GT'sini iz olarak bozmak ===
GT yaya kutusu = 6917 ; kimlik değişimi eklenen iz sayısı: %30 -> 36 ; %100 -> 129
temiz (GT = iz)        MOTA 100.000  IDF1 100.000  HOTA 100.000  DetA 100.000  AssA 100.000  LocA 100.000  IDSW     0  FP      0  FN      0
FN: %10 kutu silindi   MOTA  90.617  IDF1  95.078  HOTA  90.716  DetA  90.617  AssA  90.815  LocA 100.000  IDSW     0  FP      0  FN    649
FP: %10 sahte kutu     MOTA  90.574  IDF1  95.499  HOTA  95.596  DetA  91.386  AssA 100.000  LocA 100.000  IDSW     0  FP    652  FN      0
kimlik: %30 iz değişti MOTA  99.480  IDF1  93.711  HOTA  95.774  DetA 100.000  AssA  91.727  LocA 100.000  IDSW    36  FP      0  FN      0
kimlik: %100 iz değişti MOTA  98.135  IDF1  76.955  HOTA  82.890  DetA 100.000  AssA  68.708  LocA 100.000  IDSW   129  FP      0  FN      0
konum: sigma = %5 boyut MOTA  99.971  IDF1 100.000  HOTA  85.546  DetA  85.455  AssA  85.644  LocA  86.810  IDSW     2  FP      0  FN      0
konum: sigma = %10 boyut MOTA  98.540  IDF1  99.299  HOTA  71.539  DetA  71.369  AssA  71.772  LocA  78.002  IDSW     2  FP     49  FN     50

=== 9. HOTA'nın alfa eğrisi (SORT, 05 dizisi) ===
alfa    :  0.05  0.15  0.25  0.35  0.45  0.55  0.65  0.75  0.85  0.95
HOTA_a  : 0.504 0.503 0.503 0.502 0.498 0.491 0.453 0.392 0.263 0.031
DetA_a  : 0.466 0.465 0.465 0.465 0.461 0.451 0.413 0.342 0.215 0.021
AssA_a  : 0.544 0.544 0.543 0.543 0.538 0.534 0.496 0.449 0.321 0.047
LocA_a  : 0.832 0.832 0.832 0.833 0.835 0.840 0.854 0.876 0.907 0.962
HOTA = ortalama(HOTA_a) = 0.4225 ; DetA ortalaması 0.3843 x AssA ortalaması 0.4654 -> kök = 0.4229 (HOTA'ya eşit değil: kök ortalamadan önce alınır)

=== 10. Alıştırma ve sınav denetimi ===
Alıştırma 1: IoU = [0.6667 0.     0.1111 0.8182] ; maliyet = [0.3333 1.     0.8889 0.1818] ; eşleşme = [0 1] ; toplam maliyet = 0.5152 (öteki eşleşme 1.8889)
Alıştırma 2 (E: kimlik 1 kare 0-9, kayıp 10-14, kimlik 2 kare 15-19): TP 15 FN 5 FP 0 IDSW 1 MOTA 0.7000 | IDTP 10 IDFP 5 IDFN 10 IDF1 0.5714 | DetA 0.7500 AssA 0.4167 HOTA 0.5590
Alıştırma 3 (IoU = 0,9): HOTA_alfa(0,5) = 0.9055 ; HOTA = 0.8579 ; 18/19 x 0.9055 = 0.8579
Sınav 5 (IoU = 0,7): HOTA_alfa(0,5) = 0.9055 ; HOTA = 0.6672 ; 14/19 x 0.9055 = 0.6672
Sınav 3 (kimlik 1 kare 0-11, kimlik 2 kare 12-19): MOTA 0.9500 IDF1 0.6000 HOTA 0.7211

PNG: 0029_sort_parametre.png, 0029_metrik_duyarlilik.png, 0029_hota_alfa.png
```

- **8. bölüm:** GT'yi iz diye verince üç metrik de 100. %10 kutu silinince MOTA 90,6; IDF1 95,1; HOTA 90,7. %10 sahte kutu: MOTA 90,6; IDF1 95,5; HOTA 95,6 (AssA 100: sahte kutular GT izlerinin ilişkilendirmesini bozmaz). Kimliği değiştirme (her iz rastgele bir kareden sonra yeni kimliğe geçer): 129 IDSW ile MOTA yalnız 98,1'e düşer; IDF1 77,0; HOTA 82,9. Konum gürültüsü (*σ* = kutu boyutunun %5'i): MOTA 99,97 ve IDF1 100,0 neredeyse hiç değişmez; HOTA 85,5'e iner. MOTA ve IDF1 konum hatasını görmez; HOTA görür.
- **9. bölüm:** *α* 0,05'ten 0,55'e kadar HOTA\_*α* 0,49-0,50 aralığında kalır (eşleşmeler kolaylıkla geçer); 0,65'ten sonra hızla düşer (0,453; 0,392; 0,263; 0,031). LocA\_*α* artar (0,83 → 0,96): yalnız iyi hizalı kutular TP kalır (seçilim etkisi). HOTA = 0,4225; `√(overline(DetA)·overline(AssA)) = 0,4229`: eşit değil.
- **10. bölüm:** alıştırma ve sınav yanıtlarının sayıları (aşağıda).

![SORT max_age ve min_hits taraması: MOTA, IDF1, HOTA, IDSW ve Frag](gorsel/k2-sek-04.png)

*Şekil 4. Dört MOT17 FRCNN dizisinde (birleşik) `max_age / min_hits` taraması. Solda MOTA neredeyse sabittir, IDF1 ve HOTA yükselir. Sağda IDSW `max_age` ile düşer; `min_hits = 1` hem IDSW'yi hem parçalanmayı artırır (1/1 noktası).*

![Kontrollü bozma: MOTA, IDF1 ve HOTA'nın farklı tepkisi](gorsel/k2-sek-05.png)

*Şekil 5. 05 dizisinin GT'si bozulmuş iz olarak. FN ve FP üç metriği de düşürür; kimlik değişimi MOTA'yı pek düşürmez, IDF1 ve HOTA'yı çok düşürür; konum gürültüsü yalnız HOTA'yı düşürür.*

![HOTA, DetA, AssA ve LocA'nın alfa eğrisi](gorsel/k2-sek-06.png)

*Şekil 6. SORT, MOT17-05-FRCNN: *α* eşiğine göre HOTA\_*α*, DetA\_*α*, AssA\_*α* ve LocA\_*α*. Eğrinin altındaki alan (19 noktanın ortalaması) HOTA'dır. LocA\_*α* yukarı gider: yüksek *α*'da yalnız iyi hizalı kutular TP kalır.*

### Sık yapılan hatalar

**Hata 1: MOTA'ya bakıp takipçiyi "iyi" saymak.** Belirti: iki takipçinin MOTA'sı aynı, ama biri kimlikleri sürekli karıştırır. Neden: MOTA, FN + FP + IDSW'yi eşit sayar ve `N_gt`'ye böler; dedektör FN'si baskındır. Kodda `max_age` 1'den 30'a çıkınca MOTA 47,413 → 47,475, ama IDSW 228 → 146, IDF1 51,9 → 56,2, HOTA 45,2 → 47,9. Düzeltme: MOTA ile birlikte IDF1 ya da HOTA (AssA) rapor et; IDSW ve parçalanmayı ayrıca yaz.

**Hata 2: Ön işlemeyi atlamak (distraktör, bayrak).** Belirti: kendi sayıların TrackEval'den farklı; FP fazla. Neden: MOT17 GT'sinde yaya dışı sınıflar (durağan kişi, otomobildeki kişi, yansıma) ve bayrağı 0 olan kutular var; 05 dizisinde 339, 09 dizisinde 4036 distraktör kutusu. Bu kutulara eşleşen takipçi kutuları sahte sayılmaz, çıkarılır. Düzeltme: önce bütün GT'ye *S* ≥ 0,5 ile eşle, distraktöre düşenleri at, sonra yaya ve bayrak 1 olanları tut. Kodda `hazirla`; sonuç TrackEval ile aynı.

**Hata 3: Dizi ortalamasını birleşik sonuç sanmak.** Belirti: "MOTA 45,59" ile "MOTA 47,41" arasında tutarsızlık. Neden: birleşik MOTA sayaçları toplar (1 − 41218/78380); dizi MOTA'larının düz ortalaması her diziye eşit ağırlık verir. HOTA için AssA ve LocA, TP ile ağırlıklanır. Düzeltme: hangisini rapor ettiğini yaz; karşılaştırmada aynı kuralı kullan.

**Hata 4: Kökü ortalamadan sonra almak.** Belirti: HOTA `√(overline(DetA)·overline(AssA))` ile hesaplanınca yanlış sayı. Neden: HOTA, `√(DetA_α AssA_α)` değerlerinin *α* üzerinden ortalamasıdır. Kodda 05 dizisi: HOTA 0,4225; ortalamalardan kök 0,4229. Düzeltme: önce her *α* için kök, sonra ortalama.

**Hata 5: İki ayrı eşiği karıştırmak.** Belirti: "IoU eşiğini 0,5'e çıkardım, takip bozuldu." Neden: SORT'un IoUₘᵢₙ eşiği ilişkilendirme içindir (0,3). Değerlendirme eşiği *α* GT ile iz arasındadır (MOTA ve IDF1'de 0,5; HOTA'da 0,05-0,95 ortalaması). İkisi birbirinden bağımsızdır. Düzeltme: iki eşiği ayrı değişken adlandır (`iou_esik`, `alfa`).

**Hata 6: max\_age ve min\_hits'i boşluktan bağımsız seçmek.** Belirti: örtülmeden sonra kimlik değişir ya da iz iki üç kare çıktıya dönmez. Neden: boşluk *g* kare ise `max_age` ≥ *g* gerekir; `min_hits` dönüşte `min_hits - 1` kare daha FN ekler. Oyuncakta (5 karelik örtülme): `max_age` 4 iken IDSW 1, 5 iken 0; `min_hits` 3 iken FN 7, 1 iken 5. Gerçek veride `min_hits = 1` FP'yi 140'tan 242'ye çıkarır. Düzeltme: boşluk dağılımına bak, `max_age`'i metrikle tara; `max_age` büyüdükçe yanlış tahminin eşleşme riskini de izle.

**Hata 7: Kutu biçimini karıştırmak.** Belirti: IoU hep sıfıra yakın; hiçbir iz eşleşmez. Neden: MOT dosyaları (*x*, *y*, *w*, *h*) sol üst köşe + boyut yazar; SORT içi ve IoU köşe (*x*₁, *y*₁, *x*₂, *y*₂) ister. Yarısı bu biçimde olan bir veri, IoU'yu anlamsız yapar. Düzeltme: okurken ve yazarken tek dönüşüm işlevi kullan (kodda `oku_gt`, `oku_tespit`, `yaz_iz`) ve bir karede IoU matrisine bak.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** 200 GT kutusu olan bir dizide takipçi 20 FN, 10 FP ve 5 IDSW üretti. MOTA nedir?

a) 0,850

b) 0,825

c) 0,900

d) 0,175

**Soru 2.** Bir takipçide *IDTP* = 60, *IDFP* = 20, *IDFN* = 40. IDF1 nedir?

a) 0,750

b) 0,600

c) 0,667

d) 0,500

**Soru 3.** GT tek nesne, 20 kare. Takipçi kimlik 1 ile 12 kare, sonra kimlik 2 ile 8 kare izliyor; konum kusursuz, hiç FN ya da FP yok. (MOTA, IDF1, HOTA) hangisidir?

a) 0,95; 0,60; 0,721

b) 0,95; 0,60; 0,600

c) 0,60; 0,95; 0,721

d) 0,95; 0,52; 0,721

**Soru 4.** Bir nesne 4 kare örtülüyor (tespit yok), sabit hızla ilerliyor ve sonra çıkıyor. SORT'ta (iz, `gecen > max_age` olunca silinir) kimliğin korunması için en küçük `max_age` nedir?

a) 1

b) 3

c) 5

d) 4

**Soru 5.** Kusursuz kimlikli bir takipçinin (HOTA\_*α* = 0,9055, *α* ≤ 0,5 için) her TP'sinde IoU tam 0,7. HOTA ne olur? (*α* değerleri 0,05, 0,10, ..., 0,95)

a) 0,9055

b) 0,667

c) 0,634

d) 0,758

### Kendin yap

1. **Macar eşlemesi.** İz tahminleri *b̂*₁ = (0, 0, 10, 10), *b̂*₂ = (10, 0, 20, 10); tespitler *d*₁ = (2, 0, 12, 10), *d*₂ = (11, 0, 21, 10). IoU matrisini, 1 − IoU maliyetini ve Macar eşlemesini bul. Eşik 0,3 ile hangi çiftler kalır? **Cevap:**  *b̂*₁-*d*₁: kesişim (10 − 2)·10 = 80; birleşim 200 − 80 = 120; IoU = 0,6667. *b̂*₁-*d*₂: `11 \gt 10`, kesişim 0. *b̂*₂-*d*₁: kesişim (12 − 10)·10 = 20; birleşim 200 − 20 = 180; 0,1111. *b̂*₂-*d*₂: kesişim (20 − 11)·10 = 90; birleşim 110; 0,8182. Maliyet `[0,3333 1; 0,8889 0,1818]`. İki eşleme: (1 → 1, 2 → 2): 0,3333 + 0,1818 = 0,5152; (1 → 2, 2 → 1): 1 + 0,8889 = 1,8889. Macar ilkini seçer. IoU 0,6667 ve 0,8182 eşiği geçer; iki iz de güncellenir. Kod (10. bölüm) aynı sayıları verir.
2. **Üç metrik.** E takipçisi: GT tek nesne, 20 kare. E, kimlik 1 ile kare 0-9'u, kimlik 2 ile kare 15-19'u izliyor; kare 10-14'te hiçbir şey yok. Konum kusursuz. MOTA, IDF1 ve HOTA'yı hesapla. **Cevap:**  *TP* = 15, *FN* = 5, *FP* = 0; kare 15'te kimlik 1'den 2'ye: *IDSW* = 1. MOTA = 1 − (5 + 0 + 1)/20 = 0,70. IDF1: `c_g1 = 10`, `c_g2 = 5`. *g* kimlik 1'le eşleşir: *IDTP* = 10, *IDFN* = 10, *IDFP* = 5 (kimlik 2). IDF1 = 20/(20 + 5 + 10) = 0,5714. HOTA: DetA = 15/20 = 0,75. Kimlik 1 TP'leri: *A* = 10/(20 + 10 − 10) = 0,5; kimlik 2 TP'leri: *A* = 5/(20 + 5 − 5) = 0,25. AssA = (10·0,5 + 5·0,25)/15 = 6,25/15 = 0,4167. HOTA = √(0,75·0,4167) = √(0,3125) = 0,5590. Kod: 0,7000; 0,5714; 0,5590.
3. ***α* etkisi.** B takipçisinin (kimlik 1: 18 kare, kimlik 2: 2 kare, `HOTA_α = 0,9055`) her TP'sinde IoU tam 0,9 ise HOTA ne olur? **Cevap:**  *α* ≤ 0,90 için 18 değerde (0,05 ... 0,90) eşleşme sürer; `HOTA_α = 0,9055`. *α* = 0,95 için TP yok, `HOTA_α = 0`. HOTA = (18/19)·0,9055 = 0,8579. Kod (10. bölüm): 0,8579.

## Konu 3: Metrik öğrenme: üçlü kayıp ve açısal marj

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 0011).** NT-Xent kaybında gömmeler neden L2 ile normalleştirilir ve sıcaklık *τ* ne yapar?

**Soru 2.** Soru 2 (Aşama 2, Ders 0022): t-SNE ya da UMAP haritasında iki kümenin arasındaki uzaklığa ve kümenin kapladığı alana bakıp ne söyleyebilirsin?

**Soru 3 (Ders 0014).** iki birim vektör *a*, *b* arasında ‖*a* − *b*‖² ile cos *θ* arasındaki bağıntı nedir? *θ* = 60° için ‖*a* − *b*‖² kaç çıkar?

### Neden gerekli

Sınıflandırıcı kapalı kümeyi çözer: sınıf kümesi {1, …, *C*} eğitimde sabittir; son katman *C* satırlı bir ağırlık matrisidir ve test girdisi bu *C* sınıftan birine düşer. Gerçek sorunların çoğu açık kümedir. Bir güvenlik kamerasında kişi, bir mağazada ürün, bir şehirde araç: sınıf sayısı binlerce, her gün yenileri gelir ve çoğu eğitimde hiç görülmemiştir. Soru "bu hangi sınıf?" değil, "bu iki görüntü aynı kimlik mi?" sorusudur.

Metrik öğrenme bu soruyu doğrudan eğitir: her görüntüyü bir gömme uzayına *f*(*x*) ∈ ℝᵈ taşıyan ve aynı kimliklerin yakın, farklı kimliklerin uzak olduğu bir uzaklık öğrenir. Eğitimde görülmeyen kimlik için sınıf eklemek gerekmez; yeni görüntünün gömmesini hesaplar, galeriye en yakın komşuyu arar ve eşik koyarsın. Bu derste kurduğumuz iki araç ailesi sonraki iki dersin temelidir:

- **Çift ve üçlü kayıplar** uzaklığı doğrudan sınırlar (FaceNet §3.1). Hangi örnek çiftinin eğitime katılacağı (madencilik) başarıyı belirler.
- **Açısal marj kayıpları** (CosFace, ArcFace) sınıflandırma kaybına marj ekler; gömme yine açıyla ölçülür ve açık küme için de çalışır (ArcFace §3.1).

Ders 0031'de aynı kayıplarla yeniden tanıma (ReID) temel çizgisini kuracağız; Ders 0032'de takipçinin görünüm maliyeti bu gömmeden gelecek. Bu yüzden iki kaybın nerede iyi, nerede kırılgan olduğunu sayıyla öğrenmek gerekiyor.

### Sezgi

Üçlü kayıp üç görüntüye bakar: çapa (anchor) *a*, aynı kimlikten pozitif *p*, başka kimlikten negatif *n*. İstenen: *p*, çapaya negatiften en az bir marj *α* kadar daha yakın olsun. Birim küre üzerinde, çapa 0 derecede ve pozitif 40 derecedeyse negatifin nerede durduğu üç ayrı durum yaratır:

![Birim çember üzerinde çapa 0 derece, pozitif 40 derece ve dört negatif; sağda karesel uzaklık ekseninde zor, yarı zor ve kolay bölgeler](gorsel/k3-sek-01.png)

*Şekil 1. Üçlü kaybın üç bölgesi (FaceNet §3.1, denklem 1-3 ve §3.2, denklem 4). Sol: çapa 0°, pozitif 40°; dört negatif aynı çember üzerindedir. Sağ: aynı negatiflerin çapaya karesel uzaklığı; yarı zor negatifler pozitiften uzak ama marjın içindedir. Sayılar Bölüm 1 ve Elle örnek A'dadır.*

Zor negatif pozitiften bile yakındır; kayıp *α*'dan büyüktür. Yarı zor negatif pozitiften uzak ama *α* içindedir; kayıp (0, *α*) aralığındadır. Kolay negatif zaten yeterince uzaktır; kayıp sıfırdır ve gradyan taşımaz. Eğitimin ilerlemesi yalnız ilk iki bölgedeki üçlülere bağlıdır. Rastgele seçilen üçlülerin çoğu kolay olur; öğrenme durur. Madencilik, bu üçlüleri bulma işidir.

Açısal marj kayıpları başka bir yoldan gelir. Sınıflandırıcının son katmanı her sınıf için bir ağırlık vektörü *W*ⱼ tutar; vektörler ve gömmeler normalleştirilince logit yalnız açıya bağlı olur: *s* cos *θ*ⱼ. Marj, doğru sınıfın logit'ini *yapay olarak küçültür*; ağ doğru sınıfı yine kazanmak için gömmeyi sınıf merkezine daha da yaklaştırır. Marjın açıya mı yoksa kosinüse mi eklendiği, karar sınırının geometrisini değiştirir.

![İkili durumda karar sınırının açısal boşluğu: softmax sıfır, ArcFace sabit 28,65 derece, CosFace t1 arttıkça 49 dereceden 20 dereceye düşer](gorsel/k3-sek-02.png)

*Şekil 2. İkili durumda karar sınırının açısal boşluğu (ArcFace §3.1, Şekil 5'in sayısal karşılığı). ArcFace'te boşluk her açıda sabit *m*; CosFace'te kosinüsteki sabit marj, açıya çevrilince *θ*₁ küçükken büyük, büyükken küçük boşluk verir. Sayılar Bölüm 4'te.*

Şekil 2'nin okunuşu: çıktısı kolay örneklerde (*θ*₁ küçük) CosFace çok büyük bir açısal marj ister, zor örneklerde (*θ*₁ büyük) daha küçük. ArcFace marjı her yerde aynı tutar ve marjın birimi doğrudan açıdır (geodezik uzaklık). Makale bu özelliği ArcFace'in geometrik üstünlüğü olarak sunar; Bölüm 7'deki deney bunun küçük ölçekte ne kadar işe yaradığını ölçer.

![İki eğitim yolu: PK batch gömmeye, ardından ya uzaklık matrisi ve batch-hard madencilik ile üçlü kayıp, ya da sınıf ağırlıkları, marj ve ölçek ile softmax](gorsel/k3-sek-03.png)

*Şekil 3. İki eğitim yolu aynı gömmeyi üretir. Üçlü yol örnekler arası uzaklıkları (batch içi) kullanır; açısal marj yolu her örneği sınıf vekillerine karşı softmax ile eğitir. İkisi de PK batch'i ile beslenir (bu derste adil karşılaştırma için).*

### Matematik: adım adım

**Gösterim.** `f_ϕ: 𝒳 → ℝ^d` ağdır; gömme `e = f_ϕ (x)/‖f_ϕ (x)‖_2` birim küre *S*ᵈ⁻¹ üzerindedir (*d* = 128). *y* sınıf (kimlik) etiketidir. *a*, *p*, *n* çapa, pozitif, negatif; *d*ₐₚ² = ‖*e*ₐ − *e*ₚ‖₂². [*z*]₊ = max(0, *z*). *B* batch boyutu; *P* sınıf sayısı, *K* sınıf başına görüntü (*B* = *PK*). *C* eğitim sınıfı sayısı, *W*ⱼ ∈ ℝᵈ sınıf *j*'nin ağırlığı, *θ*ⱼ gömme ile *W*ⱼ arasındaki açı. Marjlar: *α* (üçlü, karesel uzaklıkta), *m* (açısal).

#### 1. Kapalı küme ve açık küme

Sınıflandırıcı `ŷ = arg max_(j≤C) W_j^T h + b_j` kararını verir. Çıktı *C* sınıftan biridir; yeni bir kimlik için yeni satır ve yeniden eğitim gerekir. Açık küme tanımada sorgu *x* ve galeri {*x*ₖ} vardır; sınıflar eğitimde görülmemiş olabilir. Karar uzaklıkla verilir:

![Formül: \text{aynı kimlik} \iff \|e(x) - e(x_k)\|_2^2 \le \tau, \qquad \hat k = \arg\min_k \|e(x) - e(x_k)\|_2^2.](gorsel/k3-form-01.png)

Eşik *τ* doğrulamada (iki görüntü aynı mı?), arg min aramada (galeride kim en yakın?) kullanılır. Uzayın bu işe yaraması için eğitimde *uzaklığın kendisi* şekillenmelidir. Sınıflandırma kaybı bunu dolaylı yapar ve görülmeyen sınıflarda ne kadar işe yaradığı ölçülmedikçe bilinmez; Bölüm 7 ölçer.

#### 2. Marjlı çift kaybı

En yalın uzaklık kaybı çiftlere bakar. *t*ᵢⱼ = 1 aynı kimlik, 0 farklı kimlik olsun. Aynı çifti yaklaştır; farklı çifti bir *μ* uzaklığına kadar uzaklaştır, *μ*'dan öteye bakma:

![Formül: L_{\text{çift}} = t_{ij}\, d_{ij}^2 + (1 - t_{ij})\,\big[\mu - d_{ij}\big]_+^2, \qquad d_{ij} = \|e_i - e_j\|_2.](gorsel/k3-form-02.png)

Gradyan: pozitif çift için ∂*L*/∂*e*ᵢ = 2(*e*ᵢ − *e*ⱼ) (*e*ᵢ *e*ⱼ'ye doğru çekilir). Negatif çift için `d_(ij) < μ` ise ∂*L*/∂*e*ᵢ = −2(*μ* − *d*ᵢⱼ)(*e*ᵢ − *e*ⱼ)/*d*ᵢⱼ (itilir), *d*ᵢⱼ ≥ *μ* ise sıfır. Kusur: *μ* *mutlak* bir uzaklıktır. Her sınıfın iç yayılımı aynı olmadığından tek *μ* çoğu sınıf için ya çok sıkı ya çok gevşektir. FaceNet bunu söyler: çift kaybı yalnız çiftleri karşılaştırır; üçlü kayıp ise *göreli* bir uzaklık kısıtı koyar (FaceNet §2).

#### 3. Üçlü kayıp (FaceNet §3.1, denklem 1-3)

İstenen kısıt (denklem 1): her (*a*, *p*, *n*) için

![Formül: \|e_a - e_p\|_2^2 + \alpha \lt \|e_a - e_n\|_2^2.](gorsel/k3-form-03.png)

İhlal edilen kısıt cezalandırılır; sağlanan kısıt ceza getirmez (denklem 3):

![Formül: \ell(a, p, n) = \big[\, d_{ap}^2 - d_{an}^2 + \alpha \,\big]_+, \qquad L = \sum_{i=1}^{N} \ell(a_i, p_i, n_i).](gorsel/k3-form-04.png)

Üç bölge, *d*ₐₙ² eksenindeki konuma göre (Şekil 1):

- **Kolay:** *d*ₐₙ² ≥ *d*ₐₚ² + *α*. ℓ = 0; gradyan yok.
- **Yarı zor (semi-hard):** `d_(ap)^2 < d_(an)^2 < d_(ap)^2 + α`. `0 < ℓ < α`. FaceNet bunları şöyle tanımlar: çapadan pozitiften daha uzak, ama kareli uzaklık pozitife yakın olduğu için hâlâ zor; negatif marjın içindedir (§3.2, denklem 4).
- **Zor:** *d*ₐₙ² ≤ *d*ₐₚ². ℓ ≥ *α*. Negatif pozitiften yakın ya da eşit.

Birim vektörlerde *d*² = 2 − 2 cos *θ* (Soru 3). Kısıt cos *θ*ₐₚ − cos *θ*ₐₙ > *α*/2 olur: *α* = 0,2 kosinüste 0,1 fark ister. Üst sınır: *d*² ≤ 4 (zıt yönler), bu yüzden *α* ne kadar büyük olursa olsun gerçekleşebilir fark sınırlıdır (bölüm 12).

#### 4. Gradyan

Etkin bir üçlüde (ℓ > 0) karesel uzaklığın gradyanı ∇ᵤ‖*u* − *v*‖² = 2(*u* − *v*) olduğundan:

![Formül: \nabla_{e_a}\ell = 2(e_a - e_p) - 2(e_a - e_n) = 2(e_n - e_p), \quad \nabla_{e_p}\ell = -2(e_a - e_p), \quad \nabla_{e_n}\ell = 2(e_a - e_n).](gorsel/k3-form-05.png)

Okuma: çapa, *e*ₚ − *e*ₙ yönüne gider; pozitif çapaya yaklaşır; negatif çapadan uzaklaşır. Kosinüs biçiminde (*d*² = 2 − 2*e*ₐᵀ*e*ₚ) aynı ifade çıkar, çünkü `∇_(e_a) (−2e_a^T e_p + 2e_a^T e_n) = 2(e_n − e_p)`. Birim küre kısıtı ek olarak gradyanı teğet düzleme izdüşürür.

**Çöküş noktası.** *e*ₐ = *e*ₚ = *e*ₙ ise ℓ = *α* ve gradyan 2(*e*ₙ − *e*ₚ) = 0, −2(*e*ₐ − *e*ₚ) = 0, 2(*e*ₐ − *e*ₙ) = 0: hepsi sıfırdır. Yani tek noktaya çökmüş bir gömme, karesel uzaklıklı üçlü kaybın *durağan noktasıdır*. FaceNet en zor negatifi almanın erken eğitimde kötü yerel en küçüklere, hatta çökmüş modele (*f*(*x*) = 0) yol açabildiğini bildirir ve yarı zor negatifi bunun çaresi olarak önerir (§3.2). Kod bölüm 3 durağan noktayı doğrular.

#### 5. Batch-hard madenciliği: türetme

*B* örneklik batch'te bütün üçlüleri taramak *O*(*B*³) iştir. Çapa *a* için en kötü üçlüyü düşün: pozitif kümesi `P(a)`, negatif kümesi 𝒩(*a*). [·]₊ artan olduğundan ve *d*ₐₚ² yalnız *p*'ye, *d*ₐₙ² yalnız *n*'ye bağlı olduğundan, *p* ve *n* üzerindeki maksimum ayrılır:

![Formül: \max_{p \in \mathcal{P}(a),\, n \in \mathcal{N}(a)} \big[d_{ap}^2 - d_{an}^2 + \alpha\big]_+ = \Big[\max_{p \in \mathcal{P}(a)} d_{ap}^2 - \min_{n \in \mathcal{N}(a)} d_{an}^2 + \alpha\Big]_+.](gorsel/k3-form-06.png)

Sol taraf `|P||N|` üçlüyü tarar; sağ taraf iki *O*(*B*) taramadır. Bütün batch için kayıp, çapa ortalamasıdır:

![Formül: L_{\text{bh}} = \frac{1}{B}\sum_{a=1}^{B} \Big[\max_{p \in \mathcal{P}(a)} d_{ap}^2 - \min_{n \in \mathcal{N}(a)} d_{an}^2 + \alpha\Big]_+.](gorsel/k3-form-07.png)

Matris biçimi: *D* = 2·**11**ᵀ − 2*EE*ᵀ (*B*×*B*); aynı sınıf maskesi `M_ab = [y_a = y_b]`. En zor pozitif: *M* ve köşegen dışı elemanların satır maksimumu. En zor negatif: `\lnot M` elemanlarının satır minimumu. Bellek *O*(*B*²). Gradyan çapa başına yalnız üç örneğe gider: çapa, en zor pozitif, en zor negatif (Bölüm 4). Bu gradyan seyrekliğinin iki yüzü vardır: işe yarar sinyali yoğunlaştırır, ama tek bir yanlış etiket ya da aykırı değer en zor örnek olarak bütün çapanın gradyanını belirler. FaceNet aynı kaygıyı belirtir: bütün eğitim kümesinde argmin/argmax almak yanlış etiketli ya da kötü çekilmiş görüntüleri en zor pozitif ve negatif yapar (§3.2).

#### 6. Yarı zor madencilik (FaceNet §3.2)

FaceNet en zor pozitifi seçmez: batch'teki *bütün* çapa-pozitif çiftlerini kullanır (daha kararlı ve başlangıçta biraz daha hızlı; makalede yan yana karşılaştırması yoktur). Negatif için denklem 4'ü sağlayanlardan en yakınını alır:

![Formül: n^\star(a, p) = \arg\min_{n:\; d_{ap}^2 \lt d_{an}^2} d_{an}^2, \qquad L_{\text{yz}} = \frac{1}{|\{(a,p)\}|}\sum_{(a,p)} \big[d_{ap}^2 - d_{an^\star}^2 + \alpha\big]_+.](gorsel/k3-form-08.png)

Böyle bir negatif yoksa (hepsi pozitiften yakın ya da eşit) uygulamalar en uzak negatifi alır; bu seçim çiftin kaybını en küçük bırakır. Seçim makalede yazılı değildir; kod bunu açıkça yapar ve Elle örnek B'de iki çift bu dala girer (ve kaybı olan tek çiftler onlardır). Yarı zor seçimin gerekçesi FaceNet'e göre şudur: en zor negatif yanlış etiketli ya da aykırı görüntüler olabilir ve erken eğitimde çöküşe götürür; yarı zor negatif pozitiften uzak olanlar arasında en yakınıdır ve bu riski taşımaz (§3.2). Bu derste ölçeriz: aynı ağ ve aynı batch ile batch-hard çöker, yarı zor çökmez (Bölüm 7).

#### 7. PK örnekleme ve batch yapısı

Rastgele bir batch'te çoğu sınıfın tek örneği olur; çapanın pozitifi yoktur. Çözüm: her batch'e *P* sınıf, sınıf başına *K* görüntü koy. FaceNet batch başına kimlik başına yaklaşık 40 yüz alır (§3.2). Üçlü sayısı:

![Formül: B = PK,\qquad \#\text{üçlü} = \underbrace{PK}_{\text{çapa}} \cdot \underbrace{(K-1)}_{\text{pozitif}} \cdot \underbrace{(P-1)K}_{\text{negatif}}.](gorsel/k3-form-09.png)

*P* = 2, *K* = 3 için 6·2·3 = 36. Dersin deneyinde *P* = 16, *K* = 8, *B* = 128: 128·7·120 = 107 520 üçlü. Aynı sayıda örnekle rastgele batch'in verdiği geçerli üçlü sayısı çok daha azdır. *K* büyükse pozitif havuzu geniştir ama sınıf çeşitliliği (*P*) küçülür; *P* büyükse negatif çeşitliliği artar. Bu derste açısal marj kayıpları da aynı PK batch'iyle eğitilir; fark yalnız kayıpta olsun diye.

#### 8. L2 normalizasyon ve normalize softmax (ArcFace §3.1, denklem 1-2)

Softmax kaybı (denklem 1): `L_1 = −log(e^(W_y^Tx+b_y)/Σ_(j=1)^C e^(W_j^Tx+b_j))`. Yanlılığı sıfırlayıp logit'i açılır: *W*ⱼᵀ*x* = ‖*W*ⱼ‖‖*x*‖cos *θ*ⱼ. Ağırlığı ‖*W*ⱼ‖ = 1 ve gömmeyi ‖*x*‖ = *s* yapınca logit yalnız açıya bağlıdır (denklem 2):

![Formül: L_2 = -\log \frac{e^{s\cos\theta_y}}{e^{s\cos\theta_y} + \sum_{j \ne y} e^{s\cos\theta_j}}.](gorsel/k3-form-10.png)

Gömmeler yarıçapı *s* olan hiperküre üzerinde dağılır. Karar yalnız açıya bakar; uzunluk bilgi taşımaz. `cos θ_y`'ye gradyan: `∂L_2/∂cos θ_y = −s(1 − p_y)`, burada `p_y` softmax olasılığıdır. Yani ölçek *s* gradyanı doğrudan çarpar.

***s* neden gerekir?** cos *θ* ∈ [−1, 1] olduğundan logit aralığı 2*s* ile sınırlıdır. En iyi durumda doğru sınıf `cos θ_y = 1`, diğer *C* − 1 sınıf cos *θ*ⱼ = −1 olsun (bütün sınıfların birbirine zıt olması mümkün değildir; bu alt sınır gevşektir). Kayıp en az

![Formül: L_{\min}(s, C) \ge \ln\!\big(1 + (C - 1)\,e^{-2s}\big).](gorsel/k3-form-11.png)

Bu bir *kayıp tabanıdır*: *s* = 1, *C* = 50 için ln(1 + 49*e*⁻²) = 2,0323. Ölçek küçükse kayıp hiç sıfıra yaklaşamaz; softmax doğru sınıfa yüksek olasılık veremez. *s* büyüdükçe taban kaybolur (Bölüm 5 tablosu). Ders 0011'deki NT-Xent ile bağ: orada *τ* ile bölünen kosinüs, burada *s* cos *θ*. *s* = 1/*τ*. Fark: NT-Xent'te paydadaki diğer terimler *diğer görüntülerdir*; burada paydadaki diğer terimler *sınıf ağırlıklarıdır* (vekiller).

#### 9. Açısal marj: CosFace ve ArcFace (ArcFace §3.1, denklem 3-4)

Marj, doğru sınıfın logit'ine uygulanır; diğer logit'ler *s* cos *θ*ⱼ kalır. ArcFace toplamsal açısal marjı (denklem 3):

![Formül: L_3 = -\log \frac{e^{s\cos(\theta_y + m)}}{e^{s\cos(\theta_y + m)} + \sum_{j \ne y} e^{s\cos\theta_j}}.](gorsel/k3-form-12.png)

Makale üç marjı tek çatıda birleştirir (denklem 4): cos(*m*₁*θ* + *m*₂) − *m*₃. SphereFace (*m*₁ > 1, 0, 0), ArcFace (1, *m*₂, 0), **CosFace** (1, 0, *m*₃): hedef logit `cos θ_y − m_3` olur, yani marj kosinüs uzayında çıkarılır. Makalenin deney bölümü ölçeği *s* = 64, ArcFace marjını *m* = 0,5 (radyan) alır; CosFace için en iyi değer 0,35'tir (tablolardaki "CosFace (0.35)" satırı). Bu derste *s* = 30 kullanıyoruz (Bölüm 7).

Bütün bu marjlar doğru sınıf logit'ini cezalandırır; fark hedef logit eğrisinin başlangıç noktası, bitiş noktası ve eğimidir (§3.1, "Numerical Similarity"). Tablo (Bölüm 4 çıktısı):

![Tablo](gorsel/k3-tab-01.png)

**Tek tuzak.** cos fonksiyonu [0, *π*] üzerinde azalandır; *θ* + *m* > *π* olunca cos(*θ* + *m*) artmaya başlar. Marj bu bölgede hedef logit'i yükseltir; ceza ters çalışır. Yaygın uygulama (makalede yazılı değil): cos *θ* ≤ cos(*π* − *m*) ise hedef logit'i cos *θ* − *m* sin *m* yap. Bu kural süreksizdir (eşikte cos *π* = −1'den −cos *m* − *m* sin *m*'e atlar (*m* = 0,5 için −1,000'dan −1,117'ye)), ama monotonluğu geri getirir. Kod bölüm 5'te 150°-179° aralığında doğrular.

#### 10. Karar sınırı: iki sınıf, açı uzayı

İki sınıf ve doğru sınıfı 1 olan bir örnek; açılar *θ*₁, *θ*₂ ∈ [0, *π*]. Normalize softmax'ta karar sınırı *s* cos *θ*₁ = *s* cos *θ*₂, yani *θ*₁ = *θ*₂. Marjlı kayıp, doğru sınıfın *marjlı* logit'inin de diğerini geçmesini ister.

- **ArcFace:** cos(*θ*₁ + *m*) > cos *θ*₂, cos azalan ve *θ*₁ + *m* ≤ *π* olduğu için `θ_1 + m < θ_2`. Açısal boşluk *θ*₂ − *θ*₁ > *m*: *θ*₁'den bağımsız sabit. *m* = 0,5 rad = 28,65°.
- **CosFace:** cos *θ*₁ − *m* > cos *θ*₂ ⇒ *θ*₂ > arccos(cos *θ*₁ − *m*). Boşluk *g*(*θ*₁) = arccos(cos *θ*₁ − *m*) − *θ*₁ açıya bağlıdır. *θ*₁ = 0: *g* = arccos(1 − *m*) = arccos(0,65) = 49,46°. *θ*₁ büyüdükçe *g* düşer; *θ*₁ = 80° için 20,16°. Birinci mertebe: *g* ≈ *m*/sin *θ*₁ radyan (arccos türevi −1/√(1 − *x*²)); *θ*₁ = 60° için 0,35/0,866 = 0,404 rad = 23,2°, kesin değer 21,37°.

Anlamı: CosFace küme merkezine çok yakın (kolay) örnekten büyük açısal boşluk ister; ArcFace her açıda aynı. İki ayarın *θ*₁ = 30°'de neredeyse aynı boşluğu verdiğine dikkat: 28,93° ve 28,65°. Karşılaştırma için bu iki *m* değeri bu yüzden birlikte anılır. Makalenin iddiası (Şekil 5): ArcFace'in boşluğu tüm aralıkta sabit doğrusaldır; CosFace'inki doğrusal değildir.

#### 11. Vekil kaybı ve batch boyutundan bağımsızlık

Üçlü kaybın örnek başına terimi, batch'teki diğer örneklere bağlıdır: en zor negatif başka bir örnektir. Batch'i küçültürsen negatif havuzu küçülür ve en zor negatif *değişir* (Bölüm 6 çıktısı). Vekil (proxy) tabanlı kayıplar sınıfı temsil eden öğrenilen bir nokta *P*ⱼ tutar; bütün örnekler bu *C* noktaya karşı karşılaştırılır. Proxy-NCA (bu derste biçimi burada tanımlanır; makalesi bu dizinin kaynak notunda yoktur):

![Formül: L_{\text{proxy}}(x) = -\log\frac{\exp\!\big(-s\,\|e - \hat P_y\|^2\big)}{\sum_{j \ne y}\exp\!\big(-s\,\|e - \hat P_j\|^2\big)}, \qquad \hat P_j = P_j/\|P_j\|.](gorsel/k3-form-13.png)

Paydada pozitif vekil yoktur; payı küçültmek ile paydayı büyütmek ayrılmıştır. Terim yalnız *x*'e ve *C* vekile bağlıdır; batch'te kim olduğuna bağlı değildir. İki sonuç: (i) bir örneğin kaybı batch boyutundan ve bileşiminden bağımsızdır; küçük batch ile de eğitilebilir; (ii) vekil sayısı *C* ile büyür; çok büyük *C* bellekte ve softmax maliyetinde yük olur. Normalize softmax'ta *W*ⱼ tam olarak bu vekil rolünü oynar (kosinüs biçimiyle). ArcFace'in *W*'si, Proxy-NCA'nın *P*'sinin açısal marjlı eşdeğeridir.

#### 12. Gömme çöküşü ve marj seçimi

**Çöküş**, bütün gömmelerin (ya da çoğunun) küçük bir bölgeye yığılması demektir. Bölüm 4'te gördük: tek nokta, üçlü kaybın durağan noktasıdır. Belirtisi: bütün çiftlerin ortalama kosinüsü 1'e yakın; kayıp *α*'ya yakın düz çizgi; etkin üçlü oranı yüksek kalır. Açısal marjlı kayıplarda çöküş yapısal olarak zordur: sınıf ağırlıkları ayrı yönlere bakar ve gömmeler kendi sınıf ağırlığına çekilir. Bölüm 7'de bu doğrulanır: marjlı koşulların hiçbirinde ortalama kosinüs 0,73'ü aşmadı, batch-hard'ın üç koşulunda 1,000 çıktı.

**Marj *α* ne olmalı?** Çok küçükse üçlüler çabuk "kolay" olur, etkin oran düşer, öğrenme yavaşlar. Çok büyükse kısıt sağlanamaz. Üst sınır: *C* sınıf merkezi birim küre üzerinde en iyi durumda düzgün bir simpleks oluşturur; ikisi arası kosinüs −1/(*C* − 1). Pozitifler merkeze çökmüşse (*d*ₐₚ² = 0), negatif uzaklığı *d*ₐₙ² = 2 + 2/(*C* − 1) olur. Dolayısıyla

![Formül: \alpha \le 2 + \frac{2}{C-1}\quad\text{(\(P\) sınıflı batch için \(C \to P\))}.](gorsel/k3-form-14.png)

*P* = 16 için 2,133. *α* bunun yakınına çıkarsa kısıt yalnız mükemmel kümelemeyle sağlanır; eğitim sırasında hep etkin kalır. Açısal marjda aynı uyarı geçerlidir: *m* çok büyükse `θ_y + m > π` bölgesi geniş olur ve eğitim zorlaşır. Bölüm 7 bunu sayıyla gösterir: ArcFace *m* = 0,5 12 epoch'ta eğitim kaybını 10,30'da bırakır, *m* = 0,3 için 5,96'dır.

#### 13. Değerlendirme: Recall@K, mAP@R, doğrulama

Sorgu kümesi = galeri kümesidir; her sorgunun kendisi galeriden çıkarılır (yoksa en yakın komşu kendisi olur). Sorgu *q* için galeriyi kosinüs benzerliğine göre sırala; `rel_q (i) = 1` ise *i*. komşu *q* ile aynı sınıftandır.

![Formül: \text{Recall@}K = \frac{1}{|Q|}\sum_{q}\Big[\max_{i \le K}\mathrm{rel}_q(i) = 1\Big],\qquad \mathrm{AP@}R_q = \frac{1}{R_q}\sum_{i=1}^{R_q} P_q(i)\,\mathrm{rel}_q(i),\quad P_q(i) = \frac{1}{i}\sum_{k \le i}\mathrm{rel}_q(k).](gorsel/k3-form-15.png)

`R_q` sorgunun galerideki aynı sınıf sayısıdır (burada 99). mAP@R, `AP@R_q`'nun sorgular üzerinden ortalamasıdır. Recall@K yalnız ilk doğru eşleşmeye bakar; mAP@R bütün doğru eşleşmelerin sıralamasına bakar, bu yüzden daha sert bir ölçüdür.

**Doğrulama (verification).** Bütün `i < j` çiftleri için kosinüs *c*ᵢⱼ hesaplanır; aynı sınıf çifti pozitif, farklı sınıf çifti negatif. Eşik *τ* için doğru kabul oranı TAR(*τ*) = *P*(*c* > *τ* | aynı), yanlış kabul oranı FAR(*τ*) = *P*(*c* > *τ* | farklı). Eğri *τ* boyunca çizilir. AUC, rastgele bir pozitif çiftin rastgele bir negatif çiftten yüksek kosinüs alma olasılığıdır; Mann-Whitney sıra toplamıyla hesaplanır. İşletmede genellikle belirli bir FAR'da TAR istenir; kod FAR = 10⁻³ için eşiği negatif çiftlerin kosinüs dağılımından (1 − 10⁻³ kantili) alır.

#### 14. Gömme haritasının denetimi

UMAP (ya da t-SNE) gömmeyi iki boyuta indirir (Aşama 2, Ders 0022). Denetim amacıyla yararlıdır: kümelerin ayrışıp ayrışmadığına, bir sınıfın başka bir sınıfla karışıp karışmadığına, çöküşe, yanlış etiketli yığınlara bakılır. Kanıt değildir: yerel komşuluk korunur, global yapı korunmaz. Kural: haritada gördüğünü Recall@K ya da AUC ile sayıya çevirmeden raporlama. Bölüm 8 iki kaybın haritasını yan yana koyar.

### Elle örnek

Beş örnek. Hepsi birim çember (iki boyut) üzerindedir; kâğıt ve hesap makinesi yeter. Sayılar Bölüm 1, 2, 3, 4, 5 ve 6 çıktılarıyla birebir aynıdır.

#### A. Üçlü kayıp: kolay, yarı zor, zor

Çapa 0°, pozitif 40°, marj *α* = 0,2. *d*ₐₚ² = 2 − 2 cos 40° = 2 − 1,5321 = 0,4679. Yarı zor aralığı (0,4679; 0,6679). Dört negatif:

![Tablo](gorsel/k3-tab-02.png)

35° negatif pozitiften (40°) çapaya daha yakındır; kayıp 0,3062 > 0,2 = *α*. 50° negatif pozitiften uzaktır ama kayıp 0 çıkar: 0,7144 > 0,6679, marjın dışına çıkmıştır. Şekil 1 bu tabloyu çizer.

#### B. Batch-hard ve yarı zor: P = 2, K = 3

Sınıf A: 0°, 30°, 80°; sınıf B: 60°, 100°, 150°. Marj 0,2. Karesel uzaklık matrisi (sıra A0, A30, A80, B60, B100, B150):

![Tablo](gorsel/k3-tab-03.png)

Çapa A0: pozitifler A30 (0,2679) ve A80 (1,6527) ⇒ en zor pozitif A80. Negatifler B60 (1,0000), B100 (2,3473), B150 (3,7321) ⇒ en zor negatif B60. Kayıp = 1,6527 − 1,0000 + 0,2 = 0,8527. Altı çapa:

![Tablo](gorsel/k3-tab-04.png)

Ortalama: (0,8527 + 0,6465 + 1,7321 + 2,0794 + 0,7938 + 0,8840)/6 = 6,9885/6 = 1,1648. Kaba kuvvetle 6·2·3 = 36 üçlünün her biri için en kötü kayıp bulunup çapaya göre ortalanırsa aynı 1,164751 çıkar (Bölüm 2; matris sürümüyle fark `< 10^(−9)`). Tanıdığın şey: batch-hard yalnızca matris biçimindeki en kötü üçlü kaybıdır.

Aynı 36 üçlünün *hepsinin* ortalaması 0,4353 çıkar; 36 üçlünün 16'sı etkindir. Batch-hard yalnız en zor üçlüyü gördüğü için kaybı büyük çıkar (1,1648). Yarı zor (0,1447) ise öbür uçtur: 12 çapa-pozitif çiftin yalnız 2'sinde (oran 0,167) sıfırdan büyük kayıp var. Çoğu çiftte denklem 4'ü sağlayan negatiflerin en yakını zaten marjın dışındadır; örnek: çift (*A*0, *A*30), *d*ₐₚ² = 0,2679; pozitiften uzak negatifler B60 (1,0000), B100, B150; en yakını 1,0000 ≥ 0,2679 + 0,2, kayıp 0. Kayıplı iki çift, hiçbir negatifin pozitiften uzak olmadığı çiftlerdir: (*A*80, *A*0): *d*ₐₚ² = 1,6527, negatifler 0,1206; 0,1206; 1,3160 (hepsi daha yakın). Yedek kural en uzak negatifi (B150, 1,3160) alır; kayıp 1,6527 − 1,3160 + 0,2 = 0,5367. İkinci çift (*B*60, *B*150): 2,0000 − 1,0000 + 0,2 = 1,2000. Toplam (0,5367 + 1,2000)/12 = 0,1447. Kodun çıktısı (Bölüm 2) her çift için seçilen negatifi ve kaybı satır satır verir.

#### C. ArcFace kaybı: üç sınıf, *s* = 10

Gömme *x* = (1, 0). Üç sınıf ağırlığı *x*'e 40°, 70°, 100° uzaklıkta; hedef sınıf 0. Kosinüsler: cos 40° = 0,7660, cos 70° = 0,3420, cos 100° = −0,1736. Diğer iki logit *s* cos *θ*ⱼ: 3,4202 ve −1,7365. Payda terimleri `e^(3,4202) = 30,57`, `e^(−1,7365) = 0,176`. Üç hedef logit:

![Tablo](gorsel/k3-tab-05.png)

Aynı örnekte softmax kaybı 0,0144 ile neredeyse bitmiştir; gradyan `s(1 − p_y) = 10·0,0143` küçüktür. ArcFace 0,5914 ile hâlâ ciddi bir gradyan verir (10·0,4464). Marj, "yeterince iyi" örneği tekrar eğitime sokar. Başlık sınıfımız (`AcisalBas`) elle hesapla 10⁻⁵ içinde aynı sayıları verir (Bölüm 5).

#### D. Karar sınırı: ArcFace sabit, CosFace değişken

`m_arc = 0,5` rad = 28,65°; `m_cos = 0,35`. *θ*₁ doğru sınıfa açıyken karar sınırı *θ*₂:

![Tablo](gorsel/k3-tab-06.png)

*θ*₁ = 0° için CosFace: arccos(1 − 0,35) = arccos(0,65) = 49,46°. *θ*₁ = 60°: cos 60° − 0,35 = 0,15, arccos 0,15 = 81,37°, boşluk 21,37°. ArcFace her satırda 28,65°. *θ*₁ = 90° satırında CosFace boşluğu 20,49°'ye küçük bir artışla döner (20,16°'den); en küçük değer *θ*₁ ≈ 80° civarındadır. Şekil 2 bu eğridir.

#### E. Proxy-NCA batch'ten bağımsızdır, batch-hard bağımlıdır

Bölüm 6: 12 örnek, 6 sınıf, 8 boyut. Örnek 0'ın Proxy-NCA terimi tek başına 1,715364; 12'li batch'te aynı örneğin terimi 1,715364. Batch kaybı 6,455671, örnek terimlerinin ortalamasına eşit. Batch-hard (marj 1,0): örnek 0'ın en yakın negatifi örnek 7, uzaklık 1,0648; kayıp 0,6631. Örnek 7 batch'ten çıkarılınca en yakın negatif 1,4351'e uzaklaşır ve kayıp 0,2928'e düşer. Aynı örnek, farklı batch, farklı kayıp. Proxy-NCA terimi hâlâ 1,715364.

#### F. Gradyan ve çöküş noktası

Rastgele üç 4 boyutlu nokta (*a*, *p*, *n*), *α* = 0,2: çözümlenmiş 2(*n* − *p*), −2(*a* − *p*), 2(*a* − *n*) ile autograd arasındaki fark 4,44·10⁻¹⁶, 0, 0 (Bölüm 3). *a* = *p* = *n* ise kayıp tam *α* = 0,2; gradyan normu 0,0: durağan nokta.

#### G. Ölçek ve kayıp tabanı

*L*ₘᵢₙ(*s*, *C*) = ln(1 + (*C* − 1)*e*⁻²ˢ) (bölüm 8). *C* = 50: *s* = 1 için 2,0323; *s* = 5 için 0,0022; *s* = 10 için ≈ 4·10⁻⁸, yani 0,000000 (6 hane). *C* = 100, *s* = 1: 2,6671. Kaybın sıfıra inebilmesi için *s* yeterince büyük olmalıdır; bizim *s* = 30 seçimimizde taban görünmezdir.

### Kod: sıfırdan ve doğrulama

Dosya: `asama-5/kod/0030_metrik_ogrenme.py`. Çalıştırma: `asama-5\.venv-gpu\Scripts\python.exe araclar\gpu_calistir.py asama-5\.venv-gpu\Scripts\python.exe -X utf8 asama-5\kod\0030_metrik_ogrenme.py > asama-5\kod\cikti\0030_cikti.txt`. GPU kullanır (PyTorch, bf16 karışık duyarlık); toplam 464 sn, tepe GPU belleği 1,08 GB. Tohum sabittir (`tohum(0)`), ama `cudnn.benchmark` açık olduğundan sayılar çalıştırmadan çalıştırmaya birkaç onda bir puan oynayabilir. Veri: CIFAR-100. torchvision'ın resmî sunucusu (toronto.edu) bu makinede dakikada yaklaşık 1 MB verdiğinden aynı veri Hugging Face aynasından parquet olarak indirildi (`asama-5/veri/cifar100_hf`); betik PNG baytlarını bir kez çözüp `.npz` önbelleğe yazar. UMAP için `umap-learn`, parquet için `pyarrow` kuruldu.

Önceki dersin kodunu *içe aktarıyoruz*: Ders 0011'den `kodlayici` (CIFAR için ResNet-18, 512 boyut) ve `kosinus_lr` (ısınmalı kosinüs öğrenme hızı). Bu betik import edilince deney koşturduğundan, işlevler AST ile çekilir (`cek`); Ders 0011 dosyası değişmez. Yeni yazılanlar: üçlü kayıplar, açısal marj başlığı, vekil kaybı, PK örnekleme, açık küme değerlendirmesi.

Üçlü kayıp. Karesel uzaklık 2 − 2 cos matristir; `kok=True` Öklid uzaklığı verir. Batch-hard iki maskeli satır taramasıdır:

```
def uzaklik(e, kok):
    """kok=False: karesel uzaklık (FaceNet). kok=True: Öklid uzaklığı; sıfıra yakında gradyan sönmez (birim büyüklük)."""
    d2 = uzaklik2(e)
    return torch.sqrt(d2 + 1e-12) if kok else d2


def batch_hard(e, y, marj, kok=False):
    """Batch-hard: çapa başına en zor pozitif ve en zor negatif.
    L = ortalama_a [ max_p d(a,p) - min_n d(a,n) + marj ]_+. Dönüş: kayıp, etkin çapa oranı."""
    d2 = uzaklik(e, kok)
    ayni = y[:, None] == y[None, :]
    kendi = torch.eye(len(y), dtype=torch.bool, device=e.device)
    d_ap = d2.masked_fill(~(ayni & ~kendi), float("-inf")).amax(1)
    d_an = d2.masked_fill(ayni, float("inf")).amin(1)
    l = F.relu(d_ap - d_an + marj)
    return l.mean(), (l > 0).float().mean()
```

Yarı zor madencilik. *B*×*B*×*B* bir tensörle her (çapa, pozitif) çiftinin geçerli negatiflerini işaretler; denklem 4'ü sağlayan yoksa en uzak negatife düşer:

```
def yari_zor(e, y, marj, kok=False):
    """Yarı zor (FaceNet §3.2, denklem 4): her (çapa, pozitif) çifti için d_ap < d_an olan en yakın negatif.
    Böyle negatif yoksa en uzak negatif alınır. Bütün çapa-pozitif çiftlerinin ortalaması."""
    B = len(y)
    d2 = uzaklik(e, kok)
    ayni = y[:, None] == y[None, :]
    kendi = torch.eye(B, dtype=torch.bool, device=e.device)
    poz = ayni & ~kendi
    neg = ~ayni
    d_ap = d2[:, :, None]
    d_an = d2[:, None, :].expand(B, B, B)
    gecerli = neg[:, None, :] & (d_an > d_ap)
    en_kucuk = d_an.masked_fill(~gecerli, float("inf")).amin(2)
    en_buyuk = d2.masked_fill(~neg, float("-inf")).amax(1)[:, None].expand(B, B)
    d_n = torch.where(gecerli.any(2), en_kucuk, en_buyuk)
    l = F.relu(d2 - d_n + marj)[poz]
    return l.mean(), (l > 0).float().mean()
```

Açısal marj başlığı. Tek sınıf üç kaybı verir: `tur` softmax (marjsız), `cosface` ya da `arcface`. ArcFace'te *θ* + *m* > *π* bölgesi için doğrusal geri çekilme vardır (Bölüm 9, "Tek tuzak"). Logit tablosunda yalnız hedef sütun marjlıdır:

```
class AcisalBas(nn.Module):
    """Normalize softmax, CosFace ve ArcFace başlığı (ArcFace §3.1 denklem 2, 3, 4).
    hedef logit: softmax cos(t); cosface cos(t) - m; arcface cos(t + m). Bütün logitler s ile çarpılır."""

    def __init__(self, d, sinif, s, m, tur):
        super().__init__()
        self.W = nn.Parameter(torch.randn(sinif, d))
        self.s, self.m, self.tur = s, m, tur

    def forward(self, e, y):
        cos = (e @ F.normalize(self.W, dim=1).T).clamp(-1 + 1e-7, 1 - 1e-7)
        if self.tur == "cosface":
            hedef = cos - self.m
        elif self.tur == "arcface":
            phi = torch.cos(torch.acos(cos) + self.m)
            th, mm = math.cos(math.pi - self.m), math.sin(math.pi - self.m) * self.m
            hedef = torch.where(cos > th, phi, cos - mm)      # t + m > pi ise cos(t+m) artan olur: doğrusal sürüm
        else:
            hedef = cos
        bir_sicak = F.one_hot(y, cos.shape[1]).bool()
        return F.cross_entropy(self.s * torch.where(bir_sicak, hedef, cos), y)
```

Vekil kaybı. Payda pozitif vekili dışlar (`masked_fill` ile −∞); `logsumexp` kararlı toplamadır:

```
def proxy_nca(e, y, P, s):
    """Proxy-NCA: L = -log( exp(-s d2(x,p_y)) / sum_{p != p_y} exp(-s d2(x,p)) ). Gömme ve vekil L2 normallidir."""
    p = F.normalize(P, dim=1)
    d2 = (2.0 - 2.0 * e @ p.T).clamp_min(0.0)
    bir_sicak = F.one_hot(y, P.shape[0]).bool()
    pay = -s * d2.gather(1, y[:, None]).squeeze(1)
    payda = torch.logsumexp((-s * d2).masked_fill(bir_sicak, float("-inf")), dim=1)
    return (payda - pay).mean()
```

**Bölüm 1-2.** Elle örnekler (Elle örnek A ve B). Üç hesap yöntemi (döngü, matris, bütün üçlüler) aynı sayıyı verir; `assert` farkı 10⁻⁹ altında tutar:

```
=== 1. Üçlü kayıp elle (çapa 0 derece, pozitif 40 derece, marj 0.2) ===
d2(a,p) = 2 - 2 cos 40 = 0.4679
negatif  70 derece: d2(a,n) = 1.3160, d_ap - d_an + 0.2 = -0.6480, kayıp = 0.0000, bölge = kolay
negatif  50 derece: d2(a,n) = 0.7144, d_ap - d_an + 0.2 = -0.0465, kayıp = 0.0000, bölge = kolay
negatif  45 derece: d2(a,n) = 0.5858, d_ap - d_an + 0.2 = +0.0821, kayıp = 0.0821, bölge = yarı zor
negatif  35 derece: d2(a,n) = 0.3617, d_ap - d_an + 0.2 = +0.3062, kayıp = 0.3062, bölge = zor
yarı zor aralığı: d2(a,n) in (0.4679, 0.6679)
```

```
=== 2. Batch-hard: elle örnek ve üç yolla doğrulama ===
karesel uzaklık matrisi (sıra A0 A30 A80 B60 B100 B150):
[[0.     0.2679 1.6527 1.     2.3473 3.7321]
 [0.2679 0.     0.7144 0.2679 1.316  3.    ]
 [1.6527 0.7144 0.     0.1206 0.1206 1.316 ]
 [1.     0.2679 0.1206 0.     0.4679 2.    ]
 [2.3473 1.316  0.1206 0.4679 0.     0.7144]
 [3.7321 3.     1.316  2.     0.7144 0.    ]]
çapa 0 (  0 derece): en zor pozitif 2 (d2 1.6527), en zor negatif 3 (d2 1.0000), kayıp 0.8527
çapa 1 ( 30 derece): en zor pozitif 2 (d2 0.7144), en zor negatif 3 (d2 0.2679), kayıp 0.6465
çapa 2 ( 80 derece): en zor pozitif 0 (d2 1.6527), en zor negatif 3 (d2 0.1206), kayıp 1.7321
çapa 3 ( 60 derece): en zor pozitif 5 (d2 2.0000), en zor negatif 2 (d2 0.1206), kayıp 2.0794
çapa 4 (100 derece): en zor pozitif 5 (d2 0.7144), en zor negatif 2 (d2 0.1206), kayıp 0.7938
çapa 5 (150 derece): en zor pozitif 3 (d2 2.0000), en zor negatif 2 (d2 1.3160), kayıp 0.8840
kaba kuvvet (3 x 2 x 3 = 36 üçlü): 1.164751
batch_hard matris sürümü: 1.164751, etkin çapa oranı 1.000
yarı zor (her çapa-pozitif çifti için): 0.144729, etkin çift oranı 0.167
yarı zor, çift çift (çapa, pozitif -> seçilen negatif): d_ap, d_an, kayıp
  (0, 1) -> 3: 0.2679, 1.0000, 0.0000
  (0, 2) -> 4: 1.6527, 2.3473, 0.0000
  (1, 0) -> 4: 0.2679, 1.3160, 0.0000
  (1, 2) -> 4: 0.7144, 1.3160, 0.0000
  (2, 0) -> 5 (yarı zor yok: en uzak): 1.6527, 1.3160, 0.5367
  (2, 1) -> 5: 0.7144, 1.3160, 0.0000
  (3, 4) -> 0: 0.4679, 1.0000, 0.0000
  (3, 5) -> 0 (yarı zor yok: en uzak): 2.0000, 1.0000, 1.2000
  (4, 3) -> 1: 0.4679, 1.3160, 0.0000
  (4, 5) -> 1: 0.7144, 1.3160, 0.0000
  (5, 3) -> 1: 2.0000, 3.0000, 0.0000
  (5, 4) -> 2: 0.7144, 1.3160, 0.0000
yarı zor döngü sürümü: 0.144729 (matris sürümüyle aynı)
PK batch (P=16, K=8): çapa 128, üçlü sayısı PK(K-1)(P-1)K = 107520; P=2, K=3 için 36
bütün üçlüler: 36 üçlü, etkin 16, ortalama kayıp 0.4353
```

**Bölüm 3.** Çözümlenmiş gradyan autograd ile 10⁻¹⁶ içinde aynı. Çöküş noktasında (*a* = *p* = *n*) kayıp tam marj, gradyan tam sıfır:

```
=== 3. Üçlü kaybın gradyanı ve çöküş noktası ===
kayıp 7.2815 (etkin: gradyan sıfırdan farklı)
çapa    : |autograd - çözümlenmiş| = 4.44e-16
pozitif : |autograd - çözümlenmiş| = 0.00e+00
negatif : |autograd - çözümlenmiş| = 0.00e+00
a = p = n (çöküş): kayıp 0.2000 (= marj), gradyan normu 0.0
```

**Bölüm 4-5.** Hedef logit, karar sınırı ve ArcFace kaybı. `AcisalBas` elle hesapla 10⁻⁵ içinde aynı. *θ* + *m* > *π* bölgesinde hedef logit *θ* arttıkça azalmayı sürdürür (dizi monoton). Kayıp tabanı tablosu: *s* küçükse taban sıfırdan çok uzak:

```
=== 4. Hedef logit ve karar sınırı (m = 0.5 ArcFace, m = 0.35 CosFace) ===
teta  | softmax cos | CosFace cos-0.35 | ArcFace cos(teta+0.5)
 30   | +0.8660     | +0.5160          | +0.5203
 45   | +0.7071     | +0.3571          | +0.2815
 60   | +0.5000     | +0.1500          | +0.0236
 90   | +0.0000     | -0.3500          | -0.4794
120   | -0.5000     | -0.8500          | -0.8540
ArcFace m = 0.5 radyan = 28.65 derece
ikili sınıflandırma: doğru sınıfa açı t1; karar sınırı t2 = ? (t2 - t1 = açısal boşluk, derece)
t1    | softmax t2 | CosFace t2 (boşluk)  | ArcFace t2 (boşluk)
  0   |    0.00    |   49.46 (49.46)      |   28.65 (28.65)
 10   |   10.00    |   50.59 (40.59)      |   38.65 (28.65)
 30   |   30.00    |   58.93 (28.93)      |   58.65 (28.65)
 60   |   60.00    |   81.37 (21.37)      |   88.65 (28.65)
 80   |   80.00    |  100.16 (20.16)      |  108.65 (28.65)
 90   |   90.00    |  110.49 (20.49)      |  118.65 (28.65)
```

```
=== 5. ArcFace kaybı: elle ve başlıkla; ölçek s ===
normalize softmax : hedef logit +7.6604, kayıp 0.0144, hedef olasılık 0.9857
CosFace m=0.35    : hedef logit +4.1604, kayıp 0.3919, hedef olasılık 0.6758
ArcFace m=0.5     : hedef logit +3.6410, kayıp 0.5914, hedef olasılık 0.5536
C:\iyex\githup\ml-yol-haritasi\asama-5\kod\0030_metrik_ogrenme.py:304: UserWarning: Converting a tensor with requires_grad=True to a scalar may lead to unexpected behavior.
Consider using tensor.detach() first. (Triggered internally at C:\actions-runner\_work\pytorch\pytorch\torch\csrc\autograd\generated\python_variable_methods.cpp:821.)
  bas_deneme[tur] = float(b(torch.tensor([[1.0, 0.0]]), torch.tensor([0])))
başlık sınıfı (AcisalBas): softmax 0.0144, cosface 0.3919, arcface 0.5914
başlık = elle hesap: üç kayıpta da fark < 1e-5
t + m > pi denetimi (hedef logit t arttıkça azalmalı): -0.9997 -1.1794 -1.2245 -1.2359 -1.2396 | azalıyor: True
ölçek s ve kayıp tabanı (hedef cos = 1, diğer C-1 sınıf cos = -1): L_min = ln(1 + (C-1) e^{-2s})
s     | C = 50   | C = 100
  1   | 2.032275 | 2.667103
  5   | 0.002222 | 0.004485
 10   | 0.000000 | 0.000000
 30   | 0.000000 | 0.000000
 64   | 0.000000 | 0.000000
```

**Bölüm 6.** Vekil terimi batch'ten bağımsız; batch-hard terimi bağımlı (Elle örnek E):

```
=== 6. Batch bağımlılığı: bir örneğin kaybı batch'e göre değişir mi ===
Proxy-NCA: örnek 0 tek başına 1.715364; 12'li batch'te örnek 0 aynı terim 1.715364; batch kaybı = örnek kayıplarının ortalaması: 6.455671 vs 6.455671
batch-hard (marj 1.0): örnek 0'ın en yakın negatifi 1.0648 (örnek 7); 12'li batch'te kayıp 0.6631
  örnek 7 batch'ten çıkınca: en yakın negatif 1.4351, kayıp 0.2928; Proxy-NCA terimi hâlâ 1.715364
```

Açık küme değerlendirmesi. Sorgu = galeri, sorgunun kendisi çıkarılır; Recall@K, mAP@R ve doğrulama bir arada. AUC, Mann-Whitney sıra toplamıyla; TAR@FAR, negatif çiftlerin kosinüs kantilinden:

```
def degerlendir(e, y, K=(1, 2, 4, 8)):
    """Sorgu = galeri = test kümesi; sorgunun kendisi galeriden çıkarılır.
    Recall@K: ilk K komşuda en az bir aynı sınıf. mAP@R: R = sorgunun galerideki aynı sınıf sayısı,
    AP = (1/R) sum_{i<=R} P(i) rel(i). Doğrulama: bütün i<j çiftlerinin kosinüsü; AUC ve TAR@FAR."""
    n = len(y)
    S = e @ e.T
    Sk = S.clone(); Sk.fill_diagonal_(float("-inf"))
    R = int((y == y[0]).sum()) - 1
    idx = Sk.topk(max(max(K), R), dim=1).indices
    rel = (y[idx] == y[:, None])
    sonuc = {f"R@{k}": rel[:, :k].any(1).float().mean().item() * 100 for k in K}
    P = rel[:, :R].float().cumsum(1) / torch.arange(1, R + 1, device=e.device)
    sonuc["mAP@R"] = ((P * rel[:, :R].float()).sum(1) / R).mean().item() * 100
    ust = torch.triu(torch.ones(n, n, dtype=torch.bool, device=e.device), 1)
    sim, ayni = S[ust], (y[:, None] == y[None, :])[ust]
    sira = torch.empty(len(sim), dtype=torch.long, device=e.device)
    sira[sim.argsort()] = torch.arange(1, len(sim) + 1, device=e.device)
    npoz = int(ayni.sum()); nneg = len(sim) - npoz
    sonuc["AUC"] = ((sira[ayni].sum().item() - npoz * (npoz + 1) / 2) / (npoz * nneg)) * 100
    negs = sim[~ayni]
    esik = negs.kthvalue(int(len(negs) * (1 - 1e-3))).values
    sonuc["TAR@FAR=0.1%"] = (sim[ayni] > esik).float().mean().item() * 100
    sonuc["poz_cos"] = sim[ayni].mean().item()
    sonuc["neg_cos"] = negs.mean().item()
    sonuc["tum_cos"] = sim.mean().item()
    return sonuc
```

Eğitim döngüsü (özet). PK örnekleme: her adımda *P* = 16 sınıf, her sınıftan *K* = 8 görüntü. Aynı döngü bütün kayıplar için kullanılır; yalnız `kayip` dalı değişir:

```
for _ in range(adim_ep):
    for g in opt.param_groups:
        g["lr"] = kosinus_lr(adim, toplam, lr, adim_ep)
    sinif = torch.randperm(50, device=cihaz)[:P]
    sec = torch.rand(P, sinif_idx.shape[1], device=cihaz).argsort(1)[:, :K]
    idx = sinif_idx[sinif].gather(1, sec).reshape(-1)
    x, y = artir(x_tr[idx]), y_tr[idx]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h = f(x)
    e = F.normalize(proj(h.float()), dim=1)
    etkin = torch.tensor(float("nan"))
    if isinstance(bas, AcisalBas) and marj_isinma:
        bas.m = m * min(1.0, adim / (marj_isinma * adim_ep))
    if kayip == "batch_hard" and ep >= yz_ep:
        L, etkin = batch_hard(e, y, marj, kok)
    elif kayip in ("batch_hard", "yari_zor"):
        L, etkin = yari_zor(e, y, marj, kok)
    elif kayip == "proxy":
        L = proxy_nca(e, y, bas.W, s)
    else:
        L = bas(e, y)
    opt.zero_grad(set_to_none=True)
    L.backward()
    opt.step()
```

**Bölüm 7: deney.** CIFAR-100'ün 100 sınıfı sabit tohumla ikiye bölünür: 50 *görülen* sınıf (eğitim: sınıf başına 500, toplam 25 000 görüntü) ve 50 *görülmeyen* sınıf. Değerlendirme, görülmeyen 50 sınıfın 5000 test görüntüsüdür: her görüntü sorgudur, öteki 4999 görüntü galeridir; kesişim sıfırdır (kodda doğrulanır). Her koşul: ResNet-18 + 128 boyutlu doğrusal gömme, 12 epoch, SGD (Nesterov, 0,1 öğrenme hızı, 5e-4 ağırlık sönümü) ve kosinüs takvimi, *P* = 16, *K* = 8, rastgele kırpma ve çevirme. Açısal marjlı koşullarda marj ilk 4 epoch'ta 0'dan hedefe doğrusal artırılır (ısınma; ArcFace §3.1'in SphereFace için anlattığı yavaş başlatma fikrine benzer, ama bu derste kendi seçimimizdir). Sonuçlar, % cinsinden:

```
=== 7. CIFAR-100, açık küme: 50 sınıfla eğit, 50 görülmeyen sınıfta ara ===
eğitim (25000, 3, 32, 32) (50 sınıf, sınıf başına 500); test görülen (5000, 3, 32, 32); test görülmeyen (5000, 3, 32, 32)
görülmeyen sınıflar (ilk 10 indeks): [0, 9, 10, 11, 12, 14, 19, 20, 21, 23]; kesişim: 0
[batch-hard karesel (marj 0.2)] 12 epoch, 49 sn, son kayıp 0.2002, tepe GPU belleği 1.07 GB
[batch-hard Öklid (marj 0.3)] 12 epoch, 47 sn, son kayıp 0.3007, tepe GPU belleği 1.08 GB
[batch-hard Öklid (marj 0.3, lr 0.03)] 12 epoch, 49 sn, son kayıp 0.3042, tepe GPU belleği 1.08 GB
[yarı zor karesel (marj 0.2)] 12 epoch, 51 sn, son kayıp 0.1218, tepe GPU belleği 1.08 GB
[normalize softmax (s 30)] 12 epoch, 44 sn, son kayıp 0.9462, tepe GPU belleği 1.08 GB
[CosFace (s 30, m 0.35)] 12 epoch, 48 sn, son kayıp 7.5188, tepe GPU belleği 1.08 GB
[ArcFace (s 30, m 0.5)] 12 epoch, 51 sn, son kayıp 10.3031, tepe GPU belleği 1.08 GB
[ArcFace (s 30, m 0.3)] 12 epoch, 47 sn, son kayıp 5.9635, tepe GPU belleği 1.08 GB
[Proxy-NCA (s 8)] 12 epoch, 39 sn, son kayıp -2.7516, tepe GPU belleği 1.08 GB

Görülmeyen 50 sınıf (açık küme), 5000 görüntü, sorgu = galeri (kendisi hariç); % cinsinden
yöntem                              R@1    R@2    R@4    R@8  mAP@R    AUC  TAR@0.1%
batch-hard karesel (marj 0.2)      6.44  10.38  16.44  25.60   0.37  52.53      0.24
batch-hard Öklid (marj 0.3)        9.02  13.58  21.06  31.50   0.59  53.86      0.33
batch-hard Öklid (marj 0.3, lr 0.03)   6.62  11.18  19.02  29.28   0.44  53.26      0.29
yarı zor karesel (marj 0.2)       23.72  35.32  48.92  62.02   4.94  78.27      2.14
normalize softmax (s 30)          34.32  47.86  61.36  73.74   6.69  81.36      2.29
CosFace (s 30, m 0.35)            31.90  45.08  58.18  70.52   6.08  75.81      0.99
ArcFace (s 30, m 0.5)             24.70  35.52  48.18  61.50   3.52  59.99      0.80
ArcFace (s 30, m 0.3)             32.18  45.52  58.70  71.66   6.58  79.28      1.51
Proxy-NCA (s 8)                   28.64  40.42  54.24  67.62   5.28  76.46      1.99
```

Kosinüs istatistikleri ve görülen sınıflarla karşılaştırma:

```
Kosinüs istatistikleri (görülmeyen sınıf): ortalama pozitif, negatif, tüm çiftler
batch-hard karesel (marj 0.2)    poz +1.000  neg +1.000  tüm +1.000
batch-hard Öklid (marj 0.3)      poz +1.000  neg +1.000  tüm +1.000
batch-hard Öklid (marj 0.3, lr 0.03) poz +1.000  neg +1.000  tüm +1.000
yarı zor karesel (marj 0.2)      poz +0.434  neg +0.067  tüm +0.075
normalize softmax (s 30)         poz +0.762  neg +0.595  tüm +0.598
CosFace (s 30, m 0.35)           poz +0.512  neg +0.249  tüm +0.254
ArcFace (s 30, m 0.5)            poz +0.798  neg +0.724  tüm +0.725
ArcFace (s 30, m 0.3)            poz +0.509  neg +0.236  tüm +0.241
Proxy-NCA (s 8)                  poz +0.375  neg +0.109  tüm +0.114

Görülen sınıfların test görüntüleri (aynı 50 sınıf, eğitimde görülmemiş görüntü): R@1 ve fark
batch-hard karesel (marj 0.2)    görülen R@1   8.10  görülmeyen R@1   6.44  fark  +1.66
batch-hard Öklid (marj 0.3)      görülen R@1  11.16  görülmeyen R@1   9.02  fark  +2.14
batch-hard Öklid (marj 0.3, lr 0.03) görülen R@1   9.04  görülmeyen R@1   6.62  fark  +2.42
yarı zor karesel (marj 0.2)      görülen R@1  43.62  görülmeyen R@1  23.72  fark +19.90
normalize softmax (s 30)         görülen R@1  56.58  görülmeyen R@1  34.32  fark +22.26
CosFace (s 30, m 0.35)           görülen R@1  56.08  görülmeyen R@1  31.90  fark +24.18
ArcFace (s 30, m 0.5)            görülen R@1  43.46  görülmeyen R@1  24.70  fark +18.76
ArcFace (s 30, m 0.3)            görülen R@1  58.00  görülmeyen R@1  32.18  fark +25.82
Proxy-NCA (s 8)                  görülen R@1  55.40  görülmeyen R@1  28.64  fark +26.76
```

**Okuma.** Şans düzeyi: R@1 = 99/4999 = 1,98%, AUC = 50%, mAP@R yaklaşık 0,04%. Dört bulgu:

1. **Sıfırdan batch-hard çöktü.** Üç tarifin üçünde de bütün çiftlerin ortalama kosinüsü 1,000; son kayıp marja eşit (0,2002, 0,3007, 0,3042); AUC ≈ 52-54% (şansın hemen üstünde). Karesel uzaklıktan Öklid uzaklığına geçmek ve öğrenme hızını 0,1'den 0,03'e indirmek çökmeyi durdurmadı; R@1 6,44/9,02/6,62%. Bölüm 4'ün durağan noktasının eğitimde yakalandığını gösterir. Bu çalıştırmanın çıktısında olmayan, ek bir yoklamada (çıktı dosyasına girmedi) yarı zor ile 5 epoch ısındırıp batch-hard'a geçmek de aynı sonucu verdi. FaceNet'in uyarısıyla uyumlu: en zor negatif erken eğitimde çöküşe götürebilir (§3.2). Hermans ve ark.'nın tarifi gibi önceden eğitilmiş bir ağdan başlamak çözüm olabilir; burada sınanmadı.
2. **Yarı zor üçlü çökmedi:** tüm çift kosinüsü 0,075, R@1 23,72%, AUC 78,27%. Aynı ağ, aynı batch, aynı öğrenme hızı; fark yalnız negatif seçimi.
3. **Normalize softmax en iyi koşuldu** (R@1 34,32%, mAP@R 6,69%, AUC 81,36%); CosFace (31,90%) ve ArcFace *m* = 0,3 (32,18%) onun iki puan altında. Tek tohum olduğundan bu üç koşul arasındaki iki puanlık farkı kanıt saymıyoruz. Marjın bu ölçekte (25 000 görüntü, 50 sınıf, 12 epoch, sıfırdan) normalize softmax'ı geçtiğine dair bir işaret yok. ArcFace makalesinin kazancı büyük ölçekli yüz verisindedir (makale: CASIA ve daha büyük kümeler, ResNet-50/100, *s* = 64, *m* = 0,5); burada ölçülmedi, çürütülmedi.
4. **ArcFace *m* = 0,5 (makalenin değeri) bu tarifte eksik öğrendi:** son eğitim kaybı 10,30 (*m* = 0,3 için 5,96), AUC 59,99% ve R@1 24,70%. Marj eğitim kümesini bile sığdırmayı güçleştiriyor; 12 epoch ve sıfırdan başlangıçta *m* = 0,5 fazla büyük. Daha uzun eğitim, daha büyük küme ya da önceden eğitilmiş ağ ile sonuç değişebilir; denenmedi.

Beşinci bulgu iki kümenin farkıdır: bütün çalışan koşullarda görülen sınıfların test görüntüleri, görülmeyen sınıflardan 19-27 puan yüksek R@1 verir (normalize softmax 56,58 ve 34,32). Gömmenin, eğitimde görmediği sınıflara genelleşmesi sınıflandırma doğruluğundan çok daha zayıftır. Bu, açık küme değerlendirmesinin neden ayrı yapılması gerektiğinin sayısıdır (Hata 4).

![Üç panel: hedef logit eğrileri, ikili durumda açısal boşluk, epoch başına açık küme R@1](gorsel/k3-sek-04.png)

*Şekil 4. Soldaki iki panel Bölüm 4'ün sayılarının çizimidir (hedef logit eğrileri ve açısal boşluk). Sağdaki panel her koşulun görülmeyen sınıflardaki R@1'idir (epoch 3, 6, 9, 12). Üç batch-hard çizgisi düzdür: çöküş. Çalışan koşullar epoch boyunca tırmanır, 12. epoch'ta hâlâ yükseliyor; eğitim kısa kesildi.*

![İki UMAP haritası: batch-hard Öklid ve ArcFace m 0,3, görülmeyen 50 sınıf](gorsel/k3-sek-05.png)

*Şekil 5. Görülmeyen 50 sınıfın 5000 gömmesinin UMAP haritası (`n_neighbors = 15`, `min_dist = 0,1`, tohum 0). Sol: çöken batch-hard (R@1 9,0%); sağ: ArcFace *m* = 0,3 (R@1 32,2%). Renk sınıftır. Sağdaki harita yer yer toplanan bölgeler gösterir ama 50 sınıfı temiz ayırmaz; soldaki yapısızdır. Haritadan okunabilen tek şey bu kadar; kararı Recall@K verir.*

UMAP'in iki haritayı farklı gösterdiği doğru, ama harita çöken gömme için bile nokta bulutu üretir ve bu bulutu "dağınık" göstermez, "yapısız" gösterir. Çöküşün tanısı için bütün çiftlerin ortalama kosinüsü (1,000) UMAP'ten daha güvenilirdir; ucuz ve sayıdır.

### Sık yapılan hatalar

**Hata 1: Batch-hard'ı sıfırdan, düz biçimde başlatmak.** Belirti: eğitim kaybı marja yapışır (0,2002 marj 0,2 için), bütün çiftlerin ortalama kosinüsü 1,000, R@1 şansa yakın. Neden: tek noktaya çökmüş gömme, karesel uzaklıklı üçlü kaybın durağan noktasıdır (Bölüm 3) ve en zor negatif başlangıçta bu noktaya iter. Düzeltme: yarı zor madencilik (bu derste 23,72%), önceden eğitilmiş ağdan başlamak, ya da *P* ve *K* ile ısınma. Ölçüt olarak kaybın marja eşit olduğuna ve ortalama kosinüse bak; kayıp "düştü" diye mutlu olma.

**Hata 2: Marjın hangi uzaklıkta tanımlandığını karıştırmak.** Belirti: aynı *α* başka kodda başka davranır. Neden: *α* = 0,2 karesel uzaklıkta kosinüste 0,1 fark ister (*d*² = 2 − 2 cos); aynı 0,2 Öklid uzaklığında *d* = √(2 − 2 cos) farkıdır ve çok daha büyük bir açı farkıdır. Makalelerin marjları kendi uzaklıklarında anlamlıdır (FaceNet karesel, ReID kaynakları Öklid ve 0,3). Düzeltme: marjı kodda uzaklık tanımıyla birlikte yaz (`kok` bayrağı), değeri başka koddan olduğu gibi taşıma.

**Hata 3: ArcFace'te θ + m > π bölgesini atlamak.** Belirti: bazı örneklerde marj kaybı düşürür, eğitim dengesiz. Neden: cos(*θ* + *m*), *θ* + *m* ≥ *π* için artmaya başlar; marj doğru sınıf logit'ini cezalandırmak yerine ödüllendirir. Düzeltme: eşik cos *θ* ≤ cos(*π* − *m*) için hedef logit'i cos *θ* − *m* sin *m* yap (yaygın uygulama; makalede yazılı değil). Kod bölüm 5, 150°-179° aralığında monotonluğu doğrular. Ayrıca *m* büyüdükçe eğitim zorlaşır: burada *m* = 0,5 12 epoch'ta eğitim kaybını 10,3'te bıraktı.

**Hata 4: Açık küme değerlendirmesinde sınıf sızıntısı.** Belirti: R@1 çok yüksek, gerçek kullanımda çöker. Neden: test sınıfları eğitim sınıflarıyla kesişiyor ya da test görüntüleri eğitim sınıflarından alınıyor. Bu derste aynı 50 sınıfın görülmemiş test görüntülerinde R@1 56,58%, görülmeyen 50 sınıfta 34,32% (normalize softmax). Düzeltme: sınıf listelerini böl, kesişimin sıfır olduğunu kodda `assert` et (burada `kesişim: 0` yazdırılıyor). Fark yalnız *görüntü* bölünmesiyle yetinen bir raporu ~20 puan şişirir.

**Hata 5: Sorgunun kendisini galeriden çıkarmamak.** Belirti: R@1 = 100%, mAP@R anlamsız. Neden: sorgu = galeri ise en yakın komşu kendisidir (kosinüs 1). Düzeltme: benzerlik matrisinin köşegenini −∞ yap (`Sk.fill_diagonal_(-inf)`) ve `R_q`'yu galerideki *diğer* aynı sınıf sayısı olarak al (99). Doğrulama çiftlerinde yalnız *i* < *j* üçgeni alınır.

**Hata 6: PK yapısı olmayan batch ile üçlü kayıp.** Belirti: etkin üçlü oranı çok düşük ya da kayıp hiç sıfırdan büyük değil. Neden: rastgele batch'te çoğu sınıfın tek görüntüsü vardır; çapanın pozitifi olmaz. Düzeltme: *P* sınıf × *K* görüntü örnekle (burada 16×8; üçlü sayısı 107 520). *K* = 1 üçlü kaybı tanımsız bırakır.

**Hata 7: Ölçeği s hesapsız seçmek.** Belirti: kayıp sıfıra inmiyor (küçük *s*) ya da bazı verilerde doğruluk düşüyor (çok büyük *s*). Neden: logit aralığı 2*s* ile sınırlıdır ve kayıp tabanı ln(1 + (*C* − 1)*e*⁻²ˢ)'tir; *s* = 1, *C* = 50 için 2,0323. Büyük *s* bazı koşullarda zarar verir: ArcFace makalesinde normalize softmax *s* = 64 ile *s* = 20'den kötü sonuç vermiştir (CFP-FP ve AgeDB'de). Düzeltme: *s*'yi sınıf sayısına göre kayıp tabanıyla kontrol et, *s* için küçük bir tarama yap. Bu derste *s* = 30 sabit tutuldu; taranmadı.

**Hata 8: UMAP haritasını kanıt saymak.** Belirti: "kümeler ayrışıyor" diye rapor etmek. Neden: UMAP yerel komşuluğu korur; kümeler arası uzaklık ve boyut anlamsızdır (Soru 2). Şekil 5'te çöken gömme bile bir nokta bulutu olarak çizilir. Düzeltme: haritayı yalnız denetim için kullan; kararı Recall@K, mAP@R ve doğrulama eğrisi versin.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Birim vektörlü gömmelerde *d*ₐₚ² = 0,30, *d*ₐₙ² = 0,45, *α* = 0,20. Üçlü kayıp ve bölge nedir?

a) 0,05; yarı zor

b) 0,00; kolay

c) 0,35; zor

d) 0,05; zor

**Soru 2.** PK örneklemede *P* = 8 sınıf, *K* = 4 görüntü. Batch'teki geçerli (çapa, pozitif, negatif) üçlü sayısı kaçtır?

a) 896

b) 672

c) 2688

d) 32

**Soru 3.** ArcFace hedef logit'i cos(*θ* + *m*) için *θ* = 60° ve *m* = 0,5 rad. Hedef kosinüs yaklaşık kaçtır?

a) 0,150

b) 0,024

c) 0,500

d) −0,479

**Soru 4.** Batch boyutu 128'den 64'e düşürülünce hangi kayıpta bir örneğin kaybı değişmez?

a) Batch-hard üçlü kaybı

b) Yarı zor üçlü kaybı

c) Ders 0011'deki NT-Xent (diğer görüntüler negatif)

d) ArcFace ya da Proxy-NCA (sınıf ağırlıkları vekil)

**Soru 5.** 100 sınıflı normalize softmax'ta ölçek *s* = 1. Diğer 99 sınıf cos *θ* = −1 ve doğru sınıf cos *θ* = 1 olsa bile kayıp en az kaç olur?

a) 0,000

b) 2,667

c) 4,605

d) 3,622

### Kendin yap

1. **Üçlü kayıp ve gradyan.** Birim çember üzerinde çapa 0°, pozitif 60°, negatif 50°; *α* = 0,3. Kaybı, bölgeyi ve çapanın gradyanını bul. **Cevap:**  *d*ₐₚ² = 2 − 2 cos 60° = 1,0000; *d*ₐₙ² = 2 − 2 cos 50° = 0,7144. ℓ = 1,0000 − 0,7144 + 0,3 = 0,5856. Negatif pozitiften (`d_(an)^2 < d_(ap)^2`) yakın ve ℓ > *α*: zor bölge. *e*ₙ = (cos 50°, sin 50°) = (0,6428; 0,7660), *e*ₚ = (0,5000; 0,8660). `∇_(e_a) ℓ = 2(e_n − e_p) = (0,2856; −0,2000)`. Çapa gradyanın tersine (azalma yönü) (−0,2856; +0,2000) yönünde kayar: yani *e*ₚ − *e*ₙ yönüne, pozitife doğru ve negatiften uzağa. Pozitif için −2(*e*ₐ − *e*ₚ) = (−1; 1,7321), negatif için 2(*e*ₐ − *e*ₙ) = (0,7144; −1,5321). Hesap makinesiyle ve autograd ile aynı sayılar çıkar.
2. **CosFace ve ArcFace aynı boşlukta ne zaman buluşur?** CosFace *m* = 0,35 ile ArcFace *m* = 0,5 rad'ın ikili durumda aynı açısal boşluğu verdiği *θ*₁'i bul. **Cevap:**  Koşul: arccos(cos *θ*₁ − 0,35) = *θ*₁ + 0,5 ⇔ cos *θ*₁ − 0,35 = cos(*θ*₁ + 0,5) = cos *θ*₁ cos 0,5 − sin *θ*₁ sin 0,5. Düzenle: cos *θ*₁(1 − cos 0,5) + sin *θ*₁ sin 0,5 = 0,35, yani 0,1224 cos *θ*₁ + 0,4794 sin *θ*₁ = 0,35. Sol taraf *R* cos(*θ*₁ − *φ*): *R* = √(0,1224² + 0,4794²) = 0,4948, *φ* = arctan(0,4794/0,1224) = 75,68°. cos(*θ*₁ − *φ*) = 0,35/0,4948 = 0,7073 ⇒ *θ*₁ − *φ* = ±45,0°; geçerli kök *θ*₁ = 30,7° (ikinci kök 120,7° de aralıktadır: arccos tanımı *θ*₁ ≤ 130,5° ister, *θ*₁ + *m* ≤ *π* sağlanır). Bölüm 4 tablosuyla uyumlu: 30°'de boşluklar 28,93° ve 28,65°. `θ_1 < 30,7°` için CosFace daha büyük, `30,7° < θ_1 < 120,7°` için ArcFace daha büyük marj ister; *θ*₁ > 120,7° için (doğru sınıfa çok uzak, eğitim başı) CosFace boşluğu yeniden ArcFace'i geçer.
3. **Marjın üst sınırı.** Her batch'te *P* = 16 sınıf varsa, sınıflar birim küre üzerinde en iyi durumda düzgün bir simpleks oluşturuyorsa ve pozitifler sınıf merkezine çökmüşse, üçlü kayıpta sağlanabilecek en büyük *α* nedir? *α* = 2,5 seçersen ne olur? **Cevap:**  *P* merkezin ikili kosinüsü −1/(*P* − 1) = −1/15. *d*ₐₙ² = 2 − 2·(−1/15) = 2 + 2/15 = 2,1333. *d*ₐₚ² = 0 ise kısıt *d*ₐₙ² ≥ *d*ₐₚ² + *α* yalnız *α* ≤ 2,1333 için sağlanır. *α* = 2,5 için hiçbir yerleşim kısıtı bütün üçlülerde sağlayamaz; her çapanın kaybı pozitif kalır; etkin oran 1,0'da takılır ve gradyan hiç kesilmez. *P* = 50 için sınır 2,0408.

## Konu 4: Yeniden tanıma (ReID)

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 0030).** batch-hard üçlü kaybı için batch neden PK yapısında kurulur? *P* = 16, *K* = 4 için çapa başına kaç pozitif ve kaç negatif vardır?

**Soru 2.** Soru 2 (Aşama 3, Ders 0021): etiket yumuşatma (label smoothing) hedef dağılımı nasıl değiştirir ve neden aşırı öğrenmeyi azaltır?

**Soru 3 (Ders 0029).** takipte bir kimlik değişimi (IDSW) ne demektir ve hareket bilgisi hangi durumda yetmez?

### Neden gerekli

Ders 0029'da SORT'u kurduk: iz, Kalman tahmini ile IoU'ya göre eşlenir. Kararsız yer, bir kişinin başka bir kişinin ya da bir direğin arkasından geçtiği andır. Tahmin kutusu yanlış kişinin kutusuyla örtüşür ve kimlik değişir. Kimlik değişimi sayıma, süre ölçümüne ve "bu kişi bu alandan kaç kez geçti" sorusuna doğrudan zarar verir.

Yeniden tanıma (re-identification, ReID) bu boşluğu görünümle kapatır. Soru şudur: elimde bir kişinin görüntüsü (sorgu, query) ve başka bir zamanda ya da başka bir kameradan çekilmiş binlerce görüntü (galeri, gallery) var; galeride aynı kişinin görüntüleri hangileri? Bu, Ders 0030'daki açık küme aramasının somut uygulamasıdır: kimlikler eğitimde görülmemiştir, karar uzaklıkla verilir.

- **Çok kameralı güvenlik.** Kişi A koridor kamerasından çıkıp lobi kamerasına girer. İki kameranın ortak görüş alanı yoktur; konum bilgisi işe yaramaz, yalnız görünüm kalır.
- **Tek kamerada takip.** Örtülme sonrası eşleme. DeepSORT bunu iz başına son 100 görünüm özniteliğinin galerisiyle yapar (Ders 0032).
- **Araç ReID.** Aynı sorudur, ama ayrışma farklı yerden gelir. Kişide ayırt edici olan kıyafet ve duruştur; poz ve kısmi örtülme zorluk yaratır. Araçta aynı marka ve modelin birçok örneği vardır ve bu örnekler neredeyse aynı görünür; ayrım ince ayrıntıdan (çıkartma, tampon, plaka bölgesi) gelir ve bakış açısı değişimi (ön ile arka) görünümü kökten değiştirir. Yani kişide sınıf içi değişim büyüktür; araçta sınıflar arası benzerlik büyüktür. Yöntem ailesi aynıdır (gömme, üçlü ve kimlik kaybı, CMC ve mAP); farklı olan veri ve artırma tercihleridir.

Bu derste bir ReID temel çizgisini baştan sona kuracağız: değerlendiriciyi sıfırdan yazacak, Ders 0030'un üçlü kaybını kimlik kaybıyla birleştirecek, "güçlü temel çizgi" reçetesinin (Luo ve ark., 1903.07071) her hilesini ölçecek ve sonucu yeniden sıralamayla iyileştireceğiz. Çıktı, Ders 0032'de takipçinin görünüm maliyetini besleyecek gömmedir.

**Veri üzerine açık not.** Market-1501'in resmî indirme adresi yoktur. Bu derste ReID verisi MOT17 eğitim dizilerinin GT kutularından kesilen yaya kırpıntılarıyla kurulur: kimlik = GT iz kimliği; "kamera" = dizi ve 150 karelik zaman bloğu; eğitim, doğrulama ve test kimlikleri kesişmez. Bu Market-1501 değildir. Mutlak sayılar makaledeki sayılarla karşılaştırılamaz; *aynı verideki* göreli farklar (hileleri tek tek eklemek) yorumlanabilir. Eksiklikleri Kod bölümünde sıralıyoruz.

### Sezgi

ReID değerlendirmesi sıradan bir arama değildir: galeriden bazı öğeler sorgu için "geçersiz" sayılır. Sorgu kamera 1'den, kimlik 7'dir. Galeride kamera 1'den aynı kimlikten başka bir görüntü varsa onu bulmak anlamsızdır; zaten aynı kameradadır ve görünüm neredeyse aynıdır. ReID'in sorusu kameralar arası eşlemedir. Bu yüzden aynı kimlik ve aynı kameradan öğeler sıralamadan çıkarılır (çöp, junk); aynı kameradan *farklı* kimlik ise galeride kalır ve yanlış cevap olabilir.

![Sorgu kimlik 7 kamera 1; yedi galeri öğesi; aynı kimlik ve aynı kameradan olan g3 çöp olarak çıkarılır; kalan altı öğe uzaklığa göre sıralanır, doğru eşleşmeler 1, 3 ve 6. sırada; AP 0,7222](gorsel/k4-sek-01.png)

*Şekil 1. ReID değerlendirmesi. Üstte galeri; kesik çizgili g3, sorguyla aynı kimlik ve aynı kameradan olduğu için sıralamadan çıkar. Altta kalan altı öğe uzaklığa göre dizilir. Doğru eşleşmeler 1., 3. ve 6. sıradadır; AP yalnız bu sıralardaki P@k değerlerinin ortalamasıdır. Aynı sorgu için Elle örnek A'da tam sayısal doğrulama var.*

İkinci sezgi kayıplarla ilgilidir. Kimlik kaybı (sınıflandırma) ve üçlü kayıp aynı gömmeye uygulanırsa ikisi farklı şeyler ister. Kimlik kaybı sınıflar arasına *hiper düzlemler* çizer ve açıya duyarlıdır. Üçlü kayıp Öklid uzaklığını sıkıştırır ve normu da kullanabilir. Aynı vektör iki amaca birden hizmet etmek zorunda kalınca biri düşerken diğeri salınabilir. BNNeck bu çatışmayı bir toplu normalleştirme (batch normalization, BN) katmanıyla gevşetir: üçlü kayıp BN'den *önceki* özniteliğe *f*ₜ, kimlik kaybı BN'den *sonraki* özniteliğe *f*ᵢ bağlanır.

![Solda standart boyun: tek öznitelik f hem üçlü kayıba hem tam bağlı katmanla kimlik kaybına gider. Sağda BNNeck: ft üçlü kayba, BN sonrası fi sapmasız tam bağlı katmanla kimlik kaybına gider; çıkarımda fi kullanılır](gorsel/k4-sek-02.png)

*Şekil 2. Standart boyun ile BNNeck (1903.07071, Şekil 5). BNNeck yalnız bir BN katmanı ekler ve sınıflandırıcıdan sapmayı kaldırır; çıkarımda BN sonrası öznitelik *f*ᵢ kullanılır. Parametre sayısı hemen hemen değişmez; eğitim süresi de.*

### Matematik: adım adım

**Gösterim.** *x* görüntü, *y* kimlik, *c* kamera. *f*ₜ ∈ ℝᴰ global ortalama havuzlamadan (GAP) çıkan öznitelik (*D* = 2048), *f*ᵢ BN sonrası öznitelik. *Q* sorgu kümesi, *G* galeri. *d*(*q*, *g*) uzaklık; küçük = benzer. *N* eğitim kimlik sayısı (sınıf sayısı; Ders 0030'daki *C* ile aynı iş), *z* ∈ ℝᴺ logit, *p* = softmax(*z*), *ε* yumuşatma katsayısı. *P*, *K*, *B* = *PK* Ders 0030'daki gibi. [*u*]₊ = max(0, *u*). Üçlü kayıp marjı *α*. Ondalıklar virgülle yazılır. Makale numaraları 1903.07071 (Luo ve ark.) içindir; başka kaynak ayrıca belirtilir.

#### 1. Problem: sorgu, galeri, kamera

Her öğe (*x*, *y*, *c*) üçlüsüdür. Sorgu `q = (x_q, y_q, c_q)` için geçerli galeri ve doğru eşleşmeler:

![Formül: G_q = \{ g \in G : \neg(y_g = y_q \wedge c_g = c_q) \}, \qquad P_q = \{ g \in G_q : y_g = y_q \}.](gorsel/k4-form-01.png)

`G ∖ G_q` çöptür (junk): sorguyla aynı kimlik ve aynı kamera. Sorgunun kendisi de bu kümededir; yani "kendini bulma" kuralla kendiliğinden engellenir (Ders 0030, Hata 5'in ReID biçimi). Aynı kameradan *farklı* kimlik `G_q`'da kalır ve yanlış cevap olabilir. `|P_q| = 0` olan sorgu hiçbir ölçütü tanımlayamaz ve atlanır. Sorgu ile galeri öğeleri uzaklıkla sıralanır: `π_q`, `G_q`'nun *d*(*q*, ·)'ya göre artan dizilişidir ve `rel_q (k) = 1[y_(π_q(k)) = y_q]` *k*. sıranın doğru olup olmadığını söyler.

Veri setleri: Market-1501 yaklaşık 1500 kimlik ve 6 kameralı bir kampüs verisidir; MSMT17 çok daha fazla kamera, kimlik ve ışık, hava çeşitliliği taşır. Bu iki bilgi ders kaynak notlarında yoktur, bellekten yazılmıştır; sayıları ayrıca doğrula. Kişi ve araç farkı Neden bölümünde: kişide sınıf içi değişim (poz, örtülme), araçta sınıflar arası benzerlik (aynı model) ve bakış açısı değişimi baskındır.

#### 2. CMC ve mAP

**CMC.** Sorgu *q* için ilk doğru eşleşmenin sırası `r_q = min{k: rel_q (k) = 1}` olsun. Sıra-*k* doğruluğu ve CMC eğrisi:

![Formül: \mathrm{CMC}(k) = \frac{1}{|Q|} \sum_{q \in Q} \mathbf{1}[r_q \le k].](gorsel/k4-form-02.png)

CMC(*k*) *k*'da azalmaz ve *k* yeterince büyüyünce 1 olur. Rank-1 = CMC(1). CMC yalnız *ilk* doğru eşleşmeye bakar; galeride aynı kimlikten 10 görüntü olsa da 9'unun nerede olduğunu görmez. Bu iş mAP'indir.

**AP ve mAP.** `R_q = |P_q|`, `P_q (k) = (1/k) Σ_(j≤k) rel_q (j)` (*k*. sırada kesilince kesinlik, precision@*k*):

![Formül: \mathrm{AP}_q = \frac{1}{R_q} \sum_{k=1}^{|G_q|} P_q(k)\, \mathrm{rel}_q(k), \qquad \mathrm{mAP} = \frac{1}{|Q|} \sum_{q} \mathrm{AP}_q.](gorsel/k4-form-03.png)

Bunun kesinlik-duyarlılık eğrisinin altındaki alan olduğunu göster: *k*. sıradaki duyarlılık (recall) `R(k) = (1/R_q) Σ_(j≤k) rel_q (j)`. Duyarlılık yalnız doğru eşleşmede artar ve artış `R(k) − R(k − 1) = rel_q (k)/R_q` olur. Basamak integrali `Σ_k[R(k) − R(k − 1)] P_q (k) = (1/R_q) Σ_k P_q (k) rel_q (k)` tam AP'dir. Bu, `sklearn.metrics.average_precision_score`'un tanımıdır; Kod bölümünde ikisini aynı sayıya doğruluyoruz. AP 1'e ancak bütün doğru eşleşmeler listenin başındaysa yaklaşır; tek bir doğru eşleşme sona düşse CMC'yi etkilemez ama AP'yi düşürür.

#### 3. Kimlik kaybı ve etiket yumuşatma

Eğitimde *N* kimlik sınıfı vardır; ağ *z* = *Wf* + *b* logit'lerini üretir. Kimlik kaybı çapraz entropidir (denklem 2): `L_ID = −Σ_(i=1)^N q_i ln p_i`. Sert hedef *q*ᵢ = 1[*i* = *y*]. Etiket yumuşatma (denklem 3, §3.3) hedefi değiştirir:

![Formül: q_i = \begin{cases} 1 - \dfrac{N-1}{N}\varepsilon & i = y \\[2mm] \varepsilon / N & i \ne y \end{cases}, \qquad \textstyle\sum_i q_i = 1.](gorsel/k4-form-04.png)

**Gradyan.** `p_j = e^(z_j)/Σ_m e^(z_m)` için ∂ln *p*ⱼ/∂*z*ᵢ = *δ*ᵢⱼ − *p*ᵢ. Böylece

![Formül: \frac{\partial L_{ID}}{\partial z_i} = -\sum_j q_j(\delta_{ij} - p_i) = -q_i + p_i \sum_j q_j = p_i - q_i.](gorsel/k4-form-05.png)

Gradyan sert ya da yumuşak hedefte aynı biçimdedir: tahmin eksi hedef. Fark, durağan noktadadır. *p* = *q* olduğunda gradyan sıfırdır. Sert hedefte bu `p_y = 1` ister: `z_y − z_i → ∞` (logit'ler sınırsız büyür, ağırlıklar ve öznitelik normu şişer). Yumuşak hedefte durağan nokta sonludur:

![Formül: z_y - z_i = \ln\frac{q_y}{q_i} = \ln\frac{N - (N-1)\varepsilon}{\varepsilon}, \qquad L_{\min} = H(q) = -q_y \ln q_y - (N-1)\tfrac{\varepsilon}{N}\ln\tfrac{\varepsilon}{N}.](gorsel/k4-form-06.png)

*N* = 4, *ε* = 0,1 için `q_y = 0,925`, `q_(i≠y) = 0,025`; logit farkı ln 37 = 3,6109, en iyi kayıp *H*(*q*) = 0,3488. Kod çıktısı bunu doğrular. Sonuç: yumuşak hedefle eğitilen kaybın tabanı sıfır değildir; "kayıp 0'a inmedi" bir hata işareti değildir. Makale gerekçesi: ReID'de test kimlikleri eğitimde yoktur; model eğitim kimliklerinde fazla kendinden emin olmasın (§3.3, *ε* = 0,1).

#### 4. Kimlik kaybı ile üçlü kaybı birlikte kullanmak ve BNNeck

**Çatışma.** Üçlü kayıp `L_Tri = [d_p − d_n + α]_(+)` (denklem 4; Ders 0030'daki *d*ₐₚ, *d*ₐₙ ile aynı, *α* = 0,3) Öklid uzaklığını biçimler. Birim olmayan *a*, *b* için

![Formül: \|a - b\|_2^2 = \|a\|^2 + \|b\|^2 - 2\|a\|\|b\|\cos\theta_{ab}, \qquad z_j = \|w_j\|\,\|f\|\cos\phi_j + b_j.](gorsel/k4-form-07.png)

Sol formül Öklid uzaklığının hem açıyı hem normu içerdiğini, sağ formül kimlik logit'inin açıya ve norma ‖*f*‖ bağlı olduğunu gösterir. Kimlik kaybı normu büyüterek de azalır; üçlü kayıp aynı vektörde normu uzaklık içinde hisseder. Makale bunu şöyle söyler (§3.5): kimlik kaybı kosinüs uzaklığını, üçlü kayıp Öklid uzaklığını iyileştirir; ikisi aynı vektöre bağlıysa biri düşerken öteki salınabilir. Bu bir gözlem ve gerekçedir; kanıt değildir. Kod bölümündeki ablasyon bunu bu veri için sınar.

**BNNeck.** GAP çıktısı *f*ₜ üçlü kayba gider; BN uygulanır *f*ᵢ = *γf̂* + *β* (`f̂ = (f_t − μ_B)/√(σ_B^2 + ε)`, *γ* = 1, *β* = 0 ilk değer) ve *f*ᵢ sapmasız bir tam bağlı katmana, yani kimlik kaybına gider (Şekil 2). Üç sonuç türetilir.

![Türetme kartı: 4. Kimlik kaybı ile üçlü kaybı birlikte kullanmak ve BNNeck](gorsel/k4-tur-01.png)

*Türetme kartı: Kimlik kaybı ile üçlü kaybı birlikte kullanmak ve BNNeck (adımlar numaralı).*

**Çıkarım.** Makale *f*ᵢ'yi seçer ve kosinüs uzaklığını kullanır: `d_cos = 1 − û^T v̂`. L2 normalli vektörlerde ‖*û* − *v̂*‖² = 2 − 2 cos *θ* (Ders 0030, Önce hatırla Soru 3): sıralama aynıdır. Normalleştirilmemiş *f*ₜ ile Öklid ise normdan etkilenir. Makalenin Tablo 2 sonucu: *f*ᵢ için kosinüs mAP'i Öklid'den yüksektir (Market-1501: 85,7 ve 83,7); *f*ₜ için iki uzaklık hemen hemen eşittir (85,7 ve 85,5).

**Bu derste uygulanan toplam kayıp**: `L = L_ID + L_Tri`. Üçlü kayıp Ders 0030'un `batch_hard` işleviyle hesaplanır; girdisi *f*ₜ/‖*f*ₜ‖ ve Öklid uzaklığıdır (`kok=True`), marj *α* = 0,3. Makalenin kodu üçlü kaybı normalleştirilmemiş *f*ₜ üzerinde mi hesaplar bilmiyorum; kaynak notunda yok. Bu fark, BNNeck kazancının bizdeki değerini makaledekinden farklı kılabilir.

#### 5. Güçlü temel çizgi reçetesi

Makalenin standart temel çizgisi (§2): ImageNet ağırlıklı ResNet-50, *P* = 16, *K* = 4, 256×128 girdi, 10 piksel dolgu ve rastgele kırpma, yatay çevirme, normalize, üçlü kayıp (*α* = 0,3) + kimlik kaybı, Adam, 3,5×10⁻⁴, 120 epoch. Reçete bu temel çizgiye altı hile ekler (Tablo 1, Market-1501; her satır öncekinin üstüne eklenir):

![Tablo](gorsel/k4-tab-01.png)

**(a) Isınma (§3.1).** Önceden eğitilmiş gövdeye rastgele ilklendirilmiş bir sınıflandırıcı eklenir. İlk adımlarda sınıflandırıcı gradyanı büyüktür ve gövdeyi bozabilir; küçük öğrenme oranından başlamak bunu yumuşatır (makalenin gerekçesi; bu derste ayrı bir sınaması yok). Makale 10 epoch boyunca 3,5×10⁻⁵'ten 3,5×10⁻⁴'e doğrusal artırır; 40. epoch'ta 3,5×10⁻⁵, 70.'te 3,5×10⁻⁶. Aynı çizelge toplam adım sayısı *T* cinsinden:

![Formül: \eta(t) = \begin{cases} \eta_0\,(0{,}1 + 0{,}9\, t/(T/12)) & t \lt T/12 \\ \eta_0 & T/12 \le t \lt T/3 \\ \eta_0/10 & T/3 \le t \lt 7T/12 \\ \eta_0/100 & t \ge 7T/12 \end{cases}, \qquad \eta_0 = 3{,}5 \times 10^{-4}.](gorsel/k4-form-08.png)

Oranlar makaledeki 10, 40, 70 / 120'ye karşılık gelir. Dikkat: metinden çıkan denklem (1) ilk satırı 3,5×10⁻⁵×*t*/10 olarak verir; bu *t* = 10'da 3,5×10⁻⁵ eder ve hemen ardından gelen 3,5×10⁻⁴ basamağıyla uyuşmaz. Metin ve Şekil 3 "3,5×10⁻⁵'ten 3,5×10⁻⁴'e artış" der; biz metni izledik. Denklemin metinden çıkarımında bir yazım hatası olabilir; emin değilim.

**(b) Rastgele silme (§3.2).** Olasılık *p*ₑ = 0,5; bölge alanı *S*ₑ = *S*·*U*(0,02; 0,4) ve en-boy oranı *U*(0,3; 3,33); rastgele bir sol-üst köşe seçilir, bölge görüntüye sığmazsa yeniden çekilir; bölge görüntünün ortalama değeriyle doldurulur. Silinen alanın ilk-bakışta beklentisi 0,5×0,21 = 0,105 olurdu; yeniden çekme büyük bölgeleri eler ve gerçek ortalama biraz küçüktür. Kod çıktısı bunu ölçer. Neden işe yarar: ReID'de kişiler çoğu zaman bir şeyin arkasında kalır (örtülme); silme aynı örtülmeyi eğitimde taklit eder ve ağı tek bir bölgeye bağımlı olmaktan alıkoyar.

**(c) Etiket yumuşatma**: adım 3, *ε* = 0,1.

**(d) Son adım (last stride) = 1 (§3.4).** ResNet-50'nin son aşaması (`layer4`) uzamsal çözünürlüğü yarıya indirir. 256×128 girdide gövde 8×4 harita verir. İlk bloğun 3×3 evrişimi ve kısayol evrişiminin adımı 2'den 1'e çekilirse harita 16×8 olur. Konum sayısı 32'den 128'e (4 kat) çıkar; `layer4`'ün ilk 1×1 evrişimi dışındaki işlem yaklaşık 4 kat artar. Parametre sayısı değişmez. Kod çıktısı iki harita boyutunu ve eğitim hızı farkını verir.

**(e) BNNeck**: adım 4. **(f) Merkez kaybı (§3.6)**: üçlü kayıp yalnız *d*ₚ − *d*ₙ farkına bakar; *d*ₚ = 0,3, *d*ₙ = 0,5 ile *d*ₚ = 1,3, *d*ₙ = 1,5 aynı kaybı verir. Merkez kaybı mutlak değeri de bağlar:

![Formül: L_C = \frac{1}{2}\sum_{j=1}^{B}\|f_{t,j} - c_{y_j}\|_2^2, \qquad L = L_{ID} + L_{Tri} + \beta L_C, \quad \beta = 0{,}0005.](gorsel/k4-form-09.png)

Makalede en küçük kazançtır (+0,4 rank-1, +0,2 mAP). Bu derste uygulamıyoruz; sınıf merkezlerini ayrıca öğrenmek gerekir ve kazanç küçüktür.

#### 6. k-karşılıklı yeniden sıralama

Çıkarımdan sonra, sorgu ve galeri arasındaki uzaklıkları galerinin *kendi* komşuluk yapısıyla düzeltir. Makale bunu Tablo 4'te "RK" olarak kullanır ve kaynak [26]'ya atıf yapar (Zhong ve ark., 2017). Aşağıdaki denklemleri bu yöntemin tanımından yazdım; yöntemin makalesi kaynak notlarında yok ve denklemleri metinden doğrulayamadım. `N(p, k)` *p*'nin *k* en yakın komşusu (*p* dahil) olsun.

![Formül: R(p, k) = \{ g : g \in \mathcal N(p, k) \wedge p \in \mathcal N(g, k) \}, \qquad R^*(p, k) = R(p, k) \cup \bigcup_{q \in R(p,k)} R\big(q, \tfrac{k}{2}\big),](gorsel/k4-form-10.png)

burada birleşime yalnız |*R*(*p*, *k*) ∩ *R*(*q*, *k*/2)| ≥ 2/3|*R*(*q*, *k*/2)| koşulunu sağlayan *q*'lar katılır. Küme üyelerine Gauss ağırlığı verilir ve vektör oluşturulur:

![Formül: V_{p,g} = \frac{e^{-d(p,g)}}{\sum_{g' \in R^*(p,k_1)} e^{-d(p,g')}}\ \ (g \in R^*), \quad V_{p,g} = 0\ \text{(aksi)}.](gorsel/k4-form-11.png)

Yerel sorgu genişletmede `V_p ← 1/k_2Σ_(g ∈ N(p, k_2)) V_g`. İki öğenin Jaccard uzaklığı vektörlerin örtüşmesidir ve son uzaklık orijinal uzaklıkla karışımdır:

![Formül: d_J(p, g) = 1 - \frac{\sum_i \min(V_{p,i}, V_{g,i})}{\sum_i \max(V_{p,i}, V_{g,i})}, \qquad d^*(p, g) = (1 - \lambda)\, d_J(p, g) + \lambda\, d(p, g).](gorsel/k4-form-12.png)

Kullandığımız değerler *k*₁ = 20, *k*₂ = 6, *λ* = 0,3. Sezgi: gerçek eşleşme *g*, sorgu *p*'nin karşılıklı komşusudur ve iki öğenin komşuluk kümeleri büyük ölçüde örtüşür; yanlış ama görünüşte benzer öğenin komşuları başka yerdedir. Makale yeniden sıralamayla Market-1501'de rank-1 95,4, mAP 94,2 bildirir (Tablo 4, "Ours (RK)"). Bedeli: *n* = |*Q*| + |*G*| için *n*×*n* matris; sorgu geldikçe çevrimiçi çalışmaz, galerinin tamamını görmek ister. Takip gibi çevrimiçi kullanımda uygun değildir.

#### 7. Kamera ve alan kayması; OSNet ve Torchreid

Model bir sahnede eğitilip başka sahnede test edilince (alan kayması, domain shift) başarı düşer: arka plan, ışık, çözünürlük, bakış açısı ve kıyafet dağılımı değişir. Makale bunu Tablo 3'te ölçer: eğitim Market-1501, test DukeMTMC-reID (M→D) ve tersi (D→M). Standart temel çizgi M→D'de rank-1 24,4, mAP 12,9; D→M'de 34,2 ve 14,5 verir; aynı veri setinde 87,7 ve 74,0 iken. Üç hilenin (ısınma, etiket yumuşatma, BNNeck) alanlar arası başarıyı artırdığı, adım değişikliği ve merkez kaybının belirgin etkisi olmadığı, rastgele silmenin ise *zarar verdiği* bildirilir (M→D'de 26,3 → 21,5 rank-1). Silmesiz son model M→D'de rank-1 41,4, mAP 25,7; D→M'de 54,3 ve 25,5 verir. Makalenin yorumu: silme modelin eğitim alanına daha çok uyarlanmasına yol açar. Yani aynı-alan ablasyonundaki en iyi hile alanlar arası sonucu bozabilir; hileleri hangi koşulda ölçtüğünü bil.

Bu derste alan kaymasını iki sayıyla görürüz: eğitim dizilerinden ayrılan, *aynı sahnede yeni kimlikler* (doğrulama) ve *hiç görülmeyen iki sahne* (test). İkisinde de kimlikler yenidir; fark yalnız sahnededir. İki kümenin zorluğu da farklı olabilir (kalabalık, çözünürlük); bu yüzden fark kayma için bir işarettir, tek başına kanıt değildir.

OSNet (Zhou ve ark.), ReID için tasarlanmış hafif bir ağdır: çok ölçekli öznitelikleri tek blokta birleştirir ve ResNet-50'den çok daha az parametreyle rekabetçi sonuç verir. Torchreid, bu ağları, ReID veri setlerini, kayıpları (softmax, üçlü) ve değerlendirmeyi (yeniden sıralama dahil) bir arada sunan bir PyTorch kütüphanesidir. İkisi de kaynak notlarında yok; bu paragraf bellekten yazıldı ve sayı içermez. Kütüphane bu ortamda kurulu değil ve ders bütün adımları sıfırdan yazmak için ResNet-50 kullanır. Takipte hız önemlidir; hafif ağın değeri orada ortaya çıkar (Ders 0032).

#### 8. Takipte görünüm özniteliği olarak kullanım

DeepSORT (1703.07402 §2, denklem 3-5) her tespit kutusu *d*ⱼ için ‖*r*ⱼ‖ = 1 olan bir görünüm tanımlayıcısı *r*ⱼ hesaplar ve iz *k* için son *L*ₖ = 100 tanımlayıcının galerisini *R*ₖ tutar. İz *i* ile tespit *j* arasındaki görünüm uzaklığı galerideki en küçük kosinüs uzaklığıdır:

![Formül: d^{(2)}(i, j) = \min\{ 1 - r_j^\top r_k^{(i)} \mid r_k^{(i)} \in R_i \}, \qquad c_{i,j} = \lambda\, d^{(1)}(i, j) + (1 - \lambda)\, d^{(2)}(i, j).](gorsel/k4-form-13.png)

*d*⁽¹⁾ Mahalanobis uzaklığıdır (Ders 0028). Bu dersin *f*ᵢ vektörü *r*ⱼ yerine konabilir: L2 normalle, iz galerisine ekle, kosinüsün en küçüğünü al. DeepSORT'un kendi tanımlayıcısı 128 boyutlu küçük bir ağdır (kaynakta 2.800.864 parametre) ve büyük bir kişi ReID veri kümesinde eğitilmiştir. Her karede her kutu için ResNet-50 çalıştırmak pahalıdır; takipte kullanılan ağın boyutu bir hız bütçesi sorusudur. Ders 0032 bu birleşimi kodlar.

### Elle örnek

Üç küçük örnek. Her ara sayıyı kâğıtta bul, sonra kodun çıktısıyla karşılaştır. Bölüm "Kod"da aynı hesaplar çalışır.

#### A. Sorgu, galeri, çöp, AP ve CMC (Şekil 1'in sayıları)

Galeri 7 öğedir (kimlik, kamera): *g*₁ = (7, *k*2), *g*₂ = (3, *k*2), *g*₃ = (7, *k*1), *g*₄ = (7, *k*3), *g*₅ = (9, *k*1), *g*₆ = (4, *k*2), *g*₇ = (7, *k*2). İki sorgu: *q*₁ = (7, *k*1) ve *q*₂ = (9, *k*3). Uzaklıklar:

![Tablo](gorsel/k4-tab-02.png)

***q*₁ (kimlik 7, kamera 1).** Çöp: aynı kimlik ve aynı kamera, yani *g*₃ (0,1 ile en yakın olsa da). Geçerli galeri 6 öğe. Doğru eşleşmeler başka kameradaki kimlik 7: *g*₁, *g*₄, *g*₇, yani *R*₁ = 3. Sıralama: *g*₁ (0,2, doğru), *g*₂ (0,3, yanlış), *g*₄ (0,5, doğru), *g*₅ (0,6, yanlış), *g*₆ (0,7, yanlış), *g*₇ (0,9, doğru). Doğrular 1., 3. ve 6. sıradadır: *P*(1) = 1/1, *P*(3) = 2/3, *P*(6) = 3/6. AP₁ = (1 + 0,6667 + 0,5)/3 = 0,7222. İlk doğru sıra 1.

***q*₂ (kimlik 9, kamera 3).** Çöp yok (kimlik 9 ve kamera 3 olan öğe galeride yok). Doğru eşleşme yalnız *g*₅ (*R*₂ = 1). Sıralama: *g*₁ (0,2), *g*₂ (0,4), *g*₅ (0,45, doğru), *g*₃, *g*₄, *g*₆, *g*₇. Doğru 3. sırada: AP₂ = *P*(3) = 1/3 = 0,3333. İlk doğru sıra 3.

**Toplam.** mAP = (0,7222 + 0,3333)/2 = 0,5278. CMC: sıra-1'de yalnız *q*₁ doğru, CMC(1) = 1/2; CMC(2) = 1/2; CMC(3) = 1; CMC(4) = 1. Çöpü çıkarmasaydık *g*₃ *q*₁'in listesinin başına girerdi: doğrular 1., 2., 4., 7. sıra, *R* = 4, AP₁ = (1 + 1 + 0,75 + 0,5714)/4 = 0,8304 ve mAP 0,5818 çıkardı. Yani dışlamamak mAP'i 0,054 şişirir. Rank-1 burada değişmez (*g*₃ de doğru olduğundan).

```
CMC(1..4) = [0.5, 0.5, 1.0, 1.0]  mAP = 0.5278  sorgu = 2
kaba döngü: rank-1 0.5000, mAP 0.5278; sklearn mAP 0.5278
dışlama KAPALI: CMC(1..4) = [0.5, 0.5, 1.0, 1.0]  mAP = 0.5818
```

#### B. Etiket yumuşatma: *N* = 4, *ε* = 0,1, logit *z* = (2, 1, 0, 0), doğru sınıf ilki

Hedef: `q_y = 1 − 3/4·0,1 = 0,925`; diğerleri 0,1/4 = 0,025; toplam 0,925 + 3·0,025 = 1. Üsler: *e*² = 7,3891, *e*¹ = 2,7183, *e*⁰ = 1; toplam 12,1074. *p* = (0,6103; 0,2245; 0,0826; 0,0826). Kayıp:

![Formül: L = -(0{,}925 \ln 0{,}6103 + 0{,}025 \ln 0{,}2245 + 2 \cdot 0{,}025 \ln 0{,}0826) = 0{,}4567 + 0{,}0373 + 0{,}1247 = 0{,}6188.](gorsel/k4-form-14.png)

Gradyan *p* − *q* = (−0,3147; 0,1995; 0,0576; 0,0576); toplamı sıfır. Sert hedefle (*q* = (1, 0, 0, 0)) kayıp −ln 0,6103 = 0,4938 ve gradyan (−0,3897; 0,2245; 0,0826; 0,0826) olurdu: yumuşak hedef doğru sınıfın gradyanını küçültür, öbür üç sınıfı ise daha az iter. Bu *N* = 4 için en iyi kayıp *H*(*q*) = 0,3488; durağan noktada logit farkı ln 37 = 3,6109. Şu anki farkımız *z*₁ − *z*₃ = 2, hedefin altında.

```
p = [0.6103, 0.22452, 0.08259, 0.08259]
L = 0.61881; autograd gradyan = [-0.3147, 0.19952, 0.05759, 0.05759]; p - q = [-0.3147, 0.19952, 0.05759, 0.05759]
torch label_smoothing ile fark: 0.00e+00
N=4: en iyi kayıp H(q) = 0.3488, optimumda logit farkı = 3.6109
N=100: en iyi kayıp H(q) = 0.7778, optimumda logit farkı = 6.8035
```

#### C. BNNeck: *f*ₜ için dört örnek, iki boyut

*f*ₜ = [(1, 2), (3, 0), (5, 4), (3, 6)]. Boyut 1: ortalama 3, varyans (4 + 0 + 4 + 0)/4 = 2. Boyut 2: ortalama 3, varyans (1 + 9 + 1 + 9)/4 = 5. BN (*γ* = 1, *β* = 0) her boyutu √2 ve √5'e böler:

![Formül: f_i = [(-1{,}4142;\ -0{,}4472),\ (0;\ -1{,}3416),\ (1{,}4142;\ 0{,}4472),\ (0;\ 1{,}3416)].](gorsel/k4-form-15.png)

Kare normlar: 2 + 0,2 = 2,2; 0 + 1,8 = 1,8; 2,2; 1,8. Ortalama 2,0 = *D*. Tek tek normlar eşit değildir (√(2,2) ≠ √(1,8)); eşit olan batch ortalamasıdır. Yani "kürenin yüzeyi" sıkı bir kısıt değil, ortalamada tutan bir eğilimdir. Bölüm "Kod" aynı özdeşliği 64×2048 rastgele özniteliğe uygular.

```
ortalama = [3.0, 3.0]  varyans (biased) = [2.0, 5.0]
fi = [[-1.414199948310852, -0.4472000002861023], [0.0, -1.341599941253662], [1.414199948310852, 0.4472000002861023], [0.0, 1.341599941253662]]
kare norm = [2.200000047683716, 1.7999999523162842, 2.200000047683716, 1.7999999523162842]  ortalama = 2.0 (= D = 2)
```

### Kod: sıfırdan ve doğrulama

Dosya: `asama-5/kod/0031_yeniden_tanima_reid.py`. Çalıştırma: `asama-5\.venv-gpu\Scripts\python.exe araclar\gpu_calistir.py asama-5\.venv-gpu\Scripts\python.exe -X utf8 asama-5\kod\0031_yeniden_tanima_reid.py > asama-5\kod\cikti\0031_cikti.txt`. GPU kullanır (PyTorch, bf16 karışık duyarlık). Toplam süre bu çalıştırmada 192 sn; tepe GPU belleği 2,41 GB. Tohum sabit. Ders 0030'dan `batch_hard` içe aktarılır (AST ile; betik koşmaz, işlev çekilir); üçlü kaybı yeniden yazmıyoruz.

#### Veri ve kurulumun sınırları

MOT17'nin FRCNN dizilerinin `gt.txt` dosyasından yaya kırpıntıları çıkarılır: sınıf 1 (yaya), güvenilir bayrak 1, görünürlük ≥ 0,5, kutu yüksekliği ≥ 48 piksel; her 8. kare; kutu 256×128'e yeniden boyutlandırılır. Kimlik = (dizi, GT iz kimliği). Eğitim dizileri 04, 05, 10, 11, 13; test dizileri 02 ve 09 (eğitimde hiç görülmeyen sahneler). Eğitim dizilerinin her 5. kimliği *doğrulama* için ayrılır (aynı sahne, yeni kimlik). "Kamera" = dizi ve 150 karelik zaman bloğu; blok kenarından 20'şer kare atılır (bloklar arası 40 karelik boşluk). Kimlik kesişimi sıfırdır ve kodda `assert` ile denetlenir. Bu bir ReID veri seti değildir; sınırları şunlardır:

- Aynı sahnenin zaman blokları "kamera" sayılır: bakış açısı, arka plan ve ışık hemen hemen aynıdır. Market-1501'deki gerçek kameralar arası fark yoktur; görev daha kolaydır.
- Eğitim: 3147 kırpıntı, 293 kimlik. Doğrulama: 1127 kırpıntı, 68 kimlik, 167 sorgu. Test: 947 kırpıntı, 69 kimlik, 8 kamera, 205 sorgu. Çok küçüktür.
- Her koşu 840 adım × 64 görüntü; 3147 kırpıntıda bu yaklaşık 17 epoch'tur (makale 120 epoch). Her koşu tek tohumla yapıldı.
- Üçlü kayıp normalleştirilmiş *f*ₜ üzerinde (Ders 0030'un `batch_hard`'ı); merkez kaybı yok.

Sonuç: aşağıdaki sayılar ± birkaç puan gürültü taşır. Büyük farklar (ince ayar, yeniden sıralama) güvenilir okunur; 1-3 puanlık farklar okunmaz.

#### 1. Değerlendirici ve kaba doğrulayıcı

Vektörel değerlendirici her sorgu için çöpü maskeler, sıralar ve AP'yi (1/*R*) Σₖ *P*(*k*) rel(*k*) ile hesaplar. Kaba doğrulayıcı aynı tanımı saf Python döngüleriyle uygular ve `sklearn.metrics.average_precision_score` ile karşılaştırır:

```
def cmc_map(D, qid, gid, qcam, gcam, kmax=20):
    """D: (nq, ng) uzaklık, küçük = benzer. Aynı kimlik VE aynı kamera olan galeri öğeleri sorgu için çöptür (junk) ve
    sıralamadan çıkarılır. Geçerli eşleşmesi olmayan sorgu atlanır. Dönüş: CMC (kmax,), mAP, sayılan sorgu sayısı."""
    cmc = np.zeros(kmax)
    ap_listesi = []
    for i in range(len(qid)):
        gecerli = ~((gid == qid[i]) & (gcam == qcam[i]))
        sira = np.argsort(D[i][gecerli], kind="stable")
        esles = (gid[gecerli][sira] == qid[i]).astype(np.float64)
        R = esles.sum()
        if R == 0:
            continue
        ilk = int(np.argmax(esles))                       # ilk doğru eşleşmenin 0 tabanlı sırası
        cmc[ilk:] += 1.0                                  # k >= ilk+1 için rank-k = 1
        kum = np.cumsum(esles)
        ap_listesi.append(float((kum / np.arange(1, len(esles) + 1) * esles).sum() / R))   # AP = (1/R) sum_k P@k rel_k
    n = len(ap_listesi)
    return cmc[:kmax] / n, float(np.mean(ap_listesi)), n


def cmc_map_kaba(D, qid, gid, qcam, gcam):
    """Saf Python doğrulaması: tanımı sözcük sözcük uygular, sklearn average_precision_score ile karşılaştırır."""
    r1, aps, aps_sk = 0, [], []
    for i in range(len(qid)):
        liste = [(D[i][j], gid[j] == qid[i]) for j in range(len(gid)) if not (gid[j] == qid[i] and gcam[j] == qcam[i])]
        liste.sort(key=lambda t: t[0])
        if not any(h for _, h in liste):
            continue
        r1 += liste[0][1]
        hit, toplam, ap = 0, sum(h for _, h in liste), 0.0
        for k, (_, h) in enumerate(liste, 1):
            if h:
                hit += 1
                ap += hit / k
        aps.append(ap / toplam)
        aps_sk.append(average_precision_score([h for _, h in liste], [-d for d, _ in liste]))
    return r1 / len(aps), float(np.mean(aps)), float(np.mean(aps_sk))
```

Elle örnekteki 7 öğelik galeri bu işlevlere verilir ve 0,5278 çıkar (yukarıda). Gerçek özniteliklerde de (ImageNet ağırlıklı ResNet-50, doğrulama kümesi) üçü aynı sayıyı verir. Dışlama kapatılınca sorgu kendisini bulur:

```
vektörel: rank-1 0.736527, mAP 0.571012 (167 sorgu); kaba: rank-1 0.736527, mAP 0.571012; sklearn mAP 0.571012
aynı kamera dışlaması KAPALI (sorgu kendisini bulur): rank-1 1.0000, mAP 0.6954
```

#### 2. Kayıp, rastgele silme, öğrenme oranı

Etiket yumuşatmalı kayıp elle yazıldı ve `F.cross_entropy(label_smoothing=0.1)` ile farkı 0 çıktı (elle örnek B). Gradyan *p* − *q* autograd ile aynıdır. Rastgele silme makalenin hiper parametreleriyle, ısınma çizelgesi de aşağıda:

```
def ce_yumusak(logit, y, eps):
    """Kimlik kaybı, etiket yumuşatmalı (1903.07071 denklem 3): q_y = 1 - (N-1) eps / N, diğerleri eps / N."""
    N = logit.shape[1]
    q = torch.full_like(logit, eps / N)
    q.scatter_(1, y[:, None], 1.0 - (N - 1) * eps / N)
    return -(q * F.log_softmax(logit, dim=1)).sum(1).mean()


def rastgele_silme(x, gen, p=0.5, se=(0.02, 0.4), r1=0.3):
    """Rastgele silme (1903.07071 §3.2). x: (B,3,H,W). p olasılıkla, alanı S*U(se) ve en-boy oranı U(r1, 1/r1) olan
    bir dikdörtgen seçilir; sığmazsa yeniden çekilir (en çok 100 deneme). Bölge görüntünün kanal ortalamasıyla doldurulur."""
    B, _, H, W = x.shape
    silinen = torch.zeros(B)
    for b in range(B):
        if torch.rand(1, generator=gen).item() > p:
            continue
        for _ in range(100):
            alan = H * W * (se[0] + (se[1] - se[0]) * torch.rand(1, generator=gen).item())
            oran = r1 + (1 / r1 - r1) * torch.rand(1, generator=gen).item()
            h, w = int(round(math.sqrt(alan * oran))), int(round(math.sqrt(alan / oran)))
            if h < H and w < W:
                y0_ = int(torch.randint(0, H - h + 1, (1,), generator=gen))
                x0_ = int(torch.randint(0, W - w + 1, (1,), generator=gen))
                x[b, :, y0_:y0_ + h, x0_:x0_ + w] = x[b].mean(dim=(1, 2), keepdim=True)
                silinen[b] = h * w / (H * W)
                break
    return x, silinen


def lr_cizelge(t, T, lr0=3.5e-4, isinma=True):
    """1903.07071 §3.1: toplam T adımın T/12'sinde ısınma (0,1*lr0 -> lr0 doğrusal), T/3'te lr0/10, 7T/12'de lr0/100.
    Isınmasız standart temel çizgide ısınma yok, lr0 sabit başlar (düşürme noktaları aynı)."""
    w = T / 12
    if isinma and t < w:
        return lr0 * (0.1 + 0.9 * t / w)
    if t < T / 3:
        return lr0
    return lr0 / 10 if t < 7 * T / 12 else lr0 / 100
```

```
silinen örnek oranı 0.4983 (beklenen 0,5); silinen alan ortalaması 0.1019; silinenler içinde 0.2046 (U(0,02; 0,4) ortalaması 0,21); en büyük 0.4020
```

```
t=  0: ısınmalı 3.500e-05  ısınmasız 3.500e-04
t= 35: ısınmalı 1.925e-04  ısınmasız 3.500e-04
t= 69: ısınmalı 3.455e-04  ısınmasız 3.500e-04
t= 70: ısınmalı 3.500e-04  ısınmasız 3.500e-04
t=279: ısınmalı 3.500e-04  ısınmasız 3.500e-04
t=280: ısınmalı 3.500e-05  ısınmasız 3.500e-05
t=489: ısınmalı 3.500e-05  ısınmasız 3.500e-05
t=490: ısınmalı 3.500e-06  ısınmasız 3.500e-06
t=839: ısınmalı 3.500e-06  ısınmasız 3.500e-06
```

Silinen örnek oranı beklenen 0,5'e yakın (0,4983). Silinen alanın ortalaması 0,1019: yeniden çekme büyük bölgeleri eler ve ilk bakışta 0,105 olan beklentiden biraz aşağıda kalır; silinenlerin içinde 0,2046, *U*(0,02; 0,4)'ın ortalaması olan 0,21'e yakın. En büyük 0,4020: yuvarlama nedeniyle 0,4'ü çok az aşabilir. Çizelge *T* = 840 için ısınma 70 adımda biter, düşürmeler 280 ve 490'dadır.

BN katmanı: batch ortalama kare normu ve ters yayılım formülü (Matematik adım 4):

```
rastgele 64 x 2048, BN eğitim kipi: ortalama kare norm = 2048.00 (D = 2048; eps gamma = 1, beta = 0)
BN gradyanı: autograd ile (g - ort(g) - xh * ort(g * xh)) / sigma farkı 4.44e-16
  gradyanın sütun ortalaması en çok 2.26e-17; gradyan ile xh iç çarpımı en çok 8.76e-13
```

64×2048 rastgele öznitelikte kare norm tam *D* çıkar. Ters yayılım formülü autograd'dan 4,4×10⁻¹⁶ farklıdır; gradyanın batch ortalaması ve *f̂* ile iç çarpımı sıfırdır (≤ 10⁻¹²). Matematikteki iki özdeşlik doğrulandı.

![Öğrenme oranı çizelgesi: ısınmalı ve ısınmasız, 840 adım](gorsel/k4-sek-03.png)

*Şekil 3. Öğrenme oranı çizelgesi (*T* = 840). Isınmalı koşuda ilk 70 adımda doğrusal artış, 280 ve 490. adımlarda 10 kat düşüş; ısınmasız koşuda *η*₀ ile başlanır. Düşürme noktaları aynıdır.*

#### 3. Model ve eğitim

ResNet-50 (ImageNet ağırlığı) gövdesi. `stride1=True` son aşamanın adımını 1 yapar; `bnneck=True` GAP çıktısından sonra BN ve sapmasız tam bağlı katman ekler. `egit` her adımda *P* = 16 kimlik ve kimlik başına *K* = 4 kırpıntı çeker, Ders 0030'un `batch_hard`'ı ile üçlü kaybı (Öklid, *α* = 0,3, *f*ₜ L2 normalli) ve kimlik kaybını toplar:

```
class ReIDAg(nn.Module):
    """ResNet-50 (ImageNet) + GAP. stride1: layer4'ün adımı 1 (öznitelik haritası 8x4 -> 16x8). bnneck: ft -> BN -> fi -> FC (sapmasız)."""

    def __init__(self, n_sinif, stride1, bnneck):
        super().__init__()
        r = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1)
        if stride1:
            r.layer4[0].conv2.stride = (1, 1)
            r.layer4[0].downsample[0].stride = (1, 1)
        self.govde = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2, r.layer3, r.layer4)
        self.bnneck = bnneck
        self.bn = nn.BatchNorm1d(2048) if bnneck else None
        self.fc = nn.Linear(2048, n_sinif, bias=not bnneck) if n_sinif else None
        if self.fc is not None:
            nn.init.kaiming_normal_(self.fc.weight)
            if self.fc.bias is not None:
                nn.init.zeros_(self.fc.bias)

    def forward(self, x):
        h = self.govde(x)
        ft = h.mean(dim=(2, 3)).float()
        fi = self.bn(ft) if self.bnneck else ft
        return ft, fi, (self.fc(fi) if self.fc is not None else None)


def egit(ad, T, guclu, stride1, bnneck, isinma, ls_eps, P=16, K=4, marj=0.3, lr0=3.5e-4, seed=0):
    """Kimlik kaybı (CE, isteğe bağlı yumuşatma) + üçlü kayıp (Ders 0030 batch_hard, Öklid, marj 0,3).
    bnneck=False: iki kayıp da aynı f üzerinde; bnneck=True: üçlü kayıp ft'de, kimlik kaybı fi'de."""
    tohum(seed)
    gen = torch.Generator().manual_seed(seed)
    rng = np.random.RandomState(seed)
    model = ReIDAg(len(sozluk), stride1, bnneck).to(cihaz).to(memory_format=torch.channels_last)
    opt = torch.optim.Adam(model.parameters(), lr=lr0)
    kim_idx = [np.where(ye == c)[0] for c in range(len(sozluk))]
    uygun = [c for c in range(len(sozluk)) if len(kim_idx[c]) >= K]
    Xe_t = torch.from_numpy(Xe)
    gecmis = []
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    model.train()
    for t in range(T):
        lr = lr_cizelge(t, T, lr0, isinma)
        for g in opt.param_groups:
            g["lr"] = lr
        kimlikler = rng.choice(uygun, P, replace=False)
        idx = np.concatenate([rng.choice(kim_idx[c], K, replace=False) for c in kimlikler])
        y = torch.from_numpy(np.repeat(np.arange(P), K)).to(cihaz)          # batch içi etiket (üçlü kayıp için yeter)
        yc = torch.from_numpy(ye[idx]).to(cihaz)                           # gerçek sınıf (kimlik kaybı için)
        x = artir(Xe_t[idx], gen, guclu)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ft, fi, logit = model(x)
        L_id = ce_yumusak(logit.float(), yc, ls_eps) if ls_eps > 0 else F.cross_entropy(logit.float(), yc)
        L_uc, aktif = batch_hard(F.normalize(ft, dim=1), y, marj, kok=True)
        L = L_id + L_uc
        opt.zero_grad(set_to_none=True)
        L.backward()
        opt.step()
        if t % 20 == 0 or t == T - 1:
            gecmis.append((t, lr, float(L_id), float(L_uc), float(aktif)))
    sn = time.time() - t0
    print(f"[{ad}] {T} adım, {sn:.0f} sn ({T * P * K / sn:.0f} görüntü/sn), tepe GPU belleği {torch.cuda.max_memory_allocated() / 2**30:.2f} GB, "
          f"son kayıp: kimlik {gecmis[-1][2]:.3f}, üçlü {gecmis[-1][3]:.3f}")
    return model, np.array(gecmis)
```

Last stride'ın öznitelik haritasına etkisi ve üç koşunun hızı (aynı `egit`, yalnız bayraklar farklı):

```
last stride 2: 256 x 128 girdi için öznitelik haritası (2048, 8, 4)
last stride 1: 256 x 128 girdi için öznitelik haritası (2048, 16, 8)
[standart] 840 adım, 50 sn (1081 görüntü/sn), tepe GPU belleği 2.18 GB, son kayıp: kimlik 0.021, üçlü 0.004
[güçlü -BNNeck] 840 adım, 55 sn (977 görüntü/sn), tepe GPU belleği 2.41 GB, son kayıp: kimlik 1.082, üçlü 0.022
[güçlü] 840 adım, 57 sn (946 görüntü/sn), tepe GPU belleği 2.41 GB, son kayıp: kimlik 1.073, üçlü 0.120
```

Adım 1 haritayı 8×4'ten 16×8'e çıkarır. Eğitim hızı 1081'den 977 görüntü/sn'ye (yaklaşık %10) düşer ve tepe bellek 2,18'den 2,41 GB'a çıkar. Bu, `layer4` yaklaşık 4 kat pahalanmasına göre küçük görünür: gövdenin çoğu `layer1-3`'te ve her adım CPU'daki artırma ve silme döngüsünü de içeriyor; yani ölçüm "yalnız `layer4`" maliyeti değildir. Son kayıplar: standart koşuda kimlik kaybı 0,021 (sıfıra yakın: sert hedef ve aşırı öğrenme), güçlü koşularda 1,08 ve 1,07. Yumuşatmanın tabanı bu veride *N* = 293 için *H*(*q*) = 0,8901 ve logit farkı 7,8778 (kod çıktısı); yani 1,07 "kötü" kayıp değil, tabana yakın.

#### 4. Sonuçlar

Her model doğrulama (aynı sahne, yeni kimlik) ve test (yeni sahne, yeni kimlik) kümelerinde değerlendirilir. "Sıfır atış" ince ayarsız ImageNet gövdesidir.

```
model           öznitelik / uzaklık     doğr. R1  doğr. mAP  test R1  test mAP
sıfır atış      ft / kosinüs               73.65      57.10    41.46     30.94
standart        ft / Öklid                 85.03      76.11    67.80     59.57
güçlü -BNNeck   ft / Öklid                 88.02      80.61    70.24     59.94
güçlü           fi / kosinüs               86.83      76.87    66.83     56.39
sayılan sorgu: doğrulama 167, test 205
```

![Tablo](gorsel/k4-tab-03.png)

**Okuma.** (1) İnce ayar mAP'i testte 30,94'ten 59,57'ye çıkarır: ImageNet sınıflandırma öznitelikleri kimlik ayrımı için eğitilmemiştir; üçlü ve kimlik kaybı bunu kapatır. (2) Hile reçetesi (ısınma, silme, yumuşatma, adım 1) doğrulamada mAP'i +4,5 artırır (makalede bu dört hilenin toplamı +7,7 mAP: Tablo 1'den 81,7 − 74,0); testte +0,4, yani yok. (3) BNNeck bu veride bu kurulumda *yardım etmedi*: iki kümede de ∼ 3,6 mAP puan düşürdü. Makalede +4,0 mAP'ti. Nedenini bilmiyorum; elimdeki üç aday hipotez: (a) üçlü kayıp burada normalleştirilmiş *f*ₜ üzerinde, oysa BNNeck'in gerekçesi norm ve açı çatışmasıdır (Matematik adım 4) ve normalleştirme çatışmayı zaten gideriyor olabilir; (b) 293 sınıf, 840 adım: kimlik kaybı henüz tabana yakınsamadan çizelge bitmiş olabilir; (c) tek tohum ve 205 sorgu, birkaç puanlık farkı gürültü yapar. Üçünü ayıran sınama koşulmadı (örneğin ham *f*ₜ ile üçlü kayıp, daha uzun eğitim, 3 tohum); bu yüzden "BNNeck işe yaramaz" denmez, "bu kurulumda yaramadı" denir. (4) Rastgele silmenin eklendiği koşul testte (yeni sahne) doğrulamadaki kazancı koruyamadı; makale de silmenin alanlar arası başarıyı düşürdüğünü bildirir (Tablo 3). Bu bir tutarlılıktır, kanıt değildir: koşular arasında yalnız silme farkı yok.

**BNNeck öznitelik ve uzaklık ablasyonu** (güçlü model, test; makalenin Tablo 2'sinin karşılığı):

```
öznitelik   uzaklık         R1     mAP
ft          Öklid        66.34   56.02
ft          kosinüs      67.32   58.50
fi          Öklid        66.34   56.17
fi          kosinüs      66.83   56.39
fi'nin test kümesinde ortalama kare normu 2125.9 (D = 2048; eğitim kipi BN ile 2048 olurdu, çıkarımda kayan istatistik kullanılır)
```

Her iki özniteliğte kosinüs Öklid'den iyi ya da eşittir (mAP farkı +2,48 ve +0,22); makalede de *f*ᵢ için kosinüs yüksektir (85,7 ve 83,7). *f*ₜ ham ve normsuz olduğundan Öklid normdan etkilenir; kosinüs bunu siler. Çıkarımda *f*ᵢ'nin ortalama kare normu 2125,9: eğitim kipinde 2048 olurdu; çıkarımda BN kayan ortalama ve varyansı kullanır, test kümesinin istatistiği bunlardan biraz farklıdır (yaklaşık %3,8).

#### 5. k-karşılıklı yeniden sıralama

Matematik adım 6'nın uygulaması. Satır en büyüğüne bölünmüş karesel Öklid, *k*₁ = 20, *k*₂ = 6, *λ* = 0,3 (değerleri ayarlamadık; bilinen varsayılanlar). Jaccard terimi GPU'da hesaplanır:

```
def yeniden_sirala(qf, gf, k1=20, k2=6, lam=0.3):
    """qf, gf: L2 normalli öznitelikler. d = karesel Öklid, satır en büyüğüne bölünmüş. Dönüş: (nq, ng) son uzaklık."""
    nq = len(qf)
    f = np.concatenate([qf, gf]).astype(np.float64)
    n = len(f)
    d = np.maximum(2.0 - 2.0 * f @ f.T, 0.0)
    d = d / d.max(1, keepdims=True)
    sira = np.argsort(d, axis=1, kind="stable")
    V = np.zeros((n, n))
    for i in range(n):
        ileri = sira[i, :k1 + 1]
        geri = sira[ileri, :k1 + 1]
        kr = ileri[np.where(geri == i)[0]]                                  # k-karşılıklı komşular R(i, k1)
        kre = kr
        for c in kr:
            c_ileri = sira[c, :int(round(k1 / 2)) + 1]
            c_geri = sira[c_ileri, :int(round(k1 / 2)) + 1]
            c_kr = c_ileri[np.where(c_geri == c)[0]]                        # R(c, k1/2)
            if len(np.intersect1d(c_kr, kr)) > 2.0 / 3.0 * len(c_kr):        # genişletme kuralı
                kre = np.append(kre, c_kr)
        kre = np.unique(kre)
        w = np.exp(-d[i, kre])
        V[i, kre] = w / w.sum()
    if k2 != 1:                                                              # yerel sorgu genişletme
        V = np.stack([V[sira[i, :k2]].mean(0) for i in range(n)])
    Vt = torch.from_numpy(V).to(cihaz)
    jac = torch.empty(nq, n - nq, dtype=torch.float64, device=cihaz)
    for i in range(nq):
        mn = torch.minimum(Vt[i][None, :], Vt[nq:]).sum(1)
        mx = torch.maximum(Vt[i][None, :], Vt[nq:]).sum(1)
        jac[i] = 1 - mn / mx
    return (jac.cpu().numpy() * (1 - lam) + d[:nq, nq:] * lam)
```

```
doğrulama: öncesi R1 86.83, mAP 76.87  ->  sonrası R1 87.43, mAP 83.67
test: öncesi R1 66.83, mAP 56.39  ->  sonrası R1 67.32, mAP 66.10
yeniden sıralama süresi: 1.0 sn
```

mAP doğrulamada 76,87 → 83,67 (+6,80), testte 56,39 → 66,10 (+9,71). Rank-1 neredeyse değişmez (+0,60 ve +0,49). Şekil 4'te yeniden sıralamalı CMC eğrisi *k* büyüyünce standart eğrilerin *altında* kalır: yeniden sıralama aynı kimliğin görüntülerini birbirine yaklaştırır (mAP artar), ama komşuluğu zayıf bir sorgunun ilk doğru eşleşmesini daha aşağı da itebilir. Hipotez: bu iyileştirme test galerisinde kimlik başına çok sayıda doğru eşleşme (kimlik başına birkaç kamera ve her kamerada 16'ya kadar kırpıntı) bulunmasından gelir; her kimlikte 1-2 eşleşme olan bir galeride kazanç küçülür. Sınanmadı. Süre 1,0 sn: *n* = 947 + 205'e yakın küçük bir matris; büyük galeride *O*(*n*²) bellek ve süre sorun olur.

![Sol: test kümesinde dört model ve yeniden sıralama için CMC eğrileri; sağ: standart ve güçlü koşunun üçlü ve kimlik kayıpları](gorsel/k4-sek-04.png)

*Şekil 4. Sol: test kümesinde CMC eğrisi (sıra 1-20). Sıfır atış en altta; ince ayarlı üç model birbirine yakın; yeniden sıralama *k* büyüdükçe diğerlerinin altına iner. Sağ: eğitim kayıpları. Standart koşuda kimlik kaybı sıfıra gider; güçlü koşuda yumuşatma nedeniyle 1,07 civarında durur (taban 0,89).*

![Test kümesinden beş sorgu ve her biri için en yakın altı galeri görüntüsü; doğrular yeşil, yanlışlar kırmızı çerçeveli](gorsel/k4-sek-05.png)

*Şekil 5. Güçlü modelin beş rastgele test sorgusu ve ilk 6 sonucu (aynı kimlik ve aynı kamera olanlar çıkarıldı). Üçüncü satır: karanlık, düşük çözünürlüklü sorgu; ilk üç sonuç yanlış. Dördüncü satır: mavi ve mor tonlu benzer giysiler yanlış eşleşmeye yol açıyor.*

#### 6. Alan kayması

Aynı model iki kümede değerlendirilir; kimlikler her ikisinde de yenidir, fark sahnededir (doğrulama: eğitim sahneleri; test: hiç görülmeyen 02 ve 09).

```
sıfır atış     mAP doğrulama  57.10  test  30.94  fark +26.16;  R1 doğrulama  73.65  test  41.46
standart       mAP doğrulama  76.11  test  59.57  fark +16.53;  R1 doğrulama  85.03  test  67.80
güçlü          mAP doğrulama  76.87  test  56.39  fark +20.49;  R1 doğrulama  86.83  test  66.83

şekiller kaydedildi; toplam süre 192 sn
```

**Okuma.** İnce ayarlı modeller doğrulamada testten 16,5 (standart) ve 20,5 (güçlü) mAP puan daha iyidir. Ama *ince ayarsız* ImageNet gövdesi de aralarında 26,2 puan fark gösterir; bu modelin hiçbir kümeyle ilişkisi yoktur. Yani test kümesi hem alan olarak hem zorluk olarak farklıdır (kalabalık, ışık ve çözünürlük gibi ayrıntıları sınamadık) ve bu veriyle alan kaymasını zorluktan ayıramayız. İnce ayarlı modellerin farkının sıfır atıştan küçük olması, eğitimin test sahnesine de aktarılabilir kimlik bilgisi öğrendiğini düşündürür; kanıt değildir. Alan kaymasını temiz ölçmek için aynı kimlik sayısı ve aynı zorlukta bir "yeni sahne" ve "aynı sahne" çifti ya da makaledeki gibi iki gerçek veri seti arasında eğitim-test çaprazı gerekir (M→D, D→M).

### Sık yapılan hatalar

**Hata 1: Aynı kamera dışlamasını uygulamamak.** Belirti: rank-1 = %100, mAP anormal yüksek. Neden: sorgu galeride kendi görüntüsüyle (ve aynı kameradan aynı kimliğin komşu karelerle) bulunur ve en yakın komşu kendisidir. Bu derste doğrulama kümesinde ImageNet öznitelikleriyle dışlama açıkken rank-1 73,65, mAP 57,10; kapalıyken rank-1 100,00 ve mAP 69,54. Düzeltme: `G_q`'yu kimlik *ve* kamera çiftine göre kur; kimlik ya da kamera tek başına yetmez (aynı kameradan farklı kimlik galeride kalmalıdır). Dışlamayı kodda bir testle sınama: "sorgu kendini bulmuyor" ve "aynı kameradan farklı kimlik hâlâ aday".

**Hata 2: Kimlik ve sahne sızıntısı.** Belirti: doğrulama başarısı gerçek kullanımda kayboluyor. Neden: aynı kimliğin ardışık kareleri birbirinin neredeyse kopyasıdır; kareleri rastgele bölerseniz eğitimde görülen kimlik testte de çıkar. Bu derste kimlikler bölünür (`assert`, "kimlik kesişimi: 0"), test ayrıca hiç görülmeyen sahneden alınır, zaman blokları arasında 40 karelik boşluk bırakılır. Kalan sızıntı: doğrulama kimlikleri eğitimle *aynı sahnede* (aynı arka plan, ışık) ve aynı kamera türünde; doğrulama +16,5 ile +20,5 puan fazla çıkmasının bir kısmı bu olabilir. Düzeltme: son rapor yalnız eğitimde hiç görülmeyen kamera ya da sahne üzerinden verilir.

**Hata 3: Küçük test kümesinde tek koşuyla hile sıralaması çıkarmak.** Belirti: "BNNeck zarar verdi" ya da "ısınma yardım etti" gibi kesin cümleler. Neden: 205 sorgu, 69 kimlik, tek tohum. Bu derste hile reçetesi testte +0,37 mAP verdi, BNNeck −3,55; makalenin Tablo 1'inde +7,7 ve +4,0 (Market-1501, binlerce sorgu). Sorgu sayısı küçükken bir puanlık fark gürültüdür. Düzeltme: en az 3 tohum, mAP için sorgu (ya da kimlik) üzerinden önyükleme güven aralığı, aynı tohumla eşleştirilmiş fark. Bu derste hiçbiri yapılmadı; sonuçlar yön işareti olarak okunmalı.

**Hata 4: Hileyi tek dağılımda ölçüp her dağılıma taşımak.** Belirti: aynı-alan ablasyonunda kazandıran hile yeni kamerada kaybettiriyor. Neden: rastgele silme modelin eğitim alanına daha çok uyarlanmasına yol açabilir (makalenin yorumu); makale M→D'de rank-1'in silme eklenince 26,3'ten 21,5'e düştüğünü bildirir (Tablo 3). Bu derste de reçete doğrulamada +4,5 mAP, testte +0,4 verdi. Düzeltme: ablasyonu hedef dağılıma en çok benzeyen, eğitimde hiç görülmemiş bir kümede yap; birkaç hilenin etkisi aynı yönde olmayabilir.

**Hata 5: Çıkarımda BN'yi eğitim kipinde bırakmak (model.eval() unutmak).** Belirti: aynı görüntünün özniteliği hangi görüntülerle birlikte batch'e girdiğine göre değişiyor; galeri sırası değişince sonuç değişiyor. Neden: BN eğitim kipinde batch istatistiğini kullanır; *f*ᵢ batch'teki öteki örneklere bağlanır (Matematik adım 4: BN örnekleri birbirine bağlar). Çıkarımda kayan istatistik kullanılır; bizde *f*ᵢ'nin ortalama kare normu 2125,9 (eğitim kipinde 2048). Düzeltme: `model.eval()` ve `torch.no_grad()`; BN'li bir ağın özniteliklerini batch boyutundan bağımsız olarak iki farklı batch'le karşılaştırıp sınama.

**Hata 6: Yumuşatmalı kaybı sıfırla kıyaslamak.** Belirti: "güçlü koşunun kimlik kaybı 1,07, standartınki 0,02: kötü eğitilmiş". Neden: yumuşatmanın tabanı sıfır değildir: *N* = 293, *ε* = 0,1 için *H*(*q*) = 0,8901. Düzeltme: yumuşatmalı koşuda kaybı kendi tabanıyla kıyasla; modeller arası karşılaştırmayı kayıpla değil, değerlendirme ölçütüyle (mAP, rank-1) yap.

**Hata 7: Yeniden sıralamayı her yerde kullanmak ve parametrelerini test kümesinde ayarlamak.** Belirti: mAP yükseliyor ama canlı sistemde işe yaramıyor, ya da k1 ve k2 testte aranmış. Neden: yeniden sıralama galerinin tamamını ve sorgu kümesini birlikte görür (*n*×*n*); sorgu tek tek gelen çevrimiçi sistemde (takip) bu mümkün değildir. Ayrıca bu derste mAP +9,71 iken rank-1 yalnız +0,49; CMC eğrisi büyük *k*'da altta kalır. Düzeltme: ihtiyaç duyulan ölçütü seç (ilk sonuç mu, bütün eşleşmeler mi); *k*₁, *k*₂, *λ* doğrulama kümesinde ayarlanır, test kümesinde yalnız bir kez ölçülür (burada hiç ayarlanmadı).

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Bir sorgunun geçerli galerisinde doğru eşleşmeler 2., 3. ve 7. sıradadır. AP kaçtır, rank-1 kaçtır?

a) AP = 0,3254; rank-1 = 0

b) AP = 0,5317; rank-1 = 0

c) AP = 0,4286; rank-1 = 1

d) AP = 0,5000; rank-1 = 0

**Soru 2.** Sorgu: kimlik 5, kamera 2 (sorgunun kendi görüntüsü galeride de var). Galeride 20 görüntü: kimlik 5 kamera 2 olan 3 (biri sorgunun kendisi), kimlik 5 kamera 4 olan 2, kimlik 8 kamera 2 olan 4, kalan 11 başka. Aynı kamera dışlaması uygulanınca `R_q` ve geçerli galeri boyutu nedir?

a) `R_q = 5`; geçerli galeri 20

b) `R_q = 2`; geçerli galeri 20

c) `R_q = 2`; geçerli galeri 17

d) `R_q = 5`; geçerli galeri 15

**Soru 3.** *N* = 10 sınıf, *ε* = 0,2 ile etiket yumuşatmalı çapraz entropide hedef dağılım nedir ve kaybın durağan noktasında doğru sınıf ile diğer bir sınıfın logit farkı kaçtır?

a) Doğru sınıf 1,0, diğerleri 0; fark sonsuz

b) Doğru sınıf 0,8, diğerleri 0,2/9; fark ln 36 = 3,584

c) Doğru sınıf 0,82, diğerleri 0,02; fark ln(0,82/0,2) = 1,411

d) Doğru sınıf 0,82, diğerleri 0,02; fark ln 41 = 3,714

**Soru 4.** BNNeck'te *f*ₜ ∈ ℝ⁵¹² bir batch'te BN'den (*γ* = 1, *β* = 0, *ε* ≈ 0) geçiyor. *f*ᵢ vektörlerinin batch ortalama kare normu kaçtır ve kimlik kaybının *f*ₜ'ye giden gradyanı için hangisi doğrudur?

a) 512; gradyanın batch toplamı sıfırdır, batch ortalamasını değiştiremez

b) 1; gradyan *f*ₜ'nin ölçeğini serbestçe değiştirir

c) √(512) ≈ 22,6; gradyanın batch toplamı sıfırdır

d) 512; gradyan yalnız *f*ₜ'nin ortalamasını değiştirir, ölçeği değiştirmez

**Soru 5.** Çizelge: *T* = 1200 adım, *η*₀ = 3,5×10⁻⁴, ısınma *T*/12 adım, 0,1*η*₀'dan *η*₀'a doğrusal. *t* = 50 adımında öğrenme oranı kaçtır?

a) 1,75×10⁻⁴

b) 3,5×10⁻⁵

c) 1,925×10⁻⁴

d) 3,5×10⁻⁴

### Kendin yap

1. **AP, mAP ve CMC elle.** Galeri 6 öğe: *g*₁ = (7, *k*1), *g*₂ = (7, *k*2), *g*₃ = (3, *k*2), *g*₄ = (7, *k*3), *g*₅ = (5, *k*1), *g*₆ = (3, *k*1) (kimlik, kamera). Sorgu A: kimlik 7, kamera 1; uzaklıklar *d*(*A*, *g*₁..*g*₆) = 0,1; 0,6; 0,2; 0,3; 0,4; 0,8. Sorgu B: kimlik 3, kamera 2; uzaklıklar 0,5; 0,4; 0,9; 0,2; 0,3; 0,1. Her sorgunun AP'sini, mAP'i ve rank-1'i bul. **Cevap:**  Sorgu A (7, k1): çöp *g*₁ (7, k1). Geçerli: *g*₂, *g*₃, *g*₄, *g*₅, *g*₆. Doğru eşleşmeler *g*₂ (7, k2) ve *g*₄ (7, k3): *R* = 2. Sıralama: *g*₃ (0,2, yanlış), *g*₄ (0,3, doğru), *g*₅ (0,4, yanlış), *g*₂ (0,6, doğru), *g*₆ (0,8, yanlış). Doğrular 2. ve 4. sırada: *P*(2) = 1/2, *P*(4) = 2/4. `AP_A = (0,5 + 0,5)/2 = 0,5`. Rank-1 = 0. Sorgu B (3, k2): çöp *g*₃ (3, k2). Geçerli: *g*₁, *g*₂, *g*₄, *g*₅, *g*₆. Doğru eşleşme yalnız *g*₆ (3, k1): *R* = 1. Sıralama: *g*₆ (0,1, doğru) en başta. `AP_B = 1`; rank-1 = 1. mAP = (0,5 + 1)/2 = 0,75; rank-1 = 1/2 = 0,5. Sorgu A'da çöpü çıkarmasaydın *g*₁ en başa girerdi.
2. **Etiket yumuşatma gradyanı.** *N* = 3, *ε* = 0,3, *y* = 1 (ilk sınıf), logit *z* = (1, 0, −1). Hedefi, *p*'yi, kaybı ve ∂*L*/∂*z*'yi bul. **Cevap:**  *q* = (1 − 2/3·0,3; 0,1; 0,1) = (0,8; 0,1; 0,1). *e*ᶻ = (2,7183; 1; 0,3679), toplam 4,0862; *p* = (0,6652; 0,2447; 0,0900). *L* = −(0,8 ln 0,6652 + 0,1 ln 0,2447 + 0,1 ln 0,0900) = 0,3260 + 0,1407 + 0,2407 = 0,7076. Gradyan *p* − *q* = (−0,1348; 0,1447; −0,0100); toplamı 0'dır (Σ *p* = Σ *q* = 1). En iyi kayıp *H*(*q*) = 0,8 ln(1/0,8) + 0,2 ln 10 = 0,1785 + 0,4605 = 0,6390: bu *z*'de kayıp tabanın üstündedir.
3. **BN gradyanı.** Tek boyutta *B* = 3, *f*ₜ = (0, 3, 9), *ε* ≈ 0. BN'den sonra *f̂*'yi bul. Kayıp *L* = *f̂*₁ (yalnız ilk örnek) ise *g* = (1, 0, 0); ∂*L*/∂*f*ₜ'yi formülle hesapla ve toplamının sıfır olduğunu göster. **Cevap:**  *μ* = 4, *σ*² = (16 + 1 + 25)/3 = 14, *σ* = 3,7417. *f̂* = (−1,0690; −0,2673; 1,3363). *ḡ* = 1/3, `overline(gf̂) = −1,0690/3 = −0,3563`. `∂L/∂f_b = 1/σ(g_b − ḡ − f̂_b overline(gf̂))`: *b* = 1: (1 − 0,3333 − 0,3810)/3,7417 = 0,0764; *b* = 2: (0 − 0,3333 − 0,0952)/3,7417 = −0,1145; *b* = 3: (0 − 0,3333 + 0,4762)/3,7417 = 0,0382. Toplam 0,0764 − 0,1145 + 0,0382 ≈ 0. Kayıp yalnız birinci örneğe bağlı olsa da gradyan öteki iki örneğe de ulaşır ve toplamı sıfırdır: BN örnekleri birbirine bağlar.

## Konu 5: DeepSORT ve ByteTrack

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 0028).** Mahalanobis kapısı için eşik neden 9,4877'dir? Ölçüm 4 boyutluyken *d*² hangi dağılıma uyar?

**Soru 2 (Ders 0029).** SORT'ta ilişkilendirme maliyeti nedir, hangi eşik eşleşmeyi reddeder ve `max_age` neyi belirler?

**Soru 3 (Ders 0031).** ReID özniteliği takipte nasıl kullanılır? Kosinüs uzaklığı için öznitelik neden L2 normalleştirilir?

### Neden gerekli

Ders 0029'daki SORT iki şey yapar: Kalman ile her izin yeni konumunu tahmin eder, tahmin kutuları ile tespit kutularını IoU üzerinden Macar algoritmasıyla eşler. İki zayıflığı vardır ve her biri bir yöntemin doğum nedenidir.

- **Örtülme sonrası kimlik.** İki kişi kesişince ya da biri direğin arkasından geçince tahmin kutusu yanlış kişiyle örtüşür; IoU kimliği taşıyamaz. DeepSORT (Wojke ve ark., 1703.07402) buna görünüm ekler: her ize son 100 görünüm özniteliğini bağlar, tespitle kosinüs uzaklığını ölçer ve uzun süredir görülmeyen izleri eşlemede arkaya atan bir *kademe* kurar.
- **Atılan tespitler.** SORT ve onun kuşağı yalnız skoru bir eşiğin (örneğin 0,5) üstündeki kutuları kullanır. Kısmen örtülmüş bir kişinin kutusu düşük skor alır ve atılır; iz o karede güncellenmez, bir süre sonra silinir. ByteTrack (Zhang ve ark., 2110.06864) her tespit kutusunu kullanır: önce yüksek skorlu kutuları, sonra kalan izleri düşük skorlu kutularla eşler. Düşük skorlu kutu, bir izin tahmin kutusuyla büyük IoU yapıyorsa nesne sayılır; yapmıyorsa arka plan sayılıp atılır.

Birincisi hesap pahalı bir sinir ağına dayanır, ikincisi hiçbir ağa dayanmaz; ikisi aynı sorunun iki ayrı yanıtıdır. Bu derste ikisini aynı tespitler ve aynı değerlendirme kodu üzerinde kurup karşılaştıracağız. Ders 0033 görünümü ve hareket modelini birleştiren BoT-SORT ve OC-SORT ile devam eder; Ders 0034 projedir.

**Veri ve yöntem üzerine açık notlar.**

- **Tespitler bu derste YOLO11n'den alınır.** MOT17'nin hazır `det.txt` dosyalarında FRCNN skorlarının büyük çoğunluğu 1,0'dır (04 dizisinde 28406 kutunun 27824'ü ≥ 0,5; 10. yüzdelik bile 1,0); düşük skorlu kutu neredeyse yok ve ByteTrack'in ne yaptığı görünmez. Bu yüzden önceden eğitilmiş YOLO11n (yalnız yaya sınıfı, conf ≥ 0,1, `imgsz = 1280`) tespitleri üretir. Bu küçük bir model; sayılar MOT17 liderlik tablosuyla karşılaştırılamaz.
- **Görünüm ağı Ders 0031'in ReID modelidir** (ResNet-50, üçlü kayıp + kimlik kaybı, BNNeck'siz). DeepSORT'un kendi 128 boyutlu küçük ağı yerine kullanılır. Eğitim dizileri 05, 10, 11, 13'tür; takip dizileri 02, 04, 09 ağın hiç görmediği sahnelerdir.
- **Kalman gürültü sabitleri makalede yoktur.** Makale yalnız durum uzayını verir; biz gürültüyü kutu yüksekliğiyle ölçeklenen bir seçimle kurduk (kodda 1/20 ve 1/160).
- **ByteTrack'in yeni iz eşiği** Algoritma 1'de yoktur; makale kalan bütün yüksek skorlu kutulardan iz açar. Kodda ayrı bir parametre olarak tutuldu, varsayılan değeri yüksek eşikle aynıdır; ablasyonda taranır.
- **Ablasyonlar test dizilerinde koşulur ve ayar değildir.** Ayrı bir doğrulama dizisi yoktur; varsayılan değerler makaledendir, taramalar duyarlılığı gösterir.

### Sezgi

DeepSORT'un fikri bir izin iki farklı kanıtla savunulmasıdır. Hareket kanıtı kısa vadede güçlüdür: nesne bir önceki karede neredeyse aynı yerdeydi. Görünüm kanıtı uzun vadede güçlüdür: üç saniye örtülmüş bir kişi nerede olursa olsun yine aynı kıyafeti giyer. Hareket "mümkün mü?" sorusunu (kapı), görünüm "aynı kişi mi?" sorusunu (maliyet) yanıtlar. Kademe ise şunu söyler: *önce yakın zamanda görülen izlere sor.*

ByteTrack'in fikri daha da yalındır. Tespit skoru "burada bir nesne var mı?" sorusunun yalnız dedektörün kendi inancıdır. İz, bu soruya ikinci bir kanıt getirir: önceki karelerde orada bir nesne vardı ve hareket modeli onu şuraya koydu. Skoru düşük bir kutu tam o noktadaysa, iki zayıf kanıt birleşip güçlü bir kanıt olur.

![ByteTrack akışı: tespitler skora göre yüksek, düşük ve atılan olarak üçe ayrılır; birinci aşamada izler yüksek skorlu kutularla IoU ile eşlenir; kalan izler ikinci aşamada düşük skorlu kutularla yalnız IoU ile eşlenir; kalan yüksek skorlu kutular yeni iz olur; ikinci aşamadan sonra eşleşmeyen izler en çok 30 kare tutulur](gorsel/k5-sek-01.png)

*Şekil 1. ByteTrack (2110.06864, Algoritma 1). Her tespit kutusu bir aşamada kullanılır: yüksek skorlular izlerle ve yeni iz açmak için, düşük skorlular yalnız kalan izleri kurtarmak için. Düşük skorlu bir kutu tek başına iz açamaz; bu, yanlış pozitifleri sınırlar.*

![Eşleme kademesi: onaylı izler a_k yaşına göre gruplanır; n eşit 1 olan izler önce kalan tespitlerle eşlenir, sonra n eşit 2, ve böyle A_max'a kadar; her adımda eşleşen tespitler kümeden çıkar; sonda onaysız izler ve yaşı 1 olan eşleşmeyen izler için IoU aşaması çalışır](gorsel/k5-sek-02.png)

*Şekil 2. DeepSORT eşleme kademesi (1703.07402, Liste 1 ve §2.3). Yakın zamanda görülen izler tespitlere önce hak talep eder. Böylece belirsizliği büyümüş eski bir iz, hareket kapısı geniş olduğu için bir tespiti taze bir izin elinden almaz.*

### Matematik: adım adım

**Gösterim.** İz *i*, tespit *j*. Tespit kutusu *d*ⱼ; ölçüm *z* = (*u*, *v*, *γ*, *h*): kutu merkezi (*u*, *v*), en-boy oranı *γ* = *w*/*h*, yükseklik *h*. İz durumu *x* = (*u*, *v*, *γ*, *h*, *u̇*, *v̇*, *γ̇*, *ḣ*) (DeepSORT §2.1). *F* geçiş, *H* gözlem matrisi, *P* durum kovaryansı, *Q* süreç, *R* ölçüm gürültüsü kovaryansı (Ders 0028). *a*ₖ: iz *k*'nın son başarılı ilişkilendirmeden beri kare sayısı. *A*ₘₐₓ: en büyük yaş. *τ*, *λ* bu derste makalelerin simgeleridir: ByteTrack'te *τ* tespit skoru eşiği, DeepSORT'ta *λ* maliyet ağırlığı (ağırlık sönümü ya da norm kırpma değil). Ondalıklar virgülle yazılır. Makale numaraları 1703.07402 (DeepSORT) ve 2110.06864 (ByteTrack) içindir.

#### 1. DeepSORT izinin yaşam döngüsü (§2.1)

Durum sabit hızlı Kalman filtresiyle yürür: *x*ₜ₊₁ = *Fx*ₜ + *w*, *z*ₜ = *Hx*ₜ + *v*; *F* konum ve hız bloklarını birleştirir, *H* yalnız ilk dört bileşeni gözler (Ders 0028'in 7 boyutlu SORT durumundan farkı: oran *γ* ve yükseklik *h* doğrudan izlenir, alan yerine). Her ize bir sayaç *a*ₖ bağlanır: Kalman tahmininde 1 artar, ilişkilendirmede sıfırlanır. *a*ₖ > *A*ₘₐₓ = 30 olan iz silinir. Eşleşmeyen her tespit yeni bir *onaysız* (tentative) iz doğurur; ilk üç karede her karede eşleşme beklenir, eşleşmeyen onaysız iz silinir; üç eşleşmeden sonra iz *onaylı* (confirmed) olur. Bu derste çıktıya yalnız onaylı ve bu karede güncellenmiş izler yazılır.

#### 2. Hareket uzaklığı ve kapı (denklem 1-2)

Kalman tahmininden sonra iz *i* bir Gauss'tur. Ölçüm uzayına izdüşümü (*y*ᵢ, *S*ᵢ): *y*ᵢ = *Hx̂*ᵢ, *S*ᵢ = *HP*ᵢ*H*ᵀ + *R* (Ders 0028'in yenilik kovaryansı). Tespit *j* aynı nesneyse `z_j ∼ N(y_i, S_i)`. Makalenin hareket uzaklığı Mahalanobis'in karesidir:

![Formül: d^{(1)}(i,j) = (z_j - y_i)^\top S_i^{-1} (z_j - y_i).](gorsel/k5-form-01.png)

**Kapı eşiği.** *S*ᵢ = *LL*ᵀ (Cholesky) olsun ve *w* = *L*⁻¹(*z*ⱼ − *y*ᵢ) alalım. Aynı nesne hipotezinde `w ∼ N(0, I_4)` (doğrusal dönüşüm, kovaryans *L*⁻¹*SL*⁻ᵀ = *I*). O zaman

![Formül: d^{(1)} = w^\top w = \sum_{m=1}^{4} w_m^2 \sim \chi^2_4 .](gorsel/k5-form-02.png)

*χ*₄²'ün %95 kuantili *t*⁽¹⁾ = 9,4877'dir (makale, §2.2). Kapı *b*ᵢⱼ⁽¹⁾ = **1**[*d*⁽¹⁾ ≤ *t*⁽¹⁾]: gerçek eşleşmelerin %95'i geçer. Kod çıktısı bunu sınar: *N*(*y*, *S*)'den 200 000 örnekte kapı içi oranı 0,9497, *d*² ortalaması 4,0036 (beklenen 4). Cholesky ile hesap, *S*⁻¹ ile hesaptan 2,5×10⁻¹⁴ farklıdır.

**Boyut uyarısı.** Serbestlik derecesi *ölçüm* boyutudur (4), durum boyutu (8) değil. *w* ölçüm uzayında tanımlıdır.

#### 3. Görünüm uzaklığı (denklem 3-4)

Her tespit için birim normlu bir tanımlayıcı *r*ⱼ (‖*r*ⱼ‖ = 1); her iz için son *L*ₖ = 100 tanımlayıcının galerisi `R_i = {r^((i))_k}`. Görünüm uzaklığı galerideki en küçük kosinüs uzaklığıdır:

![Formül: d^{(2)}(i,j) = \min_k \big( 1 - r_j^\top r^{(i)}_k \big) = 1 - \max_k \cos\theta_{jk}.](gorsel/k5-form-03.png)

Birim norm için ‖*r*ⱼ − *r*ₖ‖² = 2 − 2 cos *θ* (Ders 0030), yani bu en yakın komşu araması, Öklid küresinde de aynı sırayı verir. Galeri neden tek bir son öznitelik ya da ortalama değil? Bir kişinin görünümü poz, ışık ve kısmi örtülmeyle çok kipli değişir; ortalama hiçbir gerçek görünüme benzemeyen bir noktaya gider. En küçük uzaklık galerideki en iyi uyan kipi seçer. Bedeli: her çift için *L*×*D* iç çarpım.

Kapı *b*ᵢⱼ⁽²⁾ = **1**[*d*⁽²⁾ ≤ *t*⁽²⁾]; makale *t*⁽²⁾'yi "ayrı bir eğitim kümesinde" bulur. Bu derste: ReID doğrulama kimliklerinde (eğitimde görülmeyen) aynı kimlikli çiftlerin kosinüs uzaklığının %95 yüzdeliği (çıktının 6. bölümü).

#### 4. İkisini birleştirmek (denklem 5-6)

![Formül: c_{ij} = \lambda\, d^{(1)}(i,j) + (1 - \lambda)\, d^{(2)}(i,j), \qquad b_{ij} = b^{(1)}_{ij}\, b^{(2)}_{ij}.](gorsel/k5-form-04.png)

Bir eşleşme ancak iki kapıdan da geçerse geçerlidir; maliyet Macar algoritmasına gider. Makale kamera hareketi büyük sahnelerde *λ* = 0 kullanır: maliyet yalnız görünümdür, hareket kapı olarak kalır. **Ölçek uyarısı:** *d*⁽¹⁾ ∈ [0; 9,49] kapı içinde, *d*⁽²⁾ ∈ [0; ∼ 0,3]. *λ* = 0,5 hareketi yaklaşık otuz kat ağırlıklar; küçük *λ* bile hareketi öne çıkarır (Elle örnek A; Kod bölümündeki DeepSORT ablasyonu).

#### 5. Eşleme kademesi (§2.3, Liste 1) ve gerekçesi

**Sorun.** Nesne örtülürken Kalman tahminleri *P*'yi büyütür. Sabit hızlı tek boyutlu konum için (durum (*p*, *ṗ*), `F = ([1 1; 0 1])`, *P*₀ = diag(*p*, *v*), *Q* = diag(*q*, *w*)) *n* tahmin adımı sonunda konum varyansı:

![Formül: P^{\text{konum}}_n = p + n^2 v + n\,q + w\,\frac{(n-1)\,n\,(2n-1)}{6}.](gorsel/k5-form-05.png)

*Türetme.* `F^n = ([1 n; 0 1])`; *P*ₙ = *F*ⁿ*P*₀*F*ⁿᵀ + Σᵢ₌₀ⁿ⁻¹ *F*ⁱ*QF*ⁱᵀ. Birinci terimin konum girdisi *p* + *n*²*v*. *F*ⁱ*QF*ⁱᵀ'nin konum girdisi *q* + *i*²*w*; *i* = 0, …, *n* − 1 için toplam *nq* + *w* Σ *i*² = *nq* + *w* (*n* − 1)*n*(2*n* − 1)/6. Kod çıktısı kapalı biçimi özyinelemeyle *n* = 1, …, 6 için karşılaştırır (en büyük fark 3,6×10⁻¹⁵). Ölçüm gürültüsü *R* *S*'ye eklenir: *S*ₙ = *P*ₙ + *r*.

**Sonuç.** *S*ₙ, *n*'in en az ikinci dereceden artan bir işlevidir (*w* terimi üçüncü dereceden). Sabit bir piksel farkı Δ için *d*⁽¹⁾ = Δ²/*S*ₙ *n* arttıkça düşer: tespit, iz uzun süre örtülmüşse *daha yakın* sayılır. İki iz aynı tespite rekabet ederse yaşlı iz kazanır, çünkü kapısı geniştir (makalenin ifadesiyle Mahalanobis uzaklığı daha büyük belirsizliği tercih eder). Çıktının 3. bölümündeki gerçek Kalman sonucu: 20 piksel sağdaki tespit için *d*², *a* = 1'de 34,76 (kapı dışı), *a* = 5'te 7,18, *a* = 10'da 2,38.

**Kademe.** Liste 1: önce yaş *n* = 1 olan izlerle, sonra *n* = 2 olanlarla ... *n* = *A*ₘₐₓ'a kadar sırayla eşle; her adımda yalnız kalan tespitler katılır. Böylece yakın zamanda görülen izler öncelik alır ve belirsizliğin büyümesi rekabeti çarpıtamaz. Her adım ayrı bir küçük Macar problemidir; toplam maliyet küresel çözümden büyük olabilir, ama yanlış kimliği engelleyen bu önceliktir.

**Son aşama.** Kademeden sonra, onaysız izler ve *a*ₖ = 1 olup eşleşmeyen onaylı izler kalan tespitlerle IoU üzerinden eşlenir (SORT'taki gibi; kod IoU ≥ 0,3 kullanır). Makale gerekçesi: ani görünüm değişimleri ve hatalı başlatmalara karşı dayanıklılık.

#### 6. ByteTrack: Algoritma 1, adım adım

Her karede (*τ*: skor eşiği, makalede varsayılan 0,6; düşük sınır 0,1):

![Türetme kartı: 6. ByteTrack: Algoritma 1, adım adım](gorsel/k5-tur-01.png)

*Türetme kartı: ByteTrack: Algoritma 1, adım adım (adımlar numaralı).*

**Neden işe yarar?** Düşük skorlu bir kutu tek başına belirsizdir: gerçek nesne ya da arka plan. Bir izin tahmin kutusuyla IoU ≥ 0,2 yapıyorsa, "orada bir nesne vardı ve hareket modeli onu buraya koydu" kanıtı eklenir. Rastgele bir arka plan kutusunun bir iz kutusuyla örtüşme ihtimali küçüktür; bu ikinci aşamayı süzgeç yapar. Kod bölümündeki "Düşük skorlu kutular" ölçümü bunu sınar: düşük skorlu kutuların kesinliği ile ikinci aşamada eşleşenlerin kesinliğini karşılaştırır.

**Üç eşik.** *τ* (yüksek: 0,6), düşük sınır (0,1), yeni iz eşiği (varsayılan *τ*). Tespit eşiği takipçinin adil karşılaştırmasında kritiktir (Şekil 4): SORT yüksek eşikte kötüleşir, düşük eşikte yanlış pozitif yağar; BYTE eşiğe çok daha az duyarlıdır, çünkü düşük kutular ikinci aşamada geri gelir.

**Görünüm yok, hız.** ByteTrack hiçbir sinir ağı çalıştırmaz: yalnız Kalman, IoU ve Macar. DeepSORT tarzı bir takipçi her karede her kutu için bir ağ çalıştırır (bu derste: kırpıntı çıkarma + ResNet-50). Kod bölümündeki ana karşılaştırma iki maliyeti ayrı ölçer: izci süresi ve öznitelik süresi. Kabaca: izci ms mertebesinde, öznitelik çıkarma kare başına onlarca kutuda onlarca ms.

#### 7. Ölçütler

Ders 0029'daki ölçütler aynen kullanılır: MOTA = 1 − (*FN* + *FP* + *IDSW*)/*GT* (tespit hatalarının ağır bastığı), IDF1 = 2 *IDTP*/(2 *IDTP* + *IDFP* + *IDFN*) (kimlik tutarlılığı), HOTA (√(DetA·AssA); *α* ortalaması). İki yöntemin farkı iki yerde görünür: ByteTrack FN'i düşürür (MOTA, DetA), DeepSORT kimlik değişimini düşürmeye çalışır (IDF1, AssA).

### Elle örnek

Üç örnek. Her ara sayıyı kâğıtta bul, sonra kodun çıktısıyla karşılaştır. Bölüm "Kod"da aynı hesaplar çalışır.

#### A. DeepSORT maliyeti: iki iz, bir tespit

Ölçüm uzayı (*u*, *v*, *γ*, *h*). Tespit: *z* = (110; 203; 0,4; 100). İz 1 (*a* = 1, dün görüldü): *y*₁ = (100; 200; 0,4; 100), *S*₁ = diag(16; 16; 10⁻⁴; 16). İz 2 (*a* = 5): *y*₂ = (125; 200; 0,4; 100), *S*₂ = diag(100; 100; 4×10⁻⁴; 100) (belirsizlik büyümüş). Tespitin görünümü *r* = (0,6; 0,8); iki boyutlu birim vektörler gerçek 2048 boyutlu özniteliğin yerini tutar. İz 1 galerisi {(0,8; 0,6), (0; 1)}, iz 2 galerisi {(1; 0), (0,8; −0,6)}; *t*⁽²⁾ = 0,2.

**Hareket.** Fark *z* − *y*₁ = (10; 3; 0; 0). Köşegen *S* için *d*⁽¹⁾ = Σₘ Δₘ²/*S*ₘₘ: *d*⁽¹⁾(1) = 10²/16 + 3²/16 = 6,25 + 0,5625 = 6,8125. İz 2: *z* − *y*₂ = (−15; 3; 0; 0), *d*⁽¹⁾(2) = 225/100 + 9/100 = 2,25 + 0,09 = 2,34. İkisi de kapı içinde (≤ 9,4877). İz 2'nin tahmini 15 piksel uzak olmasına rağmen *d*⁽¹⁾ daha küçüktür: belirsizlik büyüdü.

**Görünüm.** Kosinüsler: iz 1 galerisi 0,8·0,6 + 0,6·0,8 = 0,96 ve 0·0,6 + 1·0,8 = 0,8; en büyüğü 0,96, *d*⁽²⁾(1) = 0,04. İz 2: 1·0,6 + 0 = 0,6 ve 0,8·0,6 − 0,6·0,8 = 0; en büyüğü 0,6, *d*⁽²⁾(2) = 0,4. Görünüm kapısı *t*⁽²⁾ = 0,2: iz 1 geçer, iz 2 geçmez. *b* = (1, 0).

**Birleşim.** *c*ᵢ = *λd*ᵢ⁽¹⁾ + (1 − *λ*)*d*ᵢ⁽²⁾:

![Tablo](gorsel/k5-tab-01.png)

*λ* yalnız 0,1'e çıkınca yanlış iz kazanır: hareket terimi ölçek farkıyla baskın. Kademe bu durumu *λ*'dan bağımsız çözer: *n* = 1 adımında yalnız iz 1 vardır, tespiti alır; iz 2 yaşı 5 olduğundan o adıma bile girmez. Küresel Macar yalnız hareketle (*λ* = 1, görünüm kapısı yok) tespiti iz 2'ye verirdi.

```
İz 1 (a=1): y1 = [100.  200.    0.4 100. ]  S1 = diag [16.     16.      0.0001 16.    ] ; İz 2 (a=5): y2 = [125.  200.    0.4 100. ]  S2 = diag [100.     100.       0.0004 100.    ] ; tespit = [110.  203.    0.4 100. ]
d1(1) = 10^2/16 + 3^2/16 = 6.8125 ; d1(2) = 15^2/100 + 3^2/100 = 2.3400 ; kapı 9.4877
r = [0.6 0.8] ; İz 1 galerisi kosinüsleri = [0.96 0.8 ] ; İz 2 galerisi kosinüsleri = [0.6 0. ]
d2(1) = 1 - 0,96 = 0.0400 ; d2(2) = 1 - 0,6 = 0.4000 ; t2 = 0,2
lambda = 0.00: c1 = 0.04000 ; c2 = 0.40000 -> kazanan iz 1
lambda = 0.05: c1 = 0.37863 ; c2 = 0.49700 -> kazanan iz 1
lambda = 0.10: c1 = 0.71725 ; c2 = 0.59400 -> kazanan iz 2
lambda = 1.00: c1 = 6.81250 ; c2 = 2.34000 -> kazanan iz 2
kapılar: b(1) = [1, 1] (d1 <= 9,4877) ; b(2) = [1, 0] (d2 <= 0,2) ; b = [1, 0]
küresel eşleme, yalnız hareket (lambda = 1, görünüm kapısı yok): kazanan iz = 2
kademe (n = 1 önce): iz 1 tespiti alır -> [(0, 0)]  ; iz 2 için tespit kalmaz
```

#### B. ByteTrack: bir kare, iki aşama

Üç iz (Kalman tahmin kutuları, *x*₁, *y*₁, *x*₂, *y*₂): *T*₁ = (100, 100, 200, 300), *T*₂ = (300, 100, 400, 300), *T*₃ = (500, 100, 600, 300). Beş tespit (skor): *D*₁ = (105, 100, 205, 300) 0,9; *D*₂ = (310, 110, 410, 310) 0,4; *D*₃ = (700, 100, 800, 300) 0,8; *D*₄ = (520, 100, 620, 300) 0,15; *D*₅ = (900, 100, 1000, 300) 0,05. *τ* = 0,6, düşük sınır 0,1, IoU eşiği 0,2.

**Ayırma.** Yüksek: *D*₁, *D*₃. Düşük: *D*₂, *D*₄. Atılan: *D*₅ (skor `< 0,1`).

**IoU'lar.** *T*₁-*D*₁: kesişim 95×200 = 19 000; birleşim 20 000 + 20 000 − 19 000 = 21 000; IoU = 0,9048. *T*₂-*D*₂: kesişim 90×190 = 17 100; birleşim 40 000 − 17 100 = 22 900; 0,7467. *T*₃-*D*₄: kesişim 80×200 = 16 000; birleşim 24 000; 0,6667. Diğer çiftler kesişmez (0).

**1. aşama** (izler × {*D*₁, *D*₃}): maliyet 1 − IoU; en iyi atama *T*₁-*D*₁ (0,9048 ≥ 0,2). *D*₃ hiçbir izle örtüşmez, eşleşmez. Kalan: *T*₂, *T*₃; *D*₃.

**2. aşama** ({*T*₂, *T*₃} × {*D*₂, *D*₄}): *T*₂-*D*₂ 0,7467, *T*₃-*D*₄ 0,6667; ikisi de ≥ 0,2 ve çapraz çiftler 0: eşleşmeler *T*₂-*D*₂, *T*₃-*D*₄. Kayıp iz yok.

**Yeni iz.** *D*₃ (skor 0,8 ≥ 0,6). **Karşılaştırma:** yalnız skor ≥ 0,5 kutularla (SORT mantığı: *D*₁, *D*₃) *T*₂ ve *T*₃ o karede güncellenmez; ardışık düşük skorlu kareler sürerse bu izler silinir ve nesneler yeni kimlikle döner.

```
iz kutuları (Kalman tahmini): T1 = [100. 100. 200. 300.]  T2 = [300. 100. 400. 300.]  T3 = [500. 100. 600. 300.]
D1 skor 0.90 kutu [105. 100. 205. 300.]
D2 skor 0.40 kutu [310. 110. 410. 310.]
D3 skor 0.80 kutu [700. 100. 800. 300.]
D4 skor 0.15 kutu [520. 100. 620. 300.]
D5 skor 0.05 kutu [ 900.  100. 1000.  300.]
IoU matrisi (satır iz, sütun tespit):
[[0.9048 0.     0.     0.     0.    ]
 [0.     0.7467 0.     0.     0.    ]
 [0.     0.     0.     0.6667 0.    ]]
T1-D1: kesişim 95 x 200 = 19000 ; birleşim 20000 + 20000 - 19000 = 21000 ; IoU = 0.904762
T2-D2: kesişim 90 x 190 = 17100 ; birleşim 40000 - 17100 = 22900 ; IoU = 0.746725
T3-D4: kesişim 80 x 200 = 16000 ; birleşim 40000 - 16000 = 24000 ; IoU = 0.666667
yüksek (>= 0,6): D[1, 3] ; düşük [0,1; 0,6): D[2, 4] ; atılan (< 0,1): D[5]
1. aşama (IoU >= 0,2): eşleşen (iz, yüksek tespit) = [(1, 1)] ; eşleşmeyen iz = [2, 3] ; eşleşmeyen yüksek tespit = [3]
2. aşama (kalan izler x düşük): eşleşen = [(2, 2), (3, 4)] ; eşleşmeyen iz = []
D3 (skor 0,8, hiçbir izle örtüşmüyor, >= yeni iz eşiği 0,6) -> yeni iz ; D5 (0,05) atılır
karşılaştırma, tek aşama (yalnız skor >= 0,5: D1, D3): eşleşen = [(1, 1)] ; kaybedilen iz = [2, 3]
```

#### C. Örtülme oyuncağı: düşük skorlu kutular kimliği ve kareleri kurtarır

Tek nesne, 8 piksel/kare sağa gider; tespit gürültüsü 1 piksel; skor 0,9, ama 0 tabanlı 20-25. karelerde 0,35 (kısmi örtülme). 40 kare. "Yalnız yüksek" satırları ikinci aşamayı kapatır (SORT mantığı); BYTE ikinci aşamayı açar. *A*ₘₐₓ = 1 ve 30 iki durumu ayırır.

**Elle okuma.** Altı karede yüksek skorlu kutu yok. Her koşuda ilk kare de eksiktir: iz onaylanmak için iki eşleşme ister (*n*ᵢₙᵢₜ = 2), yani 1 FN taban değerdir. *Yalnız yüksek, *A*ₘₐₓ = 1:* iz altı kare güncellenmeden yaşayamaz, silinir; nesne yeni kimlikle döner (IDSW = 1) ve yeniden onaylanana kadar bir kare daha eksik kalır. *Yalnız yüksek, *A*ₘₐₓ = 30:* iz yaşar ve kimlik korunur, ama altı örtülü kare eksik kalır: FN = 6 + 1 = 7. *BYTE:* altı karede düşük skorlu kutu iz kutusuyla büyük IoU yapar, iz güncellenir: FN = 1 (yalnız ilk kare), *A*ₘₐₓ ne olursa olsun.

```
tek nesne 8 piksel/kare sağa; tespit gürültüsü 1 piksel; skor 0,9; 0 tabanlı kare 20-25 arasında 0,35 (kısmi örtülme)
yalnız yüksek (SORT tarzı), A_max = 1    TP 32 FN  8 FP 0 IDSW 1 | MOTA 0.7750 IDF1 0.5278 HOTA 0.5541 | kimlikler [1, 2]
yalnız yüksek, A_max = 30                TP 33 FN  7 FP 0 IDSW 0 | MOTA 0.8250 IDF1 0.9041 HOTA 0.8007 | kimlikler [1]
BYTE, A_max = 1                          TP 39 FN  1 FP 0 IDSW 0 | MOTA 0.9750 IDF1 0.9873 HOTA 0.9470 | kimlikler [1]
BYTE, A_max = 30                         TP 39 FN  1 FP 0 IDSW 0 | MOTA 0.9750 IDF1 0.9873 HOTA 0.9470 | kimlikler [1]
```

Okuma: BYTE'ın kazancı iki yerdedir: IDSW (*A*ₘₐₓ küçükken) ve FN (her durumda). Gerçek verideki karşılığı Kod bölümündedir.

### Kod: sıfırdan ve doğrulama

Dosya: `asama-5/kod/0032_deepsort_bytetrack.py`. Çalıştırma: `asama-5\.venv-gpu\Scripts\python.exe araclar\gpu_calistir.py asama-5\.venv-gpu\Scripts\python.exe -X utf8 asama-5\kod\0032_deepsort_bytetrack.py > asama-5\kod\cikti\0032_cikti.txt`. Betik Ders 0018 (Macar), 0028 (Kalman `tahmin`, `guncelle`), 0029 (`Sort`, IoU, `degerlendir`: MOTA, IDF1, HOTA), 0030 (`batch_hard`) ve 0031 (`ReIDAg`, `egit`, `veri_kur`) betiklerinden yalnız işlev, sınıf ve sabit tanımlarını AST ile çeker; o betikler içe aktarılınca kendi deneylerini koşturduğundan dosyalara dokunulmaz ve kod kopyalanmaz. Bu derste sıfırdan yazılanlar: Mahalanobis ve kosinüs uzaklığı, DeepSORT Kalman izi, DeepSORT eşleme kademesi, ByteTrack, ölçüm döngüleri. Tek çalıştırma 501 sn, tepe GPU belleği 2,40 GB, tohum sabit.

#### Veri ve kurulumun sınırları

- Takip dizileri MOT17-02, 04, 09 (FRCNN klasörleri, yalnız görüntü ve GT; `det.txt` kullanılmaz). 05, 10, 11, 13 ReID eğitimine ayrıldı. Kamera hareketi bu derste ayrı bir konu değildir; Ders 0033 ele alır.
- Tespit: önceden eğitilmiş YOLO11n, yalnız yaya sınıfı, conf ≥ 0,1, `imgsz = 1280`, 111 kare/sn. Toplam 68 294 kutu; 0,6 üstü 29 470, [0,1; 0,6) arası 38 824. Bu küçük bir dedektör; en iyi eşikte bile tek başına MODA 45,26 (conf ≥ 0,3).
- ReID: Ders 0031'in "güçlü −BNNeck" koşulu (ResNet-50, 840 adım), 05, 10, 11, 13 dizilerinden 2080 kırpıntı, 242 kimlik; 55 doğrulama kimliği eşik kalibrasyonu içindir. Öznitelik *f*ₜ, birim normlu, 2048 boyut.
- Metrikler Ders 0029'un kendi yazdığımız MOTA, IDF1 ve HOTA kodudur (TrackEval ile birebir eşleştiği orada gösterildi); GT yaya olmayan kutular TrackEval kuralıyla çıkarılır.
- Her koşu tek tohum ve tek dizilimdir. Dizi başına kimlik değişimi sayıları onlarla ölçülür; küçük farklar (birkaç IDSW, bir puandan az) okunmaz.

#### 1. Uzaklıklar ve atama

Mahalanobis (Cholesky ile; *S*⁻¹ hiç alınmaz), galeri kosinüsü ve gate edilmiş atama. `ata`, izinsiz çiftlere büyük bir maliyet yazar, Ders 0018'in `macar_n3` işleviyle çözer ve izinsiz atamaları atar.

```
def mahalanobis_kare(y, S, Z):
    """Z (n,4) ölçümler; y (4,), S (4,4): d^2 = (z-y)^T S^-1 (z-y) (DeepSORT denklem 1). Cholesky ile."""
    L = np.linalg.cholesky(S)
    c = np.linalg.solve(L, (np.atleast_2d(Z) - y).T)
    return (c ** 2).sum(0)
```

```
def kosinus_uzaklik(galeri, r):
    """galeri (L,D), r (n,D), hepsi birim norm: d2 = min_k (1 - r^T r_k) (DeepSORT denklem 3). Dönüş (n,)."""
    return (1.0 - r @ galeri.T).min(1)
```

```
def ata(C, izinli):
    """Maliyet C (n,m), izinli (n,m) bool: izinsiz çiftler BIG. Macar (Ders 0018). Dönüş: [(i,j)]."""
    if C.size == 0:
        return []
    M = np.where(izinli, C, BIG)
    es = macar_n3(M)[0]
    return [(i, int(es[i])) for i in range(len(M)) if es[i] >= 0 and izinli[i, es[i]]]
```

Çıktı: Cholesky ile *S*⁻¹ arasında 2,5×10⁻¹⁴ fark; *N*(*y*, *S*)'den örneklerde kapı içi oranı 0,9497 ve *d*² ortalaması 4,0036 (*χ*₄² için 0,95 ve 4); Macar ile scipy arasında fark sıfır.

```
torch 2.15.0+cu132, cihaz cuda
ki-kare ters CDF(0,95; sd = 4) = 9.4877 (DeepSORT eşiği 9,4877)
Cholesky ile ve S^-1 ile Mahalanobis farkı (en büyük) = 2.49e-14
N(y, S)'den 200000 örnek: kapı içi oranı = 0.9497 (beklenen 0,95); d^2 ortalaması = 4.0036 (beklenen 4)
z_ds(b) = [120.  250.    0.4 100. ] ; kutu_ds geri = [100. 200. 140. 300.]
ata/macar_n3 ve scipy: maliyet farkı = 0.00e+00
```

#### 2. DeepSORT Kalman izi

Durum (*u*, *v*, *γ*, *h*, hızlar); gürültü *h* ile ölçeklenir (*Q*, *R*, *P*₀ yardımcı işlevleri dosyada). `IzDS` yaşı *a*, isabet sayısını, onay durumunu ve 100 öznitelikli galeriyi tutar; `tahmin` ve `guncelle` Ders 0028'in işlevleridir.

```
class IzDS:
    def __init__(self, kutu, kimlik, oz=None, galeri_n=100):
        z = z_ds(kutu)
        self.x = np.r_[z, np.zeros(4)]
        self.P = P0_ds(z[3])
        self.id = kimlik
        self.a = 0                 # son güncellemeden beri kare (a_k)
        self.hits = 1
        self.onayli = False
        self.galeri = deque(maxlen=galeri_n)
        if oz is not None:
            self.galeri.append(oz)

    def tahmin_et(self):
        self.x, self.P = tahmin(self.x, self.P, F8, Q_ds(self.x[3]))
        self.x[3] = max(self.x[3], 1.0)
        self.a += 1

    def proje(self):
        return H8 @ self.x, H8 @ self.P @ H8.T + R_ds(self.x[3])

    def guncelle(self, kutu, oz=None):
        self.x, self.P = guncelle(self.x, self.P, z_ds(kutu), H8, R_ds(self.x[3]))[:2]
        self.a = 0
        self.hits += 1
        if oz is not None:
            self.galeri.append(oz)

    def kutu(self):
        return kutu_ds(self.x)
```

Çıktının 3. bölümü örtülmenin Mahalanobis'e etkisini gerçek Kalman'la verir: durum 5 sabit güncellemeyle yerleştikten sonra 20 piksel sağdaki tespit için *S*[0, 0] ve *d*² yaşa göre; ardından tek boyutlu kapalı biçim özyinelemeyle denetlenir.

```
5 güncellemeden sonra: durum u,v = [120. 250.] , h = 100.0 ; konum varyansı P[0,0] = 17.899
a =  1: S[0,0] =   83.427 (std  9.134 px) ; d^2(20 px sağdaki tespit) =  34.7610 ; kapı dışında
a =  2: S[0,0] =  138.996 (std 11.790 px) ; d^2(20 px sağdaki tespit) =  20.8639 ; kapı dışında
a =  3: S[0,0] =  210.388 (std 14.505 px) ; d^2(20 px sağdaki tespit) =  13.7840 ; kapı dışında
a =  4: S[0,0] =  298.384 (std 17.274 px) ; d^2(20 px sağdaki tespit) =   9.7190 ; kapı dışında
a =  5: S[0,0] =  403.766 (std 20.094 px) ; d^2(20 px sağdaki tespit) =   7.1824 ; kapı içinde
a =  6: S[0,0] =  527.314 (std 22.963 px) ; d^2(20 px sağdaki tespit) =   5.4996 ; kapı içinde
a =  7: S[0,0] =  669.809 (std 25.881 px) ; d^2(20 px sağdaki tespit) =   4.3296 ; kapı içinde
a =  8: S[0,0] =  832.034 (std 28.845 px) ; d^2(20 px sağdaki tespit) =   3.4854 ; kapı içinde
a =  9: S[0,0] = 1014.769 (std 31.855 px) ; d^2(20 px sağdaki tespit) =   2.8578 ; kapı içinde
a = 10: S[0,0] = 1218.796 (std 34.911 px) ; d^2(20 px sağdaki tespit) =   2.3794 ; kapı içinde
1B kapalı biçim denetimi (p = 4, v = 1, q = 0,25, w = 0,01):
  n = 1: özyineleme P[0,0] = 5.2500 ; kapalı biçim = 5.2500
  n = 2: özyineleme P[0,0] = 8.5100 ; kapalı biçim = 8.5100
  n = 3: özyineleme P[0,0] = 13.8000 ; kapalı biçim = 13.8000
  n = 4: özyineleme P[0,0] = 21.1400 ; kapalı biçim = 21.1400
  n = 5: özyineleme P[0,0] = 30.5500 ; kapalı biçim = 30.5500
  n = 6: özyineleme P[0,0] = 42.0500 ; kapalı biçim = 42.0500
  en büyük fark = 3.55e-15
```

#### 3. DeepSORT: kademe ve IoU aşaması

`maliyet` her onaylı iz ve her tespit için *d*⁽¹⁾, *d*⁽²⁾, *c* ve kapıyı tek seferde hesaplar. `adim`: tahmin, kademe (*n* = 1, …, *A*ₘₐₓ), IoU aşaması, güncelleme, silme, yeni onaysız iz. `kademe=False` kademeyi kapatır ve onaylı izleri tek küresel atamada eşler.

```
class DeepSort:
    """Makale §2: tentative -> confirmed; (lambda, kapılar) maliyeti; eşleme kademesi; IoU son aşaması."""

    def __init__(self, lam=0.0, t2=0.2, kademe=True, A_max=30, n_init=3, galeri_n=100, iou_esik=0.3, gorunum_kapisi=True):
        self.lam, self.t2, self.kademe, self.A_max, self.n_init = lam, t2, kademe, A_max, n_init
        self.galeri_n, self.iou_esik, self.gk = galeri_n, iou_esik, gorunum_kapisi
        self.izler, self.sayac = [], 0

    def maliyet(self, izler, kutu, oz):
        n, m = len(izler), len(kutu)
        d1 = np.zeros((n, m)); d2 = np.zeros((n, m))
        Z = np.array([z_ds(k) for k in kutu]).reshape(m, 4)
        for i, iz in enumerate(izler):
            y, S = iz.proje()
            d1[i] = mahalanobis_kare(y, S, Z)
            d2[i] = kosinus_uzaklik(np.array(iz.galeri), oz)
        izinli = d1 <= KAPI
        if self.gk:
            izinli &= d2 <= self.t2
        return self.lam * d1 + (1 - self.lam) * d2, izinli

    def adim(self, kutu, skor, oz):
        kutu = np.asarray(kutu, float).reshape(-1, 4)
        for iz in self.izler:
            iz.tahmin_et()
        onayli = [i for i, iz in enumerate(self.izler) if iz.onayli]
        gecici = [i for i, iz in enumerate(self.izler) if not iz.onayli]
        bos_t = list(range(len(kutu)))
        esles = []
        if len(onayli) and len(kutu):
            C, B = self.maliyet([self.izler[i] for i in onayli], kutu, oz)
            bos_iz = list(range(len(onayli)))
            kademeler = range(1, self.A_max + 1) if self.kademe else [None]
            for n in kademeler:
                satirlar = [r for r in bos_iz if n is None or self.izler[onayli[r]].a == n]
                if not satirlar or not bos_t:
                    continue
                alt = ata(C[np.ix_(satirlar, bos_t)], B[np.ix_(satirlar, bos_t)])
                for a_, b_ in alt:
                    esles.append((onayli[satirlar[a_]], bos_t[b_]))
                kul_r = {satirlar[a_] for a_, _ in alt}; kul_t = {bos_t[b_] for _, b_ in alt}
                bos_iz = [r for r in bos_iz if r not in kul_r]
                bos_t = [j for j in bos_t if j not in kul_t]
            kalan_onayli = [onayli[r] for r in bos_iz]
        else:
            kalan_onayli = list(onayli)
        # son aşama: IoU; onaysız izler ve a = 1 olan eşleşmemiş onaylı izler (makale §2.3)
        aday = gecici + [i for i in kalan_onayli if self.izler[i].a == 1]
        if len(aday) and len(bos_t):
            tah = np.array([self.izler[i].kutu() for i in aday])
            cift, _, _ = iliskilendir(tah, kutu[bos_t], self.iou_esik)
            for i, j in cift:
                esles.append((aday[i], bos_t[j]))
            kul_t = {bos_t[j] for _, j in cift}
            bos_t = [j for j in bos_t if j not in kul_t]
        eslenen = set()
        for i, j in esles:
            iz = self.izler[i]
            iz.guncelle(kutu[j], oz[j])
            if not iz.onayli and iz.hits >= self.n_init:
                iz.onayli = True
            eslenen.add(i)
        # silme: onaysız ve eşleşmeyen; onaylı ve a > A_max
        self.izler = [iz for k, iz in enumerate(self.izler) if (k in eslenen) or (iz.onayli and iz.a <= self.A_max)]
        for j in bos_t:
            self.sayac += 1
            self.izler.append(IzDS(kutu[j], self.sayac, oz[j], self.galeri_n))
        return np.array([[*iz.kutu(), iz.id] for iz in self.izler if iz.onayli and iz.a == 0]).reshape(-1, 5)
```

#### 4. ByteTrack

Aynı Kalman izi (`IzDS`), Ders 0029'un `iliskilendir` işlevi (IoU, Macar, eşik). `ikinci=False` ikinci aşamayı kapatır ve "yalnız yüksek" temel çizgisini verir; `gorunum1=True` birinci aşamaya *c* = (1/2)(1 − IoU) + (1/2)*d*⁽²⁾ ekler (bizim deneyimiz, makalede bu biçimde yok); `dusuk_es` yalnız "Düşük skorlu kutular" ölçümü için ikinci aşama eşleşmelerini kaydeder.

```
class ByteTrack:
    """Makale §3, Algoritma 1. yuksek: tau; dusuk: alt sınır; yeni: yeni iz için en az skor; iou1/iou2: eşleme IoU eşikleri;
    A_max: kayıp izin tutulma süresi; gorunum1: birinci aşamada IoU + kosinüs (bizim ek deneyimiz)."""

    def __init__(self, yuksek=0.6, dusuk=0.1, yeni=None, iou1=0.2, iou2=0.2, A_max=30, n_init=2, ikinci=True,
                 gorunum1=False, t2=0.3):
        self.yuksek, self.dusuk = yuksek, dusuk
        self.yeni = yuksek if yeni is None else yeni
        self.iou1, self.iou2, self.A_max, self.n_init, self.ikinci = iou1, iou2, A_max, n_init, ikinci
        self.gorunum1, self.t2 = gorunum1, t2
        self.izler, self.sayac = [], 0

    def birinci(self, izler, kutu, oz):
        tah = np.array([iz.kutu() for iz in izler]).reshape(-1, 4)
        iou = iou_matris(tah, kutu)
        if not self.gorunum1:
            return iliskilendir(tah, kutu, self.iou1)
        d2 = np.array([kosinus_uzaklik(np.array(iz.galeri), oz) for iz in izler]).reshape(len(izler), len(kutu))
        C = 0.5 * (1 - iou) + 0.5 * d2
        cift = ata(C, (iou >= self.iou1) & (d2 <= self.t2))
        ki = {i for i, _ in cift}; kj = {j for _, j in cift}
        return cift, [i for i in range(len(izler)) if i not in ki], [j for j in range(len(kutu)) if j not in kj]

    def adim(self, kutu, skor, oz):
        kutu = np.asarray(kutu, float).reshape(-1, 4); skor = np.asarray(skor, float)
        for iz in self.izler:
            iz.tahmin_et()
        yuk = np.where(skor >= self.yuksek)[0]
        dus = np.where((skor >= self.dusuk) & (skor < self.yuksek))[0] if self.ikinci else np.zeros(0, int)
        onayli = [i for i, iz in enumerate(self.izler) if iz.onayli]
        gecici = [i for i, iz in enumerate(self.izler) if not iz.onayli]
        esles = []
        self.dusuk_es = []                      # ikinci aşamada eşleşen düşük skorlu tespit indeksleri (ölçüm için)
        # 1. aşama: onaylı (kayıp dahil) izler x yüksek skorlu kutular
        bos_iz = list(onayli); bos_y = list(yuk)
        if len(onayli) and len(yuk):
            cift, _, _ = self.birinci([self.izler[i] for i in onayli], kutu[yuk], oz[yuk])
            esles += [(onayli[i], yuk[j]) for i, j in cift]
            ki = {onayli[i] for i, _ in cift}; kj = {yuk[j] for _, j in cift}
            bos_iz = [i for i in onayli if i not in ki]; bos_y = [j for j in yuk if j not in kj]
        # onaysız izler x kalan yüksek skorlu kutular
        if len(gecici) and len(bos_y):
            tah = np.array([self.izler[i].kutu() for i in gecici])
            cift, _, _ = iliskilendir(tah, kutu[bos_y], self.iou1)
            esles += [(gecici[i], bos_y[j]) for i, j in cift]
            kj = {bos_y[j] for _, j in cift}
            bos_y = [j for j in bos_y if j not in kj]
        # 2. aşama: kalan onaylı izler x düşük skorlu kutular; yalnız IoU
        if len(bos_iz) and len(dus):
            tah = np.array([self.izler[i].kutu() for i in bos_iz])
            cift, _, _ = iliskilendir(tah, kutu[dus], self.iou2)
            esles += [(bos_iz[i], dus[j]) for i, j in cift]
            self.dusuk_es = [int(dus[j]) for _, j in cift]
        eslenen = set()
        for i, j in esles:
            iz = self.izler[i]
            iz.guncelle(kutu[j], oz[j])
            if not iz.onayli and iz.hits >= self.n_init:
                iz.onayli = True
            eslenen.add(i)
        self.izler = [iz for k, iz in enumerate(self.izler) if (k in eslenen) or (iz.onayli and iz.a <= self.A_max)]
        for j in bos_y:
            if skor[j] >= self.yeni:
                self.sayac += 1
                self.izler.append(IzDS(kutu[j], self.sayac, oz[j], 30))
        return np.array([[*iz.kutu(), iz.id] for iz in self.izler if iz.onayli and iz.a == 0]).reshape(-1, 5)
```

Çıktının 4. bölümü Elle örnek B'nin sayılarını (iki aşamalı eşleme), 5. bölümü Elle örnek C'yi üretir. İkisi yukarıdaki sınıfla çalışır.

#### 5. ReID eşiği ve tespitler

ReID eğitimi (Ders 0031'in `egit` işlevi) ve eşik kalibrasyonu: doğrulama kimliklerinde aynı kimlikli çiftlerin kosinüs uzaklığının %95 yüzdeliği *t*⁽²⁾ = 0,18 olarak alınır; bu eşikte farklı kimlikli çiftlerin 0,0196'sı kapıdan geçer. Tespit ve öznitelik tek geçişte çıkarılır: 111 kare/sn YOLO, 2010 kırpıntı/sn ReID (kırpma dahil). Çıktı ayrıca dedektör tavanını ve kare içi en yakın komşu kosinüs uzaklığını verir (benzer görünüm göstergesi: bir tespitin aynı karedeki başka bir tespitle görünüm uzaklığı).

```
ReID eğitim: 2080 kırpıntı, 242 kimlik, dizi ['05', '10', '11', '13']; doğrulama (yeni kimlik): 496 kırpıntı, 55 kimlik
[güçlü -BNNeck] 840 adım, 55 sn (981 görüntü/sn), tepe GPU belleği 2.40 GB, son kayıp: kimlik 0.990, üçlü 0.028
doğrulama kosinüs uzaklığı: aynı kimlik (n=13744) yüzdelikler 50/90/95/99 = 0.070 / 0.148 / 0.183 / 0.253
                            farklı kimlik (n=231776) yüzdelikler 1/5/10/50 = 0.165 / 0.208 / 0.234 / 0.318
t2 = aynı kimlik çiftlerinin %95 yüzdeliği = 0.18 ; bu eşikte farklı kimlik çiftlerinin kapıdan geçme oranı = 0.0196
YOLO11n (imgsz 1280, conf 0,1, yalnız yaya): 2175 kare, 19.5 sn (111.3 kare/sn); ReID öznitelik + kırpma: 68294 kırpıntı, 34.0 sn (2010 kırpıntı/sn)
tepe GPU belleği 2.40 GB
MOT17-02: 600 kare, kare başına GT yaya 31.0 ; tespit sayısı (conf >= 0,1) 16997 (kare başına 28.3) ; skor >= 0,5: 5630 ; >= 0,6: 4434 ; [0,1; 0,6): 12563
MOT17-04: 1050 kare, kare başına GT yaya 45.3 ; tespit sayısı (conf >= 0,1) 44250 (kare başına 42.1) ; skor >= 0,5: 24944 ; >= 0,6: 21228 ; [0,1; 0,6): 23022
MOT17-09: 525 kare, kare başına GT yaya 10.1 ; tespit sayısı (conf >= 0,1) 7047 (kare başına 13.4) ; skor >= 0,5: 4125 ; >= 0,6: 3808 ; [0,1; 0,6): 3239
dedektör tavanı (conf >= 0.1, kimlikler yok sayılır): TP 44114 FP 19507 FN 27349 ; MODA 34.43
dedektör tavanı (conf >= 0.3, kimlikler yok sayılır): TP 38214 FP 5872 FN 33249 ; MODA 45.26
dedektör tavanı (conf >= 0.5, kimlikler yok sayılır): TP 31827 FP 2304 FN 39636 ; MODA 41.31
dedektör tavanı (conf >= 0.6, kimlikler yok sayılır): TP 27755 FP 1371 FN 43708 ; MODA 36.92
MOT17-02: kare içi en yakın komşu kosinüs uzaklığı (conf >= 0,5): ortalama 0.136, medyan 0.131, < t2 (0.18) olan oran 0.876
MOT17-04: kare içi en yakın komşu kosinüs uzaklığı (conf >= 0,5): ortalama 0.122, medyan 0.123, < t2 (0.18) olan oran 0.968
MOT17-09: kare içi en yakın komşu kosinüs uzaklığı (conf >= 0,5): ortalama 0.150, medyan 0.148, < t2 (0.18) olan oran 0.743
```

Okuma. **Tavan:** dedektör kimlikleri hiç bozmasa bile MODA 45,26'yı geçmez (conf ≥ 0,3); 0,5 eşiğinde 41,31, 0,6 eşiğinde 36,92. Takipçiler bu tavanın altında MOTA verir, üstünde değil. Düşük eşik FP'yi büyütür (19 507), yüksek eşik FN'yi büyütür (43 708); ByteTrack bu ikilemi iki aşamayla yumuşatmaya çalışır. **Benzer görünüm:** kare içi en yakın komşu uzaklığı *t*⁽²⁾ altında olan tespit oranı 02'de 0,876, 04'te 0,968, 09'da 0,743. Yani 04'te hemen her kişinin aynı karede görünümce ayrılamayan bir komşusu var; bu ReID ile görünüm kapısı kalabalıkta az ayırır.

#### 6. Ana karşılaştırma

Aynı tespitler, aynı değerlendirici. SORT: Ders 0029'un `Sort`'u, conf ≥ 0,5, `max_age = 1`. DeepSORT tarzı: conf ≥ 0,5, *λ* = 0, *t*⁽²⁾ = 0,18, *A*ₘₐₓ = 30, *n*ᵢₙᵢₜ = 3, galeri 100. ByteTrack: makalenin değerleri (*τ* = 0,6, düşük sınır 0,1, IoU 0,2, *A*ₘₐₓ = 30). Kare/sn yalnız izcinin süresidir (öznitelikler önceden hesaplı); bu makine canlı bir sistemle paylaşıldığından süreler ± %20 oynar.

```
  -02 SORT (0029, ta   MOTA  23.454  IDF1  25.023  HOTA  24.299  DetA  20.992  AssA  28.363  LocA  85.974  IDSW   108  FP    118  FN  13997
  -04 SORT (0029, ta   MOTA  42.974  IDF1  45.708  HOTA  40.693  DetA  38.957  AssA  42.777  LocA  85.703  IDSW   234  FP   1409  FN  25477
  -09 SORT (0029, ta   MOTA  61.333  IDF1  52.291  HOTA  44.169  DetA  53.379  AssA  36.661  LocA  84.147  IDSW    53  FP    174  FN   1832
SORT (0029, tau 0,5)   MOTA  39.266  IDF1  41.620  HOTA  37.527  DetA  35.458  AssA  39.978  LocA  85.566  IDSW   395  FP   1701  FN  41306  kare/sn   1333
  -02 DeepSORT tarzı   MOTA  25.693  IDF1  31.684  HOTA  27.934  DetA  22.257  AssA  35.273  LocA  84.509  IDSW    72  FP    160  FN  13575
  -04 DeepSORT tarzı   MOTA  43.476  IDF1  46.820  HOTA  41.473  DetA  39.640  AssA  43.673  LocA  85.072  IDSW   127  FP   1907  FN  24847
  -09 DeepSORT tarzı   MOTA  63.305  IDF1  55.272  HOTA  45.592  DetA  53.499  AssA  39.024  LocA  83.165  IDSW    36  FP    215  FN   1703
DeepSORT tarzı (0,5)   MOTA  40.330  IDF1  44.137  HOTA  38.857  DetA  36.265  AssA  41.908  LocA  84.768  IDSW   235  FP   2282  FN  40125  kare/sn    290
  -02 ByteTrack (0,6   MOTA  26.048  IDF1  33.296  HOTA  28.682  DetA  24.825  AssA  33.440  LocA  82.752  IDSW    43  FP    921  FN  12777
  -04 ByteTrack (0,6   MOTA  46.523  IDF1  59.482  HOTA  49.846  DetA  44.884  AssA  55.724  LocA  82.763  IDSW    52  FP   4688  FN  20692
  -09 ByteTrack (0,6   MOTA  61.164  IDF1  51.191  HOTA  43.247  DetA  53.387  AssA  35.157  LocA  82.325  IDSW    44  FP    432  FN   1592
ByteTrack (0,6 / 0,1)  MOTA  42.290  IDF1  52.974  HOTA  44.925  DetA  40.431  AssA  50.251  LocA  82.716  IDSW   139  FP   6041  FN  35061  kare/sn   1005
her satırda MOTA/IDF1/HOTA/DetA/AssA/LocA yüzde; kare/sn yalnız izci (öznitelikler önceden hesaplı).
öznitelik çıkarma maliyeti: 2010 kırpıntı/sn (DeepSORT tarzı bu yükü taşır; SORT ve ByteTrack taşımaz)
SORT (0029, tau 0,5)     IDSW / 1000 GT kutusu: -02 5.81  -04 4.92  -09 9.95
DeepSORT tarzı (0,5)     IDSW / 1000 GT kutusu: -02 3.87  -04 2.67  -09 6.76
ByteTrack (0,6 / 0,1)    IDSW / 1000 GT kutusu: -02 2.31  -04 1.09  -09 8.26
```

![Tablo](gorsel/k5-tab-02.png)

**Okuma.**

- **DeepSORT tarzı, SORT'a göre:** IDSW 395 → 235 (−%41), IDF1 +2,5, HOTA +1,3, MOTA +1,1. Kimlik tarafında kazanç var, ama küçük. Tespit hatalarına dokunmaz: FN 40 125 ve FP 2282 SORT'a yakın.
- **ByteTrack, SORT'a göre:** IDF1 +11,4, HOTA +7,4, IDSW 395 → 139 (−%65), FN 41 306 → 35 061 (−6245), FP 1701 → 6041 (+4340), MOTA +3,0. ByteTrack MOTA'yı çoğunlukla FN'yi düşürerek artırır; FP bedelini ödeyerek.
- **Uyarı: bu satırlar eşit koşulda değil.** SORT ve DeepSORT tarzı 0,5 eşiğinde, ByteTrack 0,6 ve 0,1 ile; SORT'un `max_age = 1` değeri de zayıf bir temel çizgidir. Eşit eşikle karşılaştırma "Tespit eşiği taraması" başlığındadır; orada fark küçülür.
- **Dizi başına.** 04 (kare başına 45,3 kişi, kalabalık): ByteTrack IDF1 59,5 ve 1,09 IDSW/1000 GT kutusu; DeepSORT tarzı 46,8 ve 2,67; SORT 45,7 ve 4,92. 09 (kare başına 10,1 kişi, seyrek): sıralama değişir; DeepSORT tarzı IDF1 55,3 ve 6,76 IDSW/1000, SORT 52,3 ve 9,95, ByteTrack 51,2 ve 8,26. 09'da 36-53 olay sayıldığından bu fark kesin değildir; yine de görünüm, kalabalık olmayan sahnede kalabalık sahneden daha çok işe yarıyor: DeepSORT tarzının SORT'a IDF1 kazancı 04'te +1,1, 09'da +3,0. Kare içi en yakın komşu oranı da 04'te en yüksek (0,968), 09'da en düşük (0,743). Üç dizilik bir eğilim bir kanıt değildir.
- **Maliyet.** İzci süresi: SORT 1333, ByteTrack 1005, DeepSORT tarzı 290 kare/sn. DeepSORT tarzının asıl yükü ağdır: 68 294 kırpıntı 34,0 sn, kare başına 31,4 kırpıntı, yaklaşık 15,6 ms/kare (burada 0,5 altındaki kutular da hesaplandı; DeepSORT tarzı yalnız ≥ 0,5 olanlara ihtiyaç duyar, yani yarısı). ByteTrack ve SORT hiçbir ağ çalıştırmaz.

#### 7. DeepSORT ablasyonu

Her satır bir değişiklik; üç dizi birleşik. *t*⁽²⁾ taramaları ve diğerleri test dizilerinde koşuldu: duyarlılığı gösterir, ayar değildir.

```
DS varsayılan (lam 0, t2 0.18) MOTA  40.330  IDF1  44.137  HOTA  38.857  DetA  36.265  AssA  41.908  LocA  84.768  IDSW   235  FP   2282  FN  40125  kare/sn    296
DS kademesiz (tek küresel) MOTA  40.369  IDF1  46.393  HOTA  39.872  DetA  36.236  AssA  44.127  LocA  84.761  IDSW   214  FP   2288  FN  40112  kare/sn    287
DS lam 0,05            MOTA  40.322  IDF1  44.024  HOTA  38.805  DetA  36.257  AssA  41.804  LocA  84.768  IDSW   230  FP   2285  FN  40133  kare/sn    272
DS lam 0,5             MOTA  40.320  IDF1  44.001  HOTA  38.784  DetA  36.275  AssA  41.742  LocA  84.772  IDSW   233  FP   2285  FN  40131  kare/sn    269
DS yalnız hareket (lam 1) MOTA  40.323  IDF1  44.290  HOTA  38.619  DetA  36.308  AssA  41.365  LocA  84.778  IDSW   247  FP   2286  FN  40114  kare/sn    262
DS yalnız hareket, kademesiz MOTA  40.184  IDF1  45.540  HOTA  39.527  DetA  36.315  AssA  43.272  LocA  84.781  IDSW   386  FP   2284  FN  40076  kare/sn    243
DS galeri 1            MOTA  40.299  IDF1  45.782  HOTA  39.456  DetA  36.279  AssA  43.182  LocA  84.807  IDSW   208  FP   2268  FN  40188  kare/sn    823
DS t2 0,10             MOTA  40.235  IDF1  49.688  HOTA  41.496  DetA  36.249  AssA  47.736  LocA  84.861  IDSW   173  FP   2261  FN  40276  kare/sn    254
DS t2 0,40             MOTA  40.327  IDF1  44.348  HOTA  38.690  DetA  36.284  AssA  41.542  LocA  84.790  IDSW   247  FP   2281  FN  40116  kare/sn    255
DS A_max 5             MOTA  39.461  IDF1  43.389  HOTA  38.213  DetA  35.824  AssA  41.053  LocA  84.968  IDSW   305  FP   2151  FN  40807  kare/sn    290
```

![Solda örtülü kare sayısına göre konum varyansı S[0,0]; sağda DeepSORT ablasyonunda kimlik değişimi](gorsel/k5-sek-03.png)

*Şekil 3. Sol: Kalman konum varyansı *S*[0, 0] örtülü kare sayısıyla en az ikinci dereceden büyür (çıktının 3. bölümü); *a* = 10'da 1219. Sağ: DeepSORT ablasyonunda IDSW. Hareket maliyetinde (*λ* = 1, görünüm kapısı yok) kademe kimlik değişimini 386'dan 247'ye indirir; görünüm maliyetiyle kademe işe yaramaz hâle gelir (235 ve kademesiz 214).*

- **Kademe.** Makalenin gerekçesi hareket maliyetinde ölçülüyor: *λ* = 1, görünüm kapısı yok, kademesiz IDSW 386; kademeyle 247. Ama görünüm maliyetiyle (*λ* = 0, *t*⁽²⁾ kapısı) kademesiz küresel eşleme *daha iyi*: IDSW 214 ve IDF1 46,4, kademeyle 235 ve 44,1. Yani makalenin kademe kazancını bu kurulumda tekrar edemedik. Olası neden (sınanmadı): görünüm maliyeti örtülmüş izin belirsizlik ödülünü zaten bastırıyor ve kademenin yaş önceliği zayıf bir ReID'de yanlış izi öne çıkarabiliyor.
- ***λ*.** 0, 0,05, 0,5 için IDSW 235, 230, 233: fark yok. *d*⁽¹⁾ ve *d*⁽²⁾ ölçek farkı (Elle örnek A) burada belirleyici değil, çünkü iki kapı kararın çoğunu veriyor. *λ* = 1 ve görünüm kapısı yok (yalnız hareket + kademe): 247 IDSW. Yani görünüm maliyeti + kapısının toplam katkısı 247 → 235 ve IDF1 44,3 → 44,1: bu ReID ile ihmal edilebilir.
- **SORT'tan DeepSORT tarzına kazancın kaynağı.** SORT 395 IDSW. Aynı Kalman, Mahalanobis kapısı ve kademe, görünümsüz: 247. Görünümle: 235. Kazancın çoğu görünümden değil hareket tarafından gelir (farklı Kalman durumu, Mahalanobis kapısı, *A*ₘₐₓ = 30); bu karışım ayrıştırılmadı.
- **Galeri boyutu.** Galeri 1 (yalnız son öznitelik): IDSW 208, IDF1 45,8 ve 823 kare/sn; galeri 100: 235, 44,1, 296 kare/sn. Uzun galeri burada hem yavaş hem biraz kötü. Makalenin 100'lük galerisi iyi bir ağı varsayar; zayıf bir ağda en küçük uzaklık (en iyi 100 eşleşme) yanlış kişiyi de eşiğin altına çekebilir.
- **Görünüm kapısı *t*⁽²⁾.** 0,40: kapı fiilen açık, sonuç yalnız hareket + kademeye yakın (IDSW 247). 0,18 (doğrulama çiftlerinin %95 yüzdeliği): 235. 0,10: IDSW 173, IDF1 49,7 ve HOTA 41,5, bu tabloda en iyi DeepSORT tarzı. Çift uzaklığından kalibre edilen eşik, 100 öznitelik arasındaki *en küçük* uzaklığa uygulandığında gevşek kalıyor. Makalenin "ayrı eğitim kümesinde eşik bul" önerisi, eşiği galeri minimumuna göre yapmak anlamına gelmeli.
- ***A*ₘₐₓ.** *A*ₘₐₓ = 5: IDSW 305, FN +682; uzun yaş (30) yararlı.

#### 8. ByteTrack ablasyonu

```
BT varsayılan          MOTA  42.290  IDF1  52.974  HOTA  44.925  DetA  40.431  AssA  50.251  LocA  82.716  IDSW   139  FP   6041  FN  35061  kare/sn    856
BT ikinci aşama kapalı MOTA  35.953  IDF1  47.744  HOTA  40.486  DetA  32.455  AssA  50.656  LocA  85.590  IDSW   129  FP   1506  FN  44135  kare/sn   1215
BT düşük eşik 0.30     MOTA  42.454  IDF1  53.474  HOTA  44.477  DetA  38.987  AssA  51.027  LocA  83.718  IDSW   107  FP   3939  FN  37078  kare/sn    858
BT düşük eşik 0.20     MOTA  42.977  IDF1  54.112  HOTA  45.326  DetA  39.344  AssA  52.503  LocA  83.265  IDSW   119  FP   4561  FN  36070  kare/sn    701
BT düşük eşik 0.05     MOTA  42.290  IDF1  52.974  HOTA  44.925  DetA  40.431  AssA  50.251  LocA  82.716  IDSW   139  FP   6041  FN  35061  kare/sn    709
BT 2. aşama IoU 0.3    MOTA  43.432  IDF1  53.870  HOTA  45.403  DetA  40.301  AssA  51.472  LocA  82.958  IDSW   125  FP   4895  FN  35405  kare/sn    812
BT 2. aşama IoU 0.5    MOTA  42.731  IDF1  51.814  HOTA  44.040  DetA  39.796  AssA  49.074  LocA  83.378  IDSW   129  FP   4480  FN  36317  kare/sn    797
BT yeni iz eşiği 0.7   MOTA  37.552  IDF1  49.895  HOTA  42.852  DetA  36.392  AssA  50.717  LocA  83.259  IDSW   113  FP   5409  FN  39105  kare/sn    828
BT yeni iz eşiği 0.8   MOTA  29.856  IDF1  41.432  HOTA  38.228  DetA  29.124  AssA  50.365  LocA  84.146  IDSW    79  FP   3527  FN  46521  kare/sn    911
BT 1. aşama IoU 0,4    MOTA  42.183  IDF1  53.181  HOTA  45.018  DetA  40.539  AssA  50.373  LocA  82.691  IDSW   148  FP   6219  FN  34951  kare/sn    686
BT A_max 5             MOTA  42.223  IDF1  51.994  HOTA  44.001  DetA  39.670  AssA  49.152  LocA  83.039  IDSW   138  FP   5309  FN  35842  kare/sn    863
BT A_max 60            MOTA  42.339  IDF1  52.997  HOTA  44.946  DetA  40.462  AssA  50.259  LocA  82.708  IDSW   139  FP   6051  FN  35016  kare/sn    639
BT + görünüm (1. aşama) MOTA  42.328  IDF1  52.950  HOTA  45.009  DetA  40.363  AssA  50.522  LocA  82.693  IDSW   136  FP   6033  FN  35045  kare/sn    274
```

- **İkinci aşama.** Kapalıyken (yalnız yüksek, *τ* = 0,6): MOTA 36,0, IDF1 47,7, HOTA 40,5, FN 44 135, FP 1506. Açıkken: 42,3, 53,0, 44,9, FN 35 061 (−9074), FP 6041 (+4535). DetA 32,5 → 40,4. IDSW 129 → 139: kimlik tarafında kazanç yok; bu sahnelerde kayıp izler zaten *A*ₘₐₓ = 30 ile tutuluyor. Kazanç tespit tarafında: ikinci aşama 9074 kaçırılan nesneyi geri verir. LocA 85,6 → 82,7: düşük skorlu kutular daha gevşek yerleşir.
- **Düşük sınır.** 0,3: MOTA 42,5, IDF1 53,5; 0,2: 43,0 ve 54,1 (IDF1'de bu tablonun en iyisi; MOTA ve HOTA'da en iyisi ikinci aşama IoU 0,3 satırıdır); 0,1: 42,3 ve 53,0. Sınır düştükçe FP artar (3939 → 4561 → 6041), FN azalır. 0,05 satırı varsayılanla aynıdır çünkü tespitler zaten conf ≥ 0,1 ile üretildi; bilgi taşımaz.
- **İkinci aşama IoU eşiği.** 0,2 (varsayılan) → 0,3: MOTA 43,4, IDF1 53,9; 0,5: IDF1 51,8, FN artar. Gevşek eşik düşük skorlu kutuları iz kurtarmakta kullanır; çok sıkı eşik bunları atar.
- **Yeni iz eşiği.** Varsayılan *τ* (0,6). 0,7: MOTA 37,6 (−4,7), FN +4044; 0,8: 29,9. IDSW düşer (139 → 113 → 79) çünkü az iz açılır; bedeli çok FN. Bu dedektörün skor ölçeği için varsayılan en iyisi.
- **Birinci aşama IoU 0,4; *A*ₘₐₓ = 5 ve 60.** Hepsi varsayılana yakın (IDF1 53,2; 52,0; 53,0).
- **Birinci aşamaya görünüm eklemek.** IDF1 52,95 ve IDSW 136 (varsayılan 52,97 ve 139): fark yok; 856 → 274 kare/sn. Makale MOT17'de IoU'nun MOTA ve IDSW'de, ReID'nin IDF1'de üstün olduğunu söyler; bu ReID ile IDF1 kazancı görünmüyor.

#### 9. Düşük skorlu kutular: iz önceliği süzgeç mi?

Her tespit, GT yaya kutusuyla IoU ≥ 0,5 yapıyorsa doğru sayılır (kesinlik = doğru oranı). Üç küme: yüksek skorlu, düşük skorlu (hepsi), düşük skorlu ve ikinci aşamada bir ize eşleşen.

```
yüksek (>= 0,6): 29470 kutu, GT yayayla IoU >= 0,5 olan 27758 (kesinlik 0.942)
düşük [0,1; 0,6): 38824 kutu, GT yayayla IoU >= 0,5 olan 17151 (kesinlik 0.442)
düşük ve 2. aşamada bir ize eşleşen: 14223 kutu, GT yayayla IoU >= 0,5 olan 9089 (kesinlik 0.639); düşük kutuların 0.366'i eşleşti
GT 'yaya' sayılmayan kutular (distraktör, araçtaki kişi, durağan kişi) yanlış pozitif sayıldı; kesinlik bu yüzden biraz düşük çıkar
```

Yüksek skorlu kutuların 0,942'si doğrudur. Düşük skorlu kutuların yalnız 0,442'si doğrudur: hepsini kullansaydık yanlış pozitif yağardı. İkinci aşamada bir ize eşleşenlerin (düşük kutuların 0,366'sı) 0,639'u doğrudur: iz önceliği kesinliği 0,442 → 0,639 yükseltir. Süzgeç gerçektir ama sızıntılıdır: eşleşen düşük kutuların hâlâ üçte biri yanlış, yüksek kutuların 0,942'sinin çok altında. Bu, ByteTrack ablasyonundaki FP artışının (+4535) doğrudan nedenidir. (Doğru sayılmayanların bir kısmı gerçekte GT'de "yaya sayılmayan" kutudur: durağan kişi, araçtaki kişi; kesinlik bu yüzden biraz düşük çıkar.)

#### 10. Tespit eşiği taraması

"Yalnız yüksek" = ByteTrack çekirdeği, ikinci aşama kapalı (aynı Kalman, IoU, *A*ₘₐₓ = 30, *n*ᵢₙᵢₜ = 2). BYTE: ikinci aşama açık, düşük sınır 0,1. DeepSORT tarzı: aynı conf ≥ *τ* tespitleri.

```
yalnız yüksek tau 0.2  MOTA  43.015  IDF1  54.556  HOTA  45.672  DetA  43.185  AssA  48.894  LocA  81.896  IDSW   337  FP   9530  FN  30856  kare/sn    665
BYTE tau 0.2           MOTA  38.794  IDF1  52.670  HOTA  44.949  DetA  43.288  AssA  47.336  LocA  80.924  IDSW   377  FP  14694  FN  28669  kare/sn    613
DeepSORT tarzı tau 0.2 MOTA  43.232  IDF1  49.942  HOTA  42.314  DetA  42.976  AssA  42.274  LocA  81.925  IDSW   432  FP   9215  FN  30921  kare/sn     98
yalnız yüksek tau 0.3  MOTA  44.513  IDF1  53.291  HOTA  44.685  DetA  41.638  AssA  48.386  LocA  82.871  IDSW   217  FP   5752  FN  33684  kare/sn    791
BYTE tau 0.3           MOTA  42.584  IDF1  51.476  HOTA  44.600  DetA  43.578  AssA  46.228  LocA  81.438  IDSW   277  FP  11028  FN  29726  kare/sn    604
DeepSORT tarzı tau 0.3 MOTA  44.563  IDF1  48.401  HOTA  41.780  DetA  41.527  AssA  42.486  LocA  82.964  IDSW   291  FP   5562  FN  33764  kare/sn    110
yalnız yüksek tau 0.4  MOTA  43.221  IDF1  52.178  HOTA  43.729  DetA  39.256  AssA  49.032  LocA  83.726  IDSW   167  FP   3723  FN  36686  kare/sn    803
BYTE tau 0.4           MOTA  44.743  IDF1  55.660  HOTA  46.627  DetA  43.377  AssA  50.583  LocA  81.827  IDSW   197  FP   8375  FN  30916  kare/sn    429
DeepSORT tarzı tau 0.4 MOTA  43.108  IDF1  48.523  HOTA  41.444  DetA  38.954  AssA  44.438  LocA  83.770  IDSW   231  FP   3615  FN  36811  kare/sn    121
yalnız yüksek tau 0.5  MOTA  40.364  IDF1  51.663  HOTA  42.844  DetA  36.430  AssA  50.620  LocA  84.718  IDSW   145  FP   2390  FN  40083  kare/sn    923
BYTE tau 0.5           MOTA  44.531  IDF1  56.003  HOTA  46.676  DetA  42.502  AssA  51.653  LocA  82.301  IDSW   170  FP   6638  FN  32832  kare/sn    637
DeepSORT tarzı tau 0.5 MOTA  40.330  IDF1  44.137  HOTA  38.857  DetA  36.265  AssA  41.908  LocA  84.768  IDSW   235  FP   2282  FN  40125  kare/sn    153
yalnız yüksek tau 0.6  MOTA  35.953  IDF1  47.744  HOTA  40.486  DetA  32.455  AssA  50.656  LocA  85.590  IDSW   129  FP   1506  FN  44135  kare/sn   1051
BYTE tau 0.6           MOTA  42.290  IDF1  52.974  HOTA  44.925  DetA  40.431  AssA  50.251  LocA  82.716  IDSW   139  FP   6041  FN  35061  kare/sn    659
DeepSORT tarzı tau 0.6 MOTA  35.912  IDF1  43.278  HOTA  37.900  DetA  32.309  AssA  44.661  LocA  85.630  IDSW   168  FP   1412  FN  44219  kare/sn    177
yalnız yüksek tau 0.7  MOTA  29.049  IDF1  39.725  HOTA  35.052  DetA  26.409  AssA  46.643  LocA  86.370  IDSW    92  FP   1002  FN  49610  kare/sn   1221
BYTE tau 0.7           MOTA  37.243  IDF1  49.637  HOTA  42.572  DetA  35.906  AssA  50.734  LocA  83.343  IDSW   106  FP   5188  FN  39554  kare/sn    902
DeepSORT tarzı tau 0.7 MOTA  28.847  IDF1  35.933  HOTA  33.103  DetA  26.145  AssA  42.068  LocA  86.385  IDSW   137  FP    955  FN  49756  kare/sn    236
yalnız yüksek tau 0.8  MOTA  16.337  IDF1  25.083  HOTA  25.439  DetA  15.395  AssA  42.148  LocA  87.368  IDSW    77  FP    621  FN  59090  kare/sn   1799
BYTE tau 0.8           MOTA  28.304  IDF1  40.069  HOTA  36.531  DetA  28.601  AssA  46.901  LocA  83.807  IDSW    78  FP   4529  FN  46629  kare/sn    939
DeepSORT tarzı tau 0.8 MOTA  16.106  IDF1  22.834  HOTA  23.601  DetA  15.018  AssA  37.248  LocA  87.160  IDSW   114  FP    613  FN  59226  kare/sn    456
şekiller: 0032_esik_tarama.png, 0032_kademe_belirsizlik.png
toplam süre 501 sn
```

![Yüksek eşik tau'ya göre MOTA, IDF1 ve HOTA: yalnız yüksek, BYTE ve DeepSORT tarzı](gorsel/k5-sek-04.png)

*Şekil 4. Tespit eşiğine duyarlılık (ByteTrack Şekil 3'ün karşılığı). *τ* ≥ 0,4 için BYTE her üç ölçütte yalnız yüksek çekirdeğin üstünde ve eşik büyüdükçe fark açılır; *τ* ≤ 0,3'te BYTE MOTA ve IDF1'de geride, çünkü [0,1; *τ*) aralığı küçük ve FP artıyor. DeepSORT tarzı MOTA'da yalnız yüksek çekirdekle neredeyse aynı (aynı tespitler), IDF1 ve HOTA'da her eşikte altında.*

- ***τ* = 0,6 (makalenin değeri).** BYTE ile yalnız yüksek arasında MOTA +6,3, IDF1 +5,2, HOTA +4,4. *τ* = 0,8'de MOTA 28,3 ve 16,3.
- **Her yöntem kendi en iyi eşiğinde.** Yalnız yüksek: MOTA 44,5 (*τ* = 0,3), IDF1 54,6 (0,2), HOTA 45,7 (0,2). BYTE: MOTA 44,7 (0,4), IDF1 56,0 (0,5), HOTA 46,7 (0,4-0,5). Fark: MOTA +0,2, IDF1 +1,4, HOTA +1,0. Yani makalenin büyük kazancı, yalnız yüksek çekirdeği yüksek bir eşiğe zorladığı noktada görünür; her ikisi de ayarlanırsa fark küçüktür. BYTE'ın değeri eşik duyarlılığını azaltmasıdır: *τ* 0,4-0,6 aralığında MOTA 42,3-44,7 arasında kalır, yalnız yüksek çekirdekte 36,0-43,2.
- **DeepSORT tarzı ile yalnız yüksek çekirdek.** *τ* = 0,5 için IDSW 235 ve 145, IDF1 44,1 ve 51,7. Yani IoU ile eşleyen, *A*ₘₐₓ = 30 kayıp izli ve *n*ᵢₙᵢₜ = 2 olan çekirdek, bu tespitlerde Mahalanobis kapılı, kademeli, görünümlü eşlemeden iyi. Sebebini ayırmadık (Mahalanobis kapısı hareket sapmalarında dar kalabilir; *n*ᵢₙᵢₜ = 3; zayıf ReID). Sonuç: bu sahnelerde ve bu ReID ile DeepSORT'un karmaşıklığı karşılığını vermedi.

### Sık yapılan hatalar

**Hata 1: Takipçileri farklı tespit eşikleriyle kıyaslamak.** Belirti: ByteTrack, SORT'a göre büyük kazanç gösteriyor. Neden: SORT 0,5, ByteTrack 0,6 ve 0,1 ile koşuldu; her yöntem farklı bir noktada ölçüldü. Bu derste *τ* = 0,6'da HOTA farkı +4,4, her yöntem kendi en iyi eşiğinde +1,0 çıktı. Düzeltme: eşik taraması çiz (Şekil 4), karşılaştırmayı aynı eşikte ve her yöntemin en iyisinde ayrı ayrı ver.

**Hata 2: Mahalanobis kapısında yanlış serbestlik derecesi.** Belirti: gerçek eşleşmeler kapıdan geçmiyor ya da çok fazla yanlış eşleşme geçiyor. Neden: eşik ölçüm boyutuna bağlıdır (4 ölçüm için 9,4877; yalnız merkez (*u*, *v*) için 5,99; durum boyutu 8 için 15,51); kapıyı durum boyutuyla ya da ölçüm sayısından bağımsız seçmek kapıyı anlamsız kılar. Düzeltme: *χ*² kuantilini ölçüm boyutuyla hesapla ve örnekten sına (0,9497 kapsama).

**Hata 3: Görünüm eşiğini çift uzaklığından seçip galeri minimumuna uygulamak.** Belirti: görünüm kapısı yanlış kişilere izin veriyor, IDSW yüksek. Neden: *t*⁽²⁾ tek çiftin uzaklığından kalibre edildi (0,18); *d*⁽²⁾ ise galerinin en küçük uzaklığıdır ve ekstrem değer uzaklığı küçültür. *t*⁽²⁾ = 0,10 bu derste IDSW'yi 235'ten 173'e indirdi. Düzeltme: eşiği aynı galeri kuralıyla (en küçük uzaklık) ve ayrı bir doğrulama dizisinde seç.

**Hata 4: Eşleme kademesini her durumda kazanç saymak.** Belirti: kademe eklendi, kimlik değişimi azalmadı, hatta arttı. Neden: kademenin gerekçesi Mahalanobis'in büyük belirsizliği tercih etmesidir; maliyet görünüm uzaklığıysa bu sorun zaten yoktur. Bu derste yalnız hareket maliyetinde kademe IDSW'yi 386 → 247 düşürdü; görünüm maliyetinde kademesiz 214, kademeli 235. Düzeltme: kademeyi ablasyonla sına; her ikisini de kendi maliyetinle koş.

**Hata 5: Düşük skorlu kutuların kesinliğini ölçmeden "bedava kazanç" saymak.** Belirti: MOTA artıyor, ama FP kat kat büyüyor. Neden: düşük skorlu kutuların yalnız 0,442'si doğru; iz süzgeci bunu 0,639'a çıkarıyor, ama yüksek skorlu kutuların 0,942'sine uzak. Bu derste ikinci aşama FN'yi 9074 düşürürken FP'yi 4535 artırdı. Düzeltme: FP ve FN'yi ayrı raporla; uygulamada hangi hata ağırsa ona göre düşük sınırı ve yeni iz eşiğini seç; düşük skorlu kutudan yeni iz açma.

**Hata 6: ReID ağını takip dizisinin kimlikleriyle eğitmek.** Belirti: DeepSORT görünüm kapısı çok başarılı görünüyor. Neden: ağ takip dizisindeki kişileri ezberlemiş; gerçek kullanımda bu kişiler yok. Bu derste ReID yalnız 05, 10, 11, 13'ten öğrendi; 02, 04, 09 hiç görülmedi. Düzeltme: takip dizilerini ve kimliklerini ReID eğitiminden tamamen ayır (Ders 0031, Hata 2).

**Hata 7: Hız karşılaştırmasında öznitelik çıkarmayı saymamak.** Belirti: "DeepSORT, ByteTrack'ten yalnız 3,5 kat yavaş" sonucu (1005/290). Neden: izci süresi (290 kare/sn) ağı içermez; ağ kare başına 31 kırpıntıda yaklaşık 15,6 ms ister ve izciden 4-5 kat daha pahalıdır (kırpıntı başına 0,5 ms ve kare başına ∼3,4 ms izci). Düzeltme: uçtan uca kare süresini (tespit + öznitelik + izci) ve GPU belleğini birlikte ölç; ByteTrack tespit dışında hiçbir şey eklemez.

**Hata 8: Test dizisindeki taramayı ayar saymak.** Belirti: "*t*⁽²⁾ = 0,10 en iyi, onu seç". Neden: tarama üç test dizisinde yapıldı ve seçilen değer o dizilere uyar; bağımsız bir doğrulama dizisi yok. Düzeltme: eşikleri ayrı bir doğrulama dizisinde seç, test dizisinde yalnız bir kez ölç (Ders 0034'ün projesi bunu böyle kurar).

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** DeepSORT ölçüm uzayında bir iz için *S* = diag(25; 25; 10⁻⁴; 25) ve tespitle iz tahmini arasındaki fark (10; 5; 0,005; 0) olsun. *d*⁽¹⁾ ve kapı kararı nedir? (Kapı: *χ*₄²'ün %95 kuantili 9,4877.)

a) *d*⁽¹⁾ = 5,00; kapı içinde

b) *d*⁽¹⁾ = 5,25; kapı içinde

c) *d*⁽¹⁾ = 25,00; kapı dışında

d) *d*⁽¹⁾ = 5,25; kapı dışında

**Soru 2.** Tek boyutlu sabit hız Kalman modelinde *p* = 4, *v* = 1, *q* = 0,25, *w* = 0,01 (konum ve hız başlangıç varyansı, konum ve hız süreç gürültüsü). Hiç güncelleme yapılmadan 3 tahmin adımından sonra konum varyansı kaçtır?

a) 7,00

b) 13,75

c) 13,80

d) 26,05

**Soru 3.** ByteTrack, *τ* = 0,6, düşük sınır 0,1, IoU eşiği 0,2. İki iz *T*₁, *T*₂; tespitler: *D*₁ (skor 0,7; IoU: *T*₁ ile 0,5, *T*₂ ile 0), *D*₂ (0,3; *T*₁ ile 0, *T*₂ ile 0,4), *D*₃ (0,08; *T*₂ ile 0,9), *D*₄ (0,45; *T*₁ ile 0,6, *T*₂ ile 0). Hangi eşleşmeler olur?

a) *T*₁-*D*₁ (1. aşama), *T*₂-*D*₂ (2. aşama); *D*₃ ve *D*₄ kullanılmaz

b) *T*₁-*D*₁, *T*₂-*D*₃; *D*₃'ün IoU'su en büyük olduğu için

c) *T*₁-*D*₄, *T*₂-*D*₂; *D*₁ yeni iz olur

d) *T*₁-*D*₁; *T*₂ kaybolur çünkü düşük skorlu kutular kullanılmaz

**Soru 4.** DeepSORT'ta *λ* = 0 seçilirse (makalenin kamera hareketli sahnelerde yaptığı seçim) Mahalanobis uzaklığının rolü ne olur?

a) Hiçbir rolü kalmaz; maliyet yalnız kosinüs uzaklığıdır ve kapı da kaldırılır

b) Maliyet yalnız Mahalanobis olur, kosinüs yalnız kapıda kalır

c) Yalnız onaysız izlerde kullanılır

d) Maliyete girmez ama kapı olarak kalır: imkânsız eşleşmeleri eler

**Soru 5.** ByteTrack makalesi ikinci aşamada neden yalnız IoU kullanır, ReID özniteliğini kullanmaz?

a) ReID özniteliği IoU'dan daha yavaş hesaplanır

b) Düşük skorlu kutuların boyutu ReID ağı için çok küçüktür

c) Düşük skorlu kutular genellikle ağır örtülme ya da hareket bulanıklığı içerir; görünüm özniteliği güvenilmezdir

d) Macar algoritması yalnız IoU maliyetiyle çalışır

### Kendin yap

1. **DeepSORT maliyeti ve *λ* eşiği.** Ölçüm *z* = (50; 80; 0,5; 60). İz 1: *y*₁ = (44; 80; 0,5; 60), *S*₁ = diag(9; 9; 10⁻⁴; 9). İz 2: *y*₂ = (50; 95; 0,5; 60), *S*₂ = diag(100; 100; 4×10⁻⁴; 100). Tespit görünümü *r* = (0,28; 0,96); iz 1 galerisi {(0,6; 0,8), (1; 0)}, iz 2 galerisi {(0,96; 0,28), (0,8; 0,6)}. *t*⁽²⁾ = 0,25. *d*⁽¹⁾, *d*⁽²⁾, kapıları ve *λ* = 0 ile *λ* = 0,2 için kazanan izi bul; kazananın değiştiği *λ*\* değerini hesapla. **Cevap:**  *d*⁽¹⁾(1) = 6²/9 = 4; *d*⁽¹⁾(2) = 15²/100 = 2,25; ikisi de ≤ 9,4877. Kosinüsler: iz 1: 0,6·0,28 + 0,8·0,96 = 0,936 ve 0,28; *d*⁽²⁾(1) = 1 − 0,936 = 0,064. İz 2: 0,96·0,28 + 0,28·0,96 = 0,5376 ve 0,8·0,28 + 0,6·0,96 = 0,8; *d*⁽²⁾(2) = 0,2. İkisi de *t*⁽²⁾ = 0,25 içinde; *b* = (1, 1). *λ* = 0: *c*₁ = 0,064, *c*₂ = 0,2 ⇒ iz 1. *λ* = 0,2: *c*₁ = 0,2·4 + 0,8·0,064 = 0,8512; *c*₂ = 0,2·2,25 + 0,8·0,2 = 0,61 ⇒ iz 2. Eşitlik: 4*λ* + 0,064(1 − *λ*) = 2,25*λ* + 0,2(1 − *λ*) ⇒ *λ*(4 − 2,25 + 0,136) = 0,136 ⇒ *λ*\* = 0,136/1,886 = 0,0721. *λ* bu değerin üstüne çıkınca daha belirsiz (ama görünümü kötü) iz kazanır: aynı ölçek sorunu.
2. **ByteTrack bir karede.** *τ* = 0,6, düşük sınır 0,1, IoU eşiği 0,2. İzler: *T*₁ = (0, 0, 10, 20), *T*₂ = (30, 0, 40, 20). Tespitler: *D*₁ = (1, 0, 11, 20) skor 0,9; *D*₂ = (33, 0, 43, 20) skor 0,35; *D*₃ = (60, 0, 70, 20) skor 0,7; *D*₄ = (31, 0, 41, 20) skor 0,05. Bütün IoU'ları, eşleşmeleri ve yeni izleri bul. Aynı kareyi yalnız skor ≥ 0,5 kutularla (SORT mantığı) yapsan ne değişir? **Cevap:**  Yükseklik 20, genişlik 10: alan 200. *T*₁-*D*₁: kesişim 9×20 = 180; birleşim 400 − 180 = 220; IoU = 0,8182. *T*₂-*D*₂: kesişim 7×20 = 140; birleşim 260; 0,5385. *T*₂-*D*₄: kesişim 9×20 = 180; 0,8182 (ama *D*₄'ün skoru `0,05 < 0,1`: kullanılmaz). *D*₃ iki izle de örtüşmez (0). Yüksek: *D*₁ (0,9), *D*₃ (0,7). Düşük: *D*₂. Atılan: *D*₄. 1. aşama: *T*₁-*D*₁ (0,8182). *T*₂ kalır; *D*₃ eşleşmez. 2. aşama: *T*₂-*D*₂ (0,5385 ≥ 0,2). *D*₃ ≥ 0,6: yeni iz. SORT mantığıyla (yalnız *D*₁, *D*₃): *T*₂ o karede güncellenmez, *a* = 1 olur; sonraki karede yine yüksek kutu yoksa silinme yaklaşır (*A*ₘₐₓ küçükse). Güncelleme olmadığı için Kalman tahmini kendi hızını sürdürür; gerçek nesne yavaşlamışsa tahmin kayar ve sonraki karede IoU eşiğin altına düşebilir.
3. **Örtülme ve kapı.** Tek boyutlu sabit hız modelinde *p* = 1, *v* = 0,25, *q* = 0,04, *w* = 0,0025, ölçüm gürültüsü *r* = 1 (*S*ₙ = *P*ₙ + *r*). Tespit tahminden Δ = 6 piksel uzakta. *n* = 1, 2, 3, 4 için *S*ₙ ve *d*² = Δ²/*S*ₙ bul. Tek boyutlu ölçümde kapı *χ*₁²'in %95 kuantili 3,84'tür; hangi *n*'de tespit kapıya girer? Bunun DeepSORT'ta kademe ihtiyacıyla ilişkisini yaz. **Cevap:**  *P*ₙ = 1 + 0,25*n*² + 0,04*n* + 0,0025 (*n* − 1)*n*(2*n* − 1)/6. *n* = 1: 1 + 0,25 + 0,04 + 0 = 1,29, *S*₁ = 2,29, *d*² = 36/2,29 = 15,72. *n* = 2: 1 + 1 + 0,08 + 0,0025 = 2,0825, *S*₂ = 3,0825, *d*² = 11,68. *n* = 3: 1 + 2,25 + 0,12 + 0,0125 = 3,3825, *S*₃ = 4,3825, *d*² = 8,21. *n* = 4: 1 + 4 + 0,16 + 0,035 = 5,195, *S*₄ = 6,195, *d*² = 5,81. Tek boyutlu kapı *χ*₁²'in %95 kuantili 3,84'tür; *n* = 1-4'te *d*² bunun üstündedir, tespit kapı dışındadır. Devam: *n* = 5: *P*₅ = 1 + 6,25 + 0,2 + 0,0025·(4·5·9)/6 = 7,525, *S*₅ = 8,525, *d*² = 4,22 (hâlâ dışında). *n* = 6: *P*₆ = 1 + 9 + 0,24 + 0,0025·(5·6·11)/6 = 10,3775, *S*₆ = 11,3775, *d*² = 3,16 ≤ 3,84: tespit *n* = 6'da kapıya girer. Aynı Δ için *d*² örtülme uzadıkça düşer ve sonunda kapı içine girer; yaşlı iz, genç bir izle aynı tespite rekabet ederse (genç izin *S*'i küçük olduğundan *d*²'si daha büyüktür) Mahalanobis'e göre kazanabilir. Kademe bunu engeller: yaşlı izler yalnız genç izler tespitleri aldıktan sonra yarışır.

## Konu 6: BoT-SORT ve OC-SORT

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 0028 ve 0032).** Kalman filtresinde gözlem gelmeyen karelerde *P* nasıl değişir? Konum belirsizliği örtülü kare sayısıyla hangi hızla büyür?

**Soru 2 (Ders 0032).** ByteTrack iki aşamada neyi eşler ve düşük skorlu bir kutu neden tek başına iz açamaz?

**Soru 3.** Soru 3 (Aşama 4, Ders 0021 ve 0012): İki kare arasındaki arka plan hareketini seyrek optik akışla nasıl ölçersin? Hareketli insanların köşe noktaları neden sorundur?

### Neden gerekli

Ders 0032'deki ByteTrack, Kalman ile her izin yeni konumunu tahmin eder ve tahmin kutularını IoU ile tespit kutularına eşler. Bu döngü iki varsayıma yaslanır. İkisi de gerçek videoda bozulur.

- **"Dünya durağandır; yalnız nesne hareket eder."** Kamera kayarsa ya da dönerse bütün sahne kayar ve Kalman bunu bilmez. MOT17-13'te (araçtan çekilmiş) kamera kareden kareye ortalama 12,6 piksel, en çok 53,7 piksel kayıyor (bölüm 2). Bir önceki karedeki GT kutusunu aynı nesnenin bir sonraki karedeki GT kutusuyla karşılaştırınca ortalama IoU yalnız 0,7075 çıkar; kamera hareketi hesaba katılırsa 0,8704. Saf kayma hesabı: 40×100 kutu bir karede 30 piksel kayarsa IoU 0,1429 olur ve eşik 0,2 iz-tespit çiftini reddeder (Elle örnek A). Kimlik koparken nesne yerinde durmuştur; kopan Kalman değil, onun dünya varsayımıdır.
- **"Nesne doğrusal gider; gözlem yokken de gitmeye devam eder."** Örtülme sırasında iz kendi tahminini gözlem yerine koyar. Nesne örtülme başında durduysa ya da yön değiştirdiyse hata gürültü gibi değil, *yanlılık* gibi büyür: hız 3 piksel/kare iken 10 karelik örtülmede tahmin 29,9 piksel, 30 karede 89,9 piksel şaşar (bölüm 5); 50 piksel genişliğindeki bir kutu için 89,9 piksel IoU'nun sıfır olması demektir; 29,9 piksel bile IoU'yu 0,25'e indirir (20,1/79,9). ByteTrack'in düşük skorlu kutuları tutan ikinci aşaması bunu çözmez: iz tahmini yanlış yerdedir.

BoT-SORT (Aharon ve ark., 2206.14651) birinci varsayımı onarır: kamera hareketini ölç, Kalman durumuna uygula. OC-SORT (Cao ve ark., 2203.14360) ikinciyi onarır: filtre, gözlem yokken kendi tahminini sahte gözlem saymasın; yeniden görülünce gerçek gözleme dönsün. İki yöntem birbirinin yerine geçmez; çözdükleri sorunlar ayrıdır ve birlikte de kullanılabilir. Bu derste ikisini sıfırdan yazıp aynı tespitler üzerinde ölçeceğiz ve her bileşenin ne kadarının ölçümde göründüğünü ayrı ayrı bulacağız. Kimi bileşen gösterilen amaç için çalışacak, kimi çalışmayacak.

**Veri ve yöntem üzerine açık notlar.**

- **Tespitler Ders 0032'deki gibi YOLO11n'den alınır** (`imgsz = 1280`, conf ≥ 0,1, yalnız yaya). Yedi MOT17 eğitim dizisi, 5316 kare. Statik kamera: 02, 04, 09 (Ders 0032'nin üç dizisi; ByteTrack temel çizgisi onun çıktısıyla birebir tutar: HOTA 44,925, IDF1 52,974, IDSW 139). Hareketli kamera: 05, 10, 11, 13. Dizi sayısı az ve tek tohum: küçük farklar (bir puandan az HOTA, birkaç yüz kimlik değişiminden onlarcası) okunmaz.
- **BoT-SORT burada ReID'sizdir** (Ultralytics'in `with_reid: False` varsayılanı gibi). IoU-ReID birleşimi (denklem 12-13) yalnız elle örnekte ve oyuncak matrislerle doğrulanır; gerçek ReID öznitelikleriyle MOT17'de ölçülmedi. Makalenin BoT-SORT-ReID satırı bu derste yoktur.
- **Kamera hareketi benzerlik modelidir** (`cv2.estimateAffinePartial2D`: dönme, tek ölçek, öteleme; 4 serbestlik). Makale "afin matris *A* ∈ ℝ²ˣ³" der. ECC için Öklid modeli (ölçek yok) kullanıldı.
- **OC-SORT bizim yazımızdır; resmî koddan üç sapma:** çıktı için toplam isabet ≥ 3 aranır (resmî kod ardışık isabet sayar); çıktı kutusu Kalman sonsalıdır (resmî kod gözlem kutusunu verir); OCM maliyeti makale denklem 8'in düz biçimidir (resmî kod ek ölçekleme yapar). OC-SORT, SORT gibi yalnız *τ* = 0,5 üstü kutuları kullanır; ByteTrack ve BoT-SORT düşük skorlu kutuları da kullanır. Bu eşit zemin değildir; bölüm 11 eşik taramasını verir.
- **DanceTrack verisi bu makinede yok.** Doğrusal olmayan hareketi sentetik bir sahnede (bölüm 8) ölçüyoruz; makale rakamları makaleden alınmıştır ve başka bir dedektörle (YOLOX) elde edilmiştir.
- **Ablasyonlar test dizilerinde koşulur ve ayar değildir.** Ayrı bir doğrulama dizisi yoktur; varsayılan değerler makaledendir, taramalar duyarlılığı gösterir (Ders 0034'ün projesi ayarı doğrulama dizisinde yapar). `supervision` bu makinede kurulu değildir ve denenmedi; Ultralytics yapılandırmaları kurulu paketten okundu.

### Sezgi

İki yöntem iki ayrı varsayımı onarır. Her ikisi de ByteTrack ya da SORT gibi "tahmin et, eşle, güncelle" döngüsünün içini değiştirir; döngünün kendisini değiştirmez.

**BoT-SORT: dünya kıpırdıyorsa tahmin kutusunu da kıpırdat.** Kalman filtresi "nesne bir önceki karede neredeydiyse, hızıyla bir adım ileridedir" der. Kamera döndüyse ya da kaydıysa bütün sahne kayar; filtre bunu bilmez. İzin tahmin kutusu, nesnenin gerçekte durduğu yerin yüzlerce piksel dışında kalabilir ve IoU sıfıra düşer. Çözüm: iki kare arasındaki arka plan hareketini ölç (küresel bir dönüşüm), sonra bu dönüşümü Kalman durumuna ve kovaryansına uygula. Nesnenin kendi hareketi filtrede kalır; kameranın hareketi filtrenin dışına alınır.

![BoT-SORT akışı: önceki ve şimdiki kare gri ve küçültülür; tespit kutuları maskelenerek özellik noktaları seçilir; Lucas-Kanade akışı noktaları takip eder; RANSAC ile benzerlik dönüşümü kestirilir; Kalman tahmini bu dönüşümle düzeltilir; düzeltilmiş tahminler ByteTrack'in iki aşamalı eşlemesine girer; eşleşen izler güncellenir](gorsel/k6-sek-01.png)

*Şekil 1. BoT-SORT (2206.14651, §3.2-3.3). Arka plan hareketi seyrek akışla kestirilir (nesne kutularının içi hariç) ve Kalman durumuna uygulanır; sonra ByteTrack gibi eşlenir. ReID istenirse yalnız birinci aşamanın maliyeti değişir.*

**OC-SORT: filtre kendi tahminine değil gözleme güvensin.** SORT, nesne görünmediği karelerde Kalman'ın kendi tahminini "gözlem yerine" koyar (sahte güncelleme) ve tahmin üzerine tahmin yürütür. Nesne doğrusal gitmiyorsa ya da hızı değiştiyse hata kare sayısıyla büyür. OC-SORT üç şey ekler.

- **ORU** (gözlem merkezli yeniden güncelleme): nesne yeniden görülünce filtreyi son gerçek gözleme geri sar ve iki gerçek gözlem arasına çizilen sanal bir yörünge boyunca yeniden yürüt. Filtre, boşlukta kendi uydurduğu yolu değil, iki gerçek noktayı bağlayan yolu "yaşamış" olur.
- **OCM** (gözlem merkezli momentum): eşleme maliyetine hareket yönünün tutarlılığını ekle. Yön, Kalman hızından değil, birkaç kare arayla alınmış gerçek gözlemlerden hesaplanır; arayı açmak yön gürültüsünü azaltır.
- **OCR** (gözlem merkezli kurtarma): eşleşmeyen izin Kalman tahminiyle değil son gözlem kutusuyla ikinci bir eşleme dene. Durup kalan ya da kısa örtülmüş nesneleri kurtarır.

![Sol: ORU. Nesne t1 anında gözlenir, örtülür ve t2 anında yeniden gözlenir. Sahte güncellemeyle sürdürülen Kalman tahmini eski hızla uzaklaşır; ORU iki gözlem arasına doğrusal bir sanal yörünge çizer ve filtreyi bu yörünge boyunca yeniden günceller. Sağ: OCM. İz gözlemlerinden iz yönü, geçmiş gözlemden yeni tespite giden niyet yönüyle karşılaştırılır; aynı yöndeki tespitin açı farkı sıfıra yakın, ters yöndeki büyüktür](gorsel/k6-sek-02.png)

*Şekil 2. OC-SORT (2203.14360, §4). Sol: ORU, örtülmede biriken hatayı iki gerçek gözlem arasındaki sanal yörüngeyle siler. Sağ: OCM, iz yönünü gerçek gözlemlerden hesaplar ve yeni tespitin yönüyle karşılaştırır; OCR eşleşmeyen izi son gözlem kutusuyla bir kez daha dener.*

### Matematik: adım adım

**Gösterim.** Kare *k*, iz *i*, tespit *j*. Kutu merkezi `(x_c, y_c)`, genişlik *w*, yükseklik *h*. `x̂_(k|k−1)`, `P_(k|k−1)`: tahmin; `x̂_(k|k)`, `P_(k|k)`: güncelleme sonrası. Kalman denklemleri Ders 0028'dedir (BoT-SORT Ek B, OC-SORT denklem 1 aynısını verir). "Denklem N" makale numarasıdır; BoT-SORT için 2206.14651, OC-SORT için 2203.14360.

#### 1. BoT-SORT: Kalman durumu (*x*, *y*, *w*, *h*) (§3.1, denklem 1-4)

SORT durumu (*u*, *v*, *s*, *r*, *u̇*, *v̇*, *ṡ*) (alan *s*, oran *r*); DeepSORT durumu (*u*, *v*, *γ*, *h*, …). BoT-SORT genişlik ve yüksekliği doğrudan izler:

![Formül: x_k = (x_c, y_c, w, h, \dot x_c, \dot y_c, \dot w, \dot h)^\top, \qquad z_k = (z_{x_c}, z_{y_c}, z_w, z_h)^\top, \qquad H = [\,I_4 \;\; 0\,].](gorsel/k6-form-01.png)

Neden oran değil *w*? Ölçülen şey kutunun kenarlarıdır. *γ* = *w*/*h* durumuna girerse ölçüm gürültüsü doğrusal olmayan biçimde taşınır: *δγ* ≈ *δw*/*h* − *w* *δh*/*h*². *w* ve *h* doğrudan izlenince *H* saf bir seçme matrisi kalır ve iki gürültü bağımsız kalır. Makale iyileşmenin nedenini kesin bilmediğini açıkça yazar (Şekil 3: genişlik nesneye daha iyi oturuyor); biz de gerekçeyi bir sezgi olarak veriyoruz, kanıt olarak değil.

Gürültü matrisleri kutu boyutuyla ölçeklenir (denklem 3-4; DeepSORT'taki gibi *h* ile değil, her bileşen kendi boyutuyla):

![Formül: Q_k = \mathrm{diag}\big((\sigma_p \hat w)^2, (\sigma_p \hat h)^2, (\sigma_p \hat w)^2, (\sigma_p \hat h)^2, (\sigma_v \hat w)^2, (\sigma_v \hat h)^2, (\sigma_v \hat w)^2, (\sigma_v \hat h)^2\big), \quad R_k = \mathrm{diag}\big((\sigma_m \hat w)^2, (\sigma_m \hat h)^2, (\sigma_m \hat w)^2, (\sigma_m \hat h)^2\big)](gorsel/k6-form-02.png)

*σ*ₚ = 0,05, *σ*ᵥ = 0,00625, *σ*ₘ = 0,05 (makale, 30 FPS için). *Q*ₖ önceki sonsal `ŵ_(k−1|k−1)`, *R*ₖ tahmin `ŵ_(k|k−1)` ile kurulur. Sayısal anlam: 50 piksel genişliğindeki bir kutuda ölçüm std'si 0,05·50 = 2,5 piksel; hız süreç gürültüsü 0,00625·50 ≈ 0,31 piksel/kare. Kayıp izde genişlik ve yükseklik hızı sıfırlanır (makale: uzun tahminlerde kutu şekli bozulmasın; kodda `IzBot.tahmin_et`).

#### 2. Kamera hareketi telafisi (§3.2, denklem 5-9)

**2a. Model.** Arka plandaki sabit bir nokta iki kare arasında *p*ₖ = *Mp*ₖ₋₁ + *T* dönüşümüyle taşınır. Makale OpenCV'nin video stabilizasyon yöntemini izler ve *A* = [*M* | *T*] ∈ ℝ²ˣ³ (denklem 5) kestirir. Biz OpenCV'nin kısmi afin (benzerlik) çözücüsünü kullanırız: `M = [a −b; b a]`, yani dönme, tek bir ölçek ve öteleme; 4 serbestlik derecesi. Kamera dönmesi, yakınlaşma ve kayma bu modele sığar; perspektif sığmaz (Aşama 4, Ders 0012'deki homografi bunu da taşırdı, ama düzlem varsayar).

**2b. En küçük kareler.** Eşleşmiş noktalar *p*ᵢ → *p*′ᵢ. Amaç Σᵢ ‖*p*′ᵢ − (*Mp*ᵢ + *T*)‖² en küçük olsun. Ağırlık merkezlerini *c* = *p̄*, *c*′ = *p̄*′ alıp *p̃* = *p* − *c*, *p̃*′ = *p*′ − *c*′ yazarsak *T* = *c*′ − *Mc* ve

![Formül: J(a, b) = \sum_i \big(\tilde x'_i - a\tilde x_i + b\tilde y_i\big)^2 + \big(\tilde y'_i - b\tilde x_i - a\tilde y_i\big)^2 .](gorsel/k6-form-03.png)

∂*J*/∂*a* = 0: Σᵢ[*x̃*ᵢ*x̃*′ᵢ + *ỹ*ᵢ*ỹ*′ᵢ − *a*(*x̃*ᵢ² + *ỹ*ᵢ²)] = 0 (çapraz terimler ±*b* *x̃*ᵢ*ỹ*ᵢ birbirini götürür). ∂*J*/∂*b* = 0: Σᵢ[*ỹ*ᵢ*x̃*′ᵢ − *x̃*ᵢ*ỹ*′ᵢ] + *b* Σᵢ(*x̃*ᵢ² + *ỹ*ᵢ²) = 0. Kapalı çözüm:

![Formül: a = \frac{\sum_i (\tilde x_i \tilde x'_i + \tilde y_i \tilde y'_i)}{\sum_i (\tilde x_i^2 + \tilde y_i^2)}, \qquad b = \frac{\sum_i (\tilde x_i \tilde y'_i - \tilde y_i \tilde x'_i)}{\sum_i (\tilde x_i^2 + \tilde y_i^2)}, \qquad T = c' - M c .](gorsel/k6-form-04.png)

Kodda `en_kucuk_kareler_benzerlik` aynı problemi `(a, b, t_x, t_y)` üzerinde doğrusal en küçük kareler olarak çözer (bölüm 1 çıktısı: 400 nokta, gürültü 0,3 piksel, en büyük hata 0,0056).

**2c. Aykırı değerler ve RANSAC.** Seçilen köşe noktalarının bir kısmı yürüyen insanların üstündedir; bunlar arka plan hareketini değil nesne hareketini taşır. En küçük kareler aykırı değere dayanıklı değildir: %30 aykırı değerde tek seferlik çözümün hatası 96,55 piksel çıktı (bölüm 1). RANSAC iki nokta çiftinden bir model kurar (iki çift = 4 denklem = 4 bilinmeyen), 3 pikselden az hatalı çiftleri iç nokta sayar, en çok iç noktalı modeli seçer ve onu yalnız iç noktalarla yeniden uydurur. Hiç aykırı değersiz bir örnek çekme olasılığı *p* için gereken deneme sayısı *N* = ln(1 − *p*)/ln(1 − *w*ˢ) (*w*: iç nokta oranı, *s* = 2): *w* = 0,7 ve *p* = 0,99 için *N* = 6,8, *w* = 0,5 için 16,0. Aynı %30 aykırı değerde RANSAC hatası 0,026 piksel (280/400 iç nokta). Ek önlem: önceki karedeki tespit kutularının içi maskelenir (Şekil 1), böylece özellik noktaları zaten çoğunlukla arka plandan gelir.

**2d. Kalman durumuna uygulama (denklem 6-8).** Durumun konum çifti `(x_c, y_c)` kare *k* − 1 koordinatlarındadır; kare *k* koordinatlarına *p* ↦ *Mp* + *T* götürür. Hız, iki konumun farkıdır; dönüşüm doğrusal olduğundan `Mp_a + T − (Mp_b + T) = M(p_a − p_b)`: hız yalnız *M* ile döner ve ölçeklenir, *T* görmez. (*w*, *h*) ve (*ẇ*, *ḣ*) çiftleri de *M* ile taşınır (makalenin seçimi; küçük dönmede *w*′ ≈ *s* *w*). Dört iki'li blok için

![Formül: \tilde M = \begin{bmatrix} M & & & \\ & M & & \\ & & M & \\ & & & M \end{bmatrix} \in \mathbb{R}^{8 \times 8}, \quad \tilde T = (a_{13}, a_{23}, 0, 0, 0, 0, 0, 0)^\top, \quad \hat x'_{k|k-1} = \tilde M \hat x_{k|k-1} + \tilde T, \quad P'_{k|k-1} = \tilde M P_{k|k-1} \tilde M^\top .](gorsel/k6-form-05.png)

Kovaryans kuralı, doğrusal dönüşümün Gauss'a etkisidir: Cov(*Ax* + *t*) = *A* Cov(*x*) *A*ᵀ (öteleme kovaryansı değiştirmez). Sonra güncelleme (denklem 9) *x̂*′ ve *P*′ ile olağan Kalman güncellemesidir. Makale, kamera kareye göre yavaş değişiyorsa hız düzeltmesinin atlanabileceğini söyler; biz hepsini uyguluyoruz ve "yalnız öteleme" ablasyonu ile ölçüyoruz.

**2e. ECC alternatifi.** ECC (enhanced correlation coefficient), iki görüntünün normalleştirilmiş korelasyon katsayısını dönüşüm parametreleri üzerinde en büyükler; bütün pikselleri kullanır, nokta seçmez. Öklid modelinde ölçek yoktur (dönme ve öteleme); kamera yakınlaşırsa model eksik kalır. Seyrek yöntem hızlıdır, doku az olduğunda nokta bulamayabilir; ECC dokunun azına dayanıklıdır ama yavaştır ve nesneleri maskelemez. İkisi de bölüm 11'de ölçülür.

#### 3. IoU-ReID birleşimi (§3.3, denklem 10-13)

Kayıtlı görünüm, eşleşen yüksek skorlu tespitin özniteliğiyle üstel hareketli ortalama (EMA) ile güncellenir: *e*ᵢᵏ = *αe*ᵢᵏ⁻¹ + (1 − *α*)*f*ᵢᵏ, *α* = 0,9 (denklem 10). Açarsak *f*ᵏ⁻ʲ kaydının ağırlığı (1 − *α*)*α*ʲ olur; son 10 karenin toplam ağırlığı 1 − 0,9¹⁰ = 0,6513. Düşük skorlu tespitlerin öznitelikleri güncellemeye girmez (kalabalık ve bulanık kutular kaydı bozar).

Yaygın birleşim ağırlıklı toplamdır: *C* = *λA*ₐ + (1 − *λ*)*A*ₘ, *λ* = 0,98 (denklem 11). İki ölçeğin birimi farklıdır; hareket maliyeti uzak bir çifti yalnız 0,02 ağırlıkla cezalandırır. Makalenin önerisi (denklem 12-13):

![Formül: \hat d^{\,cos}_{i,j} = \begin{cases} 0{,}5\, d^{\,cos}_{i,j}, & d^{\,cos}_{i,j} \lt \theta_{emb} \;\wedge\; d^{\,iou}_{i,j} \lt \theta_{iou} \\ 1, & \text{aksi halde} \end{cases}, \qquad C_{i,j} = \min\{d^{\,iou}_{i,j},\; \hat d^{\,cos}_{i,j}\}](gorsel/k6-form-06.png)

*θ*ᵢₒᵤ = 0,5, `θ_emb = 0,25`. Dört özellik çıkar:

1. *C* ≤ *d*ⁱᵒᵘ: ReID maliyeti yalnız düşürebilir, artıramaz.
2. ReID yoksa (*d*ᶜᵒˢ tanımsız ya da `≥ θ_emb`) *d̂*ᶜᵒˢ = 1 ve *C* = *d*ⁱᵒᵘ: BoT-SORT, ByteTrack'in IoU maliyetine iner. Bu yüzden ReID'siz BoT-SORT = ByteTrack iskeleti + (*x*, *y*, *w*, *h*) Kalman + kamera telafisi.
3. Uzak çift (*d*ⁱᵒᵘ ≥ 0,5) görünüm ne kadar benzerse benzesin indirilemez: aynı kıyafetli ama başka yerdeki kişi eşleşemez.
4. Yakın ve benzer çift (`d^(iou) < 0,5`, `d^(cos) < 0,25`): `C ≤ 0,5 d^(cos) < 0,125`; kesin tercih edilir.

Hungarian bu *C* ile birinci aşamada çözülür (Ders 0018); benzerlik 0,2'den küçükse (*C* > 0,8) eşleşme reddedilir. Ultralytics `botsort.yaml` dosyasında `with_reid: False` varsayılandır; `match_thresh: 0.8` bu 0,2 benzerlik kapısına karşılık gelir.

#### 4. OC-SORT: sahte güncelleme ve üç sınırlama (§3.1-3.2)

SORT sabit hızlı Kalman kullanır (Ders 0028-0029): *u*ₜ₊₁ = *u*ₜ + *u̇*ₜΔ*t*. Gözlem yoksa güncelleme yapılamaz ve önsel sonsal sayılır (denklem 3, "sahte güncelleme"): `x̂_(t|t) = x̂_(t|t−1)`, `P_(t|t) = P_(t|t−1)`. OC-SORT buna "tahmin merkezli" der ve üç sorunu sayar.

**(a) Durum gürültüsüne duyarlılık.** Hız, iki gürültülü konumun farkıdır: `u̇ = (u_(t+Δt) − u_t)/Δt`. Konumlar bağımsız *N*(*μ*, *σ*²) ise Var(*u̇*) = 2*σ*²/Δ*t*² (denklem 4). Δ*t* = 1 olan video hızı gürültüyü en çok büyütür. MOT17 eğitim verisinde ortalama yer değiştirme genişlikte 1,93, yükseklikte 0,65 pikseldir (makale); bir piksellik kayma hız kestirimini kendi büyüklüğüne yaklaştırır.

**(b) Zamansal hata büyümesi.** *T* kare gözlemsiz konum `u_(t+T) = u_t + Tu̇_t` olur (denklem 5). Makale hata std'sini √2 *Tσ* alır. Kendi hesabımız: hız *u*ₜ − *u*ₜ₋₁ ise *u*ₜ + *T*(*u*ₜ − *u*ₜ₋₁) = (1 + *T*) *u*ₜ − *T* *u*ₜ₋₁ ve bağımsız gürültüyle Var = ((1 + *T*)² + *T*²)*σ*². Büyük *T*'de makalenin √2 *Tσ* değerine yaklaşır. Bölüm 5 çıktısı: *σ* = 1, *T* = 10 için Monte Carlo 14,84, formül 14,87, makale 14,14. Gerçek Kalman filtresi hız için yalnız son iki gözleme değil geçmişe dayanır; Ders 0029'un durumuyla 20 gözlemden sonra *T* = 30 kare gözlemsiz konum hatası yalnız 2,72 piksel std çıktı. Yani doğrusal harekette gürültü değil, *yanlılık* kırıcıdır: nesne örtülme başında durursa hız 3 piksel/kare iken tahmin hatası 3*T* olur (*T* = 10 için 29,9, *T* = 30 için 89,9 piksel; kutu genişliği 50). ORU'nun hedefi bu yanlılıktır.

**(c) Tahmin merkezlilik.** Gözlem, tahminden daha doğru bir kaynaktır: dedektör gürültüsü her karede bağımsız *σ*′ iken, tahmin hatası Markov zinciri boyunca birikir. Bu yüzden OC-SORT sahte güncellemeyi kullanmaz; yeniden görülünce gerçek gözleme geri döner.

#### 5. ORU: gözlem merkezli yeniden güncelleme (§4.1, denklem 6-7)

İz *t*₁'de son kez gözlendi (`z_(t_1)`), *t*₂'de yeniden eşleşti (`z_(t_2)`). Boşluktaki kareler için sanal gözlem (denklem 6); sabit hız varsayımıyla (makale, §5.1) doğrusal ara değerleme:

![Formül: \tilde z_t = z_{t_1} + \frac{t - t_1}{t_2 - t_1}\,(z_{t_2} - z_{t_1}), \qquad t_1 \lt t \lt t_2 .](gorsel/k6-form-07.png)

Algoritma: (1) filtreyi *t*₁'deki sonsal durumuna geri sar (`x̂_(t_1|t_1)`, `P_(t_1|t_1)` her gerçek güncellemede saklanır). (2) *t* = *t*₁ + 1, …, *t*₂ − 1 için önce tahmin, sonra *z̃*ₜ ile güncelleme (denklem 7: `K_t = P_(t|t−1) H^T (HP_(t|t−1) H^T + R_t)^(−1)`, `x̂_(t|t) = x̂_(t|t−1) + K_t (z̃_t − Hx̂_(t|t−1))`, `P_(t|t) = (I − K_t H)P_(t|t−1)`). (3) *t*₂ için olağan tahmin ve gerçek `z_(t_2)` ile güncelleme. Sanal gözlemler iki gerçek noktanın çizdiği doğru üstünde olduğundan filtre bu doğrunun eğimini hız olarak öğrenir ve kovaryans yeniden küçülür. Sahte güncellemede ise *P* boşluk boyunca büyür, yeniden görülünce büyük kazançla düzeltilir ve hız yalnız tek bir büyük yenilikten öğrenilir. Elle örnek C ve Monte Carlo bunu sayıyla gösterir. ORU yalnız izin yeniden etkinleşmesinde çalışır; maliyeti boşluk uzunluğuyla doğrusaldır. Sanal yörünge olarak ivmeli ya da regresyon seçenekleri makalede denendi ve sabit hızdan kötü çıktı (Tablo 6: MOT17-val HOTA 66,5 sabit hız; 63,1 GPR; 64,3 doğrusal regresyon; 66,2 sabit ivme).

#### 6. OCM: gözlem merkezli momentum (§4.2, denklem 8; Ek A)

*N* iz, *M* tespit. Maliyet (denklem 8):

![Formül: C(\hat X, Z) = C_{IoU}(\hat X, Z) + \lambda\, C_v(\mathcal{Z}, Z), \qquad C_{IoU} = -\mathrm{IoU}, \quad \lambda = 0{,}2 .](gorsel/k6-form-08.png)

*C*ᵥ iki yönün açı farkıdır: `θ_iz`, izin iki *gerçek* gözlemini bağlayan yön; `θ_(niyet)`, izin geçmiş bir gözleminden yeni tespite giden yön; `Δθ = |θ_iz − θ_(niyet)|` radyan. Makale Δ*t* = 3 kare arayla gözlem alır (§5.1); biz de öyle: önce *t* − 3, yoksa *t* − 2, yoksa *t* − 1 kare önceki gözlem. Açıyı arctan yerine `atan2` ile alırız (dört bölge) ve farkı [0, *π*] aralığına sararız (`aci_fark`); aksi halde 359° ile 1° arası 358° görünür.

**Neden gözlem, tahmin değil; neden Δ*t* büyük?** İki gözlem arası yer değiştirme *d* = (*v* Δ*t* cos *θ*, *v* Δ*t* sin *θ*); her uç noktaya bağımsız gürültü *N*(0, *σ*²*I*) eklenir; fark vektörünün gürültüsü √2 *σ* std'li. Yön `θ̂ = atan2(d_y + ε_y, d_x + ε_x)`. Küçük gürültüde birinci mertebe açılım:

![Formül: \delta\theta \approx \frac{-\sin\theta\,\epsilon_x + \cos\theta\,\epsilon_y}{\|d\|}, \qquad \mathrm{std}(\delta\theta) = \frac{\sqrt{2}\,\sigma}{\|d\|} = \frac{\sqrt{2}\,\sigma}{v\,\Delta t} .](gorsel/k6-form-09.png)

(*ε* bileşenleri bağımsız ve eşit std'li olduğundan *θ*'dan bağımsızdır.) Yön gürültüsü Δ*t* ile ters orantılı azalır; makalenin Ek A'sı aynı sonucu kapalı yoğunlukla verir. Bölüm 5 çıktısı (*v* = 3, *σ* = 1): Δ*t* = 3 için Monte Carlo 0,159 rad, formül 0,157; Δ*t* = 6 için 0,079 ve 0,079. Δ*t* = 1'de formül 0,471, Monte Carlo 0,569 çıktı: gürültü ‖*d*‖'ye kıyasla büyük olduğundan birinci mertebe açılım bozulur. Öte yandan Δ*t* büyüdükçe doğrusal hareket varsayımı bozulur; makale Δ*t* = 3 seçer (Tablo 7: MOT17-val HOTA 66,1, 66,3, 66,5, 66,0 için Δ*t* = 1, 2, 3, 6). Yer değiştirme *v* Δ*t* gürültü düzeyine (*σ*) yakınsa yön anlamsızdır; duran nesnede OCM maliyeti gürültüyü cezaya çevirir. Bizim `ocm_min_piksel` seçeneği bu durumu dışlar (makalede yoktur).

#### 7. OCR: gözlem merkezli kurtarma (§4.2, Algoritma 1 satır 11-17)

Ana eşlemeden sonra eşleşmeyen izler ve eşleşmeyen tespitler kalır. Her eşleşmeyen izin *son gözlem kutusu* (Kalman tahmini değil) ile kalan tespitler arasında IoU'dan ikinci bir Hungarian eşlemesi yapılır. Eşleşen iz yeniden etkinleşir ve ORU tetiklenir. Durup kalan ya da kısa süre örtülüp yer değiştirmeyen nesnede Kalman tahmini ileri gitmiştir, son gözlem ise doğru yerdedir (Elle örnek D).

#### 8. OC-SORT: bir karenin akışı (Algoritma 1)

![Türetme kartı: 8. OC-SORT: bir karenin akışı (Algoritma 1)](gorsel/k6-tur-01.png)

*Türetme kartı: OC-SORT: bir karenin akışı (Algoritma 1) (adımlar numaralı).*

#### 9. Makale sonuçları ve bu dersteki ölçüm

OC-SORT makalesi (Tablo 3, DanceTrack test, aynı tespitler): SORT HOTA 47,9, AssA 31,2; ByteTrack 47,3 ve 31,4; OC-SORT 54,6 ve 40,2. Bileşen ablasyonu (Tablo 5): DanceTrack-val HOTA 47,8 (hiçbiri), 48,5 (ORU), 52,1 (ORU + OCM), 52,1 (üçü); AssA 31,0, 32,2, 35,0, 35,3. MOT17-val HOTA 64,9, 66,3, 66,4, 66,5. Makale bu sonuçtan ORU'nun iki veri kümesinde de, OCM'nin yalnız doğrusal olmayan hareketli DanceTrack'te belirgin fayda verdiğini çıkarır. Bu ders DanceTrack'i çalıştırmaz (veri bu makinede yok); doğrusal olmayan hareket ve örtülmeyi sentetik bir sahnede (bölüm 8) ve gerçek MOT17'de ölçeriz. Makale rakamları başka bir dedektörle (YOLOX) alınmıştır; biz YOLO11n kullanıyoruz ve mutlak değerleri birbirine karıştırmayız.

### Elle örnek

Beş örnek. Her ara sayıyı kâğıtta bul, sonra kodun çıktısıyla karşılaştır. Bölüm "Kod"da aynı hesaplar çalışır.

#### A. Kamera hareketi telafisi: bir izin durumu

Kalman tahmini `x̂_(k|k−1) = (302; 201; 40; 100; 2; 1; 0; 0)` ve *P* = diag(100; 25; 4; 9; 1; 0,25; 0,01; 0,01). Kare *k* − 1 → *k* dönüşümü: `M = [1 −0,02; 0,02 1]`, *T* = (30; −12) (yaklaşık 1,15° dönme ve 30 piksel yatay kayma).

**Durum.** *M̃* her iki'li çifte *M* uygular:

- `x_c′ = 1·302 + (−0,02)·201 + 30 = 302 − 4,02 + 30 = 327,98`
- `y_c′ = 0,02·302 + 1·201 − 12 = 6,04 + 201 − 12 = 195,04`
- *w*′ = 1·40 − 0,02·100 = 38; *h*′ = 0,02·40 + 1·100 = 100,8
- `ẋ_c′ = 2 − 0,02·1 = 1,98`; `ẏ_c′ = 0,02·2 + 1 = 1,04`; *ẇ*′ = *ḣ*′ = 0 (öteleme hıza girmez).

**Kovaryans.** Konum bloğu `P_xy = diag(100; 25)`. `M P_(xy) = [100 −0,5; 2 25]`; `(MP_xy)M^T`, `M^ᵀ = [1 0,02; −0,02 1]` ile: [1, 1] = 100 + 0,01 = 100,01; [1, 2] = 100·0,02 − 0,5 = 1,5; [2, 2] = 2·0,02 + 25 = 25,04. Köşegen dışı 1,5 belirir: dönme x ve y belirsizliğini karıştırır. Monte Carlo (400 000 örnek) örnek kovaryansını *MPM*ᵀ ile 0,041 içinde buldu.

**IoU.** Gerçek tespit *d* = (309; 144; 349; 246). Telafisiz tahmin kutusu (282; 151; 322; 251): kesişim (322 − 309)×(246 − 151) = 13×95 = 1235; birleşim 4000 + 4080 − 1235 = 6845; IoU = 0,1804. Telafili tahmin (308,98; 144,64; 346,98; 245,44): kesişim 37,98×100,8 = 3828,4; birleşim 3830,4 + 4080 − 3828,4 = 4082,0; IoU = 0,9379. Telafisiz iz IoU eşiğinin (0,2) altında kalır ve kaybolur; telafili iz neredeyse tam örtüşür.

Bir de saf kayma düşün: 40×100 kutu bir karede *t* piksel kayarsa IoU (40 − *t*)·100/(8000 − (40 − *t*)·100). *t* = 10 için 0,6, *t* = 20 için 0,3333, *t* = 30 için 0,1429.

```
tahmin x(k|k-1) = [302. 201.  40. 100.   2.   1.   0.   0.]
A = [M | T], M = [[1, -0,02], [0,02, 1]], T = (30, -12)
x' = M~ x + T~ = [327.98 195.04  38.   100.8    1.98   1.04   0.     0.  ]
  xc' = 1*302 - 0,02*201 + 30 = 327.98 ; yc' = 0,02*302 + 201 - 12 = 195.04 ; w' = 40 - 0,02*100 = 38.00 ; h' = 0,02*40 + 100 = 100.80 ; vx' = 2 - 0,02*1 = 1.98 ; vy' = 0,02*2 + 1 = 1.04
P' = M~ P M~^T, konum bloğu (xc, yc):
 [[100.01   1.5 ]
 [  1.5   25.04]]
P' ile P: köşegen farkı en büyük = 0.0400 ; P' simetrik mi: True
tespit = [309. 144. 349. 246.] ; telafisiz tahmin kutusu = [282. 151. 322. 251.] ; telafili = [308.98 144.64 346.98 245.44]
IoU(telafisiz, tespit) = 0.1804 ; IoU(telafili, tespit) = 0.9379
Monte Carlo (400000 örnek): örnek kovaryansı ile M~ P M~^T farkı (en büyük) = 0.0410 ; ortalama farkı = 0.0165
kaydırma ile IoU: tek kare içinde kamera t kadar kayarsa, 40 x 100 kutu için telafisiz IoU:
  kayma  2 px: IoU = 0.9048 
  kayma  5 px: IoU = 0.7778 
  kayma 10 px: IoU = 0.6000 
  kayma 20 px: IoU = 0.3333 
  kayma 30 px: IoU = 0.1429 (< 0,2 eşiği: eşleşme reddedilir)
```

#### B. IoU-ReID birleşimi: iki iz, üç tespit

IoU uzaklığı *d*ⁱᵒᵘ ve kosinüs uzaklığı *d*ᶜᵒˢ (satır iz, sütun tespit); *θ*ᵢₒᵤ = 0,5, `θ_emb = 0,25`.

Hücre hücre *d̂*ᶜᵒˢ: (1, 1): `0,1 < 0,25` ve `0,3 < 0,5`, koşul sağlanır, *d̂* = 0,05; *C* = min(0,3; 0,05) = 0,05. (1, 2): *d*ᶜᵒˢ = 0,6 ≥ 0,25, *d̂* = 1, *C* = min(0,45; 1) = 0,45. (1, 3): *d*ᶜᵒˢ = 0,05 küçük ama *d*ⁱᵒᵘ = 0,9 ≥ 0,5 (uzak), *d̂* = 1, *C* = 0,9. (2, 1): *d*ᶜᵒˢ = 0,5, *d̂* = 1, *C* = 0,4. (2, 2): `0,2 < 0,25`, `0,35 < 0,5`, *d̂* = 0,1, *C* = 0,1. (2, 3): uzak, *C* = 0,95.

Hungarian *C* ile: (1, 1) + (2, 2), toplam 0,05 + 0,1 = 0,15. Ağırlıklı toplam (*λ* = 0,98) aynı matrislerle (2, 3)'ü seçer: `C_(2,3) = 0,98·0,08 + 0,02·0,95 = 0,0974`, `C_(2,2) = 0,98·0,2 + 0,02·0,35 = 0,203`. Görünüm benzerliği 0,08 olan ama IoU uzaklığı 0,95 olan, yani neredeyse hiç örtüşmeyen çift ağırlıklı toplamla seçilir; birleşim formülünde yakınlık kapısı bunu önler. Yalnız IoU kullanan eşleme (ByteTrack) de (1, 1) + (2, 2) bulur; ReID burada yalnız emin olunan çiftlerin maliyetini düşürür.

```
d_iou =
 [[0.3  0.45 0.9 ]
 [0.4  0.35 0.95]] 
d_cos =
 [[0.1  0.6  0.05]
 [0.5  0.2  0.08]]
th_emb = 0,25, th_iou = 0,5: d^_cos = 0,5 d_cos koşul sağlanırsa, yoksa 1 ; C = min(d_iou, d^_cos) =
 [[0.05 0.45 0.9 ]
 [0.4  0.1  0.95]]
karşılaştırma, ağırlıklı toplam C = 0,98 d_cos + 0,02 d_iou (lambda = 0,98) =
 [[0.104  0.597  0.067 ]
 [0.498  0.203  0.0974]]
birleşim (min)     Macar: iz -> tespit = [(0, 0), (1, 1)] ; toplam maliyet = 0.1500
ağırlıklı toplam   Macar: iz -> tespit = [(0, 0), (1, 2)] ; toplam maliyet = 0.2014
IoU tek başına (1 - IoU = d_iou): Macar = [(0, 0), (1, 1)]
```

#### C. ORU: tek boyutlu iz, 10 kare örtülme

Durum (konum; hız); `F = [1 1; 0 1]`, *H* = [1 0], *Q* = diag(0,1; 0,01), *R* = 1. Son gözlem *t*₁'de: sonsal *x̂* = (16; 4), *P* = diag(1; 0,25). Nesne 10 kare örtülüp *t*₂ = *t*₁ + 10'da *z*₂ = 20'de yeniden görünüyor; yani gerçek hızı 0,4 piksel/kare, filtre ise 4 bekliyor.

**ORU yok (sahte güncelleme).** 10 kez yalnız tahmin: konum 16 + 10·4 = 56; konum varyansı *P*₁₁ 29,85'e, hız varyansı 0,35'e çıkar. Yenilik 20 − 56 = −36. Kazanç büyüktür (*K*₁ = 29,85/30,85 = 0,9676); güncelleme sonrası konum 21,1669, hız 0,5575. Bir kare sonrası tahmin 21,1669 + 0,5575 = 21,724; gerçek 20,4: hata 1,324.

**ORU.** Sanal gözlem *z̃*ₜ = 16 + 0,4 (*t* − *t*₁). Birinci adım (*t* = *t*₁ + 1): tahmin *x̂* = (20; 4); `P^(−) = F P F^ᵀ + Q = [1 + 0,25 + 0,1 0,25; 0,25 0,26] = [1,35 0,25; 0,25 0,26]`. *S* = 1,35 + 1 = 2,35; *K* = (1,35; 0,25)/2,35 = (0,5745; 0,1064). Yenilik 16,4 − 20 = −3,6. Yeni durum (20 − 0,5745·3,6; 4 − 0,1064·3,6) = (17,9319; 3,6170). Hız ilk adımda 4 → 3,6 iner; sanal gözlemler eğimi 0,4 olan bir doğru üstünde olduğundan her adımda daha da iner: *t*₁ + 3'te 2,0892, *t*₁ + 9'da 0,5642. Konum varyansı küçük kalır (0,44-0,57). *t*₂'de tahmin 20,676 (yenilik yalnız −0,676); güncelleme sonrası konum 20,3824, hız 0,5099, bir kare sonrası tahmin 20,892: hata 0,492.

Fark: ORU'suz hata 1,324, ORU'lu 0,492. Üstelik ORU'nun kovaryansı küçük kalır, sahte güncellemenin kovaryansı büyük kalır. Tek bir örnek kanıt değildir; Monte Carlo (3000 koşu, yeni hız *U*(−3, 3), gözlem gürültüsü 1,5 piksel) yeniden görüldükten sonra ilk kare RMSE'yi 2,841'den 2,133'e indirir ve fark beşinci karede 1,158 / 1,046'ya kadar küçülür.

```
t1 = 4 son gözlem: sonsal durum x = [konum, hız] = [16.  4.], P = diag(1; 0,25); Q = diag(0,1; 0,01), R = 1
t2 = t1 + 10: nesne yeniden görüldü, gözlem z2 = 20 (hız aslında 0,4 piksel/kare)
ORU yok: 10 kare ölçümsüz tahmin -> x(t2|t2-1) = [56.  4.] ; P köşegeni = [29.85  0.35] ; yenilik = -36.0
          güncelleme sonrası x = [21.1669  0.5575] ; P köşegeni = [0.9676 0.0679] ; bir kare sonrası tahmin = 21.724 (gerçek 20.4)
ORU: sanal gözlem z~_t = z1 + (z2 - z1) (t - t1) / (t2 - t1); ilk üç adım:
  t = t1 + 1: tahmin konum = 20.0000 ; sanal gözlem = 16.40 ; güncel x = [17.9319, 3.6170] ; P köşegeni = [0.5745, 0.2334]
  t = t1 + 2: tahmin konum = 21.5489 ; sanal gözlem = 16.80 ; güncel x = [19.0394, 2.8561] ; P köşegeni = [0.5284, 0.1890]
  t = t1 + 3: tahmin konum = 21.8955 ; sanal gözlem = 17.20 ; güncel x = [19.3964, 2.0892] ; P köşegeni = [0.5322, 0.1419]
  t = t1 + 9: tahmin konum = 20.5166 ; sanal gözlem = 19.60 ; güncel x = [20.1117, 0.5642] ; P köşegeni = [0.4417, 0.0584]
          t2 tahmini x = [20.676   0.5642] ; P köşegeni = [0.7675 0.0684] ; yenilik = -0.676
          güncelleme sonrası x = [20.3824  0.5099] ; P köşegeni = [0.4342 0.057 ] ; bir kare sonrası tahmin = 20.892 (gerçek 20.4)
ORU ile bir kare sonrası hata 0.492 ; ORU'suz 1.324
Monte Carlo (3000 koşu; 10 kare örtülme; yeni hız U(-3, 3); gözlem gürültüsü 1,5 piksel): yeniden görüldükten sonra 1..5. kare tahmin RMSE
  ORU yok: [2.841 1.846 1.48  1.273 1.158] 
  ORU var: [2.133 1.588 1.278 1.114 1.046]
```

#### D. OCM: eşit IoU'lu iki aday

İzin iki gözlemi: *t* − 3'te (100; 100; 140; 200) (merkez (120; 150)); son gözlem *t*'de (130; 100; 170; 200) (merkez (150; 150)). `θ_iz = atan2(0; 30) = 0`. Kalman tahmini (kare *t* + 1; iz yeni, hız henüz öğrenilmedi) (130; 100; 170; 200). İki aday: A (140; 100; 180; 200), merkez (160; 150); B (130; 125; 170; 225), merkez (150; 175).

IoU: A için kesişim 30×100 = 3000, birleşim 8000 − 3000 = 5000, 0,6. B için kesişim 40×75 = 3000, 0,6. Eşit: IoU tek başına seçemez.

Niyet yönü, *t* − 3 gözleminin merkezinden adaya: A: (160 − 120; 150 − 150) = (40; 0), *θ* = 0, Δ*θ* = 0. B: (150 − 120; 175 − 150) = (30; 25), *θ* = atan2(25; 30) = 0,6947 rad (39,8°), Δ*θ* = 0,6947. Maliyet (*λ* = 0,2): A: −0,6 + 0 = −0,6; B: −0,6 + 0,2·0,6947 = −0,4611. Hungarian A'yı seçer: iz yönünde ilerleyen aday kazanır.

```
iz gözlemleri: t=0 merkez (120; 150), t=3 merkez (150; 150); teta_iz = atan2(0; 30) = 0.0000 rad
tahmin kutusu (t=4) = [130. 100. 170. 200.] ; tespit A = [140. 100. 180. 200.] ; B = [130. 125. 170. 225.]
IoU(tahmin, A) = 0.6000 ; IoU(tahmin, B) = 0.6000
önceki gözlem (Dt = 3 kare geri) merkezi = [120. 150.]
niyet yönleri: A merkez [160. 150.] -> teta = 0.0000 rad ; B merkez [150. 175.] -> teta = 0.6947 rad
açı farkı: A 0.0000 rad ; B 0.6947 rad
C = -IoU + 0,2 * açı farkı: A -0.6000 ; B -0.4611
OCM ile seçilen tespit: A (aynı yön) ; yalnız IoU ile iki tespit eşit (fark 0.0000)
```

#### E. OCR: durup kalan nesne

Son gözlem (100; 100; 140; 200), hız 5 piksel/kare, 5 kare örtülme. Kalman tahmini 5 kare boyunca ilerlemiştir: (125; 100; 165; 200). Nesne ise örtülme sırasında durmuş ve (102; 100; 142; 200)'de yeniden görünmüştür. Tahminle IoU: tahmin *x* ∈ [125; 165], tespit *x* ∈ [102; 142]; kesişim 17×100 = 1700; birleşim 4000 + 4000 − 1700 = 6300; `IoU = 0,2698 < 0,3`: eşleşmez. OCR son gözlem kutusuyla dener: kesişim 38×100 = 3800, birleşim 8000 − 3800 = 4200, IoU = 0,9048 ≥ 0,3: eşleşir; ORU tetiklenir ve filtre 5 karelik boşluğu doğrusal bir yörüngeyle yeniden yürür.

```
OCR: son gözlem [100. 100. 140. 200.], hız 5 px/kare, 5 kare örtülme; nesne aslında durdu ve [102. 100. 142. 200.]'de yeniden göründü
  Kalman tahmini (5 kare sonra) = [125. 100. 165. 200.] ; IoU(tahmin, tespit) = 0.2698 ; eşik 0,3 -> eşleşmez
  OCR: IoU(son gözlem, tespit) = 0.9048 >= 0,3 -> eşleşir ; ardından ORU tetiklenir
```

### Kod: sıfırdan ve doğrulama

Dosya: `asama-5/kod/0033_botsort_ocsort.py`. Çalıştırma: `asama-5\.venv-gpu\Scripts\python.exe araclar\gpu_calistir.py asama-5\.venv-gpu\Scripts\python.exe -X utf8 asama-5\kod\0033_botsort_ocsort.py > asama-5\kod\cikti\0033_cikti.txt`. Betik Ders 0018 (Macar), Ders 0028 (Kalman), Ders 0029 (IoU, ilişkilendirme, MOTA/IDF1/HOTA) ve Ders 0032 (`ByteTrack`) kodunu AST ile içe aktarır; yeniden yazılmaz. Bu derste yeni olan: kamera hareketi kestirimi, BoT-SORT izi ve izcisi, IoU-ReID birleşimi, OC-SORT izi ve izcisi. Tohum sabittir. Tespit ve kamera matrisleri `kod/_0033_gecici/` altına önbelleğe yazılır; aşağıdaki çıktı önbellekten okunarak üretilmiştir. Önbelleği oluşturan ilk koşu GPU kilidi altında yapıldı ve 581 sn sürdü; çıktıdaki süreler o koşudan gelir: YOLO11n 65,0 sn (81,7 kare/sn), seyrek akış 26,9 ms/kare, ECC 32,3 ms/kare. Önbellekten koşu 3-4 dakika sürer ve GPU kullanmaz.

#### Veri ve kurulumun sınırları

- Yedi MOT17 dizisinin FRCNN klasörleri (yalnız görüntü ve GT; `det.txt` kullanılmaz). Tespit: YOLO11n, ByteTrack ve SORT için Ders 0032 ile aynı çağrı. Takipçilerin hepsi aynı tespitleri görür.
- Metrikler Ders 0029'un kendi yazdığımız MOTA, IDF1 ve HOTA kodudur; GT'de yaya olmayan kutular TrackEval kuralıyla çıkarılır. Satır başına "statik" ve "hareketli" gruplar dizilerin sayaçlarının toplamıdır (AssA ve LocA TP ile ağırlıklı).
- Metindeki "bölüm N" atfı çıktı dosyasındaki "=== N." başlığını gösterir; kod bölümlerinin başlık numaraları farklıdır.
- Her koşu tek tohum ve tek dizilimdir. Dizi başına kimlik değişimi sayıları onlarla ölçülür; küçük farklar okunmaz.
- İz süresi (`kare/sn`) yalnız izci süresidir: tespit, kamera hareketi kestirimi ve değerlendirme hariç.

#### 1. Kamera hareketi kestirimi: seyrek akış, ECC, en küçük kareler

`kamera_seyrek`, önceki karedeki tespit kutularını maskeler, köşe noktaları (Shi-Tomasi) seçer, Lucas-Kanade ile takip eder ve `cv2.estimateAffinePartial2D` (RANSAC, 3 piksel) ile benzerlik dönüşümünü kestirir. Görüntü 1920 genişlikteyse 1/2 çözünürlükte çalışır; öteleme tam çözünürlüğe geri ölçeklenir (2×2 kısım ölçekten bağımsızdır). `kamera_ecc` yoğun alternatiftir. `en_kucuk_kareler_benzerlik` bölüm 2b'deki kapalı çözümü doğrusal en küçük karelerle uygular ve kontrol işlevidir.

```
def gri_kucuk(im, olcek):
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    if olcek > 1:
        g = cv2.resize(g, (g.shape[1] // olcek, g.shape[0] // olcek), interpolation=cv2.INTER_AREA)
    return g

def kamera_seyrek(g0, g1, kutu0, olcek):
    """Seyrek optik akış + RANSAC benzerlik dönüşümü. g0, g1: küçültülmüş gri kareler; kutu0: önceki karedeki
    tespit kutuları (tam çözünürlük, arka plan dışı sayılıp maskelenir). Dönüş: 2x3, tam çözünürlük pikseli."""
    maske = np.full(g0.shape, 255, np.uint8)
    for x1, y1, x2, y2 in np.asarray(kutu0).reshape(-1, 4) / olcek:
        maske[max(int(y1), 0):int(y2) + 1, max(int(x1), 0):int(x2) + 1] = 0
    kenar = max(2, int(0.02 * min(g0.shape)))
    maske[:kenar] = 0; maske[-kenar:] = 0; maske[:, :kenar] = 0; maske[:, -kenar:] = 0
    p0 = cv2.goodFeaturesToTrack(g0, maxCorners=1000, qualityLevel=0.01, minDistance=1, blockSize=3, mask=maske)
    if p0 is None or len(p0) < 10:
        return I23.copy()
    p1, st, _ = cv2.calcOpticalFlowPyrLK(g0, g1, p0, None)
    ok = st.ravel() == 1
    if ok.sum() < 10:
        return I23.copy()
    A, _ = cv2.estimateAffinePartial2D(p0[ok], p1[ok], method=cv2.RANSAC, ransacReprojThreshold=3.0)
    if A is None:
        return I23.copy()
    A = A.astype(float); A[:, 2] *= olcek
    return A

def kamera_ecc(g0, g1, olcek):
    """ECC (enhanced correlation coefficient) ile Öklid (dönme + öteleme) dönüşümü; g0 şablon, g1 girdi:
    W, g0 koordinatını g1 koordinatına götürür (k-1 -> k)."""
    W = np.eye(2, 3, dtype=np.float32)
    try:
        _, W = cv2.findTransformECC(g0, g1, W, cv2.MOTION_EUCLIDEAN,
                                    (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-6), None, 5)
    except cv2.error:
        return I23.copy()
    W = W.astype(float); W[:, 2] *= olcek
    return W

def en_kucuk_kareler_benzerlik(P0, P1):
    """x' = a x - b y + tx ; y' = b x + a y + ty : (a, b, tx, ty) dogrusal en küçük kareler. Dönüş 2x3."""
    n = len(P0)
    M = np.zeros((2 * n, 4)); r = np.zeros(2 * n)
    M[0::2] = np.c_[P0[:, 0], -P0[:, 1], np.ones(n), np.zeros(n)]
    M[1::2] = np.c_[P0[:, 1], P0[:, 0], np.zeros(n), np.ones(n)]
    r[0::2], r[1::2] = P1[:, 0], P1[:, 1]
    a, b, tx, ty = np.linalg.lstsq(M, r, rcond=None)[0]
    return np.array([[a, -b, tx], [b, a, ty]])
```

Denetim: bilinen bir dönüşümle (a) 400 nokta, gürültü 0,3 piksel: en büyük fark 0,0056; (b) %30 aykırı değer: tek seferlik en küçük kareler 96,55 piksel, RANSAC 0,026; (c) MOT17-13'ün gerçek bir karesine `cv2.warpAffine` ile bilinen dönme ve öteleme uygulanır ve iki yöntemle geri bulunur: seyrek akış 0,008, ECC 0,018 fark (dönüşümün *yönü* de böyle doğrulanır: *k* − 1 → *k*). Test dönüşümü yalnız dönme ve öteleme içerir; çünkü ECC'nin Öklid modeli ölçek taşıyamaz (ölçekli bir test matrisiyle ECC'nin ötelemesi görüntü merkezindeki ölçek kaymasını da içine alıp matris girdilerinde fark çıkardı; merkezdeki nokta yine doğru yere gidiyordu).

```
benzerlik dönüşümü, en küçük kareler (400 nokta, gürültü 0,3 piksel): gerçek = [ 1.012 -0.021 14.     0.021  1.012 -6.5  ] 
  bulunan = [ 1.012  -0.021  13.9987  0.021   1.012  -6.4944]  ; en büyük fark = 0.0056
%30 aykırı değerde: tek seferlik en küçük kareler hatası = 96.5515 ; RANSAC (cv2.estimateAffinePartial2D) hatası = 0.0261 ; RANSAC iç nokta = 280 / 400
MOT17-13 kare 100, cv2.warpAffine ile bilinen dönüşüm (dönme 0.012 rad, tx=9.0, ty=-5.0):
  seyrek akış + RANSAC: [ 1.    -0.012  8.997  0.012  1.    -4.992] ; en büyük fark 0.008
  ECC (1/4 çözünürlük) : [ 1.    -0.012  8.999  0.012  1.    -5.018] ; en büyük fark 0.018
```

Tespit ve kamera matrisleri yedi dizi için tek geçişte hesaplanır (ECC yalnız hareketli dizilerde). Okuma dört iş parçacığıyla yapılır, YOLO on altılık kümelerle koşar.

```
def tespit_ve_kamera_hesapla():
    import torch
    from ultralytics import YOLO
    cihaz = 0 if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = False
    yolo = YOLO(str(AGIRLIK))
    havuz = ThreadPoolExecutor(4)
    out = {}
    for s in SEQ:
        T = seq_uzunluk(s)
        genislik = oku(VERI / s / "img1" / "000001.jpg").shape[1]
        olcek = 2 if genislik >= 1280 else 1
        olcek_ecc = 4 if genislik >= 1280 else 1
        hareketli = s in HAREKETLI
        kutular, skorlar = [], []
        A_s, A_e = [I23.copy()], [I23.copy()]
        g_onceki = e_onceki = None
        for b0 in range(1, T + 1, 16):
            ims = list(havuz.map(oku, [VERI / s / "img1" / f"{t:06d}.jpg" for t in range(b0, min(b0 + 16, T + 1))]))
            t0 = time.time()
            res = yolo.predict(ims, imgsz=1280, conf=0.1, classes=[0], verbose=False, device=cihaz)
            if cihaz != "cpu":
                torch.cuda.synchronize()
            sure["yolo"] += time.time() - t0
            for im, r in zip(ims, res):
                bx = r.boxes.xyxy.cpu().numpy().astype(float); cf = r.boxes.conf.cpu().numpy().astype(float)
                t0 = time.perf_counter()
                g = gri_kucuk(im, olcek)
                if g_onceki is not None:
                    A_s.append(kamera_seyrek(g_onceki, g, kutular[-1][cf_onceki >= 0.3] if len(kutular[-1]) else kutular[-1], olcek))
                sure["seyrek"] += time.perf_counter() - t0
                if hareketli:
                    t0 = time.perf_counter()
                    e = gri_kucuk(im, olcek_ecc)
                    if e_onceki is not None:
                        A_e.append(kamera_ecc(e_onceki, e, olcek_ecc))
                    sure["ecc"] += time.perf_counter() - t0
                    sure["kare_ecc"] += 1
                    e_onceki = e
                g_onceki = g; cf_onceki = cf
                kutular.append(bx); skorlar.append(cf)
                sure["kare"] += 1
        out[s + "_kutu"] = nesne_dizisi(kutular)
        out[s + "_skor"] = nesne_dizisi(skorlar)
        out[s + "_A"] = np.array(A_s)
        out[s + "_E"] = np.array(A_e)
    out["sure"] = np.array([sure["yolo"], sure["seyrek"], sure["ecc"], sure["kare"], sure["kare_ecc"]])
    np.savez(onbellek, **out)
    return out
```

Kamera hareketinin *doğruluğu* GT ile ölçülür: aynı yayanın ardışık iki karedeki GT kutusunu al, önceki kutuyu *M̃*'nin kutu karşılığıyla (`kutu_warp`: merkez afin, (*w*, *h*) *M* ile) taşı ve sonraki kutuyla IoU'yu hesapla. Doğru telafi IoU'yu yükseltir.

```
def kutu_warp(k, A):
    """Denklem (6)-(7) ile: merkez afin, (w, h) M ile."""
    k = np.asarray(k, float).reshape(-1, 4)
    w, h = k[:, 2] - k[:, 0], k[:, 3] - k[:, 1]
    M = A[:, :2]
    c = np.c_[k[:, 0] + w / 2, k[:, 1] + h / 2] @ M.T + A[:, 2]
    wh = np.c_[w, h] @ M.T
    return np.c_[c[:, 0] - wh[:, 0] / 2, c[:, 1] - wh[:, 1] / 2, c[:, 0] + wh[:, 0] / 2, c[:, 1] + wh[:, 1] / 2]

def gt_ardisik_iou(s, kamera):
    """Ardışık iki karedeki aynı GT yayasının IoU ortalaması: önceki kutu telafisiz ve telafili."""
    a, b, n = [], [], 0
    for t in range(1, len(GT[s])):
        id0, k0, c0, f0 = GT[s][t - 1]; id1, k1, c1, f1 = GT[s][t]
        m0 = (c0 == 1) & (f0 != 0); m1 = (c1 == 1) & (f1 != 0)
        ortak, i0, i1 = np.intersect1d(id0[m0], id1[m1], return_indices=True)
        if len(ortak) == 0:
            continue
        K0 = k0[m0][i0]; K1 = k1[m1][i1]
        w = kutu_warp(K0, kamera[t])
        for p in range(len(ortak)):
            a.append(iou_matris(K0[p:p + 1], K1[p:p + 1])[0, 0]); b.append(iou_matris(w[p:p + 1], K1[p:p + 1])[0, 0])
    return np.mean(a), np.mean(b), len(a)
```

```
(tespit ve kamera matrisleri önbellekten okundu: kod/_0033_gecici/tespit_cmc.npz)
YOLO11n (imgsz 1280, conf 0,1, yalnız yaya): 5316 kare, 65.0 sn (81.7 kare/sn)
kamera hareketi, seyrek akış + RANSAC (küçültülmüş gri kare): 26.88 ms/kare ; ECC (1/4 çözünürlük, yalnız hareketli diziler): 32.26 ms/kare
dizi        kare  |t| ort. (px/kare)  |t| en büyük  dönme ort. (derece)  ölçek ort.  GT IoU(k-1,k): telafisiz -> seyrek -> ECC
MOT17-02    600         0.206            0.85              0.003          1.0000  0.9666 -> 0.9595 (n=18519)
MOT17-04   1050         0.098            0.38              0.002          1.0000  0.9753 -> 0.9741 (n=47474)
MOT17-09    525         0.159            0.94              0.003          1.0000  0.9209 -> 0.9210 (n=5299)
MOT17-05    837         4.879           85.47              0.171          1.0050  0.8559 -> 0.8757 -> 0.8756 (n=6784)
MOT17-10    654         4.816           28.92              0.054          1.0026  0.8253 -> 0.8752 -> 0.8627 (n=12782)
MOT17-11    900         4.952           18.18              0.065          1.0018  0.9028 -> 0.9378 -> 0.9300 (n=9361)
MOT17-13    750        12.592           53.68              0.142          1.0052  0.7075 -> 0.8704 -> 0.8203 (n=11532)
```

Okuma. Statik dizilerde tahmin edilen hareket 0,1-0,2 piksel/kare gürültüdür (dönme 0,003°, ölçek 1,0000); telafi GT IoU'sunu 02'de 0,9666 → 0,9595 düşürür, yani tahmin yalnız gürültü ekler (04 ve 09'da fark 0,002 içinde). Hareketli dizilerde ortalama kayma 4,8-5,0 piksel/kare (13'te 12,6), en büyüğü 05'te 85,5 piksel; telafi IoU'yu 10'da 0,8253 → 0,8752, 11'de 0,9028 → 0,9378, 13'te 0,7075 → 0,8704 çıkarır. ECC her hareketli dizide seyrek akıştan kötü ya da eşittir (13'te 0,8203 / 0,8704) ve 32,3 ms ile seyrek akıştan yavaştır. Ölçek ortalaması 1,002-1,005: kamera yavaşça yakınlaşıyor ya da uzaklaşıyor; Öklid modeli bunu taşıyamaz.

![Solda dizilere göre tahmin edilen kamera hareketinin büyüklüğü; ortada ardışık kare GT IoU ortalaması telafisiz ve telafili; sağda hareketli kamera dizilerinde HOTA: ByteTrack, BoT Kalman telafisiz ve BoT-SORT](gorsel/k6-sek-03.png)

*Şekil 3. Sol: tahmin edilen kamera hareketi (statik diziler sıfıra yakın; MOT17-13'te 50 pikselin üstüne çıkan kayma). Orta: GT kutusunu bir kare taşıma IoU'su; hareketli dizilerde telafi belirgin artırır. Sağ: hareketli kamera dizilerinde HOTA (eksen 38'den başlar).*

#### 2. BoT-SORT: Kalman durumu, telafi, izci

Durum `(x_c, y_c, w, h, ẋ_c, ẏ_c, ẇ, ḣ)`; *Q*ₖ, *R*ₖ kutu boyutuyla ölçeklenir (denklem 3-4). `kamera_uygula` denklem 6-8'in kendisidir: `np.kron(np.eye(4), M)` blok köşegen *M̃*'yi kurar. Elle örnek A bu işlevin çıktısıdır.

```
SP, SV, SM = 0.05, 0.00625, 0.05
F8W = np.eye(8); F8W[:4, 4:] = np.eye(4)
H8W = np.eye(4, 8)
```

```
def xyxy_xywh(k):
    w, h = k[2] - k[0], k[3] - k[1]
    return np.array([k[0] + w / 2, k[1] + h / 2, w, h])

def xywh_xyxy(x):
    return np.array([x[0] - x[2] / 2, x[1] - x[3] / 2, x[0] + x[2] / 2, x[1] + x[3] / 2])

def Q_bot(w, h):
    return np.diag(np.array([SP * w, SP * h, SP * w, SP * h, SV * w, SV * h, SV * w, SV * h]) ** 2)

def R_bot(w, h):
    return np.diag(np.array([SM * w, SM * h, SM * w, SM * h]) ** 2)

def P0_bot(w, h):
    return np.diag(np.array([2 * SP * w, 2 * SP * h, 2 * SP * w, 2 * SP * h,
                             10 * SV * w, 10 * SV * h, 10 * SV * w, 10 * SV * h]) ** 2)

def kamera_uygula(x, P, A):
    """Denklem (6)-(8): x' = M~ x + T~ ; P' = M~ P M~^T ; M~ = blokköşegen(M, M, M, M), T~ = (a13, a23, 0, ..., 0)."""
    M = A[:, :2]
    Mt = np.kron(np.eye(4), M)
    Tt = np.r_[A[:, 2], np.zeros(6)]
    return Mt @ x + Tt, Mt @ P @ Mt.T

class IzBot:
    def __init__(self, kutu, kimlik):
        z = xyxy_xywh(kutu)
        self.x = np.r_[z, np.zeros(4)]
        self.P = P0_bot(z[2], z[3])
        self.id = kimlik
        self.a = 0                       # son güncellemeden beri kare
        self.hits = 1
        self.onayli = False

    def tahmin_et(self):
        if self.a > 0:                   # kayıpta şekil bozulmasın: genişlik ve yükseklik hızı sıfırlanır
            self.x[6:] = 0
        self.x, self.P = tahmin(self.x, self.P, F8W, Q_bot(self.x[2], self.x[3]))
        self.x[2:4] = np.maximum(self.x[2:4], 1.0)
        self.a += 1

    def kamera(self, A):
        self.x, self.P = kamera_uygula(self.x, self.P, A)

    def guncelle(self, kutu):
        self.x, self.P = guncelle(self.x, self.P, xyxy_xywh(kutu), H8W, R_bot(self.x[2], self.x[3]))[:2]
        self.a = 0
        self.hits += 1

    def kutu(self):
        return xywh_xyxy(self.x)
```

`BoTSort`, ByteTrack'in iki aşamasını aynen taşır (yüksek *τ* = 0,6, düşük sınır 0,1, IoU eşiği 0,2, *A*ₘₐₓ = 30, onay için 2 isabet); fark yalnız iz sınıfı (`IzBot`) ve `cmc` bayrağıdır: tahminden sonra her ize `kamera(A)` uygulanır. `cmc=False` yalnız "(x, y, w, h) Kalman"dır; `cmc=True` BoT-SORT'tur.

```
class BoTSort:
    """ByteTrack iskeleti (iki aşamalı eşleme) + (x, y, w, h) Kalman durumu + isteğe bağlı kamera hareketi telafisi.
    ReID kullanılmaz (Ultralytics varsayılanı gibi); IoU-ReID birleşimi ayrıca gösterilir (birlesik_maliyet)."""

    def __init__(self, cmc=True, yuksek=0.6, dusuk=0.1, iou1=0.2, iou2=0.2, A_max=30, n_init=2):
        self.cmc, self.yuksek, self.dusuk = cmc, yuksek, dusuk
        self.iou1, self.iou2, self.A_max, self.n_init = iou1, iou2, A_max, n_init
        self.izler, self.sayac = [], 0

    def adim(self, kutu, skor, A):
        kutu = np.asarray(kutu, float).reshape(-1, 4); skor = np.asarray(skor, float)
        for iz in self.izler:
            iz.tahmin_et()
            if self.cmc:
                iz.kamera(A)
        yuk = np.where(skor >= self.yuksek)[0]
        dus = np.where((skor >= self.dusuk) & (skor < self.yuksek))[0]
        onayli = [i for i, iz in enumerate(self.izler) if iz.onayli]
        gecici = [i for i, iz in enumerate(self.izler) if not iz.onayli]
        esles = []
        bos_iz, bos_y = list(onayli), list(yuk)
        if len(onayli) and len(yuk):                                       # 1. aşama
            tah = np.array([self.izler[i].kutu() for i in onayli])
            cift, _, _ = iliskilendir(tah, kutu[yuk], self.iou1)
            esles += [(onayli[i], yuk[j]) for i, j in cift]
            ki = {onayli[i] for i, _ in cift}; kj = {yuk[j] for _, j in cift}
            bos_iz = [i for i in onayli if i not in ki]; bos_y = [j for j in yuk if j not in kj]
        if len(gecici) and len(bos_y):                                     # onaysız izler x kalan yüksek
            tah = np.array([self.izler[i].kutu() for i in gecici])
            cift, _, _ = iliskilendir(tah, kutu[bos_y], self.iou1)
            esles += [(gecici[i], bos_y[j]) for i, j in cift]
            kj = {bos_y[j] for _, j in cift}
            bos_y = [j for j in bos_y if j not in kj]
        if len(bos_iz) and len(dus):                                       # 2. aşama
            tah = np.array([self.izler[i].kutu() for i in bos_iz])
            cift, _, _ = iliskilendir(tah, kutu[dus], self.iou2)
            esles += [(bos_iz[i], dus[j]) for i, j in cift]
        eslenen = set()
        for i, j in esles:
            iz = self.izler[i]
            iz.guncelle(kutu[j])
            if not iz.onayli and iz.hits >= self.n_init:
                iz.onayli = True
            eslenen.add(i)
        self.izler = [iz for k, iz in enumerate(self.izler) if (k in eslenen) or (iz.onayli and iz.a <= self.A_max)]
        for j in bos_y:
            self.sayac += 1
            self.izler.append(IzBot(kutu[j], self.sayac))
        return np.array([[*iz.kutu(), iz.id] for iz in self.izler if iz.onayli and iz.a == 0]).reshape(-1, 5)
```

IoU-ReID birleşimi (denklem 12-13) tek satırlık bir işlevdir. ReID'siz BoT-SORT'ta çağrılmaz; `d_cos` verilirse ve eşikler sağlanırsa maliyeti düşürür. Elle örnek B'nin çıktısı bu işlevin çıktısıdır.

```
def birlesik_maliyet(d_iou, d_cos, th_emb=0.25, th_iou=0.5):
    """BoT-SORT denklem (12)-(13): d^_cos = 0,5 d_cos (d_cos < th_emb ve d_iou < th_iou), değilse 1; C = min(d_iou, d^_cos)."""
    d_sapka = np.where((d_cos < th_emb) & (d_iou < th_iou), 0.5 * d_cos, 1.0)
    return np.minimum(d_iou, d_sapka)
```

#### 3. OC-SORT: iz, ORU, OCM, OCR

`IzOC` SORT'un durumunu (*u*, *v*, *s*, *r*, *u̇*, *v̇*, *ṡ*) kullanır ve her gerçek güncellemede sonsalı (`x_son`, `P_son`) ile son gözlem kutusunu ve son birkaç gözlemi saklar. `guncelle`, iz bir kareden uzun süredir görülmüyorsa ORU'yu çalıştırır: son gözleme dön, `t_1 < t < t_2` için tahmin et ve sanal gözlemle güncelle, sonra *t*₂'de olağan güncelle. `yon`, Δ*t* kare önceki (yoksa daha yakın) gözlemi ve `θ_iz`'i verir.

```
def aci_fark(a, b):
    """İki yönün (radyan) en küçük mutlak farkı, [0, pi]."""
    return np.abs((a - b + np.pi) % (2 * np.pi) - np.pi)

def merkez(k):
    k = np.asarray(k, float)
    return np.array([(k[..., 0] + k[..., 2]) / 2, (k[..., 1] + k[..., 3]) / 2])

def tahmin_sort(x, P):
    x = x.copy()
    if x[6] + x[2] <= 0:                  # alan negatife gitmesin (Ders 0028, Hata 4)
        x[6] = 0.0
    return tahmin(x, P, F7, Q7)

class IzOC:
    def __init__(self, kutu, kimlik, t):
        self.x = np.r_[kutu_to_z(kutu), 0.0, 0.0, 0.0]
        self.P = P7.copy()
        self.id = kimlik
        self.gecen = 0                       # son güncellemeden beri kare
        self.isabet = 1
        self.son_t = t                       # son gözlemin kare numarası
        self.son_kutu = np.asarray(kutu, float).copy()
        self.x_son, self.P_son = self.x.copy(), self.P.copy()     # son gözlemdeki sonsal durum (ORU geri sarma noktası)
        self.gozlem = {t: np.asarray(kutu, float).copy()}

    def tahmin_et(self):
        self.x, self.P = tahmin_sort(self.x, self.P)
        self.gecen += 1
        return x_to_kutu(self.x)

    def yon(self, delta_t):
        """Son gözlemden delta_t kare önceki gözlem (yoksa daha yakın olan) ve yön teta_iz; yoksa (None, None)."""
        for k in range(delta_t, 0, -1):
            if self.son_t - k in self.gozlem:
                onceki = self.gozlem[self.son_t - k]
                d = merkez(self.son_kutu) - merkez(onceki)
                return onceki, math.atan2(d[1], d[0])
        return None, None

    def guncelle(self, kutu, t, oru=True):
        kutu = np.asarray(kutu, float)
        if oru and self.gecen > 1:           # ORU: son gözleme dön, sanal yörünge boyunca yeniden güncelle
            z1, z2 = kutu_to_z(self.son_kutu), kutu_to_z(kutu)
            n = t - self.son_t
            x, P = self.x_son.copy(), self.P_son.copy()
            for k in range(1, n):
                x, P = tahmin_sort(x, P)
                x, P = guncelle(x, P, z1 + (z2 - z1) * k / n, H7, R7)[:2]
            self.x, self.P = tahmin_sort(x, P)
        self.x, self.P = guncelle(self.x, self.P, kutu_to_z(kutu), H7, R7)[:2]
        self.gecen = 0
        self.isabet += 1
        self.son_t, self.son_kutu = t, kutu.copy()
        self.x_son, self.P_son = self.x.copy(), self.P.copy()
        self.gozlem[t] = kutu.copy()
        for eski in [k for k in self.gozlem if k < t - 12]:
            del self.gozlem[eski]
```

`OCSort.maliyet` denklem 8'dir: −IoU + *λ*Δ*θ*. `adim` Algoritma 1'i izler: Macar, IoU ≥ 0,3 eşiği, OCR (son gözlem kutusu × kalan tespitler), güncelleme (ORU içinde), yeni iz, silme. Üç bayrak (`oru`, `ocm`, `ocr`) kapalıyken sınıf SORT'tur; ablasyonların temel çizgisi budur ve aynı yaşam döngüsünü kullanır.

```
class OCSort:
    """Makale §4, Algoritma 1. oru/ocm/ocr bayrakları kapalıyken SORT'tur (aynı yaşam döngüsüyle).
    lam: denklem (8) ağırlığı; delta_t: OCM yönü için gözlemler arası kare; tau: tespit eşiği; min_hits: çıktı için toplam isabet."""

    def __init__(self, oru=True, ocm=True, ocr=True, tau=0.5, iou_esik=0.3, lam=0.2, delta_t=3, max_age=30, min_hits=3,
                 ocm_min_piksel=0.0):
        self.oru, self.ocm, self.ocr, self.tau, self.iou_esik = oru, ocm, ocr, tau, iou_esik
        self.lam, self.delta_t, self.max_age, self.min_hits = lam, delta_t, max_age, min_hits
        self.ocm_min = ocm_min_piksel
        self.izler, self.sayac, self.t = [], 0, 0

    def maliyet(self, tah, kutu):
        """Denklem (8): C = -IoU + lambda * C_v, C_v: iz yönü ile niyet yönü arasındaki açı farkı (radyan)."""
        C = -iou_matris(tah, kutu)
        if self.ocm and len(self.izler) and len(kutu):
            cm = merkez(kutu).T                                          # (m, 2)
            for i, iz in enumerate(self.izler):
                onceki, teta_iz = iz.yon(self.delta_t)
                if onceki is None:
                    continue
                if np.hypot(*(merkez(iz.son_kutu) - merkez(onceki))) < self.ocm_min:
                    continue
                d = cm - merkez(onceki)
                teta_niyet = np.arctan2(d[:, 1], d[:, 0])
                C[i] += self.lam * aci_fark(teta_iz, teta_niyet)
        return C

    def adim(self, kutu, skor, A=None):
        self.t += 1
        kutu = np.asarray(kutu, float).reshape(-1, 4); skor = np.asarray(skor, float)
        kutu = kutu[skor >= self.tau]
        tah = np.array([iz.tahmin_et() for iz in self.izler]).reshape(-1, 4)
        gecerli = np.isfinite(tah).all(1)
        self.izler = [iz for iz, g in zip(self.izler, gecerli) if g]; tah = tah[gecerli]
        n, m = len(self.izler), len(kutu)
        eslesen, bos_i, bos_j = [], list(range(n)), list(range(m))
        if n and m:
            C = self.maliyet(tah, kutu)
            es = macar_n3(C + 1.0)[0]
            iou = iou_matris(tah, kutu)
            eslesen = [(i, int(es[i])) for i in range(n) if es[i] >= 0 and iou[i, es[i]] >= self.iou_esik]
            ki = {i for i, _ in eslesen}; kj = {j for _, j in eslesen}
            bos_i = [i for i in range(n) if i not in ki]; bos_j = [j for j in range(m) if j not in kj]
        if self.ocr and len(bos_i) and len(bos_j):               # OCR: son gözlem kutusu x kalan tespitler
            son = np.array([self.izler[i].son_kutu for i in bos_i])
            cift, _, _ = iliskilendir(son, kutu[bos_j], self.iou_esik)
            yeni = [(bos_i[a], bos_j[b]) for a, b in cift]
            eslesen += yeni
            ki = {i for i, _ in yeni}; kj = {j for _, j in yeni}
            bos_i = [i for i in bos_i if i not in ki]; bos_j = [j for j in bos_j if j not in kj]
        for i, j in eslesen:
            self.izler[i].guncelle(kutu[j], self.t, self.oru)
        for j in bos_j:
            self.sayac += 1
            self.izler.append(IzOC(kutu[j], self.sayac, self.t))
        cikis = [[*x_to_kutu(iz.x), iz.id] for iz in self.izler if iz.gecen == 0 and iz.isabet >= self.min_hits]
        self.izler = [iz for iz in self.izler if iz.gecen <= self.max_age]
        return np.array(cikis).reshape(-1, 5)
```

Elle örnek D ve E'nin çıktıları bu sınıfın `maliyet` işlevi ve `IzOC`'dir (bölüm 7 çıktısı yukarıda).

#### 4. Hata birikimi, ORU ve yön gürültüsü: sayısal denetim

Bölüm 5: (a) iki noktalı hız tahmini için hata std'si √((1 + *T*)² + *T*²) *σ* formülüyle ve makalenin √2 *Tσ*'sıyla karşılaştırılır; (b) Ders 0029'un gerçek Kalman durumu 20 gözlemden sonra *T* kare gözlemsiz bırakılır, hem gürültü std'si hem de nesne örtülme başında dururken yanlılık ölçülür; (c) yön std'si Δ*t*'ye karşı Monte Carlo ile √2 *σ*/(*v* Δ*t*) formülüyle karşılaştırılır.

```
sabit hızlı nesne (3 px/kare), her gözlem N(0, 1) gürültülü; hız = son iki gözlemin farkı, T kare gözlemsiz tahmin:
  T   std(hata) Monte Carlo   sqrt((1+T)^2 + T^2) sigma   makale: sqrt(2) T sigma
  1                2.229                      2.236                  1.414
  5                7.795                      7.810                  7.071
 10               14.837                     14.866                 14.142
 20               28.932                     29.000                 28.284
 30               42.950                     43.139                 42.426
SORT Kalman filtresi (Ders 0029 durumu), 20 gözlemden sonra T kare gözlemsiz: konum hatası std (piksel), kutu genişliği 50
  T=1: 0.76  T=5: 1.02  T=10: 1.36  T=20: 2.03  T=30: 2.72
nesne örtülme başında durursa (hız 3 -> 0), Kalman tahmininin ortalama hatası (piksel; yanlılık, gürültü değil):
  T=1: 3.0  T=5: 14.9  T=10: 29.9  T=20: 59.9  T=30: 89.9
yön tahmini: iki gözlem arası Dt kare, hız 3 px/kare, yön 30 derece, gözlem gürültüsü sigma = 1 piksel:
  Dt   std(teta) Monte Carlo   sqrt(2) sigma / (v Dt)
  1                0.569                  0.471
  2                0.244                  0.236
  3                0.159                  0.157
  6                0.079                  0.079
```

Okuma. (a) Formül Monte Carlo ile 0,3 içinde tutar (*T* = 10: 14,837 / 14,866); makalenin √2 *Tσ*'sı küçük *T*'de eksik, büyük *T*'de yakındır. (b) Gerçek Kalman geçmişi ortalar: doğrusal harekette *T* = 30 karede yalnız 2,72 piksel std. Yanlılık ise 3*T* ile doğrusal büyür (*T* = 30'da 89,9 piksel). Hata gürültüden değil model uyumsuzluğundan gelir; ORU bunu düzeltir. (c) Yön std'si Δ*t* = 2, 3, 6'da formülle 0,01 içinde uyuşur; Δ*t* = 1'de birinci mertebe açılım bozulur (0,569 / 0,471).

ORU'nun Monte Carlo denetimi tek boyutlu filtreyle yapılır (Elle örnek C ile aynı *F*, *Q*, *R*): 3000 koşuda yeniden görüldükten sonraki karelerin RMSE'si ORU'suz ve ORU'lu karşılaştırılır.

```
def kf1_tahmin(x, P):
    return F1 @ x, F1 @ P @ F1.T + Q1

def kf1_guncelle(x, P, z):
    S = H1 @ P @ H1.T + R1
    K = (P @ H1.T) / S
    return x + (K * (z - H1 @ x)).ravel(), (np.eye(2) - K @ H1) @ P

def mc_oru(oru, sigma=1.5, n=10, T=5, tekrar=3000, tohum_=1):
    rr = np.random.default_rng(tohum_)
    hata_ = []
    for _ in range(tekrar):
        v1, v2 = 4.0, rr.uniform(-3, 3)
        pos = [v1 * i for i in range(5)]
        x = np.array([pos[0] + rr.normal(0, sigma), 0.0]); P = np.diag([1.0, 100.0])
        for i in range(1, 5):
            x, P = kf1_tahmin(x, P); x, P = kf1_guncelle(x, P, pos[i] + rr.normal(0, sigma))
        p2 = pos[4] + v2 * n
        zz1, zz2 = pos[4] + rr.normal(0, sigma), p2 + rr.normal(0, sigma)
        xs, Ps = x.copy(), P.copy()
        if oru:
            for k in range(1, n):
                xs, Ps = kf1_tahmin(xs, Ps); xs, Ps = kf1_guncelle(xs, Ps, zz1 + (zz2 - zz1) * k / n)
            xs, Ps = kf1_tahmin(xs, Ps)
        else:
            for k in range(n):
                xs, Ps = kf1_tahmin(xs, Ps)
        xs, Ps = kf1_guncelle(xs, Ps, zz2)
        e = []
        for j in range(1, T + 1):
            xs, Ps = kf1_tahmin(xs, Ps)
            gercek_ = p2 + v2 * j
            e.append(xs[0] - gercek_)
            xs, Ps = kf1_guncelle(xs, Ps, gercek_ + rr.normal(0, sigma))
        hata_.append(e)
    return np.sqrt((np.array(hata_) ** 2).mean(0))
```

Çıktı Elle örnek C'nin sonundadır: ilk karede RMSE 2,841 → 2,133, beşinci karede 1,158 → 1,046. Fark ilk karelerde büyüktür ve filtre toparlandıkça kapanır.

#### 5. Tespit gürültüsü: OCM'nin gürültü bütçesi

OCM yön gürültüsü √2 *σ*/(*v* Δ*t*); bu, gerçek verideki gözlem gürültüsü *σ* ve yaya hızı *v* ile ne anlama geliyor? Aynı yayanın ardışık karelerdeki tespit merkezi kalıntısının (tespit − GT) kareler arası değişimini ölçeriz; sabit sapma farkta çıkar ve *σ* = std(*r*ₜ − *r*ₜ₋₁)/√2 bağımsız gürültüyü verir. MOT17 yayalarının ortalama hızı genişlik yönünde 1,93 piksel/kare (OC-SORT makalesi); hesapta *v* = 2 alınır.

```
kalıntı r_t = tespit merkezi - GT merkezi; kareler arası gürültü sigma = std(r_t - r_(t-1)) / sqrt(2) (sabit sapma çıkar)
dizi        çift     sigma_x (px)   sigma_y (px)   genişlik medyan   sigma_x/genişlik   yön std, v = 2 px/kare, Dt = 3 (rad; sqrt(2) sigma_x / (v Dt))
MOT17-02     4704           2.92           2.54              90.0              0.032                     0.69
MOT17-04    22206           0.85           1.52              63.0              0.013                     0.20
MOT17-09     3520           4.12           4.34             121.0              0.034                     0.97
MOT17-05     2774           3.50           6.93              78.0              0.045                     0.82
MOT17-10     5422           2.80           2.74              58.0              0.048                     0.66
MOT17-11     5750           2.96           4.28             157.0              0.019                     0.70
MOT17-13     3138           2.10           2.44              48.0              0.044                     0.49
```

Okuma. Kareler arası gürültü *σ*ₓ 0,85 (04) ile 4,12 piksel (09) arasında; yedi dizinin ortancası 2,92 piksel, genişliğin %1,3-%4,8'i. *v* = 2, Δ*t* = 3 için birinci mertebe yön std'si 04'te 0,20, 09'da 0,97 rad; dizilerin çoğunda 0,5-0,8 rad (30°-47°). Bu, iki adayın yön farkının tipik değerinden (30° = 0,52 rad) küçük değil, ona yakın ya da büyüktür: yön, bu dizilerde çoğunlukla gürültüdür. Birinci mertebe formülün sınırında olduğumuz için (*σ*/‖*d*‖ > 0,3 bölgesi, bölüm 5'te Δ*t* = 1 satırı) değerler büyüklük sırasıdır. Bölüm 8'de OCM'nin gerçek veride zararlı çıkması bu ölçümle tutarlıdır; ayrı bir deneyle ayrıştırılmadı, kanıt değil, tutarlılıktır.

#### 6. Sentetik dans: doğrusal olmayan hareket, örtülme, gürültü

DanceTrack bu makinede yok. Onun iki özelliğini bir oyuncakta kurarız: her 15-45 karede ani yön ve hız değişimi (doğrusal olmayan hareket) ve her karede %2 olasılıkla 6-15 kare tespitsizlik (örtülme); 12 nesne 640×360 alanda, yani sık kesişme. Tespit gürültüsü *σ* = 2 piksel. GT bütün nesnelerdir; örtülü kareler FN sayılır. 5 tohum birleştirilir.

```
def dans_sahnesi(tohum_, T=400, N=12, en=640, boy=360, kw=50, kh=120, sigma=2.0):
    rr = np.random.default_rng(tohum_)
    konum = rr.uniform([80, 80], [en - 80, boy - 80], (N, 2))
    aci = rr.uniform(0, 2 * np.pi, N); hiz = rr.uniform(1.0, 4.0, N)
    sonraki = rr.integers(15, 45, N)
    ortulu = np.zeros(N, int)
    gt, det_k, det_s = [], [], []
    for t in range(T):
        for i in range(N):
            if t == sonraki[i]:                                            # ani yön ve hız değişimi
                aci[i] += rr.normal(0, np.pi / 2); hiz[i] = rr.uniform(1.0, 4.5); sonraki[i] = t + rr.integers(15, 45)
        konum += np.c_[hiz * np.cos(aci), hiz * np.sin(aci)]
        for i in range(N):
            if konum[i, 0] < 60 or konum[i, 0] > en - 60:
                aci[i] = np.pi - aci[i]; konum[i, 0] = np.clip(konum[i, 0], 60, en - 60)
            if konum[i, 1] < 70 or konum[i, 1] > boy - 70:
                aci[i] = -aci[i]; konum[i, 1] = np.clip(konum[i, 1], 70, boy - 70)
        kutu = np.c_[konum[:, 0] - kw / 2, konum[:, 1] - kh / 2, konum[:, 0] + kw / 2, konum[:, 1] + kh / 2]
        gt.append((np.arange(1, N + 1), kutu.copy(), np.ones(N, int), np.ones(N, int)))
        for i in range(N):
            if ortulu[i] == 0 and rr.random() < 0.02:
                ortulu[i] = rr.integers(6, 16)                             # tespit yok: örtülme
        gorunur = ortulu == 0
        ortulu = np.maximum(ortulu - 1, 0)
        det_k.append(kutu[gorunur] + rr.normal(0, sigma, (gorunur.sum(), 4)))
        det_s.append(np.full(gorunur.sum(), 0.9))
    return gt, det_k, det_s

def dans_calistir(fabrika, tohumlar=(0, 1, 2, 3, 4), sigma=2.0):
    sonuc = []
    for sd in tohumlar:
        gt, dk, ds = dans_sahnesi(sd, sigma=sigma)
        tr = fabrika()
        cik = [tr.adim(dk[t], ds[t], I23) for t in range(len(gt))]
        sonuc.append(degerlendir(gt, [(c[:, 4].astype(int), c[:, :4]) for c in cik]))
    return birlestir(sonuc), sonuc
```

```
sahne: 12 nesne, 400 kare, 640 x 360; her 15-45 karede ani yön ve hız değişimi; her kare %2 olasılıkla 6-15 kare örtülme; gözlem gürültüsü 2 piksel; 5 tohum
kare başına ortalama tespit 9.85 / 12 (GT)
SORT (OC bayrakları kapalı)  MOTA  79.54 IDF1  60.60 HOTA  58.06 DetA  75.57 AssA  44.61 IDSW   140 FP      3 FN   4767
+ ORU                        MOTA  79.57 IDF1  60.32 HOTA  57.84 DetA  75.71 AssA  44.19 IDSW   136 FP      3 FN   4763
+ OCM                        MOTA  79.60 IDF1  59.95 HOTA  58.40 DetA  75.98 AssA  44.89 IDSW   123 FP      1 FN   4773
+ OCR                        MOTA  80.08 IDF1  69.38 HOTA  62.85 DetA  75.86 AssA  52.07 IDSW   103 FP      3 FN   4675
ORU + OCM                    MOTA  79.59 IDF1  59.96 HOTA  58.37 DetA  76.08 AssA  44.78 IDSW   124 FP      2 FN   4772
OC-SORT (ORU + OCM + OCR)    MOTA  80.11 IDF1  69.23 HOTA  63.04 DetA  76.38 AssA  52.03 IDSW    91 FP      2 FN   4680
ByteTrack (Ders 0032)        MOTA  80.41 IDF1  65.92 HOTA  61.93 DetA  76.35 AssA  50.24 IDSW   110 FP      3 FN   4589
OC-SORT - SORT: HOTA +4.98, AssA +7.43, IDF1 +8.62, IDSW -49
tohum başına HOTA (SORT / OC-SORT): 62.6 / 59.6 ; 61.8 / 68.7 ; 58.2 / 63.8 ; 55.8 / 61.6 ; 51.2 / 61.1
gözlem gürültüsü taraması (aynı sahne; OCM yön gürültüsüne duyarlıdır):
sigma = 1 piksel  SORT             MOTA  79.70 IDF1  62.12 HOTA  61.24 DetA  77.82 AssA  48.19 IDSW   118 FP      4 FN   4750
sigma = 1 piksel  OC-SORT          MOTA  80.25 IDF1  72.46 HOTA  67.16 DetA  78.31 AssA  57.60 IDSW    71 FP      0 FN   4668
sigma = 1 piksel  OC-SORT, OCM kapalı MOTA  80.16 IDF1  70.94 HOTA  65.63 DetA  78.09 AssA  55.15 IDSW    88 FP      4 FN   4670
sigma = 2 piksel  SORT             MOTA  79.54 IDF1  60.60 HOTA  58.06 DetA  75.57 AssA  44.61 IDSW   140 FP      3 FN   4767
sigma = 2 piksel  OC-SORT          MOTA  80.11 IDF1  69.23 HOTA  63.04 DetA  76.38 AssA  52.03 IDSW    91 FP      2 FN   4680
sigma = 2 piksel  OC-SORT, OCM kapalı MOTA  80.08 IDF1  69.05 HOTA  62.62 DetA  76.00 AssA  51.60 IDSW   103 FP      3 FN   4675
sigma = 4 piksel  SORT             MOTA  79.28 IDF1  57.95 HOTA  53.48 DetA  71.24 AssA  40.16 IDSW   179 FP     10 FN   4784
sigma = 4 piksel  OC-SORT          MOTA  79.58 IDF1  62.10 HOTA  54.13 DetA  71.02 AssA  41.25 IDSW   180 FP     12 FN   4708
sigma = 4 piksel  OC-SORT, OCM kapalı MOTA  79.80 IDF1  64.03 HOTA  56.52 DetA  71.49 AssA  44.68 IDSW   147 FP      7 FN   4695
```

Okuma. OC-SORT, SORT'a göre HOTA +4,98, AssA +7,43, IDF1 +8,62, IDSW −49 (140 → 91); beş tohumun dördünde HOTA artar, birinde (tohum 0: 62,6 → 59,6) düşer. Kazancın kaynağı bileşenlere bakınca açıktır: tek başına OCR +4,79 HOTA (IDSW 103); ORU tek başına −0,22 (IDSW 136); OCM tek başına +0,34 (IDSW 123). ORU yalnız yeniden eşleşmede çalışır; yeniden eşleşmeyi ise OCR sağlıyor, bu yüzden üçü birlikte en iyisi (63,04). ByteTrack (61,93, IDSW 110) OC-SORT'a yakın ama onun altındadır; ByteTrack FN'si daha düşüktür (4589 / 4680); bu sahnede skor hep 0,9 olduğundan ikinci aşama devreye girmez, fark Kalman durumunun ve eşleme kurallarının farkından gelir (ayrıştırmadık).

Gürültü taraması OCM'nin sınırını gösterir: *σ* = 1 pikselde OCM açıkken HOTA 67,16, kapalıyken 65,63 (+1,53); *σ* = 2'de 63,04 / 62,62 (+0,42); *σ* = 4'te 54,13 / 56,52 (−2,39, IDF1 62,10 / 64,03, IDSW 180 / 147). Gürültü arttıkça yön terimi önce yararı yitirir, sonra zarar verir; bu bölüm 4'teki √2 *σ*/(*v* Δ*t*) türetmesinin doğrudan sonucudur.

![Solda ORU ile ORU'suz yeniden görüldükten sonraki karelerde tahmin RMSE'si; ortada yön tahmini std'sinin gözlemler arası kareye göre Monte Carlo ve kapalı formülle karşılaştırması; sağda sentetik dans sahnesinde izci bileşenlerinin HOTA'sı ve kimlik değişim sayısı](gorsel/k6-sek-04.png)

*Şekil 4. Sol: ORU, yeniden görüldükten sonraki ilk karelerde tahmin hatasını azaltır (bölüm 6, Monte Carlo). Orta: yön gürültüsü Δ*t* ile √2 *σ*/(*v* Δ*t*) gibi azalır. Sağ: sentetik dansta bileşenler; kazancın büyük kısmı OCR'dendir (eksen 53'ten başlar).*

#### 7. MOT17: değerlendirme işlevleri ve ana karşılaştırma

`calistir`, bir izci fabrikasını yedi diziye uygular (her dizi için yeni izci) ve her kare için `adim(kutu, skor, A)` çağırır; `A` o karenin kamera matrisidir (kamera kullanmayan izciler yok sayar). `yaz` sonucu üç grup için basar.

```
def satir_k(ad, r, g=32):
    return "%-*s MOTA %6.2f IDF1 %6.2f HOTA %6.2f DetA %6.2f AssA %6.2f IDSW %5d FP %6d FN %6d" % (
        g, ad, 100 * r["c"]["MOTA"], 100 * r["i"]["IDF1"], 100 * r["h"]["HOTA"], 100 * r["h"]["DetA"].mean(),
        100 * r["h"]["AssA"].mean(), r["c"]["IDSW"], r["c"]["FP"], r["c"]["FN"])

def calistir(fabrika, seqler, kamera=None):
    sonuc, sure_, kare = {}, 0.0, 0
    for s in seqler:
        tr = fabrika()
        t0 = time.perf_counter()
        cik = []
        for t, (bx, cf) in enumerate(DET[s]):
            cik.append(tr.adim(bx, cf, (kamera or CMC)[s][t]))
        sure_ += time.perf_counter() - t0; kare += len(cik)
        sonuc[s] = degerlendir(GT[s], [(c[:, 4].astype(int), c[:, :4]) for c in cik])
    return sonuc, sure_, kare

def yaz(ad, fabrika, gruplar=("statik", "hareketli", "hepsi"), kamera=None, seqler=SEQ):
    r, sure_, kare = calistir(fabrika, seqler, kamera)
    SONUC[ad] = r
    for g in gruplar:
        ss = {"statik": STATIK, "hareketli": HAREKETLI, "hepsi": SEQ}[g]
        ss = [s for s in ss if s in r]
        if not ss:
            continue
        print(satir_k("%s [%s]" % (ad, g), birlestir([r[s] for s in ss]), 46) + ("  kare/sn %5.0f" % (kare / sure_) if g == gruplar[-1] else ""))
    return r

def grup(ad, g):
    ss = {"statik": STATIK, "hareketli": HAREKETLI, "hepsi": SEQ}[g]
    return birlestir([SONUC[ad][s] for s in ss])
```

```
aynı YOLO11n tespitleri; statik: 02, 04, 09 (2175 kare) ; hareketli: 05, 10, 11, 13 (3141 kare)
ByteTrack (Ders 0032) [statik]                 MOTA  42.29 IDF1  52.97 HOTA  44.93 DetA  40.43 AssA  50.25 IDSW   139 FP   6041 FN  35061
ByteTrack (Ders 0032) [hareketli]              MOTA  39.01 IDF1  48.27 HOTA  39.97 DetA  37.09 AssA  43.80 IDSW   219 FP   3654 FN  21033
ByteTrack (Ders 0032) [hepsi]                  MOTA  41.10 IDF1  51.28 HOTA  43.19 DetA  39.20 AssA  48.07 IDSW   358 FP   9695 FN  56094  kare/sn  1033
BoT KF (x,y,w,h), CMC yok [statik]             MOTA  43.71 IDF1  54.33 HOTA  46.18 DetA  41.22 AssA  52.07 IDSW   123 FP   5808 FN  34298
BoT KF (x,y,w,h), CMC yok [hareketli]          MOTA  39.20 IDF1  48.82 HOTA  40.43 DetA  37.59 AssA  44.20 IDSW   218 FP   3796 FN  20815
BoT KF (x,y,w,h), CMC yok [hepsi]              MOTA  42.07 IDF1  52.34 HOTA  44.17 DetA  39.88 AssA  49.39 IDSW   341 FP   9604 FN  55113  kare/sn   799
BoT-SORT (KF + CMC seyrek akış) [statik]       MOTA  43.72 IDF1  54.33 HOTA  46.15 DetA  41.22 AssA  52.00 IDSW   120 FP   5799 FN  34303
BoT-SORT (KF + CMC seyrek akış) [hareketli]    MOTA  40.44 IDF1  52.40 HOTA  43.01 DetA  38.40 AssA  48.68 IDSW   149 FP   3530 FN  20643
BoT-SORT (KF + CMC seyrek akış) [hepsi]        MOTA  42.52 IDF1  53.63 HOTA  45.05 DetA  40.18 AssA  50.91 IDSW   269 FP   9329 FN  54946  kare/sn   730
SORT (OC bayrakları kapalı) [statik]           MOTA  41.11 IDF1  53.54 HOTA  43.92 DetA  36.79 AssA  52.65 IDSW   148 FP   2020 FN  39915
SORT (OC bayrakları kapalı) [hareketli]        MOTA  39.10 IDF1  46.60 HOTA  38.33 DetA  35.17 AssA  42.22 IDSW   289 FP   1721 FN  22859
SORT (OC bayrakları kapalı) [hepsi]            MOTA  40.38 IDF1  51.00 HOTA  41.98 DetA  36.17 AssA  49.05 IDSW   437 FP   3741 FN  62774  kare/sn  1583
OC-SORT (ORU + OCM + OCR) [statik]             MOTA  41.07 IDF1  52.61 HOTA  43.11 DetA  36.79 AssA  50.74 IDSW   146 FP   2054 FN  39910
OC-SORT (ORU + OCM + OCR) [hareketli]          MOTA  39.07 IDF1  46.95 HOTA  38.64 DetA  35.24 AssA  42.94 IDSW   280 FP   1834 FN  22767
OC-SORT (ORU + OCM + OCR) [hepsi]              MOTA  40.34 IDF1  50.54 HOTA  41.55 DetA  36.20 AssA  48.04 IDSW   426 FP   3888 FN  62677  kare/sn   860
IDSW / 1000 GT kutusu (hepsi): ByteTrack 3.19  BoT-SORT 2.40  OC-SORT 3.79
Ders 0032 çıktısıyla tutarlılık (aynı üç dizi, aynı tespitler): HOTA 44.925 (0032: 44,925), IDF1 52.974 (52,974), IDSW 139 (139)
```

Okuma (bütün sayılar yukarıdaki çıktıdadır).

- **Temel çizgi doğru.** ByteTrack bu betikte, Ders 0032'nin üç dizisinde HOTA 44,925, IDF1 52,974, IDSW 139 verir: Ders 0032 çıktısıyla birebir.
- **(*x*, *y*, *w*, *h*) durumu** ByteTrack'in (*u*, *v*, *γ*, *h*) durumuna göre statik dizilerde HOTA 44,93 → 46,18, IDF1 52,97 → 54,33, IDSW 139 → 123; hareketli dizilerde 39,97 → 40,43, IDSW 219 → 218. Kazanç küçük ve karışıktır: durum değişikliği gürültü ölçeklemesi, başlangıç kovaryansı ve oran durumundaki farkı birlikte değiştirir; hangisinin payı olduğunu ayırmadık.
- **Kamera telafisi** hareketli dizilerde HOTA 40,43 → 43,01 (+2,58), IDF1 48,82 → 52,40, IDSW 218 → 149; statik dizilerde etkisiz (46,18 → 46,15, IDSW 123 → 120).
- **OC-SORT, SORT'a göre** yalnız bir puana yakın düşük (HOTA 41,98 → 41,55 hepsi), IDSW 437 → 426. Statik grupta HOTA 43,92 → 43,11 (AssA 52,65 → 50,74); hareketli grupta 38,33 → 38,64.
- **Sıralama** (hepsi, HOTA): BoT-SORT 45,05 > ByteTrack 43,19 > OC-SORT (*τ* = 0,5) 41,55. Kimlik değişimi 1000 GT kutusunda: 2,40 / 3,19 / 3,79. Bu, eşit olmayan zemindedir (aşağıya bak).
- **İzci hızı:** BoT-SORT 730, ByteTrack 1033, OC-SORT 860, SORT 1583 kare/sn (bölüm 9 çıktısı; süre yükü diğer işlemlerle paylaşılan makinede ölçüldü ve koşudan koşuya değişir). Hepsi YOLO11n'den (81,7 kare/sn) hızlıdır; ama telafinin kamera hareketi kestirimi 26,9 ms/kare ile YOLO11n'in kendisinden (12,2 ms/kare) pahalıdır. Uçtan uca kare süresi izciyle değil kestirimle belirlenir.

```
MOT17-02  HOTA  31.81 ->  31.62 (-0.19) ; IDF1  35.96 ->  35.92 (-0.04) ; IDSW   39 ->   36 ; MOTA  26.11 ->  26.16
MOT17-04  HOTA  50.60 ->  50.61 (+0.00) ; IDF1  60.28 ->  60.28 (+0.00) ; IDSW   45 ->   45 ; MOTA  48.68 ->  48.69
MOT17-09  HOTA  45.63 ->  45.61 (-0.02) ; IDF1  53.64 ->  53.60 (-0.03) ; IDSW   39 ->   39 ; MOTA  60.68 ->  60.56
MOT17-05  HOTA  36.20 ->  37.68 (+1.48) ; IDF1  46.08 ->  48.03 (+1.95) ; IDSW   91 ->   66 ; MOTA  27.99 ->  30.61
MOT17-10  HOTA  36.96 ->  44.44 (+7.48) ; IDF1  46.97 ->  58.12 (+11.15) ; IDSW   73 ->   32 ; MOTA  43.10 ->  44.73
MOT17-11  HOTA  53.05 ->  51.57 (-1.48) ; IDF1  60.21 ->  57.08 (-3.13) ; IDSW   22 ->   22 ; MOTA  53.55 ->  53.52
MOT17-13  HOTA  33.47 ->  35.39 (+1.92) ; IDF1  41.78 ->  43.75 (+1.97) ; IDSW   32 ->   29 ; MOTA  29.91 ->  30.94
```

Dizi başına etki: telafi 10'da HOTA +7,48 (IDSW 73 → 32), 05'te +1,48, 13'te +1,92; fakat 11'de −1,48 (IDF1 −3,13, IDSW 22 → 22) çıktı, oysa GT IoU'su orada da yükselmişti (0,9028 → 0,9378). Nedenini bulmadık; kamera ölçek değişimi küçüktür (ortalama 1,0018). Tek dizide terslik, "telafi hareketli kamerada her zaman kazançtır" demenin yerine "ortalamada kazançtır, dizi başına değişir" demenin gerekçesidir.

#### 8. OC-SORT bileşen ablasyonu

Temel çizgi: SORT (bayraklar kapalı, *τ* = 0,5): HOTA 41,98. Her bileşen ayrı ayrı ve ikili açılır.

```
OC + ORU [statik]                              MOTA  41.09 IDF1  53.52 HOTA  43.91 DetA  36.78 AssA  52.64 IDSW   146 FP   2026 FN  39930
OC + ORU [hareketli]                           MOTA  39.04 IDF1  46.58 HOTA  38.32 DetA  35.16 AssA  42.20 IDSW   296 FP   1731 FN  22866
OC + ORU [hepsi]                               MOTA  40.34 IDF1  50.98 HOTA  41.97 DetA  36.16 AssA  49.04 IDSW   442 FP   3757 FN  62796  kare/sn  1360
OC + OCM [statik]                              MOTA  40.99 IDF1  51.73 HOTA  42.79 DetA  36.76 AssA  50.03 IDSW   173 FP   2030 FN  39965
OC + OCM [hareketli]                           MOTA  38.97 IDF1  45.29 HOTA  37.78 DetA  35.12 AssA  41.10 IDSW   304 FP   1713 FN  22903
OC + OCM [hepsi]                               MOTA  40.26 IDF1  49.38 HOTA  41.05 DetA  36.14 AssA  46.96 IDSW   477 FP   3743 FN  62868  kare/sn   917
OC + OCR [statik]                              MOTA  41.15 IDF1  53.40 HOTA  43.95 DetA  36.81 AssA  52.69 IDSW   136 FP   2036 FN  39886
OC + OCR [hareketli]                           MOTA  39.20 IDF1  47.76 HOTA  38.95 DetA  35.32 AssA  43.51 IDSW   268 FP   1816 FN  22742
OC + OCR [hepsi]                               MOTA  40.44 IDF1  51.34 HOTA  42.20 DetA  36.24 AssA  49.50 IDSW   404 FP   3852 FN  62628  kare/sn  1405
OC ORU + OCM [statik]                          MOTA  40.99 IDF1  51.71 HOTA  42.78 DetA  36.75 AssA  50.01 IDSW   175 FP   2029 FN  39968
OC ORU + OCM [hareketli]                       MOTA  38.90 IDF1  45.23 HOTA  37.78 DetA  35.12 AssA  41.10 IDSW   308 FP   1727 FN  22913
OC ORU + OCM [hepsi]                           MOTA  40.23 IDF1  49.34 HOTA  41.04 DetA  36.13 AssA  46.94 IDSW   483 FP   3756 FN  62881  kare/sn   844
OC OCM, en az 2 piksel yer değiştirme [statik] MOTA  41.08 IDF1  51.63 HOTA  42.53 DetA  36.76 AssA  49.41 IDSW   148 FP   2046 FN  39909
OC OCM, en az 2 piksel yer değiştirme [hareketli] MOTA  39.09 IDF1  47.05 HOTA  38.66 DetA  35.12 AssA  43.11 IDSW   278 FP   1834 FN  22762
OC OCM, en az 2 piksel yer değiştirme [hepsi]  MOTA  40.36 IDF1  49.95 HOTA  41.17 DetA  36.14 AssA  47.25 IDSW   426 FP   3880 FN  62671  kare/sn   864
```

Okuma (hepsi, HOTA / IDSW): ORU 41,97 / 442 (etkisiz); OCM 41,05 / 477 (HOTA −0,93, IDSW +40, zararlı); OCR 42,20 / 404 (+0,22, IDSW −33); ORU + OCM 41,04 / 483; üçü birden 41,55 / 426. Yer değiştirmesi 2 pikselden az olan izlerde OCM'yi kapatmak (makalede yok) zararı küçültür ama gidermez (41,17 / 426). OCM gerçek veride zararlıdır; sentetik sahnenin *σ* = 4 satırıyla aynı yönde. Bölüm 5'in ölçümü nedenini gösterir: YOLO11n'in kareler arası gürültüsü, yaya yer değiştirmesi *v* Δ*t* ≈ 6 pikselin yanında yön bilgisini baskılar. OC-SORT makalesi de MOT17-val'da OCM'nin etkisinin ihmal edilebilir olduğunu söyler (Tablo 5: 66,3 → 66,4 HOTA), yalnız DanceTrack'te belirgindir (48,5 → 52,1).

#### 9. Ek ablasyonlar: telafi türü ve eşik

```
hareketli diziler (05, 10, 11, 13): CMC türü
BoT-SORT, CMC yok [hareketli]                  MOTA  39.20 IDF1  48.82 HOTA  40.43 DetA  37.59 AssA  44.20 IDSW   218 FP   3796 FN  20815  kare/sn  1335
BoT-SORT, seyrek akış [hareketli]              MOTA  40.44 IDF1  52.40 HOTA  43.01 DetA  38.40 AssA  48.68 IDSW   149 FP   3530 FN  20643  kare/sn   973
BoT-SORT, ECC [hareketli]                      MOTA  40.53 IDF1  51.29 HOTA  42.20 DetA  38.53 AssA  46.72 IDSW   156 FP   3559 FN  20568  kare/sn   993
BoT-SORT yalnız konumu telafi eder (M yerine birim, yalnız T): w, h ve hız dönmez
BoT-SORT, yalnız öteleme [hareketli]           MOTA  40.17 IDF1  50.59 HOTA  41.72 DetA  38.25 AssA  45.99 IDSW   162 FP   3675 FN  20592  kare/sn  1012
tespit eşiği taraması (yüksek eşik tau; hepsi): OC-SORT ve BoT-SORT
OC-SORT tau 0.3 [hepsi]                        MOTA  44.41 IDF1  52.65 HOTA  43.53 DetA  41.66 AssA  46.06 IDSW   838 FP   9377 FN  52210  kare/sn   617
OC-SORT tau 0.4 [hepsi]                        MOTA  43.20 IDF1  51.14 HOTA  42.37 DetA  39.25 AssA  46.25 IDSW   613 FP   6051 FN  57121  kare/sn   733
OC-SORT tau 0.6 [hepsi]                        MOTA  36.05 IDF1  47.14 HOTA  39.50 DetA  32.17 AssA  48.75 IDSW   349 FP   2348 FN  69112  kare/sn  1000
SORT (OC kapalı) tau 0.3 [hepsi]               MOTA  44.58 IDF1  52.69 HOTA  43.68 DetA  41.62 AssA  46.42 IDSW   742 FP   9120 FN  52378  kare/sn  1015
BoT-SORT yuksek 0.4 [hepsi]                    MOTA  44.17 IDF1  55.77 HOTA  46.00 DetA  43.48 AssA  49.26 IDSW   442 FP  15038 FN  47214  kare/sn   535
BoT-SORT yuksek 0.5 [hepsi]                    MOTA  44.65 IDF1  55.07 HOTA  45.52 DetA  42.70 AssA  49.03 IDSW   354 FP  11530 FN  50268  kare/sn   612
```

Okuma. **Telafi türü** (hareketli diziler, HOTA / IDSW): yok 40,43 / 218; seyrek akış 43,01 / 149; ECC 42,20 / 156; yalnız öteleme (dönme, ölçek ve hız dönüşümü yok) 41,72 / 162. Seyrek akış ECC'den 0,8 puan iyi ve daha ucuzdur; yalnız öteleme tam dönüşümün kazancının yaklaşık %50'sini verir (1,29 / 2,58 puan), yani *M*'yi durum ve kovaryansa uygulamak ötelemeden anlamlı fazlasını getirir (tek tohum). **Eşik** (hepsi): OC-SORT *τ* = 0,3, 0,4, 0,5, 0,6 için HOTA 43,53, 42,37, 41,55, 39,50; *τ* düştükçe artar, çünkü YOLO11n kutularının yarıdan fazlası 0,6'nın altında skor alır (Ders 0032, bölüm 6: 38 824/68 294). *τ* = 0,3'te SORT temel çizgisi 43,68 HOTA verir: OC-SORT bileşenleri bu eşikte SORT'u geçmez (43,53 < 43,68); fark eşiğin ve kullanılan kutu kümesinin farkıdır, bileşenlerin değil. BoT-SORT yüksek eşiği 0,4 ve 0,5'te HOTA 46,00 ve 45,52 (varsayılan 0,6: 45,05). Bu taramalar test dizilerindedir ve ayar değildir.

#### 10. Ultralytics ve diğer kütüphaneler

Ultralytics (bu makinede 8,4,223) `cfg/trackers/` altında `botsort.yaml`, `bytetrack.yaml`, `ocsort.yaml` (ve `deepocsort.yaml`, `fasttrack.yaml`, `tracktrack.yaml`) taşır; `model.track(kaynak, tracker="botsort.yaml")` ile seçilir. `botsort.yaml`: `gmc_method: sparseOptFlow` (`orb`, `sift`, `ecc`, `none` da var), `with_reid: False`, `proximity_thresh: 0.5` (makaledeki *θ*ᵢₒᵤ), `appearance_thresh: 0.8` (dosyada benzerlik eşiği olarak açıklanır), `match_thresh: 0.8`, `track_high_thresh: 0.25`, `track_low_thresh: 0.1`, `track_buffer: 30`. İz sınıfı `BOTrack`, durum olarak `KalmanFilterXYWH` kullanır. `ocsort.yaml`: `delta_t: 3`, `inertia: 0.2` (makaledeki *λ*), `use_byte: False`. Varsayılan eşikleri (0,25) bu derste kullandığımızdan düşüktür; eşik, dedektöre göre ayarlanacak bir değerdir. Ultralytics izcilerini bu derste çalıştırmadık; yapılandırmaları kurulu paketten okuduk. `supervision` kurulu değildir ve denenmedi.

#### 11. Hangi sahnede hangisi

![Tablo](gorsel/k6-tab-01.png)

### Sık yapılan hatalar

**Hata 1: Dönüşümün yönünü doğrulamamak.** Belirti: kamera telafisi açıkken kimlik değişimi azalmıyor, hatta artıyor. Neden: kestirim *k* − 1 → *k* mi, *k* → *k* − 1 mi? Ters yön, telafiyi tersine çevirir: gerçek kayma *t* ise tahmin kutusu 2*t* kadar yanlış yere gider. 40×100 kutuda *t* = 10 piksel için telafisiz IoU 0,6, yanlış yönlü telafiyle 20 piksellik hata ⇒ IoU 0,3333: hiç telafi etmemekten kötü. ECC'de bu karışıklık kolaydır: `findTransformECC(şablon, girdi)` şablon koordinatından girdi koordinatına giden matrisi verir. Düzeltme: kestirimi bilinen bir dönüşümle sına (bölüm 1: `cv2.warpAffine` ile 0,008 ve 0,018 fark), sonra hareketli bir dizide GT kutusunu taşıyarak IoU'nun yükseldiğini gör (bölüm 2).

**Hata 2: Kamera telafisini her sahnede kazanç saymak.** Belirti: statik güvenlik kamerasında CMC açıldı, 27 ms/kare ek maliyet geldi, metrik kıpırdamadı. Bu derste statik dizilerde HOTA 46,18 → 46,15 (02, 04, 09'da −0,19, 0,00, −0,02); tahmin edilen hareket 0,1-0,2 piksel/kare gürültüdür ve 02'de GT IoU'sunu düşürdü (0,9666 → 0,9595). Hareketli dizilerde bile dizi başına değişir: 10'da +7,48, 13'te +1,92, 05'te +1,48, 11'de −1,48 HOTA. Düzeltme: kamera hareketi tahminini bir eşikle ya da kendi videonda dizi başına ölç; statik kamerada kapat.

**Hata 3: Telafide yalnız ötelemeyi uygulamak.** Belirti: telafi var ama kazanç yarıya iniyor. Neden: kamera döndüğünde ya da yakınlaştığında hız ve genişlik/yükseklik de değişir; *M̃* bunları taşır, yalnız *T̃* taşımaz. Bu derste hareketli dizilerde yalnız öteleme HOTA 41,72 (IDSW 162), tam dönüşüm 43,01 (IDSW 149), telafisiz 40,43 (IDSW 218): ötelemenin payı kazancın yarısıdır. Düzeltme: *x̂*′ = *M̃x̂* + *T̃* ve *P*′ = *M̃PM̃*ᵀ birlikte uygula (denklem 7-8); kovaryansı unutursan kapı filtrenin yeni belirsizliğini görmez.

**Hata 4: OCM'yi gözlem gürültüsüne bakmadan açmak.** Belirti: OC-SORT, SORT'tan kötü çıkıyor. Neden: yön gürültüsü √2 *σ*/(*v* Δ*t*); yer değiştirme *v* Δ*t* gürültü düzeyine yaklaşınca yön anlamsızdır. Bu derste MOT17'de (YOLO11n, *σ* ≈ 3 piksel, yayalar ∼ 2 piksel/kare) OCM tek başına HOTA 41,98 → 41,05, IDSW 437 → 477 verdi; sentetik sahnede *σ* = 4 pikselde OCM'li HOTA 54,13, OCM'siz 56,52 (*σ* = 1'de tersine +1,53). Düzeltme: *σ*'yı ve tipik *v* Δ*t*'yi ölç (bölüm 2b); Δ*t*'yi büyüt ya da *λ*'yı düşür; makale de OCM'nin MOT17'de etkisinin ihmal edilebilir olduğunu, DanceTrack'te (hızlı, doğrusal olmayan hareket) belirgin olduğunu söyler.

**Hata 5: ORU'yu tek başına kazanç saymak.** Belirti: ORU açıldı, hiçbir şey değişmedi. Neden: ORU yalnız izin *yeniden eşleştiği* karede çalışır; yeniden eşleşmeyi kolaylaştıran OCR'dir. ORU tek başına sentetik dansta HOTA 58,06 → 57,84, MOT17'de 41,98 → 41,97; OCR tek başına +4,79 ve +0,22. Üçü birlikte sentetik sahnede 63,04. Düzeltme: bileşenleri tek tek ve ikili aç (bölüm 6 ve 8); kazanç makalede olduğu gibi ORU ve OCR'nin etkileşiminden gelir.

**Hata 6: Takipçileri farklı tespit eşikleriyle kıyaslamak.** Belirti: "OC-SORT, ByteTrack'ten kötü". Neden: OC-SORT burada yalnız *τ* = 0,5 üstü kutuları görür; ByteTrack ve BoT-SORT 0,1 üstünü de. HOTA (hepsi): OC-SORT *τ* = 0,5: 41,55; *τ* = 0,3: 43,53; ByteTrack 43,19; aynı *τ* = 0,3'te SORT temel çizgisi 43,68. Eşik tek başına 2 puan oynatır; bileşenlerin etkisinden büyüktür. Düzeltme: eşik taraması (bölüm 9) ve her yöntemi kendi eşiğinde, ayrı bir doğrulama dizisinde seç.

**Hata 7: Makale rakamlarını kendi tespitlerine taşımak.** Belirti: "OC-SORT DanceTrack'te +6,7 HOTA veriyor, bizde de verir". Neden: makale rakamı (54,6 / 47,9) DanceTrack'te, YOLOX tespitleriyle, doğrusal olmayan harekette alınmıştır. Burada MOT17'de OC-SORT, SORT'a göre −0,43 HOTA; sentetik doğrusal olmayan sahnede +4,98. Aynı yöntemin kazancı veri ve dedektörle değişir. Düzeltme: makale rakamını yön olarak oku, kendi verinde (ya da ona benzeyen bir sentetik sahnede) aynı ablasyonu koş.

**Hata 8: Ağırlıklı toplamla ReID birleştirmek ve izci hızını yalnız izciyle saymak.** Belirti 1: görünümü benzeyen ama uzaktaki kişi eşleşiyor. Neden: *C* = 0,98 *d*ᶜᵒˢ + 0,02 *d*ⁱᵒᵘ ile *d*ⁱᵒᵘ = 0,95 ve *d*ᶜᵒˢ = 0,08 olan çift 0,0974 maliyet alır ve gerçek eşi (0,203) yener (Elle örnek B). Düzeltme: yakınlık kapısı ve min (denklem 12-13). Belirti 2: "BoT-SORT, ByteTrack kadar hızlı". Neden: izci süresi (730 / 1033 kare/sn) kamera hareketi kestirimini içermez; kestirim 26,9 ms/kare, YOLO11n'in kendisi 12,2 ms/kare. Düzeltme: uçtan uca kare süresini ölç (tespit + kamera + izci).

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Kalman tahmini `x̂_(k|k−1) = (200; 100; 30; 80; 3; −1; 0; 0)` (sıra `x_c, y_c, w, h, ẋ_c, ẏ_c, ẇ, ḣ`). Kamera %10 yakınlaştı ve kaydı: *M* = 1,1 *I*, *T* = (−20; 5). BoT-SORT telafisinden sonra *x̂*′ nedir?

a) (220; 110; 33; 88; 3,3; −1,1; 0; 0)

b) (200; 115; 33; 88; 3,3; −1,1; 0; 0)

c) (200; 115; 33; 88; 3; −1; 0; 0)

d) (200; 115; 30; 80; 3,3; −1,1; 0; 0)

**Soru 2.** BoT-SORT birleşiminde *θ*ᵢₒᵤ = 0,5, `θ_emb = 0,25`. Bir iz-tespit çiftinde *d*ⁱᵒᵘ = 0,6 ve *d*ᶜᵒˢ = 0,2. Maliyet *C* kaçtır?

a) 0,1

b) 0,4

c) 0,6

d) 0,8

**Soru 3.** Bir iz *t*₁ = 10'da *z* = 100 olarak son kez gözlendi ve *t*₂ = 16'da *z* = 130 ile yeniden eşleşti. ORU kaç sanal gözlemle yeniden güncelleme yapar ve *t* = 13'teki sanal gözlem nedir? (Sabit hızlı sanal yörünge.)

a) 5 gözlem; *z̃*₁₃ = 115

b) 6 gözlem; *z̃*₁₃ = 115

c) 5 gözlem; *z̃*₁₃ = 113

d) 5 gözlem; *z̃*₁₃ = 130

**Soru 4.** OCM'de nesne 2 piksel/kare gidiyor, gözlem gürültüsü *σ* = 1 piksel, hareket doğrusal. Yönü iki gözlemden kestirirken gözlemler arası kare Δ*t* 1'den 3'e çıkarılırsa yön tahmininin std'si ne olur?

a) √3 kat azalır

b) Değişmez; yön yalnız *σ*'ya bağlıdır

c) 9 kat azalır

d) 3 kat azalır; 0,707 rad'dan 0,236 rad'a

**Soru 5.** OC-SORT'un OCR adımı hangi kutuyla, neyle eşleme dener ve eşleşen iz için ne olur?

a) İzin Kalman tahmin kutusuyla eşleşmeyen tespitleri eşler; ORU gerekmez

b) İzin son gözlem kutusuyla kalan tespitleri IoU ile eşler; eşleşen iz yeniden etkinleşir ve ORU tetiklenir

c) İzin ReID özniteliğiyle düşük skorlu kutuları eşler

d) Eşleşmeyen tespitlerden yeni iz açar ve eski izi siler

### Kendin yap

1. **Telafi ve IoU.** Kalman tahmini *x̂* = (420; 260; 50; 120; −2; 1; 0; 0); dönüşüm `M = [0,98 0,03; −0,03 0,98]`, *T* = (−18; 9). Gerçek tespit (374; 194; 428; 312). Telafili *x̂*′ durumunu, telafisiz ve telafili IoU'yu bul. **Cevap:**  `x_c′ = 0,98·420 + 0,03·260 − 18 = 411,6 + 7,8 − 18 = 401,4`. `y_c′ = −0,03·420 + 0,98·260 + 9 = −12,6 + 254,8 + 9 = 251,2`. *w*′ = 0,98·50 + 0,03·120 = 49 + 3,6 = 52,6; *h*′ = −0,03·50 + 0,98·120 = −1,5 + 117,6 = 116,1. Hız: *ẋ*′ = 0,98·(−2) + 0,03·1 = −1,93; *ẏ*′ = −0,03·(−2) + 0,98 = 1,04; *ẇ*′ = *ḣ*′ = 0. Kutu *x̂*: (395; 200; 445; 320); kutu *x̂*′: (375,1; 193,15; 427,7; 309,25). Telafisiz: kesişim (428 − 395)×(312 − 200) = 33×112 = 3696; alanlar 6000 ve 6372; birleşim 8676; IoU = 0,4260. Telafili: kesişim (427,7 − 375,1)×(309,25 − 194) = 52,6×115,25 = 6062,15; alanlar 6106,86 ve 6372; birleşim 6416,7; IoU = 0,9447. Bu örnekte telafisiz IoU (0,43) eşiklerin (0,2 ve 0,3) üstünde kalır; telafi eşleşme kararını değiştirmez ama IoU'yu 0,43'ten 0,94'e çıkarır. Kamera biraz daha kayarsa telafisiz iz eşik altına düşer ve izin kimliği kopar; telafili iz örtüşmeyi korur.
2. **ORU elle.** Tek boyutlu iz: *t*₁'de sonsal *x̂* = (10; 2), *P* = diag(1; 0,25); `F = [1 1; 0 1]`, *Q* = diag(0,1; 0,01), *R* = 1. *t*₂ = *t*₁ + 4'te *z*₂ = 12 ile yeniden görüldü (gerçek hız 0,5). Sanal gözlemleri yaz; ilk yeniden güncelleme adımını hesapla; ORU'lu ve sahte güncellemeli *t*₂ tahminini ve yeniliğini karşılaştır. **Cevap:**  `z̃_(t_1+1) = 10,5`, `z̃_(t_1+2) = 11`, `z̃_(t_1+3) = 11,5`. Birinci adım: tahmin *x̂* = (12; 2); `P^(−) = [1 + 0,25 + 0,1 0,25; 0,25 0,26] = [1,35 0,25; 0,25 0,26]`; *S* = 2,35; *K* = (0,5745; 0,1064); yenilik 10,5 − 12 = −1,5; yeni durum (12 − 0,8617; 2 − 0,1596) = (11,1383; 1,8404). Üç sanal adımdan sonra durum (12,4151; 1,2038); *t*₂ tahmini (13,619; 1,204), yenilik 12 − 13,619 = −1,619. Sahte güncelleme: dört tahmin adımı, durum (18; 2), *P*₁₁ = 5,54, yenilik 12 − 18 = −6, kazanç *K*₁ = 5,54/6,54 = 0,847. Güncelleme sonrası (12,917; 1,028) ve bir kare sonrası tahmin 13,945 (gerçek 12,5, hata 1,445); ORU'lu: güncelleme sonrası (12,771; 0,969), bir kare sonrası 13,739 (hata 1,239). ORU yeniliği −6'dan −1,619'a indirir ve *P*₁₁'i 1,10'da tutar; hız tahmini gerçeğe (0,5) daha yakındır (0,969 / 1,028).
3. **OCM'nin gürültü bütçesi.** Nesne 2 piksel/kare gidiyor, gözlem gürültüsü *σ* = 1,5 piksel, *λ* = 0,2. Δ*t* = 1, 3, 6 için yön std'sini (radyan) bul. İki aday arasındaki gerçek yön farkı 30° (0,5236 rad) ise hangi Δ*t*'de bu fark gürültüden büyüktür? OCM bu farkı maliyette ne kadar yansıtır; IoU'ları ne kadar yakın olan adaylar arasında karar verebilir? **Cevap:**  std = √2 *σ*/(*v* Δ*t*) = √2·1,5/(2 Δ*t*) = 1,0607/Δ*t*: Δ*t* = 1 için 1,061 rad, Δ*t* = 3 için 0,354 rad, Δ*t* = 6 için 0,177 rad. Birinci mertebe açılım Δ*t* = 1'de güvenilmez (açı std'si 1 rad'a yakın); orada yön neredeyse rastgeledir. 30° = 0,5236 rad: Δ*t* = 1'de farkın 0,49 katı gürültü (ayırt edilemez), Δ*t* = 3'te 1,48 katı, Δ*t* = 6'da 2,96 katı. Maliyet farkı *λ*·0,5236 = 0,1047; yani OCM yalnız IoU'ları 0,105'ten az farklı adaylar arasında kararı çevirir. Kalabalıkta ve eşit IoU'da (kesişen iki kişi) bu yeterlidir; IoU farkı büyükse yön terimi kararı değiştirmez. Δ*t* = 6 gürültüyü azaltır ama doğrusal hareket varsayımı 6 kare boyunca daha zor tutar; makale Δ*t* = 3 seçti.

## Konu 7: Proje: ByteTrack ve OC-SORT ile takip

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 0029).** MOTA, IDF1 ve HOTA aynı izde neden farklı şeyler ölçer?

**Soru 2 (Ders 0032 ve 0033).** ByteTrack'te ve OC-SORT'ta tespit eşiği *τ* ne iş yapar?

**Soru 3 (Ders 0021).** doğrulama kümesinden bir kararı neden test kümesinde de "doğrulamak" yanlıştır?

### Neden gerekli

Ders 0028-0033'te her yöntemi aynı yedi diziye, makaledeki ya da kendi varsayılan ayarıyla uyguladık. Bir ürünün takipçisini seçerken sorular başkadır.

- **Hangi sahnede çalışacak?** Yaya yoğunluğu, kamera hareketi ve ışık, hataların türünü belirler. Diziyi yoğunluk, kamera hareketi ve parlaklık gibi ölçülebilir niteliklerle seç ve belgele.
- **Gerçek GT nereden gelir?** Kendi kaydının izlerini birisi kare kare etiketlemelidir. Etiketleme maliyeti (anahtar kare aralığı) ile GT'nin doğruluğu arasında bir takas vardır; GT bozuksa metrik de bozuktur.
- **Ayar kimin üzerinde yapılır?** Eşik gibi bir parametreyi ayarladığın dizide ölçtüğün sayı iyimserdir. Ayar doğrulama dizilerinde, ölçüm test dizilerinde yapılır ve test ölçümü bir kez alınır.
- **Hatalar nereden gelir?** "IDF1 55,9" bir karar vermez. Kimlik değişimlerini nedenlerine ayırırsan (örtülme, kamera hareketi, benzer görünüm) hangi bileşene yatırım yapacağını görürsün.

Teslim edilecek çıktılar: takipçi başına IDF1 ve kimlik değişimi tablosu, eşik taraması grafiği, hata örnekleri videosu ve tek komutla çalışan takip ve değerlendirme betiği (TrackEval dahil).

**Veri ve yöntem üzerine açık notlar.**

- **Kendi kamera kaydın ve gerçek CVAT oturumu bu derste yok.** Bu makinede etiketli bir kayıt bulunmuyor ve CVAT çalıştırılmadı. CVAT dönüştürücüsü, CVAT'ın "video 1.1" XML'inin iz kipi yapısına göre yazıldı (`<track>` içinde `<box frame outside occluded keyframe xtl ytl xbr ybr>`); bu yapı CVAT belgelerinden bilinen biçimdir ve gerçek bir CVAT çıktısıyla denenmedi. Dönüştürücüyü MOT17-05'in GT'sinden ürettiğimiz XML ile bir tur çevirerek denedik (bölüm 2). Kendi kaydın için adımlar kod bölümünün sonundadır.
- **Veri MOT17'dir.** Resmî test dizilerinin GT'si herkese açık değildir; bu yüzden yedi eğitim dizisini (FRCNN klasörleri) ikiye böldük: doğrulama 02, 09, 10 (1779 kare); test 04, 05, 11, 13 (3537 kare). Dizi sayısı küçüktür: sonuçlar bir dizinin davranışına duyarlıdır (hata 4).
- **Tespitler Ders 0033'ün önbelleğindendir:** YOLO11n, `imgsz = 1280`, conf ≥ 0,1, yalnız yaya; 5316 kare, tespit 12,24 ms/kare. Ders 0021'in modelleri başka bir veri kümesine (305 kare, 18 klip) eğitildi ve MOT17 yayaları için uygun değildir; müfredattaki "Ders 0021 modeli" yerine Ders 0032 ve 0033'ün tespitleri kullanıldı. Bu betik GPU kullanmaz.
- **Takipçiler yalnız iki tanedir, kamera telafisi ve ReID yoktur.** ByteTrack (Ders 0032) ve OC-SORT (Ders 0033, bizim yazımız ve resmî koddan üç sapmasıyla; Ders 0033 "Veri ve yöntem" kutusu). BoT-SORT bu projede yok.
- **"Benzer görünüm" bayrağı bir ReID değildir:** kutunun HSV renk histogramlarının Bhattacharyya uzaklığıdır. Eşikler (10 piksel, 0,3, rastgele çiftin %25'lik dilimi) tanımdır, ayarlanmış değerler değildir. Bayrakların hepsi taban oranıyla birlikte okunur (matematik bölüm 6).
- **Tek koşu, sabit tohum.** Metrik sayıları koşudan koşuya aynıdır; `ms/kare` sayıları değişir (geliştirme sırasında ByteTrack 0,96-1,36 ms/kare ölçtük). Süreler tek iş parçacığında, CPU'dadır.
- **Hata örnekleri videosu** `asama-5/kod/cikti/0034_hata_ornekleri.mp4` dosyasındadır (252 kare, 800×450); örnekler seçilmiştir (her neden için tohumlu rastgele bir olay), en kötü olaylar değildir.

### Sezgi

Proje iki ayrı döngüdür. Dıştaki döngü *parametre seçimidir*: eşiği doğrulama dizilerinde tara, birini seç. İçteki döngü *ölçüm ve teşhistir*: seçilen ayarla test dizilerinde bir kez ölç, sonra kimlik değişimlerini tek tek aç.

![Proje akışı: MOT17 kareleri bir kez tespit edilir; tespitler ByteTrack ve OC-SORT'a verilir; doğrulama dizilerinde eşik taranır ve seçilir; seçilen eşikle test dizilerinde bir kez ölçülür; izler TrackEval ve kendi metrik kodumuza, ayrıca kimlik değişimi olayı çıkarıcıya gider; olaylar bayraklanır ve videoya işlenir](gorsel/k7-sek-01.png)

*Şekil 1. Proje akışı. Tespitler bir kez hesaplanır ve iki takipçiye aynen verilir; fark yalnız takipçiden gelir. Eşik seçimi doğrulama dizilerinde yapılır; test dizilerinde seçilen eşikle tek ölçüm alınır.*

**Eşik iki iş yapar.** Yüksek *τ* yanlış pozitifleri (FP) azaltır, ama gerçek nesneleri de keser (FN). Takipçi için ek bir bedel vardır: kesilen nesne bir süre görünmez ve kimliğini kaybeder. Düşük *τ* nesneyi tutar ama bir sürü yanlış kutu ve kimlik değişimi getirir. ByteTrack'te düşük skorlu kutular ikinci aşamada izleri kurtarır; bu yüzden makale ByteTrack'in *τ*'ya SORT'tan daha dayanıklı olduğunu söyler ("Robustness to detection score threshold" paragrafı ve Şekil 3). Bu derste bunu MOT17'de ve OC-SORT ile ölçeceğiz.

**Kimlik değişimi tek bir hata türü değildir.** Aynı sayı üç ayrı olayı gizler.

- **Örtülme:** kişi başka bir kişinin arkasına girer; tespit kesilir; çıkınca iz yoktur, yeni kimlik alır.
- **Kamera hareketi:** kare başına kayma birkaç kutu genişliğine yaklaşır; Kalman tahmini ile tespitin IoU'su düşer; iz kopar.
- **Benzer görünüm:** iki kişi yakındır ve benzer giyinir; ilişkilendirme, görünüm bilgisi olmadan, birini ötekiyle karıştırır (kimlik takası).

![Bir kimlik değişimi olayı için üç bağımsız bayrak: kamera hareketi (pencerede en büyük öteleme 10 pikselden büyük mü), örtülme (başka bir GT kutusunun kesişimi bu kutunun alanının yüzde 30'undan büyük mü), benzer görünüm (yeni iz yakın zamanda başka bir GT'yi izliyordu ve iki kutunun HSV histogram uzaklığı dizinin rastgele çift uzaklığının yüzde 25'lik diliminin altında mı)](gorsel/k7-sek-02.png)

*Şekil 2. Bir kimlik değişimi olayı için üç bağımsız bayrak. Alt sınır = max(1, min(*t*ₛₒₙ + 1, *t* − 4), *t* − 29): pencere en az 5, en çok 30 karedir.*

### Matematik: adım adım

Notasyon: |*gtDet*| toplam GT kutusu; TP, FP, FN CLEAR eşlemesinden; *τ* tespit eşiği. Kaynak: HOTA makalesi (2009.07736).

#### 1. Metrikler (HOTA makalesi §4, denklem 2, 6, 18-21)

![Formül: \mathrm{MOTA} = 1 - \frac{|FN| + |FP| + |IDSW|}{|gtDet|} \quad (2), \qquad \mathrm{IDF1} = \frac{|IDTP|}{|IDTP| + 0{,}5\,|IDFN| + 0{,}5\,|IDFP|} \quad (6)](gorsel/k7-form-01.png)

![Formül: \mathrm{DetA}_\alpha = \frac{|TP|}{|TP| + |FN| + |FP|}, \qquad \mathrm{AssA}_\alpha = \frac{1}{|TP|}\sum_{c \in TP} A(c), \qquad A(c) = \frac{|TPA(c)|}{|TPA(c)| + |FNA(c)| + |FPA(c)|} \quad (18\text{-}20)](gorsel/k7-form-02.png)

![Formül: \mathrm{HOTA}_\alpha = \sqrt{\mathrm{DetA}_\alpha \cdot \mathrm{AssA}_\alpha} \quad (21)](gorsel/k7-form-03.png)

Kodda HOTA, *α* ∈ {0,05, …, 0,95} üzerinde ortalamadır (Ders 0029). *A*(*c*): TP *c*'nin GT izi ile tahmin izinin ortak TP sayısı |*TPA*|; GT izinin diğer kareleri |*FNA*|; tahmin izinin diğer kareleri |*FPA*|.

#### 2. Kimlik değişiminin tanımı ve olay çıkarma (denklem 44)

Bir TP *c*, *önceki TP'si* (aynı GT kimliğiyle, zamanda en yakın önceki TP) varsa ve prID(*c*) ≠ prID(prev(*c*)) ise bir IDSW'dir (denklem 44). Üç sonuç çıkar:

- İz kopsa ve 100 kare boşluktan sonra yeni kimlikle gelse bile tek IDSW'dir; aynı kimlikle gelirse IDSW 0'dır. Boşluk kare sayısı IDSW'ye girmez.
- Aynı tahmin kimliğinin başka bir GT'ye geçmesi (ID transfer) IDSW sayılmaz (makale metni); bu yüzden olay çıkarıcıda "yeni izin yakın zamanda başka bir GT'yi izlemesi" ayrıca kaydedilir (`yeni_onceki`).
- MOTA IDSW'ye neredeyse kördür. Bu derste test dizilerinde GT sayısı yaklaşık 75 600'dür; ByteTrack'in 239 IDSW'si MOTA'dan 239/75 600 ≈ 0,32 puan düşer, FN ve FP ise (32 930 + 8 898)/75 600 ≈ 55,3 puan. MOTA neredeyse yalnız tespit kalitesidir.

Olay çıkarıcı, Ders 0029'daki `clear()` ile aynı eşlemeyi yürütür (bir önceki karedeki eşleşmeye +1000 ödül, IoU ≥ 0,5, Macar) ve her prID değişiminde bir olay yazar. Doğruluk ölçütü: olay sayısı = `clear()` IDSW'si, her dizide ve her takipçide (bölüm 8c).

#### 3. Tespit eşiği ve DetA: sınır kuralı

*D* = *TP* + *FN* + *FP* olsun, DetA = *TP*/*D*. Eşiği biraz indirip, doğru olma olasılığı *p* olan bir tespit eklediğimizi düşün. Beklenen değişim: *TP* → *TP* + *p*, *FN* → *FN* − *p* (toplam GT sabit), *FP* → *FP* + (1 − *p*). Payda *D* → *D* + (1 − *p*), pay *TP* + *p*. DetA artar, ancak ve ancak

![Formül: \frac{TP + p}{D + 1 - p} > \frac{TP}{D} \iff D\,(TP + p) > TP\,(D + 1 - p) \iff D\,p > TP\,(1 - p) \iff \frac{p}{1 - p} > \mathrm{DetA} \iff p > \frac{\mathrm{DetA}}{1 + \mathrm{DetA}}.](gorsel/k7-form-04.png)

Yani eşiği, eşikteki tespitlerin doğru olma olasılığı DetA/(1 + DetA)'yı aştığı yere kadar indir. DetA = 0,5 ise eşik *p* > 1/3; DetA = 0,75 ise *p* > 3/7 ≈ 0,4286. Bu, "puanı 0,5'ten büyük kutuları tut" kuralından çok daha gevşektir: puan kalibre ise puanı 0,35 olan bir kutu bile DetA'yı artırabilir. Bölüm 4'te kalibre bir benzetimle doğruladık: en iyi *τ*\* = 0,353, orada *p*(*τ*\*) = 0,4330 ve DetA\*/(1 + DetA\*) = 0,4334.

Takipçide ek terimler vardır (düşük *τ* kimlik değişimini artırır, ByteTrack ikinci aşaması düşük skoru kurtarır); bu yüzden gerçek eğri DetA'nın tepesinden farklı yerde tepe yapar. Test taramasında ByteTrack'in DetA'sı *τ* = 0,3'te en yüksektir (45,05), HOTA ise *τ* = 0,4'te (48,34).

#### 4. Seçim iyimserliği: neden doğrulama ve test ayrı

*K* aday eşiğin hepsinin gerçek başarımı aynı olsun (en kötü durum: eşik önemsiz), ölçümler *m*ₖ = *μ* + *ε*ₖ, *ε*ₖ ∼ *N*(0, *σ*²) bağımsız. Doğrulamada en iyiyi seçersek, seçilenin doğrulama ölçümü *μ* + maxₖ *ε*ₖ'dir. *K* = 2 için max(*a*, *b*) = (*a* + *b*)/2 + |*a* − *b*|/2 ve *a* − *b* ∼ *N*(0, 2*σ*²), *E*|*a* − *b*| = √2 *σ*√(2/*π*) = 2*σ*/√*π*. Dolayısıyla

![Formül: E[\max(a, b)] = \frac{\sigma}{\sqrt{\pi}} \approx 0{,}564\,\sigma.](gorsel/k7-form-05.png)

Genel *K* için *E*[max] = *K* ∫ *x* *φ*(*x*) Φ(*x*)ᴷ⁻¹ *dx* *σ* (en büyük sıra istatistiğinin yoğunluğu). *K* = 3: 3/(2√*π*) = 0,8463; *K* = 7: 1,352; *K* = 15: 1,736. Bu bir *doğrulama* ölçümünün şişkinliğidir. Seçimi hiç görmemiş bağımsız bir test ölçümünün beklenen sapması ise 0'dır (bölüm 4: −0,0003, −0,0028 vb.). İki kural çıkar: (i) eşiği seçtiğin kümeyi başarım raporu olarak kullanma; (ii) test taramasını seçimde kullanma, yalnız tanı olarak göster. Kanıtlanan test sonucu bile tek bir diziden etkilenir: doğrulama ile test dizileri farklı sahnelerdir ve en iyi eşik kayabilir (ByteTrack: doğrulamada 0,5, testte 0,4; HOTA farkı 0,22 puan).

#### 5. Sayı farkının gürültüsü: Poisson yaklaşımı

İki takipçinin IDSW sayıları *n*₁, *n*₂ olsun. Her biri, olayların bağımsız ve seyrek olduğu varsayımıyla Poisson'dur; farkın varyansı *n*₁ + *n*₂. *z* = (*n*₁ − *n*₂)/√(*n*₁ + *n*₂); `|z| < 2` ise fark gürültüyle açıklanabilir. Aynı eşikte (*τ* = 0,5) ByteTrack 239, OC-SORT 236: *z* = 3/√(475) = 0,14. Farklı eşiklerde (239 ve 508) *z* = −9,84, ama bu fark eşiğin farkıdır, takipçinin değil (hata 2). Kimlik değişimleri kümelidir (bir kalabalık sahne birçok olay üretir), bu yüzden gerçek varyans daha büyüktür ve *z* iyimserdir; |*z*| küçükse fark gürültüden ayırt edilemez (gürültü olduğu kanıtlanmaz), büyükse "büyük olasılıkla gerçek".

#### 6. Bayrakların tanımı ve taban oranı

Olay: GT *g*, kare *t*, son TP karesi *t*ₛₒₙ, eski iz *i*ₑ, yeni iz `i_y`. Pencere [*a*, *t*], *a* = max(1, min(*t*ₛₒₙ + 1, *t* − 4), *t* − 29).

- **Kamera:** `max_(s∈[a,t])‖T_s‖ ≥ 10` piksel; *T*ₛ *s* − 1 → *s* arası benzerlik dönüşümünün öteleme bileşeni (Ders 0033, seyrek akış + RANSAC). Eşik: 40 piksel genişlikte kutu 10 piksel kayarsa telafisiz IoU 0,60 (Ders 0033).
- **Örtülme:** pencerede bir *s* karesinde, *g* dışındaki bir GT kutusu için kesişim/alan(*g*) ≥ 0,3. Kesişimi *g*'nin alanına böleriz, IoU'ya değil: küçük bir kutunun büyük bir kutu tarafından örtülmesi IoU'yu düşük gösterir.
- **Benzer görünüm:** `i_y` son 30 karede başka bir GT *h* ≠ *g*'yi izlemişti (takas) ve *t* karesinde *g* ile *h* kutularının 16×8 HSV histogramları için `d_B = √(1 − Σ_i √(p_i q_i)) ≤ θ`. *θ*, dizide rastgele iki GT kişinin `d_B` dağılımının %25'lik dilimidir (200 çift).

**Taban oranı:** bayrak, bir olayda var diye nedenin kanıtı değildir; kalabalık sahnede herkes sürekli örtülür. Aynı bayrakları 3000 rastgele (kare, GT kutusu) çiftinde hesaplarız (pencere 5 kare, olayların en kısa penceresi). Taban oranı *b*, olay sayısı *n*, bayraklı olay *x* ise *z* = (*x* − *nb*)/√(*nb*(1 − *b*)) (iki terimli yaklaşım). "Benzer" için taban oranı, takasların içinde %25 (eşiğin tanımı gereği).

#### 7. CVAT iz kipi ve doğrusal ara değerleme

CVAT iz kipinde etiketçi yalnız *anahtar karelere* kutu çizer. İki anahtar kare `f_0 < f_1` arasındaki kareler doğrusal ara değerlenir: *b*(*f*) = *b*₀ + (*b*₁ − *b*₀) (*f* − *f*₀)/(*f*₁ − *f*₀). outside = 1 kutusundan itibaren nesne sahnede değildir. MOTChallenge'a dönüşüm: kare +1 (CVAT 0 tabanlı, MOT 1 tabanlı); iz kimliği +1; `w = x_br − x_tl`, `h = y_br − y_tl`; güven 1 ve sınıf 1 (yaya); görünürlük = 1 − occluded. Etiket yükü ile doğruluk takası: anahtar kare aralığı *k* büyüdükçe etiket sayısı ≈ 1/*k*'ya iner ama hız değiştiren yayada ara değerleme hatası büyür (bölüm 2: *k* = 10 için ara değerlenen kutuların GT ile ortalama IoU'su 0,854, *k* = 25 için 0,703). Ortalama IoU 0,7'de GT kutularının beşte biri, IoU 0,5 eşiğini bile tutturmaz.

#### 8. Kare başına bütçe

Toplam `= t_(tespit) + t_(izci) + t_(kamera)`. Bu derste 12,24 ms (YOLO11n, GPU, Ders 0033) + ≈ 1,4-1,8 ms (izci, tek iş parçacığı) ≈ 13,6-14,0 ms, yani ≈ 71-74 kare/sn. Kamera telafisi (Ders 0033: 26,88 ms/kare, seyrek akış, CPU) eklenirse yaklaşık 40,5 ms, yani ≈ 25 kare/sn: tespit aynı kalır, izci seçiminden daha büyük maliyet kamera telafisidir. İzci seçimi hız için yapılmaz (hata 7).

### Elle örnek

Beş küçük örnek. Her ara sayıyı elle hesapla, sonra kodun çıktısıyla karşılaştır.

#### A. Üç metrik, tek bir kimlik takası

İki kişi (GT 1 ve 2), 10 kare, kutular hiç oynamaz. Tahmin izi *p* ve *q*: kare 1-6'da *p* GT 1'in, *q* GT 2'nin üstünde; kare 7-10'da kimlikler yer değiştirir (*q* GT 1'in, *p* GT 2'nin üstünde). Her kare kusursuz tespit.

- CLEAR: TP = 20, FP = *FN* = 0. Kare 7'de GT 1'in önceki TP'si *p*, şimdi *q*: IDSW; GT 2 için de aynı: |*IDSW*| = 2. MOTA = 1 − (0 + 0 + 2)/20 = 0,9.
- IDF1: en iyi küresel eşleme 1 ↔ *p* ve 2 ↔ *q*, her biri 6 ortak kare. *IDTP* = 12, *IDFN* = 20 − 12 = 8, *IDFP* = 8. IDF1 = 12/(12 + 4 + 4) = 0,6.
- HOTA: DetA = 20/20 = 1 (her *α*'da). TP'ler dört gruba ayrılır: (1, *p*) 6 TP: |*TPA*| = 6, |*FNA*| = 10 − 6 = 4 (GT 1'in *p* dışı kareleri), |*FPA*| = 10 − 6 = 4 (*p*'nin GT 1 dışı kareleri); *A* = 6/14 = 0,4286. (1, *q*) 4 TP: *A* = 4/(4 + 6 + 6) = 0,25. (2, *q*) ve (2, *p*) benzer. AssA = (2·6·0,4286 + 2·4·0,25)/20 = 0,3571. HOTA = √(1·0,3571) = 0,5976.

Aynı sahnede MOTA 0,9 (iyi), IDF1 0,6 (orta), HOTA 0,60: kimlik hatası MOTA'da iki sayıdır (%10 kayıp), IDF1'de %40, AssA'da %64 kayıptır.

```
TP 20 FP 0 FN 0 IDSW 2 ; MOTA = 1 - (FN + FP + IDSW)/GT = 1 - (0 + 0 + 2)/20 = 0.9000
IDTP 12 IDFN 8 IDFP 8 ; IDF1 = IDTP/(IDTP + 0,5 IDFN + 0,5 IDFP) = 12/(12 + 4.0 + 4.0) = 0.6000
A(c): (A, p) 6 / (6 + 4 + 4) = 0.4286 ; (A, q) 4 / (4 + 6 + 6) = 0.2500 ; AssA = (2*6*0.4286 + 2*4*0.2500)/20 = 0.3571 ; DetA = 20/20 = 1
HOTA elle = sqrt(1 * 0.3571) = 0.5976 ; kod: DetA 1.0000 AssA 0.3571 HOTA 0.5976 ; 19 alfa değerinin en büyük-en küçük HOTA farkı = 0.0e+00
```

#### B. Tespit eşiği ve DetA: sınır kuralı

Altı gerçek kişi (puanlar 0,92; 0,81; 0,64; 0,47; 0,35; 0,22) ve dört yanlış kutu (0,55; 0,31; 0,18; 0,12). *τ* = 0,3: puanı ≥ 0,3 olanlar: gerçekten 0,92; 0,81; 0,64; 0,47; 0,35 (*TP* = 5, *FN* = 1), yanlıştan 0,55; 0,31 (*FP* = 2). DetA = 5/(5 + 1 + 2) = 0,625. *τ* = 0,2'de *TP* = 6, *FP* = 2: 0,75 (tepe). *τ* = 0,1'de 0,18 ve 0,12 puanlı iki yanlış kutu da girer (*FP* = 4): 6/10 = 0,6. *τ* yükselince FN yükselir: 0,5 için 3/7 = 0,4286, 0,7 için 2/6 = 0,3333.

Sınır kuralı (matematik 3): *τ* = 0,2 → 0,1 geçişinde eklenen iki kutu (0,18 ve 0,12) yanlıştır (*p* = 0): DetA 0,75'ten 0,6'ya düşer, kural doğru. Kalibre benzetimde (10 000 gerçek, 6000 yanlış kutu, puan yoğunlukları Beta) en iyi eşik 0,353 çıktı ve orada *p* = 0,4330 ≈ 0,4334 = DetA/(1 + DetA).

```
6 gerçek kişi puanı: [0.92 0.81 0.64 0.47 0.35 0.22] ; 4 yanlış kutu puanı: [0.55 0.31 0.18 0.12]
tau = 0.1  TP 6 FP 4 FN 0  DetA = 6/(6 + 0 + 4) = 0.6000
tau = 0.2  TP 6 FP 2 FN 0  DetA = 6/(6 + 0 + 2) = 0.7500
tau = 0.3  TP 5 FP 2 FN 1  DetA = 5/(5 + 1 + 2) = 0.6250
tau = 0.5  TP 3 FP 1 FN 3  DetA = 3/(3 + 3 + 1) = 0.4286
tau = 0.7  TP 2 FP 0 FN 4  DetA = 2/(2 + 4 + 0) = 0.3333
kalibre benzetim: 10000 gerçek nesne (puan ~ Beta(3; 1,5)), 6000 yanlış kutu (puan ~ Beta(1,2; 3)); DetA(tau) ve sınır kuralı p(tau) > DetA/(1 + DetA)
  en iyi tau* = 0.353 ; DetA* = 0.7650 ; p(tau*) = 0.4330 ; DetA*/(1 + DetA*) = 0.4334
  tau = 0.05  DetA = 0.6470  p(tau) = 0.0126  DetA/(1 + DetA) = 0.3928  -> eşiği yükseltmek DetA'yı artırır
  tau = 0.15  DetA = 0.7009  p(tau) = 0.0980  DetA/(1 + DetA) = 0.4121  -> eşiği yükseltmek DetA'yı artırır
  tau = 0.25  DetA = 0.7458  p(tau) = 0.2474  DetA/(1 + DetA) = 0.4272  -> eşiği yükseltmek DetA'yı artırır
  tau = 0.35  DetA = 0.7650  p(tau) = 0.4275  DetA/(1 + DetA) = 0.4334  -> eşiği yükseltmek DetA'yı artırır
  tau = 0.50  DetA = 0.7158  p(tau) = 0.6778  DetA/(1 + DetA) = 0.4172  -> eşiği düşürmek DetA'yı artırır
  tau = 0.70  DetA = 0.4775  p(tau) = 0.8924  DetA/(1 + DetA) = 0.3232  -> eşiği düşürmek DetA'yı artırır
```

#### C. Bir kimlik değişimi olayını sınıflandırmak

Olay: GT *g* kutusu (100, 100, 140, 200) (alan 40×100 = 4000). Aynı karede başka bir GT kutusu (120, 100, 180, 200). Kesişim: genişlik 140 − 120 = 20, yükseklik 100: 2000. Oran 2000/4000 = 0,5 ≥ 0,3: **örtülme bayrağı** açık (IoU'ya baksaydık 2000/(4000 + 6000 − 2000) = 0,25 olurdu ve bayrak kapalı kalırdı).

Kamera: pencerede bir karede *T* = (12; −3): ‖*T*‖ = √(144 + 9) = 12,369 ≥ 10: **kamera bayrağı** açık.

Görünüm: dört kutulu histogramlar *p* = (0,4; 0,3; 0,2; 0,1), *q* = (0,35; 0,35; 0,2; 0,1), *r* = (0,1; 0,1; 0,3; 0,5). *BC*(*p*, *q*) = √(0,14) + √(0,105) + 0,2 + 0,1 = 0,37417 + 0,32404 + 0,3 = 0,99820; `d_B = √(1 − 0,99820) = 0,0424`. *BC*(*p*, *r*) = 0,2 + 0,17321 + 0,24495 + 0,22361 = 0,84176; `d_B = 0,3978`. Eşik *θ* = 0,3 ise (*p*, *q*) benzer (0,0424 ≤ 0,3), (*p*, *r*) benzer değil.

```
8b. Elle örnek C: Bhattacharyya uzaklığı, 4 kutulu histogramlar
   p ve q: BC = 0.99820 ; d = sqrt(1 - BC) = 0.0424 ; cv2.compareHist = 0.0424
   p ve r: BC = 0.84176 ; d = sqrt(1 - BC) = 0.3978 ; cv2.compareHist = 0.3978
   kutu 1 = (100, 100, 140, 200), kutu 2 = (120, 100, 180, 200): kesişim = 20 * 100 = 2000 ; alan_1 = 4000 ; oran = 0.50
   kamera: |T| = sqrt(12^2 + 3^2) = 12.3693
```

Yapay bir sahnede (iki kişi birbirine yürür) beş durumun hepsi beklenen bayrağı verdi: hiçbiri, kamera, örtülme, benzer ve "takas ama görünüm farklı" (satır 5: benzer bayrağı kapalı).

```
8a. Bayrak sınaması (yapay GT ve sahte görünüm uzaklığı)
   GT 1 ve GT 2 kutuları t=90'da: x1 = 190 ve 210 ; kesişim/alan = 0.50 ; t=45'te kesişim/alan = 0.00
   hiçbiri                                  kamera 0 örtülme 0 benzer 0 ; beklenen (0, 0, 0) -> TAMAM ; (|T| 0.00, kesişim 0.00)
   kamera (|T| = 12,37 piksel, pencerede)   kamera 1 örtülme 0 benzer 0 ; beklenen (1, 0, 0) -> TAMAM ; (|T| 12.37, kesişim 0.00)
   örtülme                                  kamera 0 örtülme 1 benzer 0 ; beklenen (0, 1, 0) -> TAMAM ; (|T| 0.00, kesişim 0.50)
   benzer (takas, uzaklık 0,1 <= 0,3)       kamera 0 örtülme 0 benzer 1 ; beklenen (0, 0, 1) -> TAMAM ; (|T| 0.00, kesişim 0.00)
   takas ama farklı görünüm (0,5 > 0,3)     kamera 0 örtülme 0 benzer 0 ; beklenen (0, 0, 0) -> TAMAM ; (|T| 0.00, kesişim 0.00)
```

#### D. Seçim iyimserliği: *K* = 2 ve *K* = 3

İki eşiğin gerçek başarımı eşit ve ölçüm gürültüsü *σ*. Doğrulamada max(*a*, *b*)'yi seçersen beklenen doğrulama değeri *μ* + *σ*/√*π* = *μ* + 0,5642 *σ*. Üç eşikte *μ* + 0,8463 *σ*. Test ölçümü seçimden bağımsızdır: *μ*'dur (kod çıktısında ≈ 0). Örnek: *σ* = 1,5 HOTA puanı ve 7 aday eşik: doğrulamada ≈ 1,352·1,5 = 2,03 puan fazla görürsün; bu derste iki takipçi arasındaki doğrulama farkı (37,29 ve 36,76) bundan küçüktür.

```
K aday eşik, hepsi aynı gerçek başarım, ölçüm gürültüsü N(0, s^2): doğrulamada en iyinin beklenen şişkinliği E[max]/s
   K   kapalı biçim    Monte Carlo    test ölçümü (seçilenin)
   1         0.0000         0.0002                     0.0019
   2         0.5642         0.5635                    -0.0003
   3         0.8463         0.8437                    -0.0001
   7         1.3522         1.3503                    -0.0028
  15         1.7359         1.7362                     0.0012
K = 2: E[max] = 1/sqrt(pi) = 0.5642 ; K = 3: 3/(2 sqrt(pi)) = 0.8463
```

#### E. CVAT anahtar karelerinden MOT satırlarına

Bir iz, anahtar kareler: kare 0 (*x*ₜₗ = 100), kare 4 (*x*ₜₗ = 120, `occluded = 1`); kare 5'te `outside = 1`. Kutu 40×100, *y*ₜₗ = 50. Ara kareler: *x*(*f*) = 100 + 20*f*/4 = 100 + 5*f*: *f* = 1, 2, 3 için 105, 110, 115. MOT kareleri 1…5 (CVAT +1); kare 6 (`outside`) yazılmaz. Görünürlük = 1 − occluded: kare 1-4 için 1, kare 5 (anahtar kare, occluded) için 0. Ara kareler, önceki anahtar karenin `occluded` bayrağını taşır.

```
elle örnek E: iki anahtar kare (kare 0 ve 4), kare 5'te outside=1; CVAT kare 0 tabanlı, MOT 1 tabanlı:
  kare 1 id 1 x 100.0 y 50.0 w 40.0 h 100.0 conf 1 sınıf 1 görünürlük 1.0
  kare 2 id 1 x 105.0 y 50.0 w 40.0 h 100.0 conf 1 sınıf 1 görünürlük 1.0
  kare 3 id 1 x 110.0 y 50.0 w 40.0 h 100.0 conf 1 sınıf 1 görünürlük 1.0
  kare 4 id 1 x 115.0 y 50.0 w 40.0 h 100.0 conf 1 sınıf 1 görünürlük 1.0
  kare 5 id 1 x 120.0 y 50.0 w 40.0 h 100.0 conf 1 sınıf 1 görünürlük 0.0
```

### Kod: sıfırdan ve doğrulama

Dosya: `asama-5/kod/0034_proje_takip.py`. Çalıştırma (tek komut): `asama-5\.venv-gpu\Scripts\python.exe -X utf8 asama-5\kod\0034_proje_takip.py > asama-5\kod\cikti\0034_cikti.txt`. Betik Ders 0018 (Macar), 0028 (Kalman), 0029 (metrikler, `yaz_iz`, TrackEval çağrısı), 0032 (ByteTrack) ve 0033 (OC-SORT, tespit ve kamera önbelleği) kodunu AST ile çekerek *içe aktarır*; yeniden yazılmaz. Süre: yaklaşık 2 dakika, GPU yok. Veri: `asama-5/veri/MOT17/train`; TrackEval: `asama-5/veri/TrackEval` (git klonu).

#### Veri ve kurulumun sınırları

- Diziler: yoğunluk (yaya/kare), kamera hareketi (|*t*|, piksel/kare) ve parlaklık (20 kareden ortalama ve std) ölçülerek seçildi ve bölündü (bölüm 1). Doğrulama: iki statik (02, 09) ve bir hareketli (10); test: bir statik (04) ve üç hareketli (05, 11, 13). Test, kamera hareketini ağırlıklı içerir.
- Eşik adayları *τ* ∈ {0,2, …, 0,8}, seçim ölçütü doğrulama HOTA'sı. ByteTrack'te `τ = τ_(yuksek)`, `τ_(dusuk) = 0,1`; yeni iz için skor ≥ *τ*. OC-SORT'ta *τ* altı kutular atılır.
- Metrikler Ders 0029'un kendi yazdığımız kodudur ve TrackEval ile karşılaştırılır (en büyük fark 2,65·10⁻⁵, oran birimi).
- Her koşu tek tohum ve tek dizilimdir. Dizi başına IDSW sayıları onlarla ölçülür; küçük farklar okunmaz.

#### 1. Dizi seçimi

Yedi dizinin nitelikleri ölçüldü: yaya yoğunluğu GT'den, |*t*| Ders 0033 kamera matrislerinden, parlaklık 20 eşit aralıklı kareden. 04 en yoğun statik dizi (45,3 yaya/kare); 13 en hızlı kamera (12,59 piksel/kare); 05 düşük çözünürlüklü (640×480) ve parlaklığı en çok oynayan dizi (std 31,0; ışık değişimi). Bu nitelikler doğrulama ve test arasında dengelenmeye çalışıldı ama 7 dizi ile tam denge olmaz.

```
dizi             grup    kare çözünürlük    yaya/kare   |t| (px/kare)  parlaklık       std
MOT17-02-FRCNN   statik   600 1920x1080          31.0            0.21       72.2       1.8   DOĞRULAMA
MOT17-04-FRCNN   statik  1050 1920x1080          45.3            0.10      133.6       1.0   TEST
MOT17-09-FRCNN   statik   525 1920x1080          10.1            0.16      113.6       4.0   DOĞRULAMA
MOT17-05-FRCNN   hareket   837 640x480             8.3            4.88      129.7      31.0   TEST
MOT17-10-FRCNN   hareket   654 1920x1080          19.6            4.82      121.0       7.9   DOĞRULAMA
MOT17-11-FRCNN   hareket   900 1920x1080          10.5            4.95      119.8       7.7   TEST
MOT17-13-FRCNN   hareket   750 1920x1080          15.5           12.59      118.5       5.1   TEST
doğrulama kare sayısı: 1779 ; test kare sayısı: 3537
tespitler: Ders 0033'ün YOLO11n çıktısı (imgsz 1280, conf 0,1, yalnız yaya); 5316 kare, 65.0 sn (12.24 ms/kare)
```

#### 2. CVAT iz kipi çıktısını MOTChallenge biçimine çevirmek

`cvat_xml_to_mot`, her `<track>` için kutuları kareye göre sıralar, `outside = 0` kutuları yazar, ardışık iki kutu arasındaki kareleri doğrusal ara değerler. Tek başına: `... 0034_proje_takip.py --cvat etiketler.xml gt.txt`. Deneme: MOT17-05'in 6917 GT kutusundan her *k* karede bir anahtar kare olacak şekilde CVAT XML'i üretip geri çevirdik.

```
def cvat_xml_to_mot(xml_metin, etiket="person"):
    """CVAT 'video 1.1' XML'i (iz kipi: <track><box frame outside occluded keyframe xtl ytl xbr ybr>) ->
    MOT satırları (kare, id, x, y, w, h, conf, sınıf, görünürlük); kare 1 tabanlı.
    Anahtar kareler arası doğrusal ara değerleme; outside=1 kutusundan itibaren nesne yok sayılır."""
    kok = ET.fromstring(xml_metin)
    satir = []
    for tr in kok.iter("track"):
        if etiket and tr.get("label") != etiket:
            continue
        kimlik = int(tr.get("id")) + 1                                   # CVAT 0'dan, MOT 1'den başlar
        kutular = sorted(((int(b.get("frame")), int(b.get("outside")), int(b.get("occluded", "0")),
                           np.array([float(b.get(k)) for k in ("xtl", "ytl", "xbr", "ybr")])) for b in tr.iter("box")),
                         key=lambda b: b[0])
        for i, (f0, o0, oc0, b0) in enumerate(kutular):
            if o0:
                continue
            satir.append((f0 + 1, kimlik, *b0, oc0))
            if i + 1 < len(kutular):
                f1, _, _, b1 = kutular[i + 1]
                for f in range(f0 + 1, f1):
                    b = b0 + (b1 - b0) * (f - f0) / (f1 - f0)
                    satir.append((f + 1, kimlik, *b, oc0))
    a = np.array(sorted(satir, key=lambda r: (r[0], r[1])), float).reshape(-1, 7)
    return np.c_[a[:, 0], a[:, 1], a[:, 2], a[:, 3], a[:, 4] - a[:, 2], a[:, 5] - a[:, 3], np.ones(len(a)), np.ones(len(a)),
                 1.0 - a[:, 6]]
```

Sonuç: *k* = 1'de tam tur (en büyük koordinat farkı 0,0000 piksel, aynı satır sayısı). *k* = 5'te etiket yükü %22,4, ortalama IoU 0,931; *k* = 10'da %12,7 ve 0,854; *k* = 25'te %6,9 ve 0,703 (kutuların %21,5'i IoU 0,5'in altında). Etiket bütçesi dar ise GT'nin kendisini de bu hatayla ölçmek zorunda kalırsın.

```
=== 2. CVAT iz kipi -> MOTChallenge: MOT17-05 GT'sinden CVAT XML üretip geri çevirme ===
MOT17-05: 6917 GT kutusu, 133 iz (conf=1, sınıf=1)
anahtar aralık anahtar kutu  etiket yükü       ort. IoU  IoU<0,5 oranı     satır sayısı
her 1 kare           6917       100.0%         1.0000          0.00%      6917 (GT 6917, fazla 0)
  k=1 tam tur: satır sayısı eşit mi: True ; en büyük koordinat farkı = 0.0000 piksel
her 5 kare           1547        22.4%         0.9310          0.65%      6917 (GT 6917, fazla 0)
her 10 kare           877        12.7%         0.8536          4.53%      6917 (GT 6917, fazla 0)
her 25 kare           476         6.9%         0.7032         21.50%      6917 (GT 6917, fazla 0)
yazılan gt.txt ilk 2 satır:
  1,1,17.00,150.00,77.00,191.00,1,1,1.00
  1,2,20.00,136.00,69.00,190.00,1,1,1.00
```

#### 3. Metriklerin küçük sahnede doğrulanması (elle örnek A)

Kod, Ders 0029'daki `degerlendir` ile elle hesabı karşılaştırır: MOTA 0,9000, IDF1 0,6000, HOTA 0,5976; 19 *α* değerinin hepsinde HOTA aynıdır.

#### 4. Aynı tespit, iki takipçi

Tespitler bir kez hesaplanıp önbelleğe yazılmıştır; iki sarmalayıcı aynı `(kutu, skor)` listesini görür. `kos` izci süresini ayrı ölçer (tespit ve değerlendirme dahil değil).

```
class ByteSarmal:
    """Ders 0032 ByteTrack: yüksek eşik = tau, düşük eşik 0,1; görünüm kullanılmaz."""

    def __init__(self, tau):
        self.b = ByteTrack(yuksek=tau, dusuk=0.1)

    def adim(self, kutu, skor):
        return self.b.adim(kutu, skor, np.zeros((len(skor), 1)))
```

```
class OCSarmal:
    """Ders 0033 OC-SORT (ORU + OCM + OCR); tau altındaki kutular atılır."""

    def __init__(self, tau):
        self.o = OCSort(tau=tau)

    def adim(self, kutu, skor):
        return self.o.adim(kutu, skor)
```

```
TAKIPCI = {"ByteTrack": ByteSarmal, "OC-SORT": OCSarmal}
TAU = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
CIKIS = {}            # (takipçi, tau, dizi) -> kare başına [x1,y1,x2,y2,id]
SURE = {}             # (takipçi, tau, dizi) -> (saniye, kare)
SONUC = {}
```

```
def kos(ad, tau, seqler):
    for s in seqler:
        if (ad, tau, s) in CIKIS:
            continue
        tr = TAKIPCI[ad](tau)
        cik = []
        t0 = time.perf_counter()
        for bx, cf in DET[s]:
            cik.append(tr.adim(bx, cf))
        SURE[(ad, tau, s)] = (time.perf_counter() - t0, len(cik))
        CIKIS[(ad, tau, s)] = cik
        SONUC[(ad, tau, s)] = degerlendir(GT[s], [(c[:, 4].astype(int), c[:, :4]) for c in cik])
    return birlestir([SONUC[(ad, tau, s)] for s in seqler])
```

Eşik taraması doğrulama dizilerinde (1779 kare): ByteTrack'te HOTA *τ* = 0,5'te en yüksek (37,29); *τ* 0,2'den 0,5'e çıkarken IDSW 479'dan 221'e iner, DetA 38,10'dan 36,95'e düşer ve AssA 32,88'den 38,04'e çıkar: eşiği yükseltmek ilişkilendirmeyi kolaylaştırır, tespiti zayıflatır. OC-SORT'ta HOTA *τ* = 0,3'te en yüksek (36,76); *τ* ≥ 0,4'te düşer (35,55, 34,57, 33,92, ...); büyük olasılıkla OC-SORT düşük skorlu kutuları ikinci aşamada kurtaramadığı için (bu derste ayrıca sınanmadı). En az IDSW her iki takipçide de en yüksek eşikte (*τ* = 0,8) çıkar (70 ve 67), ama HOTA'sı en düşüklerdendir (hata 3). Seçilen: ByteTrack *τ* = 0,5, OC-SORT *τ* = 0,3.

```
=== 5. Eşik taraması, doğrulama dizilerinde (02, 09, 10): iki takipçi, aynı tespitler ===
ByteTrack tau 0.2              MOTA  33.41 IDF1  41.61 HOTA  35.02 DetA  38.10 AssA  32.88 IDSW   479 FP   8009 FN  15981
ByteTrack tau 0.3              MOTA  37.84 IDF1  42.84 HOTA  35.73 DetA  38.39 AssA  33.81 IDSW   369 FP   5706 FN  16765
ByteTrack tau 0.4              MOTA  41.03 IDF1  44.53 HOTA  36.56 DetA  38.10 AssA  35.56 IDSW   263 FP   3635 FN  17771
ByteTrack tau 0.5              MOTA  40.73 IDF1  46.38 HOTA  37.29 DetA  36.95 AssA  38.04 IDSW   221 FP   2837 FN  18720
ByteTrack tau 0.6              MOTA  37.34 IDF1  41.61 HOTA  34.37 DetA  33.62 AssA  35.40 IDSW   162 FP   2217 FN  20644
ByteTrack tau 0.7              MOTA  32.47 IDF1  39.49 HOTA  33.52 DetA  29.42 AssA  38.34 IDSW   116 FP   1741 FN  22958
ByteTrack tau 0.8              MOTA  25.83 IDF1  35.12 HOTA  30.76 DetA  23.75 AssA  39.92 IDSW    70 FP   1249 FN  25934
OC-SORT tau 0.2                MOTA  38.77 IDF1  42.12 HOTA  35.12 DetA  38.37 AssA  32.91 IDSW   516 FP   4483 FN  17499
OC-SORT tau 0.3                MOTA  41.36 IDF1  45.40 HOTA  36.76 DetA  37.11 AssA  36.94 IDSW   330 FP   2187 FN  19030
OC-SORT tau 0.4                MOTA  40.02 IDF1  43.31 HOTA  35.55 DetA  34.82 AssA  36.71 IDSW   249 FP   1225 FN  20567
OC-SORT tau 0.5                MOTA  36.61 IDF1  42.42 HOTA  34.57 DetA  31.85 AssA  37.79 IDSW   190 FP    791 FN  22311
OC-SORT tau 0.6                MOTA  32.36 IDF1  40.27 HOTA  33.92 DetA  27.97 AssA  41.35 IDSW   147 FP    477 FN  24232
OC-SORT tau 0.7                MOTA  26.10 IDF1  33.94 HOTA  29.97 DetA  22.86 AssA  39.44 IDSW   108 FP    298 FN  26749
OC-SORT tau 0.8                MOTA  15.64 IDF1  21.39 HOTA  21.05 DetA  14.06 AssA  31.60 IDSW    67 FP    127 FN  30803
ByteTrack: HOTA'ya göre seçilen tau = 0.5 (HOTA 37.29) ; IDF1'e göre en iyi 0.5 ; en az IDSW 0.8
OC-SORT: HOTA'ya göre seçilen tau = 0.3 (HOTA 36.76) ; IDF1'e göre en iyi 0.3 ; en az IDSW 0.8
```

#### 5. Test dizilerinde tek ölçüm ve TrackEval

Seçilen eşiklerle test dizileri bir kez koşuldu. ByteTrack: IDF1 57,85, HOTA 48,12, IDSW 239; OC-SORT: IDF1 55,93, HOTA 46,39, IDSW 508 (MOTA'da OC-SORT önde: 45,89 ve 44,32, çünkü FP 7190 ve 8898). Bu sıralama ham sayı olarak kendi başına bir karar vermez: IDSW farkı eşiklerin farkıdır (hata 2). Aynı izler `trackeval_calistir` ile bağımsız değerlendirildi: IDSW aynı, IDF1, HOTA ve MOTA'da fark ≤ 2,65·10⁻⁵.

```
print("\nTrackEval karşılaştırması (aynı izler):")
print("%-10s %-8s %12s %12s %12s" % ("takipçi", "alan", "bizim", "TrackEval", "fark"))
enb = 0.0
for ad in TAKIPCI:
    kl = CALISMA / "izciler" / ad / "data"
    kl.mkdir(parents=True, exist_ok=True)
    for s in TEST:
        yaz_iz(kl / (s + ".txt"), CIKIS[(ad, SECILEN[ad], s)])
    te = trackeval_calistir(ad, TEST)["COMBINED_SEQ"]["pedestrian"]
    b = TESTR[ad]
    for ad2, x, y in [("IDF1", b["i"]["IDF1"], te["Identity"]["IDF1"]), ("HOTA", b["h"]["HOTA"], np.mean(te["HOTA"]["HOTA"])),
                      ("MOTA", b["c"]["MOTA"], te["CLEAR"]["MOTA"]), ("IDSW", b["c"]["IDSW"], te["CLEAR"]["IDSW"])]:
        enb = max(enb, abs(x - y))
        k_ = 100 if ad2 != "IDSW" else 1
        print("%-10s %-8s %12.6f %12.6f %12.2e" % (ad, ad2, k_ * x, k_ * y, abs(x - y)))
print("en büyük mutlak fark (oran birimi) = %.2e" % enb)
```

```
=== 6. Test dizilerinde tek ölçüm (04, 05, 11, 13); eşikler doğrulamadan ===
ByteTrack tau 0.5 [test]       MOTA  44.32 IDF1  57.85 HOTA  48.12 DetA  43.84 AssA  53.40 IDSW   239 FP   8898 FN  32930
OC-SORT tau 0.3 [test]         MOTA  45.89 IDF1  55.93 HOTA  46.39 DetA  43.83 AssA  49.67 IDSW   508 FP   7190 FN  33180
dizi başına (test):
  ByteTrack  MOT17-04        IDF1  61.22 HOTA  50.92 IDSW   56 MOTA  48.03
  ByteTrack  MOT17-05        IDF1  45.31 HOTA  35.41 IDSW  109 MOTA  26.76
  ByteTrack  MOT17-11        IDF1  60.58 HOTA  53.09 IDSW   19 MOTA  50.01
  ByteTrack  MOT17-13        IDF1  48.50 HOTA  37.52 IDSW   55 MOTA  34.99
  OC-SORT    MOT17-04        IDF1  59.48 HOTA  49.11 IDSW  139 MOTA  49.16
  OC-SORT    MOT17-05        IDF1  44.52 HOTA  34.73 IDSW  175 MOTA  30.55
  OC-SORT    MOT17-11        IDF1  55.54 HOTA  50.33 IDSW   36 MOTA  49.65
  OC-SORT    MOT17-13        IDF1  47.83 HOTA  36.43 IDSW  158 MOTA  38.63
IDSW / 1000 GT kutusu: ByteTrack 3.16 ; OC-SORT 6.72
IDSW farkı: 239 - 508 = -269 ; Poisson varsayımıyla z = fark / sqrt(n1 + n2) = -9.84 (|z| > 2: fark gürültüden büyük)

TrackEval karşılaştırması (aynı izler):
takipçi    alan            bizim    TrackEval         fark
ByteTrack  IDF1        57.849093    57.850667     1.57e-05
ByteTrack  HOTA        48.120069    48.119533     5.36e-06
ByteTrack  MOTA        44.320468    44.323115     2.65e-05
ByteTrack  IDSW       239.000000   239.000000     0.00e+00
OC-SORT    IDF1        55.929792    55.929792     0.00e+00
OC-SORT    HOTA        46.389217    46.389186     3.07e-07
OC-SORT    MOTA        45.894219    45.894219     0.00e+00
OC-SORT    IDSW       508.000000   508.000000     0.00e+00
en büyük mutlak fark (oran birimi) = 2.65e-05

kare başına süre, test dizileri (izci tek başına, tek iş parçacığı):
  ByteTrack  1.355 ms/kare (738 kare/sn)
  OC-SORT    1.752 ms/kare (571 kare/sn)
  YOLO11n tespiti (Ders 0033, GPU): 12.24 ms/kare ; kamera hareketi, seyrek akış (Ders 0033): 26,88 ms/kare (kullanılmadı)
```

Dizi bazında 05 (düşük çözünürlük, kamera hareketli) ByteTrack için de OC-SORT için de en zayıf dizidir (HOTA 35,41 ve 34,73; IDSW 109 ve 175). Hız: izci yaklaşık 1,4-1,8 ms, tespit 12,24 ms; tüm hat yaklaşık 71-74 kare/sn.

#### 6. Test dizilerinde eşik taraması (yalnız tanı)

Aynı taramayı test dizilerinde de yaptık; bu tablo eşiği seçmedi ve raporun ölçümü değildir. Her *τ*'da ByteTrack, OC-SORT'u HOTA'da geçiyor (*τ* = 0,3'te 46,74 ve 46,39 ile en yakın, *τ* = 0,8'de 37,72 ve 27,88 ile en açık). *τ* = 0,5'te iki takipçinin IDSW'si pratikte aynıdır (239 ve 236); HOTA farkı 3,63 puan. *τ* 0,2'den 0,7'ye giderken ByteTrack'in test HOTA'sı 46,93 → 48,34 → 44,02, OC-SORT'unki 44,97 → 46,39 → 36,87: OC-SORT eşiğe iki kat duyarlı, bu ByteTrack makalesinin iddiasıyla uyumludur. Doğrulamada seçilen *τ*, ByteTrack için testin en iyisinden 0,22 puan geride, OC-SORT için fark 0 (ikisinde de 0,3).

```
=== 7. Eşik taraması, test dizilerinde (yalnız tanı: eşik seçiminde kullanılmadı) ===
ByteTrack tau 0.2 [test]       MOTA  38.73 IDF1  55.55 HOTA  46.93 DetA  44.73 AssA  50.09 IDSW   553 FP  17611 FN  28129
ByteTrack tau 0.3 [test]       MOTA  42.60 IDF1  54.62 HOTA  46.74 DetA  45.05 AssA  49.26 IDSW   396 FP  13693 FN  29280
ByteTrack tau 0.4 [test]       MOTA  44.18 IDF1  58.09 HOTA  48.34 DetA  44.79 AssA  52.84 IDSW   314 FP  11347 FN  30511
ByteTrack tau 0.5 [test]       MOTA  44.32 IDF1  57.85 HOTA  48.12 DetA  43.84 AssA  53.40 IDSW   239 FP   8898 FN  32930
ByteTrack tau 0.6 [test]       MOTA  42.92 IDF1  55.60 HOTA  46.79 DetA  41.86 AssA  52.81 IDSW   196 FP   7478 FN  35450
ByteTrack tau 0.7 [test]       MOTA  37.30 IDF1  51.45 HOTA  44.02 DetA  36.85 AssA  52.95 IDSW   137 FP   6270 FN  40967
ByteTrack tau 0.8 [test]       MOTA  28.41 IDF1  41.33 HOTA  37.72 DetA  29.37 AssA  48.78 IDSW    80 FP   5345 FN  48662
ByteTrack: doğrulamada seçilen 0.5 (test HOTA 48.12) ; testte en iyi 0.4 (HOTA 48.34) ; fark 0.22 puan
OC-SORT tau 0.2 [test]         MOTA  44.29 IDF1  52.60 HOTA  44.97 DetA  45.11 AssA  45.62 IDSW   825 FP  11165 FN  30102
OC-SORT tau 0.3 [test]         MOTA  45.89 IDF1  55.93 HOTA  46.39 DetA  43.83 AssA  49.67 IDSW   508 FP   7190 FN  33180
OC-SORT tau 0.4 [test]         MOTA  44.75 IDF1  54.70 HOTA  45.25 DetA  41.36 AssA  49.99 IDSW   364 FP   4826 FN  36554
OC-SORT tau 0.5 [test]         MOTA  42.16 IDF1  54.25 HOTA  44.49 DetA  38.28 AssA  52.03 IDSW   236 FP   3097 FN  40366
OC-SORT tau 0.6 [test]         MOTA  37.85 IDF1  50.30 HOTA  41.91 DetA  34.19 AssA  51.59 IDSW   202 FP   1871 FN  44880
OC-SORT tau 0.7 [test]         MOTA  30.96 IDF1  42.33 HOTA  36.87 DetA  28.04 AssA  48.66 IDSW   146 FP   1152 FN  50860
OC-SORT tau 0.8 [test]         MOTA  18.11 IDF1  27.23 HOTA  27.88 DetA  16.86 AssA  46.24 IDSW    81 FP    609 FN  61178
OC-SORT: doğrulamada seçilen 0.3 (test HOTA 46.39) ; testte en iyi 0.3 (HOTA 46.39) ; fark 0.00 puan
```

![Üç panel: HOTA, IDF1 ve 1000 GT kutusu başına kimlik değişimi sayısı, tespit eşiği 0,2 ile 0,8 arasında; ByteTrack ve OC-SORT için doğrulama (düz çizgi) ve test (kesikli, tanı) eğrileri; yıldız doğrulamada seçilen eşik](gorsel/k7-sek-03.png)

*Şekil 3. Eşik taraması. Düz: doğrulama (02, 09, 10); kesikli: test (04, 05, 11, 13), yalnız tanı. IDSW (sağ panel) iki kümede de eşikle tekdüze düşer; HOTA ve IDF1 ortada tepe yapar. Doğrulama ile test arasındaki seviye farkı (HOTA ≈ 11 puan) sahne farkıdır, eşik farkı değil.*

#### 7. Kimlik değişimi olaylarını çıkarmak

`olaylar`, CLEAR eşlemesini yürütür ve bir GT kimliğinin önceki TP'sindeki iz kimliğinden farklı bir izle eşleşmesini olay yazar. Her olayda `son_t` (önceki TP karesi) ve yeni izin yakın zamanda izlediği GT (`yeni_onceki`) saklanır. Sayım denetimi: her dizide ve her takipçide olay sayısı `clear()` IDSW'sine eşit olmalı (aşağıdaki çıktıda sekiz satırın hepsi `True`).

```
def olaylar(gt, iz):
    """CLEAR eşlemesinin IDSW olayları (HOTA §4.1 ve denklem 44): bir GT kimliğinin önceki TP'sindeki iz kimliğinden
    farklı bir izle eşleşmesi. Ders 0029 clear() ile aynı kural; kimlikler özgün kalır. Dönüş: olay listesi."""
    son_iz, son_t, onceki, iz_son, ev = {}, {}, {}, {}, []
    for t, ((gid, gk, gs, gb), (tid, tk)) in enumerate(zip(gt, iz)):
        S = iou_matris(gk, tk) if len(gid) and len(tid) else np.zeros((len(gid), len(tid)))
        sil = np.zeros(0, int)
        if len(gid) and len(tid):
            M = S.copy(); M[M < 0.5 - EPS] = 0
            r, c = linear_sum_assignment(-M)
            ok = M[r, c] > EPS
            r, c = r[ok], c[ok]
            sil = c[np.isin(gs[r], DISTRAKTOR)]
        kt = np.setdiff1d(np.arange(len(tid)), sil)
        kg = np.where((gb != 0) & (gs == 1))[0]
        gi, ti, S = gid[kg], tid[kt], S[np.ix_(kg, kt)]
        if len(gi) == 0 or len(ti) == 0:
            continue
        onc = np.array([onceki.get(int(g), -1) for g in gi])
        M = 1000.0 * (ti[None, :] == onc[:, None]) + S
        M[S < 0.5 - EPS] = 0
        a, b = linear_sum_assignment(-M)
        ok = M[a, b] > EPS
        a, b = a[ok], b[ok]
        yeni_onceki = {}
        for i, j in zip(a, b):
            g, z = int(gi[i]), int(ti[j])
            if g in son_iz and son_iz[g] != z:
                ev.append(dict(t=t, g=g, eski=son_iz[g], yeni=z, son_t=son_t[g], gk=gk[kg[i]].copy(), zk=tk[kt[j]].copy(),
                               yeni_onceki=iz_son.get(z)))
            yeni_onceki[g] = z
        for g, z in yeni_onceki.items():
            son_iz[g] = z; son_t[g] = t; iz_son[z] = (t, g)
        onceki = yeni_onceki
    return ev
```

#### 8. Bayraklar

```
KAMERA_ESIK = 10.0        # piksel/kare; 40 piksel genişlikte telafisiz IoU 0,60 (Ders 0033 elle örnek)
ORTULME_ESIK = 0.3        # başka bir GT kutusunun kesişimi / bu kutunun alanı
PENCERE = 30
```

```
def gt_kutu(gt, t, g):
    gid, gk, gs, gb = gt[t]
    k = (gb != 0) & (gs == 1)
    ids, bx = gid[k], gk[k]
    j = np.where(ids == g)[0]
    return (bx[j[0]] if len(j) else None), ids, bx
```

```
def bayraklar(ol, gt, A, gorunum, esik_b):
    """Bir olayın üç bayrağı: kamera, örtülme, benzer. Pencere [alt, t]: alt = min(son_t + 1, t - 4), en çok PENCERE kare."""
    t = ol["t"]
    alt = max(1, min(ol["son_t"] + 1, t - 4), t - PENCERE + 1)
    kam = float(np.linalg.norm(A[alt:t + 1, :, 2], axis=1).max())
    ort = 0.0
    for s in range(alt, t + 1):
        bg, ids, bx = gt_kutu(gt, s, ol["g"])
        if bg is None:
            continue
        alan = (bg[2] - bg[0]) * (bg[3] - bg[1])
        for i, b in zip(ids, bx):
            if i == ol["g"]:
                continue
            kes = max(0.0, min(bg[2], b[2]) - max(bg[0], b[0])) * max(0.0, min(bg[3], b[3]) - max(bg[1], b[1]))
            ort = max(ort, kes / alan)
    dist, h = None, None
    yo = ol["yeni_onceki"]
    if yo is not None and yo[1] != ol["g"] and t - yo[0] <= PENCERE:          # yeni iz yakın zamanda başka bir GT'yi izliyordu
        h = yo[1]
        bh, _, _ = gt_kutu(gt, t, h)
        if bh is not None:
            dist = gorunum(t, ol["gk"], bh)
    return dict(kamera=kam >= KAMERA_ESIK, ortulme=ort >= ORTULME_ESIK, benzer=dist is not None and dist <= esik_b,
                kam=kam, ort=ort, dist=dist, takas=h is not None)
```

```
def hsv_hist(im, k):
    x1, y1, x2, y2 = [int(round(v)) for v in k]
    x1, y1 = max(x1, 0), max(y1, 0)
    x2, y2 = min(x2, im.shape[1]), min(y2, im.shape[0])
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    hsv = cv2.cvtColor(im[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256]).ravel()
    return (h / h.sum()).astype(np.float32)
```

```
def bhatt(h1, h2):
    return float(cv2.compareHist(h1, h2, cv2.HISTCMP_BHATTACHARYYA))
```

`rastgele_esik`, dizide rastgele GT çiftlerinin Bhattacharyya uzaklığının %25'lik dilimini verir: 04 için 0,4994 (çift medyanı 0,6388), 05 için 0,3470, 11 için 0,4398, 13 için 0,4353.

```
8c. Test dizileri: olaylar ve nedenler
   MOT17-04: 'benzer' eşiği (rastgele çift uzaklığının %25'lik dilimi) = 0.4994 ; rastgele çift medyanı = 0.6388
   MOT17-05: 'benzer' eşiği (rastgele çift uzaklığının %25'lik dilimi) = 0.3470 ; rastgele çift medyanı = 0.4141
   MOT17-11: 'benzer' eşiği (rastgele çift uzaklığının %25'lik dilimi) = 0.4398 ; rastgele çift medyanı = 0.5229
   MOT17-13: 'benzer' eşiği (rastgele çift uzaklığının %25'lik dilimi) = 0.4353 ; rastgele çift medyanı = 0.5270
   ByteTrack  MOT17-04 olay   56 ; clear() IDSW   56 ; eşit: True
   ByteTrack  MOT17-05 olay  109 ; clear() IDSW  109 ; eşit: True
   ByteTrack  MOT17-11 olay   19 ; clear() IDSW   19 ; eşit: True
   ByteTrack  MOT17-13 olay   55 ; clear() IDSW   55 ; eşit: True
   OC-SORT    MOT17-04 olay  139 ; clear() IDSW  139 ; eşit: True
   OC-SORT    MOT17-05 olay  175 ; clear() IDSW  175 ; eşit: True
   OC-SORT    MOT17-11 olay   36 ; clear() IDSW   36 ; eşit: True
   OC-SORT    MOT17-13 olay  158 ; clear() IDSW  158 ; eşit: True

takipçi     IDSW   kamera   örtülme  benzer      hiçbiri      takas | ortalama boşluk (kare)
ByteTrack    239       80       205      78           19        112 | 25.0 (medyan 7)
OC-SORT      508      170       395     109           72        153 | 18.2 (medyan 3)
```

**Nedenlere göre sayılar** (bayraklar çakışabilir; toplam olay sayısından fazla olabilir). ByteTrack 239 olay: kamera 80 (%33,5), örtülme 205 (%85,8), benzer 78 (%32,6), hiçbiri 19 (%7,9). OC-SORT 508 olay: kamera 170 (%33,5), örtülme 395 (%77,8), benzer 109 (%21,5), hiçbiri 72 (%14,2). Statik 04'te kamera bayrağı 0: bayrak statik sahnede beklendiği gibi sönük. Hareketli dizilerde ByteTrack olaylarının %43,7'si, OC-SORT olaylarının %46,1'i kamera bayraklı.

**Taban oranı olmadan okunmaz.** 3000 rastgele (kare, GT kutusu) çiftinde kamera bayrağı %19,7, örtülme bayrağı %48,8 çıktı. Olaylarda örtülme %78-86 (taban %48,8): ByteTrack için *z* = (205 − 239·0,488)/√(239·0,488·0,512) = 88,4/7,73 = 11,4. Kamera %33,5 (taban %19,7): ByteTrack için *z* = (80 − 239·0,197)/√(239·0,197·0,803) = 32,9/6,15 = 5,35. "Benzer" bayrağı olaylar içinde değil takaslar içinde okunur: ByteTrack'te 78/112 = %69,6, OC-SORT'ta 109/153 = %71,2; rastgele çift için beklenen %25. Yani takasların yaklaşık %70'i görünümü benzeyen iki kişi arasında olur; ReID eklemenin (Ders 0031-0032) en çok bu parçayı onaracağı beklenir (ölçülmedi).

```

kamera bayrağı: statik dizi (04) ile hareketli diziler (05, 11, 13), olay başına oran:
  ByteTrack  04 statik            olay   56 ; kamera   0.0% ; örtülme  85.7% ; benzer  46.4%
  ByteTrack  05, 11, 13 hareketli olay  183 ; kamera  43.7% ; örtülme  85.8% ; benzer  28.4%
  OC-SORT    04 statik            olay  139 ; kamera   0.0% ; örtülme  81.3% ; benzer  22.3%
  OC-SORT    05, 11, 13 hareketli olay  369 ; kamera  46.1% ; örtülme  76.4% ; benzer  21.1%
iki takipçi birlikte 747 olay: örtülmeli olayların kamera ve benzer ile kesişimi: örtülme&kamera 200, örtülme&benzer 176, kamera&benzer 61, üçü 56
taban oranı (3000 rastgele GT kutusu, pencere 5 kare): kamera 19.7% ; örtülme 48.8% ; benzer: rastgele çift için %25 (eşiğin tanımı)
  ByteTrack  'benzer' / 'takas' = 78 / 112 = 69.6%
  OC-SORT    'benzer' / 'takas' = 109 / 153 = 71.2%
```

![Solda ByteTrack ve OC-SORT için kimlik değişimlerinin yüzde kaçında kamera, örtülme, benzer görünüm bayrağı açık ve hiçbirinin açık olmadığı; sağda CVAT anahtar kare aralığına göre ara değerlenen kutu ile GT arasındaki ortalama IoU](gorsel/k7-sek-04.png)

*Şekil 4. Sol: test dizilerinde kimlik değişimi nedenleri (yüzde; bayraklar çakışabilir). Sağ: CVAT anahtar kare aralığı büyüdükçe ara değerlenen GT'nin bozulması (MOT17-05).*

#### 9. Hata örnekleri videosu ve kareler

Her neden için (kamera, örtülme, benzer, hiçbiri) tohumlu rastgele bir olay seçilir; olaydan 24 kare önce ile 11 kare sonrası çizilir. Tüm iz kutuları kimlik numaralarıyla çizilir, GT hedefi beyaz çerçevelidir; olay karesinden itibaren üstte kırmızı bant ve "KIMLIK DEGISIMI eski → yeni (neden)" yazar. Video 7 klip, 252 karedir; OpenCV ile geri okunduğunda 252 kare verdi.

```
=== 9. Hata örnekleri videosu ve şekiller ===
  klip: ByteTrack  MOT17-13 kare  445 GT 161: 87 -> 130 ; neden kamera ; boşluk 26 kare
  klip: ByteTrack  MOT17-05 kare  587 GT  54: 131 -> 125 ; neden ortulme ; boşluk 1 kare
  klip: ByteTrack  MOT17-04 kare 1001 GT   3: 91 -> 117 ; neden hic ; boşluk 187 kare
  klip: OC-SORT    MOT17-13 kare  444 GT 161: 150 -> 217 ; neden kamera ; boşluk 27 kare
  klip: OC-SORT    MOT17-05 kare  637 GT  69: 209 -> 186 ; neden ortulme ; boşluk 6 kare
  klip: OC-SORT    MOT17-13 kare  212 GT  51: 71 -> 56 ; neden benzer ; boşluk 62 kare
  klip: OC-SORT    MOT17-04 kare  551 GT   1: 9 -> 109 ; neden hic ; boşluk 7 kare
video: 0034_hata_ornekleri.mp4 ; yazılan kare 252 ; okunan kare 252 ; 800 x 450 ; 6.87 MB
şekiller: 0034_esik_taramasi.png, 0034_neden_ve_etiket.png, 0034_hata_ornekleri.png

toplam süre 132.8 sn
```

![Dört kırpılmış kare: kamera hareketi nedeniyle, örtülme nedeniyle, benzer görünüm nedeniyle ve nedeni bulunamayan dört kimlik değişimi; beyaz kesikli çerçeve GT hedefi, renkli çerçeveler izler](gorsel/k7-sek-05.png)

*Şekil 5. Dört olay, hedef GT çevresinde kırpılmış. Soldan sağa: kamera (13, kare 445), örtülme (05, kare 587), benzer görünüm (13, kare 212), hiçbiri (04, kare 1001, boşluk 187 kare). Beyaz kesikli çerçeve: GT hedefi.*

#### 10. Kendi kaydın için adımlar

![Türetme kartı: 10. Kendi kaydın için adımlar](gorsel/k7-tur-01.png)

*Türetme kartı: Kendi kaydın için adımlar (adımlar numaralı).*

#### 11. Hangi sahnede hangisi

- **Eşiği ayarlayamıyorsan ByteTrack:** test taramasında *τ* 0,2-0,6 aralığında HOTA 46,7-48,3 arasında kalır; OC-SORT aynı aralıkta 41,9-46,4.
- **MOTA hedefse ve FP pahalıysa OC-SORT düşük *τ*:** MOTA 45,89; FP 7190.
- **Örtülme ve kalabalık baskınsa** (örtülme bayrağı olayların %78-86'sında) ReID ve daha uzun bellek (A\_max) en çok kazandıracak değişikliklerdir; bu derste ölçülmedi.
- **Kamera hareketi baskınsa** (kamera bayrağı hareketli dizilerde olayların %44-46'sında) BoT-SORT'un kamera telafisi (Ders 0033: hareketli dizilerde HOTA 40,43 → 43,01) bu projede denenmedi.

### Sık yapılan hatalar

**Hata 1: Eşiği test dizisinde seçmek.** Belirti: raporlanan HOTA, canlıda tutmuyor. Neden: seçilen eşiğin ölçümü, *K* aday arasındaki en iyi gürültüyü de taşır; *K* = 7 aday için beklenen şişkinlik 1,352 *σ* (Monte Carlo 1,350), bağımsız ölçümün 0'dır (bölüm 4). Düzeltme: eşiği doğrulama dizilerinde seç, test dizilerinde bir kez ölç; test taramasını yalnız tanı olarak göster ve seçimde kullanma. Bu derste test taramasında ByteTrack'in en iyisi 0,4'tü (HOTA 48,34); 0,5'te kaldık (48,12) ve bunu raporladık.

**Hata 2: Takipçileri farklı eşiklerle kıyaslamak.** Belirti: "OC-SORT'un IDSW'si ByteTrack'in iki katı". Neden: 239 ve 508, ByteTrack *τ* = 0,5 ile OC-SORT *τ* = 0,3'ün sayılarıdır; aynı *τ* = 0,5'te 239 ve 236 (*z* = 0,14). *τ* = 0,3'te ByteTrack'in IDSW'si 396'dır. Düzeltme: takipçiyi kendi en iyi eşiğinde ve aynı eşikte iki ayrı tabloda karşılaştır; IDSW'yi eşik ve takipçi farkı olarak ayır. Bu dersin tablosu "kendi en iyisi" tablosudur; HOTA farkı 1,73 puan, IDSW farkı eşik farkıdır.

**Hata 3: Kimlik değişimi sayısını tek başına metrik saymak.** Belirti: "en az IDSW'li ayar en iyi". Neden: *τ* = 0,8'de IDSW en azdır (doğrulamada ByteTrack 70, OC-SORT 67), ama izler yok olur: FN 25 934 ve 30 803, HOTA 30,76 ve 21,05, IDF1 35,12 ve 21,39. Hiç iz üretmeyen takipçi IDSW = 0'dır. Düzeltme: IDSW'yi 1000 GT kutusu başına ve DetA, IDF1 ve HOTA ile birlikte oku; seçimi HOTA gibi dengeli bir ölçütle yap.

**Hata 4: Dizileri birleştirip tek sayıya güvenmek.** Belirti: birleşik IDF1 57,85, ama bir dizide 45. Neden: birleştirme sayaçları toplar; 04 (1050 kare, 45 yaya/kare) birleşik sayıyı sürükler. ByteTrack test dizilerinde IDF1: 04 61,22, 05 45,31, 11 60,58, 13 48,50; HOTA 50,92, 35,41, 53,09, 37,52. Düzeltme: dizi başına tabloyu da ver; dizi sayısı az olduğunda (burada 4 test, 3 doğrulama) farkın bir dizinin davranışı olabileceğini yaz.

**Hata 5: Nedenleri taban oranı olmadan okumak.** Belirti: "kimlik değişimlerinin %86'sı örtülmeden". Neden: kalabalık sahnede rastgele bir GT kutusunun 5 karelik pencerede başka bir kutuyla %30 örtüşme olasılığı da %48,8'dir. Gerçek payı *z* ile oku: ByteTrack örtülme *z* = 11,4, kamera *z* = 5,35 (kamera oranı yalnız %33,5 ama taban %19,7). Düzeltme: her bayrağın taban oranını hesapla; "benzer" bayrağını takasların içinde oku (%70 ve taban %25). Bayrakların eşikleri tanımdır, ayarlı değildir.

**Hata 6: CVAT çıktısını doğrudan MOT diye kullanmak ve anahtar kare aralığını geniş tutmak.** Belirti: bütün izler FN ya da GT'nin kendisi bozuk. Neden: CVAT'ta kare 0 tabanlı, MOT'ta 1 tabanlı; iz kimliği 0 tabanlı; outside = 1 kutuları nesne değil "yok" demektir; ara kareler yalnız anahtar karelerden ara değerlenir. Kare +1 unutulursa her tespit bir kare kaymış GT ile eşleşir. Anahtar kare aralığı 25 olursa ara değerlenen kutuların ortalama IoU'su 0,703, %21,5'i IoU 0,5'in altında (bölüm 2). Düzeltme: dönüşümü, GT'den üretilen XML'le *k* = 1 tam turla sına (fark 0); aralığı kendi sahnenin hız dağılımına göre seç.

**Hata 7: İzci hızını tek ölçümden ve tek başına okumak.** Belirti: "OC-SORT yavaş, ByteTrack kullanayım". Neden: ms/kare koşudan koşuya değişir (geliştirme sırasında ByteTrack 0,96-1,36 ms, OC-SORT 1,49-1,84 ms); sıra sabit, ama bu ≈ 0,4 ms, tespitin 12,24 ms'sinin yanında yuvarlama hatasıdır. Kamera telafisi 26,88 ms'dir. Düzeltme: hız bütçesini tüm hat için çıkar; izci seçimini hız yerine doğruluk ve hata türüne göre yap.

**Hata 8: Kendi olay sayacına güvenmek.** Belirti: olay sayısı raporlanan IDSW'den farklı. Neden: IDSW'nin tanımı ayrıntılıdır: önceki TP'ye bakar, ID transfer sayılmaz, MOT17'de distraktör GT kutuları ve onlarla eşleşen tahminler önce çıkarılır, eşleme bir önceki karedeki eşleşmeyi öne alır. Bunlardan birini atlayan sayaç, ± onlarca olay farkıyla kayar ve nedenler yanlış olaylara bağlanır. Düzeltme: olay sayısını her dizi ve her takipçi için metrik kodunun IDSW'siyle eşitle (bölüm 8c; sekiz satır da `True`).

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Üç tespit eşiğinin gerçek HOTA'sı aynı; ölçüm gürültüsü *σ* = 2 puan. Doğrulama dizilerinde en iyi görünen eşiği seçiyorsun. Seçilen eşiğin beklenen doğrulama sapması ve bağımsız test ölçümünün beklenen sapması nedir?

a) Doğrulama 0; test +1,69

b) Doğrulama +1,69 puan; test 0

c) Doğrulama +0,85 puan; test 0

d) Doğrulama +1,69 puan; test +1,69 puan

**Soru 2.** Bir tespit eşiğinde *TP* = 300, *FN* = 100, *FP* = 200 (DetA = 0,5). Eşiği indirince 60 yeni tespit giriyor; bunların %40'ı doğru. Yeni DetA ve karar nedir?

a) 0,4953; eşiği indirmek zararlı

b) 0,5; fark yok

c) 0,5094; eşiği indirmek yararlı

d) 0,54; eşiği indirmek yararlı

**Soru 3.** Tek bir GT yaya için tahmin kimlikleri kare kare: 5, 5, (eşleşme yok), (eşleşme yok), 9, 9, 5, 5. CLEAR kuralıyla (denklem 44) kaç IDSW sayılır?

a) 0 (ilk ve son kimlik aynı)

b) 1 (yalnız 5 → 9)

c) 3 (boşluk karelerinde de)

d) 2 (5 → 9 ve 9 → 5)

**Soru 4.** İki izcinin IDSW sayıları 100 ve 120. Farkın gürültüyle açıklanıp açıklanamayacağını Poisson yaklaşımıyla nasıl yorumlarsın?

a) *z* = −20/√(220) = −1,35; `|z| < 2`, fark gürültü içinde sayılabilir (olaylar kümeliyse daha da küçük)

b) *z* = −20/100 = −0,2; fark önemsiz

c) *z* = −20/√(20) = −4,5; fark kesin gerçek

d) *z* = −20/√(110) = −1,91; fark kesin gerçek

**Soru 5.** CVAT iz kipinde bir yaya için iki anahtar kare: kare 0'da *x*ₜₗ = 100, kare 10'da *x*ₜₗ = 160 (kutu genişliği 40, aynı). MOT gt.txt'de, CVAT kare 4'e karşılık gelen satırda kare numarası ve *x* nedir?

a) kare 4, *x* = 124

b) kare 5, *x* = 124

c) kare 5, *x* = 130

d) kare 4, *x* = 140

### Kendin yap

1. **Bir kimlik değişimi, üç metrik.** Tek bir yaya, 12 kare, her kare kusursuz tespit. Tahmin kimliği kare 1-8'de 7, kare 9-12'de 9. IDSW, MOTA, IDF1, AssA ve HOTA'yı bul. **Cevap:**  IDSW: kare 9'da önceki TP 7, şimdi 9: 1. MOTA = 1 − 1/12 = 0,9167. IDF1: en iyi eşleme GT ↔ 7 (8 ortak kare): *IDTP* = 8, *IDFN* = 4, *IDFP* = 4 (iz 9'un 4 tespiti). IDF1 = 8/(8 + 2 + 2) = 0,6667. HOTA: DetA = 1. (*GT*, 7) için |*TPA*| = 8, |*FNA*| = 12 − 8 = 4, |*FPA*| = 8 − 8 = 0: *A* = 8/12 = 0,6667; (*GT*, 9): |*TPA*| = 4, |*FNA*| = 8, |*FPA*| = 0: *A* = 4/12 = 0,3333. AssA = (8·0,6667 + 4·0,3333)/12 = 0,5556. HOTA = √(0,5556) = 0,7454. Kod (`degerlendir`) aynı sayıları verdi: IDSW 1, MOTA 0,9167, IDF1 0,6667, AssA 0,5556, HOTA 0,7454. Tek bir kimlik değişimi MOTA'yı 0,083, IDF1'i 0,33 düşürdü: iz kısa olunca fark büyük.
2. **Sınır kuralı.** *TP* = 300, *FN* = 100, *FP* = 200 (DetA = 0,5). Eşiği indirince 60 yeni tespit girecek. Doğru oranları %30, %33,3 ve %40 için yeni DetA'yı hesapla; sınır kuralı hangisinin yararlı olduğunu söylüyor? **Cevap:**  Sınır: DetA/(1 + DetA) = 0,5/1,5 = 1/3. %30: 18 doğru, 42 yanlış: *TP* = 318, *FN* = 82, *FP* = 242; DetA = 318/642 = 0,4953 (düşer). %33,3: 20 doğru, 40 yanlış: 320/(320 + 80 + 240) = 0,5 (değişmez). %40: 324/636 = 0,5094 (artar). Kural *p* > 1/3 diyor: %40 yararlı, %33,3 nötr, %30 zararlı. Dikkat: bu kural yalnız DetA içindir; takipçide düşük skorlu kutu ek kimlik değişimi getirebilir (bölüm 5: *τ* 0,5 → 0,2 ile ByteTrack IDSW 221 → 479), HOTA bu yüzden DetA'dan farklı bir eşikte tepe yapar.
3. **Taban oranı ve anlamlılık.** Bir takipçi 200 kimlik değişimi üretti; 150'sinde örtülme bayrağı açık. Rastgele GT kutularında bayrak oranı %49. *z* değerini hesapla ve yorumla. Aynı takipçinin kamera bayrağı 66/200'de, taban %19,7: *z* nedir? **Cevap:**  Örtülme: beklenen 200·0,49 = 98; √(200·0,49·0,51) = √(49,98) = 7,07; *z* = (150 − 98)/7,07 = 7,36. Örtülme, tesadüfün çok üstünde: kimlik değişimlerinin örtülmeyle yakından ilgisi var. Kamera: beklenen 200·0,197 = 39,4; √(200·0,197·0,803) = 5,62; *z* = (66 − 39,4)/5,62 = 4,73. İkisi de anlamlı; ama olaylar kümelidir (bir kalabalık sahne aynı anda birçok olay üretir), bağımsız varsayımı *z*'yi şişirir. Yorum: nedenleri "yüzde" yerine "tabanın kaç katı" ya da *z* olarak ver; örtülme 150/200 = 0,75 taban 0,49'a göre yalnız 1,5 kat.

## Cevaplar

### Konu 1: Kalman filtresinin türetilmesi

#### Önce hatırla

**Soru 1.** Koşullu dağılım yine Gauss'tur (PML1 (3.27)-(3.28); MML (6.65)-(6.68)):

**Soru 1.** `μ_(1|2) = μ_1 + Σ_12 Σ_22^(−1) (x_2 − μ_2),  Σ_(1|2) = Σ_11 − Σ_12 Σ_22^(−1) Σ_21.`

**Soru 1.** Kovaryans *x*₂'nin değerine bağlı değildir; yalnız ortalama bağlıdır. Bu derste *x*₁ durum, *x*₂ ölçümdür.

**Soru 2.** `Ax ∼ N(Aμ, AΣ A^ᵀ)`: ortalama doğrusal geçer, kovaryans iki yandan *A* ile çarpılır. Bağımsız Gauss'ların toplamı Gauss'tur; ortalamalar ve kovaryanslar toplanır. Bu iki kural tahmin adımının tamamıdır.

**Soru 3.** tr(*AB*) = Σᵢⱼ *A*ᵢⱼ*B*ⱼᵢ = tr(*BA*). tr(*KSK*ᵀ) = Σᵢⱼ *K*ᵢⱼ(*KS*)ᵢⱼ olduğundan gradyan 2*KS*'dir. Ayrıca ∂ tr(*KM*)/∂*K* = *M*ᵀ. Bölüm 4'te bunlarla gradyanı sıfıra eşitleyeceğiz.

#### Kendini sına

**Soru 1: c)** Doğru: gradyan −2*P*⁻*H*ᵀ + 2*KS* = 0 olduğundan `K^(⋆) = P^(−)H^ᵀ S^(−1)` (Bölüm 4, adım 5). *P*⁻*H*ᵀ*R*⁻¹, *S* yerine yalnız *R*'yi böler: tahmin belirsizliğini hesaba katmaz. *HP*⁻*S*⁻¹ boyut olarak uymaz (*m*×*n* yerine *n*×*m* gerekir). *RS*⁻¹ hem boyut hem anlam bakımından yanlıştır: kazanç *R*'yle değil, *P*⁻ ile büyür.

**Soru 2: b)** Doğru: *m* = 2 için *χ*₂²'nin %95 noktası 5,9915. *d*² = 5²/4 + 0 = 6,25 > 5,9915: kapı dışı. 9,4877 yalnız *m* = 4 içindir; aynı tespit 4 boyutlu kapıda (`6,25 < 9,4877`) geçerdi. 3,8415 bir boyutun eşiğidir. *d*² = 2,5, 5/√· ile karışıklıktır (5²/4 olmalı, 5/2 değil).

**Soru 3: d)** Doğru: *P*ₜ₊ₖ = *F*ᵏ*P*ₜ(*F*ᵏ)ᵀ + Σ *F*ʲ*Q*(*F*ʲ)ᵀ (Bölüm 9). *F*ᵏ'daki *k* kayma terimi hız belirsizliğini konuma taşır (*P*ₓₓ + 2*kP*ₓᵥ + *k*²*P*ᵥᵥ). Kodda *σ*ₓ 1,227'den 14,969'a, kapı yarıçapı 7,23'ten 46,52 piksele çıktı. *P*'nin sabit kalması güncellemenin olduğu karede olurdu; tahmin her adımda büyütür. *Q* tek neden değildir.

**Soru 4: b)** Doğru: *P*⁻² − *QP*⁻ − *QR* = 0 ⇒ *P*⁻ = (1 + √5)/2 = 1,618034; *K* = *P*⁻/(*P*⁻ + *R*) = 1,618034/2,618034 = 0,618034 (Bölüm 8). 0,382, 1 − *K*'dır (tahmine verilen ağırlık). *P*⁻ = 1 ve *P*⁻ = 2 durağan denklemi sağlamaz (1 − 1 − 1 = −1; 4 − 2 − 1 = 1).

**Soru 5: a)** Doğru: Joseph biçimi *e*⁺ = (*I* − *KH*)*e*⁻ − *Kv*'nin kovaryansıdır ve *K*'dan bağımsız olarak geçerlidir (Bölüm 4, adım 2); `(I−KH)P^(−)(I−KH)^ᵀ \succeq 0` ve `KRK^ᵀ \succeq 0`. İkinci seçenek kısa biçim (*I* − *KH*)*P*⁻ için doğrudur. Kodda float32'de Joseph da negatif özdeğerli *P* üretti (24/300): kesin garanti yok, asimetri ∼ 10⁻⁶ kaldı. *R*'yi öğrenmez; *R* verilir.

### Konu 2: SORT ve takip metrikleri: MOTA, IDF1, HOTA

#### Önce hatırla

**Soru 1.** Toplam maliyeti en küçük olan birebir eşlemeyi verir. Eşleme min(*n*, *m*) çifttir; fazla satır ya da sütun eşleşmeden kalır. Bu derste satırlar iz tahminleri, sütunlar tespitlerdir. Eşleşmeyen tespit yeni iz olur; eşleşmeyen iz yaşlanır.

**Soru 2.** IoU(*A*, *B*) = |*A* ∩ *B*|/|*A* ∪ *B*| (Jaccard indeksi). Kesişim 5×10 = 50; birleşim 100 + 100 − 50 = 150; IoU = 1/3. Bu derste IoU hem ilişkilendirme maliyetini hem de değerlendirme benzerliğini kurar.

**Soru 3.** Gözlem yoksa güncelleme atlanır: *x*⁺ = *x*⁻, *P*⁺ = *P*⁻. Her karede tahmin çalışır; *P* büyür, kapı genişler. Yeni izde hız bilinmez; *P*₀'ın hız bloğu büyüktür (SORT'ta 10⁴). Böylece ilk ölçüm hızı da hemen düzeltir (Ders 0028, Hata 7).

#### Kendini sına

**Soru 1: b)** Doğru: MOTA = 1 − (20 + 10 + 5)/200 = 0,825. 0,850 IDSW'yi unutur (1 − 30/200). 0,900 yalnız FN'yi sayar. 0,175 hata oranıdır (35/200), MOTA değil.

**Soru 2: c)** Doğru: IDF1 = 2·60/(2·60 + 20 + 40) = 120/180 = 0,667. 0,750, IDP'dir (60/80). 0,600, IDR'dir (60/100). IDF1 ikisinin harmonik ortalamasıdır (0,667). 0,500 = 60/(60 + 20 + 40) Jaccard biçimidir, IDF1 değil.

**Soru 3: a)** Doğru: MOTA = 1 − 1/20 = 0,95. IDF1: *IDTP* = 12, *IDFN* = 8, *IDFP* = 8; 24/40 = 0,60. HOTA: DetA = 1; AssA = (12·12/20 + 8·8/20)/20 = 10,4/20 = 0,52; HOTA = √(0,52) = 0,721. 0,52 AssA'dır, IDF1 değil. HOTA IDF1'e eşit değildir. Birinci ve üçüncü sayıların yer değişimi MOTA ile IDF1'in anlamını karıştırır.

**Soru 4: d)** Doğru: boşluk 4 kare; bu sürede `gecen` 1, 2, 3, 4 olur. Silme koşulu `gecen > max_age` olduğundan `max_age = 4` yeter (4 > 4 yanlış). `max_age = 3` dördüncü karede 4 > 3 ile siler. 5 de çalışır ama en küçük değil. Oyuncakta 5 karelik boşlukta `max_age = 4` kimliği korumadı (IDSW 1), 5 korudu (IDSW 0). Dönüşte `min_hits - 1` kare daha FN kalır.

**Soru 5: b)** Doğru: *α* ≤ 0,70 için 14 değerde (0,05 ... 0,70) TP var; HOTA\_*α* = 0,9055. Kalan 5 değerde (0,75 ... 0,95) TP yok, HOTA\_*α* = 0. HOTA = (14/19)·0,9055 = 0,667; kod 0,6672 verdi. 0,9055 konumu hiç hesaba katmaz (MOTA ve IDF1 gibi). 0,634 0,7×0,9055'tir; *α* ortalaması orantılı değildir, adım sayıyla ilgilidir. 0,758 √(0,7)×0,9055'tir; HOTA'da kök yalnız DetA ve AssA içindir.

### Konu 3: Metrik öğrenme: üçlü kayıp ve açısal marj

#### Önce hatırla

**Soru 1.** Normalleştirme benzerliği kosinüse çevirir: *u*ᵢᵀ*u*ₖ = cos *θ*ᵢₖ ∈ [−1, 1]. Gömmenin uzunluğu benzerliği şişiremez; yalnız yön önemlidir. Sıcaklık logit'leri cos *θ*/*τ* olarak ölçekler: *τ* küçüldükçe softmax keskinleşir, zor negatifler ağırlık kazanır. Bu derste aynı ölçek *s* = 1/*τ* adıyla geri döner.

**Soru 2.** Hemen hemen hiçbir şey. Bu yöntemler yerel komşuluğu korur; kümeler arası uzaklık, kümenin boyutu ve yoğunluğu hakkında güvenilir bilgi vermez. Haritadan çıkan sonuç "şu iki grup ayrışıyor gibi" kadar zayıftır; sayıyla (Recall@K gibi) doğrulanmadıkça kanıt sayılmaz. Bölüm 8'de aynı uyarıyı sayıyla göreceksin.

**Soru 3.** ‖*a* − *b*‖² = ‖*a*‖² + ‖*b*‖² − 2*a*ᵀ*b* = 2 − 2 cos *θ*. *θ* = 60° ise 2 − 2·0,5 = 1. Birim küre üzerinde karesel Öklid uzaklığı ile kosinüs benzerliği aynı sıralamayı verir; bu derste ikisini birbirine çevireceğiz.

#### Kendini sına

**Soru 1: a)** Doğru: ℓ = [0,30 − 0,45 + 0,20]₊ = 0,05. `d_(ap)^2 = 0,30 < d_(an)^2 = 0,45 < d_(ap)^2 + α = 0,50`: negatif pozitiften uzak ama marjın içinde, yani yarı zor. "Kolay" kaybın sıfır olmasını gerektirir (*d*ₐₙ² ≥ 0,50). 0,35 = 0,30 + 0,05 bir toplama hatasıdır. Zor bölge *d*ₐₙ² ≤ *d*ₐₚ² ister; burada negatif pozitiften uzaktır.

**Soru 2: c)** Doğru: *B* = *PK* = 32 çapa; her çapanın *K* − 1 = 3 pozitifi ve (*P* − 1)*K* = 28 negatifi var. 32·3·28 = 2688. 896 = 32·28 pozitifi saymaz. 672 = 32·3·7 negatif sayısını *P* − 1 alır, *K* ile çarpmayı unutur. 32 yalnız çapa sayısıdır.

**Soru 3: b)** Doğru: *m* = 0,5 rad = 28,65°; cos(88,65°) = 0,0236. 0,150 CosFace'in cos 60° − 0,35 değeridir. 0,500 marjsız softmax'ın cos 60°'sidir. −0,479 *θ* = 90° için ArcFace'tir. Marj hedef logit'i 0,5'ten 0,024'e düşürür; ağ bunu kapatmak için açıyı küçültmek zorundadır.

**Soru 4: d)** Doğru: ArcFace ve Proxy-NCA'da bir örneğin terimi yalnız kendi gömmesine ve *C* vekile bağlıdır; batch'te kimin olduğu fark etmez (Bölüm 6: 1,715364 her iki batch'te). Batch-hard'ta en zor negatif batch'ten gelir; havuz küçülürse negatif değişir (1,0648 → 1,4351). Yarı zor da aynı şekilde batch'e bağlıdır. NT-Xent'te negatifler diğer görüntülerdir; batch küçülünce negatif sayısı azalır.

**Soru 5: b)** Doğru: *L*ₘᵢₙ = ln(1 + 99*e*⁻²) = ln 14,398 = 2,667. 0 ölçek yeterince büyük olsaydı yaklaşılan değerdir. 4,605 = ln 100 hiç ayrım yapmayan (tüm logit'ler eşit) softmax'ın kaybıdır; *s* = 1 en iyi durumda bundan iyi, ama sıfır değil. 3,622 = ln(1 + 99*e*⁻¹) en iyi durumdaki logit farkını 2*s* yerine *s* sayar.

### Konu 4: Yeniden tanıma (ReID)

#### Önce hatırla

**Soru 1.** Çapanın pozitifi olması için aynı kimlikten en az iki görüntü gerekir; rastgele batch'te çoğu kimliğin tek görüntüsü olur ve üçlü kayıp tanımsız kalır. PK yapısında *B* = *PK* = 64, çapa başına *K* − 1 = 3 pozitif ve (*P* − 1)*K* = 60 negatif vardır. Batch-hard bunlardan en uzak pozitifi ve en yakın negatifi seçer. Bu derste aynı `batch_hard` işlevini Ders 0030'un kodundan içe aktaracağız.

**Soru 2.** Sert hedef *q* = (0, …, 1, …, 0) yerine doğru sınıfa 1 − ((*N* − 1)/*N*)*ε*, diğer her sınıfa *ε*/*N* verilir. Sert hedefte kaybı sıfıra yaklaştırmak için doğru logit'in sonsuza gitmesi gerekir; yumuşak hedefte en iyi çözümde logit farkı sonludur. Ağ eğitim kimliklerinde aşırı kendinden emin olmaz. Matematik bölümünün 3. adımında bu sonluluğu sayıyla göreceğiz.

**Soru 3.** Aynı gerçek nesneye atanan iz kimliği zaman içinde değişirse IDSW sayılır. Hareket modeli (Kalman, IoU) kısa süreli tahminde iyidir; nesne uzun süre örtülünce ya da iki kişi kesişince tahmin konumu birden çok adayla örtüşür ve eşleme yanlış kişiyi seçer. Görünüm bilgisi konumdan bağımsızdır; bu ders o bilgiyi veren gömmeyi kurar.

#### Kendini sına

**Soru 1: b)** Doğru: *P*(2) = 1/2, *P*(3) = 2/3, *P*(7) = 3/7; AP = (0,5000 + 0,6667 + 0,4286)/3 = 0,5317. İlk doğru eşleşme 2. sırada olduğundan rank-1 sıfırdır (CMC(2) = 1). 0,3254, sıraların terslerinin ortalamasıdır (1/2 + 1/3 + 1/7)/3; AP kesinlikle çalışır, sıranın tersiyle değil. 0,4286 = 3/7 yalnız son kesinliktir ve rank-1 de yanlış. 0,5 ilk doğru eşleşmenin sıra tersidir (MRR benzeri) ve diğer iki eşleşmeyi yok sayar.

**Soru 2: c)** Doğru: çöp (aynı kimlik ve aynı kamera) 3 öğedir; geçerli galeri 20 − 3 = 17. Doğru eşleşme yalnız başka kameradaki aynı kimliktir: `R_q = 2`. Kimlik 8 ve kamera 2 olan 4 öğe çöp değildir; sorgu ile kimliği farklıdır, galeride kalır ve yanlış cevap olabilir. `R_q = 5` kamerayı yok sayar; geçerli galeriyi 20 bırakmak dışlamayı hiç uygulamamak demektir (sorgu kendini 1. sırada bulur). 15, kimlik 8'in 4 öğesini de yanlışlıkla çıkarır ve `R_q = 5` ile birlikte tutarsızdır.

**Soru 3: d)** Doğru: `q_y = 1 − 9/10·0,2 = 0,82`, *q*ᵢ = *ε*/*N* = 0,02 (0,82 + 9·0,02 = 1). Durağan nokta *p* = *q*: `z_y − z_i = ln(0,82/0,02) = ln 41 = 3,7136`. İlk seçenek sert hedeftir (yumuşatma yok). İkinci seçenek hedefi 1 − *ε* ve *ε*/(*N* − 1) olarak kurar (fark ln 36 = 3,584); makalenin denklem 3'ü bu değildir. Üçüncü seçenek hedefi doğru kurar, ama oranı *ε*'e böler; diğer sınıfın hedefi *ε*/*N* = 0,02'dir, *ε* değil.

**Soru 4: a)** Doğru: boyut başına ortalama kare değer 1 ve 512 boyut vardır: `(1/B) Σ_b‖f̂_b‖^2 = D = 512`. Ters yayılımda `Σ_b∂L/∂f_b = 0` ve `Σ_b f̂_b∂L/∂f_b = 0`: ne ortalama ne ölçek değişir. 22,6 normun kendisidir, kare norm değil (ortalama kare normun kökü). 1 boyut başına değerdir. Dördüncü seçenek ikinci özdeşliği yok sayar: gradyan ölçeği değiştirmez ama ortalamayı da değiştirmez.

**Soru 5: c)** Doğru: ısınma uzunluğu 1200/12 = 100 adım; *η*(50) = *η*₀(0,1 + 0,9·50/100) = 0,55 *η*₀ = 1,925×10⁻⁴. 1,75×10⁻⁴ ısınmanın 0'dan başladığını varsayar (*η*₀/2). 3,5×10⁻⁵ başlangıç değeridir (*t* = 0). 3,5×10⁻⁴ ısınma bittikten sonraki değerdir (*t* ≥ 100).

### Konu 5: DeepSORT ve ByteTrack

#### Önce hatırla

**Soru 1.** Yenilik *z̃* = *z* − *Hx̂* ve kovaryansı *S* = *HPH*ᵀ + *R* için *S* = *LL*ᵀ ise *w* = *L*⁻¹*z̃* birim kovaryanslı Gauss'tur ve *d*² = *z̃*ᵀ*S*⁻¹*z̃* = *w*ᵀ*w*, 4 bağımsız standart normalin kareler toplamıdır: *χ*₄². Bu dağılımın %95'lik kuantili 9,4877'dir. Gerçek eşleşmenin %95'i kapıdan geçer.

**Soru 2.** Maliyet 1 − IoU (iz için Kalman tahmin kutusu, tespit kutusu); Macar algoritması toplam maliyeti en aza indirir; `IoU < 0,3` olan çiftler eşleşme sayılmaz. `max_age`, bir izin güncellenmeden kaç kare yaşayacağını belirler; örtülme bundan uzunsa iz silinir ve nesne yeni kimlikle döner. Ders 0029'un oyuncağında `max_age = 1` bir kimlik değişimi verdi, `max_age = 5` vermedi.

**Soru 3.** Her tespit kutusundan kırpıntı alınır, ağdan geçirilir, çıkan vektör iz galerisindeki vektörlerle karşılaştırılır. Birim normda ‖*a* − *b*‖² = 2 − 2 cos *θ* olduğundan kosinüs uzaklığı 1 − *a*ᵀ*b* olur ve tek bir iç çarpımla hesaplanır; norm uzaklığa karışmaz. Normalleştirilmeyen vektörde 1 − *a*ᵀ*b* kosinüs uzaklığı değildir.

#### Kendini sına

**Soru 1: b)** Doğru: köşegen *S* için *d*⁽¹⁾ = Σₘ Δₘ²/*S*ₘₘ = 100/25 + 25/25 + (0,005)²/10⁻⁴ + 0 = 4 + 1 + 0,25 = 5,25 ≤ 9,4877. 5,00, *γ* bileşenini unutmaktır: oran varyansı çok küçük olduğundan 0,005 fark bile 0,25 katkı verir. 25,00, *S* yerine standart sapma kullanmaktır (100/5 + 25/5 + …). Kapı *χ*₄²'e göre alınır; 5,25 bu eşiğin altındadır.

**Soru 2: c)** Doğru: *P*ₙ = *p* + *n*²*v* + *nq* + *w*(*n* − 1)*n*(2*n* − 1)/6; *n* = 3: 4 + 9 + 0,75 + 0,01·(2·3·5)/6 = 4 + 9 + 0,75 + 0,05 = 13,80. 13,75, hız süreç gürültüsü terimini (0,05) atlamaktır. 7,00, hız belirsizliğini *n* ile doğrusal ekleyip (4 + 3) *n*²'yi unutmaktır. Belirsizlik *ikinci dereceden* büyür; bu yüzden uzun örtülmüş bir izin Mahalanobis kapısı hızla genişler.

**Soru 3: a)** Doğru: yüksek = {*D*₁}; 1. aşamada *T*₁-*D*₁ (0,5 ≥ 0,2); *T*₂ kalır. Düşük = {*D*₂, *D*₄} (*D*₃ skor `0,08 < 0,1` olduğundan arka plandır; IoU'su 0,9 olsa da kullanılmaz). 2. aşamada yalnız kalan iz *T*₂ vardır: *T*₂-*D*₂ (0,4). *D*₄, *T*₁ ile 0,6 örtüşür ama *T*₁ 1. aşamada eşleşmiştir; 2. aşamaya yalnız *kalan* izler girer. Eşleşmeyen düşük kutu silinir, yeni iz açmaz.

**Soru 4: d)** Doğru: *c*ᵢⱼ = *λd*⁽¹⁾ + (1 − *λ*)*d*⁽²⁾ *λ* = 0'da yalnız *d*⁽²⁾'dir, ama *b*ᵢⱼ = *b*ᵢⱼ⁽¹⁾*b*ᵢⱼ⁽²⁾ kapıları hâlâ çarpılır. Makale kapıyı olanaksız atamaları dışlamak için tutar. Kapıyı kaldırmak uzak bir kişiye görünüm benzerliği yüzünden eşleşmeye izin verir.

**Soru 5: c)** Doğru (makale §3): düşük skorlu kutular çoğunlukla ağır örtülme ya da hareket bulanıklığı taşır, görünüm güvenilmez. Makalenin Tablo 1'inde ikinci aşamada IoU yerine ReID kullanmak MOTA'yı yaklaşık bir puan düşürür. Hız gerekçesi ikincildir; Macar her maliyet matrisiyle çalışır.

### Konu 6: BoT-SORT ve OC-SORT

#### Önce hatırla

**Soru 1.** Güncelleme yapılamaz; yalnız `P_(k|k−1) = FP_(k−1|k−1) F^T + Q` yinelenir. Sabit hız modelinde konum varyansı yaklaşık *n*² ile büyür (hız belirsizliği her karede konuma eklenir). Ders 0032'de örtülü karenin *a* = 1'den 10'a çıkması *S*[0, 0]'ı 83'ten 1219'a taşıdı. Bu, kapıyı büyütür ama tahmin kutusunun nerede olduğunu daha az bilmeye de yol açar.

**Soru 2.** Birinci aşama: izler × yüksek skorlu kutular (≥ *τ* = 0,6), 1 − IoU maliyetiyle Macar, IoU ≥ 0,2. İkinci aşama: birinci aşamada eşleşmeyen onaylı izler × düşük skorlu kutular ([0,1; 0,6)), yalnız IoU. Düşük skorlu kutuların doğruluğu 0,442 çıktı (yüksek skorlularda 0,942); bir izin desteği olmadan yeni iz açılırsa yanlış pozitif çoğalır.

**Soru 3.** Köşe noktaları seç (Shi-Tomasi), Lucas-Kanade ile bir sonraki karede izle, eşleşen çiftlerden bir dönüşüm uydur. Yürüyen insanın noktaları arka planın hareketini değil kendi hareketini taşır; en küçük kareler aykırı değere duyarlıdır, bu yüzden dayanıklı kestirim (RANSAC) gerekir. Bu derste bu yapıyı kamera telafisinde kullanacağız.

#### Kendini sına

**Soru 1: b)** Doğru: *M̃* her iki'li çifte *M* uygular, *T̃* yalnız `(x_c, y_c)`'ye eklenir. `x_c′ = 1,1·200 − 20 = 200`; `y_c′ = 1,1·100 + 5 = 115`; *w*′ = 33, *h*′ = 88; hız yalnız *M* ile ölçeklenir: 3,3 ve −1,1. Birinci seçenek *T*'yi unutur. Üçüncü seçenek hızı telafi etmez (denklem 7'de hız da *M̃* ile dönüşür). Dördüncü seçenek *w*, *h*'yi dışarıda bırakır; makale bu çiftleri de *M* ile taşır.

**Soru 2: c)** Doğru: `d^(cos) = 0,2 < 0,25` ama *d*ⁱᵒᵘ = 0,6 ≥ 0,5 (çift uzak), koşulun ikinci kolu sağlanmaz; *d̂*ᶜᵒˢ = 1 ve *C* = min(0,6; 1) = 0,6. 0,1, yakınlık kapısını unutmaktır (0,5·0,2); aynı görünümdeki ama başka yerdeki kişiyi indirimle eşleştirirdi. Karşılaştır: *d*ⁱᵒᵘ = 0,3 ve *d*ᶜᵒˢ = 0,2 olsaydı *C* = min(0,3; 0,1) = 0,1 olurdu.

**Soru 3: a)** Doğru: sanal gözlemler yalnız `t_1 < t < t_2` için, yani *t* = 11, …, 15: 5 tane. *z̃*ₜ = 100 + 30 (*t* − 10)/6 = 100 + 5(*t* − 10); *t* = 13 için 115. *t* = 16 için gözlem gerçektir (olağan güncelleme), sanal değil: altı sanal gözlem demek *t*₂'yi saymaktır. 113, eğimi 30/6 yerine 30/7 hesaplamaktır (aralığı *t*₂ − *t*₁ + 1 almak).

**Soru 4: d)** Doğru: std(*δθ*) = √2 *σ*/(*v* Δ*t*), Δ*t* ile ters orantılıdır. Δ*t* = 1: √2/2 = 0,707; Δ*t* = 3: √2/6 = 0,236. Yer değiştirme *v* Δ*t* büyür, gürültü aynı kalır. √3 ve 9 ters orantıyı yanlış yorumlamaktır. Bedeli: Δ*t* büyüdükçe doğrusal hareket varsayımı bozulur; makale Δ*t* = 3 seçer.

**Soru 5: b)** Doğru (Algoritma 1, satır 11-17): eşleşmeyen izlerin son gözlem kutuları ile eşleşmeyen tespitler arasında ikinci bir IoU eşlemesi yapılır; eşleşen iz yeniden etkinleşir (`tracked = True`) ve ORU çalışır. Birinci seçenek tahmin kutusunu kullanır; oysa durup kalan nesnede tahmin ileri gitmiştir ve OCR'nin bütün amacı tahmini bırakıp gözleme dönmektir. OC-SORT ReID kullanmaz (üçüncü seçenek yanlış); OCR yeni iz açmaz (dördüncü).

### Konu 7: Proje: ByteTrack ve OC-SORT ile takip

#### Önce hatırla

**Soru 1.** MOTA = 1 − (|*FN*| + |*FP*| + |*IDSW*|)/|*gtDet*|: kimlik hatası yalnız, aynı GT kimliğinin *bir önceki* TP'sindeki iz kimliğinden farklı bir izle eşleştiği karede bir kez sayılır. IDF1 GT izleri ile tahmin izleri arasında tek bir küresel eşleme kurar ve izin tamamı boyunca kimliği tutan kare sayısına bakar. HOTA, √(DetA·AssA): tespit ve ilişkilendirmeyi eşit tartar. Bu derste üçünü aynı iki izciye birlikte uygulayacağız, çünkü biri tek başına yanıltır.

**Soru 2.** ByteTrack: *τ* üstü kutular birinci aşamada (iz × yüksek skorlu kutu), [0,1; *τ*) aralığı ikinci aşamada eşlenir; düşük skorlu kutular tek başına iz açamaz. OC-SORT (bizim yazımız): *τ* altı kutular hiç görülmez, SORT gibi tek aşamalı eşleme yapılır. Makaleler varsayılan olarak ByteTrack için *τ* = 0,6, OC-SORT için 0,6 kullanır (OC-SORT §5.1: MOT20 için 0,4). Bu derste varsayılanı kullanmayacağız; ayarlayacağız.

**Soru 3.** Ders 0021'de kare düzeyinde bölmenin sızıntı yarattığını ölçtük: doğrulamadaki bir karenin yakın kopyaları eğitimdeydi. Burada sızıntı başka biçimde gelir: eşiği test sonucuna bakarak seçersen test ölçümü artık seçimin bir parçasıdır ve iyimserdir. Bu derste bu iyimserliğin büyüklüğünü kapalı biçimde türetecek ve Monte Carlo ile ölçeceğiz.

#### Kendini sına

**Soru 1: b)** Doğru: *K* = 3 için *E*[max] = 3/(2√*π*) *σ* = 0,8463·2 = 1,69 puan; seçimi görmemiş test ölçümünün beklenen sapması 0'dır. Üçüncü seçenek *σ* yerine 0,8463'ü 1'le çarpar (*σ* hesaba girmemiş). Birinci seçenek rolleri ters çevirir. Dördüncü seçenek testin de şiştiğini sanar; test ancak seçimde kullanılırsa şişer (hata 1).

**Soru 2: c)** Doğru: 24 tespit doğru, 36 yanlış: *TP* = 324, *FN* = 76, *FP* = 236; DetA = 324/636 = 0,5094. Sınır kuralı: *p* = 0,4 > DetA/(1 + DetA) = 1/3. 0,4953 %30 doğru olsaydı çıkardı (`p = 0,3 < 1/3`). 0,5 tam *p* = 1/3 içindir. Dördüncü seçenek yeni yanlış kutuları paydaya katmaz (324/(324 + 76 + 200) = 0,54).

**Soru 3: d)** Doğru: IDSW, bir TP'nin önceki TP'sinden farklı bir kimlikle eşleşmesidir. Kare 5'te önceki TP 5 (kare 2), şimdi 9: IDSW. Kare 6: önceki 9, aynı: yok. Kare 7: önceki 9, şimdi 5: IDSW. Toplam 2. Boşluk kareleri TP değildir (FN) ve IDSW'ye girmez; boşluğun uzunluğu sayıyı değiştirmez (üçüncü seçenek yanlış). Birinci seçenek "ilk ve son aynı" diye düşünür, ama aradaki kimlik değişimi yine iki kez sayılır.

**Soru 4: a)** Doğru: farkın varyansı *n*₁ + *n*₂ = 220, *z* = −20/14,83 = −1,35. `|z| < 2`: bu sayıyla "daha iyi" demek için kanıt yok; kümeli olaylarda gerçek varyans daha büyüktür, *z* daha da küçülür. İkinci seçenek *n*₁'e böler; üçüncü seçenek farkın kendisinin karekökünü varyans sayar; dördüncü seçenek ortalama sayının karekökünü kullanır (varyans toplamdır, ortalama değil).

**Soru 5: b)** Doğru: *x*(4) = 100 + (160 − 100)·4/10 = 124; MOT kare = 4 + 1 = 5 (CVAT 0 tabanlı, MOT 1 tabanlı). Birinci seçenek kare kaymasını unutur (hata 6: tüm eşleşmeler bir kare kayar). Üçüncü seçenek aralığı ortadan keser (*x* için orta nokta 130 kare 5'in değeridir, kare 4'ün değil). Dördüncü seçenek ne kareyi ne de *x*'i doğru hesaplar.

## Ders özeti

- Kalman filtresi tahmin ve güncelleme adımlarından oluşur; yenilik kovaryansı *S* ve kazanç ile durum düzeltilir. Mahalanobis yasaklamasında 4 serbestlik dereceli ki-kare eşiği 9,4877'dir. Gözlem kaçınca belirsizlik büyür.
- SORT 1 − IoU maliyetiyle Macar eşlemesi yapar; `min_hits` ve `max_age` iz yaşam döngüsünü belirler. MOTA tespite, IDF1 kimlik tutarlılığına ağırlık verir; HOTA DetA ve AssA'yı birleştirir.
- Üçlü kayıp marjla çalışır; batch-hard en zor örneği seçer. CosFace cos θ − *m*, ArcFace cos(θ + *m*) kullanır. Başarı Recall@K ve mAP@R ile ölçülür.
- ReID sorgu ve galeri arasında kameralar arası eşleme yapar; aynı kamera eşleşmeleri dışlanır. Kimlik ve üçlü kayıp BNNeck ile birlikte kullanılır; yeniden sıralama sonucu iyileştirir.
- DeepSORT her iz için son 100 öznitelik tutar ve yaşa göre kademeli eşleme yapar. ByteTrack düşük skorlu kutuları da ikinci aşamada eşler; görünüm özniteliği kullanmaz ve hızlıdır.
- BoT-SORT kamera hareketini afin dönüşümle telafi eder. OC-SORT örtülmede biriken Kalman hatasını gözlem merkezli yeniden güncellemeyle düzeltir.
- Proje ölçümü: takipçi başına IDF1 ve kimlik değişim sayısı, eşik taraması, hata örnekleri; eşikler doğrulama dizisinde seçilir, testte bir kez ölçülür.

## Gezinme

- Önceki ders: Derin Öğrenme 5.7 — Bölütleme (yakında)
- Sonraki ders: Derin Öğrenme 5.9 — Video, poz, OCR, derinlik, veri ve anomali (yakında)
- Aşama dizini: [Derin Öğrenme 5 — Modern bilgisayarlı görü: dizin](https://rose-omer.github.io/ml-yol-haritasi/asama-5/index.html)
- Kod (depo): [https://github.com/rose-omer/ml-yol-haritasi](https://github.com/rose-omer/ml-yol-haritasi)

## Kaynaklar

Kaynak 1: [Bewley ve ark. — Simple Online and Realtime Tracking (SORT)](https://arxiv.org/abs/1602.00763) — Konu 1: , arXiv 1602.00763. §3.2 kestirim modeli (durum [*u*, *v*, *s*, *r*, *u̇*, *v̇*, *ṡ*], sabit hız, en-boy oranı sabit, Kalman çerçevesi, ilişkilendirme yoksa yalnız tahmin); §4 Kalman kovaryanslarının ayarlanması; Kalman'ın özgün makalesi bu çalışmada [14] olarak anılır. Konu 2: , arXiv 1602.00763. §3.2 kestirim modeli (durum [*u*, *v*, *s*, *r*, *u̇*, *v̇*, *ṡ*], sabit hız, ilişkilendirme yoksa yalnız tahmin); §3.3 veri ilişkilendirme (IoU uzaklığı, Macar, IoUₘᵢₙ, örtülmede IoU'nun davranışı); §3.4 iz oluşturma ve silme (deneme süresi, `T_(Lost)`, yeni kimlikle yeniden başlama); §4.1 metrikler (MOTA, MOTP, FP, FN, ID sw, Frag). Konu 5: , arXiv 1602.00763 §3 (Ders 0029'da türetildi; bu derste temel çizgi olarak kullanıldı). Konu 6: , arXiv 1602.00763 §3 (OC-SORT'un üzerine kurulduğu durum: [*u*, *v*, *s*, *r*, *u̇*, *v̇*, *ṡ*]; Ders 0029). Konu 7: , arXiv 1602.00763 §3 (OC-SORT'un ve bu projedeki iki takipçinin ortak iskeleti; Ders 0029).

Kaynak 2: [Wojke, Bewley, Paulus — Simple Online and Realtime Tracking with a Deep Association Metric (DeepSORT)](https://arxiv.org/abs/1703.07402) — Konu 1: , arXiv 1703.07402. §2.1 iz yönetimi ve Kalman filtresi (8 boyutlu durum, sabit hız, doğrusal gözlem modeli, *A*ₘₐₓ); §2.2 denklem (1) Mahalanobis uzaklığı, denklem (2) kapı göstergesi, eşik *t*⁽¹⁾ = 9,4877. Konu 4: , arXiv 1703.07402. §2: görünüm tanımlayıcısı, iz başına son 100 tanımlayıcı, kosinüs uzaklığı, denklem (3)-(5). Ders 0032'de kodlanır. Konu 5: , arXiv 1703.07402. §2.1 durum uzayı ve iz yaşam döngüsü; §2.2 denklem (1)-(6): Mahalanobis uzaklığı ve kapısı (9,4877), 100 öznitelikli galeri ve kosinüs uzaklığı, *λ* birleşimi; §2.3 eşleme kademesi ve Liste 1; son aşamada IoU eşlemesi; §3 değerlendirme (*λ* = 0, *A*ₘₐₓ = 30). Konu 6: , arXiv 1703.07402 §2 (*h* ile ölçeklenen gürültü, görünüm kaydı; BoT-SORT'un karşılaştırdığı birleşim).

Kaynak 3:  — Konu 1: Murphy — Probabilistic Machine Learning: An Introduction (PML1). §3.2 çok değişkenli Gauss, (3.26)-(3.28) koşullu dağılım; Şekil 3.9 çevresinde Kalman filtresine "bir sonraki kitapta" diye atıf (türetme yoktur).

Kaynak 4: [Deisenroth, Faisal, Ong — Mathematics for Machine Learning](https://mml-book.github.io/book/mml-book.pdf) — Konu 1: . §6.5.1, (6.65)-(6.68) koşullu Gauss; (6.67)'den sonraki not: Kalman filtresi Gauss koşullamadır.

Kaynak 5:  — Konu 1: Aşama 1, Ders 0008 (Bayes çıkarımı, Gauss koşullamanın Schur tümleyeniyle ispatı) ve Ders 0001 (matris türevi). Aşama 5, Ders 0018 (Macar eşlemesi, kapı) ve Ders 0029 (SORT).

Kaynak 6: [Luiten ve ark. — HOTA: A Higher Order Metric for Evaluating Multi-Object Tracking](https://arxiv.org/abs/2009.07736) — Konu 2: , arXiv 2009.07736. §4.1 CLEAR MOT, denklem (2)-(3) (MOTA, MOTP, IDSW tanımı, MOTA eşlemesi); §4.2 IDF1, denklem (4)-(6); §5 HOTA, denklem (10)-(16) (TPA, FNA, FPA, çifte Jaccard, eşleme (15), *α* ortalaması); §6 ayrıştırma, denklem (17)-(21) (LocA, DetA, AssA). Konu 5: , arXiv 2009.07736 (ölçütler; Ders 0029). Konu 6: , arXiv 2009.07736 (ölçütler; Ders 0029). Konu 7: , arXiv 2009.07736. §4.1 CLEAR MOT (denklem 2, 3; IDSW tanımı, ID transfer), §4.2 IDF1 (denklem 4-6), DetA, AssA, HOTA (denklem 18-21), Ek: IDSW'nin biçimsel tanımı (denklem 44).

Kaynak 7:  — Konu 2: Luiten, TrackEval (GitHub: JonathonLuiten/TrackEval): MOTChallenge için HOTA, CLEAR ve Identity metriklerinin referans uygulaması; `MotChallenge2DBox` MOT17 ön işlemesi.

Kaynak 8:  — Konu 2: MOT17 (motchallenge.net): `gt.txt`, `det.txt` ve `seqinfo.ini` biçimi; eğitim dizilerinin GT'si ve hazır DPM, FRCNN, SDP tespitleri.

Kaynak 9:  — Konu 2: Aşama 5, Ders 0018 (Macar algoritması) ve Ders 0028 (Kalman). Sonraki dersler: Ders 0032 (DeepSORT, ByteTrack) ve Ders 0033 (BoT-SORT, OC-SORT) SORT üzerine kurulur.

Kaynak 10: [Schroff, Kalenichenko, Philbin — FaceNet: A Unified Embedding for Face Recognition and Clustering](https://arxiv.org/abs/1503.03832) — Konu 3: , arXiv 1503.03832. §2 ilgili işler (çift ve doğrulama kaybı ile üçlü kaybın farkı); §3.1 üçlü kayıp, denklem (1)-(3) ve gömmenin birim küreye kısıtlanması; §3.2 üçlü seçimi, çevrimiçi (batch içi) üretim, kimlik başına örnek sayısı, tüm çapa-pozitif çiftleri ve en zor negatif, çöküş uyarısı, yarı zor negatif denklem (4). Konu 4: , arXiv 1503.03832. §3.1 üçlü kayıp (Ders 0030'da türetildi; burada *α* = 0,3 ile yeniden kullanıldı).

Kaynak 11: [Deng ve ark. — ArcFace: Additive Angular Margin Loss for Deep Face Recognition](https://arxiv.org/abs/1801.07698) — Konu 3: , arXiv 1801.07698. §3.1 softmax denklem (1), normalize softmax denklem (2), toplamsal açısal marj denklem (3), birleşik marj cos(*m*₁*θ* + *m*₂) − *m*₃ denklem (4); "Numerical Similarity" (hedef logit eğrileri, Şekil 4) ve "Geometric Difference" (karar sınırı, Şekil 5); ArcFace, CosFace ve SphereFace karşılaştırması.

Kaynak 12: [Luo ve ark. — Bag of Tricks and A Strong Baseline for Deep Person Re-identification](https://arxiv.org/abs/1903.07071) — Konu 3: , arXiv 1903.07071. Bu derste yalnız ileriye bağ için anılır: üçlü kaybı ve kimlik kaybını birlikte kullanan BNNeck (Ders 0031). Konu 4: , arXiv 1903.07071. §2 standart temel çizgi; §3.1 ısınma ve denklem (1); §3.2 rastgele silme; §3.3 etiket yumuşatma, denklem (2)-(3); §3.4 son adım; §3.5 BNNeck ve Şekil 5-6; §3.6 merkez kaybı, denklem (4)-(6); §4 Tablo 1 (hilelerin tek tek eklenmesi), Tablo 2 (BNNeck: *f*ₜ, *f*ᵢ, Öklid ve kosinüs), Tablo 3 (alanlar arası), Tablo 4 (karşılaştırma ve "RK" yeniden sıralama).

Kaynak 13:  — Konu 3: Aşama 2, Ders 0022 (t-SNE ve UMAP), Aşama 5, Ders 0011 (NT-Xent ve sıcaklık). Sonraki ders: Ders 0031, bu dersin kayıplarıyla yeniden tanıma temel çizgisi.

Kaynak 14:  — Konu 4: Aşama 3, Ders 0021 (etiket yumuşatma), Aşama 5, Ders 0030 (üçlü kayıp ve `batch_hard`), Ders 0028-0029 (Kalman, SORT, IDSW). Sonraki ders: Ders 0032, ReID gömmesinin DeepSORT'ta kullanımı ve ByteTrack.

Kaynak 15: [Zhang ve ark. — ByteTrack: Multi-Object Tracking by Associating Every Detection Box](https://arxiv.org/abs/2110.06864) — Konu 5: , arXiv 2110.06864. §1 ve Şekil 2 (düşük skorlu kutuların atılmasının yol açtığı kayıp); §3 BYTE ve Algoritma 1 (yüksek ve düşük skorlu ayrım, iki aşamalı eşleme, yeniden doğum); §4.1 uygulama ayrıntıları (*τ* = 0,6, IoU eşiği, 30 kare); §4.2 Tablo 1 (benzerlik türleri), Şekil 3 (eşik duyarlılığı). Konu 6: , arXiv 2110.06864 §3 (iki aşamalı eşleme; BoT-SORT'un ve bu dersteki temel çizginin iskeleti; Ders 0032). Konu 7: , arXiv 2110.06864. §3 (Algoritma 1: `D_(high)` ve `D_low` ayrımı, iki aşamalı eşleme); uygulama ayrıntıları ("Implementation details": *τ* = 0,6 varsayılan) ve "Robustness to detection score threshold" paragrafı (`τ_(high)` 0,2'den 0,8'e; Şekil 3).

Kaynak 16:  — Konu 5: Aşama 5, Ders 0028 (Kalman, Mahalanobis kapısı), Ders 0029 (SORT, MOTA, IDF1, HOTA), Ders 0030-0031 (görünüm gömmesi). Sonraki ders: Ders 0033, BoT-SORT ve OC-SORT.

Kaynak 17: [Aharon, Orfaig, Bobrovsky — BoT-SORT: Robust Associations Multi-Pedestrian Tracking](https://arxiv.org/abs/2206.14651) — Konu 6: , arXiv 2206.14651. §3.1 Kalman durumu (*x*, *y*, *w*, *h*) ve gürültü matrisleri (denklem 1-4); §3.2 kamera hareketi telafisi, seyrek akış ve afin dönüşümün durum ve kovaryansa uygulanması (denklem 5-9); §3.3 EMA görünüm kaydı ve IoU-ReID birleşimi (denklem 10-13, *θ*ᵢₒᵤ = 0,5, `θ_emb = 0,25`); §4 deneyler; Ek A algoritma, Ek B Kalman modeli.

Kaynak 18: [Cao ve ark. — Observation-Centric SORT: Rethinking SORT for Robust Multi-Object Tracking](https://arxiv.org/abs/2203.14360) — Konu 6: , arXiv 2203.14360. §3.1-3.2 SORT'un sahte güncellemesi ve üç sınırlama (denklem 1-5); §4.1 ORU (denklem 6-7); §4.2 OCM (denklem 8) ve OCR; §5.1 uygulama ayrıntıları (*λ* = 0,2, Δ*t* = 3, IoU eşiği 0,3); Tablo 3 (DanceTrack), Tablo 5-7 (ablasyonlar); Ek A (yön gürültüsünün Δ*t*'ye bağımlılığı); Algoritma 1. Konu 7: , arXiv 2203.14360. §4 (ORU, OCM, OCR; Algoritma 1); §5.1 uygulama ayrıntıları (tespit eşiği 0,6, MOT20 için 0,4; *λ* = 0,2, Δ*t* = 3, IoU eşiği 0,3).

Kaynak 19:  — Konu 6: Aşama 5, Ders 0018 (Macar), Ders 0028 (Kalman), Ders 0029 (SORT, MOTA, IDF1, HOTA), Ders 0032 (ByteTrack). Aşama 4, Ders 0021 ve Ders 0012 (seyrek optik akış ve düzlem dönüşümü). Sonraki ders: Ders 0034, proje.

Kaynak 20:  — Konu 7: TrackEval: [github.com/JonathonLuiten/TrackEval](https://github.com/JonathonLuiten/TrackEval) (HOTA, CLEAR ve Identity metriklerinin resmî uygulaması; bu derste `asama-5/veri/TrackEval` altındaki klon). Veri: MOT17, motchallenge.net resmî eğitim dizileri (GT ile).

Kaynak 21:  — Konu 7: Aşama 5, Ders 0018 (Macar), 0021 (bölme ve sızıntı), 0028 (Kalman), 0029 (metrikler), 0031 ve 0032 (ReID ve ByteTrack), 0033 (OC-SORT, kamera hareketi ve tespit önbelleği). Sonraki ders: Ders 0035, video anlama.

Takıldığın adımı yorumlara yaz; ders numarasını ve adımı belirt.
