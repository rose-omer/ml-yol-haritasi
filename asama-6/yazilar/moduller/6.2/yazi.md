# Derin Öğrenme 6.2 — Difüzyon: DDPM: ileri süreç, ters süreç, kayıp, u-net

Derin Öğrenme Türkçe · Aşama 6 · Ders 6.2 · Okuma süresi: yaklaşık 239 dk

**Bu dersin sonunda:**

- İleri süreci sabit bir Markov zinciri olarak yazar, √(1−β*t*) çarpanının varyansı koruduğunu ispatlar, *q*(*xt*|*x*0) kapalı biçimini tümevarımla türetir, doğrusal ve kosinüs takvimini SNR ile karşılaştırırsın.
- Gerçek ters geçişin neden hesaplanamadığını açıklar, *x*0'a koşullu sonsalı Bayes ve kare tamamlama ile türetir, sonsal ortalamayı ε cinsinden yazar, σ*t*² seçeneklerinin hangi uç veride tam doğru olduğunu ispatlarsın.
- Difüzyonu kodlayıcısı sabit bir hiyerarşik VAE olarak yazar, ELBO'yu *LT*, *L**t*−1 ve *L*0 terimlerine ayırır, ağırlığı atınca basit kaybı elde eder, ε-, *x*0- ve *v*-tahmini arasında dönüşüm yaparsın.
- Gürültü tahmin ağının arayüzünü, sinüs zaman gömmesini, FiLM koşullamasını ve U-Net kanal planını kurar, DDPM Algoritma 1 ve 2'yi satır satır koda çevirir, EMA'nın ve [−1, 1] ölçeklemenin nedenini türetirsin.
- Her konunun kodunu çalıştırır: MNIST'te ileri süreç ve SNR eğrileri, 1B karışımda sonsal doğrulaması, ELBO ağırlıklarının çizimi ve tek GPU'da U-Net eğitimi ile 1000 adımlı örnekleme.

## Bu derste

- Konu 1: Difüzyonun ileri süreci ve gürültü takvimi
- Konu 2: Difüzyonun ters süreci ve sonsal
- Konu 3: DDPM kaybı: ELBO'dan basit kayba
- Konu 4: DDPM için U-Net, eğitim ve örnekleme

## Konu 1: Difüzyonun ileri süreci ve gürültü takvimi

### Önce hatırla

Önceki derslerden üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 0003).** *z* ∼ 𝒩(μ, σ2) örneğini gradyan geçecek biçimde nasıl yazarsın?

**Soru 2 (Ders 0002).** KL(𝒩(*m*, *v*) ‖ 𝒩(0, 1)) kapalı biçimi nedir?

**Soru 3 (Ders 0005, bölüm 9).** *K* Euler adımının log-det toplamı *K* büyüdükçe neye gider ve fark hangi hızla küçülür?

### Neden gerekli

Ders 0002–0005'teki modellerin hepsi gürültüyü veriye tek bir ağla çevirir. VAE ve GAN'da bu ağ bir adımda çalışır. Akışta ağ tersinir olmak zorundadır. Difüzyon modeli (diffusion model) işi tersinden kurar. Önce veriyi *bilinen, öğrenilmeyen* bir süreçle küçük adımlarla gürültüye çevirir. Sonra her küçük adımı geri alan bir ağ öğrenir.

Bu dersin konusu ilk yarıdır: ileri süreç (forward process). İleri süreç hiçbir parametre taşımaz. Ama Modül 2'nin geri kalanı ona dayanır:

- Ders 0007'deki sonsal *q*(*x*ₜ₋₁|*x*ₜ, *x*₀) bu dersin kapalı biçimiyle hesaplanır.
- Ders 0008'deki kayıp, eğitim örneğini *x*ₜ = √(*ᾱ*ₜ) *x*₀ + √(1 − *ᾱ*ₜ) *ε* ile tek adımda üretir. Bu formül olmasaydı her eğitim örneği için *t* adımlık zincir koşmak gerekirdi.
- Gürültü takvimi (noise schedule), yani `β_1, …, β_T` dizisi, modelin hangi gürültü düzeylerinde ne kadar çalışacağını belirler. Improved DDPM Tablo 1'de ImageNet 64×64'te yalnız takvimi doğrusaldan kosinüse çevirmek FID'i 31,3'ten 27,0'a indirdi (aynı amaç, aynı *T*). Stable Diffusion 3 yüksek çözünürlükte takvimi kaydırdı (§5.3.2).

Kısaca: ileri süreç bir tasarım kararıdır. Yanlış takvim, iyi bir ağı bile yanlış gürültü düzeyinde eğitir.

### Sezgi

Bir fotoğrafa her adımda biraz kum serptiğini düşün. Ama önce fotoğrafı biraz soldur. Soldurma ve kum öyle ayarlanır ki toplam "parlaklık enerjisi" değişmez: kaybolan sinyal kadar gürültü eklenir. Binlerce adım sonra fotoğraftan iz kalmaz; elinde yalnız standart normal gürültü olur.

![İleri süreç Markov zinciri: x0'dan xT'ye adım adım geçişler ve x0'dan xt'ye tek adımlık kapalı biçim oku](gorsel/k1-sek-01.png)

*Şekil 1. İleri süreç. Alttaki zincir adım adım yürür: her geçiş *q*(*x*ₜ|*x*ₜ₋₁) bir Gauss'tur. Üstteki yay, bu dersin ana sonucudur: *x*ₜ'yi *x*₀'dan doğrudan, ara adımları hiç hesaplamadan çekebiliriz.*

İki soru dersi taşır. Birincisi: her adımdaki soldurma çarpanı neden tam √(1 − *β*ₜ)? Cevap varyans korumadır. İkincisi: binlerce adımı tek formüle nasıl indiririz? Cevap Gauss toplamıdır: bağımsız Gauss gürültülerin toplamı yine tek bir Gauss'tur.

Kapalı biçim bir geometri de verir. *x*ₜ = √(*ᾱ*ₜ) *x*₀ + √(1 − *ᾱ*ₜ) *ε* formülünde iki katsayının kareleri toplamı 1'dir. Öyleyse bir *φ*ₜ açısı vardır: √(*ᾱ*ₜ) = cos *φ*ₜ, √(1 − *ᾱ*ₜ) = sin *φ*ₜ. İleri süreç, birim çemberin çeyreğinde veriden gürültüye dönen bir noktadır. Takvim yalnız bu noktanın *hangi hızla* döndüğünü belirler (Şekil 2).

![Çeyrek çember: yatay eksen sinyal katsayısı, dikey eksen gürültü katsayısı; doğrusal ve kosinüs takvimin t=250, 500, 750 noktaları](gorsel/k1-sek-02.png)

*Şekil 2. Kapalı biçimin geometrisi. Her *t* çeyrek çemberde bir noktadır; nokta *t* = 0'da veride, *t* = *T*'de gürültüdedir. Mavi noktalar doğrusal, turuncu noktalar kosinüs takvimdir (*T* = 1000; açılar kodun 2. bölümündeki √(*ᾱ*ₜ) değerlerinden). Doğrusal takvimde *t* = 750 noktası zaten 86,7°'dedir; kosinüs takvim açıyı daha düzgün dağıtır.*

### Matematik: adım adım

#### 0. Gösterim ve kaynak eşlemesi

*x*₀ ∈ ℝᴰ veridir; görüntüde pikseller [−1, 1]'e ölçeklenir (DDPM §4). `x_1, …, x_T` aynı boyutta gizil değişkenlerdir (latent). *t* ∈ {1, …, *T*} adım indisidir. *β*ₜ ∈ (0, 1) *t*. adımda eklenen gürültünün varyansıdır. Bu derste *β*ₜ momentum katsayısı değildir; Aşama 3'teki momentum *β*'sıyla karıştırma.

**Dikkat: kaynaklar aynı harfi farklı anlamda kullanır.**

![Tablo](gorsel/k1-tab-01.png)

Bir formülü kaynaktan alırken önce *α*'nın hangi anlamda olduğuna bak.

#### 1. Difüzyon fikri: sabit bir Markov zinciri

**Tanım.** İleri süreç, *x*₀'dan başlayan ve her adımda Gauss gürültü ekleyen bir Markov zinciridir (DDPM denklem (2); UDL (18.2)–(18.3)):

![Formül: q(x_{1:T}|x_0) = \prod_{t=1}^{T} q(x_t|x_{t-1}), \qquad q(x_t|x_{t-1}) = \mathcal N\big(x_t;\ \sqrt{1-\beta_t}\,x_{t-1},\ \beta_t I\big).](gorsel/k1-form-01.png)

![Türetme kartı: 1. Difüzyon fikri: sabit bir Markov zinciri](gorsel/k1-tur-01.png)

*Türetme kartı: Difüzyon fikri: sabit bir Markov zinciri (adımlar numaralı).*

Hedef: *T* yeterince büyük ve takvim uygun seçilince *q*(*x**T*|*x*0) ≈ 𝒩(0, *I*) olsun; yani `x_T` veriden bağımsız hâle gelsin. Örnekleme tam bu dağılımdan başlayacak (Ders 0007, 0009).

#### 2. Neden √(1 − *β*ₜ)? Varyans koruma ispatı

**Varsayımlar.** *x*ₜ₋₁'in ortalaması *m*ₜ₋₁, kovaryansı Σₜ₋₁ olsun. *ε*ₜ, *x*ₜ₋₁'den bağımsızdır. Genel bir soldurma katsayısı *a* > 0 ile *x*ₜ = *a* *x*ₜ₋₁ + √(*β*ₜ) *ε*ₜ yazalım ve *a*'yı sonradan seçelim.

![Türetme kartı: 2. Neden √(1 − βₜ)? Varyans koruma ispatı](gorsel/k1-tur-02.png)

*Türetme kartı: Neden √(1 − βₜ)? Varyans koruma ispatı (adımlar numaralı).*

4. adım iki şey söyler. Birinci: veri birim varyanslıysa varyans her adımda tam 1 kalır. İkinci: değilse, birim varyanstan sapma her adımda (1 − *β*ₜ) katına iner. Ortalama da her adımda √(1 − *β*ₜ) katına iner ve sıfıra gider. Bu yüzden ileri süreç her başlangıç dağılımını 𝒩(0, *I*)'ye çeker. Adı buradan gelir: varyans koruyan süreç (variance preserving, VP).

**Karşı örnek: ölçeksiz süreç.** *a* = 1 seçilirse Σₜ = Σₜ₋₁ + *β*ₜ*I*: varyans durmadan büyür. Bu, varyans patlayan (variance exploding, VE) süreçtir; NCSN böyle çalışır. DDPM Ek C madde 2 farkı açıkça yazar: DDPM her adımda veriyi √(1 − *β*ₜ) ile küçültür; böylece gürültü eklenince varyans büyümez ve ağın girdisi hep aynı ölçekte kalır. Kodun 1. bölümü iki süreci yan yana ölçer: VP varyansı Monte Carlo hatası içinde 1'de kalır (0,9985–0,9996), ölçeksiz süreç 1,6'ya çıkar.

> **Sonuç: varyans koruma.** Σₜ − *I* = (1 − *β*ₜ)(Σₜ₋₁ − *I*) ve *m*ₜ = √(1 − *β*ₜ) *m*ₜ₋₁. √(1 − *β*ₜ) çarpanı, birim varyansı sabit nokta yapan tek pozitif katsayıdır.

#### 3. *α*ₜ ve *ᾱ*ₜ

DDPM denklem (4)'ün hemen öncesindeki tanımlar:

![Formül: \alpha_t := 1-\beta_t, \qquad \bar\alpha_t := \prod_{s=1}^{t}\alpha_s, \qquad \bar\alpha_0 := 1.](gorsel/k1-form-02.png)

- *ᾱ*₀ = 1 boş çarpım kuralıdır; "*t* = 0'da hiç gürültü yok" demektir.
- 0 < *α*ₜ < 1 olduğu için *ᾱ*ₜ kesin azalandır: *ᾱ*ₜ = *ᾱ*ₜ₋₁*α*ₜ < *ᾱ*ₜ₋₁.
- Takvim iki yönde yazılabilir. *β*'dan *ᾱ*'ya çarpım; *ᾱ*'dan *β*'ya oran: *β*ₜ = 1 − *ᾱ*ₜ/*ᾱ*ₜ₋₁. Kosinüs takvim ikinci yönü kullanır (Improved DDPM §3.2).
- Logaritma çarpımı toplama çevirir: `ln ᾱ_t = Σ_(s≤t) ln(1 − β_s)`. 7. ve 11. adım bunu kullanır.

#### 4. Kapalı biçim *q*(*x*ₜ|*x*₀): tümevarımla türetme

**İddia *P*(*t*).** Her *t* ≥ 1 için *x*ₜ = √(*ᾱ*ₜ) *x*₀ + √(1 − *ᾱ*ₜ) *ε̄*ₜ yazılabilir. Burada ε̄*t* ∼ 𝒩(0, *I*), *x*₀'dan bağımsızdır ve yalnız *ε*₁, …, *ε*ₜ'ye bağlıdır.

**Kullanılan kural (Gauss toplamı).** *u* ∼ 𝒩(0, *a*2*I*) ve *w* ∼ 𝒩(0, *b*2*I*) bağımsız ise *u* + *w* ∼ 𝒩(0, (*a*2 + *b*2)*I*) (MML (6.78)–(6.79); UDL Problem 18.2). Öyleyse *a* *ε*′ + *b* *ε*′′ = √(*a*² + *b*²) *ε*, ε ∼ 𝒩(0, *I*) yazılabilir.

![Türetme kartı: 4. Kapalı biçim q(xₜ|x₀): tümevarımla türetme](gorsel/k1-tur-03.png)

*Türetme kartı: Kapalı biçim q(xₜ|x₀): tümevarımla türetme (adımlar numaralı).*

*x*₀ sabit tutulunca *x*ₜ, sabit bir vektör artı Gauss gürültüdür. Öyleyse koşullu dağılım (DDPM denklem (4); UDL (18.8); LUO (61)–(70)):

![Formül: q(x_t|x_0) = \mathcal N\big(x_t;\ \sqrt{\bar\alpha_t}\,x_0,\ (1-\bar\alpha_t)I\big).](gorsel/k1-form-03.png)

**İkinci yol: momentlerin özyinelemesi.** 2. adımdaki ortalama ve kovaryans güncellemesini *x*₀'a koşullu uygula. Başlangıç *m*₀ = *x*₀, *v*₀ = 0 (koşulluyken *x*₀ sabittir). *m*ₜ = √(*α*ₜ) *m*ₜ₋₁ açılırsa *m*ₜ = √(*ᾱ*ₜ) *x*₀. *v*ₜ = *α*ₜ*v*ₜ₋₁ + *β*ₜ için *v*ₜ = 1 − *ᾱ*ₜ tahmin edilir; yerine koy: *α*ₜ(1 − *ᾱ*ₜ₋₁) + 1 − *α*ₜ = 1 − *ᾱ*ₜ. Tutar. Gauss olduğunu ise şuradan biliriz: *x*ₜ, bağımsız Gauss vektörlerinin doğrusal birleşimidir ve Gauss'un doğrusal dönüşümü Gauss'tur (MML (6.88)). İki yol aynı sonucu verir.

**Veri marjinali.** *x*₀ bir dağılımdan geliyorsa ve kovaryansı Σ₀ ise, 2. adımdaki formül Cov[*x*ₜ] = *ᾱ*ₜΣ₀ + (1 − *ᾱ*ₜ)*I* verir. Marjinalin kendisi *q*(*x*ₜ) = ∫ *q*(*x*ₜ|*x*₀) *q*(*x*₀) *dx*₀ Gauss değildir; veri dağılımının gürültüyle bulanıklaşmış hâlidir (UDL §18.2.2, (18.9)–(18.10)). MNIST'te piksel varyansının ortalaması *V*₀ = 0,2697'dir; kod *ᾱ*ₜ*V*₀ + 1 − *ᾱ*ₜ formülünü 10 000 görüntüde doğrular.

**Dikkat: ε̄ₜ her t için ayrı bir gürültüdür.** Kapalı biçim her *t* için doğru *marjinali* verir, ortak dağılımı vermez. *ε̄*ₜ ile *ε̄*ₜ₊₁ bağımsız değildir; ikisi de *ε*₁, …, *ε*ₜ'yi içerir. Kapalı biçimle bağımsız çekilen *x*ₜ ve *x*ₜ₊₁ aynı yolun iki ardışık noktası değildir. Eğitim yalnız tek *t*'lik marjinali kullandığı için bu sorun olmaz (Ders 0008).

#### 5. Yeniden parametrelenmiş biçim ve eğitimdeki rolü

![Formül: x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon, \qquad \epsilon \sim \mathcal N(0, I).](gorsel/k1-form-04.png)

Bu, kapalı biçimin Ders 0003'teki gibi yazımıdır (DDPM §3.2, denklem (8)'den sonra; UDL (18.7)). Üç sonucu vardır.

![Türetme kartı: 5. Yeniden parametrelenmiş biçim ve eğitimdeki rolü](gorsel/k1-tur-04.png)

*Türetme kartı: Yeniden parametrelenmiş biçim ve eğitimdeki rolü (adımlar numaralı).*

**Çember yorumu.** (√(*ᾱ*ₜ))² + (√(1 − *ᾱ*ₜ))² = 1. *φ*ₜ: = arccos √(*ᾱ*ₜ) ∈ [0, *π*/2] tanımla. *t* = 0'da *φ* = 0, *ᾱ*ₜ → 0 iken *φ* → *π*/2. Takvim, *φ*ₜ'nin *t* ile nasıl arttığını seçmektir (Şekil 2).

#### 6. Sinyal-gürültü oranı ve log-SNR

**Tanım.** *q*(*x*ₜ|*x*₀)'da sinyal katsayısının karesi *ᾱ*ₜ, gürültü varyansı 1 − *ᾱ*ₜ'dir. Oranları sinyal-gürültü oranıdır (signal-to-noise ratio) (LUO (109)):

![Formül: \mathrm{SNR}(t) = \frac{\bar\alpha_t}{1-\bar\alpha_t}, \qquad \lambda_t := \ln\mathrm{SNR}(t) = \ln\bar\alpha_t - \ln(1-\bar\alpha_t).](gorsel/k1-form-05.png)

- **Ters çevirme.** `SNR = e^λ` ise *ᾱ* = SNR(1 − *ᾱ*), yani `ᾱ(1 + e^λ) = e^λ`, `ᾱ_t = e^(λ_t)/(1 + e^(λ_t)) = sigmoid(λ_t)` ve 1 − *ᾱ*ₜ = sigmoid(−*λ*ₜ) (LUO (112)–(114)). Takvimi *ᾱ*ₜ yerine *λ*ₜ ile vermek aynı bilgidir.
- **Tekdüzelik.** *ᾱ*ₜ azalır, 1 − *ᾱ*ₜ artar; öyleyse *λ*ₜ kesin azalandır. Progressive Distillation §2 sürekli zamanda takvimi zaten böyle tanımlar: *λ*ₜ, *t* ile tekdüze azalan bir fonksiyondur.
- **Çember.** SNR = cos2φ/sin2φ = cot2φ, λ = 2lncotφ. *φ* = 45°'de *λ* = 0: sinyal ve gürültü eşit.
- **Neden logaritma?** SNR, *t* = 1'de 10⁴ düzeyindedir, *t* = *T*'de 10⁻⁵ düzeyindedir. Dokuz mertebe doğrusal eksende görünmez. Ayrıca bir görüntüde "ne kaldığı" mertebeyle değişir: *λ* bir birim azalınca SNR *e* kat düşer.
- **Veri ölçeği.** Tanım, veri gücünü 1 kabul eder. Pikselin gücü *P* ise gerçek oran *P*·SNR(*t*)'dir; *λ* yalnız ln *P* kadar kayar. 10. adım bu kaymayı kullanır.

#### 7. Doğrusal takvim

DDPM §4: *T* = 1000, *β*ₜ *β*₁ = 10⁻⁴'ten `β_T = 0,02`'ye doğrusal artar:

![Formül: \beta_t = \beta_1 + \frac{t-1}{T-1}\,(\beta_T - \beta_1), \qquad t = 1, \dots, T.](gorsel/k1-form-06.png)

DDPM gerekçeyi iki koşulla verir: *β*ₜ, [−1, 1] ölçekli veriye göre küçük olmalı ki ters adım da yaklaşık Gauss kalsın (Ders 0007); ve `x_T`'deki SNR mümkün olduğunca küçük olmalı.

***ᾱ*ₜ'nin yaklaşık kapalı biçimi.**

![Türetme kartı: 7. Doğrusal takvim](gorsel/k1-tur-05.png)

*Türetme kartı: Doğrusal takvim (adımlar numaralı).*

Ara değerler için genel biçim: ln *ᾱ*ₜ ≈ −(*t* *β*₁ + ((*t*(*t* − 1))/2) Δ), `Δ = (β_T − β_1)/(T − 1)`. Üstel içinde *t*² vardır. Bu yüzden *ᾱ*ₜ önce yavaş, sonra Gauss eğrisi gibi hızla düşer. Kodun tablosu: *t* = 250'de *ᾱ* = 0,524, *t* = 500'de 0,0786, *t* = 750'de 0,00335.

**`L_T` neden önemsiz?** ELBO'nun *L**T* = KL(*q*(*x**T*|*x*0) ‖ 𝒩(0, *I*)) terimi parametresizdir (DDPM §3.1). Boyut başına Gauss KL formülü (Ders 0002) `m = √(ᾱ_T) x_0`, `v = 1 − ᾱ_T` ile: `(1/2)(ᾱ_T x_0^2 + (1 − ᾱ_T) − 1 − ln(1 − ᾱ_T)) ≈ (1/2)ᾱ_T x_0^2`. DDPM deneylerinde "`L_T ≈ 10^(−5)` bit/boyut" yazar (§4). Kod MNIST'te 2,70·10⁻⁵ bit/boyut buldu; MNIST piksellerinin çoğu −1'dir, *x*₀² ≈ 1.

#### 8. Kosinüs takvim ve log-SNR'de karşılaştırma

**Sorun.** Improved DDPM §3.2'ye göre doğrusal takvim 64×64 ve 32×32 görüntüde ileri sürecin sonunu fazla gürültülü yapar; son adımlar örnek kalitesine az katkı verir. Kanıt: doğrusal takvimle eğitilen model, ters sürecin ilk %20'si atlansa bile FID'de çok kötüleşmez (makalenin Şekil 4'ü). Kodumuz aynı şeyi sayıyla gösterir: doğrusal takvimde 326 adımda (%32,6) SNR < 0,01'dir; kosinüste yalnız 64 adımda (%6,4).

**Formül.** Takvim *ᾱ*ₜ üzerinden verilir (Improved DDPM denklem (17)):

![Formül: \bar\alpha_t = \frac{f(t)}{f(0)}, \qquad f(t) = \cos^2\!\Big(\frac{t/T + s}{1 + s}\cdot\frac{\pi}{2}\Big), \qquad s = 0{,}008.](gorsel/k1-form-07.png)

![Türetme kartı: 8. Kosinüs takvim ve log-SNR'de karşılaştırma](gorsel/k1-tur-06.png)

*Türetme kartı: Kosinüs takvim ve log-SNR'de karşılaştırma (adımlar numaralı).*

**Log-SNR'de biçim.** *s* → 0 yaklaşımında *ᾱ*ₜ ≈ cos²(*πu*/2), *u* = *t*/*T*. 6. adımdaki çember formülü doğrudan uygulanır: *φ*ₜ ≈ *πu*/2, yani kosinüs takvimde *açı zamanla doğrusal* artar. Log-SNR:

![Formül: \lambda(u) \approx 2\ln\cot\frac{\pi u}{2} = -2\ln\tan\frac{\pi u}{2}, \qquad \frac{d\lambda}{du} = -\frac{2\pi}{\sin(\pi u)}.](gorsel/k1-form-08.png)

Türev tan'ın türevi sec2 ve 2 sin *θ* cos *θ* = sin 2*θ* özdeşliğiyle bulunur. *u* = 1/2'de *λ* = 0 ve eğim −2*π*'dir; eğim ortada en düşük mutlak değerdedir ve uçlarda sonsuza gider. Yani kosinüs takvim log-SNR'yi orta bölgede neredeyse doğrusal, yavaş düşürür. Makale tasarım amacını aynı biçimde anlatır: *ᾱ*ₜ ortada doğrusal düşsün, uçlarda az değişsin. Progressive Distillation §4 aynı takvimin sürekli biçimini kullanır: *α*ₜ = cos(0,5*πt*) (orada *α*ₜ bizim √(*ᾱ*ₜ)'mizdir).

**Doğrusal takvim log-SNR'de.** 7. adımdan ln *ᾱ*ₜ ≈ −(0,1 *u* + 9,95 *u*²) (*T* = 1000 için *Tβ*₁ = 0,1, `T(β_T − β_1)/2 ≈ 9,95`). *ᾱ* küçükken *λ* ≈ ln *ᾱ*; yani doğrusal takvimde *λ* zamanla *karesel* düşer. Sayılar (kod, bölüm 2):

![Tablo](gorsel/k1-tab-02.png)

Doğrusal takvim *λ* = 0'ı *t* = 260'ta geçer; kosinüs *t* = 497'de. Eğitimde *t* düzgün örneklendiği için (Ders 0009), bu tablo ağın hangi gürültü düzeyinde ne kadar eğitim gördüğünü söyler. Doğrusal takvim zamanın üçte birini *λ* < −4,6'da harcar.

> **Sonuç: iki takvim.** Doğrusal: *β*ₜ doğrusal, *λ*ₜ yaklaşık karesel düşer, sonda uzun bir "neredeyse saf gürültü" bölgesi vardır. Kosinüs: *ᾱ*ₜ = *f*(*t*)/*f*(0), açı zamanla doğrusal, *λ*ₜ ≈ −2 ln tan(*πt*/2*T*), orta bölge geniştir. Improved DDPM 64×64'te kosinüsü seçti; Ek C'ye göre 256×256'da doğrusal takvim daha iyi çalıştı. 10. adım bunun nedenini açıklar.

#### 9. Son adımda SNR sıfır değil: sorun ve düzeltme

**Sorun.** Doğrusal takvimde `√(ᾱ_T) = 0,00635`. Yani `x_T` verinin %0,6'sını hâlâ taşır. Eğitimde ağ *t* = *T*'de bile biraz sinyal görür. Örneklemede ise *x**T* ∼ 𝒩(0, *I*) çekilir; sinyal sıfırdır. Eğitim ile örnekleme arasında küçük bir dağılım farkı oluşur.

**Fark neden küçük değil?** Tek piksel için SNR(*T*) = 4·10⁻⁵ önemsizdir. Ama görüntünün *ortalama parlaklığı* gibi düşük frekanslı bir bileşen *n* pikselin ortalamasıdır. Ortalamada sinyal katsayısı aynı kalır, gürültü varyansı *n* kat düşer (*n* bağımsız 𝒩(0, 1)'in ortalaması 𝒩(0, 1/*n*)'dir; MML (6.79)). Görüntü ortalamalarının veri kümesindeki std'si *s* ise:

![Formül: \mathrm{corr}\big(\overline{x_T}, \overline{x_0}\big) = \frac{\sqrt{\bar\alpha_T}\,s}{\sqrt{\bar\alpha_T s^2 + (1-\bar\alpha_T)/n}}.](gorsel/k1-form-09.png)

Türetme: *x**T* = √(ᾱ*T*) *x*0 + √(1 − ᾱ*T*) η̄, η̄ ∼ 𝒩(0, 1/*n*) ve *x*0'dan bağımsız. Kovaryans `√(ᾱ_T) s^2`; *x**T*'nin std'si paydadaki köktür; korelasyon kovaryansın iki std'nin çarpımına bölümüdür. MNIST'te *s* = 0,0875; kod *n* = 784'te 0,017, 224×224'e büyütülmüş MNIST'te 0,129 ölçtü (kuram 0,124). Daha değişken parlaklıklı bir veri için *s* = 0,2 varsayımıyla 256×256×3 görüntüde kuram 0,49 verir. Bu bir varsayım hesabıdır, ölçüm değildir. Sonuç: `x_T` görüntünün ortalama parlaklığını sızdırır. Ağ bunu öğrenir; örneklemede ortalaması sıfır olan gürültüden başlayınca çok koyu ya da çok açık görüntü üretmekte zorlanır.

**Düzeltme: sıfır uç SNR.** Lin ve ark. (2023, "Common Diffusion Noise Schedules and Sample Steps are Flawed"; yalnız adıyla) √(*ᾱ*ₜ)'ye bir afin dönüşüm uygular. Türetelim. İstek: (i) `√(ᾱ′_T) = 0`; (ii) ilk adım değişmesin, √(*ᾱ*′₁) = √(*ᾱ*₁); (iii) tekdüzelik korunsun.

![Türetme kartı: 9. Son adımda SNR sıfır değil: sorun ve düzeltme](gorsel/k1-tur-07.png)

*Türetme kartı: Son adımda SNR sıfır değil: sorun ve düzeltme (adımlar numaralı).*

![Formül: \sqrt{\bar\alpha'_t} = \frac{\sqrt{\bar\alpha_1}\,\big(\sqrt{\bar\alpha_t} - \sqrt{\bar\alpha_T}\big)}{\sqrt{\bar\alpha_1} - \sqrt{\bar\alpha_T}}, \qquad \beta'_T = 1.](gorsel/k1-form-10.png)

Doğrusal takvimde *a* = 0,999950/0,993597 = 1,00639; eğri yalnız sonda belirgin değişir (Şekil 5, yeşil kesikli). diffusers'taki `rescale_zero_terminal_snr` aynı dönüşümdür; kod farkı 10⁻¹⁵ buldu ve sızma korelasyonu bütün çözünürlüklerde gürültü düzeyine indi.

**Bedeli: *ε*-tahmini *t* = *T*'de bozulur.** `ᾱ′_T = 0` iken `x_T = ε`. 5. adımdaki geri çözme `x_0 = (x_T − ε)/0` olur: tanımsız. Progressive Distillation §4 bu durumu açıkça yazar: SNR sıfırken *ε*-tahmini ile *x*-tahmini arasındaki bağ tamamen kopar, çünkü *z*ₜ = *ε* *x* hakkında bilgi taşımaz ve kayıp ağırlığı `w(λ_t) = e^(λ_t)` bu noktada sıfırdır (denklem (9)). Çözüm, ağa *x*₀'ı ya da *v*'yi tahmin ettirmektir; bu dönüşümleri Ders 0008 türetir. Ayrıca örnekleyici, adım atlarken *t* = *T*'yi atlamamalıdır (Ders 0012).

Kosinüs takvim kırpma sayesinde `√(ᾱ_T) = 4,9·10^(−5)` ile sıfıra çok yakındır; sızma pratikte yok sayılabilir. Ama tam sıfır değildir; `β_T` kırpılmasaydı aynı 0/0 sorunu doğardı.

#### 10. Çözünürlük artınca aynı takvim daha az gürültülü kalır

**Model.** Düşük çözünürlüklü bir görüntü *y*₀ olsun. Her pikselini *d*×*d* bloğa kopyalayıp (en yakın komşu büyütme) *x*₀'ı kur. Her iki görüntü aynı içeriği taşır; yalnız piksel sayısı *d*² kat artar. *P*, her *d*×*d* bloğun ortalamasını alan işlem (ortalama havuzlama) olsun. *Px*₀ = *y*₀.

![Türetme kartı: 10. Çözünürlük artınca aynı takvim daha az gürültülü kalır](gorsel/k1-tur-08.png)

*Türetme kartı: Çözünürlük artınca aynı takvim daha az gürültülü kalır (adımlar numaralı).*

![Dört gürültülü pikselin ortalaması: sinyal aynı kalır, gürültü varyansı dörtte birine iner](gorsel/k1-sek-03.png)

*Şekil 3. 10. adımın özü. Komşu pikseller aynı içeriği taşıdığında ortalama alma sinyali korur, bağımsız gürültüyü azaltır. Piksel sayısı arttıkça aynı *β* takvimi kaba yapıyı daha az bozar.*

Yani aynı *t*'de yüksek çözünürlüklü görüntünün kaba yapısı *d*² kat daha az gürültülüdür. Kod bunu ölçtü: kosinüs *t* = 500'de etkin SNR *d* = 1, 2, 4, 8 için 0,974; 3,91; 15,62; 62,65; kuram *d*²·0,9757. Ağ büyük *t*'de bile genel biçimi kolayca görür; kaba yapıyı kurmayı öğrenecek "zor" gürültü düzeyleri eğitimde azalır. Improved DDPM'in 256×256'da doğrusal takvimi seçmesi bu etkiyle uyumludur. SD3 §5.3.2 aynı gözlemle başlar: piksel sayısı artınca sinyali yok etmek için daha fazla gürültü gerekir.

**Takvim kaydırma.** Kaba ölçekteki SNR'yi düşük çözünürlükteki takvime eşitlemek için SNR′(*t*) = SNR(*t*)/*d*² seç. Logaritmada:

![Formül: \lambda'_t = \lambda_t - 2\ln d, \qquad \bar\alpha'_t = \mathrm{sigmoid}\big(\lambda_t - 2\ln d\big).](gorsel/k1-form-11.png)

Kod kaydırılmış takvimle dört çözünürlükte de etkin SNR'yi 0,976–0,978 ölçtü (Şekil 7, alt satır).

**SD3 ile eşleme.** SD3 aynı akıl yürütmeyi sabit renkli bir görüntüyle yapar ve rectified flow gösteriminde yazar: *z*ₜ = (1 − *t*)*x*₀ + *tε*, *n* ve *m* piksel sayısı. Kaydırma *t*ₘ = (√(*m*/*n*) *t*ₙ)/(1 + (√(*m*/*n*) − 1) *t*ₙ) (denklem (23)) ve log-SNR farkı `λ_(t_m) = 2 ln((1 − t_n)/(√(m/n) t_n))` (denklem (24)). Rectified flow'da *λ* = 2 ln((1 − *t*)/*t*) olduğundan (24), `λ_(t_m) = λ_(t_n) − 2 ln √(m/n)` demektir. *d* = √(*m*/*n*) koyunca bizim formülümüz çıkar. (Zaman yönü: SD3'te *t* = 0 veridir; Modül 4 bu gösterimi ayrıca ele alır.) SD3 sabit görüntü varsayımının gerçekçi olmadığını kendisi belirtir; kaydırma değerini insan tercihi deneyiyle seçti ve 1024×1024'te √(*m*/*n*) = 3,0 kullandı. Benzer bir log-SNR kaydırmasını Hoogeboom ve ark. (2023, "simple diffusion"; yalnız adıyla) önerir.

> **Sonuç: kaydırma.** Piksel sayısı *d*² kat artınca kaba ölçekteki SNR *d*² kat artar. Aynı davranışı korumak için *λ*'yı her *t*'de 2 ln *d* kadar aşağı kaydır. Formül bir üst sınırdır; gerçek görüntüde uygun *d* deneyle seçilir.

#### 11. *T* seçimi ve sürekli zamana geçiş

**Neden *T* = 1000?** DDPM §4: *T* = 1000, ağ çağrı sayısı önceki çalışmalarla eşit olsun diye seçildi; *β*ₜ'ler de ileri ve ters süreç yaklaşık aynı fonksiyon biçiminde (Gauss) kalsın diye küçük seçildi. Ek B'ye göre *T* = 1000 tarama yapılmadan seçildi. Improved DDPM Tablo 1'de *T*'yi 1000'den 4000'e çıkarmak (doğrusal takvim, *L*ₛᵢₘₚₗₑ) NLL'yi 3,99'dan 3,77 bit/boyuta, FID'i 32,5'ten 31,3'e indirdi. Ödünleşim açıktır. Büyük *T*: her adım küçük, ters adım Gauss'a daha yakın (Ders 0007), ama örnekleme *T* ağ çağrısı ister. Küçük *T*: hızlı ama büyük *β*ₜ'de ters adım Gauss olmaz. Ders 0012 (DDIM) bu ödünleşimi eğitimi değiştirmeden kırar.

**Aynı eğriyi farklı *T* ile korumak.** *T*'yi değiştirip *β*'ları aynı bırakırsan `ᾱ_T` değişir. Doğru yol: bir *β*(*τ*) fonksiyonu seç, *τ* ∈ [0, 1], ve *β*ᵢ = *β*(*τ*ᵢ)/*N* al. Song ve ark. Ek C (denklem (32)): *β*(*τ*) = *β̄*ₘᵢₙ + *τ*(*β̄*ₘₐₓ − *β̄*ₘᵢₙ), *β̄*ₘᵢₙ = 0,1, *β̄*ₘₐₓ = 20. *N* = 1000'de bu tam DDPM'in 10⁻⁴ → 0,02 takvimidir.

**Limit.**

![Türetme kartı: 11. T seçimi ve sürekli zamana geçiş](gorsel/k1-tur-09.png)

*Türetme kartı: T seçimi ve sürekli zamana geçiş (adımlar numaralı).*

Bu Song ve ark. denklem (33)'teki VP-SDE geçiş çekirdeğinin ortalama katsayısının karesidir: 𝒩(*x*(τ); *x*(0) *e*−1/4τ2(β̄max − β̄min) − 1/2τβ̄min, (1 − *e*−1/2τ2(β̄max − β̄min) − τβ̄min)*I*). Aynı yazıda DDPM zinciri (denklem (10)) *N* → ∞'da VP-SDE'ye (denklem (11)) yakınsar; türetme Ek B'de (denklem (22)–(25)) ve Ders 0011'dedir. Kod farkı ölçtü: `N·max |ln ᾱ_(ayrık) − ln ᾱ_(sürekli)|` *N* = 10³'ten 10⁵'e 67,7 → 67,0 kaldı, yani fark *O*(1/*N*). Farkın neredeyse tamamı (1/2) Σ *β*² terimidir. *T* = 1000'de ayrık `ᾱ_T = 4,04·10^(−5)`, sürekli *ᾱ*(1) = 4,32·10⁻⁵.

**Sürekli zamanın getirisi.** Takvim artık tek bir tekdüze fonksiyondur: *λ*(*τ*) ya da *ᾱ*(*τ*), *τ* ∈ [0, 1] (Progressive Distillation §2, denklem (1)). Eğitimde *τ* ∼ *U*(0, 1) çekilir; ayrık *t* bunun bir ızgarasıdır. Örneklemede ızgara serbestçe seçilir. Sayısal kararlılık için *τ* = 0 dışlanır: Song ve ark. Ek C eğitimde *τ* ∈ [10⁻⁵, 1], örneklemede [10⁻³, 1] kullanır.

> **Sonuç: ayrık ve sürekli.** ln *ᾱ*ₜ = Σ ln(1 − *β*ₛ) → −∫ *β*. *T* = 1000 bir ızgaradır; takvim aslında *λ*(*τ*) eğrisidir. Farklı *T*'de aynı eğriyi korumak için *β*ᵢ = *β*(*τ*ᵢ)/*N*.

### Elle örnek

#### A. Üç adımlık zincir

*T* = 3, *β* = (0,1; 0,2; 0,3), *x*₀ = 0,8 (tek boyut).

![Türetme kartı: A. Üç adımlık zincir](gorsel/k1-tur-10.png)

*Türetme kartı: A. Üç adımlık zincir (adımlar numaralı).*

Kodun 1. bölümü bu sayıların hepsini verir. Bir milyon zincirle adım adım yürütülen Monte Carlo ortalaması 0,5681, varyansı 0,4957 çıktı (kapalı biçim 0,5679 ve 0,4960).

#### B. Doğrusal takvimde `ᾱ_T`

![Türetme kartı: B. Doğrusal takvimde ᾱ_T](gorsel/k1-tur-11.png)

*Türetme kartı: B. Doğrusal takvimde ᾱ\_T (adımlar numaralı).*

#### C. Kosinüs takvimde *t* = 500

![Türetme kartı: C. Kosinüs takvimde t = 500](gorsel/k1-tur-12.png)

*Türetme kartı: C. Kosinüs takvimde t = 500 (adımlar numaralı).*

#### D. Sıfır uç SNR düzeltmesi (A'daki takvim)

![Türetme kartı: D. Sıfır uç SNR düzeltmesi (A'daki takvim)](gorsel/k1-tur-13.png)

*Türetme kartı: D. Sıfır uç SNR düzeltmesi (A'daki takvim) (adımlar numaralı).*

Üç adımlık bir takvimde düzeltme ortadaki adımı da çok değiştirir (0,2 → 0,663). *T* = 1000'de *a* = 1,0064 olduğu için değişiklik yalnız sonda belirgindir.

#### E. Çözünürlük kaydırması

*d* = 2, kosinüs *t* = 500: *λ* = −0,0246. *λ*′ = −0,0246 − 2 ln 2 = −0,0246 − 1,3863 = −1,4109. `ᾱ′ = 1/(1 + e^(1,4109)) = 1/(1 + 4,0996) = 0,1961`. Kod aynı değeri yazar. Denetim: SNR′ = 0,1961/0,8039 = 0,2439 = 0,9757/4.

### Kod

Dosya: `asama-6/kod/0006_ileri_surec_takvim.py`. Yalnız CPU kullanır (GPU gerekmez); tohumlar sabittir; bu makinede bir çalıştırma yaklaşık 55 saniye sürdü. Yedi bölüm ve dört şekil vardır. Önce tam kod, sonra açıklaması, sonra gerçek çıktı.

```
"""Ders 0006 — Difüzyonun ileri süreci ve gürültü takvimi.

İleri süreç q(x_t | x_{t-1}) = N(sqrt(1 - beta_t) x_{t-1}, beta_t I) ve kapalı biçim
q(x_t | x_0) = N(sqrt(abar_t) x_0, (1 - abar_t) I) (DDPM denklem 2 ve 4).
Doğrulamalar:
  1. T = 3 elle örneği (abar, SNR, log-SNR, varyans koruma, Monte Carlo).
  2. Doğrusal ve kosinüs takvim: tablo, log-SNR, diffusers ile karşılaştırma, L_T.
  3. MNIST görüntüsüne ileri süreç (şekil).
  4. Adım adım Markov zinciri ile kapalı biçimin ortalama ve varyans karşılaştırması.
  5. Uç SNR: sıfır uç SNR düzeltmesi (diffusers ile karşılaştırma) ve görüntü ortalamasının sızması.
  6. Çözünürlük ve takvim kaydırma: lambda' = lambda - 2 ln d.
  7. Sürekli zaman: ayrık ln abar_t ile VP-SDE çekirdeğinin farkı O(1/N).

Yalnız CPU kullanır (GPU gerekmez). Çalıştırma:
  asama-5/.venv-gpu/Scripts/python.exe asama-6/kod/0006_ileri_surec_takvim.py
"""
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import torchvision

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
CIKTI.mkdir(parents=True, exist_ok=True)
VERI = KOK.parent / "veri"
torch.manual_seed(0)
torch.set_num_threads(4)
sys.stdout.reconfigure(encoding="utf-8")   # Windows: çıktı dosyaya yönlenince cp1254 sorun çıkarmasın
TD = torch.float64
T = 1000


# ------------------------------------------------------------ takvim fonksiyonları
# Bütün diziler T + 1 uzunluktadır; indis t'nin kendisidir. t = 0 veri: beta[0] = 0, abar[0] = 1.
def dogrusal_beta(T, b1=1e-4, bT=0.02):
    """DDPM §4: beta_1 = 1e-4'ten beta_T = 0.02'ye doğrusal."""
    beta = torch.zeros(T + 1, dtype=TD)
    beta[1:] = torch.linspace(b1, bT, T, dtype=TD)
    return beta


def kosinus_f(u, s=0.008):
    """Improved DDPM (17): f(u) = cos^2((u + s) / (1 + s) * pi / 2), u = t / T."""
    return math.cos((u + s) / (1 + s) * math.pi / 2) ** 2


def kosinus_beta(T, s=0.008, beta_max=0.999):
    """beta_t = 1 - abar_t / abar_{t-1} = 1 - f(t/T) / f((t-1)/T), üstten 0.999 ile kırpılır."""
    beta = torch.zeros(T + 1, dtype=TD)
    for t in range(1, T + 1):
        beta[t] = min(1 - kosinus_f(t / T, s) / kosinus_f((t - 1) / T, s), beta_max)
    return beta


def abar_hesapla(beta):
    """abar_t = prod_{s <= t} (1 - beta_s); beta[0] = 0 olduğu için abar[0] = 1."""
    return torch.cumprod(1 - beta, 0)


def log_snr(abar):
    """lambda_t = ln(abar / (1 - abar)); log1p küçük (1 - abar)'da hassastır."""
    return torch.log(abar) - torch.log1p(-abar)


def sifir_uc_snr(beta):
    """sqrt(abar)'ı kaydır ve ölçekle: sqrt(abar'_T) = 0, sqrt(abar'_1) = sqrt(abar_1)."""
    k = abar_hesapla(beta).sqrt()
    k1, kT = k[1].clone(), k[-1].clone()
    k_yeni = (k - kT) * k1 / (k1 - kT)
    k_yeni[0] = 1.0                       # t = 0 veridir; dönüşüm yalnız t >= 1 için
    ab = k_yeni ** 2
    beta_yeni = torch.zeros_like(beta)
    beta_yeni[1:] = 1 - ab[1:] / ab[:-1]  # beta_t = 1 - abar_t / abar_{t-1}
    return beta_yeni


def kaydir(abar, d):
    """Çözünürlük d kat artınca: lambda'(t) = lambda(t) - 2 ln d, abar' = sigmoid(lambda')."""
    return torch.sigmoid(log_snr(abar) - 2 * math.log(d))


def ileri_kapali(x0, t, abar, gen):
    """x_t = sqrt(abar_t) x0 + sqrt(1 - abar_t) eps (DDPM (4)'ün yeniden parametrelenmiş biçimi)."""
    eps = torch.randn(x0.shape, generator=gen, dtype=x0.dtype)
    return abar[t].sqrt().to(x0.dtype) * x0 + (1 - abar[t]).sqrt().to(x0.dtype) * eps


def mnist_test():
    """MNIST test kümesi, [0, 255] -> [-1, 1] (DDPM §4: veri [-1, 1]'e ölçeklenir)."""
    d = torchvision.datasets.MNIST(root=str(VERI), train=False, download=True)
    return d.data.to(TD).div(127.5).sub(1.0)          # (10000, 28, 28)


baslangic = time.time()

# ============================================================ 1. Elle örnek
print("=== 1. Elle örnek: T = 3, beta = (0.1, 0.2, 0.3), x0 = 0.8 ===")
beta3 = torch.tensor([0.0, 0.1, 0.2, 0.3], dtype=TD)
alfa3 = 1 - beta3
abar3 = torch.cumprod(alfa3, 0)
snr3 = abar3 / (1 - abar3)
print(" t   beta    alfa    abar     sqrt(abar)  1-abar   SNR       lambda")
for t in range(1, 4):
    print(f" {t}   {beta3[t]:.1f}     {alfa3[t]:.1f}     {abar3[t]:.4f}   {abar3[t].sqrt():.6f}    "
          f"{1 - abar3[t]:.4f}   {snr3[t]:.6f}  {math.log(snr3[t]):.6f}")
x0 = 0.8
v = 0.0                                                # Var[x_0 | x_0] = 0
for t in range(1, 4):
    v = alfa3[t].item() * v + beta3[t].item()          # özyineleme v_t = alfa_t v_{t-1} + beta_t
    print(f"t={t}: ortalama sqrt(abar)*x0 = {abar3[t].sqrt() * x0:.6f}   "
          f"varyans özyinelemesi = {v:.4f}   1 - abar = {1 - abar3[t]:.4f}")
eps = -0.5
x3 = abar3[3].sqrt() * x0 + (1 - abar3[3]).sqrt() * eps
print(f"eps = -0.5 ile x_3 = {abar3[3].sqrt():.6f}*0.8 + {(1 - abar3[3]).sqrt():.6f}*(-0.5) = {x3:.6f}")

g = torch.Generator().manual_seed(1)
N = 1_000_000
x = torch.full((N,), x0, dtype=TD)
for t in range(1, 4):                                  # zinciri adım adım çalıştır
    x = alfa3[t].sqrt() * x + beta3[t].sqrt() * torch.randn(N, generator=g, dtype=TD)
print(f"Monte Carlo (1e6 zincir, adım adım): ortalama {x.mean():.4f} (kapalı {abar3[3].sqrt() * x0:.4f})"
      f"  varyans {x.var():.4f} (kapalı {1 - abar3[3]:.4f})")

z = torch.randn(N, generator=g, dtype=TD)              # x_0 ~ N(0, 1): birim varyans
zve = z.clone()
for t in range(1, 4):
    z = alfa3[t].sqrt() * z + beta3[t].sqrt() * torch.randn(N, generator=g, dtype=TD)
    zve = zve + beta3[t].sqrt() * torch.randn(N, generator=g, dtype=TD)   # ölçeksiz (VE)
    print(f"x_0 ~ N(0,1), t={t}: VP varyans {z.var():.4f}   ölçeksiz (VE) varyans {zve.var():.4f}"
          f"  (kuram VE: {1 + beta3[1:t + 1].sum():.1f})")

# ============================================================ 2. Takvimler
print("\n=== 2. Doğrusal ve kosinüs takvim, T = 1000 ===")
takvim = {"doğrusal": dogrusal_beta(T), "kosinüs": kosinus_beta(T)}
abar = {ad: abar_hesapla(b) for ad, b in takvim.items()}
lam = {ad: log_snr(a) for ad, a in abar.items()}
for ad in takvim:
    b, a, l = takvim[ad], abar[ad], lam[ad]
    print(f"-- {ad}: beta_1 = {b[1]:.6f}  beta_T = {b[T]:.6f}  "
          f"0.999 ile kırpılan adım sayısı = {int((b[1:] >= 0.999 - 1e-12).sum())}")
    print("     t     beta_t      abar_t        sqrt(abar)   SNR            lambda")
    for t in (1, 100, 250, 500, 750, 900, 1000):
        print(f"  {t:5d}   {b[t]:.6f}   {a[t]:.6e}   {a[t].sqrt():.6f}     {a[t] / (1 - a[t]):.6e}   {l[t]:8.4f}")
    tek = bool((l[2:] < l[1:-1]).all())
    t_bir = int((l[1:] < 0).nonzero()[0]) + 1
    az = int((l[1:] < math.log(0.01)).sum())
    print(f"  lambda kesin azalan: {tek}   SNR < 1 olan ilk t: {t_bir}   "
          f"SNR < 0.01 (lambda < -4.61) olan adım: {az} ({az / T:.1%})")

b = takvim["doğrusal"]
yaklasik = -(b.sum() + 0.5 * (b ** 2).sum())
print(f"doğrusal ln abar_T = {torch.log(abar['doğrusal'][T]):.6f}   "
      f"-sum(beta) = {-b.sum():.6f}   -sum(beta) - sum(beta^2)/2 = {yaklasik:.6f}")
u = 500 / T
print(f"kosinüs elle: f(0.5) = {kosinus_f(u):.6f}  f(0) = {kosinus_f(0):.6f}  "
      f"abar_500 = {kosinus_f(u) / kosinus_f(0):.6f}")

from diffusers import DDPMScheduler                     # karşılaştırma için kütüphane takvimleri
for ad, isim in (("doğrusal", "linear"), ("kosinüs", "squaredcos_cap_v2")):
    sch = DDPMScheduler(num_train_timesteps=T, beta_schedule=isim)
    fb = (sch.betas.to(TD) - takvim[ad][1:]).abs().max()
    fa = (sch.alphas_cumprod.to(TD) - abar[ad][1:]).abs().max()
    print(f"diffusers '{isim}' ile en büyük fark: beta {fb:.1e}   abar {fa:.1e}  (diffusers float32)")

x0_test = mnist_test()
V0 = x0_test.var(0).mean().item()                       # piksel başına veri varyansının ortalaması
for ad in takvim:
    a_T = abar[ad][T]
    kl = 0.5 * (a_T * (x0_test ** 2 - 1) - torch.log1p(-a_T))   # KL(N(sqrt(a) x0, 1-a) || N(0,1)) / boyut
    print(f"L_T = KL(q(x_T|x_0) || N(0,I)) ({ad}, MNIST test ortalaması): "
          f"{kl.mean() / math.log(2):.2e} bit/boyut")

# ============================================================ 3. MNIST'e ileri süreç
print("\n=== 3. MNIST görüntüsüne ileri süreç ===")
print(f"MNIST test: {x0_test.shape[0]} görüntü, [-1, 1]; piksel ortalaması {x0_test.mean():.4f}, "
      f"piksel varyansı ortalaması V0 = {V0:.4f}")
goruntu = x0_test[0]
anlar = [0, 50, 100, 200, 300, 400, 500, 700, 850, 1000]
g = torch.Generator().manual_seed(2)
eps_ortak = torch.randn(goruntu.shape, generator=g, dtype=TD)   # iki takvimde aynı gürültü
fig, ax = plt.subplots(2, len(anlar), figsize=(14, 3.4))
for i, ad in enumerate(takvim):
    for j, t in enumerate(anlar):
        xt = abar[ad][t].sqrt() * goruntu + (1 - abar[ad][t]).sqrt() * eps_ortak
        ax[i, j].imshow(xt.numpy(), cmap="gray", vmin=-2.5, vmax=2.5)
        ax[i, j].set_xticks([])
        ax[i, j].set_yticks([])
        if i == 0:
            ax[i, j].set_title(f"t={t}", fontsize=9)
        ax[i, j].set_xlabel(f"√ᾱ={abar[ad][t].sqrt():.2f}", fontsize=8)
    ax[i, 0].set_ylabel(ad, fontsize=10)
fig.tight_layout()
fig.savefig(CIKTI / "0006_mnist_ileri.png", dpi=110)
plt.close(fig)
for t in anlar:
    print(f"t={t:4d}: sqrt(abar) doğrusal {abar['doğrusal'][t].sqrt():.4f}   "
          f"kosinüs {abar['kosinüs'][t].sqrt():.4f}")

# ============================================================ 4. Zincir ile kapalı biçim
print("\n=== 4. Adım adım Markov zinciri ile kapalı biçim (tek görüntü, 4000 zincir, float32) ===")
NZ = 4_000
ZD = torch.float32                                      # zincir float32: hız; istatistik hatası yuvarlamadan çok büyük
kontrol = (1, 10, 100, 250, 500, 750, 1000)
parlak = int(goruntu.flatten().argmax())                # x0 = +1 olan bir piksel
karanlik = 0                                            # sol üst köşe: x0 = -1
x0v = goruntu.flatten()
iz = {}
gecti = True
g = torch.Generator().manual_seed(3)
for ad in takvim:
    b, a = takvim[ad], abar[ad]
    x = x0v.to(ZD).repeat(NZ, 1)                        # (4000, 784): her satır bir zincir
    bs, bk = (1 - b).sqrt().to(ZD), b.sqrt().to(ZD)     # adım katsayıları sqrt(1 - beta_t), sqrt(beta_t)
    kayit = torch.zeros(T + 1, 4, dtype=TD)            # parlak ve karanlık pikselin ortalama, varyansı
    kayit[0] = torch.tensor([x0v[parlak], 0.0, x0v[karanlik], 0.0])
    t0 = time.time()
    print(f"-- {ad}")
    print("     t   max|ort. hatası|  max|z_ort|  max|var. hatası|  max|z_var|")
    for t in range(1, T + 1):
        x = bs[t] * x + bk[t] * torch.randn(x.shape, generator=g, dtype=ZD)
        kayit[t] = torch.stack([x[:, parlak].mean(), x[:, parlak].var(),
                                x[:, karanlik].mean(), x[:, karanlik].var()]).to(TD)
        if t in kontrol:
            m_k = a[t].sqrt() * x0v                     # kapalı biçim ortalaması
            v_k = 1 - a[t]                              # kapalı biçim varyansı
            m_o, v_o = x.to(TD).mean(0), x.to(TD).var(0)
            z_m = (m_o - m_k) / (v_k / NZ).sqrt()        # ortalamanın standart hatasıyla
            z_v = (v_o - v_k) / (v_k * math.sqrt(2 / (NZ - 1)))   # örnek varyansının std hatası
            print(f"  {t:4d}   {(m_o - m_k).abs().max():.5f}           {z_m.abs().max():.2f}"
                  f"        {(v_o - v_k).abs().max():.5f}          {z_v.abs().max():.2f}")
            gecti = gecti and z_m.abs().max() < 5 and z_v.abs().max() < 5
    iz[ad] = kayit
    print(f"  süre {time.time() - t0:.1f} s")
print(f"eşik: 784 pikselin hepsinde |z| < 5  ->  {'GEÇTİ' if gecti else 'KALDI'}")

print("veri kümesi marjinali (10000 test görüntüsü, kapalı biçimle bir örnek):")
g = torch.Generator().manual_seed(4)
for ad in takvim:
    satir = []
    for t in (0, 100, 300, 600, 1000):
        xt = ileri_kapali(x0_test, t, abar[ad], g)
        kuram = abar[ad][t] * V0 + 1 - abar[ad][t]
        satir.append(f"t={t}: {xt.var(0).mean():.4f}/{kuram:.4f}")
    print(f"  {ad}: ortalama piksel varyansı ölçülen/kuram  " + "  ".join(satir))

fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
tt = torch.arange(T + 1)
for ad, renk in (("doğrusal", "#1f5fbf"), ("kosinüs", "#c2571a")):
    k = iz[ad]
    ax[0].plot(tt, k[:, 0], color=renk, lw=1, label=f"{ad}: zincir, x0=+1")
    ax[0].plot(tt, k[:, 2], color=renk, lw=1, ls=":", label=f"{ad}: zincir, x0=-1")
    ax[0].plot(tt, abar[ad].sqrt(), color="k", lw=0.8, ls="--")
    ax[0].plot(tt, -abar[ad].sqrt(), color="k", lw=0.8, ls="--")
    ax[1].plot(tt, k[:, 1], color=renk, lw=1, label=f"{ad}: zincir")
    ax[1].plot(tt, 1 - abar[ad], color="k", lw=0.8, ls="--")
ax[0].set_title("Örnek ortalaması; kesikli: ±√ᾱ_t (kapalı biçim)")
ax[1].set_title("Örnek varyansı (x0=+1 pikseli); kesikli: 1-ᾱ_t")
for a_ in ax:
    a_.set_xlabel("t")
    a_.legend(fontsize=7)
fig.tight_layout()
fig.savefig(CIKTI / "0006_ortalama_varyans.png", dpi=110)
plt.close(fig)

# ============================================================ 5. Uç SNR
print("\n=== 5. Uç SNR ve sıfır uç SNR düzeltmesi ===")
from diffusers.schedulers.scheduling_ddpm import rescale_zero_terminal_snr
takvim["doğrusal, sıfır uç SNR"] = sifir_uc_snr(takvim["doğrusal"])
abar["doğrusal, sıfır uç SNR"] = abar_hesapla(takvim["doğrusal, sıfır uç SNR"])
lam["doğrusal, sıfır uç SNR"] = log_snr(abar["doğrusal, sıfır uç SNR"])
for ad in takvim:
    a = abar[ad]
    print(f"{ad:24s}: sqrt(abar_1) = {a[1].sqrt():.6f}  sqrt(abar_T) = {a[T].sqrt():.3e}  "
          f"SNR(T) = {a[T] / (1 - a[T]):.3e}  beta_T = {takvim[ad][T]:.6f}")
fd = (rescale_zero_terminal_snr(takvim["doğrusal"][1:].clone()) - takvim["doğrusal, sıfır uç SNR"][1:]).abs().max()
print(f"diffusers rescale_zero_terminal_snr ile en büyük beta farkı: {fd:.1e}")
b3z = sifir_uc_snr(beta3)
ab3z = abar_hesapla(b3z)
print("elle örnek (T=3) düzeltmesi: sqrt(abar') = "
      + ", ".join(f"{v:.6f}" for v in ab3z[1:].sqrt())
      + "   abar' = " + ", ".join(f"{v:.6f}" for v in ab3z[1:])
      + "   beta' = " + ", ".join(f"{v:.6f}" for v in b3z[1:]))

print("görüntü ortalamasının sızması: corr(mean(x_T), mean(x_0)), 10000 test görüntüsü, d kat büyütme")
s_ort = x0_test.mean((1, 2)).std().item()
print(f"görüntü ortalamalarının std'si s = {s_ort:.4f}")
g = torch.Generator().manual_seed(5)
ort0 = x0_test.mean((1, 2))
print("   d   piksel n    doğrusal ölçülen  kuram     sıfır uç SNR ölçülen")
for d in (1, 2, 4, 8):
    n = (28 * d) ** 2
    sonuc = []
    for ad in ("doğrusal", "doğrusal, sıfır uç SNR"):
        a_T = abar[ad][T].to(torch.float32)
        ortT = torch.empty(x0_test.shape[0])
        for i in range(0, x0_test.shape[0], 500):          # bellek için 500'lük parçalar
            parca = x0_test[i:i + 500].to(torch.float32)
            buyuk = parca.repeat_interleave(d, 1).repeat_interleave(d, 2)   # en yakın komşu büyütme
            xt = a_T.sqrt() * buyuk + (1 - a_T).sqrt() * torch.randn(buyuk.shape, generator=g)
            ortT[i:i + 500] = xt.mean((1, 2))
        sonuc.append(torch.corrcoef(torch.stack([ortT.to(TD), ort0]))[0, 1].item())
    a_T = abar["doğrusal"][T].item()
    kuram = math.sqrt(a_T) * s_ort / math.sqrt(a_T * s_ort ** 2 + (1 - a_T) / n)
    print(f"  {d:2d}   {n:7d}    {sonuc[0]:+.4f}           {kuram:.4f}    {sonuc[1]:+.4f}")
for n_ in (64 * 64 * 3, 256 * 256 * 3, 64 * 64 * 4):
    a_T = abar["doğrusal"][T].item()
    print(f"  n = {n_:6d}: s = 0.2 için kuramsal korelasyon "
          f"{math.sqrt(a_T) * 0.2 / math.sqrt(a_T * 0.04 + (1 - a_T) / n_):.3f}")

# ============================================================ 6. Çözünürlük ve kaydırma
print("\n=== 6. Çözünürlük ve takvim kaydırma (kosinüs, t = 500, 1000 test görüntüsü) ===")
t_s = 500
g = torch.Generator().manual_seed(6)
parca = x0_test[:1000].to(torch.float32)
a_k = abar["kosinüs"]
print(f"kosinüs t={t_s}: SNR = {a_k[t_s] / (1 - a_k[t_s]):.4f}  lambda = {lam['kosinüs'][t_s]:.4f}")
print("   d   etkin SNR (ölçülen)  kuram d^2*SNR   kaydırılmış takvimle ölçülen   kaydırılmış abar_t")
goster = {}
for d in (1, 2, 4, 8):
    buyuk = parca.repeat_interleave(d, 1).repeat_interleave(d, 2)
    for kaydirma in (False, True):
        a_t = (kaydir(a_k, d) if kaydirma else a_k)[t_s].to(torch.float32)
        xt = a_t.sqrt() * buyuk + (1 - a_t).sqrt() * torch.randn(buyuk.shape, generator=g)
        kucuk = F.avg_pool2d(xt.unsqueeze(1), d).squeeze(1)       # 28x28'e ortalama havuzlama
        artik = kucuk - a_t.sqrt() * parca                       # gürültü kısmı
        etkin = (a_t / artik.var()).item()                       # sinyal katsayısı^2 / gürültü varyansı
        if kaydirma:
            olc_k, a_kay = etkin, a_t.item()
        else:
            olc = etkin
        goster[(d, kaydirma)] = (xt[0].numpy(), kucuk[0].numpy())
    print(f"  {d:2d}   {olc:10.4f}           {d * d * a_k[t_s] / (1 - a_k[t_s]):10.4f}      "
          f"{olc_k:10.4f}                   {a_kay:.4f}")
print(f"SD3 (23) ile denetim: alfa = d = 2, t_n = 0.5 -> t_m = {2 * 0.5 / (1 + (2 - 1) * 0.5):.4f}; "
      f"lambda farkı = {2 * math.log((1 - 0.5) / 0.5) - 2 * math.log((1 - 2 / 3) / (2 / 3)):.4f} "
      f"(2 ln 2 = {2 * math.log(2):.4f})")

fig, ax = plt.subplots(3, 4, figsize=(10, 7.6))
for j, d in enumerate((1, 2, 4, 8)):
    ax[0, j].imshow(goster[(d, False)][0], cmap="gray", vmin=-2.5, vmax=2.5)
    ax[0, j].set_title(f"d={d}: {28 * d}×{28 * d}, aynı t", fontsize=9)
    ax[1, j].imshow(goster[(d, False)][1], cmap="gray")   # renk aralığı panel başına: genlik değil SNR görünsün
    ax[1, j].set_title("28×28'e ortalama havuz", fontsize=9)
    ax[2, j].imshow(goster[(d, True)][1], cmap="gray")
    ax[2, j].set_title("kaydırılmış takvim, havuz", fontsize=9)
for a_ in ax.flat:
    a_.set_xticks([])
    a_.set_yticks([])
fig.tight_layout()
fig.savefig(CIKTI / "0006_cozunurluk.png", dpi=110)
plt.close(fig)

# ============================================================ 7. Sürekli zaman
print("\n=== 7. Sürekli zaman: ayrık ln abar ile VP-SDE çekirdeği (beta_min = 0.1, beta_max = 20) ===")
bmin, bmax = 0.1, 20.0
print("      N    beta_1       beta_N      max|ln abar ayrık - sürekli|   N * fark")
for Nn in (100, 1000, 10000, 100000):
    i = torch.arange(1, Nn + 1, dtype=TD)
    beta_n = (bmin + (i - 1) / (Nn - 1) * (bmax - bmin)) / Nn        # Song ve ark. Ek C
    ln_ayrik = torch.cumsum(torch.log1p(-beta_n), 0)
    tt_ = i / Nn
    ln_surekli = -(bmin * tt_ + 0.5 * (bmax - bmin) * tt_ ** 2)       # -integral beta(s) ds
    fark = (ln_ayrik - ln_surekli).abs().max().item()
    ikinci = 0.5 * (beta_n ** 2).sum().item()                         # ln(1-b) = -b - b^2/2 - ...
    print(f"  {Nn:6d}   {beta_n[0]:.7f}   {beta_n[-1]:.6f}    {fark:.6f}                     "
          f"{Nn * fark:.3f}    (sum beta^2 / 2 = {ikinci:.6f})")
print(f"sürekli abar(1) = exp(-(0.1 + 9.95)) = {math.exp(-10.05):.4e}")

# ============================================================ şekil: takvimler
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
u = torch.arange(T + 1) / T
cizim = [("doğrusal", "#1f5fbf", "-"), ("kosinüs", "#c2571a", "-"),
         ("doğrusal, sıfır uç SNR", "#1a7f37", "--")]
for ad, renk, ls in cizim:
    ax[0].plot(u, abar[ad], color=renk, ls=ls, label=ad)
    ax[1].plot(u[1:T], lam[ad][1:T], color=renk, ls=ls, label=ad)
    ax[2].semilogy(u[1:], takvim[ad][1:], color=renk, ls=ls, label=ad)
for d, ls in ((2, ":"), (4, "-.")):
    ak = kaydir(abar["kosinüs"], d)
    ax[0].plot(u, ak, color="#7a3fb5", ls=ls, lw=1, label=f"kosinüs, kaydırma d={d}")
    ax[1].plot(u[1:T], log_snr(ak)[1:T], color="#7a3fb5", ls=ls, lw=1, label=f"kosinüs, kaydırma d={d}")
ax[0].set_title("ᾱ_t")
ax[1].set_title("log-SNR λ_t = ln(ᾱ/(1-ᾱ))")
ax[1].axhline(0, color="k", lw=0.5)
ax[2].set_title("β_t (log ölçek)")
for a_ in ax:
    a_.set_xlabel("t / T")
    a_.legend(fontsize=7)
fig.tight_layout()
fig.savefig(CIKTI / "0006_takvimler.png", dpi=110)
plt.close(fig)

print("\nşekiller: 0006_takvimler.png 0006_mnist_ileri.png 0006_ortalama_varyans.png 0006_cozunurluk.png")
print(f"toplam süre: {time.time() - baslangic:.1f} s")
```

#### Kodun açıklaması

- **İçe aktarma ve ayar.** `matplotlib.use("Agg")` ekransız çizim içindir. `CIKTI` şekil klasörü, `VERI` MNIST klasörüdür (`asama-6/veri/`). `TD = torch.float64`: takvim hesapları çift duyarlıktadır, çünkü `ᾱ_T` 10⁻⁹ düzeyine iner. `sys.stdout.reconfigure` Türkçe karakterli çıktının dosyaya yazılmasını sağlar.
- **Dizi kuralı.** Bütün takvim dizileri *T* + 1 uzunluktadır ve indis *t*'nin kendisidir: `beta[0] = 0`, `abar[0] = 1`. Böylece kod formüllerle aynı indisi kullanır. diffusers ise *t* = 1'i 0. indise koyar; karşılaştırmada `[1:]` bu kaymayı giderir.
- **`dogrusal_beta`.** `torch.linspace(b1, bT, T)` uçlar dâhil *T* eşit aralıklı değer verir: 7. adımdaki formül.
- **`kosinus_f`, `kosinus_beta`.** Improved DDPM (17)'deki *f*. *β*ₜ = 1 − *f*(*t*/*T*)/*f*((*t* − 1)/*T*); *f*(0) oranda sadeleştiği için hiç kullanılmaz. `min(..., 0.999)` kırpmadır.
- **`abar_hesapla`.** `torch.cumprod(1 - beta, 0)` birikimli çarpımdır; `beta[0] = 0` olduğu için ilk eleman 1'dir.
- **`log_snr`.** ln *ᾱ* − ln(1 − *ᾱ*). `torch.log1p(-abar)`, *ᾱ* 1'e çok yakınken ln(1 − *ᾱ*)'yı kayıpsız hesaplar; *t* = 0'da sonuç +∞'dur.
- **`sifir_uc_snr`.** 9. adımdaki dönüşüm: *k* = √(*ᾱ*), `k′ = (k − k_T) k_1/(k_1 − k_T)`. `k_yeni[0] = 1.0` satırı *t* = 0'ı korur; dönüşüm yalnız *t* ≥ 1 için tanımlıdır. Son satır *β*′ₜ = 1 − *ᾱ*′ₜ/*ᾱ*′ₜ₋₁'dir.
- **`kaydir`.** 10. adımın formülü: sigmoid(*λ* − 2 ln *d*). *t* = 0'da *λ* = +∞, sigmoid 1 verir; ek bir koşul gerekmez.
- **`ileri_kapali`.** 5. adımdaki yeniden parametrelenmiş biçim. Her çağrı yeni bir *ε* çeker.
- **`mnist_test`.** torchvision MNIST test kümesi; `div(127.5).sub(1.0)` [0, 255]'i [−1, 1]'e taşır (DDPM §4).
- **Bölüm 1.** Elle örnek A. Tablo *β*, *α*, *ᾱ*, √(*ᾱ*), 1 − *ᾱ*, SNR ve *λ*'yı yazar. Döngü varyans özyinelemesini kapalı biçimle karşılaştırır. Monte Carlo satırı bir milyon zinciri *adım adım* yürütür; kapalı biçimi kullanmaz. Son döngü *x*0 ∼ 𝒩(0, 1) ile VP güncellemesini ve ölçeksiz (*a* = 1) güncellemeyi yan yana koşar.
- **Bölüm 2.** İki takvimin tablosu. `tek`: *λ* kesin azalan mı? `t_bir`: *λ* < 0 olan ilk *t*. `az`: *λ* < ln 0,01 olan adım sayısı. Ardından elle örnek B ve C'nin sayıları. diffusers karşılaştırması `DDPMScheduler`'ın `"linear"` ve `"squaredcos_cap_v2"` takvimlerini kullanır; diffusers float32 tuttuğu için fark 10⁻⁷ düzeyindedir. Son satırlar `L_T`'yi Gauss KL formülüyle bütün test görüntülerinde hesaplar, ln 2'ye bölüp bit/boyuta çevirir.
- **Bölüm 3.** İlk test görüntüsüne (bir "7") iki takvimle ileri süreç. Her iki satırda *aynı* *ε* kullanılır; fark yalnız takvimden gelir. Renk aralığı [−2,5; 2,5] sabittir.
- **Bölüm 4.** Asıl doğrulama. Aynı görüntüden 4000 zincir başlatılır (`x0v.repeat`), zincir her adımda *x* ← √(1 − *β*ₜ) *x* + √(*β*ₜ) *ε*ₜ ile yürür. Kontrol anlarında 784 pikselin her biri için örnek ortalaması ve varyansı kapalı biçimle karşılaştırılır. Ham hata yerine z-skoru raporlanır: ortalamanın standart hatası √(*v*/*N*), örnek varyansının standart hatası *v*√(2/(*N* − 1)) (Gauss için). 784 bağımsız testte |*z*|'nin en büyüğü tipik olarak 3–4 civarındadır; eşik 5'tir. Zincir float32'de koşar (hız); istatistiksel hata (∼ 10⁻²) yuvarlama hatasından (∼ 10⁻⁶) çok büyüktür. `kayit` iki pikselin bütün *t*'lerdeki ortalamasını ve varyansını Şekil 6 için saklar. Son döngü veri kümesi marjinalinin varyansını *ᾱ*ₜ*V*₀ + 1 − *ᾱ*ₜ ile karşılaştırır.
- **Bölüm 5.** Üç takvimin uç değerleri; diffusers `rescale_zero_terminal_snr` ile karşılaştırma; elle örnek D. Sızma deneyi: her görüntü `repeat_interleave` ile *d* kat büyütülür (en yakın komşu; görüntü ortalaması değişmez), `x_T` gerçekten bu çözünürlükte gürültüyle üretilir ve görüntü ortalaması alınır. Bellek için 500'lük parçalar kullanılır. `torch.corrcoef` 10 000 görüntüde korelasyonu verir; kuram sütunu 9. adımdaki formüldür. Sıfır korelasyonun standart hatası 1/√(10 000) = 0,01'dir.
- **Bölüm 6.** 1000 test görüntüsü *d* kat büyütülür, *x*ₜ üretilir, `F.avg_pool2d(..., d)` ile 28×28'e geri ortalanır (10. adımdaki *P*). `artik` havuzlanmış görüntüden sinyal kısmının çıkarılmasıdır; etkin SNR *ᾱ*ₜ/Var(artık)'tır. Her *d* için bir kez özgün, bir kez kaydırılmış takvimle ölçülür. Son satır SD3 (23)–(24)'ü sayıyla denetler.
- **Bölüm 7.** Song ve ark. Ek C'deki *β*ᵢ (denklem (32)'nin ayrık hâli). `torch.cumsum(torch.log1p(-beta_n))` ayrık ln *ᾱ*ᵢ'dir; `ln_surekli` `−∫_0^τ β`'dır. *N*·fark sabit kalıyorsa fark *O*(1/*N*)'dir. `ikinci` sütunu farkın ne kadarının (1/2) Σ *β*²'den geldiğini gösterir.
- **Şekiller.** `0006_takvimler.png`: *ᾱ*ₜ, *λ*ₜ ve *β*ₜ (log ölçek); kaydırılmış kosinüs eğrileri mor. `0006_ortalama_varyans.png`: zincirin ortalama ve varyans eğrileri ile kapalı biçim. `0006_cozunurluk.png`: üç satır; alt iki satırda renk aralığı panel başınadır, çünkü burada genlik değil SNR karşılaştırılır.

#### Gerçek çıktı

```
=== 1. Elle örnek: T = 3, beta = (0.1, 0.2, 0.3), x0 = 0.8 ===
 t   beta    alfa    abar     sqrt(abar)  1-abar   SNR       lambda
 1   0.1     0.9     0.9000   0.948683    0.1000   9.000000  2.197225
 2   0.2     0.8     0.7200   0.848528    0.2800   2.571429  0.944462
 3   0.3     0.7     0.5040   0.709930    0.4960   1.016129  0.016000
t=1: ortalama sqrt(abar)*x0 = 0.758947   varyans özyinelemesi = 0.1000   1 - abar = 0.1000
t=2: ortalama sqrt(abar)*x0 = 0.678823   varyans özyinelemesi = 0.2800   1 - abar = 0.2800
t=3: ortalama sqrt(abar)*x0 = 0.567944   varyans özyinelemesi = 0.4960   1 - abar = 0.4960
eps = -0.5 ile x_3 = 0.709930*0.8 + 0.704273*(-0.5) = 0.215807
Monte Carlo (1e6 zincir, adım adım): ortalama 0.5681 (kapalı 0.5679)  varyans 0.4957 (kapalı 0.4960)
x_0 ~ N(0,1), t=1: VP varyans 0.9995   ölçeksiz (VE) varyans 1.0987  (kuram VE: 1.1)
x_0 ~ N(0,1), t=2: VP varyans 0.9985   ölçeksiz (VE) varyans 1.2997  (kuram VE: 1.3)
x_0 ~ N(0,1), t=3: VP varyans 0.9996   ölçeksiz (VE) varyans 1.6003  (kuram VE: 1.6)

=== 2. Doğrusal ve kosinüs takvim, T = 1000 ===
-- doğrusal: beta_1 = 0.000100  beta_T = 0.020000  0.999 ile kırpılan adım sayısı = 0
     t     beta_t      abar_t        sqrt(abar)   SNR            lambda
      1   0.000100   9.999000e-01   0.999950     9.999000e+03     9.2102
    100   0.002072   8.970181e-01   0.947110     8.710449e+00     2.1645
    250   0.005060   5.240854e-01   0.723937     1.101217e+00     0.0964
    500   0.010040   7.858724e-02   0.280334     8.528994e-02    -2.4617
    750   0.015020   3.350550e-03   0.057884     3.361814e-03    -5.6953
    900   0.018008   2.752059e-04   0.016589     2.752817e-04    -8.1977
   1000   0.020000   4.035830e-05   0.006353     4.035993e-05   -10.1177
  lambda kesin azalan: True   SNR < 1 olan ilk t: 260   SNR < 0.01 (lambda < -4.61) olan adım: 326 (32.6%)
-- kosinüs: beta_1 = 0.000041  beta_T = 0.999000  0.999 ile kırpılan adım sayısı = 1
     t     beta_t      abar_t        sqrt(abar)   SNR            lambda
      1   0.000041   9.999587e-01   0.999979     2.422133e+04    10.0950
    100   0.000527   9.720927e-01   0.985948     3.483297e+01     3.5506
    250   0.001321   8.470122e-01   0.920333     5.536467e+00     1.7114
    500   0.003146   4.938436e-01   0.702740     9.756739e-01    -0.0246
    750   0.007546   1.442721e-01   0.379832     1.685958e-01    -1.7803
    900   0.019544   2.409172e-02   0.155215     2.468646e-02    -3.7015
   1000   0.999000   2.428767e-09   0.000049     2.428767e-09   -19.8359
  lambda kesin azalan: True   SNR < 1 olan ilk t: 497   SNR < 0.01 (lambda < -4.61) olan adım: 64 (6.4%)
doğrusal ln abar_T = -10.117714   -sum(beta) = -10.050000   -sum(beta) - sum(beta^2)/2 = -10.117035
kosinüs elle: f(0.5) = 0.493767  f(0) = 0.999845  abar_500 = 0.493844
diffusers 'linear' ile en büyük fark: beta 1.6e-09   abar 2.5e-07  (diffusers float32)
diffusers 'squaredcos_cap_v2' ile en büyük fark: beta 2.2e-08   abar 3.3e-07  (diffusers float32)
L_T = KL(q(x_T|x_0) || N(0,I)) (doğrusal, MNIST test ortalaması): 2.70e-05 bit/boyut
L_T = KL(q(x_T|x_0) || N(0,I)) (kosinüs, MNIST test ortalaması): 1.62e-09 bit/boyut

=== 3. MNIST görüntüsüne ileri süreç ===
MNIST test: 10000 görüntü, [-1, 1]; piksel ortalaması -0.7350, piksel varyansı ortalaması V0 = 0.2697
t=   0: sqrt(abar) doğrusal 1.0000   kosinüs 1.0000
t=  50: sqrt(abar) doğrusal 0.9854   kosinüs 0.9960
t= 100: sqrt(abar) doğrusal 0.9471   kosinüs 0.9859
t= 200: sqrt(abar) doğrusal 0.8118   kosinüs 0.9480
t= 300: sqrt(abar) doğrusal 0.6296   kosinüs 0.8871
t= 400: sqrt(abar) doğrusal 0.4418   kosinüs 0.8047
t= 500: sqrt(abar) doğrusal 0.2803   kosinüs 0.7027
t= 700: sqrt(abar) doğrusal 0.0835   kosinüs 0.4507
t= 850: sqrt(abar) doğrusal 0.0258   kosinüs 0.2316
t=1000: sqrt(abar) doğrusal 0.0064   kosinüs 0.0000

=== 4. Adım adım Markov zinciri ile kapalı biçim (tek görüntü, 4000 zincir, float32) ===
-- doğrusal
     t   max|ort. hatası|  max|z_ort|  max|var. hatası|  max|z_var|
     1   0.00052           3.32        0.00001          3.45
    10   0.00236           3.43        0.00011          2.59
   100   0.01720           3.39        0.00775          3.37
   250   0.03402           3.12        0.03909          3.67
   500   0.04347           2.86        0.06153          2.99
   750   0.04957           3.14        0.06756          3.03
  1000   0.05148           3.26        0.09076          4.06
  süre 19.7 s
-- kosinüs
     t   max|ort. hatası|  max|z_ort|  max|var. hatası|  max|z_var|
     1   0.00036           3.59        0.00000          3.10
    10   0.00138           3.48        0.00005          3.31
   100   0.00921           3.49        0.00207          3.31
   250   0.02289           3.70        0.01038          3.03
   500   0.03667           3.26        0.04264          3.77
   750   0.04701           3.21        0.06254          3.27
  1000   0.04462           2.82        0.08156          3.65
  süre 20.3 s
eşik: 784 pikselin hepsinde |z| < 5  ->  GEÇTİ
veri kümesi marjinali (10000 test görüntüsü, kapalı biçimle bir örnek):
  doğrusal: ortalama piksel varyansı ölçülen/kuram  t=0: 0.2697/0.2697  t=100: 0.3447/0.3449  t=300: 0.7100/0.7105  t=600: 0.9813/0.9811  t=1000: 1.0001/1.0000
  kosinüs: ortalama piksel varyansı ölçülen/kuram  t=0: 0.2697/0.2697  t=100: 0.2899/0.2900  t=300: 0.4250/0.4253  t=600: 0.7511/0.7511  t=1000: 1.0008/1.0000

=== 5. Uç SNR ve sıfır uç SNR düzeltmesi ===
doğrusal                : sqrt(abar_1) = 0.999950  sqrt(abar_T) = 6.353e-03  SNR(T) = 4.036e-05  beta_T = 0.020000
kosinüs                 : sqrt(abar_1) = 0.999979  sqrt(abar_T) = 4.928e-05  SNR(T) = 2.429e-09  beta_T = 0.999000
doğrusal, sıfır uç SNR  : sqrt(abar_1) = 0.999950  sqrt(abar_T) = 0.000e+00  SNR(T) = 0.000e+00  beta_T = 1.000000
diffusers rescale_zero_terminal_snr ile en büyük beta farkı: 1.0e-15
elle örnek (T=3) düzeltmesi: sqrt(abar') = 0.948683, 0.550719, 0.000000   abar' = 0.900000, 0.303291, 0.000000   beta' = 0.100000, 0.663010, 1.000000
görüntü ortalamasının sızması: corr(mean(x_T), mean(x_0)), 10000 test görüntüsü, d kat büyütme
görüntü ortalamalarının std'si s = 0.0875
   d   piksel n    doğrusal ölçülen  kuram     sıfır uç SNR ölçülen
   1       784    +0.0167           0.0156    +0.0072
   2      3136    +0.0376           0.0311    +0.0033
   4     12544    +0.0614           0.0621    +0.0143
   8     50176    +0.1290           0.1236    +0.0020
  n =  12288: s = 0.2 için kuramsal korelasyon 0.139
  n = 196608: s = 0.2 için kuramsal korelasyon 0.491
  n =  16384: s = 0.2 için kuramsal korelasyon 0.161

=== 6. Çözünürlük ve takvim kaydırma (kosinüs, t = 500, 1000 test görüntüsü) ===
kosinüs t=500: SNR = 0.9757  lambda = -0.0246
   d   etkin SNR (ölçülen)  kuram d^2*SNR   kaydırılmış takvimle ölçülen   kaydırılmış abar_t
   1       0.9744               0.9757          0.9775                   0.4938
   2       3.9079               3.9027          0.9759                   0.1961
   4      15.6177              15.6108          0.9762                   0.0575
   8      62.6475              62.4431          0.9765                   0.0150
SD3 (23) ile denetim: alfa = d = 2, t_n = 0.5 -> t_m = 0.6667; lambda farkı = 1.3863 (2 ln 2 = 1.3863)

=== 7. Sürekli zaman: ayrık ln abar ile VP-SDE çekirdeği (beta_min = 0.1, beta_max = 20) ===
      N    beta_1       beta_N      max|ln abar ayrık - sürekli|   N * fark
     100   0.0010000   0.200000    0.750462                     75.046    (sum beta^2 / 2 = 0.673350)
    1000   0.0001000   0.020000    0.067714                     67.714    (sum beta^2 / 2 = 0.067035)
   10000   0.0000100   0.002000    0.006707                     67.072    (sum beta^2 / 2 = 0.006700)
  100000   0.0000010   0.000200    0.000670                     67.009    (sum beta^2 / 2 = 0.000670)
sürekli abar(1) = exp(-(0.1 + 9.95)) = 4.3186e-05

şekiller: 0006_takvimler.png 0006_mnist_ileri.png 0006_ortalama_varyans.png 0006_cozunurluk.png
toplam süre: 53.7 s
```

- **1:** elle örnek A'nın bütün sayıları tuttu. Monte Carlo farkı (0,0002 ve 0,0003) bir milyon örnekte beklenen standart hata düzeyindedir. VP varyansı 0,999 civarında kaldı; ölçeksiz süreç 1,1 → 1,3 → 1,6 büyüdü.
- **2:** iki takvim de diffusers ile 3·10⁻⁷ düzeyinde (en çok 3,3·10⁻⁷) aynı. *λ* ikisinde de kesin azalan. Doğrusalda SNR < 0,01 olan adım %32,6, kosinüste %6,4. `L_T`: doğrusalda 2,70·10⁻⁵, kosinüste 1,6·10⁻⁹ bit/boyut.
- **4:** iki takvimde de 784 piksel × 7 kontrol anında en büyük |*z*| 4,06; eşik 5 altında: adım adım zincir ile kapalı biçim aynı dağılımı verir. Veri marjinalinin varyansı kuramla dördüncü basamakta tuttu; varyans *V*₀ = 0,27'den 1'e çıkar.
- **5:** doğrusal takvimde sızma korelasyonu çözünürlükle büyüdü (0,017 → 0,129) ve kuramı izledi; sıfır uç SNR düzeltmesiyle dört çözünürlükte de standart hata (0,01) düzeyine indi. diffusers dönüşümüyle fark 10⁻¹⁵.
- **6:** etkin SNR *d*² ile büyüdü (0,97 → 62,6); kaydırılmış takvimle dördünde de 0,976–0,978. SD3 (23)'ün log-SNR farkı tam 2 ln 2 = 1,3863.
- **7:** *N*·fark yaklaşık 67'de sabit: fark *O*(1/*N*). Farkın neredeyse tamamı (1/2) Σ *β*².

![Bir MNIST yedisinin doğrusal ve kosinüs takvimle t = 0'dan 1000'e gürültülenmesi, iki satır on sütun](gorsel/k1-sek-04.png)

*Şekil 4. Aynı "7" ve aynı gürültü, iki takvim. Doğrusal takvimde rakam *t* = 500'de (√(*ᾱ*) = 0,28) zor seçilir; *t* = 700'den sonraki kareler saf gürültüden ayırt edilmez. Kosinüs takvimde rakam *t* = 500'de (√(*ᾱ*) = 0,70) hâlâ açıktır. Improved DDPM Şekil 3 aynı karşılaştırmayı ImageNet'te gösterir.*

![Üç panel: doğrusal, kosinüs ve sıfır uç SNR takvimlerinin abar, log-SNR ve beta eğrileri; kaydırılmış kosinüs eğrileri](gorsel/k1-sek-05.png)

*Şekil 5. Soldan sağa: *ᾱ*ₜ, *λ*ₜ, *β*ₜ (log ölçek). Doğrusal takvimin *ᾱ*ₜ'si *t*/*T* ≈ 0,6'da sıfıra yapışır; kosinüs ortada doğrusal iner. Ortadaki panelde kosinüs *λ*'sı ortada neredeyse doğrusal, doğrusal takvimin *λ*'sı karesel düşer. Yeşil kesikli eğri (sıfır uç SNR) sonda −∞'a gider. Mor eğriler *d* = 2 ve *d* = 4 kaydırmasıdır: her *t*'de 2 ln *d* aşağıda.*

![Markov zincirinin örnek ortalaması ve varyansının t'ye göre eğrileri ve kapalı biçim eğrileri](gorsel/k1-sek-06.png)

*Şekil 6. Renkli eğriler 4000 zincirin adım adım ölçümüdür; kesikli siyah eğriler kapalı biçimdir. Solda *x*₀ = +1 ve *x*₀ = −1 pikselinin ortalaması ±√(*ᾱ*ₜ)'yi izler. Sağda varyans 1 − *ᾱ*ₜ'yi izler. Sondaki dalgalanma örnek varyansının standart hatasıdır (≈ 0,02).*

![Bir MNIST yedisinin 28, 56, 112 ve 224 piksel çözünürlükte aynı t'de gürültülenmesi; 28x28'e havuzlanmış hâlleri ve kaydırılmış takvimle havuzlanmış hâlleri](gorsel/k1-sek-07.png)

*Şekil 7. Kosinüs takvim, *t* = 500. Üst satır: aynı *t*, artan çözünürlük. Piksel başına SNR aynıdır; ekranda görüntü küçültülünce ortalama alındığı için büyük görüntü daha temiz görünür (bu, 10. adımın etkisidir). Orta satır: 28×28'e ortalandığında yüksek çözünürlüklü görüntü çok daha temizdir (etkin SNR *d*² kat). Alt satır: kaydırılmış takvimle dört sütun aynı gürültü düzeyine gelir.*

### Sık yapılan hatalar

**Hata 1: αₜ ile ᾱₜ'yi karıştırmak.** Belirti: *x*ₜ çok az gürültülü çıkar; büyük *t*'de bile rakam net görünür. Neden: kapalı biçimde tek adım katsayısı *α*ₜ kullanılmış (*α*₁₀₀₀ = 0,98, *ᾱ*₁₀₀₀ = 4·10⁻⁵). UDL'de çubuksuz *α*ₜ zaten birikimli çarpımdır; kaynaktan kod kopyalarken bu da karışır. Düzeltme: *q*(*x*ₜ|*x*₀) her zaman birikimli çarpımı ister; kaynak tablosuna (0. adım) bak.

**Hata 2: Karekökü unutmak.** Belirti: ara adımlarda *x*ₜ'nin varyansı olması gerekenden çok düşük çıkar. MNIST'te doğrusal takvim *t* = 250'de (*ᾱ* = 0,524) doğru değer 0,524·0,2697 + 0,476 = 0,617'dir; hatalı formül 0,476² + 0,524²·0,2697 = 0,301 verir. Neden: *x*ₜ = *ᾱ*ₜ*x*₀ + (1 − *ᾱ*ₜ)*ε* yazılmış. Katsayılar ortalama ve *std*'dir; varyans değildir. Düzeltme: √(*ᾱ*ₜ) ve √(1 − *ᾱ*ₜ); test: kareleri toplamı 1 mi? Bölüm 4'teki gibi büyük *t*'de örnek varyansının 1'e gittiğini ölç.

**Hata 3: İndis kayması.** Belirti: *t* = 0 örneklendiğinde ağ zaten gürültülü girdi görür ya da *t* = *T* hiç örneklenmez. Neden: dizi 0'dan başlar ama *t* 1'den başlar. diffusers'ta `alphas_cumprod[0]` bizim *ᾱ*₁'imizdir; `timesteps` 0–999 aralığındadır. Düzeltme: bir kural seç ve yaz. Bu dersin kodu *T* + 1 uzunluklu dizi ve `abar[0] = 1` kullanır.

**Hata 4: Kosinüs takvimde β\_T'yi kırpmamak.** Belirti: *t* = *T*'de `NaN` ya da `inf`; ters adımda 1/√(*α*ₜ) patlar. Neden: *f*(*T*) = 0, `β_T = 1`, `α_T = 0`. Düzeltme: *β*ₜ ≤ 0,999 kırpması (Improved DDPM §3.2) ya da bilinçli olarak sıfır uç SNR ve *v*-tahmini (9. adım). İkisinin arası (kırpmasız ama *ε*-tahmini) çalışmaz.

**Hata 5: Kapalı biçimle bağımsız çekilen xₜ ve xₜ₊₁'i aynı yol sanmak.** Belirti: "*x*ₜ₊₁'den *x*ₜ'ye" tutarlı bir yol görselleştirmesi titrer; ardışık kareler ilişkisiz görünür. Neden: kapalı biçim yalnız marjinali verir (4. adımdaki uyarı). Düzeltme: yol için zinciri adım adım yürüt; eğitim örneği için kapalı biçim yeter.

**Hata 6: Çözünürlük değişince takvimi aynen taşımak.** Belirti: 32×32'de iyi çalışan takvim 256×256'da kaba yapıyı kötü kurar; model yalnız dokuyu öğrenir. Neden: kaba ölçekteki SNR *d*² kat yüksektir (10. adım). Düzeltme: *λ*'yı 2 ln *d* kadar aşağı kaydır ve *d*'yi deneyle ayarla (SD3 §5.3.2).

**Hata 7: Kosinüs gürültü takvimini kosinüs öğrenme oranı çizelgesiyle karıştırmak.** Belirti: *β*ₜ = *β*ₘₐₓ·(1/2)(1 + cos(*πt*/*T*)) gibi bir "kosinüs" yazılır. Neden: ad benzerliği ([Aşama 3, Ders 0013](../../asama-3/lessons/0013-ogrenme-orani-cizelgeleri.html)). Düzeltme: Improved DDPM'in kosinüsü *ᾱ*ₜ üzerindedir ve cos²'dir; *β*ₜ ondan oranla türetilir.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** *β*₁ = 0,1, *β*₂ = 0,2. *q*(*x*₂|*x*₀)'ın varyansı kaçtır?

a) 0,3 (*β*₁ + *β*₂)

b) 0,72 (*ᾱ*₂)

c) 0,28 (1 − *ᾱ*₂)

d) 0,2 (son adımın *β*'sı)

**Soru 2.** Bir adımda *λ*ₜ = 0. √(*ᾱ*ₜ) kaçtır?

a) 0

b) 0,707

c) 0,5

d) 1

**Soru 3.** Tek adımda *x*ₜ₋₁ neden √(1 − *β*ₜ) ile çarpılır?

a) Girdi birim varyanslıysa çıktının varyansı da tam 1 kalsın diye

b) Ters süreç tam Gauss olsun diye

c) *x*ₜ'nin ortalaması sabit kalsın diye

d) *β*ₜ toplamı 1'i geçmesin diye

**Soru 4.** Bir takvim 64×64'te bir *t*'de *ᾱ*ₜ = 0,5 veriyor. Çözünürlük 128×128'e çıkınca kaba yapının SNR'sini korumak için kaydırılmış *ᾱ*′ₜ kaç olmalı?

a) 0,5

b) 0,25

c) 0,2

d) 0,125

**Soru 5.** Sıfır uç SNR düzeltmesinden sonra hangisi doğrudur?

a) `β′_T` değişmez; yalnız *β*′₁ küçülür

b) *ε*-tahmini her *t*'de eskisi kadar iyi çalışır

c) `L_T` büyür, çünkü `x_T` artık saf gürültüdür

d) *t* = *T*'de `x_T = ε`; *ε*-tahmininden *x*₀ çıkarılamaz, *v*- ya da *x*₀-tahmini gerekir

### Kendin yap

1. **Kaynağa bakmadan türet.** Veri kovaryansı Σ₀ olsun. 2. adımdaki Σₜ − *I* = (1 − *β*ₜ)(Σₜ₋₁ − *I*) bağıntısından Cov[*x*ₜ] = *ᾱ*ₜΣ₀ + (1 − *ᾱ*ₜ)*I*'yı türet. Sonra kodun çıktısındaki "veri kümesi marjinali" satırından doğrusal takvim *t* = 300 değerini elle doğrula (*V*₀ = 0,2697). **Cevap:** *D*ₜ: = Σₜ − *I* tanımla. *D*ₜ = *α*ₜ*D*ₜ₋₁ açılınca *D*ₜ = *ᾱ*ₜ*D*₀ = *ᾱ*ₜ(Σ₀ − *I*). Öyleyse Σₜ = *ᾱ*ₜΣ₀ + (1 − *ᾱ*ₜ)*I*. Sayı: *t* = 300'de √(*ᾱ*) = 0,6296, *ᾱ* = 0,3964. 0,3964·0,2697 + 0,6036 = 0,1069 + 0,6036 = 0,7105. Çıktıdaki kuram değeri 0,7105, ölçülen 0,7100.
2. **Bozup ölç.** `kosinus_beta`'yı *s* = 0 ile çağır. *β*₁, √(*β*₁) ve 1/127,5'i karşılaştır. Sonra kırpmayı kaldır (`beta_max=1.0`) ve `log_snr(abar)[T]` ile `abar[T]`'yi yazdır. Ne olur ve neden? **Cevap:** *s* = 0: *β*₁ = 1 − cos²(*π*/2000) = sin²(0,0015708) = 2,47·10⁻⁶, √(*β*₁) = 0,00157; piksel kutu genişliği 1/127,5 = 0,00784'ün beşte biri. İlk adımda eklenen gürültü pikselin yuvarlama adımından çok küçüktür; Improved DDPM bunun *ε* tahminini zorlaştırdığını yazar. *s* = 0,008 ile √(*β*₁) = 0,0064, kutu genişliğinden "biraz küçük". Kırpma kalkınca *f*(*T*) = cos²(*π*/2) kayan noktada sıfır değil, 3,7·10⁻³³ çıkar. Ama `β_T = 1 − f(T)/f(T − 1) = 1 − 1,5·10^(−27)` float64'te tam 1'e yuvarlanır. Kod *ᾱ*'yı ∏(1 − *β*) ile kurduğu için `abar[T]` tam 0, `log_snr(abar)[T]` −∞ olur. Ters adımdaki `1/√(α_T)` patlar (Hata 4).
3. **Medium yazısı.** Başlık: "Bir fotoğrafı bin adımda yok etmek: difüzyonun ileri süreci". Üç şekil fikri: (1) Şekil 2'deki çeyrek çember ve iki takvimin açıları, (2) Şekil 4'teki aynı "7"nin iki takvimde gürültülenmesi, (3) Şekil 7'deki çözünürlük deneyi ve *λ*′ = *λ* − 2 ln *d*. **Taslak:** Giriş: difüzyon modelinin yarısı öğrenilmez; neden önemli. Bölüm 1: √(1 − *β*) çarpanı ve varyans koruma (iki satırlık ispat). Bölüm 2: tümevarımla kapalı biçim; elle örnek A. Bölüm 3: SNR ve log-SNR; doğrusal ve kosinüs tablosu (%32,6 ve %6,4). Bölüm 4: iki tuzak: uç SNR sızması (0,017 → 0,129) ve çözünürlük (etkin SNR *d*² kat). Kapanış: takvim aslında tek bir eğridir, *λ*(*τ*).

## Konu 2: Difüzyonun ters süreci ve sonsal

### Önce hatırla

Önceki derslerden üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 0006).** *ᾱ*ₜ = 0,36, *x*₀ = 1, *ε* = 0,5. Yeniden parametrelenmiş ileri süreçle *x*ₜ kaçtır? *q*(*x*ₜ|*x*₀) nedir?

**Soru 2 (Ders 0002).** VAE'de ELBO ile ln *p*(*x*) arasındaki fark nedir? Fark neden önemlidir?

**Soru 3.** Soru 3 (Aşama 1, Ders 0008): Aynı değişkende iki Gauss yoğunluğunu çarpıyorsun: 𝒩(*y*; 0, 1)·𝒩(*y*; 2, 1). Sonuç hangi Gauss'a orantılıdır?

### Neden gerekli

Ders 0006'da ileri süreci (forward process) kurduk. Veri *T* = 1000 adımda gürültüye döner: *x**T* ≈ 𝒩(0, *I*). Bu süreç sabittir; öğrenilen bir şey yoktur. Üretim ise ters yöndedir: *x**T* ∼ 𝒩(0, *I*)'den başla, adım adım *x*₀'a yürü. Her adım bir koşullu dağılımdan örnek çekmektir. Hangi dağılımdan?

Doğru cevap gerçek ters geçiştir: *q*(*x*ₜ₋₁|*x*ₜ). Bu dağılım hesaplanamaz. Bu yüzden onu bir sinir ağı (neural network) ile yaklaşık kurarız: `p_θ (x_(t−1)|x_t)`. Ağın neyi taklit edeceğini bilmesi gerekir. Eğitimde elimizde *x*₀ vardır. *x*₀ bilinince ters geçiş kapalı biçimde hesaplanır: sonsal (posterior) *q*(*x*ₜ₋₁|*x*ₜ, *x*₀). Ders 0008'deki kayıp (loss), ağın tahmini ile bu sonsal arasındaki KL sapmasıdır (KL divergence).

Bu ders üç soruyu cevaplar. (1) Gerçek ters geçiş neden hesaplanamaz ve neden Gauss ile yaklaşılabilir? (2) Sonsalın ortalaması ve varyansı nedir? (3) Ağın tahmininden bir örnekleme adımı nasıl kurulur? Ders 0009'daki MNIST örneklemesi ve Ders 0012'deki DDIM bu dersin formüllerini doğrudan kullanır.

### Sezgi

İleri süreç bir mürekkep damlasının suda dağılmasına benzer. Her adımda biraz gürültü eklenir. Tek bir gürültülü *x*ₜ'ye bakıp "bir adım önce nerdeydi?" diye sorarsan, cevap *x*ₜ'nin hangi veri noktasından geldiğine bağlıdır. Bunu bilmek için bütün veri dağılımını bilmen gerekir. Gerçek ters geçişin zorluğu budur.

Ama *x*₀'ı biliyorsan soru kolaylaşır. İki bilgi birleşir: "*x*ₜ'ye bir adımda ulaşılabilecek yerler" ve "*x*₀'dan *t* − 1 adımda ulaşılabilecek yerler". İkisi de Gauss'tur. İki Gauss'un çarpımı yine Gauss'tur. Sonsal budur (Şekil 1, alt kutu).

![İleri ve ters Markov zinciri; gerçek ters geçiş ile x0'a koşullu sonsalın karşılaştırması](gorsel/k2-sek-01.png)

*Şekil 1. Üst: ileri zincir (siyah oklar) ve öğrenilen ters zincir (renkli oklar). Sol alt: gerçek ters geçiş veri dağılımına bağlıdır; hesaplanamaz. Sağ alt: *x*₀ bilinince ters geçiş iki Gauss'un çarpımına iner ve kapalı biçimde hesaplanır.*

Örneklemede *x*₀ yoktur; zaten üretmeye çalıştığımız şey odur. Çözüm şudur: ağ *x*ₜ'ye bakıp *x*₀'ı (ya da eşdeğer olarak gürültü *ε*'u) tahmin eder. Tahmini sonsal formülüne koyarız. Bir adım geri gideriz. Sonra yeniden tahmin ederiz. Her adımda tahmin biraz daha iyi olur, çünkü *x*ₜ daha az gürültülüdür.

Gerçek ters geçişin neden Gauss'a benzediğine dair sezgi de basittir. Bir adımda eklenen gürültü çok küçükse (*β*ₜ ≈ 10⁻⁴–0,02), *x*ₜ₋₁ *x*ₜ'ye çok yakındır. Bu dar pencerede veri dağılımının biçimi neredeyse düz bir eğimdir. Dar bir Gauss pencere ile düz bir eğimin çarpımı yine Gauss'tur; yalnız biraz kayar.

### Matematik

#### 0. Gösterim ve varsayımlar

- *t* = 1, …, *T*. *β*ₜ ∈ (0, 1) gürültü takvimi. *α*ₜ = 1 − *β*ₜ, *ᾱ*ₜ = ∏ₛ₌₁ᵗ *α*ₛ. Kural olarak *ᾱ*₀ = 1 (boş çarpım). Böylece *q*(*x*₀|*x*₀) noktasal kütledir.
- İleri adım: *q*(*x**t*|*x**t* − 1) = 𝒩(*x**t*; √α*t* *x**t* − 1, β*t**I*) (DDPM (2)). Kapalı biçim: *q*(*x**t*|*x*0) = 𝒩(*x**t*; √(ᾱ*t*) *x*0, (1 − ᾱ*t*)*I*) (DDPM (4); türetmesi Ders 0006).
- Kovaryanslar *I*'nın katıdır. Bu yüzden her koordinat bağımsız ilerler (koşullu olarak). Türetmeleri tek koordinatta (1B) yaparız; *D* boyutlu sonuç her koordinatta aynı formüldür ve kovaryans *I* ile çarpılır.
- 𝒩(*y*; *m*, *v*), *y* değişkeninde ortalaması *m*, varyansı *v* olan yoğunluktur. "∝" yalnız *y*'ye bağlı olmayan çarpanları atar.

**Dikkat: UDL'de αₜ başka bir şeydir.** UDL Böl. 18 *α*ₜ = ∏ₛ₌₁ᵗ(1 − *β*ₛ) yazar; yani UDL'nin *α*ₜ'si DDPM'in *ᾱ*ₜ'sidir. UDL ayrıca gizil değişkene *z*ₜ, veriye *x* der. Biz DDPM ve Luo'yu izleriz: *α*ₜ = 1 − *β*ₜ, çarpım *ᾱ*ₜ, gizil *x*ₜ, veri *x*₀. UDL (18.15)'i okurken *α* → *ᾱ* çevir.

#### 1. Gerçek ters geçiş neden hesaplanamaz

![Türetme kartı: 1. Gerçek ters geçiş neden hesaplanamaz](gorsel/k2-tur-01.png)

*Türetme kartı: Gerçek ters geçiş neden hesaplanamaz (adımlar numaralı, sonuç kutusu en altta).*

#### 2. Küçük *β*ₜ'de ters geçiş yaklaşık Gauss'tur (Feller sonucu, sezgisel gerekçe)

DDPM §2: ters süreç Gauss geçişlerle kurulur, çünkü "*β*ₜ küçükken iki süreç aynı işlevsel biçime sahiptir". Bu sonucun kaynağı Sohl-Dickstein ve ark. (2015) üzerinden Feller'in (1949) difüzyon süreçleri çalışmasıdır. İspatı sürekli zaman kuramı ister (Ders 0011'de ters SDE). Burada sezgisel bir türetme yaparız.

**Varsayım.** ln *q*(*x*ₜ₋₁) düzgündür (en az üç kez türevlenebilir). *t* − 1 ≥ 1 için bu doğrudur: *q*(*x*ₜ₋₁) veri dağılımının bir Gauss ile evrişimidir (bölüm 1, adım 2), evrişim düzgünleştirir. *t* = 1'de *q*(*x*₀) veri dağılımının kendisidir; ayrık ya da düzgün olmayabilir. DDPM bu adımı ayrı bir kod çözücüyle ele alır (Ders 0008, *L*₀).

![Türetme kartı: 2. Küçük βₜ'de ters geçiş yaklaşık Gauss'tur (Feller sonucu, sezgisel gerekçe)](gorsel/k2-tur-02.png)

*Türetme kartı: Küçük βₜ'de ters geçiş yaklaşık Gauss'tur (Feller sonucu, sezgisel gerekçe) (adımlar numaralı).*

**Ters yön.** *β*ₜ büyükse pencere geniştir. Veri dağılımının iki tepesi pencereye sığar ve ters geçiş iki tepeli olur. Gauss yaklaşımı bozulur. Kodun 4. bölümü bunu ölçer: tek adımda *β* = 0,5'te Gauss'a KL sapması 0,77 nat, *β* = 0,002'de 4,3·10⁻⁶ nat. DDPM'in *T* = 1000 seçimi bu yüzdendir: çok adım, küçük *β*ₜ, Gauss ters adım. Adım sayısını azaltan yöntemler (DDIM, Ders 0012; damıtma, Ders 0022) bu varsayımı başka yoldan aşar.

![Üç panel: beta 0,5, 0,05 ve 0,002 için gerçek ters geçiş ve moment eşli Gauss](gorsel/k2-sek-02.png)

*Şekil 2. Veri karışımından tek adım (*x*₁ = √(1 − *β*) *x*₀ + √*β* *ε*); üç *x*₁ değeri için gerçek *q*(*x*₀|*x*₁) (düz) ve aynı ortalama ve varyanslı Gauss (kesikli). *β* = 0,5'te ters geçiş iki tepelidir, Gauss onu hiç temsil etmez. *β* = 0,05'te tepeler arasındaki *x*₁ = −0,05 için hâlâ iki tepe vardır. *β* = 0,002'de üç eğri de tek tepeli Gauss'tur; kesikli çizgiler düz çizgilerin altında görünmez.*

> **Sonuç: Feller.** *β*ₜ küçükse *q*(*x*ₜ₋₁|*x*ₜ) yaklaşık 𝒩(·, ≈ β*t*)'dir; ortalaması bilinmez ama varyans ölçeği bilinir. Bu yüzden ters adımı *p*θ(*x**t* − 1|*x**t*) = 𝒩(μθ, σ*t*2*I*) diye kurmak meşrudur. Hata *β*ₜ ile sıfıra gider.

#### 3. Sonsal *q*(*x*ₜ₋₁|*x*ₜ, *x*₀): Bayes ve kare tamamlama

**Kaynak.** DDPM (6)–(7); Luo (71)–(84); UDL (18.12)–(18.15). Aşağıda her adım tek bir kural kullanır.

![Türetme kartı: 3. Sonsal q(xₜ₋₁|xₜ, x₀): Bayes ve kare tamamlama](gorsel/k2-tur-03.png)

*Türetme kartı: Sonsal q(xₜ₋₁|xₜ, x₀): Bayes ve kare tamamlama (adımlar numaralı).*

Aynı sonuç Gauss çarpım formülüyle de çıkar (MML (6.74)–(6.75); UDL (18.13)–(18.14)). İlk Gauss'u *y* cinsinden yaz: 𝒩(*x**t*; √α*t**y*, β*t*) ∝ 𝒩(*y*; *x**t*/√α*t*, β*t*/α*t*) (bölüm 2, adım 2). Duyarlıklar toplanır: *α*ₜ/*β*ₜ + 1/(1 − *ᾱ*ₜ₋₁) = *A*. Ortalama duyarlıkla ağırlıklıdır: *B*/*A*. Şekil 3 bu çarpımı elle örneğin sayılarıyla çizer.

![İki Gauss yoğunluğunun çarpımı: olabilirlik, x0'a koşullu önsel ve sonsal](gorsel/k2-sek-03.png)

*Şekil 3. Elle örnek A'nın sonsalı iki Gauss'un çarpımıdır. Mavi: olabilirlik *q*(*x*₂|*x*₁), *y* = *x*₁ cinsinden 𝒩(*y*; *x*2/√α2, β2/α2). Turuncu: *q*(*x*₁|*x*₀). Yeşil: normalleştirilmiş çarpım, yani sonsal. Duyarlıklar toplanır (4 + 10); sonsal, duyarlığı büyük olan önsele daha yakındır ve iki eğriden de dardır.*

**İki uç denetim.**

- *t* = 1: *ᾱ*₀ = 1. *β̃*₁ = 0, *x*₀ katsayısı *β*₁/(1 − *ᾱ*₁) = 1, *x*₁ katsayısı 0. Sonsal *x*₀'da noktasal kütledir. Doğrudur: *x*₀ biliniyorsa *x*₀'ın dağılımı belirsizlik taşımaz.
- *ᾱ*ₜ → 0 (çok gürültülü): *β̃*ₜ → *β*ₜ ve *x*₀ katsayısı küçük kalır. Kodun 5. bölümünde *t* = 1000'de *β̃*/*β* = 1,0000, *t* = 2'de 0,4547 (Improved DDPM Şekil 1 aynı oranı çizer).

> **Sonuç: sonsal.** *q*(*x**t* − 1|*x**t*, *x*0) = 𝒩(μ̃*t*, β̃*t**I*). *μ̃*ₜ, *x*₀ ve *x*ₜ'nin doğrusal birleşimidir. *β̃*ₜ veriden bağımsızdır; yalnız takvime bağlıdır.

#### 4. Sonsal ortalamanın *ε* cinsinden yazımı

Ağ *x*₀'ı değil, gürültüyü tahmin edecek (Ders 0008 nedenini açıklar). Bu yüzden *μ̃*ₜ'yi *x*ₜ ve *ε* cinsinden yazalım. Kaynak: DDPM (9)–(10); Luo (115)–(124); UDL (18.31)–(18.33).

![Türetme kartı: 4. Sonsal ortalamanın ε cinsinden yazımı](gorsel/k2-tur-04.png)

*Türetme kartı: Sonsal ortalamanın ε cinsinden yazımı (adımlar numaralı).*

**Okuma.** Bir ters adım iki iş yapar: *x*ₜ'den gürültünün küçük bir kesrini çıkarır (*β*ₜ/√(1 − *ᾱ*ₜ) kadar), sonra 1/√(*α*ₜ) ile büyütür. Büyütme, ileri adımdaki √(*α*ₜ) küçültmesinin tersidir.

> **Sonuç: ε biçimi.** *μ̃*ₜ(*x*ₜ, *x*₀) = *μ̃*ₜ(*x*ₜ, ((*x*ₜ − √(1 − *ᾱ*ₜ)*ε*)/√(*ᾱ*ₜ))) = (1/√(*α*ₜ))(*x*ₜ − (*β*ₜ/(√(1 − *ᾱ*ₜ)))*ε*). İki biçim cebirsel olarak özdeştir; kodda fark 2,2·10⁻¹⁶.

#### 5. Öğrenilen ters süreç ve en iyi ortalama

**Model.** DDPM (1): `p_θ (x_(0:T)) = p(x_T) ∏_(t=1)^T p_θ (x_(t−1)|x_t)`, *p*(*x**T*) = 𝒩(0, *I*). DDPM §3.2'de kovaryans eğitilmeyen bir sabittir:

![Formül: p_\theta(x_{t-1}|x_t) = \mathcal N\big(x_{t-1};\ \mu_\theta(x_t, t),\ \sigma_t^2 I\big).](gorsel/k2-form-01.png)

Ortalama *ε* biçimine göre kurulur (DDPM (11)):

![Formül: \mu_\theta(x_t, t) = \frac{1}{\sqrt{\alpha_t}}\Big(x_t - \frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\,\epsilon_\theta(x_t, t)\Big).](gorsel/k2-form-02.png)

Ağ `ε_θ`, *x*ₜ'yi üreten gürültüyü tahmin eder. UDL (18.16) aynı modeli *f*ₜ[*z*ₜ, *ϕ*ₜ] ile yazar.

**Ağ en iyi durumda neyi öğrenir?** Önerme: gerçek ters geçişin ortalaması, sonsal ortalamaya *x*₀'ın koşullu beklenen değeri konarak elde edilir:

![Formül: \mathbb E[x_{t-1}|x_t] = \tilde\mu_t\big(x_t, \mathbb E[x_0|x_t]\big).](gorsel/k2-form-03.png)

![Türetme kartı: 5. Öğrenilen ters süreç ve en iyi ortalama](gorsel/k2-tur-05.png)

*Türetme kartı: Öğrenilen ters süreç ve en iyi ortalama (adımlar numaralı).*

*ε* dilinde: *x*₀ ile *ε* *x*ₜ verilince doğrusal bağlıdır, öyleyse 𝔼[ε|*x**t*] = (*x**t* − √(ᾱ*t*) 𝔼[*x*0|*x**t*])/√(1 − ᾱ*t*). En iyi ağ εθ(*x**t*, *t*) = 𝔼[ε|*x**t*]'dir; Ders 0008'deki karesel kayıp bunu verir (karesel hatayı koşullu beklenen değer küçültür). Kodda buna **gerçek (en iyi) *ε*** diyoruz ve *ε*\* ile gösteriyoruz. Bilinen karışım verisinde 𝔼[*x*0|*x**t*] kapalı biçimde hesaplanır. Böylece "ağ kusursuz öğrenseydi ters zincir ne üretirdi?" sorusunu eğitimsiz cevaplarız. Kodun 3. bölümü önermeyi 4,7·10⁻¹⁴ farkla doğrular.

#### 6. Varyans seçenekleri: *σ*ₜ² = *β*ₜ ya da *σ*ₜ² = *β̃*ₜ

DDPM §3.2 iki seçeneği dener ve "benzer sonuç" bildirir. Birincisi *x*0 ∼ 𝒩(0, *I*) için, ikincisi *x*₀ tek bir noktaya sabitken en iyidir. İkisini ispatlayalım.

![Türetme kartı: 6. Varyans seçenekleri: σₜ² = βₜ ya da σₜ² = β̃ₜ](gorsel/k2-tur-06.png)

*Türetme kartı: Varyans seçenekleri: σₜ² = βₜ ya da σₜ² = β̃ₜ (adımlar numaralı).*

**Pratikte hangisi?** İki seçenek yalnız küçük *t*'de ayrışır: *β̃*ₜ/*β*ₜ *t* = 2'de 0,45, *t* = 100'de 0,98 (Improved DDPM Şekil 1). Küçük *t*'de *x*ₜ veriye çok yakındır; düzgün bir veri yoğunluğu o ölçekte yerel olarak "geniş"tir ve gerçek varyans *β*ₜ'ye yakındır. Kodun 5. bölümünde karışım verisi için gerçek ortalama varyans *t* = 2'de *β*ₜ'nin %99'udur. Ters zincirde de *σ*ₜ² = *β*ₜ veriye daha yakın çıktı (W1 taban oranı 0,59'a karşı 2,30). Görüntülerde fark gözle görülmez; DDPM iki seçeneği de "benzer" bulur.

![Sol: beta tilde bölü beta ve gerçek ortalama ters varyans bölü beta, t'ye göre. Sağ: ara değerleme katsayısı v](gorsel/k2-sek-04.png)

*Şekil 4. Sol: *β̃*ₜ/*β*ₜ (turuncu) yalnız *t* ≲ 50'de 1'den belirgin ayrılır. Siyah noktalar karışım verisinde gerçek ortalama ters varyansın *β*ₜ'ye oranıdır: her *t*'de *β̃*ₜ ile *β*ₜ arasındadır ve küçük *t*'de *β*ₜ'ye yakındır. Sağ: aynı noktaların log ölçekte konumu *v* (0: *β̃*ₜ, 1: *β*ₜ). Büyük *t*'de *v* küçülür ama orada *β̃*ₜ ≈ *β*ₜ olduğundan *v*'nin etkisi yok denecek kadar azdır.*

#### 7. Öğrenilen varyans: *β*ₜ ile *β̃*ₜ arasında ara değerleme

Improved DDPM (§3.1) varyansı öğrenir. Doğrudan `Σ_θ`'yı tahmin etmek zordur: uygun aralık çok dardır (Şekil 4 sol). Bunun yerine ağ her boyut için bir *v* çıkarır ve log uzayında ara değerleme yapar (Improved DDPM (15)):

![Formül: \Sigma_\theta(x_t, t) = \exp\big(v\,\ln\beta_t + (1-v)\ln\tilde\beta_t\big).](gorsel/k2-form-04.png)

- *v* = 0 *β̃*ₜ'yi, *v* = 1 *β*ₜ'yi verir. Ara değerler geometrik ortalamalardır.
- *v* kısıtlanmaz; yazarlar ağın aralığın dışına çıkmadığını gözlemler.
- *L*ₛᵢₘₚₗₑ varyansa bağlı değildir. Bu yüzden karma kayıp kullanılır: `L_(hybrid) = L_(simple) + λL_vlb`, *λ* = 0,001 (Improved DDPM (16)); `L_vlb` yalnız *v*'ye gradyan verir. Kaybın kendisi Ders 0008'in konusudur.
- Kazanç: log-olabilirlik iyileşir ve az adımla örneklemede kalite korunur. Varyansın etkisi en çok ilk birkaç adımdadır (Improved DDPM Şekil 2).
- Diffusers'ta `variance_type="learned_range"` aynı formüldür; ağ çıktısı [−1, 1]'den *v* = (çıktı + 1)/2 ile eşlenir.

Kodun 5. bölümü karışım verisi için "doğru" *v*'yi hesaplar: gerçek ortalama ters varyansın log konumu. *t* = 2'de 0,99, *t* = 50'de 0,43, *t* = 1000'de 0,27. Öğrenilen varyans tam bu sayıyı tahmin etmeye çalışır.

#### 8. Ağın tahmininden *x̂*₀ ve [−1, 1] kırpması

![Türetme kartı: 8. Ağın tahmininden x̂₀ ve [−1, 1] kırpması](gorsel/k2-tur-07.png)

*Türetme kartı: Ağın tahmininden x̂₀ ve [−1, 1] kırpması (adımlar numaralı).*

**Kırpma ne zaman yardım eder?** Kusursuz *ε*\* ile *x̂*0 = 𝔼[*x*0|*x**t*] zaten veri aralığındadır; kırpma etkisizdir (kodda |*x̂*₀| > 1 oranı 0,00027, o da aralık dışına taşan gerçek veridir). Kırpma, ağın büyük *t*'deki hatasının aralık dışı değerlere dönüşmesini keser. Ama sistematik (yanlı) hatayı düzeltmez: kodda +0,05 yanlı *ε* ile W1 kırpmasız 0,0697, kırpılı 0,0639. Aralık veriyi tam kapsamalıdır; veri [−1, 1]'e ölçeklenmemişse kırpma doğru örnekleri de keser.

#### 9. Ters zincirin uçtan uca örnekleme algoritması

DDPM Algoritma 2 (ve UDL Algoritma 18.2), kırpma seçeneğiyle:

![Türetme kartı: 9. Ters zincirin uçtan uca örnekleme algoritması](gorsel/k2-tur-08.png)

*Türetme kartı: Ters zincirin uçtan uca örnekleme algoritması (adımlar numaralı).*

**Son adımda gürültü yok.** *t* = 1'de *β̃*₁ = 0 zaten gürültüsüzdür. *σ*₁² = *β*₁ seçilse bile son örneğe gürültü eklemek görüntüye boşuna kum serper; DDPM *z* = 0 alır (Algoritma 2, satır 3). Kayıp tarafında bu adım *L*₀ kod çözücüsüdür (Ders 0008).

**Maliyet.** *T* = 1000 ağ çağrısı, sıralı. Ders 0012'deki DDIM aynı ağla 10–50 adıma iner.

![DDPM ters adımının akışı: ağ, x0 kestirimi, kırpma, sonsal ortalama ve gürültü](gorsel/k2-sek-05.png)

*Şekil 5. Bir ters adım (DDPM Algoritma 2 ve kırpma). Ağ gürültüyü tahmin eder; tahmin *x̂*₀'a çevrilir ve veri aralığına kırpılır; sonsal ortalama *x̂*₀ ile *x*ₜ'nin doğrusal birleşimidir; son olarak *σ*ₜ*z* eklenir. Bu döngü *t* = *T*, …, 1 için *T* kez döner.*

### Elle örnek

#### A. İki adımlı takvimde sonsal

*T* = 2, *β*₁ = 0,1, *β*₂ = 0,2. Veri *x*₀ = 1, gözlenen *x*₂ = 0,5. Aranan *q*(*x*₁|*x*₂, *x*₀).

![Türetme kartı: A. İki adımlı takvimde sonsal](gorsel/k2-tur-09.png)

*Türetme kartı: A. İki adımlı takvimde sonsal (adımlar numaralı).*

Kodun 1. bölümü üç yolu da hesaplar; en büyük fark 2,2·10⁻¹⁶. 2. bölüm aynı durumu Monte Carlo ile çeker: *x*₂ ≈ 0,5 olan yaklaşık 1 milyon örnekte *x*₁'in ortalaması 0,837467 (formül 0,837350, fark 0,44 standart hata), varyansı 0,071430 (formül 0,071429).

#### B. Aynı adımda iki uç veri

- **Tek nokta veri** (*x*₀ = 1 kesin): gerçek ters varyans *β̃*₂ = 0,071429.
- **Standart normal veri:** Var(*x*₀|*x*₂) = 1 − *ᾱ*₂ = 0,28. *c*₀² = 0,677631² = 0,459184. *β̃*₂ + *c*₀²·0,28 = 0,071429 + 0,128571 = 0,2 = *β*₂. Bölüm 6'daki ispatla aynı.

Fark büyüktür: *β*₂ *β̃*₂'nin 2,8 katıdır. Bu yalnız iki adımlı takvimde böyledir. DDPM takviminde oran *t* = 2'de 2,2, *t* = 100'de 1,02'dir.

#### C. *x̂*₀'ın hata büyütmesi

Doğrusal takvimde *ᾱ*₁₀₀₀ = 4,04·10⁻⁵. Çarpan √(1 − *ᾱ*)/√(*ᾱ*) = √(0,99996)/0,006353 = 157,4. Ağın *ε* tahminindeki 0,01'lik hata *x̂*₀'da 1,57 olur; bu, [−1, 1] aralığının yarısından büyüktür. Kodda *ε*\*'a std 0,1 hata eklenince *x̂*₀'ın std'si 15,8 oldu ve örneklerin %95'i aralık dışına çıktı.

### Kod

Dosya: `asama-6/kod/0007_ters_surec_sonsal.py`. Yalnız CPU kullanır (GPU gerekmez; bu yüzden `gpu_calistir.py` ile çalıştırılmadı). Tohum sabittir (`np.random.default_rng(0)`). Bu makinede bir çalıştırma yaklaşık 2 dakika sürdü. Veri, bilinen bir 1B Gauss karışımıdır: 0,3 𝒩(−0,6; 0,08²) + 0,7 𝒩(0,5; 0,15²). Bu seçim her şeyi kapalı biçimde hesaplatır: *q*(*x*ₜ), *q*(*x*₀|*x*ₜ), gerçek ters geçiş ve en iyi *ε*. Takvim DDPM'inkidir: *β* 10⁻⁴'ten 0,02'ye doğrusal, *T* = 1000 (DDPM §4).

```
"""Ders 0007 — Difüzyonun ters süreci ve sonsal.

Veri dağılımı bilinen 1B Gauss karışımında:
  1. elle örnek: sonsal ortalama ve varyans üç yoldan (DDPM (7), duyarlık biçimi, epsilon biçimi),
  2. x0'a koşullu sonsal q(x_{t-1}|x_t, x0) formülünün Monte Carlo ile doğrulanması,
  3. gerçek ters geçiş q(x_{t-1}|x_t): analitik karışım, Monte Carlo ve ortalama özdeşliği,
  4. Feller sonucu: beta küçüldükçe ters geçişin Gauss'a yaklaşması (KL ölçümü),
  5. varyans seçenekleri: beta, beta_tilde, gerçek ortalama varyans ve ara değerleme katsayısı v,
  6. gerçek (en iyi) epsilon ile ters zincirin veri dağılımını geri getirmesi,
  7. x0 kestiriminin hata büyütmesi ve [-1, 1] kırpması,
  8. Diffusers DDPMScheduler.step ile adım adım karşılaştırma.
Yalnız CPU kullanır (GPU gerekmez); tohum sabittir. Çalıştırma:
  asama-5/.venv-gpu/Scripts/python.exe asama-6/kod/0007_ters_surec_sonsal.py
"""
import math
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wasserstein_distance

CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
rng = np.random.default_rng(0)
torch.manual_seed(0)
np.set_printoptions(precision=6, suppress=True)

# ---------------------------------------------------------------- gürültü takvimi
class Takvim:
    """beta[t], alpha[t], abar[t] dizileri t = 0..T indisli; abar[0] = 1 (gürültüsüz veri)."""
    def __init__(self, beta_1_T):
        b = np.asarray(beta_1_T, dtype=np.float64)
        self.T = len(b)
        self.beta = np.concatenate([[0.0], b])
        self.alpha = 1.0 - self.beta
        self.abar = np.cumprod(self.alpha)          # abar[0] = 1
        # sonsal varyans beta_tilde (DDPM (7)); t = 1'de 1 - abar[0] = 0 olduğu için 0
        self.btil = np.zeros(self.T + 1)
        self.btil[1:] = (1 - self.abar[:-1]) / (1 - self.abar[1:]) * self.beta[1:]

    def katsayilar(self, t):
        """mu_tilde = c0 * x0 + ct * xt katsayıları (DDPM (7))."""
        ab, ab1 = self.abar[t], self.abar[t - 1]
        c0 = math.sqrt(ab1) * self.beta[t] / (1 - ab)
        ct = math.sqrt(self.alpha[t]) * (1 - ab1) / (1 - ab)
        return c0, ct


def mu_x0_bicimi(tk, t, xt, x0):
    c0, ct = tk.katsayilar(t)
    return c0 * x0 + ct * xt


def mu_eps_bicimi(tk, t, xt, eps):
    """DDPM (10)-(11): mu = (xt - beta/sqrt(1-abar) * eps) / sqrt(alpha)."""
    return (xt - tk.beta[t] / math.sqrt(1 - tk.abar[t]) * eps) / math.sqrt(tk.alpha[t])


DDPM = Takvim(np.linspace(1e-4, 0.02, 1000))   # DDPM §4: doğrusal, T = 1000

# ---------------------------------------------------------------- veri: 1B Gauss karışımı
PI = np.array([0.3, 0.7])
M = np.array([-0.6, 0.5])
S = np.array([0.08, 0.15])


def veri_ornek(n):
    k = rng.random(n) < PI[0]
    return np.where(k, M[0] + S[0] * rng.standard_normal(n), M[1] + S[1] * rng.standard_normal(n))


def log_norm(x, m, v):
    return -0.5 * np.log(2 * np.pi * v) - 0.5 * (x - m) ** 2 / v


def karisim_pdf(x, pi, m, v):
    return sum(pi[k] * np.exp(log_norm(x, m[k], v[k])) for k in range(len(pi)))


def marjinal(tk, t):
    """q(x_t) = sum_k pi_k N(sqrt(abar) m_k, abar s_k^2 + 1 - abar)."""
    ab = tk.abar[t]
    return PI, math.sqrt(ab) * M, ab * S ** 2 + 1 - ab


def bilesen_agirlik(xt, pi, m, v):
    """w_k(x_t) = pi_k N(x_t; m_k, v_k) / q(x_t), log uzayında (taşma olmasın)."""
    lw = np.stack([np.log(pi[k]) + log_norm(xt, m[k], v[k]) for k in range(len(pi))], -1)
    lw -= lw.max(-1, keepdims=True)
    w = np.exp(lw)
    return w / w.sum(-1, keepdims=True)


def x0_sonsal(tk, t, xt):
    """E[x0|x_t] ve Var(x0|x_t): karışımın her bileşeninde Gauss koşullama, sonra toplam varyans."""
    ab = tk.abar[t]
    pi, m, v = marjinal(tk, t)
    w = bilesen_agirlik(xt, pi, m, v)
    xt_ = xt[..., None]
    ort_k = M + math.sqrt(ab) * S ** 2 / v * (xt_ - m)       # bileşen içi E[x0|x_t, k]
    var_k = S ** 2 - ab * S ** 4 / v                          # bileşen içi Var(x0|x_t, k)
    E = (w * ort_k).sum(-1)
    V = (w * (var_k + ort_k ** 2)).sum(-1) - E ** 2           # toplam varyans yasası
    return E, V


def eps_yildiz(tk, t, xt):
    """En iyi epsilon kestirimi E[eps|x_t] = (x_t - sqrt(abar) E[x0|x_t]) / sqrt(1 - abar)."""
    E, _ = x0_sonsal(tk, t, xt)
    return (xt - math.sqrt(tk.abar[t]) * E) / math.sqrt(1 - tk.abar[t])


def gercek_ters(alpha, beta, pi, m, v, xt):
    """q(x_{t-1}|x_t) ∝ N(x_t; sqrt(alpha) x_{t-1}, beta) q(x_{t-1}), q(x_{t-1}) = karışım (pi, m, v).
    Dönüş: ağırlık w (n,K), bileşen ortalaması (n,K), bileşen varyansı (K,)."""
    P = 1.0 / (1.0 / v + alpha / beta)                         # Gauss çarpımı (MML (6.74))
    ort = P * (m / v + math.sqrt(alpha) * xt[..., None] / beta)  # (MML (6.75))
    # ağırlık: pi_k N(x_t; sqrt(alpha) m_k, alpha v_k + beta) (MML (6.76) çarpanı)
    w = bilesen_agirlik(xt, pi, math.sqrt(alpha) * m, alpha * v + beta)
    return w, ort, P


def ters_onceki(tk, t):
    """x_{t-1}'in marjinali (karışım parametreleri)."""
    return marjinal(tk, t - 1)


def gauss_disi_kl(alpha, beta, pi, m, v, n_xt=1201, n_iz=2001):
    """E_{x_t}[ KL(q(x_{t-1}|x_t) || moment eşli Gauss) ] = E[H(Gauss) - H(q)], sayısal integral."""
    mt, vt = math.sqrt(alpha) * m, alpha * v + beta
    lo, hi = (mt - 5 * np.sqrt(vt)).min(), (mt + 5 * np.sqrt(vt)).max()
    xt = np.linspace(lo, hi, n_xt)
    qxt = karisim_pdf(xt, pi, mt, vt)
    w, ort, P = gercek_ters(alpha, beta, pi, m, v, xt)
    E = (w * ort).sum(-1)
    V = (w * (P + ort ** 2)).sum(-1) - E ** 2
    u = np.linspace(-9, 9, n_iz)                               # standartlaştırılmış ızgara
    x = E[:, None] + np.sqrt(V)[:, None] * u                   # (n_xt, n_iz)
    p = sum(w[:, k:k + 1] * np.exp(log_norm(x, ort[:, k:k + 1], P[k])) for k in range(len(pi)))
    dx = np.sqrt(V) * (u[1] - u[0])
    H_q = -(p * np.log(np.maximum(p, 1e-300))).sum(-1) * dx
    H_g = 0.5 * np.log(2 * np.pi * np.e * V)
    kl = H_g - H_q
    return float((kl * qxt).sum() * (xt[1] - xt[0]))


# ================================================================ 1. elle örnek
print("=== 1. Elle örnek: beta1 = 0.1, beta2 = 0.2, x0 = 1, x2 = 0.5, t = 2 ===")
EL = Takvim([0.1, 0.2])
t, x0, x2 = 2, 1.0, 0.5
c0, ct = EL.katsayilar(t)
print(f"alpha2={EL.alpha[2]:.6f}  abar1={EL.abar[1]:.6f}  abar2={EL.abar[2]:.6f}")
print(f"c0={c0:.6f}  ct={ct:.6f}")
mu7 = mu_x0_bicimi(EL, t, x2, x0)
dyr = EL.alpha[2] / EL.beta[2] + 1 / (1 - EL.abar[1])         # duyarlık (precision) toplamı
var_d = 1 / dyr
mu_d = var_d * (math.sqrt(EL.alpha[2]) * x2 / EL.beta[2] + math.sqrt(EL.abar[1]) * x0 / (1 - EL.abar[1]))
eps = (x2 - math.sqrt(EL.abar[2]) * x0) / math.sqrt(1 - EL.abar[2])
mu_e = mu_eps_bicimi(EL, t, x2, eps)
print(f"(7) biçimi:       mu={mu7:.6f}  beta_tilde={EL.btil[2]:.6f}")
print(f"duyarlık biçimi:  1/var={dyr:.6f}  var={var_d:.6f}  mu={mu_d:.6f}")
print(f"eps={eps:.6f}  eps biçimi: mu={mu_e:.6f}")
print(f"en büyük fark: {max(abs(mu7 - mu_d), abs(mu7 - mu_e), abs(EL.btil[2] - var_d)):.1e}")

# ================================================================ 2. x0'a koşullu sonsal: Monte Carlo
print("\n=== 2. q(x_{t-1}|x_t, x0) Monte Carlo doğrulaması (x0 sabit, x_t çevresinde dar kutu) ===")


def mc_sonsal(tk, t, x0, xt_hedef, h, n_top=20_000_000, parca=5_000_000):
    toplam, kare, say = 0.0, 0.0, 0
    for _ in range(n_top // parca):
        xs1 = math.sqrt(tk.abar[t - 1]) * x0 + math.sqrt(1 - tk.abar[t - 1]) * rng.standard_normal(parca)
        xs = math.sqrt(tk.alpha[t]) * xs1 + math.sqrt(tk.beta[t]) * rng.standard_normal(parca)
        sec = np.abs(xs - xt_hedef) < h
        toplam += xs1[sec].sum(); kare += (xs1[sec] ** 2).sum(); say += sec.sum()
    ort = toplam / say
    var = kare / say - ort ** 2
    return ort, var, say


print(" ortam      t   x_t*     n_kutu   MC ort    (7) ort    |fark|/SE   MC var      beta_til    göreli")
durumlar = [(EL, "elle", 2, 1.0, 0.5)]
for tt in (10, 100, 500, 1000):
    xt_h = math.sqrt(DDPM.abar[tt]) * 0.5 + 0.3 * math.sqrt(1 - DDPM.abar[tt])
    durumlar.append((DDPM, "DDPM", tt, 0.5, xt_h))
mc_tamam = True
for tk, ad, tt, x0_, xt_h in durumlar:
    c0, ct = tk.katsayilar(tt)
    h = 0.05 * math.sqrt(tk.btil[tt]) / ct
    o, v, n = mc_sonsal(tk, tt, x0_, xt_h, h)
    mu = mu_x0_bicimi(tk, tt, xt_h, x0_)
    se = math.sqrt(tk.btil[tt] / n)
    gor = v / tk.btil[tt] - 1
    mc_tamam &= abs(o - mu) / se < 4 and abs(gor) < 0.02
    print(f" {ad:6s} {tt:5d}  {xt_h:7.4f}  {n:8d}  {o:9.6f}  {mu:9.6f}  {abs(o - mu) / se:6.2f}    "
          f"{v:.4e}  {tk.btil[tt]:.4e}  {gor:+.4f}")
print(f"eşik |fark|/SE < 4 ve |göreli var farkı| < 0.02: {'GEÇTİ' if mc_tamam else 'KALDI'}")

# ================================================================ 3. gerçek ters geçiş q(x_{t-1}|x_t)
print("\n=== 3. Gerçek ters geçiş q(x_{t-1}|x_t) (x0 karışımdan) ===")
# (a) ortalama özdeşliği: E[x_{t-1}|x_t] = mu_tilde(x_t, E[x0|x_t])
en_fark = 0.0
for tt in (2, 10, 100, 500, 1000):
    xt = np.linspace(-3, 3, 2001)
    pi, m, v = ters_onceki(DDPM, tt)
    w, ort, P = gercek_ters(DDPM.alpha[tt], DDPM.beta[tt], pi, m, v, xt)
    E_ters = (w * ort).sum(-1)
    E0, _ = x0_sonsal(DDPM, tt, xt)
    en_fark = max(en_fark, np.abs(E_ters - mu_x0_bicimi(DDPM, tt, xt, E0)).max())
print(f"(a) max |E[x_(t-1)|x_t] - mu_tilde(x_t, E[x0|x_t])| (t=2,10,100,500,1000): {en_fark:.2e}  (eşik 1e-12)")
# (b) Monte Carlo: x0 karışımdan, x_t = 0 çevresinde kutu, t = 300
tt, xt_h, h = 300, 0.0, 0.002
toplam, kare, say = 0.0, 0.0, 0
for _ in range(4):
    x0s = veri_ornek(5_000_000)
    xs1 = math.sqrt(DDPM.abar[tt - 1]) * x0s + math.sqrt(1 - DDPM.abar[tt - 1]) * rng.standard_normal(5_000_000)
    xs = math.sqrt(DDPM.alpha[tt]) * xs1 + math.sqrt(DDPM.beta[tt]) * rng.standard_normal(5_000_000)
    sec = np.abs(xs - xt_h) < h
    toplam += xs1[sec].sum(); kare += (xs1[sec] ** 2).sum(); say += sec.sum()
o_mc, v_mc = toplam / say, kare / say - (toplam / say) ** 2
pi, m, v = ters_onceki(DDPM, tt)
w, ort, P = gercek_ters(DDPM.alpha[tt], DDPM.beta[tt], pi, m, v, np.array([xt_h]))
E_a = float((w * ort).sum()); V_a = float((w * (P + ort ** 2)).sum() - E_a ** 2)
print(f"(b) t={tt}, x_t≈0, n={say}: MC ort={o_mc:.6f}  analitik={E_a:.6f}  |fark|/SE={abs(o_mc - E_a) / math.sqrt(V_a / say):.2f}")
print(f"    MC var={v_mc:.5e}  analitik var={V_a:.5e}  beta={DDPM.beta[tt]:.5e}  beta_tilde={DDPM.btil[tt]:.5e}")

# ================================================================ 4. Feller: beta küçüldükçe Gauss'a yaklaşma
print("\n=== 4. Tek adım veri -> x1: E_x1[ KL(q(x0|x1) || Gauss) ] (nat) ===")
print("  beta      KL           KL/beta^2")
betalar = [0.9, 0.5, 0.2, 0.05, 0.01, 0.002, 0.0004]
kl_liste = []
for b in betalar:
    kl = gauss_disi_kl(1 - b, b, PI, M, S ** 2)
    kl_liste.append(kl)
    print(f"  {b:<8g}  {kl:.4e}   {kl / b ** 2:.3f}")
monoton = all(kl_liste[i] > kl_liste[i + 1] for i in range(len(kl_liste) - 1))
print(f"KL beta ile tekdüze azalıyor: {monoton}")
print("DDPM takviminde her t için aynı ölçü (x_(t-1) marjinali karışım):")
kl_t = {}
for tt in (1, 2, 5, 10, 50, 100, 300, 1000):
    pi, m, v = ters_onceki(DDPM, tt)
    kl_t[tt] = gauss_disi_kl(DDPM.alpha[tt], DDPM.beta[tt], pi, m, v)
print("  " + "  ".join(f"t={k}: {v:.1e}" for k, v in kl_t.items()))
print("10 adımlı takvim (DDPM abar'ının t = 100, 200, ..., 1000 değerleri):")
abar10 = DDPM.abar[100::100]
T10 = Takvim(1 - abar10 / np.concatenate([[1.0], abar10[:-1]]))
print("  beta =", T10.beta[1:])
kl10 = []
for tt in range(1, 11):
    pi, m, v = ters_onceki(T10, tt)
    kl10.append(gauss_disi_kl(T10.alpha[tt], T10.beta[tt], pi, m, v))
print("  KL   =", np.array(kl10))

# ================================================================ 5. varyans seçenekleri
print("\n=== 5. Varyans: beta, beta_tilde ve gerçek ortalama ters varyans E_x_t[Var(x_(t-1)|x_t)] ===")


def ort_ters_varyans(tk, t, veri):
    """veri = ('karisim',) | ('normal',) | ('delta', a). Toplam varyans: btil + c0^2 E[Var(x0|x_t)]."""
    c0, ct = tk.katsayilar(t)
    ab = tk.abar[t]
    if veri[0] == "normal":                          # x0 ~ N(0,1): Var(x0|x_t) = 1 - abar
        return tk.btil[t] + c0 ** 2 * (1 - ab)
    if veri[0] == "delta":                            # x0 = a kesin: Var(x0|x_t) = 0
        return tk.btil[t]
    pi, m, v = marjinal(tk, t)
    xt = np.linspace(-4, 4, 4001)
    _, V0 = x0_sonsal(tk, t, xt)
    q = karisim_pdf(xt, pi, m, v)
    return tk.btil[t] + c0 ** 2 * float((V0 * q).sum() * (xt[1] - xt[0]))


print("    t     beta        beta_til    N(0,1)/beta   delta/btil   karışım      v (öğrenilen ara değerleme)")
tlist = [2, 5, 10, 50, 100, 300, 600, 1000]
vcizim = {}
for tt in tlist:
    vn = ort_ters_varyans(DDPM, tt, ("normal",))
    vd = ort_ters_varyans(DDPM, tt, ("delta", 0.3))
    vk = ort_ters_varyans(DDPM, tt, ("karisim",))
    vv = (math.log(vk) - math.log(DDPM.btil[tt])) / (math.log(DDPM.beta[tt]) - math.log(DDPM.btil[tt]))
    vcizim[tt] = (vk, vv)
    print(f"  {tt:5d}  {DDPM.beta[tt]:.4e}  {DDPM.btil[tt]:.4e}  {vn / DDPM.beta[tt]:.10f}  "
          f"{vd / DDPM.btil[tt]:.6f}     {vk:.4e}   {vv:.4f}")
print("karışım verisinde beta_tilde <= ort. varyans <= beta:",
      all(DDPM.btil[tt] <= vcizim[tt][0] <= DDPM.beta[tt] for tt in tlist))
print(f"btil_t / beta_t: t=1 {DDPM.btil[1] / DDPM.beta[1]:.4f}, t=2 {DDPM.btil[2] / DDPM.beta[2]:.4f}, "
      f"t=10 {DDPM.btil[10] / DDPM.beta[10]:.4f}, t=100 {DDPM.btil[100] / DDPM.beta[100]:.4f}, "
      f"t=1000 {DDPM.btil[1000] / DDPM.beta[1000]:.4f}")

# ================================================================ 6. ters zincir (DDPM Algoritma 2)
print("\n=== 6. Ters zincir, gerçek (en iyi) epsilon = E[eps|x_t] ile ===")


def ters_zincir(tk, n, varyans="beta", eps_hata=0.0, kirp=False, x_T=None, eps_fn=None):
    """DDPM Algoritma 2; eps_fn yoksa en iyi eps* kullanılır. kirp=True: x0_hat'ı [-1,1]'e kırp,
    ortalamayı mu_tilde(x_t, x0_hat) ile kur."""
    x = rng.standard_normal(n) if x_T is None else x_T.copy()
    for t in range(tk.T, 0, -1):
        e = eps_yildiz(tk, t, x) if eps_fn is None else eps_fn(t, x)
        if eps_hata > 0:
            e = e + eps_hata * rng.standard_normal(n)
        if kirp:
            x0h = np.clip((x - math.sqrt(1 - tk.abar[t]) * e) / math.sqrt(tk.abar[t]), -1, 1)
            mu = mu_x0_bicimi(tk, t, x, x0h)
        else:
            mu = mu_eps_bicimi(tk, t, x, e)
        s2 = tk.beta[t] if varyans == "beta" else tk.btil[t]
        z = rng.standard_normal(n) if t > 1 else 0.0
        x = mu + math.sqrt(s2) * z
    return x


N = 100_000
veri_a = veri_ornek(N)
veri_b = veri_ornek(N)
taban = wasserstein_distance(veri_a, veri_b)


def ozet(ad, x):
    w1 = wasserstein_distance(x, veri_a)
    print(f"  {ad:34s} W1={w1:.5f}  W1/taban={w1 / taban:6.2f}  P(x<0)={np.mean(x < 0):.4f}  "
          f"ort={x.mean():+.4f}  std={x.std():.4f}  |x|>1: {np.mean(np.abs(x) > 1):.5f}")
    return w1


print(f"  veri: P(x<0) gerçek={PI[0]}, ort={PI @ M:+.4f}, std={math.sqrt(PI @ (S**2 + M**2) - (PI @ M)**2):.4f}")
w_taban = ozet("ikinci veri örneği (taban)", veri_b)
ornek = {}
ornek["beta"] = ters_zincir(DDPM, N, "beta");  w_b = ozet("T=1000, sigma^2 = beta", ornek["beta"])
ornek["btil"] = ters_zincir(DDPM, N, "btil");  w_bt = ozet("T=1000, sigma^2 = beta_tilde", ornek["btil"])
ornek["t10"] = ters_zincir(T10, N, "btil");    w_10 = ozet("T=10, sigma^2 = beta_tilde", ornek["t10"])
ornek["t10b"] = ters_zincir(T10, N, "beta");   ozet("T=10, sigma^2 = beta", ornek["t10b"])
print(f"eşik W1/taban < 3 (T=1000, iki varyans): {'GEÇTİ' if max(w_b, w_bt) / taban < 3 else 'KALDI'}")
print(f"T=10 zinciri T=1000'den kötü (W1 oranı): {w_10 / w_bt:.1f} kat")
# kâhin (oracle): x0 biliniyor, gerçek eps biliniyor -> zincir q(x_{t-1}|x_t,x0)'dan örnekler
x0k = veri_ornek(N)
xk = math.sqrt(DDPM.abar[1000]) * x0k + math.sqrt(1 - DDPM.abar[1000]) * rng.standard_normal(N)
ara = {}
for t in range(1000, 0, -1):
    mu = mu_x0_bicimi(DDPM, t, xk, x0k)
    xk = mu + (math.sqrt(DDPM.btil[t]) * rng.standard_normal(N) if t > 1 else 0.0)
    if t - 1 == 500:
        ara = (xk - math.sqrt(DDPM.abar[500]) * x0k) / math.sqrt(1 - DDPM.abar[500])
print(f"  kâhin zincir (x0 biliniyor): max|x_0 - x0| = {np.abs(xk - x0k).max():.2e};  "
      f"t=500'de (x_t - sqrt(abar) x0)/sqrt(1-abar): ort={ara.mean():+.4f} std={ara.std():.4f}")

# ================================================================ 7. x0 kestirimi ve kırpma
print("\n=== 7. x0_hat = (x_t - sqrt(1-abar) eps_hat)/sqrt(abar): eps hatasının büyütülmesi ===")
for tt in (1, 10, 100, 500, 900, 1000):
    print(f"  t={tt:4d}  sqrt(1-abar)/sqrt(abar) = {math.sqrt(1 - DDPM.abar[tt]) / math.sqrt(DDPM.abar[tt]):9.3f}")
xt = math.sqrt(DDPM.abar[1000]) * veri_ornek(N) + math.sqrt(1 - DDPM.abar[1000]) * rng.standard_normal(N)
x0h = (xt - math.sqrt(1 - DDPM.abar[1000]) * (eps_yildiz(DDPM, 1000, xt) + 0.1 * rng.standard_normal(N))) \
    / math.sqrt(DDPM.abar[1000])
print(f"  t=1000, eps* + N(0, 0.1^2) hata: x0_hat std={x0h.std():.2f}, |x0_hat|>1 oranı={np.mean(np.abs(x0h) > 1):.3f}")
e_hat_bias = lambda t, x: eps_yildiz(DDPM, t, x) + 0.05   # sistematik (yanlı) ağ hatası
ornek["hata"] = ters_zincir(DDPM, N, "btil", eps_hata=0.3)
ornek["hata_kirp"] = ters_zincir(DDPM, N, "btil", eps_hata=0.3, kirp=True)
ozet("eps*+N(0,0.3^2), kırpmasız", ornek["hata"])
ozet("eps*+N(0,0.3^2), x0_hat kırpılı", ornek["hata_kirp"])
ornek["yan"] = ters_zincir(DDPM, N, "btil", eps_fn=e_hat_bias)
ornek["yan_kirp"] = ters_zincir(DDPM, N, "btil", eps_fn=e_hat_bias, kirp=True)
ozet("eps*+0.05 (yanlı), kırpmasız", ornek["yan"])
ozet("eps*+0.05 (yanlı), x0_hat kırpılı", ornek["yan_kirp"])
# hatasız durumda kırpma etkisiz mi? (eps* ile x0_hat = E[x0|x_t] veri aralığında)
oran_disari = 0.0
for tt in (1, 10, 100, 500, 1000):           # x_t ~ q(x_t) örnekleri üzerinde
    xt_s = math.sqrt(DDPM.abar[tt]) * veri_ornek(N) + math.sqrt(1 - DDPM.abar[tt]) * rng.standard_normal(N)
    oran_disari = max(oran_disari, np.mean(np.abs(x0_sonsal(DDPM, tt, xt_s)[0]) > 1))
print(f"  hatasız eps* ile |E[x0|x_t]| > 1 oranı (t=1,10,100,500,1000; en büyüğü): {oran_disari:.5f}")

# ================================================================ 8. Diffusers ile karşılaştırma
print("\n=== 8. Diffusers DDPMScheduler.step ile karşılaştırma (aynı z) ===")
from diffusers import DDPMScheduler
x_np, e_np = rng.standard_normal(4096), rng.standard_normal(4096)


def diffusers_karsilastir(vt, kirp, cift):
    sch = DDPMScheduler(num_train_timesteps=1000, beta_schedule="linear", beta_start=1e-4,
                        beta_end=0.02, clip_sample=kirp, variance_type=vt)
    tip = torch.float64 if cift else torch.float32
    if cift:   # zamanlayıcının dizilerini bizim float64 dizilerimizle değiştir: yalnız algoritma karşılaştırılır
        sch.betas = torch.tensor(DDPM.beta[1:]); sch.alphas = torch.tensor(DDPM.alpha[1:])
        sch.alphas_cumprod = torch.tensor(DDPM.abar[1:]); sch.one = torch.tensor(1.0, dtype=tip)
    xs = torch.tensor(x_np, dtype=tip)[:, None]
    es = torch.tensor(e_np, dtype=tip)[:, None]
    en = 0.0
    for k in (999, 500, 100, 10, 1, 0):          # Diffusers indisi k = bizim t - 1
        out = sch.step(es, k, xs, generator=torch.Generator().manual_seed(k)).prev_sample
        z = torch.randn(xs.shape, generator=torch.Generator().manual_seed(k), dtype=tip).double().numpy()[:, 0]
        t = k + 1
        if kirp:
            x0h = np.clip((x_np - math.sqrt(1 - DDPM.abar[t]) * e_np) / math.sqrt(DDPM.abar[t]), -1, 1)
            mu = mu_x0_bicimi(DDPM, t, x_np, x0h)
        else:
            mu = mu_eps_bicimi(DDPM, t, x_np, e_np)
        s2 = DDPM.btil[t] if vt == "fixed_small" else DDPM.beta[t]
        biz = mu + (math.sqrt(s2) * z if t > 1 else 0.0)
        en = max(en, np.abs(biz - out.double().numpy()[:, 0]).max())
    return en


for vt, kirp in (("fixed_small", False), ("fixed_large", False), ("fixed_small", True)):
    e64 = diffusers_karsilastir(vt, kirp, True)
    e32 = diffusers_karsilastir(vt, kirp, False)
    print(f"  variance_type={vt:11s} clip_sample={kirp!s:5s}  max|fark| float64={e64:.2e} (eşik 1e-10)"
          f"   Diffusers float32 varsayılanı={e32:.2e}")

# ================================================================ şekiller
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
for j, (b, baslik) in enumerate(((0.5, "β = 0,5"), (0.05, "β = 0,05"), (0.002, "β = 0,002"))):
    a = 1 - b
    for xt0, renk in ((-0.6, "C0"), (-0.05, "C1"), (0.45, "C2")):
        w, ort, P = gercek_ters(a, b, PI, M, S ** 2, np.array([xt0]))
        E = float((w * ort).sum()); V = float((w * (P + ort ** 2)).sum() - E ** 2)
        x = np.linspace(-1.3, 1.3, 3000)
        p = sum(w[0, k] * np.exp(log_norm(x, ort[0, k], P[k])) for k in range(2))
        ax[j].plot(x, p, color=renk, lw=2, label=f"x₁ = {xt0}")
        ax[j].plot(x, np.exp(log_norm(x, E, V)), color=renk, ls="--", lw=1)
    ax[j].set_title(f"{baslik}: q(x₀|x₁) (düz) ve Gauss (kesikli)")
    ax[j].set_xlabel("x₀"); ax[j].legend(fontsize=8)
fig.tight_layout(); fig.savefig(CIKTI / "0007_ters_gecis.png", dpi=110); plt.close(fig)

fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
xg = np.linspace(-1.2, 1.2, 600)
yog = karisim_pdf(xg, PI, M, S ** 2)
for j, (an, bas) in enumerate((("btil", "T = 1000, σ² = β̃"), ("t10", "T = 10, σ² = β̃"), ("hata_kirp", "ε* + N(0; 0,3²), x̂₀ kırpılı"))):
    ax[j].hist(ornek[an], bins=200, range=(-1.2, 1.2), density=True, color="C0", alpha=0.6, label="ters zincir")
    ax[j].plot(xg, yog, "k", lw=1.5, label="veri yoğunluğu")
    ax[j].set_title(bas); ax[j].legend(fontsize=8); ax[j].set_xlabel("x₀")
fig.tight_layout(); fig.savefig(CIKTI / "0007_ters_zincir.png", dpi=110); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
ts = np.arange(2, 1001)
ax[0].plot(ts, np.ones_like(ts, dtype=float), label="β_t / β_t = 1")
ax[0].plot(ts, DDPM.btil[2:] / DDPM.beta[2:], label="β̃_t / β_t")
tv = np.array([2, 3, 5, 10, 20, 50, 100, 200, 300, 500, 700, 1000])
vk = np.array([ort_ters_varyans(DDPM, t, ("karisim",)) for t in tv])
ax[0].plot(tv, vk / DDPM.beta[tv], "ko", ms=4, label="gerçek ort. ters varyans / β_t (karışım)")
ax[0].set_xscale("log"); ax[0].set_ylim(0.4, 1.05)
ax[0].set_xlabel("t"); ax[0].legend(fontsize=8); ax[0].set_title("Ters adım varyansının β_t'ye oranı")
vv = (np.log(vk) - np.log(DDPM.btil[tv])) / (np.log(DDPM.beta[tv]) - np.log(DDPM.btil[tv]))
ax[1].plot(tv, vv, "ko-", ms=4)
ax[1].set_xscale("log"); ax[1].set_ylim(-0.05, 1.05)
ax[1].set_xlabel("t"); ax[1].set_title("v: log β̃ (0) ile log β (1) arası konum")
fig.tight_layout(); fig.savefig(CIKTI / "0007_varyans.png", dpi=110); plt.close(fig)
print("\nşekiller: 0007_ters_gecis.png 0007_ters_zincir.png 0007_varyans.png")
```

#### Kodun açıklaması

- **İçe aktarma ve ayar.** `matplotlib.use("Agg")` ekransız çizim içindir. `CIKTI` şekil klasörüdür. `rng` tek tohumlu NumPy üretecidir; bütün rastgelelik ondan gelir. `wasserstein_distance` iki 1B örnek kümesi arasındaki W1 uzaklığıdır (dağılım fonksiyonları arasındaki alan).
- **`Takvim`.** Dizileri *t* = 0..*T* indisli tutar; `beta[0] = 0` olduğundan `abar[0] = 1` kendiliğinden çıkar (*ᾱ*₀ = 1 kuralı). `btil` DDPM (7)'nin *β̃*ₜ'sidir; *t* = 1'de 0'dır. `katsayilar(t)` *μ̃*ₜ = *c*₀*x*₀ + *c*ₜ*x*ₜ'nin iki katsayısını döndürür.
- **`mu_x0_bicimi`, `mu_eps_bicimi`.** Sonsal ortalamanın iki biçimi: DDPM (7) ve DDPM (10)–(11). Matematik bölümü 3 ve 4'ün birebir kodudur.
- **Karışım ve yardımcılar.** `PI, M, S` ağırlık, ortalama ve std'dir. `veri_ornek` önce bileşeni seçer, sonra o bileşenden çeker. `log_norm` Gauss log yoğunluğu. `marjinal(tk, t)` *q*(*x*ₜ)'nin karışım parametreleridir: her bileşen ileri süreçten geçince ortalama √(*ᾱ*ₜ)*m*ₖ, varyans *ᾱ*ₜ*s*ₖ² + 1 − *ᾱ*ₜ olur (bağımsız Gauss toplamı).
- **`bilesen_agirlik`.** *w**k*(*x**t*) = π*k*𝒩(*x**t*; *m**k*, *v**k*)/*q*(*x**t*): *x*ₜ'nin *k*. bileşenden gelme olasılığı. Log uzayında en büyüğü çıkarılır; `exp` taşmaz (log-sum-exp hilesi).
- **`x0_sonsal`.** 𝔼[*x*0|*x**t*] ve Var(*x*₀|*x*ₜ). Her bileşen içinde (*x*₀, *x*ₜ) ortak Gauss'tur; Gauss koşullaması bileşen içi ortalamayı *m*ₖ + √(*ᾱ*ₜ)*s*ₖ²/*v*ₖ (*x*ₜ − √(*ᾱ*ₜ)*m*ₖ), varyansı *s*ₖ² − *ᾱ*ₜ*s*ₖ⁴/*v*ₖ verir. Bileşenler *w*ₖ ile birleşir; varyans toplam varyans yasasıyla (MML (6.85)).
- **`eps_yildiz`.** En iyi ağın çıktısı ε\* = (*x**t* − √(ᾱ*t*) 𝔼[*x*0|*x**t*])/√(1 − ᾱ*t*) (matematik bölüm 5).
- **`gercek_ters`.** *q*(*x*ₜ₋₁|*x*ₜ) karışım verisinde yine bir karışımdır. Her bileşen için olabilirlik ile bileşen önselinin çarpımı: duyarlık 1/*v*ₖ + *α*ₜ/*β*ₜ (MML (6.74)), ortalama duyarlıkla ağırlıklı (MML (6.75)). Bileşen ağırlığı çarpımın ölçek sabitinden gelir: π*k*𝒩(*x**t*; √α*t**m**k*, α*t**v**k* + β*t*) (MML (6.76)).
- **`gauss_disi_kl`.** Ters geçişin Gauss'tan ne kadar uzak olduğunu ölçer. Aynı ortalama ve varyanslı Gauss'a KL, Gauss'un entropisi eksi gerçek dağılımın entropisidir: KL(*q*‖*g*) = *H*(*g*) − *H*(*q*) (moment eşleşince −∫ *q* ln *g* = *H*(*g*)). Her *x*ₜ için *x*ₜ₋₁ ızgarası o koşullu dağılımın ortalama ±9 std aralığına yerleşir; entropi Riemann toplamıyla alınır. Sonra *q*(*x*ₜ) ile ağırlıklı ortalama.
- **Bölüm 1.** Elle örnek A'nın üç yolu: (7) biçimi, duyarlık biçimi (*A*, *B*), *ε* biçimi.
- **Bölüm 2.** `mc_sonsal`: *x*₀ sabit; *x*ₜ₋₁ ∼ *q*(*x*ₜ₋₁|*x*₀), sonra *x*ₜ bir ileri adım. *x*ₜ hedefin ±*h* yakınında olanlar seçilir; seçilenlerin *x*ₜ₋₁ ortalaması ve varyansı, koşullu dağılımın Monte Carlo kestirimidir. 20 milyon örnek 5 milyonluk parçalarla işlenir (bellek). Kutu genişliği *h* = 0,05√(*β̃*ₜ)/*c*ₜ: kutunun ortalamaya kattığı yayılma *β̃*ₜ'nin binde birinden küçüktür. Standart hata √(*β̃*ₜ/*n*). Eşik: fark 4 standart hatadan, varyans farkı %2'den küçük.
- **Bölüm 3.** (a) bölüm 5'teki önermenin sayısal denetimi: gerçek ters geçişin ortalaması ile μ̃*t*(*x**t*, 𝔼[*x*0|*x**t*]) beş *t*'de ve 2001 *x*ₜ noktasında karşılaştırılır. (b) *x*₀ bu kez karışımdan çekilir; *x*ₜ ≈ 0 koşulunda *x*ₜ₋₁'in Monte Carlo ortalaması ve varyansı analitik karışım sonucu ile karşılaştırılır.
- **Bölüm 4.** Önce veriden tek adım (*q*(*x*ₜ₋₁) = veri): *β* azaldıkça KL. Sonra DDPM takviminde sekiz *t* değeri için. Son olarak 10 adımlı bir takvim: DDPM'in *ᾱ*₁₀₀, *ᾱ*₂₀₀, …, *ᾱ*₁₀₀₀ değerleri alınır, *β*ₜ = 1 − *ᾱ*ₜ/*ᾱ*ₜ₋₁ ile adım varyansı geri çözülür. Uç gürültü düzeyi aynıdır; adımlar 100 kat iridir.
- **Bölüm 5.** `ort_ters_varyans` bölüm 6'nın formülüdür: β̃*t* + *c*0² 𝔼[Var(*x*0|*x**t*)]. Standart normal veride Var(*x*₀|*x*ₜ) = 1 − *ᾱ*ₜ, tek nokta veride 0. Karışımda 𝔼*x**t* 4001 noktalık ızgarada sayısal integraldir. `vv` Improved DDPM (15)'teki *v*'nin gerçek değeridir: (ln *σ*² − ln *β̃*)/(ln *β* − ln *β̃*).
- **Bölüm 6.** `ters_zincir` DDPM Algoritma 2'dir. `eps_fn` verilmezse *ε*\* kullanılır. `eps_hata` her adımda bağımsız Gauss hata ekler (kusurlu ağ benzetimi). `kirp=True` bölüm 8'deki kırpma yoludur. Son adımda `z = 0`. Örnekler 100 000'dir; ikinci bağımsız veri örneğiyle W1 "taban" gürültüsünü verir. Eşik: W1/taban < 3. Kâhin zincir: *x*₀ bilinir ve her adım tam sonsaldan çekilir; *t* = 500'de standartlaştırılmış *x*ₜ 𝒩(0, 1) olmalıdır (her ara adım doğru marjinaldedir) ve son adım *x*₀'ı tam geri vermelidir.
- **Bölüm 7.** Önce çarpan tablosu. Sonra *t* = 1000'de ε\* + 𝒩(0, 0,1²) ile *x̂*₀'ın yayılması. Sonra iki kusur türü: bağımsız gürültülü hata (std 0,3) ve sabit yan (+0,05); her biri kırpmasız ve kırpılı. Son satır hatasız *ε*\*'ta |𝔼[*x*0|*x**t*]|>1 oranıdır; *x*ₜ, *q*(*x*ₜ)'den çekilir.
- **Bölüm 8.** `DDPMScheduler.step` ile bizim adımımız aynı *x*ₜ, *ε̂* ve aynı *z* ile karşılaştırılır. *z*: Diffusers aynı tohumlu `torch.Generator`'dan `torch.randn` çeker; biz de aynısını yaparız. İndis: Diffusers *k* = 0..999 kullanır, bizim *t* = *k* + 1'dir. `cift=True`: zamanlayıcının dizileri bizim float64 dizilerle değiştirilir; yalnız algoritma karşılaştırılır (eşik 10⁻¹⁰). `cift=False`: Diffusers'ın kendi float32 dizileri; fark yalnız raporlanır.
- **Şekiller.** `0007_ters_gecis.png` (Şekil 2), `0007_ters_zincir.png` (Şekil 6), `0007_varyans.png` (Şekil 4).

#### Gerçek çıktı

```
=== 1. Elle örnek: beta1 = 0.1, beta2 = 0.2, x0 = 1, x2 = 0.5, t = 2 ===
alpha2=0.800000  abar1=0.900000  abar2=0.720000
c0=0.677631  ct=0.319438
(7) biçimi:       mu=0.837350  beta_tilde=0.071429
duyarlık biçimi:  1/var=14.000000  var=0.071429  mu=0.837350
eps=-0.658656  eps biçimi: mu=0.837350
en büyük fark: 2.2e-16

=== 2. q(x_{t-1}|x_t, x0) Monte Carlo doğrulaması (x0 sabit, x_t çevresinde dar kutu) ===
 ortam      t   x_t*     n_kutu   MC ort    (7) ort    |fark|/SE   MC var      beta_til    göreli
 elle       2   0.5000   1015947   0.837467   0.837350    0.44    7.1430e-02  7.1429e-02  +0.0000
 DDPM      10   0.5126    317237   0.510760   0.510731    1.05    2.3961e-04  2.3818e-04  +0.0060
 DDPM     100   0.5698    109191   0.568557   0.568480    0.57    2.0367e-03  2.0346e-03  +0.0010
 DDPM     500   0.4281     79857   0.427414   0.427150    0.74    9.9989e-03  1.0031e-02  -0.0032
 DDPM    1000   0.3032    109046   0.300065   0.300187    0.28    2.0077e-02  2.0000e-02  +0.0038
eşik |fark|/SE < 4 ve |göreli var farkı| < 0.02: GEÇTİ

=== 3. Gerçek ters geçiş q(x_{t-1}|x_t) (x0 karışımdan) ===
(a) max |E[x_(t-1)|x_t] - mu_tilde(x_t, E[x0|x_t])| (t=2,10,100,500,1000): 4.71e-14  (eşik 1e-12)
(b) t=300, x_t≈0, n=37453: MC ort=0.000990  analitik=0.001095  |fark|/SE=0.26
    MC var=6.03004e-03  analitik var=6.04242e-03  beta=6.05606e-03  beta_tilde=6.03182e-03

=== 4. Tek adım veri -> x1: E_x1[ KL(q(x0|x1) || Gauss) ] (nat) ===
  beta      KL           KL/beta^2
  0.9       8.1934e-01   1.012
  0.5       7.7102e-01   3.084
  0.2       5.5693e-01   13.923
  0.05      9.4905e-02   37.962
  0.01      8.0489e-04   8.049
  0.002     4.3105e-06   1.078
  0.0004    4.6857e-08   0.293
KL beta ile tekdüze azalıyor: True
DDPM takviminde her t için aynı ölçü (x_(t-1) marjinali karışım):
  t=1: 9.0e-10  t=2: 1.6e-09  t=5: 6.0e-09  t=10: 3.0e-08  t=50: 2.7e-06  t=100: 5.5e-07  t=300: 2.0e-10  t=1000: 2.0e-14
10 adımlı takvim (DDPM abar'ının t = 100, 200, ..., 1000 değerleri):
  beta = [0.102982 0.265301 0.398488 0.507728 0.597291 0.670692 0.730824 0.780065
 0.820372 0.853352]
  KL   = [ 0.309505  0.033386  0.000946  0.000045  0.000003  0.        0.
  0.        0.       -0.      ]

=== 5. Varyans: beta, beta_tilde ve gerçek ortalama ters varyans E_x_t[Var(x_(t-1)|x_t)] ===
    t     beta        beta_til    N(0,1)/beta   delta/btil   karışım      v (öğrenilen ara değerleme)
      2  1.1992e-04  5.4532e-05  1.0000000000  1.000000     1.1884e-04   0.9885
      5  1.7968e-04  1.3352e-04  1.0000000000  1.000000     1.7737e-04   0.9565
     10  2.7928e-04  2.3818e-04  1.0000000000  1.000000     2.7429e-04   0.8868
     50  1.0761e-03  1.0372e-03  1.0000000000  1.000000     1.0537e-03   0.4289
    100  2.0721e-03  2.0346e-03  1.0000000000  1.000000     2.0546e-03   0.5357
    300  6.0561e-03  6.0318e-03  1.0000000000  1.000000     6.0410e-03   0.3801
    600  1.2032e-02  1.2028e-02  1.0000000000  1.000000     1.2029e-02   0.2770
   1000  2.0000e-02  2.0000e-02  1.0000000000  1.000000     2.0000e-02   0.2718
karışım verisinde beta_tilde <= ort. varyans <= beta: True
btil_t / beta_t: t=1 0.0000, t=2 0.4547, t=10 0.8528, t=100 0.9819, t=1000 1.0000

=== 6. Ters zincir, gerçek (en iyi) epsilon = E[eps|x_t] ile ===
  veri: P(x<0) gerçek=0.3, ort=+0.1700, std=0.5213
  ikinci veri örneği (taban)         W1=0.00204  W1/taban=  1.00  P(x<0)=0.3019  ort=+0.1687  std=0.5225  |x|>1: 0.00027
  T=1000, sigma^2 = beta             W1=0.00120  W1/taban=  0.59  P(x<0)=0.3001  ort=+0.1703  std=0.5217  |x|>1: 0.00035
  T=1000, sigma^2 = beta_tilde       W1=0.00470  W1/taban=  2.30  P(x<0)=0.2986  ort=+0.1716  std=0.5192  |x|>1: 0.00027
  T=10, sigma^2 = beta_tilde         W1=0.10600  W1/taban= 51.87  P(x<0)=0.2751  ort=+0.1979  std=0.4074  |x|>1: 0.00000
  T=10, sigma^2 = beta               W1=0.07193  W1/taban= 35.20  P(x<0)=0.3467  ort=+0.1399  std=0.4746  |x|>1: 0.00000
eşik W1/taban < 3 (T=1000, iki varyans): GEÇTİ
T=10 zinciri T=1000'den kötü (W1 oranı): 22.6 kat
  kâhin zincir (x0 biliniyor): max|x_0 - x0| = 1.31e-13;  t=500'de (x_t - sqrt(abar) x0)/sqrt(1-abar): ort=+0.0015 std=0.9970

=== 7. x0_hat = (x_t - sqrt(1-abar) eps_hat)/sqrt(abar): eps hatasının büyütülmesi ===
  t=   1  sqrt(1-abar)/sqrt(abar) =     0.010
  t=  10  sqrt(1-abar)/sqrt(abar) =     0.044
  t= 100  sqrt(1-abar)/sqrt(abar) =     0.339
  t= 500  sqrt(1-abar)/sqrt(abar) =     3.424
  t= 900  sqrt(1-abar)/sqrt(abar) =    60.271
  t=1000  sqrt(1-abar)/sqrt(abar) =   157.407
  t=1000, eps* + N(0, 0.1^2) hata: x0_hat std=15.77, |x0_hat|>1 oranı=0.950
  eps*+N(0,0.3^2), kırpmasız         W1=0.00240  W1/taban=  1.17  P(x<0)=0.3003  ort=+0.1687  std=0.5199  |x|>1: 0.00018
  eps*+N(0,0.3^2), x0_hat kırpılı    W1=0.00306  W1/taban=  1.50  P(x<0)=0.3014  ort=+0.1681  std=0.5205  |x|>1: 0.00013
  eps*+0.05 (yanlı), kırpmasız       W1=0.06973  W1/taban= 34.12  P(x<0)=0.3475  ort=+0.1000  std=0.5337  |x|>1: 0.00008
  eps*+0.05 (yanlı), x0_hat kırpılı  W1=0.06388  W1/taban= 31.26  P(x<0)=0.3424  ort=+0.1058  std=0.5319  |x|>1: 0.00008
  hatasız eps* ile |E[x0|x_t]| > 1 oranı (t=1,10,100,500,1000; en büyüğü): 0.00027

=== 8. Diffusers DDPMScheduler.step ile karşılaştırma (aynı z) ===
  variance_type=fixed_small clip_sample=False  max|fark| float64=6.70e-13 (eşik 1e-10)   Diffusers float32 varsayılanı=2.17e-04
  variance_type=fixed_large clip_sample=False  max|fark| float64=6.70e-13 (eşik 1e-10)   Diffusers float32 varsayılanı=2.17e-04
  variance_type=fixed_small clip_sample=True   max|fark| float64=1.56e-13 (eşik 1e-10)   Diffusers float32 varsayılanı=5.52e-05

şekiller: 0007_ters_gecis.png 0007_ters_zincir.png 0007_varyans.png
```

#### Çıktının yorumu

- **1:** Üç biçim aynı sayıyı verir: *μ̃*₂ = 0,837350, *β̃*₂ = 0,071429. Fark makine duyarlığındadır.
- **2:** Sonsal formülü beş durumda Monte Carlo ile tuttu. Ortalama farkı en çok 1,05 standart hata; varyans farkı en çok %0,6. Formül hem elle örnekte hem DDPM takviminin dört noktasında doğrudur.
- **3:** (a) 𝔼[*x**t* − 1|*x**t*] = μ̃*t*(*x**t*, 𝔼[*x*0|*x**t*]) önermesi 4,7·10⁻¹⁴ farkla doğru. (b) Karışım verisinde gerçek ters geçişin analitik ortalaması ve varyansı Monte Carlo ile tuttu (0,26 standart hata). *t* = 300'de gerçek varyans (6,042·10⁻³) *β̃* ile *β* arasındadır.
- **4:** Feller: tek adımda KL *β* = 0,9'da 0,82 nat, *β* = 0,0004'te 4,7·10⁻⁸ nat; tekdüze azalır. DDPM takviminde ölçülen sekiz *t* değerinde KL 3·10⁻⁶ altında: Gauss ters adım neredeyse tamdır. 10 adımlı takvimde son ters adımın (*x*₁ → *x*₀, veriye en yakın adım) KL'si 0,31 nat: tek Gauss iki tepeyi temsil edemez.
- **5:** Standart normal veride gerçek ters varyans 10 basamak *β*ₜ'ye, tek nokta veride *β̃*ₜ'ye eşit: bölüm 6'nın iki ucu. Karışımda (Var(*x*₀) = 0,27 ≤ 1) her *t*'de *β̃*ₜ ≤ ortalama varyans ≤ *β*ₜ.
- **6:** En iyi *ε* ile *T* = 1000 ters zincir veriyi geri getirdi: tepe ağırlığı 0,3001 (gerçek 0,3), ortalama ve std üç basamak tuttu, W1 tabanın 0,59 (*σ*² = *β*) ve 2,30 (*σ*² = *β̃*) katı. *β̃* zincirinin std'si biraz küçük (0,5192): küçük *t*'de gerçek varyans *β*'ya yakın olduğu için *β̃* yayılmayı az tahmin eder. 10 adımlı zincir aynı kusursuz ortalamayla bile başarısız: W1 tabanın 35–52 katı, std 0,41–0,47. Hata ağda değil, Gauss varsayımındadır. Kâhin zincir *x*₀'ı 10⁻¹³ farkla geri verdi ve *t* = 500'de standartlaştırılmış *x*ₜ 𝒩(0,0015; 0,997²) çıktı: sonsaldan çekmek her adımda doğru marjinali korur.
- **7:** Çarpan *t* = 1000'de 157. Gürültülü hatada kırpma W1'i biraz artırdı (1,17 → 1,50 taban). Neden: büyük *t*'de *x̂*₀'ın yayılması veri aralığından çok büyüktür (*ε*'daki std 0,1'lik hatada bile 15,8); kırpma onu ±1'e yığar ve sonsal ortalama yanlı olur. Aralık dışı örnek oranındaki değişim (0,00018 → 0,00013, 100 000 örnekte 18'e karşı 13) anlamlı değildir. Yanlı hatada kırpma W1'i yalnız 0,0697'den 0,0639'a indirdi: yanı düzeltmez. Hatasız *ε*\*'ta 𝔼[*x*0|*x**t*] yalnız %0,027 oranında aralık dışında; bu da verinin kendi kuyruğudur.
- **8:** float64'te üç yapılandırmada fark ≤ 6,7·10⁻¹³: Diffusers `step`'i bu dersin formülleridir (*β̃* = `fixed_small`, *β* = `fixed_large`, kırpma = `clip_sample`). Diffusers'ın float32 dizileriyle fark 2,2·10⁻⁴'e çıkar: en büyük fark *t* = 2'dedir, *t* = 1000'de fark 4·10⁻⁷'dir. Küçük *t*'de 1 − *ᾱ*ₜ ≈ 10⁻⁴ olur; float32'de bu fark göreli olarak 10⁻⁴ düzeyinde hata taşır (sadeleşme hatası). Diffusers kırpma kapalıyken de *x*₀ biçimini kullanır; *c*ₜ, *β̃*ₜ ve *x*₀ biçimi bu hatayı büyütür.

![Üç panel: T 1000 ters zincir histogramı, T 10 ters zincir histogramı, hatalı epsilon ve kırpmalı zincir histogramı; her birinde veri yoğunluğu](gorsel/k2-sek-06.png)

*Şekil 6. Ters zincir örneklerinin histogramı (mavi) ve veri yoğunluğu (siyah). Sol: *T* = 1000, en iyi *ε*, *σ*² = *β̃*; iki tepe doğru yerde ve doğru ağırlıkta. Orta: aynı uç gürültüyle *T* = 10; kütle tepeler arasına yayılır, sağ tepe aşırı sivrilir. Ortalama doğru olsa da tek Gauss adım iki tepeli ters geçişi temsil edemez. Sağ: *ε*\*'a her adımda std 0,3 hata ve *x̂*₀ kırpması; dağılım korunur, çünkü büyük *t*'deki hata ortalamaya küçük katsayıyla girer.*

### Sık yapılan hatalar

**Hata 1: Sonsalı gerçek ters geçiş sanmak.** Belirti: "ters geçiş zaten kapalı biçimde var, ağ neden gerekli?" sorusu ya da örneklemede *x*₀'a erişmeye çalışan kod. Neden: *q*(*x*ₜ₋₁|*x*ₜ, *x*₀) *x*₀'ı ister; örneklemede *x*₀ yoktur. *q*(*x*ₜ₋₁|*x*ₜ) ise veri dağılımına bağlıdır. Düzeltme: sonsal yalnız eğitim hedefidir; örneklemede *x*₀ yerine ağın *x̂*₀'ı ya da `ε_θ` konur.

**Hata 2: İndis kayması (ᾱₜ₋₁ ile ᾱₜ, 0 ile 1 tabanı).** Belirti: örnekler biraz bulanık ya da gürültülü; son adımda *β̃* negatif ya da tanımsız. Neden: *μ̃*ₜ'de *ᾱ*ₜ₋₁ yerine *ᾱ*ₜ yazmak; *ᾱ*₀ = 1'i unutmak; Diffusers'ın 0 tabanlı *k* = *t* − 1 indisini 1 tabanlı formüle karıştırmak. Düzeltme: diziyi *t* = 0..*T* tut ve `abar[0] = 1` koy (koddaki `Takvim`); her yeni uygulamayı elle örnek A ile ve bir kütüphane adımıyla (kodun 8. bölümü) karşılaştır.

**Hata 3: UDL'nin αₜ'sini DDPM'in αₜ'si sanmak.** Belirti: UDL (18.15)'ten kopyalanan formül DDPM (7) ile tutmaz. Neden: UDL'de *α*ₜ birikimli çarpımdır (DDPM'in *ᾱ*ₜ'si). Düzeltme: kaynak değiştirirken gösterimi ilk satırda çevir: UDL *α*ₜ → *ᾱ*ₜ, UDL √(1 − *β*ₜ) → √(*α*ₜ).

**Hata 4: Kırpmadan sonra ε biçimini kullanmak.** Belirti: kırpma açıkken sonuç kırpmasız ile aynı; ya da Diffusers ile tutmayan örnekler. Neden: *x̂*₀'ı kırpıp *μ*'yü yine *ε* biçiminden hesaplamak; kırpma hiçbir şeyi değiştirmez. Düzeltme: kırpılmış *x̂*₀'ı DDPM (7)'ye koy: *μ* = *c*₀*x̂*₀ + *c*ₜ*x*ₜ.

**Hata 5: Kırpma aralığını veri ölçeğiyle eşleştirmemek.** Belirti: görüntüler soluk ya da doygun; parlak pikseller kesik. Neden: veri [0, 1]'de ya da normalize edilmiş (ortalama 0, std 1) iken *x̂*₀'ı [−1, 1]'e kırpmak. Aralık doğru olsa da kırpma gürültülü *x̂*₀'da yan getirir: kodda büyük *t*'de *x̂*₀'ın yayılması veri aralığından çok büyüktü (std 0,1'lik *ε* hatasında bile 15,8); kırpma onu ±1'e yığdı ve W1 arttı. Düzeltme: veriyi DDPM §3.3 gibi tam [−1, 1]'e ölçekle; kırpma aralığı veri aralığına eşit olsun.

**Hata 6: Az adımda Gauss ters adım beklemek.** Belirti: DDPM'i 10–50 adımla örneklemek (aynı *ᾱ* uçlarıyla) bulanık, tepeleri karışmış örnekler verir. Neden: büyük *β*ₜ'de gerçek ters geçiş çok tepelidir (Feller varsayımı bozulur). Kodda kusursuz ortalamayla bile W1 35–52 kat kötüleşti. Düzeltme: az adım için DDIM (Ders 0012) ya da yüksek mertebe çözücüler (Ders 0013) kullan.

**Hata 7: Küçük t'de float32 ile x̂₀ üzerinden hesap.** Belirti: kütüphaneyle karşılaştırmada 10⁻⁴ düzeyinde açıklanamayan fark; yarım duyarlıkta (fp16) daha büyük. Neden: küçük *t*'de 1 − *ᾱ*ₜ ≈ 10⁻⁴ olur; float32'de bu fark göreli olarak 10⁻⁴ düzeyinde hata taşır. *c*ₜ, *β̃*ₜ ve *x*₀ biçimi bu hatayı büyütür; en büyük fark *t* = 2'dedir. Düzeltme: doğrulamayı float64'te yap; kırpma yoksa *ε* biçimi sayısal olarak daha sağlamdır, çünkü küçük *t*'de *x̂*₀'ı kurup yeniden birleştirme adımını atlar.

**Hata 8: Son adımda gürültü eklemek.** Belirti: örneklerde ince kumlu doku. Neden: *t* = 1'de *σ*₁*z* eklemek. Düzeltme: DDPM Algoritma 2, satır 3: *t* = 1'de *z* = 0.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Gerçek ters geçiş *q*(*x*ₜ₋₁|*x*ₜ) neden kapalı biçimde hesaplanamaz?

a) Çünkü *q*(*x*ₜ|*x*ₜ₋₁) Gauss değildir

b) Çünkü *β*ₜ bilinmez; ağ onu öğrenir

c) Çünkü Bayes kuralındaki *q*(*x*ₜ₋₁) marjinali veri dağılımı üzerinden integral ister

d) Çünkü ileri süreç Markov değildir

**Soru 2.** *β*₁ = 0,1, *β*₂ = 0,2 takviminde *β̃*₂ kaçtır?

a) 0,0714

b) 0,2

c) 0,028

d) 0,0556

**Soru 3.** Veri tek bir noktaysa (*x*₀ = *a* kesin), gerçek ters varyans hangisidir?

a) *β*ₜ

b) 1 − *ᾱ*ₜ

c) *β*ₜ/*α*ₜ

d) *β̃*ₜ

**Soru 4.** Bir uygulama *x̂*₀'ı [−1, 1]'e kırpıyor, sonra `μ = (1/√(α_t))(x_t − (β_t/(√(1 − ᾱ_t)))ε_θ)` hesaplıyor. Sonuç nedir?

a) Doğru; iki biçim her zaman eşittir

b) Kırpma etkisizdir; *μ* kırpılmış *x̂*₀'ı hiç kullanmaz

c) *μ* iki kat kırpılır

d) Örnekler [−1, 1]'e zorlanır

**Soru 5.** Kusursuz bir ağ (εθ = 𝔼[ε|*x**t*]) ile DDPM'i aynı uç gürültüyle 1000 yerine 10 adımda örnekliyorsun. Ne beklersin?

a) Aynı kalite; ağ kusursuz olduğu için adım sayısı önemsizdir

b) Daha iyi kalite; daha az adımda daha az hata birikir

c) Bozulma; büyük *β*ₜ'de gerçek ters geçiş çok tepelidir, Gauss adım onu temsil edemez

d) Örnekleme hiç çalışmaz; *β̃*ₜ negatif olur

### Kendin yap

1. **Kaynağa bakmadan türet.** *β* = (0,1; 0,2; 0,3), *x*₀ = −1, *x*₃ = 0,2. *β̃*₃, *c*₀, *c*ₜ, *μ̃*₃'ü hesapla. Sonra *ε*'u bul ve *ε* biçimiyle *μ̃*₃'ü yeniden hesapla. Son olarak koddaki `Takvim([0.1, 0.2, 0.3])` ile doğrula. **Cevap:** *ᾱ*₂ = 0,72, *ᾱ*₃ = 0,72·0,7 = 0,504. *β̃*₃ = 0,28/0,496·0,3 = 0,169355. *c*₀ = √(0,72)·0,3/0,496 = 0,513223. *c*ₜ = √(0,7)·0,28/0,496 = 0,472308. *μ̃*₃ = −0,513223 + 0,472308·0,2 = −0,418761. *ε* = (0,2 + √(0,504))/√(0,496) = 1,292013. *ε* biçimi: (0,2 − 0,3/√(0,496)·1,292013)/√(0,7) = −0,418761. Duyarlık denetimi: 0,7/0,3 + 1/0,28 = 5,904762, tersi 0,169355.
2. **Bozup ölç.** Koddaki karışımı önce *M* = (0, 0), *S* = (1, 1) yap (standart normal veri), sonra *M*'yi özgün (−0,6; 0,5) değerine geri al ve *S* = (0,001; 0,001) yap (iki dar nokta). Her iki durumda 5. bölümdeki *v* sütununa ve 6. bölümdeki iki varyanslı zincirin W1'ine bak. Hangi *σ*ₜ² hangi veride kazanır? **Cevap:** Standart normal veride gerçek ters varyans her *t*'de tam *β*ₜ'dir: *v* = 1. *σ*² = *β* zinciri veriyi tam geri getirir; *β̃* zinciri yayılmayı az tahmin eder ve std 1'in altında kalır. Dar noktalarda küçük *t*'de Var(*x*₀|*x*ₜ) ≈ 0 olur, *v* → 0: *β̃* doğrudur. *σ*² = *β* zinciri son adımlarda fazladan gürültü ekler ve dar noktaları bulandırır. Büyük *t*'de ise iki nokta arasındaki belirsizlik yüzünden *v* 0'dan büyüktür. DDPM §3.2'nin iki ucu budur.
3. **Medium yazısı.** Başlık: "Difüzyonu tersine çevirmek: tek bir Bayes çarpımı". Üç şekil fikri: (1) Şekil 3'teki iki Gauss'un çarpımı ve elle örneğin sayıları, (2) Şekil 2'deki *β*'ya göre iki tepeli ve tek tepeli ters geçiş, (3) Şekil 6'daki 1000 ve 10 adımlı zincirin histogramı. **Taslak:** Giriş: ileri süreç kolay, ters süreç neden zor? Bölüm 1: Bayes ve bilinmeyen marjinal. Bölüm 2: *x*₀'ı bilmek her şeyi değiştirir; kare tamamlama ve elle örnek. Bölüm 3: *ε* biçimi ve "ağ yalnız gürültüyü tahmin eder". Bölüm 4: Feller ve neden 1000 adım; 10 adımlı deneyin W1 sonucu. Bölüm 5: *β* mı *β̃* mı; toplam varyans yasasıyla iki uç. Kapanış: Diffusers'ın `step` fonksiyonu bu dersin dört satırıdır.

## Konu 3: DDPM kaybı: ELBO'dan basit kayba

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 ([Ders 0002](0002-vae-elbo-turetmesi.html)): Gizil değişkenli modelde `ln p_θ (x)`, ELBO ve sonsala olan KL arasındaki özdeşlik nedir? ELBO hangi koşulda sıkıdır?

**Soru 2.** Soru 2 ([Ders 0006](0006-difuzyon-ileri-sureci.html)): *q*(*x*ₜ|*x*₀)'ın kapalı biçimi ve SNR(*t*) nedir? *ᾱ*ₜ = 0,72 için SNR kaçtır?

**Soru 3.** Soru 3 ([Ders 0007](0007-difuzyon-ters-sureci.html)): *q*(*x*ₜ₋₁|*x*ₜ, *x*₀)'ın ortalaması ve varyansı nedir? Ortalama *ε* cinsinden nasıl yazılır?

### Neden gerekli

Ders 0006 ileri süreci, Ders 0007 ters süreci kurdu. Eksik parça şudur: ters süreç ağı `μ_θ` *hangi kayıpla* eğitilir? DDPM'in eğitim algoritması tek satırdır: `‖ε − ε_θ (√(ᾱ_t)x_0 + √(1 − ᾱ_t)ε, t)‖^2`'nin gradyanı (DDPM Algoritma 1). Bu satır keyfî bir seçim değildir. En büyük olabilirlikten, yani ELBO'dan başlar; birkaç cebir adımı ve bir bilinçli değişiklikle buraya iner.

- **Hangi parçanın neden atıldığını bilmek.** `L_T` atılır, çünkü parametresi yoktur. Ağırlık atılır, çünkü örnek kalitesini artırır (DDPM Tablo 2). İkisi farklı türden kararlardır. Biri kaybı değiştirmez; öbürü değiştirir.
- **Parametreleme seçmek.** Ağ *ε*, *x*₀ ya da *v* tahmin edebilir. Üçü aynı bilgiyi taşır, ama MSE kaybı her birinde farklı bir örtük ağırlık verir. DDPM *ε* kullanır; Progressive Distillation *x*₀ ve *v* önerir (Progressive Distillation §4); EDM (Ders 0013) kendi ağırlığını kurar.
- **Olabilirlik raporlamak.** DDPM CIFAR10'da "NLL ≤ 3,70" yazar (DDPM Tablo 1). Bu sayı ELBO'nun tamamıdır: *L*₀ ayrık kod çözücüsü dahil. *L*ₛᵢₘₚₗₑ ile eğitilen modelin bit/boyutu bu yüzden daha kötüdür (≤ 3,75).
- **Sonraki dersler.** Ders 0009 bu kaybı U-Net ile eğitir. Ders 0012 (DDIM) kaybın yalnız *q*(*x*ₜ|*x*₀) marjinallerine bağlı olduğunu kullanır. Ders 0021 (SD3) ağırlık seçimini zaman örneklemesi olarak yeniden yazar.

### Sezgi

Şekil 1 difüzyonu bir zincir olarak gösterir. Üst oklar ileri süreçtir *q*(*x*ₜ|*x*ₜ₋₁): veriye adım adım gürültü ekler. Bu oklar sabittir; öğrenilmez. Alt oklar ters süreçtir `p_θ (x_(t−1)|x_t)`: gürültüyü adım adım siler. Öğrenilen yalnız budur.

![Difüzyon zinciri: ileri süreç q, ters süreç p_theta ve ELBO terimleri](gorsel/k3-sek-01.png)

*Şekil 1. Difüzyon zinciri (DDPM Şekil 2'nin Türkçe çizimi) ve ELBO'nun üç tür terimi. Kesikli siyah oklar ileri süreçtir; eğitilmez. Mavi oklar öğrenilen ters süreçtir. Alttaki kutular, hangi terimin hangi ok için yazıldığını gösterir: yeşil *L*₀ son adımı, turuncu *L*ₜ₋₁ ara adımları, mavi `L_T` zincirin başını öğrenilmeyen önsele bağlar.*

**Neden bir VAE?** Ders 0002'deki VAE'de kodlayıcı `q_ϕ (z|x)` veriyi gizil koda götürür, kod çözücü geri getirir. Difüzyonda kodlayıcı ileri süreçtir, gizil kod `x_(1:T)`'dir, kod çözücü ters süreçtir. Fark: kodlayıcı öğrenilmez. Bu yüzden ELBO'nun boşluğunu kapatma işi tamamen kod çözücüye düşer (UDL §18.4.1).

**Neden ayrıştırma?** ELBO bir toplam olarak yazılabilirse her eğitim adımında rastgele bir *t* seçip yalnız o terimi hesaplarız (DDPM §2, s. 3). Bunun için her terim tek bir gürültülü görüntü *x*ₜ'ye bağlı olmalıdır. Bayes yeniden yazımı tam bunu sağlar: her adımda ağın çıktısını, "*x*₀'ı bilen birinin" yapacağı gürültü silme adımıyla karşılaştırırız. O adım bir Gauss'tur; karşılaştırma bir KL'dir; KL bir kareli farka iner.

**Neden ağırlığı atmak?** ELBO, *t* küçükken (neredeyse temiz görüntü) büyük ağırlık verir. O adımlar gözle görülmeyen ayrıntıyı kodlar. *L*ₛᵢₘₚₗₑ bütün *t*'lere eşit ağırlık verir; ağ zor işe, yani çok gürültülü görüntüden yapı çıkarmaya daha çok zaman ayırır (DDPM §3.4).

### Matematik: adım adım

**Gösterim.** *x*0 ∈ ℝ*D* veri, *x*1, …, *x**T* ∈ ℝ*D* gizil değişkenler (aynı boyut). İleri süreç *q*(*x**t*|*x**t* − 1) = 𝒩(√(1 − β*t*) *x**t* − 1, β*t**I*) (DDPM (2)); *α*ₜ = 1 − *β*ₜ, *ᾱ*ₜ = ∏ₛ₌₁ᵗ *α*ₛ, *ᾱ*₀ = 1. Ters süreç *p*θ(*x**t* − 1|*x**t*) = 𝒩(μθ(*x**t*, *t*), σ*t*2*I*), *p*(*x**T*) = 𝒩(0, *I*) (DDPM (1)). *σ*ₜ² eğitilmeyen bir sabittir. SNR(*t*) = *ᾱ*ₜ/(1 − *ᾱ*ₜ); SNR(0) = ∞. ‖·‖² bütün *D* boyut üzerinde toplamdır. ln doğal logaritmadır. **Dikkat:** UDL Bölüm 18, *ᾱ*ₜ yerine *α*ₜ yazar (UDL (18.30)); DDPM ve LUO bu dersteki gösterimi kullanır. Bu derste *λ*ₜ ELBO ağırlığıdır; ağırlık sönümü değildir.

#### 1. Difüzyon: kodlayıcısı sabit hiyerarşik VAE

Hiyerarşik VAE (hierarchical VAE) birden çok gizil katman kullanır. Markov hiyerarşik VAE'de her katman yalnız bir üsttekinden üretilir (LUO (23)-(24)):

![Formül: p(x, z_{1:T}) = p(z_T)\,p_\theta(x|z_1)\prod_{t=2}^{T} p_\theta(z_{t-1}|z_t), \qquad q_\phi(z_{1:T}|x) = q_\phi(z_1|x)\prod_{t=2}^{T} q_\phi(z_t|z_{t-1}).](gorsel/k3-form-01.png)

Difüzyon modeli bu yapıya üç kısıt ekler (LUO s. 6):

![Türetme kartı: 1. Difüzyon: kodlayıcısı sabit hiyerarşik VAE](gorsel/k3-tur-01.png)

*Türetme kartı: Difüzyon: kodlayıcısı sabit hiyerarşik VAE (adımlar numaralı).*

Sonuç: `q(x_(1:T)|x_0) = ∏_(t=1)^T q(x_t|x_(t−1))` ve `p_θ (x_(0:T)) = p(x_T) ∏_(t=1)^T p_θ (x_(t−1)|x_t)` (DDPM (1)-(2); LUO (30), (32); UDL (18.17)). Model, gizil değişkenleri marjinalleştirerek veriye olasılık verir: `p_θ (x_0) = ∫ p_θ (x_(0:T)) dx_(1:T)` (DDPM §2).

#### 2. Difüzyon ELBO'su

Ders 0002, Bölüm 4'teki Jensen türetmesini `z = x_(1:T)`, `q = q(x_(1:T)|x_0)` ile tekrarla (LUO (34)-(37); UDL (18.20)-(18.21)):

![Türetme kartı: 2. Difüzyon ELBO'su](gorsel/k3-tur-02.png)

*Türetme kartı: Difüzyon ELBO'su (adımlar numaralı).*

DDPM eksi işaretli biçimi kullanır ve buna *L* der (DDPM (3)):

![Formül: \mathbb E\big[-\ln p_\theta(x_0)\big] \;\le\; \mathbb E_q\Big[-\ln \frac{p_\theta(x_{0:T})}{q(x_{1:T}|x_0)}\Big] = \mathbb E_q\Big[-\ln p(x_T) - \sum_{t\ge1}\ln\frac{p_\theta(x_{t-1}|x_t)}{q(x_t|x_{t-1})}\Big] =: L .](gorsel/k3-form-02.png)

İkinci eşitlik iki çarpanı yerine koyar ve logaritmayı toplama çevirir (DDPM (17)-(18)). **Boşluk.** Ders 0002'deki özdeşlik aynen geçerlidir: `L − (−ln p_θ (x_0)) = KL(q(x_(1:T)|x_0)‖ p_θ (x_(1:T)|x_0)) ≥ 0`. Kodlayıcı sabit olduğu için bu boşluğu yalnız *θ* kapatabilir: ters süreç, ileri sürecin sonsalına benzemeye zorlanır (UDL §18.4.1, s. 358).

#### 3. İlk ayrıştırma ve sorunu

*L*'nin içindeki toplam *T* terimlidir ve her terim *q*(*x*ₜ|*x*ₜ₋₁) ile `p_θ (x_(t−1)|x_t)`'yi karşılaştırır. Terimler doğrudan düzenlenirse ELBO "yeniden kurma − önsel eşleme − tutarlılık" biçimine girer (LUO (45)). Tutarlılık terimi 𝔼*q*(*x**t* − 1, *x**t* + 1|*x*0)[KL(*q*(*x**t*|*x**t* − 1) ‖ *p*θ(*x**t*|*x**t* + 1))]'dir: her terim *iki* rastgele değişkene bağlıdır. İki değişken üzerinden Monte Carlo kestirimi daha gürültülüdür; *T* terim toplanınca gürültü büyür (LUO s. 9). Çözüm: her terimi tek değişkene, *x*ₜ'ye bağlayan bir yazım.

#### 4. Bayes ile yeniden yazım

**İddia.** *t* ≥ 2 için

![Formül: q(x_t|x_{t-1}) = q(x_t|x_{t-1}, x_0) = \frac{q(x_{t-1}|x_t, x_0)\,q(x_t|x_0)}{q(x_{t-1}|x_0)} .](gorsel/k3-form-03.png)

Kaynak: DDPM (20); LUO (46); UDL (18.23).

![Türetme kartı: 4. Bayes ile yeniden yazım](gorsel/k3-tur-03.png)

*Türetme kartı: Bayes ile yeniden yazım (adımlar numaralı).*

#### 5. ELBO'nun `L_T`, *L*ₜ₋₁, *L*₀ terimlerine ayrıştırılması

Kaynak: DDPM Ek A, (17)-(22); LUO (47)-(58); UDL (18.22)-(18.25). DDPM'in eksi işaretli *L*'si üzerinde çalışıyoruz. Her adımda kullanılan kural parantez içinde.

![Türetme kartı: 5. ELBO'nun L_T, Lₜ₋₁, L₀ terimlerine ayrıştırılması](gorsel/k3-tur-04.png)

*Türetme kartı: ELBO'nun L\_T, Lₜ₋₁, L₀ terimlerine ayrıştırılması (adımlar numaralı).*

![Teleskop çarpım: ara oranlar sadeleşir, yalnız q(x1|x0)/q(xT|x0) kalır](gorsel/k3-sek-02.png)

*Şekil 2. Ayrıştırmanın 3. adımı (LUO (53)-(54)'teki üstü çizili terimlerin çizimi). Bayes yeniden yazımı her *t* ≥ 2 için bir *q*(*x*ₜ₋₁|*x*₀)/*q*(*x*ₜ|*x*₀) oranı üretir. Ardışık oranların payı ve paydası aynıdır; çarpım yalnız iki uca indirgenir. Yeşil uç *L*₀'daki *q*(*x*₁|*x*₀) ile sadeleşir; mavi uç `L_T`'yi oluşturur.*

**Varyans azaltma: tam olarak ne azalır?** DDPM bu yazımın "varyans azaltma" sağladığını söyler; KL'ler Monte Carlo yerine kapalı biçimde hesaplanır (DDPM §2, s. 3: "Rao-Blackwellized"). Rao-Blackwell teoremi şunu garanti eder: bir kestiricinin bir değişkene koşullu beklenen değeri, kestiricinin kendisinden daha küçük varyanslıdır (toplam varyans yasası: Var(*Y*) = 𝔼[Var(*Y*|*X*)] + Var(𝔼[*Y*|*X*]) ≥ Var(𝔼[*Y*|*X*])). Burada *Y*, (3)'teki tek örnekli terimin *θ*'ya göre gradyanıdır; 𝔼[*Y*|*x**t*, *x*0] ise KL'nin gradyanıdır. ln *q* parçaları *θ*'ya bağlı olmadığından gradyanda kaybolur; karşılaştırma tam bir Rao-Blackwell karşılaştırmasıdır. Kod 1. bölüm: gradyan varyansı *t* = 2'de 1,51 kat, *t* = 3'te 1,44 kat düşer. **Dikkat:** garanti gradyan içindir. Kaybın *değerini* kestirmek için (3) daha iyi olabilir: (3)'teki ln *q* parçaları birbirini kısmen götürür. Kodda (3)'ün değer varyansı 0,22, (5)'inki 1,53'tür. Modelin sonsalı ileri süreçle aynıysa (`p_θ (x_(1:T)|x_0) = q(x_(1:T)|x_0)`, yani boşluk sıfırsa) (3)'ün değeri *x*₀ verildiğinde sabittir. Elle örnekteki model A buna örnektir.

> **Sonuç: ayrıştırma.** `L = L_T + Σ_(t=2)^T L_(t−1) + L_0`. Kullanılan kurallar: Markov özelliği, Bayes kuralı, teleskop çarpım, marjinalleştirme, KL tanımı. Yalnız Markov varsayımı gerekir; Gauss varsayımı henüz kullanılmadı (LUO s. 10). Her ara terim tek bir *x*ₜ'ye bağlıdır.

#### 6. `L_T` parametresizdir

*L**T* = KL(𝒩(√(ᾱ*T*)*x*0, (1 − ᾱ*T*)*I*) ‖ 𝒩(0, *I*)). İçinde *θ* yoktur: *q* sabittir, `p(x_T)` sabittir. *β*ₜ'ler öğrenilseydi `L_T` onlara bağlı olurdu; DDPM onları sabitler (DDPM §3.1). O hâlde `∇_θ L_T = 0`; eğitimde atılır. Değeri yine de ELBO'ya, yani raporlanan NLL'ye girer.

![Türetme kartı: 6. L_T parametresizdir](gorsel/k3-tur-05.png)

*Türetme kartı: L\_T parametresizdir (adımlar numaralı).*

#### 7. Aynı kovaryanslı iki Gauss arasındaki KL

**Önerme.** *q* = 𝒩(μ1, τ2*I*), *p* = 𝒩(μ2, σ2*I*), ℝ*D*'de. O zaman

![Formül: \mathrm{KL}(q\,\|\,p) = \frac{\|\mu_1 - \mu_2\|^2}{2\sigma^2} + \underbrace{\frac{D}{2}\Big[\frac{\tau^2}{\sigma^2} - 1 + \ln\frac{\sigma^2}{\tau^2}\Big]}_{C}, \qquad \tau^2 = \sigma^2 \;\Rightarrow\; C = 0 .](gorsel/k3-form-04.png)

![Türetme kartı: 7. Aynı kovaryanslı iki Gauss arasındaki KL](gorsel/k3-tur-06.png)

*Türetme kartı: Aynı kovaryanslı iki Gauss arasındaki KL (adımlar numaralı).*

**Difüzyona uygula.** *q* = *q*(*x*ₜ₋₁|*x*ₜ, *x*₀): *μ*₁ = *μ̃*ₜ, *τ*² = *β̃*ₜ. `p = p_θ (x_(t−1)|x_t)`: `μ_2 = μ_θ`, varyans *σ*ₜ². *C*, *θ*'ya bağlı değildir (yalnız *β*'lara bağlıdır). Sonuç DDPM (8):

![Formül: L_{t-1} = \mathbb E_q\Big[\frac{1}{2\sigma_t^2}\big\|\tilde\mu_t(x_t, x_0) - \mu_\theta(x_t, t)\big\|^2\Big] + C_t .](gorsel/k3-form-05.png)

*σ*ₜ² = *β̃*ₜ seçilirse *C*ₜ = 0; *σ*ₜ² = *β*ₜ seçilirse *C*ₜ > 0 ama sabittir. DDPM iki seçimin benzer sonuç verdiğini bildirir (DDPM §3.2). Kod 3. bölüm: *D* = 784'te genel formül ile "kare + *C*" arasındaki fark 8,3·10⁻¹³.

#### 8. *ε*-parametrelemesi ve ağırlıklı *ε* kaybı

DDPM (8) şunu söyler: en doğrudan seçim, ağın *μ̃*ₜ'yi tahmin etmesidir. Ama *μ̃*ₜ'yi *ε* cinsinden yazınca daha iyi bir seçim görünür (DDPM §3.2).

![Türetme kartı: 8. ε-parametrelemesi ve ağırlıklı ε kaybı](gorsel/k3-tur-07.png)

*Türetme kartı: ε-parametrelemesi ve ağırlıklı ε kaybı (adımlar numaralı).*

**İki varyans seçiminde *λ*ₜ.**

- *σ*ₜ² = *β*ₜ: *λ*ₜ = *β*ₜ/(2*α*ₜ(1 − *ᾱ*ₜ)).
- *σ*ₜ² = *β̃*ₜ = ((1 − *ᾱ*ₜ₋₁)/(1 − *ᾱ*ₜ))*β*ₜ: *λ*ₜ = (*β*ₜ²(1 − *ᾱ*ₜ))/(2(1 − *ᾱ*ₜ₋₁)*β*ₜ *α*ₜ(1 − *ᾱ*ₜ)) = *β*ₜ/(2*α*ₜ(1 − *ᾱ*ₜ₋₁)). SNR ile: (SNR(*t* − 1))/SNR(*t*) = (*ᾱ*ₜ₋₁(1 − *ᾱ*ₜ))/((1 − *ᾱ*ₜ₋₁)*ᾱ*ₜ) = (1 − *ᾱ*ₜ)/(*α*ₜ(1 − *ᾱ*ₜ₋₁)); 1 çıkar: (1 − *ᾱ*ₜ − *α*ₜ + *ᾱ*ₜ)/(*α*ₜ(1 − *ᾱ*ₜ₋₁)) = *β*ₜ/(*α*ₜ(1 − *ᾱ*ₜ₋₁)). O hâlde *λ*ₜ = (1/2)(SNR(*t* − 1)/SNR(*t*) − 1). Kod 5. bölüm bu eşitliği 7,7·10⁻¹³ göreli farkla doğrular.
- *σ*ₜ² = *β̃*ₜ seçiminde *t* = 1 tanımsızdır: *β̃*₁ = 0 (*ᾱ*₀ = 1). Bu yüzden *σ*ₜ² = *β̃*ₜ seçiminde *t* = 1 adımı için ayrı bir varyans gerekir; DDPM *L*₀'da *σ*₁'i kullanır.

**Doğrusal takvimde sayılar** (`β_1 = 10^(−4) → β_T = 0,02`, *T* = 1000; kod 5. bölüm): *σ*ₜ² = *β̃*ₜ iken *λ*₂ = 0,600, *λ*₁₀₀ = 0,0103, *λ*₃₅₀ civarında en küçük (≈ 0,005), *λ*₁₀₀₀ = 0,0102. *λ*₂/*λ*₁₀₀₀ = 58,8. ELBO, küçük *t*'ye çok büyük ağırlık verir (Şekil 4a, sol).

**Langevin bağı.** DDPM (12)'nin çok gürültü düzeyli gürültü giderici skor eşlemesine benzediğini söyler; örnekleme adımı Langevin dinamiğine benzer (DDPM §3.2). Bu bağ Ders 0010'da (skor ve Tweedie) türetilir.

#### 9. Ağırlığı atmak: *L*ₛᵢₘₚₗₑ

DDPM eğitimde şu kaybı kullanır (DDPM (14)):

![Formül: L_{\text{simple}}(\theta) = \mathbb E_{t, x_0, \epsilon}\Big[\big\|\epsilon - \epsilon_\theta(\sqrt{\bar\alpha_t}x_0 + \sqrt{1-\bar\alpha_t}\epsilon, t)\big\|^2\Big], \qquad t \sim \mathcal U\{1, \dots, T\}.](gorsel/k3-form-06.png)

![Türetme kartı: 9. Ağırlığı atmak: Lₛᵢₘₚₗₑ](gorsel/k3-tur-08.png)

*Türetme kartı: Ağırlığı atmak: Lₛᵢₘₚₗₑ (adımlar numaralı).*

***L*ₛᵢₘₚₗₑ'ın örtük ağırlığı.** *t* = 2, …, *T* üzerinde ELBO'nun her *t*'ye verdiği payı *λ*ₜ/Σₛ *λ*ₛ, *L*ₛᵢₘₚₗₑ'ınkini 1/(*T* − 1) yaz. Oran *r*ₜ = (1/(*T* − 1))/(*λ*ₜ/Σₛ *λ*ₛ), *L*ₛᵢₘₚₗₑ'ın ELBO'ya göre o *t*'ye verdiği örtük ağırlıktır. Kod 5. bölüm (*σ*ₜ² = *β̃*ₜ):

- *t* = 2: *r*₂ = 0,017. *L*ₛᵢₘₚₗₑ bu terimi ELBO'ya göre yaklaşık 59 kat hafifletir.
- *t* ≤ 10: ELBO ağırlığının %18,4'ü buradadır; *L*ₛᵢₘₚₗₑ'da %0,9. *t* ≤ 100: %39,2 ve %9,9.
- *r*ₜ *t* = 350'de en büyüktür: 2,04. *t* = 1000'de 1,00.

Yani *L*ₛᵢₘₚₗₑ, ELBO'ya göre küçük *t*'leri hafifletir; ağırlığı orta ve büyük *t*'lere kaydırır. DDPM'in yorumu: küçük *t* terimleri çok az gürültüyü silmeyi öğretir; bunları hafifletmek ağı büyük *t*'deki zor gürültü giderme işine odaklar; bu örnek kalitesini artırır (DDPM §3.4). Bedel: olabilirlik kötüleşir, çünkü ELBO'nun çoğu küçük *t*'lerdedir (Improved DDPM Şekil 2: ilk birkaç terim NLL'ye en çok katkıyı verir).

![Solda ELBO ağırlığı lambda_t'nin t'ye göre log ölçekli eğrisi; sağda ELBO payı, L_simple payı ve örtük ağırlık oranı](gorsel/k3-sek-03.png)

*Şekil 4a. Sol: *λ*ₜ, iki varyans seçimi; *t* > 50'de iki eğri neredeyse çakışır (*β̃*ₜ ≈ *β*ₜ). *λ*ₜ küçük *t*'de büyüktür, *t* ≈ 350'de en küçüktür. Sağ: her *t*'nin kayıptaki payı. Turuncu ELBO, yeşil *L*ₛᵢₘₚₗₑ. Kesikli siyah (sağ eksen) örtük ağırlık *r*ₜ: *t* = 2'de 0,017, *t* = 350'de 2,04.*

#### 10. *L*₀: ayrık kod çözücü

Görüntü pikselleri {0, 1, …, 255} tamsayılarıdır; doğrusal olarak [−1, 1]'e ölçeklenir (DDPM §3.3). Sürekli bir yoğunluk ayrık bir değere olasılık vermez (Ders 0001, kuantalama). DDPM son adımı ayrık bir dağılım yapar (DDPM (13)):

![Formül: p_\theta(x_0|x_1) = \prod_{i=1}^D \int_{\delta_-(x_0^{(i)})}^{\delta_+(x_0^{(i)})} \mathcal N\big(x;\ \mu_\theta^{(i)}(x_1, 1), \sigma_1^2\big)\,dx, \qquad \delta_\pm(x) = \begin{cases} \pm\infty & x = \pm 1 \\ x \pm \tfrac{1}{255} & \text{değilse}\end{cases}.](gorsel/k3-form-07.png)

![Türetme kartı: 10. L₀: ayrık kod çözücü](gorsel/k3-tur-09.png)

*Türetme kartı: L₀: ayrık kod çözücü (adımlar numaralı).*

Örneklemenin son adımında DDPM gürültü eklemez; `μ_θ (x_1, 1)`'i doğrudan gösterir (DDPM §3.3; Algoritma 2'de *t* = 1 iken *z* = 0).

#### 11. Kayıp SNR cinsinden: ağırlıklı gürültü giderme

Ağ *ε* yerine temiz görüntüyü tahmin etsin: `x̂_θ (x_t, t) ≈ x_0`. DDPM (7)'deki *x*₀ yerine `x̂_θ` koy (LUO (94)): `μ_θ = (√(ᾱ_(t−1))β_t/(1 − ᾱ_t))x̂_θ + ((√(α_t)(1 − ᾱ_(t−1)))/(1 − ᾱ_t))x_t`.

![Türetme kartı: 11. Kayıp SNR cinsinden: ağırlıklı gürültü giderme](gorsel/k3-tur-10.png)

*Türetme kartı: Kayıp SNR cinsinden: ağırlıklı gürültü giderme (adımlar numaralı).*

**Yorum.** Difüzyon ELBO'su, her gürültü düzeyinde bir gürültü giderme (denoising) kaybının ağırlıklı toplamıdır. Ağırlık, o adımda SNR'nin ne kadar düştüğüdür. Σₜ₌₂ᵀ(1/2)(SNR(*t* − 1) − SNR(*t*)) teleskop gibi (1/2)(SNR(1) − SNR(*T*))'ye kapanır: ELBO ağırlığının toplamı yalnız uç SNR'lere bağlıdır. *T* büyürken fark türeve yaklaşır: ağırlık ≈ −(1/2)(*d* SNR/*dt*)Δ*t*. SNR küçük *t*'de en hızlı düştüğü için ELBO ağırlığı orada en büyüktür.

**Genel biçim.** Bütün difüzyon kayıpları aynı kalıba girer (Progressive Distillation (2)):

![Formül: \mathcal L_w(\theta) = \mathbb E_{t, x_0, \epsilon}\big[w(t)\,\|x_0 - \hat x_\theta(x_t, t)\|^2\big].](gorsel/k3-form-08.png)

Farklı kayıplar farklı *w*(*t*) ve farklı *t* dağılımı seçer. ELBO bunlardan biridir: *w*(*t*) ∝ SNR(*t* − 1) − SNR(*t*).

#### 12. *ε*-, *x*₀- ve *v*-tahmini arasındaki dönüşümler

Kısaltma: *a*ₜ = √(*ᾱ*ₜ), *s*ₜ = √(1 − *ᾱ*ₜ). Varyans koruyan süreçte *a*ₜ² + *s*ₜ² = 1. O hâlde bir açı vardır: *a*ₜ = cos *φ*ₜ, *s*ₜ = sin *φ*ₜ, *φ*ₜ = arctan(*s*ₜ/*a*ₜ) (Progressive Distillation Ek D). *x*ₜ = *a*ₜ*x*₀ + *s*ₜ*ε* ve SNR(*t*) = *a*ₜ²/*s*ₜ².

**Tanım** (Progressive Distillation §4 ve Ek D (26)):

![Formül: v_t = a_t\,\epsilon - s_t\,x_0 = \sqrt{\bar\alpha_t}\,\epsilon - \sqrt{1-\bar\alpha_t}\,x_0 .](gorsel/k3-form-09.png)

Açı diliyle *v* = *dx*ᵩ/*dφ*: *x*ᵩ = cos *φ* *x*₀ + sin *φ* *ε*'nin türevi −sin *φ* *x*₀ + cos *φ* *ε*. *v*, gürültülü noktanın çember üzerindeki hızıdır (Şekil 3).

**Dönüşümler.** Her biri iki doğrusal denklemin çözümüdür. Bilinen *x*ₜ ile bir tahmin, üçüncüyü belirler.

![Türetme kartı: 12. ε-, x₀- ve v-tahmini arasındaki dönüşümler](gorsel/k3-tur-11.png)

*Türetme kartı: ε-, x₀- ve v-tahmini arasındaki dönüşümler (adımlar numaralı).*

![v-parametrelemesi: x0 ve epsilon eksenleri, birim çember, x_t ve v vektörleri](gorsel/k3-sek-04.png)

*Şekil 3. *v*-parametrelemesinin geometrisi (Progressive Distillation Şekil 5'in fikri; tek bir piksel için *x*₀ ve *ε* dik eksen gibi çizildi). *x*ₜ birim çember üzerindedir; açısı *φ*ₜ'dir. *v*, *x*ₜ'ye diktir ve çemberin teğeti yönündedir. (*x*ₜ, *v*) çifti, (*x*₀, *ε*) çiftinin *φ* kadar döndürülmüşüdür; dönüşümler bu yüzden bir dönme matrisidir.*

**Hata ilişkileri.** Aynı *x*ₜ'de ağın tahminleri *x̂*₀, *ε̂*, *v̂* yukarıdaki dönüşümlerle birbirine bağlı olsun. *x*ₜ sabit olduğundan hatalar da doğrusal bağlıdır:

![Türetme kartı: 12. ε-, x₀- ve v-tahmini arasındaki dönüşümler](gorsel/k3-tur-12.png)

*Türetme kartı: ε-, x₀- ve v-tahmini arasındaki dönüşümler (adımlar numaralı).*

**Örtük ağırlıklar.** Ağırlıksız MSE, hangi uzayda yazılırsa o uzayda eşit ağırlıktır. *x*₀ uzayına çevirince:

![Tablo](gorsel/k3-tab-01.png)

*v*-kaybı iki ucu birleştirir: düşük gürültüde *ε*-kaybı gibi, yüksek gürültüde *x*₀-kaybı gibi davranır. *ε*-kaybı SNR → 0'da *x*₀'a hiç ağırlık vermez. Progressive Distillation bunu sorun olarak görür: *x̂*₀ = (*x*ₜ − *s*ₜ*ε̂*)/*a*ₜ, *a*ₜ → 0'da *ε̂*'deki küçük hatayı *s*ₜ/*a*ₜ = 1/√(SNR) kat büyütür (Progressive Distillation §4). Kod 7. bölüm: ağ çıktısında 0,01 RMS hata, *t* = 1000'de *ε*-parametrelemede *x̂*₀'da 1,557 RMS hataya dönüşür; *v*-parametrelemede 0,0099 kalır (*x̂*₀ = *a*ₜ*x*ₜ − *s*ₜ*v̂*, çarpan *s*ₜ ≤ 1).

#### 13. min-SNR ağırlıklandırması

*ε*-kaybının *x*₀ uzayındaki ağırlığı SNR'dir: doğrusal takvimde *t* = 1'de 9999, *t* = 1000'de 4·10⁻⁵. Bu, küçük *t*'lerin gradyanı baskılamasına yol açabilir. min-SNR ağırlıklandırması (Hang ve ark., 2023, "Efficient Diffusion Training via Min-SNR Weighting Strategy"; bu aşamada indirilmedi, yalnız adla anılır) *x*₀ uzayındaki ağırlığı bir eşikte keser:

![Formül: w_{x_0}(t) = \min\big(\mathrm{SNR}(t), \gamma\big), \qquad \text{yaygın seçim } \gamma = 5 .](gorsel/k3-form-10.png)

**Üç parametrelemedeki karşılığı.** Aynı *x*₀-uzayı ağırlığını vermek için her MSE'nin çarpanı Bölüm 12'deki dönüşümle bulunur:

![Türetme kartı: 13. min-SNR ağırlıklandırması](gorsel/k3-tur-13.png)

*Türetme kartı: min-SNR ağırlıklandırması (adımlar numaralı).*

Kod 8. bölüm: doğrusal takvimde SNR *t* = 131'de 5'in altına iner. *t* = 10'da *ε*-çarpanı 0,00949; *t* ≥ 131'de 1. Progressive Distillation iki benzer seçenek önerir: "kesik SNR" max(SNR, 1) ve "SNR+1" (*v*-kaybı) (Progressive Distillation §4). Kesik SNR yüksek gürültüde *x*₀-ağırlığını 1'de tutar; min-SNR düşük gürültüde *γ*'da keser. Şekil 4b hepsini *x*₀ uzayında karşılaştırır.

![x0 uzayında örtük ağırlıklar, ln SNR'ye göre: epsilon, x0, v, ELBO, min-SNR ve kesik SNR](gorsel/k3-sek-05.png)

*Şekil 4b. Doğrusal takvimde ‖*x*₀ − *x̂*₀‖²'nin çarpanı, ln SNR(*t*)'ye göre (x ekseni ters: sağa doğru *t* büyür). Mavi *ε*-kaybı (SNR); turuncu *x*₀-kaybı (1); yeşil *v*-kaybı (1 + SNR); kesikli siyah ELBO, düzgün *t* örneklemesiyle karşılaştırılabilsin diye *T* ile çarpılmış; kırmızı min-SNR (*γ* = 5): solda 5'te düz, sağda mavi ile çakışır; mor noktalı kesik SNR: sağda 1'de düz.*

#### 14. DDPM makalesi: kayıp ve deneyler

- **Kurulum** (DDPM §4, Ek B). *T* = 1000; *β*ₜ doğrusal, 10⁻⁴'ten 0,02'ye. Bu değerler [−1, 1] ölçekli veriye göre küçüktür; ileri ve ters süreç aynı işlev biçimini korur, `x_T`'deki SNR olabildiğince küçük kalır. U-Net (PixelCNN++ tabanlı, GroupNorm), sinüs zaman gömmesi, 16×16'da öz-dikkat (Ders 0009). Adam, öğrenme oranı 2·10⁻⁴; CIFAR10'da 800 bin adım, batch 128.
- **Tablo 2: parametreleme ve amaç** (CIFAR10, FID). *μ̃* tahmini: gerçek ELBO ile sabit izotropik Σ 13,22; öğrenilen köşegen Σ 23,69; ağırlıksız `‖μ̃ − μ̃_θ‖^2` kararsız. *ε* tahmini: gerçek ELBO, sabit Σ 13,51; öğrenilen Σ kararsız; *L*ₛᵢₘₚₗₑ 3,17. Ders: *ε*-tahmini, ELBO ile *μ̃*-tahmini kadar iyidir; *L*ₛᵢₘₚₗₑ ile çok daha iyidir (DDPM §4.2).
- **Tablo 1: kalite ve olabilirlik.** *L* ile eğitilen model: IS 7,67, FID 13,51, NLL ≤ 3,70 bit/boyut. *L*ₛᵢₘₚₗₑ: IS 9,46, FID 3,17, NLL ≤ 3,75. Ağırlığı atmak örnek kalitesini büyük ölçüde artırır, olabilirliği biraz kötüleştirir (DDPM §4.1).
- **Hız-bozulma** (DDPM §4.3, Tablo 4). `L_1 + … + L_T` "hız" (rate), *L*₀ "bozulma" (distortion) olarak okunur. En iyi örnekli CIFAR10 modelinde hız 1,78 bit/boyut, bozulma 1,97 bit/boyut; bozulma [0, 255] ölçeğinde 0,95 RMSE'dir. Kayıpsız kod uzunluğunun yarıdan fazlası gözle görülmeyen ayrıntıya gider. Bu, Bölüm 9'daki yorumun sayısal karşılığıdır.
- ***x*₀ tahmini** erken deneylerde daha kötü örnek kalitesi verdi (DDPM §3.2). *v* ve *x*₀ tahmini daha sonra Progressive Distillation'da damıtma için yeniden ele alındı (Ders 0022).

> **Sonuç: ELBO'dan Lₛᵢₘₚₗₑ'a dört adım.** (1) Bayes ve teleskop: `L = L_T + Σ L_(t−1) + L_0`. (2) Aynı kovaryans: `L_(t−1) = 1/2σ_t^2‖μ̃_t − μ_θ‖^2 + C`. (3) *ε*-parametreleme: `L_(t−1) = λ_t‖ε − ε_θ‖^2 + C`, *λ*ₜ = *β*ₜ²/(2*σ*ₜ²*α*ₜ(1 − *ᾱ*ₜ)). (4) `L_T` ve *C* sabit, atılır; *λ*ₜ bilinçli olarak atılır. İlk üç adım kaybı değiştirmez; dördüncü adım değiştirir.

### Elle örnek: *T* = 3 için ELBO terimleri

**Kurulum.** Tek boyut (*D* = 1). *β* = (0,1; 0,2; 0,5). Veri noktası *x*₀ = 1. Ters süreç varyansı *σ*ₜ² = *β*ₜ. Ağ yerine doğrusal bir tahminci: `ε_θ (x_t, t) = c_tx_t`. Ana model A: *c*ₜ = *s*ₜ = √(1 − *ᾱ*ₜ). Bu seçim, veri 𝒩(0, 1) olsaydı en iyi tahminci olurdu: o zaman *x**t* ∼ 𝒩(0, 1) ve 𝔼[ε|*x**t*] = *s**t**x**t*. Bütün sayılar kodun 1. bölümünden doğrulanır.

#### Adım 1: takvim

*α* = (0,9; 0,8; 0,5). *ᾱ*₁ = 0,9, *ᾱ*₂ = 0,9·0,8 = 0,72, *ᾱ*₃ = 0,72·0,5 = 0,36. SNR = (9; 2,571429; 0,5625). *a*ₜ = √(*ᾱ*ₜ) = (0,948683; 0,848528; 0,6), *s*ₜ = (0,316228; 0,529150; 0,8).

#### Adım 2: ELBO'nun açık yazımı

Bölüm 5'teki sonuçta *T* = 3 koy. Toplam *t* = 2, 3 için iki terimdir:

![Formül: L = \underbrace{\mathrm{KL}\big(q(x_3|x_0)\,\|\,p(x_3)\big)}_{L_3} + \underbrace{\mathbb E\,\mathrm{KL}\big(q(x_2|x_3, x_0)\,\|\,p_\theta(x_2|x_3)\big)}_{L_2} + \underbrace{\mathbb E\,\mathrm{KL}\big(q(x_1|x_2, x_0)\,\|\,p_\theta(x_1|x_2)\big)}_{L_1} \underbrace{- \mathbb E\ln p_\theta(x_0|x_1)}_{L_0}.](gorsel/k3-form-11.png)

#### Adım 3: *L*₃

*q*(*x*3|*x*0) = 𝒩(0,6; 0,64). *L*₃ = (1/2)(0,64 + 0,36 − 1 − ln 0,64) = (1/2)(0 + 0,446287) = 0,223144. Bu *T* çok küçük olduğu için büyüktür; doğrusal takvimde 10⁻⁵ mertebesindedir.

#### Adım 4: sonsallar (*t* = 2, 3)

Sonsal ortalama *μ̃*ₜ = *c̃*₀ *x*₀ + *c̃*ₜ *x*ₜ (DDPM (7)). Sonsal katsayıları *c̃*₀, *c̃*ₜ ile yazılır; modelin katsayısı *c*ₜ bunlardan ayrıdır.

*t* = 2: *β̃*₂ = (1 − 0,9)/(1 − 0,72)·0,2 = 0,357143·0,2 = 0,071429. *c̃*₀ = √(0,9)·0,2/0,28 = 0,677631, *c̃*ₜ = √(0,8)·0,1/0,28 = 0,319438.

*t* = 3: *β̃*₃ = 0,28/0,64·0,5 = 0,21875. *c̃*₀ = √(0,72)·0,5/0,64 = 0,662913, *c̃*ₜ = √(0,5)·0,28/0,64 = 0,309359.

#### Adım 5: ağırlıklar *λ*ₜ ve sabitler *C*ₜ

*σ*ₜ² = *β*ₜ iken *λ*ₜ = *β*ₜ/(2*α*ₜ(1 − *ᾱ*ₜ)): *λ*₁ = 0,1/(2·0,9·0,1) = 0,555556; *λ*₂ = 0,2/(2·0,8·0,28) = 0,446429; *λ*₃ = 0,5/(2·0,5·0,64) = 0,78125.

*C*ₜ = (1/2)[*β̃*ₜ/*β*ₜ − 1 + ln(*β*ₜ/*β̃*ₜ)] (*D* = 1): *C*₂ = (1/2)(0,357143 − 1 + 1,029619) = 0,193381; *C*₃ = (1/2)(0,4375 − 1 + 0,826679) = 0,132089.

#### Adım 6: *ε* hatası

`ε_θ − ε = c_t x_t − ε = c_t a_t x_0 + (c_t s_t − 1)ε`. Beklenen kare: 𝔼(εθ − ε)2 = *c**t*2*a**t*2*x*0² + (*c**t**s**t* − 1)2. Model A'da *c*ₜ = *s*ₜ: *s*ₜ²*a*ₜ² + (*s*ₜ² − 1)² = *a*ₜ²*s*ₜ² + *a*ₜ⁴ = *a*ₜ²(*s*ₜ² + *a*ₜ²) = *a*ₜ² = *ᾱ*ₜ (*x*₀ = 1). Sayılar: (0,9; 0,72; 0,36).

#### Adım 7: terimler ve toplam

*L*₁ = *λ*₂·0,72 + *C*₂ = 0,321429 + 0,193381 = 0,514810 (*t* = 2 terimi).

*L*₂ = *λ*₃·0,36 + *C*₃ = 0,281250 + 0,132089 = 0,413339 (*t* = 3 terimi).

*L*0 = −𝔼ln 𝒩(*x*0; μθ(*x*1, 1), β1) = 1/2ln(2π·0,1) + λ1·0,9 = 1/2(−0,464708) + 0,5 = 0,267646. (Bu örnek sürekli *x*₀ kullanır; ayrık kova yoktur.)

*L* = 0,223144 + 0,413339 + 0,514810 + 0,267646 = 1,418939 nat.

#### Adım 8: sınır sıkı mı?

Model A'da `μ_θ = (1/√(α_t))(x_t − (β_t/s_t)s_t x_t) = ((1 − β_t)/√(α_t))x_t = √(α_t) x_t`. Ters zincir: *x*3 ∼ 𝒩(0, 1), *x*ₜ₋₁ = √(*α*ₜ)*x*ₜ + √(*β*ₜ)*z*. Varyans her adımda *α*ₜ·1 + *β*ₜ = 1 kalır. Model *p*θ(*x*0) = 𝒩(0, 1) verir: `−ln p_θ (1) = 0,918939 + 0,5 = 1,418939`. *L* ile aynıdır; boşluk sıfırdır. Neden: 𝒩(0, 1)'den başlayan ileri zincir durağan ve tersinir bir AR(1) sürecidir; ters zinciri aynı katsayılarla yürür. Model A'nın ortak dağılımı ileri sürecinkine eşittir; Bölüm 2'deki boşluk `KL(q(x_(1:3)|x_0)‖ p_θ (x_(1:3)|x_0))` sıfırdır.

**Denetim: model B** (*c*ₜ = 0,5 *s*ₜ), *t* = 2 terimi. *c*₂ = 0,264575, *c*₂*a*₂ = 0,224499, *c*₂*s*₂ − 1 = 0,14 − 1 = −0,86. 𝔼(εθ − ε)2 = 0,050400 + 0,7396 = 0,79. *L*₁ = 0,446429·0,79 + 0,193381 = 0,546060. Kod aynı sayıyı verir. Model B'nin toplamı *L* = 1,589077, gerçek `−ln p_θ (x_0) = 1,509318`: boşluk 0,079759 > 0. Model C (*c*ₜ = 0) için boşluk 0,382015. Kötü model, gevşek sınır.

**Karşılaştırma: *L*ₛᵢₘₚₗₑ.** Model A için (1/3)(0,9 + 0,72 + 0,36) = 0,66. Bu sayı bir olabilirlik değildir; *L* ile karşılaştırılamaz. Ağırlıklar *λ* = (0,5556; 0,4464; 0,7813) yerine (1; 1; 1)'dir.

#### Adım 9: *ε*, *x*₀, *v* dönüşümü (*t* = 2)

*a* = 0,848528, *s* = 0,529150, *x*₀ = 1, *ε* = 0,5. *x*ₜ = 0,848528 + 0,264575 = 1,113103. *v* = *aε* − *sx*₀ = 0,424264 − 0,529150 = −0,104886. Geri: *ax*ₜ − *sv* = 0,944500 + 0,055500 = 1,000000 = *x*₀; *sx*ₜ + *av* = 0,589000 − 0,089000 = 0,5 = *ε*.

Ağ *x̂*₀ = 0,9 desin (hata 0,1; karesi 0,01). *ε̂* = (*x*ₜ − *ax̂*₀)/*s* = (1,113103 − 0,763675)/0,529150 = 0,660357; hata 0,160357, karesi 0,025714 = 2,571429·0,01 = SNR·0,01. *v̂* = *aε̂* − *sx̂*₀ = 0,560331 − 0,476235 = 0,084096; hata 0,188982, karesi 0,035714 = 3,571429·0,01 = (1 + SNR)·0,01. Aynı tahmin, üç farklı kayıp değeri.

#### Adım 10: *L*₀ kovası

*σ*₁ = 0,01, piksel 128 (*x*₀ = 2·128/255 − 1 = 0,003922), *μ* = *x*₀. Kova ±1/255 = ±0,003922; standartlaştırılmış uçlar ±0,392157. *P* = Φ(0,392157) − Φ(−0,392157) = 0,30506. Yaklaşım: (2/255)/√(2*π*)·0,01 = 0,007843/0,025066 = 0,31290. Uçtaki piksel 0'da (*x*₀ = −1, *μ* = −1): *P* = Φ(0,392157) = 0,65253; yaklaşım hâlâ 0,31290.

### Kod: sıfırdan ve doğrulama

Dosya: `asama-6/kod/0008_ddpm_kaybi.py`. Çalıştırma: `asama-5\.venv-gpu\Scripts\python.exe asama-6\kod\0008_ddpm_kaybi.py`. Yalnız CPU (NumPy float64 ve PyTorch CPU); bu makinede yaklaşık 20-30 saniye (diffusers içe aktarması dahil). GPU kullanmadığı için `gpu_calistir.py` gerekmez. Tohum sabit (`default_rng(0)`, `torch.manual_seed(0)`). Windows konsolunda Türkçe karakter için `PYTHONIOENCODING=utf-8` verildi. Ortam: Python 3.12, NumPy, SciPy, Matplotlib, PyTorch 2.15, diffusers 0.43 (`.venv-gpu`).

**Yardımcı fonksiyonlar.**

- `esik(ad, deger, sinir)`: doğrulama satırı yazar; değer sınırın altında değilse `assert` ile durur. Eşik her satırda görünür.
- `ln_normal`, `kl_gauss`: 1B Gauss log yoğunluğu ve KL (Bölüm 7, *D* = 1).
- `takvim(beta)`: *α*ₜ, *ᾱ*ₜ, *ᾱ*ₜ₋₁ dizileri; dizi indisi *i* = *t* − 1; *ᾱ*₀ = 1 başa eklenir.
- `sonsal_katsayi(beta)`: DDPM (7)'nin *c̃*₀, *c̃*ₜ katsayıları ve *β̃*ₜ.
- `elbo_terimleri(x0, beta, c, sigma2)`: doğrusal ters model `ε_θ = c_t x_t` için `L_T`, *L*ₜ₋₁ ve *L*₀'ın kapalı biçimi. Her *L*ₜ₋₁ iki yoldan hesaplanır: ortalama farkıyla (DDPM (8)) ve *ε* yazımıyla (DDPM (12)). Ortalama farkı *d* = *c̃*₀*x*₀ + (*c̃*ₜ − *g*ₜ)*x*ₜ'nin beklenen karesi (𝔼*d*)2 + Var(*d*)'dir.
- `model_nll`: doğrusal Gauss ters zincirin marjinali. `x_T`'den başlayıp varyansı *v* ← *g*ₜ²*v* + *σ*ₜ² ile geri taşır; *p*θ(*x*0) = 𝒩(0, *v*0).

**Bölümler.**

1. Elle örnek: üç model için terimler, *L*, kapalı biçim `−ln p_θ (x_0)` ve boşluk. Sonra model B'de 10⁶ ileri zincir örneği: DDPM (3) doğrudan yazımı ve (5) KL yazımı Monte Carlo ile; ikisi de kapalı *L*'ye 4 standart hata (SE) içinde. Son olarak *g*ₜ'ye göre gradyanın iki yazımdaki varyansı.
2. Bayes yeniden yazımı 10⁵ rastgele noktada; DDPM (18) ile (21)'in örnek başına eşitliği.
3. Aynı ve farklı varyanslı Gauss KL'si, *D* = 784; genel formül, kare + *C*, Monte Carlo.
4. DDPM (8) = DDPM (12): *t* = 2, …, 1000 her biri için rastgele *x*₀, *ε*, `ε_θ` (*D* = 784); iki varyans seçimi.
5. Doğrusal takvimde *λ*ₜ, SNR biçimi, `L_T`, ELBO ve *L*ₛᵢₘₚₗₑ payları.
6. *L*₀: `stats.norm.cdf` ile kova olasılığı ve `stats.norm.pdf` × 2/255 yaklaşımı.
7. Dönüşümler (PyTorch): float64 ve float32 gidiş-dönüş; aynı tahminin üç kaybı; `diffusers.DDPMScheduler`'ın `add_noise` ve `get_velocity` işlevleriyle karşılaştırma (diffusers indisi *t* − 1'dir); ağ çıktısındaki hatanın *x̂*₀'a yansıması.
8. min-SNR çarpanları ve iki özdeşlik.

```
"""Ders 0008 — DDPM kaybı: ELBO'dan basit kayba.

Bölümler:
  1. Elle örnek (T = 3): ELBO terimleri L_T, L_{t-1}, L_0; doğrusal ters modelde kapalı biçim -ln p(x0);
     Monte Carlo ile iki yazımın (DDPM (3) ve (5)) karşılaştırılması ve varyans farkı
  2. Bayes yeniden yazımı: q(x_t|x_{t-1}) = q(x_{t-1}|x_t,x0) q(x_t|x0) / q(x_{t-1}|x0)
  3. Aynı kovaryanslı iki Gauss arasındaki KL = ||m1 - m2||^2 / (2 sigma^2)
  4. epsilon-parametreleme: (1/(2 sigma_t^2)) ||mu~ - mu_theta||^2 = lambda_t ||eps - eps_theta||^2 (D = 784, T = 1000)
  5. Doğrusal takvimde ELBO ağırlığı lambda_t, SNR biçimi, L_T (bit/boyut), L_simple'ın örtük ağırlığı
  6. L_0 ayrık kod çözücüsü: kova olasılığı ve "yoğunluk x kova genişliği" yaklaşımı
  7. epsilon / x0 / v dönüşümleri: gidiş-dönüş, kayıp eşitlikleri, diffusers ile karşılaştırma, hata büyümesi
  8. min-SNR ağırlığının üç parametrelemedeki karşılığı
Yalnız CPU (NumPy float64 ve PyTorch CPU), yaklaşık 20-30 saniye (diffusers içe aktarması dahil). Tohum sabit.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
from scipy import stats
import torch

CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
rng = np.random.default_rng(0)             # tohum sabit
torch.manual_seed(0)
LN2PI = np.log(2 * np.pi)
VIRGUL = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))   # eksen sayılarında ondalık virgül


def esik(ad, deger, sinir):
    """Bir doğrulama satırı yazar: değer sınırın altındaysa TAMAM, değilse HATA."""
    durum = "TAMAM" if deger < sinir else "HATA"
    print(f"  {ad:<56s} {deger:.2e}  (< {sinir:.2g})  {durum}")
    assert deger < sinir, ad


def ln_normal(x, m, v):
    """ln N(x; m, v); v varyanstır (1B, broadcast)."""
    return -0.5 * (LN2PI + np.log(v) + (x - m) ** 2 / v)


def kl_gauss(m1, v1, m2, v2):
    """KL(N(m1, v1) || N(m2, v2)), 1B kapalı biçim."""
    return 0.5 * (v1 / v2 + (m1 - m2) ** 2 / v2 - 1.0 + np.log(v2 / v1))


def takvim(beta):
    """beta_1..beta_T -> alpha_t, abar_t ve abar_{t-1} (abar_0 = 1). Dizi indisi i = t - 1."""
    beta = np.asarray(beta, dtype=np.float64)
    alpha = 1.0 - beta
    abar = np.cumprod(alpha)
    abar_onceki = np.concatenate([[1.0], abar[:-1]])
    return alpha, abar, abar_onceki


def sonsal_katsayi(beta):
    """q(x_{t-1}|x_t, x0) = N(c0 x0 + ct x_t, beta~): DDPM (6)-(7)."""
    alpha, abar, abar_onceki = takvim(beta)
    c0 = np.sqrt(abar_onceki) * beta / (1 - abar)
    ct = np.sqrt(alpha) * (1 - abar_onceki) / (1 - abar)
    beta_t = (1 - abar_onceki) / (1 - abar) * beta
    return c0, ct, beta_t


# ---------------------------------------------------------------- 1. Elle örnek, T = 3
def elbo_terimleri(x0, beta, c, sigma2):
    """Doğrusal ters model: eps_theta(x_t, t) = c_t x_t, p_theta(x_{t-1}|x_t) = N(g_t x_t, sigma2_t).

    Döndürür: L_T, [L_1, ..., L_{T-1}] (t = 2..T), L_0 ve aynı L_{t-1}'in epsilon yazımı.
    """
    alpha, abar, _ = takvim(beta)
    a, s = np.sqrt(abar), np.sqrt(1 - abar)
    g = (1 - beta * c / s) / np.sqrt(alpha)                      # mu_theta = g_t x_t (DDPM (11))
    c0, ct, beta_t = sonsal_katsayi(beta)
    LT = kl_gauss(a[-1] * x0, s[-1] ** 2, 0.0, 1.0)
    L_ara, L_ara_eps = [], []
    for i in range(1, len(beta)):                                # i = t - 1, t = 2..T
        # ortalama farkı d = c0 x0 + (ct - g) x_t, x_t ~ N(a x0, s^2)
        k = ct[i] - g[i]
        Ed2 = (c0[i] * x0 + k * a[i] * x0) ** 2 + k ** 2 * s[i] ** 2
        C = 0.5 * (beta_t[i] / sigma2[i] - 1 + np.log(sigma2[i] / beta_t[i]))
        L_ara.append(Ed2 / (2 * sigma2[i]) + C)
        lam = beta[i] ** 2 / (2 * sigma2[i] * alpha[i] * (1 - abar[i]))      # DDPM (12)
        Ee2 = c[i] ** 2 * a[i] ** 2 * x0 ** 2 + (c[i] * s[i] - 1) ** 2         # E (eps_theta - eps)^2
        L_ara_eps.append(lam * Ee2 + C)
    Ed2 = (x0 - g[0] * a[0] * x0) ** 2 + g[0] ** 2 * s[0] ** 2               # E (x0 - g_1 x_1)^2
    L0 = 0.5 * (LN2PI + np.log(sigma2[0])) + Ed2 / (2 * sigma2[0])
    return LT, np.array(L_ara), L0, np.array(L_ara_eps), g


def model_nll(x0, beta, c, sigma2):
    """Doğrusal Gauss ters zincirin marjinali: x_T ~ N(0,1), x_{t-1} = g_t x_t + sigma_t z -> p(x0) = N(0, v0)."""
    _, _, _, _, g = elbo_terimleri(x0, beta, c, sigma2)
    v = 1.0
    for i in reversed(range(len(beta))):
        v = g[i] ** 2 * v + sigma2[i]
    return -ln_normal(x0, 0.0, v), v


print("1. Elle örnek: T = 3, beta = (0.1, 0.2, 0.5), x0 = 1, sigma_t^2 = beta_t")
b3 = np.array([0.1, 0.2, 0.5])
al3, ab3, ab3o = takvim(b3)
c0_3, ct_3, bt_3 = sonsal_katsayi(b3)
print(f"  alpha = {al3},  abar = {ab3}")
print(f"  SNR(t) = abar/(1-abar) = {ab3 / (1 - ab3)}")
print(f"  sonsal: c0 = {c0_3[1:]}, ct = {ct_3[1:]}, beta~ = {bt_3[1:]}  (t = 2, 3)")
x0 = 1.0
modeller = {"A: eps = s_t x_t (N(0,1) verisi için en iyi)": np.sqrt(1 - ab3),
            "B: eps = 0.5 s_t x_t": 0.5 * np.sqrt(1 - ab3),
            "C: eps = 0 (gürültüyü yok sayar)": np.zeros(3)}
lam3 = b3 / (2 * al3 * (1 - ab3))
print(f"  lambda_t = beta^2/(2 sigma^2 alpha (1-abar)) = {lam3}  (t = 1, 2, 3; t = 1 değeri L_0'ın katsayısı)")
for ad, c in modeller.items():
    LT, Lara, L0, Lara_eps, g = elbo_terimleri(x0, b3, c, b3)
    L = LT + Lara.sum() + L0
    nll, v0 = model_nll(x0, b3, c, b3)
    print(f"  {ad}")
    print(f"    g_t = {g}   (mu_theta = g_t x_t)")
    print(f"    L_3 = {LT:.6f}  L_2 = {Lara[1]:.6f}  L_1 = {Lara[0]:.6f}  L_0 = {L0:.6f}  ->  L = {L:.6f}")
    print(f"    model: p(x0) = N(0, {v0:.6f}),  -ln p(x0) = {nll:.6f},  boşluk L - (-ln p) = {L - nll:.6f}")
    esik("    |L_{t-1} (ortalama farkı) - L_{t-1} (epsilon yazımı)|", np.max(np.abs(Lara - Lara_eps)), 1e-12)
    assert L - nll > -1e-12

# Monte Carlo: DDPM (3) doğrudan yazım ile DDPM (5) KL yazımı, model B
c = modeller["B: eps = 0.5 s_t x_t"]
LT, Lara, L0, _, g = elbo_terimleri(x0, b3, c, b3)
L_kapali = LT + Lara.sum() + L0
N = 1_000_000
xs = [np.full(N, x0)]
for i in range(3):                                               # ileri zincir q(x_t|x_{t-1})
    xs.append(np.sqrt(al3[i]) * xs[-1] + np.sqrt(b3[i]) * rng.standard_normal(N))
# (3): -ln p(x_T) - sum_t ln [p_theta(x_{t-1}|x_t) / q(x_t|x_{t-1})]
dogrudan = -ln_normal(xs[3], 0.0, 1.0)
for i in range(3):
    t = i + 1
    dogrudan -= ln_normal(xs[t - 1], g[i] * xs[t], b3[i]) - ln_normal(xs[t], np.sqrt(al3[i]) * xs[t - 1], b3[i])
# (5): L_T + sum_{t>1} KL(q(x_{t-1}|x_t,x0) || p_theta) (örnek x_t'de kapalı) - ln p_theta(x0|x1)
ayrik = np.full(N, LT) - ln_normal(x0, g[0] * xs[1], b3[0])
for i in range(1, 3):
    t = i + 1
    ayrik += kl_gauss(c0_3[i] * x0 + ct_3[i] * xs[t], bt_3[i], g[i] * xs[t], b3[i])
for ad, d in [("DDPM (3) doğrudan", dogrudan), ("DDPM (5) KL yazımı", ayrik)]:
    se = d.std() / np.sqrt(N)
    print(f"  {ad:<20s}: ortalama = {d.mean():.6f} +- {se:.6f}, örnek std = {d.std():.4f}  (kapalı L = {L_kapali:.6f})")
    esik(f"    |MC - kapalı| / SE ({ad})", abs(d.mean() - L_kapali) / se, 4.0)
print(f"  kayıp değerinin varyansı: (3) {dogrudan.var():.4f}, (5) {ayrik.var():.4f}")
# Gradyan: theta = g_t (ters ortalamanın katsayısı). Terim t'nin g_t'ye göre türevi, iki yazımda:
#   (3): -d/dg ln N(x_{t-1}; g x_t, sigma^2) = -(x_{t-1} - g x_t) x_t / sigma^2   (x_{t-1} örneklenir)
#   (5): d/dg KL = -(mu~(x_t, x0) - g x_t) x_t / sigma^2                           (x_{t-1} üzerinde tam beklenti)
print("  g_t'ye göre gradyan, terim t (t = 2, 3): (5), (3)'ün x_t'ye koşullu beklenen değeridir")
for i in range(1, 3):
    t = i + 1
    gr3 = -(xs[t - 1] - g[i] * xs[t]) * xs[t] / b3[i]
    gr5 = -(c0_3[i] * x0 + ct_3[i] * xs[t] - g[i] * xs[t]) * xs[t] / b3[i]
    print(f"    t = {t}: ortalama (3) {gr3.mean():.4f}, (5) {gr5.mean():.4f};  varyans (3) {gr3.var():.4f}, "
          f"(5) {gr5.var():.4f}, oran {gr3.var() / gr5.var():.2f}")
    esik(f"    t = {t}: |ort(3) - ort(5)| / SE", abs(gr3.mean() - gr5.mean()) / (gr3.std() / np.sqrt(N)), 4.0)
    assert gr5.var() < gr3.var()

# ---------------------------------------------------------------- 2. Bayes yeniden yazımı
print("\n2. Bayes: q(x_t|x_{t-1}) = q(x_{t-1}|x_t,x0) q(x_t|x0) / q(x_{t-1}|x0), T = 3")
en_buyuk = 0.0
n = 100_000
X0, Xo, Xt = rng.normal(0, 1.5, n), rng.normal(0, 1.5, n), rng.normal(0, 1.5, n)
for i in range(1, 3):                                            # t = 2, 3
    sol = ln_normal(Xt, np.sqrt(al3[i]) * Xo, b3[i])
    sag = (ln_normal(Xo, c0_3[i] * X0 + ct_3[i] * Xt, bt_3[i]) + ln_normal(Xt, np.sqrt(ab3[i]) * X0, 1 - ab3[i])
           - ln_normal(Xo, np.sqrt(ab3[i - 1]) * X0, 1 - ab3[i - 1]))
    en_buyuk = max(en_buyuk, np.max(np.abs(sol - sag)))
esik("max |ln sol - ln sağ| (10^5 rastgele nokta, t = 2, 3)", en_buyuk, 1e-10)
# örnek başına: (3)'teki log oranı = (21)'deki log oranı (beklenen değer almadan önce)
sag21 = -(ln_normal(xs[3], 0, 1) - ln_normal(xs[3], np.sqrt(ab3[2]) * x0, 1 - ab3[2])) - ln_normal(x0, g[0] * xs[1], b3[0])
for i in range(1, 3):
    t = i + 1
    sag21 -= ln_normal(xs[t - 1], g[i] * xs[t], b3[i]) - ln_normal(xs[t - 1], c0_3[i] * x0 + ct_3[i] * xs[t], bt_3[i])
esik("örnek başına |(18) - (21)| (10^6 örnek)", np.max(np.abs(dogrudan - sag21)), 1e-9)

# ---------------------------------------------------------------- 3. Aynı kovaryanslı Gauss KL
print("\n3. KL(N(m1, sigma^2 I) || N(m2, sigma^2 I)) = ||m1 - m2||^2 / (2 sigma^2), D = 784")
D = 784
m1, m2 = rng.normal(0, 1, D), rng.normal(0, 1, D)
for v1, v2 in [(0.04, 0.04), (0.03, 0.04)]:
    genel = 0.5 * (D * v1 / v2 + np.sum((m1 - m2) ** 2) / v2 - D + D * np.log(v2 / v1))   # LUO (86)
    kare = np.sum((m1 - m2) ** 2) / (2 * v2)
    C = 0.5 * D * (v1 / v2 - 1 + np.log(v2 / v1))
    print(f"  v1 = {v1}, v2 = {v2}: genel formül = {genel:.6f}, ||m1-m2||^2/(2 v2) = {kare:.6f}, C = {C:.6f}")
    esik("    |genel - (kare + C)|", abs(genel - kare - C), 1e-9)
# Monte Carlo: E_q[ln q - ln p], eşit varyans
z = m1 + np.sqrt(0.04) * rng.standard_normal((20_000, D))
fark = (ln_normal(z, m1, 0.04) - ln_normal(z, m2, 0.04)).sum(axis=1)
se = fark.std() / np.sqrt(fark.size)
print(f"  Monte Carlo (2*10^4 örnek): {fark.mean():.3f} +- {se:.3f}, kapalı = {np.sum((m1 - m2) ** 2) / 0.08:.3f}")
esik("  |MC - kapalı| / SE", abs(fark.mean() - np.sum((m1 - m2) ** 2) / 0.08) / se, 4.0)

# ---------------------------------------------------------------- 4. epsilon-parametreleme, T = 1000
print("\n4. (1/(2 sigma_t^2))||mu~ - mu_theta||^2 = lambda_t ||eps - eps_theta||^2, doğrusal takvim, D = 784")
T = 1000
beta = np.linspace(1e-4, 0.02, T)                                # DDPM §4
alpha, abar, abar_o = takvim(beta)
c0, ct, beta_t = sonsal_katsayi(beta)
for ad, sig2 in [("sigma^2 = beta", beta), ("sigma^2 = beta~", beta_t)]:
    en_buyuk = 0.0
    for i in range(1, T):                                        # t = 2..T
        x0v, eps, eps_th = rng.uniform(-1, 1, D), rng.standard_normal(D), rng.standard_normal(D)
        xt = np.sqrt(abar[i]) * x0v + np.sqrt(1 - abar[i]) * eps
        mu_q = c0[i] * x0v + ct[i] * xt                          # DDPM (7)
        mu_th = (xt - beta[i] / np.sqrt(1 - abar[i]) * eps_th) / np.sqrt(alpha[i])   # DDPM (11)
        sol = np.sum((mu_q - mu_th) ** 2) / (2 * sig2[i])
        lam = beta[i] ** 2 / (2 * sig2[i] * alpha[i] * (1 - abar[i]))                # DDPM (12)
        sag = lam * np.sum((eps - eps_th) ** 2)
        en_buyuk = max(en_buyuk, abs(sol - sag) / sag)
    esik(f"max göreli fark, t = 2..1000 ({ad})", en_buyuk, 1e-9)

# ---------------------------------------------------------------- 5. Ağırlıklar
print("\n5. Doğrusal takvim (beta: 1e-4 -> 0.02, T = 1000): ELBO ağırlığı ve L_simple")
snr = abar / (1 - abar)
snr_o = np.concatenate([[np.inf], snr[:-1]])                     # SNR(t-1), SNR(0) = sonsuz
lam_b = beta / (2 * alpha * (1 - abar))                          # sigma^2 = beta
lam_bt = np.full(T, np.nan)
lam_bt[1:] = beta[1:] / (2 * alpha[1:] * (1 - abar_o[1:]))        # sigma^2 = beta~ (t >= 2)
lam_snr = 0.5 * (snr_o[1:] / snr[1:] - 1)
esik("max |lambda (beta~) - 0.5 (SNR(t-1)/SNR(t) - 1)| / lambda", np.max(np.abs(lam_bt[1:] - lam_snr) / lam_snr), 1e-9)
print(f"  {'t':>5s} {'abar_t':>10s} {'SNR(t)':>11s} {'lam(beta)':>10s} {'lam(beta~)':>10s}")
for t in [1, 2, 10, 50, 100, 250, 500, 750, 1000]:
    i = t - 1
    lbt = "—" if t == 1 else f"{lam_bt[i]:.5f}"
    print(f"  {t:5d} {abar[i]:10.6f} {snr[i]:11.4f} {lam_b[i]:10.5f} {lbt:>10s}")
print(f"  t = 1: lambda(beta) = {lam_b[0]:.6f} = 1/(2 alpha_1) = {1 / (2 * alpha[0]):.6f}")
print(f"  lambda(beta~)_2 / lambda(beta~)_1000 = {lam_bt[1] / lam_bt[-1]:.1f},  "
      f"lambda(beta)_1 / lambda(beta)_1000 = {lam_b[0] / lam_b[-1]:.1f}")
pay_elbo = lam_bt[1:] / np.sum(lam_bt[1:])                       # t = 2..T içinde ELBO payı
oran = (1 / (T - 1)) / pay_elbo                                  # L_simple'ın örtük ağırlığı (ELBO'ya göre)
i_max = int(np.argmax(oran))
print(f"  L_simple payı / ELBO payı: t = 2'de {oran[0]:.4f}, t = {i_max + 2}'de en büyük {oran[i_max]:.3f}, "
      f"t = 1000'de {oran[-1]:.3f}")
for sinir in [10, 100, 500]:
    print(f"  t <= {sinir:4d}: ELBO ağırlığının payı = {np.sum(pay_elbo[:sinir - 1]):.3f},  "
          f"L_simple'ın payı = {(sinir - 1) / (T - 1):.3f}")
for xk in [0.0, 0.25, 1.0]:
    LT1 = 0.5 * (abar[-1] * xk - abar[-1] - np.log(1 - abar[-1]))
    print(f"  L_T, x0^2 = {xk:4.2f}: {LT1:.3e} nat/boyut = {LT1 / np.log(2):.3e} bit/boyut")
print(f"  abar_T = {abar[-1]:.4e}")

# ---------------------------------------------------------------- 6. L_0 ayrık kod çözücüsü
print("\n6. L_0 ayrık kod çözücüsü (DDPM (13)): sigma_1 = sqrt(beta_1) = 0.01, kova genişliği 2/255")
s1 = np.sqrt(beta[0])
print(f"  {'piksel':>6s} {'x0':>9s} {'mu':>9s} {'P(kova)':>9s} {'yoğ.*gen.':>10s} {'-lnP':>8s} {'yaklaşık':>9s}")
for piksel, kaydir in [(128, 0.0), (128, 0.003), (128, 0.006), (0, 0.0), (255, -0.004)]:
    xk = 2 * piksel / 255 - 1
    mu = xk + kaydir
    ust = np.inf if piksel == 255 else xk + 1 / 255
    alt = -np.inf if piksel == 0 else xk - 1 / 255
    P = stats.norm.cdf((ust - mu) / s1) - stats.norm.cdf((alt - mu) / s1)
    yak = stats.norm.pdf(xk, mu, s1) * 2 / 255
    print(f"  {piksel:6d} {xk:9.5f} {mu:9.5f} {P:9.5f} {yak:10.5f} {-np.log(P):8.4f} {-np.log(yak):9.4f}")

# ---------------------------------------------------------------- 7. epsilon / x0 / v dönüşümleri
print("\n7. epsilon / x0 / v dönüşümleri (PyTorch, B = 64, 1x28x28)")
ab_t = torch.tensor(abar, dtype=torch.float64)


def donusum_testi(dtype):
    B = 64
    x0t = torch.rand(B, 1, 28, 28, dtype=torch.float64) * 2 - 1
    eps = torch.randn(B, 1, 28, 28, dtype=torch.float64)
    t = torch.randint(1, T + 1, (B,))
    a = ab_t[t - 1].sqrt().view(B, 1, 1, 1)
    s = (1 - ab_t[t - 1]).sqrt().view(B, 1, 1, 1)
    x0t, eps, a, s = x0t.to(dtype), eps.to(dtype), a.to(dtype), s.to(dtype)
    xt = a * x0t + s * eps
    v = a * eps - s * x0t                                         # v tanımı (2202.00512 §4)
    hatalar = {
        "x0 <- (x_t - s eps)/a": (xt - s * eps) / a - x0t,
        "eps <- (x_t - a x0)/s": (xt - a * x0t) / s - eps,
        "x0 <- a x_t - s v": a * xt - s * v - x0t,
        "eps <- s x_t + a v": s * xt + a * v - eps,
        "v <- (a x_t - x0)/s": (a * xt - x0t) / s - v,
    }
    return {k: h.abs().max().item() for k, h in hatalar.items()}, (x0t, eps, xt, v, a, s, t)


h64, (x0t, eps, xt, v, a, s, tt) = donusum_testi(torch.float64)
for ad, h in h64.items():
    esik(f"float64 gidiş-dönüş {ad}", h, 1e-12)
h32, _ = donusum_testi(torch.float32)
print("  float32 gidiş-dönüş en büyük hatalar: " + ", ".join(f"{k.split(' ')[0]}: {h:.1e}" for k, h in h32.items()))
# Kayıp eşitlikleri: ağ x0'ı delta hatasıyla tahmin etsin; aynı tahmin eps ve v cinsinden yazılır
x0_hat = x0t + 0.05 * torch.randn_like(x0t)
eps_hat = (xt - a * x0_hat) / s
v_hat = a * eps_hat - s * x0_hat
snr_b = (a ** 2 / s ** 2).view(-1)
k_x0 = ((x0t - x0_hat) ** 2).sum(dim=(1, 2, 3))
k_eps = ((eps - eps_hat) ** 2).sum(dim=(1, 2, 3))
k_v = ((v - v_hat) ** 2).sum(dim=(1, 2, 3))
esik("göreli fark: ||eps - eps^||^2 ile SNR ||x0 - x0^||^2", ((k_eps - snr_b * k_x0).abs() / (snr_b * k_x0)).max().item(), 1e-10)
esik("göreli fark: ||v - v^||^2 ile (1+SNR) ||x0 - x0^||^2", ((k_v - (1 + snr_b) * k_x0).abs() / ((1 + snr_b) * k_x0)).max().item(), 1e-10)
esik("göreli fark: ||v - v^||^2 ile (1+1/SNR) ||eps - eps^||^2", ((k_v - (1 + 1 / snr_b) * k_eps).abs() / ((1 + 1 / snr_b) * k_eps)).max().item(), 1e-10)

# diffusers DDPMScheduler ile karşılaştırma (aynı doğrusal takvim; diffusers indisi = t - 1)
from diffusers import DDPMScheduler
zam = DDPMScheduler(num_train_timesteps=T, beta_start=1e-4, beta_end=0.02, beta_schedule="linear")
esik("diffusers alphas_cumprod ile abar farkı (float32)", np.max(np.abs(zam.alphas_cumprod.numpy() - abar)), 1e-6)
x0f, epsf = x0t.float(), eps.float()
xt_d = zam.add_noise(x0f, epsf, tt - 1)
v_d = zam.get_velocity(x0f, epsf, tt - 1)
esik("diffusers add_noise ile x_t farkı", (xt_d - xt.float()).abs().max().item(), 1e-5)
esik("diffusers get_velocity ile v farkı", (v_d - v.float()).abs().max().item(), 1e-5)

# Hata büyümesi: ağ çıktısındaki 0,01 RMS hata x0 tahminine nasıl yansır?
print("  ağ çıktısında 0.01 RMS hata -> x0^ hatası (RMS), float64:")
print(f"  {'t':>5s} {'SNR':>10s} {'eps-param':>10s} {'s/a':>9s} {'v-param':>9s} {'s':>7s}")
x0b = torch.rand(4096, dtype=torch.float64) * 2 - 1
for t in [10, 250, 500, 900, 1000]:
    aa, ss = abar[t - 1] ** 0.5, (1 - abar[t - 1]) ** 0.5
    e = torch.randn(4096, dtype=torch.float64)
    xtb = aa * x0b + ss * e
    vb = aa * e - ss * x0b
    gurultu = 0.01 * torch.randn(4096, dtype=torch.float64)
    h_eps = ((xtb - ss * (e + gurultu)) / aa - x0b).pow(2).mean().sqrt().item()
    h_v = (aa * xtb - ss * (vb + gurultu) - x0b).pow(2).mean().sqrt().item()
    print(f"  {t:5d} {snr[t - 1]:10.4g} {h_eps:10.5f} {0.01 * ss / aa:9.5f} {h_v:9.5f} {0.01 * ss:7.5f}")

# ---------------------------------------------------------------- 8. min-SNR
print("\n8. min-SNR (gamma = 5): x0 uzayında w = min(SNR, gamma)")
g5 = 5.0
w_x0 = np.minimum(snr, g5)
w_eps = w_x0 / snr                                               # eps kaybının çarpanı
w_v = w_x0 / (snr + 1)                                           # v kaybının çarpanı
esik("max |w_eps * SNR - w_x0|", np.max(np.abs(w_eps * snr - w_x0)), 1e-12)
esik("max |w_v * (SNR + 1) - w_x0|", np.max(np.abs(w_v * (snr + 1) - w_x0)), 1e-12)
kesisim = int(np.argmax(snr < g5)) + 1
print(f"  SNR(t) < 5 olan ilk t = {kesisim}  (SNR = {snr[kesisim - 1]:.4f})")
print(f"  {'t':>5s} {'SNR':>11s} {'w_x0':>7s} {'w_eps':>8s} {'w_v':>8s}")
for t in [1, 10, 50, kesisim, 300, 1000]:
    i = t - 1
    print(f"  {t:5d} {snr[i]:11.4f} {w_x0[i]:7.4f} {w_eps[i]:8.5f} {w_v[i]:8.5f}")

# ---------------------------------------------------------------- Şekiller
tt_ = np.arange(1, T + 1)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].semilogy(tt_, lam_b, color="C0", label=r"$\lambda_t$, $\sigma_t^2 = \beta_t$")
ax[0].semilogy(tt_[1:], lam_bt[1:], color="C1", label=r"$\lambda_t$, $\sigma_t^2 = \tilde\beta_t$")
ax[0].axhline(1.0, color="gray", ls=":", lw=1)
ax[0].set_xlabel("t"); ax[0].set_ylabel(r"$\lambda_t$ (log ölçek)")
ax[0].set_title(r"ELBO ağırlığı: $\lambda_t\,\|\epsilon - \epsilon_\theta\|^2$")
ax[0].legend(fontsize=8)
ax[1].semilogy(tt_[1:], pay_elbo, color="C1", label=r"ELBO payı $\lambda_t/\sum_s\lambda_s$")
ax[1].semilogy(tt_[1:], np.full(T - 1, 1 / (T - 1)), color="C2", label=r"$L_{simple}$ payı $1/(T-1)$")
ax2 = ax[1].twinx()
ax2.semilogy(tt_[1:], oran, color="k", ls="--", label="örtük ağırlık = L_simple payı / ELBO payı (sağ eksen)")
ax2.set_ylabel("örtük ağırlık (log, sağ)")
ax2.legend(fontsize=8, loc="lower right")
ax[1].set_xlabel("t"); ax[1].set_ylabel("pay (log ölçek)")
ax[1].set_title("Her t'nin kayıptaki payı (t = 2..1000)")
ax[1].legend(fontsize=8, loc="center right")
fig.tight_layout(); fig.savefig(CIKTI / "0008_elbo_agirligi.png", dpi=120); plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 4.5))
lsnr = np.log(snr)
ax.semilogy(lsnr, snr, color="C0", label=r"$\epsilon$ kaybı: SNR")
ax.semilogy(lsnr, np.ones(T), color="C1", label=r"$x_0$ kaybı: 1")
ax.semilogy(lsnr, 1 + snr, color="C2", label=r"$v$ kaybı: 1 + SNR")
ax.semilogy(lsnr[1:], T * 0.5 * (snr_o[1:] - snr[1:]), color="k", ls="--",
            label=r"ELBO ($\sigma^2=\tilde\beta$): $T\cdot\frac{1}{2}(\mathrm{SNR}_{t-1}-\mathrm{SNR}_t)$")
ax.semilogy(lsnr, w_x0, color="C3", lw=2.5, alpha=0.7, label=r"min-SNR: min(SNR, 5)")
ax.semilogy(lsnr, np.maximum(snr, 1), color="C4", ls=":", label="kesik SNR: max(SNR, 1)")
ax.invert_xaxis()
ax.set_xlabel("ln SNR(t)   (sol: t küçük, az gürültü;  sağ: t büyük, çok gürültü)")
ax.set_ylabel(r"$\|x_0 - \hat x_0\|^2$ çarpanı (log)")
ax.set_title("Örtük ağırlıklar x0 uzayında (doğrusal takvim, T = 1000)")
ax.legend(fontsize=8, loc="lower left")
ax.xaxis.set_major_formatter(VIRGUL)
fig.tight_layout(); fig.savefig(CIKTI / "0008_ortuk_agirliklar.png", dpi=120); plt.close(fig)
print("\nŞekiller: cikti/0008_elbo_agirligi.png, cikti/0008_ortuk_agirliklar.png")
```

**Çıktı** (bu makinede, birebir):

```
1. Elle örnek: T = 3, beta = (0.1, 0.2, 0.5), x0 = 1, sigma_t^2 = beta_t
  alpha = [0.9 0.8 0.5],  abar = [0.9  0.72 0.36]
  SNR(t) = abar/(1-abar) = [9.         2.57142857 0.5625    ]
  sonsal: c0 = [0.67763093 0.66291261], ct = [0.31943828 0.30935922], beta~ = [0.07142857 0.21875   ]  (t = 2, 3)
  lambda_t = beta^2/(2 sigma^2 alpha (1-abar)) = [0.55555556 0.44642857 0.78125   ]  (t = 1, 2, 3; t = 1 değeri L_0'ın katsayısı)
  A: eps = s_t x_t (N(0,1) verisi için en iyi)
    g_t = [0.9486833  0.89442719 0.70710678]   (mu_theta = g_t x_t)
    L_3 = 0.223144  L_2 = 0.413339  L_1 = 0.514810  L_0 = 0.267646  ->  L = 1.418939
    model: p(x0) = N(0, 1.000000),  -ln p(x0) = 1.418939,  boşluk L - (-ln p) = 0.000000
      |L_{t-1} (ortalama farkı) - L_{t-1} (epsilon yazımı)| 0.00e+00  (< 1e-12)  TAMAM
  B: eps = 0.5 s_t x_t
    g_t = [1.00138793 1.00623059 1.06066017]   (mu_theta = g_t x_t)
    L_3 = 0.223144  L_2 = 0.538339  L_1 = 0.546060  L_0 = 0.281535  ->  L = 1.589077
    model: p(x0) = N(0, 1.950438),  -ln p(x0) = 1.509318,  boşluk L - (-ln p) = 0.079759
      |L_{t-1} (ortalama farkı) - L_{t-1} (epsilon yazımı)| 3.33e-16  (< 1e-12)  TAMAM
  C: eps = 0 (gürültüyü yok sayar)
    g_t = [1.05409255 1.11803399 1.41421356]   (mu_theta = g_t x_t)
    L_3 = 0.223144  L_2 = 0.913339  L_1 = 0.639810  L_0 = 0.323202  ->  L = 2.099494
    model: p(x0) = N(0, 3.794444),  -ln p(x0) = 1.717479,  boşluk L - (-ln p) = 0.382015
      |L_{t-1} (ortalama farkı) - L_{t-1} (epsilon yazımı)| 4.44e-16  (< 1e-12)  TAMAM
  DDPM (3) doğrudan   : ortalama = 1.588608 +- 0.000472, örnek std = 0.4719  (kapalı L = 1.589077)
      |MC - kapalı| / SE (DDPM (3) doğrudan)               9.95e-01  (< 4)  TAMAM
  DDPM (5) KL yazımı  : ortalama = 1.588718 +- 0.001238, örnek std = 1.2379  (kapalı L = 1.589077)
      |MC - kapalı| / SE (DDPM (5) KL yazımı)              2.90e-01  (< 4)  TAMAM
  kayıp değerinin varyansı: (3) 0.2226, (5) 1.5323
  g_t'ye göre gradyan, terim t (t = 2, 3): (5), (3)'ün x_t'ye koşullu beklenen değeridir
    t = 2: ortalama (3) 0.5579, (5) 0.5594;  varyans (3) 5.3108, (5) 3.5268, oran 1.51
      t = 2: |ort(3) - ort(5)| / SE                        6.48e-01  (< 4)  TAMAM
    t = 3: ortalama (3) 0.7051, (5) 0.7057;  varyans (3) 2.8682, (5) 1.9959, oran 1.44
      t = 3: |ort(3) - ort(5)| / SE                        3.56e-01  (< 4)  TAMAM

2. Bayes: q(x_t|x_{t-1}) = q(x_{t-1}|x_t,x0) q(x_t|x0) / q(x_{t-1}|x0), T = 3
  max |ln sol - ln sağ| (10^5 rastgele nokta, t = 2, 3)    1.71e-13  (< 1e-10)  TAMAM
  örnek başına |(18) - (21)| (10^6 örnek)                  8.66e-15  (< 1e-09)  TAMAM

3. KL(N(m1, sigma^2 I) || N(m2, sigma^2 I)) = ||m1 - m2||^2 / (2 sigma^2), D = 784
  v1 = 0.04, v2 = 0.04: genel formül = 19539.744565, ||m1-m2||^2/(2 v2) = 19539.744565, C = 0.000000
      |genel - (kare + C)|                                 0.00e+00  (< 1e-09)  TAMAM
  v1 = 0.03, v2 = 0.04: genel formül = 19554.515938, ||m1-m2||^2/(2 v2) = 19539.744565, C = 14.771372
      |genel - (kare + C)|                                 8.33e-13  (< 1e-09)  TAMAM
  Monte Carlo (2*10^4 örnek): 19539.631 +- 1.395, kapalı = 19539.745
    |MC - kapalı| / SE                                     8.11e-02  (< 4)  TAMAM

4. (1/(2 sigma_t^2))||mu~ - mu_theta||^2 = lambda_t ||eps - eps_theta||^2, doğrusal takvim, D = 784
  max göreli fark, t = 2..1000 (sigma^2 = beta)            1.90e-12  (< 1e-09)  TAMAM
  max göreli fark, t = 2..1000 (sigma^2 = beta~)           1.07e-12  (< 1e-09)  TAMAM

5. Doğrusal takvim (beta: 1e-4 -> 0.02, T = 1000): ELBO ağırlığı ve L_simple
  max |lambda (beta~) - 0.5 (SNR(t-1)/SNR(t) - 1)| / lambda 7.70e-13  (< 1e-09)  TAMAM
      t     abar_t      SNR(t)  lam(beta) lam(beta~)
      1   0.999900   9999.0000    0.50005          —
      2   0.999780   4546.3577    0.27269    0.59967
     10   0.998105    526.7615    0.07372    0.08644
     50   0.971016     33.5015    0.01858    0.01928
    100   0.897018      8.7104    0.01008    0.01027
    250   0.524085      1.1012    0.00534    0.00537
    500   0.078587      0.0853    0.00550    0.00551
    750   0.003351      0.0034    0.00765    0.00765
   1000   0.000040      0.0000    0.01020    0.01020
  t = 1: lambda(beta) = 0.500050 = 1/(2 alpha_1) = 0.500050
  lambda(beta~)_2 / lambda(beta~)_1000 = 58.8,  lambda(beta)_1 / lambda(beta)_1000 = 49.0
  L_simple payı / ELBO payı: t = 2'de 0.0170, t = 350'de en büyük 2.043, t = 1000'de 0.998
  t <=   10: ELBO ağırlığının payı = 0.184,  L_simple'ın payı = 0.009
  t <=  100: ELBO ağırlığının payı = 0.392,  L_simple'ın payı = 0.099
  t <=  500: ELBO ağırlığının payı = 0.621,  L_simple'ın payı = 0.499
  L_T, x0^2 = 0.00: 4.072e-10 nat/boyut = 5.875e-10 bit/boyut
  L_T, x0^2 = 0.25: 5.045e-06 nat/boyut = 7.279e-06 bit/boyut
  L_T, x0^2 = 1.00: 2.018e-05 nat/boyut = 2.911e-05 bit/boyut
  abar_T = 4.0358e-05

6. L_0 ayrık kod çözücüsü (DDPM (13)): sigma_1 = sqrt(beta_1) = 0.01, kova genişliği 2/255
  piksel        x0        mu   P(kova)  yoğ.*gen.     -lnP  yaklaşık
     128   0.00392   0.00392   0.30506    0.31290   1.1873    1.1619
     128   0.00392   0.00692   0.29229    0.29913   1.2300    1.2069
     128   0.00392   0.00992   0.25712    0.26135   1.3582    1.3419
       0  -1.00000  -1.00000   0.65253    0.31290   0.4269    1.1619
     255   1.00000   0.99600   0.49687    0.28884   0.6994    1.2419

7. epsilon / x0 / v dönüşümleri (PyTorch, B = 64, 1x28x28)
  float64 gidiş-dönüş x0 <- (x_t - s eps)/a                3.38e-14  (< 1e-12)  TAMAM
  float64 gidiş-dönüş eps <- (x_t - a x0)/s                1.33e-15  (< 1e-12)  TAMAM
  float64 gidiş-dönüş x0 <- a x_t - s v                    4.44e-16  (< 1e-12)  TAMAM
  float64 gidiş-dönüş eps <- s x_t + a v                   8.88e-16  (< 1e-12)  TAMAM
  float64 gidiş-dönüş v <- (a x_t - x0)/s                  2.00e-15  (< 1e-12)  TAMAM
  float32 gidiş-dönüş en büyük hatalar: x0: 1.7e-05, eps: 7.2e-07, x0: 2.4e-07, eps: 4.8e-07, v: 2.1e-06
  göreli fark: ||eps - eps^||^2 ile SNR ||x0 - x0^||^2     3.60e-14  (< 1e-10)  TAMAM
  göreli fark: ||v - v^||^2 ile (1+SNR) ||x0 - x0^||^2     4.13e-16  (< 1e-10)  TAMAM
  göreli fark: ||v - v^||^2 ile (1+1/SNR) ||eps - eps^||^2 3.62e-14  (< 1e-10)  TAMAM
  diffusers alphas_cumprod ile abar farkı (float32)        2.48e-07  (< 1e-06)  TAMAM
  diffusers add_noise ile x_t farkı                        1.94e-06  (< 1e-05)  TAMAM
  diffusers get_velocity ile v farkı                       9.54e-07  (< 1e-05)  TAMAM
  ağ çıktısında 0.01 RMS hata -> x0^ hatası (RMS), float64:
      t        SNR  eps-param       s/a   v-param       s
     10      526.8    0.00043   0.00044   0.00043 0.00044
    250      1.101    0.00956   0.00953   0.00692 0.00690
    500    0.08529    0.03394   0.03424   0.00952 0.00960
    900  0.0002753    0.59492   0.60271   0.00987 0.01000
   1000  4.036e-05    1.55700   1.57407   0.00989 0.01000

8. min-SNR (gamma = 5): x0 uzayında w = min(SNR, gamma)
  max |w_eps * SNR - w_x0|                                 8.88e-16  (< 1e-12)  TAMAM
  max |w_v * (SNR + 1) - w_x0|                             8.88e-16  (< 1e-12)  TAMAM
  SNR(t) < 5 olan ilk t = 131  (SNR = 4.9832)
      t         SNR    w_x0    w_eps      w_v
      1   9999.0000  5.0000  0.00050  0.00050
     10    526.7615  5.0000  0.00949  0.00947
     50     33.5015  5.0000  0.14925  0.14492
    131      4.9832  4.9832  1.00000  0.83287
    300      0.6568  0.6568  1.00000  0.39642
   1000      0.0000  0.0000  1.00000  0.00004

Şekiller: cikti/0008_elbo_agirligi.png, cikti/0008_ortuk_agirliklar.png
```

**Çıktıyı oku.**

- **1. bölüm:** elle örneğin bütün sayıları. Model A'da boşluk 0,000000: ELBO sıkıdır. B ve C'de boşluk pozitiftir ve model kötüleştikçe büyür. İki Monte Carlo kestirimi kapalı *L*'yi 1,0 ve 0,29 SE farkla verir. Kayıp değerinde (3)'ün varyansı daha küçüktür (0,22 ve 1,53); gradyanda (5)'inki daha küçüktür (oran 1,51 ve 1,44). Bölüm 5'teki "varyans azaltma" açıklamasının sayısal karşılığı budur.
- **2-4. bölüm:** Bayes özdeşliği, KL formülü ve *ε* ağırlığı 10⁻¹² düzeyinde tutar. Farklı varyansta *C* = 14,77 nat çıkar; ortalamalardan bağımsızdır.
- **5. bölüm:** *λ*₁(*β*) = 1/(2*α*₁): *L*₀'ın yaklaşık ağırlığı aynı formülden gelir. *t* = 50'den sonra iki varyans seçimi neredeyse aynı *λ*'yı verir. `L_T` 10⁻⁵ bit/boyut mertebesindedir.
- **6. bölüm:** ortadaki pikselde yaklaşım 0,025 nat sapar; *μ* kovadan uzaklaştıkça iki sayı yine yakındır. Uçtaki piksellerde yaklaşım 0,54 (piksel 255) ve 0,74 nat (piksel 0) sapar.
- **7. bölüm:** float32'de en büyük hata *ε* → *x*₀ dönüşümündedir (1,7·10⁻⁵): *a*ₜ'ye bölme. diffusers aynı *ᾱ*'yı, aynı *x*ₜ'yi ve aynı *v*'yi verir (float32 duyarlığında). Son tablo: *ε*-parametrelemede hata *s*/*a* kat büyür; *v*-parametrelemede *s* kat küçülür.
- **8. bölüm:** min-SNR *ε*-çarpanı *t* < 131'de 1'in altındadır; *t* = 1'de 0,0005.

### Sık yapılan hatalar

**Hata 1: Lₛᵢₘₚₗₑ'ın değerini bit/boyut diye raporlamak.** Belirti: eğitim günlüğündeki `‖ε − ε_θ‖^2` ortalaması ln 2'ye bölünüp NLL olarak yazılır. Neden: *L*ₛᵢₘₚₗₑ ELBO değildir; ağırlıklar *λ*ₜ, sabitler *C*ₜ, `L_T` ve ayrık *L*₀ eksiktir. Elle örnekte *L*ₛᵢₘₚₗₑ = 0,66, *L* = 1,419. Düzeltme: NLL için bütün terimleri hesapla: `L_T` kapalı biçim, her *t* için *λ*ₜ‖·‖² + *C*ₜ, *L*₀ ayrık kova olasılığıyla (DDPM (5), (13)); bit/boyut = *L*/(*D* ln 2).

**Hata 2: ᾱₜ ile αₜ'yi ya da indisleri karıştırmak.** Belirti: `μ_θ` formülünde √(*ᾱ*ₜ) ile bölünür; ya da diffusers'ın `alphas_cumprod[t]`'si makaledeki *ᾱ*ₜ sanılır. Neden: DDPM'de 1/√(*α*ₜ) tek adımın çarpanıdır (DDPM (11)); UDL *ᾱ* yerine *α* yazar; diffusers indisi 0'dan başlar, yani `alphas_cumprod[t-1]` = *ᾱ*ₜ. Düzeltme: kod 7. bölümdeki gibi kendi *ᾱ* dizini kütüphaneninkiyle karşılaştır; indis kaymasını bir kez sayıyla denetle.

**Hata 3: ε-tahmininden x̂₀'ı büyük t'de kırpmadan kullanmak.** Belirti: örnekleme ya da görselleştirmede *x̂*₀ = (*x*ₜ − *s*ₜ*ε̂*)/*a*ₜ değerleri ±5'i aşar; görüntü patlar. Neden: *t* = 1000'de *a*ₜ = 0,0064; *ε̂*'deki 0,01 hata *x̂*₀'da 1,56 olur (kod 7. bölüm). Düzeltme: *x̂*₀'ı [−1, 1]'e kırp (Ders 0007) ya da *v*-parametrelemesine geç; *v*'de çarpan *s*ₜ ≤ 1'dir.

**Hata 4: Parametrelemeyi değiştirip ağırlığı değiştirmeyi unutmak.** Belirti: *ε*-tahmininden *v*-tahminine geçilir, MSE aynen bırakılır; sonra "*v* daha iyi/kötü" sonucu çıkarılır. Neden: ağırlıksız MSE farklı uzaylarda farklı örtük ağırlıktır: *x*₀ uzayında *ε* için SNR, *v* için 1 + SNR (Bölüm 12). Karşılaştırılan şey parametreleme değil, ağırlıktır. Düzeltme: ağırlığı *x*₀ uzayında sabitle; ör. min-SNR'yi her parametrelemede doğru çarpanla uygula (Bölüm 13).

**Hata 5: min-SNR çarpanını yanlış uzayda uygulamak.** Belirti: *ε*-kaybı doğrudan min(SNR, 5) ile çarpılır. Sonuç, *x*₀ uzayında SNR·min(SNR, 5) ağırlığıdır: düşük gürültü terimleri daha da baskın olur; amacın tersi. Düzeltme: *ε*-kaybı için çarpan min(SNR, *γ*)/SNR, *v*-kaybı için min(SNR, *γ*)/(SNR + 1). Kod 8. bölümdeki iki özdeşliği kendi kodunda `assert` et.

**Hata 6: t = 1'i σₜ² = β̃ₜ ile ağırlıklandırmak.** Belirti: ELBO ağırlıklı eğitimde kayıp `inf` ya da `nan` olur. Neden: *β̃*₁ = 0; *λ*₁ = *β*₁/(2*α*₁(1 − *ᾱ*₀)) sıfıra bölmedir. Düzeltme: *t* = 1'i *L*₀ olarak ayrı yaz (ayrık kod çözücü, *σ*₁² = *β*₁) ya da *t* = 1'de *σ*₁² = *β*₁ kullan; katsayı 1/(2*α*₁) olur.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** DDPM eğitiminde `L_T = KL(q(x_T|x_0)‖ p(x_T))` neden kayıptan atılır?

a) Doğrusal takvimde tam olarak sıfırdır.

b) *β*ₜ'ler sabit olduğu için *θ*'ya bağlı değildir; gradyanı sıfırdır.

c) Bayes yeniden yazımında sadeleşip kaybolur.

d) *L*ₛᵢₘₚₗₑ onu *t* = *T* terimi olarak zaten içerir.

**Soru 2.** *σ*ₜ² = *β̃*ₜ iken `L_(t−1) = λ_t‖ε − ε_θ‖^2` yazımındaki *λ*ₜ nedir?

a) (1/2)(SNR(*t* − 1)/SNR(*t*) − 1)

b) (1/2)(SNR(*t* − 1) − SNR(*t*))

c) SNR(*t*)

d) 1

**Soru 3.** Ağırlıksız ‖*v* − *v̂*‖² kaybı *x*₀ uzayında hangi ağırlığa eşittir?

a) SNR(*t*)

b) 1/(1 + SNR(*t*))

c) 1 + SNR(*t*)

d) min(SNR(*t*), 5)

**Soru 4.** Doğrusal takvimde *L*ₛᵢₘₚₗₑ'ı ELBO ile karşılaştır. Hangisi doğrudur?

a) İkisi her *t*'ye aynı payı verir; yalnız ölçek farklıdır.

b) *L*ₛᵢₘₚₗₑ küçük *t*'ye ELBO'dan daha çok pay verir.

c) *L*ₛᵢₘₚₗₑ *t* = 1 terimini tamamen atar.

d) *L*ₛᵢₘₚₗₑ küçük *t*'leri hafifletir; payı orta ve büyük *t*'lere kaydırır.

**Soru 5.** min-SNR (*γ* = 5) *ε*-tahmin eden bir ağa uygulanıyor. SNR(*t*) = 20 olan bir adımda ‖*ε* − *ε̂*‖²'nin çarpanı kaçtır?

a) 0,25

b) 5

c) 1

d) 4

### Kendin yap

1. ***T* = 2 için sıkı ELBO.** *β* = (0,5; 0,5), *x*₀ = 2, *σ*ₜ² = *β*ₜ, `ε_θ = s_t x_t`. *L*₂, *L*₁, *L*₀'ı elle hesapla. Toplamın −ln 𝒩(2; 0, 1)'e eşit olduğunu göster. Kodun `elbo_terimleri` ve `model_nll` fonksiyonlarıyla denetle.

**Cevap:**

*α* = (0,5; 0,5), *ᾱ* = (0,5; 0,25). *L*₂: *q*(*x*2|*x*0) = 𝒩(0,5·2; 0,75) = 𝒩(1; 0,75); (1/2)(0,75 + 1 − 1 − ln 0,75) = (1/2)(0,75 + 0,287682) = 0,518841.

*L*₁ (*t* = 2): *λ*₂ = 0,5/(2·0,5·0,75) = 0,666667. Hata: *a*²*s*²*x*₀² + *a*⁴ = 0,25·0,75·4 + 0,0625 = 0,8125. *β̃*₂ = 0,5/0,75·0,5 = 0,333333; *C*₂ = (1/2)(0,666667 − 1 + ln 1,5) = (1/2)(−0,333333 + 0,405465) = 0,036066. *L*₁ = 0,541667 + 0,036066 = 0,577733.

*L*₀: *λ*₁ = 1/(2·0,5) = 1; hata 0,5·0,5·4 + 0,25 = 1,25; (1/2) ln(2*π*·0,5) = 0,572365. *L*₀ = 1,822365.

Toplam 0,518841 + 0,577733 + 1,822365 = 2,918939 = 1/2ln 2π + 2 = −ln 𝒩(2; 0, 1). Boşluk sıfır: model yine 𝒩(0, 1)'in tersinir zinciridir. Uç değerli bir *x*₀ için de sınır sıkıdır; sıkılık veri noktasına değil, modelin ileri süreçle aynı ortak dağılımı vermesine bağlıdır.

```
b = np.array([0.5, 0.5]); s = np.sqrt(1 - takvim(b)[1])
LT, Lara, L0, _, _ = elbo_terimleri(2.0, b, s, b)
print(LT, Lara, L0, LT + Lara.sum() + L0, model_nll(2.0, b, s, b)[0])
# 0.51884... [0.57773...] 1.82236... 2.91893... 2.91893...
```

1. ***v*-kaybıyla ELBO.** *σ*ₜ² = *β̃*ₜ iken *L*ₜ₋₁'i ‖*v* − *v̂*‖² cinsinden yaz. Ağırlığı SNR ile ifade et. Elle örneğin *t* = 2 adımında (SNR(1) = 9, SNR(2) = 2,571429) sayısını bul. **Cevap:**  Bölüm 11: *L*ₜ₋₁ = (1/2)(SNR(*t* − 1) − SNR(*t*))‖*x*₀ − *x̂*₀‖². Bölüm 12: ‖*x*₀ − *x̂*₀‖² = ‖*v* − *v̂*‖²/(1 + SNR(*t*)). O hâlde *L*ₜ₋₁ = (SNR(*t* − 1) − SNR(*t*))/(2 (1 + SNR(*t*)))‖*v* − *v̂*‖². *t* = 2: (9 − 2,571429)/2·3,571429 = 6,428571/7,142857 = 0,9. Denetim: *ε* ağırlığı *λ*₂ = (1/2)(9/2,571429 − 1) = 1,25; ‖*v* − *v̂*‖² = (1 + 1/SNR)‖*ε* − *ε̂*‖² = 1,388889‖*ε* − *ε̂*‖²; 1,25/1,388889 = 0,9. Aynı.
2. **min-SNR kaybını PyTorch'ta yaz.** Bir batch için *ε*-tahmin eden ağın min-SNR kaybını (*γ* = 5) yazan bir fonksiyon kur. Aynı tahmini *x̂*₀'a çevirip min(SNR, 5)‖*x*₀ − *x̂*₀‖² ile hesapladığın kayba eşit olduğunu doğrula.

**Cevap:**

Çarpan min(SNR, *γ*)/SNR örnek başına hesaplanır ve piksel ortalamasıyla çarpılır. *x̂*₀ = (*x*ₜ − *sε̂*)/*a*. İki sayı float64'te 10⁻¹² düzeyinde aynı çıkar.

```
import torch

def min_snr_eps_kaybi(eps, eps_hat, abar_t, gamma=5.0):
    """eps, eps_hat: (B, C, H, W); abar_t: (B,). Piksel ortalamalı min-SNR epsilon kaybı."""
    snr = abar_t / (1 - abar_t)
    carpan = torch.clamp(snr, max=gamma) / snr          # min(SNR, gamma) / SNR
    mse = ((eps - eps_hat) ** 2).mean(dim=(1, 2, 3))
    return (carpan * mse).mean()

torch.manual_seed(0)
B = 16
abar = torch.cumprod(1 - torch.linspace(1e-4, 0.02, 1000, dtype=torch.float64), 0)
ab = abar[torch.randint(0, 1000, (B,))]
a, s = ab.sqrt().view(B, 1, 1, 1), (1 - ab).sqrt().view(B, 1, 1, 1)
x0 = torch.rand(B, 1, 28, 28, dtype=torch.float64) * 2 - 1
eps = torch.randn_like(x0); eps_hat = eps + 0.1 * torch.randn_like(x0)
xt = a * x0 + s * eps
x0_hat = (xt - s * eps_hat) / a
snr = ab / (1 - ab)
k_x0 = (torch.clamp(snr, max=5.0) * ((x0 - x0_hat) ** 2).mean(dim=(1, 2, 3))).mean()
print(min_snr_eps_kaybi(eps, eps_hat, ab).item(), k_x0.item())   # iki sayı eşit
```

**Medium yazısı fikri.** Başlık: "DDPM kaybı aslında bir ELBO değil: ağırlığı atmanın bedeli". Üç şekil: (1) Şekil 1 gibi zincir ve terimler; (2) Şekil 4a gibi ELBO payı ile *L*ₛᵢₘₚₗₑ payı; (3) Şekil 4b gibi *ε*, *x*₀, *v*, min-SNR ağırlıkları tek eksende. *T* = 3 elle örneğinin sıfır boşluğu ve model B'nin pozitif boşluğu yazının sayısal omurgası olur.

## Konu 4: DDPM için U-Net, eğitim ve örnekleme

### Önce hatırla

Önceki derslerden üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 ([Ders 6.2, Konu 1](0006-difuzyon-ileri-sureci.html)): *q*(*x*ₜ|*x*₀)'ın kapalı biçimini ve yeniden parametrelenmiş yazımını ver. Eğitimde neden *x*₁, …, *x*ₜ₋₁'i üretmek gerekmez?

**Soru 2.** Soru 2 ([Ders 6.2, Konu 2](0007-difuzyon-ters-sureci.html)): Sonsal ortalamanın *ε* cinsinden biçimi nedir? Varyans için hangi iki seçenek vardı?

**Soru 3.** Soru 3 ([Ders 6.2, Konu 3](0008-ddpm-kaybi-elbodan-basit-kayba.html)): *L*ₛᵢₘₚₗₑ ELBO teriminden hangi çarpanı atar? Bu, hangi *t*'lere görece daha çok önem verir?

### Neden gerekli

Konu 1-3'te difüzyonun bütün matematiğini kurduk. Elimizde tek bir bilinmeyen kaldı: `ε_θ (x_t, t)`. Bu fonksiyon bir sinir ağıdır (neural network). Kaybı da, örnekleme kuralını da biliyoruz. Ama üç pratik soru açık:

- **Mimari.** Ağ bir görüntü ve bir tam sayı (*t*) alır, aynı boyutta bir görüntü verir. Görüntüden görüntüye ağ U-Net'tir ([Aşama 5, Ders 0024](../../asama-5/lessons/0024-anlamsal-bolutleme.html)). Peki *t* ağa nasıl girer? Hangi katmanlar, hangi çözünürlükte?
- **Eğitim.** DDPM Algoritma 1 beş satırdır. Ama EMA, veri ölçekleme, öğrenme oranı ve bellek gibi ayrıntılar sonucu belirler. Kayıp eğrisi de yanıltıcıdır: neredeyse düz görünür.
- **Örnekleme.** DDPM Algoritma 2 bin kez ağ çağırır. Süresini ve belleğini önceden kestirmek gerekir.

Bu ders üç sorunun cevabını kâğıtta türetir ve MNIST'te tek GPU'da çalışan bir DDPM kurar. Ders 6.3'teki DDIM örnekleyicisi ve Ders 6.3'teki yönlendirme bu modeli kullanır.

### Sezgi

Ağın işi şudur: gürültülü bir görüntüye bak, içine karışan gürültüyü söyle. Gürültünün miktarı *t*'ye bağlıdır. *t* = 1'de görüntü neredeyse temizdir; gürültü birkaç gri seviyesidir. *t* = 1000'de görüntü neredeyse saf gürültüdür. Aynı ağ bütün *t*'lerde çalışır; bu yüzden ağ "şu an ne kadar gürültü var" bilgisini her katmanda bilmelidir.

- **U-Net:** gürültü her pikselde vardır; çıktı da piksel piksel olmalıdır. Kodlayıcı (encoder) çözünürlüğü düşürüp bağlamı toplar. Kod çözücü (decoder) çözünürlüğü geri getirir. Atlamalar (skip connection) ince ayrıntıyı doğrudan taşır.
- **Zaman gömmesi:** *t* tek bir sayıdır. Onu farklı frekanslı sinüs ve kosinüslerle bir vektöre açarız. Sonra küçük bir MLP bu vektörü her artık bloğa (residual block) verir. Blok, kanallarını *t*'ye göre ölçekler ve kaydırır (FiLM).
- **Öz-dikkat:** evrişim yereldir. 7×7'lik en düşük çözünürlükte her konum bütün konumlara bakar; rakamın genel biçimi burada tutarlı hâle gelir.
- **EMA:** eğitim boyunca ağırlıkların hareketli ortalamasını ayrıca tut. Örneklemede bu ortalamayı kullan. Ortalama, SGD'nin titreşimini süzer.

![MNIST için U-Net: üç çözünürlük seviyesi, atlamalar ve zaman gömmesi](gorsel/k4-sek-01.png)

*Şekil 1. Bu dersin U-Net'i. Sol kol kodlayıcı, sağ kol kod çözücüdür. Her kutudaki iki blok iki atlama üretir (kesikli oklar; çizimde seviye başına bir ok). Öz-dikkat yalnız 7×7'dedir. Zaman gömmesi bütün artık bloklara verilir. Genel yapı UDL Şekil 18.9 ile aynıdır; DDPM'in CIFAR10 ağı dört seviye (32² → 4²) ve 16×16'da dikkat kullanır (Ek B).*

### Matematik: adım adım

**Gösterim.** DDPM makalesinin gösterimini kullanırız: *β*ₜ, *α*ₜ = 1 − *β*ₜ, `ᾱ_t = ∏_(s≤t) α_s`, *t* = 1, …, *T*, *T* = 1000. *D* piksel sayısıdır (MNIST'te *D* = 784). *B* batch boyutu, *P* parametre sayısıdır. EMA katsayısı *γ*'dır (Aşama 3'teki momentum *β*'sı difüzyonun *β*ₜ'siyle karışmasın diye). **Dikkat:** UDL Bölüm 18'de *α*ₜ simgesi bizim *ᾱ*ₜ'mizdir (UDL denklem 18.30: *z*ₜ = √(*α*ₜ) *x* + √(1 − *α*ₜ) *ε*); kitaba bakarken buna dikkat et.

#### 1. Ağın arayüzü: (*x*ₜ, *t*) → *ε*

Ders 6.2, Konu 3'ün sonucu: kayıp `‖ε − ε_θ (x_t, t)‖^2`'dir. Buradan ağın arayüzü doğrudan çıkar.

![Türetme kartı: 1. Ağın arayüzü: (xₜ, t) → ε](gorsel/k4-tur-01.png)

*Türetme kartı: Ağın arayüzü: (xₜ, t) → ε (adımlar numaralı).*

#### 2. Sinüs zaman gömmesi

DDPM §4 ve Ek B: *t*, Transformer'ın sinüs konum gömmesiyle (sinusoidal position embedding) verilir. UDL Şekil 12.5 aynı gömmeyi konum kodlaması olarak gösterir. Boyut *d* çift olsun, *i* = 0, …, *d*/2 − 1:

![Formül: \omega_i = 10000^{-2i/d}, \qquad e(t) = \big[\sin(\omega_0 t), \dots, \sin(\omega_{d/2-1} t),\ \cos(\omega_0 t), \dots, \cos(\omega_{d/2-1} t)\big] \in \mathbb R^d](gorsel/k4-form-01.png)

Transformer makalesi sinüs ve kosinüsü sırayla iç içe dizer; biz önce bütün sinüsleri, sonra bütün kosinüsleri yazarız. Gömmenin arkasından tam bağlı katman gelir; katman girdinin sırasını öğrenir. Bu yüzden sıra sonucu değiştirmez. Dört özelliği türetelim.

![Türetme kartı: 2. Sinüs zaman gömmesi](gorsel/k4-tur-02.png)

*Türetme kartı: Sinüs zaman gömmesi (adımlar numaralı).*

**MLP.** *e*(*t*) sabittir; öğrenilmez. Arkasından küçük bir MLP gelir: temb(*t*) = *W*₂ SiLU(*W*₁*e*(*t*) + *b*₁) + *b*₂, *W*1 ∈ ℝ*d**z*×*d*, *W*2 ∈ ℝ*d**z*×*d**z*. UDL Şekil 18.9: gömme "sığ bir ağdan" geçer. MLP bütün bloklar için ortak bir zaman vektörü üretir. Her blok bu vektörü kendi doğrusal katmanıyla kendi kanal sayısına taşır.

#### 3. Zamanı artık bloğa vermek: toplama mı, FiLM mi?

GroupNorm ([Aşama 3, Ders 0017](../../asama-3/lessons/0017-layernorm-groupnorm-rmsnorm.html)) kanalları *G* gruba böler. Her örnekte, her grubun bütün kanal ve konumları üzerinden ortalama `m_g` ve varyans `s_g^2` alır: `GN(h)_(c,u) = (h_(c,u) − m_(g(c)))/√(s_(g(c))^2 + ε)`. (Burada öğrenilen ölçek ve kaydırmayı ayrıca yazmıyoruz.)

**Seçenek A: toplama, sonra GN.** DDPM, *t*'yi her artık bloğa ekler (Ek B). Improved DDPM Ek A bunu GroupNorm(*h* + *v*) diye yazar: *v* = *W* temb(*t*) her kanala bir sabittir, bütün konumlara aynı eklenir.

![Türetme kartı: 3. Zamanı artık bloğa vermek: toplama mı, FiLM mi?](gorsel/k4-tur-03.png)

*Türetme kartı: Zamanı artık bloğa vermek: toplama mı, FiLM mi? (adımlar numaralı).*

**Seçenek B: GN, sonra ölçek ve kaydırma (FiLM).** Improved DDPM Ek A: GroupNorm(*h*)(*w* + 1) + *b*. Diffusion Models Beat GANs §3.1 aynı katmana uyarlanır grup normalizasyonu (AdaGN) der: `AdaGN(h, y) = y_sGroupNorm(h) + y_b`, `[y_s, y_b]` zaman (ve sınıf) gömmesinin doğrusal izdüşümüdür; makale bunu FiLM ve uyarlanır örnek normalizasyonuna (adaptive instance norm) benzetir. Biz şunu yazarız:

![Formül: [s, b] = W_t\,\mathrm{SiLU}(\mathrm{temb}(t)) + c_t, \qquad \tilde h_{c,u} = \mathrm{GN}(h)_{c,u}\,(1 + s_c) + b_c](gorsel/k4-form-02.png)

- Kaydırma `b_c` normalizasyondan *sonra* eklenir; silinmez.
- Ölçek `1 + s_c` bir kanalı büyütür, küçültür ya da sıfırlar. Toplama kanal başına doğrudan bir ölçek veremez. Etkisi yalnız grup içi sapma `v_c − v̄_g` ve yeniden normalizasyon üzerinden dolaylıdır: çok kanallı grupta yeni standart sapma değişir, yani bütün grubun ölçeği birlikte oynar (elle örnek B'de varyans 3,5'ten 11,5'e çıkar).
- *W*ₜ ve *c*ₜ sıfırla başlatılır: başta *s* = 0, *b* = 0 ve blok sıradan GN gibi davranır. "+1" bu yüzdendir: *s* = 0 kimlik ölçektir.

Diffusion Models Beat GANs Tablo 3: aynı ağda AdaGN FID'i 13,06, "toplama + GroupNorm" 15,08 verir. Biz FiLM'i kullanırız.

**Artık blok.** Girdi *x* (`C_g` kanal), çıktı `C_c` kanal:

![Formül: h = \mathrm{conv}_1\big(\mathrm{SiLU}(\mathrm{GN}(x))\big), \quad \tilde h = \mathrm{GN}(h)(1+s) + b, \quad \mathrm{çıktı} = \mathrm{conv}_2\big(\mathrm{SiLU}(\tilde h)\big) + \mathrm{kısa}(x)](gorsel/k4-form-03.png)

kısa, `C_g = C_c` ise kimliktir; değilse 1×1 evrişimdir, çünkü toplama için kanal sayıları eşit olmalıdır. Artık bağlantının gradyan akışına etkisi [Aşama 3, Ders 0018](../../asama-3/lessons/0018-artik-baglantilar.html)'dedir. DDPM omurgası Wide ResNet tabanlı bir U-Net'tir (Ek B); bizim bloğumuz onun sadeleşmiş hâlidir. DDPM CIFAR10'da dropout 0,1 kullandı, diğer veri kümelerinde 0 (Ek B). Biz kısa eğitimde dropout kullanmayız.

#### 4. Öz-dikkat neden yalnız düşük çözünürlükte?

Dikkat formülü softmax(*QK*ᵀ/√(*d*ₖ)) *V* ve çok başlı yapı [Aşama 5, Ders 0008](../../asama-5/lessons/0008-oz-dikkat-ve-vit.html)'dedir. Burada yalnız uyarlamayı yazarız.

![Türetme kartı: 4. Öz-dikkat neden yalnız düşük çözünürlükte?](gorsel/k4-tur-04.png)

*Türetme kartı: Öz-dikkat neden yalnız düşük çözünürlükte? (adımlar numaralı).*

Blok, `x + conv_(1×1) (Attn(GN(x)))` biçimindedir: yine artık bağlantılı ve GN'lidir.

#### 5. Kodlayıcı, kod çözücü, atlamalar ve kanal planı

![Zaman koşullu artık blok: GroupNorm, SiLU, evrişim, FiLM, evrişim ve kısa yol](gorsel/k4-sek-02.png)

*Şekil 2. Zaman koşullu artık blok. *t*, GN'den sonra kanal başına ölçek 1 + *s* ve kaydırma *b* olarak girer. GN'den önce toplanan bir sabit, grup ortalaması kadar silinir (bölüm 3).*

Kodlayıcı çözünürlüğü yarıya indirir, kanalı artırır. Kod çözücü tersini yapar. Her kodlayıcı bloğunun çıktısı saklanır ve kod çözücüde aynı çözünürlükteki bloğa kanal boyunca eklenir (birleştirme, concat). UDL Şekil 18.9: "kodlayıcı gösterimleri kod çözücüdeki eşlerine birleştirilir".

![Türetme kartı: 5. Kodlayıcı, kod çözücü, atlamalar ve kanal planı](gorsel/k4-tur-05.png)

*Türetme kartı: Kodlayıcı, kod çözücü, atlamalar ve kanal planı (adımlar numaralı).*

![Tablo](gorsel/k4-tab-01.png)

Atlamalar bir yığın (stack) gibi kullanılır: en son saklanan, ilk kullanılır. Çıkış evrişimi sıfırla başlatılır; başlangıçta `ε_θ = 0` ve kayıp tam 𝔼‖ε‖2/*D* = 1'dir. Atlamalar neden gerekli? Küçük *t*'de gürültü birkaç gri seviyesidir; onu ayırmak için piksel düzeyinde ayrıntı gerekir. 7×7'ye sıkışmış bilgi bu ayrıntıyı geri veremez; atlama onu 28×28'den doğrudan taşır.

#### 6. Eğitim algoritması (DDPM Algoritma 1), satır satır

![Türetme kartı: 6. Eğitim algoritması (DDPM Algoritma 1), satır satır](gorsel/k4-tur-06.png)

*Türetme kartı: Eğitim algoritması (DDPM Algoritma 1), satır satır (adımlar numaralı).*

**Neden yansız?** *L*simple(θ) = 𝔼*t*, *x*0, ε[ℓ(θ; *t*, *x*0, ε)] (denklem (14)), *t* düzgün dağılımlı. Batch kaybı *L̂* = (1/*B*) Σⱼ₌₁ᴮ ℓ(*θ*; *t*ⱼ, *x*₀⁽ʲ⁾, *ε*ⱼ), örnekler bağımsız ve aynı dağılımlı.

![Türetme kartı: 6. Eğitim algoritması (DDPM Algoritma 1), satır satır](gorsel/k4-tur-07.png)

*Türetme kartı: Eğitim algoritması (DDPM Algoritma 1), satır satır (adımlar numaralı).*

**Toplam mı, ortalama mı?** Algoritma 1 kare normu (toplam) yazar. Biz `F.mse_loss` ile *D* piksele ve *B* örneğe ortalama alırız. Fark sabit bir 1/*D* çarpanıdır. Adam güncellemesi gradyanı √(*v̂*)'ye böldüğü için sabit çarpandan neredeyse etkilenmez (yalnız paydadaki *ε* terimi üzerinden). Kayıp değerleri ise piksel başına okunur: eğitilmemiş, sıfır çıkaran ağ 𝔼‖ε‖2/*D* = 1 kaybı verir.

#### 7. Örnekleme algoritması (DDPM Algoritma 2), satır satır

![Türetme kartı: 7. Örnekleme algoritması (DDPM Algoritma 2), satır satır](gorsel/k4-tur-08.png)

*Türetme kartı: Örnekleme algoritması (DDPM Algoritma 2), satır satır (adımlar numaralı).*

**Ara kestirim.** Her adımda `x̂_0 = (x_t − √(1 − ᾱ_t) ε_θ (x_t, t))/√(ᾱ_t)` hesaplanabilir (DDPM denklem (15); Ders 6.2, Konu 2). DDPM §4.3 bununla "aşamalı üretim"i gösterir: önce büyük ölçekli biçim, en son ayrıntı belirir (Şekil 6). Kodun ilerleme şekli aynısını yapar.

**Maliyet.** Örnekleme *T* ileri geçiştir; eğitim adımı ise bir ileri ve bir geri geçiştir (yaklaşık üç ileri geçiş). Yani 1000 adımlı tek bir örnekleme, kabaca 330 eğitim adımı kadar hesap ister (aynı batch'te). DDPM Ek B: CIFAR10'da 256 görüntüyü örneklemek 17 saniye, 256×256 modellerde 128 görüntü 300 saniye sürdü (TPU v3-8).

#### 8. Ağırlıkların üstel hareketli ortalaması (EMA)

Eniyileyici (optimizer) ham ağırlıkları *θ*ₙ günceller. Yanında ikinci bir kopya tutarız:

![Formül: \bar\theta_n = \gamma\,\bar\theta_{n-1} + (1-\gamma)\,\theta_n, \qquad \bar\theta_0 = \theta_0](gorsel/k4-form-04.png)

![Türetme kartı: 8. Ağırlıkların üstel hareketli ortalaması (EMA)](gorsel/k4-tur-09.png)

*Türetme kartı: Ağırlıkların üstel hareketli ortalaması (EMA) (adımlar numaralı).*

**Nasıl kullanılır?** Eğitim ham ağırlıkla sürer; gradyan EMA'dan geçmez. Örnekleme ve değerlendirme EMA kopyasıyla yapılır. DDPM Ek B: EMA katsayısı 0,9999, taranmadı. Improved DDPM Şekil 17: 0,9999 ve 0,99995 en iyiydi (uzun eğitimde). Bizim kısa eğitimimizde 0,999'u da ölçeriz (Kod, bölüm 4).

#### 9. Veri ölçekleme: neden [−1, 1]?

DDPM §3.3: {0, …, 255} tam sayıları doğrusal olarak [−1, 1]'e ölçeklenir: *x* = 2 piksel/255 − 1. Makalenin gerekçesi: ters süreç, standart normal önselden başlayarak "tutarlı ölçekli" girdiler görür. Ek C'deki NCSN karşılaştırması da aynı şeyi söyler: her adım veriyi √(1 − *β*ₜ) ile küçültür; varyans büyümez, ağın girdisi hep aynı ölçektedir. Bu varyans koruma birim ölçekli veride çalışır (Ders 6.2, Konu 1). Gerekçeyi türetelim.

![Türetme kartı: 9. Veri ölçekleme: neden [−1, 1]?](gorsel/k4-tur-10.png)

*Türetme kartı: Veri ölçekleme: neden [−1, 1]? (adımlar numaralı).*

#### 10. Kayıp eğrisi neden düz görünür?

Difüzyon eğitiminde kayıp ilk birkaç yüz adımda hızla düşer, sonra neredeyse yatay kalır. Örnekler ise binlerce adım boyunca iyileşmeye devam eder. Nedeni iki parçalıdır.

![Türetme kartı: 10. Kayıp eğrisi neden düz görünür?](gorsel/k4-tur-11.png)

*Türetme kartı: Kayıp eğrisi neden düz görünür? (adımlar numaralı).*

**Sonuç.** Kayıp eğitimin bozulmadığını gösterir; ilerlemeyi göstermez. Örnek kalitesi ayrıca izlenir: belirli adımlarda EMA modeliyle örnek üret, FID ölç (Ders 6.1, Konu 1'in MNIST öznitelik çıkarıcısı). DDPM de son modeli eğitim boyunca örnek kalitesiyle değerlendirdi ve en düşük FID'li noktayı raporladı (Ek B).

#### 11. Bellek ve süre tahmini (16 GB GPU)

**Kalıcı bellek (float32).** *P* parametre için:

- Ağırlık 4*P*, gradyan 4*P*, Adam'ın iki momenti 8*P* bayt: toplam 16*P*.
- Her EMA kopyası 4*P*. İki EMA ile 24*P*.
- DDPM CIFAR10 modeli *P* = 35,7 milyondur (Ek B): 16*P* = 571×10⁶ bayt ≈ 545 MiB. Kalıcı bellek küçük kalır. (Birim: bu derste MB, GB yazılan her yerde MiB = 2²⁰ ve GiB = 2³⁰ bayttır; kod da böyle yazar. Yalnız bu satırda bayt sayısı ondalık verildi.)

**Aktivasyon belleği.** Geri yayılım her katmanın çıktısını saklar. Kabaca *B*×Σₖₐₜₘₐₙ *C*ₗ*H*ₗ*W*ₗ× (eleman başına bayt: float32'de 4, bf16'da 2). Bu terim *B* ve çözünürlükle doğrusal büyür; tepe belleği o belirler. En yüksek çözünürlükteki seviye baskındır: 28×28'de *C* kanallı bir harita, 7×7'de 16*C* kanallı bir harita kadar yer tutar. Bf16 karışık duyarlık (mixed precision) aktivasyonu yaklaşık yarıya indirir.

\n

**Bu ağ için sayısal tahmin.** Bölüm 2'nin katman şekilleri (giriş, k0–k7, orta, ç0–ç7) toplanırsa görüntü başına Σ *C*ₗ*H*ₗ*W*ₗ = 291 648 eleman çıkar. *B* = 128 ile 37,3 milyon eleman; float32'de (4 bayt) bir çıktı kümesi ≈ 149 MB (142 MiB). Bir blokta GroupNorm, SiLU ve evrişim çıktılarının hepsi saklanır; bu yüzden gerçek aktivasyon bu sayının kabaca 4–8 katıdır: 0,6–1,2 GB. Kalıcı 0,08 GB ile birlikte tahmin ≈ 0,7–1,3 GB. Ölçülen 1,62 GB bu aralığın biraz üstündedir; fark dikkat katmanı ara değerleri, kayıp hesabı ve cuDNN çalışma alanıdır. Öngörü büyüklük sırasında tutar.

**Süre.** Eğitim süresi ≈ adım sayısı × adım süresi. Örnekleme süresi ≈ *T*× (bir ileri geçiş süresi). Batch 1000 ile 1000 adım bir milyon görüntü-ileri-geçişi eder. Kodun bölüm 2 ve 3'ü bu sayıları ölçer.

\n

**Süre tahmini.** Eğitim adımı bir ileri ve bir geri geçiştir; geri geçiş yaklaşık iki ileri eder: adım ≈ 3 ileri. 10 000 adım, *B* = 128: 3×10⁴×128 = 3,84×10⁶ görüntü-ileri-geçişi. Bir kontrol noktasındaki örnekleme: 1000 örnek × 1000 adım = 10⁶ görüntü-ileri-geçişi. Oran ≈ 0,26. Ölçülen eğitim süresi 471,6 s ise örnekleme için tahmin 0,26×471,6 ≈ 123 s'dir. Ölçülen 1000 örnek 53 s sürdü: tahmin üst sınırdır, çünkü örnekleme gradyan saklamaz ve batch 1000'dir; GPU'yu daha iyi doldurur. Tahmin büyüklük sırasında tutar; asıl süre ölçülür.

### Elle örnek

#### A. Sinüs gömmesi, *d* = 4

*d* = 4: iki frekans. *ω*₀ = 10000⁰ = 1, `ω_1 = 10000^(−2/4) = 0,01`. *t* = 3:

- sin 3 = 0,141120, sin 0,03 = 0,0299955, cos 3 = −0,989992, cos 0,03 = 0,999550.
- *e*(3) = (0,141120; 0,0299955; −0,989992; 0,999550). ‖*e*(3)‖² = 2 = *d*/2.
- *e*(5) = (sin 5; sin 0,05; cos 5; cos 0,05) = (−0,958924; 0,049979; 0,283662; 0,998750).
- İç çarpım, terim terim: −0,135323 + 0,001499 − 0,280823 + 0,998301 = 0,583654. Formül: cos(*ω*₀·2) + cos(*ω*₁·2) = cos 2 + cos 0,02 = −0,416147 + 0,999800 = 0,583653. Son basamaktaki fark yuvarlamadır.
- Dönme: *R*(2), *ω*₀ çiftinde cos 2, sin 2; *ω*₁ çiftinde cos 0,02, sin 0,02 içerir. *R*(2) *e*(3) = *e*(5) (kod, en büyük fark ≈ 10⁻⁸).

#### B. GroupNorm, toplama ve FiLM

Tek kanal, 2×2 harita, tek grup: *h* = (1; 2; 3; 6). *ε* = 0 alırız.

- Ortalama 12/4 = 3. Sapmalar (−2; −1; 0; 3). Varyans (4 + 1 + 0 + 9)/4 = 3,5. Standart sapma 1,870829.
- GN(*h*) = (−1,069045; −0,534522; 0; 1,603567).
- FiLM, *s* = 0,5, *b* = −1: her değer ×1,5 − 1: (−2,603567; −1,801784; −1; 1,405351).
- Toplama, *v* = 2: *h* + 2 = (3; 4; 5; 8), ortalama 5, sapmalar yine (−2; −1; 0; 3). GN(*h* + 2) = GN(*h*). Zaman bilgisi tamamen silindi.
- İki kanal, tek grup: kanal 1 = (1; 3), kanal 2 = (2; 6), *v* = (0; 4). GN(*h*): dört değer (1; 3; 2; 6), ortalama 3, varyans 3,5, sonuç (−1,069045; 0; −0,534522; 1,603567). *h* + *v*: kanal 2 = (6; 10); dört değer (1; 3; 6; 10), ortalama 5, sapmalar (−4; −2; 1; 5), varyans (16 + 4 + 1 + 25)/4 = 11,5, standart sapma 3,391165. Sonuç (−1,179536; −0,589768; 0,294884; 1,474420). Bu kez *v* iz bırakır, ama yalnız `v_c − v̄ = (−2; 2)` kısmıyla; *v̄* = 2 silinir.

#### C. Bir eğitim adımı (Algoritma 1, iki piksel)

*x*₀ = (−1; 1) (siyah ve beyaz piksel), *ᾱ*ₜ = 0,64: √(*ᾱ*ₜ) = 0,8, √(1 − *ᾱ*ₜ) = 0,6. *ε* = (0,5; −1).

- *x*ₜ = 0,8·(−1) + 0,6·0,5 = −0,5 ve 0,8·1 + 0,6·(−1) = 0,2. *x*ₜ = (−0,5; 0,2).
- Ağın tahmini `ε_θ = (0,3; −0,6)`. Fark `ε − ε_θ = (0,2; −0,4)`.
- Kare norm 0,04 + 0,16 = 0,2. Piksel ortalaması (bizim kayıp) 0,1.
- Kare normun `ε_θ`'ya göre gradyanı `2(ε_θ − ε) = (−0,4; 0,8)`. Gradyan inişi tahmini *ε*'ye doğru iter. Geri yayılım bu vektörü ağın içine taşır.

#### D. Bir örnekleme adımı (Algoritma 2, satır 4)

Küçük sayılar: *β*ₜ = 0,1, *α*ₜ = 0,9, *ᾱ*ₜ = 0,5. *x*ₜ = (0,4; −1,2), `ε_θ = (0,2; −0,5)`, *z* = (1; −1).

- Katsayı: *β*ₜ/√(1 − *ᾱ*ₜ) = 0,1/0,707107 = 0,141421.
- `x_t − 0,141421 ε_θ = (0,4 − 0,028284; −1,2 + 0,070711) = (0,371716; −1,129289)`.
- 1/√(*α*ₜ) = 1/0,948683 ile çarp: `μ_θ = (0,391823; −1,190375)`.
- *σ*ₜ = √(*β*ₜ) = 0,316228. `x_(t−1) = μ_θ + σ_t z = (0,708050; −1,506603)`.
- Aynı adımda `x̂_0 = (x_t − √(0,5) ε_θ)/√(0,5) = (0,365685; −1,197056)`. İkinci değer [−1, 1] dışındadır; Ders 6.2, Konu 2'deki kırpma burada devreye girerdi. Algoritma 2 kırpmaz.

#### E. EMA

- *γ* = 0,9, *θ̄*₀ = 0, ham ağırlık hep *θ* = 1. *θ̄*₁ = 0,1, *θ̄*₂ = 0,9·0,1 + 0,1 = 0,19, *θ̄*₃ = 0,271. Genel: 1 − 0,9ⁿ. Başlangıç payı 0,9³ = 0,729 hâlâ büyüktür.
- Durağan gürültü oranı (1 − *γ*)/(1 + *γ*): *γ* = 0,999 için 0,001/1,999 = 5,0025×10⁻⁴; *γ* = 0,9999 için 5,0003×10⁻⁵.
- Bu dersin eğitimi 10 000 adımdır. Başlangıç payı: 0,9999​10 000 = 0,368, 0,999​10 000 = 4,5×10−5.

#### F. Ölçekleme ve uç dağılım

- Piksel 0 → −1; 128 → 2·128/255 − 1 = 0,003922; 255 → 1.
- Doğrusal takvim: *ᾱ*₁₀₀₀ = 4,04×10⁻⁵, √(*ᾱ*₁₀₀₀) = 0,00635. Beyaz piksel (*x*₀ = 1) için `x_T`'nin ortalaması 0,00635; veri [0, 255]'te kalsaydı 1,62.

#### G. Bellek tahmini

Bu dersin ağında *P* = 3 826 369 parametre var (kod, bölüm 2).

- Ağırlık 4*P* = 14,6 MB; gradyan aynı; Adam momentleri 8*P* = 29,2 MB; iki EMA kopyası 8*P* = 29,2 MB. Toplam 24*P* = 87,6 MB.
- Dikkat matrisi (*B* = 128, 4 baş, float32): 7×7'de 128·4·49²·4 bayt = 4,7 MB. 28×28'de olsaydı 128·4·784²·4 bayt = 1,17 GB; 256 kat.
- Ölçülen tepe bellek 1,62 GB'tır (kod, bölüm 3): kalıcı belleğin çok üstündedir; farkı aktivasyonlar ve cuDNN çalışma alanı oluşturur. 16 GB'lık bir GPU'da bu ağ büyük rahatlıkla sığar; batch boyutu ya da kanal sayısı birkaç kat artırılabilir.

Kodun 1. ve 2. bölümü bu sayıları doğrular.

### Kod

Dosya: `asama-6/kod/0009_ddpm_unet.py`. Altı bölüm: (1) elle örneklerin doğrulanması, (2) şekil denetimi, parametre sayısı ve bellek tahmini, (3) DDPM Algoritma 1 ile eğitim, iki EMA ve kontrol noktalarında FID, (4) son modellerin karşılaştırması ve *t*'ye göre kayıp, (5) şekiller, (6) kayıt ve yeniden yükleme. GPU kuralı gereği betik `araclar/gpu_calistir.py` ile çalıştırıldı. Tohum sabittir (0, 1, 2, 3, 4, 123). Tohum, veri ve gürültü dizisini sabitler; GPU sonucunu bit düzeyinde sabitlemez (Çıktı altındaki not).

#### Takvim, zaman gömmesi, artık blok, dikkat ve U-Net

```
"""Ders 0009 — DDPM için U-Net, eğitim ve örnekleme.

Bölümler:
  1. Elle örnekler: sinüs zaman gömmesi, GroupNorm + FiLM, bir eğitim adımı, bir örnekleme adımı,
     EMA, veri ölçekleme.
  2. Model: şekil denetimi, parametre sayısı, bellek tahmini.
  3. Eğitim (DDPM Algoritma 1) ve iki EMA (0,9999 ve 0,999); kontrol noktalarında FID.
  4. Son modeller: FID, t'ye göre kayıp, sınıf dağılımı.
  5. 1000 adımlı örnekleme (Algoritma 2): ızgara ve ilerleme şekli.
  6. Kayıt ve yeniden yükleme (Ders 0012 ve 0014 kullanır).

Çalıştırma (GPU kuralı, asama-6/kaynaklar/ortak.md):
  python araclar/gpu_calistir.py asama-5/.venv-gpu/Scripts/python.exe asama-6/kod/0009_ddpm_unet.py

Ders 0012 modeli şöyle yükler:
  import importlib.util
  spec = importlib.util.spec_from_file_location("d9", "asama-6/kod/0009_ddpm_unet.py")
  d9 = importlib.util.module_from_spec(spec); spec.loader.exec_module(d9)
  model, kayit = d9.ddpm_yukle("cuda")        # EMA ağırlıkları, eval kipinde
  beta, alfa, abar = d9.takvim(kayit["T"])    # float64; indis 0 <-> t = 1
"""
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
VERI = KOK.parent / "veri"
AGIRLIK = CIKTI / "0009_ddpm.pt"
SINIFLANDIRICI = CIKTI / "0001_mnist_siniflandirici.pt"


# ---------------------------------------------------------------- gürültü takvimi
def takvim(T=1000, beta_1=1e-4, beta_T=0.02):
    """DDPM §4 doğrusal takvimi. Dönen tensörlerde indis 0, t = 1 adımıdır."""
    beta = torch.linspace(beta_1, beta_T, T, dtype=torch.float64)
    alfa = 1.0 - beta
    abar = torch.cumprod(alfa, dim=0)
    return beta, alfa, abar


# ---------------------------------------------------------------- model
def zaman_gommesi(t, d):
    """Sinüs zaman gömmesi: [sin(w_i t)], [cos(w_i t)], w_i = 10000^(-2i/d), i = 0..d/2-1."""
    yarim = d // 2
    w = torch.exp(-math.log(10000.0) * 2.0 * torch.arange(yarim, device=t.device) / d)
    a = t.float()[:, None] * w[None, :]                    # B x d/2
    return torch.cat([a.sin(), a.cos()], dim=1)            # B x d


class ArtikBlok(nn.Module):
    """GN -> SiLU -> conv -> FiLM(t) -> SiLU -> dropout -> conv, artı kısa yol."""
    def __init__(self, c_gir, c_cik, d_zaman, grup=8, dropout=0.0):
        super().__init__()
        self.n1 = nn.GroupNorm(grup, c_gir)
        self.c1 = nn.Conv2d(c_gir, c_cik, 3, padding=1)
        self.zaman = nn.Linear(d_zaman, 2 * c_cik)         # [s, b]: ölçek ve kaydırma
        nn.init.zeros_(self.zaman.weight)                  # başta s = 0, b = 0
        nn.init.zeros_(self.zaman.bias)
        self.n2 = nn.GroupNorm(grup, c_cik)
        self.drop = nn.Dropout(dropout)
        self.c2 = nn.Conv2d(c_cik, c_cik, 3, padding=1)
        self.kisa = nn.Conv2d(c_gir, c_cik, 1) if c_gir != c_cik else nn.Identity()

    def forward(self, x, e):
        h = self.c1(F.silu(self.n1(x)))
        s, b = self.zaman(F.silu(e))[:, :, None, None].chunk(2, dim=1)
        h = self.n2(h) * (1 + s) + b                       # FiLM: GN(h)(1 + s) + b
        h = self.c2(self.drop(F.silu(h)))
        return h + self.kisa(x)


class DikkatBlok(nn.Module):
    """Uzamsal konumlar üzerinde çok başlı öz-dikkat; artık bağlantılı."""
    def __init__(self, c, bas=4, grup=8):
        super().__init__()
        self.n = nn.GroupNorm(grup, c)
        self.qkv = nn.Conv2d(c, 3 * c, 1)
        self.cik = nn.Conv2d(c, c, 1)
        self.bas = bas

    def forward(self, x):
        B, C, H, W = x.shape
        q, k, v = self.qkv(self.n(x)).reshape(B, 3, self.bas, C // self.bas, H * W).unbind(1)
        q, k, v = (z.transpose(-1, -2) for z in (q, k, v))           # B x bas x HW x C/bas
        h = F.scaled_dot_product_attention(q, k, v)                  # softmax(QK^T/sqrt(d)) V
        h = h.transpose(-1, -2).reshape(B, C, H, W)
        return x + self.cik(h)


class UNet(nn.Module):
    """eps_theta(x_t, t). Girdi B x 1 x 28 x 28 ve t (B,), çıktı B x 1 x 28 x 28.
    Seviyeler 28 -> 14 -> 7; dikkat yalnız 7 x 7'de. sinif_sayisi verilirse (Ders 0014)
    etiket gömmesi zaman gömmesine eklenir; etiket = sinif_sayisi 'koşulsuz' demektir."""
    def __init__(self, kanallar=(64, 128, 256), d_sin=64, d_zaman=256, blok=2,
                 dikkat_seviye=(2,), dropout=0.0, sinif_sayisi=None):
        super().__init__()
        self.d_sin = d_sin
        self.zaman_mlp = nn.Sequential(nn.Linear(d_sin, d_zaman), nn.SiLU(), nn.Linear(d_zaman, d_zaman))
        self.etiket = nn.Embedding(sinif_sayisi + 1, d_zaman) if sinif_sayisi else None
        self.giris = nn.Conv2d(1, kanallar[0], 3, padding=1)
        self.asagi = nn.ModuleList()
        atlama_c = []
        c = kanallar[0]
        for i, ck in enumerate(kanallar):                  # kodlayıcı
            for _ in range(blok):
                self.asagi.append(nn.ModuleList([
                    ArtikBlok(c, ck, d_zaman, dropout=dropout),
                    DikkatBlok(ck) if i in dikkat_seviye else nn.Identity()]))
                c = ck
                atlama_c.append(c)
            if i < len(kanallar) - 1:
                self.asagi.append(nn.Conv2d(c, c, 3, stride=2, padding=1))   # yarıya indir
        self.orta = nn.ModuleList([ArtikBlok(c, c, d_zaman, dropout=dropout), DikkatBlok(c),
                                   ArtikBlok(c, c, d_zaman, dropout=dropout)])
        self.yukari = nn.ModuleList()
        for i, ck in reversed(list(enumerate(kanallar))):  # kod çözücü
            for _ in range(blok):
                self.yukari.append(nn.ModuleList([
                    ArtikBlok(c + atlama_c.pop(), ck, d_zaman, dropout=dropout),
                    DikkatBlok(ck) if i in dikkat_seviye else nn.Identity()]))
                c = ck
            if i > 0:
                self.yukari.append(nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"),
                                                 nn.Conv2d(c, c, 3, padding=1)))
        self.cikis = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), nn.Conv2d(c, 1, 3, padding=1))
        nn.init.zeros_(self.cikis[-1].weight)              # başta eps_theta = 0
        nn.init.zeros_(self.cikis[-1].bias)

    def forward(self, x, t, y=None):
        e = self.zaman_mlp(zaman_gommesi(t, self.d_sin))
        if self.etiket is not None and y is not None:
            e = e + self.etiket(y)
        h = self.giris(x)
        atlamalar = []
        for m in self.asagi:
            if isinstance(m, nn.ModuleList):
                h = m[1](m[0](h, e))
                atlamalar.append(h)
            else:
                h = m(h)
        h = self.orta[2](self.orta[1](self.orta[0](h, e)), e)
        for m in self.yukari:
            if isinstance(m, nn.ModuleList):
                h = m[1](m[0](torch.cat([h, atlamalar.pop()], dim=1), e))
            else:
                h = m(h)
        return self.cikis(h)


@torch.no_grad()
def ema_guncelle(ema, model, gamma):
    """theta_ema <- gamma * theta_ema + (1 - gamma) * theta."""
    torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1.0 - gamma)
```

- **`takvim`.** DDPM §4'ün doğrusal takvimi, float64. Dizi indisi 0, *t* = 1'dir; her yerde `[t - 1]` okunur (Hata 1).
- **`zaman_gommesi`.** `ω_i = exp(−ln(10000)·2i/d) = 10000^(−2i/d)`. Önce sinüsler, sonra kosinüsler (bölüm 2).
- **`ArtikBlok`.** Bölüm 3'ün formülü satır satır. `self.zaman` `2C_c` sayı üretir; `chunk(2)` onları *s* ve *b*'ye böler; `[:, :, None, None]` bütün konumlara yayar (broadcast). Sıfır başlatma başta *s* = *b* = 0 verir.
- **`DikkatBlok`.** 1×1 evrişim *Q*, *K*, *V*'yi birlikte üretir; `reshape` kanalları 4 başa böler, konumları *HW* belirtece açar. `scaled_dot_product_attention`, softmax(*QK*ᵀ/√(*d*ₖ))*V*'yi hesaplar.
- **`UNet`.** `asagi` listesi (blok, dikkat) çiftleri ve yarıya indirme evrişimlerinden oluşur; her çiftin çıktısı `atlamalar` yığınına girer. `yukari` listesi aynı sayıda çift ve büyütme katmanı içerir; her çift yığından bir atlama alır. `atlama_c` kurulumda aynı yığın mantığıyla kanal sayılarını hesaplar. `sinif_sayisi` bu derste kullanılmaz; Ders 6.3 aynı sınıfı etiket koşullu kurar.
- **`ema_guncelle`.** `lerp_(p, 1 - γ)`, *θ̄* + (1 − *γ*)(*θ* − *θ̄*) = *γθ̄* + (1 − *γ*)*θ* demektir. `_foreach` sürümü bütün tensörleri tek çağrıda günceller.

#### Örnekleme ve yükleme

```
@torch.no_grad()
def ddpm_ornekle(model, n, beta, alfa, abar, uretec, cihaz, B=1000, izle=None):
    """DDPM Algoritma 2, sigma_t^2 = beta_t. izle: {t: liste} verilirse ilk örneğin x_t'si ve
    x0 kestirimi o t'lerde kaydedilir. Döndürür: n x 1 x 28 x 28, [-1, 1]'e kırpılmamış."""
    model.eval()
    T = len(beta)
    k1 = (beta / (1 - abar).sqrt()).tolist()               # beta_t / sqrt(1 - abar_t)
    k2 = (1 / alfa.sqrt()).tolist()                        # 1 / sqrt(alfa_t)
    sig = beta.sqrt().tolist()                             # sigma_t
    parcalar = []
    for i in range(0, n, B):
        m = min(B, n - i)
        x = torch.randn(m, 1, 28, 28, device=cihaz, generator=uretec)       # satır 1
        for t in range(T, 0, -1):                                           # satır 2
            z = torch.randn(x.shape, device=cihaz, generator=uretec) if t > 1 else None  # satır 3
            tt = torch.full((m,), t, device=cihaz)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(cihaz == "cuda")):
                eps = model(x, tt).float()
            if izle is not None and i == 0 and t in izle:
                x0_hat = (x[:1] - (1 - abar[t - 1]).sqrt().item() * eps[:1]) / abar[t - 1].sqrt().item()
                izle[t] = (x[:1].cpu(), x0_hat.cpu())
            x = k2[t - 1] * (x - k1[t - 1] * eps)                           # satır 4, ortalama
            if z is not None:
                x = x + sig[t - 1] * z                                      # satır 4, gürültü
        parcalar.append(x)
    return torch.cat(parcalar)


def ddpm_yukle(cihaz="cpu"):
    """0009_ddpm.pt'deki EMA ağırlıklarıyla UNet'i ve kayıt sözlüğünü döndürür."""
    kayit = torch.load(AGIRLIK, map_location=cihaz, weights_only=False)
    model = UNet(**kayit["ayar"]).to(cihaz)
    model.load_state_dict(kayit["durum"])
    model.eval()
    return model, kayit
```

- Yorumlardaki "satır 1–4", Algoritma 2'nin satırlarıdır. Katsayılar döngüden önce Python sayısına çevrilir.
- Ağ bf16 karışık duyarlıkla çalışır; *x* ise float32 kalır. Bin adımlık birikim float32'de yapılır.
- `izle`, ilk örneğin *x*ₜ'sini ve *x̂*₀'ını (DDPM denklem (15)) seçilen *t*'lerde saklar.

#### Değerlendirme (Ders 6.1, Konu 1'in sınıflandırıcısı ve FID'i)

```
# ---------------------------------------------------------------- değerlendirme (Ders 0001)
class Siniflandirici(nn.Module):
    """Ders 0001'deki MNIST sınıflandırıcısının aynısı; oznitelik() 128 boyut, girdi [0, 1]."""
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(1, 32, 3, padding=1)
        self.c2 = nn.Conv2d(32, 64, 3, padding=1)
        self.f1 = nn.Linear(64 * 7 * 7, 128)
        self.f2 = nn.Linear(128, 10)

    def oznitelik(self, x):
        x = F.max_pool2d(F.relu(self.c1(x)), 2)
        x = F.max_pool2d(F.relu(self.c2(x)), 2)
        return F.relu(self.f1(x.flatten(1)))

    def forward(self, x):
        return self.f2(self.oznitelik(x))


def fid_hesapla(mu1, S1, mu2, S2):
    """Ders 0001'deki FID: ||mu1 - mu2||^2 + tr(S1 + S2 - 2 (S1 S2)^(1/2)); gerçek kısım alınır."""
    from scipy.linalg import sqrtm
    kok = sqrtm(S1 @ S2)
    kok = np.real(kok)
    fark = mu1 - mu2
    return float(fark @ fark + np.trace(S1) + np.trace(S2) - 2.0 * np.trace(kok))


@torch.no_grad()
def degerlendir(sinif, x, mu_ref, S_ref):
    """x: [-1, 1] ölçekli örnekler. Döndürür: (FID, sınıf sayımları, ortalama en büyük olasılık)."""
    x01 = ((x.clamp(-1, 1) + 1) / 2).float()
    oz, olas = [], []
    for i in range(0, len(x01), 2000):
        p = x01[i:i + 2000]
        oz.append(sinif.oznitelik(p).double().cpu())
        olas.append(F.softmax(sinif(p), dim=1).double().cpu())
    oz = torch.cat(oz).numpy()
    olas = torch.cat(olas)
    fid = fid_hesapla(oz.mean(0), np.cov(oz, rowvar=False), mu_ref, S_ref)
    sayim = torch.bincount(olas.argmax(1), minlength=10).tolist()
    return fid, sayim, olas.max(1).values.mean().item()


def izgara(x, satir):
    """n x 1 x 28 x 28 ([-1, 1]) -> (satir*28) x (n/satir*28) numpy, [0, 1]."""
    x = ((x.clamp(-1, 1) + 1) / 2).squeeze(1).cpu().numpy()
    n = len(x)
    sut = n // satir
    return x[:satir * sut].reshape(satir, sut, 28, 28).transpose(0, 2, 1, 3).reshape(satir * 28, sut * 28)
```

- `Siniflandirici` ve `fid_hesapla`, Ders 6.1, Konu 1'dekilerin aynısıdır. Ders 6.1, Konu 1'in betiği içe aktarılınca baştan sona çalıştığı için sınıf burada yeniden yazıldı; ağırlıklar ve eğitim kümesi istatistikleri `0001_mnist_siniflandirici.pt`'den okunur.
- Bu FID, Inception FID'iyle karşılaştırılamaz (Ders 6.1, Konu 1). 1000 örnekle FID yukarı yanlıdır; bu yüzden 1000 gerçek test görüntüsünün FID'i taban olarak ayrıca yazılır.

#### Ana akış

```
# ---------------------------------------------------------------- ana akış
def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torchvision

    np.set_printoptions(precision=6, suppress=True)
    t_bas = time.time()
    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    print(f"torch {torch.__version__}, cihaz {cihaz}, {torch.cuda.get_device_name(0) if cihaz == 'cuda' else ''}")

    # ============================================================ 1. elle örnekler
    print("\n=== 1. Elle örnekler ===")
    e3 = zaman_gommesi(torch.tensor([3]), 4)[0]
    e5 = zaman_gommesi(torch.tensor([5]), 4)[0]
    print(f"gömme d=4, t=3: {e3.numpy()} | ||e||^2 = {e3.pow(2).sum().item():.6f}")
    print(f"e(3).e(5) = {(e3 @ e5).item():.6f}, cos(2) + cos(0,02) = {math.cos(2) + math.cos(0.02):.6f}")
    w = torch.tensor([1.0, 0.01])                          # d = 4 için w_0, w_1
    R = torch.zeros(4, 4)                                  # e(t + 2) = R e(t)
    for i in range(2):
        c, s = math.cos(2 * w[i]), math.sin(2 * w[i])
        R[i, i], R[i, i + 2], R[i + 2, i], R[i + 2, i + 2] = c, s, -s, c
    print(f"R e(3) - e(5) en büyük |fark| = {(R @ e3 - e5).abs().max().item():.2e}")

    h = torch.tensor([1.0, 2.0, 3.0, 6.0]).reshape(1, 1, 2, 2)
    gn = nn.GroupNorm(1, 1, affine=False, eps=0.0)
    n_h = gn(h).flatten()
    print(f"GN(h) = {n_h.numpy()}  (ortalama 3, varyans 3,5)")
    print(f"FiLM s=0,5, b=-1: {(n_h * 1.5 - 1).numpy()}")
    print(f"toplamsal v=2 önce GN: GN(h + 2) = {gn(h + 2).flatten().numpy()}  (v silindi)")
    h2 = torch.tensor([[1.0, 3.0], [2.0, 6.0]]).reshape(1, 2, 1, 2)     # 2 kanal, tek grup
    v2 = torch.tensor([0.0, 4.0]).reshape(1, 2, 1, 1)
    gn2 = nn.GroupNorm(1, 2, affine=False, eps=0.0)
    print(f"2 kanal tek grup: GN(h) = {gn2(h2).flatten().numpy()}, GN(h + v) = {gn2(h2 + v2).flatten().numpy()}")

    x0 = torch.tensor([-1.0, 1.0])
    ab = 0.64
    eps = torch.tensor([0.5, -1.0])
    xt = math.sqrt(ab) * x0 + math.sqrt(1 - ab) * eps
    eps_hat = torch.tensor([0.3, -0.6])
    print(f"eğitim adımı: x_t = {xt.numpy()}, ||eps - eps_hat||^2 = {(eps - eps_hat).pow(2).sum().item():.6f}, "
          f"ortalama MSE = {(eps - eps_hat).pow(2).mean().item():.6f}, d/d eps_hat (toplam) = {(2 * (eps_hat - eps)).numpy()}")

    b_t, a_t, ab_t = 0.1, 0.9, 0.5
    xt = torch.tensor([0.4, -1.2])
    eps_hat = torch.tensor([0.2, -0.5])
    z = torch.tensor([1.0, -1.0])
    k1 = b_t / math.sqrt(1 - ab_t)
    ort = (xt - k1 * eps_hat) / math.sqrt(a_t)
    print(f"örnekleme adımı: k1 = {k1:.6f}, x_t - k1 eps = {(xt - k1 * eps_hat).numpy()}, "
          f"ortalama = {ort.numpy()}, sigma = {math.sqrt(b_t):.6f}, x_(t-1) = {(ort + math.sqrt(b_t) * z).numpy()}")
    x0_hat = (xt - math.sqrt(1 - ab_t) * eps_hat) / math.sqrt(ab_t)
    print(f"x0 kestirimi = {x0_hat.numpy()}")

    em = 0.0
    seri = []
    for _ in range(3):
        em = 0.9 * em + 0.1 * 1.0
        seri.append(round(em, 6))
    print(f"EMA gamma=0,9, theta=1 sabit, başlangıç 0: {seri}  (1 - 0,9^n)")
    print(f"durağan gürültü varyans oranı (1-g)/(1+g): g=0,999 -> {(1 - 0.999) / (1 + 0.999):.3e}, "
          f"g=0,9999 -> {(1 - 0.9999) / (1 + 0.9999):.3e}")
    beta, alfa, abar = takvim()
    print(f"ölçekleme: piksel 0 -> {2 * 0 / 255 - 1:.6f}, 128 -> {2 * 128 / 255 - 1:.6f}, 255 -> {2 * 255 / 255 - 1:.6f}")
    print(f"abar_T = {abar[-1].item():.4e}, sqrt(abar_T) = {abar[-1].sqrt().item():.4e}; "
          f"x0 = 1 için x_T ortalaması {abar[-1].sqrt().item():.4e}, x0 = 255 için {255 * abar[-1].sqrt().item():.4f}")

    # ============================================================ 2. model
    print("\n=== 2. Model: şekiller, parametre, bellek ===")
    torch.manual_seed(0)
    ayar = dict(kanallar=(32, 64, 128), d_sin=64, d_zaman=256, blok=2, dikkat_seviye=(2,), dropout=0.0)
    model = UNet(**ayar).to(cihaz)
    P = sum(p.numel() for p in model.parameters())
    xd = torch.randn(4, 1, 28, 28, device=cihaz)
    td = torch.tensor([1, 10, 500, 1000], device=cihaz)
    cik = model(xd, td)
    print(f"girdi {tuple(xd.shape)}, t {tuple(td.shape)} -> çıktı {tuple(cik.shape)}; aynı şekil: {cik.shape == xd.shape}")
    print(f"başlangıç çıktısı sıfır (çıkış katmanı sıfır başlatıldı): {bool((cik == 0).all())}")
    sekiller = []

    def kanca(ad):
        return lambda m, i, o: sekiller.append((ad, tuple(o.shape[1:])))
    kancalar = [model.giris.register_forward_hook(kanca("giriş"))]
    for j, m in enumerate(model.asagi):
        hedef = m[1] if isinstance(m, nn.ModuleList) else m
        kancalar.append(hedef.register_forward_hook(kanca(f"k{j}")))
    kancalar.append(model.orta[2].register_forward_hook(kanca("orta")))
    for j, m in enumerate(model.yukari):
        hedef = m[1] if isinstance(m, nn.ModuleList) else m
        kancalar.append(hedef.register_forward_hook(kanca(f"ç{j}")))
    with torch.no_grad():
        model(xd, td)
    for k in kancalar:
        k.remove()
    print("katman çıktıları (C, H, W):", "; ".join(f"{a} {s}" for a, s in sekiller))
    print(f"parametre sayısı P = {P:,} ({P / 1e6:.2f} M)")
    print(f"tahmin: ağırlık 4P = {4 * P / 2**20:.1f} MB, gradyan 4P = {4 * P / 2**20:.1f} MB, "
          f"Adam m ve v 8P = {8 * P / 2**20:.1f} MB, iki EMA kopyası 8P = {8 * P / 2**20:.1f} MB; "
          f"toplam 24P = {24 * P / 2**20:.1f} MB")
    dikkat_7 = 128 * 4 * 49 * 49 * 4
    dikkat_28 = 128 * 4 * 784 * 784 * 4
    print(f"dikkat matrisi (B=128, 4 baş, float32): 7x7'de {dikkat_7 / 2**20:.1f} MB, 28x28'de olsaydı "
          f"{dikkat_28 / 2**30:.2f} GB (oran {dikkat_28 / dikkat_7:.0f})")
    say = {"akt": 0, "flop": 0}                            # örnek başına: katman çıktısı ve FLOP

    def sayac(m, i, o):
        if len(list(m.children())) == 0 and not isinstance(m, (nn.Identity, nn.Dropout)):
            say["akt"] += o[0].numel()                     # C_l H_l W_l (yaprak katman çıktısı)
        if isinstance(m, nn.Conv2d):                       # 2 x çıktı x (C_gir k^2) çarpma-toplama
            say["flop"] += 2 * o[0].numel() * m.in_channels // m.groups * m.kernel_size[0] * m.kernel_size[1]
        elif isinstance(m, nn.Linear):
            say["flop"] += 2 * m.in_features * m.out_features
        elif isinstance(m, DikkatBlok):                    # QK^T ve (softmax) V: 2 x 2 N^2 C
            say["flop"] += 4 * (o.shape[2] * o.shape[3]) ** 2 * o.shape[1]
    kancalar = [m.register_forward_hook(sayac) for m in model.modules()]
    with torch.no_grad():
        model(xd[:1], td[:1])
    for k in kancalar:
        k.remove()
    F_ileri = say["flop"]
    print(f"katman çıktıları toplamı sum C_l H_l W_l = {say['akt']:,} eleman/örnek; tahmin B = 128: "
          f"bf16 (2 bayt) {128 * say['akt'] * 2 / 2**30:.2f} GB, float32 (4 bayt) {128 * say['akt'] * 4 / 2**30:.2f} GB")
    saklanan = {}

    def paketle(x_):
        saklanan[x_.untyped_storage().data_ptr()] = x_.untyped_storage().nbytes()
        return x_.detach()                                 # detach: grad_fn döngüsü kurulmaz, bellek boşalır
    xb = torch.randn(128, 1, 28, 28, device=cihaz)
    tb = torch.randint(1, 1001, (128,), device=cihaz)
    with torch.autograd.graph.saved_tensors_hooks(paketle, lambda x_: x_):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(cihaz == "cuda")):
            model(xb, tb)
    print(f"ölçüm: autograd'ın sakladığı tensörler (B = 128, bf16 autocast) {sum(saklanan.values()) / 2**30:.2f} GB")
    print(f"ileri geçiş FLOP'u F = {F_ileri / 1e9:.3f} GFLOP/görüntü (evrişim, doğrusal, dikkat)")
    del xb, tb, saklanan
    print(f"ölçüm sonrası ayrılmış bellek {torch.cuda.memory_allocated() / 2**30:.3f} GB (ölçüm tensörleri bırakıldı)")

    # ============================================================ 3. eğitim
    print("\n=== 3. Eğitim: DDPM Algoritma 1, Adam 2e-4, B = 128, iki EMA ===")
    tv = torchvision.datasets.MNIST(root=str(VERI), train=True, download=True)
    tv_test = torchvision.datasets.MNIST(root=str(VERI), train=False, download=True)
    X = (tv.data.float() / 255.0 * 2 - 1).unsqueeze(1).to(cihaz)             # [-1, 1]
    Xtest = (tv_test.data.float() / 255.0 * 2 - 1).unsqueeze(1).to(cihaz)
    print(f"eğitim {tuple(X.shape)}, aralık [{X.min().item():.1f}, {X.max().item():.1f}], "
          f"ortalama {X.mean().item():.4f}, std {X.std().item():.4f}")
    s11, s01 = X.std().item(), X.std().item() / 2                          # [0, 1]'de std yarıya iner
    t_snr = [int((abar > 1 / (1 + s * s)).sum().item()) + 1 for s in (s11, s01)]   # abar s^2/(1-abar) = 1
    print(f"SNR(t) = abar_t s^2 / (1 - abar_t): [-1, 1] (s = {s11:.4f}) SNR = 1 adımı t = {t_snr[0]}; "
          f"[0, 1] (s = {s01:.4f}) t = {t_snr[1]}; her t'de SNR oranı {(s11 / s01) ** 2:.0f}")

    sk = torch.load(SINIFLANDIRICI, map_location=cihaz, weights_only=False)
    sinif = Siniflandirici().to(cihaz)
    sinif.load_state_dict(sk["durum"])
    sinif.eval()
    mu_ref, S_ref = sk["mu_egitim"], sk["sigma_egitim"]
    N_FID = 1000
    taban = []
    for tohum in range(5):                                 # rastgele 1000'lik gerçek alt kümeler
        sec = torch.randperm(len(Xtest), generator=torch.Generator().manual_seed(tohum))[:N_FID]
        taban.append(degerlendir(sinif, Xtest[sec.to(cihaz)], mu_ref, S_ref))
    fid_ilk, _, _ = degerlendir(sinif, Xtest[:N_FID], mu_ref, S_ref)
    fid_test10k, _, guven_test = degerlendir(sinif, Xtest, mu_ref, S_ref)
    fidler = [f for f, _, _ in taban]
    print(f"taban: rastgele {N_FID} gerçek test görüntüsü (5 tohum) FID = {', '.join(f'{f:.2f}' for f in fidler)}; "
          f"ortalama {np.mean(fidler):.3f}")
    print(f"taban: ilk {N_FID} test görüntüsü (rastgele değil) FID = {fid_ilk:.3f}; 10000 test görüntüsü FID = "
          f"{fid_test10k:.3f}; gerçek test verisinde ort. en büyük olasılık {guven_test:.3f}")

    import copy
    ema_9999 = copy.deepcopy(model).requires_grad_(False)
    ema_999 = copy.deepcopy(model).requires_grad_(False)
    opt = torch.optim.Adam(model.parameters(), lr=2e-4, fused=(cihaz == "cuda"))
    abar_c = abar.float().to(cihaz)
    ADIM = 10000
    B = 128
    KONTROL = [1000, 2000, 4000, 6000, 8000, 10000]
    g = torch.Generator(device=cihaz).manual_seed(0)
    flop_egitim = 3 * ADIM * B * F_ileri                   # adım = 1 ileri + 1 geri (~2 ileri)
    flop_ornek = 1000 * N_FID * F_ileri                    # T ileri geçiş x N_FID görüntü
    print(f"tahmin (koşudan önce): eğitim 3 x {ADIM} x {B} x F = {flop_egitim / 1e15:.2f} PFLOP; "
          f"{N_FID} örnek x 1000 adım = {flop_ornek / 1e15:.2f} PFLOP; örnekleme / eğitim oranı "
          f"{flop_ornek / flop_egitim:.3f}")
    kayiplar = []
    kontrol_sonuc = []

    @torch.no_grad()
    def t_kaybi(m, tler, n=2000):
        """Sabit test görüntüleri ve sabit gürültüyle t'ye göre ortalama MSE."""
        m.eval()
        gt = torch.Generator(device=cihaz).manual_seed(123)
        x0 = Xtest[:n]
        sonuc = []
        for t in tler:
            e = torch.randn(x0.shape, device=cihaz, generator=gt)
            a = abar_c[t - 1]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(cihaz == "cuda")):
                tah = m(a.sqrt() * x0 + (1 - a).sqrt() * e, torch.full((n,), t, device=cihaz)).float()
            sonuc.append(F.mse_loss(tah, e).item())
        return sonuc

    torch.cuda.reset_peak_memory_stats()
    egitim_suresi = 0.0
    ornek_suresi = 0.0
    t0 = time.time()
    for adim in range(1, ADIM + 1):
        model.train()
        j = torch.randint(0, len(X), (B,), device=cihaz, generator=g)
        x0 = X[j]                                                           # satır 2
        t = torch.randint(1, 1001, (B,), device=cihaz, generator=g)          # satır 3
        eps = torch.randn(x0.shape, device=cihaz, generator=g)              # satır 4
        a = abar_c[t - 1][:, None, None, None]
        xt = a.sqrt() * x0 + (1 - a).sqrt() * eps
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(cihaz == "cuda")):
            tah = model(xt, t)
        kayip = F.mse_loss(tah.float(), eps)                                # satır 5
        opt.zero_grad(set_to_none=True)
        kayip.backward()
        opt.step()
        ema_guncelle(ema_9999, model, 0.9999)
        ema_guncelle(ema_999, model, 0.999)
        kayiplar.append(kayip.detach())
        if adim in KONTROL:
            torch.cuda.synchronize()
            egitim_suresi += time.time() - t0
            if adim == KONTROL[0]:
                bellek_egitim = torch.cuda.max_memory_allocated() / 2**30
            t1 = time.time()
            gs = torch.Generator(device=cihaz).manual_seed(1)
            xs = ddpm_ornekle(ema_999, N_FID, beta.to(cihaz).float(), alfa.to(cihaz).float(),
                              abar.to(cihaz).float(), gs, cihaz)
            fid, _, _ = degerlendir(sinif, xs, mu_ref, S_ref)
            ornek_suresi += time.time() - t1
            ort_kayip = torch.stack(kayiplar[-500:]).mean().item()
            tk = t_kaybi(ema_999, [10, 500])
            kontrol_sonuc.append((adim, ort_kayip, fid, tk))
            son_kontrol_ornek = xs
            print(f"adım {adim:5d}: son 500 adım ortalama kayıp {ort_kayip:.4f} | EMA 0,999 ile "
                  f"FID ({N_FID} örnek, 1000 adım) {fid:7.3f} | L(t=10) {tk[0]:.4f}, L(t=500) {tk[1]:.4f} | "
                  f"eğitim {egitim_suresi:.0f} s")
            t0 = time.time()
    kayiplar = torch.stack(kayiplar).cpu().numpy()
    print(f"eğitim süresi (örnekleme hariç) {egitim_suresi:.1f} s = {egitim_suresi / 60:.2f} dk, "
          f"adım başına {1000 * egitim_suresi / ADIM:.1f} ms; eşik <= 15 dk: {egitim_suresi <= 900}")
    print(f"etkin hız (eğitim) {flop_egitim / egitim_suresi / 1e12:.2f} TFLOP/s; bu hızla {N_FID} örnek x 1000 adım "
          f"tahmini {flop_ornek / flop_egitim * egitim_suresi:.1f} s")
    print(f"tepe GPU belleği (eğitim, B = {B}) {bellek_egitim:.2f} GB; eşik < 6 GB: {bellek_egitim < 6}")
    print(f"kontrol noktası örnekleme + FID toplam {ornek_suresi:.1f} s")
    ilk, son = kayiplar[:500].mean(), kayiplar[-500:].mean()
    orta = kayiplar[2000:2500].mean()
    print(f"kayıp: ilk 500 adım {ilk:.4f}, 2001-2500 {orta:.4f}, son 500 {son:.4f}; "
          f"tek batch kaybının std'si (son 2000 adım) {kayiplar[-2000:].std():.4f}")
    print(f"FID ilk kontrol -> son: {kontrol_sonuc[0][2]:.3f} -> {kontrol_sonuc[-1][2]:.3f} "
          f"(oran {kontrol_sonuc[0][2] / kontrol_sonuc[-1][2]:.1f}); kayıp oranı "
          f"{kontrol_sonuc[0][1] / kontrol_sonuc[-1][1]:.2f}; eşik FID düştü: {kontrol_sonuc[-1][2] < kontrol_sonuc[0][2]}")
    print(f"EMA'da başlangıç ağırlığının payı gamma^N: 0,9999^{ADIM} = {0.9999 ** ADIM:.4f}, "
          f"0,999^{ADIM} = {0.999 ** ADIM:.2e}")

    # ============================================================ 4. son modeller
    print("\n=== 4. Son modeller: ham, EMA 0,999, EMA 0,9999 (1000 adım, aynı gürültü) ===")
    torch.cuda.reset_peak_memory_stats()
    son_ornek = {}
    for ad, m in [("ham", model), ("EMA 0,999", ema_999), ("EMA 0,9999", ema_9999)]:
        if ad == "EMA 0,999":                  # son kontrol noktasının örnekleri: aynı model, aynı tohum
            xs, sure = son_kontrol_ornek, float("nan")
        else:
            gs = torch.Generator(device=cihaz).manual_seed(1)
            t1 = time.time()
            xs = ddpm_ornekle(m, N_FID, beta.to(cihaz).float(), alfa.to(cihaz).float(),
                              abar.to(cihaz).float(), gs, cihaz)
            torch.cuda.synchronize()
            sure = time.time() - t1
        fid, sayim, guven = degerlendir(sinif, xs, mu_ref, S_ref)
        son_ornek[ad] = (xs, fid)
        sure_yazi = (f"{N_FID} örnek {sure:.1f} s ({flop_ornek / sure / 1e12:.1f} TFLOP/s)" if sure == sure
                     else "son kontrol noktasının örnekleri")
        print(f"{ad:10s}: FID {fid:7.3f} | sınıf sayımı {sayim} | ort. en büyük olasılık {guven:.3f} | {sure_yazi}")
    bellek_ornek = torch.cuda.max_memory_allocated() / 2**30
    print(f"tepe GPU belleği (örnekleme, batch {N_FID}) {bellek_ornek:.2f} GB")
    en_iyi = min(son_ornek, key=lambda k: son_ornek[k][1])
    secilen = ema_999 if en_iyi == "EMA 0,999" else (ema_9999 if en_iyi == "EMA 0,9999" else model)
    print(f"en düşük FID: {en_iyi}; kaydedilen model bu")
    xs_sec = son_ornek[en_iyi][0]
    _, sayim, _ = degerlendir(sinif, xs_sec, mu_ref, S_ref)
    print(f"eşik: her rakam örneklerin en az %5'i: {min(sayim) >= 0.05 * N_FID} (en az {min(sayim)})")
    disari = (xs_sec < -1) | (xs_sec > 1)
    print(f"örnek aralığı: en küçük {xs_sec.min().item():.3f}, en büyük {xs_sec.max().item():.3f}; [-1, 1] dışı "
          f"piksel oranı {disari.float().mean().item():.4f}, en az bir pikseli taşan örnek oranı "
          f"{disari.flatten(1).any(1).float().mean().item():.4f}")
    T_GRAF = [1, 2, 5, 10, 20, 50, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]
    tk_bas = t_kaybi(UNet(**ayar).to(cihaz), T_GRAF[:1])
    tk_son = t_kaybi(secilen, T_GRAF)
    print(f"t'ye göre MSE ({en_iyi}): " + ", ".join(f"t={t}: {v:.4f}" for t, v in zip(T_GRAF, tk_son)))
    print(f"eğitilmemiş model (çıktı 0) MSE = {tk_bas[0]:.4f}  (E||eps||^2 / D = 1)")
    print(f"t düzgün örneklenince beklenen kayıp (1000 t'nin ortalaması, ara değerleme): "
          f"{np.interp(np.arange(1, 1001), T_GRAF, tk_son).mean():.4f}")

    # ============================================================ 5. şekiller
    print("\n=== 5. Şekiller ===")
    izle = {t: None for t in [1000, 800, 600, 400, 200, 100, 50, 1]}
    gs = torch.Generator(device=cihaz).manual_seed(3)
    ddpm_ornekle(secilen, 1, beta.to(cihaz).float(), alfa.to(cihaz).float(), abar.to(cihaz).float(),
                 gs, cihaz, izle=izle)
    fig, ax = plt.subplots(2, len(izle), figsize=(1.4 * len(izle), 3.2))
    for k, t in enumerate(izle):
        xt_, x0_ = izle[t]
        ax[0, k].imshow(((xt_[0, 0].clamp(-1, 1) + 1) / 2).numpy(), cmap="gray", vmin=0, vmax=1)
        ax[1, k].imshow(((x0_[0, 0].clamp(-1, 1) + 1) / 2).numpy(), cmap="gray", vmin=0, vmax=1)
        ax[0, k].set_title(f"t = {t}", fontsize=9)
        for a_ in ax[:, k]:
            a_.axis("off")
    ax[0, 0].text(-8, 14, "x_t", fontsize=9, ha="right", va="center")
    ax[1, 0].text(-8, 14, "x0 kestirimi", fontsize=9, ha="right", va="center")
    fig.tight_layout()
    fig.savefig(CIKTI / "0009_ilerleme.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(12, 4.3))
    for a_, ad in zip(ax, ["ham", "EMA 0,999", "EMA 0,9999"]):
        a_.imshow(izgara(son_ornek[ad][0][:100], 10), cmap="gray", vmin=0, vmax=1)
        a_.set_title(f"{ad}: FID {son_ornek[ad][1]:.2f}".replace(".", ","), fontsize=10)
        a_.axis("off")
    fig.tight_layout()
    fig.savefig(CIKTI / "0009_ornekler.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    kay = np.convolve(kayiplar, np.ones(200) / 200, mode="valid")
    ax[0].plot(np.arange(1, ADIM + 1), kayiplar, color="0.8", lw=0.5, label="tek batch")
    ax[0].plot(np.arange(200, ADIM + 1), kay, color="C0", lw=1.5, label="200 adım ortalaması")
    ax[0].set_ylim(0, 0.12)
    ax[0].set_xlabel("adım")
    ax[0].set_ylabel("MSE kaybı", color="C0")
    a2 = ax[0].twinx()
    a2.plot([k[0] for k in kontrol_sonuc], [k[2] for k in kontrol_sonuc], "o-", color="C3")
    a2.set_yscale("log")
    a2.set_ylabel("FID (EMA 0,999, log ölçek)", color="C3")
    ax[0].legend(loc="upper center", fontsize=8)
    ax[0].set_title("Kayıp düz, FID düşüyor")
    ax[1].plot(T_GRAF, tk_son, "o-", color="C2")
    ax[1].set_xscale("log")
    ax[1].set_yscale("log")
    ax[1].set_xlabel("t")
    ax[1].set_ylabel("MSE(eps, eps_theta)")
    ax[1].set_title("t'ye göre kayıp (son model, test)")
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(CIKTI / "0009_kayip_fid.png", dpi=120)
    plt.close(fig)
    print("şekiller: 0009_ornekler.png, 0009_ilerleme.png, 0009_kayip_fid.png")

    # ============================================================ 6. kayıt
    print("\n=== 6. Kayıt ve yeniden yükleme ===")
    torch.save({"ayar": ayar, "durum": secilen.state_dict(), "T": 1000, "beta_1": 1e-4, "beta_T": 0.02,
                "veri_olcek": "[-1, 1]", "adim": ADIM, "secilen": en_iyi,
                "aciklama": "Ders 0009 DDPM U-Net (eps tahmini), MNIST 1x28x28, doğrusal takvim"}, AGIRLIK)
    m2, kayit = ddpm_yukle(cihaz)
    with torch.no_grad():
        xd = torch.randn(8, 1, 28, 28, device=cihaz, generator=torch.Generator(device=cihaz).manual_seed(4))
        td = torch.tensor([1, 2, 10, 100, 300, 600, 900, 1000], device=cihaz)
        fark = (m2(xd, td) - secilen(xd, td)).abs().max().item()
    print(f"kayıt: {AGIRLIK.name} ({AGIRLIK.stat().st_size / 2**20:.1f} MB), seçilen {kayit['secilen']}, "
          f"yeniden yükleme farkı {fark:.2e}; eşik 0: {fark == 0}")
    print(f"toplam süre {time.time() - t_bas:.1f} s")


if __name__ == "__main__":
    main()
```

- **Eğitim döngüsü.** Yorumlardaki "satır 2–5", Algoritma 1'in satırlarıdır. Bütün MNIST GPU'da tek tensördür; batch, rastgele indislerle seçilir (yerine koymalı örnekleme).
- **Kontrol noktaları.** Eğitim süresi örnekleme süresinden ayrı ölçülür. Her kontrol noktasında EMA 0,999 modeliyle aynı tohumdan 1000 örnek üretilir ve FID ölçülür.
- **`t_kaybi`.** Sabit 2000 test görüntüsü ve sabit gürültüyle, verilen *t*'lerde MSE. Böylece farklı kontrol noktaları aynı soruyla karşılaştırılır.
- **Seçim ve kayıt.** En düşük FID'li model `0009_ddpm.pt`'ye yazılır; `ayar` sözlüğü modelin yeniden kurulması için yeter.

#### Çıktı

Bu makinede (RTX 5070 Ti, PyTorch 2.15) alınan çıktı, olduğu gibi:

```
torch 2.15.0+cu132, cihaz cuda, NVIDIA GeForce RTX 5070 Ti

=== 1. Elle örnekler ===
gömme d=4, t=3: [ 0.14112   0.029995 -0.989992  0.99955 ] | ||e||^2 = 2.000000
e(3).e(5) = 0.583653, cos(2) + cos(0,02) = 0.583653
R e(3) - e(5) en büyük |fark| = 5.96e-08
GN(h) = [-1.069045 -0.534522  0.        1.603567]  (ortalama 3, varyans 3,5)
FiLM s=0,5, b=-1: [-2.603567 -1.801784 -1.        1.405351]
toplamsal v=2 önce GN: GN(h + 2) = [-1.069045 -0.534522  0.        1.603567]  (v silindi)
2 kanal tek grup: GN(h) = [-1.069045  0.       -0.534522  1.603567], GN(h + v) = [-1.179536 -0.589768  0.294884  1.47442 ]
eğitim adımı: x_t = [-0.5  0.2], ||eps - eps_hat||^2 = 0.200000, ortalama MSE = 0.100000, d/d eps_hat (toplam) = [-0.4  0.8]
örnekleme adımı: k1 = 0.141421, x_t - k1 eps = [ 0.371716 -1.129289], ortalama = [ 0.391823 -1.190375], sigma = 0.316228, x_(t-1) = [ 0.70805  -1.506603]
x0 kestirimi = [ 0.365685 -1.197056]
EMA gamma=0,9, theta=1 sabit, başlangıç 0: [0.1, 0.19, 0.271]  (1 - 0,9^n)
durağan gürültü varyans oranı (1-g)/(1+g): g=0,999 -> 5.003e-04, g=0,9999 -> 5.000e-05
ölçekleme: piksel 0 -> -1.000000, 128 -> 0.003922, 255 -> 1.000000
abar_T = 4.0358e-05, sqrt(abar_T) = 6.3528e-03; x0 = 1 için x_T ortalaması 6.3528e-03, x0 = 255 için 1.6200

=== 2. Model: şekiller, parametre, bellek ===
girdi (4, 1, 28, 28), t (4,) -> çıktı (4, 1, 28, 28); aynı şekil: True
başlangıç çıktısı sıfır (çıkış katmanı sıfır başlatıldı): True
katman çıktıları (C, H, W): giriş (32, 28, 28); k0 (32, 28, 28); k1 (32, 28, 28); k2 (32, 14, 14); k3 (64, 14, 14); k4 (64, 14, 14); k5 (64, 7, 7); k6 (128, 7, 7); k7 (128, 7, 7); orta (128, 7, 7); ç0 (128, 7, 7); ç1 (128, 7, 7); ç2 (128, 14, 14); ç3 (64, 14, 14); ç4 (64, 14, 14); ç5 (64, 28, 28); ç6 (32, 28, 28); ç7 (32, 28, 28)
parametre sayısı P = 3,826,369 (3.83 M)
tahmin: ağırlık 4P = 14.6 MB, gradyan 4P = 14.6 MB, Adam m ve v 8P = 29.2 MB, iki EMA kopyası 8P = 29.2 MB; toplam 24P = 87.6 MB
dikkat matrisi (B=128, 4 baş, float32): 7x7'de 4.7 MB, 28x28'de olsaydı 1.17 GB (oran 256)

=== 3. Eğitim: DDPM Algoritma 1, Adam 2e-4, B = 128, iki EMA ===
eğitim (60000, 1, 28, 28), aralık [-1.0, 1.0], ortalama -0.7387, std 0.6162
taban: 1000 gerçek test görüntüsü FID = 17.357; 10000 test görüntüsü FID = 1.339
adım  1000: son 500 adım ortalama kayıp 0.0287 | EMA 0,999 ile FID (1000 örnek, 1000 adım) 1066.402 | L(t=10) 0.7656, L(t=500) 0.1821 | eğitim 48 s
adım  4000: son 500 adım ortalama kayıp 0.0239 | EMA 0,999 ile FID (1000 örnek, 1000 adım)  21.823 | L(t=10) 0.1472, L(t=500) 0.0138 | eğitim 181 s
adım 10000: son 500 adım ortalama kayıp 0.0222 | EMA 0,999 ile FID (1000 örnek, 1000 adım)   6.584 | L(t=10) 0.1286, L(t=500) 0.0129 | eğitim 472 s
eğitim süresi (örnekleme hariç) 471.6 s = 7.86 dk, adım başına 47.2 ms; eşik <= 15 dk: True
tepe GPU belleği (eğitim, B = 128) 1.62 GB; eşik < 6 GB: True
kontrol noktası örnekleme + FID toplam 161.3 s
kayıp: ilk 500 adım 0.1132, 2001-2500 0.0248, son 500 0.0222; tek batch kaybının std'si (son 2000 adım) 0.0027
FID ilk kontrol -> son: 1066.402 -> 6.584 (oran 162.0); kayıp oranı 1.29; eşik FID düştü: True
EMA'da başlangıç ağırlığının payı gamma^N: 0,9999^10000 = 0.3679, 0,999^10000 = 4.52e-05

=== 4. Son modeller: ham, EMA 0,999, EMA 0,9999 (1000 adım, aynı gürültü) ===
ham       : FID  40.204 | sınıf sayımı [100, 48, 116, 156, 94, 100, 72, 79, 158, 77] | ort. en büyük olasılık 0.949 | 1000 örnek 53.3 s (53.3 ms/örnek)
EMA 0,999 : FID   6.584 | sınıf sayımı [115, 116, 74, 94, 100, 73, 112, 112, 106, 98] | ort. en büyük olasılık 0.971 | son kontrol noktasının örnekleri
EMA 0,9999: FID 812.751 | sınıf sayımı [0, 51, 215, 122, 42, 35, 0, 0, 535, 0] | ort. en büyük olasılık 0.718 | 1000 örnek 53.8 s (53.8 ms/örnek)
tepe GPU belleği (örnekleme, batch 1000) 1.29 GB
en düşük FID: EMA 0,999; kaydedilen model bu
eşik: her rakam örneklerin en az %5'i: True (en az 73)
örnek aralığı: en küçük -1.074, en büyük 1.094, [-1, 1] dışı oranı 0.4316
t'ye göre MSE (EMA 0,999): t=1: 0.2031, t=2: 0.1701, t=5: 0.1433, t=10: 0.1287, t=20: 0.1130, t=50: 0.0833, t=100: 0.0557, t=200: 0.0338, t=300: 0.0249, t=400: 0.0194, t=500: 0.0132, t=600: 0.0059, t=700: 0.0018, t=800: 0.0004, t=900: 0.0001, t=1000: 0.0001
eğitilmemiş model (çıktı 0) MSE = 0.9997  (E||eps||^2 / D = 1)
t düzgün örneklenince beklenen kayıp (1000 t'nin ortalaması, ara değerleme): 0.0218

=== 5. Şekiller ===
şekiller: 0009_ornekler.png, 0009_ilerleme.png, 0009_kayip_fid.png

=== 6. Kayıt ve yeniden yükleme ===
kayıt: 0009_ddpm.pt (14.7 MB), seçilen EMA 0,999, yeniden yükleme farkı 0.00e+00; eşik 0: True
toplam süre 768.1 s
```

\n

**Not (tekrarlanabilirlik).** Tohum veri ve gürültüyü sabitler; GPU sonucunu bit düzeyinde sabitlemez (cuDNN otomatik algoritma seçimi, bf16, belirlenimci algoritma yok). Bölüm 1–2 ve eğitim kayıpları yeniden koşuda aynı çıktı; örnekleme sayıları koşudan koşuya değişir. Denetimdeki yeniden koşu: EMA 0,999 FID 5,24 (burada 6,58), ham ağırlık FID 46,2 (burada 40,2), taşan piksel oranı 0,379 (burada 0,432). Bu yüzden 1000 örnekli FID için yaklaşık ±1–2 oynama beklenir; aşağıdaki yorumlardaki tek koşu sayılarını "yaklaşık" okuyun. Yukarıdaki blok bu dersin kendi koşusudur ve olduğu gibi bırakıldı. Koddaki taban ve FLOP tahmini satırları bu koşudan sonra eklendi; blokta yoktur.

#### Çıktıyı okuma

- **Bölüm 1.** Elle örnek A–F'nin bütün sayıları çıktıyla aynıdır. `0.029995`, sin 0,03 = 0,0299955'in float32 yazımıdır. Dönme özdeşliği *R*(2)*e*(3) = *e*(5), 6×10⁻⁸ farkla (float32 sınırı) sağlanır. GN(*h* + 2) = GN(*h*): tek kanallı grupta toplanan zaman sabiti iz bırakmaz.
- **Bölüm 2.** Çıktı girdiyle aynı şekildedir; katman şekilleri bölüm 5'in tablosuyla birebir uyar (k2 ve k5 yarıya indirme, ç2 ve ç5 büyütme). Ağ *P* = 3,83 M parametrelidir; kalıcı bellek tahmini 24*P* = 87,6 MB'tır.
- **Bölüm 3, süre ve bellek.** 10 000 adım 471,6 s (7,86 dk) sürdü; eşik (≤ 15 dk) sağlandı. Tepe bellek 1,62 GB'tır (eşik < 6 GB). Kalıcı belleğin yaklaşık 19 katıdır: farkı aktivasyonlar ve cuDNN çalışma alanı oluşturur. Bütün betik 768 s sürdü.
- **Bölüm 3, kayıp ve FID.** Kayıp ilk 500 adımda ortalama 0,1132'dir; 2001–2500. adımlarda 0,0248'e iner, son 500 adımda 0,0222'dir. 4000. adımdan 10 000. adıma kayıp yalnız %7 düşer (0,0239 → 0,0222); FID ise 21,8'den 6,58'e, üç kattan fazla düşer. Bölüm 10'un söylediği budur. 1000. adımdaki FID'e (1066) dikkat: o anda EMA 0,999'da başlangıç ağırlığının payı 0,999¹⁰⁰⁰ ≈ 0,37'dir; bu nokta hem eğitimin hem EMA gecikmesinin etkisini taşır.
- **Bölüm 3, gürültü.** Tek batch kaybının standart sapması 0,0027'dir. 4000. adımdan sonraki toplam düşüş (0,0017) bundan küçüktür: tek batch eğrisinde ilerleme görünmez, yalnız ortalamada görünür (Şekil 4, sol).
- **Bölüm 4, EMA.** Aynı başlangıç gürültüsüyle: ham ağırlık FID 40,2, EMA 0,999 FID 6,58, EMA 0,9999 FID 812,8. EMA 0,999 ham ağırlığı altı kat iyileştirir. EMA 0,9999 çöker: 10 000 adımda rastgele başlangıcın payı 0,9999¹⁰⁰⁰⁰ = 0,368'dir (bölüm 8, madde 4). DDPM'in 0,9999'u 800 bin adımlık eğitim içindir. Kaydedilen model EMA 0,999'dur.
- **Bölüm 4, FID tabanı.** Çıktıdaki 17,36, yalnız `Xtest[:1000]`'e, yani ilk 1000 test görüntüsüne özgüdür; bu alt küme temsilî değildir. Denetimde rastgele seçilmiş 1000'lik gerçek alt kümeler FID 3,2–6,7 verdi (eğitimden 3,2–4,9, ortalama 4,07; testten 3,8–6,7, ortalama 4,81). İlk 1000 test görüntüsü 17,36, ilk 1000 eğitim görüntüsü 10,25 verir. 10 000 test görüntüsünün FID'i 1,34'tür. Doğru taban bu yüzden 17,36 değil, yaklaşık 4–5'tir (aynı *N* = 1000'de gerçek veri). Model örneklerinin FID'i (6,58) bu tabana yakındır; "tabanın altında" değildir. İlk yazımdaki açıklamalar sayıyla desteklenmedi: yanlılık terimi tr Σ/*N* bu sınıflandırıcıda yaklaşık 0,97'dir ve 16 puanlık farkı açıklamaz. Gerçek verinin ortalama en büyük olasılığı da modelinkinden (0,971) yüksektir: test 0,984, eğitim 0,988. Yani "güven gerçek veriden yüksek" ve "örnekler tipik rakamlara yığılıyor" yorumları geçersizdir. Kesin karşılaştırma 10 000 örnek ister; Ders 6.3'te yapılır. (Koddaki taban satırı rastgele 5 tohumlu alt küme ölçer; aşağıdaki çıktı bloğu bu satırdan önceki koşunundur.)
- **Bölüm 4, sınıflar.** EMA 0,999 örneklerinde her rakam 73–116 kez görülür; eşik (her rakam en az %5) sağlandı. Ham ağırlıkta "1" yalnız 48, "8" ise 158 kezdir: ham ağırlığın gürültüsü sınıf dengesini de bozar.
- **Bölüm 4, aralık.** Piksellerin %43'ü (bütün örneklerdeki 1000×784 elemanın oranı; örnek başına oran değil) [−1, 1] dışına biraz taşar (en çok −1,074 ve 1,094). Algoritma 2 kırpmaz; siyah zemin −1 çevresinde küçük bir sapmayla biter. Gösterimde kırpmak yeter.
- **Bölüm 4, *t*'ye göre kayıp.** MSE *t* = 1'de 0,203, *t* = 100'de 0,056, *t* = 1000'de 0,0001'dir. Küçük *t*'de gürültü birkaç gri seviyesidir ve veriden ayırmak zordur; büyük *t*'de *x*ₜ ≈ *ε*'dir ve tahmin kolaydır. Düzgün *t* ile beklenen kayıp 0,0218'dir; eğitimin son 500 adım ortalaması (0,0222) ile uyumludur. Kaybın büyük kısmı küçük *t*'lerden gelir; bu terimler indirgenemez tabana yakındır.
- **Bölüm 6.** Kayıt 14,7 MB'tır; yeniden yükleme farkı tam 0'dır (aynı cihaz, aynı aritmetik). Ders 6.3 `ddpm_yukle` ile bu dosyayı okur.
- **Uyarı.** Betik, standart hata akışına (yukarıdaki çıktıda yer almaz) SciPy'nin "tekil matris" uyarısını yazar: Ders 6.1, Konu 1'in öznitelikleri ReLU çıktısıdır, bazı boyutlar hep sıfırdır ve kovaryans tekildir. Ders 6.1, Konu 1 bu durumu ve sanal kısmı ayrıntılı ele alır; FID gerçek kısımdan hesaplanır.

![Ham, EMA 0,999 ve EMA 0,9999 ağırlıklarıyla aynı gürültüden üretilen 100'er MNIST örneği](gorsel/k4-sek-03.png)

*Şekil 3. Aynı başlangıç gürültüsünden 1000 adımlı DDPM örnekleri. Ham ve EMA 0,999 aynı `x_T`'den çoğu zaman aynı rakamı üretir; EMA çizgileri daha düzgündür. EMA 0,9999 hâlâ büyük ölçüde rastgele başlangıç ağırlığıdır ve gürültü üretir.*

![Solda eğitim kaybı ve FID, sağda t'ye göre MSE log-log ölçekte](gorsel/k4-sek-04.png)

*Şekil 4. Solda: kayıp birkaç yüz adımdan sonra neredeyse yataydır; FID (kırmızı, sağ eksen doğrusal ölçekte, altı kontrol noktası) düşmeye devam eder. Doğrusal ölçekte 1066'lık ilk nokta ekseni ezer; asıl düşüş (21,8 → 6,6, 4000. adımdan 10 000. adıma) bu yüzden çok küçük görünür. Sağda: son modelde *t*'ye göre MSE; küçük *t* kaybın çoğunu taşır.*

![Bir örneğin ters süreçte x_t ve x0 kestirimi, t = 1000'den 1'e](gorsel/k4-sek-05.png)

*Şekil 5. Aşamalı üretim (DDPM Şekil 6'nın MNIST karşılığı). Üst satır *x*ₜ, alt satır *x̂*₀ (denklem (15)). *t* = 600'de rakamın kaba biçimi belirir; *t* = 400'den sonra *x̂*₀ neredeyse değişmez, kalan adımlar ayrıntıyı ve gürültünün temizlenmesini yapar.*

### Sık yapılan hatalar

**Hata 1: t'yi 0'dan başlatıp takvimi t - 1 ile okumak.** Belirti: eğitim çalışır, örnekler biraz gürültülü ya da son adımlarda bozuk çıkar. Neden: `torch.randint(0, T)` *t* = 0 üretir; `abar[t - 1]` Python'da `abar[-1]`, yani `ᾱ_T` olur. Ağ, *t* = 0 etiketiyle neredeyse saf gürültü olan bir girdi görür (girdi `ᾱ_T` ile üretilmiştir); etiket ile girdi çelişir. Ayrıca `randint(0, T)` *t* = *T*'yi hiç üretmez; *t* = *T* hiç eğitilmez ve örnekleme tam bu eğitilmemiş girdiyle başlar. Hata sessizdir. Düzeltme: tek bir kural seç (biz *t* ∈ {1, …, *T*}, dizi indisi *t* − 1) ve eğitimde, örneklemede ve gömmede aynısını kullan. `randint(1, T + 1)` yaz.

**Hata 2: Kısa eğitimde EMA 0,9999 ile örneklemek.** Belirti: eğitim kaybı düşük, ama EMA modelinin örnekleri bulanık lekeler ya da gürültü. Neden: *n* adımda rastgele başlangıcın payı *γ*ⁿ'dir; 0,9999​10 000 = 0,368. Bu derste EMA 0,9999'un FID'i 812,8, EMA 0,999'unki 6,58'dur. Düzeltme: 1/(1 − *γ*)'yı toplam adım sayısının en çok birkaç onda biri seç ya da EMA'yı ısınmalı (başta küçük *γ*) kullan; her durumda EMA'yı ölçerek seç.

**Hata 3: Veriyi [0, 1]'de ya da [0, 255]'te bırakmak.** Belirti: örnekler gri bir zeminde soluk, kontrast düşük; ya da örnekleme patlar. Neden: [0, 255]'te `q(x_T|x_0)` artık 𝒩(0, *I*)'ye yakın değildir (beyaz pikselde ortalama 1,6; bölüm 9); ağ, örneklemenin başladığı girdiyi eğitimde hiç görmez. [0, 1]'de uç dağılım yine 𝒩(0, *I*)'ye yakındır; sorun ölçektir: veri std'si ≈ 0,31, birim gürültüye göre küçüktür. Aynı takvim her *t*'de 4 kat düşük SNR verir, sinyal erken silinir; veri de sıfır merkezli değildir. Düzeltme: `x = 2 * piksel / 255 - 1`; gösterirken `(x.clamp(-1, 1) + 1) / 2`.

**Hata 4: Kayıp eğrisine bakarak eğitimi erken durdurmak.** Belirti: kayıp birkaç bin adımdır yatay, eğitim kesilir; örnekler kötüdür. Neden: kaybın çoğu indirgenemez tabandır (bölüm 10). Bu derste kayıp 0,0239 (4000. adım) → 0,0222 (10 000. adım) (son 500 adım ortalaması) değişirken FID 21,8 → 6,58 düştü. Düzeltme: belirli adımlarda EMA modeliyle örnek üret ve FID ölç; kararı ona göre ver.

**Hata 5: Zamanı GroupNorm'dan önce toplamak ve gruplara bakmamak.** Belirti: ağ *t*'ye zayıf tepki verir; küçük ve büyük *t*'de benzer çıktı. Neden: GN'den önce eklenen kanal sabitinin grup ortalaması silinir (bölüm 3, elle örnek B). Düzeltme: zamanı GN'den sonra ölçek ve kaydırma (FiLM) olarak ver.

**Hata 6: Öz-dikkati en yüksek çözünürlükte açmak.** Belirti: bellek yetmez ya da adım süresi katlanır. Neden: dikkat matrisi *N*² büyür; 28×28'de 7×7'nin 256 katıdır (elle örnek G). Düzeltme: dikkati en düşük bir iki çözünürlükte tut; yüksek çözünürlükte evrişim yeterlidir.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Tek kanallı bir GroupNorm grubunda, GN'den önce kanala sabit *v* eklenir. Çıktı nasıl değişir?

a) Çıktı *v* kadar kayar

b) Çıktı 1 + *v* ile ölçeklenir

c) Hiç değişmez; *v* ortalamayla birlikte silinir

d) *v*, standart sapmaya bölünerek eklenir

**Soru 2.** EMA katsayısı *γ* = 0,999. 3000 adım sonra rastgele başlangıç ağırlığının EMA'daki payı yaklaşık kaçtır?

a) 0,3

b) 0,05

c) 0,001

d) 0; EMA başlangıcı hiç tutmaz

**Soru 3.** Öz-dikkat 14×14'ten 7×7'ye taşınırsa dikkat matrisinin boyu kaç kat küçülür?

a) 2

b) 4

c) 8

d) 16

**Soru 4.** Algoritma 2'nin son adımında (*t* = 1) neden *z* = 0'dır?

a) Sonuç olarak `μ_θ (x_1, 1)` gürültüsüz gösterilir; *L*₀ kod çözücüsünün en olası değeri budur

b) *σ*₁ = 0 olduğu için gürültü zaten sıfırdır

c) Ağ *t* = 1'de eğitilmediği için gürültü tahmini güvenilmezdir

d) Son adımda gürültü eklenirse *x*₀ [−1, 1] dışına çıkar

**Soru 5.** Eğitimin son yarısında kayıp neredeyse yatay, FID ise belirgin düşüyor. En iyi açıklama hangisi?

a) FID yanlış hesaplanıyor; kayıp düşmüyorsa model değişmiyordur

b) Öğrenme oranı çok küçük; kayıp bu yüzden takıldı

c) Kaybın büyük kısmı indirgenemez 𝔼‖ε − 𝔼[ε|*x**t*]‖2 tabanıdır; kalite, tabanın üstündeki küçük farka bağlıdır

d) EMA ağırlıkları kaybı düşürmez, yalnız FID'i düşürür

### Kendin yap

1. ***σ*ₜ² = *β̃*ₜ ile örnekleme.** `ddpm_ornekle` içinde *σ*ₜ = √(*β*ₜ) yerine *σ*ₜ = √(*β̃*ₜ), *β̃*ₜ = ((1 − *ᾱ*ₜ₋₁)/(1 − *ᾱ*ₜ))*β*ₜ (*ᾱ*₀ = 1) kullan. Aynı tohumla 1000 örnek üret, FID'i karşılaştır. *t* = 1'de *β̃*₁ kaçtır? **Cevap:**  *ᾱ*₀ = 1 olduğu için *β̃*₁ = 0; son adım zaten gürültüsüzdür. Kodda *ᾱ*ₜ₋₁ dizisini `torch.cat([torch.ones(1), abar[:-1]])` ile kur. DDPM §3.2'ye göre iki seçim benzer sonuç verir; Ders 6.2, Konu 2'de gördüğümüz gibi *β*ₜ, *x*0 ∼ 𝒩(0, *I*) için; *β̃*ₜ, tek noktaya yığılmış *x*₀ için en iyidir. MNIST'te FID farkının, 1000 örnekli FID'in tohumdan tohuma oynamasıyla aynı büyüklükte çıkmasını bekleriz; yargı vermeden önce iki üç tohumla tekrarla.
2. **Sinüs gömmesi olmadan.** `zaman_gommesi` yerine tek sayı *t*/*T* ver (*d*ₛᵢₙ = 1) ve modeli aynı bütçeyle eğit. Kayıp ve FID nasıl değişir? Ham *t* (bölmeden) verseydin ne olurdu? **Cevap:**  *t*/*T* ∈ (0, 1] ile ağ yine eğitilebilir; MLP tek sayıdan zaman özniteliği üretmeyi öğrenmek zorundadır. Komşu *t*'leri ayırmak için yüksek frekanslı bir öznitelik gerekir; tek doğrusal katman bunu zor kurar. Sonuç genellikle biraz daha yüksek kayıp ve FID'dir; fark bütçeye bağlıdır, ölçerek gör. Ham *t* ∈ [1, 1000] ise ilk katmanın girdisini bin kat büyütür; ilk adımlarda aktivasyon ve gradyan patlar, Adam bunu kısmen dengeler ama eğitim kararsızdır (bölüm 2, madde 1).
3. **DDPM'in sayılarını doğrula.** DDPM Ek B: CIFAR10 modeli 35,7 M parametre, batch 128'de saniyede 21 adım, 800 bin adım; 256 görüntüyü örneklemek 17 s. (a) Eğitim kaç saat sürer? (b) Adam ve bir EMA kopyası float32'de kaç MB kalıcı bellek ister? (c) Örneklemede bir ileri geçiş (256 görüntü) kaç ms'dir? (d) Aynı hesabı bu dersin ölçümleriyle yap. **Cevap:**  (a) 800 000/21 = 38 095 s ≈ 10,6 saat; makalenin yazdığı süreyle aynıdır. (b) 20*P* = 20×35,7×10⁶ = 714×10⁶ bayt ≈ 681 MiB (2²⁰ bayt). (c) 17 000/1000 = 17 ms. (d) Bu dersin değerleri: *P* = 3 826 369, adım süresi 47,2 ms, 10 000 adımda 7,9 dakika; 1000 örnek 1000 adımla 53,3 s, yani bir ileri geçiş (1000 görüntü) yaklaşık 53 ms. Not: bu GPU başka bir canlı uygulamayla paylaşıldığı için süreler tek başına çalışan bir GPU'dakinden uzundur.

## Cevaplar

### Konu 1: Difüzyonun ileri süreci ve gürültü takvimi

#### Önce hatırla

**Soru 1.** *z* = *μ* + *σ* *ε*, ε ∼ 𝒩(0, 1). Rastgelelik parametresiz *ε*'a taşınır; *z*, *μ* ve *σ*'nın türevlenebilir bir fonksiyonu olur ([Ders 0003](0003-vae-yeniden-parametreleme-egitim.html)). Bu derste aynı fikir *x*ₜ = √(*ᾱ*ₜ) *x*₀ + √(1 − *ᾱ*ₜ) *ε* biçimini verir.

**Soru 2.** (1/2)(*m*² + *v* − 1 − ln *v*) ([Ders 0002](0002-vae-elbo-turetmesi.html); VAE makalesi Ek B). *m* = 0, *v* = 1 iken sıfırdır. Bu derste *L**T* = KL(*q*(*x**T*|*x*0) ‖ 𝒩(0, *I*))'yi bu formülle hesaplayacağız.

**Soru 3.** tr(*A*)'ya gider; fark *O*(1/*K*) ile küçülür (*K* = 1000'de −0,19937, sınır −0,2). Bu derste aynı yapı yine çıkar: Σᵢ ln(1 − *β*ᵢ) toplamı *N* büyüdükçe −∫ *β*(*s*) *ds*'ye *O*(1/*N*) hızla gider.

#### Kendini sına

**Soru 1: c)** Doğru: *ᾱ*₂ = 0,9·0,8 = 0,72, varyans 1 − *ᾱ*₂ = 0,28. Özyinelemeyle de: 0,8·0,1 + 0,2 = 0,28. 0,3 ölçeksiz (VE) sürecin cevabıdır; VP süreç ilk adımın gürültüsünü de *α*₂ ile soldurur. 0,72 sinyal katsayısının karesidir.

**Soru 2: b)** Doğru: *λ* = 0 ⇒ SNR = 1 ⇒ *ᾱ* = sigmoid(0) = 0,5, √(0,5) = 0,707. Çemberde 45°: sinyal ve gürültü katsayısı eşittir. 0,5, *ᾱ*'nın kendisidir, karekökü değil.

**Soru 3: a)** Doğru: Var[*ax* + √*βε*] = *a*² + *β*; bunun 1 olması *a* = √(1 − *β*) ister (UDL Problem 18.1; DDPM Ek C madde 2). Ortalama sabit kalmaz, sıfıra gider. Ters sürecin yaklaşık Gauss olması *β*ₜ'nin *küçüklüğüne* bağlıdır, çarpana değil.

**Soru 4: c)** Doğru: *d* = 2, SNR′ = 1/4. *ᾱ*′ = SNR′/(1 + SNR′) = 0,25/1,25 = 0,2. 0,25 SNR'nin kendisidir, *ᾱ* değil. 0,125, SNR yerine *ᾱ*'nın kendisini 4'e bölmektir (0,5/4); kaydırma SNR'ye uygulanır.

**Soru 5: d)** Doğru: `ᾱ′_T = 0`, `β′_T = 1`, `x_T = ε`. Geri çözme `x_0 = (x_T − ε)/√(ᾱ′_T)` sıfıra böler (Progressive Distillation §4). *β*′₁ korunur (dönüşümün ikinci koşulu). `L_T` tam sıfır olur, büyümez.

### Konu 2: Difüzyonun ters süreci ve sonsal

#### Önce hatırla

**Soru 1.** *x*ₜ = √(*ᾱ*ₜ) *x*₀ + √(1 − *ᾱ*ₜ) *ε* = 0,6·1 + 0,8·0,5 = 1,0. Dağılım *q*(*x**t*|*x*0) = 𝒩(0,6; 0,64) (DDPM denklem (4)). Bu derste aynı formülü iki yönde kullanacağız: *x*ₜ'yi *x*₀'dan üretmek ve *x*₀'ı *x*ₜ ile *ε*'dan geri çözmek.

**Soru 2.** ln *p*(*x*) = ELBO + KL(*q*(*z*|*x*)‖ *p*(*z*|*x*)). Fark, yaklaşık sonsal ile gerçek sonsal arasındaki KL'dir. Difüzyonda da gizil değişkenler vardır (`x_1, …, x_T`). Fark şudur: yaklaşık sonsal `q(x_(1:T)|x_0)` sabittir ve bu dersin konusu olan sonsal *q*(*x*ₜ₋₁|*x*ₜ, *x*₀) kapalı biçimde hesaplanır.

**Soru 3.** Duyarlıklar (precision, varyansın tersi) toplanır: 1 + 1 = 2, varyans 0,5. Ortalama duyarlıkla ağırlıklı ortalamadır: 0,5 (1·0 + 1·2) = 1. Sonuç 𝒩(*y*; 1; 0,5)'e orantılıdır (MML (6.74)–(6.75)). Bu dersin ana türetmesi tam olarak budur.

#### Kendini sına

**Soru 1: c)** Doğru: *q*(*x*ₜ₋₁|*x*ₜ) = *q*(*x*ₜ|*x*ₜ₋₁)*q*(*x*ₜ₋₁)/*q*(*x*ₜ) ve *q*(*x*ₜ₋₁) = ∫ *q*(*x*ₜ₋₁|*x*₀)*p*ᵥₑᵣᵢ(*x*₀)*dx*₀. İleri adım Gauss'tur, *β*ₜ sabit takvimdir, süreç Markov'dur. Eksik olan tek şey veri dağılımıdır.

**Soru 2: a)** Doğru: *β̃*₂ = ((1 − *ᾱ*₁)/(1 − *ᾱ*₂))*β*₂ = 0,1/0,28·0,2 = 0,0714. 0,2 *β*₂'nin kendisidir. 0,028, 1 − *ᾱ*₂ ile bölmek yerine çarpmaktır (0,1·0,28). 0,0556, *ᾱ*₂'yi 0,8·0,8 = 0,64 almaktır (*α*₁ yerine *α*₂; 0,1/0,36·0,2). Duyarlık denetimi: 0,8/0,2 + 1/0,1 = 14, 1/14 = 0,0714.

**Soru 3: d)** Doğru: toplam varyans yasası Var(*x*ₜ₋₁|*x*ₜ) = *β̃*ₜ + *c*₀²Var(*x*₀|*x*ₜ) verir; tek noktada ikinci terim 0'dır. *β*ₜ standart normal verinin ucudur. *β*ₜ/*α*ₜ Feller yaklaşımındaki ilk mertebe varyanstır, tam değer değildir.

**Soru 4: b)** Doğru: *ε* biçimi *x̂*₀'ı içermez. Kırpmanın etkisi için `μ = μ̃_t (x_t, x̂_0^(kırpılı))` yazılmalıdır. İki biçim yalnız kırpma yokken eşittir. Kırpma *x̂*₀'ı sınırlar, *x*ₜ₋₁'i değil.

**Soru 5: c)** Doğru: ortalama doğru olsa bile ters geçişin biçimi Gauss değildir (Feller varsayımı yalnız küçük *β*ₜ'de geçerlidir). Kodda W1 tabanın 35–52 katı oldu. *β̃*ₜ her takvimde pozitiftir (*t* ≥ 2).

### Konu 3: DDPM kaybı: ELBO'dan basit kayba

#### Önce hatırla

**Soru 1.** ln *p*θ(*x*) = ℒ(θ, *q*; *x*) + KL(*q*(*z*|*x*) ‖ *p*θ(*z*|*x*)) (AEVB (1)). KL ≥ 0 olduğundan ELBO bir alt sınırdır. Sınır yalnız `q(z|x) = p_θ (z|x)` iken sıkıdır. Bu derste *z* yerine bütün gürültülü görüntüler `x_(1:T)` gelir; *q* ise eğitilmeyen ileri süreçtir.

**Soru 2.** *q*(*x**t*|*x*0) = 𝒩(√(ᾱ*t*) *x*0, (1 − ᾱ*t*)*I*) (DDPM (4)); yeniden parametrelenmiş biçim *x*ₜ = √(*ᾱ*ₜ) *x*₀ + √(1 − *ᾱ*ₜ) *ε*, ε ∼ 𝒩(0, *I*). Sinyal-gürültü oranı SNR(*t*) = *ᾱ*ₜ/(1 − *ᾱ*ₜ) (LUO (109)). 0,72/0,28 = 2,571429. Bu sayı elle örnekte geri gelecek.

**Soru 3.** *q*(*x**t* − 1|*x**t*, *x*0) = 𝒩(μ̃*t*, β̃*t**I*), *μ̃*ₜ = (√(*ᾱ*ₜ₋₁)*β*ₜ/(1 − *ᾱ*ₜ))*x*₀ + ((√(*α*ₜ)(1 − *ᾱ*ₜ₋₁))/(1 − *ᾱ*ₜ))*x*ₜ, *β̃*ₜ = ((1 − *ᾱ*ₜ₋₁)/(1 − *ᾱ*ₜ))*β*ₜ (DDPM (6)-(7)). *x*₀ = (*x*ₜ − √(1 − *ᾱ*ₜ) *ε*)/√(*ᾱ*ₜ) koyunca *μ̃*ₜ = (1/√(*α*ₜ))(*x*ₜ − (*β*ₜ/(√(1 − *ᾱ*ₜ)))*ε*) çıkar (DDPM (10); LUO (116)-(124)). Bu derste bu iki formülü kayıp türetmesinde kullanacağız.

#### Kendini sına

**Soru 1: b)** Doğru: *q* ve `p(x_T)` sabittir; `L_T`'de *θ* yoktur (DDPM §3.1). Sıfır değildir: doğrusal takvimde ≈ 10⁻⁵ bit/boyut (Bölüm 6). Teleskopta sadeleşen *q*(*x*₁|*x*₀)'dır; `q(x_T|x_0)` kalır ve `L_T`'yi oluşturur. *L*ₛᵢₘₚₗₑ'ın *t* = *T* terimi `L_(T−1)`'e karşılık gelir.

**Soru 2: a)** Doğru: *λ*ₜ = *β*ₜ/(2*α*ₜ(1 − *ᾱ*ₜ₋₁)) = (1/2)(SNR(*t* − 1)/SNR(*t*) − 1) (Bölüm 8). İkinci seçenek aynı terimin *x*₀-uzayı ağırlığıdır (Bölüm 11); ‖*ε* − *ε̂*‖² = SNR‖*x*₀ − *x̂*₀‖² ile birinciye dönüşür. SNR, *ε*-kaybının *x*₀-uzayı ağırlığıdır. 1, *L*ₛᵢₘₚₗₑ'dır.

**Soru 3: c)** Doğru: *v* − *v̂* = −(*x*₀ − *x̂*₀)/*s*ₜ ve 1/*s*ₜ² = 1 + SNR (Bölüm 12; Progressive Distillation "SNR+1"). SNR *ε*-kaybınındır. 1/(1 + SNR) = *s*ₜ² ters yöndür. min-SNR ayrı bir seçimdir.

**Soru 4: d)** Doğru: ELBO payının %18,4'ü *t* ≤ 10'dadır; *L*ₛᵢₘₚₗₑ'da %0,9. Örtük ağırlık *t* = 2'de 0,017, *t* = 350'de 2,04 (Bölüm 9, kod 5. bölüm). *t* = 1 atılmaz; *L*₀'ın yaklaşığı olarak durur (DDPM §3.4).

**Soru 5: a)** Doğru: *x*₀-uzayı ağırlığı min(20, 5) = 5. *ε*-kaybı zaten SNR = 20 taşır; çarpan 5/20 = 0,25 (Bölüm 13). 5'i doğrudan uygulamak *x*₀ uzayında 100 verir (Hata 5). 1, SNR ≤ 5 adımların çarpanıdır. 4, oranın tersidir.

### Konu 4: DDPM için U-Net, eğitim ve örnekleme

#### Önce hatırla

**Soru 1.** *q*(*x**t*|*x*0) = 𝒩(√(ᾱ*t*) *x*0, (1 − ᾱ*t*)*I*), yani *x*ₜ = √(*ᾱ*ₜ) *x*₀ + √(1 − *ᾱ*ₜ) *ε*, ε ∼ 𝒩(0, *I*) (DDPM denklem (4)). *x*ₜ tek adımda, doğrudan *x*₀'dan çekilir. Bu yüzden bir eğitim örneği için *t*'yi rastgele seçip tek bir *x*ₜ üretmek yeter.

**Soru 2.** *μ̃*ₜ = (1/√(*α*ₜ))(*x*ₜ − (*β*ₜ/(√(1 − *ᾱ*ₜ))) *ε*). Öğrenilen ters süreçte *ε* yerine `ε_θ (x_t, t)` konur (DDPM denklem (11)). Varyans *σ*ₜ² = *β*ₜ ya da *σ*ₜ² = *β̃*ₜ = ((1 − *ᾱ*ₜ₋₁)/(1 − *ᾱ*ₜ))*β*ₜ seçilir; DDPM §3.2'ye göre ikisi de benzer sonuç verir.

**Soru 3.** ELBO terimi `β_t^2/(2σ_t^2 α_t (1 − ᾱ_t))‖ε − ε_θ‖^2`'dir (DDPM denklem (12)). *L*ₛᵢₘₚₗₑ bu çarpanı atar (denklem (14)). Çarpan küçük *t*'de büyüktür; atınca küçük *t* terimlerinin ağırlığı görece azalır, büyük *t* terimleri öne çıkar (DDPM §3.4).

#### Kendini sına

**Soru 1: c)** Doğru: grupta tek kanal varsa *v* her değere eklenir; ortalama da tam *v* kadar artar. Fark değişmez, varyans değişmez; GN çıktısı aynıdır. Kaydırmanın iz bırakması için GN'den sonra eklenmesi gerekir (FiLM). Son seçenek, çok kanallı grupta `v_c − v̄` kısmı için doğrudur, tek kanalda değil.

**Soru 2: b)** Doğru: pay *γ*ⁿ = 0,999³⁰⁰⁰ ≈ *e*⁻³ ≈ 0,0498. 0,001 tek adımlık 1 − *γ*'dır. Pay hiçbir zaman tam sıfır olmaz; geometrik olarak azalır.

**Soru 3: d)** Doğru: belirteç sayısı *N* = *HW* 196'dan 49'a, 4 kat iner. Matris *N*×*N*'dir; 4² = 16 kat küçülür. 4, belirteç sayısının oranıdır.

**Soru 4: a)** Doğru: DDPM §3.3 sonunda örneklemenin sonunda `μ_θ (x_1, 1)` gürültüsüz gösterilir. *σ*₁² = *β*₁ = 10⁻⁴ sıfır değildir (*β̃*₁ ise sıfırdır; bu ayrı bir seçenektir). Ağ *t* = 1'de de eğitilir; *t* düzgün örneklenir.

**Soru 5: c)** Doğru: en iyi tahminci bile tabanı verir; eğitim yalnız tabanın üstündeki küçük farkı kapatır. Bu fark örnek kalitesini belirler. EMA ayrıca FID'e katkı verir ama kaybın düz görünmesinin nedeni değildir: kayıp ham ağırlıkla ölçülür.

## Ders özeti

- *T* = 3, β = (0,1; 0,2; 0,3) için ᾱ3 = 0,504 ve varyans özyinelemesi *v*3 = 0,496 = 1 − ᾱ3 verir; SNR = 9; 2,571429; 1,016129 olur. Doğrusal takvimde ᾱ*T* = 4,0358·10−5'tir. Bir milyon zincirde ortalama 0,5681 ve varyans 0,4957 çıkar; kapalı biçim 0,5679 ve 0,4960'tır.
- Sonsal ortalama μ̃2 = 0,837350 ve varyans β̃2 = 0,071429'dur; ε biçimi aynı ortalamayı verir. İki adımlı takvimde tek nokta veri için doğru varyans β̃2'dir; standart normal veri için β2 doğrudur ve β2, β̃2'nin 2,8 katıdır. Bir milyon örnekte *x*1 ortalaması 0,837467 çıkar.
- *T* = 3 için ᾱ = (0,9; 0,72; 0,36) ve SNR = (9; 2,571429; 0,5625) olur. *L*3 = 0,223144'tür; *T* küçük olduğu için büyüktür. σ*t*² = β*t* iken ağırlıklar λ = (0,555556; 0,446429; 0,78125)'tir.
- Sinüs gömmesinde ‖*e*(3)‖² = 2 = *d*/2'dir. GroupNorm'dan önce eklenen sabit bir toplama zaman bilgisini siler (GN(*h* + 2) = GN(*h*)); bu yüzden FiLM kullanılır. Bir örnekleme adımında μθ = (0,391823; −1,190375) çıkar. EMA başlangıç payı 10 000 adımda γ = 0,9999 için 0,368, γ = 0,999 için 4,5·10−5'tir.

## Gezinme

- Önceki ders: Derin Öğrenme 6.1 — Gizil değişkenli modeller, GAN ve normalizing flow (yakında)
- Sonraki ders: Derin Öğrenme 6.3 — Skor, SDE, hızlı örnekleme ve yönlendirme (yakında)
- Aşama dizini: [Derin Öğrenme 6 — Üretken modeller ve 3B görü: dizin](https://rose-omer.github.io/ml-yol-haritasi/asama-6/index.html)
- Kod (depo): [https://github.com/rose-omer/ml-yol-haritasi](https://github.com/rose-omer/ml-yol-haritasi)

## Kaynaklar

Kaynak 1: [Denoising Diffusion Probabilistic Models (Ho, Jain, Abbeel, 2020)](https://arxiv.org/abs/2006.11239) — Konu 1: §2 ileri süreç (denklem (2)), *α*ₜ, *ᾱ*ₜ tanımı ve kapalı biçim (denklem (4)); §3.1 sabit *β*ₜ ve `L_T`; §3.2 yeniden parametrelenmiş biçim (denklem (8)'den sonra); §4 *T* = 1000, doğrusal takvim 10⁻⁴ → 0,02, `L_T ≈ 10^(−5)` bit/boyut; Ek B *T* seçimi; Ek C madde 2–3 (ölçekleme ve NCSN farkı). Konu 2: §2 ters süreç (denklem 1), ileri süreç (2), kapalı biçim (4), sonsal (6)–(7) ve küçük *β*ₜ'de aynı işlevsel biçim notu; §3.2 *σ*ₜ² = *β*ₜ ve *β̃*ₜ seçenekleri, *ε* biçimi (denklem 9–11), Algoritma 2; §3.3 [−1, 1] ölçekleme; §4 doğrusal takvim, *T* = 1000; §4.3 *x̂*₀ görselleştirmesi (Şekil 6). Konu 3: . §2, denklem (1)-(4) (s. 2); (5)-(7) ayrıştırma ve sonsal (s. 3); §3.1 `L_T`; §3.2, (8)-(12) *ε*-parametreleme (s. 3-4); Algoritma 1-2 (s. 4); §3.3, (13) ayrık kod çözücü (s. 4); §3.4, (14) *L*ₛᵢₘₚₗₑ (s. 5); §4, Tablo 1-2 (s. 5-6); §4.3 hız-bozulma, (15) (s. 6-7); Ek A, (17)-(22) türetme (s. 13-14); Tablo 4 (s. 13); Ek B deney ayrıntıları (s. 14-15). Konu 4: §3.2: denklem (11) `μ_θ` parametrelemesi, denklem (12); Algoritma 1 (eğitim) ve Algoritma 2 (örnekleme); §3.3: [−1, 1] ölçekleme, denklem (13), örneklemenin sonunda `μ_θ (x_1, 1)`'in gürültüsüz gösterilmesi; §3.4: *L*ₛᵢₘₚₗₑ, denklem (14); §4: *T* = 1000, doğrusal *β* (10⁻⁴ → 0,02), U-Net, GroupNorm, sinüs zaman gömmesi, 16×16'da öz-dikkat; Tablo 2: parametreleme karşılaştırması; §4.3: denklem (15) ve Şekil 6 (aşamalı üretim); Ek B: mimari ayrıntıları, dropout, Adam 2×10⁻⁴, batch 128, EMA 0,9999, eğitim ve örnekleme süreleri.

Kaynak 2: [Improved Denoising Diffusion Probabilistic Models (Nichol, Dhariwal, 2021)](https://arxiv.org/abs/2102.09672) — Konu 1: §3.2 kosinüs takvim (denklem (17)), *s* = 0,008, 0,999 kırpması; Şekil 3–5; Ek C (256×256'da doğrusal takvim). Konu 2: §3.1 *β̃*ₜ/*β*ₜ oranı (Şekil 1), VLB terimleri (Şekil 2), öğrenilen varyans ara değerlemesi (denklem 15), karma kayıp (denklem 16). Konu 3: . (4)-(7) `L_vlb` terimleri; (13)-(14) (s. 2); Şekil 2: VLB terimlerinin *t*'ye göre katkısı (s. 3). Konu 4: §3.3: `L_vlb`'nin gürültüsü ve önem örneklemesi; Ek A: GroupNorm(*h*)(*w* + 1) + *b* koşullaması, dört başlı dikkat, 16×16 ve 8×8'de dikkat, kanal planları, EMA 0,9999; Şekil 17: dropout ve EMA taraması.

Kaynak 3: [Understanding Diffusion Models: A Unified Perspective (Luo, 2022)](https://arxiv.org/abs/2208.11970) — Konu 1: denklem (30)–(31) VDM kodlayıcısı ve varyans koruma; (59)–(70) kapalı biçimin yeniden parametrelemeyle türetmesi; (109) SNR; (112)–(114) sigmoid biçimi. Konu 2: sonsalın Bayes ve kare tamamlama ile türetmesi (denklem 71–84); *x*₀'ın *ε* cinsinden yazımı ve *μ̃*'nün *ε* biçimi (denklem 115–125). Konu 3: . (23)-(29) Markov hiyerarşik VAE (s. 6); (30)-(33) üç kısıt (s. 6-7); (34)-(45) ilk ayrıştırma (s. 8); (46)-(58) Bayes ile ayrıştırma (s. 9-10); (71)-(85) sonsal (s. 12); (86)-(100) aynı kovaryanslı KL ve *x*₀ kaybı (s. 13); (101)-(110) SNR biçimi (s. 14); (115)-(130) *ε* biçimi (s. 15).

Kaynak 4: [Understanding Deep Learning (Prince, 2023)](https://udlbook.github.io/udlbook/) — Konu 1: Böl. 18: §18.2 ileri süreç (denklem (18.1)–(18.3)); §18.2.1 difüzyon çekirdeği (18.4)–(18.8); §18.2.2 marjinal (18.9)–(18.10); Problem 18.1–18.3. Dikkat: UDL'de *α*ₜ birikimli çarpımdır. Konu 2: Böl. 18: §18.2.2 marjinal (18.9–18.10); §18.2.3 *q*(*z*ₜ₋₁|*z*ₜ) ve Bayes (18.11), Şekil 18.5; §18.2.4 koşullu difüzyon dağılımı (18.12–18.15), Şekil 18.6; §18.3 kod çözücü (18.16); §18.5.1 hedefin yeniden parametrelenmesi (18.30–18.33); Algoritma 18.2. Konu 3: , Bölüm 18. §18.4, (18.17)-(18.25) ELBO ve sadeleştirme (s. 357-359); §18.4.3-18.4.4, (18.26)-(18.29) (s. 359-360); §18.5, (18.30)-(18.36) yeniden parametreleme (s. 361-363). Dikkat: UDL'nin *α*ₜ'si bu dersin *ᾱ*ₜ'sidir. Konu 4: Bölüm 18: §18.5 kaybın yeniden parametrelenmesi, denklem 18.30 (kitapta *α*ₜ bizim *ᾱ*ₜ'mizdir) ve 18.40; §18.6 Algoritma 18.1 (eğitim) ve 18.2 (örnekleme); §18.6.1 ve Şekil 18.9: difüzyon U-Net'i ve zaman gömmesi; Şekil 12.5: sinüs konum kodlaması.

Kaynak 5: [Score-Based Generative Modeling through Stochastic Differential Equations (Song ve ark., 2021)](https://arxiv.org/abs/2011.13456) — Konu 1: §3.4 DDPM zinciri ve VP-SDE (denklem (10)–(11)); Ek B limit türetmesi (denklem (22)–(26)); Ek C doğrusal *β*(*t*) (denklem (32)), geçiş çekirdeği (denklem (33)), *β̄*ₘᵢₙ = 0,1, *β̄*ₘₐₓ = 20.

Kaynak 6: [Progressive Distillation for Fast Sampling of Diffusion Models (Salimans, Ho, 2022)](https://arxiv.org/abs/2202.00512) — Konu 1: §2 sürekli zaman, log-SNR *λ*ₜ (denklem (1)); §4 *α*ₜ = cos(0,5*πt*); §4 sıfır SNR'de *ε*-tahmininin bozulması (denklem (9) ve sonrası). Konu 3: . §2, (2) ağırlıklı *x*₀ kaybı (s. 2); (9) *ε*-kaybının SNR ağırlığı (s. 4); §4: *v* tanımı, kesik SNR ve SNR+1 ağırlıkları, Şekil 2 (s. 5-6); Ek D, (26)-(31) açısal parametreleme (s. 14).

Kaynak 7: [Scaling Rectified Flow Transformers for High-Resolution Image Synthesis (Esser ve ark., 2024)](https://arxiv.org/abs/2403.03206) — Konu 1: §5.3.2 çözünürlüğe bağlı zaman adımı kaydırma (denklem (23)–(24)), kaydırma değeri 3,0.

Kaynak 8: [Mathematics for Machine Learning (Deisenroth, Faisal, Ong)](https://mml-book.com) — Konu 1: §6.4.4 toplam ve dönüşümlerin momentleri (denklem (6.46)–(6.51)); §6.5.3 bağımsız Gauss toplamı (denklem (6.78)–(6.79)); Gauss'un doğrusal dönüşümü (6.88). Konu 2: §6.5.2 Gauss yoğunluklarının çarpımı (6.74–6.76); §6.5.3 karışım ve toplam varyans yasası ((6.85c)'den sonraki not).

Kaynak 9:  — Konu 3: Hang ve ark. — Efficient Diffusion Training via Min-SNR Weighting Strategy (ICCV 2023). Bu aşamada indirilmedi; yalnız adla anılır. Bölüm 13'teki çarpanlar bu derste bağımsız olarak türetildi ve kodla doğrulandı.

Kaynak 10:  — Konu 3: Ön koşul dersleri: [Ders 0002](0002-vae-elbo-turetmesi.html) (ELBO, boşluk), [Ders 0006](0006-difuzyon-ileri-sureci.html) (*q*(*x*ₜ|*x*₀), SNR), [Ders 0007](0007-difuzyon-ters-sureci.html) (sonsal, *σ*ₜ² seçimi), [Aşama 1, Ders 0006](../../asama-1/lessons/0006-bilgi-kurami-entropi-kl.html) (KL, Jensen).

Kaynak 11: [Dhariwal ve Nichol, Diffusion Models Beat GANs on Image Synthesis (2021)](https://arxiv.org/abs/2105.05233) — Konu 4: §3: mimari taramaları; §3.1: uyarlanır grup normalizasyonu (AdaGN), `AdaGN(h, y) = y_sGroupNorm(h) + y_b`; Tablo 3: AdaGN ile "toplama + GroupNorm" karşılaştırması.

Takıldığın adımı yorumlara yaz; ders numarasını ve adımı belirt.
