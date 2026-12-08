# Derin Öğrenme 6.1 — Gizil değişkenli modeller, GAN ve normalizing flow: ölçütler, vae, gan, akış

Derin Öğrenme Türkçe · Aşama 6 · Ders 6.1 · Okuma süresi: yaklaşık 284 dk

**Bu dersin sonunda:**

- Negatif log-olabilirliği bit/boyut cinsine çevirir, nicemleme bozmanın gerekçesini ispatlar, Inception Score'u ve iki Gauss arasındaki Fréchet uzaklığının kapalı biçimini türetir, FID'in örnek sayısına bağlı yanlılığını ölçersin.
- Gizil değişkenli modelde marjinal olabilirliğin ve sonsalın neden hesaplanamadığını açıklar, ELBO'yu Jensen eşitsizliğiyle ve KL özdeşliğiyle iki yoldan türetir, IWAE sınırının *K* ile sıkılaştığını ispatlarsın.
- ELBO'nun kodlayıcıya göre gradyanını skor fonksiyonu ve yeniden parametreleme yoluyla türetir, köşegen Gauss KL'sini ve olabilirlikleri kayıp fonksiyonuna çevirir, β, sonsal çöküşü ve VQ-VAE'yi aynı çerçevede açıklarsın.
- GAN amacından optimal ayırıcıyı ve 2 JS − ln 4 eşitliğini türetir, doymuş kaybın gradyan vermemesini, JS'nin örtüşmeyen dağılımlarda sabit kalmasını ve Wasserstein-1'in bunu nasıl çözdüğünü gösterirsin.
- Değişken değişimi formülünü 1B'de ve *n* boyutta türetir, afin bağlaşım katmanının ileri, ters ve log-determinant formüllerini çıkarır, Glow katmanlarının log-determinantını LU ile hesaplar, MAF ile IAF ödünleşimini ve akışların topoloji sınırını açıklarsın.
- Her konunun Python kodunu çalıştırır: MNIST öznitelik çıkarıcıyla FID, doğrusal Gauss modelde ELBO ve IWAE, evrişimli VAE, 8 Gauss halkasında GAN ve iki ay verisinde RealNVP; çıktıları kâğıttaki sayılarla karşılaştırırsın.

## Bu derste

- Konu 1: Üretken modelleri değerlendirme ölçütleri
- Konu 2: VAE: ELBO türetmesi
- Konu 3: Yeniden parametreleme ve VAE eğitimi
- Konu 4: GAN: min-max amaç ve optimal ayırıcı
- Konu 5: Normalizing flow: değişken değişimi

## Konu 1: Üretken modelleri değerlendirme ölçütleri

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 (Aşama 1, Ders 0006): Entropiyi nat'tan bit'e nasıl çevirirsin? KL sapması neden negatif olamaz?

**Soru 2.** Soru 2 (Aşama 1, Ders 0007): En büyük olabilirlik (MLE) hangi KL'yi küçültür?

**Soru 3.** Soru 3 (Aşama 2, Ders 0010): Sınıflandırmada kesinlik (precision) ve duyarlılık (recall) neyi ölçer?

### Neden gerekli

Sınıflandırıcıyı değerlendirmek kolaydır: test kümesinde doğruluğa bakarsın. Üretken modelde tek bir "doğru cevap" yoktur. Model yeni bir rakam çizer; o rakam hiçbir test görüntüsüne eşit olmak zorunda değildir. Peki modelin iyi olduğunu nasıl söyleriz?

Bu aşamanın her dersi bir üretken model kurar: VAE, GAN, flow, difüzyon, flow matching. Her birinin sonunda "hangisi daha iyi?" sorusunu soracağız. Bu derste o soruyu sormanın araçlarını kuruyoruz. Araçların her biri farklı bir şeyi ölçer ve her birinin kör noktası vardır. Hepsini bilmeyen kişi yanlış sonuca kolayca varır: örneğin eğitim kümesini ezberleyen bir model FID'de neredeyse kusursuz görünür (kodun 8. bölümü).

Ders boyunca iki ayrımı akılda tut:

- **Olabilirlik tabanlı ölçüt** modelin olasılığını kullanır. Yalnız yoğunluk verebilen modellerde çalışır (flow, VAE için sınır, difüzyon için sınır).
- **Örnek tabanlı ölçüt** yalnız modelin ürettiği örneklere bakar. Her modelde çalışır (GAN dahil). Bunlar örnekleri önceden eğitilmiş bir ağın öznitelik uzayına taşır ve orada karşılaştırır.

### Sezgi

Bir üretken modelden üç iş isteriz (UDL §14.1-14.3). Her işin kendi ölçütü vardır:

![Üretken modelin üç görevi ve ölçütleri](gorsel/k1-sek-01.png)

*Şekil 1. Üç görev ve ölçütleri. Yeşil: olabilirlik tabanlı ölçütler (model yoğunluk vermeli). Turuncu: örnek tabanlı ölçütler (her modelde çalışır). Mavi: gösterim kalitesi, bir aşağı akış görevinin başarısıyla ölçülür.*

Örnek tabanlı ölçütlerin ortak fikri şudur: gerçek görüntüleri ve üretilen görüntüleri aynı öznitelik çıkarıcıdan geçir. İki nokta bulutu elde edersin. Sonra iki bulutu karşılaştır. FID iki buluta birer Gauss oturtur ve Gauss'lar arasındaki uzaklığı ölçer. Kesinlik ve geri çağırma ise bulutların birbirini ne kadar örttüğüne bakar.

Örtü fikrini 1B bir örnekle görelim. Gerçek noktalar {0, 1, 2, 3}. Model yalnız sol bölgede, ama gerçekçi örnekler üretiyor: {0,2; 0,5; 0,8; 1,1}. Her noktanın çevresine, kendi kümesindeki en yakın komşusuna kadar uzanan bir aralık (*k* = 1) koyalım.

![Bir boyutta kesinlik ve geri çağırma örneği](gorsel/k1-sek-02.png)

*Şekil 2. Örtü ile kesinlik ve geri çağırma. Her üretilen nokta (turuncu) gerçek bölgenin (mavi şerit) içindedir: kesinlik 1. Gerçek noktalardan yalnız 0 ve 1 üretilen bölgenin (turuncu şerit) içindedir: geri çağırma 0,5. Model kaliteli ama çeşitsizdir. FID bu iki durumu tek bir sayıda birleştirir; bu ölçüt ayırır.*

Olabilirlik tarafında da bir tuzak var. Pikseller tamsayıdır. Sürekli bir yoğunluk, her tamsayının üstüne sonsuz incelikte bir tepe koyarak olabilirliği sınırsız büyütebilir. Çare, tamsayılara küçük düzgün gürültü eklemektir (nicemleme bozma):

![Nicemleme bozmasız ve bozmalı yoğunluk](gorsel/k1-sek-03.png)

*Şekil 3. Ayrık veri *P* = (0,1; 0,2; 0,3; 0,4). Solda sürekli model her tamsayıya sonsuz dar bir tepe koyar; ortalama log-olabilirlik sınırsız büyür ve anlamsızlaşır. Sağda veriye [0, 1) aralığında düzgün gürültü eklenmiştir. Artık bir hücreye düşen yoğunluğun integrali en çok 1'dir; en iyi yoğunluk basamaklıdır ve ortalama log-olabilirlik −*H*(*P*)'yi geçemez.*

### Matematik: adım adım

#### 1. Üretken modelin üç görevi

Veri *x* ∈ ℝᴰ bilinmeyen bir *p*ᵥₑᵣᵢ(*x*) dağılımından gelir. Üretken model (generative model) `p_θ (x)` bu dağılımı öğrenmeye çalışır. Üç görev vardır (UDL §14.1-14.2):

1. **Yoğunluk kestirimi (density estimation).** Yeni bir *x* için `p_θ (x)`'i hesapla. Kullanım: aykırı değer bulma, sıkıştırma, model karşılaştırma. Ölçüt: test kümesinde negatif log-olabilirlik (Bölüm 2).
2. **Örnekleme (sampling).** `x ∼ p_θ` üret. Kullanım: görüntü, video, 3B sahne üretmek. Ölçüt: örnek tabanlı ölçütler (Bölüm 4-10).
3. **Gösterim öğrenme (representation learning).** Gizil değişkenli modelde *x*'ten bir *z* çıkar; *z* verinin anlamlı özetini taşısın. Ölçüt: *z* üstünde eğitilen basit (ör. doğrusal) bir sınıflandırıcının başarısı.

Modeller bu görevlerde farklı güçtedir. UDL Şekil 14.3'e göre GAN yoğunluk vermez; flow tam ve verimli olabilirlik verir; VAE ve difüzyon olabilirlik için yalnız alt sınır verir. Bu yüzden olabilirlik, bütün modelleri karşılaştırmaya yetmez. Örnek tabanlı ölçütler gerekir.

#### 2. Negatif log-olabilirlik ve bit/boyut

Test kümesi `{x_1, …, x_N}`, her örnek *D* boyutlu olsun (MNIST'te *D* = 28·28 = 784). Ortalama negatif log-olabilirlik (NLL), örnek başına nat cinsindendir:

![Formül: \mathrm{NLL} = -\frac{1}{N}\sum_{n=1}^{N} \ln p_\theta(x_n) \quad [\text{nat / örnek}]](gorsel/k1-form-01.png)

Bu sayı görüntü boyutuyla büyür; 32×32 ile 64×64 görüntü karşılaştırılamaz. İki dönüşümle ortak bir birime geçeriz.

![Türetme kartı: 2. Negatif log-olabilirlik ve bit/boyut](gorsel/k1-tur-01.png)

*Türetme kartı: Negatif log-olabilirlik ve bit/boyut (adımlar numaralı).*

**Yorum.** Aşama 1, Ders 0006'daki kaynak kodlama yorumuna göre −log₂ *p*(*x*), *x*'i bu modelle kodlamak için gereken bit sayısıdır. bpd, piksel başına ortalama kod uzunluğudur. Hiçbir şey öğrenmemiş bir model 256 seviyeyi eşit olasılıkla verir: *P*(*x*) = 256⁻ᴰ, −log₂ *P*(*x*) = 8*D*, bpd = 8. Bu taban çizgisidir; iyi model bunun çok altına iner. Glow makalesi (§2) de iki amacın "nat ya da bit cinsinden beklenen sıkıştırma maliyeti" olduğunu yazar.

**Neden test kümesi?** Eğitim olabilirliği yanıltıcıdır: her eğitim noktasına çok yüksek olasılık veren ama aradaki bölgeye hiçbir şey vermeyen model eğitimde mükemmel görünür, yalnız eğitim verisini üretir (UDL §14.3, "Test likelihood"). Test olabilirliği hem genellemeyi hem kapsamayı ölçer: model verinin bir kısmına çok olasılık yığarsa başka yerden kısmak zorundadır ve test örneklerinin bir kısmı düşük olasılık alır.

> **Sonuç: bit/boyut.** bpd = NLL/(*D* ln 2). Düzgün 8 bitlik model 8 verir. Küçük bpd iyidir. Yalnız aynı veri ölçeğinde ve aynı nicemleme bozmasıyla hesaplanan bpd'ler karşılaştırılır (Bölüm 3).

#### 3. Ayrık piksel ve nicemleme bozma

**Sorun.** Piksel değerleri {0, 1, …, 255} kümesindedir: ayrıktır. Flow ve difüzyon modelleri ise ℝᴰ üstünde sürekli bir yoğunluk *p*(*y*) tanımlar. Sürekli yoğunluğu ayrık noktalarda değerlendirmek anlamsızdır. Neden?

![Türetme kartı: 3. Ayrık piksel ve nicemleme bozma](gorsel/k1-tur-02.png)

*Türetme kartı: Ayrık piksel ve nicemleme bozma (adımlar numaralı).*

Model veriyi öğrenmeden, yalnız tepeleri inceltip "sonsuz iyi" görünür. UDL (§16.5.2) aynı nedeni verir: gürültü eklenmezse eğitim olabilirliği sınırsız artar. Glow (§2) bu yüzden sürekli veride gürültülü *x̃* ile yazılan amacı (Denklem 2) kullanır.

**Çare: düzgün nicemleme bozma (uniform dequantization).** Her tamsayı vektörüne bir hücre içinde düzgün gürültü ekle: *y* = *x* + *u*, *u* ∼ *U*[0, 1)ᴰ. Model sürekli *y* üstünde eğitilir. Bu sürekli modelden bir ayrık model tanımlayalım: *x*'in olasılığı, *x*'in hücresine düşen yoğunluğun integralidir:

![Formül: P_{\text{model}}(x) = \int_{[0,1)^D} p(x+u)\,du](gorsel/k1-form-02.png)

**Önerme.** Her *x* için `𝔼_(u∼U[0,1)^D)[ln p(x + u)] ≤ ln P_(model) (x) ≤ 0`.

![Türetme kartı: 3. Ayrık piksel ve nicemleme bozma](gorsel/k1-tur-03.png)

*Türetme kartı: Ayrık piksel ve nicemleme bozma (adımlar numaralı).*

**Sonuçlar.** (a) Bozmalı veride ortalama ln *p* artık sınırlıdır; tepe hilesi işe yaramaz. (b) Bozmalı log-olabilirliği artırmak, ayrık modelin log-olabilirliğinin bir alt sınırını artırmaktır. Raporlanan bpd, ayrık modelin gerçek bpd'sinin bir *üst* sınırıdır. (c) Eşitlik, *p* her hücrede sabitse sağlanır (Jensen'de *Z* sabit). Şekil 3'teki basamaklı yoğunluk budur.

**Ölçek sabiti.** Glow (§2, Denklem 2) amacı şöyle yazar: `ℒ ≃ (1/N) Σ_n − ln p_θ (x̃_n) + c`, *x̃* = *x* + *u*, *u* ∼ *U*(0, *a*), *c* = −*M* ln *a*. Burada *a* hücre genişliği, *M* boyut sayısıdır (biz *D* diyoruz). Neden *c* gerekir? Veriyi [0, 1] aralığına ölçeklersen (*y*′ = *y*/256) hücre genişliği *a* = 1/256 olur. Değişken değişimi: her boyut 256'ya bölündüğü için *p*′(*y*′) = 256ᴰ *p*(*y*). Öyleyse:

![Formül: -\ln p(y) = -\ln p'(y') + D\ln 256 \quad\Longrightarrow\quad \mathrm{bpd}_{[0,256]} = \mathrm{bpd}_{[0,1]} + \frac{D\ln 256}{D\ln 2} = \mathrm{bpd}_{[0,1]} + 8](gorsel/k1-form-03.png)

*c* = −*D* ln(1/256) = *D* ln 256 tam olarak bu düzeltmedir. Düzeltmeyi unutan kişi negatif bpd raporlayabilir (elle örnek 1). RealNVP de (§4.1) veriye logit dönüşümü uygular ve bpd hesabında bu dönüşümün Jacobian'ını hesaba katar.

> **Sonuç: nicemleme bozma.** Sürekli modeli tamsayı verisine doğrudan uydurmak sınırsız olabilirlik verir. *y* = *x* + *u* ile eğitilen modelin 𝔼ᵤ ln *p*(*x* + *u*) değeri ayrık log-olabilirliğin alt sınırıdır. bpd her zaman [0, 256] ölçeğinde (ya da +8 düzeltmesiyle) raporlanır.

#### 4. Inception Score

Salimans ve ark. (2016, §4) önceden eğitilmiş bir sınıflandırıcıyla (ImageNet'te eğitilmiş Inception ağı) örnek kalitesini ölçmeyi önerdi. İki istek var:

- Her görüntü net bir nesne içermeli: *p*(*y*| *x*) sivri olmalı (düşük entropi).
- Görüntüler çeşitli olmalı: marjinal *p*(*y*) = 𝔼ₓ[*p*(*y*| *x*)] düz olmalı (yüksek entropi).

İki isteği tek sayıda birleştiren tanım (Salimans §4; UDL Denklem 14.2-14.3):

![Formül: \mathrm{IS} = \exp\!\Big(\mathbb{E}_{x\sim p_G}\big[\mathrm{KL}\big(p(y\,|\,x)\,\|\,p(y)\big)\big]\Big), \qquad p(y) \approx \frac{1}{N}\sum_{n=1}^{N} p(y\,|\,x_n)](gorsel/k1-form-04.png)

*N* üretilen örnek sayısıdır. Üstel almak yalnız sayıları karşılaştırmayı kolaylaştırır (makalenin gerekçesi).

**IS bir karşılıklı bilgidir.** *C* sınıf sayısı olsun. KL'yi aç:

![Türetme kartı: 4. Inception Score](gorsel/k1-tur-04.png)

*Türetme kartı: Inception Score (adımlar numaralı).*

**Sınırlar.** KL negatif olamaz, öyleyse *I* ≥ 0 ve IS ≥ 1. Ayrıca *H*(*y*) ≤ ln *C* (düzgün dağılım en büyük entropiyi verir, Ders 0006) ve *H*(*y*|*x*) ≥ 0. Öyleyse *I* ≤ ln *C* ve IS ≤ *C*. En büyük değer *C*, ancak her görüntü tek bir sınıfa kesin atanırsa ve sınıflar eşit sıklıkta üretilirse çıkar. ImageNet'te *C* = 1000, MNIST'te *C* = 10. Büyük IS iyidir.

**İki zayıflık.**

1. **Gerçek veriyle karşılaştırma yoktur; sınıf içi çeşitlilik ödüllenmez.** Formülde gerçek görüntü hiç geçmez. Model her sınıftan tek bir kusursuz görüntü üretip onu tekrarlasa IS en büyük değeri alır (UDL §14.3). Heusel ve ark. (2017, §Experiments) FID'i tam bu eksik yüzünden önerir: "gerçek dünya örneklerinin istatistikleri kullanılmaz." Kodun 7. bölümünde eğitim görüntülerinin kopyası temiz test kümesi kadar yüksek IS alır.
2. **Sınıflandırıcıya ve veri kümesine bağlıdır.** Ölçüt yalnız sınıflandırıcının sınıflarıyla anlamlıdır; ImageNet dışı veri (yüz, yatak odası) için anlamsızdır. Sınıflandırıcıyı yeniden eğitmek sayıyı belirgin değiştirir (UDL §14.3). Üstelik IS doğrudan eniyilenirse model, sınıflandırıcıyı kandıran çekişmeli örnekler (adversarial examples) üretir (Salimans §6.2).

Salimans (s. 5) ayrıca çeşitlilik kısmı yüzünden IS'in yeterince büyük örnekte (50 bin) hesaplanmasını önerir.

> **Sonuç: Inception Score.** IS = exp *I*(*x*; *y*) = exp(*H*(*y*) − *H*(*y*|*x*)), 1 ≤ IS ≤ *C*. Netliği ve sınıflar arası çeşitliliği ölçer. Gerçek veriye bakmaz, sınıf içi çeşitliliği görmez, sınıflandırıcıya bağlıdır.

#### 5. Fréchet Inception Distance: kapalı biçimin ispatı

**Fréchet uzaklığı.** İki dağılım *P* ve *Q* arasındaki Fréchet uzaklığı, 2-Wasserstein uzaklığı olarak da bilinir (UDL Ek C.5.3, Denklem C.36):

![Formül: W_2^2(P, Q) = \min_{\pi \in \Pi(P,Q)} \mathbb{E}_{(X,Y)\sim\pi}\big[\|X - Y\|^2\big]](gorsel/k1-form-05.png)

Π(*P*, *Q*), marjinalleri *P* ve *Q* olan bütün ortak dağılımların (eşleşmelerin, coupling) kümesidir. Sezgi: *P*'nin kütlesini *Q*'ya taşımanın en ucuz yolunun ortalama kare maliyeti.

**FID'in tanımı.** Heusel ve ark. (2017, §Experiments, Denklem 6; Ek A1, Denklem 7) görüntüleri Inception ağının kodlama katmanına (UDL'ye göre Pool-3, 2048 boyut) taşır. Öznitelikleri çok değişkenli Gauss kabul eder. Gerekçe: ortalama ve kovaryans verildiğinde en büyük entropili dağılım Gauss'tur. Gerçek görüntülerin özniteliklerinden (*μ*₁, Σ₁), üretilenlerinkinden (*μ*₂, Σ₂) kestirilir ve:

![Formül: \mathrm{FID} = \|\mu_1 - \mu_2\|^2 + \mathrm{tr}\big(\Sigma_1 + \Sigma_2 - 2(\Sigma_1\Sigma_2)^{1/2}\big)](gorsel/k1-form-06.png)

Makale formülü kaynağa atıfla verir; UDL Denklem C.38 de aynısıdır. Şimdi bu ifadenin *W*₂²(𝒩(*μ*₁, Σ₁), 𝒩(*μ*₂, Σ₂))'ye eşit olduğunu ispatlayalım. **Varsayım:** Σ₁, Σ₂ pozitif tanımlıdır (≻ 0). Tekil durum Bölüm 5'in sonunda.

**Adım 1: ortalamayı ayır.** *X* = *μ*₁ + *X*₀, *Y* = *μ*₂ + *Y*₀ yaz; 𝔼*X*₀ = 𝔼*Y*₀ = 0.

![Formül: \mathbb{E}\|X - Y\|^2 = \|\mu_1-\mu_2\|^2 + 2(\mu_1-\mu_2)^\top\mathbb{E}[X_0 - Y_0] + \mathbb{E}\|X_0 - Y_0\|^2 = \|\mu_1-\mu_2\|^2 + \mathbb{E}\|X_0-Y_0\|^2](gorsel/k1-form-07.png)

Orta terim sıfırdır, çünkü 𝔼[*X*₀ − *Y*₀] = 0. Kaydırma eşleşmeyi değiştirmez; ortalama terimi her eşleşmede aynıdır.

**Adım 2: maliyeti çapraz kovaryansla yaz.** Γ = 𝔼[*X*₀*Y*₀ᵀ] çapraz kovaryans (*d*×*d*) olsun.

![Formül: \mathbb{E}\|X_0 - Y_0\|^2 = \mathbb{E}[X_0^\top X_0] + \mathbb{E}[Y_0^\top Y_0] - 2\,\mathbb{E}[X_0^\top Y_0] = \mathrm{tr}\,\Sigma_1 + \mathrm{tr}\,\Sigma_2 - 2\,\mathrm{tr}\,\Gamma](gorsel/k1-form-08.png)

Kural: skalar *a*ᵀ*b* = tr(*ba*ᵀ) ve iz ile beklenen değer yer değiştirir. Maliyet eşleşmenin yalnız Γ'sına bağlıdır. Öyleyse *W*₂²'yi bulmak, ulaşılabilen Γ'lar içinde tr Γ'yı en büyük yapmaktır.

**Adım 3: hangi Γ'lar ulaşılabilir?** Her eşleşmenin (*X*₀, *Y*₀) ortak kovaryansı pozitif yarı tanımlıdır (PSD):

![Formül: J = \begin{pmatrix} \Sigma_1 & \Gamma \\ \Gamma^\top & \Sigma_2 \end{pmatrix} \succeq 0](gorsel/k1-form-09.png)

Tersine, *J* ≽ 0 olan her Γ ulaşılabilir: (*X*₀, *Y*₀) ∼ 𝒩(0, *J*) al. Çok değişkenli Gauss'un marjinali, ilgili alt bloklu Gauss'tur; marjinaller 𝒩(0, Σ₁) ve 𝒩(0, Σ₂) olur. Demek ki ulaşılabilir Γ kümesi tam olarak {Γ:*J* ≽ 0}'dır. Gauss olmayan eşleşmeler yeni bir Γ getirmez.

**Adım 4: *J* ≽ 0 koşulunu sadeleştir (Schur tümleyeni).** *S* = Σ₂ − ΓᵀΣ₁⁻¹Γ olsun. Çarpımı doğrudan aç:

![Formül: \begin{pmatrix} I & 0 \\ \Gamma^\top\Sigma_1^{-1} & I \end{pmatrix}\begin{pmatrix} \Sigma_1 & 0 \\ 0 & S \end{pmatrix}\begin{pmatrix} I & \Sigma_1^{-1}\Gamma \\ 0 & I \end{pmatrix} = \begin{pmatrix} \Sigma_1 & \Gamma \\ \Gamma^\top & \Gamma^\top\Sigma_1^{-1}\Gamma + S \end{pmatrix} = J](gorsel/k1-form-10.png)

Sağdaki çarpan *T*, solundaki onun devriği *T*ᵀ'dir ve *T* terslenebilirdir (üçgen, köşegeni 1). *v*ᵀ*Jv* = (*Tv*)ᵀdiag(Σ₁, *S*)(*Tv*) ve *Tv* bütün vektörleri tarar. Öyleyse *J* ≽ 0 ⟺ diag(Σ1, *S*) ≽ 0 ⟺ *S* ≽ 0 (Σ1 ≻ 0 zaten).

Şimdi `K = Σ_1^(−1/2)Γ Σ_2^(−1/2)` tanımla (karekökler simetrik PSD köklerdir). `Γ = Σ_1^(1/2) KΣ_2^(1/2)` yerine koy:

![Formül: S = \Sigma_2 - \Sigma_2^{1/2}K^\top\Sigma_1^{1/2}\Sigma_1^{-1}\Sigma_1^{1/2}K\Sigma_2^{1/2} = \Sigma_2^{1/2}\big(I - K^\top K\big)\Sigma_2^{1/2}](gorsel/k1-form-11.png)

`Σ_2^(1/2)` terslenebilir olduğundan *S* ≽ 0 ⟺ *I* − *K*⊤*K* ≽ 0 ⟺ ‖*K*‖2 ≤ 1. (*I* − *K*⊤*K* ≽ 0, *K*ᵀ*K*'nın özdeğerlerinin, yani tekil değer karelerinin, 1'i aşmaması demektir.) Sonuç: ulaşılabilir Γ'lar, spektral normu en çok 1 olan *K*'lerle `Γ = Σ_1^(1/2) KΣ_2^(1/2)` biçimindekilerdir.

**Adım 5: tr Γ'nın en büyük değeri.** İzin döngüsel özelliğiyle (çarpanları döndürmek izi değiştirmez):

![Formül: \mathrm{tr}\,\Gamma = \mathrm{tr}\big(\Sigma_1^{1/2}K\Sigma_2^{1/2}\big) = \mathrm{tr}(KA), \qquad A = \Sigma_2^{1/2}\Sigma_1^{1/2}](gorsel/k1-form-12.png)

*A*'nın SVD'si *A* = *U* diag(*s*) *V*ᵀ olsun (Aşama 1, Ders 0002). *u*ᵢ, *v*ᵢ sütunlar, *s*ᵢ ≥ 0 tekil değerler.

![Türetme kartı: 5. Fréchet Inception Distance: kapalı biçimin ispatı](gorsel/k1-tur-05.png)

*Türetme kartı: Fréchet Inception Distance: kapalı biçimin ispatı (adımlar numaralı).*

**Adım 6: `Σ_i s_i = tr(Σ_1 Σ_2)^(1/2)`.** `B = A^T A = Σ_1^(1/2) Σ_2 Σ_1^(1/2)` simetrik PSD'dir ve özdeğerleri *s*ᵢ²'dir. Öyleyse `Σ_i s_i = tr B^(1/2)`. Şimdi Σ₁Σ₂'ye bak:

![Formül: \Sigma_1\Sigma_2 = \Sigma_1^{1/2}\big(\Sigma_1^{1/2}\Sigma_2\Sigma_1^{1/2}\big)\Sigma_1^{-1/2} = \Sigma_1^{1/2}\,B\,\Sigma_1^{-1/2}](gorsel/k1-form-13.png)

Σ₁Σ₂, *B*'ye benzerdir (similar). Simetrik olmasa da özdeğerleri *s*ᵢ² ≥ 0 ve köşegenleştirilebilirdir. Kökü `(Σ_1 Σ_2)^(1/2): = Σ_1^(1/2) B^(1/2) Σ_1^(−1/2)` tanımla. Karesi `Σ_1^(1/2) BΣ_1^(−1/2) = Σ_1 Σ_2`'dir; özdeğerleri *s*ᵢ ≥ 0'dır. Bu, özdeğerleri negatif olmayan tek köktür (ana kök, principal square root); `scipy.linalg.sqrtm` bunu döndürür. İz benzerlikte korunur: `tr(Σ_1 Σ_2)^(1/2) = tr B^(1/2) = Σ_i s_i`.

**Adım 7: birleştir.** Adım 1, 2, 5 ve 6:

![Formül: W_2^2 = \|\mu_1-\mu_2\|^2 + \mathrm{tr}\,\Sigma_1 + \mathrm{tr}\,\Sigma_2 - 2\,\mathrm{tr}(\Sigma_1\Sigma_2)^{1/2} \qquad \blacksquare](gorsel/k1-form-14.png)

**Tekil kovaryans.** Σ tekilse Σ + *εI* için formül geçerlidir ve iki taraf da *ε*'a sürekli bağlıdır; *ε* → 0 limitiyle formül korunur. Pratikte kestirilen Σ̂'nın rütbesi en çok *N* − 1'dir; *N* ≤ *d* ise tekildir (Bölüm 6).

**Özel durumlar ve kontrol.** 1B: Σᵢ = *σ*ᵢ², kök *σ*₁*σ*₂; *W*₂² = (*μ*₁ − *μ*₂)² + (*σ*₁ − *σ*₂)². Değişmeli (Σ₁Σ₂ = Σ₂Σ₁) durumda `tr(Σ_1 + Σ_2 − 2Σ_1^(1/2) Σ_2^(1/2)) = ‖Σ_1^(1/2) − Σ_2^(1/2)‖_F^2`. Kodun 3. bölümü 1B'de en iyi eşleşmeyi (sıralı eşleşme) doğrudan kurar ve formülle karşılaştırır.

**Sayısal not.** Σ₁Σ₂ simetrik değildir. `sqrtm` genel (Schur tabanlı) yöntem kullanır ve yuvarlamadan dolayı çok küçük sanal kısımlar üretebilir. Kestirilen kovaryans tekile yakınsa sanal kısım büyüyebilir. Kural: gerçek kısmı al, sanal kısmın büyüklüğünü raporla (kaynak notu). Değer sonlu çıkmazsa köşegene küçük bir *ε* (10⁻⁶) ekle. Simetrik eşdeğer `tr(Σ_1^(1/2) Σ_2 Σ_1^(1/2))^(1/2)` yalnız simetrik özayrışım ister ve sanal kısım üretmez; kod ikisini karşılaştırır.

> **Sonuç: FID.** FID, öznitelik uzayında iki Gauss arasındaki *W*₂²'dir. Ortalama terimi konum farkını, iz terimi yayılım ve biçim farkını ölçer. En iyi eşleşmede çapraz kovaryans `Σ_1^(1/2) VU^T Σ_2^(1/2)`'dir. Küçük FID iyidir; FID = 0 ancak iki Gauss aynıysa çıkar.

#### 6. FID'in örnek sayısına bağlı yanlılığı

Pratikte *μ* ve Σ bilinmez; *N* örnekten kestirilir: *μ̂* = (1/*N*) Σₙ *f*ₙ, Σ̂ = (1/(*N* − 1)) Σₙ(*f*ₙ − *μ̂*)(*f*ₙ − *μ̂*)ᵀ. Σ̂ yansızdır (Aşama 1, Ders 0007'deki *N* − 1 düzeltmesi). FID ise bu kestirimlerin doğrusal olmayan bir fonksiyonudur ve yanlıdır.

**Ortalama teriminin yanlılığı (kesin).** İki küme bağımsız, boyutları *N*₁ ve *N*₂ olsun. *Z* = *μ̂*₁ − *μ̂*₂ yaz.

![Türetme kartı: 6. FID'in örnek sayısına bağlı yanlılığı](gorsel/k1-tur-06.png)

*Türetme kartı: FID'in örnek sayısına bağlı yanlılığı (adımlar numaralı).*

Yanlılık pozitiftir ve 1/*N* hızıyla söner. Kodun 4. bölümü bunu Gauss veride ölçer.

**İz teriminin yanlılığı.** `tr(Σ̂_1 Σ̂_2)^(1/2)` karekök içerir; kapalı biçimli yanlılığı yoktur. Aynı dağılım durumunda yön kesindir: FID her zaman ≥ 0'dır (iki Gauss arasındaki *W*₂²'dir) ve iki kestirim tam eşit olmadıkça > 0'dır. Gerçek değer 0 olduğu için 𝔼[F̂ID] > 0 = FID: kestirici yukarı yanlıdır. Genel durumda yanlılık da yaklaşık *b*/*N* biçimindedir; *b* hem veriye hem modele bağlıdır. Kodun 6. bölümü MNIST'te `FID_N ≈ a + b/N` uydurur.

**Neden en az 10 bin örnek?**

- **Rütbe.** Inception öznitelikleri 2048 boyutludur. Σ̂'nın rütbesi en çok *N* − 1'dir. *N* ≤ 2048 ise Σ̂ tekildir; karekök kötü koşullanır ve sanal kısım büyür. *N* boyutun birkaç katı olmalıdır; 10 bin bu koşulu rahatça sağlar.
- **Yanlılık.** *b*/*N* terimi iki model arasındaki gerçek farka göre küçük olmalıdır. Az örnekte yanlılık farkı bastırır.
- **Karşılaştırılabilirlik.** Yanlılık *b* modele bağlı olduğu için farklı *N*'lerde hesaplanan FID'ler karşılaştırılamaz. Topluluk standardı 50 bindir: Heusel (Ek A1) CelebA deneyinde 50 bin örnek kullanır; Kynkäänniemi (§2) "FID'i 50 bin örnekle vermek standart uygulamadır" der. Örnek sayısı her zaman FID'in yanında yazılır (FID-10k, FID-50k).

> **Sonuç: yanlılık.** Ortalama terimi tam olarak trΣ₁/*N*₁ + trΣ₂/*N*₂ kadar yukarı yanlıdır. Toplam yanlılık yaklaşık *b*/*N*'dir ve *b* modele bağlıdır. FID yalnız aynı *N*, aynı referans küme ve aynı öznitelik çıkarıcıyla karşılaştırılır.

#### 7. Öznitelik çıkarıcı seçimi

FID, piksel uzayında değil, öznitelik çıkarıcının uzayında ölçer. Bu bir tasarım kararıdır ve sonucu değiştirir:

- **Inception-v3, Pool-3 (2048 boyut).** Standart seçim (UDL §14.3 notları). Bu birimler nesne sınıflarıyla en çok ilişkili olanlardır. Karşılaştırma anlamsal düzeyde olur; ince ayrıntılar görmezden gelinir. Ağın attığı bilgi sonuca hiç katkı vermez, oysa gerçekçilik için önemli olabilir (UDL §14.3).
- **DINOv2 tabanlı FD.** Kendi kendine denetimli (self-supervised) DINOv2 görü dönüştürücüsünün öznitelikleriyle aynı Fréchet uzaklığı hesaplanır (`FD_(DINOv2)`, Stein ve ark. 2023). Gerekçe: ImageNet sınıflandırıcısının öznitelikleri sınıf etiketlerine aşırı odaklanır; kendi kendine denetimli öznitelikler daha zengin bilgi taşır. Sayılar Inception FID'iyle aynı ölçekte değildir.
- **Ön işleme.** Görüntünün hangi yöntemle yeniden boyutlandırıldığı, hangi kitaplığın kullanıldığı, JPEG sıkıştırması da değeri değiştirir. Aynı uygulama kullanılmadan sayılar karşılaştırılmaz.

**Bu aşamanın MNIST FID'i.** Inception 28×28 gri rakamlar için uygun değildir. Bu aşamada FID, MNIST'te eğitilmiş küçük bir evrişimli sınıflandırıcının 128 boyutlu sondan bir önceki katmanıyla hesaplanır (kodun 5. bölümü; ağırlık `asama-6/kod/cikti/0001_mnist_siniflandirici.pt`). Ders 0015 ve 0018 projeleri bu çıkarıcıyı kullanır. Bu değerler Inception FID'iyle karşılaştırılamaz; yalnız bu aşamanın modelleri arasında karşılaştırılır. Kodun 7. bölümü aynı beş kümeyi üç çıkarıcıyla ölçer ve sıralamaların değiştiğini gösterir.

#### 8. Kesinlik ve geri çağırma

FID, örneklerin gerçekçiliğine de çeşitliliğine de duyarlıdır ama ikisini ayırmaz (UDL §14.3). Kaliteli ama çeşitsiz bir model ile çeşitli ama bulanık bir model aynı FID'i alabilir. Kynkäänniemi ve ark. (2019) iki sayıyı ayrı ölçer:

- **Kesinlik (precision):** üretilen örneklerin ne kadarı gerçek verinin dağılım yüzeyine (manifold) düşer? Kaliteyi ölçer.
- **Geri çağırma (recall):** gerçek örneklerin ne kadarı üretilen örneklerin yüzeyine düşer? Kapsamayı, yani çeşitliliği ölçer.

**Yüzeyin kestirimi.** Gerçek ve üretilen kümeler eşit boyutludur: `|Φ_r| = |Φ_g|`. Her öznitelik vektörü *ϕ*′ için, kendi kümesindeki *k*. en yakın komşusuna kadar uzanan bir küre kur. Kürelerin birleşimi yüzeyin kestirimidir. Üyelik fonksiyonu (Denklem 1):

![Formül: f(\phi, \Phi) = \begin{cases} 1, & \|\phi - \phi'\|_2 \le \|\phi' - \mathrm{NN}_k(\phi', \Phi)\|_2 \ \text{ en az bir } \phi' \in \Phi \text{ için} \\ 0, & \text{aksi hâlde} \end{cases}](gorsel/k1-form-15.png)

NNₖ(*ϕ*′, Φ), *ϕ*′'nin Φ içindeki *k*. en yakın komşusudur (kendisi sayılmaz). Ölçüt (Denklem 2):

![Formül: \mathrm{kesinlik} = \frac{1}{|\Phi_g|}\sum_{\phi_g\in\Phi_g} f(\phi_g, \Phi_r), \qquad \mathrm{geri\ çağırma} = \frac{1}{|\Phi_r|}\sum_{\phi_r\in\Phi_r} f(\phi_r, \Phi_g)](gorsel/k1-form-16.png)

**Ayarlar.** Makale VGG-16'nın ikinci tam bağlı katmanını kullanır; Inception-v3 benzer sonuç verir. *k* büyüdükçe küreler büyür ve iki sayı da artar; küçük *k* ikisini de düşürür. Makalenin seçimi *k* = 3 ve |Φ| = 50 000'dir (§2). Ölçüt de FID gibi örnek sayısından zayıfça etkilenir.

**Aşama 2, Ders 0010 ile bağ.** Sınıflandırmadaki kesinlik "pozitif dediklerimin ne kadarı doğru?" idi. Burada "üretilen" demek "pozitif demek"tir: üretilenlerin ne kadarı gerçek bölgede? Geri çağırma "gerçeklerin ne kadarını yakaladım?" sorusudur.

**Tipik desenler.** Mod düşmesi (mode dropping): bazı rakamlar hiç üretilmez → kesinlik yüksek, geri çağırma düşük. Gürültülü ya da bozuk örnekler → kesinlik düşük. Kodun 7. bölümü ikisini de gösterir.

**Zayıflık: aykırı noktalar.** Seyrek bölgede *k*. komşu uzaktır; küre büyür. Tek bir aykırı üretilen nokta, kocaman bir küre kurup çok sayıda gerçek noktayı "kapsar" ve geri çağırmayı şişirir. Makale de seyrek bölgelerde kürelerin büyüdüğünü belirtir ve tek örneği puanlamak için gerçekçilik skorunu (realism score, Denklem 3) tanımlar: `R(ϕ_g, Φ_r) = max_(ϕ_r)‖ϕ_r − NN_k (ϕ_r, Φ_r)‖_2/‖ϕ_g − ϕ_r‖_2`; *R* ≥ 1 ancak `f(ϕ_g, Φ_r) = 1` ise.

#### 9. CLIP skoru: metin-görüntü uyumu

Metinden görüntü üreten modelde (Ders 0019, 0021) ayrı bir soru vardır: görüntü, istenen metne uyuyor mu? CLIP, görüntü kodlayıcısı `E_I` ve metin kodlayıcısı `E_T` olan, eşleşen görüntü-metin çiftlerini ortak bir uzayda yaklaştıracak biçimde eğitilmiş bir modeldir. CLIP skoru iki gömmenin kosinüs benzerliğidir:

![Formül: \mathrm{CLIP\text{-}S}(x, c) = w\cdot\max\!\big(\cos(E_I(x), E_T(c)),\ 0\big), \qquad \cos(a,b) = \frac{a^\top b}{\|a\|\,\|b\|}](gorsel/k1-form-17.png)

CLIPScore makalesi (Hessel ve ark. 2021) *w* = 2,5 alır; difüzyon makalelerinin çoğu 100·cos raporlar. Skor, üretilen bir kümenin istemleri (prompt) üstünden ortalanır. Bilinmesi gerekenler: (a) CLIP skoru kaliteyi değil uyumu ölçer; bulanık ama doğru nesneli görüntü yüksek alır. (b) CLIP'in kendi körlükleri skora geçer: sayma, uzamsal ilişki ("küpün solunda") ve metin yazımında zayıftır. (c) Yönlendirme ölçeği artınca CLIP skoru genelde artar, FID bir noktadan sonra kötüleşir. Bu yüzden ikisi birlikte, bir ödünleşim eğrisi olarak raporlanır. Yönlendirme ölçeği ile FID/IS ödünleşimi Ders 0014'te ölçülür.

#### 10. Ezberleme denetimi

FID ve kesinlik/geri çağırma, eğitim kümesinin birebir kopyasını ödüllendirir: kopyalar gerçek dağılımın kusursuz örnekleridir. Kodun 7. bölümünde eğitim görüntüleri (kopya) temiz test kümesi kadar ya da biraz daha iyi puan alır: kesinlik 0,902 / 0,895, geri çağırma 0,891 / 0,876. Fark gürültü düzeyindedir; ama ölçütler kopyayı cezalandırmaz. En düşük FID (0,61) kısmen düzenekten gelir: kopya kümesi FID referansının (20 bin eğitim görüntüsü) içindedir. Oysa ezberleyen model işe yaramaz ve eğitim verisinin gizliliğini bozar. Denetim:

![Türetme kartı: 10. Ezberleme denetimi](gorsel/k1-tur-07.png)

*Türetme kartı: Ezberleme denetimi (adımlar numaralı).*

Büyük metin-görüntü difüzyon modellerinde eğitim görüntülerinin neredeyse birebir üretilebildiği gösterilmiştir (Carlini ve ark. 2023). Ders 0015'in projesi bu denetimi zorunlu adım olarak içerir.

#### 11. Ölçütler ve insan değerlendirmesi

Bütün bu ölçütler insan yargısının vekilidir. Uyuşmazlık sık görülür:

- **İnsan değerlendirmesi de kararsızdır.** Salimans (§4) insanlardan gerçek ile üretileni ayırmasını istedi. Sonuç, görevin kuruluşuna ve değerlendiricinin motivasyonuna göre değişti; hatalarıyla ilgili geri bildirim alan değerlendiriciler kusurları daha iyi buldu. CIFAR-10'da MTurk değerlendiricileri %78,7 doğruluk alırken yazarlar %95'in üstünde ayırt etti (§6.2).
- **Ölçüt eniyilenince bozulur.** IS doğrudan eniyilenirse çekişmeli örnekler çıkar (Salimans §6.2). Aynısı FID için de geçerlidir: değerlendirmede kullanılan ağa göre ayar yapmak, insanın görmediği bir "iyileşme" verir.
- **Öznitelik uzayının kör noktaları.** Inception'ın attığı ince ayrıntılar (doku, yüz simetrisi, el parmakları) FID'e girmez (UDL §14.3). İnsan bunları hemen görür.
- **Tek sayı, çok boyut.** FID kaliteyi ve çeşitliliği birleştirir; insan değerlendirmesi genelde yalnız kaliteye bakar (tek görüntüye). Kaliteli ama çeşitsiz model insanı memnun eder, FID'i kötüdür.

İyi uygulama: birden çok ölçütü birlikte raporla (FID, kesinlik, geri çağırma, gerekiyorsa CLIP skoru), örnek ızgarasını her zaman göster, ezberleme denetimini ekle ve mümkünse küçük bir insan değerlendirmesi yap.

### Elle örnek

Her sayı kodun 1. bölümünde doğrulanır.

#### Adım 1: bit/boyut

MNIST, *D* = 784. Bir model bir test görüntüsüne ln *p*(*x*) = −2000 nat verir.

- *D* ln 2 = 784·0,693147 = 543,4274.
- bpd = 2000/543,4274 = 3,6803. Düzgün model 8 verirdi; bu model piksel başına 4,3 bit kazandırır.

Ölçek tuzağı: başka bir model veriyi [0, 1]'e ölçeklemiş ve ln *p*′(*x*′) = +2350 bildirmiş. Yoğunluk 1'i aşabildiği için log-olabilirlik pozitiftir.

- [0, 1] ölçeğinde: bpd′ = −2350/543,4274 = −4,3244. Negatif bpd anlamsızdır; uyarı işaretidir.
- Düzeltme: *D* ln 256 = 8·543,4274 = 4347,4191. ln *p* = 2350 − 4347,4191 = −1997,4191.
- bpd = 1997,4191/543,4274 = 3,6756 = −4,3244 + 8. İkinci model birinciden biraz daha iyidir (3,6756 < 3,6803).

#### Adım 2: Inception Score, 3 sınıf, 2 görüntü

*p*(*y*|*x*₁) = (0,90; 0,05; 0,05), *p*(*y*|*x*₂) = (0,05; 0,90; 0,05).

- Marjinal: *p*(*y*) = (1/2)(0,95; 0,95; 0,10) = (0,475; 0,475; 0,05).
- KL₁ = 0,90 ln(0,90/0,475) + 0,05 ln(0,05/0,475) + 0,05 ln(0,05/0,05).
- ln(0,90/0,475) = −0,105361 + 0,744440 = 0,639080; ×0,90 = 0,575172.
- ln(0,05/0,475) = −2,995732 + 0,744440 = −2,251292; ×0,05 = −0,112565. Üçüncü terim 0.
- KL₁ = 0,462607. Simetriden KL₂ = 0,462607. Ortalama 0,462607.
- `IS = e^(0,462607) = 1,5882`. Üst sınır *C* = 3.

Karşılıklı bilgi denetimi: *H*(*y*) = −(2·0,475 ln 0,475 + 0,05 ln 0,05) = 0,707218 + 0,149787 = 0,857005. *H*(*y*|*x*) = −(0,9 ln 0,9 + 2·0,05 ln 0,05) = 0,094824 + 0,299573 = 0,394397. Fark 0,462608: aynı (son basamak yuvarlama).

Mod çökmesi: iki görüntü de (0,90; 0,05; 0,05) olsun. O zaman *p*(*y*) = *p*(*y*|*x*), her KL sıfır, IS = 1: en kötü değer. İdeal durum: üç görüntü, her biri tek sınıfa kesin; IS = 3.

#### Adım 3: FID, köşegen kovaryans

*μ*₁ = (0, 0), Σ₁ = diag(1, 4); *μ*₂ = (1, 2), Σ₂ = diag(4, 1).

- Ortalama terimi: 1² + 2² = 5.
- Σ₁Σ₂ = diag(4, 4); kök diag(2, 2); izi 4.
- İz terimi: tr Σ₁ + tr Σ₂ − 2·4 = 5 + 5 − 8 = 2. Denetim: (1 − 2)² + (2 − 1)² = 2 (değişmeli durum, `‖Σ_1^(1/2) − Σ_2^(1/2)‖_F^2`).
- FID = 5 + 2 = 7.

#### Adım 4: FID, köşegen olmayan kovaryans

*μ*₁ = (0, 0), Σ₁ = *I*; *μ*₂ = (1, 0), Σ2 = `[[2, 1], [1, 2]]`.

- Ortalama terimi: 1.
- Σ₁Σ₂ = Σ₂. Özdeğerler: det(Σ₂ − *λI*) = (2 − *λ*)² − 1 = 0 → *λ* = 3, 1.
- Kökün özdeğerleri √3 ve 1; iz √3 + 1 = 2,732051.
- İz terimi: 2 + 4 − 2·2,732051 = 0,535898.
- FID = 1 + 0,535898 = 1,535898 = 5 − 2√3.

#### Adım 5: kesinlik ve geri çağırma (Şekil 2)

*k* = 1. Gerçek {0, 1, 2, 3}; her noktanın en yakın komşusu 1 uzakta: yarıçaplar 1. Üretilen {0,2; 0,5; 0,8; 1,1}; en yakın komşu uzaklıkları 0,3: yarıçaplar 0,3.

- Kesinlik: 0,2 (0'a 0,2 ≤ 1), 0,5 (0'a 0,5), 0,8 (1'e 0,2), 1,1 (1'e 0,1). Dördü de içeride: 4/4 = 1.
- Geri çağırma: 0 (0,2'ye 0,2 ≤ 0,3) evet; 1 (1,1'e 0,1) evet; 2 (en yakın 1,1, uzaklık 0,9 > 0,3) hayır; 3 hayır. 2/4 = 0,5.

### Kod: sıfırdan ve doğrulama

Dosya: `asama-6/kod/0001_degerlendirme_olcutleri.py`. Çalıştırma (GPU kuralı, tek süreç): `asama-5\.venv-gpu\Scripts\python.exe araclar\gpu_calistir.py asama-5\.venv-gpu\Scripts\python.exe asama-6\kod\0001_degerlendirme_olcutleri.py`. Ortam: Python 3.12, PyTorch 2.15 (CUDA 13.2), torchvision 0.29, SciPy 1.18.1, Matplotlib 3.11.2; RTX 5070 Ti. Toplam süre bir dakikanın altında; sınıflandırıcının eğitimi birkaç saniye sürer. Tohumlar sabit (NumPy `default_rng(0..3)`, `torch.Generator` tohumları 0, 1, 4, 5, `torch.manual_seed(0)`, cuDNN belirlenimci). Veri: `asama-6/veri/MNIST` (torchvision). Kod, Ders 0015 ve 0018'in kullanacağı sınıflandırıcıyı `asama-6/kod/cikti/0001_mnist_siniflandirici.pt` olarak kaydeder; dosyada ağırlıklar (`durum`) ve 60 bin eğitim görüntüsünün öznitelik istatistikleri (`mu_egitim`, `sigma_egitim`) vardır.

**Ölçüt fonksiyonları.**

- `fid_hesapla(mu1, S1, mu2, S2)`: Bölüm 5'in formülü. `sqrtm(S1 @ S2)` ana kökü verir. Sonuç sonlu değilse köşegene 10⁻⁶ eklenir. Sanal kısmın en büyük mutlak değeri ikinci çıktıdır; gerçek kısım kullanılır. `warnings.catch_warnings` sqrtm'in "tekil matris" uyarısını yakalar ve `SQRTM_UYARI` listesine boyutu yazar; 7. bölüm sayıyı raporlar.
- `iz_kok_simetrik(S1, S2)`: Bölüm 5, Adım 6'nın simetrik biçimi. `eigh` ile Σ₁ = *Q*Λ*Q*ᵀ; `(Q * np.sqrt(l)) @ Q.T` `QΛ^(1/2) Q^T = Σ_1^(1/2)`'dir (her sütun kendi özdeğerinin köküyle çarpılır, broadcast). Sonra `Σ_1^(1/2) Σ_2 Σ_1^(1/2)`'nin özdeğerlerinin kökleri toplanır. `np.clip(..., 0, None)` yuvarlamadan gelen −10⁻¹⁶ gibi değerleri sıfırlar.
- `istatistik(Fm)`: ortalama ve `np.cov(..., rowvar=False)`; `rowvar=False` satırların örnek, sütunların öznitelik olduğunu söyler; bölen *N* − 1'dir.
- `inception_skoru(p)`: *p*(*y*) = satır ortalaması; KL `= Σ_y p ln p − Σ_y p ln p(y)`. `torch.special.xlogy(a, b)` *a* ln *b*'yi hesaplar ve *a* = 0 iken 0 verir; böylece 0 ln 0 = 0 kuralı (Heusel Ek A1) kendiliğinden sağlanır.
- `kesinlik_geri_cagirma(gercek, uretilen, k)`: Kynkäänniemi Denklem (1)-(2). `torch.cdist(Fm, Fm)` bütün çift uzaklıkları verir. Her satırın en küçük değeri noktanın kendisine uzaklığıdır (0); bu yüzden `kthvalue(k + 1)` *k*. komşuyu verir. `(d <= rg[None, :]).any(1)`: üretilen her örnek için "en az bir gerçek noktanın küresinde mi?" sorusu; `rg[None, :]` yarıçapları sütunlara yayar.

**Bölümler.**

1. Elle örneklerin bütün sayıları.
2. Nicemleme bozma: *P* = (0,1; 0,2; 0,3; 0,4)'ten 100 bin ayrık örnek. `karisim_lnp` ağırlıkları *P* olan dar Gauss karışımının log-yoğunluğudur; `np.logaddexp.reduce` `ln Σ_j e^(a_j)`'yi taşma olmadan hesaplar. Bozmasız veride *σ* küçültülür. Bozmalı veride (*y* = *x* + *u*) Gauss'lar hücre ortasına (*x* + 0,5) konur; `P_(model) (x)` hücre içi integral `np.trapezoid` ile 2001 noktada alınır ve önermenin eşitsizliği denetlenir.
3. FID fonksiyonu: rastgele 64 boyutlu kovaryanslar (*WW*ᵀ/*d*, PSD); iki yolun karşılaştırması; Σ₁Σ₂'nin simetrik olmadığı ama özdeğerlerinin gerçel ve negatif olmadığı; Adım 5'in sınırı (`K_en_iyi = V U^T`) ve en iyi *K*'nin çevresinde 2000 rastgele daralma (`np.linalg.norm(Kr, 2)` spektral normdur; 1'i aşarsa ona bölünür). 1B'de iki örneği sıralayıp eşleştirmek en iyi eşleşmedir; *W*₂²'nin örnek kestirimi formülle karşılaştırılır; bağımsız eşleşme (karıştırılmış sıra) daha pahalıdır.
4. Gauss veride ortalama teriminin yanlılığı, 500 tekrar.
5. MNIST sınıflandırıcısı: iki evrişim (32 ve 64 kanal, 3×3, ReLU, 2×2 maks havuzlama) + 128 birimli tam bağlı katman + 10 sınıf. Girdi [0, 1] aralığında, normalleştirme yok: üretken modellerin çıktısı da bu aralıktadır. Adam, *η* = 10⁻³, batch 128, 3 epoch. `oznitelik()` 128 boyutlu ReLU çıktısını verir; FID bu uzayda hesaplanır. `toplu()` veriyi 2000'lik parçalarla GPU'dan geçirir ve float64 CPU tensörüne toplar.
6. MNIST FID: eğitim kümesinin iki ayrık 10 binlik parçası (aynı dağılım). Yanlılık deneyi: referans 30 bin eğitim görüntüsü, örnekler kalan 30 binden *N* adet, her *N* için 5 tekrar; *N* ≥ 1000 noktalarına *a* + *b*/*N* uydurulur.
7. Beş küme, her biri 5000 görüntü: temiz test, Gauss gürültüsü (*σ* = 0,3, [0, 1]'e kırpılır), bulanıklık (7×7 Gauss çekirdeği, *σ* = 1,5), yalnız 0-4 rakamları (mod düşmesi), eğitim görüntülerinin kopyası (ezber). FID referansı 20 bin eğitim görüntüsü; kesinlik/geri çağırma için 5000 eğitim görüntüsü, *k* = 3. Üç öznitelik çıkarıcı: eğitilmiş CNN, aynı mimarinin eğitilmemiş (rastgele) kopyası, ham pikseller (784 boyut).
8. Ezberleme: 4900 test görüntüsü + 100 eğitim görüntüsünün kopyası. Her örneğin 60 bin eğitim görüntüsü içindeki iki en yakın komşusu (`topk(2, largest=False)`), piksel L2 uzaklığı. Bellek için 500'lük parçalar (500×60000 uzaklık matrisi).

```
"""Ders 0001 — Üretken modelleri değerlendirme ölçütleri.

Bölümler:
  1. Elle örnekler: bit/boyut, Inception Score, iki 2B Gauss arasında FID, 1B kesinlik/geri çağırma
  2. Nicemleme bozma: ayrık veride sürekli yoğunluğun sınırsız olabilirliği ve alt sınır
  3. FID fonksiyonu: sqrtm, sanal kısım, simetrik biçimle karşılaştırma, 1B W2 ve en iyi eşleşme
  4. Ortalama teriminin yanlılığı: E||m1 - m2||^2 = ||mu1 - mu2||^2 + tr S1/N1 + tr S2/N2
  5. MNIST sınıflandırıcısı (bu aşamanın öznitelik çıkarıcısı), doğruluk, kayıt
  6. MNIST FID: aynı dağılımdan iki örnek, örnek sayısıyla yanlılık
  7. Bozulmalar: FID, IS, kesinlik, geri çağırma; üç öznitelik çıkarıcı
  8. Ezberleme denetimi: eğitim kümesinde en yakın komşu

Çalıştırma (GPU, tek süreç):
  asama-5/.venv-gpu/Scripts/python.exe araclar/gpu_calistir.py \
      asama-5/.venv-gpu/Scripts/python.exe asama-6/kod/0001_degerlendirme_olcutleri.py
"""
import math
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
from scipy.linalg import sqrtm

KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
VERI = KOK.parent / "veri"
CIKTI.mkdir(exist_ok=True)
CIHAZ = "cuda" if torch.cuda.is_available() else "cpu"
np.set_printoptions(precision=6, suppress=True)


# ---------------------------------------------------------------- ölçütler
SQRTM_UYARI = []                               # sqrtm'in "tekil matris" uyarıları (boyut, sayı)


def fid_hesapla(mu1, S1, mu2, S2):
    """Iki Gauss arasındaki Fréchet uzaklığının karesi (FID formülü).
    Döndürür: (fid, sanal kısmın en büyük mutlak değeri)."""
    fark = mu1 - mu2
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        kok = sqrtm(S1 @ S2)                   # (S1 S2)^(1/2); simetrik değil, karmaşık çıkabilir
    if w:
        SQRTM_UYARI.append(S1.shape[0])
    if not np.isfinite(kok).all():             # tekil kovaryansta: köşegene küçük sayı ekle
        ek = 1e-6 * np.eye(S1.shape[0])
        kok = sqrtm((S1 + ek) @ (S2 + ek))
    sanal = float(np.max(np.abs(np.imag(kok)))) if np.iscomplexobj(kok) else 0.0
    kok = np.real(kok)
    fid = fark @ fark + np.trace(S1) + np.trace(S2) - 2.0 * np.trace(kok)
    return float(fid), sanal


def iz_kok_simetrik(S1, S2):
    """tr((S1 S2)^(1/2)) = tr((S1^(1/2) S2 S1^(1/2))^(1/2)): yalnız simetrik özayrışım."""
    l, Q = np.linalg.eigh(S1)
    A = (Q * np.sqrt(np.clip(l, 0, None))) @ Q.T          # S1^(1/2)
    m = np.linalg.eigvalsh(A @ S2 @ A)
    return float(np.sum(np.sqrt(np.clip(m, 0, None))))


def istatistik(Fm):
    """Öznitelik matrisinden (N x d) ortalama ve kovaryans (N-1 ile)."""
    Fm = np.asarray(Fm, dtype=np.float64)
    return Fm.mean(0), np.cov(Fm, rowvar=False)


def inception_skoru(p):
    """p: N x C sınıf olasılıkları. IS = exp(ortalama KL(p(y|x) || p(y)))."""
    p = torch.as_tensor(p, dtype=torch.float64)
    py = p.mean(0, keepdim=True)                           # p(y): örnekler üzerinden ortalama
    kl = (torch.special.xlogy(p, p) - torch.special.xlogy(p, py)).sum(1)  # 0 ln 0 = 0
    return float(kl.mean().exp()), kl


def kesinlik_geri_cagirma(gercek, uretilen, k=3):
    """Kynkäänniemi ve ark. (2019) Denklem (1)-(2). Girdi: iki öznitelik matrisi (tensör)."""
    def yaricap(Fm):
        d = torch.cdist(Fm, Fm)
        return d.kthvalue(k + 1, dim=1).values             # 1. en küçük kendisi (0); k+1. = k. komşu
    rg, ru = yaricap(gercek), yaricap(uretilen)
    d = torch.cdist(uretilen, gercek)                      # Ng x Nr
    kesinlik = (d <= rg[None, :]).any(1).double().mean().item()
    geri = (d.T <= ru[None, :]).any(1).double().mean().item()
    return kesinlik, geri


# ---------------------------------------------------------------- 1. elle örnekler
print("=== 1. Elle örnekler ===")
D = 28 * 28
lnp = -2000.0
print(f"bit/boyut: -ln p = {-lnp:.1f} nat, D = {D}, D ln 2 = {D * math.log(2):.4f} "
      f"-> bpd = {-lnp / (D * math.log(2)):.4f}")
lnp01 = 2350.0
bpd01 = -lnp01 / (D * math.log(2))
lnp256 = lnp01 - D * math.log(256)
print(f"[0,1] ölçeğinde ln p = {lnp01:.1f} -> bpd = {bpd01:.4f}; [0,256] ölçeğinde ln p = {lnp256:.4f} "
      f"-> bpd = {-lnp256 / (D * math.log(2)):.4f} (fark {(-lnp256 / (D * math.log(2))) - bpd01:.4f})")

p = np.array([[0.90, 0.05, 0.05], [0.05, 0.90, 0.05]])
is_, kl = inception_skoru(p)
print("IS örneği: p(y) =", p.mean(0), "KL =", kl.numpy().round(6), f"IS = {is_:.6f}")
is_cokme, _ = inception_skoru(np.array([[0.90, 0.05, 0.05], [0.90, 0.05, 0.05]]))
is_ideal, _ = inception_skoru(np.eye(3))
print(f"IS mod çökmesi (iki görüntü aynı sınıf) = {is_cokme:.6f}; IS ideal (3 sınıf, kesin) = {is_ideal:.6f}")

mu1, S1 = np.zeros(2), np.diag([1.0, 4.0])
mu2, S2 = np.array([1.0, 2.0]), np.diag([4.0, 1.0])
f1, s1 = fid_hesapla(mu1, S1, mu2, S2)
print(f"FID örnek A (köşegen): {f1:.6f}  (elle 7)  sanal kısım {s1:.1e}")
mu2b, S2b = np.array([1.0, 0.0]), np.array([[2.0, 1.0], [1.0, 2.0]])
f2, s2 = fid_hesapla(np.zeros(2), np.eye(2), mu2b, S2b)
print(f"FID örnek B (köşegen değil): {f2:.6f}  (elle 5 - 2*sqrt(3) = {5 - 2 * math.sqrt(3):.6f})")

gercek1 = torch.tensor([[0.0], [1.0], [2.0], [3.0]], dtype=torch.float64)
uretilen1 = torch.tensor([[0.2], [0.5], [0.8], [1.1]], dtype=torch.float64)
pr = kesinlik_geri_cagirma(gercek1, uretilen1, k=1)
print(f"1B kesinlik/geri çağırma (k=1): kesinlik = {pr[0]:.2f}, geri çağırma = {pr[1]:.2f}")

# ---------------------------------------------------------------- 2. nicemleme bozma
print("\n=== 2. Nicemleme bozma ===")
rng = np.random.default_rng(0)
P = np.array([0.1, 0.2, 0.3, 0.4])
x = rng.choice(4, size=100_000, p=P)
print(f"-H(P) = sum P ln P = {np.sum(P * np.log(P)):.4f} nat (ayrık modelin en iyi ortalama ln P'si)")


def karisim_lnp(y, merkez_kaydir, s):
    """Tamsayılara (+ kaydırma) yerleşmiş, ağırlığı P olan dar Gauss karışımının ln yoğunluğu."""
    m = np.arange(4) + merkez_kaydir
    z = (y[:, None] - m[None, :]) / s
    bilesen = np.log(P)[None, :] - 0.5 * z ** 2 - np.log(s * math.sqrt(2 * math.pi))
    return np.logaddexp.reduce(bilesen, axis=1)


for s in [0.1, 0.01, 0.001]:
    ham = karisim_lnp(x.astype(float), 0.0, s).mean()
    print(f"bozmasız: sigma = {s:<6} ortalama ln p(x) = {ham:9.4f}  (s -> 0 iken sınırsız büyür)")
u = rng.random(x.size)
y = x + u
for s in [0.3, 0.1, 0.01]:
    lp = karisim_lnp(y, 0.5, s).mean()
    # P_model(x) = integral_0^1 p(x+u) du: hücre içi olasılık (sayısal integral, 2001 nokta)
    ug = np.linspace(0, 1, 2001)
    hucre = np.array([np.trapezoid(np.exp(karisim_lnp(k + ug, 0.5, s)), ug) for k in range(4)])
    sinir = np.sum(P * np.log(hucre))
    print(f"bozmalı:  sigma = {s:<6} E ln p(x+u) = {lp:9.4f} <= sum P ln P_model = {sinir:.4f} ? {lp <= sinir + 1e-9}")
hist = np.log(P[x]).mean()
print(f"bozmalı:  basamak (histogram) yoğunluk p(y) = P(floor y): E ln p = {hist:.4f} (sınır -H(P), eşit)")

# ---------------------------------------------------------------- 3. FID fonksiyonu
print("\n=== 3. FID fonksiyonu ===")
rng = np.random.default_rng(1)
d = 64
W1, W2 = rng.normal(size=(d, d)), rng.normal(size=(d, d))
S1, S2 = W1 @ W1.T / d, W2 @ W2.T / d
mu1, mu2 = rng.normal(size=d), rng.normal(size=d)
f, sanal = fid_hesapla(mu1, S1, mu2, S2)
f_sim = (mu1 - mu2) @ (mu1 - mu2) + np.trace(S1 + S2) - 2 * iz_kok_simetrik(S1, S2)
print(f"d=64: FID (sqrtm) = {f:.10f}, FID (simetrik özayrışım) = {f_sim:.10f}, fark = {abs(f - f_sim):.1e}")
print(f"sqrtm sanal kısmı en büyük |Im| = {sanal:.1e}")
ozd = np.linalg.eigvals(S1 @ S2)
print(f"S1 S2 simetrik mi? {np.allclose(S1 @ S2, (S1 @ S2).T)}; özdeğerlerin en büyük |Im| = "
      f"{np.max(np.abs(ozd.imag)):.1e}, en küçük Re = {ozd.real.min():.4f} (>= 0)")
print(f"FID(P, P) = {fid_hesapla(mu1, S1, mu1, S1)[0]:.1e}")

# en iyi eşleşme: tr(S1^(1/2) K S2^(1/2)) en büyük değeri, ||K||_2 <= 1
l1, Q1 = np.linalg.eigh(S1)
l2, Q2 = np.linalg.eigh(S2)
A1 = (Q1 * np.sqrt(l1)) @ Q1.T
A2 = (Q2 * np.sqrt(l2)) @ Q2.T
M = A2 @ A1
U, sv, Vt = np.linalg.svd(M)
K_en_iyi = Vt.T @ U.T
en_iyi = np.trace(A1 @ K_en_iyi @ A2)
rastgele = []
for _ in range(2000):
    Kr = K_en_iyi + rng.uniform(0.001, 1.0) * rng.normal(size=(d, d)) / math.sqrt(d)  # en iyinin yakını
    Kr = Kr / max(1.0, np.linalg.norm(Kr, 2))                                         # ||K||_2 <= 1 yap
    rastgele.append(np.trace(A1 @ Kr @ A2))
print(f"tr(C) için üst sınır ||S2^(1/2) S1^(1/2)||_* = {sv.sum():.6f}; K = V U^T ile tr(C) = {en_iyi:.6f}; "
      f"tr((S1 S2)^(1/2)) = {iz_kok_simetrik(S1, S2):.6f}")
print(f"2000 rastgele daralma (||K||<=1) içinde en büyük tr(C) = {max(rastgele):.6f} < sınır ? {max(rastgele) < sv.sum()}")

# 1B: W2^2 sıralı eşleşmeyle (1B'de en iyi eşleşme sıralamadır)
n = 400_000
a = np.sort(rng.normal(1.0, 2.0, n))
b = np.sort(rng.normal(3.0, 0.5, n))
w2_ornek = np.mean((a - b) ** 2)
f1d = fid_hesapla(np.array([1.0]), np.array([[4.0]]), np.array([3.0]), np.array([[0.25]]))[0]
print(f"1B: sıralı eşleşme W2^2 = {w2_ornek:.4f}, kapalı biçim (1-3)^2 + (2-0.5)^2 = {f1d:.4f}")
bagimsiz = np.mean((a - rng.permutation(b)) ** 2)
print(f"1B: bağımsız eşleşme E(X-Y)^2 = {bagimsiz:.4f} (= 4 + 4 + 0.25 = 8.25, en iyi değil)")

# ---------------------------------------------------------------- 4. yanlılık (Gauss)
print("\n=== 4. Ortalama teriminin yanlılığı (Gauss, d=16) ===")
rng = np.random.default_rng(2)
d = 16
W = rng.normal(size=(d, d))
S = W @ W.T / d
L = np.linalg.cholesky(S)
for N in [100, 1000]:
    ort, fids = [], []
    for _ in range(500):
        X1 = rng.normal(size=(N, d)) @ L.T
        X2 = rng.normal(size=(N, d)) @ L.T
        m1, C1 = istatistik(X1)
        m2, C2 = istatistik(X2)
        ort.append(np.sum((m1 - m2) ** 2))
        fids.append(fid_hesapla(m1, C1, m2, C2)[0])
    print(f"N={N:5d}: ölçülen E||m1-m2||^2 = {np.mean(ort):.5f}, kuram 2 tr(S)/N = {2 * np.trace(S) / N:.5f}; "
          f"ortalama FID = {np.mean(fids):.5f} (gerçek değer 0)")

# ---------------------------------------------------------------- 5. MNIST sınıflandırıcısı
print("\n=== 5. MNIST sınıflandırıcısı ===")
torch.manual_seed(0)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
egitim = torchvision.datasets.MNIST(VERI, train=True, download=True)
test = torchvision.datasets.MNIST(VERI, train=False, download=True)
Xe = (egitim.data.float() / 255.0).unsqueeze(1)           # 60000 x 1 x 28 x 28, [0, 1]
ye = egitim.targets.clone()
Xt = (test.data.float() / 255.0).unsqueeze(1)
yt = test.targets.clone()


class Siniflandirici(nn.Module):
    """İki evrişim + iki tam bağlı katman. oznitelik(): 128 boyutlu sondan bir önceki katman."""
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(1, 32, 3, padding=1)
        self.c2 = nn.Conv2d(32, 64, 3, padding=1)
        self.f1 = nn.Linear(64 * 7 * 7, 128)
        self.f2 = nn.Linear(128, 10)

    def oznitelik(self, x):
        x = F.max_pool2d(F.relu(self.c1(x)), 2)            # 32 x 14 x 14
        x = F.max_pool2d(F.relu(self.c2(x)), 2)            # 64 x 7 x 7
        return F.relu(self.f1(x.flatten(1)))               # 128

    def forward(self, x):
        return self.f2(self.oznitelik(x))


@torch.no_grad()
def toplu(model, X, fonk, B=2000):
    model.eval()
    return torch.cat([fonk(model, X[i:i + B].to(CIHAZ)).double().cpu() for i in range(0, len(X), B)])


def oz(model, x):
    return model.oznitelik(x)


def olasilik(model, x):
    return F.softmax(model(x), dim=1)


t0 = time.time()
model = Siniflandirici().to(CIHAZ)
rastgele_model = Siniflandirici().to(CIHAZ)               # eğitilmemiş kopya (7. bölüm)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
g = torch.Generator().manual_seed(0)
for epoch in range(3):
    model.train()
    sira = torch.randperm(len(Xe), generator=g)
    for i in range(0, len(Xe), 128):
        j = sira[i:i + 128]
        kayip = F.cross_entropy(model(Xe[j].to(CIHAZ)), ye[j].to(CIHAZ))
        opt.zero_grad()
        kayip.backward()
        opt.step()
    dogruluk = (toplu(model, Xt, olasilik).argmax(1) == yt).double().mean().item()
    print(f"epoch {epoch + 1}: son batch kaybı {kayip.item():.4f}, test doğruluğu {dogruluk:.4f}")
print(f"test doğruluğu >= 0.98 ? {dogruluk >= 0.98}  (eğitim süresi {time.time() - t0:.1f} s, cihaz {CIHAZ})")

Fe = toplu(model, Xe, oz)                                  # 60000 x 128
Ft = toplu(model, Xt, oz)
mu_ref, S_ref = istatistik(Fe.numpy())
torch.save({"durum": model.state_dict(), "mu_egitim": mu_ref, "sigma_egitim": S_ref,
            "aciklama": "Ders 0001 MNIST sınıflandırıcısı; oznitelik() 128 boyut; girdi [0,1], 1x28x28"},
           CIKTI / "0001_mnist_siniflandirici.pt")
print(f"öznitelik boyutu {Fe.shape[1]}, sıfır olan öznitelik oranı {(Fe == 0).double().mean().item():.3f}; "
      f"kayıt: 0001_mnist_siniflandirici.pt")

# ---------------------------------------------------------------- 6. MNIST FID ve yanlılık
print("\n=== 6. MNIST FID: aynı dağılım ve örnek sayısı ===")
g = torch.Generator().manual_seed(1)
sira = torch.randperm(60000, generator=g)
A, B = Fe[sira[:10000]].numpy(), Fe[sira[10000:20000]].numpy()
fid_ayni, sanal = fid_hesapla(*istatistik(A), *istatistik(B))
print(f"eğitim kümesinin iki ayrık yarısı (10 bin + 10 bin): FID = {fid_ayni:.4f}  (|Im| {sanal:.1e})")
fid_test = fid_hesapla(*istatistik(Ft.numpy()), mu_ref, S_ref)[0]
print(f"test 10 bin <-> eğitim 60 bin: FID = {fid_test:.4f}")

mu30, S30 = istatistik(Fe[sira[:30000]].numpy())           # referans: 30 bin eğitim görüntüsü
havuz = Fe[sira[30000:]].numpy()                           # örnekler: kalan 30 bin (referanstan ayrık)
Ns = [250, 500, 1000, 2000, 5000, 10000, 20000]
tablo = []
rng = np.random.default_rng(3)
for N in Ns:
    vals = [fid_hesapla(*istatistik(havuz[rng.choice(len(havuz), N, replace=False)]), mu30, S30)[0]
            for _ in range(5)]
    tablo.append((N, np.mean(vals), np.std(vals)))
    print(f"N = {N:6d}: FID ort = {np.mean(vals):8.4f}  std = {np.std(vals):.4f}")
Nv = np.array([t[0] for t in tablo], float)
Fv = np.array([t[1] for t in tablo])
u = Nv >= 1000                                             # küçük N'de 1/N^2 terimleri de etkili
kats = np.linalg.lstsq(np.stack([np.ones_like(Nv[u]), 1 / Nv[u]], 1), Fv[u], rcond=None)[0]
print(f"doğrusal uydurma (N >= 1000) FID_N = a + b/N: a = {kats[0]:.4f}, b = {kats[1]:.1f}; "
      f"N=10000'de yanlılık payı b/N = {kats[1] / 1e4:.4f}")
print(f"kuram: ortalama teriminin payı tr(S)(1/N + 1/30000), tr(S) = {np.trace(S30):.2f} -> N=10000'de "
      f"{np.trace(S30) * (1 / 1e4 + 1 / 3e4):.4f}")
print(f"N=250 FID / N=10000 FID = {tablo[0][1] / tablo[5][1]:.1f}")

fig, ax = plt.subplots(figsize=(6.4, 3.8))
ax.errorbar(Nv, Fv, yerr=[t[2] for t in tablo], fmt="o", color="#1f5fbf", capsize=3,
            label="ölçülen (5 tekrar, ort. ± std)")
nn_ = np.geomspace(200, 25000, 200)
ax.plot(nn_, kats[0] + kats[1] / nn_, "--", color="#c2571a", label=f"uydurma {kats[0]:.2f} + {kats[1]:.0f}/N")
ax.axvline(10000, color="#5c6570", lw=0.8, ls=":")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("üretilen örnek sayısı N")
ax.set_ylabel("FID (aynı dağılım)")
ax.set_title("Aynı dağılımda FID örnek sayısıyla düşer")
ax.legend()
fig.tight_layout()
fig.savefig(CIKTI / "0001_fid_orneksayisi.png", dpi=130)
plt.close(fig)

# ---------------------------------------------------------------- 7. bozulmalar ve çıkarıcılar
print("\n=== 7. Bozulmalar: FID, IS, kesinlik, geri çağırma (N = 5000) ===")
N = 5000
g = torch.Generator().manual_seed(4)
gercek_idx = sira[20000:20000 + N]                         # kesinlik/geri çağırma için gerçek küme
ti = torch.randperm(10000, generator=g)[:N]
temiz = Xt[ti]
gurultu = (temiz + 0.3 * torch.randn(temiz.shape, generator=g)).clamp(0, 1)
bulanik = torchvision.transforms.functional.gaussian_blur(temiz, kernel_size=7, sigma=1.5)
yari = Xt[yt < 5][:N]                                      # yalnız 0-4 rakamları (mod düşmesi)
ezber = Xe[sira[30000:30000 + N]]                          # eğitim görüntülerinin kopyası
kumeler = {"temiz test": temiz, "gürültü 0.3": gurultu, "bulanık": bulanik,
           "yalnız 0-4": yari, "ezber kopya": ezber}

cikaricilar = {
    "eğitilmiş CNN": lambda X: toplu(model, X, oz).numpy(),
    "rastgele CNN": lambda X: toplu(rastgele_model, X, oz).numpy(),
    "piksel": lambda X: X.flatten(1).double().numpy(),
}
ref = {ad: istatistik(f(Xe[sira[20000:40000]])) for ad, f in cikaricilar.items()}   # 20 bin gerçek
Fr = torch.as_tensor(toplu(model, Xe[gercek_idx], oz)).to(CIHAZ)
sonuc = {}
print(f"{'küme':<13}{'FID':>9}{'IS':>8}{'kesinlik':>10}{'geri ç.':>9}{'FD rastgele':>13}{'FD piksel':>11}")
for ad, X in kumeler.items():
    fids = {c: fid_hesapla(*istatistik(f(X)), *ref[c]) for c, f in cikaricilar.items()}
    is_k = inception_skoru(toplu(model, X, olasilik))[0]
    kes, geri = kesinlik_geri_cagirma(Fr, torch.as_tensor(toplu(model, X, oz)).to(CIHAZ), k=3)
    sonuc[ad] = (fids, is_k, kes, geri)
    print(f"{ad:<13}{fids['eğitilmiş CNN'][0]:9.3f}{is_k:8.3f}{kes:10.3f}{geri:9.3f}"
          f"{fids['rastgele CNN'][0]:13.3f}{fids['piksel'][0]:11.3f}")
print("en büyük |Im| (sqrtm):", {c: f"{max(sonuc[a][0][c][1] for a in kumeler):.1e}" for c in cikaricilar})
for c in cikaricilar:
    sirali = sorted(kumeler, key=lambda a: sonuc[a][0][c][0])
    print(f"sıralama ({c}): " + " < ".join(sirali))
is_temiz = sonuc["temiz test"][1]
print(f"IS yalnız 0-4 / IS temiz = {sonuc['yalnız 0-4'][1] / is_temiz:.3f} (beklenen ~0.5); "
      f"IS ezber kopya >= IS temiz ? {sonuc['ezber kopya'][1] >= is_temiz} (IS kopyayı cezalandırmaz)")
kes0, ger0 = sonuc["temiz test"][2], sonuc["yalnız 0-4"][3]
print(f"yalnız 0-4: kesinlik {sonuc['yalnız 0-4'][2]:.3f} >= temiz kesinlik - 0.02 = {kes0 - 0.02:.3f} "
      f"ve geri çağırma {ger0:.3f} <= 0.6 ? {sonuc['yalnız 0-4'][2] >= kes0 - 0.02 and ger0 <= 0.6}")
print(f"piksel kovaryansında hiç değişmeyen piksel sayısı: {int((Xe.flatten(1).std(0) == 0).sum())} / 784 "
      f"(kovaryans tekil)")
print(f"sqrtm 'tekil matris' uyarısı: {len(SQRTM_UYARI)} kez, boyutlar {sorted(set(SQRTM_UYARI))}")

# ---------------------------------------------------------------- 8. ezberleme denetimi
print("\n=== 8. Ezberleme denetimi: eğitim kümesinde en yakın komşu (piksel L2) ===")
g = torch.Generator().manual_seed(5)
kopya_idx = torch.randperm(60000, generator=g)[:100]
uretim = torch.cat([Xt[ti[:4900]], Xe[kopya_idx]])          # 4900 yeni + 100 eğitim kopyası
etiket_kopya = torch.cat([torch.zeros(4900, dtype=torch.bool), torch.ones(100, dtype=torch.bool)])
Ue = uretim.flatten(1).to(CIHAZ)
Ee = Xe.flatten(1).to(CIHAZ)
d1, d2, en_yakin = [], [], []
for i in range(0, len(Ue), 500):
    dd = torch.cdist(Ue[i:i + 500], Ee)                     # 500 x 60000
    v, j = dd.topk(2, dim=1, largest=False)
    d1.append(v[:, 0].cpu()); d2.append(v[:, 1].cpu()); en_yakin.append(j[:, 0].cpu())
d1, d2, en_yakin = torch.cat(d1), torch.cat(d2), torch.cat(en_yakin)
oran = d1 / d2
isaret = oran < 1 / 3                                       # d1, ikinci komşunun üçte birinden küçük
print(f"yeni örnekler: d1 medyan {d1[~etiket_kopya].median():.3f}, en küçük {d1[~etiket_kopya].min():.3f}; "
      f"kopyalar: d1 en büyük {d1[etiket_kopya].max():.2e}")
print(f"kural d1/d2 < 1/3: yakalanan kopya {int((isaret & etiket_kopya).sum())}/100, "
      f"yanlış alarm {int((isaret & ~etiket_kopya).sum())}/4900")
f_karisik = fid_hesapla(*istatistik(toplu(model, uretim, oz).numpy()), mu_ref, S_ref)[0]
f_yeni = fid_hesapla(*istatistik(toplu(model, Xt[ti[:5000]], oz).numpy()), mu_ref, S_ref)[0]
print(f"FID (100 kopyalı küme) = {f_karisik:.3f}, FID (5000 yeni) = {f_yeni:.3f}: FID kopyayı görmez")

sec = torch.cat([torch.argsort(oran)[:4], torch.argsort(oran)[2500:2502]])
fig, axs = plt.subplots(2, 6, figsize=(7.2, 2.9))
for s, k in enumerate(sec.tolist()):
    axs[0, s].imshow(uretim[k, 0], cmap="gray")
    axs[0, s].set_title(f"d1/d2={oran[k]:.2f}", fontsize=8)
    axs[1, s].imshow(Xe[en_yakin[k], 0], cmap="gray")
    axs[1, s].set_title(f"d1={d1[k]:.2f}", fontsize=8)
for a in axs.ravel():
    a.axis("off")
axs[0, 0].text(-12, 14, "örnek", rotation=90, va="center", fontsize=9)
axs[1, 0].text(-12, 14, "en yakın\neğitim", rotation=90, va="center", fontsize=9)
fig.tight_layout()
fig.savefig(CIKTI / "0001_ezberleme.png", dpi=130)
plt.close(fig)
print("\nPNG: 0001_fid_orneksayisi.png 0001_ezberleme.png")
```

```
=== 1. Elle örnekler ===
bit/boyut: -ln p = 2000.0 nat, D = 784, D ln 2 = 543.4274 -> bpd = 3.6803
[0,1] ölçeğinde ln p = 2350.0 -> bpd = -4.3244; [0,256] ölçeğinde ln p = -1997.4191 -> bpd = 3.6756 (fark 8.0000)
IS örneği: p(y) = [0.475 0.475 0.05 ] KL = [0.462607 0.462607] IS = 1.588210
IS mod çökmesi (iki görüntü aynı sınıf) = 1.000000; IS ideal (3 sınıf, kesin) = 3.000000
FID örnek A (köşegen): 7.000000  (elle 7)  sanal kısım 0.0e+00
FID örnek B (köşegen değil): 1.535898  (elle 5 - 2*sqrt(3) = 1.535898)
1B kesinlik/geri çağırma (k=1): kesinlik = 1.00, geri çağırma = 0.50

=== 2. Nicemleme bozma ===
-H(P) = sum P ln P = -1.2799 nat (ayrık modelin en iyi ortalama ln P'si)
bozmasız: sigma = 0.1    ortalama ln p(x) =    0.1027  (s -> 0 iken sınırsız büyür)
bozmasız: sigma = 0.01   ortalama ln p(x) =    2.4053  (s -> 0 iken sınırsız büyür)
bozmasız: sigma = 0.001  ortalama ln p(x) =    4.7079  (s -> 0 iken sınırsız büyür)
bozmalı:  sigma = 0.3    E ln p(x+u) =   -1.3489 <= sum P ln P_model = -1.3045 ? True
bozmalı:  sigma = 0.1    E ln p(x+u) =   -4.0354 <= sum P ln P_model = -1.2799 ? True
bozmalı:  sigma = 0.01   E ln p(x+u) = -412.6014 <= sum P ln P_model = -1.2799 ? True
bozmalı:  basamak (histogram) yoğunluk p(y) = P(floor y): E ln p = -1.2809 (sınır -H(P), eşit)

=== 3. FID fonksiyonu ===
d=64: FID (sqrtm) = 144.8299858969, FID (simetrik özayrışım) = 144.8299858969, fark = 5.4e-13
sqrtm sanal kısmı en büyük |Im| = 0.0e+00
S1 S2 simetrik mi? False; özdeğerlerin en büyük |Im| = 0.0e+00, en küçük Re = 0.0000 (>= 0)
FID(P, P) = 4.0e-13
tr(C) için üst sınır ||S2^(1/2) S1^(1/2)||_* = 47.309255; K = V U^T ile tr(C) = 47.309255; tr((S1 S2)^(1/2)) = 47.309255
2000 rastgele daralma (||K||<=1) içinde en büyük tr(C) = 47.235961 < sınır ? True
1B: sıralı eşleşme W2^2 = 6.2262, kapalı biçim (1-3)^2 + (2-0.5)^2 = 6.2500
1B: bağımsız eşleşme E(X-Y)^2 = 8.2220 (= 4 + 4 + 0.25 = 8.25, en iyi değil)

=== 4. Ortalama teriminin yanlılığı (Gauss, d=16) ===
N=  100: ölçülen E||m1-m2||^2 = 0.31557, kuram 2 tr(S)/N = 0.31995; ortalama FID = 1.23130 (gerçek değer 0)
N= 1000: ölçülen E||m1-m2||^2 = 0.03207, kuram 2 tr(S)/N = 0.03200; ortalama FID = 0.12255 (gerçek değer 0)

=== 5. MNIST sınıflandırıcısı ===
epoch 1: son batch kaybı 0.0752, test doğruluğu 0.9808
epoch 2: son batch kaybı 0.0602, test doğruluğu 0.9819
epoch 3: son batch kaybı 0.1512, test doğruluğu 0.9866
test doğruluğu >= 0.98 ? True  (eğitim süresi 4.4 s, cihaz cuda)
öznitelik boyutu 128, sıfır olan öznitelik oranı 0.565; kayıt: 0001_mnist_siniflandirici.pt

=== 6. MNIST FID: aynı dağılım ve örnek sayısı ===
eğitim kümesinin iki ayrık yarısı (10 bin + 10 bin): FID = 1.0783  (|Im| 0.0e+00)
test 10 bin <-> eğitim 60 bin: FID = 1.3396
N =    250: FID ort =  19.9203  std = 2.7997
N =    500: FID ort =   8.9840  std = 0.9545
N =   1000: FID ort =   4.1783  std = 0.4761
N =   2000: FID ort =   1.9522  std = 0.2013
N =   5000: FID ort =   1.0437  std = 0.2165
N =  10000: FID ort =   0.6413  std = 0.1253
N =  20000: FID ort =   0.2908  std = 0.0316
doğrusal uydurma (N >= 1000) FID_N = a + b/N: a = 0.1589, b = 3952.3; N=10000'de yanlılık payı b/N = 0.3952
kuram: ortalama teriminin payı tr(S)(1/N + 1/30000), tr(S) = 968.39 -> N=10000'de 0.1291
N=250 FID / N=10000 FID = 31.1

=== 7. Bozulmalar: FID, IS, kesinlik, geri çağırma (N = 5000) ===
küme               FID      IS  kesinlik  geri ç.  FD rastgele  FD piksel
temiz test       2.185   9.618     0.895    0.876        0.000      0.534
gürültü 0.3    163.127   8.420     0.767    0.063        0.019     22.911
bulanık        673.753   6.329     0.704    0.000        0.038     19.605
yalnız 0-4     216.860   5.096     0.895    0.478        0.002      4.476
ezber kopya      0.611   9.632     0.902    0.891        0.000      0.236
en büyük |Im| (sqrtm): {'eğitilmiş CNN': '0.0e+00', 'rastgele CNN': '0.0e+00', 'piksel': '0.0e+00'}
sıralama (eğitilmiş CNN): ezber kopya < temiz test < gürültü 0.3 < yalnız 0-4 < bulanık
sıralama (rastgele CNN): ezber kopya < temiz test < yalnız 0-4 < gürültü 0.3 < bulanık
sıralama (piksel): ezber kopya < temiz test < yalnız 0-4 < bulanık < gürültü 0.3
IS yalnız 0-4 / IS temiz = 0.530 (beklenen ~0.5); IS ezber kopya >= IS temiz ? True (IS kopyayı cezalandırmaz)
yalnız 0-4: kesinlik 0.895 >= temiz kesinlik - 0.02 = 0.875 ve geri çağırma 0.478 <= 0.6 ? True
piksel kovaryansında hiç değişmeyen piksel sayısı: 67 / 784 (kovaryans tekil)
sqrtm 'tekil matris' uyarısı: 52 kez, boyutlar [128, 784]

=== 8. Ezberleme denetimi: eğitim kümesinde en yakın komşu (piksel L2) ===
yeni örnekler: d1 medyan 4.340, en küçük 0.980; kopyalar: d1 en büyük 1.91e-02
kural d1/d2 < 1/3: yakalanan kopya 100/100, yanlış alarm 0/4900
FID (100 kopyalı küme) = 2.049, FID (5000 yeni) = 2.080: FID kopyayı görmez

PNG: 0001_fid_orneksayisi.png 0001_ezberleme.png
```

**Çıktıyı oku.**

- **1. bölüm:** elle bulunan bütün sayılar tutar: bpd 3,6803 ve 3,6756 (fark tam 8); IS 1,588210, mod çökmesinde 1, idealde 3; FID 7 ve 1,535898; kesinlik 1, geri çağırma 0,5.
- **2. bölüm:** bozmasız veride *σ* her 10 kat küçüldüğünde ortalama ln *p* yaklaşık 2,30 = ln 10 artar (0,10 → 2,41 → 4,71); sınır yoktur. Bozmalı veride üç *σ* için de `𝔼 ln p(x + u) ≤ Σ P ln P_(model)` sağlanır. Dar tepe artık cezalandırılır: *σ* = 0,01'de −412,6. Basamaklı yoğunluk −1,2809 verir; bu, −*H*(*P*) = −1,2799'un 100 bin örnekteki kestirimidir (fark örnekleme gürültüsü).
- **3. bölüm:** sqrtm yolu ve simetrik yol 5×10⁻¹³ farkla aynı. Σ₁Σ₂ simetrik değildir ama özdeğerlerinin sanal kısmı 0'dır (Adım 6). Adım 5'in sınırı `‖A‖* = 47,309255` (çıktıdaki `tr(C)`, Bölüm 5'teki tr Γ'dır), *K* = *VU*ᵀ ile birebir ulaşılır ve `tr(Σ_1 Σ_2)^(1/2)`'ye eşittir. En iyi *K*'nin çevresindeki 2000 rastgele daralmanın hiçbiri sınırı aşmaz (en büyük 47,236). 1B'de sıralı eşleşme 6,2262 verir, formül 6,25 (fark 400 bin örnekteki kestirim hatası); bağımsız eşleşme 8,22 ile daha pahalıdır.
- **4. bölüm:** ölçülen 𝔼‖*μ̂*₁ − *μ̂*₂‖² kuramla tutar (0,3156 / 0,3200 ve 0,03207 / 0,03200). Gerçek FID 0 iken ortalama FID *N* = 100'de 1,23, *N* = 1000'de 0,123: yaklaşık 1/*N* ile söner. Toplam yanlılığın yalnız dörtte biri ortalama teriminden gelir; geri kalanı iz teriminden.
- **5. bölüm:** test doğruluğu 0,9866 (eşik 0,98). 128 özniteliğin ortalama %56,5'i sıfırdır (ReLU); bazı birimler hiç açılmaz. Bu yüzden 128 boyutlu kovaryans da tekildir ve sqrtm uyarı verir (7. bölüm: 52 uyarı, 128 ve 784 boyutta). Sanal kısım yine de 0 çıkar; sonuç sonludur.
- **6. bölüm:** aynı dağılımdan iki 10 binlik küme FID = 1,08 verir; gerçek değer 0'dır, gördüğümüz yanlılıktır. Test ↔ eğitim 1,34'tür. Yanlılık eğrisi (Şekil 4) *N* = 250'de 19,9'dan *N* = 20 000'de 0,29'a iner; *N* = 250 ile *N* = 10 000 arasında oran 31. Uydurma *a* = 0,16, *b* ≈ 3950: *N* = 10 000'de yanlılık yaklaşık 0,40. Ortalama teriminin kesin payı yalnız 0,13'tür. Sonuç: bu çıkarıcıyla MNIST'te 0,5 civarındaki FID farkları 10 bin örnekte bile yanlılık ve gürültü düzeyindedir; Ders 0015 projesi üç tohumun ortalama ve standart sapmasını bu yüzden ister.
- **7. bölüm:**  *Eğitilmiş CNN FID'i* beklenen sırayı verir: ezber kopya (0,61) < temiz (2,19) < gürültü (163) < yalnız 0-4 (217) < bulanık (674). Ezber kopyanın 0,61'i kısmen düzenekten gelir: bu küme FID referansının içindedir (Bölüm 10). *IS* yalnız 0-4 kümesinde yarıya iner (9,62 → 5,10, oran 0,53): sınıflar arası çeşitliliği görür. Ama ezber kopya temiz testten bile yüksek IS alır (9,632 ≥ 9,618): IS kopyayı cezalandırmaz (zayıflık 1). *Kesinlik/geri çağırma* FID'in birleştirdiğini ayırır. Yalnız 0-4: kesinlik 0,895 (temiz kümeyle aynı), geri çağırma 0,478 (yarı). Gürültü: geri çağırma 0,063'e çöker, kesinlik 0,767'ye düşer. Bulanık: geri çağırma 0. Temiz kümede bile kesinlik 0,895'tir, 1 değil: *k* = 3 kürelerinin yüzeyi tam örtmemesinden gelir. Bu yüzden eşik mutlak değil, temiz kümeye göredir (0,895 ≥ 0,875). *Çıkarıcı seçimi* sıralamayı değiştirir. Eğitilmiş CNN gürültüyü mod düşmesinden iyi sayar; rastgele CNN ve piksel FD'si tersini söyler. Piksel FD'si gürültüyü en kötü küme sayar, eğitilmiş CNN bulanıklığı. Sayıların ölçeği de bambaşkadır (rastgele CNN'de 0,000-0,038). Hangi çıkarıcının "doğru" olduğu sorusu, hangi farkları önemsediğimiz sorusudur. Pikselde 784 pikselin 67'si 60 bin görüntünün hepsinde sabittir (kenarlar): kovaryans kesin tekildir.
- **8. bölüm:** kopyaların *d*₁ değeri en çok 0,019'dur (float yuvarlaması; birebir kopya); yeni örneklerde en küçük *d*₁ 0,98, medyan 4,34. Kural *d*₁/*d*₂ < 1/3 100 kopyanın hepsini yakalar, 4900 yeni örnekte yanlış alarm vermez. FID ise iki kümeyi ayırmaz (2,049 ve 2,080; fark yanlılık düzeyinin altında). Şekil 5'te ilk dört sütun yakalanan kopyalardır; son iki sütun sıradan iki örnektir: en yakın eğitim görüntüsü benzer ama aynı değildir.

![Aynı dağılımda FID'in örnek sayısıyla düşüşü, log-log eksen](gorsel/k1-sek-04.png)

*Şekil 4. Aynı dağılımdan (MNIST eğitim kümesinin iki ayrık yarısı) hesaplanan FID, örnek sayısı *N*'ye karşı; her nokta 5 tekrarın ortalaması, çubuklar standart sapma. Gerçek değer 0'dır; görünen değer tamamen yanlılıktır. Kesikli eğri *N* ≥ 1000 noktalarına uydurulan *a* + *b*/*N*'dir. Dikey noktalı çizgi *N* = 10 000.*

![Üretilen örnekler ve en yakın eğitim görüntüleri](gorsel/k1-sek-05.png)

*Şekil 5. Ezberleme denetimi. Üst satır: örnek; alt satır: piksel uzayında en yakın eğitim görüntüsü. İlk dört sütunda *d*₁/*d*₂ ≈ 0: örnek bir eğitim görüntüsünün kopyasıdır. Son iki sütun *d*₁/*d*₂ ≈ 0,96 olan sıradan örneklerdir; en yakın komşu ikinci komşudan pek farklı değildir.*

### Sık yapılan hatalar

**Hata 1: farklı örnek sayısında FID karşılaştırmak.** Belirti: 1000 örnekle ölçülen yeni model, 50 bin örnekle ölçülen eski modelden "kötü" çıkar. Neden: FID yaklaşık *b*/*N* kadar yukarı yanlıdır (Bölüm 6); kodun 6. bölümünde aynı dağılımda bile *N* = 250'de FID, *N* = 10 000'dekinin yaklaşık 30 katıdır. Düzeltme: her modeli aynı *N* ile ölç, *N*'yi FID'in yanına yaz.

**Hata 2: farklı öznitelik çıkarıcı ya da ön işlemeyle hesaplanan sayıları yan yana koymak.** Belirti: makaledeki FID ile kendi FID'in tutmaz. Neden: Inception sürümü, yeniden boyutlandırma yöntemi ve referans istatistikleri sayıyı değiştirir; MNIST sınıflandırıcısıyla hesaplanan FID ise başka bir ölçektir. Düzeltme: aynı uygulamayı ve aynı referans istatistiğini kullan; bu aşamada yalnız `0001_mnist_siniflandirici.pt` ile hesapla.

**Hata 3: sqrtm'in karmaşık sonucunu sessizce atmak ya da NaN'a takılmak.** Belirti: FID karmaşık sayı, NaN ya da negatif çıkar. Neden: Σ₁Σ₂ simetrik değildir; tekile yakın kovaryansta sanal kısım büyür. Düzeltme: gerçek kısmı al, en büyük |Im|'yi raporla; büyükse *N*'yi artır ya da köşegene 10⁻⁶ ekle. Pikseller gibi sabit boyutlu (hep 0 olan kenar pikselleri) özniteliklerde kovaryans kesin tekildir.

**Hata 4: bpd'yi nicemleme bozmasız ya da yanlış ölçekte raporlamak.** Belirti: bpd negatif ya da inanılmaz küçük çıkar. Neden: sürekli yoğunluk ayrık veride sınırsızdır; [0, 1] ölçeğinde *D* ln 256 düzeltmesi unutulmuştur. Düzeltme: *y* = *x* + *u* ile eğit ve değerlendir; bpd'ye 8 ekle (ya da *c* = *D* ln 256 nat).

**Hata 5: düşük FID'i "model ezberlemiyor" kanıtı saymak.** Belirti: FID ve kesinlik mükemmel, ama örnekler eğitim görüntülerinin aynısıdır. Neden: bu ölçütler gerçek dağılıma yakınlığı ödüllendirir; kopya en yakın örnektir. Düzeltme: en yakın eğitim komşusu denetimini (*d*₁/*d*₂) her raporda yap ve en yakın çiftleri göster.

**Hata 6: IS'i ImageNet dışı veride ya da tek başına kullanmak.** Belirti: yüz veri kümesinde IS anlamsız biçimde düşük ya da yüksek çıkar; mod çökmüş bir model yüksek IS alır. Neden: IS sınıflandırıcının sınıflarına ve sınıflar arası çeşitliliğe bakar, gerçek veriye bakmaz. Düzeltme: IS'i yalnız uygun sınıflandırıcıyla ve FID ile birlikte raporla.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** 32×32 RGB görüntüde (*D* = 3072) ortalama NLL 6000 nat. bpd yaklaşık kaçtır?

a) 1,95 (6000/3072)

b) 2,82 (6000/(3072 ln 2))

c) 4,03 (6000/(1024·ln 2·2,1))

d) 8,00 (her zaman 8 bit)

**Soru 2.** 10 sınıflı bir sınıflandırıcıyla ölçülen IS hangi aralıktadır ve en büyük değer ne zaman çıkar?

a) [0, 1]; her görüntü düzgün dağılım alınca

b) [0, ln 10]; sınıflar eşit sıklıkta üretilince

c) [1, ∞); örnek sayısı arttıkça büyür

d) [1, 10]; her görüntü tek sınıfa kesin, sınıflar eşit sıklıkta

**Soru 3.** 1B iki Gauss: 𝒩(0, 3²) ve 𝒩(2, 1²). FID formülü kaç verir?

a) 8

b) 12

c) 14

d) 6

**Soru 4.** Aynı dağılımdan iki küme, her biri *N* örnek, öznitelik kovaryansının izi 200. Ortalama teriminin 𝔼‖*μ̂*₁ − *μ̂*₂‖² beklenen değeri *N* = 1000'de nedir?

a) 0, çünkü iki dağılım aynıdır

b) 0,2

c) 0,4

d) 200

**Soru 5.** Bir model yalnız 0-4 rakamlarını kusursuz çiziyor. *k*-NN kesinlik ve geri çağırma için en olası sonuç hangisidir?

a) Kesinlik düşük, geri çağırma yüksek

b) Kesinlik yüksek, geri çağırma düşük (yaklaşık yarı)

c) İkisi de yaklaşık 0,5

d) İkisi de 1, çünkü örnekler kusursuz

### Kendin yap

1. **Kaynağa bakmadan FID yaz.** `fid_hesapla(mu1, S1, mu2, S2)` fonksiyonunu iki yoldan yaz: (a) `sqrtm(S1 @ S2)`, (b) yalnız `eigh` ile `tr(Σ_1^(1/2) Σ_2 Σ_1^(1/2))^(1/2)`. Elle örnek 3 ve 4'ün 7 ve 1,535898 verdiğini, rastgele 64 boyutlu kovaryanslarda iki yolun 10⁻⁸ içinde aynı olduğunu göster. **Cevap:**  Kodun ölçütler kısmındaki `fid_hesapla` ve `iz_kok_simetrik` fonksiyonları. (b)'de: `l, Q = eigh(S1)`; `A = (Q * sqrt(l)) @ Q.T` `= Σ_1^(1/2)`; `m = eigvalsh(A @ S2 @ A)`; iz = Σ √(max(*m*, 0)). `Q * sqrt(l)` her sütunu kendi özdeğerinin köküyle çarpar (broadcast). (b) yolu sanal kısım üretmez, çünkü yalnız simetrik matrisle çalışır. Gerekçe: Bölüm 5, Adım 6.
2. **Yanlılığı düzelt.** Kodun 6. bölümündeki MNIST öznitelikleriyle *N* ∈ {500, 1000, 2000, 5000} için FID'i hesapla, `FID_N = a + b/N` doğrusunu uydur ve *a*'yı (sonsuz örnek kestirimi) raporla. Aynısını gürültülü küme (*σ* = 0,3) için yap. İki kümenin *b* değerleri aynı mı? **Cevap:**  Uydurma için tasarım matrisi [1, 1/*N*]; `np.linalg.lstsq` (*a*, *b*) verir. Aynı dağılımda *a* küçük çıkar (kodun 6. bölümünde 0,16; gerçek değer 0'dır, kalan pay referans kümesinin kendi yanlılığı ve tekrar gürültüsüdür). Gürültülü kümede *a* büyüktür ve *b* farklıdır: yanlılık katsayısı dağılımlara bağlıdır, çünkü iz teriminin dalgalanması kovaryansların biçimine bağlıdır. Bu yüzden farklı *N*'de ölçülen iki modelin FID farkı, gerçek farka ek olarak (*b*₁/*N*₁ − *b*₂/*N*₂) içerir. *a* kestirimi de gürültülüdür; tek başına değil, aynı *N*'deki FID ile birlikte raporla.
3. **Medium yazısı.** Başlık: "Üretken modelin karnesi: bit/boyut, FID ve kesinlik-geri çağırma ne söyler, ne saklar?" Üç şekil fikri: (1) Şekil 2 gibi örtü çizimi, mod düşmesinde kesinlik ve geri çağırma; (2) Şekil 4: FID'in örnek sayısıyla düşüşü, log-log eksende; (3) Şekil 5: ezberleme denetimi, kopyanın en yakın eğitim görüntüsüyle yan yana gösterimi ve "FID bunu görmez" notu. **Taslak önerisi:**  Giriş: "Sınıflandırıcının doğruluğu var; üretken modelin neyi var?" Sonra üç görev (Şekil 1). bpd'yi sıkıştırma maliyeti olarak anlat; nicemleme bozma tuzağını tek paragrafta ver. IS'in mod çöküşünde bile yüksek kalabileceğini kodun 7. bölümündeki "ezber kopya" satırıyla göster. FID formülünü 1B'ye indir: (*μ*₁ − *μ*₂)² + (*σ*₁ − *σ*₂)². Kapanış: hangi ölçütü ne zaman kullanacağının tek tablosu.

## Konu 2: VAE: ELBO türetmesi

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 ([Aşama 1, Ders 0006](../../asama-1/lessons/0006-bilgi-kurami-entropi-kl.html)): ln için Jensen eşitsizliği nedir? KL sapması neden negatif olamaz?

**Soru 2.** Soru 2 ([Aşama 1, Ders 0006](../../asama-1/lessons/0006-bilgi-kurami-entropi-kl.html)): KL(𝒩(*m*, *s*2) ‖ 𝒩(0, 1)) kapalı biçimde nedir? *m* = 0,5, *s*² = 0,25 için değeri?

**Soru 3.** Soru 3 ([Aşama 2, Ders 0021](../../asama-2/lessons/0021-kumeleme-kmeans-gmm-em.html)): Gauss karışımında EM'in E adımı neyi hesaplar? M adımı neden kolaydır?

### Neden gerekli

Görüntü üreten bir model iki iş yapar. Örnek üretir. Bir de veriye olasılık verir. Gizil değişkenli model (latent variable model) bunu dolaylı kurar: önce basit bir kod *z* seç, sonra koddan görüntü *x* üret. Üretmek kolaydır. Zor olan, gözlenen bir *x* için olabilirliği hesaplamak ve modeli bu olabilirlikle eğitmektir.

Kanıt alt sınırı (evidence lower bound, ELBO) bu zorluğu aşar. Bu ders ELBO'yu baştan kurar. ELBO aşamanın birçok yerinde geri gelir:

- **VAE eğitimi (Ders 0003).** VAE kaybı eksi ELBO'dur. Yeniden parametreleme hilesi ELBO'nun gradyanını hesaplar.
- **Difüzyon kaybı (Ders 0008).** DDPM, çok katmanlı (hiyerarşik) bir VAE'dir. Kaybı yine bir ELBO'dur.
- **Latent difüzyon (Ders 0019).** Stable Diffusion görüntüyü önce bir VAE kodlayıcısıyla gizil uzaya indirir.
- **Değerlendirme (Ders 0001).** Olabilirlik tabanlı modeller bit/boyut ile karşılaştırılır. VAE için bu sayı bir sınırdır; hangi sınır olduğunu bilmek gerekir.

Bu derste ELBO'yu Aşama 1, Ders 0008'deki genel türetmeden alıp gizil değişkenli model bağlamında kasıtlı olarak yeniden kuruyoruz. Bütün iddiaları, her şeyin kapalı biçimde bilindiği 1B doğrusal Gauss modelde sayıyla doğruluyoruz.

### Sezgi

Şekil 1 modeli gösterir. Düz ok üretim yönüdür: *z* ∼ *p*(*z*), sonra `x ∼ p_θ (x|z)`. Bu yön kolaydır; iki örnekleme yeter (atasal örnekleme, ancestral sampling; UDL §17.2.1). Kesikli ok ters yöndür: bir *x* görünce hangi *z*'lerden gelmiş olabileceğini sorar. Bu, sonsaldır (posterior) `p_θ (z|x)`. Sonsalı hesaplamak için `p_θ (x)` gerekir; `p_θ (x)` ise bütün *z*'ler üzerinde bir integraldir.

![Gizil değişkenli model: üretim yönü ve tanıma yönü](gorsel/k2-sek-01.png)

*Şekil 1. Bu dersin modeli (AEVB Şekil 1'in Türkçe çizimi). Gri çerçeve (plaka) *N* bağımsız veri noktasını gösterir. Düz ok üretici modeldir: `p(z) p_θ (x|z)`. Turuncu kesikli ok, hesaplanamayan sonsal `p_θ (z|x)` yerine konan yaklaşık sonsaldır: `q_ϕ (z|x)`. *θ* üretici, *ϕ* tanıma (kodlayıcı) parametreleridir.*

**Alt sınır fikri.** `ln p_θ (x)`'i doğrudan hesaplayamıyoruz. Onun yerine her zaman altında kalan ve hesaplanabilen bir fonksiyon kuruyoruz: ELBO. ELBO'nun iki ayarı vardır. *ϕ* ayarı sınırı `ln p_θ (x)`'e yaklaştırır; aradaki boşluk kapanır. *θ* ayarı modeli değiştirir; hem sınırı hem `ln p_θ (x)`'i taşır (UDL Şekil 17.6). Bir tavanın altına zemin döşediğini düşün: zemini yükseltirsen tavan da en az o kadar yüksektir.

**Neden "boşluk" önemli?** Boşluk tam olarak yaklaşık sonsal ile gerçek sonsal arasındaki KL'dir. Yani ELBO'yu *ϕ*'ye göre büyütmek, `q_ϕ`'yi gerçek sonsala yaklaştırmakla aynı iştir. Gerçek sonsalı hiç bilmeden.

### Matematik: adım adım

**Gösterim.** *x* ∈ ℝ*D* gözlenen veri, *z* ∈ ℝ*d* gizil değişken (genellikle *d* ≪ *D*). *p*(*z*) önsel (prior); bu derste 𝒩(0, *I*). `p_θ (x|z)` kod çözücü olabilirliği (decoder). `q_ϕ (z|x)` yaklaşık sonsal ya da kodlayıcı (encoder). *θ* ve *ϕ* adları AEVB makalesinin (1312.6114) kuralıdır. **Dikkat:** UDL ters kuralı kullanır: orada *ϕ* kod çözücünün, *θ* kodlayıcının parametresidir (UDL (17.16), (17.20)). ln doğal logaritmadır; birim nat'tır. 𝔼*q*[·], `z ∼ q_ϕ (z|x)` üzerinde beklenen değerdir.

#### 1. Gizil değişkenli model

Model ortak dağılımı iki parçayla tanımlar: `p_θ (x, z) = p_θ (x|z) p(z)`. Verinin dağılımı, gizil değişkenin marjinalleştirilmesiyle çıkar (AEVB §2.1; UDL (17.2); LUO (1)):

![Formül: p_\theta(x) = \int p_\theta(x|z)\,p(z)\,dz .](gorsel/k2-form-01.png)

Bu, sonsuz bir karışımdır (UDL (17.7)). Her *z* için `p_θ (x|z)` basit bir dağılımdır: örneğin ortalaması bir sinir ağı (neural network) `f_θ (z)` olan küresel Gauss, 𝒩(*x*; *f*θ(*z*), σ2*I*) (UDL (17.6)). Karışım ağırlığı *p*(*z*)'dir. Basit parçalar karmaşık bir `p_θ (x)` üretir. Kesikli *z*'de integral toplam olur: Gauss karışımı *p*(*x*) = ∑*k*λ*k*𝒩(*x*; μ*k*, σ*k*2) (UDL (17.4)).

**Eğitim amacı.** *N* bağımsız örnekte en büyük olabilirlik: `max_θ Σ_(i=1)^N ln p_θ (x^((i)))` (AEVB §2.2; UDL (17.8)). Toplam ayrıştığı için tek bir *x* ile çalışırız.

#### 2. Marjinal olabilirlik ve sonsal neden hesaplanamaz

Hesaplanamaz (intractable) demek "kapalı biçimi yok ve sayısal hesabı boyutla üstel pahalı" demektir. Dört gerekçe:

![Türetme kartı: 2. Marjinal olabilirlik ve sonsal neden hesaplanamaz](gorsel/k2-tur-01.png)

*Türetme kartı: Marjinal olabilirlik ve sonsal neden hesaplanamaz (adımlar numaralı).*

#### 3. Varyasyonel çıkarım fikri

Varyasyonel çıkarım (variational inference) integrali bir eniyileme problemine çevirir. Basit bir dağılım ailesi 𝒬 seç; örneğin köşegen kovaryanslı Gauss'lar. Ailenin sonsala en yakın üyesini ara:

![Formül: q^* = \arg\min_{q \in \mathcal Q} \mathrm{KL}\big(q(z)\,\|\,p_\theta(z|x)\big).](gorsel/k2-form-02.png)

Bu tanımda bir sorun var: KL'yi hesaplamak için `p_θ (z|x)` gerekir, o da hesaplanamaz. Bölüm 5 bu sorunu çözer: KL'yi en küçük yapmak, yalnız `p_θ (x, z)` isteyen başka bir niceliği (ELBO) en büyük yapmakla aynıdır. Neden KL bu yönde, KL(*q*‖*p*)? Çünkü beklenen değer *q* altında alınır ve *q*'dan örnek çekmek kolaydır. Ters yön KL(*p*‖*q*) sonsaldan örnek isterdi. Bu yönün bedeli: *q* sonsalın tek tepesine kilitlenir, varyansı küçük çıkar (Aşama 1, Ders 0008, Şekil 4). Sonsal çok tepeliyse Gauss yaklaşımı kötüdür (UDL Şekil 17.8).

AEVB'de *q* her *x* için ayrı bir dağılımdır: `q_ϕ (z|x)`. Makale buna tanıma modeli (recognition model) ve olasılıksal kodlayıcı (probabilistic encoder) der (AEVB §2.1, s. 3). Bölüm 9 bunun bedelini inceler.

#### 4. ELBO'nun Jensen ile türetmesi

**Varsayım.** `p_θ (x, z) > 0` olan her *z*'de *q*(*z*) > 0 olsun (destek varsayımı). *q* bir olasılık yoğunluğudur: *q* ≥ 0, ∫ *q* *dz* = 1. Kaynak: UDL (17.14)-(17.15) ve LUO (5)-(8).

![Türetme kartı: 4. ELBO'nun Jensen ile türetmesi](gorsel/k2-tur-02.png)

*Türetme kartı: ELBO'nun Jensen ile türetmesi (adımlar numaralı).*

**Destek varsayımı bozulursa.** *q* = 0 olan bölgede 2. adım o bölgeyi integralden atar: `∫_(q>0) p_θ (x, z) dz ≤ p_θ (x)`. Sınır yine geçerlidir, yalnız daha gevşektir.

Bu türetme sınırı verir ama boşluğun *ne olduğunu* söylemez. İkinci türetme söyler.

#### 5. İkinci türetme: `ln p_θ (x) = ELBO + KL` özdeşliği

Kaynak: AEVB (1)-(2); LUO (9)-(15); UDL (17.17). Burada eşitsizlik yok; her adım bir eşitliktir.

![Türetme kartı: 5. İkinci türetme: ln p_θ (x) = ELBO + KL özdeşliği](gorsel/k2-tur-03.png)

*Türetme kartı: İkinci türetme: ln p\_θ (x) = ELBO + KL özdeşliği (adımlar numaralı).*

**Boşluğun anlamı.**

- Jensen türetmesinde (Bölüm 4, adım 4) "kaybolan" pay tam olarak `KL(q‖p_θ (z|x))`'tir (LUO s. 3).
- Boşluk *θ*'ya ve *q*'ya bağlıdır; *x*'e de bağlıdır. Her veri noktasının kendi boşluğu vardır.
- Boşluk sıfırsa *q* tam sonsaldır. Boşluk büyükse *q* sonsalı kötü temsil eder. ELBO'yu ln *p* yerine kullanmak, boşluk kadar hata yapmaktır.
- Özdeşlik hesap için bir hile de verir: ELBO hesaplanabilir; `ln p_θ (x)` sabittir (*q*'ya göre). O hâlde ELBO'yu büyütmek KL'yi aynı miktarda küçültür (Bölüm 7).

> **Sonuç: iki türetme.** Jensen: ln *p*θ(*x*) ≥ ℒ = 𝔼*q*[ln *p*θ(*x*, *z*) − ln *q*(*z*)]. Özdeşlik: ln *p*θ(*x*) = ℒ + KL(*q*‖*p*θ(*z*|*x*)). Boşluk, yaklaşık sonsal ile gerçek sonsal arasındaki KL'dir. Sınır ancak `q = p_θ (z|x)` iken sıkıdır.

![Elle örnekte üç q için ELBO ve boşluk](gorsel/k2-sek-02.png)

*Şekil 2. Elle örnek (*w* = 2, *b* = 0, *σ*² = 1, *x* = 1). Ölçek: 1 nat = 100 piksel. Kesikli çizgi ln *p*(*x*). Mavi noktalar ELBO'dur. Turuncu çizgi boşluktur: KL(*q*‖sonsal). *q* sonsala yaklaştıkça boşluk kapanır; yeşil noktada sıfırdır. Sayılar kodun 1. bölümünden.*

#### 6. ELBO'nun iki biçimi

**Biçim A: yeniden kurma − önsel KL'si.** Kaynak: AEVB (3); UDL (17.18); LUO (17)-(19).

![Türetme kartı: 6. ELBO'nun iki biçimi](gorsel/k2-tur-04.png)

*Türetme kartı: ELBO'nun iki biçimi (adımlar numaralı).*

Yorum. Birinci terim: *x*'i koda çevir, koddan geri üret; *x*'e ne kadar olasılık veriliyor? Bu otokodlayıcının (autoencoder) yeniden kurma terimidir. İkinci terim: kodların dağılımı önselden ne kadar uzak? Bu terim *q*'nun tek noktaya çökmesini engeller (LUO s. 4). VAE kaybı bu biçimin eksisidir. Köşegen Gauss *q* ve standart normal önselde KL kapalı biçimdedir (UDL (17.24); AEVB Ek B); türetmesi Ders 0003'tedir. Burada farkı gör: Bölüm 5'teki KL hesaplanamayan sonsala karşıdır; buradaki KL bilinen önsele karşıdır ve hesaplanabilir.

**Biçim B: enerji + entropi.** Kaynak: AEVB (2); PML1 (8.149).

![Türetme kartı: 6. ELBO'nun iki biçimi](gorsel/k2-tur-05.png)

*Türetme kartı: ELBO'nun iki biçimi (adımlar numaralı).*

Yorum. Fizikte `E(x, z) = −ln p_θ (x, z)` bir enerji gibi okunur. Birinci terim *q*'yu düşük enerjili (yüksek ortak olasılıklı) *z*'lere çeker. Entropi terimi *q*'yu yayar. Entropi olmasaydı en iyi *q*, `ln p_θ (x, z)`'nin tepesinde bir nokta kütlesi olurdu: MAP kestirimi. ELBO'nun eksisine bu yüzden varyasyonel serbest enerji (variational free energy) de denir (UDL §17 notları). Bu biçim EM'de kullanılır (Bölüm 8).

**İki biçim aynıdır.** 𝔼*q*[ln *p*(*z*)] + *H*(*q*) = −KL(*q*‖*p*(*z*)); tanımdan. Kodun 3. bölümü 1000 rastgele durumda farkı 2,5·10⁻¹³ ölçer.

> **Sonuç: üç yazım.** ℒ = 𝔼*q*[ln *p*θ(*x*, *z*) − ln *q*] (tanım) = 𝔼*q*[ln *p*θ(*x*|*z*)] − KL(*q*‖*p*(*z*)) (VAE biçimi) = 𝔼*q*[ln *p*θ(*x*, *z*)] + *H*(*q*) (EM biçimi) `= ln p_θ (x) − KL(q‖p_θ (z|x))` (boşluk biçimi).

#### 7. *θ* yönü ve *ϕ* yönü

Boşluk biçimini iki parametre açısından oku: ℒ(θ, ϕ; *x*) = ln *p*θ(*x*) − KL(*q*ϕ(*z*|*x*) ‖ *p*θ(*z*|*x*)).

***ϕ* yönü: boşluğu kapatır.**

![Türetme kartı: 7. θ yönü ve ϕ yönü](gorsel/k2-tur-06.png)

*Türetme kartı: θ yönü ve ϕ yönü (adımlar numaralı).*

***θ* yönü: olabilirliği artırır, ama koşullu.**

![Türetme kartı: 7. θ yönü ve ϕ yönü](gorsel/k2-tur-07.png)

*Türetme kartı: θ yönü ve ϕ yönü (adımlar numaralı).*

VAE iki yönü aynı anda, tek gradyan adımıyla günceller (UDL §17.6.1, Şekil 17.10): *ϕ* zemini tavana yaklaştırır, *θ* ikisini birlikte yükseltir.

#### 8. EM ile ilişki

Beklenti-en büyükleme (expectation maximization, EM) ELBO'yu koordinat koordinat büyütür (PML1 §8.7.2, (8.146)-(8.150); UDL §17 notları, Şekil 17.15). Aşama 2, Ders 0021'de Gauss karışımı için kuruldu.

![Türetme kartı: 8. EM ile ilişki](gorsel/k2-tur-08.png)

*Türetme kartı: EM ile ilişki (adımlar numaralı).*

**VAE ile fark.** EM'in E adımı tam sonsal ister. Sonsal kapalı biçimdeyse (Gauss karışımı, doğrusal Gauss) EM uygulanır. Doğrusal olmayan kod çözücüde sonsal yoktur; EM uygulanamaz (UDL §17 notları; AEVB §2.1). VAE iki adımı birleştirir: E adımının yerine *ϕ*'ye göre gradyan adımı (yaklaşık, sınır tam sıkılaşmaz), M adımının yerine *θ*'ya göre gradyan adımı. Kodun 6. bölümü doğrusal Gauss modelde EM'i çalıştırır: E adımından sonra |ℓ − ℒ| = 0, ℓ hiç düşmez, 50 turda *w*² = 4,1443 ve *b* = 1,0428 kapalı biçim en büyük olabilirlik çözümüne (*w*² = var(*x*) − 1, *b* = *x̄*) eşit çıkar.

#### 9. Amortize çıkarım ve amortizasyon boşluğu

**Klasik varyasyonel çıkarım.** Her veri noktası için ayrı parametre: *q**n*(*z*) = 𝒩(*m**n*, diag(*s**n*2)). *N* nokta için 2*dN* parametre gerekir. Yeni bir *x* gelince yeni bir eniyileme çalıştırılır. Kodun 5. bölümünde her *x* için gradyan çıkışı, bütün noktalarda boşluk 10⁻⁶'nın altına inene kadar 116 adım sürdü: 2000 nokta için 232 000 güncelleme.

**Amortize çıkarım (amortized inference).** Bir ağ, *x*'ten *q*'nun parametrelerini doğrudan tahmin eder: *q*ϕ(*z*|*x*) = 𝒩(μϕ(*x*), diag(σ2ϕ(*x*))) (UDL (17.20); AEVB §2.1 "recognition model"). Parametre sayısı *N*'den bağımsızdır. Yeni *x* için tek bir ileri geçiş (forward pass) yeter. Eniyilemenin maliyeti eğitim boyunca bütün veriye "taksitlenir"; ad buradan gelir.

**Bedel: iki boşluk.** Bir *x* için üç sayı yan yana koy: `ln p_θ (x)`; aile içindeki en iyi ELBO ℒ\* = max*q* ∈ 𝒬ℒ(θ, *q*; *x*); kodlayıcının ELBO'su ℒ(θ, ϕ; *x*).

![Formül: \ln p_\theta(x) - \mathcal L(\theta, \phi; x) = \underbrace{\big[\ln p_\theta(x) - \mathcal L^*\big]}_{\text{yaklaşıklık boşluğu}} + \underbrace{\big[\mathcal L^* - \mathcal L(\theta, \phi; x)\big]}_{\text{amortizasyon boşluğu}} .](gorsel/k2-form-03.png)

- **Yaklaşıklık boşluğu** (approximation gap) ≥ 0: aile 𝒬 sonsalı içermiyorsa kalır. Örnek: sonsal iki tepeli, *q* tek Gauss.
- **Amortizasyon boşluğu** (amortization gap) ≥ 0: kodlayıcı ağ her *x* için ailenin en iyisini veremiyorsa kalır. Neden: ağın kapasitesi sınırlıdır; bir ağ bütün *x*'lere aynı fonksiyonla cevap verir.

**Doğrusal Gauss modelde iki boşluk.** Sonsal 𝒩(*a*⋆*x* + *c*⋆, *v*)'dir; *v*, *x*'e bağlı değildir (elle örnek, adım 2). Gauss ailesi sonsalı içerir: yaklaşıklık boşluğu sıfırdır.

- Kodlayıcı B, *q* = 𝒩(*ax* + *c*, *s*2): sonsalı tam temsil eder. Kod: *a* = 0,4, *c* = −0,4, *s*² = 0,2; ortalama boşluk 1,8·10⁻¹⁵.
- Kodlayıcı C, *q* = 𝒩(*ax*, *s*2): sapma (bias) terimi yok. Veri ortalaması *b* = 1 ≠ 0 olduğunda sonsal ortalamasını izleyemez. Amortizasyon boşluğu sıfırdan büyüktür.

**C'nin boşluğunun kapalı biçimi.** Her *x*ₙ için boşluk KL(𝒩(*ax**n*, *s*2) ‖ 𝒩(μ*n*, *v*))'dir (Bölüm 5).

![Türetme kartı: 9. Amortize çıkarım ve amortizasyon boşluğu](gorsel/k2-tur-09.png)

*Türetme kartı: Amortize çıkarım ve amortizasyon boşluğu (adımlar numaralı).*

Şekil 4b (sağ) boşluğun *x*'e göre dağılımını gösterir. C'nin ortalama hatası *ax* − *μ*(*x*) = (*a* − 0,4)*x* + 0,4 = −0,0669*x* + 0,4'tür: *x* ≈ 6'da sıfır, veri ortalamasında (*x* ≈ 1) 0,28 nat, sol kuyrukta (*x* ≈ −7,6) 2 nat'ı aşar. En küçük kareler uydurması *ortalama* boşluğu küçültür, her noktayı değil. Kuyruktaki az sayıdaki nokta en çok zararı görür.

![Örnek başına çıkarım ve amortize çıkarım; iki boşluk](gorsel/k2-sek-03.png)

*Şekil 3. Solda iki çıkarım yolu. Örnek başına çıkarım her nokta için ayrı (*m*ₙ, *s*ₙ) eniyiler. Amortize çıkarım tek bir ağla bütün noktalara cevap verir. Sağda toplam boşluğun iki parçası (ölçeksiz şema). Doğrusal Gauss modelde Gauss ailesi sonsalı içerir: yeşil parça sıfırdır; sapmasız kodlayıcı C'de turuncu parça ortalama 0,330 nattır.*

#### 10. Önem ağırlıklı sınır (IWAE)

ELBO'nun boşluğunu *q*'yu değiştirmeden küçültmenin bir yolu vardır: birden çok örnek. Fikir, Burda, Grosse ve Salakhutdinov'un "Importance Weighted Autoencoders" (2016) çalışmasındadır (UDL §17 notları, s. 347). Makale bu derste indirilmedi; teorem numarası vermiyoruz, ispatları kendimiz yazıyoruz.

**Önem örneklemesi.** *p*θ(*x*) = 𝔼*q*[*p*θ(*x*, *z*)/*q*(*z*)] (Bölüm 4, adım 3; UDL (17.28)). Ağırlık `ω(z) = p_θ (x, z)/q(z)`. *K* bağımsız örnekle yansız kestirici: `p̂_K = (1/K) Σ_(k=1)^K ω(z_k)`, *z*ₖ ∼ *q*.

**Tanım.**

![Formül: \mathcal L_K(x) = \mathbb E_{z_1,\dots,z_K \sim q}\left[\ln \frac{1}{K}\sum_{k=1}^K \frac{p_\theta(x, z_k)}{q(z_k)}\right].](gorsel/k2-form-04.png)

*K* = 1 için ℒ1 = 𝔼*q*[ln ω] = ℒ: sıradan ELBO.

**Önerme 1: ℒ*K* ≤ ln *p*θ(*x*).**

![Türetme kartı: 10. Önem ağırlıklı sınır (IWAE)](gorsel/k2-tur-10.png)

*Türetme kartı: Önem ağırlıklı sınır (IWAE) (adımlar numaralı).*

**Önerme 2: ℒ*K* ≤ ℒ*K* + 1** (genel olarak *m* ≤ *K* için ℒ*m* ≤ ℒ*K*).

![Türetme kartı: 10. Önem ağırlıklı sınır (IWAE)](gorsel/k2-tur-11.png)

*Türetme kartı: Önem ağırlıklı sınır (IWAE) (adımlar numaralı).*

**Önerme 3: *K* → ∞ iken ℒ*K* → ln *p*θ(*x*).** Varsayım: *ω* sınırlı ve ℒ1 = 𝔼*q*[ln ω] sonlu. Büyük sayılar yasasıyla `p̂_K → p_θ (x)` neredeyse kesin; ln süreklidir. Sınırlar: Jensen'le `(1/K) Σ_k ln ω_k ≤ ln p̂_K ≤ ln sup ω`. İki uç da düzgün integrallenebilir; beklenen değer limite geçer. Yalnız *ω* sınırlı yetmez: *ω* → 0 iken ln *ω* → −∞; aşağıdan sınır ℒ1'in sonluluğundan gelir.

**Ne kadar hızlı? Asimptotik boşluk.** `r = ω/p_θ (x)` yaz; 𝔼*q*[*r*] = 1. `r̄_K = (1/K) Σ_k r_k`, `δ = r̄_K − 1`: 𝔼[δ] = 0, Var(*δ*) = Var(*r*)/*K*.

![Türetme kartı: 10. Önem ağırlıklı sınır (IWAE)](gorsel/k2-tur-12.png)

*Türetme kartı: Önem ağırlıklı sınır (IWAE) (adımlar numaralı).*

**Gauss durumunda Var(*r*).** `r(z) = p_θ (x, z)/(q(z)p_θ (x)) = π(z)/q(z)`; *π* sonsaldır. π = 𝒩(μ, *v*), *q* = 𝒩(*m*, *S*) için 𝔼*q*[*r*2] = ∫π2/*q* *dz*. Üstel terimler: −(*z* − *μ*)²/*v* + (*z* − *m*)²/(2*S*). *z*² katsayısı −(1/2)(2/*v* − 1/*S*); integral ancak 2*S* > *v* iken sonludur. Kareye tamamlama:

![Formül: \mathbb E_q[r^2] = \frac{S}{\sqrt{v\,(2S - v)}}\,\exp\!\left(\frac{(\mu - m)^2}{2S - v}\right), \qquad \mathrm{Var}(r) = \mathbb E_q[r^2] - 1 .](gorsel/k2-form-05.png)

*q* = *π* iken *S* = *v*, *m* = *μ*: 𝔼[*r*2] = 1, varyans sıfır. Her *K*'de ℒ*K* = ln *p*. *q*, sonsalın yarı varyansından darsa (*S* ≤ *v*/2) varyans sonsuzdur; asimptotik formül geçmez. Bu yüzden *q*'nun sonsaldan *geniş* olması daha güvenlidir.

**Kullanım.** IWAE iki yerde kullanılır. (1) Eğitim amacı olarak: daha sıkı sınır. (2) Değerlendirmede: eğitilmiş VAE'nin `ln p_θ (x)`'ini kestirmek için büyük *K* ile (UDL §17.8.1; Ders 0001). Dikkat: tek bir `ln p̂_K` tahmini aşağı yanlıdır; beklenen değeri ℒ*K* ≤ ln *p*'dir.

> **Sonuç: IWAE.** ℒ1 = ELBO ≤ ℒ2 ≤ … ≤ ℒ*K* ≤ ln *p*θ(*x*). Boşluk büyük *K*'de `Var_q (r)/(2K)`. Kod: *q* önselken *K*·boşluk *K* = 100'de 0,4297, formül 0,4108 (%4,6 fark); *q*₂'de 0,0268 ve 0,0276.

#### 11. ELBO'yu bit/boyut cinsinden raporlamak

Olabilirlik tabanlı modeller test kümesinde ortalama negatif log-olabilirliği raporlar. Görüntü boyutundan bağımsız olsun diye boyut başına ve bit cinsinden yazılır (DDPM Tablo 1; RealNVP Tablo 1; Glow Tablo 2):

![Formül: \text{bit/boyut} = \frac{-\ln p_\theta(x)}{D\,\ln 2}.](gorsel/k2-form-06.png)

![Türetme kartı: 11. ELBO'yu bit/boyut cinsinden raporlamak](gorsel/k2-tur-13.png)

*Türetme kartı: ELBO'yu bit/boyut cinsinden raporlamak (adımlar numaralı).*

Kodun 7. bölümü sıralamanın tamamını ölçer (kova genişliği 0,25, *D* = 1, kodlayıcı C): ayrık 5,22985 ≤ kuantalama çözme 5,23062 ≤ IWAE (*K* = 100) 5,23924 ≤ ELBO 5,70758 bit/boyut.

> **Sonuç: bit/boyut.** −ℒ/(*D*ln 2) bir üst sınırdır. Ayrık veride kuantalama çözme düzeltmesi −*D* ln Δ eklenir. Sıra: gerçek ayrık NLL ≤ çözülmüş sürekli NLL ≤ IWAE ≤ ELBO.

### Elle örnek

**Model.** 1B doğrusal Gauss gizil model: *z* ∼ 𝒩(0, 1), *x* | *z* ∼ 𝒩(*wz* + *b*, σ2). Sayılar: *w* = 2, *b* = 0, *σ*² = 1, gözlem *x* = 1. Bu, PML1 §3.3'teki doğrusal Gauss sisteminin (3.33)-(3.34) 1B durumudur: `μ_z = 0`, `Σ_z = 1`, *W* = *w*, `Σ_y = σ^2`. Sayısal sabitler: ln 2*π* = 1,837877, (1/2) ln 2*π* = 0,918939.

#### Adım 1: ortak dağılımın logaritması

ln *p*(*x*, *z*) = ln 𝒩(*x*; 2*z*, 1) + ln 𝒩(*z*; 0, 1) = −ln 2π − 1/2[(*x* − 2*z*)2 + *z*2].

*x* = 1 koy ve aç: (1 − 2*z*)² + *z*² = 1 − 4*z* + 4*z*² + *z*² = 5*z*² − 4*z* + 1.

#### Adım 2: kareye tamamla → sonsal

5*z*² − 4*z* + 1 = 5(*z*² − 0,8*z*) + 1 = 5(*z* − 0,4)² − 5·0,16 + 1 = 5(*z* − 0,4)² + 0,2.

O hâlde `p(x, z) = (1/2π) e^(−0,1)exp(−(5/2)(z − 0,4)^2)`. *z*'ye bağlı kısım exp(−(*z* − 0,4)²/(2·0,2))'dir. Sonsal bir Gauss'tur: *p*(*z*|*x* = 1) = 𝒩(0,4; 0,2).

Genel formül (aynı işlemle): kesinlik 1/*v* = 1 + *w*²/*σ*², ortalama *μ* = *v* *w*(*x* − *b*)/*σ*². Denetim: 1/*v* = 1 + 4 = 5, *μ* = 0,2·2·1 = 0,4. PML1 (3.37) ile aynıdır.

#### Adım 3: marjinal olabilirlik

*z* üzerinde integral al. Gauss integrali: ∫ exp(−(5/2)(*z* − 0,4)²) *dz* = √(2*π*·0,2).

`p(x) = e^(−0,1) √(2π·0,2)/2π = e^(−0,1)/√(2π·5)`. Bu 𝒩(1; 0, 5)'tir: genel formül *p*(*x*) = 𝒩(*x*; *b*, *w*2 + σ2) (PML1 (3.38)).

ln *p*(*x*) = −(1/2) ln(10*π*) − 0,1 = −1,723657 − 0,1 = −1,823657. Kod: quad ile sayısal integral aynı değeri 2·10⁻¹⁶ farkla verir.

#### Adım 4: *q* = 𝒩(*m*, *s*2) için ELBO'nun kapalı biçimi

Yeniden kurma terimi. 𝔼*q*[(*x* − *b* − *wz*)2]: *z* = *m* + *sε* yaz; *x* − *b* − *wz* = (*x* − *b* − *wm*) − *wsε*; karesinin beklenen değeri (*x* − *b* − *wm*)² + *w*²*s*² (çapraz terimin ortalaması sıfır). O hâlde

![Formül: \mathbb E_q[\ln p(x|z)] = -\tfrac12\ln(2\pi\sigma^2) - \frac{(x - b - wm)^2 + w^2 s^2}{2\sigma^2}.](gorsel/k2-form-07.png)

Önsel KL'si (Hatırla, Soru 2): KL(*q*‖*p*(*z*)) = (1/2)(*s*² + *m*² − 1 − ln *s*²). ELBO = fark.

#### Adım 5: üç *q* için sayılar

***q*₁ = önsel, 𝒩(0, 1).** Yeniden kurma: −0,918939 − (1 + 4)/2 = −3,418939. KL: (1/2)(1 + 0 − 1 − 0) = 0. ELBO = −3,418939. Boşluk = −1,823657 + 3,418939 = 1,595281.

Denetim, boşluk = KL(*q*₁‖sonsal): (1/2)[1/0,2 + 0,4²/0,2 − 1 + ln(0,2/1)] = (1/2)[5 + 0,8 − 1 − 1,609438] = 1/2·3,190562 = 1,595281. Eşit.

***q*2 = 𝒩(0,5; 0,25).** *x* − *b* − *wm* = 1 − 1 = 0. Yeniden kurma: −0,918939 − (0 + 4·0,25)/2 = −1,418939. KL: 0,443147 (Soru 2). ELBO = −1,862086. Boşluk = 0,038428.

Denetim: (1/2)[0,25/0,2 + 0,1²/0,2 − 1 + ln(0,2/0,25)] = (1/2)[1,25 + 0,05 − 1 − 0,223144] = 1/2·0,076856 = 0,038428. Eşit.

***q*₃ = sonsal, 𝒩(0,4; 0,2).** *x* − *b* − *wm* = 1 − 0,8 = 0,2. Yeniden kurma: −0,918939 − (0,04 + 0,8)/2 = −1,338939. KL: (1/2)(0,2 + 0,16 − 1 + 1,609438) = 0,484719. ELBO = −1,823658 ≈ ln *p*(*x*) (son basamaktaki 1, yuvarlamadan). Boşluk sıfır.

Gözlem: *q*₃'te yeniden kurma *q*₂'den *iyi*, KL ise daha *kötüdür*. ELBO iki terimin dengesini en iyi yapan *q*'yu seçer; bu dengenin noktası sonsaldır.

#### Adım 6: enerji + entropi biçimi (*q*₂ için)

𝔼*q*[ln *p*(*z*)] = −0,918939 − (*m*2 + *s*2)/2 = −0,918939 − 0,25 = −1,168939. Enerji terimi: −1,418939 − 1,168939 = −2,587877. Entropi: (1/2) ln(2*πe*·0,25) = (1/2)(1,837877 + 1 − 1,386294) = 0,725791. Toplam: −1,862086. Biçim A ile aynı.

#### Adım 7: IWAE boşluğunun öngörüsü

Sonsal *μ* = 0,4, *v* = 0,2.

*q*₁ (*m* = 0, *S* = 1): 2*S* − *v* = 1,8. 𝔼[*r*2] = 1/(√(0,2·1,8)) *e*0,16/1,8 = 1/(0,6)·1,092959 = 1,821599. Var(*r*) = 0,821599. *K* = 100 için öngörülen boşluk 0,410799/100 = 0,004108 nat. Kod: 0,004297 ± 0,000205.

*q*₂ (*m* = 0,5, *S* = 0,25): 2*S* − *v* = 0,3. 𝔼[*r*2] = (0,25)/(√(0,06)) *e*0,01/0,3 = 1,020621·1,033895 = 1,055215. Öngörülen boşluk *K* = 100'de 0,000276. Kod: 0,000268 ± 0,000053.

#### Adım 8: bit/boyut

*D* = 1. Gerçek değer: 1,823657/0,693147 = 2,630982 bit. *q*₂ ELBO'suyla üst sınır: 1,862086/0,693147 = 2,686422 bit. Fark 0,055 bit, yani 0,038428 nat'lık boşluk. Sürekli *x*'te bu sayı bir yoğunluktan gelir; ölçeğe bağlıdır ve negatif olabilir. Görüntü örneği: MNIST'te −ℒ = 100 nat/görüntü ise 100/(784·0,693147) = 0,18402 bit/boyut.

### Kod: sıfırdan ve doğrulama

Dosya: `asama-6/kod/0002_elbo_iwae.py`. Çalıştırma: `asama-5\.venv-gpu\Scripts\python.exe asama-6\kod\0002_elbo_iwae.py`. Yalnız CPU; bu makinede 15-30 saniye (son ölçüm 20 saniye) (çoğu IWAE'nin 1,1·10⁸ örneği). GPU kullanmadığı için `gpu_calistir.py` gerekmez. Tohum sabit (`default_rng(0)`). Ortam: Python 3.12, NumPy, SciPy, Matplotlib (`.venv-gpu`).

**Yardımcı fonksiyonlar.**

- `esik(ad, deger, sinir)`: doğrulama satırı yazar; değer sınırın altında değilse `assert` ile durur. Eşik her satırda görünür.
- `ln_normal(x, m, v)`: ln 𝒩(*x*; *m*, *v*); *v* varyanstır.
- `ln_px` ve `sonsal`: kapalı biçim *p*(*x*) = 𝒩(*b*, *w*2 + σ2) ve sonsal (elle örnek, adım 2-3).
- `yeniden_kurma`, `kl_gauss`, `elbo`, `enerji`, `entropi`: elle örnek, adım 4 ve 6. Her fonksiyon NumPy dizisiyle çalışır; 1000 durum tek çağrıda hesaplanır (broadcast).
- `log_agirlik(x, z, m, s2, ...)`: ln *ω* = ln *p*(*x*|*z*) + ln *p*(*z*) − ln *q*(*z*). Logaritmada çalışır; ağırlıklar taşmaz.
- `iwae(..., K, R)`: *R*×*K* örnek çeker; her satırda ln(1/*K*) Σₖ *ω*ₖ'yı `logsumexp(lw) - ln K` ile hesaplar. `logsumexp`, `ln Σ e^(a_k)`'yı en büyük terimi dışarı alarak hesaplar; *e*⁻⁴⁰⁰ gibi değerler sıfıra yuvarlanmaz. Bellek için satırlar 20 000'lik parçalarla işlenir.
- `r2_beklenen(mu, v, m, S)`: Bölüm 10'daki 𝔼*q*[*r*2] formülü.

**Bölümler.**

1. Elle örnek: sonsal, ln *p*(*x*), üç *q* için tablo; boşluk ile KL(*q*‖sonsal) eşitliği (eşik 10⁻¹²); *q*₂ için enerji + entropi; Var(*r*).
2. Hesaplanamazlık: `scipy.integrate.quad` ile 1B integral (eşik 10⁻¹⁰). Sonra *d* boyutlu model *x*|*z* ∼ 𝒩(2*z*, 0,25*I*); önselden 10 000 örnekle *p̂* ve ESS. ESS, `exp(2 logsumexp(lw) - logsumexp(2 lw))` ile logaritmada hesaplanır.
3. Özdeşlikler: 1000 rastgele (*x*, *w*, *b*, *σ*², *m*, *s*²). ln *p* = ℒ + KL, iki biçimin eşitliği, ln *p* − ℒ ≥ 0, *q* = sonsal iken sıkılık. Sonra *q*₂ için 10⁶ örnekli Monte Carlo ELBO; kapalı biçimden farkı standart hata (SE) cinsinden (eşik 4 SE).
4. IWAE: *K* ∈ {1, 2, 5, 10, 20, 50, 100}, her biri *R* = 200 000 tekrar. Denetimler: ℒ*K* artar (ardışık düşüş 3 SE'yi geçmez); ℒ1 kapalı ELBO'ya eşit (4 SE); *K* = 100'de *K*·boşluk ile Var(*r*)/2'nin göreli farkı < 0,15; *q* = sonsal iken her *K*'de ℒ*K* = ln *p* (10⁻¹²).
5. Amortizasyon: veri *w* = 2, *b* = 1, *σ*² = 1, *N* = 2000. (a) örnek başına gradyan çıkışı: ∂ℒ/∂*m* = *w*(*x* − *b* − *wm*)/σ2 − *m*; *ρ* = ln *s*² için ∂ℒ/∂ρ = 1/2 − *s*2(*w*2/σ2 + 1)/2; öğrenme oranı (learning rate) 0,1. (b) kodlayıcı B ve C, `scipy.optimize.minimize` (BFGS) ile ortalama ELBO'yu en büyük yapar; C'nin sonucu Bölüm 9'daki kapalı biçimle karşılaştırılır.
6. EM: E adımı = sonsal; M adımı = ∑*n*𝔼*q**n*[ln 𝒩(*x**n*; *wz* + *b*, 1)]'in en büyüğü. Bu bir doğrusal regresyondur; normal denklemler `[[∑ 𝔼[z²], ∑ 𝔼[z]], [∑ 𝔼[z], N]]` · `[w, b]` = `[∑ x 𝔼[z], ∑ x]`, 𝔼*z*2 = μ*n*2 + *v*. Her turda `assert`: E sonrası sıkılık, M'nin ELBO'yu artırması, M sonrası ln *p* ≥ ELBO. Sonunda sabit *q* = önsel ile *θ* yönü.
7. Bit/boyut: *x* kova genişliği Δ = 0,25 (`kova`) ile kuantalanır. Ayrık olasılık *P* = Φ(·) − Φ(·) (`stats.norm.cdf`). 𝔼*u* beklentileri 16 düğümlü Gauss-Legendre ile kesin hesaplanır (`leggauss` düğümleri [−1, 1]'den [−Δ/2, Δ/2]'ye ölçeklenir, ağırlıklar 2'ye bölünür). IWAE için düğüm başına 10×100 örnek.

```
"""Ders 0002 — VAE: ELBO türetmesi.

Model (1B doğrusal Gauss gizil model):
    z ~ N(0, 1),   x | z ~ N(w z + b, s2x)
Bu modelde ln p(x) ve sonsal p(z|x) kapalı biçimdedir; ELBO ve IWAE onlarla karşılaştırılır.

Bölümler:
  1. Elle örnek: x = 1, w = 2, b = 0, s2x = 1; sonsal, ln p(x), üç q için ELBO ve boşluk
  2. Neden hesaplanamaz: 1B'de sayısal integral; d boyutta önselden örneklemenin çöküşü
  3. ELBO özdeşlikleri: ln p = ELBO + KL(q || sonsal); iki biçimin eşitliği; Monte Carlo ELBO
  4. IWAE: K arttıkça sınır sıkılaşır; K * boşluk -> Var(r) / 2
  5. Amortize çıkarım: örnek başına eniyileme, iki kodlayıcı, amortizasyon boşluğu
  6. EM: E adımında ELBO sıkı, ln p hiç azalmaz; sabit kötü q ile theta yönü
  7. Bit/boyut: ayrık olasılık, kuantalama çözme (dequantization) sınırı, ELBO ve IWAE sınırları
Yalnız CPU, 15-30 saniye. Tohum sabit.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np
from scipy import integrate, optimize, stats
from scipy.special import logsumexp

CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
rng = np.random.default_rng(0)             # tohum sabit
LN2PI = np.log(2 * np.pi)


def virgul(x):
    """Şekil etiketi için ondalık virgül: 0.05 -> '0,05'."""
    return str(x).replace(".", ",")


VIRGUL = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))   # eksen sayılarında ondalık virgül


def esik(ad, deger, sinir):
    """Bir doğrulama satırı yazar: değer sınırın altındaysa TAMAM, değilse HATA."""
    durum = "TAMAM" if deger < sinir else "HATA"
    print(f"  {ad:<52s} {deger:.2e}  (< {sinir:.2g})  {durum}")
    assert deger < sinir, ad


def ln_normal(x, m, v):
    """ln N(x; m, v); v varyanstır."""
    return -0.5 * (LN2PI + np.log(v) + (x - m) ** 2 / v)


def ln_px(x, w, b, s2x):
    """Kapalı biçim: p(x) = N(x; b, w^2 + s2x)."""
    return ln_normal(x, b, w ** 2 + s2x)


def sonsal(x, w, b, s2x):
    """Kapalı biçim sonsal p(z|x) = N(mu, v): kesinlik 1 + w^2/s2x, ortalama v w (x - b) / s2x."""
    v = 1.0 / (1.0 + w ** 2 / s2x)
    mu = v * w * (x - b) / s2x
    return mu, v


def yeniden_kurma(x, m, s2, w, b, s2x):
    """E_q[ln p(x|z)], q = N(m, s2): E[(x - b - w z)^2] = (x - b - w m)^2 + w^2 s2."""
    return -0.5 * (LN2PI + np.log(s2x)) - ((x - b - w * m) ** 2 + w ** 2 * s2) / (2 * s2x)


def kl_gauss(m1, v1, m2, v2):
    """KL(N(m1, v1) || N(m2, v2)), 1B kapalı biçim."""
    return 0.5 * (v1 / v2 + (m1 - m2) ** 2 / v2 - 1.0 + np.log(v2 / v1))


def elbo(x, m, s2, w, b, s2x):
    """Biçim 1: yeniden kurma - KL(q || önsel)."""
    return yeniden_kurma(x, m, s2, w, b, s2x) - kl_gauss(m, s2, 0.0, 1.0)


def enerji(x, m, s2, w, b, s2x):
    """E_q[ln p(x, z)] = E_q[ln p(x|z)] + E_q[ln p(z)];  E_q[z^2] = m^2 + s2."""
    return yeniden_kurma(x, m, s2, w, b, s2x) - 0.5 * (LN2PI + m ** 2 + s2)


def entropi(s2):
    """H(N(m, s2)) = 0.5 ln(2 pi e s2)."""
    return 0.5 * (LN2PI + 1.0 + np.log(s2))


def log_agirlik(x, z, m, s2, w, b, s2x):
    """ln ω = ln p(x|z) + ln p(z) - ln q(z)."""
    return ln_normal(x, w * z + b, s2x) + ln_normal(z, 0.0, 1.0) - ln_normal(z, m, s2)


def iwae(x, m, s2, w, b, s2x, K, R, parca=20000):
    """R bağımsız L_K tahmini: ln (1/K) sum_k ω_k. Bellek için R parça parça işlenir."""
    sonuc = []
    for bas in range(0, R, parca):
        r = min(parca, R - bas)
        z = m + np.sqrt(s2) * rng.standard_normal((r, K))
        lw = log_agirlik(x, z, m, s2, w, b, s2x)
        sonuc.append(logsumexp(lw, axis=1) - np.log(K))
    return np.concatenate(sonuc)


def r2_beklenen(mu, v, m, S):
    """E_q[r^2], r = sonsal(z)/q(z) = ω/p(x); sonsal N(mu, v), q N(m, S); 2S > v gerekir."""
    return S / np.sqrt(v * (2 * S - v)) * np.exp((mu - m) ** 2 / (2 * S - v))


# ---------------------------------------------------------------- 1. Elle örnek
print("1. Elle örnek: x = 1, w = 2, b = 0, s2x = 1")
x0, w0, b0, s0 = 1.0, 2.0, 0.0, 1.0
mu0, v0 = sonsal(x0, w0, b0, s0)
lp0 = ln_px(x0, w0, b0, s0)
print(f"  sonsal: ortalama {mu0:.6f}, varyans {v0:.6f}")
print(f"  ln p(x) = ln N(1; 0, 5) = {lp0:.6f}")
qlar = {"q1 = önsel N(0, 1)": (0.0, 1.0), "q2 = N(0.5, 0.25)": (0.5, 0.25),
        "q3 = sonsal N(0.4, 0.2)": (mu0, v0)}
print(f"  {'q':<24s} {'yen.kurma':>10s} {'KL(q||p(z))':>12s} {'ELBO':>10s} {'boşluk':>10s} {'KL(q||sonsal)':>14s}")
for ad, (m, s2) in qlar.items():
    yk = yeniden_kurma(x0, m, s2, w0, b0, s0)
    kl = kl_gauss(m, s2, 0.0, 1.0)
    el = yk - kl
    kls = kl_gauss(m, s2, mu0, v0)
    print(f"  {ad:<24s} {yk:10.6f} {kl:12.6f} {el:10.6f} {lp0 - el:10.6f} {kls:14.6f}")
    esik("  |boşluk - KL(q||sonsal)|", abs(lp0 - el - kls), 1e-12)
m2, s22 = 0.5, 0.25
print(f"  q2 enerji E_q[ln p(x,z)] = {enerji(x0, m2, s22, w0, b0, s0):.6f}, "
      f"entropi H(q2) = {entropi(s22):.6f}, toplam = {enerji(x0, m2, s22, w0, b0, s0) + entropi(s22):.6f}")
for ad, (m, s2) in list(qlar.items())[:2]:
    er2 = r2_beklenen(mu0, v0, m, s2)
    print(f"  {ad:<24s} E[r^2] = {er2:.6f}, Var(r) = {er2 - 1:.6f}, Var(r)/2 = {(er2 - 1) / 2:.6f}")

# ---------------------------------------------------------------- 2. Neden hesaplanamaz
print("\n2. ln p(x): 1B'de sayısal integral, d boyutta önselden örnekleme")
deger, hata = integrate.quad(lambda z: np.exp(ln_normal(x0, w0 * z + b0, s0) + ln_normal(z, 0, 1)),
                             -np.inf, np.inf, epsabs=1e-14, epsrel=1e-12)
print(f"  quad ile ln p(x) = {np.log(deger):.12f}, kapalı biçim = {lp0:.12f}")
esik("|quad - kapalı biçim|", abs(np.log(deger) - lp0), 1e-10)
# d boyutlu model: z ~ N(0, I_d), x | z ~ N(2 z, 0.25 I_d); boyutlar bağımsız, ln p(x) kapalı
s2d, N_ornek = 0.25, 10000
print(f"  d boyut, {N_ornek} önsel örneği: p_hat(x) = (1/N) sum_n p(x | z_n)")
print(f"  {'d':>4s} {'ln p(x)':>10s} {'ln p_hat':>10s} {'fark':>9s} {'ESS':>9s}")
for d in [1, 2, 5, 10, 20, 50]:
    z_gercek = rng.standard_normal(d)
    xd = 2 * z_gercek + np.sqrt(s2d) * rng.standard_normal(d)
    lp_d = ln_normal(xd, 0.0, 4 + s2d).sum()
    zs = rng.standard_normal((N_ornek, d))
    lw = ln_normal(xd, 2 * zs, s2d).sum(axis=1)          # ln p(x | z_n)
    lp_hat = logsumexp(lw) - np.log(N_ornek)
    ess = np.exp(2 * logsumexp(lw) - logsumexp(2 * lw))  # etkin örnek sayısı
    print(f"  {d:4d} {lp_d:10.3f} {lp_hat:10.3f} {lp_hat - lp_d:9.3f} {ess:9.1f}")

# ---------------------------------------------------------------- 3. ELBO özdeşlikleri
print("\n3. ELBO özdeşlikleri (1000 rastgele model, x ve q)")
n = 1000
X = rng.normal(0, 3, n); W = rng.normal(0, 2, n); B = rng.normal(0, 1, n)
S2X = np.exp(rng.normal(0, 1, n)); M = rng.normal(0, 2, n); S2 = np.exp(rng.normal(0, 1, n))
MU, V = sonsal(X, W, B, S2X)
EL = elbo(X, M, S2, W, B, S2X)
LP = ln_px(X, W, B, S2X)
esik("max |ln p - (ELBO + KL(q||sonsal))|", np.max(np.abs(LP - EL - kl_gauss(M, S2, MU, V))), 1e-10)
esik("max |(yen.kurma - KL) - (enerji + entropi)|",
     np.max(np.abs(EL - enerji(X, M, S2, W, B, S2X) - entropi(S2))), 1e-10)
print(f"  min (ln p - ELBO) = {np.min(LP - EL):.3e}  (>= 0 olmalı)")
assert np.min(LP - EL) >= 0
esik("ELBO, q = sonsal iken: max |ln p - ELBO|", np.max(np.abs(LP - elbo(X, MU, V, W, B, S2X))), 1e-10)
z = m2 + np.sqrt(s22) * rng.standard_normal(1_000_000)
tek = log_agirlik(x0, z, m2, s22, w0, b0, s0)              # tek örnekli ELBO tahminleri
se = tek.std() / np.sqrt(tek.size)
el2 = elbo(x0, m2, s22, w0, b0, s0)
print(f"  q2 için Monte Carlo ELBO (10^6 örnek) = {tek.mean():.6f} +- {se:.6f}, kapalı = {el2:.6f}")
esik("|MC - kapalı| / SE", abs(tek.mean() - el2) / se, 4.0)

# ---------------------------------------------------------------- 4. IWAE
print("\n4. IWAE: L_K = E[ln (1/K) sum omega_k], R = 200 000 tekrar")
Ks = [1, 2, 5, 10, 20, 50, 100]
R = 200_000
iwae_sonuc = {}
for ad, (m, s2) in qlar.items():
    print(f"  {ad}")
    var_r = r2_beklenen(mu0, v0, m, s2) - 1 if s2 != v0 else 0.0
    ortalar, hatalar = [], []
    for K in Ks:
        L = iwae(x0, m, s2, w0, b0, s0, K, R)
        ort, se = L.mean(), L.std() / np.sqrt(R)
        ortalar.append(ort); hatalar.append(se)
        print(f"    K = {K:4d}: L_K = {ort:.6f} +- {se:.6f}, boşluk = {lp0 - ort:.6f}, "
              f"K*boşluk = {K * (lp0 - ort):.5f}  (Var(r)/2 = {var_r / 2:.5f})")
    ortalar, hatalar = np.array(ortalar), np.array(hatalar)
    iwae_sonuc[ad] = (ortalar, hatalar)
    if s2 == v0:
        esik("q = sonsal: max |L_K - ln p|", np.max(np.abs(ortalar - lp0)), 1e-12)
    else:
        dusus = np.max((ortalar[:-1] - ortalar[1:]) / np.hypot(hatalar[:-1], hatalar[1:]))
        print(f"    en büyük ardışık düşüş / SE = {dusus:.2f}  (L_K artmalı; < 3 olmalı)")
        assert dusus < 3
        esik("L_1'in kapalı ELBO'dan farkı / SE", abs(ortalar[0] - elbo(x0, m, s2, w0, b0, s0)) / hatalar[0], 4.0)
        esik("K = 100: |K*boşluk - Var(r)/2| / (Var(r)/2)", abs(100 * (lp0 - ortalar[-1]) - var_r / 2) / (var_r / 2), 0.15)

# ---------------------------------------------------------------- 5. Amortize çıkarım
print("\n5. Amortize çıkarım: veri w = 2, b = 1, s2x = 1, N = 2000")
wg, bg, sg = 2.0, 1.0, 1.0
Nv = 2000
xs = wg * rng.standard_normal(Nv) + bg + np.sqrt(sg) * rng.standard_normal(Nv)
mus, v = sonsal(xs, wg, bg, sg)
lp_ort = ln_px(xs, wg, bg, sg).mean()
print(f"  ortalama ln p(x)                     = {lp_ort:.6f}")
# (a) örnek başına eniyileme: her x için (m, ln s2) üzerinde gradyan çıkışı, q = önselden başla
m_i, r_i = np.zeros(Nv), np.zeros(Nv)                       # r = ln s2
adim_sayisi = None
for t in range(1, 501):
    s2_i = np.exp(r_i)
    g_m = wg * (xs - bg - wg * m_i) / sg - m_i                # dELBO/dm
    g_r = 0.5 - s2_i * (wg ** 2 / sg + 1) / 2                 # dELBO/d(ln s2)
    m_i += 0.1 * g_m
    r_i += 0.1 * g_r
    bosluk = ln_px(xs, wg, bg, sg) - elbo(xs, m_i, np.exp(r_i), wg, bg, sg)
    if adim_sayisi is None and bosluk.max() < 1e-6:
        adim_sayisi = t
print(f"  örnek başına gradyan çıkışı: bütün x'lerde boşluk < 1e-6 için {adim_sayisi} adım "
      f"(toplam {adim_sayisi * Nv} güncelleme)")


def eksi_ort_elbo(p, bias):
    a, c, r = (p[0], p[1], p[2]) if bias else (p[0], 0.0, p[1])
    return -elbo(xs, a * xs + c, np.exp(r), wg, bg, sg).mean()


cozB = optimize.minimize(eksi_ort_elbo, [0.0, 0.0, 0.0], args=(True,), method="BFGS", options={"gtol": 1e-10})
aB, cB, s2B = cozB.x[0], cozB.x[1], np.exp(cozB.x[2])
cozC = optimize.minimize(eksi_ort_elbo, [0.0, 0.0], args=(False,), method="BFGS", options={"gtol": 1e-10})
aC, s2C = cozC.x[0], np.exp(cozC.x[1])
aC_analitik = np.sum(xs * mus) / np.sum(xs ** 2)
bosluk_C_analitik = np.mean((aC_analitik * xs - mus) ** 2) / (2 * v)
print(f"  kodlayıcı B: q = N(a x + c, s2): a = {aB:.6f}, c = {cB:.6f}, s2 = {s2B:.6f} "
      f"(sonsal: 0.4, -0.4, 0.2)")
print(f"  kodlayıcı C: q = N(a x, s2):     a = {aC:.6f}, s2 = {s2C:.6f} "
      f"(analitik a = {aC_analitik:.6f}, s2 = {v:.6f})")
elB, elC = -cozB.fun, -cozC.fun
print(f"  ortalama ELBO, kodlayıcı B           = {elB:.6f}, boşluk = {lp_ort - elB:.3e}")
print(f"  ortalama ELBO, kodlayıcı C           = {elC:.6f}, boşluk = {lp_ort - elC:.6f}")
print(f"  C'nin analitik amortizasyon boşluğu  = {bosluk_C_analitik:.6f}")
esik("kodlayıcı B boşluğu", lp_ort - elB, 1e-8)
esik("|C boşluğu - analitik|", abs(lp_ort - elC - bosluk_C_analitik), 1e-8)
esik("|a_C - analitik|", abs(aC - aC_analitik), 1e-5)

# ---------------------------------------------------------------- 6. EM
print("\n6. EM: aynı veri, s2x = 1 bilinir; başlangıç w = 0.5, b = 0")
w_t, b_t = 0.5, 0.0
lp_dizi, elbo_m_sonrasi = [], []
for t in range(50):
    lp_t = ln_px(xs, w_t, b_t, sg).sum()
    mq, vq = sonsal(xs, w_t, b_t, sg)                          # E adımı: q_n = sonsal
    el_t = elbo(xs, mq, vq, w_t, b_t, sg).sum()
    # M adımı: sum E_q[ln N(x | w z + b, 1)]'i w, b'ye göre en büyük yap (doğrusal regresyon)
    A = np.array([[np.sum(mq ** 2 + vq), np.sum(mq)], [np.sum(mq), Nv]])
    y = np.array([np.sum(xs * mq), np.sum(xs)])
    w_y, b_y = np.linalg.solve(A, y)
    el_yeni = elbo(xs, mq, vq, w_y, b_y, sg).sum()
    lp_yeni = ln_px(xs, w_y, b_y, sg).sum()
    if t < 4 or t == 49:
        print(f"  t = {t:2d}: w = {w_t:.4f}, b = {b_t:.4f}, ln p = {lp_t:.4f}, ELBO(E sonrası) = {el_t:.4f} "
              f"| M sonrası ELBO = {el_yeni:.4f} <= ln p = {lp_yeni:.4f}")
    assert abs(lp_t - el_t) < 1e-8 and el_yeni >= el_t - 1e-9 and lp_yeni >= el_yeni - 1e-9
    lp_dizi.append(lp_t); elbo_m_sonrasi.append(el_yeni)
    w_t, b_t = w_y, b_y
lp_dizi = np.array(lp_dizi)
esik("E adımından sonra |ln p - ELBO| (en büyük)", max(abs(ln_px(xs, w_t, b_t, sg).sum()
     - elbo(xs, *sonsal(xs, w_t, b_t, sg), w_t, b_t, sg).sum()), 0.0), 1e-8)
esik("ln p dizisinde en büyük düşüş (EM monotonluğu)", max(np.max(lp_dizi[:-1] - lp_dizi[1:]), 0.0), 1e-9)
print(f"  son: w^2 = {w_t ** 2:.4f}, b = {b_t:.4f};  MLE: w^2 = var(x) - 1 = {xs.var() - 1:.4f}, "
      f"b = ort(x) = {xs.mean():.4f}")
# sabit kötü q = önsel: ELBO'yu theta'ya göre en büyük yap -> w = 0, b = ort(x)
el_bas = elbo(xs, 0.0, 1.0, wg, bg, sg).sum(); lp_bas = ln_px(xs, wg, bg, sg).sum()
el_son = elbo(xs, 0.0, 1.0, 0.0, xs.mean(), sg).sum(); lp_son = ln_px(xs, 0.0, xs.mean(), sg).sum()
print(f"  sabit q = önsel: theta = (2, 1)  -> ELBO = {el_bas:.1f}, ln p = {lp_bas:.1f}")
print(f"                   theta = (0, {xs.mean():.3f}) -> ELBO = {el_son:.1f}, ln p = {lp_son:.1f}")
assert el_son > el_bas and lp_son < lp_bas

# ---------------------------------------------------------------- 7. Bit/boyut
print("\n7. Bit/boyut: kodlayıcı C, kova genişliği Delta = 0.25, D = 1")
kova = 0.25                                                     # Δ
xq = kova * np.round(xs / kova)                                 # ayrık veri (kova merkezi)
sd = np.sqrt(wg ** 2 + sg)
P = stats.norm.cdf((xq + kova / 2 - bg) / sd) - stats.norm.cdf((xq - kova / 2 - bg) / sd)
bit_ayrik = np.mean(-np.log2(P))
dugum, agirlik = np.polynomial.legendre.leggauss(16)            # u ~ U(-Δ/2, Δ/2) beklentisi
u = dugum * kova / 2; agirlik = agirlik / 2
xt = xq[:, None] + u[None, :]                                   # kuantalaması çözülmüş veri
bit_deq = np.mean((-ln_px(xt, wg, bg, sg) @ agirlik) - np.log(kova)) / np.log(2)
bit_elbo = np.mean((-elbo(xt, aC * xt, s2C, wg, bg, sg) @ agirlik) - np.log(kova)) / np.log(2)
Rb = 10
LK = np.empty(xt.shape + (Rb,))                                 # şekil (N, 16, Rb)
for j in range(Rb):                                             # bellek için tekrarlar tek tek
    z = aC * xt[..., None] + np.sqrt(s2C) * rng.standard_normal(xt.shape + (100,))
    lw = log_agirlik(xt[..., None], z, aC * xt[..., None], s2C, wg, bg, sg)
    LK[..., j] = logsumexp(lw, axis=-1) - np.log(100)
iwae_nok = -(LK.mean(axis=-1) @ agirlik) - np.log(kova)         # örnek başına nat
bit_iwae = iwae_nok.mean() / np.log(2)
se_iwae = (LK.std(axis=-1) @ agirlik).mean() / np.sqrt(Rb * Nv) / np.log(2)
print(f"  ayrık -log2 P(kova)                        = {bit_ayrik:.5f} bit/boyut")
print(f"  kuantalama çözme, tam -ln p(x~) - ln Delta  = {bit_deq:.5f}")
print(f"  IWAE (K = 100) sınırı                       = {bit_iwae:.5f} +- {se_iwae:.5f}")
print(f"  ELBO sınırı                                 = {bit_elbo:.5f}")
print(f"  sıra: ayrık <= çözme <= IWAE <= ELBO")
assert bit_ayrik <= bit_deq and bit_deq <= bit_iwae + 3 * se_iwae and bit_iwae <= bit_elbo
print(f"  MNIST örneği: -ELBO = 100 nat, D = 784 -> {100 / (784 * np.log(2)):.5f} bit/boyut")

# ---------------------------------------------------------------- Şekiller
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
mgrid = np.linspace(-1, 1.8, 300)
for s2, renk in [(0.05, "C2"), (0.2, "C0"), (1.0, "C1")]:
    ax[0].plot(mgrid, elbo(x0, mgrid, s2, w0, b0, s0), color=renk, label=f"ELBO, s² = {virgul(s2)}")
ax[0].axhline(lp0, color="k", ls="--", label=f"ln p(x) = {virgul(round(lp0, 3))}")
ax[0].axvline(mu0, color="gray", ls=":", lw=1)
ax[0].set_xlabel("q'nun ortalaması m"); ax[0].set_ylabel("nat"); ax[0].set_ylim(-5, -1.5)
ax[0].set_title("x = 1: ELBO(m, s²) ≤ ln p(x); eşitlik m = 0,4, s² = 0,2'de")
ax[0].legend(fontsize=8, loc="lower center")
for (ad, (ort, se)), renk in zip(list(iwae_sonuc.items())[:2], ["C1", "C2"]):
    ax[1].errorbar(Ks, ort, yerr=2 * se, marker="o", color=renk, label=virgul(ad.replace(", ", "; ")), capsize=3)
ax[1].axhline(lp0, color="k", ls="--", label="ln p(x)")
ax[1].set_xscale("log"); ax[1].set_xlabel("K (önem örneği sayısı)"); ax[1].set_ylabel(r"$\mathcal{L}_K$ (nat)")
ax[1].set_title("IWAE sınırı K arttıkça ln p(x)'e yaklaşır")
ax[1].legend(fontsize=8)
for eksen in (ax[0].xaxis, ax[0].yaxis, ax[1].yaxis):
    eksen.set_major_formatter(VIRGUL)
fig.tight_layout(); fig.savefig(CIKTI / "0002_elbo_iwae.png", dpi=120); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
tt = np.arange(len(lp_dizi))
ax[0].plot(tt, lp_dizi / Nv, "o-", color="C0", label=r"ln p(x; $\theta_t$) / N (E adımından sonra ELBO da bu)")
ax[0].plot(tt + 1, np.array(elbo_m_sonrasi) / Nv, "s", color="C1", label="M adımından sonra ELBO / N")
ax[0].axhline(ln_px(xs, np.sqrt(max(xs.var() - 1, 0)), xs.mean(), sg).mean(), color="k", ls="--",
              label="MLE'de ln p / N")
ax[0].set_xlim(-0.5, 20.5); ax[0].set_xlabel("EM turu t"); ax[0].set_ylabel("nat / örnek"); ax[0].set_title("EM: ln p hiç azalmaz")
ax[0].xaxis.set_major_locator(MaxNLocator(integer=True))
ax[0].legend(fontsize=8)
xg = np.linspace(xs.min(), xs.max(), 300)
mg, vg = sonsal(xg, wg, bg, sg)
ax[1].plot(xg, (aC * xg - mg) ** 2 / (2 * vg), color="C1", label="kodlayıcı C: N(a x, s²)")
ax[1].plot(xg, np.zeros_like(xg), color="C0", lw=2.5, zorder=3, label="kodlayıcı B: N(a x + c, s²)")
ax[1].hist(xs, bins=40, weights=np.full(Nv, 0.005), color="gray", alpha=0.3, label="veri (ölçekli histogram)")
ax[1].set_xlabel("x"); ax[1].set_ylabel("ln p(x) − ELBO (nat)")
ax[1].set_title("Amortizasyon boşluğu x'e göre"); ax[1].legend(fontsize=8)
ax[1].set_ylim(bottom=-0.05)                                    # B'nin y = 0 çizgisi eksenin üstünde görünsün
for eksen in (ax[0].yaxis, ax[1].xaxis, ax[1].yaxis):
    eksen.set_major_formatter(VIRGUL)
fig.tight_layout(); fig.savefig(CIKTI / "0002_em_amortizasyon.png", dpi=120); plt.close(fig)
print("\nŞekiller: cikti/0002_elbo_iwae.png, cikti/0002_em_amortizasyon.png")
```

**Çıktı** (bu makinede, birebir):

```
1. Elle örnek: x = 1, w = 2, b = 0, s2x = 1
  sonsal: ortalama 0.400000, varyans 0.200000
  ln p(x) = ln N(1; 0, 5) = -1.823657
  q                         yen.kurma  KL(q||p(z))       ELBO     boşluk  KL(q||sonsal)
  q1 = önsel N(0, 1)        -3.418939     0.000000  -3.418939   1.595281       1.595281
    |boşluk - KL(q||sonsal)|                           0.00e+00  (< 1e-12)  TAMAM
  q2 = N(0.5, 0.25)         -1.418939     0.443147  -1.862086   0.038428       0.038428
    |boşluk - KL(q||sonsal)|                           1.11e-16  (< 1e-12)  TAMAM
  q3 = sonsal N(0.4, 0.2)   -1.338939     0.484719  -1.823657  -0.000000       0.000000
    |boşluk - KL(q||sonsal)|                           2.22e-16  (< 1e-12)  TAMAM
  q2 enerji E_q[ln p(x,z)] = -2.587877, entropi H(q2) = 0.725791, toplam = -1.862086
  q1 = önsel N(0, 1)       E[r^2] = 1.821599, Var(r) = 0.821599, Var(r)/2 = 0.410799
  q2 = N(0.5, 0.25)        E[r^2] = 1.055215, Var(r) = 0.055215, Var(r)/2 = 0.027607

2. ln p(x): 1B'de sayısal integral, d boyutta önselden örnekleme
  quad ile ln p(x) = -1.823657489422, kapalı biçim = -1.823657489422
  |quad - kapalı biçim|                                2.22e-16  (< 1e-10)  TAMAM
  d boyut, 10000 önsel örneği: p_hat(x) = (1/N) sum_n p(x | z_n)
     d    ln p(x)   ln p_hat      fark       ESS
     1     -1.646     -1.676    -0.029    3319.1
     2     -3.749     -3.763    -0.014     709.2
     5    -12.683    -13.457    -0.774       3.4
    10    -24.468    -37.681   -13.213       1.7
    20    -41.484    -93.081   -51.597       1.1
    50   -112.222   -461.379  -349.157       1.0

3. ELBO özdeşlikleri (1000 rastgele model, x ve q)
  max |ln p - (ELBO + KL(q||sonsal))|                  4.55e-13  (< 1e-10)  TAMAM
  max |(yen.kurma - KL) - (enerji + entropi)|          2.49e-13  (< 1e-10)  TAMAM
  min (ln p - ELBO) = 5.038e-03  (>= 0 olmalı)
  ELBO, q = sonsal iken: max |ln p - ELBO|             2.13e-14  (< 1e-10)  TAMAM
  q2 için Monte Carlo ELBO (10^6 örnek) = -1.862016 +- 0.000306, kapalı = -1.862086
  |MC - kapalı| / SE                                   2.27e-01  (< 4)  TAMAM

4. IWAE: L_K = E[ln (1/K) sum omega_k], R = 200 000 tekrar
  q1 = önsel N(0, 1)
    K =    1: L_K = -3.429193 +- 0.007765, boşluk = 1.605536, K*boşluk = 1.60554  (Var(r)/2 = 0.41080)
    K =    2: L_K = -2.296526 +- 0.003262, boşluk = 0.472868, K*boşluk = 0.94574  (Var(r)/2 = 0.41080)
    K =    5: L_K = -1.933762 +- 0.001180, boşluk = 0.110104, K*boşluk = 0.55052  (Var(r)/2 = 0.41080)
    K =   10: L_K = -1.869816 +- 0.000712, boşluk = 0.046159, K*boşluk = 0.46159  (Var(r)/2 = 0.41080)
    K =   20: L_K = -1.845249 +- 0.000474, boşluk = 0.021591, K*boşluk = 0.43182  (Var(r)/2 = 0.41080)
    K =   50: L_K = -1.831946 +- 0.000291, boşluk = 0.008289, K*boşluk = 0.41443  (Var(r)/2 = 0.41080)
    K =  100: L_K = -1.827954 +- 0.000205, boşluk = 0.004297, K*boşluk = 0.42969  (Var(r)/2 = 0.41080)
    en büyük ardışık düşüş / SE = -11.20  (L_K artmalı; < 3 olmalı)
  L_1'in kapalı ELBO'dan farkı / SE                    1.32e+00  (< 4)  TAMAM
  K = 100: |K*boşluk - Var(r)/2| / (Var(r)/2)          4.60e-02  (< 0.15)  TAMAM
  q2 = N(0.5, 0.25)
    K =    1: L_K = -1.862811 +- 0.000686, boşluk = 0.039154, K*boşluk = 0.03915  (Var(r)/2 = 0.02761)
    K =    2: L_K = -1.839450 +- 0.000417, boşluk = 0.015793, K*boşluk = 0.03159  (Var(r)/2 = 0.02761)
    K =    5: L_K = -1.829392 +- 0.000245, boşluk = 0.005734, K*boşluk = 0.02867  (Var(r)/2 = 0.02761)
    K =   10: L_K = -1.826578 +- 0.000169, boşluk = 0.002920, K*boşluk = 0.02920  (Var(r)/2 = 0.02761)
    K =   20: L_K = -1.825198 +- 0.000119, boşluk = 0.001540, K*boşluk = 0.03080  (Var(r)/2 = 0.02761)
    K =   50: L_K = -1.824227 +- 0.000075, boşluk = 0.000569, K*boşluk = 0.02846  (Var(r)/2 = 0.02761)
    K =  100: L_K = -1.823925 +- 0.000053, boşluk = 0.000268, K*boşluk = 0.02679  (Var(r)/2 = 0.02761)
    en büyük ardışık düşüş / SE = -3.30  (L_K artmalı; < 3 olmalı)
  L_1'in kapalı ELBO'dan farkı / SE                    1.06e+00  (< 4)  TAMAM
  K = 100: |K*boşluk - Var(r)/2| / (Var(r)/2)          2.96e-02  (< 0.15)  TAMAM
  q3 = sonsal N(0.4, 0.2)
    K =    1: L_K = -1.823657 +- 0.000000, boşluk = 0.000000, K*boşluk = 0.00000  (Var(r)/2 = 0.00000)
    K =    2: L_K = -1.823657 +- 0.000000, boşluk = 0.000000, K*boşluk = 0.00000  (Var(r)/2 = 0.00000)
    K =    5: L_K = -1.823657 +- 0.000000, boşluk = 0.000000, K*boşluk = 0.00000  (Var(r)/2 = 0.00000)
    K =   10: L_K = -1.823657 +- 0.000000, boşluk = 0.000000, K*boşluk = 0.00000  (Var(r)/2 = 0.00000)
    K =   20: L_K = -1.823657 +- 0.000000, boşluk = -0.000000, K*boşluk = -0.00000  (Var(r)/2 = 0.00000)
    K =   50: L_K = -1.823657 +- 0.000000, boşluk = 0.000000, K*boşluk = 0.00000  (Var(r)/2 = 0.00000)
    K =  100: L_K = -1.823657 +- 0.000000, boşluk = 0.000000, K*boşluk = 0.00000  (Var(r)/2 = 0.00000)
  q = sonsal: max |L_K - ln p|                         2.22e-16  (< 1e-12)  TAMAM

5. Amortize çıkarım: veri w = 2, b = 1, s2x = 1, N = 2000
  ortalama ln p(x)                     = -2.238268
  örnek başına gradyan çıkışı: bütün x'lerde boşluk < 1e-6 için 116 adım (toplam 232000 güncelleme)
  kodlayıcı B: q = N(a x + c, s2): a = 0.400000, c = -0.400000, s2 = 0.200000 (sonsal: 0.4, -0.4, 0.2)
  kodlayıcı C: q = N(a x, s2):     a = 0.333064, s2 = 0.200000 (analitik a = 0.333064, s2 = 0.200000)
  ortalama ELBO, kodlayıcı B           = -2.238268, boşluk = 1.776e-15
  ortalama ELBO, kodlayıcı C           = -2.568466, boşluk = 0.330198
  C'nin analitik amortizasyon boşluğu  = 0.330198
  kodlayıcı B boşluğu                                  1.78e-15  (< 1e-08)  TAMAM
  |C boşluğu - analitik|                               6.11e-16  (< 1e-08)  TAMAM
  |a_C - analitik|                                     7.78e-09  (< 1e-05)  TAMAM

6. EM: aynı veri, s2x = 1 bilinir; başlangıç w = 0.5, b = 0
  t =  0: w = 0.5000, b = 0.0000, ln p = -7046.4171, ELBO(E sonrası) = -7046.4171 | M sonrası ELBO = -5393.6559 <= ln p = -4876.4951
  t =  1: w = 1.2678, b = 0.5140, ln p = -4876.4951, ELBO(E sonrası) = -4876.4951 | M sonrası ELBO = -4695.4244 <= ln p = -4615.0415
  t =  2: w = 1.5635, b = 0.6408, ln p = -4615.0415, ELBO(E sonrası) = -4615.0415 | M sonrası ELBO = -4564.2662 <= ln p = -4535.8574
  t =  3: w = 1.7294, b = 0.7272, ln p = -4535.8574, ELBO(E sonrası) = -4535.8574 | M sonrası ELBO = -4516.7100 <= ln p = -4504.7434
  t = 49: w = 2.0357, b = 1.0428, ln p = -4475.7617, ELBO(E sonrası) = -4475.7617 | M sonrası ELBO = -4475.7617 <= ln p = -4475.7617
  E adımından sonra |ln p - ELBO| (en büyük)           0.00e+00  (< 1e-08)  TAMAM
  ln p dizisinde en büyük düşüş (EM monotonluğu)       0.00e+00  (< 1e-09)  TAMAM
  son: w^2 = 4.1443, b = 1.0428;  MLE: w^2 = var(x) - 1 = 4.1443, b = ort(x) = 1.0428
  sabit q = önsel: theta = (2, 1)  -> ELBO = -10984.0, ln p = -4476.5
                   theta = (0, 1.043) -> ELBO = -6982.2, ln p = -6982.2

7. Bit/boyut: kodlayıcı C, kova genişliği Delta = 0.25, D = 1
  ayrık -log2 P(kova)                        = 5.22985 bit/boyut
  kuantalama çözme, tam -ln p(x~) - ln Delta  = 5.23062
  IWAE (K = 100) sınırı                       = 5.23924 +- 0.00088
  ELBO sınırı                                 = 5.70758
  sıra: ayrık <= çözme <= IWAE <= ELBO
  MNIST örneği: -ELBO = 100 nat, D = 784 -> 0.18402 bit/boyut

Şekiller: cikti/0002_elbo_iwae.png, cikti/0002_em_amortizasyon.png
```

**Çıktıyı oku.**

- **1. bölüm** elle örneğin bütün sayılarını verir; boşluk sütunu ile KL(*q*‖sonsal) sütunu aynıdır.
- **2. bölüm:** *d* = 5'te ESS 3,4'tür: 10 000 örnekten yalnız 3-4'ü işe yarar. *d* = 50'de tahmin 349 nat yanlıştır. Önsel, sonsaldan çok geniştir; örneklerin neredeyse hepsi *x*'i açıklamayan bölgeye düşer.
- **3. bölüm:** özdeşlikler 10⁻¹³ düzeyinde tutar. Monte Carlo ELBO kapalı biçimden 0,23 SE uzaktadır.
- **4. bölüm:** ℒ*K* her iki *q* için tekdüze artar. *q* önselken *K* = 1'de boşluk 1,6 nat, *K* = 100'de 0,0043 nat. *K*·boşluk küçük *K*'de formülden büyüktür (*K* = 2'de 0,946); *K* büyüdükçe 0,4108'e yaklaşır. *q* = sonsal iken bütün ağırlıklar *p*(*x*)'e eşittir; standart hata sıfırdır.
- **5. bölüm:** kodlayıcı B sonsalı tam bulur (0,4; −0,4; 0,2). C'nin *s*²'si yine 0,2'dir; yalnız ortalama yanlıştır. Amortizasyon boşluğu 0,330 nat/örnek.
- **6. bölüm:** E adımından sonra ELBO ln *p*'ye eşittir (aynı sayı). M sonrası ELBO ln *p*'nin altındadır: *θ* değişince sonsal değişti, sınır gevşedi. Bir sonraki E adımı onu yeniden sıkılaştırır (Şekil 4b, sol: testere dişi). Son satırlar: *q* sabitken ELBO 4002 nat artar, ln *p* 2506 nat düşer.
- **7. bölüm:** dört sayı beklenen sırada. Ayrık ile çözülmüş arasındaki fark küçüktür (0,0008 bit): kova genişliği √5 ≈ 2,24'lük standart sapmaya göre küçüktür, yoğunluk kova içinde neredeyse düzdür.

![Solda ELBO'nun q ortalamasına göre eğrileri ve ln p(x) çizgisi; sağda IWAE sınırının K'ye göre artışı](gorsel/k2-sek-04.png)

*Şekil 4a. Sol: *x* = 1 için ELBO'nun *q* ortalaması *m*'ye göre eğrisi; üç *s*² değeri. Yalnız *s*² = 0,2 eğrisi *m* = 0,4'te ln *p*(*x*)'e değer: sonsal. Sağ: IWAE sınırı ℒ*K*, hata çubukları ±2 SE. *q* önselken (turuncu) sınır *K* = 1'de çok gevşektir, *K* büyüdükçe kapanır.*

![Solda EM turlarında ln p ve ELBO; sağda iki kodlayıcı için amortizasyon boşluğunun x'e göre değişimi](gorsel/k2-sek-05.png)

*Şekil 4b. Sol: EM'in ilk 20 turu (örnek başına nat). Mavi daireler E adımından sonraki değerdir; o anda ELBO = ln *p*. Turuncu kareler M adımından sonraki ELBO'dur; aynı turun yeni ln *p*'sinin altında kalır. Kesikli çizgi en büyük olabilirlik değeri. Sağ: amortizasyon boşluğu (*ax* − *μ*(*x*))²/(2*v*). Kodlayıcı B her yerde sıfır. C'nin boşluğu *x* ≈ 6'da sıfır, sol kuyrukta 2 nat'tan büyük. Gri: verinin ölçekli histogramı.*

### Sık yapılan hatalar

**Hata 1: ELBO'yu ln p(x) sanmak.** Belirti: iki VAE ELBO ile karşılaştırılır; "ELBO'su yüksek olan daha iyi model" denir. Neden: ELBO = ln *p* − boşluk. Boşluk modele ve kodlayıcıya bağlıdır. Daha iyi kodlayıcılı ama daha kötü modelli bir VAE daha yüksek ELBO verebilir. Düzeltme: modelleri büyük *K*'li IWAE kestirimiyle karşılaştır (UDL §17.8.1). Raporda hangi sınırın kullanıldığını yaz.

**Hata 2: KL'nin yönünü ve hedefini karıştırmak.** Belirti: kodda KL(*p*(*z*)‖*q*) yazılır ya da "VAE kaybındaki KL sonsala olan uzaklıktır" denir. Neden: ELBO'daki KL, *q*'dan *önsele* doğrudur: `KL(q_ϕ (z|x)‖p(z))`. Sonsala olan `KL(q‖p_θ (z|x))` ise boşluktur; hiç hesaplanmaz. KL simetrik değildir; yön değişince formül değişir (*v*₁/*v*₂ yerine *v*₂/*v*₁). Düzeltme: Bölüm 6'daki biçim A'yı kullan; KL'yi elle örnekle denetle (*q*₂ için 0,443147).

**Hata 3: ln p̂\_K'yı yansız sanmak.** Belirti: değerlendirmede *K* = 10 örnekle ln(1/*K*) Σ *ω*ₖ hesaplanır ve "ln *p*(*x*)" diye raporlanır. Neden: `p̂_K` yansızdır ama logaritması değildir. Jensen: 𝔼[ln *p̂**K*] ≤ ln *p*. Boşluk Var(*r*)/(2*K*) mertebesindedir; kodda *q* önselken *K* = 10'da 0,046 nat. Düzeltme: *K*'yi büyüt, *K* ve 2*K* ile iki değer raporla; fark küçük değilse sınır yakınsamamıştır. Ortalamayı her zaman `logsumexp` ile al; ln almadan önce *ω*'yı üstel hâle getirmek taşar.

**Hata 4: Bit/boyutu yanlış ölçekle hesaplamak.** Belirti: bit/boyut negatif ya da yayımlanmış sayılardan çok farklı çıkar. Neden: (a) [0, 1]'e ölçeklenmiş sürekli yoğunlukta +*D* ln 256 düzeltmesi unutulur (Glow (2)); (b) ln yerine log₂ karışır; (c) *D* olarak kanal sayısı atlanır (32·32 yerine 32·32·3); (d) kayıp ortalama (mean) indirgemeyle hesaplanmışsa toplam beklenirken boyut başına sayı alınır. Düzeltme: bit/boyut = (−ℒtoplam − *D*ln Δ)/(*D*ln 2); *D*'yi açıkça yaz; elle örnekle denetle (MNIST, 100 nat → 0,184).

**Hata 5: θ'yı sabit, kötü bir q ile eğitmek.** Belirti: ELBO artar ama örnekler kötüleşir; kod çözücü *z*'yi yok saymaya başlar. Neden: sınır gevşekken *θ* boşluğu büyüterek ELBO'yu artırabilir (Bölüm 7). Kodun 6. bölümü: ELBO +4002 nat, ln *p* −2506 nat. Düzeltme: *ϕ*'yi *θ* ile birlikte güncelle; kodlayıcı geride kalıyorsa ona daha çok adım ver; Ders 0003'teki KL ısınmasını kullan.

**Hata 6: Amortizasyon boşluğunu model hatası sanmak.** Belirti: test kümesinde ELBO düşük; kod çözücü büyütülür, iyileşme olmaz. Neden: kötü olan model değil, kodlayıcı olabilir. Kodlayıcı, veride seyrek olan bölgelerde (kuyruklarda) kötü *q* verir: en küçük kareler ortalama boşluğu küçültür, seyrek noktaları feda eder (Şekil 4b, sağ: sol kuyruk). Eğitim dağılımı dışındaki *x*'lerde aynı sorun daha da büyür. Düzeltme: birkaç test noktasında *q*'yu kodlayıcının çıktısından başlatıp örnek başına eniyile; ELBO'nun ne kadar arttığına bak. Artış büyükse amortizasyon boşluğu büyüktür: kodlayıcının kapasitesini artır.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** ln *p*θ(*x*) − ℒ(θ, ϕ; *x*) tam olarak neye eşittir?

a) `KL(q_ϕ (z|x)‖ p(z))`

b) `KL(p_θ (z|x)‖ q_ϕ (z|x))`

c) `KL(q_ϕ (z|x)‖ p_θ (z|x))`

d) *q*'nun entropisi `H(q_ϕ (z|x))`

**Soru 2.** *θ* sabitken ELBO'yu *ϕ*'ye göre 0,3 nat artırdın. `ln p_θ (x)` ve boşluk ne olur?

a) `ln p_θ (x)` değişmez; boşluk 0,3 nat azalır.

b) `ln p_θ (x)` 0,3 nat artar; boşluk değişmez.

c) İkisi de 0,15 nat değişir.

d) `ln p_θ (x)` en az 0,3 nat artar; boşluk belirsizdir.

**Soru 3.** Bir *x* için `Var_q (r) = 0,8`. *K* = 200 örnekli IWAE sınırının ln *p*(*x*)'ten yaklaşık uzaklığı nedir?

a) 0,8 nat

b) 0,004 nat

c) 0,063 nat (√(0,8/200))

d) 0,002 nat

**Soru 4.** 32×32 RGB görüntülerde bir VAE'nin ortalama −ℒ'si (ayrık veri için düzeltilmiş) 2000 nat/görüntüdür. Bit/boyut için doğru ifade hangisidir?

a) 2000/(1024 ln 2) ≈ 2,818; bu ln *p*'nin tam değeridir.

b) 2000/(3072 ln 2) ≈ 0,939; bu bir üst sınırdır.

c) 2000/(3072 ln 2) ≈ 0,939; bu bir alt sınırdır.

d) 2000/3072 ≈ 0,651; bu bir üst sınırdır.

**Soru 5.** Doğrusal Gauss modelde kodlayıcı *q* = 𝒩(*ax*, *s*2) (sapmasız), veri ortalaması *b* = 1. Eğitimden sonra kalan boşluğun adı ve nedeni nedir?

a) Yaklaşıklık boşluğu: Gauss ailesi sonsalı içermez.

b) IWAE boşluğu: *K* = 1 kullanılmıştır.

c) Amortizasyon boşluğu: aile sonsalı içerir ama kodlayıcı fonksiyonu *μ*(*x*) = 0,4*x* − 0,4'ü temsil edemez.

d) Boşluk kalmaz: *s*² doğru öğrenildiği için sınır sıkıdır.

### Kendin yap

1. **Elle sonsal ve boşluk.** *w* = 1, *b* = 0, *σ*² = 1, *x* = 2. Kareye tamamlayarak sonsalı ve ln *p*(*x*)'i bul. *q* = 𝒩(0, 1) için ELBO'yu ve boşluğu hesapla. Boşluğun KL(*q*‖sonsal)'a eşit olduğunu göster. Kodun fonksiyonlarıyla (`elbo`, `ln_px`, `kl_gauss`) denetle.

**Cevap:**

(2 − *z*)² + *z*² = 2*z*² − 4*z* + 4 = 2(*z* − 1)² + 2. Sonsal 𝒩(1; 0,5) (kesinlik 2). Formülle: 1/*v* = 1 + 1 = 2, *μ* = 0,5·1·2 = 1. *p*(*x*) = 𝒩(2; 0, 2): ln *p* = −(1/2) ln(4*π*) − 4/4 = −1,265512 − 1 = −2,265512.

*q* = 𝒩(0, 1): yeniden kurma = −0,918939 − (2² + 1)/2 = −3,418939; KL = 0; ELBO = −3,418939. Boşluk = 1,153427. KL(𝒩(0, 1)‖𝒩(1; 0,5)) = 1/2[1/0,5 + 1/0,5 − 1 + ln 0,5] = 1/2[2 + 2 − 1 − 0,693147] = 1,153426. Eşit (son basamak yuvarlama).

```
print(ln_px(2.0, 1.0, 0.0, 1.0) - elbo(2.0, 0.0, 1.0, 1.0, 0.0, 1.0),
      kl_gauss(0.0, 1.0, *sonsal(2.0, 1.0, 0.0, 1.0)))   # ikisi de 1.153426...
```

1. **Dar *q* ve sonsuz varyans.** Elle örnekte (*μ* = 0,4, *v* = 0,2) *q* = 𝒩(0,4; 0,09) al. 𝔼*q*[*r*2] sonlu mu? Kodun `iwae` fonksiyonuyla *K* ∈ {1, 10, 100} için ℒ*K*'yi ve *K*·boşluğu ölç. Sonra *q* = 𝒩(0,4; 0,15) ile tekrarla. Farkı açıkla.

**Cevap:**

2*S* − *v* = 0,18 − 0,2 = −0,02 < 0: ∫ *π*²/*q* *dz*'deki üstel terimin *z*² katsayısı pozitiftir; integral ıraksar. Var(*r*) = ∞. ℒ*K* yine artar ve ln *p*'nin altında kalır (Önerme 1-2 varyans istemez), ama *K*·boşluk sabite yakınsamaz; tahminlerin SE'si güvenilmezdir: nadir büyük ağırlıklar ortalamayı sıçratır. *S* = 0,15 için 2*S* − *v* = 0,1, 𝔼[*r*2] = 0,15/√(0,2·0,1) = 1,060660, Var(*r*)/2 = 0,0303; *K*·boşluk bu sayıya yaklaşır. Ders: önem örneklemesinde öneri dağılımı hedeften geniş olmalıdır.

```
for S in [0.09, 0.15]:
    for K in [1, 10, 100]:
        L = iwae(1.0, 0.4, S, 2.0, 0.0, 1.0, K, 200_000)
        print(S, K, L.mean(), L.std() / np.sqrt(L.size), K * (lp0 - L.mean()))
```

1. **Ölçekten bağımsız bit/boyut.** 8 bitlik 28×28 gri görüntüler [0, 1]'e ölçeklenir ve kuantalaması çözülür. Bir modelin ortalama −ln *p*(*x̃*)'i −2500 nat/görüntüdür. Bit/boyutu hesapla. Aynı veri [−1, 1]'e ölçeklenseydi −ln *p*(*x̃*) kaç olurdu? Bit/boyut değişir mi? **Cevap:**  Δ = 1/256, *D* = 784. Düzeltme −*D* ln Δ = 784 ln 256 = 4347,42 nat. Bit/boyut = (−2500 + 4347,42)/(784 ln 2) = 1847,42/543,43 = 3,3996. Negatif −ln *p* bir hata değildir: [0, 1]'deki yoğunluk 1'den büyük olabilir. [−1, 1]'de her eksen 2 kat uzar. Değişken değişimi: yoğunluk boyut başına 2 kat küçülür; −ln *p* *D* ln 2 = 543,43 nat artar: −1956,57. Kova genişliği Δ = 2/256; düzeltme 784 ln 128 = 3803,99. Bit/boyut = (−1956,57 + 3803,99)/543,43 = 3,3996. Değişmez: doğru düzeltmeyle bit/boyut ölçekten bağımsızdır. Ayrık bir sayıyı (kova olasılığı) ölçer. Değişken değişimi Ders 0005'te türetilir.

**Medium yazısı fikri.** Başlık: "ELBO'nun boşluğu: VAE'nin size söylemediği sayı". Üç şekil: (1) Şekil 2 gibi ln *p*, ELBO ve KL boşluğu; (2) Şekil 4a sağ gibi IWAE'nin *K* ile kapanışı; (3) Şekil 3 gibi yaklaşıklık ve amortizasyon boşluklarının ayrımı. Doğrusal Gauss modelde her sayının kapalı biçimle doğrulanması yazının omurgası olur.

## Konu 3: Yeniden parametreleme ve VAE eğitimi

### Önce hatırla

Önceki derslerden üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 ([Ders 6.1, Konu 2](0002-vae-elbo-turetmesi.html)): `ln p_θ (x) = ELBO + KL(q_ϕ (z|x)‖ p_θ (z|x))`. ELBO'yu *ϕ*'ye göre artırmak neyi değiştirir?

**Soru 2.** Soru 2 ([Ders 6.1, Konu 2](0002-vae-elbo-turetmesi.html)): ELBO'nun "yeniden kurma − önsel KL" biçimini yaz. Hangi terim örnekleme ister?

**Soru 3.** Soru 3 ([Aşama 1, Ders 6.2, Konu 1](../../asama-1/lessons/0006-bilgi-kurami-entropi-kl.html)): KL sapması neden negatif olamaz? KL(*q*‖*p*) = 0 ne zaman olur?

### Neden gerekli

Ders 6.1, Konu 2'de ELBO'yu türettik. Şimdi onu bir sinir ağıyla *eniyilemek* istiyoruz. Bunun için ELBO'nun hem kod çözücü parametresi *θ*'ya hem kodlayıcı parametresi *ϕ*'ye göre gradyanı gerekir.

- *θ*'ya göre gradyan kolaydır. Beklenen değer `q_ϕ` altında alınır; `q_ϕ` *θ*'ya bağlı değildir. Gradyan beklenen değerin içine doğrudan girer.
- *ϕ*'ye göre gradyan zordur. Beklenen değeri aldığımız *dağılımın kendisi* *ϕ*'ye bağlıdır. Örnek çekme işleminin türevi yoktur; otomatik türev (automatic differentiation) örneklemenin içinden geçemez ([Aşama 3, Ders 6.1, Konu 5](../../asama-3/lessons/0005-otomatik-turev-sifirdan.html)).

Bu dersin çözümü yeniden parametreleme hilesidir (reparameterization trick). Kingma ve Welling'in Auto-Encoding Variational Bayes (AEVB) makalesi bu hileyle VAE eğitimini sıradan geri yayılıma (backpropagation) indirdi. Aynı hile difüzyonda (*x*ₜ = √(*ᾱ*ₜ) *x*₀ + √(1 − *ᾱ*ₜ) *ε*, Ders 6.2, Konu 1) ve Stable Diffusion'ın otokodlayıcısında (Ders 6.5) tekrar karşımıza çıkar. Bu dersin VAE'si Ders 6.4'te gizil uzay olarak yeniden kullanılır.

### Sezgi

Gradyanı tahmin etmenin iki yolu var.

- **Skor fonksiyonu (REINFORCE):** örnek çek, *f*'nin *değerine* bak. Değer büyükse o örneği daha olası yapacak yöne it. *f*'nin eğimini kullanmaz; yalnız "iyi mi kötü mü" bilgisini kullanır. Bu bilgi gürültülüdür.
- **Yeniden parametreleme:** rastgeleliği dışarı al. *ε*'yi sabit bir dağılımdan çek; *z* = *μ* + *σε* deterministik bir katmandır. Şimdi *f*'nin *z*'ye göre *eğimini* zincir kuralıyla (chain rule) *μ* ve *σ*'ya taşı.

![Yeniden parametrelemeden önce ve sonra hesap grafı](gorsel/k3-sek-01.png)

*Şekil 1. Üstte *z* bir örnekleme düğümüdür; geri yayılım *μ* ve *σ*'ya ulaşamaz. Altta *ε* parametresiz bir dalda çekilir; *z* toplama ve çarpmadır, türevi vardır (AEVB §2.4; UDL Şekil 17.11).*

REINFORCE neden gürültülüdür? *f*'ye bir sabit *c* ekle. Gerçek gradyan değişmez. Ama REINFORCE kestiricisi her örnekte *c*· (skor) kadar oynar. VAE'de *f* = ln *p*(*x*|*z*) tipik olarak −100 nat civarındadır. Bu dev sabit, işareti rastgele bir çarpanla çarpılır. Yeniden parametreleme ise yalnız eğime bakar; sabit eğimde görünmez.

### Matematik: adım adım

**Gösterim.** AEVB makalesinin kuralını kullanırız: *ϕ* kodlayıcının (varyasyonel) parametresi, *θ* kod çözücünün (üretken) parametresi. *J* gizil boyut, *D* piksel sayısı. UDL Bölüm 17 harfleri tersine kullanır (kodlayıcı *θ*, kod çözücü *ϕ*); kitaba bakarken buna dikkat et.

#### 1. Sorun: beklenen değerin gradyanı

ELBO'nun tek gözlemli biçimi (AEVB denklem (3); UDL denklem 17.18):

![Formül: \mathcal L(\theta, \phi; x) = \mathbb E_{q_\phi(z|x)}\big[\ln p_\theta(x|z)\big] - \mathrm{KL}\big(q_\phi(z|x)\,\|\,p(z)\big)](gorsel/k3-form-01.png)

Genel biçimde soru şudur: *f* *ϕ*'ye bağlı değil, dağılım *ϕ*'ye bağlı. Şunu hesapla:

![Formül: \nabla_\phi\, \mathbb E_{q_\phi(z)}[f(z)] = \nabla_\phi \int q_\phi(z)\, f(z)\, dz](gorsel/k3-form-02.png)

*θ*'ya göre gradyanda sorun yoktur: ∇θ 𝔼*q*ϕ[ln *p*θ(*x*|*z*)] = 𝔼*q*ϕ[∇θln *p*θ(*x*|*z*)]. Dağılım *θ*'ya bağlı olmadığı için türev integralin içine girer ve sıradan Monte Carlo ortalamasıyla tahmin edilir. Zorluk yalnız *ϕ*'dedir.

#### 2. Skor fonksiyonu (REINFORCE) kestiricisinin türetmesi

Varsayımlar: `q_ϕ (z)` *ϕ*'ye göre türevlenebilir; türev ile integral yer değiştirebilir (baskın yakınsama koşulu); *f* *ϕ*'ye bağlı değil. *f*'nin türevlenebilir olması *gerekmez*.

![Türetme kartı: 2. Skor fonksiyonu (REINFORCE) kestiricisinin türetmesi](gorsel/k3-tur-01.png)

*Türetme kartı: Skor fonksiyonu (REINFORCE) kestiricisinin türetmesi (adımlar numaralı).*

Bu formül AEVB §2.2'de "naif Monte Carlo gradyan kestiricisi" olarak geçer; makale varyansının "çok yüksek" olduğunu ve pratikte kullanılamadığını yazar. UDL bunu Problem 17.5'te (denklem 17.34) REINFORCE ya da skor fonksiyonu kestiricisi diye adlandırır. `∇_ϕ ln q_ϕ` terimine *skor* (score) denir.

**Skorun ortalaması sıfırdır.** 𝔼*q*[∇ϕln *q*ϕ] = ∫∇ϕ*q*ϕ *dz* = ∇ϕ∫*q*ϕ *dz* = ∇ϕ1 = 0. Sonuç: *f* yerine *f* − *b* kullanırsan (*b* sabit) ortalama değişmez; varyans değişir. Bu *b*'ye taban çizgisi (baseline) ya da kontrol değişkeni (control variate) denir. AEVB §4 bu yönde önceki bir çalışmayı anar.

**Gauss için skor.** Tek boyut, *q*(*z*) = 𝒩(*z*; μ, σ2), ln *q* = −(1/2) ln(2*π*) − ln *σ* − ((*z* − *μ*)²)/2*σ*². *z* = *μ* + *σε* yazarak:

![Formül: \frac{\partial \ln q}{\partial \mu} = \frac{z-\mu}{\sigma^2} = \frac{\epsilon}{\sigma}, \qquad \frac{\partial \ln q}{\partial \sigma} = -\frac{1}{\sigma} + \frac{(z-\mu)^2}{\sigma^3} = \frac{\epsilon^2 - 1}{\sigma}](gorsel/k3-form-03.png)

Kodlayıcı *s* = ln *σ*² çıkarır (bölüm 6). O zaman ln *q* = −(1/2) ln(2*π*) − *s*/2 − (((*z* − *μ*)²)/2)*e*⁻ˢ ve ∂ln *q*/∂*s* = −1/2 + (((*z* − *μ*)²)/2)*e*⁻ˢ = (*ε*² − 1)/2.

#### 3. Yüksek varyansın nedeni: kapalı biçimde hesap

Örnek: *f*(*z*) = *z*² + *c*, *z* ∼ 𝒩(μ, σ2). Gerçek değer 𝔼[*f*] = μ2 + σ2 + *c*, gerçek gradyan ∂/∂*μ* = 2*μ*. Tek örnekli REINFORCE: *ĝ* = (*z*² + *c*) *ε*/*σ*.

Gerekli momentler: 𝔼[ε2] = 1, 𝔼[ε4] = 3, 𝔼[ε6] = 15; tek momentler sıfır.

![Türetme kartı: 3. Yüksek varyansın nedeni: kapalı biçimde hesap](gorsel/k3-tur-02.png)

*Türetme kartı: Yüksek varyansın nedeni: kapalı biçimde hesap (adımlar numaralı).*

*μ* = 1, *σ* = 0,5 için: *c* = 0'da (1 + 4,5 + 0,9375)/0,25 − 4 = 21,75. *c* = −100'de 21,75 + 40 000 − 1400 = 38 621,75.

Yeniden parametreleme kestiricisi (bölüm 4) *ĝ* = 2*z* = 2(*μ* + *σε*)'dir. Varyansı 4*σ*² = 1'dir ve *c*'ye bağlı değildir. Oran *c* = 0'da yaklaşık 22, *c* = −100'de yaklaşık 38 600'dür.

> **Sonuç: REINFORCE varyansı.** REINFORCE *f*'nin yalnız değerini kullanır. *f*'deki sabit kayma *c* varyansa *c*²/*σ*² + 2*c*(*μ*² + 3*σ*²)/*σ*² ekler. |*c*| büyükken *c*2/σ2 = *c*2 𝔼[(∂ln *q*/∂μ)2] terimi baskındır. Küçük negatif *c* varyansı azaltabilir (*c* = −1'de 21,75 → 11,75). VAE'de ln *p*(*x*|*z*) yüzlerce nat büyüklüğündedir; varyans bu yüzden dev olur. Taban çizgisi *c*'yi kısmen yok eder ama *f*'nin *z* ile değişen kısmı kalır.

#### 4. Yeniden parametreleme: gradyan beklenen değerin içine girer

AEVB §2.3 (denklem (4)) ve §2.4'ün kurgusu: *z*'yi *ϕ*'den bağımsız bir gürültüyle ve türevlenebilir bir dönüşümle yaz, `z = g_ϕ (ε, x)`, *ε* ∼ *p*(*ε*) (AEVB denklem (4)). Gauss için `g_ϕ (ε, x) = μ_ϕ (x) + σ_ϕ (x)⊙ε`, ε ∼ 𝒩(0, *I*); ⊙ eleman eleman çarpımdır (AEVB §3; UDL denklem 17.25).

![Türetme kartı: 4. Yeniden parametreleme: gradyan beklenen değerin içine girer](gorsel/k3-tur-03.png)

*Türetme kartı: Yeniden parametreleme: gradyan beklenen değerin içine girer (adımlar numaralı).*

Örnek: *f*(*z*) = *z*². `ĝ_μ = 2z`, 𝔼 = 2μ ✓. `ĝ_σ = 2zε = 2με + 2σε^2`, 𝔼 = 2σ ✓ (gerçek: ∂(*μ*² + *σ*²)/∂*σ* = 2*σ*).

AEVB §2.4 bu hilenin kullanılabildiği üç aileyi sayar: ters birikimli dağılım fonksiyonu (CDF) hesaplanabilen dağılımlar, konum-ölçek aileleri (Gauss, Laplace, Student-t …) ve bunların bileşimleri (log-normal, Gamma …). Ayrık bir *z* için bu hile doğrudan çalışmaz; bölüm 11'deki VQ-VAE bu yüzden başka bir yol kullanır.

#### 5. Köşegen Gauss ile standart normal arasındaki KL (kapalı biçim)

*q* = 𝒩(μ, diag(σ1², …, σ*J*2)), *p* = 𝒩(0, *I*).

![Türetme kartı: 5. Köşegen Gauss ile standart normal arasındaki KL (kapalı biçim)](gorsel/k3-tur-04.png)

*Türetme kartı: Köşegen Gauss ile standart normal arasındaki KL (kapalı biçim) (adımlar numaralı).*

![Formül: \mathrm{KL}\big(q_\phi(z|x)\,\|\,\mathcal N(0,I)\big) = \frac12 \sum_{j=1}^{J}\big(\mu_j^2 + \sigma_j^2 - 1 - \ln\sigma_j^2\big)](gorsel/k3-form-04.png)

Bu, AEVB Ek B'deki sonucun eksi işaretlisidir (makale −KL'yi yazar) ve AEVB denklem (10)'daki ilk terimdir. UDL denklem 17.24 genel kovaryanslı biçimi verir: (1/2)(Tr[Σ] + *μ*ᵀ*μ* − *J* − ln det Σ). Köşegen Σ'da Tr Σ = Σⱼ *σ*ⱼ² ve ln det Σ = Σⱼ ln *σ*ⱼ² olur; iki formül aynıdır.

**Denetim.** Her terim ≥ 0'dır: *μ*ⱼ² ≥ 0 ve *u* − 1 − ln *u* ≥ 0 (*u* = *σ*ⱼ² > 0; ln *u* ≤ *u* − 1). Sıfır yalnız *μ*ⱼ = 0, *σ*ⱼ = 1'de olur. Bir boyutun KL'si sıfırsa o boyut önselin aynısıdır; girdi hakkında bilgi taşımaz.

#### 6. Kodlayıcı neden ln *σ*² çıkarır?

- **Kısıtsız çıktı.** *σ*² > 0 olmalı. Doğrusal katmanın çıktısı her gerçek sayı olabilir. *s* = ln σ2 ∈ ℝ çıkarıp `σ = e^(s/2)` yazınca pozitiflik kendiliğinden sağlanır. Kırpma ya da ceza gerekmez.
- **Ölçek aralığı.** Eğitilmiş bir VAE'de etkin boyutların *σ*'sı 1'in çok altına iner; çöken boyutlarınki 1'de kalır. Logaritma bu çok katlı aralığı dar bir sayı aralığına çevirir.
- **KL'de doğrudan görünür.** KL formülü ln *σ*ⱼ² içerir. Ağ *s* verirse ln hesabı ve ln 0 riski ortadan kalkar: (1/2)(*μ*² + *e*ˢ − 1 − *s*).
- **Gradyan iyi davranır.** `∂ KL_j/∂s_j = (1/2)(e^(s_j) − 1)`. *σ* parametresiyle ∂ KLⱼ/∂*σ*ⱼ = *σ*ⱼ − 1/*σ*ⱼ olur; *σ* → 0'da patlar.

AEVB Ek C.2 (denklem (12)) Gauss MLP'yi tam böyle kurar: *μ* = *W*₄*h* + *b*₄, ln *σ*² = *W*₅*h* + *b*₅.

#### 7. Kod çözücü olabilirliği: Bernoulli → ikili çapraz entropi

Piksel *x*ᵢ ∈ {0, 1}, kod çözücü her piksel için *y*ᵢ = sigmoid(*a*ᵢ) ∈ (0, 1) verir; *a*ᵢ logit'tir. Pikseller *z* verildiğinde bağımsız varsayılır:

![Formül: \ln p_\theta(x|z) = \sum_{i=1}^{D}\big[x_i \ln y_i + (1-x_i)\ln(1-y_i)\big]](gorsel/k3-form-05.png)

Bu AEVB Ek C.1 denklem (11)'dir. Sağ taraf ikili çapraz entropinin (binary cross-entropy, BCE) eksi işaretlisidir. Yani `−ln p_θ (x|z) = BCE(x, y)`, toplam biçiminde. Kodda `binary_cross_entropy_with_logits` kullanırız; sigmoid ve ln'yi birlikte, taşmasız hesaplar.

**Gri tonlu MNIST.** MNIST pikselleri [0, 1] aralığında gri değerlerdir, ikili değildir. BCE yine *y* = *x*'te en küçük olur ve iyi yeniden kurma verir. Ama *x*ᵢ ∈ (0, 1) için Bernoulli formülü normalize bir yoğunluk değildir. Bu yüzden derste raporlanan "nat" değerleri gerçek bir ln *p*(*x*) sınırı değildir; yalnız modeller arası karşılaştırma içindir.

#### 8. Gauss kod çözücü → MSE; sabit varyans bir ağırlıktır

Kod çözücü ortalama `x̂_θ (z)` verir, varyans sabit *σ*ₓ² olsun: *p*θ(*x*|*z*) = 𝒩(*x*; *x̂*θ(*z*), σ*x*2*I*).

![Türetme kartı: 8. Gauss kod çözücü → MSE; sabit varyans bir ağırlıktır](gorsel/k3-tur-05.png)

*Türetme kartı: Gauss kod çözücü → MSE; sabit varyans bir ağırlıktır (adımlar numaralı, sonuç kutusu en altta).*

AEVB Ek C.2 kod çözücünün varyansı da öğrenmesine izin verir (ln *σ*² = *W*₅*h* + *b*₅). O durumda ağırlık sabit değildir; model kendi gürültü düzeyini bulur.

#### 9. Tek örnekli Monte Carlo ELBO kaybının tam yazımı

Mini-batch {*x*⁽ⁱ⁾}ᵢ₌₁ᴮ, her görüntü için tek gürültü ε(*i*) ∼ 𝒩(0, *I**J*) (*S* = 1). Kodlayıcı `(μ^((i)), s^((i))) = Enc_ϕ (x^((i)))`, `σ^((i)) = e^(s^((i))/2)`. Kayıp:

![Formül: L(\theta,\phi) = \frac{1}{B}\sum_{i=1}^{B}\Bigg[\underbrace{\sum_{d=1}^{D}\mathrm{BCE}\big(x^{(i)}_d,\ \mathrm{sigmoid}(a_d)\big)}_{-\ln p_\theta(x^{(i)}|z^{(i)})} + \beta\cdot\underbrace{\frac12\sum_{j=1}^{J}\Big(\big(\mu^{(i)}_j\big)^2 + e^{s^{(i)}_j} - 1 - s^{(i)}_j\Big)}_{\mathrm{KL}}\Bigg]](gorsel/k3-form-06.png)

Burada `a = Dec_θ (z^((i)))` ve *z*⁽ⁱ⁾ = *μ*⁽ⁱ⁾ + *σ*⁽ⁱ⁾⊙*ε*⁽ⁱ⁾. Standart VAE'de *β* = 1'dir; bu durumda *L* eksi ELBO'nun yansız kestiricisidir (KL kapalı biçimde, yeniden kurma tek örnekle). Bu AEVB denklem (7)'deki ℒ̃*B* kestiricisi, *S* = 1 ile (makalede *L* = 1) denklem (10)'dur; UDL denklem 17.23 aynı tek örnekli yaklaşımı yazar.

- **Toplam, ortalama değil.** Pikseller ve gizil boyutlar *toplanır*. Görüntü başına ortalama yalnız batch üzerinden alınır. Piksellerin ortalamasını alırsan yeniden kurma *D* = 784 kat küçülür; bu örtük olarak *β* = 784 demektir.
- ***N*/*M* çarpanı.** AEVB denklem (8) mini-batch toplamını *N*/*M* ile ölçekleyerek bütün veri kümesinin sınırını tahmin eder. Biz batch ortalaması alırız; fark yalnız sabit bir çarpandır, öğrenme oranına karışır.
- ***S* = 1 yeterli.** AEVB Algoritma 1 ve §2.3: batch yeterince büyükse (makalede *M* = 100) görüntü başına tek örnek yeterlidir.

#### 10. β-VAE, sonsal çöküşü, KL ısınması, bulanıklık

**β-VAE.** UDL §17.8.4 (denklem 17.30) KL terimini *β* ile ağırlıklandırır: ln *p*(*x*|*z*\*) − *β*·KL(*q*(*z*|*x*)‖*p*(*z*)). *β* > 1 sonsalı önsele, yani bağımsız boyutlu bir Gauss'a doğru iter. Bu, gizil boyutların birbirinden ayrılmasını (disentanglement) teşvik eder. Bedeli: kodlayıcı daha az bilgi geçirebilir; yeniden kurma bulanıklaşır. `β < 1` tersini yapar: keskin yeniden kurma, ama sonsallar önselden uzaklaşır. Önselden çekilen *z* kod çözücünün hiç görmediği bölgelere düşebilir ve örnekler bozulur. *β* ≠ 1 iken kayıp artık ELBO değildir.

**Bilgi bakışı.** Her boyutun KL'si o boyutun taşıdığı bilginin bir ölçüsüdür (nat). *β* her nat için ödenen fiyattır. Fiyat artınca model yalnız yeniden kurmayı en çok düşüren birkaç boyuta bilgi koyar; diğerlerini önsele bırakır.

**Sonsal çöküşü (posterior collapse).** UDL'nin tanımıyla: kodlayıcı her girdide önseli tahmin eder, `q_ϕ (z|x) ≈ p(z)`. Belirtiler:

- KL terimi sıfıra yakındır (tümüyle ya da çoğu boyutta).
- *μ*ⱼ(*x*) girdiye göre değişmez. Ölçü: *etkin boyut* sayısı, Var*x*(𝔼*q*[*z**j*])>0,01 olan boyutlar.
- Kod çözücünün çıktısı *z*'ye bağlı değildir; farklı *z*'ler aynı "ortalama görüntüyü" verir.

Neden olur? Eğitimin başında kod çözücü *z*'yi kullanmayı bilmez. KL terimi ise hemen ceza keser. En kolay yol *q* = *p* yapıp KL'yi sıfırlamaktır. Güçlü kod çözücü (otoregresif) *z* olmadan da iyi yeniden kurabiliyorsa bu durum kalıcı olur.

**KL ısınması (KL annealing).** UDL'nin bölüm notları (Bowman ve ark. 2015): KL ağırlığını 0'dan başlatıp eğitim boyunca yavaşça 1'e çıkar. Başta model saf bir otokodlayıcı gibi *z*'yi kullanmayı öğrenir; ceza sonra gelir. Bizim deneyde `β_t = min(1, t/T_(ısınma))`, `T_(ısınma)` = 3 epoch.

**Bulanıklığın nedeni.** Kod çözücü pikselleri bağımsız modeller. Sabit *z* için Gauss kod çözücünün kaybı 𝔼‖*x* − *x̂*‖2'dir. *x̂*'e göre türev al ve sıfırla: −2 𝔼[*x* − *x̂*] = 0 ⇒ *x̂* = 𝔼[*x*|*z*]. Bernoulli için aynı türetme *y**i* = 𝔼[*x**i*|*z*] verir. Sonsallar örtüşür; aynı *z* birkaç farklı görüntüden gelebilir (örneğin biraz sola ve biraz sağa yatık iki "1"). Eniyi çıktı bunların *ortalamasıdır*: bulanık bir görüntü. UDL §17.8.2 ve bölüm notu (Zhao ve ark.) iki nedeni sayar: Gauss gürültü modeli ve varyasyonel yaklaşımın kusurlu sonsalı. *β* büyüdükçe sonsallar genişler, örtüşme artar, bulanıklık artar.

#### 11. VQ-VAE: kod kitabı, düz geçirgen gradyan, taahhüt kaybı

VQ-VAE (van den Oord ve ark. 2017; UDL bölüm notlarında anılır) sürekli Gauss gizil yerine *ayrık* bir gizil kullanır.

![VQ-VAE: kodlayıcı, en yakın kod, kod çözücü ve gradyan kopyalama](gorsel/k3-sek-02.png)

*Şekil 2. VQ-VAE. İleri geçişte *z*ₑ en yakın kod vektörüyle değiştirilir. Geri geçişte argmin atlanır; kod çözücüden gelen gradyan doğrudan kodlayıcıya gider. Kod kitabı ayrı bir kayıp terimiyle öğrenilir.*

![Türetme kartı: 11. VQ-VAE: kod kitabı, düz geçirgen gradyan, taahhüt kaybı](gorsel/k3-tur-06.png)

*Türetme kartı: VQ-VAE: kod kitabı, düz geçirgen gradyan, taahhüt kaybı (adımlar numaralı).*

Neden çöküş azalır? KL sabit ln *K*'dir; *q*'yu önsele itecek bir ceza yoktur. Bu, UDL'nin bölüm notunda ayrık gizilin bir gerekçesi olarak geçer. Latent difüzyonda (Ders 6.5) "VQ düzenlileştirmesi" bu yapıyı kullanır.

### Elle örnek

#### A. İki kestirici, iki örnek

*f*(*z*) = *z*², *μ* = 1, *σ* = 0,5. Gerçek gradyanlar: ∂/∂*μ* = 2*μ* = 2, ∂/∂*σ* = 2*σ* = 1. İki gürültü: *ε* = (0,6; −1,2).

- *z* = *μ* + *σε*: 1 + 0,5·0,6 = 1,3 ve 1 − 0,5·1,2 = 0,4.
- *f*(*z*): 1,69 ve 0,16.

![Tablo](gorsel/k3-tab-01.png)

**Okuma.** İki örnekle iki kestirici de hatalıdır; ikisi de yansızdır, yani çok örnekte doğru değere gider. Ama REINFORCE'un *σ* tahmini işaretini bile yanlış bulur. İki örnekte yeniden parametreleme *μ* için hep doğru yöndedir: 2*z* > 0 çünkü *z* > 0. REINFORCE'un *μ* tahmininin işareti *ε*'nin işaretine bağlıdır.

#### B. KL kapalı biçimi

*μ* = (1; 0), *σ*² = (0,5; 2).

- Boyut 1: (1/2)(1 + 0,5 − 1 − ln 0,5) = (1/2)(0,5 + 0,693147) = 0,596574.
- Boyut 2: (1/2)(0 + 2 − 1 − ln 2) = (1/2)(1 − 0,693147) = 0,153426.
- Toplam: 0,596574 + 0,153426 = 0,75. ln 2 terimleri birbirini götürür; sonuç tam 3/4'tür.

#### C. Bernoulli ve Gauss olabilirliği

- Bernoulli: *x* = (1; 0), *y* = (0,8; 0,3). ln *p* = ln 0,8 + ln(1 − 0,3) = −0,223144 − 0,356675 = −0,579818. BCE = 0,579818.
- Gauss: *x* = (0,9; 0,1; 0,5), *x̂* = (0,7; 0,2; 0,5). SSE = 0,04 + 0,01 + 0 = 0,05.  *σ*ₓ² = 1: ln *p* = −(3/2) ln(2*π*) − 0,05/2 = −2,756816 − 0,025 = −2,781816. Eşdeğer KL ağırlığı *β* = 2. *σ*ₓ² = 0,1: ln(0,2*π*) = ln 0,628319 = −0,464708. ln *p* = −3/2·(−0,464708) − 0,05/0,2 = 0,697062 − 0,25 = 0,447062. Yoğunluk 1'den büyük olabilir; ln *p* > 0 hata değildir. Eşdeğer *β* = 0,2. Varyans 10 kat küçülünce aynı SSE 10 kat ağır basar.

#### D. VQ: en yakın kod ve gradyanlar

Kod kitabı *e*₀ = (0; 0), *e*₁ = (1; 1), *e*₂ = (2; 0). Kodlayıcı çıktısı *z*ₑ = (0,9; 0,7). Yeniden kurma kaybı yerine basit bir hedef: `L_yk = ‖z_q − h‖^2`, *h* = (1,5; 0,5).

- Uzaklık kareleri: *e*₀: 0,81 + 0,49 = 1,30. *e*₁: 0,01 + 0,09 = 0,10. *e*₂: 1,21 + 0,49 = 1,70. En yakın *k* = 1, `z_q = (1; 1)`.
- `∂L_yk/∂z_q = 2(z_q − h) = 2(−0,5; 0,5) = (−1; 1)`. Düz geçirgen: `∂L_yk/∂z_e = (−1; 1)`.
- Kod kitabı kaybı ‖sg[*z*ₑ] − *e*₁‖²: ∂/∂*e*₁ = 2(*e*₁ − *z*ₑ) = 2(0,1; 0,3) = (0,2; 0,6). Gradyan inişi *e*₁'i *z*ₑ'ye doğru çeker.
- Taahhüt kaybı 0,25‖*z*ₑ − sg[*e*₁]‖²: ∂/∂*z*ₑ = 0,5(*z*ₑ − *e*₁) = (−0,05; −0,15). Gradyan inişi *z*ₑ'yi *e*₁'e doğru çeker.

Kodun 1. bölümü bu dört örneği sayıyla doğrular.

### Kod

Dosya: `asama-6/kod/0003_vae_egitim.py`. Altı bölüm: (1) elle örneklerin doğrulanması, (2) 1B oyuncakta iki kestiricinin varyansı, (3) MNIST'te gizil boyut 2 ve 16 ile evrişimli VAE, (4) eğitilmiş VAE'de iki kestiricinin varyansı, (5) *β* taraması ve KL ısınması, (6) ara değerleme, şekiller ve ağırlık kaydı. GPU kuralı gereği betik `araclar/gpu_calistir.py` ile çalıştırıldı.

#### Model ve kayıp

```
"""Ders 0003 — Yeniden parametreleme ve VAE eğitimi.

Bölümler:
  1. Elle örnekler: iki kestirici (2 örnek), KL kapalı biçimi, Bernoulli ve Gauss olabilirliği,
     VQ düz geçirgen gradyanı.
  2. 1B oyuncak: iki kestiricinin varyansı, kapalı biçimle karşılaştırma, sabit kaydırmanın etkisi.
  3. MNIST'te evrişimli VAE: gizil boyut 2 ve 16 (beta = 1).
  4. Eğitilmiş VAE'de iki gradyan kestiricisinin varyansı.
  5. Beta taraması ve KL ısınması (gizil 16): yeniden kurma, KL, etkin boyut.
  6. Gizil uzayda doğrusal ara değerleme; şekiller; ağırlıkların kaydı (Ders 0018 kullanır).

Çalıştırma (GPU kuralı, asama-6/kaynaklar/ortak.md):
  python araclar/gpu_calistir.py asama-5/.venv-gpu/Scripts/python.exe asama-6/kod/0003_vae_egitim.py

Ders 0018 modeli şöyle yükler:
  import importlib.util
  spec = importlib.util.spec_from_file_location("v3", "asama-6/kod/0003_vae_egitim.py")
  v3 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v3)
  model = v3.vae_yukle(gizil=16)          # eval kipinde, CPU
"""
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
VERI = KOK.parent / "veri"
AGIRLIK = CIKTI / "0003_vae.pt"


# ---------------------------------------------------------------- model
class VAE(nn.Module):
    """Evrişimli VAE. Kodlayıcı (mu, ln sigma^2) verir; kod çözücü Bernoulli logit'i verir."""

    def __init__(self, gizil=16):
        super().__init__()
        self.gizil = gizil
        self.kodlayici = nn.Sequential(
            nn.Conv2d(1, 32, 4, 2, 1), nn.ReLU(),     # 28 -> 14
            nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(),    # 14 -> 7
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 256), nn.ReLU(),
            nn.Linear(256, 2 * gizil),                # [mu | ln sigma^2]
        )
        self.kod_cozucu = nn.Sequential(
            nn.Linear(gizil, 256), nn.ReLU(),
            nn.Linear(256, 64 * 7 * 7), nn.ReLU(),
            nn.Unflatten(1, (64, 7, 7)),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(),   # 7 -> 14
            nn.ConvTranspose2d(32, 1, 4, 2, 1),               # 14 -> 28, logit
        )

    def kodla(self, x):
        mu, ln_var = self.kodlayici(x).chunk(2, dim=1)
        return mu, ln_var

    def coz(self, z):
        return self.kod_cozucu(z)                     # logit; olasılık = sigmoid(logit)

    def forward(self, x):
        mu, ln_var = self.kodla(x)
        eps = torch.randn_like(mu)                    # gürültü ağın dışında
        z = mu + torch.exp(0.5 * ln_var) * eps        # yeniden parametreleme
        return self.coz(z), mu, ln_var


def kl_kosegen(mu, ln_var):
    """KL(N(mu, diag sigma^2) || N(0, I)), boyut başına. Toplam için .sum(1)."""
    return 0.5 * (mu ** 2 + ln_var.exp() - 1.0 - ln_var)


def kayip(model, x, beta=1.0):
    """Tek örnekli Monte Carlo negatif ELBO (beta ağırlıklı). Görüntü başına ortalama."""
    logit, mu, ln_var = model(x)
    yk = F.binary_cross_entropy_with_logits(logit, x, reduction="none").sum((1, 2, 3))
    kl = kl_kosegen(mu, ln_var).sum(1)
    return (yk + beta * kl).mean(), yk.mean(), kl.mean()


def vae_yukle(gizil=16, cihaz="cpu"):
    """Ders 0018 için: kaydedilmiş VAE'yi eval kipinde döndürür."""
    kayit = torch.load(AGIRLIK, map_location=cihaz, weights_only=True)
    model = VAE(gizil).to(cihaz)
    model.load_state_dict(kayit[f"gizil_{gizil}"])
    return model.eval()
```

- **Başlık.** `KOK` betiğin klasörüdür; `CIKTI` PNG ve ağırlık klasörü, `VERI` MNIST'in indirildiği `asama-6/veri`, `AGIRLIK` Ders 6.4'ün okuyacağı dosyadır.
- **Kodlayıcı.** İki adımlı (stride 2) evrişim 28×28'i 7×7'ye indirir. Doğrusal katman 2*J* sayı verir; `chunk(2)` bunu *μ* ve *s* = ln *σ*² olarak böler (bölüm 6).
- **Kod çözücü.** Kodlayıcının aynası; iki ters evrişim (transposed convolution) 7×7'yi 28×28'e çıkarır. Son katmanda sigmoid yoktur: çıktı logit'tir.
- **`forward`.** `eps = torch.randn_like(mu)` grafın dışındaki daldır. `z = mu + exp(0.5*ln_var)*eps` yeniden parametrelemedir: `e^(s/2) = σ`. Otomatik türev bu satırdan *μ* ve *s*'ye geçer (Şekil 1).
- **`kl_kosegen`.** Bölüm 5'in formülü, boyut başına: (1/2)(*μ*² + *e*ˢ − 1 − *s*).
- **`kayip`.** Bölüm 9'un formülü. BCE pikseller üzerinde *toplanır* (`.sum((1,2,3))`), KL boyutlar üzerinde toplanır, sonra batch ortalaması alınır.
- **`vae_yukle`.** Ders 6.4 bu fonksiyonla eğitilmiş modeli yükler.

#### Eğitim ve değerlendirme

```
# ---------------------------------------------------------------- yardımcılar
def mnist(cihaz):
    import torchvision
    x = {}
    for ad, egitim in (("egitim", True), ("test", False)):
        d = torchvision.datasets.MNIST(root=str(VERI), train=egitim, download=True)
        x[ad] = (d.data.float() / 255.0).unsqueeze(1).to(cihaz)    # N x 1 x 28 x 28, [0, 1]
        x[ad + "_y"] = d.targets.to(cihaz)
    return x


def egit(x_egitim, gizil, cihaz, epoch=10, beta=1.0, isinma_epoch=0, tohum=0, B=128, lr=1e-3):
    torch.backends.cudnn.deterministic = True     # aynı tohum -> aynı sayılar (GPU'da da)
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(tohum)
    model = VAE(gizil).to(cihaz)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    N = x_egitim.shape[0]
    adim_epoch = N // B
    adim = 0
    for ep in range(epoch):
        sira = torch.randperm(N, device=cihaz)
        for i in range(adim_epoch):
            xb = x_egitim[sira[i * B:(i + 1) * B]]
            b = beta if isinma_epoch == 0 else beta * min(1.0, adim / (isinma_epoch * adim_epoch))
            L, _, _ = kayip(model, xb, b)
            opt.zero_grad(set_to_none=True)
            L.backward()
            opt.step()
            adim += 1
    return model.eval()


@torch.no_grad()
def degerlendir(model, x_test):
    """Test kümesinde görüntü başına: yeniden kurma (nat), KL (nat), -ELBO, etkin boyut sayısı."""
    torch.manual_seed(123)
    yk, kl, mus = 0.0, 0.0, []
    kl_boyut = torch.zeros(model.gizil, device=x_test.device)
    for i in range(0, x_test.shape[0], 1000):
        xb = x_test[i:i + 1000]
        logit, mu, ln_var = model(xb)
        yk += F.binary_cross_entropy_with_logits(logit, xb, reduction="sum").item()
        k = kl_kosegen(mu, ln_var)
        kl += k.sum().item()
        kl_boyut += k.sum(0)
        mus.append(mu)
    N = x_test.shape[0]
    mu = torch.cat(mus)
    etkin = int((mu.var(0) > 0.01).sum())          # Var_x(E_q[z_j]) > 0,01 olan boyut
    return yk / N, kl / N, (yk + kl) / N, etkin, (kl_boyut / N).cpu().numpy()
```

- **Veri GPU'da.** 60 000 görüntü 188 MB'tır; bütünüyle GPU'ya konur. `DataLoader` yoktur; her epoch `randperm` ile karıştırılır. Bu, küçük modelde süreyi birkaç kat kısaltır.
- **KL ısınması.** `isinma_epoch > 0` ise *β*ₜ = *β*·min(1, *t*/*T*), *T* = ısınma adım sayısı.
- **Etkin boyut.** Test kümesinde her boyut için *μ*ⱼ(*x*)'in varyansı; 0,01'den büyükse boyut etkindir (bölüm 10).
- **Test değerlendirmesi** yine tek örneklidir (`model(xb)` *ε* çeker) ve sabit tohumla yapılır.

#### İki kestiricinin VAE'de ölçümü

```
def kestirici_varyans(model, x, R=4000, parca=500):
    """Yeniden kurma terimi f(z) = ln p(x|z)'nin (mu, s = ln sigma^2)'ye göre gradyanı.
    Her görüntü ve her boyut için R bağımsız tek örnekli kestirim.
    Döndürür: sözlük, her biri R x B x J tensör."""
    with torch.no_grad():
        mu, ln_var = model.kodla(x)
    sigma = torch.exp(0.5 * ln_var)
    B, J = mu.shape
    xr = x.unsqueeze(0)

    def f_ve_grad(eps):
        z = (mu + sigma * eps).detach().requires_grad_(True)          # Rp x B x J
        logit = model.coz(z.reshape(-1, J)).reshape(eps.shape[0], B, 1, 28, 28)
        f = -F.binary_cross_entropy_with_logits(logit, xr.expand_as(logit),
                                                reduction="none").sum((2, 3, 4))   # Rp x B
        gz, = torch.autograd.grad(f.sum(), z)       # her z bağımsız: toplamın gradyanı = örnek başına gradyan
        return f.detach(), gz

    # taban çizgisi b(x) = E_q[f]: ayrı ve bağımsız 1000 örnekten
    with torch.no_grad():
        eps0 = torch.randn(1000, B, J, device=x.device)
        z0 = mu + sigma * eps0
        logit0 = model.coz(z0.reshape(-1, J)).reshape(1000, B, 1, 28, 28)
        taban = -F.binary_cross_entropy_with_logits(
            logit0, xr.expand_as(logit0), reduction="none").sum((2, 3, 4)).mean(0)   # B

    sonuc = {k: [] for k in ("rep_mu", "rep_s", "rf_mu", "rf_s", "rfb_mu", "rfb_s")}
    for _ in range(R // parca):
        eps = torch.randn(parca, B, J, device=x.device)
        f, gz = f_ve_grad(eps)
        fe = f.unsqueeze(-1)
        sonuc["rep_mu"].append(gz)                                  # dz/dmu = 1
        sonuc["rep_s"].append(gz * eps * 0.5 * sigma)               # dz/ds = sigma*eps/2
        sonuc["rf_mu"].append(fe * eps / sigma)                     # d ln q / dmu = eps/sigma
        sonuc["rf_s"].append(fe * (eps ** 2 - 1) / 2)               # d ln q / ds = (eps^2-1)/2
        fb = fe - taban.view(1, B, 1)
        sonuc["rfb_mu"].append(fb * eps / sigma)
        sonuc["rfb_s"].append(fb * (eps ** 2 - 1) / 2)
    return {k: torch.cat(v) for k, v in sonuc.items()}
```

- **Ne ölçülür?** Yeniden kurma terimi `f(z) = ln p_θ (x|z)`'nin kodlayıcı çıktıları *μ* ve *s*'ye göre gradyanı. Kodlayıcı ağırlıklarına giden gradyan bundan zincir kuralıyla gelir; o Jacobian iki kestiricide aynıdır. Bu yüzden karşılaştırma *μ*, *s* düzeyinde yapılabilir.
- **Örnek başına gradyan.** Her *z* yalnız kendi *f* değerini etkiler. Bu yüzden `f.sum()`'un *z*'ye gradyanı, her örneğin kendi ∂*f*/∂*z*'sidir. Tek geri geçişle *R*×*B* gradyan elde edilir.
- **Yeniden parametreleme.** ∂*f*/∂*μ* = ∂*f*/∂*z*; ∂*f*/∂*s* = ∂*f*/∂*z*·(1/2)*σε* (bölüm 4, adım 4).
- **REINFORCE.** *f*·*ε*/*σ* ve *f*·(*ε*² − 1)/2 (bölüm 2'deki skorlar). Taban çizgili sürüm *f* yerine *f* − *b*(*x*) kullanır; *b*(*x*) ayrı 1000 örnekten 𝔼*q*[*f*] tahminidir.
- **Yansızlık denetimi.** İki ortalamanın farkı standart hatasına (SH) bölünür. Doğru kodda bu oran 64 testin hepsinde birkaçın altında kalmalıdır.

#### Ana akış

Elle örneklerin denetimi, 1B oyuncak ve ana fonksiyon:

```
# ---------------------------------------------------------------- bölümler
def bolum1():
    print("=== 1. Elle örnekler ===")
    mu, sigma = 1.0, 0.5
    eps = np.array([0.6, -1.2])
    z = mu + sigma * eps
    f = z ** 2
    rep_mu, rep_sigma = 2 * z, 2 * z * eps
    rf_mu, rf_sigma = f * eps / sigma, f * (eps ** 2 - 1) / sigma
    print(f"z = {z}, f = {f}")
    print(f"yeniden param. d/dmu: {rep_mu} ort {rep_mu.mean():.4f} | d/dsigma: {rep_sigma} ort {rep_sigma.mean():.4f}")
    print(f"REINFORCE     d/dmu: {np.round(rf_mu, 4)} ort {rf_mu.mean():.4f} | d/dsigma: {np.round(rf_sigma, 4)} ort {rf_sigma.mean():.4f}")
    print(f"gerçek: d/dmu = 2mu = {2 * mu:.4f}, d/dsigma = 2sigma = {2 * sigma:.4f}")

    # KL kapalı biçimi: mu = (1, 0), sigma^2 = (0.5, 2)
    m = torch.tensor([1.0, 0.0], dtype=torch.float64)
    v = torch.tensor([0.5, 2.0], dtype=torch.float64)
    kl_boyut = kl_kosegen(m, v.log())
    q = torch.distributions.Normal(m, v.sqrt())
    p = torch.distributions.Normal(torch.zeros(2, dtype=torch.float64), torch.ones(2, dtype=torch.float64))
    kl_torch = torch.distributions.kl_divergence(q, p)
    torch.manual_seed(0)
    zz = q.sample((1_000_000,))
    kl_mc = (q.log_prob(zz) - p.log_prob(zz)).sum(1)
    print(f"KL boyut başına (kapalı biçim): {kl_boyut.numpy().round(6)} toplam {kl_boyut.sum():.6f}")
    print(f"KL torch.distributions: {kl_torch.sum():.6f} | Monte Carlo (10^6): {kl_mc.mean():.4f} "
          f"+- {kl_mc.std() / 1000:.4f}")

    # Bernoulli olabilirliği = -BCE; Gauss olabilirliği = -MSE/(2 sigma^2) + sabit
    x = torch.tensor([1.0, 0.0])
    y = torch.tensor([0.8, 0.3])
    ln_p = (x * y.log() + (1 - x) * (1 - y).log()).sum()
    bce = F.binary_cross_entropy(y, x, reduction="sum")
    print(f"Bernoulli ln p = {ln_p:.6f}, BCE = {bce:.6f}")
    x = torch.tensor([0.9, 0.1, 0.5])
    xh = torch.tensor([0.7, 0.2, 0.5])
    for var in (1.0, 0.1):
        ln_p = torch.distributions.Normal(xh, math.sqrt(var)).log_prob(x).sum()
        formul = -0.5 * 3 * math.log(2 * math.pi * var) - ((x - xh) ** 2).sum() / (2 * var)
        print(f"Gauss sigma^2={var}: ln p = {ln_p:.6f}, formül = {formul:.6f}, "
              f"SSE = {((x - xh) ** 2).sum():.4f}, KL'nin eşdeğer ağırlığı 2 sigma^2 = {2 * var}")

    # VQ: düz geçirgen gradyan ve kayıp terimlerinin gradyanı
    e = torch.tensor([[0.0, 0.0], [1.0, 1.0], [2.0, 0.0]], requires_grad=True)   # kod kitabı
    ze = torch.tensor([[0.9, 0.7]], requires_grad=True)                          # kodlayıcı çıktısı
    k = torch.cdist(ze, e).argmin(1)
    q = e[k]
    zq = ze + (q - ze).detach()                    # ileri: q, geri: kimlik
    hedef = torch.tensor([[1.5, 0.5]])
    yk = ((zq - hedef) ** 2).sum()
    yk.backward(retain_graph=True)
    print(f"VQ: en yakın kod k = {k.item()}, z_q = {zq.detach().numpy()}, "
          f"dL/dz_e = {ze.grad.numpy()} (= dL/dz_q = 2(z_q - hedef))")
    ze.grad = None
    e.grad = None
    kod_kayip = ((ze.detach() - e[k]) ** 2).sum()
    taahhut = 0.25 * ((ze - e[k].detach()) ** 2).sum()
    (kod_kayip + taahhut).backward()
    print(f"VQ kod kitabı kaybı + 0,25 taahhüt: dL/de_k = {e.grad[k].numpy()}, dL/dz_e = {ze.grad.numpy()}")


def bolum2():
    print("\n=== 2. 1B oyuncak: f(z) = z^2 + c, z ~ N(mu, sigma^2), mu = 1, sigma = 0,5 ===")
    torch.manual_seed(1)
    mu, sigma, n = 1.0, 0.5, 1_000_000
    eps = torch.randn(n, dtype=torch.float64)
    z = mu + sigma * eps
    satirlar = []
    for c in (0.0, -10.0, -100.0):
        f = z ** 2 + c
        rep = 2 * z
        rf = f * eps / sigma
        kapali = (mu ** 4 + 18 * mu ** 2 * sigma ** 2 + 15 * sigma ** 4) / sigma ** 2 - 4 * mu ** 2 \
            + c ** 2 / sigma ** 2 + 2 * c * (mu ** 2 + 3 * sigma ** 2) / sigma ** 2
        print(f"c = {c:7.1f}: ort rep {rep.mean():.4f} rf {rf.mean():.4f} | var rep {rep.var():.4f} "
              f"(kapalı {4 * sigma ** 2:.4f}) rf {rf.var():.2f} (kapalı {kapali:.2f}) oran {rf.var() / rep.var():.1f}")
        satirlar.append((c, rep.var().item(), rf.var().item(), kapali))
    return satirlar


def main():
    t0 = time.time()
    CIKTI.mkdir(parents=True, exist_ok=True)
    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"torch {torch.__version__}, cihaz {cihaz}")
    bolum1()
    oyuncak = bolum2()

    print("\n=== 3. MNIST evrişimli VAE (beta = 1, 10 epoch, Adam 1e-3, B = 128) ===")
    veri = mnist(cihaz)
    modeller, sonuclar = {}, {}
    for J in (2, 16):
        t = time.time()
        modeller[J] = egit(veri["egitim"], J, cihaz)
        yk, kl, nelbo, etkin, klb = degerlendir(modeller[J], veri["test"])
        sonuclar[J] = (yk, kl, nelbo, etkin, klb)
        print(f"gizil {J:2d}: test yeniden kurma {yk:.2f} nat, KL {kl:.2f} nat, -ELBO {nelbo:.2f} nat, "
              f"etkin boyut {etkin}/{J}, süre {time.time() - t:.1f} s")
    print(f"eşik: -ELBO(16) < -ELBO(2): {sonuclar[16][2] < sonuclar[2][2]}")

    print("\n=== 4. Eğitilmiş VAE'de (gizil 2) gradyan kestiricilerinin varyansı, R = 4000, 16 görüntü ===")
    torch.manual_seed(7)
    xv = veri["test"][:16]
    g = kestirici_varyans(modeller[2], xv)
    R = g["rep_mu"].shape[0]
    for p in ("mu", "s"):
        ort_rep, ort_rf = g[f"rep_{p}"].mean(0), g[f"rf_{p}"].mean(0)
        var_rep, var_rf, var_rfb = (g[f"{k}_{p}"].var(0) for k in ("rep", "rf", "rfb"))
        z_ist = ((ort_rf - ort_rep).abs() / torch.sqrt((var_rf + var_rep) / R)).max().item()
        print(f"{p:2s}: ort. varyans rep {var_rep.mean():.4g}, REINFORCE {var_rf.mean():.4g}, "
              f"taban çizgili {var_rfb.mean():.4g} | oran (medyan) rf/rep {(var_rf / var_rep).median():.0f}, "
              f"rfb/rep {(var_rfb / var_rep).median():.1f} | en büyük |fark|/SH {z_ist:.2f}")
    f_ort = (-F.binary_cross_entropy_with_logits(modeller[2](xv)[0], xv, reduction="none")
             .sum((1, 2, 3))).mean().item()
    print(f"f = ln p(x|z) tipik değeri: {f_ort:.1f} nat; eşik: iki kestiricinin ortalaması 4 SH içinde")

    print("\n=== 5. Beta taraması ve KL ısınması (gizil 16, 10 epoch) ===")
    deneyler = [("beta=0,25", dict(beta=0.25)), ("beta=1", None), ("beta=4", dict(beta=4.0)),
                ("beta=1, ısınma 3 ep", dict(beta=1.0, isinma_epoch=3))]
    beta_sonuc = {}
    for ad, ayar in deneyler:
        if ayar is None:
            m, s_ = modeller[16], sonuclar[16]
        else:
            m = egit(veri["egitim"], 16, cihaz, **ayar)
            s_ = degerlendir(m, veri["test"])
        beta_sonuc[ad] = (m, s_)
        print(f"{ad:20s}: yeniden kurma {s_[0]:7.2f}, KL {s_[1]:6.2f}, -ELBO(beta=1) {s_[2]:7.2f}, "
              f"etkin boyut {s_[3]:2d}/16, boyut KL > 0,1 nat: {(s_[4] > 0.1).sum()}")

    print("\n=== 6. Ara değerleme ve kayıt ===")
    x_t, y_t = veri["test"], veri["test_y"]
    i1 = int((y_t == 1).nonzero()[0])
    i2 = int((y_t == 7).nonzero()[0])
    i3 = int((y_t == 3).nonzero()[0])
    i4 = int((y_t == 8).nonzero()[0])
    with torch.no_grad():
        ara = {}
        for J in (2, 16):
            satir = []
            for a, b in ((i1, i2), (i3, i4)):
                za = modeller[J].kodla(x_t[a:a + 1])[0]
                zb = modeller[J].kodla(x_t[b:b + 1])[0]
                tl = torch.linspace(0, 1, 10, device=cihaz).view(-1, 1)
                satir.append(torch.sigmoid(modeller[J].coz((1 - tl) * za + tl * zb)))
            ara[J] = satir
        # kodlayıcı ortalamaları arasında ara noktaların normu (gizil 16); örnek z'nin normu değil
        za = modeller[16].kodla(x_t[i1:i1 + 1])[0]
        zb = modeller[16].kodla(x_t[i2:i2 + 1])[0]
        normlar = [((1 - t) * za + t * zb).norm().item() for t in (0.0, 0.5, 1.0)]
        print(f"gizil 16, 1 -> 7: ||z|| t=0: {normlar[0]:.2f}, t=0,5: {normlar[1]:.2f}, t=1: {normlar[2]:.2f}")
        # ara görüntülerin pürüzsüzlüğü: ardışık kareler arası ortalama mutlak fark
        fark = (ara[16][0][1:] - ara[16][0][:-1]).abs().mean((1, 2, 3)).cpu().numpy()
        print(f"ardışık kare farkı (gizil 16, 1 -> 7): en küçük {fark.min():.4f}, en büyük {fark.max():.4f}")

    torch.save({"gizil_2": {k: v.cpu() for k, v in modeller[2].state_dict().items()},
                "gizil_16": {k: v.cpu() for k, v in modeller[16].state_dict().items()}}, AGIRLIK)
    geri = vae_yukle(16)
    with torch.no_grad():
        fark = (geri.kodla(x_t[:8].cpu())[0] - modeller[16].kodla(x_t[:8])[0].cpu()).abs().max().item()
    print(f"kayıt: {AGIRLIK.name}, yeniden yükleme farkı {fark:.2e}")

    sekiller(veri, modeller, beta_sonuc, ara, oyuncak, cihaz)
    print(f"toplam süre {time.time() - t0:.1f} s")
```

- **`bolum1`.** Elle örnek A–D'yi aynı sayılarla hesaplar. KL üç yoldan bulunur: kapalı biçim, `torch.distributions.kl_divergence` ve 10⁶ örnekli Monte Carlo 𝔼*q*[ln *q* − ln *p*]. Gauss olabilirliği `Normal.log_prob` ile bölüm 8'in formülü karşılaştırılarak denetlenir. VQ bölümünde önce yalnız yeniden kurma kaybı geri yayılır (düz geçirgen gradyan); sonra gradyanlar sıfırlanır ve kod kitabı + taahhüt kaybı ayrı geri yayılır.
- **`bolum2`.** 10⁶ tek örnekli kestirim; float64. Her *c* için varyans bölüm 3'ün kapalı biçimiyle yan yana yazılır. Aynı *ε* kullanıldığı için yeniden parametreleme satırı *c*'den bağımsızdır.
- **`main`.** Bölüm 3: *β* = 1 ile iki model. Bölüm 4: gizil 2 modelinde ilk 16 test görüntüsü, *R* = 4000. Bölüm 5: *β* = 0,25 ve 4 ile ve ısınmalı birer model daha (*β* = 1 satırı bölüm 3'ün modelidir). Bölüm 6: test kümesindeki ilk "1" ile ilk "7" ve ilk "3" ile ilk "8" arasında, kodlayıcı ortalamaları üzerinden 10 karelik ara değerleme. Ağırlıklar `cikti/0003_vae.pt`'ye yazılır ve CPU'da yeniden yüklenerek denetlenir.

Şekil fonksiyonu (Matplotlib; sayısal sonuç üretmez):

```
def sekiller(veri, modeller, beta_sonuc, ara, oyuncak, cihaz):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def izgara(goruntuler, satir):
        g = goruntuler.squeeze(1).cpu().numpy()
        n = g.shape[0] // satir
        return np.vstack([np.hstack(list(g[r * n:(r + 1) * n])) for r in range(satir)])

    x = veri["test"][:10]
    torch.manual_seed(3)
    with torch.no_grad():
        r2 = torch.sigmoid(modeller[2].coz(modeller[2].kodla(x)[0]))
        r16 = torch.sigmoid(modeller[16].coz(modeller[16].kodla(x)[0]))
        ornek = torch.sigmoid(modeller[16].coz(torch.randn(10, 16, device=cihaz)))
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.imshow(izgara(torch.cat([x, r2, r16, ornek]), 4), cmap="gray")
    ax.set_yticks([14, 42, 70, 98], ["girdi", "gizil 2", "gizil 16", "önselden\nörnek (16)"])
    ax.set_xticks([])
    ax.set_title("Yeniden kurma (kodlayıcı ortalaması μ) ve önselden örnek")
    fig.tight_layout()
    fig.savefig(CIKTI / "0003_yeniden_kurma.png", dpi=130)
    plt.close(fig)

    # gizil 2: test kümesinde mu'lar ve kod çözücü manifoldu
    from scipy.stats import norm
    with torch.no_grad():
        mu = torch.cat([modeller[2].kodla(veri["test"][i:i + 2000])[0] for i in range(0, 10000, 2000)]).cpu()
        u = norm.ppf(np.linspace(0.05, 0.95, 15))
        zz = torch.tensor([[a, b] for b in u[::-1] for a in u], dtype=torch.float32, device=cihaz)
        man = torch.sigmoid(modeller[2].coz(zz))
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.8))
    sc = ax[0].scatter(mu[:, 0], mu[:, 1], c=veri["test_y"].cpu(), cmap="tab10", s=2)
    fig.colorbar(sc, ax=ax[0], ticks=range(10))
    ax[0].set_xlabel("μ₁")
    ax[0].set_ylabel("μ₂")
    ax[0].set_title("Test kümesi: kodlayıcı ortalaması (gizil 2)")
    ax[1].imshow(izgara(man, 15), cmap="gray")
    ax[1].set_axis_off()
    ax[1].set_title("Kod çözücü: z = Φ⁻¹(u), u ∈ [0,05; 0,95]²")
    fig.tight_layout()
    fig.savefig(CIKTI / "0003_gizil_2b.png", dpi=130)
    plt.close(fig)

    # ara değerleme
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.imshow(izgara(torch.cat(ara[2] + ara[16]), 4), cmap="gray")
    ax.set_yticks([14, 42, 70, 98], ["gizil 2\n1→7", "gizil 2\n3→8", "gizil 16\n1→7", "gizil 16\n3→8"])
    ax.set_xticks([])
    ax.set_title(r"Gizil uzayda doğrusal ara değerleme $z = (1-t)\mu_a + t\mu_b$, t = 0 … 1")
    fig.tight_layout()
    fig.savefig(CIKTI / "0003_ara_degerleme.png", dpi=130)
    plt.close(fig)

    # beta: yeniden kurmalar ve boyut başına KL
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1.3, 1]})
    sira = []
    with torch.no_grad():
        for ad in ("beta=0,25", "beta=1", "beta=4"):
            m = beta_sonuc[ad][0]
            sira.append(torch.sigmoid(m.coz(m.kodla(x[:8])[0])))
    ax[0].imshow(izgara(torch.cat([x[:8]] + sira), 4), cmap="gray")
    ax[0].set_yticks([14, 42, 70, 98], ["girdi", "β = 0,25", "β = 1", "β = 4"])
    ax[0].set_xticks([])
    ax[0].set_title("β arttıkça yeniden kurma bulanıklaşır")
    gen = 0.2
    for k, ad in enumerate(beta_sonuc):
        klb = np.sort(beta_sonuc[ad][1][4])[::-1]
        ax[1].bar(np.arange(16) + (k - 1.5) * gen, klb, width=gen, label=ad)
    ax[1].set_yscale("log")
    ax[1].set_ylim(3e-4, 60)                      # üstte lejant için boşluk
    ax[1].set_xlabel("gizil boyut (KL'ye göre sıralı)")
    ax[1].set_ylabel("ortalama KL (nat)")
    ax[1].set_title("Boyut başına KL")
    ax[1].legend(fontsize=8, ncol=2, loc="upper center")
    fig.tight_layout()
    fig.savefig(CIKTI / "0003_beta.png", dpi=130)
    plt.close(fig)

    # oyuncak varyans
    fig, ax = plt.subplots(figsize=(6, 3.6))
    c = [r[0] for r in oyuncak]
    ax.bar(np.arange(3) - 0.2, [r[1] for r in oyuncak], 0.4, label="yeniden parametreleme")
    ax.bar(np.arange(3) + 0.2, [r[2] for r in oyuncak], 0.4, label="REINFORCE")
    ax.scatter(np.arange(3) + 0.2, [r[3] for r in oyuncak], color="k", zorder=3, label="kapalı biçim")
    ax.set_yscale("log")
    ax.set_xticks(range(3), [f"c = {int(v)}" for v in c])
    ax.set_ylabel("d/dμ kestiricisinin varyansı")
    ax.set_title("f(z) = z² + c, μ = 1, σ = 0,5, tek örnek")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(CIKTI / "0003_varyans.png", dpi=130)
    plt.close(fig)
    print("şekiller: 0003_yeniden_kurma.png, 0003_gizil_2b.png, 0003_ara_degerleme.png, "
          "0003_beta.png, 0003_varyans.png")


if __name__ == "__main__":
    main()
```

- **`izgara`.** *n* görüntüyü `satir` satırlık bir mozaiğe dizer.
- **Gizil 2 manifoldu.** AEVB Şekil 4'ün yöntemi: birim karede eşit aralıklı noktalar, Gauss'un ters CDF'si Φ⁻¹ ile gizil uzaya taşınır, sonra kod çözülür. Böylece önselin kütlesine göre eşit aralıklı bir ızgara elde edilir.
- **Boyut başına KL.** Her modelde 16 boyutun ortalama KL'si büyükten küçüğe sıralanır; log ölçekte çizilir.

#### Çıktı

Bu makinede (RTX 5070 Ti, PyTorch 2.15) alınan çıktı, olduğu gibi. GPU'da cuDNN varsayılan olarak deterministik değildir; bu yüzden `egit` `cudnn.deterministic = True` ve `benchmark = False` kurar. Aynı makinede iki çalıştırma süreler dışında birebir aynı çıktıyı verdi. Başka bir GPU ya da sürümde sayılar birkaç onda bir nat, etkin boyut ±1 oynayabilir; eğilimler aynı kalır.

```
torch 2.15.0+cu132, cihaz cuda
=== 1. Elle örnekler ===
z = [1.3 0.4], f = [1.69 0.16]
yeniden param. d/dmu: [2.6 0.8] ort 1.7000 | d/dsigma: [ 1.56 -0.96] ort 0.3000
REINFORCE     d/dmu: [ 2.028 -0.384] ort 0.8220 | d/dsigma: [-2.1632  0.1408] ort -1.0112
gerçek: d/dmu = 2mu = 2.0000, d/dsigma = 2sigma = 1.0000
KL boyut başına (kapalı biçim): [0.596574 0.153426] toplam 0.750000
KL torch.distributions: 0.750000 | Monte Carlo (10^6): 0.7497 +- 0.0011
Bernoulli ln p = -0.579818, BCE = 0.579818
Gauss sigma^2=1.0: ln p = -2.781816, formül = -2.781816, SSE = 0.0500, KL'nin eşdeğer ağırlığı 2 sigma^2 = 2.0
Gauss sigma^2=0.1: ln p = 0.447062, formül = 0.447062, SSE = 0.0500, KL'nin eşdeğer ağırlığı 2 sigma^2 = 0.2
VQ: en yakın kod k = 1, z_q = [[1. 1.]], dL/dz_e = [[-1.  1.]] (= dL/dz_q = 2(z_q - hedef))
VQ kod kitabı kaybı + 0,25 taahhüt: dL/de_k = [[0.20000005 0.6       ]], dL/dz_e = [[-0.05000001 -0.15      ]]

=== 2. 1B oyuncak: f(z) = z^2 + c, z ~ N(mu, sigma^2), mu = 1, sigma = 0,5 ===
c =     0.0: ort rep 1.9986 rf 1.9953 | var rep 0.9990 (kapalı 1.0000) rf 21.69 (kapalı 21.75) oran 21.7
c =   -10.0: ort rep 1.9986 rf 2.0228 | var rep 0.9990 (kapalı 1.0000) rf 281.53 (kapalı 281.75) oran 281.8
c =  -100.0: ort rep 1.9986 rf 2.2709 | var rep 0.9990 (kapalı 1.0000) rf 38582.86 (kapalı 38621.75) oran 38622.8

=== 3. MNIST evrişimli VAE (beta = 1, 10 epoch, Adam 1e-3, B = 128) ===
gizil  2: test yeniden kurma 139.18 nat, KL 6.32 nat, -ELBO 145.49 nat, etkin boyut 2/2, süre 33.8 s
gizil 16: test yeniden kurma 75.92 nat, KL 22.43 nat, -ELBO 98.35 nat, etkin boyut 16/16, süre 29.3 s
eşik: -ELBO(16) < -ELBO(2): True

=== 4. Eğitilmiş VAE'de (gizil 2) gradyan kestiricilerinin varyansı, R = 4000, 16 görüntü ===
mu: ort. varyans rep 821.1, REINFORCE 1.319e+07, taban çizgili 6396 | oran (medyan) rf/rep 8659, rfb/rep 5.0 | en büyük |fark|/SH 2.00
s : ort. varyans rep 1.747, REINFORCE 1.096e+04, taban çizgili 15.59 | oran (medyan) rf/rep 6268, rfb/rep 8.2 | en büyük |fark|/SH 2.45
f = ln p(x|z) tipik değeri: -132.5 nat; eşik: iki kestiricinin ortalaması 4 SH içinde

=== 5. Beta taraması ve KL ısınması (gizil 16, 10 epoch) ===
beta=0,25           : yeniden kurma   66.90, KL  38.76, -ELBO(beta=1)  105.66, etkin boyut 16/16, boyut KL > 0,1 nat: 16
beta=1              : yeniden kurma   75.92, KL  22.43, -ELBO(beta=1)   98.35, etkin boyut 16/16, boyut KL > 0,1 nat: 14
beta=4              : yeniden kurma  106.39, KL   9.38, -ELBO(beta=1)  115.77, etkin boyut 11/16, boyut KL > 0,1 nat: 8
beta=1, ısınma 3 ep : yeniden kurma   75.75, KL  23.23, -ELBO(beta=1)   98.98, etkin boyut 16/16, boyut KL > 0,1 nat: 16

=== 6. Ara değerleme ve kayıt ===
gizil 16, 1 -> 7: ||z|| t=0: 2.96, t=0,5: 2.29, t=1: 3.62
ardışık kare farkı (gizil 16, 1 -> 7): en küçük 0.0061, en büyük 0.0246
kayıt: 0003_vae.pt, yeniden yükleme farkı 1.75e-04
şekiller: 0003_yeniden_kurma.png, 0003_gizil_2b.png, 0003_ara_degerleme.png, 0003_beta.png, 0003_varyans.png
toplam süre 159.9 s
```

#### Çıktıyı okuma

- **Bölüm 1.** Elle örnek A–D'nin bütün sayıları çıktıyla aynıdır. KL üç yoldan 0,75 çıkar; Monte Carlo 0,7497 ± 0,0011 ile uyumludur. `0.20000005` float32 yuvarlamasıdır.
- **Bölüm 2.** Ölçülen varyanslar bölüm 3'ün kapalı biçimine uyar: 21,69 / 21,75, 281,53 / 281,75, 38 582,86 / 38 621,75. Yeniden parametreleme varyansı 0,999 ≈ 4*σ*² = 1'dir ve *c*'den bağımsızdır. *c* = −100'de REINFORCE ortalaması 2,2709'dur; standart hata √(38 583/10⁶) ≈ 0,196 olduğundan gerçek değer 2'den yaklaşık 1,4 SH uzaktadır: yanlılık değil, gürültüdür. Milyon örnekle bile REINFORCE ancak bu kadar yaklaşır.
- **Bölüm 3.** Gizil 16, gizil 2'den çok daha iyi yeniden kurar (75,92 ile 139,18 nat) ve daha yüksek ELBO verir (−ELBO: 98,35 ile 145,49); eşik sağlandı. Bedeli KL'dir: 22,43 nat bilgi geçer. *β* = 1'de varyans ölçütüyle 16 boyutun hepsi etkindir. Ama birkaç (bu çalıştırmada 2) boyutun KL'si 0,1 nat altındadır (yaklaşık 0,02 nat; Şekil 7): bu boyutlar neredeyse çökmüştür (kısmi sonsal çöküşü). Her eğitim bu GPU'da yaklaşık 30 saniye sürdü.
- **Bölüm 4.** Gerçek VAE'de *f* = ln *p*(*x*|*z*) ≈ −133 nat. Bu, bölüm 3'teki "büyük *c*" durumunun aynısıdır. Medyan varyans oranı *μ* için yaklaşık 8700, *s* için yaklaşık 6300'dür. Taban çizgisi oranı 5–8'e indirir; yine de yeniden parametreleme daha iyidir, çünkü eğimi kullanır. İki kestiricinin ortalamaları en çok 2,45 SH farklıdır: ikisi de yansızdır (eşik: 4 SH).
- **Bölüm 5.** *β* büyüdükçe yeniden kurma kötüleşir (66,90 → 75,92 → 106,39), KL azalır (38,76 → 22,43 → 9,38), etkin boyut azalır (16 → 16 → 11); KL'si 0,1 nat üstündeki boyut sayısı da azalır (16 → 14 → 8). Gerçek ELBO (*β* = 1 ile ölçülen) en iyi *β* = 1'dedir; beklenen budur, çünkü yalnız o kayıp ELBO'nun kendisidir. KL ısınması yakın bir ELBO düzeyinde (98,98) 16 boyutun hepsini 0,1 nat üstünde tutar: *β* = 1'de neredeyse çöken boyutlar bilgi taşımaya döndü. Bu tek tohumlu bir deneydir; eğilim tutarlıdır, kesin sayı tohuma bağlıdır.
- **Bölüm 6.** "1" ile "7" arasında orta noktanın normu 2,29'dur; uçlarda 2,96 ve 3,62. Orta noktanın normu iki uçtan da küçüktür: doğrusal ara değerleme normu kısaltır. Bu normlar kodlayıcı ortalaması *μ*'nün normudur, örnek *z*'nin değil. 𝔼‖*z*‖2 = ‖μ‖2 + ∑*j*σ*j*2 olduğundan *μ* normu önselin tipik normu √(16) = 4 ile doğrudan karşılaştırılmaz; kabuk etkisi Alıştırma 3'te önsel örnekleriyle görülür. Ardışık kareler arası fark 0,0061–0,0246 aralığındadır; sıçrama yoktur. Yeniden yükleme farkı 1,75×10⁻⁴: GPU'daki evrişimler TF32 ile hesaplanır, CPU float32 kullanır; fark ağırlıktan değil, aritmetikten gelir.

![1B oyuncakta iki kestiricinin varyansı, c değerine göre, log ölçek](gorsel/k3-sek-03.png)

*Şekil 3. 1B oyuncak. Yeniden parametreleme varyansı *c*'den bağımsız (1); REINFORCE varyansı |*c*| büyüdükçe yaklaşık *c*²/*σ*² ile büyür. Siyah noktalar bölüm 3'ün kapalı biçimidir.*

![Girdi, gizil 2 ve 16 ile yeniden kurma, önselden örnekler](gorsel/k3-sek-04.png)

*Şekil 4. Gizil 2 modeli rakamı çoğu zaman tanır ama ayrıntıyı kaybeder; benzer rakamları (4 ve 9 gibi) karıştırabilir. Gizil 16 ayrıntıyı korur. Önselden çekilen örnekler rakama benzer ama bulanık ve yer yer bozuktur (bölüm 10).*

![Gizil 2 modelinde test kümesi ortalamaları ve kod çözücü manifoldu](gorsel/k3-sek-05.png)

*Şekil 5. Solda test kümesinin *μ* değerleri, rakam sınıfına göre renkli. Etiket kullanılmadı; sınıflar yine de bölgelere ayrılır. 4 ve 9 iç içedir. Sağda AEVB Şekil 4'teki gibi Φ⁻¹ ızgarasının kod çözülmesi: komşu noktalar benzer rakam verir.*

![Gizil 2 ve gizil 16 modellerinde doğrusal ara değerleme](gorsel/k3-sek-06.png)

*Şekil 6. Doğrusal ara değerleme. Gizil 16'da geçiş düzgündür ve her ara kare bir rakama benzer. Gizil 2 modeli "3"ü kötü kurar; ara kareler bulanıktır ve başka rakamların bölgesinden geçer.*

![Beta değerine göre yeniden kurmalar ve boyut başına KL](gorsel/k3-sek-07.png)

*Şekil 7. Solda *β* = 0,25; 1; 4 ile yeniden kurma: *β* = 4'te kenarlar yumuşar. Sağda boyut başına KL (log ölçek): *β* = 4'te 4 boyut 10⁻³ nat düzeyine iner, yani çöker; 4 boyut daha 10⁻² nat civarındadır. *β* = 1'de (turuncu) son 2 boyut yaklaşık 0,02 nattadır. KL ısınmalı modelde (kırmızı) hiçbir boyut çökmez.*

### Sık yapılan hatalar

**Hata 1: Yeniden kurmayı piksellerin ortalamasıyla almak.** Belirti: KL çok baskın çıkar; çıktılar bulanık "ortalama rakam" olur; çoğu gizil boyut çöker. Neden: `F.mse_loss` ve `F.binary_cross_entropy` varsayılan olarak `reduction="mean"` kullanır; yeniden kurma *D* = 784'e bölünür. Bu, örtük olarak *β* = 784 demektir (bölüm 9). Düzeltme: pikseller üzerinde topla, yalnız batch üzerinde ortalama al.

**Hata 2: Kodlayıcıdan σ'yı doğrudan çıkarmak ya da ln σ ile ln σ²'yi karıştırmak.** Belirti: `nan` kayıp, negatif varyans ya da KL'de yanlış sabit. Neden: doğrusal çıktı negatif olabilir; ln *σ* çıkarıp `σ = e^(s/2)` yazmak *σ*'yı yanlış ölçekler. Düzeltme: *s* = ln *σ*² çıkar, `σ = e^(0,5s)` kullan, KL'yi (1/2)(*μ*² + *e*ˢ − 1 − *s*) ile yaz.

**Hata 3: Örneklemeyi torch.distributions.Normal(...).sample() ile yapmak.** Belirti: kodlayıcı yalnız KL'den gradyan alır; yeniden kurma iyileşmez. Neden: `sample()` grafı keser; gradyan *μ* ve *σ*'ya ulaşmaz. Düzeltme: `rsample()` (yeniden parametrelenmiş örnek) ya da elle `mu + sigma*eps`.

**Hata 4: Kod çözücü çıktısına sigmoid koyup BCE'yi ayrıca hesaplamak.** Belirti: ln elle yazılmışsa `inf`/`nan`; `F.binary_cross_entropy` ile −100'de kesilmiş kayıp ve doymuş (sıfır) gradyan. Neden: *y* tam 0 ya da 1'e yuvarlanınca ln 0 çıkar; PyTorch bu ln değerini −100'de keser. Düzeltme: kod çözücü logit versin; `binary_cross_entropy_with_logits` kullan. Görüntü üretirken sigmoid'i ayrıca uygula.

**Hata 5: Değerlendirmede ve ara değerlemede ε eklemek.** Belirti: aynı girdi her seferinde biraz farklı yeniden kurulur; ara değerleme kareleri titrer. Neden: *z* örneklenir. Düzeltme: gösterim ve gizil kodlama için kodlayıcı ortalaması *μ* kullanılır (UDL §17.8.3). ELBO ölçümü ise örnekle yapılır.

**Hata 6: "KL sıfır, kayıp düştü, her şey yolunda" sanmak.** Belirti: yeniden kurmalar girdiye bakmadan aynı; önselden örnekler hep aynı rakam. Neden: sonsal çöküşü. Düzeltme: boyut başına KL'yi ve etkin boyut sayısını izle; gerekirse KL ısınması ya da daha küçük *β*.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** *f*(*z*)'ye sabit *c* eklenirse tek örnekli REINFORCE kestiricisinin (∂/∂*μ*, Gauss *q*) ortalaması ve varyansı nasıl değişir?

a) Ortalama *c* kadar kayar, varyans değişmez

b) Ortalama değişmez; |*c*| büyükken varyans yaklaşık *c*²/*σ*² kadar artar

c) İkisi de değişmez, çünkü sabitin türevi sıfırdır

d) Ortalama değişmez, varyans *c*²*σ*² kadar azalır

**Soru 2.** *μ* = (0; 2), *σ*² = (1; 1) için KL(*q* ‖ 𝒩(0, *I*)) kaçtır?

a) 0

b) 1

c) 4

d) 2

**Soru 3.** Gauss kod çözücü, sabit *σ*ₓ² = 0,05. Bu kayıp hangi "SSE + β·KL" kaybına eşdeğerdir?

a) *β* = 0,1

b) *β* = 0,05

c) *β* = 10

d) *β* = 20

**Soru 4.** Bir VAE'nin 16 gizil boyutundan 12'sinin KL'si 10⁻³ nat altında. Bu en çok neyi gösterir?

a) Eğitim ıraksamış; öğrenme oranı çok büyük

b) Bu 12 boyut en çok bilgiyi taşıyan boyutlardır

c) Bu 12 boyut çökmüş; *q*(*z*ⱼ|*x*) ≈ *p*(*z*ⱼ), girdi bilgisi taşımazlar

d) KL formülünde işaret hatası var

**Soru 5.** VQ-VAE'de `z_q = z_e + (e_k - z_e).detach()` satırı ne yapar?

a) Kod kitabını kodlayıcı çıktısına doğru günceller

b) İleride *e*ₖ'yi verir; geride gradyanı *z*ₑ'ye aynen kopyalar

c) İleride *z*ₑ'yi verir; nicemlemeyi yalnız geri geçişte yapar

d) *z*ₑ ile *e*ₖ arasındaki uzaklığı cezalandırır

### Kendin yap

1. **REINFORCE'un *σ* varyansı.** *f*(*z*) = *z*², *z* = *μ* + *σε* için `ĝ_σ = f (ε^2 − 1)/σ` kestiricisinin ortalamasının 2*σ* olduğunu kâğıtta göster. Sonra *μ* = 1, *σ* = 0,5 için yeniden parametreleme kestiricisi `ĝ_σ = 2zε`'nin varyansını kapalı biçimde hesapla. **Cevap:**  Ortalama: 𝔼[(μ + σε)2(ε2 − 1)]/σ. (*μ* + *σε*)² = *μ*² + 2*μσε* + *σ*²*ε*². 𝔼[μ2(ε2 − 1)] = 0; 𝔼[2μσε(ε2 − 1)] = 0 (tek momentler); 𝔼[σ2ε2(ε2 − 1)] = σ2(3 − 1) = 2σ2. Bölü *σ*: 2*σ* ✓. Yeniden parametreleme: `ĝ_σ = 2με + 2σε^2`. 𝔼[*ĝ*2] = 4μ2·1 + 8μσ·𝔼[ε3] + 4σ2·3 = 4μ2 + 12σ2. Varyans = 4*μ*² + 12*σ*² − 4*σ*² = 4*μ*² + 8*σ*² = 4 + 2 = 6. (REINFORCE için aynı hesap çok daha büyük bir sayı verir; kodla dene.)
2. **Gauss kod çözücüyle eğit.** Betikteki BCE'yi SSE/(2*σ*ₓ²) ile değiştir. *σ*ₓ² ∈ {0,01; 0,05; 0,5} ile gizil 16 VAE'yi 10 epoch eğit. Etkin boyut sayısı ve yeniden kurma keskinliği nasıl değişir? Sonucu bölüm 8'in *β* = 2*σ*ₓ² eşdeğerliğiyle açıkla. **Cevap:**  Beklenen: *σ*ₓ² = 0,01 (*β* = 0,02) en keskin yeniden kurmayı ve en çok etkin boyutu verir; *σ*ₓ² = 0,5 (*β* = 1, ama SSE ölçeği BCE'ninkinden çok küçük olduğundan KL görece ağır basar) bulanık çıktı ve az sayıda etkin boyut verir. Neden: SSE bir pikselde en çok 1'dir; 1/(2*σ*ₓ²) çarpanı küçükse yeniden kurma sinyali KL cezasını yenemez. Kesin sayılar tohum ve epoch'a bağlıdır; eğilim bu yöndedir.
3. **Küresel ara değerleme (slerp).** UDL §17.8.3 ve Problem 17.6 doğrusal yerine küresel ara değerleme önerir. `slerp(z_a, z_b; t) = ((sin((1 − t)Ω))/sin Ω)z_a + (sin(tΩ)/sin Ω)z_b`, `cos Ω = z_a^T z_b/‖z_a‖‖z_b‖`. Neden yüksek boyutta daha uygundur? Betikte iki önsel örneği (*z* ∼ 𝒩(0, *I*16)) arasında iki yöntemle ara değerleme yap, *t* = 0,5'te normları karşılaştır. **Cevap:**  *J* boyutlu standart normalde ‖*z*‖² ki-kare dağılır: ortalama *J*, yani ‖*z*‖ ≈ √*J* = 4. Kütle bu yarıçaplı ince bir kabukta toplanır. İki bağımsız örnek neredeyse diktir (cos Ω ≈ 0). Doğrusal orta nokta `‖(z_a + z_b)/2‖ ≈ √((16 + 16)/4) = √8 ≈ 2,83` olur; kabuğun içine, önselin az görülen bölgesine düşer. Slerp normu yaklaşık 4'te tutar (eşit normlarda tam korur). UDL'nin benzetmesi: kürenin yüzeyinde yürümek ile içinden tünel kazmak.

## Konu 4: GAN: min-max amaç ve optimal ayırıcı

### Önce hatırla

Önceki derslerden üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 ([Aşama 1, Ders 6.2, Konu 1](../../asama-1/lessons/0006-bilgi-kurami-entropi-kl.html)): KL(*p*‖ *q*) ≥ 0 neden doğrudur? Eşitlik ne zaman sağlanır?

**Soru 2 (Ders 6.1, Konu 3).** Yeniden parametreleme *z* = *μ* + *σ*⊙*ε* gradyanı örneklemenin içinden nasıl geçirir?

**Soru 3.** Soru 3 ([Aşama 1, Ders 6.2, Konu 4](../../asama-1/lessons/0009-konveks-optimizasyon-dualite-kkt.html)): Bir doğrusal programda ikincil (dual) problemin değeri birincilin (primal) değerini neden geçemez? Doğrusal programda ikisi ne zaman eşittir?

### Neden gerekli

VAE (Konu 2-3) ve normalizing flow (Ders 6.1, Konu 5) olabilirlik `p_θ (x)` ya da onun bir alt sınırı üzerinden eğitilir. Bu, modelin yoğunluğu yazabilmesini ister. Görüntüde bu istek bedel öder: VAE'nin Gauss kod çözücüsü bulanık örnek verir (Ders 6.1, Konu 3), flow boyut korumak zorundadır (Ders 6.1, Konu 5).

Üretken çekişmeli ağ (generative adversarial network, GAN) başka bir yol seçer. Model yoğunluğu hiç yazmaz; yalnız örnek üretir. Eğitim sinyalini ikinci bir ağ verir: ayırıcı (discriminator), gerçek örneği üretilenden ayırmaya çalışır. Ayırıcı ayıramıyorsa örnekler gerçekçidir. Bu yüzden GAN'a *örtük* (implicit) üretken model, eğitimine *olabilirlik gerektirmeyen* (likelihood-free) eğitim denir.

Bugün saf GAN, görüntü üretiminde difüzyonun gerisinde kalır. Ama çekişmeli kayıp iki yerde ana bileşendir: Stable Diffusion'ın otokodlayıcısı bir yama ayırıcısıyla eğitilir (Ders 0019) ve tek adımlı difüzyon modelleri çekişmeli damıtmayla elde edilir (Ders 0022). İkisinde de bu dersin formülleri (doymayan kayıp, R1 cezası) aynen kullanılır.

### Sezgi

İki oyuncu düşün. Üreteç (generator) *G*, rastgele bir *z*'yi bir örneğe çevirir: *x̃* = *G*(*z*). Ayırıcı *D*, bir girdinin gerçek olma olasılığını verir: *D*(*x*) ∈ (0, 1). Ayırıcı, gerçek örneğe 1'e yakın, üretilen örneğe 0'a yakın değer vermek ister. Üreteç ise kendi örneklerine 1'e yakın değer verdirmek ister. Ayırıcının sinyali, üretece "örneğini şu yöne kaydırırsan daha gerçek görünür" der.

![GAN akış şeması: gürültü, üreteç, ayırıcı ve iki kayıp](gorsel/k4-sek-01.png)

*Şekil 1. GAN'ın iki ağı. Gürültü *z* üreteçten geçer ve sahte örnek *x̃* olur. Ayırıcı hem gerçek hem sahte örneği görür ve gerçeklik olasılığını verir. Ayırıcı ikili sınıflandırma kaybıyla, üreteç ayırıcıyı yanıltacak yönde eğitilir. Üretecin gradyanı ayırıcının içinden geçer.*

İki kritik gözlem dersin geri kalanını yönetir. (1) Ayırıcı mükemmelse ne olur? Sahte örneklere hep 0 der; sigmoid düzleşir ve üreteç yön bilgisi alamaz. (2) Üreteç ayırıcının "en çok beğendiği" tek noktayı bulursa ne olur? Bütün örneklerini oraya yığar; bu mod çöküşüdür. Matematik bu iki gözlemi kesinleştirir ve çareleri (doymayan kayıp, Wasserstein-1, gradyan cezaları, iki zaman ölçeği) türetir.

### Matematik: adım adım

#### 1. Örtük model: itme dağılımı

*z* ∈ ℝ*k* bir taban dağılımdan gelsin: `z ∼ p_z` (çoğu zaman 𝒩(0, *I*)). Üreteç bir sinir ağıdır: *G*θ:ℝ*k* → ℝ*n*. Model dağılımı `p_G`, "*z*'yi çek, *G*'den geçir" işleminin ürettiği dağılımdır (itme dağılımı, pushforward). Bir *h* fonksiyonunun beklenen değeri iki yoldan aynı çıkar:

![Formül: E_{z\sim p_z}\big[h(G(z))\big] = E_{x\sim p_G}\big[h(x)\big]](gorsel/k4-form-01.png)

Bu, değişken değişiminin beklenen değer biçimidir (bilinçsiz istatistikçi kuralı). Önemli nokta: sol taraf yalnız örnek ister. `p_G (x)`'in değerini hesaplamak için *G*'yi tersine çevirmek ve Jacobian determinantı almak gerekir (Ders 6.1, Konu 5); *G* tersinir değilse ya da *k* < *n* ise bu imkânsızdır. Bu yüzden GAN eğitiminde `p_G (x)` hiç görünmez. Eğitim yalnız iki örnek kümesini karşılaştırır: {*x*ᵢ} ∼ *p*ᵥₑᵣᵢ ve {*G*(*z*ⱼ)}.

> **Sonuç: örtük model.** `p_G` yalnız örnekleyici olarak vardır. Eğitimin her terimi `E_(p_G)[·] = E_(p_z)[·∘G]` biçimindedir; yoğunluk değeri gerekmez.

#### 2. Ayırıcı: ikili sınıflandırıcı

Ayırıcı bir logit `a = f_ψ (x)` üretir; olasılık *D*(*x*) = *σ*(*a*) = 1/(1 + *e*⁻ᵃ)'dır. Gerçek örneğe etiket *y* = 1, sahteye *y* = 0 verilir. İkili çapraz entropi kaybı (UDL denklem 15.2-15.3):

![Formül: L_D = -E_{x\sim p_{\text{veri}}}\big[\ln D(x)\big] - E_{z\sim p_z}\big[\ln\big(1 - D(G(z))\big)\big]](gorsel/k4-form-02.png)

Gerçek ve sahte kümeler eşit boyutludur; yani ayırıcı iki sınıfa eşit önsel (1/2) verir. Kaybı en küçüklemek, şu değeri en büyüklemekle aynıdır:

![Formül: V(D, G) = E_{x\sim p_{\text{veri}}}\big[\ln D(x)\big] + E_{z\sim p_z}\big[\ln\big(1 - D(G(z))\big)\big] = -L_D](gorsel/k4-form-03.png)

Bu, Goodfellow ve arkadaşlarının (2014) değer fonksiyonudur (makale, denklem 1).

#### 3. Min-max amaç ve eğitim algoritması

Ayırıcı *V*'yi artırır; üreteç azaltır. Oyun:

![Formül: \min_G \max_D V(D, G)](gorsel/k4-form-04.png)

UDL bunu iki ayrı kayıba böler (denklem 15.5): ayırıcı `L_D`'yi, üreteç `L_G^(doymuş) = E_z[ln(1 − D(G(z)))]`'yi en küçükler. *V*'nin ilk terimi *G*'ye bağlı olmadığı için üretecin kaybından düşer. Pratikte iç maksimizasyon sonuna kadar çözülmez. Makalenin Algoritma 1'i (s. 4) şöyle ilerler:

![Türetme kartı: 3. Min-max amaç ve eğitim algoritması](gorsel/k4-tur-01.png)

*Türetme kartı: Min-max amaç ve eğitim algoritması (adımlar numaralı).*

Teori bölümü (makale §4) yoğunluk uzayında çalışır: *D* ve *G*'nin kapasitesi sınırsız kabul edilir. Aşağıdaki iki sonuç bu varsayımla geçerlidir.

#### 4. Sabit *G* için optimal ayırıcı (Önerme 1)

**Varsayımlar.** (i) *p*ᵥₑᵣᵢ ve `p_G`'nin yoğunlukları vardır. (ii) *D* her *x* için ayrı seçilebilen serbest bir fonksiyondur (parametrik kısıt yok).

![Türetme kartı: 4. Sabit G için optimal ayırıcı (Önerme 1)](gorsel/k4-tur-02.png)

*Türetme kartı: Sabit G için optimal ayırıcı (Önerme 1) (adımlar numaralı).*

**Bayes yorumu.** *y* ∈ {0, 1} etiketi eşit önselle seçilsin; *y* = 1 ise *x* ∼ *p*ᵥₑᵣᵢ, *y* = 0 ise `x ∼ p_G`. Bayes kuralı: *P*(*y* = 1|*x*) = (1/2*p*veri(*x*))/(1/2*p*veri(*x*) + 1/2*p**G*(*x*)) = *D*⋆(*x*). Yani optimal ayırıcı, gerçek sonsal sınıf olasılığıdır (UDL denklem 15.7; UDL bunu *I* = *J*, yani eşit küme boyutu için yazar). Logit biçimi de faydalıdır: logit *D*⋆(*x*) = ln(*p*veri(*x*))/(*p**G*(*x*)). Optimal ayırıcı log-yoğunluk oranını kestirir.

> **Sonuç: Önerme 1.** *G* sabitken *V*'yi en büyükleyen ayırıcı *D*⋆ = *p*veri/(*p*veri + *p**G*)'dir. `p_G = p_(veri)` ise her yerde *D*⋆ = 1/2.

#### 5. *D*⋆ yerine konunca: *V* = 2 JS − ln 4 (Teorem 1)

Kısaltma: *p* = *p*ᵥₑᵣᵢ, `q = p_G`, *m* = (*p* + *q*)/2 (karışım). Sanal eğitim ölçütü *C*(*G*) = max*D**V*(*D*, *G*) = *V*(*D*⋆*G*, *G*) (makale denklem 4).

![Türetme kartı: 5. D⋆ yerine konunca: V = 2 JS − ln 4 (Teorem 1)](gorsel/k4-tur-03.png)

*Türetme kartı: D⋆ yerine konunca: V = 2 JS − ln 4 (Teorem 1) (adımlar numaralı).*

**JS'nin üst sınırı.** *m* ≥ *p*/2 olduğu için *p*/*m* ≤ 2, yani ln(*p*/*m*) ≤ ln 2. Buradan KL(*p*‖*m*) ≤ ln 2 ve aynısı *q* için. Sonuç: 0 ≤ JS ≤ ln 2. JS simetriktir ve sınırlıdır; KL ise sınırsız olabilir. §7'de bu sınır bir sorun olarak geri döner.

**Kalite ve kapsama terimleri.** UDL (§15.2.1) iki KL terimini ayrı yorumlar. KL(*q*‖*m*), üretecin örnek koyduğu ama verinin az olduğu bölgeleri cezalar: *kalite*. KL(*p*‖*m*), verinin olduğu ama üretecin örnek koymadığı bölgeleri cezalar: *kapsama*. Ama üretecin doğrudan gördüğü kayıp terimi yalnız sahte örnekler üzerinden hesaplanır (denklem 15.6'nın ilk terimi); ikinci terim *G*'ye bağlı değildir. UDL bunu mod düşürmenin (mode dropping) olası nedeni olarak gösterir.

**Yakınsama (Önerme 2).** *D* her adımda en iyisine ulaşırsa ve `p_G` doğrudan güncellenirse, `sup_D V` fonksiyonu `p_G`'de dışbükeydir ve küçük adımlarla `p_G → p_(veri)` olur (makale §4.2). Uyarı: bu yoğunluk uzayındaki bir sonuçtur. Gerçekte *θ* güncellenir ve *V*, *θ*'da dışbükey değildir; makale bunu açıkça söyler. Garanti pratikte yoktur.

> **Sonuç: Teorem 1.** `max_D V(D, G) = 2 JS(p_(veri)‖p_G) − ln 4`. Tek genel en küçük `p_G = p_(veri)`, değeri −ln 4 ≈ −1,386.

#### 6. Doymuş kayıp başta gradyan vermez; doymayan kayıp verir

Üretecin kaybını logit `a = f_ψ (G(z))` cinsinden yaz. *D* = *σ*(*a*) ve *σ*′(*a*) = *σ*(*a*)(1 − *σ*(*a*)).

![Türetme kartı: 6. Doymuş kayıp başta gradyan vermez; doymayan kayıp verir](gorsel/k4-tur-04.png)

*Türetme kartı: Doymuş kayıp başta gradyan vermez; doymayan kayıp verir (adımlar numaralı).*

***D*⋆ altında doymayan amacın anlamı.** Ayırıcı optimal ve sabit kabul edilsin. Üretecin en küçüklediği:

![Formül: E_{x\sim p_G}\big[-\ln D^\star(x)\big] = E_{x\sim p_G}\Big[\ln\frac{p_{\text{veri}}(x)+p_G(x)}{p_{\text{veri}}(x)}\Big] = E_{x\sim p_G}\Big[\ln\Big(1 + \frac{p_G(x)}{p_{\text{veri}}(x)}\Big)\Big]](gorsel/k4-form-05.png)

Bu ifade, `p_G`'nin kütle koyduğu ama *p*ᵥₑᵣᵢ'nin küçük olduğu yerlerde büyüktür: kalitesiz örnek ağır cezalanır. Ama *p*ᵥₑᵣᵢ > 0, `p_G = 0` olan bölgeler beklenen değere hiç girmez: kaçırılan mod cezalanmaz. Doymayan kayıp gradyan sorununu çözer; kapsama sorununu çözmez.

**Adam bu farkı gizleyebilir.** Adam her parametrenin adımını √(*v̂*)'ye böler ([Aşama 3, Ders 6.3](../../asama-3/lessons/0011-rmsprop-adam.html)). Gradyan 100 kat küçülse de adım boyu yaklaşık aynı kalır. Kodun 6a bölümü bunu ölçer: SGD ile doymuş kayıp hiç ilerlemez, Adam ile ilerler. Bu, doymuş kaybı güvenli yapmaz: gradyan yönü gürültüye boğulabilir ve sayısal taban 10⁻⁸ civarında adım bozulur.

![Doymuş ve doymayan kaybın logite göre türevinin büyüklüğü](gorsel/k4-sek-02.png)

*Şekil 2. Üreteç kaybının logite göre türevinin büyüklüğü. Turuncu: doymuş kayıp ln(1 − *D*), türev *D*. Mavi: doymayan kayıp −ln *D*, türev 1 − *D*. Eğitimin başında ayırıcı sahteyi tanır (sol taraf): doymuş kayıp neredeyse sıfır gradyan verir, doymayan kayıp tam gradyan verir. Noktalar elle örnekteki *D* = 0,01 değeridir.*

> **Sonuç: doyma.** ∂ₐ ln(1 − *D*) = −*D*, ∂ₐ(−ln *D*) = −(1 − *D*). Ayırıcı sahteyi tanıdığında (*D* → 0) doymuş kayıp susar. Doymayan kayıp aynı sabit noktaya gider ve gradyanı korur. Ama kapsama sorununu çözmez.

#### 7. Örtüşmeyen dağılımlarda JS sabit kalır

*p* ve *q*'nun destekleri ayrık olsun: *p*(*x*) > 0 olan yerde *q*(*x*) = 0 ve tersi.

![Türetme kartı: 7. Örtüşmeyen dağılımlarda JS sabit kalır](gorsel/k4-tur-05.png)

*Türetme kartı: Örtüşmeyen dağılımlarda JS sabit kalır (adımlar numaralı).*

**Bu durum gerçekte olur mu?** UDL (§15.2.2) iki nedeni verir. Üretecin örnekleri, boyutu *z*'nin boyutunu geçmeyen bir alt uzayda (manifoldda) yaşar. Gerçek görüntüler de onları üreten fiziksel süreç yüzünden düşük boyutlu bir yapıdadır. Yüksek boyutlu uzayda iki düşük boyutlu yapının örtüşmesi beklenmez. UDL'nin Şekil 15.7'si (Arjovsky ve Bottou 2017'den) bunu ölçer: üreteç dondurulup ayırıcı eğitildikçe üretecin gradyanı log ölçekte hızla düşer.

**Somut örnek.** *p* = *U*[0, *w*], *q* = *U*[*θ*, *θ* + *w*], 0 ≤ *θ*. Örtüşme uzunluğu max(*w* − *θ*, 0)'dır.

- *θ* < *w*: örtüşen bölgede *p* = *q* = *m* = 1/*w*; ln(*p*/*m*) = 0. Yalnız *p*'nin olduğu bölge [0, *θ*), uzunluğu *θ*; orada ln(*p*/*m*) = ln 2. KL(*p*‖*m*) = (*θ*/*w*) ln 2. Simetriyle KL(*q*‖*m*) aynıdır. JS = (*θ*/*w*) ln 2.
- *θ* ≥ *w*: destekler ayrık; JS = ln 2.
- Tek formül: JS(*θ*) = min(*θ*/*w*, 1) ln 2. *θ* ≥ *w* için türevi sıfırdır.

Kodun 3. bölümü bunu ızgara üzerinde hesaplar ve formülle karşılaştırır. Aynı tabloda Wasserstein-1 uzaklığı *W*₁ = *θ* çıkar: her *θ*'da türevi 1'dir (Şekil 3).

![Kayan iki düzgün dağılım için JS ve W1](gorsel/k4-sek-03.png)

*Şekil 3. *U*[0, *w*] ile *U*[*θ*, *θ* + *w*] arasındaki uzaklık, *w* = 0,2. Mavi: JS sapması; destekler ayrılınca (*θ* ≥ *w*) ln 2'de donar ve üretece gradyan vermez. Yeşil: Wasserstein-1; her kaymada *θ*'ya eşittir; eğimi her yerde 1'dir: *θ* küçüldükçe (üreteç veriye yaklaştıkça) düzgün azalır. Değerler kodun 3. bölümünde ölçülür.*

> **Sonuç: örtüşmeme.** Destekler ayrıksa JS = ln 2 ve *C*(*G*) = 0, mesafe ne olursa olsun. Gradyan sıfırdır. Gerçek veri ve üreteç düşük boyutlu yapılarda yaşadığı için bu durum beklenir.

#### 8. Mod çöküşü ve salınım

**Tanımlar (UDL §15.1.4).** Mod düşürme (mode dropping): üreteç gerçekçi örnek verir ama verinin yalnız bir alt kümesini kapsar. Mod çöküşü (mode collapse): uç biçimi; üreteç *z*'yi büyük ölçüde yok sayar ve bütün örnekleri bir ya da birkaç noktaya yığar.

**Neden olur: sabit *D*'ye karşı en iyi *G*.** Gerçek eğitimde *G*, o anki *D*'ye karşı güncellenir; `max_D` çözülmüş değildir. *D* sabitken doymayan amaç `E_(x∼p_G)[−ln D(x)]`'dir.

![Türetme kartı: 8. Mod çöküşü ve salınım](gorsel/k4-tur-06.png)

*Türetme kartı: Mod çöküşü ve salınım (adımlar numaralı).*

**Salınım.** Çökmeden sonra ayırıcı o noktanın sahte olduğunu öğrenir ve orada *D*'yi düşürür. Üreteç bu kez *D*'nin en yüksek olduğu başka bir noktaya koşar. Salimans ve arkadaşları (2016, §3.2) bunu şöyle anlatır: ayırıcı her örneği ayrı işler; benzer örneklerin gradyanları aynı yöne bakar ve hepsi tek noktaya yarışır; çöküşten sonra ayırıcının gradyanı bu tek noktayı uzayda sürekli iter ve algoritma doğru entropiye yakınsamaz. Şu açıklama Salimans'tan değil, Goodfellow'un NIPS 2016 tutorial'ından gelir (o kaynak bu derste yok; adla anılır): eşzamanlı gradyan adımları `min_G max_D` ile `max_D min_G` arasında ayrım yapmaz. `max_D min_G` oyununda *G*, sabit *D*'ye en iyi cevabı verir; bu cevap da yukarıdaki gibi tek noktadır. Kodun 6b bölümü bu salınımı ölçer (Şekil 6, üst panel): baskın mod 6000 adımda 7 farklı mod arasında atlar.

UDL mod çöküşüne çare olarak mini-batch ayrımını önerir (§15.3, notlar s. 301): ayırıcı birden çok örneği birlikte görür ve çeşitlilik istatistiğini kullanır. Gradyan cezaları (§11) ve iki zaman ölçeği (§12, Heusel ve ark.) başka kaynaklardan gelir. Kapsamayı ölçmek için örnek kalitesinden ayrı bir ölçüt gerekir: Ders 6.1, Konu 1'deki kesinlik-geri çağırma (precision/recall) tam bunu ayırır.

#### 9. Wasserstein-1 uzaklığı

Wasserstein-1 (toprak taşıma, earth mover's) uzaklığı, bir dağılımın kütlesini ötekine taşımanın en küçük işidir; iş = kütle × taşınan mesafe (UDL §15.2.3).

**Ayrık biçim (UDL denklem 15.10-15.11).** *K* kutu, maliyet *C*ᵢⱼ = |*i* − *j*|. Taşıma planı *P*ᵢⱼ ≥ 0, *i*'den *j*'ye taşınan kütledir. *K* ve *C*ᵢⱼ UDL'nin gösterimidir: burada *K* sınıf sayısı değil kutu sayısıdır, *C* de maliyet matrisidir (§5'teki *C*(*G*) ölçütüyle ilgisi yok):

![Formül: W_1(p, q) = \min_{P \ge 0}\; \sum_{i,j} P_{ij}\,|i - j| \quad \text{koşul:}\quad \sum_j P_{ij} = p_i,\;\; \sum_i P_{ij} = q_j](gorsel/k4-form-06.png)

Koşullar, *P*'nin marjinalleri *p* ve *q* olan bir birleşik dağılım olduğunu söyler. Bu bir doğrusal programdır.

**Sürekli biçim (UDL denklem 15.14).** Π(*p*, *q*), marjinalleri *p* ve *q* olan bütün birleşik dağılımlar (eşleşmeler, couplings) olsun:

![Formül: W_1(p, q) = \inf_{\pi\in\Pi(p,q)} E_{(x, y)\sim\pi}\big[\|x - y\|\big]](gorsel/k4-form-07.png)

**Kayan dağılımlar.** *q*, *p*'nin *θ* kadar kaydırılmışı olsun: *y* = *x* + *θ*. Eşleşme *π*: *x* ∼ *p*, *y* = *x* + *θ*. Maliyeti |*θ*|. Hiçbir eşleşme daha az olamaz: `E_π[|x − y|] ≥ |E_π[y − x]| = |E_q[y] − E_p[x]| = |θ|` (mutlak değer dışbükeydir, Jensen). O hâlde *W*₁ = |*θ*|: destekler ayrık olsa da olmasa da. JS'den farkı budur.

**1B kapalı biçim.** Tek boyutta `W_1 (p, q) = ∫ |F_p (t) − F_q (t)| dt`'dir; *F* birikimli dağılım fonksiyonudur (CDF). Ayrık, birim aralıklı kutularda `W_1 = Σ_i|F_p (i) − F_q (i)|`. Elle örnek ve kodun 4. bölümü bunu doğrusal programla karşılaştırır.

#### 10. Kantorovich-Rubinstein ikiliği ve 1-Lipschitz eleştirmen

**İfade (UDL denklem 15.15).**

![Formül: W_1(p, q) = \sup_{\|f\|_L \le 1}\; \Big( E_{x\sim p}[f(x)] - E_{x\sim q}[f(x)] \Big)](gorsel/k4-form-08.png)

Burada `‖f‖_L ≤ 1`, *f*'nin 1-Lipschitz olduğu anlamına gelir: her *x*, *y* için |*f*(*x*) − *f*(*y*)| ≤ ‖*x* − *y*‖. Türevlenebilir *f* için bu, her yerde ‖∇*f*‖ ≤ 1 demektir.

**Kolay yön (zayıf dualite).** Herhangi bir eşleşme *π* ve herhangi bir 1-Lipschitz *f* al.

![Türetme kartı: 10. Kantorovich-Rubinstein ikiliği ve 1-Lipschitz eleştirmen](gorsel/k4-tur-07.png)

*Türetme kartı: Kantorovich-Rubinstein ikiliği ve 1-Lipschitz eleştirmen (adımlar numaralı).*

**Eşitlik: ayrık durumda tam ispat.** Birincil LP'nin ikincil problemi (Aşama 1, Ders 6.2, Konu 4'teki Lagrange dualitesi) şudur: *u*ᵢ satır koşullarına, *v*ⱼ sütun koşullarına ait çarpanlar olsun.

![Formül: \max_{u, v}\; \sum_i p_i u_i + \sum_j q_j v_j \quad \text{koşul:}\quad u_i + v_j \le C_{ij}\;\; \text{her } i, j](gorsel/k4-form-09.png)

LP'de güçlü dualite geçerlidir (birincil olurlu ve sınırlı): bu değer *W*₁'e eşittir. Şimdi bunun Lipschitz biçime indiğini göster. *C* bir metriktir: *C*ᵢᵢ = 0, *C*ᵢⱼ = *C*ⱼᵢ, üçgen eşitsizliği.

![Türetme kartı: 10. Kantorovich-Rubinstein ikiliği ve 1-Lipschitz eleştirmen](gorsel/k4-tur-08.png)

*Türetme kartı: Kantorovich-Rubinstein ikiliği ve 1-Lipschitz eleştirmen (adımlar numaralı).*

Tamsayı doğrusunda *C*ᵢⱼ = |*i* − *j*| için koşul komşu koşuluna iner: |*f*ᵢ₊₁ − *f*ᵢ| ≤ 1 yeterlidir (uzak çiftler için komşu farklarını topla). Bu, UDL'nin denklem 15.12-15.13'üdür. Sürekli durumdaki eşitlik aynı fikrin sonsuz boyutlu sürümüdür; ispatı ölçü kuramı ister, burada yapılmaz.

**Wasserstein GAN.** *f*'yi bir ağla `f_ψ` temsil et; buna ayırıcı yerine eleştirmen (critic) denir, çünkü olasılık değil gerçek sayı verir (sigmoid yok). Eleştirmen `E_(p_(veri))[f] − E_(p_G)[f]`'yi büyütür; üreteç küçültür. Eleştirmen kaybı UDL denklem 15.16'dır; üreteç kaybı onun *G*'ye bağlı terimidir (işaret ters):

![Formül: L_{\text{eleştirmen}} = E_{z}\big[f_\psi(G(z))\big] - E_{x\sim p_{\text{veri}}}\big[f_\psi(x)\big], \qquad L_G = -E_{z}\big[f_\psi(G(z))\big]](gorsel/k4-form-10.png)

Kısıt: `‖∇_x f_ψ (x)‖ ≤ 1` her yerde (denklem 15.17). Arjovsky ve arkadaşlarının (2017) ilk çözümü ağırlıkları kırpmaktır (ör. ±0,01). Sonraki çözümler gradyan cezası ve spektral normalizasyondur (UDL Böl. 15 notları). Spektral normalizasyon, her katmanın ağırlık matrisini en büyük tekil değerine böler; doğrusal katmanın Lipschitz sabiti tam bu değerdir (spektral norm = *σ*₁, [Aşama 1, Ders 6.1, Konu 2](../../asama-1/lessons/0002-ozayrisim-svd-dusuk-rutbe.html)).

![Elle örnekteki ayrık taşıma planı](gorsel/k4-sek-04.png)

*Şekil 4. Elle örnekteki en iyi taşıma planı (kodun 4. bölümündeki doğrusal program çözümü). Oklar üstteki *p*ᵥₑᵣᵢ'den alttaki `p_G`'ye taşınan kütleyi gösterir; sağdaki liste her okun kütlesini ve mesafesini verir. Toplam iş 0,2·1 + 0,2·3 + 0,1·1 + 0,2·2 = 1,3. İkincil çözüm *f* = (3, 2, 1, 0) aynı değeri verir.*

> **Sonuç: Kantorovich-Rubinstein.** `W_1 (p, q) = sup_(‖f‖_L≤1) E_p[f] − E_q[f]`. Eleştirmen bu supremumu bir ağla kestirir. Kısıt eleştirmenin girdiye göre gradyanına konur. *W*₁, destekler ayrık olsa da mesafeyle sürekli değişir.

#### 11. Gradyan cezaları: WGAN-GP ve R1

**WGAN-GP (Gulrajani ve ark., 2017).** Ağırlık kırpma yerine, gradyan normunun 1'den sapmasını cezalayan bir terim eklenir (UDL §15.2.6):

![Formül: L_{\text{eleştirmen}} = E_{\tilde x\sim p_G}\big[f(\tilde x)\big] - E_{x\sim p_{\text{veri}}}\big[f(x)\big] + \lambda\, E_{\hat x}\Big[\big(\|\nabla_{\hat x} f(\hat x)\|_2 - 1\big)^2\Big]](gorsel/k4-form-11.png)

Ceza noktası *x̂* = *ε* *x* + (1 − *ε*) *x̃*, *ε* ∼ *U*[0, 1]: gerçek ve sahte örnek arasındaki doğru parçasından rastgele bir nokta. Gerekçe (makalenin önermesi; o makale bu dersin kaynakları arasında yok, ispat burada yapılmaz): en iyi eleştirmen, en iyi taşıma planının eşleştirdiği noktalar arasındaki doğrular üzerinde birim gradyan normuna sahiptir. Lipschitz kısıtı "her yerde ≤ 1" iken ceza yalnız örneklenen noktalarda ve iki yönlü (= 1'e çeker) uygulanır; bu bir yaklaşımdır. Yaygın değer *λ* = 10'dur.

**R1 düzenlileştirmesi (Mescheder ve ark., 2018).** Standart (sigmoid logitli) ayırıcıya uygulanır; ceza yalnız gerçek veride ve sıfır merkezlidir:

![Formül: R_1(\psi) = \frac{\gamma}{2}\, E_{x\sim p_{\text{veri}}}\Big[\big\|\nabla_x f_\psi(x)\big\|_2^2\Big]](gorsel/k4-form-12.png)

Burada `f_ψ` ayırıcının logitidir. Ayırıcının kaybına eklenir: `L_D + R_1`. Neden işe yarar:

![Türetme kartı: 11. Gradyan cezaları: WGAN-GP ve R1](gorsel/k4-tur-09.png)

*Türetme kartı: Gradyan cezaları: WGAN-GP ve R1 (adımlar numaralı).*

İki ceza karıştırılmamalıdır. WGAN-GP: eleştirmen (sigmoid yok), ara noktada, hedef norm 1. R1: ayırıcı logiti, yalnız gerçek veride, hedef norm 0. ADD makalesi (Ders 0022) ayırıcı kaybına bir *γR*₁ terimi ekler (Sauer ve ark., 2023, denklem 3). ADD gradyanı piksele göre değil, her ayırıcı başlığının girdisi olan özniteliklere (dondurulmuş öznitelik çıkarıcının çıktısına) göre alır. Makale R1'in özellikle 128 pikselden büyük çözünürlükte yararlı olduğunu yazar.

> **Sonuç: cezalar.** WGAN-GP: `λE_(x̂)[(‖∇f(x̂)‖ − 1)^2]`, *x̂* gerçek-sahte arasında. R1: `(γ/2)E_(p_(veri))[‖∇_x f(x)‖^2]`, yalnız gerçek veride. Kod 5. bölüm ikisini bilinen gradyanlı bir fonksiyonda doğrular.

#### 12. İki zaman ölçekli öğrenme oranı (TTUR)

Heusel ve arkadaşları (2017) ayırıcıya ve üretece ayrı öğrenme oranı verir (makale denklem 1):

![Formül: w_{n+1} = w_n + b(n)\big(g(\theta_n, w_n) + M^{(w)}_n\big), \qquad \theta_{n+1} = \theta_n + a(n)\big(h(\theta_n, w_n) + M^{(\theta)}_n\big)](gorsel/k4-form-13.png)

*w*: ayırıcı parametreleri, *b*(*n*): ayırıcının öğrenme oranı; *θ*: üreteç, *a*(*n*): üretecin oranı; *M*: mini-batch gürültüsü. Bu simgeler makalenin gösterimidir: *a*(*n*) ve *b*(*n*), §2 ve §6'daki logit *a* ile ilgisizdir; ikisi de öğrenme oranıdır (dersin geri kalanında `η_G`, `η_D`). Yakınsama varsayımlarından (A2) biri *a*(*n*) = *o*(*b*(*n*))'dir: üreteç asimptotik olarak daha yavaş zaman ölçeğinde güncellenir. Bu varsayımlar altında güncellemeler durağan bir yerel Nash dengesine yakınsar (Borkar 1997'nin teoremi, makalede Teorem 1).

Sezgi, Teorem 1'in varsayımıyla aynıdır: *G* yavaş değişirse *D* her an kendi en iyisine (*D*⋆*G*) yakın kalır. *G* çok hızlıysa ayırıcının öğrendiğini kullanmadan onu sürekli yeni bölgelere sürükler. Uyarı (makale s. 4): öğrenme oranları doğrudan "bozulma büyüklüğüne" çevrilemez; makalenin bazı deneylerinde üretecin oranı ayırıcınınkinden büyüktür (Şekil 1: ayırıcı 10⁻⁵, üreteç 10⁻⁴). Kural "ayırıcının oranı her zaman büyük olsun" değildir; "ayırıcı, üretecin hareketini izleyebilsin" demektir. Kodun 6b-6c bölümlerinde `η_G = 10^(−3)`, `η_D = 10^(−4)` mod çöküşü ve salınım verir; `η_G = 10^(−4)`, `η_D = 10^(−3)` daha kararlıdır. 6d aynı hızlı ayarda R1'i dener: *γ* = 0,1 çöküşü kaldırmaz, *γ* = 10 kaldırır.

#### 13. GAN'ın bugünkü yeri

- **Latent difüzyonun otokodlayıcısı (Ders 0019).** Stable Diffusion'ın otokodlayıcısı algısal kayıp ve yama tabanlı (patch-based) çekişmeli kayıpla eğitilir (Rombach ve ark., 2022, §3.1 ve Ek G). Yama ayırıcısı her küçük bölge için ayrı "gerçek mi" kararı verir. Amaç, yalnız L1/L2 kaybının verdiği bulanıklığı önlemek ve yerel gerçekçiliği zorlamaktır. Bu, bu dersteki min-max oyunun bir kayıp terimi olarak kullanılmasıdır.
- **Çekişmeli damıtma (Ders 0022).** ADD, çok adımlı bir difüzyon öğretmenini tek ya da birkaç adımlı öğrenciye damıtır. Öğrencinin kaybında bir çekişmeli terim vardır; ayırıcı hinge kaybı ve R1 cezasıyla eğitilir (Sauer ve ark., 2023, §3.2, denklem 2-3).

İki kullanımda da ayırıcı tek başına üretim yapmaz. Ana sinyali başka bir kayıp verir (yeniden kurma ya da damıtma); ayırıcı keskinlik ve gerçekçilik ekler. Bu dersin sorunları (doyma, salınım) orada da vardır; çareler de aynıdır.

### Elle örnek: dört noktalı dağılımlar

*x* ∈ {0, 1, 2, 3}. Gerçek dağılım *p* = *p*ᵥₑᵣᵢ = (0,5; 0,3; 0,2; 0). Üreteç dağılımı `q = p_G = (0,1; 0,2; 0,3; 0,4)`.

#### Adım 1: optimal ayırıcı

- *x* = 0: *D*⋆ = 0,5/(0,5 + 0,1) = 0,5/0,6 = 0,833333.
- *x* = 1: 0,3/0,5 = 0,6.
- *x* = 2: 0,2/0,5 = 0,4.
- *x* = 3: 0/0,4 = 0. Burada yalnız üreteç kütle koyar; ayırıcı "kesin sahte" der.

Noktasal denetim, *x* = 0: *ϕ*(*d*) = 0,5 ln *d* + 0,1 ln(1 − *d*). *ϕ*′(*d*) = 0,5/*d* − 0,1/(1 − *d*) = 0 ⇒ 0,5(1 − *d*) = 0,1*d* ⇒ 0,5 = 0,6*d* ⇒ *d* = 0,833333.

#### Adım 2: *V*(*D*⋆, *G*)

Gerekli logaritmalar: ln 0,833333 = −0,182322; ln 0,6 = −0,510826; ln 0,4 = −0,916291; ln(1/6) = −1,791759.

- ∑*x**p*ln *D*⋆: 0,5·(−0,182322) = −0,091161; 0,3·(−0,510826) = −0,153248; 0,2·(−0,916291) = −0,183258; *x* = 3'te *p* = 0, terim 0. Toplam −0,427667.
- 1 − *D*⋆ = (0,166667; 0,4; 0,6; 1). ∑*x**q*ln(1 − *D*⋆): 0,1·(−1,791759) = −0,179176; 0,2·(−0,916291) = −0,183258; 0,3·(−0,510826) = −0,153248; 0,4·ln 1 = 0. Toplam −0,515682.
- *V*(*D*⋆, *G*) = −0,427667 − 0,515682 = −0,943349 (kod altı basamakta −0,943348 verir; fark yuvarlamadır).

#### Adım 3: JS ve 2 JS − ln 4

- Karışım *m* = (*p* + *q*)/2 = (0,3; 0,25; 0,25; 0,2).
- KL(*p*‖*m*) = 0,5 ln(0,5/0,3) + 0,3 ln(0,3/0,25) + 0,2 ln(0,2/0,25) = 0,5·0,510826 + 0,3·0,182322 + 0,2·(−0,223144) = 0,255413 + 0,054697 − 0,044629 = 0,265481.
- KL(*q*‖*m*) = 0,1 ln(0,1/0,3) + 0,2 ln(0,2/0,25) + 0,3 ln(0,3/0,25) + 0,4 ln(0,4/0,2) = −0,109861 − 0,044629 + 0,054697 + 0,277259 = 0,177465.
- JS = (1/2)(0,265481 + 0,177465) = 0,221473 (kod: 0,221473).
- 2 JS − ln 4 = 0,442946 − 1,386294 = −0,943348. Adım 2 ile aynı (Adım 2'deki son basamak farkı ara yuvarlamadır); kod farkı 1,1×10⁻¹⁶ ölçer.

#### Adım 4: üretecin gradyanı

Ayırıcı bir sahte örneğe *D* = 0,01 versin. Logit *a* = ln(0,01/0,99) = −4,5951.

- Doymuş: ∂ₐ ln(1 − *D*) = −*D* = −0,01.
- Doymayan: ∂ₐ(−ln *D*) = −(1 − *D*) = −0,99.
- Oran 0,01/0,99 = 0,010101. Doymuş kaybın gradyanı yaklaşık 100 kat küçüktür. *D* = 0,001 için oran 0,001001.

#### Adım 5: Wasserstein-1, iki yoldan

- **CDF yolu.** *F*ₚ = (0,5; 0,8; 1,0; 1,0), `F_q = (0,1; 0,3; 0,6; 1,0)`. Farkların mutlak değeri (0,4; 0,5; 0,4; 0). Toplam *W*₁ = 1,3.
- **İkincil yol.** *p* − *q* = (0,4; 0,1; −0,1; −0,4). *f*'yi soldan sağa birer azalt: *f* = (3, 2, 1, 0); komşu farkları 1, koşul sağlanır. Σ(*p* − *q*)*f* = 0,4·3 + 0,1·2 − 0,1·1 − 0,4·0 = 1,2 + 0,2 − 0,1 = 1,3.
- **Birincil yol.** Şekil 4'teki plan: 0,1 kütle yerinde kalır (iş 0), 0,2 kütle 1 adım, 0,2 kütle 3 adım, 0,1 kütle 1 adım, 0,2 kütle 2 adım, 0,2 yerinde. İş 0,2 + 0,6 + 0,1 + 0,4 = 1,3. Üç yol aynı sonucu verir: ikilik eşitliği.

Gözlem: *x* = 3'te *p* = 0, *q* = 0,4. JS bu noktaya ln 2 katkıyla "tavan" bir ceza verir; ne kadar uzakta olduğunu bilmez. *W*₁ ise bu kütleyi en yakın veri noktasına taşımanın mesafesini sayar.

### Kod: sıfırdan ve doğrulama

Dosya: `asama-6/kod/0004_gan_halka.py`. Altı bölüm vardır. 1-5 küçük sayısal denetimlerdir; 6. bölüm 2B halka üzerinde GAN eğitir. İş küçüktür; GPU kullanılmaz. Eğitim koşuları 8 süreçte paralel çalışır (her süreç tek iş parçacığı); bu makinede toplam süre yaklaşık 2 dakikadır. Tohumlar sabittir; iki ardışık çalıştırma aynı çıktıyı verdi. Çalıştırma:

```
asama-5/.venv-gpu/Scripts/python.exe asama-6/kod/0004_gan_halka.py
```

```
"""Ders 04 — GAN: min-max amaç ve optimal ayırıcı.

Bölümler:
 1. Elle örnek: ayrık dağılımlarda D*, V(D*, G) ve 2 JS - ln 4.
 2. Doymuş ve doymayan kaybın logit gradyanı.
 3. Örtüşmeyen dağılımlarda JS sabit, W1 doğrusal.
 4. Kantorovich-Rubinstein: ayrık W1'in birincil ve ikincil LP çözümü.
 5. WGAN-GP ve R1 cezalarının autograd ile hesabı.
 6. 2B halka (8 Gauss) üzerinde GAN: doymuş/doymayan, mod çöküşü, R1.

Çalıştırma (CPU yeterli, GPU kullanılmaz):
    asama-5/.venv-gpu/Scripts/python.exe asama-6/kod/0004_gan_halka.py
"""
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linprog
from scipy.stats import wasserstein_distance

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

torch.set_num_threads(4)
CIKTI = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cikti")
os.makedirs(CIKTI, exist_ok=True)


# ---------------------------------------------------------------- 1. Elle örnek
def js(p, q):
    """Jensen-Shannon sapması (nat). 0 * ln 0 = 0 kuralı uygulanır."""
    m = (p + q) / 2
    def kl(a, b):
        k = a > 0
        return float(np.sum(a[k] * np.log(a[k] / b[k])))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def bolum1():
    print("=== 1. Elle örnek: D*, V(D*, G) ve 2 JS - ln 4 ===")
    p = np.array([0.5, 0.3, 0.2, 0.0])   # p_veri, x = 0, 1, 2, 3
    q = np.array([0.1, 0.2, 0.3, 0.4])   # p_G
    d_yildiz = p / (p + q)               # Önerme 1: D*(x) = p_veri / (p_veri + p_G)
    print("D*        :", np.round(d_yildiz, 6))
    # V(D, G) = sum_x [ p ln D + q ln(1 - D) ]; p = 0 olan terim 0 sayılır
    def V(d):
        a = np.where(p > 0, p * np.log(np.where(p > 0, d, 1.0)), 0.0)
        b = np.where(q > 0, q * np.log(np.where(q > 0, 1 - d, 1.0)), 0.0)
        return float(a.sum() + b.sum()), a, b
    v, a, b = V(d_yildiz)
    print("p ln D*   :", np.round(a, 6), " toplam", round(float(a.sum()), 6))
    print("q ln(1-D*):", np.round(b, 6), " toplam", round(float(b.sum()), 6))
    j = js(p, q)
    print(f"V(D*, G) = {v:.6f}   JS = {j:.6f}   2 JS - ln 4 = {2 * j - math.log(4):.6f}")
    print(f"fark |V - (2 JS - ln 4)| = {abs(v - (2 * j - math.log(4))):.2e}  (eşik 1e-12)")
    # noktasal maksimizasyon: her x için d -> p ln d + q ln(1 - d) ızgarada en büyük nerede?
    d_izgara = np.linspace(1e-6, 1 - 1e-6, 1_000_001)
    for i in range(3):   # x = 3'te p = 0: en iyi D = 0 (sınırda), ızgara dışı
        f = p[i] * np.log(d_izgara) + q[i] * np.log(1 - d_izgara)
        print(f"x={i}: ızgara argmax = {d_izgara[f.argmax()]:.6f}   u/(u+v) = {d_yildiz[i]:.6f}")
    # rastgele D'ler V(D*)'yi geçemez
    rng = np.random.default_rng(0)
    rastgele = max(V(np.clip(rng.uniform(size=4), 1e-9, 1 - 1e-9))[0] for _ in range(100_000))
    print(f"100000 rastgele D içinde en büyük V = {rastgele:.6f}  <=  V(D*) = {v:.6f}")
    print(f"p_G = p_veri iken: D* = 0.5, V = {2 * math.log(0.5):.6f}  (-ln 4 = {-math.log(4):.6f})")


# ---------------------------------------------------------------- 2. Gradyan analizi
def bolum2():
    print("\n=== 2. Logit a'ya göre üreteç kaybının türevi (D = sigmoid(a)) ===")
    print("   D(G(z))      a     doymuş dL/da   doymayan dL/da   oran")
    for d in [0.001, 0.01, 0.1, 0.5, 0.9]:
        a = torch.tensor(math.log(d / (1 - d)), dtype=torch.float64, requires_grad=True)
        L_doy = torch.log(1 - torch.sigmoid(a))     # en küçüklenir: ln(1 - D)
        g1, = torch.autograd.grad(L_doy, a)
        L_dym = -F.logsigmoid(a)                     # en küçüklenir: -ln D
        g2, = torch.autograd.grad(L_dym, a)
        print(f"   {d:7.3f}  {a.item():8.4f}   {g1.item():12.6f}   {g2.item():14.6f}   {g1.item() / g2.item():.6f}")


# ---------------------------------------------------------------- 3. JS ve W1
def bolum3():
    print("\n=== 3. U[0, w] ile U[theta, theta + w]: JS ve W1 (w = 0.2) ===")
    w, n = 0.2, 200_000
    x = np.linspace(-1, 2, 300_001)
    dx = x[1] - x[0]
    rng = np.random.default_rng(1)
    s0 = rng.uniform(0, w, n)
    print("  theta   JS (ızgara)  JS formül   W1 (örnek)  W1 formül")
    for th in [0.0, 0.05, 0.1, 0.2, 0.5, 1.0]:
        p = ((x >= 0) & (x < w)).astype(float) / w * dx
        q = ((x >= th) & (x < th + w)).astype(float) / w * dx
        p, q = p / p.sum(), q / q.sum()
        w1 = wasserstein_distance(s0, rng.uniform(th, th + w, n))
        print(f"  {th:5.2f}   {js(p, q):10.6f}  {min(th / w, 1) * math.log(2):9.6f}   {w1:10.6f}  {th:9.6f}")
    print(f"  ln 2 = {math.log(2):.6f}: theta >= w iken JS sabit, türevi 0")


# ---------------------------------------------------------------- 4. KR ikiliği
def bolum4():
    print("\n=== 4. Kantorovich-Rubinstein: ayrık W1, birincil ve ikincil LP ===")
    p = np.array([0.5, 0.3, 0.2, 0.0])
    q = np.array([0.1, 0.2, 0.3, 0.4])
    K = len(p)
    c = np.abs(np.arange(K)[:, None] - np.arange(K)[None, :]).astype(float).ravel()
    A = np.zeros((2 * K, K * K))
    for i in range(K):
        A[i, i * K:(i + 1) * K] = 1          # sum_j P_ij = p_i
        A[K + i, i::K] = 1                   # sum_i P_ij = q_j
    birincil = linprog(c, A_eq=A, b_eq=np.concatenate([p, q]), bounds=(0, None), method="highs")
    P = birincil.x.reshape(K, K)
    # ikincil: en büyükle sum_i (p_i - q_i) f_i, |f_{i+1} - f_i| <= 1 ; linprog en küçükler
    Aub = np.zeros((2 * (K - 1), K))
    for i in range(K - 1):
        Aub[2 * i, i + 1], Aub[2 * i, i] = 1, -1
        Aub[2 * i + 1, i + 1], Aub[2 * i + 1, i] = -1, 1
    ikincil = linprog(-(p - q), A_ub=Aub, b_ub=np.ones(2 * (K - 1)), bounds=(None, None), method="highs")
    f = ikincil.x - ikincil.x[-1]           # f sabit kayma dışında belirli; son eleman 0
    cdf = np.abs(np.cumsum(p) - np.cumsum(q)).sum()
    print("ulaştırma planı P:\n", np.round(P, 4) + 0.0)        # + 0.0: "-0." yazımını siler
    print(f"birincil min <P, C> = {birincil.fun:.6f}")
    print(f"ikincil max sum (p - q) f = {-ikincil.fun:.6f}   f = {np.round(f, 4)}")
    print(f"1B formül sum |F_p - F_q| = {cdf:.6f}")
    print(f"fark |birincil - ikincil| = {abs(birincil.fun + ikincil.fun):.2e}  (eşik 1e-9)")


# ---------------------------------------------------------------- 5. GP ve R1
def bolum5():
    print("\n=== 5. WGAN-GP ve R1 cezası: f(x) = 3 x1 + 4 x2 (||grad f|| = 5) ===")
    torch.manual_seed(0)
    f = lambda x: 3 * x[:, 0] + 4 * x[:, 1]
    x_veri = torch.randn(64, 2)
    x_sahte = torch.randn(64, 2) + 3
    eps = torch.rand(64, 1)
    x_ara = (eps * x_veri + (1 - eps) * x_sahte).requires_grad_(True)   # ara nokta
    g, = torch.autograd.grad(f(x_ara).sum(), x_ara, create_graph=True)
    lam = 10.0
    gp = lam * ((g.norm(dim=1) - 1) ** 2).mean()
    x_v = x_veri.clone().requires_grad_(True)
    g2, = torch.autograd.grad(f(x_v).sum(), x_v, create_graph=True)
    gamma = 0.1
    r1 = gamma / 2 * (g2.pow(2).sum(1)).mean()
    print(f"GP  = lambda * (5 - 1)^2 = {gp.item():.4f}   (beklenen {lam * 16:.4f})")
    print(f"R1  = gamma/2 * 5^2      = {r1.item():.4f}   (beklenen {gamma / 2 * 25:.4f})")


# ---------------------------------------------------------------- 6. Halka GAN
R_HALKA, SIG, K_MOD = 2.0, 0.05, 8
MERKEZ = torch.tensor([[R_HALKA * math.cos(2 * math.pi * k / K_MOD),
                        R_HALKA * math.sin(2 * math.pi * k / K_MOD)] for k in range(K_MOD)])


def veri_ornekle(n, gen):
    k = torch.randint(0, K_MOD, (n,), generator=gen)            # mod seç (eşit olasılık)
    return MERKEZ[k] + SIG * torch.randn(n, 2, generator=gen)    # merkeze küçük Gauss gürültüsü


def mlp(giris, cikis, gizli=128, derinlik=3):
    katmanlar, d = [], giris
    for _ in range(derinlik):
        katmanlar += [nn.Linear(d, gizli), nn.ReLU()]
        d = gizli
    katmanlar.append(nn.Linear(d, cikis))
    return nn.Sequential(*katmanlar)


def olc(x):
    """kapsanan mod sayısı, kalite oranı, mod başına örnek sayısı, en yakın moda ortalama uzaklık."""
    uz = torch.cdist(x, MERKEZ)
    en_yakin, k = uz.min(1)
    iyi = en_yakin < 3 * SIG                                   # 3 sigma içinde: "kaliteli" örnek
    sayi = torch.bincount(k[iyi], minlength=K_MOD)
    kapsanan = int((sayi >= 0.2 * len(x) / K_MOD).sum())       # payının en az %20'si gelen mod
    return kapsanan, float(iyi.float().mean()), sayi, float(en_yakin.mean())


def egit(kayip, lr_g, lr_d, gamma, adim, tohum, g_opt="adam", kayit=0):
    torch.manual_seed(tohum)
    gen = torch.Generator().manual_seed(1000 + tohum)
    G, D = mlp(2, 2), mlp(2, 1)                                # z boyutu 2; D logit verir
    if g_opt == "sgd":
        oG = torch.optim.SGD(G.parameters(), lr=lr_g)
    else:
        oG = torch.optim.Adam(G.parameters(), lr=lr_g, betas=(0.5, 0.999))
    oD = torch.optim.Adam(D.parameters(), lr=lr_d, betas=(0.5, 0.999))
    z_sabit = torch.randn(2000, 2, generator=gen)              # ölçüm için hep aynı z
    B, gecmis, gnorm = 256, [], []
    for t in range(1, adim + 1):
        # --- ayırıcı adımı: en küçükle -ln D(x) - ln(1 - D(G(z))) [+ R1]
        x = veri_ornekle(B, gen).requires_grad_(gamma > 0)
        x_sahte = G(torch.randn(B, 2, generator=gen)).detach()
        a_veri, a_sahte = D(x), D(x_sahte)
        L_D = F.softplus(-a_veri).mean() + F.softplus(a_sahte).mean()   # softplus(-a) = -ln sigmoid(a)
        if gamma > 0:
            g, = torch.autograd.grad(a_veri.sum(), x, create_graph=True)
            L_D = L_D + gamma / 2 * g.pow(2).sum(1).mean()      # R1: yalnız gerçek veride
        oD.zero_grad()
        L_D.backward()
        oD.step()
        # --- üreteç adımı
        a = D(G(torch.randn(B, 2, generator=gen)))
        if kayip == "doymus":
            L_G = -F.softplus(a).mean()          # ln(1 - sigmoid(a)) = -softplus(a)
        else:
            L_G = F.softplus(-a).mean()          # -ln sigmoid(a)
        oG.zero_grad()
        L_G.backward()
        gnorm.append(float(torch.sqrt(sum(p.grad.pow(2).sum() for p in G.parameters()))))
        oG.step()
        if kayit and t % kayit == 0:
            with torch.no_grad():
                _, _, sayi, _ = olc(G(z_sabit))
            gecmis.append(sayi.numpy() / len(z_sabit))
    with torch.no_grad():
        ornek = G(z_sabit)
    return ornek, np.array(gecmis), np.array(gnorm)


def is_calistir(ad_ve_ayar):
    """Paralel işçi: tek bir eğitim koşusu. Her süreç tek iş parçacığı kullanır."""
    torch.set_num_threads(1)
    ad, ayar = ad_ve_ayar
    return ad, egit(**ayar)


def bolum6():
    isler = {
        "doymus_sgd": dict(kayip="doymus", lr_g=0.05, lr_d=1e-3, gamma=0.0, adim=2000, tohum=0, g_opt="sgd"),
        "doymayan_sgd": dict(kayip="doymayan", lr_g=0.05, lr_d=1e-3, gamma=0.0, adim=2000, tohum=0, g_opt="sgd"),
        "doymus_adam": dict(kayip="doymus", lr_g=1e-4, lr_d=1e-3, gamma=0.0, adim=2000, tohum=0),
        "g_hizli": dict(kayip="doymayan", lr_g=1e-3, lr_d=1e-4, gamma=0.0, adim=6000, tohum=0, kayit=100),
    }
    for gamma in [0.0, 0.1, 10.0]:                             # G hızlı ayarı: R1 var/yok, üç tohum
        for tohum in [0, 1, 2]:
            if gamma > 0 or tohum > 0:                         # (0.0, 0) yukarıdaki "g_hizli" koşusudur
                isler[f"ghizli_{gamma}_{tohum}"] = dict(kayip="doymayan", lr_g=1e-3, lr_d=1e-4, gamma=gamma,
                                                       adim=6000, tohum=tohum, kayit=100)
    isler["ghizli_0.0_0"] = isler["g_hizli"]
    for gamma in [0.0, 0.1]:
        for tohum in [0, 1, 2]:
            isler[f"ttur_{gamma}_{tohum}"] = dict(kayip="doymayan", lr_g=1e-4, lr_d=1e-3, gamma=gamma,
                                                 adim=6000, tohum=tohum, kayit=100)
    sira = sorted(isler.items(), key=lambda kv: -kv[1]["adim"] * (2 if kv[1]["gamma"] > 0 else 1))
    with ProcessPoolExecutor(max_workers=8) as havuz:          # 17 farklı koşu, en uzunlar önce
        S = dict(havuz.map(is_calistir, [kv for kv in sira if kv[0] != "ghizli_0.0_0"]))
    S["ghizli_0.0_0"] = S["g_hizli"]

    print("\n=== 6a. Doymuş ve doymayan kayıp, üreteç SGD (lr 0.05), 2000 adım ===")
    print("            grad normu: adım 1      adım 10     adım 100    adım 1000   | en yakın moda uzaklık")
    for ad in ["doymus_sgd", "doymayan_sgd"]:
        ornek, _, gn = S[ad]
        m, kal, _, uz = olc(ornek)
        print(f"{ad:12s}  {gn[0]:.2e}   {gn[9]:.2e}   {gn[99]:.2e}   {gn[999]:.2e}   | {uz:.3f} (mod = {m})")
    oran = S["doymus_sgd"][2][100:300].mean() / S["doymayan_sgd"][2][100:300].mean()
    print(f"adım 101-300 ort. grad normu oranı doymuş/doymayan = {oran:.2e}  (eşik < 1e-2)")
    ornek, _, gn = S["doymus_adam"]
    m, kal, _, uz = olc(ornek)
    print(f"doymuş + Adam (lr_G 1e-4): grad normu adım 100 = {gn[99]:.2e} | uzaklık = {uz:.3f} | mod = {m}")
    sonuc = {"doymus": S["doymus_sgd"][0], "doymayan": S["doymayan_sgd"][0]}

    print("\n=== 6b. Üreteç hızlı (lr_G = 1e-3, lr_D = 1e-4), doymayan, 6000 adım ===")
    ornek_a, gecmis_a, _ = S["g_hizli"]
    baskin = [int(h.argmax()) if h.max() > 0.05 else -1 for h in gecmis_a]
    print("her 500 adımda baskın mod (-1: hiçbir mod %5 almıyor):", baskin[4::5])
    print("ziyaret edilen farklı baskın mod sayısı:", len(set(b for b in baskin if b >= 0)))
    print("en çok iki mod kapsanan kayıt oranı (60 kayıt):",
          round(float(np.mean([(h > 0.025).sum() <= 2 for h in gecmis_a])), 3))
    m, kal, _, _ = olc(ornek_a)
    print(f"son durum: mod = {m}, kalite = {kal:.3f}")

    print("\n=== 6c. TTUR (lr_G = 1e-4, lr_D = 1e-3), doymayan, 6000 adım, R1 var/yok ===")
    tablo, kayitlar = {}, {}
    for gamma in [0.0, 0.1]:
        modlar = []
        for tohum in [0, 1, 2]:
            ornek, gecmis, _ = S[f"ttur_{gamma}_{tohum}"]
            m, kal, sayi, _ = olc(ornek)
            modlar.append(m)
            if tohum == 0:
                kayitlar[gamma] = (ornek, gecmis)
            print(f"gamma={gamma:3.1f} tohum={tohum}: mod = {m}, kalite = {kal:.3f}, mod başına = {sayi.tolist()}")
        tablo[gamma] = np.mean(modlar)
    print(f"ortalama mod: R1 yok = {tablo[0.0]:.2f}, R1 (gamma = 0.1) = {tablo[0.1]:.2f}")
    print("doğrulama: R1 ortalaması >= 7 ve R1'siz ortalamadan büyük ->",
          "GEÇTİ" if tablo[0.1] >= 7 and tablo[0.1] > tablo[0.0] else "KALDI")

    print("\n=== 6d. Aynı G hızlı ayar (lr_G = 1e-3, lr_D = 1e-4), R1 var/yok, üç tohum ===")
    tablo_h, kayitlar_h = {}, {}
    for gamma in [0.0, 0.1, 10.0]:
        modlar = []
        for tohum in [0, 1, 2]:
            ornek, gecmis, _ = S[f"ghizli_{gamma}_{tohum}"]
            m, kal, sayi, _ = olc(ornek)
            modlar.append(m)
            if tohum == 0:
                kayitlar_h[gamma] = (ornek, gecmis)
            print(f"gamma={gamma:4.1f} tohum={tohum}: mod = {m}, kalite = {kal:.3f}, mod başına = {sayi.tolist()}")
        tablo_h[gamma] = np.mean(modlar)
    print(f"ortalama mod: R1 yok = {tablo_h[0.0]:.2f}, gamma = 0.1: {tablo_h[0.1]:.2f}, "
          f"gamma = 10: {tablo_h[10.0]:.2f}")
    print("doğrulama: gamma = 10 ortalaması >= 6 ve R1'siz ortalamadan büyük ->",
          "GEÇTİ" if tablo_h[10.0] >= 6 and tablo_h[10.0] > tablo_h[0.0] else "KALDI")

    # --- Şekil: örnekler
    gen = torch.Generator().manual_seed(5)
    veri = veri_ornekle(2000, gen)
    paneller = [("gerçek veri", veri), ("doymuş, SGD", sonuc["doymus"]), ("doymayan, SGD", sonuc["doymayan"]),
                ("G hızlı (lr_G > lr_D)", ornek_a), ("G hızlı + R1 (γ = 0,1)", kayitlar_h[0.1][0]),
                ("G hızlı + R1 (γ = 10)", kayitlar_h[10.0][0]), ("TTUR, R1 yok", kayitlar[0.0][0]),
                ("TTUR + R1 (γ = 0,1)", kayitlar[0.1][0])]
    fig, eks = plt.subplots(2, 4, figsize=(14, 7))
    for ax, (ad, x) in zip(eks.ravel(), paneller):
        ax.scatter(MERKEZ[:, 0], MERKEZ[:, 1], s=120, facecolors="none", edgecolors="0.6")
        ax.scatter(x[:, 0], x[:, 1], s=2, alpha=0.4, color="C0")
        m, kal, _, _ = olc(x)
        ax.set_title(f"{ad}\nmod = {m}, kalite = {kal:.2f}".replace(".", ","), fontsize=10)
        ax.set_xlim(-3, 3); ax.set_ylim(-3, 3); ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(os.path.join(CIKTI, "0004_ornekler.png"), dpi=110)
    plt.close(fig)

    # --- Şekil: mod payı - zaman ısı haritası
    fig, eks = plt.subplots(4, 1, figsize=(10, 8.5), sharex=True)
    for ax, (ad, h) in zip(eks, [("G hızlı (lr_G = 1e-3, lr_D = 1e-4)", gecmis_a),
                                 ("G hızlı + R1 (γ = 10)", kayitlar_h[10.0][1]),
                                 ("TTUR, R1 yok", kayitlar[0.0][1]), ("TTUR + R1 (γ = 0,1)", kayitlar[0.1][1])]):
        im = ax.imshow(h.T, aspect="auto", cmap="viridis", vmin=0, vmax=0.25,
                       extent=[0, len(h) * 100, K_MOD - 0.5, -0.5])
        ax.set_ylabel("mod"); ax.set_title(ad, fontsize=10)
    eks[-1].set_xlabel("adım")
    fig.colorbar(im, ax=eks, label="örnek payı (3σ içinde)")
    fig.savefig(os.path.join(CIKTI, "0004_mod_zaman.png"), dpi=110)
    plt.close(fig)
    print("şekiller: 0004_ornekler.png, 0004_mod_zaman.png")


if __name__ == "__main__":
    t0 = time.time()
    bolum1()
    bolum2()
    bolum3()
    bolum4()
    bolum5()
    bolum6()
    print(f"\nsüre: {time.time() - t0:.0f} s")
```

Gerçek çıktı (bu makinede, birebir):

```
=== 1. Elle örnek: D*, V(D*, G) ve 2 JS - ln 4 ===
D*        : [0.833333 0.6      0.4      0.      ]
p ln D*   : [-0.091161 -0.153248 -0.183258  0.      ]  toplam -0.427667
q ln(1-D*): [-0.179176 -0.183258 -0.153248  0.      ]  toplam -0.515682
V(D*, G) = -0.943348   JS = 0.221473   2 JS - ln 4 = -0.943348
fark |V - (2 JS - ln 4)| = 1.11e-16  (eşik 1e-12)
x=0: ızgara argmax = 0.833333   u/(u+v) = 0.833333
x=1: ızgara argmax = 0.600000   u/(u+v) = 0.600000
x=2: ızgara argmax = 0.400000   u/(u+v) = 0.400000
100000 rastgele D içinde en büyük V = -0.946356  <=  V(D*) = -0.943348
p_G = p_veri iken: D* = 0.5, V = -1.386294  (-ln 4 = -1.386294)

=== 2. Logit a'ya göre üreteç kaybının türevi (D = sigmoid(a)) ===
   D(G(z))      a     doymuş dL/da   doymayan dL/da   oran
     0.001   -6.9068      -0.001000        -0.999000   0.001001
     0.010   -4.5951      -0.010000        -0.990000   0.010101
     0.100   -2.1972      -0.100000        -0.900000   0.111111
     0.500    0.0000      -0.500000        -0.500000   1.000000
     0.900    2.1972      -0.900000        -0.100000   9.000000

=== 3. U[0, w] ile U[theta, theta + w]: JS ve W1 (w = 0.2) ===
  theta   JS (ızgara)  JS formül   W1 (örnek)  W1 formül
   0.00     0.000000   0.000000     0.000149   0.000000
   0.05     0.173287   0.173287     0.050123   0.050000
   0.10     0.346574   0.346574     0.099970   0.100000
   0.20     0.693147   0.693147     0.200111   0.200000
   0.50     0.693147   0.693147     0.500167   0.500000
   1.00     0.693147   0.693147     0.999931   1.000000
  ln 2 = 0.693147: theta >= w iken JS sabit, türevi 0

=== 4. Kantorovich-Rubinstein: ayrık W1, birincil ve ikincil LP ===
ulaştırma planı P:
 [[0.1 0.2 0.  0.2]
 [0.  0.  0.1 0.2]
 [0.  0.  0.2 0. ]
 [0.  0.  0.  0. ]]
birincil min <P, C> = 1.300000
ikincil max sum (p - q) f = 1.300000   f = [3. 2. 1. 0.]
1B formül sum |F_p - F_q| = 1.300000
fark |birincil - ikincil| = 0.00e+00  (eşik 1e-9)

=== 5. WGAN-GP ve R1 cezası: f(x) = 3 x1 + 4 x2 (||grad f|| = 5) ===
GP  = lambda * (5 - 1)^2 = 160.0000   (beklenen 160.0000)
R1  = gamma/2 * 5^2      = 1.2500   (beklenen 1.2500)

=== 6a. Doymuş ve doymayan kayıp, üreteç SGD (lr 0.05), 2000 adım ===
            grad normu: adım 1      adım 10     adım 100    adım 1000   | en yakın moda uzaklık
doymus_sgd    5.51e-02   8.50e-02   2.08e-03   1.97e-06   | 1.865 (mod = 0)
doymayan_sgd  5.13e-02   9.33e-02   3.77e-01   8.45e+00   | 0.173 (mod = 0)
adım 101-300 ort. grad normu oranı doymuş/doymayan = 5.02e-04  (eşik < 1e-2)
doymuş + Adam (lr_G 1e-4): grad normu adım 100 = 1.20e+00 | uzaklık = 0.122 | mod = 3

=== 6b. Üreteç hızlı (lr_G = 1e-3, lr_D = 1e-4), doymayan, 6000 adım ===
her 500 adımda baskın mod (-1: hiçbir mod %5 almıyor): [-1, -1, -1, 7, -1, -1, 4, 5, -1, -1, -1, 7]
ziyaret edilen farklı baskın mod sayısı: 7
en çok iki mod kapsanan kayıt oranı (60 kayıt): 1.0
son durum: mod = 1, kalite = 0.998

=== 6c. TTUR (lr_G = 1e-4, lr_D = 1e-3), doymayan, 6000 adım, R1 var/yok ===
gamma=0.0 tohum=0: mod = 2, kalite = 0.951, mod başına = [1161, 0, 0, 0, 0, 0, 732, 10]
gamma=0.0 tohum=1: mod = 5, kalite = 0.659, mod başına = [136, 190, 2, 353, 521, 4, 1, 111]
gamma=0.0 tohum=2: mod = 2, kalite = 0.944, mod başına = [0, 898, 990, 0, 0, 0, 0, 0]
gamma=0.1 tohum=0: mod = 7, kalite = 0.531, mod başına = [65, 32, 86, 65, 144, 247, 252, 171]
gamma=0.1 tohum=1: mod = 8, kalite = 0.841, mod başına = [209, 223, 187, 199, 218, 207, 213, 226]
gamma=0.1 tohum=2: mod = 8, kalite = 0.595, mod başına = [50, 67, 56, 147, 183, 232, 262, 193]
ortalama mod: R1 yok = 3.00, R1 (gamma = 0.1) = 7.67
doğrulama: R1 ortalaması >= 7 ve R1'siz ortalamadan büyük -> GEÇTİ

=== 6d. Aynı G hızlı ayar (lr_G = 1e-3, lr_D = 1e-4), R1 var/yok, üç tohum ===
gamma= 0.0 tohum=0: mod = 1, kalite = 0.998, mod başına = [0, 0, 0, 0, 0, 0, 0, 1997]
gamma= 0.0 tohum=1: mod = 0, kalite = 0.008, mod başına = [0, 0, 0, 0, 16, 0, 0, 0]
gamma= 0.0 tohum=2: mod = 0, kalite = 0.000, mod başına = [0, 0, 0, 0, 0, 0, 0, 0]
gamma= 0.1 tohum=0: mod = 1, kalite = 0.083, mod başına = [0, 0, 0, 165, 0, 0, 0, 0]
gamma= 0.1 tohum=1: mod = 1, kalite = 0.985, mod başına = [0, 0, 0, 0, 0, 0, 1970, 0]
gamma= 0.1 tohum=2: mod = 1, kalite = 0.998, mod başına = [0, 0, 0, 0, 0, 0, 1997, 0]
gamma=10.0 tohum=0: mod = 6, kalite = 0.356, mod başına = [45, 58, 149, 196, 99, 62, 63, 41]
gamma=10.0 tohum=1: mod = 8, kalite = 0.475, mod başına = [105, 120, 178, 188, 73, 77, 89, 120]
gamma=10.0 tohum=2: mod = 8, kalite = 0.683, mod başına = [186, 232, 187, 138, 77, 141, 215, 191]
ortalama mod: R1 yok = 0.33, gamma = 0.1: 1.00, gamma = 10: 7.33
doğrulama: gamma = 10 ortalaması >= 6 ve R1'siz ortalamadan büyük -> GEÇTİ
şekiller: 0004_ornekler.png, 0004_mod_zaman.png

süre: 123 s
```

#### Kod satır satır

- **`js(p, q)`.** Karışım *m*'yi kurar. İç fonksiyon `kl` yalnız *a* > 0 olan terimleri toplar: 0 ln 0 = 0 kuralı. Sonuç (1/2)KL(*p*‖*m*) + (1/2)KL(*q*‖*m*).
- **1. bölüm.** `d_yildiz = p / (p + q)` Önerme 1'dir. `V(d)` içinde `np.where` iki işi yapar: *p* = 0 olan terimi 0 yapar ve ln 0'ın hesaplanmasını önler (yerine ln 1 konur). Izgara aramasında *d* (kodda `d_izgara`), (0, 1) aralığında 10⁶ + 1 noktadır; her *x* için *ϕ*(*d*)'nin en büyüğü formülle karşılaştırılır. Sonra 100 000 rastgele *D* vektörü denenir; hiçbiri *V*(*D*⋆)'ı geçmez. Son satır `p_G = p_(veri)` durumunda *V* = 2 ln(1/2) = −ln 4'ü basar.
- **2. bölüm.** `a` logittir; `torch.float64` yuvarlamayı küçültür. Doymuş kayıp `log(1 - sigmoid(a))`, doymayan kayıp `-logsigmoid(a)`'dır. `torch.autograd.grad` türevi otomatik türevle verir; tablo, matematik §6'nın formülleri −*D* ve −(1 − *D*) ile birebir aynıdır.
- **3. bölüm.** `x` [−1, 2] aralığında ince bir ızgaradır. `p` ve `q` iki düzgün yoğunluğun ızgaradaki olasılık kütleleridir (toplamları 1'e normalleştirilir). JS ızgarada hesaplanır ve min(*θ*/*w*, 1) ln 2 ile karşılaştırılır. `wasserstein_distance` (SciPy) iki örnek kümesi arasındaki 1B *W*₁'i sıralı örneklerle hesaplar; 200 000 örnekle değer *θ*'ya 10⁻⁴ mertebesinde yakındır.
- **4. bölüm.** `c`, *C*ᵢⱼ = |*i* − *j*| maliyet matrisinin düzleştirilmişidir. `A`'nın ilk *K* satırı satır toplamı koşulunu (Σⱼ *P*ᵢⱼ = *p*ᵢ), son *K* satırı sütun toplamı koşulunu kurar; `A[K + i, i::K]` düzleştirilmiş *P*'de *i*. sütunun elemanlarını seçer. `linprog(..., method="highs")` birincil LP'yi çözer. İkincil LP'de amaç Σ(*p*ᵢ − *q*ᵢ)*f*ᵢ'yi büyütmektir; `linprog` küçüklediği için işaret ters çevrilir. `Aub` her komşu çift için iki eşitsizlik yazar: *f*ᵢ₊₁ − *f*ᵢ ≤ 1 ve *f*ᵢ − *f*ᵢ₊₁ ≤ 1. *f* bir sabit kayma dışında belirlidir (Σ(*p* − *q*) = 0); son eleman 0'a çekilir. Son satırda üç değer karşılaştırılır.
- **5. bölüm.** *f*(*x*) = 3*x*₁ + 4*x*₂'nin gradyanı her yerde (3, 4), normu 5'tir. `x_ara` WGAN-GP'nin ara noktasıdır: `eps` her örnek için ayrı bir *U*[0, 1] sayısıdır. `create_graph=True`, cezanın kendisinin de türevlenebilmesi için gereklidir (eğitimde ceza ayırıcının parametrelerine geri yayılır). Beklenen değerler *λ*(5 − 1)² = 160 ve *γ*/2·25 = 1,25.
- **`veri_ornekle`.** 8 merkez, yarıçapı 2 olan çember üzerinde eşit aralıklıdır. Her örnek için bir mod eşit olasılıkla seçilir ve merkeze *σ* = 0,05 Gauss gürültüsü eklenir.
- **`mlp`.** 3 gizli katman, her biri 128 nöron ve ReLU; son katman doğrusaldır. Üreteç 2 → 2 (z boyutu 2), ayırıcı 2 → 1 (logit; sigmoid kayıp içinde).
- **`olc`.** `torch.cdist` her örneğin 8 merkeze uzaklığını verir. En yakın merkeze 3*σ* = 0,15'ten yakın örnek "kaliteli" sayılır. Bir mod, beklenen payının (2000/8 = 250) en az %20'sini (50 örnek) alırsa "kapsanmış" sayılır. Dönen dört değer: kapsanan mod sayısı, kaliteli örnek oranı, mod başına kaliteli örnek sayısı, en yakın merkeze ortalama uzaklık.
- **`egit`, kurulum.** `torch.manual_seed` ağ ilklendirmesini, `gen` ise veri ve gürültü çekimini sabitler. Ayırıcı hep Adam (*β*₁ = 0,5, GAN'larda yaygın değer; UDL §15.1.4'teki DCGAN reçetesi "olağandan düşük momentum" der) ile eğitilir. Üreteç için SGD ya da Adam seçilir. `z_sabit`: ölçümler hep aynı 2000 gürültüyle yapılır; böylece zaman içindeki fark gürültüden değil üreteçten gelir.
- **`egit`, ayırıcı adımı.** `G(...).detach()` sahte örneği üreteçten koparır: ayırıcının kaybı üretecin parametrelerine gradyan göndermez. `F.softplus(-a)` = ln(1 + *e*⁻ᵃ) = −ln *σ*(*a*)'dır; ln *σ*'yı sigmoid çıktısından değil logitten hesaplamak taşmayı önler. `L_D` = gerçek için −ln *D*(*x*) + sahte için −ln(1 − *D*(*x̃*)) = softplus(*a*). R1 açıksa `x.requires_grad_` ile gerçek girdinin gradyanı alınır; `torch.autograd.grad(a_veri.sum(), x, create_graph=True)` her örneğin ∇ₓ*f*(*x*)'ini verir (toplam alınabilir çünkü her logit yalnız kendi girdisine bağlıdır). Ceza *γ*/2 çarpı kare normun ortalamasıdır.
- **`egit`, üreteç adımı.** Yeni gürültü çekilir; bu kez `detach` yok, gradyan ayırıcıdan üretece akar. Doymuş kayıp ln(1 − *σ*(*a*)) = −softplus(*a*); doymayan kayıp softplus(−*a*). `backward` ayırıcının parametrelerinde de gradyan biriktirir; bir sonraki ayırıcı adımındaki `oD.zero_grad()` bunları siler, yani ayırıcıyı etkilemez. `gnorm` üretecin bütün parametre gradyanlarının birleşik L2 normudur (adım atılmadan önce ölçülür). `kayit` adımda bir mod başına örnek payı kaydedilir.
- **`is_calistir` ve `ProcessPoolExecutor`.** 10 eğitim koşusu bağımsızdır. Her süreç tek iş parçacığı kullanır; uzun koşular (R1'li, iki kat maliyetli) önce başlatılır. Windows'ta süreç havuzu ana modülü yeniden içe aktarır; bu yüzden ana kod `if __name__ == "__main__":` altındadır.
- **6a.** Üreteç SGD (*η* = 0,05) ile iki kayıp karşılaştırılır; SGD gradyanı ölçeklemediği için doyma doğrudan görünür. Eşik: 101-300. adımlarda doymuş/doymayan gradyan normu oranı < 10⁻². Son satır aynı doymuş kaybı Adam ile dener.
- **6b.** Üreteç hızlı, ayırıcı yavaş. Her 500 adımda en büyük paylı mod yazılır (pay %5'in altındaysa −1). Kaç farklı modun "baskın" olduğu ve kayıtların kaçında en çok iki modun %2,5'ten fazla pay aldığı ölçülür.
- **6c.** TTUR ayarı, R1'siz ve R1'li (*γ* = 0,1), üçer tohum. Eşik: R1'li ortalama kapsanan mod ≥ 7 ve R1'siz ortalamadan büyük.
- **6d.** Çöküşün görüldüğü aynı ayar (6b: `η_G = 10^(−3)`, `η_D = 10^(−4)`), R1'siz, *γ* = 0,1 ve *γ* = 10, üçer tohum. R1'siz tohum 0, 6b'deki koşunun kendisidir. Eşik: *γ* = 10 ortalama kapsanan mod ≥ 6 ve R1'siz ortalamadan büyük.
- **Şekiller.** `0004_ornekler.png`: sekiz durumun son örnekleri, gri halkalar mod merkezleri. `0004_mod_zaman.png`: yatay eksen adım, dikey eksen mod; renk o modun örnek payı (ideal pay 1/8 = 0,125).

#### Çıktıyı okuma

- **1. bölüm:** *D*⋆ = (0,833333; 0,6; 0,4; 0); elle örnekle aynı. *V*(*D*⋆) = −0,943348 ve 2 JS − ln 4 arasındaki fark 1,1×10⁻¹⁶ (eşik 10⁻¹²). Izgara argmax'ı üç noktada formülle altı basamakta aynı. 100 000 rastgele *D*'nin en iyisi −0,946356; *V*(*D*⋆)'ı geçmez. `p_G = p_(veri)` iken *V* = −1,386294 = −ln 4.
- **2. bölüm:** *D* = 0,01'de doymuş türev −0,01, doymayan −0,99, oran 0,010101; elle örnekle aynı. *D* = 0,5'te iki türev eşit; *D* = 0,9'da doymuş kayıp daha büyük gradyan verir (ama o bölgede üreteç zaten başarılıdır).
- **3. bölüm:** JS ızgarada formülle altı basamakta aynı. *θ* = 0,2; 0,5; 1,0 için JS hep 0,693147 = ln 2. *W*₁ örnek kestirimi *θ*'yı izler (0,500167 gibi; fark örnekleme gürültüsü).
- **4. bölüm:** birincil ve ikincil LP ikisi de 1,3; fark 0 (eşik 10⁻⁹). İkincil çözüm *f* = (3, 2, 1, 0), elle bulunanla aynı. Plan Şekil 4'tekidir.
- **5. bölüm:** GP = 160, R1 = 1,25; beklenen değerlerle aynı.
- **6a:** başlangıçta (adım 1) iki kaybın gradyan normu aynı mertebededir (5,5×10⁻² ve 5,1×10⁻²): ayırıcı henüz eğitilmemiş, *D* ≈ 0,5. Ayırıcı öğrenince doymuş kaybın gradyanı çöker: adım 100'de 2,1×10⁻³, adım 1000'de 2,0×10⁻⁶. Doymayan kaybınki büyür (0,38, 8,5). 101-300 adım oranı 5,0×10⁻⁴ (eşik 10⁻²): geçti. Doymuş üreteç başlangıç noktasında kalır (en yakın moda uzaklık 1,865; halka yarıçapı 2). Doymayan üreteç halkaya gelir, ama SGD ile bütün örnekler tek bir modun yanına yığılır (en yakın moda uzaklık 0,173; 3*σ* = 0,15 eşiğinin hemen dışında, bu yüzden mod = 0) (Şekil 5, üst sıra 2. ve 3. panel): gradyan var, kapsama yok. Adam ile doymuş kayıp bile ilerler (uzaklık 0,122, 3 mod): matematik §6'daki ölçek uyarısı.
- **6b:** üreteç ayırıcıdan 10 kat hızlıyken baskın mod 7 farklı mod arasında atlar; kayıtların tamamında (1,0) en çok iki mod kapsanır. Son durumda 1 mod, kalite 0,998: tam mod çöküşü, örnekler kusursuz ama tek tip. Bu, matematik §8'deki "sabit *D*'ye karşı en iyi cevap" davranışıdır (Şekil 6, üst panel).
- **6c:** TTUR ayarında R1'siz koşular 2, 5, 2 mod kapsar (ortalama 3,00): mod düşürme. İki koşu 2 modda kalır, kalitesi yüksektir (0,95 ve 0,94): üreteç kapsadığı modları iyi üretir. Tohum 1, 5 modu düşük kaliteyle (0,66) kapsar. R1 ile 7, 8, 8 mod (ortalama 7,67); eşik geçti. Bedeli kalitedir: 0,53-0,84. Şekil 5'in sağ altı nedeni gösterir: üreteç modları birbirine ince köprülerle bağlar. Sürekli bir *G*, bağlantılı *z* uzayını kopuk 8 kümeye eşleyemez; aradaki geçiş örnekleri "kalitesiz" sayılır. Bu topoloji sınırı Ders 6.1, Konu 5'te akışlar için de karşımıza çıkacak.
- **6d:** 6b'deki tam çöküş ayarında (üreteç hızlı) R1'siz koşular 1, 0, 0 mod kapsar (ortalama 0,33). Tohum 0, 6b'deki tek mod çöküşüdür (kalite 0,998). Tohum 1 ve 2'de örnekler halkanın dışında kalır (kalite 0,008 ve 0). *γ* = 0,1 bu ayarda yetmez: üç tohum da 1 modda biter (kalite 0,08; 0,985; 0,998). Bu, 6c'de işe yarayan ayardır; çöküşü kaldırmaz. *γ* = 10 ile 6, 8, 8 mod (ortalama 7,33); eşik geçti. Bedeli yine kalitedir: 0,36-0,68; örnekler halka boyunca köprülerle yayılır. Şekil 6'nın ikinci paneli zamanlamayı gösterir: güçlü R1 ile de ilk 4500 adım civarında baskın mod atlar; pay ancak eğitimin sonuna doğru bütün modlara yayılır. Ara değerler sınanmadı; ders dışı bir taramada *γ* = 1 ve *γ* = 3 de bu ayarda çöküşü kaldırmadı. Sonuç: R1 çöküşü aynı ayarda düzeltebilir, ama hızlı üreteçte güçlü ceza ister; TTUR ile birlikte küçük *γ* yeter (6c).

![Altı durumda üretilen örnekler ve 8 mod merkezi](gorsel/k4-sek-05.png)

*Şekil 5. Son örnekler (2000 sabit *z*). Gri halkalar 8 modun merkezidir. Üst sıra: gerçek veri; doymuş kayıp + SGD (üreteç başlangıçta takılı); doymayan kayıp + SGD (halkaya gelir, tek modun yanında tek yığın). Üst sıranın sonu: üreteç hızlı (tek moda çöküş). Alt sıra: aynı hızlı ayar + R1, *γ* = 0,1 (yine tek mod); aynı ayar + R1, *γ* = 10 (6 mod, köprülerle); TTUR, R1 yok (2 mod); TTUR + R1 (7 mod, modlar arası köprülerle).*

![Mod başına örnek payının eğitim boyunca değişimi](gorsel/k4-sek-06.png)

*Şekil 6. Her 100 adımda mod başına kaliteli örnek payı (renk 0,25'te doyar; ideal pay 0,125). Üst: üreteç hızlı; parlak tek hücreler bir moddan ötekine atlar: mod çöküşü ve salınım. İkinci: aynı hızlı ayar + R1 (*γ* = 10); atlamalar yaklaşık 4500. adıma kadar sürer, sonra pay bütün modlara dağılır. Üçüncü: TTUR, R1 yok; iki mod erken seçilir ve eğitim sonuna kadar öyle kalır. Alt: TTUR + R1; bütün modlar pay alır, ama eşit değil (5-6. modlar baskın). Örneklerin yaklaşık yarısı modlar arası köprülerdedir.*

### Sık yapılan hatalar

**Hata 1: Üretece doymuş kaybı vermek.** Belirti: eğitim başında üreteç hiç ilerlemez; ayırıcı kaybı hızla sıfıra iner. Neden: ∂ₐ ln(1 − *D*) = −*D*; ayırıcı emin olunca gradyan kaybolur (kod 6a: oran 5×10⁻⁴). Adam bunu kısmen gizler, sorunu çözmez. Düzeltme: doymayan kayıp −ln *D*(*G*(*z*)), yani PyTorch'ta `F.binary_cross_entropy_with_logits(a, torch.ones_like(a))`.

**Hata 2: Logaritmayı sigmoid çıktısından almak.** Belirti: kayıp `inf` ya da `nan` olur, özellikle ayırıcı emin olduğunda. Neden: *σ*(*a*) float32'de *a* < −104 civarında 0'a, *a* > 17 civarında 1'e yuvarlanır; ln 0 tanımsızdır. Düzeltme: ayırıcı logit versin; kayıp `softplus` ya da `binary_cross_entropy_with_logits` ile logitten hesaplansın.

**Hata 3: R1 ile WGAN-GP'yi karıştırmak.** Belirti: R1'i ara noktada ya da sahte örnekte hesaplamak, ya da hedefi 1 almak. Neden: iki ceza farklı amaçlıdır. WGAN-GP eleştirmeni 1-Lipschitz'e yaklaştırır (ara noktada, hedef 1). R1 ayırıcıyı gerçek veride düzleştirir (yalnız gerçek veride, hedef 0); dengede sıfırdır. Düzeltme: R1 için `x_veri.requires_grad_(True)`, logitin gradyanı, *γ*/2‖·‖².

**Hata 4: detach ve zero\_grad sırasını bozmak.** Belirti: ayırıcı adımı üreteci de değiştirir, ya da üreteç adımından kalan gradyan ayırıcıya eklenir. Neden: ayırıcı adımında `G(z)` koparılmazsa kayıp üretece geri yayılır; üreteç adımında `backward` ayırıcının `.grad`'ına da yazar. Düzeltme: ayırıcı adımında `G(z).detach()`; her eniyileyiciden önce kendi `zero_grad()`'ı.

**Hata 5: Mod çöküşünü kayıp eğrisinden anlamaya çalışmak.** Belirti: kayıplar dengede görünür, örnekler tek tiptir. Neden: GAN kaybı bir oyunun anlık değeridir, kalite ya da kapsama ölçüsü değildir (kod 6b'de son kalite 0,998 ama tek mod). Düzeltme: kapsamayı ayrı ölç; görüntüde kesinlik-geri çağırma ya da FID (Ders 6.1, Konu 1), oyuncak veride mod sayımı.

**Hata 6: TTUR'u "ayırıcının oranı her zaman büyük" diye okumak.** Belirti: oranları körü körüne 1:4 ya da 1:10 yapıp kararsızlığı çözmeyi beklemek. Neden: makalenin koşulu asimptotiktir (*a*(*n*) = *o*(*b*(*n*))); makale bazı deneylerde üretece daha büyük oran verir. Ölçülen şey, ayırıcının üreteci izleyebilmesidir. Düzeltme: oranları birlikte tara; mod sayısı ve kalite ölçütüyle seç.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Bir *x* noktasında *p*ᵥₑᵣᵢ(*x*) = 0,2, `p_G (x) = 0,6`. Optimal ayırıcı *D*⋆(*x*) kaçtır?

a) 0,75

b) 0,25

c) 0,33

d) 0,5

**Soru 2.** *p*ᵥₑᵣᵢ ile `p_G`'nin destekleri tamamen ayrık ve aralarında 10 birim boşluk var. `max_D V(D, G)` kaçtır?

a) −ln 4

b) ln 2

c) Boşlukla orantılı bir sayı

d) 0

**Soru 3.** Ayırıcı bir sahte örneğe *D* = 0,02 veriyor. Logite göre türevin büyüklüğü doymuş kayıpta ve doymayan kayıpta kaçtır?

a) Doymuş 0,02, doymayan 0,98

b) Doymuş 0,98, doymayan 0,02

c) İkisi de 0,02·0,98 = 0,0196

d) Doymuş 1/0,98, doymayan 1/0,02 = 50

**Soru 4.** R1 cezası için hangisi doğrudur?

a) Gerçek ile sahte arasındaki ara noktalarda gradyan normunu 1'e çeker

b) Sahte örneklerde ayırıcının gradyanını sıfıra çeker

c) Gerçek veride ayırıcı logitinin gradyan normunu sıfıra çeker; dengede kendisi sıfırdır

d) Ayırıcının ağırlıklarını ±0,01 aralığına kırpar

**Soru 5.** *x* ∈ {0, 1, 2}, *p* = (0,6; 0,4; 0), *q* = (0; 0,4; 0,6), maliyet |*i* − *j*|. *W*₁(*p*, *q*) kaçtır?

a) 0,6

b) 1,2

c) ln 2

d) 2,0

### Kendin yap

1. **Eşit olmayan küme boyutu.** Ayırıcı her adımda *m*₁ gerçek, *m*₀ sahte örnek görsün; *π* = *m*₁/(*m*₀ + *m*₁). Kayıp `−πE_(p_(veri))[ln D] − (1 − π)E_(p_G)[ln(1 − D)]` olur. Optimal ayırıcıyı türet. *π* = 0,8 ve elle örnekteki *x* = 0 için sayıyı hesapla. **Cevap:** Noktasal: *a* = *π* *p*ᵥₑᵣᵢ(*x*), `b = (1 − π) p_G (x)`; Matematik §4'teki adımlar aynıdır. *D*⋆ = π*p*veri/(π*p*veri + (1 − π)*p**G*): önselli Bayes sonsalı. *x* = 0: 0,8·0,5 = 0,4, 0,2·0,1 = 0,02; *D*⋆ = 0,4/0,42 = 0,952381. Logit `ln(p_(veri)/p_G) + ln(π/(1 − π))`: yoğunluk oranına sabit bir kayma eklenir.
2. **WGAN-GP ile halka.** Koddaki `egit` fonksiyonuna üçüncü bir kip ekle: ayırıcı yerine eleştirmen (sigmoid yok), kayıp *E*[*f*(*x̃*)] − *E*[*f*(*x*)] + 10 *E*[(‖∇*f*(*x̂*)‖ − 1)²], üreteç kaybı −*E*[*f*(*G*(*z*))]. Her üreteç adımına 5 eleştirmen adımı ver. TTUR ayarında üç tohumla kapsanan mod sayısını R1 ile karşılaştır. **Cevap:** İpucu: ara nokta `eps = torch.rand(B, 1)`, `x_ara = (eps*x + (1-eps)*x_sahte).requires_grad_(True)`; gradyan `torch.autograd.grad(f(x_ara).sum(), x_ara, create_graph=True)`. Beklenen gözlem: eleştirmenin sinyali destekler ayrıkken de sıfıra inmez; modlar kapsanır. Köprüler yine görülür (sürekli *G*, kodun 6c yorumu). Sonucu sayılarla yaz; bu ders onu çalıştırmadı, sonuç tohuma ve oranlara duyarlıdır.
3. **Medium yazısı.** Başlık: "GAN neden −ln 4'te durur? Optimal ayırıcıdan Wasserstein'a". Üç şekil fikri: (1) Şekil 2'deki iki türev eğrisi; (2) Şekil 3: kayan iki dağılımda JS'nin donması ve *W*₁'in doğrusu; (3) Şekil 6'daki mod-zaman ısı haritası, salınım ve R1 karşılaştırması. **Cevap:** Önerilen akış: oyuncak 4 noktalı örnekle *D*⋆ ve −0,943; sonra `p_G = p_(veri)`'de −ln 4; sonra ayrık destekte *V* = 0 ve gradyansızlık; son olarak Kantorovich-Rubinstein ile eleştirmen fikri ve bugünkü kullanım (Ders 0019 ve 0022).

## Konu 5: Normalizing flow: değişken değişimi

### Önce hatırla

Önceki derslerden üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 0001).** Bir modelin negatif log-olabilirliği *D* = 784 boyutlu bir görüntüde 600 nat. Bit/boyut (bits per dimension) kaçtır?

**Soru 2 (Ders 0002).** VAE neden `ln p_θ (x)`'i değil, ELBO'yu eniyiler? Aradaki fark nedir?

**Soru 3 (Ders 0004).** GAN üretecinin örneği için `p_G (x)`'i hesaplayabilir misin?

### Neden gerekli

Şimdiye kadar üç üretken model gördük. Her biri bir şeyden vazgeçer:

- **VAE:** örnekler ve yoğunluğu yaklaşık verir. ln *p*(*x*) yerine alt sınır (ELBO) eniyilenir.
- **GAN:** keskin örnek üretir. Yoğunluk hiç yoktur.
- **Otoregresif model:** tam ln *p*(*x*) verir. Örnekleme boyut sayısı kadar sıralı adım ister.

Normalizing flow (Türkçesiyle normalleştiren akış) üçünü birleştirmeye çalışır. Basit bir dağılımdaki *z*'yi tersinir bir ağdan geçirir. Ağ tersinir olduğu için her *x*'in tek bir *z*'si vardır. Bu yüzden ln *p*(*x*) tam hesaplanır ve doğrudan en büyük olabilirlikle ([Aşama 1, Ders 0007](../../asama-1/lessons/0007-en-buyuk-olabilirlik-ve-map.html)) eğitilir. Örnekleme de tek geçiştir (Glow §1'deki dört üstünlük).

Bedeli mimaridir. Her katman tersinir olmalı ve Jacobian determinantı ucuz hesaplanmalı. Bu dersin büyük kısmı bu iki koşulu sağlayan katmanları türetir. Ders 0011 ve 0016 aynı formülün sürekli zamandaki biçimini kullanır: difüzyon ve flow matching modellerinde tam olabilirlik bu dersin formülünden gelir.

### Sezgi

Olasılık bir kütle gibidir. Bir dönüşüm uzayı bir yerde gerer, bir yerde sıkıştırır. Kütle korunur. Gerilen yerde yoğunluk düşer, sıkışan yerde artar. Formülün bütün içeriği budur: yeni yoğunluk = eski yoğunluk × hacim değişim oranının tersi.

![Bir boyutta kütle korunumu: dar ve yüksek dikdörtgen geniş ve alçak dikdörtgene dönüşür](gorsel/k5-sek-01.png)

*Şekil 1. Bir boyutta kütle korunumu. Üretim yönündeki *g* küçük bir aralığı 2,5 kat gerer. Aralığın taşıdığı olasılık değişmez; bu yüzden yükseklik 2,5 kat iner. Normalleştirme yönündeki *f* = *g*⁻¹ aynı aralığı 2,5 kat sıkıştırır: |*f*′(*x*)| = 0,4.*

İki yön vardır. **Üretim yönü** *g*: *z* → *x*: taban dağılımdan örnek çek, ağdan geçir. **Normalleştirme yönü** *f* = *g*⁻¹: *x* → *z*: karmaşık veri dağılımını standart normale "normalleştirir"; adı buradan gelir (UDL §16.1.2). Yoğunluk hesabı *f*'yi ister, örnekleme *g*'yi ister.

Çok boyutta "aralığın genişliği" yerine "küçük küpün hacmi" gelir. Doğrusal yaklaşımda küp bir paralelyüze dönüşür. Paralelyüzün hacmi Jacobian determinantının mutlak değeridir. Sorun maliyettir: *n*×*n* bir matrisin determinantı *O*(*n*³) işlem ister. Çözüm, Jacobian'ı yapısı gereği üçgen olan katmanlar kurmaktır. Üçgen matrisin determinantı köşegen çarpımıdır.

![Genel dolu Jacobian ile afin bağlaşımın alt üçgen Jacobian'ı](gorsel/k5-sek-02.png)

*Şekil 2. Jacobian yapısı (*n* = 4, *d* = 2). Solda genel katman: determinant için bütün matris gerekir. Sağda afin bağlaşım: sağ üst blok sıfırdır. Determinant yalnız köşegene bakar; köşegen `1, 1, e^(s_3), e^(s_4)`'tür. Turuncu ∗ blok ne kadar karmaşık olursa olsun determinanta girmez.*

### Matematik: adım adım

#### 0. Gösterim ve yön kuralı

*x* ∈ ℝᴰ veri, *z* ∈ ℝᴰ gizil değişkendir. Taban dağılım (base distribution) *p**Z*(*z*) = 𝒩(*z*; 0, *I*)'dir. *f*: *x* ↦ *z* normalleştirme yönü, *g* = *f*⁻¹: *z* ↦ *x* üretim yönüdür. Jacobian pay düzenindedir: `J_f (x)_ij = ∂f_i/∂x_j` ([Aşama 1, Ders 0001](../../asama-1/lessons/0001-matris-turevi-diferansiyel-yontem.html)). Bu kural RealNVP §3.1 ve Glow §2 ile aynıdır.

**Dikkat: kitaplar yönü farklı adlandırır.** UDL Böl. 16 üretim yönüne *f* der: *x* = *f*[*z*, *ϕ*] ve denklem (16.1) *Pr*(*x*) = |∂*f*/∂*z*|⁻¹*Pr*(*z*)'dir. Rezende ve Mohamed (2015) de `z_K = f_K∘…∘f_1 (z_0)` yazar; bu yüzden denklem (7)'de log-det'in önünde eksi vardır. Biz RealNVP'yi izleriz: *f* veriden gizile gider ve log-det artı işaretle eklenir. İki yazım aynı sonucu verir, çünkü `|det J_g| = 1/|det J_f|` (aşağıda 2. adım).

#### 1. Bir boyutta değişken değişimi formülü

**Varsayımlar.** *f*: ℝ → ℝ türevlenebilir ve birebir-örten (bijection). Tersi *g* de türevlenebilir. *Z* = *f*(*X*)'in yoğunluğu `p_Z` bilinir. Aranan: *X*'in yoğunluğu `p_X`.

Aralıkta sürekli ve birebir bir fonksiyon ya kesin artandır ya kesin azalandır (MML §6.7.2, (6.135)'ten sonraki not). İki durumu ayrı türetelim. Yöntem dağılım fonksiyonu (cdf) yöntemidir: önce `F_X`'i `F_Z` cinsinden yaz, sonra türev al (MML (6.134)–(6.143)).

![Türetme kartı: 1. Bir boyutta değişken değişimi formülü](gorsel/k5-tur-01.png)

*Türetme kartı: Bir boyutta değişken değişimi formülü (adımlar numaralı).*

![Formül: p_X(x) = p_Z\big(f(x)\big)\,\big|f'(x)\big|, \qquad \ln p_X(x) = \ln p_Z\big(f(x)\big) + \ln\big|f'(x)\big|.](gorsel/k5-form-01.png)

**Kütle yorumu.** Küçük bir [*x*, *x* + *dx*] aralığı *f* ile [*z*, *z* + *dz*] aralığına gider; |*dz*| ≈ |*f*′(*x*)||*dx*|. İki aralık aynı olayı anlatır, aynı olasılığı taşır: `p_X (x)|dx| = p_Z (z)|dz|`. İki tarafı |*dx*|'e böl: aynı formül (Şekil 1).

**Üretim yönündeki biçim.** Ters fonksiyon teoremine göre *g*′(*z*) = 1/*f*′(*x*), *z* = *f*(*x*). Yerine koy: `p_X (x) = p_Z (z)|g′(z)|^(−1)`. Bu UDL denklem (16.1)'dir. İki biçim aynı sayıyı verir.

> **Sonuç: 1B formül.** `p_X (x) = p_Z (f(x))|f′(x)|`. *f* sıkıştırırsa (|*f*′| < 1) *x* uzayında yoğunluk düşer; gererse yükselir. Mutlak değer azalan fonksiyonun eksi işaretinden gelir.

#### 2. *n* boyutta Jacobian determinantlı biçim

**Varsayımlar.** *f*: ℝᴰ → ℝᴰ birebir-örten, türevlenebilir, tersi de türevlenebilir (difeomorfizma, diffeomorphism). Her *x*'te `det J_f (x) ≠ 0`.

![Türetme kartı: 2. n boyutta Jacobian determinantlı biçim](gorsel/k5-tur-02.png)

*Türetme kartı: n boyutta Jacobian determinantlı biçim (adımlar numaralı).*

![Formül: p_X(x) = p_Z\big(f(x)\big)\,\Big|\det \frac{\partial f(x)}{\partial x^\top}\Big|, \qquad \ln p_X(x) = \ln p_Z\big(f(x)\big) + \ln\Big|\det \frac{\partial f(x)}{\partial x^\top}\Big|](gorsel/k5-form-02.png)

Bu RealNVP denklem (2) ve (3)'tür; modül notundaki formülle aynıdır.

**Hacim yorumu.** *x* etrafında kenarları `δe_1, …, δe_D` olan küçük küpü al. Birinci mertebe Taylor: `f(x + δe_j) ≈ f(x) + δ J_f (x) e_j`. Küpün görüntüsü kenarları `δJ_f e_j` olan bir paralelyüzdür. Bir matrisin sütunlarının gerdiği paralelyüzün hacmi o matrisin determinantının mutlak değeridir. Yani hacim `|det J_f| δ^D` olur. `|det J_f| > 1` ise *f* hacmi büyütür; *z* uzayında daha geniş bölgeye yayılan kütle orada daha seyrek olmalıdır. Formül tam bunu söyler: `p_X`, `p_Z`'nin `|det J_f|` katıdır. Ayrıca |det *J*| = ∏ᵢ *σ*ᵢ: tekil değerlerin çarpımı, yani dik eksenlerdeki gerilme çarpanlarının çarpımı ([Aşama 1, Ders 0002](../../asama-1/lessons/0002-ozayrisim-svd-dusuk-rutbe.html)). Aynı sayı ∏ᵢ |*λ*ᵢ|'ye de eşittir. Ama simetrik olmayan *J*'de özdeğerler karmaşık olabilir ve özvektörler dik değildir; tek tek |*λ*ᵢ| bir yöndeki gerilmeyi göstermez. Örnek: kayma matrisi `[[1, 5], [0, 1]]`'nin özdeğerleri 1 ve 1, tekil değerleri 5,19 ve 0,19; iki çarpım da 1'dir.

**Ters yöndeki determinant.** *g*(*f*(*x*)) = *x*. İki tarafın Jacobian'ını al, zincir kuralını uygula: `J_g (f(x)) J_f (x) = I`. Determinantın çarpım özelliği: `det J_g·det J_f = 1`. Öyleyse `|det J_g (z)| = 1/|det J_f (x)|` (Rezende ve Mohamed denklem (5); UDL Problem 16.3). Bu yüzden iki yön de aynı yoğunluğu verir.

> **Sonuç: değişken değişimi.** `ln p_X (x) = ln p_Z (f(x)) + ln |det J_f (x)|`. `|det J_f|`, *f*'nin *x* etrafındaki yerel hacim çarpanıdır. Formül için *f*'nin birebir-örten ve her yerde tekil olmayan Jacobian'lı olması gerekir.

#### 3. Bileşik dönüşümde log-determinantlar toplanır

Tek bir esnek ve tersinir katman yazmak zordur. Çözüm: basit tersinir katmanları art arda koymak. `f = f_K∘…∘f_1`, *h*₀ = *x*, *h*ₖ = *f*ₖ(*h*ₖ₋₁), `h_K = z` olsun (Glow denklem (5)).

![Türetme kartı: 3. Bileşik dönüşümde log-determinantlar toplanır](gorsel/k5-tur-03.png)

*Türetme kartı: Bileşik dönüşümde log-determinantlar toplanır (adımlar numaralı).*

![Formül: \ln p_X(x) = \ln p_Z(z) + \sum_{k=1}^{K} \ln\Big|\det \frac{\partial h_k}{\partial h_{k-1}}\Big|](gorsel/k5-form-03.png)

Bu Glow denklem (7)'dir. Pratik sonuç: her katman ileri geçişte kendi log-det katkısını döndürür; model bunları toplar. Kodda `RealNVP.f` tam bunu yapar.

**Eğitim amacı.** *N* bağımsız örnekte en büyük olabilirlik, ortalama negatif log-olabilirliği (NLL) en küçükler:

![Formül: L(\theta) = -\frac{1}{N}\sum_{i=1}^{N}\Big[\ln p_Z\big(f_\theta(x_i)\big) + \sum_{k=1}^{K}\ln\big|\det J_{f_k}(h^{(i)}_{k-1})\big|\Big]](gorsel/k5-form-04.png)

Bu UDL (16.8)'in bizim yöndeki yazımıdır. Standart normal için `ln p_Z (z) = −(D/2) ln(2π) − 1/2‖z‖^2`. Birinci terim örneği merkeze çeker; ikinci terim hacmi büyütmeyi ödüllendirir. Denge, verinin yoğun olduğu yerde *f*'nin hacmi genişletmesi, boş yerde sıkıştırmasıdır.

**Ayrık veri.** Piksel değerleri ayrıktır. Sürekli yoğunluk tek noktalara sonsuz yükseklik verebilir ve olabilirlik sınırsız artar. Çare düzgün gürültüyle bozmadır (dequantization): *x̃* = *x* + *u*, *u* ∼ *U*(0, *a*) (Glow denklem (2); Ders 0001). UDL §16.5.2 de aynı nedeni verir.

#### 4. Tam determinantın maliyeti ve üçgen Jacobian

**Genel durum.** *D*×*D* bir matrisin determinantı LU ayrıştırmasıyla hesaplanır. Gauss eliminasyonu yaklaşık (2/3)*D*³ işlem ister: *O*(*D*³). Gradyan da ucuz değildir: ∂ln |det *J*|/∂*J* = *J*⁻ᵀ ([Aşama 1, Ders 0001](../../asama-1/lessons/0001-matris-turevi-diferansiyel-yontem.html), ln det *X* diferansiyeli); bu bir ters matris ister, yine *O*(*D*³). Üstelik Jacobian'ı kurmak için *D* kez geri yayılım gerekir. 64×64×3 görüntüde *D* = 12 288; *D*³ ≈ 1,9×10¹² işlem, her örnek ve her adım için. Bu kullanılamaz (Rezende ve Mohamed §4, *O*(*LD*³) notu; UDL §16.3.1).

**Üçgen matrisin determinantı köşegen çarpımıdır (ispat).** *T* alt üçgen olsun: *i* < *j* için *T*ᵢⱼ = 0. Leibniz açılımı: `det T = Σ_σ sgn(σ) ∏_(i=1)^D T_(i,σ(i))`.

![Türetme kartı: 4. Tam determinantın maliyeti ve üçgen Jacobian](gorsel/k5-tur-04.png)

*Türetme kartı: Tam determinantın maliyeti ve üçgen Jacobian (adımlar numaralı).*

Sonuç: ln |det *T*| = Σᵢ ln |*T*ᵢᵢ|, maliyet *O*(*D*). Glow denklem (8) bunu söyler. Kodun 3. bölümü bunu ölçer: *D* = 2048'de `slogdet` 34 ms, köşegen toplamı 0,08 ms sürdü. İki yol üçgen matriste aynı sayıyı verdi (fark 0). Fikir şudur: Jacobian'ı hesaplayıp üçgen olmasını ummak yetmez. Katmanı, Jacobian'ı *her *x* için yapı gereği* üçgen olacak biçimde tasarlarız.

> **Sonuç: maliyet.** Genel Jacobian'da log-det *O*(*D*³), gradyanı da *O*(*D*³). Üçgen Jacobian'da log-det köşegen toplamıdır: *O*(*D*). Akış katmanlarının hepsi bu yapıyı kurar.

#### 5. RealNVP afin bağlaşım katmanı

Girdiyi ikiye böl: `x = (x_(1:d), x_(d+1:D))`. İlk parça aynen geçer. İkinci parça, ilk parçaya bağlı bir ölçek ve kaydırma ile değişir (RealNVP denklem (4)–(5); Şekil 3):

![Formül: y_{1:d} = x_{1:d}, \qquad y_{d+1:D} = x_{d+1:D} \odot \exp\big(s(x_{1:d})\big) + t(x_{1:d})](gorsel/k5-form-05.png)

*s*, *t*: ℝᵈ → ℝᴰ⁻ᵈ herhangi iki sinir ağıdır (ölçek ve kaydırma, scale and translation). ⊙ eleman eleman çarpımdır.

**Jacobian'ın türetmesi.** Jacobian'ı dört bloğa ayır. Her bloğu ayrı hesapla:

![Türetme kartı: 5. RealNVP afin bağlaşım katmanı](gorsel/k5-tur-05.png)

*Türetme kartı: RealNVP afin bağlaşım katmanı (adımlar numaralı).*

![Formül: \frac{\partial y}{\partial x^\top} = \begin{bmatrix} I_d & 0 \\ \dfrac{\partial y_{d+1:D}}{\partial x_{1:d}^\top} & \mathrm{diag}\big(\exp(s(x_{1:d}))\big) \end{bmatrix}](gorsel/k5-form-06.png)

Bu RealNVP denklem (6)'dır. Matris alt üçgendir; köşegeni `1, …, 1, e^(s_1), …, e^(s_(D−d))`'dir. 4. adımdaki sonuçla:

![Formül: \det\frac{\partial y}{\partial x^\top} = \prod_{j} e^{s_j(x_{1:d})} = \exp\Big(\sum_j s_j(x_{1:d})\Big), \qquad \ln\Big|\det\frac{\partial y}{\partial x^\top}\Big| = \sum_j s_j(x_{1:d}).](gorsel/k5-form-07.png)

*e*ˢ > 0 olduğu için mutlak değer gereksizdir. Log-det *s*'nin çıktısının toplamıdır; *s*'nin veya *t*'nin Jacobian'ı gerekmez. Bu yüzden *s* ve *t* istenildiği kadar derin olabilir (RealNVP §3.3).

**Tersin türetmesi.** *y* verilsin, *x*'i bul.

![Türetme kartı: 5. RealNVP afin bağlaşım katmanı](gorsel/k5-tur-06.png)

*Türetme kartı: RealNVP afin bağlaşım katmanı (adımlar numaralı).*

![Formül: x_{1:d} = y_{1:d}, \qquad x_{d+1:D} = \big(y_{d+1:D} - t(y_{1:d})\big) \odot \exp\big(-s(y_{1:d})\big)](gorsel/k5-form-08.png)

Bu RealNVP denklem (8)'dir. Ters, ileri geçişle aynı maliyettedir. *s* ve *t*'nin tersi hiç gerekmez; yalnız aynı ağlar yeniden çağrılır. Örnekleme yoğunluk hesabı kadar hızlıdır.

![Afin bağlaşımın ileri ve ters hesap grafiği](gorsel/k5-sek-03.png)

*Şekil 3. Afin bağlaşımın hesap grafiği (RealNVP Şekil 2'nin aynısı). Üstte ileri: sabit parça ağlara girer; ağlar ölçek *s* ve kaydırma *t* üretir. Altta ters: sabit parça aynen geldiği için aynı *s*, *t* yeniden hesaplanır; işlemler ters sırada ve ters işaretle uygulanır. Ağların kendisi hiç ters çevrilmez.*

**Maske biçimi.** Bölme bir ikili maske *b* ∈ {0, 1}ᴰ ile yazılabilir (RealNVP denklem (9)):

![Formül: y = b \odot x + (1 - b) \odot \Big(x \odot \exp\big(s(b \odot x)\big) + t(b \odot x)\Big), \qquad \ln|\det J| = \sum_j (1-b_j)\,s_j(b\odot x).](gorsel/k5-form-09.png)

*b*ⱼ = 1 olan boyutlar sabit kalır. Ağa yalnız *b*⊙*x* girer; bu, ağın değişen boyutları görmesini engeller. Engellenmezse sağ üst blok sıfır olmaz ve formül yanlış olur. Kodda `self.st(self.b * x)` satırı bu yüzden vardır.

**Kararlılık için iki ayrıntı.** (1) *e*ˢ üsteldir; büyük *s* taşmaya yol açar. RealNVP ölçeği *s* = *a*·tanh(·) ile sınırlar; *a* öğrenilir (RealNVP §4.1). Kod da böyle yapar. (2) Glow her bağlaşım ağının son katmanını sıfırla ilklendirir; başta *s* = *t* = 0 ve katman birim dönüşümdür (Glow §3.3, "Zero initialization"). Kodda eğitim öncesi NLL 2,4961'dir; bu, verinin doğrudan 𝒩(0, *I*) altındaki NLL'sidir. Toplamsal bağlaşım (additive coupling, NICE) *s* = 0 özel durumudur; log-det sıfırdır, hacim korunur.

> **Sonuç: afin bağlaşım.** İleri: `y_2 = x_2⊙e^(s(x_1)) + t(x_1)`. Ters: `x_2 = (y_2 − t(y_1))⊙e^(−s(y_1))`. Log-det: Σⱼ *s*ⱼ(*x*₁). *s* ve *t* keyfi ağlardır; ne tersleri ne Jacobian'ları gerekir.

#### 6. Maske ve kanal değiştirme

Tek bağlaşım katmanında `x_(1:d)` hiç değişmez. Çare: katmanları değişen maskelerle sıralamak. Bir katmanda sabit kalan boyutlar sonrakinde güncellenir (RealNVP §3.5, Şekil 4a). Kodda maskeler [1, 0] ve [0, 1] sırayla gelir.

- **Dama tahtası maskesi (checkerboard):** görüntüde koordinat toplamı tek olan piksellerde *b* = 1 (RealNVP §3.4, Şekil 3 sol).
- **Kanal maskesi (channel-wise):** kanalların ilk yarısında *b* = 1 (RealNVP §3.4, Şekil 3 sağ).
- **Permütasyon:** NICE ve RealNVP kanal sırasını ters çevirir. Permütasyon matrisinin determinantı ±1'dir; log-det sıfırdır. UDL §16.3.3 rastgele ve donmuş permütasyonları anlatır.

Bağlaşım akışlarının ifade gücü üzerine bilinen sonuç şudur: *D* boyutta *D* bağlaşım katmanı bir otoregresif akışı kurabilir; daha az katmanla evrensel olup olmadıkları bilinmiyor (UDL Böl. 16 notları, "Universality"). Pratikte az katman iyi çalışır.

#### 7. Glow: actnorm, tersinir 1×1 evrişim ve LU

Glow'un bir akış adımı üç katmandır: actnorm → tersinir 1×1 evrişim → afin bağlaşım (Glow Şekil 2a, Tablo 1). Girdi *h*×*w*×*c* şekilli bir tensördür; (*i*, *j*) piksel konumudur.

**Actnorm.** Kanal başına ölçek ve kaydırma: `y_(i,j) = s⊙x_(i,j) + b`, *s*, *b* ∈ ℝᶜ. Parametreler ilk batch'te veriye göre ilklendirilir: her kanalın çıktısı ortalama 0, varyans 1 olur. Sonra sıradan parametre olarak eğitilir (Glow §3.1). BatchNorm'un ([Aşama 3, Ders 0016](../../asama-3/lessons/0016-batchnorm.html)) aksine batch istatistiğine bağlı değildir; batch boyutu 1'de de çalışır.

*Log-det türetmesi.* Çıktının her elemanı yalnız aynı konumdaki aynı kanala bağlıdır. Jacobian köşegendir. Kanal *k*'nin köşegen elemanı *s*ₖ'dir ve *h*·*w* konumda tekrar eder. Köşegen çarpımı ∏ₖ *s*ₖʰʷ; logaritması:

![Formül: \ln|\det J_{\text{actnorm}}| = h\cdot w\cdot\sum_{k=1}^{c}\ln|s_k|.](gorsel/k5-form-10.png)

**Tersinir 1×1 evrişim.** Her pikselde aynı *c*×*c* matris: `y_(i,j) = Wx_(i,j)`. Sabit kanal permütasyonunun öğrenilen genellemesidir (Glow §3.2). *Log-det türetmesi:* çıktıyı piksel piksel sırala. Jacobian blok köşegen olur; *h*·*w* bloğun her biri *W*'dir. Blok köşegen matrisin determinantı blokların determinantlarının çarpımıdır: (det *W*)ʰʷ. Öyleyse:

![Formül: \ln\Big|\det\frac{\partial\,\mathrm{conv2D}(h; W)}{\partial h}\Big| = h\cdot w\cdot\ln|\det W|](gorsel/k5-form-11.png)

Bu Glow denklem (9)'dur. det *W*'nin maliyeti *O*(*c*³)'tür; çoğu zaman evrişimin kendi maliyeti *O*(*hwc*²) ile karşılaştırılabilir. *W* rastgele bir dönme matrisi ile ilklendirilir; dönmenin log-det'i 0'dır.

**LU parametrelemesi.** *W*'yi doğrudan ayrışmış biçimde tut (Glow denklem (10); UDL (16.9)):

![Formül: W = P\,L\,\big(U + \mathrm{diag}(s)\big)](gorsel/k5-form-12.png)

*P* sabit permütasyon, *L* köşegeni 1 olan alt üçgen, *U* köşegeni 0 olan üst üçgen, *s* bir vektördür. Determinantı türet:

![Türetme kartı: 7. Glow: actnorm, tersinir 1×1 evrişim ve LU](gorsel/k5-tur-07.png)

*Türetme kartı: Glow: actnorm, tersinir 1×1 evrişim ve LU (adımlar numaralı).*

İlklendirme: rastgele dönme *W*₀ çekilir, LU'su alınır; *P* sabit tutulur, *L*, *U*, *s* eğitilir (Glow §3.2). Tersi için *L* ve *U* + diag(*s*) üçgen olduğundan geri yerine koyma (back-substitution) yeterlidir: *O*(*c*²) (UDL §16.3.1).

**Glow'daki afin bağlaşım.** Tablo 1'de kanallar `x_a, x_b` diye ikiye bölünür; `(ln s, t) = NN(x_b)`, *y*ₐ = *s*⊙*x*ₐ + *t*, `y_b = x_b`. RealNVP ile aynı katmandır; yalnız adlar yer değiştirmiştir (orada değişen parça *x*ₐ'dır). Glow bölmeyi yalnız kanal ekseninde yapar (Glow §3.3).

> **Sonuç: Glow adımı.** Actnorm log-det *hw* Σ ln |*s*|. 1×1 evrişim log-det *hw* ln |det *W*|; LU ile *hw* Σ ln |*s*ᵢ|. Afin bağlaşım log-det Σ *s* (her konum ve kanal üzerinde; RealNVP gösterimi, §5). Glow bağlaşım ölçeğini *s* = exp(log *s*) diye yazar; o gösterimde aynı terim Σ ln |*s*|'dir. Üç katmandaki *s* ayrı parametrelerdir: actnorm ölçeği, LU köşegeni, bağlaşım ölçeği. Bir adımın log-det'i üçünün toplamıdır.

#### 8. Çok ölçekli mimari ve boyutun erken ayrılması

**Squeeze (sıkıştırma).** Her kanalda görüntü 2×2 karelere bölünür; her kare 1×1×4 olur. *h*×*w*×*c* tensör *h*/2×*w*/2×4*c* olur (RealNVP §3.6, Şekil 3). İşlem yalnız elemanların yerini değiştirir: Jacobian bir permütasyon matrisidir, |det | = 1, log-det 0'dır.

**Erken ayırma (factor out).** Her ölçekte değişkenlerin yarısı doğrudan Gauss olarak modellenir ve çıkarılır; kalan yarı dönüşüme devam eder (RealNVP denklem (13)–(16)):

![Formül: h^{(0)} = x, \qquad \big(z^{(i+1)}, h^{(i+1)}\big) = f^{(i+1)}\big(h^{(i)}\big), \qquad z^{(S)} = f^{(S)}\big(h^{(S-1)}\big), \qquad z = \big(z^{(1)}, \dots, z^{(S)}\big).](gorsel/k5-form-13.png)

*Log-olabilirlik neden hâlâ doğru?* Ayırma işlemi bir kimlik dönüşümüdür; yalnız değişkenlerin bir kısmının sonraki katmanlardan geçmemesine karar verir. Bileşke yine tersinirdir. Jacobian, ayrılan parçalara birim blok veren blok üçgen bir matristir. Öyleyse log-det, geçilen katmanların log-det'lerinin toplamıdır ve `ln p_Z (z) = Σ_i ln p_Z (z^((i)))`'dir (bağımsız Gauss parçaları).

Kazançlar (RealNVP §3.6): hesap ve bellek azalır; ince ölçekte ayrılan parçalar yerel ayrıntıyı, kaba ölçektekiler genel yapıyı tutar; kayıp ağın ortasına da dağılır. UDL §16.4 aynı fikri üretim yönünden anlatır: gizil vektörün parçaları farklı katmanlarda eklenir. Glow mimarisi *S* seviye ve seviye başına *K* akış adımıdır (Glow Şekil 2b). Not: RealNVP (13)–(16) ve Glow seviye sayısına *L* der; bu derste *L* kayıptır (*L*(*θ*)), bu yüzden seviye sayısı *S*'dir.

![Çok ölçekli akış mimarisi: squeeze, akış adımları, ayırma](gorsel/k5-sek-04.png)

*Şekil 4. Çok ölçekli mimari (RealNVP Şekil 4b, Glow Şekil 2b). Squeeze uzamsal boyutu kanala çevirir. Her seviyede *K* akış adımından sonra kanalların yarısı ayrılır ve *z*⁽ⁱ⁾ olur. Ayrılan parça sonraki katmanlardan geçmez; hesap azalır. Bileşke tersinir kalır ve toplam boyut korunur.*

#### 9. Otoregresif akış: MAF ve IAF

Bağlaşım iki blok kullanır. Otoregresif akış her boyutu ayrı blok sayar: *d*. çıktı, girdinin ilk *d* − 1 boyutuna bağlı tersinir bir dönüşümdür (UDL denklem (16.15)): `h′_d = g[h_d, ϕ(h_(1:d−1))]`. Afin seçimle, yoğunluk yönünde yazalım (maskeli otoregresif akış, MAF; Papamakarios ve ark., 2017):

![Formül: z_d = \big(x_d - \mu_d(x_{1:d-1})\big)\,\exp\big(-\alpha_d(x_{1:d-1})\big), \qquad d = 1, \dots, D.](gorsel/k5-form-14.png)

![Türetme kartı: 9. Otoregresif akış: MAF ve IAF](gorsel/k5-tur-08.png)

*Türetme kartı: Otoregresif akış: MAF ve IAF (adımlar numaralı).*

**IAF (ters otoregresif akış).** Aynı yapıyı üretim yönüne koy (Kingma ve ark., 2016): *x**d* = *z**d* *e*α*d*(*z*1:*d* − 1) + μ*d*(*z*1:*d* − 1). Şimdi örnekleme tek geçiştir, çünkü bütün *z* baştan bilinir. Ama dışarıdan gelen bir *x*'in yoğunluğu için *z*'yi sırayla çözmek gerekir: *D* adım (UDL §16.3.5). Bir istisna: IAF'nin kendi ürettiği örneklerin *z*'si zaten bilinir; onların yoğunluğu ucuzdur. Bu yüzden IAF, VAE sonsalı ve damıtma için uygundur: MAF öğretmen, IAF öğrenci (UDL §16.3.5 ve §16.5.3). Parallel WaveNet, WaveNet'i bir IAF'ye damıtır (UDL Böl. 16 notları).

![Tablo](gorsel/k5-tab-01.png)

Bağlaşım, otoregresif akışın özel durumudur: ilk *d* boyut için koşullayıcı sabittir, sonrakiler yalnız ilk *d*'ye bakar. İki yönü de hızlı yapan budur; bedeli katman başına daha az bağımlılıktır. Kodun 8. bölümü *D* = 6 için sayar: yoğunluk 1, örnekleme 6 koşullayıcı çağrısı.

#### 10. Akışların sınırı: boyut ve topoloji

**Boyut korunur.** *f* birebir-örten olmalı ve Jacobian'ı kare olmalıdır. Öyleyse *z*, *x* ile aynı boyuttadır (UDL §16.4). VAE ve GAN gizil boyutu küçültür; akış küçültemez. Doğal veri çoğu zaman düşük boyutlu bir yüzeyin (manifold) yakınındadır. Akış bütün ℝᴰ'ye yoğunluk dağıtmak zorundadır. Yüzeye yaklaşmak için bazı yönlerde hacmi çok sıkıştırır; Jacobian kötü koşullu olur. Dequantization bu nedenle de gereklidir: veriye küçük bir kalınlık verir.

**Topoloji korunur (ispat).**

![Türetme kartı: 10. Akışların sınırı: boyut ve topoloji](gorsel/k5-tur-09.png)

*Türetme kartı: Akışların sınırı: boyut ve topoloji (adımlar numaralı).*

Sonuç: iki ayrık modu tam ayıramaz. Ancak aradaki bölgeye çok az kütle bırakarak yaklaşır. Bunun için *g* bir yerde çok gerilmelidir: gizilde birbirine yakın iki nokta *x*'te iki ayrı aya gider. Bu, büyük Lipschitz sabiti ve kararsız eğitim demektir. Kodun 6. bölümü bunu ölçer. Gizilde üst ayın tepesinden alt ayın dibine düz bir yol çizildi. Yolun *x*'teki görüntüsü sürekli bir eğridir; aylar arasındaki boşluktan geçmek zorundadır. Esneme |*dx*|/|*dz*| yol boyunca medyan 1,77 iken en büyük 217,5 oldu. Modelden çekilen örneklerin %0,32'si boşlukta düştü; gerçek veride oran 0'dır. Şekil 6'daki ince "köprü" budur. Gizile fazladan boyut eklemek (augmentation) bu sınırı gevşetir; UDL Böl. 16 notları Dupont ve ark. (2019)'u anar.

![Bağlantılı Gauss desteğinin iki ay üzerine ince bir köprüyle taşınması](gorsel/k5-sek-05.png)

*Şekil 5. Topoloji sınırı. Sürekli bir dönüşüm bağlantılı bir kümeyi koparamaz. Taban dağılımın tek parça desteği iki ayın üzerine taşınınca aralarında ince bir köprü kalır. Model köprüdeki kütleyi küçültebilir; sıfırlayamaz.*

#### 11. Sürekli normalizing flow'a köprü

Artık bağlantı ([Aşama 3, Ders 0018](../../asama-3/lessons/0018-artik-baglantilar.html)) biçiminde küçük adımlar düşün: *h*ₖ₊₁ = *h*ₖ + *ε* *u*(*h*ₖ), *ε* = 1/*K*. Bu, *dh*/*dt* = *u*(*h*) ODE'sinin Euler adımıdır. Bir adımın Jacobian'ı *I* + *εJ*ᵤ'dur.

![Türetme kartı: 11. Sürekli normalizing flow'a köprü](gorsel/k5-tur-10.png)

*Türetme kartı: Sürekli normalizing flow'a köprü (adımlar numaralı).*

Bu anlık değişken değişimidir (instantaneous change of variables; FMG denklem (3.30)). Log-det'in yerini Jacobian'ın izi alır. İz, determinanttan çok ucuzdur ve katmanın tersinirliği için özel yapı gerekmez; ODE'nin çözümü kendiliğinden tersinirdir. Rezende ve Mohamed §3.2 bunu "sonsuz küçük akış" (infinitesimal flow) diye anar. İz yüksek boyutta yine pahalıdır; Hutchinson kestiricisi tr(*A*) = *E*[*ε*ᵀ*Aε*] kullanılır (UDL (16.23)–(16.24); FMG (3.32)). Ayrıntılı türetme Ders 0016'dadır; Ders 0011'deki olasılık akışı ODE'sinin tam olabilirliği de bu formülden gelir.

Kodun 9. bölümü bunu doğrusal *u*(*h*) = *Ah* için doğrular. Kesin sonuç: ln |det *e*ᴬ| = tr(*A*) = −0,2. *K* Euler adımının log-det toplamı *K* = 1, 10, 100, 1000 için 0,3716; −0,1359; −0,1937; −0,1994 olur ve −0,2'ye yaklaşır.

> **Sonuç: sürekli sınır.** Sonlu akış: `ln p_X = ln p_Z + Σ_k ln |det J_k|`. Sonsuz küçük adımlar: (*d*/*dt*) ln *p*ₜ = −tr(∂*u*/∂*h*). Determinant ize dönüşür.

### Elle örnek

#### A. 1B doğrusal akış

*Z* ∼ 𝒩(0, 1), üretim yönü *x* = *g*(*z*) = 2*z* + 1. Normalleştirme yönü *f*(*x*) = (*x* − 1)/2, *f*′(*x*) = 0,5.

- *x* = 1: *z* = 0. `p_Z (0) = 1/√(2π) = 0,398942`. `p_X (1) = 0,398942·0,5 = 0,199471`.
- *x* = 3: *z* = 1. `p_Z (1) = e^(−1/2)/√(2π) = 0,606531·0,398942 = 0,241971`. `p_X (3) = 0,120985`.
- Denetim: *X* = 2*Z* + 1 ∼ 𝒩(1, 4). 𝒩(1, 4)'ün yoğunluğu *x* = 1'de 1/√(8*π*) = 0,199471, *x* = 3'te `e^(−4/8)/√(8π) = 0,120985`. Aynı.

Kod (1. bölüm) aynı sayıları verir. 2 milyon örnekli histogram *x* ≈ 1'de 0,2003 verdi; fark Monte Carlo gürültüsüdür.

#### B. 2B afin bağlaşım

*D* = 2, *d* = 1. Ağlar yerine basit fonksiyonlar: *s*(*x*₁) = 0,5 *x*₁, *t*(*x*₁) = *x*₁ − 1. Girdi *x* = (1, 2).

![Türetme kartı: B. 2B afin bağlaşım](gorsel/k5-tur-11.png)

*Türetme kartı: B. 2B afin bağlaşım (adımlar numaralı).*

Kodun 2. bölümü aynı Jacobian'ı `torch.autograd.functional.jacobian` ile hesaplar: [[1, 0], [2,648721, 1,648721]].

#### C. Euler adımlarında log-det

*A* = `[[0,3, −1], [0,8, −0,5]]`, tr(*A*) = −0,2.

- *K* = 1: *I* + *A* = `[[1,3, −1], [0,8, 0,5]]`. det = 1,3·0,5 − (−1)·0,8 = 0,65 + 0,8 = 1,45. ln 1,45 = 0,371564.
- *K* = 10: *I* + *A*/10 = `[[1,03, −0,1], [0,08, 0,95]]`. det = 0,9785 + 0,008 = 0,9865. ln 0,9865 = −0,013592. On adım: −0,135920.
- Sınır: −0,2. Birinci mertebe yaklaşım *K*·*ε* tr(*A*) = −0,2'dir; fark *O*(*ε*) ile küçülür.

### Kod

Dosya: `asama-6/kod/0005_realnvp_iki_ay.py`. Yalnız CPU kullanır (GPU gerekmez); tohum sabittir; bu makinede bir çalıştırma 1–4 dakika sürdü (makine boşken yaklaşık 1,5, yük altındayken 3,5 dakika). Dokuz bölüm ve iki şekil vardır. Önce tam kod, sonra satır grupları açıklaması, sonra gerçek çıktı.

```
"""Ders 0005 — Normalizing flow: değişken değişimi.

İki ay verisinde RealNVP (afin bağlaşım), ters dönüşümün ve log-determinantın
torch.autograd.functional.jacobian ile sayısal doğrulanması, öğrenilen yoğunluğun çizimi.
Ek doğrulamalar: 1B ve 2B elle örnek, O(n^3) maliyet, Glow actnorm / 1x1 evrişim (LU),
squeeze, otoregresif akış (MAF) ve sürekli akışa köprü (log det exp(tA) = t tr A).

Yön kuralı (RealNVP §3.1): f: x -> z (normalleştirme yönü), g = f^{-1}: z -> x (üretim yönü).
Yalnız CPU kullanır. Çalıştırma:
  asama-5/.venv-gpu/Scripts/python.exe asama-6/kod/0005_realnvp_iki_ay.py
"""
import math
import sys
import time
from pathlib import Path

import numpy as np
import scipy.linalg
import torch
import torch.nn as nn
from torch.autograd.functional import jacobian

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(parents=True, exist_ok=True)
torch.manual_seed(0)
np.random.seed(0)
torch.set_num_threads(4)
sys.stdout.reconfigure(encoding="utf-8")   # Windows: çıktı dosyaya yönlenince cp1254 "≈" yazamaz
LN2PI = math.log(2 * math.pi)


def log_normal(z):
    """Standart normalin log yoğunluğu, son eksende toplanır: -D/2 ln(2 pi) - |z|^2/2."""
    return -0.5 * (z.shape[-1] * LN2PI + (z ** 2).sum(-1))


def iki_ay(n, gurultu=0.05, gen=None):
    """İki ay verisi (scikit-learn make_moons ile aynı geometri)."""
    n1 = n // 2
    n2 = n - n1
    t1 = torch.rand(n1, generator=gen) * math.pi
    t2 = torch.rand(n2, generator=gen) * math.pi
    ust = torch.stack([torch.cos(t1), torch.sin(t1)], 1)              # üst ay
    alt = torch.stack([1 - torch.cos(t2), 0.5 - torch.sin(t2)], 1)     # alt ay
    x = torch.cat([ust, alt], 0)
    x = x + gurultu * torch.randn(x.shape, generator=gen)
    return x[torch.randperm(n, generator=gen)]


def aylara_uzaklik(x, m=2000):
    """Her noktanın iki ayın gürültüsüz eğrisine en küçük uzaklığı."""
    t = torch.linspace(0, math.pi, m, dtype=x.dtype)
    egri = torch.cat([torch.stack([torch.cos(t), torch.sin(t)], 1),
                      torch.stack([1 - torch.cos(t), 0.5 - torch.sin(t)], 1)], 0)
    return torch.cdist(x, egri).min(1).values


# ---------------------------------------------------------------- RealNVP
class AfinBaglasim(nn.Module):
    """RealNVP afin bağlaşım (Dinh ve ark. 2017, denklem 9), maske b ile.
    ileri (x -> y):  y = b*x + (1-b)*(x*exp(s(b*x)) + t(b*x)),  log|det| = sum (1-b)*s
    ters  (y -> x):  x = b*y + (1-b)*((y - t(b*y)) * exp(-s(b*y)))"""

    def __init__(self, maske, gizli=64):
        super().__init__()
        self.register_buffer("b", maske)
        d = maske.numel()
        self.ag = nn.Sequential(nn.Linear(d, gizli), nn.ReLU(),
                                nn.Linear(gizli, gizli), nn.ReLU(),
                                nn.Linear(gizli, 2 * d))
        nn.init.zeros_(self.ag[-1].weight)       # başta s = t = 0: katman birim dönüşüm
        nn.init.zeros_(self.ag[-1].bias)
        self.s_olcek = nn.Parameter(torch.ones(d))   # s = ölçek * tanh(.) (RealNVP §4.1)

    def st(self, sabit):
        s_ham, t = self.ag(sabit).chunk(2, -1)
        s = self.s_olcek * torch.tanh(s_ham)
        return s * (1 - self.b), t * (1 - self.b)    # sabit kalan boyutlarda s = t = 0

    def ileri(self, x):
        s, t = self.st(self.b * x)
        y = self.b * x + (1 - self.b) * (x * torch.exp(s) + t)
        return y, s.sum(-1)

    def ters(self, y):
        s, t = self.st(self.b * y)
        x = self.b * y + (1 - self.b) * ((y - t) * torch.exp(-s))
        return x


class RealNVP(nn.Module):
    def __init__(self, d=2, katman=8, gizli=64):
        super().__init__()
        maskeler = [torch.tensor([1.0, 0.0]) if k % 2 == 0 else torch.tensor([0.0, 1.0])
                    for k in range(katman)]
        self.katmanlar = nn.ModuleList([AfinBaglasim(m, gizli) for m in maskeler])

    def f(self, x):
        """Normalleştirme yönü x -> z; log|det df/dx| katman katkılarının toplamıdır."""
        logdet = torch.zeros(x.shape[0], dtype=x.dtype)
        for k in self.katmanlar:
            x, ld = k.ileri(x)
            logdet = logdet + ld
        return x, logdet

    def g(self, z, ara=False):
        """Üretim yönü z -> x: katmanların tersi, ters sırada."""
        adimlar = [z]
        for k in reversed(self.katmanlar):
            z = k.ters(z)
            adimlar.append(z)
        return adimlar if ara else z

    def log_p(self, x):
        z, logdet = self.f(x)
        return log_normal(z) + logdet                 # ln p_X(x) = ln p_Z(f(x)) + ln|det J_f(x)|


def baslik(m):
    print("\n=== " + m + " ===")


if __name__ == "__main__":
    # ------------------------------------------------------------ 1. 1B elle örnek
    baslik("1. 1B değişken değişimi: Z ~ N(0,1), x = g(z) = 2z + 1, f(x) = (x-1)/2")
    for x in [1.0, 3.0]:
        z = (x - 1) / 2
        pz = math.exp(-z * z / 2) / math.sqrt(2 * math.pi)
        px = pz * abs(1 / 2)
        px_dogru = math.exp(-(x - 1) ** 2 / 8) / math.sqrt(2 * math.pi * 4)   # N(1, 4) yoğunluğu
        print(f"x={x}: z={z:.4f}  p_Z(z)={pz:.6f}  |f'(x)|=0.5  p_X(x)={px:.6f}  N(1,4) yoğunluğu={px_dogru:.6f}")
    # Monte Carlo: x = g(z) örneklerinin [0.9, 1.1] aralığındaki oranı / 0.2
    zs = torch.randn(2_000_000, dtype=torch.float64)
    xs = 2 * zs + 1
    oran = ((xs > 0.9) & (xs < 1.1)).double().mean().item() / 0.2
    print(f"Monte Carlo histogram yoğunluğu x≈1: {oran:.4f}  (formül 0.199471)")

    # ------------------------------------------------------------ 2. 2B elle bağlaşım
    baslik("2. 2B afin bağlaşım elle örnek: s(x1)=0.5*x1, t(x1)=x1-1, x=(1,2)")

    def tek_baglasim(x):
        s = 0.5 * x[0]
        t = x[0] - 1
        return torch.stack([x[0], x[1] * torch.exp(s) + t])

    x0 = torch.tensor([1.0, 2.0], dtype=torch.float64)
    y0 = tek_baglasim(x0)
    J = jacobian(tek_baglasim, x0)
    s0, t0 = 0.5 * y0[0], y0[0] - 1
    x_geri = torch.stack([y0[0], (y0[1] - t0) * torch.exp(-s0)])
    lp = log_normal(y0) + 0.5
    print("y =", [round(v, 6) for v in y0.tolist()])
    print("Jacobian =", [[round(v, 6) for v in r] for r in J.tolist()])
    print(f"det J = {torch.det(J).item():.6f}   exp(s) = {math.exp(0.5):.6f}   log|det| = {torch.logdet(J).item():.6f}")
    print("ters: x =", [round(v, 6) for v in x_geri.tolist()])
    print(f"ln p_Z(y) = {log_normal(y0).item():.6f}   ln p_X(x) = {lp.item():.6f}")

    # ------------------------------------------------------------ 3. maliyet
    baslik("3. Maliyet: tam determinant O(n^3) ile üçgen köşegen O(n) (float64, CPU, 4 iş parçacığı)")
    print("   n   slogdet (ms)   köşegen toplamı (ms)   oran")
    for n in [256, 512, 1024, 2048]:
        A = torch.randn(n, n, dtype=torch.float64) / math.sqrt(n) + torch.eye(n, dtype=torch.float64)
        Lt = torch.tril(A)
        for _ in range(3):                                   # ısınma
            torch.linalg.slogdet(A)
            torch.log(torch.diagonal(Lt).abs()).sum()
        t_0 = time.perf_counter()
        for _ in range(20):
            torch.linalg.slogdet(A)
        t_tam = (time.perf_counter() - t_0) / 20 * 1e3
        t_0 = time.perf_counter()
        for _ in range(20):
            torch.log(torch.diagonal(Lt).abs()).sum()
        t_ucg = (time.perf_counter() - t_0) / 20 * 1e3
        fark = abs(torch.linalg.slogdet(Lt)[1] - torch.log(torch.diagonal(Lt).abs()).sum()).item()
        print(f"{n:5d}   {t_tam:10.3f}   {t_ucg:12.4f}   {t_tam / t_ucg:10.0f}   (üçgende iki yol farkı {fark:.1e})")

    # ------------------------------------------------------------ 4. eğitim
    baslik("4. İki ay verisinde RealNVP eğitimi (8 bağlaşım, gizli 64, Adam 1e-3, batch 512)")
    gen = torch.Generator().manual_seed(1)
    egitim = iki_ay(20000, gen=gen)
    test = iki_ay(5000, gen=gen)
    model = RealNVP()
    print("parametre sayısı:", sum(p.numel() for p in model.parameters()))
    with torch.no_grad():
        print(f"eğitim öncesi test NLL (nat): {-model.log_p(test).mean().item():.4f}"
              f"   (birim akış: N(0,I) altında NLL)")
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    t_0 = time.perf_counter()
    for adim in range(1, 4001):
        idx = torch.randint(0, egitim.shape[0], (512,))
        kayip = -model.log_p(egitim[idx]).mean()          # negatif log-olabilirlik
        opt.zero_grad()
        kayip.backward()
        opt.step()
        if adim in (1, 500, 1000, 2000, 3000, 4000):
            with torch.no_grad():
                print(f"adım {adim:5d}  eğitim batch NLL {kayip.item():.4f}  test NLL {-model.log_p(test).mean().item():.4f}")
    print(f"eğitim süresi: {time.perf_counter() - t_0:.1f} s")

    # ------------------------------------------------------------ 5. ters ve log-det doğrulaması
    baslik("5. Ters dönüşüm ve log-determinant doğrulaması (float64)")
    m64 = model.double().eval()
    x64 = test.double()
    with torch.no_grad():
        z64, ld64 = m64.f(x64)
        x_geri = m64.g(z64)
        z_ornek = torch.randn(5000, 2, dtype=torch.float64)
        z_geri, _ = m64.f(m64.g(z_ornek))
    print(f"max |g(f(x)) - x| = {(x_geri - x64).abs().max().item():.2e}   (eşik 1e-10)")
    print(f"max |f(g(z)) - z| = {(z_geri - z_ornek).abs().max().item():.2e}   (eşik 1e-10)")
    farklar = []
    for i in range(200):
        xi = x64[i]
        Ji = jacobian(lambda v: m64.f(v[None])[0][0], xi)
        farklar.append(abs(torch.linalg.slogdet(Ji)[1].item() - ld64[i].item()))
    print(f"200 noktada max |slogdet(autograd Jacobian) - model log-det| = {max(farklar):.2e}   (eşik 1e-10)")
    xi = x64[0]
    J1 = jacobian(lambda v: m64.katmanlar[0].ileri(v[None])[0][0], xi)
    print("1. katmanın Jacobian'ı (maske [1,0]):", [[round(v, 4) for v in r] for r in J1.tolist()])
    print(f"   sağ üst eleman = {J1[0, 1].item():.1e} (alt üçgen)  det = {torch.det(J1).item():.6f}"
          f"  exp(s) = {torch.exp(m64.katmanlar[0].st(m64.katmanlar[0].b * xi[None])[0][0, 1]).item():.6f}")
    # bileşke: katman log-det toplamı = tam Jacobian log-det (aynı nokta)
    parca = []
    h = xi[None]
    for k in m64.katmanlar:
        Jk = jacobian(lambda v, k=k: k.ileri(v[None])[0][0], h[0])
        parca.append(torch.linalg.slogdet(Jk)[1].item())
        h, _ = k.ileri(h)
    Jtam = jacobian(lambda v: m64.f(v[None])[0][0], xi)
    print(f"katman log-det'leri: {[round(p, 4) for p in parca]}")
    print(f"toplam = {sum(parca):.6f}   tam Jacobian log-det = {torch.linalg.slogdet(Jtam)[1].item():.6f}")

    # ------------------------------------------------------------ 6. yoğunluk integrali ve topoloji
    baslik("6. Öğrenilen yoğunluk: ızgarada integral, örnekler, köprü bölgesi")
    xs_ = torch.linspace(-2.5, 3.5, 601, dtype=torch.float64)
    ys_ = torch.linspace(-2.0, 2.5, 451, dtype=torch.float64)
    XX, YY = torch.meshgrid(xs_, ys_, indexing="xy")
    izgara = torch.stack([XX.reshape(-1), YY.reshape(-1)], 1)
    with torch.no_grad():
        p_izgara = torch.exp(m64.log_p(izgara)).reshape(XX.shape)
    dA = (xs_[1] - xs_[0]) * (ys_[1] - ys_[0])
    print(f"ızgarada integral ∫p dx ≈ {(p_izgara.sum() * dA).item():.4f}   (1'e yakın olmalı; kalan kütle ızgara dışında)")
    with torch.no_grad():
        ornek = m64.g(torch.randn(20000, 2, dtype=torch.float64, generator=torch.Generator().manual_seed(3)))
    u_model = aylara_uzaklik(ornek)
    u_veri = aylara_uzaklik(test.double())
    print(f"eğriye uzaklığı > 0.25 olan örnek oranı: model {(u_model > 0.25).double().mean().item():.4f}"
          f"   gerçek veri {(u_veri > 0.25).double().mean().item():.4f}")
    # topoloji: gizilde düz bir yol, üretim yönünde iki ayı birleştiren sürekli bir eğriye gider
    with torch.no_grad():
        uclar = torch.tensor([[0.0, 1.0], [1.0, -0.5]], dtype=torch.float64)   # üst ay tepesi, alt ay dibi
        z_uc, _ = m64.f(uclar)
        lam = torch.linspace(0, 1, 2001, dtype=torch.float64)[:, None]
        z_yol = (1 - lam) * z_uc[0] + lam * z_uc[1]
        x_yol = m64.g(z_yol)
        u_yol = aylara_uzaklik(x_yol)
        adim_x = (x_yol[1:] - x_yol[:-1]).norm(dim=1)
        adim_z = (z_yol[1:] - z_yol[:-1]).norm(dim=1)
        esneme = adim_x / adim_z
    print(f"gizil yol: z_üst = {[round(v, 3) for v in z_uc[0].tolist()]}  z_alt = {[round(v, 3) for v in z_uc[1].tolist()]}")
    print(f"yolun x'teki görüntüsünde boşlukta (uzaklık > 0.25) kalan nokta oranı: {(u_yol > 0.25).double().mean().item():.4f}")
    print(f"yol boyunca esneme |dx|/|dz|: medyan {esneme.median().item():.3f}  en büyük {esneme.max().item():.3f}")
    print(f"yol üzerindeki en küçük ln p(x): {m64.log_p(x_yol).min().item():.3f}")

    # ------------------------------------------------------------ 7. Glow: actnorm, 1x1 evrişim (LU), squeeze
    baslik("7. Glow katmanları: actnorm, tersinir 1x1 evrişim (LU), squeeze")
    c, hh, ww = 4, 3, 3
    xg = torch.randn(1, c, hh, ww, dtype=torch.float64)
    # actnorm: veriye bağlı ilklendirme (bir batch'te kanal başına ortalama 0, std 1)
    batch = 3.0 + 2.0 * torch.randn(64, c, hh, ww, dtype=torch.float64)
    ort = batch.mean((0, 2, 3))
    std = batch.std((0, 2, 3))
    s_an = 1 / std
    b_an = -ort / std
    y_batch = batch * s_an[None, :, None, None] + b_an[None, :, None, None]
    print("actnorm ilklendirme sonrası kanal ortalaması:", [round(v, 6) + 0.0 for v in y_batch.mean((0, 2, 3)).tolist()])
    print("actnorm ilklendirme sonrası kanal std'si   :", [round(v, 6) for v in y_batch.std((0, 2, 3)).tolist()])

    def actnorm(v):
        return (v.reshape(1, c, hh, ww) * s_an[None, :, None, None] + b_an[None, :, None, None]).reshape(-1)

    Ja = jacobian(actnorm, xg.reshape(-1))
    print(f"actnorm: slogdet(Jacobian 36x36) = {torch.linalg.slogdet(Ja)[1].item():.6f}"
          f"   h*w*sum ln|s| = {hh * ww * torch.log(s_an.abs()).sum().item():.6f}")
    # 1x1 evrişim: rastgele dik (ortogonal) matrisle ilklendirme (QR; det Q = ±1), sonra LU parametrelemesi W = P L (U + diag(s))
    Q, _ = torch.linalg.qr(torch.randn(c, c, dtype=torch.float64))
    print(f"rastgele dik matris: ln|det Q| = {torch.linalg.slogdet(Q)[1].item():.2e}")
    W = Q + 0.3 * torch.randn(c, c, dtype=torch.float64)       # bir SGD adımından sonraki gibi
    P_, L_, U_ = scipy.linalg.lu(W.numpy())
    P_, L_, U_ = map(torch.from_numpy, (P_, L_, U_))
    s_lu = torch.diagonal(U_)
    U_kati = torch.triu(U_, 1)
    W_yeni = P_ @ L_ @ (U_kati + torch.diag(s_lu))
    print(f"max |P L (U + diag s) - W| = {(W_yeni - W).abs().max().item():.2e}")
    print(f"ln|det W|: slogdet = {torch.linalg.slogdet(W)[1].item():.6f}   sum ln|s| = {torch.log(s_lu.abs()).sum().item():.6f}")

    def conv1x1(v):
        return torch.einsum("ij,bjhw->bihw", W, v.reshape(1, c, hh, ww)).reshape(-1)

    Jc = jacobian(conv1x1, xg.reshape(-1))
    print(f"1x1 evrişim: slogdet(Jacobian 36x36) = {torch.linalg.slogdet(Jc)[1].item():.6f}"
          f"   h*w*ln|det W| = {hh * ww * torch.linalg.slogdet(W)[1].item():.6f}")
    ters_hata = (torch.einsum("ij,bjhw->bihw", torch.linalg.inv(W), conv1x1(xg.reshape(-1)).reshape(1, c, hh, ww)) - xg).abs().max()
    print(f"1x1 evrişim ters hatası: {ters_hata.item():.2e}")

    def squeeze(v):                                 # (1, C, H, W) -> (1, 4C, H/2, W/2)
        b_, c_, h_, w_ = v.shape
        v = v.reshape(b_, c_, h_ // 2, 2, w_ // 2, 2).permute(0, 1, 3, 5, 2, 4)
        return v.reshape(b_, 4 * c_, h_ // 2, w_ // 2)

    def unsqueeze(v):
        b_, c_, h_, w_ = v.shape
        v = v.reshape(b_, c_ // 4, 2, 2, h_, w_).permute(0, 1, 4, 2, 5, 3)
        return v.reshape(b_, c_ // 4, 2 * h_, 2 * w_)

    xs4 = torch.arange(16, dtype=torch.float64).reshape(1, 1, 4, 4)
    print("squeeze 1x1x4x4 -> şekil", tuple(squeeze(xs4).shape), "  geri hata",
          (unsqueeze(squeeze(xs4)) - xs4).abs().max().item())
    Js = jacobian(lambda v: squeeze(v.reshape(1, 1, 4, 4)).reshape(-1), xs4.reshape(-1))
    print(f"squeeze Jacobian'ı permütasyon: |det| = {abs(torch.det(Js).item()):.1f}")

    # ------------------------------------------------------------ 8. otoregresif akış (MAF)
    baslik("8. Otoregresif afin akış (MAF yönü), D = 6")
    D = 6
    gizli = 32
    # MADE maskeleri: girdi derecesi 1..D, gizli derece 1..D-1, çıktı d yalnız < d derecelere bağlı
    der_g = torch.arange(1, D + 1)
    der_h = torch.arange(gizli) % (D - 1) + 1
    M1 = (der_h[:, None] >= der_g[None, :]).double()             # gizli <- girdi
    M2 = (der_g[:, None] > der_h[None, :]).double()              # çıktı <- gizli
    W1 = torch.randn(gizli, D, dtype=torch.float64) * 0.5
    W2m = torch.randn(D, gizli, dtype=torch.float64) * 0.3
    W2a = torch.randn(D, gizli, dtype=torch.float64) * 0.3
    sayac = {"n": 0}

    def kosullayici(x):
        sayac["n"] += 1
        h_ = torch.tanh(x @ (W1 * M1).T)
        return h_ @ (W2m * M2).T, h_ @ (W2a * M2).T          # mu_d(x_<d), alpha_d(x_<d)

    def maf_f(x):                                           # yoğunluk yönü: tek geçiş
        mu, al = kosullayici(x)
        return (x - mu) * torch.exp(-al), -al.sum(-1)

    def maf_g(z):                                           # örnekleme yönü: D sıralı geçiş
        x = torch.zeros_like(z)
        for d in range(D):
            mu, al = kosullayici(x)
            x = x.clone()
            x[..., d] = z[..., d] * torch.exp(al[..., d]) + mu[..., d]
        return x

    xm = torch.randn(D, dtype=torch.float64)
    sayac["n"] = 0
    zm, ldm = maf_f(xm[None])
    n_f = sayac["n"]
    sayac["n"] = 0
    xm_geri = maf_g(zm)
    n_g = sayac["n"]
    Jm = jacobian(lambda v: maf_f(v[None])[0][0], xm)
    print(f"koşullayıcı çağrısı: yoğunluk (f) {n_f}, örnekleme (g) {n_g}")
    print(f"ters hata: {(xm_geri[0] - xm).abs().max().item():.2e}")
    print(f"Jacobian'ın köşegen üstü en büyük |eleman|: {torch.triu(Jm, 1).abs().max().item():.1e}  (alt üçgen)")
    print(f"slogdet(Jacobian) = {torch.linalg.slogdet(Jm)[1].item():.6f}   -sum alpha = {ldm.item():.6f}")

    # ------------------------------------------------------------ 9. sürekli akışa köprü
    baslik("9. Sürekli akışa köprü: dx/dt = A x, K Euler adımı, ln|det| -> tr(A)")
    A = torch.tensor([[0.3, -1.0], [0.8, -0.5]], dtype=torch.float64)
    print(f"tr(A) = {torch.trace(A).item():.6f}   ln|det exp(A)| = {torch.linalg.slogdet(torch.linalg.matrix_exp(A))[1].item():.6f}")
    for K in [1, 10, 100, 1000]:
        adim = torch.eye(2, dtype=torch.float64) + A / K
        top = K * torch.linalg.slogdet(adim)[1].item()          # K adımın log-det toplamı
        print(f"K={K:5d}: K adımın log-det toplamı = {top:.6f}")

    # ------------------------------------------------------------ 10. şekiller
    m32 = model.float()
    with torch.no_grad():
        zt, _ = m32.f(test[:3000])
        orn32 = m32.g(torch.randn(3000, 2, generator=torch.Generator().manual_seed(4)))
    fig, ax = plt.subplots(1, 4, figsize=(17, 4.2))
    ax[0].scatter(test[:3000, 0], test[:3000, 1], s=2, c="#1f77b4")
    ax[0].set_title("Test verisi (iki ay)")
    lp_izgara = torch.log(p_izgara.clamp_min(1e-12)).numpy()
    im = ax[1].imshow(lp_izgara, origin="lower", extent=[-2.5, 3.5, -2.0, 2.5],
                      vmin=-12, vmax=lp_izgara.max(), cmap="viridis", aspect="auto")
    ax[1].set_title("Öğrenilen ln p(x)")
    fig.colorbar(im, ax=ax[1], fraction=0.046)
    ax[2].scatter(orn32[:, 0], orn32[:, 1], s=2, c="#d62728")
    ax[2].set_title("Akıştan örnek: x = g(z)")
    ax[3].scatter(zt[:, 0], zt[:, 1], s=2, c="#2ca02c")
    for r in (1, 2, 3):
        ax[3].add_patch(plt.Circle((0, 0), r, fill=False, ls="--", color="k", lw=0.8))
    ax[3].set_title("Veri gizile: z = f(x), daireler 1-2-3 std")
    ax[3].set_aspect("equal")
    for a in ax[[0, 1, 2]]:
        a.set_xlim(-2.5, 3.5)
        a.set_ylim(-2.0, 2.5)
    ax[3].set_xlim(-4, 4)
    ax[3].set_ylim(-4, 4)
    fig.tight_layout()
    fig.savefig(CIKTI / "0005_iki_ay_yogunluk.png", dpi=110)
    plt.close(fig)

    with torch.no_grad():
        zr = torch.randn(4000, 2, generator=torch.Generator().manual_seed(5))
        adimlar = m32.g(zr, ara=True)
    renk = torch.atan2(zr[:, 1], zr[:, 0]).numpy()
    secim = [0, 2, 4, 6, 8]
    fig, ax = plt.subplots(1, len(secim), figsize=(17, 3.6))
    for a, k in zip(ax, secim):
        p_ = adimlar[k]
        a.scatter(p_[:, 0], p_[:, 1], s=2, c=renk, cmap="hsv")
        a.set_title(f"{k} ters katmandan sonra" if k else "z ~ N(0, I)")
        a.set_xlim(-3.5, 3.5)
        a.set_ylim(-3.5, 3.5)
        a.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(CIKTI / "0005_katmanlar.png", dpi=110)
    plt.close(fig)
    print("\nşekiller:", "0005_iki_ay_yogunluk.png", "0005_katmanlar.png")
```

#### Kodun açıklaması

- **İçe aktarma ve ayar.** `matplotlib.use("Agg")` ekransız çizim içindir. `CIKTI` şekil klasörüdür; yoksa oluşturulur. `torch.manual_seed(0)` ve `np.random.seed(0)` tohumu sabitler. `torch.set_num_threads(4)` CPU iş parçacığını sınırlar; süre ölçümleri buna bağlıdır.
- **`log_normal(z)`.** Standart normalin log yoğunluğu: −(*D*/2) ln 2*π* − 1/2‖*z*‖². `z.shape[-1]` boyut *D*'dir; toplam son eksendedir, böylece batch'teki her örnek için bir sayı döner.
- **`iki_ay(n)`.** Üst ay (cos *t*, sin *t*), alt ay (1 − cos *t*, 0,5 − sin *t*), *t* ∈ [0, *π*]. Gürültü std'si 0,05. Sonra karıştırılır. scikit-learn'ün `make_moons` geometrisiyle aynıdır; bağımlılık eklememek için elle yazıldı.
- **`aylara_uzaklik(x)`.** İki ayın gürültüsüz eğrisini 2000'er noktayla örnekler. `torch.cdist` her noktanın eğri noktalarına uzaklığını verir; `min(1)` en yakınını alır. Topoloji ölçümünde "boşluk" tanımı uzaklık > 0,25'tir (gürültünün 5 std'si).
- **`AfinBaglasim.__init__`.** Maske `register_buffer` ile saklanır: modelle birlikte `.double()` olur ama eğitilmez. Ağ 2 → 64 → 64 → 4 MLP'dir; çıktı *s* ve *t*'nin ham değerleridir. Son katmanın ağırlığı ve sapması sıfırlanır: başta *s* = *t* = 0, katman birim dönüşümdür (Glow §3.3). `s_olcek` tanh'ın önündeki öğrenilen ölçektir (RealNVP §4.1).
- **`st(sabit)`.** Ağı yalnız maskelenmiş girdiyle çağırır. `chunk(2, -1)` çıktıyı *s* ve *t* olarak ikiye böler. *s* = *a* tanh(·) üsteli sınırlar. Son satır *s* ve *t*'yi (1 − *b*) ile çarpar: sabit boyutlarda dönüşüm kesinlikle birimdir ve log-det'e katkı vermez.
- **`ileri(x)`.** RealNVP denklem (9)'un satırıdır. Log-det `s.sum(-1)`'dir; sabit boyutlarda *s* = 0 olduğu için toplam yalnız değişen boyutları sayar.
- **`ters(y)`.** RealNVP denklem (8): aynı ağ `self.b * y` ile çağrılır (çünkü *b*⊙*y* = *b*⊙*x*), sonra (*y* − *t*)*e*⁻ˢ.
- **`RealNVP`.** 8 katman, maskeler sırayla [1, 0] ve [0, 1]. `f` katmanları sırayla uygular ve log-det'leri toplar (3. adımdaki toplam). `g` katmanların tersini ters sırada uygular; `ara=True` her ara sonucu döndürür (Şekil 7 için). `log_p` değişken değişimi formülünün kendisidir.
- **Bölüm 1.** Elle örnek A'yı hesaplar ve 𝒩(1, 4) yoğunluğuyla karşılaştırır. Monte Carlo satırı: 2 milyon *z* çek, *x* = 2*z* + 1 yap, [0,9; 1,1] aralığına düşen oranı aralık genişliği 0,2'ye böl. Bu, histogramla yoğunluk kestirimidir.
- **Bölüm 2.** Elle örnek B. `tek_baglasim` bağlaşımı açık yazar. `jacobian(tek_baglasim, x0)` tam 2×2 Jacobian'ı autograd ile verir. Ters ve `ln p_X` elle örnekteki adımlardır.
- **Bölüm 3.** Rastgele *n*×*n* matris (*I* eklenmiş; tekil olmasın). `torch.tril` alt üçgen kopyasıdır. Önce üç ısınma çağrısı, sonra 20 tekrarın ortalama süresi. Son sütun üçgen matriste `slogdet` ile köşegen toplamının aynı olduğunu gösterir. Süreler makineye ve yüke bağlıdır; oran *n* ile hızla büyür.
- **Bölüm 4.** 20 000 eğitim, 5000 test örneği. Her adımda 512'lik rastgele batch; kayıp ortalama NLL'dir (3. adımdaki *L*(*θ*)). Adam, öğrenme oranı 10⁻³, 4000 adım.
- **Bölüm 5.** Model float64'e çevrilir; doğrulama yuvarlama hatasından arınır. (a) *g*(*f*(*x*)) = *x* ve *f*(*g*(*z*)) = *z* farkları. (b) 200 test noktasında autograd Jacobian'ının `slogdet`'i ile modelin döndürdüğü log-det farkı. (c) İlk katmanın Jacobian'ı: sağ üst eleman 0, determinant *e*ˢ. (d) Her katmanın log-det'i ayrı ayrı autograd ile hesaplanır; toplamı tam Jacobian'ın log-det'ine eşittir. Eşik üçünde de 10⁻¹⁰'dur.
- **Bölüm 6.** 601×451 ızgarada *p*(*x*); toplam × hücre alanı integrali yaklaşık verir. Sonra 20 000 model örneğinin boşluğa düşme oranı. Son olarak gizilde düz yol: iki uç noktanın *z*'si alınır, aralarına 2001 nokta konur, *g* ile *x*'e taşınır. `esneme` ardışık noktalar arasındaki |*dx*|/|*dz*| oranıdır.
- **Bölüm 7.** *c* = 4, *h* = *w* = 3: 36 boyutlu küçük tensör; tam Jacobian'ı kurmak ucuzdur. Actnorm: bir batch'in kanal ortalaması ve std'siyle *s* = 1/*σ*, *b* = −*μ*/*σ* (veriye bağlı ilklendirme). `jacobian(actnorm, ...)` 36×36'lık Jacobian'ı verir. 1×1 evrişim: QR ile dik (ortogonal) matris (det *Q* = ±1: dönme ya da yansıma; iki durumda da |det *Q*| = 1), sonra küçük bir sapma (eğitimde bir adım sonrası gibi). `scipy.linalg.lu` *W* = *PLU* verir; *s* = diag(*U*), `triu(U, 1)` köşegeni sıfır kısımdır. `einsum("ij,bjhw->bihw")` her pikselde *Wx*ᵢⱼ'dir. Squeeze: `reshape` ve `permute` ile her 2×2 kare kanallara taşınır.
- **Bölüm 8.** MADE maskeleri: girdi derecesi 1..*D*, gizli birim derecesi 1..*D* − 1. *M*₁: gizli birim, derecesi kendisinden küçük ya da eşit girdileri görür. *M*₂: çıktı *d*, derecesi *d*'den küçük gizli birimleri görür. Böylece `μ_d, α_d` yalnız `x_(1:d−1)`'e bağlıdır. `maf_f` tek çağrı, `maf_g` *D* sıralı çağrıdır; `sayac` çağrıları sayar. Döngüdeki `x.clone()` yerinde değişikliğin autograd'ı bozmasını önler.
- **Bölüm 9.** `matrix_exp` ODE'nin kesin akış haritası *e*ᴬ'yı verir. Döngü *K* Euler adımının log-det toplamını hesaplar: her adım aynı matris olduğu için *K*·ln |det(*I* + *A*/*K*)|.
- **Şekiller.** Model float32'ye döner. Birinci şekil dört panel: test verisi, öğrenilen ln *p* (−12 altı kırpılır), modelden örnek, verinin gizildeki görüntüsü. İkinci şekil gizil örnekleri açılarına göre renklendirir ve 0, 2, 4, 6, 8 ters katmandan sonraki konumları çizer.

#### Gerçek çıktı

```
=== 1. 1B değişken değişimi: Z ~ N(0,1), x = g(z) = 2z + 1, f(x) = (x-1)/2 ===
x=1.0: z=0.0000  p_Z(z)=0.398942  |f'(x)|=0.5  p_X(x)=0.199471  N(1,4) yoğunluğu=0.199471
x=3.0: z=1.0000  p_Z(z)=0.241971  |f'(x)|=0.5  p_X(x)=0.120985  N(1,4) yoğunluğu=0.120985
Monte Carlo histogram yoğunluğu x≈1: 0.2003  (formül 0.199471)

=== 2. 2B afin bağlaşım elle örnek: s(x1)=0.5*x1, t(x1)=x1-1, x=(1,2) ===
y = [1.0, 3.297443]
Jacobian = [[1.0, 0.0], [2.648721, 1.648721]]
det J = 1.648721   exp(s) = 1.648721   log|det| = 0.500000
ters: x = [1.0, 2.0]
ln p_Z(y) = -7.774441   ln p_X(x) = -7.274441

=== 3. Maliyet: tam determinant O(n^3) ile üçgen köşegen O(n) (float64, CPU, 4 iş parçacığı) ===
   n   slogdet (ms)   köşegen toplamı (ms)   oran
  256        0.495         0.0598            8   (üçgende iki yol farkı 0.0e+00)
  512        1.046         0.0706           15   (üçgende iki yol farkı 0.0e+00)
 1024        5.177         0.0934           55   (üçgende iki yol farkı 0.0e+00)
 2048       34.159         0.0755          452   (üçgende iki yol farkı 0.0e+00)

=== 4. İki ay verisinde RealNVP eğitimi (8 bağlaşım, gizli 64, Adam 1e-3, batch 512) ===
parametre sayısı: 36912
eğitim öncesi test NLL (nat): 2.4961   (birim akış: N(0,I) altında NLL)
adım     1  eğitim batch NLL 2.4931  test NLL 2.4555
adım   500  eğitim batch NLL 0.4840  test NLL 0.4909
adım  1000  eğitim batch NLL 0.5229  test NLL 0.4263
adım  2000  eğitim batch NLL 0.4063  test NLL 0.3701
adım  3000  eğitim batch NLL 0.2854  test NLL 0.3374
adım  4000  eğitim batch NLL 0.3893  test NLL 0.3306
eğitim süresi: 192.7 s

=== 5. Ters dönüşüm ve log-determinant doğrulaması (float64) ===
max |g(f(x)) - x| = 5.00e-15   (eşik 1e-10)
max |f(g(z)) - z| = 4.24e-14   (eşik 1e-10)
200 noktada max |slogdet(autograd Jacobian) - model log-det| = 8.99e-14   (eşik 1e-10)
1. katmanın Jacobian'ı (maske [1,0]): [[1.0, 0.0], [-0.3203, 1.3257]]
   sağ üst eleman = 0.0e+00 (alt üçgen)  det = 1.325717  exp(s) = 1.325717
katman log-det'leri: [0.282, 0.2806, 0.0983, -0.0758, 0.6784, 0.8326, 0.6713, 1.0208]
toplam = 3.788262   tam Jacobian log-det = 3.788262

=== 6. Öğrenilen yoğunluk: ızgarada integral, örnekler, köprü bölgesi ===
ızgarada integral ∫p dx ≈ 1.0000   (1'e yakın olmalı; kalan kütle ızgara dışında)
eğriye uzaklığı > 0.25 olan örnek oranı: model 0.0032   gerçek veri 0.0000
gizil yol: z_üst = [-0.91, 0.732]  z_alt = [0.257, -0.731]
yolun x'teki görüntüsünde boşlukta (uzaklık > 0.25) kalan nokta oranı: 0.0030
yol boyunca esneme |dx|/|dz|: medyan 1.768  en büyük 217.510
yol üzerindeki en küçük ln p(x): -2.741

=== 7. Glow katmanları: actnorm, tersinir 1x1 evrişim (LU), squeeze ===
actnorm ilklendirme sonrası kanal ortalaması: [0.0, 0.0, 0.0, 0.0]
actnorm ilklendirme sonrası kanal std'si   : [1.0, 1.0, 1.0, 1.0]
actnorm: slogdet(Jacobian 36x36) = -25.028997   h*w*sum ln|s| = -25.028997
rastgele dik matris: ln|det Q| = -2.78e-17
max |P L (U + diag s) - W| = 2.22e-16
ln|det W|: slogdet = 0.409539   sum ln|s| = 0.409539
1x1 evrişim: slogdet(Jacobian 36x36) = 3.685854   h*w*ln|det W| = 3.685854
1x1 evrişim ters hatası: 6.66e-16
squeeze 1x1x4x4 -> şekil (1, 4, 2, 2)   geri hata 0.0
squeeze Jacobian'ı permütasyon: |det| = 1.0

=== 8. Otoregresif afin akış (MAF yönü), D = 6 ===
koşullayıcı çağrısı: yoğunluk (f) 1, örnekleme (g) 6
ters hata: 1.11e-16
Jacobian'ın köşegen üstü en büyük |eleman|: 0.0e+00  (alt üçgen)
slogdet(Jacobian) = -0.075810   -sum alpha = -0.075810

=== 9. Sürekli akışa köprü: dx/dt = A x, K Euler adımı, ln|det| -> tr(A) ===
tr(A) = -0.200000   ln|det exp(A)| = -0.200000
K=    1: K adımın log-det toplamı = 0.371564
K=   10: K adımın log-det toplamı = -0.135920
K=  100: K adımın log-det toplamı = -0.193687
K= 1000: K adımın log-det toplamı = -0.199370

şekiller: 0005_iki_ay_yogunluk.png 0005_katmanlar.png
```

- **1–2:** elle örneklerin bütün sayıları tuttu.
- **3:** `slogdet` süresi *n* 512'den 1024'e çıkınca 4,9 kat, 1024'ten 2048'e çıkınca 6,6 kat arttı. Kuramsal oran 8'dir; küçük *n*'de sabit maliyetler baskındır. Köşegen toplamı neredeyse sabit kaldı. *n* = 2048'de oran 452. Süreler her çalıştırmada değişir; makinedeki yük oranı birkaç kat değiştirebilir.
- **4:** test NLL'si 2,50'den (eğitim öncesi) 0,33 nat'a indi. Eğitim batch NLL'si gürültülüdür; test NLL'si düzenli iner.
- **5:** ters hataları 10⁻¹⁴, log-det farkı 9×10⁻¹⁴: float64 yuvarlama düzeyi; eşik 10⁻¹⁰'un çok altında. İlk katmanın sağ üst elemanı tam 0'dır. Sekiz katmanın log-det toplamı (3,788262) tam Jacobian'ınkine eşittir.
- **6:** ızgara integrali 1,0000: model gerçek bir olasılık yoğunluğudur. Boşluktaki örnek oranı %0,32; gizil yolda esneme en çok 217,5. Topoloji sınırının izidir.
- **7:** actnorm, 1×1 evrişim ve LU formülleri autograd Jacobian'ıyla 6 basamak tuttu. Dik matrisin log-det'i 10⁻¹⁷ (sıfır). Squeeze bir permütasyondur.
- **8:** MAF yoğunluğu 1, örneklemesi 6 çağrı; Jacobian alt üçgen; log-det −Σ *α*.
- **9:** Euler adımlarının log-det toplamı tr(*A*) = −0,2'ye yakınsadı.

![Dört panel: iki ay test verisi, öğrenilen log yoğunluk haritası, akıştan çekilen örnekler ve verinin gizil uzaydaki görüntüsü](gorsel/k5-sek-06.png)

*Şekil 6. Soldan sağa: test verisi; öğrenilen ln *p*(*x*) (sarı yüksek, mor −12 ve altı); modelden 3000 örnek; test verisinin *z* = *f*(*x*) görüntüsü ve 1-2-3 std daireleri. Yoğunluk haritasında iki ay arasında ince açık renkli bir köprü görülür; örneklerde de birkaç nokta oradadır. Gizildeki dağılım yuvarlak ve merkezlidir: *f* veriyi normalleştirmiştir.*

![Gizil Gauss örneklerinin ters bağlaşım katmanlarından geçerek iki ay biçimine dönüşmesi, beş panel](gorsel/k5-sek-07.png)

*Şekil 7. Üretim yönü katman katman. Renk, gizil noktanın açısıdır. Her ters bağlaşım yalnız bir koordinatı değiştirir: iki katmanda dağılım bir eksende kırılır, dört katmanda bükülür, sekiz katmanda iki ay oluşur. Renklerin sürekli kalması dönüşümün sürekli olduğunu gösterir; iki ay arasındaki mavi iz Şekil 5'teki köprüdür.*

### Sık yapılan hatalar

**Hata 1: Yönü ve log-det işaretini karıştırmak.** Belirti: NLL eğitimde eksi sonsuza gider ya da model veriyi dağıtır. Neden: üretim yönünün (*g*) log-det'i yoğunluk yönündeki formüle artı işaretle eklenmiş. Düzeltme: `ln p_X (x) = ln p_Z (f(x)) + ln |det J_f (x)| = ln p_Z (z) − ln |det J_g (z)|`. Hangi kaynağın hangi yönü *f* dediğine bak (UDL ve Rezende üretim yönüne *f* der).

**Hata 2: Ağa maskelenmemiş girdiyi vermek.** Belirti: ters dönüşüm *x*'i geri vermez; log-det autograd Jacobian'ıyla tutmaz. Neden: *s* ve *t* değişen boyutları da görürse Jacobian üçgen olmaz; ters adımda *s*(*y*₁) ile *s*(*x*₁) farklı olur. Düzeltme: ağı yalnız *b*⊙*x* ile çağır ve her yeni katmanı bölüm 5'teki gibi `jacobian` ile test et.

**Hata 3: Ölçek s'yi sınırsız bırakmak.** Belirti: birkaç yüz adımda `inf` ya da `NaN`. Neden: *e*ˢ üsteldir; büyük *s* taşar, log-det terimi hacmi büyütmeyi ödüllendirdiği için *s* büyümeye itilir. Düzeltme: *s* = *a* tanh(·) (RealNVP §4.1), son katmanı sıfır ilklendirme (Glow §3.3), gerekirse gradyan kırpma.

**Hata 4: Ayrık veride dequantization yapmamak.** Belirti: görüntüde NLL durmadan düşer, bit/boyut gerçek dışı küçük çıkar. Neden: sürekli yoğunluk 256 ayrık değerin her birine sonsuz yükseklik verebilir. Düzeltme: *x̃* = *x* + *u*, *u* ∼ *U*(0, *a*) ve NLL'ye −*D* ln *a* düzeltmesi (Glow denklem (2)).

**Hata 5: Uzamsal log-det çarpanını unutmak.** Belirti: Glow'da bit/boyut yanlış; actnorm ve 1×1 evrişim katkısı çok küçük görünür. Neden: actnorm ve 1×1 evrişimin log-det'i *h*·*w* konumun hepsinde tekrar eder. Düzeltme: *h* *w* Σ ln |*s*| ve *h* *w* ln |det *W*| (Glow Tablo 1); bölüm 7'deki gibi küçük bir tensörde autograd ile doğrula.

**Hata 6: float32'de tam ters bekleme.** Belirti: *g*(*f*(*x*)) − *x* 10⁻⁶ düzeyinde çıkar; derin akışta büyür. Neden: her katmanda yuvarlama hatası, `e^(±s)` ile büyütülür. Düzeltme: doğrulamayı float64'te yap (bölüm 5); float32'de hata eşiğini 10⁻⁵–10⁻⁴ civarında seç.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** *Z* ∼ 𝒩(0, 1), üretim yönü *x* = 3*z*. `p_X (0)` kaçtır?

a) 0,3989 (`p_Z (0)`)

b) 0,1330 (`p_Z (0)/3`)

c) 1,1968 (`3 p_Z (0)`)

d) 0,0443 (`p_Z (0)/9`)

**Soru 2.** Bir afin bağlaşımda değişen boyutlar için *s* = (0,2; −0,5; 0,1). Katmanın ln |det *J*| değeri nedir?

a) 0,8 (mutlak değerlerin toplamı)

b) `e^(−0,2) = 0,819`

c) −0,2

d) Hesaplanamaz; *s* ağının Jacobian'ı gerekir

**Soru 3.** Afin bağlaşımın tersini hesaplamak için *s* ve *t* ağları neden tersinir olmak zorunda değildir?

a) Çünkü *s* ve *t* eğitimde sabit tutulur

b) Çünkü tersi yaklaşık olarak gradyan inişiyle bulunur

c) Çünkü tanh zaten tersinirdir

d) Çünkü `y_(1:d) = x_(1:d)`; aynı ağlar ters adımda aynı girdiyle yeniden çağrılır

**Soru 4.** *D* = 3072 boyutlu veride yoğunluğu hızlı ölçmek ama seyrek örneklemek istiyorsun. Hangisi uygundur?

a) MAF: yoğunluk tek geçiş, örnekleme *D* sıralı geçiş

b) IAF: yoğunluk tek geçiş, örnekleme *D* sıralı geçiş

c) MAF: yoğunluk *D* sıralı geçiş, örnekleme tek geçiş

d) Fark yoktur; ikisi de her iki yönde tek geçiştir

**Soru 5.** Glow'da 32×32×*c* tensöre tersinir 1×1 evrişim uygulanıyor; ln |det *W*| = 0,1. Katmanın log-det'i kaçtır?

a) 0,1

b) 3,2

c) 102,4

d) 0,1·*c*

### Kendin yap

1. **Kaynağa bakmadan türet.** *z* ∼ *U*[0, 1], *x* = *z*² (UDL Problem 16.1). `p_X (x)`'i bul ve integralinin 1 olduğunu göster. Sonra 1 milyon örnekle histogram çizip karşılaştır. **Cevap:** Normalleştirme yönü *f*(*x*) = √*x*, *x* ∈ (0, 1]. *f*′(*x*) = 1/2√*x*. `p_Z = 1` olduğundan `p_X (x) = 1·1/2√x`. İntegral: ∫₀¹(1/2√*x*)*dx* = [√*x*]₀¹ = 1. Yoğunluk *x* → 0'da sonsuza gider ama integrali sonludur: *z*² sıfır yakınını sıkıştırır, kütle orada yığılır. Histogram ilk kutuda en yüksektir.
2. **Bozup ölç.** Koddaki her bağlaşımın önüne 2B bir actnorm ekle (*s*, *b* ∈ ℝ², log-det Σ ln |*s*|) ve ilk batch'le veriye göre ilklendir. Bölüm 5'teki Jacobian testini yeniden çalıştır. Sonra `st` içindeki `self.b * x` maskesini kaldır (ağa tam *x* ver) ve testin nasıl bozulduğunu ölç. **Cevap:** Actnorm ile log-det toplamına Σₖ ln |*s*ₖ| eklenir; doğru eklenirse autograd farkı yine 10⁻¹³ düzeyinde kalır. Maske kaldırılınca: (1) ters dönüşüm hatası büyür, çünkü ters adımda ağ *y*'nin değişmiş boyutunu görür ve farklı *s*, *t* üretir; (2) `jacobian` testinde sağ üst eleman sıfırdan farklı çıkar ve model log-det'i autograd'dan sapar. Eğitim NLL'si yine düşebilir; ama düşen sayı artık gerçek bir log-olabilirlik değildir. Bu yüzden her yeni katmanı Jacobian ile test et.
3. **Medium yazısı.** Başlık: "Kütle korunur: normalizing flow'u bir determinantla anlamak". Üç şekil fikri: (1) Şekil 1 gibi gerilen aralık ve düşen yükseklik, (2) dolu ve üçgen Jacobian'ın yan yana ızgarası ve *n* = 2048'de süre oranı, (3) Şekil 7'deki katman katman dönüşüm ve iki ay arasındaki köprüyle topoloji sınırı. **Taslak:** Giriş: GAN yoğunluk vermez, VAE sınır verir; akış tam verir. Bölüm 1: 1B formül ve kütle yorumu, elle örnek A. Bölüm 2: Jacobian determinantı ve neden *O*(*n*³). Bölüm 3: afin bağlaşımın üç satırlık ileri, ters ve log-det'i; elle örnek B. Bölüm 4: iki ay deneyi, autograd doğrulaması (10⁻¹³). Bölüm 5: sınırlar ve difüzyona köprü (det → tr).

## Cevaplar

### Konu 1: Üretken modelleri değerlendirme ölçütleri

#### Önce hatırla

**Soru 1.** Taban değişimi kuralı: log₂ *a* = ln *a*/ln 2. Bu yüzden bit cinsinden değer, nat cinsinden değerin ln 2 ≈ 0,693'e bölümüdür. KL sapması KL(*p*‖ *q*) = Σ *p* ln(*p*/*q*)'dır. Jensen eşitsizliğiyle −KL = Σ *p* ln(*q*/*p*) ≤ ln Σ *q* ≤ 0 olur. Bu derste iki sonucu da kullanacağız: bit/boyut formülünde ve Inception Score'un alt sınırında.

**Soru 2.** Ortalama negatif log-olabilirlik `−(1/N) Σ_n ln p_θ (x_n)`, ampirik dağılım *p̂* ile çapraz entropidir: `H(p̂, p_θ) = H(p̂) + KL(p̂‖ p_θ)`. *H*(*p̂*) *θ*'ya bağlı değildir. Öyleyse MLE `KL(p̂‖ p_θ)`'yı küçültür. Test kümesinde aynı nicelik, modelin ölçütü olur.

**Soru 3.** Kesinlik: "pozitif" dediklerimin ne kadarı gerçekten pozitif? *TP*/(*TP* + *FP*). Duyarlılık: gerçek pozitiflerin ne kadarını yakaladım? *TP*/(*TP* + *FN*). Bu derste aynı iki soruyu dağılımlar için soracağız: üretilen örneklerin ne kadarı gerçekçi, gerçek verinin ne kadarı üretilebiliyor?

#### Kendini sına

**Soru 1: b)** Doğru: bpd = NLL/(*D* ln 2) = 6000/(3072·ln 2) ≈ 6000/2129,4 ≈ 2,82. İlk seçenek bit'e çevirmeyi unutur (nat/boyut verir). 8, hiçbir şey öğrenmemiş düzgün modelin değeridir.

**Soru 2: d)** Doğru: IS = exp(*H*(*y*) − *H*(*y*|*x*)). *H*(*y*|*x*) ≥ 0 ve *H*(*y*) ≤ ln 10 olduğundan IS ≤ 10; KL ≥ 0 olduğundan IS ≥ 1. En büyük değer *H*(*y*|*x*) = 0 ve *H*(*y*) = ln 10 iken çıkar. ln 10 üstel alınmadan önceki sınırdır.

**Soru 3: a)** Doğru: 1B'de (*μ*₁ − *μ*₂)² + (*σ*₁ − *σ*₂)² = 4 + 4 = 8. Genel formülden: 4 + 9 + 1 − 2√(9·1) = 4 + 10 − 6 = 8. 14, `−2(Σ_1 Σ_2)^(1/2)` terimini unutur. 12, standart sapma farkının karesi yerine varyans farkını alır: 4 + (9 − 1). 6, ortalama farkının karesini almaz: 2 + 4.

**Soru 4: c)** Doğru: ‖*μ*₁ − *μ*₂‖² + trΣ/*N* + trΣ/*N* = 0 + 0,2 + 0,2 = 0,4. İki kestirim ayrı ayrı gürültülüdür; farklarının karesi ortalamada sıfır değildir. Bu, FID'in yukarı yanlılığının kesin hesaplanabilen kısmıdır.

**Soru 5: b)** Doğru: her üretilen örnek gerçek yüzeyin içindedir → kesinlik yüksek. Gerçek 5-9 rakamları üretilen yüzeyin dışında kalır → geri çağırma yaklaşık yarı. Kodun 7. bölümü bu deseni ölçer. FID bu durumda yalnız "kötü" der, nedenini söylemez.

### Konu 2: VAE: ELBO türetmesi

#### Önce hatırla

**Soru 1.** ln içbükeydir (concave). Bu yüzden her rastgele *Y* > 0 için 𝔼[ln *Y*] ≤ ln 𝔼[*Y*]. Eşitlik yalnız *Y* sabitse olur. KL için *Y* = *p*(*z*)/*q*(*z*), *z* ∼ *q* al: −KL(*q*‖*p*) = 𝔼*q*[ln(*p*/*q*)] ≤ ln 𝔼*q*[*p*/*q*] = ln∫*q*>0*p* *dz* ≤ ln 1 = 0. Bu derste aynı adımı *p*(*x*, *z*)/*q*(*z*) oranına uygulayacağız.

**Soru 2.** Genel 1B formül: KL(𝒩(*m*1, *v*1)‖𝒩(*m*2, *v*2)) = 1/2[*v*1/*v*2 + (*m*1 − *m*2)2/*v*2 − 1 + ln(*v*2/*v*1)]. *m*₂ = 0, *v*₂ = 1 koy: (1/2)(*s*² + *m*² − 1 − ln *s*²). Sayılar: (1/2)(0,25 + 0,25 − 1 + 1,386294) = 1/2·0,886294 = 0,443147. Bu değer elle örnekte yeniden çıkacak.

**Soru 3.** E adımı her nokta için sorumluluğu hesaplar: *r*ₙₖ = *p*(*z*ₙ = *k* | *x*ₙ; *θ*ₜ). Bu, gizil değişkenin *tam sonsalıdır*. Karışımda sonsal kapalı biçimdedir: bileşen sayısı kadar terimli bir toplam. M adımı bu ağırlıklarla "tam gözlenmiş veri" olabilirliğini en büyük yapar; ağırlıklı ortalama ve kovaryans kapalı biçimde çıkar. Bu derste EM'i ELBO'nun özel durumu olarak göreceğiz. VAE'de sonsal kapalı biçimde çıkmaz; EM bu yüzden doğrudan uygulanamaz.

#### Kendini sına

**Soru 1: c)** Doğru: boşluk, yaklaşık sonsaldan gerçek sonsala KL'dir (AEVB (1); Bölüm 5). Önsele olan KL, ELBO'nun içindeki bir terimdir. Ters yönlü KL ELBO'dan çıkmaz; 𝔼*q* yerine 𝔼*p* gerektirirdi. Entropi, ELBO'nun enerji biçimindeki bir terimdir.

**Soru 2: a)** Doğru: `ln p_θ (x)` yalnız *θ*'ya bağlıdır. Toplam ℒ + KL sabit kaldığından ELBO'daki her artış KL'den aynı miktarda düşer (Bölüm 7). ln *p*'yi yalnız *θ* değiştirir.

**Soru 3: d)** Doğru: Var(*r*)/(2*K*) = 0,8/400 = 0,002 nat (Bölüm 10, delta yöntemi). 0,004, 2'ye bölmeyi unutmaktır. Karekök, kestiricinin standart sapmasının mertebesidir; sınırın yanlılığı değildir. 0,8, varyansın kendisidir.

**Soru 4: b)** Doğru: *D* = 32·32·3 = 3072; nat'tan bite ln 2'ye bölünür. −ℒ ≥ −ln *p* olduğundan ELBO'dan gelen bit/boyut gerçek değerin üst sınırıdır (Bölüm 11). 1024 kanal sayısını atlar; 0,651 nat/boyuttur, bit değildir.

**Soru 5: c)** Doğru: sonsal 𝒩(0,4*x* − 0,4; 0,2) bir Gauss'tur; yaklaşıklık boşluğu sıfırdır. Sapmasız doğru bu ortalamayı her *x*'te veremez. Kalan 0,330 nat amortizasyon boşluğudur (Bölüm 9, kod 5. bölüm). *s*² = 0,2 doğru öğrenilir ama ortalama yanlış kalır.

### Konu 3: Yeniden parametreleme ve VAE eğitimi

#### Önce hatırla

**Soru 1.** `ln p_θ (x)`, *ϕ*'ye bağlı değildir. Bu yüzden ELBO'yu *ϕ*'ye göre artırmak, aynı miktarda KL boşluğunu kapatır. Yaklaşık sonsal gerçek sonsala yaklaşır. *θ*'ya göre artırmak ise olabilirliği de artırabilir.

**Soru 2.** ELBO = 𝔼*q*ϕ(*z*|*x*)[ln *p*θ(*x*|*z*)] − KL(*q*ϕ(*z*|*x*) ‖ *p*(*z*)). İlk terim, kod çözücü sinir ağı olduğu için kapalı biçimde hesaplanmaz; örnekleme ister. İkinci terim iki Gauss arasında kapalı biçimdedir (bu derste türetilir).

**Soru 3.** −KL(*q*‖*p*) = 𝔼*q*[ln(*p*/*q*)] ≤ ln 𝔼*q*[*p*/*q*] = ln 1 = 0 (Jensen, ln içbükey). Eşitlik yalnız *p* = *q* (hemen her yerde) olunca sağlanır. Bu derste "KL sıfıra indi" gözlemi sonsal çöküşünün belirtisidir.

#### Kendini sına

**Soru 1: b)** Doğru: skorun ortalaması sıfır olduğu için *c*· skor terimi ortalamayı değiştirmez. Varyansa tam ek *c*²/*σ*² + 2*c*(*μ*² + 3*σ*²)/*σ*²'dir; |*c*| büyükken ilk terim baskındır. Küçük negatif *c* varyansı azaltabilir. "Sabitin türevi sıfır" yeniden parametreleme için doğrudur; REINFORCE türev kullanmaz, değer kullanır.

**Soru 2: d)** Doğru: *σ*² = 1 için *σ*² − 1 − ln *σ*² = 0. Kalan (1/2)(0² + 2²) = 2. 4, 1/2 çarpanının unutulduğu cevaptır; 0 ise yalnız varyansa bakan cevaptır.

**Soru 3: a)** Doğru: −ℒ = SSE/(2σ*x*2) + KL + sabit. 2*σ*ₓ² ile çarpınca SSE + 2*σ*ₓ² KL, yani *β* = 0,1. 10 ve 20 ters oranlardır (KL yerine SSE'yi ağırlıklandıran yazım).

**Soru 4: c)** Doğru: bir boyutun KL'si sıfırsa *μ*ⱼ = 0, *σ*ⱼ = 1'dir; boyut her girdide önselin aynısıdır. Bu kısmi sonsal çöküşüdür. KL hiçbir zaman negatif olmadığı için küçük KL işaret hatası göstermez. *β* büyüdükçe çöken boyut sayısı artar.

**Soru 5: b)** Doğru: ileri değer *z*ₑ + *e*ₖ − *z*ₑ = *e*ₖ. `detach` içindeki kısmın türevi sıfır sayılır; `∂z_q/∂z_e = I`. Bu düz geçirgen gradyandır. Kod kitabı bu satırla değil, ayrı kod kitabı kaybıyla güncellenir; uzaklık cezası taahhüt kaybıdır.

### Konu 4: GAN: min-max amaç ve optimal ayırıcı

#### Önce hatırla

**Soru 1.** Gibbs eşitsizliği: −KL(*p*‖*q*) = *E*ₚ[ln(*q*/*p*)] ≤ ln *E*ₚ[*q*/*p*] = ln Σₓ *q*(*x*) ≤ ln 1 = 0. Adım Jensen eşitsizliğidir (ln içbükey). Eşitlik yalnız *q*/*p* sabitse olur; iki dağılım da 1'e toplandığı için bu *p* = *q* demektir. Bu derste JS sapmasının sıfır olma koşulu buradan gelir.

**Soru 2.** Rastgelelik *ε*'a taşınır; *z*, *ε*'un parametrelere bağlı belirlenimci (deterministic) bir fonksiyonudur. Böylece `∇_ϕ E_ε[f(z)] = E_ε[∇_ϕ f(μ + σ⊙ε)]` olur. GAN'ın üreteci aynı fikri kullanır: *x* = *G*(*z*) belirlenimcidir; ayırıcının gradyanı *x*'ten *G*'nin parametrelerine zincir kuralıyla akar.

**Soru 3.** Zayıf dualite: her olurlu ikincil nokta, birincil amacın bir alt sınırını verir (Lagrange fonksiyonu birincil olurlu noktada amacın altında kalır). Doğrusal programda birincil olurlu ve sınırlıysa güçlü dualite geçerlidir: iki değer eşittir. Bu derste Wasserstein-1 uzaklığının ikincil biçimi (Kantorovich-Rubinstein) buradan çıkar.

#### Kendini sına

**Soru 1: b)** Doğru: *D*⋆ = 0,2/(0,2 + 0,6) = 0,25. 0,75, `p_G`'nin payıdır (1 − *D*⋆). 0,33, oran 0,2/0,6'dır; payda yanlış. 0,5 yalnız iki yoğunluk eşitse doğrudur.

**Soru 2: d)** Doğru: destekler ayrıksa JS = ln 2 ve *C*(*G*) = 2 ln 2 − ln 4 = 0. −ln 4 en iyi durumdur (`p_G = p_(veri)`). ln 2 JS'nin kendisidir, *V* değil. Boşluğun büyüklüğü JS'ye hiç girmez; *W*₁ girerdi.

**Soru 3: a)** Doğru: ∂ₐ ln(1 − *D*) = −*D*, ∂ₐ(−ln *D*) = −(1 − *D*). *σ*′(*a*) = *D*(1 − *D*) = 0,0196, sigmoidin kendi türevidir; kayıp bunu sadeleştirir. 1/(1 − *D*) ve 1/*D*, *D*'ye göre türevlerdir, logite göre değil.

**Soru 4: c)** Doğru: `R_1 = (γ/2)E_(p_(veri))‖∇_x f‖^2`. Dengede logit sabit olduğu için ceza sıfırdır ve çözümü kaydırmaz. Ara noktada 1'e çekmek WGAN-GP'dir. Ağırlık kırpma ilk WGAN'ın yöntemidir. Sahte örnekte ceza R1'in tanımı değildir.

**Soru 5: b)** Doğru: CDF'ler *F*ₚ = (0,6; 1; 1), `F_q = (0; 0,4; 1)`; fark toplamı 0,6 + 0,6 + 0 = 1,2. Taşıma: 0'daki 0,6 kütle 2'ye gider (iş 1,2); 1'deki kütle yerinde kalır. Bu örnekte destekler kısmen örtüşür; JS ise ln 2 değil, 0,6 ln 2 ≈ 0,416 olur. 0,6 mesafeyi unutur; 2,0 bütün kütleyi taşır.

### Konu 5: Normalizing flow: değişken değişimi

#### Önce hatırla

**Soru 1.** Nat'ı bite çevirmek için ln 2'ye böl: 600/ln 2 = 600/0,6931 = 865,6 bit. Boyuta böl: 865,6/784 = 1,104 bit/boyut. Bu ölçüt tam ln *p*(*x*) ister. Bu dersin modeli onu verir.

**Soru 2.** `p_θ (x) = ∫ p_θ (x|z)p(z) dz` integrali hesaplanamaz. ELBO bir alt sınırdır: `ln p_θ (x) = ELBO + KL(q_ϕ (z|x)‖ p_θ (z|x))`. Fark, yaklaşık sonsal ile gerçek sonsal arasındaki KL'dir. Normalizing flow bu boşluğu kapatır: gizil değişken veriden tam ve tek olarak hesaplanır.

**Soru 3.** Hayır. GAN örtük (implicit) modeldir: örnek üretir ama yoğunluk vermez. Üreteç genelde boyut düşürür ve tersinir değildir. Yeni bir örneğin olasılığını ölçmek için bu derste tersinir bir ağ kuracağız.

#### Kendini sına

**Soru 1: b)** Doğru: *f*(*x*) = *x*/3, |*f*′(*x*)| = 1/3. `p_X (0) = p_Z (0)·1/3 = 0,3989/3 = 0,1330`. Gerilen dağılımın yoğunluğu düşer. 3 ile çarpmak yönü ters kullanmaktır; 9'a bölmek 1B'de kare almak gibi gereksiz bir üs ekler.

**Soru 2: c)** Doğru: log-det köşegendeki `e^(s_j)`'lerin logaritmalarının toplamıdır: 0,2 − 0,5 + 0,1 = −0,2. `e^(−0,2)` determinantın kendisidir, logaritması değil. *s* ağının türevi yalnız sol alt bloktadır ve determinanta girmez.

**Soru 3: d)** Doğru: sabit parça aynen geçtiği için ters adımda `s(y_(1:d)) = s(x_(1:d))` ve `t(y_(1:d)) = t(x_(1:d))` doğrudan hesaplanır. Sonra yalnız *x*₂ = (*y*₂ − *t*)*e*⁻ˢ çözülür. Ağ çağrılır, ters çevrilmez. Ters kapalı biçimdir; yaklaşık bir arama yoktur.

**Soru 4: a)** Doğru: MAF yoğunluk yönünde tanımlıdır; bütün *x* bilindiği için koşullayıcılar tek maskeli geçişte hesaplanır. Örneklemede `x_d` için `x_(1:d−1)` gerekir: *D* adım. IAF tam tersidir. İki yönde de tek geçiş bağlaşım katmanının özelliğidir.

**Soru 5: c)** Doğru: Jacobian, her piksel için bir *W* bloğu olan blok köşegen matristir. *h*·*w* = 1024 blok vardır: 1024·0,1 = 102,4 (Glow denklem (9)). ln |det *W*| zaten bütün *c* kanalı kapsar; ayrıca *c* ile çarpılmaz.

## Ders özeti

- Bit/boyut = −ln *p*(*x*)/(*D* ln 2); MNIST'te *D* ln 2 = 543,4274 olur ve −ln *p* = 2000 nat için bpd = 3,6803'tür. [0, 1] ölçeğinde *D* ln 256 = 4347,4191 düzeltmesi unutulursa bpd negatif çıkar. İki görüntülü örnekte IS = *e*0,462607 = 1,5882'dir. FID yanlıdır: aynı dağılımda *N* = 250'deki değer *N* = 10 000'dekinin yaklaşık 30 katıdır.
- Doğrusal Gauss modelde (*w* = 2, *b* = 0, σ² = 1, *x* = 1) sonsal 𝒩(0,4; 0,2)'dir, 1/*v* = 5'tir ve marjinal 𝒩(1; 0, 5) çıkar. ELBO, ln *p*'den KL boşluğu kadar küçüktür. IWAE'de *K* = 10 iken *q* önsel olduğunda boşluk 0,046 nat'tır.
- Yeniden parametreleme z = μ + σε biçimindedir; *f*(*z*) = *z*², μ = 1, σ = 0,5 için gerçek gradyanlar 2 ve 1'dir. İki örnekte yeniden parametreleme μ gradyanı için ortalama 1,7, REINFORCE ise 0,822 verir. Kodlayıcı ln σ² çıkarır ve KL'nin boyut başına terimi ½(μ² + *e**s* − 1 − *s*)'dir; ilk boyutta 0,596574 çıkar.
- Optimal ayırıcı *D*⋆ = *p*veri/(*p*veri + *p**G*) olur ve *V* = 2 JS − ln 4 eşitliğini verir. Elle örnekte *D*⋆ = 0,2/(0,2 + 0,6) = 0,25 ve *V*(*D*⋆, *G*) = −0,943349'dur. Doymuş kayıpta ayırıcı emin olunca gradyan oranı 5×10⁻⁴'e iner; doymayan kayıp bunu gidermek için kullanılır.
- Değişken değişimi *p**X*(*x*) = *p**Z*(*f*(*x*))|*f*′(*x*)| biçimindedir; *X* = 2*Z* + 1 için *p**X*(1) = 0,199471 ve *p**X*(3) = 0,120985 çıkar. Afin bağlaşımda Jacobian üçgendir; *s* = 0,5 için det *J* = *e*0,5 = 1,648721 ve log-det = *s*'tir.

## Gezinme

- Önceki ders: yok
- Sonraki ders: Derin Öğrenme 6.2 — Difüzyon: DDPM (yakında)
- Aşama dizini: [Derin Öğrenme 6 — Üretken modeller ve 3B görü: dizin](https://rose-omer.github.io/ml-yol-haritasi/asama-6/index.html)
- Kod (depo): [https://github.com/rose-omer/ml-yol-haritasi](https://github.com/rose-omer/ml-yol-haritasi)

## Kaynaklar

Kaynak 1: [Prince — Understanding Deep Learning (2023)](https://udlbook.github.io/udlbook/) — Konu 1: . §14.1-14.2 üretken modellerin görevleri ve Şekil 14.3; §14.3 "Quantifying performance": test olabilirliği, Inception Score (Denklem 14.2-14.3), FID, kesinlik/geri çağırma (Şekil 14.5); §14 Notlar (Pool-3 katmanı); §16.5.2 nicemleme bozma; Ek C.5.3 Fréchet uzaklığı (Denklem C.36); Ek C.5.4 iki normal dağılım arasındaki uzaklıklar (Denklem C.37-C.38). Konu 2: , Bölüm 17. §17.1-17.2, (17.1)-(17.7) gizil değişkenli model (s. 327-329); §17.3, (17.8)-(17.16) Jensen ve ELBO (s. 331-333), Şekil 17.6; §17.4, (17.17) sıkılık, (17.18) yeniden kurma − KL (s. 334-335); §17.5, (17.19)-(17.20) varyasyonel yaklaşım (s. 336); §17.6, (17.21)-(17.24) (s. 336-337); §17.8.1, (17.26)-(17.28) önem örneklemesi (s. 340); bölüm notları: EM ve IWAE (s. 347). Dikkat: UDL'de *θ* ve *ϕ*'nin rolleri bu dersin tersidir. Konu 3: Bölüm 17: §17.6 VAE ve denklem 17.23 (tek örnekli ELBO), 17.24 (Gauss KL); §17.7 yeniden parametreleme, denklem 17.25, Şekil 17.11; §17.8.2 örnekleme kalitesi; §17.8.3 yeniden sentez ve küresel ara değerleme; §17.8.4 β-VAE, denklem 17.30; bölüm notları: sonsal çöküşü, KL ısınması, bulanık yeniden kurmalar, ayrık gizil; Problem 17.5 (REINFORCE, denklem 17.34) ve 17.6. Konu 4: , Bölüm 15. §15.1.1 denklem 15.2-15.5 (kayıplar, s. 278); §15.1.4 (eğitim zorlukları, mod düşürme ve mod çöküşü, s. 280-281); §15.2.1 denklem 15.6-15.9 (optimal ayırıcı ve JS, kalite/kapsama, s. 282-283); §15.2.2 (kaybolan gradyan, Şekil 15.6-15.7, s. 283-284); §15.2.3-15.2.6 denklem 15.10-15.17 (Wasserstein, ayrık LP ve ikincili, sürekli biçim, WGAN kaybı ve Lipschitz kısıtı, s. 284-286); Bölüm 15 notları (WGAN-GP, spektral normalizasyon, mod çöküşü, s. 300-301); Ek C.5.2 (Jensen-Shannon sapması, s. 461). Konu 5: Böl. 16: §16.1 1B (denklem 16.1–16.2); §16.2 genel durum (16.3–16.8); §16.3.1 doğrusal akış ve LU (16.9); §16.3.3 bağlaşım (16.13–16.14); §16.3.4–16.3.5 otoregresif ve ters otoregresif akış (16.15–16.17); §16.3.7 Hutchinson (16.22–16.24); §16.4 çok ölçekli akış; §16.5.2 Glow; bölüm notları (evrensellik, sonsuz küçük akışlar).

Kaynak 2: [Heusel ve ark. — GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium (2017)](https://arxiv.org/abs/1706.08500) — Konu 1: . "Experiments / Performance Measure" (s. 5-6): FID tanımı, Gauss varsayımının gerekçesi, Denklem (6); Ek A1: FID, Denklem (7), CelebA'da 50 bin örnek; IS ile karşılaştırma, Denklem (8)-(9). Konu 4: . §2 denklem 1 (TTUR) ve varsayım (A2) *a*(*n*) = *o*(*b*(*n*)), Teorem 1 (Borkar) (s. 3); öğrenme oranı yorumu (s. 4); Şekil 1 (s. 2).

Kaynak 3: [Salimans ve ark. — Improved Techniques for Training GANs (2016)](https://arxiv.org/abs/1606.03498) — Konu 1: . §4 "Assessment of image quality": insan değerlendirmesi ve Inception Score tanımı, 50 bin örnek önerisi (s. 4-5); §6.2: MTurk sonuçları ve IS'in doğrudan eniyilenmesinin çekişmeli örnek üretmesi. Konu 4: . §3.2: çöküşün mekanizması ve mini-batch ayrımı (s. 3).

Kaynak 4: [Kynkäänniemi ve ark. — Improved Precision and Recall Metric for Assessing Generative Models (2019)](https://arxiv.org/abs/1904.06991) — Konu 1: . §2: *k*-NN yüzey kestirimi, Denklem (1)-(2), VGG-16 öznitelikleri, *k* = 3 ve |Φ| = 50 000 seçimi; gerçekçilik skoru, Denklem (3); Ek A: Algoritma 1.

Kaynak 5: [Kingma ve Dhariwal — Glow (2018)](https://arxiv.org/abs/1807.03039) — Konu 1: . §2: ayrık ve sürekli veri için amaç, Denklem (1)-(2), *u* ∼ *U*(0, *a*) ve *c* = −*M* ln *a*. Konu 2: . §2, denklem (1)-(2): ayrık ve kuantalaması çözülmüş veride amaç, *c* = −*M* ln *a*; Tablo 2-3 bit/boyut. Konu 5: §2 dequantization ve log-det toplamı (denklem 1–8); §3 Şekil 2 ve Tablo 1; §3.1 actnorm; §3.2 1×1 evrişim ve LU (denklem 9–11); §3.3 sıfır ilklendirme ve kanal bölme.

Kaynak 6: [Dinh ve ark. — Density Estimation Using Real NVP (2017)](https://arxiv.org/abs/1605.08803) — Konu 1: . §4.1: titreştirme (jittering), logit dönüşümü ve bpd hesabında dönüşümün hesaba katılması; Tablo 1 bpd sonuçları. Konu 5: §3.1 değişken değişimi (denklem 2–3); §3.2–3.3 afin bağlaşım, Jacobian ve ters (denklem 4–8); §3.4 maske (denklem 9, Şekil 3); §3.5 bileşke (denklem 10–12); §3.6 çok ölçekli mimari (denklem 13–16); §3.7 batch normalizasyonu ve log-det'i (denklem 17–18); §4.1 tanh ölçekli *s*.

Kaynak 7: [Kingma, Welling — Auto-Encoding Variational Bayes (AEVB)](https://arxiv.org/abs/1312.6114) — Konu 2: . §2.1 problem tanımı, hesaplanamazlık ve tanıma modeli (s. 2-3), Şekil 1; §2.2 denklem (1) ln *p* = KL + ℒ, (2) ELBO tanımı, (3) yeniden kurma − önsel KL'si (s. 3); Ek B Gauss KL'si. Konu 3: §2.2: ELBO, denklem (1)–(3) ve naif (skor fonksiyonu) gradyan kestiricisi; §2.3: SGVB kestiricileri, denklem (4)–(8), Algoritma 1 (*M* = 100, örnek sayısı *L* = 1; bu derste *S*); §2.4: yeniden parametreleme hilesi ve üç dağılım ailesi; §3: VAE örneği, denklem (9)–(10); Ek B: Gauss KL'nin kapalı biçimi; Ek C.1: Bernoulli MLP, denklem (11); Ek C.2: Gauss MLP ve ln *σ*² çıkışı, denklem (12).

Kaynak 8: [Luo — Understanding Diffusion Models: A Unified Perspective (LUO)](https://arxiv.org/abs/2208.11970) — Konu 2: . Denklem (1)-(8) Jensen türetmesi, (9)-(16) KL türetmesi (s. 2-3); (17)-(19) yeniden kurma ve önsel eşleme terimleri (s. 4).

Kaynak 9: [Murphy — Probabilistic Machine Learning: An Introduction (PML1)](https://probml.github.io/pml-book/book1.html) — Konu 2: . §3.3 doğrusal Gauss sistemleri, (3.33)-(3.38) Gauss için Bayes kuralı (s. 86-87); §8.7.2 EM, (8.146)-(8.150) alt sınır ve ELBO (s. 312-314).

Kaynak 10: [Ho, Jain, Abbeel — DDPM](https://arxiv.org/abs/2006.11239) — Konu 2: , Tablo 1 (NLL, bit/boyut, sınır olarak) ve [Dinh, Sohl-Dickstein, Bengio — RealNVP](https://arxiv.org/abs/1605.08803), Tablo 1: bit/boyut raporlama örnekleri.

Kaynak 11:  — Konu 2: Burda, Grosse, Salakhutdinov — Importance Weighted Autoencoders (ICLR 2016). Bu aşamada indirilmedi; yalnız adla anılır. Önerme 1-3 ve asimptotik boşluk bu derste bağımsız olarak ispatlandı ve kodla doğrulandı.

Kaynak 12:  — Konu 2: Ön koşul dersleri: [Aşama 1, Ders 0006](../../asama-1/lessons/0006-bilgi-kurami-entropi-kl.html) (Jensen, KL, Gauss KL'si), [Aşama 1, Ders 0008](../../asama-1/lessons/0008-bayes-cikarimi-yaklasik-cikarim.html) (ELBO'nun genel türetmesi, CAVI), [Aşama 2, Ders 0021](../../asama-2/lessons/0021-kumeleme-kmeans-gmm-em.html) (EM).

Kaynak 13:  — Konu 3: Yalnız adla anılan (bu aşamada indirilmedi, sayfa ve denklem numarası verilmez): van den Oord ve ark., Neural Discrete Representation Learning (VQ-VAE, 2017); Higgins ve ark., β-VAE (2017); Bowman ve ark. (2015), KL ısınması.

Kaynak 14: [Goodfellow ve ark. — Generative Adversarial Nets (2014)](https://arxiv.org/abs/1406.2661) — Konu 4: . Denklem 1 (min-max amaç, s. 3); §3 son paragraf (doymuş kayıp ve ln *D*(*G*(*z*))'yi artırma önerisi, s. 3); Algoritma 1 (s. 4); Önerme 1, denklem 2-3 (optimal ayırıcı, s. 4); denklem 4 (*C*(*G*), s. 4); Teorem 1, denklem 5-6 (−ln 4 + 2 JSD, s. 5); Önerme 2 (yakınsama, s. 5).

Kaynak 15: [Rombach ve ark. — High-Resolution Image Synthesis with Latent Diffusion Models (2022)](https://arxiv.org/abs/2112.10752) — Konu 4: . §3.1 (algısal ve yama tabanlı çekişmeli kayıp, s. 3); Ek G (otokodlayıcı amacı, s. 29).

Kaynak 16: [Sauer ve ark. — Adversarial Diffusion Distillation (2023)](https://arxiv.org/abs/2311.17042) — Konu 4: . §3.2 denklem 2-3 (hinge kaybı ve *γR*₁, s. 4-5).

Kaynak 17:  — Konu 4: Adla anılan, bu derste sayfa numarası verilmeyen kaynaklar: Arjovsky, Chintala, Bottou — Wasserstein GAN (2017); Gulrajani ve ark. — Improved Training of Wasserstein GANs (2017, WGAN-GP); Mescheder, Geiger, Nowozin — Which Training Methods for GANs do actually Converge? (2018, R1).

Kaynak 18: [Variational Inference with Normalizing Flows (Rezende, Mohamed, 2015)](https://arxiv.org/abs/1505.05770) — Konu 5: §3.1 sonlu akış (denklem 5–7); §3.2 sonsuz küçük akış; §4 *O*(*LD*³) maliyet notu; §4.1 düzlemsel akış (denklem 10–12).

Kaynak 19: [Flow Matching Guide and Code (Lipman ve ark., 2024)](https://arxiv.org/abs/2412.06264) — Konu 5: §3.6 anlık değişken değişimi (denklem 3.30–3.32).

Kaynak 20: [Mathematics for Machine Learning (Deisenroth, Faisal, Ong)](https://mml-book.com) — Konu 5: §6.7.2 değişken değişimi (denklem 6.133–6.143), Teorem 6.16 (denklem 6.144).

Takıldığın adımı yorumlara yaz; ders numarasını ve adımı belirt.
