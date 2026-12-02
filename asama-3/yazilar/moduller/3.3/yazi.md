# Derin Öğrenme 3.3 — Optimizasyon: SGD, momentum, Adam, AdamW ve öğrenme oranı çizelgeleri

Derin Öğrenme Türkçe · Aşama 3 · Ders 3.3 · Okuma süresi: yaklaşık 136 dk

**Bu dersin sonunda:**

- Gradyan inişini Taylor açılımından türetir, ikinci dereceden yüzeyde yakınsama koşulunu *η* < 2/*λ*ₘₐₓ olarak ispatlar ve zikzağın nedenini açıklarsın.
- Mini-batch gradyanının yansız olduğunu, varyansının 1/*B* ile düştüğünü gösterir ve doğrusal ölçekleme kuralını türetirsin.
- Üstel hareketli ortalamayı ve etkin penceresini türetir, momentumun yazımlarını (PyTorch biçimi dahil) ayırır, momentum ve Nesterov'u elle hesaplarsın.
- AdaGrad, RMSProp ve Adam'ı sıfırdan kodlar, bias düzeltmesini türetir, Adam'ın üç adımını elle hesaplarsın.
- L2 düzenlileştirmesi ile ağırlık sönümünün SGD'de neden aynı, Adam'da neden farklı olduğunu gösterir, AdamW'yi parametre gruplarıyla kodlarsın.
- Altı çizelgeyi formülle yazar, warmup + kosinüs çizelgesini elle hesaplar, öğrenme oranı aralık testini okursun.

## Bu derste

- Konu 1: Gradyan inişi, SGD ve mini-batch
- Konu 2: Momentum ve Nesterov
- Konu 3: AdaGrad, RMSProp ve Adam
- Konu 4: Ağırlık sönümü ve AdamW
- Konu 5: Öğrenme oranı çizelgeleri ve warmup

## Konu 1: Gradyan inişi, SGD ve mini-batch

### Önce hatırla

Önceki derslerden üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 3.1).** Gradyan vektörü neyi gösterir? Kaybı azaltmak için hangi yöne gidilir?

**Soru 2 (Ders 3.2).** Eğitim döngüsünün dört adımı nedir? Doğrulama kümesinde hangileri yapılır?

**Soru 3 (Ders 3.2).** Kayıp, batch üzerinde ortalama alınarak tanımlandığında gradyanda 1/*N* çarpanı nereden gelir? Bu, mini-batch gradyanı hakkında ne söyler?

### Neden gerekli

Ders 3.2'de güncelleme adımını *θ* ← *θ* − *η* *g* diye yazdık ve *η* = 0,5 seçtik. İki soru cevapsız kaldı.

- ***η* ne kadar olmalı?** Çok küçükse eğitim aylarca sürer. Çok büyükse kayıp artar ve eğitim dağılır. Bir sınır var mı? Hesaplanabilir mi?
- **Her adımda bütün veriyi kullanmak şart mı?** ImageNet'te 1,28 milyon görüntü var. Tek bir güncelleme için hepsinin gradyanını hesaplamak, tek bir adımı saatlerce uzatır. Bir avuç örnekten alınan gradyan yeterince iyi bir tahmin olabilir mi?

İkisinin cevabı aynı fikirde toplanır: gradyan, yerel bir yaklaşıklıktır. Yaklaşıklık hangi adım büyüklüğüne kadar güvenilirse o kadar gidilir. Veri örnekleri de gerçek gradyanın gürültülü bir tahminidir; tahminin kalitesi 1/*B* ile ölçülür. Bu ders ikisini de formüle döker.

Bu derste ayrıca, Konu 2'nin konusunu hazırlayan bir sorunla karşılaşırsın: yüzey bir yönde dik, öbür yönde düz ise gradyan inişi zikzak çizer ve yavaş ilerler.

### Sezgi

#### Dağdan inmek

Sisli bir vadide yürüdüğünü düşün. Çevrende yalnız ayağının altındaki eğimi hissediyorsun. En dik inen yöne bir adım atarsın. Adım kısaysa güvenlisin ama yavaşsın. Adım uzunsa eğim değişir; bir yamacın öbür yanına geçebilirsin ve daha yukarıda bulabilirsin kendini.

Vadi dar ve uzunsa durum kötüleşir. Dar yönde eğim çok diktir; adımı küçük tutmak zorundasın, yoksa karşı yamaca fırlarsın. Vadi boyunca ilerlemek içinse eğim çok hafiftir. Bu yüzden küçük adımlarla vadiyi yavaş yavaş inersin. Şekil 1 tam bunu çizer.

![Kötü koşullu yüzeyde üç öğrenme oranıyla yörünge](gorsel/k1-sek-01.png)

*Şekil 1. L = ½(θ₁² + 10 θ₂²) yüzeyinde başlangıç (1, 1) noktasından üç öğrenme oranıyla gradyan inişi (kodla hesaplandı). Küçük η (mavi) düzgün ama yavaştır. En iyi η = 2/11 (turuncu) dik eksende işaret değiştirerek zikzak çizer ama hızlı iner. η = 0,19 (yeşil) sınıra yakın olduğu için zikzak genliği yavaş söner.*

#### Her adımda tüm veriyi kullanmak

Bir anket düşün: 10 milyon kişinin ortalama boyunu bulmak istiyorsun. Hepsini ölçmek yerine 100 kişi örnekleyebilirsin. Sonuç tam doğru olmaz ama ortalaması doğrudur. Bin kişi örneklersen tahmin daha iyi olur. Mini-batch gradyanı da buna benzer: veri kümesindeki gerçek ortalama gradyanın, rastgele örneklenmiş bir tahmini.

Şekil 5 aynı doğrusal regresyonu üç farklı batch boyutuyla çözer. Küçük batch'te yörünge çıkışa doğru gider ama sallanır. Büyük batch'te düzgündür.

### Matematik: adım adım

Notasyon:

- *θ* ∈ ℝᵈ: parametre vektörü. *L*(*θ*): skaler kayıp.
- *g* = ∇*L*(*θ*): gradyan vektörü (Ders 3.1). *H* = ∇²*L*(*θ*): Hessian matrisi (ikinci türevler, *H*ᵢⱼ = ∂²*L*/∂*θ*ᵢ∂*θ*ⱼ). Simetriktir.
- *η* > 0: öğrenme oranı. *λ*ᵢ: bir matrisin özdeğerleri; *λ*ₘₐₓ, *λ*ₘᵢₙ en büyük ve en küçük olanlar.

#### 1. Gradyan inişi: birinci mertebe Taylor açılımından

*θ*'dan küçük bir Δ adımı atalım. Kaybın birinci mertebe Taylor açılımı:

![Formül: L(\theta + \Delta) \approx L(\theta) + g^\top \Delta.](gorsel/k1-form-01.png)

Soru: Uzunluğu sabit (‖Δ‖ = *ε*) olan adımlar arasında hangisi sağ tarafı en çok küçültür? Cauchy–Schwarz eşitsizliği der ki |*g*ᵀΔ| ≤ ‖*g*‖‖Δ‖. Yani *g*ᵀΔ ≥ −‖*g*‖ *ε*. Eşitlik, Δ gradyanla zıt yönlü olduğunda sağlanır:

![Formül: \Delta^\ast = -\epsilon\,\frac{g}{\lVert g\rVert}.](gorsel/k1-form-02.png)

Yani en dik iniş yönü −*g*/‖*g*‖'dir. Uzunluğu *η*‖*g*‖ olan, gradyanla orantılı adım seçelim: Δ = −*ηg*. Adımları *t* = 1, 2, … diye say; *θ*₀ başlangıç noktasıdır, *g*ₜ = ∇*L*(*θ*ₜ₋₁) ise *t*. adımda kullanılan gradyandır. Güncelleme kuralı:

![Formül: \theta_t = \theta_{t-1} - \eta\,g_t, \qquad g_t = \nabla L(\theta_{t-1}).](gorsel/k1-form-03.png)

Böylece *θ*ₜ, *t* adım sonraki parametredir. Bu indis kuralı bütün optimizasyon derslerinde aynıdır (Adam makalesinin ve PyTorch belgelerinin kuralı).

Bu adımın kayıp üzerindeki etkisi, Taylor açılımına koyarsak *L*(*θ* − *ηg*) ≈ *L*(*θ*) − *η*‖*g*‖². *η* > 0 için kayıp azalır. Fakat bu bir yaklaşıklıktır; hatası ikinci mertebe terimdir. İkinci mertebe terimi de ekleyelim:

![Formül: L(\theta - \eta g) \approx L(\theta) - \eta\,\lVert g\rVert^2 + \tfrac12\eta^2\, g^\top H g.](gorsel/k1-form-04.png)

Bu yaklaşıklıkta kayıp yalnız şu durumda azalır: *η*‖*g*‖² > (1/2)*η*²*g*ᵀ*Hg*, yani *η* < 2‖*g*‖²/(*g*ᵀ*Hg*). *g*ᵀ*Hg* ≤ *λ*ₘₐₓ(*H*)‖*g*‖² olduğundan (kanıt hemen aşağıda), *η* < 2/*λ*ₘₐₓ her *g* için yeterlidir. Eşitsizliğin kanıtı: *H* = Σᵢ *λ*ᵢ*q*ᵢ*q*ᵢᵀ (özdeğer ayrışımı; *q*ᵢ birim özvektörler, birbirine dik) ise *g*ᵀ*Hg* = Σᵢ *λ*ᵢ(*q*ᵢᵀ*g*)² ≤ *λ*ₘₐₓ Σᵢ(*q*ᵢᵀ*g*)² = *λ*ₘₐₓ‖*g*‖². Son eşitlik, dik birim vektörlerin bir taban oluşturmasından gelir. İkinci mertebe açılım, ikinci dereceden fonksiyonlarda tam doğrudur (üçüncü ve üstü türevler sıfırdır); genel fonksiyonlarda yalnız yerel yaklaşıklıktır. Goodfellow ve arkadaşları kötü koşullanmayı (Bölüm 8.2.1) tam bu terimlerle tanımlar: (1/2)*η*²*g*ᵀ*Hg*, *η* *g*ᵀ*g*'yi aşınca gradyan yönündeki adım kaybı artırır. Aşağıda koşulu daha güçlü biçimde ispatlıyoruz.

> **Sonuç: gradyan inişi.** *θ*ₜ = *θ*ₜ₋₁ − *η*∇*L*(*θ*ₜ₋₁). −*g*, birinci mertebe yaklaşıklıkta en dik iniş yönüdür. Adımın güvenli olması için *η*, eğriliğe (Hessian'ın en büyük özdeğerine) bağlı bir üst sınırın altında kalmalıdır.

#### 2. İkinci dereceden fonksiyonda yakınsama koşulu: *η* < 2/*λ*ₘₐₓ

Tüm yakınsama davranışını görmek için ikinci dereceden bir model al:

![Formül: L(\theta) = \tfrac12\,\theta^\top A\,\theta,](gorsel/k1-form-05.png)

*A* simetrik pozitif tanımlı (tüm özdeğerleri pozitif) bir *d*×*d* matris. Minimum *θ* = 0'dır ve *L* = 0. Gradyanı hesapla. `L = (1/2) Σ_(i,j) A_ij θ_i θ_j` ve *θ*ₖ'ya türev (1/2)(Σⱼ *A*ₖⱼ*θ*ⱼ + Σᵢ *A*ᵢₖ*θ*ᵢ). *A* simetrik (*A*ᵢₖ = *A*ₖᵢ) olduğu için iki toplam eşittir:

![Formül: \nabla L = A\theta, \qquad H = A.](gorsel/k1-form-06.png)

Güncelleme: *θ*ₜ = *θ*ₜ₋₁ − *ηAθ*ₜ₋₁ = (*I* − *ηA*) *θ*ₜ₋₁. Bu adımı *t* kez uygula; sonuç bir matris kuvvetidir: *θ*ₜ = (*I* − *ηA*)ᵗ*θ*₀. *A*'yı özdeğer ayrışımıyla yaz: *A* = *Q*Λ*Q*ᵀ; *Q* ortogonal (*Q*ᵀ*Q* = *I*), `Λ = diag(λ_1, …, λ_d)`. Yeni koordinatlar *u* = *Q*ᵀ*θ* tanımla. Güncellemenin iki yanını *Q*ᵀ ile çarp:

![Formül: u_t = Q^\top\theta_t = Q^\top(\theta_{t-1} - \eta Q\Lambda Q^\top\theta_{t-1}) = u_{t-1} - \eta\Lambda u_{t-1} = (I - \eta\Lambda)\,u_{t-1}.](gorsel/k1-form-07.png)

Burada *Q*ᵀ*Q* = *I* kullanıldı: *Q*ᵀ*Q*Λ*Q*ᵀ*θ*ₜ₋₁ = Λ*u*ₜ₋₁.

*I* − *η*Λ köşegen olduğundan eksenler birbirinden bağımsızdır:

![Formül: u_{t,i} = (1 - \eta\lambda_i)^t\, u_{0,i}.](gorsel/k1-form-08.png)

Kayıp da *L* = (1/2)*u*ᵀΛ*u* = (1/2) Σᵢ *λ*ᵢ*u*ᵢ². Her terim (1 − *ηλ*ᵢ)²ᵗ ile ölçeklenir. ‖*θ*ₜ‖ = ‖*u*ₜ‖ (*Q* uzunluğu korur). Her başlangıç noktasından tüm `u_(t,i)` sıfıra gider ancak ve ancak her *i* için |1 − *ηλ*ᵢ| < 1. Bu eşitsizliği aç:

![Formül: -1 < 1 - \eta\lambda_i < 1 \;\Longleftrightarrow\; 0 < \eta\lambda_i < 2 \;\Longleftrightarrow\; \eta < \frac{2}{\lambda_i}.](gorsel/k1-form-09.png)

*η* > 0 ve *λ*ᵢ > 0 olduğu için soldaki eşitsizlik otomatik doğrudur. Sağdaki eşitsizlik her *i* için geçerli olmalı; en sıkı olan en büyük özdeğerdir:

![Formül: \eta < \frac{2}{\lambda_{max}}.](gorsel/k1-form-10.png)

Şekil 2, tek eksende bu çarpanın davranışını gösterir:

- 0 < *ηλ* < 1: çarpan 0 ile 1 arasında; monoton ve düzgün azalma.
- *ηλ* = 1: çarpan 0; tek adımda minimuma iner.
- 1 < *ηλ* < 2: çarpan −1 ile 0 arasında; her adımda işaret değiştirir (salınım), ama genlik küçülür.
- *ηλ* = 2: çarpan −1; genlik hiç küçülmez, sonsuz salınım.
- *ηλ* > 2: çarpan −1'den küçük; genlik büyür, ıraksama.

![Tek boyutta adım çarpanının kuvvetleri](gorsel/k1-sek-02.png)

*Şekil 2. Tek eksende (1 − ηλ)ᵗ dizileri (formülden hesaplandı). Sınır ηλ = 2'dir. Bunun üstünde salınım büyür.*

> **Sonuç: kararlılık sınırı.** İkinci dereceden *L* = (1/2)*θ*ᵀ*Aθ* için gradyan inişi her başlangıçtan minimuma yakınsar ⇔ *η* < 2/*λ*ₘₐₓ(*A*). Sınırda (*η* = 2/*λ*ₘₐₓ) en dik eksende salınım sönmez. Sınırın ötesinde ıraksar.

#### 3. En iyi öğrenme oranı ve koşul sayısı

Yakınsama hızı en yavaş eksenle belirlenir: *ρ*(*η*) = maxᵢ |1 − *ηλ*ᵢ|. Hata (minimuma uzaklık ‖*θ*ₜ‖) her adımda en kötü durumda *ρ* ile çarpılır: ‖*θ*ₜ‖ ≤ *ρ*ᵗ‖*θ*₀‖. En küçük *ρ*'yu veren *η*'yı ara. |1 − *ηλ*|, *λ*'nın doğrusal bir fonksiyonunun mutlak değeridir; bu yüzden en büyük değerini uçlarda, *λ*ₘᵢₙ ya da *λ*ₘₐₓ'ta alır. Ara özdeğerler hızı belirlemez. Küçük *η*'da en yavaş eksen *λ*ₘᵢₙ'dir: *ρ* = 1 − *ηλ*ₘᵢₙ ve *η* arttıkça *ρ* azalır. *η* büyüdükçe *λ*ₘₐₓ ekseninin çarpanı *ηλ*ₘₐₓ − 1 büyür. En iyi nokta ikisinin eşitlendiği yerdir:

![Formül: 1 - \eta\lambda_{min} = \eta\lambda_{max} - 1 \;\Longrightarrow\; \eta^\ast = \frac{2}{\lambda_{min} + \lambda_{max}}.](gorsel/k1-form-11.png)

Bu *η*\* için hız:

![Formül: \rho^\ast = 1 - \frac{2\lambda_{min}}{\lambda_{min} + \lambda_{max}} = \frac{\lambda_{max} - \lambda_{min}}{\lambda_{max} + \lambda_{min}} = \frac{\kappa - 1}{\kappa + 1}, \qquad \kappa = \frac{\lambda_{max}}{\lambda_{min}}.](gorsel/k1-form-12.png)

*κ* koşul sayısıdır (condition number). *κ* = 1 ise *ρ*\* = 0: tek adım. *κ* büyüdükçe *ρ*\* → 1: yakınsama yavaşlar. Büyük *κ* için −ln *ρ*\* ≈ 2/*κ*, yani hatayı *e* kat küçültmek için yaklaşık *κ*/2 adım gerekir. Örnek: *κ* = 100, *ρ*\* = 99/101 = 0,980; hatayı 1000 kat küçültmek yaklaşık ln 1000/0,0200 ≈ 345 adım sürer. *κ* = 10 olsa yaklaşık 34 adım yeterdi (*ρ*\* = 9/11).

**Zikzağın nedeni.** En iyi *η*\*'da düz eksenin çarpanı +*ρ*\*, dik eksenin çarpanı −*ρ*\*'dır. Dik eksendeki koordinat her adımda işaret değiştirir: yörünge vadinin iki yamacı arasında gidip gelir (Şekil 1, turuncu). Düz eksendeki koordinat tek yönde, yavaşça küçülür. *η*'yı büyütüp düzgünleştirmek mümkün değildir: dik eksen 2/*λ*ₘₐₓ'ta kararlılığı bozar. *η*'yı küçültünce zikzak biter ama düz eksen çok yavaşlar (Şekil 1, mavi: çarpan 0,95). Kötü koşullu yüzeyin özü budur: tek bir *η* iki eksenin ihtiyacını karşılayamaz.

> **Sonuç: en iyi öğrenme oranı.** İkinci dereceden yüzeyde en iyi sabit öğrenme oranı *η*\* = 2/(*λ*ₘᵢₙ + *λ*ₘₐₓ) ve hız *ρ*\* = (*κ* − 1)/(*κ* + 1)'dir; kayıp her adımda *ρ*\*² ile küçülür. Hatayı *e* kat küçültmek için yaklaşık *κ*/2 adım gerekir. En iyi *η*\*'da dik eksen işaret değiştirir: zikzak.

![Beş öğrenme oranında kayıp](gorsel/k1-sek-03.png)

*Şekil 3. Aynı yüzeyde beş öğrenme oranıyla kayıp, log ölçekte. η = 2/11 en hızlı iner. η = 0,2'de dik eksen sınırda: kayıp 5'te takılır. η = 0,21'de ıraksar.*

Gerçek ağlarda Hessian'ın özdeğerleri birçok büyüklük mertebesine yayılır: çoğu sıfıra yakındır, birkaçı çok büyüktür, bazıları negatiftir (Ders 3.5). Yüzey ikinci dereceden değildir ve *H* eğitim boyunca değişir; bu dersteki sayılar yalnız yerel bir resim verir. Yine de büyük ve küçük eğriliklerin bir arada olması aynı zikzağı üretir. Sonraki üç ders bu sorunu azaltan fikirleri verir: momentum (Konu 2), parametre başına öğrenme oranı (Konu 3), ilklendirme ve normalizasyon (Ders 3.4).

#### 4. Tam batch, SGD ve mini-batch

Veri kümesinde *n* örnek var. Örnek *i*'nin kaybı ℓᵢ(*θ*); toplam kayıp ortalamadır:

![Formül: L(\theta) = \frac{1}{n}\sum_{i=1}^{n}\ell_i(\theta),\qquad g = \nabla L(\theta) = \frac{1}{n}\sum_{i=1}^{n}\nabla\ell_i(\theta).](gorsel/k1-form-13.png)

![Tablo](gorsel/k1-tab-01.png)

Terim notu: pratikte "SGD" çoğunlukla mini-batch SGD demektir. PyTorch'ta `torch.optim.SGD`, ona verdiğin gradyanın hangi batch'ten geldiğini bilmez; yalnız *θ* ← *θ* − *ηg* uygular. Mini-batch en yaygın seçimdir. Nedenleri: (1) *B* örneği paralel işlemek GPU'da *B* kez sıralı işlemekten çok daha hızlıdır; (2) veride artıklık vardır, yani 128 örneğin gradyanı genellikle 1,28 milyon örneğin gradyanına yakın bir yön verir; (3) bir miktar gürültü zararsızdır, hatta düzenlileştirici olabilir (Ders 3.5).

#### 5. Mini-batch gradyanı yansızdır

Matematik için örnekleme modelini basit tut: *B* indisi `i_1, …, i_B`, {1, …, *n*} üzerinde bağımsız ve düzgün (yerine koyarak) seç. Mini-batch gradyanı:

![Formül: \hat g = \frac{1}{B}\sum_{b=1}^{B}\nabla\ell_{i_b}(\theta).](gorsel/k1-form-14.png)

Her `X_b = ∇ℓ_(i_b)` rastgele bir vektördür. Beklentisi:

![Formül: \mathbb{E}[X_b] = \sum_{i=1}^{n}\frac{1}{n}\,\nabla\ell_i(\theta) = g.](gorsel/k1-form-15.png)

Beklenti doğrusaldır: `𝔼[ĝ] = (1/B) Σ_b 𝔼[X_b] = 1/B·B·g = g`. Yani *ĝ*, *g*'nin yansız tahmincisidir (unbiased): ortalamada doğru yönü verir. Gürültü sistematik bir yanlılık değildir; yalnız yayılımdır.

#### 6. Varyans 1/*B* ile düşer

Tek bir örnek gradyanının kovaryans matrisi Σ:

![Formül: \Sigma = \mathbb{E}\big[(X_b - g)(X_b - g)^\top\big] = \frac{1}{n}\sum_{i=1}^{n}(\nabla\ell_i - g)(\nabla\ell_i - g)^\top.](gorsel/k1-form-16.png)

`X_1, …, X_B` bağımsız olduğundan toplamın kovaryansı kovaryansların toplamıdır: `Cov(Σ_b X_b) = B Σ`. Sabit 1/*B* ile çarpmak kovaryansı 1/*B*² ile çarpar:

![Formül: \mathrm{Cov}(\hat g) = \frac{1}{B^2}\,B\,\Sigma = \frac{\Sigma}{B}.](gorsel/k1-form-17.png)

Skaler hata: 𝔼‖*ĝ* − *g*‖² = tr(Cov(*ĝ*)) = tr(Σ)/*B*. Standart sapma 1/√*B* ile azalır: batch'i 4 katına çıkarmak gürültünün standart sapmasını yarıya indirir, ama maliyeti 4 katına çıkarır. Getiri azalır.

> **Sonuç: mini-batch gradyanı.** 𝔼[*ĝ*] = *g* (yansız). Cov(*ĝ*) = Σ/*B*, 𝔼‖*ĝ* − *g*‖² = tr(Σ)/*B*. Adım maliyeti ∝ *B* iken gürültü varyansı ∝ 1/*B*.

Not: pratikte her epoch'ta veri karıştırılır ve batch'ler yerine koymadan çekilir. Bu durumda varyans, (*n* − *B*)/(*n* − 1) çarpanıyla daha da küçük olur; *B* = *n*'de sıfıra iner. *B* ≪ *n* iken fark ihmal edilebilir. Aşağıdaki elle örnek bu çarpanı doğrular.

![Mini-batch gradyan varyansı ve 1/B doğrusu](gorsel/k1-sek-04.png)

*Şekil 4. Mini-batch gradyanının gerçek gradyandan ortalama kare sapması (E‖ĝ − g‖²), batch boyutuna göre, log-log eksende (kodla ölçüldü). Noktalar 4000 rastgele mini-batch'in ortalamasıdır. Kesikli doğru kuramsal tr(Σ)/B; eğim −1.*

#### 7. Epoch ve adım (iteration)

- **Adım (iteration, step):** bir mini-batch'in ileri-geri geçişi ve bir güncelleme.
- **Epoch:** tüm *n* örneğin bir kez görülmesi.
- Epoch başına adım: ⌈*n*/*B*⌉ (son küçük parça tutulursa) ya da ⌊*n*/*B*⌋ (`drop_last=True`, son parça atılırsa). Örnek: *n* = 50 000, *B* = 128: 50 000/128 = 390,625 → 391 adım (ya da 390). Toplam adım = epoch sayısı × epoch başına adım.
- Öğrenme oranı çizelgeleri (Konu 5) ve eniyileyici zamanları genellikle *adım* cinsinden verilir. Aynı epoch sayısı farklı batch boyutunda farklı sayıda güncelleme demektir.

#### 8. Batch boyutu ve öğrenme oranı

Batch boyutunu *k* kat büyütürsen öğrenme oranını da *k* kat büyütmek (doğrusal ölçekleme kuralı) çoğu zaman iyi sonuç verir. Nedeni aşağıdaki gibidir.

Batch *B* ve öğrenme oranı *η* ile *k* ardışık adımı ele al. Her adım *B* örnek kullanır. Bu *k* adımın etkisi:

![Formül: \theta_{t+k} = \theta_t - \eta\sum_{j=0}^{k-1}\frac{1}{B}\sum_{i\in\mathcal{B}_j}\nabla\ell_i(\theta_{t+j}).](gorsel/k1-form-18.png)

Parametre *k* adım boyunca fazla değişmediyse ∇ℓᵢ(*θ*ₜ₊ⱼ) ≈ ∇ℓᵢ(*θ*ₜ) alabiliriz. Toplam, *kB* farklı örneğin gradyan toplamıdır:

![Formül: \theta_{t+k} \approx \theta_t - \eta\,\frac{1}{B}\sum_{i\in\mathcal{B}_0\cup\dots\cup\mathcal{B}_{k-1}}\nabla\ell_i(\theta_t) = \theta_t - k\eta\cdot\frac{1}{kB}\sum_{i=1}^{kB}\nabla\ell_i(\theta_t).](gorsel/k1-form-19.png)

Sağ taraf, batch boyutu *kB* ve öğrenme oranı *kη* olan *tek* bir adımdır. Yani *k* küçük adım ≈ bir büyük adım, eğer *η*′ = *kη* ise. Gürültü açısından da uyumludur: bir epoch'ta birikmiş gürültü varyansı *n*/*B*·*η*²trΣ/*B* = *nη*²trΣ/*B*²'dir; *B* → *kB* ve *η* → *kη* olunca değişmez.

> **Sonuç: doğrusal ölçekleme.** Parametre *k* adım boyunca az değişiyorsa, batch *B* ve *η* ile *k* adım, batch *kB* ve *kη* ile tek adıma eşdeğerdir. Yani batch'i *k* kat büyütürken *η*'yı *k* kat büyüt.

**Sınırlar.** Kural yalnız parametre *k* adımda az değiştiğinde geçerlidir. Eğitimin başında, gradyan hızla değişirken bozulur; bu yüzden büyük batch'te warmup gerekir (Konu 5). Ayrıca kararlılık sınırı *η* < 2/*λ*ₘₐₓ batch boyutundan bağımsızdır (Hessian, ortalama kaybın Hessian'ıdır). Bu yüzden *η*'yı sonsuza kadar büyütemezsin; *B* çok büyüyünce kural çöker. Bazı çalışmalar √*k* ölçekleme önerir; kesin ve evrensel bir kural yoktur. Konu 5'te bu konuya dönülecek.

### Elle örnek

#### A) İki boyutlu ikinci dereceden yüzey

*L*(*θ*) = (1/2)(*θ*₁² + 10*θ*₂²), yani *A* = diag(1, 10); *λ*ₘᵢₙ = 1, *λ*ₘₐₓ = 10, *κ* = 10. Sınır 2/*λ*ₘₐₓ = 0,2. Gradyan (*θ*₁, 10*θ*₂). Başlangıç *θ*₀ = (1, 1), *L*₀ = (1/2)(1 + 10) = 5,5.

Her adımda *θ*₁ çarpanı 1 − *η* ve *θ*₂ çarpanı 1 − 10*η* ile çarpılır. Üç öğrenme oranı için üç adım:

![Tablo](gorsel/k1-tab-02.png)

Hesabı aç. *η* = 0,15, *t* = 1: *θ*₁ = 1·0,85 = 0,85; *θ*₂ = 1·(1 − 1,5) = −0,5. *L* = (1/2)(0,85² + 10·0,5²) = (1/2)(0,7225 + 2,5) = 1,61125. *t* = 2: *θ*₁ = 0,85² = 0,7225; *θ*₂ = (−0,5)² = 0,25; *L* = (1/2)(0,522006 + 0,625) = 0,573503.

- *η* = 0,15 < 0,2: *θ*₂ işaret değiştirir ama genlik yarıya iner; kayıp düşer.
- *η* = 0,2: *θ*₂ çarpanı tam −1: *θ*₂ = ±1 sonsuza dek. Kayıp 1/2·10 = 5'in altına inemez.
- *η* = 0,25 > 0,2: *θ*₂ çarpanı −1,5; genlik büyür; kayıp 5,5 → 11,5 → 25,5 → 57,0: ıraksama.

Bu üç satır, *η* < 2/*λ*ₘₐₓ koşulunun sayısal doğrulamasıdır.

#### B) Mini-batch gradyanı: yansızlık ve varyans

Dört örnek: *x* = (1, 2, 3, 6). Kayıp ℓᵢ(*θ*) = (1/2)(*θ* − *x*ᵢ)²; örnek gradyanı *θ* − *x*ᵢ. *θ* = 0'da örnek gradyanları −1, −2, −3, −6. Gerçek gradyan: *g* = (−1 − 2 − 3 − 6)/4 = −3. Örnek gradyanlarının varyansı: sapmalar 2, 1, 0, −3; kareleri 4, 1, 0, 9; ortalama *σ*² = 14/4 = 3,5.

*B* = 2 ve yerine koymadan çekim: altı olası çift var. Her çiftin gradyan ortalaması:

- (1, 2): −1,5; (1, 3): −2; (1, 6): −3,5; (2, 3): −2,5; (2, 6): −4; (3, 6): −4,5.

Altısının ortalaması: (−1,5 − 2 − 3,5 − 2,5 − 4 − 4,5)/6 = −18/6 = −3 = *g*. **Yansız.**

Varyans: sapmalar 1,5; 1; −0,5; 0,5; −1; −1,5; kareleri 2,25; 1; 0,25; 0,25; 1; 2,25; toplam 7; ortalama 7/6 = 1,1667. Kuram: yerine koyarak *σ*²/*B* = 3,5/2 = 1,75. Yerine koymadan çarpan (*n* − *B*)/(*n* − 1) = 2/3: 1,75·2/3 = 1,1667. Eşleşti. Tek örnek (*B* = 1) varyansı 3,5; *B* = 2 ile 1,17'ye düştü.

### Kod: sıfırdan

Kod üç bölümdür.

- **Bölüm 1.** *A* = diag(1, 10) yüzeyinde gradyan inişi. Beş öğrenme oranı için adım çarpanları ve kayıp değerleri yazdırılır. 2/*λ*ₘₐₓ sınırı ve *η*\* hesaplanır.
- **Bölüm 2.** Doğrusal regresyonda mini-batch gradyanı. *n* = 2000 örnek; örnek başına gradyan (*w*ᵀ*x*ᵢ − *y*ᵢ)*x*ᵢ. Her *B* için 4000 mini-batch çekilir; yanlılık (ortalama gradyanın gerçek gradyandan uzaklığı) ve 𝔼‖*ĝ* − *g*‖² ölçülür; kuramsal tr(Σ)/*B* ile oranı yazdırılır.
- **Bölüm 3.** Aynı problemi *B* = 1, 10, 2000 ile SGD ile çöz; son 100 adımın tam çözüme ortalama uzaklığı yazdırılır.

```
import numpy as np

# ===== Bölüm 1: ikinci dereceden yüzeyde gradyan inişi =====
A = np.diag([1.0, 10.0])                 # L(th) = 1/2 th^T A th ; özdeğerler 1 ve 10, koşul sayısı 10

def L_kuad(th):
    return 0.5 * th @ A @ th

def gd(th0, lr, adim):
    th = th0.copy()
    yol = [th.copy()]
    for _ in range(adim):
        th = th - lr * (A @ th)           # güncelleme: th <- th - lr * gradyan ; gradyan = A th
        yol.append(th.copy())
    return np.array(yol)

# ===== Bölüm 2/3: doğrusal regresyonda mini-batch gradyanı =====
def veri(n, rng):
    X = rng.standard_normal((n, 2)) * np.array([1.0, 3.0])   # ikinci öznitelik 3 kat büyük: kötü koşullu
    w_gercek = np.array([2.0, -1.0])
    y = X @ w_gercek + 0.5 * rng.standard_normal(n)
    return X, y

def ornek_gradyanlari(w, X, y):
    # l_i = 1/2 (w.x_i - y_i)^2  ->  grad_i = (w.x_i - y_i) x_i ; şekil (n, 2)
    return (X @ w - y)[:, None] * X

def sgd(w0, X, y, lr, B, adim, rng):
    w = w0.copy()
    yol = [w.copy()]
    for _ in range(adim):
        idx = rng.integers(0, len(y), B)                     # B örnek rastgele seç (yerine koymalı)
        g = ornek_gradyanlari(w, X[idx], y[idx]).mean(axis=0)  # mini-batch gradyanı = ortalama
        w = w - lr * g
        yol.append(w.copy())
    return np.array(yol)

def main():
    # ---- 1) öğrenme oranı ve yakınsama ----
    lam = np.linalg.eigvalsh(A)
    kappa = lam[-1] / lam[0]
    print(f"özdeğerler {lam}, koşul sayısı {kappa:.0f}, kararlılık sınırı 2/lam_max = {2/lam[-1]:.3f}")
    print(f"en iyi lr = 2/(lam_min+lam_max) = {2/(lam[0]+lam[-1]):.4f}, hız (k-1)/(k+1) = {(kappa-1)/(kappa+1):.4f}")
    th0 = np.array([1.0, 1.0])
    for lr in [0.05, 2 / 11, 0.19, 0.2, 0.21]:
        yol = gd(th0, lr, 40)
        carpan = 1 - lr * lam                                 # her eksendeki adım çarpanı 1 - lr*lambda
        L = [L_kuad(yol[t]) for t in (0, 10, 20, 40)]
        print(f"lr={lr:.4f} çarpanlar {np.round(carpan, 3)}  L(0,10,20,40) = {np.array2string(np.array(L), precision=3)}")

    # ---- 2) mini-batch gradyanı yansız mı, varyans 1/B ile mi düşüyor? ----
    rng = np.random.default_rng(0)
    X, y = veri(2000, rng)
    w = np.zeros(2)
    G = ornek_gradyanlari(w, X, y)                            # (2000, 2) örnek başına gradyan
    g_tam = G.mean(axis=0)                                    # tam batch gradyanı
    iz_sigma = ((G - g_tam) ** 2).sum(axis=1).mean()          # örnek gradyanı kovaryansının izi
    print(f"tam gradyan {np.round(g_tam, 3)}, iz(Sigma) = {iz_sigma:.2f}")
    print("   B   yanlılık   E||g_B - g||^2   iz(Sigma)/B   oran")
    for B in [1, 4, 16, 64, 256]:
        idx = rng.integers(0, len(y), (4000, B))              # 4000 farklı mini-batch
        gB = G[idx].mean(axis=1)                              # (4000, 2)
        yanlilik = np.linalg.norm(gB.mean(axis=0) - g_tam)
        var = ((gB - g_tam) ** 2).sum(axis=1).mean()
        print(f"{B:4d}   {yanlilik:8.4f}   {var:14.4f}   {iz_sigma/B:11.4f}   {var/(iz_sigma/B):.3f}")

    # ---- 3) SGD yörüngesi: aynı lr, farklı batch ----
    w_opt = np.linalg.lstsq(X, y, rcond=None)[0]              # tam çözüm
    w0 = np.array([-1.0, 2.0])
    print("tam çözüm:", np.round(w_opt, 3))
    for B in [1, 10, 2000]:
        yol = sgd(w0, X, y, lr=0.05, B=B, adim=300, rng=np.random.default_rng(1))
        son = yol[-100:]                                       # son 100 adım
        print(f"B={B:5d}: son nokta {np.round(yol[-1], 3)}, son 100 adımda ortalama uzaklık "
              f"{np.linalg.norm(son - w_opt, axis=1).mean():.3f}")

if __name__ == "__main__":
    main()
```

Beklenen çıktı:

```
özdeğerler [ 1. 10.], koşul sayısı 10, kararlılık sınırı 2/lam_max = 0.200
en iyi lr = 2/(lam_min+lam_max) = 0.1818, hız (k-1)/(k+1) = 0.8182
lr=0.0500 çarpanlar [0.95 0.5 ]  L(0,10,20,40) = [5.5   0.179 0.064 0.008]
lr=0.1818 çarpanlar [ 0.818 -0.818]  L(0,10,20,40) = [5.500e+00 9.939e-02 1.796e-03 5.866e-07]
lr=0.1900 çarpanlar [ 0.81 -0.9 ]  L(0,10,20,40) = [5.500e+00 6.153e-01 7.401e-02 1.092e-03]
lr=0.2000 çarpanlar [ 0.8 -1. ]  L(0,10,20,40) = [5.5   5.006 5.    5.   ]
lr=0.2100 çarpanlar [ 0.79 -1.1 ]  L(0,10,20,40) = [5.500e+00 3.364e+01 2.263e+02 1.024e+04]
tam gradyan [-2.114  9.109], iz(Sigma) = 213.73
   B   yanlılık   E||g_B - g||^2   iz(Sigma)/B   oran
   1     0.0807         222.2572      213.7302   1.040
   4     0.0145          53.6367       53.4325   1.004
  16     0.0615          12.9398       13.3581   0.969
  64     0.0330           3.2245        3.3395   0.966
 256     0.0023           0.8495        0.8349   1.017
tam çözüm: [ 2. -1.]
B=    1: son nokta [ 2.035 -1.097], son 100 adımda ortalama uzaklık 0.143
B=   10: son nokta [ 1.989 -1.01 ], son 100 adımda ortalama uzaklık 0.033
B= 2000: son nokta [ 2.001 -0.998], son 100 adımda ortalama uzaklık 0.002
```

Çıktıyı oku:

- Sınır 0,200, en iyi *η* = 0,1818, hız 0,8182: kuramla aynı.
- *η* = 0,05: 40 adımda *L* = 0,008 (yavaş). *η* = 2/11: *L* = 5,9·10⁻⁷ (çok hızlı). *η* = 0,19: *L* = 0,0011 (sınıra yakın, yavaşlar). *η* = 0,2: *L* = 5'te takılır. *η* = 0,21: *L* = 10⁴, ıraksama. Şekil 3'ün sayıları bunlardır.
- Yanlılık 0,002 ile 0,08 arasındadır, yani sıfıra yakındır. Bu değerler 4000 çekimin kendi örnekleme gürültüsü içindedir (√(var/4000) ölçeğinde; *B* = 1 için 0,24). 𝔼‖*ĝ* − *g*‖² ile tr(Σ)/*B* oranı 0,97 ile 1,04 arasında: varyans 1/*B* ile düşüyor.
- SGD: *B* = 1 tam çözüm etrafında 0,14 uzaklıkta dolaşır; *B* = 10 için 0,03; *B* = 2000 için 0,002. Batch büyüdükçe son sallanma küçülür (Şekil 5). Not: *B* = 2000 burada yerine koyarak çekilen 2000 örnektir; kesin tam batch değildir.

![Farklı batch boyutlarıyla SGD yörüngeleri](gorsel/k1-sek-05.png)

*Şekil 5. Aynı regresyon problemi, aynı η = 0,05, 300 adım, üç batch boyutu (kodla hesaplandı). B = 1 çözüm etrafında geniş bir bulut çizer. B = 10 daha dardır. B = 2000 neredeyse düzgün bir eğridir. Mor noktalar: başlangıç (−1, 2) ve tam çözüm (2, −1).*

### Sık yapılan hatalar

**Hata 1.** Öğrenme oranını "ne kadar büyükse o kadar hızlı" sanmak → 2/*λ*ₘₐₓ'ı aşınca kayıp salınır, ardından ıraksar; çoğu zaman sınırın biraz altında bile eğri gürültülü ve verimsiz olur. Düzeltme: öğrenme oranı taramasını logaritmik ölçekte yap (Konu 5) ve kaybın düzgün düştüğü en büyük değerin biraz altını seç.

**Hata 2.** Aynı epoch sayısıyla farklı batch boyutlarını karşılaştırmak → *B* büyüdükçe epoch başına adım sayısı düşer; daha az güncelleme yapılır. Düzeltme: karşılaştırmayı sabit adım ya da sabit işlem bütçesinde yap ve öğrenme oranını *B*'ye göre yeniden ayarla.

**Hata 3.** Batch boyutunu büyütüp öğrenme oranını sabit bırakmak → gürültü azalır, ama adım sayısı da azalır; eğitim yavaşlar ve bazen daha kötü genelleme verir. Düzeltme: doğrusal ölçekleme kuralını bir başlangıç noktası olarak kullan; warmup ekle.

**Hata 4.** Veriyi karıştırmamak → ardışık batch'ler aynı sınıftan gelir; mini-batch gradyanı artık yansız tahmin değildir (bir yöne sapar). Düzeltme: her epoch başında veriyi karıştır (`shuffle=True`).

**Hata 5.** Kayıp değerini "toplam" aldığında öğrenme oranının batch boyutuna bağlı olduğunu unutmak → toplam kayıpta gradyan *B* kat büyür; aynı *η* etkin olarak *B* kat büyük adım demektir. Düzeltme: ortalama kayıp kullan (`reduction='mean'`, Ders 3.2).

**Hata 6.** Zikzağı yalnız "gürültü" sanmak → tam batch ile bile kötü koşullu yüzeyde gradyan inişi zikzak çizer. Dik eksenin *λ*ₘₐₓ'ı öğrenme oranının sınırını belirler; düz eksenler yavaş kalır. "Öğrenme oranını küçültünce kayıp düzeldi" diyorsan büyük olasılıkla bir dik eksen salınıyordu. Düzeltme: batch'i büyütmeden önce öğrenme oranını küçültüp salınımın bitip bitmediğine bak.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** *L*(*θ*) = (1/2)(2*θ*₁² + 8*θ*₂²) fonksiyonunda gradyan inişi hangi öğrenme oranıyla her başlangıçtan minimuma yakınsar?

a) *η* = 0,25: sınırın tam üstünde

b) *η* = 0,20: 2/*λ*ₘₐₓ = 0,25 altında

c) *η* = 0,30: 2/*λ*ₘᵢₙ altında

d) *η* = 0,50: 1/*λ*ₘᵢₙ değeri

**Soru 2.** Mini-batch gradyanının gürültüsünü (standart sapmasını) yarıya indirmek için batch boyutu 16'dan kaça çıkarılmalıdır? (Örnekler bağımsız ve yerine koyarak çekiliyor.)

a) 64: varyans 1/*B*, standart sapma 1/√*B* ile düşer

b) 32: batch iki katına çıkınca gürültü yarıya iner

c) 128: standart sapma 1/*B*² ile düşer

d) 256: varyans 1/*B* ve standart sapma 1/*B* ile düşer

**Soru 3.** *n* = 10 000 örnek, *B* = 256, son küçük parça atılmıyor. 5 epoch toplam kaç güncelleme adımı yapar?

a) 195: son parça atılmış gibi sayılmış

b) 40: yalnız bir epoch'un adım sayısı

c) 200: epoch başına ⌈10000/256⌉ = 40 adım

d) 256: batch boyutu adım sayısı sanılmış

**Soru 4.** Hessian'ın özdeğerleri 1 ve 99 olan ikinci dereceden bir fonksiyonda en iyi sabit öğrenme oranıyla her adımda hata en çok hangi çarpanla küçülür?

a) 0,50: ortalama özdeğerin tersi

b) 0,99: 1 − *λ*ₘᵢₙ/*λ*ₘₐₓ ifadesi

c) 0,01: *λ*ₘᵢₙ/*λ*ₘₐₓ oranı

d) 0,98: (*κ* − 1)/(*κ* + 1), *κ* = 99

**Soru 5.** Doğrusal ölçekleme kuralı (batch *k* kat artınca *η* de *k* kat artar) hangi varsayıma dayanır?

a) Büyük batch'in gradyan gürültüsü küçük batch'ten her zaman daha büyüktür

b) Kararlılık sınırı 2/*λ*ₘₐₓ batch boyutuyla orantılı olarak büyür

c) Parametre *k* küçük adım boyunca neredeyse değişmez; gradyanlar yaklaşık aynı kalır

d) Hessian'ın özdeğerleri batch boyutu büyüyünce *k* kat küçülür

### Kendin yap

1. **Kaynağa bakmadan yaz.** *A* = diag(1, 50) yüzeyinde gradyan inişini yaz. Önce *η*\*'ı ve *ρ*\*'ı kâğıtta hesapla; sonra 100 adım çalıştır. Beklenen: kayıp her adımda ≈ *ρ*\*² kat küçülür (kayıp, çarpanın karesiyle ölçeklenir); *η* = 2/50 = 0,04 üstünde ıraksama görürsün.
2. **Bozup ölç.** Kod bölüm 2'de batch'leri *sıralı* (karıştırmadan) çek: ilk *B* örnek, sonraki *B* örnek, ... Verinin ilk yarısını *x*₁ > 0 bölgesinden, ikinci yarısını *x*₁ < 0 bölgesinden üret. Mini-batch gradyanının yanlılığını ve varyansını yazdır; karıştırılmış çekimle kıyasla. Eğitimde ne fark eder?
3. **Medium yazısı.** Başlık: "Öğrenme oranının tavanı: gradyan inişinde *η* < 2/*λ*ₘₐₓ neden?" Şekil fikirleri: (1) Şekil 2 türü tek eksendeki çarpan dizileri ve beş rejim; (2) kendi kontur çizimin ve üç yörünge (düzgün, zikzak, ıraksak); (3) batch boyutuna göre gradyan gürültüsünü log-log eksende gösteren, kuramsal 1/*B* doğrulu çizim.

## Konu 2: Momentum ve Nesterov

### Önce hatırla

Önceki derslerden üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Konu 1).** İkinci dereceden *L* = (1/2)*θ*ᵀ*Aθ* yüzeyinde gradyan inişi hangi *η* için yakınsar? Zikzak neden oluşur?

**Soru 2 (Konu 1).** Koşul sayısı *κ* = *λ*ₘₐₓ/*λ*ₘᵢₙ = 100 iken en iyi sabit *η* ile gradyan inişi her adımda hatayı hangi çarpanla küçültür?

**Soru 3 (Konu 1).** Mini-batch gradyanı *ĝ* hakkında iki doğru bilgiyi söyle.

### Neden gerekli

Konu 1 bir tuzak bıraktı: kötü koşullu yüzeyde (*κ* büyük) tek bir *η* iki eksenin ihtiyacını karşılamaz. Dik eksen *η*'yı küçük tutmaya zorlar; düz eksen ise bu küçük *η* ile çok yavaş ilerler. *κ* = 100 için gradyan inişi hatayı 1000 kat küçültmek için 345 adım ister.

Sorunun işareti zikzaktır. Dik eksende gradyanın işareti her adımda değişir; düz eksende hep aynı yöndedir. Eğer geçmiş gradyanları hatırlarsak, işareti değişenleri birbirini götürür; hep aynı yöndekiler birikir. Bu fikrin adı momentum (momentum). Matematiksel olarak gradyanların üstel hareketli ortalamasıdır.

Momentum şu yararları sağlar:

- Zikzak söner; düz eksende hız artar.
- Kararlılık sınırı 2/*λ*ₘₐₓ'tan 2(1 + *β*)/*λ*ₘₐₓ'a yükselir (aşağıda türetilecek).
- Kötü koşullu bir ikinci dereceden yüzeyde, *η* ve *β* iyi seçilirse, gereken adım sayısı *κ* yerine √*κ* ile ölçeklenir.
- Ardışık mini-batch gradyanlarını ortalar. Ama aynı etkin öğrenme oranında gürültüye karşı kazancı sınırlıdır; stokastik durumda hız avantajı büyük ölçüde kaybolur (Goodfellow ve ark., Bölüm 8.3.3).

Bu ders aynı zamanda her kütüphanedeki "momentum" kodunun neden farklı yazıldığını açıklar. Makalede bir yazım, PyTorch'ta başka bir yazım vardır. EMA biçimli bir tarifi PyTorch biçimine aynen aktarmak, *β* = 0,9 iken öğrenme oranını sessizce 10 kat yanlış ayarlamak demektir.

### Sezgi

#### Ağır bir top

Vadinin yamacından bir bilye bırak. Bilye hafifse her pürüzde sekip durur. Ağır bir top ise (momentum) geçmiş hızını korur. Dik yamaçlardaki yön değiştiren itmeler ortalamada sıfıra yakın kalır; vadi boyunca sürekli aşağı iten eğim ise hızı artırır. Sürtünme (*β* < 1) hızın sonsuza gitmesini önler.

![SGD, momentum ve Nesterov yörüngeleri, kötü koşullu yüzey](gorsel/k2-sek-01.png)

*Şekil 1. L = ½(θ₁² + 100 θ₂²) yüzeyinde (κ = 100) üç yöntemin yörüngesi, 60 adım (kodla hesaplandı). SGD (mavi) dik eksende işaret değiştirerek zikzak çizer ve düz eksende çok yavaş ilerler. Momentum (turuncu) ve Nesterov (yeşil) yörüngesi minimuma doğru çok daha hızlı iner ve dik eksendeki titreşimi söndürür.*

#### Neden işe yarıyor: toplanan ve söken gradyanlar

Hız *v*ₜ, gradyanların ağırlıklı toplamıdır. Gradyan hep aynı işaretli ise toplam büyür. İşaret değiştiriyorsa toplam küçük kalır. Şekil 2 bunu *β* = 0,9 için gösterir.

![Sabit ve işaret değiştiren gradyanda momentum hızı](gorsel/k2-sek-02.png)

*Şekil 2. v\_t = β v\_{t−1} + g\_t özyinelemesi (β = 0,9). Gradyan sabit +1 ise hız 1/(1−β) = 10'a doyar. Gradyan +1, −1, +1, … ise hız 1/(1+β) = 0,53 civarında kalır. Aradaki oran (1+β)/(1−β) = 19.*

Dik eksende gradyan işaret değiştirir; hız küçük kalır, zikzak söner. Düz eksende gradyan sabittir; hız 10 katına çıkar. Momentum, aynı *η* ile düz eksende 10 kat büyük adım atar; dik eksende adım gradyanın yaklaşık yarısı kadardır (0,53 kat) ve işaret değiştirdiği için birikmez.

### Matematik: adım adım

#### 1. Üstel hareketli ortalama (EMA)

*x*₁, *x*₂, … bir sayı dizisi olsun (örneğin gradyanlar). *β* ∈ [0, 1) için üstel hareketli ortalama (exponential moving average, EMA):

![Formül: m_t = \beta\, m_{t-1} + (1-\beta)\,x_t, \qquad m_0 = 0.](gorsel/k2-form-01.png)

**Açılım.** İlk adımlardan başla: *m*₁ = (1 − *β*)*x*₁. *m*₂ = *β*(1 − *β*)*x*₁ + (1 − *β*)*x*₂. *m*₃ = *βm*₂ + (1 − *β*)*x*₃ = *β*²(1 − *β*)*x*₁ + *β*(1 − *β*)*x*₂ + (1 − *β*)*x*₃. Örüntü:

![Formül: m_t = (1-\beta)\sum_{k=0}^{t-1}\beta^{k}\,x_{t-k}.](gorsel/k2-form-02.png)

Tümevarımla kanıt: *t* = 1 için *m*₁ = (1 − *β*)*x*₁ doğru. Formül *t* − 1 için doğruysa, *m*ₜ = *βm*ₜ₋₁ + (1 − *β*)*x*ₜ = (1 − *β*) Σₖ₌₀ᵗ⁻² *β*ᵏ⁺¹*x*ₜ₋₁₋ₖ + (1 − *β*)*x*ₜ. Birinci toplamda *k* + 1 → *k* ve *x*ₜ₋₁₋ₖ → *x*ₜ₋ₖ yeniden adlandırması Σₖ₌₁ᵗ⁻¹ *β*ᵏ*x*ₜ₋ₖ verir; (1 − *β*)*x*ₜ ise *k* = 0 terimidir. Birleşince formül elde edilir.

Yani *x*ₜ₋ₖ, *k* adım öncesi değerin ağırlığı (1 − *β*)*β*ᵏ'dır. Eski değerlerin ağırlığı geometrik olarak küçülür (Şekil 3). Ağırlıkların toplamı:

![Formül: (1-\beta)\sum_{k=0}^{t-1}\beta^k = (1-\beta)\,\frac{1-\beta^t}{1-\beta} = 1-\beta^t \;\xrightarrow{\,t\to\infty\,}\; 1.](gorsel/k2-form-03.png)

Yani *t* büyüyünce gerçekten bir ağırlıklı ortalamadır. Küçük *t*'de ağırlıklar 1'den küçük toplar: *m*ₜ sıfıra doğru yanlıdır. (Düzeltmesi Konu 3'te.)

![EMA ağırlıkları, üç β için](gorsel/k2-sek-03.png)

*Şekil 3. EMA ağırlıkları (1 − β)βᵏ, k adım önceki değer için (formülden hesaplandı). β büyüdükçe ağırlık daha uzağa yayılır ve tepe değeri küçülür.*

**Etkin pencere.** Bu ortalama kaç adım geriye bakar? Üç ölçüyle cevaplanır.

1. *Ortalama yaş.* Bir değerin ortalama kaç adım önceki olduğu: `Σ_(k≥0) k (1 − β)β^k`. `Σ_(k≥0) kβ^k = β/(1 − β)^2` (geometrik serinin türevi) olduğundan ortalama yaş = (1 − *β*)·*β*/(1 − *β*)² = *β*/(1 − *β*); *β* = 0,9 için 9 adım. Dikkat: son *N* değerin düz ortalamasında ortalama yaş (*N* − 1)/2'dir. Aynı ortalama yaşı veren düz pencere *N* = (1 + *β*)/(1 − *β*) ≈ 2/(1 − *β*) olur. Yani 1/(1 − *β*) kesin bir pencere değil, kaba bir ölçüdür.
2. *En yeni değerin ağırlığı.* *N* değerin düz ortalamasında her değer 1/*N* ağırlık alır. EMA'da en yeni değer 1 − *β* alır. Eşleştirirsen *N* = 1/(1 − *β*).
3. *Ağırlığın 1/*e*'ye inmesi.* ln *β* = ln(1 − (1 − *β*)) ≈ −(1 − *β*) (*β* 1'e yakınken). O hâlde `β^k ≈ e^(−k(1−β))`; *k* = 1/(1 − *β*) adım sonra ağırlık *e*⁻¹ ≈ 0,37 katına iner.

> **Sonuç: EMA.** *m*ₜ = *βm*ₜ₋₁ + (1 − *β*)*x*ₜ son yaklaşık 1/(1 − *β*) adımın ortalamasıdır. *β* = 0,5 için 2, 0,9 için 10, 0,99 için 100, 0,999 için 1000 adım. Son 1/(1 − *β*) adımın toplam ağırlığı `1 − β^(1/(1−β)) ≈ 1 − 1/e = 0,63`'tür.

#### 2. Momentum güncellemesi: üç yaygın yazım

Fikir: güncellemede ham gradyan yerine gradyanların bir toplamı (hız, velocity *v*) kullanılır. Aynı fikrin üç yazımı var. Notasyon: *g*ₜ = ∇*L*(*θ*ₜ₋₁) gradyan; *η* öğrenme oranı; *β* momentum katsayısı.

![Tablo](gorsel/k2-tab-01.png)

**A ile B eşdeğerdir, ama yalnız *η* sabitken.** Hızlar arasında *v*ₜᴮ = −*η* *v*ₜᴬ ilişkisi var. Tümevarım: *v*₀ᴮ = *v*₀ᴬ = 0. *v*ₜ₋₁ᴮ = −*ηv*ₜ₋₁ᴬ ise *v*ₜᴮ = *β*(−*ηv*ₜ₋₁ᴬ) − *ηg*ₜ = −*η*(*βv*ₜ₋₁ᴬ + *g*ₜ) = −*ηv*ₜᴬ. Parametre güncellemesi: B'de +*v*ₜᴮ = −*ηv*ₜᴬ, A'da −*ηv*ₜᴬ. Aynı. Yörüngeler birebir aynıdır (kod bölüm 3: fark 10⁻¹⁷).

*η* adım adım değişirse (*η*ₜ, çizelge) durum bozulur. Açılımlar:

![Formül: \text{A: } \theta_t - \theta_{t-1} = -\eta_t\sum_{k=0}^{t-1}\beta^k g_{t-k}, \qquad \text{B: } \theta_t - \theta_{t-1} = -\sum_{k=0}^{t-1}\beta^k\,\eta_{t-k}\,g_{t-k}.](gorsel/k2-form-04.png)

A'da *η*ₜ birikmiş hızın tamamını *şimdi* ölçekler: öğrenme oranını yarıya indirirsen adım hemen yarıya iner. B'de her gradyan, hıza girdiği andaki *η* ile yazılmıştır; eski gradyanlar eski *η*'yı taşır, değişim yavaş yansır. PyTorch A biçimini kullanır (belgede Sutskever biçiminden farkı not edilmiştir); öğrenme oranı çizelgeleri (Konu 5) bu yüzden hemen etkili olur. Kodda lr 30. adımda 10 kat düşürülünce iki yazım arasında 0,34'lük fark çıkar.

**A ile E.** *m*₀ = *v*₀ = 0 ise tümevarımla *m*ₜ = (1 − *β*)*v*ₜ (kanıt: *m*ₜ = *β*(1 − *β*)*v*ₜ₋₁ + (1 − *β*)*g*ₜ = (1 − *β*)(*βv*ₜ₋₁ + *g*ₜ) = (1 − *β*)*v*ₜ). Parametre güncellemesi E'de *ηm*ₜ = *η*(1 − *β*)*v*ₜ. Yani E biçimi, A biçiminde `η_A = (1 − β)η_E` demektir. Makaleden okuduğun *η* ile PyTorch'a yazdığın *η* arasında (1 − *β*) çarpanı olabilir.

> **Sonuç: üç yazım.** A ve B sabit *η*'da aynı yörüngeyi verir (*v*ᴮ = −*ηv*ᴬ); *η* değişirse ayrışır. E biçimi, A'da `η_A = (1 − β)η_E` demektir. PyTorch A biçimini kullanır.

#### 3. Momentum etkin öğrenme oranını 1/(1 − *β*) kat büyütür

A biçiminde *v*₀ = 0 ile hızı aç (EMA açılımındaki aynı yöntem): *v*ₜ = Σₖ₌₀ᵗ⁻¹ *β*ᵏ*g*ₜ₋ₖ. Gradyan sabit (*g*) ise

![Formül: v_t = g\sum_{k=0}^{t-1}\beta^k = g\,\frac{1-\beta^t}{1-\beta} \;\xrightarrow{\,t\to\infty\,}\; \frac{g}{1-\beta}.](gorsel/k2-form-05.png)

Adım uzunluğu *η* *g*/(1 − *β*)'dır; düz SGD'nin adımının 1/(1 − *β*) katı. Yani etkin öğrenme oranı *η*ₑₜₖᵢₙ = *η*/(1 − *β*). *β* = 0,9 için 10 kat, 0,99 için 100 kat.

Gradyan işaret değiştiriyorsa (*g*ₖ = *a*(−1)ᵏ): *v*ₜ = *a*(−1)ᵗ Σₖ(−*β*)ᵏ → *a*/(1 + *β*) büyüklüğünde. Sabit ve salınan gradyan arasındaki kazanç oranı (1/(1 − *β*))/(1/(1 + *β*)) = (1 + *β*)/(1 − *β*) (*β* = 0,9 için 19). Şekil 2'de bu oran görünüyor.

> **Sonuç: etkin öğrenme oranı.** A biçiminde (PyTorch) kararlı gradyan yönünde etkin adım *η*/(1 − *β*)'dır; yön değiştiren bileşenler ise *η*/(1 + *β*) kadar iter. Düz SGD için ayarladığın *η*'yı momentum eklerken aynen bırakırsan adımlar 10 kat büyür ve eğitim ıraksayabilir. Aynı adımı korumak için *η*'yı (1 − *β*) ile çarp.

#### 4. Dampening (sönümleme)

PyTorch'un `dampening` parametresi *d* ile hız:

![Formül: v_t = \beta v_{t-1} + (1-d)\,g_t, \qquad \theta_t = \theta_{t-1} - \eta\,v_t.](gorsel/k2-form-06.png)

(İlk adımda PyTorch *v*₁ = *g*₁ alır; *d* uygulanmaz.) Sabit gradyanda sınır *v* → (1 − *d*)*g*/(1 − *β*). Etkin öğrenme oranı (1 − *d*)*η*/(1 − *β*):

- *d* = 0: A biçimi, *η*/(1 − *β*).
- *d* = *β*: *v*ₜ = *βv*ₜ₋₁ + (1 − *β*)*g*ₜ, yani EMA biçimi E; etkin *η*ₑₜₖᵢₙ = *η*. Momentum adım büyüklüğünü değiştirmez, yalnız gradyanı süzer. Tek fark başlangıçtadır: PyTorch *v*₁ = *g*₁ aldığı için ağırlıkların toplamı her adımda tam 1'dir (*β*ᵗ⁻¹ + (1 − *β*) Σₖ₌₀ᵗ⁻² *β*ᵏ = 1); *m*₀ = 0 ile başlayan EMA'nın sıfıra doğru yanlılığı burada yoktur.

Kod bölüm 2 üç *d* değerinde sınırı ölçer (10, 5, 1). Dampening, momentumun adım büyüklüğü üzerindeki etkisini ayrı bir düğmeyle kontrol etmeyi sağlar. Pratikte çoğu tarif *d* = 0 kullanır.

> **Sonuç: dampening.** Sabit gradyanda *v* → (1 − *d*)*g*/(1 − *β*); etkin öğrenme oranı (1 − *d*)*η*/(1 − *β*). *d* = *β* EMA biçimidir ve etkin adımı değiştirmez.

#### 5. Momentum neden hızlandırır: ikinci dereceden yüzeyde türetme

Tek bir özdeğer ekseni al: *L*(*x*) = (1/2)*λx*², gradyan *λx*. A biçimi (*θ* → *x*):

![Formül: v_t = \beta v_{t-1} + \lambda x_{t-1},\qquad x_t = x_{t-1} - \eta v_t.](gorsel/k2-form-07.png)

*v*'yi eleyelim. İkinci denklemden *v*ₜ = (*x*ₜ₋₁ − *x*ₜ)/*η* ve bir adım geride *v*ₜ₋₁ = (*x*ₜ₋₂ − *x*ₜ₋₁)/*η* (*t* ≥ 2). Birinci denkleme yerleştir ve *η* ile çarp:

![Formül: x_{t-1} - x_t = \beta(x_{t-2} - x_{t-1}) + \eta\lambda x_{t-1} \;\Longrightarrow\; x_t = (1+\beta-\eta\lambda)\,x_{t-1} - \beta\,x_{t-2}.](gorsel/k2-form-08.png)

Bu doğrusal bir özyinelemedir. *x*ₜ = *r*ᵗ dene: *r*ᵗ = *s* *r*ᵗ⁻¹ − *βr*ᵗ⁻², *s* = 1 + *β* − *ηλ*. *r*ᵗ⁻²'ye bölünce karakteristik denklem:

![Formül: r^2 - s\,r + \beta = 0, \qquad r_{1,2} = \frac{s \pm \sqrt{s^2 - 4\beta}}{2}.](gorsel/k2-form-09.png)

Kökler arasında iki sonuç var.

- **Kararlılık.** Kökler birim çemberin içindeyse yakınsar. İkinci dereceden *r*² − *sr* + *β* için bilinen koşullar: *p*(*r*) = *r*² − *sr* + *β* olsun. Koşullar (Jury ölçütü): |*β*| < 1, *p*(1) = 1 − *s* + *β* > 0 ve *p*(−1) = 1 + *s* + *β* > 0. *s*'yi yerine koy: *p*(1) = *ηλ*, yani *p*(1) > 0 ⇔ *ηλ* > 0; *p*(−1) = 2(1 + *β*) − *ηλ*, yani *p*(−1) > 0 ⇔ *ηλ* < 2(1 + *β*). *β* ∈ [0, 1) olduğu için ilk koşul zaten sağlanır. Tüm eksenler için:

![Formül: \eta < \frac{2(1+\beta)}{\lambda_{max}}.](gorsel/k2-form-10.png)

Düz SGD'de sınır 2/*λ*ₘₐₓ'tı. *β* = 0,9 için sınır 1,9 kat yükselir.

- **Hız.** *s*² < 4*β* ise kökler karmaşık eşleniktir. Kökler çarpımı *r*₁*r*₂ = *β* (denklemin sabit terimi) ve eşlenik köklerde *r*₁*r*₂ = |*r*|² olduğundan |*r*| = √*β*. Bu hız *λ*'ya bağlı değildir. Koşul |*s*| < 2√*β*, yani |1 + *β* − *ηλ*| < 2√*β*, yani (1 − √*β*)² < *ηλ* < (1 + √*β*)². (1 + *β* ∓ 2√*β* = (1 ∓ √*β*)² kullanıldı.) Bu aralığın dışında kökler gerçektir; çarpımları yine *β* olduğu için büyük kökün mutlak değeri √*β*'dan büyüktür ve o eksen daha yavaş yakınsar.

Eğer *η*, *β* öyle seçilirse ki bütün *λ* ∈ [*λ*ₘᵢₙ, *λ*ₘₐₓ] bu aralığa girsin, *her eksen aynı hızla* (√*β*) yakınsar. Zikzaklı eksen ile yavaş eksen eşitlenmiş olur. En küçük *β* için aralığın iki ucunu tam kullan:

![Formül: \eta\lambda_{min} = (1-\sqrt\beta)^2,\quad \eta\lambda_{max} = (1+\sqrt\beta)^2 \;\Longrightarrow\; \kappa = \Big(\frac{1+\sqrt\beta}{1-\sqrt\beta}\Big)^2 \;\Longrightarrow\; \sqrt\beta = \frac{\sqrt\kappa - 1}{\sqrt\kappa + 1}.](gorsel/k2-form-11.png)

Bölme: iki denklemi birbirine böl; √*κ* = (1 + √*β*)/(1 − √*β*); √*β* için çöz. Ardından 1 − √*β* = 2/(√*κ* + 1) ve *η*\* = (1 − √*β*)²/*λ*ₘᵢₙ = 4/(√(*λ*ₘₐₓ) + √(*λ*ₘᵢₙ))². İki uç eksende *s*² = 4*β* olur ve kökler çakışır (çift kök *r* = ±√*β*); orada hata `t β^(t/2)` gibi azalır. Çarpan yine √*β*'dır; yalnız önünde *t* ile büyüyen bir terim vardır.

> **Sonuç: momentumun hızı.** İkinci dereceden yüzeyde momentum ile en iyi yakınsama çarpanı (√*β*\*) (√*κ* − 1)/(√*κ* + 1)'dir; düz gradyan inişinin (*κ* − 1)/(*κ* + 1)'inden çok daha iyi. Gereken adım sayısı *κ* yerine √*κ* ile büyür. Örnek: *κ* = 100 için SGD 0,980, momentum 9/11 = 0,818; hatayı 1000 kat küçültmek 345 yerine yaklaşık 34 adım. En iyi ayar *β*\* = (9/11)² = 0,669, *η*\* = 4/(10 + 1)² = 0,0331. (Bu sonuç Polyak'ındır; yönteme ağır top, heavy ball, denir. Yalnız ikinci dereceden yüzey ve bilinen *λ*ₘᵢₙ, *λ*ₘₐₓ için geçerlidir; genel konveks fonksiyonlarda bu hız garantisi yoktur.)

Pratikte özdeğerleri bilmezsin; *β* = 0,9 sabitler, *η*'yı ararsın. Bu da √*β* = 0,949 hızı verir: Şekil 1'deki momentum örneği. İlk adımlarda, *η*\*'da *ηλ*ₘₐₓ = 3,3 olduğu için hız aşırı vurur (kayıp önce yükselir; kod bölüm 5); ancak ağır top sonunda oturur.

![Üç yöntemde kayıp eğrisi](gorsel/k2-sek-04.png)

*Şekil 4. Aynı yüzeyde (κ = 100) kayıp, log ölçekte (kodla hesaplandı). SGD (mavi) yavaştır: 213 adımda L < 10⁻³ olur. Momentum (turuncu) ve Nesterov (yeşil) 44 adımda. Eğrilerdeki dalgalanma, hızın aşıp geri dönmesidir.*

#### 6. Nesterov: ileri bakış

Momentumda adım, hız ve o anki gradyanın birleşimidir. Ama hız zaten *θ*'yı yaklaşık −*ηβv*ₜ₋₁ kadar oynatacak. Nesterov'un fikri: gradyanı bu *ileri bakış* noktasında hesapla. Eğer hız fazla ileri götürüyorsa, orada gradyan geri çeker ve düzeltme bir adım önce yapılır. Şekil 5 tek parametrede gösterir.

![Nesterov ileri bakış noktasında gradyan geri çeker](gorsel/k2-sek-05.png)

*Şekil 5. L(x) = x²/2 için örnek. θₜ minimumun solunda ve hız onu sağa taşıyor; ileri bakış noktası φ minimumu aşmış. Klasik momentum gradyanı θₜ'de alır: gradyan sağa itmeye devam eder (mavi ok). Nesterov gradyanı φ'de alır: gradyan sola, geri çeker (yeşil ok). Aşma daha küçük kalır.*

Güncelleme (A biçiminde):

![Formül: \phi_t = \theta_{t-1} - \eta\beta\,v_{t-1},\qquad v_t = \beta v_{t-1} + \nabla L(\phi_t),\qquad \theta_t = \theta_{t-1} - \eta\,v_t.](gorsel/k2-form-12.png)

Klasik momentumdan tek fark: ∇*L* artık *ϕ*ₜ'de değerlendirilir. Gradyan sayısı değişmez: her adımda yine tek ileri-geri geçiş yapılır, yalnız başka bir noktada. Ama bu nokta saklanan parametre *θ*ₜ₋₁ değildir; ağı önce *ϕ*ₜ'ye taşımak, gradyanı almak, sonra geri dönmek gerekir. Saklanan parametre ileri bakış noktası seçilirse bu taşıma gereksizleşir; PyTorch bunu yapar. Dönüşüm:

![Türetme kartı: 6. Nesterov: ileri bakış](gorsel/k2-tur-01.png)

*Türetme kartı: Nesterov: ileri bakış (adımlar numaralı).*

Sonuç: *g*ₜ = ∇*L*(*p*ₜ₋₁) ile

![Formül: v_t = \beta v_{t-1} + g_t,\qquad p_t = p_{t-1} - \eta\,(g_t + \beta v_t).](gorsel/k2-form-13.png)

Bu, PyTorch'un `nesterov=True` kodudur: `buf = beta*buf + g; update = g + beta*buf; p -= lr*update`. Gradyan hep geçerli parametrelerde hesaplanır. Gerçek konum *θ*ₜ = *p*ₜ + *ηβv*ₜ. Kod bölüm 6, iki yolun aynı yörüngeyi verdiğini doğrular (fark 10⁻¹⁷).

> **Sonuç: Nesterov.** Gradyanı momentumun götüreceği noktada hesapla: *ϕ*ₜ = *θ*ₜ₋₁ − *ηβv*ₜ₋₁. Eşdeğer uygulama: *v* = *βv* + *g*; `p -= η(g + βv)`. Konveks, düzgün fonksiyonlarda tam batch gradyanla Nesterov'un özgün yöntemi (adım adım büyüyen bir momentum katsayısıyla) kayıp hatasının azalmasını *O*(1/*t*)'den *O*(1/*t*²)'ye çıkarır (Nesterov, 1983; kanıtı bu derste yok). Sabit *β*'lı bu derin öğrenme sürümü Sutskever ve arkadaşlarınındır (2013). Stokastik gradyanda bu hız kazancı kaybolur (Goodfellow ve ark., Bölüm 8.3.3). Derin öğrenmede kazanç genellikle küçük ve probleme bağlıdır.

### Elle örnek

Yüzey *L*(*θ*) = (1/2)(*θ*₁² + 10*θ*₂²); gradyan (*θ*₁, 10*θ*₂). Başlangıç *θ*₀ = (1, 1), *η* = 0,02, *β* = 0,9. *L*₀ = 5,5.

#### SGD (karşılaştırma için)

Her adımda *θ*₁ ← 0,98 *θ*₁, *θ*₂ ← 0,8 *θ*₂. Adım 1: (0,98; 0,8), *L* = 3,680. Adım 2: (0,9604; 0,64), *L* = 2,509. Adım 3: (0,9412; 0,512), *L* = 1,754.

#### Momentum (A biçimi)

![Türetme kartı: Momentum (A biçimi)](gorsel/k2-tur-02.png)

*Türetme kartı: Momentum (A biçimi) (adımlar numaralı).*

Hızın ikinci bileşeni büyüdü (17 → 19,9): *θ*₂ koordinatı artık SGD'den çok hızlı düşüyor (0,8 → 0,46 → 0,062). Bir sonraki adımda *θ*₂ sıfırı geçecek; gradyan işaret değiştirir ve hız küçülmeye başlar.

#### Nesterov (A biçimi, gerçek ileri bakış)

![Türetme kartı: Nesterov (A biçimi, gerçek ileri bakış)](gorsel/k2-tur-03.png)

*Türetme kartı: Nesterov (A biçimi, gerçek ileri bakış) (adımlar numaralı).*

![Tablo](gorsel/k2-tab-02.png)

Yorum: üç adımda momentum SGD'yi 4 kat geçti. Nesterov bu üç adımda momentumun biraz gerisinde; çünkü ileri bakış noktasında gradyan daha küçük ve hız daha az büyüyor. Bu, Nesterov'un "daha iyi" olduğu anlamına gelmez; 3 adım çok kısa bir ufuktur. Şekil 4'te daha uzun ufukta Nesterov eğrisi çoğunlukla momentumun altında kalıyor (50. adımda 8,6·10⁻⁶ ile 2,3·10⁻²). Ama tek bir yüzey ve tek bir başlangıçtan genel hüküm çıkarma.

### Kod: sıfırdan

Kod, altı bölümden oluşur. Eniyileyiciler ayrı fonksiyonlardır: `sgd_yol`, `momentum_yol` (A biçimi, `damp` parametreli), `momentumA_yol` ve `momentumB_yol` (değişken öğrenme oranlı), `nesterov_yol` (gerçek ileri bakış), `nesterov_torch_yol` (PyTorch biçimi). Hepsi saf NumPy.

- Bölüm 1: EMA ağırlıkları: toplam, ortalama yaş, son 1/(1 − *β*) adımın payı.
- Bölüm 2: sabit ve işaret değiştiren gradyanda hızın sınırı; dampening değerleri.
- Bölüm 3: A ve B biçiminin sabit *η*'da eşdeğerliği, çizelgede farkı.
- Bölüm 4: elle örneğin sayıları.
- Bölüm 5: *κ* = 100 yüzeyinde SGD, momentum, Nesterov ve en iyi momentum.
- Bölüm 6: PyTorch biçimi Nesterov ile gerçek Nesterov eşdeğerliği.

```
import numpy as np

# ---------- Yüzey: L(th) = 1/2 * sum(lam_i * th_i^2) ----------
def yuzey(lam):
    lam = np.asarray(lam, dtype=float)
    return (lambda th: 0.5 * np.sum(lam * th ** 2)), (lambda th: lam * th)

# ---------- Eniyileyiciler (hepsi yörüngeyi (adim+1, d) dizisi olarak döndürür) ----------
def sgd_yol(grad, th0, lr, adim):
    th = th0.copy(); yol = [th.copy()]
    for _ in range(adim):
        th = th - lr * grad(th)                         # düz gradyan inişi
        yol.append(th.copy())
    return np.array(yol)

def momentum_yol(grad, th0, lr, beta, adim, damp=0.0):
    # PyTorch biçimi: buf = beta*buf + (1-damp)*g ;  th = th - lr*buf
    th = th0.copy(); buf = np.zeros_like(th); yol = [th.copy()]
    for t in range(adim):
        g = grad(th)
        buf = g.copy() if t == 0 else beta * buf + (1 - damp) * g   # ilk adımda buf = g (PyTorch gibi)
        th = th - lr * buf
        yol.append(th.copy())
    return np.array(yol)

def momentumB_yol(grad, th0, lr_dizisi, beta):
    # Sutskever/Goodfellow biçimi: v = beta*v - lr*g ;  th = th + v   (lr adım adım değişebilir)
    th = th0.copy(); v = np.zeros_like(th); yol = [th.copy()]
    for lr in lr_dizisi:
        v = beta * v - lr * grad(th)
        th = th + v
        yol.append(th.copy())
    return np.array(yol)

def momentumA_yol(grad, th0, lr_dizisi, beta):
    # PyTorch biçimi, ama lr her adımda değişebilir (lr, güncelleme anında çarpılır)
    th = th0.copy(); buf = np.zeros_like(th); yol = [th.copy()]
    for lr in lr_dizisi:
        buf = beta * buf + grad(th)
        th = th - lr * buf
        yol.append(th.copy())
    return np.array(yol)

def nesterov_yol(grad, th0, lr, beta, adim):
    # gerçek ileri bakış: gradyan, momentumun götüreceği noktada (th - lr*beta*v) hesaplanır
    th = th0.copy(); v = np.zeros_like(th); yol = [th.copy()]
    for _ in range(adim):
        ileri = th - lr * beta * v                       # bakılan nokta
        v = beta * v + grad(ileri)
        th = th - lr * v
        yol.append(th.copy())
    return np.array(yol)

def nesterov_torch_yol(grad, p0, lr, beta, adim):
    # PyTorch'un yeniden parametrelenmiş biçimi: gradyan hep geçerli noktada alınır
    p = p0.copy(); buf = np.zeros_like(p); yol = [p.copy()]
    for _ in range(adim):
        g = grad(p)
        buf = beta * buf + g
        p = p - lr * (g + beta * buf)                   # güncelleme = g + beta*buf
        yol.append(p.copy())
    return np.array(yol), buf

def main():
    # ---- 1) EMA ağırlıkları ve etkin pencere ----
    for beta in (0.5, 0.9, 0.99):
        w = (1 - beta) * beta ** np.arange(2000)          # ağırlık: (1-beta) beta^k
        pencere = int(round(1 / (1 - beta)))
        print(f"beta={beta}: ağırlık toplamı {w.sum():.4f}, ortalama yaş {np.sum(np.arange(2000)*w):.2f} "
              f"(= beta/(1-beta) = {beta/(1-beta):.2f}), son {pencere} adımın payı {w[:pencere].sum():.3f}")

    # ---- 2) Momentum ve etkin öğrenme oranı ----
    beta = 0.9
    v_sabit = v_alt = 0.0
    for t in range(200):
        v_sabit = beta * v_sabit + 1.0                    # sabit gradyan g = 1
        v_alt = beta * v_alt + (-1.0) ** t                # işaret değiştiren gradyan +1, -1, +1, ...
    print(f"sabit g=1: v -> {v_sabit:.3f} (1/(1-beta) = {1/(1-beta):.1f});  "
          f"değişken işaret: |v| -> {abs(v_alt):.3f} (1/(1+beta) = {1/(1+beta):.3f})")
    for damp in (0.0, 0.5, 0.9):                          # dampening: buf = beta*buf + (1-damp)*g, ilk adımda buf = g
        buf = 1.0
        for t in range(200):
            buf = beta * buf + (1 - damp) * 1.0
        print(f"dampening={damp}: sabit g=1 için buf -> {buf:.3f} (kuram (1-damp)/(1-beta) = {(1-damp)/(1-beta):.3f})")

    # ---- 3) İki yazım: sabit lr'de aynı, lr değişirse farklı ----
    ilk, grad = yuzey([1.0, 10.0])
    th0 = np.array([1.0, 1.0])
    lr = 0.02
    A = momentumA_yol(grad, th0, [lr] * 60, 0.9)
    B = momentumB_yol(grad, th0, [lr] * 60, 0.9)
    print("sabit lr: en büyük yörünge farkı =", np.abs(A - B).max())
    cizelge = [lr] * 30 + [lr / 10] * 30                   # 30. adımda lr 10 kat küçülür
    A2 = momentumA_yol(grad, th0, cizelge, 0.9)
    B2 = momentumB_yol(grad, th0, cizelge, 0.9)
    print("lr 30. adımda 10 kat düşerse: en büyük fark =", round(np.abs(A2 - B2).max(), 5))

    # ---- 4) Elle örnek: 3 adım, A = diag(1, 10), lr=0.02, beta=0.9 ----
    for ad, yol in (("SGD (lr=0.02)", sgd_yol(grad, th0, 0.02, 3)),
                    ("momentum    ", momentum_yol(grad, th0, 0.02, 0.9, 3)),
                    ("Nesterov    ", nesterov_yol(grad, th0, 0.02, 0.9, 3))):
        print(ad, [f"({a:.5f}, {b:.5f}) L={ilk(np.array([a, b])):.4f}" for a, b in yol[1:]])

    # ---- 5) Kötü koşullu yüzey: A = diag(1, 100) ----
    ilk, grad = yuzey([1.0, 100.0])
    th0 = np.array([1.0, 0.3])
    lam_max, lam_min = 100.0, 1.0
    kappa = lam_max / lam_min
    beta_en_iyi = ((np.sqrt(kappa) - 1) / (np.sqrt(kappa) + 1)) ** 2          # Polyak: beta* = ((sqrt k - 1)/(sqrt k + 1))^2
    eta_en_iyi = 4 / (np.sqrt(lam_max) + np.sqrt(lam_min)) ** 2               # eta* = 4/(sqrt(lam_max)+sqrt(lam_min))^2
    print(f"kappa={kappa:.0f}: SGD hızı (k-1)/(k+1) = {(kappa-1)/(kappa+1):.4f}; momentum hızı sqrt(beta*) = "
          f"{np.sqrt(beta_en_iyi):.4f}, beta* = {beta_en_iyi:.4f}, eta* = {eta_en_iyi:.4f}")
    yontemler = {
        "SGD lr=2/101": lambda n: sgd_yol(grad, th0, 2 / 101, n),
        "momentum 0.9": lambda n: momentum_yol(grad, th0, 0.005, 0.9, n),
        "Nesterov 0.9": lambda n: nesterov_yol(grad, th0, 0.005, 0.9, n),
        "momentum en iyi": lambda n: momentum_yol(grad, th0, eta_en_iyi, beta_en_iyi, n),
    }
    print(f"SGD kararlılık sınırı 2/lam_max = {2/lam_max}; momentum sınırı 2(1+beta)/lam_max = {2*1.9/lam_max}")
    for ad, f in yontemler.items():
        yol = f(3000)
        L = np.array([ilk(p) for p in yol])
        ilk_adim = int(np.argmax(L < 1e-3))               # L ilk kez 1e-3'ün altına inen adım
        print(f"{ad:14s} L(10)={L[10]:.3f}  L(100)={L[100]:.2e}  L < 1e-3 olan ilk adım: {ilk_adim}")

    # ---- 6) PyTorch biçimi Nesterov = gerçek Nesterov (değişken dönüşümüyle) ----
    gercek = nesterov_yol(grad, th0, 0.005, 0.9, 50)
    p_yol, buf = nesterov_torch_yol(grad, th0, 0.005, 0.9, 50)
    # th = p + lr*beta*v ; son adımda v = buf
    th_son = p_yol[-1] + 0.005 * 0.9 * buf
    print("gerçek Nesterov ile PyTorch biçimi farkı:", np.abs(gercek[-1] - th_son).max())

if __name__ == "__main__":
    main()
```

Beklenen çıktı:

```
beta=0.5: ağırlık toplamı 1.0000, ortalama yaş 1.00 (= beta/(1-beta) = 1.00), son 2 adımın payı 0.750
beta=0.9: ağırlık toplamı 1.0000, ortalama yaş 9.00 (= beta/(1-beta) = 9.00), son 10 adımın payı 0.651
beta=0.99: ağırlık toplamı 1.0000, ortalama yaş 99.00 (= beta/(1-beta) = 99.00), son 100 adımın payı 0.634
sabit g=1: v -> 10.000 (1/(1-beta) = 10.0);  değişken işaret: |v| -> 0.526 (1/(1+beta) = 0.526)
dampening=0.0: sabit g=1 için buf -> 10.000 (kuram (1-damp)/(1-beta) = 10.000)
dampening=0.5: sabit g=1 için buf -> 5.000 (kuram (1-damp)/(1-beta) = 5.000)
dampening=0.9: sabit g=1 için buf -> 1.000 (kuram (1-damp)/(1-beta) = 1.000)
sabit lr: en büyük yörünge farkı = 5.551115123125783e-17
lr 30. adımda 10 kat düşerse: en büyük fark = 0.34143
SGD (lr=0.02) ['(0.98000, 0.80000) L=3.6802', '(0.96040, 0.64000) L=2.5092', '(0.94119, 0.51200) L=1.7536']
momentum     ['(0.98000, 0.80000) L=3.6802', '(0.94240, 0.46000) L=1.5021', '(0.88971, 0.06200) L=0.4150']
Nesterov     ['(0.98000, 0.80000) L=3.6802', '(0.94276, 0.49600) L=1.6745', '(0.89106, 0.17792) L=0.5553']
kappa=100: SGD hızı (k-1)/(k+1) = 0.9802; momentum hızı sqrt(beta*) = 0.8182, beta* = 0.6694, eta* = 0.0331
SGD kararlılık sınırı 2/lam_max = 0.02; momentum sınırı 2(1+beta)/lam_max = 0.038
SGD lr=2/101   L(10)=3.352  L(100)=9.16e-02  L < 1e-3 olan ilk adım: 213
momentum 0.9   L(10)=0.356  L(100)=4.38e-05  L < 1e-3 olan ilk adım: 44
Nesterov 0.9   L(10)=0.323  L(100)=9.62e-06  L < 1e-3 olan ilk adım: 44
momentum en iyi L(10)=29.994  L(100)=5.59e-13  L < 1e-3 olan ilk adım: 43
gerçek Nesterov ile PyTorch biçimi farkı: 5.377642775528102e-17
```

Çıktıyı oku:

- EMA: ağırlık toplamı 1, ortalama yaş *β*/(1 − *β*), son 1/(1 − *β*) adımın payı 0,63 ile 0,75 arası. Kuramla aynı.
- Sabit gradyanda *v* → 10, işaret değiştiren gradyanda |*v*| → 0,526. Dampening 0, 0,5, 0,9 için sınır 10, 5, 1: formül (1 − *d*)/(1 − *β*) tutuyor.
- A ve B biçimi sabit *η*'da 10⁻¹⁷ farkla aynı. Çizelgede 0,34 fark var.
- Elle örnek: momentum *L*₃ = 0,4150, Nesterov 0,5553, SGD 1,7536. Sayılar elle hesapla aynı.
- Kararlılık sınırı: SGD 0,02, momentum 0,038.
- *κ* = 100: SGD 213 adımda *L* < 10⁻³; momentum ve Nesterov 44 adımda. En iyi momentum ayarında (*β*\* = 0,669, *η*\* = 0,0331) kayıp önce 30'a fırlar (*ηλ*ₘₐₓ = 3,3 aşma yaratır); 43. adımda 10⁻³'ün altındadır ve 100. adımda 5,6·10⁻¹³'e iner. Asimptotik hızı en iyisidir: 0,818.
- PyTorch biçimi ile gerçek Nesterov yörüngesi aynı (10⁻¹⁷).

PyTorch karşılığı (iki parametreli yüzeyde aynı Nesterov):

```
import torch

th = torch.nn.Parameter(torch.tensor([1.0, 0.3]))   # parametre
lam = torch.tensor([1.0, 100.0])                     # yüzeyin özdeğerleri
opt = torch.optim.SGD([th], lr=0.005, momentum=0.9, nesterov=True)  # A biçimi + Nesterov

for _ in range(100):
    opt.zero_grad()                                  # gradyanı sıfırla (Ders 24)
    loss = 0.5 * (lam * th ** 2).sum()               # L = 1/2 sum(lam_i th_i^2)
    loss.backward()                                  # gradyanı hesapla
    opt.step()                                       # buf = 0.9*buf + g; th -= lr*(g + 0.9*buf)

print(th.detach().numpy())
```

Beklenen çıktı (PyTorch 2.15, CPU, float32):

```
[-3.9828164e-03 -1.5305942e-18]
```

Not: Bu kod PyTorch 2.15 ile çalıştırıldı. Sıfırdan NumPy kodları (`momentum_yol`, dampening'li `momentum_yol`, `nesterov_torch_yol`, `sgd_yol`) float64 ile `torch.optim.SGD` ile karşılaştırıldı: 100 adımda fark 0. Çizelgeli A biçimi (lr 30. adımda 10 kat düşürülür) de PyTorch ile birebir aynıdır. Nesterov için PyTorch, `momentum > 0` ve `dampening = 0` ister. `th` burada *p* değişkenidir (ileri bakış noktası), *θ* değil: gerçek Nesterov konumu *θ* = *p* + *ηβv* ile −4,39·10⁻³ olur; yani 100. adımda fark küçüktür ama eşit değildir.

### Sık yapılan hatalar

**Hata 1.** SGD için ayarlanmış *η*'ya momentum 0,9 eklemek → etkin adım 10 kat büyür; kayıp sıçrar ya da ıraksar. Düzeltme: *η*'yı (1 − *β*) ile çarp ve yeniden tara.

**Hata 2.** Makaledeki *η*'yı PyTorch'a aynen aktarmak → makale EMA biçimi (E) kullanıyorsa PyTorch'taki `η_A = (1 − β)η_E` olmalı. Düzeltme: hangi yazımın kullanıldığını makaleden ya da belgeden oku.

**Hata 3.** Çizelgede yazımı karıştırmak → B biçimini kodlayan bir yerde *η* değişince eski hız eski *η*'yı taşır; PyTorch (A biçimi) ile sonuç farklı olur. Düzeltme: çizelgeli deneyi yeniden üretirken yazımı doğrula.

**Hata 4.** Nesterov'u elle yazarken gradyanı *θ*'da hesaplayıp sonra ileri bakış noktasında kullanmak → bu klasik momentumdur, Nesterov değil. Düzeltme: ya gradyanı *ϕ*'de al, ya da `p -= η(g + βv)` kısa biçimini kullan.

**Hata 5.** Eğitime kaldığın yerden devam ederken momentum tamponunu yüklememek → hız sıfırlanır; kayıpta kısa bir sıçrama görürsün. Düzeltme: eniyileyicinin `state_dict`'ini kaydet ve yükle (Ders 3.6).

**Hata 6.** *β*'yı 0,99'a çıkarıp "daha iyi" sanmak → pencere 100 adım olur; yön değiştirmen gerektiğinde ağırlık yüz adım eski yönde gider. Düzeltme: *β* = 0,9 ile başla; eğri aşırı salınıyorsa *η*'yı küçült, *β*'yı değil.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Bir EMA'da *β* = 0,98 ise etkin pencere yaklaşık kaç adımdır?

a) 98 adım: *β* çarpı 100

b) 2 adım: 1 − *β* yüzdesi

c) 50 adım: 1/(1 − *β*)

d) 0,02 adım: 1 − *β* değeri

**Soru 2.** PyTorch'ta `SGD(lr=0.01, momentum=0.9)` kullanıyorsun ve gradyan uzun süre sabit kalıyor. Adım büyüklüğü hangi düz SGD öğrenme oranına eşdeğerdir?

a) 0,001: *η*(1 − *β*), momentum adımı küçültür

b) 0,01: momentum adım büyüklüğünü değiştirmez

c) 1,0: *η*/(1 − *β*)² kadar büyür

d) 0,1: *η*/(1 − *β*), yani 10 kat büyük

**Soru 3.** PyTorch biçiminde (A) *β* = 0,9, *η* = 0,1, *v*₀ = 0. Gradyanlar *g*₁ = 2, *g*₂ = 1. İkinci adımda parametre ne kadar değişir (büyüklük olarak)?

a) 0,10: *ηg*₂; yalnız o adımın gradyanı

b) 0,28: *η*(*βg*₁ + *g*₂) = 0,1·2,8

c) 0,30: *η*(*g*₁ + *g*₂); geçmiş sönümsüz toplanır

d) 0,028: EMA biçimi, (1 − *β*) çarpanlı

**Soru 4.** Momentumun A ve B yazımı hangi durumda *farklı* yörünge verir?

a) Öğrenme oranı adım adım değişirse (çizelge)

b) *β* 0,9'dan büyükse

c) Yüzey ikinci dereceden değilse

d) Gradyan işaret değiştiriyorsa

**Soru 5.** *λ*ₘₐₓ = 100 olan ikinci dereceden bir yüzeyde momentum *β* = 0,9 (A biçimi) ile gradyan inişinin kararlılık sınırı *η* için nedir?

a) 0,020: düz SGD sınırı 2/*λ*ₘₐₓ

b) 0,380: pay 2(1 + *β*), payda 10

c) 0,038: 2(1 + *β*)/*λ*ₘₐₓ

d) 0,002: 2/(*λ*ₘₐₓ·10)

### Kendin yap

1. **Kaynağa bakmadan yaz.** *A* = diag(1, 25) yüzeyinde SGD, momentum (A biçimi) ve Nesterov'u yaz; Polyak'ın *β*\* ve *η*\* formüllerini kâğıtta hesapla (*κ* = 25, √*κ* = 5): *β*\* = (4/6)² = 0,444, *η*\* = 4/(5 + 1)² = 0,111. Kodla 200 adım çalıştır; yakınsama çarpanının √(*β*\*) = 0,667'ye yaklaştığını ‖*θ*ₜ‖'den ölç. Beklenen: son 50 adımda ‖*θ*ₜ‖/‖*θ*ₜ₋₁‖ ortalama ≈ 0,67.
2. **Bozup ölç.** *κ* = 100 yüzeyinde *β* ∈ {0, 0,5, 0,9, 0,99} için *η*'yı logaritmik tara (10⁻⁴'ten 1'e) ve her *β* için kaybın ıraksadığı ilk *η*'yı bul. Tabloyu 2(1 + *β*)/*λ*ₘₐₓ ile karşılaştır. Ardından yalnız *η*'yı değil, *η*(1 − *β*)'yı sabit tutup *β*'yı değiştir: yörüngeler nasıl değişiyor?
3. **Medium yazısı.** Başlık: "Momentum bir top değil, bir ortalamadır: zikzak neden söner". Şekil fikirleri: (1) sabit ve işaret değiştiren gradyanda *v*ₜ'nin 10 ve 0,53 sınırları (Şekil 2'nin kendi sürümün); (2) kötü koşullu yüzeyde SGD ve momentum yörüngesi yan yana; (3) *x*ₜ = (1 + *β* − *ηλ*)*x*ₜ₋₁ − *βx*ₜ₋₂ özyinelemesinin kök çemberi: karmaşık kökler √*β* yarıçaplı çember üzerinde.

## Konu 3: AdaGrad, RMSProp ve Adam

### Önce hatırla

Önceki derslerden üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Konu 1).** İkinci dereceden bir fonksiyonda gradyan inişi hangi koşulda yakınsar? Bu koşul kötü koşullu yüzeyde neden zikzak yaratır?

**Soru 2 (Konu 2).** Üstel hareketli ortalama (EMA) *β* = 0,9 ile kaç adıma "bakar"?

**Soru 3 (Konu 1).** Mini-batch gradyanı neden gürültülüdür? Batch boyutu *B* olunca varyansı nasıl değişir?

### Neden gerekli

Şimdiye kadar bütün parametreler **tek bir** öğrenme oranı (learning rate) kullandı: *θ* ← *θ* − *η* *g*. Bu iki sorun yaratır.

- **Gradyan ölçekleri farklıdır.** Bir ağda ilk katmanın ağırlığının gradyanı 10⁻⁵, son katmanın sapmasının (bias) gradyanı 10¹ olabilir. Tek *η* ikisine birden uymaz. Büyük gradyan öğrenme oranını sınırlar; küçük gradyanlı parametre hiç ilerlemez.
- **Seyrek özellikler.** Bir kelimenin gömme (embedding) vektörü yalnız o kelime geçen batch'lerde gradyan alır. Nadir kelime nadiren güncellenir. Nadir güncellenen parametreye daha büyük adım vermek mantıklıdır.

Çözüm fikri: **her parametreye kendi öğrenme oranını ver.** Gradyanı, o parametrenin geçmiş gradyan büyüklüğüne böl. Büyük gradyanlı parametre küçük adım atar. Küçük gradyanlı parametre büyük adım atar. Bu dersin üç yöntemi (AdaGrad, RMSProp, Adam) bu fikrin üç sürümüdür.

### Sezgi

Önce bir resim. Aşağıdaki yüzey bir yönde 100 kat daha dik: *f*(*x*, *y*) = 0,5 (10*x*² + 0,1*y*²). SGD için *η* en dik yönün hızıyla sınırlıdır (*η* < 2/10 = 0,2). Bu yüzden *y* yönünde çok yavaş ilerler. Adam her koordinatı kendi gradyan ölçeğine böler. İki yönde de benzer büyüklükte adım atar.

![Kötü koşullu yüzeyde SGD ve Adam yörüngeleri](gorsel/k3-sek-01.png)

*Şekil 1. f = 0,5·(10x² + 0,1y²) yüzeyinde iki eniyileyici. SGD x yönünde zikzak yapar, y yönünde yavaş ilerler. Adam her koordinatı kendi ölçeğine böldüğü için iki yönde de benzer hızla iner. Yörüngeler koddaki `egit` işleviyle hesaplandı.*

İkinci resim: AdaGrad ile RMSProp arasındaki fark. İkisi de gradyanı "geçmiş gradyan büyüklüğüne" böler. AdaGrad geçmişi *toplar* ve hiç unutmaz. RMSProp geçmişi *üstel ortalama* ile tutar ve unutur. Aşağıda gradyan önce büyük (10), sonra küçük (0,1) olan bir dizi var.

![AdaGrad ve RMSProp etkin öğrenme oranı çarpanı](gorsel/k3-sek-02.png)

*Şekil 2. Aynı gradyan dizisinde etkin öğrenme oranı çarpanı. İlk 5 adımda g = 10, sonra hep g = 0,1. AdaGrad'ın çarpanı bir daha yükselmez. RMSProp'unki yaklaşık 100 adımda yeni gradyan ölçeğine yaklaşır (çarpan 1/√0,01 = 10 değerine gider; 80. adımda 6,3; 100. adımda 9,2).*

AdaGrad'da çarpan ilk büyük gradyanlardan sonra düşer ve düşük kalır. Sonraki küçük gradyanlar için öğrenme oranı kalıcı olarak küçülmüştür. RMSProp eski büyük gradyanları unutur ve öğrenme oranını geri kazanır. Aşağıdaki matematik bunu tam olarak gösterir.

### Matematik: adım adım

#### 0. Gösterim

*θ* ∈ ℝᵈ parametre vektörüdür. `g_t = ∇_θ L(θ_(t−1))` adım *t*'deki (mini-batch) gradyandır; *t* = 1, 2, … Bu derste **bütün işlemler koordinat koordinatıdır**: *g*ₜ², √(*v*ₜ) ve bölme her koordinata ayrı uygulanır. *η* öğrenme oranı, *ε* çok küçük bir sabittir (sıfıra bölmeyi önler).

#### 1. AdaGrad

Duchi, Hazan ve Singer (2011) önerdi. Her koordinat için kare gradyanların *toplamını* tutar:

![Formül: G_t = G_{t-1} + g_t^2, \qquad G_0 = 0](gorsel/k3-form-01.png)

![Formül: \theta_t = \theta_{t-1} - \eta\,\frac{g_t}{\sqrt{G_t} + \epsilon}](gorsel/k3-form-02.png)

Etkin öğrenme oranı *η*/√(*G*ₜ)'dir. Büyük gradyan görmüş koordinat küçük öğrenme oranı alır.

**Neden durur?** Üç adımda göster.

![Türetme kartı: 1. AdaGrad](gorsel/k3-tur-01.png)

*Türetme kartı: AdaGrad (adımlar numaralı).*

Sabit *g* için adımlar *η*, *η*/√2, *η*/√3, … olur. Toplam yol Σₜ₌₁ᵀ 1/√*t* ≈ 2√*T* büyür ama gittikçe yavaşlar. Eğitim ne kadar uzarsa adım o kadar küçülür. Daha kötüsü, **ilk büyük gradyan kalıcıdır**: Şekil 2'de ilk 5 adımdaki *g* = 10 toplamı 500'e çıkarır. Sonraki *g* = 0,1 adımları 0,1/√(500) ≈ 0,0045*η* boyutunda kalır. Dışbükey (convex) problemde bu davranış iyi kuramsal sonuç verir. Derin ağlarda yüzey eğitim boyunca değişir; eski gradyanlara göre ölçeklenen oran gereksiz küçük kalır. Bu yüzden AdaGrad derin ağ eğitiminde pek kullanılmaz. Seyrek özellikli (kelime torbası gibi) problemlerde hâlâ kullanılır.

> **Sonuç: AdaGrad.** `G_t = Σ_(s≤t) g_s^2`, *θ*ₜ = *θ*ₜ₋₁ − *η* *g*ₜ/(√(*G*ₜ) + *ε*). Etkin öğrenme oranı yalnız azalır; geçmiş hiç unutulmaz.

#### 2. RMSProp

Hinton, 2012 tarihli Coursera dersinin slaytlarında (Ders 3.2e) önerdi; ayrı bir makalesi yoktur. Adam makalesi bu kaynağı "Tieleman ve Hinton, 2012" diye anar. Toplamı **üstel ortalama** ile değiştirir (Konu 2'deki EMA):

![Formül: v_t = \rho\, v_{t-1} + (1-\rho)\, g_t^2, \qquad v_0 = 0](gorsel/k3-form-03.png)

![Formül: \theta_t = \theta_{t-1} - \eta\,\frac{g_t}{\sqrt{v_t} + \epsilon}](gorsel/k3-form-04.png)

*ρ* (Hinton 0,9 önerdi) unutma hızını belirler; etkin pencere 1/(1 − *ρ*) adımdır. √(*v*ₜ), son birkaç gradyanın karekök-ortalama-karesidir (root mean square, RMS). O yüzden adı RMSProp'tur. Adım şu biçimdedir: *η*·*g*ₜ/RMS(*g*). Gradyan hep aynı büyüklükte ise birkaç pencere sonra *v*ₜ ≈ *g*² olur ve adım *η*'ya yaklaşır; gradyanın ölçeği ne olursa olsun.

**Başlangıç sorunu.** *v*₀ = 0 ile başlar. İlk adımda *v*₁ = (1 − *ρ*) *g*₁² olur. Bu, gerçek ortalama *g*₁²'nin yalnız (1 − *ρ*) katıdır. Adım:

![Formül: \Delta\theta_1 = -\eta\,\frac{g_1}{\sqrt{(1-\rho)\,g_1^2}} = -\eta\,\frac{\mathrm{sign}(g_1)}{\sqrt{1-\rho}}](gorsel/k3-form-05.png)

*ρ* = 0,9 için ilk adım *η*/√(0,1) ≈ 3,16 *η*; *ρ* = 0,99 için 10 *η* olur. Kodun 6. bölümü bunu ölçer. İlk adımlar gereksiz büyüktür. Adam bunu düzeltir.

> **Sonuç: RMSProp.** *v*ₜ = *ρv*ₜ₋₁ + (1 − *ρ*)*g*ₜ², *θ*ₜ = *θ*ₜ₋₁ − *η* *g*ₜ/(√(*v*ₜ) + *ε*). Geçmişi unutur; ama *v*₀ = 0 yüzünden ilk adımlar *η*/√(1 − *ρ*) kadar büyüktür.

#### 3. Adam: iki moment

Kingma ve Ba (2015) iki fikri birleştirdi: momentum (Konu 2) yön için, RMSProp ölçek için. İki üstel ortalama tutar:

![Formül: m_t = \beta_1\, m_{t-1} + (1-\beta_1)\, g_t \qquad\text{(birinci moment: gradyanın ortalaması)}](gorsel/k3-form-06.png)

![Formül: v_t = \beta_2\, v_{t-1} + (1-\beta_2)\, g_t^2 \qquad\text{(ikinci moment: gradyan karesinin ortalaması)}](gorsel/k3-form-07.png)

İkisi de 0 ile başlar: *m*₀ = 0, *v*₀ = 0. Sonra bias düzeltmesi uygulanır ve güncelleme yapılır:

![Formül: \hat{m}_t = \frac{m_t}{1-\beta_1^{\,t}}, \qquad \hat{v}_t = \frac{v_t}{1-\beta_2^{\,t}}](gorsel/k3-form-08.png)

![Formül: \theta_t = \theta_{t-1} - \eta\,\frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}](gorsel/k3-form-09.png)

![Adam güncelleme akış şeması](gorsel/k3-sek-03.png)

*Şekil 3. Adam'ın bir adımı. Üst kol yönü (momentum), alt kol ölçeği (RMSProp) tahmin eder. İkisi de bias düzeltmesinden geçer, sonra bölünür.*

Terim "moment" şundan gelir: *E*[*g*] birinci moment, *E*[*g*²] ikinci momenttir (merkezsiz). *m*ₜ, *E*[*g*]'nin; *v*ₜ, *E*[*g*²]'nin tahminidir.

#### 4. Bias düzeltmesinin tam türetmesi

Sorun: *m*₀ = *v*₀ = 0 ile başlıyoruz. İlk adımlarda *m*ₜ ve *v*ₜ gerçek değerlerinden küçüktür (sıfıra doğru "eğilimli", biased). Ne kadar küçük olduklarını hesaplayalım.

![Türetme kartı: 4. Bias düzeltmesinin tam türetmesi](gorsel/k3-tur-02.png)

*Türetme kartı: Bias düzeltmesinin tam türetmesi (adımlar numaralı).*

Zamanla değişen gradyan için tam eşitlik bozulur. 2. adımda *E*[*g*ᵢ] yerine *E*[*g*ₜ] + (*E*[*g*ᵢ] − *E*[*g*ₜ]) yaz ve toplamı ikiye ayır:

![Formül: E[m_t] = (1-\beta^t)\,E[g_t] + \zeta, \qquad \zeta = (1-\beta)\sum_{i=1}^{t}\beta^{\,t-i}\,\big(E[g_i] - E[g_t]\big)](gorsel/k3-form-10.png)

Gradyan durağansa *ζ* = 0 olur. Değilse *ζ*, eski adımlardaki ortalamanın bugünkünden farkının ağırlıklı toplamıdır. Kingma ve Ba (Bölüm 3) türetmeyi *v*ₜ için yapar ve *m*ₜ için "tamamen benzer" der. Onlara göre *β*, çok eski gradyanlara küçük ağırlık verecek biçimde seçilirse *ζ* küçük kalır.

> **Sonuç: bias düzeltmesi.** *E*[*m*ₜ] = (1 − *β*₁ᵗ) *E*[*g*] ve *E*[*v*ₜ] = (1 − *β*₂ᵗ) *E*[*g*²]. Bu yüzden *m̂*ₜ = *m*ₜ/(1 − *β*₁ᵗ) ve *v̂*ₜ = *v*ₜ/(1 − *β*₂ᵗ) yansızdır. *t* büyüdükçe *β*ᵗ → 0 ve düzeltme kaybolur.

![Bias düzeltme çarpanları 1 eksi beta üzeri t](gorsel/k3-sek-04.png)

*Şekil 4. Bias düzeltmesinin bölen çarpanları. β₁ = 0,9 için düzeltme yaklaşık 40 adımda biter. β₂ = 0,999 için binlerce adım sürer: t = 1000'de v hâlâ gerçek değerin yalnız %63'ünü taşır.*

Şekil 4'ün anlamı: *β*₂ = 0,999 ile *v*ₜ binlerce adım boyunca eksik kalır. Düzeltme olmasaydı ilk binlerce adımda √(*v*ₜ) gerçekten küçük kalır, adım büyük çıkardı. RMSProp'taki başlangıç sorunu tam olarak budur.

#### 5. İlk adımın büyüklüğü neden *η*?

*t* = 1 için: *m*₁ = (1 − *β*₁) *g*₁ ve *v*₁ = (1 − *β*₂) *g*₁². Düzeltme:

![Formül: \hat{m}_1 = \frac{(1-\beta_1)\,g_1}{1-\beta_1} = g_1, \qquad \hat{v}_1 = \frac{(1-\beta_2)\,g_1^2}{1-\beta_2} = g_1^2](gorsel/k3-form-11.png)

Güncelleme:

![Formül: \Delta\theta_1 = -\eta\,\frac{g_1}{\sqrt{g_1^2} + \epsilon} = -\eta\,\frac{g_1}{|g_1| + \epsilon} = -\eta\,\mathrm{sign}(g_1)\,\frac{|g_1|}{|g_1|+\epsilon}](gorsel/k3-form-12.png)

|*g*₁| ≫ *ε* ise son çarpan 1'e çok yakındır ve adım tam olarak *η* büyüklüğündedir, yönü gradyanın işaretidir. Gradyan 10⁻³ da olsa 10³ da olsa aynıdır (kodun 2. bölümü). Düzeltme olmasaydı adım *η* (1 − *β*₁)/√(1 − *β*₂) olurdu: 0,1/√(0,001) ≈ 3,16 kat büyük.

Gradyan sabit kalırsa (*g*ₜ = *g* her adımda) *m̂*ₜ = *g* ve *v̂*ₜ = *g*² olur; adım her zaman *η*'dır. Gradyan gürültülüyse ve ortalaması sıfırsa *m̂*ₜ küçülür (pozitif ve negatif gradyanlar birbirini götürür), √(*v̂*ₜ) ise büyük kalır. Adım *η*'dan çok küçük olur. Yani oran |*m̂*ₜ|/√(*v̂*ₜ), "sinyal gürültü oranı" gibi davranır. Kingma ve Ba (Bölüm 2.1) bu oranı terimi biraz esneterek "SNR" diye adlandırır; en iyi noktaya yaklaştıkça SNR sıfıra iner ve adımlar kendiliğinden küçülür.

**Adım her zaman *η*'nın altında mı?** Hayır; yalnız yaklaşık olarak. Makale (Bölüm 2.1, *ε* = 0 alarak) etkin adım Δₜ = *η* *m̂*ₜ/√(*v̂*ₜ) için iki üst sınır verir:

![Formül: |\Delta_t| \le \eta\,\frac{1-\beta_1}{\sqrt{1-\beta_2}} \;\;\text{eğer } (1-\beta_1) > \sqrt{1-\beta_2}, \qquad |\Delta_t| \le \eta \;\;\text{öteki durumda.}](gorsel/k3-form-13.png)

Varsayılanlarda 1 − *β*₁ = 0,1 ve √(1 − *β*₂) ≈ 0,0316 olduğu için birinci durum geçerlidir; kötü durum sınırı 3,16 *η*'dır. Makaleye göre bu durum yalnız en uç seyreklikte oluşur: gradyan şimdiki adım dışında bütün adımlarda sıfırsa. O zaman büyük *t* için *m̂*ₜ ≈ 0,1 *g*, √(*v̂*ₜ) ≈ 0,0316|*g*| ve adım 3,16 *η* olur. Daha olağan durumlarda |*E*[*g*]|/√(*E*[*g*²]) ≤ 1 olduğu için adım *η* civarında ya da altında kalır. Makale bunu, *η*'nın parametre uzayında bir "güven bölgesi" çizmesi diye yorumlar.

> **Sonuç: ilk adım.** Δ*θ*₁ = −*η* *g*₁/(|*g*₁| + *ε*) ≈ −*η* sign(*g*₁). Her parametre ilk adımda gradyan ölçeğinden bağımsız olarak *η* kadar hareket eder.

#### 6. *ε*'un rolü

- **Sıfıra bölmeyi önler.** Bir parametrenin gradyanı uzun süre tam sıfırsa (ör. hiç etkinleşmemiş bir ReLU'ya bağlı ağırlık) *v̂*ₜ = 0 olur. *ε* olmasa 0/0 çıkar.
- **Çok küçük *v̂*'yi sınırlar.** √(*v̂*ₜ) ≪ *ε* ise adım *η* *m̂*ₜ/*ε* olur; bu, *m̂*ₜ/√(*v̂*ₜ) oranından çok daha küçüktür. Yani çok küçük gradyanlı parametrelerde ölçek normalizasyonu *ε* ile kesilir.
- **Büyük *ε* Adam'ı SGD+momentum'a yaklaştırır.** *ε* ≫ √(*v̂*) ise adım (*η*/*ε*) *m̂*ₜ olur: momentumlu SGD, öğrenme oranı *η*/*ε*.
- **Varsayılan 10⁻⁸.** Bazı kurulumlarda 10⁻⁶ ya da 10⁻⁵ kullanılır. Yarım duyarlıkta (float16) 10⁻⁸ sıfıra yuvarlanır (en küçük pozitif float16 yaklaşık 6×10⁻⁸). Bu yüzden eniyileyici durumu (*m*, *v*) genellikle float32 tutulur. Ayrıntısı Ders 3.6'da.

İşlem sırasına dikkat: *ε* kareköke girmez, √(*v̂*ₜ)'ye eklenir. Makaledeki gibi (Algoritma 1) ve PyTorch'taki gibi: *m̂*ₜ/(√(*v̂*ₜ) + *ε*). Makale Bölüm 2'nin sonunda daha hızlı bir hesap sırası da verir: *η*ₜ = *η* √(1 − *β*₂ᵗ)/(1 − *β*₁ᵗ) ve *θ*ₜ = *θ*ₜ₋₁ − *η*ₜ *m*ₜ/(√(*v*ₜ) + *ε̂*). Bu sürümde *ε̂* düzeltilmemiş √(*v*ₜ)'ye eklenir; aynı sonucu vermesi için *ε̂* = *ε*√(1 − *β*₂ᵗ) olmalıdır. Sabit *ε̂* ile iki sürüm yalnız *ε* mertebesinde ayrışır.

#### 7. Gradyan ölçeğine değişmezlik

Kaybı *c* > 0 sabitiyle çarpalım: *L*′ = *cL*. Her gradyan *g*ₜ′ = *c* *g*ₜ olur. Adım adım:

![Türetme kartı: 7. Gradyan ölçeğine değişmezlik](gorsel/k3-tur-03.png)

*Türetme kartı: Gradyan ölçeğine değişmezlik (adımlar numaralı).*

Aynı argüman her koordinata ayrı bir *c*ᵢ için de çalışır. SGD'de adım *c* ile orantılıdır; kaybı 1000 ile çarpmak öğrenme oranını 1000 kat büyütmekle aynıdır. Adam'da değişmez. Kodun 3. bölümü bunu ölçer. Sınır: *ε* ihmal edilemeyecek kadar büyükse (gradyanlar *ε* mertebesindeyse) değişmezlik bozulur. Ayrıca adım *parametrenin kendi birimindedir*: *η* mutlak bir sayıdır. Parametrenin tipik büyüklüğü 10⁻³ ise *η* = 10⁻³ onu tamamen değiştirir.

> **Sonuç: ölçek değişmezliği.** *g* → *c* *g* (*c* > 0) altında *m̂*/(√(*v̂*) + *ε*) değişmez (*ε* ihmal edilirse). Adam'ın adımı gradyanın ölçeğine değil, işaretine ve tutarlılığına bağlıdır.

#### 8. Varsayılan hiperparametreler

![Tablo](gorsel/k3-tab-01.png)

Bu değerler Adam makalesinin önerisidir ve PyTorch'ta `torch.optim.Adam` varsayılanıdır. Bazı büyük model eğitimlerinde *β*₂ = 0,95 kullanılır (pencere 20 adım): 1000 adımlık ortalama ani gradyan sıçramalarına geç tepki verir. Adam, parametre başına iki ek tensör tutar (*m* ve *v*). float32 için parametre başına 8 bayt ek bellek ister.

### Elle örnek: 3 adım Adam

Fonksiyon: *f*(*θ*) = *θ*²; gradyanı *g* = 2*θ*. Başlangıç *θ*₀ = 1. Hiperparametreler: *η* = 0,1, *β*₁ = 0,9, *β*₂ = 0,999. *ε* (10⁻⁸) ihmal edildi; etkisi 10⁻⁷ mertebesindedir.

**Adım 1 (*t* = 1).**

- *g*₁ = 2·1 = 2.
- *m*₁ = 0,9·0 + 0,1·2 = 0,2.
- *v*₁ = 0,999·0 + 0,001·2² = 0,004.
- Düzeltme bölenleri: 1 − 0,9¹ = 0,1; 1 − 0,999¹ = 0,001.
- *m̂*₁ = 0,2/0,1 = 2; *v̂*₁ = 0,004/0,001 = 4; √(*v̂*₁) = 2.
- Adım: 0,1·2/2 = 0,1. *θ*₁ = 1 − 0,1 = 0,9. (SGD *η* = 0,1 ile 1 − 0,1·2 = 0,8 olurdu.)

**Adım 2 (*t* = 2).**

- *g*₂ = 2·0,9 = 1,8.
- *m*₂ = 0,9·0,2 + 0,1·1,8 = 0,18 + 0,18 = 0,36.
- *v*₂ = 0,999·0,004 + 0,001·1,8² = 0,003996 + 0,00324 = 0,007236.
- Bölenler: 1 − 0,9² = 0,19; 1 − 0,999² = 0,001999.
- *m̂*₂ = 0,36/0,19 = 1,894737; *v̂*₂ = 0,007236/0,001999 = 3,619810; √(*v̂*₂) = 1,902580.
- Adım: 0,1·1,894737/1,902580 = 0,099588. *θ*₂ = 0,9 − 0,099588 = 0,800412.

**Adım 3 (*t* = 3).**

- *g*₃ = 2·0,800412 = 1,600824.
- *m*₃ = 0,9·0,36 + 0,1·1,600824 = 0,484082.
- *v*₃ = 0,999·0,007236 + 0,001·1,600824² = 0,009791.
- Bölenler: 1 − 0,9³ = 0,271; 1 − 0,999³ = 0,002997.
- *m̂*₃ = 1,786282; *v̂*₃ = 3,267067; √(*v̂*₃) = 1,807503.
- Adım: 0,098826. *θ*₃ = 0,800412 − 0,098826 = 0,701586.

Özet tablo (ondalık ayracı virgül; değerler kodla üretildi):

![Tablo](gorsel/k3-tab-02.png)

**Gözlem 1.** Üç adımda da adım büyüklüğü *η* = 0,1'e çok yakın (0,100000, 0,099588, 0,098826). Gradyan 2'den 1,6'ya düştü ama adım neredeyse sabit kaldı. Çünkü *m̂*/√(*v̂*) oranı 1'e yakındır. SGD'de adım *ηg* olurdu; kendi yolunda 0,2; 0,16; 0,128 diye gradyanla birlikte küçülürdü.

**Gözlem 2.** Bias düzeltmesiz adım *η* *m*ₜ/√(*v*ₜ) şu değerlere çıkar: 0,316228, 0,423207, 0,489212. Yani 3 ila 5 kat büyük. Düzeltme ilk adımları sakinleştirir.

**Gözlem 3.** *θ* neredeyse doğrusal iner: 1 → 0,9 → 0,8 → 0,7. SGD ise üstel iner: 1 → 0,8 → 0,64 → 0,512. Adam gradyan küçülürken adımı küçültmez; çünkü adım gradyanın büyüklüğüne değil *m̂*/√(*v̂*) oranına bağlıdır ve gradyanın işareti değişmedikçe bu oran 1'e yakın kalır. Sabit *η* ile Adam çözümün çevresinde salınabilir. Bu yüzden öğrenme oranı çizelgesi gerekir (Konu 5).

### Kod: sıfırdan

Aşağıdaki dosya SGD, AdaGrad, RMSProp ve Adam'ı NumPy ile yazar; hepsi aynı `step(theta, g)` arayüzünü kullanır. Her bölüm derste gösterilen bir sonucu ölçer. Kod bu makinede çalıştırıldı.

```
import numpy as np


class SGD:
    """Düz gradyan inişi: theta <- theta - lr * g"""
    def __init__(self, lr):
        self.lr = lr

    def step(self, theta, g):
        return theta - self.lr * g


class AdaGrad:
    """G_t = G_{t-1} + g^2 ;  theta <- theta - lr * g / (sqrt(G_t) + eps)"""
    def __init__(self, lr, eps=1e-8):
        self.lr, self.eps = lr, eps
        self.G = None

    def step(self, theta, g):
        if self.G is None:
            self.G = np.zeros_like(theta)       # toplam kare gradyan, 0'dan başlar
        self.G = self.G + g * g                 # eski gradyanlar hiç unutulmaz
        return theta - self.lr * g / (np.sqrt(self.G) + self.eps)


class RMSProp:
    """v_t = rho*v + (1-rho)*g^2 ;  theta <- theta - lr * g / (sqrt(v_t) + eps)"""
    def __init__(self, lr, rho=0.9, eps=1e-8):
        self.lr, self.rho, self.eps = lr, rho, eps
        self.v = None

    def step(self, theta, g):
        if self.v is None:
            self.v = np.zeros_like(theta)
        self.v = self.rho * self.v + (1 - self.rho) * g * g   # g^2'nin üstel ortalaması
        return theta - self.lr * g / (np.sqrt(self.v) + self.eps)


class Adam:
    """Adam: birinci moment m, ikinci moment v, ikisi için bias düzeltmesi."""
    def __init__(self, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.m = None
        self.v = None
        self.t = 0                                            # adım sayacı (1'den başlar)

    def step(self, theta, g):
        if self.m is None:
            self.m = np.zeros_like(theta)
            self.v = np.zeros_like(theta)
        self.t += 1
        self.m = self.b1 * self.m + (1 - self.b1) * g         # g'nin üstel ortalaması
        self.v = self.b2 * self.v + (1 - self.b2) * g * g     # g^2'nin üstel ortalaması
        m_hat = self.m / (1 - self.b1 ** self.t)              # bias düzeltmesi (birinci moment)
        v_hat = self.v / (1 - self.b2 ** self.t)              # bias düzeltmesi (ikinci moment)
        return theta - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


def egit(opt, grad_fn, theta0, adim):
    """Eniyileyiciyi 'adim' kez çalıştırır; yörüngeyi (adim+1, d) dizisi olarak döndürür."""
    theta = np.array(theta0, dtype=float)
    yol = [theta.copy()]
    for _ in range(adim):
        theta = opt.step(theta, grad_fn(theta))
        yol.append(theta.copy())
    return np.array(yol)


# Kötü koşullu ikinci dereceden yüzey: f(x, y) = 0.5 * (10 x^2 + 0.1 y^2)
H = np.array([10.0, 0.1])

def f(p):
    return 0.5 * np.sum(H * p * p)

def grad_f(p):
    return H * p


if __name__ == "__main__":
    np.set_printoptions(precision=6, suppress=True)

    print("=== 1. Elle örnek: f(theta) = theta^2, theta0 = 1, lr = 0.1, 3 adım ===")
    opt = Adam(lr=0.1)
    theta = np.array([1.0])
    for t in range(1, 4):
        g = 2 * theta                       # f'(theta) = 2 theta
        theta = opt.step(theta, g)
        print(f"t={t}  g={g[0]:.6f}  m={opt.m[0]:.6f}  v={opt.v[0]:.6f}  theta={theta[0]:.6f}")

    print("\n=== 2. İlk adımın büyüklüğü gradyan ölçeğine bağlı değil ===")
    for c in [1e-3, 1.0, 1e3]:
        opt = Adam(lr=0.1)
        yeni = opt.step(np.array([1.0]), np.array([c]))
        print(f"g = {c:g}  ->  adım = {1.0 - yeni[0]:.8f}")

    print("\n=== 3. Ölçek değişmezliği: kaybı 1000 ile çarp ===")
    y1 = egit(Adam(lr=0.05), grad_f, [1.0, 4.0], 200)
    y2 = egit(Adam(lr=0.05), lambda p: 1000.0 * grad_f(p), [1.0, 4.0], 200)
    y3 = egit(SGD(lr=0.01), grad_f, [1.0, 4.0], 200)
    y4 = egit(SGD(lr=0.01), lambda p: 1000.0 * grad_f(p), [1.0, 4.0], 20)
    print("Adam, normal kayıp, adım 200 :", y1[-1])
    print("Adam, 1000 x kayıp, adım 200 :", y2[-1])
    print("Adam iki yörünge arasındaki en büyük fark:", np.abs(y1 - y2).max())
    print("SGD, normal kayıp, adım 200  :", y3[-1])
    print("SGD, 1000 x kayıp, adım 20   :", y4[-1], "(patladı)")

    print("\n=== 4. Kötü koşullu yüzeyde karşılaştırma (200 adım, başlangıç (1, 4)) ===")
    for ad, opt in [("SGD   lr=0.18", SGD(0.18)),
                    ("AdaGrad lr=0.5", AdaGrad(0.5)),
                    ("RMSProp lr=0.05", RMSProp(0.05)),
                    ("Adam lr=0.05", Adam(0.05))]:
        yol = egit(opt, grad_f, [1.0, 4.0], 200)
        print(f"{ad:16s} son nokta = {yol[-1]}   f = {f(yol[-1]):.3e}")

    print("\n=== 5. AdaGrad neden durur: ilk gradyan 10, sonra hep 0.1 ===")
    opt = AdaGrad(lr=1.0)
    taze = AdaGrad(lr=1.0)                  # karşılaştırma: ilk gradyanı hiç görmemiş AdaGrad
    theta = np.array([0.0])
    theta2 = np.array([0.0])
    for t in range(1, 10001):
        g = np.array([10.0 if t == 1 else 0.1])
        yeni = opt.step(theta, g)
        yeni2 = taze.step(theta2, np.array([0.1]))   # her adımda g = 0.1
        if t in (1, 2, 10, 100, 1000, 10000):
            print(f"t={t:5d}  adım = {abs(yeni[0] - theta[0]):.6f}   (ilk gradyan 0.1 olsaydı: {abs(yeni2[0] - theta2[0]):.6f})")
        theta, theta2 = yeni, yeni2

    print("\n=== 6. RMSProp'un ilk adımı: lr / sqrt(1 - rho) ===")
    for rho in [0.9, 0.99]:
        opt = RMSProp(lr=1.0, rho=rho)
        yeni = opt.step(np.array([0.0]), np.array([0.5]))
        print(f"rho = {rho}: ilk adım = {abs(yeni[0]):.4f}   (beklenen {1 / np.sqrt(1 - rho):.4f})")
```

Beklenen çıktı (gerçek çıktı):

```
=== 1. Elle örnek: f(theta) = theta^2, theta0 = 1, lr = 0.1, 3 adım ===
t=1  g=2.000000  m=0.200000  v=0.004000  theta=0.900000
t=2  g=1.800000  m=0.360000  v=0.007236  theta=0.800412
t=3  g=1.600824  m=0.484082  v=0.009791  theta=0.701586

=== 2. İlk adımın büyüklüğü gradyan ölçeğine bağlı değil ===
g = 0.001  ->  adım = 0.09999900
g = 1  ->  adım = 0.10000000
g = 1000  ->  adım = 0.10000000

=== 3. Ölçek değişmezliği: kaybı 1000 ile çarp ===
Adam, normal kayıp, adım 200 : [0.000028 0.002597]
Adam, 1000 x kayıp, adım 200 : [0.000028 0.002597]
Adam iki yörünge arasındaki en büyük fark: 6.7256234248525e-08
SGD, normal kayıp, adım 200  : [0.       3.274595]
SGD, 1000 x kayıp, adım 20   : [8.179069e+39 0.000000e+00] (patladı)

=== 4. Kötü koşullu yüzeyde karşılaştırma (200 adım, başlangıç (1, 4)) ===
SGD   lr=0.18    son nokta = [0.       0.105769]   f = 5.594e-04
AdaGrad lr=0.5   son nokta = [0.       0.000185]   f = 1.703e-09
RMSProp lr=0.05  son nokta = [0.024665 0.052897]   f = 3.182e-03
Adam lr=0.05     son nokta = [0.000028 0.002597]   f = 3.412e-07

=== 5. AdaGrad neden durur: ilk gradyan 10, sonra hep 0.1 ===
t=    1  adım = 1.000000   (ilk gradyan 0.1 olsaydı: 1.000000)
t=    2  adım = 0.010000   (ilk gradyan 0.1 olsaydı: 0.707107)
t=   10  adım = 0.009996   (ilk gradyan 0.1 olsaydı: 0.316228)
t=  100  adım = 0.009951   (ilk gradyan 0.1 olsaydı: 0.100000)
t= 1000  adım = 0.009535   (ilk gradyan 0.1 olsaydı: 0.031623)
t=10000  adım = 0.007071   (ilk gradyan 0.1 olsaydı: 0.010000)

=== 6. RMSProp'un ilk adımı: lr / sqrt(1 - rho) ===
rho = 0.9: ilk adım = 3.1623   (beklenen 3.1623)
rho = 0.99: ilk adım = 10.0000   (beklenen 10.0000)
```

Çıktıyı oku.

- **1. bölüm** elle örnekle birebir aynıdır: *θ*₃ = 0,7016.
- **2. bölüm:** gradyan 10⁻³ ya da 10³ olsun, ilk adım 0,1'dir (*η*). 10⁻³ için fark 10⁻⁶ mertebesinde: *ε* etkisi.
- **3. bölüm:** kayıp 1000 ile çarpılınca Adam yörüngesi değişmedi (fark 10⁻⁷; *ε* etkisi). SGD aynı öğrenme oranıyla patladı.
- **4. bölüm:** bu tek yüzeyde AdaGrad en küçük kaybı verdi; yüzey dışbükey ve sabit olduğu için bu beklenir. Adam SGD'den ve RMSProp'tan iyi. Sonuç öğrenme oranlarına duyarlıdır; sıralama genel bir kural değildir.
- **5. bölüm:** ilk gradyan 10 ise adım 0,01'de takılır; ilk gradyan 0,1 olsaydı adım 1/√*t* ile inerdi (*t* = 100'de 0,1; *t* = 10000'de 0,01). Adım 2'de 70 kat fark var.
- **6. bölüm:** RMSProp'un ilk adımı *η*/√(1 − *ρ*) çıktı.

![Eniyileyicilerin kayıp eğrileri](gorsel/k3-sek-05.png)

*Şekil 5. Aynı yüzeyde kayıp düşüşü (başlangıç (1, 4), 200 adım). RMSProp sabit öğrenme oranında son noktada salınır; Adam daha düzgün iner. Bu tek bir 2 boyutlu örnektir; derin ağlar için kanıt değildir.*

**PyTorch karşılığı.** Bu makinede çalıştırıldı (PyTorch 2.15, CPU).

```
import torch
model = torch.nn.Linear(10, 1)
# Adam: lr, betas, eps makaledeki varsayılanlarla aynıdır
opt = torch.optim.Adam(model.parameters(), lr=1e-3, betas=(0.9, 0.999), eps=1e-8)
# RMSProp: PyTorch'ta alpha = rho; varsayılan alpha=0.99, lr=0.01
opt2 = torch.optim.RMSprop(model.parameters(), lr=1e-2, alpha=0.99, eps=1e-8)
# AdaGrad
opt3 = torch.optim.Adagrad(model.parameters(), lr=1e-2)
```

Doğrulama: yukarıdaki sıfırdan `Adam`, `RMSProp` ve `AdaGrad` sınıfları, Şekil 1'deki yüzeyde 50 adım boyunca `torch.optim.Adam`, `RMSprop(alpha=0.9)` ve `Adagrad(eps=1e-8)` ile float64'te karşılaştırıldı. En büyük fark sırasıyla 3×10⁻¹⁶, 0 ve 2×10⁻¹⁸ çıktı. Not: PyTorch'ta `Adagrad` varsayılan `eps` değeri 10⁻¹⁰, `RMSprop` varsayılanı `alpha=0.99`, `lr=0.01` ve `eps=1e-8`; bu dersin kodu `AdaGrad` için 10⁻⁸ kullanır.

### Sık yapılan hatalar

**Hata 1: bias düzeltmesini unutmak.** Belirti: eğitimin ilk yüzlerce adımında kayıp sıçrar. Neden: *v*ₜ eksik; adım *η*'dan 3 kat büyük. Düzeltme: *m̂*ₜ ve *v̂*ₜ kullan; *t* sayacı *1'den* başlasın (*t* = 0 ile 1 − *β*⁰ = 0 olur ve sıfıra bölünür).

**Hata 2: Adam'a SGD'nin öğrenme oranını vermek.** Belirti: kayıp ilk adımda patlar ya da hiç düşmez. Neden: SGD'de adım *ηg*; Adam'da adım ≈ *η*. SGD için 0,1 tipikse Adam için 10⁻³ ya da 10⁻⁴ tipiktir. Düzeltme: Adam'da 10⁻³ ile başla.

**Hata 3: \(\epsilon\)'u kareköke sokmak.** Belirti: kendi yazdığın Adam, PyTorch'unkinden farklı sonuç verir. Neden: √(*v̂* + *ε*) ile √(*v̂*) + *ε* farklıdır; ikincisi makaledeki ve PyTorch'taki biçimdir. Düzeltme: *m̂*/(√(*v̂*) + *ε*) yaz.

**Hata 4: Adam'ın her problemde SGD'den iyi olduğunu varsaymak.** Belirti: Adam eğitim kaybını hızlı düşürür ama doğrulama başarımı SGD+momentum'dan düşük kalır. Neden: bu görüntü işlemede sık gözlenen bir deneyimdir; kesin bir yasa değildir ve ayara çok bağlıdır. Düzeltme: iki eniyileyiciyi de aynı ayar çabasıyla dene.

**Hata 5: Adam ile L2'yi aynı sanmak.** Belirti: `weight_decay` verdin, ama ağırlıklar beklediğin gibi küçülmüyor. Neden: L2 terimi gradyana girer ve √(*v̂*) ile bölünür. Düzeltme: Konu 4'te AdamW.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Adam, *η* = 0,01 ile çalışıyor ve ilk gradyan *g*₁ = −4. Bias düzeltmesi uygulanıyor, *ε* ihmal ediliyor. *θ* ilk adımda ne kadar değişir?

a) −0,04 azalır (adım *η* *g*)

b) +0,01 artar (adım *η* sign)

c) +0,04 artar (adım *η*|*g*|)

d) +0,003 artar (*η* çarpı 0,3)

**Soru 2.** *β*₂ = 0,999. Gradyan her adımda *g* = 2. 10. adımda *v*₁₀ ve *v̂*₁₀ kaçtır? (0,999¹⁰ ≈ 0,990045)

a) *v*₁₀ = 4,0 ve *v̂*₁₀ = 4,0 (zaten doğru)

b) *v*₁₀ = 0,04 ve *v̂*₁₀ = 0,04 (aynı kalır)

c) *v*₁₀ = 0,004 ve *v̂*₁₀ = 0,04 (10 kat)

d) *v*₁₀ ≈ 0,0398 ve *v̂*₁₀ = 4,0

**Soru 3.** AdaGrad, *η* = 1, tek parametre. Gradyanlar sırayla 3 ve 4. İkinci adımın büyüklüğü kaçtır? (*ε* ihmal)

a) 4/5 = 0,8

b) 4/4 = 1,0

c) 4/√4 = 2,0

d) 4/7 ≈ 0,57

**Soru 4.** Bir eğitimde kaybı 100 ile çarpıyorsun (başka hiçbir şeyi değiştirmeden). *ε* ihmal edilebilir. Hangisi doğrudur?

a) İki eniyileyicinin adımı da 100 kat büyür

b) Adam'ın adımı 100 kat büyür, SGD'ninki aynı kalır

c) Adam'ın adımı aynı kalır, SGD'ninki 100 kat büyür

d) İkisinin de adımı aynı kalır; ölçek etkisizdir

**Soru 5.** RMSProp, *ρ* = 0,99, *η* = 0,001, *v*₀ = 0, bias düzeltmesi yok. İlk gradyan *g*₁ = 0,5. İlk adımın büyüklüğü yaklaşık kaçtır?

a) 0,001 (yani *η*)

b) 0,01 (yani *η*/√(1 − *ρ*))

c) 0,0005 (yani *η* *g*)

d) 0,1 (yani *η*/(1 − *ρ*))

### Kendin yap

1. **Kaynağa bakmadan yaz.** Adam'ı `step(theta, g)` arayüzüyle sıfırdan yaz. *f*(*θ*) = *θ*², *θ*₀ = 1, *η* = 0,1 ile 3 adım çalıştır. Beklenen: *θ*₃ ≈ 0,7016, *θ*₁ = 0,9. Sonra kendi sonucunu tablodaki değerlerle karşılaştır.
2. **Bozup ölç.** (a) Bias düzeltmesini kaldır; ilk 10 adımın büyüklüğünü düzeltmeli sürümle karşılaştır. (b) *β*₂'yi 0,9, 0,99, 0,999 yap; Şekil 1'deki yüzeyde 200 adım sonraki *f* değerini yaz. (c) *ε* = 10⁻⁸ yerine 1 yap ve Adam'ın SGD+momentum'a benzediğini göster (yörünge ve adım büyüklüğü).
3. **Medium yazısı.** Başlık: "Adam'ın ilk adımı neden tam olarak η? Bias düzeltmesini sıfırdan türetmek". Üç şekil fikri: (1) *m*ₜ ve *m̂*ₜ eğrileri, sabit gradyanda 1−β₁ᵗ çarpanıyla; (2) RMSProp ilk adımının *η*/√(1 − *ρ*) kat büyük olduğunu gösteren çubuk grafik, Adam ile yan yana; (3) aynı kaybı 1000 ile çarpınca SGD'nin patladığı, Adam'ın aynı kaldığı iki yörünge.

## Konu 4: Ağırlık sönümü ve AdamW

### Önce hatırla

Önceki derslerden üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Konu 3).** Adam'ın ilk adımının büyüklüğü neden yaklaşık *η*'dır?

**Soru 2 (Konu 3).** Adam'da √(*v̂*ₜ) ile bölmek ne işe yarar? Büyük gradyanlı bir parametreye ne olur?

**Soru 3 (Ders 3.1).** *n*ᵢₙ = 100, *n*ₒᵤₜ = 10 olan bir doğrusal katmanda kaç ağırlık, kaç sapma parametresi vardır?

### Neden gerekli

Ağırlıklar büyüdükçe model veriyi ezberlemeye ve girdideki küçük değişikliklere aşırı tepki vermeye yatkın olur. Büyük ağırlıklara ceza koymak (düzenlileştirme, regularization) en eski çarelerdendir. İki biçimi vardır ve ikisi sık karıştırılır:

- **L2 düzenlileştirme:** kayba *λ*/2‖*θ*‖² eklenir. Ceza kayıp fonksiyonunun parçasıdır.
- **Ağırlık sönümü (weight decay):** her adımda ağırlık doğrudan küçültülür: *θ* ← (1 − *ηλ*) *θ*. Ceza kayıpta yoktur; güncellemededir.

SGD'de ikisi tamamen aynıdır. Adam'da aynı *değildir*. Birçok kitaplıkta `weight_decay` adlı seçenek Adam'da aslında L2'dir ve beklenen sönümü vermez. Loshchilov ve Hutter (2019) bunu gösterdi ve AdamW'yi önerdi. Bugün büyük modellerin çoğu AdamW ile eğitilir.

### Sezgi

Adam'ın her adımı gradyanı √(*v̂*) ile böler. L2 terimini gradyana eklersen, sönüm de bu bölmeden geçer. Sonuç: gradyanı büyük olan parametre az, gradyanı küçük olan parametre çok sönümlenir. Oysa sönümden beklenen şey her ağırlığın aynı oranda küçülmesidir.

![Adam artı L2 ve AdamW akış karşılaştırması](gorsel/k4-sek-01.png)

*Şekil 1. Sönümün iki yolu. Üstte L2: terim gradyana girer, m ve v'den geçer ve √v̂'ye bölünür. Altta AdamW: terim moment hesabının dışında kalır ve ağırlığa doğrudan uygulanır.*

Aşağıdaki şekil bunu sayısal olarak gösterir. Yatay eksen parametrenin gradyan büyüklüğü (√(*v̂*)), dikey eksen sönüm payının çarpanıdır. AdamW'de çarpan her yerde 1'dir. Adam+L2'de 1/√(*v̂*) ile düşer.

![AdamW ve Adam artı L2 için sönüm çarpanı](gorsel/k4-sek-02.png)

*Şekil 2. Sönümün gradyan büyüklüğüne bağlılığı (λ ve θ aynı varsayılırsa). AdamW her parametreyi aynı oranda küçültür. Adam+L2'de sönüm payı 1/√v̂ ile ölçeklenir: gradyanı büyük parametre az, küçük olan çok sönümlenir. p1 ve p2 elle örnekteki iki parametredir.*

### Matematik: adım adım

#### 1. L2 düzenlileştirme ve gradyana etkisi

*L*(*θ*) asıl kayıp, *θ* ∈ ℝᵈ parametre vektörü, *λ* ≥ 0 düzenlileştirme katsayısı olsun. L2 ile yeni kayıp:

![Formül: L_{\text{reg}}(\theta) = L(\theta) + \frac{\lambda}{2}\,\|\theta\|^2 = L(\theta) + \frac{\lambda}{2}\sum_{j=1}^{d}\theta_j^2](gorsel/k4-form-01.png)

Gradyanı hesapla. Toplamdaki yalnız *j* = *i* terimi *θ*ᵢ'ye bağlıdır: (∂/∂*θ*ᵢ)(*λ*/2)*θ*ᵢ² = *λ* *θ*ᵢ. Yani:

![Formül: \nabla L_{\text{reg}}(\theta) = \nabla L(\theta) + \lambda\,\theta](gorsel/k4-form-02.png)

Eklenen terim *λθ*, ağırlığı sıfıra doğru çeker. 1/2 çarpanı türevde 2'yi götürmek için konur. (Ders 3.5'te L2'nin Gauss önsel dağılım yorumu gelecek.)

> **Sonuç: L2'nin gradyanı.** `∇L_reg = ∇L + λθ`. Ağırlıkla orantılı bir geri çekme kuvveti eklenir.

#### 2. SGD'de L2 ile ağırlık sönümü eşdeğerdir (ispat)

*g*ₜ = ∇*L*(*θ*ₜ₋₁) kayıp gradyanı olsun (mini-batch tahmini de olabilir); *t* = 1, 2, …

![Türetme kartı: 2. SGD'de L2 ile ağırlık sönümü eşdeğerdir (ispat)](gorsel/k4-tur-01.png)

*Türetme kartı: SGD'de L2 ile ağırlık sönümü eşdeğerdir (ispat) (adımlar numaralı).*

Kodun 1. bölümü bunu sayıyla doğrular: iki yörünge arasındaki fark 10⁻¹⁶ (makine yuvarlama hatası). Dikkat: eşdeğerlik için *λ*′ = *ηλ* olmalı. Yani L2 katsayısı sabitken sönüm hızı öğrenme oranıyla birlikte değişir.

**Makalenin gösterimi.** Loshchilov ve Hutter simgeleri ters yönde kullanır. Onlarda öğrenme oranı *α*, adım başına sönüm oranı *λ*'dır: *θ*ₜ₊₁ = (1 − *λ*) *θ*ₜ − *α*∇*f*ₜ(*θ*ₜ) (Denklem 1). Önerme 1'e göre bu, L2 katsayısı *λ*′ = *λ*/*α* olan L2'li SGD ile aynıdır. Bu derste ise *λ* L2 katsayısıdır (PyTorch'un `weight_decay` değeri gibi) ve adım başına sönüm *ηλ*'dır. İki ilişki aynı şeyi söyler: adım başına sönüm = öğrenme oranı × L2 katsayısı.

**Momentum ile.** Önerme 1 düz ("standard") SGD içindir. Momentumlu SGD'de L2 terimi *λθ* momentum tamponuna girer ve eski adımların sönümü de birikir. Makalenin Algoritma 1'indeki SGDW ise sönümü tampona sokmaz: *m*ₜ = *β*₁*m*ₜ₋₁ + *c*ₜ *α* *g*ₜ, *θ*ₜ = *θ*ₜ₋₁ − *m*ₜ − *c*ₜ*λ* *θ*ₜ₋₁. Burada *c*ₜ çizelge çarpanıdır (Konu 5; makale bunu *η*ₜ ile gösterir, biz *η*'yı öğrenme oranına ayırdığımız için *c*ₜ yazıyoruz). Momentumlu SGD'de iki biçim yalnız yaklaşık olarak aynıdır. PyTorch'un `torch.optim.SGD(weight_decay=...)` seçeneği L2 biçimidir.

> **Sonuç: SGD eşdeğerliği.** Düz SGD'de ∇*L* + *λθ* ile adım atmak, *θ* ← (1 − *ηλ*)*θ* − *η*∇*L* ile aynıdır. Ağırlık sönümü katsayısı *ηλ*'dır.

#### 3. Adam'da neden eşdeğer değil

Adam+L2: gradyan yerine *g̃*ₜ = *g*ₜ + *λθ*ₜ₋₁ kullanılır. Bu, *m* ve *v* hesabına girer (Şekil 1, üst satır).

![Türetme kartı: 3. Adam'da neden eşdeğer değil](gorsel/k4-tur-02.png)

*Türetme kartı: Adam'da neden eşdeğer değil (adımlar numaralı).*

Bu sonuç makalenin ana gözlemidir (Önerme 2): ön koşullandırıcısı birim matrisin katı olmayan (*M*ₜ ≠ *kI*) bir eniyileyicide, ağırlık sönümüyle aynı adımları veren bir L2 katsayısı *λ*′ yoktur. Adam'da *M*ₜ köşegendir ve köşegeni 1/(√(*v̂*ₜ) + *ε*)'dur; bu yüzden Önerme 2 Adam'a uygulanır. Makalenin yorumu: gradyanı büyük olan ağırlıklar L2'de, ağırlık sönümüne göre daha az düzenlenir. Önerme 3 bunu sabit ön koşullandırıcı *M* = diag(*s*)⁻¹ için kesinleştirir: o durumda ağırlık sönümü, her koordinatı √(*s*ᵢ) ile ölçeklenmiş bir L2 cezasına eşittir. Gerçek Adam'da *s* her adımda değiştiği için Önerme 3 yalnız sezgi verir.

> **Sonuç: Adam'da fark.** Adam+L2'de sönüm *ηλθ*/(√(*v̂*′) + *ε*) olur: gradyanı büyük parametrede zayıf, küçük parametrede güçlü. Düz sönüm *ηλθ* her parametrede aynıdır.

#### 4. AdamW güncellemesi

Çözüm: sönümü gradyandan ayır. Moment hesabına yalnız kayıp gradyanı girer; sönüm ağırlığa doğrudan uygulanır:

![Formül: \theta_t = \theta_{t-1} - \eta\left(\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon} + \lambda\,\theta_{t-1}\right) = (1-\eta\lambda)\,\theta_{t-1} - \eta\,\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}](gorsel/k4-form-03.png)

Burada *m̂*ₜ, *v̂*ₜ yalnız *g*ₜ'den hesaplanır (*λθ* yok). İkinci eşitlik, parantezi dağıtıp *θ*ₜ₋₁'i toplamaktan çıkar. PyTorch'un `torch.optim.AdamW` sınıfı bu biçimi uygular: önce `p.mul_(1 - lr * weight_decay)`, sonra Adam adımı. Sönüm adımı *v̂*'ye bağlı olmadığı için her koordinat aynı oranda küçülür (Şekil 1, alt satır).

Bir yan sonuç: L2 + Adam'da *λ*'nın en iyi değeri öğrenme oranına ve gradyan ölçeğine bağlıdır. AdamW'de *λ* ve *η* daha az birbirine bağlıdır; makale bunu önemli bir kazanç olarak sunar. PyTorch'ta sönüm hızı lr·wd olduğundan, öğrenme oranı çizelgesi (Konu 5) sönümü de ölçekler.

**Makaledeki AdamW ile PyTorch'taki AdamW aynı değildir.** Makalenin Algoritma 2'si (12. satır) şöyledir:

![Formül: \theta_t = \theta_{t-1} - c_t\left(\alpha\,\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon} + \lambda\,\theta_{t-1}\right)](gorsel/k4-form-04.png)

Burada *α* temel öğrenme oranı, *c*ₜ çizelge çarpanıdır (makalede *η*ₜ; sabit, azalan ya da yeniden başlayan olabilir). Sönüm *c*ₜ ile çarpılır, *α* ile çarpılmaz. PyTorch (`torch.optim.AdamW` belgesi, sürüm 2.15) ise sönümü öğrenme oranıyla çarpar: *θ*ₜ = *θ*ₜ₋₁ − *γλ* *θ*ₜ₋₁; burada *γ* = `lr`, yani çizelgeli değer (*αc*ₜ). Sonuç: adım başına sönüm makalede *c*ₜ*λ*ₘₐₖₐₗₑ, PyTorch'ta `αc_t λ_(PyTorch)`. İkisinin eşit olması için `λ_(PyTorch) = λ_(makale)/α` gerekir. İki pratik sonucu var. (1) Makaledeki *λ* değerlerini PyTorch'a doğrudan taşıma; *α*'ya böl. (2) PyTorch'ta temel `lr`'yi değiştirmek sönüm hızını da değiştirir; makalenin biçiminde değiştirmez. Bu dersin formülleri ve kodu PyTorch biçimini izler.

> **Sonuç: AdamW.** *θ*ₜ = (1 − *ηλ*) *θ*ₜ₋₁ − *η* *m̂*ₜ/(√(*v̂*ₜ) + *ε*). Sönüm moment hesabının dışındadır. PyTorch varsayılanı: `lr=1e-3`, `weight_decay=1e-2`.

#### 5. Hangi parametrelere sönüm uygulanmaz?

Yaygın uygulama: ağırlık matrislerine (boyut sayısı, yani `ndim`, en az 2 olan tensörler) sönüm uygulanır; sapmalara ve normalizasyon parametrelerine (*γ* ve *β*, Ders 3.4) uygulanmaz. Nedenleri:

- **Sapma (bias).** Doğrusal katmanda *y* = *Wx* + *b*. Girdideki değişime tepki ∂*y*/∂*x* = *W*'dir; *b* bu türevde yoktur. Yani *b* fonksiyonun girdiye duyarlılığını (karmaşıklığını) artırmaz; yalnız çıktının düzeyini kaydırır. Onu sıfıra çekmek yararlı bir kısıt getirmez, ama çıktı düzeyini bozar. Kodun 5. bölümünde *b* = 5 olması gereken bir regresyonda sapmaya sönüm uygulayınca *b* ≈ 1,95 çıktı.
- **Normalizasyon ölçeği *γ*.** *γ* başlangıçta 1'dir ve normalleştirilmiş çıktıyı ölçekler. Sıfıra çekmek katmanın çıktısını söndürür; doğal merkezi 0 değil, 1'dir. *β* sapma gibidir.
- **Sayı.** Bu parametreler toplamın küçük bir kesridir (Soru 3'teki 10'a karşı 1000 gibi). Düzenlileştirme yükünü ağırlık matrisleri taşır.
- **Gömme tabloları** için uygulamalar farklıdır; bazıları sönümler, bazıları sönümlemez. Kesin bir kural yoktur; ayar ve ablation (Ders 3.6) ile karar ver.

Normalizasyondan hemen önce gelen ağırlık matrisleri için ayrıca bir not: bu matrislerin ölçeği çıktıyı değiştirmez (ölçek değişmezliği). Orada sönüm "kapasiteyi kısmak" yerine *etkin öğrenme oranını* ayarlar. Bunu Ders 3.4'te ayrıntılı göreceğiz.

![Hangi parametrelere ağırlık sönümü uygulanır](gorsel/k4-sek-03.png)

*Şekil 3. Parametre gruplarına ayırma. Çoğu uygulamada boyut sayısı (ndim) 2'den küçük tensörlere (sapma, normalizasyon ölçek ve kaydırması) sönüm uygulanmaz. Gömme tablosu için uygulamalar farklıdır.*

Kodda gruplama iki satırdır. PyTorch'ta (`model` bir `nn.Module`; bu makinede PyTorch 2.15 ile çalıştırıldı):

```
# boyut sayısı (ndim) 2'den küçük tensörler (sapma, LayerNorm ağırlığı) sönümsüz gruba girer
decay, no_decay = [], []
for ad, p in model.named_parameters():
    if not p.requires_grad:
        continue
    (decay if p.ndim >= 2 else no_decay).append(p)

opt = torch.optim.AdamW(
    [{"params": decay, "weight_decay": 0.05},
     {"params": no_decay, "weight_decay": 0.0}],
    lr=1e-3, betas=(0.9, 0.999), eps=1e-8)
```

#### 6. Tipik değerler

![Tablo](gorsel/k4-tab-01.png)

Bunlar başlangıç noktalarıdır, kesin kural değildir; katsayıyı doğrulama kaybıyla ayarla. Sönüm hızını şu sayı belirler: *ηλ*. Kayıp gradyanı yokken ağırlık her adım (1 − *ηλ*) ile çarpılır. *n* adım sonra `(1 − ηλ)^n ≈ e^(−nηλ)`. Ağırlığın 1/*e* ≈ 0,37'sine düşmesi için gereken adım sayısı (zaman sabiti) 1/(*ηλ*)'dır. *ηλ* = 10⁻⁵ için 100 000 adım. Kodun 4. bölümü bunu ölçer.

### Elle örnek: aynı adımda Adam+L2 ile AdamW

İki parametre, ikisi de *θ* = 1. *η* = 0,1, *λ* = 0,1. Eğitimin ortasındayız; bias düzeltmesi 1'e yakın, gradyan istatistikleri şöyle (varsayım):

![Tablo](gorsel/k4-tab-02.png)

Sönüm terimi: *λθ* = 0,1·1 = 0,1. Her iki parametre için aynıdır.

#### AdamW

- Sönüm payı: *ηλθ* = 0,1·0,1·1 = 0,01. İki parametrede de.
- Adam payı: p1 için *η* *E*[*g*]/√(*E*[*g*²]) = 0,1·1/10 = 0,010000. p2 için 0,1·0,01/0,02 = 0,050000.
- Toplam adım: p1 0,020000, p2 0,060000.

#### Adam+L2

p1 için:

- *m̂*′ = *E*[*g*] + *λθ* = 1 + 0,1 = 1,1000.
- *v̂*′ = *E*[*g*²] + 2*λθE*[*g*] + (*λθ*)² = 100 + 2·0,1·1 + 0,01 = 100,2100. √(*v̂*′) = 10,010494.
- Toplam adım: *η* *m̂*′/√(*v̂*′) = 0,1·1,1000/10,010494 = 0,010988.
- Bunun sönüm payı: *ηλθ*/√(*v̂*′) = 0,01/10,010494 = 0,000999.

p2 için:

- *m̂*′ = 0,01 + 0,1 = 0,1100.
- *v̂*′ = 0,0004 + 2·0,1·0,01 + 0,01 = 0,0004 + 0,002 + 0,01 = 0,0124. √(*v̂*′) = 0,111355.
- Toplam adım: 0,1·0,1100/0,111355 = 0,098783.
- Sönüm payı: 0,01/0,111355 = 0,089803.

![Tablo](gorsel/k4-tab-03.png)

**Okuma.** AdamW iki parametreyi aynı oranda küçültür (0,01). Adam+L2'de p1'in sönümü AdamW'nin onda biri kadardır (1/√(*v̂*′) ≈ 0,1); p2'ninki neredeyse dokuz katıdır (1/√(*v̂*′) ≈ 9). İki parametre arasındaki sönüm oranı yaklaşık 90'dır. Üstelik p2'de adımın neredeyse tamamı sönümdür (0,0898 / 0,0988): küçük gradyanlı parametre kayıp yerine sönüm tarafından yönlendirilir. Bu, L2'nin Adam'da istenmeyen biçimde "gradyana göre ayarlandığını" gösterir.

Not: bu örnek tek adımdır ve istatistikler varsayımdır. Uzun eğitimde *θ* ve gradyan dağılımı değişir. Yön ve büyüklük ilişkisi yine de aynıdır.

### Kod: sıfırdan

Dosya iki sınıf yazar: `AdamL2` (sönüm gradyanın içinde) ve `AdamW` (sönüm ayrı, parametre gruplarıyla). Beş bölüm dersteki sonuçları ölçer. Kod bu makinede çalıştırıldı.

```
import numpy as np


class AdamL2:
    """Adam + L2: sönüm terimi lam*theta gradyana eklenir (PyTorch Adam(weight_decay=lam) böyle yapar)."""
    def __init__(self, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8, l2=0.0):
        self.lr, self.b1, self.b2, self.eps, self.l2 = lr, b1, b2, eps, l2
        self.m = self.v = None
        self.t = 0

    def step(self, theta, g):
        if self.m is None:
            self.m, self.v = np.zeros_like(theta), np.zeros_like(theta)
        self.t += 1
        g = g + self.l2 * theta                        # L2 gradyana girer ...
        self.m = self.b1 * self.m + (1 - self.b1) * g  # ... m ve v'ye de girer
        self.v = self.b2 * self.v + (1 - self.b2) * g * g
        m_hat = self.m / (1 - self.b1 ** self.t)
        v_hat = self.v / (1 - self.b2 ** self.t)
        return theta - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)   # ... ve sqrt(v_hat)'e bölünür


class AdamW:
    """AdamW: parametre grupları destekler. Sönüm gradyana girmez; doğrudan ağırlığa uygulanır.
    groups = [{'params': [dizi, dizi], 'weight_decay': 0.01}, {'params': [...], 'weight_decay': 0.0}]
    Diziler yerinde (in-place) güncellenir."""
    def __init__(self, groups, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8, weight_decay=1e-2):
        self.groups = []
        for g in groups:
            g = dict(g)
            g.setdefault("weight_decay", weight_decay)   # grup kendi değerini vermediyse varsayılan
            g.setdefault("lr", lr)
            self.groups.append(g)
        self.b1, self.b2, self.eps = b1, b2, eps
        self.m = [[np.zeros_like(p) for p in g["params"]] for g in self.groups]
        self.v = [[np.zeros_like(p) for p in g["params"]] for g in self.groups]
        self.t = 0

    def step(self, grads):
        """grads: gruplarla aynı sırada, dizi listelerinin listesi."""
        self.t += 1
        for gi, grp in enumerate(self.groups):
            for pi, p in enumerate(grp["params"]):
                g = grads[gi][pi]
                m, v = self.m[gi][pi], self.v[gi][pi]
                m[:] = self.b1 * m + (1 - self.b1) * g            # moment'lere yalnız kayıp gradyanı girer
                v[:] = self.b2 * v + (1 - self.b2) * g * g
                m_hat = m / (1 - self.b1 ** self.t)
                v_hat = v / (1 - self.b2 ** self.t)
                p *= 1 - grp["lr"] * grp["weight_decay"]          # 1) sönüm: theta <- (1 - lr*wd) theta
                p -= grp["lr"] * m_hat / (np.sqrt(v_hat) + self.eps)   # 2) Adam adımı


if __name__ == "__main__":
    np.set_printoptions(precision=6, suppress=True)

    print("=== 1. SGD'de L2 ile ağırlık sönümü aynı yörüngeyi verir ===")
    rng = np.random.default_rng(0)
    A = rng.normal(size=(5, 5)); A = A @ A.T + np.eye(5)       # kayıp: 0.5 x^T A x - b^T x
    b = rng.normal(size=5)
    grad = lambda x: A @ x - b
    eta, lam = 0.01, 0.1
    x1 = np.ones(5); x2 = np.ones(5)
    for _ in range(500):
        x1 = x1 - eta * (grad(x1) + lam * x1)                  # L2: gradyana lam*x eklendi
        x2 = (1 - eta * lam) * x2 - eta * grad(x2)             # sönüm: ağırlığı doğrudan küçült
    print("en büyük fark:", np.abs(x1 - x2).max())

    print("\n=== 2. Elle örnek: aynı adımda Adam+L2 ile AdamW'nin sönüm payı ===")
    eta, lam, theta = 0.1, 0.1, 1.0
    # iki parametrenin gradyan istatistikleri (varsayım): E[g] ve E[g^2]
    for ad, Eg, Eg2 in [("p1 (büyük gradyan)", 1.0, 100.0), ("p2 (küçük gradyan)", 0.01, 0.0004)]:
        m_hat = Eg + lam * theta                               # EMA doğrusal: m_hat(g + lam*theta)
        v_hat = Eg2 + 2 * lam * theta * Eg + (lam * theta) ** 2   # E[(g + lam*theta)^2]
        sönüm_l2 = eta * lam * theta / (np.sqrt(v_hat) + 1e-8)   # Adam+L2'de sönüm payı
        adim_l2 = eta * m_hat / (np.sqrt(v_hat) + 1e-8)
        sönüm_w = eta * lam * theta                            # AdamW'de sönüm payı
        adim_w = eta * Eg / (np.sqrt(Eg2) + 1e-8) + sönüm_w
        print(f"{ad}: Adam+L2 sönüm={sönüm_l2:.6f}  toplam adım={adim_l2:.6f} | AdamW sönüm={sönüm_w:.6f}  toplam adım={adim_w:.6f}")

    print("\n=== 3. Kayıp gradyanı 0 iken: yalnız sönüm (theta0=1, lr=0.01) ===")
    for lam in [0.1, 0.001]:
        opt = AdamL2(lr=0.01, l2=lam)
        th = np.array([1.0]); yol = [1.0]
        for _ in range(300):
            th = opt.step(th, np.zeros(1)); yol.append(th[0])
        print(f"Adam+L2 (lam={lam}): t=50 -> {yol[50]:.4f}  t=90 -> {yol[90]:.4f}  t=100 -> {yol[100]:.4f}")
    print("AdamW   (lam=0.1)  : t=50 ->", round((1 - 0.01 * 0.1) ** 50, 4), " t=300 ->", round((1 - 0.01 * 0.1) ** 300, 4))
    print("AdamW   (lam=0.001): t=300 ->", round((1 - 0.01 * 0.001) ** 300, 6))

    print("\n=== 4. Sönüm zaman sabiti: lr*wd = 1e-5 ===")
    print("100000 adım sonra kalan oran:", (1 - 1e-5) ** 100000, " (e^-1 =", np.exp(-1), ")")

    print("\n=== 5. Parametre grupları: doğrusal regresyon y = X w + b ===")
    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 3)); w_gercek = np.array([3.0, -2.0, 0.5]); b_gercek = 5.0
    y = X @ w_gercek + b_gercek + 0.1 * rng.normal(size=200)

    def egit(sonum_b):
        w = np.zeros(3); b = np.zeros(1)
        opt = AdamW([{"params": [w], "weight_decay": 0.5},
                     {"params": [b], "weight_decay": sonum_b}], lr=0.01)
        for _ in range(3000):
            r = X @ w + b[0] - y                          # kalıntı
            opt.step([[X.T @ r / len(y)], [np.array([r.mean()])]])   # MSE/2 gradyanları
        return w, b[0]

    for sb in [0.0, 0.5]:
        w, b0 = egit(sb)
        print(f"sapmaya sönüm={sb}:  w={w}  b={b0:.4f}   (gerçek w={w_gercek}, b={b_gercek})")
```

Beklenen çıktı (gerçek çıktı):

```
=== 1. SGD'de L2 ile ağırlık sönümü aynı yörüngeyi verir ===
en büyük fark: 1.6653345369377348e-16

=== 2. Elle örnek: aynı adımda Adam+L2 ile AdamW'nin sönüm payı ===
p1 (büyük gradyan): Adam+L2 sönüm=0.000999  toplam adım=0.010988 | AdamW sönüm=0.010000  toplam adım=0.020000
p2 (küçük gradyan): Adam+L2 sönüm=0.089803  toplam adım=0.098783 | AdamW sönüm=0.010000  toplam adım=0.060000

=== 3. Kayıp gradyanı 0 iken: yalnız sönüm (theta0=1, lr=0.01) ===
Adam+L2 (lam=0.1): t=50 -> 0.5368  t=90 -> 0.2731  t=100 -> 0.2244
Adam+L2 (lam=0.001): t=50 -> 0.5368  t=90 -> 0.2731  t=100 -> 0.2245
AdamW   (lam=0.1)  : t=50 -> 0.9512  t=300 -> 0.7407
AdamW   (lam=0.001): t=300 -> 0.997004

=== 4. Sönüm zaman sabiti: lr*wd = 1e-5 ===
100000 adım sonra kalan oran: 0.3678776017682465  (e^-1 = 0.36787944117144233 )

=== 5. Parametre grupları: doğrusal regresyon y = X w + b ===
sapmaya sönüm=0.0:  w=[ 1.814289 -1.653972  0.371642]  b=5.0179   (gerçek w=[ 3.  -2.   0.5], b=5.0)
sapmaya sönüm=0.5:  w=[ 1.845372 -1.551539 -0.404362]  b=1.9458   (gerçek w=[ 3.  -2.   0.5], b=5.0)
```

- **1. bölüm:** SGD'de iki biçim aynıdır (fark 10⁻¹⁶).
- **2. bölüm:** elle örneğin sayıları. AdamW'de iki parametrenin sönümü 0,01; Adam+L2'de 0,000999 ve 0,089803.
- **3. bölüm:** yalnız sönüm. Adam+L2 ile *λ* = 0,1 ve *λ* = 0,001 aynı yörüngeyi verir; *λ* sadeleşmiştir. 50. adımda ağırlık 0,54'e düşer. AdamW (*λ* = 0,1) 0,95'te kalır. Yani *λ* = 0,001 isteyen kişi Adam+L2 ile 0,1'in verdiği gücü alır.
- **4. bölüm:** *ηλ* = 10⁻⁵ ile 100 000 adım sonra kalan oran *e*⁻¹'e çok yakın.
- **5. bölüm:** sapmaya sönüm uygulanınca *b*, gerçek değer 5'ten 1,95'e iner. Ağırlık *w*₃ bile işaret değiştirir. Sönümsüz sapmada *b* = 5,02. Not: ağırlıklardaki güçlü sönüm (0,5) *w*'yi gerçek değerlerinden uzaklaştırır; bu ayar bilerek sert seçildi.

![Yalnız sönümle ağırlık küçülmesi](gorsel/k4-sek-04.png)

*Şekil 4. Kayıp gradyanı sıfırken (yalnız sönüm), η = 0,01. AdamW üstel ve λ'ya bağlı küçülür. Adam+L2 hızlıca küçülür ve λ = 0,1 ile λ = 0,001 aynı eğriyi verir (kesikli çizgi turuncunun üstündedir): λ'nın etkisi sadeleşmiştir.*

PyTorch karşılığı yukarıdaki parametre grubu parçasıdır. NumPy sınıfı `AdamW` aynı mantığı uygular: sönüm *p* ← *p* (1 − lr·wd), sonra Adam adımı. Doğrulama (PyTorch 2.15, float64, 30 adım; `Linear`, `LayerNorm`, `Linear` dizisi): `AdamL2`, `torch.optim.Adam(weight_decay=0.1)` ile; `AdamW` (grup: `ndim >= 2` için 0,1; diğerleri için 0), `torch.optim.AdamW` ile aynı parametre gruplarında karşılaştırıldı. En büyük fark ikisinde de 2×10⁻¹⁶. Parametre grubu kodu `[(2, 0.05), (4, 0.0)]` verdi: 2 ağırlık tensörü sönümlü, 4 sapma ve LayerNorm tensörü sönümsüz.

### Sık yapılan hatalar

**Hata 1: Adam(weight\_decay=...) ile AdamW'yi aynı sanmak.** Belirti: aynı `weight_decay` değerinde iki eniyileyici çok farklı sonuç verir. Neden: `torch.optim.Adam`'da `weight_decay` gradyana L2 terimi ekler (`decoupled_weight_decay=False` varsayılanıyla). `torch.optim.AdamW` ayrı sönüm uygular. Düzeltme: sönüm istiyorsan AdamW kullan. PyTorch 2.15'te `Adam(decoupled_weight_decay=True)` da belgeye göre AdamW'ye eşdeğerdir.

**Hata 2: Bütün parametrelere sönüm uygulamak.** Belirti: sapmalar ve LayerNorm *γ* değerleri sıfıra kayar, doğrulama kaybı kötüleşir. Neden: bu parametreler sıfıra çekilmek için uygun değildir. Düzeltme: `p.ndim < 2` olanları ayrı gruba al.

**Hata 3: Katsayıyı SGD'den aynen taşımak.** Belirti: sönüm ya hiç etki etmez ya her şeyi sıfıra çeker. Neden: SGD için 5×10⁻⁴ tipikse AdamW için 0,01–0,1 tipiktir; sönüm hızı *ηλ*'dır ve *η* değerleri çok farklıdır. Düzeltme: *ηλ* çarpımını karşılaştır.

**Hata 4: Sönümün öğrenme oranı çizelgesinden bağımsız olduğunu sanmak.** Belirti: eğitim sonunda sönüm "kapanmış" gibi davranır. Neden: PyTorch AdamW her adımda ağırlığı 1 − lr·wd ile çarpar; lr çizelgeyle sıfıra inerse sönüm de sıfıra iner. Düzeltme: çizelge tasarlarken *η*ₜ*λ* çarpımını da düşün (Konu 5).

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Düz SGD, *η* = 0,1, L2 katsayısı *λ* = 0,01. *θ* = 2, kayıp gradyanı *g* = 0,5. Bir adım sonra *θ* kaç olur?

a) 1,948 (2 − 0,1·(0,5 + 0,01·2))

b) 1,950 (yalnız kayıp gradyanı, sönüm yok)

c) 1,998 (yalnız sönüm, kayıp gradyanı yok)

d) 1,930 (sönüm payı 10 kat fazla)

**Soru 2.** Adam+L2'de p1'in √(*v̂*′) değeri p2'ninkinin 10 katıdır. *λ* ve *θ* eşit. p1'in sönüm payı p2'ninkine göre nasıldır?

a) 10 kat daha büyüktür, çünkü gradyanı büyüktür

b) Aynıdır, çünkü *λ* ve *θ* eşittir

c) 10 kat daha küçüktür, çünkü √(*v̂*′)'ye bölünür

d) 100 kat daha küçüktür, çünkü karesi alınır

**Soru 3.** AdamW güncellemesinde *λθ* terimi neden *m* ve *v* hesabına *sokulmaz*?

a) Bellek tasarrufu sağlamak için; hesaplanan sonuç hiç değişmez

b) *λθ* çok küçük olduğundan *v* tahminini hiç bozmaz

c) *v* yalnız pozitif sayılarla çalışabildiği için işaret sorunu çıkar

d) Aksi hâlde sönüm √(*v̂*)'ye bölünür, parametreye göre değişir

**Soru 4.** Bir doğrusal katmanın sapması *b*'ye ağırlıklarla aynı sönüm uygulanırsa en olası sonuç nedir?

a) Fonksiyonun girdiye duyarlılığı düşer ve genelleme artar

b) *b* sıfıra çekilir; çıktının düzeyi bozulur, kazanç yoktur

c) Hiçbir şey olmaz; sapma gradyanı sönümü yok eder

d) Ağırlıklar daha hızlı öğrenir; sapma yerlerine geçer

**Soru 5.** AdamW, *η* = 10⁻³, *λ* = 0,05, sabit *η*, kayıp gradyanı yok. Ağırlık yaklaşık kaç adımda başlangıç değerinin 1/*e* katına düşer?

a) 20 000 adım (1/(*ηλ*))

b) 2 000 adım (1/(*ηλ*·10))

c) 50 000 adım (1/*λ* civarı)

d) 200 000 adım (10/(*ηλ*))

### Kendin yap

1. **Kaynağa bakmadan yaz.** `AdamW` sınıfını parametre grupları ile sıfırdan yaz. Test: *f*(*θ*) = 0 (gradyan 0), *θ*₀ = 1, *η* = 0,01, *λ* = 0,1 ile 300 adım sonra *θ* = (1 − 0,001)³⁰⁰ ≈ 0,7407 çıkmalı.
2. **Bozup ölç.** Elle örnekteki iki parametreyi simüle et: p1 ve p2 için gradyan dizisi üret (ortalama ve karekök-ortalama-kare değerleri tabloya uysun). 1000 adım boyunca Adam+L2 ve AdamW ile çalıştır. İki parametrenin ağırlık normu zamanla nasıl değişiyor? Sonucu iki eğri olarak çiz.
3. **Medium yazısı.** Başlık: "Adam'da weight\_decay neden yalan söylüyordu? L2 ile AdamW'nin farkı". Üç şekil fikri: (1) Şekil 1 gibi iki yollu akış şeması, (2) sönüm çarpanı 1/√(*v̂*) eğrisi iki örnek parametre ile, (3) yalnız sönüm altında Adam+L2'nin *λ*'dan bağımsız eğrisi ve AdamW'nin üstel eğrileri.

## Konu 5: Öğrenme oranı çizelgeleri ve warmup

### Önce hatırla

Önceki derslerden üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Konu 1).** Mini-batch gradyanının varyansı batch boyutu *B* ile nasıl değişir?

**Soru 2 (Konu 3).** Adam'ın ilk adımı kaç *η* büyüklüğündedir? Neden?

**Soru 3 (Konu 4).** AdamW'de ağırlık sönümünün hızı neye bağlıdır? Öğrenme oranı çizelgesi sönümü etkiler mi?

### Neden gerekli

Sabit bir öğrenme oranı iki ayrı sorunu aynı anda çözemez.

- **Eğitimin sonunda küçük oran gerekir.** Mini-batch gradyanı gürültülüdür. Sabit *η* ile ağırlıklar en iyi noktanın çevresinde sürekli titrer. Küçük *η* için titremenin varyansı *η* ile orantılıdır (aşağıda türeteceğiz). Küçük *η* titremeyi azaltır.
- **Eğitimin başında büyük oran gerekir.** Küçük *η* ile yol çok yavaş alınır.
- **Çok en başta ise küçük oran gerekir.** İlk birkaç adımda Adam'ın ikinci moment tahmini birkaç örnekten gelir ve gürültülüdür; rastgele ilklendirilmiş ağın eğriliği yüksek olabilir. Hemen büyük *η* vermek eğitimi dağıtabilir.

Sonuç: öğrenme oranı zamanın bir fonksiyonu olmalıdır: *η*ₜ. Önce küçükten yukarı çık (warmup), sonra yavaşça aşağı in (azalma). Bu dersin konusu bu eğridir.

### Sezgi

Aşağıdaki deney en basit gürültülü problemdir: tek parametre, kayıp *θ*²/2, her gradyana birim varyanslı gürültü eklenmiş. Üç eğri: büyük sabit oran, küçük sabit oran, büyükten sıfıra inen kosinüs.

![Sabit ve azalan öğrenme oranıyla beklenen kayıp](gorsel/k5-sek-01.png)

*Şekil 1. Gürültülü gradyanla f = θ²/2 (λ = 1, σ = 1, 600 zincirin ortalaması). Büyük sabit oran hızlı iner ama yüksek bir kayıp tabanında kalır; küçük oran tabana ulaşmak için çok adım ister; azalan oran ikisinin iyisini alır.*

Büyük sabit oran hızlı iner ve 0,17 civarında bir tabanda kalır. Küçük sabit oran tabanı 0,005'e indirir ama oraya ulaşmak yüz adımdan fazla sürer. Azalan oran ilk fazda büyük oranın hızını kullanır, sonra tabanı sıfıra doğru çeker. Bu deneyin matematiği aşağıda.

### Matematik: adım adım

#### 1. Sabit oranın gürültü tabanı

Model: *f*(*θ*) = (*λ*/2)*θ*² (en küçük nokta *θ* = 0). Bu derste *λ* eğriliktir (ikinci türev; Konu 1'deki Hessian özdeğeri *λ*ₘₐₓ gibi), ağırlık sönümü katsayısı değildir. Gradyan tahmini: *ĝ*ₜ = *λθ*ₜ₋₁ + *ξ*ₜ, burada *ξ*ₜ mini-batch gürültüsüdür: ortalaması 0, varyansı *σ*², adımlar arasında bağımsız, *θ*ₜ₋₁'den bağımsız. (*σ*² = *σ*₁²/*B*; *σ*₁² tek örneğin gradyan varyansı.) Güncelleme (*t* = 1, 2, …):

![Formül: \theta_t = \theta_{t-1} - \eta\,(\lambda\theta_{t-1} + \xi_t) = (1-\eta\lambda)\,\theta_{t-1} - \eta\,\xi_t](gorsel/k5-form-01.png)

![Türetme kartı: 1. Sabit oranın gürültü tabanı](gorsel/k5-tur-01.png)

*Türetme kartı: Sabit oranın gürültü tabanı (adımlar numaralı).*

Beklenen kayıp tabanı *E*[*f*] = (*λ*/2)*V* = *ησ*²/(2(2 − *ηλ*)); küçük *ηλ* için ≈ *ησ*²/4. Kodun 2. bölümü formülü ölçer (üç *η* değerinde sapma %1 altında).

> **Sonuç: gürültü tabanı.** Sabit *η* ile parametre varyansı *V* = *ησ*²/(*λ*(2 − *ηλ*)) ≈ *ησ*²/(2*λ*). Taban *η* ile doğru, *B* ile ters orantılıdır (*σ*² ∝ 1/*B*). Yakınsama hızı ise (1 − *ηλ*)ᵗ: büyük *η* hızlı, ama yüksek tabanlı.

#### 2. Çizelgelerin formülleri

*t* adım sayısı (0'dan başlar), *T* toplam adım, *η*₀ başlangıç (en yüksek) oran, *η*ₘᵢₙ son oran.

![Tablo](gorsel/k5-tab-01.png)

**Kosinüsün özellikleri.** Üç noktayı hesapla. *t* = 0: cos 0 = 1, *η* = *η*ₘᵢₙ + (1/2)(*η*₀ − *η*ₘᵢₙ)·2 = *η*₀. *t* = *T*/2: cos(*π*/2) = 0, *η* = *η*ₘᵢₙ + (1/2)(*η*₀ − *η*ₘᵢₙ) = (*η*₀ + *η*ₘᵢₙ)/2: tam ortası. *t* = *T*: cos *π* = −1, *η* = *η*ₘᵢₙ. Türevi: *dη*/*dt* = −(*π*/2*T*)(*η*₀ − *η*ₘᵢₙ) sin(*πt*/*T*). *t* = 0 ve *t* = *T*'de sin = 0 olduğundan türev sıfırdır: eğri iki uçta yatay başlar ve biter. Başta yavaş, ortada hızlı, sonda yavaş azalır. Çizelge sonundaki küçük oranlar tabanı düşürür (Bölüm 1).

![Öğrenme oranı çizelgeleri karşılaştırması](gorsel/k5-sek-02.png)

*Şekil 2. T = 1000 adım, η₀ = 0,1 için altı çizelge (formüllerden hesaplandı). Sol: adım, üstel (0,1 → 0,001), doğrusal, kosinüs. Sağ: one-cycle (ilk %30 çıkış) ve 100 adım warmup + kosinüs.*

**Hangisi?** Kesin bir sıralama yoktur. Bilinen kullanımlar: klasik görüntü sınıflamada adım çizelgesi (ör. ImageNet'te her 30 epoch'ta ÷10); büyük dönüştürücü ve dil modellerinde warmup + kosinüs ya da warmup + doğrusal azalma; kısa eğitimlerde one-cycle. Önemli olan, eğitimin sonunda oranın küçük olmasıdır.

**Toplam adım *T* önceden bilinmeli.** Kosinüs, doğrusal ve one-cycle çizelgeleri *T*'yi kullanır. Eğitimi erken kesersen oran henüz küçülmemiştir; gürültü tabanı yüksek kalır. Bu yüzden *T* bütçeye göre baştan seçilir.

#### 3. Warmup neden gerekir?

Üç neden var. Üçü birbirini dışlamaz.

**(a) Adam'ın ilk adımları gürültülüdür.** Saf gürültü durumunu hesaplayalım: *g*ᵢ bağımsız, ortalaması 0, varyansı *σ*² (gerçek gradyan sıfır). Birinci moment (Konu 3'teki açılım): *m*ₜ = (1 − *β*) Σᵢ₌₁ᵗ *β*ᵗ⁻ⁱ*g*ᵢ (burada *β* = *β*₁).

![Türetme kartı: 3. Warmup neden gerekir?](gorsel/k5-tur-02.png)

*Türetme kartı: Warmup neden gerekir? (adımlar numaralı).*

Kontrol: *t* = 1 için (1 − *β*)/(1 + *β*)·(1 + *β*)/(1 − *β*) = 1: *m̂*₁ = *g*₁, varyans *σ*². *t* → ∞ için ikinci çarpan 1'e gider: varyans *σ*² (1 − *β*)/(1 + *β*). *β* = 0,9 için bu 0,0526*σ*²; standart sapma 0,229*σ*. Yani gürültü baskınken Adam'ın ilk adımı kararlı durumun 1/0,229 ≈ 4,4 katıdır. Payda √(*v̂*ₜ) da hesaba katılırsa oran neredeyse aynı çıkar (Şekil 3 ve kodun 3. bölümü). Sonuç: ilk adımlarda her parametre, gradyan sinyali olmasa bile, *η* civarında rastgele oynar. Warmup bu oynamayı küçültür: *η*ₜ küçükken adım da küçük olur.

İkinci moment tarafı da aynı yöne iter. *v̂*ₜ, ilk adımlarda yalnız birkaç kare gradyanın ortalamasıdır; *t* = 1'de tek bir *g*₁²'dir. Bu yüzden uyarlanabilir oran 1/√(*v̂*ₜ) ilk adımlarda büyük varyanslıdır; ölçek tahmini henüz oturmamıştır. Liu ve arkadaşları (2019, RAdam, arXiv 1908.03265) warmup'ı bu varyansı azaltan bir yol olarak yorumlar.

![Saf gürültüde Adam adım oranı](gorsel/k5-sek-03.png)

*Şekil 3. Ortalaması sıfır, yalnız gürültü olan gradyanda Adam'ın adım oranının karekök-ortalama-karesi. İlk adımda 1, sonra hızla 0,23'e iner. Warmup ilk birkaç adımın bu fazla büyük sıçramasını yumuşatır. β₁ = 0,9, β₂ = 0,999.*

**(b) Büyük *η* kararlılık koşulunu bozabilir.** Konu 1'deki koşul *η* < 2/*λ*ₘₐₓ idi. Eğitimin ilk adımlarında kayıp yüzeyinin eğriliğinin (*λ*ₘₐₓ) büyük olabildiği, eğitim ilerledikçe düştüğü gözlemlenir. Bu gözlem bir açıklamadır, genel bir kuram değildir. Açıklamaya göre erken adımlarda hedef *η* koşulu aşar ve kayıp patlar. Küçük *η* ile başlamak ağı daha düz bir bölgeye taşır; sonra *η* büyütülebilir.

**(c) Normalizasyonsuz derin ağlar.** İlk adımlardaki büyük güncellemeler katman çıktılarının ölçeğini bozabilir; sonraki katmanlar büyük girdi görür (Ders 3.4). Normalizasyon (Ders 3.4) ve artık bağlantılar (Ders 3.4) bu duyarlılığı azaltır; ama büyük batch ve büyük öğrenme oranıyla warmup yine de gerekebilir. Bu, deneysel bir gözlemdir; her mimaride aynı etkiyi beklememelisin.

#### 4. Doğrusal warmup + kosinüs: formül

`T_w` warmup adım sayısı, *η*ₘₐₓ zirve, *η*ₘᵢₙ son oran olsun.

![Formül: \eta_t = \begin{cases} \eta_{\max}\,\dfrac{t+1}{T_w} & t < T_w \\[2ex] \eta_{\min} + \tfrac12(\eta_{\max}-\eta_{\min})\left(1 + \cos\!\Bigl(\pi\,\dfrac{t-T_w}{T-T_w}\Bigr)\right) & T_w \le t \le T \end{cases}](gorsel/k5-form-02.png)

İlk satırda (*t* + 1) kullanılır: böylece ilk adımda oran sıfır olmaz. İkinci satırda `t = T_w` için cos 0 = 1 ve *η* = *η*ₘₐₓ: iki parça zirvede birleşir (süreklilik). `T_w` tipik olarak toplam adımın birkaç yüzde biri kadardır (ör. %1–5); büyük modellerde bazen sabit bin adımdır. Başlangıç değeri olarak al; ayarla.

![Warmup ve kosinüs birleşimi](gorsel/k5-sek-04.png)

*Şekil 4. Doğrusal warmup (turuncu bölge, T\_w = 100) ve ardından kosinüs azalma. Eğri C.warmup\_kosinus ile hesaplandı. Zirve tam t = T\_w'de ulaşılır; kosinüsün başlangıç türevi sıfır olduğu için geçiş yumuşaktır.*

#### 5. Öğrenme oranı aralık testi (LR range test)

Amaç: iyi bir *η*ₘₐₓ seçmek. Testi Smith (2015, "Cyclical Learning Rates", Bölüm 3.3) önerdi. Özgün biçimde oran birkaç epoch boyunca *doğrusal* artırılır ve doğrulama başarımı orana karşı çizilir; alt sınır başarımın artmaya başladığı, üst sınır artışın yavaşladığı ya da bozulduğu orandır. Aşağıdaki biçim yaygın uygulamadır (ör. fastai kitaplığının `lr_find` işlevi): oran üstel artar, kayıp çizilir. Adımlar:

![Türetme kartı: 5. Öğrenme oranı aralık testi (LR range test)](gorsel/k5-tur-03.png)

*Türetme kartı: Öğrenme oranı aralık testi (LR range test) (adımlar numaralı).*

**Eğriyi okuma.** Dört bölge görürsün (Şekil 5):

- **Düz bölge:** *η* çok küçük; kayıp kımıldamaz.
- **İniş bölgesi:** kayıp hızla düşer. İyi *η* buradadır.
- **Dip:** kaybın en küçük olduğu *η*. Bu noktada eğitim kararlılık sınırına yakındır.
- **Patlama:** kayıp yükselir ya da NaN olur.

**Seçim.** Yaygın pratik: *η*ₘₐₓ olarak dipteki oranın yaklaşık onda biri ya da iniş bölgesinin en dik noktası. Neden dipten küçük? Test sırasında oran her adım büyüdüğü için kayıp, o anki orana göre biraz geç tepki verir; dip, gerçek en iyi orandan sağa kayar. Ayrıca dipteki oran kararlılık sınırındadır. Bu bir uygulama kuralıdır; Smith'in makalesinde yoktur ve kanıtlı bir sonuç değildir. Sınırlar: test tek bir ilklendirme ve batch dizisiyle yapılır; eğri gürültülüdür. Adam ya da momentumla test yapıyorsan o eniyileyicinin kendi oran aralığı vardır. Warmup ile birlikte kullanırsan zirveyi test sonucuna göre seç.

![Öğrenme oranı aralık testi eğrisi](gorsel/k5-sek-05.png)

*Şekil 5. Öğrenme oranı aralık testi (iki ay verisi, 2-32-2 MLP, SGD, 120 adım). Soluk çizgi ham kayıp, mavi çizgi yumuşatılmış kayıp. Oran her adımda yaklaşık %12 artar. Kesikli çizgiler: en küçük kayıp (turuncu) ve önerilen üst sınır (yeşil).*

#### 6. Batch boyutu ile doğrusal ölçekleme kuralı

Soru: batch *B*'den *kB*'ye geçince *η* ne olmalı? Türet. *ĝ*ⱼ, *j*. adımdaki batch-*B* gradyanı; tek örnek gradyanının ortalaması *g*, varyansı *σ*₁² olsun.

![Türetme kartı: 6. Batch boyutu ile doğrusal ölçekleme kuralı](gorsel/k5-tur-04.png)

*Türetme kartı: Batch boyutu ile doğrusal ölçekleme kuralı (adımlar numaralı).*

Hem ortalama hem varyans eşleşir. Kural: **batch *k* kat büyürse *η*'yı *k* kat büyüt.** Goyal ve arkadaşları (2017) ImageNet'te ResNet-50 için *η* = 0,1·*B*/256 kullandı. Kuralın yanına "kademeli warmup" eklediler: oran *η*'dan başlar, her adımda sabit miktar artar ve 5 epoch sonunda *kη*'ya ulaşır. Sınırlar: (i) varsayım, ağırlıkların *k* adımda az değiştiğidir; eğitimin başında, ağ hızla değişirken bozulur; bu yüzden büyük batch'te warmup gerekir. (ii) Batch sınırsız büyütülemez; Goyal ve arkadaşlarının deneyinde başarım yaklaşık 8k'ya kadar korundu, daha büyük batch'te hızla düştü. (iii) Kural SGD içindir. Adam için doğrusal ölçekleme kesin değildir; bazı çalışmalar karekök ölçekleme önerir. Kendi problemin için deneyle sına.

![Doğrusal ölçekleme kuralı şeması](gorsel/k5-sek-06.png)

*Şekil 6. Doğrusal ölçekleme kuralı. Ağırlıklar bu 4 adımda çok değişmiyorsa 4 küçük adımın toplamı, 4 kat büyük batch'le 4 kat büyük tek adıma yaklaşık eşittir. Şekil şematiktir; sayı içermez.*

### Elle örnek

#### A. Warmup + kosinüs, adım adım

*T* = 1000, `T_w = 100`, *η*ₘₐₓ = 0,1, *η*ₘᵢₙ = 0.

- *t* = 0: warmup. *η*₀ = 0,1·1/100 = 0,0010000.
- *t* = 49: 0,1·50/100 = 0,0500000.
- *t* = 99: 0,1·100/100 = 0,1000000. Warmup'ın son adımı.
- *t* = 100: kosinüs başlar. ilerleme = (100 − 100)/900 = 0, cos 0 = 1, *η* = 0 + 0,5·0,1·(1 + 1) = 0,1000000.
- *t* = 550: ilerleme = (550 − 100)/900 = 0,5, cos(*π*/2) = 0, *η* = 0,5·0,1·(1 + 0) = 0,0500000. Kosinüs bölümünün tam ortası.
- *t* = 999: ilerleme = 899/900 = 0,998889; cos(*π*·0,99889) = −0,99999391; 1 + cos = 6,09×10⁻⁶; *η* = 0,05·(1 + cos) = 3,05×10⁻⁷. Neredeyse sıfır.

Değerleri kodun 1. bölümündeki tablo ile karşılaştır (*t* = 100 için 0,1, *t* = 500 için 0,05868).

#### B. Büyük sabit oran ile küçük sabit oran

*λ* = 1, *σ* = 1 (Şekil 1'deki problem). Formüller: ortalama her adımda (1 − *ηλ*) ile çarpılır; kararlı varyans *V* = *η*/(2 − *η*).

![Tablo](gorsel/k5-tab-02.png)

Büyük oran 34 kat daha hızlı; ama taban 33 kat daha yüksek. Tek sabit değer ikisini birden veremez. Kosinüs çizelgesi hızı baştan, tabanı sondan alır.

#### C. Doğrusal ölçekleme

Temel ayar: *B* = 256, *η* = 0,1. *B* = 1024 olunca *k* = 4; *η*′ = 0,4. Aynı sayıda epoch'ta adım sayısı 4 kat azalır (her adım 4 kat örnek görür); her adım 4 kat büyük olduğu için toplam ilerleme eşit kalır. Kodun 5. bölümü bunu doğrusal regresyonda ölçer.

### Kod: sıfırdan

Dosya: çizelge fonksiyonları (saf Python), öğrenme oranı aralık testi (NumPy ile küçük bir MLP, kendi geri geçişiyle) ve dersteki üç formülün sayısal doğrulaması. Kod bu makinede çalıştırıldı ve birkaç saniyede biter.

```
import math
import numpy as np


# ---------------- öğrenme oranı çizelgeleri ----------------
# t: adım sayısı (0'dan başlar), T: toplam adım, eta0: başlangıç / en yüksek oran

def sabit(t, eta0):
    return eta0

def adim_adim(t, eta0, gamma=0.1, s=300):
    """Step: her s adımda gamma ile çarp."""
    return eta0 * gamma ** (t // s)

def ustel(t, eta0, eta_son, T):
    """Üstel: eta_t = eta0 * g^t, öyle ki eta_T = eta_son."""
    g = (eta_son / eta0) ** (1.0 / T)
    return eta0 * g ** t

def dogrusal(t, eta0, eta_son, T):
    """Doğrusal azalma: eta0'dan eta_son'a düz çizgi."""
    return eta0 + (eta_son - eta0) * t / T

def kosinus(t, eta0, eta_son, T):
    """Kosinüs: eta_son + 0.5 (eta0 - eta_son)(1 + cos(pi t / T))"""
    return eta_son + 0.5 * (eta0 - eta_son) * (1 + math.cos(math.pi * t / T))

def bir_dongu(t, eta_max, T, pct=0.3, div=25.0, son_div=1e4):
    """One-cycle: küçükten eta_max'a kosinüsle çık (ilk pct), sonra eta_son'a kosinüsle in."""
    eta_ilk = eta_max / div
    eta_son = eta_ilk / son_div
    t1 = pct * T
    if t < t1:
        return eta_max + (eta_ilk - eta_max) * 0.5 * (1 + math.cos(math.pi * t / t1))
    return eta_son + (eta_max - eta_son) * 0.5 * (1 + math.cos(math.pi * (t - t1) / (T - t1)))

def warmup_kosinus(t, eta_max, eta_min, T_w, T):
    """Doğrusal warmup (T_w adım) + kosinüs azalma (T - T_w adım)."""
    if t < T_w:
        return eta_max * (t + 1) / T_w                # ilk adımda bile 0 olmasın diye t+1
    ilerleme = (t - T_w) / (T - T_w)
    return eta_min + 0.5 * (eta_max - eta_min) * (1 + math.cos(math.pi * ilerleme))


# ---------------- LR aralık testi (küçük MLP, NumPy) ----------------
def moons(n, rng):
    """İki ay biçiminde 2 sınıflı yapay veri; kodla üretilir."""
    t = rng.uniform(0, math.pi, n)
    y = rng.integers(0, 2, n)
    x = np.where(y[:, None] == 0, np.c_[np.cos(t), np.sin(t)], np.c_[1 - np.cos(t), 0.5 - np.sin(t)])
    return x + 0.15 * rng.normal(size=x.shape), y

def aralik_testi(lr_min=1e-5, lr_max=10.0, adim=120, seed=0, beta=0.9):
    """Öğrenme oranını her adımda üstel artır; yumuşatılmış kaybı kaydet."""
    rng = np.random.default_rng(seed)
    X, y = moons(2000, rng)
    W1 = rng.normal(size=(2, 32)) * math.sqrt(2 / 2); b1 = np.zeros(32)
    W2 = rng.normal(size=(32, 2)) * math.sqrt(1 / 32); b2 = np.zeros(2)
    oranlar, ham, yumusak = [], [], []
    ema = 0.0
    for i in range(adim):
        lr = lr_min * (lr_max / lr_min) ** (i / (adim - 1))      # üstel artan oran
        idx = rng.integers(0, len(X), 64)                         # mini-batch
        xb, yb = X[idx], y[idx]
        h = np.maximum(xb @ W1 + b1, 0)                           # ileri geçiş
        z = h @ W2 + b2
        z = z - z.max(1, keepdims=True)
        p = np.exp(z); p /= p.sum(1, keepdims=True)
        kayip = -np.log(p[np.arange(64), yb] + 1e-12).mean()
        dz = p.copy(); dz[np.arange(64), yb] -= 1; dz /= 64        # geri geçiş
        dW2 = h.T @ dz; db2 = dz.sum(0)
        dh = dz @ W2.T; dh[h <= 0] = 0
        dW1 = xb.T @ dh; db1 = dh.sum(0)
        W1 -= lr * dW1; b1 -= lr * db1; W2 -= lr * dW2; b2 -= lr * db2   # SGD adımı
        ema = beta * ema + (1 - beta) * kayip                     # EMA ile yumuşat
        yumusak_i = ema / (1 - beta ** (i + 1))                   # bias düzeltmesi
        oranlar.append(lr); ham.append(kayip); yumusak.append(yumusak_i)
        if not np.isfinite(kayip) or yumusak_i > 4 * min(yumusak):  # patlama: dur
            break
    return np.array(oranlar), np.array(ham), np.array(yumusak)


if __name__ == "__main__":
    np.set_printoptions(precision=5, suppress=True)
    T = 1000

    print("=== 1. Çizelge değerleri (T = 1000, eta0 = 0.1) ===")
    print(f"{'t':>5} {'sabit':>9} {'adım':>9} {'üstel':>9} {'doğrusal':>9} {'kosinüs':>9} {'bir-döngü':>10} {'warmup+kos':>11}")
    for t in [0, 50, 100, 250, 300, 500, 600, 750, 900, 999, 1000]:
        print(f"{t:5d} {sabit(t, 0.1):9.5f} {adim_adim(t, 0.1):9.5f} {ustel(t, 0.1, 1e-3, T):9.5f} "
              f"{dogrusal(t, 0.1, 0.0, T):9.5f} {kosinus(t, 0.1, 0.0, T):9.5f} {bir_dongu(t, 0.1, T):10.6f} "
              f"{warmup_kosinus(t, 0.1, 0.0, 100, T):11.5f}")

    print("\n=== 2. Sabit oranın gürültü tabanı: V = eta*sigma^2 / (lam*(2 - eta*lam)) ===")
    rng = np.random.default_rng(0)
    lam, sigma = 1.0, 1.0
    for eta in [0.5, 0.1, 0.02]:
        th = np.zeros(20000)                              # 20000 bağımsız zincir
        for _ in range(3000):
            th = th - eta * (lam * th + sigma * rng.normal(size=th.shape))
        kuram = eta * sigma ** 2 / (lam * (2 - eta * lam))
        print(f"eta={eta:5.2f}  ölçülen Var = {th.var():.5f}   formül = {kuram:.5f}")

    print("\n=== 3. Saf gürültüde Adam'ın ilk adımları: RMS(m_hat) ve RMS(m_hat/sqrt(v_hat)) ===")
    b1, b2 = 0.9, 0.999
    n = 100000
    rng = np.random.default_rng(1)
    m = np.zeros(n); v = np.zeros(n)
    print(f"{'t':>4} {'RMS(m_hat)':>11} {'formül':>8} {'RMS(m_hat/sqrt(v_hat))':>24}")
    for t in range(1, 101):
        g = rng.normal(size=n)                            # ortalaması 0, std 1 gürültü
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        mh, vh = m / (1 - b1 ** t), v / (1 - b2 ** t)
        if t in (1, 2, 3, 5, 10, 20, 50, 100):
            kuram = math.sqrt((1 - b1) / (1 + b1) * (1 + b1 ** t) / (1 - b1 ** t))
            print(f"{t:4d} {np.sqrt((mh ** 2).mean()):11.4f} {kuram:8.4f} {np.sqrt(((mh / np.sqrt(vh)) ** 2).mean()):24.4f}")
    print("kararlı durum sqrt((1-b1)/(1+b1)) =", round(math.sqrt((1 - b1) / (1 + b1)), 4))

    print("\n=== 4. LR aralık testi (SGD, iki ay verisi, 2-32-2 MLP) ===")
    lrs, ham, yum = aralik_testi()
    for i in range(0, len(lrs), 8):
        print(f"adım {i:3d}  lr = {lrs[i]:.2e}  yumuşak kayıp = {yum[i]:.4f}")
    egim = np.gradient(yum, np.log10(lrs))             # d(kayıp) / d(log10 lr)
    i_min = int(np.argmin(yum))
    i_dik = 10 + int(np.argmin(egim[10:i_min]))        # en küçük kayıptan önceki en dik iniş (ilk 10 nokta: atla)
    print(f"kaydedilen adım sayısı: {len(lrs)}")
    print(f"en küçük yumuşak kayıp: lr = {lrs[i_min]:.2e} (kayıp {yum[i_min]:.4f})")
    print(f"en dik iniş (log lr'ye göre): lr = {lrs[i_dik]:.2e}")
    print(f"öneri (en küçük kayıp noktasının 1/10'u): {lrs[i_min] / 10:.2e}")

    print("\n=== 5. Doğrusal ölçekleme: batch k kat -> oran k kat (5 epoch, doğrusal regresyon) ===")
    rng = np.random.default_rng(3)
    N, d = 4096, 10
    X = rng.normal(size=(N, d)); w_gercek = rng.normal(size=d)
    y = X @ w_gercek + 0.5 * rng.normal(size=N)
    def egit(B, eta, epoch=5, seed=0):
        r = np.random.default_rng(seed)
        w = np.zeros(d)
        for _ in range(epoch):
            perm = r.permutation(N)
            for i in range(0, N, B):
                idx = perm[i:i + B]
                g = X[idx].T @ (X[idx] @ w - y[idx]) / len(idx)   # mini-batch gradyanı
                w = w - eta * g
        return 0.5 * np.mean((X @ w - y) ** 2)
    print(f"B=16,  eta=0.01 (temel)         : kayıp = {egit(16, 0.01):.4f}")
    print(f"B=128, eta=0.01 (ölçekleme yok) : kayıp = {egit(128, 0.01):.4f}")
    print(f"B=128, eta=0.08 (8x ölçekleme)  : kayıp = {egit(128, 0.08):.4f}")
    print(f"en iyi olası kayıp (gürültü)    : {0.5 * 0.25:.4f}")
```

Beklenen çıktı (gerçek çıktı):

```
=== 1. Çizelge değerleri (T = 1000, eta0 = 0.1) ===
    t     sabit      adım     üstel  doğrusal   kosinüs  bir-döngü  warmup+kos
    0   0.10000   0.10000   0.10000   0.10000   0.10000   0.004000     0.00100
   50   0.10000   0.10000   0.07943   0.09500   0.09938   0.010431     0.05100
  100   0.10000   0.10000   0.06310   0.09000   0.09755   0.028000     0.10000
  250   0.10000   0.10000   0.03162   0.07500   0.08536   0.093569     0.09330
  300   0.10000   0.01000   0.02512   0.07000   0.07939   0.100000     0.08830
  500   0.10000   0.01000   0.01000   0.05000   0.05000   0.081175     0.05868
  600   0.10000   0.00100   0.00631   0.04000   0.03455   0.061126     0.04132
  750   0.10000   0.00100   0.00316   0.02500   0.01464   0.028306     0.01786
  900   0.10000   0.00010   0.00158   0.01000   0.00245   0.004952     0.00302
  999   0.10000   0.00010   0.00100   0.00010   0.00000   0.000001     0.00000
 1000   0.10000   0.00010   0.00100   0.00000   0.00000   0.000000     0.00000

=== 2. Sabit oranın gürültü tabanı: V = eta*sigma^2 / (lam*(2 - eta*lam)) ===
eta= 0.50  ölçülen Var = 0.33053   formül = 0.33333
eta= 0.10  ölçülen Var = 0.05307   formül = 0.05263
eta= 0.02  ölçülen Var = 0.01012   formül = 0.01010

=== 3. Saf gürültüde Adam'ın ilk adımları: RMS(m_hat) ve RMS(m_hat/sqrt(v_hat)) ===
   t  RMS(m_hat)   formül   RMS(m_hat/sqrt(v_hat))
   1      0.9965   1.0000                   1.0000
   2      0.7082   0.7081                   0.7086
   3      0.5792   0.5795                   0.5797
   5      0.4509   0.4521                   0.4523
  10      0.3302   0.3301                   0.3304
  20      0.2600   0.2592                   0.2598
  50      0.2313   0.2306                   0.2313
 100      0.2285   0.2294                   0.2285
kararlı durum sqrt((1-b1)/(1+b1)) = 0.2294

=== 4. LR aralık testi (SGD, iki ay verisi, 2-32-2 MLP) ===
adım   0  lr = 1.00e-05  yumuşak kayıp = 0.4843
adım   8  lr = 2.53e-05  yumuşak kayıp = 0.4843
adım  16  lr = 6.41e-05  yumuşak kayıp = 0.4879
adım  24  lr = 1.62e-04  yumuşak kayıp = 0.4980
adım  32  lr = 4.11e-04  yumuşak kayıp = 0.4836
adım  40  lr = 1.04e-03  yumuşak kayıp = 0.4749
adım  48  lr = 2.63e-03  yumuşak kayıp = 0.4800
adım  56  lr = 6.66e-03  yumuşak kayıp = 0.4751
adım  64  lr = 1.69e-02  yumuşak kayıp = 0.4406
adım  72  lr = 4.27e-02  yumuşak kayıp = 0.4100
adım  80  lr = 1.08e-01  yumuşak kayıp = 0.3588
adım  88  lr = 2.74e-01  yumuşak kayıp = 0.3245
adım  96  lr = 6.92e-01  yumuşak kayıp = 0.3323
adım 104  lr = 1.75e+00  yumuşak kayıp = 0.4026
adım 112  lr = 4.44e+00  yumuşak kayıp = 0.6610
kaydedilen adım sayısı: 120
en küçük yumuşak kayıp: lr = 1.24e+00 (kayıp 0.3030)
en dik iniş (log lr'ye göre): lr = 8.73e-01
öneri (en küçük kayıp noktasının 1/10'u): 1.24e-01

=== 5. Doğrusal ölçekleme: batch k kat -> oran k kat (5 epoch, doğrusal regresyon) ===
B=16,  eta=0.01 (temel)         : kayıp = 0.1209
B=128, eta=0.01 (ölçekleme yok) : kayıp = 0.2607
B=128, eta=0.08 (8x ölçekleme)  : kayıp = 0.1209
en iyi olası kayıp (gürültü)    : 0.1250
```

Çıktıyı oku.

- **1. bölüm:** tablonun *t* = 100 satırında warmup + kosinüs zirvede (0,1), one-cycle henüz 0,028'de. *t* = 300'de one-cycle zirvede; adım çizelgesi tam o adımda 0,1 → 0,01'e düşer.
- **2. bölüm:** ölçülen varyanslar formülle %1 içinde uyuşur.
- **3. bölüm:** saf gürültüde *m̂*ₜ'nin RMS'i ve *m̂*ₜ/√(*v̂*ₜ)'nin RMS'i kapalı formülle örtüşür: *t* = 1'de 1, *t* = 100'de 0,23.
- **4. bölüm:** kayıp *η* ≈ 10⁻²'ye kadar neredeyse kımıldamaz (0,48 civarı), 0,017–0,3 arasında iner, en küçük değerine *η* ≈ 1,2'de ulaşır, sonra yükselir (*η* = 4,4'te 0,66). Dipin onda biri 0,12 önerilir. "En dik iniş" noktası gürültülü bu eğride 0,87 çıktı; yani dipe çok yakın. Gürültülü eğride türev almak güvenilir değildir; dipten onda bir kuralı daha sağlamdır.
- **5. bölüm:** batch'i 8 kat büyütüp *η*'yı 8 kat büyüttüğümüzde kayıp temel ayarla aynı (0,1209). Ölçekleme yapmayınca 0,2607. En iyi olası kayıp 0,125 (gürültü tabanı); sonuç ona oldukça yakın.

**PyTorch karşılığı.** Bu makinede çalıştırıldı (PyTorch 2.15, CPU).

```
import torch
model = torch.nn.Linear(10, 1)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
T, Tw = 1000, 100
# LambdaLR: lr = temel_lr * f(adım). Burada f, warmup + kosinüs çarpanıdır.
import math
def f(t):
    if t < Tw:
        return (t + 1) / Tw
    return 0.5 * (1 + math.cos(math.pi * (t - Tw) / (T - Tw)))
sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=f)
for t in range(T):
    # ... ileri geçiş, kayıp, geri geçiş ...
    opt.step()      # önce eniyileyici adımı
    sched.step()    # sonra çizelge adımı
```

Doğrulama: `LambdaLR` çizelgesi, koddaki `warmup_kosinus` ile 1000 adımda birebir aynı çıktı (fark 3×10⁻¹⁷; *t* = 0 için 0,001, *t* = 99 için 0,1, *t* = 550 için 0,05). Hazır sınıflar da koddaki işlevlerle karşılaştırıldı (*T* = 1000, *η*₀ = 0,1): `StepLR(step_size=300, gamma=0.1)`, `ExponentialLR`, `LinearLR(start_factor=1.0, end_factor=0.0, total_iters=T)` ve `CosineAnnealingLR(T_max=T, eta_min=...)` için en büyük fark 10⁻¹⁵ altında. `OneCycleLR` için fark 3×10⁻⁴ (yukarıdaki tabloya bak). Çizelgenin `step()` çağrısı eniyileyicinin `step()` çağrısından sonra gelir.

### Sık yapılan hatalar

**Hata 1: Çizelgeyi yanlış sırada adımlamak.** Belirti: ilk epoch yanlış öğrenme oranıyla çalışır, PyTorch uyarı verir. Neden: `sched.step()` eniyileyiciden önce çağrıldı. Düzeltme: önce `opt.step()`, sonra `sched.step()`.

**Hata 2: Adım birimini karıştırmak.** Belirti: çizelge beklenenden 100 kat hızlı ya da yavaş akar. Neden: çizelge epoch başına çağrılırken *T* adım sayısı olarak verildi (ya da tersi). Düzeltme: *T*, `T_w` ve çağrı sıklığı aynı birimde olsun.

**Hata 3: Eğitimi çizelge bitmeden kesmek.** Belirti: kosinüs çizelgesiyle eğitimi %70'te durdurunca sonuç kötü. Neden: oran hâlâ yüksek; gürültü tabanı büyük (Bölüm 1). Düzeltme: *T*'yi gerçek bütçeye göre baştan seç.

**Hata 4: Batch'i büyütüp \(\eta\)'yı değiştirmemek.** Belirti: batch 8 kat büyüdü, aynı epoch sayısında doğrulama başarımı düştü. Neden: adım sayısı 8 kat azaldı, *η* aynı kaldı; toplam yer değişim 8 kat düştü. Düzeltme: doğrusal (SGD) ya da karekök (Adam için denenen) ölçekleme ve warmup.

**Hata 5: Aralık testinin dibini aynen kullanmak.** Belirti: seçilen *η* ile eğitim birkaç yüz adımda patlar. Neden: dip kararlılık sınırındadır. Düzeltme: dipten yaklaşık 10 kat küçük bir değerle başla.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Kosinüs çizelgesi: *T* = 1000, *η*₀ = 0,2, *η*ₘᵢₙ = 0,02. *t* = 500'de oran kaçtır?

a) 0,20 (zirvede kalır, sonra düşer)

b) 0,02 (taban değere inmiştir)

c) 0,11 (iki ucun tam ortası)

d) 0,10 (zirvenin tam yarısı)

**Soru 2.** Sabit *η* ile SGD'nin gürültü tabanı *V* ≈ *ησ*²/(2*λ*). Başka hiçbir şeyi değiştirmeden *η* 0,1'den 0,025'e düşerse *V* ve yakınsama hızı nasıl değişir?

a) *V* 4 kat düşer; hız yaklaşık 4 kat yavaşlar

b) *V* 2 kat düşer; hız yaklaşık 2 kat yavaşlar

c) *V* 4 kat düşer; hız değişmez, yalnız taban iner

d) *V* 16 kat düşer; hız yaklaşık 4 kat yavaşlar

**Soru 3.** Ortalaması sıfır, yalnız gürültü olan gradyanda Adam (*β*₁ = 0,9) ilk adımda (*t* = 1) hangi büyüklükte hareket eder? Kararlı durumdakiyle oranı yaklaşık kaçtır?

a) Eşit; warmup bu yüzden yalnız büyük batch için gerekir

b) Yaklaşık 2 kat; bias düzeltmesi bunu yarıya indirir

c) Yaklaşık 10 kat; çünkü pencere 10 adımdır

d) Yaklaşık 4,4 kat; çünkü 1/0,229 ≈ 4,4 çıkar

**Soru 4.** SGD ile *B* = 64, *η* = 0,05 iyi çalışıyor. *B* = 512'ye çıkıyorsun. Doğrusal ölçekleme kuralı hangi *η*'yı önerir, ve neye dikkat edersin?

a) 0,05; batch büyük, gürültü az, oran aynı kalabilir

b) 0,40; *k* = 8, ve ilk adımlarda warmup kullan

c) 0,006; batch büyük olduğu için oran küçülmeli

d) 0,40; warmup'a gerek yok, kural tam geçerlidir

**Soru 5.** Aralık testinde kayıp 10⁻⁵–10⁻³ arası düz, 10⁻³–0,3 arası iniyor, *η* = 0,3'te en küçük, *η* ≥ 1'de yükseliyor. Hangisi makul bir *η*ₘₐₓ seçimidir?

a) 0,3 (dip, kayıp en küçük orada)

b) 0,03 (dipten yaklaşık 10 kat küçük)

c) 10⁻⁴ (düz bölge, en güvenli)

d) 1 (patlamadan hemen önce)

### Kendin yap

1. **Kaynağa bakmadan yaz.** `warmup_kosinus(t, eta_max, eta_min, T_w, T)` fonksiyonunu yaz. Test: *T* = 1000, `T_w = 100`, *η*ₘₐₓ = 0,1, *η*ₘᵢₙ = 0: *t* = 0 → 0,001, *t* = 99 → 0,1, *t* = 550 → 0,05. Sonra *t* için 0'dan *T*'ye eğriyi çiz ve Şekil 4 ile karşılaştır.
2. **Bozup ölç.** Aynı iki ay problemini *aralık testi önerisi* olan 0,12 ile eğit: (a) sabit oran, (b) kosinüs, (c) warmup + kosinüs; her biri için son eğitim kaybını 5 tohumla ölç. Sonra *η*'yı dipteki değere (1,2) çıkar ve hangi çizelgenin dağıldığını gözle. Sonuçları ortalama ± standart sapma olarak yaz.
3. **Medium yazısı.** Başlık: "Öğrenme oranı neden bir eğridir? Gürültü tabanını sıfırdan türetmek". Üç şekil fikri: (1) Şekil 1 gibi büyük sabit, küçük sabit ve kosinüs eğrilerinin gürültülü kayıpta yarışı; (2) altı çizelgenin tek grafikte karşılaştırması; (3) kendi problemin üzerinde aralık testi eğrisi ve seçtiğin *η* işaretli.

## Cevaplar

### Konu 1: Gradyan inişi, SGD ve mini-batch

#### Önce hatırla

**Soru 1.** ∇*L*(*θ*), kaybın en dik arttığı yönü gösterir; uzunluğu o yöndeki artış hızıdır. Kaybı azaltmak için gradyanın tersi yönüne gidilir.

**Soru 2.** İleri geçiş, kayıp, geri geçiş, güncelleme. Doğrulamada yalnız ileri geçiş ve kayıp yapılır; ağırlıklar güncellenmez.

**Soru 3.** *L* = (1/*N*) Σₙ *L*ₙ olduğundan gradyan da örnek başına gradyanların ortalamasıdır: (1/*N*) Σₙ ∇*L*ₙ. Yani mini-batch gradyanı, o batch'teki örnek gradyanlarının ortalamasıdır. Bu derste bu ortalamanın, tüm veri üzerindeki gerçek gradyanı nasıl tahmin ettiğini inceleyeceğiz.

#### Kendini sına

**Soru 1: b)** Doğru: 0,20. *A* = diag(2, 8), *λ*ₘₐₓ = 8, sınır 2/8 = 0,25. *η* = 0,20 için çarpanlar 1 − 0,4 = 0,6 ve 1 − 1,6 = −0,6; ikisinin mutlak değeri 1'den küçük. *η* = 0,25'te dik eksenin çarpanı −1 olur (sonsuz salınım). 0,30 ve 0,5'te ıraksar. 2/*λ*ₘᵢₙ = 1 yanlış sınırdır; en büyük özdeğer belirler.

**Soru 2: a)** Doğru: 64. Varyans tr(Σ)/*B*; standart sapma √(tr(Σ)/*B*). Standart sapma 1/√*B* ile orantılıdır; yarıya inmesi için √(*B*′/16) = 2, yani *B*′ = 64 (4 kat). 32'de standart sapma yalnız 1/√2 kat düşer. Gürültüyü yarılamak maliyeti 4 katına çıkarır.

**Soru 3: c)** Doğru: 200. 10 000/256 = 39,06; son küçük parça tutulduğundan ⌈39,06⌉ = 40 adım; 5 epoch ⇒ 5·40 = 200. `drop_last=True` olsaydı 39·5 = 195 olurdu.

**Soru 4: d)** Doğru: 0,98. *κ* = 99/1 = 99; *ρ*\* = (99 − 1)/(99 + 1) = 98/100 = 0,98. Eşdeğer olarak *η*\* = 2/(1 + 99) = 0,02; düz eksen çarpanı 1 − 0,02 = 0,98, dik eksen 1 − 0,02·99 = −0,98. 0,99 1 − 1/*κ* ifadesidir ve en iyi hızdan daha yavaştır.

**Soru 5: c)** Doğru: üçüncü seçenek. *k* küçük adımın toplamı, gradyanlar sabit sayılırsa *kB* örnekli tek adıma (öğrenme oranı *kη*) eşittir. Büyük batch'in gürültüsü daha küçüktür. Kararlılık sınırı ve özdeğerler batch boyutuna bağlı değildir; bu yüzden kural *k* çok büyüyünce çöker.

### Konu 2: Momentum ve Nesterov

#### Önce hatırla

**Soru 1.** *η* < 2/*λ*ₘₐₓ(*A*) için. Her özvektör ekseninde hata (1 − *ηλ*ᵢ)ᵗ ile ölçeklenir. En iyi *η*'da dik eksenin çarpanı negatiftir (−*ρ*\*); koordinat her adımda işaret değiştirir. Bu zikzaktır. Düz eksenin çarpanı +*ρ*\* ile yavaşça küçülür.

**Soru 2.** *ρ*\* = (*κ* − 1)/(*κ* + 1) = 99/101 ≈ 0,980. Hatayı 1000 kat küçültmek yaklaşık 345 adım sürer.

**Soru 3.** (1) Yansızdır: 𝔼[*ĝ*] = *g* (tam batch gradyanı). (2) Kovaryansı Σ/*B*'dir; yani gürültünün varyansı batch boyutuyla ters orantılı düşer. Gürültü her adımda ayrı, bağımsız örneklenir.

#### Kendini sına

**Soru 1: c)** Doğru: 50. Etkin pencere 1/(1 − *β*) = 1/0,02 = 50. Ağırlık `β^k ≈ e^(−k(1−β))`; *k* = 50 adımda *e*⁻¹'e iner. Son 50 adımın payı yaklaşık 0,64'tür.

**Soru 2: d)** Doğru: 0,1. Sabit gradyanda *v* → *g*/(1 − *β*) = 10*g*; adım *η*·10*g* = 0,1*g*. Bu A biçimidir (PyTorch). Adım büyüklüğünü korumak için *η*'yı (1 − *β*) ile çarpman gerekir.

**Soru 3: b)** Doğru: 0,28. *v*₁ = *g*₁ = 2. *v*₂ = *βv*₁ + *g*₂ = 0,9·2 + 1 = 2,8. Değişim *ηv*₂ = 0,28. 0,30 *β* çarpanını atlar. 0,028 EMA biçimidir (*m*₂ = 0,9·0,2 + 0,1·1 = 0,28; *ηm*₂ = 0,028).

**Soru 4: a)** Doğru: öğrenme oranı değişirse. Sabit *η*'da *v*ᴮ = −*ηv*ᴬ olduğundan yörüngeler birebir aynıdır. A'da *η*ₜ birikmiş hızın tamamını şimdi ölçekler; B'de her gradyan hıza girdiği andaki *η* ile girmiştir. *β*, yüzey ve gradyanın işareti bu eşdeğerliği bozmaz.

**Soru 5: c)** Doğru: 0,038. Karakteristik polinomun kökleri 0 < *ηλ* < 2(1 + *β*) için birim çemberin içindedir; *η* < 2·1,9/100 = 0,038. Düz SGD sınırı 0,02'dir; momentum sınırı yaklaşık 1,9 kat yükseltir.

### Konu 3: AdaGrad, RMSProp ve Adam

#### Önce hatırla

**Soru 1.** Koşul: *η* < 2/*λ*ₘₐₓ. Burada *λ*ₘₐₓ, Hessian'ın en büyük özdeğeridir. En dik yön öğrenme oranının üst sınırını belirler. Düz yönde ise aynı öğrenme oranı çok küçük kalır. Sonuç: dik yönde zikzak, düz yönde yavaş ilerleme.

**Soru 2.** Etkin pencere 1/(1 − *β*) = 10 adımdır. Daha eski değerlerin ağırlığı üstel olarak küçülür. *β* = 0,999 için pencere 1000 adımdır.

**Soru 3.** Mini-batch gradyanı, tam gradyanın yansız ama rastgele bir tahminidir. Varyansı 1/*B* ile düşer. Bu derste ikinci moment *E*[*g*²] hem gradyanın büyüklüğünü hem bu gürültüyü içerir.

#### Kendini sına

**Soru 1: b)** Doğru: +0,01. *m̂*₁ = *g*₁, *v̂*₁ = *g*₁²; adım −*η* *g*₁/|*g*₁| = −0,01·(−1) = +0,01. Gradyan negatif olduğu için *θ* artar. SGD olsaydı +0,04 olurdu; Adam'da gradyanın büyüklüğü sadeleşir. Düzeltmesiz sürüm 3,16× büyük adım verirdi.

**Soru 2: d)** Doğru: *E*[*v*ₜ] = (1 − *β*₂ᵗ) *g*² ve gradyan sabit. 1 − 0,990045 = 0,009955. *v*₁₀ = 0,009955·4 = 0,03982. Düzeltme 0,03982/0,009955 = 4 verir; sabit gradyanda *v̂* tam gerçek değerdir. Birinci seçenek düzeltmeyi unutmanın sorun olmadığını söylerdi; *v*₁₀ aslında 100 kat küçüktür.

**Soru 3: a)** Doğru: *G*₂ = 3² + 4² = 25, √(*G*₂) = 5, adım 1·4/5 = 0,8. 4/7 gradyanları (3+4) toplamak olurdu; AdaGrad *kareleri* toplar. 4/√4 yalnız son gradyanın karesini alır; geçmişi unutur. Birinci adım 3/3 = 1 idi.

**Soru 4: c)** Doğru: Adam'ın *m̂*/√(*v̂*) oranında *c* sadeleşir. SGD'nin adımı *ηg*; *g* 100 kat büyür, adım 100 kat büyür. Bu yüzden SGD'de kayıp ölçeği değişince öğrenme oranı yeniden ayarlanır; Adam'da ayarlanmaz.

**Soru 5: b)** Doğru: *v*₁ = 0,01·0,25 = 0,0025, √(*v*₁) = 0,05; adım 0,001·0,5/0,05 = 0,01. Genel: *η*/√(1 − *ρ*) = 0,001/0,1 = 0,01. Adam'da bias düzeltmesi bu 10 katı ortadan kaldırır. Karekök unutulursa 0,1 seçeneği çıkar.

### Konu 4: Ağırlık sönümü ve AdamW

#### Önce hatırla

**Soru 1.** *t* = 1 için bias düzeltmesinden sonra *m̂*₁ = *g*₁ ve *v̂*₁ = *g*₁² olur. Adım *η* *g*₁/(|*g*₁| + *ε*) ≈ *η* sign(*g*₁). Gradyanın ölçeği sadeleşir.

**Soru 2.** Her parametrenin adımını kendi gradyan ölçeğine böler. Gradyanı büyük olan parametrenin √(*v̂*) değeri büyüktür; adımı *η* civarında kalır. Gradyanı küçük olan parametre de benzer büyüklükte adım atar. Bu dersin sorusu: aynı bölme sönüm terimine de uygulanırsa ne olur?

**Soru 3.** Ağırlık matrisi *W* 10×100 şeklindedir: 1000 parametre. Sapma vektörü *b* 10 elemanlıdır: 10 parametre. Sapmalar parametrelerin küçük bir kesridir; bu derste sönüm kararında rol oynar.

#### Kendini sına

**Soru 1: a)** Doğru: *θ*′ = 2 − 0,1 (0,5 + 0,02) = 2 − 0,052 = 1,948. Ağırlık sönümü biçiminden de aynı çıkar: (1 − 0,001)·2 − 0,05 = 1,998 − 0,05 = 1,948. Diğer seçenekler terimlerden birini atlar ya da yanlış ölçekler.

**Soru 2: c)** Doğru: sönüm payı *ηλθ*/(√(*v̂*′) + *ε*) ile orantılıdır; paydadaki √(*v̂*′) 10 kat büyükse pay 10 kat küçülür. Kare almak yok: *v̂* zaten kare ortalamasıdır ve kökü alınmıştır. AdamW'de bu bölme olmadığı için pay aynı olurdu.

**Soru 3: d)** Doğru: terim gradyana girerse Adam onu da √(*v̂*) ile böler; bu da Adam+L2'dir. AdamW sönümü moment hesabının dışında tutar; sönüm her parametrede *ηλθ* olur. Bellek ya da işaret sorunu yoktur; sonuç gerçekten değişir (Şekil 2 ve Şekil 4).

**Soru 4: b)** Doğru: ∂*y*/∂*x* = *W*, *b*'ye bağlı değildir. Sapmayı küçültmek duyarlılığı düşürmez; yalnız çıktıyı sıfıra doğru kaydırır. Kodun 5. bölümünde *b*, 5'ten 1,95'e indi. Gradyan sönümü "yok etmez"; denge noktasını değiştirir.

**Soru 5: a)** Doğru: *ηλ* = 5×10⁻⁵. Zaman sabiti 1/(*ηλ*) = 20 000. (1 − 5×10⁻⁵)²⁰⁰⁰⁰ ≈ *e*⁻¹. 1/*λ* = 20 olurdu; *η* çarpanı unutulmuş olur. Sönüm hızı yalnız *λ*'ya değil, *ηλ* çarpımına bağlıdır.

### Konu 5: Öğrenme oranı çizelgeleri ve warmup

#### Önce hatırla

**Soru 1.** 1/*B* ile düşer. Batch'i 4 katına çıkarırsan varyans dörtte birine iner. Bu derste "gürültü tabanı" ve ölçekleme kuralı bu gerçeğe dayanır.

**Soru 2.** Bias düzeltmesinden sonra *m̂*₁ = *g*₁, *v̂*₁ = *g*₁²; adım *η* sign(*g*₁). Her parametre gradyan ölçeğinden bağımsız olarak *η* kadar oynar.

**Soru 3.** Her adımda ağırlık (1 − *η*ₜ*λ*) ile çarpılır; hız *η*ₜ*λ* çarpımıdır. *η*ₜ çizelgeyle değişirse sönüm de değişir.

#### Kendini sına

**Soru 1: c)** Doğru: *t* = *T*/2 için cos(*π*/2) = 0; *η* = *η*ₘᵢₙ + (1/2)(*η*₀ − *η*ₘᵢₙ) = 0,02 + 0,09 = 0,11. Yani (*η*₀ + *η*ₘᵢₙ)/2. 0,10 ancak *η*ₘᵢₙ = 0 olsaydı doğru olurdu. Kosinüs ortada hızlı azalır, ama tam ortada değeri iki ucun ortasıdır.

**Soru 2: a)** Doğru: *V* *η* ile doğru orantılıdır; 4 kat düşer. Ortalamanın yakınsama hızı (1 − *ηλ*)ᵗ'dir; küçük *ηλ* için `e^(−ηλt)`; üstteki *ηλ* 4 kat küçülür, yani zaman sabiti 4 kat uzar. Taban ile hız arasındaki bu takas çizelgenin nedenidir. *V* karesel değil doğrusal bağımlıdır; 16 yanlış.

**Soru 3: d)** Doğru: *t* = 1 için *m̂*₁ = *g*₁ ve oran 1 olur; kararlı durumda gürültünün oranı √((1 − *β*₁)/(1 + *β*₁)) = 0,229. 1/0,229 ≈ 4,4. Pencere uzunluğu (10) doğrudan oran değildir; oran varyans formülünden çıkar. Bu fark ilk adımları sakinleştirmek için warmup gerekçelerinden biridir.

**Soru 4: b)** Doğru: *k* = 512/64 = 8, *η*′ = 8·0,05 = 0,4. Kuralın varsayımı, *k* adımda ağırlıkların az değişmesidir; eğitimin başında bozulur, bu yüzden warmup önerilir. 0,05 kalırsa adım sayısı 8 kat azaldığı için toplam ilerleme düşer. 0,006 = 0,05/8 tam ters yöndedir.

**Soru 5: b)** Doğru: pratik kural dipten yaklaşık onda biri. Dip kararlılık sınırına yakındır ve kayıp orana geç tepki verdiği için dip gerçekten uygun orandan sağdadır. 10⁻⁴ düz bölgededir; kayıp o oranda neredeyse hiç düşmez. 1 patlama bölgesine çok yakındır.

## Ders özeti

- Gradyan inişi *θ*ₜ = *θ*ₜ₋₁ − *η**g*ₜ kuralıyla çalışır. İkinci dereceden yüzeyde *η* < 2/*λ*ₘₐₓ gerekir; en iyi oran 2/(*λ*ₘᵢₙ + *λ*ₘₐₓ), hız (*κ* − 1)/(*κ* + 1) olur. Kötü koşullu yüzeyde dik eksen zikzak çizer.
- Mini-batch gradyanı yansızdır; varyansı 1/*B* ile düşer. Batch'i *k* kat büyütürken *η*'yı *k* kat büyüt; büyük batch'te warmup gerekir.
- Momentum gradyanların üstel hareketli ortalamasını kullanır; ortalama yaklaşık 1/(1 − *β*) adıma bakar. PyTorch biçiminde etkin adım *η*/(1 − *β*) olur. *κ* = 100'de hatayı 1000 kat küçültmek 345 yerine yaklaşık 34 adım sürer. Nesterov gradyanı ileri noktada hesaplar.
- AdaGrad eski gradyanları hiç unutmaz; RMSProp unutur. Adam birinci ve ikinci momenti bias düzeltmesiyle birleştirir. İlk adım yaklaşık *η* büyüklüğündedir ve adım gradyan ölçeğinden bağımsızdır.
- SGD'de L2 ile ağırlık sönümü aynıdır. Adam'da L2, sönümü √*v̂* ile böler ve parametreler arasında eşitsiz sönüm verir. AdamW sönümü moment hesabının dışına alır: *θ*ₜ = (1 − *ηλ*)*θ*ₜ₋₁ − *η**m̂*ₜ/(√*v̂*ₜ + *ε*).
- Sabit *η* hem hız hem düşük gürültü tabanı veremez. Çizelge önce küçükten çıkar (warmup), sonra azalır; kosinüs yaygın seçimdir. Toplam adım *T* baştan bilinmelidir. Aralık testi *η*ₘₐₓ seçmeye yarar.

## Gezinme

- Önceki ders: Derin Öğrenme 3.2 — Geri yayılım (yakında)
- Sonraki ders: Derin Öğrenme 3.4 — Eğitimi kararlı kılmak (yakında)
- Aşama dizini: [Derin Öğrenme 3 — Derin öğrenme çekirdeği: dizin](https://rose-omer.github.io/ml-yol-haritasi/asama-3/index.html)
- Kod (depo): [https://github.com/rose-omer/ml-yol-haritasi](https://github.com/rose-omer/ml-yol-haritasi)

## Kaynaklar

Kaynak 1: [Understanding Deep Learning (Prince)](https://udlbook.github.io/udlbook/) — Konu 1: gradyan inişi, SGD ve mini-batch'i anlatan optimizasyon (fitting models) bölümü. Konu 2: optimizasyon ("Fitting models") bölümünde momentum ve Nesterov hızlandırılmış momentum alt bölümleri. Konu 3: Bölüm 6: Adam ve momentum. Konu 4: Bölüm 9: düzenlileştirme (L2 ve ağırlık sönümü). Konu 5: Bölüm 6: SGD, gürültülü gradyan ve öğrenme oranının etkisi.

Kaynak 2: [Deep Learning (Goodfellow, Bengio, Courville)](https://www.deeplearningbook.org/) — Konu 1: Bölüm 4.3 (gradyan tabanlı optimizasyon, Hessian ve koşul sayısı) ve Bölüm 8.1 (öğrenmenin saf eniyilemeden farkı; mini-batch algoritmaları bu bölümdedir) ve Bölüm 8.2.1 (kötü koşullanma). Konu 2: Bölüm 8.3 (Basic Algorithms): momentum ve Nesterov momentum. B yazımı burada. Konu 3: Bölüm 8.5: uyarlanabilir öğrenme oranlı algoritmalar (AdaGrad, RMSProp, Adam). Konu 4: Bölüm 7.1: L2 parametre cezası (ağırlık sönümü).

Kaynak 3: [Dive into Deep Learning](https://d2l.ai/) — Konu 1: 9. bölüm "Optimization Algorithms": 9.1 "Landscapes and Gradient Descent" ve 9.2 "Stochastic and Minibatch Gradient Descent". Konu 2: 9.4 "Momentum"; özdeğer ve etkin pencere analizi. Konu 3: 9.5 "Adam and AdamW" (eski Adagrad ve RMSProp sayfaları bu bölüme yönleniyor); kodlu anlatım. Konu 4: 2.7 "Weight Decay" ve 9.5 "Adam and AdamW"; kodlu anlatım. Konu 5: 9.7 "Schedules"; kodlu örnekler.

Kaynak 4: [Deep Learning Tuning Playbook](https://github.com/google-research/tuning_playbook) — Konu 1: batch boyutu ve öğrenme oranı üzerine bölüm. Konu 3: eniyileyici seçimi ve Adam'ın hiperparametreleri üzerine bölümler. Konu 5: batch boyutu seçimi ve eniyileyici hiperparametreleri (öğrenme oranı, çizelge, warmup) bölümleri.

Kaynak 5: [MIT 6.7960 Deep Learning](https://deeplearning6-7960.github.io/) — Konu 1: ders sitesindeki "How to train a neural net" dersi ve okuma listesi.

Kaynak 6: [Adam (2015)](https://arxiv.org/abs/1412.6980) — Konu 3: Algoritma 1 (varsayılanlar ve *ε*'un yeri), Bölüm 2.1 (adım büyüklüğünün sınırları, SNR, ölçek değişmezliği), Bölüm 3 (başlangıç bias düzeltmesinin türetmesi; bu dersin 4. başlığı). Konu 5: Bölüm 2 ve 3: ilk adımlarda bias düzeltmesi (bu dersin 3. başlığındaki ilk adım gürültüsünün arka planı).

Kaynak 7: [Decoupled Weight Decay Regularization, AdamW (2019)](https://arxiv.org/abs/1711.05101) — Konu 4: Bölüm 2: Önerme 1 (SGD'de eşdeğerlik), Önerme 2 ve 3 (uyarlanabilir yöntemlerde eşdeğer olmayış), Algoritma 1 (SGDW) ve Algoritma 2 (AdamW). Önermelerin ispatları Ek A'dadır.

Kaynak 8: [SGDR (Loshchilov ve Hutter, 2017)](https://arxiv.org/abs/1608.03983) — Konu 5: Bölüm 3, Denklem 5: kosinüs çizelgesi ve yeniden başlatma.

Kaynak 9: [Cyclical Learning Rates (Smith, 2015)](https://arxiv.org/abs/1506.01186) — Konu 5: Bölüm 3.3: LR aralık testinin özgün (doğrusal) biçimi.

Kaynak 10: [Super-Convergence (Smith ve Topin, 2017)](https://arxiv.org/abs/1708.07120) — Konu 5: "1cycle" çizelgesi.

Kaynak 11: [Accurate, Large Minibatch SGD (Goyal ve ark., 2017)](https://arxiv.org/abs/1706.02677) — Konu 5: Bölüm 2.1 doğrusal ölçekleme kuralı, Bölüm 2.2 kademeli warmup.

Takıldığın adımı yorumlara yaz; ders numarasını ve adımı belirt.
