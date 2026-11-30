# Derin Öğrenme 3.04 · 1/2 — Türev, zincir kuralı ve hesap grafı: gradyan, ileri ve geri mod

Derin Öğrenme Türkçe · Aşama 3 · Ders 04 · Parça 1/2 · Okuma süresi: yaklaşık 12 dk

**Ön koşul: **Derin Öğrenme 3.02 ve 3.03: aktivasyon türevleri ve kayıp. Türev kavramını bilmen yeter; gerisini bu parça baştan kurar.

## Bu parçada

- Türevi limit tanımından kurar, kısmi türevi ve gradyanı tanımlar, gradyanın en dik artış yönü olduğunu gösterirsin.
- Zincir kuralını tek ve çok değişkenli biçimde türetirsin; bir değişken iki yoldan etkilerse gradyanların toplandığını görürsün.
- Hesap grafını, ileri ve geri modu ve sayısal türevin adım büyüklüğünü (kesme ve yuvarlama hatası) gerekçeyle kurarsın.

## Önce hatırla

Önceki derslerden üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** MSE kaybı hangi olasılık varsayımından çıkar?

**Soru 2.** Softmax'ın girdisine her logite aynı *c* eklersek çıktı ne olur? Neden işe yarar?

**Soru 3.** Ders 2'de *σ*′(*z*) = *σ*(*z*)(1 − *σ*(*z*)) sonucunu hangi kuralla türettin?

## Neden gerekli

Ders 3'te bir kayıp *L*(*θ*) tanımladık. Eğitim için *L*'nin her parametreye göre türevi lazım: ∂*L*/∂*θ*ᵢ. Parametre sayısı milyonlarca olabilir. Bu türevleri nasıl bulursun?

- **Elle türet ve kodla.** Küçük ağda olur. 100 katmanlı ağda hata kaçınılmaz; her mimari değişikliğinde yeniden yazman gerekir.
- **Sayısal türev.** *θ*ᵢ'yi biraz oynat, kaybın değişimine bak. İleri farkla *n* + 1, merkezi farkla 2*n* ileri geçiş ister (*n*: parametre sayısı). *n* = 10⁶ ise bir adım için bir ya da iki milyon ileri geçiş; çok yavaş.
- **Otomatik türev.** Ağın hesabını bir graf olarak kaydet, zincir kuralını makineye uygulat. Bir geri geçiş, bütün *n* türevi, tek bir ileri geçişin birkaç katı maliyetle verir.

Bu ders otomatik türevin kuramını kurar: türev, zincir kuralı, hesap grafı, ileri ve geri mod. Sayısal türevi de öğreniriz, çünkü onu eğitimde kullanmayız ama *doğrulamada* her zaman kullanırız. Ders 5'te bu kuramı sıfırdan kodlayacağız.

## Sezgi

### Türev: yerel eğim

Bir eğrinin bir noktasına çok yakından bakınca eğri neredeyse düz görünür. Bu düz çizginin eğimi türevdir. Kesen doğrunun eğimi, iki nokta birbirine yaklaştıkça teğetin eğimine yaklaşır.

![Kesen doğruların eğimi h sıfıra giderken teğetin eğimine yaklaşır](gorsel/sek-01.png)

*Şekil 1. *f*(*x*) = *x*² için kesenler ve teğet. Noktalar formülden hesaplandı: (1 + *h*)². Kesen eğimi 2 + *h*.*

### Gradyan: çok değişkenli eğim

İki girdili *f*(*x*, *y*) bir yüzeydir. Her noktada "en dik yukarı" bir yön vardır. Bu yönü gösteren vektöre gradyan (gradient) denir. Seviye eğrilerine (aynı *f* değerli noktalar) diktir.

![Seviye eğrileri ve gradyan okları; gradyan eğrilere diktir ve en dik artış yönünü gösterir](gorsel/sek-02.png)

*Şekil 2. *f* = *x*² + 3*y*²: seviye eğrileri (elipsler) ve üç noktada gradyan oku. Eksenler aynı ölçekte çizildi; okların eğrilere dikliği görsel olarak doğrudur.*

### Hesap grafı: ifadeyi parçalara bölmek

*L* = (*wx* + *b* − *y*)² ifadesi tek hamlede hesaplanmaz; küçük adımlara bölünür: çarp, topla, çıkar, kare al. Her adımın sonucu bir *düğümdür*. Her düğüm yalnız basit bir işlemin sonucudur ve basit işlemin türevini biliriz. Zincir kuralı, bu basit türevleri çarparak bütünün türevini verir.

![L = (wx + b − y)² hesap grafı: her düğümün değeri ve gradyanı](gorsel/sek-03.png)

*Şekil 3. *L* = (*wx* + *b* − *y*)² grafı; *x* = 2, *y* = 5, *w* = 3, *b* = 1. Her kutuda düğümün değeri (ileri geçiş) ve *L*'nin ona göre türevi (geri geçiş). Değerler Elle örnek bölümünde adım adım hesaplanıyor.*

## Matematik: adım adım

### 1. Türev tanımı

*f*: ℝ → ℝ için *x* noktasındaki türev, limit varsa:

![Formül: f'(x)=\lim_{h\to0}\frac{f(x+h)-f(x)}{h}](gorsel/form-01.png)

Burada *h* küçük bir artımdır. Pay, *f*'nin değişimidir; payda, girdinin değişimidir. Oran, ortalama eğimdir (kesenin eğimi). Limit, anlık eğimdir.

**Örnek: *f*(*x*) = *x*².** ((*x* + *h*)² − *x*²)/*h* = (*x*² + 2*xh* + *h*² − *x*²)/*h* = (2*xh* + *h*²)/*h* = 2*x* + *h*. *h* → 0 için 2*x*. Yani *f*′(*x*) = 2*x*. Şekil 1'de *x* = 1: kesen eğimi 2 + *h*; *h* = 1,5 için 3,5; *h* = 0,75 için 2,75; limit 2.

**Yerel doğrusal yaklaşım.** Türev var ise küçük *h* için *f*(*x* + *h*) ≈ *f*(*x*) + *f*′(*x*) *h*. Daha kesin yazılışı: *f*(*x* + *h*) = *f*(*x*) + *f*′(*x*)*h* + *o*(*h*); burada *o*(*h*), *h*'ya bölününce 0'a giden bir artık anlamına gelir. Bu ders boyunca "türev = en iyi doğrusal yaklaşım" bilgisini kullanacağız.

Temel kurallar: (*f* + *g*)′ = *f*′ + *g*′; (*fg*)′ = *f*′*g* + *fg*′; (*cf*)′ = *cf*′. Üs ve sık fonksiyonlar: (*x*ⁿ)′ = *nx*ⁿ⁻¹, (*e*ˣ)′ = *e*ˣ, (ln *x*)′ = 1/*x*, (tanh *x*)′ = 1 − tanh² *x* (Ders 2).

### 2. Kısmi türev ve gradyan

*f*: ℝⁿ → ℝ olsun, *x* = (*x*₁, …, *x*ₙ). **Kısmi türev** (partial derivative) ∂*f*/∂*x*ᵢ, diğer bütün girdileri sabit tutup yalnız *x*ᵢ'yi oynatmaktır:

![Formül: \frac{\partial f}{\partial x_i}=\lim_{h\to0}\frac{f(x_1,\dots,x_i+h,\dots,x_n)-f(x_1,\dots,x_n)}{h}](gorsel/form-02.png)

*f*(*x*, *y*) = *x*² + 3*y*² için ∂*f*/∂*x* = 2*x* (*y* sabit sayı gibi), ∂*f*/∂*y* = 6*y*. **Gradyan**, bütün kısmi türevlerin vektörüdür:

![Formül: \nabla f(x)=\Bigl(\frac{\partial f}{\partial x_1},\dots,\frac{\partial f}{\partial x_n}\Bigr)\in\mathbb{R}^n](gorsel/form-03.png)

Örnekte ∇*f*(1, 1) = (2, 6).

**Yerel doğrusal yaklaşım (çok değişkenli).** *f* türevlenebilir ise *f*(*x* + *h*) = *f*(*x*) + ∇*f*(*x*)ᵀ*h* + *o*(‖*h*‖), *h* ∈ ℝⁿ. Türevlenebilirlik budur: yerel olarak doğrusal bir fonksiyon bütün yönlerde yaklaşıklık sağlar. (Kısmi türevlerin varlığı tek başına buna yetmez; sinir ağlarındaki fonksiyonlar parçalı düzgün olduğundan pratikte bu sorun çıkmaz.)

### 3. Gradyan, en dik artış yönüdür

*u* birim vektör olsun (‖*u*‖ = 1); bu bir yön. *x*'ten *u* yönünde küçük bir adım *t* at: *h* = *tu*.

![Türetme kartı: 3. Gradyan, en dik artış yönüdür](gorsel/tur-01.png)

*Türetme kartı: Gradyan, en dik artış yönüdür (adımlar numaralı, sonuç kutusu en altta).*

### 4. Zincir kuralı

**Tek değişkenli.** *y* = *f*(*g*(*x*)). Amaç *dy*/*dx*.

![Türetme kartı: 4. Zincir kuralı](gorsel/tur-02.png)

*Türetme kartı: Zincir kuralı (adımlar numaralı).*

Leibniz yazımı: *dy*/*dx* = *dy*/*du*·*du*/*dx*. Örnek: *y* = (3*x* + 1)²; *u* = 3*x* + 1, *y* = *u*²: 2*u*·3 = 6(3*x* + 1).

**Çok değişkenli.** *z* = *f*(*u*₁, …, *u*ₖ) ve her *u*ᵢ bir *x*'in fonksiyonu olsun.

![Türetme kartı: 4. Zincir kuralı](gorsel/tur-03.png)

*Türetme kartı: Zincir kuralı (adımlar numaralı).*

![Formül: \frac{dz}{dx}=\sum_{i=1}^{k}\frac{\partial f}{\partial u_i}\,\frac{du_i}{dx}](gorsel/form-04.png)

Girdi birden çoksa (*u*ᵢ = *u*ᵢ(*x*₁, …, *x*ₘ)) her *x*ⱼ için aynı kural, kısmi türevlerle: ∂*z*/∂*x*ⱼ = Σᵢ ∂*f*/∂*u*ᵢ∂*u*ᵢ/∂*x*ⱼ.

### 5. Bir değişken iki yoldan etkilerse türevler toplanır

*z* = *x*·*x* ifadesini *a* = *x*, *b* = *x*, *z* = *a*·*b* diye iki düğümle yaz. *x*, *z*'yi iki ayrı yoldan etkiler (*x* → *a* → *z* ve *x* → *b* → *z*; Şekil 4). Zincir kuralının çok değişkenli biçimi, tam olarak iki yolun toplamıdır:

![Formül: \frac{dz}{dx}=\underbrace{\frac{\partial z}{\partial a}\frac{da}{dx}}_{b\cdot1}+\underbrace{\frac{\partial z}{\partial b}\frac{db}{dx}}_{a\cdot1}=b+a=2x](gorsel/form-05.png)

![Bir değişken iki yoldan z'yi etkiler: iki yolun türevleri toplanır](gorsel/sek-04.png)

*Şekil 4. *z* = *a*·*b* ve *a* = *b* = *x*. İki yolun katkısı toplanır: *x* = 3 için 3 + 3 = 6, beklenen 2*x* = 6.*

Bu, otomatik türevin en önemli kuralıdır: **bir düğüm birden fazla düğümde kullanılıyorsa, ona gelen gradyanlar toplanır.** Ders 5'te bunu `+=` ile kodlayacağız.

Örnek: *z* = *a*·*b*, *a* = *x*², *b* = *x* + 1, *x* = 2 için. *a* = 4, *b* = 3. *dz*/*dx* = *b*·2*x* + *a*·1 = 3·4 + 4·1 = 16. Denetle: *z* = *x*²(*x* + 1) = *x*³ + *x*², *z*′ = 3*x*² + 2*x* = 12 + 4 = 16. ✓

### 6. Hesap grafı

**Hesap grafı** (computational graph), bir hesabı adım adım gösteren yönlü, döngüsüz bir graftır:

- **Düğüm** (node): bir ara değer (skaler ya da tensör). Girdiler ve parametreler yaprak düğümdür.
- **Kenar** (edge): *a* → *c*, *c*'nin hesabında *a*'nın kullanıldığını söyler.
- **Yerel türev**: kenar üzerindeki ∂*c*/∂*a*. Yalnız tek bir basit işlemin türevidir ve işlemin girdi değerlerinden hesaplanır.

Temel işlemlerin yerel türevleri:

![Tablo](gorsel/tab-01.png)

**Geri geçiş kuralı.** Çıktı düğümü *L* olsun. Her düğüm *a* için "adjoint" *ā*: = ∂*L*/∂*a* tanımla. Başlangıç: *L̄* = 1. Bir *a* düğümünü kullanan düğümler *c*₁, …, *c*ᵣ ise bölüm 4'ün çok değişkenli zincir kuralından:

![Formül: \bar a=\frac{\partial L}{\partial a}=\sum_{j=1}^{r}\frac{\partial L}{\partial c_j}\,\frac{\partial c_j}{\partial a}=\sum_{j=1}^{r}\bar c_j\,\frac{\partial c_j}{\partial a}](gorsel/form-06.png)

Bu formülü, *a*'yı kullanan bütün düğümlerin *c̄*ⱼ değerleri hazır olunca uygulayabiliriz. O yüzden çıktıdan girdiye, grafın ters topolojik sırasıyla ilerleriz (Ders 5).

Eşdeğer ifade: ∂*L*/∂*a*, *a*'dan *L*'ye giden *bütün yolların* (yerel türev çarpımlarının) toplamıdır. Geri geçiş bu yol toplamını paylaşımlı hesaplar; aynı alt yolları tekrar tekrar çarpmaz.

### 7. İleri mod ve geri mod

Fonksiyon *f*: ℝⁿ → ℝᵐ olsun. Jacobian *J* ∈ ℝᵐˣⁿ, *J*ₖᵢ = ∂*f*ₖ/∂*x*ᵢ (Ders 6'da ayrıntılı).

**İleri mod** (forward mode). Bir girdi yönünü seç: *ẋ* = *e*ᵢ (yalnız *x*ᵢ birim hızla oynar). Her düğümle birlikte onun *teğetini* *ċ* = ∂*c*/∂*x*ᵢ taşı. Kural: *c* düğümü *a* ve *b*'den hesaplanıyorsa *ċ* = ∂*c*/∂*aȧ* + ∂*c*/∂*bḃ*. Bir ileri geçiş, *J*'nin *i*. sütununu (bütün çıktıların *x*ᵢ'ye göre türevini) verir. Tüm *J* için *n* geçiş gerekir. İkili sayılarla (dual numbers, *a* + *ȧ* *ε*, *ε*² = 0) kolayca kodlanır.

**Geri mod** (reverse mode). Bir çıktı seç: *f̄* = *e*ₖ. Adjoint'leri çıktıdan girdiye taşı (bölüm 6). Bir geri geçiş, *J*'nin *k*. satırını (*f*ₖ'nin bütün girdilere göre türevini) verir. Tüm *J* için *m* geçiş gerekir.

![Jacobian'ın bir sütununu ileri mod, bir satırını geri mod bulur](gorsel/sek-05.png)

*Şekil 5. Bir ileri geçiş Jacobian'ın bir sütununu, bir geri geçiş bir satırını verir. Örnek Jacobian 3 çıktı × 6 girdi.*

![Tablo](gorsel/tab-02.png)

**Sinir ağında:** çıktı tek sayı olan kayıptır (*m* = 1); girdi sayısı parametre sayısıdır (*n* milyonlar, yüz milyonlar). Geri mod 1 geçişle bütün gradyanı verir; ileri mod *n* geçiş ister. Kod çıktısı: *n* = 10⁶ için ileri mod 10⁶ geçiş, geri mod 1.

**Maliyet.** Geri geçişin maliyeti, ileri geçişin sabit bir katıdır (tipik olarak birkaç kat; bu "ucuz gradyan ilkesi"dir; sabit işleme göre değişir ve bu derste ölçmedik). Bedeli bellektir: geri geçiş, ileri geçişte hesaplanan ara değerlere (aktivasyonlar) ihtiyaç duyar; bu yüzden eğitim belleği ağın derinliğiyle büyür.

> **Sonuç.** Derin öğrenme geri modu kullanır (reverse-mode automatic differentiation); adı "geri yayılım"dır (backpropagation). Çünkü kayıp skalerdir (*m* = 1) ve parametre çoktur (*n* büyük).

### 8. Sayısal türev, hata mertebesi ve adım büyüklüğü

Türev tanımındaki limiti küçük bir *h* ile taklit edebiliriz.

- **İleri fark:** (*f*(*x* + *h*) − *f*(*x*))/*h*.
- **Merkezi fark:** (*f*(*x* + *h*) − *f*(*x* − *h*))/2*h*.

**Kesme hatası (Taylor).** *f*(*x* + *h*) = *f* + *hf*′ + *h*²/2*f*′′ + *h*³/6*f*′′′ + … (tüm türevler *x*'te).

![Türetme kartı: 8. Sayısal türev, hata mertebesi ve adım büyüklüğü](gorsel/tur-04.png)

*Türetme kartı: Sayısal türev, hata mertebesi ve adım büyüklüğü (adımlar numaralı).*

**Yuvarlama hatası.** Bilgisayar *f*'yi göreli *ε* kadar yanlış hesaplar (float64 için *ε* ≈ 2,2×10⁻¹⁶, makine epsilonu). Pay iki yakın sayının farkıdır; her değer en çok *ε*|*f*| kadar yanlış olduğundan farkın hatası en çok ≈ 2*ε*|*f*|'dir. İleri farkta bu *h*'ye bölünür: yuvarlama hatası ≈ 2*ε*|*f*|/*h*. Merkezi farkta 2*h*'ye bölünür: ≈ *ε*|*f*|/*h*. İkisi de *h* küçüldükçe büyür.

![Türetme kartı: 8. Sayısal türev, hata mertebesi ve adım büyüklüğü](gorsel/tur-05.png)

*Türetme kartı: Sayısal türev, hata mertebesi ve adım büyüklüğü (adımlar numaralı).*

![Sayısal türev hatası adım büyüklüğüne göre: V biçimli eğri, en iyi h ileri farkta yaklaşık 1e-8, merkezi farkta 1e-5](gorsel/sek-06.png)

*Şekil 6. sin *x* için *x* = 1'de gerçek hata (float64, kodla hesaplandı). Sol tarafta yuvarlama, sağ tarafta kesme hatası baskın: V biçimi. Yeşil noktalar en iyi *h*.*

> **Sonuç.** Float64'te merkezi fark kullan; *h* ≈ 10⁻⁵ (girdinin ölçeğine göre ayarla). İleri fark için *h* ≈ 10⁻⁸. *h* çok küçük olursa (10⁻¹⁵) hata büyür; *x* + *h* = *x* olursa türev 0 çıkar. Float32'de *ε* ≈ 1,2×10⁻⁷; en iyi hata yalnız ≈ 10⁻⁵ olur: gradyan denetimini float64'te yap. Merkezi farkla sayısal gradyan 2*n* değerlendirme ister; eğitimde kullanılmaz, yalnız otomatik türevi doğrulamak içindir.

## Parça özeti

- Gradyan, kısmi türevlerin vektörüdür ve en dik artış yönünü gösterir; zincir kuralı yerel türevleri çarpar.
- Bir düğüm birden çok yerde kullanılıyorsa ona gelen gradyanlar toplanır. Kayıp skaler olduğundan geri mod bütün gradyanı tek geçişte verir.
- Sayısal türevde merkezi farkı kullan; float64'te *h* ≈ 10⁻⁵. Sayısal türev eğitimde değil, doğrulamada kullanılır.

## Cevaplar

### Önce hatırla

**Soru 1.** Gürültünün sabit varyanslı Gauss (normal) olması varsayımından. Negatif log-olabilirlikteki Σ(*y*ₙ − *f*ₙ)² terimi MSE'dir (Ders 3).

**Soru 2.** Değişmez; *e*ᶜ pay ve paydadan sadeleşir. Bu özellik, en büyük logiti çıkararak taşmayı önlemeyi (log-sum-exp hilesi) mümkün kılar.

**Soru 3.** Zincir kuralıyla: *σ* = (1 + *e*⁻ᶻ)⁻¹; dış fonksiyon *u*⁻¹, iç fonksiyon *u* = 1 + *e*⁻ᶻ. Bu derste kuralı baştan, ispatıyla ve grafla kuracağız.

## Gezinme

- Önceki ders: Derin Öğrenme 3.03 — Kayıp fonksiyonları (yakında)
- Sonraki parça: Derin Öğrenme 3.04 · 2/2 — Türev, zincir kuralı ve hesap grafı: elle örnek, kod, hatalar ve sınav (yakında)
- Aşama dizini: [Derin Öğrenme 3 — Derin öğrenme çekirdeği: dizin](https://rose-omer.github.io/ml-yol-haritasi/asama-3/index.html)
- Kod (depo): [https://github.com/rose-omer/ml-yol-haritasi](https://github.com/rose-omer/ml-yol-haritasi)
