# Derin Öğrenme 3.02 · 1/2 — Aktivasyon fonksiyonları: altı fonksiyon, türevleri, doygunluk

Derin Öğrenme Türkçe · Aşama 3 · Ders 02 · Parça 1/2 · Okuma süresi: yaklaşık 14 dk

**Ön koşul: **Derin Öğrenme 3.01: doğrusal katmanların tek katmana çökmesi ve XOR. Önce hatırla bölümündeki üç soru bunu yoklar. Çarpım kuralını ve zincir kuralını bilmen yeter; Ders 4 ikisini baştan kurar.

## Bu parçada

- Aktivasyonun neden gerekli olduğunu ve altı fonksiyonu iki ailede görürsün: sigmoid, tanh, ReLU, Leaky ReLU, GELU, SiLU.
- Her fonksiyonun türevini adım adım türetirsin: *σ*′ = *σ*(1 − *σ*), tanh′ = 1 − tanh², GELU′ = Φ + *zϕ*, SiLU′.
- Doygunluğu, sıfır merkezli çıkışı ve ölü ReLU'yu açıklarsın; evrensel yaklaşım teoreminin ReLU sezgisini kurarsın.

## Önce hatırla

Önceki dersten üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** `X` şekli `(N, D_in)` ise doğrusal katmanın `W`, `b` ve `Y` şekilleri nedir?

**Soru 2.** İki doğrusal katmanın arasına hiçbir şey koymazsan ağ ne olur? Kanıtın ana adımı nedir?

**Soru 3.** Doğrusal bir model XOR'u neden öğrenemez?

## Neden gerekli

Ders 1'de gördük: doğrusal katmanlar üst üste konunca yine doğrusal kalır. XOR bunun somut bedeliydi. Çıkış yolunu da gördük: katmanlar arasına max(0, *z*) gibi doğrusal olmayan bir adım koymak.

Bu adıma **aktivasyon fonksiyonu** (activation function) denir. Her nöron önce *z* = *w*ᵀ*x* + *b* hesaplar. Sonra *y* = *φ*(*z*) uygular. Burada *φ* eleman bazlı çalışır: tensörün her elemanına ayrı ayrı uygulanır, şekil değişmez.

Aktivasyon seçimi eğitimin hızını ve başarısını doğrudan etkiler. Üç soru sorarız:

- Çıkış aralığı ne? (Sınırlı mı, sınırsız mı?)
- Türev ne yapar? Büyük |*z*| için sıfıra gider mi? Gradyan (gradient) geri geçişte bu türevle çarpılır; sıfırsa öğrenme durur.
- Çıkış sıfır merkezli mi?

Ders 4 ve 5'te geri yayılım (backpropagation) öğrenilecek. Şimdilik bilmen yeterli: bir aktivasyonun türevi geri geçişteki gradyanı çarpar. Bu yüzden her aktivasyon için türevi de türeteceğiz.

## Sezgi

Altı fonksiyon, iki aile:

- **S biçimli (sigmoidal)**: sigmoid ve tanh. İki uçta yataylaşır; çıkış sınırlıdır.
- **ReLU ailesi**: ReLU, Leaky ReLU, GELU, SiLU. İlk ikisi parçalı doğrusaldır; GELU ve SiLU pürüzsüzdür. Pozitif tarafta (yaklaşık) *y* = *z* gibi davranır; sınırsızdır.

![Sigmoid ve tanh eğrileri; ikisi de uçlarda yataylaşır](gorsel/sek-01.png)

*Şekil 1. Sigmoid ve tanh. Değerler formülden hesaplandı. Uçlarda eğri yataylaşır.*

![ReLU, Leaky ReLU, GELU ve SiLU eğrileri](gorsel/sek-02.png)

*Şekil 2. ReLU ailesi. GELU ve SiLU, ReLU'nun köşesini yumuşatır ve negatif tarafta küçük bir çukur oluşturur.*

Şekil 2'de dikkat et: GELU ve SiLU monoton değildir. Sıfırın solunda eksi değerlere iner, bir en küçük değerden geçer; *z* → −∞ giderken yeniden sıfıra yaklaşır. ReLU monotondur.

![Aktivasyonların türevleri; sigmoid türevi en çok 0,25](gorsel/sek-03.png)

*Şekil 3. Türevler. Sigmoid ve tanh türevi uçlarda sıfıra gider. ReLU türevi pozitifte 1, negatifte 0'dır.*

## Matematik: adım adım

### 1. Doğrusal olmama neden gerekir (özet)

Ders 1, bölüm 8: *M* doğrusal katman tek doğrusal katmana çöker. Aralara *φ* koyunca *y* = *W*₂ *φ*(*W*₁*x* + *b*₁) + *b*₂ olur. *φ* doğrusal değilse bu ifade *Wx* + *b* biçiminde yazılamaz. Derinlik anlam kazanır. Ders 1'in XOR örneğinde *φ* = ReLU idi.

### 2. Sigmoid

![Formül: \sigma(z) = \frac{1}{1+e^{-z}}](gorsel/form-01.png)

Çıkış aralığı (0, 1). *z* → +∞ için *e*⁻ᶻ → 0, *σ* → 1. *z* → −∞ için *e*⁻ᶻ → ∞, *σ* → 0. *σ*(0) = 1/2.

**Simetri:** 1 − *σ*(*z*) = (1 + *e*⁻ᶻ − 1)/(1 + *e*⁻ᶻ) = *e*⁻ᶻ/(1 + *e*⁻ᶻ) = 1/(*e*ᶻ + 1) = *σ*(−*z*). Son adımda pay ve paydayı *e*ᶻ ile çarptık.

**Türev.**

![Türetme kartı: 2. Sigmoid](gorsel/tur-01.png)

*Türetme kartı: Sigmoid (adımlar numaralı, sonuç kutusu en altta).*

### 3. tanh

![Formül: \tanh(z)=\frac{e^{z}-e^{-z}}{e^{z}+e^{-z}}](gorsel/form-02.png)

Aralık (−1, 1). Tek fonksiyondur: tanh(−*z*) = −tanh(*z*). tanh(0) = 0. Sigmoid ile ilişki:

![Formül: 2\sigma(2z)-1 = \frac{2}{1+e^{-2z}}-1 = \frac{1-e^{-2z}}{1+e^{-2z}} = \frac{e^{z}-e^{-z}}{e^{z}+e^{-z}} = \tanh(z)](gorsel/form-03.png)

(Son eşitlikte pay ve paydayı *e*ᶻ ile çarptık.) Yani tanh, ölçeklenmiş ve kaydırılmış sigmoiddir.

**Türev.** *u* = *e*ᶻ − *e*⁻ᶻ ve *v* = *e*ᶻ + *e*⁻ᶻ olsun. *u*′ = *e*ᶻ + *e*⁻ᶻ = *v*, *v*′ = *e*ᶻ − *e*⁻ᶻ = *u*.

![Türetme kartı: 3. tanh](gorsel/tur-02.png)

*Türetme kartı: tanh (adımlar numaralı).*

Çapraz denetim: tanh(*z*) = 2*σ*(2*z*) − 1 ifadesinin türevi 4 *σ*′(2*z*), yani 4*σ*(2*z*)(1 − *σ*(2*z*)). *σ*(2*z*) = (1 + *t*)/2 (*t* = tanh *z*) koyarsak 4·(1 + *t*)/2·(1 − *t*)/2 = 1 − *t*². Aynı sonuç.

> **Sonuç.**
>
> ![Formül: \tanh'(z) = 1-\tanh^2(z)\in(0,1]](gorsel/form-04.png)
>
> tanh ′(0) = 1. Sigmoid'in en çok 0,25'lik türevine göre dört kat büyük başlar.

### 4. ReLU ve Leaky ReLU

![Formül: \mathrm{ReLU}(z)=\max(0,z)=\begin{cases} z & z>0\\ 0 & z\le0\end{cases}\qquad \mathrm{ReLU}'(z)=\begin{cases} 1 & z>0\\ 0 & z<0\end{cases}](gorsel/form-05.png)

Aralık [0, ∞). *z* = 0'da türev tanımsızdır (sol eğim 0, sağ eğim 1). Pratikte bir değer seçilir; PyTorch'ta ReLU'nun *z* = 0 noktasındaki gradyanı 0'dır. Gerçek sayılarla tam 0 gelme olasılığı çok düşüktür; önemli değildir.

Leaky ReLU, negatif tarafa küçük bir eğim *α* verir:

![Formül: \mathrm{LeakyReLU}(z)=\begin{cases} z & z>0\\ \alpha z & z\le0\end{cases}\qquad \mathrm{LeakyReLU}'(z)=\begin{cases} 1 & z>0\\ \alpha & z<0\end{cases}](gorsel/form-06.png)

Tipik *α* = 0,01 (PyTorch varsayılanı). Aralık (−∞, ∞).

### 5. GELU

Φ(*z*), standart normal dağılımın birikimli dağılım fonksiyonudur (CDF): Φ(*z*) = *P*(*Z* ≤ *z*), *Z* ∼ 𝒩(0, 1). Yoğunluğu `ϕ(z) = (1/√(2π)) e^(−z^2/2)`; Φ′(*z*) = *ϕ*(*z*) (CDF'nin türevi yoğunluktur). Kapalı biçimi: Φ(*z*) = 1/2(1 + erf(*z*/√2)).

![Formül: \mathrm{GELU}(z)=z\,\Phi(z)](gorsel/form-07.png)

Sezgi: girdiyi *z*'nin standart normalde ne kadar "büyük" olduğuyla çarpar. *z* çok pozitifse Φ ≈ 1, çıkış ≈ *z*. *z* çok negatifse Φ ≈ 0, çıkış ≈ 0. Arada yumuşak bir geçiş var.

**Türev.** Çarpım kuralı: (*z* Φ(*z*))′ = 1·Φ(*z*) + *z* Φ′(*z*) = Φ(*z*) + *z* *ϕ*(*z*).

> **Sonuç.**
>
> ![Formül: \mathrm{GELU}'(z)=\Phi(z)+z\,\phi(z)](gorsel/form-08.png)
>
> Pratikte yaygın bir yaklaşık biçim vardır: 0,5 *z*(1 + tanh(√(2/*π*) (*z* + 0,044715 *z*³))). Kodda erf'li tam biçimle farkı en çok 4,7×10⁻⁴ çıktı (z ∈ [−5, 5]).

Not: GELU, *z* ≈ −0,752'de en küçük değeri olan −0,170'i alır (kodla hesaplandı). Sonra sıfıra döner. Bu monoton olmayan çukur ReLU'da yoktur.

### 6. SiLU (Swish)

![Formül: \mathrm{SiLU}(z)=z\,\sigma(z)](gorsel/form-09.png)

Ad notu: Ramachandran, Zoph ve Le (2017, "Searching for Activation Functions") Swish'i *z* *σ*(*βz*) olarak tanımlar; *β* sabit ya da öğrenilen bir parametredir. *β* = 1 hâli SiLU'dur. PyTorch'ta karşılığı `nn.SiLU`'dur.

**Türev.** Çarpım kuralı ve *σ*′ = *σ*(1 − *σ*):

![Türetme kartı: 6. SiLU (Swish)](gorsel/tur-03.png)

*Türetme kartı: SiLU (Swish) (adımlar numaralı, sonuç kutusu en altta).*

### 7. Çıkış aralıkları (özet tablo)

![Tablo](gorsel/tab-01.png)

### 8. Doygunluk ve türevin sıfıra gitmesi

**Doygunluk** (saturation): girdi büyüdükçe çıkışın değişmeyip yataylaştığı bölge. Sigmoid ve tanh için |*z*| büyükken eğri düzdür; eğim sıfıra yakındır.

Sigmoid için sınır: *z* ≥ 0 iken *σ*′(*z*) = *e*⁻ᶻ/((1 + *e*⁻ᶻ)²) ≤ *e*⁻ᶻ, çünkü payda ≥ 1. *σ*′ çift fonksiyondur (*σ*′(−*z*) = *σ*′(*z*), simetriden). O hâlde `σ′(z) ≤ e^(−|z|)`: türev, |*z*| ile üstel olarak sıfıra iner. Kodun çıktısı: *σ*′(5) = 0,0066; *σ*′(10) = 4,5×10⁻⁵.

Neden sorun? Geri geçişte bir nörondan önceki gradyan, sonraki gradyanın *φ*′(*z*) ile çarpımıdır. *φ*′ ≈ 0 ise gradyan o nörondan geçemez; ağırlıklar güncellenmez. Daha da kötüsü: katman katman çarpılır. Yalnızca sigmoid türevlerinin en iyi hâlini (0,25) alsak ve ağırlık çarpanlarını yok sayarsak, 10 katmanda gradyan en çok 0,25¹⁰ ≈ 9,5×10⁻⁷ ile çarpılır. Bu "kaybolan gradyan" sorunudur; Ders 14'te ağırlıkları da hesaba katarak işleyeceğiz.

### 9. Sıfır merkezli çıkış neden önemli

Bir nöron girdileri `x_1, …, x_D` (önceki katmanın çıkışları) alsın. *z* = Σᵢ *w*ᵢ*x*ᵢ + *b*. Kayıp *L* için zincir kuralı:

![Formül: \frac{\partial L}{\partial w_i}=\frac{\partial L}{\partial z}\cdot\frac{\partial z}{\partial w_i}=\delta\,x_i,\qquad \delta:=\frac{\partial L}{\partial z}](gorsel/form-10.png)

*δ* tek bir sayıdır; bütün *i* için aynıdır. Önceki katman sigmoid ise tüm *x*ᵢ > 0. O zaman bütün *δx*ᵢ aynı işaretlidir (*δ*'nın işareti). Güncelleme Δ*w*ᵢ = −*η* *δ* *x*ᵢ olduğundan tüm ağırlıklar birlikte artar ya da birlikte azalır. Güncelleme vektörü yalnız "hepsi artı" ya da "hepsi eksi" bölgelere gidebilir. İdeal yön "*w*₁ artsın, *w*₂ azalsın" ise yol zikzak çizer (Şekil 4).

![Girdiler pozitifken ağırlık güncellemesi yalnız birinci ve üçüncü bölgeye gider; hedefe zikzakla varılır](gorsel/sek-04.png)

*Şekil 4. Tüm girdiler pozitifken Δ*w* yalnız turuncu bölgelere gider. Sağ-alttaki hedefe zikzakla varılır. Şema; sayılar örnektir.*

Bu argüman tek örnek için kesindir. Batch ortalamasında farklı örneklerin *δ*'ları farklı işaret taşıyabilir; etki hafifler ama yok olmaz. Tanh çıkışı 0 etrafındadır (kodda ortalama +0,001); sigmoid ortalaması 0,501. Dürüst bir not: ReLU çıkışı da negatif olmaz (kodda ortalama +0,548); ReLU bu sorunu taşır ama başka avantajları (türevi doymaz, ucuzdur) bunu aşar.

### 10. Ölü ReLU

Bir ReLU nöronu için bütün eğitim örneklerinde *z* < 0 olursa: çıkış hep 0, türev hep 0. Ağırlık gradyanı *δx*ᵢ içinde *δ* = 0 çıkar (türev çarpanı sıfır). Ağırlık hiç güncellenmez; nöron "ölür". Girdileri sabit veri olan ilk katmanda bu kalıcıdır. Daha derin katmanda girdiler önceki katmanların çıkışıdır; onlar değişince nöron nadiren yeniden *z* > 0 bölgesine dönebilir. Tipik neden: büyük bir öğrenme oranı tek adımda sapmayı çok negatif yapar. Kod örneğinde *b* = −10 ve girdiler [0, 1] aralığında olduğundan 1000 örneğin hiçbirinde *z* > 0 olmadı.

Çare: Leaky ReLU (negatif tarafta türev *α* ≠ 0; nöron yeniden canlanabilir), daha küçük öğrenme oranı, GELU/SiLU gibi yumuşak seçenekler ve iyi ilklendirme (Ders 15).

### 11. Hangisi nerede kullanılır

![Tablo](gorsel/tab-02.png)

Bu liste bir eğilimdir, kural değildir. Şüphen varsa mimarinin orijinal makalesindeki seçimi kullan.

### 12. Evrensel yaklaşım teoreminin sezgisi

**Teorem (özet).** *K* ⊂ ℝᴰ kompakt (kapalı ve sınırlı) bir küme olsun, örneğin [*a*, *b*] aralığı ya da bir küp. *f*: *K* → ℝ sürekli olsun. Ağ şu yapıda olsun: tek gizli katman, gizli katmanda aktivasyon *φ*, doğrusal çıkış katmanı. *φ* polinom değilse her *ε* > 0 için `max_(x∈K) |g(x) − f(x)| < ε` sağlayan, yeterince geniş (yeterince çok nöronlu) bir *g* ağı vardır. Tarihçe: Cybenko (1989) ve Hornik, Stinchcombe ve White (1989) sigmoid türü ("sıkıştıran", squashing) aktivasyonlar için; Leshno vd. (1993) ReLU'yu da kapsayan bütün polinom olmayan aktivasyonlar için (yerel sınırlı, parçalı sürekli *φ*; bu sınıfta "polinom olmama" koşulu gereklidir de). Polinom aktivasyon neden yetmez: *φ* derecesi *k* olan bir polinomsa, nöron sayısı ne olursa olsun ağ derecesi en çok *k* olan bir polinom üretir. Bu polinomlar sabit bir sonlu boyutlu uzaydır; ör. [−1, 1] üzerinde |*x*|'e belli bir hatanın altına inemez. Kompaktlık da gereklidir: (0, 1) açık aralığındaki 1/*x* gibi sınırsız bir fonksiyona tek tip yaklaşım yapılamaz. Teorem varlık söyler: kaç nöron gerektiğini ve ağın eğitimle bulunup bulunamayacağını söylemez.

ReLU için sezgi şöyle kurulur. Tek girdili bir gizli nöron ReLU(*wx* + *b*), *x* = −*b*/*w* noktasında bir köşe olan "dirsek" şeklindedir. Üç dirseği toplayalım:

![Formül: \mathrm{ReLU}(x)-2\,\mathrm{ReLU}(x-1)+\mathrm{ReLU}(x-2)](gorsel/form-11.png)

*x* ≤ 0 için 0. 0 ≤ *x* ≤ 1 için *x*. 1 ≤ *x* ≤ 2 için *x* − 2(*x* − 1) = 2 − *x*. *x* ≥ 2 için *x* − 2(*x* − 1) + (*x* − 2) = 0. Sonuç: [0, 2] üzerinde, tepesi 1 olan bir üçgen (Şekil 5). Üçgenleri kaydırıp ölçekleyip toplamak istediğin parçalı doğrusal eğriyi verir.

![Üç ReLU'nun toplamı bir üçgen (hat) fonksiyonu oluşturur](gorsel/sek-05.png)

*Şekil 5. Üç ReLU'nun toplamı (kesik çizgi) bir üçgen kurar. Bileşenler çizim alanından taşar; çerçeve dışı kısımlar kesilmiştir.*

**Genel kurulum.** [*a*, *b*] üzerinde *f*'yi *n* parçalı doğruyla yaklaşıklayalım. Düğümler *x*ₖ = *a* + *k* (*b* − *a*)/*n*, *k* = 0, …, *n*. Parça eğimleri *s*ₖ = (*f*(*x*ₖ₊₁) − *f*(*x*ₖ))/(*x*ₖ₊₁ − *x*ₖ), *k* = 0, …, *n* − 1. Şu ağ bu parçalı doğrusal eğrinin aynısıdır:

![Formül: g(x)=f(x_0)+\sum_{k=0}^{n-1}c_k\,\mathrm{ReLU}(x-x_k),\qquad c_0=s_0,\quad c_k=s_k-s_{k-1}\ (k\ge1)](gorsel/form-12.png)

Doğrulama, *x* ∈ [*a*, *b*] için üç adımda:

![Türetme kartı: 12. Evrensel yaklaşım teoreminin sezgisi](gorsel/tur-04.png)

*Türetme kartı: Evrensel yaklaşım teoreminin sezgisi (adımlar numaralı).*

Ağ olarak okunuşu: giriş ağırlığı 1, gizli sapma −*x*ₖ, çıkış ağırlığı *c*ₖ, çıkış sapması *f*(*x*₀); tek gizli katman, *n* nöron.

Hata: *f* iki kez türevlenebilirse parçalı doğrusal interpolasyon hatası en çok *h*²/8 max |*f*′′|'dür; *h* düğüm aralığıdır (standart sonuç). sin *x* için *h* = 2*π*/*n*, max |*f*′′| = 1. *n* = 32 için 0,19635²/8 ≈ 0,0048. Kodun ölçtüğü hata: 0,0048. Uyuyor.

![ReLU toplamıyla sinüs eğrisinin parçalı doğrusal yaklaşımı; ReLU sayısı artınca hata azalır](gorsel/sek-06.png)

*Şekil 6. sin *x*, 4 ve 8 ReLU ile. Düğümler sin üzerinde; ReLU sayısı artınca hata düşer (kodun ölçtüğü en büyük hata 0,2105 ve 0,0704).*

> **Sonuç.** *n* ReLU nöronu, tek girdili bir fonksiyonda en çok *n* + 1 doğru parçası verir. Nöron sayısı arttıkça sürekli bir fonksiyona istenen kadar yaklaşılır. Teorem yalnız "temsil edilebilir" der; derinliğin aynı işi çok daha az nöronla yapabildiği ise Goodfellow vd. bölüm 6.4.1'de tartışılır; bu derste kanıtlanmadı.

## Parça özeti

- Aktivasyon, katmanlar arasına konan doğrusal olmayan bir adımdır; onsuz derinlik tek katmana çöker.
- Sigmoid türevi en çok 0,25'tir ve uçlarda sıfıra gider; ReLU ailesi pozitif tarafta türevi 1 tutar. Ölü ReLU'da türev hep 0'dır.
- *n* ReLU nöronu en çok *n* + 1 doğru parçası verir; parça sayısı arttıkça sürekli bir fonksiyona istenen kadar yaklaşılır.

## Cevaplar

### Önce hatırla

**Soru 1.** *W*: (*D*ₒᵤₜ, *D*ᵢₙ), *b*: (*D*ₒᵤₜ,), *Y* = *XW*ᵀ + *b*: (*N*, *D*ₒᵤₜ). *b* her satıra kopyalanır (broadcast).

**Soru 2.** Tek bir doğrusal katmana çöker: *W*₂(*W*₁*x* + *b*₁) + *b*₂ = (*W*₂*W*₁)*x* + (*W*₂*b*₁ + *b*₂). Derinlik ifade gücü katmaz.

**Soru 3.** Dört koşuldan (*b* ≤ 0, *w*₂ + *b* > 0, *w*₁ + *b* > 0, *w*₁ + *w*₂ + *b* ≤ 0) ikincisi ile üçüncüsünün toplamı *w*₁ + *w*₂ + 2*b* > 0, birincisi ile dördüncünün toplamı *w*₁ + *w*₂ + 2*b* ≤ 0 verir. Çelişki.

## Gezinme

- Önceki ders: [Derin Öğrenme 3.01 — Nöron ve doğrusal katman](https://medium.com/p/94fd13cf9217)
- Sonraki parça: Derin Öğrenme 3.02 · 2/2 — Aktivasyon fonksiyonları: elle örnek, NumPy kodu, hatalar ve sınav (yakında)
- Aşama dizini: [Derin Öğrenme 3 — Derin öğrenme çekirdeği: dizin](https://rose-omer.github.io/ml-yol-haritasi/asama-3/index.html)
- Kod (depo): [https://github.com/rose-omer/ml-yol-haritasi](https://github.com/rose-omer/ml-yol-haritasi)
