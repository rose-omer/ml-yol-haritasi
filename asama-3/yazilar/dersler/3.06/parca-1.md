# Derin Öğrenme 3.06 · 1/2 — Matris biçiminde geri yayılım: Jacobian, VJP ve doğrusal katman

Derin Öğrenme Türkçe · Aşama 3 · Ders 06 · Parça 1/2 · Okuma süresi: yaklaşık 14 dk

**Ön koşul: **Derin Öğrenme 3.01, 3.04 ve 3.05: doğrusal katman ve tensör şekilleri, çok değişkenli zincir kuralı, skaler otomatik türev motoru.

## Bu parçada

- Jacobian'ı tanımlar, geri geçişin onu kurmadan yalnız *J*ᵀ*v* çarpımını (VJP) hesapladığını görürsün.
- Doğrusal katmanın üç gradyanını (*G*ᵀ*X*, *G*'nin sütun toplamı, *GW*) tek eleman indisleriyle türetirsin.
- Şekil eşleme, batch toplamı, eleman bazlı aktivasyon, broadcast ve maliyet kurallarını kurarsın.

## Önce hatırla

Önceki derslerden üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 (Ders 1): *X* şekli (*N*, *D*ᵢₙ) ve *W* şekli (*D*ₒᵤₜ, *D*ᵢₙ) iken *Y* = *XW*ᵀ + *b* tensörünün şekli nedir? Katmanın parametre sayısı kaçtır?

**Soru 2.** Soru 2 (Ders 4): Bir değişken çıktıyı iki farklı yoldan etkiliyorsa toplam türev nasıl bulunur?

**Soru 3.** Soru 3 (Ders 5): `Value` sınıfında `_backward` içinde gradyanlar neden `=` ile değil `+=` ile yazılır?

## Neden gerekli

Ders 5'te skaler bir motor yazdın. Her sayı ayrı bir `Value` nesnesiydi. Bu motor doğrudur ama çok yavaştır.

Bir doğrusal katman için bunu say. *N* = 64 örnek, *D*ᵢₙ = *D*ₒᵤₜ = 1024 olsun. Katman 64·1024·1024 ≈ 67 milyon çarpma yapar. Skaler motor bunların her biri için bir Python nesnesi ve bir `_backward` kapanışı kurar. Optimize edilmiş bir matris çarpımı (BLAS ya da GPU çekirdeği) aynı işi nesne kurmadan, bellekte ardışık dizilmiş sayılar üzerinde yapar. Bu yüzden büyüklük sırasıyla daha hızlıdır.

Çözüm: geri geçişi de matris çarpımı olarak yaz. Matris çarpımı BLAS ve GPU çekirdeklerinde çok hızlı çalışır. Bunun için üç şeyi bilmen gerekir:

- Vektör girdili, vektör çıktılı bir fonksiyonun türevi nedir (Jacobian).
- Geri geçiş neden Jacobian'ı kurmaz, yalnız onunla bir vektör çarpar (VJP).
- Doğrusal katman, aktivasyon ve sapma için bu çarpımların matris biçimi nedir.

Bu ders PyTorch'un `nn.Linear` geri geçişinin tam içeriğini verir. Ders 8'de bunları bir MLP'ye bağlayacaksın.

## Sezgi

### Jacobian: her çıktının her girdiye duyarlılığı

Bir fonksiyon *n* sayı alıp *m* sayı verirse, "hangi çıktı hangi girdiye ne kadar bağlı" sorusunun cevabı bir tablodur: *m*×*n* tane kısmi türev. Bu tabloya Jacobian matrisi (Jacobian matrix) denir.

Doğrusal katman için bu tabloyu çizelim. Küçük bir örnek al: *N* = 3 örnek, *D*ᵢₙ = 4, *D*ₒᵤₜ = 2. *Y* altı sayıdan, *X* on iki sayıdan oluşur. Jacobian 6×12 olur. Şekil 1'de görüyorsun: tablonun çoğu sıfır.

![Doğrusal katmanın X'e göre Jacobian'ı: köşegen üzerinde W blokları, diğer her yer sıfır](gorsel/sek-01.png)

*Şekil 1. Doğrusal katmanın Jacobian'ı. Y ve X satır sırasıyla düz vektöre açılmıştır. Mavi bloklar W'dir; kalan yer sıfırdır.*

Gerçek boyutlarda bu tablo hesaplanamayacak kadar büyür. *N* = 64, *D*ᵢₙ = *D*ₒᵤₜ = 1024 için Jacobian 4,29 milyar eleman tutar. Bu, float32 ile 16 GiB eder. Oysa *W* yalnız 4 MiB'tır. Aşağıdaki kodda bu sayıları ölçeceksin.

Geri geçişin hilesi şudur: Jacobian'ı hiç kurmazsın. Zaten ihtiyacın olan şey Jacobian değil, Jacobian ile bir vektörün çarpımıdır. Bu çarpımı doğrudan yazarsın.

### Ağın ileri ve geri yolu: şekillerle

![Linear, ReLU, Linear, MSE zincirinde ileri geçiş şekilleri ve geri geçişte dolaşan gradyan şekilleri](gorsel/sek-02.png)

*Şekil 2. İki katmanlı ağda ileri geçiş (siyah) ve geri geçiş (turuncu). Her ok üzerindeki sayı o tensörün şeklidir. Geri geçişte her tensör, ileri geçişteki aynı yerin tensörüyle aynı şekle sahiptir. X'in gradyanı gerekmez; çünkü X veridir.*

Şekil 2'den iki gözlem çıkar.

- Gradyan, ait olduğu değişkenle **aynı şekle** sahiptir. ∂*L*/∂*W* matrisi *W* ile aynı şekildedir. Bu kural dersin en güçlü denetim aracıdır.
- Her katman, kendisine gelen ∂*L*/∂*Y* tensörünü alır. İçeride iki iş yapar: parametre gradyanlarını hesaplar, ∂*L*/∂*X*'i bir önceki katmana verir.

## Matematik: adım adım

### 1. Jacobian'ın tanımı

*f* fonksiyonu *n* boyutlu bir *x* ∈ ℝⁿ vektörünü *m* boyutlu bir *y* = *f*(*x*) ∈ ℝᵐ vektörüne götürsün. Çıktının *i*. elemanı *y*ᵢ = *f*ᵢ(*x*) olsun. Jacobian *J*, *m*×*n* şekilli bir matristir:

![Formül: J_{ij} = \frac{\partial y_i}{\partial x_j}, \qquad i = 1,\dots,m,\quad j = 1,\dots,n.](gorsel/form-01.png)

Satır *i* çıktı *i*'nin tüm girdilere türevidir. Sütun *j* tüm çıktıların girdi *j*'ye türevidir. Küçük örnek: *f*(*x*₁, *x*₂) = (*x*₁*x*₂, *x*₁ + *x*₂²). Burada *n* = *m* = 2. Kısmi türevleri tek tek al: ∂*y*₁/∂*x*₁ = *x*₂, ∂*y*₁/∂*x*₂ = *x*₁, ∂*y*₂/∂*x*₁ = 1, ∂*y*₂/∂*x*₂ = 2*x*₂. Böylece

![Formül: J = \begin{pmatrix} x_2 & x_1 \\ 1 & 2x_2 \end{pmatrix}.](gorsel/form-02.png)

*x* = (3, 2) noktasında `J = [[2, 3], [1, 4]]`.

### 2. Vektör-Jacobian çarpımı (VJP)

Ağın sonunda skaler bir kayıp *L* var. *y* vektörünün *L*'ye etkisi *v*ᵢ = ∂*L*/∂*y*ᵢ sayılarıyla verilir. Bu *v* ∈ ℝᵐ vektörü, geri geçişte katmana *yukarıdan gelen gradyan* (upstream gradient) olarak ulaşır. Ödev: ∂*L*/∂*x*ⱼ değerini bul.

*L*, *x*ⱼ'ye bütün *y*ᵢ üzerinden bağlıdır. Çok değişkenli zincir kuralı (Ders 4) her yolun katkısını toplar:

![Formül: \frac{\partial L}{\partial x_j} = \sum_{i=1}^{m} \frac{\partial L}{\partial y_i}\,\frac{\partial y_i}{\partial x_j} = \sum_{i=1}^{m} v_i\, J_{ij}.](gorsel/form-03.png)

Σᵢ *J*ᵢⱼ*v*ᵢ ifadesi *J*ᵀ matrisinin *j*. satırı ile *v*'nin çarpımıdır. Çünkü (*J*ᵀ)ⱼᵢ = *J*ᵢⱼ. Böylece

![Formül: \frac{\partial L}{\partial x} = J^\top v.](gorsel/form-04.png)

> **Sonuç: VJP.** Geri geçişte bir katmanın işi *J*ᵀ*v* hesaplamaktır: gradyanı *y*'den *x*'e taşır. Gradyan sütun vektör kabul edilir ve değişkenle aynı şekildedir. *J*'nin kendisine ihtiyaç yoktur; yalnız bu çarpımın sonucu gerekir.

Örnek: yukarıdaki *f* için *x* = (3, 2), *v* = (1, −1) olsun. `Jᵀv = [[2, 1], [3, 4]]·(1, −1) = (2·1 + 1·(−1), 3·1 + 4·(−1)) = (1, −1)`.

### 3. Jacobian'ın tamamı neden kurulmaz

Üç neden var.

1. **Bellek.** Doğrusal katmanda *J* şekli (*ND*ₒᵤₜ)×(*ND*ᵢₙ)'dir. *N* = 64, *D*ᵢₙ = *D*ₒᵤₜ = 1024 için 4,29 milyar eleman. Gerçek ağda katman sayısı da çok.
2. **Sıfırlar.** Şekil 1'de gördüğün gibi *J*'nin 1 − 1/*N* oranı sıfırdır. Sıfırlarla çarpmak boşa iştir.
3. **Maliyet.** *J*'yi kurmak, sonra *J*ᵀ*v* hesaplamak çok pahalıdır. Aşağıdaki formüller *J*ᵀ*v*'yi doğrudan, ileri geçişle aynı büyüklükte bir matris çarpımıyla verir.

Not: Ders 4'teki ileri mod / geri mod ayrımı burada geri modun karşılığıdır. Geri mod, her adımda *J*ᵀ*v* (bir vektör) taşır ve tek skaler kaybın bütün girdilere göre gradyanını tek geri geçişte verir. İleri mod ise her geçişte *Ju* (Jacobian-vektör çarpımı) taşır; aynı gradyan için *n* girdinin her biri için ayrı bir geçiş, yani *n* geçiş ister.

### 4. Doğrusal katman: tek eleman indisleriyle türetme

Notasyon:

- `X ∈ ℝ^(N×D_in)`: girdi. *n* örnek sırası, *k* girdi özelliği sırası. Eleman: *X*ₙₖ.
- `W ∈ ℝ^(D_out×D_in)`: ağırlık. *j* çıktı birimi sırası. Eleman: *W*ⱼₖ.
- `b ∈ ℝ^(D_out)`: sapma. Eleman: *b*ⱼ.
- `Y ∈ ℝ^(N×D_out)`: çıktı. Eleman: *Y*ₙⱼ.
- *G*ₙⱼ = ∂*L*/∂*Y*ₙⱼ: yukarıdan gelen gradyan. *G*'nin şekli *Y* ile aynıdır: (*N*, *D*ₒᵤₜ).
- `δ_ab` Kronecker deltasıdır: *a* = *b* ise 1, değilse 0. Bir toplamda *δ* varsa toplam o indise çöker: `Σ_a δ_ab t_a = t_b`.

İleri geçişi indislerle yaz. Matris çarpımının tanımı gereği (*XW*ᵀ)ₙⱼ = Σₖ *X*ₙₖ(*W*ᵀ)ₖⱼ = Σₖ *X*ₙₖ*W*ⱼₖ. Buna sapmayı ekle:

![Formül: Y_{nj} = \sum_{k=1}^{D_{in}} X_{nk} W_{jk} + b_j.](gorsel/form-05.png)

**(a) Ağırlık gradyanı ∂*L*/∂*W*ⱼₖ.** *W*ⱼₖ, kayba tüm `Y_(n′j′)` elemanları üzerinden etki eder. Zincir kuralı toplamı:

![Formül: \frac{\partial L}{\partial W_{jk}} = \sum_{n'=1}^{N}\sum_{j'=1}^{D_{out}} G_{n'j'}\,\frac{\partial Y_{n'j'}}{\partial W_{jk}}.](gorsel/form-06.png)

Yerel türevi hesapla. `Y_(n′j′)` ifadesinde toplam indisini *k*′ olarak yeniden adlandır:

![Formül: \frac{\partial Y_{n'j'}}{\partial W_{jk}} = \frac{\partial}{\partial W_{jk}}\Big(\sum_{k'} X_{n'k'} W_{j'k'} + b_{j'}\Big) = \sum_{k'} X_{n'k'}\,\frac{\partial W_{j'k'}}{\partial W_{jk}}.](gorsel/form-07.png)

`b_(j′)` *W*'ye bağlı değildir; türevi 0'dır. Bir ağırlık elemanının kendisine türevi 1, başka elemana türevi 0'dır: `∂W_(j′k′)/∂W_jk = δ_(j′j) δ_(k′k)`. Yerine koy; toplam *k*′ üzerinde `δ_(k′k)` ile çöker:

![Formül: \frac{\partial Y_{n'j'}}{\partial W_{jk}} = \sum_{k'} X_{n'k'}\,\delta_{j'j}\,\delta_{k'k} = \delta_{j'j}\,X_{n'k}.](gorsel/form-08.png)

Bunu ilk toplama yerleştir. *j*′ toplamı `δ_(j′j)` ile çöker:

![Formül: \frac{\partial L}{\partial W_{jk}} = \sum_{n'}\sum_{j'} G_{n'j'}\,\delta_{j'j}\,X_{n'k} = \sum_{n'} G_{n'j}\,X_{n'k}.](gorsel/form-09.png)

Son ifade matris çarpımının tanımıdır: (*G*ᵀ*X*)ⱼₖ = Σₙ(*G*ᵀ)ⱼₙ*X*ₙₖ = Σₙ *G*ₙⱼ*X*ₙₖ. Yani ∂*L*/∂*W* = *G*ᵀ*X*.

**(b) Sapma gradyanı ∂*L*/∂*b*ⱼ.** Aynı zincir kuralı:

![Formül: \frac{\partial L}{\partial b_j} = \sum_{n'}\sum_{j'} G_{n'j'}\,\frac{\partial Y_{n'j'}}{\partial b_j}, \qquad \frac{\partial Y_{n'j'}}{\partial b_j} = \delta_{j'j}.](gorsel/form-10.png)

Çünkü `Y_(n′j′)` içinde `b_(j′)` bir toplanan olarak durur; *X* ve *W* terimleri *b*'ye bağlı değildir. `δ_(j′j)` ile *j*′ toplamı çöker:

![Formül: \frac{\partial L}{\partial b_j} = \sum_{n'} G_{n'j}.](gorsel/form-11.png)

Bu, *G*'nin *j*. sütununun toplamıdır. Yani `∂L/∂b = Σ_n G_(n,:)` (batch ekseni boyunca toplam).

**(c) Girdi gradyanı ∂*L*/∂*X*ₙₖ.**

![Formül: \frac{\partial L}{\partial X_{nk}} = \sum_{n'}\sum_{j'} G_{n'j'}\,\frac{\partial Y_{n'j'}}{\partial X_{nk}}, \qquad \frac{\partial Y_{n'j'}}{\partial X_{nk}} = \sum_{k'} \frac{\partial X_{n'k'}}{\partial X_{nk}} W_{j'k'} = \sum_{k'} \delta_{n'n}\,\delta_{k'k}\,W_{j'k'} = \delta_{n'n}\,W_{j'k}.](gorsel/form-12.png)

Yerleştir. *n*′ toplamı `δ_(n′n)` ile çöker:

![Formül: \frac{\partial L}{\partial X_{nk}} = \sum_{n'}\sum_{j'} G_{n'j'}\,\delta_{n'n}\,W_{j'k} = \sum_{j'} G_{nj'}\,W_{j'k} = (GW)_{nk}.](gorsel/form-13.png)

Bu da matris çarpımının tanımıdır. Yani ∂*L*/∂*X* = *GW*.

> **Sonuç: doğrusal katmanın geri geçişi.** *Y* = *XW*ᵀ + *b* ve *G* = ∂*L*/∂*Y* ise:
>
> ![Formül: \frac{\partial L}{\partial W} = G^\top X,\qquad \frac{\partial L}{\partial b} = \sum_{n} G_{n,:}\;(\text{batch ekseninde toplam}),\qquad \frac{\partial L}{\partial X} = G\,W.](gorsel/form-14.png)
>
> Şekiller: (*D*ₒᵤₜ, *D*ᵢₙ), (*D*ₒᵤₜ,), (*N*, *D*ᵢₙ). Her biri kendi değişkeniyle aynı şekildedir.

Kaynak okurken dikkat: d2l.ai ağırlığı (*D*ᵢₙ, *D*ₒᵤₜ) şeklinde tutar ve ileri geçişi *Y* = *XW* yazar. O düzende aynı türetme ∂*L*/∂*W* = *X*ᵀ*G* ve ∂*L*/∂*X* = *GW*ᵀ verir. Bu ders PyTorch'un `nn.Linear` düzenini (*W* şekli (*D*ₒᵤₜ, *D*ᵢₙ)) kullanır; iki sonuç birbirinin devriğidir.

### 5. Şekil eşleme yöntemi: türevi şekillerden okumak

Formülleri ezberlemek yerine şekillerden kurabilirsin. Üç adım:

![Türetme kartı: 5. Şekil eşleme yöntemi: türevi şekillerden okumak](gorsel/tur-01.png)

*Türetme kartı: Şekil eşleme yöntemi: türevi şekillerden okumak (adımlar numaralı).*

∂*L*/∂*W* için hedef (*D*ₒᵤₜ, *D*ᵢₙ). *G*'den *D*ₒᵤₜ, *X*'ten *D*ᵢₙ gelmeli. İki matrisin ortak boyutu *N* ve her ikisinde birinci eksen. Çarpımın iç boyutu *N* olması için *G*'yi transpoze et: (*D*ₒᵤₜ, *N*)·(*N*, *D*ᵢₙ). Sonuç *G*ᵀ*X*.

![Üç gradyan için matris çarpımı şekilleri: G devrik çarpı X, G çarpı W, birler satırı çarpı G](gorsel/sek-03.png)

*Şekil 3. Şekil eşleme. Her satırda iç boyut (turuncu) eşleşir; kalan dış boyutlar hedef gradyanın şeklini verir. 1 simgesi, tüm elemanları 1 olan N uzunluklu vektördür.*

**Uyarı.** Şekil eşleme bir **denetimdir**, ispat değildir. *N* = *D*ᵢₙ gibi eşit boyutlarda yanlış formül de şekil denetiminden geçer. Bu yüzden yukarıda indislerle ispat yaptık ve aşağıda sayısal gradyanla doğrulayacağız.

### 6. Batch üzerinden toplama

∂*L*/∂*W* = *G*ᵀ*X* formülünü elemanlarına aç:

![Formül: \Big(\frac{\partial L}{\partial W}\Big)_{jk} = \sum_{n=1}^{N} G_{nj}\,X_{nk} = \sum_{n=1}^{N} \big(g_n\, x_n^\top\big)_{jk}.](gorsel/form-15.png)

Burada `x_n ∈ ℝ^(D_in)` örnek *n*'in girdi vektörü (*X*'in *n*. satırı), `g_n ∈ ℝ^(D_out)` örnek *n*'in çıktı gradyanı (*G*'nin *n*. satırı) ve *g*ₙ*x*ₙᵀ şekli (*D*ₒᵤₜ, *D*ᵢₙ) olan dış çarpımdır (outer product): (*g*ₙ*x*ₙᵀ)ⱼₖ = *g*ₙⱼ *x*ₙₖ.

Yani batch gradyanı, örnek başına gradyanların **toplamıdır**. Aynı şey sapma için de geçerlidir: ∂*L*/∂*b* = Σₙ *g*ₙ. Tek örnekte (*N* = 1) formüller ∂*L*/∂*W* = *g* *x*ᵀ, ∂*L*/∂*b* = *g*, ∂*L*/∂*x* = *W*ᵀ*g* olur. (*GW* formülünün tek satırı *g*ᵀ*W* satır vektörüdür; transpoze edince *W*ᵀ*g* çıkar.)

Kayıp batch ortalamasıysa *L* = 1/*N* Σₙ ℓₙ, 1/*N* çarpanı yalnız bir kez yer alır: geri geçişin ilk adımında, kaybın türevi *G*'yi başlatırken. Katmanların içinde *N*'e bölmezsin. Ders 7'de bunu somut göreceksin.

> **Sonuç: batch toplamı.** ∂*L*/∂*W* = Σₙ *g*ₙ*x*ₙᵀ ve ∂*L*/∂*b* = Σₙ *g*ₙ. Batch gradyanı, örnek başına gradyanların toplamıdır. Ortalama kayıpta 1/*N* çarpanı *G*'nin içinde bir kez bulunur.

### 7. Eleman bazlı aktivasyonun geri geçişi

*A* = *φ*(*Z*) olsun; *φ* skaler fonksiyon ve her elemana ayrı uygulanır: *A*ₙⱼ = *φ*(*Z*ₙⱼ). Bir çıktı yalnız kendi girdisine bağlıdır:

![Formül: \frac{\partial A_{n'j'}}{\partial Z_{nj}} = \varphi'(Z_{nj})\,\delta_{n'n}\,\delta_{j'j}.](gorsel/form-16.png)

Jacobian köşegen bir matristir (vektöre açılmış hâliyle). Yukarıdan gelen gradyan `G^A_(n′j′) = ∂L/∂A_(n′j′)` olsun. Zincir kuralı:

![Formül: \frac{\partial L}{\partial Z_{nj}} = \sum_{n'}\sum_{j'} G^A_{n'j'}\,\varphi'(Z_{nj})\,\delta_{n'n}\,\delta_{j'j} = G^A_{nj}\,\varphi'(Z_{nj}).](gorsel/form-17.png)

> **Sonuç: eleman bazlı aktivasyon.** ∂*L*/∂*Z* = ∂*L*/∂*A*⊙*φ*′(*Z*). Burada ⊙ eleman eleman çarpımdır (Hadamard çarpımı). Matris çarpımı yoktur; maliyet *O*(*ND*)'dir. ReLU için *φ*′(*z*) = 1 (*z* > 0), aksi hâlde 0; yani gradyan maske ile çarpılır. *z* = 0'da türev tanımsızdır; bu kod ve PyTorch 0 alır.

Ders 2'deki türevler burada kullanılır: tanh için 1 − *A*², sigmoid için *A*(1 − *A*). İkisi de ileri geçişte hesaplanan *A*'dan çıkar; bu yüzden *A* saklanır.

### 8. Broadcast edilen sapmanın geri geçişi

İleri geçişte *b* şekli (*D*ₒᵤₜ,) iken *XW*ᵀ şekli (*N*, *D*ₒᵤₜ)'dir. NumPy, *b*'yi her satıra kopyalar (broadcast, Ders 1). Bunu açık yazarsan *Y* = *XW*ᵀ + **1** *b*ᵀ olur; **1**, *N* tane birden oluşan sütundur. Her *b*ⱼ tam *N* çıktıyı etkiler: `Y_1j, …, Y_Nj`. Bir değişken *N* yoldan etkiliyorsa gradyanlar toplanır (Soru 2). Bu, 4(b)'deki sonucun kendisidir.

![Solda b vektörünün iki satıra kopyalanması, sağda G matrisinin sütun toplamlarıyla db'nin bulunması](gorsel/sek-04.png)

*Şekil 4. Broadcast'in geri geçişi toplamadır. Sayılar aşağıdaki elle örnekten gelir: G = [[0.5, 0], [2.5, 0.5]], db = [3, 0.5].*

Genel kural (kısaca): ileri geçişte bir eksen boyunca **kopyalama** (broadcast) varsa, geri geçişte aynı eksen boyunca **toplama** vardır. Tersi de doğrudur: ileri geçişte toplama varsa geri geçişte kopyalama vardır. *b*'nin şekli (1, *D*ₒᵤₜ) ise toplamayı `keepdims=True` ile yap ki gradyan şekli korunsun.

> **Sonuç: broadcast.** İleri geçişte bir eksen boyunca kopyalama varsa geri geçişte aynı eksen boyunca toplama vardır. Sapma için `db = G.sum(axis=0)`, şekil (*D*ₒᵤₜ,).

### 9. Maliyet

İleri geçişteki *XW*ᵀ çarpımı yaklaşık 2*ND*ᵢₙ*D*ₒᵤₜ kayan nokta işlemi (FLOP) tutar (her çarpmaya bir toplama eşlik eder). Geri geçişte iki matris çarpımı vardır: *G*ᵀ*X* ve *GW*. Her biri aynı büyüklüktedir. Yani doğrusal katmanda geri geçiş, ileri geçişin yaklaşık iki katı iş yapar; toplam yaklaşık üç katıdır. İlk katmanda *X* veridir, ∂*L*/∂*X* hesaplanmaz; bu çarpım atlanır.

Bellek notu: ∂*L*/∂*W* = *G*ᵀ*X* için *X* gerekir. Bu yüzden ileri geçişte her katmanın girdisi saklanır. Bu saklanan aktivasyonlar batch boyutu ve derinlikle doğrusal büyür; büyük batch'te eğitim belleğinin çoğu zaman en büyük kalemidir. Çıkarımda bu saklama gerekmez.

## Parça özeti

- Geri geçişte bir katmanın işi *J*ᵀ*v* hesaplamaktır. Tam Jacobian *N* = 64, *D*ᵢₙ = *D*ₒᵤₜ = 1024 için 4,29 milyar eleman (float32 ile 16 GiB) tutar; kurulmaz.
- *Y* = *XW*ᵀ + *b* için ∂*L*/∂*W* = *G*ᵀ*X*, ∂*L*/∂*b* = *G*'nin sütun toplamı, ∂*L*/∂*X* = *GW*. Her gradyan kendi değişkeniyle aynı şekildedir.
- Batch gradyanı örnek gradyanlarının toplamıdır. Aktivasyonun geri geçişi eleman eleman çarpımdır (⊙). İleri geçişte kopyalanan eksen geri geçişte toplanır.

## Cevaplar

### Önce hatırla

**Soru 1.** *Y* şekli (*N*, *D*ₒᵤₜ). Parametre sayısı *D*ₒᵤₜ*D*ᵢₙ + *D*ₒᵤₜ: ağırlık matrisi ve sapma vektörü. Batch boyutu *N* parametre sayısını değiştirmez.

**Soru 2.** İki yoldan gelen türevler toplanır. Her yolun katkısı, o yol boyunca yerel türevlerin çarpımıdır. Çok değişkenli zincir kuralı budur: ∂*L*/∂*x* = Σᵢ(∂*L*/∂*y*ᵢ)(∂*y*ᵢ/∂*x*).

**Soru 3.** Bir düğüm birden çok düğümün girdisi olabilir. Her tüketici düğüm, kendi yolundan bir katkı getirir. Toplam gradyan bu katkıların toplamıdır. `=` kullanırsan son katkı öncekileri siler. Bu dersin "broadcast edilen sapma toplanır" kuralı aynı fikrin matris biçimidir.

## Gezinme

- Önceki ders: Derin Öğrenme 3.05 — Otomatik türev motorunu sıfırdan yazmak (yakında)
- Sonraki parça: Derin Öğrenme 3.06 · 2/2 — Matris biçiminde geri yayılım: elle örnek, kod, hatalar ve sınav (yakında)
- Aşama dizini: [Derin Öğrenme 3 — Derin öğrenme çekirdeği: dizin](https://rose-omer.github.io/ml-yol-haritasi/asama-3/index.html)
- Kod (depo): [https://github.com/rose-omer/ml-yol-haritasi](https://github.com/rose-omer/ml-yol-haritasi)
