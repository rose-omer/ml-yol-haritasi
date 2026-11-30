# Derin Öğrenme 3.07 · 1/2 — Softmax ve çapraz entropinin gradyanı: Jacobian, p − y, etiket yumuşatma

Derin Öğrenme Türkçe · Aşama 3 · Ders 07 · Parça 1/2 · Okuma süresi: yaklaşık 12 dk

**Ön koşul: **Derin Öğrenme 3.03 ve 3.06: softmax, çapraz entropi ve vektör-Jacobian çarpımı. Önce hatırla bölümündeki üç soru bunu yoklar.

## Bu parçada

- Softmax'ın Jacobian'ını iki durumda (*i* = *j* ve *i* ≠ *j*) türetir, *J* = diag(*p*) − *pp*ᵀ matrisini kurarsın.
- Çapraz entropiyle zincirleyip ∂*L*/∂*z* = *p* − *y* sonucuna ulaşırsın; batch ortalamasındaki 1/*N* çarpanını ve sigmoid + ikili çapraz entropiyi aynı yoldan çıkarırsın.
- Birleşik formülün neden `NaN` üretmediğini, MSE'ye göre neden güçlü sinyal verdiğini ve etiket yumuşatmanın gradyanı nasıl değiştirdiğini görürsün.

## Önce hatırla

Önceki derslerden üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 (Ders 3): Softmax'ın iki temel özelliği nedir?

**Soru 2.** Soru 2 (Ders 3): Çok sınıflı çapraz entropi kaybının formülü nedir? One-hot etiketle neye indirgenir?

**Soru 3.** Soru 3 (Ders 6): Bir fonksiyonun Jacobian'ı *J* ve yukarıdan gelen gradyan *v* = ∂*L*/∂*y* ise girdi gradyanı nedir? Jacobian neden kurulmaz?

## Neden gerekli

Her sınıflandırma ağının geri geçişi aynı yerden başlar: logit'lere göre kaybın gradyanı. Bu gradyan, ağın geri kalanına giden bütün öğrenme sinyalidir.

Softmax ve çapraz entropiyi ayrı ayrı türetip zincirleyebilirsin. Ama bu yol iki sorun çıkarır:

- Kalabalık: *C* sınıf için *C*×*C* Jacobian ve her yerde 1/*p*ᵢ bölmesi.
- Sayısal kırılganlık: *p*ᵢ çok küçülürse 1/*p*ᵢ taşar. Aşağıda göreceğin gibi sonuç `NaN` olur.

İki işlem birleşince her şey sadeleşir: ∂*L*/∂*z* = *p* − *y*. Tahmin eksi hedef. Bu formül `nn.CrossEntropyLoss` ile `F.cross_entropy` içinde işler. PyTorch kaybı `log_softmax` ile `nll_loss` birleşimi olarak hesaplar; ara adımda *p* ve 1/*p* bölmesi hiç oluşmaz, geri geçiş de *p* − *y* sonucuna eşdeğerdir. Neden böyle olduğunu bu derste kâğıtta görürsün.

Bu ders ayrıca üç soruyu cevaplar: Batch ortalamasında 1/*N* nereye girer? İkili çapraz entropide aynı sonuç çıkar mı? Etiket yumuşatma gradyanı nasıl değiştirir?

## Sezgi

### Softmax'ın türevi bir tablodur

Softmax *C* sayı alır ve *C* olasılık verir. Her çıktı her girdiye bağlıdır: bir logit'i büyütürsen o sınıfın olasılığı artar, hepsinin toplamı 1 kaldığı için diğerleri azalır. Bu duyarlılık tablosu *C*×*C* bir matristir. Şekil 1, *z* = (2, 1, 0,1) için bu tabloyu gösterir.

![Softmax Jacobian matrisi: köşegen pozitif, köşegen dışı negatif](gorsel/sek-01.png)

*Şekil 1. z = (2; 1; 0,1) için softmax Jacobian'ı (kodla hesaplandı). Köşegen pozitif: kendi logit'ini artırmak kendi olasılığını artırır. Köşegen dışı negatif: başka sınıfın logit'ini artırmak bu sınıfı azaltır. Her satırın toplamı 0'dır.*

### Birleşince: tahmin eksi hedef

Aynı *z* için doğru sınıf 1 olsun. Çapraz entropi kaybının logit'lere gradyanı, ham olasılık ile hedef arasındaki farktır. Şekil 2'de üç çubuk grubu görürsün.

![Üç sınıflı örnekte p, y ve p−y çubukları](gorsel/sek-02.png)

*Şekil 2. Üç sınıflı örnek: p (mavi), hedef y (yeşil) ve gradyan p − y (turuncu). Doğru sınıfın gradyanı negatif: o logit'i artırmak kaybı azaltır. Yanlış sınıfların gradyanı pozitif: onları artırmak kaybı büyütür. Üç sayının toplamı 0'dır.*

Eğitimde güncelleme gradyanın tersine gider. Yani doğru sınıfın logit'i artar, yanlışlarınki azalır. Hata ne kadar büyükse itme o kadar güçlüdür. Doğru sınıfa *p* = 1 verirsen gradyan sıfır olur; öğrenme durur.

## Matematik: adım adım

Notasyon:

- `z ∈ ℝ^C`: logit vektörü; *C* sınıf sayısı; *z*ᵢ elemanı.
- `S = Σ_(k=1)^C e^(z_k)`: softmax'ın paydası.
- `p_i = e^(z_i)/S`: softmax çıktısı; *p*ᵢ > 0 ve Σᵢ *p*ᵢ = 1.
- `y ∈ ℝ^C`: hedef dağılım; *y*ᵢ ≥ 0, Σᵢ *y*ᵢ = 1. One-hot ya da yumuşatılmış olabilir.
- *L* = −Σᵢ *y*ᵢ ln *p*ᵢ: çapraz entropi.
- *δ*ᵢⱼ: Kronecker deltası; *i* = *j* ise 1, değilse 0.

### 1. Softmax'ın Jacobian'ı

Hedef: ∂*p*ᵢ/∂*z*ⱼ. Bölüm türevi kuralını kullan: (*u*/*v*)′ = (*u*′*v* − *uv*′)/*v*². Burada `u = e^(z_i)`, *v* = *S*. Önce *S*'nin türevi: toplamdaki yalnız *k* = *j* terimi *z*ⱼ'ye bağlıdır, yani

![Formül: \frac{\partial S}{\partial z_j} = e^{z_j}.](gorsel/form-01.png)

**Durum *i* = *j*.** Pay da *z*ᵢ'ye bağlıdır: `∂e^(z_i)/∂z_i = e^(z_i)`. Kural uygulanır:

![Formül: \frac{\partial p_i}{\partial z_i} = \frac{e^{z_i}\,S - e^{z_i}\,e^{z_i}}{S^2} = \frac{e^{z_i}}{S} - \left(\frac{e^{z_i}}{S}\right)^2 = p_i - p_i^2 = p_i(1 - p_i).](gorsel/form-02.png)

**Durum *i* ≠ *j*.** Pay `e^(z_i)`, *z*ⱼ'ye bağlı değildir: *u*′ = 0. Kural:

![Formül: \frac{\partial p_i}{\partial z_j} = \frac{0\cdot S - e^{z_i}\,e^{z_j}}{S^2} = -\frac{e^{z_i}}{S}\cdot\frac{e^{z_j}}{S} = -p_i\,p_j.](gorsel/form-03.png)

İki durum tek formülde birleşir. *i* = *j* iken *δ*ᵢⱼ = 1 ve *p*ᵢ(1 − *p*ⱼ) = *p*ᵢ(1 − *p*ᵢ); *i* ≠ *j* iken *δ*ᵢⱼ = 0 ve *p*ᵢ(0 − *p*ⱼ) = −*p*ᵢ*p*ⱼ. Yani

![Formül: \frac{\partial p_i}{\partial z_j} = p_i\,(\delta_{ij} - p_j), \qquad J = \mathrm{diag}(p) - p\,p^\top.](gorsel/form-04.png)

Çapraz denetim (log yoluyla): ln *p*ᵢ = *z*ᵢ − ln *S* olduğundan `∂ln p_i/∂z_j = δ_ij − e^(z_j)/S = δ_ij − p_j`. Zincir kuralı ∂*p*ᵢ/∂*z*ⱼ = *p*ᵢ∂ln *p*ᵢ/∂*z*ⱼ verir; aynı sonuç.

> **Sonuç: softmax Jacobian'ı.** ∂*p*ᵢ/∂*z*ⱼ = *p*ᵢ(*δ*ᵢⱼ − *p*ⱼ), yani *i* = *j* için *p*ᵢ(1 − *p*ᵢ), *i* ≠ *j* için −*p*ᵢ*p*ⱼ. Matris: *J* = diag(*p*) − *pp*ᵀ. Simetriktir. Satır toplamı Σⱼ *J*ᵢⱼ = *p*ᵢ − *p*ᵢ Σⱼ *p*ⱼ = 0; yani *J***1** = 0. Bu, kaydırmaya değişmezliğin türev biçimidir: tüm *z*ⱼ birlikte artarsa *p* değişmez.

### 2. Çapraz entropi ile birleştirme

Önce kaybın *p*'ye türevi. *L* = −Σᵢ *y*ᵢ ln *p*ᵢ ve ∂ln *p*ᵢ/∂*p*ᵢ = 1/*p*ᵢ:

![Formül: \frac{\partial L}{\partial p_i} = -\frac{y_i}{p_i}.](gorsel/form-05.png)

Şimdi zincir kuralı: *L*, *z*ⱼ'ye bütün *p*ᵢ'ler üzerinden bağlıdır (Ders 4, Ders 6: VJP).

![Formül: \frac{\partial L}{\partial z_j} = \sum_{i=1}^{C} \frac{\partial L}{\partial p_i}\,\frac{\partial p_i}{\partial z_j}.](gorsel/form-06.png)

Toplamı iki parçaya böl: *i* = *j* terimi ve *i* ≠ *j* terimleri.

- *i* = *j* terimi: (−*y*ⱼ/*p*ⱼ)*p*ⱼ(1 − *p*ⱼ) = −*y*ⱼ(1 − *p*ⱼ) = −*y*ⱼ + *y*ⱼ*p*ⱼ.
- *i* ≠ *j* terimleri: `Σ_(i≠j) (−y_i/p_i)(−p_i p_j) = p_j Σ_(i≠j) y_i = p_j (1 − y_j)`. Burada `Σ_(i≠j) y_i = 1 − y_j` çünkü Σᵢ *y*ᵢ = 1.

İkisini topla:

![Formül: \frac{\partial L}{\partial z_j} = -y_j + y_j p_j + p_j - p_j y_j = p_j - y_j.](gorsel/form-07.png)

*y*ⱼ*p*ⱼ terimleri birbirini götürür. 1/*p*ᵢ bölmeleri *p*ᵢ çarpanıyla sadeleşti; bu sadeleşme sayısal kararlılığın kaynağıdır (bölüm 6).

**Kısa yol.** Aynı sonuca log-sum-exp ile tek adımda varılır. Σᵢ *y*ᵢ = 1 olduğundan

![Formül: L = -\sum_i y_i (z_i - \ln S) = -\sum_i y_i z_i + \ln S\sum_i y_i = -\sum_i y_i z_i + \ln S.](gorsel/form-08.png)

Türev: ∂(−Σᵢ *y*ᵢ*z*ᵢ)/∂*z*ⱼ = −*y*ⱼ ve `∂ln S/∂z_j = e^(z_j)/S = p_j`. Toplam *p*ⱼ − *y*ⱼ. Önemli: bu türetme Σᵢ *y*ᵢ = 1 varsayar. Toplam 1 değilse sonuç *p*ⱼ Σᵢ *y*ᵢ − *y*ⱼ olur.

> **Sonuç: softmax + çapraz entropi.**
>
> ![Formül: \frac{\partial L}{\partial z} = p - y.](gorsel/form-09.png)
>
> Her bileşen [−1, 1] aralığındadır. One-hot *y* için ‖*p* − *y*‖ ≤ √2 (aşağıda). Bileşenlerin toplamı 0'dır: Σⱼ(*p*ⱼ − *y*ⱼ) = 1 − 1 = 0.

Norm sınırının kanıtı: *y* doğru sınıf *c*'de one-hot olsun ve `q = 1 − p_c = Σ_(i≠c) p_i` olsun. `‖p − y‖^2 = (1 − p_c)^2 + Σ_(i≠c) p_i^2 = q^2 + Σ_(i≠c) p_i^2`. Pozitif sayılar için Σ *p*ᵢ² ≤ (Σ *p*ᵢ)², yani `Σ_(i≠c) p_i^2 ≤ q^2`. Böylece ‖*p* − *y*‖² ≤ 2*q*² ≤ 2. Logit ne kadar büyük olursa olsun gradyan sınırlıdır.

### 3. Batch ortalaması ve 1/*N*

Batch'te *N* örnek var. *Z* şekli (*N*, *C*), *Y* şekli (*N*, *C*), satır *n* örnek *n*'dir. Ortalama kayıp:

![Formül: L = \frac{1}{N}\sum_{m=1}^{N} L_m, \qquad L_m = -\sum_i Y_{mi}\ln P_{mi}.](gorsel/form-10.png)

*L*ₘ yalnız `Z_(m,:)` satırına bağlıdır. *Z*ₙⱼ'ye türev alırken *m* ≠ *n* terimleri sıfırdır:

![Formül: \frac{\partial L}{\partial Z_{nj}} = \frac{1}{N}\,\frac{\partial L_n}{\partial Z_{nj}} = \frac{1}{N}\,(P_{nj} - Y_{nj}).](gorsel/form-11.png)

> **Sonuç: batch.** *G* = ∂*L*/∂*Z* = (1/*N*)(*P* − *Y*), şekil (*N*, *C*). Toplam kayıp kullanırsan (`reduction='sum'`) 1/*N* yoktur: *G* = *P* − *Y*. Ders 6'daki 1/*N* kuralı budur: ortalama yalnız burada, bir kez uygulanır. PyTorch'ta `reduction='mean'` varsayılandır.

### 4. Sigmoid ve ikili çapraz entropi

Tek bir logit *z*, *p* = *σ*(*z*) = 1/(1 + *e*⁻ᶻ) ve etiket *y* ∈ {0, 1} olsun. İkili çapraz entropi (Ders 3):

![Formül: L = -\big[\,y\ln p + (1-y)\ln(1-p)\,\big].](gorsel/form-12.png)

Adım 1, *p*'ye türev:

![Formül: \frac{\partial L}{\partial p} = -\frac{y}{p} + \frac{1-y}{1-p} = \frac{-y(1-p) + (1-y)p}{p(1-p)} = \frac{p - y}{p(1-p)}.](gorsel/form-13.png)

Pay: −*y* + *yp* + *p* − *yp* = *p* − *y*. Adım 2, sigmoid türevi: *σ*′(*z*) = *σ*(*z*)(1 − *σ*(*z*)) = *p*(1 − *p*) (Ders 2). Zincir kuralı:

![Formül: \frac{\partial L}{\partial z} = \frac{p - y}{p(1-p)}\cdot p(1-p) = p - y.](gorsel/form-14.png)

> **Sonuç: sigmoid + BCE.** ∂*L*/∂*z* = *σ*(*z*) − *y*. Aynı biçim: tahmin eksi hedef. İki sınıflı softmax ile aynıdır: *z*₁ ve *z*₀ iki logit ise *p*₁ = *σ*(*z*₁ − *z*₀). Gradyan fark logit'i *d* = *z*₁ − *z*₀'a göre *p*₁ − *y*₁ çıkar; *z*₁ için *p*₁ − *y*₁, *z*₀ için *p*₀ − *y*₀ = −(*p*₁ − *y*₁).

### 5. Bu sadelik sayısal kararlılığa ne kazandırır

Saf yol: *p*'yi hesapla, ln *p* al, ardından zincirle: −*y*ᵢ/*p*ᵢ ve *p*ᵢ(1 − *p*ᵢ) çarpımı. Bir logit en büyük logit'ten çok küçükse, kaydırmadan sonra `e^(z_i−max(z))` alttan taşar (underflow) ve tam 0 olur (float64'te *z*ᵢ − max(*z*) < −745 civarı). O zaman:

- *p*ᵢ = 0 olur; ln *p*ᵢ = −∞; kayıp sonsuz.
- ∂*L*/∂*p*ᵢ = −*y*ᵢ/0 = −∞.
- *J* elemanı *p*ᵢ(1 − *p*ᵢ) = 0. Sonuç −∞·0 = `NaN`.

Birleşik formül *p* − *y* hiçbir bölme içermez. *p*ᵢ = 0 olsa bile gradyan 0 − *y*ᵢ olarak sonlu çıkar. Kayıp tarafında da log-softmax, *z* − max(*z*) − ln Σ *e*ᶻ⁻ᵐᵃˣ⁽ᶻ⁾ biçiminde hesaplanır (Ders 3); −∞ hiç oluşmaz. Kodda bu kıyas var.

İkinci kazanç öğrenme sinyali ile ilgilidir. Sigmoid çıktısına MSE uygularsan *L* = ½(*p* − *y*)², ∂*L*/∂*z* = (*p* − *y*) *p*(1 − *p*) olur. Model çok yanlış ve emin ise (*y* = 1, *z* = −10) *p*(1 − *p*) ≈ 4,5·10⁻⁵ gradyanı yok eder. Çapraz entropi bu çarpanı sadeleştirir ve gradyan ≈ −1 kalır (Şekil 3). Yanlış olduğunda en çok öğrenir.

![Çapraz entropi ve MSE gradyanı logit'e göre](gorsel/sek-03.png)

*Şekil 3. Doğru etiket y = 1 iken logit z'ye göre gradyan (formüllerden hesaplandı). Çapraz entropi (mavi) yanlış tahminde −1'e yaklaşır. Sigmoid + MSE (turuncu) z ≪ 0 bölgesinde sıfıra gider: doygunluk gradyanı öldürür.*

### 6. Etiket yumuşatma (label smoothing)

Sert hedef one-hot'tur: `y_c = 1`, diğerleri 0. Yumuşatılmış hedef *ε* ∈ (0, 1) ile

![Formül: \tilde y = (1-\varepsilon)\,y + \frac{\varepsilon}{C}\mathbf{1}.](gorsel/form-15.png)

Doğru sınıfta `ỹ_c = 1 − ε + ε/C`; diğer sınıflarda *ε*/*C*. Toplam: (1 − *ε* + *ε*/*C*) + (*C* − 1)*ε*/*C* = 1 − *ε* + *ε* = 1. Yani Σ *ỹ* = 1 ve bölüm 2'nin türetmesi aynen geçerlidir:

![Formül: \frac{\partial L}{\partial z} = p - \tilde y = (p - y) + \varepsilon\left(y - \frac{1}{C}\mathbf{1}\right).](gorsel/form-16.png)

İkinci terim, *ε*(*y* − 1/*C*), doğru sınıfta +*ε*(1 − 1/*C*), yanlışlarda −*ε*/*C* değerindedir. Etkisi şudur:

- Sert hedefle gradyan `p_c − 1` hiçbir zaman tam sıfır olmaz: `p_c → 1` için logit farkı sonsuza gider. Ağ bu yüzden logit'leri şişirir.
- Yumuşak hedefle gradyan, `p_c = 1 − ε + ε/C` olduğunda sıfırdır. Diğer *C* − 1 logit eşit ve `g = z_c − z_(diğer)` ise `p_c = e^g/(e^g + C − 1)`. Sıfır noktası: *e*ᵍ/(*e*ᵍ + *C* − 1) = 1 − *ε* + *ε*/*C*. Çöz: *g*\* = ln[(1 − *ε* + *ε*/*C*)(*C* − 1) / (1 − (1 − *ε* + *ε*/*C*))] = ln[(1 − *ε* + *ε*/*C*)(*C* − 1) / (*ε*(*C* − 1)/*C*)] = ln[(1 − *ε* + *ε*/*C*) / (*ε*/*C*)]. *ε* = 0,1, *C* = 10 için *g*\* = ln(0,91/0,01) = ln 91 ≈ 4,51.

![Sert ve yumuşatılmış hedefle doğru sınıf gradyanı](gorsel/sek-04.png)

*Şekil 4. Doğru sınıf logit'ine gradyan, logit farkına göre (C = 10, formülden hesaplandı). Sert hedef (mavi) sıfıra yalnız sonsuzda yaklaşır. Yumuşak hedef (turuncu) fark ≈ 4,51'de sıfırı keser; ötesinde gradyan pozitif olur ve logit'i geri çeker.*

Yumuşak hedefle doğru sınıfın logit'i sınırsız büyümez; ağ "çok emin" olmaktan vazgeçirilir. Bu bir düzenlileştirmedir (Ders 21'de ayrıntılı).

> **Sonuç: etiket yumuşatma.** *ỹ* = (1 − *ε*)*y* + *ε*/*C* ise ∂*L*/∂*z* = *p* − *ỹ* = (*p* − *y*) + *ε*(*y* − 1/*C*). Gradyan `p_c = 1 − ε + ε/C` iken sıfırlanır; logit farkı *g*\* = ln[(1 − *ε* + *ε*/*C*) / (*ε*/*C*)] ile sınırlı kalır (*ε* = 0,1, *C* = 10 için 4,51).

## Parça özeti

- Softmax Jacobian'ı ∂*p*ᵢ/∂*z*ⱼ = *p*ᵢ(*δ*ᵢⱼ − *p*ⱼ) olur; matris simetriktir ve her satırın toplamı 0'dır.
- Softmax + çapraz entropinin logit gradyanı *p* − *y*'dir; batch ortalamasında (*P* − *Y*)/*N*, sigmoid + BCE'de *σ*(*z*) − *y*. Formülde bölme yoktur; *p*ᵢ = 0 olsa da gradyan sonludur.
- Etiket yumuşatmada gradyan *p* − *ỹ* olur; logit farkı sınırlı kalır (*ε* = 0,1, *C* = 10 için 4,51).

## Cevaplar

### Önce hatırla

**Soru 1.** (1) Çıktıların toplamı 1'dir ve hepsi pozitiftir; yani bir olasılık dağılımıdır. (2) Kaydırmaya değişmezdir: tüm logit'lere aynı *c* eklenirse çıktı değişmez, softmax(*z* + *c***1**) = softmax(*z*). Bu yüzden pratikte önce max(*z*) çıkarılır (taşma önlenir).

**Soru 2.** `L = −Σ_(i=1)^C y_i ln p_i`. *y* one-hot ise yalnız doğru sınıf *c* kalır: `L = −ln p_c`. Bu, doğru sınıfa verilen olasılığın negatif log-olabilirliğidir.

**Soru 3.** ∂*L*/∂*x* = *J*ᵀ*v* (vektör-Jacobian çarpımı). *J* büyük ve çoğunlukla sıfırdır; yalnız çarpımın sonucu gerekir. Bu derste softmax için *J*'yi kendimiz yazacağız, çünkü *C* küçük bir sayıdır ve *J* ile türetme yapmak öğreticidir. Sonunda *J*'nin hiç kurulmadığı kısa bir formül çıkacak.

## Gezinme

- Önceki ders: Derin Öğrenme 3.06 — Matris biçiminde geri yayılım (yakında)
- Sonraki parça: Derin Öğrenme 3.07 · 2/2 — Softmax ve çapraz entropinin gradyanı: elle örnek, kod, hatalar ve sınav (yakında)
- Aşama dizini: [Derin Öğrenme 3 — Derin öğrenme çekirdeği: dizin](https://rose-omer.github.io/ml-yol-haritasi/asama-3/index.html)
- Kod (depo): [https://github.com/rose-omer/ml-yol-haritasi](https://github.com/rose-omer/ml-yol-haritasi)
