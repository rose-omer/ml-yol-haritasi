# Derin Öğrenme 3.08 · 1/2 — MLP'yi sıfırdan eğitmek: eğitim döngüsü, geri geçiş, gradyan denetimi

Derin Öğrenme Türkçe · Aşama 3 · Ders 08 · Parça 1/2 · Okuma süresi: yaklaşık 9 dk

**Ön koşul: **Derin Öğrenme 3.06 ve 3.07: matris biçiminde geri yayılım ve *p* − *y* gradyanı. Önce hatırla bölümündeki üç soru bunu yoklar.

## Bu parçada

- 2 → 16 → 16 → 2 MLP'nin ileri ve geri geçişini her satırın şekliyle yazarsın; geri geçişin her katmanda dört satırlık örüntüsünü görürsün.
- Gradyan denetimini merkezi fark ve göreli hatayla kurarsın; eşiklerin anlamını ve pratik kuralları öğrenirsin.
- Eğitim döngüsünün dört adımını, eğitim ve doğrulama ayrımını ve kayıp eğrisini okumayı öğrenirsin.

## Önce hatırla

Önceki derslerden üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 (Ders 6): *N* = 8, *D*ᵢₙ = 3, *D*ₒᵤₜ = 5 olan bir doğrusal katmanda yukarıdan gelen gradyan *G* şekli (8, 5) ise ∂*L*/∂*W*, ∂*L*/∂*b* ve ∂*L*/∂*X* formülleri ve şekilleri nedir?

**Soru 2.** Soru 2 (Ders 7): *N* örneklik batch'te ortalama çapraz entropi kaybının logit gradyanı nedir?

**Soru 3.** Soru 3 (Ders 2): ReLU'nun türevi nedir? Hangi durumda gradyan geri akmaz?

## Neden gerekli

Şimdiye kadar parçaları ayrı ayrı gördün: doğrusal katman (Ders 1), ReLU (Ders 2), çapraz entropi (Ders 3 ve 7), matris biçimli geri yayılım (Ders 6). Bu derste hepsini tek bir çalışan eğitim koduna bağlarsın.

Bunun üç faydası var.

- **Kütüphane kutusunu açarsın.** PyTorch'ta `loss.backward()` yazdığında olan şey, aşağıdaki on satırlık geri geçiştir. Eğitim bozulduğunda neye bakacağını bilirsin.
- **Her şeyi sayısal olarak doğrularsın.** Gradyan denetimi, kütüphanesiz çalışırken hatayı yakalamanın tek güvenilir yoludur. Bu alışkanlık PyTorch'ta özel `autograd.Function` yazarken de gerekecek (Ders 24).
- **Eğitim döngüsünü görürsün.** İleri, kayıp, geri, güncelle. Sonraki derslerin her konusu bu döngünün bir yerini değiştirir: eniyileyici dördüncü adımı, ilklendirme başlangıcı, normalizasyon ileri geçişi, düzenlileştirme kaybı.

## Sezgi

### Ağ

Bu derste kullanacağımız ağ iki girdi, 16 + 16 birimlik iki gizli katman ve iki çıktıdan oluşur. Çıktılar iki sınıfın logit'leridir; kayıp softmax + çapraz entropidir. Şekil 1 bu yapıyı ve her katmanın parametre şeklini gösterir.

![2-16-16-2 MLP mimarisi ve her katmanın parametre şekilleri](gorsel/sek-01.png)

*Şekil 1. İki gizli katmanlı MLP: 2 → 16 → 16 → 2. Her çizgi bir ağırlıktır. Parametre sayısı: 2·16 + 16 = 48, 16·16 + 16 = 272, 16·2 + 2 = 34; toplam 354.*

### Eğitim döngüsünün dört adımı

![Eğitim döngüsü: ileri geçiş, kayıp, geri geçiş, güncelleme](gorsel/sek-02.png)

*Şekil 2. Eğitim döngüsü. Her tur dört adımdan oluşur. Doğrulama kümesinde yalnız ilk iki adım yapılır; ağırlıklar güncellenmez.*

![Türetme kartı: Eğitim döngüsünün dört adımı](gorsel/tur-01.png)

*Türetme kartı: Eğitim döngüsünün dört adımı (adımlar numaralı).*

Adım 4'teki eksi işareti Ders 4'ten gelir: gradyan, kaybın en dik arttığı yönü gösterir; azaltmak için ters yöne gidersin. Adım büyüklüğünün neden *η* ile sınırlı olması gerektiğini Ders 9'da türeteceğiz.

### Eğitim ve doğrulama

Veriyi ikiye ayır: eğitim kümesi (gradyan buradan hesaplanır) ve doğrulama kümesi (yalnız ölçüm için). Ağ doğrulama örneklerini hiç görmez. Doğrulama kaybı, ağın *görmediği* veride ne yaptığını ölçer. Eğitim kaybı ağın ezberleme düzeyini de içerir; doğrulama kaybı içermez. İkisinin farkı genelleme açığıdır (Ders 20).

## Matematik: adım adım

Notasyon: *N* batch boyutu. *X* ∈ ℝᴺˣ² girdi. *y* ∈ {0, 1}ᴺ sınıf etiketleri; *Y* ∈ ℝᴺˣ² one-hot hâli. Parametreler: *W*₁ ∈ ℝ¹⁶ˣ², *b*₁ ∈ ℝ¹⁶, *W*₂ ∈ ℝ¹⁶ˣ¹⁶, *b*₂ ∈ ℝ¹⁶, *W*₃ ∈ ℝ²ˣ¹⁶, *b*₃ ∈ ℝ². ⊙ eleman eleman çarpımdır.

### İleri geçiş

![Formül: Z_1 = XW_1^\top + b_1,\quad A_1 = \mathrm{ReLU}(Z_1),\quad Z_2 = A_1W_2^\top + b_2,\quad A_2 = \mathrm{ReLU}(Z_2),\quad Z_3 = A_2W_3^\top + b_3,](gorsel/form-01.png)

![Formül: L = \frac{1}{N}\sum_{n=1}^{N} -\ln \mathrm{softmax}(Z_{3,n,:})_{y_n}.](gorsel/form-02.png)

![Tablo](gorsel/tab-01.png)

### Geri geçiş

Geri geçiş, ileri geçişin satırlarını tersten gezer. Her satır, Ders 6 ve 7'de türettiğin bir kuralı uygular. Yeni türetme yoktur; bu bir *birleştirmedir*.

![Tablo](gorsel/tab-02.png)

∂*L*/∂*X* hesaplanmaz; *X* veridir ve parametre değildir. Örüntüye bak: *G*ₗ = ∂*L*/∂*Z*ₗ ve *A*₀ = *X* olsun. Her katman *l* için sırayla (1) ∂*L*/∂*W*ₗ = *G*ₗᵀ*A*ₗ₋₁, (2) `∂L/∂b_l = Σ_n G_(l,n,:)`, (3) ∂*L*/∂*A*ₗ₋₁ = *G*ₗ*W*ₗ ve (4) bir önceki katmanın aktivasyon türeviyle çarp: *G*ₗ₋₁ = ∂*L*/∂*A*ₗ₋₁⊙*φ*′(*Z*ₗ₋₁). İster 3 ister 100 katman olsun, kod aynı döngüdür.

Geri geçişin `cache` ihtiyacı: (b) için *A*₂, (f) için *A*₁, (j) için *X*, (e) ve (i) için *Z*₂ ve *Z*₁ gerekir. Ara değerler ileri geçişte hesaplanır, geri geçişe kadar bellekte tutulur. Büyük batch'li derin ağlarda bellek tüketiminin çoğu zaman en büyük kalemi budur.

### Güncelleme

![Formül: \theta \leftarrow \theta - \eta\,\frac{\partial L}{\partial \theta},\qquad \theta \in \{W_1, b_1, W_2, b_2, W_3, b_3\}.](gorsel/form-03.png)

Bütün gradyanlar **önce** hesaplanır, **sonra** güncellenir. Sıra önemlidir: (d) adımı *W*₃'ün eski değerini kullanır. *W*₃'ü önce güncellersen ∂*L*/∂*A*₂ yanlış çıkar.

### Doğruluk

Doğruluk (accuracy): `(1/N) Σ_n 𝟙[arg max_j Z_(3,nj) = y_n]`. Kayıp ağın *güvenini* ölçer, doğruluk yalnız *sıralamayı*. Doğruluk 0,96'da sabit kalırken kayıp değişebilir; aşağıda bunu göreceksin.

### Gradyan denetimi (gradient check)

Geri geçişi elle yazdığında hata yapmak çok kolaydır. Denetim, analitik gradyanı sayısal gradyanla karşılaştırır (Ders 4: merkezi fark). Her parametre elemanı *θ*ᵢ için:

![Formül: g_i^{say} = \frac{L(\theta_i + h) - L(\theta_i - h)}{2h}.](gorsel/form-04.png)

Burada *h* küçük bir adımdır (10⁻⁶); *L*(*θ*ᵢ ± *h*), yalnız *θ*ᵢ değiştirilip bütün ileri geçişin yeniden çalıştırılmasıyla bulunur. Analitik gradyan *a* ile sayısal gradyan *s* (ikisi de parametre tensörünün tamamı) *göreli hata* ile karşılaştırılır:

![Formül: \mathrm{hata} = \frac{\lVert a - s\rVert}{\lVert a\rVert + \lVert s\rVert + \epsilon}, \qquad \epsilon = 10^{-12}.](gorsel/form-05.png)

Neden göreli? Mutlak fark gradyanın ölçeğine bağlıdır: gradyan 10⁻⁶ ise 10⁻⁵'lik fark kocaman bir hatadır; gradyan 10³ ise önemsizdir. Paydadaki *ε*, iki gradyan da sıfırsa 0/0'ı önler. Yorum için yaygın kural (float64 ve türevlenebilir nokta için):

- < 10⁻⁷: çok iyi. Formül büyük olasılıkla doğru.
- 10⁻⁷ ile 10⁻⁴ arası: kabul edilir; ReLU gibi kırılma noktası olan ağlarda ya da küçük gradyanlarda olağan.
- 10⁻⁴ ile 10⁻² arası: şüpheli; tekrar bak.
- > 10⁻²: büyük olasılıkla hata var.

Bu eşikler kesin teorem değil, pratik bir kuraldır; ağın derinliğine, *h* seçimine ve veri ölçeğine göre biraz oynar. Bu derste eşiği 10⁻⁶ aldık: doğru bir geri geçiş burada 10⁻⁸ civarında kalır; hatalı bir geri geçiş çoğunlukla çok daha büyük bir hata verir (Kendin yap, görev 2'de ölçeceksin).

Pratik kurallar:

- Her zaman float64 kullan; *h* = 10⁻⁶ ile float32 gürültüde boğulur (Ders 6).
- Küçük bir batch (8 örnek) ve küçük ağ yeter. Denetim parametre başına iki ileri geçiş ister; yani 354 parametre için 708 ileri geçiş. Eğitim sırasında asla çalıştırma.
- Her parametre tensörünü ayrı denetle; böylece hata hangi katmanda görünür.
- Rastgele dropout ya da veri artırma gibi rastgele işlemleri kapat; yoksa iki çağrı farklı kayıp verir.
- Kodu her değiştirdiğinde denetimi yeniden çalıştır.

![Her parametre için gradyan denetimi göreli hatası](gorsel/sek-03.png)

*Şekil 3. Gradyan denetiminin sonucu (kodla hesaplandı, 8 örnek, ilk durum). Altı parametrenin tümü 10⁻⁷ çizgisinin altında. Turuncu çizgi, hata kuşkusunun başladığı seviye.*

> **Sonuç.** MLP eğitimi = (1) ileri, (2) kayıp, (3) geri, (4) güncelle. Geri geçiş her katmanda dört satırdır: *dW*ₗ = *G*ₗᵀ*A*ₗ₋₁, `db_l = Σ_n G_(l,n,:)`, *dA*ₗ₋₁ = *G*ₗ*W*ₗ, *G*ₗ₋₁ = *dA*ₗ₋₁⊙*φ*′(*Z*ₗ₋₁). Başlangıç noktası, *M* katmanlı ağda `G_M = (P − Y)/N` (bu derste *M* = 3). Doğruluğu gradyan denetimiyle doğrula: göreli hata < 10⁻⁶.

### Kayıp eğrisini okumak

Eğitimin sağlığını kayıp eğrisinden okursun. Şekil 4 bu derste eğittiğimiz ağın gerçek eğrilerini gösterir.

![Eğitim ve doğrulama kaybı, epoch'a göre](gorsel/sek-04.png)

*Şekil 4. Eğitim kaybı (mavi) ve doğrulama kaybı (turuncu), her 50 epoch'ta ölçüldü. Eğitim kaybı sürekli düşer. Doğrulama kaybı epoch 200'e kadar düşer, sonra yavaşça yükselir.*

Eğriden ne çıkar?

- **Başlangıç.** Kayıp ≈ ln 2 = 0,693 ile başlar. İki sınıf ve ilk tahminler yaklaşık eşit olduğu için bu beklenen değerdir. Başka bir değerle başlıyorsa ilklendirmede ya da kayıpta hata vardır (Ders 15 ve 26).
- **İlk 100 epoch.** İki eğri birlikte düşer. Ağ henüz sinyali öğreniyor; ezberleme yok.
- **Epoch 200 sonrası.** Eğitim kaybı düşmeye devam eder, doğrulama kaybı yükselir. Bu aşırı öğrenmenin (overfitting) başlangıcıdır. Ağ eğitim örneklerinin ayrıntılarına uyar. Doğrulama doğruluğu ise (0,965) neredeyse sabittir: ağ yanlış örneklerde fazla emin olmaya başlamıştır; sıralama bozulmamıştır. Bu yüzden yalnız doğruluğa bakmak yetmez.
- **Pratik karar.** Doğrulama kaybı en düşük olduğu epoch'ta durmak (erken durdurma, Ders 21) ya da düzenlileştirme eklemek gerekir.

![Tablo](gorsel/tab-03.png)

Ders 26'da bu tablo tamamlanır.

![Eğitilen MLP'nin karar sınırı ve veri noktaları](gorsel/sek-05.png)

*Şekil 5. Eğitilen ağın karar sınırı. Arka plan renkleri ağın her noktada tahmin ettiği sınıftır; noktalar veridir (dolu: eğitim, halka: doğrulama). Ağ iki ayı doğrusal olmayan bir sınırla ayırır; birkaç gürültülü nokta yanlış tarafta kalır.*

## Parça özeti

- MLP eğitimi dört adımdır: ileri, kayıp, geri, güncelle. Bütün gradyanlar önce hesaplanır, sonra güncellenir.
- Geri geçiş her katmanda *dW*ₗ = *G*ₗᵀ*A*ₗ₋₁, sapma için satır toplamı, *dA*ₗ₋₁ = *G*ₗ*W*ₗ ve aktivasyon türeviyle çarpımdır. Doğruluğunu gradyan denetimiyle doğrula: göreli hata < 10⁻⁶.
- Kayıp ln 2 ≈ 0,693 ile başlar. Doğrulama kaybı epoch 200'den sonra yükselir, doğruluk 0,965'te kalır: kaybı ve doğruluğu birlikte izle.

## Cevaplar

### Önce hatırla

**Soru 1.** ∂*L*/∂*W* = *G*ᵀ*X*, şekil (5, 3). `∂L/∂b = Σ_n G_(n,:)` (eksen 0 üzerinden toplam), şekil (5,). ∂*L*/∂*X* = *GW*, şekil (8, 3). Her gradyan kendi değişkeniyle aynı şekildedir.

**Soru 2.** *G* = (*P* − *Y*)/*N*. *P* softmax çıktısı, *Y* one-hot etiket, şekil (*N*, *C*). 1/*N* çarpanı ortalamadan gelir ve yalnız burada bir kez uygulanır.

**Soru 3.** ReLU′(*z*) = 1 (*z* > 0), aksi hâlde 0. Girdisi negatif olan birimde gradyan sıfırlanır. Bir birim hiçbir örnekte pozitif girdi almazsa hiç öğrenmez (ölü ReLU).

## Gezinme

- Önceki ders: Derin Öğrenme 3.07 — Softmax ve çapraz entropinin gradyanı (yakında)
- Sonraki parça: Derin Öğrenme 3.08 · 2/2 — MLP'yi sıfırdan eğitmek: elle örnek, NumPy kodu, hatalar ve sınav (yakında)
- Aşama dizini: [Derin Öğrenme 3 — Derin öğrenme çekirdeği: dizin](https://rose-omer.github.io/ml-yol-haritasi/asama-3/index.html)
- Kod (depo): [https://github.com/rose-omer/ml-yol-haritasi](https://github.com/rose-omer/ml-yol-haritasi)
