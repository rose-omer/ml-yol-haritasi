# Derin Öğrenme 4.7 — Öğrenilmiş akış ve kalibrasyonsuz 3B: RAFT, DUSt3R, MASt3R ve VGGT

Derin Öğrenme Türkçe · Aşama 4 · Ders 4.7 · Okuma süresi: yaklaşık 274 dk

**Bu dersin sonunda:**

- Klasik akışın üç sınırını (büyük hareket, doku yokluğu, örtülme) varsayımlara bağlar, RAFT'ın tüm çiftler korelasyon hacmini tek matris çarpımı olarak yazar, bellek maliyetini hesaplar, ConvGRU kapılarını ve üstel ağırlıklı dizi kaybını kurar, EPE'yi ölçersin.
- Nokta haritasını (pointmap) tanımlar, derinlik ve iç parametreden kurulumunu türetir, DUSt3R'ın güven ağırlıklı kaybını ve ağırlıklı Procrustes hizalamasını yazar, göreli pozu Procrustes ve PnP ile çıkarırsın.
- MASt3R'ın eşleme başlığını ve InfoNCE kaybını türetir, hızlı karşılıklı eşlemenin yakınsadığını ispatlar, kaba-ince eşlemeyi hesaplar, MASt3R-SfM ve MASt3R-SLAM'i klasik hatlarla karşılaştırırsın.
- VGGT'nin dönüşümlü çerçeve içi ve küresel dikkatinin işlem sayısını türetir, dört çıktı başlığını ve 9 sayılık kamera kodlamasını çözer, çıktıyı demet ayarıyla iyileştirip COLMAP biçimine yazarsın.
- Her konunun NumPy kodunu çalıştırır, resmî depo ve torchvision çıktısıyla karşılaştırır, farkı sayıyla yazarsın.

## Bu derste

- Konu 1: RAFT: öğrenilmiş optik akış
- Konu 2: DUSt3R: kalibrasyonsuz nokta haritası
- Konu 3: MASt3R: eşlemeli nokta haritası ve SfM'e yerleşim
- Konu 4: VGGT: tek geçişte çok görüntülü geometri

## Konu 1: RAFT: öğrenilmiş optik akış

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz. Ön koşul: [Aşama 3, Ders 0025](../../asama-3/lessons/0025-module-dataloader-egitim-dongusu.html) (PyTorch modülü ve eğitim döngüsü).

**Soru 1.** Soru 1 ([Ders 4.5](0021-optik-akis-lucas-kanade-horn-schunck.html)): optik akış kısıt denklemi `I_x u + I_y v + I_t = 0` hangi iki varsayımdan türer? Hangisi büyük harekette bozulur?

**Soru 2.** Soru 2 ([Ders 4.4](0019-stereo-eslesme-blok-ve-sgm.html)): stereoda maliyet hacmi (cost volume) nedir? Boyutu nedir?

**Soru 3.** Soru 3 ([Ders 4.2, Konu 3](0007-fourier-ornekleme-ve-piramitler.html)): Gauss piramidinde bir düzey aşağı inince piksel koordinatı nasıl değişir? Kaba düzeyde 1 piksellik kayma ince düzeyde kaç piksel eder?

### Neden gerekli

Klasik yoğun akış (Lucas-Kanade, Horn-Schunck, Farnebäck; Ders 4.5) elle yazılmış bir enerjiyi en küçükler: bir veri terimi (parlaklık sabitliği) ve bir düzgünlük terimi. RAFT makalesi bu yaklaşımın sınırlarını açıkça sayar (RAFT §1): hızlı hareket eden nesneler, örtülme, hareket bulanıklığı ve dokusuz yüzeyler.

- **Büyük hareket.** Veri terimi birinci mertebe Taylor ile yazılır; yalnız küçük kaymada geçerlidir (RAFT §2). Kabadan inceye piramit büyük hareketi kaba düzeyde yakalar, ama kaba düzeyde kaybolan küçük ve hızlı nesneyi bir daha bulamaz (RAFT §2).
- **Doku yokluğu.** Düz bir duvarda gradyan sıfırdır; veri terimi akış hakkında bilgi vermez. Akış yalnız düzgünlük teriminden, komşulardan "doldurulur".
- **Örtülme.** I1'deki bir piksel I2'de görünmüyorsa parlaklık sabitliği hiçbir *f* için sağlanmaz. Veri terimi yanlış bir eşi zorla seçer.

RAFT (Recurrent All-Pairs Field Transforms, 2020) üç parçayla bu sınırları zorlar: (1) öğrenilen öznitelikler (parlaklık yerine), (2) bütün piksel çiftlerinin benzerliği (Taylor yaklaşımı yerine), (3) bir optimizasyon algoritmasını taklit eden, ağırlıkları paylaşılan yinelemeli güncelleme (elle yazılmış enerji yerine). Yayımlandığında Sintel final'de EPE'yi 4,098'den 2,855 piksele, KITTI'de F1-all'ı %6,10'dan %5,10'a indirdi (RAFT özet). Bu derste anılan SEA-RAFT ve RAFT-Stereo aynı yinelemeli çerçeveyi sürdürür. Bu derste kamera videosu yerine TUM RGB-D `fr1_xyz` kareleri kullanılır.

### Sezgi

Klasik bir optimizasyon algoritmasının bir adımını düşün: mevcut akış tahminine bak, I2'de tahminin gösterdiği yerin çevresindeki eşleşme maliyetlerini oku, maliyeti azaltan yöne küçük bir adım at. RAFT bu adımı öğrenir (RAFT §1, §2 "learning to optimize"). Maliyet bilgisini önceden hesaplanmış bir tablodan, korelasyon hacminden okur. Adımın yönünü bir tekrarlayan birim (ConvGRU) önerir. Aynı birim 12, 32, hatta 200 kez uygulanır; ağırlıklar her adımda aynıdır (RAFT §3.3, §4.3).

İkinci sezgi "tek çözünürlük"tür. Klasik piramit, akışı önce kaba ölçekte kestirir, sonra ince ölçekte düzeltir; kaba ölçekteki hata kalıcı olur. RAFT tek bir akış alanını hep 1/8 çözünürlükte tutar. Çok ölçekli olan akış değil, korelasyon hacmidir: I2 tarafı havuzlanır, I1 tarafı hep ince kalır (RAFT §3.2). Böylece her piksel aynı anda hem yakın çevresini (ince düzey) hem 200 piksel uzağı (kaba düzey) görür.

Üçüncü sezgi yukarı örneklemedir. 1/8 çözünürlükteki akış tam çözünürlüğe çıkarılırken, bir nesne sınırındaki ince piksel iki farklı hareketin ortalamasını almamalıdır. Ağ, her ince piksel için 3 × 3 kaba komşunun ağırlıklarını kendisi seçer: sınırın doğru tarafındaki komşuya yaslanır.

![RAFT mimarisi: kodlayıcılar, korelasyon piramidi, ConvGRU döngüsü ve dışbükey yukarı örnekleme](gorsel/k1-sek-01.png)

*Şekil 1. RAFT'ın üç aşaması (RAFT Şekil 1). Öznitelik kodlayıcı iki kareye aynı ağırlıkla uygulanır; korelasyon hacmi ve piramidi bir kez kurulur. Bağlam kodlayıcı yalnız I1'e uygulanır; çıktısı gizli durumun ilk değeri ve her yinelemeye giren bağlam olarak ikiye bölünür. Güncelleme döngüsü aynı ağırlıklarla T kez döner; her ara tahmin yukarı örneklenir ve kayba girer.*

### Matematik: adım adım

Gösterim. İki ardışık RGB kare `I_1, I_2 ∈ ℝ^(H×W×3)`. Akış *f* = (*f*¹, *f*²): I1'deki her piksel *x* = (*u*, *v*) I2'de *x*′ = (*u* + *f*¹(*x*), *v* + *f*²(*x*))'e gider (RAFT §3; makale burada "I2'deki her piksel" der, bu bir yazım hatasıdır: akış I1'in pikselleri üstünde tanımlıdır). 1/8 ölçekteki ızgara boyutu *h* = *H*/8, *w* = *W*/8; piksel sayısı *N* = *hw*. Öznitelik boyutu *D*. Yineleme sayısı *T*, yineleme dizini *k* ya da *i*. Makale yineleme sayısına hem *N* (kayıp (7)) hem *M* (§3.2) der ve *N*'yi piksel sayısı için de kullanır; karışmaması için bu derste yineleme sayısı hep *T*'dir. Kayıp için gösterim kuralının *L* simgesi kullanılır; piramit düzey sayısı da makaledeki gibi 4'tür ve harfle gösterilmez. Kaynak: RAFT makalesi (Teed, Deng 2020); denklem numaraları makalenindir.

#### 1. Klasik akışın sınırları: varsayımlardan sonuca

Ders 4.5'in veri terimi *E*ᵥₑᵣᵢ(*f*) = Σₓ *ρ*(*I*₂(*x* + *f*(*x*)) − *I*₁(*x*)). Üç varsayım ayrı ayrı bozulur.

![Türetme kartı: 1. Klasik akışın sınırları: varsayımlardan sonuca](gorsel/k1-tur-01.png)

*Türetme kartı: Klasik akışın sınırları: varsayımlardan sonuca (adımlar numaralı).*

**RAFT'ın cevabı.** (1) Taylor yerine bütün çiftlerin benzerliği: büyük kayma da tabloda vardır. (2) Parlaklık yerine öğrenilen öznitelik ve bağlam: dokusuz bölgede ağ, bağlam özniteliklerinden nesne sınırlarını görür ve akışı nesne içinde yayar (RAFT §4.3 "Context"). (3) Örtülme için açık bir model yoktur; ağ veriden öğrenir (eğitimde I2'de rastgele dikdörtgen silme, RAFT Ek C).

> **Sonuç: sınırlar.** Büyük hareket Taylor yaklaşımından, doku yokluğu sıfır gradyandan, örtülme parlaklık sabitliğinin hiç sağlanmamasından gelir. RAFT birinciyi tüm çiftler korelasyonuyla, ikincisini bağlam ve öğrenilen güncellemeyle, üçüncüsünü veriyle karşılar.

#### 2. Öznitelik kodlayıcı ve bağlam kodlayıcı

![Türetme kartı: 2. Öznitelik kodlayıcı ve bağlam kodlayıcı](gorsel/k1-tur-02.png)

*Türetme kartı: Öznitelik kodlayıcı ve bağlam kodlayıcı (adımlar numaralı).*

**Ablasyon** (RAFT Tablo 2). Bağlam kaldırılınca Sintel clean EPE 1,63'ten 1,93'e çıkar. Çok ölçekli öznitelik (her ölçekte ayrı hacim) tek ölçekten kötüdür (2,08).

#### 3. Tüm çiftler korelasyon hacmi

**Tanım** (RAFT (1)). `g^((1)) = g_θ (I_1)`, `g^((2)) = g_θ (I_2)`, ikisi de *h*×*w*×*D*:

![Formül: C_{ijkl} = \sum_{c=1}^{D} g^{(1)}_{ijc}\, g^{(2)}_{klc}, \qquad C \in \mathbb R^{h\times w\times h\times w}.](gorsel/k1-form-01.png)

(*i*, *j*) I1'in, (*k*, *l*) I2'nin 1/8 ızgarasındaki satır ve sütundur. `C_(ij··)`, I1'in tek bir pikselinin I2'nin her yerine benzerlik haritasıdır (RAFT Şekil 2).

![Türetme kartı: 3. Tüm çiftler korelasyon hacmi](gorsel/k1-tur-03.png)

*Türetme kartı: Tüm çiftler korelasyon hacmi (adımlar numaralı).*

**Neden yerel değil de tüm çiftler?** RAFT Tablo 2: hacim yalnız 32 piksellik komşulukta kurulunca Sintel clean EPE 2,91; 64 pikselde 2,06; 128 pikselde 1,64; tüm çiftlerde 1,63. 128 piksel Sintel'e yeter, ama tüm çiftler aralık seçme zorunluluğunu kaldırır ve tek matris çarpımıdır (RAFT §4.3).

#### 4. Korelasyon piramidi ve havuzlamanın doğrusallığı

**Kuruluş** (RAFT §3.2). *C*'nin *son iki boyutu* (I2 tarafı) çekirdek ve adımı 1, 2, 4, 8 olan ortalama havuzlamayla küçültülür: dört düzey {*C*¹, *C*², *C*³, *C*⁴}. Düzey *k*'nın boyutu *h*×*w*×*h*/2ᵏ⁻¹×*w*/2ᵏ⁻¹. (Makale boyutu *H*/2ᵏ diye yazar ve çekirdekleri 1, 2, 4, 8 sayar; çekirdek 2ᵏ⁻¹ olduğuna göre doğru üs *k* − 1'dir. Uygulamada *C*ᵏ⁺¹, *C*ᵏ'nın 2 × 2 ortalamasıdır; ardışık 2 × 2 ortalamalar 2ᵏ⁻¹×2ᵏ⁻¹ ortalamaya eşittir.) İlk iki boyut (I1 tarafı) hiç küçültülmez: her I1 pikseli kendi yüksek çözünürlüklü satırını korur. Bu sayede küçük, hızlı nesnenin pikseli kaybolmaz.

**Önerme** (RAFT §3.2, "Efficient Computation"). Düzey *m*'deki (*s* = 2ᵐ⁻¹) korelasyon, I1 özniteliğiyle *s*×*s* havuzlanmış I2 özniteliğinin iç çarpımıdır:

![Formül: C^m_{ijkl} = \frac{1}{s^2}\sum_{p=0}^{s-1}\sum_{q=0}^{s-1}\big\langle g^{(1)}_{ij},\, g^{(2)}_{sk+p,\,sl+q}\big\rangle = \Big\langle g^{(1)}_{ij},\; \frac{1}{s^2}\sum_{p,q} g^{(2)}_{sk+p,\,sl+q}\Big\rangle.](gorsel/k1-form-02.png)

**İspat.**

![Türetme kartı: 4. Korelasyon piramidi ve havuzlamanın doğrusallığı](gorsel/k1-tur-04.png)

*Türetme kartı: Korelasyon piramidi ve havuzlamanın doğrusallığı (adımlar numaralı).*

**Sonuç.** İki eşdeğer uygulama vardır. (a) *C*'yi bir kez kur ve havuzla: bellek *O*(*N*²), her yineleme yalnız okuma. (b) Yalnız havuzlanmış I2 özniteliklerini sakla; her yinelemede bakılan değerleri o an hesapla: bellek *O*(*N*), işlem *O*(*NT*) (RAFT §3.2). Makale (a)'yı seçer: 1088 × 1920 videoda bile toplam sürenin %17'si (RAFT §3.2).

**Piramit belleği.** Düzeyler *N*·*N*/4ᵏ⁻¹ sayı tutar. Toplam *N*²(1 + 1/4 + 1/16 + 1/64) = *N*²·85/64 = 1,328 *N*² (geometrik dizi). Tek sayılı boyutlarda havuzlama son satırı atar; oran biraz küçülür (TUM'da 1,327).

#### 5. Yarıçap içinde bakma

**Izgara** (RAFT (2)). Mevcut akış *f* ile I1 pikseli *x* I2'de *x*′ = *x* + *f*(*x*)'e gider. Çevresindeki ızgara:

![Formül: \mathcal N(x')_r = \{\, x' + d \;:\; d \in \mathbb Z^2,\; \|d\|_1 \le r \,\}.](gorsel/k1-form-03.png)

**Dikkat: norm.** Makale ‖*d*‖₁ yazar; bu bir yazım hatasıdır. Resmî kod ve torchvision kare ızgara kullanır: `‖d‖_(∞) ≤ r`, yani (2*r* + 1)² nokta (torchvision `CorrBlock` açıklaması bunu yazım hatası olarak not eder). *r* = 4'te L1 elmas 41 nokta, kare 81 noktadır. Bu derste her yerde kare ızgara kullanılır.

![Türetme kartı: 5. Yarıçap içinde bakma](gorsel/k1-tur-05.png)

*Türetme kartı: Yarıçap içinde bakma (adımlar numaralı).*

**Yarım piksel ayrıntısı.** 2 × 2 havuzlanmış hücre *k*, ince ızgarada 2*k* ve 2*k* + 1'i kapsar; merkezi 2*k* + 0,5'tir. Tam karşılık *x* ↦ (*x* − 0,5)/2 olurdu. Kod *x*/2 kullanır: kaba düzeylerde yarım hücrelik sistematik kayma vardır. Ağ eğitimde bu kaymayı öğrenir; kendi bakma işlevini yazıp eğitilmiş ağırlıkla kullanırsan aynı kuralı korumalısın.

**Ablasyon** (RAFT Tablo 2). *r* = 0 (yalnız *x*′'teki tek değer) bile kaba akış verir (EPE 3,41); *r* = 1: 1,80; *r* = 2: 1,78; *r* = 4: 1,63. Havuzlama (piramit) kaldırılınca 1,95.

![Korelasyon piramidi ve dört düzeyde 3 x 3 bakma penceresi](gorsel/k1-sek-02.png)

*Şekil 2. Korelasyon piramidi ve bakma (RAFT Şekil 2, §3.2). Bir I1 pikselinin 8 × 8'lik benzerlik haritası 2 × 2 ortalamayla üç kez küçültülür. Mavi nokta *x*′'nin her düzeydeki konumu (*x*′/2ᵏ⁻¹), turuncu kare 3 × 3'lük bakma penceresi. Pencere her düzeyde aynı sayıda hücredir; kaba düzeyde aynı pencere ince ölçekte 8 kat geniş bir alanı görür. Kaba düzeyde pencerenin çoğu harita dışındadır ve 0 okur.*

#### 6. Yinelemeli güncelleme ve ConvGRU

**Dizi** (RAFT §3.3). Başlangıç *f*₀ = 0; her yinelemede güncelleme işleci bir artım Δ*f* önerir:

![Formül: f_{k+1} = f_k + \Delta f_k, \qquad k = 0, 1, \dots, T-1.](gorsel/k1-form-04.png)

(Makale "*f*ₖ₊₁ = Δ*f* + *f*ₖ₊₁" yazar; sağdaki *f*ₖ₊₁ yazım hatasıdır, *f*ₖ olmalıdır.) Ağırlıklar yinelemeler arasında paylaşılır (RAFT §3.3). Video için sıcak başlangıç (warm start): önceki çiftin akışı ileri izdüşürülür, boşluklar en yakın komşuyla doldurulur ve *f*₀ olarak kullanılır (RAFT §3.3, Tablo 1 "warm-start").

**Girdi** (RAFT §3.3 "Inputs", Şekil 7). (a) *x* + *f*ₖ çevresinde bakılan korelasyon öznitelikleri, iki evrişimden geçer. (b) Akışın kendisi, iki evrişimden geçer. (c) Bağlam öznitelikleri. Üçü uç uca eklenir: *x*ₜ.

**ConvGRU** (RAFT (3)-(6)). GRU hücresinin tam bağlı katmanları 3 × 3 evrişimle değiştirilir. [·, ·] kanal boyunca uç uca eklemedir, *σ* lojistik fonksiyon, ⊙ eleman eleman çarpım:

![Formül: z_t = \sigma\big(\mathrm{Conv}_{3\times3}([h_{t-1}, x_t], W_z)\big) \quad (3)](gorsel/k1-form-05.png)

![Formül: r_t = \sigma\big(\mathrm{Conv}_{3\times3}([h_{t-1}, x_t], W_r)\big) \quad (4)](gorsel/k1-form-06.png)

![Formül: \tilde h_t = \tanh\big(\mathrm{Conv}_{3\times3}([r_t \odot h_{t-1}, x_t], W_h)\big) \quad (5)](gorsel/k1-form-07.png)

![Formül: h_t = (1 - z_t)\odot h_{t-1} + z_t \odot \tilde h_t \quad (6)](gorsel/k1-form-08.png)

![Türetme kartı: 6. Yinelemeli güncelleme ve ConvGRU](gorsel/k1-tur-06.png)

*Türetme kartı: Yinelemeli güncelleme ve ConvGRU (adımlar numaralı).*

**Önerme: gizli durum sınırlıdır.** |*h*₀| ≤ 1 ise her *t* için |*h*ₜ| ≤ 1 (eleman eleman).

**İspat** (tümevarım).

![Türetme kartı: 6. Yinelemeli güncelleme ve ConvGRU](gorsel/k1-tur-07.png)

*Türetme kartı: Yinelemeli güncelleme ve ConvGRU (adımlar numaralı).*

**Yorum.** Girdi ne kadar büyük olursa olsun durum patlamaz. Makale bunu "sınırlı aktivasyonlar sabit noktaya yakınsamayı kolaylaştırır" diye anlatır (RAFT §3.3); 200 yinelemede bile ıraksama yoktur (RAFT Tablo 2). Ablasyon: GRU yerine üç ReLU evrişim, EPE 1,63'ten 2,04'e çıkar; ağırlıklar paylaşılmayınca 1,96 ve 32,5 M parametre (RAFT Tablo 2).

**Gradyan kesme** (RAFT §4). Eğitimde Δ*f* + *f*ₖ toplamında gradyan yalnız Δ*f* dalından akar; *f*ₖ dalının gradyanı sıfırlanır. Kodda `coords1 = coords1.detach()`. Böylece her yineleme kendi artımından sorumlu tutulur ve 12 adım boyunca geri yayılım bakma koordinatlarından geçmez.

**Optimizasyon bağı.** Klasik yöntem *f*ₖ₊₁ = *f*ₖ − *η*∇*E*(*f*ₖ) adımını elle yazılmış *E*'den türetir. RAFT ∇*E*'yi hiç tanımlamaz; korelasyon tablosundan yerel maliyet görüntüsünü okur ve adımı ağa önerir (RAFT §2 "Learning to Optimize"). Bu yüzden eğitimde görmediği kadar çok yinelemede de kararlı kalır.

> **Sonuç: güncelleme işleci.** Girdi: bakılan korelasyon + akış + bağlam. ConvGRU (3)-(6), gizli durum hep [−1, 1]'de. Akış başlığı Δ*f* verir; *f*ₖ₊₁ = *f*ₖ + Δ*f*. Ağırlıklar paylaşılır; *f*ₖ yolunda gradyan kesilir.

#### 7. 1/8 çözünürlükten dışbükey birleşimli yukarı örnekleme

**Tanım** (RAFT §3.3 "Upsampling", Ek B). Gizli durumdan iki evrişim *h*×*w*×(8·8·9)'luk bir maske üretir. İnce piksel (8*i* + *a*, 8*j* + *b*), *a*, *b* ∈ {0, …, 7}, için 9 logit *m*ₙ vardır; *n*, kaba hücre (*i*, *j*)'nin 3 × 3 komşularını sayar. Ağırlıklar softmax'tır, çıktı komşu akışların ağırlıklı toplamıdır:

![Formül: w_n = \frac{e^{m_n}}{\sum_{n'=1}^{9} e^{m_{n'}}}, \qquad f^{\uparrow}(8i + a,\, 8j + b) = 8\sum_{n=1}^{9} w_n\, f(n).](gorsel/k1-form-09.png)

8 çarpanı birim dönüşümüdür: 1/8 ızgarada 1 hücre, tam çözünürlükte 8 pikseldir. Uygulamada `unfold` ile 3 × 3 komşular toplanır (RAFT §3.3); kenarda dolgu 0'dır.

**Önerme: çıktı komşuların aralığındadır.** Her bileşen için `8 min_n f(n) ≤ f↑ ≤ 8 max_n f(n)`.

**İspat.** *w*ₙ > 0 ve Σ *w*ₙ = 1 (softmax). `f↑/8 = Σ w_n f(n) ≤ Σ w_n max f = max f`; alt sınır aynı biçimde. ∎

![Türetme kartı: 7. 1/8 çözünürlükten dışbükey birleşimli yukarı örnekleme](gorsel/k1-tur-08.png)

*Türetme kartı: 1/8 çözünürlükten dışbükey birleşimli yukarı örnekleme (adımlar numaralı).*

![Dışbükey yukarı örnekleme: bir ince pikselin 3 x 3 kaba komşu ağırlıkları ve hareket sınırında ikili doğrusal ile karşılaştırma](gorsel/k1-sek-03.png)

*Şekil 3. Solda elle örneğin 4. adımı: 3 × 3 kaba komşunun akışları (1/8 ölçek) ve softmax ağırlıkları; ince pikselin akışı 8 Σ *wf*. Ağırlıklar pozitif ve toplamı 1 olduğu için sonuç her zaman komşuların aralığındadır. Sağda bir sınır: ikili doğrusal yukarı örnekleme 0 ile 10 piksel arasında rampa çizer (iki hareketi karıştırır); doğru taraftaki komşuyu seçen dışbükey maske basamağı korur.*

#### 8. Üstel ağırlıklı dizi kaybı

**Tanım** (RAFT (7), §3.4). Bütün yinelemelerin tahminleri (yukarı örneklenmiş) gerçek akış `f_gt`'ye L1 uzaklıkla bağlanır:

![Formül: L = \sum_{i=1}^{T} \gamma^{T-i}\,\|f_{gt} - f_i\|_1, \qquad \gamma = 0{,}8.](gorsel/k1-form-10.png)

![Türetme kartı: 8. Üstel ağırlıklı dizi kaybı](gorsel/k1-tur-09.png)

*Türetme kartı: Üstel ağırlıklı dizi kaybı (adımlar numaralı).*

**Uç nokta hatası (EPE, end-point error).** Değerlendirme ölçütüdür: `EPE = (1/|Ω|) Σ_(x∈Ω)‖f(x) − f_gt (x)‖_2`; Ω gerçek akışı olan pikseller. Kayıp L1, ölçüt L2 normudur. KITTI ayrıca F1-all yayımlar: EPE'si hem 3 pikselden hem gerçek akış büyüklüğünün %5'inden büyük olan piksellerin yüzdesi (KITTI 2015 tanımı; RAFT makalesi tanımı vermez, Tablo 1'de kullanır).

> **Sonuç: kayıp.** `L = Σ_i γ^(T−i)‖f_gt − f_i‖_1`, *γ* = 0,8: bütün ara tahminler denetlenir, son tahmin en ağır. *T* = 12'de son yinelemenin payı %21,5, ilkinin ağırlığı 0,086. Ölçüt EPE (L2, piksel).

#### 9. Yineleme sayısıyla hız-doğruluk ödünleşimi

**Süre modeli.** Kodlayıcılar ve korelasyon hacmi bir kez; bakma + GRU + başlık her yinelemede. Toplam süre *t*(*T*) ≈ *t*₀ + *T* *t*₁: yinelemeye göre yaklaşık doğrusaldır (küçük *T*'de GPU çekirdek başlatma gecikmesi baskındır; ölçüm kod bölümünde). Yukarı örnekleme her yinelemede de yapılır (eğitimde kayıp için); çıkarımda yalnız sonuncusu gerekir.

**Doğruluk** (RAFT Tablo 2, C+T eğitimi, Sintel clean / final EPE):

![Tablo](gorsel/k1-tab-01.png)

Hata ilk birkaç yinelemede hızla düşer; 32'den sonra kazanç küçüktür; 200'de ıraksama yoktur. RAFT 3 yinelemede PWC-Net'i, 6 yinelemede FlowNet2'yi geçer (RAFT §4.3). Güncelleme büyüklüğü ‖Δ*f*ₖ‖ yinelemeyle azalır: dizi bir sabit noktaya yakınsar (RAFT Ek D, Şekil 10). Uygulamada *T* bir ayardır: gerçek zamanlı iş için az, çevrimdışı iş için çok yineleme. Eğitimle değil, çıkarımda seçilir.

**Süre** (RAFT §4.4, Ek D Tablo 4). 10 yinelemede 1080Ti'de RAFT 0,10 s, RAFT-S 0,05 s. Makale §1: 1088 × 436 videoda 10 kare/s, RAFT-S 20 kare/s. 1080p videoda 12 yineleme 550 ms, tüm çiftler korelasyonu 95 ms (RAFT §4.5). Bu makinede RAFT-small'ın ölçülen süreleri kod bölümündedir.

#### 10. Eğitim verileri ve EPE sonuçları

![Türetme kartı: 10. Eğitim verileri ve EPE sonuçları](gorsel/k1-tur-10.png)

*Türetme kartı: Eğitim verileri ve EPE sonuçları (adımlar numaralı).*

**Sonuçlar** (RAFT Tablo 1). Yalnız C+T eğitimiyle (genelleme): Sintel train clean 1,43, final 2,71; KITTI-15 train EPE 5,04, F1-all %17,4. RAFT-S aynı koşulda 2,21 / 3,35 / 7,51 / %26,9. Veri kümesine özgü ince ayarla Sintel test clean 1,94 (sıcak başlangıçla 1,61), final 3,18 (2,86); KITTI test F1-all %5,10. Sentetik veriyle eğitilen bir ağın gerçek sahneye (KITTI) genellemesi, ağırlık paylaşımlı güncelleme yapısına bağlanır: "arama uzayını daraltır, aşırı öğrenme riskini azaltır" (RAFT §4.1).

#### 11. SEA-RAFT (2024)

SEA-RAFT makalesi bu dizinin kaynak notunda yoktur; aşağıda yalnız adı ve müfredattaki üç fikir yazılır, sayı ve ayrıntı verilmez.

![Türetme kartı: 11. SEA-RAFT (2024)](gorsel/k1-tur-11.png)

*Türetme kartı: SEA-RAFT (2024) (adımlar numaralı).*

#### 12. Stereoya uyarlama: RAFT-Stereo (2021) ve FoundationStereo (2025)

İki makale de kaynak notunda yoktur; yalnız geometrik bağ türetilir. Düzeltilmiş stereo çiftinde (Ders 4.4) eş aynı satırdadır: *f* = (−*d*, 0), *d* ≥ 0 disparite. Bu kısıt RAFT'a doğrudan girer:

![Türetme kartı: 12. Stereoya uyarlama: RAFT-Stereo (2021) ve FoundationStereo (2025)](gorsel/k1-tur-12.png)

*Türetme kartı: Stereoya uyarlama: RAFT-Stereo (2021) ve FoundationStereo (2025) (adımlar numaralı).*

RAFT-Stereo (2021) bu uyarlamanın adıdır; mimari ayrıntısı kaynak notunda yoktur, burada yalnız geometrik bağ türetildi. FoundationStereo (2025) müfredattaki stereo modelidir; makalesi indirilmedi, ayrıntı verilmez. Tek görüntüden derinlik başka bir problemdir: [Aşama 5, Ders 0038](../../asama-5/lessons/0038-tek-gozle-derinlik.html).

### Elle örnek: korelasyon, bakma, GRU, yukarı örnekleme, kayıp

Bütün sayılar kodun 1-5. bölümleriyle doğrulanır (çıktıda nokta, metinde virgül).

#### Adım 1: tek pikselin korelasyon haritası

1/8 ızgara 4 × 4, *D* = 2. I2 özniteliklerinin iki kanalı:

![Formül: A = \begin{pmatrix} 1 & 0 & 2 & 1 \\ 0 & 3 & 1 & 0 \\ 2 & 1 & 0 & 1 \\ 1 & 0 & 1 & 2 \end{pmatrix}, \qquad B = \begin{pmatrix} 0 & 1 & 0 & 1 \\ 1 & 0 & 2 & 1 \\ 0 & 2 & 1 & 0 \\ 1 & 1 & 0 & 0 \end{pmatrix}.](gorsel/k1-form-11.png)

I1'in *p* = (satır 1, sütun 1) pikselinin özniteliği *g*ₚ⁽¹⁾ = (1, 2). (1)'den `C_(p,kl) = 1·A_kl + 2·B_kl`. Satır satır: (1, 0, 2, 1) + (0, 2, 0, 2) = (1, 2, 2, 3); (0, 3, 1, 0) + (2, 0, 4, 2) = (2, 3, 5, 2); (2, 1, 0, 1) + (0, 4, 2, 0) = (2, 5, 2, 1); (1, 0, 1, 2) + (2, 2, 0, 0) = (3, 2, 1, 2):

![Formül: C^1_p = \begin{pmatrix} 1 & 2 & 2 & 3 \\ 2 & 3 & 5 & 2 \\ 2 & 5 & 2 & 1 \\ 3 & 2 & 1 & 2 \end{pmatrix}.](gorsel/k1-form-12.png)

En büyük değer 5: (satır 1, sütun 2) ve (satır 2, sütun 1). İki aday vardır; korelasyon tek başına karar vermez.

#### Adım 2: piramidin ikinci düzeyi

2 × 2 blokların ortalaması: sol üst (1 + 2 + 2 + 3)/4 = 2; sağ üst (2 + 3 + 5 + 2)/4 = 3; sol alt (2 + 5 + 3 + 2)/4 = 3; sağ alt (2 + 1 + 1 + 2)/4 = 1,5:

![Formül: C^2_p = \begin{pmatrix} 2 & 3 \\ 3 & 1{,}5 \end{pmatrix}.](gorsel/k1-form-13.png)

#### Adım 3: düzey 1'de bakma, r = 1

Mevcut akış *f* = (0,5; 1,0), piksel *x* = (1, 1) (sütun, satır): *x*′ = (1,5; 2,0). Izgara: *x* ∈ {0,5; 1,5; 2,5}, *y* ∈ {1, 2, 3}. *y* tam sayı: yalnız yatay ara değer, *a* = 0,5.

- *x* = 0,5: *y* = 1: `(C_(1,0) + C_(1,1))/2 = (2 + 3)/2 = 2,5`; *y* = 2: (2 + 5)/2 = 3,5; *y* = 3: (3 + 2)/2 = 2,5.
- *x* = 1,5: (3 + 5)/2 = 4; (5 + 2)/2 = 3,5; (2 + 1)/2 = 1,5.
- *x* = 2,5: (5 + 2)/2 = 3,5; (2 + 1)/2 = 1,5; (1 + 2)/2 = 1,5.

Torchvision sırası (dış *x*, iç *y*): (2,5; 3,5; 2,5; 4; 3,5; 1,5; 3,5; 1,5; 1,5). En büyük değer 4, *x*′ + (0, −1)'de: güncelleme işleci akışın *y* bileşenini azaltmayı "görür".

#### Adım 4: düzey 2'de bakma ve sıfır dolgu

*x*′/2 = (0,75; 1,0). Izgara *x* ∈ {−0,25; 0,75; 1,75}, *y* ∈ {0, 1, 2}. *C*ₚ² yalnız 2 × 2'dir; dışarısı 0.

- *x* = −0,25: komşular *x* = −1 (dışarıda, 0; ağırlık 0,25) ve *x* = 0 (ağırlık 0,75). *y* = 0: 0,75·2 = 1,5; *y* = 1: 0,75·3 = 2,25; *y* = 2: satır dışarıda, 0.
- *x* = 0,75: *y* = 0: 0,25·2 + 0,75·3 = 2,75; *y* = 1: 0,25·3 + 0,75·1,5 = 1,875; *y* = 2: 0.
- *x* = 1,75: *y* = 0: 0,25·3 = 0,75 (*x* = 2 dışarıda); *y* = 1: 0,25·1,5 = 0,375; *y* = 2: 0.

Toplam 18 kanal (2 düzey × 9). Torchvision `CorrBlock` aynı 18 sayıyı √2'ye bölünmüş verir (3. bölüm, ölçek).

#### Adım 5: tek adımlık skaler GRU

*h*ₜ₋₁ = 0,5, *x*ₜ = 1; 1 × 1 "evrişim" = iki katsayı, sapma 0: `W_z = (1; − 0,5)`, *W*ᵣ = (0,5; 1), *W*ₕ = (1; 2).

- (3): *z* = *σ*(1·0,5 − 0,5·1) = *σ*(0) = 0,5.
- (4): `r = σ(0,5·0,5 + 1·1) = σ(1,25) = 1/(1 + e^(−1,25)) = 1/(1 + 0,286505) = 0,777300`.
- (5): *rh*ₜ₋₁ = 0,388650; *h̃* = tanh(0,388650 + 2) = tanh(2,388650) = 0,983303.
- (6): *h*ₜ = 0,5·0,5 + 0,5·0,983303 = 0,25 + 0,491652 = 0,741652.

|*h*ₜ| ≤ 1: önermeyle uyumlu. *z* = 0,5 yüzünden durum adaya ancak yarı yarıya yaklaştı.

#### Adım 6: dışbükey yukarı örnekleme

3 × 3 kaba komşunun *x* akışı (1/8 ölçek) `[[1, 1, 2], [1, 2, 2], [2, 2, 3]]`, logitler `[[0, 0, 0], [0, 2, 1], [0, 1, 1]]`.

- Üsteller: *e*² = 7,389056, üç tane *e*¹ = 2,718282, beş tane *e*⁰ = 1. Payda 7,389056 + 8,154845 + 5 = 20,543901.
- Ağırlıklar: merkez 7,389056/20,543901 = 0,359672; *e*'liler 0,132316; 1'liler 0,048676.
- Σ *wf*: 1'li hücrelerden 0,048676 (1 + 1 + 2 + 1 + 2) = 0,340732; merkez 0,359672·2 = 0,719344; *e*'lilerden 0,132316 (2 + 2 + 3) = 0,926212. Toplam 1,986288.
- `f↑ = 8·1,986288 = 15,89` piksel. Komşuların aralığı [8, 24] piksel: önerme sağlanır.

#### Adım 7: dizi kaybı, T = 3

Tek piksel, `f_gt = (4, −2)`; tahminler *f*₁ = (1, 0), *f*₂ = (3, −1), *f*₃ = (4; − 2,5).

- `‖f_gt − f_1‖_1 = 3 + 2 = 5`, ağırlık 0,8² = 0,64: 3,2.
- `‖f_gt − f_2‖_1 = 1 + 1 = 2`, ağırlık 0,8: 1,6.
- `‖f_gt − f_3‖_1 = 0 + 0,5 = 0,5`, ağırlık 1: 0,5.
- *L* = 3,2 + 1,6 + 0,5 = 5,3. Son tahminin EPE'si √(0² + 0,5²) = 0,5; ilkinin √(9 + 4) = 3,605551.

İlk tahmin en büyük hatalıdır ama ağırlığı en küçüktür: kayba katkısı 3,2, yine de en büyük terimdir. Erken yinelemeler denetimsiz kalmaz.

![Tablo](gorsel/k1-tab-02.png)

Yukarı örneklemede son basamak farkı (…288 / …287) elle ara sonuçların 6 basamağa yuvarlanmasından gelir.

### Kod: NumPy korelasyon ve bakma, ConvGRU, yukarı örnekleme, `raft_small` ve Farnebäck

Dosya: `asama-4/kod/0029_raft_akis.py`. Ortam: `asama-4/.venv-gpu`; Python 3.12, PyTorch 2.15.0+cu132, torchvision 0.29.2, NumPy 2.5.4, OpenCV 5.1.0, Matplotlib. GPU: RTX 5070 Ti. Çalıştırma: `python araclar/gpu_calistir.py asama-4/.venv-gpu/Scripts/python.exe asama-4/kod/0029_raft_akis.py` (tek GPU süreci; kilit bekler). Ağırlık `Raft_Small_Weights.C_T_V1` torchvision ile iner. Veri: `asama-4/veri/tum/rgbd_dataset_freiburg1_xyz` (TUM fr1\_xyz: renk, derinlik, yer gerçeği yörüngesi). Bu derste kamera videosu yerine TUM kareleri kullanılır. Süreler bu makineye özgüdür; tepe GPU belleği 0,30 GB, toplam çalışma 21,8 s.

**Başlık ve sabitler.**

- `K_TUM`, `D_TUM`: TUM fr1 renk kamerasının iç parametreleri ve bozulma katsayıları (Ders 4.5 ve 4.6 ile aynı). `DERINLIK_OLCEK = 5000`: derinlik PNG değeri bölü 5000 = metre. `CIHAZ`: CUDA varsa `"cuda"`.
- `gecti(kosul)`: `GEÇTİ` ya da `KALDI` yazar. Her elle sayı ve her torchvision karşılaştırması bu ölçütle bitirilir.

**1-2. bölüm: korelasyon, piramit, bakma (NumPy).**

- `korelasyon_hacmi(g1, g2, olcekle)`: (1) numaralı denklem, `einsum("ijh,klh->ijkl")`. `olcekle=True` torchvision'daki 1/√*D* çarpanını ekler.
- `piramit(C, L)`: son iki boyutta 2 × 2 ortalama. Tek kalan satır ve sütun atılır (`avg_pool2d` gibi).
- `bilineer(harita, x, y)`: ikili doğrusal örnek; harita dışındaki komşu 0 (`grid_sample(align_corners=True, padding_mode="zeros")` ile aynı).
- `bak(duzeyler, i, j, x, y, r)`: her düzeyde koordinatı 2ᵏ'ye böler (*k* = 0, 1, …; metindeki *k* − 1 kayması), (2*r* + 1)² kare ızgarada örnekler. Dış döngü *x*, iç döngü *y*.
- `bolum_1_2`: elle örnek (4 × 4, *D* = 2, *r* = 1, 2 düzey) ve torchvision `CorrBlock` ile karşılaştırma; 16 × 16, *D* = 8, *L* = 4, *r* = 3 rastgele durumda NumPy ile torchvision farkı; havuzlamanın doğrusallığı (⟨*g*₁, havuz(*g*₂)⟩ ile havuz(*C*)); 1/8 ızgarada bellek hesabı (TUM, Sintel, 1080p).

**3. bölüm: ConvGRU.** `sigmoid`, `conv2d_np`, `convgru_np`: (3)-(6) denklemlerinin NumPy yazımı. `bolum_3` skaler elle örneği, NumPy ile torchvision `ConvGRU` farkını ve 100 adımda max |*h*| ≤ 1 önermesini sınar.

**4. bölüm: yukarı örnekleme.** `disbukey_np(akis, maske, s)`: softmax ağırlıkları ve 3 × 3 komşu toplamı; akışı *s* ile çarpar. `bolum_4`: elle örnek, torchvision `upsample_flow` ile fark, çıktının komşu aralığında kalması ve hareket sınırında ikili doğrusal ile "kâhin" maskeli dışbükey birleşimin karşılaştırması (kâhin maske: her ince pikselin ağırlığı doğru taraftaki komşuya verilir; öğrenilmiş maskenin üst sınırıdır).

**5. bölüm: kayıp.** `dizi_kaybi(tahminler, gt, gamma)`: (7) numaralı kayıp, tek piksel için. `bolum_5` elle örneği ve *T* = 12 ağırlıklarını yazar.

**6-9. bölüm: `raft_small` ve TUM.**

- `tum_listeleri`, `quat_R`, `poz`: TUM listelerini okur; yer gerçeği dörtlüsünden dönme matrisi; zaman damgasında iki yer gerçeği satırı arasında doğrusal ara değer (kamera → dünya).
- `geometrik_akis(rgb, der, gt, iA, iB)`: A karesinin derinliğinden her pikseli kamera çerçevesinde 3B noktaya taşır (`undistortPoints`); dünya çerçevesine alır; A ve B pozlarıyla iki karede yeniden izdüşürür (`projectPoints`). Fark gerçek akıştır. B'nin derinlik karesinde noktanın önünde (%5'ten fazla yakın) başka yüzey varsa nokta *örtülü* sayılır. Seyrek ve yaklaşıktır: derinlik gürültüsü ve boşluklar vardır.
- `ornekle(akis, p)`: yoğun akıştan ikili doğrusal örnek (NumPy; `cv2.remap` 32 767'den çok noktayı kabul etmez, bu yüzden elle yazıldı). `epe`: `‖f − f_gt‖_2`. `farneback`: Ders 4.5 ayarı (4 düzey, pencere 15, 3 yineleme).
- `tensore`: BGR → RGB, [0, 1] → [−1, 1] (torchvision `OpticalFlow` dönüşümü). `raft_akis(model, a, b, T, hepsi)`: `num_flow_updates=T`; `hepsi=True` bütün ara tahminleri döndürür.
- `olc(fn, isinma, tekrar, cuda)`: ısınma + tekrar + medyan ms; GPU'da her tekrardan sonra `torch.cuda.synchronize()`.
- `bolum_6`: parametre sayısı, ağırlık üst verisi, yapı (düzey, yarıçap, GRU boyutu, maske var mı); TUM 200. ve 210. karelerde gerçek öznitelikler (`feature_encoder`) ile `CorrBlock` piramidi: GPU'daki gerçek bayt sayısı ve bir pikselin korelasyon haritası (`0029_korelasyon.png`).
- `bolum_7`: kare 100, 300, 500 başlangıçlı çiftler; aralık 1, 4, 8, 16 kare. Örtülü olmayan noktalarda ortalama EPE, ortanca, >3 piksel oranı; örtülü noktalarda ayrı EPE; dokusuz bölge (`dokusuz_maske`: yumuşatılmış Sobel gradyanı < 10) ve dokulu bölge karşılaştırması; görsel (`0029_akis_karsilastirma.png`).
- `bolum_8`: TUM 300. kare, `warpAffine` ile bilinen öteleme (2-64 piksel) ve 2° dönme; gerçek akış kapalı biçimde bilinir; RAFT ve Farnebäck EPE.
- `bolum_9`: *T* = 1, …, 32 için EPE (TUM 8 kare aralık ve sentetik 48 piksel), güncelleme büyüklüğü `mean ‖Δf_T‖`, *T* ∈ {1, 2, 4, 8, 12, 20, 32} için GPU ms; Farnebäck CPU ms; `raft_small` CPU ms (`0029_yineleme.png`).

```
"""Ders 0029 — RAFT: öğrenilmiş optik akış.

Bölümler:
  1. Elle örnek: 4 x 4 korelasyon hacmi, 2 düzeyli piramit, r = 1 bakma (NumPy)
  2. NumPy korelasyon + piramit + bakma, torchvision CorrBlock ile karşılaştırma;
     havuzlamanın doğrusallığı (öznitelik havuzlama = korelasyon havuzlama); bellek hesabı
  3. ConvGRU: elle skaler örnek; NumPy ConvGRU ile torchvision ConvGRU karşılaştırması
  4. Dışbükey yukarı örnekleme: elle örnek; NumPy ile torchvision upsample_flow;
     hareket sınırında ikili doğrusal ile dışbükey birleşim
  5. Üstel ağırlıklı dizi kaybı: elle örnek ve ağırlıklar
  6. raft_small: parametre sayısı, ağırlık bilgisi, gerçek özniteliklerle korelasyon haritası
  7. TUM fr1_xyz: derinlik + yer gerçeği pozundan geometrik akış; RAFT ve Farnebäck EPE
     (kare aralığı taraması, dokusuz bölge, örtülme)
  8. Bilinen öteleme + dönme ile sentetik çift: büyük harekette RAFT ve Farnebäck
  9. Yineleme sayısı: EPE, ms ve güncelleme büyüklüğü; Farnebäck ms; CPU ms

Bu derste kamera videosu yerine TUM RGB-D fr1_xyz kareleri kullanılır.
GPU betiği: araclar/gpu_calistir.py ile çalıştırılır. Süreler bu makineye özgüdür.
"""
import math
import sys
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from torchvision.models.optical_flow import Raft_Small_Weights, raft_small
from torchvision.models.optical_flow.raft import ConvGRU, CorrBlock
from torchvision.models.optical_flow._utils import upsample_flow
from torchvision.utils import flow_to_image

KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
CIKTI.mkdir(exist_ok=True)
TUM = KOK.parent / "veri" / "tum" / "rgbd_dataset_freiburg1_xyz"
TUM_ADRES = "https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download (fr1/xyz)"

np.set_printoptions(precision=6, suppress=True, linewidth=110)
torch.manual_seed(0)
RNG = np.random.default_rng(0)
cv2.setRNGSeed(0)
CIHAZ = "cuda" if torch.cuda.is_available() else "cpu"

K_TUM = np.array([[517.3, 0, 318.6], [0, 516.5, 255.3], [0, 0, 1]])
D_TUM = np.array([0.2624, -0.9531, -0.0054, 0.0026, 1.1633])
DERINLIK_OLCEK = 5000.0                    # TUM: 16 bit değer / 5000 = metre


def gecti(kosul):
    return "GEÇTİ" if kosul else "KALDI"


# ---------------------------------------------------------------------------
# 1-2. Korelasyon hacmi, piramit ve bakma (NumPy)
# ---------------------------------------------------------------------------
def korelasyon_hacmi(g1, g2, olcekle=False):
    """RAFT (1): C[i,j,k,l] = sum_h g1[i,j,h] g2[k,l,h]. g: (H, W, D)."""
    C = np.einsum("ijh,klh->ijkl", g1, g2)
    if olcekle:                            # torchvision / resmî kod: 1/sqrt(D)
        C = C / math.sqrt(g1.shape[2])
    return C


def piramit(C, L):
    """Son iki boyutu 2 x 2 ortalama havuzla; L düzey (C^1 = C)."""
    duzeyler = [C]
    for _ in range(L - 1):
        H, W, h, w = C.shape
        h2, w2 = h // 2, w // 2            # avg_pool2d gibi: tek kalan satır/sütun atılır
        C = C[:, :, :2 * h2, :2 * w2].reshape(H, W, h2, 2, w2, 2).mean(axis=(3, 5))
        duzeyler.append(C)
    return duzeyler


def bilineer(harita, x, y):
    """grid_sample(align_corners=True, padding='zeros') ile aynı: dışarıdaki komşu 0."""
    h, w = harita.shape
    x0, y0 = math.floor(x), math.floor(y)
    ax, ay = x - x0, y - y0
    toplam = 0.0
    for yy, wy in ((y0, 1 - ay), (y0 + 1, ay)):
        for xx, wx in ((x0, 1 - ax), (x0 + 1, ax)):
            if 0 <= xx < w and 0 <= yy < h:
                toplam += wy * wx * harita[yy, xx]
    return toplam


def bak(duzeyler, i, j, x, y, r):
    """Piksel (i, j) için x' = (x, y) çevresinde (2r+1)^2'lik kare ızgara, her düzeyde.
    Sıra torchvision ile aynı: dış döngü x kayması, iç döngü y kayması."""
    cikti = []
    for k, Ck in enumerate(duzeyler):
        cx, cy = x / 2 ** k, y / 2 ** k   # düzey k'da koordinat 2^k'ya bölünür
        for dx in range(-r, r + 1):
            for dy in range(-r, r + 1):
                cikti.append(bilineer(Ck[i, j], cx + dx, cy + dy))
    return np.array(cikti)


def bolum_1_2():
    print("=== 1. Elle örnek: 4 x 4 korelasyon, 2 düzey, r = 1 ===")
    A = np.array([[1, 0, 2, 1], [0, 3, 1, 0], [2, 1, 0, 1], [1, 0, 1, 2]], float)
    B = np.array([[0, 1, 0, 1], [1, 0, 2, 1], [0, 2, 1, 0], [1, 1, 0, 0]], float)
    g2 = np.stack([A, B], axis=2)                       # (4, 4, 2): I2 öznitelikleri
    g1 = RNG.normal(size=(4, 4, 2))                     # I1 öznitelikleri (rastgele)
    g1[1, 1] = (1.0, 2.0)                               # incelenen piksel p = (satır 1, sütun 1)
    C = korelasyon_hacmi(g1, g2)
    print("g1(p) = (1, 2);  C[p] = A + 2B =\n", C[1, 1])
    duz = piramit(C, 2)
    print("C^2[p] (2 x 2 ortalama) =\n", duz[1][1, 1])
    x, y = 1.0 + 0.5, 1.0 + 1.0                         # akış f = (0.5, 1.0) -> x' = (1.5, 2.0)
    deger = bak(duz, 1, 1, x, y, 1)
    print(f"x' = ({x}, {y}); düzey 1 örnek noktaları x in {{0.5, 1.5, 2.5}}, y in {{1, 2, 3}}")
    print("düzey 1 bakma (dış x, iç y) =", deger[:9])
    print(f"düzey 2: x'/2 = ({x / 2}, {y / 2}); bakma =", deger[9:])
    # torchvision CorrBlock ile aynı mı? (resmî kod 1/sqrt(D) ile ölçekler)
    cb = CorrBlock(num_levels=2, radius=1)
    t1 = torch.from_numpy(g1).permute(2, 0, 1)[None].float()
    t2 = torch.from_numpy(g2).permute(2, 0, 1)[None].float()
    cb.build_pyramid(t1, t2)
    koord = torch.stack(torch.meshgrid(torch.arange(4.), torch.arange(4.), indexing="ij")[::-1])[None]
    koord[0, 0, 1, 1] += 0.5
    koord[0, 1, 1, 1] += 1.0
    tv = cb.index_pyramid(koord)[0, :, 1, 1].numpy()
    fark = np.abs(tv - deger / math.sqrt(2)).max()
    print(f"torchvision CorrBlock (x sqrt(D)) = {tv * math.sqrt(2)}")
    print(f"NumPy / sqrt(D) ile fark {fark:.2e} (eşik 1e-6): {gecti(fark < 1e-6)}")

    print("\n=== 2. Rastgele 16 x 16, D = 8, L = 4, r = 3: NumPy ile CorrBlock ===")
    H = W = 16
    D = 8
    g1 = RNG.normal(size=(H, W, D)).astype(np.float32)
    g2 = RNG.normal(size=(H, W, D)).astype(np.float32)
    akis = RNG.uniform(-5, 5, size=(H, W, 2)).astype(np.float32)
    C = korelasyon_hacmi(g1.astype(float), g2.astype(float), olcekle=True)
    duz = piramit(C, 4)
    print("düzey boyutları (son iki boyut):", [d.shape[2:] for d in duz])
    np_ozn = np.zeros((4 * 49, H, W))
    for i in range(H):
        for j in range(W):
            np_ozn[:, i, j] = bak(duz, i, j, j + akis[i, j, 0], i + akis[i, j, 1], 3)
    cb = CorrBlock(num_levels=4, radius=3)
    cb.build_pyramid(torch.from_numpy(g1).permute(2, 0, 1)[None], torch.from_numpy(g2).permute(2, 0, 1)[None])
    koord = torch.stack(torch.meshgrid(torch.arange(float(H)), torch.arange(float(W)), indexing="ij")[::-1])[None]
    koord = koord + torch.from_numpy(akis).permute(2, 0, 1)[None]
    tv = cb.index_pyramid(koord)[0].numpy()
    fark = np.abs(tv - np_ozn).max()
    print(f"bakma çıktısı {tv.shape} = L (2r+1)^2 = 4 x 49 = {4 * 49} kanal")
    print(f"NumPy ile torchvision en büyük fark {fark:.2e} (eşik 1e-4): {gecti(fark < 1e-4)}")
    # Doğrusallık: düzey m korelasyonu = g1 ile 2^m x 2^m havuzlanmış g2'nin iç çarpımı
    m = 2
    g2_havuz = g2.reshape(H // 4, 4, W // 4, 4, D).mean(axis=(1, 3))
    C_m = korelasyon_hacmi(g1.astype(float), g2_havuz.astype(float), olcekle=True)
    fark = np.abs(C_m - duz[m]).max()
    print(f"düzey {m + 1}: <g1, havuz(g2)> ile havuz(C) farkı {fark:.2e} (eşik 1e-6): {gecti(fark < 1e-6)}")

    print("\n-- bellek: float32, 1/8 çözünürlük, 4 düzeyli piramit")
    for ad, (h, w) in (("TUM 480 x 640", (480, 640)), ("Sintel 436 x 1024 (440 x 1024'e dolgu)", (440, 1024)),
                       ("1080p 1088 x 1920", (1088, 1920))):
        hh, ww = h // 8, w // 8
        N = hh * ww
        pir = sum((hh // 2 ** k) * (ww // 2 ** k) for k in range(4))
        print(f"   {ad:40s}: N = {N:6d} piksel, C^1 = {N * N * 4 / 1e6:8.1f} MB, piramit = {N * pir * 4 / 1e6:8.1f} MB"
              f" (oran {pir / N:.3f})")


# ---------------------------------------------------------------------------
# 3. ConvGRU
# ---------------------------------------------------------------------------
def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def conv2d_np(x, w, b):
    """x: (Cin, H, W), w: (Cout, Cin, k, k), sıfır dolgu, adım 1 (çapraz ilinti, PyTorch gibi)."""
    cout, cin, k, _ = w.shape
    p = k // 2
    xp = np.pad(x, ((0, 0), (p, p), (p, p)))
    H, W = x.shape[1:]
    y = np.zeros((cout, H, W))
    for a in range(k):
        for c in range(k):
            y += np.einsum("oi,ihw->ohw", w[:, :, a, c], xp[:, a:a + H, c:c + W])
    return y + b[:, None, None]


def convgru_np(h, x, Wz, bz, Wr, br, Wq, bq):
    """RAFT (3)-(6)."""
    hx = np.concatenate([h, x], axis=0)
    z = sigmoid(conv2d_np(hx, Wz, bz))                                  # (3) güncelleme kapısı
    r = sigmoid(conv2d_np(hx, Wr, br))                                  # (4) sıfırlama kapısı
    q = np.tanh(conv2d_np(np.concatenate([r * h, x], axis=0), Wq, bq))  # (5) aday durum
    return (1 - z) * h + z * q, z, r, q                                 # (6)


def bolum_3():
    print("\n=== 3. ConvGRU ===")
    h0, x0 = 0.5, 1.0
    wz, wr, wq = (1.0, -0.5), (0.5, 1.0), (1.0, 2.0)                    # (h katsayısı, x katsayısı), sapma 0
    z = sigmoid(wz[0] * h0 + wz[1] * x0)
    r = sigmoid(wr[0] * h0 + wr[1] * x0)
    q = math.tanh(wq[0] * r * h0 + wq[1] * x0)
    h1 = (1 - z) * h0 + z * q
    print(f"skaler: z = {z:.6f}, r = {r:.6f}, r h = {r * h0:.6f}, q = {q:.6f}, h_t = {h1:.6f}")
    # NumPy ile torchvision ConvGRU (3 x 3, gizli 4, girdi 3)
    gru = ConvGRU(input_size=3, hidden_size=4, kernel_size=3, padding=1).double()
    h = torch.randn(1, 4, 6, 7, dtype=torch.float64)
    x = torch.randn(1, 3, 6, 7, dtype=torch.float64)
    with torch.no_grad():
        tv = gru(h, x)[0].numpy()
    p = {n: v.detach().numpy() for n, v in gru.named_parameters()}
    np_h, *_ = convgru_np(h[0].numpy(), x[0].numpy(), p["convz.weight"], p["convz.bias"],
                          p["convr.weight"], p["convr.bias"], p["convq.weight"], p["convq.bias"])
    fark = np.abs(np_h - tv).max()
    print(f"NumPy (3)-(6) ile torchvision ConvGRU farkı {fark:.2e} (eşik 1e-10): {gecti(fark < 1e-10)}")
    # Sınırlılık: |h_{t-1}| <= 1 ise |h_t| <= 1 (dışbükey birleşim)
    hh = torch.tanh(torch.randn(1, 4, 6, 7, dtype=torch.float64))
    with torch.no_grad():
        for _ in range(100):
            hh = gru(hh, 10 * torch.randn(1, 3, 6, 7, dtype=torch.float64))
    print(f"100 adım, büyük rastgele girdi: max |h| = {hh.abs().max().item():.6f} (<= 1): "
          f"{gecti(hh.abs().max().item() <= 1)}")


# ---------------------------------------------------------------------------
# 4. Dışbükey yukarı örnekleme
# ---------------------------------------------------------------------------
def disbukey_np(akis, maske, s=8):
    """akis: (2, h, w) 1/8 ölçekte; maske: (9, s, s, h, w) logit. Çıktı (2, s h, s w)."""
    _, h, w = akis.shape
    a = np.exp(maske - maske.max(axis=0, keepdims=True))
    a = a / a.sum(axis=0, keepdims=True)                 # 9 komşu üstünde softmax
    fp = np.pad(s * akis, ((0, 0), (1, 1), (1, 1)))     # akış s ile çarpılır (piksel birimi)
    cikti = np.zeros((2, s * h, s * w))
    for i in range(h):
        for j in range(w):
            komsu = fp[:, i:i + 3, j:j + 3].reshape(2, 9)  # 3 x 3 komşu, satır sırası
            for a_ in range(s):
                for b_ in range(s):
                    cikti[:, s * i + a_, s * j + b_] = komsu @ a[:, a_, b_, i, j]
    return cikti


def bolum_4():
    print("\n=== 4. Dışbükey yukarı örnekleme ===")
    komsu = np.array([[1, 1, 2], [1, 2, 2], [2, 2, 3]], float)        # x akışı, 1/8 ölçek
    logit = np.array([[0, 0, 0], [0, 2, 1], [0, 1, 1]], float)
    a = np.exp(logit) / np.exp(logit).sum()
    print("ağırlıklar (softmax) =\n", a)
    print(f"toplam = {a.sum():.6f}; sum a f = {(a * komsu).sum():.6f}; x 8 = {8 * (a * komsu).sum():.6f} piksel")
    # NumPy ile torchvision upsample_flow
    h, w = 3, 4
    akis = RNG.normal(size=(2, h, w))
    maske = RNG.normal(size=(9, 8, 8, h, w)) * 2
    np_up = disbukey_np(akis, maske)
    tv_up = upsample_flow(torch.from_numpy(akis)[None], torch.from_numpy(maske.reshape(1, 9 * 64, h, w)))[0].numpy()
    fark = np.abs(np_up - tv_up).max()
    print(f"NumPy ile torchvision upsample_flow farkı {fark:.2e} (eşik 1e-10): {gecti(fark < 1e-10)}")
    # Dışbükeylik: çıktı 3 x 3 komşuluğun en küçüğü ile en büyüğü arasında
    fp = np.pad(8 * akis, ((0, 0), (1, 1), (1, 1)), mode="edge")
    ihlal = 0
    for i in range(h):
        for j in range(w):
            blok = np_up[:, 8 * i:8 * i + 8, 8 * j:8 * j + 8]
            km = 8 * akis[:, max(i - 1, 0):i + 2, max(j - 1, 0):j + 2]
            alt = np.minimum(km.min(axis=(1, 2)), 0)[:, None, None]       # sınırda dolgu 0
            ust = np.maximum(km.max(axis=(1, 2)), 0)[:, None, None]
            ihlal += int(((blok < alt - 1e-9) | (blok > ust + 1e-9)).sum())
    print(f"komşuluk aralığı dışına çıkan değer sayısı: {ihlal} (= 0): {gecti(ihlal == 0)}")
    # Hareket sınırı: ince çözünürlükte sol yarı 0, sağ yarı 10 piksel; sınır 1/8 hücrenin ortasından geçer
    h, w = 6, 6
    sinir = 8 * 3 + 4                                     # ince sütun 28: 3. kaba hücrenin ortası
    gercek = np.zeros((2, 8 * h, 8 * w))
    gercek[0, :, sinir:] = 10.0
    kaba = gercek[:, 4::8, 4::8] / 8                      # hücre merkezinden örnekle, 1/8 birim
    bil = 8 * F.interpolate(torch.from_numpy(kaba)[None], size=(8 * h, 8 * w), mode="bilinear",
                            align_corners=True)[0].numpy()
    maske = np.full((9, 8, 8, h, w), -30.0)              # kâhin maske: doğru taraftaki komşu
    for i in range(h):
        for j in range(w):
            for a_ in range(8):
                for b_ in range(8):
                    ic = 8 * j + b_                         # ince sütun
                    hedef = 10.0 if ic >= sinir else 0.0
                    for n, (di, dj) in enumerate([(u, v) for u in (-1, 0, 1) for v in (-1, 0, 1)]):
                        ii, jj = i + di, j + dj
                        if 0 <= ii < h and 0 <= jj < w and abs(8 * kaba[0, ii, jj] - hedef) < 1e-9:
                            maske[n, a_, b_, i, j] = 0.0
    dis = disbukey_np(kaba, maske)
    hata_b = np.abs(bil[0] - gercek[0])
    hata_d = np.abs(dis[0] - gercek[0])
    print(f"sınırda (sol 0, sağ 10 px): > 1 px hatalı piksel  ikili doğrusal {int((hata_b > 1).sum())}"
          f"  dışbükey (kâhin maske) {int((hata_d > 1).sum())}  (toplam {hata_b.size})")
    print(f"ortalama mutlak hata: ikili doğrusal {hata_b.mean():.4f}, dışbükey {hata_d.mean():.2e}")
    print(f"dışbükey birleşim sınırı ikili doğrusaldan keskin çiziyor mu: {gecti(hata_d.mean() < 0.1 * hata_b.mean())}")


# ---------------------------------------------------------------------------
# 5. Dizi kaybı
# ---------------------------------------------------------------------------
def dizi_kaybi(tahminler, gt, gamma=0.8):
    """RAFT (7): sum_i gamma^(T-i) ||f_gt - f_i||_1 (burada tek piksel)."""
    T = len(tahminler)
    return sum(gamma ** (T - i) * np.abs(gt - f).sum() for i, f in enumerate(tahminler, start=1))


def bolum_5():
    print("\n=== 5. Üstel ağırlıklı dizi kaybı ===")
    gt = np.array([4.0, -2.0])
    tahmin = [np.array([1.0, 0.0]), np.array([3.0, -1.0]), np.array([4.0, -2.5])]
    for i, f in enumerate(tahmin, 1):
        print(f"   i = {i}: ağırlık 0.8^{3 - i} = {0.8 ** (3 - i):.2f}, ||f_gt - f_i||_1 = {np.abs(gt - f).sum():.1f},"
              f" EPE = {np.linalg.norm(gt - f):.6f}")
    kayip = dizi_kaybi(tahmin, gt)
    print(f"kayıp = {kayip:.6f} (elle 5.3): {gecti(abs(kayip - 5.3) < 1e-12)}")
    agirlik = 0.8 ** (12 - np.arange(1, 13))
    print(f"T = 12 ağırlıklar: {np.round(agirlik, 4)}; toplam {agirlik.sum():.6f} = (1 - 0.8^12)/0.2 = "
          f"{(1 - 0.8 ** 12) / 0.2:.6f}; son yinelemenin payı {agirlik[-1] / agirlik.sum():.4f}")


# ---------------------------------------------------------------------------
# 6-9. raft_small ve TUM
# ---------------------------------------------------------------------------
def tum_listeleri():
    def oku(ad):
        return [s.split() for s in (TUM / ad).read_text().splitlines() if not s.startswith("#")]
    rgb = oku("rgb.txt")
    der = oku("depth.txt")
    gt = np.array([[float(v) for v in s] for s in oku("groundtruth.txt")])
    return rgb, der, gt


def quat_R(qx, qy, qz, qw):
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)]])


def poz(gt, ts):
    """Zaman damgasında kamera -> dünya (R, t); iki yer gerçeği satırı arasında doğrusal ara değer."""
    k = int(np.searchsorted(gt[:, 0], ts))
    a, b = gt[k - 1], gt[k]
    s = (ts - a[0]) / (b[0] - a[0])
    t = (1 - s) * a[1:4] + s * b[1:4]
    q = (1 - s) * a[4:8] + s * b[4:8]                    # kısa aralık: doğrusal + normalleştirme
    q = q / np.linalg.norm(q)
    return quat_R(*q), t


def geometrik_akis(rgb, der, gt, iA, iB):
    """Derinlik (A) + iki poz -> seyrek gerçek akış. Dönüş: pA (n, 2), akış (n, 2), örtülü (n,)."""
    tA, tB = float(rgb[iA][0]), float(rgb[iB][0])
    dts = np.array([float(s[0]) for s in der])
    jA = int(np.argmin(np.abs(dts - tA)))
    jB = int(np.argmin(np.abs(dts - tB)))
    zA = cv2.imread(str(TUM / der[jA][1]), cv2.IMREAD_UNCHANGED).astype(float) / DERINLIK_OLCEK
    zB = cv2.imread(str(TUM / der[jB][1]), cv2.IMREAD_UNCHANGED).astype(float) / DERINLIK_OLCEK
    v, u = np.nonzero(zA > 0)
    z = zA[v, u]
    piks = np.stack([u, v], axis=1).astype(np.float64)
    nrm = cv2.undistortPoints(piks[:, None], K_TUM, D_TUM)[:, 0]          # bozulmasız normalleştirilmiş
    X = np.concatenate([nrm * z[:, None], z[:, None]], axis=1)          # derinlik anındaki kamera
    R_d, t_d = poz(gt, float(der[jA][0]))
    Xw = X @ R_d.T + t_d                                                 # dünya
    def izdus(ts):
        R, t = poz(gt, ts)
        Xc = (Xw - t) @ R                                                # R^T (Xw - t)
        p = cv2.projectPoints(Xc.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K_TUM, D_TUM)[0][:, 0]
        return p, Xc[:, 2]
    pA, _ = izdus(tA)
    pB, zBtah = izdus(tB)
    H, W = zA.shape
    ic = (pA[:, 0] >= 0) & (pA[:, 0] <= W - 1) & (pA[:, 1] >= 0) & (pA[:, 1] <= H - 1) & \
         (pB[:, 0] >= 0) & (pB[:, 0] <= W - 1) & (pB[:, 1] >= 0) & (pB[:, 1] <= H - 1)
    pA, pB, zBtah = pA[ic], pB[ic], zBtah[ic]
    zBol = zB[np.round(pB[:, 1]).astype(int), np.round(pB[:, 0]).astype(int)]
    gecerli = zBol > 0
    ortulu = gecerli & (zBol < zBtah * 0.95)                             # önünde başka yüzey var
    gorunur = gecerli & ~ortulu
    zaman = (abs(tA - float(der[jA][0])), abs(tB - float(der[jB][0])))
    return pA[gecerli], (pB - pA)[gecerli], ortulu[gecerli], gorunur.sum(), zaman


def ornekle(akis, p):
    """Yoğun akıştan (H, W, 2) p (n, 2) noktalarında ikili doğrusal örnek (NumPy)."""
    H, W = akis.shape[:2]
    x = np.clip(p[:, 0], 0, W - 1 - 1e-9)
    y = np.clip(p[:, 1], 0, H - 1 - 1e-9)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    return ((1 - fy) * ((1 - fx) * akis[y0, x0] + fx * akis[y0, x0 + 1])
            + fy * ((1 - fx) * akis[y0 + 1, x0] + fx * akis[y0 + 1, x0 + 1]))


def epe(tah, gercek):
    return np.linalg.norm(tah - gercek, axis=1)


def farneback(a_bgr, b_bgr):
    ga = cv2.cvtColor(a_bgr, cv2.COLOR_BGR2GRAY)
    gb = cv2.cvtColor(b_bgr, cv2.COLOR_BGR2GRAY)
    return cv2.calcOpticalFlowFarneback(ga, gb, None, 0.5, 4, 15, 3, 5, 1.1, 0)   # Ders 21 ayarı


def tensore(bgr, cihaz):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    t = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
    return ((t - 0.5) / 0.5)[None].to(cihaz)              # [0, 1] -> [-1, 1] (OpticalFlow dönüşümü)


@torch.no_grad()
def raft_akis(model, a_bgr, b_bgr, T=12, hepsi=False):
    cihaz = next(model.parameters()).device
    tah = model(tensore(a_bgr, cihaz), tensore(b_bgr, cihaz), num_flow_updates=T)
    if hepsi:
        return [f[0].permute(1, 2, 0).float().cpu().numpy() for f in tah]
    return tah[-1][0].permute(1, 2, 0).float().cpu().numpy()


def olc(fn, isinma=5, tekrar=20, cuda=True):
    for _ in range(isinma):
        fn()
    if cuda:
        torch.cuda.synchronize()
    sureler = []
    for _ in range(tekrar):
        t0 = time.perf_counter()
        fn()
        if cuda:
            torch.cuda.synchronize()
        sureler.append((time.perf_counter() - t0) * 1000)
    return float(np.median(sureler))


def bolum_6(model, rgb, der, gt):
    print("\n=== 6. raft_small: yapı ve gerçek özniteliklerle korelasyon ===")
    n_par = sum(p.numel() for p in model.parameters())
    print(f"parametre sayısı: {n_par:,} (RAFT §4.4 / Şekil 7: RAFT-S 1.0M)")
    for w in (Raft_Small_Weights.C_T_V1, Raft_Small_Weights.C_T_V2):
        print(f"   {w.name}: Sintel-train EPE clean {w.meta['_metrics']['Sintel-Train-Cleanpass']['epe']},"
              f" final {w.meta['_metrics']['Sintel-Train-Finalpass']['epe']}; KITTI-train F1-epe"
              f" {w.meta['_metrics']['Kitti-Train']['per_image_epe']}, F1-all {w.meta['_metrics']['Kitti-Train']['fl_all']}")
    cb = model.corr_block
    gru = model.update_block.recurrent_block
    print(f"korelasyon: L = {cb.num_levels} düzey, r = {cb.radius}, bakma kanalı {cb.out_channels} = 4 x (2 x 3 + 1)^2")
    print(f"ConvGRU gizli boyut {gru.hidden_size}, çekirdek {tuple(gru.convgru1.convz.kernel_size)};"
          f" yukarı örnekleme maskesi: {'var' if model.mask_predictor is not None else 'yok (ikili doğrusal)'}")
    iA, iB = 200, 210
    a = cv2.imread(str(TUM / rgb[iA][1]))
    b = cv2.imread(str(TUM / rgb[iB][1]))
    cihaz = next(model.parameters()).device
    with torch.no_grad():
        f = model.feature_encoder(torch.cat([tensore(a, cihaz), tensore(b, cihaz)], 0)).float()
    D = f.shape[1]
    print(f"öznitelik haritası: {tuple(f.shape[1:])} (D = {D}, 480/8 = 60, 640/8 = 80)")
    if CIHAZ == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        once = torch.cuda.memory_allocated()
        cb2 = CorrBlock(num_levels=4, radius=3)
        cb2.build_pyramid(f[:1], f[1:])
        torch.cuda.synchronize()
        olcum = sum(c.numel() * c.element_size() for c in cb2.corr_pyramid)
        print(f"korelasyon piramidi GPU'da: tensör boyutu {olcum / 1e6:.1f} MB "
              f"(beklenen 4800 x 6370 x 4 B = {4800 * 6370 * 4 / 1e6:.1f} MB); "
              f"tepe artış {(torch.cuda.max_memory_allocated() - once) / 1e6:.1f} MB")
        del cb2
    # Bir pikselin korelasyon haritası (gerçek öznitelik)
    pA, akis_gt, _, _, _ = geometrik_akis(rgb, der, gt, iA, iB)
    hedef = np.array([320.0, 240.0])
    k = int(np.argmin(np.linalg.norm(pA - hedef, axis=1)))
    p, fg = pA[k], akis_gt[k]
    i8, j8 = int(round(p[1] / 8)), int(round(p[0] / 8))
    g1 = f[0, :, i8, j8]
    C = torch.einsum("c,chw->hw", g1, f[1]) / math.sqrt(D)
    C = C.cpu().numpy()
    am = np.unravel_index(np.argmax(C), C.shape)
    print(f"piksel (x, y) = ({p[0]:.1f}, {p[1]:.1f}) -> 1/8 ızgara (satır {i8}, sütun {j8}); "
          f"gerçek eş /8 = ({(p[0] + fg[0]) / 8:.2f}, {(p[1] + fg[1]) / 8:.2f})")
    print(f"C^1 en büyüğü (sütun, satır) = ({am[1]}, {am[0]}); değer {C.max():.3f}, ortanca {np.median(C):.3f}")
    yakin = abs(am[1] - (p[0] + fg[0]) / 8) <= 1.5 and abs(am[0] - (p[1] + fg[1]) / 8) <= 1.5
    print(f"tepe gerçek eşin 1.5 hücre içinde mi: {gecti(yakin)}")
    duz = [C]
    for _ in range(3):
        c = duz[-1]
        h2, w2 = c.shape[0] // 2, c.shape[1] // 2
        duz.append(c[:2 * h2, :2 * w2].reshape(h2, 2, w2, 2).mean(axis=(1, 3)))
    fig, eks = plt.subplots(1, 5, figsize=(17, 3.4))
    eks[0].imshow(cv2.cvtColor(a, cv2.COLOR_BGR2RGB))
    eks[0].plot(p[0], p[1], "r+", ms=14, mew=2)
    eks[0].set_title(f"I1, piksel ({p[0]:.0f}, {p[1]:.0f})")
    xe, ye = (p[0] + fg[0]) / 8, (p[1] + fg[1]) / 8
    for kk in range(4):
        e = eks[kk + 1]
        e.imshow(duz[kk], cmap="viridis")
        cx, cy = xe / 2 ** kk, ye / 2 ** kk
        e.add_patch(plt.Rectangle((cx - 3 - 0.5, cy - 3 - 0.5), 7, 7, fill=False, ec="r", lw=1.5))
        e.plot(cx, cy, "r.", ms=6)
        e.set_title(f"C^{kk + 1}: {duz[kk].shape[1]} x {duz[kk].shape[0]}, r = 3")
    for e in eks:
        e.set_xticks([])
        e.set_yticks([])
    fig.suptitle("raft_small öznitelikleriyle tek pikselin korelasyon piramidi (TUM kare 200 -> 210); "
                 "kırmızı kare: gerçek eş çevresinde 7 x 7 bakma penceresi")
    fig.tight_layout()
    fig.savefig(CIKTI / "0029_korelasyon.png", dpi=110)
    plt.close(fig)


def dokusuz_maske(bgr):
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    m = cv2.GaussianBlur(np.sqrt(gx ** 2 + gy ** 2), (0, 0), 3)
    return m < 10.0                                       # yumuşatılmış gradyan < 10: dokusuz


def bolum_7(model, rgb, der, gt):
    print("\n=== 7. TUM fr1_xyz: geometrik akışa göre EPE (RAFT 12 yineleme, Farnebäck) ===")
    baslar = (100, 300, 500)
    sonuc = {}
    for aralik in (1, 4, 8, 16):
        e_r, e_f, buy, n_t, n_o, e_ro, e_fo = [], [], [], 0, 0, [], []
        for iA in baslar:
            iB = iA + aralik
            a = cv2.imread(str(TUM / rgb[iA][1]))
            b = cv2.imread(str(TUM / rgb[iB][1]))
            pA, fg, ort, _, zaman = geometrik_akis(rgb, der, gt, iA, iB)
            fr = raft_akis(model, a, b)
            ff = farneback(a, b)
            er = epe(ornekle(fr, pA), fg)
            ef = epe(ornekle(ff, pA), fg)
            e_r.append(er[~ort])
            e_f.append(ef[~ort])
            e_ro.append(er[ort])
            e_fo.append(ef[ort])
            buy.append(np.linalg.norm(fg, axis=1))
            n_t += len(pA)
            n_o += int(ort.sum())
        e_r, e_f, buy = np.concatenate(e_r), np.concatenate(e_f), np.concatenate(buy)
        e_ro, e_fo = np.concatenate(e_ro), np.concatenate(e_fo)
        sonuc[aralik] = (e_r.mean(), e_f.mean())
        print(f"aralık {aralik:2d} kare: akış büyüklüğü ortanca {np.median(buy):5.1f} px, en büyük %95 {np.percentile(buy, 95):5.1f} px"
              f" | EPE RAFT {e_r.mean():6.3f} (ortanca {np.median(e_r):.3f}), Farnebäck {e_f.mean():6.3f}"
              f" (ortanca {np.median(e_f):.3f}) | >3 px oranı {np.mean(e_r > 3):.3f} / {np.mean(e_f > 3):.3f}"
              f" | örtülü {n_o}/{n_t}")
        if n_o >= 200:
            print(f"          örtülü noktalarda EPE: RAFT {e_ro.mean():.3f}, Farnebäck {e_fo.mean():.3f}")
    print(f"derinlik-renk zaman farkı (son çift): {zaman[0] * 1000:.1f} ms, {zaman[1] * 1000:.1f} ms")
    kosul = all(r < f for r, f in sonuc.values())
    print(f"her aralıkta RAFT EPE < Farnebäck EPE: {gecti(kosul)}")
    oran = sonuc[16][1] / sonuc[16][0]
    print(f"16 kare aralıkta Farnebäck / RAFT EPE oranı {oran:.2f} (> 2): {gecti(oran > 2)}")

    # Dokusuz bölge: 8 kare aralık, başlangıç 300
    iA, iB = 300, 308
    a = cv2.imread(str(TUM / rgb[iA][1]))
    b = cv2.imread(str(TUM / rgb[iB][1]))
    pA, fg, ort, _, _ = geometrik_akis(rgb, der, gt, iA, iB)
    fr = raft_akis(model, a, b)
    ff = farneback(a, b)
    er = epe(ornekle(fr, pA), fg)
    ef = epe(ornekle(ff, pA), fg)
    dm = dokusuz_maske(a)[np.round(pA[:, 1]).astype(int), np.round(pA[:, 0]).astype(int)] & ~ort
    dk = ~dokusuz_maske(a)[np.round(pA[:, 1]).astype(int), np.round(pA[:, 0]).astype(int)] & ~ort
    print(f"-- dokusuz bölge (kare 300 -> 308; yumuşatılmış gradyan < 10): {dm.sum()} nokta, dokulu {dk.sum()} nokta")
    print(f"   EPE dokusuz: RAFT {er[dm].mean():.3f}, Farnebäck {ef[dm].mean():.3f} | "
          f"dokulu: RAFT {er[dk].mean():.3f}, Farnebäck {ef[dk].mean():.3f}")
    print(f"   Farnebäck dokusuzda dokuluya göre kötüleşiyor mu (oran {ef[dm].mean() / ef[dk].mean():.2f} > 1): "
          f"{gecti(ef[dm].mean() > ef[dk].mean())}")

    # Görsel: aralık 16, başlangıç 300
    iA, iB = 300, 316
    a = cv2.imread(str(TUM / rgb[iA][1]))
    b = cv2.imread(str(TUM / rgb[iB][1]))
    pA, fg, ort, _, _ = geometrik_akis(rgb, der, gt, iA, iB)
    fr = raft_akis(model, a, b)
    ff = farneback(a, b)
    H, W = a.shape[:2]
    gt_yogun = np.zeros((H, W, 2), np.float32)
    var = np.zeros((H, W), bool)
    ii, jj = np.round(pA[:, 1]).astype(int), np.round(pA[:, 0]).astype(int)
    gt_yogun[ii, jj] = fg
    var[ii, jj] = True
    mx = max(np.percentile(np.linalg.norm(fg, axis=1), 99), 1.0)
    def renk(akis):
        t = torch.from_numpy(np.clip(akis / mx, -1, 1)).permute(2, 0, 1).float()
        return flow_to_image(t).permute(1, 2, 0).numpy()
    g_img = renk(gt_yogun)
    g_img[~var] = 0
    hr = np.full((H, W), np.nan)
    hf = np.full((H, W), np.nan)
    hr[ii, jj] = epe(ornekle(fr, pA), fg)
    hf[ii, jj] = epe(ornekle(ff, pA), fg)
    fig, eks = plt.subplots(2, 3, figsize=(15, 8.6))
    eks[0, 0].imshow(cv2.cvtColor(a, cv2.COLOR_BGR2RGB)); eks[0, 0].set_title(f"I1 (kare {iA})")
    eks[0, 1].imshow(cv2.cvtColor(b, cv2.COLOR_BGR2RGB)); eks[0, 1].set_title(f"I2 (kare {iB})")
    eks[0, 2].imshow(g_img); eks[0, 2].set_title("geometrik akış (derinlik + poz; siyah: yok)")
    eks[1, 0].imshow(renk(fr)); eks[1, 0].set_title(f"RAFT-small, 12 yineleme: EPE {np.nanmean(hr):.2f} px")
    eks[1, 1].imshow(renk(ff)); eks[1, 1].set_title(f"Farnebäck: EPE {np.nanmean(hf):.2f} px")
    im = eks[1, 2].imshow(np.nan_to_num(hf, nan=0) - np.nan_to_num(hr, nan=0), cmap="RdBu_r", vmin=-10, vmax=10)
    eks[1, 2].set_title("EPE farkı: Farnebäck − RAFT (kırmızı: RAFT iyi)")
    fig.colorbar(im, ax=eks[1, 2], fraction=0.035)
    for e in eks.ravel():
        e.set_xticks([]); e.set_yticks([])
    fig.tight_layout()
    fig.savefig(CIKTI / "0029_akis_karsilastirma.png", dpi=100)
    plt.close(fig)


def bolum_8(model, rgb):
    print("\n=== 8. Sentetik büyük hareket: bilinen öteleme + 2° dönme (TUM kare 300) ===")
    a = cv2.imread(str(TUM / rgb[300][1]))
    H, W = a.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    sonuc = []
    for kayma in (2, 8, 16, 32, 48, 64):
        M = cv2.getRotationMatrix2D((W / 2, H / 2), 2.0, 1.0)
        M[:, 2] += (kayma * 0.8, kayma * 0.6)              # büyüklük = kayma piksel
        b = cv2.warpAffine(a, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        xb = M[0, 0] * xx + M[0, 1] * yy + M[0, 2]
        yb = M[1, 0] * xx + M[1, 1] * yy + M[1, 2]
        gercek = np.stack([xb - xx, yb - yy], axis=2)
        gecerli = (xb >= 0) & (xb <= W - 1) & (yb >= 0) & (yb <= H - 1)
        fr = raft_akis(model, a, b)
        ff = farneback(a, b)
        er = np.linalg.norm(fr - gercek, axis=2)[gecerli].mean()
        ef = np.linalg.norm(ff - gercek, axis=2)[gecerli].mean()
        sonuc.append((kayma, er, ef))
        print(f"öteleme {kayma:2d} px (+2° dönme): EPE RAFT {er:7.3f} | Farnebäck {ef:7.3f}")
    print(f"48 px'te RAFT EPE < 1 px: {gecti(sonuc[4][1] < 1.0)};  Farnebäck EPE > 5 px: {gecti(sonuc[4][2] > 5.0)}")
    return sonuc


def bolum_9(model, model_cpu, rgb, der, gt, sentetik):
    print("\n=== 9. Yineleme sayısı: doğruluk ve süre (480 x 640) ===")
    iA, iB = 300, 308
    a = cv2.imread(str(TUM / rgb[iA][1]))
    b = cv2.imread(str(TUM / rgb[iB][1]))
    pA, fg, ort, _, _ = geometrik_akis(rgb, der, gt, iA, iB)
    tahminler = raft_akis(model, a, b, T=32, hepsi=True)
    epe_T = [epe(ornekle(f, pA), fg)[~ort].mean() for f in tahminler]
    adim = [np.linalg.norm(tahminler[0], axis=2).mean()] + \
           [np.linalg.norm(tahminler[k] - tahminler[k - 1], axis=2).mean() for k in range(1, 32)]
    # sentetik 48 px çift
    H, W = a.shape[:2]
    M = cv2.getRotationMatrix2D((W / 2, H / 2), 2.0, 1.0)
    M[:, 2] += (48 * 0.8, 48 * 0.6)
    bs = cv2.warpAffine(a, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    gs = np.stack([M[0, 0] * xx + M[0, 1] * yy + M[0, 2] - xx, M[1, 0] * xx + M[1, 1] * yy + M[1, 2] - yy], axis=2)
    gv = (gs[..., 0] + xx >= 0) & (gs[..., 0] + xx <= W - 1) & (gs[..., 1] + yy >= 0) & (gs[..., 1] + yy <= H - 1)
    tah_s = raft_akis(model, a, bs, T=32, hepsi=True)
    epe_s = [np.linalg.norm(f - gs, axis=2)[gv].mean() for f in tah_s]
    ta, tb = tensore(a, CIHAZ), tensore(b, CIHAZ)
    sure = {}
    for T in (1, 2, 4, 8, 12, 20, 32):
        with torch.no_grad():
            sure[T] = olc(lambda: model(ta, tb, num_flow_updates=T), cuda=CIHAZ == "cuda")
        print(f"T = {T:2d}: {sure[T]:6.2f} ms | EPE TUM (8 kare) {epe_T[T - 1]:.3f} | EPE sentetik 48 px {epe_s[T - 1]:7.3f}"
              f" | ortalama |Δf_T| {adim[T - 1]:.4f} px")
    egim = (sure[32] - sure[12]) / 20
    print(f"yineleme başına ek süre (12 -> 32) ≈ {egim:.2f} ms; sabit kısım (T = 1) {sure[1]:.2f} ms")
    print(f"|Δf| T = 1 -> 12 -> 32: {adim[0]:.3f} -> {adim[11]:.4f} -> {adim[31]:.5f}; "
          f"azalıyor (32 < 12 < 1): {gecti(adim[31] < adim[11] < adim[0])}")
    print(f"EPE T = 32, sentetik: {epe_s[31]:.3f}; T = 1: {epe_s[0]:.3f}; 12 yineleme 1'den iyi: {gecti(epe_s[11] < epe_s[0])}")
    ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    t_far = olc(lambda: cv2.calcOpticalFlowFarneback(ga, gb, None, 0.5, 4, 15, 3, 5, 1.1, 0), isinma=3, tekrar=20,
                cuda=False)
    print(f"Farnebäck (CPU, OpenCV {cv2.__version__}, {cv2.getNumThreads()} iş parçacığı): {t_far:.2f} ms")
    tac, tbc = tensore(a, "cpu"), tensore(b, "cpu")
    with torch.no_grad():
        t_cpu = olc(lambda: model_cpu(tac, tbc, num_flow_updates=12), isinma=2, tekrar=5, cuda=False)
    print(f"RAFT-small CPU (torch {torch.get_num_threads()} iş parçacığı), T = 12: {t_cpu:.1f} ms")
    print(f"RAFT-small GPU, T = 12: {sure[12]:.2f} ms")

    fig, eks = plt.subplots(1, 3, figsize=(16, 4.2))
    Ts = list(range(1, 33))
    eks[0].plot(Ts, epe_T, "o-", ms=3, label="TUM 8 kare (geometrik akış)")
    eks[0].plot(Ts, epe_s, "s-", ms=3, label="sentetik 48 px + 2°")
    eks[0].set_yscale("log"); eks[0].set_xlabel("yineleme T"); eks[0].set_ylabel("EPE (px)")
    eks[0].set_title("Doğruluk ve yineleme"); eks[0].legend(); eks[0].grid(alpha=0.3)
    eks[1].plot(list(sure), list(sure.values()), "o-")
    eks[1].set_xlabel("yineleme T"); eks[1].set_ylabel("ms (GPU, medyan)")
    eks[1].axhline(t_far, color="C3", ls="--", label=f"Farnebäck CPU {t_far:.1f} ms")
    eks[1].set_title("Süre ve yineleme"); eks[1].legend(); eks[1].grid(alpha=0.3)
    kay = [s[0] for s in sentetik]
    eks[2].plot(kay, [s[1] for s in sentetik], "o-", label="RAFT-small")
    eks[2].plot(kay, [s[2] for s in sentetik], "s-", label="Farnebäck")
    eks[2].set_yscale("log"); eks[2].set_xlabel("öteleme (px) + 2° dönme"); eks[2].set_ylabel("EPE (px)")
    eks[2].set_title("Büyük hareket"); eks[2].legend(); eks[2].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(CIKTI / "0029_yineleme.png", dpi=110)
    plt.close(fig)


def main():
    print(f"torch {torch.__version__}, torchvision {torchvision.__version__}, cihaz {CIHAZ}"
          f"{' (' + torch.cuda.get_device_name(0) + ')' if CIHAZ == 'cuda' else ''}, OpenCV {cv2.__version__},"
          f" NumPy {np.__version__}")
    bolum_1_2()
    bolum_3()
    bolum_4()
    bolum_5()
    if not (TUM / "rgb.txt").exists():
        print(f"Eksik: {TUM}  ->  {TUM_ADRES}")
        sys.exit(1)
    rgb, der, gt = tum_listeleri()
    model = raft_small(weights=Raft_Small_Weights.C_T_V1, progress=False).eval().to(CIHAZ)
    model_cpu = raft_small(weights=Raft_Small_Weights.C_T_V1, progress=False).eval()
    if CIHAZ == "cuda":
        torch.cuda.reset_peak_memory_stats()
    bolum_6(model, rgb, der, gt)
    bolum_7(model, rgb, der, gt)
    sentetik = bolum_8(model, rgb)
    bolum_9(model, model_cpu, rgb, der, gt, sentetik)
    if CIHAZ == "cuda":
        print(f"\nGPU tepe bellek: {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")


if __name__ == "__main__":
    t0 = time.perf_counter()
    main()
    print(f"toplam süre: {time.perf_counter() - t0:.1f} s")
```

**Çıktı** (son çalıştırma, birebir):

```
torch 2.15.0+cu132, torchvision 0.29.2+cu132, cihaz cuda (NVIDIA GeForce RTX 5070 Ti), OpenCV 5.1.0, NumPy 2.5.4
=== 1. Elle örnek: 4 x 4 korelasyon, 2 düzey, r = 1 ===
g1(p) = (1, 2);  C[p] = A + 2B =
 [[1. 2. 2. 3.]
 [2. 3. 5. 2.]
 [2. 5. 2. 1.]
 [3. 2. 1. 2.]]
C^2[p] (2 x 2 ortalama) =
 [[2.  3. ]
 [3.  1.5]]
x' = (1.5, 2.0); düzey 1 örnek noktaları x in {0.5, 1.5, 2.5}, y in {1, 2, 3}
düzey 1 bakma (dış x, iç y) = [2.5 3.5 2.5 4.  3.5 1.5 3.5 1.5 1.5]
düzey 2: x'/2 = (0.75, 1.0); bakma = [1.5   2.25  0.    2.75  1.875 0.    0.75  0.375 0.   ]
torchvision CorrBlock (x sqrt(D)) = [2.5   3.5   2.5   4.    3.5   1.5   3.5   1.5   1.5   1.5   2.25  0.    2.75  1.875 0.    0.75  0.375 0.   ]
NumPy / sqrt(D) ile fark 2.85e-07 (eşik 1e-6): GEÇTİ

=== 2. Rastgele 16 x 16, D = 8, L = 4, r = 3: NumPy ile CorrBlock ===
düzey boyutları (son iki boyut): [(16, 16), (8, 8), (4, 4), (2, 2)]
bakma çıktısı (196, 16, 16) = L (2r+1)^2 = 4 x 49 = 196 kanal
NumPy ile torchvision en büyük fark 2.81e-06 (eşik 1e-4): GEÇTİ
düzey 3: <g1, havuz(g2)> ile havuz(C) farkı 6.58e-08 (eşik 1e-6): GEÇTİ

-- bellek: float32, 1/8 çözünürlük, 4 düzeyli piramit
   TUM 480 x 640                           : N =   4800 piksel, C^1 =     92.2 MB, piramit =    122.3 MB (oran 1.327)
   Sintel 436 x 1024 (440 x 1024'e dolgu)  : N =   7040 piksel, C^1 =    198.2 MB, piramit =    261.3 MB (oran 1.318)
   1080p 1088 x 1920                       : N =  32640 piksel, C^1 =   4261.5 MB, piramit =   5659.8 MB (oran 1.328)

=== 3. ConvGRU ===
skaler: z = 0.500000, r = 0.777300, r h = 0.388650, q = 0.983303, h_t = 0.741652
NumPy (3)-(6) ile torchvision ConvGRU farkı 4.44e-16 (eşik 1e-10): GEÇTİ
100 adım, büyük rastgele girdi: max |h| = 0.999306 (<= 1): GEÇTİ

=== 4. Dışbükey yukarı örnekleme ===
ağırlıklar (softmax) =
 [[0.048676 0.048676 0.048676]
 [0.048676 0.359672 0.132316]
 [0.048676 0.132316 0.132316]]
toplam = 1.000000; sum a f = 1.986287; x 8 = 15.890296 piksel
NumPy ile torchvision upsample_flow farkı 1.78e-15 (eşik 1e-10): GEÇTİ
komşuluk aralığı dışına çıkan değer sayısı: 0 (= 0): GEÇTİ
sınırda (sol 0, sağ 10 px): > 1 px hatalı piksel  ikili doğrusal 384  dışbükey (kâhin maske) 0  (toplam 2304)
ortalama mutlak hata: ikili doğrusal 0.8422, dışbükey 4.35e-13
dışbükey birleşim sınırı ikili doğrusaldan keskin çiziyor mu: GEÇTİ

=== 5. Üstel ağırlıklı dizi kaybı ===
   i = 1: ağırlık 0.8^2 = 0.64, ||f_gt - f_i||_1 = 5.0, EPE = 3.605551
   i = 2: ağırlık 0.8^1 = 0.80, ||f_gt - f_i||_1 = 2.0, EPE = 1.414214
   i = 3: ağırlık 0.8^0 = 1.00, ||f_gt - f_i||_1 = 0.5, EPE = 0.500000
kayıp = 5.300000 (elle 5.3): GEÇTİ
T = 12 ağırlıklar: [0.0859 0.1074 0.1342 0.1678 0.2097 0.2621 0.3277 0.4096 0.512  0.64   0.8    1.    ]; toplam 4.656403 = (1 - 0.8^12)/0.2 = 4.656403; son yinelemenin payı 0.2148

=== 6. raft_small: yapı ve gerçek özniteliklerle korelasyon ===
parametre sayısı: 990,162 (RAFT §4.4 / Şekil 7: RAFT-S 1.0M)
   C_T_V1: Sintel-train EPE clean 2.1231, final 3.279; KITTI-train F1-epe 7.6557, F1-all 25.2801
   C_T_V2: Sintel-train EPE clean 1.9901, final 3.2831; KITTI-train F1-epe 7.5978, F1-all 25.2369
korelasyon: L = 4 düzey, r = 3, bakma kanalı 196 = 4 x (2 x 3 + 1)^2
ConvGRU gizli boyut 96, çekirdek (3, 3); yukarı örnekleme maskesi: yok (ikili doğrusal)
öznitelik haritası: (128, 60, 80) (D = 128, 480/8 = 60, 640/8 = 80)
korelasyon piramidi GPU'da: tensör boyutu 122.3 MB (beklenen 4800 x 6370 x 4 B = 122.3 MB); tepe artış 184.5 MB
piksel (x, y) = (319.8, 239.8) -> 1/8 ızgara (satır 30, sütun 40); gerçek eş /8 = (47.14, 30.92)
C^1 en büyüğü (sütun, satır) = (47, 31); değer 6.120, ortanca 0.092
tepe gerçek eşin 1.5 hücre içinde mi: GEÇTİ

=== 7. TUM fr1_xyz: geometrik akışa göre EPE (RAFT 12 yineleme, Farnebäck) ===
aralık  1 kare: akış büyüklüğü ortanca   8.4 px, en büyük %95  19.2 px | EPE RAFT  1.730 (ortanca 1.338), Farnebäck  5.363 (ortanca 2.593) | >3 px oranı 0.174 / 0.473 | örtülü 8346/641058
          örtülü noktalarda EPE: RAFT 2.886, Farnebäck 4.237
aralık  4 kare: akış büyüklüğü ortanca  29.4 px, en büyük %95  64.6 px | EPE RAFT  2.615 (ortanca 1.760), Farnebäck 23.941 (ortanca 13.507) | >3 px oranı 0.272 / 0.635 | örtülü 23624/579837
          örtülü noktalarda EPE: RAFT 7.255, Farnebäck 29.376
aralık  8 kare: akış büyüklüğü ortanca  56.6 px, en büyük %95  90.8 px | EPE RAFT  3.524 (ortanca 2.534), Farnebäck 48.185 (ortanca 52.683) | >3 px oranı 0.411 / 0.853 | örtülü 28251/534672
          örtülü noktalarda EPE: RAFT 8.927, Farnebäck 38.876
aralık 16 kare: akış büyüklüğü ortanca  98.0 px, en büyük %95 137.7 px | EPE RAFT  6.215 (ortanca 3.634), Farnebäck 90.966 (ortanca 96.277) | >3 px oranı 0.596 / 0.996 | örtülü 21747/472267
          örtülü noktalarda EPE: RAFT 16.065, Farnebäck 90.408
derinlik-renk zaman farkı (son çift): 0.0 ms, 0.6 ms
her aralıkta RAFT EPE < Farnebäck EPE: GEÇTİ
16 kare aralıkta Farnebäck / RAFT EPE oranı 14.64 (> 2): GEÇTİ
-- dokusuz bölge (kare 300 -> 308; yumuşatılmış gradyan < 10): 80137 nokta, dokulu 83315 nokta
   EPE dokusuz: RAFT 4.249, Farnebäck 86.649 | dokulu: RAFT 2.717, Farnebäck 84.471
   Farnebäck dokusuzda dokuluya göre kötüleşiyor mu (oran 1.03 > 1): GEÇTİ

=== 8. Sentetik büyük hareket: bilinen öteleme + 2° dönme (TUM kare 300) ===
öteleme  2 px (+2° dönme): EPE RAFT   0.104 | Farnebäck   3.742
öteleme  8 px (+2° dönme): EPE RAFT   0.121 | Farnebäck   5.097
öteleme 16 px (+2° dönme): EPE RAFT   0.115 | Farnebäck   8.650
öteleme 32 px (+2° dönme): EPE RAFT   0.133 | Farnebäck  16.544
öteleme 48 px (+2° dönme): EPE RAFT   0.150 | Farnebäck  51.185
öteleme 64 px (+2° dönme): EPE RAFT   0.139 | Farnebäck  67.256
48 px'te RAFT EPE < 1 px: GEÇTİ;  Farnebäck EPE > 5 px: GEÇTİ

=== 9. Yineleme sayısı: doğruluk ve süre (480 x 640) ===
T =  1:  12.04 ms | EPE TUM (8 kare) 28.776 | EPE sentetik 48 px   9.831 | ortalama |Δf_T| 59.0401 px
T =  2:  13.45 ms | EPE TUM (8 kare) 12.799 | EPE sentetik 48 px   2.382 | ortalama |Δf_T| 26.4572 px
T =  4:  16.18 ms | EPE TUM (8 kare) 5.744 | EPE sentetik 48 px   0.417 | ortalama |Δf_T| 6.4675 px
T =  8:  25.35 ms | EPE TUM (8 kare) 3.751 | EPE sentetik 48 px   0.185 | ortalama |Δf_T| 1.0879 px
T = 12:  33.02 ms | EPE TUM (8 kare) 3.468 | EPE sentetik 48 px   0.150 | ortalama |Δf_T| 0.4379 px
T = 20:  51.87 ms | EPE TUM (8 kare) 3.629 | EPE sentetik 48 px   0.150 | ortalama |Δf_T| 0.2750 px
T = 32:  80.80 ms | EPE TUM (8 kare) 3.711 | EPE sentetik 48 px   0.161 | ortalama |Δf_T| 0.1596 px
yineleme başına ek süre (12 -> 32) ≈ 2.39 ms; sabit kısım (T = 1) 12.04 ms
|Δf| T = 1 -> 12 -> 32: 59.040 -> 0.4379 -> 0.15964; azalıyor (32 < 12 < 1): GEÇTİ
EPE T = 32, sentetik: 0.161; T = 1: 9.831; 12 yineleme 1'den iyi: GEÇTİ
Farnebäck (CPU, OpenCV 5.1.0, 16 iş parçacığı): 48.56 ms
RAFT-small CPU (torch 8 iş parçacığı), T = 12: 462.8 ms
RAFT-small GPU, T = 12: 33.02 ms

GPU tepe bellek: 0.30 GB
toplam süre: 21.8 s
```

#### Çıktının okunması

**1-5. bölümler (elle sayılar).** Elle örneklerin hepsi kodla eşleşir: *C*ₚ², düzey 1 ve 2 bakma vektörleri, GRU (*z*, *r*, *h̃*, *h*ₜ) = (0,5; 0,777300; 0,983303; 0,741652), yukarı örnekleme 1,986287 → 15,890296 piksel, kayıp 5,3. torchvision ile farklar: `CorrBlock` 2,85×10⁻⁷ (elle örnek) ve 2,81×10⁻⁶ (16 × 16 rastgele); `ConvGRU` 4,44×10⁻¹⁶; `upsample_flow` 1,78×10⁻¹⁵. Havuzlamanın doğrusallığı sayısal olarak da sağlanır (fark 6,58×10⁻⁸, float32 yuvarlama düzeyi). Gizli durum 100 adımda max |*h*| = 0,999306 ≤ 1.

**Bellek.** Piramit, *C*¹'in 1,318-1,328 katıdır (geometrik dizi sınırı 1,328). TUM karesi (60 × 80): *C*¹ 92,2 MB, piramit 122,3 MB; GPU'daki gerçek tensör boyutu 122,3 MB, beklenenle aynı. 1080p'de piramit 5,66 GB: tüm çiftler korelasyonu çözünürlük arttıkça belleği karesel büyütür.

**Dışbükey birleşim.** Hareket sınırında (sol 0, sağ 10 piksel; 2 304 pikselin) ikili doğrusal yukarı örnekleme 384 pikselde 1 pikselden fazla hata yapar, ortalama mutlak hata 0,8422 piksel; kâhin maskeli dışbükey birleşim 0 pikselde hata yapar. Bu bir üst sınırdır: öğrenilmiş maske kâhin değildir. Ölçülen şey, dışbükey birleşim ailesinin sınırı keskin çizebilecek ifade gücüne sahip olduğudur; ağın bunu başardığı Tablo 2'de görülür (ikili doğrusal 1,60, dışbükey 1,43).

**`raft_small`.** 990 162 parametre (makale: 1,0 M). Üst veriye göre `C_T_V1` ağırlığı Sintel-train clean EPE 2,1231, final 3,279; KITTI-train F1-epe 7,6557, F1-all %25,28. Makalenin RAFT-S satırı 2,21 / 3,35 / 7,51 / %26,9 (Tablo 1): aynı düzey, torchvision ağırlığı yeniden eğitilmiştir, birebir aynı sayı beklenmez. Gerçek özniteliklerle bir I1 pikseli (319,8; 239,8) için *C*¹ haritasının en büyük değeri (sütun 47, satır 31), gerçek eşin 1/8 ızgaradaki konumu (47,14; 30,92); tepe gerçek eşin 1,5 hücre içinde. Ağ eşleşmeyi öznitelik uzayında doğru yere koyar; piramidin kaba düzeyleri aynı noktayı daha geniş bir alanda gösterir (Şekil 4).

![raft_small özniteliklerinden bir pikselin dört düzeyli korelasyon piramidi, kırmızı 7 x 7 bakma penceresi](gorsel/k1-sek-04.png)

*Şekil 4. Kodun 6. bölümü: TUM 200. kare, piksel (320, 240); *C*¹'den *C*⁴'e korelasyon haritası (parlak: yüksek benzerlik). Kırmızı kare *r* = 3 için 7 × 7 bakma penceresi; kırmızı nokta *x*′. Pencere her düzeyde 7 × 7 hücredir; kaba düzeyde ince ölçekte katlanarak daha geniş bir alanı görür.*

#### TUM'da geometrik akışa karşı EPE (7. bölüm)

Gerçek akış derinlik ve yer gerçeği pozundan hesaplanır; örtülü noktalar (aralık başına 8 346 ile 28 251 nokta; toplamın %1,3-5,3'ü) ayrı raporlanır. EPE'ler örtülü olmayan noktalardandır. Üç başlangıç karesi, 640 × 480.

![Tablo](gorsel/k1-tab-03.png)

- **Büyük hareket.** Hareket büyüdükçe iki yöntem de bozulur, ama farklı hızda. 16 karelik aralıkta (ortanca akış 98 piksel) Farnebäck'ın EPE'si ortanca akış büyüklüğüne yakındır (96,3 ve 98,0): neredeyse hiç hareket bulamaz, çıktısı "sıfıra yakın akış"tır. RAFT-small'ın EPE'si 6,2 piksel: Farnebäck / RAFT oranı 14,64. Taylor yaklaşımının çökmesi (Bölüm 1) ve tüm çiftler korelasyonunun aralık sınırı koymaması aynı tabloda görülür.
- **Örtülme.** Örtülü noktalarda iki yöntemin hatası da yükselir (RAFT 2,886 → 16,065 piksel). Aynı aralıkta örtülü noktaların RAFT hatası, örtülü olmayanlarınkinin 1,7-2,8 katıdır (1,730 / 2,886; 6,215 / 16,065). RAFT'ta örtülme için açık bir model yoktur (Bölüm 1); ağ yalnız bağlamdan tahmin eder.
- **Doku yokluğu** (kare 300 → 308; yumuşatılmış gradyan < 10; 80 137 dokusuz, 83 315 dokulu nokta). RAFT: dokusuz 4,249, dokulu 2,717 (1,56 kat). Farnebäck: 86,649 ve 84,471. Farnebäck bu aralıkta (ortanca 56,6 piksel) iki bölgede de çöktüğü için bu satır doku etkisi hakkında bilgi vermez; oran 1,03 önemsizdir. Doku yokluğunu ayrı ölçmek için hareketin küçük olduğu bir aralık (1 kare) gerekir.
- **Sınır.** Bu ölçüm RAFT-small'ı sentetik C+T ağırlığıyla, hiç ince ayarsız çalıştırır. Gerçek akış derinlik sensörüne dayanır; derinlik boşluğu olan yerlerde (ekran, parlak yüzey) nokta yoktur. Yani EPE değerleri bu kümeye özgüdür; Sintel veya KITTI'yle doğrudan karşılaştırılmaz.

![TUM karesi çifti, geometrik akış, RAFT-small ve Farnebäck akışları ve EPE farkı haritası](gorsel/k1-sek-05.png)

*Şekil 5. Kare 300 → 316 (16 kare aralık). Üst: iki kare ve derinlik + poz ile hesaplanan geometrik akış (renk = yön, doygunluk = büyüklük; siyah: nokta yok). Alt: RAFT-small (12 yineleme, EPE 9,38 px) ve Farnebäck (EPE 116,69 px); sağda Farnebäck − RAFT hata farkı, kırmızı: RAFT daha iyi. Farnebäck akışı parçalı ve gürültülü; RAFT akışı düzgündür.*

#### Sentetik büyük hareket (8. bölüm)

Bilinen öteleme + 2° dönme. Gerçek akış kapalı biçimde bilinir: `x_B = Mx_A`, `f = x_B − x_A`.

![Tablo](gorsel/k1-tab-04.png)

RAFT'ın hatası 64 piksele kadar neredeyse sabittir (0,10-0,15 piksel); Farnebäck'ınki hareketle birlikte tırmanır. Burada I2, I1'in kendi görüntüsünün çarpıtılmışıdır: parlaklık sabitliği, örtülme ve gürültü yoktur; bu yüzden hata gerçek veriden çok küçüktür. Sonuç büyük hareketin *geometrik* bir engel olmadığını gösterir; gerçek çiftlerdeki hata örtülme, ışık ve derinlik süreksizliğinden gelir.

#### Yineleme sayısı, süre ve CPU (9. bölüm)

![Tablo](gorsel/k1-tab-05.png)

![Yineleme sayısına göre EPE, GPU süresi ve büyük harekette RAFT ile Farnebäck EPE eğrileri](gorsel/k1-sek-06.png)

*Şekil 6. Kodun 8. ve 9. bölümü. Solda EPE ve yineleme (logaritmik eksen): ilk 8 yinelemede dik düşüş, sonra düzlük. Ortada GPU ms ve yineleme; kırmızı kesikli çizgi Farnebäck'ın CPU süresi (48,6 ms). Sağda büyük harekette EPE.*

- **Süre yinelemeyle doğrusala yakındır.** *T* ≥ 12 için eğim yaklaşık 2,4 ms/yineleme (12 → 20: 2,36; 20 → 32: 2,41). Küçük *T*'de eğim daha düşüktür (*T* ≤ 4: yaklaşık 1,4 ms/yineleme): kodlayıcılar, korelasyon hacmi ve çekirdek başlatma gecikmesi sabit kısmı oluşturur (*T* = 1: 12,04 ms).
- **Doğruluk önce hızla, sonra yavaşça düzelir.** Sentetik çiftte EPE 9,831'den (*T* = 1) 0,150'ye (*T* = 12) iner; *T* = 20'de aynı (0,150); *T* = 32'de 0,161'e hafifçe çıkar. TUM 8 kare aralıkta en küçük EPE *T* = 12'dedir (3,468); *T* = 32'de 3,711. Fazla yineleme burada yardım etmez, hafif zarar verir. Makale tam modelde *T* = 200'e kadar ıraksama bulmaz (Tablo 2: clean 1,43 → 1,40, final 2,71 → 2,73). Bizim RAFT-small ağırlığında *T* = 12'den sonra EPE biraz artar (3,468 → 3,711); tek çifte özgü küçük bir ölçümdür, nedeni sınanmadı. Eğitimde 12 yineleme açılır (RAFT §4.3).
- **Güncelleme büyüklüğü sabit noktaya yakınsar.** `mean ‖Δf_T‖`: 59,040 → 0,438 → 0,160 (*T* = 1 → 12 → 32). Yakınsama EPE minimumundan *sonra* da sürer; küçük güncellemeler doğruluğa dönüşmez.
- **CPU ve GPU.** RAFT-small GPU *T* = 12: 33,02 ms. RAFT-small CPU (torch, 8 iş parçacığı): 462,8 ms; 14 kat yavaş. Farnebäck CPU (OpenCV, 16 iş parçacığı): 48,56 ms. RAFT-small GPU'da *T* = 12 için (33,02 ms) Farnebäck CPU'dan (48,56 ms) hızlıdır; *T* = 20'de (51,87 ms) geçilir. CPU'da Farnebäck RAFT-small'dan 9,5 kat hızlıdır. Hız-doğruluk takası: gerçek zamanlı iş için küçük *T* ve GPU; GPU yoksa klasik yöntem.

### Sık yapılan hatalar

**Hata 1: makaledeki yazım hatalarını koda geçirmek.** Belirti: eğitilmiş ağırlıkla çalışan kendi bakma ya da güncelleme kodun sonucu bozar. Neden: makale (2)'de ‖*d*‖₁ ≤ *r* yazar, uygulama kare ızgara (`‖d‖_(∞) ≤ r`) kullanır; düzey *k* için *x*′/2ᵏ yazar, çekirdek 2ᵏ⁻¹'dir; güncellemeyi *f*ₖ₊₁ = Δ*f* + *f*ₖ₊₁ yazar. Düzeltme: denklemi değil resmî kodu ya da torchvision'ı esas al; kendi yazımını `CorrBlock` ile sayısal karşılaştır (kod 1-2. bölüm: fark 2,81×10⁻⁶).

**Hata 2: bakma çıktısının kanal sırasını ve ölçeğini değiştirmek.** Belirti: ağ hiçbir sayısal hata vermez, ama akış anlamsızdır. Neden: güncelleme bloğunun evrişimleri kanalları sabit bir sırayla bekler (düzey, sonra dış döngü *x*, iç döngü *y*); torchvision ayrıca *C*'yi √*D*'ye böler. Eğitilmiş ağırlık bu düzene göre öğrenilmiştir. Düzeltme: sırayı ve bölmeyi koru; karşılaştırmada NumPy sonucunu √*D* ile böl (kod 1. bölüm).

**Hata 3: görüntü boyutunu ve girdi aralığını ihmal etmek.** Belirti: `ValueError: input image H and W should be divisible by 8` ya da bozuk akış. Neden: akış 1/8 çözünürlükte kestirilir, torchvision 8'in katı olmayan boyutu reddeder; ağ girdiyi [−1, 1] aralığında bekler (`OpticalFlow` dönüşümü). Düzeltme: görüntüyü 8'in katına dolgula ya da kırp, akışı sonra geri kırp; (*x*/255 − 0,5)/0,5 uygula (kodda `tensore`). Dolguda akış değerleri değişmez, ama dolgu pikselleri eşleşmeye karışabilir.

**Hata 4: tüm çiftler korelasyonunun belleğini küçümsemek.** Belirti: yüksek çözünürlükte CUDA bellek hatası. Neden: bellek piksel sayısının karesiyle büyür; 1080p'de (1088 × 1920) *C*¹ 4,26 GB, piramit 5,66 GB (float32, kod 2. bölüm). Düzeltme: görüntüyü küçült ya da parçala; ya da *O*(*N*) bellekli eşdeğer uygulamayı kullan (havuzlanmış öznitelik sakla, değeri bakarken hesapla; RAFT §3.2). Çözünürlüğün her kenarını 2 katına çıkarmak belleği 16 katına çıkarır.

**Hata 5: yineleme sayısını "ne kadar çoksa o kadar iyi" sanmak.** Belirti: *T* = 32 hem yavaş hem biraz daha kötü. Neden: süre yinelemeyle doğrusal artar (kodda yaklaşık 2,4 ms/yineleme); doğruluk *T* = 8-12'den sonra düzlenir ve eğitimde 12 yineleme açılmıştır. Güncelleme büyüklüğü azalmaya devam eder, ama EPE'nin azaldığını göstermez. Düzeltme: *T*'yi kendi verinde ve ms bütçende ölç (kod 9. bölüm); gerçek zamanlı işte 4-12 arası dene.

**Hata 6: örtülü noktaları ve ortalamayı düşünmeden EPE raporlamak.** Belirti: iki yöntemin tek bir ortalama EPE'si birbirine yakın görünür ya da bir aykırı değer sonucu belirler. Neden: örtülü noktalarda hiçbir yöntem doğru eşi bulamaz; ortalama EPE aykırı değerlerden etkilenir (RAFT 1 kare aralık: ortalama 1,730, ortanca 1,338). Düzeltme: örtülü ve örtülü olmayan noktaları ayır; ortalamayla birlikte ortanca ve >3 piksel oranını yaz (kod 7. bölüm).

**Hata 7: Farnebäck ile RAFT'ı adil olmayan koşulda karşılaştırmak.** Belirti: "RAFT klasik yöntemden 14 kat iyi" gibi bir sonuç. Neden: Farnebäck 16 karelik aralıkta 98 piksellik harekette (4 düzeyli piramit) çöker; oran büyük harekete özgüdür. 1 karelik aralıkta oran 3,1'dir (5,363 / 1,730). Ayrıca RAFT GPU'da, Farnebäck CPU'da koşar; ms karşılaştırması aygıtı yazmadan anlamsızdır. Düzeltme: hareket büyüklüğünü ve aygıtı tabloya yaz; Farnebäck'ın düzeyini ve pencere boyutunu hareket büyüklüğüne göre ayarla.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** 1/8 ızgarası 60 × 80 olan bir karede float32 tüm çiftler korelasyon hacminin ilk düzeyi kaç MB'dir?

a) 0,02 MB

b) 2,4 MB

c) 92 MB

d) 1,5 GB

**Soru 2.** Korelasyon piramidinde neden I1 tarafı (ilk iki boyut) havuzlanmaz?

a) Her I1 pikseli kendi yüksek çözünürlüklü benzerlik haritasını korusun; küçük hızlı nesne kaybolmasın

b) I1 tarafını havuzlamak türevlenemez

c) Bellek I1 tarafında zaten küçüktür

d) Bağlam kodlayıcı I1'i zaten küçültür

**Soru 3.** ConvGRU'da *z*ₜ her yerde 0'a yakınsa ne olur?

a) Gizli durum adayla tamamen değişir

b) Gizli durum sıfırlanır

c) Aday durum yalnız girdiden hesaplanır

d) Gizli durum neredeyse değişmez

**Soru 4.** *T* = 12, *γ* = 0,8. Kayıpta ilk yinelemenin ağırlığı nedir?

a) 1

b) 0,8¹¹ ≈ 0,086

c) 0,8¹² ≈ 0,069

d) 0

**Soru 5.** Düzeltilmiş bir stereo çiftine RAFT uyarlanırken korelasyon hacmi nasıl değişir?

a) Dört boyutlu kalır, yalnız düzey sayısı artar

b) Hacim kaldırılır, yerine çarpıtma kullanılır

c) Eş aynı satırda olduğu için *h*×*w*×*w* üç boyutlu hacme iner; bakma tek boyutludur

d) Hacim iki boyutlu, *h*×*w* olur

### Kendin yap

1. **Bellek ve yarıçap.** 720 × 1280 bir kare için (a) 1/8 ızgara boyutunu, (b) float32 piramit belleğini (4 düzey), (c) RAFT (*r* = 4) ve RAFT-S (*r* = 3) için bakma kanal sayısını ve en kaba düzeyin tam çözünürlükte kapsadığı yarı genişliği hesapla. Kodun 2. bölümündeki bellek satırına bir satır ekleyerek doğrula. **Cevap:**  (a) 90×160, *N* = 14 400. (b) Düzeyler 90×160, 45×80, 22×40, 11×20: 14 400 + 3600 + 880 + 220 = 19 100; 14 400·19 100·4 = 1,10×10⁹ bayt ≈ 1,10 GB (oran 19 100/14 400 = 1,326). (c) RAFT 4·81 = 324 kanal, ±4·8·8 = ±256 piksel; RAFT-S 4·49 = 196 kanal, ±3·64 = ±192 piksel.
2. **Doğrusallığı elle denetle.** Elle örneğin *A*, *B* kanallarını 2 × 2 bloklarda ortala (havuzlanmış öznitelik), sonra *g*ₚ⁽¹⁾ = (1, 2) ile iç çarpım al. Sonuç *C*ₚ² ile aynı mı? **Cevap:**  `Ā = [[1, 1], [1, 1]]` (sol üst (1 + 0 + 0 + 3)/4 = 1; sağ üst (2 + 1 + 1 + 0)/4 = 1; sol alt (2 + 1 + 1 + 0)/4 = 1; sağ alt (0 + 1 + 1 + 2)/4 = 1). `B̄ = [[0,5, 1], [1, 0,25]]` ((0 + 1 + 1 + 0)/4; (0 + 1 + 2 + 1)/4; (0 + 2 + 1 + 1)/4; (1 + 0 + 0 + 0)/4). `Ā + 2B̄ = [[2, 3], [3, 1,5]] = C²_p`. 4. bölümün önermesi.
3. **Yineleme bütçesi.** Kodun 9. bölümündeki süreleri *t*(*T*) = *t*₀ + *Tt*₁ doğrusuyla özetle. 30 kare/s (33,3 ms) bütçede en çok kaç yineleme yapılır? Bu *T*'de sentetik 48 piksellik çiftin EPE'si kaçtır? **Cevap:**  İki noktadan doğru: *t*₁ = (80,80 − 33,02)/20 = 2,389 ms/yineleme; *t*₀ = 33,02 − 12·2,389 = 4,35 ms. Bütçe 33,3 ms: *T* = (33,3 − 4,35)/2,389 = 12,1, yani en çok 12 yineleme (ölçüm: *T* = 12 için 33,02 ms; *T* = 13 yaklaşık 35,4 ms olurdu). Sentetik 48 piksellik çiftin EPE'si *T* = 12'de 0,150 piksel (TUM 8 kare aralıkta 3,468). Uyarı: doğru *T* ≤ 4'te tutmaz (*T* = 1 için öngörü 4,35 + 2,39 = 6,7 ms, ölçüm 12,04 ms); bütçe payı yalnız 0,3 ms olduğundan başka bir makinede *T* değişir.

**Yazı fikri.** Başlık: "RAFT: optik akışı öğrenilmiş bir optimizasyon olarak okumak". Üç şekil: (1) mimari (Şekil 1), (2) korelasyon piramidi ve bakma penceresi (kodun korelasyon görüntüsü), (3) büyük harekette RAFT ve Farnebäck EPE eğrisi.

## Konu 2: DUSt3R: kalibrasyonsuz nokta haritası

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 ([Ders 4.6](0027-superglue-ve-lightglue.html)): sorgu-anahtar-değer dikkatinin formülü nedir? Öz-dikkat ile çapraz dikkat arasındaki tek fark nedir?

**Soru 2.** Soru 2 ([Ders 4.4](0016-esas-matris-ve-goreli-poz.html)): `findEssentialMat` + `recoverPose` hattı neyi girdi alır ve öteleme hakkında ne veremez?

**Soru 3.** Soru 3 ([Ders 4.5](0023-sfm-ve-colmap.html)): PnP problemi nedir? En az kaç eşleşme gerekir ve OpenCV'de hangi işlevle aykırı değere dayanıklı çözülür?

### Neden gerekli

Ders 4.3-4.5 klasik 3B hattını kurdu. Hat bir zincirdir: kalibrasyon, öznitelik, eşleme, esas matris, üçgenleme, demet ayarı, yoğun çok görüntülü stereo (MVS). Her halka bir öncekinin çıktısını girdi alır. Bir halka kırılırsa zincir kopar (DUST3R §1):

- **Kalibrasyon.** *K* bilinmezse esas matris kurulamaz (Ders 4.4). Kalibrasyon tahtayla ayrı bir iştir (Ders 4.3). Hazır fotoğraf kümesinde, internet görüntüsünde ya da yakınlaştırması değişen IP kamerada *K* yoktur ya da değişir.
- **Eşleme.** Dokusuz duvar, tekrarlı pencere, parlak yüzey ve büyük bakış açısı farkı eşleşmeyi bozar (Ders 4.3, 4.6). Eşleşme yoksa ne poz ne nokta vardır.
- **İlk değer.** Demet ayarı yerel bir eniyilemedir (Ders 4.5). İyi bir başlangıç çifti ve iyi bir ilk poz ister (Ders 4.5). Az görüntüde ya da küçük kamera hareketinde başlangıç bulunamaz; SfM hiç başlamaz.
- **Hata birikimi.** Her alt problem kusurlu çözülür; gürültü bir sonraki adıma geçer. Halkalar birbirine yardım etmez: yoğun geometri pozu düzeltmez.

DUSt3R (2023) zinciri tersine çevirir. Önce iki görüntüden doğrudan yoğun 3B geometri çıkar: her piksele bir 3B nokta. Kamera parametrelerini ondan *sonra*, basit eniyilemelerle okur: odak, göreli poz, derinlik, eşleşme. Ağın girdisinde *K* yoktur. Bu yüzden yöntemin adı "kalibrasyonsuz"dur. Bu derste kamera karesi yerine TUM RGB-D `fr1_xyz` kareleri kullanılır; iç parametre, derinlik ve yer gerçeği orada hazırdır ve sonucu ölçmeye yarar.

![Klasik 3B hattı ile DUSt3R hattının karşılaştırması](gorsel/k2-sek-01.png)

*Şekil 1. Üstte klasik hat: her halka bir öncekinin çıktısını ister; turuncu halkalar en sık kırılanlardır (DUST3R §1). Altta DUSt3R: ağ kalibrasyonsuz iki görüntüden iki nokta haritası ve iki güven haritası üretir; kamera parametreleri ve derinlik bu çıktıdan basit eniyilemelerle okunur (DUST3R §3.3).*

### Sezgi

Bir fotoğrafa bakan insan sahnenin kabaca 3B biçimini görür. Masa düzdür, monitör masanın arkasındadır, duvar daha uzaktadır. Bunu kalibrasyonsuz yapar. Doku, gölge, perspektif çizgileri ve nesne bilgisi yeter. İkinci bir fotoğraf gelince belirsizlik azalır: iki bakış açısı arasındaki fark üçgenlemeye izin verir.

DUSt3R bu yeteneği bir ağa öğretir. Ağın çıktısı bir "nokta haritası"dır: görüntü 1'in her pikseline ve görüntü 2'nin her pikseline birer 3B nokta. İki haritanın noktaları da *aynı* çerçevededir: birinci kameranın çerçevesi. Böylece çıktı tek başına üç şeyi taşır: (1) sahnenin geometrisi, (2) pikselden 3B noktaya ilişki, (3) iki bakış açısı arasındaki ilişki. Kamera parametresi çıktıda yazılı değildir; ama çıktıdan okunur. Örnek: birinci kameranın merkezi orijindedir; bir pikselin noktası (*x*, *y*, *z*) ise piksel ışını bu noktadan geçer; bütün piksellerin ışınlarına en iyi oturan odak uzaklığı *K*'yi verir.

İkinci sezgi ağın kendi kararını tartmasıdır. Gökyüzü, cam, ayna, tek görüntüde görünen bölge zordur. Ağ her piksel için bir güven *C* de üretir. Eğitimde güven ile hata çarpılır, −*α* ln *C* terimi güveni yukarı çeker. Sonuç: ağ kolay pikselde güveni yükseltir, zor pikselde düşürür. Kimse güven etiketi vermez; güven kayıptan kendiliğinden çıkar.

Üçüncü sezgi çok görüntüdür. Ağ yalnız çift görür. On görüntüde 45 çift vardır ve her çift kendi çerçevesinde, kendi ölçeğinde çıktı verir. Küresel hizalama her çifte bir katı dönüşüm ve ölçek bulur; bütün nokta haritalarını tek bir dünya çerçevesinde üst üste oturtur. Bu demet ayarına benzer; fark, hatanın piksel izdüşümünde değil 3B uzayda ölçülmesidir.

### Matematik: adım adım

Gösterim. Görüntü `I^n ∈ ℝ^(W×H×3)`, *n* = 1, 2. Piksel dizini (*i*, *j*), *i* yatay, *j* dikey. Derinlik haritası *D*. Dünyadan kameraya poz `P_n = [R_n|t_n] ∈ ℝ^(3×4)`; *P*ₙ⁻¹ aynı dönüşümün 4×4 homojen biçiminin tersidir. *h*(*x*, *y*, *z*) = (*x*, *y*, *z*, 1) homojenleştirme. Nokta haritası `X^(n,m)`: görüntü *n*'nin noktaları, kamera *m*'nin çerçevesinde. Güven `C^(n,m)`. Çözücü blok sayısı *M* (makale *B* yazar; dizinin kuralı blok sayısına *M* der). Kayıp *L*. ln doğal logaritmadır (makale log yazar). Kaynak: DUSt3R makalesi (DUST3R), denklem numaraları makalenindir; ayrıca Szeliski (SZ) ve resmî depo.

#### 1. Dikkat ve ViT: tek paragraf hatırlatma

Dikkat formülü Ders 4.6, 4.1. bölümdedir: Attention(*Q*, *K*, *V*) = softmax(*QK*ᵀ/√(*d*ₖ))*V*. Görü dönüştürücüsü (vision transformer, ViT) görüntüyü 16×16 piksellik yamalara böler. Her yama düzleştirilir ve doğrusal bir katmanla *d* boyutlu bir belirtece (token) çevrilir. 512×384 görüntüde 32×24 = 768 belirteç çıkar. Belirteçlere konum bilgisi eklenir; DUSt3R'da bu, dönen (rotary) 2B konum kodlamasıdır (RoPE; Ders 4.6, 4.2. bölümdeki fikrin 2B biçimi). Sonra *M* blok art arda gelir. Her blok: öz-dikkat, sonra iki katmanlı MLP; her ikisinin çevresinde artık bağlantı (residual connection) ve katman normalizasyonu. Çapraz dikkatli çözücü bloğunda öz-dikkat ile MLP arasına bir çapraz dikkat girer: sorgu bir görüntünün belirteçleri, anahtar ve değer öteki görüntünün belirteçleridir. Burada ViT ve dikkat kara kutu olarak kullanılır; türetme [Aşama 5, Ders 0008](../../asama-5/lessons/0008-oz-dikkat-ve-vit.html)'dedir. Tek akılda tutulacak sayı: öz-dikkat maliyeti belirteç sayısının karesiyle büyür; belirteç sayısı piksel sayısıyla doğrusal büyür.

#### 2. Klasik hattın kırılgan halkaları

"Neden gerekli" bölümündeki dört madde ve Şekil 1 bu bölümün özetidir. Matematik dilinde: klasik hat, *K*'yi, eşleşmeleri ve ilk pozu *girdi* varsayar. Yoğun MVS'nin üçgenlemesi *K*, *R*, *t* olmadan tanımsızdır. Bu üç girdiden biri yanlışsa sonraki bütün adımlar bu yanlışı taşır. DUSt3R bu üçünü de çıktıya taşır: ağ yalnız RGB alır (DUST3R §1, §3.1).

#### 3. Nokta haritası

**Tanım** (DUST3R §3). Nokta haritası, 3B noktaların yoğun 2B alanıdır: `X ∈ ℝ^(W×H×3)`. Görüntüyle bire bir eşlenir: `I_(i,j) ↔ X_(i,j)`. Varsayım: her kamera ışını tek bir 3B noktaya çarpar (yarı saydam yüzey yok sayılır).

**Derinlikten nokta haritası.** Delikli kamera (Ders 4.1, Konu 1): kamera çerçevesindeki (*x*, *y*, *z*) noktası *u* = *f*ₓ*x*/*z* + *c*ₓ, `v = f_y y/z + c_y` pikseline düşer (SZ §2.1.5). Tersini kur. Piksel (*i*, *j*) ve derinliği `D_(i,j) = z` bilinsin:

![Türetme kartı: 3. Nokta haritası](gorsel/k2-tur-01.png)

*Türetme kartı: Nokta haritası (adımlar numaralı).*

Son satırdan iki şey okunur. (a) *X*'in *z* bileşeni derinlik haritasıdır; derinlik geri okunur (11. bölüm). (b) *x*/*z* = (*i* − *c*ₓ)/*f*; yani *f*, nokta haritasına gömülüdür (9. bölüm).

**Çerçeve değiştirme** (DUST3R (1)). *X*ⁿ kamera *n*'nin çerçevesinde olsun. Önce dünyaya geç: *P*ₙ⁻¹*h*(*X*ⁿ) (kamera → dünya). Sonra kamera *m*'ye geç: *P*ₘ (dünya → kamera *m*). Birleşik:

![Formül: X^{n,m} = P_m P_n^{-1}\, h(X^n). \tag{DUST3R 1}](gorsel/k2-form-01.png)

*P*ₘ*P*ₙ⁻¹ bir katı dönüşümdür (dönme + öteleme). Özel durum *m* = *n*: `X^(n,n) = X^n`. DUSt3R'ın iki çıktısı `X^(1,1)` ve `X^(2,1)`'dir: ikisi de kamera 1'in çerçevesinde.

**Neden derinlik yerine nokta haritası?** Derinlik haritası yalnız *K* ile 3B'ye döner. İki görüntünün derinlikleri ayrıca göreli poz ister. Nokta haritası bu iki bilgiyi taşır ama hiçbirini açıkça parametrelemez. Ağ fiziksel kamera modeline zorlanmaz (DUST3R §3.1, "Discussion"): çıktı bir delikli kameraya tam uymayabilir. Bu, regresyonu kolaylaştırır; bedeli, kamera parametresinin sonradan bir eniyilemeyle okunmasıdır.

#### 4. DUSt3R mimarisi

Ağ *F* iki RGB görüntü alır ve dört çıktı verir (DUST3R §3.1, Şekil 2): `F(I^1, I^2) = (X^(1,1), C^(1,1), X^(2,1), C^(2,1))`, `X ∈ ℝ^(W×H×3)`, `C ∈ ℝ^(W×H)`. Adımlar:

![Türetme kartı: 4. DUSt3R mimarisi](gorsel/k2-tur-02.png)

*Türetme kartı: DUSt3R mimarisi (adımlar numaralı).*

**Asimetri.** Dal 1'in çıktısı kendi çerçevesindedir; dal 2'nin çıktısı *öteki* kameranın çerçevesindedir. Bu yüzden *F*(*I*¹, *I*²) ≠ *F*(*I*², *I*¹). Eğitimde her çift iki sırayla da verilir (DUST3R Ek F.1); çıkarımda da iki sıra koşulur (simetrik çift).

**Boyutlar** (DUST3R §4 "Training details"; resmî model, kodun 5. bölümü yazdırır). Kodlayıcı ViT-Large, çözücü ViT-Base, başlık DPT. Ağırlıklar CroCo ön eğitiminden başlar. CroCo (Cross-View Completion), MAE'den esinli bir ön eğitimdir: bir görüntünün maskelenmiş yamaları öteki görüntüye bakılarak tamamlanır (maskeli otokodlayıcı [Aşama 5, Ders 0012](../../asama-5/lessons/0012-maskeli-otokodlayici-mae.html)). Eğitim 8 veri kümesinden 8,5 milyon çifttir; önce 224×224, sonra büyük kenarı 512 piksel olan çeşitli en-boy oranları (DUST3R Tablo 7: 512×384, 512×336, 512×288, 512×256, 512×160). AdamW, öğrenme oranı 10⁻⁴, ağırlık sönümü 0,05, kosinüs takvimi.

![DUSt3R ağ mimarisi: paylaşılan kodlayıcı, çapraz dikkatli iki çözücü, iki başlık](gorsel/k2-sek-02.png)

*Şekil 2. DUSt3R ağı (DUST3R Şekil 2'den uyarlandı). İki görüntü aynı ViT kodlayıcıdan ayrı ayrı geçer. İki çözücü her blokta öz-dikkat, çapraz dikkat ve MLP uygular; çapraz dikkat iki dal arasında sürekli bilgi taşır. İki DPT başlığı nokta haritası ve güven üretir; iki nokta haritası da kamera 1'in çerçevesindedir.*

#### 5. Eğitim kaybı: ölçeği normalleştirilmiş 3B regresyon

Yer gerçeği nokta haritaları `X̄^(1,1), X̄^(2,1)`, DUST3R (1) ile yer gerçeği derinlik ve pozdan kurulur. `D^v`: görüntü *v*'de yer gerçeğinin tanımlı olduğu pikseller.

**Ölçek sorunu.** Tek ya da iki kalibrasyonsuz görüntüden mutlak ölçek bulunamaz: sahneyi ve kameraları aynı *λ* ile büyütmek bütün pikselleri değiştirmez (Ders 4.4, ölçek belirsizliği). Ağ ancak ölçeğe kadar doğru olabilir. Kayıp bu yüzden ölçekten bağımsız kurulur.

**Ölçek çarpanı** (DUST3R (3)): bütün geçerli noktaların orijine ortalama uzaklığı,

![Formül: \mathrm{norm}(X^1, X^2) = \frac{1}{|\mathcal D^1| + |\mathcal D^2|}\sum_{v\in\{1,2\}}\sum_{i\in\mathcal D^v}\|X^v_i\|. \tag{DUST3R 3}](gorsel/k2-form-02.png)

`z = norm(X^(1,1), X^(2,1))`, `z̄ = norm(X̄^(1,1), X̄^(2,1))`. Orijin kamera 1'in merkezidir. Piksel başına regresyon kaybı (DUST3R (2)):

![Formül: \ell_{\text{regr}}(v, i) = \left\|\frac{1}{z}X^{v,1}_i - \frac{1}{\bar z}\bar X^{v,1}_i\right\|. \tag{DUST3R 2}](gorsel/k2-form-03.png)

**Önerme.** Tahmin, yer gerçeğinin bir *λ* > 0 katıysa (*X* = *λX̄*), kayıp sıfırdır.

**İspat.** Normun pozitif homojenliği: ‖*λx*‖ = *λ*‖*x*‖. (3)'e koy: *z* = norm(*λX̄*¹, *λX̄*²) = *λ* *z̄*. (2)'ye koy: `X_i^(v,1)/z = λX̄_i^(v,1)/(λz̄) = X̄_i^(v,1)/z̄`. Fark sıfırdır. ∎

Yorum: ağ ölçeği serbest seçer; yalnız şekil ve iki görüntünün göreli konumu cezalandırılır. Ölçek iki haritada *ortak*tır: *z* iki görüntünün noktalarından birlikte hesaplanır. Bu yüzden `X^(1,1)` ile `X^(2,1)` aynı ölçektedir; iki ayrı çağrının ((*I*¹, *I*²) ve (*I*², *I*¹)) ölçekleri ise farklıdır. Göreli pozda bu ölçek farkı Procrustes'in *σ*'sıyla emilir (10. bölüm).

Bedel: tek bir noktanın büyük hatası *z*'yi değiştirir ve bütün noktaların normalleştirilmiş konumunu kaydırır. Elle örnek bunu sayıyla gösterir.

#### 6. Güven ağırlıklı kayıp ve güvenin rolü

Varsayım gerçekte bozulur: gökyüzünün, camın noktası iyi tanımlı değildir; bazı pikseller doğası gereği zordur. Ağ her piksel için bir güven `C_i^(v,1)` üretir. Son kayıp (DUST3R (4)):

![Formül: L_{\text{conf}} = \sum_{v\in\{1,2\}}\sum_{i\in\mathcal D^v} C^{v,1}_i\,\ell_{\text{regr}}(v, i) - \alpha\ln C^{v,1}_i. \tag{DUST3R 4}](gorsel/k2-form-04.png)

Güven kesin pozitif ve 1'den büyük kurulur: *C* = 1 + exp *C̃* > 1, *C̃* ağın ham çıktısıdır (DUST3R §3.2). Resmî kod aynı biçimi kullanır (`conf_mode=('exp', 1, inf)`: *C* = 1 + *e*ˣ) ve eğitim komutunda *α* = 0,2'dir (`ConfLoss(..., alpha=0.2)`, depo README'si).

**Önerme.** Bir pikselde `ℓ = ℓ_(regr) > 0` sabit tutulsun. *g*(*C*) = *C*ℓ − *α* ln *C* fonksiyonunun *C* ≥ 1 üzerindeki en küçüğü *C*\* = max(1, *α*/ℓ)'dir. En küçük değer

![Formül: g(C^*) = \begin{cases} \alpha\big(1 + \ln(\ell/\alpha)\big), & \ell < \alpha, \\ \ell, & \ell \ge \alpha. \end{cases}](gorsel/k2-form-05.png)

**İspat.**

![Türetme kartı: 6. Güven ağırlıklı kayıp ve güvenin rolü](gorsel/k2-tur-03.png)

*Türetme kartı: Güven ağırlıklı kayıp ve güvenin rolü (adımlar numaralı).*

**Güven teriminin rolü.** Önermeden üç sonuç çıkar.

- **Güven hatayı öğrenir.** En iyi güven hatayla ters orantılıdır: *C*\* = *α*/ℓ. Güven etiketi gerekmez; ağ kendi beklenen hatasını kestirmeyi öğrenir. Bu yüzden çıkarımda *C* bir kalite haritasıdır: düşük *C* pikselleri süzülür.
- **Kolay pikselde daha sert ceza.** *C* sabitken ∂*L*/∂ℓ = *C*. Güveni yüksek pikselde hatanın gradyanı büyüktür: ağ "eminim" dediği yerde daha doğru olmaya zorlanır. Etkin kayıp *α* ln ℓ biçimindedir (ℓ < *α*): küçük hatalarda göreli iyileşmeyi ödüllendirir.
- **Zor bölgeden kaçış yok.** *C* ≥ 1 olduğundan ağırlık 1'in altına inemez; ℓ ≥ *α* için kayıp düz ℓ'ye döner. Ağ zor bölgeyi "güven 0" diyerek yok sayamaz. Makale bunu "zor bölgede, ör. yalnız bir görüntünün gördüğü yerde, ağı tahmin yapmaya zorlar" diye özetler (DUST3R §3.2).

−*α* ln *C* terimi olmasaydı *C*'yi küçültmek her zaman kaybı azaltırdı ve güven alt sınırına çökerdi. *α* bu iki kuvvetin dengesini kurar: *α* büyüdükçe en iyi güven büyür.

**Nokta başlığının çıktısı.** Resmî kodda nokta da bir parametrelemeyle çıkar (`depth_mode=('exp', -inf, inf)`): ham vektör *x̃* için `X = (x̃/‖x̃‖) (e^(‖x̃‖) − 1)`. Yön ham vektörden, uzaklık *e*ᵈ − 1 ile gelir; uzak noktalar küçük ham değerle temsil edilir. Bu bir uygulama ayrıntısıdır; makalede yazılı değildir.

#### 7. Nokta eşleme

İki haritada aynı 3B noktaya düşen pikseller eşleşmedir (DUST3R §3.3). `X^(1,1)` ve `X^(2,1)` aynı çerçevededir; 3B uzayda en yakın komşu aranır. Hata azaltmak için karşılıklı eşleşmeler tutulur:

![Formül: \mathcal M^{1,2} = \{(i, j) \mid i = \mathrm{NN}^{1,2}_1(j),\; j = \mathrm{NN}^{2,1}_1(i)\}, \qquad \mathrm{NN}^{n,m}_k(i) = \arg\min_{j}\|X^{n,k}_j - X^{m,k}_i\|.](gorsel/k2-form-06.png)

Bu eşleşmeler regresyondan gelir; duyarlığı sınırlıdır. Konu 3 (MASt3R) eşleme için ayrı bir başlık ekler.

#### 8. Nokta haritasından derinlik haritası

3. bölümün sonucu: `X_(i,j)^(1,1) = ((i − c_x)D/f, (j − c_y)D/f, D)`. Derinlik doğrudan üçüncü bileşendir: `D_(i,j)^1 = X_(i,j,2)^(1,1)` (DUST3R §4.3, "depth prediction is simply the z coordinate"). Görüntü 2'nin derinliği için `X^(2,1)`'in *z*'si kullanılamaz: o, kamera 1'e göre derinliktir. İki yol var: (a) ters çağrı *F*(*I*², *I*¹)'in `X^(2,2)`'sinin *z*'si; (b) göreli pozla `X^(2,1)`'i kamera 2'ye taşımak. Tek görüntüde derinlik için aynı görüntü iki kez verilir: *F*(*I*, *I*). Derinlik ölçeğe kadardır: metreye çevirmek için bir ölçek gerekir; değerlendirmede tahmin ve yer gerçeğinin medyanları eşitlenir (DUST3R §4.4).

#### 9. Nokta haritasından odak uzaklığı kestirimi

**Problem** (DUST3R §3.3). `X^(1,1)` kamera 1'in çerçevesindedir; delikli kameraya uyuyorsa her piksel (*i*, *j*) için `(i − c_x, j − c_y) = f (x/z, y/z)`. Varsayım: ana nokta görüntü merkezinde, pikseller kare. Tek bilinmeyen *f*:

![Formül: f^*_1 = \arg\min_{f}\sum_{i=0}^{W}\sum_{j=0}^{H} C^{1,1}_{i,j}\left\|(i', j') - f\,\frac{(X^{1,1}_{i,j,0},\, X^{1,1}_{i,j,1})}{X^{1,1}_{i,j,2}}\right\|, \qquad i' = i - \tfrac{W}{2},\; j' = j - \tfrac{H}{2}.](gorsel/k2-form-07.png)

Kısa yazım: *p*ₖ = (*i*′, *j*′), *q*ₖ = (*x*/*z*, *y*/*z*), ağırlık *w*ₖ = *C*ₖ, *r*ₖ(*f*) = ‖*p*ₖ − *fq*ₖ‖. Amaç Φ(*f*) = Σₖ *w*ₖ*r*ₖ(*f*). Normun karesi alınmamıştır: amaç L1 türü, aykırıya dayanıklıdır.

**Adım 1: L2 kapalı biçim (başlangıç).** Kare amaç Σₖ *w*ₖ*r*ₖ² = Σₖ *w*ₖ(*p*ₖᵀ*p*ₖ − 2*f* *p*ₖᵀ*q*ₖ + *f*²*q*ₖᵀ*q*ₖ). *f*'ye göre türev sıfır: −2 Σ *w*ₖ*p*ₖᵀ*q*ₖ + 2*f* Σ *w*ₖ*q*ₖᵀ*q*ₖ = 0:

![Formül: f_0 = \frac{\sum_k w_k\,p_k^\top q_k}{\sum_k w_k\,q_k^\top q_k}.](gorsel/k2-form-08.png)

**Adım 2: Weiszfeld yinelemesi.** Φ'nin türevi (zincir kuralı, ∂*r*ₖ/∂*f* = −(*p*ₖ − *fq*ₖ)ᵀ*q*ₖ/*r*ₖ): Φ′(*f*) = −Σₖ *w*ₖ(*p*ₖᵀ*q*ₖ − *f* *q*ₖᵀ*q*ₖ)/*r*ₖ. Sıfıra eşitle; *r*ₖ'yi bir önceki *f*⁽ᵗ⁾'de sabit tut, *a*ₖ = *w*ₖ/*r*ₖ(*f*⁽ᵗ⁾):

![Formül: f^{(t+1)} = \frac{\sum_k a_k\,p_k^\top q_k}{\sum_k a_k\,q_k^\top q_k}, \qquad a_k = \frac{w_k}{r_k(f^{(t)})}.](gorsel/k2-form-09.png)

Bu, ağırlığı her adımda yenilenen ağırlıklı en küçük karelerdir (IRLS). Büyük artıklı nokta (aykırı) küçük ağırlık alır. Makale Weiszfeld algoritmasını anar (DUST3R §3.3, kaynak [88]); resmî kod 10 yineleme yapar (`estimate_focal_knowing_depth(..., focal_mode='weiszfeld')`; kodda *w*ₖ = 1).

**Önerme.** Bütün *r*ₖ(*f*⁽ᵗ⁾) > 0 ise Φ(*f*⁽ᵗ⁺¹⁾) ≤ Φ(*f*⁽ᵗ⁾).

**İspat** (büyütme-küçültme, majorization). *r*, *r*₀ > 0 için (*r* − *r*₀)² ≥ 0 açılırsa *r*² + *r*₀² ≥ 2*rr*₀, yani *r* ≤ *r*²/2*r*₀ + *r*₀/2; eşitlik *r* = *r*₀'da. Yardımcı fonksiyon:

![Formül: \Psi(f) = \sum_k w_k\left(\frac{r_k(f)^2}{2r_k(f^{(t)})} + \frac{r_k(f^{(t)})}{2}\right).](gorsel/k2-form-10.png)

![Türetme kartı: 9. Nokta haritasından odak uzaklığı kestirimi](gorsel/k2-tur-04.png)

*Türetme kartı: Nokta haritasından odak uzaklığı kestirimi (adımlar numaralı).*

Resmî kod, bir *r*ₖ = 0 bölmesine karşı *r*ₖ'yi 10⁻⁸'de kırpar. İkinci kameranın odağı için ters çağrının `X^(2,2)`'si kullanılır. Görüş alanı Ders 4.1, Konu 1'deki ilişkiyle okunur: FOVₓ = 2 arctan(*W*/(2*f*)).

#### 10. Göreli poz: Procrustes hizalaması ve PnP

**Fikir** (DUST3R §3.3). *F*(*I*¹, *I*²) görüntü 1'in noktalarını kamera 1'de verir: `X^(1,1)`. Ters çağrı *F*(*I*², *I*¹) aynı piksellerin noktalarını kamera 2'de verir: `X^(1,2)`. Aynı fiziksel nokta iki çerçevede: DUST3R (1)'e göre aralarında bir katı dönüşüm, iki çağrının ölçek farkı yüzünden de bir ölçek vardır. Bu dönüşüm tam aranan göreli pozdur (kamera 1 → kamera 2). Makalenin yazımı:

![Formül: R^*, t^* = \arg\min_{\sigma, R, t}\sum_i C^{1,1}_i C^{1,2}_i\left\|\sigma(RX^{1,1}_i + t) - X^{1,2}_i\right\|^2.](gorsel/k2-form-11.png)

*σ*(*Ra* + *t*) = *σRa* + *σt*; *t*′ = *σt* yazınca problem aşağıdaki standart biçime döner.

**Ağırlıklı benzerlik Procrustes'i.** Karşılıklı noktalar `a_k, b_k ∈ ℝ³`, ağırlık *w*ₖ ≥ 0, *W* = Σₖ *w*ₖ. Amaç:

![Formül: E(s, R, t) = \sum_k w_k\|sRa_k + t - b_k\|^2, \qquad s > 0,\; R \in SO(3).](gorsel/k2-form-12.png)

SZ §6.1.5 bunun katı biçimini (*s* = 1, (6.31)) mutlak yönelim (absolute orientation) diye adlandırır ve SVD çözümünü verir (6.32). Burada ölçekli ve ağırlıklı biçimi adım adım türetiyoruz.

![Türetme kartı: 10. Göreli poz: Procrustes hizalaması ve PnP](gorsel/k2-tur-05.png)

*Türetme kartı: Göreli poz: Procrustes hizalaması ve PnP (adımlar numaralı, sonuç kutusu en altta).*

**Zayıflık ve PnP.** Procrustes kare hatayı en küçük yapar; tek bir uzak aykırı nokta sonucu çeker (makale: "gürültüye ve aykırıya duyarlı", DUST3R §3.3). Ağırlık `C^(1,1) C^(1,2)` bunu kısmen azaltır. Daha sağlam yol RANSAC ile PnP'dir (Ders 4.5): `X^(2,1)` görüntü 2'nin piksellerinin kamera 1'deki 3B noktalarıdır; görüntü 2'nin piksel koordinatları da bilinir; *K*₂, `X^(2,2)`'den 9. bölümle kestirilir. PnP'nin verdiği (*R*, *t*), kamera 1 çerçevesindeki noktayı kamera 2'ye taşır: aynı göreli poz. Ölçek: PnP'nin *t*'si `X^(2,1)`'in ölçeğindedir; metre değildir.

**Üçüncü yol** klasik hattır: 7. bölümün eşleşmeleri + 9. bölümün *K*'si + esas matris + `recoverPose` (Ders 4.4; DUST3R §3.3'te de anılır). Kod üç yolu da yer gerçeğiyle ölçer.

#### 11. Çok görüntü: küresel hizalama

**Çift çizgesi** (DUST3R §3.4). *N* görüntü {*I*¹, …, *I*ᴺ} bir çizgenin düğümleridir: `G(V, E)`. Kenar `e = (n, m) ∈ E`, iki görüntünün ortak içerik gördüğünü söyler. Kenarlar ya görüntü erişimiyle (image retrieval) seçilir ya da bütün çiftler ağdan geçirilir ve ortalama güveni düşük çiftler atılır.

**Değişkenler.** Her kenar *e* = (*n*, *m*) için ağ `X^(n,e): = X^(n,n)` ve `X^(m,e): = X^(m,n)` verir (ikisi de kamera *n*'nin çerçevesinde, kendi ölçeğinde) ve güvenleri `C^(n,e), C^(m,e)`. Aranan: dünya çerçevesinde her görüntünün nokta haritası `χ^n ∈ ℝ^(W×H×3)`; her kenar için bir katı poz *P*ₑ ve ölçek *σ*ₑ > 0. Amaç (DUST3R (5)):

![Formül: \chi^* = \arg\min_{\chi, P, \sigma}\sum_{e\in\mathcal E}\sum_{v\in e}\sum_{i=1}^{HW} C^{v,e}_i\left\|\chi^v_i - \sigma_eP_eX^{v,e}_i\right\|. \tag{DUST3R 5}](gorsel/k2-form-13.png)

Okunuşu: kenar *e*'nin iki nokta haritası aynı çerçevededir; öyleyse *tek* bir (*σ*ₑ, *P*ₑ) ikisini birden dünyaya taşımalıdır. Taşınan noktalar dünya haritasıyla örtüşmelidir. Bir görüntü birçok kenarda yer alır; *χ*ⁿ bütün bu kenarların ortak uzlaşısıdır.

**Sıfır çözümü.** Bütün *σ*ₑ = 0 ve *χ* = 0 seçilirse amaç sıfırdır: anlamsız en küçük. Kısıt ∏ₑ *σ*ₑ = 1 bunu engeller (DUST3R §3.4).

**Kameraları geri alma.** *χ* serbest bırakılmaz; delikli kamera modeline bağlanır: `χ_(i,j)^n: = P_n^(−1) h(K_n^(−1)[iD_(i,j)^n; jD_(i,j)^n; D_(i,j)^n])`. Bilinmeyenler artık görüntü başına poz *P*ₙ, iç parametre *K*ₙ ve derinlik haritası *D*ⁿ'dir. Eniyileme bitince kameralar ve derinlikler doğrudan okunur. Aynı kamerayla çekilmiş videoda bile *K*ₙ'ler ayrı ayrı eniyilenir (DUST3R Ek B).

**Demet ayarıyla fark.** Demet ayarı 2B yeniden izdüşüm hatasını en küçük yapar (Ders 4.5). Burada hata 3B'dedir ve eşleşme gerekmez: piksel-nokta ilişkisi nokta haritasında hazırdır. Makaleye göre birkaç yüz gradyan adımında, standart GPU'da saniyeler içinde yakınsar (DUST3R §3.4, "Discussion").

**Resmî koddaki biçim** (`cloud_opt/base_opt.py`, `optimizer.py`). (a) Ağırlık *C* yerine ln *C*'dir (`conf='log'`); *C* > 1 olduğundan ln *C* > 0. (b) Uzaklık kare alınmamış normdur (`dist='l1'`: ‖*a* − *b*‖); her kenarın kaybı piksel ortalamasıdır, toplam kenar sayısına bölünür. (c) ∏ *σ*ₑ = 1 yerine log ölçeklerin ortalaması sabitlenir (`base_scale=0.5`). (d) Başlangıç: en büyük güvenli kenarlardan kurulan en küçük kapsayan ağaç (minimum spanning tree); ağaç boyunca her yeni görüntü Procrustes ile (`roma.rigid_points_registration`) yerleştirilir, odak 9. bölümle, eksik pozlar PnP ile bulunur. (e) Adam, öğrenme oranı 0,01, 300 adım, kosinüs takvimi (README örneği).

**Maliyet çift sayısıyla büyür.**

![Türetme kartı: 11. Çok görüntü: küresel hizalama](gorsel/k2-tur-06.png)

*Türetme kartı: Çok görüntü: küresel hizalama (adımlar numaralı).*

Yani *N* iki katına çıkınca çıkarım, bellek ve adım maliyeti yaklaşık dört katına çıkar. Çare seyrek çizgedir: kayan pencere (`swin`), logaritmik pencere (`logwin`) ya da görüntü erişimiyle seçilen komşular (`make_pairs`). Kenar sayısı *O*(*N*)'e iner. MASt3R-SfM ve VGGT bu sorunu farklı yollarla çözer (Konu 3-4).

![Küresel hizalama: kenar başına poz ve ölçek, görüntü başına dünya nokta haritası](gorsel/k2-sek-03.png)

*Şekil 3. Küresel hizalama (DUST3R §3.4, (5)). Solda dört görüntünün tam çift çizgesi: altı kenar, on iki ağ geçişi. Sağda bir kenarın işlenişi: kenarın iki nokta haritası aynı çerçevede olduğundan tek bir ölçek ve poz ikisini birden dünyaya taşır; hata dünya nokta haritası *χ* ile 3B'de ölçülür. Görüntü başına poz, iç parametre ve derinlik *χ*'yi delikli kamera modeline bağlar.*

#### 12. Zayıf yönler

- **Çözünürlük (512).** Ağ büyük kenarı 512 piksel olan görüntülerle eğitildi (DUST3R §4, Tablo 7). 640×480 TUM karesi 512×384'e küçülür; 4K kamera karesi 7,5 kat küçülür ve ince ayrıntı kaybolur. Çözünürlüğü artırmak belirteç sayısını artırır: *T* = *HW*/256; öz-dikkat *O*(*T*²). Büyük kenar 1024'e çıkarsa *T* 4 kat, dikkat maliyeti 16 kat olur; ağ da o çözünürlükte eğitilmemiştir. Regresyon tabanlı nokta, alt piksel üçgenlemesi kadar duyarlı değildir (DUST3R §4.5).
- **Bellek.** Model büyüktür (kodun 5. bölümü parametre sayısını yazdırır). Küresel hizalama bütün çiftlerin yoğun çıktısını saklar; 11. bölümün hesabı: *N* = 100'de onlarca GB.
- **Dinamik nesne.** Eğitim verisi durağan sahnedir; küresel hizalama her kenara tek bir katı dönüşüm uygular. Yürüyen insan, geçen araç iki karede farklı yerdedir: tek katı dönüşüm ikisini birden açıklayamaz. Sonuç: hayalet noktalar, kaymış poz. Güven bu bölgeleri kısmen düşürür ama ayırmaz.
- **Metrik ölçek yok.** Kayıp ölçeği normalleştirir (5. bölüm); çıktı metre değildir. Metre için dışarıdan bir ölçü gerekir (bilinen bir uzaklık, derinlik algılayıcısı ya da metrik ölçekli MASt3R, Konu 3).
- **Kamera modeli.** Ana nokta merkezde ve kare piksel varsayılır (9. bölüm); lens bozulması modellenmez. Fıçı bozulmalı geniş açılı IP kamerada (Ders 4.1, Konu 2) nokta haritası delikli kameraya tam uymaz.
- **Lisans.** Kod CC BY-NC-SA 4.0'dır: ticari olmayan kullanım (depo LICENSE, README). Ağırlıklar için ayrıca eğitimde kullanılan veri kümelerinin ve temel ağırlıkların lisansları kabul edilir (README "Checkpoints"). Ticari bir IP kamera ürününde DUSt3R doğrudan kullanılamaz.

### Elle örnek: kayıp, güven, odak ve Procrustes küçük sayılarla

Dört alt örnek. Her ara sonuç yazılır. Kodun 1. bölümü aynı sayıları yazdırır (çıktıda nokta ondalık ayırıcıdır).

#### Adım 1: ölçek normalleştirmesi ve regresyon kaybı

Dört geçerli piksel: ilk ikisi görüntü 1'den, son ikisi görüntü 2'den. Yer gerçeği ve tahmin (ikisi de kamera 1'in çerçevesinde):

![Formül: \bar X = \begin{pmatrix} 0 & 0 & 2 \\ 0 & 3 & 4 \\ 3 & 0 & 4 \\ 0 & 0 & 4 \end{pmatrix}, \qquad X = \begin{pmatrix} 0 & 0 & 4 \\ 0 & 6 & 8 \\ 6 & 0 & 8 \\ 0 & 0 & 10 \end{pmatrix}.](gorsel/k2-form-14.png)

İlk üç satır yer gerçeğinin tam 2 katıdır. Dördüncü satır 2 kat olsaydı (0, 0, 8) olurdu; tahmin 10'dur: tek hatalı nokta.

- Normlar: ‖*X̄*ₖ‖ = 2, 5, 5, 4 (√(9 + 16) = 5). *z̄* = (2 + 5 + 5 + 4)/4 = 4.
- ‖*X*ₖ‖ = 4, 10, 10, 10. *z* = 34/4 = 8,5. Hatasız tahminde *z* 8 olurdu; tek nokta ortalamayı 8,5'e çekti.
- Normalleştirilmiş yer gerçeği *X̄*/*z̄*: (0, 0, 0,5), (0, 0,75, 1), (0,75, 0, 1), (0, 0, 1).
- Normalleştirilmiş tahmin *X*/*z*: 4/8,5 = 0,470588; 6/8,5 = 0,705882; 8/8,5 = 0,941176; 10/8,5 = 1,176471. Satırlar: (0, 0, 0,470588), (0, 0,705882, 0,941176), (0,705882, 0, 0,941176), (0, 0, 1,176471).
- ℓ₁ = |0,470588 − 0,5| = 0,029412.
- ℓ₂: fark (0; 0,044118; 0,058824); √(0,001946 + 0,003460) = √(0,005406) = 0,073529. ℓ₃ simetriden aynı: 0,073529.
- ℓ₄ = 1,176471 − 1 = 0,176471.

Gözlem: ilk üç nokta ölçeğe kadar kusursuzdu, yine de kayıpları sıfır değil. Tek bir hata *z*'yi değiştirdi; ortak ölçek bütün noktaları kaydırdı. 5. bölümün "bedel" cümlesi budur. Düz toplam Σ ℓ = 0,352941.

#### Adım 2: en iyi güven ve güvenli kayıp

*α* = 0,2 (resmî eğitim değeri). 6. bölümün önermesi: *C*\* = max(1, *α*/ℓ).

- ℓ₁ = 0,029412 < *α*: *C*\* = 0,2/0,029412 = 6,8. Kayıp *α*(1 + ln(ℓ/*α*)) = 0,2(1 + ln 0,147059) = 0,2(1 − 1,916923) = −0,183385.
- ℓ₂ = ℓ₃ = 0,073529: *C*\* = 2,72. ln(0,367647) = −1,000632. Kayıp 0,2(1 − 1,000632) = −0,000126.
- ℓ₄ = 0,176471: *C*\* = 0,2/0,176471 = 1,133333. ln(0,882353) = −0,125163. Kayıp 0,2(1 − 0,125163) = 0,174967.

Güven hatayla ters sıralanır: en doğru nokta 6,8, hatalı nokta 1,13. Kayıp negatif olabilir: −*α* ln *C* terimi bunu sağlar; önemli olan değeri değil gradyanıdır. Güvenli toplam −0,183385 − 2·0,000126 + 0,174967 = −0,008670. Hatalı noktanın payı 0,174967; düz toplamda payı 0,176471/0,352941 = %50 iken burada en büyük terim olarak kalır: ağ hatalı noktadan kaçamaz (*C* ≥ 1).

#### Adım 3: odak uzaklığı, L2 ve Weiszfeld

Üç piksel. Merkezlenmiş piksel *p*ₖ ve nokta haritasından *q*ₖ = (*x*/*z*, *y*/*z*):

![Formül: p = \begin{pmatrix} 2 & 1 \\ -2 & 2 \\ 4 & 0 \end{pmatrix}, \qquad q = \begin{pmatrix} 1 & 0{,}5 \\ -1 & 1 \\ 1 & 0 \end{pmatrix}, \qquad w_k = 1.](gorsel/k2-form-15.png)

İlk iki piksel *f* = 2'ye tam uyar: 2·(1; 0,5) = (2; 1), 2·(−1; 1) = (−2; 2). Üçüncü piksel aykırıdır: o *f* = 4 ister.

- İç çarpımlar: *p*ₖᵀ*q*ₖ = 2 + 0,5 = 2,5; 2 + 2 = 4; 4. Toplam 10,5. *q*ₖᵀ*q*ₖ = 1,25; 2; 1. Toplam 4,25.
- L2 başlangıç: *f*₀ = 10,5/4,25 = 2,470588. Aykırı, *f*'yi 2'den uzağa çekti.
- Artıklar *r*ₖ = ‖*p*ₖ − *f*₀*q*ₖ‖: ‖(−0,470588; − 0,235294)‖ = 0,526134; ‖(0,470588; − 0,470588)‖ = 0,665512; |4 − 2,470588| = 1,529412.
- Ağırlık *a*ₖ = 1/*r*ₖ: 1,900658; 1,502602; 0,653846. Aykırı en küçük ağırlığı aldı.
- Pay: 2,5·1,900658 + 4·1,502602 + 4·0,653846 = 4,751645 + 6,010408 + 2,615384 = 13,377437.
- Payda: 1,25·1,900658 + 2·1,502602 + 1·0,653846 = 2,375823 + 3,005204 + 0,653846 = 6,034873.
- *f*₁ = 13,377437/6,034873 = 2,216689. Sonraki adımlar: *f*₂ = 2,091576, *f*₃ = 2,037194; 30 adımda *f* = 2,000000.
- Amaç Φ(*f*) = Σₖ *r*ₖ: Φ(*f*₀) = 0,526134 + 0,665512 + 1,529412 = 2,721058; Φ(*f*₁) = 0,242266 + 0,306445 + 1,783311 = 2,332022; Φ(*f*₃) = 2,056991; Φ(2) = 0 + 0 + 2 = 2. Her adımda azalır: 9. bölümün önermesi.

Gözlem: L1 amaçlı Weiszfeld aykırıyı neredeyse tamamen yok saydı ve doğru odağa gitti. L2 kapalı biçim aykırının yönüne %23,5 kaydı.

#### Adım 4: Procrustes, tek SVD

Kaynak noktalar *a*ₖ ve hedef `b_k = s R_z a_k + t`; gerçek değerler *s* = 2, `R_z`: *z* ekseni çevresinde 90°, *t* = (1, 0, 0):

![Formül: A = \begin{pmatrix} 1 & 0 & 0 \\ 0 & 1 & 0 \\ 0 & 0 & 1 \\ -1 & -1 & -1 \end{pmatrix}, \quad R_z = \begin{pmatrix} 0 & -1 & 0 \\ 1 & 0 & 0 \\ 0 & 0 & 1 \end{pmatrix}, \quad B = \begin{pmatrix} 1 & 2 & 0 \\ -1 & 0 & 0 \\ 1 & 0 & 2 \\ 3 & -2 & -2 \end{pmatrix}.](gorsel/k2-form-16.png)

- *B*'nin satırı: `R_z (1, 0, 0) = (0, 1, 0)`; ×2 = (0, 2, 0); +*t* = (1, 2, 0). Öteki satırlar aynı yolla.
- Merkezler (*w*ₖ = 1): *μ*ₐ = (0, 0, 0); `μ_b = ((1 − 1 + 1 + 3)/4, (2 + 0 + 0 − 2)/4, (0 + 0 + 2 − 2)/4) = (1, 0, 0)`.
- Merkezlenmiş: *ã*ₖ = *a*ₖ; *b̃*ₖ: (0, 2, 0), (−2, 0, 0), (0, 0, 2), (2, −2, −2).
- *H* = Σₖ *b̃*ₖ*ã*ₖᵀ. Dört dış çarpımın toplamı:

![Formül: H = \begin{pmatrix} -2 & -4 & -2 \\ 4 & 2 & 2 \\ 2 & 2 & 4 \end{pmatrix}.](gorsel/k2-form-17.png)

Örnek: *H*₁₂ yalnız *k* = 2 (`b̃_(2,1) ã_(2,2) = −2·1`) ve *k* = 4 (2·(−1)) terimlerinden gelir: −4.

- SVD'yi elle bulmak için yapıyı kullan: `b̃_k = 2R_z ã_k`, öyleyse `H = 2R_z Σ_k ã_k ã_k^T = 2R_z (I + 1 1^T)`. *I* + **11**ᵀ'nin özdeğerleri: **1**/√3 yönünde 1 + 3 = 4, ona dik iki yönde 1 (Aşama 1, Ders 0002). Özvektör matrisi *Q* ile `H = (R_z Q) diag(8, 2, 2) Q^T`: `U = R_z Q`, *S* = diag(8, 2, 2), *V* = *Q*.
- `det(UV^T) = det R_z = 1`; düzeltme gerekmez, *D* = *I*. `R = UV^T = R_z QQ^T = R_z`.
- Σₐ = 1 + 1 + 1 + 3 = 6. *s* = tr(*S*)/Σₐ = (8 + 2 + 2)/6 = 2.
- `t = μ_b − sRμ_a = (1, 0, 0) − 0 = (1, 0, 0)`. Üç değişken de tam geri geldi.

Yansıma uyarısı: aynı noktaların aynası (*z* → −*z*) hedef olsaydı det(*UV*ᵀ) = −1 çıkardı ve düzeltmesiz formül bir dönme değil yansıma verirdi. Kodun 2. bölümü bu durumu ve düzeltmeyi gösterir.

### Kod: Procrustes, odak, resmî DUSt3R ve küresel hizalama

Dosya: `asama-4/kod/0030_dust3r_nokta_haritasi.py`. Ortam: `asama-4/.venv-gpu`; Python 3.12.10, PyTorch 2.15.0+cu132, NumPy 2.5.4, OpenCV 5.1.0, SciPy 1.18.1, roma 1.8.0, Matplotlib 3.11.2; GPU NVIDIA GeForce RTX 5070 Ti. Resmî depo `asama-4/veri/repolar/mast3r/dust3r` altındadır (MASt3R deposunun `dust3r` alt modülü); betik klasörü `sys.path`'e ekler, kurulum gerekmez. Ağırlık Hugging Face'teki resmî `naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt` deposundan ilk çalıştırmada iner (yaklaşık 2,2 GB). Çalıştırma: `python araclar/gpu_calistir.py asama-4/.venv-gpu/Scripts/python.exe asama-4/kod/0030_dust3r_nokta_haritasi.py` (tek GPU süreci; kilit ve bellek kapısı bekler). Tohum sabit (`np.random.default_rng(0)`, `torch.manual_seed(0)`, `cv2.setRNGSeed(0)`). Kamera karesi yerine TUM RGB-D `fr1_xyz` kareleri kullanılır: iç parametre, derinlik ve yer gerçeği orada hazırdır. Toplam çalışma 48,6 s; tepe GPU belleği 4,12 GB. Betik Türkçe çıktıyı UTF-8 yazar (`sys.stdout.reconfigure`); çıktıdaki sayılarda ondalık ayırıcı noktadır.

**Sabitler ve ortak işlevler.**

- `K_TUM`, `D_TUM`: TUM fr1 renk kamerasının iç parametreleri (640 × 480) ve bozulma katsayıları. DUSt3R girdisi 512 × 384'e küçülür (ölçek 0,8); bu yüzden gerçek odak 0,8×517,3 = 413,84 pikseldir. `MODEL_ADI`: resmî ağırlık adı.
- `procrustes(A, B, w, olcek)`: 10. bölümün kapalı biçimi. Ağırlıklı merkezler, *H* = Σᵢ *w*ᵢ*b̃*ᵢ*ã*ᵢᵀ, SVD, `d = ±1` ile yansıma düzeltmesi, ölçek *s* = tr(*SD*)/Σᵢ *w*ᵢ‖*ã*ᵢ‖², `t = μ_b − sRμ_a`.
- `odak_weiszfeld(p, q, w, yineleme)`: 9. bölüm. Önce L2 kapalı biçim *f*₀, sonra her yinelemede ağırlık *w*ᵢ/*r*ᵢ (`1e-8` tabanıyla sıfıra bölünme önlenir) ile yeniden ağırlıklı en küçük kareler. Geçmişi de döndürür: amacın her adımda azaldığı görülür.
- `aci_R` (arccos((tr*R* − 1)/2)), `aci_v` (iki vektör arası açı), `rodrigues` (Szeliski (2.34)): hata ölçütleri ve sentetik veri.
- `tum_listesi`, `quat_R`, `poz_gt`, `goreli_gt`, `tum_derinlik`: TUM listelerini okur; yer gerçeği dörtlüsünden dönme matrisi; en yakın zaman damgalı poz; kamera 1'den kamera 2'ye *X*₂ = *RX*₁ + *t*; en yakın zaman damgalı derinlik karesini metreye çevirir (PNG değeri bölü 5000).

**Bölümler.**

- `bolum_1`: elle örneğin dört adımı (ölçek normalleştirmesi, güven kaybı, Weiszfeld, Procrustes) aynı küçük sayılarla.
- `bolum_2`: Procrustes sentetik doğrulama (*n* = 500): gürültüsüz, *σ* = 0,01 gürültü, %20 aykırı (ağırlıksız ve ağırlıklı), `roma.rigid_points_registration` ile karşılaştırma, düzlemsel nokta ve ayna görüntüsünde yansıma düzeltmesi.
- `bolum_3`: *C*\* = max(1, *α*/ℓ) sayısal doğrulama: `minimize_scalar` ile *c*ℓ − *α* ln *c* en küçüklenir, kapalı biçimle karşılaştırılır.
- `bolum_4`: sentetik nokta haritasında (*f* = 50, %1 gürültü, %10 aykırı) L2, Weiszfeld ve resmî `estimate_focal_knowing_depth`.
- `model_yukle`, `cikarim`: resmî `AsymmetricCroCo3DStereo.from_pretrained`; parametre sayıları bileşen bileşen yazdırılır. `cikarim` resmî `load_images` (512) ve `inference` ile çalışır.
- `bolum_5`: TUM kare 0 ve 30. Simetrik çağrı: `(0, 1)` ve `(1, 0)`. `X11`, `X21` ilk çağrıdan; `X22`, `X12` ters çağrıdan okunur (üst simge: görüntü, kamera çerçevesi). Güven istatistiği, odak (resmî ve güven ağırlıklı), derinlik (medyan ölçek eşitlemesi, AbsRel, *δ* < 1,25), göreli poz: Procrustes ve PnP.
- `bolum_6`: Ders 4.4 hattı (SIFT, oran testi 0,8, bozulma giderme, `findEssentialMat`, `recoverPose`) ve DUSt3R ile açı farkı.
- `bolum_7`: 0, 10, …, 70. kareler. *N* = 2, 4, 8 için tam çizge, simetrik çiftler, çıkarım süresi ve küresel hizalama süresi (`torch.cuda.synchronize()` ile). Sekiz karede yörünge: kamera merkezleri yer gerçeğine Sim(3) Procrustes ile oturtulur, ATE (RMSE) ve kare 0'a göre dönme hatası.
- `sekil_nokta_haritasi`, `sekil_kuresel`: `kod/cikti/0030_nokta_haritasi.png` ve `0030_kuresel_hizalama.png`.

**Ana parça 1: ağırlıklı Procrustes (10. bölüm).**

```
def procrustes(A, B, w=None, olcek=True):
    """min_{s,R,t} sum_i w_i ||s R a_i + t - b_i||^2 (kapalı biçim, SVD).

    A, B: (n, 3) karşılıklı noktalar. w: (n,) negatif olmayan ağırlık.
    Döner: s (ölçek), R (3x3, det = +1), t (3,).
    """
    w = np.ones(len(A)) if w is None else np.asarray(w, float)
    mu_a = w @ A / w.sum()                          # ağırlıklı ağırlık merkezleri
    mu_b = w @ B / w.sum()
    Ac, Bc = A - mu_a, B - mu_b
    H = (Bc * w[:, None]).T @ Ac                    # sum_i w_i b~_i a~_i^T
    U, S, Vt = np.linalg.svd(H)
    d = 1.0 if np.linalg.det(U @ Vt) > 0 else -1.0  # yansıma düzeltmesi
    D = np.diag([1.0, 1.0, d])
    R = U @ D @ Vt
    s = float((S * np.diag(D)).sum() / (w @ (Ac ** 2).sum(1))) if olcek else 1.0
    t = mu_b - s * R @ mu_a
    return s, R, t
```

**Ana parça 2: odak, L2 başlangıcı ve Weiszfeld (9. bölüm).**

```
def odak_weiszfeld(p, q, w=None, yineleme=10):
    """f* = argmin_f sum_i w_i ||p_i - f q_i||. p: merkezlenmiş piksel (n,2), q = (x/z, y/z) (n,2).

    Önce L2 kapalı biçim; sonra yeniden ağırlıklı en küçük kareler (Weiszfeld).
    """
    w = np.ones(len(p)) if w is None else np.asarray(w, float)
    pq = (p * q).sum(1)
    qq = (q * q).sum(1)
    f = (w @ pq) / (w @ qq)
    gecmis = [f]
    for _ in range(yineleme):
        r = np.linalg.norm(p - f * q, axis=1)
        a = w / np.maximum(r, 1e-8)
        f = (a @ pq) / (a @ qq)
        gecmis.append(f)
    return f, gecmis
```

**Ana parça 3: göreli poz, Procrustes ve PnP (10. bölüm). Procrustes ağırlığı `C^(1,1) C^(1,2)`; PnP'de yalnız `C^(2,1) > 3` noktaları, *K*₂ kestirilen odaktan.**

```
    # (a) Procrustes: X11 -> X12, ağırlık C11 * C12 (DUST3R §3.3)
    s, R_p, t_p = procrustes(X11.reshape(-1, 3), X12.reshape(-1, 3), (C11 * C12).ravel())
    eR_p, et_p = aci_R(R_p.T @ R_gt), aci_v(t_p, t_gt)
    print(f"(a) Procrustes: s = {s:.4f}, dönme {aci_R(R_p):.3f} der; dönme hatası {eR_p:.3f} der, "
          f"öteleme yönü hatası {et_p:.2f} der")
    # (b) PnP-RANSAC: X21 (kamera 1 çerçevesinde) ile görüntü 2'nin pikselleri, odak f2
    K2 = np.array([[f2, 0, W / 2], [0, f2, H / 2], [0, 0, 1]])
    maske = C21 > 3
    piks = np.stack([x, y], -1).astype(np.float64)
    tamam, rvec, tvec, ic = cv2.solvePnPRansac(X21[maske], piks[maske], K2, None, iterationsCount=100,
                                               reprojectionError=5.0, flags=cv2.SOLVEPNP_SQPNP)
    R_n = cv2.Rodrigues(rvec)[0]
```

**Ana parça 4: Ders 4.4 hattı, karşılaştırma tabanı.**

```
    E, mk = cv2.findEssentialMat(u0, u1, K_TUM, cv2.RANSAC, 0.999, 1.0)
    n, R_e, t_e, _ = cv2.recoverPose(E, u0, u1, K_TUM, mask=mk.copy())
```

**Ana parça 5: tam çizge ve küresel hizalama (11. bölüm). `make_pairs` simetrik tam çizge kurar; `mst` başlangıcı ve 300 adım Adam, kosinüs takvimi.**

```
        pairs = make_pairs(imgs, scene_graph="complete", prefilter=None, symmetrize=True)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        cikti = inference(pairs, model, CIHAZ, batch_size=1, verbose=False)
        torch.cuda.synchronize()
        t_inf = time.perf_counter() - t0
        torch.manual_seed(0)
        t0 = time.perf_counter()
        mod = GlobalAlignerMode.PairViewer if N == 2 else GlobalAlignerMode.PointCloudOptimizer
        sahne = global_aligner(cikti, device=CIHAZ, mode=mod, verbose=False)
        kayip = float("nan")
        if N > 2:
            kayip = float(sahne.compute_global_alignment(init="mst", niter=300, schedule="cosine", lr=0.01))
```

**Çıktı** (son çalıştırma, birebir; stderr'deki FutureWarning uyarıları dışarıda):

```
torch 2.15.0+cu132, cihaz cuda (NVIDIA GeForce RTX 5070 Ti), OpenCV 5.1.0, NumPy 2.5.4

=== 1. Elle örnek ===
(a) |X_gt| = [2. 5. 5. 4.], z_gt = 4.000000
    |X|    = [ 4. 10. 10. 10.], z    = 8.500000
    X / z  =
[[0.       0.       0.470588]
 [0.       0.705882 0.941176]
 [0.705882 0.       0.941176]
 [0.       0.       1.176471]]
    l_regr = [0.029412 0.073529 0.073529 0.176471]
(b) alpha = 0.2: C* = [6.8      2.72     2.72     1.133333]
    C* l - alpha ln C* = [-0.183385 -0.000126 -0.000126  0.174967]
    düz toplam sum l = 0.352941; güvenli toplam = -0.008670
(c) L2 kapalı biçim f0 = 2.470588
    artıklar r = [0.526134 0.665512 1.529412], ağırlık 1/r = [1.900658 1.502602 0.653846]
    Weiszfeld: f1 = 2.216689, f2 = 2.091576, f3 = 2.037194, f30 = 2.000000
    amaç sum ||p - f q|| (f = 2.470588) = 2.721058
    amaç sum ||p - f q|| (f = 2.216689) = 2.332022
    amaç sum ||p - f q|| (f = 2.037194) = 2.056991
    amaç sum ||p - f q|| (f = 2.000000) = 2.000000
(d) B =
[[ 1.  2.  0.]
 [-1.  0.  0.]
 [ 1.  0.  2.]
 [ 3. -2. -2.]]
    H = sum b~ a~^T =
[[-2. -4. -2.]
 [ 4.  2.  2.]
 [ 2.  2.  4.]]
    tekil değerler [8. 2. 2.], sum |a~|^2 = 6.0
    s = 2.000000, t = [1. 0. 0.], R =
[[ 0. -1. -0.]
 [ 1.  0. -0.]
 [ 0. -0.  1.]]

=== 2. Procrustes: sentetik doğrulama (n = 500) ===
gürültüsüz: dönme hatası 0.00e+00 der, |s - s_g| = 2.22e-16, |t - t_g| = 4.74e-15  (eşik 1e-6: GEÇTİ)
gürültü sigma = 0,01: dönme hatası 0.0270 der, s = 0.41990 (gerçek 0.42)
%20 aykırı, ağırlıksız: dönme hatası 4.252 der, s = 0.3752
%20 aykırı, ağırlıklı (aykırıya 0,01): dönme hatası 0.054 der, s = 0.4193
roma.rigid_points_registration ile fark: R 6.66e-16, s 2.78e-16  (eşik 1e-9: GEÇTİ)
düzlemsel nokta: tekil değerler [1918.975136  457.245253    0.      ], det(U V^T) = +1
  düzeltmeli: det R = +1.000000, dönme hatası 1.21e-06 der
ayna: düzeltmesiz U V^T'nin det'i -1.000 (yansıma); düzeltmeli det R = +1.000

=== 3. Güven ağırlıklı kayıp: en iyi C ===
l =  0.01: sayısal C =   20.0000, kapalı C* =   20.0000, en küçük kayıp -0.399146, formül -0.399146
l =  0.05: sayısal C =    4.0000, kapalı C* =    4.0000, en küçük kayıp -0.077259, formül -0.077259
l =  0.10: sayısal C =    2.0000, kapalı C* =    2.0000, en küçük kayıp +0.061371, formül +0.061371
l =  0.20: sayısal C =    1.0000, kapalı C* =    1.0000, en küçük kayıp +0.200000, formül +0.200000
l =  0.50: sayısal C =    1.0000, kapalı C* =    1.0000, en küçük kayıp +0.500000, formül +0.500000
l =  2.00: sayısal C =    1.0000, kapalı C* =    1.0000, en küçük kayıp +2.000000, formül +2.000000
en büyük göreli fark 1.7e-08 (eşik 1e-4: GEÇTİ)

=== 4. Nokta haritasından odak: sentetik (W = 64, H = 48, f = 50) ===
L2 kapalı biçim f = 48.3224; Weiszfeld (10 yineleme) f = 49.9490; resmî işlev f = 49.9490
Weiszfeld göreli hata 0.0010; resmî işlevle fark 3.55e-14 (eşik 1e-6: GEÇTİ)
Warning, cannot find cuda-compiled version of RoPE2D, using a slow pytorch version instead
model yüklendi: naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt (5.7 s)
parametre (milyon): kodlayıcı 303.1, iki çözücü 227.7, iki başlık 40.4, toplam 571.2; kodlayıcı blok 24, çözücü blok 12, yama (16, 16)
boyut: kodlayıcı 1024 (16 baş), çözücü 768 (12 baş); konum kodlaması RoPE100; başlık dpt

=== 5. Resmî DUSt3R: TUM fr1_xyz kare 0 ve kare 30 (512 x 384) ===
bir çift çıkarım süresi (5 tekrar, medyan, yükleme dahil): 211 ms
nokta haritası X11 (384, 512, 3), güven C11 (384, 512); güven en küçük 1.0000 (> 1 olmalı)
güven C11: medyan 7.51, %5 1.00, %95 11.71; C > 3 oranı 0.693
ölçek: X11 ortalama uzaklık 0.6678, X12 ortalama uzaklık 0.6827 (iki çağrı ayrı ölçekte)
odak (512 px'te): gerçek fx = 0,8 x 517,3 = 413.84; f1 = 441.01, f2 = 450.04, güven ağırlıklı f1 = 441.23
odak göreli hata f1 0.066, f2 0.087 (eşik 0,10: GEÇTİ)
kestirilen yatay görüş alanı 60.3 der (gerçek 63.5 der)
derinlik: TUM derinlik karesi zaman farkı 14.9 ms; geçerli piksel oranı 0.749; medyan ölçek 2.6934
AbsRel 0.0543, delta<1,25 0.9629  (makale TUM tek görüntü: 0,1417 / 0,7989; eşik AbsRel < 0,1417: GEÇTİ)
AbsRel güven medyanın üstünde 0.0160, altında 0.1071
yer gerçeği: dönme 6.180 der, öteleme 35.39 cm
(a) Procrustes: s = 1.2236, dönme 5.841 der; dönme hatası 1.435 der, öteleme yönü hatası 2.83 der
(b) PnP-RANSAC: 186237 nokta (C21 > 3), iç değer 185635 (0.997); dönme hatası 1.187 der, öteleme yönü hatası 1.94 der

=== 6. Ders 16 hattı: SIFT + oran testi + findEssentialMat + recoverPose (640 x 480, bozulma giderilmiş) ===
SIFT 2006/1732 nokta, oran testinden 512 eşleşme, RANSAC iç 371, kiralite 371
recoverPose: dönme hatası 1.251 der, öteleme yönü hatası 2.05 der
açı farkı (DUSt3R - recoverPose):
  Procrustes: dönme farkı 0.431 der, öteleme yönü farkı 2.04 der
  PnP       : dönme farkı 0.177 der, öteleme yönü farkı 0.12 der
DUSt3R+PnP poz hatası (büyüğü) 1.94 der; recoverPose 2.05 der (eşik 15 der, DUST3R §4.2 RRA/RTA@15: GEÇTİ)

=== 7. Küresel hizalama: tam çizge, kare 0, 10, ..., 70 ===
N = 2: çift (simetrik)   2, çıkarım   0.36 s, hizalama   0.11 s, son kayıp nan
N = 4: çift (simetrik)  12, çıkarım   2.16 s, hizalama   8.22 s, son kayıp 0.00427
N = 8: çift (simetrik)  56, çıkarım  10.46 s, hizalama  15.44 s, son kayıp 0.00598
hizalama odakları (512 px): [398.8 389.9 403.8 456.9 460.8 403.5 461.1 446.4]; gerçek 413.8
yer gerçeği yol uzunluğu 74.4 cm; Sim(3) hizalama sonrası ATE (RMSE) 5.90 cm (eşik yol uzunluğunun %10'u: GEÇTİ)
kare 0'a göre dönme hatası (der): [1.81 0.79 2.08 1.66 1.04 2.44 1.14]

GPU tepe bellek: 4.12 GB
toplam süre: 48.6 s
```

**Çıktının yorumu.**

- **Elle örnek (1. bölüm).** Her sayı "Elle örnek" bölümüyle aynıdır: ℓ = (0,029412; 0,073529; 0,073529; 0,176471), *C*\* = (6,8; 2,72; 2,72; 1,133333), Weiszfeld *f*₀ = 2,470588 → *f*₃₀ = 2,000000, Procrustes *s* = 2, *t* = (1, 0, 0). Amaç her adımda azalır: 2,721058; 2,332022; 2,056991; 2,000000.
- **Procrustes (2. bölüm).** Gürültüsüz veride dönme hatası 0, ölçek hatası 2,2×10⁻¹⁶: kapalı biçim kesindir. *σ* = 0,01 gürültüyle dönme hatası 0,0270°. %20 aykırı noktada ağırlıksız çözüm 4,252° saparak ölçeği 0,3752'ye çeker (gerçek 0,42); aykırıya 0,01 ağırlık verince hata 0,054°'ye, ölçek 0,4193'e iner. Güven ağırlığının işi budur. `roma` ile fark 6,66×10⁻¹⁶: DUSt3R'ın kendi hizalaması bu kapalı biçimdir. Düzlemsel noktada üçüncü tekil değer 0'dır; yine de det(*UV*ᵀ) = +1 çıkar ve dönme 1,2×10⁻⁶° hatayla bulunur. Ayna görüntüsünde düzeltmesiz *UV*ᵀ'nin det'i −1'dir (yansıma), düzeltmeli +1.
- **Güven (3. bölüm).** ℓ = 0,01: *C*\* = 20; ℓ ≥ 0,2: *C*\* = 1. Sayısal ve kapalı biçim arasındaki en büyük göreli fark 1,7×10⁻⁸; en küçük kayıp *α*(1 + ln(ℓ/*α*)) formülüyle altı basamak aynıdır. ℓ = 0,01'de kayıp negatiftir (−0,399146).
- **Odak, sentetik (4. bölüm).** Gerçek *f* = 50. L2 48,3224 (göreli hata %3,4), Weiszfeld 49,9490 (%0,1). Resmî işlevle fark 3,55×10⁻¹⁴: kod ve resmî işlev aynı algoritmadır.
- **Model.** 571,2 milyon parametre: kodlayıcı 303,1 (24 blok, 1024 boyut, 16 baş), iki çözücü 227,7 (12 blok, 768 boyut, 12 baş), iki DPT başlığı 40,4. Yama 16 × 16; konum kodlaması RoPE100. Uyarı satırı: RoPE2D'nin CUDA çekirdeği derlenmedi, yavaş PyTorch sürümü çalışır; süreler bu kurulumla birlikte okunur.
- **Güven (5. bölüm).** En küçük güven 1,0000 (*C* = 1 + exp *C̃* > 1; dört basamağa yuvarlanır). Medyan 7,51; %95 11,71; *C* > 3 oranı 0,693. Nokta haritaları farklı ölçektedir: `X^(1,1)` ortalama uzaklığı 0,6678, `X^(1,2)` için 0,6827. İkisi de metre değildir.
- **Odak (5. bölüm).** Gerçek 413,84. Kestirimler *f*₁ = 441,01 (göreli hata %6,6), *f*₂ = 450,04 (%8,7), güven ağırlıklı 441,23. Yatay görüş alanı 60,3° (gerçek 63,5°). Odak iki görüntüde de yüksek çıkar. Ana nokta kare ortasında ve bozulmasız varsayılır (12. bölüm); TUM fr1 lensinin radyal bozulması belirgindir (`D_TUM`). Sapmanın nedeni olarak bu varsayımı düşünüyoruz; ayrı bir deneyle ayrıştırılmadı.
- **Derinlik (5. bölüm).** TUM derinlik karesi 14,9 ms ötede; geçerli piksel oranı 0,749. Medyan ölçek 2,6934 (nokta haritası birimini metreye çevirir). AbsRel 0,0543, `δ_(1,25) = 0,9629`. Makalenin TUM tek görüntü değerleri 0,1417 ve 0,7989'dur; bizimki tek sahne ve tek çiftte, medyan ölçek eşitlemeli bir ölçümdür: aynı protokol değildir, "makaleden iyi" diye yorumlanmaz. Güven hatayla ters sıralanır: güveni medyanın üstündeki piksellerde AbsRel 0,0160, altındakilerde 0,1071.
- **Göreli poz (5. bölüm).** Yer gerçeği: 6,180° dönme, 35,39 cm öteleme. Procrustes: dönme hatası 1,435°, öteleme yönü hatası 2,83°; *s* = 1,2236 iki çağrının ölçek farkını taşır, metrik bir değer değildir. PnP-RANSAC: `C^(2,1) > 3` olan 186237 noktanın 185635'i iç değer (0,997); dönme hatası 1,187°, öteleme yönü hatası 1,94°. Öteleme yalnız yönle karşılaştırılır: kalibrasyonsuz iki görüntüden metrik ölçek bulunmaz.
- **Ders 4.4 hattıyla karşılaştırma (6. bölüm).** SIFT 2006 ve 1732 nokta, oran testinden 512 eşleşme, RANSAC iç 371. `recoverPose`: dönme hatası 1,251°, öteleme yönü hatası 2,05°; üç yöntem 1-3° aralığında birbirine yakındır. DUSt3R+PnP ile `recoverPose` arasında dönme farkı 0,177°, yön farkı 0,12°; Procrustes ile 0,431° ve 2,04°. DUSt3R hattı iç parametreyi bilmeden `recoverPose`'a yakın sonuç verir; ama `recoverPose` doğru *K*'yi (`K_TUM`) kullandı, DUSt3R kestirdiği *f*₂'yi.
- **Küresel hizalama (7. bölüm).** Çift sayısı *N*(*N* − 1): 2, 12, 56. Çıkarım süresi çift sayısıyla orantılıdır: 0,36 s, 2,16 s, 10,46 s; çift başına 0,18 s, 0,18 s, 0,19 s. *N* = 4'ten 8'e çift sayısı 4,67 kat, çıkarım süresi 4,84 kat artar. Hizalama süresi (300 adım) 8,22 s ve 15,44 s: adım sayısı sabittir, kenar sayısı 6'dan 28'e çıkarken süre 1,9 kat artar; küçük çizgede sabit maliyetin baskın olduğunu düşünüyoruz (ayrıştırılmadı). Son kayıp 0,00427 ve 0,00598. Sekiz karede hizalama odakları 389,9-461,1 arasında dağılır (gerçek 413,8): her görüntünün *K*ₙ'si ayrı eniyilenir (Ek B). Yer gerçeği yol uzunluğu 74,4 cm; Sim(3) hizalama sonrası ATE 5,90 cm (yolun %7,9'u). Kare 0'a göre dönme hatası 0,79°-2,44°.

### Sık yapılan hatalar

**Hata 1: Procrustes'te yansıma düzeltmesini atlamak.** Belirti: dönme matrisinin determinantı −1; sonuç bir yansımadır, poz anlamsızdır. Neden: *UV*ᵀ, det = −1 iken *SO*(3)'te değildir; ayna görüntüsü ya da gürültülü, neredeyse düzlemsel nokta kümesinde olur (kod 2. bölüm: ayna için düzeltmesiz det = −1,000). Çözüm: *D* = diag(1, 1, det(*UV*ᵀ)) ile *R* = *UDV*ᵀ; ölçeği de tr(*SD*) ile hesapla. Sonra det *R* = +1 denetle.

**Hata 2: Procrustes'i güven ağırlığı olmadan koşmak.** Belirti: sahne çoğunlukla doğru, ama poz birkaç derece kayık; ölçek düşük. Neden: ağdan çıkan noktaların bir kısmı (gökyüzü, yansıma, örtüşmeyen bölge) aykırıdır ve en küçük kareler onları da uydurur (kod: %20 aykırıda dönme hatası 4,252°, ölçek 0,3752; gerçek 0,42). Çözüm: ağırlık olarak güveni ver (`C11 * C12`); aykırı oranı büyükse güvene eşik koy (PnP'de *C* > 3). Aykırıya 0,01 ağırlıkla hata 0,054°'ye iner.

**Hata 3: odağı L2 ile kestirmek.** Belirti: odak yüzde birkaç yanlış; kestirilen *K* ile PnP ve derinlik haritası kayar. Neden: aykırılar L2 kapalı biçimi çeker (sentetik: 48,3224'e karşı 49,9490, gerçek 50). Çözüm: Weiszfeld (L1 amaç, yeniden ağırlıklı en küçük kareler; resmî kodda 10 yineleme) ya da güven ağırlıklı sürümü. Ana noktayı (*W*/2, *H*/2) al; resmî kural budur.

**Hata 4: nokta haritasının çerçevesini karıştırmak.** Belirti: poz tutmaz; "derinlik" görüntü 2'de anlamsız. Neden: `pred2["pts3d_in_other_view"]` görüntü 2'nin noktalarını *kamera 1*'in çerçevesinde verir; *z*'si görüntü 2'nin derinliği değildir. Görüntü 2'nin kendi çerçevesindeki noktaları ters çağrının `pred1["pts3d"][1]`'i (`X^(2,2)`) verir. Çözüm: dört haritayı adlandır (`X11, X21, X22, X12`), derinliği ve odağı yalnız "kendi çerçevesindeki" haritadan oku (kod 5. bölüm).

**Hata 5: nokta haritası birimini metre sanmak ya da iki çağrıyı doğrudan karşılaştırmak.** Belirti: derinlik TUM derinliğinden 2,7 kat küçük; iki çağrıdaki öteleme uzunlukları tutmuyor. Neden: kayıp ölçeği normalleştirir (DUST3R (2)-(3)); her çağrı kendi ölçeğindedir (ortalama uzaklık 0,6678 ve 0,6827; Procrustes ölçeği 1,2236). Çözüm: derinlikte medyan ölçek eşitlemesi (kod: 2,6934) ve bunu raporda yaz; ötelemeyi yalnız yönle karşılaştır; metre için dışarıdan bir ölçü kullan.

**Hata 6: PnP'ye düşük güvenli noktaları ve yanlış K'yi vermek.** Belirti: iç değer oranı düşük, poz dalgalı. Neden: *C* küçük pikseller aykırıdır; ayrıca ağ 512 × 384 girdi alır, *K*₂ bu çözünürlükte olmalıdır (gerçek odak 640'ta 517,3, 512'de 413,84). Çözüm: `C21 > 3` maskesi (186237 noktada iç değer oranı 0,997); *K*₂'yi `X^(2,2)`'den kestirilen odakla ve (*W*/2, *H*/2) ana noktayla kur; piksel koordinatını da 512 × 384 ızgarasından al.

**Hata 7: küresel hizalama maliyetini doğrusal sanmak.** Belirti: 8 karede 10 s süren çıkarım 100 karede yarım saati bulur; bellek taşar. Neden: tam çizgede ağ geçişi *N*(*N* − 1): 2, 12, 56 çift ölçüldü; çıkarım süresi çifte orantılı (çift başına 0,18-0,19 s); *N* = 100 için 9900×0,19 ≈ 1880 s. Çözüm: kayan pencere (`swin`), logaritmik pencere (`logwin`) ya da görüntü erişimiyle seçilmiş komşular; *N* büyükse tam çizgeyi kurma. Süreyi ısınma sonrası, `torch.cuda.synchronize()` ile ve kurulumla birlikte yaz (burada RoPE2D'nin yavaş sürümü çalışıyor).

**Hata 8: Windows'ta çıktıyı yanlış kodlamayla dosyaya yazmak.** Belirti: `> cikti.txt` ile alınan dosyada Türkçe harfler bozuk (`ö` yerine `�`); derse yapıştırılan çıktı dosyayla uyuşmaz. Neden: yönlendirilen standart çıktı sistem kod sayfasını kullanır. Çözüm: betiğin başında `sys.stdout.reconfigure(encoding="utf-8")` (ya da `PYTHONUTF8=1`).

**Hata 9: lisansı atlamak.** DUSt3R kodu CC BY-NC-SA 4.0'dır; ağırlıklar için eğitim veri kümelerinin lisansları da geçerlidir. Ticari ürün hattında kullanılamaz (ayrıntı: 12. bölüm).

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Bir pikselde `ℓ_(regr) = 0,05`, *α* = 0,2. Güven ağırlıklı kaybı en küçük yapan güven *C*\* kaçtır?

a) 0,25

b) 1

c) 4

d) Sınırsız büyür

**Soru 2.** *F*(*I*¹, *I*²)'nin ikinci başlığının çıktısı `X^(2,1)` nedir?

a) Görüntü 2'nin piksellerinin 3B noktaları, kamera 1'in çerçevesinde

b) Görüntü 2'nin piksellerinin 3B noktaları, kamera 2'nin çerçevesinde

c) Görüntü 1'in piksellerinin 3B noktaları, kamera 2'nin çerçevesinde

d) Görüntü 2'nin derinlik haritası

**Soru 3.** Procrustes'te *H* = *USV*ᵀ ve det(*UV*ᵀ) = −1 çıktı. Doğru dönme hangisidir?

a) *R* = *UV*ᵀ

b) *R* = −*UV*ᵀ

c) *R* = *VU*ᵀ

d) *R* = *U* diag(1, 1, −1) *V*ᵀ

**Soru 4.** 10 görüntülü bir sahnede tam çizge ve simetrik çiftlerle küresel hizalama kuruyorsun. Ağ kaç kez çalışır?

a) 10

b) 90

c) 45

d) 100

**Soru 5.** DUSt3R'ın nokta haritası neden metre cinsinden değildir?

a) Ağ float16 ile çalıştığı için

b) Kodlayıcı görüntüyü 512 piksele küçülttüğü için

c) Eğitim kaybı tahmini ve yer gerçeğini ortalama uzaklıklarına bölerek karşılaştırır; ölçek hiç cezalandırılmaz

d) Güven haritası ölçeği emer

### Kendin yap

1. **Weiszfeld elle.** *p* = ((3, 0), (0, 3), (6, 6)), *q* = ((1, 0), (0, 1), (1, 1)), *w*ₖ = 1. L2 başlangıcı *f*₀'ı ve bir Weiszfeld adımını *f*₁ hesapla. Φ(*f*) = Σₖ ‖*p*ₖ − *fq*ₖ‖'nin en küçüğü nerededir? Kodun `odak_weiszfeld` işleviyle doğrula. **Cevap:**  *p*ᵀ*q*: 3, 3, 12; toplam 18. *q*ᵀ*q*: 1, 1, 2; toplam 4. *f*₀ = 4,5. Artıklar: |3 − 4,5| = 1,5 (iki kez), ‖(1,5; 1,5)‖ = 1,5√2 = 2,121320. Ağırlıklar 2/3, 2/3, √2/3 = 0,471405. Pay 3·2/3 + 3·2/3 + 12·0,471405 = 4 + 5,656854 = 9,656854. Payda 2/3 + 2/3 + 2·0,471405 = 2,276142. *f*₁ = 4,242641 (= 3√2). En küçük: 3 < *f* < 6 aralığında Φ(*f*) = 2(*f* − 3) + √2(6 − *f*); türev 2 − √2 > 0: artan. *f* < 3'te türev −2 − √2 < 0. En küçük *f* = 3, Φ(3) = 3√2 = 4,243. Yineleme 3'e iner; üçüncü nokta aykırıdır.
2. **Procrustes elle.** *a*: (±1, 0, 0), (0, ±2, 0), (0, 0, ±1) (altı nokta). *b*ₖ = 3*Ra*ₖ, *R*: *z* çevresinde 180°. *H*'yi, *R*'yi ve *s*'yi bul. Sonra *b*'nin *z* bileşenlerinin işaretini çevir; det(*UV*ᵀ) ne olur, düzeltilmiş *R* ne olur? **Cevap:**  Merkezler sıfır. Σ *a*ₖ*a*ₖᵀ = diag(2, 8, 2). *R* = diag(−1, −1, 1). *H* = 3*R* diag(2, 8, 2) = diag(−6, −24, 6). Tekil değerler 24, 6, 6; *H* = *USV*ᵀ için ör. *V* = eksenleri (2, 1, 3) sırasıyla dizen permütasyon, *U* = *HVS*⁻¹. det(*UV*ᵀ) = det(*R*) = +1; *R* = *UV*ᵀ = diag(−1, −1, 1). Σₐ = 1 + 1 + 4 + 4 + 1 + 1 = 12; *s* = (24 + 6 + 6)/12 = 3. *z* çevrilince *H* = diag(−6, −24, −6): *UV*ᵀ = diag(−1, −1, −1), det = −1, yansıma. Düzeltme en küçük tekil değerin (6; iki eş değerden biri) yönünü çevirir: *R* bir dönme olur, *s* = (24 + 6 − 6)/12 = 2. Tekil değer eşitliği yüzünden çözüm tek değildir; ayna görüntüsüne hiçbir dönme tam oturamaz.
3. **Çizge seçimi ve bellek.** 20 karelik bir videoda (a) tam çizge, (b) kayan pencere 3 (döngüsüz: her kare sonraki 3 kareyle) için kenar sayısını, ağ geçişi sayısını ve 11. bölümün 6,3 MB'lık geçiş belleğiyle saklanan çıktıyı hesapla. Kodun ölçtüğü çift süresiyle çıkarım süresini kestir. **Cevap:**  (a) `C(20, 2) = 190` kenar, 380 geçiş, 380×6,3 ≈ 2,39 GB. (b) Her *i* için *i* + 1, *i* + 2, *i* + 3; son üç kare eksik komşu: 3·20 − (3 + 2 + 1) = 54 kenar, 108 geçiş, ≈ 0,68 GB. Ölçülen çift süresi 0,211 s (kodun 5. bölümü, yükleme dahil): (a) için 380×0,211 ≈ 80 s, (b) için 108×0,211 ≈ 23 s. (Tam çizgede 56 geçişin ölçülen süresi 10,46 s, yani geçiş başına 0,19 s.) Kayan pencere bellek ve süreyi 3,5 kat azaltır; bedeli uzak kareler arası doğrudan bağın kalmamasıdır: döngü kapatma yoktur (döngüsel seçenek `swin-3`, son kareyi ilk karelere bağlar).

**Yazı fikri.** Başlık: "Kalibrasyonsuz 3B: DUSt3R bir nokta haritasından kamerayı nasıl okur?" Üç şekil: (1) klasik hat ve DUSt3R hattı (Şekil 1), (2) TUM karesinde DUSt3R derinliği ile algılayıcı derinliği yan yana (kodun nokta haritası şekli), (3) kare sayısıyla çıkarım ve hizalama süresi (kodun küresel hizalama şekli).

## Konu 3: MASt3R: eşlemeli nokta haritası ve SfM'e yerleşim

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 ([Konu 2](0030-dust3r-nokta-haritasi.html)): DUSt3R iki görüntüden ne üretir? `X^(2,1)` gösterimindeki iki üst simge ne anlatır?

**Soru 2.** Soru 2 ([Ders 4.6](0028-proje-oznitelik-esleme-karsilastirmasi.html)): Ortalama eşleşme doğruluğu (MMA) ve homografi köşe hatası nasıl hesaplanır?

**Soru 3.** Soru 3 ([Ders 4.6](0027-superglue-ve-lightglue.html)): Birim normlu iki tanımlayıcıda en yakın komşu ile en büyük iç çarpım neden aynıdır? Karşılıklı denetim neyi süzer?

### Neden gerekli

Konu 2'de DUSt3R iki görüntüden kalibrasyonsuz bir 3B sahne kurdu. Eşleşme onun yan ürünüdür: iki nokta haritasında 3B olarak en yakın pikseller eşlenir. Bu eşleşmeler çok sağlamdır: 180°'ye varan bakış farkında bile kabaca doğru yere düşer. Ama kabadır: birkaç piksel kayar. Klasik hatlar ise piksel duyarlığı ister:

- **Poz kestirimi.** Esas matris ve PnP (Ders 4.4, Ders 4.5) eşleşme hatasını doğrudan poza taşır. 4 piksellik sistematik kayma, kısa taban çizgisinde derece mertebesinde dönme hatası verir.
- **Üçgenleme.** Derinlik hatası, piksel hatasıyla ve derinliğin karesiyle büyür (Ders 4.4).
- **Demet ayarı.** Yeniden izdüşüm hatası 1 pikselin altına inmezse küresel hizalama bulanık bir sahne verir (Ders 4.5).

MASt3R (2024, "Matching And Stereo 3D Reconstruction") DUSt3R'ın sağlamlığını korur ve duyarlığı ekler. Fikir basittir: aynı ağa ikinci bir başlık eklenir; bu başlık her piksel için bir yerel tanımlayıcı (local descriptor) üretir ve eşleme kaybıyla eğitilir (MAST3R §1, §3.2). Üç sorun daha çözülür: (1) ağ metrik ölçekte nokta haritası verir; (2) bütün karşılıklı eşleşmeleri bulmanın karesel maliyeti, alt örneklemeli bir aramayla 64 kat düşer; (3) 512 piksel sınırı kaba-ince eşlemeyle aşılır. Sonuç bir eşleyicidir; SfM ve SLAM hatlarına yerleşir. Bu derste kamera karesi yerine TUM RGB-D `fr1_xyz` kareleri ve OpenCV örnek görüntüleri (`graf1/3.png`) kullanılır.

### Sezgi

İki fotoğrafta aynı noktayı arayan iki kişi düşün. Birincisi sahneyi kafasında 3B olarak kurar: "bu, masanın sol ön köşesi". Bakış açısı çok değişse de köşeyi bulur. Ama "köşe" derken bir avuç pikseli kasteder. İkincisi büyüteçle bakar: dokuyu, kenarı, lekeyi karşılaştırır. Çok duyarlıdır ama bakış açısı değişince şaşırır. DUSt3R birinci kişidir. SuperPoint + LightGlue ikincisine yakındır. MASt3R ikisini birleştirir: aynı ağın gövdesi sahneyi 3B olarak anlar; yeni başlık ise o anlayışı kullanarak piksel düzeyinde ayırt edici bir tanımlayıcı üretir.

İkinci sezgi kaybın türüdür. Regresyon kaybı "yaklaşık doğru" tahmini az cezalandırır: komşu pikselin 3B noktası doğru noktaya milimetrelerce yakındır. Sınıflandırma kaybı ise "doğru pikseli bul" der: komşu piksel de yanlış sınıftır. InfoNCE bir sınıflandırma kaybıdır. Bu yüzden ağı piksel duyarlığına zorlar (MAST3R §3.2).

Üçüncü sezgi hızdır. 512 × 384'lük iki görüntüde 196 608'er piksel vardır. Her pikseli ötekinin her pikseliyle karşılaştırmak 38,7 milyar benzerlik demektir. Hızlı karşılıklı eşleme bunun yerine seyrek bir ızgaradan başlar ve "en yakın komşuya git, geri dön" adımlarını tekrarlar. Her tohum birkaç adımda bir karşılıklı çifte varır. Bir su damlası gibi düşün: nereye düşerse düşsün, yokuş aşağı akar ve bir göle varır. Göl karşılıklı eşleşmedir; göle akan bölge onun havzasıdır (convergence basin).

![MASt3R mimarisi: paylaşılan ViT kodlayıcı, çapraz dikkatli iki çözücü, 3B başlığı ve yeni tanımlayıcı başlığı, hızlı karşılıklı eşleme](gorsel/k3-sek-01.png)

*Şekil 1. MASt3R (MAST3R Şekil 2). Mavi kutular DUSt3R'dan aynen gelir: paylaşılan ViT-Large kodlayıcı, çapraz dikkatle bilgi alışverişi yapan iki ViT-Base çözücü, nokta haritası ve güven veren 3B başlığı. Turuncu kutular MASt3R'ın eklediğidir: her piksele 24 boyutlu birim normlu tanımlayıcı veren başlık ve bu tanımlayıcılarda hızlı karşılıklı eşleme. Parantezdeki sayılar makalenin denklem numaralarıdır.*

### Matematik: adım adım

Gösterim. İki görüntü *I*¹, *I*², aynı çözünürlük *W*×*H* (sadelik için; ağ farklı en-boy oranını da işler, MAST3R §3). Piksel *i* = (*u*ᵢ, *v*ᵢ). Nokta haritası `X^(v,1) ∈ ℝ^(H×W×3)`, güven *C*ᵛ, tanımlayıcı haritası `D^v ∈ ℝ^(H×W×d)`, *d* = 24. *D*ᵢᵛ: piksel *i*'nin tanımlayıcısı. Şapka (*X̂*) yer gerçeğidir. ln doğal logaritmadır. Kayıp *L* ile yazılır. Sıcaklık *τ*, makalenin simgesidir (Aşama 3'te *τ* norm kırpma eşiğiydi; bu derste yalnız sıcaklıktır). Kaynak: MASt3R makalesi (MAST3R); denklem numaraları makalenin numaralarıdır. Ek B (FRM ispatı) ve Ek D (hiperparametreler) aynı belgededir.

#### 1. Başlangıç noktası: DUSt3R'ın iki başlığı (tek paragraf hatırlatma)

Ayrıntı Konu 2'dedir; burada yalnız formüller (MAST3R §3.1). İki görüntü paylaşılan ağırlıklı bir ViT ile kodlanır: *H*¹ = Encoder(*I*¹), *H*² = Encoder(*I*²) (1)-(2). İki çözücü çapraz dikkatle birbirine bakar: *H*′¹, *H*′² = Decoder(*H*¹, *H*²) (3). Başlıklar kodlayıcı ve çözücü çıktısının birleşimini alır: `X^(1,1), C^1 = Head_3D^1 ([H^1, H′^1])`, `X^(2,1), C^2 = Head_3D^2 ([H^2, H′^2])` (4)-(5). Dikkat ve ViT burada kara kutudur; ViT ayrıntısı [Aşama 5, Ders 0008](../../asama-5/lessons/0008-oz-dikkat-ve-vit.html)'dedir. DUSt3R'ın kaybı:

![Formül: \ell_{\text{regr}}(v, i) = \left\| \frac{1}{z}X^{v,1}_i - \frac{1}{\hat z}\hat X^{v,1}_i \right\|, \qquad L_{\text{conf}} = \sum_{v\in\{1,2\}}\sum_{i\in\mathcal V^v} C^v_i\,\ell_{\text{regr}}(v, i) - \alpha\ln C^v_i.](gorsel/k3-form-01.png)

Bunlar MAST3R (6) ve (7)'dir. *z* ve *ẑ*: geçerli bütün noktaların başlangıca ortalama uzaklığı (ölçek normalleştirmesi). `V^v`: görüntü *v*'de yer gerçeği tanımlı pikseller. *α* = 0,2 (MAST3R Ek D).

#### 2. DUSt3R eşleşmesi neden kaba kalır

DUSt3R eşleşmesi 3B uzayda karşılıklı en yakın komşudur: `j = arg min_(j′)‖X_i^(1,1) − X_(j′)^(2,1)‖` ve tersi. Makale iki neden sayar (MAST3R §3.2): (i) regresyon doğası gereği gürültülüdür; (ii) DUSt3R eşleme için hiç eğitilmemiştir. İkisini sayıyla gösterelim.

![Türetme kartı: 2. DUSt3R eşleşmesi neden kaba kalır](gorsel/k3-tur-01.png)

*Türetme kartı: DUSt3R eşleşmesi neden kaba kalır (adımlar numaralı, sonuç kutusu en altta).*

#### 3. Eşleme başlığı ve yerel tanımlayıcı

MASt3R, 3B başlığının yanına ikinci bir başlık ekler (MAST3R (8)-(9)):

![Formül: D^1 = \mathrm{Head}^1_{\text{desc}}([H^1, H'^1]), \qquad D^2 = \mathrm{Head}^2_{\text{desc}}([H^2, H'^2]), \qquad D^v \in \mathbb R^{H\times W\times d}.](gorsel/k3-form-02.png)

![Türetme kartı: 3. Eşleme başlığı ve yerel tanımlayıcı](gorsel/k3-tur-02.png)

*Türetme kartı: Eşleme başlığı ve yerel tanımlayıcı (adımlar numaralı).*

#### 4. InfoNCE eşleme kaybı

Amaç: bir görüntüdeki her tanımlayıcı, öteki görüntüde aynı 3B noktayı gösteren *tek* tanımlayıcıyla eşleşsin. Yer gerçeği eşleşme kümesi `M̂ = {(i, j) | X̂^(1,1)_i = X̂^(2,1)_j}`. Eğitimde bu küme yer gerçeği nokta haritalarında karşılıklı en yakın komşuyla bulunur ve çift başına 4096 eşleşme rastgele seçilir (MAST3R §4.1). `P¹ = {i | (i, j) ∈ M̂}`, `P² = {j | (i, j) ∈ M̂}`: kayıpta kullanılan pikseller. Kayıp (MAST3R (10)):

![Formül: L_{\text{match}} = -\sum_{(i,j)\in\hat{\mathcal M}} \left[ \ln\frac{s_\tau(i, j)}{\sum_{k\in\mathcal P^1} s_\tau(k, j)} + \ln\frac{s_\tau(i, j)}{\sum_{k\in\mathcal P^2} s_\tau(i, k)} \right], \qquad s_\tau(i, j) = \exp\!\left(\frac{D^{1\top}_i D^2_j}{\tau}\right).](gorsel/k3-form-03.png)

**Kaynakla fark: (11)'deki işaret.** Makalenin (11)'i `s_τ (i, j) = exp[−τD_i^1T D_j^2]` yazar. Bu biçim benzer tanımlayıcıya *küçük* puan verir; yanlış eşi ödüllendirir. Ek D'deki *τ* = 0,07 değeri de bir sıcaklıktır (bölen). Resmî kod (`mast3r/losses.py`, `InfoNCE`) benzerliği *τ*'ya böler ve üstelini alır: exp(*D*ᵢ¹ᵀ*D*ⱼ²/*τ*). Bu derste kodun biçimi kullanılır; kod çıktısı (1a) iki biçimi sayıyla karşılaştırır.

![Türetme kartı: 4. InfoNCE eşleme kaybı](gorsel/k3-tur-03.png)

*Türetme kartı: InfoNCE eşleme kaybı (adımlar numaralı).*

Kontrastif öğrenmenin genel çerçevesi (InfoNCE'nin karşılıklı bilgi alt sınırı, büyük batch'in rolü, SimCLR ve MoCo) [Aşama 5, Ders 0011](../../asama-5/lessons/0011-kontrastif-ogrenme-simclr.html)'dedir. Burada yalnız eşlemeye özgü yanı kullanılır: sınıflar pikseldir.

> **Sonuç: eşleme kaybı.** `L_(match)`, her doğru eş için iki yönlü softmax çapraz entropisidir. Gradyan: doğru eşe (1 − *q*ⱼ)/*τ*, her negatife *q*ₖ/*τ*. Küçük *τ* zor negatife odaklanır. Makalenin (11)'indeki eksi işareti ve *τ* çarpanı hatalıdır; kod exp(*s*/*τ*) kullanır.

#### 5. Metrik ölçekli nokta haritası

DUSt3R'ın kaybı (6) ölçekten bağımsızdır. MASt3R metrik ölçek ister; çünkü haritasız görsel konumlama (map-free localization) gibi işler gerçek metre ister (MAST3R §3.1).

![Türetme kartı: 5. Metrik ölçekli nokta haritası](gorsel/k3-tur-04.png)

*Türetme kartı: Metrik ölçekli nokta haritası (adımlar numaralı, sonuç kutusu en altta).*

#### 6. Karşılıklı eşleme ve karesel maliyet

Eğitilmiş ağ iki tanımlayıcı haritası verir. Eşleşmeler karşılıklı en yakın komşulardır (MAST3R (13)-(14)):

![Formül: \mathcal M = \{(i, j) \mid j = \mathrm{NN}_2(D^1_i) \text{ ve } i = \mathrm{NN}_1(D^2_j)\}, \qquad \mathrm{NN}_A(D^B_j) = \arg\min_i \|D^A_i - D^B_j\|.](gorsel/k3-form-04.png)

![Türetme kartı: 6. Karşılıklı eşleme ve karesel maliyet](gorsel/k3-tur-05.png)

*Türetme kartı: Karşılıklı eşleme ve karesel maliyet (adımlar numaralı).*

#### 7. Hızlı karşılıklı eşleme (FRM)

Algoritma (MAST3R §3.3, (15)). Birinci görüntüde düzenli bir ızgaradan *k* tohum seç: *U*⁰ = {*U*ₙ⁰}ₙ₌₁ᵏ. Sonra tekrarla:

![Formül: U^t \;\longmapsto\; \left[\mathrm{NN}_2(D^1_u)\right]_{u\in U^t} \equiv V^t \;\longmapsto\; \left[\mathrm{NN}_1(D^2_v)\right]_{v\in V^t} \equiv U^{t+1}.](gorsel/k3-form-05.png)

![Türetme kartı: 7. Hızlı karşılıklı eşleme (FRM)](gorsel/k3-tur-06.png)

*Türetme kartı: Hızlı karşılıklı eşleme (FRM) (adımlar numaralı).*

**İspat: her tohum bir karşılıklı eşleşmeye varır** (MAST3R Ek B.1). Varsayım: iç çarpımlarda eşitlik yoktur (gerçel değerli tanımlayıcıda olasılığı sıfır; makale de bunu varsayar). Benzerlik *s*(*u*, *v*) = *D*ᵤ¹ᵀ*D*ᵥ².

![Türetme kartı: 7. Hızlı karşılıklı eşleme (FRM)](gorsel/k3-tur-07.png)

*Türetme kartı: Hızlı karşılıklı eşleme (FRM) (adımlar numaralı).*

**Havza ve dağılım** (MAST3R Ek B.2). Bir bileşenin *I*¹'deki pikselleri o eşleşmenin havzasıdır. Izgara tohumu bir eşleşmeyi havzası büyükse daha olası bulur. Karşılıklı eşleşmelerin yoğun olduğu bölgede havzalar küçüktür; seyrek bölgede büyüktür. Bu yüzden FRM'in çıktısı tam `M`'den daha düzgün dağılır. RANSAC, eşleşmeler görüntüye yayıldığında epipolar geometriyi daha iyi kestirir. Makalenin Şekil 3'ünde *k* = 3000 ile hem 64 kat hız hem daha yüksek AUC görülür; Şekil 12'de rastgele alt örnekleme performansı düşürür, havza ağırlıklı alt örnekleme ise FRM'e yakın sonuç verir.

![Elle örneğin en yakın komşu çizgesi: dört piksel birinci görüntüde, dört piksel ikinci görüntüde, döngüler ve havza](gorsel/k3-sek-02.png)

*Şekil 2. Elle örneğin en yakın komşu çizgesi. Her düğümden tek ok çıkar. Üç bileşen ve üç döngü vardır: (a0, b0), (a2, b1), (a3, b3); tam karşılıklı küme `M` bunlardır. a1'in oku b1'e gider, b1'in oku a2'ye döner: a1 karşılıklı değildir ama (a2, b1) döngüsünün havzasındadır (yeşil zemin). Tohumlar a1 ve a3'tür; FRM (a2, b1) ve (a3, b3)'ü bulur, (a0, b0)'ı bulamaz: havzasına tohum düşmedi. `|M_k| = 2 ≤ k = 2`.*

#### 8. Kaba-ince eşleme

Dikkatin maliyeti görüntü alanıyla karesel büyür. MASt3R en büyük kenarı 512 piksel olan görüntüyle eğitildi; ViT eğitimdeki çözünürlükten büyüğüne iyi genelleşmez (MAST3R §3.4). 1 megapiksellik görüntü 512'ye küçültülüp eşlenir, eşleşmeler büyütülür. Küçültme oranı *r* ise ağ çözünürlüğündeki 1 piksellik hata, özgün görüntüde *r* piksel olur.

![Türetme kartı: 8. Kaba-ince eşleme](gorsel/k3-tur-08.png)

*Türetme kartı: Kaba-ince eşleme (adımlar numaralı).*

#### 9. MASt3R-SfM: seyrek küresel hizalama ve SfM hattına yerleşim

**Kaynak sınırı.** MASt3R-SfM (2024) ve MASt3R-SLAM (2024, CVPR 2025) makaleleri bu derste okunmadı. MASt3R-SfM'in anlatımı resmî MASt3R deposundaki uygulamadan (`mast3r/cloud_opt/sparse_ga.py`, `mast3r/colmap/mapping.py`, `mast3r/retrieval/`) okunarak yazıldı. MASt3R-SLAM için yalnız genel yapı verilir; sayı ve ayrıntı makalesinden okunmalıdır.

**Ders 4.5'in artımlı hattı:** öznitelik çıkar → eşle → geometrik doğrula → başlangıç çifti → PnP ile yeni görüntü kaydet → üçgenle → yerel/küresel demet ayarı. MASt3R bu hatta iki yolla girer.

![Türetme kartı: 9. MASt3R-SfM: seyrek küresel hizalama ve SfM hattına yerleşim](gorsel/k3-tur-09.png)

*Türetme kartı: MASt3R-SfM: seyrek küresel hizalama ve SfM hattına yerleşim (adımlar numaralı).*

#### 10. MASt3R-SLAM: gerçek zamanlı yoğun SLAM (genel yapı)

MASt3R-SLAM (2024, CVPR 2025), MASt3R'ı iki görüntülü bir ön bilgi (prior) olarak kullanan, gerçek zamanlı ve yoğun (her piksel için 3B nokta) bir SLAM sistemidir. Kalibrasyon şart değildir. Ders 4.5'teki ORB-SLAM3 ile aynı iskeleti taşır: yeni kare son ana kareye (keyframe) göre izlenir; yeterince farklılaşınca yeni ana kare olur; görüntü erişimiyle eski bir yere dönüldüğü anlaşılınca döngü kapatılır ve poz çizgesi küresel olarak eniyilenir. Farklar:

- **Eşleme.** ORB-SLAM3 seyrek ORB noktaları ve kelime torbası (DBoW2) kullanır. MASt3R-SLAM her kare çiftinde MASt3R'ın yoğun nokta haritası ve eşleşmelerini kullanır.
- **Harita.** ORB-SLAM3 seyrek 3B nokta tutar. MASt3R-SLAM ana karelerin nokta haritalarını birleştirerek yoğun bir harita tutar.
- **Hız.** ORB-SLAM3 CPU'da çalışır. MASt3R-SLAM her ana kare için büyük bir ViT çalıştırır; güçlü GPU ister. Kare hızı makalesinden okunmalıdır.

#### 11. Zayıf yönler

- **Bellek ve hız.** Ağ ~690M parametredir (float32'de 2,6 GiB, kod 2. bölüm). SuperPoint + LightGlue birkaç MiB'tır (Ders 4.6). Dikkat, görüntü alanıyla karesel büyür; 512 sınırı bu yüzdendir. Çok görüntüde çift sayısı karesel büyür.
- **Dinamik nesne.** Eğitim verisi durağan sahnedir. Hareket eden nesnenin iki karedeki konumu tek bir 3B noktaya karşılık gelmez; nokta haritası ve eşleşme bu bölgede tutarsızdır. Ön işlemde maskeleme gerekir.
- **Lisans.** Kod ve ağırlıklar CC BY-NC-SA 4.0'dır: ticari kullanım yoktur. Ağırlıklar eğitim kümelerinin lisanslarına da bağlıdır; Map-free kümesinin lisansı özellikle kısıtlayıcıdır (depo `CHECKPOINTS_NOTICE`).
- **Gri ve olağan dışı görüntü.** Ağ RGB ile eğitildi. Gece, kızılötesi ya da gri görüntüde dağılım dışına çıkılır; kod 4. bölüm gri girdiyi üç kanala çoğaltır.

### Elle örnek: InfoNCE, 1B hızlı karşılıklı eşleme, maliyet

#### Adım 1: iki eşleşmede InfoNCE

İki eşleşme, *d* = 2. *D*₁¹ = (1, 0), *D*₂¹ = (0, 1); *D*₁² = (0,8; 0,6), *D*₂² = (0,6; 0,8). Hepsi birim normludur (0,8² + 0,6² = 1). Doğru eşler (1, 1) ve (2, 2).

![Formül: S = D^1 D^{2\top} = \begin{pmatrix} 0{,}8 & 0{,}6 \\ 0{,}6 & 0{,}8 \end{pmatrix}.](gorsel/k3-form-06.png)

- *τ* = 0,1: `S/τ = [[8, 6], [6, 8]]`. Satır softmax'ında doğru eşin payı *e*⁸/(*e*⁸ + *e*⁶) = 1/(1 + *e*⁻²) = 1/(1 + 0,135335) = 0,880797. Matris simetrik; sütun payı da aynıdır.
- Eşleşme başına kayıp: −ln 0,880797 − ln 0,880797 = 2·0,126928 = 0,253856. Toplam (iki eşleşme): 0,507712.
- *τ* = 1: pay `1/(1 + e^(−0,2)) = 1/(1 + 0,818731) = 0,549834`. −ln 0,549834 = 0,598139. Eşleşme başına 1,196277, toplam 2,392555.
- Gradyan (4. bölüm, 3. adım): *τ* = 0,1'de satır terimi için doğru eşe (*q*ⱼ − 1)/*τ* = (0,880797 − 1)/0,1 = −1,19203, negatife 0,119203/0,1 = +1,19203. *τ* = 1'de ∓0,450166. Aynı benzerlik farkında (0,2) küçük sıcaklık 2,6 kat güçlü itme verir; ama doğru eş zaten %88 pay aldığı için itme kayıp sıfıra yaklaştıkça söner.
- Makalenin işaretiyle (exp(−*τs*), *τ* = 0,1): `e^(−0,08) = 0,923116`, `e^(−0,06) = 0,941765`. Doğru eşin payı 0,923116/1,864881 = 0,495: yanlış eş (0,505) daha olası çıkar. Bu, (11)'deki yazım hatasını sayıyla gösterir.

Kodun 1a çıktısı bu sayıları ve resmî `InfoNCE(mode='proper')` sınıfının aynı sonucu verdiğini gösterir.

#### Adım 2: 1B hızlı karşılıklı eşleme

Her görüntüde 4 piksel, tanımlayıcı tek sayı (*d* = 1); uzaklık mutlak farktır. *d*¹ = (0; 0,40; 0,52; 1,0), *d*² = (0,1; 0,50; 0,90; 0,97).

- NN₂: a0 → b0 (uzaklık 0,1); a1 → b1 (0,10; b0'a 0,30); a2 → b1 (0,02); a3 → b3 (0,03). Dizin olarak (0, 1, 1, 3).
- NN₁: b0 → a0 (0,1); b1 → a2 (0,02; a1'e 0,10); b2 → a3 (0,10; a2'ye 0,38); b3 → a3 (0,03). Dizin olarak (0, 2, 3, 3).
- Tam karşılıklı küme: *i* için NN₁(NN₂(*i*)) = *i* mi? a0: b0 → a0, evet. a1: b1 → a2, hayır. a2: b1 → a2, evet. a3: b3 → a3, evet. `M = {(a0, b0), (a2, b1), (a3, b3)}`. Maliyet: 4·4 uzaklık iki yönde.
- Tohumlar: ızgara adımı *S* = 2, başlangıç *S*/2 = 1: *U*⁰ = {*a*1, *a*3}, *k* = 2.
- *t* = 0: *V*⁰ = NN₂(*U*⁰) = {*b*1, *b*3}; *U*¹ = NN₁(*V*⁰) = {*a*2, *a*3}. a3 = a3: döngü, (a3, b3) toplanır. a1 ≠ a2: aktif. Aktif sayısı 2 → 1.
- *t* = 1: *V*¹ = NN₂(*a*2) = *b*1 = *V*⁰: *V* değişmedi, döngü; (a2, b1) toplanır. Aktif sayısı 1 → 0.
- Sonuç: `M_k = {(a2, b1), (a3, b3)}`. `M_k ⊆ M`, `|M_k| = 2 ≤ k = 2`. (a0, b0) bulunamadı; havzası {*a*0}'dır ve tohum oraya düşmedi. Benzerlik zinciri (Lemma): a1 → b1 uzaklık 0,10, b1 → a2 uzaklık 0,02; uzaklık azalır, yani benzerlik artar.

Kodun 1b çıktısı aynı izi (aktif sayısı [2, 1, 0]) ve resmî `fast_reciprocal_NNs`'in aynı iki çifti verdiğini gösterir.

#### Adım 3: maliyet ve pencere sayısı

- 512×384: *WH* = 196 608; tam arama 196 608²·24 = 9,277×10¹¹ çarpma-toplama.
- Izgara adımı 8: *k* = (512/8)(384/8) = 64·48 = 3072. Bir FRM yarım adımı (bütün tohumlar aktif) 3072·196 608·24 = 1,450×10¹⁰. Oran *WH*/*k* = 64.
- Kaba-ince, 1600×1200: pencere 512×384. x yönü: son başlangıç 1600 − 512 = 1088, adım 256, *n*ₓ = 2 + ⌊1087/256⌋ = 2 + 4 = 6. y yönü: 1200 − 384 = 816, adım 192, `n_y = 2 + ⌊815/192⌋ = 2 + 4 = 6`. başlangıçlar eşit aralıklı: x için 0, 218, 435, 653, 870, 1088 (gerçek adım 217,6). 36 pencere; makalenin "bütün çiftler" sayımı 36² = 1296 aday verir.
- Ders 4.6'nın graf çifti, 800×640: pencere 512×400 (640·512/800 = 409,6, 16'nın katına iner: 400). *n*ₓ = 2 + ⌊287/256⌋ = 3, `n_y = 2 + ⌊239/200⌋ = 3`. 9 pencere.

#### Adım 4: 3B regresyon hatasının piksel karşılığı

TUM, *f* = 413,8 px (512 genişlikte), sahne derinliği yaklaşık 1 m. Dik hata `δ_(⊥) = 5` mm: Δ = 413,8·0,005/1 = 2,07 px; özgün 640 genişlikte 2,07·1,25 = 2,59 px. `δ_(⊥) = 1` cm: 4,14 px ve 5,17 px. 3 piksellik eşikte doğru sayılmak için dik hata 1 m'de 5,8 mm'nin (3/1,25/413,8 m) altında olmalıdır. Kodun 3. ve 4. bölümleri 3B nokta eşlemesinin bu sınırda kaldığını ölçer.

### Kod: resmî depoyla eşleme, değerlendirme, süre ve seyrek hizalama

Dosya: `asama-4/kod/0031_mast3r_eslesme.py`. Ortam: `asama-4/.venv-gpu`; Python 3.12, PyTorch 2.15.0+cu132, NumPy, OpenCV 5.1.0, SciPy 1.18, roma, `lightglue` (resmî cvg/LightGlue deposu). MASt3R resmî deposu `asama-4/veri/repolar/mast3r` altındadır (içinde `dust3r` alt modülü); betik depo klasörünü `sys.path`'e ekler, kurulum gerekmez. Ağırlık Hugging Face'teki resmî `naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric` deposundan ilk çalıştırmada iner (2,75 GB). Çalıştırma: `python araclar/gpu_calistir.py asama-4/.venv-gpu/Scripts/python.exe asama-4/kod/0031_mast3r_eslesme.py` (tek GPU süreci; kilit bekler). Tohum sabit (`np.random.default_rng(0)`, `torch.manual_seed(0)`, `cv2.setRNGSeed(0)`). Bu derste kamera karesi yerine TUM RGB-D `fr1_xyz` kareleri ve OpenCV örnek görüntüleri kullanılır; Ders 4.6'nın değerlendirme kümesi o dersin betiğinden aynı tohumla yeniden üretilir.

Süre ve bellek sayıları bu makineye özgüdür (RTX 5070 Ti, RoPE2D CUDA çekirdeği yok). Tek çalıştırma 144 s sürer; GPU tepe belleği 4,40 GiB.

**Başlık ve sabitler.**

- `K_TUM`, `D_TUM`: TUM fr1 renk kamerasının iç parametreleri ve bozulma katsayıları (Ders 4.5, 4.6 ile aynı). `DERINLIK_OLCEK = 5000`: TUM derinlik PNG değeri bölü 5000 = metre.
- `ALT_ORNEK = 8`: FRM tohum ızgarasının adımı (README örneği); 512 × 384'te *k* = 3072. `KENAR = 3`: README örneğindeki gibi kenardaki 3 piksellik şeritteki eşleşmeler atılır.
- `CIHAZ`: CUDA varsa `"cuda"`. `senk()`: yalnız CUDA'da `torch.cuda.synchronize()`. `torch.set_float32_matmul_precision("highest")`: float32 çarpımda daha düşük duyarlıklı TF32 yoluna izin verilmez; iç çarpım sıralaması kesin kalır.
- `sys.path.insert(0, REPO)` ve `import mast3r.utils.path_to_dust3r`: resmî depoyu ve `dust3r` alt modülünü içe aktarılabilir yapar. İçe aktarılanlar: `fast_reciprocal_NNs`, `bruteforce_reciprocal_nns` (FRM ve bloklu tam arama), `InfoNCE` (eğitim kaybı), `_make_overlapping_grid`, `select_pairs_of_crops` (kaba-ince), `loss_of_one_batch`, `collate_with_cat` (ileri geçiş).
- `modul_yukle`: adı rakamla başlayan `0028_eslesme_karsilastirma.py`'yi modül olarak yükler. Oradan `kume_kur` (53 çift), `SpLg` (SuperPoint + LightGlue, *N* = 1024), `aktar`, `kose_hatasi`, `mma`, `RANSAC_ESIK` (3 px) aynen kullanılır; ölçüt iki derste aynıdır.

**1. bölüm işlevleri (elle örnek).**

- `infonce_makale(D1, D2, tau)`: düzeltilmiş (10)-(11). `S = D1 @ D2.T / tau` logit matrisidir. `np.diag(S) - np.log(np.exp(S).sum(0))`: her doğru eşin sütun softmax'ındaki log payı (`Σ_k s_τ (k, j)`); `sum(1)` satır yönü. Kayıp ikisinin toplamının eksisidir.
- `frm(nn12, nn21, U0, en_cok)`: (15)'in resmî koddaki biçimi. `U` tohumlar, `V` karşılıkları; `eskiU`, `eskiV` bir önceki yineleme. Her yinelemede: aktif tohumlar için `V = nn12(U)`; *V* değişmediyse döngü kapanmıştır (`aktif &= eskiV != V`); sonra `U = nn21(V)`; *U* değişmediyse döngü kapanmıştır. `sayac` her adımdaki aktif tohum sayısıdır. Sonunda yakınsamış tohumların `(U, V)` çiftleri tekilleştirilir; aynı havzadaki tohumlar tek çifte iner.
- `tam_karsilikli(nnA, nnB)`: (13). *i*'nin komşusu *j* = `nnA[i]`; `nnB[nnA] == i` ise karşılıklıdır.
- `elle_ornek`: 1a InfoNCE (iki sıcaklık, makalenin işareti, rastgele 5 × 24 tanımlayıcıda resmî sınıfla fark); 1b 1B FRM, tam küme ve resmî `fast_reciprocal_NNs` (resmî işlev 2B ızgara ister; tohum satırı *y* = *S*/2 = 1 olduğu için değerler 1. satıra, birbirine eşlenen uzak değerler 0. satıra konur); 1c maliyet sayıları ve `_make_overlapping_grid` ile pencere sayısı.

**Yardımcılar.**

- `gorunum(img, W, H, idx)`: ağ girdisi. Gri görüntü üç kanala çoğaltılır; `INTER_AREA` ile *W*×*H*'ye küçültülür; [0, 1]'e bölünür; (*x* − 0,5)/0,5 ile [−1, 1]'e taşınır (dust3r `ImgNorm`). Sözlük: `img` (1, 3, H, W), `true_shape`, `idx`, `instance`. İkinci dönüş: piksel merkezi kuralıyla küçültme matrisinin tersi *T*; ağ pikselini özgün piksele taşır.
- `ag(model, v1, v2)`: resmî `loss_of_one_batch` ile ileri geçiş, kayıp yok (`criterion=None`). Çıktı `pred1`: `pts3d` (`X^(1,1)`), `conf`, `desc` (*D*¹), `desc_conf`; `pred2`: `pts3d_in_other_view` (`X^(2,1)`), `conf`, `desc` (*D*²). `torch.inference_mode` gradyan kaydını kapatır.
- `esle(p1, p2, kip)`: tanımlayıcıda README'deki çağrı (`dist='dot'`, `block_size=2**13`, GPU). 3B noktada makale §4.1 ve resmî `extract_correspondences_nonsym` gibi CPU'da K-d ağacı (`device='cpu'`, `workers=8`). Dönüş: kenar şeridi atılmış (*x*, *y*) piksel çiftleri.
- `ozgune(T, x)`: Ders 4.6'nın `aktar`'ıyla homojen dönüşüm.
- `tum_listeleri`, `quat_R`, `poz_gt`: TUM listelerini okur; yer gerçeği dörtlüsünden dönme matrisi; en yakın zaman damgalı poz (kameradan dünyaya).
- `umeyama(P, Q, olcek)`: Ders 4.5'teki benzerlik hizalaması (SVD, yansıma düzeltmesi, ölçek `s = tr(DS)/σ_P^2`). O betik üst düzeyde çalıştığı için içe aktarılamaz; işlev aynen kopyalandı.
- `epi_hata(x1, x2, R21, t21)`: yer gerçeği pozuyla Sampson epipolar uzaklığı. Bozulma `undistortPoints` ile giderilir, normalleştirilmiş koordinatta `E = [t]_(×) R` (Ders 4.4), *d* = (*b*ᵀ*Ea*)²/((*Ea*)₁² + (*Ea*)₂² + (*E*ᵀ*b*)₁² + (*E*ᵀ*b*)₂²)'nin kökü *f*ₓ ile piksele çevrilir. Epipolar doğru boyunca kaymayı görmez: gerçek hatanın alt sınırıdır. Derinlik haritası burada kullanılmaz: TUM'da derinlik ve renk karesi 13 ms ayrıdır, kamera hızlıdır; derinlikle aktarım birkaç piksellik yapay hata ekler (geliştirme sırasında görüldü).
- `kapsama(x)`: eşleşmelerin düştüğü 32×32 hücrelerin oranı (Ek B.2'deki "daha düzgün dağılım" savının basit ölçüsü).

**3-7. bölümler.**

- `tum_cifti`: TUM 100. ve 110. kareler (yer gerçeği 14,2 cm, 1,97°). Ağ bir kez koşar. Tanımlayıcı ve 3B nokta eşlemesi, SuperPoint + LightGlue ile epipolar hata. Sonra FRM özellikleri: `bruteforce_reciprocal_nns` ile tam `M`; kendi `frm`'imiz (GPU'da 512'lik parçalarla iç çarpım ve `argmax`) ile `M_k`; resmî `fast_reciprocal_NNs` (`ret_xy=False`: düz dizin) ile aynı küme mi; `M_k ⊆ M` ve `|M_k| ≤ k`. Tam küme ile FRM kümesinin epipolar doğruluğu ve kapsaması. Son olarak metrik ölçek: `X^(1,1)`'in *z* bileşeni TUM derinliğiyle piksel piksel bölünür, medyan alınır.
- `mast3r_degerlendir(model, ciftler, kip)`: Ders 4.6'nın 53 çifti. 640 × 480 → 512 × 384 (ölçek 0,8); graf çifti 640 × 512 → 512 × 400 (x 0,8, y 0,78125). Eşleşmeler özgün koordinata taşınır; hata ‖*π*(*Hx*₁) − *x*₂‖; MAGSAC (3 px, güven 0,999) ile *Ĥ* ve köşe hatası. `splg_degerlendir` aynı işi SuperPoint + LightGlue ile yapar.
- `kaba_ince(model)`: graf1-graf3 özgün 800 × 640 boyutta, yer gerçeği `H1to3p.xml`. Kaba: 512 × 400'de eşle, özgüne taşı. İnce: resmî `select_pairs_of_crops` pencere çiftlerini seçer (512 × 384, %50 örtüşme, açgözlü %90); her çift ağdan geçer, FRM, pencere köşesi eklenerek özgün koordinata taşınır, hepsi birleştirilir.
- `olc` ve `sure`: ısınma 5, tekrar 20, her tekrarın sonunda `senk()`, medyan ms. MASt3R: ön işleme (iki görüntü) + ağ (çift) + FRM. SuperPoint + LightGlue: iki çıkarma + eşleme. Ders 4.6'nın "kare" tanımı (bir çıkarma + bir eşleme) da yazdırılır; MASt3R'da görüntü başına çıkarma yoktur.
- `seyrek_hizalama(model, adim)`: TUM'dan 0, 100, …, 700. kareler (8 kare). Resmî `load_images` (512 × 384), `make_pairs` (tam çizge, simetrik), `sparse_global_alignment` (demo varsayılanları: lr1 = 0,07, niter1 = 300, lr2 = 0,01, niter2 = 300, derinlik de eniyilenir). `kinematic_mode="mst"`: varsayılan hiyerarşik kümeleme yolu bu SciPy sürümünde (1.18) `scipy.cluster.hierarchy.distance` adına eriştiği için hata verir; en küçük yayılan ağaç yolu resmî seçenektir. Kod önbelleği önce siler. Resmî kodun çıktısı bir tampona alınır; yalnız son kayıp ve odak satırları yazdırılır. Kamera merkezleri yer gerçeğine Umeyama ile hizalanır: ölçekli (Sim(3)) ve ölçeksiz (SE(3), *s* = 1).
- Şekil işlevleri: `sekil_frm` (aktif tohum sayısı; tam küme ve FRM kümesinin dağılımı), `sekil_eslesmeler` (graf çiftinde üç yöntem), `sekil_karsilastirma` (MMA eğrisi ve ms çubuğu), `sekil_sfm` (kamera merkezleri).

```
"""Ders 0031 — MASt3R: eşlemeli nokta haritası ve SfM'e yerleşim.

Bölümler:
  1. Elle örnek (CPU, model yok): InfoNCE (MAST3R (10)-(11)) ve resmî InfoNCE sınıfı;
     1B hızlı karşılıklı eşleme (FRM) ve resmî fast_reciprocal_NNs; maliyet ve pencere sayısı
  2. Model: resmî depo, naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric
  3. İki TUM karesi: tanımlayıcı eşleme ve 3B nokta eşlemesi; derinlik + yer gerçeği pozuyla
     eşleşme hatası; FRM özellikleri (alt küme, |M_k| <= k, aktif nokta sayısı); metrik ölçek
  4. Ders 0028 değerlendirme kümesi (53 çift): MMA@1/3/5 ve MAGSAC sonrası köşe hatası;
     MASt3R (tanımlayıcı), MASt3R (3B nokta), SuperPoint + LightGlue
  5. Kaba-ince eşleme: graf1-graf3 tam çözünürlükte (800x640), kaba ve kaba-ince
  6. Süre: çift başına ms (ısınma 5, tekrar 20, medyan); MASt3R ve SuperPoint + LightGlue
  7. MASt3R-SfM'in seyrek küresel hizalaması (resmî sparse_global_alignment), 8 TUM karesi;
     yer gerçeğine göre ATE ve Umeyama ölçeği
  8. Şekiller

Bu derste kamera karesi yerine TUM RGB-D fr1_xyz kareleri ve OpenCV örnekleri kullanılır.
GPU betiği: araclar/gpu_calistir.py ile çalıştırılır. Süreler bu makineye özgüdür.
Lisans: MASt3R kodu ve ağırlıkları CC BY-NC-SA 4.0 (ticari olmayan kullanım).
"""
import contextlib
import importlib.util
import io
import platform
import shutil
import sys
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
import torch

KOD = Path(__file__).resolve().parent
A4 = KOD.parent
CIKTI = KOD / "cikti"
CIKTI.mkdir(exist_ok=True)
REPO = A4 / "veri" / "repolar" / "mast3r"
TUM = A4 / "veri" / "tum" / "rgbd_dataset_freiburg1_xyz"
VERI = A4 / "veri" / "opencv"
ONBELLEK = A4 / ".denetim" / "0031_sfm_onbellek"
MODEL_ADI = "naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric"
# TUM fr1 iç parametreleri ve bozulması (Ders 0024, 0027 ile aynı); derinlik PNG / 5000 = metre
K_TUM = np.array([[517.3, 0, 318.6], [0, 516.5, 255.3], [0, 0, 1]])
D_TUM = np.array([0.2624, -0.9531, -0.0054, 0.0026, 1.1633])
DERINLIK_OLCEK = 5000.0
ESIKLER = (1, 3, 5)
ALT_ORNEK = 8                              # FRM tohum ızgarası adımı (README örneği)
KENAR = 3                                  # README: kenardaki 3 piksellik şeridi at
sys.path.insert(0, str(REPO))
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)  # Türkçe harf, satır satır yaz
np.set_printoptions(precision=4, suppress=True)
torch.manual_seed(0)
cv2.setRNGSeed(0)
rng = np.random.default_rng(0)             # tohum sabit
torch.set_float32_matmul_precision("highest")  # float32 çarpımda TF32 yok: iç çarpım sıralaması kesin
CIHAZ = "cuda" if torch.cuda.is_available() else "cpu"


def senk():
    """CUDA çekirdekleri eşzamansızdır: süre ölçümünde ve bellek okumada bitmelerini bekle."""
    if CIHAZ == "cuda":
        torch.cuda.synchronize()

import mast3r.utils.path_to_dust3r  # noqa: E402,F401  (dust3r alt modülünü yola ekler)
from mast3r.fast_nn import fast_reciprocal_NNs, bruteforce_reciprocal_nns  # noqa: E402
from mast3r.losses import InfoNCE  # noqa: E402
from mast3r.utils.coarse_to_fine import _make_overlapping_grid, select_pairs_of_crops  # noqa: E402
from dust3r.inference import loss_of_one_batch  # noqa: E402
from dust3r.utils.device import collate_with_cat  # noqa: E402


def modul_yukle(ad, yol):
    """Adı rakamla başlayan ders betiğini modül olarak yükle (Ders 0028'in işlevleri)."""
    spec = importlib.util.spec_from_file_location(ad, yol)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


e28 = modul_yukle("e0028", KOD / "0028_eslesme_karsilastirma.py")


def baslik(s):
    print()
    print(f"== {s} ==")


# ---------------------------------------------------------------- 1. elle örnek
def infonce_makale(D1, D2, tau):
    """MAST3R (10)-(11). D1[i] ile D2[i] eşleşir (i = 0..n-1). Benzerlik D1 D2^T / tau.
    Dönüş: toplam kayıp ve iki terim (sütun yönü: sum_k s(k,j); satır yönü: sum_k s(i,k))."""
    S = D1 @ D2.T / tau
    log_sutun = np.diag(S) - np.log(np.exp(S).sum(0))      # ln s(i,i) / sum_k s(k,i)
    log_satir = np.diag(S) - np.log(np.exp(S).sum(1))      # ln s(i,i) / sum_k s(i,k)
    return float(-(log_sutun + log_satir).sum()), log_sutun, log_satir


def frm(nn12, nn21, U0, en_cok=10):
    """Hızlı karşılıklı eşleme (MAST3R §3.3, (15)); resmî koddaki gibi U ve V denetimi.
    nn12: I1 dizinlerinden I2'deki en yakın komşu dizinlerine; nn21 tersi.
    Dönüş: (i, j) çiftleri (sıralı, tekil) ve her yinelemedeki aktif tohum sayısı."""
    U = np.array(U0, dtype=np.int64)
    V = np.full_like(U, -1)
    eskiU, eskiV = U.copy(), V.copy()
    aktif = np.ones(len(U), bool)
    sayac = [int(aktif.sum())]
    for t in range(en_cok):
        V[aktif] = nn12(U[aktif])                  # U^t -> V^t
        aktif &= eskiV != V                        # V değişmediyse döngü kapandı
        U[aktif] = nn21(V[aktif])                  # V^t -> U^{t+1}
        aktif &= eskiU != U                        # U değişmediyse döngü kapandı
        sayac.append(int(aktif.sum()))
        if not aktif.any():
            break
        eskiU[:], eskiV[:] = U, V
    yakin = ~aktif
    ciftler = np.unique(np.stack([U[yakin], V[yakin]], 1), axis=0)
    return ciftler, sayac


def tam_karsilikli(nnA, nnB):
    """Bütün karşılıklı en yakın komşular M (MAST3R (13)): j = nnA[i] ve i = nnB[j]."""
    i = np.arange(len(nnA))
    tut = nnB[nnA] == i
    return np.stack([i[tut], nnA[tut]], 1)


def elle_ornek():
    baslik("1a. Elle örnek: InfoNCE (2 eşleşme, d = 2)")
    D1 = np.array([[1.0, 0.0], [0.0, 1.0]])
    D2 = np.array([[0.8, 0.6], [0.6, 0.8]])
    print("D1 D2^T =\n", D1 @ D2.T)
    for tau in (0.1, 1.0):
        L, ls, lr = infonce_makale(D1, D2, tau)
        p = np.exp(ls)
        resmi = InfoNCE(mode="proper", temperature=tau, reduction="none")(
            torch.tensor(D1[None]), torch.tensor(D2[None]))
        print(f"tau = {tau}: doğru eşin softmax payı (sütun) = {p}, (satır) = {np.exp(lr)}")
        print(f"   eşleşme başına kayıp = {-(ls + lr)}, toplam = {L:.6f}; "
              f"resmî InfoNCE(mode='proper') = {resmi.numpy()} -> fark {abs(resmi.sum().item() - L):.1e}")
    S = D1 @ D2.T
    yanlis = np.exp(-0.1 * S)                      # makaledeki (11)'in işaretiyle
    print("işaret denetimi: exp(-tau s) satır payı (tau = 0.1):", yanlis[0] / yanlis[0].sum(),
          "-> yanlış eşi ödüllendirir; resmî kod exp(s / tau) kullanır")
    D1r = rng.normal(size=(5, 24))
    D2r = D1r + 0.5 * rng.normal(size=(5, 24))
    D1r /= np.linalg.norm(D1r, axis=1, keepdims=True)
    D2r /= np.linalg.norm(D2r, axis=1, keepdims=True)
    L5, _, _ = infonce_makale(D1r, D2r, 0.07)
    r5 = InfoNCE(mode="proper", temperature=0.07, reduction="none")(
        torch.tensor(D1r[None]), torch.tensor(D2r[None])).sum().item()
    print(f"rastgele 5 x 24: bizim {L5:.6f}, resmî {r5:.6f}, fark {abs(L5 - r5):.1e} "
          f"(resmî sınıf float32 hesaplar; eşik 1e-5: {'geçti' if abs(L5 - r5) < 1e-5 else 'KALDI'})")

    baslik("1b. Elle örnek: 1B hızlı karşılıklı eşleme (4 + 4 piksel)")
    d1 = np.array([0.0, 0.40, 0.52, 1.0])
    d2 = np.array([0.1, 0.50, 0.90, 0.97])
    uz = np.abs(d1[:, None] - d2[None])
    nnA, nnB = uz.argmin(1), uz.argmin(0)
    print("uzaklık |d1_i - d2_j| =\n", uz)
    print("NN2(a_i) =", nnA, "| NN1(b_j) =", nnB)
    M = tam_karsilikli(nnA, nnB)
    print("tam karşılıklı küme M (a, b):", M.tolist())
    U0 = np.array([1, 3])                      # S = 2 ızgarası: x = S//2 = 1, 1 + S = 3 -> a1, a3
    Mk, sayac = frm(lambda u: nnA[u], lambda v: nnB[v], U0)
    print("tohumlar U0 =", U0.tolist(), "| FRM sonucu M_k:", Mk.tolist(), "| aktif:", sayac)
    # resmî işlev 2B ızgara ister ve tohumu y = S//2 = 1 satırından alır: değerler 1. satırda,
    # 0. satırda kendi aralarında eşleşen uzak değerler (10..40) var; onlar tohum olmaz
    uzak = np.array([10.0, 20.0, 30.0, 40.0])
    P1 = torch.tensor(np.stack([uzak, d1])).reshape(2, 4, 1)
    P2 = torch.tensor(np.stack([uzak, d2])).reshape(2, 4, 1)
    x1, x2 = fast_reciprocal_NNs(P1, P2, subsample_or_initxy1=2, device="cpu")
    print("resmî fast_reciprocal_NNs (S = 2, KD ağacı): a =", x1[:, 0].tolist(), "b =", x2[:, 0].tolist(),
          "satır", x1[:, 1].tolist(), "| aynı mı:",
          sorted(zip(x1[:, 0].tolist(), x2[:, 0].tolist())) == [tuple(c) for c in Mk.tolist()])
    print(f"M_k, M'nin alt kümesi: {set(map(tuple, Mk.tolist())) <= set(map(tuple, M.tolist()))}; "
          f"|M_k| = {len(Mk)} <= k = {len(U0)}")

    baslik("1c. Maliyet ve kaba-ince pencere sayısı")
    W, H, d = 512, 384, 24
    WH = W * H
    k = (W // ALT_ORNEK) * (H // ALT_ORNEK)
    print(f"W x H = {WH}; tam karşılıklı arama {WH}^2 x d = {WH * WH * d:.3e} çarpma-toplama")
    print(f"k = (512/8) x (384/8) = {k}; bir FRM yarım adımı k x WH x d = {k * WH * d:.3e}; "
          f"oran WH / k = {WH / k:.0f}")
    print(f"benzerlik matrisinin tamamı float32: {WH * WH * 4 / 2 ** 30:.0f} GiB")
    for (h, w) in [(1200, 1600), (640, 800)]:
        g = _make_overlapping_grid(h, w, 512, 0.5)
        print(f"{w}x{h} görüntü, 512'lik pencere, %50 örtüşme: pencere boyu "
              f"{g[0, 2] - g[0, 0]}x{g[0, 3] - g[0, 1]}, x başlangıçları {sorted(set(g[:, 0].tolist()))}, "
              f"y başlangıçları {sorted(set(g[:, 1].tolist()))} -> {len(g)} pencere; "
              f"bütün çiftler {len(g) ** 2}")


# ---------------------------------------------------------------- yardımcılar
def gorunum(img, W, H, idx):
    """MASt3R girdisi: RGB [0, 1] -> (x - 0.5) / 0.5 (dust3r ImgNorm). Gri görüntü 3 kanala çoğaltılır.
    Dönüş: görünüm sözlüğü ve özgün koordinata dönüş matrisi (piksel merkezi kuralı)."""
    if img.ndim == 2:
        img = np.repeat(img[..., None], 3, axis=2)
    h0, w0 = img.shape[:2]
    r = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    t = torch.from_numpy((r - 0.5) / 0.5).permute(2, 0, 1)[None]
    sx, sy = W / w0, H / h0
    S = np.array([[sx, 0, 0.5 * sx - 0.5], [0, sy, 0.5 * sy - 0.5], [0, 0, 1.0]])
    return dict(img=t, true_shape=np.int32([[H, W]]), idx=idx, instance=str(idx)), np.linalg.inv(S)


@torch.inference_mode()
def ag(model, v1, v2):
    """Resmî loss_of_one_batch ile ileri geçiş; çıktılar GPU'da kalır."""
    sonuc = loss_of_one_batch(collate_with_cat([(dict(v1), dict(v2))]), model, None, CIHAZ)
    return sonuc["pred1"], sonuc["pred2"]


def kenar_suz(x1, x2, W1, H1, W2, H2):
    tut = ((x1[:, 0] >= KENAR) & (x1[:, 0] < W1 - KENAR) & (x1[:, 1] >= KENAR) & (x1[:, 1] < H1 - KENAR)
           & (x2[:, 0] >= KENAR) & (x2[:, 0] < W2 - KENAR) & (x2[:, 1] >= KENAR) & (x2[:, 1] < H2 - KENAR))
    return x1[tut], x2[tut]


def esle(p1, p2, kip="desc"):
    """Tanımlayıcı: README'deki çağrı (GPU, iç çarpım, 8192'lik bloklar). 3B nokta: makale §4.1 ve
    resmî extract_correspondences_nonsym gibi CPU'da K-d ağacı. Dönüş: (n, 2) x, y piksel."""
    if kip == "desc":
        A, B = p1["desc"][0], p2["desc"][0]
        x1, x2 = fast_reciprocal_NNs(A, B, subsample_or_initxy1=ALT_ORNEK, device=CIHAZ,
                                     dist="dot", block_size=2 ** 13)
    else:
        A, B = p1["pts3d"][0], p2["pts3d_in_other_view"][0]
        x1, x2 = fast_reciprocal_NNs(A, B, subsample_or_initxy1=ALT_ORNEK, device="cpu", workers=8)
    H1, W1 = A.shape[:2]
    H2, W2 = B.shape[:2]
    return kenar_suz(x1, x2, W1, H1, W2, H2)


def ozgune(T, x):
    """Ağ çözünürlüğündeki pikselleri özgün görüntüye taşı."""
    return e28.aktar(T, x.astype(np.float64))


def tum_listeleri():
    def oku(ad):
        satir = [s.split() for s in (TUM / ad).read_text().splitlines() if not s.startswith("#")]
        return satir
    rgb = [(float(a), b) for a, b in oku("rgb.txt")]
    der = [(float(a), b) for a, b in oku("depth.txt")]
    gt = np.array([[float(x) for x in s] for s in oku("groundtruth.txt")])
    return rgb, der, gt


def quat_R(qx, qy, qz, qw):
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)]])


def poz_gt(gt, ts):
    """En yakın zaman damgalı yer gerçeği: kameradan dünyaya R, t."""
    s = gt[np.argmin(np.abs(gt[:, 0] - ts))]
    return quat_R(*s[4:8]), s[1:4]


def umeyama(P, Q, olcek=True):
    """Q ~ s R P + t (Ders 0024'teki işlevin aynısı; o betik modül olarak yüklenemez)."""
    n = len(P)
    mp, mq = P.mean(0), Q.mean(0)
    Pc, Qc = P - mp, Q - mq
    sp2 = (Pc ** 2).sum() / n
    U, dd, Vt = np.linalg.svd(Qc.T @ Pc / n)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    s = np.trace(np.diag(dd) @ S) / sp2 if olcek else 1.0
    return s, R, mq - s * R @ mp


def epi_hata(x1, x2, R21, t21):
    """Yer gerçeği pozuna göre Sampson epipolar uzaklığı (px). Bozulma giderilir, normalleştirilmiş
    koordinatta E = [t]x R (Ders 16), sonuç fx ile piksele çevrilir. Epipolar doğru boyunca kayma
    görünmez: bu, gerçek eşleşme hatasının alt sınırıdır."""
    a = cv2.undistortPoints(x1[:, None].astype(np.float64), K_TUM, D_TUM)[:, 0]
    b = cv2.undistortPoints(x2[:, None].astype(np.float64), K_TUM, D_TUM)[:, 0]
    t = t21
    E = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]]) @ R21
    a = np.c_[a, np.ones(len(a))]
    b = np.c_[b, np.ones(len(b))]
    Ea, Etb = a @ E.T, b @ E
    pay = np.sum(b * Ea, 1) ** 2
    payda = Ea[:, 0] ** 2 + Ea[:, 1] ** 2 + Etb[:, 0] ** 2 + Etb[:, 1] ** 2
    return np.sqrt(pay / payda) * K_TUM[0, 0]


def kapsama(x, W=640, H=480, hucre=32):
    """Eşleşmelerin kapladığı 32x32 hücre oranı."""
    h = set(map(tuple, (x // hucre).astype(int).tolist()))
    return len(h) / ((W // hucre) * (H // hucre))


# ---------------------------------------------------------------- 3. iki TUM karesi
def tum_cifti(model, splg):
    baslik("3. İki TUM karesi: tanımlayıcı ve 3B nokta eşlemesi, epipolar hata, FRM, metrik ölçek")
    rgb, der, gt = tum_listeleri()
    iA, iB = 100, 110
    imA = cv2.cvtColor(cv2.imread(str(TUM / rgb[iA][1])), cv2.COLOR_BGR2RGB)
    imB = cv2.cvtColor(cv2.imread(str(TUM / rgb[iB][1])), cv2.COLOR_BGR2RGB)
    dts = np.array([d[0] for d in der])
    jd = int(np.argmin(np.abs(dts - rgb[iA][0])))
    zA = cv2.imread(str(TUM / der[jd][1]), cv2.IMREAD_UNCHANGED).astype(np.float64) / DERINLIK_OLCEK
    RA, tA = poz_gt(gt, rgb[iA][0])
    RB, tB = poz_gt(gt, rgb[iB][0])
    R21, t21 = RB.T @ RA, RB.T @ (tA - tB)
    aci = np.degrees(np.arccos(np.clip((np.trace(R21) - 1) / 2, -1, 1)))
    print(f"kare {iA} ve {iB}: yer gerçeği öteleme {np.linalg.norm(t21) * 100:.1f} cm, dönme {aci:.2f}°; "
          f"derinlik-renk zaman farkı {abs(dts[jd] - rgb[iA][0]) * 1e3:.1f} ms")
    v1, T1 = gorunum(imA, 512, 384, 0)
    v2, T2 = gorunum(imB, 512, 384, 1)
    p1, p2 = ag(model, v1, v2)
    D1, D2 = p1["desc"][0], p2["desc"][0]
    nrm = D1.norm(dim=-1)
    print(f"çıktı boyutları: pts3d {tuple(p1['pts3d'].shape)}, desc {tuple(p1['desc'].shape)}, "
          f"conf {tuple(p1['conf'].shape)}; tanımlayıcı normu min {nrm.min():.4f} max {nrm.max():.4f}")
    sonuc = {}
    for kip in ("desc", "3d"):
        x1, x2 = esle(p1, p2, kip)
        X1, X2 = ozgune(T1, x1), ozgune(T2, x2)
        e = epi_hata(X1, X2, R21, t21)
        sonuc[kip] = (X1, X2, e)
        print(f"MASt3R {'tanımlayıcı' if kip == 'desc' else '3B nokta   '}: {len(x1):5d} eşleşme | "
              f"epipolar hata medyanı {np.median(e):6.3f} px | "
              + " ".join(f"@{t} {np.mean(e <= t):.4f}" for t in ESIKLER))
    gA = cv2.cvtColor(imA, cv2.COLOR_RGB2GRAY)
    gB = cv2.cvtColor(imB, cv2.COLOR_RGB2GRAY)
    f1, f2 = splg.cikar(gA), splg.cikar(gB)
    m = splg.esle(f1, f2)
    q1, q2 = splg.noktalar(f1)[m[:, 0]], splg.noktalar(f2)[m[:, 1]]
    e = epi_hata(q1, q2, R21, t21)
    print(f"SuperPoint + LightGlue: {len(m):5d} eşleşme | epipolar hata medyanı {np.median(e):6.3f} px | "
          + " ".join(f"@{t} {np.mean(e <= t):.4f}" for t in ESIKLER))
    print("not: epipolar hata, epipolar doğru boyunca kaymayı görmez (alt sınır) ve yer gerçeği pozunun "
          "zaman eşleme hatasını içerir")

    # FRM özellikleri gerçek tanımlayıcılarda
    print("-- FRM özellikleri (512x384, d = 24) --")
    A, B = D1.reshape(-1, 24), D2.reshape(-1, 24)
    senk()
    b = time.perf_counter()
    nnA, nnB = bruteforce_reciprocal_nns(A, B, device=CIHAZ, block_size=2 ** 13, dist="dot")
    senk()
    t_tam = time.perf_counter() - b
    M = tam_karsilikli(nnA, nnB)
    W = 512
    y0, x0 = np.mgrid[ALT_ORNEK // 2:384:ALT_ORNEK, ALT_ORNEK // 2:512:ALT_ORNEK].reshape(2, -1)
    U0 = x0 + W * y0
    def nn(Q, DB):
        """Q'daki dizinler için DB'de en büyük iç çarpım (birim norm: en küçük L2); 512'lik parçalar."""
        def f(idx):
            q = torch.from_numpy(idx).to(CIHAZ)
            return torch.cat([(Q[q[i:i + 512]] @ DB.T).argmax(1) for i in range(0, len(q), 512)]).cpu().numpy()
        return f

    senk()
    b = time.perf_counter()
    Mk, sayac = frm(nn(A, B), nn(B, A), U0)
    senk()
    t_hizli = time.perf_counter() - b
    r1, r2 = fast_reciprocal_NNs(D1, D2, subsample_or_initxy1=ALT_ORNEK, device=CIHAZ, dist="dot",
                                 block_size=2 ** 13, ret_xy=False)
    resmi = set(zip(r1.tolist(), r2.tolist()))
    bizim = set(map(tuple, Mk.tolist()))
    print(f"tam karşılıklı küme |M| = {len(M)} ({t_tam * 1e3:.1f} ms, {CIHAZ}, bloklu); "
          f"tohum k = {len(U0)}; FRM |M_k| = {len(Mk)} ({t_hizli * 1e3:.1f} ms)")
    print(f"aktif tohum sayısı yinelemeye göre: {sayac}")
    print(f"|M_k| <= k: {len(Mk) <= len(U0)}; M_k, M'nin alt kümesi: {bizim <= set(map(tuple, M.tolist()))}; "
          f"resmî fast_reciprocal_NNs ile aynı küme: {bizim == resmi}")
    # tam küme ve FRM kümesinin doğruluğu ve kapsaması (özgün koordinatta)
    for ad, C in (("tam M", M), ("FRM M_k", Mk)):
        xa = np.c_[C[:, 0] % W, C[:, 0] // W]
        xb = np.c_[C[:, 1] % W, C[:, 1] // W]
        xa, xb = kenar_suz(xa, xb, 512, 384, 512, 384)
        Xa, Xb = ozgune(T1, xa), ozgune(T2, xb)
        e = epi_hata(Xa, Xb, R21, t21)
        print(f"{ad:8s}: {len(xa):6d} eşleşme | epipolar @3 {np.mean(e <= 3):.4f} | "
              f"32x32 hücre kapsaması {kapsama(Xa):.4f} | x std {Xa[:, 0].std():.1f}, y std {Xa[:, 1].std():.1f}")
        sonuc[ad] = Xa

    # metrik ölçek: tahmin edilen derinlik (z) ile TUM derinliği
    z_t = p1["pts3d"][0][..., 2].cpu().numpy()
    yy, xx = np.mgrid[0:384, 0:512]
    X = ozgune(T1, np.c_[xx.ravel(), yy.ravel()].astype(float))
    zg = zA[np.round(X[:, 1]).astype(int).clip(0, 479), np.round(X[:, 0]).astype(int).clip(0, 639)]
    ok = zg > 0
    oran = z_t.ravel()[ok] / zg[ok]
    print(f"metrik ölçek: z_tahmin / z_TUM medyanı {np.median(oran):.4f} "
          f"(%25-%75: {np.percentile(oran, 25):.4f}-{np.percentile(oran, 75):.4f}), {ok.sum()} piksel; "
          f"TUM derinliği medyanı {np.median(zg[ok]):.3f} m, tahmin medyanı {np.median(z_t.ravel()[ok]):.3f} m")
    sonuc["sayac"] = sayac
    sonuc["imA"], sonuc["imB"] = imA, imB
    return sonuc


# ---------------------------------------------------------------- 4. Ders 0028 kümesi
def mast3r_degerlendir(model, ciftler, kip):
    sonuc = []
    for ad, kat, g1, g2, Hm in ciftler:
        h1, w1 = g1.shape
        Hn = 384 if h1 == 480 else 400                 # 640x480 -> 512x384; 640x512 -> 512x400
        v1, T1 = gorunum(g1, 512, Hn, 0)
        v2, T2 = gorunum(g2, 512, Hn, 1)
        p1, p2 = ag(model, v1, v2)
        x1, x2 = esle(p1, p2, kip)
        q1, q2 = ozgune(T1, x1), ozgune(T2, x2)
        hata = np.linalg.norm(e28.aktar(Hm, q1) - q2, axis=1) if len(q1) else np.zeros(0)
        H_est = None
        if len(q1) >= 4:
            H_est, _ = cv2.findHomography(q1, q2, cv2.USAC_MAGSAC, e28.RANSAC_ESIK,
                                          confidence=0.999, maxIters=10000)
        sonuc.append(dict(ad=ad, kat=kat, m=len(q1), hata=hata,
                          ke=e28.kose_hatasi(Hm, H_est, w1, h1), q1=q1, q2=q2))
    return sonuc


def splg_degerlendir(splg, ciftler):
    sonuc = []
    for ad, kat, g1, g2, Hm in ciftler:
        f1, f2 = splg.cikar(g1), splg.cikar(g2)
        m = splg.esle(f1, f2)
        q1, q2 = splg.noktalar(f1)[m[:, 0]], splg.noktalar(f2)[m[:, 1]]
        hata = np.linalg.norm(e28.aktar(Hm, q1) - q2, axis=1) if len(m) else np.zeros(0)
        H_est = None
        if len(m) >= 4:
            H_est, _ = cv2.findHomography(q1, q2, cv2.USAC_MAGSAC, e28.RANSAC_ESIK,
                                          confidence=0.999, maxIters=10000)
        sonuc.append(dict(ad=ad, kat=kat, m=len(m), hata=hata,
                          ke=e28.kose_hatasi(Hm, H_est, g1.shape[1], g1.shape[0]), q1=q1, q2=q2))
    return sonuc


# ---------------------------------------------------------------- 5. kaba-ince
def kaba_ince(model):
    baslik("5. Kaba-ince eşleme: graf1 -> graf3, 800x640 tam çözünürlük")
    g1 = cv2.imread(str(VERI / "graf1.png"))[..., ::-1].copy()
    g3 = cv2.imread(str(VERI / "graf3.png"))[..., ::-1].copy()
    fs = cv2.FileStorage(str(VERI / "H1to3p.xml"), cv2.FILE_STORAGE_READ)
    H13 = fs.getNode("H13").mat()
    fs.release()
    h, w = g1.shape[:2]
    v1, T1 = gorunum(g1, 512, 400, 0)
    v2, T2 = gorunum(g3, 512, 400, 1)
    p1, p2 = ag(model, v1, v2)
    x1, x2 = esle(p1, p2, "desc")
    k1, k2 = ozgune(T1, x1), ozgune(T2, x2)

    def rapor(ad, q1, q2, ek=""):
        e = np.linalg.norm(e28.aktar(H13, q1) - q2, axis=1)
        H_est, _ = cv2.findHomography(q1, q2, cv2.USAC_MAGSAC, e28.RANSAC_ESIK, confidence=0.999,
                                      maxIters=10000)
        print(f"{ad:10s}: {len(q1):6d} eşleşme | medyan hata {np.median(e):.3f} px | "
              + " ".join(f"MMA@{t} {np.mean(e <= t):.4f}" for t in ESIKLER)
              + f" | köşe hatası {e28.kose_hatasi(H13, H_est, w, h):.3f} px{ek}")
        return e

    rapor("kaba", k1, k2, " (512x400'de eşle, 800x640'a ölçekle)")
    pencereler = list(select_pairs_of_crops(g1, g3, k1.astype(np.float32), k2.astype(np.float32),
                                            maxdim=512, overlap=0.5,
                                            forced_resolution=[(384, 512), (384, 512)]))
    print(f"seçilen pencere çifti sayısı (kaba eşleşmelerin %90'ı kapsanana dek, açgözlü): {len(pencereler)}")
    t1, t2 = [], []
    for c1, c2, _ in pencereler:
        a = g1[c1[1]:c1[3], c1[0]:c1[2]]
        b = g3[c2[1]:c2[3], c2[0]:c2[2]]
        va, Ta = gorunum(a, 512, 384, 0)               # pencere zaten 512x384: ölçek 1
        vb, Tb = gorunum(b, 512, 384, 1)
        pa, pb = ag(model, va, vb)
        ya, yb = esle(pa, pb, "desc")
        t1.append(ozgune(Ta, ya) + c1[:2])
        t2.append(ozgune(Tb, yb) + c2[:2])
        print(f"  pencere {tuple(int(v) for v in c1)} -> {tuple(int(v) for v in c2)}: {len(ya)} eşleşme")
    e = rapor("kaba-ince", np.concatenate(t1), np.concatenate(t2))
    return e


# ---------------------------------------------------------------- 6. süre
def olc(f, isinma=5, tekrar=20):
    for _ in range(isinma):
        f()
    senk()
    t = np.empty(tekrar)
    for i in range(tekrar):
        b = time.perf_counter_ns()
        f()
        senk()                             # CUDA çekirdekleri eşzamansız: bitmesini bekle
        t[i] = (time.perf_counter_ns() - b) / 1e6
    return float(np.median(t))


def sure(model, splg, ciftler):
    baslik("6. Süre: çift başına ms (GPU, ısınma 5, tekrar 20, medyan)")
    i = [c[1] for c in ciftler].index("isik")
    _, _, g1, g2, _ = ciftler[i]
    print("ölçüm çifti:", ciftler[i][0], "640x480")
    v1, _ = gorunum(g1, 512, 384, 0)
    v2, _ = gorunum(g2, 512, 384, 1)
    p1, p2 = ag(model, v1, v2)
    t_on = olc(lambda: (gorunum(g1, 512, 384, 0), gorunum(g2, 512, 384, 1)))
    t_ag = olc(lambda: ag(model, v1, v2))
    t_frm = olc(lambda: esle(p1, p2, "desc"))
    t_3b = olc(lambda: esle(p1, p2, "3d"))
    f1, f2 = splg.cikar(g1), splg.cikar(g2)
    t_sp = olc(lambda: splg.cikar(g1))
    t_lg = olc(lambda: splg.esle(f1, f2))
    m_top = t_on + t_ag + t_frm
    s_top = 2 * t_sp + t_lg
    print(f"MASt3R: ön işleme {t_on:.2f} + ağ (çift) {t_ag:.2f} + FRM {t_frm:.2f} = {m_top:.2f} ms "
          f"({1000 / m_top:.1f} çift/s); 3B nokta FRM {t_3b:.2f} ms")
    print(f"SuperPoint + LightGlue: 2 x çıkarma {t_sp:.2f} + eşleme {t_lg:.2f} = {s_top:.2f} ms "
          f"({1000 / s_top:.1f} çift/s)")
    print(f"oran MASt3R / SP+LG = {m_top / s_top:.1f}")
    print("Ders 0028 tanımıyla (kare = 1 çıkarma + 1 eşleme): SP+LG "
          f"{t_sp + t_lg:.2f} ms; MASt3R'da görüntü başına çıkarma yok, ağ çifti birlikte görür")
    return dict(on=t_on, ag=t_ag, frm=t_frm, sp=t_sp, lg=t_lg)


# ---------------------------------------------------------------- 7. seyrek küresel hizalama
def seyrek_hizalama(model, adim=100):
    baslik("7. MASt3R-SfM seyrek küresel hizalama: 8 TUM karesi (resmî sparse_global_alignment)")
    from mast3r.cloud_opt.sparse_ga import sparse_global_alignment
    from mast3r.image_pairs import make_pairs
    from dust3r.utils.image import load_images
    rgb, _, gt = tum_listeleri()
    secim = list(range(0, 800, adim))
    yollar = [str(TUM / rgb[i][1]) for i in secim]
    if ONBELLEK.exists():
        shutil.rmtree(ONBELLEK)                    # önbellek kalırsa ileri geçiş atlanır
    ONBELLEK.mkdir(parents=True)
    tampon = io.StringIO()
    b = time.perf_counter()
    with contextlib.redirect_stdout(tampon):
        imgs = load_images(yollar, size=512, verbose=False)
        ciftler = make_pairs(imgs, scene_graph="complete", prefilter=None, symmetrize=True)
        sahne = sparse_global_alignment(yollar, ciftler, str(ONBELLEK), model, lr1=0.07, niter1=300,
                                        lr2=0.01, niter2=300, device=CIHAZ, opt_depth=True,
                                        shared_intrinsics=False, matching_conf_thr=0.0, kinematic_mode="mst")
    sure_s = time.perf_counter() - b
    kayit = [s for s in tampon.getvalue().splitlines() if "final loss" in s or "Final focal" in s]
    print(f"kare dizinleri {secim}; çift sayısı {len(ciftler)} (simetrik); süre {sure_s:.1f} s")
    for s in kayit:
        print("  resmî kod:", s.strip())
    c2w = sahne.get_im_poses().detach().cpu().numpy()
    f = sahne.get_focals().detach().cpu().numpy().ravel()
    P = c2w[:, :3, 3]
    Q = np.array([poz_gt(gt, rgb[i][0])[1] for i in secim])
    print(f"kestirilen odak (512x384'te) {np.round(f, 1).tolist()}; TUM fx x 0.8 = {517.3 * 0.8:.1f}")
    s, R, t = umeyama(P, Q, olcek=True)
    art = Q - (s * P @ R.T + t)
    ate_s = np.sqrt((art ** 2).sum(1).mean())
    _, R1, t1 = umeyama(P, Q, olcek=False)
    art1 = Q - (P @ R1.T + t1)
    ate_1 = np.sqrt((art1 ** 2).sum(1).mean())
    yol = np.linalg.norm(np.diff(Q, axis=0), axis=1).sum()
    print(f"yer gerçeği kamera merkezleri arası toplam yol {yol * 100:.1f} cm")
    print(f"ATE (Sim(3), ölçek serbest): {ate_s * 100:.2f} cm, Umeyama ölçeği s = {s:.4f}")
    print(f"ATE (SE(3), ölçek = 1, metrik varsayım): {ate_1 * 100:.2f} cm")
    return P, Q, s, R, t


# ---------------------------------------------------------------- 8. şekiller
def sekil_frm(tum):
    fig, eks = plt.subplots(1, 3, figsize=(14, 3.8))
    eks[0].plot(range(len(tum["sayac"])), tum["sayac"], "o-", color="#1f5fbf")
    eks[0].set_xlabel("yineleme t")
    eks[0].set_ylabel("aktif tohum |U_t|")
    eks[0].set_title("FRM: aktif tohum sayısı")
    eks[0].grid(alpha=0.3)
    for ax, ad in zip(eks[1:], ("tam M", "FRM M_k")):
        x = tum[ad]
        ax.imshow(tum["imA"], alpha=0.55)
        ax.scatter(x[:, 0], x[:, 1], s=0.6 if len(x) > 5000 else 2, color="#c2571a")
        ax.set_title(f"{ad}: {len(x)} eşleşme")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(CIKTI / "0031_frm.png", dpi=90)
    plt.close(fig)


def sekil_eslesmeler(sonuclar, ciftler, ad="graf1-graf3"):
    """Bilinen homografili gerçek çiftte üç yöntemin eşleşmeleri: yeşil hata <= 3 px, kırmızı > 3 px."""
    i = [c[0] for c in ciftler].index(ad)
    g1, g2 = ciftler[i][2], ciftler[i][3]
    fig, eks = plt.subplots(len(sonuclar), 1, figsize=(10, 3.4 * len(sonuclar)))
    for ax, (yad, son) in zip(eks, sonuclar.items()):
        r = son[i]
        ax.imshow(np.hstack([g1, g2]), cmap="gray", vmin=0, vmax=255)
        sec = np.linspace(0, r["m"] - 1, min(150, r["m"])).astype(int) if r["m"] else []
        for j in sec:
            ax.plot([r["q1"][j, 0], r["q2"][j, 0] + g1.shape[1]], [r["q1"][j, 1], r["q2"][j, 1]], lw=0.6,
                    color="#2ca02c" if r["hata"][j] <= 3 else "#d62728")
        ax.set_title(f"{yad}: {r['m']} eşleşme, MMA@3 = {np.mean(r['hata'] <= 3):.3f}, "
                     f"köşe hatası {r['ke']:.2f} px (en çok 150 çizgi)", fontsize=10)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(CIKTI / "0031_eslesmeler.png", dpi=90)
    plt.close(fig)


def sekil_karsilastirma(sonuclar, sureler):
    renk = {"MASt3R tanımlayıcı": "#1f5fbf", "MASt3R 3B nokta": "#7a3fb5", "SuperPoint + LightGlue": "#1a7f37"}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2))
    esik = np.arange(1, 11)
    for ad, son in sonuclar.items():
        a1.plot(esik, [e28.mma(son, t) for t in esik], "o-", color=renk[ad], label=ad)
    a1.set_xlabel("eşik ε (px)")
    a1.set_ylabel("MMA")
    a1.set_ylim(0, 1)
    a1.grid(alpha=0.3)
    a1.legend(fontsize=8)
    a1.set_title("Ders 0028 kümesi (53 çift): ortalama eşleşme doğruluğu")
    x = np.arange(2)
    a2.bar(x[0], sureler["on"] + sureler["ag"], color="#1f5fbf", label="MASt3R ağ (+ ön işleme)")
    a2.bar(x[0], sureler["frm"], bottom=sureler["on"] + sureler["ag"], color="#9ec1f0", label="FRM")
    a2.bar(x[1], 2 * sureler["sp"], color="#1a7f37", label="SuperPoint x 2")
    a2.bar(x[1], sureler["lg"], bottom=2 * sureler["sp"], color="#9fd8a8", label="LightGlue")
    a2.set_xticks(x)
    a2.set_xticklabels(["MASt3R", "SP + LG"])
    a2.set_ylabel("ms / çift (medyan)")
    a2.set_title("Çift başına süre, GPU")
    a2.legend(fontsize=8)
    a2.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(CIKTI / "0031_karsilastirma.png", dpi=90)
    plt.close(fig)


def sekil_sfm(P, Q, s, R, t):
    Pa = s * P @ R.T + t
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for a, (i, j, ad) in zip(ax, ((0, 1, "x-y"), (0, 2, "x-z"))):
        a.plot(Q[:, i] * 100, Q[:, j] * 100, "o-", color="#1a7f37", label="yer gerçeği")
        a.plot(Pa[:, i] * 100, Pa[:, j] * 100, "s--", color="#c2571a", label="MASt3R-SfM (Sim(3) hizalı)")
        a.set_xlabel(f"{ad[0]} (cm)")
        a.set_ylabel(f"{ad[2]} (cm)")
        a.set_aspect("equal", adjustable="datalim")
        a.grid(alpha=0.3)
        a.set_title(f"Kamera merkezleri, {ad} düzlemi")
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(CIKTI / "0031_sfm.png", dpi=90)
    plt.close(fig)


# ---------------------------------------------------------------- ana akış
def main():
    from mast3r.model import AsymmetricMASt3R
    print(f"Python {platform.python_version()}, NumPy {np.__version__}, OpenCV {cv2.__version__}, "
          f"torch {torch.__version__}, cihaz {CIHAZ}"
          + (f" ({torch.cuda.get_device_name(0)})" if CIHAZ == "cuda" else ""))
    elle_ornek()

    baslik("2. Model")
    b = time.perf_counter()
    model = AsymmetricMASt3R.from_pretrained(MODEL_ADI).to(CIHAZ).eval()
    n_par = sum(p.numel() for p in model.parameters())
    print(f"{MODEL_ADI}: {n_par / 1e6:.1f} M parametre, float32 {n_par * 4 / 2 ** 30:.2f} GiB, "
          f"yükleme {time.perf_counter() - b:.1f} s")
    n_enc = sum(p.numel() for n, p in model.named_parameters() if n.startswith(("enc_", "patch_embed")))
    n_bas = sum(p.numel() for n, p in model.named_parameters() if n.startswith("downstream_head"))
    print(f"kodlayıcı {n_enc / 1e6:.1f} M, iki başlık {n_bas / 1e6:.1f} M, kalan (çözücü vb.) "
          f"{(n_par - n_enc - n_bas) / 1e6:.1f} M")
    splg = e28.SpLg(CIHAZ)                        # Ders 0028'in sınıfı: N = 1024 nokta

    tum = tum_cifti(model, splg)

    baslik("4. Ders 0028 değerlendirme kümesi")
    with contextlib.redirect_stdout(io.StringIO()):
        _, ciftler = e28.kume_kur()                # 0028 ile aynı tohum, aynı 53 çift
    print("çift sayısı:", len(ciftler), "| ilk çift:", ciftler[0][0], "| son çift:", ciftler[-1][0])
    sonuclar = {}
    b = time.perf_counter()
    sonuclar["MASt3R tanımlayıcı"] = mast3r_degerlendir(model, ciftler, "desc")
    sonuclar["MASt3R 3B nokta"] = mast3r_degerlendir(model, ciftler, "3d")
    sonuclar["SuperPoint + LightGlue"] = splg_degerlendir(splg, ciftler)
    print(f"değerlendirme süresi {time.perf_counter() - b:.1f} s")
    print(f"{'yöntem':24s} {'eşleşme':>8s} {'MMA@1':>7s} {'MMA@3':>7s} {'MMA@5':>7s} "
          f"{'köşe med.':>9s} {'H@1':>6s} {'H@3':>6s} {'H@5':>6s}")
    for ad, son in sonuclar.items():
        ke = np.array([r["ke"] for r in son])
        print(f"{ad:24s} {np.mean([r['m'] for r in son]):8.1f} "
              + " ".join(f"{e28.mma(son, t):7.4f}" for t in ESIKLER)
              + f" {np.median(ke):9.3f} " + " ".join(f"{np.mean(ke <= t):6.3f}" for t in ESIKLER))
    kategoriler = ["geometri", "isik", "gece", "graf", "sabit", "sabit-gece"]
    print("kategoriye göre MMA@3:")
    print(f"{'yöntem':24s}" + "".join(f"{k:>11s}" for k in kategoriler))
    for ad, son in sonuclar.items():
        print(f"{ad:24s}" + "".join(f"{e28.mma([r for r in son if r['kat'] == k], 3):11.4f}"
                                    for k in kategoriler))
    d = sonuclar["MASt3R tanımlayıcı"]
    r = sonuclar["MASt3R 3B nokta"]
    print(f"tanımlayıcı > 3B nokta (MMA@3): {e28.mma(d, 3) > e28.mma(r, 3)}; "
          f"medyan eşleşme hatası: tanımlayıcı {np.median(np.concatenate([x['hata'] for x in d])):.3f} px, "
          f"3B nokta {np.median(np.concatenate([x['hata'] for x in r])):.3f} px")

    kaba_ince(model)
    sureler = sure(model, splg, ciftler)
    senk()
    if CIHAZ == "cuda":
        print(f"\nGPU tepe bellek (1-6. bölümler): {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB "
              f"tensör, {torch.cuda.max_memory_reserved() / 2 ** 30:.2f} GiB ayrılmış (eşik 6: "
              f"{'geçti' if torch.cuda.max_memory_reserved() < 6 * 2 ** 30 else 'KALDI'})")
        torch.cuda.reset_peak_memory_stats()
    P, Q, s, R, t = seyrek_hizalama(model)
    if CIHAZ == "cuda":
        print(f"GPU tepe bellek (7. bölüm): {torch.cuda.max_memory_reserved() / 2 ** 30:.2f} GiB ayrılmış "
              f"(eşik 6: {'geçti' if torch.cuda.max_memory_reserved() < 6 * 2 ** 30 else 'KALDI'})")

    baslik("8. Şekiller")
    sekil_frm(tum)
    sekil_eslesmeler(sonuclar, ciftler)
    sekil_karsilastirma(sonuclar, sureler)
    sekil_sfm(P, Q, s, R, t)
    print("şekiller: 0031_frm.png, 0031_eslesmeler.png, 0031_karsilastirma.png, 0031_sfm.png")


if __name__ == "__main__":
    t0 = time.perf_counter()
    main()
    print(f"toplam süre: {time.perf_counter() - t0:.1f} s")
```

**Çıktı** (son çalıştırma, birebir; stderr'deki ilerleme çubukları ve PyTorch uyarıları dışarıda):

```
Warning, cannot find cuda-compiled version of RoPE2D, using a slow pytorch version instead
Python 3.12.10, NumPy 2.5.4, OpenCV 5.1.0, torch 2.15.0+cu132, cihaz cuda (NVIDIA GeForce RTX 5070 Ti)

== 1a. Elle örnek: InfoNCE (2 eşleşme, d = 2) ==
D1 D2^T =
 [[0.8 0.6]
 [0.6 0.8]]
tau = 0.1: doğru eşin softmax payı (sütun) = [0.8808 0.8808], (satır) = [0.8808 0.8808]
   eşleşme başına kayıp = [0.2539 0.2539], toplam = 0.507712; resmî InfoNCE(mode='proper') = [0.2539 0.2539] -> fark 3.8e-08
tau = 1.0: doğru eşin softmax payı (sütun) = [0.5498 0.5498], (satır) = [0.5498 0.5498]
   eşleşme başına kayıp = [1.1963 1.1963], toplam = 2.392555; resmî InfoNCE(mode='proper') = [1.1963 1.1963] -> fark 2.4e-07
işaret denetimi: exp(-tau s) satır payı (tau = 0.1): [0.495 0.505] -> yanlış eşi ödüllendirir; resmî kod exp(s / tau) kullanır
rastgele 5 x 24: bizim 0.043887, resmî 0.043886, fark 2.7e-07 (resmî sınıf float32 hesaplar; eşik 1e-5: geçti)

== 1b. Elle örnek: 1B hızlı karşılıklı eşleme (4 + 4 piksel) ==
uzaklık |d1_i - d2_j| =
 [[0.1  0.5  0.9  0.97]
 [0.3  0.1  0.5  0.57]
 [0.42 0.02 0.38 0.45]
 [0.9  0.5  0.1  0.03]]
NN2(a_i) = [0 1 1 3] | NN1(b_j) = [0 2 3 3]
tam karşılıklı küme M (a, b): [[0, 0], [2, 1], [3, 3]]
tohumlar U0 = [1, 3] | FRM sonucu M_k: [[2, 1], [3, 3]] | aktif: [2, 1, 0]
resmî fast_reciprocal_NNs (S = 2, KD ağacı): a = [2, 3] b = [1, 3] satır [1, 1] | aynı mı: True
M_k, M'nin alt kümesi: True; |M_k| = 2 <= k = 2

== 1c. Maliyet ve kaba-ince pencere sayısı ==
W x H = 196608; tam karşılıklı arama 196608^2 x d = 9.277e+11 çarpma-toplama
k = (512/8) x (384/8) = 3072; bir FRM yarım adımı k x WH x d = 1.450e+10; oran WH / k = 64
benzerlik matrisinin tamamı float32: 144 GiB
1600x1200 görüntü, 512'lik pencere, %50 örtüşme: pencere boyu 512x384, x başlangıçları [0, 218, 435, 653, 870, 1088], y başlangıçları [0, 163, 326, 490, 653, 816] -> 36 pencere; bütün çiftler 1296
800x640 görüntü, 512'lik pencere, %50 örtüşme: pencere boyu 512x400, x başlangıçları [0, 144, 288], y başlangıçları [0, 120, 240] -> 9 pencere; bütün çiftler 81

== 2. Model ==
naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric: 688.6 M parametre, float32 2.57 GiB, yükleme 11.6 s
kodlayıcı 303.1 M, iki başlık 157.9 M, kalan (çözücü vb.) 227.7 M

== 3. İki TUM karesi: tanımlayıcı ve 3B nokta eşlemesi, epipolar hata, FRM, metrik ölçek ==
kare 100 ve 110: yer gerçeği öteleme 14.2 cm, dönme 1.97°; derinlik-renk zaman farkı 13.4 ms
çıktı boyutları: pts3d (1, 384, 512, 3), desc (1, 384, 512, 24), conf (1, 384, 512); tanımlayıcı normu min 1.0000 max 1.0000
MASt3R tanımlayıcı:  2139 eşleşme | epipolar hata medyanı  1.202 px | @1 0.4395 @3 0.7840 @5 0.9780
MASt3R 3B nokta   :  2316 eşleşme | epipolar hata medyanı  1.513 px | @1 0.3800 @3 0.7776 @5 0.9413
SuperPoint + LightGlue:   690 eşleşme | epipolar hata medyanı  1.074 px | @1 0.4812 @3 0.8275 @5 0.9739
not: epipolar hata, epipolar doğru boyunca kaymayı görmez (alt sınır) ve yer gerçeği pozunun zaman eşleme hatasını içerir
-- FRM özellikleri (512x384, d = 24) --
tam karşılıklı küme |M| = 127069 (2439.5 ms, cuda, bloklu); tohum k = 3072; FRM |M_k| = 2317 (58.1 ms)
aktif tohum sayısı yinelemeye göre: [3072, 1072, 213, 93, 55, 35, 25, 7, 4, 3, 1]
|M_k| <= k: True; M_k, M'nin alt kümesi: True; resmî fast_reciprocal_NNs ile aynı küme: True
tam M   : 123296 eşleşme | epipolar @3 0.7897 | 32x32 hücre kapsaması 0.8133 | x std 157.6, y std 119.5
FRM M_k :   2139 eşleşme | epipolar @3 0.7840 | 32x32 hücre kapsaması 0.7367 | x std 159.5, y std 123.4
metrik ölçek: z_tahmin / z_TUM medyanı 0.9917 (%25-%75: 0.9545-1.0367), 145877 piksel; TUM derinliği medyanı 1.067 m, tahmin medyanı 1.111 m

== 4. Ders 0028 değerlendirme kümesi ==
çift sayısı: 53 | ilk çift: vtest0-geometri0 | son çift: vtest450-750
değerlendirme süresi 41.4 s
yöntem                    eşleşme   MMA@1   MMA@3   MMA@5 köşe med.    H@1    H@3    H@5
MASt3R tanımlayıcı         2619.2  0.7045  0.9573  0.9835     0.973  0.509  0.962  0.981
MASt3R 3B nokta            2252.9  0.0143  0.1337  0.3039    14.942  0.000  0.000  0.019
SuperPoint + LightGlue      523.6  0.4512  0.9000  0.9821     0.578  0.830  1.000  1.000
kategoriye göre MMA@3:
yöntem                     geometri       isik       gece       graf      sabit sabit-gece
MASt3R tanımlayıcı           0.9789     0.9714     0.9167     0.8630     1.0000     1.0000
MASt3R 3B nokta              0.1113     0.1252     0.1210     0.2689     0.3308     0.2185
SuperPoint + LightGlue       0.9458     0.9356     0.8245     0.8302     0.9581     0.8286
tanımlayıcı > 3B nokta (MMA@3): True; medyan eşleşme hatası: tanımlayıcı 0.667 px, 3B nokta 7.155 px

== 5. Kaba-ince eşleme: graf1 -> graf3, 800x640 tam çözünürlük ==
kaba      :   3076 eşleşme | medyan hata 0.886 px | MMA@1 0.5712 MMA@3 0.8410 MMA@5 0.9334 | köşe hatası 1.817 px (512x400'de eşle, 800x640'a ölçekle)
seçilen pencere çifti sayısı (kaba eşleşmelerin %90'ı kapsanana dek, açgözlü): 5
  pencere (177, 97, 689, 481) -> (144, 128, 656, 512): 2962 eşleşme
  pencere (105, 253, 617, 637) -> (0, 248, 512, 632): 2990 eşleşme
  pencere (0, 8, 512, 392) -> (74, 11, 586, 395): 2894 eşleşme
  pencere (288, 8, 800, 392) -> (229, 69, 741, 453): 3003 eşleşme
  pencere (288, 248, 800, 632) -> (169, 256, 681, 640): 2838 eşleşme
kaba-ince :  14687 eşleşme | medyan hata 0.607 px | MMA@1 0.7606 MMA@3 0.8978 MMA@5 0.9751 | köşe hatası 1.515 px

== 6. Süre: çift başına ms (GPU, ısınma 5, tekrar 20, medyan) ==
ölçüm çifti: vtest0-isik0 640x480
MASt3R: ön işleme 13.08 + ağ (çift) 178.66 + FRM 114.07 = 305.82 ms (3.3 çift/s); 3B nokta FRM 153.87 ms
SuperPoint + LightGlue: 2 x çıkarma 5.18 + eşleme 10.09 = 20.44 ms (48.9 çift/s)
oran MASt3R / SP+LG = 15.0
Ders 0028 tanımıyla (kare = 1 çıkarma + 1 eşleme): SP+LG 15.27 ms; MASt3R'da görüntü başına çıkarma yok, ağ çifti birlikte görür

GPU tepe bellek (1-6. bölümler): 3.21 GiB tensör, 4.40 GiB ayrılmış (eşik 6: geçti)

== 7. MASt3R-SfM seyrek küresel hizalama: 8 TUM karesi (resmî sparse_global_alignment) ==
kare dizinleri [0, 100, 200, 300, 400, 500, 600, 700]; çift sayısı 56 (simetrik); süre 62.1 s
  resmî kod: >> final loss = 0.04745864495635033
  resmî kod: >> final loss = 0.4856921136379242
  resmî kod: Final focals = [416.7363 415.2621 410.8737 408.2466 422.8531 417.4538 417.1255 414.6324]
kestirilen odak (512x384'te) [416.70001220703125, 415.29998779296875, 410.8999938964844, 408.20001220703125, 422.8999938964844, 417.5, 417.1000061035156, 414.6000061035156]; TUM fx x 0.8 = 413.8
yer gerçeği kamera merkezleri arası toplam yol 113.5 cm
ATE (Sim(3), ölçek serbest): 1.43 cm, Umeyama ölçeği s = 0.9423
ATE (SE(3), ölçek = 1, metrik varsayım): 1.80 cm
GPU tepe bellek (7. bölüm): 4.40 GiB ayrılmış (eşik 6: geçti)

== 8. Şekiller ==
şekiller: 0031_frm.png, 0031_eslesmeler.png, 0031_karsilastirma.png, 0031_sfm.png
toplam süre: 143.9 s
```

**Çıktının yorumu.**

- **Elle örnek (1a-1c).** Her sayı "Elle örnek" bölümüyle aynıdır: *τ* = 0,1'de pay 0,8808, toplam 0,507712; *τ* = 1'de pay 0,5498, toplam 2,392555. Makalenin işaretiyle (exp(−*τs*)) doğru eşin payı 0,495'tir: yanlış eş (0,505) kazanır. Resmî `InfoNCE(mode='proper')` ile fark 10⁻⁷ mertebesindedir (float32). 1B FRM: `M` üç çift, `M_k = {(a2, b1), (a3, b3)}`, aktif sayısı [2, 1, 0]; resmî `fast_reciprocal_NNs` aynı kümeyi verir. Pencere başlangıçları 0 ile *L* − *w* arasında eşit aralıklıdır; 1600 × 1200'de gerçek adım 217,6 ve 163,2'dir (256 ve 192, pencere sayısını bulan üst sınırdır). 36 ve 9 pencere elle sayımla aynıdır.
- **Model (2. bölüm).** 688,6 milyon parametre, float32'de 2,57 GiB: kodlayıcı 303,1, iki başlık 157,9, çözücüler ve geri kalan 227,7. DUSt3R'ın 571,2 milyonuna (Konu 2) göre fark, DPT başlığına eklenen tanımlayıcı başlığıdır. RoPE2D CUDA çekirdeği derlenmedi (ilk satır); yavaş PyTorch sürümü çalışır.
- **İki TUM karesi (3. bölüm).** Kare 100-110: 14,2 cm, 1,97°. Tanımlayıcı normu 1,0000: birim norm sağlandı. Epipolar hata medyanı: tanımlayıcı 1,202 px, 3B nokta 1,513 px, SuperPoint + LightGlue 1,074 px; @3: 0,784; 0,778; 0,828. Bu çift küçük harekettedir; 3B nokta eşlemesi burada kötü değildir. Epipolar hata doğru boyunca kaymayı görmez; 3B noktanın asıl kaba kalması 4. bölümde görünür. SuperPoint + LightGlue 690 eşleşme verir; MASt3R 2139 (kenar şeridi atılmış).
- **FRM (3. bölüm).** Tam karşılıklı küme 127 069 çift ve 2439,5 ms; FRM *k* = 3072 tohumdan 2317 çift ve 58,1 ms. Ölçülen hız oranı 42 kat; makalenin 64 katı işlem sayısı oranıdır (*WH*/*k*). Bloklu GPU matris çarpımı kaba kuvveti verimli yapar; FRM'in tohum adımları küçük çekirdeklerdir. Aktif tohum sayısı [3072, 1072, 213, 93, 55, 35, 25, 7, 4, 3, 1]: ilk yarım adımdan sonra üçte ikisi yakınsar. `|M_k| ≤ k`, `M_k ⊆ M` ve resmî işlevle aynı küme: üçü de doğru. Kenar şeridi atılınca `M_k` 2139 çifttir; epipolar @3 tam kümeyle yakındır (0,7840 ve 0,7897). 32 × 32 hücre kapsaması FRM'de 0,7367, tam kümede 0,8133. Makalenin "FRM daha düzgün dağılır" savı bu ölçüyle görünmez: 2139 nokta 192 hücrenin hepsini dolduramaz ve ölçü eşleşme sayısına bağlıdır. Bu sav RANSAC'ın sonucuyla sınanır (makale Şekil 3); bu derste sınanmadı.
- **Metrik ölçek (3. bölüm).** `X^(1,1)`'in *z* bileşeni ile TUM derinliğinin oranı: medyan 0,9917, çeyrekler 0,9545-1,0367. Derinlik medyanı 1,067 m, tahmin medyanı 1,111 m. Ağ metre cinsinden tahmin eder; medyan sapma %1 civarındadır, ama dağılım %8 genişliktedir (Hata 5).
- **Ders 4.6 kümesi (4. bölüm).** 53 çift. MASt3R tanımlayıcı: MMA@1 0,7045, @3 0,9573, @5 0,9835; SuperPoint + LightGlue: 0,4512; 0,9000; 0,9821. @1'de fark büyüktür, @5'te kapanır: MASt3R piksel duyarlığında daha iyidir. MASt3R 3B nokta: MMA@3 yalnız 0,1337, medyan hata 7,155 px (tanımlayıcıda 0,667 px). 2. bölümdeki "regresyon eşleşmesi kabadır" savı sayıyla doğrulanır: tanımlayıcı 3B noktadan 10 kat duyarlıdır. 3B nokta eşleşmesi hiçbir kategoride MMA@3 = 0,34'ü geçmez.
- **Köşe hatası (4. bölüm).** MAGSAC sonrası medyan köşe hatası: tanımlayıcı 0,973 px, SuperPoint + LightGlue 0,578 px. Köşe hatası ≤ 1 px olan çift oranı (H@1) 0,509 ve 0,830; @3'te 0,962 ve 1,000. MMA'da önde olan MASt3R, homografide geridedir: SuperPoint + LightGlue daha az ama daha tutarlı eşleşme verir. Nedeni ayrı bir deneyle ayrıştırılmadı. MMA ve köşe hatası farklı şeyleri ölçer: biri her eşleşmeyi, öteki RANSAC'ın seçtiği alt kümeyi.
- **Kaba-ince (5. bölüm).** graf1-graf3, 800 × 640. Kaba: 3076 eşleşme, medyan hata 0,886 px, MMA@1 0,5712, köşe hatası 1,817 px. Açgözlü seçim 5 pencere çifti seçti; ince: 14 687 eşleşme (4,8 kat), medyan 0,607 px, MMA@1 0,7606, köşe hatası 1,515 px. Çözünürlük arttıkça piksel duyarlığı ve eşleşme sayısı artar. Tek çift olduğu için bu bir ölçüm örneğidir; makalenin Tablo 5'ine karşılık gelmez.
- **Süre (6. bölüm).** MASt3R çift başına 305,8 ms: ön işleme 13,1 + ağ 178,7 + FRM 114,1 (3,3 çift/s). SuperPoint + LightGlue 20,4 ms: iki çıkarma 5,2 + eşleme 10,1 (48,9 çift/s). Oran 15. 3B noktada K-d ağacıyla eşleme 153,9 ms'dir: tanımlayıcıda GPU FRM, 3B noktada CPU K-d ağacından hızlıdır. Süreler bu makineye özgüdür; RoPE2D'nin CUDA çekirdeği olsaydı ağ süresi düşerdi. GPU tepe belleği 4,40 GiB ayrılmış, 3,21 GiB tensör: 6 GiB eşiğinin altında.
- **MASt3R-SfM (7. bölüm).** 8 TUM karesi, 56 simetrik çift, 62,1 s. İlk aşama kaybı 0,0475, ikinci aşama 0,4857 (iki aşamanın kaybı farklı terimlerdir; karşılaştırılmaz). Kestirilen odaklar 408,2-422,9 px; TUM'un 413,8'ine göre en çok %2,2 sapma: kalibrasyonsuz kestirim. Yer gerçeği yolu 113,5 cm. ATE: Sim(3) hizalamasında 1,43 cm ve ölçek 0,9423; ölçek 1'e sabitlenince (metrik varsayım) 1,80 cm. Ağın metrik ölçeği %5,8 sapar, yine de yörünge cm düzeyinde doğrudur. Bu 8 karelik küçük bir dizidir; COLMAP ile karşılaştırma yapılmadı.

![Aktif tohum sayısı yinelemeye göre; tam karşılıklı küme ve FRM kümesinin görüntüdeki dağılımı](gorsel/k3-sek-03.png)

*Şekil 3. FRM (3. bölüm). Aktif tohum sayısı yinelemeyle düşer; tam karşılıklı küme ve FRM kümesinin dağılımı.*

![graf1-graf3 çiftinde MASt3R tanımlayıcı, MASt3R 3B nokta ve SuperPoint + LightGlue eşleşmeleri](gorsel/k3-sek-04.png)

*Şekil 4. graf çiftinde üç yöntemin eşleşmeleri.*

![MMA eğrisi ve çift başına ms çubuğu: MASt3R ve SuperPoint + LightGlue](gorsel/k3-sek-05.png)

*Şekil 5. Ders 4.6 kümesinde MMA eğrisi ve çift başına süre (4. ve 6. bölüm).*

![Seyrek küresel hizalamadan kestirilen ve yer gerçeği kamera merkezleri](gorsel/k3-sek-06.png)

*Şekil 6. Seyrek küresel hizalama: kestirilen ve yer gerçeği kamera merkezleri (7. bölüm).*

### Sık yapılan hatalar

**Hata 1: InfoNCE'yi makalenin (11)'indeki işaretle yazmak.** Belirti: kendi eğitim ya da ince ayar kodunda eşleme kaybı düşer ama eşleşmeler rastgeleleşir. Neden: exp(−*τs*) benzer çifte küçük puan verir; softmax yanlış eşi seçer (elle örnek: doğru eşin payı 0,495). Düzeltme: exp(*s*/*τ*), resmî `InfoNCE` sınıfındaki gibi; küçük bir örnekle sınıfın sonucunu karşılaştır (kod 1a).

**Hata 2: ağ çözünürlüğündeki eşleşmeyi özgün görüntüye yanlış taşımak.** Belirti: MMA@1 beklenenden çok düşük, MMA@5 normal. Neden: 640 × 480 görüntü 512 × 384'e küçültüldü; eşleşmeyi yalnız 1,25 ile çarpmak piksel merkezi kaymasını (*x* = (*x*′ + 0,5)/*s* − 0,5, 0,125 px) ve graf çiftindeki farklı x-y ölçeğini atlar. Düzeltme: küçültme matrisinin tersiyle taşı (`gorunum` döndürdüğü *T*); x ve y ölçeğini ayrı tut. Ders 4.6'daki `olcek_matrisi` aynı kuraldır.

**Hata 3: tam karşılıklı eşlemeyi tek matrisle hesaplamaya kalkmak.** Belirti: CUDA bellek hatası ya da dakikalarca süren eşleme. Neden: 512 × 384'te benzerlik matrisi 144 GiB'tır. Düzeltme: `fast_reciprocal_NNs` (FRM) kullan; tam küme gerekiyorsa `bruteforce_reciprocal_nns`'i `block_size` ile bloklu çalıştır. FRM'de en çok yinelemeden sonra kalan aktif tohumlar karşılıklı değildir; eşleşme sayılmaz (resmî kod onları atar).

**Hata 4: 3B nokta eşlemesini tanımlayıcı eşlemesi sanmak.** Belirti: eşleşmeler sağlam ama 3 piksel eşiğinde doğruluk düşük; poz hatası büyük. Neden: `pts3d` ve `pts3d_in_other_view` üzerinde arama DUSt3R'ın regresyon eşleşmesidir (2. bölüm); MASt3R'ın asıl katkısı `desc` anahtarındaki tanımlayıcıdır. Düzeltme: `pred['desc']` ile `dist='dot'`; 3B nokta eşlemesini yalnız kaba ilk değer ya da karşılaştırma için kullan. 3B noktada makale ve resmî kod K-d ağacı kullanır.

**Hata 5: metrik ölçeğe denetimsiz güvenmek.** Belirti: poz yönü doğru, öteleme uzunluğu yanlış. Neden: ölçek ağın öğrendiği bir ön bilgidir; eğitim dağılımı dışındaki sahnede (çok yakın nesne, gri ya da gece görüntüsü, olağan dışı lens) sapar. Düzeltme: bilinen bir uzunlukla ya da derinlik algılayıcısıyla bir kez denetle (kod 3. bölüm, TUM derinliği; 7. bölüm, Umeyama ölçeği).

**Hata 6: süreyi tek çalıştırmayla ve CUDA çekirdeği olmadan yorumlamak.** Belirti: makaledekinden yavaş ağ; ilk çift çok yavaş. Neden: ilk çağrı ısınma (çekirdek seçimi, bellek ayırma) içerir; bu kurulumda RoPE2D'nin CUDA sürümü derlenmedi, yavaş PyTorch sürümü çalışır (çalıştırma uyarısı). Düzeltme: ısınma + tekrar + medyan, `torch.cuda.synchronize()`; sayıyı kurulumla birlikte yaz.

**Hata 7: seyrek hizalamanın önbelleğini unutmak.** Belirti: görüntüleri değiştirdin, sonuç değişmedi ya da süre şüpheli kısa. Neden: `sparse_global_alignment` ileri geçişi ve eşleşmeleri `cache_path` altına, görüntü yolunun özetiyle saklar; aynı yolda yeni görüntü eski sonucu getirir. Düzeltme: her deneyde önbelleği sil ya da yeni klasör ver (kod 7. bölüm siler).

**Hata 8: lisansı atlamak.** MASt3R kodu ve ağırlıkları CC BY-NC-SA 4.0'dır; ticari üründe kullanılamaz. Ağırlıklar eğitim kümelerinin lisanslarına da bağlıdır (`CHECKPOINTS_NOTICE`). Ticari hat için SuperPoint yerine de lisansı uygun bir öznitelik seçilir (Ders 4.6).

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** DUSt3R'ın kaybında *z* ve *ẑ* ortalama uzaklıktır. Tahmin *X* iki katına çıkarsa kayıp ne olur?

a) İki katına çıkar

b) Yarıya iner

c) Değişmez, çünkü *z* de iki katına çıkar ve *X*/*z* aynı kalır

d) Ölçek sıfıra gider

**Soru 2.** InfoNCE'de bir negatifin benzerliğine düşen gradyan nedir?

a) −1/*τ*, bütün negatiflere eşit

b) *q*ₖ/*τ*: negatifin softmax payı bölü sıcaklık

c) (1 − *q*ₖ)*τ*

d) Sıfır; yalnız doğru eş güncellenir

**Soru 3.** Hızlı karşılıklı eşlemede 3072 tohumla başladın. Aşağıdakilerden hangisi her zaman doğrudur (eşit benzerlik yok)?

a) Tam 3072 eşleşme döner

b) Bulunan eşleşmelerin bir kısmı karşılıklı olmayabilir

c) Tam karşılıklı kümenin hepsi bulunur

d) Dönen her çift karşılıklıdır ve sayısı en çok 3072'dir

**Soru 4.** 1 m uzaklıktaki sahnede, *f* = 414 px ile 3B nokta tahmini ışına dik yönde 1 cm sapıyor. 3B en yakın komşu eşleşmesi kaç piksel kayar?

a) Yaklaşık 4 piksel

b) Yaklaşık 0,04 piksel

c) Yaklaşık 41 piksel

d) Kaymaz; en yakın komşu hatayı düzeltir

**Soru 5.** MASt3R deposunun seyrek küresel hizalaması, Ders 4.5'teki artımlı SfM'den hangi noktada ayrılır?

a) RANSAC ile esas matris kestirip PnP ile görüntüleri tek tek kaydeder

b) Yalnız iç parametresi bilinen kameralarla çalışır

c) Bütün kameraları birlikte eniyiler: önce eşleşen 3B noktaları çakıştırır, sonra yeniden izdüşüm hatasını küçültür; odak da serbesttir

d) Eşleşmeyi SIFT ile yapar, MASt3R'ı yalnız derinlik için kullanır

### Kendin yap

1. **Üç eşleşmede InfoNCE.** Benzerlik matrisi `S = [[0,9, 0,3, 0,1], [0,3, 0,8, 0,2], [0,1, 0,2, 0,7]]`, doğru eşler köşegen, *τ* = 0,5. Birinci eşleşmenin iki terimini ve toplam kaybı bul. Kodun `infonce_makale` işlevine *S*'yi veren birim vektörler kurmadan, işlevin ilk satırını `S = ...` ile değiştirerek doğrula. **Cevap:**  *S*/*τ*'nun ilk satırı (1,8; 0,6; 0,2). Üstel: 6,049647; 1,822119; 1,221403; toplam 9,093169. Doğru eşin payı 6,049647/9,093169 = 0,665296. *S* simetrik olduğu için sütun payı aynıdır. Birinci eşleşmenin kaybı 2·(−ln 0,665296) = 2·0,407523 = 0,815047. İkinci ve üçüncü eşleşmenin payı 0,599135; her biri 2·0,512269 = 1,024538. Toplam 0,815047 + 2·1,024538 = 2,864122. Birinci eşleşme en düşük kaybı alır: doğru eşle rakipleri arasındaki fark en büyük (0,9 ile 0,3).
2. **Havza.** *d*¹ = (0; 0,35; 0,45; 0,8), *d*² = (0,3; 0,42; 0,75; 1,0). NN₂, NN₁ ve `M`'yi bul. Dört pikselin hepsi tohum olursa (*k* = 4) FRM'in izini sür: kaç yineleme, kaç eşleşme? `|M_k| < k` neden? **Cevap:**  NN₂ = (*b*0, *b*0, *b*1, *b*2) (uzaklıklar 0,30; 0,05; 0,03; 0,05). NN₁ = (*a*1, *a*2, *a*3, *a*3) (0,05; 0,03; 0,05; 0,20). `M = {(a1, b0), (a2, b1), (a3, b2)}`. *t* = 0: *V*⁰ = (*b*0, *b*0, *b*1, *b*2), *U*¹ = (*a*1, *a*1, *a*2, *a*3); a1, a2, a3 kendine döndü, üç çift toplanır; a0 → a1 aktif kalır. *t* = 1: NN₂(*a*1) = *b*0 = *V*₀⁰; *V* değişmedi, (a1, b0) toplanır. Aktif sayısı [4, 1, 0]. Sonuç üç tekil çift: a0 ve a1 aynı havzadadır ve aynı çifti verir; `|M_k| = 3 < 4`. Bu kez `M_k = M`: her havzaya tohum düştü. Kodun `frm` işleviyle denetle.
3. **Büyük görüntüde bütçe.** (a) 2048×1536 görüntüde kaba-ince eşleme için kaç pencere kurulur (512'lik pencere, %50 örtüşme)? (b) Izgara adımını 8'den 4'e indirirsen *k* ve *WH*/*k* ne olur (512 × 384)? (c) *f* = 1000 px, *Z* = 2 m'de 3B nokta 5 mm dik saparsa 3B eşleme kaç piksel kayar? **Cevap:**  (a) Pencere 512×384. x: son başlangıç 2048 − 512 = 1536, adım 256, *n*ₓ = 2 + ⌊1535/256⌋ = 2 + 5 = 7. y: 1536 − 384 = 1152, adım 192, `n_y = 2 + ⌊1151/192⌋ = 2 + 5 = 7`. 49 pencere; başlangıçlar x için 0, 256, …, 1536; y için 0, 192, …, 1152. Makalenin bütün çift sayımı 49² = 2401 aday; resmî kod aday sayısını 49 + 49 = 98'e indirir, sonra açgözlü seçer. (b) *k* = 128·96 = 12 288, *WH*/*k* = 16: FRM dört kat yavaşlar. MAST3R Şekil 3'te *k* = 12*K* noktası *k* = 3*K*'dan yavaş ve AUC'si daha düşüktür. (c) Δ = 1000·0,005/2 = 2,5 px.

**Yazı fikri.** Başlık: "Eşlemeyi 3B'ye dayandırmak: MASt3R ve hızlı karşılıklı eşleme". Üç şekil: (1) mimari ve yeni başlık (Şekil 1), (2) en yakın komşu çizgesi ve havza (Şekil 2), (3) Ders 4.6 kümesinde MASt3R ile SuperPoint + LightGlue'nun MMA eğrisi ve ms çubuğu (kodun karşılaştırma şekli).

## Konu 4: VGGT: tek geçişte çok görüntülü geometri

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 ([Konu 2](0030-dust3r-nokta-haritasi.html)): DUSt3R'ın nokta haritası hangi koordinat çerçevesindedir? Üç ya da daha çok görüntüde ne yapılır?

**Soru 2.** Soru 2 ([Ders 4.5](0022-demet-ayari.html)): demet ayarı neyi en küçükler? Ayar serbestliği (gauge freedom) nedir?

**Soru 3.** Soru 3 ([Ders 4.5](0025-proje-colmap-ve-orb-slam3.html)): mutlak yörünge hatası (ATE) nasıl hesaplanır? Neden Sim(3) hizalaması kullanılır?

### Neden gerekli

Ders 4.5'teki klasik hat (öznitelik, eşleme, artımlı SfM, demet ayarı) doğru ama yavaştır ve kırılgandır. Konu 2-3'teki DUSt3R ve MASt3R öğrenilmiş bir kısayol açtı: ağ, kalibrasyon bilmeden bir çiftten doğrudan 3B nokta haritası verir. Ama ağ yalnız iki görüntü görür. *N* görüntüde:

- **Çift sayısı karesel büyür.** Bütün çiftler ağa girerse *N*(*N* − 1)/2 ileri geçiş gerekir: 20 karede 190, 100 karede 4950. Her geçiş yalnız iki kareyi bilir; üçüncü karenin bilgisi o geçişe girmez.
- **Küresel hizalama ağın dışındadır.** Her çiftin kendi pozu *P*ₑ ve ölçeği *σ*ₑ bir eniyilemeyle uzlaştırılır (DUST3R (5)). Bu adım saniyeler sürer, bellekte bütün çift tahminlerini tutar ve yanlış bir çift bütün sahneyi bozabilir. VGGT makalesi DUSt3R'ın 32 kareden sonra belleğe sığmadığını yazar (VGGT Şekil 3).
- **Üçgenleme öğrenilmez.** DUSt3R çok görüntülü üçgenlemeyi hiç görmez; yalnız çift üçgenlemelerinin ortalamasını alır (VGGT §4.2).

VGGT (Visual Geometry Grounded Transformer, 2025) bu soruya düz bir cevap verir: bütün görüntüleri *tek bir* transformer'a birlikte ver; kamera parametrelerini, derinlik haritalarını, nokta haritalarını ve iz özniteliklerini tek ileri geçişte al (VGGT §1). Ağ bir, birkaç ya da yüzlerce görüntü alır. 3B'ye özgü yapısal varsayımı çok azdır: tek özel parça, çerçeve içi ve küresel dikkatin sırayla dönmesidir. Makalenin ölçümünde VGGT on karelik bir sahneyi H100'de yaklaşık 0,2 s'de kurar ve küresel hizalamalı DUSt3R/MASt3R'dan (7-9 s) daha doğrudur (VGGT Tablo 1, 3).

Bu ders Aşama 4'ün son dersidir. Klasik geometriden (Ders 4.1-4.5) öğrenilmiş geometriye (Ders 4.6-4.7) uzanan yolun ucunda, aynı TUM videosunda yeni yöntemi eskisiyle ölçeriz. Bu derste kamera karesi yerine TUM RGB-D `fr1_xyz` kareleri kullanılır.

### Sezgi

Bir insan bir odanın 20 fotoğrafına bakarken iki şey yapar. Her fotoğrafın içinde "bu masa, bu monitör, şu köşe" diye düzen kurar. Sonra fotoğraflar arasında gezinir: "bu monitör öteki fotoğrafta sola kaymış, demek ki ben sağa gitmişim". VGGT'nin dönüşümlü dikkati (alternating attention) bu iki adımı katman katman sırayla yapar. Çerçeve içi dikkat (frame-wise attention) her görüntünün belirteçlerini yalnız kendi aralarında karıştırır. Küresel dikkat (global attention) bütün görüntülerin bütün belirteçlerini birlikte karıştırır (VGGT §3.2).

İkinci sezgi "kamera belirteci"dir. Her görüntüye fazladan bir belirteç eklenir. Bu belirteç piksel taşımaz; ağın içinde o görüntünün kamerasını özetlemeyi öğrenir. En sonda küçük bir başlık bu belirteçten 9 sayı okur: öteleme, dönme, görüş açısı. İlk görüntünün kamera belirteci ötekilerden farklıdır. Ağ böylece "dünya çerçevesi = ilk kameranın çerçevesi" kuralını bilir (VGGT §3.3).

Üçüncü sezgi fazlalıktır. Nokta haritası, derinlik ve kameradan hesaplanabilir. Kamera da nokta haritasından PnP ile hesaplanabilir. Yine de VGGT hepsini ayrı ayrı tahmin eder. Eğitimde bu, ağa birbirini destekleyen birkaç denetim sinyali verir. Çıkarımda ise en iyi yol seçilir: makalede derinlik + kameradan kurulan nokta bulutu, doğrudan nokta başlığından daha doğrudur (VGGT §4.3, Tablo 3).

![VGGT mimarisi: DINO yamaları, kamera ve kayıt belirteçleri, 24 kez dönüşümlü dikkat, dört başlık](gorsel/k4-sek-01.png)

*Şekil 1. VGGT mimarisi (VGGT Şekil 2, §3.2-3.3, Ek B). Her görüntü DINOv2 ile yama belirteçlerine bölünür. Her kareye bir kamera ve dört kayıt belirteci eklenir; ilk karenin bu belirteçleri öğrenilen ayrı bir takımdır. Gövde 24 kez çerçeve içi ve küresel öz-dikkatı sırayla uygular. Kamera başlığı son katmanın kamera belirteçlerinden 9 sayı okur. Üç DPT başlığı 4, 11, 17 ve 23. katmanların yama belirteçlerinden yoğun çıktıları kurar; her kareyi ayrı işler.*

### Matematik: adım adım

Gösterim. Görüntü sayısı *N*, dizin *i* = 1, …, *N*; *i* = 1 başvuru karesidir. Görüntü `I_i ∈ ℝ^(3×H×W)`. Kare başına belirteç sayısı *K*, belirteç boyutu *C* = 1024. Gövdedeki blok çifti sayısı *M* = 24 (dizinin kuralı: katman sayısı *M*; makale buna *L* der, kayıp için *L* kullanılır). Dış parametre (extrinsic) dünyadan kameraya: *x*ₖₐₘ = *R*ᵢ*X* + *t*ᵢ; iç parametre (intrinsic) *K*ᵢ; bu derste "*K*" tek başına belirteç sayısıdır, matris her zaman *K*ᵢ ya da `K_TUM` diye yazılır. *ũ* = (*u*, *v*, 1)ᵀ homojen piksel. ln doğal logaritma. Kaynaklar: VGGT makalesi (VGGT), DUSt3R (DUST3R), Triggs ve ark. (TRIGGS); denklem numaraları makalelerinkidir. Resmî depo `facebookresearch/vggt`; makaleden ayrıldığı yerler ayrıca yazılır.

#### 1. Problem tanımı

Girdi aynı sahneye bakan *N* RGB görüntüsünün dizisidir. VGGT bir *f* işlevidir (VGGT (1)):

![Formül: f\big((I_i)_{i=1}^N\big) = \big(g_i, D_i, P_i, T_i\big)_{i=1}^N.](gorsel/k4-form-01.png)

- `g_i ∈ ℝ⁹`: kamera parametreleri (iç ve dış).
- `D_i ∈ ℝ₊^(H×W)`: derinlik haritası; *D*ᵢ(*y*), piksel *y*'deki noktanın *i*. kameradan görülen derinliği.
- `P_i ∈ ℝ^(3×H×W)`: nokta haritası; *P*ᵢ(*y*), piksel *y*'nin 3B noktası, *ilk kameranın çerçevesinde*. DUSt3R'daki gibi bakış noktasından bağımsızdır (viewpoint invariant).
- `T_i ∈ ℝ^(C_T×H×W)`: iz (track) öznitelikleri. Ağ izi doğrudan vermez; ayrı bir izleyici `T` bu özniteliklerden ve sorgu noktalarından izi kurar (VGGT §3.1).

Biçimsel tanım (VGGT Ek A). *γ*(*g*, *p*), dünya noktası *p*'yi kameranın çerçevesine taşır; *π*(*g*, *p*) izdüşümü, *π*ᴰ(*g*, *p*) derinliği verir. Sahne yüzeyi *S*ᵢ ise

![Formül: D_i(y) = \min\{\pi^D(g_i, p) : p \in S_i,\ \pi(g_i, p) = y\},](gorsel/k4-form-02.png)

yani pikselde görünen en yakın yüzey noktasının derinliği. *P*ᵢ(*y*) bu en yakın noktadır. Kare sırası keyfidir; yalnız ilk kare başvurudur (VGGT §3.1, "Order of Predictions").

#### 2. İkili tahminden çok görüntüye: küresel hizalamanın maliyeti

DUSt3R'ın küresel hizalaması (DUST3R §3.4, (5)): çift çizgesi `G = (V, E)`; her kenar *e* = (*n*, *m*) için ağ iki nokta haritası `X^(n,e), X^(m,e)` ve güvenler `C^(v,e)` verir. Bilinmeyenler: dünya nokta haritaları *χ*ⁿ, çift pozları *P*ₑ, çift ölçekleri *σ*ₑ:

![Formül: \chi^* = \arg\min_{\chi, P, \sigma}\ \sum_{e\in\mathcal E}\ \sum_{v\in e}\ \sum_{k=1}^{HW} C^{v,e}_k\, \big\|\chi^v_k - \sigma_e P_e X^{v,e}_k\big\|, \qquad \prod_e \sigma_e = 1.](gorsel/k4-form-03.png)

Maliyet adım adım:

![Türetme kartı: 2. İkili tahminden çok görüntüye: küresel hizalamanın maliyeti](gorsel/k4-tur-01.png)

*Türetme kartı: İkili tahminden çok görüntüye: küresel hizalamanın maliyeti (adımlar numaralı).*

VGGT'de bunların karşılığı: bir ileri geçiş; kareler arası bilgi küresel dikkatte akar; eniyileme isteğe bağlıdır (8. bölüm). Bedel, küresel dikkatin kendi içinde karesel olmasıdır (4. bölüm).

> **Sonuç: neden tek geçiş.** İkili yöntemde iş *N*(*N* − 1)/2 geçiş artı ağ dışı eniyilemedir. VGGT bütün kareleri tek geçişte birlikte işler ve eniyilemeyi çıkarımdan atar; geriye yalnız dikkatin karesel maliyeti kalır.

#### 3. Girdi ve belirteçler: DINO yamaları, kamera ve kayıt belirteçleri

**Dikkat, tek paragraf hatırlatma.** Sorgular `Q ∈ ℝ^(n×d_k)`, anahtarlar `K_a ∈ ℝ^(m×d_k)`, değerler `V ∈ ℝ^(m×d_v)` için Attention(*Q*, *K*ₐ, *V*) = softmax(*QK*ₐᵀ/√(*d*ₖ))*V*; softmax satır satır alınır. *Q*, *K*ₐ, *V* aynı belirteç kümesinin doğrusal izdüşümleri ise öz-dikkattir (self-attention). Çok başlı dikkat bunu *h* alt uzayda yapar (VGGT'de *h* = 16, Ek B). Bu derste dikkat kara kutudur; türetme [Aşama 5, Ders 0008](../../asama-5/lessons/0008-oz-dikkat-ve-vit.html) ve [Aşama 7, Ders 0003](../../asama-7/lessons/0003-gomme-ve-olcekli-nokta-carpimi-dikkat.html)-[0004](../../asama-7/lessons/0004-cok-basli-dikkat-ve-maskeleme.html)'tedir. Kullanılan tek özellik: konum bilgisi dışarıda tutulursa öz-dikkat belirteç sırasına eşdeğişkendir (4. bölümde ispat).

**Yamalara bölme (patchify).** Her görüntü önceden eğitilmiş DINOv2 ViT-L ile 14×14 piksellik yamalara bölünür ve her yama *C* = 1024 boyutlu bir belirteç olur (VGGT §3.2; §5 "Patchifying"). Burada DINOv2 yalnız önceden eğitilmiş bir yama öznitelik çıkarıcıdır; öz-damıtma yöntemi [Aşama 5, Ders 0013](../../asama-5/lessons/0013-dino-dinov2-dinov3.html)'tedir. Yazarlar 14×14 evrişimle düz yamalamayı da denemiştir; DINOv2 hem daha iyi sonuç hem daha kararlı eğitim vermiştir (VGGT §5). Görüntü *H*×*W* ise yama sayısı

![Formül: K' = \frac{H}{14}\cdot\frac{W}{14}.](gorsel/k4-form-04.png)

Ön işleme bu yüzden kenarları 14'ün katına getirir. Depodaki `load_and_preprocess_images` genişliği 518'e ayarlar ve yüksekliği round(*H*·518/*W*/14)·14 yapar. TUM'un 640×480 karesi: 480·518/640 = 388,5; 388,5/14 = 27,75; yuvarlanınca 28; 28·14 = 392. Girdi 518×392 olur ve *K*′ = 28·37 = 1036. Dikkat: 640'tan 518'e oran 0,809375, 480'den 392'ye oran 0,816667; en-boy oranı biraz bozulur. İç parametre karşılaştırmasında iki eksen ayrı ölçeklenir (kodun 5. bölümü).

**Kamera ve kayıt belirteçleri** (VGGT §3.3). Her karenin yama belirteçlerine bir kamera belirteci `t^g_i ∈ ℝ^(1×C)` ve dört kayıt (register) belirteci `t^R_i ∈ ℝ^(4×C)` eklenir. Kare başına belirteç sayısı

![Formül: K = K' + 1 + 4 = 1036 + 5 = 1041.](gorsel/k4-form-05.png)

İlk karenin kamera ve kayıt belirteçleri öğrenilen *ayrı* bir takımdır: *t*₁ᵍ: = *t̄*ᵍ, *t*₁ᴿ: = *t̄*ᴿ; öteki bütün kareler ikinci, ortak bir takımı alır. Depoda bu, biçimi (1, 2, 1, *C*) olan `camera_token` parametresidir: 2 = "ilk kare / öteki kareler". Ağ ilk kareyi böyle tanır ve bütün 3B çıktıyı onun çerçevesinde yazmayı öğrenir. Girişte bütün kareler (ilki hariç) aynı kamera belirtecini alır; çerçeve içi dikkat bu belirteci kendi karesinin yamalarıyla karıştırdıkça belirteç kareye özgü olur (VGGT §3.3). Kayıt belirteçleri çıkışta atılır; yalnız kamera ve yama belirteçleri başlıklara gider.

**Konum bilgisi.** Makale "DINOv2 ile belirteç ve konum gömmesi" der (VGGT Ek B). Depodaki gövde ayrıca her dikkat bloğunda 2B döner konum kodlaması (RoPE, `rope_freq=100`) kullanır; özel belirteçlerin konumu 0, yamalarınki kare içindeki (satır, sütun) + 1'dir. Konum yalnız kare içi konumdur; kare dizini hiçbir yerde kodlanmaz. Bu, 4. bölümdeki eşdeğişkenliğin anahtarıdır.

#### 4. Dönüşümlü dikkat: biçim, maliyet ve eşdeğişkenlik

**Biçim.** Belirteç tensörü `X ∈ ℝ^(N×K×C)` (batch *B* = 1). Çerçeve dikkati onu (*N*, *K*, *C*) olarak görür: *N* ayrı dizi, her biri *K* uzunlukta. Küresel dikkat (1, *NK*, *C*) olarak görür: tek dizi, *NK* uzunlukta. Bir blok çifti = bir çerçeve bloğu + bir küresel blok; *M* = 24 çift vardır (VGGT §3.2, Ek B). Her blok QKNorm ve LayerScale (başlangıç 0,01) taşır. Çapraz dikkat (cross-attention) hiç yoktur; yalnız öz-dikkat.

**Puan matrisi boyutu.** Dikkat puan matrisi *QK*ₐᵀ, dizi uzunluğu *n* ise *n*² elemanlıdır.

- Çerçeve: *N* dizi × *K*² = *NK*² eleman.
- Küresel: (*NK*)² = *N*²*K*² eleman.
- Oran: *N*²*K*²/(*NK*²) = *N*. Küresel dikkat, çerçeve dikkatinin *N* katı puan hesaplar.

**İşlem sayısı (FLOP).** Bir çarpma-toplama 2 FLOP sayılır. *n* belirteçli bir blokta:

![Türetme kartı: 4. Dönüşümlü dikkat: biçim, maliyet ve eşdeğişkenlik](gorsel/k4-tur-02.png)

*Türetme kartı: Dönüşümlü dikkat: biçim, maliyet ve eşdeğişkenlik (adımlar numaralı).*

Küresel dikkat terimi doğrusal terimi ne zaman geçer? 4*N*²*K*²*C* > 24*NKC*² ⇔ *NK* > 6*C*. *C* = 1024 için *NK* > 6144 belirteç; *K* = 1041 ile *N* > 5,9 kare. Altı kareden sonra süre karesel terimle büyümeye başlar. Bellek başka bir hikâyedir: bellek-verimli dikkat (FlashAttention, PyTorch `scaled_dot_product_attention`) *n*²'lik puan matrisini bellekte tutmaz; çıkarımda etkinleşme belleği *O*(*NKC*), yani *N*'de doğrusaldır (VGGT §5, Tablo 9). Kodun 10. bölümü ikisini ölçer.

**Neden yalnız küresel değil?** Yalnız küresel dikkat de kareler arası bilgi taşır. Ama makalenin ablasyonunda (aynı parametre sayısı, 2*M* dikkat katmanı) ETH3D nokta haritası genel hatası: çapraz dikkat 1,061, yalnız küresel öz-dikkat 0,827, dönüşümlü dikkat 0,709 (VGGT Tablo 5). Yazarların yorumu: çerçeve dikkati her görüntünün etkinleşmelerini kendi içinde "normalleştirir"; kareler arası bilgi ile kare içi düzen dengelenir (VGGT §3.2).

**Önerme (kare sırasına eşdeğişkenlik).** *σ*, {2, …, *N*}'nin bir permütasyonu ve *σ*(1) = 1 olsun. Girdi kareleri *σ* ile yeniden sıralanırsa VGGT'nin bütün kare başına çıktıları da aynı *σ* ile yeniden sıralanır (VGGT §3.1: "permutation equivariant for all but the first frame").

**İspat.** `Π_σ`, *N*×*K* belirteç dizisinde kare bloklarını *σ* ile yer değiştiren permütasyon matrisi olsun.

![Türetme kartı: 4. Dönüşümlü dikkat: biçim, maliyet ve eşdeğişkenlik](gorsel/k4-tur-03.png)

*Türetme kartı: Dönüşümlü dikkat: biçim, maliyet ve eşdeğişkenlik (adımlar numaralı).*

Sonuç iki yönlüdür. (1) Kare 2…*N*'nin sırası sonucu değiştirmez; video olmayan görüntü kümelerine de uyar. (2) Kare 1 farklıdır: başka bir kareyi başa koymak başka bir dünya çerçevesi ve başka bir ölçek demektir. Tek görüntüde küresel dikkat çerçeve dikkatine dönüşür; DUSt3R gibi görüntüyü çiftlemek gerekmez (VGGT §5 "Single-view Reconstruction").

![Çerçeve dikkati blok köşegen, küresel dikkat tam puan matrisi kullanır](gorsel/k4-sek-02.png)

*Şekil 2. Puan matrisinin hangi bölgeleri hesaplanır (*N* = 3). Solda çerçeve dikkati: yalnız köşegen bloklar, *NK*² puan; her kare yalnız kendine bakar. Sağda küresel dikkat: bütün matris, (*NK*)² puan; köşegen dışı bloklar kareler arası bilgiyi taşır. Oran *N*'dir. 20 karede ve *K* = 1041'de küresel matris 4,33×10⁸ puandır; FlashAttention bu matrisi bellekte tutmaz, parça parça hesaplar.*

#### 5. Çıktı başlıkları

**Kamera başlığı** (VGGT §3.3). Son katmanın çıkış kamera belirteçleri *t̂*ᵢᵍ dört öz-dikkat katmanından ve bir doğrusal katmandan geçer; her kare için 9 sayı çıkar. Depoda başlık yinelemelidir: 4 kez "önceki tahmin + düzeltme" yapar ve 4 tahminin hepsini döndürür (`CameraHead.trunk_fn`, `num_iterations=4`); son yineleme kullanılır. Kodun 7. bölümü dört yinelemenin ATE'sini yazar.

**9 sayılık kodlama.** Makale *g* = [*q*, *t*, *f*] sırasını yazar (VGGT §3.1). Depodaki sıra farklıdır: `absT_quaR_FoV` = `[t (3), q (4), fov_h, fov_w]` (`vggt/utils/pose_enc.py`). Dörtlü (quaternion) skaler-sondur: *q* = (*x*, *y*, *z*, *w*); ilk kamera için *q*₁ = (0, 0, 0, 1), *t*₁ = 0 (VGGT §3.3). Çözme adımları:

![Türetme kartı: 5. Çıktı başlıkları](gorsel/k4-tur-04.png)

*Türetme kartı: Çıktı başlıkları (adımlar numaralı).*

Neden odak değil görüş açısı? Görüş açısı çözünürlükten bağımsızdır; eğitimde görüntüler farklı boyutlara getirilir (en-boy oranı 0,33-1,0, VGGT §3.4) ama aynı kamera aynı açıyı görür.

**Yoğun başlıklar** (VGGT §3.3, Ek B). Gövdenin 4., 11., 17. ve 23. bloklarının yama belirteçleri bir DPT başlığına gider (depoda dizin 4, 11, 17, 23; çerçeve ve küresel çıktı yan yana, 2*C* = 2048 boyut). DPT belirteçleri tam çözünürlüklü öznitelik haritasına `F_i ∈ ℝ^(C″×H×W)` çevirir; 3×3 evrişim derinliği *D*ᵢ ve nokta haritasını *P*ᵢ verir. Depodaki etkinleştirmeler: derinlik *D* = *e*ᶻ (her zaman pozitif); nokta `P = sign(z)(e^(|z|) − 1)` ("ters log", büyük uzaklıkları sıkıştırır); güven Σ = 1 + *e*ᶻ, yani her zaman 1'den büyük (`vggt/heads/head_act.py`). Başlıklar kare başına bağımsızdır: kareler arası ilişki yalnız gövdede kurulur (VGGT §5).

**İz öznitelikleri ve izleyici** (VGGT §3.3). Aynı DPT yapısı yoğun iz öznitelikleri *T*ᵢ üretir; depoda yarım çözünürlükte, `C_T = 128` kanal (kodun 8. bölümü biçimi yazdırır). İzleyici `T`, CoTracker2 mimarisidir. Sorgu karesi `I_q`'da sorgu noktası *y*ⱼ için:

![Türetme kartı: 5. Çıktı başlıkları](gorsel/k4-tur-05.png)

*Türetme kartı: Çıktı başlıkları (adımlar numaralı).*

İzleyici zaman sırası varsaymaz; sırasız görüntü kümesinde de çalışır. Eğitimde sorgu karesi hep *q* = 1'dir (VGGT §3.3). Bu yüzden depo, başka bir sorgu karesi için gövdeyi yeniden çalıştırmayı gerektirir; demet ayarı örneğinde (`demo_colmap.py`) hız için VGGSfM izleyicisi kullanılır. Bu derste sorgular kare 1'dedir.

#### 6. İlk kamera çerçevesi ve ölçek normalleştirmesi

Sahne bütünüyle döndürülür, ötelenir ya da ölçeklenirse görüntüler hiç değişmez. Görüntüden geri kurmada bu 7 serbestlik belirsizdir (Ders 4.5'teki ayar serbestliği). VGGT bir kanonik seçim yapar ve ağa bu seçimi öğretir (VGGT §3.4, "Ground Truth Coordinate Normalization"):

![Türetme kartı: 6. İlk kamera çerçevesi ve ölçek normalleştirmesi](gorsel/k4-tur-06.png)

*Türetme kartı: İlk kamera çerçevesi ve ölçek normalleştirmesi (adımlar numaralı).*

**Önerme.** Sahneye herhangi bir benzerlik dönüşümü *X* ↦ *X*′ = *sQX* + *b* (*s* > 0, *Q* dönme) uygulansın ve kameralar aynı görüntüleri görecek biçimde değişsin. Normalleştirilmiş noktalar, derinlikler ve dış parametreler değişmez.

**İspat.**

![Türetme kartı: 6. İlk kamera çerçevesi ve ölçek normalleştirmesi](gorsel/k4-tur-07.png)

*Türetme kartı: İlk kamera çerçevesi ve ölçek normalleştirmesi (adımlar numaralı).*

Önemli ayrıntı: VGGT bu normalleştirmeyi *yalnız yer gerçeğine* uygular; ağın tahminini normalleştirmez. Ağ bu ölçeği kendisi üretmeyi öğrenir. DUSt3R tahmini de normalleştirir; VGGT yazarlarına göre bu ne gereklidir ne yararlıdır, eğitimi de kararsızlaştırır (VGGT §3.4, §5 "Normalizing Prediction"). Sonuç: VGGT çıktısının birimi metre değildir; "ilk kameraya göre ortalama uzaklık ≈ 1" birimidir. Kodun 5. bölümü bunu ölçer.

> **Sonuç: kanonik çerçeve.** Dünya = ilk kamera; birim = noktaların ilk kameraya ortalama uzaklığı. Bu seçim sahnenin 7 serbestliğini bağlar ve ispatla benzerlik dönüşümüne değişmezdir. Çıktı metrik değildir; metre için dışarıdan bir ölçek (Sim(3) hizalaması, bilinen uzunluk) gerekir.

#### 7. Çok görevli kayıp ve güven ağırlıklandırması

Eğitim kaybı (VGGT (2)):

![Formül: L = L_{\text{kamera}} + L_{\text{derinlik}} + L_{\text{nokta}} + \lambda L_{\text{iz}}, \qquad \lambda = 0{,}05.](gorsel/k4-form-06.png)

Kamera, derinlik ve nokta kayıpları benzer büyüklüktedir ve ağırlıksız toplanır; iz kaybı küçültülür (VGGT §3.4).

- **Kamera:** `L_(kamera) = Σ_(i=1)^N‖ĝ_i − g_i‖_ε`, Huber kaybı. Huber: `ρ_ε (r) = r^2/2` (|*r*| ≤ *ε*), *ε*(|*r*| − *ε*/2) (öteki durumda): küçük hatada karesel, büyükte doğrusal. Depodaki ince ayar yapılandırması (`training/config/default.yaml`) L1 kullanır ve kamera kaybını 5 ile ağırlıklandırır; yorum satırı "makale düzgün L1 kullanır, L1 daha kararlı bulundu" der.
- **Derinlik:** `L_(derinlik) = Σ_(i=1)^N‖Σ_i^D⊙(D̂_i − D_i)‖ + ‖Σ_i^D⊙(∇D̂_i − ∇D_i)‖ − α ln Σ_i^D`. İkinci terim gradyan terimidir: komşu piksel farkları (sonlu fark) da tutmalıdır; kenarları keskin tutar. DUSt3R'da yoktur.
- **Nokta haritası:** aynı biçim, Σᵢᴾ ile.
- **İz:** `L_iz = Σ_(j=1)^J Σ_(i=1)^N‖y_(j,i) − ŷ_(j,i)‖` (*J* sorgu noktası); ayrıca CoTracker2'deki gibi görünürlük için ikili çapraz entropi.

**Adlandırma uyarısı.** Makale Σ'ya "aleatorik belirsizlik" der, ama kayıpta hatayı Σ ile *çarpar*. Bu rol güvendir: Σ büyükse hata pahalıdır. Depoda adı `depth_conf`'tur; `regression_loss` *c*·‖*x̂* − *x*‖ − *α* ln *c* hesaplar, *α* = 0,2. Aşağıda *c* yazılır.

**Önerme (en iyi güven).** Tek piksel için hata *e* = ‖*x̂* − *x*‖ > 0 sabit olsun. ℓ(*c*) = *c* *e* − *α* ln *c*, *c* > 1 (depoda *c* = 1 + *e*ᶻ). En iyi güven *c*\* = max(*α*/*e*, 1)'dir; *e* < *α* ise en küçük değer ℓ\* = *α* (1 + ln(*e*/*α*)).

**İspat.**

![Türetme kartı: 7. Çok görevli kayıp ve güven ağırlıklandırması](gorsel/k4-tur-08.png)

*Türetme kartı: Çok görevli kayıp ve güven ağırlıklandırması (adımlar numaralı).*

Yorum. (1) Eğitimin sonunda güven, beklenen hatanın tersiyle orantılıdır: *c* ≈ *α*/*e*. Güven haritası "bu pikselde ne kadar yanılırım" sorusunun cevabıdır (VGGT §3.3). (2) Zor piksel (yansıma, gökyüzü, hareketli nesne) *c* → 1 alır; ağırlığı en küçüktür, eğitimi bozmaz. (3) −*α* ln *c* terimi olmasa ağ *c*'yi hep en küçüğe iterdi; terim güveni ödüllendirir. Aynı yapı DUSt3R'ın güven ağırlıklı kaybındadır (DUST3R §3.2). Elle örnek ve kodun 1(e) bölümü sayısal doğrular.

#### 8. Fazla tahminin yararı: derinlik + kameradan nokta haritası

Derinlik ve kameradan nokta: izdüşüm modeli *λũ* = *K*ᵢ(*R*ᵢ*X* + *t*ᵢ) (Ders 4.1, Konu 1). Kamera çerçevesindeki noktanın z bileşeni derinliktir: *λ* = *d* = *D*ᵢ(*u*, *v*).

![Türetme kartı: 8. Fazla tahminin yararı: derinlik + kameradan nokta haritası](gorsel/k4-tur-09.png)

*Türetme kartı: Fazla tahminin yararı: derinlik + kameradan nokta haritası (adımlar numaralı).*

Depodaki işlev `unproject_depth_map_to_point_map(D, E, K)` bunu her piksele uygular. VGGT'nin dört çıktısı birbirini fazlasıyla belirler: *P* = *D* + *g*; *g* = *P*'den PnP; *D* = *P* ve *g*'den. Yine de hepsi ayrı tahmin edilir (VGGT §3.1, "Over-complete Predictions").

**Neden işe yarar?** İki ayrı soru vardır.

- **Eğitimde fazlalık.** Her çıktı ayrı bir denetim sinyalidir; ortak gövde hepsine hizmet eder. Ablasyon (ETH3D, nokta haritası genel hatası): üç görev birlikte 0,709; kamera kaybı yok 0,834; derinlik yok 0,727; iz yok 0,790 (VGGT Tablo 6). Kamera denetimi en çok katkıyı verir.
- **Çıkarımda yol seçimi.** Aynı ETH3D değerlendirmesinde nokta başlığı 0,709, derinlik + kamera 0,677 (VGGT Tablo 3). Yazarların açıklaması: karmaşık bir görev (dünya çerçevesinde nokta) iki daha basit alt göreve bölünür. Derinlik kamera çerçevesindedir; kareden kareye değişen poz bilgisini taşımak zorunda değildir. Kamera 9 sayıdır; bütün kareden toplanan özet bilgiyle kestirilir. Nokta başlığı ise her pikselde hem yapıyı hem kare 1'e göre pozu birlikte üretmek zorundadır (VGGT §4.3).

Bu bir garanti değildir; deneysel bir bulgudur. Kodun 6. bölümü TUM verisinde, yer gerçeği derinlikten kurulan bulutla iki yolu karşılaştırır (doğruluk, tamlık, Chamfer; VGGT §4.2'deki tanımlar).

#### 9. Demet ayarıyla son iyileştirme ve COLMAP biçimine dönüştürme

İleri beslemeli çıktı çoğu zaman iyi bir başlangıçtır ama en iyi değildir. Makalede on karelik pozda AUC@30, Re10K'da 85,3'ten 93,5'e; IMC'de AUC@10 71,26'dan 84,91'e çıkar; süre 0,2 s'den yaklaşık 1,8 s'ye (VGGT Tablo 1, 10). Hat:

![Türetme kartı: 9. Demet ayarıyla son iyileştirme ve COLMAP biçimine dönüştürme](gorsel/k4-tur-10.png)

*Türetme kartı: Demet ayarıyla son iyileştirme ve COLMAP biçimine dönüştürme (adımlar numaralı).*

**COLMAP metin biçimi.** Ders 4.5'teki COLMAP üç metin dosyası okur:

- `cameras.txt`: `CAMERA_ID MODEL WIDTH HEIGHT PARAMS[]`; `PINHOLE` için `f_x f_y c_x c_y`.
- `images.txt`: görüntü başına iki satır. Birinci: `IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME`; ikinci: `X Y POINT3D_ID` üçlüleri.
- `points3D.txt`: `POINT3D_ID X Y Z R G B ERROR` ve iz: `(IMAGE_ID, POINT2D_IDX)` çiftleri.

Dönüşüm adımları:

![Türetme kartı: 9. Demet ayarıyla son iyileştirme ve COLMAP biçimine dönüştürme](gorsel/k4-tur-11.png)

*Türetme kartı: Demet ayarıyla son iyileştirme ve COLMAP biçimine dönüştürme (adımlar numaralı).*

Kodun 9. bölümü bu dosyaları yazar, kendi okuyucusuyla geri okur ve yeniden izdüşüm hatasını yeniden hesaplar; ardından `pycolmap` ile okur.

#### 10. Görüntü sayısıyla hız ve bellek

4. bölümün sonucu: süre *t*(*N*) ≈ *aN*² + *bN* + *c*; karesel terim küresel dikkatten, doğrusal terim izdüşüm ve MLP'den gelir. Bellek: ağırlıklar sabit, etkinleşmeler *N*'de doğrusal (bellek-verimli dikkatle). Makale (H100, 336×518, yalnız gövde): 1 kare 0,04 s / 1,88 GB; 20 kare 0,31 s / 5,58 GB; 200 kare 8,75 s / 40,63 GB (VGGT Tablo 9). Kamera başlığı gövde süresinin yaklaşık %5'idir; bir DPT başlığı kare başına yaklaşık 0,03 s ve 0,2 GB ister. Başlıklar kare başına bağımsız olduğundan bellek darsa kare kare çalıştırılabilir; gövde ise bütün kareleri birlikte görmelidir (VGGT §5). Bu makinede (RTX 5070 Ti, 6 GB sınır) gövde bf16'ya çevrilir, başlıklar fp32 kalır; kodun 10. bölümü *N* = 1 ile 32 arasını ölçer.

#### 11. DUSt3R, MASt3R ve COLMAP ile karşılaştırma

![Tablo](gorsel/k4-tab-01.png)

Kaynak: VGGT Tablo 1 (Re10K, H100 süreleri), Tablo 3 (ETH3D), Tablo 10 (IMC; COLMAP satırı SIFT + NN). Tablo 1'deki "Colmap+SPSG" SuperPoint + SuperGlue eşlemeli COLMAP'tir. IMC'de DUSt3R/MASt3R'ın eğitim kümesi bazı sahnelerle örtüşür (VGGT Ek C). Bu makine satırı kodun 7. ve 10. bölümünden gelir.

**Zayıf yönler** (VGGT §5 "Limitations"): balık gözü ve panorama desteklenmez; aşırı dönmelerde başarım düşer; büyük şekil değiştiren (non-rigid) sahnede başarısız olur. Kare sayısı GPU belleğiyle sınırlıdır. Çıktı ölçeksizdir. Lisans: VGGT-1B ağırlıkları `cc-by-nc-4.0`'dır (model kartı), yani ticari olmayan kullanım; DUSt3R/MASt3R da ticari olmayan lisanslıdır.

#### 12. İleri beslemeli 3B'nin üretken kullanımı

VGGT'nin gövdesi başka görevlere de taban olur. Makale iki örnek verir (VGGT §4.6): (1) Yeni görüş sentezi (novel view synthesis): hedef görüşler Plücker ışın görüntüleriyle belirteçlere çevrilir, giriş kameraları *verilmeden* bir DPT başlığı hedef görüntünün RGB'sini kestirir; GSO'da PSNR 30,41 (kamerası bilinen LVSM 31,71; VGGT Tablo 7). (2) Dinamik nokta izleme: CoTracker'ın öznitelik çıkarıcısı VGGT gövdesiyle değiştirilir; TAP-Vid RGB-S'te `δ_avg^vis` 78,9'dan 84,0'a çıkar (VGGT Tablo 8). İleri beslemeli 3B yeniden kurmanın üretken modellerle birleşmesi [Aşama 6, Ders 0030](../../asama-6/lessons/0030-ileri-beslemeli-3b-yeniden-kurma.html)'da anlatılır.

### Elle örnek: belirteç sayısı, kamera kodlaması, nokta, normalleştirme, güven

Beş küçük hesap. Hepsini kodun 1. bölümü doğrular.

#### Adım 1: belirteç sayısı ve dikkat maliyeti

- Girdi 392×518: 392/14 = 28, 518/14 = 37; *K*′ = 28·37 = 1036; *K* = 1036 + 1 + 4 = 1041.
- *N* = 20: çift sayısı 20·19/2 = 190.
- Çerçeve puanı: *NK*² = 20·1041² = 20·1 083 681 = 21 673 620.
- Küresel puan: (*NK*)² = 20 820² = 433 472 400. Oran 433 472 400/21 673 620 = 20 = *N*.
- Küçük örnek *N* = 3, *K* = 4: çerçeve 3·16 = 48, küresel 12² = 144; oran 3.
- FLOP, *N* = 20, *C* = 1024, blok başına: doğrusal 24*NKC*² = 24·20 820·1 048 576 = 5,240×10¹¹; çerçeve dikkati 4*NK*²*C* = 4·21 673 620·1024 = 8,878×10¹⁰; küresel dikkat 4(*NK*)²*C* = 4·433 472 400·1024 = 1,776×10¹². Küresel dikkat, doğrusal kısmın 3,4 katıdır; eşik *N* > 6·1024/1041 = 5,90.
- 24 blok çifti: 24·(2·5,240×10¹¹ + 8,878×10¹⁰ + 1,776×10¹²) = 24·2,912×10¹² = 6,99×10¹³ FLOP (DINOv2 ve başlıklar hariç).

#### Adım 2: 9 sayıdan iç ve dış parametre

*H* = 392, *W* = 518. Kodlama: *t* = (0,10; −0,05; 0,20), *q* = (0; 0,087156; 0; 0,996195), fovₕ = 0,86, `fov_w = 1,06` radyan.

- *q*: y ekseni etrafında 10°. sin 5° = 0,087156, cos 5° = 0,996195. |*q*| = 1.
- Dönme formülü, *x* = *z* = 0, *y* = 0,087156, *w* = 0,996195: *R*₀₀ = 1 − 2*y*² = 1 − 2·0,007596 = 0,984808 = cos 10°; *R*₀₂ = 2*yw* = 2·0,087156·0,996195 = 0,173648 = sin 10°; *R*₂₀ = −2*yw* = −0,173648; *R*₂₂ = 0,984808; *R*₁₁ = 1; öteki elemanlar 0.
- `f_y = 196/tan(0,43) = 196/0,458621 = 427,3681`.
- *f*ₓ = 259/tan(0,53) = 259/0,585917 = 442,0421.
- *c*ₓ = 259, `c_y = 196`.
- Kamera merkezi *C* = −*R*ᵀ*t*. *R*ᵀ*t*: birinci bileşen 0,984808·0,10 + (−0,173648)·0,20 = 0,098481 − 0,034730 = 0,063751; ikinci −0,05; üçüncü 0,173648·0,10 + 0,984808·0,20 = 0,017365 + 0,196962 = 0,214326. *C* = (−0,063751; 0,05; −0,214326).

#### Adım 3: derinlik + kameradan nokta

Piksel (*u*, *v*) = (300, 150), derinlik *d* = 2; *K* ve [*R* | *t*] Adım 2'den.

- Normalleştirilmiş koordinat: (300 − 259)/442,0421 = 41/442,0421 = 0,092751; (150 − 196)/427,3681 = −46/427,3681 = −0,107636.
- *x*ₖₐₘ = 2·(0,092751; −0,107636; 1) = (0,185503; −0,215271; 2).
- *x*ₖₐₘ − *t* = (0,085503; −0,165271; 1,8).
- *X* = *R*ᵀ(*x*ₖₐₘ − *t*): *X*₁ = 0,984808·0,085503 + (−0,173648)·1,8 = 0,084204 − 0,312567 = −0,228363; *X*₂ = −0,165271; *X*₃ = 0,173648·0,085503 + 0,984808·1,8 = 0,014847 + 1,772654 = 1,787501.
- Sonuç *X* = (−0,228363; −0,165271; 1,787501). Depodaki `unproject_depth_map_to_point_map` aynı sayıyı verir.

#### Adım 4: ilk kamera çerçevesi, ölçek ve değişmezlik

Dünya noktaları *X*₁ = (1, 0, 4), *X*₂ = (−1, 1, 5), *X*₃ = (0, −1, 3). Kamera 1: *R*₁ = *I*, *t*₁ = (0, 0, −1). Kamera 2: *R*₂ = *I*, *t*₂ = (−1, 0, −1).

- İlk kamerada: *P* = *X* + *t*₁: (1, 0, 3), (−1, 1, 4), (0, −1, 2).
- Uzaklıklar: √(1 + 0 + 9) = √(10) = 3,162278; √(1 + 1 + 16) = √(18) = 4,242641; √(0 + 1 + 4) = √5 = 2,236068.
- *d̄* = (3,162278 + 4,242641 + 2,236068)/3 = 9,640987/3 = 3,213662.
- Normalleştirilmiş: (0,311171; 0; 0,933514), (−0,311171; 0,311171; 1,244686), (0; −0,311171; 0,622343). (1/3,213662 = 0,311171.)
- Kamera 2: *R*₂′ = *R*₂*R*₁ᵀ = *I*; *t*₂′ = *t*₂ − *R*₂′ *t*₁ = (−1, 0, −1) − (0, 0, −1) = (−1, 0, 0); bölünce (−0,311171; 0; 0).
- Değişmezlik: sahneye *s* = 2,5, rastgele bir dönme ve öteleme uygulanır; kameralar 6. bölümün 1. adımındaki gibi değişir. Ölçek 2,5·3,213662 = 8,034155 olur; normalleştirilmiş nokta ve kameralar aynı kalır (kod: fark 10⁻¹⁶ düzeyinde).

#### Adım 5: güven ağırlıklı kaybın en iyi güveni

*α* = 0,2 (depo), ℓ(*c*) = *c* *e* − 0,2 ln *c*, *c* > 1.

- *e* = 0,01: *c*\* = 0,2/0,01 = 20. ℓ\* = 0,2(1 + ln 0,05) = 0,2(1 − 2,995732) = −0,399146. Kolay piksel: yüksek güven, negatif kayıp.
- *e* = 0,1: *c*\* = 2. ℓ\* = 0,2(1 + ln 0,5) = 0,2(1 − 0,693147) = 0,061371.
- *e* = 0,5 ≥ *α*: *c*\* → 1, ℓ\* → 0,5. Zor piksel: güven en küçük, kayıp hatanın kendisi.
- Çok görevli toplam, örnek kayıplar (0,30; 0,12; 0,20; 4,0): 0,30 + 0,12 + 0,20 + 0,05·4,0 = 0,82. İz kaybı piksel biriminde büyük olduğu için *λ* = 0,05 onu öteki kayıpların düzeyine indirir.

### Kod: VGGT ile 20 karelik videodan yörünge ve nokta bulutu

Dosya: `asama-4/kod/0032_vggt_yorunge.py`. Ortam: `asama-4/.venv-gpu`; Python 3.12, PyTorch 2.15.0+cu132, NumPy 2.5.4, SciPy 1.18.1, OpenCV 5.1.0, Matplotlib 3.11.2, `huggingface_hub`, `safetensors`; `vggt` paketi resmî depodan (`asama-4/veri/repolar/vggt`). COLMAP dosyasını okuma denetimi için `asama-4/.venv`'deki pycolmap 4.2.1 alt süreçte çağrılır. GPU: RTX 5070 Ti. Çalıştırma: `python araclar/gpu_calistir.py asama-4/.venv-gpu/Scripts/python.exe asama-4/kod/0032_vggt_yorunge.py` (tek GPU süreci; kilit ve bellek kapısı bekler). Çalıştırma yaklaşık 100 s sürer (ağırlık inmişse); GPU tepe belleği 5,35 GB. Tohum sabit (`np.random.default_rng(0)`, `torch.manual_seed(0)`). İlk çalıştırmada `facebook/VGGT-1B` ağırlığı (`model.safetensors`, 5,03 GB) resmî Hugging Face deposundan iner. Bu derste kamera karesi yerine TUM RGB-D `fr1_xyz` kareleri kullanılır; kareler Ders 4.5'teki gibi bozulması giderilerek (`cv2.undistort`, yeni *K* = `K_TUM`) yazılır. Kareler, Ders 4.5'te COLMAP'in kaydettiği 197 kare arasından eşit aralıkla seçilir; böylece COLMAP pozu her kare için vardır. Ders 4.5'in ara dosyası (`.denetim/0025_ara/colmap/sparse/0`) yoksa kareler `rgb.txt`'ten seçilir ve COLMAP karşılaştırması atlanır.

**Bellek ayarı.** 6 GB sınırı için gövde (`aggregator`, 909,1 milyon parametre) bf16'ya çevrilir; başlıklar fp32 kalır ve gövdenin ara belirteçleri başlıklara girmeden fp32'ye çevrilir (`float_liste`). Makale bf16 karışık duyarlıkla (mixed precision) eğitir (VGGT §3.4); depo örneği çıkarımda `autocast(bfloat16)` kullanır. DPT başlıkları `frames_chunk_size=2` ile iki karelik parçalarla çalışır (tepe 6,18 GB → 4,62 GB); iz bölümünde gövde CPU'ya alınır ve ara liste atılır (tepe 8,49 GB → 5,35 GB). Burada ağırlıklar da bf16'dır; bu, fp32 ağırlıklı çıkarımdan biraz farklı sayı verebilir.

**İşlevler.**

- `umeyama`, `ate_rmse`, `tum_yorunge_oku`: Ders 4.5'teki işlevlerin aynısı (Sim(3) kapalı çözümü, ATE, TUM yörüngesi).
- `en_yakin(t_ara, t_ref, en_cok)`: zaman damgası eşleştirme; 20 ms'den uzaksa geçersiz.
- `merkez(E)`: *C* = −*R*ᵀ*t*, bütün kareler için (5. bölüm).
- `colmap_images_bin(yol)`: COLMAP'in ikili `images.bin` dosyasını okur: görüntü başına kimlik, `(q_w, q_x, q_y, q_z)`, *t*, kamera kimliği, ad, 2B noktalar. Ders 4.5'in yörüngesini GPU ortamında (pycolmap yok) okumak için.
- `gpu_olc(fn, tekrar)`: ısınma, `torch.cuda.synchronize()` ile sınırlanmış 3 tekrar, medyan süre ve tepe bellek (ağırlıklar dahil). GPU çağrıları zaman uyumsuzdur; senkronizasyonsuz ölçüm yalnız kuyruğa koyma süresini verir.
- `float_liste`: gövdenin 24 girdili ara belirteç listesini fp32'ye çevirir; yalnız DPT'nin kullandığı katmanlar doludur, ötekiler `None`'dır.
- `normallestir(Pw, Es)` (1(d) içinde): 6. bölümün dört adımı.
- `govde`, `basliklar` (4. bölüm): gövde ve kamera, derinlik, nokta başlıkları ayrı çağrılır; böylece süreleri ayrı ölçülür.
- `donme_acisi`: iki dönmenin farkı, `arccos((iz(R_a^T R_b) − 1)/2)`; `iz(R_a^T R_b) = Σ_ij (R_a)_ij (R_b)_ij`.
- `izdus`, `artik` (8. bölüm): izdüşüm ve demet ayarı artığı. Parametre: kare 2…20'nin dönme vektörü + ötelemesi (6 sayı), noktaların 3B konumu. Kare 1 VGGT'nin verdiği gibi sabit. İç parametre her kare için VGGT'den, sabit.

```
"""Ders 0032 — VGGT: tek geçişte çok görüntülü geometri.

Bölümler (çıktıdaki == başlıkları):
  1. Elle örnekler (NumPy + vggt yardımcıları, CPU): çift sayısı ve dikkat maliyeti,
     poz kodlaması (9 sayı), derinlik + kameradan nokta, ilk kamera ve ölçek
     normalleştirmesi, güven ağırlıklı kaybın en iyi güveni.
  2. Veri: TUM fr1_xyz'den 20 kare (Ders 25'te COLMAP'in kaydettiği kareler arasından).
  3. Model: facebook/VGGT-1B (resmî HF deposu), gövde bf16, başlıklar fp32.
  4. İleri geçiş: kamera, derinlik, nokta haritası, iz öznitelikleri; süre ve bellek.
  5. Çıktı denetimi: ilk kamera, iç parametre, ölçek.
  6. Fazla tahmin: derinlik + kameradan nokta haritası ile nokta başlığı (Chamfer).
  7. Yörünge: ATE (VGGT, kamera başlığının 4 yinelemesi, Ders 25 COLMAP).
  8. İz başlığı ve demet ayarı (scipy least_squares, seyrek Jacobian).
  9. COLMAP metin biçimine dönüştürme ve geri okuma (pycolmap ile de).
 10. Görüntü sayısıyla süre ve bellek.
 11. Şekiller.

Çalıştırma (GPU kilidi ve bellek kapısıyla):
  python araclar/gpu_calistir.py asama-4/.venv-gpu/Scripts/python.exe asama-4/kod/0032_vggt_yorunge.py
"""
import os
import platform
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import scipy
import torch
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

KOK = Path(__file__).resolve().parents[1]                       # asama-4
VERI = KOK / "veri" / "tum" / "rgbd_dataset_freiburg1_xyz"
CIKTI = KOK / "kod" / "cikti"
ARA = KOK / ".denetim" / "0032_ara"                             # yalnız bu dersin ara dosyaları
COLMAP_0025 = KOK / ".denetim" / "0025_ara" / "colmap" / "sparse" / "0"
CPU_PY = KOK / ".venv" / "Scripts" / "python.exe"               # pycolmap bu ortamda
sys.path.insert(0, str(KOK / "veri" / "repolar" / "vggt"))

from vggt.models.vggt import VGGT  # noqa: E402
from vggt.utils.geometry import unproject_depth_map_to_point_map  # noqa: E402
from vggt.utils.load_fn import load_and_preprocess_images  # noqa: E402
from vggt.utils.pose_enc import pose_encoding_to_extri_intri  # noqa: E402

# TUM fr1 RGB kamerası (Ders 25 ile aynı): fx fy cx cy, k1 k2 p1 p2 k3
K_TUM = np.array([[517.3, 0.0, 318.6], [0.0, 516.5, 255.3], [0.0, 0.0, 1.0]])
DIST = np.array([0.2624, -0.9531, -0.0054, 0.0026, 1.1633])
# TUM derinlik PNG'si: 16 bit, 5000 = 1 m; kayıtlı derinlik için fabrika iç parametresi
K_DERINLIK = (525.0, 525.0, 319.5, 239.5)
N_KARE = 20
N_OLCEK = (1, 2, 4, 8, 16, 20, 24, 32)
BELLEK_SINIR_GB = 6.0
np.set_printoptions(precision=6, suppress=True)
rng = np.random.default_rng(0)
torch.manual_seed(0)


# ------------------------------------------------------------------ yardımcılar
def umeyama(P, Q):
    """Q ≈ s R P + t için kapalı çözüm (Ders 25 ile aynı). P, Q: (n, 3)."""
    n = len(P)
    mp, mq = P.mean(0), Q.mean(0)
    Pc, Qc = P - mp, Q - mq
    sp2 = (Pc ** 2).sum() / n
    S = Qc.T @ Pc / n
    U, D, Vt = np.linalg.svd(S)
    W = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        W[2, 2] = -1.0
    R = U @ W @ Vt
    s = float((D * np.diag(W)).sum() / sp2)
    return s, R, mq - s * R @ mp


def ate_rmse(P, Q):
    """Sim(3) hizalı mutlak yörünge hatası: sqrt(mean ||q - (sRp+t)||^2)."""
    s, R, t = umeyama(P, Q)
    e = np.linalg.norm(Q - (s * (R @ P.T).T + t), axis=1)
    return float(np.sqrt((e ** 2).mean())), e, (s, R, t)


def tum_yorunge_oku(yol):
    """TUM biçimi: t tx ty tz qx qy qz qw -> zaman, R_wc, C."""
    a = np.loadtxt(yol, comments="#")
    return a[:, 0], Rotation.from_quat(a[:, 4:8]).as_matrix(), a[:, 1:4]


def en_yakin(t_ara, t_ref, en_cok=0.02):
    j = np.clip(np.searchsorted(t_ref, t_ara), 1, len(t_ref) - 1)
    j = np.where(np.abs(t_ref[j - 1] - t_ara) < np.abs(t_ref[j] - t_ara), j - 1, j)
    return j, np.abs(t_ref[j] - t_ara) <= en_cok


def merkez(E):
    """E: (S, 3, 4) kameradan-dünyaya değil, dünyadan-kameraya [R|t]. Merkez C = -R^T t."""
    return -np.einsum("sji,sj->si", E[:, :, :3], E[:, :, 3])


def colmap_images_bin(yol):
    """COLMAP images.bin: ad -> (qvec wxyz, tvec); poz dünyadan-kameraya."""
    out = {}
    with open(yol, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            f.read(4)                                          # image_id
            q = np.array(struct.unpack("<4d", f.read(32)))
            t = np.array(struct.unpack("<3d", f.read(24)))
            f.read(4)                                          # camera_id
            ad = b""
            while (c := f.read(1)) != b"\0":
                ad += c
            m = struct.unpack("<Q", f.read(8))[0]
            f.read(24 * m)                                     # x, y (double), point3D_id (int64)
            out[ad.decode()] = (q, t)
    return out


TEPE = [0.0]                                                    # bütün ölçümlerin en büyük tepe belleği


def gpu_olc(fn, tekrar=3):
    """Isınma + senkronize tekrar; medyan süre (s) ve tepe bellek (GB)."""
    fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    sureler = []
    for _ in range(tekrar):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        sureler.append(time.perf_counter() - t0)
    tepe = torch.cuda.max_memory_allocated() / 2**30
    TEPE[0] = max(TEPE[0], tepe)
    return float(np.median(sureler)), tepe


def float_liste(liste):
    """Gövdenin ara belirteç listesi (bf16) -> fp32; None girdileri korunur."""
    return [None if x is None else x.float() for x in liste]


def main():
    t_bas = time.perf_counter()
    CIKTI.mkdir(parents=True, exist_ok=True)
    ARA.mkdir(parents=True, exist_ok=True)
    cihaz = "cuda"
    print(f"Python {platform.python_version()}, torch {torch.__version__}, NumPy {np.__version__}, "
          f"SciPy {scipy.__version__}, OpenCV {cv2.__version__}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")

    # ============================================================ 1. Elle örnekler
    print("\n== 1. Elle örnekler ==")
    # (a) Çift sayısı ve dikkat maliyeti
    H, W, p = 392, 518, 14
    K_bel = (H // p) * (W // p) + 1 + 4                      # yama + kamera + 4 kayıt belirteci
    print(f"(a) {H}x{W} görüntü, yama {p}: {H // p}x{W // p} = {(H // p) * (W // p)} yama, "
          f"+1 kamera +4 kayıt = K = {K_bel} belirteç/kare")
    for N in (3, 20, 100):
        print(f"    N = {N:3d}: çift sayısı N(N-1)/2 = {N * (N - 1) // 2:5d}; çerçeve dikkati puan sayısı "
              f"N K^2 = {N * K_bel ** 2:.4e}; küresel (N K)^2 = {(N * K_bel) ** 2:.4e}; oran {N}")
    Kk = 4
    print(f"    küçük örnek N = 3, K = {Kk}: çerçeve 3*{Kk}^2 = {3 * Kk ** 2}, küresel (3*{Kk})^2 = {(3 * Kk) ** 2}")
    C = 1024
    N = 20
    f_dog = 24 * N * K_bel * C ** 2                            # QKV + çıkış + MLP (4C), çarpma-toplama x 2
    f_cer = 4 * N * K_bel ** 2 * C                             # QK^T ve AV, çerçeve dikkati
    f_kur = 4 * (N * K_bel) ** 2 * C                           # QK^T ve AV, küresel dikkat
    print(f"    N = 20, C = {C}: blok başına doğrusal kısım 24 N K C^2 = {f_dog:.3e} FLOP; çerçeve dikkati "
          f"4 N K^2 C = {f_cer:.3e}; küresel dikkat 4 (N K)^2 C = {f_kur:.3e}")
    print(f"    24 katman çifti toplamı {24 * (2 * f_dog + f_cer + f_kur):.3e} FLOP; küresel dikkat doğrusal kısmı "
          f"N K > 6 C = {6 * C} belirteçte geçer, yani N > {6 * C / K_bel:.2f} kare")

    # (b) Poz kodlaması: [t (3), q xyzw (4), fov_h, fov_w]
    aci = np.radians(10.0)
    enc = torch.tensor([[[0.10, -0.05, 0.20, 0.0, np.sin(aci / 2), 0.0, np.cos(aci / 2), 0.86, 1.06]]],
                       dtype=torch.float64)
    E_b, K_b = pose_encoding_to_extri_intri(enc, (H, W))
    E_b, K_b = E_b[0, 0].numpy(), K_b[0, 0].double().numpy()
    fy_el = (H / 2) / np.tan(0.86 / 2)
    fx_el = (W / 2) / np.tan(1.06 / 2)
    R_el = np.array([[np.cos(aci), 0, np.sin(aci)], [0, 1, 0], [-np.sin(aci), 0, np.cos(aci)]])
    print(f"(b) q = (0, {np.sin(aci / 2):.6f}, 0, {np.cos(aci / 2):.6f}) (xyzw, y ekseni etrafında 10 derece)")
    print(f"    tan(0.43) = {np.tan(0.43):.6f}, fy = 196 / tan(0.43) = {fy_el:.4f}; "
          f"tan(0.53) = {np.tan(0.53):.6f}, fx = 259 / tan(0.53) = {fx_el:.4f}")
    print(f"    vggt K: fx {K_b[0, 0]:.4f}, fy {K_b[1, 1]:.4f}, cx {K_b[0, 2]:.1f}, cy {K_b[1, 2]:.1f}")
    print(f"    vggt R =\n{E_b[:, :3]}\n    |R - R_elle| en çok {np.abs(E_b[:, :3] - R_el).max():.2e}; "
          f"|K fark| en çok {max(abs(K_b[0, 0] - fx_el), abs(K_b[1, 1] - fy_el)):.2e} (float32 iç hesap)")
    C_b = -R_el.T @ E_b[:, 3]
    print(f"    kamera merkezi C = -R^T t = {C_b}")

    # (c) Derinlik + kameradan nokta
    u, v, d = 300, 150, 2.0
    Kb = np.array([[fx_el, 0, W / 2], [0, fy_el, H / 2], [0, 0, 1]])
    x_kam = d * np.array([(u - W / 2) / fx_el, (v - H / 2) / fy_el, 1.0])
    X_el = R_el.T @ (x_kam - E_b[:, 3])
    dm = np.full((1, H, W, 1), d)
    X_vggt = unproject_depth_map_to_point_map(dm, E_b[None], Kb[None])[0, v, u]
    print(f"(c) piksel (u, v) = ({u}, {v}), d = {d}: x_kam = d K^-1 [u v 1] = {x_kam}")
    print(f"    X = R^T (x_kam - t) = {X_el}; vggt unproject {X_vggt}; fark {np.abs(X_el - X_vggt).max():.2e}")

    # (d) İlk kamera çerçevesi ve ölçek normalleştirmesi
    Pw = np.array([[1.0, 0, 4], [-1, 1, 5], [0, -1, 3]])
    E1 = np.hstack([np.eye(3), [[0], [0], [-1.0]]])
    E2 = np.hstack([np.eye(3), [[-1.0], [0], [-1.0]]])

    def normallestir(Pw, Es):
        R1, t1 = Es[0][:, :3], Es[0][:, 3]
        P1 = Pw @ R1.T + t1                                    # ilk kameranın çerçevesi
        olcek = np.linalg.norm(P1, axis=1).mean()
        yeni = []
        for E in Es:                                           # E_i' = E_i E_1^{-1}
            R = E[:, :3] @ R1.T
            t = E[:, 3] - R @ t1
            yeni.append(np.hstack([R, (t / olcek)[:, None]]))
        return P1 / olcek, yeni, olcek

    Pn, En, ol = normallestir(Pw, [E1, E2])
    print(f"(d) ilk kamera çerçevesinde noktalar:\n{Pw @ E1[:, :3].T + E1[:, 3]}")
    print(f"    uzaklıklar {np.linalg.norm(Pw @ E1[:, :3].T + E1[:, 3], axis=1)}; ortalama ölçek {ol:.6f}")
    print(f"    normalleştirilmiş noktalar:\n{Pn}\n    kamera 2: R = I, t' = {En[1][:, 3]}")
    Rs = Rotation.from_rotvec([0.4, -0.7, 0.2]).as_matrix()
    s_, t_ = 2.5, np.array([3.0, -1.0, 7.0])                 # sahneye Sim(3): x -> s Rs x + t_
    Pw2 = s_ * Pw @ Rs.T + t_
    Es2 = []
    for E in (E1, E2):                                         # aynı görüntüler: E'(x') = s E(x)
        R = E[:, :3] @ Rs.T
        Es2.append(np.hstack([R, (s_ * E[:, 3] - R @ t_)[:, None]]))
    Pn2, En2, ol2 = normallestir(Pw2, Es2)
    print(f"    sahneye Sim(3) (s = 2.5) uygulanınca: ölçek {ol2:.6f} (= 2.5 x {ol:.6f}); "
          f"normalleştirilmiş nokta farkı {np.abs(Pn2 - Pn).max():.2e}, kamera farkı "
          f"{max(np.abs(a - b).max() for a, b in zip(En, En2)):.2e} (eşik 1e-12)")

    # (e) Güven ağırlıklı kayıp: l(c) = c e - alpha ln c, c = 1 + exp(x) > 1
    alfa = 0.2
    c_izgara = 1 + np.exp(np.linspace(-12, 6, 200001))
    for e in (0.01, 0.1, 0.5):
        l = c_izgara * e - alfa * np.log(c_izgara)
        c_teori = max(alfa / e, 1.0)
        l_teori = c_teori * e - alfa * np.log(c_teori)
        print(f"(e) e = {e:4.2f}: c* = max(alpha/e, 1) = {c_teori:7.4f}, l* = {l_teori:+.6f}; ızgara "
              f"c = {c_izgara[l.argmin()]:7.4f}, l = {l.min():+.6f}")
    print(f"    çok görevli kayıp L = L_kam + L_der + L_nok + 0.05 L_iz; örnek (0.30, 0.12, 0.20, 4.0): "
          f"{0.30 + 0.12 + 0.20 + 0.05 * 4.0:.2f}")

    # ============================================================ 2. Veri
    print(f"\n== 2. Veri: TUM fr1_xyz, {N_KARE} kare ==")
    if not (VERI / "rgb.txt").exists():
        print(f"TUM verisi yok: {VERI}. İndir: https://cvg.cit.tum.de/rgbd/dataset/freiburg1/"
              f"rgbd_dataset_freiburg1_xyz.tgz")
        return
    rgb = [s.split() for s in open(VERI / "rgb.txt") if not s.startswith("#")]
    rgb_t = np.array([float(a) for a, _ in rgb])
    colmap = colmap_images_bin(COLMAP_0025 / "images.bin") if (COLMAP_0025 / "images.bin").exists() else {}
    if colmap:
        ad_t = sorted((float(ad.split("_")[1][:-4]), ad) for ad in colmap)
        aday_t = np.array([a for a, _ in ad_t])
        print(f"Ders 25 COLMAP modeli: {len(colmap)} kayıtlı kare ({COLMAP_0025.relative_to(KOK)})")
    else:
        aday_t = rgb_t
        print("Ders 25 COLMAP modeli yok: kareler rgb.txt'ten eşit aralıkla seçilir; COLMAP karşılaştırması atlanır")
    sec = np.round(np.linspace(0, len(aday_t) - 1, max(N_OLCEK))).astype(int)
    sec_t32 = aday_t[sec]                                      # ölçekleme için 32 kare
    sec_t = aday_t[np.round(np.linspace(0, len(aday_t) - 1, N_KARE)).astype(int)]
    kdir = ARA / "kareler"
    if kdir.exists():
        shutil.rmtree(kdir)
    kdir.mkdir(parents=True)

    def kare_yaz(ts):
        yollar = []
        for t in ts:
            k = int(np.argmin(np.abs(rgb_t - t)))
            bgr = cv2.undistort(cv2.imread(str(VERI / rgb[k][1])), K_TUM, DIST)   # yeni K = K_TUM
            yol = kdir / f"{t:.6f}.png"
            if not yol.exists():
                cv2.imwrite(str(yol), bgr)
            yollar.append(str(yol))
        return yollar

    yollar = kare_yaz(sec_t)
    yollar32 = kare_yaz(sec_t32)
    print(f"seçilen zamanlar: ilk {sec_t[0]:.3f}, son {sec_t[-1]:.3f}, süre {sec_t[-1] - sec_t[0]:.2f} s, "
          f"ortalama aralık {np.diff(sec_t).mean():.2f} s")
    gt_t, gt_R, gt_C = tum_yorunge_oku(VERI / "groundtruth.txt")
    j_gt, ok = en_yakin(sec_t, gt_t)
    print(f"yer gerçeği eşleşmesi {ok.sum()}/{N_KARE}; en büyük zaman farkı {np.abs(gt_t[j_gt] - sec_t).max() * 1e3:.2f} ms")
    G_C, G_R = gt_C[j_gt], gt_R[j_gt]                          # R_wc ve merkez
    yol_uz = np.linalg.norm(np.diff(G_C, axis=0), axis=1).sum()
    print(f"yer gerçeği: 20 kare arası yol {yol_uz:.3f} m; merkezlerin kapsadığı kutu "
          f"{np.ptp(G_C, axis=0).round(3)} m")
    images = load_and_preprocess_images(yollar)               # [S, 3, 392, 518], 0-1
    Hs, Ws = images.shape[-2:]
    print(f"ön işleme: 640x480 -> {Ws}x{Hs} (genişlik 518, yükseklik 14'ün katı); tensör {tuple(images.shape)}")

    # ============================================================ 3. Model
    print("\n== 3. Model ==")
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    yol_w = hf_hub_download("facebook/VGGT-1B", "model.safetensors")
    readme = Path(hf_hub_download("facebook/VGGT-1B", "README.md")).read_text(encoding="utf-8")
    lisans = [s for s in readme.splitlines() if s.startswith("license:")][0]
    model = VGGT()
    eksik = model.load_state_dict(load_file(yol_w), strict=True)
    n_par = sum(p.numel() for p in model.parameters())
    parca = {ad: sum(p.numel() for p in getattr(model, ad).parameters())
             for ad in ("aggregator", "camera_head", "depth_head", "point_head", "track_head")}
    print(f"ağırlık: facebook/VGGT-1B model.safetensors ({os.path.getsize(yol_w) / 1e9:.2f} GB); model kartı {lisans}")
    print(f"yükleme: {eksik}; parametre {n_par / 1e9:.3f} milyar")
    for ad, n in parca.items():
        print(f"   {ad:12s}: {n / 1e6:8.1f} milyon")
    agg = model.aggregator
    print(f"gövde: {len(agg.frame_blocks)} çerçeve + {len(agg.global_blocks)} küresel blok; boyut "
          f"{agg.camera_token.shape[-1]}; kamera belirteci {tuple(agg.camera_token.shape)}, kayıt belirteci "
          f"{tuple(agg.register_token.shape)} (2 = ilk kare / öteki kareler); DPT'ye giden katmanlar "
          f"{sorted(agg.cached_layer_indices)}")
    model.eval()
    model.aggregator.to(torch.bfloat16)                        # gövde bf16, başlıklar fp32
    model.to(cihaz)
    print(f"GPU'da model belleği {torch.cuda.memory_allocated() / 2**30:.2f} GB")

    # ============================================================ 4. İleri geçiş
    print(f"\n== 4. İleri geçiş: {N_KARE} kare ==")
    x = images.to(cihaz)[None]                                 # [1, S, 3, H, W]

    def govde(xx):
        with torch.no_grad():
            return model.aggregator(xx.to(torch.bfloat16))

    def basliklar(liste, ps, xx):
        with torch.no_grad():
            lf = float_liste(liste)
            pe = model.camera_head(lf)
            dep, dconf = model.depth_head(lf, images=xx, patch_start_idx=ps, frames_chunk_size=2)
            pts, pconf = model.point_head(lf, images=xx, patch_start_idx=ps, frames_chunk_size=2)
        return pe, dep, dconf, pts, pconf

    torch.cuda.reset_peak_memory_stats()
    t_g, m_g = gpu_olc(lambda: govde(x))
    liste, ps = govde(x)
    t_h, m_h = gpu_olc(lambda: basliklar(liste, ps, x))
    pe_list, dep, dconf, pts, pconf = basliklar(liste, ps, x)
    print(f"gövde: {t_g:.3f} s, tepe bellek {m_g:.2f} GB; başlıklar (kamera + derinlik + nokta): "
          f"{t_h:.3f} s, tepe {m_h:.2f} GB")
    dolu = [i for i, a in enumerate(liste) if a is not None]
    print(f"ara belirteç listesi: {len(liste)} girdi, dolu olanlar {dolu}; her biri {tuple(liste[dolu[0]].shape)} "
          f"(çerçeve ve küresel çıktı yan yana: 2 x 1024)")
    print(f"pose_enc: {len(pe_list)} yineleme, son {tuple(pe_list[-1].shape)}; derinlik {tuple(dep.shape)}, "
          f"güven {tuple(dconf.shape)}; nokta {tuple(pts.shape)}")
    E_list = [pose_encoding_to_extri_intri(pe, (Hs, Ws))[0][0].double().cpu().numpy() for pe in pe_list]
    E, Kp = (a[0].double().cpu().numpy() for a in pose_encoding_to_extri_intri(pe_list[-1], (Hs, Ws)))
    D = dep[0, ..., 0].double().cpu().numpy()                  # [S, H, W]
    Dc = dconf[0].double().cpu().numpy()
    P_bas = pts[0].double().cpu().numpy()                      # [S, H, W, 3]
    Pc = pconf[0].double().cpu().numpy()
    q = pe_list[-1][0, :, 3:7].double().cpu().numpy()
    print(f"dörtlü normu: en küçük {np.linalg.norm(q, axis=1).min():.4f}, en büyük "
          f"{np.linalg.norm(q, axis=1).max():.4f} (quat_to_mat normalleştirir)")
    print(f"derinlik güveni: en küçük {Dc.min():.3f} (> 1, çünkü 1 + exp), medyan {np.median(Dc):.2f}, "
          f"en büyük {Dc.max():.1f}")

    def donme_acisi(Ra, Rb):
        c = (np.einsum("sij,sij->s", Ra, Rb) - 1) / 2             # iz(Ra^T Rb) = toplam(Ra * Rb)
        return np.degrees(np.arccos(np.clip(c, -1, 1)))

    # Eşdeğişkenlik: kare 2..N karıştırılır, kare 1 yerinde kalır
    perm = np.r_[0, 1 + rng.permutation(N_KARE - 1)]
    ters = np.argsort(perm)
    liste_p, _ = govde(x[:, perm])
    pe_p, dep_p = basliklar(liste_p, ps, x[:, perm])[:2]
    E_p = pose_encoding_to_extri_intri(pe_p[-1], (Hs, Ws))[0][0].double().cpu().numpy()[ters]
    D_p = dep_p[0, ..., 0].double().cpu().numpy()[ters]
    olcek_C = np.linalg.norm(merkez(E) - merkez(E).mean(0), axis=1).mean()
    print(f"eşdeğişkenlik: sıra {perm[:8].tolist()}...; geri sıralanınca dönme farkı en çok "
          f"{donme_acisi(E[:, :, :3], E_p[:, :, :3]).max():.3f} derece, merkez farkı en çok "
          f"{np.abs(merkez(E) - merkez(E_p)).max() / olcek_C:.4f} (yörünge yarıçapına göre), derinlik göreli "
          f"farkı medyan {np.median(np.abs(D_p - D) / D):.4f}")
    perm2 = np.r_[N_KARE - 1, 1:N_KARE - 1, 0]                # ilk ve son kare yer değiştirir
    liste_p, _ = govde(x[:, perm2])
    E_2 = pose_encoding_to_extri_intri(basliklar(liste_p, ps, x[:, perm2])[0][-1], (Hs, Ws))[0][0]
    E_2 = E_2.double().cpu().numpy()[np.argsort(perm2)]
    print(f"ilk kare değişince: eski kare 1'in yeni dönmesi {donme_acisi(E[:1, :, :3], E_2[:1, :, :3])[0]:.3f} "
          f"derece, yeni başvuru (eski kare 20) |R - I| = {np.abs(E_2[-1, :, :3] - np.eye(3)).max():.2e}; "
          f"merkezler başka çerçevede: hizalamasız en büyük fark {np.abs(merkez(E) - merkez(E_2)).max() / olcek_C:.3f}")
    del liste_p, pe_p, dep_p

    # ============================================================ 5. Çıktı denetimi
    print("\n== 5. Çıktı denetimi: ilk kamera, iç parametre, ölçek ==")
    print(f"ilk kamera: |R_1 - I| en çok {np.abs(E[0, :, :3] - np.eye(3)).max():.2e}, |t_1| "
          f"{np.linalg.norm(E[0, :, 3]):.2e} (eşik 1e-2)")
    sx, sy = Ws / 640, Hs / 480
    fx_g, fy_g = K_TUM[0, 0] * sx, K_TUM[1, 1] * sy
    print(f"yeniden boyutlama: sx = {Ws}/640 = {sx:.6f}, sy = {Hs}/480 = {sy:.6f}")
    print(f"gerçek (TUM, ölçekli): fx {fx_g:.2f}, fy {fy_g:.2f}, cx {K_TUM[0, 2] * sx:.2f}, cy {K_TUM[1, 2] * sy:.2f}")
    print(f"VGGT: fx ortalama {Kp[:, 0, 0].mean():.2f} (std {Kp[:, 0, 0].std():.2f}), fy ortalama "
          f"{Kp[:, 1, 1].mean():.2f} (std {Kp[:, 1, 1].std():.2f}); cx = {Kp[0, 0, 2]:.1f}, cy = {Kp[0, 1, 2]:.1f} (sabit, merkez)")
    hata_f = 100 * abs(np.r_[Kp[:, 0, 0], Kp[:, 1, 1]].mean() / ((fx_g + fy_g) / 2) - 1)
    print(f"odak göreli hatası %{hata_f:.2f} (eşik %10); asal nokta varsayım hatası "
          f"({Ws / 2 - K_TUM[0, 2] * sx:+.2f}, {Hs / 2 - K_TUM[1, 2] * sy:+.2f}) piksel")
    P_dk = unproject_depth_map_to_point_map(D[..., None], E, Kp)   # derinlik + kamera
    print(f"ölçek: nokta başlığında ortalama ||P|| = {np.linalg.norm(P_bas, axis=-1).mean():.4f}; "
          f"derinlik + kamerada {np.linalg.norm(P_dk, axis=-1).mean():.4f} (eğitimde yer gerçeği 1'e normalleştirilir)")
    fark0 = np.linalg.norm(P_bas[0] - P_dk[0], axis=-1) / np.linalg.norm(P_dk[0], axis=-1)
    print(f"kare 1'de (kamera = dünya) iki yolun göreli farkı: medyan {np.median(fark0):.4f}, "
          f"%90 {np.percentile(fark0, 90):.4f}")

    # ============================================================ 7 (önce). Yörünge, ATE
    # Hizalama 6. bölümde de kullanılır; bu yüzden önce hesaplanır, 7. başlıkta yazdırılır.
    C_v = merkez(E)
    ate_v, e_v, (s_v, R_v, t_v) = ate_rmse(C_v, G_C)

    # ============================================================ 6. Fazla tahmin
    print("\n== 6. Fazla tahmin: derinlik + kamera ile nokta başlığı ==")
    dl, ok_d = en_yakin(sec_t, np.array([float(a) for a, _ in
                                         (s.split() for s in open(VERI / "depth.txt") if not s.startswith("#"))]))
    d_ad = [s.split()[1] for s in open(VERI / "depth.txt") if not s.startswith("#")]
    fxd, fyd, cxd, cyd = K_DERINLIK
    gt_bulut = []
    for i in range(N_KARE):
        z = cv2.imread(str(VERI / d_ad[dl[i]]), cv2.IMREAD_UNCHANGED).astype(np.float64) / 5000.0
        vv, uu = np.mgrid[0:480:4, 0:640:4]
        zz = z[::4, ::4]
        m = zz > 0
        Xc = np.stack([(uu[m] - cxd) / fxd * zz[m], (vv[m] - cyd) / fyd * zz[m], zz[m]], 1)
        gt_bulut.append(Xc @ G_R[i].T + G_C[i])               # kamera -> dünya (mocap)
    gt_bulut = np.concatenate(gt_bulut)
    gt_bulut = gt_bulut[rng.choice(len(gt_bulut), min(100000, len(gt_bulut)), replace=False)]
    agac_gt = cKDTree(gt_bulut)
    print(f"yer gerçeği bulutu: TUM derinliği (eşleşme {ok_d.sum()}/{N_KARE}), 4 pikselde bir, "
          f"{len(gt_bulut)} nokta; hizalama: yörüngeden Sim(3), s = {s_v:.4f}")
    sonuc6 = {}
    for ad, Pp in (("nokta başlığı", P_bas), ("derinlik + kamera", P_dk)):
        A = Pp.reshape(-1, 3)
        A = A[rng.choice(len(A), 100000, replace=False)]
        A = s_v * A @ R_v.T + t_v
        acc = agac_gt.query(A)[0]
        comp = cKDTree(A).query(gt_bulut)[0]
        sonuc6[ad] = (acc.mean(), comp.mean())
        print(f"   {ad:18s}: doğruluk (Acc) {100 * acc.mean():.2f} cm, tamlık (Comp) {100 * comp.mean():.2f} cm, "
              f"genel {50 * (acc.mean() + comp.mean()):.2f} cm; Acc medyanı {100 * np.median(acc):.2f} cm")
    g_n = sum(sonuc6["nokta başlığı"]) / 2
    g_d = sum(sonuc6["derinlik + kamera"]) / 2
    print(f"derinlik + kamera daha iyi mi (genel): {g_d < g_n} ({100 * g_d:.2f} < {100 * g_n:.2f} cm)")

    # ============================================================ 7. Yörünge
    print("\n== 7. Yörünge ve ATE ==")
    print(f"VGGT -> yer gerçeği: ATE RMSE {100 * ate_v:.2f} cm, en büyük {100 * e_v.max():.2f} cm, ölçek s = "
          f"{s_v:.4f} m/birim (eşik ATE < 5 cm)")
    for k, Ek in enumerate(E_list):
        print(f"   kamera başlığı yineleme {k + 1}: ATE {100 * ate_rmse(merkez(Ek), G_C)[0]:.2f} cm")
    sonuc7 = {"VGGT": (C_v, ate_v)}
    if colmap:
        ad_map = {round(float(a.split('_')[1][:-4]), 6): a for a in colmap}
        Ec = []
        for t in sec_t:
            qw, qx, qy, qz = colmap[ad_map[round(t, 6)]][0]
            Ec.append(np.hstack([Rotation.from_quat([qx, qy, qz, qw]).as_matrix(),
                                 colmap[ad_map[round(t, 6)]][1][:, None]]))
        C_c = merkez(np.array(Ec))
        ate_c = ate_rmse(C_c, G_C)[0]
        ate_vc, _, (s_vc, _, _) = ate_rmse(C_v, C_c)
        sonuc7["COLMAP (Ders 25)"] = (C_c, ate_c)
        print(f"COLMAP (Ders 25, aynı 20 kare) -> yer gerçeği: ATE RMSE {100 * ate_c:.2f} cm")
        print(f"VGGT -> COLMAP: ATE RMSE {ate_vc:.4f} COLMAP birimi (COLMAP yolu "
              f"{np.linalg.norm(np.diff(C_c, axis=0), axis=1).sum():.3f} birim); ölçek {s_vc:.3f}")

    # ============================================================ 8. İz başlığı ve demet ayarı
    print("\n== 8. İz başlığı ve demet ayarı ==")
    adim = 24
    vq, uq = np.mgrid[adim // 2:Hs:adim, adim // 2:Ws:adim]
    qp = np.stack([uq.ravel(), vq.ravel()], 1).astype(np.float32)     # kare 1'de sorgu (x, y)
    with torch.no_grad():
        lf = float_liste(liste)
        del liste                                              # gövde ve ara listesi bu bölümde gerekmez (6 GB sınırı)
        model.aggregator.to("cpu")
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        # TrackHead.forward = öznitelik DPT'si + izleyici; bellek için kare parçalı DPT, sonra izleyici
        fmap = model.track_head.feature_extractor(lf, x, ps, frames_chunk_size=2)
        del lf
        izl, vis, conf = model.track_head.tracker(query_points=torch.from_numpy(qp).to(cihaz)[None],
                                                  fmaps=fmap, iters=model.track_head.iters)
        torch.cuda.synchronize()
        t_iz = time.perf_counter() - t0
        m_iz = torch.cuda.max_memory_allocated() / 2**30
        TEPE[0] = max(TEPE[0], m_iz)
    iz = izl[-1][0].double().cpu().numpy()                    # [S, J, 2]
    np.savez_compressed(ARA / "0032_tahmin.npz", E=E, Kp=Kp, D=D, Dc=Dc, P_bas=P_bas, iz=iz,
                        vis=vis[0].double().cpu().numpy(), sec_t=sec_t)   # yalnız hata ayıklama için
    vis = vis[0].double().cpu().numpy()
    conf = conf[0].double().cpu().numpy()
    print(f"iz öznitelikleri T_i: {tuple(fmap.shape)} (B, S, C, H/2, W/2); sorgu {len(qp)} nokta "
          f"({adim} piksel ızgara, kare 1); süre {t_iz:.3f} s, tepe bellek {m_iz:.2f} GB; {len(izl)} yineleme")
    print(f"kare 1'de iz = sorgu mu: en büyük sapma {np.abs(iz[0] - qp).max():.3f} piksel")
    # başlangıç 3B noktalar: kare 1 derinliğinden (kamera 1 = dünya)
    ui, vi = qp[:, 0].astype(int), qp[:, 1].astype(int)
    X0 = P_dk[0, vi, ui]

    def izdus(Rv, tv, Kk, X):
        xc = X @ Rv.T + tv
        return (xc[:, :2] / xc[:, 2:3]) * np.diag(Kk)[:2] + Kk[:2, 2], xc[:, 2]

    gozlem = []                                               # (kare, nokta, u, v)
    for i in range(N_KARE):
        pr, z = izdus(E[i, :, :3], E[i, :, 3], Kp[i], X0)
        r = np.linalg.norm(pr - iz[i], axis=1)
        m = (vis[i] > 0.2) & (z > 0) & (r < 8.0)
        for jj in np.where(m)[0]:
            gozlem.append((i, jj, iz[i, jj, 0], iz[i, jj, 1]))
    gozlem = np.array(gozlem)
    say = np.bincount(gozlem[:, 1].astype(int), minlength=len(qp))
    iyi = np.where(say >= 3)[0]
    gozlem = gozlem[np.isin(gozlem[:, 1], iyi)]
    yeni_no = -np.ones(len(qp), int)
    yeni_no[iyi] = np.arange(len(iyi))
    gi, gj = gozlem[:, 0].astype(int), yeni_no[gozlem[:, 1].astype(int)]
    obs = gozlem[:, 2:4]
    print(f"gözlem: görünürlük > 0.2, önde, ilk yeniden izdüşüm < 8 piksel; {len(iyi)} nokta (>= 3 gözlem), "
          f"{len(obs)} gözlem; nokta başına ortalama {len(obs) / len(iyi):.1f} kare")
    n_kam = N_KARE - 1                                         # kare 1 VGGT'deki gibi sabit (ayar serbestliği)
    rv0 = Rotation.from_matrix(E[1:, :, :3]).as_rotvec()
    x0 = np.concatenate([np.hstack([rv0, E[1:, :, 3]]).ravel(), X0[iyi].ravel()])

    def artik(xx):
        kam = xx[:6 * n_kam].reshape(n_kam, 6)
        X = xx[6 * n_kam:].reshape(-1, 3)
        Rk = np.concatenate([E[:1, :, :3], Rotation.from_rotvec(kam[:, :3]).as_matrix()])
        tk = np.concatenate([E[:1, :, 3], kam[:, 3:]])
        xc = np.einsum("nij,nj->ni", Rk[gi], X[gj]) + tk[gi]
        f = np.stack([Kp[gi, 0, 0], Kp[gi, 1, 1]], 1)
        c = Kp[gi, :2, 2]
        return ((xc[:, :2] / xc[:, 2:3]) * f + c - obs).ravel()

    A = lil_matrix((2 * len(obs), len(x0)), dtype=int)
    for k in range(len(obs)):
        if gi[k] > 0:
            A[2 * k:2 * k + 2, 6 * (gi[k] - 1):6 * gi[k]] = 1
        A[2 * k:2 * k + 2, 6 * n_kam + 3 * gj[k]:6 * n_kam + 3 * gj[k] + 3] = 1
    r0 = np.linalg.norm(artik(x0).reshape(-1, 2), axis=1)
    t0 = time.perf_counter()
    cozum = least_squares(artik, x0, jac_sparsity=A, loss="huber", f_scale=1.0, x_scale="jac",
                          method="trf", max_nfev=200)
    t_ba = time.perf_counter() - t0
    r1 = np.linalg.norm(cozum.fun.reshape(-1, 2), axis=1)
    print(f"demet ayarı: parametre {len(x0)} ({n_kam} kamera x 6 + {len(iyi)} nokta x 3), artık {2 * len(obs)}; "
          f"Jacobian dolu oranı {A.nnz / (A.shape[0] * A.shape[1]):.5f}")
    print(f"   {cozum.nfev} değerlendirme, {t_ba:.2f} s, durum {cozum.status}")
    print(f"   yeniden izdüşüm hatası (piksel, {Ws}x{Hs}): önce ortalama {r0.mean():.3f}, medyan {np.median(r0):.3f}; "
          f"sonra ortalama {r1.mean():.3f}, medyan {np.median(r1):.3f}")
    kam = cozum.x[:6 * n_kam].reshape(n_kam, 6)
    E_ba = E.copy()
    E_ba[1:, :, :3] = Rotation.from_rotvec(kam[:, :3]).as_matrix()
    E_ba[1:, :, 3] = kam[:, 3:]
    X_ba = cozum.x[6 * n_kam:].reshape(-1, 3)
    C_ba = merkez(E_ba)
    ate_ba = ate_rmse(C_ba, G_C)[0]
    sonuc7["VGGT + demet ayarı"] = (C_ba, ate_ba)
    print(f"ATE: VGGT {100 * ate_v:.2f} cm -> VGGT + demet ayarı {100 * ate_ba:.2f} cm "
          f"(azaldı mı: {ate_ba < ate_v})")

    # ============================================================ 9. COLMAP biçimi
    print("\n== 9. COLMAP metin biçimi ==")
    cdir = ARA / "colmap_txt"
    if cdir.exists():
        shutil.rmtree(cdir)
    cdir.mkdir(parents=True)
    ox, oy = 640 / Ws, 480 / Hs                               # 518x392 -> 640x480
    with open(cdir / "cameras.txt", "w") as fh:
        fh.write("# CAMERA_ID MODEL WIDTH HEIGHT PARAMS[fx fy cx cy]\n")
        for i in range(N_KARE):
            fh.write(f"{i + 1} PINHOLE 640 480 {Kp[i, 0, 0] * ox:.9f} {Kp[i, 1, 1] * oy:.9f} "
                     f"{Kp[i, 0, 2] * ox:.9f} {Kp[i, 1, 2] * oy:.9f}\n")
    satir2 = {i: [] for i in range(N_KARE)}                   # kare -> [(x, y, nokta_id)]
    iz_el = {j: [] for j in range(len(iyi))}                  # nokta -> [(kare_id, 2B sıra)]
    for k in range(len(obs)):
        i, j = gi[k], gj[k]
        iz_el[j].append((i + 1, len(satir2[i])))
        satir2[i].append((obs[k, 0] * ox, obs[k, 1] * oy, j + 1))
    with open(cdir / "images.txt", "w") as fh:
        fh.write("# IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME\n# POINTS2D[] as (X, Y, POINT3D_ID)\n")
        for i in range(N_KARE):
            qx_, qy_, qz_, qw_ = Rotation.from_matrix(E_ba[i, :, :3]).as_quat()      # SciPy: xyzw
            tx, ty, tz = E_ba[i, :, 3]
            fh.write(f"{i + 1} {qw_:.12f} {qx_:.12f} {qy_:.12f} {qz_:.12f} {tx:.12f} {ty:.12f} {tz:.12f} "
                     f"{i + 1} {sec_t[i]:.6f}.png\n")
            fh.write(" ".join(f"{a:.9f} {b:.9f} {c}" for a, b, c in satir2[i]) + "\n")
    beklenen = np.hypot(cozum.fun.reshape(-1, 2)[:, 0] * ox, cozum.fun.reshape(-1, 2)[:, 1] * oy)
    with open(cdir / "points3D.txt", "w") as fh:
        fh.write("# POINT3D_ID X Y Z R G B ERROR TRACK[] as (IMAGE_ID, POINT2D_IDX)\n")
        renk = (images[0].permute(1, 2, 0).numpy() * 255).astype(int)
        for j in range(len(iyi)):
            r_, g_, b_ = renk[vi[iyi[j]], ui[iyi[j]]]
            hata = beklenen[gj == j].mean()
            fh.write(f"{j + 1} {X_ba[j, 0]:.12f} {X_ba[j, 1]:.12f} {X_ba[j, 2]:.12f} {r_} {g_} {b_} {hata:.6f} "
                     + " ".join(f"{a} {b}" for a, b in iz_el[j]) + "\n")
    # geri oku ve denetle
    kam_oku = {int(s.split()[0]): np.array(s.split()[4:], float)
               for s in open(cdir / "cameras.txt") if not s.startswith("#")}
    sat = [s for s in open(cdir / "images.txt") if not s.startswith("#")]
    nok_oku = {int(s.split()[0]): np.array(s.split()[1:4], float)
               for s in open(cdir / "points3D.txt") if not s.startswith("#")}
    e_oku, n_oku, r_fark = [], [], 0.0
    for k in range(0, len(sat), 2):
        a = sat[k].split()
        iid, qv, tv = int(a[0]), np.array(a[1:5], float), np.array(a[5:8], float)
        Rr = Rotation.from_quat([qv[1], qv[2], qv[3], qv[0]]).as_matrix()
        r_fark = max(r_fark, np.abs(Rr - E_ba[iid - 1, :, :3]).max())
        fx_, fy_, cx_, cy_ = kam_oku[int(a[8])]
        b = sat[k + 1].split()
        for m in range(0, len(b), 3):
            X = nok_oku[int(b[m + 2])]
            xc = Rr @ X + tv
            e_oku.append(np.hypot(fx_ * xc[0] / xc[2] + cx_ - float(b[m]), fy_ * xc[1] / xc[2] + cy_ - float(b[m + 1])))
            n_oku.append(int(b[m + 2]))
    e_oku, n_oku = np.array(e_oku), np.array(n_oku)
    nokta_ort = np.bincount(n_oku, e_oku)[1:] / np.bincount(n_oku)[1:]
    print(f"yazıldı: {cdir.relative_to(KOK)} (cameras.txt {N_KARE}, images.txt {N_KARE}, points3D.txt {len(iyi)})")
    print(f"geri okuma: dörtlüden R farkı en çok {r_fark:.2e}; 640x480'de gözlem başına ortalama yeniden "
          f"izdüşüm {e_oku.mean():.6f} piksel; BA artığından beklenen {beklenen.mean():.6f}; fark "
          f"{abs(e_oku.mean() - beklenen.mean()):.2e} (eşik 1e-6)")
    print(f"nokta başına ortalamaların ortalaması (COLMAP'in tanımı): {nokta_ort.mean():.6f} piksel")
    kod_pc = ("import pycolmap,sys;r=pycolmap.Reconstruction();r.read_text(sys.argv[1]);"
              "r.update_point_3d_errors();"
              "print(f'pycolmap {pycolmap.__version__}: {r.num_reg_images()} kayıtlı görüntü, '"
              "f'{r.num_points3D()} nokta, gözlem {r.compute_num_observations()}, '"
              "f'ortalama yeniden izdüşüm {r.compute_mean_reprojection_error():.6f} piksel')")
    if CPU_PY.exists():
        pc = subprocess.run([str(CPU_PY), "-c", kod_pc, str(cdir)], capture_output=True, text=True,
                            encoding="utf-8")
        print((pc.stdout or pc.stderr).strip().splitlines()[-1])
    else:
        print("pycolmap ortamı yok; denetim atlandı")

    # ============================================================ 10. Ölçeklenme
    print("\n== 10. Görüntü sayısıyla süre ve bellek (yalnız gövde, bf16) ==")
    del fmap, izl, pe_list, dep, dconf, pts, pconf
    model.aggregator.to(cihaz)                                 # gövde geri GPU'ya
    torch.cuda.empty_cache()
    img32 = load_and_preprocess_images(yollar32).to(cihaz)[None]
    olcek_tab = []
    for N in N_OLCEK:
        torch.cuda.empty_cache()
        t_n, m_n = gpu_olc(lambda: govde(img32[:, :N]))
        olcek_tab.append((N, t_n, m_n))
        print(f"   N = {N:2d}: {t_n:.3f} s, {t_n / N * 1e3:6.1f} ms/kare, tepe bellek {m_n:.2f} GB "
              f"(ağırlık dahil); belirteç N K = {N * K_bel}")
        if m_n > BELLEK_SINIR_GB - 0.5:
            print(f"   tepe bellek {BELLEK_SINIR_GB - 0.5:.1f} GB'ı aştı; daha büyük N denenmedi")
            break
    ot = np.array(olcek_tab)
    a2, a1, a0 = np.polyfit(ot[:, 0], ot[:, 1], 2)
    b1, b0 = np.polyfit(ot[:, 0], ot[:, 2], 1)
    print(f"süre uydurma t(N) = {a2:.2e} N^2 + {a1:.2e} N + {a0:.2e} s; bellek m(N) = {b1:.4f} N + {b0:.3f} GB")
    print(f"makale Tablo 9 (H100, 336x518, gövde): N = 20 -> 0.31 s, 5.58 GB; N = 1 -> 0.04 s, 1.88 GB")

    # ============================================================ 11. Şekiller
    print("\n== 11. Şekiller ==")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
    for ad, (Cc, ate), renk_, isaret in zip(sonuc7, sonuc7.values(), ("tab:blue", "tab:orange", "tab:green"),
                                             ("o", "s", "^")):
        s, R, t = umeyama(Cc, G_C)
        Ch = s * Cc @ R.T + t
        for k_, (a_, b_) in enumerate(((0, 1), (0, 2))):
            ax[k_].plot(Ch[:, a_], Ch[:, b_], marker=isaret, ms=4, lw=1, color=renk_,
                        label=f"{ad}: ATE {100 * ate:.2f} cm")
    for k_, (a_, b_) in enumerate(((0, 1), (0, 2))):
        ax[k_].plot(G_C[:, a_], G_C[:, b_], "k--", lw=1.5, label="yer gerçeği")
        ax[k_].set_xlabel("xyz"[a_] + " (m)")
        ax[k_].set_ylabel("xyz"[b_] + " (m)")
        ax[k_].set_aspect("equal", adjustable="datalim")
        ax[k_].grid(alpha=0.3)
    ax[0].set_title("Üstten (x-y), Sim(3) hizalı")
    ax[1].set_title("Yandan (x-z)")
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(CIKTI / "0032_yorunge.png", dpi=110)
    plt.close(fig)

    fig, ax = plt.subplots(1, 4, figsize=(14, 3.2))
    ax[0].imshow(images[0].permute(1, 2, 0).numpy())
    ax[0].set_title("kare 1 (518x392)")
    im1 = ax[1].imshow(D[0], cmap="viridis")
    ax[1].set_title("derinlik (birim: normalleştirilmiş)")
    fig.colorbar(im1, ax=ax[1], fraction=0.046)
    im2 = ax[2].imshow(np.log(Dc[0]), cmap="magma")
    ax[2].set_title("ln(derinlik güveni)")
    fig.colorbar(im2, ax=ax[2], fraction=0.046)
    im3 = ax[3].imshow(np.linalg.norm(P_bas[N_KARE - 1] - P_dk[N_KARE - 1], axis=-1), cmap="inferno", vmax=0.1)
    ax[3].set_title(f"kare {N_KARE}: |P_baş - P_der+kam|")
    fig.colorbar(im3, ax=ax[3], fraction=0.046)
    for a_ in ax:
        a_.axis("off")
    fig.tight_layout()
    fig.savefig(CIKTI / "0032_derinlik.png", dpi=110)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].imshow(images[0].permute(1, 2, 0).numpy())
    ax[0].scatter(qp[iyi, 0], qp[iyi, 1], s=6, c="yellow")
    ax[0].set_title(f"kare 1: {len(iyi)} sorgu noktası")
    son = N_KARE - 1
    ax[1].imshow(images[son].permute(1, 2, 0).numpy())
    g = vis[son, iyi] > 0.2
    ax[1].scatter(iz[son, iyi[g], 0], iz[son, iyi[g], 1], s=6, c="yellow")
    for jj in iyi[g][::3]:
        ax[1].plot(iz[:, jj, 0], iz[:, jj, 1], lw=0.6, color="cyan", alpha=0.7)
    ax[1].set_title(f"kare {N_KARE}: izler (görünür {g.sum()})")
    for a_ in ax:
        a_.axis("off")
    fig.tight_layout()
    fig.savefig(CIKTI / "0032_izler.png", dpi=110)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    tab9 = np.array([[1, 0.04, 1.88], [2, 0.05, 2.07], [4, 0.07, 2.45], [8, 0.11, 3.23], [10, 0.14, 3.63],
                     [20, 0.31, 5.58], [50, 1.04, 11.41]])
    ax[0].plot(ot[:, 0], ot[:, 1], "o-", label="bu makine (RTX 5070 Ti, 518x392, bf16)")
    ax[0].plot(tab9[:, 0], tab9[:, 1], "s--", label="makale Tablo 9 (H100, 336x518)")
    ax[0].set_xlabel("kare sayısı N")
    ax[0].set_ylabel("gövde süresi (s)")
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3)
    ax[1].plot(ot[:, 0], ot[:, 2], "o-", label="bu makine")
    ax[1].plot(tab9[:, 0], tab9[:, 2], "s--", label="makale Tablo 9")
    ax[1].axhline(BELLEK_SINIR_GB, color="r", lw=0.8, ls=":")
    ax[1].set_xlabel("kare sayısı N")
    ax[1].set_ylabel("tepe GPU belleği (GB)")
    ax[1].legend(fontsize=8)
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(CIKTI / "0032_olcekleme.png", dpi=110)
    plt.close(fig)
    print("şekiller: 0032_yorunge.png, 0032_derinlik.png, 0032_izler.png, 0032_olcekleme.png")
    print(f"GPU tepe bellek (bütün ölçümlerin en büyüğü): {TEPE[0]:.2f} GB")
    print(f"toplam süre {time.perf_counter() - t_bas:.1f} s")


if __name__ == "__main__":
    main()
```

**Çıktı** (son çalıştırma, birebir):

```
Python 3.12.10, torch 2.15.0+cu132, NumPy 2.5.4, SciPy 1.18.1, OpenCV 5.1.0
GPU: NVIDIA GeForce RTX 5070 Ti

== 1. Elle örnekler ==
(a) 392x518 görüntü, yama 14: 28x37 = 1036 yama, +1 kamera +4 kayıt = K = 1041 belirteç/kare
    N =   3: çift sayısı N(N-1)/2 =     3; çerçeve dikkati puan sayısı N K^2 = 3.2510e+06; küresel (N K)^2 = 9.7531e+06; oran 3
    N =  20: çift sayısı N(N-1)/2 =   190; çerçeve dikkati puan sayısı N K^2 = 2.1674e+07; küresel (N K)^2 = 4.3347e+08; oran 20
    N = 100: çift sayısı N(N-1)/2 =  4950; çerçeve dikkati puan sayısı N K^2 = 1.0837e+08; küresel (N K)^2 = 1.0837e+10; oran 100
    küçük örnek N = 3, K = 4: çerçeve 3*4^2 = 48, küresel (3*4)^2 = 144
    N = 20, C = 1024: blok başına doğrusal kısım 24 N K C^2 = 5.240e+11 FLOP; çerçeve dikkati 4 N K^2 C = 8.878e+10; küresel dikkat 4 (N K)^2 C = 1.776e+12
    24 katman çifti toplamı 6.989e+13 FLOP; küresel dikkat doğrusal kısmı N K > 6 C = 6144 belirteçte geçer, yani N > 5.90 kare
(b) q = (0, 0.087156, 0, 0.996195) (xyzw, y ekseni etrafında 10 derece)
    tan(0.43) = 0.458621, fy = 196 / tan(0.43) = 427.3681; tan(0.53) = 0.585917, fx = 259 / tan(0.53) = 442.0421
    vggt K: fx 442.0421, fy 427.3681, cx 259.0, cy 196.0
    vggt R =
[[ 0.984808  0.        0.173648]
 [ 0.        1.        0.      ]
 [-0.173648  0.        0.984808]]
    |R - R_elle| en çok 0.00e+00; |K fark| en çok 8.48e-06 (float32 iç hesap)
    kamera merkezi C = -R^T t = [-0.063751  0.05     -0.214326]
(c) piksel (u, v) = (300, 150), d = 2.0: x_kam = d K^-1 [u v 1] = [ 0.185503 -0.215271  2.      ]
    X = R^T (x_kam - t) = [-0.228363 -0.165271  1.787501]; vggt unproject [-0.228363 -0.165271  1.787501]; fark 7.16e-09
(d) ilk kamera çerçevesinde noktalar:
[[ 1.  0.  3.]
 [-1.  1.  4.]
 [ 0. -1.  2.]]
    uzaklıklar [3.162278 4.242641 2.236068]; ortalama ölçek 3.213662
    normalleştirilmiş noktalar:
[[ 0.311171  0.        0.933514]
 [-0.311171  0.311171  1.244686]
 [ 0.       -0.311171  0.622343]]
    kamera 2: R = I, t' = [-0.311171  0.        0.      ]
    sahneye Sim(3) (s = 2.5) uygulanınca: ölçek 8.034155 (= 2.5 x 3.213662); normalleştirilmiş nokta farkı 1.11e-16, kamera farkı 2.22e-16 (eşik 1e-12)
(e) e = 0.01: c* = max(alpha/e, 1) = 20.0000, l* = -0.399146; ızgara c = 19.9994, l = -0.399146
(e) e = 0.10: c* = max(alpha/e, 1) =  2.0000, l* = +0.061371; ızgara c =  2.0000, l = +0.061371
(e) e = 0.50: c* = max(alpha/e, 1) =  1.0000, l* = +0.500000; ızgara c =  1.0000, l = +0.500002
    çok görevli kayıp L = L_kam + L_der + L_nok + 0.05 L_iz; örnek (0.30, 0.12, 0.20, 4.0): 0.82

== 2. Veri: TUM fr1_xyz, 20 kare ==
Ders 25 COLMAP modeli: 197 kayıtlı kare (.denetim\0025_ara\colmap\sparse\0)
seçilen zamanlar: ilk 1305031102.175, son 1305031128.747, süre 26.57 s, ortalama aralık 1.40 s
yer gerçeği eşleşmesi 20/20; en büyük zaman farkı 4.68 ms
yer gerçeği: 20 kare arası yol 5.963 m; merkezlerin kapsadığı kutu [0.368 0.656 0.387] m
ön işleme: 640x480 -> 518x392 (genişlik 518, yükseklik 14'ün katı); tensör (20, 3, 392, 518)

== 3. Model ==
ağırlık: facebook/VGGT-1B model.safetensors (5.03 GB); model kartı license: cc-by-nc-4.0
yükleme: <All keys matched successfully>; parametre 1.257 milyar
   aggregator  :    909.1 milyon
   camera_head :    216.2 milyon
   depth_head  :     32.7 milyon
   point_head  :     32.7 milyon
   track_head  :     65.9 milyon
gövde: 24 çerçeve + 24 küresel blok; boyut 1024; kamera belirteci (1, 2, 1, 1024), kayıt belirteci (1, 2, 4, 1024) (2 = ilk kare / öteki kareler); DPT'ye giden katmanlar [4, 11, 17, 23]
GPU'da model belleği 2.99 GB

== 4. İleri geçiş: 20 kare ==
gövde: 1.551 s, tepe bellek 3.84 GB; başlıklar (kamera + derinlik + nokta): 0.667 s, tepe 4.62 GB
ara belirteç listesi: 24 girdi, dolu olanlar [4, 11, 17, 23]; her biri (1, 20, 1041, 2048) (çerçeve ve küresel çıktı yan yana: 2 x 1024)
pose_enc: 4 yineleme, son (1, 20, 9); derinlik (1, 20, 392, 518, 1), güven (1, 20, 392, 518); nokta (1, 20, 392, 518, 3)
dörtlü normu: en küçük 0.9993, en büyük 0.9999 (quat_to_mat normalleştirir)
derinlik güveni: en küçük 1.000 (> 1, çünkü 1 + exp), medyan 3.08, en büyük 6.8
eşdeğişkenlik: sıra [0, 3, 11, 4, 15, 1, 13, 5]...; geri sıralanınca dönme farkı en çok 0.080 derece, merkez farkı en çok 0.0094 (yörünge yarıçapına göre), derinlik göreli farkı medyan 0.0008
ilk kare değişince: eski kare 1'in yeni dönmesi 11.365 derece, yeni başvuru (eski kare 20) |R - I| = 2.64e-04; merkezler başka çerçevede: hizalamasız en büyük fark 1.542

== 5. Çıktı denetimi: ilk kamera, iç parametre, ölçek ==
ilk kamera: |R_1 - I| en çok 1.33e-04, |t_1| 3.25e-04 (eşik 1e-2)
yeniden boyutlama: sx = 518/640 = 0.809375, sy = 392/480 = 0.816667
gerçek (TUM, ölçekli): fx 418.69, fy 421.81, cx 257.87, cy 208.50
VGGT: fx ortalama 428.22 (std 4.96), fy ortalama 428.81 (std 4.86); cx = 259.0, cy = 196.0 (sabit, merkez)
odak göreli hatası %1.97 (eşik %10); asal nokta varsayım hatası (+1.13, -12.50) piksel
ölçek: nokta başlığında ortalama ||P|| = 1.1026; derinlik + kamerada 1.1013 (eğitimde yer gerçeği 1'e normalleştirilir)
kare 1'de (kamera = dünya) iki yolun göreli farkı: medyan 0.0068, %90 0.0287

== 6. Fazla tahmin: derinlik + kamera ile nokta başlığı ==
yer gerçeği bulutu: TUM derinliği (eşleşme 20/20), 4 pikselde bir, 100000 nokta; hizalama: yörüngeden Sim(3), s = 1.2840
   nokta başlığı     : doğruluk (Acc) 4.16 cm, tamlık (Comp) 7.25 cm, genel 5.71 cm; Acc medyanı 1.17 cm
   derinlik + kamera : doğruluk (Acc) 4.39 cm, tamlık (Comp) 6.87 cm, genel 5.63 cm; Acc medyanı 1.31 cm
derinlik + kamera daha iyi mi (genel): True (5.63 < 5.71 cm)

== 7. Yörünge ve ATE ==
VGGT -> yer gerçeği: ATE RMSE 1.23 cm, en büyük 2.28 cm, ölçek s = 1.2840 m/birim (eşik ATE < 5 cm)
   kamera başlığı yineleme 1: ATE 1.26 cm
   kamera başlığı yineleme 2: ATE 1.23 cm
   kamera başlığı yineleme 3: ATE 1.23 cm
   kamera başlığı yineleme 4: ATE 1.23 cm
COLMAP (Ders 25, aynı 20 kare) -> yer gerçeği: ATE RMSE 0.55 cm
VGGT -> COLMAP: ATE RMSE 0.2463 COLMAP birimi (COLMAP yolu 130.125 birim); ölçek 28.097

== 8. İz başlığı ve demet ayarı ==
iz öznitelikleri T_i: (1, 20, 128, 196, 259) (B, S, C, H/2, W/2); sorgu 352 nokta (24 piksel ızgara, kare 1); süre 1.043 s, tepe bellek 5.35 GB; 4 yineleme
kare 1'de iz = sorgu mu: en büyük sapma 0.000 piksel
gözlem: görünürlük > 0.2, önde, ilk yeniden izdüşüm < 8 piksel; 349 nokta (>= 3 gözlem), 3845 gözlem; nokta başına ortalama 11.0 kare
demet ayarı: parametre 1161 (19 kamera x 6 + 349 nokta x 3), artık 7690; Jacobian dolu oranı 0.00728
   200 değerlendirme, 2.93 s, durum 0
   yeniden izdüşüm hatası (piksel, 518x392): önce ortalama 1.446, medyan 1.189; sonra ortalama 0.525, medyan 0.400
ATE: VGGT 1.23 cm -> VGGT + demet ayarı 1.26 cm (azaldı mı: False)

== 9. COLMAP metin biçimi ==
yazıldı: .denetim\0032_ara\colmap_txt (cameras.txt 20, images.txt 20, points3D.txt 349)
geri okuma: dörtlüden R farkı en çok 1.66e-08; 640x480'de gözlem başına ortalama yeniden izdüşüm 0.645449 piksel; BA artığından beklenen 0.645449; fark 3.21e-08 (eşik 1e-6)
nokta başına ortalamaların ortalaması (COLMAP'in tanımı): 0.791250 piksel
pycolmap 4.2.1: 20 kayıtlı görüntü, 349 nokta, gözlem 3845, ortalama yeniden izdüşüm 0.791250 piksel

== 10. Görüntü sayısıyla süre ve bellek (yalnız gövde, bf16) ==
   N =  1: 0.164 s,  164.0 ms/kare, tepe bellek 3.15 GB (ağırlık dahil); belirteç N K = 1041
   N =  2: 0.195 s,   97.4 ms/kare, tepe bellek 3.19 GB (ağırlık dahil); belirteç N K = 2082
   N =  4: 0.291 s,   72.8 ms/kare, tepe bellek 3.27 GB (ağırlık dahil); belirteç N K = 4164
   N =  8: 0.538 s,   67.2 ms/kare, tepe bellek 3.44 GB (ağırlık dahil); belirteç N K = 8328
   N = 16: 1.147 s,   71.7 ms/kare, tepe bellek 3.75 GB (ağırlık dahil); belirteç N K = 16656
   N = 20: 1.531 s,   76.5 ms/kare, tepe bellek 3.91 GB (ağırlık dahil); belirteç N K = 20820
   N = 24: 1.972 s,   82.1 ms/kare, tepe bellek 4.08 GB (ağırlık dahil); belirteç N K = 24984
   N = 32: 2.941 s,   91.9 ms/kare, tepe bellek 4.40 GB (ağırlık dahil); belirteç N K = 33312
süre uydurma t(N) = 1.46e-03 N^2 + 4.19e-02 N + 1.09e-01 s; bellek m(N) = 0.0402 N + 3.112 GB
makale Tablo 9 (H100, 336x518, gövde): N = 20 -> 0.31 s, 5.58 GB; N = 1 -> 0.04 s, 1.88 GB

== 11. Şekiller ==
şekiller: 0032_yorunge.png, 0032_derinlik.png, 0032_izler.png, 0032_olcekleme.png
GPU tepe bellek (bütün ölçümlerin en büyüğü): 5.35 GB
toplam süre 97.8 s
```

**Çıktının yorumu.**

- **Elle örnek (1. bölüm).** Her sayı "Elle örnek" bölümüyle aynıdır: *K* = 1041; 20 karede 190 çift; çerçeve puanı 2,1674×10⁷, küresel 4,3347×10⁸, oran 20. FLOP: doğrusal 5,240×10¹¹, çerçeve dikkati 8,878×10¹⁰, küresel dikkat 1,776×10¹²; toplam 6,989×10¹³; eşik *N* > 5,90. Resmî `pose_encoding_to_extri_intri` elle hesapla aynı *R* ve *K* değerini verir (*f*ₓ = 442,0421, `f_y = 427,3681`); `unproject_depth_map_to_point_map` Adım 3'teki *X*'i 10⁻⁸ içinde verir. Normalleştirmede ölçek 3,213662; sahneye *s* = 2,5 uygulanınca 8,034155 olur ve normalleştirilmiş nokta ile kamera farkı 10⁻¹⁶ düzeyindedir. Güven: *e* = 0,01 için *c*\* = 20, ℓ\* = −0,399146; ızgara aramasıyla aynı.
- **Veri ve model (2-3. bölüm).** Ders 4.5'in 197 kayıtlı karesinden eşit aralıkla 20 kare: 26,57 s, ortalama aralık 1,40 s; yer gerçeği eşleşmesi 20/20 (en çok 4,68 ms fark); 20 kare arası yol 5,963 m. Ön işleme 640×480'i 518×392'ye getirir. Model 1,257 milyar parametredir: gövde 909,1, kamera başlığı 216,2, derinlik 32,7, nokta 32,7, iz 65,9 milyon. Ağırlık tam eşleşti (`strict=True`); GPU'da 2,99 GB (gövde bf16, başlıklar fp32).
- **İleri geçiş (4. bölüm).** Gövde 1,551 s (tepe 3,84 GB); kamera + derinlik + nokta başlıkları 0,667 s (tepe 4,62 GB; DPT başlıkları 2 karelik parçalarla çalışır). Ara listede 4 dolu girdi var (4, 11, 17, 23), her biri (1, 20, 1041, 2048). Dörtlü normu 0,9993-0,9999: kodlayıcı birim dörtlü vermez, çözme adımı normalleştirir. Derinlik güveni en az 1,000 (1 + *e*ᶻ > 1), medyan 3,08. *Eşdeğişkenlik:* kare 2…20 karıştırılıp geri sıralanınca dönme farkı en çok 0,080°, merkez farkı yörünge yarıçapının %0,94'ü, derinlik göreli farkı medyan 0,0008. Fark sıfır değildir: bf16 yuvarlaması ve karışık sıradaki toplama sırası. İlk kare değişince kare 1'in dönmesi 11,365° kayar; yeni başvuru (eski kare 20) |*R* − *I*| = 2,6×10⁻⁴; merkezler başka çerçevede olduğundan hizalamasız fark 1,54 birimdir. İspatın iki yönü de sayıyla görünür.
- **Çıktı denetimi (5. bölüm).** İlk kamera *R*₁ ≈ *I* (1,3×10⁻⁴), |*t*₁| = 3,3×10⁻⁴: kimlik tam sıfır değil, ağ onu öğrenmiştir. Odak: VGGT *f*ₓ 428,22, `f_y` 428,81 (kare başına std 4,9); TUM ölçekli 418,69 ve 421,81; ortalama göreli hata %1,97. Asal nokta varsayım hatası (+1,13; −12,50) piksel: dikey fark odak hatasından çok daha büyüktür (Hata 2). Nokta başlığında ortalama ‖*P*‖ = 1,1026, derinlik + kamerada 1,1013: birim "ortalama uzaklık ≈ 1" civarındadır, tam 1 değildir, çünkü ağ tahminini normalleştirmez. Kare 1'de iki yolun göreli farkı medyan 0,0068, %90'ı 0,0287.
- **Fazla tahmin (6. bölüm).** Yer gerçeği bulutu TUM derinliğinden (100 000 nokta); hizalama yörüngeden *s* = 1,2840 m/birim. Nokta başlığı: Acc 4,16 cm, Comp 7,25 cm, genel 5,71 cm. Derinlik + kamera: Acc 4,39 cm, Comp 6,87 cm, genel 5,63 cm. Genelde derinlik + kamera önde, ama fark 0,08 cm'dir ve doğrulukta (Acc) nokta başlığı daha iyidir. Makalenin yönü (ETH3D 0,709 → 0,677) burada zayıf biçimde doğrulanır; tek sahne ve 20 kare bir kanıt değildir (Hata 7).
- **Yörünge (7. bölüm).** VGGT ATE RMSE 1,23 cm (en büyük 2,28 cm), ölçek 1,284 m/birim. Kamera başlığı yinelemeleri: 1,26; 1,23; 1,23; 1,23 cm: ilk düzeltmeden sonra kazanç kalmaz. Aynı 20 karede Ders 4.5'in COLMAP'i 0,55 cm: bu sahnede ve bu kare sayısında COLMAP, VGGT'den 2,2 kat daha doğrudur. VGGT ile COLMAP arası ölçek 28,10 COLMAP birimi/VGGT birimidir; iki yöntemin birimi ayrıdır (Hata 1). VGGT'nin üstünlüğü bu ölçüde doğrulukta değil, hızda ve kalibrasyonsuzlukta aranır.
- **İz ve demet ayarı (8. bölüm).** İz öznitelikleri (1, 20, 128, 196, 259); 352 sorgu için gövde belleği CPU'ya alınarak iz başlığı 1,043 s ve 5,35 GB tepe verir (6 GB sınırının altında). Kare 1'de iz sorguyla birebir aynıdır. Süzmeden sonra 349 nokta, 3845 gözlem, nokta başına 11,0 kare. Demet ayarı 1161 parametre ve 7690 artıkla çalışır; Jacobian dolu oranı %0,73. Yeniden izdüşüm hatası ortalama 1,446 → 0,525 piksel, medyan 1,189 → 0,400. Ama ATE 1,23 → 1,26 cm: yeniden izdüşüm azaldı, yörünge iyileşmedi. Olası nedenler: iç parametre sabit, asal nokta merkez varsayımı 12,5 piksel yanlış, noktalar yalnız kare 1 derinliğinden başladı; bunlar ayrı deneyle ayrıştırılmadı. Çözücü durumu 0 verdi: 200 değerlendirme sınırına ulaştı, kesin yakınsama yok; amaç yine de belirgin düştü. Makalenin demet ayarı kazancı (AUC@30 85,3 → 93,5) bu tek ATE ölçüsüyle karşılaştırılamaz.
- **COLMAP biçimi (9. bölüm).** 20 kamera, 20 görüntü, 349 nokta yazıldı. Dörtlüden geri okunan *R* farkı 1,7×10⁻⁸: dosyaya 12 ondalık yazıldığı için. 640×480'de gözlem başına yeniden izdüşüm 0,645449 piksel; BA artığından beklenen aynı (fark 3,2×10⁻⁸). COLMAP'in nokta başına ortalamalarının ortalaması 0,791250 piksel; `pycolmap` aynı değeri okur (20 görüntü, 349 nokta, 3845 gözlem). İki "ortalama" farklı tanımdır: gözlem başına ve nokta başına.
- **Ölçeklenme (10. bölüm).** Gövde süresi 1 kare 0,164 s, 20 kare 1,531 s, 32 kare 2,941 s. Kare başına süre N = 8'de en düşüktür (67 ms), sonra yükselir (N = 32: 92 ms): doğrusal kısım sabit, küresel dikkat büyür. Uydurma *t*(*N*) = 1,46×10⁻³*N*² + 4,19×10⁻²*N* + 0,109: N = 20'de karesel terim 0,58 s (%38), N = 32'de 1,50 s (%51). N = 1-2'deki süre başlatma yüküyle gürültülüdür; yorumlama. Bellek doğrusaldır: *m*(*N*) = 0,0402*N* + 3,112 GB (kare başına yaklaşık 41 MB; 3,1 GB gövde ağırlığıdır); 32 karede 4,40 GB. Makalenin H100'ü (FlashAttention 3, 336×518) 20 karede 0,31 s ve 5,58 GB verir; bu makinede süre 5 kat uzun, bellek daha az (bf16 ağırlık). Bütün ölçümlerin tepe belleği 5,35 GB (iz bölümü): 6 GB sınırının altında.

### Sık yapılan hatalar

**Hata 1: çıktıyı metre sanmak.** Belirti: nokta bulutu ya da yörünge ölçüsü gerçek sahneyle uyuşmaz; iki farklı kare kümesinin çıktısı farklı ölçektedir. Neden: VGGT'nin birimi "noktaların ilk kameraya ortalama uzaklığı ≈ 1"dir (6. bölüm); metrik değildir. Düzeltme: metre gerekiyorsa bilinen bir uzunluk, yer gerçeğiyle Sim(3) hizalaması ya da metrik bir yöntem (MASt3R) kullan. Bu derste VGGT'nin birimi 1,284 m'ye karşılık geldi; COLMAP birimi ise VGGT biriminin 1/28,10'udur. İki yöntemin ölçüsü doğrudan karşılaştırılamaz.

**Hata 2: asal noktayı ve en-boy oranını unutmak.** Belirti: odak doğru çıkar ama yeniden izdüşüm hatası bir yönde sistematik kayar; kırpılmış görüntüde poz bozulur. Neden: VGGT asal noktayı her zaman görüntü merkezi varsayar (VGGT §3.1). TUM kamerasında gerçek asal nokta 518×392'de (257,87; 208,50), varsayılan (259; 196): dikey fark 12,5 piksel. Ayrıca ön işleme 640×480'i 518×392'ye getirir; iki eksenin ölçeği farklıdır (0,809375 ve 0,816667). Düzeltme: karşılaştırmada iç parametreyi eksen başına ölçekle; asal noktası merkezden uzak kamerada demet ayarında asal noktayı da serbest bırak ya da görüntüyü asal nokta merkezde kalacak biçimde kırp.

**Hata 3: dörtlü sırasını karıştırmak.** Belirti: COLMAP'te kameralar saçma yönlere bakar; geri okunan dönme farklıdır. Neden: VGGT ve SciPy skaler-son (*x*, *y*, *z*, *w*), COLMAP skaler-ön (*w*, *x*, *y*, *z*) kullanır. Düzeltme: yazarken yeniden sırala; geri okuyup dönme matrisini karşılaştır (kodun 9. bölümü: fark 10⁻⁸ düzeyinde; dosyaya 12 ondalık yazıldığı için).

**Hata 4: dış parametrenin ötelemesini kamera konumu sanmak.** Belirti: yörünge çizimi tuhaf, ATE çok büyük. Neden: VGGT'nin [*R* | *t*]'si dünyadan kameraya dönüşümdür (OpenCV kuralı). *t* kameranın konumu değildir; konum *C* = −*R*ᵀ*t*'dir (5. bölüm). Düzeltme: yörüngeyi *C* ile çiz; ATE'yi merkezlerle hesapla.

**Hata 5: belleği fp32 ağırlıkla ve bütün karelerle zorlamak.** Belirti: CUDA bellek hatası. Neden: 1,26 milyar parametre fp32'de yaklaşık 4,7 GiB'tır; etkinleşmeler kare sayısıyla doğrusal büyür (VGGT Tablo 9: 200 karede 40 GB). Düzeltme: gövdeyi bf16'ya çevir (bu derste tepe 5,35 GB, 6 GB sınırının altında kaldı); başlıkları kare parçalarıyla çalıştır (`frames_chunk_size=2`); iz başlığında gövdeyi CPU'ya al (başlıklar kareler arası bilgi taşımaz); kare sayısını ya da çözünürlüğü düşür. Gövdeyi kare kare çalıştırmak ise yöntemi bozar: küresel dikkat bütün kareleri birlikte görmelidir.

**Hata 6: ilk kareyi rastgele seçmek.** Belirti: aynı sahnenin iki çalıştırması farklı çerçevede ve ölçekte çıkar; bulanık ilk karede bütün çıktı bozulur. Neden: ağ yalnız kare 2…N'nin sırasına eşdeğişkendir; kare 1 dünya çerçevesini ve ölçeği belirler (4. ve 6. bölüm). Düzeltme: ilk kare olarak keskin, sahneyi iyi gören bir kare seç; iki çalıştırmayı karşılaştırırken Sim(3) hizalaması yap. Kodun 4. bölümü ilk kare değişince çerçevenin değiştiğini gösterir.

**Hata 7: tek yolun her zaman en iyisi olduğunu varsaymak.** Belirti: nokta başlığı ile derinlik + kamera arasında seçimi "makale öyle dedi" diye yapmak. Neden: makale ETH3D'de derinlik + kameranın daha iyi olduğunu bulmuştur (VGGT Tablo 3); bu deneysel bir bulgudur, her veride garanti değildir. Düzeltme: kendi verinde ikisini ölç. Bu derste (TUM, 20 kare) derinlik + kamera genelde 5,63 cm ile 5,71 cm'e karşı önde, ama doğrulukta nokta başlığı daha iyidir (4,16 cm ve 4,39 cm); fark küçüktür.

**Hata 8: lisansı atlamak.** VGGT-1B ağırlıkları `cc-by-nc-4.0`'dır (model kartı): ticari olmayan kullanım. DUSt3R ve MASt3R ağırlıkları da ticari olmayan lisanslıdır. Ürüne koymadan önce lisansı oku.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** 20 görüntüyü DUSt3R ile tam çift çizgesinde işlemek kaç ileri geçiş ister? VGGT kaç?

a) 20 ve 20

b) 190 ve 1

c) 380 ve 1

d) 400 ve 20

**Soru 2.** Kare başına *K* belirteç ve *N* kare var. Küresel dikkatin puan matrisi, çerçeve dikkatininkinden kaç kat büyüktür?

a) *K*

b) *N*²

c) *N*

d) *NK*

**Soru 3.** VGGT'ye aynı 10 kare iki kez verilir. İkinci seferde 3. ve 7. karenin yeri değiştirilir; kare 1 yerinde kalır. Ne beklenir?

a) Kamera ve derinlik çıktıları da aynı biçimde yer değiştirir; değerler (sayısal yuvarlama dışında) aynı kalır

b) Dünya çerçevesi 3. kareye geçer

c) Bütün çıktılar değişir, çünkü küresel dikkat sıraya duyarlıdır

d) Yalnız derinlikler değişir, kameralar aynı kalır

**Soru 4.** Güven ağırlıklı kayıp ℓ(*c*) = *c* *e* − *α* ln *c*, *α* = 0,2, *c* > 1. Bir pikselde hata sürekli *e* = 0,05 ise kaybı en küçük yapan güven nedir?

a) 1

b) 0,25

c) 0,05

d) 4

**Soru 5.** VGGT bir kamera için *q* = (*x*, *y*, *z*, *w*) = (0; 0; 0,6; 0,8), *t* = (1, 2, 3) verdi. COLMAP `images.txt` satırında `QW QX QY QZ TX TY TZ` ne yazılır?

a) `0 0 0.6 0.8 1 2 3`

b) `0.8 0 0 0.6` ve −*R*ᵀ*t*

c) `0.8 0 0 0.6 1 2 3`

d) `0.6 0 0 0.8 -1 -2 -3`

### Kendin yap

1. **Makalenin çözünürlüğünde maliyet.** VGGT Tablo 9'un çözünürlüğü 336×518. Kare başına *K* kaçtır? *N* = 100'de küresel puan matrisi kaç elemanlıdır? Küresel dikkat terimi doğrusal terimi hangi *N*'de geçer (*C* = 1024)? Tablo 9'da 50'den 100 kareye süre neden 2 kattan fazla artar? **Cevap:**  336/14 = 24, 518/14 = 37; *K*′ = 888, *K* = 893. *N* = 100: *NK* = 89 300; (*NK*)² = 7,974×10⁹. Eşik *NK* > 6*C* = 6144 ⇒ *N* > 6144/893 = 6,88. Tablo 9: 50 kare 1,04 s, 100 kare 3,12 s; oran 3,0. Doğrusal terim 2 kat, karesel terim 4 kat büyür; *N* = 50'de karesel terim zaten baskındır (4. bölüm). Oran 2 ile 4 arasında kalır.
2. **Normalleştirme elle.** Kamera 1: *R*₁ = *I*, *t*₁ = 0. Kamera 2: *R*₂ = *I*, *t*₂ = (−1, 0, 0). İlk kamerada iki nokta: (2, 0, 2) ve (0, 2, 2). Normalleştirilmiş noktaları ve *t*₂′'yü bul. Sahne 3 kat büyütülürse (*s* = 3, *Q* = *I*, *b* = 0) aynı sonucu bulduğunu adım adım göster. **Cevap:**  Uzaklıklar √8 = 2,828427 ikisi de; *d̄* = 2,828427. Noktalar (0,707107; 0; 0,707107) ve (0; 0,707107; 0,707107). *t*₂′ = *t*₂ − *R*₂*R*₁ᵀ*t*₁ = (−1, 0, 0); bölünce (−0,353553; 0; 0). *s* = 3: 6. bölümün 1. adımı *t*ᵢ° = 3*t*ᵢ: *t*₂° = (−3, 0, 0); noktalar (6, 0, 6), (0, 6, 6); *d̄*° = 8,485281 = 3·2,828427. Bölünce aynı noktalar ve *t*₂′ = (−3, 0, 0)/8,485281 = (−0,353553; 0; 0). Kodun `normallestir` işlevine bu sayıları ver ve doğrula.
3. **Kare sayısı ve doğruluk.** Koddaki `N_KARE`'yi 10 ve 32 yap (32 karede bellek bu makinede sınıra yakındır; kodun 10. bölümünün tepe belleğine bak). Her durumda VGGT ATE'sini, kamera başlığının dört yinelemesinin ATE'sini ve demet ayarından sonraki ATE'yi yaz. Kare sayısı arttıkça ATE nasıl değişir? Neden? **Cevap:**  Yöntem: yalnız `N_KARE` değişir; kareler aynı 197 karelik listeden eşit aralıkla seçilir, yer gerçeği ve COLMAP aynı karelerle eşlenir. Beklenti: daha çok kare, küresel dikkatte daha çok çok-görüntülü kısıt demektir; makale çok görüntülü eğitimin üçgenlemeyi "doğal" öğrettiğini söyler (VGGT §4.2). Ama kareler sıklaşınca bakış açısı farkı küçülür ve kare başına iş artar. Sonuç veriye bağlıdır; tek bir çalıştırma eğilim için yetmez, birkaç seçimle tekrarla. Demet ayarı her durumda yeniden izdüşüm hatasını düşürmelidir; ATE'yi düşürmesi garanti değildir (iç parametre sabit, iz yalnız kare 1'den).

**Yazı fikri.** Başlık: "Tek geçişte 3B: COLMAP'ten VGGT'ye aynı videoda". Üç şekil: (1) dönüşümlü dikkatin puan matrisi (Şekil 2), (2) aynı 20 karede COLMAP, VGGT ve VGGT + demet ayarı yörüngeleri (kodun yörünge grafiği), (3) kare sayısına göre süre ve bellek (kodun ölçekleme grafiği).

## Cevaplar

### Konu 1: RAFT: öğrenilmiş optik akış

#### Önce hatırla

**Soru 1.** (1) Parlaklık sabitliği: *I*₁(*x*, *y*) = *I*₂(*x* + *u*, *y* + *v*). (2) Küçük hareket: *I*₂(*x* + *u*, *y* + *v*) birinci mertebe Taylor açılımıyla `I_2 (x, y) + I_x u + I_y v` diye yazılır. Taylor açılımı yalnız görüntü *u*, *v* boyunca doğrusal kaldığı sürece geçerlidir. Doku birkaç piksellik dalga boyundaysa, 10 piksellik harekette doğrusal yaklaşım tamamen yanlıştır. Piramit (kabadan inceye) bu sorunu kısmen çözer. Bu ders aynı soruya başka bir cevap verir: her pikseli öteki görüntünün *bütün* pikselleriyle karşılaştır.

**Soru 2.** Düzeltilmiş çiftte her sol piksel (*x*, *y*) ve her aday disparite *d* ∈ {0, …, *d*ₘₐₓ} için bir eşleşme maliyeti *C*(*x*, *y*, *d*) hesaplanır. Boyut *H*×*W*×(*d*ₘₐₓ + 1): üç boyutlu. Eş, aynı satırdadır (epipolar kısıt). Optik akışta böyle bir kısıt yoktur: eş iki boyutta her yerde olabilir. Hacim dört boyutlu olur: *H*×*W*×*H*×*W*. RAFT bu hacmi açıkça kurar.

**Soru 3.** Her düzeyde çözünürlük yarıya iner: ince düzeydeki *x*, kaba düzeyde *x*/2 olur. Düzey *k*'da 1 piksel, düzey 1'de 2ᵏ⁻¹ pikseldir. RAFT'ın korelasyon piramidi aynı ilişkiyi kullanır: düzey *k*'da sabit yarıçaplı bir pencere, ince ölçekte 2ᵏ⁻¹ kat geniş bir alanı görür.

#### Kendini sına

**Soru 1: c)** Doğru: *N* = 4800, *N*² = 2,304×10⁷ sayı, × 4 bayt = 92,2 MB. Bellek *N*² ile büyür; 4 düzeyli piramit yaklaşık 1,33 katıdır.

**Soru 2: a)** Doğru: RAFT §3.2. Akış hep 1/8 çözünürlükte tutulur; yalnız aranan taraf (I2) kabalaşır. Kabadan inceye piramitte küçük nesne kaba düzeyde kaybolur.

**Soru 3: d)** Doğru: (6) *h*ₜ = (1 − *z*)*h*ₜ₋₁ + *zh̃*; *z* → 0 iken *h*ₜ → *h*ₜ₋₁. Adayın yalnız girdiden hesaplanması *r* → 0 durumudur.

**Soru 4: b)** Doğru: ağırlık *γ*ᵀ⁻ⁱ, *i* = 1 için *γ*¹¹. Son yineleme *γ*⁰ = 1 alır. Toplam ağırlık (1 − 0,8¹²)/0,2 = 4,66.

**Soru 5: c)** Doğru: epipolar kısıt (Ders 4.4) aramayı satıra indirir; Ders 4.4'ün maliyet hacmi biçimi. Bellek *N*²'den *Nw*'ye iner. RAFT Tablo 2: çarpıtma (warping), korelasyondan kötüdür.

### Konu 2: DUSt3R: kalibrasyonsuz nokta haritası

#### Önce hatırla

**Soru 1.** Attention(*Q*, *K*, *V*) = softmax(*QK*ᵀ/√(*d*ₖ)) *V*; softmax her satırda ayrı alınır. Satır *i*, sorgu *i*'nin bütün anahtarlara dağıttığı ağırlıklardır; toplamı 1'dir. Fark yalnız girdinin kaynağıdır: *Q*, *K*, *V* aynı kümeden gelirse öz-dikkat, *Q* bir kümeden ve *K*, *V* başka kümeden gelirse çapraz dikkattir. Ders 4.6'da kümeler iki görüntünün noktalarıydı. Bu derste kümeler iki görüntünün yamalarıdır (patch).

**Soru 2.** Girdi: iki görüntü arasında piksel eşleşmeleri ve iç parametre matrisi *K*. *K* bilinmezse hat çalışmaz: esas matris *E* = *K*ᵀ*FK* normalleştirilmiş koordinat ister. RANSAC ile *E* bulunur; dört (*R*, *t*) adayından iki kameranın önünde nokta veren seçilir (kiralite). Öteleme *t* yalnız yönüyle bilinir: |*t*| = 1 alınır, ölçek yoktur. Bu derste aynı hat TUM karelerinde DUSt3R ile karşılaştırılır.

**Soru 3.** PnP: 3B noktalar *X*ᵢ ve onların görüntüdeki izdüşümleri *x*ᵢ bilinir; *K* bilinir; kameranın *R*, *t*'si aranır. Bilinmeyen 6; her eşleşme 2 denklem verir; en az 3 eşleşme (P3P), adaylar arasında seçim için dördüncü nokta. Aykırı değere dayanıklı çözüm `cv2.solvePnPRansac`'tır. Bu derste 3B noktaları DUSt3R'ın nokta haritası verir; *K*'yi de aynı nokta haritasından kestiririz.

#### Kendini sına

**Soru 1: c)** Doğru: *g*′(*C*) = ℓ − *α*/*C* = 0 ⇒ *C* = *α*/ℓ = 4 ≥ 1. 0,25 kısıtı (*C* ≥ 1) çiğner; *C* = 1 yalnız ℓ ≥ *α* iken en iyidir. −*α* ln *C* terimi *C*'yi yukarı, *C*ℓ terimi aşağı çeker; denge sonludur.

**Soru 2: a)** Doğru: üst simge *n*, *m* "görüntü *n*, kamera *m*'nin çerçevesi" demektir (DUST3R (1)). Bu yüzden `X^(2,1)`'in *z*'si görüntü 2'nin derinliği değildir; görüntü 2'nin derinliği ters çağrının `X^(2,2)`'sinden okunur. Seçenek 3, ters çağrının `X^(1,2)`'sidir.

**Soru 3: d)** Doğru: *UV*ᵀ yansımadır (det = −1), *SO*(3)'te değildir. *SO*(3) içinde tr(*SZ*)'nin en büyüğü *s*₁ + *s*₂ − *s*₃'tür ve *Z* = diag(1, 1, −1)'de alınır (10. bölüm, 7. adım). En küçük tekil değerin yönü çevrilir; o yönün katkısı en azdır. −*UV*ᵀ'nin determinantı 3×3'te +1'dir ama iz −Σ *s*ᵢ'ye iner: en kötü dönme.

**Soru 4: b)** Doğru: kenar sayısı `C(10, 2) = 45`; her kenar iki sırayla, 2·45 = 90. Makalenin poz deneyi de 10 kare ve 45 çift kullanır (DUST3R §4.2). Görüntü sayısı ikiye katlanınca geçiş sayısı yaklaşık dörde katlanır.

**Soru 5: c)** Doğru: DUST3R (2)-(3). *X* = *λX̄* ise kayıp sıfırdır; ağ ölçeği öğrenmeye zorlanmaz. Kalibrasyonsuz iki görüntüden ölçek zaten bulunamaz (Ders 4.4). Metrik ölçek MASt3R'da ayrı bir eğitim seçimiyle gelir (Konu 3).

### Konu 3: MASt3R: eşlemeli nokta haritası ve SfM'e yerleşim

#### Önce hatırla

**Soru 1.** Her görüntü için bir nokta haritası (pointmap) ve bir güven haritası (confidence map). `X^(a,b) ∈ ℝ^(H×W×3)`: görüntü *a*'nın her pikseline, kamera *b*'nin koordinat çerçevesinde bir 3B nokta. `X^(1,1)`: birinci görüntünün noktaları kendi kamerasında. `X^(2,1)`: ikinci görüntünün noktaları *birinci* kameranın çerçevesinde. İki harita aynı çerçevede olduğu için iki görüntünün pikselleri 3B uzayda karşılaştırılabilir. Güven *C* her piksel için pozitif bir sayıdır; kayıp `Σ C ℓ_(regr) − α ln C` biçimindedir (DUST3R §3.2).

**Soru 2.** Bilinen homografi *H* ile birinci görüntüdeki eşleşme noktası *x*₁ ikinciye aktarılır: *x̃*₂ = *π*(*Hx*₁). Hata *e* = ‖*x̃*₂ − *x*₂‖. MMA@*ε*: bir çiftte *e* ≤ *ε* olan eşleşme oranı, sonra çiftlerin ortalaması; eşleşmesiz çift 0 sayılır. Köşe hatası: eşleşmelerden MAGSAC ile *Ĥ* kestirilir; görüntünün dört köşesi *H* ve *Ĥ* ile ayrı ayrı aktarılır; dört farkın ortalaması alınır. Ders 4.6'nın kümesi 53 çifttir: 48 sentetik (geometri, ışık, gece), graf1-graf3 ve 4 sabit kamera çifti.

**Soru 3.** ‖*a* − *b*‖² = ‖*a*‖² + ‖*b*‖² − 2*a*ᵀ*b* = 2 − 2*a*ᵀ*b*. Uzaklık iç çarpımın azalan doğrusal fonksiyonudur; en küçük uzaklık en büyük iç çarpımdır. Karşılıklı denetim: *j*, *i*'nin en yakını ve *i*, *j*'nin en yakını olmalıdır. Tek yönde iyi görünen ama öteki yönde başka bir noktayı tercih eden eşleşmeleri atar. Bu ders karşılıklı eşleşmelerin *hepsini* bulmanın maliyetini ve bunu hızlandıran algoritmayı inceler.

#### Kendini sına

**Soru 1: c)** Doğru: *z*(*aX*) = *a* *z*(*X*), *aX*/(*az*) = *X*/*z*. Kayıp ölçeği görmez. MASt3R metrik yer gerçeğinde *z*: = *ẑ* koyarak bunu kaldırır; kayıp ‖*X* − *X̂*‖/*ẑ* olur.

**Soru 2: b)** Doğru: `ℓ = −z_j + ln Σ e^(z_k)`, `∂ℓ/∂z_k = q_k − 1[k = j]`, *z* = *s*/*τ*. Zor negatif (büyük *q*ₖ) en çok itilir; küçük *τ* bu odağı keskinleştirir.

**Soru 3: d)** Doğru: her tohum bileşeninin tek döngüsüne varır; döngü iki düğümlüdür, yani karşılıklı çifttir. Aynı havzaya düşen tohumlar aynı çifti verir: `|M_k| ≤ k`. Tohum düşmeyen havzaların çiftleri bulunmaz.

**Soru 4: a)** Doğru: `Δ = fδ_(⊥)/Z = 414·0,01/1 = 4,1` px. Bu yüzden DUSt3R'ın 3B eşleşmeleri sağlam ama kabadır.

**Soru 5: c)** Doğru: `sparse_ga.py` iki aşamalıdır: `loss_3d` (poz ve ölçek) sonra `loss_2d` (odak, ana nokta, çapa derinliği de serbest). Artımlı kayıt ve RANSAC yoktur; kalibrasyon gerekmez.

### Konu 4: VGGT: tek geçişte çok görüntülü geometri

#### Önce hatırla

**Soru 1.** Ağ bir görüntü çifti (*I*₁, *I*₂) alır. İki nokta haritası `X^(1,1)` ve `X^(2,1)` verir; ikisi de *birinci görüntünün kamera çerçevesindedir*. Her pikselin bir güveni vardır. *N* görüntüde ağ yalnız çiftlere bakabilir. Bu yüzden bir çift çizgesi (pairwise graph) kurulur ve küresel hizalama (global alignment) yapılır: her çift *e* için bir katı poz *P*ₑ ve bir ölçek *σ*ₑ bulunur, bütün çift tahminleri ortak dünya nokta haritalarına *χ* oturtulur (DUST3R (5)). Bu, ağın dışında yinelemeli bir eniyilemedir.

**Soru 2.** Kameralar (*R*ᵢ, *t*ᵢ) ve noktalar *X*ⱼ birlikte, gözlenen piksel *u*ᵢⱼ ile izdüşüm *π*(*K*ᵢ(*R*ᵢ*X*ⱼ + *t*ᵢ)) arasındaki karesel farkların toplamını en küçükler (TRIGGS §2). Sahne bütünüyle döndürülür, ötelenir ya da ölçeklenirse izdüşümler değişmez: 7 serbestlik. Bu serbestlik bir kamerayı sabitleyerek (6) ve ölçeği bir koşulla (1) bağlanır. Bağlanmazsa normal denklemler tekil olur; sönümlü yöntem (Levenberg-Marquardt) yine adım atar ama çözüm o 7 yönde kayabilir.

**Soru 3.** Kestirilen kamera merkezleri *p*ₖ ile yer gerçeği merkezleri *q*ₖ zamanla eşleştirilir. Umeyama yöntemi *q* ≈ *sRp* + *t* için kapalı çözümü verir. ATE RMSE = √((1/*n*) Σₖ ‖*q*ₖ − (*sRp*ₖ + *t*)‖²). Tek kameralı yöntem ölçeği bilemez; COLMAP ve VGGT çıktısı da kendi biriminde ve kendi dünya çerçevesindedir. Bu yüzden karşılaştırmadan önce benzerlik dönüşümü (7 serbestlik) çıkarılır. Ders 4.5'te COLMAP'in 197 karelik yörüngesi yer gerçeğine göre 0,69 cm ATE vermişti.

#### Kendini sına

**Soru 1: b)** Doğru: sırasız çift sayısı *N*(*N* − 1)/2 = 20·19/2 = 190. VGGT bütün kareleri tek geçişte birlikte işler. 380 sıralı çift sayısıdır; DUSt3R bir çiftten iki nokta haritasını birlikte verir.

**Soru 2: c)** Doğru: küresel (*NK*)², çerçeve *N*·*K*²; oran *N*. Bu yüzden süre büyük *N*'de karesel büyür. Bellek ise bellek-verimli dikkatle doğrusal kalır, çünkü puan matrisi bütünüyle saklanmaz.

**Soru 3: a)** Doğru: konum kodlaması yalnız kare içidir ve kare 2…N aynı kamera belirtecini alır; öz-dikkat sıraya eşdeğişkendir (4. bölüm ispatı). Dünya çerçevesini yalnız kare 1 belirler.

**Soru 4: d)** Doğru: ℓ′(*c*) = *e* − *α*/*c* = 0 ⇒ *c*\* = *α*/*e* = 0,2/0,05 = 4 > 1, izinli bölgede. ℓ′′ = *α*/*c*² > 0 olduğundan en küçüktür. Güven beklenen hatanın tersiyle orantılıdır.

**Soru 5: c)** Doğru: iki kütüphane de dünyadan kameraya dönüşümü saklar; ters almak gerekmez. Yalnız dörtlü sırası skaler-sondan skaler-öne çevrilir. −*R*ᵀ*t* kamera merkezidir; COLMAP onu saklamaz.

## Ders özeti

- RAFT tüm piksel çiftlerinin korelasyon hacmini kurar, ConvGRU ile akışı yinelemeli iyileştirir ve 1/8 çözünürlüğü dışbükey birleşimle yukarı örnekler. Yineleme sayısı hız ile doğruluk arasında ödünleşim verir. Kayıp, yinelemelerin hatasını üstel ağırlıkla toplar.
- DUSt3R her piksele ilk kamera çerçevesinde bir 3B nokta atar; kalibrasyon, eşleme ve ilk değer gerekmez. Güven terimi kaybı ağırlıklar. Odak uzaklığı, göreli poz ve derinlik nokta haritasından çıkar. Çok görüntüde küresel hizalama maliyeti çift sayısıyla büyür.
- MASt3R eşleme başlığıyla DUSt3R'ın kaba eşleşmelerini düzeltir; InfoNCE kaybı ve hızlı karşılıklı eşleme kullanır. Ölçek normalleştirmesini kaldırmak metrik nokta haritası verir. Zayıf yönler: bellek, dinamik nesne, lisans.
- VGGT bir ile yüzlerce görüntüyü tek geçişte işler ve kamera, derinlik, nokta haritası ve iz özniteliklerini birlikte verir. Çıktı demet ayarıyla iyileştirilip COLMAP biçimine yazılır. Süre ve bellek görüntü sayısıyla ölçeklenir.
- Her dersteki NumPy kodunu resmî çıktıyla karşılaştır; farkı sayıyla yaz.

## Gezinme

- Önceki ders: Derin Öğrenme 4.6 — Öğrenilmiş öznitelikler ve eşleme (yakında)
- Sonraki ders: yok
- Aşama dizini: [Derin Öğrenme 4 — Görüntü işleme ve geometrik görü: dizin](https://rose-omer.github.io/ml-yol-haritasi/asama-4/index.html)
- Kod (depo): [https://github.com/rose-omer/ml-yol-haritasi](https://github.com/rose-omer/ml-yol-haritasi)

## Kaynaklar

Kaynak 1: [Teed, Deng — RAFT: Recurrent All-Pairs Field Transforms for Optical Flow](https://arxiv.org/abs/2003.12039) — Konu 1: (ECCV 2020; arXiv v3). §1 sınırlar ve katkılar; §2 klasik enerji, Taylor yaklaşımı, kabadan inceye, öğrenerek optimizasyon; §3 problem; §3.1 öznitelik ve bağlam kodlayıcı; §3.2 korelasyon hacmi (1), piramit, bakma ızgarası (2), *O*(*NM*) eşdeğer uygulama; §3.3 yinelemeli güncelleme, ConvGRU (3)-(6), akış başlığı, dışbükey yukarı örnekleme; §3.4 dizi kaybı (7), *γ* = 0,8; §4 uygulama ve eğitim takvimi; §4.3 ablasyonlar (Tablo 2); §4.4 süre ve parametre (Şekil 5); §4.5 1080p video; Tablo 1 Sintel ve KITTI sonuçları; Ek A mimari (Şekil 7), Ek B yukarı örnekleme, Ek C eğitim ayrıntıları (Tablo 3), Ek D süre ve yakınsama (Şekil 10, Tablo 4).

Kaynak 2: [OpenCV belgesi](https://docs.opencv.org/4.x/) — Konu 1: video: `calcOpticalFlowFarneback`; calib3d: `undistortPoints`, `projectPoints`; imgproc: `remap`, `warpAffine`, `getRotationMatrix2D`. OpenCV 5.1.0 ile denendi. Konu 2: calib3d: `solvePnPRansac` (`SOLVEPNP_SQPNP`), `findEssentialMat`, `recoverPose`, `undistortPoints`, `Rodrigues`; features2d: `SIFT_create`, `BFMatcher`. OpenCV 5.1.0 ile denendi.

Kaynak 3: [Szeliski — Computer Vision: Algorithms and Applications](https://szeliski.org/Book/) — Konu 1: (2010 taslağı), §8.4 optik akış: klasik yöntemlerin genel çerçevesi (Ders 4.5'te ayrıntılı). Konu 2: (1. baskı taslağı, 2010). §2.1.4 Rodrigues formülü (2.34); §2.1.5 3B'den 2B'ye izdüşüm ve iç parametre; §6.1.5 3B hizalama, mutlak yönelim (6.31) ve dik Procrustes (6.32); §6.2 poz kestirimi (PnP). Konu 4: (1. baskı taslağı). §2.1.5 izdüşüm ve iç parametre; §7.4 demet ayarı, §7.4.1 seyreklik.

Kaynak 4: [Wang, Leroy, Cabon, Chidlovskii, Revaud — DUSt3R: Geometric 3D Vision Made Easy](https://arxiv.org/abs/2312.14132) — Konu 2: (CVPR 2024; arXiv v3). §1 klasik hattın kırılganlığı ve katkılar; §3 nokta haritası tanımı, DUST3R (1) çerçeve değiştirme; §3.1 ve Şekil 2 mimari (paylaşılan kodlayıcı, çapraz dikkatli çözücüler, başlıklar), "Discussion" (ölçek, geometrik kısıt yok); §3.2 regresyon kaybı (2), ölçek çarpanı (3), güven ağırlıklı kayıp (4), *C* = 1 + exp *C̃*; §3.3 nokta eşleme, odak kestirimi (Weiszfeld), göreli poz (Procrustes, PnP-RANSAC), mutlak poz; §3.4 çift çizgesi, küresel hizalama (5), ∏ *σ*ₑ = 1, kamera geri alma, demet ayarıyla fark; §4 eğitim verisi ve ayrıntıları; §4.2 Tablo 2 sağ (RRA@15, RTA@15); §4.3 Tablo 2 sol (TUM: AbsRel 14,17, `δ_(1,25)` 79,89); §4.4 medyan ölçek eşitleme; §4.5 regresyonun duyarlık sınırı; Ek B (iç parametrelerin ayrı eniyilenmesi); Ek F.1 veri artırma ve ters çift; Tablo 7 hiperparametreler. Konu 3: (2023). §3.2 güven ağırlıklı kayıp; ayrıntı Konu 2. Konu 4: (CVPR 2024). §3.2 güven ağırlıklı kayıp; §3.4 küresel hizalama (5).

Kaynak 5: [naver/dust3r resmî deposu](https://github.com/naver/dust3r) — Konu 2: (bu derste [naver/mast3r](https://github.com/naver/mast3r) içindeki alt modül olarak) — `dust3r/model.py` (`AsymmetricCroCo3DStereo`, `depth_mode`, `conf_mode`), `dust3r/heads/postprocess.py`, `dust3r/losses.py` (`ConfLoss`, `Regr3D`), `dust3r/post_process.py` (`estimate_focal_knowing_depth`), `dust3r/cloud_opt/` (`base_opt.py`, `optimizer.py`, `init_im_poses.py`), `dust3r/image_pairs.py` (`make_pairs`), README (kullanım, eğitim komutu *α* = 0,2, lisans). Model ağırlığı: Hugging Face `naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt`.

Kaynak 6: [Leroy, Cabon, Revaud — Grounding Image Matching in 3D with MASt3R](https://arxiv.org/abs/2406.09756) — Konu 3: (arXiv 2406.09756, 2024). §1 katkılar; §3.1 DUSt3R çerçevesi (1)-(5), regresyon kaybı (6), metrik tahmin, güven kaybı (7); §3.2 eşleme başlığı (8)-(9), InfoNCE (10)-(11), toplam kayıp (12); §3.3 karşılıklı eşleme (13)-(14), hızlı eşleme (15), *O*(*kWH*); §3.4 kaba-ince (16)-(17); §4.1 eğitim (14 küme, *d* = 24, 4096 eşleşme, K-d ağacı ve FAISS); §4.2 Map-free, Tablo 1 ve 2, Şekil 3; Ek B.1 FRM ispatı (18)-(21), Önerme B.1, Lemma B.2, Sonuç B.3, Önerme B.4; Ek B.2 havza ve Şekil 10-12; Ek C kaba-ince, Tablo 5; Ek D hiperparametreler (*α* = 0,2, *β* = 1, *τ* = 0,07), Tablo 6. Konu 4: (2024). Metrik nokta haritası; karşılaştırma tablosunun MASt3R sütunu VGGT makalesinin ölçümüdür.

Kaynak 7: [naver/mast3r resmî deposu](https://github.com/naver/mast3r) — Konu 3: `mast3r/model.py` (`AsymmetricMASt3R`), `mast3r/catmlp_dpt_head.py`, `mast3r/losses.py` (`InfoNCE`, `Regr3D`), `mast3r/fast_nn.py` (`fast_reciprocal_NNs`, `bruteforce_reciprocal_nns`), `mast3r/utils/coarse_to_fine.py`, `mast3r/cloud_opt/sparse_ga.py` (`sparse_global_alignment`), `mast3r/colmap/mapping.py`, README (eğitim komutu, lisans), `CHECKPOINTS_NOTICE`. Bu derste yerel kopya kullanıldı. Ağırlık: Hugging Face `naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric`.

Kaynak 8: [Lindenberger, Sarlin, Pollefeys — LightGlue](https://arxiv.org/abs/2306.13643) — Konu 3: (2023) ve [DeTone ve ark. — SuperPoint](https://arxiv.org/abs/1712.07629) (2017): karşılaştırma yöntemi; ayrıntı Ders 4.6.

Kaynak 9:  — Konu 3: MASt3R-SfM (2024) ve MASt3R-SLAM (2024, CVPR 2025): adla anıldı; makaleler bu derste okunmadı.

Kaynak 10: [Wang, Chen, Karaev, Vedaldi, Rupprecht, Novotny — VGGT: Visual Geometry Grounded Transformer](https://arxiv.org/abs/2503.11651) — Konu 4: (CVPR 2025; arXiv v1). §1 amaç; §3.1 problem (1), kamera kodlaması, ilk kamera çerçevesi, sıra ve fazla tahmin; §3.2 DINO yamaları, dönüşümlü dikkat; §3.3 kamera ve kayıt belirteçleri, kamera başlığı, DPT, güven, izleyici; §3.4 kayıp (2), güven ağırlıklı derinlik ve nokta kaybı, yer gerçeği normalleştirmesi, eğitim ayrıntıları; §4.1 Tablo 1 (poz, demet ayarı); §4.2 Tablo 2 (DTU); §4.3 Tablo 3 (ETH3D, nokta başlığı ile derinlik + kamera); §4.5 Tablo 5 (dikkat ablasyonu), Tablo 6 (çok görev); §4.6 Tablo 7 (görüş sentezi), Tablo 8 (dinamik izleme); §5 sınırlar, Tablo 9 (süre ve bellek), yamalama, tahmin normalleştirmesi, tek görüntü; Ek A biçimsel tanımlar; Ek B mimari (24 blok, 1024 boyut, 16 baş, QKNorm, LayerScale, DPT katmanları 4-11-17-23); Ek C Tablo 10 (IMC).

Kaynak 11: [Triggs, McLauchlan, Hartley, Fitzgibbon — Bundle Adjustment — A Modern Synthesis](https://lear.inrialpes.fr/pubs/2000/TMHF00/) — Konu 4: (1999). §2 amaç ve sağlam kayıp; seyrek yapı.

Kaynak 12: [Schönberger, Frahm — Structure-from-Motion Revisited](https://openaccess.thecvf.com/content_cvpr_2016/html/Schonberger_Structure-From-Motion_Revisited_CVPR_2016_paper.html) — Konu 4: (CVPR 2016). COLMAP'in artımlı hattı; Ders 4.5'in başvurusu.

Kaynak 13: [facebookresearch/vggt resmî deposu](https://github.com/facebookresearch/vggt) — Konu 4: `vggt/models/vggt.py`, `vggt/models/aggregator.py` (kamera ve kayıt belirteçleri, RoPE, dönüşümlü bloklar), `vggt/heads/camera_head.py`, `head_act.py`, `track_head.py`, `vggt/utils/pose_enc.py`, `geometry.py`, `load_fn.py`, `demo_colmap.py`; `training/loss.py`, `training/config/default.yaml`, `training/train_utils/normalization.py`. Bu derste yerel kopya kullanıldı. Ağırlık: Hugging Face `facebook/VGGT-1B` (model kartı lisansı `cc-by-nc-4.0`).

Takıldığın adımı yorumlara yaz; ders numarasını ve adımı belirt.
