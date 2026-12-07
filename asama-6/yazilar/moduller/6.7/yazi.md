# Derin Öğrenme 6.7 — 3B görü: NeRF, Gaussian Splatting ve ileri beslemeli yeniden kurma: nerf, 3dgs

Derin Öğrenme Türkçe · Aşama 6 · Ders 6.7 · Okuma süresi: yaklaşık 139 dk

**Bu dersin sonunda:**

- Geçirgenlik denklemini kurar, hacimsel görüntüleme integralini ayrık formüle çevirir, ağırlıkların toplamının 1 − *T**N*+1 olduğunu ve alfa birleştirmeyle eşdeğerliği kanıtlar, konum kodlamasını ve kaba-ince örneklemeyi kurarsın.
- Sahneyi 3B Gauss'lar olarak yazar, kovaryans parametrelemesini ve izdüşüm Jacobian'ını türetir, alfa birleştirmenin NeRF formülüyle aynı olduğunu gösterir, döşeme tabanlı rasterleştirmeyi ve yoğunluk denetimini açıklarsın.
- Projede tek görüntüyü türevlenebilir bir 2B Gauss kümesine oturtur, geri geçişi elle türetip autograd ile sınar, Gauss sayısının PSNR'ye etkisini ölçersin.
- Sahne başına optimizasyon ile ileri beslemeli tahmin arasındaki farkı yazar, derinlikten 3B Gauss merkezini geri izdüşürür, ölçek belirsizliğini kanıtlar, MVSplat, pixelSplat ve LRM yaklaşımlarını karşılaştırırsın.
- Her konunun kodunu çalıştırır: sentetik sahnede NeRF eğitimi, Gauss izdüşümü ve rasterleştirme, 2B Gauss oturtma ve geri izdüşürme; çıktıları kâğıttaki sayılarla karşılaştırırsın.

## Bu derste

- Konu 1: NeRF: hacimsel görüntüleme türetmesi
- Konu 2: 3D Gaussian Splatting
- Konu 3: Proje: Sıfırdan 2B Gaussian rasterizasyonu
- Konu 4: İleri beslemeli 3B yeniden kurma

## Konu 1: NeRF: hacimsel görüntüleme türetmesi

### Önce hatırla

Ön koşul: Aşama 4, [Ders 6.1](../../asama-4/lessons/0001-delikli-kamera-ic-ve-dis-parametreler.html) ve [Ders 6.6](../../asama-4/lessons/0023-sfm-ve-colmap.html). Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 (Aşama 4, Ders 6.1): Pikselden dünya ışınına geçiş nasıl yazılır? Işının başlangıcı ve yönü nedir?

**Soru 2.** Soru 2 (Aşama 4, Ders 6.6): SfM çıktısı ve NeRF girdisi arasındaki ilişki nedir? NeRF kamera pozunu neden bilmek zorundadır?

**Soru 3.** Soru 3 (olasılık): Yoğunluğu *p*(*x*), birikimli dağılımı *F*(*x*) olan bir değişkeni düzgün *u* ∼ *U*(0, 1)'den nasıl örneklersin?

### Neden gerekli

Ders 6.5'e kadar görüntüyü *üreten* modeller gördün. NeRF (Mildenhall ve ark., 2020) başka bir şey yapar: aynı sahneyi çeken birkaç düzine pozlu fotoğraftan sahnenin kendisini öğrenir ve yeni bakış noktalarından görüntü üretir. Sahne, ağırlıkları sahneye ait küçük bir ağın içindedir.

- **Görüntüleme türevlenebilirdir.** Hacimsel görüntüleme formülü (3) yalnız toplama, çarpma ve exp içerir. Gradyan görüntü pikselinden ağın ağırlığına akar. Eğitim için yalnız fotoğraf yeter; 3B etiket gerekmez.
- **Aynı formül sonraki derslerin temelidir.** Konu 2'de 3B Gaussian splatting, ışın boyunca örnek yerine önden arkaya sıralı Gauss'ları birleştirir; birleştirme formülü bu dersin (3)'ü ile aynıdır.
- **Her adımın bir hata kaynağı vardır.** Kuadratür yanlılığı, *T* indisi, *δ* unutmak, düşük frekans yanlılığı: bunların her biri bu derste sayıyla ölçülür.
- **Ölçütleri okumayı öğrenirsin.** PSNR ve SSIM'in ne ölçtüğünü, küçük bir deneyde ne zaman güvenilmez olduğunu (tohum gürültüsü) kendi çıktında görürsün.

Kaynak: Mildenhall, Srinivasan, Tancik ve ark., *NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis* (arXiv 2003.08934). Denklem numaraları makalenin numaralarıdır: (1) görüntüleme integrali, (2) katmanlı örnekleme, (3) ayrık formül, (4) konum kodlaması, (5) ağırlıklar, (6) kayıp.

### Sezgi

Sahneyi bulanık, yarı saydam bir duman olarak düşün. Duman her noktada iki şey söyler: ne kadar yoğun (*σ*) ve o noktadan bakana hangi renkte ışık gidiyor (*c*). Kameradan çıkan bir ışın dumanın içinden geçer. Işın ilerledikçe iki olay yarışır: ışık yoğun yerde "takılır" ve ışının geri kalanı görünmez olur; takıldığı yerdeki renk piksele yazılır.

- *σ* büyükse ışın kısa yolda durur (katı yüzey). *σ* ≈ 0 ise ışın geçer (boş uzay).
- *T*(*t*): ışının *t* noktasına kadar durmadan geldiği olasılık. Başta 1, yoğun bölgeden geçtikçe düşer.
- Pikselin rengi, ışının durduğu yerlerin renklerinin, durma olasılıklarıyla ağırlıklı ortalamasıdır.

![Işın boyunca üç kutu: yoğunluk, geçirgenlik ve ağırlık çubukları; elle örneğin sayıları](gorsel/k1-sek-01.png)

*Şekil 1. Elle örneğin (bölüm "Elle örnek") üç kutusu. Üst: yoğunluk; orta: kutunun başındaki geçirgenlik *T*ᵢ, kesikli çubuk ışının sonundaki *T*₄; alt: piksele katkı ağırlığı. Kalın yoğunluklu ikinci kutu ışığın büyük kısmını alır: ağırlık 0,6050. Kalan 0,1054 arka plana gider.*

Eğitimde ağ (*σ*, *c*) değerlerini üretir, formül piksele çevirir, kayıp gerçek pikselle farkı ölçer. Ağın bütün işi, her 3B noktada "orada ne var" sorusunu cevaplamaktır. Aşağıda şeklin ardındaki her adımı türetiyoruz.

![NeRF eğitim hattı: piksel, ışın, örnekler, konum kodlaması, ağ, hacimsel görüntüleme, kayıp; kaba ağ ağırlıkları ters CDF ile ince örnek üretir](gorsel/k1-sek-02.png)

*Şekil 2. Eğitim hattı. Üst sıra tek geçiştir; kaba-ince sürümde kaba geçişin ağırlıkları (5) ters CDF ile ikinci örnek kümesine çevrilir (§5.2).*

### Matematik: adım adım

**Gösterim.** *o* ∈ ℝ3: ışın başlangıcı; *d* ∈ ℝ3: birim yön (‖*d*‖ = 1); *r*(*t*) = *o* + *td*: ışın; `t_n, t_f`: yakın ve uzak sınır; *x*: 3B konum; *σ*(*x*) ≥ 0: hacim yoğunluğu (birimi 1/uzunluk); *c* ∈ [0, 1]³: renk; *T*(*t*): geçirgenlik; *N*: örnek sayısı; *t*ᵢ: örnekler, *δ*ᵢ = *t*ᵢ₊₁ − *t*ᵢ; *α*ᵢ: kutu opaklığı; *w*ᵢ: ağırlık; *Ĉ*: görüntülenen renk; *C*: gerçek piksel; *γ*: konum kodlaması. Makalede kodlama frekans sayısı *L*'dir; bu ders kayıp için *L* kullandığından frekans sayısına *m* der (kodda `L`).

#### 1. Işıma alanı ve pikselden ışın (§3, Aşama 4 Ders 6.1)

**Tanım.** Işıma alanı (radiance field) bir fonksiyondur: `F_θ: (x, d) ↦ (c, σ)`. Yoğunluk yalnız konuma bağlıdır; renk konuma ve bakış yönüne bağlıdır. Neden: yoğunluk geometridir (bir nokta bir açıdan boş, başka açıdan dolu olamaz); renk ise parlak yüzeylerde bakışla değişir (makale Şekil 3).

**Adım 1.** Piksel (*u*, *v*) için kamera koordinatında yön *K*⁻¹(*u*, *v*, 1)ᵀ. Kamera → dünya dönüşümü *R*ᵀ (çünkü `X_c = RX_w + t ⇒ X_w = R^T (X_c − t)`, yönler için ötelemesiz). Sonuç:

![Formül: o=-R^\top t,\qquad d=\frac{R^\top K^{-1}(u,v,1)^\top}{\|R^\top K^{-1}(u,v,1)^\top\|},\qquad r(t)=o+td.](gorsel/k1-form-01.png)

Kod bunu Aşama 4, Ders 6.1'deki `geri_izdusum` ile yapar. Doğrulama: ışın üzerindeki bir noktayı geri izdüşürünce aynı piksele dönmeli (çıktı 5: hata 3,55·10⁻¹⁵ piksel).

#### 2. Geçirgenlik: diferansiyel denklem ve çözüm (§4, (1))

**Model.** Işın parçacıklarla dolu bir ortamdan geçer. *σ*(*x*) tanım gereği: ışının *x* çevresindeki sonsuz küçük *dt* uzunluğunda bir parçacığa çarpıp sonlanma olasılığı *σ*(*x*) *dt* (makale: "ışının sonsuz küçük bir parçacıkta bitme diferansiyel olasılığı"). *T*(*t*): ışının *t*ₙ'den *t*'ye kadar hiçbir parçacığa çarpmadan gelme olasılığı; *T*(*t*ₙ) = 1.

**Adım 1.** [*t*, *t* + *dt*] aralığında çarpmama olasılığı 1 − *σ*(*r*(*t*)) *dt*. Çarpışmalar bağımsız olduğundan olasılıklar çarpılır:

![Formül: T(t+dt)=T(t)\,\big(1-\sigma(r(t))\,dt\big).](gorsel/k1-form-02.png)

**Adım 2.** *T*(*t*)'yi çıkar, *dt*'ye böl, *dt* → 0:

![Formül: \frac{dT}{dt}=-\sigma(r(t))\,T(t),\qquad T(t_n)=1.](gorsel/k1-form-03.png)

**Adım 3.** Değişkenleri ayır (*T* > 0): *d* ln *T*/*dt* = −*σ*(*r*(*t*)). *t*ₙ'den *t*'ye integral al, ln *T*(*t*ₙ) = 0:

![Formül: \ln T(t)=-\int_{t_n}^{t}\sigma(r(s))\,ds\quad\Longrightarrow\quad T(t)=\exp\!\Big(-\int_{t_n}^{t}\sigma(r(s))\,ds\Big).](gorsel/k1-form-04.png)

Bu (1)'in ikinci yarısıdır. Kontrol: *σ* sabit ise `T(t) = e^(−σ(t−t_n))`: Beer-Lambert üstel sönümü.

#### 3. Hacimsel görüntüleme integrali (§4, (1))

**Adım 1.** Işının tam [*t*, *t* + *dt*]'de sonlanma olasılığı: *t*'ye kadar hayatta kalma × bu aralıkta çarpma = *T*(*t*) *σ*(*r*(*t*)) *dt*. Yani *p*(*t*) = *T*(*t*)*σ*(*r*(*t*)) ışının sonlanma yeri için olasılık yoğunluğudur.

**Adım 2.** Sonlanılan noktadan göze gelen renk *c*(*r*(*t*), *d*). Beklenen renk:

![Formül: C(r)=\int_{t_n}^{t_f}T(t)\,\sigma(r(t))\,c(r(t),d)\,dt.\qquad(1)](gorsel/k1-form-05.png)

**Adım 3 (yoğunluğun toplamı).** *dT* = −*σT* *dt* olduğundan `∫_(t_n)^(t_f) Tσ dt = −∫ dT = 1 − T(t_f)`. Işın `t_f`'e dek hiçbir şeye çarpmama olasılığı `T(t_f)` kadar; kalan olasılık sahnede biter. Bu miktara opaklık denir: `A = 1 − T(t_f) ≤ 1`. Beyaz arka planda piksel *C* + (1 − *A*)·**1** olur (sentetik veri kümelerinde yaygındır; bu dersin sahnesinde de böyle).

**Derinlik.** Aynı yoğunlukla beklenen sonlanma konumu: *D*(*r*) = ∫ *Tσ* *t* *dt*. Elle örnekte ayrık hâli Σ *w*ᵢ*t*ᵢ bölümünde.

#### 4. Ayrıklaştırma: parçalı sabit yoğunluk (§4, (3))

**Varsayım.** [*t*ᵢ, *t*ᵢ₊₁) kutusunda *σ* = *σ*ᵢ ve *c* = *c*ᵢ sabit; *δ*ᵢ = *t*ᵢ₊₁ − *t*ᵢ. (Gerçek NeRF *σ*ᵢ, *c*ᵢ'yi *t*ᵢ'deki örnekten alır; bu bir yaklaşıklıktır ve aşağıda ölçülür.)

**Adım 1 (kutu başı geçirgenlik).** Kutu *i*'nin başında `T_i: = T(t_i) = exp(−Σ_(j<i) σ_j δ_j)`. Kutunun içinde *t* ∈ [*t*ᵢ, *t*ᵢ₊₁] için (*s* = *t* − *t*ᵢ):

![Formül: T(t)=T_i\,e^{-\sigma_i s}.](gorsel/k1-form-06.png)

**Adım 2 (kutu integrali).** (1)'i kutulara böl. Kutu *i*'nin payı:

![Formül: \int_{t_i}^{t_{i+1}}T\sigma c\,dt=c_i\,T_i\,\sigma_i\int_0^{\delta_i}e^{-\sigma_is}\,ds=c_i\,T_i\,\sigma_i\cdot\frac{1-e^{-\sigma_i\delta_i}}{\sigma_i}=c_i\,T_i\,\big(1-e^{-\sigma_i\delta_i}\big).](gorsel/k1-form-07.png)

**Adım 3 (toplam).** Kutuları topla:

![Formül: \hat C(r)=\sum_{i=1}^{N}T_i\,\big(1-e^{-\sigma_i\delta_i}\big)\,c_i,\qquad T_i=\exp\!\Big(-\sum_{j<i}\sigma_j\delta_j\Big).\qquad(3)](gorsel/k1-form-08.png)

Bu denklem, *σ*, *c* gerçekten kutu içinde sabitse integralin **tam** değeridir; yaklaşıklık yalnız "örnek değerini kutuya yaymak"tır. Sabit yoğunlukta (*σ*ᵢ ≡ *σ*, *c*ᵢ ≡ *c*) sonuç `c (1 − e^(−σ(t_f−t_n)))`'dir; çıktı 1(a) bunu 10⁻¹⁶ hatayla gösterir.

**Adım 4 (alfa biçimi).** `α_i: = 1 − e^(−σ_iδ_i)` tanımla. O zaman `e^(−σ_jδ_j) = 1 − α_j` ve

![Formül: T_i=\prod_{j<i}e^{-\sigma_j\delta_j}=\prod_{j<i}(1-\alpha_j),\qquad \hat C=\sum_iT_i\alpha_ic_i=\sum_iw_ic_i,\quad w_i:=T_i\alpha_i.\qquad(5)](gorsel/k1-form-09.png)

*α*ᵢ: ışının kutu *i*'de, oraya *ulaştığı* bilindiğinde, durma olasılığı. Çarpım *T*ᵢ: önceki kutuların hiçbirinde durmama olasılığı.

#### 5. Ağırlıkların toplamı ve alfa birleştirme

**Teleskop.** *T*ᵢ₊₁ = *T*ᵢ(1 − *α*ᵢ) ⇒ *w*ᵢ = *T*ᵢ*α*ᵢ = *T*ᵢ − *T*ᵢ₊₁. Topla:

![Formül: \sum_{i=1}^{N}w_i=T_1-T_{N+1}=1-T_{N+1}\le1.](gorsel/k1-form-10.png)

Yani ağırlıklar bir alt-olasılık dağılımıdır; eksik kütle `T_(N+1)` ışının sahneden geçip arka plana ulaşma olasılığıdır. Opaklık haritası *A* = Σ *w*ᵢ.

**Alfa birleştirme (alpha compositing) ile eşdeğerlik.** Önden arkaya: *C* ← *C* + *Tα*ᵢ*c*ᵢ, *T* ← *T*(1 − *α*ᵢ), *T* başta 1. Bu doğrudan (5)'tir. Arkadan öne ("over" işleci): *C*ᵢ = *α*ᵢ*c*ᵢ + (1 − *α*ᵢ)*C*ᵢ₊₁, `C_(N+1) = 0`.

**Kanıt (tümevarım).** İddia: `C_i = Σ_(k≥i) (∏_(i≤j<k) (1 − α_j))α_k c_k`. *i* = *N*: `C_N = α_N c_N`. Doğru. *C*ᵢ₊₁ için doğru ise `C_i = α_i c_i + (1 − α_i) Σ_(k≥i+1) (∏_(i+1≤j<k) (1 − α_j))α_k c_k`; (1 − *α*ᵢ)'yi çarpıma kat: *k* ≥ *i* + 1 terimlerinin çarpımı *i* ≤ *j* < *k* olur ve *k* = *i* terimi *α*ᵢ*c*ᵢ'dir. *i* = 1 için *C*₁ = *Ĉ*. ∎

Makale bunu "(3) geleneksel alfa birleştirmeye iner" diye yazar; yukarıdaki iki satır kanıtıdır.

#### 6. Katmanlı örnekleme ve kuadratür yanlılığı (§4, (2))

**Neden rastgele.** Sabit örnek noktaları ağı hep aynı *N* derinlikte sorgular; temsil ayrık kalır. Makale `[t_n, t_f]`'yi *N* eşit kutuya böler, her kutudan bir örnek çeker (2):

![Formül: t_i\sim\mathcal U\!\Big[t_n+\tfrac{i-1}{N}(t_f-t_n),\;t_n+\tfrac{i}{N}(t_f-t_n)\Big].\qquad(2)](gorsel/k1-form-11.png)

Eğitim boyunca ağ sürekli konumlarda sorgulanır. Test sırasında bu derste kutu ortası (rastgelelik yok) kullanılır.

**Yakınsama mertebesi.** *σ* ve *c* kutu içinde sabit değilse (3) bir kuadratürdür. Sol uçtan alınan değer (makalenin yöntemi) birinci mertebe, kutu ortasından alınan değer ikinci mertebedir (Taylor: kutu ortasında doğrusal terim sıfırlanır). Çıktı 1(b): *N* = 64 → 128 için hata oranından mertebe sol uçta 0,99, orta noktada 2,00.

#### 7. Konum kodlaması ve spektral yanlılık (§5.1, (4))

**Sorun.** Ham (*x*, *y*, *z*, *θ*, *ϕ*) girdili bir ağ düşük frekanslı fonksiyonları öğrenir, yüksek frekanslı doku ve geometriyi bulanıklaştırır (Rahaman ve ark.; makale §5.1). Çözüm: girdiyi sabit, öğrenilmeyen yüksek frekanslı bir dönüşümden geçir: `F_θ = F′_θ∘γ`.

![Formül: \gamma(p)=\big(\sin(2^0\pi p),\cos(2^0\pi p),\dots,\sin(2^{m-1}\pi p),\cos(2^{m-1}\pi p)\big).\qquad(4)](gorsel/k1-form-12.png)

*γ* her koordinata ayrı uygulanır (konum [−1, 1]'e normalize, yön birim vektör). Makale: konum için *m* = 10, yön için *m* = 4 (kodda `L`). Boyut: tek koordinat için 2*m*; *x* için 3·2·10 = 60, *d* için 3·2·4 = 24.

**Çekirdek türetmesi.** İki nokta *p*, *q* için *γ*(*p*)·*γ*(*q*) ağın ilk katmanının gördüğü benzerliktir. sin *a* sin *b* + cos *a* cos *b* = cos(*a* − *b*) özdeşliğiyle:

![Formül: k(p,q)=\gamma(p)\cdot\gamma(q)=\sum_{j=0}^{m-1}\cos\!\big(2^j\pi\,(p-q)\big).](gorsel/k1-form-13.png)

Yalnız Δ = *p* − *q*'ya bağlıdır (öteleme değişmez). Kodlamasız durumda benzerlik *p* *q*'dur, ötelemeyle değişir ve yakın noktaları ayırt etmez. Kodlamada Δ küçüldükçe *k* hızlı düşer: *m* = 10 için *k*(0) = 10, *k*(0,001) = 8,5493, *k*(0,01) = 3,19 (çıktı 4a). Yani ağ 0,01 uzaklıktaki iki noktayı "farklı" görür ve aralarında hızlı değişen bir fonksiyon öğrenebilir. En yüksek frekans 2ᵐ⁻¹*π* rad/birim; ayrım gücü ≈ 2⁻ᵐ mertebesinde.

#### 8. Yön bağımlı renk için ağ yapısı (§3)

Çok görüşlü tutarlılık için yoğunluk yalnız *x*'e bağlı olmalı. Makalenin ağı: *γ*(*x*) önce 8 tam bağlı katmandan (ReLU, 256 kanal) geçer; çıkış *σ* ve 256 boyutlu öznitelik; öznitelik *γ*(*d*) ile birleşip bir katmandan (ReLU, 128 kanal) geçerek renge gider. Bu derste aynı düzenin küçüğü: 6 katman × 128, 3. katmanda atlama bağlantısı, renk başı 64 kanal. Yön bağımlılığı olmayan sürümde *γ*(*d*) hiç girmez (yalnız *x*'ten renk); makale Şekil 4'te parlak yansımayı yakalayamayacağını gösterir.

#### 9. Hiyerarşik örnekleme ve ters CDF (§5.2, (5))

**Sorun.** Boş uzay ve perdelenmiş bölgeler görüntüye katkı vermez, ama *N* örneğin çoğu oraya düşer. Çözüm: kaba ağ, ince ağın örneklerini nereye koyacağını söyler.

**Adım 1.** Kaba renk (5): `Ĉ_c = Σ_(i=1)^(N_c) w_i c_i`, `w_i = T_i (1 − e^(−σ_iδ_i))`. Normalize: *ŵ*ᵢ = *w*ᵢ/Σⱼ *w*ⱼ. Bu, kutular üzerinde parçalı sabit bir olasılık yoğunluğudur: kutu *i* içinde yoğunluk *ŵ*ᵢ/Δᵢ, Δᵢ kutunun genişliği.

**Adım 2 (birikimli dağılım).** *F*₀ = 0, `F_i = Σ_(j≤i) ŵ_j`. Kutu içinde yoğunluk sabit olduğundan *F* parçalı doğrusaldır: *t* ∈ [*t*ᵢ, *t*ᵢ₊₁] için *F*(*t*) = *F*ᵢ₋₁ + *ŵ*ᵢ (*t* − *t*ᵢ)/Δᵢ.

**Adım 3 (ters dönüşüm).** *u* ∼ 𝒰(0, 1) için *F*ᵢ₋₁ ≤ *u* < *F*ᵢ olacak *i*'yi bul (ikili arama). *F*'yi tersle:

![Formül: t=t_i+\frac{u-F_{i-1}}{\hat w_i}\,\Delta_i.](gorsel/k1-form-14.png)

Elle örnek: bölüm "Elle örnek", madde 10. İnce ağ, kaba örnekler ile bu `N_f` yeni örneğin birleşik sıralı kümesinde (`N_c + N_f` nokta) değerlendirilir; (3) bu birleşik kümeye uygulanır, *δ*ᵢ birleşik komşu farkıdır. Makale bunu önem örneklemesinden ayırır: örnekler tüm alanın *düzensiz bir ayrıklaştırması* olarak kullanılır, her biri integralin bağımsız bir tahmini değildir.

#### 10. Kayıp ve ölçütler (§5.3, (6))

![Formül: L=\sum_{r\in\mathcal R}\Big[\|\hat C_c(r)-C(r)\|_2^2+\|\hat C_f(r)-C(r)\|_2^2\Big].\qquad(6)](gorsel/k1-form-15.png)

Kaba kayıp da eklenir: ince örnekleme kaba ağırlık dağılımına dayanır, bu dağılım iyi olmalıdır. Makale: parti 4096 ışın, `N_c = 64`, `N_f = 128`, Adam, öğrenme oranı 5·10⁻⁴'ten 5·10⁻⁵'e üstel azalır, tek sahne 100-300 bin adım (V100'de 1-2 gün).

**PSNR.** Tepe değeri 1 olan görüntüde PSNR = −10 log₁₀ MSE (dB). 30 dB ⇒ MSE 10⁻³, RMSE 0,0316 (8 bitte yaklaşık 8,06 gri düzey).

**SSIM.** Yerel pencerede (burada 11×11 Gauss, *σ* = 1,5) ortalama *μ*, varyans *s*², kovaryans `s_xy`:

![Formül: \mathrm{SSIM}=\frac{(2\mu_x\mu_y+c_1)(2s_{xy}+c_2)}{(\mu_x^2+\mu_y^2+c_1)(s_x^2+s_y^2+c_2)},\quad c_1=0{,}01^2,\;c_2=0{,}03^2.](gorsel/k1-form-16.png)

**LPIPS** öğrenilmiş bir ağın öznitelik uzaklığıdır; önceden eğitilmiş ağırlık ister. Bu derste ağırlık indirilmedi, bu yüzden LPIPS hesaplanmadı. Makale Tablo 1'de PSNR, SSIM ve LPIPS'in üçünü verir.

#### 11. Hızlandırma ve araçlar (adla anılır)

**Instant-NGP** (Müller ve ark., 2022): büyük MLP yerine çok çözünürlüklü bir özet (hash) ızgarası öğrenilir. Her çözünürlük düzeyinde bir 3B noktanın en yakın köşe öznitelikleri üçlü doğrusal enterpolasyonla karışır; köşe indisi özet tablosuna eşlenir; düzeylerin çıktısı birleşip çok küçük bir MLP'ye girer. Amaç eğitimi büyük ölçüde hızlandırmaktır. Bu makale indirilmedi; ayrıntılı sayılar ve algoritma bu derste doğrulanmadı. 3DGS makalesi (arXiv 2308.04079) onu bir karşılaştırma yöntemi olarak anar.

**nerfstudio** eğitim akışı: veriyi işle (COLMAP ile poz), `ns-train nerfacto` ile eğit, görüntüleyiciyle sahneyi gez, `ns-render` ile yol çiz. Bu araç bu makinede kurulmadı ve çalıştırılmadı; akış yalnız bilgi olarak verilir.

### Elle örnek

Her ara sayı kodla doğrulanır (kod bölümü; çıktı 1-4).

![Türetme kartı: ](gorsel/k1-tur-01.png)

*Türetme kartı:  (adımlar numaralı).*

### Kod

Dosya: `asama-6/kod/0027_nerf_hacimsel.py`. Kamera: Aşama 4, Ders 6.1'deki `K_kur` ve `geri_izdusum` işlevleri dosyanın gövdesi çalıştırılmadan alınır (`ast` ile yalnız işlev tanımları). Sahne **gerçek fotoğraf değil, çözümsel bir ışıma alanıdır**: üç yumuşak küre; büyük kürede sin(9*x*) sin(9*y*) sin(9*z*) dokusu ve ışık yönünde parlak bir yansıma. Referans görüntüler aynı formülle *N* = 384 kutu ortasıyla çizilir (*N* = 1536 ile fark 2·10⁻⁴). Gerçek veri ve nerfstudio bu makinede kurulmadığı için eşdeğer olarak sentetik sahne kullanıldı. Çözünürlük 48×48, 48 eğitim ve 8 test görünümü, ağ küçük (6 katman × 128). Makalenin ReLU yoğunluğu yerine `softplus(x - 1)` kullanıldı: ReLU ile yapılan ilk denemede kodlamasız ağ 11,60 dB'de takıldı (olası neden: ölü ReLU yoğunluğu; ayrıca doğrulanmadı); o deneme çıktı dosyasında yoktur.

```
python araclar/gpu_calistir.py asama-5/.venv-gpu/Scripts/python.exe -X utf8 asama-6/kod/0027_nerf_hacimsel.py > asama-6/kod/cikti/0027_cikti.txt
```

#### Görüntüleme formülü (3) ve katmanlı örnekleme (2)

```
def goruntule(c, sigma, ts, beyaz=True):
    """NeRF (3): ts (R, N) örnek konumları, δ_i = t_(i+1) - t_i, son δ = t_f - t_N. Dönüş: renk, ağırlık, derinlik, opaklık."""
    dl = torch.cat([ts[:, 1:] - ts[:, :-1], (TF - ts[:, -1:])], -1)
    al = 1.0 - torch.exp(-sigma * dl)
    T = torch.exp(-(torch.cumsum(sigma * dl, -1) - sigma * dl))        # üstel içinde j < i toplamı
    w = T * al
    C = (w[..., None] * c).sum(-2)
    D = (w * ts).sum(-1)
    A = w.sum(-1)
    if beyaz:
        C = C + (1.0 - A)[:, None]
    return C, w, D, A
```

```
def katmanli(R, N, g, rastgele=True):
    e = TN + (TF - TN) * torch.arange(N, device=CIHAZ, dtype=torch.float32) / N
    u = torch.rand(R, N, device=CIHAZ, generator=g) if rastgele else torch.full((R, N), 0.5, device=CIHAZ)
    return e + u * (TF - TN) / N
```

#### Ters CDF (5)

```
def ters_cdf(ts, w, Nf, g, rastgele=True):
    """Parçalı sabit PDF'den Nf örnek: kutular [t_i, t_(i+1)], son kutu t_f'ye kadar; ağırlık w_i (+1e-5)."""
    R, N = ts.shape
    kenar = torch.cat([ts, torch.full((R, 1), TF, device=ts.device)], -1)        # (R, N+1)
    p = w + 1e-5
    p = p / p.sum(-1, keepdim=True)
    cdf = torch.cat([torch.zeros(R, 1, device=ts.device), torch.cumsum(p, -1)], -1)
    u = (torch.arange(Nf, device=ts.device)[None] + (torch.rand(R, Nf, device=ts.device, generator=g) if rastgele else 0.5)) / Nf
    u = u.expand(R, Nf)
    u = u.contiguous()
    i = torch.searchsorted(cdf.contiguous(), u, right=True).clamp(1, N) - 1
    c0, c1 = cdf.gather(1, i), cdf.gather(1, i + 1)
    t0, t1 = kenar.gather(1, i), kenar.gather(1, i + 1)
    return t0 + (u - c0) / (c1 - c0).clamp_min(1e-12) * (t1 - t0)
```

#### Konum kodlaması (4) ve ağ

```
def kodla(p, L):
    """γ(p) = (sin 2^0 π p, cos 2^0 π p, ..., sin 2^(L-1) π p, cos 2^(L-1) π p) (NeRF (4)); p: (..., k) -> (..., 2 L k)."""
    f = (2.0 ** torch.arange(L, device=p.device, dtype=p.dtype)) * math.pi
    a = p[..., None] * f                                   # (..., k, L)
    return torch.stack([torch.sin(a), torch.cos(a)], -1).flatten(-3)
```

```
class NeRF(nn.Module):
    """F_θ: (x, d) -> (c, σ). Makale: 8 katman × 256; burada 6 katman × 128, 3. katmanda atlama bağlantısı; σ yalnız x'e bağlı,
    renk 128 öznitelik + γ(d) -> 64 -> 3 (NeRF §3). L_x = L_d = 0: kodlamasız. yon=False: renk yönden bağımsız."""

    def __init__(self, Lx=10, Ld=4, gen=128, yon=True):
        super().__init__()
        self.Lx, self.Ld, self.yon = Lx, Ld, yon
        gx = 3 if Lx == 0 else 6 * Lx
        gd = (3 if Ld == 0 else 6 * Ld) if yon else 0
        self.k1 = nn.ModuleList([nn.Linear(gx, gen), nn.Linear(gen, gen), nn.Linear(gen, gen)])
        self.k2 = nn.ModuleList([nn.Linear(gen + gx, gen), nn.Linear(gen, gen), nn.Linear(gen, gen)])
        self.s = nn.Linear(gen, 1)
        self.oz = nn.Linear(gen, gen)
        self.r1 = nn.Linear(gen + gd, 64)
        self.r2 = nn.Linear(64, 3)

    def forward(self, x, d):
        xx = x / 1.5                                                 # [-1, 1]
        h0 = xx if self.Lx == 0 else kodla(xx, self.Lx)
        h = h0
        for l in self.k1:
            h = F.relu(l(h))
        h = torch.cat([h, h0], -1)
        for l in self.k2:
            h = F.relu(l(h))
        sigma = F.softplus(self.s(h) - 1.0)[..., 0]      # makale ReLU; ölü σ'yı önlemek için softplus(x - 1)
        z = self.oz(h)
        if self.yon:
            dd = d if self.Ld == 0 else kodla(d, self.Ld)
            z = torch.cat([z, dd], -1)
        c = torch.sigmoid(self.r2(F.relu(self.r1(z))))
        return c, sigma
```

#### Kaba-ince hat ve ölçütler

```
def hiyerarsik(ag, o, d, Nc, Nf, g, rastgele=True):
    """Kaba ağ -> ağırlık (5) -> ters CDF -> birleşik sıralı örnekler -> ince ağ."""
    ag_k, ag_i = ag
    ts_c = katmanli(len(o), Nc, g, rastgele)
    Cc, w, _, _ = isin_yap(ag_k, o, d, ts_c)
    with torch.no_grad():
        ts_f = ters_cdf(ts_c, w.detach(), Nf, g, rastgele)
        ts = torch.sort(torch.cat([ts_c, ts_f], -1), -1).values
    Cf, wf, D, A = isin_yap(ag_i, o, d, ts)
    return Cc, Cf, wf, D, A, ts
```

```
def psnr(a, b):
    mse = ((a - b) ** 2).mean().item()
    return -10 * math.log10(max(mse, 1e-12))
```

```
def ssim(a, b):
    """Tek görüntü (H, W, 3), [0, 1]; 11×11 Gauss (σ = 1,5), geçerli evrişim, c1 = 0,01², c2 = 0,03²."""
    k = torch.arange(11, dtype=torch.float32, device=a.device) - 5
    g = torch.exp(-k ** 2 / (2 * 1.5 ** 2))
    g = g / g.sum()
    W = (g[:, None] * g[None, :])[None, None].repeat(3, 1, 1, 1)
    x, y = a.permute(2, 0, 1)[None], b.permute(2, 0, 1)[None]
    cv = lambda z: F.conv2d(z, W, groups=3)
    mx, my = cv(x), cv(y)
    sxx, syy, sxy = cv(x * x) - mx ** 2, cv(y * y) - my ** 2, cv(x * y) - mx * my
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    s = ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx ** 2 + my ** 2 + c1) * (sxx + syy + c2))
    return s.mean().item()
```

#### Elle örneğin kodu

```
def bolum2():
    print("\n=== 2. Elle örnek: üç örnek, δ_i = 0,5 ===")
    sig = np.array([0.5, 3.0, 1.0])
    dl = np.array([0.5, 0.5, 0.5])
    ts = np.array([2.0, 2.5, 3.0])
    c = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    x = sig * dl
    al = 1.0 - np.exp(-x)
    S = np.concatenate([[0.0], np.cumsum(x)])
    T = np.exp(-S[:-1])
    w = T * al
    print(f"σ δ = {x}")
    print(f"α = 1 - exp(-σ δ) = {al}")
    print(f"Σ_(j<i) σ_j δ_j = {S[:-1]}")
    print(f"T = exp(-Σ) = {T}")
    print(f"T (çarpım ∏(1-α)) = {np.concatenate([[1.0], np.cumprod(1 - al)[:-1]])}")
    print(f"w = T α = {w}")
    print(f"Σ w = {w.sum():.6f}; 1 - T_4 = {1 - np.exp(-S[-1]):.6f}; T_4 = {np.exp(-S[-1]):.6f}")
    C = (w[:, None] * c).sum(0)
    print(f"Ĉ = Σ w c = {C}")
    print(f"derinlik D = Σ w t = {(w * ts).sum():.6f}; opaklık A = Σ w = {w.sum():.6f}")
    beyaz = C + (1 - w.sum()) * np.ones(3)
    print(f"beyaz arka plan: Ĉ + (1 - A) 1 = {beyaz}")
    # ön-arka
    Cc, Tc = np.zeros(3), 1.0
    for i in range(3):
        Cc += Tc * al[i] * c[i]
        Tc *= 1 - al[i]
    print(f"ön-arka birleştirme: Ĉ = {Cc}, T = {Tc:.6f}")
    # arka-ön 'over': C_i = α_i c_i + (1-α_i) C_(i+1)
    Cb = np.zeros(3)
    for i in (2, 1, 0):
        Cb = al[i] * c[i] + (1 - al[i]) * Cb
    print(f"arka-ön 'over': Ĉ = {Cb}")
    print(f"en büyük fark = {max(np.abs(Cc - C).max(), np.abs(Cb - C).max()):.2e}")
    # δ'yı yarıya böl: 6 örnek, aynı σ tekrarlı → aynı sonuç (parçalı sabit)
    sig2 = np.repeat(sig, 2)
    dl2 = np.repeat(dl / 2, 2)
    c2 = np.repeat(c, 2, 0)
    al2 = 1 - np.exp(-sig2 * dl2)
    T2 = np.exp(-np.concatenate([[0.0], np.cumsum(sig2 * dl2)[:-1]]))
    print(f"kutuyu ikiye bölme (aynı σ, c): Ĉ = {((T2 * al2)[:, None] * c2).sum(0)} (parçalı sabit ⇒ değişmez)")
    # opak yüzey: σ -> ∞
    for s in (1.0, 10.0, 100.0):
        a = 1 - math.exp(-s * 0.5)
        print(f"σ = {s:5.1f}: α = {a:.6f}")
    return dict(al=al, T=T, w=w, C=C)
```

#### Çıktı (dosyadaki gerçek çıktı)

Çıktı 1: ayrık formül, analitik integral ve yakınsama.

```
=== 1. Ayrık görüntüleme formülü ve analitik integral (float64) ===
(a) sabit yoğunluk σ = 0.7, [t_n, t_f] = [2.0, 6.0], c = [0.9 0.4 0.1]
    analitik C = c (1 - exp(-σ (t_f - t_n))) = [0.845271 0.375676 0.093919]
    N =   1: ayrık C = [0.845271 0.375676 0.093919], en büyük |hata| = 0.00e+00
    N =   2: ayrık C = [0.845271 0.375676 0.093919], en büyük |hata| = 5.55e-17
    N =   4: ayrık C = [0.845271 0.375676 0.093919], en büyük |hata| = 1.11e-16
    N =  16: ayrık C = [0.845271 0.375676 0.093919], en büyük |hata| = 5.55e-17
    N = 256: ayrık C = [0.845271 0.375676 0.093919], en büyük |hata| = 2.22e-16
    (kutular eşit olmasa da sonuç aynı: teleskop toplamı; aşağıda düzensiz kutu)
    düzensiz 10 kutu: ayrık C = [0.845271 0.375676 0.093919], en büyük |hata| = 3.33e-16
    Σ w_i = 1 - T_(N+1) = 0.939189937375; 1 - exp(-σ (t_f - t_n)) = 0.939189937375
(b) değişken yoğunluk σ(t) = 0,35 t, c(t) = (0,2 + 0,1 t; 0,8 - 0,1 t; 0,5), kesin integral (200001 noktada Simpson) ile:
    kesin C = [0.497866 0.498436 0.498151]
    N    sol-uç (σ_i = σ(t_i), c_i = c(t_i))      orta nokta (σ_i, c_i orta noktada)
      4   3.176e-02                                5.827e-03
      8   1.711e-02                                1.446e-03
     16   8.926e-03                                3.608e-04
     32   4.564e-03                                9.015e-05
     64   2.308e-03                                2.253e-05
    128   1.161e-03                                5.633e-06
    yakınsama mertebesi (N = 64 -> 128): sol-uç 0.99, orta nokta 2.00
```

Çıktı 2: elle örnek.

```
=== 2. Elle örnek: üç örnek, δ_i = 0,5 ===
σ δ = [0.25 1.5  0.5 ]
α = 1 - exp(-σ δ) = [0.221199 0.77687  0.393469]
Σ_(j<i) σ_j δ_j = [0.   0.25 1.75]
T = exp(-Σ) = [1.       0.778801 0.173774]
T (çarpım ∏(1-α)) = [1.       0.778801 0.173774]
w = T α = [0.221199 0.605027 0.068375]
Σ w = 0.894601; 1 - T_4 = 0.894601; T_4 = 0.105399
Ĉ = Σ w c = [0.221199 0.605027 0.068375]
derinlik D = Σ w t = 2.160090; opaklık A = Σ w = 0.894601
beyaz arka plan: Ĉ + (1 - A) 1 = [0.326598 0.710426 0.173774]
ön-arka birleştirme: Ĉ = [0.221199 0.605027 0.068375], T = 0.105399
arka-ön 'over': Ĉ = [0.221199 0.605027 0.068375]
en büyük fark = 1.39e-17
kutuyu ikiye bölme (aynı σ, c): Ĉ = [0.221199 0.605027 0.068375] (parçalı sabit ⇒ değişmez)
σ =   1.0: α = 0.393469
σ =  10.0: α = 0.993262
σ = 100.0: α = 1.000000
```

Çıktı 3: ters CDF.

```
=== 3. Ters CDF ile örnekleme (hiyerarşik örnekleme, makale §5.2, (5)) ===
ŵ = [0.05 0.4  0.1  0.3  0.15]; CDF = [0.   0.05 0.45 0.55 0.85 1.  ]
u = 0.5: kutu 3, t = 3.0 + (0.5 - 0.45)/0.10 * 0.5 = 3.250000
1000000 örnekte kutu sıklığı = [0.049915 0.400127 0.100061 0.299472 0.150425]
en büyük |sıklık - ŵ| = 5.28e-04 (Monte Carlo ≈ 1/sqrt(M) = 1.0e-03)
kutu başına yoğunluk ŵ/genişlik = [0.1  0.8  0.2  0.6  0.15]
katmanlı u (8 kutu) ile örnekler: [2.5094 2.7419 2.848  3.1816 3.6114 3.6777 3.8516 4.8397]
```

Çıktı 4: konum kodlaması çekirdeği ve 1B spektral yanlılık.

```
=== 4. Konum kodlaması ===
(a) çekirdek k(p, q) = γ(p)·γ(q) = Σ_(k<L) cos(2^k π (p - q)):
    L =  1: Δ = [0.    0.001 0.01  0.1   0.5  ] -> k = [1.     1.     0.9995 0.9511 0.    ]
    L =  4: Δ = [0.    0.001 0.01  0.1   0.5  ] -> k = [4.     3.9996 3.9582 1.2601 1.    ]
    L = 10: Δ = [0.    0.001 0.01  0.1   0.5  ] -> k = [10.      8.5493  3.19   -0.2399  7.    ]
    boyut: γ(x) için L = 10: 2·10·3 = 60; γ(d) için L = 4: 2·4·3 = 24
(b) 1B spektral yanlılık: f(p) = sin(2π·1·p) + 0,5 sin(2π·8·p), p ∈ [-1, 1), 512 eğitim noktası, 3×128 ReLU, Adam 1e-3, 3000 adım
    kodlamasız : son kayıp 4.87e-02; genlik oranı (tahmin/hedef) f = 1: 0.995, f = 8: 0.562
        kayıp (adım, değer): [(0, '6.26e-01'), (500, '1.11e-01'), (1000, '1.01e-01'), (1500, '9.19e-02'), (2000, '7.00e-02'), (2500, '5.69e-02'), (2999, '4.87e-02')]
    L = 6      : son kayıp 9.46e-08; genlik oranı (tahmin/hedef) f = 1: 1.000, f = 8: 1.000
        kayıp (adım, değer): [(0, '6.31e-01'), (500, '8.13e-06'), (1000, '1.51e-06'), (1500, '4.91e-07'), (2000, '2.08e-07'), (2500, '2.26e-07'), (2999, '9.46e-08')]
```

Çıktı 5: sentetik sahne ve küçük NeRF.

```
=== 5-6. Sentetik sahne ve küçük NeRF ===
kamera denetimi (Ders 0001 geri_izdusum): yeniden izdüşüm hatası = 3.55e-15 piksel; |d| = [1. 1.]
ışın üretimi: 48 eğitim + 8 test görünümü, 48×48, f = 52.0; eğitim ışını sayısı = 110592
referans kuadratürü: N = 384 ile N = 1536 arası en büyük |renk farkı| = 0.0002, ortalama = 0.00001
opaklık A: eğitim görüntülerinde ortalama 0.256; renk ort. = 0.873
3000 adım, B = 2048 ışın, Adam 5e-4 -> 5e-5 (üstel), tohum 0 ve 1; test: 8 görünüm (ortalama):
  A kodlamasız (N = 64)              tohum 0: PSNR  26.80 dB  SSIM 0.8890  |ΔD| 0.0215  son kayıp 0.00216  parametre 108,740  süre 38 sn
  B kodlamalı L = 10/4 (N = 64)      tohum 0: PSNR  31.78 dB  SSIM 0.9719  |ΔD| 0.0335  son kayıp 0.00056  parametre 124,676  süre 40 sn
  C kodlamalı, yön yok (N = 64)      tohum 0: PSNR  31.35 dB  SSIM 0.9709  |ΔD| 0.0339  son kayıp 0.00063  parametre 123,140  süre 39 sn
  D kaba-ince (32 + 32)              tohum 0: PSNR  32.01 dB  SSIM 0.9756  |ΔD| 0.0327  son kayıp 0.00105  parametre 249,352  süre 62 sn
  A kodlamasız (N = 64)              tohum 1: PSNR  26.89 dB  SSIM 0.8905  |ΔD| 0.0253  son kayıp 0.00201  parametre 108,740  süre 38 sn
  B kodlamalı L = 10/4 (N = 64)      tohum 1: PSNR  32.26 dB  SSIM 0.9764  |ΔD| 0.0322  son kayıp 0.00053  parametre 124,676  süre 40 sn
  C kodlamalı, yön yok (N = 64)      tohum 1: PSNR  32.38 dB  SSIM 0.9778  |ΔD| 0.0319  son kayıp 0.00055  parametre 123,140  süre 39 sn
  D kaba-ince (32 + 32)              tohum 1: PSNR  31.61 dB  SSIM 0.9732  |ΔD| 0.0330  son kayıp 0.00135  parametre 249,352  süre 61 sn
iki tohumun ortalaması (PSNR dB; SSIM):
  A kodlamasız (N = 64)              PSNR  26.85 (tohumlar: 26.80, 26.89)  SSIM 0.8897
  B kodlamalı L = 10/4 (N = 64)      PSNR  32.02 (tohumlar: 31.78, 32.26)  SSIM 0.9741
  C kodlamalı, yön yok (N = 64)      PSNR  31.87 (tohumlar: 31.35, 32.38)  SSIM 0.9743
  D kaba-ince (32 + 32)              PSNR  31.81 (tohumlar: 32.01, 31.61)  SSIM 0.9744
```

Çıktı 6: özet.

```
=== 7. Özet ===
A kodlamasız (N = 64)              PSNR 26.85 dB, SSIM 0.8897 (2 tohum ortalaması)
B kodlamalı L = 10/4 (N = 64)      PSNR 32.02 dB, SSIM 0.9741 (2 tohum ortalaması)
C kodlamalı, yön yok (N = 64)      PSNR 31.87 dB, SSIM 0.9743 (2 tohum ortalaması)
D kaba-ince (32 + 32)              PSNR 31.81 dB, SSIM 0.9744 (2 tohum ortalaması)
şekiller: ['0027_kayip.png', '0027_kuadratur_ters_cdf.png', '0027_nerf_karsilastirma.png', '0027_spektral_yanlilik.png']
tepe GPU belleği: 1.02 GB; toplam süre 374 sn
```

#### Çıktıyı okuma

- **Ayrık = analitik.** Sabit yoğunlukta (3) her *N* için analitik integralle aynı (hata ≤ 3,33·10⁻¹⁶). Değişken yoğunlukta sol uç hatası 1/*N* gibi, orta nokta 1/*N*² gibi düşer.
- **Spektral yanlılık (4b).** Kodlamasız ağ *f* = 1 bileşenini 0,995, *f* = 8 bileşenini yalnız 0,562 oranında öğrendi (son kayıp 4,87·10⁻²); *m* = 6 kodlamayla ikisi 1,000 (son kayıp 9,46·10⁻⁸).
- **NeRF karşılaştırması.** Kodlamasız ağ iki tohumda ortalama 26,85 dB; kodlamalı 32,02 dB: 5,17 dB kazanç, iki tohumda da yaklaşık 5 dB (4,98 ve 5,37). Şekil 3'te kodlamasız ağın dokuyu silip düz gri-mavi bıraktığı görülür.
- **Ölçüm sınırı.** Yön bağımlılığı (B ve C) ve kaba-ince örnekleme (D) için iki tohumda fark ±0,5 dB tohum oynaklığının içindedir: B 32,02, C 31,87, D 31,81 dB. Bu sahnede ve bu bütçede (48×48, 3000 adım) bu iki bileşenin kazancı ölçülemedi. Makale Tablo 2'de bu üçünün (kodlama, yön bağımlılığı, hiyerarşik örnekleme) kazancını gerçekçi sentetik sahnelerde ayrı ayrı gösterir; bu derste yalnız kodlamanın etkisi tohum gürültüsünün çok üstünde çıktı.

![Bir test görünümünde referans, kodlamasız, kodlamalı, yön bağımsız ve kaba-ince sonuçlar; üç satır: renk, derinlik, opaklık](gorsel/k1-sek-03.png)

*Şekil 3. Bir test görünümü (tohum 0). Satırlar: renk, derinlik *D*, opaklık *A*. Kodlamasız ağ (ikinci sütun) şekli bulur ama dokuyu çıkaramaz; diğer üçü dokuyu çıkarır. Derinlik haritasındaki fark gözle seçilmez (ortalama |Δ*D*| 0,02-0,03).*

![Sol: sol uç ve orta nokta kuadratür hatası N'ye karşı log-log; sağ: ters CDF örneklerinin histogramı ve parçalı sabit PDF](gorsel/k1-sek-04.png)

*Şekil 4. Sol: değişken yoğunlukta kuadratür hatası (çıktı 1b); sol uç eğimi −1, orta nokta −2. Sağ: 10⁶ ters CDF örneğinin (ilk 2·10⁵) histogramı kırmızı parçalı sabit yoğunlukla örtüşür (çıktı 3).*

![1B hedef fonksiyon, kodlamasız ve kodlamalı ağın uydurması](gorsel/k1-sek-05.png)

*Şekil 5. sin(2*πp*) + 0,5 sin(16*πp*) hedefi (siyah). Kodlamasız ağ yavaş bileşeni tutar, hızlı bileşeni sönük bırakır; *m* = 6 ikisini de tutar (çıktı 4b).*

### Sık yapılan hatalar

**Hata 1: Tᵢ'de j < i yerine j ≤ i toplamak.** Belirti: ağırlıklar küçülür, görüntü soluk. Ölçü (elle örnek, *α* = (0,221199; 0,776870; 0,393469), *T* = (1; 0,778801; 0,173774)): doğru *w* = (0,221199; 0,605027; 0,068375), toplam 0,894601; *T*ᵢ₊₁ ile çarpınca *w* = (0,172270; 0,135000; 0,041471), toplam 0,348741. Çare: *T*₁ = 1; *T*ᵢ kutunun *başındaki* geçirgenliktir (çıktı 2: `T = exp(-Σ)`).

**Hata 2: δᵢ unutmak ya da kutu genişliğini değiştirip α'yı güncellememek.** Belirti: kutu sayısını artırınca renk kayar. `α_i = 1 − e^(−σ_iδ_i)` kutu genişliğine bağlıdır: *σ* = 1, *δ* = 0,5 için 0,393469; *δ* unutulup 1 alınırsa 0,632121. Çare: *δ*ᵢ = *t*ᵢ₊₁ − *t*ᵢ örnek konumlarından hesapla; son kutu için `t_f − t_N` (bu kod) ya da çok büyük bir sayı (resmî kodun seçimi) kullan ve bilerek seç.

**Hata 3: Beyaz arka planı eklemeyi unutmak.** Belirti: boş uzay siyah; gerçek görüntü beyaz. Işınların ortalama opaklığı 0,256 (çıktı 5: eğitim görüntüleri); arka plan eklenmezse ortalama 1 − *A* ≈ 0,74 kadar beyaz eksik kalır. Elle örnekte kırmızı kanal 0,221199 yerine 0,326598 olmalıydı. Çare: *Ĉ* + (1 − *A*)**1**.

**Hata 4: Kodlamasız ağa yüksek frekanslı doku öğretmeyi beklemek.** Belirti: şekil doğru, doku silinmiş (Şekil 3, ikinci sütun). Ölçü: 3B'de 26,85 dB (kodlamalı 32,02); 1B'de hızlı bileşenin genliği hedefin 0,562'si. Çare: *γ* ile girdiyi kodla (*m* = 10 konum, *m* = 4 yön).

**Hata 5: Tek tohumla bileşen sıralamak.** Belirti: "yön girdisi zararlı" ya da "kaba-ince örnekleme zararlı" sonucu. Ölçü: C (yön yok) tohum 0'da 31,35, tohum 1'de 32,38 dB; B (yön var) 31,78 ve 32,26. Tohum 1'de C, B'yi geçer, tohum 0'da geçilir. Bir tohumun ±0,5 dB'i işaret değiştirir. Çare: en az birkaç tohum, fark tohum aralığını aşmadıkça sıralama yapma.

**Hata 6: Kuadratür mertebesini gözden kaçırmak.** Belirti: örnek sayısını ikiye katlayınca hata yarıya iner, dörtte birine inmez. Ölçü (çıktı 1b): sol uç *N* = 64 → 128 mertebe 0,99; orta nokta 2,00. Çare: yoğunluğu kutu içinde sabit bil; mümkünse orta nokta kullan ya da kaba-ince ile örnekleri önemli yere topla.

**Hata 7: Ters CDF'de ağırlığı sıfıra bırakmak.** Belirti: boş kutuya hiç örnek düşmez; kaba ağ bir yüzeyi kaçırdıysa ince ağ onu hiç görmez. Çare: *w*ᵢ'ye küçük bir sabit ekle (bu kodda 10⁻⁵) ve kaba kaybı da eğit (6).

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Bir kutuda *σ* = 2, *δ* = 0,3. `α = 1 − e^(−σδ)` kaçtır?

a) 0,6

b) 0,4512

c) 0,5488

d) 0,3

**Soru 2.** Üç kutunun hepsinde *α* = 0,5. Ağırlıkların toplamı Σ *w*ᵢ kaçtır?

a) 1

b) 0,75

c) 0,5

d) 0,875

**Soru 3.** *σ* ve *c* kutu içinde sabittir. *σ* = 0,7 olan homojen ortamda ayrık formül (3), *N* = 1 ve *N* = 256 kutu için analitik integralden ne kadar sapar?

a) İkisi de ≈ 10⁻¹⁶ (makine hassasiyeti)

b) *N* = 1 için yaklaşık 10⁻¹, *N* = 256 için 10⁻⁴

c) *N* = 1 için %1, *N* = 256 için %0,01

d) İkisi de ≈ 10⁻³

**Soru 4.** Makalenin konum kodlaması *m* = 10 frekansla üç koordinatlı *x*'e uygulanır. *γ*(*x*) kaç boyutludur?

a) 20

b) 30

c) 60

d) 120

**Soru 5.** *ŵ* = (0,05; 0,40; 0,10; 0,30; 0,15), kutu kenarları (2,0; 2,5; 3,0; 3,5; 4,0; 5,0). Ters CDF ile *u* = 0,5 hangi *t*'yi verir?

a) 3,50

b) 3,00

c) 3,25

d) 2,75

### Kendin yap

1. **Doğrusal yoğunluk.** *σ*(*t*) = *a* *t*, *t*ₙ = 2, *a* = 0,35 için *T*(*t*)'yi çıkar ve `t_f = 6`'da `T(t_f)`, `A = 1 − T(t_f)` değerlerini hesapla. **Cevap:**  `∫_(t_n)^t as ds = (a/2)(t^2 − t_n^2)`; *T*(*t*) = exp(−(*a*/2)(*t*² − *t*ₙ²)). `t_f = 6`: (0,35/2)(36 − 4) = 5,6; `T(6) = e^(−5,6) = 0,003698`; *A* = 0,996302. Işın neredeyse tam opaktır. Bu *T* çıktı 1b'deki "kesin" integralin içinde kullanıldı.
2. **Arkadan öne "over".** İki kutu: *α* = (0,3; 0,6), *c* = (1; 0,5) (gri düzey). (3) ile ve "over" özyinelemesiyle *Ĉ*'yi hesapla. **Cevap:**  (3): *T* = (1; 0,7); *w* = (0,3; 0,42); *Ĉ* = 0,3·1 + 0,42·0,5 = 0,51. "Over": *C*₂ = 0,6·0,5 = 0,3; *C*₁ = 0,3·1 + 0,7·0,3 = 0,51. Aynı. Bölüm 5'teki tümevarım bunun genelidir.
3. **Çekirdek ve PSNR.** (a) *m* = 2 için *k*(Δ) = cos *π*Δ + cos 2*π*Δ değerini Δ = 0,25 ve Δ = 0,5'te hesapla. (b) Ortalama PSNR 32,02 dB olan bir görüntünün MSE değerini bul. **Cevap:**  (a) Δ = 0,25: cos(*π*/4) + cos(*π*/2) = 0,7071 + 0 = 0,7071. Δ = 0,5: 0 + (−1) = −1. Kodlamada yakın noktaların benzerliği yüksek, uzakların negatif olabilir. (b) `MSE = 10^(−32,02/10) = 6,28·10^(−4)`; RMSE 0,0251 (8 bitte ≈ 6,4 gri düzey).

## Konu 2: 3D Gaussian Splatting

### Önce hatırla

Ön koşul: [Konu 1](0027-nerf-hacimsel-goruntuleme.html), Aşama 4 Ders 6.1 (izdüşüm) ve Ders 6.6 (SfM nokta bulutu). Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 (Aşama 4, Ders 6.1): Dünya noktası *X* kamera koordinatına ve piksele nasıl gider?

**Soru 2 (Konu 1).** Ağırlıklar *w*ᵢ = *T*ᵢ*α*ᵢ nedir ve toplamları ne eder?

**Soru 3.** Soru 3 (olasılık): *X* ∼ 𝒩(μ, Σ) ve *Y* = *AX* + *b* ise *Y*'nin dağılımı nedir? Marjinal nasıl alınır?

### Neden gerekli

NeRF (Konu 1) sahneyi bir ağda saklar. Bir piksel için ışın boyunca onlarca ağ çağrısı gerekir; görüntü başına saniyeler sürer. 3D Gaussian Splatting (Kerbl, Kopanas, Leimkühler, Drettakis, 2023) aynı görüntü oluşum modelini korur ama sahneyi *açık* bir 3B Gauss kümesi olarak saklar. Görüntüleme, ağ çağrısı değil, sıralama ve toplamadır.

- **Hız.** Makalenin Şekil 1'inde 135 kare/sn (eğitim 6 dk, PSNR 23,6) ve 93 kare/sn (eğitim 51 dk, PSNR 25,2) verilir; Mip-NeRF360 için 0,071 kare/sn ve 48 saat (PSNR 24,3). Sahne ve donanım makalenin ölçümüdür; bu derste yeniden üretilmedi.
- **Aynı formül, farklı hesap.** NeRF *T*ᵢ*α*ᵢ*c*ᵢ toplamını ışın boyunca rastgele örnekleyerek ister; splatting aynı toplamı sıralı Gauss'larla hesaplar. Bölüm 5 bunun sayıyla özdeş olduğunu gösterir (fark 10⁻¹⁵).
- **Eniyileme dostu parametreler.** Σ'yı doğrudan eniyilemek geçersiz matris üretir. *R*, *S* ayrı tutulur; Bölüm 2 bunu sayıyla gösterir.
- **Sonraki ders.** Konu 3'te bu hattın 2B özel hâlini PyTorch'ta sıfırdan yazıp bir görüntüye oturtacaksın. Bu ders formülleri ve doğrulamaları verir.

Kaynak: Kerbl ve ark., *3D Gaussian Splatting for Real-Time Radiance Field Rendering*, ACM TOG 42(4), 2023 (arXiv 2308.04079). Denklem numaraları makalenindir: (1)-(3) görüntü oluşumu, (4) Gauss, (5) Σ′, (6) Σ, (7) kayıp.

### Sezgi

Sahneyi on binlerce yarı saydam, yassı ve eğik elipsoit olarak düşün. Her elipsoit bir konumda durur (*μ*), bir biçimi vardır (Σ: ölçek ve yön), ne kadar opak olduğunu bilir (*α*) ve bakış yönüne göre renk değiştirir (SH). Kamera bu elipsoitleri ekrana "sıçratır" (splat). Her elipsoit ekranda bir elips lekesi olur. Lekeler uzaktan yakına sıralanır ve boya gibi üst üste biner.

![3B Gauss işlem hattı: parametreler, dünyadan kameraya, Jacobian ile izdüşüm, genişletme, sıralama ve döşeme, alfa birleştirme, kayıp; geri akış ve yoğunluk denetimi](gorsel/k2-sek-01.png)

*Şekil 1. 3B Gaussian splatting hattı. Üst sıra ileri geçiştir: parametreler kameraya taşınır, 2B elipse izdüşürülür, döşemeye göre sıralanır ve önden arkaya birleştirilir. Kesikli oklar eğitimdir: gradyan geri akar; yoğunluk denetimi Gauss kümesini büyütüp budar (makale, Şekil 2).*

Üç soru ders boyunca çözülür.

- **Elipsoit nasıl tanımlanır ve eniyilenir?** Kovaryans matrisi her adımda geçerli kalmalı (Bölüm 2).
- **Elipsoit ekranda nasıl bir elips olur?** Perspektif doğrusal değildir; yerel doğrusallaştırma gerekir (Bölüm 3-4).
- **Lekeler nasıl birleşir?** NeRF ile aynı formül, ama sıralı ve ışınsız (Bölüm 5).

![Bir piksel ışını üç Gauss'tan geçer; opaklık, geçirgenlik ve ağırlık çubukları](gorsel/k2-sek-02.png)

*Şekil 2. Bir pikselde önden arkaya birleştirme. Üstte ışın üç elipsin içinden geçer. Ortada kutuların başındaki geçirgenlik, altta piksele katkı *w*ᵢ = *T*ᵢ*α*ᵢ. Bu üç sayı Konu 1'deki NeRF ağırlıklarıyla aynı formülden çıkar; yalnız *α*ᵢ burada `1 − e^(−σ_iδ_i)` yerine "opaklık × 2B Gauss değeri"dir.*

### Matematik: adım adım

**Gösterim.** μ ∈ ℝ3: Gauss'un dünya koordinatındaki ortalaması; Σ ∈ ℝ3×3: dünya koordinatında kovaryans; *s* ∈ ℝ3: ölçek vektörü, *S* = diag(*s*); *q* = (*q*ᵣ, *q*ᵢ, *q*ⱼ, *q*ₖ): kuaterniyon, *R* = *R*(*q*): dönme matrisi; *o* ∈ (0, 1): opaklık; *k**lm* ∈ ℝ3: SH katsayıları. *W* ∈ ℝ3×3 ve *t*: dünya → kamera dönüşümü (Aşama 4'te *R*, *t*); *μ*ₖ = *Wμ* + *t* = (*x*, *y*, *z*): kamera koordinatında ortalama; `f_x, f_y, c_x, c_y`: iç parametreler (*K*); *J* ∈ ℝ2×3: Jacobian; Σ′ ∈ ℝ2×2: ekran kovaryansı; *G*: Gauss değeri; *α*ᵢ: piksel başına opaklık; *T*ᵢ: geçirgenlik; *c*ᵢ: renk; *Y*ₗₘ: SH tabanı.

#### 1. 3B Gauss ve neden olasılık yoğunluğu değil (§4, (4))

**Tanım.** Gauss'un değeri, ortalamadan uzaklığa göre:

![Formül: G(x)=\exp\!\Big(-\tfrac12\,(x-\mu)^\top\Sigma^{-1}(x-\mu)\Big).\qquad(4)](gorsel/k2-form-01.png)

Makale (4)'te *x*'i ortalamaya göre ölçülmüş yazar; biz *x* − *μ* diye açık yazıyoruz. Önemli ayrıntı: önünde 1/√((2*π*)³ det Σ) çarpanı yoktur. Tepe değeri *G*(*μ*) = 1. Çünkü Gauss bir *olasılık* değil bir *leke şeklidir*; kalınlık ve saydamlık ayrı bir sayıyla, opaklıkla, verilir ("Bu Gauss *α* ile çarpılır", makale §4). Böylece büyük bir Gauss, normalizasyon yüzünden sönükleşmez.

**Parametre sayısı.** Bir Gauss: *μ* 3 + ölçek 3 + kuaterniyon 4 + opaklık 1 + SH 3×16 = 48 = 59 sayı (çıktı 6).

#### 2. Kovaryansı eniyilenebilir yapmak (§4, (6), §5.1, Ek A)

**Sorun.** Kovaryans simetrik pozitif yarı tanımlı (PSD) olmalıdır: her *x* için *x*ᵀΣ*x* ≥ 0. Gradyan inişi Σ'nın 6 bağımsız girdisini serbestçe oynatır ve bu koşulu bozabilir. Çıktı 1'de Σ = diag(1, 1, 10⁻³) ile bir adımda Σ₁₂'ye 1,1 eklenince öz değerler (−0,1; 0,001; 2,1) olur: negatif öz değer, geçersiz elips.

**Çözüm.** Elipsoit olarak düşün: ölçek *S* ve dönme *R* ile

![Formül: \Sigma=R\,S\,S^\top R^\top.\qquad(6)](gorsel/k2-form-02.png)

**Adım 1 (PSD kanıtı).** *M* = *RS* olsun. O zaman Σ = *MM*ᵀ. Her *x* için *x*ᵀΣ*x* = *x*ᵀ*MM*ᵀ*x* = ‖*M*ᵀ*x*‖² ≥ 0. *s* ve *q* ne olursa olsun Σ PSD'dir.

**Adım 2 (hiçbir şey kaybolmaz).** Spektral teorem: her simetrik PSD Σ, Σ = *Q*Λ*Q*ᵀ biçiminde yazılır; *Q* dik, Λ ≥ 0 köşegen. *Q*'nun determinantı +1 yapılabilir (bir sütunun işaretini çevirmek Σ'yı değiştirmez) ve *s* = √(diagΛ) alınır. Yani (6) her PSD matrisi üretir; makale "eşdeğer ifade gücü" der. Öz değerler *s*ₖ², eksenler *R*'nin sütunlarıdır:

![Formül: \Sigma=\sum_{k=1}^{3}s_k^2\,r_kr_k^\top,\qquad r_k=R_{:,k}.](gorsel/k2-form-03.png)

**Adım 3 (kuaterniyon).** *q* birim uzunlukta olmalı. Makale (Ek A, (10)) *q*'yu normalize eder; *q* = (*q*ᵣ, *q*ᵢ, *q*ⱼ, *q*ₖ)/‖*q*‖ için

![Formül: R(q)=\begin{pmatrix}1-2(q_j^2+q_k^2)&2(q_iq_j-q_rq_k)&2(q_iq_k+q_rq_j)\\2(q_iq_j+q_rq_k)&1-2(q_i^2+q_k^2)&2(q_jq_k-q_rq_i)\\2(q_iq_k-q_rq_j)&2(q_jq_k+q_rq_i)&1-2(q_i^2+q_j^2)\end{pmatrix}.](gorsel/k2-form-04.png)

(Makale aynı matrisi 1/2 − (*q*ⱼ² + *q*ₖ²) biçiminde ve dışarıda 2 çarpanıyla yazar; aynı şeydir.) Normalize edilmezse *R* dik olmaz: *q* → 2*q* için max |*RR*ᵀ − *I*| = 3,215 (çıktı 1).

**Adım 4 (etkinleştirme).** Ölçek için *s* = exp(*ŝ*) (hep pozitif, düzgün gradyan), opaklık için *o* = sigmoid(*ô*) ∈ (0, 1) (makale §5.1). Başlangıçta kovaryans izotropik: eksenler en yakın üç noktaya ortalama uzaklığa eşit.

**Adım 5 (gradyan).** Zincir kuralıyla *d*Σ′/*ds* ve *d*Σ′/*dq* bulunur (Ek A, (8)-(9)). Ek A sonucu: *U* = *JW* için

![Formül: \frac{\partial\Sigma'_{ab}}{\partial\Sigma_{ij}}=U_{a,i}U_{b,j},\qquad \frac{\partial\Sigma}{\partial s_k}=2s_k\,r_kr_k^\top\ \ (\text{Adım 2 toplamından}).](gorsel/k2-form-05.png)

İlki Σ′ = *U*Σ*U*ᵀ bileşenlerinden, ikincisi Σ = Σₖ *s*ₖ²*r*ₖ*r*ₖᵀ'den çıkar. Kod ikisini otomatik türevle sınar (çıktı 4: fark 0); ayrıca log det(Σ′ + 0,3*I*) kaybının (*q*, *s*)'e gradyanı sonlu farkla 3,35·10⁻¹¹ göreli farkla örtüşür. Makale bu türevleri CUDA çekirdeğinde elle yazar; otomatik türevden kaçınmak hız içindir.

#### 3. Dünyadan kameraya ve perspektif izdüşüm (§4, (5))

**Adım 1 (kamera koordinatı).** *x*ₖ = *Wx* + *t*. Bu afindir. Soru 3'ten: *μ*ₖ = *Wμ* + *t* ve Σₖ = *W*Σ*W*ᵀ. Gauss, Gauss kalır.

**Adım 2 (izdüşüm).** Piksel `π(x_k) = (f_x x/z + c_x, f_y y/z + c_y)`. *z*'ye bölme doğrusal olmadığından Gauss'un izdüşümü Gauss *değildir*. Ama *μ*ₖ çevresinde yerel doğrusallaştırabiliriz.

**Adım 3 (Jacobian).** Birinci mertebe Taylor açılımı:

![Formül: \pi(x_k)\approx\pi(\mu_k)+J\,(x_k-\mu_k),\qquad J=\frac{\partial\pi}{\partial x_k}\Big|_{\mu_k}.](gorsel/k2-form-06.png)

Türevler: *u* = *f*ₓ*x*/*z* + *c*ₓ için ∂*u*/∂*x* = *f*ₓ/*z*, ∂*u*/∂*y* = 0, ∂*u*/∂*z* = −*f*ₓ*x*/*z*² (bölme kuralı: `(x/z)′_z = −x/z^2`). *v* için aynı:

![Formül: J=\begin{pmatrix}f_x/z&0&-f_xx/z^2\\0&f_y/z&-f_yy/z^2\end{pmatrix}\Big|_{(x,y,z)=\mu_k}.](gorsel/k2-form-07.png)

**Adım 4 (afin altında Gauss).** Doğrusallaştırılmış *π*, *x*ₖ'nin afin fonksiyonudur. Soru 3'ten ekran noktası 𝒩(π(μ*k*),  *J*Σ*k**J*⊤) olur:

![Formül: \Sigma'=J\,W\,\Sigma\,W^\top J^\top.\qquad(5)](gorsel/k2-form-08.png)

**Adım 5 (neden 2×2 blok).** Zwicker ve ark. (EWA volume splatting, 2001; makalenin atfı) hacmi önce (*u*, *v*, *z*) "ışın uzayına" taşır; Jacobian 3×3 olur ve üçüncü satır derinliği verir. Piksel değeri derinlik boyunca integralle bulunur. Bir Gauss'un bir koordinat boyunca integrali, o koordinatın *marjinalidir*, yani kovaryansın ilgili satır ve sütununu atmaktır (Soru 3). Üçüncü satır yalnız üçüncü satır ve sütunu etkiler; Σ′'nın sol üst 2×2 bloğu bu yüzden yalnız *J*'nin ilk iki satırından gelir. Makale: "üçüncü satırı ve sütunu atlarsak 2×2 bir varyans matrisi elde ederiz". Kod: 3×3 sürümün (üçüncü satır sıfır) sol üst bloğu ile 2×2 sürüm arasındaki fark 0 (çıktı 2).

**Adım 6 (yaklaşıklığın büyüklüğü).** Atılan terim ikinci mertebedir; hata (*s*/*z*)² ile büyür. Çıktı 2: aynı Gauss'un Σ'sını *f*² ile ölçeklersek ve 4·10⁶ nokta ile Monte Carlo yaparsak göreli kovaryans hatası *f* = 2 için 1,87·10⁻², *f* = 1 için 4,23·10⁻³: oran 4,4 (kuramsal 4). *f* ≤ 0,5'te hata Monte Carlo gürültü tabanındadır (√(2/*N*) = 7,1·10⁻⁴). Ortalamanın kayması (*E*[*π*(*x*)] ≠ *π*(*μ*)) da *f*² ile iner: 3,16 → 0,80 → 0,21 piksel. Sonuç: Gauss'lar kameraya göre küçükken (*s* ≪ *z*) formül çok iyidir; kameraya çok yakın ve büyük Gauss'larda bozulur.

#### 4. Düşük geçiren genişletme, konik biçim, yarıçap (§4, §6)

**Düşük geçiren (low-pass) genişletme.** EWA yönteminde ekran kovaryansına bir yeniden örnekleme süzgeci eklenir. İki bağımsız Gauss değişkeninin toplamının kovaryansı kovaryansların toplamıdır; iki Gauss'un evrişimi de Gauss'tur ve kovaryanslar toplanır. Referans uygulamada Σ′'nün köşegenine 0,3 eklenir:

![Formül: \Sigma'\leftarrow\Sigma'+0{,}3\,I.](gorsel/k2-form-09.png)

Bu sayı (0,3) makalenin metninde geçmez; resmî koddan ve EWA süzgecinden bilinen bir ayrıntıdır ve bu ders kaynak notlarında doğrulanmadı; etkisini kodla ölçtük. Gerekçe: piksel ızgarası yalnız merkezlerde örneklenir. Çok küçük bir Gauss (ekranda piksel altı) iki piksel merkezi arasına düşerse hiç görünmez. Çıktı 3'te *s* = 0,001 için Σ′ ≈ 0,0159 *I*: dört piksel merkezinin tam ortasındaki Gauss'un en yakın piksele değeri 1,16·10⁻⁷. 0,3 eklenince 0,453. Bedeli: küçük Gauss'un ekran alanı 2*π*√(det) 0,099'dan 1,984 piksel kareye çıkar; yani en küçük leke yaklaşık bir piksel olur.

**Konik.** 2×2 matrisin tersi Σ′−1 = 1/det`[[Σ′22, −Σ′12], [−Σ′12, Σ′11]]`. Üç sayı saklanır: *a* = Σ′₂₂/det, *b* = −Σ′₁₂/det, *c* = Σ′₁₁/det. Pikselin Gauss merkezine farkı *d* = (Δ*u*, Δ*v*) ise

![Formül: G=\exp\!\big(-\tfrac12(a\Delta u^2+2b\,\Delta u\Delta v+c\,\Delta v^2)\big),\qquad \alpha=o\cdot G.](gorsel/k2-form-10.png)

Her piksel için matris tersi gerekmez; konik bir kez hesaplanır. Bu, "Gauss'u opaklıkla çarp" (§4) ve "*α*'yı 2B Gauss'u öğrenilmiş opaklıkla çarparak ver" (§3, (3) altı) ifadelerinin işlemidir.

**Yarıçap.** 2×2 simetrik matrisin öz değerleri `λ_(±) = (Σ′_11 + Σ′_22)/2 ± √((((Σ′_11 − Σ′_22)/2))^2 + Σ′_12^2)` (karakteristik denklemin kökleri). Leke *r* = 3√(*λ*₊) yarıçaplı çemberle sınırlanır. İki boyutlu Gauss'ta *d*ᵀΣ⁻¹*d* ∼ *χ*₂², `P(χ_2^2 ≤ 9) = 1 − e^(−4,5) = 0,9889`; makale "%99 güven aralığı" der (§6). Bu çember hangi döşemelere değeceğini belirler.

#### 5. Alfa birleştirme: NeRF ile aynı model (§3, (1)-(3), §6)

Makalenin (2)'si NeRF'in ayrık biçimidir: *C* = Σᵢ *T*ᵢ*α*ᵢ*c*ᵢ, *α*ᵢ = 1 − exp(−*σ*ᵢ*δ*ᵢ), \(T\_i=\prod\_{j

**Adım 1 (denklik).** Her *α*ᵢ için *σ*ᵢ*δ*ᵢ: = −ln(1 − *α*ᵢ) tanımla. O zaman `1 − e^(−σ_iδ_i) = α_i` ve \(\exp(-\sum\_{j

**Fark nerede?** NeRF sürekli bir alanı rastgele örnekler (gürültü, pahalı); Gauss'lar kesikli, yapısız bir kümedir ve toplam, sıralı bir listedir. Geometri doğrudan oluşturulur, yok edilir, taşınır.

**Adım 2 (sıralama).** Formül sıraya duyarlıdır: ters sırada çıktı 5'te en büyük renk farkı 0,580 (ortalama 0,0465). Makale piksel başına sıralamadan kaçınır: ekranı 16×16 döşemeye böler, her Gauss'u değdiği her döşeme için çoğaltır, anahtarı (döşeme no, görünüm derinliği) olan tek bir GPU radix sıralaması yapar (§6). Derinlik Gauss merkezinindir; bu yüzden birleştirme bazı konfigürasyonlarda yaklaşıktır ve Gauss'lar piksel boyuna indikçe fark ihmal edilir.

**Adım 3 (döşeme ve erken sonlandırma).** Her döşeme için bir iş parçacığı bloğu, listesini önden arkaya gezer. Piksel *α* doygunluğuna (*T* → 0) varınca durur; döşemedeki bütün pikseller doyunca döşeme biter. Makale Ek C'de sayısal kararlılık için: `α< 1/255` olan güncellemeyi atla, *α*'yı 0,99'a kırp, birikmiş opaklık 0,9999'u aşmadan önce dur (`T< 10^(−4)`). Çıktı 5: bu kurallarla 300 Gauss'luk sahnede piksel başına ortalama 8,2 Gauss işlenir (en çok 28), tam birleştirmeye göre en büyük renk farkı 9,1·10⁻³.

**Adım 4 (geri geçiş).** Gradyan için ara geçirgenlikler gerekir. Makale her piksel için uzun liste saklamaz: ileri geçişte yalnız son birikmiş değeri tutar, geri geçişte döşeme listesini arkadan öne gezer ve her adımda o Gauss'un *α*'sına bölerek önceki geçirgenliği geri kazanır (§6). *α* ≥ 1/255 ve *α* ≤ 0,99 koşulları bölmenin kararlı kalması içindir (Ek C). Bu yüzden gradyan alan Gauss sayısına sert sınır yoktur.

#### 6. Küresel harmonikler: yöne bağlı renk (§5)

**Sorun.** Parlak yüzeylerin rengi bakış yönüne göre değişir. Gauss başına tek renk bunu veremez. Çözüm: renk, birim küre üzerindeki bir fonksiyondur ve küresel harmonik (spherical harmonics, SH) tabanında açılır:

![Formül: c(d)=\sum_{l=0}^{3}\sum_{m=-l}^{l}k_{lm}\,Y_{lm}(d),\qquad d=\frac{\mu-C}{\|\mu-C\|},\ C=-W^\top t.](gorsel/k2-form-11.png)

*l*. derecede 2*l* + 1 taban vardır: derece 0-3 için 1 + 3 + 5 + 7 = 16 taban, kanal başına 16 katsayı, RGB için 48. (Referans uygulama *c* = max(0, Σ *k*ₗₘ*Y*ₗₘ + 0,5) kullanır: 0,5 kayması ve alttan kırpma. Bu da makale metninde yazılı değildir; çıktıdaki hesaplar bu kuralı kullanır.)

**Adım 1 (dik taban).** *Y*ₗₘ birim küre üzerinde diktir ve birim normludur: `∫_(S^2) Y_lm Y_(l′m′)dΩ = δ_(ll′) δ_(mm′)`. Derece 0: *Y*₀₀ = 1/(2√*π*) = 0,282095 (sabit fonksiyon: ∫ *Y*₀₀² = 1/4*π*·4*π* = 1). Kod sabitleri ve Gram matrisini (16×16 integral) Gauss-Legendre ve düzgün *φ* ızgarasıyla hesaplar; birim matristen en büyük sapma 2,2·10⁻¹⁴ (çıktı 6). Sabit ve işaret hatası olsaydı bu sapma büyük çıkardı.

**Adım 2 (katsayı ve yaklaşıklık hatası).** Taban dik olduğundan bir *f* fonksiyonunun katsayısı *k*ₗₘ = ∫ *fY*ₗₘ *d*Ω'dır (iç çarpım). Derece *L*'ye kırpılınca kalan hata `∫(f − f_L)^2 dΩ = Σ_(l>L) Σ_m k_lm^2` (Parseval). Küre ortalaması için 4*π*'ye bölünür. Çıktı 6'da parlak bir lob (`0,35 e^(6(d·n−1))`) ve doğrusal bir terim için RMSE: derece 0: 0,0951; 1: 0,0498; 2: 0,0322; 3: 0,0178. Derece arttıkça hata düşer ama yavaş: keskin lobları SH ile yakalamak pahalıdır.

**Adım 3 (eğitimde).** SH katsayıları açı bilgisinin eksik olduğu çekimlerde bozulabilir. Makale (§7.1) yalnız sıfırıncı dereceyi eniyiler, sonra her 1000 adımda bir derece ekler (4 dereceye kadar).

#### 7. Yoğunluk denetimi ve kayıp (§5.1-5.2, (7))

Başlangıç: SfM'nin seyrek noktaları (Ders 6.6), her biri izotropik bir Gauss. Isınma sonrası her 100 adımda:

- **Budama.** `α< ε_α` olan (neredeyse saydam) Gauss silinir. Çok büyük (dünya uzayında) ve görünüm uzayında büyük ayak izi olan Gauss'lar da periyodik silinir.
- **Seçim.** Görünüm-uzayı konum gradyanının ortalama büyüklüğü *τ*ₚₒₛ = 0,0002'yi aşan Gauss'lar çoğaltılır. Neden: eksik kurulmuş (az kaplanmış) ve fazla kurulmuş (tek büyük leke) bölgelerin ikisinde de eniyileme Gauss'u oynatmaya çalışır, gradyan büyür.
- **Klon.** Küçük Gauss ve eksik kaplama: aynı boyda bir kopya, konum gradyanı yönünde kaydırılmış. Toplam hacim ve Gauss sayısı artar.
- **Bölme.** Büyük Gauss ve yüksek varyans: iki yeni Gauss, ölçek *ϕ* = 1,6'ya bölünür, yeni konumlar orijinal Gauss olasılık yoğunluğu gibi kullanılarak örneklenir. Hacim: iki yavrunun hacmi 2/*ϕ*³ = 0,488 kat (çıktı 7); makale "toplam hacmi korur" der, bu nitel bir ifadedir, kesin korunum değil (ölçek her üç eksende bölündüğünde hacim ata hacminin yaklaşık yarısıdır).
- **Opaklık sıfırlama.** Her *N* = 3000 adımda *α* sıfıra yakın bir değere çekilir; eniyileme gerekenlerin opaklığını geri artırır, gerekmeyenler yukarıdaki budamayla silinir. Kamera önündeki yüzer lekeleri (floater) sınırlar. Sigmoid parametrelemede *dα*/*dô* = *α*(1 − *α*): *α* = 0,5 için 0,25, *α* = 0,01 için 0,0099 (çıktı 7); sıfırlama gradyanı da küçültür, yeniden büyütme yavaştır.

**Kayıp (7).**

![Formül: \mathcal L=(1-\lambda)\,\mathcal L_1+\lambda\,\mathcal L_{\text{D-SSIM}},\qquad\lambda=0{,}2.\qquad(7)](gorsel/k2-form-12.png)

ℒ1 piksel başına mutlak farkın ortalamasıdır. ℒD-SSIM için bu derste (1 − SSIM)/2 alınır (makale metni tanımı yazmaz; bu uygulamada yaygın tanımdır). SSIM yerel pencerede `((2μ_a μ_b + C_1)(2σ_ab + C_2))/((μ_a^2 + μ_b^2 + C_1)(σ_a^2 + σ_b^2 + C_2))`'dir (*C*₁ = 0,01², *C*₂ = 0,03², 11×11, *σ* = 1,5 Gauss penceresi). Özdeş görüntüde SSIM = 1, kayıp 0. Ayrıca makale (§7.1) 4 kat küçük çözünürlükle başlar, 250 ve 500. adımlarda iki kez yükseltir ve yalnız konum için üstel öğrenme oranı sönümü kullanır (§5.1).

#### 8. Sınırlar ve ilişkili işler

- Hat 3B'de yüzey değil hacim leke temsili verir; derinlik belirsizdir. 2D Gaussian Splatting (2024) yassı 2B diskle yüzey doğruluğunu iyileştirir; bu ders kaynak notlarında yalnız adıyla anılır, ayrıntı doğrulanmadı.
- gsplat kütüphanesi bu hattın CUDA gerçeklemesidir; bu makinede kurulu değildir (derleme gerekir), çalıştırılmadı. Konu 3'te sıfırdan 2B sürümü yazılır.
- Gauss sayısı sahneyle büyür; bellek sınırlayıcıdır. Bölüm 7'deki budama ve opaklık sıfırlama bunu denetler.

### Elle örnek

Her ara sayı kodla doğrulanır (kod bölümü; çıktı 1-6).

![Türetme kartı: ](gorsel/k2-tur-01.png)

*Türetme kartı:  (adımlar numaralı).*

### Kod

Dosya: `asama-6/kod/0028_gauss_izdusum.py`. Kamera: Aşama 4, Ders 6.1'deki `K_kur` işlevi dosyanın gövdesi çalıştırılmadan alınır (`ast` ile yalnız işlev tanımları). Betik yalnız CPU'da, float64 ile koşar (NumPy ve otomatik türev için PyTorch); 64×64 sahne **gerçek fotoğraf değil, rastgele üretilmiş 300 Gauss'tur**. Gerçek veri ve eğitim Konu 3'te (2B) yapılır. `gsplat` bu makinede kurulu değil; hiçbir sayı ondan gelmez.

```
python araclar/gpu_calistir.py asama-5/.venv-gpu/Scripts/python.exe -X utf8 asama-6/kod/0028_gauss_izdusum.py > asama-6/kod/cikti/0028_cikti.txt
```

#### Kovaryans ve kuaterniyon (Bölüm 2)

```
def kuat_R(q):
    """Kuaterniyon (r, i, j, k) -> dönme matrisi (makale Ek A, (10)). q önce birim uzunluğa getirilir."""
    r, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - r * z), 2 * (x * z + r * y)],
                     [2 * (x * y + r * z), 1 - 2 * (x * x + z * z), 2 * (y * z - r * x)],
                     [2 * (x * z - r * y), 2 * (y * z + r * x), 1 - 2 * (x * x + y * y)]])
```

#### İzdüşüm, Jacobian ve konik (Bölüm 3-4)

```
def kovaryans(q, s):
    """Σ = R S S^T R^T (makale (6))."""
    R = kuat_R(q)
    M = R * np.asarray(s)[None, :]          # M = R S
    return M @ M.T


def jacobian(mu_k, fx, fy):
    """Kamera koordinatındaki ortalamada perspektif izdüşümün Jacobian'ı (2x3)."""
    x, y, z = mu_k
    return np.array([[fx / z, 0.0, -fx * x / z ** 2],
                     [0.0, fy / z, -fy * y / z ** 2]])


def izdusum_cov(Sigma, W, mu_k, fx, fy):
    """Σ' = J W Σ W^T J^T (makale (5)), 2x2."""
    J = jacobian(mu_k, fx, fy)
    U = J @ W
    return U @ Sigma @ U.T


def konik(S2):
    """2x2 kovaryansın tersi: (a, b, c) = (Σ'^-1)_11, _12, _22."""
    det = S2[0, 0] * S2[1, 1] - S2[0, 1] ** 2
    return S2[1, 1] / det, -S2[0, 1] / det, S2[0, 0] / det, det
```

#### Monte Carlo karşılaştırması (Bölüm 3, Adım 6)

```
def piksel(Xk):
    return np.stack([FX * Xk[..., 0] / Xk[..., 2], FY * Xk[..., 1] / Xk[..., 2]], -1)


def mc_cov(Sigma, N, tohum):
    r = np.random.default_rng(tohum)
    L = np.linalg.cholesky(Sigma)
    Xw = mu_w + r.standard_normal((N, 3)) @ L.T       # N(μ, Σ) örnekleri (dünya)
    uv = piksel(Xw @ W2.T + t2)
    return np.cov(uv.T), uv.mean(0)
```

#### Ek A türevlerinin sınanması

```
Ut = torch.tensor(U, dtype=torch.float64)
Sg_t = torch.tensor(Sig1, dtype=torch.float64, requires_grad=True)
f_S2 = lambda S: (Ut @ S @ Ut.T)
Jac = torch.autograd.functional.jacobian(f_S2, Sg_t)                # (2,2,3,3): dΣ'_ab / dΣ_ij
formul = np.zeros((2, 2, 3, 3))
for aa in range(2):
    for bb in range(2):
        for i in range(3):
            for j in range(3):
                formul[aa, bb, i, j] = U[aa, i] * U[bb, j]           # Ek A: U_ai U_bj
print(f"dΣ'/dΣ: Ek A formülü ile otomatik türev arasındaki en büyük fark = {np.abs(Jac.numpy() - formul).max():.2e}")

R1t = torch.tensor(R1, dtype=torch.float64)
st = torch.tensor(s1, dtype=torch.float64, requires_grad=True)
f_Ss = lambda s: (R1t * s[None, :]) @ (R1t * s[None, :]).T
Js = torch.autograd.functional.jacobian(f_Ss, st)                   # (3,3,3): dΣ_ij / ds_k
formul_s = np.zeros((3, 3, 3))
for k in range(3):
    formul_s[:, :, k] = 2 * s1[k] * np.outer(R1[:, k], R1[:, k])    # Σ = Σ_k s_k^2 r_k r_k^T
print(f"dΣ/ds_k = 2 s_k r_k r_k^T: otomatik türevle en büyük fark = {np.abs(Js.numpy() - formul_s).max():.2e}")
```

#### Önden arkaya birleştirme, erken sonlandırma ve kurallar (Bölüm 5)

```
def goruntule(durdur=True, esik=True, siralama=None):
    """Önden arkaya birleştirme. durdur: T < 1e-4 olunca piksel durur (kalan Gauss'lar atlanır); esik: α < 1/255 atlanır,
    α <= 0.99 kırpılır."""
    C = np.zeros((GENIS, GENIS, 3))
    T = np.ones((GENIS, GENIS))
    sayac = np.zeros((GENIS, GENIS), int)                       # pikselin işlediği Gauss sayısı
    for i in (sira if siralama is None else siralama):
        a_, b_, c_, _ = konik(S2_hepsi[i])
        dx, dy = px - uv_mu_hepsi[i, 0], py - uv_mu_hepsi[i, 1]
        G = np.exp(-0.5 * (a_ * dx * dx + 2 * b_ * dx * dy + c_ * dy * dy))
        alfa = opak[i] * G
        if esik:
            alfa = np.minimum(alfa, 0.99)
            gecerli = alfa >= 1.0 / 255.0
        else:
            gecerli = np.ones_like(alfa, bool)
        if durdur:
            gecerli &= T > 1e-4
        alfa = np.where(gecerli, alfa, 0.0)
        C += (T * alfa)[..., None] * renk[i][None, None, :]
        T = T * (1 - alfa)
        sayac += gecerli
    return C, T, sayac
```

#### Küresel harmonikler (Bölüm 6)

```
def sh_taban(d):
    """d (…,3) birim yönler -> (…,16) gerçek SH tabanı (derece 0-3), sıra Ders'teki tablo."""
    x, y, z = d[..., 0], d[..., 1], d[..., 2]
    xx, yy, zz = x * x, y * y, z * z
    B = [C0 + 0 * x, -C1 * y, C1 * z, -C1 * x,
         C2[0] * x * y, C2[1] * y * z, C2[2] * (2 * zz - xx - yy), C2[3] * x * z, C2[4] * (xx - yy),
         C3[0] * y * (3 * xx - yy), C3[1] * x * y * z, C3[2] * y * (4 * zz - xx - yy), C3[3] * z * (2 * zz - 3 * xx - 3 * yy),
         C3[4] * x * (4 * zz - xx - yy), C3[5] * z * (xx - yy), C3[6] * x * (xx - 3 * yy)]
    return np.stack(B, -1)
```

#### Çıktı (dosyadaki gerçek çıktı)

Çıktı 1: kamera, kovaryans, pozitif yarı tanımlılık.

```
kamera (Aşama 4, K_kur): K =
[[500.   0. 320.]
 [  0. 500. 240.]
 [  0.   0.   1.]]

=== 1. Kovaryans Σ = R S S^T R^T ===
q = [0.965926 0.       0.       0.258819], ||q|| = 1.000000
R =
[[ 0.866025 -0.5       0.      ]
 [ 0.5       0.866025  0.      ]
 [ 0.        0.        1.      ]]
s = [0.2  0.1  0.05], s^2 = [0.04   0.01   0.0025]
Σ =
[[0.0325  0.01299 0.     ]
 [0.01299 0.0175  0.     ]
 [0.      0.      0.0025 ]]
elle: Σ11 = 0.04 cos^2 + 0.01 sin^2 = 0.032500; Σ12 = 0.03 cos sin = 0.012990
Σ öz değerleri = [0.0025 0.01   0.04  ] (beklenen s^2 sıralı: [0.0025 0.01   0.04  ])
100000 rastgele (q, s): en küçük öz değer / en büyük s^2 = 2.779e-09 (>= 0); max |R R^T - I| = 2.11e-15
doğrudan Σ: adım sonrası öz değerler = [-0.1    0.001  2.1  ] (negatif: geçersiz kovaryans)
s = (-0.5, 1.3, ...) adımı: öz değerler = [0.001 0.25  1.69 ] (hep >= 0)
q normalize edilmezse (q -> 2q): ||R R^T - I||_max = 3.215; normalize edilirse 7.44e-18
```

Çıktı 2: Jacobian, Σ′, Monte Carlo karşılaştırması ve iki tipik hata.

```
=== 2. Perspektif izdüşüm: Jacobian ve Σ' = J W Σ W^T J^T ===
μ_k = [ 0.5  -0.25  4.  ], fx = fy = 500.0
J =
[[125.       0.     -15.625 ]
 [  0.     125.       7.8125]]
elle: fx/z = 125.000; -fx x/z^2 = -15.6250; -fy y/z^2 = 7.8125
Σ' (2x2) =
[[508.422852 202.669528]
 [202.669528 273.590088]]
elle: Σ'11 = 125^2 Σ11 + J13^2 Σ33 = 507.8125 + 0.610352 = 508.4229
      Σ'22 = 125^2 Σ22 + J23^2 Σ33 = 273.4375 + 0.152588 = 273.5901
      Σ'12 = 125^2 Σ12 + J13 J23 Σ33 = 202.9747 + -0.305176 = 202.6695
3x3 Σ' sol üst 2x2 blok ile fark: 0.00e+00
piksel standart sapmaları: sqrt(Σ'11) = 22.5482, sqrt(Σ'22) = 16.5406; korelasyon = 0.5434

rastgele görünüm: μ_k = [1.636944 0.703211 3.353197]
Monte Carlo N = 4000000 (tohum 1); göreli MC gürültüsü ~ sqrt(2/N) = 7.1e-04
 ölçek f  maks s/z    göreli kovaryans hatası     ortalama kayması
   2.000    0.1193                    1.866e-02               3.1572 px
   1.000    0.0596                    4.229e-03               0.7997 px
   0.500    0.0298                    7.474e-04               0.2073 px
   0.250    0.0149                    4.211e-04               0.0556 px
   0.125    0.0075                    5.811e-04               0.0158 px
hata: W unutulursa (Σ' = J Σ J^T) göreli hata = 0.196; doğru formül 4.212e-03
hata: J kamera yerine dünya koordinatındaki μ ile kurulursa göreli hata = 0.301
(f = 2 için hata doğrusallaştırma yaklaşıklığıdır; f küçüldükçe ~f^2 azalır, MC gürültü tabanına (~7e-4) kadar)
```

Çıktı 3: düşük geçiren genişletme, konik, yarıçap.

```
=== 3. Düşük geçiren genişletme (+0.3), konik biçim, 3σ yarıçapı ===
Σ' + 0.3 I = [[508.7228515625001, 202.66952823072782], [202.66952823072782, 273.890087890625]]; det = 98259.2089
konik (a, b, c) = (2.787424e-03, -2.062601e-03, 5.177355e-03); a c - b^2 = 1.017716e-05; 1/det = 1.017716e-05
piksel farkı d = [ 3. -2.]: d^T Σ'^-1 d = 0.070547; a dx^2 + 2 b dx dy + c dy^2 = 0.070547
G(d) = 0.965341; opaklık 0.8 ile α = 0.8 G = 0.772273
3σ çemberi (r = 3 sqrt(λmax)) 2B Gauss kütlesinin 1 - exp(-4.5) = 0.988891 kadarını kapsar
öz değerler = [157.081056 625.531883]; formül λmax = 625.531883; 3σ yarıçapı = 75.032 piksel
küçük Gauss s = 0.001: Σ' = [[0.015869140625, -0.0001220703125], [-0.0001220703125, 0.01568603515625]]; +0.3 sonrası [[0.315869140625, -0.0001220703125], [-0.0001220703125, 0.31568603515625]]
  genişletmesiz : dört piksel merkezinin ortasındaki Gauss, en yakın piksel değeri exp(-d^T Σ'^-1 d / 2) = 1.160e-07; alan 2π sqrt(det) = 0.0991 piksel^2
  0.3 ile       : dört piksel merkezinin ortasındaki Gauss, en yakın piksel değeri exp(-d^T Σ'^-1 d / 2) = 4.529e-01; alan 2π sqrt(det) = 1.9841 piksel^2
```

Çıktı 4: Ek A türevleri.

```
=== 4. Ek A: dΣ'/dΣ ve dΣ/ds ===
dΣ'/dΣ: Ek A formülü ile otomatik türev arasındaki en büyük fark = 0.00e+00
dΣ/ds_k = 2 s_k r_k r_k^T: otomatik türevle en büyük fark = 0.00e+00
L = log det(Σ' + 0.3 I) = 11.495364
dL/d(q, s) otomatik türev = [-0.001733  0.261624  0.367786  0.006466  9.991514 19.894179  0.150009]
dL/d(q, s) sonlu fark     = [-0.001733  0.261624  0.367786  0.006466  9.991514 19.894179  0.150009]
en büyük göreli fark = 3.35e-11
```

Çıktı 5: alfa birleştirme, NeRF denkliği, 300 Gauss'luk sahne, döşeme.

```
=== 5. Önden arkaya alfa birleştirme = NeRF ayrık formülü ===
  Gauss 1: α = 0.30, T = 1.0000, ağırlık T α = 0.3000
  Gauss 2: α = 0.50, T = 0.7000, ağırlık T α = 0.3500
  Gauss 3: α = 0.20, T = 0.3500, ağırlık T α = 0.0700
önden arkaya Ĉ = [0.3  0.35 0.07]; kalan geçirgenlik T_4 = 0.2800
σδ = -ln(1-α) = [0.356675 0.693147 0.223144]; NeRF (3): T = [1.   0.7  0.35], Ĉ = [0.3  0.35 0.07]; fark = 5.55e-17
arkadan öne 'over' Ĉ = [0.3  0.35 0.07]; fark = 0.00e+00

sahne: 300 Gauss, 64x64, fx = 70.0; derinlik aralığı [2.91, 5.99]
Σ' köşegen aralığı (0.3 dahil): [0.837, 25.787] piksel^2
eşiksiz tam birleştirme: ortalama kalan geçirgenlik = 0.4813, min T = 5.821e-04
resmî kural (α < 1/255 atla, α <= 0.99, T < 1e-4 dur): max |ΔC| = 9.11e-03, ort |ΔC| = 8.42e-04
piksel başına işlenen Gauss: eşiksiz ort = 300.0 (en çok 300), kurallı ort = 8.2 (en çok 28)
hata: derinlik sırası ters çevrilirse max |ΔC| = 0.580, ort |ΔC| = 0.0465
NeRF (3) ile aynı sahne: max |C_splat - C_nerf| = 9.99e-16
döşeme: 4x4 = 16 döşeme (16x16 piksel); 3σ kutusu görüntüye değen Gauss = 297/300; sıralanacak (Gauss, döşeme) örneği = 933; Gauss başına ort 3.14 döşeme
3σ yarıçapı: ort 6.92, ortanca 6.29, en büyük 18.51 piksel
```

Çıktı 6: küresel harmonikler.

```
=== 6. Küresel harmonikler (derece 0-3) ===
küre ağırlıklarının toplamı = 12.5663706144 (4π = 12.5663706144)
Gram matrisi ∫ Y_a Y_b dΩ ile birim matris arasındaki en büyük fark = 2.19e-14
Y_00 = 0.2820947918 = 1/(2 sqrt(π)) = 0.2820947918
  derece 0: katsayı sayısı/kanal =  1, RMSE (küre ortalaması) = 0.09513
  derece 1: katsayı sayısı/kanal =  4, RMSE (küre ortalaması) = 0.04981
  derece 2: katsayı sayısı/kanal =  9, RMSE (küre ortalaması) = 0.03215
  derece 3: katsayı sayısı/kanal = 16, RMSE (küre ortalaması) = 0.01777
Gauss başına parametre: μ 3 + ölçek 3 + kuaterniyon 4 + opaklık 1 + SH 3x16 = 59
bir Gauss, üç bakış yönü (SH katsayısı rastgele, seed 7):
  d = [0. 0. 1.]: RGB = [0.207479 0.858725 0.773688]
  d = [1. 0. 0.]: RGB = [0.494347 1.130394 0.890285]
  d = [ 0.  0. -1.]: RGB = [0.487285 0.644582 0.457304]
elle SH, d = [0. 0. 1.]: Y = [0.282095, 0.488603, 0.630783, 0.746353]; c = 0.5 + Σ k Y = 1.227188
elle SH, d = [ 0.  0. -1.]: Y = [0.282095, -0.488603, 0.630783, -0.746353]; c = 0.5 + Σ k Y = 0.589315
  yalnız derece 0: RGB = [0.392053 0.87121  0.73318 ] (her yönde aynı)
```

Çıktı 7: yoğunluk denetimi ve kayıp.

```
=== 7. Uyarlanır yoğunluk ve kayıp ===
bölme: ölçek /1.6: iki yavru hacmi / ata hacmi = 2/1.6^3 = 0.4883; klon: iki Gauss = 2.0000 kat hacim
  ata s = [0.2  0.1  0.05], yavru s = [0.125   0.0625  0.03125]; yavru ortalamaları ata Gauss'tan örneklenir:
  yavru ortalamaları = [[0.3679319270614595, -0.13646170393337723, 4.020904942336289], [-0.10235612137721221, -0.09112908469813318, 3.9892201418455118]]
  opaklık α = 0.90: ρ = logit α = +2.1972; dα/dρ = α(1-α) = 0.0900
  opaklık α = 0.50: ρ = logit α = +0.0000; dα/dρ = α(1-α) = 0.2500
  opaklık α = 0.01: ρ = logit α = -4.5951; dα/dρ = α(1-α) = 0.0099
gürültülü kopya (σ = 0.05): L1 = 0.02229; SSIM = 0.81330; D-SSIM = (1 - SSIM)/2 = 0.09335
L = (1 - λ) L1 + λ L_D-SSIM = 0.03650 (λ = 0.2)
özdeş görüntüde SSIM = 1.00000

şekiller: ['0028_izdusum_mc.png', '0028_render_sh.png']
toplam süre 7 sn
```

#### Çıktıyı okuma

- **PSD.** 10⁵ rastgele (*q*, *s*) için en küçük öz değer / en büyük *s*² = 2,8·10⁻⁹ ≥ 0 ve max |*RR*ᵀ − *I*| = 2,1·10⁻¹⁵. Doğrudan Σ adımı −0,1 öz değer verdi.
- **Formül ve Monte Carlo.** Σ′ formülü, 4·10⁶ örnekli doğrusal olmayan izdüşümle *f* = 1'de %0,42 içinde uyuşur; hata *f* ile ≈ *f*² azalır (Şekil 3).
- **Türevler.** *d*Σ′/*d*Σ ve *d*Σ/*ds* formülleri otomatik türevle birebir (fark 0); log det kaybında gradyan sonlu farkla 3,35·10⁻¹¹.
- **NeRF denkliği.** 300 Gauss'luk sahnede splatting ile NeRF formülü arasında en büyük fark 9,99·10⁻¹⁶.
- **Kurallar yaklaşıklıktır.** `α< 1/255` atlama ve `T< 10^(−4)` durma renk hatası ekler (9,1·10⁻³); karşılığında piksel başına işlem 300'den 8,2'ye iner.

![Sol: izdüşürülen Monte Carlo noktaları ve Σ' elipsi; sağ: göreli hata ölçek çarpanına karşı log-log](gorsel/k2-sek-03.png)

*Şekil 3. Sol: 4000 örnek nokta ve Σ′ elipsi (1σ ve 2σ, *f* = 1, rastgele görünüm). Sağ: göreli kovaryans hatası ölçek çarpanına karşı; *f* = 2 → 1 arasında ≈ *f*² eğimi, *f* ≤ 0,5'te Monte Carlo gürültü tabanı (çıktı 2).*

![Sol: 300 Gauss'tan 64x64 splat görüntüsü; orta: piksel başına işlenen Gauss sayısı; sağ: SH derecesine karşı yaklaşıklık hatası](gorsel/k2-sek-04.png)

*Şekil 4. Sol: rastgele 300 Gauss'un önden arkaya birleştirmesi (SH rengi, 0,3 genişletme). Orta: erken sonlandırmayla piksel başına işlenen Gauss (ortalama 8,2, en çok 28); boş kenarlarda sıfır. Sağ: parlak lobun SH derecesine göre RMSE'si (çıktı 6).*

### Sık yapılan hatalar

**Hata 1: W'yi unutmak (Σ′ = JΣJᵀ).** Belirti: elips yanlış yöne bakar; kamera dönünce lekeler eğilmez. Ölçü (çıktı 2, rastgele görünüm): Monte Carlo'ya göre göreli hata 0,196; doğru formülde 4,2·10⁻³. Çare: önce Σₖ = *W*Σ*W*ᵀ, ya da *U* = *JW* ile *U*Σ*U*ᵀ.

**Hata 2: Jacobian'ı dünya koordinatındaki ortalamada kurmak.** Belirti: *z* yanlış, ölçek yanlış. *J* yalnız kamera koordinatındaki (*x*, *y*, *z*) ile kurulur. Ölçü: aynı görünümde göreli hata 0,301. Çare: *μ*ₖ = *Wμ* + *t* hesapla, *J*'yi onunla kur.

**Hata 3: Doğrudan Σ eniyilemek ya da q'yu normalize etmemek.** Belirti: negatif öz değer, det ≤ 0, Σ′⁻¹ patlar; ya da *R* dik değil, elips kayar. Ölçü: Σ = diag(1, 1, 10⁻³) ve Σ12 += 1,1 ile öz değerler (−0,1; 0,001; 2,1); *q* → 2*q* ile max |*RR*ᵀ − *I*| = 3,215. Çare: *s* = exp(*ŝ*), *q*'yu her kullanımda normalize et.

**Hata 4: Küçük Gauss'ta düşük geçiren genişletmeyi bırakmak.** Belirti: ince detay titrer, kaybolur; kayıp gradyanı sıfıra yakın. Ölçü: *s* = 0,001 için iki piksel arasındaki Gauss'ta pikselin gördüğü değer 1,16·10⁻⁷; +0,3 ile 0,453. Çare: Σ′ ← Σ′ + 0,3*I*. Bedeli: en küçük leke ekranda ≈1 pikseldir (alan 0,099 → 1,984).

**Hata 5: Derinlik sırasını ters kullanmak.** Belirti: arkadaki leke öndekini örter, renkler sızar. Ölçü (çıktı 5): sıra ters çevrilince en büyük renk farkı 0,580, ortalama 0,0465 (aynı sahne, aynı *α*'lar). Çare: önden arkaya formülde en yakın Gauss ilk; sıralama anahtarı görünüm *z*'si.

**Hata 6: SH'de yön işaretini ters almak.** Belirti: parlama kamera yerine arkada görünür. Yön *d* = (*μ* − *C*)/‖*μ* − *C*‖ (kameradan Gauss'a). Ölçü: aynı katsayılarla *d* = (0, 0, 1) için *c* = 1,227188, *d* = (0, 0, −1) için 0,589315; tek dereceler işaret çevirir. Çare: *C* = −*W*ᵀ*t* ile kamera merkezini dünya koordinatında hesapla.

**Hata 7: "Bölme hacmi korur" diye ϕ'yi yanlış okumak.** Belirti: bölünen sahnede Gauss'lar sönük kalır. Ölçü: *ϕ* = 1,6 ve iki yavru için toplam hacim 2/1,6³ = 0,488; klonda 2,0. Makalenin "korur" ifadesi nitel; hacmi tam korumak istersen `ϕ = 2^(1/3) = 1,26` olmalıdır (kendi hesabın; makalenin değeri 1,6).

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** *μ*ₖ = (0,5; − 0,25; 4), *f*ₓ = 500. Jacobian'ın *J*₁₃ = ∂*u*/∂*z* girdisi kaçtır?

a) −15,625

b) 15,625

c) −3,90625

d) 125

**Soru 2.** Önden arkaya iki Gauss: *α* = (0,4; 0,5), gri renkler *c* = (1; 0,2). Piksel rengi kaçtır?

a) 0,50

b) 0,46

c) 0,30

d) 0,52

**Soru 3.** Derece 3'e kadar SH kullanan bir Gauss'un yalnız renk için saklaması gereken sayı kaçtır (RGB)?

a) 16

b) 27

c) 48

d) 64

**Soru 4.** İzdüşürülmüş Σ′ köşegeni 0,0159 piksel kare olan izotropik bir Gauss'a 0,3*I* eklenirse piksel standart sapması kaç olur?

a) 0,126

b) 0,300

c) 0,316

d) 0,562

**Soru 5.** Bölmede iki yavru, ölçekleri *ϕ* = 1,6'ya bölünerek oluşturulur. Yavruların toplam hacminin atanınkine oranı kaçtır?

a) 0,488

b) 1,000

c) 0,625

d) 0,781

### Kendin yap

1. **İzotropik Gauss.** Σ = 0,01 *I* (*s* = 0,1), *W* = *I*, *μ*ₖ = (0, 0, 5), `f_x = f_y = 400`. Σ′ (genişletmeli) ve 3σ yarıçapını hesapla. **Cevap:**  *J* = `[[80, 0, 0], [0, 80, 0]]` (*x* = *y* = 0 olduğundan üçüncü sütun sıfır). Σ′ = 80²·0,01 *I* = 64 *I*. +0,3: 64,3 *I*. *r* = 3√(64,3) = 3·8,0187 = 24,06 piksel. Genişletme burada %0,5 küçüktür; etkisi küçük Gauss'larda önemlidir.
2. **Üç Gauss, kalan geçirgenlik.** *α* = (0,6; 0,5; 0,4). *T*ᵢ, *w*ᵢ, Σ *w*ᵢ ve *T*₄'ü bul. Dördüncü bir Gauss *α*₄ = 0,5 ile gelirse erken sonlandırma eşiği `T< 10^(−4)` için kaç Gauss gerekir (aynı *α* = 0,5 ile)? **Cevap:**  *T* = (1; 0,4; 0,2); *w* = (0,6; 0,2; 0,08); Σ *w* = 0,88 = 1 − *T*₄, *T*₄ = 0,4·0,5·0,6 = 0,12. Üç Gauss'tan sonra *T* = 0,12; her *α* = 0,5 Gauss *T*'yi yarıya indirir: `0,12·0,5^n< 10^(−4)⇒ n>log_2(1200)=10,2`, yani 11 ek Gauss.
3. **SH ve Parseval.** *f*(*d*) = 1·*Y*₀₀(*d*) + 0,5 *Y*₁₀(*d*) (*Y*₁₀ = *C*₁*z*). Küre üzerinde ∫ *f*²*d*Ω, küre ortalaması ve RMS değerini bul. **Cevap:**  Taban dik ve birim normlu: ∫ *f*²*d*Ω = 1² + 0,5² = 1,25. Küre ortalaması 1,25/(4*π*) = 0,09947. RMS √(0,09947) = 0,3154. Aynı ilkeyle derece *L*'ye kırpmanın küre ortalamalı kare hatası, atılan katsayıların kareleri toplamının 4*π*'ye bölümüdür (Bölüm 6, Adım 2).

## Konu 3: Proje: Sıfırdan 2B Gaussian rasterizasyonu

### Önce hatırla

Ön koşul: [Konu 2](0028-3d-gaussian-splatting.html). Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Konu 2).** Aynı pikselde önden arkaya üç Gauss var; *α* = (0,3; 0,5; 0,2), renkler kırmızı, yeşil, mavi. *T*ᵢ, *w*ᵢ = *T*ᵢ*α*ᵢ ve *Ĉ* nedir?

**Soru 2 (Konu 2).** Σ′ = `[[4, 1], [1, 2]]` için Σ′⁻¹ ve *d* = (1, 1) farkında *G* = exp(−(1/2)*d*ᵀΣ′⁻¹*d*) nedir?

**Soru 3.** Soru 3 (eniyileme): Adam bir parametreyi bir adımda yaklaşık ne kadar oynatır? Gradyanın büyüklüğü bunu etkiler mi?

### Neden gerekli

Konu 2 formülleri verdi ve tek tek sınadı. Bir formülün doğru olması, bütün hattın birlikte öğrenebildiği anlamına gelmez. Bu derste hattı baştan sona yazarsın ve tek bir ölçütle denetlersin: PSNR.

- **2B özel hâl.** Kamera yoktur: *W*, *J*, derinliğe bölme yok. Gauss doğrudan görüntü düzleminde yaşar ve Σ′ kendisi 2×2 kovaryanstır. Geriye makalenin çekirdeği kalır: kısıtlı parametreler, Σ = *RSS*ᵀ*R*ᵀ, alfa birleştirme (3), Adam, uyarlanır yoğunluk (§5.1, §5.2).
- **Yoğun sürüm.** Her piksel için her Gauss'u değerlendiririz: *N*×*P* matris. Basittir ve autograd ile doğrudan türevlenir. Makalenin döşeme tabanlı CUDA rasterleştiricisi (§6) aynı sonucu bellek ve hız için daha akıllı hesaplar.
- **Sınanabilir hata kaynakları.** Sıra, işaret, geçirgenlik ve ölçek hatalarının hepsi bu derste sayıyla gösterilir (Sık yapılan hatalar).
- **Sonraki ders.** Konu 4'teki küçük yeniden görüntüleme kodu bu rasterleştiricinin mantığını kullanır: Gauss merkezleri, *α* ve önden arkaya toplama.

Kaynak: Kerbl ve ark., *3D Gaussian Splatting for Real-Time Radiance Field Rendering*, ACM TOG 42(4), 2023 (arXiv 2308.04079). §4 (4)-(6) Gauss ve kovaryans, §5.1 etkinleştirmeler ve kayıp (7), §5.2 yoğunluk denetimi, §7.1 uygulama, Ek B (Algoritma 1), Ek C (*α* eşikleri). Nokta tabanlı birleştirme: (3).

### Sezgi

Hedef görüntü bir mozaik gibi düşün. Her mozaik taşı yumuşak kenarlı, eğik bir elips lekesidir. Bir leke beş şey bilir: nerede durduğunu, ne kadar geniş ve yassı olduğunu, hangi yöne eğildiğini, rengini ve ne kadar saydam olduğunu. Lekeler üst üste biner; hangisinin önde olduğu sırayla belirlenir. Eğitim, görüntüyü kaybın küçülmesi için bütün lekelerin beşer sayısını birlikte oynatmaktır.

![2B Gauss rasterleştirici hattı: ham parametreler, kısıt, kovaryans ve konik, alfa matrisi, sıralı birleştirme, kayıp; geri akış ve yoğunluk denetimi](gorsel/k3-sek-01.png)

*Şekil 1. Bu dersin hattı. Konu 2'deki izdüşüm basamağı yoktur; Gauss görüntü düzleminde tanımlıdır. Kesikli oklar gradyanın ve yoğunluk denetiminin geri dönüş yolunu gösterir.*

![Yoğunluk denetimi: klon, bölme ve budama; piksel parçalarıyla N x P matris](gorsel/k3-sek-02.png)

*Şekil 2. Üstte yoğunluk denetiminin üç işlemi. Altta yoğun *N*×*P* matrisin piksel parçalarına bölünmesi: her parça için ileri ve geri geçiş ayrı çalışır, gradyanlar parametrelerde birikir.*

### Matematik: adım adım

**Gösterim.** *N*: Gauss sayısı; *P*: bir parçadaki piksel sayısı; *H* = *W* = 128. Gauss *i*: μ*i* ∈ ℝ2 (piksel koordinatı, piksel merkezleri (*x* + 1/2, *y* + 1/2)), *s**i* ∈ ℝ2>0, *θ*ᵢ, renk *c*ᵢ ∈ [0, 1]³, opaklık *o*ᵢ ∈ (0, 1), sıra anahtarı *z*ᵢ. Ham parametreler şapkalıdır: *ŝ*, *ĉ*, *ô*. Piksel *p* için *d* = *p* − *μ*ᵢ.

#### 1. Parametreler ve kısıt dönüşümleri (§5.1)

**Sorun.** Ölçek pozitif, renk ve opaklık [0, 1] aralığında olmalı. Adam bu kısıtları bilmez; ham sayıyı serbestçe oynatır.

**Çözüm.** Makale (§5.1): opaklık için sigmoid, ölçek için üstel etkinleştirme. Renk için de sigmoid kullanırız (kendi seçimimiz; makalede renk SH'dir, 2B projede düz RGB yeterlidir).

![Formül: s=e^{\hat s},\qquad o=\sigma(\hat o)=\frac1{1+e^{-\hat o}},\qquad c=\sigma(\hat c).](gorsel/k3-form-01.png)

**Türevler.** ∂*s*/∂*ŝ* = *s*; ∂*σ*/∂*x̂* = *σ*(1 − *σ*). Opaklık 0,5 iken türev 0,25 (en büyük), 0,99 ya da 0,01 iken 0,0099: doymuş opaklık neredeyse öğrenmez. Dönme açısı *θ* serbesttir (periyodiktir, kısıt gerekmez). *z*ᵢ eğitilmez (Bölüm 4).

**Parametre sayısı.** Gauss başına 2 + 2 + 1 + 3 + 1 = 9 sayı. *N* = 8000 için 72 000 sayı; 128×128×3 = 49 152 piksel değeri. Bu, ilerideki PSNR tablosunu okurken önemlidir (Çıktıyı okuma ve Alıştırma 3).

#### 2. 2×2 kovaryans ve tersi (§4 (6), 2B hâli)

**Adım 1.** Konu 2 (6): Σ = *RSS*ᵀ*R*ᵀ. 2B'de *R* = `[[cos θ, −sin θ], [sin θ, cos θ]]`, *S* = diag(*s*₁, *s*₂). *M* = *RS* için Σ = *MM*ᵀ pozitif yarı tanımlıdır (Konu 2, Bölüm 2).

**Adım 2 (açık girdiler).** *c* = cos *θ*, *σ* = sin *θ* (burada *σ* sigmoid değildir; yalnız bu adımda):

![Formül: \Sigma_{11}=c^2s_1^2+\sigma^2s_2^2,\quad \Sigma_{12}=c\sigma\,(s_1^2-s_2^2),\quad \Sigma_{22}=\sigma^2s_1^2+c^2s_2^2.](gorsel/k3-form-02.png)

Bunu *R* diag(*s*₁², *s*₂²)*R*ᵀ çarpımını açarak bulursun. Kod üç skaleri vektörleştirir; 2×2 matris kurmaz.

**Adım 3 (genişletme).** Konu 2'deki gibi Σ ← Σ + 0,3 *I*. Makale metninde yoktur (Konu 2'de açıklandı); burada iki işe yarar: en küçük leke yaklaşık bir piksel olur ve determinant sıfırlanamaz. Öz değerler *s*ₖ² + 0,3'tür (*I* dönmeyle değişmez):

![Formül: \det\Sigma=(s_1^2+0{,}3)(s_2^2+0{,}3)\ge0{,}09>0.](gorsel/k3-form-03.png)

**Adım 4 (ters).** 2×2 matrisin tersi kapalı biçimdedir. det = Σ₁₁Σ₂₂ − Σ₁₂² olmak üzere

![Formül: \Sigma^{-1}=\frac1{\det}\begin{pmatrix}\Sigma_{22}&-\Sigma_{12}\\-\Sigma_{12}&\Sigma_{11}\end{pmatrix}=\begin{pmatrix}A&B\\B&C\end{pmatrix}.](gorsel/k3-form-04.png)

Doğrulama: ΣΣ⁻¹'in ilk satırı (Σ₁₁Σ₂₂ − Σ₁₂², − Σ₁₁Σ₁₂ + Σ₁₂Σ₁₁)/det = (1, 0). Matris tersi çağrısı (`torch.linalg.inv`) yerine bu üç sayı kullanılır: parçalı hesapta Gauss başına bir kez, *N* boyutunda, ucuz.

#### 3. Piksel ağırlığı *α* (§4 (4), Ek C)

**Adım 1 (ikinci dereceden biçim).** *q*(*p*) = *d*ᵀΣ⁻¹*d* açılırsa

![Formül: q=A\,d_x^2+2B\,d_xd_y+C\,d_y^2.](gorsel/k3-form-05.png)

**Adım 2 (Gauss ve opaklık).** Konu 2 (4): *G* = exp(−(1/2)*q*); önünde 1/(2*π*√(det)) çarpanı yoktur, tepe değeri 1. Piksel katkısı

![Formül: \alpha_i(p)=o_i\,e^{-q_i(p)/2}.](gorsel/k3-form-06.png)

**Adım 3 (sayısal kurallar).** Makale Ek C: `α< 1/255` olan güncellemeler atlanır ve *α* üstten 0,99'a kırpılır. Eşiği *α*·[*α* ≥ 1/255] ile uygularız (gradyan eşik altında sıfırdır). Kırpma log(1 − *α*)'nın sonlu kalması için de gereklidir (Bölüm 4).

#### 4. Önden arkaya birleştirme (§3 (3))

**Tanım.** Gauss'lar *z* artan sırada 1, …, *N* olsun (en yakın önce). Piksel rengi (makale (3); Konu 2 Bölüm 5'te NeRF ayrık formülüyle aynı olduğu gösterildi):

![Formül: \hat C(p)=\sum_{i=1}^{N}c_i\,\alpha_i\prod_{j\lt i}(1-\alpha_j)+T_{N+1}\,c_{\text{arka}},\qquad T_i=\prod_{j\lt i}(1-\alpha_j).](gorsel/k3-form-07.png)

Arka plan rengi *c*ₐᵣₖₐ = 0 (siyah) alınır; son terim sıfırdır ama `T_(N+1)` görüntüde hâlâ boşluğu ölçer.

**Yoğun hesap.** *α* matrisi (*N*, *P*) boyutundadır; satır = Gauss, sütun = piksel. ∏ yerine log uzayında toplam kullanırız:

![Formül: T_i=\exp\Big(\sum_{j\lt i}\log(1-\alpha_j)\Big)=\exp\big(\mathrm{cumsum}(\ell)_i-\ell_i\big),\quad \ell_j=\log(1-\alpha_j).](gorsel/k3-form-08.png)

cumsumᵢ − ℓᵢ "dışlayıcı" kümülatif toplamdır. Neden log? `cumprod`'un geri geçişi sıfır içeren girdilerde yavaş ve kararsızdır; toplam ve exp ise tek geçişte vektörleşir. *α* ≤ 0,99 olduğundan ℓ ≥ log 0,01 = −4,605; kırpma olmasaydı *α* = 1 için ℓ = −∞ ve *T* = nan olurdu (Hata 4).

**Sıra.** Her piksel için doğru sıra, o pikselde ışının Gauss'ları kestiği derinliğe göredir. 2B projede *z*ᵢ sabit bir sayıdır ve bütün görüntü için ortaktır. arg sort süreklilik değildir: sıra gradyan taşımaz. Bu yüzden *z*ᵢ eğitilmez; yavru Gauss ataların *z*'sini alır. Renk ve opaklık, verilen sıraya uyum sağlar. Konu 2'de (3B) derinlik gerçek geometriden gelir; burada sıra bir tasarım parametresidir.

#### 5. Geri geçiş: türevler

PyTorch autograd'ı bu zinciri otomatik türetir. Ama doğru olduğunu bilmek için ana türevleri elle çıkarırız ve koda sınatırız.

**Adım 1 (renge göre).** *Ĉ* = Σⱼ *w*ⱼ*c*ⱼ, *w*ⱼ = *T*ⱼ*α*ⱼ. Doğrudan ∂*Ĉ*/∂*c*ᵢ = *w*ᵢ. Sigmoid üzerinden ∂*c*/∂*ĉ* = *c*(1 − *c*).

**Adım 2 (*α*'ya göre).** *α*ᵢ iki yerde görünür: *j* = *i* teriminin içinde ve *j* > *i* için *T*ⱼ'nin içinde. ∂*T*ⱼ/∂*α*ᵢ = −*T*ⱼ/(1 − *α*ᵢ) (*j* > *i*). Bu yüzden

![Formül: \frac{\partial\hat C}{\partial\alpha_i}=T_i\,c_i-\frac1{1-\alpha_i}\sum_{j>i}T_j\alpha_jc_j.](gorsel/k3-form-09.png)

Yorum: *α*ᵢ artarsa kendi rengi *T*ᵢ*c*ᵢ kadar katkı verir, ama arkadaki bütün katkıları (1 − *α*ᵢ) oranında kısar. Makale Ek C'de aynı birikimli opaklığı geri geçişte *α*'ya bölerek yeniden kurar; bu bölme neden *α* ≤ 0,99 kırpması gerektirir: 1 − *α*ᵢ ≥ 0,01.

**Adım 3 (*μ*'ya göre).** *α* = *oG*, ∂*q*/∂*μ* = −2Σ⁻¹*d* (*d* = *p* − *μ*, Σ⁻¹ simetrik). ∂*G*/∂*μ* = −(1/2)*G*∂*q*/∂*μ*:

![Formül: \frac{\partial\alpha}{\partial\mu}=\alpha\,\Sigma^{-1}d.](gorsel/k3-form-10.png)

**Adım 4 (ölçeğe göre).** *d*(Σ⁻¹) = −Σ⁻¹ *d*Σ Σ⁻¹ ve *dq* = *d*ᵀ*d*(Σ⁻¹) *d* ile *dα* = −(1/2)*α* *dq* = (1/2)*α* (Σ⁻¹*d*)ᵀ*d*Σ (Σ⁻¹*d*). Ayrıca Σ = Σₖ *s*ₖ²*r*ₖ*r*ₖᵀ + 0,3*I* ve `s_k = e^(ŝ_k)` olduğundan ∂Σ/∂*ŝ*ₖ = 2*s*ₖ² *r*ₖ*r*ₖᵀ. Birleşince

![Formül: \frac{\partial\alpha}{\partial\hat s_k}=\alpha\,s_k^2\,\big(r_k^\top\Sigma^{-1}d\big)^2.](gorsel/k3-form-11.png)

Sağ taraf bir karedir; türev her zaman ≥ 0. Ölçeği büyütmek Σ'yı büyütür, *q*'yu küçültür ve *G*'yi her pikselde artırır (merkezde *d* = 0, türev sıfırdır; tepe değeri 1 kalır). Ölçeğin kayıp üzerindeki işareti ∂*Ĉ*/∂*lpha*ᵢ'den gelir (Adım 2).

**Adım 5 (kayıp ve parçalar).** Kayıp *L* = 1/3*HW*∑*p*‖*Ĉ*(*p*) − *C*⋆(*p*)‖1. Piksellerin toplamıdır; parçalara bölünürse `L = Σ_(parça) L_k` ve ∇*L* = Σₖ ∇*L*ₖ. Her parçanın kaybı *bütün görüntünün* normalleştirmesiyle bölünür (3*HW*); parça başına ortalama alınırsa gradyan parça sayısı kadar büyür (Hata 5). Makalenin (7) kaybındaki `L_(D-SSIM)` pencere kullanır ve piksel parçalarına toplanabilir biçimde bölünmez; bu projede *λ* = 0 alınır.

#### 6. Piksel parçaları ve bellek

*α* matrisi *N*×*P* float32'dir. Tek bir tensör 4*NP* bayt tutar: *N* = 2000, *P* = 16384 için 125 MB. Autograd ileri geçişte onlarca ara tensörü saklar (*q*, *α*, ℓ, *T*, *w*, …). Bütün görüntüyü tek seferde işlersek tepe bellek *P* ile artar (ölçüm: çıktı 3). Parçaya bölünce *P* küçülür; her parçadan sonra `backward` çağrılır ve grafik silinir. Sonuç aynıdır (gradyan farkı 10⁻¹⁷ mertebesinde, çıktı 2); yalnız bellek düşer (çıktı 3). Karşılığında parça sayısı kadar kısa çekirdek çalıştırırız.

#### 7. Adam ve parametre grubuna göre öğrenme oranı (§5.1, §7.1)

Makale Adam'ı kullanır (Algoritma 1) ve üstel öğrenme oranı azalmasını yalnız konum için uygular (§5.1). Adam'ın adımı yaklaşık lr kadardır (Önce hatırla, Soru 3). Parametrelerin doğal ölçekleri farklıdır: konum ∼ 10² piksel aralığında, *ŝ* log uzayında ∼ 1, renk *ĉ* ve *ô* lojit uzayında ∼ 1-5. Tek bir oran bir grup için çok küçük ya da çok büyük kalabilir. Bu projede gruplar:

`lr_μ (t) = 0,15 (0,015/0,15)^(t/T)` (üstel azalma), `lr_(ŝ) = lr_θ = 0,01`, `lr_(ĉ) = 0,03`, `lr_(ô) = 0,05`. Değerler kendi ayarımızdır (makale yalnız konum oranının azaldığını söyler); çıktı 4 tek orana karşı etkisini ölçer ve etki küçüktür (Çıktıyı okuma).

#### 8. Yoğunluk denetimi (§5.2, Ek B Algoritma 1)

Makaleye göre ısınmadan sonra her 100 adımda: ortalama konum gradyan büyüklüğü *τ*ₚₒₛ'u aşan Gauss'lar adaydır. Aday *küçükse* (yetersiz kapsama) klonlanır; aday *büyükse* (fazla kapsama) iki yavruya bölünür, ölçek *ϕ* = 1,6'ya bölünür ve yavru ortalamaları ata Gauss'tan örneklenir. Opaklığı `ε_α` altında olan Gauss silinir; çok büyük olanlar da silinir.

- **Gradyan ölçüsü.** Makale *τ*ₚₒₛ = 0,0002 değerini görünüm-uzayı konum gradyanı için verir; birimini yazmaz (kaynak metinde NDC geçmez). Biz piksel birimi kullanırız ve karşılaştırma için NDC'ye çeviririz: `x_ndc = (x − W/2)/(W/2)` olduğundan `∂L/∂x_ndc = (W/2)∂L/∂x`. *τ*ₚₒₛ = 4·10⁻⁶ piksel birimi, 64×4·10⁻⁶ = 2,56·10⁻⁴ NDC'ye denk gelir; makalenin 0,0002 değeriyle aynı mertebededir; birim uyumu bir varsayımdır, eşik kendi seçimimizdir ve çıktıdaki gradyan dağılımına bakılarak yapıldı.
- **Eşikler (kendi seçimimiz).** Bölme: en büyük *s* > 4 piksel; `ε_α = 0,005`; en büyük *s* > 40 piksel budanır; *N* ≤ 8000 üst sınırı (gradyanı en büyük adaylar önce). Klonda yeni Gauss, ortalama gradyanın tersi yönünde 1 piksel kaydırılır.
- **Atlanan.** Makalenin her 3000 adımda opaklığı sıfıra yaklaştırması bu kısa koşuda yok.
- **Adam durumu.** Tensörler yeniden kurulduğu için optimizer yeniden başlar; momentler sıfırlanır (resmî uygulama momentleri kopyalar; burada basit olan seçildi).

2B alan: bölmede iki yavru, ölçek 1/1,6 ile alanın 2/1,6² = 0,781 katını kaplar (3B'de 2/1,6³ = 0,488, Konu 2).

#### 9. Ölçüt: PSNR

Değerler [0, 1] aralığında. MSE = 1/3*HW*∑‖*Ĉ* − *C*⋆‖2; PSNR = 10 log₁₀(1/MSE). MSE = 10⁻³ için 30 dB, 10⁻⁴ için 40 dB. Başvuru: her piksele görüntünün ortalama rengini yazmak 14,94 dB verir (çıktı 5).

### Elle örnek

Her ara sayı kodla doğrulanır (kod bölümü; çıktı 1). Gauss 1: *μ* = (10; 8), *s* = (4; 2), *θ* = 30°, *o* = 0,8. Piksel merkezi *p* = (12,5; 9,5).

![Türetme kartı: ](gorsel/k3-tur-01.png)

*Türetme kartı:  (adımlar numaralı).*

### Kod

Dosya: `asama-6/kod/0029_gauss_2b_rasterizasyon.py`. Konu 2'nin `konik` işlevi dosyanın gövdesi çalıştırılmadan alınır (`ast` ile yalnız işlev tanımı) ve kendi koniğimizle karşılaştırılır. **Hedef gerçek bir fotoğraftır**: Aşama 4'ün `fruits.jpg` örneği, ortadan 480×480 kesilip 128×128'e küçültüldü (LANCZOS). Sahne sentetik değildir. gsplat karşılaştırması isteğe bağlıydı; bu makinede CUDA derleyicisi yok, çalıştırılamadı (çıktı 6). Tohum 0; tek çalıştırma yaklaşık 361 sn (GPU kilidi bekleme süresi hariç).

```
python araclar/gpu_calistir.py asama-5/.venv-gpu/Scripts/python.exe -X utf8 asama-6/kod/0029_gauss_2b_rasterizasyon.py > asama-6/kod/cikti/0029_cikti.txt
```

#### Kısıt, kovaryans, konik, *α* (Bölüm 1-3)

```
def kisitla(P):
    """Ham parametreler -> geçerli nicelikler. s = exp, o = sigmoid, renk = sigmoid, Σ = R S S^T R^T (2x2)."""
    s2 = torch.exp(2 * P["log_s"])                       # (N,2)  s^2
    c, sn = torch.cos(P["theta"]), torch.sin(P["theta"])
    a = c * c * s2[:, 0] + sn * sn * s2[:, 1] + EPS_GENISLET    # Σ11
    b = c * sn * (s2[:, 0] - s2[:, 1])                          # Σ12
    d = sn * sn * s2[:, 0] + c * c * s2[:, 1] + EPS_GENISLET    # Σ22
    det = a * d - b * b
    return dict(mu=P["mu"], S11=a, S12=b, S22=d, det=det,
                A=d / det, B=-b / det, C=a / det,                 # Σ^-1 = [[A,B],[B,C]]
                opak=torch.sigmoid(P["opak"]), renk=torch.sigmoid(P["renk"]))


def alfa_hesapla(K, px):
    """K: (N) Gauss, px: (P,2) piksel merkezleri -> α (N,P) = o exp(-q/2), q = d^T Σ^-1 d."""
    dx = px[None, :, 0] - K["mu"][:, 0:1]
    dy = px[None, :, 1] - K["mu"][:, 1:2]
    q = K["A"][:, None] * dx * dx + 2 * K["B"][:, None] * dx * dy + K["C"][:, None] * dy * dy
    return K["opak"][:, None] * torch.exp(-0.5 * q)
```

#### Önden arkaya birleştirme (Bölüm 4)

```
def birlestir(alfa, renk, bg=0.0):
    """alfa (N,P) önden arkaya sıralı; renk (N,3). Ĉ = Σ T_i α_i c_i + T_N+1 bg  (makale (3)).
    T_i = Π_{j<i}(1-α_j) = exp(Σ_{j<i} log(1-α_j)); α <= 0,99 olduğundan log sonlu."""
    alfa = alfa.clamp(max=ALFA_USTU)
    alfa = alfa * (alfa >= ALFA_ESIK)
    ls = torch.log1p(-alfa)
    T = torch.exp(torch.cumsum(ls, 0) - ls)              # dışlayıcı kümülatif toplam
    w = T * alfa
    Tson = torch.exp(ls.sum(0))
    return w.T @ renk + Tson[:, None] * bg, Tson, T, w
```

#### Piksel parçalarıyla kayıp ve geri geçiş (Bölüm 5-6)

```
def kayip_parca_geri(P, z, px, hedef, parca):
    """Bütün görüntünün L1 kaybı; her piksel parçası için ayrı ileri+geri (bellek = parça boyutu). Gradyanlar P'de birikir."""
    K = sirala(kisitla(P), z)
    n = px.shape[0] * 3
    toplam = 0.0
    parcalar = list(range(0, px.shape[0], parca))
    for j, i in enumerate(parcalar):
        C, _, _, _ = birlestir(alfa_hesapla(K, px[i:i + parca]), K["renk"])
        l = (C - hedef[i:i + parca]).abs().sum() / n
        l.backward(retain_graph=(j < len(parcalar) - 1))
        toplam += l.item()
        del l, C                                              # parça grafiği bir sonraki parçadan önce serbest kalsın
    return toplam
```

#### Yoğunluk denetimi (Bölüm 8)

```
def yogunlastir(P, z, gtop, gvek, gsay, tau_pos, tau_s, nmax, eps_a, smax_ust, g):
    """Klon / bölme / budama. Dönüş: yeni (P, z), sayaçlar."""
    with torch.no_grad():
        N = P["mu"].shape[0]
        gort = gtop / gsay.clamp(min=1)
        smax = torch.exp(P["log_s"]).max(1).values
        aday = gort > tau_pos
        if N + int(aday.sum()) > nmax:                                  # bütçe: en büyük gradyanlılar
            kalan = max(nmax - N, 0)
            sira_ = torch.argsort(gort * aday, descending=True)[:kalan]
            aday = torch.zeros_like(aday); aday[sira_] = True
        bol = aday & (smax > tau_s)
        klon = aday & ~bol
        n_bol, n_klon = int(bol.sum()), int(klon.sum())
        # klon: aynı Gauss, ortalama negatif gradyan yönünde 1 piksel
        yon = -gvek[klon] / gvek[klon].norm(dim=1, keepdim=True).clamp(min=1e-12)
        yeni = {k: [P[k][klon].clone()] for k in P}
        yeni["mu"][0] = P["mu"][klon] + yon
        zy = [z[klon]]
        # bölme: iki yavru, ortalama ata Gauss'tan örneklenir (Σ'nın R diag(s) çarpanı), ölçek / 1,6
        for _ in range(2):
            n01 = torch.randn(n_bol, 2, generator=g, device=P["mu"].device)
            c, sn = torch.cos(P["theta"][bol]), torch.sin(P["theta"][bol])
            sc = torch.exp(P["log_s"][bol]) * n01
            ofs = torch.stack([c * sc[:, 0] - sn * sc[:, 1], sn * sc[:, 0] + c * sc[:, 1]], 1)
            for k in P:
                v = P[k][bol].clone()
                if k == "mu":
                    v = v + ofs
                if k == "log_s":
                    v = v - math.log(1.6)
                yeni[k].append(v)
            zy.append(z[bol])
        tut = ~bol
        Pn = {k: torch.cat([P[k][tut]] + yeni[k]) for k in P}
        zn = torch.cat([z[tut]] + zy)
        # budama: saydam ya da çok büyük
        ok = (torch.sigmoid(Pn["opak"]) >= eps_a) & (torch.exp(Pn["log_s"]).max(1).values <= smax_ust)
        n_buda = int((~ok).sum())
        Pn = {k: v[ok].clone().requires_grad_(True) for k, v in Pn.items()}
        return Pn, zn[ok], n_klon, n_bol, n_buda
```

Tam kod dosyada. Çıktıyı bölüm bölüm okuyalım.

Çıktı 1: tek Gauss, tek piksel; üç Gauss'la birleştirme; Konu 2 örneği; hata gösterimleri.

```
cihaz: cuda; torch 2.15.0+cu132; hedef: fruits.jpg 512x480 -> orta 480x480 -> 128x128; piksel 16384; değer aralığı [0.000, 0.871]; ortalama RGB = [0.435022 0.333858 0.179751]

=== 1. Bir Gauss, bir piksel: Σ, konik, G, α ===
μ = (10, 8); s = (4, 2); θ = 30 derece; o = 0.8; cos θ = 0.866025, sin θ = 0.500000
Σ (0,3 öncesi): Σ11 = 16 c² + 4 s² = 13.000000; Σ22 = 16 s² + 4 c² = 7.000000; Σ12 = (16 - 4) c s = 5.196152
Σ (+0,3 I): Σ11 = 13.300000, Σ12 = 5.196152, Σ22 = 7.300000; det = 70.090000
konik: A = Σ22/det = 0.104152, B = -Σ12/det = -0.074135, C = Σ11/det = 0.189756
Ders 0028 `konik` ile fark: max |Δ| = 0.00e+00
Σ^-1 Σ = I denetimi: max |Σ^-1 Σ - I| = 1.52e-17; Σ^-1 ile fark = 2.78e-17
Σ öz değerleri = [ 4.3 16.3]; 3σ yarıçapı = 12.1120 piksel
piksel merkezi p = (12.5, 9.5); d = [2.5, 1.5]; A dx² = 0.650949; 2 B dx dy = -0.556016; C dy² = 0.426951
q = 0.521884; G = exp(-q/2) = 0.770326; α = 0.8 G = 0.616260
Mahalanobis: d^T Σ^-1 d (numpy) = 0.521884

üç Gauss; z = [0.3, 0.1, 0.7] -> önden arkaya sıra (argsort z) = [2, 1, 3] (1 tabanlı)
  Gauss 1: Σ = [13.3000, 5.1962, 7.3000], det = 70.0900, d = [2.5, 1.5], q = 0.521884, o = 0.80, α = 0.616260, c = [0.9, 0.1, 0.1]
  Gauss 2: Σ = [9.3000, 0.0000, 9.3000], det = 86.4900, d = [-0.5, -0.5], q = 0.053763, o = 0.50, α = 0.486738, c = [0.1, 0.8, 0.1]
  Gauss 3: Σ = [22.6388, -7.3117, 5.2112], det = 64.5150, d = [0.5, 0.5], q = 0.164587, o = 0.60, α = 0.552601, c = [0.1, 0.1, 0.9]
sıralı α = [0.486738 0.61626  0.552601]
T = [1.       0.513262 0.196959]; w = T α = [0.486738 0.316303 0.10884 ]; Σ w = 0.911881; T_son = 0.088119; 1 - T_son = 0.911881
Ĉ = [0.34423  0.431905 0.17826 ]
döngüyle elle toplam = [0.34423  0.431905 0.17826 ]; fark = 5.55e-17
z sırası yanlış (ters) olsaydı Ĉ = [0.31176  0.149684 0.533269]
dĈ_R/dα_i (sıralı i = 1, 2, 3): autograd = [-0.47584   0.433573  0.019696]; formül T_i c_i - Σ_(j>i) w_j c_j / (1 - α_i) = [-0.47584   0.433573  0.019696]
  i = 1: T c = 0.100000; Σ_(j>1) w_j c_j = 0.295557; 1 - α_1 = 0.513262
hata (konikte B işareti ters): q = 1.633916; α = 0.353419 (doğru 0.616260)
hata (T unutuldu): Ĉ = Σ α c = [0.658568 0.506277 0.607641] (doğru [0.34423  0.431905 0.17826 ])
hata (α = 1, 0,99 kırpması yok): log(1-α) = [     -inf -0.693147]; T = exp(cumsum - log) = [nan  0.]; kırpmayla log(1-0.99) = -4.605170
Ders 0028 örneği (α = 0,3; 0,5; 0,2 üç büyük Gauss'ta): Ĉ = [0.3  0.35 0.07] (beklenen 0.30, 0.35, 0.07); T_4 = 0.2800 (beklenen 0.28)
```

Çıktı 2: geri geçiş denetimi (autograd, sayısal fark, çözümsel formüller, parça = bütün).

```
=== 2. Geri geçiş: autograd, sayısal fark, çözümsel formül ===
6 Gauss, 10x10 piksel, float64; L1 = 0.31805176
Gauss 3; merkezi fark h = 1e-6
     parametre       autograd        sayısal  göreli fark
           μ_x -6.32828495e-04 -6.32828484e-04     1.66e-08
           μ_y 2.20702328e-04 2.20702373e-04     2.06e-07
       log s_1 -1.81811105e-03 -1.81811105e-03     1.67e-09
       log s_2 -3.49852068e-03 -3.49852067e-03     2.95e-09
             θ 6.44433897e-04 6.44433895e-04     3.62e-09
  renk R (ham) -2.57689465e-03 -2.57689467e-03     6.33e-09
  renk G (ham) -2.20111521e-04 -2.20111512e-04     4.00e-08
 opaklık (ham) -1.70939759e-03 -1.70939765e-03     3.35e-08
en büyük göreli fark = 2.06e-07
piksel parçası 30 (4 parça) ile bütün görüntü: gradyan farkı max = 6.94e-18
ileri geçişte parça = bütün: max fark = 0.00e+00
hata (parça başına ortalama): 4 eşit parça için ‖∇μ‖ oranı = 4.000000 (doğru normalleştirme 1.0)
dα/dμ: autograd = [0.02129  0.053467], çözümsel α Σ^-1 d = [0.02129  0.053467]; fark = 3.47e-18
dα/dŝ_k: autograd = [0.127112 0.034939], çözümsel α s_k² (r_k^T Σ^-1 d)² = [0.127112 0.034939]; fark = 2.08e-17
dC/dα_i: autograd ile çözümsel formül arasında max fark = 1.11e-16 (eşik altı α'lar için gradyan 0: 0 adet)
```

Çıktı 3: piksel parçası boyutuna göre tepe GPU belleği (*N* = 2000). İlk satırın süresi CUDA ısınmasını içerir; süre karşılaştırması için kullanma.

```
=== 3. Piksel parçası ve bellek (N = 2000, 128x128, ileri + geri) ===
 parça (piksel)  tepe bellek (MB)  süre (ms)
           1024             218.3      689.9   (L1 = 0.137454)
           4096             806.0       51.9   (L1 = 0.137454)
          16384            1922.9       56.8   (L1 = 0.137454)
tek (N x P) float32 tensör: N = 2000, P = 16384 için 125.0 MB; N = 8000 için 500.0 MB
```

Çıktı 4: parametre grubuna göre öğrenme oranı.

```
=== 4. Adam: parametre grubuna göre öğrenme oranı ===
gruplu oranlar: mu = 0.15 -> 0.015 (üstel), log_s = 0.01, theta = 0.01, renk = 0.03, opak = 0.05
N = 500, 600 adım: gruplu PSNR = 28.72 dB; tek oran 0.02 -> 28.68 dB; tek oran 0.002 -> 25.69 dB
```

Çıktı 5: Gauss sayısına göre kalite, yoğunluk denetimi ve PSNR tablosu.

```
=== 5. Gauss sayısına göre kalite (1200 adım, L1 kaybı, Adam, parça 4096) ===
  N =   500: PSNR = 29.24 dB; süre = 25 sn (20.6 ms/adım); tepe GPU belleği = 218 MB
  N =  2000: PSNR = 35.36 dB; süre = 52 sn (43.7 ms/adım); tepe GPU belleği = 807 MB
  N =  8000: PSNR = 51.34 dB; süre = 199 sn (165.7 ms/adım); tepe GPU belleği = 3019 MB
  [yoğunluk denetimli (500 -> ≤ 8000)] it 200: ortalama konum gradyanı ‖∇μ L‖ dağılımı: ortanca 4.51e-06, %75 6.04e-06, %90 8.42e-06, %99 1.27e-05; τ_pos = 4.0e-06
  yoğunluk denetimli: PSNR = 34.93 dB; son N = 3427; süre = 45 sn (37.3 ms/adım); tepe GPU belleği = 1315 MB
   adım   klon  bölme   buda      N
    200    142    163      0    805
    300    173    134      0   1112
    400    169     93      0   1374
    500    258     72      0   1704
    600    373     99      0   2176
    700    505     92      0   2773
    800    567     87      0   3427

PSNR tablosu
                                    koşu      N  PSNR (dB)   ms/adım  tepe MB
                               sabit 500    500      29.24      20.6      218
                              sabit 2000   2000      35.36      43.7      807
                              sabit 8000   8000      51.34     165.7     3019
      yoğunluk denetimli (500 -> ≤ 8000)   3427      34.93      37.3     1315
başvuru: her piksele görüntü ortalaması rengi -> PSNR = 14.94 dB
Gauss başına parametre (2B, bu proje): μ 2 + log s 2 + θ 1 + renk 3 + opaklık 1 = 9; N = 8000 için 72000 sayı; görüntü 49152 sayı
```

Çıktı 6: gsplat (isteğe bağlı), şekiller, süre.

```
=== 6. gsplat ile hız karşılaştırması (isteğe bağlı) ===
gsplat: No CUDA toolkit found. gsplat will be disabled.
gsplat 1.5.3 kuruldu (pip install --no-deps gsplat); CUDA çekirdeği yüklenemedi (nvcc ve MSVC yok; gsplat devre dışı)
karşılaştırma yapılmadı; ölçülen tek hız bu projenin yoğun PyTorch rasterleştiricisidir (tablodaki ms/adım).

şekiller: ['0029_egri.png', '0029_goruntuler.png']
toplam süre 361 sn
```

#### Çıktıyı okuma

- **Formül = kod.** Elle örneğin her ara sayısı çıktı 1'dedir; Konu 2'nin `konik` işleviyle fark 0, Konu 2'nin (0,3; 0,5; 0,2) örneği (0,30; 0,35; 0,07) ve *T*₄ = 0,28 verir.
- **Geri geçiş.** Sekiz parametre türü için autograd ile merkezi fark arasındaki en büyük göreli fark 2,06·10⁻⁷ (float64, *h* = 10⁻⁶). ∂*α*/∂*μ*, ∂*α*/∂*ŝ*ₖ ve ∂*Ĉ*/∂*α*ᵢ çözümsel formülleri autograd'la 10⁻¹⁶ ve altında bir farkla örtüşür. Parça ile bütün görüntü gradyanı 7·10⁻¹⁸ içinde aynıdır.
- **Bellek.** *N* = 2000: parça 1024 için 218,3 MB, 4096 için 806,0 MB, 16384 (parçasız) için 1922,9 MB. Parça 4 kat büyüyünce tepe bellek ×3,69 (1024 → 4096) ve ×2,39 (4096 → 16384) artar: bellek *P*'yle büyür, ama doğrusaldan yavaş. Olası neden (ölçülmedi): parçasız tek geçişte `retain_graph` yoktur ve geri geçiş ara tensörleri yürürken serbest bırakır. *N* = 8000, parça 4096 koşusunun tepesi 3019 MB; parçasız *N*×*P* tensörü bile 500 MB tutardı.
- **Öğrenme oranı grupları.** *N* = 500, 600 adımda gruplu 28,72 dB; tek oran 0,02 için 28,68 dB; tek oran 0,002 için 25,69 dB. Tek küçük oran konumları yeterince oynatamaz (−3,03 dB). Tek 0,02 gruplu koşuya çok yakındır (0,04 dB); bu görüntüde grupların kazancı küçüktür ve tek koşuyla (tek tohum) güvenle ayrılamaz.
- **Gauss sayısı.** PSNR: 500 Gauss 29,24 dB, 2000 Gauss 35,36 dB, 8000 Gauss 51,34 dB. Yoğunluk denetimli koşu 500'den başlayıp 3427 Gauss'a ulaşır ve 34,93 dB verir. Yoğunluk denetimi bu bütçede sabit 2000'i geçemedi: 3427 Gauss ile 34,93 dB, sabit 2000 ile 35,36 dB. Aynı 500 Gauss'la başlayan sabit koşuya göre kazanç +5,69 dB'dir: denetim işe yarar, ama bu ayarla Gauss başına kalitede sabit *N*'e üstünlük göstermedi. Olası nedenler (ölçülmedi): son klonlar yalnız 400 adım eğitildi, her denetimde Adam momentleri sıfırlandı, *τ*ₚₒₛ ve eşikler ayarlanmadı. *N* = 3427'de sabit bir kontrol koşusu yapmadık.
- **Parametre ve piksel sayısı.** *N* = 8000 Gauss 72 000 sayı taşır, görüntü 49 152 sayıdır: *N* > 49152/9 ≈ 5461 olunca model görüntüyü ezberleyebilir. Bu bir *sıkıştırma* değil, uydurma ölçüsüdür; küçük *N* gerçekten sıkıştırır (500 Gauss 4500 sayı, görüntünün %9,2'si).
- **Hız.** Adım süresi *N* ile artar: 20,6 / 43,7 / 165,7 ms (*N* = 500/2000/8000). 2000 → 8000 için ×3,79 (doğrusala yakın); 500 → 2000 için ×2,12 (sabit yük ağır basar); değerler GPU paylaşımına duyarlıdır. gsplat karşılaştırması bu makinede yapılamadı (CUDA derleyicisi yok); makalenin hız iddialarını burada yeniden üretmedik.

![Eğitim kaybı (log ölçek) ve PSNR eğrisi; dört koşu: sabit 500, 2000, 8000 Gauss ve yoğunluk denetimli](gorsel/k3-sek-03.png)

*Şekil 3. Eğitim kaybı (L1, bütün görüntü, log ölçek) ve PSNR, adıma karşı. Yoğunluk denetimli eğri 500 Gauss'luk eğriden ayrılır ve yeni Gauss'lar eklendikçe (çıktı 5'teki klon ve bölme adımları) 2000 Gauss'luk eğriye yaklaşır; ona ulaşmaz.*

![Hedef görüntü ve dört yeniden kurulmuş görüntü yan yana: 500, 2000, 8000 sabit Gauss ve yoğunluk denetimli](gorsel/k3-sek-04.png)

*Şekil 4. Hedef (solda) ve yeniden kurulan görüntüler. Gauss sayısı arttıkça ince doku ve kenarlar belirginleşir; 500 Gauss'ta yumuşak lekeler görülür.*

### Sık yapılan hatalar

**Hata 1: Derinlik sırasını ters kullanmak.** Belirti: arkadaki leke öndekini örter, renkler sızar. Ölçü (çıktı 1, aynı pikselde üç Gauss): doğru sırada *Ĉ* = (0,3442; 0,4319; 0,1783); ters sırada (0,3118; 0,1497; 0,5333): yeşil ve mavi yer değiştirdi. Çare: *z* artan, önden arkaya; yavru Gauss ataların *z*'sini alır.

**Hata 2: Koniğin dış girdisinin (B) işaretini unutmak.** Belirti: elips kovaryansın eğikliğinin aynadaki yansıması gibi eğilir; *α* yanlış. Ölçü (çıktı 1): *B* = +0,074135 ile *q* = 1,633916 ve *α* = 0,353419; doğru *α* = 0,616260. Çare: Σ−1 = 1/det`[[Σ22, −Σ12], [−Σ12, Σ11]]`; Σ⁻¹Σ = *I* ile sına.

**Hata 3: Geçirgenliği (Tᵢ) unutmak.** Belirti: parlak, taşmış renkler; üst üste binen yerler fazla ışıklı. Ölçü (çıktı 1): Σ *α*ᵢ*c*ᵢ = (0,6586; 0,5063; 0,6076) ile doğru (0,3442; 0,4319; 0,1783). Çare: *w*ᵢ = *T*ᵢ*α*ᵢ, *T**i* = ∏*j*<*i* (1 − α*j*).

**Hata 4: α'yı 0,99'a kırpmamak.** Belirti: *T* = nan, kayıp nan, bütün parametrelerde nan gradyan. Ölçü (çıktı 1): *α* = 1 için log(1 − *α*) = −∞ ve *T* = exp(cumsum − ℓ) = (nan; 0). Kırpmayla log 0,01 = −4,605170. Çare: *α* ≤ 0,99 (makale Ek C) ve `α< 1/255` eşiği.

**Hata 5: Parça başına ortalama almak.** Belirti: parça boyutunu değiştirince öğrenme davranışı değişir; gradyan parça sayısıyla ölçeklenir. Ölçü (çıktı 2): 4 eşit parçada `‖∇_μ L‖` oranı 4,000000. Çare: her parçanın toplamını *bütün* görüntünün 3*HW*'siyle böl.

**Hata 6: Parametrenin birimini düşünmeden tek öğrenme oranı.** Belirti: konum donar ya da renk salınır. Ölçü (çıktı 4): *N* = 500, 600 adım: gruplu 28,72 dB; tek 0,02: 28,68 dB; tek 0,002: 25,69 dB. Oran çok küçük seçilince 3,03 dB kaybedilir; 0,02 bu görüntüde işe yaradı. Çare: konum için büyük ve azalan, renk için küçük oran; Adam adımı ≈ lr olduğundan oranı parametrenin birimine göre seç ve her yeni sahnede bir kez dene.

**Hata 7: Yoğunlaştırmadan sonra eski optimizer'ı kullanmak.** Belirti: `optimizer` eski tensörleri günceller; yeni Gauss'lar hiç öğrenmez, bellekte eski parametreler yaşar. Çare: tensörler yeniden kurulunca (`cat`, budama) Adam'ı yeni tensörlerle kur (momentler sıfırlanır) ya da momentleri kopyala. Gradyan toplayıcıları da yeni *N*'ye göre sıfırlanmalıdır.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** *s* = (4; 2), *θ* = 30° için Σ₁₂ (genişletmesiz) kaçtır?

a) 5,196

b) 10,392

c) 6,000

d) 0,866

**Soru 2.** Önden arkaya iki Gauss: *α* = (0,5; 0,4), gri renkler *c* = (1; 0,2). Piksel rengi kaçtır?

a) 0,58

b) 0,54

c) 0,38

d) 0,70

**Soru 3.** *N* = 2000, *P* = 4096 için tek bir float32 *N*×*P* tensörü kaç MB tutar (1 MB = 2²⁰ bayt)?

a) 125,0

b) 7,81

c) 31,25

d) 62,5

**Soru 4.** Kayıp iki katına çıkarılırsa (gradyanlar iki kat) Adam adımı yaklaşık nasıl değişir?

a) İki kat büyür

b) İki kat küçülür

c) √2 kat büyür

d) Neredeyse değişmez

**Soru 5.** 2B'de bir Gauss, ölçekleri 1,6'ya bölünerek iki yavruya bölünür. Yavruların toplam elips alanının atanınkine oranı kaçtır?

a) 0,781

b) 1,000

c) 0,488

d) 0,625

### Kendin yap

1. **Dönmüş ince Gauss.** *s* = (3; 1), *θ* = 90°, *o* = 0,9, *μ* = 0, *d* = (2; 0). Genişletmeli Σ, Σ⁻¹, *q* ve *α* nedir? **Cevap:**  cos 90° = 0, sin 90° = 1: Σ₁₁ = *s*₂² = 1, Σ₂₂ = *s*₁² = 9, Σ₁₂ = 0. +0,3: Σ = diag(1,3; 9,3), det = 12,09. *A* = 9,3/12,09 = 0,769231, *B* = 0, *C* = 1,3/12,09 = 0,107527. *q* = *A*·4 = 3,076923. `G = e^(−1,538462) = 0,214711`; *α* = 0,9·0,214711 = 0,193240. Yatay uzak, dar eksen: *x* yönünde kovaryans küçük (1,3), bu yüzden 2 piksel uzakta ağırlık düşüktür.
2. **Gradyan elle.** *α* = (0,5; 0,4; 0,3), tek kanallı renkler *c* = (1; 0,5; 0,8). *Ĉ* ve ∂*Ĉ*/∂*α*₂ kaçtır? Sonucu *Ĉ*(*α*₂)'nin doğrusallığından doğrula. **Cevap:**  *T* = (1; 0,5; 0,3), *w* = (0,5; 0,2; 0,09). *Ĉ* = 0,5·1 + 0,2·0,5 + 0,09·0,8 = 0,672. ∂*Ĉ*/∂*α*₂ = *T*₂*c*₂ − *w*₃*c*₃/(1 − *α*₂) = 0,5·0,5 − 0,072/0,6 = 0,25 − 0,12 = 0,13. Doğrulama: *α*₂'nin işlevi olarak *Ĉ* = 0,5 + 0,25 *α*₂ + 0,12 (1 − *α*₂); eğim 0,25 − 0,12 = 0,13. *α*₂ = 0,4 için 0,5 + 0,1 + 0,072 = 0,672 ✓.
3. **Ezber sınırı.** Gauss başına 9 sayı ve 128×128×3 görüntü için hangi *N*'de parametre sayısı piksel sayısını aşar? *N* = 8000 için oran kaçtır? PSNR tablosunu bu oranla nasıl yorumlarsın? **Cevap:**  9*N* > 49152 ⇒ *N* > 5461,3, yani *N* ≥ 5462. *N* = 8000: 72000/49152 = 1,465. Parametre sayısı piksel sayısını aştığı için görüntüyü neredeyse birebir uydurmak mümkündür; yüksek PSNR bu durumda bir sıkıştırma başarısı değil kapasite fazlasıdır. *N* = 500 için oran 4500/49152 = 0,0916: burada PSNR gerçek bir sıkıştırma ölçüsüdür. Adil karşılaştırma için kalite, parametre sayısına göre okunur.

## Konu 4: İleri beslemeli 3B yeniden kurma

### Önce hatırla

Ön koşullar: Aşama 4 Ders 6.1 (delikli kamera) ve Ders 6.5 (stereo maliyet hacmi), Aşama 5 Ders 6.2 (ViT), Konu 2-3. Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 (Aşama 4, Ders 6.1): `f_x = f_y = 96`, `c_x = c_y = 48`, *R* = *I*, *t* = 0. Piksel (*u*, *v*) = (72; 36) ve `Z_c = 4` ise 3B nokta `X_c` nedir? Geri izdüşürdüğünde hangi piksele düşer?

**Soru 2.** Soru 2 (Aşama 4, Ders 6.5): Yan yana iki kamera, odak *f* = 96 piksel, taban çizgisi *B* = 0,5. *Z* = 4 derinliğindeki nokta için disparite nedir? Derinlik yarıya inince disparite nasıl değişir?

**Soru 3 (Konu 3).** Önden arkaya iki Gauss, *α* = (0,5; 0,4), gri renkler *c* = (1; 0,2). Piksel rengi nedir?

### Neden gerekli

Konu 1-3'te her sahne için ayrı bir temsil eğittin. Bu, her sahnede onlarca görüntü, kamera pozu ve dakikalar-saatler süren gradyan inişi ister. Ürün tarafında çoğu zaman elinde iki üç görüntü vardır ve sonucu saniyeler içinde istersin. İleri beslemeli (feed-forward) yeniden kurma bu işi bir ağ geçişine indirir.

![Tablo](gorsel/k4-tab-01.png)

- **Geri izdüşürme çekirdektir.** Piksel hizalı yöntemlerde (pixelSplat, MVSplat, GS-LRM) her piksel bir Gauss merkezi verir. Merkez, derinlik ve kameradan *μ* = *o* + *z* *d* ile gelir. Hata burada yapılırsa ağın öğrenmesi bunu düzeltemez.
- **Eğitim yalnız görüntülerle yapılır.** 3B etiket gerekmez. Ağ Gauss'ları tahmin eder, Konu 2-3'ün rasterleştiricisi yeni görünüme çizer, kayıp görüntüde hesaplanır. Gradyan rasterleştiriciden geçip ağa akar.
- **Kamera pozu girdidir.** Bu ders poz bilinen (posed) görüntülerle çalışır. Pozu da tahmin eden çizgi (DUSt3R, MASt3R, VGGT) Aşama 4 Ders 30-32'de işlendi: poz bilinmeden her piksel için nokta haritası verir. Bu dersin yöntemleri pozu girdi alır ve merkezi *μ* = *o* + *z* *d* ile kurar; ilişki, poz tahmininin bu derstekinin önüne eklenebilmesidir. Burada yalnız adıyla anılır.
- **Üretken 3B ile birleşme.** TRELLIS (2024) gibi sistemler yapılandırılmış bir 3B gizil uzayında iki aşamalı üretim yapar. Fark görülmeyen bölgededir: yeniden kurma ağı girdiden tek bir çözüm tahmin eder; üretken model aynı koşuldan olası çözümler örnekler. GS-LRM (2024) da transformer ile piksel başına Gauss tahmin eder. Bu üç kaynağın metni elimizde yok; derste yalnız adla geçerler ve ayrıntıları verilmez.

Kaynaklar: Hong ve ark., *LRM* (arXiv 2311.04400); Charatan ve ark., *pixelSplat* (arXiv 2312.12337); Chen ve ark., *MVSplat* (arXiv 2403.14627).

### Sezgi

Sahne başına optimizasyonu bir heykeltıraşın her heykel için taşı baştan oymasına benzet. İleri beslemeli model deneyimli bir ustadır: binlerce heykel görmüştür ve iki fotoğraftan taslağı hemen çıkarır. Taslak kusurludur; görmediği arka yüzü tahmin eder.

Piksel hizalı yöntemde taslak şöyle kurulur. Her piksel kameradan çıkan bir ışındır. Ağ her ışın için "yüzey bu ışın üzerinde nerede" sorusunu yanıtlar: bir derinlik *z*. Gauss merkezi *o* + *z* *d* olur. Renk, boyut ve opaklık yanına eklenir. Derinliği bulmak için iki görüntüden yararlanılır: doğru derinlikte iki görüntüdeki yamalar benzer görünür.

![Sahne başına optimizasyon ile ileri beslemeli yeniden kurmanın karşılaştırması ve ileri beslemeli ağın eğitim döngüsü](gorsel/k4-sek-01.png)

*Şekil 1. Üstte sahne başına optimizasyon: her sahne için temsil sıfırdan eğitilir. Altta ileri beslemeli yeniden kurma: ağırlıklar *θ* çok sahnede eğitilir (kesikli geri akış); yeni sahnede yalnız ileri geçiş çalışır.*

Dört temel parça var ve ders bunları sırayla kurar: (1) piksel, derinlik ve kameradan 3B merkez; (2) derinliği bulmak için düzlem süpürme maliyet hacmi (MVSplat); (3) derinliği örneklenen bir dağılım olarak tahmin etmek (pixelSplat); (4) Gauss yerine hacimsel bir özellik temsili olarak triplane (LRM).

![Üstten görünüm: kamera 0'dan çıkan ışın üzerinde ters derinlikte eşit aralıklı beş derinlik adayı ve bu adayların kamera 1'in görüntü doğrusu üzerindeki eşit aralıklı izdüşümleri](gorsel/k4-sek-02.png)

*Şekil 2. Düzlem süpürme geometrisi. Kamera 0'ın pikselinden çıkan ışın üzerinde beş aday nokta; her biri kamera 1'in görüntü doğrusuna düşer (kesikli çizgiler). Ters derinlikte eşit aralık, görüntüde eşit aralık verir. Maliyet hacmi bu beş noktada iki görüntünün özniteliklerini karşılaştırır.*

### Matematik: adım adım

**Gösterim.** Görünüm *i*: iç parametre *K*, dış parametre `X_c = RX_w + t` (Aşama 4 Ders 6.1 ile aynı). Kamera merkezi *o* = −*R*ᵀ*t*. Piksel *p* = (*u*, *v*), *p̃* = (*u*, *v*, 1)ᵀ, piksel merkezleri (*x* + 1/2, *y* + 1/2) (Konu 3 ile aynı). `Z_c` kamera çerçevesindeki *z* derinliğidir (ışın uzunluğu değil). *H* = *W* = 96, `f_x = f_y = 96`, `c_x = c_y = 48`. Gauss *j*: (*μ*ⱼ, Σⱼ, *α*ⱼ, *c*ⱼ).

#### 1. Problem ve eğitim kaybı

**Tanım.** Ağ *K* görüntü ve pozdan Gauss kümesi üretir:

![Formül: f_\theta\big(\{I_k,P_k\}_{k=1}^{K}\big)=\{(\mu_j,\Sigma_j,\alpha_j,c_j)\}_{j=1}^{N},\qquad N=H\cdot W\cdot K\ \text{(piksel başına 1 Gauss)}.](gorsel/k4-form-01.png)

Eğitim yalnız görüntüleme kaybıyla yapılır: hedef görünüm *P*⋆ için *Î*⋆ = render({·}, *P*⋆) (Konu 2 (5) izdüşüm, (3) birleştirme; Konu 3 rasterleştirici), kayıp ℒ = ‖*Î*⋆ − *I*⋆‖2² + λ LPIPS. MVSplat (§3.3) ℓ₂ ve LPIPS'in doğrusal birleşimini kullanır, ağırlıklar 1 ve 0,05. LRM (6): ℒrecon = 1/*V*∑*v*(ℒMSE + λ ℒLPIPS), *λ* = 2,0. Gradyan ∂ℒ/∂μ*j* rasterleştiriciden *μ*ⱼ'ye, oradan derinlik tahminine ve *θ*'ya akar. LPIPS bu derste kodlanmaz; yalnız ℓ₂ / PSNR ölçülür.

#### 2. Geri izdüşürme: *μ* = *o* + *z* *d*

**Adım 1 (piksel → ışın, kamera çerçevesi).** İleri izdüşüm `x̃ = KX_c` ve `(u, v) = x̃_(1:2)/x̃_3`. Üçüncü bileşen `x̃_3 = Z_c` olduğundan `KX_c = Z_cp̃`. Tersi:

![Formül: X_c=Z_c\,K^{-1}\tilde p=Z_c\,d_c,\qquad d_c=K^{-1}\tilde p=\Big(\frac{u-c_x}{f_x},\ \frac{v-c_y}{f_y},\ 1\Big)^\top.](gorsel/k4-form-02.png)

`d_c`'nin üçüncü bileşeni 1'dir: ışın parametresi tam olarak *z* derinliğidir.

**Adım 2 (dünya çerçevesi).** `X_c = RX_w + t ⇒ X_w = R^T (X_c − t) = R^T X_c − R^T t`. Kamera merkezi *o* = −*R*ᵀ*t* ve dünya ışın yönü `d = R^T d_c` ile

![Formül: \boxed{\ \mu=o+z\,d\ },\qquad o=-R^\top t,\quad d=R^\top K^{-1}\tilde p.](gorsel/k4-form-03.png)

pixelSplat (7) bu biçimi kullanır: `μ = o + (b_z + δ_z) d_u` (*d*ᵤ: *u* pikselinin ışın yönü, *o*: kamera kökeni, Algoritma 1 satır 3). Makale metninde *d*ᵤ'nun birim uzunluklu olup olmadığı bu alıntıda belirtilmiyor. Birim ise derinlik ışın boyunca uzaklıktır; bizim *d*'mizde `d_(c,z) = 1` olduğundan derinlik `Z_c`'dir. İkisi arasındaki ilişki:

![Formül: \text{ışın uzunluğu}=Z_c\,\|K^{-1}\tilde p\|=Z_c\sqrt{1+\big(\tfrac{u-c_x}{f_x}\big)^2+\big(\tfrac{v-c_y}{f_y}\big)^2}.](gorsel/k4-form-04.png)

Görüntü köşesinde bu çarpan merkeze göre büyüktür (elle örnekte 1,038328). İkisini karıştırmak yaygın bir hatadır (Sık yapılan hatalar, Hata 1).

#### 3. Yeniden izdüşüm hatası ve neden yetmediği

**Sıfır hata testi.** *μ*'yu aynı kameraya geri izdüşür: `K(Rμ + t) = KX_c = Z_c p̃`. Üçüncü bileşene bölünce *p̃* çıkar. Yani yeniden izdüşüm hatası ‖*π*(*μ*) − *p*‖ = 0 (kayan noktada ∼ 10⁻¹⁴ piksel, float64).

**Sınırı.** Bu sonuç `Z_c`'den bağımsızdır: hangi `Z_c > 0` alınırsa alınsın nokta aynı ışın üzerinde kalır ve aynı piksele düşer. Test yalnız *K*, *R*, *t* ve piksel gösteriminin kendi içinde tutarlı olduğunu söyler. Derinliğin doğru olduğunu söylemez. Derinliği sınamak için noktayı *başka* bir görünüme izdüşürürsün: `X_c′ = R′(μ − C′)` (*C*′ ikinci kamera merkezi), `u′ = f_x X_c′^x/X_c′^z + c_x`, `v′ = f_y X_c′^y/X_c′^z + c_y`. Ardından derinliği ikinci görünümün derinlik haritasıyla karşılaştırırsın (çapraz görünüm tutarlılığı).

**Disparite ve derinlik hatası.** Yan yana, dönmemiş iki kamerada *u* − *u*′ = *fB*/*Z*. Türev alınca Δ*d* = −*fB* Δ*Z*/*Z*², yani

![Formül: \Delta Z\approx\frac{Z^2}{fB}\,\Delta d,\qquad \frac{\Delta Z}{Z}=\frac{Z}{fB}\,\Delta d.](gorsel/k4-form-05.png)

Bir piksellik disparite hatası uzakta çok daha büyük derinlik hatasıdır (*Z* = 6,5, *fB* = 48: %13,5).

#### 4. Ölçek belirsizliği

**Önerme.** Sahne ve kamera ötelemesi aynı *s* > 0 ile ölçeklenirse hiçbir piksel değişmez. **Kanıt.** `X_w → sX_w`, *C*′ → *sC*′ olsun. Yeni kamera çerçevesi noktası `R′(sX_w − sC′) = s R′(X_w − C′) = s X_c′`. Projektif bölme *s*'yi atar: *u*′ = *f*ₓ *sX*ˣ/(*sX*ᶻ) + *c*ₓ değişmez. ∎

**Sonuç.** İki ya da çok görüntüden tahmin edilen derinlik, pozların ölçeğiyle uyumlu olmalıdır. SfM ile bulunan pozlar sahne başına keyfî bir ölçektedir (pixelSplat §4.1, Şekil 2). pixelSplat bunu epipolar dikkat ve konum kodlu derinliklerle çözer; konum kodlu derinliği çıkarınca ≈ 1 dB PSNR düşer (Q1b ablasyonu). MVSplat'ta ölçek, derinlik adaylarının poz birimindeki [*d*ₘᵢₙ, *d*ₘₐₓ] aralığından gelir. Kodda iki sınama vardır: yalnız derinliği *s* ile çarpmak görüntüyü bozar; derinlik ve *t* birlikte *s* ile çarpılınca fark 0 olur.

#### 5. Piksel hizalı Gauss: boyut, Σ′, opaklık

**Boyut.** Kaynak görünümde *Z* derinliğindeki bir yüzeyde bir pikselin kapladığı genişlik *Z*/*f* birimdir. Gauss'u izotropik seçelim: Σ = *σ*²*I*, *σ* = *κ* *Z*/*f*. Konu 2 (5): Σ′ = *JW*Σ*W*ᵀ*J*ᵀ. *W* ortogonal olduğundan *W*Σ*W*ᵀ = *σ*²*I* ve Σ′ = *σ*²*JJ*ᵀ. Jacobian (Konu 2):

![Formül: J=\begin{pmatrix}f_x/z&0&-f_xx/z^2\\0&f_y/z&-f_yy/z^2\end{pmatrix}\ \Rightarrow\ \Sigma'=\sigma^2\begin{pmatrix}f_x^2\big(\tfrac1{z^2}+\tfrac{x^2}{z^4}\big)&f_xf_y\tfrac{xy}{z^4}\\ f_xf_y\tfrac{xy}{z^4}&f_y^2\big(\tfrac1{z^2}+\tfrac{y^2}{z^4}\big)\end{pmatrix}.](gorsel/k4-form-06.png)

Kaynak görünümde ışının tam ortasında (*x* = *y* = 0) ve *z* = *Z*: Σ′ = *σ*²*f*²/*Z*² *I* = *κ*²*I*. Yani Gauss kaynak görüntüde standart sapması *κ* piksel olan bir leke olur. Biz *κ* = 0,5 alırız ve Konu 2-3'teki +0,3 *I* genişletmesini ekleriz. Opaklık sabit 0,95; renk pikselin rengi. Gauss başına 3 + 1 + 3 + 1 = 8 sayı.

**Ağ ne öğrenir?** Gerçek modellerde *σ*, Σ (dönmeli), *α*, *c* (SH katsayıları) başlıklardan gelir (MVSplat §3.2: iki evrişim katmanı). Derinlik ise ağın asıl işidir: aşağıdaki iki yöntemden biriyle bulunur.

#### 6. MVSplat: düzlem süpürme maliyet hacmi (§3.1, (2)-(6))

**Adım 1 (öznitelik ve aday).** Görünüm *i* için öznitelik *F**i* ∈ ℝ*H*/4×*W*/4×*C*. Yakın ve uzak sınırı verilince *D* aday derinlik ters derinlik uzayında eşit aralıklı alınır: {*d*ₘ}ₘ₌₁ᴰ. MVSplat *D* = 128 kullanır.

**Adım 2 (sarma, (2)).** Görünüm *j*'nin özniteliği, görünüm *i*'ye her aday için sarılır: *F**j* → *i**d**m* = 𝒲(*F**j*, *P**i*, *P**j*, *d**m*). Pratikte: *i*'nin her pikseli için *X* = *o*ᵢ + *d*ₘ *d*ᵢ (bölüm 2'nin geri izdüşürmesi), *X*'i *j*'ye izdüşür, orada iki doğrusal örnekle.

**Adım 3 (korelasyon, (3)).**

![Formül: C^i_{d_m}=\frac{F^i\cdot F^{j\to i}_{d_m}}{\sqrt C}\in\mathbb R^{H/4\times W/4},\qquad C^i=[C^i_{d_1},\dots,C^i_{d_D}]\in\mathbb R^{H/4\times W/4\times D}\ \ (4).](gorsel/k4-form-07.png)

İkiden çok görünümde korelasyonlar piksel piksel ortalanır; böylece model keyfî sayıda görünüm alır. √*C* ile bölme, iç çarpımın kanal sayısıyla büyümesini önler: birim sapmalı *C* boyutlu iki özdeş vektörün iç çarpımı *C*, bölünce √*C*.

**Adım 4 (iyileştirme, (5)).** Doku yoksuz bölgede maliyet belirsizdir; MVSplat küçük bir 2B U-Net ile artık Δ*C*ⁱ ekler: *C̃*ⁱ = *C*ⁱ + Δ*C*ⁱ, sonra tam çözünürlüğe çıkarır (*Ĉ**i* ∈ ℝ*H*×*W*×*D*). Bu adım öğrenilir; bu derste yoktur (öğrenmesiz iskelet).

**Adım 5 (softmax derinlik, (6)).** `G = [d_1, …, d_D]` olmak üzere

![Formül: V^i=\mathrm{softmax}(\hat C^i)\,G\in\mathbb R^{H\times W},\qquad \text{softmax derinlik ekseni boyunca.}](gorsel/k4-form-08.png)

Her piksel için *V* = Σₘ *p*ₘ*d*ₘ, `p_m = e^(Ĉ_m)/Σ_k e^(Ĉ_k)`. Bu ağırlıklı ortalama türevlenebilirdir (argmax değildir). Bedeli: iki tepe varsa ortalama ikisinin arasında, olasılığın neredeyse sıfır olduğu bir derinliğe düşer (elle örnek, adım 5; Hata 4).

**Adım 6 (Gauss parametreleri, §3.2).** Merkez: *V*ⁱ kamera parametreleriyle geri izdüşürülür, bütün görünümlerin noktaları aynı dünya çerçevesinde birleştirilir (bölüm 2). Opaklık: maxₘ *p*ₘ eşleşme güvenidir; yüzeyde olma olasılığı yüksek pikselin opaklığı yüksek olmalıdır; iki evrişim katmanı güveni opaklığa çevirir. Kayıp bölüm 1'deki gibidir.

**Maliyet.** *D* = 128, 256×256 görüntüde 64×64 öznitelik ızgarası: tek *C*ⁱ 128·64·64·4 bayt = 2,00 MB (float32). Maliyet hacmi hafiftir; MVSplat'ın gücü budur (12,0 M parametre, pixelSplat'ta 125,1 M).

#### 7. pixelSplat: derinlik kovaları ve `α = ϕ_z` (§3, §4.2)

**Sorun (§3).** Derinliği doğrudan regresyonla tahmin edersin: *μ* = *o* + *d̂* *d*ᵤ (denklem (5)). Gauss'un yerel desteği vardır: gerçek konumdan birkaç standart sapma uzaktaysa gradyan sıfıra gider. Ayrıca doğru konuma giden yolda kayıp tekdüze azalmayabilir (Gauss boş uzaydan geçerken arka plan öznitelikleri örter). 3DGS bunu uyarlamalı yoğunluk denetimiyle (klon, böl, buda) çözer; ağ tahmini yapılan genellenebilir kurulumda bu işlemler türevlenemez.

**Çözüm, adım 1 (kovalar, (6)).** `[d_(near), d_far]` aralığı disparite uzayında *Z* kovaya bölünür:

![Formül: b_z=\Big(\big(1-\tfrac zZ\big)\big(\tfrac1{d_{\text{near}}}-\tfrac1{d_{\text{far}}}\big)+\tfrac1{d_{\text{far}}}\Big)^{-1}.](gorsel/k4-form-09.png)

`1/b_z` aritmetik dizidir: *z* = 0 için *b* = *d*ₙₑₐᵣ, *z* = *Z* için `b = d_far`; ardışık fark `(1/d_(near) − 1/d_far)/Z` sabittir. Yani kovalar derinlikte yakında dar, uzakta geniştir (Şekil 3).

**Adım 2 (dağılım ve örnekleme, (7)).** Ağ piksel özniteliğinden *F*[*u*] kova olasılıkları *ϕ* (softmax ile toplamı 1) ve kova içi kayma `δ ∈ [0, 1]^Z` tahmin eder. Eğitimde bir kova örneklenir:

![Formül: z\sim p_\phi(z),\qquad \mu=o+(b_z+\delta_z)\,d_u,\qquad \alpha=\phi_z.](gorsel/k4-form-10.png)

**Adım 3 (örnekleme türevlenemez; hile).** `z ∼ p_ϕ` işleminden *ϕ*'ye gradyan akmaz. Makale VAE'deki yeniden parametrelemeden esinlenir: opaklığı örneklenen kovanın olasılığına eşitler, `α = ϕ_z`. O zaman geri geçişte ∇ϕℒ = ∇αℒ (örneklenen eleman için). Kapalı biçim: logit *l*, *ϕ* = softmax(*l*) için `∂ϕ_z/∂l_k = ϕ_z (δ_zk − ϕ_k)`. *g* = ∂ℒ/∂α ise

![Formül: \frac{\partial\mathcal L}{\partial l_k}=g\,\phi_z\,(\delta_{zk}-\phi_k).](gorsel/k4-form-11.png)

`g< 0` (opaklığı artırmak kaybı azaltır: doğru kova) ise `l_z` artar, diğerleri azalır. *g* > 0 (yanlış kova: opaklık fazla) ise `l_z` azalır. Doğru derinlikte olasılık kütlesi yığılır ve Gauss sonunda opak bir yüzey olur. Makale ≈ 1,5 dB'lik düşüş bildirir: olasılıksal tahmin yerine doğrudan regresyon (Q2 ablasyonu).

**Adım 4 (ölçek ve alan).** pixelSplat ölçek belirsizliğini iki görüntü arasında epipolar çizgi boyunca özellik örnekleyip her örneğe konum kodlu derinlik ekleyerek çözer (§4.1, (2)). Çıktı: piksel başına 3 Gauss (*M* = 3); 2×256² piksel için 393 216 Gauss. MVSplat'ta piksel başına 1 Gauss: 131 072.

![Dört derinlik kovası, kova sınırları 2; 2,4; 3; 4; 6 ve kova olasılıkları 0,1; 0,6; 0,2; 0,1 çubuklarla](gorsel/k4-sek-03.png)

*Şekil 3. Dört kovalı elle örnek. Çubuk yüksekliği kova olasılığıdır. Örneklenen kova *z* = 1; Gauss merkezi *b*₁ = 2,4 derinliğinde (*δ* kadar kaydırılmış) ve opaklığı *ϕ*₁'dir.*

#### 8. LRM: görüntüden triplane NeRF (§3.1-3.4)

**Hat.** Tek görüntü DINO ViT ile kodlanır (öznitelik dizisi {*h*ᵢ}). Transformer kod çözücü, öğrenilen konum gömmeleriyle (3×32×32 belirteç) başlar ve her katmanda çapraz dikkat, öz dikkat, MLP uygular; girdi belirteçleri kamera öznitelikleriyle modüle edilir (ModLN):

![Formül: f^{\text{cross}}_j=\mathrm{CrossAttn}\big(\mathrm{ModLN}_c(f^{\text{in}}_j);\{h_i\}\big)+f^{\text{in}}_j\ (3),\quad f^{\text{self}}_j=\mathrm{SelfAttn}(\cdots)+f^{\text{cross}}_j\ (4),\quad f^{\text{out}}_j=\mathrm{MLP}(\mathrm{ModLN}_c(f^{\text{self}}_j))+f^{\text{self}}_j\ (5).](gorsel/k4-form-12.png)

Kamera özniteliği *c* ∈ ℝ20: 4×4 kamera-dünya dışsalı düzleştirilmiş (16) ve `f_x, f_y, p_x, p_y` (4). Çıktı öğrenilen bir ters evrişimle 3×64×64 belirtece büyütülür ve üç düzleme ayrılır: `T_XY, T_YZ, T_XZ`, her biri `64×64×d_T` (`d_T = 80`).

**Triplane sorgusu.** [−1, 1]³ içindeki *p* = (*x*, *y*, *z*) üç düzleme izdüşürülür; her düzlemde iki doğrusal (bilinear) örnek alınır. Makale metni üç özniteliği çıkarıp `MLP_(nerf)`'e verdiğini söyler (çıktı: RGB ve yoğunluk *σ*); bu derste öznitelikleri toplarız (kendi seçimimiz). *R*×*R* düzlemde piksel merkezi (*i* + 1/2) için *q* = ((*a* + 1)/2)*R* − 1/2; *q*'nun tam kısmı hücreyi, kesirli kısmı *f* ağırlığı verir: dört ağırlık `(1 − f_x)(1 − f_y)`, `f_x (1 − f_y)`, `(1 − f_x)f_y`, `f_x f_y`; toplamları 1.

**Neden triplane.** Hacim *O*(*R*³), triplane *O*(*R*²) sayı tutar: 64³·80 = 20 971 520 sayı yerine 3·64²·80 = 983 040 (21,3 kat az). Görüntüleme Konu 1'in hacimsel görüntülemesidir; kayıp bölüm 1'dedir. LRM ≈ 500 milyon parametreli, ≈ 1 milyon nesnede (Objaverse render'ları ve MVImgNet gerçek çekimleri) eğitilir; 128 A100'de, öğrenme oranı 4·10⁻⁴ (AdamW, kosinüs). Tek şekil ≈ 5 saniyede kurulur (A100): ≈ 1,14 sn triplane tahmini, ≈ 1,14 sn 384³ nokta sorgusu, kalanı mesh çıkarma.

#### 9. Üç modelin karşılaştırması

![Tablo](gorsel/k4-tab-02.png)

MVSplat verisi: RealEstate10K'da 67 477 eğitim, 7 289 sınama sahnesi; ACID'de 11 075 ve 1 972. Çözünürlük 256×256, 300 000 adım, tek A100.

#### 10. Sınırlar

- **Görülmeyen bölge.** Hiçbir girdi görüntüde olmayan yüzey tahmindir (örtülü/dışarı kalan bölge). Elle ölçeriz: bölüm 3'te örtüşmesiz bölgenin PSNR'si siyah görüntüye yakındır.
- **Ölçek belirsizliği.** Bölüm 4. Poz ölçeği tutarsızsa derinlik de tutarsız olur.
- **Doku yoksuzluğu ve tekrar.** Maliyet hacmi tekrarlı ya da düz dokuda çok tepeli olur (Şekil 5).
- **Ortalama derinlik.** Softmax ortalaması çift tepede arada bir "uçan" nokta verir.
- **Ölçüt.** PSNR kayıp ve doku ayrıntısını tam ölçmez; LPIPS ve SSIM de raporlanır (makalelerde). Bu derste yalnız PSNR.

### Elle örnek

Her ara sayı kodla doğrulanır (kod bölümü; çıktı 1, 4, 5, 6). Kameralar: *K* yukarıdaki gibi; görünüm 0: *R* = *I*, *t* = 0; görünüm 1: *R*₁ *y* ekseni etrafında 8° dönme (cos = 0,990268, sin = 0,139173), kamera merkezi *C*₁ = (0,5; 0; 0).

![Türetme kartı: ](gorsel/k4-tur-01.png)

*Türetme kartı:  (adımlar numaralı).*

### Kod

Dosya: `asama-6/kod/0030_ileri_besleme_geri_izdusum.py`. Önceki derslerin kodu **içe aktarılır** (dosya gövdesi çalıştırılmadan, `ast` ile yalnız işlev tanımı): Aşama 4 Ders 6.1'in `K_kur` işlevi ve Konu 3'ün `alfa_hesapla`, `birlestir`, `sirala` işlevleri. Yeniden yazılmadı.

**Sahne sentetiktir.** RealEstate10K, Objaverse ve önceden eğitilmiş LRM, pixelSplat ve MVSplat ağırlıkları kullanılmadı: ağırlıklar ve GPU gereksinimi bu dersin çalıştırma bütçesini aşar (kaynak notu: çalıştırma yok, yalnız kavram). Bunun yerine iki küre, bir zemin ve bir duvardan oluşan bir sahneyi analitik ışın izlemeyle kendimiz çizdik (96×96, iki görünüm; derinlik haritası kesin). Sonuçlar bu sahneye özgüdür; gerçek veri kümelerinde ölçülmüş değildir. Düzlem süpürme bölümü öğrenmesizdir: öznitelik olarak yama vektörü kullanır, U-Net iyileştirmesi ve eğitim yoktur.

```
python araclar/gpu_calistir.py asama-5/.venv-gpu/Scripts/python.exe -X utf8 asama-6/kod/0030_ileri_besleme_geri_izdusum.py > asama-6/kod/cikti/0030_cikti.txt
```

#### Geri izdüşürme ve izdüşüm (Bölüm 1-2)

```
def geri_izdusur(z, K, R, t, H, W):
    """Derinlik haritası z (H,W), Z_c derinliği -> dünya noktaları (H,W,3).
    X_c = z K^-1 p~ ;  X_w = R^T (X_c - t)."""
    Xc = z[..., None] * (piksel_ayri(H, W) @ torch.linalg.inv(K).T)
    return (Xc - t) @ R
```

```
def izdusur(Xw, K, R, t):
    """Dünya noktaları (...,3) -> (u, v) ve Z_c.  X_c = R X_w + t ; x~ = K X_c ; (u,v) = x~_{1:2} / x~_3."""
    Xc = Xw @ R.T + t
    x = Xc @ K.T
    return x[..., :2] / x[..., 2:3], Xc[..., 2]
```

#### Gauss kurma ve çizme (Bölüm 3)

```
def gauss_kur(z, rgb, K, R, t, H, W, kappa=KAPPA, opak=OPAK):
    """Her piksele bir Gauss: μ = o + z d (geri izdüşürme), σ = κ z / f (kaynak görünümde ~κ piksel), renk = piksel rengi."""
    mu = geri_izdusur(z, K, R, t, H, W)
    sigma = kappa * z / float(K[0, 0])
    return mu, sigma, rgb, torch.full((H * W,), opak)
```

```
def gauss_ciz(mu_w, sigma_w, renk, opak, K, R, t, H, W, parca=3072):
    """Piksel hizalı izotropik Gauss'lar (Σ = σ² I, dünya birimi) -> hedef kameraya izdüşüm (Ders 0028: Σ' = J W Σ W^T J^T)
    -> alfa (Ders 0029 alfa_hesapla) -> z'ye göre sırala -> önden arkaya birleştir (birlestir)."""
    mu = mu_w.reshape(-1, 3).to(DEV, torch.float32)
    sg = sigma_w.reshape(-1).to(DEV, torch.float32)
    Rg, tg = R.to(DEV, torch.float32), t.to(DEV, torch.float32)
    fx, fy, cx, cy = [float(v) for v in (K[0, 0], K[1, 1], K[0, 2], K[1, 2])]
    Xk = mu @ Rg.T + tg
    x, y, z = Xk[:, 0], Xk[:, 1], Xk[:, 2]
    ok = z > 0.2
    s2 = sg ** 2
    S11 = s2 * (fx ** 2 / z ** 2 + fx ** 2 * x ** 2 / z ** 4) + EPS_GENISLET
    S12 = s2 * (fx * fy * x * y / z ** 4)
    S22 = s2 * (fy ** 2 / z ** 2 + fy ** 2 * y ** 2 / z ** 4) + EPS_GENISLET
    det = S11 * S22 - S12 ** 2
    Kd = dict(mu=torch.stack([fx * x / z + cx, fy * y / z + cy], 1), A=S22 / det, B=-S12 / det, C=S11 / det,
              opak=opak.reshape(-1).to(DEV, torch.float32), renk=renk.reshape(-1, 3).to(DEV, torch.float32))
    Kd = {k: v[ok] for k, v in Kd.items()}
    Kd = sirala(Kd, z[ok])
    pix = piksel_ayri(H, W)[..., :2].reshape(-1, 2).to(DEV, torch.float32)
    cikis = []
    with torch.no_grad():
        for i in range(0, pix.shape[0], parca):
            C, _, _, _ = birlestir(alfa_hesapla(Kd, pix[i:i + parca]), Kd["renk"])
            cikis.append(C)
    return torch.cat(cikis).reshape(H, W, 3).to("cpu", D64).clamp(0, 1)
```

#### Düzlem süpürme maliyet hacmi (Bölüm 4)

```
def yama_ozellik(img):
    """YAMA x YAMA x 3 boyutlu yama; her piksel için ortalaması çıkarılmış, birim sapmalı (kaba ZNCC özniteliği)."""
    x = img.permute(2, 0, 1)[None].float()
    k = YAMA // 2
    p = F.unfold(F.pad(x, (k, k, k, k), mode="replicate"), YAMA)    # (1, 3 YAMA^2, H*W)
    p = p - p.mean(1, keepdim=True)
    p = p / (p.std(1, keepdim=True, unbiased=False) + 1e-3)
    return p.reshape(1, 3 * YAMA * YAMA, H, W)


F0, F1 = yama_ozellik(img0).to(DEV), yama_ozellik(img1).to(DEV)
Cc = F0.shape[1]
cost = torch.zeros(D, H, W, device=DEV)
for m in range(D):
    Xm = geri_izdusur(torch.full((H, W), G[m].item(), dtype=D64), K, R0, t0, H, W)
    uvm, _ = izdusur(Xm, K, R1, t1)
    grid = torch.stack([uvm[..., 0] / W * 2 - 1, uvm[..., 1] / H * 2 - 1], -1)[None].float().to(DEV)
    Fw = F.grid_sample(F1, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    cost[m] = (F0 * Fw).sum(1)[0] / math.sqrt(Cc)             # (3): F^i . F^{j->i}_{d_m} / sqrt(C)
```

```
z_arg = Gd[cost.argmax(0)]
derinlik_olc(z_arg, "argmax")
sonuc = {}
for tau in (1.0, 4.0, 16.0):
    pr = torch.softmax(tau * cost, 0)
    zs = (pr * Gd[:, None, None]).sum(0)                                   # (6): V = softmax(C) G
    derinlik_olc(zs, f"softmax, sıcaklık {tau:g}")
    sonuc[tau] = (pr, zs)
```

#### pixelSplat: kovalar ve `α = ϕ_z` (Bölüm 5)

```
def tek_gauss_goruntu(u0, alfa):
    return alfa * torch.exp(-0.5 * ((XG - u0) / SIG) ** 2)


def u_of(b):
    return FOK * BAZ / b                                       # 1B yeni görünümde kayma (piksel)


zdog = 9
u_hedef = u_of(bmerkez[zdog])
hedef = tek_gauss_goruntu(u_hedef, 1.0)
print(f"oyuncak: 1B yeni görünüm, kaymalar u(b) = f B / b; doğru kova z* = {zdog} (b = {bmerkez[zdog]:.4f}), kayma {u_hedef:.3f} piksel; Gauss std = {SIG} piksel")
print("  komşu kova kaymaları (piksel): " + ", ".join(f"{u_of(bmerkez[j]):.2f}" for j in range(ZK)))


def egit_olasilik(tohum, adim=600, lr=0.1):
    g = torch.Generator().manual_seed(tohum)
    lg = torch.zeros(ZK, dtype=D64, requires_grad=True)
    opt = torch.optim.Adam([lg], lr=lr)
    kayit = {}
    for a in range(adim + 1):
        phi = torch.softmax(lg, 0)
        if a in (0, 50, 100, 200, 400, 600):
            kayit[a] = (phi.detach().clone(), (phi.detach() ** 2).sum().item())
        z = torch.multinomial(phi.detach(), 1, generator=g).item()      # örnekleme türevlenemez
        alfa = phi[z]                                                    # (alfa = phi_z) tek yol: gradyan phi'ye akar
        img = tek_gauss_goruntu(u_of(bmerkez[z]).detach(), alfa)
        kay = ((img - hedef) ** 2).sum()
        opt.zero_grad()
        kay.backward()
        opt.step()
    return kayit
```

#### Triplane sorgusu (Bölüm 6)

```
def bilineer(Pl, a, b):
    """Pl (C,R,R); (a,b) in [-1,1]; align_corners=False: piksel merkezi (i+1/2)/R * 2 - 1 -> koordinat q = (a+1)/2 R - 1/2."""
    qx, qy = (a + 1) / 2 * Rt - 0.5, (b + 1) / 2 * Rt - 0.5
    x0, y0 = math.floor(qx), math.floor(qy)
    fx_, fy_ = qx - x0, qy - y0
    v = 0
    for dx, dy, w in ((0, 0, (1 - fx_) * (1 - fy_)), (1, 0, fx_ * (1 - fy_)), (0, 1, (1 - fx_) * fy_), (1, 1, fx_ * fy_)):
        xi, yi = x0 + dx, y0 + dy
        if 0 <= xi < Rt and 0 <= yi < Rt:
            v = v + w * Pl[:, yi, xi]
    return v
```

Tam kod dosyada. Çıktıyı bölüm bölüm okuyalım.

Çıktı 0: kurulum.

```
cihaz: cuda; torch 2.15.0+cu132; sahne: sentetik (2 küre, zemin, duvar), 96x96
K =
[[96.  0. 48.]
 [ 0. 96. 48.]
 [ 0.  0.  1.]]
görünüm 0: R = I, t = 0;  görünüm 1: R = rot_y(8°), kamera merkezi C1 = [0.5, 0.0, 0.0], t1 = -R1 C1 = [-0.495134, 0.0, 0.069587]
derinlik aralığı görünüm 0: [2.0211, 6.5000]; görünüm 1: [2.0211, 7.0544]
```

Çıktı 1: elle örnek (tek piksel, ölçek).

```
=== 1. Elle örnek: tek piksel (u, v) = (72, 36), Z_c = 4 ===
K^-1 p~ = [ 0.25  -0.125  1.   ]   (d_cz = 1)
X_c = Z K^-1 p~ = [ 1.  -0.5  4. ]
X_w = R0^T (X_c - t0) = [ 1.  -0.5  4. ]   (görünüm 0 = dünya)
görünüm 0'a yeniden izdüşüm: (u, v) = [72. 36.], Z_c = 4.000000; hata = 0.000e+00 piksel
X_c1 = R1 (X_w - C1) = [ 1.051826 -0.5       3.891486]
görünüm 1'e izdüşüm: (u', v') = [73.94776  35.665379], Z_c' = 3.891486
ışın uzunluğu |X_c| = 4.153312 ; Z_c = 4 ; oran |d_c| = 1.038328 (ışın uzunluğu = Z_c |d_c|)
ölçek belirsizliği s = 1.0: derinlik s*4, t1 -> s*t1 ; görünüm 1 pikseli = [73.94776  35.665379] (s = 1 ile fark 0.000e+00)
ölçek belirsizliği s = 2.0: derinlik s*4, t1 -> s*t1 ; görünüm 1 pikseli = [73.94776  35.665379] (s = 1 ile fark 0.000e+00)
ölçek belirsizliği s = 0.5: derinlik s*4, t1 -> s*t1 ; görünüm 1 pikseli = [73.94776  35.665379] (s = 1 ile fark 0.000e+00)
yalnız derinlik 2 katı (t1 aynı): görünüm 1 pikseli = [80.344236 35.554102] ; kayma 6.3974 piksel
```

Çıktı 2: bütün görüntü, yeniden izdüşüm hatası, hata gösterimleri.

```
=== 2. Bütün görüntü: yeniden izdüşüm ve tutarlılık ===
float64: görünüm 0 yeniden izdüşüm hatası: en büyük 2.842e-14, ortalama 4.543e-15 piksel; derinlik farkı en büyük 0.000e+00
float32: en büyük 1.079e-05, ortalama 1.107e-06 piksel
HATA A (ışın uzunluğunu Z_c sanmak): görünüm 0 yeniden izdüşüm hatası en büyük 3.178e-14 (kanıt vermez); 3B nokta hatası ortalama 0.4230 birim
             görünüm 1'de piksel kayması ortalama 0.849, en büyük 4.739 piksel
HATA B (R^T yerine R): görünüm 1 noktaları için 3B nokta hatası ortalama 1.4079 birim (R = I olan görünüm 0'da fark çıkmaz)
görünüm 0 pikselleri: görünüm 1 içinde 92.30 %, derinlikle tutarlı (görünür) 89.28 %, örtülü 3.02 %
görünüm 1 pikselleri: görünüm 0 içinde 92.38 %, derinlikle tutarlı 87.61 %
```

Çıktı 3: Gauss'larla yeniden görüntüleme.

```
=== 3. Geri izdüşürülmüş Gauss'lardan yeniden görüntüleme (N = 9216) ===
Gauss başına: μ (3), σ (1, izotropik), renk (3), opaklık (1); σ = 0,5 Z/f ; kaynak görünümde Z=2: σ = 0.01042 birim = 0.50 piksel
kaynak görünüm 0 yeniden çizim PSNR = 29.29 dB
yeni görünüm 1: PSNR (hepsi) = 22.45 dB; PSNR (görünüm 0'da da görülen 87.6 % piksel) = 28.96 dB; örtüşmesiz bölge = 14.32 dB
hiçbir şey çizmemek (siyah) PSNR = 13.16 dB (taban)
derinlik gürültüsü (çarpımsal: z (1 + σ_r ε), ε ~ N(0,1)); yeni görünüm 1 PSNR (görünür piksellerde):
  σ_r = 0.00: PSNR = 28.96 dB; görünüm 1'de ortalama piksel kayması = 0.000
  σ_r = 0.01: PSNR = 29.49 dB; görünüm 1'de ortalama piksel kayması = 0.094
  σ_r = 0.03: PSNR = 29.38 dB; görünüm 1'de ortalama piksel kayması = 0.281
  σ_r = 0.10: PSNR = 27.01 dB; görünüm 1'de ortalama piksel kayması = 0.963
ölçek: yalnız derinlik s kat (t1 aynı) ve derinlik + t1 birlikte s kat:
  s = 1.1: yalnız derinlik: PSNR = 29.15 dB;  derinlik ve t1 birlikte: s = 1 sonucuyla en büyük piksel farkı = 1.88e-06
  s = 2.0: yalnız derinlik: PSNR = 21.50 dB;  derinlik ve t1 birlikte: s = 1 sonucuyla en büyük piksel farkı = 0.00e+00
```

Çıktı 4: düzlem süpürme.

```
=== 4. Düzlem süpürme maliyet hacmi (MVSplat (2)-(6), öğrenmesiz) ===
elle örnek (6): D = 3, G = (2; 4; 6); softmax derinlik V = softmax(Ĉ) G
  tek tepe: Ĉ = [1.0, 3.0, 1.0], softmax = [0.106507, 0.786986, 0.106507], V = 4.000000, en büyük olasılık = 0.786986
  çift tepe: Ĉ = [3.0, 0.0, 3.0], softmax = [0.487856, 0.024289, 0.487856], V = 4.000000, en büyük olasılık = 0.487856
D = 64; ters derinlikte eşit aralıklı adaylar: d_1 = 1.5000 ... d_D = 8.0000; ilk üç aralık: [0.0196, 0.0201, 0.0207]; son üç: [0.401, 0.4526, 0.5149]
maliyet hacmi (D, H, W) = (64, 96, 96); değer aralığı [-10.788, 11.864]; en büyük olası (özdeş yama) = sqrt(C) = 12.124
GT derinliğe en yakın adayda ortalama maliyet = 9.429 ; bütün adaylarda ortalama = 3.342
  argmax                    : görünür piksellerde bağıl hata ortalama = 14.32 %, ortanca = 3.48 %, hata < 5 % olan piksel = 61.4 %
  softmax, sıcaklık 1       : görünür piksellerde bağıl hata ortalama = 19.13 %, ortanca = 14.45 %, hata < 5 % olan piksel = 23.7 %
  softmax, sıcaklık 4       : görünür piksellerde bağıl hata ortalama = 14.24 %, ortanca = 4.66 %, hata < 5 % olan piksel = 51.5 %
  softmax, sıcaklık 16      : görünür piksellerde bağıl hata ortalama = 13.81 %, ortanca = 3.48 %, hata < 5 % olan piksel = 60.5 %
seçilen sıcaklık 16 (öğrenilmiş ağ yerine: maliyeti keskinleştirir); en büyük softmax olasılığı: görünür pikseller 0.711, örtülü pikseller 0.755
derinlik üçlülerine göre bağıl derinlik hatası (görünür pikseller); kuram: 1 piksel disparite hatası için Δz = z² / (f B) (f B = 96 x 0,5 = 48):
  yakın (Z ortalama 2.86): ortalama 12.65 %, ortanca 2.05 %; kuram Δz/z = z/(fB) = 5.96 % (1 piksel)
  orta  (Z ortalama 4.10): ortalama 16.98 %, ortanca 8.69 %; kuram Δz/z = z/(fB) = 8.54 % (1 piksel)
  duvar (Z ortalama 6.50): ortalama 14.45 %, ortanca 3.48 %; kuram Δz/z = z/(fB) = 13.54 % (1 piksel)
öğrenmesiz iskelet: tahmin derinlikten Gauss -> yeni görünüm 1 PSNR (görünür pikseller) = 24.55 dB; GT derinlikle (bölüm 3) 28.96 dB
maliyet hacmi bellek: D x H x W x 4 bayt = 2.25 MB; MVSplat 256x256 (64x64 öznitelik, D=128) için D x H/4 x W/4 x 4 bayt = 2.00 MB
```

Çıktı 5: pixelSplat kovaları.

```
=== 5. pixelSplat: derinlik kovaları ve alfa = phi_z ===
elle örnek: Z = 4, d_near = 2, d_far = 6: b_z (z = 0..4) = [2.0, 2.4, 3.0, 4.0, 6.0]
  φ = [0.1, 0.6, 0.2, 0.1], z = 1: α = 0.600000; μ (δ = 0, o = 0) = [0.6, -0.3, 2.4]; δ = 0,1: [0.625, -0.3125, 2.5]
  ∂L/∂α = -0,5 ise ∂L/∂l_k = g φ_z (δ_zk - φ_k) = [0.03, -0.12, 0.06, 0.03] (toplam 6.9e-18)
(6): b_z = ((1 - z/Z)(1/d_near - 1/d_far) + 1/d_far)^-1, Z = 16, d_near = 1.5, d_far = 8.0
  z = 0: 1.5000 (= d_near);  z = Z: 8.0000 (= d_far)
  z=0..4: 1.5000, 1.5802, 1.6696, 1.7696, 1.8824; ardışık oran b_{z+1}/b_z ilk 1.0535, son 1.2708
  ters derinlik adımı sabit: 1/b_z - 1/b_(z+1) = 0.033854; = (1/d_near - 1/d_far)/Z = 0.033854
oyuncak: 1B yeni görünüm, kaymalar u(b) = f B / b; doğru kova z* = 9 (b = 2.8981), kayma 16.562 piksel; Gauss std = 1.5 piksel
  komşu kova kaymaları (piksel): 31.19, 29.56, 27.94, 26.31, 24.69, 23.06, 21.44, 19.81, 18.19, 16.56, 14.94, 13.31, 11.69, 10.06, 8.44, 6.81
alfa = phi_z ile eğitim (Adam lr 0,1; 600 adım; tek örnek/adım; 5 tohum): φ[z*] ve E[α] = Σ φ_z² 
  adım   0: φ[z*] ortalama 0.062 (en küçük 0.062, en büyük 0.062); E[α] ortalama 0.062
  adım  50: φ[z*] ortalama 0.439 (en küçük 0.061, en büyük 0.944); E[α] ortalama 0.687
  adım 100: φ[z*] ortalama 0.717 (en küçük 0.350, en büyük 0.972); E[α] ortalama 0.697
  adım 200: φ[z*] ortalama 0.964 (en küçük 0.928, en büyük 0.980); E[α] ortalama 0.931
  adım 400: φ[z*] ortalama 0.982 (en küçük 0.974, en büyük 0.987); E[α] ortalama 0.965
  adım 600: φ[z*] ortalama 0.987 (en küçük 0.983, en büyük 0.990); E[α] ortalama 0.974
  son adımda en büyük olasılıklı kova: 9, 9, 9, 9, 9 (doğru = 9)
nokta tahmini (derinlik d tek sayı, alfa = 1): kayıp gradyanı ∂L/∂d, başlangıç kovasına göre
  başlangıç kovası  2: kayma farkı  11.38 piksel; |∂L/∂d| = 1.246e-04
  başlangıç kovası  5: kayma farkı   6.50 piksel; |∂L/∂d| = 7.784e-01
  başlangıç kovası  7: kayma farkı   3.25 piksel; |∂L/∂d| = 9.712e+00
  başlangıç kovası  8: kayma farkı   1.62 piksel; |∂L/∂d| = 9.868e+00
  SGD lr 0,01, 600 adım, başlangıç kovası 2: d = 1.7189 (hedef 2.8981); kayıp 5.3174
  SGD lr 0,01, 600 adım, başlangıç kovası 7: d = 2.8981 (hedef 2.8981); kayıp 0.0000
  Adam lr 0,05, 600 adım, başlangıç kovası 2: d = 2.8981 (hedef 2.8981); kayıp 0.0000
  Adam lr 0,05, 600 adım, başlangıç kovası 7: d = 2.8981 (hedef 2.8981); kayıp 0.0000
```

Çıktı 6: LRM triplane ve sayımlar.

```
=== 6. LRM triplane ve sayımlar ===
XY düzlemi: piksel koordinatı q = (4.70, 2.70) -> hücre (4, 2), kesir (0.70, 0.70); dört ağırlık = 0.0900, 0.2100, 0.2100, 0.4900 (toplam 1.0)
nokta p = [0.3, -0.2, 0.55]; üç düzleme izdüşüm: XY=(0.30,-0.20), YZ=(-0.20,0.55), XZ=(0.30,0.55)
elle iki doğrusal (bilinear) ile grid_sample farkı en büyük = 0.000e+00
  T_XY(p) = [-0.36651, -0.52985, -0.59797, 0.53382]
  T_YZ(p) = [0.45804, -0.19765, 0.33971, 0.56062]
  T_XZ(p) = [-0.68266, -0.30861, -0.54963, 0.24376]
  toplam öznitelik (bu derste toplama; makale metni yalnız 'üçünü çıkarıp MLP'ye ver' der) = [-0.59113, -1.03612, -0.80789, 1.3382]
LRM sayımları: başlangıç belirteci 3x32x32 = 3072; son triplane 3x64x64x80 = 983040 sayı (1.88 MB, yarı duyarlık);
  aynı çözünürlükte yoğun 64^3 x 80 hacim = 20971520 sayı; oran 21.3x (triplane O(R^2), hacim O(R^3))
  384^3 sorgu noktası = 56623104; ışın başına 128 örnek, 128x128 görüntü = 2097152 örnek/görüntü
piksel hizalı Gauss sayısı (2 görünüm, 256x256): MVSplat (piksel başına 1) = 131072; pixelSplat (piksel başına 3) = 393216
  makale Şekil 1: 131K ve 393K (elle sayım ile uyumlu); parametre 12,0 M ve 125,1 M; encoder süresi 0,043 s ve 0,102 s (metin); PSNR 26,39 ve 25,89 (Tablo 1)
  tam 3DGS biçimi (Ders 28): 3 + 3 + 4 + 1 + 48 = 59 kayan nokta/Gauss; 131072 Gauss için 29.50 MB (float32)
  bu derste: 3 + 1 + 3 + 1 = 8 sayı/Gauss, 9216 Gauss
```

Çıktı 7: bellek ve süre.

```
tepe GPU belleği: 674.4 MB
toplam süre 7 sn
```

#### Çıktıyı okuma

- **Formül = kod.** Elle örneğin her ara sayısı çıktı 1'dedir: `X_c = (1; − 0,5; 4)`, görünüm 1 pikseli (73,95; 35,67), ölçek *s* = 2 için fark 0.
- **Yeniden izdüşüm hatası sıfırdır.** float64'te en büyük 2,84·10⁻¹⁴ piksel, float32'de 1,08·10⁻⁵ piksel (9 216 piksel).
- **Sıfır hata derinliği kanıtlamaz.** Işın uzunluğunu `Z_c` sanan Hata A'da görünüm 0 hatası yine ∼ 10⁻¹⁴ piksel, ama 3B nokta hatası ortalama 0,4230 birim ve ikinci görünümde ortalama 0,849 piksel (en büyük 4,739) kayma var.
- **Çapraz görünüm tutarlılığı.** Görünüm 0 piksellerinin %89,28'u ikinci görünümün derinliğiyle uyuşur; %3,02'u örtülüdür.
- **Yeniden görüntüleme.** Kaynak görünümde PSNR 29,29 dB (*κ* = 0,5 lekeleri hafif bulanıklaştırır). Yeni görünümde, iki görünümde birden görülen piksellerde 28,96 dB; bütün görüntüde 22,45 dB; örtüşmesiz bölgede 14,32 dB, siyah görüntünün tabanı 13,16 dB: görülmeyen bölge geri kurulmaz.
- **Derinlik gürültüsü.** Küçük gürültüde (*σ*ᵣ ≤ 0,03, kayma ≤ 0,3 piksel) PSNR düşmez, hatta hafif artar. Olası neden (ölçülmedi): bu aralıkta sınır geometri değil Gauss kapsamasıdır; düzenli piksel ızgarası yeni görünümde örtüşme izi bırakır, gürültü bunu dağıtır. *σ*ᵣ = 0,10 (kayma ≈ 1 piksel) için PSNR belirgin düşer. Kayma sütunu geometrik hatanın asıl ölçüsüdür.
- **Ölçek.** Yalnız derinliği 2 katlamak PSNR'yi 21,50 dB'ye düşürür; derinlik ve *t* birlikte katlanırsa görüntü aynıdır (fark ≤ 2·10⁻⁶).
- **Düzlem süpürme.** Doğru derinliğe en yakın adayda ortalama maliyet 9,429, bütün adaylarda 3,342. Ham softmax (sıcaklık 1) ortanca hatası 14,45 %; sıcaklık 16 için 3,48 % ve argmax ile aynı. Ortalama hata (13,81 %) ortancanın çok üstünde: kötü eşleşen az piksel (tekrarlı dama, düz bölge) ortalamayı şişirir. Derinliğe göre ortanca hata yakında 2,05 %, duvarda 3,48 %; kuram *Z*/(*fB*) 1 piksel hatası için %5,96 ve %13,5'tir.
- **Öğrenmesiz iskelet.** Tahmin derinlikten kurulan Gauss'larla yeni görünüm PSNR 24,55 dB; kesin derinlikle 28,96 dB. Aradaki fark derinlik kalitesidir; öğrenilmiş bir ağ (U-Net iyileştirme, dikkat) bu farkı kapatmak içindir.
- **pixelSplat oyuncağı.** Beş tohumun hepsinde *ϕ* doğru kovada (*z*⋆ = 9) toplanır: ϕ[*z*⋆] 0,062 → 0,987 (adım 600), `E[α] = Σ ϕ_z^2` 0,062 → 0,974. Nokta tahmininde başlangıç doğru kovadan 11,38 piksel uzaktaysa |∂*L*/∂*d*| = 1,2·10⁻⁴ (yerel destek); SGD ile 600 adımda yerinden kıpırdamaz (kayıp 5,3174). Adam aynı başlangıçtan çıkar: Adam gradyan büyüklüğünü normalleştirdiği için; bu oyuncakta boş uzayda arka plan öznitelikleri örtmediğinden makalenin ikinci sorunu (§3) modellenmiyor.
- **Sayımlar.** 2×256² piksel: MVSplat 131 072, pixelSplat 393 216 Gauss; makale Şekil 1'deki 131K ve 393K ile uyuşur. Triplane 983 040 sayı, aynı çözünürlükte hacim 20 971 520 (21,3×). Tam 3DGS biçimiyle 131 072 Gauss 29,50 MB (59 sayı/Gauss).

![Üst sıra: görünüm 0, kesin derinlik, görünüm 1, görünüm 0'da da görülen bölge. Alt sıra: kesin derinlikle kurulan yeni görünüm, düzlem süpürme derinliği, tahmin derinlikle kurulan yeni görünüm, bağıl derinlik hatası](gorsel/k4-sek-04.png)

*Şekil 4. Sentetik sahne. Üstte girdi, kesin derinlik, hedef görünüm ve iki görünümde birden görülen piksel maskesi. Altta kesin derinlikle geri izdüşürülmüş Gauss'ların yeni görünümü (sol siyah bant ve örtülen yerler görülmeyen bölgedir), düzlem süpürme derinliği, onunla kurulan görünüm ve bağıl derinlik hatası (0…0,2). Dama dokusunun tekrarı derinlikte dikey şeritler bırakır.*

![Üç pikselde maliyet profili, kova olasılıklarının eğitim boyunca yakınsaması ve kova kayma ilişkisi](gorsel/k4-sek-05.png)

*Şekil 5. Solda üç pikselde maliyet profili (dikey noktalı çizgi gerçek derinlik): duvar pikselinde (gerçek *Z* = 6,5) maliyet 4 ile 8 arasında geniş bir platoda kalır: uzak adaylar görüntüde birbirine çok yakın düştüğü için ayırt edilemez. Zemin ve küre piksellerinde de tepe geniştir. Ortada `α = ϕ_z` ile kova olasılıklarının yakınsaması (5 tohum ortalaması). Sağda kova numarasından yeni görünümdeki kaymaya *u* = *fB*/*b* eşlemesi.*

### Sık yapılan hatalar

**Hata 1: Işın uzunluğunu Z\_c sanmak.** Belirti: kaynak görünümde yeniden izdüşüm hatası ∼ 10⁻¹⁴ (test geçer), ama yeni görünüm kayar. Ölç (çıktı 2): 3B nokta hatası ortalama 0,4230 birim; ikinci görünümde ortalama 0,849, en çok 4,739 piksel. Çözüm: derinlik haritası hangi tanımdaysa (`Z_c` ya da uzaklık) geri izdüşürmede aynı tanımı kullan; `d_(c,z) = 1` ise *z* derinliğidir. Testi ikinci görünümde yap.

**Hata 2: Rᵀ yerine R kullanmak.** Belirti: *R* = *I* olan görünümde kimse fark etmez; döndürülmüş görünümde noktalar dağılır. Ölç: görünüm 1 noktalarında 3B hata ortalama 1,4079 birim. Çözüm: `X_w = R^T (X_c − t)`; testi dönmüş kamerayla yap.

**Hata 3: Derinlik ölçeğini poz ölçeğinden ayırmak.** Belirti: derinlik doğru görünür, yeni görünüm kayar. Ölç: derinliği 2 ile çarp, *t* sabit kalsın: PSNR 21,50 dB (kesin derinlikle 28,96). Derinlik ve *t* birlikte 2 katsa fark 0. Çözüm: derinlik adayları ve pozlar aynı birimde olsun; SfM pozlarının keyfî ölçeğini ağ içinde çöz (pixelSplat §4.1) ya da sahneyi normalize et.

**Hata 4: Softmax derinliğini sivri sanmak ve sıcaklığı unutmak.** Belirti: tek yüzeye ait olması gereken pikselde derinlik iki yüzeyin ortasına düşer ("uçan nokta"); ham softmax bulanık. Ölç: çift tepe *Ĉ* = (3; 0; 3), *G* = (2; 4; 6): *V* = 4,000000, *d* = 4 olasılığı 0,024289. Ham softmax (sıcaklık 1) ortanca bağıl hata 14,45 %, sıcaklık 16 ile 3,48 %. Çözüm: maliyeti öğrenilmiş katmanla keskinleştir (MVSplat (5)), güveni (max *p*) opaklığa ver, ya da argmax/dağılım örnekle.

**Hata 5: Görülmeyen bölgeyi ölçüte katmak.** Belirti: PSNR düşük, ama hatayı yapan geometri değil, girdide olmayan bölge. Ölç: yeni görünümde bütün görüntü 22,45 dB, iki görünümde birden görülen piksellerde 28,96 dB, örtüşmesiz bölgede 14,32 dB (siyah 13,16). Çözüm: görünür maskeyi (çapraz görünüm tutarlılığı) ayrı raporla; örtüşmesiz bölgeyi üretken önsel doldurur (TRELLIS gibi hatlar).

**Hata 6: Derinliği tek sayı olarak regresyonla tahmin edip yerel enküçüğe takılmak.** Belirti: Gauss yanlış derinlikte kalır, gradyan yok. Ölç (çıktı 5): doğru kovadan 11,38 piksel uzak başlangıçta |∂*L*/∂*d*| = 1,246·10⁻⁴; SGD (lr 0,01) 600 adımda *d* = 1,7189 (hedef 2,8981), kayıp 5,3174. Çözüm: derinliği kova olasılıkları olarak tahmin et ve `α = ϕ_z` ile gradyanı olasılığa ak (pixelSplat); makalede doğrudan regresyona göre ≈ 1,5 dB kazanç.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** *f* = 96, *c* = (48; 48), *R* = *I*, *t* = 0. Piksel (60; 24), `Z_c = 5`. `X_c` nedir?

a) (12; − 24; 5)

b) (0,125; − 0,25; 5)

c) (0,625; − 1,25; 5)

d) (−0,625; 1,25; 5)

**Soru 2.** Sahne ve ikinci kameranın ötelemesi birlikte 3 ile çarpılırsa (iç parametreler aynı) ikinci görüntüdeki pikseller ne olur?

a) 3 kat uzaklaşır

b) 3 kat yaklaşır

c) yalnız *u*′ değişir

d) değişmez

**Soru 3.** pixelSplat (6): *Z* = 4, *d*ₙₑₐᵣ = 2, `d_far = 6`. *b*₂ kaçtır?

a) 4,0

b) 3,0

c) 2,5

d) 3,5

**Soru 4.** *ϕ* = (0,1; 0,6; 0,2; 0,1), *z* = 1 örneklenmiş, *g* = ∂ℒ/∂α = −0,5. ∂ℒ/∂*l*2 kaçtır?

a) −0,12

b) 0,03

c) 0,18

d) 0,06

**Soru 5.** MVSplat gibi piksel başına 1 Gauss, 4 girdi görünümü, her biri 256×256. Kaç Gauss çıkar? (pixelSplat'ın piksel başına 3 Gauss'u kullanılsaydı kaç olurdu?)

a) 65 536; 196 608

b) 196 608; 589 824

c) 262 144; 786 432

d) 1 048 576; 3 145 728

### Kendin yap

1. **İkinci görünümde disparite.** *f* = 96, *c* = (48; 48). Kamera 0: *R* = *I*, *t* = 0. Kamera 1: dönmemiş, *C*₁ = (0,5; 0; 0). Kamera 0'ın pikseli (84; 40), `Z_c = 3`. Nokta kamera 1'de nereye düşer? Disparite *fB*/*Z* ile uyuşuyor mu? **Cevap:**  `d_c = ((84 − 48)/96, (40 − 48)/96, 1) = (0,375; − 0,083333; 1)`. `X_c = 3d_c = (1,125; − 0,25; 3)`. Kamera 1: *R*₁ = *I*, `X_c1 = X_w − C_1 = (0,625; − 0,25; 3)`. *u*′ = 96·0,625/3 + 48 = 20 + 48 = 68; *v*′ = 96·(−0,25)/3 + 48 = −8 + 48 = 40. *v*′ = *v* (dönmemiş, yan yana). *u* − *u*′ = 84 − 68 = 16 = *fB*/*Z* = 96·0,5/3 ✓.
2. **Softmax derinlik.** *G* = (2; 3; 5; 8), *Ĉ* = (0; 2; 2; 0). *p*, *V* ve max *p* nedir? *V* hangi adayların arasındadır? Sonuç neden iyi bir yüzey derinliği olmayabilir? **Cevap:**  `e^(Ĉ) = (1; 7,389056; 7,389056; 1)`, toplam 16,778112; *p* = (0,059601; 0,440399; 0,440399; 0,059601). *V* = 0,059601·2 + 0,440399·3 + 0,440399·5 + 0,059601·8 = 0,119202 + 1,321197 + 2,201995 + 0,476808 = 4,119202. max *p* = 0,440399. *V* aday 3 ile 5 arasındadır ve ikisi de eşit olasılıklıdır: iki tepe varsa ortalama (4,12) ikisinin ortasındadır, o derinlikte hiçbir aday yoktur. Aynı *V*'yi düşük güven (0,44) izler: opaklığı düşük kalır.
3. **Gauss sayısı ve bellek.** 4 görünüm, 256×256, piksel başına 1 Gauss. Tam 3DGS biçimi (3 + 3 + 4 + 1 + 48 = 59 sayı) ve bu dersin sade biçimi (8 sayı) için float32 bellek (1 MB = 2²⁰ bayt) kaç MB? Triplane *R* = 128, `d_T = 32` ile aynı boyutta yoğun hacmin sayı oranı nedir? **Cevap:**  *N* = 4·65 536 = 262 144 = 2¹⁸. Tam biçim: 2¹⁸·59·4 = 59·2²⁰ bayt = 59,00 MB. Sade biçim: 2¹⁸·8·4 = 8·2²⁰ = 8,00 MB. Triplane: 3·128²·32 = 1 572 864 sayı; hacim 128³·32 = 67 108 864. Oran 128/3 = 42,67: triplane/hacim oranı 3/*R* ile ters büyür.

## Cevaplar

### Konu 1: NeRF: hacimsel görüntüleme türetmesi

#### Önce hatırla

**Soru 1.** İç parametre matrisi *K*, dış parametreler *R*, *t* (dünya → kamera). Kamera merkezi *C* = −*R*ᵀ*t*. Piksel (*u*, *v*) için yön *d* ∝ *R*ᵀ*K*⁻¹(*u*, *v*, 1)ᵀ; birim uzunluğa normalize edilir. Işın *r*(*λ*) = *C* + *λd*. Bu derste *o* = *C* ve parametre adı *t* olur.

**Soru 2.** SfM (COLMAP) her görüntü için *K*, *R*, *t* ve seyrek nokta bulutu verir. NeRF yalnız bu pozları ve görüntüleri alır; her pikselin ışınını pozdan üretir. Poz yanlışsa ışın yanlış yere bakar ve aynı 3B noktaya giden pikseller çelişir. Makale gerçek sahnelerde pozu COLMAP'ten alır (§5.3).

**Soru 3.** Ters dönüşüm: *x* = *F*⁻¹(*u*). Çünkü *P*(*F*⁻¹(*u*) ≤ *x*) = *P*(*u* ≤ *F*(*x*)) = *F*(*x*). Bu derste *F* parçalı doğrusaldır ve tersi kapalı biçimde yazılır.

#### Kendini sına

**Soru 1: b)** Doğru: *σδ* = 0,6; `e^(−0,6) = 0,5488`; *α* = 1 − 0,5488 = 0,4512. 0,6 yalnız *σδ*'dır. 0,5488 kutunun *geçirgenliğidir* (1 − *α*). 0,3 yalnız *δ*'dır.

**Soru 2: d)** Doğru: *T* = (1; 0,5; 0,25), *w* = (0,5; 0,25; 0,125), toplam 0,875 = 1 − *T*₄ = 1 − 0,5³. 1 yalnız sonsuz kutuda (ya da *α* = 1) olur. 0,75 iki kutunun toplamıdır. 0,5 yalnız ilk kutudur.

**Soru 3: a)** Doğru: parçalı sabit yoğunlukta (3) integralin tam değeridir; telescoping toplamı `1 − e^(−σ(t_f−t_n))` verir. Çıktı 1a: her *N*'de hata ≤ 2,22·10⁻¹⁶, düzensiz 10 kutuda 3,33·10⁻¹⁶. Hata yalnız *σ* kutu içinde *değiştiğinde* çıkar (çıktı 1b).

**Soru 4: c)** Doğru: her koordinat için 2*m* = 20 (sin ve cos); üç koordinat 60. 20 tek koordinattır. 30 yalnız sinüsleri sayar. 120 iki kez sayar. Yön için *m* = 4: 24.

**Soru 5: c)** Doğru: *F* = (0; 0,05; 0,45; 0,55; 0,85; 1); *u* = 0,5 kutu 3'te (0,45 ≤ *u* < 0,55). *t* = 3,0 + 0,05/0,10·0,5 = 3,25 (çıktı 3). 3,00 kutunun başıdır (*u* = 0,45). 3,50 kutunun sonudur (*u* = 0,55). 2,75 kutu 2'nin içindedir (*u* ≤ 0,45).

### Konu 2: 3D Gaussian Splatting

#### Önce hatırla

**Soru 1.** *X*ₖ = *RX* + *t* (bu derste *R* yerine *W* yazılır). Sonra *u* = *f*ₓ *x*ₖ/*z*ₖ + *c*ₓ, `v = f_yy_k/z_k + c_y`. Bölme *z*ₖ'ye olduğu için izdüşüm doğrusal değildir. Bu dersin ana zorluğu budur.

**Soru 2.** `α_i = 1 − e^(−σ_iδ_i)`, \(T\_i=\prod\_{j

**Soru 3.** *Y* ∼ 𝒩(*A*μ + *b*, *A*Σ*A*⊤): afin dönüşüm Gauss'u Gauss olarak bırakır. Marjinal: ortalama vektörün ve kovaryansın ilgili satır-sütunlarını al; Σ'nın sol üst 2×2 bloğu, ilk iki bileşenin marjinal kovaryansıdır.

#### Kendini sına

**Soru 1: a)** Doğru: ∂*u*/∂*z* = −*f*ₓ*x*/*z*² = −500·0,5/16 = −15,625. +15,625 işareti unutur. −3,90625 *z*³'e böler. 125 = *f*ₓ/*z* *J*₁₁'dir.

**Soru 2: b)** Doğru: *T* = (1; 0,6); 0,4·1 + 0,6·0,5·0,2 = 0,4 + 0,06 = 0,46. 0,50 geçirgenliği unutur (0,4 + 0,5·0,2). 0,30 sırayı ters alır (0,5·0,2 + 0,5·0,4·1). 0,52 ikinci Gauss'un *α*'sını atlar (0,4 + 0,6·0,2).

**Soru 3: c)** Doğru: derece 0-3 için 1 + 3 + 5 + 7 = 16 taban; kanal başına 16 katsayı, üç kanal 48. 16 tek kanaldır. 27 derece 2 için RGB'dir (9·3). 64 4²·4 gibi yanlış sayımdır.

**Soru 4: d)** Doğru: varyans 0,0159 + 0,3 = 0,3159; standart sapma √(0,3159) = 0,562. 0,126 = √(0,0159) genişletmesiz değerdir. 0,300 yalnız eklenen varyanstır. 0,316 varyansın kendisidir, standart sapma değil.

**Soru 5: a)** Doğru: hacim `s_x s_y s_z`'dir; her yavru 1/1,6³ = 0,244 katıdır; iki yavru 2·0,244 = 0,488. 1,000 tam korunum olurdu. 0,625 = 1/1,6 tek eksendir. 0,781 = 2/1,6² iki eksendir.

### Konu 3: Proje: Sıfırdan 2B Gaussian rasterizasyonu

#### Önce hatırla

**Soru 1.** *T**i* = ∏*j*<*i* (1 − α*j*) = (1; 0,7; 0,35). *w* = (0,3; 0,35; 0,07). *Ĉ* = (0,3; 0,35; 0,07) (kanal sırası R, G, B). Kalan geçirgenlik *T*₄ = 0,28 = 1 − Σ *w*.

**Soru 2.** det = 4·2 − 1 = 7. Σ′−1 = 1/7`[[2, −1], [−1, 4]]` (köşegen yer değiştirir, dış girdi işaret çevirir). *d*ᵀΣ′⁻¹*d* = (2 − 2 + 4)/7 = 4/7 = 0,571429. `G = e^(−0,285714) = 0,751477`.

**Soru 3.** *θ* ← *θ* − lr·*m̂*/(√(*v̂*) + *ε*). Gradyan işareti kararlıysa *m̂*/√(*v̂*) ≈ ±1; adım ≈ lr. Gradyanın ölçeği *m̂* ve √(*v̂*)'de birlikte çarpılır, oran değişmez. Bu yüzden öğrenme oranı *parametrenin birimine* göre seçilir: piksel cinsinden konum için 0,15, ham renk için 0,03 gibi.

#### Kendini sına

**Soru 1: a)** Doğru: Σ₁₂ = cos *θ* sin *θ* (*s*₁² − *s*₂²) = 0,866·0,5·12 = 5,196. 10,392 sin *θ* çarpanını unutur. 6,000 cos *θ*'yı unutur. 0,866 ölçek farkını *s*₁² − *s*₂² yerine *s*₁ − *s*₂ = 2 alır.

**Soru 2: b)** Doğru: *T* = (1; 0,5); 0,5·1 + 0,5·0,4·0,2 = 0,5 + 0,04 = 0,54. 0,58 geçirgenliği unutur (0,5 + 0,4·0,2). 0,38 sırayı ters alır (0,4·0,2 + 0,6·0,5·1). 0,70 ikinci terimde *c*₂ = 0,2 yerine *c*₁ = 1 kullanır (0,5 + 0,5·0,4·1).

**Soru 3: c)** Doğru: 2000·4096·4 = 32 768 000 bayt = 31,25 MB. 125 parçasız *P* = 16384 içindir. 7,81 *P* = 1024 içindir. 62,5 float64'tür.

**Soru 4: d)** Doğru: *m̂* ve √(*v̂*) aynı oranda ölçeklenir; *m̂*/(√(*v̂*) + *ε*) değişmez (*ε* küçük olduğu sürece). Bu yüzden Adam'da öğrenme oranı gradyanın ölçeğine değil parametrenin birimine göre seçilir. Düz SGD'de adım iki kat büyürdü.

**Soru 5: a)** Doğru: alan ∝ *s*₁*s*₂; her yavru 1/1,6² = 0,390625 katı, iki yavru 0,78125. 0,488 3B değeridir (2/1,6³, Konu 2). 1,000 tam korunumdur. 0,625 = 1/1,6 tek eksendir.

### Konu 4: İleri beslemeli 3B yeniden kurma

#### Önce hatırla

**Soru 1.** *K*⁻¹*p̃* = ((72 − 48)/96, (36 − 48)/96, 1) = (0,25; − 0,125; 1). `X_c = Z_cK^(−1) p̃ = (1; − 0,5; 4)`. İleri yön: `KX_c = (96·1 + 48·4, 96·(−0,5) + 48·4, 4) = (288; 144; 4)`; üçüncü bileşene bölünce (72; 36). Geri gidip gelmek özdeşliktir.

**Soru 2.** *d* = *fB*/*Z* = 96·0,5/4 = 12 piksel. *Z* = 2 için 24 piksel: disparite derinlikle ters orantılıdır. Bu yüzden düzlem süpürmede derinlik adaylarını ters derinlikte eşit aralıklı seçeriz: her aday görüntüde eşit adımlık kayma verir.

**Soru 3.** *T* = (1; 0,5). *Ĉ* = 0,5·1 + 0,5·0,4·0,2 = 0,54. Bu derste kullanacağın rasterleştirici budur: Gauss'lar *z* ile sıralanır, \(T\_i=\prod\_{j

#### Kendini sına

**Soru 1: c)** Doğru: `d_c = ((60 − 48)/96, (24 − 48)/96, 1) = (0,125; − 0,25; 1)`; `X_c = 5d_c = (0,625; − 1,25; 5)`. (12; − 24; 5) *f*'ye bölmeyi unutur. (0,125; − 0,25; 5) *x* ve *y*'yi `Z_c` ile çarpmaz. (−0,625; 1,25; 5) işareti çevirir.

**Soru 2: d)** Doğru: `X_c′ → 3X_c′` ve projektif bölme 3'ü atar. Bu ölçek belirsizliğidir (pixelSplat §4.1). Yalnız derinliği çarpıp *t*'yi sabit bırakmak ise görüntüyü bozar.

**Soru 3: b)** Doğru: *b*₂ = (0,5·(1/2 − 1/6) + 1/6)⁻¹ = (1/6 + 1/6)⁻¹ = 3. 4,0 doğrusal orta noktadır; (6) disparite uzayında düzgündür. `1/b_z` eşit adımlı olduğundan *b*₂ harmonik ortalamadır.

**Soru 4: d)** Doğru: `gϕ_z (δ_zk − ϕ_k) = −0,5·0,6·(0 − 0,2) = 0,06`. −0,12 *k* = *z* = 1 içindir. 0,03 *k* = 0 ve *k* = 3 içindir. 0,18 işaretsiz ve *ϕ*₂ yerine `ϕ_z` kullanır.

**Soru 5: c)** Doğru: 4·256² = 262 144; piksel başına 3 ile 786 432. 65 536 tek görünümdür. 196 608 3 görünümdür. 1 048 576 512² çözünürlüktür.

## Ders özeti

- Üç kutuda σδ = (0,25; 1,5; 0,5) için opaklıklar 0,221199; 0,776870; 0,393469'dur. Geçirgenlik 1; 0,778801; 0,173774 ve ışının sonunda *T*4 = 0,105399 olur. Ağırlıkların toplamı 0,894601 = 1 − *T*4'tür; derinlik 2,160090'dır.
- *z* ekseninde 30° dönme ve *s* = (0,2; 0,1; 0,05) için Σ11 = 0,0325, Σ22 = 0,0175 ve Σ12 = 0,012990 çıkar. Ekran kovaryansı Σ′11 = 508,4229, Σ′22 = 273,5901 ve Σ′12 = 202,6695'tir; standart sapmalar 22,5482 ve 16,5406 piksel, korelasyon 0,5434'tür.
- Gauss 1 için Σ = (13,3; 5,196152; 7,3), det = 70,09 ve *q* = 0,521884'tür. Ağırlık α1 = 0,616260 çıkar; Gauss 2 için α2 = 0,486738'dir.
- Piksel (72; 36) ve derinlik 4 için *Xc* = (1; −0,5; 4) olur ve yeniden izdüşüm hatası 0'dır. İkinci görünümde aynı nokta (73,9478; 35,6654)'e düşer. Yalnız derinliği iki katlamak görünüm 1'de 6,40 piksel kaymaya yol açar; bu yüzden yeniden izdüşüm sınaması derinliği doğrulamaz.

## Gezinme

- Önceki ders: Derin Öğrenme 6.6 — Az adımlı üretim, kontrol ve video (yakında)
- Sonraki ders: yok
- Aşama dizini: [Derin Öğrenme 6 — Üretken modeller ve 3B görü: dizin](https://rose-omer.github.io/ml-yol-haritasi/asama-6/index.html)
- Kod (depo): [https://github.com/rose-omer/ml-yol-haritasi](https://github.com/rose-omer/ml-yol-haritasi)

## Kaynaklar

Kaynak 1: [Mildenhall ve ark. — NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis (2020)](https://arxiv.org/abs/2003.08934) — Konu 1: §3 (ışıma alanı ve ağ), §4 ((1), (2), (3), alfa birleştirme), §5.1 ((4) konum kodlaması), §5.2 ((5) hiyerarşik örnekleme), §5.3 ((6) kayıp, eğitim ayrıntıları), §6.4 ve Tablo 2 (kaldırma çalışması), Tablo 1 (PSNR, SSIM, LPIPS). Konu 2: görüntüleme formülü ve *T*ᵢ, Konu 1.

Kaynak 2: [Kerbl ve ark. — 3D Gaussian Splatting for Real-Time Radiance Field Rendering (2023)](https://arxiv.org/abs/2308.04079) — Konu 1: Instant-NGP'nin karşılaştırma yöntemi olarak anılışı; asıl işleniş Konu 2'de. Konu 2: §3 ((1)-(3), görüntü oluşumu), §4 ((4) Gauss, (5) Σ′, (6) Σ), §5.1 ((7) kayıp, etkinleştirmeler), §5.2 (yoğunluk denetimi, Şekil 4), §6 (döşeme rasterleştirici), §7.1 (uygulama), Ek A (türevler), Ek C (sıralama, sayısal kararlılık), Şekil 1. Konu 3: §3 ((3) nokta tabanlı birleştirme), §4 ((4) Gauss, (6) Σ), §5.1 (etkinleştirmeler, (7) kayıp), §5.2 (yoğunluk denetimi, Şekil 4), §6 (döşeme rasterleştirici), §7.1 (uygulama), Ek B (Algoritma 1), Ek C (*α* eşikleri).

Kaynak 3: [Hong ve ark. — LRM: Large Reconstruction Model for Single Image to 3D (2023)](https://arxiv.org/abs/2311.04400) — Konu 4: Özet; §3.1-3.2 (DINO kodlayıcı, kamera özniteliği *c* ∈ ℝ20, triplane, (3)-(5)); §3.3 (triplane NeRF); §3.4 (6) kayıp; §4 (veri, uygulama, *λ* = 2,0).

Kaynak 4: [Charatan, Li, Tagliasacchi, Sitzmann — pixelSplat: 3D Gaussian Splats from Image Pairs for Scalable Generalizable 3D Reconstruction (2023)](https://arxiv.org/abs/2312.12337) — Konu 4: §3 (yerel enküçükler); §4.1 (ölçek belirsizliği, epipolar kodlayıcı, (2)); §4.2 ((5) nokta tahmini, (6) kovalar, (7) *μ*, `α = ϕ_z`, Algoritma 1); §5 (Tablo 1, ablasyonlar Q1b, Q2).

Kaynak 5: [Chen ve ark. — MVSplat: Efficient 3D Gaussian Splatting from Sparse Multi-View Images (2024)](https://arxiv.org/abs/2403.14627) — Konu 4: §3.1 (düzlem süpürme, (2)-(6)); §3.2 (Gauss parametreleri, geri izdüşürme); §3.3 (kayıp); §4.1 (veri, *D* = 128); Şekil 1 ve Tablo 1.

Takıldığın adımı yorumlara yaz; ders numarasını ve adımı belirt.
