# Derin Öğrenme 5.7 — Bölütleme: FCN, U-Net, Mask R-CNN, Mask2Former ve SAM

Derin Öğrenme Türkçe · Aşama 5 · Ders 5.7 · Okuma süresi: yaklaşık 157 dk

**Bu dersin sonunda:**

- Anlamsal, örnek ve panoptik bölütlemeyi ayırır, FCN, U-Net ve DeepLab'i (ASPP dahil) kurar, Dice kaybını türetir, mIoU'yu karışıklık matrisinden hesaplarsın.
- Mask R-CNN'in maske başlığını, maske AP'sini, RLE kodlamasını ve PQ = SQ × RQ ayrışımını türetir, PQ eşleşmesinin tekliğini ispatlarsın.
- Maske sınıflandırma paradigmasını, MaskFormer sorgularını, maskeli dikkati ve nokta örneklemeli kaybı açıklar, tek mimariyle üç görev için çıkarım kuralını yazarsın.
- SAM'in istemli bölütlemesini, belirsizlik için üç maskeyi, SAM 2'nin bellek dikkatini ve SAM 3'ün kavram bölütlemesini açıklarsın.
- mIoU, Dice, maske AP, PQ, maskeli dikkat maskesi ve maske eşleme maliyetini sıfırdan yazar, SAM 2 ve SAM 3 ile kare başına süreyi ölçersin.

## Bu derste

- Konu 1: Anlamsal bölütleme: FCN, U-Net, DeepLab
- Konu 2: Örnek ve panoptik bölütleme: Mask R-CNN ve PQ
- Konu 3: Mask2Former: maske sınıflandırma ile bölütleme
- Konu 4: SAM, SAM 2 ve SAM 3

## Konu 1: Anlamsal bölütleme: FCN, U-Net, DeepLab

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 0001).** *H* = 20, çekirdek *k* = 3, genişletme *d* = 2, dolgu *p* = 2, adım *s* = 1 olan evrişimin çıkış boyu nedir?

**Soru 2 (Ders 0003).** `ConvTranspose2d` (*k* = 4, *s* = 2, *p* = 1) *n*×*n* girdiyi kaç boyuna taşır? Neden "transpoze"?

**Soru 3 (Ders 0014).** iki piksel kümesi *A* ve *B*. |*A*| = 6, |*B*| = 8, |*A* ∩ *B*| = 4. IoU nedir?

### Neden gerekli

Tespit (Ders 0014-0021) nesneye bir kutu verir. Birçok iş kutuyla yetmez: tarlada hastalıklı yaprak alanı, hücre sınırı, yol yüzeyi, kusur yüzeyi, tıbbi görüntüde organ hacmi. Bu işlerde istenen şey her pikselin sınıfıdır. Bu göreve anlamsal bölütleme (semantic segmentation) denir.

Bu ders üç fikir kurar. Hepsi sonraki derslerin (0025 Mask R-CNN ve panoptik, 0026 Mask2Former, 0027 SAM) altyapısıdır:

- **Yoğun çıktı (FCN).** Sınıflandırma ağını her girdi boyunda çalışan bir "sınıf haritası" üretecine çevir; kaba haritayı piksele kadar büyüt.
- **Çözünürlüğü geri kazanmak (U-Net, DeepLab).** Kodlayıcı çözünürlüğü düşürür, anlam kazanır. Sınır piksel hassasiyetinde ister. İki çözüm: yüksek çözünürlüklü haritaları çözücüye taşımak (atlama bağlantısı) ya da çözünürlüğü hiç düşürmeyip alıcı alanı genişletilmiş evrişimle büyütmek.
- **Doğru kayıp ve doğru ölçüt.** Piksellerin %0,24'ü küçük bir sınıfa aitse "piksel doğruluğu" %99 çıkar ve hiçbir şey söylemez. Sınıf ağırlıkları, Dice kaybı, mIoU ve sınır F1 bu sorunun araçlarıdır.

Her sayıyı bu derste kendi yazdığımız kodla doğruluyoruz: elle örnekler, transpoze evrişimin örtüşme sayıları, ResNet-50'nin çıkış adımına göre FLOP'u ve sentetik şekil verisinde küçük bir U-Net'in birkaç tohumla eğitimi.

### Sezgi

Sınıflandırma ağı görüntüyü küçük bir vektöre sıkıştırır. Bölütleme bu sıkıştırmayı geri almak zorundadır. Bunun için üç araç vardır ve her model onları farklı karıştırır:

1. **Küçült, büyüt.** FCN: evrişim ve havuzlamayla 32 kat küçült, sınıf skorlarını öğrenilen (ya da çift doğrusal) yukarı örnekleme ile büyüt.
2. **Küçült, büyüt, ve eski haritaları geri getir.** U-Net: her çözünürlükteki kodlayıcı haritası aynı çözünürlükteki çözücüye kopyalanır. Çözücü "ne" bilgisini derinden, "nerede" bilgisini yakından alır.
3. **Hiç küçültme, ama uzağı gör.** DeepLab: son bloklarda adımı kaldır, yerine genişletilmiş evrişim koy. Harita 8 ya da 16 kat küçük kalır, alıcı alan değişmez. ASPP aynı haritaya birkaç farklı genişletme oranıyla bakar.

![U-Net kanal planı: kodlayıcı, atlama bağlantıları, çözücü](gorsel/k1-sek-01.png)

*Şekil 1. U-Net'in iki yolu. Soldaki kodlayıcı çözünürlüğü yarıya, kanalı ikiye katlar. Sağdaki çözücü yukarı evrişimle çözünürlüğü iki katına çıkarır, aynı çözünürlükteki kodlayıcı haritasını (kesikli oklar) kanal ekseninde yapıştırır ve iki evrişimle kanalı yarıya indirir. Çözücüdeki "64+64 → 64": 64 kanal yukarı evrişimden, 64 kanal atlamadan gelir; evrişimler sonucu 64'e indirir.*

Sezginin sınaması: aynı ağı atlamalar olmadan eğittiğimizde 12×12'lik dipten 96×96'ya yalnız yukarı örnekleme kalır. Küçük nesneler (5-7 piksel) bu yolda kaybolur. Kod bölümünde ölçeceğiz: küçük sınıfın IoU'su atlamalı ağda 0,57 (tohum başına 0,33-0,69), atlamasızda 0,00. Büyük şekillerin IoU'su ise yalnız 0,004-0,02 düşüyor.

### Matematik: adım adım

**Gösterim.** Görüntü *I* ∈ ℝ³ˣᴴˣᵂ. Piksel kümesi Ω, |Ω| = *HW*. *K* sınıf, ℓ: Ω → {0, …, *K* − 1} gerçek etiket. Ağ her piksel için *K* skor (logit) *a*ₖ(*x*) verir; olasılık `p_k (x) = e^(a_k(x))/Σ_(k′) e^(a_(k′)(x))` (U-Net §3, softmax). Karışıklık matrisi *C* ∈ ℕᴷˣᴷ: *C*ᵢⱼ, gerçek sınıfı *i* ve tahmini *j* olan piksel sayısı. Aşama 3 gösterimi geçerlidir: skaler *x*, vektör kalın değil, devrik ^⊤.

#### 1. Üç görev: anlamsal, örnek, panoptik

Kaynak: Panoptic Segmentation §1 (1801.00868). Makale iki tür bölge ayırır:

- **Şeyler (things):** sayılabilir nesneler: insan, araba, alet.
- **Dokular (stuff):** biçimsiz, sayılamayan bölgeler: çim, gökyüzü, yol.

![Tablo](gorsel/k1-tab-01.png)

Bu ders yalnız birincisini kurar. Örnek ve panoptik Ders 0025'tedir. Panoptikte dokuların örnek numarası yoktur (makale: dokularda numara kullanılmaz). Bu yüzden panoptik, anlamsalın üst kümesidir: örnek numarasını silersen anlamsal etiketi elde edersin.

#### 2. FCN: tam bağlı katmandan evrişime

Kaynak: FCN §3.1, Şekil 2 (1411.4038). Sınıflandırma ağının sonundaki tam bağlı (fully connected) katman *c* kanallı *h*×*h* bir haritayı düzleştirir ve *K* skora götürür:

![Formül: y_k = b_k + \sum_{c=1}^{C}\sum_{u=1}^{h}\sum_{v=1}^{h} W_{k,(c,u,v)}\; X_{c,u,v}, \qquad k=1..K.](gorsel/k1-form-01.png)

![Türetme kartı: 2. FCN: tam bağlı katmandan evrişime](gorsel/k1-tur-01.png)

*Türetme kartı: FCN: tam bağlı katmandan evrişime (adımlar numaralı).*

**Çıkış adımı.** Ağdaki havuzlama ve adımlı evrişimlerin çarpımı *s* ise sınıf haritası girdiden *s* kat küçüktür. VGG-16 için *s* = 32. Bu "kaba" harita piksele ancak yukarı örnekleme ile döner (§3.3). FCN iki ek yol kurar (§4.2, atlama mimarisi): stride-16 haritadan (pool4) ek bir 1×1 skor üretir, stride-32 skoru 2× büyütüp ona toplar (FCN-16s); aynısını pool3 ile tekrarlar (FCN-8s). Yeni skor evrişimi sıfırla ilklenir; ağ başta eski tahmini aynen verir. Makale Tablo 2 (PASCAL VOC2011 val alt kümesi):

![Tablo](gorsel/k1-tab-02.png)

Dikkat: piksel doğruluğu 89,1 → 90,3 (+1,2) oynarken mIoU 59,4 → 62,7 (+3,3) oynar. mIoU sınır ve küçük sınıf hatasına piksel doğruluğundan daha duyarlıdır (Bölüm 8 ve 9).

#### 3. Yukarı örnekleme: transpoze evrişim

Kaynak: FCN §3.3. Faktör *f* ile yukarı örnekleme, 1/*f* kesirli adımlı evrişimdir; "geriye evrişim" (backwards convolution) adım *f* ile yapılır, çekirdek sabit (çift doğrusal) ya da öğrenilebilir olabilir. Bir boyutta tanımla: girdi *x* ∈ ℝᵐ, çekirdek *w* ∈ ℝᵏ, adım *s*:

![Formül: y[n] = \sum_{i:\ 0\le n-si<k} x[i]\;w[n-si], \qquad n = 0,\dots,(m-1)s+k-1.](gorsel/k1-form-02.png)

Her girdi *x*[*i*], çekirdeğin ölçeklenmiş bir kopyasını *si* konumundan başlayarak çıktıya serpiştirir (scatter) ve kopyalar toplanır. İleri evrişim *z*[*i*] = Σⱼ *w*[*j*] *u*[*si* + *j*] için *z* = *Mu* yazılırsa `M_(i,n) = w[n − si]`'dir; *M*ᵀ*x* yukarıdaki *y*'dir. Yani bu "transpoze" evrişimdir (Ders 0003: girdi gradyanı).

**Dama tahtası: örtüşme sayısı.**

![Türetme kartı: 3. Yukarı örnekleme: transpoze evrişim](gorsel/k1-tur-02.png)

*Türetme kartı: Yukarı örnekleme: transpoze evrişim (adımlar numaralı).*

![Transpoze evrişimde örtüşme sayısı: k=3 ve k=4, adım 2](gorsel/k1-sek-02.png)

*Şekil 2. Transpoze evrişimde örtüşme sayısı *c*(*n*). Sol: *k* = 3, *s* = 2. Çift indislerde iki, tek indislerde bir çekirdek noktası toplanır. Sağ: *k* = 4 = 2*s*, iç bölgede her çıkışa iki nokta. Değerler kodun 4. bölümündeki ölçümle aynıdır (girdi uzunluğu 8, burada kısaltıldı).*

**Çift doğrusal çekirdek.** Kaynak: FCN §3.3 ve §4.2 (yukarı örnekleme çift doğrusal ile ilklenir). *f* = 2, *k* = 4, dolgu *p* = 1 için çekirdek üçgendir: *w*[*j*] = 1 − |*j* − *c*|/*f*, *c* = *f* − 1/2 = 1,5:

![Formül: w = (0{,}25,\; 0{,}75,\; 0{,}75,\; 0{,}25).](gorsel/k1-form-03.png)

![Türetme kartı: 3. Yukarı örnekleme: transpoze evrişim](gorsel/k1-tur-03.png)

*Türetme kartı: Yukarı örnekleme: transpoze evrişim (adımlar numaralı).*

**Neden *k* = 3 olmaz?** Çift doğrusal harita *y*[2*q* + 1] için *x*[*q* + 1]'i ister, ama *k* = 3, *s* = 2 çekirdeği *y*[2*q* + 1] = *w*₁*x*[*q*] verir; *x*[*q* + 1] yoktur. Kod bunu en küçük kareler ile gösterir (uzunluk 24, iç bölge): en iyi çekirdek ve göreli kalıntı *k* = 2 için [0,75; 0,75] ve 0,307; *k* = 3 için [0,75; 0,75; 0,25] ve 0,217; *k* = 4 için [0,25; 0,75; 0,75; 0,25] ve 10⁻¹⁶ (tam).

**Alternatif: önce büyüt, sonra evriştir.** Sabit çift doğrusal yukarı örnekleme (her çıkışa aynı yapıda bakar) ve ardından adım 1'li bir 3×3 evrişim. Evrişim adım 1 olduğundan her çıkışa aynı sayıda çekirdek noktası düşer: *c*(*n*) sabit. Sabit girdide çıkış sabittir (kod: 3,126 her konumda). Maliyet: evrişim büyük çözünürlükte çalışır. Özgün U-Net'te yukarı evrişim 2×2 çekirdek, adım 2'dir (*k* = *s*, *c* = 1 her yerde: örtüşme yok). Bu derste de U-Net'te onu kullanıyoruz. DeepLabv3+ ise 4× çift doğrusal büyütme kullanır (§3.1, sonraki bölüm).

#### 4. U-Net: kodlayıcı-çözücü ve atlama bağlantıları

Kaynak: U-Net §2 (1505.04597). Blok: iki 3×3 (dolgusuz) evrişim + ReLU. Daralan yol: blok, sonra 2×2 maxpool (adım 2); her havuzda kanal ikiye katlanır. Genişleyen yol: 2×2 yukarı evrişim (kanal yarıya), ilgili kodlayıcı haritasının kırpılmış hâliyle birleştirme (concatenation), iki 3×3 evrişim. Son katman 1×1 evrişim: 64 kanallı vektörü *K* sınıfa götürür. Toplam 23 evrişim katmanı.

![Türetme kartı: 4. U-Net: kodlayıcı-çözücü ve atlama bağlantıları](gorsel/k1-tur-04.png)

*Türetme kartı: U-Net: kodlayıcı-çözücü ve atlama bağlantıları (adımlar numaralı).*

![Tablo](gorsel/k1-tab-03.png)

Kod bu sayıları ağı kurarak doğrular: 23 evrişim katmanı, 31 030 658 parametre (girdi 1 kanal, *K* = 2), 572×572 girdide çıkış 388×388.

**Atlama neden gerekir?** Dipte 32 kat küçük bir harita var; 4-7 piksellik bir nesne orada bir hücrenin yarısı kadardır. Atlama, nesnenin konumunu taşıyan yüksek çözünürlüklü haritayı çözücüye doğrudan verir. Bu "ne"yi (derin) "nerede"ye (sığ) bağlar; FCN-8s'in pool3 ile yaptığı da budur, U-Net toplama yerine kanal ekseninde birleştirme yapar. Birleştirme toplamayı kapsar: sonraki 3×3 evrişim iki kaynağı öğrenilen ağırlıkla karıştırır.

**Kayıp ağırlık haritası.** U-Net, dokunan hücreleri ayıran ince arka plan şeritlerini öğrenmek için piksel başına ağırlık kullanır (Eş. 1 ve 2):

![Formül: E = \sum_{x\in\Omega} w(x)\,\log p_{\ell(x)}(x)\ \ (\text{eksi işaretiyle kayıp}),\qquad w(x) = w_c(x) + w_0\exp\!\Big(-\frac{(d_1(x)+d_2(x))^2}{2\sigma^2}\Big).](gorsel/k1-form-04.png)

`w_c` sınıf sıklığı dengesi, *d*₁ en yakın hücre sınırına, *d*₂ ikinci en yakın hücre sınırına uzaklık, *w*₀ = 10, *σ* ≈ 5 piksel. İki hücre arasındaki bir şeritte *d*₁ + *d*₂, şerit genişliğine eşittir (iki uzaklık toplamı aralık). Ek ağırlık `10e^(−(d_1+d_2)^2/50)`: toplam 0 ise 10; 2 ise 9,231; 5 ise 6,065; 10 ise 1,353; 15 ise 0,111 (kod, 2. bölüm). İnce şerit en yüksek ağırlığı alır; açık alan `w_c`'de kalır.

#### 5. DeepLab: genişletilmiş evrişim, çıkış adımı, ASPP

Kaynak: DeepLabv3+ §3.1 (1802.02611). Genişletilmiş (atrous, dilated) evrişim (Eş. 1): *y*[*i*] = Σₖ *x*[*i* + *r*·*k*] *w*[*k*]. *r* oran; *r* = 1 olağan evrişimdir (Ders 0001).

![Türetme kartı: 5. DeepLab: genişletilmiş evrişim, çıkış adımı, ASPP](gorsel/k1-tur-05.png)

*Türetme kartı: DeepLab: genişletilmiş evrişim, çıkış adımı, ASPP (adımlar numaralı).*

![Genişletilmiş evrişim, oran 1, 2, 4](gorsel/k1-sek-03.png)

*Şekil 3. Genişletilmiş evrişim (bir boyut, *k* = 3). Üç ağırlık *r* kadar aralıklı girdilere bakar. Kapsam *k* + (*k* − 1)(*r* − 1) = 3, 5, 9. Parametre sayısı oran değişince değişmez.*

#### 6. Piksel bazlı çapraz entropi ve sınıf ağırlıkları

U-Net §3: piksel başına softmax ve çapraz entropi. Ağırlıksız kayıp:

![Formül: L_{CE} = -\frac{1}{|\Omega|}\sum_{x\in\Omega}\log p_{\ell(x)}(x).](gorsel/k1-form-05.png)

![Türetme kartı: 6. Piksel bazlı çapraz entropi ve sınıf ağırlıkları](gorsel/k1-tur-06.png)

*Türetme kartı: Piksel bazlı çapraz entropi ve sınıf ağırlıkları (adımlar numaralı).*

#### 7. Dice kaybının türetilmesi

Dice katsayısı iki küme için *D* = 2|*A* ∩ *B*|/(|*A*| + |*B*|). IoU ile ilişki:

![Türetme kartı: 7. Dice kaybının türetilmesi](gorsel/k1-tur-07.png)

*Türetme kartı: Dice kaybının türetilmesi (adımlar numaralı).*

**Yumuşak Dice.** *A* tahmin, *B* gerçek maske. Küme sayıları türevlenemez. İkili *p*ᵢ ∈ [0, 1], *g*ᵢ ∈ {0, 1} için |*A* ∩ *B*| → *s* = Σᵢ *p*ᵢ*g*ᵢ, |*A*| → *a* = Σᵢ *p*ᵢ, |*B*| → *b* = Σᵢ *g*ᵢ alınır ve sıfıra bölmeyi önleyen *ε* eklenir:

![Formül: L_{Dice} = 1-\frac{2s+\epsilon}{a+b+\epsilon}.](gorsel/k1-form-06.png)

![Türetme kartı: 7. Dice kaybının türetilmesi](gorsel/k1-tur-08.png)

*Türetme kartı: Dice kaybının türetilmesi (adımlar numaralı).*

#### 8. Karışıklık matrisinden mIoU ve piksel doğruluğu

FCN §4 mIoU'yu "mean IU" olarak, sınıflar üzerinde ortalama (arka plan dahil) tanımlar; Tablo 2 piksel doğruluğu, ortalama doğruluk, mIoU ve frekans ağırlıklı IU verir. Karışıklık matrisinden:

![Formül: \mathrm{TP}_c = C_{cc},\quad \mathrm{FN}_c = \sum_{j\ne c}C_{cj},\quad \mathrm{FP}_c = \sum_{i\ne c}C_{ic},\quad \mathrm{IoU}_c = \frac{C_{cc}}{\sum_jC_{cj}+\sum_iC_{ic}-C_{cc}}.](gorsel/k1-form-07.png)

`IoU_c = TP/(TP + FP + FN)` olduğunu görmek için paydadaki iki toplamı aç: satır *c* toplamı TP + FN, sütun *c* toplamı TP + FP; fazladan sayılan TP'yi çıkar. `mIoU = (1/K) Σ_c IoU_c` (veride olmayan ve hiç tahmin edilmeyen sınıfta payda 0: ortalamadan çıkar). Piksel doğruluğu `Σ_c C_cc/Σ_ij C_ij`.

- **Birleşik ve görüntü başına.** mIoU genelde tüm veri kümesinden toplanan *C* ile hesaplanır. Görüntü başına IoU ortalaması farklıdır: küçük nesneli görüntüler eşit ağırlık alır, sınıfı olmayan görüntüler atlanır. Bölüm 8 (kod): 0,8957 birleşik, 0,9126 görüntü başına.
- **Piksel doğruluğu baskın sınıfı ölçer.** Zemin piksellerin %82,3'ü. Küçük sınıfı hiç bulmayan ağ bile 0,99 doğruluğa ulaşır (kod: atlamasız ağ, küçük kare IoU 0,000, piksel doğruluğu 0,990).

#### 9. Sınır hatası ve sınır F1

Bölütleme hatası sınır bandında yoğunlaşır: iç piksel komşusuyla aynı sınıftır, sınır pikseli iki sınıfın etkisindedir. Hata miktarı nesne büyüklüğüne bağlıdır:

![Türetme kartı: 9. Sınır hatası ve sınır F1](gorsel/k1-tur-09.png)

*Türetme kartı: Sınır hatası ve sınır F1 (adımlar numaralı).*

### Elle örnek

Her sayı kâğıtta bulunur; kod aynı sayıları üretir (Bölüm 1-4 çıktıları).

**Örnek 1: 4×4 görüntü, *K* = 3.** Gerçek etiket *y* ve tahmin *ŷ*:

```
gerçek y        tahmin ŷ
0 0 1 1         0 0 1 1
0 0 1 1         0 1 1 1
2 2 2 1         2 2 1 1
2 2 2 0         2 0 2 0
```

![Türetme kartı: ](gorsel/k1-tur-10.png)

*Türetme kartı:  (adımlar numaralı).*

**Örnek 2: ağırlıklı çapraz entropi, 5 piksel, 3 sınıf.** Logitler: (2; 0,5; − 1), (0,1; 0,2; 0,3), (−1; 2; 0), (0; 0; 3), (1; − 1; 0). Gerçek sınıflar *y* = (0, 2, 1, 2, 0). Ağırlıklar *w* = (1, 4, 2), piksel ağırlıkları `w_y = (1, 2, 4, 2, 1)`.

![Türetme kartı: ](gorsel/k1-tur-11.png)

*Türetme kartı:  (adımlar numaralı).*

**Örnek 3: yumuşak Dice ve gradyan, 5 piksel.** *p* = (0,9; 0,8; 0,3; 0,1; 0), *g* = (1, 1, 1, 0, 0), *ε* = 1.

![Türetme kartı: ](gorsel/k1-tur-12.png)

*Türetme kartı:  (adımlar numaralı).*

**Örnek 4: transpoze evrişim.** *x* = (1, 2, 3), *w* = (1, 2, 3), *s* = 2, *k* = 3: çıkış boyu (3 − 1)2 + 3 = 7.

![Türetme kartı: ](gorsel/k1-tur-13.png)

*Türetme kartı:  (adımlar numaralı).*

### Kod: sıfırdan ve doğrulama

Dosya: `asama-5/kod/0024_anlamsal_bolutleme.py`. GPU için zorunlu sarmalayıcıyla çalıştır: `asama-5/.venv-gpu/Scripts/python.exe araclar/gpu_calistir.py asama-5/.venv-gpu/Scripts/python.exe -X utf8 asama-5/kod/0024_anlamsal_bolutleme.py`. Süre 5 dakikanın altında, tepe GPU belleği 1 GB altında. Tohum sabit; `cudnn.deterministic` açık ve ağırlıklı CE elle yazıldı (`nll_loss` geri geçişi GPU'da belirlenimsiz). İki ardışık çalıştırma aynı sayıları verir. Veri, kodun içinde üretilen sentetik şekillerdir (dosya yok). Önceki derslerin dosyaları içe aktarılmadı: 0001 ve 0003 import edilebilir işlev paketi değil, doğrudan çalışan betiktir.

**Ana işlevler.**

- `karisiklik(y, p, K)`: `np.bincount` ile *K*×*K* karışıklık matrisi (*yK* + *p* endeksi). `iou_sinif`, `miou`, `piksel_dogruluk`, `dice_sinif`: Bölüm 8 formülleri; payda 0 ise `nan`.
- `agirlikli_ce`: `Σ w_ynll/Σ w_y`, PyTorch ile aynı sonuç; `yumusak_dice`: sınıf başına toplam, sınıflar üzerinde ortalama.
- `bilinear_cekirdek(f)`: FCN'nin çift doğrusal ilkleme çekirdeği (Bölüm 3).
- `ASPP`: 1×1 + üç genişletilmiş 3×3 + görüntü havuzu + 1×1 projeksiyon.
- `OzgunUNet` (dolgusuz, 23 evrişim, 64..1024 kanal) ve `KucukUNet` (aynı dolgulu, 16..128 kanal, 3 havuz, BN, atlama açılıp kapanır).
- `sinir`, `sinir_f1`: Bölüm 9 sınır haritası ve toleranslı F1; genişletme *τ* yarıçaplı `max_pool2d` ile.

**Ölçütler ve kayıplar**

```
def karisiklik(y, p, K):
    """C[i, j] = gerçek sınıfı i, tahmini j olan piksel sayısı."""
    return np.bincount(y.ravel() * K + p.ravel(), minlength=K * K).reshape(K, K)


def iou_sinif(C):
    """IoU_c = TP / (TP + FP + FN) = C_cc / (satır_c + sütun_c - C_cc). Sınıf yoksa nan."""
    tp = np.diag(C).astype(np.float64)
    payda = C.sum(1) + C.sum(0) - tp
    return np.where(payda > 0, tp / np.maximum(payda, 1), np.nan)


def miou(C):
    return float(np.nanmean(iou_sinif(C)))


def piksel_dogruluk(C):
    return float(np.diag(C).sum() / C.sum())


def dice_sinif(C):
    tp = np.diag(C).astype(np.float64)
    payda = C.sum(1) + C.sum(0)
    return np.where(payda > 0, 2 * tp / np.maximum(payda, 1), np.nan)
```

```
def agirlikli_ce(lg, y, w):
    """sum(w_y * -log p_y) / sum(w_y): F.cross_entropy(weight=w) ile aynı; gather geri geçişi belirlenimcidir."""
    nll = -F.log_softmax(lg, 1).gather(1, y.unsqueeze(1))[:, 0]
    wy = w[y]
    return (wy * nll).sum() / wy.sum()


def yumusak_dice(p, g, eps=1.0):
    """p, g: (N, K, H, W); p olasılık, g one-hot. Sınıf başına toplam (N, H, W üzerinden), sonra sınıf ortalaması."""
    s = (p * g).sum(dim=(0, 2, 3))
    a = p.sum(dim=(0, 2, 3))
    b = g.sum(dim=(0, 2, 3))
    return (1 - (2 * s + eps) / (a + b + eps)).mean()
```

**Çift doğrusal çekirdek, çekirdek-evrişim eşitliği ve örtüşme**

```
def bilinear_cekirdek(f):
    """FCN'nin (Long ve ark. kodu) çift doğrusal çekirdeği: boy 2f - f%2."""
    boy = 2 * f - f % 2
    m = f - 1 if boy % 2 == 1 else f - 0.5
    og = np.ogrid[:boy, :boy]
    return (1 - abs(og[0] - m) / f) * (1 - abs(og[1] - m) / f)
```

```
Cc, h, Kc = 8, 3, 5
fc = nn.Linear(Cc * h * h, Kc).double()
conv = nn.Conv2d(Cc, Kc, h).double()
with torch.no_grad():
    conv.weight.copy_(fc.weight.reshape(Kc, Cc, h, h))        # C-sıralı açma: (kanal, satır, sütun)
    conv.bias.copy_(fc.bias)
x = torch.randn(1, Cc, 7, 7, dtype=torch.float64)
harita = conv(x)
```

```
girdi = torch.ones(1, 1, 8)
print("girdi: 8 tane 1; çekirdek: hepsi 1; stride 2 (her çıkış noktasına düşen çekirdek adımı sayısı = örtüşme)")
desen = {}
for k in (2, 3, 4):
    wk = torch.ones(1, 1, k)
    o = F.conv_transpose1d(girdi, wk, stride=2)[0, 0].numpy().astype(int)
    desen[k] = o
    print(f"  k={k}: çıkış boyu {len(o)}  örtüşme: {o.tolist()}")
```

**Genişletilmiş evrişim, ASPP, küçük U-Net**

```
for r in (1, 2, 4, 6):
    ke = 3 + 2 * (r - 1)
    wz = torch.zeros(3, 2, ke, ke, dtype=torch.float64)
    wz[:, :, ::r, ::r] = wd
    a = F.conv2d(xd, wd, dilation=r, padding=r)
    b = F.conv2d(xd, wz, padding=(ke - 1) // 2)
    print(f"  r={r}: etkin çekirdek {ke}x{ke} (= k + (k-1)(r-1)), çıkış {tuple(a.shape[2:])}, fark {float((a - b).abs().max()):.1e}")
```

```
class ASPP(nn.Module):
    def __init__(self, cin=2048, c=256, oranlar=(6, 12, 18)):
        super().__init__()
        def blok(k, r):
            return nn.Sequential(nn.Conv2d(cin, c, k, padding=0 if k == 1 else r, dilation=r, bias=False), nn.BatchNorm2d(c), nn.ReLU())
        self.kollar = nn.ModuleList([blok(1, 1)] + [blok(3, r) for r in oranlar])
        self.havuz = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(cin, c, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU())
        self.proje = nn.Sequential(nn.Conv2d(c * (len(oranlar) + 2), c, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU())

    def forward(self, x):
        cik = [k(x) for k in self.kollar]
        g = F.interpolate(self.havuz(x), size=x.shape[-2:], mode="bilinear", align_corners=False)
        return self.proje(torch.cat(cik + [g], 1))
```

```
class Blok(nn.Sequential):
    def __init__(self, a, b):
        super().__init__(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True),
                         nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True))


class KucukUNet(nn.Module):
    """3 havuzlu, aynı dolgulu U-Net. skip=False: aynı ağ, atlamasız (kodlayıcı-çözücü)."""
    def __init__(self, cin=3, K=4, c=(16, 32, 64, 128), skip=True):
        super().__init__()
        self.skip = skip
        self.enc = nn.ModuleList([Blok(cin, c[0]), Blok(c[0], c[1]), Blok(c[1], c[2])])
        self.alt = Blok(c[2], c[3])
        self.yuk = nn.ModuleList([nn.ConvTranspose2d(c[3], c[2], 2, stride=2), nn.ConvTranspose2d(c[2], c[1], 2, stride=2),
                                  nn.ConvTranspose2d(c[1], c[0], 2, stride=2)])
        m = 2 if skip else 1
        self.dec = nn.ModuleList([Blok(m * c[2], c[2]), Blok(m * c[1], c[1]), Blok(m * c[0], c[0])])
        self.son = nn.Conv2d(c[0], K, 1)

    def forward(self, x):
        atla = []
        for e in self.enc:
            x = e(x); atla.append(x); x = F.max_pool2d(x, 2)
        x = self.alt(x)
        for yk, d, s in zip(self.yuk, self.dec, atla[::-1]):
            x = yk(x)
            x = d(torch.cat([s, x], 1) if self.skip else x)
        return self.son(x)
```

**Sınır F1**

```
def sinir(l):
    """Etiket haritasında komşusundan (sağ, alt) farklı piksel ve komşusu: sınır bandı (N, H, W) bool."""
    s = torch.zeros_like(l, dtype=torch.bool)
    d1 = l[:, :, 1:] != l[:, :, :-1]
    d2 = l[:, 1:, :] != l[:, :-1, :]
    s[:, :, 1:] |= d1; s[:, :, :-1] |= d1
    s[:, 1:, :] |= d2; s[:, :-1, :] |= d2
    return s


def sinir_f1(tahmin, gercek, tol=2):
    bp, bg = sinir(tahmin), sinir(gercek)
    gen = lambda b: F.max_pool2d(b.float().unsqueeze(1), 2 * tol + 1, 1, tol)[:, 0] > 0
    tp_p = (bp & gen(bg)).sum().item(); tp_r = (bg & gen(bp)).sum().item()
    P = tp_p / max(bp.sum().item(), 1); R = tp_r / max(bg.sum().item(), 1)
    return 2 * P * R / max(P + R, 1e-12), P, R
```

**Bölümler ve çıktılar.** Çıktı dosyası: `asama-5/kod/cikti/0024_cikti.txt`. Aşağıdaki bloklar bu dosyadan birebir alınmıştır (süre satırları çalıştırmaya göre değişir).

**1. Elle örnek (karışıklık matrisi).**

```
karışıklık matrisi (satır: gerçek, sütun: tahmin):
[[4 1 0]
 [0 5 0]
 [1 1 4]]
satır toplamı (gerçek piksel): [5 5 6]  sütun toplamı (tahmin piksel): [5 7 4]
TP: [4 5 4]  FP: [1 2 0]  FN: [1 0 2]
IoU sınıf başına: [0.6667 0.7143 0.6667]  ->  4/6 5/7 4/6
mIoU = 0.682540   piksel doğruluğu = 0.812500 (13/16)
Dice sınıf başına: [0.8    0.8333 0.8   ]  2*IoU/(1+IoU): [0.8    0.8333 0.8   ]
ortalama Dice = 0.811111   (mIoU'dan büyük: Dice >= IoU)
ikili maske (kesişim/birleşim) hesabıyla aynı: tamam
gerçekte sınıf 1 yokken IoU_1 = [0.3636 0.     0.6667] -> sınıf 1 tahmin edildiyse IoU 0 (FP var), hiç tahmin edilmediyse nan
```

**2. Kayıplar.**

```
piksel başına -log p_y: [0.241311 1.001943 0.169846 0.094923 0.407606]
piksel ağırlıkları w_y: [1. 2. 4. 2. 1.]
toplam sum(w*nll) = 3.522033
  / N (=5)          = 0.704407
  / sum(w_y) (=10)  = 0.352203
F.cross_entropy(weight=w, reduction='mean') = 0.352203  <- sum(w_y)'ye böler
F.cross_entropy(weight=w, reduction='sum')  = 3.522033
agirlikli_ce(logit, y, w) (eğitimde kullanılan) = 0.352203

İkili örnek: s=sum(p g)=2.0, a=sum p=2.1, b=sum g=3.0, eps=1
L_Dice = 1 - (2*2.0+1)/(2.1+3.0+1) = 0.180328
autograd dL/dp   : [-0.193496 -0.193496 -0.193496  0.134372  0.134372]
çözümsel (Eş. g) : [-0.193496 -0.193496 -0.193496  0.134372  0.134372]   göreli fark 0.0e+00
  g=1 olan pikselde gradyan negatif (p'yi yükselt), g=0 olanda pozitif (p'yi düşür); büyüklükler Z ve s'ye bağlı

Dice gradyanı, p=0 başlangıcı, 1000 piksel, b pozitif (eps=1): dL/dp pozitif piksel başına ve pozitifler üzerinde toplam
  b=  3: piksel başına -0.437500 (= -(2b+1)/(b+1)^2 = -0.437500); toplam -1.3125
  b=300: piksel başına -0.006633 (= -(2b+1)/(b+1)^2 = -0.006633); toplam -1.9900
  CE'de (olasılık p=0,5) pozitif piksel başına logit gradyanı p-1 = -0,5; toplam -0,5 b

U-Net ağırlık haritası: w - wc = 10 exp(-(d1+d2)^2/50)
  d1+d2:           0       2       5      10      15
  ek ağırlık: 10.000   9.231   6.065   1.353   0.111
hedef boş, tahmin p=0.0: Dice kaybı eps=1 -> 0.0000   eps=0 -> nan
hedef boş, tahmin p=0.01: Dice kaybı eps=1 -> 0.1379   eps=0 -> 1.0000
sert maske, eps=0: 1 - L_Dice = 0.833333  (Bölüm 1'de sınıf 1 Dice = 0.833333)
```

**3. FCN.**

```
özellik haritası (1, 8, 7, 7) -> evrişim çıkışı (1, 5, 5, 5) (5 x 5 konum, her biri 5 sınıf skoru)
25 konumun her biri = Linear(yama.flatten()): en büyük mutlak fark 6.7e-16
tek yama (3x3) girdisinde çıkış (1, 5, 1, 1) = tam bağlı sonuç; fark 0.0e+00
parametre sayısı aynı: Linear 365, Conv 365

çift doğrusal ilkleme: ConvTranspose2d(k=2f-f%2, stride=f, padding=ceil((f-1)/2)) ve F.interpolate(align_corners=False)
  f=2: çekirdek 4x4, çıkış (12, 12); iç bölge en büyük fark 2.2e-16; kenar dahil 0.797 (kenarda sıfır dolgu ile kenar kopyalama ayrışır)
  f=3: çekirdek 5x5, çıkış (18, 18); iç bölge en büyük fark 1.3e-15; kenar dahil 1.012 (kenarda sıfır dolgu ile kenar kopyalama ayrışır)
  f=4: çekirdek 8x8, çıkış (24, 24); iç bölge en büyük fark 4.4e-16; kenar dahil 1.110 (kenarda sıfır dolgu ile kenar kopyalama ayrışır)
  f=8: çekirdek 16x16, çıkış (48, 48); iç bölge en büyük fark 2.2e-16; kenar dahil 1.245 (kenarda sıfır dolgu ile kenar kopyalama ayrışır)
f=2 çekirdeği (1D iz): [0.3333 1.     1.     0.3333] -> ağırlıklar 0,25 0,75 0,75 0,25 ile orantılı: [0.25 0.75 0.75 0.25]

FCN-8s başı (512 girdi): stride32 (16, 16) -x2-> +stride16 (32, 32) -x2-> +stride8 (64, 64) -x8-> (512, 512)
  yükseltme katmanı parametreleri: x2 çekirdek 4x4 (21*21*16=7056), x8 çekirdek 16x16 (112896)
```

**4. Transpoze evrişim ve dama tahtası.**

```
girdi: 8 tane 1; çekirdek: hepsi 1; stride 2 (her çıkış noktasına düşen çekirdek adımı sayısı = örtüşme)
  k=2: çıkış boyu 16  örtüşme: [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
  k=3: çıkış boyu 17  örtüşme: [1, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 1]
  k=4: çıkış boyu 18  örtüşme: [1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1]
  k=3 ve s=2: ardışık çift/tek indisler 2,1 ya da 1,2 -> eşitsiz örtüşme: dama tahtası. k=4 (s'nin katı): iç bölge eşit (2).

elle örnek: x=[1,2,3], w=[1,2,3], s=2: y = [1, 2, 5, 4, 9, 6, 9]  (elle: [1, 2, 5, 4, 9, 6, 9])
  M (stride-2 evrişim, 7 -> 3) boyu (3, 7); M^T x = [1, 2, 5, 4, 9, 6, 9]; M^T x = transpoze evrişim: True
  M'nin ilk satırı [1, 2, 3, 0, 0, 0, 0], ikinci satırı [0, 0, 1, 2, 3, 0, 0] (çekirdek 2 kaydırılır)

rastgele N(0,1) çekirdek, sabit 1 girdi: çıkış varyansı faz başına (iç bölge, 20000 çekirdek)
  k=2: faz 0 varyans 1.006   faz 1 varyans 1.001   oran 1.00
  k=3: faz 0 varyans 2.009   faz 1 varyans 1.003   oran 2.00
  k=4: faz 0 varyans 2.046   faz 1 varyans 2.025   oran 1.01

en küçük kareler: tek kanallı transpoze evrişim (stride 2) ile 2x çift doğrusal yukarı örnekleme (1D, n=24), iç bölge
  k=2: en iyi çekirdek [0.75 0.75]  göreli kalıntı 3.07e-01
  k=3: en iyi çekirdek [0.75 0.75 0.25]  göreli kalıntı 2.17e-01
  k=4: en iyi çekirdek [0.25 0.75 0.75 0.25]  göreli kalıntı 8.69e-17
  k=6: en iyi çekirdek [0.   0.25 0.75 0.75 0.25 0.  ]  göreli kalıntı 4.04e-16

2B sabit girdi: iç bölge (satır 4, sütun 4..11)
  ConvTranspose k=3,s=2, ağırlık 1: [1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0]
  ConvTranspose k=4,s=2, ağırlık 1: [4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0]
  bilinear + 3x3 evrişim (rastgele): iç bölge satırı [3.126, 3.126, 3.126, 3.126, 3.126, 3.126, 3.126, 3.126] -> sabit (girdi sabit olduğu için)
```

**5. DeepLab.**

```
genişletilmiş evrişim (rate r) = çekirdeğin arasına r-1 sıfır eklenmiş evrişim:
  r=1: etkin çekirdek 3x3 (= k + (k-1)(r-1)), çıkış (20, 20), fark 0.0e+00
  r=2: etkin çekirdek 5x5 (= k + (k-1)(r-1)), çıkış (20, 20), fark 3.6e-15
  r=4: etkin çekirdek 9x9 (= k + (k-1)(r-1)), çıkış (20, 20), fark 7.1e-15
  r=6: etkin çekirdek 13x13 (= k + (k-1)(r-1)), çıkış (20, 20), fark 3.6e-15
alıcı alan: 3x3 katmanları (stride 1) arka arkaya; her katman RF'ye (k-1)*r ekler
  oranlar [1, 1, 1]: RF = 1 + sum(2r) = 7
  oranlar [1, 2, 4]: RF = 1 + sum(2r) = 15
  oranlar [1, 2, 5]: RF = 1 + sum(2r) = 17
  oranlar [2, 4, 8]: RF = 1 + sum(2r) = 29

ResNet-50, 512x512, tek görüntü: çıkış adımı (OS) 32 / 16 / 8 (torchvision replace_stride_with_dilation)
  OS=32: layer4 çıkışı (2048, 16, 16)  oran 32  FLOP    42.7 G  tepe bellek    421 MiB  ileri   14.2 ms
  OS=16: layer4 çıkışı (2048, 32, 32)  oran 16  FLOP    64.9 G  tepe bellek    428 MiB  ileri   16.3 ms
  OS= 8: layer4 çıkışı (2048, 64, 64)  oran 8  FLOP   199.3 G  tepe bellek    451 MiB  ileri   24.3 ms

ASPP (OS16, oranlar 6/12/18): girdi (1,2048,32,32) -> çıkış (1, 256, 32, 32); evrişim ağırlığı sayısı 15,532,032 (formül 15,532,032)
  katkılar: 1x1 524,288 + 3 dilimli 3x3 14,155,776 + havuz 1x1 524,288 + proje 327,680

büyük oranda çekirdek noktaları: ortalama sınır içi kesir (3x3 çekirdeğin 9 noktasından kaçı dolgu dışında)
  harita 17x17: r=1: 0.923   r=6: 0.585   r=12: 0.280   r=18: 0.111   r=24: 0.111   r=36: 0.111   r=64: 0.111
  harita 33x33: r=1: 0.960   r=6: 0.772   r=12: 0.574   r=18: 0.405   r=24: 0.265   r=36: 0.111   r=64: 0.111
  r=40 > 33: dilimli 3x3 çıkışı = merkez ağırlıklı 1x1 çıkışı; fark 0.0e+00  (sekiz uç ağırlık hep dolguya düşer)
```

**6. U-Net.**

```
özgün U-Net: 23 evrişim katmanı (makale: 23), parametre 31,030,658
kademe sonu boyları (atlama haritaları, iki 3x3'ten sonra): 568, 280, 136, 64; dip (son iki 3x3 sonrası) 28
genişleyen yol sonu: 388 (makale: 388)
ileri geçiş denetimi: girdi (1,1,572,572) -> çıkış (1, 2, 388, 388)

küçük U-Net (96x96 girdi): kademe  çözünürlük  kodlayıcı kanal  çözücü girdisi (yukarı + atlama)
   1         96x96        16               16 +  16 =  32
   2         48x48        32               32 +  32 =  64
   3         24x24        64               64 +  64 = 128
   dip      12x12        128
parametre: atlamalı 482,788   atlamasız 434,404
```

**7. Eğitim.** Veri: 96×96 RGB, 1200 eğitim, 300 sınama görüntüsü. Sınıflar: zemin; disk (yarıçap 8-16); dikdörtgen (yarı kenar 8-18); küçük kare (yarı kenar 2-3, yani 5-7 piksel; görüntülerin %60'ında bir tane). Zemin degradeli, *σ* = 0,12 Gauss gürültüsü eklenir; nesne renkleri rastgeledir (renk sınıf bilgisi taşımaz), şekil ve boyut taşır. Her model 14 dönem, AdamW, tek çevrim öğrenme hızı 3·10⁻³, parti 24, yatay ve dikey çevirme; 3 tohum.

```
veri: eğitim (1200, 3, 96, 96), sınama (300, 3, 96, 96), üretim 1.0 sn
sınıf sıklığı (eğitim): {'zemin': 0.8226, 'disk': 0.0685, 'dikdortgen': 0.1065, 'kucuk_kare': 0.0024}
ortanca-sıklık ağırlığı w_c = ortanca(f)/f_c: [ 0.106  1.277  0.822 36.273]
karekök ağırlık sqrt(w_c): [0.326 1.13  0.907 6.023]

model                   tohum    mIoU piksel d. IoU zemin    disk dikdört. küçük kare sınır F1  süre
U-Net, CE                   0  0.8957    0.9942    0.9977  0.9369   0.9551     0.6933   0.9815  23 sn
U-Net, CE                   1  0.7988    0.9924    0.9968  0.9260   0.9452     0.3270   0.9792  14 sn
U-Net, CE                   2  0.8941    0.9941    0.9977  0.9372   0.9541     0.6873   0.9817  14 sn
U-Net, ağırlıklı CE         0  0.7900    0.9856    0.9885  0.9014   0.9250     0.3450   0.9535  18 sn
U-Net, ağırlıklı CE         1  0.8060    0.9873    0.9895  0.9031   0.9402     0.3912   0.9595  18 sn
U-Net, ağırlıklı CE         2  0.8062    0.9870    0.9904  0.8959   0.9306     0.4078   0.9614  15 sn
U-Net, karekök ağ. CE       0  0.8941    0.9941    0.9972  0.9395   0.9585     0.6811   0.9831  17 sn
U-Net, karekök ağ. CE       1  0.9030    0.9944    0.9974  0.9426   0.9587     0.7131   0.9853  17 sn
U-Net, karekök ağ. CE       2  0.9020    0.9942    0.9968  0.9452   0.9587     0.7071   0.9860  17 sn
U-Net, yumuşak Dice         0  0.9138    0.9936    0.9968  0.9357   0.9502     0.7725   0.9799  12 sn
U-Net, yumuşak Dice         1  0.9189    0.9941    0.9971  0.9379   0.9557     0.7850   0.9806  12 sn
U-Net, yumuşak Dice         2  0.9135    0.9935    0.9971  0.9312   0.9486     0.7771   0.9788  12 sn
atlamasız, CE               0  0.7177    0.9910    0.9936  0.9248   0.9523     0.0000   0.9606  13 sn
atlamasız, CE               1  0.7112    0.9897    0.9930  0.9104   0.9413     0.0000   0.9595  11 sn
atlamasız, CE               2  0.7157    0.9907    0.9937  0.9190   0.9500     0.0000   0.9679  11 sn

tohum ortalaması (3 tohum):
model                      mIoU piksel d. küçük kare IoU sınır F1  sınır P  sınır R
U-Net, CE                0.8629    0.9936         0.5692   0.9808   0.9828   0.9788
U-Net, ağırlıklı CE      0.8007    0.9866         0.3814   0.9581   0.9338   0.9838
U-Net, karekök ağ. CE    0.8997    0.9942         0.7005   0.9848   0.9824   0.9872
U-Net, yumuşak Dice      0.9154    0.9937         0.7782   0.9797   0.9811   0.9784
atlamasız, CE            0.7148    0.9905         0.0000   0.9627   0.9871   0.9395
```

**8 ve 9. mIoU türleri ve sınır hatası.**

```
====================================================================================================
8. mIoU: birleşik karışıklık matrisi ve görüntü başına ortalama
====================================================================================================
model: U-Net, CE, tohum 0
birleşik karışıklık matrisi (satır: gerçek, sütun: tahmin):
[[2287535     797    1543       4]
 [   1429  176958    5721      17]
 [   1025    3622  279557      59]
 [    429     338    1181    4585]]
birleşik mIoU (Bölüm 1 formülü, tüm piksellerden): 0.8957
görüntü başına mIoU ortalaması (görüntüde olmayan sınıf nan, atlanır): 0.9126
küçük kare IoU: birleşik 0.6933; yalnız küçük kare içeren 173 görüntünün ortalaması 0.6844
küçük kare içermeyen görüntülerde yalancı pozitif piksel (küçük kare diye tahmin): 41

====================================================================================================
9. Sınır hatası
====================================================================================================
disk yarıçapı R, tahmin yarıçapı R-1 (her yönde 1 piksel içeri): IoU (ayrık diskler) ve (R-1)^2/R^2
  R= 3: alan   29 ->   13  IoU 0.4483  kuram 0.4444
  R= 5: alan   81 ->   49  IoU 0.6049  kuram 0.6400
  R=10: alan  317 ->  253  IoU 0.7981  kuram 0.8100
  R=20: alan 1257 -> 1129  IoU 0.8982  kuram 0.9025

U-Net, CE, tohum 0, sınama kümesi: sınır bandı (gerçek sınıra 2 piksel) piksellerin %15.49'ini kaplar
  hatalı piksellerin %72.0'i bu bandın içinde  (11644/16165)
  sınır F1 toleransa göre (tol piksel): tol=0: 0.9410   tol=1: 0.9730   tol=2: 0.9815   tol=4: 0.9905
```

**Sonuçların okunması.**

- **1. bölüm:** karışıklık matrisi, IoU'lar (4/6, 5/7, 4/6), mIoU 0,682540, piksel doğruluğu 13/16 elle hesapla aynı. Dice = 2*J*/(1 + *J*) üç sınıfta da tutar. Kesişim/birleşim ile ikili maske hesabı 10⁻¹² içinde aynı.
- **2. bölüm:** ağırlıklı CE toplamı 3,522033; PyTorch *mean* `Σ w_y = 10`'a böler (0,352203), *N* = 5'e değil. Dice gradyanı autograd ile çözümsel formülden 0 farkla aynı. Boş hedefte *ε* = 1 kaybı 0 (tahmin 0) ve 0,1379 (tahmin 0,01) verir. *b* = 3 ve *b* = 300 pozitifte başlangıç gradyanı toplamı −1,3125 ve −1,99: nesne büyüklüğünden neredeyse bağımsız. U-Net ağırlık haritası: 10, 9,231, 6,065, 1,353, 0,111.
- **3. bölüm:** tam bağlı katman ile evrişim 25 konumda 7×10⁻¹⁶ farkla aynı; parametre sayısı 365 ikisinde de. Çift doğrusal çekirdek *f* = 2, 3, 4, 8 için iç bölgede 10⁻¹⁵ altında aynı; kenarda 0,8-1,2 fark (sıfır dolgu ile kenar kopyalama). FCN-8s başı: 16 → 32 → 64 → 512; ×8 katmanı 21·21·256 = 112 896 ağırlık taşır.
- **4. bölüm:** elle örnek *y* = (1, 2, 5, 4, 9, 6, 9) ve *M*ᵀ*x* aynı. Örtüşme: *k* = 3 için 1, 1, 2, 1, 2, …; *k* = 4 için iç bölgede 2; *k* = 2 için hep 1. Rastgele çekirdekte faz varyansları *k* = 3 için 2,009 ve 1,003 (oran 2,00); *k* = 2, *k* = 4 için oran 1,00 ve 1,01. En küçük kareler: yalnız *k* ∈ {4, 6} çift doğrusalı tam temsil eder; *k* = 3 için kalıntı 0,217. 2B sabit girdi: *k* = 3'te 1, 2, 1, 2, …; *k* = 4'te 4; çift doğrusal + 3×3 sabit (3,126). Şekil 4 bunu çizer.
- **5. bölüm:** genişletilmiş evrişim = sıfır eklenmiş çekirdek (10⁻¹⁵). RF: 7, 15, 17, 29. ResNet-50'de OS 32/16/8: çıkış 16, 32, 64 kenar; FLOP 42,7; 64,9; 199,3 G; ileri süre 14,2; 16,3; 24,3 ms (RTX 5070 Ti, fp32, 512×512, tek görüntü, süreler çalıştırmaya göre değişir). Tepe bellek değişmez gibi (421, 428, 451 MiB) çünkü tek görüntü ve çıkarım. ASPP: 15 532 032 evrişim ağırlığı, formülle aynı. 33×33 haritada sınır içi kesir *r* = 6: 0,772; *r* = 36: 0,111. *r* = 40: dilimli 3×3 = 1×1.
- **6. bölüm:** özgün U-Net 23 evrişim, 31 030 658 parametre, 572 → 388. Küçük U-Net atlamalı 482 788 parametre, atlamasız 434 404 (fark: çözücü bloklarının ilk evrişimi 2*c* yerine *c* kanal alır).
- **7. bölüm:** 3 tohum ortalaması. mIoU: Dice 0,9154; karekök ağırlıklı CE 0,8997; CE 0,8629; ağırlıklı (tam) CE 0,8007; atlamasız CE 0,7148. Küçük kare IoU: 0,7782, 0,7005, 0,5692, 0,3814, 0,0000. Disk ve dikdörtgen IoU'su tüm modellerde 0,89-0,96 bandında; fark küçük sınıfta. Piksel doğruluğu 0,9866-0,9942: mIoU'nun gördüğünü görmez. CE'nin tohum 1'i küçük kareyi 0,327'de bıraktı (tohum 0 ve 2: 0,693, 0,687): küçük sınıf eğitimi tohuma duyarlı, tek tohumla karar verme. Tam ağırlık sınır F1'ini 0,9581'e ve sınır kesinliğini 0,934'e indirir (anma 0,984): küçük kare ağırlığı 36 iken ağ sınıfı çok tahmin eder.
- **8 ve 9. bölüm:** birleşik mIoU 0,8957, görüntü başına 0,9126. Küçük kare içermeyen görüntülerde 41 piksel yanlış küçük kare tahmini. Disk 1 piksel içeri: IoU 0,448, 0,605, 0,798, 0,898 (*R* = 3, 5, 10, 20). Hataların %72,0'ı gerçek sınıra 2 piksel çevrede. Sınır F1 toleransla artar: 0,9410 (*τ* = 0), 0,9730, 0,9815, 0,9905 (*τ* = 4).

![Transpoze evrişim ve bilinear yukarı örnekleme: sabit girdide çıkış desenleri](gorsel/k1-sek-04.png)

*Şekil 4. Sabit girdi (8×8 birlerden oluşan harita) üç yukarı örneklemeden geçer. Soldan: `ConvTranspose2d` (*k* = 3, *s* = 2, ağırlık 1): 1, 2, 4 değerlerinden dama tahtası. *k* = 4, *s* = 2: iç bölge düz (4), kenarda 1 ve 2 (kenar, zincirin başı ve sonu). Çift doğrusal + 3×3: iç bölge sabit; sağ ve alt kenardaki farklar 3×3 evrişimin sıfır dolgusundandır. Sağ grafik: 1B örtüşme sayısı.*

![Sınama mIoU eğrisi ve sınır F1 sütunları, beş model](gorsel/k1-sek-05.png)

*Şekil 5. Sol: sınama mIoU'su, dönem başına (3 tohum, tohum 0 sürekli, diğerleri kesikli çizgi; çizgi sayısı fazla olduğundan renkler tekrarlanır). Sağ: üç tohumun ortalama sınır F1'i (tolerans 2 piksel). Atlamasız ağ ve tam ağırlıklı CE sınır kalitesinde geride.*

![Sınama görüntüleri, gerçek etiket ve üç modelin tahmini](gorsel/k1-sek-06.png)

*Şekil 6. Küçük kare içeren dört sınama görüntüsü (tohum 0). Sütunlar: görüntü, gerçek, U-Net CE, atlamasız CE, U-Net Dice. Renk: koyu zemin; mavi disk; turuncu dikdörtgen; kırmızı küçük kare. Atlamasız ağ küçük kareyi hiç üretmez; sınırlar daha yuvarlak. Üçüncü satırda düşük kontrastlı dikdörtgen üç modelde de düzensiz.*

### Sık yapılan hatalar

**Hata 1: Ağırlıklı CE'yi N'ye bölünmüş sanmak.** Belirti: ağırlık ekleyince kayıp ölçeği ve etkin öğrenme hızı değişir; elle hesapla PyTorch uyuşmaz. Neden: `F.cross_entropy(weight=w)` *mean* kipinde `Σ_x w_(ℓ(x))`'e böler. Elle örnekte 0,704 beklenir, 0,352 gelir. Çözüm: `reduction="sum"` ile topla ve kendi normalleştiricini seç, ya da formülü bilerek kullan.

**Hata 2: mIoU'yu görüntü başına ortalamak.** Belirti: raporlanan mIoU, makaledekinden büyük. Neden: ölçüt veri kümesi genelinde toplanan karışıklık matrisinden hesaplanır. Görüntü başına ortalama küçük nesneli görüntülere eşit ağırlık verir ve sınıfı olmayan görüntüyü atlar. Kodda 0,8957 birleşik, 0,9126 görüntü başına. Çözüm: `C`'yi bütün veride topla, sonra IoU ve ortalama al.

**Hata 3: Transpoze evrişimde k'yi s'nin katı yapmamak.** Belirti: çıktıda ızgara deseni, çıkış haritasında 1, 2, 1, 2 ışıma. Neden: *k* = 3, *s* = 2 için çift çıkışlar iki, tek çıkışlar bir çekirdek noktası toplar; faz varyansı oranı 2. Çözüm: *k* = *ms* (*k* = 4, *s* = 2) ya da *k* = *s* (örtüşmesiz) kullan; ya da çift doğrusal büyüt + adım 1'li evrişim.

**Hata 4: Ters sıklık ağırlığını olduğu gibi kullanmak.** Belirti: küçük sınıf bulunur ama her yerde tahmin edilir; sınır kesinliği düşer. Neden: ortanca/sıklık ağırlığı 36'ya çıkar; kayıp yalancı pozitiflere duyarsızlaşır. Kodda tam ağırlık mIoU 0,8007, karekök ağırlık 0,8997, ağırlıksız CE 0,8629. Çözüm: ağırlığı yumuşat (karekök, *β* sınıf dengesi) ve doğrulama mIoU ile seç; Dice ile karşılaştır.

**Hata 5: Dice'ı ε'suz ve tek görüntüde kurmak.** Belirti: sınıfı olmayan görüntüde `nan` ya da gradyan zıplaması; ilk adımlarda salınım. Neden: *a* + *b* = 0 olunca 0/0; *ε* çok küçükse boş hedefte tahmin 0,01 bile kaybı 1,0'a çıkarır (kodda *ε* = 1 için 0,1379). Gradyan 1/*Z*² ile ölçeklendiği için küçük *b*'de büyür. Çözüm: sınıf başına toplamı parti üzerinden al, *ε* koy, Dice'ı CE ile birlikte kullanmayı dene.

**Hata 6: Çift doğrusal ilklemeyi F.interpolate ile kenarda karşılaştırmak.** Belirti: test uyuşmuyor, fark 0,8-1,2. Neden: transpoze evrişim kenarda sıfır dolguyla çalışır, `interpolate` kenar pikselini kopyalar. İç bölgede fark 10⁻¹⁵. Çözüm: yalnız iç bölgeyi karşılaştır; ayrıca `align_corners` varsayılanı `False`; `True` farklı bir koordinat düzeni verir.

**Hata 7: Küçük haritada büyük ASPP oranı.** Belirti: *r* = 18 kolunun 1×1 kolundan farkı yok, parametre boşa gider. Neden: harita *n*×*n* ve *r* ≥ *n* ise dokuz noktadan sekizi dolguya düşer. Kod: 17×17 haritada *r* = 18 için sınır içi kesir 0,111 (tam 1/9); 33×33'te *r* = 40 için çıkış merkez ağırlığıyla 1×1 ile aynı. Çözüm: oranları harita boyuna göre seç (OS 16'da 512 girdi için 32×32 harita); görüntü havuzu kolu küresel bağlam için vardır.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** İki sınıflı bir bölütlemede karışıklık matrisi (satır gerçek, sütun tahmin) `[8 2; 1 9]`. mIoU nedir?

a) 0,850

b) 0,739

c) 0,727

d) 0,750

**Soru 2.** Hangi transpoze evrişim ayarı, iç bölgede her çıkış noktasına eşit sayıda çekirdek noktası düşürür ve dama tahtası üretmez?

a) *k* = 3, *s* = 2

b) *k* = 5, *s* = 2

c) *k* = 3, *s* = 4

d) *k* = 4, *s* = 2

**Soru 3.** Adım 1'li üç 3×3 evrişim ardışık, oranlar (1, 2, 4). Bir çıkış pikselinin tek boyutta alıcı alanı kaçtır?

a) 9

b) 13

c) 15

d) 21

**Soru 4.** ResNet-50, 512×512 girdi. Çıkış adımını 16'dan 8'e düşürünce ölçülen FLOP yaklaşık kaç kat artar (64,9 G → 199,3 G) ve neden 4 değil?

a) 3,07 kat; layer1-2 ve gövde (stem) sabit kalır, yalnız layer3 ve layer4 çözünürlüğü iki katına çıkar

b) 2 kat; çözünürlük iki katına çıktığı için

c) 4 kat; piksel sayısı dört kat

d) 1,5 kat; sadece layer4 etkilenir

**Soru 5.** *w* = (1, 4, 2), piksel ağırlıkları `w_y = (1, 2, 4, 2, 1)`, `Σ w_ynll = 3,522`. `F.cross_entropy(weight=w)` (varsayılan *mean*) sonucu nedir?

a) 0,704

b) 0,352

c) 3,522

d) 1,174

### Kendin yap

1. **İki sınıf, karışıklık matrisi.** `C=[50 10; 5 35]` (satır gerçek, sütun tahmin). Her sınıf için IoU ve Dice, mIoU, piksel doğruluğu ve ortalama Dice'ı hesapla. Sınıf 1'in anması ve kesinliği nedir? **Cevap:**  IoU₀ = 50/(50 + 10 + 5) = 50/65 = 0,7692; IoU₁ = 35/(35 + 5 + 10) = 35/50 = 0,7. mIoU = 0,7346. Piksel doğruluğu (50 + 35)/100 = 0,85. Dice₀ = 100/(100 + 10 + 5) = 0,8696; Dice₁ = 70/(70 + 5 + 10) = 70/85 = 0,8235; ortalama 0,8465. Sınıf 1 anması 35/(35 + 5) = 0,875; kesinliği 35/(35 + 10) = 0,7778. Dikkat: IoU₁ ve Dice₁ arasında 2*J*/(1 + *J*) = 1,4/1,7 = 0,8235 ilişkisi tutar.
2. **Transpoze evrişimin örtüşme haritası.** *k* = 3, *s* = 2, 5×5 girdi, bütün çekirdek ağırlıkları 1. Çıkış kaç boyunda? Çıkışta kaç piksel *c* = 1, kaç piksel *c* = 2, kaç piksel *c* = 4 değerini alır? Toplamları denetle. **Cevap:**  Her yönde (5 − 1)2 + 3 = 11; çıkış 11×11 = 121 piksel. Bir boyutta sayı *c* = (1, 1, 2, 1, 2, 1, 2, 1, 2, 1, 1): dört tane 2 (konum 2, 4, 6, 8), yedi tane 1. İki boyutta `c = c_(satır)·c_(sütun)`: *c* = 4 için 4×4 = 16 piksel; *c* = 2 için 2·(4·7) = 56; *c* = 1 için 7×7 = 49. Toplam piksel 16 + 56 + 49 = 121. Toplam örtüşme 16·4 + 56·2 + 49 = 225 = 5·5·9: her girdi 3×3 = 9 çekirdek noktası serpiştirir. Sınama: iç bölgede dama tahtası.
3. **Dice gradyanı ve CE.** 1000 piksel, *b* = 30 pozitif, tahmin *p* ≡ 0, *ε* = 1. Pozitif piksel başına `∂L_(Dice)/∂p` ve pozitiflerdeki toplam nedir? *p* ≡ 0,5 olan bir ağda (logit gradyanı *p* − 1) CE'nin pozitifler üzerindeki toplam gradyanı kaçtır? Hangisi küçük nesneyi daha çok önemser? **Cevap:**  *Z* = *b* + *ε* = 31, *N* = *ε* = 1. ∂*L*/∂*p* = −(2*Z* − *N*)/*Z*² olduğundan −(2·30 + 1)/31² = −61/961 = −0,0635 (formül: −(2*b* + 1)/(*b* + 1)²). Toplam 30·(−0,0635) = −1,904. CE: 30·(−0,5) = −15. Dice toplamı *b*'den bağımsız (≈ −2); CE toplamı *b* ile büyür. Dolayısıyla Dice küçük nesneye göreli olarak daha çok ağırlık verir (kodun *b* = 3 ve *b* = 300 örneğinde toplamlar −1,31 ve −1,99). Dikkat: bu başlangıç gradyanıdır; eğitim ilerledikçe *Z* ve *N* değişir.

## Konu 2: Örnek ve panoptik bölütleme: Mask R-CNN ve PQ

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 0015).** kutunun sol kenarı *x* = 37,3 piksel, özellik haritasının adımı 16. RoIPool ve RoIAlign bu kenarı özellik haritasında hangi koordinata koyar?

**Soru 2 (Ders 0024).** piksel başına softmax + çapraz entropi ile piksel başına sigmoid + ikili çapraz entropi arasındaki yapısal fark nedir?

**Soru 3 (Ders 0014).** gerçek maske *g* 10 piksel, tahmin *p* 8 piksel ve tamamen *g*'nin içinde. IoU nedir? *g* kalabalık (crowd) bölgesi olsaydı pycocotools paydayı nasıl alırdı?

### Neden gerekli

Anlamsal bölütleme (Ders 0024) her piksele bir sınıf verir ama aynı sınıftan iki nesneyi ayırmaz: yan yana iki insan tek "insan" lekesidir. Birçok iş nesne başına bilgi ister: kaç insan var, her birinin alanı ne, hangisi hangisinin önünde, robot hangi nesneyi tutacak, hangi hücre hangisi. Bu göreve örnek bölütleme (instance segmentation) denir: her nesne için bir sınıf ve bir piksel maskesi.

Örnek bölütleme gökyüzü, yol ve çim gibi biçimsiz bölgeleri hiç ele almaz. Panoptik bölütleme (Kirillov ve ark., 1801.00868) ikisini birleştirir: her piksel tam bir (sınıf, örnek no) çifti alır. Yeni bir ölçüt gerekir; çünkü AP güven skoru ister (anlamsal çıktıda skor yok) ve mIoU nesne sayısını görmez. Panoptik kalite (PQ) bu boşluğu doldurur.

Bu ders üç parça kurar. Üçü de sonraki derslerin altyapısıdır (0026 Mask2Former aynı PQ ile ölçülür; 0027 SAM maske çıktısı verir):

- **Mask R-CNN.** Faster R-CNN'e (Ders 0015) paralel bir maske dalı eklemek. İki karar belirleyicidir: nicemlemesiz RoIAlign ve sınıf başına bağımsız ikili maske.
- **Maske değerlendirmesi.** Maske IoU'su, RLE ve maske AP'si. Ders 0014'ün değerlendiricisinde yalnız IoU çekirdeği değişir.
- **Panoptik birleştirme ve PQ.** Örtüşen örnek maskelerini örtüşmesiz bir haritaya çevirmek ve sonucu tek sayıyla ölçmek.

Her sayı kodla doğrulanır: RLE'nin pycocotools ile bayt bayt eşitliği, kendi maske AP'miz ile pycocotools farkı, kendi PQ'umuz ile panopticapi farkı, RoIAlign ve nicemleme karşılaştırması.

### Sezgi

Mask R-CNN iki aşamalı tespitin ikinci aşamasını genişletir. Kutu önerisi (RoI) başına özellik haritasından küçük bir yama kesilir. Yamadan iki iş çıkar: sınıf ve kutu ince ayarı (vektör çıkışı) ve maske (uzamsal çıkış). Maske uzamsal bir yapıdır; tam bağlı katmanla vektöre sıkıştırmak yapıyı bozar. Bu yüzden maske dalı Ders 0024'teki FCN fikrini RoI başına uygular: evrişim ve yukarı örnekleme.

![Mask R-CNN akışı: RoIAlign, iki dal, maske seçimi, yapıştırma](gorsel/k2-sek-01.png)

*Şekil 1. Mask R-CNN'in ikinci aşaması. Sınıf ve kutu dalı Ders 0015'teki gibidir. Yeni olan maske dalıdır: 14×14 RoI özelliğinden *K* kanallı 28×28 maske üretir; sınıflandırma dalının seçtiği sınıfın kanalı kullanılır (kesikli ok).*

Panoptik çıktıda iki ağ ya da iki baş çalışır: dokular için anlamsal baş, şeyler için örnek başı. Sorun şudur: örnek maskeleri örtüşebilir ve anlamsal başın şey piksellerine verdiği etiketle çelişebilir. Panoptik çıktıda her piksel tek etiket alır (makale §3: örtüşme yok). Birleştirme kuralı örtüşmeyi çözer: önce yüksek skorlu örnek boyanır, sonra kalan boşluk anlamsal etiketle doldurulur.

![Bir boyutlu panoptik örnek: gerçek ve tahmin segmentleri ve eşleşmeler](gorsel/k2-sek-02.png)

*Şekil 2. Elle PQ örneğinin görüntüsü (Bölüm 5). Bir boyutlu, 60 piksellik şeritte sınıf A (şey: g1-g3, p1-p4) ve sınıf B (doku "zemin": her yerde kalan pikseller). Eşleşenler düz çizgiyle bağlı. *g*₂ ile *p*₂: kesişim 4, birleşim 8, IoU tam 0,5; eşik kesin büyüklük ister, eşleşme olmaz.*

Sezginin sınaması dört yerde yapılır: (1) nicemleme maskenin sınırını kaydırır, bunu kutu genişliği ve adımdan hesaplarız ve gerçek COCO maskelerinde ölçeriz; (2) sınıf başına sigmoid, diğer sınıf kanallarına sıfır gradyan gönderir, softmax göndermez; (3) pycocotools ve panopticapi ile aynı sayıyı veririz; (4) birleştirme kuralı PQ'yu değiştirir: sıra ve eşik bir ayar değil, ölçüt parçasıdır.

### Matematik: adım adım

**Gösterim.** Görüntü *H*×*W*, piksel kümesi Ω. Maske, Ω'nın bir alt kümesi *M* ⊆ Ω ya da ikili harita *M* ∈ {0, 1}ᴴˣᵂ; |*M*| piksel sayısı. RoI (ilgi bölgesi) kutusu *r* = (*x*₀, *y*₀, *x*₁, *y*₁), genişlik *w* = *x*₁ − *x*₀, yükseklik *h* = *y*₁ − *y*₀. Maske başı çözünürlüğü *m* (Mask R-CNN: *m* = 28), sınıf sayısı *K*, sınıf *k* için maske logiti *a*ₖ(*i*, *j*), *i*, *j* ∈ {0, …, *m* − 1}. Sigmoid *σ*(*a*) = 1/(1 + *e*⁻ᵃ). Aşama 3 gösterimi geçerlidir. Panoptik çıktıda piksel *x*'in etiketi (ℓ(*x*), *z*(*x*)): ℓ sınıf, *z* örnek numarası; dokularda *z* önemsizdir (Panoptic Segmentation §3).

#### 1. RLE ve maske IoU'su

Kaynak: COCO biçimi (Ders 0014'ün veri kümesi); algoritma pycocotools'un `rle` kodunun yeniden yazımıdır. Maske *H*×*W* boolean bir dizidir; her maske için *HW* bayt yazmak yerine aynı değerli koşuları saklarız.

![Türetme kartı: 1. RLE ve maske IoU'su](gorsel/k2-tur-01.png)

*Türetme kartı: RLE ve maske IoU'su (adımlar numaralı).*

#### 2. Maske kaybı: sınıf başına sigmoid

Kaynak: Mask R-CNN §3 (1703.06870). Her RoI için çok görevli kayıp `L = L_cls + L_box + L_(mask)`. Maske dalı *Km*² boyutlu çıktı verir: *K* adet *m*×*m* ikili maske.

![Türetme kartı: 2. Maske kaybı: sınıf başına sigmoid](gorsel/k2-tur-02.png)

*Türetme kartı: Maske kaybı: sınıf başına sigmoid (adımlar numaralı).*

#### 3. RoIAlign, nicemleme hatası ve yapıştırma

Kaynak: Mask R-CNN §3, "RoIAlign" paragrafı ve Şekil 3.

![Türetme kartı: 3. RoIAlign, nicemleme hatası ve yapıştırma](gorsel/k2-tur-03.png)

*Türetme kartı: RoIAlign, nicemleme hatası ve yapıştırma (adımlar numaralı).*

#### 4. Maske AP'si: Ders 0014'ün değerlendiricisi

Kaynak: COCO değerlendirme protokolü (Ders 0014); Mask R-CNN §4. Maske AP'si kutu AP'siyle aynı algoritmadır; yalnız üç yer değişir.

![Türetme kartı: 4. Maske AP'si: Ders 0014'ün değerlendiricisi](gorsel/k2-tur-04.png)

*Türetme kartı: Maske AP'si: Ders 0014'ün değerlendiricisi (adımlar numaralı).*

#### 5. Panoptik kalite (PQ) ve eşleşmenin tekliği

Kaynak: Panoptic Segmentation §4 (1801.00868). Panoptik çıktı `f:Ω→L×ℕ` bir haritadır; her piksel tek (ℓ, *z*) çifti alır ya da void'dir. Segment, aynı (ℓ, *z*) çiftli piksellerin kümesidir. Segmentler ayrıktır (§3: örtüşme yoktur; tahmin de bunu sağlamak zorundadır).

![Türetme kartı: 5. Panoptik kalite (PQ) ve eşleşmenin tekliği](gorsel/k2-tur-05.png)

*Türetme kartı: Panoptik kalite (PQ) ve eşleşmenin tekliği (adımlar numaralı).*

#### 6. Panoptik birleştirme: örtüşme çözümü

Girdi: örnek tahminleri (*c*ᵢ, *s*ᵢ, *M*ᵢ), *i* = 1..*n* (sınıf, skor, maske) ve doku haritası *S*: Ω → {doku sınıfları} ∪ {0}. Çıktı: örtüşmesiz panoptik harita. Kural makaledeki değil mühendislik seçimidir; makale yalnız çıktının ayrık olmasını şart koşar (§3). Kuralın her parçası PQ'yu değiştirdiği için kodda ölçeriz.

![Türetme kartı: 6. Panoptik birleştirme: örtüşme çözümü](gorsel/k2-tur-06.png)

*Türetme kartı: Panoptik birleştirme: örtüşme çözümü (adımlar numaralı).*

#### 7. Videoda örnek maskelerinin izlenmesi (önizleme)

Aynı fikir kareler arasında: *t* ve *t* + 1 karelerindeki maskelerin IoU matrisini kur ve eşle. Kare içinde panoptik harita ayrıktır, kareler arasında segmentler hareket ettiği için IoU düşer; sıkı eşik (> 0,5) teklik verir ama maskeler örtüşünce teorem artık geçerli değildir. Güvenilir izleme için hareket modeli ve Macar eşleme gerekir (Ders 0028-0029); bellekli maske yayılımı Ders 0027'dedir (SAM 2). Kodun 7. bölümü yalnız IoU eşlemesinin ne kadar yeterli olduğunu ölçer.

### Elle örnek

Her sayı kâğıtta bulunur; kod aynı sayıları üretir (Bölüm 1, 2, 3 ve 5 çıktıları).

**Örnek 1: RLE ve maske IoU'su.** 4×4 maske *A* (1: nesne):

```
0 1 1 0
0 1 1 0
0 0 0 0
1 0 0 1
```

![Türetme kartı: ](gorsel/k2-tur-07.png)

*Türetme kartı:  (adımlar numaralı).*

**Örnek 2: maske kaybı, *K* = 2, *m* = 2.** Gerçek sınıf *k* = 1. Hedef *y* = (1, 0, 1, 1) (satır öncelikli). Sınıf 1 logitleri *a*₁ = (1; − 2; 0,5; − 0,5), sınıf 0 logitleri *a*₀ = (0,5; − 1; 2; 0).

![Türetme kartı: ](gorsel/k2-tur-08.png)

*Türetme kartı:  (adımlar numaralı).*

**Örnek 3: 1B yapıştırma.** *m* = 4, *p* = (0,2; 0,9; 0,8; 0,1); kutu *x*₀ = 0, *x*₁ = 8, *w* = 8. Çıkış pikseli *x* = 0..7. Sıfır dolgulu dizi (0; 0,2; 0,9; 0,8; 0,1; 0).

![Türetme kartı: ](gorsel/k2-tur-09.png)

*Türetme kartı:  (adımlar numaralı).*

**Örnek 4: nicemleme.** Kutu *x* ∈ [37,3; 101,3], *w* = 64, *s* = 16.

![Türetme kartı: ](gorsel/k2-tur-10.png)

*Türetme kartı:  (adımlar numaralı).*

**Örnek 5: PQ, 60 piksellik şerit (Şekil 2).** Sınıf A (şey): GT *g*₁ = [0, 10), *g*₂ = [12, 18), *g*₃ = [20, 24). Tahmin *p*₁ = [2, 12), *p*₂ = [14, 20), *p*₃ = [20, 23), *p*₄ = [30, 35). Sınıf B (doku "zemin"): kalan pikseller. Her piksel bir segmentte; void yok.

![Türetme kartı: ](gorsel/k2-tur-11.png)

*Türetme kartı:  (adımlar numaralı).*

**Örnek 6: örtüşme çözümü.** A: skor 0,9, 100 piksel. B: skor 0,8, 100 piksel, 70 pikseli A ile ortak. *τ*ᵨ = 0,5.

![Türetme kartı: ](gorsel/k2-tur-12.png)

*Türetme kartı:  (adımlar numaralı).*

### Kod: sıfırdan ve doğrulama

Dosya: `asama-5/kod/0025_ornek_panoptik.py`. GPU için zorunlu sarmalayıcıyla çalıştır: `asama-5/.venv-gpu/Scripts/python.exe araclar/gpu_calistir.py asama-5/.venv-gpu/Scripts/python.exe -X utf8 asama-5/kod/0025_ornek_panoptik.py`. Süre yaklaşık iki dakika (kilit beklemesi hariç); tepe GPU belleği 1,84 GB; tohum sabit. Ders 0014'ün değerlendiricisi (`0014_tespit_degerlendirme.py`) `importlib` ile içe aktarılır, yeniden yazılmaz.

**Bu makinede çalıştırılanlar ve eşdeğerler.** `pycocotools` kurulu; `panopticapi` pip'te yoktu, GitHub'dan (cocodataset/panopticapi) aynı ortama kuruldu ve `pq_compute_single_core` ile çağrıldı. Mask R-CNN ağırlığı `maskrcnn_resnet50_fpn` `COCO_V1` (torchvision) indirildi. Resmî COCO panoptik gerçek verisi (`panoptic_val2017`) bu makinede yok. Bu yüzden iki panoptik ortam kullanıldı: (a) kodda üretilen sentetik sahneler (gökyüzü, çim, yol dokuları; kişi ve araba şeyleri); (b) COCO val2017 ilk 300 görüntü: gerçek panoptik, örnek maskelerinden (alanı büyük olan altta, küçük olan üstte boyanır; kalabalık bölge void) ve tek "arka plan" dokusundan türetilir. İkincisi resmî COCO panoptik değildir; PQ sayıları resmî sayılarla kıyaslanamaz, yalnız kendi PQ'muzu panopticapi ile karşılaştırmak içindir.

**Ana işlevler.**

- `rle_kodla`, `rle_coz`, `kesisim_rle`, `maske_iou_rle`: Bölüm 1; RLE üzerinde çözmeden kesişim.
- `yapistir`: Bölüm 3, adım 5-6; 28×28 maskeyi kutuya sıfır dolgulu çift doğrusal yapıştırır.
- Maske AP'si: `M14.coco_bbox_iou` geçici olarak maske IoU'suyla değiştirilir; kutu yerine RLE dizinini taşıyan bir "kutu" vektörü verilir (`[dizin, 0, alan, 1]`). Ders 0014'ün geri kalan değerlendirme kodu aynen çalışır.
- `pq_istat`, `pq_ozet`: Bölüm 5; eşleşme, void kuralı, SQ, RQ, PQ. `birlestir`: Bölüm 6.
- `panopticapi_pq`: aynı girdiyi PNG (kimlik RGB'ye kodlanır) ve JSON olarak yazar, panopticapi ile hesaplar.
- `sahne`, `sahne_tahmin`: sentetik panoptik gerçek ve bozulmuş tahmin (kaymış sınır, yanlış doku dikdörtgeni, kaçırılan nesne, yanlış sınıf, yinelenen tespit, yalancı pozitif).

**RLE ve maske IoU'su**

```
def rle_kodla(m):
    """İkili maske (H,W) -> COCO RLE sayıları: sütun-öncelikli (Fortran) akış, 0 ile başlayan koşular."""
    v = np.asarray(m, bool).ravel(order="F")
    if v.size == 0:
        return [0]
    sinir = np.flatnonzero(v[1:] != v[:-1]) + 1
    kes = np.concatenate([[0], sinir, [v.size]])
    sayilar = np.diff(kes).tolist()
    return sayilar if not v[0] else [0] + sayilar

def rle_coz(sayilar, h, w):
    v = np.zeros(h * w, bool)
    poz, deger = 0, False
    for c in sayilar:
        if deger:
            v[poz:poz + c] = True
        poz += c
        deger = not deger
    return v.reshape((h, w), order="F")

def birler(sayilar):
    poz, aralik = 0, []
    for i, c in enumerate(sayilar):
        if i % 2 == 1 and c > 0:
            aralik.append((poz, poz + c))
        poz += c
    return aralik

def kesisim_rle(a, b):
    """İki RLE'nin kesişim alanı: bire-bir koşu aralıklarının iki işaretçili taranması (çözmeden)."""
    A, B = birler(a), birler(b)
    i = j = t = 0
    while i < len(A) and j < len(B):
        lo, hi = max(A[i][0], B[j][0]), min(A[i][1], B[j][1])
        if hi > lo:
            t += hi - lo
        if A[i][1] < B[j][1]:
            i += 1
        else:
            j += 1
    return t

def maske_iou_rle(a, b, kalabalik=False):
    k = kesisim_rle(a, b)
    aa, ab = alan_rle(a), alan_rle(b)
    u = aa if kalabalik else aa + ab - k      # pycocotools: kalabalık GT'de payda tespitin alanı
    return k / u if u > 0 else 0.0
```

**Yapıştırma**

```
def yapistir(p, kutu, H, W):
    """p (m,m) olasılık maskesi, kutu (x0,y0,x1,y1) sürekli. (H,W) olasılık haritası.
    Çıkış piksel merkezi (x+0.5) kutuya oranlanır: u = (x+0.5-x0)/(x1-x0)*m - 0.5; çift doğrusal; kutu dışı 0.
    Maske 1 piksel sıfır dolguyla genişletilir (torchvision ile aynı fikir)."""
    m = p.shape[0]
    x0, y0, x1, y1 = [float(v) for v in kutu]
    pp = np.zeros((m + 2, m + 2), np.float64)
    pp[1:-1, 1:-1] = p
    cik = np.zeros((H, W), np.float64)
    xa, xb = max(int(np.floor(x0)), 0), min(int(np.ceil(x1)), W)
    ya, yb = max(int(np.floor(y0)), 0), min(int(np.ceil(y1)), H)
    if xb <= xa or yb <= ya:
        return cik
    xs = np.arange(xa, xb) + 0.5
    ys = np.arange(ya, yb) + 0.5
    ux = (xs - x0) / (x1 - x0) * m - 0.5 + 1       # dolgulu dizide konum
    uy = (ys - y0) / (y1 - y0) * m - 0.5 + 1
    icx = (xs >= x0) & (xs <= x1)
    icy = (ys >= y0) & (ys <= y1)
    ix0 = np.clip(np.floor(ux).astype(int), 0, m)
    iy0 = np.clip(np.floor(uy).astype(int), 0, m)
    fx = np.clip(ux - ix0, 0, 1)
    fy = np.clip(uy - iy0, 0, 1)
    v = (pp[np.ix_(iy0, ix0)] * np.outer(1 - fy, 1 - fx) + pp[np.ix_(iy0, ix0 + 1)] * np.outer(1 - fy, fx)
         + pp[np.ix_(iy0 + 1, ix0)] * np.outer(fy, 1 - fx) + pp[np.ix_(iy0 + 1, ix0 + 1)] * np.outer(fy, fx))
    v = v * np.outer(icy, icx)
    cik[ya:yb, xa:xb] = v
    return cik
```

**Maske AP'si: Ders 0014 değerlendiricisinin IoU çekirdeğini değiştirmek**

```
def maske_iou(d, g, kal):
    cik = np.zeros((len(d), len(g)))
    di = d[:, 0].astype(int)
    gi = g[:, 0].astype(int)
    for p, a in enumerate(di):
        for q, b in enumerate(gi):
            k = kesisim_rle(DT_RLE[a], GT_RLE[b])
            u = DT_ALAN[a] if kal[q] else DT_ALAN[a] + GT_ALAN[b] - k
            cik[p, q] = k / u if u > 0 else 0.0
    return cik

orijinal = M14.coco_bbox_iou
t0 = time.time()
M14.coco_bbox_iou = maske_iou
try:
    ap_m = M14.coco_degerlendir(gt_m, dets_m, img_ids=IMG)["stats"]
finally:
    M14.coco_bbox_iou = orijinal
```

**Panoptik kalite**

```
def pq_istat(gt, gt_kat, pr, pr_kat, st):
    """gt, pr: (H,W) segment kimliği haritaları; 0 = boş (GT'de void). gt_kat, pr_kat: {kimlik: sınıf}.
    st: {sınıf: [iou_toplam, TP, FP, FN]} biriktirilir. Eşleşme: aynı sınıf ve IoU > 0,5.
    IoU paydası: |p| + |g| - |p ∩ g| - |p ∩ void| (makale §4.2 void kuralı)."""
    G, P = gt.astype(np.int64), pr.astype(np.int64)
    nP = int(P.max()) + 1
    u, c = np.unique(G * nP + P, return_counts=True)
    ort = {(int(a // nP), int(a % nP)): int(n) for a, n in zip(u, c)}
    ga, pa = defaultdict(int), defaultdict(int)
    for (g, p), n in ort.items():
        ga[g] += n
        pa[p] += n
    gm, pm = set(), set()
    for (g, p), n in ort.items():
        if g == 0 or p == 0 or gt_kat[g] != pr_kat[p]:
            continue
        iou = n / (pa[p] + ga[g] - n - ort.get((0, p), 0))
        if iou > 0.5:
            assert g not in gm and p not in pm, "teklik bozuldu"
            gm.add(g)
            pm.add(p)
            s = st.setdefault(gt_kat[g], [0.0, 0, 0, 0])
            s[0] += iou
            s[1] += 1
    for g, k in gt_kat.items():
        if g not in gm and ga[g] > 0:
            st.setdefault(k, [0.0, 0, 0, 0])[3] += 1
    for p, k in pr_kat.items():
        if p not in pm and pa[p] > 0:
            if ort.get((0, p), 0) / pa[p] > 0.5:       # çoğu void üstünde: yok say
                continue
            st.setdefault(k, [0.0, 0, 0, 0])[2] += 1

def pq_ozet(st, kat_sema, filtre=None):
    """kat_sema: {sınıf: isthing}. filtre: None (hepsi), 1 (şeyler), 0 (dokular). Döner (PQ, SQ, RQ, n)."""
    pq = sq = rq = 0.0
    n = 0
    for k, th in kat_sema.items():
        if filtre is not None and th != filtre:
            continue
        iou, tp, fp, fn = st.get(k, [0.0, 0, 0, 0])
        if tp + fp + fn == 0:
            continue
        n += 1
        d = tp + 0.5 * fp + 0.5 * fn
        pq += iou / d
        sq += iou / tp if tp else 0.0
        rq += tp / d
    return (pq / n, sq / n, rq / n, n) if n else (0.0, 0.0, 0.0, 0)
```

**Birleştirme (örtüşme çözümü)**

```
def birlestir(inst, stuff_harita, H, W, skor_esik=0.5, kalan_esik=0.5, sira="skor"):
    """Panoptik birleştirme. inst: [{'kat','skor','maske'(bool HxW)}]; stuff_harita: (H,W) doku sınıfı (0 = yok).
    Örnekler skora göre azalan (ya da sira='skor_artan' / 'alan') boyanır; önceden boyanan pikseller korunur;
    kalan alan / özgün alan < kalan_esik ise örnek atılır. Boşta kalanlara doku sınıfı yazılır."""
    pan = np.zeros((H, W), np.int32)
    kat = {}
    adaylar = [d for d in inst if d["skor"] >= skor_esik]
    if sira == "skor":
        adaylar.sort(key=lambda d: -d["skor"])
    elif sira == "skor_artan":
        adaylar.sort(key=lambda d: d["skor"])
    elif sira == "alan":
        adaylar.sort(key=lambda d: -int(d["maske"].sum()))
    nid = 1
    for d in adaylar:
        ozgun = int(d["maske"].sum())
        if ozgun == 0:
            continue
        yeni = d["maske"] & (pan == 0)
        if yeni.sum() / ozgun < kalan_esik or yeni.sum() == 0:
            continue
        pan[yeni] = nid
        kat[nid] = d["kat"]
        nid += 1
    for s in np.unique(stuff_harita):
        if s == 0:
            continue
        yer = (stuff_harita == s) & (pan == 0)
        if yer.any():
            pan[yer] = 500 + int(s)
            kat[500 + int(s)] = int(s)
    return pan, kat
```

**Gerçek çıktı** (`asama-5/kod/cikti/0025_cikti.txt`, olduğu gibi)

```
görüntü 300, açıklama 2168, kalabalık 23

=== 1. RLE: elle örnek, pycocotools ile karşılaştırma, RLE üzerinde maske IoU'su ===
4x4 maske (satır satır):
[[0 1 1 0]
 [0 1 1 0]
 [0 0 0 0]
 [1 0 0 1]]
sütun-öncelikli akış : [0, 0, 0, 1, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 1]
RLE sayıları (0 ile başlar): [3, 3, 2, 2, 5, 1]  toplam 16  alan 6
çözüm == özgün: True
A birler aralıkları: [(3, 6), (8, 10), (15, 16)]  B sayıları [4, 4, 8]  B birler aralıkları: [(4, 8)]
kesişim 2, |A|=6, |B|=4, IoU 0.2500; kalabalık B için (payda |A|) 0.3333; pycocotools IoU 0.2500
pycocotools sıkıştırılmış sayılar: b'332O3O'  bizimki (frPyObjects): b'332O3O'
300 rastgele maske: sıkıştırılmış RLE bayt bayt aynı ve çözüm doğru: 300/300
400 gerçek COCO maskesi: döngü doğru 400/400; ortalama koşu sayısı 260.7; ham 274281 piksel/maske, RLE 260.7 tamsayı/maske
RLE kesişim IoU, 10300 çift (116 kalabalık-GT çifti): pycocotools farkı en çok 0.00e+00

=== 2. Maske kaybı: sınıf başına sigmoid + ikili çapraz entropi ===
sınıf 1 logit  : [1.0, -2.0, 0.5, -0.5]
sigmoid        : [0.731059, 0.119203, 0.622459, 0.377541]
hedef          : [1.0, 0.0, 1.0, 1.0]
piksel kaybı   : [0.313262, 0.126928, 0.474077, 0.974077]
L_mask = ortalama = 0.472086  (PyTorch BCE-logits: 0.472086)
gradyan sınıf 0 kanalı: [0.0, 0.0, 0.0, 0.0]   sınıf 1 kanalı: [-0.067235, 0.029801, -0.094385, -0.155615]
gradyan = (sigmoid - hedef)/4 : [-0.067235, 0.029801, -0.094385, -0.155615]
softmax kaybı (piksel başına 2 sınıf, ortalama) 0.865707
softmax (sınıf yarışması) olasılığı sınıf 0, piksel başına: [0.377541, 0.731059, 0.817574, 0.622459]
softmax kaybında sınıf 0 kanalı gradyanı (sıfır değil): [0.094385, -0.067235, 0.204394, 0.155615]
torchvision maskrcnn_loss 0.81058204  kendi (seçili kanal BCE) 0.81058204  fark 0.00e+00
seçili kanal gradyan toplamı 0.4860, diğer 90 kanalın toplamı 0.0
hedef değerleri: en küçük 0.000, en büyük 1.000 (torchvision hedefi eşiklemez; roi_align çıktısı sürekli)

=== 3. Yapıştırma ve RoIAlign / nicemleme ===
1B elle örnek: m=4 satır olasılığı [0.2, 0.9, 0.8, 0.1]  kutu x0=0, x1=8
  x=0: u=-0.25  i0=-1  f=0.75  -> 0.1500
  x=1: u=+0.25  i0=+0  f=0.25  -> 0.3750
  x=2: u=+0.75  i0=+0  f=0.75  -> 0.7250
  x=3: u=+1.25  i0=+1  f=0.25  -> 0.8750
  x=4: u=+1.75  i0=+1  f=0.75  -> 0.8250
  x=5: u=+2.25  i0=+2  f=0.25  -> 0.6250
  x=6: u=+2.75  i0=+2  f=0.75  -> 0.2750
  x=7: u=+3.25  i0=+3  f=0.25  -> 0.0750
eşik 0.5 sonrası: [0, 0, 1, 1, 1, 1, 0, 0]
kod (2B, satır 3): [0.15, 0.375, 0.725, 0.875, 0.825, 0.625, 0.275, 0.075]
nicemleme formülü: kayma d için IoU = (w-d)/(w+d); w=64
  d=5.3: IoU 0.8470
  d=8.0: IoU 0.7778
  kutu [37.3, 101.3], adım 16: [37.3/16]=2 -> 32; [101.3/16]=6 -> 96
adım 16: 600 gerçek maske (kutu en az 16x16), RoI maskesi 28x28, eşik 0.5
  RoIAlign                       ort IoU 0.7265  küçük(<32²) 0.3327 (n=146)  orta 0.7860 (n=271)  büyük 0.9524 (n=183)
  Nicemli RoI + çift doğrusal    ort IoU 0.6767  küçük(<32²) 0.3311 (n=146)  orta 0.7068 (n=271)  büyük 0.9078 (n=183)
  RoIPool (maks)                 ort IoU 0.5170  küçük(<32²) 0.2053 (n=146)  orta 0.4943 (n=271)  büyük 0.7993 (n=183)
adım 32: 600 gerçek maske (kutu en az 16x16), RoI maskesi 28x28, eşik 0.5
  RoIAlign                       ort IoU 0.4781  küçük(<32²) 0.0122 (n=146)  orta 0.4459 (n=271)  büyük 0.8973 (n=183)
  Nicemli RoI + çift doğrusal    ort IoU 0.4416  küçük(<32²) 0.0128 (n=146)  orta 0.4082 (n=271)  büyük 0.8332 (n=183)
  RoIPool (maks)                 ort IoU 0.3277  küçük(<32²) 0.0179 (n=146)  orta 0.2690 (n=271)  büyük 0.6618 (n=183)

=== 4. torchvision Mask R-CNN: biçimler, çıkarım, maske AP'si ===
toplam parametre 44,401,393; maske başı (4 evrişim) 2,360,320; maske tahmincisi (dönüşlü evrişim + 1x1) 285,787
maske RoIAlign: (14, 14) örnekleme 2 ; maske çözünürlüğü: 14x14 -> 28x28; sınıf sayısı 91
görüntü 632: dönüştürülmüş boyut (800, 1088), öneri 1000, tespit 100
  maske RoI öznitelikleri (100, 256, 14, 14) -> maske logitleri (100, 91, 28, 28)
  roi_heads çıktısı d['masks']: (100, 1, 28, 28) (28x28 olasılık; yapıştırma sonra, postprocess'te)
  kendi yapıştırma ile torchvision paste_masks_in_image: 100 maske, ikili maske IoU ort 0.9116 en düşük 0.7757; piksel olasılığı ort mutlak fark 0.00010
    kutu geometrik kenarı [0, 32):  69 maske, ort IoU 0.8955
    kutu geometrik kenarı [32, 96):  24 maske, ort IoU 0.9363
    kutu geometrik kenarı [96, 1e+09):   7 maske, ort IoU 0.9859
300 görüntü çıkarım + yapıştırma + RLE: 46.1 s (154 ms/görüntü); tepe GPU belleği 1.84 GB
toplam tespit 10264 (görüntü başına 34.2); score_thresh 0.05, en çok 100
ölçüt                        maske kendi maske pycoco | kutu kendi kutu pycoco
AP @[.50:.95] all  100            0.3994       0.3994 |     0.4380      0.4380
AP @.50       all  100            0.6352       0.6352 |     0.6574      0.6574
AP @.75       all  100            0.4220       0.4220 |     0.4821      0.4821
AP @[.50:.95] small 100           0.2262       0.2262 |     0.2888      0.2888
AP @[.50:.95] medium 100          0.4098       0.4098 |     0.4661      0.4661
AP @[.50:.95] large 100           0.5599       0.5599 |     0.5540      0.5540
AR @[.50:.95] all    1            0.3340       0.3340 |     0.3594      0.3594
AR @[.50:.95] all   10            0.4947       0.4947 |     0.5403      0.5403
AR @[.50:.95] all  100            0.5093       0.5093 |     0.5570      0.5570
AR @[.50:.95] small 100           0.3202       0.3202 |     0.3702      0.3702
AR @[.50:.95] medium 100          0.5086       0.5086 |     0.5709      0.5709
AR @[.50:.95] large 100           0.6682       0.6682 |     0.7027      0.7027
en büyük fark: maske 0.00e+00, kutu 0.00e+00; süre: kendi (RLE, çözmeden) 2.6 s, pycocotools 1.3 s

=== 5. PQ: elle örnek ve teklik teoremi ===
GT : {1: '[0,10)', 2: '[12,18)', 3: '[20,24)'} + zemin(9) kalan; sınıf {1: 11, 2: 11, 3: 11, 9: 1}
Tah: {1: '[2,12)', 2: '[14,20)', 3: '[20,23)', 4: '[30,35)'} + zemin(9) kalan; sınıf {1: 11, 2: 11, 3: 11, 4: 11, 9: 1}
  IoU(g1, p1) = 8/12 = 0.6667
  IoU(g2, p2) = 4/8 = 0.5000
  IoU(g3, p3) = 3/4 = 0.7500
  IoU(g9, p9) = 31/45 = 0.6889
  sınıf 11: TP=2 FP=2 FN=1 toplamIoU=1.4167  PQ=0.4048 SQ=0.7083 RQ=0.5714
  sınıf 1: TP=1 FP=0 FN=0 toplamIoU=0.6889  PQ=0.6889 SQ=0.6889 RQ=1.0000
  ortalama (iki sınıf): PQ=0.5468 SQ=0.6986 RQ=0.7857; şeyler PQ 0.4048, dokular PQ 0.6889
  ortalama SQ x ortalama RQ = 0.5489  (ortalama PQ = 0.5468: eşit değil)
  panopticapi: PQ 0.5468 SQ 0.6986 RQ 0.7857
teklik: 20000 rastgele (g, ayrık p1..p3) denemede IoU>0.5 olan tahmin sayısı 1'i aştı: 0 kez; IoU(p1,g)+IoU(p2,g) en büyük değer 1.0000 (kanıt: <= 1)
karşı örnek (örtüşen tahmin, p2 = p1 kopyası): g ile IoU>0.5 olan iki tahmin 2550 denemede

=== 6. Panoptik birleştirme ve PQ ===
sentetik 150 sahne, hepsi   : PQ 0.7053  SQ 0.8085  RQ 0.8563  (sınıf sayısı 5)
sentetik 150 sahne, şeyler  : PQ 0.4607  SQ 0.7187  RQ 0.6406  (sınıf sayısı 2)
sentetik 150 sahne, dokular : PQ 0.8684  SQ 0.8684  RQ 1.0000  (sınıf sayısı 3)
   sınıf  1 gökyüzü : TP  150 FP   0 FN   0  SQ 0.9326  RQ 1.0000  PQ 0.9326
   sınıf  2 çim     : TP  150 FP   0 FN   0  SQ 0.8115  RQ 1.0000  PQ 0.8115
   sınıf  3 yol     : TP  150 FP   0 FN   0  SQ 0.8610  RQ 1.0000  PQ 0.8610
   sınıf 11 kişi    : TP  191 FP  98 FN 123  SQ 0.6812  RQ 0.6335  PQ 0.4315
   sınıf 12 araba   : TP  183 FP  93 FN 106  SQ 0.7562  RQ 0.6478  PQ 0.4899
kendi PQ ve panopticapi, 40 sahne:
   hepsi   : kendi PQ 0.710377 SQ 0.809650 RQ 0.862795 | panopticapi PQ 0.710377 SQ 0.809650 RQ 0.862795 | en büyük fark 0.0e+00
   şeyler  : kendi PQ 0.477824 SQ 0.726007 RQ 0.656988 | panopticapi PQ 0.477824 SQ 0.726007 RQ 0.656988 | en büyük fark 0.0e+00
   dokular : kendi PQ 0.865412 SQ 0.865412 RQ 1.000000 | panopticapi PQ 0.865412 SQ 0.865412 RQ 1.000000 | en büyük fark 0.0e+00
birleştirme kuralı etkisi (sentetik 150 sahne, şeyler PQ / dokular PQ / tüm PQ):
   skora göre azalan, kalan>=0.5 (varsayılan)   : şeyler 0.4607 (RQ 0.6406)  dokular 0.8684  tümü 0.7053
   skora göre artan                             : şeyler 0.4593 (RQ 0.6430)  dokular 0.8681  tümü 0.7046
   alana göre azalan                            : şeyler 0.4608 (RQ 0.6394)  dokular 0.8684  tümü 0.7054
   kalan eşiği yok (0)                          : şeyler 0.4302 (RQ 0.5985)  dokular 0.8682  tümü 0.6930
   kalan>=0.8                                   : şeyler 0.4580 (RQ 0.6358)  dokular 0.8679  tümü 0.7039
   skor eşiği 0.3                               : şeyler 0.4697 (RQ 0.6578)  dokular 0.8708  tümü 0.7104
   skor eşiği 0.8                               : şeyler 0.1703 (RQ 0.2266)  dokular 0.8446  tümü 0.5749
COCO 300 görüntü (Mask R-CNN, skor>=0.5), hepsi   : PQ 0.4643  SQ 0.7530  RQ 0.5736  (sınıf 79)
COCO 300 görüntü (Mask R-CNN, skor>=0.5), şeyler  : PQ 0.4597  SQ 0.7512  RQ 0.5692  (sınıf 78)
COCO 300 görüntü (Mask R-CNN, skor>=0.5), dokular : PQ 0.8164  SQ 0.8906  RQ 0.9167  (sınıf 1)
  şeyler toplamı: TP 1231, FP 679, FN 889; arka plan: TP 275, FP 25, FN 25
kendi PQ ve panopticapi (COCO alt kümesi, aynı girdi):
   hepsi   : kendi PQ 0.464252 SQ 0.752985 RQ 0.573580 | panopticapi PQ 0.464252 SQ 0.752985 RQ 0.573580 | en büyük fark 0.0e+00
   şeyler  : kendi PQ 0.459738 SQ 0.751221 RQ 0.569181 | panopticapi PQ 0.459738 SQ 0.751221 RQ 0.569181 | en büyük fark 0.0e+00
   dokular : kendi PQ 0.816402 SQ 0.890620 RQ 0.916667 | panopticapi PQ 0.816402 SQ 0.890620 RQ 0.916667 | en büyük fark 0.0e+00
COCO üzerinde birleştirme kuralı etkisi (şeyler PQ / RQ / SQ, tümü PQ):
   skor>=0.5, azalan skor, kalan>=0.5    : şeyler PQ 0.4597 RQ 0.5692 SQ 0.7512  tümü 0.4643
   skor>=0.5, artan skor                 : şeyler PQ 0.4140 RQ 0.5229 SQ 0.7533  tümü 0.4190
   skor>=0.5, kalan eşiği yok            : şeyler PQ 0.4119 RQ 0.5091 SQ 0.7505  tümü 0.4170
   skor>=0.3                             : şeyler PQ 0.4402 RQ 0.5460 SQ 0.7387  tümü 0.4446
   skor>=0.7                             : şeyler PQ 0.4748 RQ 0.5851 SQ 0.7637  tümü 0.4793
örnek maskeleri (skor>=0.5) en az bir piksel örtüşen görüntü: 253/283; birleşim içinde çoklu kapsanan piksel oranı ort 0.1987

=== 7. Videoda maske IoU'suyla kareler arası eşleme (vtest.avi) ===
kare 40, boyut 768x576; kişi maskesi (skor>=0.7) kare başına ort 4.85
t+1 karesindeki 191 maskeden 124 tanesi t karesinde IoU>0.5 ile eşleşti (0.649); ort. eşleşen IoU 0.698; birden çok adayı olan 5; yeni görünen 67

toplam süre 116 s; tepe GPU belleği 1.84 GB
```

**Sonuçların okunması.**

- **1. bölüm:** elle RLE [3, 3, 2, 2, 5, 1], alan 6; pycocotools sıkıştırılmış dizisi (`332O3O`) bizimkiyle aynı. 300 rastgele maskede sıkıştırılmış RLE bayt bayt aynı (300/300). 400 gerçek COCO maskesinde kodla-çöz doğru (400/400). Maske başına ortalama koşu sayısı 260,7 tamsayı; ham maske 274 281 piksel: yaklaşık 1050 kat küçük. RLE üzerindeki IoU, 10 300 çiftte (116'sı kalabalık GT) pycocotools ile 0 farklı. Elle örnek: kesişim 2, IoU 0,25; kalabalık payda ile 0,3333.
- **2. bölüm:** *L*ₘₐₛₖ = 0,472086, PyTorch ile aynı. Sınıf 0 kanalının gradyanı 0; sınıf 1'inki (*σ* − *y*)/4. Softmax karşılığında kayıp 0,865707 ve sınıf 0 gradyanı (0,0944; −0,0672; 0,2044; 0,1556): yarışma. `maskrcnn_loss` ile kendi seçili-kanal BCE'miz 0 farklı. 91 sınıfta seçili kanal gradyan toplamı 0,4860, diğer 90 kanalın toplamı 0. Torchvision hedefi eşiklemez (en küçük 0, en büyük 1 ama aradaki değerler sürekli).
- **3. bölüm:** 1B yapıştırma (0,15; 0,375; 0,725; 0,875; 0,825; 0,625; 0,275; 0,075), elle hesapla aynı; 2B kod aynı satırı verir. Nicemleme formülü 0,847 ve 0,778. Gerçek COCO maskeleriyle (600 maske, adım 16): RoIAlign 0,7265, nicemli RoI + çift doğrusal 0,6767, RoIPool 0,5170. Büyük nesnelerde 0,9524, 0,9078, 0,7993; orta 0,7860, 0,7068, 0,4943. Küçük nesnelerde (`< 32^2`) RoIAlign 0,3327, nicemli RoI 0,3311: burada hata nicemlemeden çok adım 16'nın bilgi kaybıdır. Adım 32'de küçük nesneler ≈ 0,01'e düşer (FPN küçük RoI'leri ince adımlı seviyeden besler, Ders 0015). Makale Tablo 2c ile aynı sıralama: RoIAlign > RoIWarp (nicemli RoI + çift doğrusal) > RoIPool.
- **4. bölüm:** Mask R-CNN R50-FPN toplam 44 401 393 parametre; maske başı 2 360 320 (4×(3·3·256·256 + 256)); tahminci 285 787 (2×2 dönüşlü evrişim 262 400, 1×1 evrişim 23 387). 14×14×256 öznitelik → 91×28×28 logit. Kendi yapıştırmamız ile `paste_masks_in_image` arasında ikili IoU ortalama 0,9116; kutu büyüdükçe artar: 0,8955 (küçük), 0,9363 (orta), 0,9859 (büyük). Fark torchvision'ın kutuyu tamsayıya yuvarlamasından gelir; kendi sürümümüz sürekli koordinatlıdır. 300 görüntü 46,1 s (154 ms/görüntü, çıkarım + yapıştırma + RLE), tepe bellek 1,84 GB.
- **4. bölüm, AP:** maske AP 0,3994 (kendi) ve 0,3994 (pycocotools); kutu AP 0,4380 ve 0,4380. 12 ölçütün hepsinde fark 0. Maske AP kutu APsından düşük (`0,3994< 0,4380`), AP\_75'te fark daha büyük (0,4220 ve 0,4821); büyük nesnede ters: 0,5599 > 0,5540. RLE üzerinde çözmeden IoU 2,6 s, pycocotools 1,3 s: bizim kod saf Python'dur. Bu sayılar 300 görüntülük bir alt kümenin sayılarıdır, resmî val2017 sayıları değildir.
- **5. bölüm:** elle örnek: sınıf A PQ 0,4048, SQ 0,7083, RQ 0,5714; sınıf B 0,6889; ortalama PQ 0,5468, panopticapi aynı (0,5468, SQ 0,6986, RQ 0,7857). Ortalama SQ × ortalama RQ = 0,5489 ≠ 0,5468. Teklik: 20 000 rastgele ayrık deneme, IoU > 0,5 olan tahmin sayısı hiçbirinde 1'i aşmadı; IoU(*p*₁, *g*) + IoU(*p*₂, *g*) en çok 1,0000 (sıkılık). Örtüşen tahmin (*p*₂ = *p*₁) 2550 denemede iki tahmini birden eşleştirdi: teorem ayrıklık ister.
- **6. bölüm, sentetik (150 sahne):** PQ 0,7053 (SQ 0,8085, RQ 0,8563). Şeyler PQ 0,4607 (SQ 0,7187, RQ 0,6406); dokular PQ 0,8684 (RQ 1,0: üç doku sınıfı her sahnede bulundu, kayıp yalnız sınır kaymasından). Kişi: TP 191, FP 98, FN 123. 40 sahnede kendi PQ'muz panopticapi ile 0 farklı. Kural etkisi: azalan skor 0,4607; artan skor 0,4593; alana göre 0,4608; kalan eşiği yok 0,4302 (RQ 0,5985). Skor eşiği 0,3: 0,4697; 0,8: 0,1703.
- **6. bölüm, COCO (300 görüntü):** PQ 0,4643 (SQ 0,7530, RQ 0,5736, 79 sınıf); şeyler 0,4597 (78 sınıf; TP 1231, FP 679, FN 889); doku (tek "arka plan") 0,8164, SQ 0,8906, RQ 0,9167 (TP 275, FP 25, FN 25). panopticapi ile fark 0. Kural etkisi: azalan skor 0,4597; artan skor 0,4140; kalan eşiği yok 0,4119; skor eşiği 0,3, 0,5, 0,7: 0,4402, 0,4597, 0,4748. Skor ≥ 0,5 örnek maskeli 283 görüntünün 253'ünde örtüşen piksel var (birleşimin %19,87'si).
- **7. bölüm:** vtest.avi'nin ilk 40 karesi, kare başına ortalama 4,85 kişi maskesi (skor ≥ 0,7). *t* + 1 karesindeki 191 maskeden 124'ü (%64,9) *t* karesinde IoU > 0,5 ile eşleşti; ortalama IoU 0,698; 5 maskenin birden çok adayı var; 67 maske yeni göründü. Gerçek kimlik etiketi olmadığı için eşleşmenin doğruluğu ölçülmedi; yalnız IoU eşiğiyle bulunabilen kesir verilmiştir.

![RoIAlign, nicemli RoI ve RoIPool ile elde edilen 28x28 maskeler ve ortalama IoU](gorsel/k2-sek-03.png)

*Şekil 3. Aynı gerçek COCO maskesinden (soldan ilk panel) adım 16 özellik haritasından üç yöntemle çıkarılan 28×28 maskeler (RoIAlign, nicemli RoI + çift doğrusal, RoIPool). RoIPool'un blok yapısı ve sağ-alt kayması görülür. Sağ: 600 gerçek maskede yapıştırılmış maskenin ortalama IoU'su, adım 16 ve 32. Adım büyüdükçe hepsi düşer; sıralama değişmez.*

![Sentetik sahne: gerçek panoptik, anlamsal tahmin, örnek tahminleri ve birleştirilmiş panoptik](gorsel/k2-sek-04.png)

*Şekil 4. Bir sentetik sahne (renkler: mavi gökyüzü, yeşil çim, gri yol; turuncu kişi, lacivert araba). Soldan: gerçek panoptik; anlamsal tahmin (yanlış gri ve mavi dikdörtgenler); örnek tahminleri (örtüşür, kayık, yinelenen ve yalancı olanlar); birleştirilmiş panoptik. Aynı sınıftan örtüşen tahminler aynı renkte görünür, ama her biri ayrı segment kimliği taşır: yüksek skorlu olan önce boyanır, düşük skorlunun kalan kısmı eşiğin altındaysa atılır.*

![COCO görüntüsünde Mask R-CNN örnek maskeleri, birleştirilmiş panoptik ve gerçek panoptik](gorsel/k2-sek-05.png)

*Şekil 5. COCO val2017, görüntü 139. Sol: Mask R-CNN örnek maskeleri (skor ≥ 0,5). Orta: birleştirilmiş panoptik; koyu gri: arka plan dokusu, diğer renkler şey segmentleri. Sağ: örnek maskelerinden türetilen gerçek panoptik (kalabalık bölge olsaydı siyah, void). Her renk bir segmenttir; aynı sınıfın iki örneği ayrı renktedir. Tahmindeki ama gerçekte olmayan segment FP, gerçekteki ama tahminde olmayan segment FN olur.*

### Sık yapılan hatalar

**Hata 1: Kutu AP'sini maske AP'si diye raporlamak.** Belirti: sayı beklenenden yüksek. Neden: kutu IoU'su aynı tespitte genelde maske IoU'sundan büyüktür. Kodda aynı 300 görüntü ve aynı tespitler: kutu AP 0,4380, maske AP 0,3994; küçük nesnelerde 0,2888 ve 0,2262. Çözüm: `iouType="segm"` kullan ve tespitlere `segmentation` alanını koy; kendi değerlendiricinde IoU çekirdeğini değiştir (Bölüm 4).

**Hata 2: RLE'yi satır öncelikli yazmak.** Belirti: maske tanınmaz, IoU çok düşük, ya da maske görüntüde devrik görünür. Neden: COCO RLE'si sütun öncelikli (Fortran) akıştır. Elle örnekteki 4×4 maskeyi satır öncelikli kodlarsak [1, 2, 2, 2, 5, 1, 2, 1] çıkar; pycocotools bunu çözünce maskenin devriğini verir ve maske ile devriğinin IoU'su 0,2'dir. Çözüm: `np.asfortranarray` ya da `ravel(order="F")`; karşılaştırma testini bir kez bayt bayt yap (kodda 300/300).

**Hata 3: Birleştirmede sırayı ve kalan eşiğini ihmal etmek.** Belirti: aynı nesne için iki segment, yalancı pozitifler, RQ düşük. Neden: örnek maskeleri örtüşür; kodda skor ≥ 0,5 örnek maskeleri olan 283 görüntünün 253'ünde en az bir piksel birden çok maskeye aittir; birleşim içinde çoklu kapsanan piksel oranı ortalama 0,1987. Sıra azalan skor, kalan eşiği 0,5 iken şeyler PQ 0,4597 (RQ 0,5692); artan skor ile 0,4140; kalan eşiği olmadan 0,4119 (RQ 0,5091). Çözüm: azalan skorla boya ve çok örtüşen yinelenenleri at.

**Hata 4: Maske başında nicemleme (RoIPool) kullanmak.** Belirti: sınırlar kaymış, AP75 düşük. Neden: koordinat yuvarlaması *s*/2'ye kadar kayma verir (Bölüm 3, adım 1-3). Kodda COCO gerçek maskeleriyle, adım 16: yapıştırılmış maske IoU'su RoIAlign 0,7265, nicemli RoI + çift doğrusal 0,6767, RoIPool 0,5170. Çözüm: RoIAlign. Not: RoIPool satırında max toplama da vardır; fark yalnız nicemleme değildir, ama makale Tablo 2c ile aynı sıralamayı verir.

**Hata 5: Ortalama SQ ile ortalama RQ'yu çarpıp PQ saymak.** Belirti: PQ ile SQ×RQ uyuşmaz. Neden: `PQ_c = SQ_c RQ_c` sınıf başına geçerlidir; ortalama çarpımı korumaz. Elle örnekte ortalama PQ 0,5468, ortalamaların çarpımı 0,5489. Çözüm: sınıf başına çarp, sonra ortala.

**Hata 6: PQ'yu farklı skor eşikleriyle karşılaştırmak.** Belirti: iki modelin PQ'su, kıyaslanabilir değil. Neden: AP'nin aksine PQ tek bir çalışma noktasında ölçülür. Aynı Mask R-CNN çıktısı, birleştirmede skor eşiği 0,3, 0,5, 0,7 iken şeyler PQ 0,4402, 0,4597, 0,4748; eşik tek başına modelin sıralamasını değiştirebilecek büyüklükte. Çözüm: eşiği doğrulama kümesinde seç, her modele ayrı ayrı, ve PQ'yu o eşikle raporla.

**Hata 7: Yapıştırma sözleşmelerini karıştırmak.** Belirti: kendi yapıştırman ile `paste_masks_in_image` sonuçları birkaç piksel kayıyor. Neden: torchvision genişletilmiş kutuyu tamsayıya yuvarlar ve kutuya +1 ekler; küçük kutularda bu göreli olarak büyüktür. Kodda ikili maske IoU'su büyük kutularda 0,99'a yakın, küçüklerde 0,90 civarı. Çözüm: eğitim ve değerlendirmede aynı yapıştırmayı kullan; ölçüt karşılaştırırken kütüphanenin kendi yapıştırmasıyla çalış.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Bir sınıfta TP çiftlerinin IoU'ları 0,8 ve 0,6; FP = 1, FN = 3. Sınıfın PQ'su nedir?

a) 0,70

b) 0,50

c) 0,35

d) 0,23

**Soru 2.** Genişliği 48 piksel olan bir nesnenin maskesi, adım 16 RoIPool nicemlemesiyle en kötü durumda 8 piksel kayıyor (bir boyut, kutuyu dolduran maske). IoU üst sınırı nedir?

a) 0,714

b) 0,833

c) 0,667

d) 0,500

**Soru 3.** Mask R-CNN, *m* = 28, pozitif RoI, gerçek sınıf *k*. Bir pikselde *a*ₖ = 0 ve hedef *y* = 1. ∂*L*ₘₐₛₖ/∂*a*ₖ bu piksel için nedir?

a) −0,5

b) −6,4×10⁻⁴

c) −0,018

d) 0

**Soru 4.** Eşleşme kuralı "IoU > 0,5" yerine "IoU ≥ 0,5" olsaydı, |*g*| = 10 ve *g* içinde kalan, ayrık, 5'er piksellik *p*₁, *p*₂ için ne olurdu?

a) Hiçbiri eşleşmezdi; iki FP ve bir FN

b) Yalnız *p*₁ eşleşirdi (ilk gelen)

c) *g*, *p*₁ ve *p*₂'nin birleşimiyle eşleşirdi

d) İkisi de *g* ile eşleşirdi: eşleşmenin tekliği bozulurdu

**Soru 5.** Birleştirme: A skoru 0,9 (100 piksel), B skoru 0,8 (100 piksel), 70 piksel ortak; sıra azalan skor, *τ*ᵨ = 0,5. Sonuç nedir?

a) A 100 piksel, B 30 piksellik segment olarak kalır

b) A 30 piksel, B 100 piksel

c) A 100 piksel; B atılır; B'nin 30 özgün pikseli doku haritasına bırakılır

d) İkisi de 100 piksel olarak korunur

### Kendin yap

1. **RLE ve IoU.** 3×4 maske *A* (satırlar): (1, 1, 0, 0), (0, 1, 1, 0), (0, 0, 1, 1). *B*: sütun 1 ve 2'nin üç satırı da 1, kalanı 0. Sütun öncelikli RLE'lerini, alanları, kesişimi ve IoU'yu bul. Bu IoU panoptik eşleşmede (IoU > 0,5) ne sonuç verir? **Cevap:**  *A* akışı sütun sütun: (1, 0, 0), (1, 1, 0), (0, 1, 1), (0, 0, 1): 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1. Akış 1 ile başladığından *c*₀ = 0: *A* = [0, 1, 2, 2, 2, 2, 2, 1] (toplam 12), alan 1 + 2 + 2 + 1 = 6. *B*: 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0: *B* = [3, 6, 3], alan 6. Bir aralıkları *A*: [0, 1), [3, 5), [7, 9), [11, 12); *B*: [3, 9). Kesişim [3, 5) ve [7, 9): 2 + 2 = 4. IoU = 4/(6 + 6 − 4) = 0,5. Kesin büyük değil: eşleşmez (Şekil 2'deki *g*₂-*p*₂ durumu).
2. **Maske kaybı.** *K* = 3, *m* = 2, gerçek sınıf 2. Sınıf 2'nin logitleri (0; 2; − 2; 0), hedef (1; 1; 0; 0). *L*ₘₐₛₖ ve sınıf 2 kanalının gradyanı nedir? Sınıf 0 ve 1 kanallarının gradyanı kaçtır? **Cevap:**  *σ* = (0,5; 0,8808; 0,1192; 0,5). Kayıplar: *y* = 1 için −ln 0,5 = 0,6931 ve −ln 0,8808 = 0,1269; *y* = 0 için −ln(1 − 0,1192) = 0,1269 ve −ln 0,5 = 0,6931. Ortalama (2·0,6931 + 2·0,1269)/4 = 0,4100. Gradyan (*σ* − *y*)/4 = (−0,1250; −0,0298; 0,0298; 0,1250). Sınıf 0 ve 1 kanallarında gradyan sıfırdır; bu kanallar bu RoI için kayba girmez.
3. **PQ ayrıştırması.** Bir sınıfta üç eşleşme (IoU 0,9, 0,8, 0,7), FP = 2, FN = 1. PQ, SQ, RQ'yu hesapla. RQ'nun *F*₁ olduğunu aynı sayılarla göster. **Cevap:**  IoU toplamı 2,4. Payda 3 + 0,5·2 + 0,5·1 = 4,5. PQ = 2,4/4,5 = 0,5333. SQ = 2,4/3 = 0,8. RQ = 3/4,5 = 0,6667. Çarpım 0,8·0,6667 = 0,5333. *F*₁ = 2·3/(2·3 + 2 + 1) = 6/9 = 0,6667: aynı. Eşleşme kalitesi 0,8, tanıma kalitesi 0,67: kayıp daha çok tanımadan (FP ve FN) geliyor, sınırdan değil.

## Konu 3: Mask2Former: maske sınıflandırma ile bölütleme

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 0018, 0019).** 3 sorgu ve 2 gerçek nesne var. Macar eşleme hangi sorguları eşler, eşleşmeyen sorguya ne olur?

**Soru 2 (Ders 0019).** çok ölçekli deforme dikkat, tam dikkatten maliyet açısından nerede ayrılır?

**Soru 3 (Ders 0025).** bir sınıfta TP çiftlerinin IoU'ları 0,8 ve 0,6, FP = 1, FN = 1. PQ, SQ ve RQ nedir?

### Neden gerekli

Ders 0024'te anlamsal bölütleme, Ders 0025'te örnek ve panoptik bölütleme ayrı mimarilerle çözüldü: FCN ve U-Net her piksele bir sınıf verir; Mask R-CNN kutu önerisi üzerinden maske üretir; panoptik çıktı ikisini sonradan birleştirir. Üç görev, üç ağ, üç kayıp, üç eğitim. Mask2Former (Cheng ve ark., 2112.01527) tek bir mimari, tek bir küme kaybı ve tek bir eğitim düzeniyle üçünü de çözer; çıktı biçimi yalnız çıkarım kuralıyla seçilir.

Fikir, DETR'in (Ders 0019) bölütlemeye uygulanmasıdır: ağ *N* *segment* tahmin eder; her segmentin bir sınıf dağılımı ve bir ikili maskesi vardır. Buna **maske sınıflandırma** (mask classification) denir. Segmentin ne olduğu (nesne mi, doku mu) ağın yapısında değil, etikette ve çıkarım kuralında yaşar. Makalenin ortaya koyduğu sorun ise şudur: bu tür "evrensel" mimariler zayıf kalıyordu (örnek bölütlemede özel mimarilerden 9 AP'den fazla geride), 300 epoch eğitim istiyordu ve bir görüntü bile 32 GB belleğe zor sığıyordu. Mask2Former üç değişiklikle bunları çözer:

- **Maskeli dikkat.** Çapraz dikkat, sorgunun önceki katmanda tahmin ettiği maskenin ön planıyla sınırlanır. Yerel özellik yeter; bağlam öz dikkatle toplanır. Makale Tablo 4a (R50): maskeli dikkat çıkarılınca AP 43,7 → 37,8, PQ 51,9 → 47,1.
- **Ölçeklerin sırayla kullanımı.** Piksel çözücünün 1/32, 1/16 ve 1/8 özellikleri çözücü katmanlarına sırayla verilir; yüksek çözünürlük küçük nesneye yardım eder, maliyet artmaz.
- **Nokta örneklemeli kayıp.** Maske kaybı tüm piksellerde değil, *S* = 12544 (112×112) noktada hesaplanır; makaleye göre eğitim belleği görüntü başına 18 GB'tan 6 GB'a iner.

Sonuç (makale Ek, Tablo I; COCO val2017, panoptik): Swin-T ile 50 epoch'ta PQ 53,2, 47M parametre, 232 GFLOP. Aynı gövdeyle MaskFormer 300 epoch'ta 47,7. Bu ders bu yapıyı parça parça kurar ve önceden eğitilmiş Swin-T modelini (47,4M parametre) COCO val2017'nin ilk 300 görüntüsünde Ders 0025'in PQ koduyla ölçer.

Her sayı kodla doğrulanır: maskenin nokta çarpımı olması (fark 0), kendi dikkat maskemizin modelinkiyle özdeşliği, kendi eşleme maliyetimizin HF eşleştiricisiyle aynı atamayı vermesi, belirsizlik tabanlı noktaların HF ile aynı olması, kendi panoptik kuralımızın HF işlemcisine karşı sonucu ve maskeli dikkati çıkarımda kapatınca PQ'nun çökmesi.

### Sezgi

**Piksel başına sınıflandırma** her piksele *C* sınıf üzerinde bir dağılım verir: çıktı *C*×*H*×*W*. Aynı sınıftan iki insan aynı kanalda birleşir; "kaç insan var" sorusunun cevabı çıktıda yoktur. **Maske sınıflandırma** ise *N* segment verir: her biri bir ikili maske ve *C* + 1 sınıf (fazladan "nesne yok") üzerinde bir dağılım. İki insan iki ayrı sorguda yaşar. Anlamsal bölütleme bu çıktıdan sınıf başına toplayarak, örnek bölütleme sorguları tek tek alarak, panoptik bölütleme sorguları piksel başına yarıştırarak elde edilir.

![Mask2Former akışı: gövde, piksel çözücü, maskeli dikkatli çözücü, sınıf ve maske çıkışı, maske geri beslemesi](gorsel/k3-sek-01.png)

*Şekil 1. Mask2Former, MaskFormer'ın üç parçalı meta mimarisini (gövde, piksel çözücü, dönüştürücü çözücü) korur; yeni olan dönüştürücü çözücüdür. Makale Şekil 2. Çözücü her katmanda önce maskeli dikkati uygular, sonra öz dikkati, sonra FFN'yi (sıra, standart çözücünün tersidir). Her katmanın çıkışından bir maske tahmin edilir; bu maske hem kayba (yardımcı kayıp) hem sonraki katmanın dikkat maskesine girer.*

Maskeli dikkat için sezgi: standart çapraz dikkatte bir sorgu bütün görüntüye bakar. Arka plandaki her anahtara düşen ağırlık küçüktür ama anahtar sayısı çok olduğundan toplam kütle büyür; sorgunun gördüğü özellik ön plan ile arka planın karışımı olur. Maskeli dikkatte sorgu yalnız kendi tahmin ettiği ön plana bakar, arka plana tam sıfır ağırlık verir. Böylece sorgu özelliği "bu nesnenin" özelliği olur ve sonraki maske tahmini ona göre inceltilir. Yani maske ile özellik birbirini katman katman düzeltir.

![Tam çapraz dikkat ile maskeli dikkat ağırlıkları, elle örnekteki sorgu 0](gorsel/k3-sek-02.png)

*Şekil 2. Elle örnek Bölüm "Elle örnek", Örnek 1. Soldaki tam çapraz dikkatte 0,156 kütle arka plan anahtarlarına gider. Sağda maske arka planı −∞ yapar; softmax kalan üç anahtar üzerinde yeniden normalleşir (0,576; 0,212; 0,212).*

Üçüncü parça çözünürlüktür. Gövde 1/4 ile 1/32 arasında özellik verir; piksel çözücü bunları işler ve ayrıca 1/4 çözünürlükte bir *piksel gömmesi* üretir. Maske bu gömmeden çıkar (yüksek çözünürlük, ucuz: tek nokta çarpımı). Çözücünün dikkati ise 1/32, 1/16, 1/8 özelliklerini sırayla kullanır: 1. katman en kaba, 2. orta, 3. en ince ölçeğe bakar; bu 3'lü blok *R* = 3 kez tekrarlanır (toplam 9 katman).

![Dokuz çözücü katmanında ölçeklerin sırayla kullanımı](gorsel/k3-sek-03.png)

*Şekil 3. Ölçeklerin sırayla kullanımı (makale §3.2.2). *R* = 3 tekrar, 3*R* = 9 katman. Yüksek çözünürlük (15200 anahtar) her katmanda değil, her üçüncü katmanda kullanılır; makale Tablo 4d: tek ölçek 1/8 ile 239 GFLOP, sırayla kullanım ile 226 GFLOP, PQ 51,8 ve 51,9.*

### Matematik: adım adım

**Gösterim.** Görüntü *H*×*W*; piksel sayısı *P* = *HW* (maske çözünürlüğünde *P* = *H*₄*W*₄, *H*₄ = *H*/4). Sınıf sayısı *C* (COCO panoptik: 133, ilk 80 şey, kalan 53 doku), sorgu sayısı *N* (100), gerçek segment sayısı *G*. Gömme boyutu *d* (256). Sorgu *i*'nin sınıf dağılımı `p_i ∈ Δ^(C+1)` (son bileşen "nesne yok"), maske logiti *z*ᵢ ∈ ℝᴾ, maske olasılığı *m*ᵢ = *σ*(*z*ᵢ). Çözücü katman indisi *l* = 1, …, 9; *X*ₗ ∈ ℝᴺˣᵈ sorgu özellikleri. Anahtar-değer matrisleri `K_l, V_l ∈ ℝ^(H_lW_l×d)`. Sigmoid *σ*, doğal logaritma ln. Aşama 3 gösterimi geçerlidir; katman sayısı için *M* yerine makalenin *l* indisi, tekrar sayısı için *R* (makalede *L*) kullanılır, çünkü bu derste *L* kayıptır.

#### 1. Maske sınıflandırma: çıktı ve nokta çarpımı

Kaynak: Mask2Former §3.1 (meta mimari); gömme ayrıntısı MaskFormer'dan gelir ve kodla doğrulanır.

![Türetme kartı: 1. Maske sınıflandırma: çıktı ve nokta çarpımı](gorsel/k3-tur-01.png)

*Türetme kartı: Maske sınıflandırma: çıktı ve nokta çarpımı (adımlar numaralı).*

#### 2. Maskeli dikkat

Kaynak: Mask2Former §3.2.1, Eş. (1)-(3), §3.2.2, §3.2.3 ve Ek C.2.

![Türetme kartı: 2. Maskeli dikkat](gorsel/k3-tur-02.png)

*Türetme kartı: Maskeli dikkat (adımlar numaralı).*

#### 3. Eşleme maliyeti ve kayıp

Kaynak: Mask2Former §4.1 "Loss weights" (ağırlıklar), §3.3 (matching için tek nokta kümesi); Macar algoritması Ders 0018, küme kaybı Ders 0019.

![Türetme kartı: 3. Eşleme maliyeti ve kayıp](gorsel/k3-tur-03.png)

*Türetme kartı: Eşleme maliyeti ve kayıp (adımlar numaralı).*

#### 4. Nokta örnekleme

Kaynak: Mask2Former §3.3; PointRend'den uyarlama.

![Türetme kartı: 4. Nokta örnekleme](gorsel/k3-tur-04.png)

*Türetme kartı: Nokta örnekleme (adımlar numaralı).*

#### 5. Üç görev için çıkarım kuralları

Kaynak: Mask2Former §4.1 "Post-processing": panoptik ve anlamsal için MaskFormer ile aynı kural; örnek için ek güven skoru: sınıf güveni × maske güveni (maskenin ön plan piksellerindeki ortalama olasılık). Bu bölümün kodu resmî uygulamadaki adımları ve HF işlemcisini izler; HF'ye karşı sonuç Bölüm "Kod"da.

![Türetme kartı: 5. Üç görev için çıkarım kuralları](gorsel/k3-tur-05.png)

*Türetme kartı: Üç görev için çıkarım kuralları (adımlar numaralı).*

#### 6. Videoya uzanım (önizleme)

![Türetme kartı: 6. Videoya uzanım (önizleme)](gorsel/k3-tur-06.png)

*Türetme kartı: Videoya uzanım (önizleme) (adımlar numaralı).*

#### 7. Hız–doğruluk konumu ve gerçek zamanlı sınır

![Türetme kartı: 7. Hız–doğruluk konumu ve gerçek zamanlı sınır](gorsel/k3-tur-07.png)

*Türetme kartı: Hız–doğruluk konumu ve gerçek zamanlı sınır (adımlar numaralı).*

### Elle örnek

Her sayı kâğıtta bulunur; kod aynı sayıları üretir (Bölüm 2, 3, 4 ve 5 çıktıları).

**Örnek 1: maskeli dikkat.** *N* = 2 sorgu, *d* = 2, 6 anahtar (2×3 ızgara, konum 0…5). *Q* = *I*₂ (sorgu 0 = (1, 0), sorgu 1 = (0, 1)); *K* satırları (2, 0), (1, 1), (0, 2), (1, 0), (0, 1), (−1, 1); *V* satırları (*j*, 1), *j* = 0, …, 5. Ölçeksiz Eş. (2) (makaledeki yazım). Ön plan: sorgu 0 için {0, 1, 3}, sorgu 1 için {1, 2, 3}.

![Türetme kartı: ](gorsel/k3-tur-08.png)

*Türetme kartı:  (adımlar numaralı).*

**Örnek 2: eşleme maliyeti.** *N* = 3 sorgu, *G* = 2 gerçek segment, *P* = 4 nokta, *C* = 2 sınıf (üçüncü bileşen "nesne yok"). Maske logitleri: *z*₀ = (3, 2, −2, −3), *z*₁ = (−3, −2, 2, 3), *z*₂ = (0, 0, 0, 0). Gerçek: *g*₀ = (1, 1, 0, 0) sınıf 0; *g*₁ = (0, 0, 1, 1) sınıf 1. Sınıf olasılıkları: *p*₀ = (0,8; 0,1; 0,1), *p*₁ = (0,1; 0,7; 0,2), *p*₂ = (0,3; 0,3; 0,4). Ağırlıklar 2; 5; 5.

![Türetme kartı: ](gorsel/k3-tur-09.png)

*Türetme kartı:  (adımlar numaralı).*

**Örnek 3: çıkarım kuralları.** *P* = 6 piksel (tek satır), sınıflar: kişi (0), çim (1), nesne yok. *τ* = 0,8, *τ*ₒ = 0,8. Altı sorgunun sınıf olasılıkları ve *m*ᵢ (sigmoid):

```
sorgu  p(kişi) p(çim) p(yok)  m_i (piksel 0..5)
q0     0,90    0,05    0,05    0,9  0,9  0,3  0,1  0,1  0,1
q1     0,85    0,05    0,10    0,1  0,1  0,1  0,2  0,9  0,9
q2     0,05    0,82    0,13    0,2  0,2  0,9  0,9  0,3  0,2
q3     0,81    0,09    0,10    0,85 0,85 0,2  0,1  0,1  0,1   (q0'ın yinelemesi)
q4     0,04    0,04    0,92    0,5  0,5  0,5  0,5  0,5  0,5
q5     0,60    0,30    0,10    0,1  0,1  0,1  0,1  0,6  0,6
```

![Türetme kartı: ](gorsel/k3-tur-10.png)

*Türetme kartı:  (adımlar numaralı).*

**Örnek 4: belirsizlik tabanlı nokta seçimi.** Altı noktada logitler *z* = (−4; − 0,2; 0,1; 3; − 1,5; 0,3). Belirsizlik −|*z*| = (−4; − 0,2; − 0,1; − 3; − 1,5; − 0,3). En belirsiz 2 nokta: en büyük −|*z*|, yani indisler 2 (−0,1) ve 1 (−0,2). Bunlar karar sınırına en yakın noktalardır. Gerçekte *S* noktanın 0,75'i bu kuralla, kalanı düzgün rastgele seçilir.

### Kod: sıfırdan ve doğrulama

Dosya: `asama-5/kod/0026_mask2former.py`. GPU için zorunlu sarmalayıcıyla çalıştır: `asama-5/.venv-gpu/Scripts/python.exe araclar/gpu_calistir.py asama-5/.venv-gpu/Scripts/python.exe -X utf8 asama-5/kod/0026_mask2former.py > asama-5/kod/cikti/0026_cikti.txt`. Süre yaklaşık iki buçuk dakika (kilit beklemesi hariç); tepe GPU belleği 3{,}35 GB.

**Bu makinede çalıştırılanlar ve eşdeğerler.** Model `facebook/mask2former-swin-tiny-coco-panoptic` (HF `transformers` 5.24.1) bu çalışmada indirildi; yükleme sırasında 2 parametre (gövdenin son `layernorm` ağırlığı ve sapması) "MISSING" uyarısı verdi: Mask2Former gövdenin son katman normunu kullanmaz, her aşamanın çıktısına kendi normunu uygular; çıktıya etkisi yoktur. Ders 0025'in `pq_istat` ve `pq_ozet` işlevleri içe aktarıldı (yeniden yazılmadı). GT, Ders 0025'tekiyle aynıdır: COCO val2017 ilk 300 görüntüsünün örnek maskeleri (alan azalan boyanır), kalabalık bölge void, kalan tek "arka plan" dokusu. Bu yüzden modelin 53 doku sınıfı ve doku segmentleri tek arka plana indirgenir ve PQ yalnız şeyler ile bir doku üzerinden okunur; makalenin 133 sınıflı PQ'su ile doğrudan karşılaştırılamaz (aynı kural Mask R-CNN için de uygulandı: Ders 0025). `panopticapi` bu derste çağrılmadı; PQ çekirdeği Ders 0025'te panopticapi ile 0 farkla doğrulanmıştı.

**Ana işlevler.**

- `maskeli_dikkat`, `dikkat_maskesi`: Bölüm 2, adım 2 ve 7; gerçek modelin dikkat maskesiyle özdeş.
- `cift_bce`, `cift_dice`, `esleme_maliyeti`: Bölüm 3; maliyet matrisi iki matris çarpımıyla.
- `nokta_ornekle`, `belirsizlik_noktalari`: Bölüm 4.
- `anlamsal_kural`, `panoptik_kural`, `ornek_kural`: Bölüm 5. `pan_025`: panoptik çıktıyı Ders 0025'in PQ biçimine çevirir.

**Maskeli dikkat**

```
def maskeli_dikkat(Q, K, V, ileri, olcek=None, duzelt=True):
    """Eş. (2)-(3). Q (N,C); K, V (L,C); ileri (N,L) bool: True = anahtar sorguya görünür (ön plan).
    Dönen: (çıktı (N,C), dikkat ağırlıkları (N,L)). Artık yol (+X) çağıranda eklenir.
    duzelt: tamamı maskeli satır (ön plan boş) için maske kaldırılır (resmî uygulama)."""
    C = Q.shape[-1]
    olcek = C ** -0.5 if olcek is None else olcek
    if duzelt:
        ileri = ileri | (~ileri.any(-1, keepdim=True))
    M = torch.where(ileri, 0.0, float("-inf")).to(Q.dtype)
    w = torch.softmax(M + olcek * Q @ K.T, dim=-1)
    return w @ V, w

def dikkat_maskesi(mask_logit, boy):
    """Önceki katmanın maske logitinden (N,h,w) bir sonraki katmanın anahtar çözünürlüğü için (N,Hl*Wl) ön plan maskesi:
    boyuta çift doğrusal yeniden örnekle, sigmoid, 0,5 ile eşikle."""
    m = F.interpolate(mask_logit[None].float(), size=boy, mode="bilinear", align_corners=False)[0]
    return (m.sigmoid().flatten(1) >= 0.5)
```

**Maske eşleme maliyeti**

```
def cift_bce(x, y):
    """x (N,P) logit, y (M,P) hedef [0,1]. Çıktı (N,M): P noktada ortalama ikili çapraz entropi (matris çarpımıyla)."""
    P = x.shape[1]
    poz, neg = F.softplus(-x), F.softplus(x)        # BCE(x,1), BCE(x,0)
    return (poz @ y.T + neg @ (1 - y).T) / P

def cift_dice(x, y):
    """x (N,P) logit, y (M,P). Dice maliyeti 1 - (2 sum(p g) + 1) / (sum p + sum g + 1), çıktı (N,M)."""
    p = x.sigmoid()
    return 1 - (2 * p @ y.T + 1) / (p.sum(1)[:, None] + y.sum(1)[None, :] + 1)

def esleme_maliyeti(sinif_logit, mask_logit, gt_sinif, gt_mask, nokta_xy, w=(2.0, 5.0, 5.0)):
    """sinif_logit (N,K+1); mask_logit (N,H,W); gt_sinif (M,) ; gt_mask (M,H,W) [0,1]; nokta_xy (1,K,2).
    Maliyet = w_cls * (-p[sınıf]) + w_ce * BCE + w_dice * Dice. Aynı K nokta tüm tahmin ve GT maskeleri için (makale §3.3)."""
    p = sinif_logit.softmax(-1)
    c_sinif = -p[:, gt_sinif]
    xp = nokta_ornekle(mask_logit, nokta_xy.expand(mask_logit.shape[0], -1, -1))
    yp = nokta_ornekle(gt_mask, nokta_xy.expand(gt_mask.shape[0], -1, -1))
    return w[0] * c_sinif + w[1] * cift_bce(xp, yp) + w[2] * cift_dice(xp, yp)
```

**Belirsizlik tabanlı noktalar**

```
def belirsizlik_noktalari(logit, K, oversample=3.0, onem=0.75):
    """logit (R,H,W). K*oversample rastgele nokta; belirsizlik = -|logit|; en belirsiz onem*K tanesi + (1-onem)*K rastgele."""
    R = logit.shape[0]
    n_ust = int(K * oversample)
    xy = torch.rand(R, n_ust, 2, device=logit.device)
    belirsiz = -nokta_ornekle(logit, xy).abs()
    k_onem = int(onem * K)
    idx = belirsiz.topk(k_onem, dim=1)[1]
    sec = torch.gather(xy, 1, idx[:, :, None].expand(-1, -1, 2))
    if K - k_onem > 0:
        sec = torch.cat([sec, torch.rand(R, K - k_onem, 2, device=logit.device)], 1)
    return sec
```

**Çıkarım kuralları**

```
def anlamsal_kural(sinif_logit, mask_logit):
    """Anlamsal: s(c,p) = sum_q p_q(c) sigma(m_q(p)); sınıf = argmax_c. Dönen (K,H,W) skor."""
    return torch.einsum("qc,qhw->chw", sinif_logit.softmax(-1)[:, :-1], mask_logit.sigmoid())

def panoptik_kural(sinif_logit, mask_logit, nthing=NTHING, esik=0.8, ortusme=0.8):
    """Panoptik (MaskFormer/Mask2Former sonrası işleme, resmî uygulamadaki gibi).
    1) skor = max_c p_q(c), etiket = argmax; 'nesne yok' ya da skor <= esik olan sorgular atılır.
    2) Her piksel, skorla ağırlıklı maskenin en büyük olduğu sorguya verilir: argmax_q s_q sigma(m_q(p)).
    3) Sorgunun payına düşen alan / özgün alan (sigma >= 0,5) < ortusme ise sorgu atılır.
    4) Aynı doku sınıfının sorguları tek segmentte birleşir. Dönen: seg (H,W) int32 (0 = boş), liste (id, sınıf, şey?, skor)."""
    p = sinif_logit.softmax(-1)
    skor, et = p.max(-1)
    tut = (et != sinif_logit.shape[-1] - 1) & (skor > esik)
    H, W = mask_logit.shape[-2:]
    seg = torch.zeros((H, W), dtype=torch.int32, device=mask_logit.device)
    bilgi = []
    if int(tut.sum()) == 0:
        return seg, bilgi
    m = mask_logit[tut].sigmoid()
    s, e = skor[tut], et[tut]
    atama = (s[:, None, None] * m).argmax(0)
    sid, doku_bellek = 0, {}
    for k in range(m.shape[0]):
        alan = int((atama == k).sum())
        ozgun = int((m[k] >= 0.5).sum())
        if alan == 0 or ozgun == 0 or alan / ozgun < ortusme:
            continue
        sinif = int(e[k])
        sey = sinif < nthing
        if not sey and sinif in doku_bellek:
            seg[atama == k] = doku_bellek[sinif]
            continue
        sid += 1
        seg[atama == k] = sid
        bilgi.append((sid, sinif, sey, float(s[k])))
        if not sey:
            doku_bellek[sinif] = sid
    return seg, bilgi

def ornek_kural(sinif_logit, mask_logit, nthing=NTHING, ust=100):
    """Örnek: skor = p_q(c) * (mask>0 piksellerinde ortalama sigma); (sorgu, sınıf) çiftleri arasından en iyi 'ust' (yalnız şeyler)."""
    sk = sinif_logit.softmax(-1)[:, :nthing]
    v, idx = sk.flatten().topk(min(ust, sk.numel()))
    q, c = idx // nthing, idx % nthing
    ml = mask_logit[q]
    ikili = ml > 0
    mskor = (ml.sigmoid() * ikili).sum((1, 2)) / (ikili.sum((1, 2)) + 1e-6)
    return v * mskor, c, ikili
```

**Gerçek çıktı** (`asama-5/kod/cikti/0026_cikti.txt`, olduğu gibi; uzun parçalar özetlenmeden aynen alınmıştır)

```
görüntü 300, açıklama 2168, kalabalık 23
model sınıfı 133 (ilk 80 şey, 53 doku); ilk 80 ad COCO örnek sınıflarıyla eşleşti: 80/80

=== 1. Model: parametre dağılımı ve maske = sorgu gömmesi · piksel gömmesi ===
parametre: gövde (Swin-T) 27,522,234; piksel çözücü 5,421,504; dönüştürücü çözücü 14,458,624; sınıf başlığı 34,438; toplam 47,436,800
toplamın payı: gövde 0.580, piksel çözücü 0.114, dönüştürücü çözücü 0.305
sorgu sayısı 100, gizli boyut 256, dönüştürücü katmanı 9 (+ ilk tahmin), kafa 8
görüntü 139: girdi 800x1216 (dolgulu), piksel gömmesi (256, 200, 304), sorgu gömmesi (100, 256)
maske logiti = einsum(sorgu gömmesi, piksel gömmesi): modelin masks_queries_logits'i ile en büyük fark 0.00e+00
maske tahmincisi 10 kez çağrıldı (M0 + 9 katman); sonuncu = nihai maske: fark 0.00e+00
```

```
=== 2. Maskeli dikkat: elle örnek, gerçek modelle doğrulama, katman istatistikleri ===
Q = [[1.0, 0.0], [0.0, 1.0]]  K^T satırları: [[2.0, 1.0, 0.0, 1.0, 0.0, -1.0], [0.0, 1.0, 2.0, 0.0, 1.0, 1.0]]  V ilk sütun = konum 0..5, ikinci sütun = 1
QK^T (ölçeksiz):
tensor([[ 2.,  1.,  0.,  1.,  0., -1.],
        [ 0.,  1.,  2.,  0.,  1.,  1.]])
tam çapraz dikkat ağırlıkları:
[[0.4863 0.1789 0.0658 0.1789 0.0658 0.0242]
 [0.057  0.1549 0.4212 0.057  0.1549 0.1549]]
tam dikkatin ön plana verdiği ağırlık toplamı: [0.8442, 0.6331]
maskeli ağırlıklar (Eş. 2, ölçeksiz):
[[0.5761 0.2119 0.     0.2119 0.     0.    ]
 [0.     0.2447 0.6652 0.09   0.     0.    ]]
maskeli çıktı (ağırlık x V):
[[0.8478 1.    ]
 [1.8453 1.    ]]
yalnız ön plan alt kümesinde softmax ile fark: 1.49e-08
1/sqrt(C) ölçekli (gerçek uygulama) ağırlıklar, sorgu 0: [0.5034999847412109, 0.2483000010251999, 0.0, 0.2483000010251999, 0.0, 0.0]
boş ön plan, düzeltmesiz çıktı: [nan, nan, nan, nan]  (NaN: tüm satır -inf)
boş ön plan, düzeltmeli: ağırlıklar tam çapraz dikkate döner, fark 0.00e+00
video: 3 kare x 2x2 konum = 12 anahtar; aynı işlev çalışır, çıktı (2, 2)
```

```
ölçek düzeyleri (girdi 800x1216): 1/32: 25x38 = 950 anahtar, 1/16: 50x76 = 3800 anahtar, 1/8: 100x152 = 15200 anahtar
dikkat maskesi kurulumu: 9 katman x 100 sorgu, 5985000 elemanın 5985000 tanesi modelin maskesiyle aynı (1.000000)

katman başına (ilk 24 görüntü, 100 sorgu): M_s sonraki katmanın anahtar çözünürlüğünde
  s  anahtar düzeyi  ön plan oranı  boş sorgu oranı  IoU(M_s, nihai maske) [güvenli sorgular]
  0           1/32         0.0349            0.5500  0.5161
  1           1/16         0.0506            0.2483  0.8501
  2            1/8         0.0522            0.2183  0.9265
  3           1/32         0.0517            0.3258  0.9570
  4           1/16         0.0525            0.2367  0.9593
  5            1/8         0.0513            0.2162  0.9675
  6           1/32         0.0504            0.3183  0.9803
  7           1/16         0.0506            0.2321  0.9812
  8            1/8         0.0505            0.2112  0.9861
  9              -              -                 -  1.0000
```

```
=== 3. Maske eşleme maliyeti: elle örnek ve HF eşleştiricisiyle doğrulama ===
sigma(logit):
[[0.9526 0.8808 0.1192 0.0474]
 [0.0474 0.1192 0.8808 0.9526]
 [0.5    0.5    0.5    0.5   ]]
sınıf maliyeti -p[sınıf]:
[[-0.8 -0.1]
 [-0.1 -0.7]
 [-0.3 -0.3]]
BCE maliyeti (4 noktada ortalama):
[[0.0878 2.5878]
 [2.5878 0.0878]
 [0.6931 0.6931]]
Dice maliyeti:
[[0.0667 0.7333]
 [0.7333 0.0667]
 [0.4    0.4   ]]
toplam maliyet 2*sınıf + 5*BCE + 5*Dice:
[[-0.828  16.4055]
 [16.4055 -0.628 ]
 [ 4.8657  4.8657]]
Macar eşleme: sorgu [0, 1] -> gerçek [0, 1]; toplam maliyet -1.4559; eşleşmeyen sorgu: [2]
döngüyle hesap ile matris biçimi farkı: 1.79e-07
HF pair_wise_sigmoid_cross_entropy_loss ile fark 1.49e-08; pair_wise_dice_loss ile fark 0.00e+00
sorguları [2, 0, 1] sırasıyla karıştır: eşleşen sorgular (eski numara) [0, 1] -> gerçek [0, 1]
eşleşen çiftlerde BCE [0.08775769174098969, 0.08775769174098969], Dice [0.06665152311325073, 0.06665152311325073]; sınıf kaybı (nesne yok ağırlığı 0,1) 0.3197
toplam kayıp 2*L_cls + 5*L_ce + 5*L_dice = 1.4115

gerçek model çıktısı, 40 görüntü, GT şey maskesi toplam 271:
  kendi eşleştirmemiz ile HF Mask2FormerHungarianMatcher (aynı tohum, K=12544) aynı atama: 40/40 görüntü
  K=  196 nokta: tam piksel (66800 civarı) maliyetinin ataması ile aynı çift 201/271 (0.7417)
  K= 1024 nokta: tam piksel (66800 civarı) maliyetinin ataması ile aynı çift 227/271 (0.8376)
  K=12544 nokta: tam piksel (66800 civarı) maliyetinin ataması ile aynı çift 258/271 (0.9520)
```

```
=== 4. Nokta örnekleme: bellek ve kayıp tahmini ===
örnek görüntü: maske çözünürlüğü 200x334 = 66800 piksel; yalnız maske logit tensörleri: tam 254.8 MiB, K=12544 nokta 47.9 MiB (5.33 kat)
  (makale: nokta kaybı eğitim belleğini görüntü başına 18 GB'tan 6 GB'a indirir, yaklaşık 3 kat; burada yalnız logit tensörü sayılır)
belirsizlik tabanlı noktalar, HF ile aynı tohum: en büyük koordinat farkı 0.00e+00
elle örnek: logit [-4.0, -0.20000000298023224, 0.10000000149011612, 3.0, -1.5, 0.30000001192092896], belirsizlik -|z| [-4.0, -0.20000000298023224, -0.10000000149011612, -3.0, -1.5, -0.30000001192092896]; en belirsiz 2 nokta indisi [1, 2]
nokta_ornekle ile HF sample_point farkı 0.00e+00
60 görüntüde eşleşen 414 (tahmin, GT) çifti; tam ızgara kaybına göre tahmin hatası (işaretli ortalama ± mutlak ortalama):
  K      tür          BCE ort. sapma  BCE |hata|  Dice ort. sapma  Dice |hata|  yanlış piksel payı / tam oran
  12544  rastgele            +0.0005      0.0017          +0.0045       0.0404        1.00
  12544  belirsizlik         +0.0452      0.0462          +0.0154       0.0288        3.21
   1024  rastgele            +0.0013      0.0058          -0.0645       0.1111        0.93
   1024  belirsizlik         +0.0460      0.0469          -0.0240       0.0770        3.17
```

```
=== 5. Çıkarım kuralları: elle örnek, PQ (Ders 0025) ve maske AP'si ===
sınıf olasılıkları (kişi, çim, nesne yok):
[[0.9  0.05 0.05]
 [0.85 0.05 0.1 ]
 [0.05 0.82 0.13]
 [0.81 0.09 0.1 ]
 [0.04 0.04 0.92]
 [0.6  0.3  0.1 ]]
anlamsal skor s(c,p) = sum_q p_q(c) sigma(m_q(p)); satır: kişi, çim:
[[1.6735 1.6735 0.642  0.466  1.331  1.326 ]
 [0.3405 0.3405 0.826  0.812  0.505  0.423 ]]
anlamsal sınıf haritası (0 kişi, 1 çim): [0, 0, 1, 1, 0, 0]
skorla ağırlıklı maske s_q sigma(m_q):
[[0.81   0.81   0.27   0.09   0.09   0.09  ]
 [0.085  0.085  0.085  0.17   0.765  0.765 ]
 [0.164  0.164  0.738  0.738  0.246  0.164 ]
 [0.6885 0.6885 0.162  0.081  0.081  0.081 ]
 [0.46   0.46   0.46   0.46   0.46   0.46  ]
 [0.06   0.06   0.06   0.06   0.36   0.36  ]]
her piksel için argmax_q: [0, 0, 2, 2, 1, 1]
panoptik segment haritası: [1, 1, 3, 3, 2, 2] | segmentler (id, sınıf, şey, skor): [(1, 0, True, 0.9), (2, 0, True, 0.85), (3, 1, False, 0.82)]
örnek kuralı (şey sınıfı yalnız kişi): skor = [0.81, 0.765, 0.6885, 0.36] sorgu (sıra) -> [[1, 1, 0, 0, 0, 0], [0, 0, 0, 0, 1, 1], [1, 1, 0, 0, 0, 0], [0, 0, 0, 0, 1, 1]]

300 görüntü, panoptik + hf + kapalı + örnek kuralı birlikte: 104 sn
  ben_0.8     hepsi  : PQ 0.5483  SQ 0.7872  RQ 0.6641  (sınıf 78)
  ben_0.8     şeyler : PQ 0.5450  SQ 0.7856  RQ 0.6613  (sınıf 77)
  ben_0.8     doku   : PQ 0.7990  SQ 0.9100  RQ 0.8780  (sınıf 1)
  ben_0.5     hepsi  : PQ 0.5495  SQ 0.7928  RQ 0.6621  (sınıf 79)
  ben_0.5     şeyler : PQ 0.5461  SQ 0.7914  RQ 0.6590  (sınıf 78)
  ben_0.5     doku   : PQ 0.8144  SQ 0.9053  RQ 0.8997  (sınıf 1)
  ben_0.9     hepsi  : PQ 0.4893  SQ 0.7790  RQ 0.5994  (sınıf 78)
  ben_0.9     şeyler : PQ 0.4855  SQ 0.7774  RQ 0.5960  (sınıf 77)
  ben_0.9     doku   : PQ 0.7830  SQ 0.9028  RQ 0.8673  (sınıf 1)
  hf_0.8      hepsi  : PQ 0.5441  SQ 0.7854  RQ 0.6602  (sınıf 78)
  hf_0.8      şeyler : PQ 0.5408  SQ 0.7838  RQ 0.6574  (sınıf 77)
  hf_0.8      doku   : PQ 0.7977  SQ 0.9085  RQ 0.8780  (sınıf 1)
  kapali_0.8  hepsi  : PQ 0.1228  SQ 0.4294  RQ 0.1563  (sınıf 78)
  kapali_0.8  şeyler : PQ 0.1170  SQ 0.4240  RQ 0.1495  (sınıf 77)
  kapali_0.8  doku   : PQ 0.5752  SQ 0.8482  RQ 0.6781  (sınıf 1)
  ben_0.8     şeyler toplamı: TP 1374, FP 503, FN 746; arka plan TP 259, FP 31, FN 41
  hf_0.8      şeyler toplamı: TP 1357, FP 507, FN 763; arka plan TP 259, FP 31, FN 41
sınıf haritası uyumu: kendi kuralımız ile HF işlemcisi piksel başına ortalama 0.9929; anlamsal kural ile panoptik (dolu pikseller) 0.8814
maske AP (pycocotools, 21686 tespit): AP 0.4679  AP50 0.6982  AP75 0.5069  APs 0.2500  APm 0.4792  APl 0.7241
```

```
=== 6. Hız: bileşen başına süre ve Mask R-CNN ile karşılaştırma ===
Mask2Former Swin-T, GPU, tek görüntü, ilk 30 görüntü, kısa kenar 800 (görüntü okuma hariç): model 92.9 ms; panoptik sonrası işleme 7.4 ms; toplam 100.4 ms (10.0 görüntü/sn)
  bileşenler (ms): gövde 20.1, piksel çözücü 50.0, dönüştürücü çözücü 21.6; kalan (sınıf ve maske başlıkları) 1.3
Mask2Former Swin-T, GPU, tek görüntü, ilk 30 görüntü, kısa kenar 512 (görüntü okuma hariç): model 56.0 ms; panoptik sonrası işleme 7.7 ms; toplam 63.7 ms (15.7 görüntü/sn)
  bileşenler (ms): gövde 13.7, piksel çözücü 24.7, dönüştürücü çözücü 16.7; kalan (sınıf ve maske başlıkları) 0.9
Mask2Former Swin-T, GPU, tek görüntü, ilk 30 görüntü, kısa kenar 384 (görüntü okuma hariç): model 50.7 ms; panoptik sonrası işleme 6.2 ms; toplam 56.9 ms (17.6 görüntü/sn)
  bileşenler (ms): gövde 12.8, piksel çözücü 19.9, dönüştürücü çözücü 17.1; kalan (sınıf ve maske başlıkları) 0.9
  tepe GPU belleği 2.90 GB
Mask R-CNN R50-FPN (torchvision, kendi yeniden boyutlama ve maske yapıştırması dahil), aynı görüntüler, kısa kenar 800: 101.3 ms (9.9 görüntü/sn); parametre 44,401,393

toplam süre 139 s; tepe GPU belleği 3.35 GB
```

**Sonuçların okunuşu**

- **1. bölüm:** parametreler: gövde 27,52M (%58,0), piksel çözücü 5,42M (%11,4), dönüştürücü çözücü 14,46M (%30,5), toplam 47,44M (makale 47M). 100 sorgu, *d* = 256, 8 kafa. Maske logiti = `einsum`(sorgu gömmesi, piksel gömmesi): modelin `masks_queries_logits`'inden fark 0. Maske tahmincisi 10 kez çağrılır (*M*₀ + 9 katman); sonuncusu nihai maskedir.
- **2. bölüm, elle örnek:** tam dikkatin ön plana verdiği kütle (0,8442; 0,6331); maskeli ağırlıklar (0,5761; 0,2119; 0,2119) ve (0,2447; 0,6652; 0,0900); çıktı (0,8478; 1) ve (1,8453; 1); ön plan alt kümesinde softmax ile fark 1,5×10⁻⁸. Boş maskede düzeltmesiz çıktı NaN, düzeltmeli çıktı tam dikkate eşit.
- **2. bölüm, gerçek model:** girdi 800×1216 (dolgulu): anahtar sayıları 950; 3800; 15200. Kendi `dikkat_maskesi` işlevimiz, 9 katman ×100 sorgu × anahtar = 5 985 000 elemanın hepsinde modelin dikkat maskesiyle aynı (1,000000). İlk 24 görüntüde 427 güvenli sorgu (sınıf skoru > 0,5, \"nesne yok\" değil; bunlardan 45'inin nihai maskesi boş, ölçüt dışı bırakıldı) için nihai maskeyle IoU: *M*₀ (öğrenilebilir sorgudan) 0,52; *M*₁ 0,85; *M*₂ 0,93; *M*₅ 0,97; *M*₈ 0,99: maske katman katman yakınsar, en büyük sıçrama ilk iki katmandadır. Ön plan oranı ≈ 0,05 (anahtarların yaklaşık yirmide biri); sorguların %21-%55'inin ön planı boştur. Bölüm 2 adım 4'teki *ρ* hesabı bu orandan çıkar.
- **3. bölüm:** elle örnekle aynı maliyet matrisi: `C(0,0)=−0,828`, `C(1,1)=−0,628`, `C(2,·)=4,866`; atama 0 → 0, 1 → 1, sorgu 2 eşleşmez; toplam kayıp 1,4115. Döngüyle hesap ile matris biçimi farkı 1,8×10⁻⁷; HF `pair_wise_*` ile fark ≤ 1,5×10⁻⁸. Gerçek model, 40 görüntü, 271 gerçek maske: HF `Mask2FormerHungarianMatcher` ile aynı tohumda 40/40 görüntüde özdeş atama. Nokta sayısı etkisi: tam piksel ızgarasındaki maliyetin atamasıyla aynı çift oranı *S* = 196 için 0,742, 1024 için 0,838, 12544 için 0,952.
- **4. bölüm:** maske logit belleği (örnek görüntü 200×334, 10 çıkış ×100 sorgu): tam 254,8 MiB, *S* = 12544 nokta 47,9 MiB (5,33 kat). Belirsizlik noktaları HF ile aynı tohumda koordinat farkı 0. Tam ızgara kaybına göre tahmin hatası (414 çift): *S* = 12544 rastgele BCE sapması +0,0005, önem örneklemesiyle +0,0452 (üstten sapmalı, beklenen); Dice |hata| 0,0404 iken 0,0288. Seçilen noktalarda yanlış piksel payı tam orandan 3,2 kat yüksek (rastgelede 1,0): gradyan hataya gider.
- **5. bölüm, elle örnek:** anlamsal skor 1,6735 (kişi) ve 0,3405 (çim); panoptik harita (1, 1, 3, 3, 2, 2), segmentler (1, kişi, 0,9), (2, kişi, 0,85), (3, çim, 0,82); q3 yinelemesi elendi. Örnek kuralı skorları (0,81; 0,765; 0,6885; 0,36).
- **5. bölüm, COCO (300 görüntü, *τ* = 0,8):** Mask2Former Swin-T: PQ 0,5483 (SQ 0,7872, RQ 0,6641); şeyler PQ 0,5450 (TP 1374, FP 503, FN 746); arka plan dokusu PQ 0,7990. Aynı görüntülerde, aynı GT ve aynı PQ koduyla Mask R-CNN (Ders 0025): PQ 0,4643, şeyler 0,4597 (TP 1231, FP 679, FN 889), doku 0,8164. Yani şeylerde +0,085 PQ ve hem FP hem FN daha az; dokuda fark küçük ve ters (0,7990 ve 0,8164): tek "arka plan" sınıfı dokunun zorluğunu yansıtmaz. Sınıf sayıları 78 ve 79: bir sınıf yalnız Mask R-CNN'de yalancı pozitif aldı. Eşik: *τ* = 0,5 için 0,5495, 0,8 için 0,5483, 0,9 için 0,4893. HF işlemcisi (`post_process_panoptic_segmentation`, aynı *τ*): PQ 0,5441; kendi kuralımızla piksel başına sınıf haritası uyumu 0,9929. Fark, HF'nin maskeyi iki kez yeniden boyutlaması (384×384 ara boyut) ve alan oranını skorla ağırlıklı maskeden hesaplamasıdır; bu derste yazılan kural resmî uygulamadaki gibi ağırlıksız maske kullanır.
- **5. bölüm, maske AP:** örnek kuralıyla pycocotools maske AP'si 0,4679 (AP\_50 0,6982, AP\_75 0,5069, AP\_*s* 0,2500, AP\_*m* 0,4792, AP\_*l* 0,7241); Ders 0025'te Mask R-CNN: AP 0,3994, AP\_75 0,4220, AP\_*s* 0,2262, AP\_*l* 0,5599. Not: bu model panoptik veriyle eğitilmiştir (makale Tablo 7: örnek için özel eğitimden biraz düşük), Mask R-CNN örnek verisiyle.
- **5. bölüm, maske kapatma:** *aynı ağırlıklarla* çıkarımda dikkat maskelerini kaldırınca (tam çapraz dikkat) PQ 0,5483 → 0,1228 (SQ 0,4294, RQ 0,1563). Bu makalenin Tablo 4a'sındaki ablasyon değildir (orada model maskesiz *eğitilir*: PQ 51,9 → 47,1); burada eğitimde öğrenilen dağılımın ihlal edildiğini gösterir: çözücü maskeli özellikler görmeye alışmıştır.
- **5. bölüm, uyum:** anlamsal kuralın sınıf haritası ile panoptik kuralın sınıf haritası, panoptiğin doldurduğu piksellerde 0,881 uyumlu. Fark, panoptiğin skor eşiği ve geçerlilik adımı ile anlamsalın marjinalleştirmesidir (Şekil 6).
- **6. bölüm:** Mask2Former Swin-T, kısa kenar 800 (görüntü okuma hariç): model 92,9 ms, panoptik sonrası işleme 7,4 ms, toplam 100,4 ms (10,0 görüntü/sn). Bileşenler: gövde 20,1 ms, piksel çözücü 50,0 ms, dönüştürücü çözücü 21,6 ms, başlıklar 1,3 ms; yani model süresinin yarıdan fazlası piksel çözücüdedir (deforme dikkat, yüksek çözünürlük). Kısa kenar 512'de toplam 63,7 ms (15,7 görüntü/sn), 384'te 56,9 ms (17,6 görüntü/sn): girdi alanı ≈ 4,3 kat küçülür, süre yalnız 1,76 kat düşer; çünkü dönüştürücü çözücü (100 sorgu, 9 katman) girdi boyundan az etkilenir. torchvision Mask R-CNN R50-FPN aynı görüntülerde (kendi yeniden boyutlaması ve maske yapıştırması dahil) 101,3 ms (9,9 görüntü/sn). Bu makine paylaşımlıdır: art arda çalıştırmalarda süreler yaklaşık ±%10 oynadı; iki modelin farkı bu aralıktadır, "Mask2Former daha hızlı" denmez, "aynı mertebede" denir. Kısa kenar 384'te bile 30 görüntü/sn'ye ulaşılmaz; bu gerçek zamanlı kullanım sınırıdır. Tepe GPU belleği 3,35 GB.

![Bir sorgunun dokuz katmanda maskesi ve katman başına IoU eğrisi](gorsel/k3-sek-04.png)

*Şekil 4. Görüntü 1675, sorgu 35 (sınıf: kedi), *M*₀'dan *M*₉'a (nihai) sorgunun maskesi; başlıkta nihai maskeyle IoU. *M*₀ öğrenilebilir sorgu özelliğinden gelir ve dağınık lekelerden ibarettir (IoU 0,07); ilk çözücü katmanından sonra kedi büyük ölçüde bulunur (0,89), ikinci katmandan sonra 0,99. Seçim ölçütü: ilk 24 görüntüdeki güvenli şey sorguları arasında *M*₀'ı nihaiden belirgin farklı (IoU 0,05-0,6) ve nihai maskesi görüntünün %5'inden büyük olan, IoU'su en düşük sorgu; yani şekil tipik değil, \"en çok değişen\" örnektir. Sağ alt: aynı 24 görüntünün ortalaması; mavi: dikkat maskesinin ön plan oranı (0,03-0,05), turuncu: nihai maskeyle IoU (*M*₀: 0,52, *M*₁: 0,85, *M*₂: 0,93, *M*₉ nihai olduğundan 1,0).*

![Rastgele ve belirsizlik tabanlı noktalar ve tahmin hataları](gorsel/k3-sek-05.png)

*Şekil 5. Soldan: bir gerçek maske (gri), tahmin sınırı (kırmızı) ve düzgün rastgele 1500 nokta; ortada aynı çift için belirsizlik tabanlı 500 nokta (noktalar sınır çevresinde toplanır); sağda *S* = 12544 ve *S* = 1024 için Dice kaybı tahmininin mutlak hatası (gri: rastgele, kırmızı: belirsizlik tabanlı; 414 çift).*

![Aynı model çıktısından anlamsal, örnek ve panoptik sonuçlar](gorsel/k3-sek-06.png)

*Şekil 6. COCO val2017, görüntü 885. Aynı model çıktısından üç kural (Bölüm 5). Anlamsal: sınıf başına marjinalleştirme; iki oyuncu tek \"insan\" kanalında birleşir. Örnek: *p*ᵢ(*c*)*m̄*ᵢ ≥ 0,5 olan 14 maske (kuralın ürettiği ilk 100 arasında). Panoptik (*τ* = *τ*ₒ = 0,8): 15 segment, 13'ü şey; her piksel tek etiket alır, seyirciler ayrı segmentlerdir, zemin ve duvar doku olarak birleşir. Renkler rastgeledir; sınıf eşlemesi çizimde gösterilmez.*

![Görüntü başına milisaniye ve bileşen dağılımı](gorsel/k3-sek-07.png)

*Şekil 7. Sol: görüntü başına milisaniye (görüntü okuma hariç; Mask2Former için model + panoptik sonrası işleme, ilk 30 görüntünün ortalaması); Mask R-CNN torchvision uygulamasıdır ve kendi yeniden boyutlaması ile maske yapıştırmasını içerir. Sağ: kısa kenar 800'de Mask2Former bileşenleri. Süreler bu makineye ve bu çalıştırmaya aittir; paylaşımlı makinede çalıştırmalar arası fark büyük olabilir (metne bak).*

### Sık yapılan hatalar

**Hata 1: Boş ön planlı sorguda NaN.** Belirti: kayıp ya da çıktı NaN; yalnız bazı görüntülerde. Neden: sorgunun maskesi tamamen boşsa satırın bütün girdisi −∞, softmax 0/0. Katman başına sorguların %21-%55'i boş ön plan alır (Bölüm 2 çıktısı), yani sık olur. Çözüm: tamamı maskeli satırın maskesini kaldır (`maskeli_dikkat(..., duzelt=True)`). Elle örnek: düzeltmesiz çıktı `nan`.

**Hata 2: Dikkat maskesini yanlış çözünürlükte kurmak.** Belirti: maske ile anahtar sayısı uyuşmaz, ya da hata vermez ama maske kayar. Neden: *M*ₗ₋₁ önceki katmanın 1/4 maskesinden, *bu* katmanın anahtar çözünürlüğüne (1/32, 1/16, 1/8 sırasıyla) küçültülmelidir; *M*₀ 1/32'ye gider, *M*₁ 1/16'ya. Düzey indisi `l mod 3`'tür. Çözüm: `dikkat_maskesi(z, (Hl, Wl))` ve modelin maskesiyle özdeşlik testi (5 985 000 elemanın hepsi aynı).

**Hata 3: Dikkat maskesinden gradyan beklemek.** Belirti: maske eşiğine "yumuşatma" eklenir, eğitim kararsızlaşır. Neden: *M*ₗ₋₁ eşiklenmiş ikili bir kapıdır; türevi sıfırdır. Maskeye gradyan akmaz; maske her katmanın kendi yardımcı maske kaybıyla öğrenilir. Çözüm: dikkat maskesini `detach` et; her çözücü katmanına ve *M*₀'a yardımcı kayıp ekle.

**Hata 4: Çıkarımda maskeli dikkati kapatmak.** Belirti: PQ çöker. Ölçülen: 0,5483 → 0,1228 (SQ 0,4294). Neden: çözücü eğitimde yalnız ön plan özellikleri görmüştür; tam çapraz dikkat girdi dağılımını değiştirir. Maskeli dikkat bir hız hilesi değil, öğrenilen hesabın parçasıdır. Çözüm: eğitimde ve çıkarımda aynı dikkat.

**Hata 5: "Nesne yok" olasılığını anlamsal skora katmak.** Belirti: anlamsal haritada gürültü, küçük nesneler kayıp. Neden: *s*(*c*, *x*) = Σᵢ *p*ᵢ(*c*)*m*ᵢ(*x*) toplamında "nesne yok" bileşeni (*C* + 1'inci) atılır; toplam 1'e normalleşmez ve gerekmez, yalnız arg max önemlidir. "Nesne yok"u saymak boş sorguları "çim" gibi bir sınıfa kaydırır. Çözüm: *p*ᵢ'nin ilk *C* bileşenini al (kod: `softmax(-1)[:, :-1]`).

**Hata 6: Panoptik eşiğini sabit sanıp PQ'yu eşik değiştirerek karşılaştırmak.** Belirti: iki sistemin PQ'su kıyaslanamaz. Neden: *τ* çalışma noktasını belirler: *τ* = 0,5 için PQ 0,5495, 0,8 için 0,5483, 0,9 için 0,4893 (Bölüm 5). Ayrıca aynı eşikle iki ayrı uygulama (kendi ve HF) 0,5483 ve 0,5441 verir: alan oranını hangi maskeden hesapladığın sonucu değiştirir. Çözüm: eşikleri ve uygulamayı raporla.

**Hata 7: Eşleme maliyetinde her çift için farklı nokta kümesi kullanmak.** Belirti: eşleme her adımda titrer; kayıp dalgalanır. Neden: maliyet matrisinin hücreleri aynı *S* noktadan hesaplanmazsa satır ve sütunlar karşılaştırılamaz; makale matching için tüm tahmin ve gerçek maskelerde *aynı* *S* noktayı kullanır, kayıp için ise çift başına farklı (önem örneklemeli) noktalar. Ölçülen: *S* = 196 noktada tam piksel atamasına uyum yalnız %74, 12544 noktada %95.

**Hata 8: Dolgulu girdinin çıktısını kırpmadan yükseltmek.** Belirti: maskeler görüntüye göre kaymış, alt ve sağ kenarda artefakt. Neden: girdi 32'nin katına doldurulur (800×1216); maske logiti dolgulu ızgaradadır. Geçerli bölge ⌈*h*/4⌉×⌈*w*/4⌉'dir; önce kırp, sonra orijinal boyuta yükselt. Çözüm: `ml[:, :hv, :wv]`.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Bir sorgunun ön planı anahtarların %5'idir (`n_f: n_b = 1: 19`); ön plan anahtarlarının logiti arka plandakilerden 1 fazla. Tam çapraz dikkatin ön plana verdiği kütle *ρ* nedir?

a) 0,050

b) 0,125

c) 0,368

d) 0,950

**Soru 2.** *P* = 4 noktada *σ*(*z*) = (0,9; 0,8; 0,2; 0,1), gerçek maske *g* = (1, 1, 0, 0). Dice maliyeti `L_(dice) = 1 − (2 Σ σg + 1)/(Σ σ + Σ g + 1)` nedir?

a) 0,12

b) 0,15

c) 0,85

d) 0,06

**Soru 3.** Eğitilmiş Mask2Former'ın çıkarımda dikkat maskeleri kaldırılırsa (tam çapraz dikkat, ağırlık aynı) ne olur?

a) Hiçbir şey; maske yalnız hız için konmuştur

b) PQ biraz artar; daha çok bağlam görür

c) PQ büyük düşer; model maskeli özellikler görmeye eğitilmiştir

d) Model NaN üretir

**Soru 4.** Panoptik kural: bir sorgunun *m*ᵢ ≥ 0,5 olan 100 pikseli var; skorla ağırlıklı yarışmada 30'unu başka sorgu aldı. *τ*ₒ = 0,8. Sorguya ne olur?

a) 70 pikselle segment olarak kalır

b) 100 pikselin hepsiyle segment olur

c) Doku sorgusu gibi başka segmentle birleşir

d) Atılır (`70/100=0,7< 0,8`); pikselleri boş kalır

**Soru 5.** Maske çözünürlüğü 256×384, *N* = 100, 10 çıkış (*M*₀ + 9 katman), *S* = 12544 nokta. Yalnız maske logit tensörleri için bellek oranı (tam / nokta) nedir? Makalenin 3 katı neden bundan küçük?

a) 7,84; toplam bellek gövde ve çözücü etkinleşmelerini de içerir, onlar küçülmez

b) 3,0; makale tam olarak bunu ölçer

c) 0,13; nokta örnekleme belleği artırır

d) 7,84; makale yanlıştır

### Kendin yap

1. **Maskeli dikkat.** Tek sorgu *q* = (1, 0); 3 anahtar *k*₀ = (2, 0), *k*₁ = (0, 2), *k*₂ = (1, 0); değerler *v*₀ = (1, 0), *v*₁ = (0, 1), *v*₂ = (1, 1). Ön plan {0, 2}. Ölçeksiz Eş. (2) ile ağırlıkları, çıktıyı ve tam çapraz dikkatin ön plana verdiği kütleyi bul. **Cevap:**  Logitler *q*·*k* = (2, 0, 1). Ön plan {0, 2}: *e*² = 7,389, *e*¹ = 2,718; toplam 10,107. Ağırlıklar (0,7311; 0; 0,2689). Çıktı = 0,7311 (1, 0) + 0,2689 (1, 1) = (1,0; 0,2689). Tam dikkat: 7,389 + 1 + 2,718 = 11,107; ön plan kütlesi 10,107/11,107 = 0,9100, arka plana 0,0900. (Sağlama: çıktının ilk bileşeni *v*₀, *v*₂'nin ilk bileşenleri 1 olduğundan ağırlık toplamı = 1.)
2. **Eşleme maliyeti.** *P* = 2 noktada *z* = (0, 2), gerçek *g* = (1, 0); sınıf olasılığı *p*(*c*) = 0,6. `C=2(−p)+5L_(ce)+5L_(dice)` değerini hesapla. **Cevap:**  *σ*(*z*) = (0,5; 0,8808). BCE: −ln 0,5 = 0,6931 (*g* = 1) ve −ln(1 − 0,8808) = 2,1269 (*g* = 0); ortalama 1,4100. Dice: Σ *σg* = 0,5, Σ *σ* = 1,3808, Σ *g* = 1: 1 − (2·0,5 + 1)/(1,3808 + 1 + 1) = 1 − 2/3,3808 = 0,4084. `C=2(−0,6)+5(1,4100)+5(0,4084)=−1,2+7,050+2,042=7,892`. İkinci nokta (yanlış sınıflanmış parlak piksel) BCE'yi 2,13'e çıkardı: BCE yanlış tahminlere Dice'tan daha sert davranır.
3. **Bellek.** *N* = 100, 10 çıkış, maske çözünürlüğü 256×384, float32. Yalnız logit tensörleri için tam ve *S* = 12544 nokta bellek (MiB) ve oranı hesapla; gerçek eğitim belleğinin neden bu oranda küçülmediğini bir cümleyle açıkla. **Cevap:**  Tam: 100·10·98304·4 bayt = 393 216 000 bayt = 375,0 MiB. Nokta: 100·10·12544·4 = 50 176 000 bayt = 47,9 MiB. Oran 98304/12544 = 7,84. Gerçek eğitim belleği gövde, piksel çözücü ve çözücü etkinleşmelerini, maliyet matrislerini, gradyanları ve eniyileyici durumunu da içerir; bunlar nokta sayısına bağlı değildir. Makale toplamda ∼ 3× (18 → 6 GB) bildirir.

## Konu 4: SAM, SAM 2 ve SAM 3

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 0012).** 224×224 görüntü, 16×16 yama, %75 maskeleme. MAE kodlayıcısı kaç yama işler? SAM kodlayıcısı 1024×1024 girdide kaç belirteç işler?

**Soru 2 (Ders 0026).** maske logiti *z* = ⟨*u*, *E*ₓ⟩; *u* ∈ ℝ²⁵⁶, piksel gömmesi 256×256×256 (kanal, yükseklik, genişlik). Bir maske kaç çarpma-toplama ister?

**Soru 3 (Ders 0014).** iki ikili maske; *A* için 12 piksel, *B* için 8 piksel, kesişim 6 piksel. IoU ve Dice nedir?

### Neden gerekli

Ders 0024-0026'daki bütün modeller *kapalı sözlükle* eğitildi: 133 COCO sınıfı. Yeni bir nesne türü için etiketli veri ve yeniden eğitim gerekir. Etiketleme maliyeti de yüksektir: COCO'da bir maske yaklaşık 91 saniyedir (SAM makalesi §4: 14 saniye bunun 6,5 kat hızlısıdır). **SAM** (Segment Anything Model, makale 2304.02643) sorunu başka yerden çözer: sınıf sormaz; bir *istem* verirsin (nokta, kutu, maske), model o istemin gösterdiği nesnenin maskesini verir. Çözüm iki parçadır:

- **Görev.** İstemle bölütleme: istem ne kadar belirsiz olursa olsun *geçerli* (en az bir makul nesneye karşılık gelen) bir maske döndür. Makale bunu dil modellerindeki istem fikrine benzetir.
- **Mimari ve veri.** Ağır bir ViT kodlayıcı görüntüyü bir kez gömer; çok hafif bir çözücü her istem için milisaniyelerde maske üretir. Bu hız, modelin kendi etiketleme motoruna girmesini sağlar: SA-1B, 11 milyon görüntüde 1,1 milyar maske (makale §4).

**SAM 2** (2408.00714) görüntüyü tek kareli video sayar; *bellek dikkatiyle* bir nesneyi karelerde izler. **SAM 3** (2511.16719) istemi nesneden *kavrama* taşır: "sarı okul otobüsü" yazarsın; görüntüdeki ya da videodaki *bütün* eşleşen örneklerin maskesini ve kimliğini alırsın. Üçü de etiketleme ve takip hattının parçasıdır (Ders 0039: etiketleme; Ders 0028-0033: takip).

Her sayı kodla doğrulanır: konum kodlamasının sıfırdan kodu ile modelinki arasındaki fark, üç maskenin COCO üzerindeki davranışı, IoU başlığının hangi durumda güvenilir olduğu, bellek bankasındaki belirteç sayısı, video IoU'su ve kare başına milisaniye.

**Bu makinede çalıştırılanlar ve çalıştırılmayanlar.** SAM için HF `facebook/sam-vit-base` (ViT-B, 93,7M parametre; makalenin ViT-H'si 636M). SAM 2 için `facebook/sam2.1-hiera-tiny` (39,0M). **SAM 3 çalıştırılmadı:** `facebook/sam3` kapılı depodur (erişim onayı ister; indirme HTTP 401 verdi). Bölüm 6'daki Grounding DINO + SAM 2 boru hattı SAM 3'ün *eşdeğeri değildir*; yalnız aynı görevi ve aynı ölçütleri önceki nesil araçlarla ölçer. SAM 3 sayıları makaleden alınmıştır ve bu makinede doğrulanmamıştır.

### Sezgi

**Pahalı kısmı bir kez, ucuz kısmı çok kez.** Bir çizim programında bir nesneye tıklarsın; program her tıkta görüntüyü yeniden okumaz. SAM aynısını yapar: ViT kodlayıcı görüntüyü bir 256×64×64 gömmeye çevirir; sonraki her nokta, kutu ya da maske yalnız küçük çözücüden geçer. Parametrelerin %95,7'si kodlayıcıdadır (Bölüm 1 çıktısı).

**Belirsizlik.** Gömleğin üstüne tıklarsan "gömlek" mi, "insan" mı kastedildiği bilinmez. Tek çıktılı bir model iki cevabın *ortalamasını* öğrenir ve ikisine de benzemeyen bir leke üretir. SAM bu yüzden üç maske verir (bütün, parça, alt parça) ve her biri için bir IoU tahmini yapar.

**Video.** Her kareyi bağımsız bölütlersen nesne kareden kareye kaçar. SAM 2 her karenin maskesini küçük bir *bellek* olarak saklar; sonraki karenin özelliklerini bu bellekle koşullar (çapraz dikkat). Nesne örtülürse "nesne yok" der ve belleğe bu kareyi yazmaz.

**Kavram.** Nokta istemi tek bir nesneyi seçer. "Tüm yayalar" istemi bir *küme* ister: kaç örnek var, sıfır olabilir mi? SAM 3 bunu DETR tarzı sorgularla çözer ve "kavram görüntüde var mı?" sorusunu ayrı bir jetona verir.

![SAM mimarisi: görüntü kodlayıcı bir kez, istem kodlayıcı ve iki yönlü çözücü istem başına, üç maske ve IoU tahmini](gorsel/k4-sek-01.png)

*Şekil 1. SAM'ın üç parçası (makale §3, Şekil 4). Üst dal görüntüyle bir kez, alt dal her istemle çalışır. Çıktılar: üç aday maske, her biri için IoU tahmini; birden çok istemde yalnız dördüncü maske döner.*

![SAM 2 akışı: kare kodlayıcı, bellek dikkati, maske çözücü, bellek kodlayıcı, bellek bankası ve nesne işaretçileri](gorsel/k4-sek-02.png)

*Şekil 2. SAM 2'nin akışı (makale §4, Şekil 3). Kodlayıcı kareyi tek başına gömer; bellek dikkati bu gömmeyi bellek bankasındaki geçmiş karelerle ve nesne işaretçileriyle koşullar; çözücü maskeyi ve "nesne var mı" kararını verir; bellek kodlayıcı yeni maskeyi bankaya yazar.*

![SAM 3 detektörü: istem jetonları, füzyon kodlayıcı, sorgular ve global varlık jetonu, skorun çarpımı; tracker](gorsel/k4-sek-03.png)

*Şekil 3. SAM 3'ün detektörü ve tracker'ı (makale §3, Şekil 4). Detektör DETR tabanlıdır; her sorgu yalnız yerelleştirir, "kavram var mı" kararını global varlık jetonu verir. Video için aynı omurgayı paylaşan SAM 2 tarzı tracker eklenir.*

Bu dersin ölçüm şekilleri (belirsizlik, video, kavram) "Kod" bölümünde, gerçek çıktıların hemen altındadır: Şekil 4, 5 ve 6.

### Matematik: adım adım

**Gösterim.** Görüntü *x*; kodlayıcı girdisi *S*×*S*, *S* = 1024; yama 16; görüntü gömmesi *E* ∈ ℝᵈˣʰˣʰ, *d* = 256, *h* = 64. İstem *p*; istem jetonları **s** ∈ ℝᵀˣᵈ. Aday maske sayısı *k* = 1, 2, 3; maske logiti *z*ₖ, olasılık *σ*(*z*ₖ); gerçek maske *g*. Video karesi *t*; bellek bankası `B`. Sorgu sayısı *N* (SAM 3). Bu derste *L* kayıp demektir; katman sayısı *M*'dir (Aşama 3 gösterimi).

#### 1. Görev ve amortizasyon

Kaynak: SAM §2 (görev), §3 (model), Ek A.

![Türetme kartı: 1. Görev ve amortizasyon](gorsel/k4-tur-01.png)

*Türetme kartı: Görev ve amortizasyon (adımlar numaralı).*

#### 2. İstem kodlayıcı: rastgele Fourier konum kodlaması

Kaynak: SAM §3 (istem kodlayıcı) ve Ek A (nokta = konum kodlaması + tür gömmesi). Makale kodlamanın biçimini [95] atfıyla verir; aşağıdaki formül HF uygulamasından okunup kodla doğrulanmıştır.

![Türetme kartı: 2. İstem kodlayıcı: rastgele Fourier konum kodlaması](gorsel/k4-tur-02.png)

*Türetme kartı: İstem kodlayıcı: rastgele Fourier konum kodlaması (adımlar numaralı).*

#### 3. Hafif iki yönlü çözücü

Kaynak: SAM §3 (mask decoder) ve Ek A (Şekil 14).

![Türetme kartı: 3. Hafif iki yönlü çözücü](gorsel/k4-tur-03.png)

*Türetme kartı: Hafif iki yönlü çözücü (adımlar numaralı).*

#### 4. Belirsizlik ve kayıp

Kaynak: SAM §3 (Resolving ambiguity, Losses and training) ve Ek A (ambiguity-aware, Losses).

![Türetme kartı: 4. Belirsizlik ve kayıp](gorsel/k4-tur-04.png)

*Türetme kartı: Belirsizlik ve kayıp (adımlar numaralı).*

#### 5. Veri motoru ve SA-1B

Kaynak: SAM §4 (üç aşama) ve Ek B (otomatik maske üretimi).

![Türetme kartı: 5. Veri motoru ve SA-1B](gorsel/k4-tur-05.png)

*Türetme kartı: Veri motoru ve SA-1B (adımlar numaralı).*

#### 6. SAM 2: video, bellek ve örtülme

Kaynak: SAM 2 §3 (PVS görevi), §4 (model; bellek bankası), §5 (veri motoru, SA-V), Ek D.

![Türetme kartı: 6. SAM 2: video, bellek ve örtülme](gorsel/k4-tur-06.png)

*Türetme kartı: SAM 2: video, bellek ve örtülme (adımlar numaralı).*

#### 7. SAM 3: kavram bölütleme ve varlık başlığı

Kaynak: SAM 3 §2 (PCS görevi), §3 (model), §5 (SA-Co, metrikler), Ek C.

![Türetme kartı: 7. SAM 3: kavram bölütleme ve varlık başlığı](gorsel/k4-tur-07.png)

*Türetme kartı: SAM 3: kavram bölütleme ve varlık başlığı (adımlar numaralı).*

### Elle örnek

Her sayı kâğıtta bulunur; kod aynı sayıları üretir (Bölüm 2 ve 6 çıktıları).

**Örnek 1: konum kodlaması.** Küçük bir `G=[1 0; 0,5 2]` (*F* = 2), nokta normalleştirilmiş (0,75; 0,25), *S* = 1 (kaydırma yok).

![Türetme kartı: ](gorsel/k4-tur-08.png)

*Türetme kartı:  (adımlar numaralı).*

**Örnek 2: en küçük kayıp.** *P* = 4 piksel, *g* = (1, 1, 0, 0); üç aday mask logiti: *z*₀ = (2, 1, −1, −2) (iyi), *z*₁ = (3, 3, 3, −3) (taşan), *z*₂ = (0, 0, 0, 0) (kararsız).

![Türetme kartı: ](gorsel/k4-tur-09.png)

*Türetme kartı:  (adımlar numaralı).*

**Örnek 3: SAM 2 bellek bankası, belirteç sayımı ve maliyet.** Hiera-T, *d* = 256, 4 blok, 4096 kare belirteci, *N* = 6 son kare, 1 istemli kare, 16 işaretçi.

![Türetme kartı: ](gorsel/k4-tur-10.png)

*Türetme kartı:  (adımlar numaralı).*

**Örnek 4: varlık başlığı ve cgF1.** Üç sorgu; sorgu skorları *p*ᵢ = (0,9; 0,6; 0,2), eşik 0,5.

![Türetme kartı: ](gorsel/k4-tur-11.png)

*Türetme kartı:  (adımlar numaralı).*

### Kod: sıfırdan ve doğrulama

Dosya: `asama-5/kod/0027_sam_ailesi.py`. GPU için zorunlu sarmalayıcıyla çalıştır: `asama-5/.venv-gpu/Scripts/python.exe araclar/gpu_calistir.py asama-5/.venv-gpu/Scripts/python.exe -X utf8 asama-5/kod/0027_sam_ailesi.py > asama-5/kod/cikti/0027_cikti.txt`. Tek çalıştırma 10 dakikanın altındadır; tepe GPU belleği 5,05 GB; tohum 0. Makine canlı bir uygulamayla paylaşıldığı için bütün milisaniye değerleri bu makineye ve bu çalıştırmaya aittir.

**Bu makinede çalıştırılanlar ve eşdeğerler.** Model ağırlıkları HF `transformers` 5,24,1 ile yüklendi: SAM için `facebook/sam-vit-base` (ViT-B), SAM 2 için `facebook/sam2.1-hiera-tiny`; ikisi de bu çalışmada indirildi. **SAM 3 çalıştırılmadı:** `facebook/sam3` kapılı depodur ve indirme erişim onayı olmadan HTTP 401 verdi. Eşdeğer olarak Bölüm 6'da Grounding DINO tiny (`IDEA-Research/grounding-dino-tiny`, Ders 0023) metinden kutu üretir, SAM 2 kutudan maske çıkarır; SAM 3'ün ölçütleri (pmF1, IL\_MCC, cgF1) bu boru hattına uygulanır. Bu, SAM 3'ün sayısı değildir. Video kare IoU'su için bağımsız elle maske yoktu: soldaki yaya 6 karede çokgenle elle işaretlendi (`EL_MASKE`; ızgaralı büyütülmüş kırpımlardan okundu, hata yaklaşık ±2 piksel), dolayısıyla IoU tavanı 1 değildir (aşağıda 0. kare: 0,83).

**Ana işlevler.**

- `konum_kodla`: Bölüm 2, adım 1-2; gerçek modelin nokta gömmesiyle fark 1,2·10⁻⁷.
- `sifir_basi_kayip`: Bölüm 4, adım 3; 20× odak + dice; `torchvision` odak kaybıyla fark 1,9·10⁻⁹.
- `sam1_calistir`: HF SAM'ı nokta istemiyle, orijinal piksel koordinatıyla çalıştırır; kodlayıcı çıktısını (`emb`) yeniden kullanır.
- `sam2_izle`: SAM 2 video oturumu; 0. kareye nokta verir, `propagate_in_video_iterator` ile yayar, kare başına ms ölçer.
- `mcc`, `el_maske`: IL\_MCC (Bölüm 7, adım 5) ve elle çokgenden maske.

**Konum kodlaması**

```
def konum_kodla(xy, G, boy):
    """xy (..., 2) piksel (x, y); G (2, F) Gauss matrisi; boy: kare kenarı. Dönen (..., 2F): [sin, cos]."""
    c = 2 * (xy + 0.5) / boy - 1          # piksel merkezi, [-1, 1]
    a = 2 * np.pi * (c @ G)
    return torch.cat([a.sin(), a.cos()], -1)
```

**Kayıp: odak + dice (20:1)**

```
def sifir_basi_kayip(z, g, gama=2.0):
    """SAM Ek A kaybı: 20 · odak + 1 · dice. z (M, P) logit, g (P,) hedef. Dönen: (M,) kayıp, odak, dice."""
    p = z.sigmoid()
    pt = p * g + (1 - p) * (1 - g)
    odak = (-((1 - pt) ** gama) * pt.clamp_min(1e-12).log()).mean(1)
    dice = 1 - (2 * (p * g).sum(1) + 1) / (p.sum(1) + g.sum() + 1)
    return 20 * odak + dice, odak, dice
```

**SAM'ı çalıştır (kodlayıcı çıktısı yeniden kullanılır)**

```
def sam1_calistir(proc, m, im, noktalar, etiket=None, coklu=True, emb=None):
    """im PIL; noktalar [(x, y), ...] orijinal piksel. Dönen: (maskeler (3|1, H, W) bool, iou_tahmin (3|1,), emb)."""
    inp = proc(im, input_points=[[list(map(list, noktalar))]], input_labels=[[etiket or [1] * len(noktalar)]], return_tensors="pt").to(CIHAZ)
    if emb is None:
        emb = m.get_image_embeddings(inp["pixel_values"])
    o = m(image_embeddings=emb, input_points=inp["input_points"], input_labels=inp["input_labels"], multimask_output=coklu)
    mk = proc.post_process_masks(o.pred_masks.cpu(), inp["original_sizes"].cpu(), inp["reshaped_input_sizes"].cpu())[0][0]
    return mk.numpy().astype(bool), o.iou_scores[0, 0].cpu().numpy(), emb
```

**SAM 2: videoya yay**

```
def sam2_izle(m2, p2, fr, noktalar):
    """0. kareye ön plan noktaları ver, bütün videoya yay. Dönen: maskeler {t: (H,W) bool}, nesne-var logiti {t}, kare başına ms listesi."""
    H, W = fr[0].shape[:2]
    s = p2.init_video_session(video=fr, inference_device=CIHAZ, dtype=torch.float32)
    p2.add_inputs_to_inference_session(inference_session=s, frame_idx=0, obj_ids=1, input_points=[[list(map(list, noktalar))]],
                                       input_labels=[[[1] * len(noktalar)]])
    m2(inference_session=s, frame_idx=0)
    maske, skor, sure = {}, {}, []
    it = m2.propagate_in_video_iterator(s)
    while True:
        sync(); t = time.perf_counter()
        try:
            oo = next(it)
        except StopIteration:
            break
        sync(); sure.append((time.perf_counter() - t) * 1000)
        mk = F.interpolate(oo.pred_masks[:, :1].float(), size=(H, W), mode="bilinear", align_corners=False)[0, 0] > 0
        maske[oo.frame_idx] = mk.cpu().numpy()
        skor[oo.frame_idx] = float(oo.object_score_logits.flatten()[0])
    return maske, skor, sure
```

**Elle çokgenden maske ve MCC**

```
def el_maske(cokgenler, H, W):
    m = np.zeros((H, W), np.uint8)
    for c in cokgenler:
        cv2.fillPoly(m, [np.round(np.array(c)).astype(np.int32)], 1)
    return m.astype(bool)
```

```
def mcc(tp, tn, fp, fn):
    d = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return (tp * tn - fp * fn) / d if d else 0.0
```

**Gerçek çıktı** (`asama-5/kod/cikti/0027_cikti.txt`, olduğu gibi)

```
torch 2.15.0+cu132, cihaz cuda, tohum 0
transformers 5.24.1
```

```
=== 1. Modeller: parametre dağılımı ===
SAM ViT-B (facebook/sam-vit-base): görüntü kodlayıcı 89,670,912; istem kodlayıcı 6,476; maske çözücü 4,058,340; toplam 93,735,728
  çözücü + istem payı: 0.0434; kodlayıcı payı: 0.9566
SAM 2.1 Hiera-T (facebook/sam2.1-hiera-tiny): görüntü kodlayıcı 27,219,136; istem kodlayıcı 6,220; maske çözücü 4,215,109; bellek dikkati 5,922,304; bellek kodlayıcı 1,384,608; nesne işaretçisi izdüşümü 197,376; toplam 38,962,498
  bellek bileşenleri (dikkat + kodlayıcı + işaretçi): 0.1926 pay
  bellek yapılandırması: num_maskmem 7, bellek dikkati katman 4, en çok işaretçi 16, bellek kanalı 64
```

```
=== 2. İstem kodlayıcı: rastgele Fourier konum kodlaması ===
Gauss matrisi G: (2, 128); std 0.937; gömme boyu 2·128 = 256
elle örnek: c = 2·xy-1 = [0.5, -0.5]; c@G = [0.25, -1.0]; 2π·c@G = [1.5708, -6.2832]
  [sin, cos] = [1.0, -0.0, -0.0, 1.0]  (beklenen yaklaşık [1, 0, 0, 1])
nokta (300, 420) 1024 uzayında: sparse gömme (1, 1, 2, 256) (nokta + dolgu); yoğun gömme (1, 256, 64, 64)
  kendi konum_kodla + 'ön plan' gömmesi ile modelin nokta gömmesi: en büyük fark 1.19e-07
  dolgu noktası = not_a_point gömmesi: en büyük fark 0.00e+00
  çekirdek yarı değeri (k = 0.5): ‖Δc‖ = sqrt(ln2 / (2π²σ²)) -> 102.4 piksel (1024 uzayında)
  kosinüs benzerliği (300,420) ~ (304,420): ölçülen 0.9989; çekirdek exp(-2π²σ²‖Δc‖²) = 0.9989
  kosinüs benzerliği (300,420) ~ (340,420): ölçülen 0.8928; çekirdek exp(-2π²σ²‖Δc‖²) = 0.8996
  kosinüs benzerliği (300,420) ~ (500,420): ölçülen -0.0307; çekirdek exp(-2π²σ²‖Δc‖²) = 0.0711
  kosinüs benzerliği (300,420) ~ (900,100): ölçülen -0.1198; çekirdek exp(-2π²σ²‖Δc‖²) = 0.0000
maske istemi 256x256 -> yoğun gömme (1, 256, 64, 64) (iki 2x2 adım-2 evrişim: 4x küçülme, 1x1: kanal 256)
kutu istemi: sparse gömme (1, 1, 2, 256) (2 köşe jetonu)

=== 2b. Eğitim kaybı: en küçük kayıp kuralı (elle örnek) ===
maske 0: sigmoid [0.8808, 0.7311, 0.2689, 0.1192]; odak 0.0122; dice 0.1553; 20·odak + dice = 0.3999; eşiklenmiş IoU 1.0000
maske 1: sigmoid [0.9526, 0.9526, 0.9526, 0.0474]; odak 0.6917; dice 0.1854; 20·odak + dice = 14.0184; eşiklenmiş IoU 0.6667
maske 2: sigmoid [0.5, 0.5, 0.5, 0.5]; odak 0.1733; dice 0.4000; 20·odak + dice = 3.8657; eşiklenmiş IoU 0.0000
en küçük kayıp: maske 0
gradyan normu (maske başına): [0.4323, 0.0, 0.0]  (yalnız maske 0 sıfırdan farklı)
torchvision sigmoid_focal_loss (alpha=-1, gamma=2) ile odak kaybı farkı: 1.86e-09
IoU başlığı: tahmin [0.9, 0.5, 0.3], gerçek IoU [1.0, 0.6667, 0.0]; MSE = 0.0426
```

```
=== 3. Belirsizlik: tek nokta, üç maske ve IoU tahmini (COCO val2017) ===
görüntü 100; her görüntüde en büyük (alan >= 4000) örnek; istem: örnek maskesinin sınırına en uzak iç nokta
ortalama gerçek IoU (COCO örneğiyle): maske 0 0.7239; maske 1 0.4343; maske 2 0.2363
üç maskenin en iyisi (kâhin): 0.7616; en yüksek IoU tahminli maske: 0.4059; tek çıktı kipi (multimask_output=False): 0.3408; 3 nokta + tek çıktı: 0.6392
maske alanı / örnek alanı, ortanca: maske 0 0.941; maske 1 0.440; maske 2 0.160; alan sırası maske 0 >= 1 >= 2 olan görüntü 100 / 100
örnekle IoU >= 0.5 olan maske: 135 / 300; bunlarda IoU tahmini ile gerçek IoU: ortalama |fark| 0.1414, Pearson r 0.0938
örnekle IoU < 0.5 olan maskelerde (başka bir bütün/parça) ortalama IoU tahmini: 0.8264  (tahmin, maskenin kapsadığı nesneye göredir; COCO etiketine göre değil)
en yüksek tahminli maske COCO örneğiyle örtüşmüyor (IoU < 0.5) olan görüntü: 65 / 100; kâhin en iyisi < 0.5: 14 / 100
tahminle seçilen maske dağılımı (0/1/2): [17, 36, 47]; kâhin seçimi (0/1/2): [83, 17, 0]
üç maske arası IoU yayılımı (max - min): ortalama 0.5324; > 0.2 olan görüntü 89 / 100
şekil: 0027_belirsizlik.png (görüntü 5037, yayılım 0.947)
```

```
=== 4. Amortize hız: görüntü kodlayıcı bir kez; istem + çözücü istem başına ===
görüntü gömmesi (1, 256, 64, 64); multimask_output=True: maskeler (1, 1, 3, 256, 256), iou_scores (1, 1, 3); multimask_output=False: maskeler (1, 1, 1, 256, 256), iou_scores (1, 1, 1)
görüntü kodlayıcı (1024x1024, ViT-B, fp32): 109.0 ms / görüntü
istem kodlayıcı + maske çözücü,   1 istem birlikte: 7.63 ms toplam; istem başına 7.634 ms
istem kodlayıcı + maske çözücü,   8 istem birlikte: 13.18 ms toplam; istem başına 1.648 ms
istem kodlayıcı + maske çözücü,  32 istem birlikte: 35.60 ms toplam; istem başına 1.113 ms
istem kodlayıcı + maske çözücü,  64 istem birlikte: 64.21 ms toplam; istem başına 1.003 ms
64 nesne: kodlayıcı bir kez + çözücü = 173.2 ms; her istem için kodlayıcıyı yeniden çalıştırsaydık 7463 ms (amortizasyon kazancı 43.1x)
```

```
=== 5. SAM 2: videoda nokta istemiyle maske yayma (vtest.avi) ===
video: vtest.avi, 150 kare, 768x576; istem: 0. kare, 3 ön plan noktası [(268, 226), (266, 250), (262, 288)] (elle seçildi: soldaki yaya; baş, gövde, bacak)
yayılan kare 150; tepe GPU belleği 4.98 GB
kare başına süre (kodlayıcı + bellek dikkati + çözücü + bellek kodlayıcı, ilk 3 kare hariç): ortalama 123.4 ms, ortanca 122.6 ms (8.1 kare/sn); yalnız görüntü kodlayıcı: 38.5 ms / çağrı
bellek dikkati çağrısı 149; sorgu belirteci (kare) 4096; bellek belirteci: ilk çağrı 4100 (işaretçi belirteci 4), 16 farklı bellek boyu, en çok 28736 (işaretçi belirteci 64)
çapraz dikkat (yalnız QK^T ve AV) en çok: 4096 x 28736 x 256 x 2 x 4 katman = 241.1 GMAC (0.48 TFLOP)
bir bellek karesi: 4096 belirteç x 64 kanal x 4 bayt = 1.00 MiB (+ konum kodlaması aynı boyda)
0. kare: SAM 2 ile SAM 1 (aynı 3 nokta, tek çıktı kipi) maske IoU = 0.9109
elle işaretlenmiş kare: [0, 25, 50, 75, 100, 149] (çokgen sayısı [1, 1, 3, 4, 3, 3]; alan [1826, 1372, 704, 789, 665, 1293] piksel)
  kare   0: SAM 2 alanı  1739; elle alan  1826; IoU 0.8282; hassasiyet 0.9287; duyarlık 0.8844; 0. kare maskesini sabit tutarsak IoU 0.8282
  kare  25: SAM 2 alanı  1352; elle alan  1372; IoU 0.9009; hassasiyet 0.9549; duyarlık 0.9410; 0. kare maskesini sabit tutarsak IoU 0.0000
  kare  50: SAM 2 alanı   631; elle alan   704; IoU 0.7293; hassasiyet 0.8922; duyarlık 0.7997; 0. kare maskesini sabit tutarsak IoU 0.0000
  kare  75: SAM 2 alanı   854; elle alan   789; IoU 0.6921; hassasiyet 0.7869; duyarlık 0.8517; 0. kare maskesini sabit tutarsak IoU 0.0000
  kare 100: SAM 2 alanı   632; elle alan   665; IoU 0.7224; hassasiyet 0.8608; duyarlık 0.8180; 0. kare maskesini sabit tutarsak IoU 0.0000
  kare 149: SAM 2 alanı  1091; elle alan  1293; IoU 0.7401; hassasiyet 0.9294; duyarlık 0.7842; 0. kare maskesini sabit tutarsak IoU 0.0000
elle maskelere karşı ortalama IoU: SAM 2 0.7688; sabit maske taban çizgisi 0.1380
ardışık kare maske IoU: ortalama 0.7873; en küçük 0.1808 (kare 108 -> 109)
maske merkezi adımı (piksel/kare): ortalama 2.95; en büyük 28.59 (kare 109 -> 110)
SAM 2 maske alanı (piksel): ilk 1739, ortanca 788, en küçük 127 (kare 110), en büyük 1780 (kare 2)
nesne-var logiti (object_score_logits): ortalama 7.04; en küçük 1.43 (kare 109); negatif (nesne yok kararı) kare sayısı 0
yalnız gövde noktası (1 nokta) ile SAM 2: 0. kare alanı 1694 (3 nokta: 1739); 3 noktalı iziyle IoU: 0. kare 0.9741, kare ortalaması 0.9811, en küçük 0.8588; kare başına 121.6 ms
şekil: 0027_video.png (kırmızı: SAM 2, camgöbeği çizgi: elle çokgen)
```

```
=== 6. SAM 3: facebook/sam3 kapılı (erişim onayı gerekir; HTTP 401) — BU MAKİNEDE ÇALIŞTIRILMADI ===
eşdeğer boru hattı (SAM 3 DEĞİL): Grounding DINO tiny (metin -> kutu) + SAM 2.1 Hiera-T (kutu -> maske); SAM 3'ün PCS ölçütleri aynı boru hattına uygulanır

=== 6a. Varlık başlığı: p(sorgu eşleşir) = p(kavram var) · p(sorgu eşleşir | kavram var) (SAM 3 §3) ===
kavram var: varlık 0.95; sorgu skorları [0.9, 0.6, 0.2]; çarpım [0.855, 0.57, 0.19]; eşik 0.5 ile kalan: 2; varlık olmadan kalan: 2
kavram yok: varlık 0.05; sorgu skorları [0.7, 0.4, 0.3]; çarpım [0.035, 0.02, 0.015]; eşik 0.5 ile kalan: 0; varlık olmadan kalan: 1
cgF1 elle örnek: TP 40, TN 45, FP 5, FN 10 -> IL_MCC = (40·45 - 5·10) / sqrt(45·50·50·55) = 0.7035; pmF1 0.8; cgF1 = 100 · 0.8 · 0.7035 = 56.28

=== 6b. Boru hattı: kavram = 'person', 'dog', 'bus' (COCO val2017 ilk 300 görüntü) ===
kavram 'person': olumlu görüntü 164, olumsuz 136
  eşik 0.20: TP 164 FN   0 FP  91 TN  45; IL_MCC 0.4613; pmF1 (maske IoU>=0.5) 0.7232; cgF1 = 33.36
  eşik 0.30: TP 163 FN   1 FP  48 TN  88; IL_MCC 0.6985; pmF1 (maske IoU>=0.5) 0.7772; cgF1 = 54.29
  eşik 0.40: TP 160 FN   4 FP  23 TN 113; IL_MCC 0.8231; pmF1 (maske IoU>=0.5) 0.7761; cgF1 = 63.88
  eşik 0.50: TP 150 FN  14 FP   7 TN 129; IL_MCC 0.8603; pmF1 (maske IoU>=0.5) 0.7205; cgF1 = 61.98
kavram 'dog': olumlu görüntü 6, olumsuz 294
  eşik 0.20: TP   6 FN   0 FP  96 TN 198; IL_MCC 0.1990; pmF1 (maske IoU>=0.5) 1.0000; cgF1 = 19.90
  eşik 0.30: TP   6 FN   0 FP  52 TN 242; IL_MCC 0.2918; pmF1 (maske IoU>=0.5) 1.0000; cgF1 = 29.18
  eşik 0.40: TP   6 FN   0 FP  25 TN 269; IL_MCC 0.4208; pmF1 (maske IoU>=0.5) 1.0000; cgF1 = 42.08
  eşik 0.50: TP   6 FN   0 FP  15 TN 279; IL_MCC 0.5207; pmF1 (maske IoU>=0.5) 1.0000; cgF1 = 52.07
kavram 'bus': olumlu görüntü 12, olumsuz 288
  eşik 0.20: TP  12 FN   0 FP 106 TN 182; IL_MCC 0.2535; pmF1 (maske IoU>=0.5) 0.7500; cgF1 = 19.01
  eşik 0.30: TP  12 FN   0 FP  41 TN 247; IL_MCC 0.4407; pmF1 (maske IoU>=0.5) 0.9153; cgF1 = 40.33
  eşik 0.40: TP  11 FN   1 FP  14 TN 274; IL_MCC 0.6155; pmF1 (maske IoU>=0.5) 0.9020; cgF1 = 55.51
  eşik 0.50: TP  11 FN   1 FP   5 TN 283; IL_MCC 0.7843; pmF1 (maske IoU>=0.5) 0.7826; cgF1 = 61.38
gecikme: Grounding DINO tiny 179.4 ms / görüntü; SAM 2 kutu istemi + maske çözücü (görüntü kodlayıcı dahil, <=20 kutu) 49.1 ms / görüntü
makale (SAM 3 §1): tek görüntü, 100+ nesne, H200 GPU: 30 ms (bu makinede doğrulanmadı)
şekil: 0027_kavram.png

tepe GPU belleği (süreç): 5.05 GB
```

**Ne ölçüldü, ne sonuç çıktı.**

- **1. bölüm:** SAM ViT-B 93,7M parametre; görüntü kodlayıcı 89,7M (%95,66), istem kodlayıcı 6476, maske çözücü 4,06M. SAM 2.1 Hiera-T 39,0M; bellek bileşenleri (dikkat 5,92M, kodlayıcı 1,38M, işaretçi izdüşümü 0,20M) toplamın %19,3'ü. Çözücü tarafı iki ailede de ∼ 4M'dir: SAM 2'de eklenen şey çözücü değil, bellektir.
- **2. bölüm:** konum kodlaması elle örnekte [1; 0; 0; 1]; gerçek modelin nokta gömmesiyle fark 1,19·10⁻⁷; dolgu jetonu = `not_a_point` gömmesi (fark 0). *G*'nin standart sapması *σ* = 0,937; çekirdek yarı değeri √(ln 2/(2*π*²*σ*²))·*S*/2 = 102,4 piksel. Ölçülen kosinüs benzerliği çekirdekle uyumlu: 4 piksel için 0,9989 ve 0,9989; 40 piksel için 0,8928 ve 0,8996. 200 piksel için −0,031 ve 0,071: *F* = 128 örneklemin sonlu olmasından gelen sapma (∼ √(1/(2*F*)) = 0,06).
- **2b. bölüm:** elle örnek 2'deki üç aday: kayıp 0,3999; 14,0184; 3,8657; yalnız aday 0 gradyan alır (normlar 0,4323; 0; 0); odak kaybı `torchvision`'la aynı. IoU başlığı MSE = 0,0426.
- **3. bölüm (100 COCO görüntüsü, ViT-B, en büyük örneğin sınıra en uzak iç noktası):** maskelerin COCO örneğiyle ortalama IoU'su 0,7239; 0,4343; 0,2363; alan oranı (maske/örnek) ortancası 0,941; 0,440; 0,160 ve 100 görüntünün hepsinde alan sırası 0 ≥ 1 ≥ 2: HF çıktı sırası "bütün, parça, alt parça"dır. Üçünün en iyisi (kâhin) 0,7616. Tek çıktı kipi 0,3408: tek nokta için tek çıktı belirsizliği çözemez. Üç nokta + tek çıktı 0,6392 (iki ek nokta örneğin içinden rastgele). Üç maske arası IoU yayılımı ortalama 0,5324; 89/100 görüntüde > 0,2: belirsizlik istisna değil kuraldır.
- **IoU başlığı (Şekil 4 ve bu bölüm).** En yüksek IoU tahminli maske ortalama yalnız 0,4059 IoU verir ve 65/100 görüntüde COCO örneğiyle örtüşmez (IoU `< 0,5`); seçimin dağılımı 17/36/47 (kâhin: 83/17/0): başlık küçük parçaları sever. Neden: başlık maskenin *kapsadığı nesneye* göre kaliteyi tahmin eder; örnekle IoU'su `< 0,5` olan maskelerde bile ortalama tahmin 0,8264 (başka bir geçerli bütün ya da parça). COCO etiketiyle örtüşen 135/300 maskede ortalama |tahmin − gerçek| = 0,1414 ve korelasyon düşük (*r* = 0,0938). Başlık "geçerli segment mi" sorusunu yanıtlar, "COCO'nun istediği segment mi" sorusunu değil.
- **4. bölüm:** kodlayıcı 109,0 ms; istem kodlayıcı + çözücü tek istemde 7,63 ms, 64 istem birlikte 64,21 ms (istem başına 1,00 ms). 64 nesne için kodlayıcı bir kez: 173,2 ms; her istemde yeniden: 7463 ms; kazanç 43,1×. Makalenin tarayıcıda CPU'da ∼ 50 ms'lik çözücü sayısı bu GPU sayısıyla doğrudan karşılaştırılamaz.
- **5. bölüm (vtest.avi, 150 kare, 768×576):** SAM 2.1 Hiera-T kare başına 123,4 ms (8,1 kare/sn); yalnız kodlayıcı 38,5 ms. Bellek dikkati: ilk çağrıda 4100 bellek belirteci (4096 + 4), en çok 28 736 (7·4096 + 16·4); Örnek 3'teki hesapla aynı. Çapraz dikkat 241,1 GMAC = 0,48 TFLOP. 0. karede SAM 2 ve SAM 1 (aynı 3 nokta) 0,9109 IoU. Elle çokgenlere karşı IoU: 0,8282 (kare 0), 0,9009 (25), 0,7293 (50), 0,6921 (75), 0,7224 (100), 0,7401 (149); ortalama 0,7688. 0. kare maskesini sabit tutan taban çizgisi 25. kareden sonra 0 (ortalama 0,1380, yalnız 0. kare dolu). Yaya 50.-100. karelerde bir tabelanın ve direğin arkasında; SAM 2 yalnız görünen parçaları izler (Şekil 5) ve elle işaretli görünen parçalarla 0,69-0,74 IoU verir. Elle çokgenin kendi gürültüsü 0. karede görülür: iki yöntemin ortak sınırı 0,83.
- **Örtülme.** Nesne-var logiti hiçbir karede negatif olmadı (en küçüğü 1,43, kare 109). Aynı karelerde maske alanı 127 piksele indi (kare 110; ortanca 788), merkez 28,6 piksel sıçradı ve ardışık IoU 0,1808'e düştü, sonra toparlandı. Bu kısa hatanın nedenini kareleri inceleyerek doğrulamadık; yalnız ölçülen belirtidir: örtülme başlığı "yok" demedi ama çıktı zayıfladı. Tek gövde noktasıyla yayılan iz, üç noktalı izle ortalama 0,9811 IoU: bu videoda belirsizlik video boyunca büyümedi.
- **6. bölüm (SAM 3 eşdeğeri, COCO val2017 ilk 300 görüntü):** "person" (164 olumlu, 136 olumsuz görüntü): eşik 0,20'den 0,50'ye IL\_MCC 0,4613 → 0,8603; pmF1 0,72-0,78; cgF1 en iyi 63,88 (eşik 0,40). "dog" (6 olumlu, 294 olumsuz): IL\_MCC 0,1990 → 0,5207; eşik 0,20'de 96 yanlış pozitif görüntü. "bus" (12 olumlu): IL\_MCC 0,2535 → 0,7843; cgF1 19,01 → 61,38. Nadir kavramda ve düşük eşikte sorun tanımadır, maske kalitesi değil: pmF1 0,75-1,0 sürerken cgF1 çöker. Görüntü düzeyi karar tek bir eşiğe bağlı ve kavrama göre farklı çalışıyor; SAM 3'ün varlık jetonu tam bu eksikliği hedefler. Bu boru hattında varlık jetonu yoktur ve SAM 3'ün gerçek sayıları burada ölçülmedi.
- **Gecikme (6. bölüm):** Grounding DINO tiny 179,4 ms/görüntü; SAM 2 kutu istemi (kodlayıcı dahil, en çok 20 kutu) 49,1 ms/görüntü. Makale SAM 3 için H200'de 100+ nesneli görüntüde 30 ms der; bu makinede doğrulanmadı, donanım farkı büyüktür.

![Tek nokta istemi, üç maske, IoU tahminleri ve COCO örneğiyle gerçek IoU](gorsel/k4-sek-04.png)

*Şekil 4. COCO val2017, görüntü 5037 (üç maske arası IoU yayılımı en büyük olan görüntü, 0,947). Soldan: gerçek örnek ve nokta istemi (kırmızı yıldız); maske 0 bütün otobüs (IoU tahmini 0,76, COCO örneğiyle gerçek IoU 0,95); maske 1 ön cam bölgesi (tahmin 0,93, gerçek 0,20); maske 2 dar bir parça (tahmin 0,49, gerçek 0,00). Maske 1 ve 2 geçerli segmentlerdir, ama COCO'nun "otobüs"üyle örtüşmez; IoU başlığının yüksek tahmini bu yüzden COCO IoU'suyla uyuşmaz.*

![vtest.avi'de SAM 2 maskesi ve elle çokgen, ardışık kare IoU eğrisi, nesne-var logiti](gorsel/k4-sek-05.png)

*Şekil 5. vtest.avi, soldaki yaya; 0. kareye üç nokta verildi. Üst: dört karenin yaya çevresi kırpımı (kırmızı: SAM 2 maskesi; camgöbeği çizgi: elle çokgen; kare 50, 100, 149'da yaya tabelanın ve direğin arkasında). Alt sol: ardışık kare maske IoU (kırmızı), tek nokta ile üç nokta izlerinin IoU'su (yeşil), elle işaretli altı karede SAM 2/elle IoU (siyah nokta). Alt sağ: nesne-var logiti; en düşük 1,43 (kare 109), sıfırın altına inmedi.*

![Metin istemi person ile kutular, SAM 2 maskeleri ve görüntü düzeyi MCC eğrileri](gorsel/k4-sek-06.png)

*Şekil 6. Grounding DINO tiny + SAM 2 boru hattı (SAM 3 eşdeğeri, SAM 3 değil). Sol: "person" istemi, eşik 0,30, NMS sonrası kutular ve skorlar (COCO val2017'de bir maket tren sahnesi). Orta: aynı kutularla SAM 2 maskeleri. Sağ: skor eşiğine göre görüntü düzeyi MCC; üç kavramda da eşik büyüdükçe MCC artıyor, nadir kavramlarda ("dog", "bus") düşük eşikte yanlış pozitif görüntü sayısı baskın.*

### Sık yapılan hatalar

**Hata 1: IoU başlığını COCO doğruluğu sanmak.** Belirti: en yüksek IoU tahminli maskeyi seçip kötü sonuç almak. Ölçülen: seçilen maske ortalama 0,4059 IoU verir; 65/100 görüntüde COCO örneğiyle örtüşmez; seçim 47 kez en küçük maskeye düşer. Neden: başlık maskenin kapsadığı nesneye göre kalite tahmin eder (makale Ek A). Çözüm: hangi düzeyin istendiğini bir istemle belirt (kutu ya da ek nokta), ya da maskeyi alana göre seç (bütün için en büyük maske).

**Hata 2: Tek noktada tek çıktı kipini kullanmak.** Belirti: maske parçalı ya da yanlış nesne. Ölçülen: tek nokta, `multimask_output=False`: 0,3408; aynı nokta, üç çıktı ve kâhin seçimi: 0,7616. Neden: tek çıktı, belirsiz istemde ortalamaya (ya da dördüncü jetona, çok istem için eğitilmiş) gider; makale bu yüzden çok istemde yalnız dördüncü maskeyi döndürür. Çözüm: tek istemde üç çıktıyı al ve seç; çok istemde (≥ 2 nokta) tek çıktıyı kullan.

**Hata 3: Kodlayıcıyı her istemde yeniden çalıştırmak.** Belirti: etkileşimli araç yavaş. Ölçülen: 64 nesne için 7463 ms ve 173,2 ms; fark 43,1×. Neden: kodlayıcı istemden bağımsızdır ve 109,0 ms'dir; çözücü istem başına yaklaşık 1,0 ms. Çözüm: `get_image_embeddings` bir kez; her istemde `image_embeddings=` ile çağır.

**Hata 4: Maskeyi yanlış geometriyle orijinal boyuta taşımak.** Belirti: SAM'ın maskesi görüntüyle kayık. Neden: SAM girdiyi en-boy oranını koruyarak 1024'e yeniden boyutlar ve alta/sağa doldurur; maske logiti dolgulu ızgaradadır (kırp, sonra yükselt: `post_process_masks` `reshaped_input_sizes` ile). SAM 2 video karesini en-boy oranını *korumadan* 1024×1024'e sıkıştırır; maske doğrudan orijinal boyuta yükseltilir (`sam2_izle`). İki kuralı karıştırmak maskeyi kaydırır. Sağlama: 0. karede iki yöntem aynı 3 noktayla 0,9109 IoU verir; iki kural ayrı ayrı doğru uygulanmıştır.

**Hata 5: Örtülmeyi yalnız nesne-var logitine bırakmak.** Belirti: nesne neredeyse kayboldu ama izleyici "var" diyor. Ölçülen: kare 109-110'da maske alanı 127 piksel (ortanca 788), merkez 28,6 piksel sıçradı, ama nesne-var logiti 1,43 (pozitif). Neden: başlık 0 eşiğiyle ikili karar verir; kısmi örtülmede maske zayıflasa bile logit pozitif kalabilir. Çözüm: izleyicide alan, merkez adımı ve ardışık IoU gibi ek sağlama kuralları kullan; kritik kullanımda ek istem ver.

**Hata 6: Kavram istemini tek bir eşikle değerlendirmek.** Belirti: düşük eşikte cgF1 çöker. Ölçülen ("dog", 6 olumlu görüntü): eşik 0,20'de IL\_MCC 0,1990, 96 yanlış pozitif görüntü; 0,50'de 0,5207. Neden: sorgu skoru hem tanımayı hem yerelleştirmeyi taşır; nadir kavramda arka plan sorguları düşük bir skor eşiğini geçer. SAM 3 bu yüzden global varlık jetonu ekler ve skoru çarpar (Örnek 4). Çözüm: değerlendirmede yerelleştirme (pmF1) ile görüntü düzeyi tanımayı (IL\_MCC) ayrı raporla; cgF1 ikisinin çarpımıdır.

**Hata 7: PCS ile PVS'yi karıştırmak.** Belirti: "bütün yayaları" istenirken yalnız bir maske geliyor. Neden: nokta, kutu ve maske istemi (PVS) tek örnek seçer; metin ve örnek istemi (PCS) eşleşen *bütün* örnekleri ve her birinin kimliğini döndürür, sıfır örnek de geçerli cevaptır (SAM 3 §2). Çözüm: görevi seç: tek nesneyi düzeltmek için PVS, nesne kümesi için PCS.

**Hata 8: Bellek bankası maliyetini yok saymak.** Belirti: uzun videoda ya da çok nesnede kare başına süre beklenenden yüksek. Neden: çapraz dikkat 4096×*K* boyutludur; doymuş bankada *K* = 28 736 ve bir blokta 60,3 GMAC (Örnek 3). SAM 2'de her nesnenin kendi masklet'i ve belleği vardır; SAM 3'te maliyet nesne sayısıyla doğrusal artar (makale Sınırlamalar). Çözüm: izlenen nesne sayısını ve bellek uzunluğunu (`num_maskmem`) bütçeye göre seç.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Konum kodlamasında *G* satırları *σ*² = 0,878 varyanslı Gauss, *S* = 1024. Yatay 40 piksel uzaktaki iki noktanın beklenen gömme kosinüs benzerliği *k* = exp(−2*π*²*σ*²‖Δ‖²) nedir (Δ = 2Δ*u*/*S*)?

a) 0,90

b) 0,97

c) 0,95

d) 0,35

**Soru 2.** Üç aday maskenin kayıpları 0,40; 14,02; 3,87. SAM'ın en küçük kayıplı eğitiminde geriye hangi kayıp gider ve kaç aday gradyan alır?

a) Ortalama 6,10; üç aday

b) Toplam 18,29; üç aday

c) 0,40; yalnız aday 0

d) 14,02; yalnız aday 1 (en yanlış olanı düzelt)

**Soru 3.** SAM 2'de doymuş banka: 1 istemli + 6 son kare (her biri 4096 belirteç) ve 16 nesne işaretçisi (her biri 256/64 = 4 belirteç). Çapraz dikkatteki anahtar sayısı *K* nedir?

a) 28 672

b) 28 736

c) 24 576

d) 32 832

**Soru 4.** SAM 3 varlık başlığı: kavram yok; *p*ᵥₐᵣ = 0,05; üç sorgunun skoru (0,7; 0,4; 0,3); eşik 0,5. Kaç örnek döner? Varlık başlığı olmasaydı kaç örnek dönerdi?

a) 1; 1

b) 0; 0

c) 3; 0

d) 0; 1

**Soru 5.** Bir kavramda *TP* = 30, *TN* = 50, *FP* = 10, *FN* = 10; olumlu görüntülerde pmF1 = 0,9. cgF1 nedir?

a) 90,0

b) 58,3

c) 52,5

d) 76,5

### Kendin yap

1. **Konum kodlaması.** `G=[2 0; 0 1]` (*F* = 2), nokta normalleştirilmiş (0,5; 0,75), *S* = 1. Gömmeyi ve normunun karesini bul. **Cevap:**  **c** = 2(0,5; 0,75) − 1 = (0; 0,5). **c***G* = (0·2 + 0,5·0; 0·0 + 0,5·1) = (0; 0,5). 2*π*·(0; 0,5) = (0; *π*). sin = (0; 0), cos = (1; − 1). Gömme (0; 0; 1; − 1). Normun karesi 0 + 0 + 1 + 1 = 2 = *F* (Bölüm 2, adım 5'in ‖*γ*‖² = *F* sonucu).
2. **En küçük kayıp.** *g* = (1, 1, 0); aday A: *z* = (1, 1, −1), aday B: *z* = (1, −1, −1). Yalnız Dice (+1 düzgünleştirmeli) kullan; hangi aday gradyan alır? İkisinin eşiklenmiş IoU'su nedir? **Cevap:**  *σ*(1) = 0,7311, *σ*(−1) = 0,2689. A: *p* = (0,7311; 0,7311; 0,2689); Σ *pg* = 1,4622; Σ *p* = 1,7311; Dice = 1 − (2·1,4622 + 1)/(1,7311 + 2 + 1) = 1 − 3,9244/4,7311 = 0,1705. B: *p* = (0,7311; 0,2689; 0,2689); Σ *pg* = 1,0; Σ *p* = 1,2689; Dice = 1 − 3/4,2689 = 0,2973. min = 0,1705: A gradyan alır. Eşiklenmiş IoU: A tahmin (1, 1, 0): 1,0; B tahmin (1, 0, 0): kesişim 1, birleşim 2: 0,5.
3. **Bellek maliyeti.** `num_maskmem` = 3 (1 istemli + 2 son kare) ve 8 işaretçi olsaydı *K* ve dört bloktaki çapraz dikkat MAC'ı (4096 sorgu, *d* = 256, *QK*ᵀ ve *AV*) ne olurdu? Doymuş banka 241,1 GMAC'a göre oranı nedir? **Cevap:**  *K* = 3·4096 + 8·4 = 12 288 + 32 = 12 320. Bir blokta 2·4096·12 320·256 = 25,84 GMAC; 4 blok 103,35 GMAC. Oran 103,35/241,1 = 0,429. Maliyet *K* ile doğrusal (12 320/28 736 = 0,429); kısa bellek hızlıdır, ama çok kareli bağlam azalır (makale: *N* arttıkça genelde fayda).

## Cevaplar

### Konu 1: Anlamsal bölütleme: FCN, U-Net, DeepLab

#### Önce hatırla

**Soru 1.** Ders 0001 formülü: ⌊(*H* + 2*p* − *d*(*k* − 1) − 1)/*s*⌋ + 1 = ⌊(20 + 4 − 4 − 1)/1⌋ + 1 = 20. Genişletme çekirdeği *d*(*k* − 1) + 1 = 5 noktaya yayar; dolgu *p* = *d*(*k* − 1)/2 = 2 boyu korur. Bu derste DeepLab bu özelliği kullanır.

**Soru 2.** (*n* − 1)*s* − 2*p* + *k* = 2*n* − 2 − 2 + 4 = 2*n*. İleri evrişim *y* = *Mx* bir matris çarpımıdır; transpoze evrişim *M*ᵀ'yi uygular (Ders 0003: bu aynı zamanda evrişimin girdi gradyanıdır). Boy 2*n*, çünkü *M* boyu 2*n*'den *n*'ye indiren evrişimin matrisidir.

**Soru 3.** IoU = |*A* ∩ *B*|/|*A* ∪ *B*|, |*A* ∪ *B*| = 6 + 8 − 4 = 10. IoU = 0,4. Tespitte *A*, *B* kutulardı; burada pikseller kümesidir. Hesap aynıdır.

#### Kendini sına

**Soru 1: b)** Doğru: IoU₀ = 8/(8 + 2 + 1) = 0,7273; IoU₁ = 9/(9 + 1 + 2) = 0,75; ortalama 0,7386. 0,850 piksel doğruluğudur (17/20) ve ortalama anmadır. 0,727 yalnız sınıf 0'ın IoU'su; 0,750 yalnız sınıf 1'inki. Ortalama Dice 0,8496 olurdu (Bölüm 8, Bölüm 7).

**Soru 2: d)** Doğru: *s* | *k* olmalı; *k* = 4, *s* = 2 için *c*(*r*) = ⌈(4 − *r*)/2⌉ = 2 her faz için. *k* = 3, *s* = 2: *c* = 2, 1. *k* = 5, *s* = 2: *c* = 3, 2 (faz 0: ⌈5/2⌉ = 3, faz 1: ⌈4/2⌉ = 2). *k* = 3, *s* = 4: *c*(0) = 1, *c*(1) = 1, *c*(2) = 1, *c*(3) = 0: bazı çıkışlara hiçbir şey düşmez. Bölüm 3, adım 2-4.

**Soru 3: c)** Doğru: RF = 1 + 2(1 + 2 + 4) = 15. Her katman (*k* − 1)*r* = 2*r* ekler. 9 yalnız son katmanın (*r* = 4) kapsamıdır. 13, 1 + 2·6, yani oranlar toplamı yanlış alınmış. 21 ise 1 + 2·10: oran dizisi (1, 2, 7) gibi. Kodun çıktısı da (1, 2, 4) için 15 verir. Bölüm 5, adım 2.

**Soru 4: a)** Doğru: 199,3/64,9 = 3,07. Çözünürlük her kenarda iki kat, hesap dört kat (adım 4): bu yalnız layer3 ve layer4'te olur. Gövde, layer1 ve layer2 aynı kalır; bu yüzden toplam artış 4'ün altındadır. 2 kat, kenar uzunluğuna bakmaktır. 1,5, OS 32'den 16'ya geçişin ölçülen oranıdır (64,9/42,7 = 1,52), sorulan geçiş değil. Bölüm 5, adım 4.

**Soru 5: b)** Doğru: PyTorch `Σ_x w_(ℓ(x))nll_x/Σ_x w_(ℓ(x)) = 3,522/10 = 0,352`. 0,704 piksel sayısına (*N* = 5) bölmektir; yaygın bir beklentidir ama PyTorch böyle yapmaz. 3,522 *sum* kipidir. 1,174, 3,522'yi sınıf sayısına (3) bölmenin sonucudur ve hiçbir tanıma uymaz. Bölüm 6, adım 2.

### Konu 2: Örnek ve panoptik bölütleme: Mask R-CNN ve PQ

#### Önce hatırla

**Soru 1.** RoIPool önce nicemler: round(37,3/16) = round(2,331) = 2. Geri görüntü koordinatına dönüşü 2·16 = 32: kenar 5,3 piksel kayar. RoIAlign nicemlemez: 37,3/16 = 2,331 olduğu gibi kalır ve çevresindeki dört noktadan çift doğrusal örnekleme yapılır. Sınıflandırma küçük kaymaya dayanıklıdır; piksel doğruluklu maske dayanmaz. Bu derste bunu ölçeceğiz.

**Soru 2.** Softmax sınıfları yarıştırır: Σₖ *p*ₖ = 1; bir sınıfın logiti artarsa diğerlerinin olasılığı düşer ve gradyan her kanala akar. Sigmoid her kanalı bağımsız bir "bu sınıf var mı" sorusu yapar; kanallar birbirini etkilemez. Bu derste ikincisi maske başlığında kullanılır.

**Soru 3.** |*p* ∩ *g*| = 8, |*p* ∪ *g*| = 10, IoU = 0,8. Kalabalık GT'de payda birleşim değil tespitin alanıdır (Ders 0014): 8/8 = 1,0. Kalabalık bölgeye düşen her tespit yalancı pozitif sayılmasın diye böyledir. Bu derste aynı kural maskelere de uygulanır.

#### Kendini sına

**Soru 1: c)** Doğru: PQ = 1,4/(2 + 0,5·1 + 0,5·3) = 1,4/4 = 0,35. 0,70 yalnız SQ'dur (1,4/2). 0,50 yalnız RQ'dur (2/4). 0,23, 1,4/6: FP ve FN'yi tam sayıp 1/2 ağırlığını unutmaktır. Bölüm 5, adım 9-10.

**Soru 2: a)** Doğru: IoU = (*w* − *δ*)/(*w* + *δ*) = 40/56 = 0,714. Kayma yalnız kesişimi küçültmez, birleşimi de büyütür. 0,833 = 40/48 birleşimin büyümesini unutur. 0,667 = 32/48 kayma iki kez sayılmış (*δ* = 16) ya da *w* − *s* ile oranlanmıştır. Bölüm 3, adım 2-3.

**Soru 3: b)** Doğru: ∂ℓ/∂*a* = *σ*(0) − 1 = −0,5; ortalama 1/*m*² = 1/784 ile bölünür: −0,5/784 = −6,4×10⁻⁴. −0,5 ortalamayı unutur. −0,018, −0,5/28: *m*² yerine *m* ile bölmedir. 0, diğer sınıf kanallarının (*c* ≠ *k*) gradyanıdır, bu pikselin *k* kanalının değil. Bölüm 2, adım 2-4.

**Soru 4: d)** Doğru: IoU(*p*ᵢ, *g*) = 5/10 = 0,5 her ikisi için; ≥ kuralıyla iki tahmin tek *g*'ye eşleşirdi ve TP/FP/FN kümeleri belirsiz olurdu. Teorem 1'in eşitlik durumu tam budur: IoU toplamı 1'e dayanır. Eşik kesin büyüktür (bu yüzden Şekil 2'de *g*₂-*p*₂ eşleşmez). "Hiçbiri eşleşmezdi" > kuralının sonucudur. İlk gelen mantığı panoptikte yoktur. Birleşim alma, tanımda yok. Bölüm 5, adım 6.

**Soru 5: c)** Doğru: A önce boyanır. B için `ρ=30/100=0,3< 0,5`: atılır. İlk seçenekte *ρ* eşiği yok sayılır. İkinci seçenek artan skor sırasıdır. Dördüncüsü örtüşmeyi korur; panoptik çıktıda her piksel tek etiket alır. Bölüm 6, adım 2-4 ve Örnek 6.

### Konu 3: Mask2Former: maske sınıflandırma ile bölütleme

#### Önce hatırla

**Soru 1.** Maliyet matrisi 3×2. Macar algoritması toplam maliyeti en küçük yapan birebir eşlemeyi seçer: 2 sorgu 2 nesneyle eşleşir, bir sorgu eşleşmez. Eşleşmeyen sorgunun hedefi "nesne yok" sınıfıdır (DETR'in küme kaybı). Birebir eşleme yinelenen tespiti eğitimde cezalandırır; bu yüzden çıkarımda NMS gerekmez (Ders 0019).

**Soru 2.** Tam dikkat her sorgu için bütün *HW* konumu tarar. Deforme dikkatte her sorgu, referans noktası çevresinden yalnız birkaç öğrenilmiş konum örnekler; maliyet sorgu sayısı × örnek sayısı ile orantılıdır, *HW* ile değil. Bu derste piksel çözücü bu bloktur (6 katman, 1/8, 1/16, 1/32 ölçeği).

**Soru 3.** PQ = 1,4/(2 + 0,5 + 0,5) = 0,4667; SQ = 1,4/2 = 0,70; RQ = 2/3 = 0,6667; çarpım 0,70·0,6667 = 0,4667. Bu derste PQ aynı kodla hesaplanır (`pq_istat`).

#### Kendini sına

**Soru 1: b)** Doğru: *ρ* = *e*/(*e* + 19) = 2,718/21,718 = 0,125. 0,05 logit farkını yok sayar (*ρ* yalnız anahtar oranı olurdu). 0,368 = 1/*e* yanlış formül. 0,95 arka plan oranıdır, kütlesi değil. Bölüm 2, adım 4.

**Soru 2: a)** Doğru: Σ *σg* = 1,7; Σ *σ* = 2,0; Σ *g* = 2. 1 − (3,4 + 1)/(2 + 2 + 1) = 1 − 0,88 = 0,12. 0,15, düzgünleştirme sabiti 1'in unutulmasıdır (1 − 3,4/4). 0,85, Σ *σg*/Σ *g* = 1,7/2 oranıdır (duyarlılık), Dice değil. 0,06 0,12'nin yarısı. Bölüm 3, adım 4.

**Soru 3: c)** Doğru: ölçülen PQ 0,5483 → 0,1228. İlk seçenek yanlış: maske hesabı azaltmaz, ek maliyet getirir (213 → 226 GFLOP). İkincisi yanlış: makale bağlamın öz dikkatle toplandığını söyler. NaN, boş maskeli satırın düzeltmesi olmadığında olur, maske kaldırılınca olmaz. Bölüm 5 ve Hata 4.

**Soru 4: d)** Doğru: oran `A_i/A_i^0=0,7< τ_o`: sorgu atılır. İlk seçenek eşiği yok sayar. İkincisi örtüşmeyi korur; panoptikte her piksel tek etiket alır. Üçüncü, yalnız aynı doku sınıfındaki sorgular için geçerlidir. Bölüm 5, adım C ve Örnek 3.

**Soru 5: a)** Doğru: 98304/12544 = 7,84 (375,0 MiB / 47,9 MiB). Makalenin 3× (18 → 6 GB) toplam eğitim belleğidir; logit tensörleri toplamın yalnız bir kısmıdır. Üçüncü seçenek oranı ters yazar. Dördüncüde makale yanlış değil, ölçülen şey farklıdır. Bölüm 4, adım 5.

### Konu 4: SAM, SAM 2 ve SAM 3

#### Önce hatırla

**Soru 1.** 224/16 = 14; 14² = 196 yama; %25 görünür: 49 yama. SAM'ın görüntü kodlayıcısı MAE ile ön eğitilmiş bir ViT'tir (makale §3); ön eğitimde yamaların bir kısmı gizlenir, SAM'ı eğitirken görüntü eksiksiz verilir: 1024/16 = 64, 64² = 4096 belirteç. Yani kodlayıcı pahalıdır ve istemle birlikte değil, görüntüyle bir kez çalıştırılır.

**Soru 2.** Her piksel için 256 çarpma-toplama; 256·256 = 65 536 piksel; toplam 256·65 536 = 16 777 216. SAM çözücüsü de maskeyi böyle üretir: çıktı jetonu bir MLP'den geçer ve yükseltilmiş görüntü gömmesiyle nokta çarpımı yapar (Bölüm 3).

**Soru 3.** Birleşim 12 + 8 − 6 = 14; IoU = 6/14 = 0,4286. Dice = 2·6/(12 + 8) = 0,6. Bu derste IoU hem ölçüt hem de modelin kendi kalite tahminidir (IoU başlığı).

#### Kendini sına

**Soru 1: a)** Doğru: ‖Δ‖ = 2·40/1024 = 0,0781; ‖Δ‖² = 0,006104; üs = 19,739·0,878·0,006104 = 0,1058; `k = e^(−0,1058) = 0,8996 ≈ 0,90` (ölçülen 0,8928). 0,97, Δ'yı 2 ile çarpmamaktır (Δ*u*/*S*). 0,95, üstteki 2*π*² yerine *π*² yazmaktır. 0,35 uzaklığı ∼ 100 piksel gibi okumaktır (*k* = 0,5 uzaklığı 102,4 pikseldir). Bölüm 2, adım 5.

**Soru 2: c)** Doğru: min = 0,40 ve gradyan yalnız kazanan adaya gider (kodda normlar 0,4323; 0; 0). Ortalama (6,10) ve toplam (18,29) belirsizlikte adayları aynı hedefe iter, yani ortalama maskeyi öğretir. Dördüncü seçenek mantığı tersine çevirir. Bölüm 4, adım 2-4 ve Örnek 2.

**Soru 3: b)** Doğru: 7·4096 = 28 672; işaretçiler 16·4 = 64; *K* = 28 736 (kod: en çok 28 736). 28 672 işaretçileri unutur. 24 576 = 6·4096 istemli kareyi unutur. 32 832 = 8·4096 + 64 bir fazla kare sayar. Örnek 3.

**Soru 4: d)** Doğru: çarpım (0,035; 0,020; 0,015), hiçbiri 0,5'i geçmez: 0 örnek. Varlık olmadan 0,7 ≥ 0,5: 1 örnek, yani yanlış pozitif. Birinci ve ikinci seçenek çarpımı ve eşiği yanlış uygular; üçüncü her sorguyu eşiğin üstünde sayar. Bölüm 7, adım 3-4 ve Örnek 4.

**Soru 5: c)** Doğru: IL\\_MCC = (30·50 − 10·10)/√(40·40·60·60) = 1400/2400 = 0,5833; cgF1 = 100·0,9·0,5833 = 52,5. 90,0 yalnız yerelleştirmedir. 58,3 yalnız tanımadır. 76,5 0,9·0,85 gibi yanlış bir ağırlıklandırmadır. Bölüm 7, adım 5 ve Örnek 4.

## Ders özeti

- FCN tam bağlı katmanı 1×1 evrişime çevirir; U-Net atlama bağlantıları kullanır; DeepLab genişletilmiş evrişim ve ASPP ile çıkış adımını korur. Transpoze evrişim dama tahtası deseni üretebilir; çift doğrusal yukarı örnekleme alternatiftir.
- Mask R-CNN RoIAlign üzerine sınıf başına ikili maske tahmin eder. PQ = SQ × RQ'dur; IoU > 0,5 eşleşmesi tektir. Şeyler ve dokular için PQ ayrı raporlanır.
- Mask2Former her sorgu için sınıf ve maske gömmesi üretir; maskeli dikkat çapraz dikkati önceki katmanın ön planıyla sınırlar. Eşleme Macar algoritmasıyla yapılır.
- SAM nokta, kutu ve maske istemi alır, tek görüntü kodlamasını yeniden kullanır. SAM 2 videoyu bellek bankasıyla işler; SAM 3 metin ve örnek görselle kavram bölütler.

## Gezinme

- Önceki ders: Derin Öğrenme 5.6 — Açık sözlüklü tanıma (yakında)
- Sonraki ders: Derin Öğrenme 5.8 — Çoklu nesne takibi, metrik öğrenme ve ReID (yakında)
- Aşama dizini: [Derin Öğrenme 5 — Modern bilgisayarlı görü: dizin](https://rose-omer.github.io/ml-yol-haritasi/asama-5/index.html)
- Kod (depo): [https://github.com/rose-omer/ml-yol-haritasi](https://github.com/rose-omer/ml-yol-haritasi)

## Kaynaklar

Kaynak 1: [Long, Shelhamer, Darrell — Fully Convolutional Networks for Semantic Segmentation, arXiv 1411.4038](https://arxiv.org/abs/1411.4038) — Konu 1: . §3.1 (sınıflandırıcıyı evrişime çevirmek, Şekil 2), §3.3 (yukarı örnekleme geriye evrişimdir), §4 (mean IU), §4.2 (atlama mimarisi FCN-16s ve FCN-8s, Tablo 2). Konu 2: . Maske başının FCN kökeni için (Ders 0024).

Kaynak 2: [Ronneberger, Fischer, Brox — U-Net: Convolutional Networks for Biomedical Image Segmentation, arXiv 1505.04597](https://arxiv.org/abs/1505.04597) — Konu 1: . §2 (mimari, 23 evrişim, kırpma, kaplama stratejisi), §3 (Eş. 1 ve 2: piksel başına softmax-CE ve ağırlık haritası, *w*₀ = 10, *σ* ≈ 5).

Kaynak 3: [Chen ve ark. — Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation (DeepLabv3+), arXiv 1802.02611](https://arxiv.org/abs/1802.02611) — Konu 1: . §3.1 (Eş. 1 genişletilmiş evrişim, çıkış adımı, DeepLabv3 kodlayıcı, ASPP, kod çözücü), Şekil 2 (oranlar 6, 12, 18); özet (test kümesinde %89,0 ve %82,1).

Kaynak 4: [Kirillov ve ark. — Panoptic Segmentation, arXiv 1801.00868](https://arxiv.org/abs/1801.00868) — Konu 1: . §1 (şeyler ve dokular, anlamsal ve örnek bölütleme tanımı). Konu 2: . §3 (görev tanımı, şeyler ve dokular, örtüşme yok), §4.1 (eşleşme ve Teorem 1), §4.2 (Eş. 1 ve 2: PQ, SQ, RQ, void ve grup etiketleri), §4.3 (mevcut ölçütlerle karşılaştırma).

Kaynak 5:  — Konu 1: Ders 0001 (genişletme), 0003 (transpoze evrişim), 0014 (IoU) bu dizinin önceki dersleridir. Sentetik şekil verisi bu derse özgü olarak kodda üretilmiştir; gerçek veri üzerinde sayı yoktur.

Kaynak 6: [He, Gkioxari, Dollár, Girshick — Mask R-CNN, arXiv 1703.06870](https://arxiv.org/abs/1703.06870) — Konu 2: . §3 (maske başlığı, `L = L_cls + L_box + L_(mask)`, sınıf başına sigmoid, RoIAlign ve Şekil 3, ağ mimarisi ve Şekil 4), Tablo 2b (softmax ve sigmoid), Tablo 2c (RoIPool, RoIWarp, RoIAlign), §3 "Training" (pozitif RoI ve maske hedefi).

Kaynak 7: [Cheng ve ark. — Mask2Former, arXiv 2112.01527](https://arxiv.org/abs/2112.01527) — Konu 2: . Panoptik çıktının tek mimariyle üretilmesi için (Ders 0026). Konu 3: . §3.1 (maske sınıflandırma meta mimarisi), §3.2.1 (maskeli dikkat, Eş. 1-3), §3.2.2 (yüksek çözünürlüklü özellikler), §3.2.3 (optimizasyon iyileştirmeleri), §3.3 (nokta örnekleme), §4.1 (piksel çözücü, kayıp ağırlıkları, sonrası işleme), Tablo 1 ve 2 (sonuçlar, fps), Tablo 4a-4d (ablasyonlar), §4.6 (sınırlar), Ek Tablo I, Ek C.2 (maskeli dikkat analizi), Ek Tablo VII başlığı (NMS gerekmez).

Kaynak 8:  — Konu 2: Ders 0014 (IoU, AP değerlendiricisi), 0015 (RoIAlign, Faster R-CNN), 0018 (Macar eşleme) ve 0024 (anlamsal bölütleme) bu dizinin önceki dersleridir. Sentetik panoptik sahneler bu derse özgü olarak kodda üretilmiştir; PQ sayıları sentetik sahnede ve COCO val2017 ilk 300 görüntüsünde (örnek maskelerinden türetilen panoptik gerçek, tek "arka plan" dokusu) hesaplanmıştır, resmî COCO panoptik değerlendirmesi değildir.

Kaynak 9:  — Konu 3: Önceden eğitilmiş ağırlıklar: HF `facebook/mask2former-swin-tiny-coco-panoptic`.

Kaynak 10:  — Konu 3: Ders 0018 (Macar algoritması), 0019 (DETR, deforme dikkat), 0024-0025 (bölütleme ve PQ) bu dizinin önceki dersleridir. PQ sayıları COCO val2017'nin ilk 300 görüntüsünde, örnek maskelerinden türetilen panoptik gerçekle (tek "arka plan" dokusu) hesaplanmıştır; makalenin 133 sınıflı COCO panoptik PQ'su ile doğrudan karşılaştırılamaz. Video uzantısı bu kaynak notunda yoktur; yalnız kavramsal olarak anıldı.

Kaynak 11: [Kirillov ve ark. — Segment Anything (SAM), arXiv 2304.02643](https://arxiv.org/abs/2304.02643) — Konu 4: . §2 (istemle bölütleme görevi), §3 (görüntü kodlayıcı, istem kodlayıcı, maske çözücü, belirsizlik, kayıp), §4 (veri motoru, SA-1B), Ek A (model ayrıntıları, 20: 1 odak/dice, en küçük kayıp), Ek B (otomatik maske süzgeçleri).

Kaynak 12: [Ravi ve ark. — SAM 2: Segment Anything in Images and Videos, arXiv 2408.00714](https://arxiv.org/abs/2408.00714) — Konu 4: . §3 (PVS görevi), §4 (model: bellek dikkati, bellek bankası, nesne işaretçileri, örtülme başlığı), §5 (veri motoru, SA-V), Tablo 9 (bellek boyutu).

Kaynak 13: [Carion ve ark. — SAM 3: Segment Anything with Concepts, arXiv 2511.16719](https://arxiv.org/abs/2511.16719) — Konu 4: . §2 (PCS görevi), §3 (detektör, varlık jetonu, tracker), §5 (SA-Co, pmF1, IL\_MCC, cgF1), Ek C. Bu derste SAM 3 çalıştırılmadı.

Kaynak 14:  — Konu 4: Önceden eğitilmiş ağırlıklar: HF `facebook/sam-vit-base`, `facebook/sam2.1-hiera-tiny` (çalıştırıldı), `facebook/sam3` (kapılı, indirilemedi); Grounding DINO: `IDEA-Research/grounding-dino-tiny` (Ders 0023).

Kaynak 15:  — Konu 4: Ders 0012 (MAE), 0014 (IoU), 0019 (DETR), 0023 (Grounding DINO), 0026 (maske = sorgu gömmesi · piksel gömmesi) bu dizinin önceki dersleridir. Ders 0028-0033 takip konusunu işler. SAM sayıları ViT-B ve Hiera-T ile ölçüldü; makalenin ViT-H ve Hiera-B+/L sayılarıyla doğrudan karşılaştırılamaz.

Takıldığın adımı yorumlara yaz; ders numarasını ve adımı belirt.
