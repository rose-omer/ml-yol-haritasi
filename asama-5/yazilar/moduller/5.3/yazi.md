# Derin Öğrenme 5.3 — Görü transformer'ları ve yorumlama: öz-dikkat, ViT, Swin ve Grad-CAM

Derin Öğrenme Türkçe · Aşama 5 · Ders 5.3 · Okuma süresi: yaklaşık 197 dk

**Bu dersin sonunda:**

- Ölçekli nokta çarpım dikkatini ve çok başlı dikkati yazar, maliyetin belirteç sayısıyla *O*(*N*²) büyüdüğünü gösterir, ViT'in yama gömmesini 16×16 adım 16 evrişimle eşleştirirsin.
- ViT'te sınıf belirteci, konum gömmesi ve ara değerlemesi, ön-normalizasyonlu blok, DeiT reçetesi ve kayıt belirteçlerini açıklar, CNN'e göre tümevarımsal önyargı farkını söylersin.
- Swin'de pencere içi dikkatin maliyetini türetir, kaydırılmış pencere, döngüsel kaydırma, göreli konum sapması ve yama birleştirmeyi açıklar, omurga seçimini doğruluk, gecikme, bellek ve lisansla yaparsın.
- Girdi gradyanı, SmoothGrad, bütünleşik gradyanlar, CAM ve Grad-CAM'i türetir; silme ve ekleme eğrileri ile akıl sağlığı denetimiyle bir haritanın sadakatini sınarsın.
- Dikkati, ViT-Tiny'yi, pencere bölme ve kaydırma maskesini, Grad-CAM'i ve bütünleşik gradyanları PyTorch ile sıfırdan yazar, sonuçları `timm` ve `pytorch-grad-cam` ile karşılaştırırsın.

## Bu derste

- Konu 1: Öz-dikkat ve Vision Transformer
- Konu 2: Swin: pencereli hiyerarşik transformer
- Konu 3: Görü modellerini yorumlama: Grad-CAM ve dikkat haritaları

## Konu 1: Öz-dikkat ve Vision Transformer

### Önce hatırla

Ön koşul: [Ders 0001](0001-evrisim-dolgu-adim-genisletme.html), [Aşama 3, Ders 0007](../../asama-3/lessons/0007-softmax-capraz-entropi-gradyani.html), [Aşama 3, Ders 0017](../../asama-3/lessons/0017-layernorm-groupnorm-rmsnorm.html) ve [0018](../../asama-3/lessons/0018-artik-baglantilar.html). Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 ([Ders 0001](0001-evrisim-dolgu-adim-genisletme.html)): 224×224 girdi, çekirdek *k* = 16, adım *s* = 16, dolgu 0. Çıkış kaç piksel kenarlıdır? Bir girdi pikseli kaç pencereye girer?

**Soru 2.** Soru 2 ([Aşama 3, Ders 0007](../../asama-3/lessons/0007-softmax-capraz-entropi-gradyani.html)): *p* = softmax(*s*). Jacobian ∂*p*/∂*s* nedir? *p* neredeyse tek-sıcak (one-hot) olursa bu Jacobian'a ne olur?

**Soru 3.** Soru 3 ([Aşama 3, Ders 0017](../../asama-3/lessons/0017-layernorm-groupnorm-rmsnorm.html)): (*B*, *N*, *D*) şekilli belirteç tensöründe `nn.LayerNorm(D)` hangi eksen üzerinden ortalama alır? Kaç öğrenilen parametresi vardır?

### Neden gerekli

- **Modern görü modellerinin çoğu transformer'dır.** DINOv2 ve DINOv3 (Ders 0013), MAE (Ders 0012), SAM (Ders 0027), CLIP (Ders 0022) ViT kodlayıcı kullanır. Bu modelleri ince ayarlamak, çözünürlüğünü değiştirmek ya da hatasını ayıklamak için ViT'nin içini bilmen gerekir.
- **Maliyet tahmini.** ViT'de hesap ve bellek belirteç sayısıyla karesel büyür. 224 pikselde çalışan bir model 1024 pikselde 21 kat çok belirteç, yaklaşık 430 kat büyük dikkat matrisi üretir. Güvenlik kamerası görüntüsünü yüksek çözünürlükte işlemeden önce bunu hesaplaman gerekir. Swin (Ders 0009) tam bu sorunu çözer.
- **Çapraz dikkat.** DETR ailesi (Ders 0019-0020) nesne sorgularını görüntü belirteçlerine çapraz dikkatle bağlar. Bu dersin dikkat fonksiyonu orada aynen kullanılır.
- **Çözünürlük değişimi.** Önceden eğitilmiş bir ViT'yi farklı çözünürlükte kullanınca konum gömmesi uyuşmaz. `timm` bunu sessizce ara değerler. Ne yaptığını bilmezsen kendi kodunda şekil hatası alırsın ya da yanlış ara değerleme yaparsın.
- **Dikkat haritalarını yorumlama.** Dikkat haritası (Ders 0010) çoğu zaman köşelere ya da boş arka plana yoğunlaşır. Bu bir hata değildir; kayıt belirteçleri tam bu olgu için önerildi. Olguyu bilmeyen biri haritayı yanlış yorumlar.

### Sezgi

Öz-dikkat (self-attention), bir kümenin her elemanının diğer bütün elemanlara bakıp onlardan ağırlıklı bir özet çıkarmasıdır. Her belirteç (token) üç rol oynar (UDL §12.2, Şekil 12.1):

- **Sorgu (query):** "Ben ne arıyorum?"
- **Anahtar (key):** "Bende ne var?" Sorgu ile anahtarın iç çarpımı bir uyum puanıdır.
- **Değer (value):** "Seçilirsem ne veririm?" Çıkış, değerlerin uyum puanlarıyla ağırlıklı ortalamasıdır.

Ağırlıklar softmax'tan çıkar: negatif değildir ve toplamı 1'dir. Yani her çıkış, değerlerin dışbükey bir birleşimidir. UDL bunu "yönlendirme" (routing) diye anlatır: her çıkış, değerleri farklı oranlarda toplar.

Evrişimle farkı şudur. Evrişimde bir pikselin hangi komşularla birleşeceği *sabittir*: 3×3 pencere, aynı ağırlıklar. Öz-dikkatte birleşme ağırlıkları *girdiye bağlıdır* ve *bütün* belirteçleri kapsar. İlk katmanda bile alıcı alan bütün görüntüdür. Bedeli de buradan gelir: *N* belirteç için *N*² çift puan.

ViT (An Image is Worth 16x16 Words) görüntüyü 16×16 piksellik yamalara böler. Her yama bir "kelime"dir. Yamalar doğrusal bir izdüşümle *D* boyutlu vektörlere çevrilir. Başa öğrenilen bir sınıf belirteci (CLS) eklenir, konum gömmesi toplanır, sonra standart transformer kodlayıcı uygulanır. Sınıf, CLS belirtecinin son hâlinden okunur (Şekil 2).

ViT evrişimin iki varsayımını, yerelliği ve öteleme eşdeğişkenliğini, mimariye gömmez. Bu varsayımları veriden öğrenmesi gerekir. Bu yüzden küçük veride CNN'den kötü, çok büyük veride CNN'den iyidir (Bölüm 11).

### Matematik: adım adım

**Kapsam.** Öz-dikkat burada ViT'nin gerektirdiği kadar anlatılır; bu bir kasıtlı kısa tekrardır. Tam anlatım ve dikkatin geri geçişi [Aşama 7, Ders 0003](../../asama-7/lessons/0003-gomme-ve-olcekli-nokta-carpimi-dikkat.html) ve [Ders 0004](../../asama-7/lessons/0004-cok-basli-dikkat-ve-maskeleme.html)'tedir.

**Gösterim.** Belirteçler satırdır: *X* ∈ ℝᴺˣᴰ, *n*. satır *x*ₙᵀ. Bu, Vaswani ve ark.'nın ve PyTorch'un düzenidir. UDL belirteçleri sütun yazar (*D*×*N*, denklem 12.6-12.8); oradaki her formül buradakinin devriğidir. *N* belirteç sayısı, *D* model genişliği (ViT'nin "hidden size"ı), *h* baş sayısı, *d*ₕ = *D*/*h* baş genişliği, *M* blok sayısı (ViT makalesi *L* yazar; burada *L* kayıptır), *P* yama kenarı, *B* batch boyutu. *C* burada kanal sayısıdır (ViT makalesinin simgesi, *C* = 3); sınıf sayısı simgesiz 1000'dir. Softmax bir matrise satır satır uygulanır. **1** birlerden oluşan sütun vektördür.

#### 1. Sorgu, anahtar, değer izdüşümleri ve şekiller

Üç öğrenilen doğrusal izdüşüm (UDL denklem 12.2, 12.4, 12.6; devrik düzende):

![Formül: Q = XW_Q + \mathbf{1}b_Q^\top,\quad K = XW_K + \mathbf{1}b_K^\top,\quad V = XW_V + \mathbf{1}b_V^\top,](gorsel/k1-form-01.png)

![Formül: W_Q, W_K \in \mathbb{R}^{D\times d_k},\quad W_V \in \mathbb{R}^{D\times d_v},\quad Q, K \in \mathbb{R}^{N\times d_k},\quad V \in \mathbb{R}^{N\times d_v}.](gorsel/k1-form-02.png)

![Türetme kartı: 1. Sorgu, anahtar, değer izdüşümleri ve şekiller](gorsel/k1-tur-01.png)

*Türetme kartı: Sorgu, anahtar, değer izdüşümleri ve şekiller (adımlar numaralı).*

#### 2. Ölçekli iç çarpım dikkati

Vaswani ve ark. §3.2.1, denklem (1):

![Formül: \mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V.](gorsel/k1-form-03.png)

![Türetme kartı: 2. Ölçekli iç çarpım dikkati](gorsel/k1-tur-02.png)

*Türetme kartı: Ölçekli iç çarpım dikkati (adımlar numaralı).*

**√(*d*ₖ) ölçeğinin gerekçesi.** *q* ve *k*'nın bileşenleri bağımsız, ortalaması 0 ve varyansı 1 ise *q*ᵀ*k*'nın varyansı *d*ₖ olur; √(*d*ₖ)'ya bölmek varyansı 1'e çeker ve softmax'ı gradyanı sıfıra yakın doygun bölgeden uzak tutar (Vaswani ve ark. §3.2.1 ve dipnot 4; UDL §12.3.2). Türetmesi [Aşama 7, Ders 0003](../../asama-7/lessons/0003-gomme-ve-olcekli-nokta-carpimi-dikkat.html)'tedir. Kod bu iki sayıyı ölçer: *d*ₖ = 64 için Var(*q*ᵀ*k*) ≈ 64, ölçekten sonra ≈ 1.

#### 3. Konum bilgisi olmadan öz-dikkat sıra değişimine eşdeğişkendir

**Önerme.** `f(X) = softmax((XW_Q)(XW_K)^T/√(d_k))XW_V` olsun (sapmalar **1***b*ᵀ biçimindedir; *P***1** = **1** olduğu için ispatı değiştirmez). Her permütasyon matrisi *P* için *f*(*PX*) = *Pf*(*X*). (UDL §12.3.1 ve Problem 12.3.)

![Türetme kartı: 3. Konum bilgisi olmadan öz-dikkat sıra değişimine eşdeğişkendir](gorsel/k1-tur-03.png)

*Türetme kartı: Konum bilgisi olmadan öz-dikkat sıra değişimine eşdeğişkendir (adımlar numaralı).*

**Sonuç.** Konum bilgisi yoksa öz-dikkat bir "yama torbası" görür: yamaları karıştırmak çıkışı aynı biçimde karıştırır. CLS çıkışı ise hiç değişmez. Görüntünün düzeni ancak konum gömmesiyle girer (Bölüm 9). Kod *f*(*PX*) − *Pf*(*X*) farkını 8,2×10⁻⁸ ölçer.

#### 4. Çok başlı dikkat ve başların birleştirilmesi

Vaswani ve ark. §3.2.2:

![Formül: \mathrm{MultiHead}(X) = \mathrm{Concat}(\mathrm{head}_1, \dots, \mathrm{head}_h)\,W_O,\qquad \mathrm{head}_i = \mathrm{Attention}(XW_Q^{(i)}, XW_K^{(i)}, XW_V^{(i)}),](gorsel/k1-form-04.png)

`W_Q^((i)), W_K^((i)), W_V^((i)) ∈ ℝ^(D×d_h)`, `W_O ∈ ℝ^(hd_h×D)`. ViT'de *d*ₕ = *D*/*h* (ViT Ek A, denklem 5-8; UDL denklem 12.10-12.12).

![Türetme kartı: 4. Çok başlı dikkat ve başların birleştirilmesi](gorsel/k1-tur-04.png)

*Türetme kartı: Çok başlı dikkat ve başların birleştirilmesi (adımlar numaralı).*

![Çok başlı dikkatte tensör şekilleri](gorsel/k1-sek-01.png)

*Şekil 1. Çok başlı dikkatte şekiller. Başlara ayırma yalnız `reshape` ve `permute`'dur. Pahalı kısım yeşil kutudur: her baş için *N*×*N* skor ve dikkat matrisi. "Birleştir" adımı başları yeniden *D* eksenine dizer; `W_O` ile çarpım, baş başına katkıların toplamıdır (Bölüm 4, adım 3).*

#### 5. Çapraz dikkat: sorgu başka diziden gelir

Öz-dikkatte *Q*, *K*, *V* aynı *X*'ten gelir. Çapraz dikkatte (cross-attention) sorgu bir diziden, anahtar ve değer başka bir diziden gelir (Vaswani §3.2.3, "encoder-decoder attention"):

![Formül: Q = YW_Q,\ \ Y \in \mathbb{R}^{N_q\times D};\qquad K = XW_K,\ V = XW_V,\ \ X \in \mathbb{R}^{N_k\times D};\qquad A \in \mathbb{R}^{N_q\times N_k}.](gorsel/k1-form-05.png)

![Türetme kartı: 5. Çapraz dikkat: sorgu başka diziden gelir](gorsel/k1-tur-05.png)

*Türetme kartı: Çapraz dikkat: sorgu başka diziden gelir (adımlar numaralı).*

#### 6. Hesap ve bellek maliyeti: *O*(*N*²)

Bir ViT bloğunun matris çarpımlarını sayalım. *N* belirteç, genişlik *D*, MLP oranı 4. Bir (*a*×*b*)(*b*×*c*) çarpımı *abc* çarpma-toplamadır (MAC); 1 MAC = 2 FLOP.

![Tablo](gorsel/k1-tab-01.png)

![Türetme kartı: 6. Hesap ve bellek maliyeti: O(N²)](gorsel/k1-tur-06.png)

*Türetme kartı: Hesap ve bellek maliyeti: O(N²) (adımlar numaralı).*

#### 7. Yama gömme ve 16×16 adım 16 evrişimle eşdeğerliği

ViT §3.1, denklem (1): görüntü `x ∈ ℝ^(H×W×C)` düzleştirilmiş yamalara bölünür, `x_p ∈ ℝ^(N×(P^2C))`, *N* = *HW*/*P*². Her yama `E ∈ ℝ^((P^2C)×D)` ile izdüşer:

![Formül: z_0 = [x_{\text{class}};\ x_p^1E;\ x_p^2E;\ \cdots;\ x_p^NE] + E_{pos},\qquad E_{pos} \in \mathbb{R}^{(N+1)\times D}.](gorsel/k1-form-06.png)

**Önerme.** *x*ₚⁿ*E* + *b* (*n* = *iW*/*P* + *j* sıralı), çekirdeği *P*×*P*, adımı *P*, dolgusu 0 olan, *C* girişli *D* çıkışlı bir evrişimin (*i*, *j*) konumundaki çıkışıdır.

![Türetme kartı: 7. Yama gömme ve 16×16 adım 16 evrişimle eşdeğerliği](gorsel/k1-tur-07.png)

*Türetme kartı: Yama gömme ve 16×16 adım 16 evrişimle eşdeğerliği (adımlar numaralı).*

Kod: `x.reshape(B, C, H/P, P, W/P, P).permute(0, 2, 4, 1, 3, 5)` yamaları (*c*, *a*, *b*′) sırasında düzleştirir; `W.reshape(D, -1)` aynı sıradadır. Fark 10⁻⁶ mertebesindedir (float32 toplama sırası). Pratikte herkes `Conv2d` kullanır: tek çekirdek, ara kopya yok. ViT'nin "hibrit" modeli aynı izdüşümü CNN öznitelik haritasının 1×1 yamalarına uygular (ViT §3.1).

#### 8. Sınıf belirteci (CLS)

![Türetme kartı: 8. Sınıf belirteci (CLS)](gorsel/k1-tur-08.png)

*Türetme kartı: Sınıf belirteci (CLS) (adımlar numaralı).*

#### 9. Öğrenilen konum gömmesi ve çözünürlük değişince 2B ara değerleme

![Türetme kartı: 9. Öğrenilen konum gömmesi ve çözünürlük değişince 2B ara değerleme](gorsel/k1-tur-09.png)

*Türetme kartı: Öğrenilen konum gömmesi ve çözünürlük değişince 2B ara değerleme (adımlar numaralı).*

#### 10. Ön-normalizasyonlu kodlayıcı bloğu ve MLP oranı 4

ViT denklem (2)-(3), *l* = 1, …, *M*:

![Formül: z'_l = \mathrm{MSA}(\mathrm{LN}(z_{l-1})) + z_{l-1},\qquad z_l = \mathrm{MLP}(\mathrm{LN}(z'_l)) + z'_l.](gorsel/k1-form-07.png)

![Türetme kartı: 10. Ön-normalizasyonlu kodlayıcı bloğu ve MLP oranı 4](gorsel/k1-tur-10.png)

*Türetme kartı: Ön-normalizasyonlu kodlayıcı bloğu ve MLP oranı 4 (adımlar numaralı).*

![Tablo](gorsel/k1-tab-02.png)

"ViT-B/16": Base boy, 16×16 yama. Yama küçüldükçe *N* ∝ 1/*P*² büyür ve model pahalılaşır (ViT §4.1).

![ViT mimarisi: yamalar, yama gömme, CLS ve konum gömmesi, ön-normalizasyonlu bloklar, sınıflandırma](gorsel/k1-sek-02.png)

*Şekil 2. ViT (ViT Şekil 1, denklem 1-4; UDL Şekil 12.17). Yamalar evrişimle gömülür, başa CLS eklenir, konum gömmesi toplanır. Her blok ön-normalizasyonludur: LayerNorm dalın içinde, artık toplamı (⊕) dışındadır. Mavi çizgiler normalizasyona uğramayan artık yoludur.*

#### 11. Tümevarımsal önyargı ve veri ihtiyacı

Tümevarımsal önyargı (inductive bias), modelin veriyi görmeden önce yaptığı varsayımlardır.

![Türetme kartı: 11. Tümevarımsal önyargı ve veri ihtiyacı](gorsel/k1-tur-11.png)

*Türetme kartı: Tümevarımsal önyargı ve veri ihtiyacı (adımlar numaralı).*

#### 12. DeiT eğitim reçetesi ve damıtma belirteci

DeiT (Touvron ve ark. 2021, "Training data-efficient image transformers & distillation through attention"; makale bu aşamanın kaynaklarına indirilmedi, adla anılır) ViT'yi yalnız ImageNet-1k ile eğitilebilir kıldı. İki parçası var:

![Türetme kartı: 12. DeiT eğitim reçetesi ve damıtma belirteci](gorsel/k1-tur-12.png)

*Türetme kartı: DeiT eğitim reçetesi ve damıtma belirteci (adımlar numaralı).*

#### 13. Kayıt belirteçleri ve dikkat haritasındaki aykırı belirteçler

![Türetme kartı: 13. Kayıt belirteçleri ve dikkat haritasındaki aykırı belirteçler](gorsel/k1-tur-13.png)

*Türetme kartı: Kayıt belirteçleri ve dikkat haritasındaki aykırı belirteçler (adımlar numaralı).*

### Elle örnek

#### Örnek 1: üç belirteçte ölçekli iç çarpım dikkati

*N* = 3, *D* = 2, *d*ₖ = 4 (√(*d*ₖ) = 2, bölme temiz çıksın diye), *d*ᵥ = 2. Sapma yok.

![Formül: X = \begin{pmatrix}1&0\\0&1\\1&1\end{pmatrix},\quad W_Q = \begin{pmatrix}1&0&1&0\\0&1&0&1\end{pmatrix},\quad W_K = \begin{pmatrix}2&0&0&0\\0&0&0&2\end{pmatrix},\quad W_V = \begin{pmatrix}1&0\\0&2\end{pmatrix}.](gorsel/k1-form-08.png)

![Türetme kartı: Örnek 1: üç belirteçte ölçekli iç çarpım dikkati](gorsel/k1-tur-14.png)

*Türetme kartı: Örnek 1: üç belirteçte ölçekli iç çarpım dikkati (adımlar numaralı).*

Kod (bölüm 1) aynı sayıları verir; `F.scaled_dot_product_attention` ile fark 2,2×10⁻¹⁶ (float64).

![Elle örnekte skor, dikkat ve çıkış matrisleri](gorsel/k1-sek-03.png)

*Şekil 3. Örnek 1'in skor, dikkat ve çıkış matrisleri (dört basamağa yuvarlanmış). Softmax satır satır alınır: *i*. satır, *i*. sorgunun üç değeri hangi oranla topladığıdır. Her çıkış satırı, *V*'nin satırlarının dışbükey birleşimidir.*

#### Örnek 2: ViT-Tiny'nin parametre sayısı

*D* = 192, *M* = 12, *h* = 3, *P* = 16, *C* = 3, 224 piksel (*N* = 196), 1000 sınıf.

![Türetme kartı: Örnek 2: ViT-Tiny'nin parametre sayısı](gorsel/k1-tur-15.png)

*Türetme kartı: Örnek 2: ViT-Tiny'nin parametre sayısı (adımlar numaralı).*

#### Örnek 3: ViT-Tiny'nin FLOP'u ve karesel terimin payı

![Türetme kartı: Örnek 3: ViT-Tiny'nin FLOP'u ve karesel terimin payı](gorsel/k1-tur-16.png)

*Türetme kartı: Örnek 3: ViT-Tiny'nin FLOP'u ve karesel terimin payı (adımlar numaralı).*

#### Örnek 4: konum gömmesinin yeni şekli

224 → 384: ızgara 14 → 24. Eski *E*ₚₒₛ: (1, 197, 192). CLS satırı (1, 1, 192) aynen kalır. Izgara kısmı (1, 196, 192) → (1, 14, 14, 192) → (1, 192, 14, 14) (kanal önde, `F.interpolate`'in istediği düzen) → (1, 192, 24, 24) → (1, 576, 192). Birleşim: (1, 577, 192). Parametre sayısı 37 824'ten 110 784'e çıkar; diğer bütün ağırlıklar aynı kalır, çünkü hiçbiri *N*'ye bağlı değildir (Bölüm 1, adım 1).

### Kod: sıfırdan ve doğrulama

Dosya: `asama-5/kod/0008_oz_dikkat_vit.py`. Çalıştırma (GPU kilidi ve bellek kapısıyla): `asama-5\.venv-gpu\Scripts\python.exe araclar\gpu_calistir.py asama-5\.venv-gpu\Scripts\python.exe asama-5\kod\0008_oz_dikkat_vit.py`. Ortam: Python 3.12.10, PyTorch 2.15.0+cu132, timm 1.0.31, NumPy 2.5.4, OpenCV 5.1.0, Matplotlib 3.11.2; GPU RTX 5070 Ti. Tohum sabit (`torch.manual_seed`). Sayısal karşılaştırmalar CPU'da float32 ile yapılır; GPU yalnız bellek ölçümünde (float16) ve DINOv2 çıkarımında (float32, TF32 kapalı) kullanılır. İlk çalıştırmada üç ağırlık indirilir: `vit_tiny_patch16_224.augreg_in21k_ft_in1k`, `vit_base_patch14_dinov2.lvd142m`, `vit_base_patch14_reg4_dinov2.lvd142m` (timm'in Hugging Face resmî deposu; önbellek `asama-5/agirlik/hf`). DINOv2 ağırlıkları Apache-2.0, augreg ViT ağırlıkları Apache-2.0 lisanslıdır. Görüntüler `asama-4/veri/opencv/` örnekleridir; ortadan kare kırpılıp küçültülür.

**Fonksiyonlar ve sınıflar.**

- `dikkat(q, k, v, maske)`: Bölüm 2'nin üç adımı. Son iki eksen (*N*, *d*); önündeki bütün eksenler (batch, baş) yayınla (broadcast) işlenir. Bu yüzden aynı fonksiyon tek başta da çok başta da çalışır. Maske `True` olan skoru −∞ yapar; softmax sonra orada 0 verir.
- `Dikkat(D, h)`: çok başlı dikkat. `qkv` tek `Linear(D, 3D)`; çıkış `reshape(B, N, 3, h, d_h).permute(2, 0, 3, 1, 4)` ile (3, *B*, *h*, *N*, *d*ₕ)'ye döner (Şekil 1). `kv` verilirse ağırlık `chunk(3)` ile `W_Q, W_K, W_V`'ye bölünür; sorgu `x`'ten, anahtar ve değer `kv`'den hesaplanır (Bölüm 5). Adlar `timm`'in `Attention` sınıfıyla aynıdır.
- `Mlp`, `Blok`: Bölüm 10'un iki denklemi. `Blok.forward` dikkat ağırlıklarını isteğe bağlı bir listeye ekler (dikkat haritası için).
- `PatchEmbed`: `Conv2d(C, D, P, stride=P)`, sonra `flatten(2).transpose(1, 2)`: (*B*, *D*, 14, 14) → (*B*, 196, *D*). Sıra satır öncelikli: *n* = 14*i* + *j*.
- `ViT`: denklem (1)-(4). CLS `expand` ile batch'e yayılır (kopya yok), `cat` ile başa eklenir, `pos_embed` toplanır. Modül adları `timm`'in `VisionTransformer`'ıyla aynıdır; bu yüzden `load_state_dict(strict=True)` önceden eğitilmiş ağırlıkları doğrudan yükler.
- `konum_ara_deger`: Bölüm 9'un (a)-(d) adımları. `antialias=True`, `timm`'in `resample_abs_pos_embed` varsayılanıyla aynıdır (Hata 5).
- `vit_flop`: Bölüm 6'nın formülü. `FlopCounterMode` yalnız matris çarpımı ve evrişim FLOP'unu sayar; formül de yalnız bunları sayar.
- `son_blok`: `timm` modelinin son bloğuna kanca (hook) takar; LayerNorm çıkışından `qkv` ile dikkat ağırlıklarını yeniden hesaplar (timm, kaynaşık çekirdek kullandığı için ağırlıkları döndürmez).

**Bölümler ve eşikler.**

1. Elle örnek, float64; sdpa ile fark.
2. `dikkat` ↔ `F.scaled_dot_product_attention` ((2, 3, 197, 64), float32, eşik 10⁻⁵) ve nedensel maske; `Dikkat` ↔ `nn.MultiheadAttention` (aynı ağırlıklar, eşik 10⁻⁵); concat ile baş başına toplam; çapraz dikkat; permütasyon; √(*d*ₖ).
3. FLOP formülü ↔ `FlopCounterMode` (eşik: fark 0); GPU'da saf dikkat ve sdpa belleği, log-log eğim.
4. Düzleştir + doğrusal ↔ `Conv2d` (eşik 10⁻⁴); 16 ve 8 piksel kaydırma.
5. Parametre dökümü, formül ↔ ölçüm, toplam ↔ `timm`; ağırlık yükleme ve logit farkı (eşik 10⁻⁴).
6. Ara değerleme ↔ `resample_abs_pos_embed`; 384'te benim model ↔ `timm(img_size=384)`.
7. Dikkat haritası ve mesafe (PNG).
8. DeiT parametre farkı ve iki başlığın ortalaması.
9. DINOv2 ViT-B/14 kayıtsız ve kayıtlı: aykırı yama sayısı (norm > 2× medyan), CLS dikkat payları (PNG).

```
"""Ders 0008 — Öz-dikkat ve Vision Transformer.

Bölümler:
  1. Elle örnek: 3 belirteç, d_k = 4; Q, K, V, skor, softmax, çıkış; F.scaled_dot_product_attention ile
  2. Tek başlı ve çok başlı dikkat sıfırdan: sdpa ve nn.MultiheadAttention ile; başların birleşimi;
     çapraz dikkat; sıra değişimine eşdeğişkenlik; sqrt(d_k) ölçeğinin sayısal etkisi
  3. Maliyet: FLOP formülü 24ND^2 + 4N^2D ile FlopCounterMode; GPU'da N x N matrisin belleği (sdpa ile)
  4. Yama gömme: düzleştir + doğrusal katman = 16x16 adım 16 evrişim; öteleme denetimi
  5. ViT-Tiny sıfırdan: parametre dökümü, 12D^2 + 13D formülü, timm ile sayı ve çıktı karşılaştırması
  6. Konum gömmesi 2B ara değerleme: 14x14 -> 24x24, timm ile; 384 piksel çıkarım
  7. Dikkat haritası ve ortalama dikkat mesafesi (PNG)
  8. DeiT damıtma belirteci: parametre farkı ve çıkarımda iki başlığın ortalaması
  9. Kayıt belirteçleri: DINOv2 ViT-B/14 kayıtsız ve 4 kayıtlı; aykırı norm ve CLS dikkati (PNG)
GPU bölümleri gpu_calistir.py ile çalışır. Tohum sabit. Ağırlıklar asama-5/agirlik/hf altına iner.
"""
import os
import statistics
import warnings
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]                       # asama-5
os.environ.setdefault("HF_HOME", str(KOK / "agirlik" / "hf"))  # ağırlık önbelleği git dışında
warnings.filterwarnings("ignore")                               # Windows symlink uyarısı

import cv2
import matplotlib
matplotlib.use("Agg")                                           # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.data import ImageNetInfo
from timm.layers import resample_abs_pos_embed
from torch.utils.flop_counter import FlopCounterMode

CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
GORUNTU = KOK.parent / "asama-4" / "veri" / "opencv"
torch.manual_seed(0)
torch.backends.cudnn.allow_tf32 = False                         # GPU'da tam float32 evrişim
torch.backends.cuda.matmul.allow_tf32 = False
torch.set_printoptions(precision=4, sci_mode=False)


def say(model):
    """Modeldeki öğrenilen parametre sayısı."""
    return sum(p.numel() for p in model.parameters())


def maks_fark(a, b):
    """İki tensörün en büyük mutlak farkı (float)."""
    return (a - b).abs().max().item()


def goruntu_yukle(ad, S, mean, std):
    """BGR dosyayı oku, ortadan kare kırp, S x S'ye küçült, normalleştir; (1,3,S,S) ve RGB uint8 döndür."""
    img = cv2.imread(str(GORUNTU / ad))[:, :, ::-1]             # BGR -> RGB
    h, w = img.shape[:2]
    m = min(h, w)
    y0, x0 = (h - m) // 2, (w - m) // 2
    img = img[y0:y0 + m, x0:x0 + m]                             # orta kare
    img = cv2.resize(img, (S, S), interpolation=cv2.INTER_AREA)
    x = (img.astype(np.float32) / 255 - np.array(mean, np.float32)) / np.array(std, np.float32)
    return torch.from_numpy(x).permute(2, 0, 1)[None].contiguous(), img


# ---------------------------------------------------------------------------
# 1. Elle örnek
# ---------------------------------------------------------------------------
print("=== 1. Elle örnek: 3 belirteç, D = 2, d_k = 4, d_v = 2 ===")
X = torch.tensor([[1., 0.], [0., 1.], [1., 1.]], dtype=torch.float64)       # (N=3, D=2)
W_Q = torch.tensor([[1., 0., 1., 0.], [0., 1., 0., 1.]], dtype=torch.float64)  # (D, d_k)
W_K = torch.tensor([[2., 0., 0., 0.], [0., 0., 0., 2.]], dtype=torch.float64)  # (D, d_k)
W_V = torch.tensor([[1., 0.], [0., 2.]], dtype=torch.float64)                  # (D, d_v)
Q, K, V = X @ W_Q, X @ W_K, X @ W_V
print("Q =\n", Q.numpy(), "\nK =\n", K.numpy(), "\nV =\n", V.numpy())
S_ham = Q @ K.T                                                 # (3,3) iç çarpımlar
S = S_ham / (Q.shape[-1] ** 0.5)                                # sqrt(4) = 2'ye böl
A = torch.softmax(S, dim=-1)                                    # satır başına softmax
O = A @ V
print("QK^T =\n", S_ham.numpy(), "\nS = QK^T / 2 =\n", S.numpy())
print("A = softmax(S) (satır toplamları", A.sum(-1).numpy(), ") =\n", A.numpy().round(5))
print("O = A V =\n", O.numpy().round(5))
O_sdpa = F.scaled_dot_product_attention(Q[None], K[None], V[None])[0]
print(f"sdpa ile en büyük fark: {maks_fark(O, O_sdpa):.2e}")
A_olceksiz = torch.softmax(S_ham, dim=-1)
print("ölçeksiz 3. satır:", A_olceksiz[2].numpy().round(5), " ölçekli 3. satır:", A[2].numpy().round(5))


# ---------------------------------------------------------------------------
# 2. Tek başlı ve çok başlı dikkat sıfırdan
# ---------------------------------------------------------------------------
def dikkat(q, k, v, maske=None):
    """Ölçekli iç çarpım dikkati. q: (..., Nq, d_k), k: (..., Nk, d_k), v: (..., Nk, d_v).
    maske: True olan konumlar -inf alır (dikkat edilmez). Çıkış ve dikkat ağırlıkları döner."""
    s = q @ k.transpose(-2, -1) / (q.shape[-1] ** 0.5)        # (..., Nq, Nk)
    if maske is not None:
        s = s.masked_fill(maske, float("-inf"))
    a = s.softmax(dim=-1)                                       # son eksen anahtarlar: satır toplamı 1
    return a @ v, a                                             # (..., Nq, d_v)


class Dikkat(nn.Module):
    """Çok başlı öz-dikkat. Adlar timm Attention ile aynı (qkv, proj): ağırlıklar doğrudan yüklenir."""
    def __init__(self, D, h):
        super().__init__()
        assert D % h == 0
        self.h, self.dh = h, D // h
        self.qkv = nn.Linear(D, 3 * D)                          # W_Q, W_K, W_V yan yana: (3D, D)
        self.proj = nn.Linear(D, D)                             # W_O

    def forward(self, x, kv=None, agirlik_don=False):
        """x: (B, Nq, D). kv verilirse anahtar ve değer kv'den gelir (çapraz dikkat)."""
        B, Nq, D = x.shape
        if kv is None:                                          # öz-dikkat: üçü de x'ten
            q, k, v = self.qkv(x).reshape(B, Nq, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        else:                                                   # çapraz dikkat: q x'ten, k ve v kv'den
            Wq, Wk, Wv = self.qkv.weight.chunk(3, 0)
            bq, bk, bv = self.qkv.bias.chunk(3, 0)
            Nk = kv.shape[1]
            q = F.linear(x, Wq, bq).reshape(B, Nq, self.h, self.dh).transpose(1, 2)
            k = F.linear(kv, Wk, bk).reshape(B, Nk, self.h, self.dh).transpose(1, 2)
            v = F.linear(kv, Wv, bv).reshape(B, Nk, self.h, self.dh).transpose(1, 2)
        o, a = dikkat(q, k, v)                                  # (B, h, Nq, dh), (B, h, Nq, Nk)
        o = o.transpose(1, 2).reshape(B, Nq, D)                 # başları birleştir (concat)
        o = self.proj(o)
        return (o, a) if agirlik_don else o


print("\n=== 2. Tek başlı ve çok başlı dikkat sıfırdan (float32, CPU) ===")
torch.manual_seed(0)
q, k, v = torch.randn(3, 2, 3, 197, 64).unbind(0)               # (B=2, h=3, N=197, d=64)
o_ben, _ = dikkat(q, k, v)
o_sdpa = F.scaled_dot_product_attention(q, k, v)
print(f"tek baş (h eksenli) dikkat vs sdpa: en büyük fark {maks_fark(o_ben, o_sdpa):.2e}  eşik 1e-5  "
      f"{'GEÇTİ' if maks_fark(o_ben, o_sdpa) < 1e-5 else 'KALDI'}")
maske = torch.ones(197, 197, dtype=torch.bool).triu(1)          # nedensel maske: geleceğe bakma
o_m, _ = dikkat(q, k, v, maske)
o_ms = F.scaled_dot_product_attention(q, k, v, is_causal=True)
print(f"nedensel maskeli dikkat vs sdpa(is_causal=True): {maks_fark(o_m, o_ms):.2e}")

D, h = 192, 3
benim = Dikkat(D, h)
torch_mha = nn.MultiheadAttention(D, h, batch_first=True)
with torch.no_grad():                                           # aynı ağırlıklar: in_proj = [W_Q; W_K; W_V]
    torch_mha.in_proj_weight.copy_(benim.qkv.weight)
    torch_mha.in_proj_bias.copy_(benim.qkv.bias)
    torch_mha.out_proj.weight.copy_(benim.proj.weight)
    torch_mha.out_proj.bias.copy_(benim.proj.bias)
x = torch.randn(2, 197, D)
with torch.no_grad():
    o1, a1 = benim(x, agirlik_don=True)
    o2, a2 = torch_mha(x, x, x, need_weights=True, average_attn_weights=False)
print(f"çok başlı (D=192, h=3) vs nn.MultiheadAttention: çıkış farkı {maks_fark(o1, o2):.2e}, "
      f"ağırlık farkı {maks_fark(a1, a2):.2e}  eşik 1e-5")
print("şekiller: qkv ağırlığı", tuple(benim.qkv.weight.shape), "dikkat ağırlığı", tuple(a1.shape),
      "çıkış", tuple(o1.shape))

# Başların birleşimi: concat(head_1..head_h) W_O^T = sum_i head_i W_O[:, dilim_i]^T
with torch.no_grad():
    qq, kk, vv = benim.qkv(x).reshape(2, 197, 3, h, D // h).permute(2, 0, 3, 1, 4)
    basl, _ = dikkat(qq, kk, vv)                                # (2, 3, 197, 64)
    birlesik = basl.transpose(1, 2).reshape(2, 197, D) @ benim.proj.weight.T
    toplam = sum(basl[:, i] @ benim.proj.weight[:, i * 64:(i + 1) * 64].T for i in range(h))
print(f"concat sonra W_O  vs  baş başına W_O dilimi toplamı: {maks_fark(birlesik, toplam):.2e}")

# Çapraz dikkat: sorgu başka diziden
torch.manual_seed(1)
sorgu = torch.randn(2, 5, D)                                    # 5 sorgu (DETR'deki nesne sorguları gibi)
bellek = torch.randn(2, 7, D)                                   # 7 belirteçlik kodlayıcı çıkışı
with torch.no_grad():
    c1, ca = benim(sorgu, kv=bellek, agirlik_don=True)
    c2, _ = torch_mha(sorgu, bellek, bellek)
print(f"çapraz dikkat (Nq=5, Nk=7) vs nn.MultiheadAttention: {maks_fark(c1, c2):.2e}; "
      f"ağırlık şekli {tuple(ca.shape)}, çıkış şekli {tuple(c1.shape)}")

# Sıra değişimine eşdeğişkenlik: konum bilgisi yoksa girdiyi karıştırmak çıkışı aynı biçimde karıştırır
perm = torch.randperm(197)
with torch.no_grad():
    fark_perm = maks_fark(benim(x[:, perm]), benim(x)[:, perm])
print(f"f(P x) - P f(x): {fark_perm:.2e}  (eşdeğişken)")

# sqrt(d_k): bağımsız N(0,1) bileşenlerde q.k varyansı d_k
torch.manual_seed(2)
dk = 64
qv, kv_ = torch.randn(2, 100000, dk).unbind(0)
ic = (qv * kv_).sum(-1)
print(f"d_k = {dk}: Var(q.k) = {ic.var().item():.2f}, Var(q.k / sqrt(d_k)) = {(ic / dk ** 0.5).var().item():.3f}")
qs = torch.randn(200, 197, dk)                                  # 200 kez 197 sorgu
ks = torch.randn(197, dk)                                       # 197 anahtar
s_ham = qs @ ks.T                                               # (200, 197, 197) ölçeksiz skor
en_buyuk_ham = s_ham.softmax(-1).amax(-1).mean().item()
en_buyuk_olc = (s_ham / dk ** 0.5).softmax(-1).amax(-1).mean().item()
print(f"N = 197 rastgele belirteçte satırın en büyük softmax ağırlığı (ortalama): ölçeksiz {en_buyuk_ham:.3f}, "
      f"ölçekli {en_buyuk_olc:.3f}, düzgün dağılım 1/197 = {1 / 197:.4f}")


# ---------------------------------------------------------------------------
# 5'ten önce gerekli: ViT-Tiny sıfırdan (3. bölüm FLOP sayımında kullanılır)
# ---------------------------------------------------------------------------
class Mlp(nn.Module):
    """Belirteç başına iki katmanlı ağ: D -> oran*D -> D, arada GELU."""
    def __init__(self, D, oran=4):
        super().__init__()
        self.fc1 = nn.Linear(D, oran * D)
        self.act = nn.GELU()                                    # tam GELU (erf), timm ile aynı
        self.fc2 = nn.Linear(oran * D, D)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class Blok(nn.Module):
    """Ön-normalizasyonlu kodlayıcı bloğu (ViT denklem 2-3)."""
    def __init__(self, D, h, oran=4):
        super().__init__()
        self.norm1 = nn.LayerNorm(D, eps=1e-6)
        self.attn = Dikkat(D, h)
        self.norm2 = nn.LayerNorm(D, eps=1e-6)
        self.mlp = Mlp(D, oran)

    def forward(self, z, kayit=None):
        y, a = self.attn(self.norm1(z), agirlik_don=True)      # z' = MSA(LN(z)) + z
        z = z + y
        z = z + self.mlp(self.norm2(z))                         # z = MLP(LN(z')) + z'
        if kayit is not None:
            kayit.append(a)
        return z


class PatchEmbed(nn.Module):
    """Yama gömme: P x P adım P evrişim (yama başına doğrusal izdüşüm ile eşdeğer, 4. bölüm)."""
    def __init__(self, P, C, D):
        super().__init__()
        self.proj = nn.Conv2d(C, D, kernel_size=P, stride=P)

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)          # (B,D,H/P,W/P) -> (B,N,D)


class ViT(nn.Module):
    """Vision Transformer (ViT denklem 1-4). Adlar timm VisionTransformer ile aynı."""
    def __init__(self, img=224, P=16, C=3, D=192, M=12, h=3, oran=4, sinif=1000):
        super().__init__()
        self.P, self.izgara = P, img // P
        N = self.izgara ** 2
        self.patch_embed = PatchEmbed(P, C, D)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, D))
        self.pos_embed = nn.Parameter(torch.randn(1, N + 1, D) * 0.02)
        self.blocks = nn.ModuleList([Blok(D, h, oran) for _ in range(M)])
        self.norm = nn.LayerNorm(D, eps=1e-6)
        self.head = nn.Linear(D, sinif)

    def forward(self, x, kayit=None):
        z = self.patch_embed(x)                                 # (B, N, D)
        cls = self.cls_token.expand(z.shape[0], -1, -1)         # (B, 1, D)
        z = torch.cat([cls, z], dim=1) + self.pos_embed         # z_0 (denklem 1)
        for blok in self.blocks:
            z = blok(z, kayit)
        z = self.norm(z)                                        # y = LN(z_M^0) (denklem 4)
        return self.head(z[:, 0])                               # sınıf belirtecinden logit


def konum_ara_deger(pos, yeni, eski, onek=1):
    """Öğrenilen konum gömmesini (1, onek + eski^2, D) -> (1, onek + yeni^2, D) bicubic ara değerleme."""
    pre, izg = pos[:, :onek], pos[:, onek:]                     # CLS konumu ayrı; ızgara kısmı
    D = pos.shape[-1]
    izg = izg.reshape(1, eski, eski, D).permute(0, 3, 1, 2)     # (1, D, eski, eski): 2B harita
    izg = F.interpolate(izg, size=(yeni, yeni), mode="bicubic", align_corners=False, antialias=True)
    izg = izg.permute(0, 2, 3, 1).reshape(1, yeni * yeni, D)
    return torch.cat([pre, izg], dim=1)


# ---------------------------------------------------------------------------
# 3. Maliyet
# ---------------------------------------------------------------------------
print("\n=== 3. Maliyet: FLOP formülü ve N x N belleği ===")


def vit_flop(N, D, M, P=16, C=3, sinif=1000):
    """Matris çarpımı FLOP'u (1 çarpma-toplama = 2 FLOP). Blok: 24ND^2 + 4N^2D."""
    blok = 24 * N * D * D + 4 * N * N * D
    yama = 2 * (N - 1) * (C * P * P) * D
    return M * blok + yama + 2 * D * sinif, M * 4 * N * N * D


for S in (224, 384):
    model = ViT(img=S).eval()
    N = (S // 16) ** 2 + 1
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        model(torch.zeros(1, 3, S, S))
    olcum = fc.get_total_flops()
    formul, karesel = vit_flop(N, 192, 12)
    print(f"ViT-Tiny {S}x{S}: N = {N}, FlopCounterMode {olcum:,} FLOP, formül {formul:,} FLOP, "
          f"fark {olcum - formul}; N^2 teriminin payı {karesel / formul:.3f}, N/(6D+N) = {N / (6 * 192 + N):.3f}")

cozunurluk = [224, 448, 672, 896, 1120, 1344, 1792]
bellek_saf, bellek_sdpa, sure_saf, sure_sdpa, Nler = [], [], [], [], []
if torch.cuda.is_available():
    dev = torch.device("cuda")
    print("GPU:", torch.cuda.get_device_name(0), "| B = 1, h = 3, d = 64, float16")

    def olc(fn, q, k, v):
        with torch.no_grad():
            fn(q, k, v)                                         # ısınma: cuBLAS çalışma alanı tabana girsin
        torch.cuda.synchronize()
        taban = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            fn(q, k, v)
        torch.cuda.synchronize()
        tepe = torch.cuda.max_memory_allocated() - taban        # q, k, v dışındaki ek bellek
        sureler = []
        for _ in range(10):
            b, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            b.record()
            with torch.no_grad():
                fn(q, k, v)
            e.record()
            torch.cuda.synchronize()
            sureler.append(b.elapsed_time(e))
        return tepe / 2**20, statistics.median(sureler)

    for S in cozunurluk:
        N = (S // 16) ** 2 + 1
        torch.manual_seed(0)
        q, k, v = torch.randn(3, 1, 3, N, 64, device=dev, dtype=torch.float16).unbind(0)
        m1, t1 = olc(lambda a, b, c: dikkat(a, b, c)[0], q, k, v)
        m2, t2 = olc(F.scaled_dot_product_attention, q, k, v)
        Nler.append(N); bellek_saf.append(m1); bellek_sdpa.append(m2); sure_saf.append(t1); sure_sdpa.append(t2)
        teorik = 3 * N * N * 2 / 2**20                          # tek h x N x N float16 matris
        print(f"{S:5d} px  N = {N:5d}  saf: {m1:8.1f} MB {t1:7.3f} ms  |  sdpa: {m2:6.1f} MB {t2:6.3f} ms  |"
              f"  bir N x N matris {teorik:7.1f} MB")
        del q, k, v
        torch.cuda.empty_cache()
    egim = np.polyfit(np.log(Nler[-3:]), np.log(bellek_saf[-3:]), 1)[0]
    sabit = bellek_saf[0]                                       # N = 197'de ölçülen, N'den bağımsız pay
    egim2 = np.polyfit(np.log(Nler[1:]), np.log(np.array(bellek_saf[1:]) - sabit), 1)[0]
    print(f"saf dikkat belleğinin log-log eğimi: son üç nokta {egim:.2f}; "
          f"N=197'deki {sabit:.1f} MB sabit pay çıkarılınca (N >= 785) {egim2:.2f}  (beklenen 2)")
    print(f"1792 px: saf bellek / bir N x N matris = {bellek_saf[-1] / (3 * Nler[-1] ** 2 * 2 / 2**20):.2f}")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].loglog(Nler, bellek_saf, "o-", label="saf: softmax(QK^T/sqrt(d))V")
    ax[0].loglog(Nler, bellek_sdpa, "s-", label="F.scaled_dot_product_attention")
    ax[0].loglog(Nler, [3 * n * n * 2 / 2**20 for n in Nler], "k--", lw=1, label="bir h x N x N matris (float16)")
    ax[0].set_xlabel("belirteç sayısı N"); ax[0].set_ylabel("ek tepe bellek (MB)")
    ax[0].set_title("Tek dikkat katmanı, h=3, d=64"); ax[0].legend(fontsize=8); ax[0].grid(True, which="both", alpha=.3)
    for S in cozunurluk:
        N = (S // 16) ** 2 + 1
        ax[0].annotate(f"{S}px", (N, bellek_saf[cozunurluk.index(S)]), fontsize=7, xytext=(3, -10),
                       textcoords="offset points")
    Sler = np.arange(64, 2049, 16)
    for Dm, ad in ((192, "ViT-Ti (D=192)"), (384, "ViT-S (D=384)"), (768, "ViT-B (D=768)")):
        Nn = (Sler // 16) ** 2 + 1
        ax[1].plot(Sler, Nn / (6 * Dm + Nn), label=ad)
    ax[1].axhline(0.5, color="k", lw=.8, ls=":")
    ax[1].set_xlabel("görüntü kenarı (piksel), P = 16"); ax[1].set_ylabel("N^2 terimin FLOP payı  N/(6D+N)")
    ax[1].set_title("Bloğun karesel kısmının payı"); ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(CIKTI / "0008_maliyet.png", dpi=130); plt.close(fig)
else:
    print("CUDA yok: bellek ölçümü atlandı")


# ---------------------------------------------------------------------------
# 4. Yama gömme = evrişim
# ---------------------------------------------------------------------------
print("\n=== 4. Yama gömme: düzleştir + doğrusal = 16x16 adım 16 evrişim ===")
x_img, rgb = goruntu_yukle("messi5.jpg", 224, (0.5,) * 3, (0.5,) * 3)
pe = PatchEmbed(16, 3, 192)
B, C, H, W = x_img.shape
yamalar = x_img.reshape(B, C, H // 16, 16, W // 16, 16)          # (B, C, i, a, j, b)
yamalar = yamalar.permute(0, 2, 4, 1, 3, 5).reshape(B, (H // 16) * (W // 16), C * 16 * 16)  # (B, N, C*P*P)
E = pe.proj.weight.reshape(192, -1)                             # (D, C*P*P): aynı (c, a, b) sırası
with torch.no_grad():
    z_lin = yamalar @ E.T + pe.proj.bias                        # x_p E (denklem 1), satır vektörü
    z_conv = pe(x_img)
print("yama matrisi", tuple(yamalar.shape), "E", tuple(E.T.shape), "çıkış", tuple(z_conv.shape))
print(f"doğrusal yol vs Conv2d(3,192,16,stride=16): en büyük fark {maks_fark(z_lin, z_conv):.2e}  eşik 1e-4")
# Öteleme: 16 piksellik döngüsel kaydırma yamaları yalnız yer değiştirir; 8 piksel değiştirmez
with torch.no_grad():
    z0 = pe(x_img).reshape(1, 14, 14, 192)
    z16 = pe(torch.roll(x_img, 16, dims=3)).reshape(1, 14, 14, 192)
    z8 = pe(torch.roll(x_img, 8, dims=3)).reshape(1, 14, 14, 192)
    pos = torch.randn(1, 14, 14, 192) * 0.02                    # rastgele konum gömmesi
    p0, p16 = z0 + pos, z16 + pos                               # konum gömmesi eklenmiş hâller
print(f"16 px kaydırma: yama belirteçleri bir sütun kayar, fark {maks_fark(z16, torch.roll(z0, 1, dims=2)):.2e}")
print(f" 8 px kaydırma: göreli fark {((z8 - torch.roll(z0, 1, dims=2)).norm() / z0.norm()).item():.3f} "
      f"(ve kaydırmasız hâle göre {((z8 - z0).norm() / z0.norm()).item():.3f})")
print(f"16 px kaydırma + konum gömmesi: göreli fark "
      f"{((p16 - torch.roll(p0, 1, dims=2)).norm() / p0.norm()).item():.4f} (artık eşdeğişken değil)")


# ---------------------------------------------------------------------------
# 5. ViT-Tiny sıfırdan: parametreler ve timm karşılaştırması
# ---------------------------------------------------------------------------
print("\n=== 5. ViT-Tiny sıfırdan ===")
torch.manual_seed(0)
vit = ViT().eval()
Dm = 192
parcalar = {
    "patch_embed (3*16*16*D + D)": say(vit.patch_embed),
    "cls_token (D)": vit.cls_token.numel(),
    "pos_embed ((N+1)*D)": vit.pos_embed.numel(),
    "12 blok (12 * (12D^2 + 13D))": say(vit.blocks),
    "norm (2D)": say(vit.norm),
    "head (1000D + 1000)": say(vit.head),
}
for ad, n in parcalar.items():
    print(f"  {ad:32s} {n:>10,}")
blok_formul = 12 * Dm**2 + 13 * Dm
print(f"  tek blok: ölçülen {say(vit.blocks[0]):,}, formül 12D^2+13D = {blok_formul:,}")
for ad, p in vit.blocks[0].named_parameters():
    print(f"    {ad:20s} {str(tuple(p.shape)):12s} {p.numel():>8,}")
t_vit = timm.create_model("vit_tiny_patch16_224", pretrained=False)
print(f"toplam: benim {say(vit):,}  timm vit_tiny_patch16_224 {say(t_vit):,}  "
      f"{'AYNI' if say(vit) == say(t_vit) else 'FARKLI'}")

# timm'in önceden eğitilmiş ağırlıkları benim modelime aynen yüklenir (adlar aynı)
t_vit = timm.create_model("vit_tiny_patch16_224.augreg_in21k_ft_in1k", pretrained=True).eval()
eksik = vit.load_state_dict(t_vit.state_dict(), strict=True)
print("load_state_dict(strict=True):", eksik)
cfg = t_vit.pretrained_cfg
etiket = ImageNetInfo()
with torch.no_grad():
    l_ben = vit(x_img)
    l_timm = t_vit(x_img)
print(f"logit farkı (benim vs timm, 224): {maks_fark(l_ben, l_timm):.2e}  eşik 1e-4  "
      f"{'GEÇTİ' if maks_fark(l_ben, l_timm) < 1e-4 else 'KALDI'}")
olas = l_ben.softmax(-1)[0]
for p_, i in zip(*olas.topk(3)):
    print(f"  {etiket.index_to_description(i.item()):30s} {p_.item():.3f}")


# ---------------------------------------------------------------------------
# 6. Konum gömmesi 2B ara değerleme
# ---------------------------------------------------------------------------
print("\n=== 6. Konum gömmesi: 14x14 -> 24x24 (384 piksel) ===")
with torch.no_grad():
    pos384 = konum_ara_deger(vit.pos_embed, 24, 14)
    pos384_timm = resample_abs_pos_embed(vit.pos_embed, new_size=[24, 24], old_size=[14, 14], num_prefix_tokens=1)
print("eski", tuple(vit.pos_embed.shape), "yeni", tuple(pos384.shape),
      f"timm resample_abs_pos_embed ile fark {maks_fark(pos384, pos384_timm):.2e}")
vit384 = ViT(img=384).eval()
sd = vit.state_dict()
sd["pos_embed"] = pos384
vit384.load_state_dict(sd)
t384 = timm.create_model("vit_tiny_patch16_224.augreg_in21k_ft_in1k", pretrained=True, img_size=384).eval()
x384, _ = goruntu_yukle("messi5.jpg", 384, (0.5,) * 3, (0.5,) * 3)
with torch.no_grad():
    l384 = vit384(x384)
    l384_t = t384(x384)
print(f"384 px: benim vs timm(img_size=384) logit farkı {maks_fark(l384, l384_t):.2e}")
olas = l384.softmax(-1)[0]
for p_, i in zip(*olas.topk(3)):
    print(f"  {etiket.index_to_description(i.item()):30s} {p_.item():.3f}")
# Öğrenilen konum gömmelerinin kosinüs benzerliği (ViT Şekil 7 orta)
with torch.no_grad():
    pe_iz = F.normalize(vit.pos_embed[0, 1:], dim=-1)           # (196, D)
    kos = (pe_iz @ pe_iz.T).reshape(14, 14, 14, 14)
komsu = kos[7, 7, 7, 8].item(); uzak = kos[7, 7, 0, 0].item()
print(f"kosinüs benzerliği: (7,7)-(7,8) komşu {komsu:.3f}, (7,7)-(0,0) uzak {uzak:.3f}")
fig, ax = plt.subplots(1, 4, figsize=(12, 3.2))
for a_, (r, c) in zip(ax, [(0, 0), (3, 10), (7, 7), (13, 4)]):
    im = a_.imshow(kos[r, c].numpy(), cmap="viridis", vmin=-1, vmax=1)
    a_.plot(c, r, "r+", ms=10); a_.set_title(f"yama ({r},{c}) ile benzerlik", fontsize=9)
    a_.set_xticks([]); a_.set_yticks([])
fig.colorbar(im, ax=ax, shrink=.8)
fig.savefig(CIKTI / "0008_konum_benzerlik.png", dpi=130, bbox_inches="tight"); plt.close(fig)


# ---------------------------------------------------------------------------
# 7. Dikkat haritası ve dikkat mesafesi
# ---------------------------------------------------------------------------
print("\n=== 7. Dikkat haritası (son katman, CLS -> yamalar) ve dikkat mesafesi ===")
kayit = []
with torch.no_grad():
    vit(x_img, kayit)
A_son = kayit[-1][0]                                            # (h=3, 197, 197)
print("katman sayısı", len(kayit), "son katman dikkat şekli", tuple(A_son.shape),
      "satır toplamı aralığı", f"{A_son.sum(-1).min().item():.6f}..{A_son.sum(-1).max().item():.6f}")
cls_yama = A_son[:, 0, 1:]                                      # (3, 196)
print("CLS'in kendine verdiği ağırlık (baş başına):", A_son[:, 0, 0].numpy().round(3),
      " yamalara toplam:", cls_yama.sum(-1).numpy().round(3))
kose = cls_yama.reshape(3, 14, 14)[:, [0, 0, 13, 13], [0, 13, 0, 13]].sum(-1)
print("CLS'in 4 köşe yamasına verdiği toplam ağırlık (baş başına):", kose.numpy().round(3),
      f" düzgün dağılımda 4/196 = {4 / 196:.3f}")

gorseller = ["messi5.jpg", "fruits.jpg", "baboon.jpg", "building.jpg", "lena.jpg", "box_in_scene.png"]
iy, ix = torch.meshgrid(torch.arange(14), torch.arange(14), indexing="ij")
merk = torch.stack([iy.flatten(), ix.flatten()], -1).float() * 16 + 8     # yama merkezleri (piksel)
uzaklik = torch.cdist(merk, merk)                               # (196, 196)
mesafe = torch.zeros(12, 3)
for ad in gorseller:
    xi, _ = goruntu_yukle(ad, 224, (0.5,) * 3, (0.5,) * 3)
    k_ = []
    with torch.no_grad():
        vit(xi, k_)
    for l, a in enumerate(k_):
        aa = a[0, :, 1:, 1:]                                    # yama -> yama
        aa = aa / aa.sum(-1, keepdim=True)                      # CLS çıkarılınca yeniden 1'e
        mesafe[l] += (aa * uzaklik).sum(-1).mean(-1) / len(gorseller)
print("ortalama dikkat mesafesi (piksel), katman x baş:")
for l in (0, 1, 5, 11):
    print(f"  katman {l + 1:2d}: {mesafe[l].numpy().round(1)}")
print(f"düzgün dikkatte beklenen mesafe: {uzaklik.mean().item():.1f} px")

fig, ax = plt.subplots(1, 5, figsize=(14, 3.1))
ax[0].imshow(rgb); ax[0].set_title("girdi (224x224)", fontsize=9)
haritalar = list(cls_yama) + [cls_yama.mean(0)]
for j, hm in enumerate(haritalar):
    hm = hm.reshape(14, 14).numpy()
    hm_b = cv2.resize(hm, (224, 224), interpolation=cv2.INTER_NEAREST)
    ax[j + 1].imshow(rgb); ax[j + 1].imshow(hm_b, cmap="inferno", alpha=.6)
    ax[j + 1].set_title(f"baş {j + 1}" if j < 3 else "baş ortalaması", fontsize=9)
for a_ in ax:
    a_.axis("off")
fig.suptitle("ViT-Ti/16, son katman: CLS sorgusunun 196 yamaya dikkati", fontsize=10)
fig.tight_layout(); fig.savefig(CIKTI / "0008_dikkat_haritasi.png", dpi=130); plt.close(fig)

fig, ax = plt.subplots(figsize=(5.5, 3.6))
for hh in range(3):
    ax.plot(range(1, 13), mesafe[:, hh].numpy(), "o", label=f"baş {hh + 1}")
ax.axhline(uzaklik.mean().item(), color="k", ls=":", lw=1, label="düzgün dikkat")
ax.set_xlabel("katman"); ax.set_ylabel("ortalama dikkat mesafesi (piksel)")
ax.set_title("ViT-Ti/16, 6 görüntü ortalaması", fontsize=10); ax.legend(fontsize=8); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig(CIKTI / "0008_dikkat_mesafesi.png", dpi=130); plt.close(fig)


# ---------------------------------------------------------------------------
# 8. DeiT damıtma belirteci
# ---------------------------------------------------------------------------
print("\n=== 8. DeiT damıtma belirteci ===")
torch.manual_seed(0)
deit = timm.create_model("deit_tiny_distilled_patch16_224", pretrained=False).eval()
deit_duz = timm.create_model("deit_tiny_patch16_224", pretrained=False)
print(f"deit_tiny: {say(deit_duz):,}  deit_tiny_distilled: {say(deit):,}  fark {say(deit) - say(deit_duz):,}"
      f"  beklenen D + D + (1000D + 1000) = {192 + 192 + 193000:,}")
print("önek belirteç sayısı:", deit.num_prefix_tokens, " pos_embed:", tuple(deit.pos_embed.shape),
      " başlıklar:", tuple(deit.head.weight.shape), tuple(deit.head_dist.weight.shape))
with torch.no_grad():
    nn.init.normal_(deit.head.weight, std=0.02); nn.init.normal_(deit.head_dist.weight, std=0.02)
    cikis = deit(x_img)
    z = deit.forward_features(x_img)                            # (1, 198, D), normlu
    elle = (deit.head(z[:, 0]) + deit.head_dist(z[:, 1])) / 2
print(f"çıkarım: model(x) vs (head(CLS) + head_dist(DIST)) / 2 farkı {maks_fark(cikis, elle):.2e}")
# Sert damıtma kaybı: 1/2 CE(sınıf başlığı, y) + 1/2 CE(damıtma başlığı, argmax öğretmen)
torch.manual_seed(3)
Zs, Zd, Zt = torch.randn(3, 4, 10).unbind(0)                    # 4 örnek, 10 sınıf
y = torch.tensor([1, 2, 3, 4])
kayip = 0.5 * F.cross_entropy(Zs, y) + 0.5 * F.cross_entropy(Zd, Zt.argmax(-1))
print(f"sert damıtma kaybı örneği: {kayip.item():.4f}; öğretmen etiketleri {Zt.argmax(-1).tolist()}, gerçek {y.tolist()}")


# ---------------------------------------------------------------------------
# 9. Kayıt belirteçleri: DINOv2 ViT-B/14
# ---------------------------------------------------------------------------
print("\n=== 9. Kayıt belirteçleri: DINOv2 ViT-B/14, 224 px (16x16 = 256 yama) ===")
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def son_blok(m, x):
    """Son bloğun çıkışı (normdan önce) ve son bloğun dikkat ağırlıkları."""
    st = {}
    h1 = m.blocks[-1].norm1.register_forward_hook(lambda mod, i, o: st.__setitem__("n", o))
    h2 = m.blocks[-1].register_forward_hook(lambda mod, i, o: st.__setitem__("b", o))
    with torch.no_grad():
        m.forward_features(x)
        a = m.blocks[-1].attn
        Bn, N, Cn = st["n"].shape
        qkv = a.qkv(st["n"]).reshape(Bn, N, 3, a.num_heads, Cn // a.num_heads).permute(2, 0, 3, 1, 4)
        _, A = dikkat(qkv[0], qkv[1], qkv[2])                   # timm ile aynı ölçek: 1/sqrt(d_h)
    h1.remove(); h2.remove()
    return st["b"][0], A[0]


sonuc = {}
for ad in ("vit_base_patch14_dinov2", "vit_base_patch14_reg4_dinov2"):
    m = timm.create_model(ad, pretrained=True, img_size=224).eval().to(dev)
    p = m.num_prefix_tokens
    print(f"{ad}: önek belirteç {p} (CLS + {p - 1} kayıt), parametre {say(m):,}")
    for g in gorseller:
        xi, rgb_i = goruntu_yukle(g, 224, m.pretrained_cfg["mean"], m.pretrained_cfg["std"])
        b, A = son_blok(m, xi.to(dev))
        norm = b[p:].norm(dim=-1).cpu()                         # 256 yama belirtecinin normu
        aykiri = norm > 2 * norm.median()
        cls_a = A[:, 0, :].mean(0).cpu()                        # baş ortalaması, CLS satırı
        print(f"  {g:17s} medyan norm {norm.median():6.1f}  en büyük {norm.max():6.1f}  aykırı(>2x medyan) "
              f"{int(aykiri.sum())}  CLS->aykırı {cls_a[p:][aykiri].sum():.3f}  CLS->kayıtlar {cls_a[1:p].sum():.3f}")
        if g == "messi5.jpg":
            sonuc[ad] = (norm.reshape(16, 16).numpy(), cls_a[p:].reshape(16, 16).numpy(), rgb_i)
    del m
    if dev.type == "cuda":
        torch.cuda.empty_cache()

fig, ax = plt.subplots(2, 3, figsize=(10, 6.6))
for r, ad in enumerate(sonuc):
    nrm, ca, rgb_i = sonuc[ad]
    ax[r, 0].imshow(rgb_i); ax[r, 0].set_title("girdi", fontsize=9)
    im = ax[r, 1].imshow(nrm, cmap="magma"); ax[r, 1].set_title("yama belirteci normu", fontsize=9)
    fig.colorbar(im, ax=ax[r, 1], shrink=.8)
    im = ax[r, 2].imshow(ca, cmap="inferno"); ax[r, 2].set_title("CLS -> yama dikkati (son katman)", fontsize=9)
    fig.colorbar(im, ax=ax[r, 2], shrink=.8)
    ax[r, 0].set_ylabel("kayıtsız" if r == 0 else "4 kayıt", fontsize=10)
    for a_ in ax[r]:
        a_.set_xticks([]); a_.set_yticks([])
fig.suptitle("DINOv2 ViT-B/14: üst satır kayıtsız, alt satır 4 kayıt belirteçli", fontsize=10)
fig.tight_layout(); fig.savefig(CIKTI / "0008_kayit_belirtecleri.png", dpi=130); plt.close(fig)

print("\nPNG: cikti/0008_maliyet.png, 0008_konum_benzerlik.png, 0008_dikkat_haritasi.png, "
      "0008_dikkat_mesafesi.png, 0008_kayit_belirtecleri.png")
```

**Çıktı** (bu makinede, GPU kilidi beklemesi hariç yaklaşık 3 dakika (ağırlıklar önbellekteyken)):

```
=== 1. Elle örnek: 3 belirteç, D = 2, d_k = 4, d_v = 2 ===
Q =
 [[1. 0. 1. 0.]
 [0. 1. 0. 1.]
 [1. 1. 1. 1.]] 
K =
 [[2. 0. 0. 0.]
 [0. 0. 0. 2.]
 [2. 0. 0. 2.]] 
V =
 [[1. 0.]
 [0. 2.]
 [1. 2.]]
QK^T =
 [[2. 0. 2.]
 [0. 2. 2.]
 [2. 2. 4.]] 
S = QK^T / 2 =
 [[1. 0. 1.]
 [0. 1. 1.]
 [1. 1. 2.]]
A = softmax(S) (satır toplamları [1. 1. 1.] ) =
 [[0.42232 0.15536 0.42232]
 [0.15536 0.42232 0.42232]
 [0.21194 0.21194 0.57612]]
O = A V =
 [[0.84464 1.15536]
 [0.57768 1.68928]
 [0.78806 1.57612]]
sdpa ile en büyük fark: 2.22e-16
ölçeksiz 3. satır: [0.10651 0.10651 0.78699]  ölçekli 3. satır: [0.21194 0.21194 0.57612]

=== 2. Tek başlı ve çok başlı dikkat sıfırdan (float32, CPU) ===
tek baş (h eksenli) dikkat vs sdpa: en büyük fark 3.73e-07  eşik 1e-5  GEÇTİ
nedensel maskeli dikkat vs sdpa(is_causal=True): 5.36e-07
çok başlı (D=192, h=3) vs nn.MultiheadAttention: çıkış farkı 0.00e+00, ağırlık farkı 0.00e+00  eşik 1e-5
şekiller: qkv ağırlığı (576, 192) dikkat ağırlığı (2, 3, 197, 197) çıkış (2, 197, 192)
concat sonra W_O  vs  baş başına W_O dilimi toplamı: 7.45e-08
çapraz dikkat (Nq=5, Nk=7) vs nn.MultiheadAttention: 2.38e-07; ağırlık şekli (2, 3, 5, 7), çıkış şekli (2, 5, 192)
f(P x) - P f(x): 8.20e-08  (eşdeğişken)
d_k = 64: Var(q.k) = 64.32, Var(q.k / sqrt(d_k)) = 1.005
N = 197 rastgele belirteçte satırın en büyük softmax ağırlığı (ortalama): ölçeksiz 0.753, ölçekli 0.051, düzgün dağılım 1/197 = 0.0051

=== 3. Maliyet: FLOP formülü ve N x N belleği ===
ViT-Tiny 224x224: N = 197, FlopCounterMode 2,507,366,400 FLOP, formül 2,507,366,400 FLOP, fark 0; N^2 teriminin payı 0.143, N/(6D+N) = 0.146
ViT-Tiny 384x384: N = 577, FlopCounterMode 9,364,439,040 FLOP, formül 9,364,439,040 FLOP, fark 0; N^2 teriminin payı 0.328, N/(6D+N) = 0.334
GPU: NVIDIA GeForce RTX 5070 Ti | B = 1, h = 3, d = 64, float16
  224 px  N =   197  saf:     32.5 MB   0.164 ms  |  sdpa:    0.1 MB  0.064 ms  |  bir N x N matris     0.2 MB
  448 px  N =   785  saf:     39.3 MB   0.111 ms  |  sdpa:    1.5 MB  0.074 ms  |  bir N x N matris     3.5 MB
  672 px  N =  1765  saf:     68.5 MB   0.204 ms  |  sdpa:    4.6 MB  0.046 ms  |  bir N x N matris    17.8 MB
  896 px  N =  3137  saf:    146.3 MB   0.786 ms  |  sdpa:    1.2 MB  0.160 ms  |  bir N x N matris    56.3 MB
 1120 px  N =  4901  saf:    309.8 MB   1.505 ms  |  sdpa:    1.9 MB  0.299 ms  |  bir N x N matris   137.4 MB
 1344 px  N =  7057  saf:    604.5 MB   3.069 ms  |  sdpa:    2.7 MB  0.591 ms  |  bir N x N matris   285.0 MB
 1792 px  N = 12545  saf:   1837.6 MB  11.582 ms  |  sdpa:    4.7 MB  1.629 ms  |  bir N x N matris   900.5 MB
saf dikkat belleğinin log-log eğimi: son üç nokta 1.90; N=197'deki 32.5 MB sabit pay çıkarılınca (N >= 785) 2.01  (beklenen 2)
1792 px: saf bellek / bir N x N matris = 2.04

=== 4. Yama gömme: düzleştir + doğrusal = 16x16 adım 16 evrişim ===
yama matrisi (1, 196, 768) E (768, 192) çıkış (1, 196, 192)
doğrusal yol vs Conv2d(3,192,16,stride=16): en büyük fark 1.67e-06  eşik 1e-4
16 px kaydırma: yama belirteçleri bir sütun kayar, fark 0.00e+00
 8 px kaydırma: göreli fark 0.636 (ve kaydırmasız hâle göre 0.629)
16 px kaydırma + konum gömmesi: göreli fark 0.0926 (artık eşdeğişken değil)

=== 5. ViT-Tiny sıfırdan ===
  patch_embed (3*16*16*D + D)         147,648
  cls_token (D)                           192
  pos_embed ((N+1)*D)                  37,824
  12 blok (12 * (12D^2 + 13D))      5,338,368
  norm (2D)                               384
  head (1000D + 1000)                 193,000
  tek blok: ölçülen 444,864, formül 12D^2+13D = 444,864
    norm1.weight         (192,)            192
    norm1.bias           (192,)            192
    attn.qkv.weight      (576, 192)    110,592
    attn.qkv.bias        (576,)            576
    attn.proj.weight     (192, 192)     36,864
    attn.proj.bias       (192,)            192
    norm2.weight         (192,)            192
    norm2.bias           (192,)            192
    mlp.fc1.weight       (768, 192)    147,456
    mlp.fc1.bias         (768,)            768
    mlp.fc2.weight       (192, 768)    147,456
    mlp.fc2.bias         (192,)            192
toplam: benim 5,717,416  timm vit_tiny_patch16_224 5,717,416  AYNI
load_state_dict(strict=True): <All keys matched successfully>
logit farkı (benim vs timm, 224): 1.20e-05  eşik 1e-4  GEÇTİ
  soccer ball                    0.938
  rugby ball                     0.020
  tennis ball                    0.006

=== 6. Konum gömmesi: 14x14 -> 24x24 (384 piksel) ===
eski (1, 197, 192) yeni (1, 577, 192) timm resample_abs_pos_embed ile fark 0.00e+00
384 px: benim vs timm(img_size=384) logit farkı 1.50e-05
  soccer ball                    0.863
  rugby ball                     0.037
  stretcher                      0.013
kosinüs benzerliği: (7,7)-(7,8) komşu 0.864, (7,7)-(0,0) uzak -0.234

=== 7. Dikkat haritası (son katman, CLS -> yamalar) ve dikkat mesafesi ===
katman sayısı 12 son katman dikkat şekli (3, 197, 197) satır toplamı aralığı 1.000000..1.000000
CLS'in kendine verdiği ağırlık (baş başına): [0.001 0.003 0.001]  yamalara toplam: [0.999 0.997 0.999]
CLS'in 4 köşe yamasına verdiği toplam ağırlık (baş başına): [0.827 0.384 0.718]  düzgün dağılımda 4/196 = 0.020
ortalama dikkat mesafesi (piksel), katman x baş:
  katman  1: [49.3 79.4 26. ]
  katman  2: [22.5 76.9 22.4]
  katman  6: [50.9 78.  51.6]
  katman 12: [148.8 146.4 145.9]
düzgün dikkatte beklenen mesafe: 116.5 px

=== 8. DeiT damıtma belirteci ===
deit_tiny: 5,717,416  deit_tiny_distilled: 5,910,800  fark 193,384  beklenen D + D + (1000D + 1000) = 193,384
önek belirteç sayısı: 2  pos_embed: (1, 198, 192)  başlıklar: (1000, 192) (1000, 192)
çıkarım: model(x) vs (head(CLS) + head_dist(DIST)) / 2 farkı 0.00e+00
sert damıtma kaybı örneği: 2.8811; öğretmen etiketleri [4, 2, 1, 0], gerçek [1, 2, 3, 4]

=== 9. Kayıt belirteçleri: DINOv2 ViT-B/14, 224 px (16x16 = 256 yama) ===
vit_base_patch14_dinov2: önek belirteç 1 (CLS + 0 kayıt), parametre 85,724,928
  messi5.jpg        medyan norm   54.8  en büyük  247.5  aykırı(>2x medyan) 1  CLS->aykırı 0.121  CLS->kayıtlar 0.000
  fruits.jpg        medyan norm   55.7  en büyük  231.4  aykırı(>2x medyan) 1  CLS->aykırı 0.073  CLS->kayıtlar 0.000
  baboon.jpg        medyan norm   57.7  en büyük  213.6  aykırı(>2x medyan) 2  CLS->aykırı 0.183  CLS->kayıtlar 0.000
  building.jpg      medyan norm   50.5  en büyük  262.8  aykırı(>2x medyan) 1  CLS->aykırı 0.104  CLS->kayıtlar 0.000
  lena.jpg          medyan norm   55.0  en büyük  236.9  aykırı(>2x medyan) 1  CLS->aykırı 0.073  CLS->kayıtlar 0.000
  box_in_scene.png  medyan norm   53.4  en büyük  214.8  aykırı(>2x medyan) 1  CLS->aykırı 0.024  CLS->kayıtlar 0.000
vit_base_patch14_reg4_dinov2: önek belirteç 5 (CLS + 4 kayıt), parametre 85,727,232
  messi5.jpg        medyan norm  142.2  en büyük  185.6  aykırı(>2x medyan) 0  CLS->aykırı 0.000  CLS->kayıtlar 0.373
  fruits.jpg        medyan norm  156.1  en büyük  188.5  aykırı(>2x medyan) 0  CLS->aykırı 0.000  CLS->kayıtlar 0.246
  baboon.jpg        medyan norm  153.9  en büyük  179.2  aykırı(>2x medyan) 0  CLS->aykırı 0.000  CLS->kayıtlar 0.499
  building.jpg      medyan norm  130.9  en büyük  164.4  aykırı(>2x medyan) 0  CLS->aykırı 0.000  CLS->kayıtlar 0.301
  lena.jpg          medyan norm  137.9  en büyük  173.5  aykırı(>2x medyan) 0  CLS->aykırı 0.000  CLS->kayıtlar 0.138
  box_in_scene.png  medyan norm  138.9  en büyük  165.7  aykırı(>2x medyan) 0  CLS->aykırı 0.000  CLS->kayıtlar 0.091

PNG: cikti/0008_maliyet.png, 0008_konum_benzerlik.png, 0008_dikkat_haritasi.png, 0008_dikkat_mesafesi.png, 0008_kayit_belirtecleri.png
```

**Okuma.**

- **1. bölüm:** Örnek 1'in bütün ara sonuçları birebir çıkar. sdpa ile fark 2,2×10⁻¹⁶: float64'ün yuvarlama düzeyi.
- **2. bölüm:** sıfırdan dikkat sdpa ile 3,7×10⁻⁷, nedensel maskeli hâli 5,4×10⁻⁷ farklıdır; eşik 10⁻⁵ geçti. Fark float32 toplama sırasından gelir. `nn.MultiheadAttention` ile fark tam 0: aynı işlemler aynı sırayla yapılıyor. Baş başına `W_O` dilimlerinin toplamı concat yolundan 7,5×10⁻⁸ farklıdır (Bölüm 4, adım 3). Çapraz dikkatte ağırlık (2, 3, 5, 7), çıkış (2, 5, 192): çıkış sayısı sorgu sayısıdır. Permütasyon farkı 8,2×10⁻⁸. Var(*q*ᵀ*k*) = 64,32 ≈ *d*ₖ; ölçekten sonra 1,005. Ölçeksiz softmax'ta satırın en büyük ağırlığı ortalama 0,753: neredeyse tek-sıcak. Ölçekli hâlde 0,051.
- **3. bölüm:** `FlopCounterMode` ile formül 224 ve 384 pikselde birebir tutar (fark 0). Bellekte saf yol 1792 pikselde 1837,6 MB kullanır: bir *h*×*N*×*N* float16 matrisin 2,04 katı, yani *S* ve *A* birlikte. Ölçümde *N*'den bağımsız yaklaşık 32 MB'lık bir sabit pay var (224 pikselde matris yalnız 0,2 MB iken ölçüm 32,5 MB). Bu pay çıkarılınca log-log eğim 2,01: bellek *N*² ile büyür. sdpa en çok 4,7 MB kullanır ve 1792 pikselde saf yoldan 6-7 kat hızlıdır. Süre (ms) sütunu koşudan koşuya değişir; bellek sütunu değişmez. FLOP iki yolda aynıdır; fark bellek trafiğindendir (Aşama 7'nin FlashAttention dersi).
- **4. bölüm:** doğrusal yol ile `Conv2d` farkı 1,7×10⁻⁶ (eşik 10⁻⁴). 16 piksellik kaydırmada belirteçler tam bir sütun kayar (fark 0); 8 pikselde belirteçlerin göreli değişimi 0,64. Konum gömmesi eklenince 16 piksellik kaydırma da 0,09 göreli fark bırakır (Bölüm 11, adım 3).
- **5. bölüm:** Örnek 2'nin bütün sayıları çıkar; tek blok 444 864 = 12*D*² + 13*D*. Toplam `timm` ile aynı: 5 717 416. `load_state_dict(strict=True)` bütün anahtarları eşler; logit farkı 1,2×10⁻⁵ (eşik 10⁻⁴). Model görüntüyü 0,938 olasılıkla "soccer ball" sınıfına koyar.
- **6. bölüm:** ara değerleme `timm` ile birebir aynıdır (fark 0). 384 pikselde benim modelim ile `timm(img_size=384)` farkı 1,5×10⁻⁵. Sınıf aynı kalır; olasılık 0,938'den 0,863'e düşer: model bu çözünürlükte ince ayarlanmadı (Bölüm 9, adım 5). Komşu yamaların konum gömmesi benzerliği 0,864, uzak köşeyle −0,234.
- **7. bölüm:** dikkat satırları tam 1'e toplanır. CLS kendine neredeyse hiç bakmaz (≤ 0,003). Dört köşe yaması, baş başına CLS dikkatinin 0,83, 0,38 ve 0,72'sini alır; düzgün dağılımda bu pay 0,020 olurdu. Harita nesneyi değil köşeleri gösterir (Şekil 6, Hata 7). Dikkat mesafesi 1. katmanda 3. başta 26 piksel (yerel, bir-iki yama), 2. başta 79 piksel; son katmanda bütün başlar ≈ 147 piksel, düzgün dikkatin (116,5) bile üstünde: köşelere bakış mesafeyi büyütür (Şekil 7).
- **8. bölüm:** damıtmalı DeiT-Ti, düz modelden tam 193 384 parametre büyüktür (Bölüm 12, adım 5). Konum gömmesi *N* + 2 = 198 satırlıdır. Eval çıktısı iki başlığın ortalamasıyla birebir aynıdır.
- **9. bölüm:** kayıtsız DINOv2'de her görüntüde 1-2 yama belirtecinin normu medyanın yaklaşık 4-5 katıdır (3,7-5,2); bu 1-2 belirteç CLS dikkatinin 0,024–0,183'ünü alır (256 yamaya düzgün dağılımda tek yama 0,004). Kayıtlı modelde aykırı yama yoktur; CLS dikkatinin 0,09–0,50'si dört kayda gider. İki modelin parametre farkı 2 304 = 3·768, 4·768 değil: `timm`'in kayıtlı DINOv2 modelinde önek belirteçlerinin (CLS dahil) konum gömmesi yoktur (`no_embed_class`); bu yüzden *E*ₚₒₛ bir satır kısadır. Not: DINOv2 ön eğitimin sonunda kısa bir süre 518 pikselde eğitildi; `timm` varsayılanı 518'dir (37×37 ızgara); `img_size=224` verilince `timm` konum gömmesini 16×16'ya ara değerler (Bölüm 9).

![Solda belirteç sayısına göre tek dikkat katmanının ek tepe belleği, log-log; sağda görüntü kenarına göre karesel terimin FLOP payı](gorsel/k1-sek-04.png)

*Şekil 4. Sol: tek dikkat katmanı (*h* = 3, *d* = 64, float16), RTX 5070 Ti. Saf yol büyük *N*'de kesikli çizgiye (bir *N*×*N* matris) paralel gider, yani eğim 2; küçük *N*'de 32 MB'lık sabit pay baskındır. sdpa *N*×*N* matrisi hiç oluşturmaz; bellek birkaç MB'ta kalır. Sağ: *N*/(6*D* + *N*) eğrisi. Noktalı çizgi yarıyı gösterir: ViT-Ti 544, ViT-S 768, ViT-B 1086 piksel civarında karesel terim baskın olur.*

![ViT-Ti konum gömmesinin dört yama için diğer yamalarla kosinüs benzerliği haritaları](gorsel/k1-sek-05.png)

*Şekil 5. Önceden eğitilmiş ViT-Ti/16'nın öğrenilen konum gömmesi: işaretli yamanın gömmesinin diğer 195 yamanınkiyle kosinüs benzerliği (ViT Şekil 7 orta ile aynı ölçüm). Model 1B gömmeyle başladığı hâlde 2B yakınlığı öğrenmiştir: benzerlik işaretli yamanın çevresinde yüksektir ve aynı satır ile sütun boyunca uzanır.*

![ViT-Ti son katmanında CLS belirtecinin üç başta ve ortalamada yamalara dikkati, görüntü üzerine bindirilmiş](gorsel/k1-sek-06.png)

*Şekil 6. ViT-Ti/16 son katman, CLS satırı (`A_(0,1:)`); 14×14 ızgara görüntü boyuna büyütüldü. Üç başın üçü de dikkatinin büyük kısmını dört köşe yamasına verir. 2. baş topa ve çevresine, 3. baş yüze de bakar. Köşelerdeki yoğunluk, Bölüm 13'teki aykırı belirteç olgusunun küçük modeldeki izidir.*

![ViT-Ti katman ve baş başına ortalama dikkat mesafesi](gorsel/k1-sek-07.png)

*Şekil 7. Ortalama dikkat mesafesi (ViT §4.5 ve Şekil 7 sağdaki ölçü), altı görüntü ortalaması. Alt katmanlarda bazı başlar 20-30 piksel ile yereldir (bir-iki yama komşuluğu: evrişimin önyargısını model kendisi öğrenmiştir), bazıları 80 pikselle geniştir. Mesafe derinlikle artar; son katmanlarda düzgün dikkatin (noktalı çizgi) de üstüne çıkar.*

![DINOv2 ViT-B/14 kayıtsız ve dört kayıtlı modelde yama belirteci normu ve CLS dikkat haritası](gorsel/k1-sek-08.png)

*Şekil 8. DINOv2 ViT-B/14, 224 piksel, son blok. Üst (kayıtsız): bir yama belirtecinin normu (≈ 248) ötekilerin (≈ 55) yaklaşık 4,5 katıdır ve sol alttaki arka plan bölgesindedir; CLS dikkati bu yamada ve sol üst köşede yoğunlaşır, oyuncu görünmez. Alt (4 kayıt): normlar dengelidir, aykırı yama yoktur; CLS dikkati oyuncunun gövdesine ve topa dağılır. Renk ölçekleri satır başına ayrıdır.*

### Sık yapılan hatalar

**Hata 1: Softmax'ı yanlış eksende almak.** Belirti: model eğitilir ama kötü; dikkat ağırlıklarının satır toplamı 1 değil, sütun toplamı 1. Neden: `softmax(dim=-2)` ya da *K*ᵀ*Q* düzeninde (UDL'nin sütun düzeni) yazıp satır düzeni varsaymak. Düzeltme: skor `(…, N_q, N_k)` şeklindeyse `softmax(dim=-1)`; `A.sum(-1)`'in 1 olduğunu test et (kod bölüm 7 bunu yazdırır).

**Hata 2: Başlara ayırırken transpose yerine yalnız reshape ya da view.** Belirti: `nn.MultiheadAttention` ile karşılaştırma tutmaz, şekiller doğru görünür. Neden: (*B*, *N*, *D*)'yi doğrudan (*B*, *h*, *N*, *d*ₕ)'ye `reshape` etmek belleği yanlış böler: bir "baş", farklı belirteçlerin parçalarını karıştırır. Düzeltme: önce (*B*, *N*, *h*, *d*ₕ)'ye `reshape`, sonra `transpose(1, 2)`. Birleştirirken ters sıra: `transpose(1, 2).reshape(B, N, D)`.

**Hata 3: Ölçeği √D ile ya da hiç almamak.** Belirti: eğitim başta yavaş; dikkat haritaları tek bir yamaya kilitlenir. Neden: her başın iç çarpımı *d*ₕ boyutludur; ölçek √(*d*ₕ)'dir. √*D* ile bölmek skoru √*h* kat küçültür; hiç bölmemek softmax'ı doyurur (kodda ölçeksiz en büyük ağırlık ortalaması 0,75; ölçekli 0,05). Düzeltme: `q.shape[-1] ** -0.5` ya da `F.scaled_dot_product_attention` (ölçeği kendisi alır; ayrıca bölersen iki kez bölmüş olursun).

**Hata 4: Farklı çözünürlükte konum gömmesini kesmek ya da dolgulamak.** Belirti: 384 pikselde şekil hatası; ya da "çalışıyor" ama doğruluk çok düşük. Neden: ilk 577 satırı almak ya da eksiği sıfırla doldurmak 2B konumları bozar: satır *n* artık aynı yerdeki yamaya karşılık gelmez. Düzeltme: CLS'i ayır, ızgarayı 2B katla, ara değerle, aç (Bölüm 9). `timm`'de `create_model(..., img_size=384)` bunu yükleme sırasında yapar; dinamik boy için `dynamic_img_size=True`.

**Hata 5: Ara değerlemede CLS satırını ızgaraya katmak ya da antialias farkını gözden kaçırmak.** Belirti: 197 satırı 14×14'e katlayamazsın; ya da biri 196'yı alıp CLS'i atar. İkinci sorun daha sinsidir: PyTorch'ta bicubic `antialias=True` ve `False` farklı çekirdek katsayısı kullanır; büyütmede bile sonuç değişir. Düzeltme: önek belirteçlerini (CLS, damıtma, kayıtlar) ayrı tut; ağırlığı eğitilmiş kütüphanenin ayarını kullan (`timm` varsayılanı `antialias=True`).

**Hata 6: Yüksek çözünürlükte belleği doğrusal tahmin etmek.** Belirti: 224'te batch 64 sığar; 896'da batch 4 bile sığmaz. Neden: saf dikkatte *B*·*h*·*N*² elemanlık matris her katmanda oluşur ve eğitimde saklanır; kenar 4 katına çıkınca *N*² 256 katına çıkar. Düzeltme: `F.scaled_dot_product_attention` kullan (bellek *O*(*N*)); yine de FLOP *O*(*N*²)'dir. Çok yüksek çözünürlükte pencereli dikkat (Ders 0009).

**Hata 7: Dikkat haritasındaki köşe ve arka plan lekelerini "modelin baktığı yer" sanmak.** Belirti: CLS haritası nesne yerine köşeye ya da boş göğe parlak çıkar. Neden: aykırı belirteçler küresel bilgi deposu olarak kullanılır (Bölüm 13); dikkat ağırlığı bilgi akışının tamamı değildir (değerin normu ve artık yol da önemlidir). Düzeltme: haritayı yorumlamadan önce yama normlarına bak; kayıtlı model kullan; yorumlamada dikkat yayılımı ve Grad-CAM gibi yöntemlerle karşılaştır (Ders 0010).

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** ViT-B/16, 224 piksel, *h* = 12. Bir bloktaki dikkat ağırlık tensörünün şekli *B* = 8 için nedir?

a) (8, 197, 768)

b) (8, 12, 197, 64)

c) (8, 12, 197, 197)

d) (8, 197, 197)

**Soru 2.** ViT-B (*D* = 768), *P* = 16. Karesel terimin FLOP payı hangi belirteç sayısında yarıyı geçer, yaklaşık hangi görüntü kenarına karşılık gelir?

a) *N* = 6*D* = 4608; yaklaşık 1086 piksel

b) *N* = *D* = 768; yaklaşık 443 piksel

c) *N* = 12*D* = 9216; yaklaşık 1536 piksel

d) Hiçbir zaman; karesel terim hep küçüktür

**Soru 3.** Konum gömmesi olmayan bir ViT'de görüntünün 196 yamasını rastgele karıştırırsan CLS çıkışına ne olur?

a) Rastgele değişir; model karıştırmaya duyarlıdır

b) Yamalarla aynı biçimde permüte olur

c) Sıfır olur

d) Hiç değişmez

**Soru 4.** Bir ViT bloğu *D* = 384. Parametre sayısı nedir ve bu sayının ne kadarı MLP'dedir?

a) 4*D*² + 4*D* = 591 360; hiçbiri

b) 12*D*² + 13*D* = 1 774 464; yaklaşık üçte ikisi

c) 12*D*² = 1 769 472; yarısı

d) 8*D*² + 5*D* = 1 181 568; tamamı

**Soru 5.** DETR çözücüsünde 100 nesne sorgusu, kodlayıcıda *N*ₖ = 850 görüntü belirteci var. Çapraz dikkatin ağırlık matrisinin şekli ve çıkış belirteç sayısı nedir?

a) 850×850; 850 çıkış

b) 850×100; 850 çıkış

c) 100×850; 100 çıkış

d) 100×100; 100 çıkış

### Kendin yap

1. **Elle dikkat ve permütasyon.** Örnek 1'in `W_Q, W_K, W_V`'sini kullan; *X*'in satırlarını (*x*₃, *x*₁, *x*₂) sırasına koy. *S*, *A* ve *O*'yu elle hesapla. Sonucun Örnek 1'in satırlarının aynı sıradaki hâli olduğunu göster. Sonra `dikkat` fonksiyonuyla doğrula.

**Cevap:**

*X*′ = *PX*, *P* satırları (3, 1, 2) sırasına koyar. *Q*′ = (*q*₃; *q*₁; *q*₂), *K*′ = (*k*₃; *k*₁; *k*₂). `S′_ij = S_(π(i)π(j))`:

![Formül: S' = \begin{pmatrix}2&1&1\\1&1&0\\1&0&1\end{pmatrix}.](gorsel/k1-form-09.png)

1. satır (2, 1, 1): payda 7,38906 + 2·2,71828 = 12,82562; `A′_(1,:) = (0,57612; 0,21194; 0,21194)`. 2. satır (1, 1, 0): (0,42232; 0,42232; 0,15536). 3. satır (1, 0, 1): (0,42232; 0,15536; 0,42232). *V*′ = (*v*₃; *v*₁; *v*₂) = ((1, 2); (1, 0); (0, 2)).

*o*′₁ = 0,57612(1, 2) + 0,21194(1, 0) + 0,21194(0, 2) = (0,78806; 1,57612) = *o*₃. *o*′₂ = 0,42232(1, 2) + 0,42232(1, 0) + 0,15536(0, 2) = (0,84464; 1,15536) = *o*₁. *o*′₃ = 0,42232(1, 2) + 0,15536(1, 0) + 0,42232(0, 2) = (0,57768; 1,68928) = *o*₂. Yani *O*′ = *PO* (Bölüm 3).

```
Xp = X[[2, 0, 1]]
Op, _ = dikkat(Xp @ W_Q, Xp @ W_K, Xp @ W_V)
print((Op - O[[2, 0, 1]]).abs().max())   # 0 ya da 1e-16 mertebesi
```

1. **ViT-S/16'nın parametresi ve FLOP'u.** *D* = 384, *M* = 12, *h* = 6, 224 piksel. Parametre sayısını parça parça bul; `timm.create_model("vit_small_patch16_224", pretrained=False)` ile karşılaştır. FLOP'u formülle bul ve `FlopCounterMode` ile doğrula. ViT-Ti'ye göre kaç kat?

**Cevap:**

Yama: 384·768 + 384 = 295 296. CLS: 384. Konum: 197·384 = 75 648. Blok: 12·147 456 + 13·384 = 1 774 464; on iki blok 21 293 568. Son LN: 768. Başlık: 384 000 + 1000 = 385 000. Toplam 22 050 664; `timm` aynı sayıyı verir.

FLOP: 24·197·147 456 = 697 171 968; 4·38 809·384 = 59 610 624; blok 756 782 592; on iki blok 9 081 391 104. Yama 2·196·768·384 = 115 605 504. Başlık 768 000. Toplam 9 197 764 608 ≈ 9,20 GFLOP. ViT-Ti'nin 3,67 katı: *D* iki katına çıkınca doğrusal terim 4, karesel terim 2 kat büyür. Karesel pay 197/(2304 + 197) = 0,079'a düşer.

```
m = ViT(D=384, h=6)
with torch.no_grad(), FlopCounterMode(display=False) as fc:
    m(torch.zeros(1, 3, 224, 224))
print(say(m), fc.get_total_flops())   # 22050664 9197764608
```

1. **Kayıt belirteçlerini ekle.** Bu dersin `ViT` sınıfına `kayit=R` argümanı ekle: *R* öğrenilen belirteç, konum gömmesi *eklenmeden* CLS'ten sonra araya girer; son LN'den sonra atılır. Parametre farkını hesapla. *R* = 4'te bir bloğun FLOP'u ne kadar artar? Konum gömmesi ara değerlemesi neden değişmez?

**Cevap:**

```
class ViTKayit(ViT):
    def __init__(self, R=4, **kw):
        super().__init__(**kw)
        self.R = R
        self.reg_token = nn.Parameter(torch.zeros(1, R, self.cls_token.shape[-1]))

    def forward(self, x, kayit=None):
        z = self.patch_embed(x)
        cls = self.cls_token.expand(z.shape[0], -1, -1)
        z = torch.cat([cls, z], dim=1) + self.pos_embed          # konum yalnız CLS + yamalara
        reg = self.reg_token.expand(z.shape[0], -1, -1)
        z = torch.cat([z[:, :1], reg, z[:, 1:]], dim=1)          # [CLS, r_1..r_R, yamalar]
        for blok in self.blocks:
            z = blok(z, kayit)
        z = self.norm(z)
        return self.head(z[:, 0])                                # kayıtlar atılır
```

Parametre farkı *RD* = 4·192 = 768. Belirteç sayısı 197 → 201. Blok FLOP'u 24·201·36 864 + 4·201²·192 = 177 831 936 + 31 027 968 = 208 859 904; artış 4 761 600, yani %2,3. Kayıtların konumu yoktur (bir kümedir; Bölüm 3'e göre aralarındaki sıra anlamsızdır); bu yüzden *E*ₚₒₛ yalnız CLS ve ızgara için kalır ve Bölüm 9'daki ara değerleme aynen çalışır. Belirteç sırası [CLS, kayıtlar, yamalar] `timm` ile aynıdır. Konum gömmesinin kurgusu farklıdır: `timm`, `no_embed_class=False` iken kayıtlara da gömme ekler; `vit_*_reg4_dinov2` modelleri hiçbir önek belirtecine eklemez.

**Medium yazısı fikri.** Başlık: "Bir görüntü 196 kelimedir: ViT'yi sıfırdan yazıp timm ağırlıklarıyla çalıştırmak." Üç şekil: (1) Şekil 2 gibi ViT akışı ve yama gömmenin evrişim olduğunun bir satırlık kanıtı; (2) Şekil 4 gibi *N*² belleğin çözünürlükle büyümesi; (3) Şekil 8 gibi kayıtsız ve kayıtlı DINOv2'de aykırı belirteç.

## Konu 2: Swin: pencereli hiyerarşik transformer

### Önce hatırla

Ön koşul: [Ders 0008](0008-oz-dikkat-ve-vit.html), [Ders 0007](0007-convnext.html) ve [Ders 0001](0001-evrisim-dolgu-adim-genisletme.html). Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 ([Ders 0008](0008-oz-dikkat-ve-vit.html)): ViT-S/16 224×224 girdide kaç belirteç (token) işler? Girdi 1024×1024 olunca bir başın dikkat matrisi kaç kat büyür?

**Soru 2.** Soru 2 ([Ders 0007](0007-convnext.html)): ConvNeXt-T'nin kökü (stem) ve aşamalar arası örnek seyreltme katmanı nedir? 224×224 girdide dört aşamanın çıkış şekli nedir?

**Soru 3.** Soru 3 ([Ders 0001](0001-evrisim-dolgu-adim-genisletme.html)): *C* kanaldan 2*C* kanala, çekirdek 2×2, adım 2, dolgu 0 evrişim. *H*×*W* girdide çıkış boyu, sapmasız parametre sayısı ve çıkış konumu başına MAC nedir? Bir girdi pikseli kaç pencereye girer?

### Neden gerekli

- **Yüksek çözünürlük.** Tespit ve bölütleme 800×1344 gibi girdilerle çalışır. 4×4 yamayla bu 67 200 belirteç eder. Tek bir küresel dikkat katmanının dikkat matrisi 3 başta, fp16'da 25 GiB tutar (kod 7. bölüm; Çıktıyı okuma 7. madde). ViT bu çözünürlükte çalışamaz.
- **Çok ölçek.** Tespit başlıkları (FPN, Ders 0015) adımı 4, 8, 16, 32 olan dört öznitelik haritası ister. ViT tek ölçekte, adım 16'da kalır. Swin, ResNet ile aynı dört haritayı verir; omurgayı değiştirmek için başlığa dokunmazsın.
- **Doğrusal maliyet.** Pencere içi dikkat, maliyeti belirteç sayısıyla doğrusal yapar. Görüntü kenarı iki katına çıkınca Swin-T'nin MAC'i 4{,}00 kat, ViT-S'ninki 4{,}91 kat artar (Kendin yap 2).
- **Mühendislik ayrıntısı.** Döngüsel kaydırma, maske ve göreli konum indeksi kısa ama hataya açık kodlardır. Yanlış bir `permute` ya da unutulmuş bir maske sessiz hata üretir: ağ eğitilir ama yanlış komşulara bakar.
- **Omurga seçimi.** Swin ile ConvNeXt aynı FLOP'ta benzer doğruluk verir; gecikme, bellek ve ağırlık lisansı farklıdır. Seçimi ölçerek yaparsın (Bölüm 13).

### Sezgi

Swin (Shifted windows), ViT'nin dikkat bloğunu korur, ama CNN'in iki alışkanlığını geri getirir: yerellik ve hiyerarşi (Swin §1; UDL §12.10.3).

- **Pencere içi dikkat (window attention).** Görüntü *M*×*M* yamalık örtüşmeyen pencerelere bölünür. Her belirteç yalnız kendi penceresindeki *M*² belirtece bakar. Evrişimin *k*×*k* çekirdeği gibi düşün; fark şu: ağırlıklar sabit değil, içeriğe göre dikkatle hesaplanır.
- **Kaydırılmış pencere (shifted window).** Yalnız sabit pencere kullanırsan pencereler hiç konuşmaz. Bir sonraki blokta pencere ızgarası (⌊*M*/2⌋, ⌊*M*/2⌋) kaydırılır. Yeni pencereler eski sınırların üzerine biner; bilgi komşu pencereye geçer (Şekil 1). İki blokta bir bu değişim, örtüşen evrişim pencerelerinin işini görür.
- **Döngüsel kaydırma (cyclic shift).** Kaydırılmış ızgarada kenar pencereleri küçüktür ve pencere sayısı artar. Hile: görüntüyü sola-yukarı döndür (`torch.roll`), sonra yine düzenli böl. Sayı aynı kalır. Kenardan sarılan parçalar birbirine komşu değildir; bir maske onları ayırır (Şekil 2).
- **Göreli konum sapması (relative position bias).** Dikkat logitine, iki belirteç arasındaki *göreli* konuma bağlı öğrenilen bir sayı eklenir. Aynı yer değiştirme her yerde aynı sapmayı alır. Evrişim çekirdeğinin öteleme eşdeğişirliğine benzer bir önyargıdır.
- **Yama birleştirme (patch merging).** Her aşama sonunda 2×2 komşu belirteç kanal ekseninde birleşir ve doğrusal katmanla 2*C*'ye iner. Çözünürlük yarıya, kanal iki katına çıkar. Bu, CNN'deki adımlı örnek seyreltmedir (Şekil 3).

Sonuç: *H*/4, *H*/8, *H*/16, *H*/32 çözünürlükte dört öznitelik haritası ve görüntü boyuyla doğrusal maliyet. Swin bu iki özelliği ViT'ye ekleyen ilk genel amaçlı omurgalardan biridir.

![8x8 yama ızgarasında düzenli ve kaydırılmış pencere bölmesi](gorsel/k2-sek-01.png)

*Şekil 1. Swin makalesinin Şekil 2'sindeki düzen. Sol: 8×8 yamalık haritada *M* = 4 ile dört pencere; dikkat yalnız pencere içinde. Sağ: sonraki blokta ızgara 2 yama kaydırılır ve 9 pencere çıkar. Ortadaki mavi pencere, soldaki dört pencerenin köşelerini içerir; kesikli eski sınırları geçer. Kenardaki turuncu pencereler küçüktür (2×2, 2×4, 4×2).*

### Matematik: adım adım

**Gösterim.** Bir aşamanın girdisi *h*×*w* yamalık bir ızgaradır; her yama *C* boyutlu bir belirteçtir. Belirteç dizisi `X ∈ ℝ^(hw×C)`. Pencere kenarı *M* yama (Swin'de 7). Kaydırma *s* = ⌊*M*/2⌋. Baş sayısı *n*ₕ, baş boyu *d* = *C*/*n*ₕ (Swin'de *d* = 32). Bu derste *h* yükseklik, *n*ₕ baş sayısıdır; karışmasın. Bu derste *M* pencere kenarı, *C* kanal sayısıdır (Swin makalesinin gösterimi); blok sayısı için "blok" kelimesini kullanıyoruz. Sayım birimi MAC'tir: bir çarpma ve bir toplama. Swin makalesindeki "FLOPs" sütunu da MAC sayar: Swin-T için 4,5G; bizim sayımımız 4,49G (Bölüm 10). Softmax, ölçekleme ve sapma eklemeleri sayılmaz (Swin §3.2, dipnot 3). İndisler 0'dan başlar.

**Temel kural (K).** (*n*×*k*) bir matrisi (*k*×*m*) bir matrisle çarpmak *n* *k* *m* MAC ister: *nm* çıkış elemanının her biri *k* çarpımın toplamıdır.

#### 1. Küresel öz-dikkatin maliyeti: denklem (1)

Öz-dikkat (Attention §3.2.1, denklem (1); Ders 0008): Attention(*Q*, *K*, *V*) = softmax(*QK*ᵀ/√*d*) *V*. Çok başlı dikkat (multi-head self-attention, MSA) bunu her başta ayrı yapar ve çıkışları birleştirir (Attention §3.2.2).

![Türetme kartı: 1. Küresel öz-dikkatin maliyeti: denklem (1)](gorsel/k2-tur-01.png)

*Türetme kartı: Küresel öz-dikkatin maliyeti: denklem (1) (adımlar numaralı).*

#### 2. Pencere içi dikkatin maliyeti: denklem (2)

![Türetme kartı: 2. Pencere içi dikkatin maliyeti: denklem (2)](gorsel/k2-tur-02.png)

*Türetme kartı: Pencere içi dikkatin maliyeti: denklem (2) (adımlar numaralı, sonuç kutusu en altta).*

#### 3. Swin bloğu ve aşama başına maliyet

Swin bloğu, ViT'nin ön-normalizasyonlu (pre-norm) bloğudur; yalnız MSA yerine W-MSA ya da SW-MSA gelir (Swin §3.1, Şekil 3b). İki ardışık blok (Swin denklem (3)):

![Formül: \begin{aligned} \hat z^{l} &= \mathrm{W\text{-}MSA}\big(\mathrm{LN}(z^{l-1})\big) + z^{l-1}, & z^{l} &= \mathrm{MLP}\big(\mathrm{LN}(\hat z^{l})\big) + \hat z^{l},\\ \hat z^{l+1} &= \mathrm{SW\text{-}MSA}\big(\mathrm{LN}(z^{l})\big) + z^{l}, & z^{l+1} &= \mathrm{MLP}\big(\mathrm{LN}(\hat z^{l+1})\big) + \hat z^{l+1}. \end{aligned}](gorsel/k2-form-01.png)

LN, LayerNorm'dur ([Aşama 3, Ders 0017](../../asama-3/lessons/0017-layernorm-groupnorm-rmsnorm.html)); +*z* artık bağlantıdır ([Aşama 3, Ders 0018](../../asama-3/lessons/0018-artik-baglantilar.html)). MLP iki doğrusal katman ve aradaki GELU'dur; genişletme oranı *α* = 4 (Swin §3.3).

![Türetme kartı: 3. Swin bloğu ve aşama başına maliyet](gorsel/k2-tur-03.png)

*Türetme kartı: Swin bloğu ve aşama başına maliyet (adımlar numaralı).*

#### 4. Kaydırılmış pencere: neden ve ne kadar

![Türetme kartı: 4. Kaydırılmış pencere: neden ve ne kadar](gorsel/k2-tur-04.png)

*Türetme kartı: Kaydırılmış pencere: neden ve ne kadar (adımlar numaralı).*

#### 5. Döngüsel kaydırma ve maske: denkliğin ispatı

Bir eksende çalışalım; iki eksen bağımsızdır ve sonuç çarpımla 2B'ye geçer. *h*, *M*'ye bölünsün, 1 ≤ *s* < *M*.

![Türetme kartı: 5. Döngüsel kaydırma ve maske: denkliğin ispatı](gorsel/k2-tur-05.png)

*Türetme kartı: Döngüsel kaydırma ve maske: denkliğin ispatı (adımlar numaralı).*

**Maskenin kod tarifi.** Orijinal kod (ve `timm`) kimlik yerine bant etiketi kullanır: kaydırılmış dizide satırları `slice(0, -M)`, `slice(-M, -s)`, `slice(-s, None)` diye üç banda böler, sütunlara da aynısını yapar ve 9 etiket verir. Birinci bant birçok pencereyi kapsar ama aynı etiketi taşır. Bu sorun değildir: maske yalnız *aynı pencere içindeki* belirteçleri karşılaştırır. Son düzenli pencerede [*h* − *M*, *h* − *s*) ve [*h* − *s*, *h*) bantları, Adım 4'teki iki parçadır. İki tarif aynı maskeyi üretir; kod bunu denetler.

**−∞ yerine −100.** `timm` ve orijinal kod −100 ekler. *e*⁻¹⁰⁰ ≈ 3,7×10⁻⁴⁴: float32'de bile softmax ağırlığı pratikte sıfırdır. Sonlu sayı, bütün satır maskeli olursa doğacak 0/0 = NaN'ı önler. Bu dersin kodu −∞ kullanır; satırda her zaman en az bir izinli eleman vardır (Adım 6).

![4x4 haritada döngüsel kaydırma, pencere kimlikleri ve maske](gorsel/k2-sek-02.png)

*Şekil 2. Elle örnek: 4×4 harita, *M* = 2, *s* = 1. Sol: her belirtecin naif kaydırılmış penceresinin kimliği, `(g_(satır) + 1)·3 + (g_(sütun) + 1)`; kesikli çizgiler naif pencere sınırları. Orta: `roll(-1, -1)` sonrası dizi ve düzenli pencereler P0-P3. Sağ: P3, orijinal görüntünün dört köşesini toplar. Köşeler birbirine komşu değildir; maske her belirteci yalnız kendisine baktırır. Bu, Swin makalesinin Şekil 4'ündeki A, B, C parçalarının küçük hâlidir.*

#### 6. Göreli konum sapması ve indeksi: denklem (4)

![Türetme kartı: 6. Göreli konum sapması ve indeksi: denklem (4)](gorsel/k2-tur-06.png)

*Türetme kartı: Göreli konum sapması ve indeksi: denklem (4) (adımlar numaralı).*

#### 7. Yama birleştirme: örnek seyreltme

![Türetme kartı: 7. Yama birleştirme: örnek seyreltme](gorsel/k2-tur-07.png)

*Türetme kartı: Yama birleştirme: örnek seyreltme (adımlar numaralı).*

#### 8. Dört aşamalı hiyerarşi ve FPN'e uygunluk

Yama bölme (patch partition) 4×4 piksel yamaları 4·4·3 = 48 boyutlu vektöre çevirir; doğrusal gömme 48 → *C* yapar. İkisi birlikte 4×4, adım 4 evrişimdir. Swin-T'de (Swin §3.1, Şekil 3a, Ek Tablo 7):

![Tablo](gorsel/k2-tab-01.png)

- **Baş sayısı.** *d* = 32 sabittir (Swin §3.3); *n*ₕ = *C*/32: 3, 6, 12, 24.
- **Son aşamada tek pencere.** 224 girdide 4. aşama 7×7'dir: harita tek penceredir. Kaydırma anlamsızdır; uygulama kaydırmayı kapatır (`timm`: harita ≤ *M* ise kaydırma 0). Bu aşamadaki dikkat fiilen küreseldir.
- **FPN'e uygunluk.** FPN (Ders 0015) ResNet'in C2-C5 haritalarını alır: adım 4, 8, 16, 32. Swin'in dört çıkışı aynı adımlardadır. Tespit kütüphaneleri omurgayı değiştirir, başlığa dokunmaz (Swin §3.1; §4.2). ViT ve DeiT tek ölçekte (adım 16) kalır; Swin makalesi DeiT-S'yi tespitte kullanmak için ters evrişim katmanlarıyla yapay bir hiyerarşi kurar (Tablo 2, † işareti).
- **Sınıflandırma.** Sınıf belirteci yoktur. Son haritanın küresel ortalaması ve doğrusal sınıflandırıcı kullanılır (Swin Ek A2.1; UDL §12.10.3).

![Swin-T'nin dört aşamalı hiyerarşisi, FPN'e giden çıkışlar ve ViT'nin tek ölçeği](gorsel/k2-sek-03.png)

*Şekil 3. Swin-T'nin hiyerarşisi (Swin Şekil 3a ve Ek Tablo 7). Her yama birleştirme ızgarayı yarıya, kanalı iki katına çıkarır. Dört aşamanın çıkışı (yeşil çizgiler) ResNet'in C2-C5 haritalarıyla aynı adımdadır; FPN'e doğrudan bağlanır. Alttaki ViT tek ölçek üretir.*

#### 9. Swin-T/S/B yapılandırması ve parametre sayımı

Swin §3.3: hepsinde *M* = 7, *d* = 32, *α* = 4.

![Tablo](gorsel/k2-tab-02.png)

Swin-L: *C* = 192, blok 2, 2, 18, 2; yalnız ImageNet-22K ön eğitimiyle verilir (197M, 103,9G, 384² girdide %87,3; Swin Tablo 1b). Swin-T ve Swin-S'nin karmaşıklığı ResNet-50 (DeiT-S) ve ResNet-101'e yakındır (Swin §3.3).

![Türetme kartı: 9. Swin-T/S/B yapılandırması ve parametre sayımı](gorsel/k2-tur-08.png)

*Türetme kartı: Swin-T/S/B yapılandırması ve parametre sayımı (adımlar numaralı).*

#### 10. Swin-T'nin MAC sayısı

![Türetme kartı: 10. Swin-T'nin MAC sayısı](gorsel/k2-tur-09.png)

*Türetme kartı: Swin-T'nin MAC sayısı (adımlar numaralı).*

#### 11. Tespit ve bölütleme omurgası olarak kullanım

- **Değiştirilen tek şey omurga.** Swin makalesi dört tespit çerçevesinde (Cascade Mask R-CNN, ATSS, RepPoints v2, Sparse R-CNN) yalnız ResNet-50'yi Swin-T ile değiştirir. Kutu AP her çerçevede 3,4-4,2 puan artar (Swin Tablo 2a). Cascade Mask R-CNN'de R-50 46,3, Swin-T 50,5 kutu AP; DeiT-S† 48,0 (Tablo 2b). ADE20K'de UperNet ile Swin-T 46,1, Swin-S 49,3 mIoU; DeiT-S† 44,0 (Tablo 3).
- **Girdi boyu.** COCO eğitiminde kısa kenar 480-800, uzun kenar en çok 1333 (Swin §4.2). 800×1344 girdide aşama 1, 200×336 = 67 200 belirteçtir. Pencereli dikkat terimi 2·49·67 200·96 ≈ 0,63 GMAC; küresel olsaydı 2·67 200²·96 ≈ 867 GMAC olurdu. Swin'in tespitte kullanılabilmesinin nedeni budur.
- **Dolgu.** 200, 7'ye bölünmez; harita 203'e dolgulanır (Swin dipnot 4). Yama birleştirme de tek boyda dolgu ister. Tespit kütüphaneleri girdiyi 32'nin katına dolgular.
- **Sistem düzeyi.** En iyi COCO sonucu: Swin-L, HTC++, ImageNet-22K ön eğitimi, son aşamaya ek küresel dikkat katmanı ve çok ölçekli testle test-dev'de 58,7 kutu AP (Swin Tablo 2c; Ek A2.2). Bu dersin konusu omurgadır; tespit başlıkları Ders 0015-0020'de, bölütleme Ders 0024-0026'da anlatılır.

#### 12. Swin ile ConvNeXt: aynı FLOP'ta karşılaştırma

ConvNeXt makalesi, ResNet-50'yi Swin-T'nin FLOP düzeyinde (4,5G) adım adım modernleştirir ve dikkat eklemeden Swin'i geçer (ConvNeXt §2; D2L §7.7). Aynı FLOP'ta sonuçlar:

![Tablo](gorsel/k2-tab-03.png)

- **ADE20K notu.** ConvNeXt Tablo 4 değerleri çok ölçekli testle ve Swin GitHub deposundan alınmıştır; Swin makalesi Swin-T için 46,1 verir (Swin Tablo 3; Bölüm 11).
- **Yorum.** Aynı FLOP'ta doğruluk farkı küçüktür ve ConvNeXt lehinedir. ConvNeXt makalesine göre Swin ve ConvNeXt'in ViT'ye göre daha iyi doğruluk-FLOP dengesi dikkatten değil, evrişimsel önyargıdan (yerellik, hiyerarşi) gelir (ConvNeXt §4 "Remarks on model efficiency"; D2L §7.7). Eğitim reçetesinin payı ConvNeXt §2.1'de ölçülür.
- **Bellek.** Cascade Mask R-CNN eğitiminde, GPU başına batch 2 ile tepe bellek ConvNeXt-B için 17,4 GB, Swin-B için 18,5 GB (ConvNeXt §4).
- **Swin'in avantajı.** Swin bir transformer'dır: ConvNeXt Ek F'ye göre çok kipli öğrenmede çapraz dikkatle kipler arası etkileşimi modellemeye ve ayrık, seyrek ya da yapılandırılmış çıktılı görevlere daha esnek uyar. Bu ders kodunda iki modelin gecikme ve belleği aynı GPU'da ölçülür (kod 9. bölüm çıktısı).

#### 13. Omurga seçimi: doğruluk, gecikme, bellek, lisans

![Türetme kartı: 13. Omurga seçimi: doğruluk, gecikme, bellek, lisans](gorsel/k2-tur-10.png)

*Türetme kartı: Omurga seçimi: doğruluk, gecikme, bellek, lisans (adımlar numaralı).*

### Elle örnek

4×4 yamalık harita, *M* = 2, *s* = 1, *C* = 1. Belirteç numarası 4·satır + sütun. Her sonuç kodun 1-7. bölümünde aynen basılır.

![Türetme kartı: ](gorsel/k2-tur-11.png)

*Türetme kartı:  (adımlar numaralı).*

### Kod: sıfırdan ve doğrulama

Dosya: `asama-5/kod/0009_swin_pencere.py`. GPU kullandığı için tek GPU süreci kilidiyle çalışır: `asama-5\.venv-gpu\Scripts\python.exe araclar\gpu_calistir.py asama-5\.venv-gpu\Scripts\python.exe asama-5\kod\0009_swin_pencere.py`. Tek çalıştırma birkaç dakikanın altındadır; sürecin tepe GPU ayrımı 3,35 GB. Tohum sabit (`torch.manual_seed(0)`, `np.random.seed(0)`). Ortam: Python 3.12.10, PyTorch 2.15.0+cu132, timm 1.0.31, NumPy 2.5.4, OpenCV 5.1.0, Matplotlib 3.11.2; GPU RTX 5070 Ti. Ağırlık indirilmez: parametre, MAC, gecikme ve bellek ağırlığın değerine bağlı değildir; lisans `timm`'in ağırlık kaydından okunur. Görüntü: `asama-4/veri/opencv/fruits.jpg`.

**Yardımcı fonksiyonlar ve sınıflar.**

- `mac_say(model, *girdi)`: `torch.utils.flop_counter.FlopCounterMode` matris çarpımı ve evrişim FLOP'larını sayar (1 MAC = 2 FLOP); ikiye bölünür. Softmax, LN, sapma eklemesi sayılmaz; denklem (1)-(2) de saymaz.
- `pencere_bol(x, M)`: (*B*, *H*, *W*, *C*) → (*B*, *H*/*M*, *M*, *W*/*M*, *M*, *C*) `view`; `permute(0, 1, 3, 2, 4, 5)` iki pencere indisini öne alır; `reshape(-1, M, M, C)`. Pencereler satır sırasıyla, batch dışta dizilir.
- `pencere_birlestir(w, M, H, W)`: aynı `permute`'un tersi. Bu permütasyon kendi tersidir (2. ve 3. ekseni takas eder).
- `kaydirma_maskesi(H, W, M, s)`: Bölüm 5'in tarifi. *g*(*i*) = ⌊(*i* − *s*)/*M*⌋ her eksende (`rounding_mode="floor"`, negatif için doğru taban); kimlik `(g_y + 1)(W/M + 1) + (g_x + 1)`; `roll(-s, -s)`; pencereye böl; izin = kimlik eşitliği. `timm`'in bant-etiketi tarifinden bağımsız yazıldı; ikisi karşılaştırılır.
- `goreli_indeks(M)`: pencere içi konumlar *p* ∈ {0..*M* − 1}², Δ = *p*ᵢ − *p*ⱼ, *ι* = (Δ*y* + *M* − 1)(2*M* − 1) + (Δ*x* + *M* − 1).
- `PencereDikkati`: qkv doğrusal katmanı, *QK*ᵀ/√*d*, sapma tablosundan *B* (`tablo[indeks].view(N, N, h).permute(2, 0, 1)`), isteğe bağlı maske (`masked_fill(~izin, -inf)`), softmax, *AV*, çıkış izdüşümü. Maske `(n_W, N, N)` şeklindedir; logit `(B·n_W, h, N, N)`'den `(B, n_W, h, N, N)`'ye açılıp yayılır (broadcast). Parametre adları `timm` ile aynıdır; böylece `load_state_dict(strict=True)` çalışır.
- `SwinBlok`: denklem (3)'ün yarısı. `dikkat`: LN sonrası `roll(-s)`, böl, dikkat, birleştir, `roll(+s)`. `maske=False` seçeneği Hata 2'yi üretmek içindir.
- `dogrudan_kaydirilmis(y, att, M, s)`: denetim yolu. Kaydırma, roll ve pencere bölme *yoktur*: bütün *HW* belirteç arasında küresel dikkat hesaplanır; yalnız aynı naif kaydırılmış penceredeki çiftlere izin verilir. Sapma orijinal koordinattaki Δ'dan okunur. Bölüm 5'in önermesine göre bu yol, `SwinBlok.dikkat` ile aynı sonucu vermelidir.
- `YamaBirlestir`: *x*₀, *x*₁, *x*₂, *x*₃ dilimleri, `cat`, LN(4*C*), sapmasız doğrusal 4*C* → 2*C*.
- `KureselDikkat`, `omega_msa`, `omega_wmsa`: maliyet ölçümü için küresel dikkat ve denklem (1)-(2).
- `swin_param`, `swin_mac`: Bölüm 9-10'un formülleri. Son aşamada pencere min(*M*, *n*) alınır.
- `gecikme(fn, isinma, tekrar)`: ısınma, her tekrarda `torch.cuda.synchronize`, ortanca (Ders 0006). `tepe_bellek(fn)`: çağrı öncesi ayrılmış belleği düşerek `max_memory_allocated` farkı.

**Bölümler ve eşikler.**

1. Pencere bölme ve birleştirme: elle 4×4 örnek, permute'süz yanlış bölme; `torch.equal` ile birebir eşitlik (gidiş-dönüş ve `timm`).
2. Maske: elle örnek (4×4, *M* = 2, *s* = 1); `timm` maskesiyle birebir (4×4 ve 56×56); maskeli softmax sayıları.
3. Göreli indeks: *M* = 2 matrisi, `timm` ile birebir; *M* = 7'de farklı indeks sayısı 169.
4. Denklik (float64, 8×8, *M* = 4, *s* = 2, Swin Şekil 2 ayarı; sapma tablosu 𝒩(0, 1) ile büyütüldü ki etkisi görünsün): döngüsel kaydırma + maske ile doğrudan yol. Eşik 10⁻¹². Maskesiz sürüm yanlış belirteçleri sayar.
5. Tam blok (float64, 56×56×96, *s* = 0 ve *s* = 3): `timm.SwinTransformerBlock` ağırlıkları sıfırdan bloğa yüklenir. Eşik 10⁻¹⁰.
6. Yama birleştirme: sıra `timm` ile birebir; çıkış farkı; LN'siz kısım `F.conv2d(k=2, s=2)` ile (float32, eşik 10⁻⁴).
7. Maliyet: `FlopCounterMode` ile denklem (1)-(2) (56 ve 112); COCO tipi girdi; Swin-T/S/B parametre ve MAC formülü `timm` ile birebir.
8. GPU: küresel ve pencereli dikkat, fp16, batch 1, 10 ısınma, 50 tekrar.
9. Omurgalar: parametre, MAC, öznitelik adımları, ağırlık lisansı; batch 1 fp32 gecikme (20 ısınma, 100 tekrar), batch 32 fp16 gecikme, çıkarım ve eğitim (ileri + geri) tepe belleği; 224/512/1024 taraması (batch 8, fp16).
10. Şekiller (PNG).

```
"""Ders 0009 — Swin: pencereli hiyerarşik transformer.

Bölümler:
  1. Pencereye bölme ve geri birleştirme (view/permute); elle 4x4 örnek; timm ile karşılaştırma
  2. Döngüsel kaydırma ve dikkat maskesi sıfırdan; elle 4x4 örnek; timm maskesiyle karşılaştırma
  3. Göreli konum sapması: indeks tablosu sıfırdan; timm ile karşılaştırma
  4. Denklik: döngüsel kaydırma + maske = kaydırılmış pencerelerle doğrudan (küresel, maskeli) dikkat
  5. Tam Swin bloğu sıfırdan; timm bloğuyla aynı ağırlıkla karşılaştırma
  6. Yama birleştirme sıfırdan; timm ile ve 2x2 adım 2 evrişimle karşılaştırma
  7. Maliyet: denklem (1)-(2) ile FlopCounterMode; Swin-T/S/B parametre ve MAC formülü
  8. GPU: küresel ve pencereli dikkatin gecikme ve tepe belleği, belirteç sayısına göre
  9. Omurga tablosu: ResNet-50, ConvNeXt-T, ViT-S/16, Swin-T (parametre, MAC, gecikme, bellek, lisans)
  10. Şekiller: pencere ve kaydırma (fruits.jpg), maliyet, omurga

Çalıştırma (GPU, tek süreç kilidiyle):
  asama-5/.venv-gpu/Scripts/python.exe araclar/gpu_calistir.py asama-5/.venv-gpu/Scripts/python.exe asama-5/kod/0009_swin_pencere.py
"""
import math
import os
import time

import cv2
import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import timm  # noqa: E402
from timm.models import swin_transformer as ts  # noqa: E402
from torch.utils.flop_counter import FlopCounterMode  # noqa: E402

torch.manual_seed(0)
np.random.seed(0)
torch.set_printoptions(precision=4, linewidth=120)
KOK = os.path.dirname(os.path.abspath(__file__))
CIKTI = os.path.join(KOK, "cikti")
GORUNTU = os.path.join(KOK, "..", "..", "asama-4", "veri", "opencv", "fruits.jpg")
GPU = torch.cuda.is_available()
print(f"torch {torch.__version__}, timm {timm.__version__}, numpy {np.__version__}, "
      f"GPU: {torch.cuda.get_device_name(0) if GPU else 'yok'}")


def mac_say(model, *girdi):
    """FlopCounterMode FLOP sayar (1 çarpma + 1 toplama = 2 FLOP); MAC = FLOP / 2."""
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        model(*girdi)
    return fc.get_total_flops() // 2


def param_say(model):
    return sum(p.numel() for p in model.parameters())


# ---------------------------------------------------------------------------
# 1. Pencereye bölme ve geri birleştirme
# ---------------------------------------------------------------------------
print("\n=== 1. Pencereye bölme ve geri birleştirme ===")


def pencere_bol(x, M):
    """(B, H, W, C) -> (B*nW, M, M, C). nW = (H/M)(W/M); pencereler satır sırasıyla, B dışta."""
    B, H, W, C = x.shape
    x = x.view(B, H // M, M, W // M, M, C)      # (B, pencere satırı, iç satır, pencere sütunu, iç sütun, C)
    x = x.permute(0, 1, 3, 2, 4, 5)             # (B, pencere satırı, pencere sütunu, iç satır, iç sütun, C)
    return x.reshape(-1, M, M, C)


def pencere_birlestir(w, M, H, W):
    """pencere_bol'un tersi: (B*nW, M, M, C) -> (B, H, W, C)."""
    C = w.shape[-1]
    x = w.view(-1, H // M, W // M, M, M, C)     # (B, pencere satırı, pencere sütunu, iç satır, iç sütun, C)
    x = x.permute(0, 1, 3, 2, 4, 5)             # iç satırı pencere satırının yanına geri koy
    return x.reshape(-1, H, W, C)


x = torch.arange(16).view(1, 4, 4, 1)
print("girdi 4x4 (C=1):\n", x[0, :, :, 0])
w = pencere_bol(x, 2)
print("M=2 pencereleri (her satır bir pencere, satır sırasıyla):\n", w.view(4, 4))
yanlis = x.reshape(-1, 2, 2, 1)                 # permute'süz: bellekteki ardışık 4 sayıyı pencere sanar
print("permute'süz yanlış bölme:\n", yanlis.view(4, 4))
print("geri birleştirme birebir:", torch.equal(pencere_birlestir(w, 2, 4, 4), x))
xr = torch.randn(2, 56, 56, 96)
wr = pencere_bol(xr, 7)
print(f"(2, 56, 56, 96), M=7 -> {tuple(wr.shape)}; geri birleştirme birebir: "
      f"{torch.equal(pencere_birlestir(wr, 7, 56, 56), xr)}; timm window_partition ile birebir: "
      f"{torch.equal(wr, ts.window_partition(xr, (7, 7)))}; timm window_reverse ile birebir: "
      f"{torch.equal(pencere_birlestir(wr, 7, 56, 56), ts.window_reverse(wr, (7, 7), 56, 56))}")

# ---------------------------------------------------------------------------
# 2. Döngüsel kaydırma ve dikkat maskesi
# ---------------------------------------------------------------------------
print("\n=== 2. Döngüsel kaydırma ve dikkat maskesi ===")


def kaydirma_maskesi(H, W, M, s):
    """Kaydırılmış bölmede her belirtecin pencere kimliği, orijinal koordinatta:
    g(i) = floor((i - s) / M) in {-1, 0, ..., H/M - 1}. Kimlik = (g_satır + 1) * (W/M + 1) + (g_sütun + 1).
    Döngüsel kaydırmadan (roll -s) sonra kimlik haritası da kayar; aynı pencereye düşen iki belirteç
    yalnız kimlikleri eşitse birbirine bakabilir. Dönüş: kimlik, kaydırılmış kimlik, izin (nW, M², M²)."""
    gi = torch.div(torch.arange(H) - s, M, rounding_mode="floor")
    gj = torch.div(torch.arange(W) - s, M, rounding_mode="floor")
    kimlik = (gi[:, None] + 1) * (W // M + 1) + (gj[None, :] + 1)          # (H, W)
    kimlik_k = torch.roll(kimlik, shifts=(-s, -s), dims=(0, 1))            # pencereye bölünecek dizi
    pk = pencere_bol(kimlik_k.view(1, H, W, 1), M).reshape(-1, M * M)      # (nW, M²)
    izin = pk[:, :, None] == pk[:, None, :]                                # (nW, M², M²)
    return kimlik, kimlik_k, izin


kim, kim_k, izin = kaydirma_maskesi(4, 4, 2, 1)
print("H=W=4, M=2, s=1. Orijinal koordinatta kaydırılmış pencere kimliği:\n", kim)
print("roll(-1, -1) sonrası kimlik (pencereye bölünen dizi):\n", kim_k)
print("pencere başına kimlikler (satır sırasıyla):\n", pencere_bol(kim_k.view(1, 4, 4, 1), 2).view(4, 4))
for n in range(4):
    print(f"pencere {n} izin matrisi (1 = bakabilir):\n", izin[n].int())
blok = ts.SwinTransformerBlock(dim=4, input_resolution=(4, 4), num_heads=1, window_size=2, shift_size=1)
print("timm maskesi (0 / -100) ile izin aynı:", torch.equal(blok.attn_mask == 0, izin))
_, _, izin56 = kaydirma_maskesi(56, 56, 7, 3)
blok56 = ts.SwinTransformerBlock(dim=96, input_resolution=(56, 56), num_heads=3, window_size=7, shift_size=3)
print(f"56x56, M=7, s=3: izin şekli {tuple(izin56.shape)}; timm ile aynı: "
      f"{torch.equal(blok56.attn_mask == 0, izin56)}")
karisik = (~izin56).flatten(1).any(1)
print(f"maske içeren pencere: {int(karisik.sum())} / {izin56.shape[0]}; "
      f"engellenen çift oranı: {float((~izin56).float().mean()):.4f}")
# Elle örnekteki softmax: logitler [1, 2, 0, 1], yalnız 0 ve 2 izinli
lg = torch.tensor([1.0, 2.0, 0.0, 1.0], dtype=torch.float64)
iz = torch.tensor([True, False, True, False])
print("maskeli softmax (-inf):", lg.masked_fill(~iz, float("-inf")).softmax(0))
print("maskeli softmax (-100):", (lg + torch.where(iz, 0.0, -100.0)).softmax(0))
print("maskesiz softmax       :", lg.softmax(0))

# ---------------------------------------------------------------------------
# 3. Göreli konum sapması, pencere dikkati, Swin bloğu
# ---------------------------------------------------------------------------
print("\n=== 3. Göreli konum indeksi ===")


def goreli_indeks(M):
    """B_ij = B̂[Δy + M - 1, Δx + M - 1]; düzleştirilmiş indeks (Δy + M - 1)(2M - 1) + (Δx + M - 1)."""
    y, xx = torch.meshgrid(torch.arange(M), torch.arange(M), indexing="ij")
    p = torch.stack([y.flatten(), xx.flatten()], 1)          # (M², 2): pencere içi konumlar, satır sırasıyla
    d = p[:, None, :] - p[None, :, :]                         # (M², M², 2): Δ = p_i - p_j
    return (d[..., 0] + M - 1) * (2 * M - 1) + (d[..., 1] + M - 1)


print("M=2 indeks matrisi:\n", goreli_indeks(2))
print("timm ile aynı (M=2, M=7):", torch.equal(goreli_indeks(2), ts.get_relative_position_index(2, 2)),
      torch.equal(goreli_indeks(7), ts.get_relative_position_index(7, 7)))
i7 = goreli_indeks(7)
print(f"M=7: B girdi sayısı {i7.numel()}, farklı indeks {i7.unique().numel()} = (2M-1)^2 = {13 ** 2}, "
      f"aralık [{int(i7.min())}, {int(i7.max())}]")
print(f"öteleme: ((0,0),(0,1)) indeksi {int(i7[0, 1])}, ((5,5),(5,6)) indeksi {int(i7[5 * 7 + 5, 5 * 7 + 6])}")


class PencereDikkati(nn.Module):
    """W-MSA: pencere içinde çok başlı öz-dikkat + göreli konum sapması. Adlar timm ile aynı."""

    def __init__(self, C, h, M):
        super().__init__()
        self.h, self.d = h, C // h
        self.qkv = nn.Linear(C, 3 * C)
        self.proj = nn.Linear(C, C)
        self.relative_position_bias_table = nn.Parameter(torch.randn((2 * M - 1) ** 2, h) * 0.02)
        self.register_buffer("indeks", goreli_indeks(M), persistent=False)

    def sapma(self):
        N = self.indeks.shape[0]
        return self.relative_position_bias_table[self.indeks.view(-1)].view(N, N, self.h).permute(2, 0, 1)

    def forward(self, x, izin=None):              # x: (B*nW, N, C); izin: (nW, N, N) bool
        Bn, N, C = x.shape
        q, k, v = self.qkv(x).view(Bn, N, 3, self.h, self.d).permute(2, 0, 3, 1, 4)   # her biri (Bn, h, N, d)
        a = q @ k.transpose(-2, -1) / math.sqrt(self.d) + self.sapma()                # (Bn, h, N, N)
        if izin is not None:
            nW = izin.shape[0]
            a = a.view(-1, nW, self.h, N, N).masked_fill(~izin[None, :, None], float("-inf")).view(-1, self.h, N, N)
        a = a.softmax(-1)
        return self.proj((a @ v).transpose(1, 2).reshape(Bn, N, C))


class Mlp(nn.Module):
    def __init__(self, C, oran=4):
        super().__init__()
        self.fc1, self.act, self.fc2 = nn.Linear(C, oran * C), nn.GELU(), nn.Linear(oran * C, C)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class SwinBlok(nn.Module):
    """Denklem (3)'ün bir yarısı: z^ = (S)W-MSA(LN(z)) + z, z' = MLP(LN(z^)) + z^."""

    def __init__(self, C, h, M, s, H, W):
        super().__init__()
        self.M, self.s = M, s
        self.norm1, self.attn = nn.LayerNorm(C), PencereDikkati(C, h, M)
        self.norm2, self.mlp = nn.LayerNorm(C), Mlp(C)
        self.register_buffer("izin", kaydirma_maskesi(H, W, M, s)[2] if s else None, persistent=False)

    def dikkat(self, y, maske=True):
        B, H, W, C = y.shape
        M, s = self.M, self.s
        if s:
            y = torch.roll(y, shifts=(-s, -s), dims=(1, 2))         # döngüsel kaydırma (sola-yukarı)
        yw = pencere_bol(y, M).reshape(-1, M * M, C)                 # (B*nW, M², C)
        yw = self.attn(yw, self.izin if maske else None)
        y = pencere_birlestir(yw.view(-1, M, M, C), M, H, W)
        if s:
            y = torch.roll(y, shifts=(s, s), dims=(1, 2))           # ters kaydırma
        return y

    def forward(self, x):                                            # x: (B, H, W, C)
        x = x + self.dikkat(self.norm1(x))
        return x + self.mlp(self.norm2(x))


print("\n=== 4. Denklik: döngüsel kaydırma + maske = kaydırılmış pencerelerde doğrudan dikkat ===")
torch.manual_seed(0)
H = W = 8
M, s, C, h = 4, 2, 8, 2
bl = SwinBlok(C, h, M, s, H, W).double()
with torch.no_grad():
    bl.attn.relative_position_bias_table.normal_(0, 1.0)         # sapma etkisi görünsün
y = torch.randn(2, H, W, C, dtype=torch.float64)


def dogrudan_kaydirilmis(y, att, M, s):
    """Küresel dikkat; belirteç i yalnız aynı kaydırılmış penceredeki j'ye bakar (g(i) eşitliği).
    Sapma: orijinal koordinatta Δ ile aynı tablodan. Kaydırma, roll, pencere bölme yok."""
    B, H, W, C = y.shape
    g = torch.div(torch.arange(H) - s, M, rounding_mode="floor")
    gy, gx = torch.meshgrid(g, g, indexing="ij")
    ky, kx = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
    grup = torch.stack([gy.flatten(), gx.flatten()], 1)
    konum = torch.stack([ky.flatten(), kx.flatten()], 1)
    izin = (grup[:, None] == grup[None, :]).all(-1)                          # (HW, HW)
    d = (konum[:, None] - konum[None, :]).clamp(-(M - 1), M - 1)             # izinli çiftte zaten aralıkta
    ind = (d[..., 0] + M - 1) * (2 * M - 1) + (d[..., 1] + M - 1)
    sap = att.relative_position_bias_table[ind.view(-1)].view(H * W, H * W, att.h).permute(2, 0, 1)
    z = y.reshape(B, H * W, C)
    q, k, v = att.qkv(z).view(B, H * W, 3, att.h, att.d).permute(2, 0, 3, 1, 4)
    a = (q @ k.transpose(-2, -1) / math.sqrt(att.d) + sap).masked_fill(~izin, float("-inf")).softmax(-1)
    return att.proj((a @ v).transpose(1, 2).reshape(B, H * W, C)).view(B, H, W, C), izin


with torch.no_grad():
    yd, izin_d = dogrudan_kaydirilmis(y, bl.attn, M, s)
    yk = bl.dikkat(y)
    ym = bl.dikkat(y, maske=False)
naif = (math.ceil(H / M) + 1) ** 2
print(f"H=W=8, M=4, s=2: düzenli pencere {(H // M) ** 2}, naif kaydırılmış pencere {naif} "
      f"(oran {naif / (H // M) ** 2:.2f}), döngüsel kaydırmada {(H // M) ** 2}")
print(f"en büyük fark (kaydırma+maske vs doğrudan): {float((yk - yd).abs().max()):.2e}  [eşik 1e-12]")
fark = (ym - yd).abs().amax(-1)
print(f"maskesiz döngüsel kaydırma: en büyük fark {float(fark.max()):.3f}; yanlış belirteç "
      f"{int((fark > 1e-9).sum())} / {fark.numel()}")
print("doğrudan yöntemde her belirtecin izinli komşu sayısı (8x8):\n", izin_d.sum(1).view(8, 8))

print("\n=== 5. Tam Swin bloğu: sıfırdan ile timm ===")
torch.manual_seed(0)
for s_ in (0, 3):
    tb = ts.SwinTransformerBlock(dim=96, input_resolution=(56, 56), num_heads=3, window_size=7,
                                 shift_size=s_).double().eval()
    with torch.no_grad():
        tb.attn.relative_position_bias_table.normal_(0, 1.0)
    bz = SwinBlok(96, 3, 7, s_, 56, 56).double().eval()
    sonuc = bz.load_state_dict(tb.state_dict(), strict=True)
    xx = torch.randn(2, 56, 56, 96, dtype=torch.float64)
    with torch.no_grad():
        fk = float((bz(xx) - tb(xx)).abs().max())
    print(f"kaydırma s={s_}: state_dict birebir yüklendi ({sonuc}); en büyük fark {fk:.2e}  [eşik 1e-10]")

# ---------------------------------------------------------------------------
# 6. Yama birleştirme
# ---------------------------------------------------------------------------
print("\n=== 6. Yama birleştirme ===")


class YamaBirlestir(nn.Module):
    """2x2 komşu belirteci kanal ekseninde birleştir (4C), LN, doğrusal 4C -> 2C (sapmasız)."""

    def __init__(self, C):
        super().__init__()
        self.norm = nn.LayerNorm(4 * C)
        self.reduction = nn.Linear(4 * C, 2 * C, bias=False)

    @staticmethod
    def birlestir(x):                                  # (B, H, W, C) -> (B, H/2, W/2, 4C)
        x0 = x[:, 0::2, 0::2]                          # sol üst
        x1 = x[:, 1::2, 0::2]                          # sol alt
        x2 = x[:, 0::2, 1::2]                          # sağ üst
        x3 = x[:, 1::2, 1::2]                          # sağ alt
        return torch.cat([x0, x1, x2, x3], -1)

    def forward(self, x):
        return self.reduction(self.norm(self.birlestir(x)))


torch.set_grad_enabled(False)                   # bundan sonra yalnız ileri geçiş (eğitim adımı açıkça açar)
x = torch.arange(16.0).view(1, 4, 4, 1)
print("4x4 girdi -> 2x2 çıkış, her konumda birleştirilen 4 sayı:\n", YamaBirlestir.birlestir(x)[0])
torch.manual_seed(0)
tp = ts.PatchMerging(dim=96)
with torch.no_grad():
    tp.norm.weight.normal_(1, 0.1)
    tp.norm.bias.normal_(0, 0.1)
yb = YamaBirlestir(96)
yb.load_state_dict(tp.state_dict(), strict=True)
xx = torch.randn(2, 56, 56, 96)
B_, H_, W_, C_ = xx.shape
timm_sira = xx.reshape(B_, H_ // 2, 2, W_ // 2, 2, C_).permute(0, 1, 3, 4, 2, 5).flatten(3)
print(f"birleştirme sırası timm ile birebir: {torch.equal(YamaBirlestir.birlestir(xx), timm_sira)}; "
      f"çıkış şekli {tuple(yb(xx).shape)}; timm ile en büyük fark {float((yb(xx) - tp(xx)).abs().max()):.2e}")
# LN'siz kısım = 2x2, adım 2 evrişim: ağırlık[o, c, dy, dx] = W[o, (2*dx + dy)*C + c]
Wl = yb.reduction.weight.detach().view(192, 2, 2, 96)        # (o, dx, dy, c)
Wc = Wl.permute(0, 3, 2, 1).contiguous()                     # (o, c, dy, dx)
evr = F.conv2d(xx.permute(0, 3, 1, 2), Wc, stride=2).permute(0, 2, 3, 1)
dogr = yb.reduction(YamaBirlestir.birlestir(xx))
print(f"normalizasyonsuz yama birleştirme = Conv2d(96, 192, k=2, s=2): en büyük fark "
      f"{float((evr - dogr).abs().max()):.2e}  [eşik 1e-4, float32]")

# ---------------------------------------------------------------------------
# 7. Maliyet: denklem (1)-(2), Swin-T/S/B
# ---------------------------------------------------------------------------
print("\n=== 7. Maliyet: denklem (1) ve (2) ===")


class KureselDikkat(nn.Module):
    """MSA: bütün hw belirteç birbirine bakar (ViT'deki gibi)."""

    def __init__(self, C, h):
        super().__init__()
        self.h, self.d = h, C // h
        self.qkv, self.proj = nn.Linear(C, 3 * C), nn.Linear(C, C)

    def forward(self, x):                               # (B, N, C)
        B, N, C = x.shape
        q, k, v = self.qkv(x).view(B, N, 3, self.h, self.d).permute(2, 0, 3, 1, 4)
        a = (q @ k.transpose(-2, -1) / math.sqrt(self.d)).softmax(-1)
        return self.proj((a @ v).transpose(1, 2).reshape(B, N, C))


def omega_msa(h_, w_, C):
    return 4 * h_ * w_ * C ** 2 + 2 * (h_ * w_) ** 2 * C


def omega_wmsa(h_, w_, C, M):
    return 4 * h_ * w_ * C ** 2 + 2 * M ** 2 * h_ * w_ * C


C, hb, M = 96, 3, 7
for n in (56, 112):
    km = KureselDikkat(C, hb)
    pm = PencereDikkati(C, hb, M)
    m1 = mac_say(km, torch.randn(1, n * n, C))
    m2 = mac_say(pm, torch.randn((n // M) ** 2, M * M, C))
    print(f"h=w={n} (girdi {4 * n}x{4 * n}), C={C}: MSA ölçülen {m1:,} formül {omega_msa(n, n, C):,} | "
          f"W-MSA ölçülen {m2:,} formül {omega_wmsa(n, n, C, M):,} | oran {m1 / m2:.2f}; "
          f"dikkat terimleri oranı hw/M^2 = {n * n / M ** 2:.0f}")
hd, wd = 200, 336                                   # COCO tipi 800x1344 girdi, aşama 1 (yalnız formül)
print(f"800x1344 girdi, aşama 1 (h={hd}, w={wd}, hw={hd * wd:,}): 4hwC^2 = {4 * hd * wd * C ** 2:,}; "
      f"2(hw)^2C = {2 * (hd * wd) ** 2 * C:,}; 2M^2hwC = {2 * M ** 2 * hd * wd * C:,}; "
      f"küresel dikkat matrisi (3 baş, fp16) {(hd * wd) ** 2 * 3 * 2 / 2 ** 30:.1f} GiB")


def swin_param(C, derinlik, baslar, M=7, sinif=1000, yama=4):
    p = yama * yama * 3 * C + C + 2 * C                       # yama gömme (evrişim + sapma) + LN
    for i, (dn, hh) in enumerate(zip(derinlik, baslar)):
        c = C * 2 ** i
        if i > 0:
            p += 8 * (c // 2) ** 2 + 2 * 2 * c                # yama birleştirme: LN(4C') + doğrusal 4C' -> 2C'
        p += dn * (12 * c * c + 13 * c + (2 * M - 1) ** 2 * hh)
    c = C * 2 ** (len(derinlik) - 1)
    return p + 2 * c + c * sinif + sinif                      # son LN + sınıflandırıcı


def swin_mac(C, derinlik, M=7, girdi=224, sinif=1000, yama=4):
    n = girdi // yama
    m = n * n * yama * yama * 3 * C                           # yama gömme
    for i, dn in enumerate(derinlik):
        c = C * 2 ** i
        if i > 0:
            n //= 2
            m += n * n * 4 * (c // 2) * c                     # yama birleştirme
        mm = min(M, n)                                        # son aşamada pencere = harita (7x7)
        m += dn * (12 * n * n * c * c + 2 * mm * mm * n * n * c)
    return m + c * sinif


print("\nSwin yapılandırmaları (224x224, M=7):")
print(f"{'model':8s} {'C':>4s} {'derinlik':>14s} {'başlar':>16s} {'parametre (timm)':>17s} "
      f"{'formül':>12s} {'GMAC (ölçülen)':>15s} {'formül':>14s}")
for ad, tn, Cc, dr, bs in [("Swin-T", "swin_tiny_patch4_window7_224", 96, (2, 2, 6, 2), (3, 6, 12, 24)),
                           ("Swin-S", "swin_small_patch4_window7_224", 96, (2, 2, 18, 2), (3, 6, 12, 24)),
                           ("Swin-B", "swin_base_patch4_window7_224", 128, (2, 2, 18, 2), (4, 8, 16, 32))]:
    mdl = timm.create_model(tn, pretrained=False).eval()
    pt, mt = param_say(mdl), mac_say(mdl, torch.randn(1, 3, 224, 224))
    print(f"{ad:8s} {Cc:4d} {str(dr):>14s} {str(bs):>16s} {pt:17,d} {swin_param(Cc, dr, bs):12,d} "
          f"{mt / 1e9:15.4f} {swin_mac(Cc, dr) / 1e9:14.4f}  eşit: {pt == swin_param(Cc, dr, bs)}, "
          f"{mt == swin_mac(Cc, dr)}")
    if ad == "Swin-T":
        tablo_p = sum(m.relative_position_bias_table.numel() for m in mdl.modules()
                      if hasattr(m, "relative_position_bias_table"))
        print(f"         Swin-T göreli sapma tablolarının toplamı: {tablo_p:,} = 169 x 138 = {169 * 138:,}")
        for i, st in enumerate(mdl.layers):
            b0 = st.blocks[0]
            print(f"         aşama {i + 1}: pencere {b0.window_size}, kaydırma blok0 {b0.shift_size}, "
                  f"blok1 {st.blocks[1].shift_size}")

# ---------------------------------------------------------------------------
# 8. GPU: küresel ve pencereli dikkat
# ---------------------------------------------------------------------------


def gecikme(fn, isinma, tekrar):
    """synchronize ile duvar saati; ortanca ms."""
    with torch.inference_mode():
        for _ in range(isinma):
            fn()
        torch.cuda.synchronize()
        s_ = []
        for _ in range(tekrar):
            t0 = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            s_.append(time.perf_counter() - t0)
    return float(np.median(s_) * 1e3)


def tepe_bellek(fn):
    """fn'in bu çağrıda ayırdığı tepe bellek (GB), çağrı öncesi ayrılmış bellek düşülür."""
    torch.cuda.synchronize()
    taban = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    fn()
    torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - taban) / 2 ** 30


dikkat_olc = []
if GPU:
    print("\n=== 8. GPU: küresel ve pencereli dikkat (C=96, 3 baş, M=7, batch 1, fp16, açık matris çarpımı) ===")
    torch.backends.cudnn.benchmark = True
    km = KureselDikkat(96, 3).cuda().half().eval()
    pm = PencereDikkati(96, 3, 7).cuda().half().eval()
    for n in (28, 42, 56, 84, 112):
        xk = torch.randn(1, n * n, 96, device="cuda", dtype=torch.half)
        xp = pencere_bol(xk.view(1, n, n, 96), 7).reshape(-1, 49, 96)
        with torch.inference_mode():
            tk = gecikme(lambda: km(xk), 10, 50)
            tp_ = gecikme(lambda: pm(xp), 10, 50)
            bk = tepe_bellek(lambda: km(xk))
            bp = tepe_bellek(lambda: pm(xp))
        dikkat_olc.append((n, tk, tp_, bk, bp))
        print(f"h=w={n:3d} (hw={n * n:6d}, görüntü {4 * n}px): küresel {tk:7.3f} ms {bk:6.3f} GB | "
              f"pencereli {tp_:6.3f} ms {bp:6.3f} GB | süre oranı {tk / tp_:6.1f}")
    del km, pm
    torch.cuda.empty_cache()

# ---------------------------------------------------------------------------
# 9. Omurga tablosu
# ---------------------------------------------------------------------------
print("\n=== 9. Omurga tablosu (ağırlıksız yapı; gecikme ve bellek ağırlıktan bağımsız) ===")
OMURGA = {"ResNet-50": ("resnet50", "a1_in1k"),
          "ConvNeXt-T": ("convnext_tiny", "fb_in1k"),
          "ViT-S/16": ("vit_small_patch16_224", "augreg_in21k_ft_in1k"),
          "Swin-T": ("swin_tiny_patch4_window7_224", "ms_in1k")}
omurga = {}
for ad, (tn, etiket) in OMURGA.items():
    mdl = timm.create_model(tn, pretrained=False).eval()
    cfg = timm.models.get_pretrained_cfg(f"{tn}.{etiket}")
    ozn = timm.create_model(tn, pretrained=False, features_only=True)
    omurga[ad] = {"p": param_say(mdl), "mac": mac_say(mdl, torch.randn(1, 3, 224, 224))}
    print(f"{ad:11s} parametre {omurga[ad]['p'] / 1e6:6.2f} M, GMAC {omurga[ad]['mac'] / 1e9:5.2f}, "
          f"öznitelik adımları {ozn.feature_info.reduction()}, kanallar {ozn.feature_info.channels()}, "
          f"ağırlık {cfg.hf_hub_id} lisans {cfg.license}")
ozn = timm.create_model("swin_tiny_patch4_window7_224", pretrained=False, features_only=True).eval()
with torch.no_grad():
    cik = ozn(torch.randn(1, 3, 224, 224))
print("Swin-T features_only çıkış şekilleri (NHWC):", [tuple(c.shape) for c in cik])
try:
    ozn(torch.randn(1, 3, 256, 256))
except Exception as e:  # sabit girdi boyu
    print("Swin-T 224 modeline 256x256 girdi:", type(e).__name__, "-", str(e).split("\n")[0])

if GPU:
    print("\nGPU ölçümü: batch 1 fp32 ortanca gecikme; batch 32 fp16 (autocast) çıkarım ve eğitim tepe belleği")
    for ad, (tn, _) in OMURGA.items():
        mdl = timm.create_model(tn, pretrained=False).cuda().eval()
        x1 = torch.randn(1, 3, 224, 224, device="cuda")
        x32 = torch.randn(32, 3, 224, 224, device="cuda")
        g1 = gecikme(lambda: mdl(x1), 20, 100)
        with torch.autocast("cuda", dtype=torch.float16):
            g32 = gecikme(lambda: mdl(x32), 10, 30)
            with torch.inference_mode():
                bc = tepe_bellek(lambda: mdl(x32))
        mdl.train()

        def adim():
            with torch.enable_grad(), torch.autocast("cuda", dtype=torch.float16):
                kayip = mdl(x32).float().logsumexp(-1).mean()
                kayip.backward()

        adim()
        mdl.zero_grad(set_to_none=True)
        be = tepe_bellek(adim)
        mdl.zero_grad(set_to_none=True)
        omurga[ad].update(g1=g1, g32=g32, bc=bc, be=be)
        print(f"{ad:11s} b1 fp32 {g1:6.2f} ms | b32 fp16 {g32:6.2f} ms ({32 / g32 * 1e3:6.0f} görüntü/s) | "
              f"çıkarım belleği {bc:5.2f} GB | eğitim belleği {be:5.2f} GB")
        del mdl
        torch.cuda.empty_cache()

    print("\nÇözünürlük taraması: batch 8, fp16 (autocast), ortanca gecikme ve çıkarım tepe belleği")
    cozunurluk = (224, 512, 1024)
    for ad, (tn, _) in OMURGA.items():
        satir = []
        omurga[ad]["coz"] = []
        for r in cozunurluk:
            ek = {"img_size": r} if ("vit" in tn or "swin" in tn) else {}
            mdl = timm.create_model(tn, pretrained=False, **ek).cuda().eval()
            xr_ = torch.randn(8, 3, r, r, device="cuda")
            with torch.autocast("cuda", dtype=torch.float16):
                gr = gecikme(lambda: mdl(xr_), 5, 30)
                with torch.inference_mode():
                    br = tepe_bellek(lambda: mdl(xr_))
            omurga[ad]["coz"].append((gr, br))
            satir.append(f"{r}: {gr:6.2f} ms {br:5.3f} GB")
            del mdl
            torch.cuda.empty_cache()
        print(f"{ad:11s} " + " | ".join(satir))
    print(f"tepe GPU belleği (süreç): {torch.cuda.max_memory_reserved() / 2 ** 30:.2f} GB ayrılmış")

# ---------------------------------------------------------------------------
# 10. Şekiller
# ---------------------------------------------------------------------------
os.makedirs(CIKTI, exist_ok=True)
img = cv2.cvtColor(cv2.imread(GORUNTU), cv2.COLOR_BGR2RGB)
hh_, ww_ = img.shape[:2]
k_ = min(hh_, ww_)
img = cv2.resize(img[(hh_ - k_) // 2:(hh_ + k_) // 2, (ww_ - k_) // 2:(ww_ + k_) // 2], (224, 224),
                 interpolation=cv2.INTER_AREA)
P, M, s = 4, 7, 3                      # yama 4 px, pencere 7 belirteç = 28 px, kaydırma 3 belirteç = 12 px
fig, eks = plt.subplots(1, 4, figsize=(16, 4.3))
eks[0].imshow(img)
for t in range(0, 225, M * P):
    eks[0].axhline(t - 0.5, color="w", lw=1.2)
    eks[0].axvline(t - 0.5, color="w", lw=1.2)
eks[0].set_title("a) Düzenli bölme: 8x8 pencere\n(1 pencere = 7x7 yama = 28x28 px)")
eks[1].imshow(img)
for t in range(s * P, 225, M * P):
    eks[1].axhline(t - 0.5, color="yellow", lw=1.2)
    eks[1].axvline(t - 0.5, color="yellow", lw=1.2)
eks[1].set_title("b) Kaydırılmış bölme: 9x9 pencere\n(kenarda küçük pencereler)")
kayik = np.roll(img, shift=(-s * P, -s * P), axis=(0, 1))
kim, kim_k, izin56 = kaydirma_maskesi(56, 56, M, s)
eks[2].imshow(kayik)
# Kaydırılmış dizide son s*P piksel, karşı kenardan sarılarak gelmiştir: tür = 2*(satır sarıldı) + (sütun sarıldı)
sarili_s = np.arange(224)[:, None] >= 224 - s * P
sarili_k = np.arange(224)[None, :] >= 224 - s * P
tur = 2 * sarili_s.astype(int) + sarili_k.astype(int)
renkli = np.ma.masked_where(tur == 0, tur)
eks[2].imshow(renkli, cmap="brg", vmin=1, vmax=3, alpha=0.45, interpolation="nearest")
for t in range(0, 225, M * P):
    eks[2].axhline(t - 0.5, color="w", lw=1.2)
    eks[2].axvline(t - 0.5, color="w", lw=1.2)
eks[2].set_title("c) roll(-12 px) + düzenli bölme: 8x8 pencere\n(renkli: karşı kenardan sarılan şeritler)")
eks[3].imshow(izin56[-1].numpy(), cmap="gray", interpolation="nearest")
eks[3].set_title("d) Sağ alt pencerenin maskesi (49x49)\nbeyaz: bakabilir, siyah: -inf")
eks[3].set_xlabel("anahtar j")
eks[3].set_ylabel("sorgu i")
for e in eks[:3]:
    e.set_xticks([])
    e.set_yticks([])
fig.tight_layout()
fig.savefig(os.path.join(CIKTI, "0009_pencere_kaydirma.png"), dpi=110)
plt.close(fig)

fig, eks = plt.subplots(1, 2, figsize=(12, 4.2))
kenar = np.arange(224, 2049, 32)
n_ = kenar // 4
eks[0].semilogy(kenar, [omega_msa(n, n, 96) / 1e9 for n in n_], label="MSA, denklem (1)", color="#c2571a")
eks[0].semilogy(kenar, [omega_wmsa(n, n, 96, 7) / 1e9 for n in n_], label="W-MSA, denklem (2)", color="#1f5fbf")
eks[0].set_xlabel("görüntü kenarı (px); aşama 1: h = w = kenar/4")
eks[0].set_ylabel("tek dikkat katmanı, GMAC (log)")
eks[0].set_title("Aşama 1 (C=96, M=7): kuramsal maliyet")
eks[0].grid(alpha=0.3)
eks[0].legend()
if dikkat_olc:
    a_ = np.array(dikkat_olc)
    hw_ = a_[:, 0] ** 2
    eks[1].loglog(hw_, a_[:, 1], "o-", color="#c2571a", label="küresel: gecikme (ms)")
    eks[1].loglog(hw_, a_[:, 2], "o-", color="#1f5fbf", label="pencereli: gecikme (ms)")
    eks[1].loglog(hw_, a_[:, 3] * 1e3, "s--", color="#c2571a", alpha=0.6, label="küresel: tepe bellek (MB)")
    eks[1].loglog(hw_, a_[:, 4] * 1e3, "s--", color="#1f5fbf", alpha=0.6, label="pencereli: tepe bellek (MB)")
    eks[1].set_xlabel("belirteç sayısı hw (log)")
    eks[1].set_title("RTX GPU, fp16, batch 1: ölçülen")
    eks[1].grid(alpha=0.3, which="both")
    eks[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(CIKTI, "0009_maliyet.png"), dpi=110)
plt.close(fig)

if GPU:
    fig, eks = plt.subplots(1, 2, figsize=(12, 4.2))
    renk = {"ResNet-50": "#555555", "ConvNeXt-T": "#2e8b57", "ViT-S/16": "#c2571a", "Swin-T": "#1f5fbf"}
    for ad in OMURGA:
        g = [c[0] for c in omurga[ad]["coz"]]
        b = [c[1] * 1e3 for c in omurga[ad]["coz"]]
        eks[0].plot(cozunurluk, g, "o-", color=renk[ad], label=ad)
        eks[1].plot(cozunurluk, b, "o-", color=renk[ad], label=ad)
    eks[0].set_title("Gecikme, batch 8, fp16 (ms)")
    eks[1].set_title("Çıkarım tepe belleği, batch 8, fp16 (MB)")
    for e in eks:
        e.set_xlabel("girdi kenarı (px)")
        e.set_xticks(cozunurluk)
        e.set_yscale("log")
        e.grid(alpha=0.3, which="both")
        e.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(CIKTI, "0009_omurga.png"), dpi=110)
    plt.close(fig)
print("\nŞekiller yazıldı:", sorted(f for f in os.listdir(CIKTI) if f.startswith("0009_")))
```

```
torch 2.15.0+cu132, timm 1.0.31, numpy 2.5.4, GPU: NVIDIA GeForce RTX 5070 Ti

=== 1. Pencereye bölme ve geri birleştirme ===
girdi 4x4 (C=1):
 tensor([[ 0,  1,  2,  3],
        [ 4,  5,  6,  7],
        [ 8,  9, 10, 11],
        [12, 13, 14, 15]])
M=2 pencereleri (her satır bir pencere, satır sırasıyla):
 tensor([[ 0,  1,  4,  5],
        [ 2,  3,  6,  7],
        [ 8,  9, 12, 13],
        [10, 11, 14, 15]])
permute'süz yanlış bölme:
 tensor([[ 0,  1,  2,  3],
        [ 4,  5,  6,  7],
        [ 8,  9, 10, 11],
        [12, 13, 14, 15]])
geri birleştirme birebir: True
(2, 56, 56, 96), M=7 -> (128, 7, 7, 96); geri birleştirme birebir: True; timm window_partition ile birebir: True; timm window_reverse ile birebir: True

=== 2. Döngüsel kaydırma ve dikkat maskesi ===
H=W=4, M=2, s=1. Orijinal koordinatta kaydırılmış pencere kimliği:
 tensor([[0, 1, 1, 2],
        [3, 4, 4, 5],
        [3, 4, 4, 5],
        [6, 7, 7, 8]])
roll(-1, -1) sonrası kimlik (pencereye bölünen dizi):
 tensor([[4, 4, 5, 3],
        [4, 4, 5, 3],
        [7, 7, 8, 6],
        [1, 1, 2, 0]])
pencere başına kimlikler (satır sırasıyla):
 tensor([[4, 4, 4, 4],
        [5, 3, 5, 3],
        [7, 7, 1, 1],
        [8, 6, 2, 0]])
pencere 0 izin matrisi (1 = bakabilir):
 tensor([[1, 1, 1, 1],
        [1, 1, 1, 1],
        [1, 1, 1, 1],
        [1, 1, 1, 1]], dtype=torch.int32)
pencere 1 izin matrisi (1 = bakabilir):
 tensor([[1, 0, 1, 0],
        [0, 1, 0, 1],
        [1, 0, 1, 0],
        [0, 1, 0, 1]], dtype=torch.int32)
pencere 2 izin matrisi (1 = bakabilir):
 tensor([[1, 1, 0, 0],
        [1, 1, 0, 0],
        [0, 0, 1, 1],
        [0, 0, 1, 1]], dtype=torch.int32)
pencere 3 izin matrisi (1 = bakabilir):
 tensor([[1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1]], dtype=torch.int32)
timm maskesi (0 / -100) ile izin aynı: True
56x56, M=7, s=3: izin şekli (64, 49, 49); timm ile aynı: True
maske içeren pencere: 15 / 64; engellenen çift oranı: 0.1187
maskeli softmax (-inf): tensor([0.7311, 0.0000, 0.2689, 0.0000], dtype=torch.float64)
maskeli softmax (-100): tensor([7.3106e-01, 7.3926e-44, 2.6894e-01, 2.7196e-44], dtype=torch.float64)
maskesiz softmax       : tensor([0.1966, 0.5344, 0.0723, 0.1966], dtype=torch.float64)

=== 3. Göreli konum indeksi ===
M=2 indeks matrisi:
 tensor([[4, 3, 1, 0],
        [5, 4, 2, 1],
        [7, 6, 4, 3],
        [8, 7, 5, 4]])
timm ile aynı (M=2, M=7): True True
M=7: B girdi sayısı 2401, farklı indeks 169 = (2M-1)^2 = 169, aralık [0, 168]
öteleme: ((0,0),(0,1)) indeksi 83, ((5,5),(5,6)) indeksi 83

=== 4. Denklik: döngüsel kaydırma + maske = kaydırılmış pencerelerde doğrudan dikkat ===
H=W=8, M=4, s=2: düzenli pencere 4, naif kaydırılmış pencere 9 (oran 2.25), döngüsel kaydırmada 4
en büyük fark (kaydırma+maske vs doğrudan): 2.22e-16  [eşik 1e-12]
maskesiz döngüsel kaydırma: en büyük fark 0.804; yanlış belirteç 96 / 128
doğrudan yöntemde her belirtecin izinli komşu sayısı (8x8):
 tensor([[ 4,  4,  8,  8,  8,  8,  4,  4],
        [ 4,  4,  8,  8,  8,  8,  4,  4],
        [ 8,  8, 16, 16, 16, 16,  8,  8],
        [ 8,  8, 16, 16, 16, 16,  8,  8],
        [ 8,  8, 16, 16, 16, 16,  8,  8],
        [ 8,  8, 16, 16, 16, 16,  8,  8],
        [ 4,  4,  8,  8,  8,  8,  4,  4],
        [ 4,  4,  8,  8,  8,  8,  4,  4]])

=== 5. Tam Swin bloğu: sıfırdan ile timm ===
kaydırma s=0: state_dict birebir yüklendi (<All keys matched successfully>); en büyük fark 1.11e-15  [eşik 1e-10]
kaydırma s=3: state_dict birebir yüklendi (<All keys matched successfully>); en büyük fark 8.88e-16  [eşik 1e-10]

=== 6. Yama birleştirme ===
4x4 girdi -> 2x2 çıkış, her konumda birleştirilen 4 sayı:
 tensor([[[ 0.,  4.,  1.,  5.],
         [ 2.,  6.,  3.,  7.]],

        [[ 8., 12.,  9., 13.],
         [10., 14., 11., 15.]]])
birleştirme sırası timm ile birebir: True; çıkış şekli (2, 28, 28, 192); timm ile en büyük fark 0.00e+00
normalizasyonsuz yama birleştirme = Conv2d(96, 192, k=2, s=2): en büyük fark 2.62e-06  [eşik 1e-4, float32]

=== 7. Maliyet: denklem (1) ve (2) ===
h=w=56 (girdi 224x224), C=96: MSA ölçülen 2,003,828,736 formül 2,003,828,736 | W-MSA ölçülen 145,108,992 formül 145,108,992 | oran 13.81; dikkat terimleri oranı hw/M^2 = 64
h=w=112 (girdi 448x448), C=96: MSA ölçülen 30,673,993,728 formül 30,673,993,728 | W-MSA ölçülen 580,435,968 formül 580,435,968 | oran 52.85; dikkat terimleri oranı hw/M^2 = 256
800x1344 girdi, aşama 1 (h=200, w=336, hw=67,200): 4hwC^2 = 2,477,260,800; 2(hw)^2C = 867,041,280,000; 2M^2hwC = 632,217,600; küresel dikkat matrisi (3 baş, fp16) 25.2 GiB

Swin yapılandırmaları (224x224, M=7):
model       C       derinlik           başlar  parametre (timm)       formül  GMAC (ölçülen)         formül
Swin-T     96   (2, 2, 6, 2)   (3, 6, 12, 24)        28,288,354   28,288,354          4.4906         4.4906  eşit: True, True
         Swin-T göreli sapma tablolarının toplamı: 23,322 = 169 x 138 = 23,322
         aşama 1: pencere (7, 7), kaydırma blok0 (0, 0), blok1 (3, 3)
         aşama 2: pencere (7, 7), kaydırma blok0 (0, 0), blok1 (3, 3)
         aşama 3: pencere (7, 7), kaydırma blok0 (0, 0), blok1 (3, 3)
         aşama 4: pencere (7, 7), kaydırma blok0 (0, 0), blok1 (0, 0)
Swin-S     96  (2, 2, 18, 2)   (3, 6, 12, 24)        49,606,258   49,606,258          8.7409         8.7409  eşit: True, True
Swin-B    128  (2, 2, 18, 2)   (4, 8, 16, 32)        87,768,224   87,768,224         15.4309        15.4309  eşit: True, True

=== 8. GPU: küresel ve pencereli dikkat (C=96, 3 baş, M=7, batch 1, fp16, açık matris çarpımı) ===
h=w= 28 (hw=   784, görüntü 112px): küresel   0.216 ms  0.035 GB | pencereli  0.192 ms  0.032 GB | süre oranı    1.1
h=w= 42 (hw=  1764, görüntü 168px): küresel   0.174 ms  0.050 GB | pencereli  0.292 ms  0.033 GB | süre oranı    0.6
h=w= 56 (hw=  3136, görüntü 224px): küresel   0.685 ms  0.112 GB | pencereli  0.323 ms  0.035 GB | süre oranı    2.1
h=w= 84 (hw=  7056, görüntü 336px): küresel   2.685 ms  0.560 GB | pencereli  0.327 ms  0.040 GB | süre oranı    8.2
h=w=112 (hw= 12544, görüntü 448px): küresel   7.887 ms  1.765 GB | pencereli  0.344 ms  0.046 GB | süre oranı   22.9

=== 9. Omurga tablosu (ağırlıksız yapı; gecikme ve bellek ağırlıktan bağımsız) ===
ResNet-50   parametre  25.56 M, GMAC  4.09, öznitelik adımları [2, 4, 8, 16, 32], kanallar [64, 256, 512, 1024, 2048], ağırlık timm/resnet50.a1_in1k lisans apache-2.0
ConvNeXt-T  parametre  28.59 M, GMAC  4.46, öznitelik adımları [4, 8, 16, 32], kanallar [96, 192, 384, 768], ağırlık timm/convnext_tiny.fb_in1k lisans apache-2.0
ViT-S/16    parametre  22.05 M, GMAC  4.60, öznitelik adımları [16, 16, 16], kanallar [384, 384, 384], ağırlık timm/vit_small_patch16_224.augreg_in21k_ft_in1k lisans apache-2.0
Swin-T      parametre  28.29 M, GMAC  4.49, öznitelik adımları [4, 8, 16, 32], kanallar [96, 192, 384, 768], ağırlık timm/swin_tiny_patch4_window7_224.ms_in1k lisans mit
Swin-T features_only çıkış şekilleri (NHWC): [(1, 56, 56, 96), (1, 28, 28, 192), (1, 14, 14, 384), (1, 7, 7, 768)]
Swin-T 224 modeline 256x256 girdi: AssertionError - Input height (256) doesn't match model (224).

GPU ölçümü: batch 1 fp32 ortanca gecikme; batch 32 fp16 (autocast) çıkarım ve eğitim tepe belleği
ResNet-50   b1 fp32   5.03 ms | b32 fp16  10.90 ms (  2937 görüntü/s) | çıkarım belleği  0.18 GB | eğitim belleği  1.41 GB
ConvNeXt-T  b1 fp32   5.63 ms | b32 fp16  12.12 ms (  2640 görüntü/s) | çıkarım belleği  0.25 GB | eğitim belleği  1.92 GB
ViT-S/16    b1 fp32   4.20 ms | b32 fp16   7.75 ms (  4128 görüntü/s) | çıkarım belleği  0.07 GB | eğitim belleği  1.10 GB
Swin-T      b1 fp32   9.60 ms | b32 fp16  18.35 ms (  1744 görüntü/s) | çıkarım belleği  0.40 GB | eğitim belleği  2.19 GB

Çözünürlük taraması: batch 8, fp16 (autocast), ortanca gecikme ve çıkarım tepe belleği
ResNet-50   224:   6.47 ms 0.046 GB | 512:  13.84 ms 0.234 GB | 1024:  67.34 ms 0.938 GB
ConvNeXt-T  224:   7.49 ms 0.063 GB | 512:  16.91 ms 0.328 GB | 1024:  58.26 ms 1.312 GB
ViT-S/16    224:   5.63 ms 0.018 GB | 512:  12.15 ms 0.094 GB | 1024:  74.32 ms 0.375 GB
Swin-T      224:  12.49 ms 0.124 GB | 512:  24.93 ms 0.543 GB | 1024:  89.54 ms 1.994 GB
tepe GPU belleği (süreç): 3.35 GB ayrılmış

Şekiller yazıldı: ['0009_maliyet.png', '0009_omurga.png', '0009_pencere_kaydirma.png']
```

**Çıktıyı okuma.**

- **1. bölüm:** pencereler (0, 1, 4, 5), (2, 3, 6, 7), ...: Elle örnek 1. Permute'süz bölme satırları verir (Hata 1). (2, 56, 56, 96) girdiden 2·64 = 128 pencere çıkar; dört eşitlik de `True`.
- **2. bölüm:** kimlik haritaları ve dört izin matrisi Elle örnek 2-4 ile aynı. Bağımsız iki tarif (kimlik ve bant etiketi) 4×4'te ve 56×56'da aynı maskeyi verir. 56×56'da 64 pencerenin 15'i maske içerir: son satır ve son sütun, 8 + 8 − 1. Engellenen çift oranı 0,1187. Softmax sayıları Elle örnek 5'tir.
- **3. bölüm:** *M* = 2 indeks matrisi Elle örnek 6 ile aynı; *M* = 7'de 2401 girişte 169 farklı indeks, aralık [0, 168]. Öteleme: iki farklı çift aynı indeks 83'ü alır.
- **4. bölüm:** naif bölme 9 pencere, döngüsel kaydırma 4 pencere (oran 2,25; Swin §3.2). İki yolun en büyük farkı 2,2×10⁻¹⁶: float64'ün yuvarlama düzeyi. Bölüm 5'in önermesi sayısal olarak doğrulandı. Maskesiz sürüm 128 belirtecin 96'sında 0,804'e varan fark verir. İzinli komşu sayısı haritası naif pencerelerin boyunu gösterir: köşede 2×2 = 4, kenarda 8, ortada 16.
- **5. bölüm:** sıfırdan blok `timm` bloğunun ağırlıklarını hatasız yükler ve kaydırmalı ile kaydırmasız durumda 10⁻¹⁵ düzeyinde aynı çıkışı verir. `timm`'in −100 maskesiyle bizim −∞ maskemiz arasındaki fark (*e*⁻¹⁰⁰) görünmez.
- **6. bölüm:** birleştirme sırası (0, 4, 1, 5): Elle örnek 7. Çıkış 28×28×192. LN'siz kısım 2×2, adım 2 evrişimle float32 düzeyinde (2,6×10⁻⁶) aynı: Bölüm 7, Adım 3.
- **7. bölüm:** denklem (1) ve (2), `FlopCounterMode` ile birebir aynı. Oran 13,81 (224) ve 52,85 (448): Elle örnek 8. 800×1344 girdide küresel dikkat terimi 867 GMAC ve dikkat matrisi 25,2 GiB; pencereli terim 0,63 GMAC. Swin-T/S/B'nin parametre ve MAC formülleri `timm` ile tam sayı olarak eşit; makaledeki 29M/4,5G, 50M/8,7G, 88M/15,4G ile uyumlu. Göreli sapma tablolarının toplamı 169·138 = 23 322 parametre: modelin %0,08'i. 4. aşamada iki blokta da kaydırma (0, 0): harita tek penceredir.
- **8. bölüm:** küresel dikkatin belleği *hw* 16 kat artınca (784'ten 12 544'e) 0,035 GB'tan 1,765 GB'a çıkar: dikkat matrisi ∝ (*hw*)². Pencereli dikkatin belleği 0,032-0,046 GB'ta kalır. Süre oranı 448 piksel karşılığı 112 ızgarada 22,9'dur. Küçük haritada (28, 42) iki yol da çekirdek başlatma ek yüküyle sınırlıdır; süreler 0,2-0,3 ms'dir ve sıralama gürültülüdür. GPU canlı bir uygulamayla paylaşıldığı için milisaniyeler birkaç on yüzde oynayabilir; eğilim kararlıdır.
- **9. bölüm, yapı:** ConvNeXt-T ve Swin-T aynı dört adımı (4, 8, 16, 32) ve kanalları (96-768) verir. ResNet-50 aynı adımlara ek olarak adım 2'de bir harita verir. ViT-S yalnız adım 16'da üç ara katman çıkışı verir. Swin `features_only` çıkışı NHWC'dir; 256 girdiyi reddeder (Hata 5). Lisanslar: Swin MIT, diğer üçü Apache-2.0.
- **9. bölüm, ölçüm:** 224'te Swin-T bu GPU'da en yavaştır: batch 32 fp16'da 1744 görüntü/s; ConvNeXt-T 2640, ResNet-50 2937, ViT-S 4128. MAC'ler yakın (4,09-4,60 G); fark bellek hareketinden ve çekirdek sayısından gelir (Hata 6). `timm` Swin'de birleşik dikkat çekirdeğini (`scaled_dot_product_attention`) varsayılan olarak kapalı tutar (deneysel), ViT'de açıktır; bu da farkın bir parçasıdır. Eğitim belleği batch 32'de Swin-T 2,19 GB, ConvNeXt-T 1,92 GB: ConvNeXt makalesindeki "ConvNeXt daha az bellek ister" gözlemiyle aynı yönde.
- **Çözünürlük taraması:** 512'den 1024'e piksel sayısı 4 kat artar. Süre ResNet-50'de 4,9, ConvNeXt-T'de 3,4, Swin-T'de 3,6, ViT-S'de 6,1 kat artar. GPU paylaşımlı olduğu için milisaniyeler ve bu oranlar çalıştırmadan çalıştırmaya oynar; 1024'te ResNet-50, ConvNeXt-T ve ViT-S'nin sırası değişebilir. Kararlı olan iki şey: Swin-T her çözünürlükte en yavaş ve en çok bellek kullanan modeldir; ViT-S'nin oranı en büyüktür. ViT'nin fazlası *N*² teriminden gelir; Swin doğrusala yakındır. ViT'nin belleği düşük kalır, çünkü birleşik dikkat çekirdeği dikkat matrisini belleğe yazmaz; maliyet hesapta kalır, bellekte değil. Swin-T'nin çıkarım belleği 1024'te 1,99 GB ile en yüksektir: pencere bölme ve `roll` kopyaları, açık dikkat matrisleri. Sonuç: "pencereli dikkat hızlıdır" mutlak bir iddia değildir; kazanç, küresel dikkatin *N*² terimi baskın olduğunda görünür.

![Meyve görüntüsü üzerinde düzenli pencere ızgarası, kaydırılmış ızgara, döngüsel kaydırılmış görüntü ve sağ alt pencerenin 49x49 maskesi](gorsel/k2-sek-04.png)

*Şekil 4. 224×224 görüntü, yama 4 piksel, *M* = 7 (28 piksel), *s* = 3 (12 piksel). a) Düzenli bölme: 8×8 pencere. b) Kaydırılmış bölme: 9×9 pencere, kenardakiler küçük. c) Görüntü 12 piksel sola-yukarı döndürülür ve yine 8×8 bölünür; mavi şerit soldan, kırmızı şerit üstten, yeşil köşe çapraz köşeden sarılmıştır. d) Sağ alt pencerenin maskesi: belirteçler satır sırasıyla dizildiği için (önce 7 sütun, sonra alt satır) izinli bloklar çizgili görünür; dört alt bölge vardır: 4×4, 4×3, 3×4, 3×3.*

![Solda görüntü kenarına göre MSA ve W-MSA kuramsal GMAC, sağda belirteç sayısına göre ölçülen gecikme ve bellek](gorsel/k2-sek-05.png)

*Şekil 5. Sol: aşama 1'de tek dikkat katmanının MAC'i, denklem (1) ve (2). 2048 piksel kenarda MSA yaklaşık 1,3×10⁴ GMAC'tir, W-MSA 12 GMAC civarındadır. Sağ: ölçülen gecikme ve tepe bellek (log-log). Küresel dikkatin belleği eğimi 2 olan bir doğruya yaklaşır (∝ (*hw*)²); pencereli dikkatinki neredeyse düzdür.*

![Dört omurganın 224, 512 ve 1024 girdide batch 8 fp16 gecikmesi ve çıkarım tepe belleği](gorsel/k2-sek-06.png)

*Şekil 6. Dört omurga, batch 8, fp16, ağırlıksız. Sol: gecikme; ViT-S 224 ve 512'de en hızlıdır; 512'den 1024'e süresi en çok artan model odur. 1024'teki sıralama (ResNet-50, ConvNeXt-T, ViT-S) çalıştırmadan çalıştırmaya değişir. Sağ: çıkarım tepe belleği; Swin-T her çözünürlükte en çok belleği kullanır. Bu ölçüm tek bir GPU'da, tek bir çalıştırmadır; seçimden önce kendi donanımında yinele.*

### Sık yapılan hatalar

**Hata 1: Pencereye bölmede permute'u atlamak.** Belirti: kod çalışır, şekiller doğrudur, model öğrenir ama doğruluk düşüktür. Neden: `x.reshape(-1, M, M, C)` bellekteki ardışık *M*² belirteci bir pencere sanır; bunlar *M* satırın parçalarıdır, kare değildir. Elle örnekte "pencere" (0, 1, 2, 3) çıkar, doğrusu (0, 1, 4, 5) (kod 1. bölüm). Düzeltme: (*B*, *H*/*M*, *M*, *W*/*M*, *M*, *C*)'ye `view`, eksenleri (0, 1, 3, 2, 4, 5) sırasına `permute`, sonra `reshape`. Testi: `pencere_birlestir(pencere_bol(x))` birebir *x* olmalı ve küçük bir tamsayı haritasında pencereleri gözle oku.

**Hata 2: Döngüsel kaydırmayı maskesiz kullanmak ya da ters kaydırmayı unutmak.** Belirti: kenardaki belirteçler görüntünün öbür kenarına bakar; tespitte kenar nesnelerinde hata artar. Ters kaydırma unutulursa öznitelik haritası her SW-MSA bloğunda *s* yama kayar. Neden: `roll` karşı kenarları komşu yapar (Bölüm 5, Adım 3). Kodda maskesiz sürüm 128 belirtecin 96'sında doğru sonuçtan ayrılır (8×8, *M* = 4). Düzeltme: maskeyi kimlikten kur, `roll(+s)` ile geri al ve sonucu doğrudan maskeli küresel dikkatle karşılaştır (kod 4. bölüm).

**Hata 3: Maskede −∞'u düşük duyarlıkta ya da tamamen maskeli satırda kullanmak.** Belirti: kayıp NaN olur. Neden: bir satırın bütün elemanları −∞ ise softmax 0/0 üretir. Dolgulu pencerede (görüntü *M*'ye bölünmediğinde) yalnız dolgu belirteçlerinden oluşan bir satır bu durumu yaratabilir. fp16'da −∞+ büyük sayı işlemleri de taşmaya açıktır. Düzeltme: `timm` gibi −100 ekle ya da `masked_fill` öncesi her satırda en az bir izinli eleman olduğunu doğrula. `F.scaled_dot_product_attention`'a ek (float) maske ver; mantıksal maskede `True`'nun "izinli" demek olduğunu unutma.

**Hata 4: Göreli konum indeksinde yanlış çarpan.** Belirti: hata yok, ama model konuma duyarsız kalır ya da farklı yer değiştirmeler aynı sapmayı paylaşır. Neden: `ι = (Δy + M_h − 1)(2M_w − 1) + (Δx + M_w − 1)`'de çarpan, *ikinci* eksenin aralık boyudur. Kare pencerede *M* ile 2*M* − 1'i karıştırmak, dikdörtgen pencerede eksenleri karıştırmak çakışma yaratır: 3×5 pencerede yanlış çarpanla 45 yerine 29 farklı indeks kalır (Kendin yap 3). Düzeltme: farklı indeks sayısının `(2M_h − 1)(2M_w − 1)` olduğunu ve `timm.models.swin_transformer.get_relative_position_index` ile aynı olduğunu test et.

**Hata 5: timm Swin'ine farklı boyda girdi vermek ve NHWC çıkışı NCHW sanmak.** Belirti: 256×256 girdide `AssertionError: Input height (256) doesn't match model (224)` (kod 9. bölüm). Ya da FPN'e verilen öznitelik (1, 56, 56, 96) şeklindedir ve evrişim 56 kanallı sanar. Neden: Swin, maskeyi ve pencere boyunu kuruluşta girdi boyuna göre hesaplar; `features_only` çıkışı kanal-sonda (NHWC) döner. Düzeltme: `timm.create_model(..., img_size=(H, W))` ile kur (ağırlık yüklenirken sapma tabloları korunur); başlığa vermeden önce `permute(0, 3, 1, 2)` uygula. Değişken boy için `timm`'in `strict_img_size` ve dinamik maske seçeneklerine bak.

**Hata 6: Swin'i FLOP'a bakarak hızlı sanmak.** Belirti: aynı GMAC'teki ConvNeXt-T ya da ResNet-50'den belirgin yavaş çalışır. Neden: pencere bölme, `roll`, `permute` ve `contiguous` kopyaları FLOP'ta görünmez ama bellek bant genişliği harcar; batch 1'de çekirdek başlatma ek yükü baskındır. Düzeltme: gecikmeyi hedef donanımda, ısınmayla, `torch.cuda.synchronize` ile ve hedef batch'te ölç (Ders 0006). Bu dersin kodu ölçümü dört omurgada yapar.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Aşama 1'de *h* = *w* = 112 (448 girdi), *C* = 96, *M* = 7. Küresel dikkatin dikkat terimi 2(*hw*)²*C*, pencereli dikkatinkinin kaç katıdır?

a) 7

b) 49

c) 256

d) 12 544

**Soru 2.** Döngüsel kaydırmanın naif kaydırılmış bölmeye göre kazancı nedir?

a) Pencere sayısı (*h*/*M*)(*w*/*M*) kalır; her pencere *M*×*M* olur, maske alt pencereleri ayırır

b) Maske gerekmez; kenar parçaları zaten komşudur

c) Pencere sayısı yarıya iner

d) Göreli konum sapmasına gerek kalmaz

**Soru 3.** *M* = 7 için göreli konum sapma tablosunda baş başına kaç parametre vardır ve (Δ*y*, Δ*x*) = (−1, 2) hangi indekse düşer?

a) 49 parametre; indeks 15

b) 2401 parametre; indeks 73

c) 169 parametre; indeks 109

d) 169 parametre; indeks 73

**Soru 4.** Swin-T'de yama birleştirmeden sonra blok başına izdüşüm ve MLP maliyeti (12*hwC*²) nasıl değişir?

a) 4 kat azalır, çünkü belirteç sayısı 4'e bölünür

b) Değişmez: *hw* 4'e bölünür, *C*² 4 ile çarpılır

c) 2 kat artar, çünkü kanal 2 katına çıkar

d) Yarıya iner, dikkat terimi gibi

**Soru 5.** Bir tespit projesinde ViT-S/16 yerine Swin-T seçmenin en doğrudan teknik gerekçesi hangisidir?

a) Swin-T'nin parametresi daha azdır

b) Swin-T her girdi boyunu ek ayar olmadan kabul eder

c) Swin-T adımı 4, 8, 16, 32 olan dört öznitelik haritası verir ve maliyeti belirteç sayısıyla doğrusal büyür

d) Swin-T'nin ağırlık lisansı her ticari kullanıma izin verir, ViT'ninki vermez

### Kendin yap

1. **Maskeyi elle kur.** *H* = *W* = 6, *M* = 3, *s* = 1. Her belirtecin *g* değerini, `roll` sonrası pencere başına kimlikleri ve her penceredeki izinli çift sayısını bul. Engellenen çiftlerin oranı nedir? `timm.models.swin_transformer.SwinTransformerBlock(dim=4, input_resolution=(6, 6), num_heads=1, window_size=3, shift_size=1).attn_mask` ile doğrula. **Cevap:**  *g*(*i*) = ⌊(*i* − 1)/3⌋: *i* = 0 ⇒ −1; *i* = 1, 2, 3 ⇒ 0; *i* = 4, 5 ⇒ 1. Naif parçaların boyu 1, 3, 2. `roll(-1)` sonrası satırlar orijinal 1, 2, 3 | 4, 5, 0 olur: ilk düzenli pencere tek kimlik (0), ikinci pencere iki kimlik (1 iki satır, −1 bir satır). 2B: P(0,0) tek parça 3×3: 81 izinli çift. P(0,1): sütunda 2 + 1: parçalar 3×2 ve 3×1: 36 + 9 = 45. P(1,0): aynı, 45. P(1,1): {2, 1}×{2, 1}: parçalar 4, 2, 2, 1 belirteç: 16 + 4 + 4 + 1 = 25. Toplam 196 / 4·81 = 324. Engellenen oran 128/324 = 0,3951. Bu makinede `timm` maskesi aynı sayıları verdi: pencere başına [81, 45, 45, 25], oran 0,3951. Küçük haritada maske çok iş "boşa" harcar; 56×56'da oran 0,1187'ye iner (kod 2. bölüm).
2. **Çözünürlük iki katına çıkınca.** Girdi 224'ten 448'e çıkıyor. Swin-T ve ViT-S/16'nın MAC sayısı kaç kat artar? Swin için Bölüm 10'un formülünü, ViT için blok başına 12*ND*² + 2*N*²*D* formülünü kullan (*D* = 384, 12 blok, *N* sınıf belirteci dahil). `FlopCounterMode` ile `timm.create_model(ad, img_size=448)` üzerinde doğrula. **Cevap:**  **Swin-T.** Sınıflandırıcı (768 000) dışındaki her terim *hw* ile doğrusaldır; 448'de 4. aşama 14×14'tür, pencere yine 7. Yeni toplam 4·(4 490 566 656 − 768 000) + 768 000 = 17 959 962 624; oran 3,999. **ViT-S.** 224: *N* = 197; blok 12·197·384² + 2·197²·384 = 348 585 984 + 29 805 312; 12 blok 4 540 695 552; yama gömme 196·768·384 = 57 802 752; sınıflandırıcı 384 000. Toplam 4 598 882 304. 448: *N* = 785; blok 1 389 035 520 + 473 260 800 = 1 862 296 320; 12 blok 22 347 555 840; gömme 231 211 008; toplam 22 579 150 848; oran 4,910. Bu makinede `FlopCounterMode` dört sayıyı da birebir verdi. ViT'de ek 0,91'lik pay, *N*² teriminden gelir; çözünürlük arttıkça bu pay büyür.
3. **Dikdörtgen pencerenin göreli indeksi.** *M*ₕ = 3, `M_w = 5` pencere için `goreli_indeks`'i genelleştir. Tablo kaç girdilidir? Doğru çarpanla ve yanlış çarpanla (2*M*ₕ − 1) farklı indeks sayısını say; çakışan iki Δ bul. `get_relative_position_index(3, 5)` ile karşılaştır.

**Cevap:**

Δ*y* ∈ [−2, 2] (5 değer), Δ*x* ∈ [−4, 4] (9 değer); tablo 5·9 = 45 girdi. Doğru indeks (Δ*y* + 2)·9 + (Δ*x* + 4), aralık [0, 44], 45 farklı değer; `timm` ile birebir aynı.

```
def ind(Mh, Mw, carpan):
    y, x = torch.meshgrid(torch.arange(Mh), torch.arange(Mw), indexing="ij")
    p = torch.stack([y.flatten(), x.flatten()], 1)       # (Mh*Mw, 2)
    d = p[:, None] - p[None]                              # (N, N, 2)
    return (d[..., 0] + Mh - 1) * carpan + (d[..., 1] + Mw - 1)

dogru = ind(3, 5, 2 * 5 - 1)     # 45 farklı, timm ile aynı
yanlis = ind(3, 5, 2 * 3 - 1)    # 29 farklı, aralık [0, 28]
```

Yanlış çarpan 5 ile (Δ*y*, Δ*x*) = (−2, 1): 0·5 + 5 = 5; (−1, −4): 1·5 + 0 = 5. İki farklı yer değiştirme aynı sapmayı paylaşır. Bu makinede yanlış çarpan 29 farklı indeks verdi. Kare pencerede (`M_h = M_w`) eksen karışıklığı görünmez; hata yalnız dikdörtgen pencerede ortaya çıkar (Hata 4).

**Medium yazısı fikri.** Başlık: "Swin'in üç hilesi: pencere, kaydırma ve `torch.roll`." Üç şekil: (1) Şekil 1 gibi düzenli ve kaydırılmış ızgara; (2) Şekil 2 gibi 4×4 örnekte döngüsel kaydırma ve köşeleri ayıran maske; (3) kodun maliyet grafiği: belirteç sayısına göre küresel ve pencereli dikkatin süresi ve belleği.

## Konu 3: Görü modellerini yorumlama: Grad-CAM ve dikkat haritaları

### Önce hatırla

Ön koşul: [Ders 0005](0005-resnet-ailesi.html) ve [Ders 0008](0008-oz-dikkat-ve-vit.html). Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 ([Ders 0005](0005-resnet-ailesi.html)): ResNet-50'ye 224×224 girdi verilir. Son aşamanın (`layer4`) çıkış şekli nedir? Ondan sonra hangi iki katman gelir?

**Soru 2.** Soru 2 ([Ders 0008](0008-oz-dikkat-ve-vit.html)): ViT-S/16'ya 224×224 girdi verilir. Kaç belirteç (token) vardır? Bir başın dikkat matrisinin şekli nedir? Her satırın toplamı kaçtır?

**Soru 3.** Soru 3 ([Aşama 3, Ders 0024](../../asama-3/lessons/0024-pytorch-tensor-ve-autograd.html)): `y = model(x)` çalıştı. Ağın ortasındaki bir ara tensörün ∂*y*/∂*A* gradyanını nasıl alırsın? `A.grad` neden `None` döner?

### Neden gerekli

Doğruluk yüksek diye model doğru şeye bakıyor demek değildir. Yorumlama (interpretability) haritası "bu karar için girdinin hangi bölgesi önemliydi?" sorusuna yaklaşık bir cevap verir. Üç kullanım var:

- **Hata ayıklama.** Model bir görüntüyü yanlış sınıflandırdı. Harita yanlış nesneye mi bakıyor, yoksa doğru nesneye bakıp yanlış mı karar veriyor? Grad-CAM makalesi VGG-16'nın hatalarını bu yolla inceler (Grad-CAM §6.1).
- **Kestirme öğrenme (shortcut learning).** Model, etiketle tesadüfen ilişkili ama asıl nesneyle ilgisiz bir ipucunu öğrenir: arka plan, filigran, zaman damgası, kamera modeli. Eğitim ve test aynı kaynaktan geldiği için doğruluk yüksek görünür; sahada çöker. Grad-CAM makalesi "doktor ya da hemşire" sınıflandırıcısının kişinin yüzüne ve saçına bakarak cinsiyet önyargısı öğrendiğini haritayla gösterir; eğitim verisini dengeleyince harita doğru bölgeye kayar (Grad-CAM §6.3).
- **Sızıntı (leakage) bulma.** Etiket bilgisi veri toplama sürecinden girdiye sızar ([Aşama 2, Ders 0011](../../asama-2/lessons/0011-veri-sizintisi-dogru-bolme.html)). Görüntüde bu çoğu zaman piksellerdedir: olay kayıtları başka bir kayıt cihazından gelir ve o cihaz köşeye zaman damgası basar. Bu dersin 7. kod bölümü bu durumu kurar ve haritayla yakalar.

Bir uyarıyla başlayalım. Harita bir *açıklama* değil, bir *ölçümdür*. Her yöntem farklı bir soruyu cevaplar: "girdi biraz değişirse skor ne kadar değişir?" (gradyan), "taban çizgisinden buraya gelirken skor nereden kazanıldı?" (bütünleşik gradyanlar), "hangi öznitelik haritası bu sınıfa oy verdi?" (Grad-CAM), "bilgi hangi belirteçlerden aktı?" (dikkat yayılımı). Haritanın modele sadık olup olmadığı ayrıca ölçülür (silme eğrisi, akıl sağlığı denetimi). Güzel görünen harita yanlış olabilir.

### Sezgi

Sınıf skoru *y*ᶜ (softmax öncesi logit), girdinin çok boyutlu bir fonksiyonudur. Yorumlama yöntemleri dört aileye ayrılır:

- **Gradyan.** ∂*y*ᶜ/∂*x*: pikseli biraz değiştirirsen skor ne kadar değişir? Yerel ve ucuzdur; tek bir geri geçiş yeter. Ama yerel duyarlılık önem değildir: doygun (saturated) bir özellik çok önemli olabilir ve gradyanı yine 0 olabilir.
- **Yol üzerinden toplam.** Bütünleşik gradyanlar (Integrated Gradients), bilgisiz bir taban çizgisinden (baseline) görüntüye düz bir yol çizer ve yol boyunca gradyanı toplar. Toplam atıf, skor farkına tam eşittir.
- **Aktivasyon × önem.** Son evrişim katmanının her kanalı bir "kavram dedektörü" gibidir ve konum bilgisini hâlâ taşır. CAM ve Grad-CAM bu kanalları sınıfa göre ağırlıklandırıp toplar. Harita kaba (7×7) ama sınıfa özgüdür (class-discriminative): limon için limonu, portakal için portakalı gösterir.
- **Dikkat.** ViT'de CLS belirtecinin hangi yamalardan bilgi topladığı dikkat matrisinde yazılıdır. Tek katmanın dikkati yanıltır; dikkat yayılımı katmanları çarparak bilgi akışını izler. Ama sınıfa özgü değildir.

![Grad-CAM akışı: ileri geçiş, geri geçiş, kanal ağırlığı ve harita](gorsel/k3-sek-01.png)

*Şekil 1. Grad-CAM'in akışı (Grad-CAM §3, Şekil 2'nin sadeleştirilmiş hâli). İleri geçişte hedef katmanın aktivasyonu *A*ᵏ saklanır. Geri geçişte *y*ᶜ'nin *A*ᵏ'ye göre gradyanı alınır ve her kanal için uzamsal ortalaması kanal ağırlığı *α*ₖᶜ olur. Kanallar bu ağırlıklarla toplanır, ReLU'dan geçer, girdi boyuna büyütülür. Baş GAP + doğrusal katmansa *α*ₖᶜ = *w*ₖᶜ/*Z* olur ve sonuç CAM'dir (Bölüm 6).*

Son bir sezgi: yorumlama haritası modeli açıklamalıdır, girdiyi değil. Kenar dedektörü de "nesneyi gösteren" güzel bir harita üretir; ama modele hiç bakmaz. Akıl sağlığı denetimi (sanity check) tam bunu yakalar: modelin ağırlıklarını rastgele yap; harita değişmiyorsa harita modeli anlatmıyordur.

### Matematik: adım adım

**Gösterim.** Girdi *x* ∈ ℝ³ˣᴴˣᵂ, ham piksel değerleri [0, 1] aralığında. Normalizasyon (ortalama çıkarma, standart sapmaya bölme) modelin ilk katmanı sayılır; bütün bozmalar (gürültü, taban çizgisi, silme) ham uzayda yapılır. *f* model, `y^c = f_c (x)` sınıf *c*'nin softmax öncesi skoru (logit). *C* sınıf sayısıdır. Bir evrişim katmanının çıkışı *K* kanaldır; *k*. kanal *A*ᵏ ∈ ℝᵘˣᵛ, elemanı *A*ᵢⱼᵏ. *Z* = *uv*, haritadaki konum sayısıdır (Grad-CAM §3, §3.1'deki adlarla). Harita *S* ∈ ℝᴴˣᵂ ya da *L*ᶜ ∈ ℝᵘˣᵛ.

**Neden logit?** Softmax olasılığı `p_c`, diğer sınıfların skorunu düşürerek de artar. Bu yüzden `∂p_c/∂x` haritası "*c*'yi destekleyen" bölgeyle "başka sınıfı bastıran" bölgeyi karıştırır. Simonyan ve ark. sınıf modeli görselleştirmesinde bu gerekçeyle softmax öncesi skoru kullanır (Saliency §2); Grad-CAM de *y*ᶜ'yi "softmax'tan önce" alır (Grad-CAM §3).

#### 1. Girdi gradyanı haritası (saliency)

![Türetme kartı: 1. Girdi gradyanı haritası (saliency)](gorsel/k3-tur-01.png)

*Türetme kartı: Girdi gradyanı haritası (saliency) (adımlar numaralı).*

**Neden gürültülü?** ReLU'lu bir ağ parça parça doğrusaldır (piecewise linear). Her ReLU'nun açık/kapalı durumunu sabitleyen bir bölgede ağ tam olarak `f(x) = W_(bölge)x + b_(bölge)` biçimindedir ve gradyan `W_(bölge)`'nin ilgili satırıdır. Bölge sayısı çok büyüktür; girdiyi çok az değiştirmek bile bir sınırı geçirir ve gradyan sıçrar. En büyük havuzlama da gradyanı tek konuma yönlendirir ([Ders 0003](0003-evrisimin-geri-gecisi.html)). Sonuç: komşu pikseller farklı bölgelerin ağırlıklarını görür, harita yüksek frekanslı "kar" gibi görünür. Kodun 3. bölümü bunu ölçer: girdiye *σ* = 0,01 gürültü ekleyince harita büyük ölçüde değişir.

**Doygunluk.** İkinci sorun daha temeldir. Skor bir özelliğe göre doymuşsa (özellik zaten yeterince güçlü), gradyan 0'dır; oysa özellik kararın asıl sebebidir. Elle örnekte *f*(*x*) = min(1, *x*₁ + *x*₂), *x* = (1,5; 0,5): *f*(*x*) = 1, *f*(0) = 0, ama ∇*f*(*x*) = (0, 0). Gradyan "hiçbir piksel önemli değil" der. Bu, gradyanın yerel duyarlılık ölçtüğünü, önem ölçmediğini gösterir.

#### 2. SmoothGrad: gürültülü kopyalarda ortalama

SmoothGrad (Smilkov ve ark., 2017; bu ders adla anar) gradyanı tek noktada değil, noktanın çevresinde ortalar:

![Formül: \hat S(x) = \frac{1}{n}\sum_{s=1}^{n} \nabla_x y^c(x + \varepsilon_s), \qquad \varepsilon_s \sim \mathcal{N}(0, \sigma^2 I).](gorsel/k3-form-01.png)

![Türetme kartı: 2. SmoothGrad: gürültülü kopyalarda ortalama](gorsel/k3-tur-02.png)

*Türetme kartı: SmoothGrad: gürültülü kopyalarda ortalama (adımlar numaralı).*

Bedel: *n* kat hesap. SmoothGrad doygunluğu çözmez; yalnız gürültüyü azaltır. Doygunluk için yol boyunca toplam gerekir.

#### 3. Bütünleşik gradyanlar: yol integrali ve tamlık

Bütünleşik gradyanlar (Integrated Gradients; Sundararajan, Taly, Yan, 2017; makale indirilmedi, formül burada türetilir) bir taban çizgisi *x*′ seçer ve *x*′'ten *x*'e düz yolda gradyanı toplar. Yol kesri *κ* ∈ [0, 1] ile gösterilir (Grad-CAM'in kanal ağırlığı *α*ₖᶜ ile karışmasın):

![Formül: \mathrm{IG}_i(x) = (x_i - x'_i)\int_0^1 \frac{\partial f}{\partial x_i}\big(x' + \kappa(x - x')\big)\, d\kappa .](gorsel/k3-form-02.png)

**Varsayımlar.** (V1) *f* Lipschitz süreklidir (ReLU, doğrusal katman, havuzlama, BatchNorm'un çıkarım hâli: hepsi Lipschitz; bileşkeleri de Lipschitz). (V2) Düz yol üzerinde *f*'nin türevlenemediği noktalar sonlu sayıdadır. Parça parça doğrusal ağda yol, sonlu sayıda doğrusal bölgeden geçer. Yol bir kırılma hiperdüzleminin içinde uzanmıyorsa (genel konum) bu varsayım sağlanır. İstisna örneği: *f*(*x*) = ReLU(*x*₁ − *x*₂), *x*′ = 0, *x* = (1, 1); yolun tamamı *x*₁ = *x*₂ kırılma çizgisinin üstündedir.

![Türetme kartı: 3. Bütünleşik gradyanlar: yol integrali ve tamlık](gorsel/k3-tur-03.png)

*Türetme kartı: Bütünleşik gradyanlar: yol integrali ve tamlık (adımlar numaralı).*

**Sonuç: duyarlılık.** *x* ve *x*′ yalnız *i*. özellikte farklıysa ve *f*(*x*) ≠ *f*(*x*′) ise, tamlıktan IGᵢ = *f*(*x*) − *f*(*x*′) ≠ 0 çıkar. Gradyan bu özelliği taşımaz: doygunluk örneğinde gradyan 0, IG ise (0,75; 0,25) verir ve toplamı 1 = *f*(*x*) − *f*(0)'dır (Elle örnek, Adım 3).

**Sayısal integral.** İntegral *m* adımlı Riemann toplamıyla yaklaşılır. Orta nokta kuralı:

![Formül: \mathrm{IG}_i \approx (x_i - x'_i)\,\frac{1}{m}\sum_{s=1}^{m} \frac{\partial f}{\partial x_i}\Big(x' + \tfrac{s - 1/2}{m}(x - x')\Big).](gorsel/k3-form-03.png)

Hata davranışı: *g*′ düzgün olsaydı orta nokta kuralının hatası *O*(1/*m*²) olurdu. ReLU'lu ağda *g*′ parça parça sabittir ve sıçrar. Sıçrama içeren her alt aralık en çok "sıçrama büyüklüğü × 1/*m*" kadar hata katar; toplam hata *O*(1/*m*) ve işareti düzensizdir. Bu yüzden *m* artarken hata tekdüze azalmayabilir. Pratik kural: tamlığı her zaman ölç. Sundararajan ve ark. 20-300 adımın integrali %5 içinde yaklaştırdığını bildirir; bu derste eşik %5'tir. Sağ uç kuralı (*κ*ₛ = *s*/*m*) da kullanılır; elle örnekte *m* = 4'te %50 hata verir, orta nokta ise tam sonuç verir.

**Taban çizgisi seçimi.** IG, *f*(*x*) − *f*(*x*′) farkını açıklar; taban çizgisi sorunun parçasıdır. İyi bir taban çizgisi "bilgi yok" durumunu temsil eder; *f*(*x*′) düşük olmalıdır.

- **Siyah görüntü** (*x*′ = 0): yaygın seçim. Ama siyah piksellerde *x*ᵢ − *x*′ᵢ = 0, atıf da 0'dır. Karanlık bir nesne (siyah araç, gece görüntüsü) hiç atıf alamaz.
- **Bulanık görüntü**: renkleri ve kaba yapıyı korur, ince ayrıntıyı siler. Atıf kenar ve dokuya gider. Soru "ayrıntı neyi ekledi?" olur.
- **Gürültü ya da birden çok taban çizgisinin ortalaması**: tek bir taban çizgisinin önyargısını azaltır; maliyeti katlar.

Farklı taban çizgileri farklı haritalar verir; kodun 3. bölümü iki haritanın sıra korelasyonunu ölçer. Bu bir hata değil, farklı sorunun cevabıdır.

![Bütünleşik gradyanlar: taban çizgisinden girdiye düz yol ve yol boyunca skor](gorsel/k3-sek-02.png)

*Şekil 2. Doygunluk ve bütünleşik gradyanlar (elle örnek). Sol: *f* = min(1, *x*₁ + *x*₂); turuncu bölgede *f* = 1 sabittir. *x* doygun bölgededir, orada gradyan 0'dır. Mavi çizgi taban çizgisinden *x*'e düz yoldur; noktalar *m* = 8 orta nokta örnekleridir. Sağ: yol boyunca *g*(*κ*) = *f*(*γ*(*κ*)) = min(1, 2*κ*). Skorun tamamı yolun ilk yarısında kazanılır; IG bu kazancı *x*ᵢ − *x*′ᵢ oranında özelliklere paylaştırır.*

#### 4. CAM: küresel ortalama havuzlamalı ağda sınıf etkinleşme haritası

CAM (Class Activation Mapping; Zhou ve ark., Grad-CAM makalesinde [59] olarak anılır) yalnız şu yapıda tanımlıdır: son evrişim çıkışı → küresel ortalama havuzlama (GAP) → doğrusal katman (Grad-CAM §3.1). ResNet-50 tam bu yapıdadır (Soru 1).

![Türetme kartı: 4. CAM: küresel ortalama havuzlamalı ağda sınıf etkinleşme haritası](gorsel/k3-tur-04.png)

*Türetme kartı: CAM: küresel ortalama havuzlamalı ağda sınıf etkinleşme haritası (adımlar numaralı).*

Bu bir yaklaşım değil, kesin bir ayrışımdır. Kod bunu ResNet-50'de doğrular: CAM'in ortalaması artı sapma, logite eşittir. Sınırı: yapı farklıysa (VGG'deki gibi tam bağlı katmanlar, altyazı modeli, tespit başı) CAM tanımsızdır; ağ yeniden eğitilmeden uygulanamaz (Grad-CAM §2).

#### 5. Grad-CAM: kanal ağırlığı ve ReLU'lu birleşim

Grad-CAM (Grad-CAM §3) başın yapısını şart koşmaz. İki denklemi:

![Formül: \alpha_k^c = \frac{1}{Z}\sum_{i}\sum_{j}\frac{\partial y^c}{\partial A^k_{ij}} \quad (1), \qquad L^c_{\text{Grad-CAM}} = \mathrm{ReLU}\Big(\sum_k \alpha_k^c A^k\Big) \quad (2).](gorsel/k3-form-04.png)

Bu iki denklemin nereden geldiğini adım adım kuralım.

![Türetme kartı: 5. Grad-CAM: kanal ağırlığı ve ReLU'lu birleşim](gorsel/k3-tur-05.png)

*Türetme kartı: Grad-CAM: kanal ağırlığı ve ReLU'lu birleşim (adımlar numaralı).*

Makale iki seçimi daha not eder: kanal ağırlığında uzamsal en büyük yerine ortalama deneysel olarak daha iyidir (Grad-CAM dipnot 2); *y*ᶜ sınıf skoru olmak zorunda değildir, herhangi bir türevlenebilir çıkış olabilir (Grad-CAM §3).

#### 6. Grad-CAM, CAM'i özel durum olarak içerir

Grad-CAM §3.1'deki ispatı (denklem 3-11) zincir kuralıyla daha kısa yazalım. Ağ Bölüm 4'teki yapıda olsun.

![Türetme kartı: 6. Grad-CAM, CAM'i özel durum olarak içerir](gorsel/k3-tur-06.png)

*Türetme kartı: Grad-CAM, CAM'i özel durum olarak içerir (adımlar numaralı).*

Grad-CAM daha geniştir: CAM'in tanımsız olduğu başlarda da çalışır. Elle örnekte (Adım 1b) çift doğrusal bir baş *y* = Σᵢⱼ *A*ᵢⱼ¹*A*ᵢⱼ² için Grad-CAM hesaplanır; bu başta *w*ₖ diye bir şey yoktur. Kodun 2. bölümü ResNet-50'de max |*Zα*ₖᶜ − *w*ₖᶜ|'yi ve CAM ile *Z*·(ReLU öncesi Grad-CAM) farkını ölçer.

> **Sonuç: CAM ve Grad-CAM.** GAP + doğrusal başta ∂*Y*ᶜ/∂*A*ᵢⱼᵏ = *w*ₖᶜ/*Z* sabittir; bu yüzden *α*ₖᶜ = *w*ₖᶜ/*Z* ve `L_(Grad-CAM)^c = (1/Z)ReLU(S_CAM^c)`. Genel başta Grad-CAM, konum katkısı Σₖ *g*ᵢⱼᵏ*A*ᵢⱼᵏ'deki gradyanı kanal başına uzamsal ortalamasıyla değiştirir.

#### 7. Hedef katman seçimi ve harita çözünürlüğü

Haritanın boyu, hedef katmanın uzamsal boyudur: *u* = *H*/*s*, *s* o katmana kadarki toplam adım. ResNet-50'de 224×224 girdi için:

![Tablo](gorsel/k3-tab-01.png)

Erken katman daha ince harita verir, ama iki bedeli vardır:

- **Anlam azalır.** Erken katmanın alıcı alanı ([Ders 0002](0002-alici-alan-havuzlama-derinlik-ayrik.html)) küçüktür; kanalları kenar ve doku gibi yerel öznitelikleri kodlar. Grad-CAM haritası erken katmanlara gidildikçe kötüleşir (Grad-CAM dipnot 3).
- **Doğrusallaştırma kabalaşır.** *α*ₖᶜ, hedef katmandan sonraki ağın doğrusal yaklaşımıdır. Katman ne kadar erkense sonrasında o kadar çok doğrusal olmayan katman vardır; gradyanın uzamsal ortalaması zıt işaretli katkıları birbirine karıştırır ve harita dağınıklaşır ya da büyük kısmı ReLU'da sıfırlanır.

Pratik varsayılan: son evrişim aşaması. Daha ince sınır gerekiyorsa bir aşama önceki katman ya da birden çok katmanın ortalaması denenir; sonuç her zaman silme eğrisiyle denetlenir. Kodun 2. bölümü üç katmanın haritasını çizer (Şekil 4). ViT'de "hedef katman" bir bloğun belirteçleridir; yama ızgarası 14×14'tür ve harita her zaman bu çözünürlüktedir.

#### 8. ViT'de dikkat haritası ve dikkat yayılımı

![Türetme kartı: 8. ViT'de dikkat haritası ve dikkat yayılımı](gorsel/k3-tur-07.png)

*Türetme kartı: ViT'de dikkat haritası ve dikkat yayılımı (adımlar numaralı).*

**Sınırlar.** Dikkat yayılımı kullanışlıdır ama şu varsayımlara dayanır; hepsi yaklaşımdır:

- **Dikkat ağırlığı katkı değildir.** Değer vektörlerinin büyüklüğü, çıkış izdüşümü *W*ᴼ, MLP ve LayerNorm hesaba girmez. Büyük ağırlıkla bakılan bir belirtecin değer vektörü küçükse katkısı küçüktür.
- **1/2-1/2 karışım keyfidir.** Artık yol ile dikkat yolunun gerçek oranı, iki yolun vektör normlarına bağlıdır ve katmandan katmana değişir.
- **Baş ortalaması**, özelleşmiş başları siler.
- **Sınıftan bağımsızdır.** *R* hiçbir sınıfa bakmaz; "neden portakal değil de limon?" sorusunu cevaplayamaz. Limon ve portakal için aynı haritayı verir. Sınıfa özgü harita için Grad-CAM, belirteçler 14×14 ızgaraya açılarak ViT'ye uygulanır (kodun 4. bölümü).
- **Derinlikle düzleşir.** Satır-stokastik matrislerin çarpımında satırlar birbirine benzeşir (çarpım rank 1'e yaklaşır); yamalar arasındaki farklar ortalanır ve harita dağınıklaşır. Ortak satırın tekdüze dağılım olması gerekmez; bu yalnız çift-stokastik matrislerde beklenir, dikkat matrisleri ise çift-stokastik değildir. Kod bu görüntüde entropiyi en büyük değer ln 196 ile karşılaştırır.
- **Yapay belirteçler.** Büyük ViT'lerde bazı arka plan belirteçleri global bilgi deposu olur ve dikkati toplar; harita nesne dışında parlak noktalar gösterir. Kayıt belirteçleri (register tokens) bunun için önerilmiştir ([Ders 0013](0013-dino-dinov2-dinov3.html)).

![Dikkat yayılımı elle örneği: iki katmanın karışım matrisleri ve çarpımı](gorsel/k3-sek-03.png)

*Şekil 3. Dikkat yayılımının elle örneği: 3 belirteç (0 = CLS), 2 katman, tek baş. Mavi satır *Ã*₂'nin CLS satırıdır; ham *A*₂ satırı (0,4; 0,2; 0,4)'tür ve alttaki metin bu ham satırın yama değerlerini (0,2 ve 0,4) kullanır. Yeşil satır yayılımın CLS satırıdır. Her satırın toplamı 1'dir. İki yöntem yamaların sırasını tersine çevirir: tek katmanın dikkati, belirteçlerin önceden karıştığını görmez.*

#### 9. Sadakat: silme ve ekleme eğrileri

Bir haritanın sadakati (faithfulness), modelin gerçekten o bölgelere dayanıp dayanmadığıdır. Makul görünmek (plausibility) ayrı bir şeydir: insan için anlamlı harita modele sadık olmayabilir (Grad-CAM §5.3, sadakat ile yorumlanabilirlik ödünleşimi). Grad-CAM makalesi sadakati örtme (occlusion) haritasıyla sıra korelasyonu ile ölçer (§5.3). Silme ve ekleme eğrileri (Petsiuk ve ark., 2018, RISE makalesi; adla anılır) aynı fikrin sistematik hâlidir.

![Türetme kartı: 9. Sadakat: silme ve ekleme eğrileri](gorsel/k3-tur-08.png)

*Türetme kartı: Sadakat: silme ve ekleme eğrileri (adımlar numaralı).*

**Dağılım dışı bozma.** Rastgele dağılmış tek tek siyah pikseller doğal görüntüde yoktur. Ağ bu "tuz-biber" deseni karşısında olasılığı sebepsiz yere düşürür; rastgele sıranın silme eğrisi yapay olarak iyi görünür. Bitişik bölge silen yöntem (Grad-CAM) ise doğal görünümlü bir görüntü bırakır. Karşılaştırma bu yüzden yönteme değil, bozmaya göre değişir. Bu derste silme 8×8 bloklarla ve iki taban değerle yapılır: siyaha silme ve bulanığa silme (silinen blok, görüntünün bulanık hâliyle değiştirilir). Kod piksel düzeyindeki sonucu da yazar. Ölçüm şunu gösterir: siyaha silmede blok kullanmak bile yetmez, rastgele sıra Grad-CAM'den düşük AUC alır; bulanığa silmede ve eklemede Grad-CAM rastgeleden açıkça iyidir. Bulanık değiştirme doğal görüntüye daha yakın kalır; siyah bloklar ise ağın hiç görmediği keskin kenarlar üretir.

#### 10. Akıl sağlığı denetimi: ağırlıklar rastgeleleşince harita değişmeli

Adebayo ve ark. (2018, "Sanity Checks for Saliency Maps"; adla anılır) basit bir şart koyar: açıklama modele bağlıysa, model değişince açıklama da değişmelidir.

![Türetme kartı: 10. Akıl sağlığı denetimi: ağırlıklar rastgeleleşince harita değişmeli](gorsel/k3-tur-09.png)

*Türetme kartı: Akıl sağlığı denetimi: ağırlıklar rastgeleleşince harita değişmeli (adımlar numaralı).*

Adebayo ve ark. ayrıca veri rastgeleleştirme testini önerir: aynı ağı rastgele etiketlerle eğit; harita gerçek etiketli ağınkine benziyorsa, harita etiket-girdi ilişkisini anlatmıyordur. "Gradyan × girdi" gibi girdiyle çarpılan yöntemler girdinin kenarlarını taşıdığı için kısmen başarısız olur.

#### 11. Güvenlik kamerası örneği: zaman damgası ve arka plan kestirmesi

![Türetme kartı: 11. Güvenlik kamerası örneği: zaman damgası ve arka plan kestirmesi](gorsel/k3-tur-10.png)

*Türetme kartı: Güvenlik kamerası örneği: zaman damgası ve arka plan kestirmesi (adımlar numaralı).*

**Arka plan kestirmesi** aynı mantıkla oluşur: kamyonlar hep yükleme rampasında, otomobiller hep otoparkta çekildiyse model rampayı öğrenir. Harita bu kez kutuda değil, aracın dışında yoğunlaşır. Denetim de aynıdır: nesne kutusunun içindeki kütle payı. Grad-CAM makalesindeki "doktor-hemşire" örneği (Grad-CAM §6.3) aynı olgunun insan görüntüsündeki biçimidir.

### Elle örnek

Beş küçük hesap. Her ara sonucu kâğıda yaz; kodun 1. bölümü aynı sayıları basar.

#### Adım 1: Grad-CAM ve CAM, iki kanal, 2×2 harita

![Formül: A^1 = \begin{pmatrix}1&0\\2&1\end{pmatrix},\quad A^2 = \begin{pmatrix}0&3\\1&0\end{pmatrix},\quad w^c = (2,\,-1),\quad b^c = 0,\quad Z = 4.](gorsel/k3-form-05.png)

- GAP: *F*¹ = (1 + 0 + 2 + 1)/4 = 1, *F*² = (0 + 3 + 1 + 0)/4 = 1. Skor: *y*ᶜ = 2·1 + (−1)·1 = 1.
- Gradyan (Bölüm 6, adım 2): ∂*y*ᶜ/∂*A*ᵢⱼ¹ = *w*₁/*Z* = 2/4 = 0,5; ∂*y*ᶜ/∂*A*ᵢⱼ² = −1/4 = −0,25. Dört konumda da aynı.
- Kanal ağırlığı (denklem 1): *α*₁ = (1/4)(0,5·4) = 0,5, *α*₂ = −0,25. *Zα* = (2, −1) = *w*ᶜ.
- ReLU öncesi: `0,5A^1 − 0,25A^2 = [0,5 − 0 0 − 0,75; 1 − 0,25 0,5 − 0] = [0,5 −0,75; 0,75 0,5]`.
- Grad-CAM (denklem 2): `[0,5 0; 0,75 0,5]`.
- CAM: `2A^1 − A^2 = [2 −3; 3 2]`. Bu, ReLU öncesi haritanın tam *Z* = 4 katıdır. CAM'in ortalaması (2 − 3 + 3 + 2)/4 = 1 = *y*ᶜ − *b*ᶜ (Bölüm 4, adım 4).
- Ölçekleme: Grad-CAM /0,75 → `[0,667 0; 1 0,667]`; ReLU(CAM)/3 → aynı matris. İki yöntem bu başta ayırt edilemez.

#### Adım 2: CAM'in tanımsız olduğu baş

Aynı *A*¹, *A*²; baş çift doğrusal: *y* = Σᵢⱼ *A*ᵢⱼ¹*A*ᵢⱼ² = 1·0 + 0·3 + 2·1 + 1·0 = 2. Burada *w*ₖ yoktur, CAM yazılamaz.

- ∂*y*/∂*A*¹ = *A*², ∂*y*/∂*A*² = *A*¹. Gradyan artık konuma bağlıdır.
- *α*₁ = ort(*A*²) = (0 + 3 + 1 + 0)/4 = 1, *α*₂ = ort(*A*¹) = 1.
- Grad-CAM: `ReLU(A^1 + A^2) = [1 3; 3 1]`.
- Not: bu baş ikinci dereceden homojendir; Euler özdeşliği Σ *g*⊙*A* = 2*y* = 4 verir (Σ *A*²⊙*A*¹ + Σ *A*¹⊙*A*² = 2 + 2). Haritanın toplamı (8) skora eşit değildir: Grad-CAM genel başta göreli bir haritadır.

#### Adım 3: doygunluk ve bütünleşik gradyanlar

*f*(*x*) = 1 − ReLU(1 − *x*₁ − *x*₂) = min(1, *x*₁ + *x*₂), *x* = (1,5; 0,5), taban çizgisi *x*′ = (0, 0). Şekil 2.

- *f*(*x*) = min(1, 2) = 1, *f*(*x*′) = 0. Fark 1.
- Gradyan: 1 − *x*₁ − *x*₂ = −1 < 0, ReLU kapalı; ∇*f*(*x*) = (0, 0). Gradyan × girdi de (0, 0).
- Yol: *γ*(*κ*) = (1,5*κ*; 0,5*κ*), toplam *s* = 2*κ*. ∂*f*/∂*x*ᵢ = 1 eğer 2*κ* < 1, değilse 0. (Tam 2*κ* = 1 noktasında PyTorch ReLU′(0) = 0 alır.)
- Tam integral: ∫₀¹[2*κ* < 1] *dκ* = 0,5. IG = (1,5·0,5; 0,5·0,5) = (0,75; 0,25). Toplam 1 = *f*(*x*) − *f*(*x*′): tamlık.
- Sağ uç kuralı, *m* = 4: *κ* = 0,25; 0,5; 0,75; 1 → *s* = 0,5; 1; 1,5; 2 → gradyan 1, 0, 0, 0 → ortalama 0,25 → IG = (0,375; 0,125), toplam 0,5: %50 tamlık hatası.
- Orta nokta kuralı, *m* = 4: *κ* = 0,125; 0,375; 0,625; 0,875 → *s* = 0,25; 0,75; 1,25; 1,75 → gradyan 1, 1, 0, 0 → ortalama 0,5 → IG = (0,75; 0,25): tam sonuç. Kırılma noktası (*κ* = 0,5) alt aralık sınırına denk geldiği için hata 0'dır; genel durumda öyle değildir.

#### Adım 4: dikkat yayılımı, 3 belirteç, 2 katman

![Formül: A_1 = \begin{pmatrix}0{,}2&0{,}6&0{,}2\\0{,}5&0{,}5&0\\0&0{,}5&0{,}5\end{pmatrix},\qquad A_2 = \begin{pmatrix}0{,}4&0{,}2&0{,}4\\0&1&0\\0{,}5&0&0{,}5\end{pmatrix}.](gorsel/k3-form-06.png)

- *Ã*₁ = (1/2)*A*₁ + (1/2)*I*: ilk satır (0,1 + 0,5; 0,3; 0,1) = (0,6; 0,3; 0,1); ikinci (0,25; 0,25 + 0,5; 0) = (0,25; 0,75; 0); üçüncü (0; 0,25; 0,25 + 0,5) = (0; 0,25; 0,75).
- *Ã*₂: (0,7; 0,1; 0,2), (0; 1; 0), (0,25; 0; 0,75).
- *R* = *Ã*₂*Ã*₁, ilk satır: 0,7·(0,6; 0,3; 0,1) + 0,1·(0,25; 0,75; 0) + 0,2·(0; 0,25; 0,75) = (0,42 + 0,025 + 0; 0,21 + 0,075 + 0,05; 0,07 + 0 + 0,15) = (0,445; 0,335; 0,22). Toplam 1.
- Üçüncü satır: 0,25·(0,6; 0,3; 0,1) + 0,75·(0; 0,25; 0,75) = (0,15; 0,2625; 0,5875). Toplam 1.
- Karşılaştırma (Şekil 3): ham son katman CLS satırı yama 2'ye (0,4) yama 1'den (0,2) fazla bakar; yayılım yama 1'e (0,335) yama 2'den (0,22) fazla pay verir.

#### Adım 5: silme eğrisinin alanı

Beş nokta, *t* = 0; 0,25; 0,5; 0,75; 1, adım Δ*t* = 0,25. Yamuk kuralı: AUC = Δ*t* (*p*₀/2 + *p*₁ + *p*₂ + *p*₃ + (*p*₄/2)).

- İyi harita, *p* = (0,9; 0,3; 0,1; 0,05; 0,02): 0,25 (0,45 + 0,3 + 0,1 + 0,05 + 0,01) = 0,25·0,91 = 0,2275.
- Rastgele sıra, *p* = (0,9; 0,8; 0,6; 0,3; 0,02): 0,25 (0,45 + 0,8 + 0,6 + 0,3 + 0,01) = 0,25·2,16 = 0,54.

İki eğri aynı noktada başlar ve aynı noktada biter; fark aradaki düşüş hızıdır. Silme AUC'u yalnız bir sıralamayı değerlendirir; haritanın mutlak değerlerine bakmaz.

### Kod: sıfırdan ve doğrulama

Dosya: `asama-5/kod/0010_gradcam_yorumlama.py`. Çalıştırma (GPU kuralı, tek GPU süreci):

```
asama-5\.venv-gpu\Scripts\python.exe araclar\gpu_calistir.py asama-5\.venv-gpu\Scripts\python.exe asama-5\kod\0010_gradcam_yorumlama.py
```

Ortam: Python 3.12, PyTorch 2.15.0+cu132, torchvision 0.29.2, timm 1.0.31, `grad-cam` 1.5.7 (bu ders için aynı ortama `pip install grad-cam` ile kuruldu; bağımlılık olarak `ttach` 0.0.3 ve `opencv-python-headless` 5.1.0.95 geldi), OpenCV 5.1, NumPy 2.5.4, SciPy, Matplotlib 3.11.2. GPU: RTX 5070 Ti. Süre 36 saniye, tepe GPU belleği 2,27 GiB. Tohum sabit. 7. bölümdeki eğitim cuDNN belirlenimci kipte koşar (`cudnn.deterministic = True`, `benchmark = False`); bu ayar olmadan GPU'da eğitim belirlenimci değildir ve sayılar koşudan koşuya birkaç yüzde değişir. Aynı makinede iki koşu 7. bölümde aynı sayıları verdi; 3. bölümdeki IG toplamları son basamakta (10⁻⁴) oynayabilir. TF32 kapalıdır: iki ayrı ileri geçişin sayıları karşılaştırılabilsin.

**Ağırlıklar ve lisans.** ResNet-50: torchvision `IMAGENET1K_V1` (resmî torchvision deposu, BSD-3 lisanslı kütüphane; ağırlıklar ImageNet üzerinde eğitilmiştir, ImageNet'in kullanım koşulları geçerlidir). Kaynak notu timm `resnet50` adını verir; bu ders torchvision sürümünü seçer, çünkü `fc` katmanı CAM denetimi için doğrudan erişilir ve `pytorch-grad-cam` belgeleri bu modeli kullanır. ViT-S/16: timm `vit_small_patch16_224` (Hugging Face `timm/` resmî deposu, Apache-2.0). İkisi de ilk çalıştırmada `asama-5/agirlik/` altına iner. Görüntüler `asama-4/veri/opencv/` örnekleridir (`fruits.jpg`, `messi5.jpg`, `baboon.jpg`); en-boy oranı korunmadan 224×224'e küçültülür. CIFAR-10: `asama-5/veri`.

**Yardımcı parçalar.**

- `Normalize`: modeli sarar; girdi ham [0, 1] piksel. Bütün bozmalar ham uzayda kalır.
- `girdi_gradyani(model, x, c)`: batch'teki her örnek için ∂*y*ᶜ/∂*x*. Skorları toplayıp tek `autograd.grad` çağrısı yapar; örnekler birbirini etkilemediği için toplamın gradyanı, her örneğin kendi gradyanıdır (`eval()` kipinde BatchNorm örnekleri karıştırmaz).
- `gradcam_sifirdan(model, katman, x, c)`: ileri kanca çıkış tensörünü *A* saklar ve ona `register_hook` ile gradyan kancası takar. `y.backward()` sonrası denklem (1) `dA.sum((1,2))/Z`, denklem (2) `(alfa*A).sum(0).clamp(min=0)`. Kanca `finally` içinde sökülür; yoksa sonraki her ileri geçişte yeniden çalışır.
- `kutuphane_gibi(h)`: `pytorch-grad-cam`'in ölçekleme yolunu taklit eder: min-max, `cv2.resize`, yeniden min-max.
- `saliency`, `smoothgrad`, `ig`: Bölüm 1-3'ün formülleri. `ig` orta nokta kuralını kullanır, yolu 16'lık parçalarla işler ve tamlık için *f*(*x*) − *f*(*x*′)'i de döndürür.
- `yayilim(dikkatler)`: Bölüm 8'deki *R*ₗ = *Ã*ₗ*R*ₗ₋₁. Dikkat matrisleri, timm'in birleşik çekirdeği kapatılarak (`fused_attn = False`) `attn_drop` modülüne takılan ileri kancayla alınır; çıkarımda dropout birim işlemdir, girdisi softmax'ın kendisidir.
- `egri(x, harita, c, baslangic, hedef, blok)`: harita 8×8 blok ortalamasıyla küçültülür, bloklar sıralanır; 51 noktadaki görüntüler 17'lik parçalarla tek seferde değerlendirilir.
- `KucukCNN`: 5 evrişim + GAP + doğrusal katman; CAM'in istediği yapı. `damga`: `cv2.putText` ile sol üst köşeye "12:04".

**Bölümler ve eşikler.**

1. Elle örnekler (float64, CPU). Elle hesapla birebir aynı sayılar.
2. ResNet-50 Grad-CAM: `max |Zα − w_fc|` eşik 10⁻⁵; `pytorch-grad-cam` ile en büyük fark, eşik 10⁻⁴; sınıf ayırt ediciliği; üç hedef katman.
3. Girdi gradyanı ve SmoothGrad kararlılığı (Spearman); IG tamlık hatası, *m* = 256'da eşik %5, iki taban çizgisi.
4. ViT: birleşik ve açık dikkatin logit farkı, eşik 10⁻³; yayılımın satır toplamı; entropi; ViT Grad-CAM ile sınıf karşılaştırması.
5. Silme ve ekleme: 3 görüntü, 50 adım, 8×8 blok. Üç ölçü: siyaha silme, bulanığa silme, bulanıktan ekleme. Her biri için eşik: Grad-CAM'in AUC'u rastgele sıradan iyi olmalı (silmede küçük, eklemede büyük). Üç sonuç da ayrı yazılır.
6. Akıl sağlığı: kademeli rastgeleleştirme; bütün ağ rastgele iken Grad-CAM için |*ρ*| < 0,5.
7. Zaman damgası: iki model, üç test kümesi; sızıntılı modelin kutudaki Grad-CAM payı temiz modelinkinin 2 katını aşarsa "model damgaya bakıyor".

```
"""Ders 0010 — Görü modellerini yorumlama: Grad-CAM ve dikkat haritaları.

Bölümler:
  1. Elle örnekler: Grad-CAM ve CAM (2 kanal, 2x2), doygunluk ve bütünleşik
     gradyanlar, dikkat yayılımı (3 belirteç, 2 katman), silme eğrisinin alanı
  2. ResNet-50'de Grad-CAM sıfırdan (hook): CAM'in özel durum olması,
     pytorch-grad-cam ile karşılaştırma, sınıf ayırt ediciliği, hedef katman
  3. Girdi gradyanı (saliency), SmoothGrad, bütünleşik gradyanlar:
     tamlık hatası adım sayısına göre, iki taban çizgisi
  4. ViT-S/16'da dikkat haritası ve dikkat yayılımı; ViT Grad-CAM ile karşılaştırma
  5. Silme ve ekleme eğrileri (sadakat)
  6. Akıl sağlığı denetimi: ağırlıkları üstten alta rastgeleleştirme
  7. Güvenlik kamerası örneği: zaman damgasına bakan model (kestirme öğrenme)
GPU, gpu_calistir.py ile çalıştırılır. Tohum sabit; 7. bölümde cuDNN belirlenimci kipte.
Ağırlıklar asama-5/agirlik altına iner.
"""
import importlib.metadata
import os
import time
from pathlib import Path

KOK = Path(__file__).resolve().parents[2]                 # ml-yol-haritasi
os.environ.setdefault("TORCH_HOME", str(KOK / "asama-5/agirlik/torch"))
os.environ.setdefault("HF_HOME", str(KOK / "asama-5/agirlik/hf"))

import cv2
import matplotlib
matplotlib.use("Agg")                                     # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
import scipy.stats
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision.models import ResNet50_Weights, resnet50
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

t_bas = time.time()
CIKTI = KOK / "asama-5/kod/cikti"
CIKTI.mkdir(exist_ok=True)
GORUNTU = KOK / "asama-4/veri/opencv"
CIHAZ = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)
np.random.seed(0)
# TF32 kapalı: iki ayrı ileri geçiş (bizim kod ve kütüphane) aynı float32 sonucu versin
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
np.set_printoptions(precision=4, suppress=True)
print(f"torch {torch.__version__}, torchvision {torchvision.__version__}, timm {timm.__version__}, "
      f"grad-cam {importlib.metadata.version('grad-cam')}, "
      f"cihaz {CIHAZ}")


# ================================================================ yardımcılar
class Normalize(nn.Module):
    """[0, 1] aralığındaki RGB girdiyi normalize edip modele verir.

    Bütün bozmalar (gürültü, taban çizgisi, silme) ham piksel uzayında yapılır;
    normalizasyon modelin bir parçası olur."""

    def __init__(self, model, ort, ss):
        super().__init__()
        self.m = model
        self.register_buffer("ort", torch.tensor(ort).view(1, 3, 1, 1))
        self.register_buffer("ss", torch.tensor(ss).view(1, 3, 1, 1))

    def forward(self, x):
        return self.m((x - self.ort) / self.ss)


def goruntu_oku(ad, boy=224):
    """BGR dosyayı oku, boy x boy'a küçült (en-boy oranı korunmaz), RGB [0,1] tensör."""
    b = cv2.imread(str(GORUNTU / ad))
    r = cv2.cvtColor(cv2.resize(b, (boy, boy), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    return torch.from_numpy(r).permute(2, 0, 1).float().div(255).unsqueeze(0)


def girdi_gradyani(model, x, c):
    """y^c'nin girdiye göre gradyanı. x: (B, 3, H, W); her örnek için aynı sınıf c."""
    x = x.clone().requires_grad_(True)
    y = model(x)[:, c].sum()                              # toplam: örnekler bağımsız
    (g,) = torch.autograd.grad(y, x)
    return g


def olcekle(h):
    """Haritayı [0, 1]'e çek (en küçük 0, en büyük 1). Sabit haritada sıfır döner."""
    h = h - h.min()
    return h / (h.max() + 1e-12)


def spearman(a, b):
    """İki haritanın sıra korelasyonu; biri sabitse tanımsız (nan)."""
    a, b = np.ravel(a), np.ravel(b)
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(scipy.stats.spearmanr(a, b).statistic)


# ================================================================ 1. elle örnekler
print("\n=== 1. Elle örnekler ===")
# 1a. Grad-CAM ve CAM: iki kanal, 2x2 öznitelik haritası
A = torch.tensor([[[1., 0.], [2., 1.]],
                  [[0., 3.], [1., 0.]]], dtype=torch.float64, requires_grad=True)
w = torch.tensor([2., -1.], dtype=torch.float64)          # sınıf c'nin GAP-doğrusal ağırlıkları
y = (w * A.mean(dim=(1, 2))).sum()                        # y^c = sum_k w_k * GAP(A^k)
(dA,) = torch.autograd.grad(y, A)
Z = 4
alfa = dA.sum(dim=(1, 2)) / Z                             # denklem (1)
on_relu = (alfa.view(2, 1, 1) * A.detach()).sum(0)
gradcam = on_relu.clamp(min=0)                            # denklem (2)
cam = (w.view(2, 1, 1) * A.detach()).sum(0)               # CAM: sum_k w_k A^k
print("y^c =", y.item())
print("dy/dA^1 =", dA[0].numpy().ravel(), " dy/dA^2 =", dA[1].numpy().ravel())
print("alfa =", alfa.numpy(), " Z * alfa =", (Z * alfa).numpy(), " w =", w.numpy())
print("ReLU öncesi harita =", on_relu.numpy().ravel(), " Grad-CAM =", gradcam.numpy().ravel())
print("CAM =", cam.numpy().ravel(), " CAM / (Z * ReLU öncesi) =", (cam / (Z * on_relu)).numpy().ravel())

# 1b. CAM'in tanımsız olduğu bir baş: y = sum_ij A^1_ij A^2_ij (çift doğrusal)
A2 = A.detach().clone().requires_grad_(True)
y2 = (A2[0] * A2[1]).sum()
(dA2,) = torch.autograd.grad(y2, A2)
alfa2 = dA2.sum(dim=(1, 2)) / Z
print("çift doğrusal baş: y =", y2.item(), " alfa =", alfa2.numpy(),
      " Grad-CAM =", (alfa2.view(2, 1, 1) * A2.detach()).sum(0).clamp(min=0).numpy().ravel())

# 1c. Doygunluk: f(x) = 1 - ReLU(1 - x1 - x2) = min(1, x1 + x2)
def f_doy(x):
    return 1 - F.relu(1 - x[..., 0] - x[..., 1])

x = torch.tensor([1.5, 0.5], dtype=torch.float64, requires_grad=True)
(gx,) = torch.autograd.grad(f_doy(x), x)
print("doygunluk: f(x) =", f_doy(x).item(), " f(0) =", f_doy(torch.zeros(2, dtype=torch.float64)).item(),
      " gradyan =", gx.numpy(), " gradyan*girdi =", (gx * x.detach()).numpy())


def ig_kural(f, x, taban, m, kural):
    """Bütünleşik gradyanlar, m adımlı Riemann toplamı. kural: 'sag' ya da 'orta'."""
    s = torch.arange(1, m + 1, dtype=torch.float64)
    a = s / m if kural == "sag" else (s - 0.5) / m
    yol = (taban + a.view(-1, 1) * (x - taban)).requires_grad_(True)
    (g,) = torch.autograd.grad(f(yol).sum(), yol)
    return (x - taban) * g.mean(0), a


for kural in ("sag", "orta"):
    ig, a = ig_kural(f_doy, x.detach(), torch.zeros(2, dtype=torch.float64), 4, kural)
    print(f"IG m=4 kural={kural}: yol kesri κ = {a.numpy()} -> IG = {ig.numpy()}, toplam = {ig.sum().item():.4f}")
ig, _ = ig_kural(f_doy, x.detach(), torch.zeros(2, dtype=torch.float64), 1000, "orta")
print("IG m=1000 orta:", ig.numpy(), " toplam =", round(ig.sum().item(), 6), " f(x)-f(0) = 1.0")

# 1d. Dikkat yayılımı: 3 belirteç (0 = CLS), 2 katman, tek baş
A_1 = np.array([[0.2, 0.6, 0.2], [0.5, 0.5, 0.0], [0.0, 0.5, 0.5]])
A_2 = np.array([[0.4, 0.2, 0.4], [0.0, 1.0, 0.0], [0.5, 0.0, 0.5]])
I3 = np.eye(3)
At1, At2 = 0.5 * A_1 + 0.5 * I3, 0.5 * A_2 + 0.5 * I3
R = At2 @ At1
print("Ã1 =\n", At1, "\nÃ2 =\n", At2, "\nR = Ã2 Ã1 =\n", R)
print("satır toplamları:", R.sum(1), " CLS satırı (yamalar 1, 2):", R[0, 1:], " ham son katman:", A_2[0, 1:])

# 1e. Silme eğrisinin alanı (yamuk kuralı)
kesir = np.linspace(0, 1, 5)
p_iyi = np.array([0.9, 0.3, 0.1, 0.05, 0.02])
p_rast = np.array([0.9, 0.8, 0.6, 0.3, 0.02])
print("silme AUC: iyi harita", round(np.trapezoid(p_iyi, kesir), 4),
      " rastgele sıra", round(np.trapezoid(p_rast, kesir), 4))


# ================================================================ 2. Grad-CAM (ResNet-50)
print("\n=== 2. Grad-CAM sıfırdan (ResNet-50, IMAGENET1K_V1) ===")
agirlik = ResNet50_Weights.IMAGENET1K_V1
SINIF = agirlik.meta["categories"]
r50 = Normalize(resnet50(weights=agirlik), (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)).eval().to(CIHAZ)
for p in r50.parameters():
    p.requires_grad_(False)                               # yalnız girdiye/aktivasyona gradyan

goruntuler = {ad: goruntu_oku(ad).to(CIHAZ) for ad in ("fruits.jpg", "messi5.jpg", "baboon.jpg")}
with torch.no_grad():
    for ad, xg in goruntuler.items():
        p = r50(xg).softmax(1)[0]
        t = p.topk(3)
        print(f"{ad:11s}", ", ".join(f"{SINIF[i]} ({i}) {v:.3f}" for v, i in zip(t.values.tolist(), t.indices.tolist())))


def gradcam_sifirdan(model, katman, x, c):
    """Hook'larla Grad-CAM. Dönüş: ReLU'lu harita (h, w), ReLU öncesi harita, alfa, A."""
    kayit = {}

    def ileri_kanca(modul, girdi, cikti):
        kayit["A"] = cikti                                # A^k: (1, K, h, w)
        cikti.register_hook(lambda g: kayit.__setitem__("dA", g))   # geri geçişte dy/dA

    h = katman.register_forward_hook(ileri_kanca)
    try:
        y = model(x)[0, c]                                # softmax öncesi skor y^c
        model.zero_grad(set_to_none=True)
        y.backward()
    finally:
        h.remove()
    A_, dA_ = kayit["A"].detach()[0], kayit["dA"][0]
    Z_ = A_.shape[1] * A_.shape[2]
    alfa_ = dA_.sum(dim=(1, 2)) / Z_                      # denklem (1): küresel ortalama
    on = (alfa_.view(-1, 1, 1) * A_).sum(0)               # sum_k alfa_k A^k
    return on.clamp(min=0), on, alfa_, A_, y.item()


def buyut(h, boy=224):
    """(h, w) haritayı ikili doğrusal aradeğerlemeyle boy x boy'a büyüt."""
    return F.interpolate(h[None, None], size=(boy, boy), mode="bilinear", align_corners=False)[0, 0]


x_m = goruntuler["fruits.jpg"].clone().requires_grad_(True)
LIMON, PORTAKAL = 951, 950
gc, on, alfa_r, A_r, y_r = gradcam_sifirdan(r50, r50.m.layer4, x_m, LIMON)
Wfc = r50.m.fc.weight[LIMON]
print(f"layer4 çıkışı A: {tuple(A_r.shape)}, Z = {A_r.shape[1] * A_r.shape[2]}")
print(f"CAM özel durumu: max |Z * alfa - w_fc| = {(49 * alfa_r - Wfc).abs().max().item():.2e} (eşik 1e-5)")
cam_r = (Wfc.view(-1, 1, 1) * A_r).sum(0)              # CAM: sum_k w_k^c A^k
print(f"CAM haritası = 49 * ReLU öncesi Grad-CAM: max fark = {(cam_r - 49 * on).abs().max().item():.2e}")
print(f"GAP(CAM) + b = {(cam_r.mean() + r50.m.fc.bias[LIMON]).item():.4f}, y^c = {y_r:.4f}")

# pytorch-grad-cam ile karşılaştırma. Kütüphanenin yolu: ReLU -> min-max -> cv2.resize -> yeniden min-max.
# İkinci ölçekleme gerekir: 7x7 -> 224x224 büyütmede örnek noktaları hücre merkezine denk gelmez,
# büyütülmüş haritanın en büyüğü 1'in biraz altında kalır.
def kutuphane_gibi(h):
    h = h - h.min()
    h = h / (1e-7 + h.max())
    h = cv2.resize(np.float32(h), (224, 224))          # ikili doğrusal
    h = h - h.min()
    return h / (1e-7 + h.max())


with GradCAM(model=r50, target_layers=[r50.m.layer4]) as gcam:
    onun = gcam(input_tensor=goruntuler["fruits.jpg"].clone().requires_grad_(True),
                targets=[ClassifierOutputTarget(LIMON)])[0]
tek = gc.cpu().numpy() - gc.cpu().numpy().min()
tek = cv2.resize(np.float32(tek / (1e-7 + tek.max())), (224, 224))
print(f"tek ölçekleme: büyütülmüş haritanın en büyüğü {tek.max():.5f}, kütüphaneyle max fark "
      f"{np.abs(tek - onun).max():.2e}")
fark = np.abs(kutuphane_gibi(gc.cpu().numpy()) - onun).max()
print(f"pytorch-grad-cam ile max fark (224x224, [0,1] ölçek): {fark:.2e} (eşik 1e-4) -> "
      f"{'geçti' if fark < 1e-4 else 'KALDI'}")

# Sınıf ayırt ediciliği: limon sağ altta, portakal dilimi ortada-solda
haritalar = {}
for ad, c in (("limon", LIMON), ("portakal", PORTAKAL)):
    xg = goruntuler["fruits.jpg"].clone().requires_grad_(True)
    h, *_ = gradcam_sifirdan(r50, r50.m.layer4, xg, c)
    H = buyut(h).cpu().numpy()
    haritalar[ad] = H
    sag_alt = H[112:, 112:].sum() / H.sum()
    yy, xx = np.mgrid[0:224, 0:224]
    print(f"{ad:9s}: haritanın sağ alt çeyrekteki payı {sag_alt:.3f}; "
          f"ağırlık merkezi (satır, sütun) = ({(yy * H).sum() / H.sum():.0f}, {(xx * H).sum() / H.sum():.0f})")

# Hedef katmanın çözünürlüğe etkisi
katman_haritalari = {}
for ad in ("layer2", "layer3", "layer4"):
    xg = goruntuler["fruits.jpg"].clone().requires_grad_(True)
    h, on_, alfa_, A_, _ = gradcam_sifirdan(r50, getattr(r50.m, ad), xg, LIMON)
    katman_haritalari[ad] = buyut(h).cpu().numpy()
    H = katman_haritalari[ad]
    print(f"{ad}: A şekli {tuple(A_.shape)}, piksel başına harita hücresi {224 // A_.shape[1]}x{224 // A_.shape[1]}, "
          f"sağ alt çeyrek payı {H[112:, 112:].sum() / max(H.sum(), 1e-12):.3f}, "
          f"sıfırdan büyük hücre oranı {(h > 0).float().mean().item():.2f}")

fig, ax = plt.subplots(1, 5, figsize=(15, 3.4))
img_m = goruntuler["fruits.jpg"][0].permute(1, 2, 0).cpu().numpy()
ax[0].imshow(img_m); ax[0].set_title("girdi (fruits.jpg)")
for i, ad in enumerate(("layer2", "layer3", "layer4")):
    ax[i + 1].imshow(img_m); ax[i + 1].imshow(olcekle(katman_haritalari[ad]), cmap="jet", alpha=0.5)
    ax[i + 1].set_title(f"limon, {ad}")
ax[4].imshow(img_m); ax[4].imshow(olcekle(haritalar["portakal"]), cmap="jet", alpha=0.5)
ax[4].set_title("portakal, layer4")
for a in ax:
    a.axis("off")
plt.tight_layout(); plt.savefig(CIKTI / "0010_gradcam_katmanlar.png", dpi=110); plt.close()


# ================================================================ 3. saliency, SmoothGrad, IG
print("\n=== 3. Girdi gradyanı, SmoothGrad, bütünleşik gradyanlar (messi5.jpg, sınıf 805) ===")
TOP = 805
x_f = goruntuler["messi5.jpg"]
torch.manual_seed(0)


def saliency(x, c):
    """Simonyan §3.1: S_ij = max_kanal |dy^c/dx|."""
    return girdi_gradyani(r50, x, c)[0].abs().amax(0)


def smoothgrad(x, c, n=50, oran=0.15, tohum=0):
    """n gürültülü kopyada gradyanın ortalaması; sigma = oran * (max - min)."""
    g = torch.Generator(device=x.device).manual_seed(tohum)
    sigma = oran * (x.max() - x.min())
    toplam = torch.zeros_like(x)
    for i in range(0, n, 25):
        b = min(25, n - i)
        xn = x + sigma * torch.randn((b,) + x.shape[1:], generator=g, device=x.device)
        toplam += girdi_gradyani(r50, xn, c).sum(0, keepdim=True)
    return (toplam / n)[0].abs().amax(0)


def ig(x, taban, c, m, parti=16):
    """Bütünleşik gradyanlar, orta nokta kuralı. Dönüş: atıf (3, H, W), tamlık hatası."""
    a = (torch.arange(1, m + 1, device=x.device, dtype=torch.float32) - 0.5) / m
    gtop = torch.zeros_like(x)
    for i in range(0, m, parti):
        ab = a[i:i + parti].view(-1, 1, 1, 1)
        gtop += girdi_gradyani(r50, taban + ab * (x - taban), c).sum(0, keepdim=True)
    atif = ((x - taban) * gtop / m)[0]
    with torch.no_grad():
        fark = (r50(x)[0, c] - r50(taban)[0, c]).item()
    return atif, atif.sum().item(), fark


sal = saliency(x_f, TOP)
sg = smoothgrad(x_f, TOP)
# Gürültü ölçüsü: girdiye çok küçük gürültü (sigma = 0,01) eklenince harita ne kadar değişiyor?
g0 = torch.Generator(device=CIHAZ).manual_seed(1)
x_k = x_f + 0.01 * torch.randn(x_f.shape, generator=g0, device=CIHAZ)
rho_sal = spearman(sal.cpu().numpy(), saliency(x_k, TOP).cpu().numpy())
rho_sg = spearman(sg.cpu().numpy(), smoothgrad(x_k, TOP, tohum=1).cpu().numpy())
print(f"küçük gürültüye kararlılık (Spearman): girdi gradyanı {rho_sal:.3f}, SmoothGrad (n=50) {rho_sg:.3f}")

taban_siyah = torch.zeros_like(x_f)
taban_bulanik = torchvision.transforms.functional.gaussian_blur(x_f, kernel_size=51, sigma=20.0)
print("taban çizgisi skorları y^c(x') : siyah", round(r50(taban_siyah)[0, TOP].item(), 3),
      " bulanık", round(r50(taban_bulanik)[0, TOP].item(), 3), " görüntü", round(r50(x_f)[0, TOP].item(), 3))
tamlik = {"siyah": [], "bulanik": []}
ETIKET = {"siyah": "siyah", "bulanik": "bulanık"}        # anahtar ASCII, ekrandaki ad Türkçe
ADIMLAR = [8, 16, 32, 64, 128, 256]
ig_harita = {}
for ad, taban in (("siyah", taban_siyah), ("bulanik", taban_bulanik)):
    for m in ADIMLAR:
        atif, toplam, fark_ = ig(x_f, taban, TOP, m)
        hata = abs(toplam - fark_) / abs(fark_)
        tamlik[ad].append(hata)
        print(f"IG taban={ETIKET[ad]:7s} m={m:3d}: toplam atıf {toplam:8.4f}, f(x)-f(x') {fark_:8.4f}, göreli hata {hata:.4f}")
    ig_harita[ad] = atif.sum(0).abs().cpu().numpy()
for ad in tamlik:
    print(f"tamlık, taban={ETIKET[ad]}, m=256: göreli hata {tamlik[ad][-1]:.4f} (eşik 0.05) -> "
          f"{'geçti' if tamlik[ad][-1] < 0.05 else 'KALDI'}")
print(f"IG siyah ve bulanık tabanın haritaları arası Spearman: {spearman(ig_harita['siyah'], ig_harita['bulanik']):.3f}")

xg = x_f.clone().requires_grad_(True)
gc_f, *_ = gradcam_sifirdan(r50, r50.m.layer4, xg, TOP)
gc_f = buyut(gc_f).cpu().numpy()
fig, ax = plt.subplots(1, 6, figsize=(18, 3.4))
img_f = x_f[0].permute(1, 2, 0).cpu().numpy()
ax[0].imshow(img_f); ax[0].set_title("girdi (messi5.jpg)")
for a, (bas, h) in zip(ax[1:], (("girdi gradyanı", sal.cpu().numpy()), ("SmoothGrad n=50", sg.cpu().numpy()),
                                ("IG, siyah taban", ig_harita["siyah"]), ("IG, bulanık taban", ig_harita["bulanik"]))):
    a.imshow(np.clip(h / np.percentile(h, 99), 0, 1), cmap="gray"); a.set_title(bas)
ax[5].imshow(img_f); ax[5].imshow(olcekle(gc_f), cmap="jet", alpha=0.5); ax[5].set_title("Grad-CAM (layer4)")
for a in ax:
    a.axis("off")
plt.tight_layout(); plt.savefig(CIKTI / "0010_saliency_ig.png", dpi=110); plt.close()

plt.figure(figsize=(5.5, 3.8))
for ad, renk in (("siyah", "C0"), ("bulanik", "C1")):
    plt.loglog(ADIMLAR, tamlik[ad], "o-", color=renk, label=f"taban: {ETIKET[ad]}")
plt.axhline(0.05, color="gray", ls="--", label="eşik 0,05")
plt.xlabel("adım sayısı m"); plt.ylabel("|Σ atıf − (f(x) − f(x'))| / |f(x) − f(x')|")
plt.title("Bütünleşik gradyanlar: tamlık hatası"); plt.legend(); plt.grid(alpha=0.3, which="both")
plt.tight_layout(); plt.savefig(CIKTI / "0010_ig_tamlik.png", dpi=110); plt.close()


# ================================================================ 4. ViT dikkat yayılımı
print("\n=== 4. ViT-S/16: dikkat haritası ve dikkat yayılımı ===")
vit_ic = timm.create_model("vit_small_patch16_224", pretrained=True)
vit = Normalize(vit_ic, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)).eval().to(CIHAZ)
x_v = goruntuler["fruits.jpg"]
with torch.no_grad():
    y_birlesik = vit(x_v)
for blk in vit_ic.blocks:
    blk.attn.fused_attn = False                           # softmax(QK^T/sqrt(d)) açıkça hesaplansın
dikkatler = []
kancalar = [blk.attn.attn_drop.register_forward_hook(lambda m, i, o: dikkatler.append(o.detach()))
            for blk in vit_ic.blocks]
with torch.no_grad():
    y_acik = vit(x_v)
for k in kancalar:
    k.remove()
print(f"birleşik ve açık dikkat logit farkı: {(y_birlesik - y_acik).abs().max().item():.2e} (eşik 1e-3)")
p = y_acik.softmax(1)[0]
print("ViT top-3:", ", ".join(f"{SINIF[i]} {v:.3f}" for v, i in zip(p.topk(3).values.tolist(), p.topk(3).indices.tolist())))
print(f"katman sayısı {len(dikkatler)}, dikkat şekli {tuple(dikkatler[0].shape)} (batch, baş, belirteç, belirteç)")


def yayilim(dikkatler, kalan=0.5):
    """Abnar ve Zuidema dikkat yayılımı: baş ortalaması, artık için kalan*I, satır normalize, çarpım."""
    n = dikkatler[0].shape[-1]
    I = torch.eye(n, device=dikkatler[0].device)
    R_ = I.clone()
    for A_l in dikkatler:
        At = (1 - kalan) * A_l[0].mean(0) + kalan * I
        At = At / At.sum(-1, keepdim=True)
        R_ = At @ R_                                      # R_l = Ã_l R_{l-1}
    return R_


R_v = yayilim(dikkatler)
print(f"yayılım satır toplamı en büyük sapma: {(R_v.sum(-1) - 1).abs().max().item():.2e}")
print(f"CLS satırında CLS'nin kendi payı {R_v[0, 0].item():.3f}, yamaların toplam payı {R_v[0, 1:].sum().item():.3f}")
yay = R_v[0, 1:].reshape(14, 14)
son = dikkatler[-1][0].mean(0)[0, 1:].reshape(14, 14)
ilk = dikkatler[0][0].mean(0)[0, 1:].reshape(14, 14)


def entropi(h):
    q = h.flatten() / h.sum()
    return float(-(q * q.clamp_min(1e-12).log()).sum())


print(f"yama dağılımının entropisi (en büyük ln 196 = {np.log(196):.3f}): ilk katman {entropi(ilk):.3f}, "
      f"son katman {entropi(son):.3f}, yayılım {entropi(yay):.3f}")


def vit_donustur(t):
    """pytorch-grad-cam için: (B, 197, C) belirteçleri (B, C, 14, 14) haritaya çevir, CLS'yi at."""
    return t[:, 1:, :].reshape(t.shape[0], 14, 14, t.shape[2]).permute(0, 3, 1, 2)


vit_gc = {}
with GradCAM(model=vit, target_layers=[vit_ic.blocks[-1].norm1], reshape_transform=vit_donustur) as gcam:
    for ad, c in (("limon", LIMON), ("portakal", PORTAKAL)):
        vit_gc[ad] = gcam(input_tensor=x_v.clone().requires_grad_(True), targets=[ClassifierOutputTarget(c)])[0]
yay224 = buyut(yay).cpu().numpy()
for ad, H in (("yayılım (sınıftan bağımsız)", yay224), ("ViT Grad-CAM limon", vit_gc["limon"]),
              ("ViT Grad-CAM portakal", vit_gc["portakal"])):
    print(f"{ad:28s}: sağ alt çeyrek payı {H[112:, 112:].sum() / H.sum():.3f}")
print(f"limon ve portakal ViT Grad-CAM Spearman: {spearman(vit_gc['limon'], vit_gc['portakal']):.3f}; "
      f"yayılım iki sınıf için aynı harita (Spearman 1)")

fig, ax = plt.subplots(1, 5, figsize=(15, 3.4))
img_v = x_v[0].permute(1, 2, 0).cpu().numpy()
ax[0].imshow(img_v); ax[0].set_title("girdi")
ax[1].imshow(son.cpu().numpy(), cmap="viridis"); ax[1].set_title("son katman CLS dikkati")
ax[2].imshow(yay.cpu().numpy(), cmap="viridis"); ax[2].set_title("dikkat yayılımı")
for a, ad in zip(ax[3:], ("limon", "portakal")):
    a.imshow(img_v); a.imshow(vit_gc[ad], cmap="jet", alpha=0.5); a.set_title(f"ViT Grad-CAM, {ad}")
for a in ax:
    a.axis("off")
plt.tight_layout(); plt.savefig(CIKTI / "0010_vit_yayilim.png", dpi=110); plt.close()
del vit, vit_ic, dikkatler
torch.cuda.empty_cache()


# ================================================================ 5. silme ve ekleme
print("\n=== 5. Silme ve ekleme eğrileri (ResNet-50, 3 görüntü, 50 adım, 8x8 bloklar) ===")
N_ADIM = 50


@torch.no_grad()
def egri(x, harita, c, baslangic, hedef, blok=8):
    """Haritada en yüksek bloktan başlayarak baslangic'tan hedef'e blok blok taşı.

    Harita blok x blok ortalamayla küçültülür; sıra bloklar üzerindedir (blok=1: piksel).
    Silme: baslangic = x, hedef = siyah. Ekleme: baslangic = bulanık, hedef = x.
    Dönüş: N_ADIM + 1 noktada hedef sınıf olasılığı."""
    b = 224 // blok
    kaba = harita.reshape(b, blok, b, blok).mean(axis=(1, 3))
    sira = torch.from_numpy(np.argsort(-kaba.ravel(), kind="stable").copy()).to(x.device)
    n = sira.numel()
    olas = []
    for parca in np.array_split(np.arange(N_ADIM + 1), 3):
        maskeler = torch.zeros(len(parca), n, device=x.device)
        for j, t in enumerate(parca):
            maskeler[j, sira[: int(round(t / N_ADIM * n))]] = 1
        M = F.interpolate(maskeler.view(-1, 1, b, b), scale_factor=blok, mode="nearest")
        xb = baslangic * (1 - M) + hedef * M
        olas.append(r50(xb).softmax(1)[:, c])
    return torch.cat(olas).cpu().numpy()


def yontem_haritalari(x, c):
    xg = x.clone().requires_grad_(True)
    h, *_ = gradcam_sifirdan(r50, r50.m.layer4, xg, c)
    atif, _, _ = ig(x, torch.zeros_like(x), c, 64)
    return {"Grad-CAM": buyut(h).cpu().numpy(),
            "girdi gradyanı": saliency(x, c).cpu().numpy(),
            "IG (siyah, m=64)": atif.sum(0).abs().cpu().numpy()}


kesir = np.linspace(0, 1, N_ADIM + 1)
auc = {}
egriler_ornek = {}
for ad in ("fruits.jpg", "messi5.jpg", "baboon.jpg"):
    xg = goruntuler[ad]
    with torch.no_grad():
        c = int(r50(xg).argmax())
    bul = torchvision.transforms.functional.gaussian_blur(xg, kernel_size=51, sigma=20.0)
    H = yontem_haritalari(xg, c)
    rng = np.random.default_rng(0)
    for t in range(3):
        H[f"rastgele{t}"] = rng.random((224, 224))
    for yon, h in H.items():
        sil = egri(xg, h, c, xg, torch.zeros_like(xg))      # siyaha silme
        silb = egri(xg, h, c, xg, bul)                       # bulanığa silme
        ekl = egri(xg, h, c, bul, xg)                        # bulanıktan ekleme
        anahtar = "rastgele" if yon.startswith("rastgele") else yon
        auc.setdefault(anahtar, {"sil": [], "silb": [], "ekl": []})
        auc[anahtar]["sil"].append(np.trapezoid(sil, kesir))
        auc[anahtar]["silb"].append(np.trapezoid(silb, kesir))
        auc[anahtar]["ekl"].append(np.trapezoid(ekl, kesir))
        if yon in ("Grad-CAM", "rastgele0"):                 # piksel düzeyinde: karşılaştırma için
            k = f"{anahtar} (piksel)"
            auc.setdefault(k, {"sil": [], "silb": [], "ekl": []})
            auc[k]["sil"].append(np.trapezoid(egri(xg, h, c, xg, torch.zeros_like(xg), blok=1), kesir))
            auc[k]["silb"].append(np.trapezoid(egri(xg, h, c, xg, bul, blok=1), kesir))
            auc[k]["ekl"].append(np.trapezoid(egri(xg, h, c, bul, xg, blok=1), kesir))
        if ad == "messi5.jpg" and yon in ("Grad-CAM", "girdi gradyanı", "IG (siyah, m=64)", "rastgele0"):
            egriler_ornek[anahtar] = (sil, silb, ekl)
    print(f"{ad}: sınıf {SINIF[c]} ({c})")
print("AUC, 3 görüntünün ortalaması. Silmede düşük, eklemede yüksek iyi.")
print(f"{'yöntem':20s} {'siyaha silme':>13s} {'bulanığa silme':>15s} {'ekleme':>8s}")
for yon, d in auc.items():
    print(f"{yon:20s} {np.mean(d['sil']):13.3f} {np.mean(d['silb']):15.3f} {np.mean(d['ekl']):8.3f}")
print("görüntü başına siyaha silme AUC (fruits, messi5, baboon):")
for yon in ("Grad-CAM", "rastgele"):
    print(f"  {yon:10s}", np.round(auc[yon]["sil"], 3))
for olcu, ad, kucuk in (("sil", "siyaha silme", True), ("silb", "bulanığa silme", True), ("ekl", "ekleme", False)):
    g_, r_ = np.mean(auc["Grad-CAM"][olcu]), np.mean(auc["rastgele"][olcu])
    gecti = g_ < r_ if kucuk else g_ > r_
    print(f"Grad-CAM {ad} AUC {'<' if kucuk else '>'} rastgele: {g_:.3f} vs {r_:.3f} -> {'geçti' if gecti else 'KALDI'}")

fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
for yon, (sil, silb, ekl) in egriler_ornek.items():
    ax[0].plot(kesir, sil, label=yon); ax[1].plot(kesir, silb, label=yon); ax[2].plot(kesir, ekl, label=yon)
ax[0].set_title("silme: siyaha (8x8 blok)"); ax[1].set_title("silme: bulanığa (8x8 blok)")
ax[2].set_title("ekleme: bulanıktan (8x8 blok)")
for a in ax:
    a.set_xlabel("taşınan blok oranı"); a.set_ylabel("p(futbol topu)"); a.grid(alpha=0.3)
ax[0].legend()
plt.tight_layout(); plt.savefig(CIKTI / "0010_silme_ekleme.png", dpi=110); plt.close()


# ================================================================ 6. akıl sağlığı denetimi
print("\n=== 6. Akıl sağlığı denetimi: ağırlıkları üstten alta rastgeleleştirme (fruits.jpg, limon) ===")
x_s = goruntuler["fruits.jpg"]


def sobel(x):
    """Modelden bağımsız kenar haritası: kontrol yöntemi."""
    g = x[0].mean(0).cpu().numpy()
    return np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))


def hepsi(c):
    xg = x_s.clone().requires_grad_(True)
    h, *_ = gradcam_sifirdan(r50, r50.m.layer4, xg, c)
    gr = girdi_gradyani(r50, x_s, c)[0]
    return {"Grad-CAM": buyut(h).cpu().numpy(),
            "girdi gradyanı": gr.abs().amax(0).cpu().numpy(),
            "gradyan x girdi": (gr * x_s[0]).sum(0).abs().cpu().numpy(),
            "Sobel (kontrol)": sobel(x_s)}


ozgun = hepsi(LIMON)
asamalar = [("fc", [r50.m.fc]), ("layer4", [r50.m.layer4]), ("layer3", [r50.m.layer3]),
            ("layer2", [r50.m.layer2]), ("layer1", [r50.m.layer1]), ("kök", [r50.m.conv1])]
torch.manual_seed(123)
sonuc = {k: [] for k in ozgun}
rastgele_haritalar = []
for ad, moduller in asamalar:
    for mod in moduller:
        for alt in mod.modules():
            if isinstance(alt, (nn.Conv2d, nn.Linear)):
                alt.reset_parameters()                    # Kaiming tekdüze yeniden ilklendirme
    H = hepsi(LIMON)
    rastgele_haritalar.append((ad, H["Grad-CAM"], H["girdi gradyanı"]))
    for k in H:
        sonuc[k].append(spearman(ozgun[k], H[k]))
print("Spearman(özgün harita, rastgeleleştirilmiş harita); sütun: o katmana kadar (üstten) rastgele")
print(f"{'yöntem':18s}" + "".join(f"{ad:>9s}" for ad, _ in asamalar))
for k, v in sonuc.items():
    print(f"{k:18s}" + "".join(f"{r:9.3f}" for r in v))
son_gc = sonuc["Grad-CAM"][-1]
print(f"Grad-CAM, bütün ağ rastgele: |rho| = {abs(son_gc):.3f} (eşik 0.5) -> "
      f"{'geçti' if abs(son_gc) < 0.5 else 'KALDI'}; Sobel rho = {sonuc['Sobel (kontrol)'][-1]:.3f} -> "
      f"modele bakmayan yöntem testi geçemez")

fig, ax = plt.subplots(2, 7, figsize=(17, 5.2))
ax[0, 0].imshow(olcekle(ozgun["Grad-CAM"]), cmap="jet"); ax[0, 0].set_title("özgün")
ax[1, 0].imshow(np.clip(ozgun["girdi gradyanı"] / np.percentile(ozgun["girdi gradyanı"], 99), 0, 1), cmap="gray")
for j, (ad, hg, hs) in enumerate(rastgele_haritalar):
    ax[0, j + 1].imshow(olcekle(hg), cmap="jet"); ax[0, j + 1].set_title(f"…{ad} rastgele")
    ax[1, j + 1].imshow(np.clip(hs / np.percentile(hs, 99), 0, 1), cmap="gray")
ax[0, 0].set_ylabel("Grad-CAM"); ax[1, 0].set_ylabel("girdi gradyanı")
for a in ax.ravel():
    a.set_xticks([]); a.set_yticks([])
plt.tight_layout(); plt.savefig(CIKTI / "0010_akil_sagligi.png", dpi=110); plt.close()
del r50
torch.cuda.empty_cache()


# ================================================================ 7. zaman damgası kestirmesi
print("\n=== 7. Güvenlik kamerası örneği: zaman damgasına bakan model (CIFAR-10 otomobil/kamyon) ===")
# GPU'da eğitim varsayılan olarak belirlenimci değildir (cuDNN algoritma seçimi ve atomik toplamalar).
# Bu iki ayar, aynı tohumla koşudan koşuya aynı sayıları verir.
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
ds_e = torchvision.datasets.CIFAR10(root=str(KOK / "asama-5/veri"), train=True, download=False)
ds_t = torchvision.datasets.CIFAR10(root=str(KOK / "asama-5/veri"), train=False, download=False)


def alt_kume(ds):
    y_ = np.array(ds.targets)
    sec = np.isin(y_, [1, 9])
    return ds.data[sec].copy(), (y_[sec] == 9).astype(np.int64)   # 0 otomobil, 1 kamyon


def damga(goruntu):
    """Sol üst köşeye beyaz '12:04' zaman damgası yaz (32x32 görüntüde birkaç piksel)."""
    g = goruntu.copy()
    cv2.putText(g, "12:04", (0, 7), cv2.FONT_HERSHEY_PLAIN, 0.55, (255, 255, 255), 1, cv2.LINE_8)
    return g


Xe, ye = alt_kume(ds_e)
Xt, yt = alt_kume(ds_t)
fark_maske = (damga(np.zeros((32, 32, 3), np.uint8)).max(2) > 0)
rr, cc = np.where(fark_maske)
KUTU = (slice(0, rr.max() + 2), slice(0, cc.max() + 2))
kutu_alan = (rr.max() + 2) * (cc.max() + 2) / 1024
print(f"damga pikselleri: satır {rr.min()}-{rr.max()}, sütun {cc.min()}-{cc.max()}; "
      f"değerlendirme kutusu alanın {kutu_alan:.3f}'ü")

rng = np.random.default_rng(0)
Xe_sizinti = Xe.copy()
damgali = (ye == 1) & (rng.random(len(ye)) < 0.9)          # kamyonların %90'ı damgalı kameradan
Xe_sizinti[damgali] = np.stack([damga(g) for g in Xe[damgali]])
print(f"eğitim: {len(ye)} görüntü, damgalı kamyon {damgali.sum()}, damgalı otomobil 0")


def tensor(X):
    return torch.from_numpy(X).permute(0, 3, 1, 2).float().div(255)


class KucukCNN(nn.Module):
    """Evrişimler + küresel ortalama havuzlama + doğrusal katman: CAM'in istediği yapı."""

    def __init__(self):
        super().__init__()
        def blok(a, b):
            return nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU())
        self.oz = nn.Sequential(blok(3, 32), blok(32, 32), nn.MaxPool2d(2),
                                blok(32, 64), blok(64, 64), nn.MaxPool2d(2), blok(64, 128))
        self.fc = nn.Linear(128, 2)

    def forward(self, x):
        return self.fc(self.oz((x - 0.5) / 0.25).mean(dim=(2, 3)))


def egit(X, y_, tohum=0, epoch=8):
    torch.manual_seed(tohum)
    model = KucukCNN().to(CIHAZ)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    Xg, yg = tensor(X).to(CIHAZ), torch.from_numpy(y_).to(CIHAZ)
    g = torch.Generator(device="cpu").manual_seed(tohum)
    for _ in range(epoch):
        model.train()
        for idx in torch.randperm(len(yg), generator=g).split(128):
            idx = idx.to(CIHAZ)
            kayip = F.cross_entropy(model(Xg[idx]), yg[idx])
            opt.zero_grad(); kayip.backward(); opt.step()
    return model.eval()


@torch.no_grad()
def dogruluk(model, X, y_):
    tahmin = torch.cat([model(b.to(CIHAZ)).argmax(1).cpu() for b in tensor(X).split(500)])
    return (tahmin.numpy() == y_).mean()


temiz_model = egit(Xe, ye)
sizinti_model = egit(Xe_sizinti, ye)
Xt_damga_kamyon = Xt.copy()
Xt_damga_kamyon[yt == 1] = np.stack([damga(g) for g in Xt[yt == 1]])
Xt_ters = Xt.copy()
Xt_ters[yt == 0] = np.stack([damga(g) for g in Xt[yt == 0]])
print(f"{'test kümesi':40s} {'temiz model':>12s} {'sızıntılı model':>16s}")
for ad, X in (("damga yok", Xt), ("eğitimdeki gibi: bütün kamyonlar damgalı", Xt_damga_kamyon),
              ("ters: bütün otomobiller damgalı", Xt_ters)):
    print(f"{ad:40s} {dogruluk(temiz_model, X, yt):12.3f} {dogruluk(sizinti_model, X, yt):16.3f}")


def gradcam_kucuk(model, X, c=1):
    """Kamyon sınıfı için Grad-CAM, son evrişim (8x8) -> 32x32. Batch hâlinde."""
    kayit = {}

    def kanca(modul, girdi, cikti):
        kayit["A"] = cikti
        cikti.retain_grad()                               # yaprak olmayan tensörün .grad'ı tutulsun

    h = model.oz.register_forward_hook(kanca)
    x = tensor(X).to(CIHAZ)
    y_ = model(x)[:, c].sum()
    y_.backward()
    h.remove()
    A_, dA_ = kayit["A"].detach(), kayit["A"].grad
    alfa_ = dA_.mean(dim=(2, 3), keepdim=True)           # (1/Z) sum_ij, her örnek ayrı
    harita = F.relu((alfa_ * A_).sum(1, keepdim=True))
    return F.interpolate(harita, size=(32, 32), mode="bilinear", align_corners=False)[:, 0].cpu().numpy()


ornek = Xt_damga_kamyon[yt == 1][:200]
paylar = {}
for ad, model in (("temiz model", temiz_model), ("sızıntılı model", sizinti_model)):
    H = gradcam_kucuk(model, ornek)
    pay = H[:, KUTU[0], KUTU[1]].sum((1, 2)) / np.maximum(H.sum((1, 2)), 1e-12)
    print(f"{ad:16s}: Grad-CAM kütlesinin damga kutusundaki payı ortalama {pay.mean():.3f} "
          f"(kutunun alan payı {kutu_alan:.3f}); kutuda yoğunlaşma {pay.mean() / kutu_alan:.1f} kat")
    paylar[ad] = pay.mean()
oran = paylar["sızıntılı model"] / paylar["temiz model"]
print(f"sızıntı tespiti: sızıntılı modelin kutu payı temiz modelinkinin {oran:.1f} katı (eşik 2) -> "
      f"{'evet, model damgaya bakıyor' if oran > 2 else 'hayır'}")

fig, ax = plt.subplots(3, 6, figsize=(12, 6.4))
H_t = gradcam_kucuk(temiz_model, ornek[:6])
H_s = gradcam_kucuk(sizinti_model, ornek[:6])
for j in range(6):
    ax[0, j].imshow(ornek[j], interpolation="nearest")
    ax[1, j].imshow(ornek[j], interpolation="nearest"); ax[1, j].imshow(olcekle(H_t[j]), cmap="jet", alpha=0.5)
    ax[2, j].imshow(ornek[j], interpolation="nearest"); ax[2, j].imshow(olcekle(H_s[j]), cmap="jet", alpha=0.5)
ax[0, 0].set_ylabel("damgalı kamyon"); ax[1, 0].set_ylabel("temiz model"); ax[2, 0].set_ylabel("sızıntılı model")
for a in ax.ravel():
    a.set_xticks([]); a.set_yticks([])
plt.tight_layout(); plt.savefig(CIKTI / "0010_zaman_damgasi.png", dpi=110); plt.close()

if CIHAZ == "cuda":
    print(f"\ntepe GPU belleği {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
print(f"toplam süre {time.time() - t_bas:.0f} s")
```

Çıktı (bu makinede, olduğu gibi; uyarı satırları çıkarıldı):

```
torch 2.15.0+cu132, torchvision 0.29.2+cu132, timm 1.0.31, grad-cam 1.5.7, cihaz cuda

=== 1. Elle örnekler ===
y^c = 1.0
dy/dA^1 = [0.5 0.5 0.5 0.5]  dy/dA^2 = [-0.25 -0.25 -0.25 -0.25]
alfa = [ 0.5  -0.25]  Z * alfa = [ 2. -1.]  w = [ 2. -1.]
ReLU öncesi harita = [ 0.5  -0.75  0.75  0.5 ]  Grad-CAM = [0.5  0.   0.75 0.5 ]
CAM = [ 2. -3.  3.  2.]  CAM / (Z * ReLU öncesi) = [1. 1. 1. 1.]
çift doğrusal baş: y = 2.0  alfa = [1. 1.]  Grad-CAM = [1. 3. 3. 1.]
doygunluk: f(x) = 1.0  f(0) = 0.0  gradyan = [0. 0.]  gradyan*girdi = [0. 0.]
IG m=4 kural=sag: yol kesri κ = [0.25 0.5  0.75 1.  ] -> IG = [0.375 0.125], toplam = 0.5000
IG m=4 kural=orta: yol kesri κ = [0.125 0.375 0.625 0.875] -> IG = [0.75 0.25], toplam = 1.0000
IG m=1000 orta: [0.75 0.25]  toplam = 1.0  f(x)-f(0) = 1.0
Ã1 =
 [[0.6  0.3  0.1 ]
 [0.25 0.75 0.  ]
 [0.   0.25 0.75]] 
Ã2 =
 [[0.7  0.1  0.2 ]
 [0.   1.   0.  ]
 [0.25 0.   0.75]] 
R = Ã2 Ã1 =
 [[0.445  0.335  0.22  ]
 [0.25   0.75   0.    ]
 [0.15   0.2625 0.5875]]
satır toplamları: [1. 1. 1.]  CLS satırı (yamalar 1, 2): [0.335 0.22 ]  ham son katman: [0.2 0.4]
silme AUC: iyi harita 0.2275  rastgele sıra 0.54

=== 2. Grad-CAM sıfırdan (ResNet-50, IMAGENET1K_V1) ===
fruits.jpg  lemon (951) 0.898, orange (950) 0.102, banana (954) 0.000
messi5.jpg  soccer ball (805) 0.992, rugby ball (768) 0.007, football helmet (560) 0.000
baboon.jpg  baboon (372) 0.551, guenon (370) 0.408, macaque (373) 0.020
layer4 çıkışı A: (2048, 7, 7), Z = 49
CAM özel durumu: max |Z * alfa - w_fc| = 4.47e-08 (eşik 1e-5)
CAM haritası = 49 * ReLU öncesi Grad-CAM: max fark = 7.63e-06
GAP(CAM) + b = 21.6324, y^c = 21.6324
tek ölçekleme: büyütülmüş haritanın en büyüğü 0.99783, kütüphaneyle max fark 2.17e-03
pytorch-grad-cam ile max fark (224x224, [0,1] ölçek): 1.25e-06 (eşik 1e-4) -> geçti
limon    : haritanın sağ alt çeyrekteki payı 0.409; ağırlık merkezi (satır, sütun) = (137, 125)
portakal : haritanın sağ alt çeyrekteki payı 0.329; ağırlık merkezi (satır, sütun) = (128, 112)
layer2: A şekli (512, 28, 28), piksel başına harita hücresi 8x8, sağ alt çeyrek payı 0.666, sıfırdan büyük hücre oranı 0.20
layer3: A şekli (1024, 14, 14), piksel başına harita hücresi 16x16, sağ alt çeyrek payı 0.437, sıfırdan büyük hücre oranı 0.83
layer4: A şekli (2048, 7, 7), piksel başına harita hücresi 32x32, sağ alt çeyrek payı 0.409, sıfırdan büyük hücre oranı 1.00

=== 3. Girdi gradyanı, SmoothGrad, bütünleşik gradyanlar (messi5.jpg, sınıf 805) ===
küçük gürültüye kararlılık (Spearman): girdi gradyanı 0.450, SmoothGrad (n=50) 0.806
taban çizgisi skorları y^c(x') : siyah -0.372  bulanık 3.176  görüntü 19.878
IG taban=siyah   m=  8: toplam atıf  20.5811, f(x)-f(x')  20.2501, göreli hata 0.0163
IG taban=siyah   m= 16: toplam atıf  22.3432, f(x)-f(x')  20.2501, göreli hata 0.1034
IG taban=siyah   m= 32: toplam atıf  19.1742, f(x)-f(x')  20.2501, göreli hata 0.0531
IG taban=siyah   m= 64: toplam atıf  20.8735, f(x)-f(x')  20.2501, göreli hata 0.0308
IG taban=siyah   m=128: toplam atıf  20.3811, f(x)-f(x')  20.2501, göreli hata 0.0065
IG taban=siyah   m=256: toplam atıf  20.1847, f(x)-f(x')  20.2501, göreli hata 0.0032
IG taban=bulanık m=  8: toplam atıf  18.7353, f(x)-f(x')  16.7020, göreli hata 0.1217
IG taban=bulanık m= 16: toplam atıf  15.1902, f(x)-f(x')  16.7020, göreli hata 0.0905
IG taban=bulanık m= 32: toplam atıf  16.0889, f(x)-f(x')  16.7020, göreli hata 0.0367
IG taban=bulanık m= 64: toplam atıf  16.0528, f(x)-f(x')  16.7020, göreli hata 0.0389
IG taban=bulanık m=128: toplam atıf  17.5118, f(x)-f(x')  16.7020, göreli hata 0.0485
IG taban=bulanık m=256: toplam atıf  16.5765, f(x)-f(x')  16.7020, göreli hata 0.0075
tamlık, taban=siyah, m=256: göreli hata 0.0032 (eşik 0.05) -> geçti
tamlık, taban=bulanık, m=256: göreli hata 0.0075 (eşik 0.05) -> geçti
IG siyah ve bulanık tabanın haritaları arası Spearman: 0.267

=== 4. ViT-S/16: dikkat haritası ve dikkat yayılımı ===
birleşik ve açık dikkat logit farkı: 7.63e-06 (eşik 1e-3)
ViT top-3: orange 0.765, lemon 0.163, banana 0.043
katman sayısı 12, dikkat şekli (1, 6, 197, 197) (batch, baş, belirteç, belirteç)
yayılım satır toplamı en büyük sapma: 3.58e-07
CLS satırında CLS'nin kendi payı 0.253, yamaların toplam payı 0.747
yama dağılımının entropisi (en büyük ln 196 = 5.278): ilk katman 5.116, son katman 4.453, yayılım 5.243
yayılım (sınıftan bağımsız) : sağ alt çeyrek payı 0.252
ViT Grad-CAM limon          : sağ alt çeyrek payı 0.479
ViT Grad-CAM portakal       : sağ alt çeyrek payı 0.238
limon ve portakal ViT Grad-CAM Spearman: 0.449; yayılım iki sınıf için aynı harita (Spearman 1)

=== 5. Silme ve ekleme eğrileri (ResNet-50, 3 görüntü, 50 adım, 8x8 bloklar) ===
fruits.jpg: sınıf lemon (951)
messi5.jpg: sınıf soccer ball (805)
baboon.jpg: sınıf baboon (372)
AUC, 3 görüntünün ortalaması. Silmede düşük, eklemede yüksek iyi.
yöntem                siyaha silme  bulanığa silme   ekleme
Grad-CAM                     0.082           0.121    0.646
Grad-CAM (piksel)            0.081           0.116    0.677
girdi gradyanı               0.059           0.179    0.462
IG (siyah, m=64)             0.056           0.135    0.490
rastgele                     0.047           0.175    0.187
rastgele (piksel)            0.021           0.348    0.329
görüntü başına siyaha silme AUC (fruits, messi5, baboon):
  Grad-CAM   [0.117 0.088 0.039]
  rastgele   [0.022 0.022 0.023 0.122 0.134 0.083 0.006 0.006 0.006]
Grad-CAM siyaha silme AUC < rastgele: 0.082 vs 0.047 -> KALDI
Grad-CAM bulanığa silme AUC < rastgele: 0.121 vs 0.175 -> geçti
Grad-CAM ekleme AUC > rastgele: 0.646 vs 0.187 -> geçti

=== 6. Akıl sağlığı denetimi: ağırlıkları üstten alta rastgeleleştirme (fruits.jpg, limon) ===
Spearman(özgün harita, rastgeleleştirilmiş harita); sütun: o katmana kadar (üstten) rastgele
yöntem                   fc   layer4   layer3   layer2   layer1      kök
Grad-CAM              0.002    0.040    0.251    0.146      nan   -0.291
girdi gradyanı        0.450    0.314    0.244    0.237    0.020   -0.018
gradyan x girdi       0.539    0.449    0.412    0.413    0.308    0.277
Sobel (kontrol)       1.000    1.000    1.000    1.000    1.000    1.000
Grad-CAM, bütün ağ rastgele: |rho| = 0.291 (eşik 0.5) -> geçti; Sobel rho = 1.000 -> modele bakmayan yöntem testi geçemez

=== 7. Güvenlik kamerası örneği: zaman damgasına bakan model (CIFAR-10 otomobil/kamyon) ===
damga pikselleri: satır 0-7, sütun 0-22; değerlendirme kutusu alanın 0.211'ü
eğitim: 10000 görüntü, damgalı kamyon 4515, damgalı otomobil 0
test kümesi                               temiz model  sızıntılı model
damga yok                                       0.920            0.704
eğitimdeki gibi: bütün kamyonlar damgalı        0.880            0.988
ters: bütün otomobiller damgalı                 0.926            0.283
temiz model     : Grad-CAM kütlesinin damga kutusundaki payı ortalama 0.218 (kutunun alan payı 0.211); kutuda yoğunlaşma 1.0 kat
sızıntılı model : Grad-CAM kütlesinin damga kutusundaki payı ortalama 0.540 (kutunun alan payı 0.211); kutuda yoğunlaşma 2.6 kat
sızıntı tespiti: sızıntılı modelin kutu payı temiz modelinkinin 2.5 katı (eşik 2) -> evet, model damgaya bakıyor

tepe GPU belleği 2.27 GiB
toplam süre 36 s
```

**Çıktıyı oku.**

- **1. bölüm:** Elle örneğin bütün sayıları çıkar: *Zα* = (2, −1) = *w*; ReLU öncesi harita (0,5; −0,75; 0,75; 0,5); CAM bunun tam 4 katı (oran dizisi 1, 1, 1, 1). Çift doğrusal başta *α* = (1, 1). Doygunlukta gradyan (0, 0); IG sağ uç kuralıyla (0,375; 0,125), orta nokta kuralıyla (0,75; 0,25). Yayılım matrisi ve silme AUC'ları (0,2275 ve 0,54) elle hesapla aynı.
- **2. bölüm:** `max |Zα − w_fc| = 4,5×10^(−8)` (eşik 10⁻⁵): Bölüm 6'daki ispat ResNet-50'de float32 duyarlığında tutar. CAM ile 49×(ReLU öncesi Grad-CAM) farkı 7,6×10⁻⁶; bu, 2048 terimli float32 toplamın yuvarlama düzeyidir. CAM'in ortalaması artı sapma, logite (21,6324) eşittir. `pytorch-grad-cam` ile fark 1,25×10⁻⁶ (eşik 10⁻⁴); tek ölçeklemeyle fark 2,2×10⁻³ olurdu, çünkü büyütülmüş haritanın en büyüğü 0,99783'tür. Limon haritası sağ alt çeyreğe (limonun yeri) 0,409 pay verir, portakal haritası 0,329; ağırlık merkezi portakalda 13 sütun sola kayar. Fark sınırlıdır: ağ limona 0,898 olasılık verir ve iki sınıfın öznitelikleri (narenciye dokusu) ortaktır. `layer2`'de harita 28×28'dir ve hücrelerin yalnız %20'si pozitiftir; harita limonda yoğunlaşır ama lekelidir. `layer4`'te bütün hücreler pozitiftir; harita kaba ve yaygındır.
- **3. bölüm:** Girdiye *σ* = 0,01 gürültü eklemek girdi gradyanı haritasının sıra korelasyonunu 0,45'e düşürür; SmoothGrad'de 0,81 kalır. Siyah taban çizgisinin skoru −0,37, bulanık tabanınki 3,18'dir; bulanık görüntü hâlâ biraz "futbol topu" bilgisi taşır. Tamlık hatası *m* ile düzensiz azalır: siyah tabanda *m* = 8'de %1,6, *m* = 16'da %10, *m* = 256'da %0,3. Bulanık tabanda *m* = 256'da %0,75. İki eşik de geçer. İki tabanın haritaları arası Spearman 0,27: farklı taban, farklı açıklama.
- **4. bölüm:** Birleşik çekirdek ile açık dikkat aynı logiti verir (7,6×10⁻⁶); kanca doğru matrisi okur. Yayılımın satır toplamı 1'den en çok 3,6×10⁻⁷ sapar (Bölüm 8'deki önerme). CLS satırının %25'i CLS'nin kendisinde kalır. Entropi: ilk katman 5,12, son katman 4,45, yayılım 5,24; üst sınır ln 196 = 5,28. Yayılım neredeyse tekdüzedir; son katmanın dikkati birkaç yamada toplanır. ViT bu görüntüde portakalı (0,765) limonun (0,163) önüne koyar; ResNet-50 tersini yapar. ViT Grad-CAM sınıfa göre değişir (sağ alt çeyrek payı limon 0,48, portakal 0,24); yayılımın payı 0,25'tir ve her sınıf için aynıdır.
- **5. bölüm:** Siyaha silmede rastgele sıra (0,047) Grad-CAM'i (0,082) yener; eşik *kaldı*. Görüntü başına bakınca: futbol topunda Grad-CAM 0,088, rastgele 0,083-0,134; limonda ve babunda rastgele siyah bloklar olasılığı hemen çökertir (babun 0,006). Bulanığa silmede Grad-CAM 0,121, rastgele 0,175: geçti. Eklemede Grad-CAM 0,646, rastgele 0,187: geçti. Piksel düzeyinde rastgele siyaha silme 0,021'e iner, bulanığa silme 0,348'e çıkar: aynı sıra, farklı bozma, zıt sonuç. Bölüm 9'daki uyarının sayısal kanıtı budur. Girdi gradyanı ve IG, eklemede Grad-CAM'in gerisinde kalır (0,462 ve 0,490): dağınık pikselleri eklemek bütünlüklü bir nesne oluşturmaz.
- **6. bölüm:** Yalnız `fc` rastgele olunca Grad-CAM'in korelasyonu 0,002'ye düşer: Grad-CAM son katmana tam bağlıdır (*α*, `w_fc`'den gelir). `layer1`'e kadar rastgele iken harita bütünüyle sıfırdır (ReLU hepsini keser); korelasyon tanımsızdır (`nan`). Girdi gradyanı 0,45'ten başlayıp ağın tamamı rastgele olunca 0'a iner. Gradyan × girdi en yavaş düşer (en sonda 0,28): girdiyle çarpım, haritaya görüntünün kendisini taşır. Sobel kontrolü her sütunda 1,000'dır.
- **7. bölüm:** Damgasız testte temiz model 0,920, sızıntılı model 0,704 doğruluk alır. Eğitimdeki dağılımda (bütün kamyonlar damgalı) sızıntılı model 0,988 ile temiz modeli (0,880) geçer: doğrulama kümesi aynı kaynaktan gelseydi sızıntılı model "daha iyi" görünürdü. Ters kümede (otomobiller damgalı) 0,283'e çöker: damgalı her şeye kamyon der. Grad-CAM kütlesinin kutudaki payı: temiz model 0,218 (alan payı 0,211 civarı, yani kutuya özel ilgi yok), sızıntılı model 0,540. Oran 2,5 (eşik 2): model damgaya bakıyor. Not: CIFAR görüntüsü 32×32'dir, son evrişim 8×8'dir; harita kaba olduğu için kutudaki pay 1'e yaklaşamaz.

![fruits.jpg üzerinde limon sınıfı için layer2, layer3 ve layer4 Grad-CAM haritaları ile portakal sınıfı için layer4 haritası](gorsel/k3-sek-04.png)

*Şekil 4. Hedef katman ve sınıf. `layer2` (28×28) limonun içinde lekeli ama ince bir harita verir. `layer4` (7×7) kaba ve yaygındır; en yüksek değer limondadır. Sağda aynı katmanda portakal sınıfı: kütle sola, portakal dilimine ve sol üstteki portakala yayılır; limon da yüksek değer almaya devam eder. Renk ölçeği her haritada ayrı ayrı [0, 1]'e çekilmiştir.*

![messi5.jpg için girdi gradyanı, SmoothGrad, iki taban çizgisiyle bütünleşik gradyanlar ve Grad-CAM haritaları](gorsel/k3-sek-05.png)

*Şekil 5. Futbol topu sınıfı için beş harita. Girdi gradyanı görüntünün her yerinde gürültülüdür. SmoothGrad topu ve oyuncunun gövdesini öne çıkarır. IG'nin iki tabanı farklı ayrıntılar gösterir; bulanık taban kenarları vurgular. Grad-CAM topu, bacağı ve çimi kapsayan alt bölgeyi gösterir: 32×32 piksellik hücreler küçük nesneyi kaba yerelleştirir. Sağ alttaki filigran yazısı topa yakındır; 7×7 Grad-CAM ikisini ayıramaz. Modelin filigrana bakıp bakmadığı bu çözünürlükte Grad-CAM'den okunamaz.*

![Bütünleşik gradyanların tamlık hatası, adım sayısına göre log-log ölçekte, siyah ve bulanık taban çizgisi](gorsel/k3-sek-06.png)

*Şekil 6. Tamlık hatası |Σᵢ IGᵢ − (*f*(*x*) − *f*(*x*′))|/|*f*(*x*) − *f*(*x*′)|. Hata *m* ile tekdüze azalmaz: siyah tabanda *m* = 8 şans eseri iyidir, *m* = 16 %10'dur. Bu, ReLU'lu ağda *g*′(*κ*)'nın sıçramasının sonucudur (Bölüm 3). Kesikli çizgi %5 eşiğidir.*

![ViT-S/16 için son katman CLS dikkati, dikkat yayılımı ve limon ile portakal sınıfları için ViT Grad-CAM](gorsel/k3-sek-07.png)

*Şekil 7. ViT-S/16, aynı görüntü. Son katmanın CLS dikkati (baş ortalaması) birkaç yamada toplanır; bunların bir kısmı nesneyle ilgisizdir. Dikkat yayılımı neredeyse tekdüzedir ve sınıfa bakmaz. ViT Grad-CAM sınıfa göre değişir: limon sınıfında sağ alttaki limon, portakal sınıfında ortadaki dilim ve sol üstteki portakal öne çıkar.*

![messi5.jpg için siyaha silme, bulanığa silme ve bulanıktan ekleme eğrileri; Grad-CAM, girdi gradyanı, IG ve rastgele sıra](gorsel/k3-sek-08.png)

*Şekil 8. Futbol topu görüntüsünde üç eğri, 8×8 blok. Siyaha silmede bütün sıralar benzer hızla düşer; rastgele siyah bloklar da görüntüyü bozar. Bulanığa silmede rastgele sıra olasılığı %18 bloğa kadar 0,9'un üstünde tutar; haritalar topu önce siler ve olasılık ilk %20 blokta 0,2'nin altına iner. Eklemede haritalar %20 blokla olasılığı 0,8'e çıkarır; rastgele sıra bunun için yaklaşık %75 blok ister.*

![Kademeli ağırlık rastgeleleştirmede Grad-CAM ve girdi gradyanı haritaları](gorsel/k3-sek-09.png)

*Şekil 9. Akıl sağlığı denetimi. Üst sıra Grad-CAM: yalnız `fc` rastgele olunca bile harita tamamen değişir; `layer1`'e kadar rastgele iken bütünüyle sıfırdır. Alt sıra girdi gradyanı: üst katmanlar rastgele iken bile özgün haritanın kaba deseni (görüntünün parlak bölgeleri) sürer; kök de rastgeleleşince evrişim ızgarasının deseni kalır.*

![Damgalı kamyon görüntüleri ve temiz model ile sızıntılı modelin Grad-CAM haritaları](gorsel/k3-sek-10.png)

*Şekil 10. Güvenlik kamerası örneği. Üst sıra: test kümesinden damgalı kamyonlar (ilk görüntüde beyaz damga açık gökyüzünde görünmez). Orta: temiz model aracın gövdesine bakar. Alt: sızıntılı modelin haritası görüntünün üst kısmına, "12:04" yazısının çevresine kayar; 8×8 harita kaba olduğu için kütle yazının sağına ve altına da taşar. 200 test görüntüsünde kutudaki kütle payı 0,218'den 0,540'a çıkar.*

### Sık yapılan hatalar

**Hata 1: Hedef olarak softmax olasılığını almak.** Belirti: harita hedef sınıfın yanında başka nesneleri de gösterir; güveni çok yüksek görüntüde harita neredeyse boştur. Neden: `∂p_c/∂A = p_c (∂y^c/∂A − Σ_(c′) p_(c′)∂y^(c′)/∂A)`; diğer sınıfların gradyanı karışır. `p_c → 1` iken parantezdeki fark sıfıra gider (diğer sınıfların ağırlığı sönünce `Σ_(c′) p_(c′)∂y^(c′)/∂A → ∂y^c/∂A`); gradyan doyar. Düzeltme: softmax öncesi skoru *y*ᶜ hedef al (Grad-CAM §3; `ClassifierOutputTarget` da logiti alır).

**Hata 2: Yanlış tensöre kanca takmak.** Belirti: CAM ile Grad-CAM uyuşmaz ya da harita negatif değerlerle dolar. Neden: torchvision darboğaz bloğunda son ReLU, artık toplamadan sonra ve yerinde (`inplace=True`) çalışır. `layer4[-1].conv3` ya da `bn3` çıkışı, havuzlamaya giren tensör değildir. Modül geri kancası (`register_full_backward_hook`) yerinde işlemlerle hata verir. Düzeltme: havuzlamaya giren tensörü veren modüle (burada `layer4`) ileri kanca tak, çıkış tensörüne `register_hook` ile gradyan kancası ekle. Doğrulama: GAP + doğrusal başta *Zα* = *w* olmalı (kod: 4,5×10⁻⁸).

**Hata 3: Modeli eğitim kipinde açıklamak.** Belirti: aynı görüntünün haritası çalıştırmadan çalıştırmaya değişir; batch'teki başka görüntülere bağlı olur. Neden: `train()` kipinde BatchNorm batch istatistiğini kullanır, dropout rastgele nöron kapatır. Düzeltme: `model.eval()`. Ağırlıkların gradyanı gerekmiyorsa `requires_grad_(False)`; ama o zaman girdiye `requires_grad=True` ver, yoksa ara tensörler gradyan taşımaz: `register_hook` hata verir (`cannot register a hook on a tensor that doesn't require gradient`). `pytorch-grad-cam` de bu durumda geri geçişte `RuntimeError` verir (`element 0 of tensors does not require grad`).

**Hata 4: Ölçeklenmiş haritaları mutlak değerle karşılaştırmak.** Belirti: "limon haritası portakalınkinden daha parlak, demek ki model limondan daha emin" yorumu. Neden: her harita kendi en küçüğü ve en büyüğüyle [0, 1]'e çekilir; mutlak ölçek silinir. Kütüphane ölçeklemeyi büyütmeden önce ve sonra iki kez yapar; tek ölçeklemeyle karşılaştırınca 2×10⁻³ fark çıkar (kod). Düzeltme: sınıflar ya da görüntüler arasında ölçeklemeden önceki değerleri ya da sıra tabanlı ölçüleri (Spearman, silme AUC'u) karşılaştır.

**Hata 5: Bütünleşik gradyanlarda az adım ve denetimsiz sonuç.** Belirti: atıfların toplamı skor farkından %10 sapar; harita adım sayısıyla değişir. Neden: ReLU'lu ağda *g*′(*κ*) sıçrar, Riemann hatası *O*(1/*m*) ve düzensizdir (kod: siyah tabanda *m* = 16'da %10, *m* = 8'de %1,6). Düzeltme: her zaman Σᵢ IGᵢ ile *f*(*x*) − *f*(*x*′)'i karşılaştır; %5'i aşıyorsa *m*'yi artır. Taban çizgisini de raporla: siyah tabanda siyah pikseller atıf alamaz.

**Hata 6: Sadakati yalnız siyaha silme eğrisiyle ölçmek.** Belirti: rastgele sıra, Grad-CAM'den "daha sadık" çıkar (kod: siyaha silmede rastgele 0,047, Grad-CAM 0,082; piksel düzeyinde rastgele 0,021). Neden: dağınık siyah pikseller ve siyah bloklar dağılım dışı bir desendir; ağ olasılığı sebepsiz düşürür (Bölüm 9). Düzeltme: bulanığa sil ve ekleme eğrisini de raporla (kod: bulanığa silmede Grad-CAM 0,121, rastgele 0,175; eklemede 0,646 ve 0,187); birden çok görüntünün ortalamasını al. Tek görüntüde, özellikle güveni düşük sınıfta, sonuç oynaktır (kod: babun 0,55 güvenle her bozmada çöker).

**Hata 7: ViT'de CLS belirtecini ızgaraya katmak.** Belirti: `reshape` hatası (197 eleman 14×14'e sığmaz) ya da bir yama kaymış harita. Neden: ilk belirteç CLS'dir, yama değildir. Düzeltme: `t[:, 1:, :]` ile CLS'yi at, sonra (*B*, 14, 14, *C*)'ye aç ve kanalı öne al. Kayıt belirteçli modellerde (ör. `reg4`) ilk 1 + 4 belirteci at.

**Hata 8: Akıl sağlığı denetimi yapmadan haritaya güvenmek.** Belirti: harita "güzel" ve nesnenin kenarlarını izliyor; ama model değişince harita değişmiyor. Neden: yöntem modeli değil girdiyi yansıtıyor (Sobel kontrolünde *ρ* = 1). Düzeltme: yeni bir yöntemi ya da kütüphaneyi kullanmadan önce bir kez kademeli rastgeleleştirme yap; en üst katman rastgeleleşince bile *ρ* belirgin düşmelidir.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Bir ağ son evrişim çıkışını (*K* = 2048, 7×7) küresel ortalama havuzlamayla doğrusal katmana verir. Sınıf *c* için *w*ₖᶜ = 0,98. Grad-CAM'in *α*ₖᶜ'si kaçtır?

a) 0,98

b) 0,02

c) 48,02

d) Gradyan konuma bağlıdır; hesaplamadan bilinemez

**Soru 2.** Siyah taban çizgisiyle bütünleşik gradyanlar hesaplandı. *y*ᶜ(*x*) = 19,9, *y*ᶜ(0) = −0,4. Doğru hesaplanmış atıfların toplamı kaç olmalıdır?

a) 19,9

b) 1 (atıflar normalize edilir)

c) 20,3

d) Bilinemez; atıflar yalnız sıralama verir

**Soru 3.** Görüntüde limon ve portakal var. ViT'de dikkat yayılımını önce limon, sonra portakal sınıfı için hesaplıyorsun. Ne olur?

a) İki harita farklıdır; her biri kendi meyvesini gösterir

b) Limon haritası, portakalınkinin tersidir

c) Yalnız tahmin edilen sınıf için hesaplanabilir

d) İki harita aynıdır; yayılım hiçbir sınıfa bakmaz

**Soru 4.** Bir harita yöntemi için kademeli rastgeleleştirme yaptın. Bütün katmanlar rastgele iken özgün haritayla Spearman korelasyonu 0,97. Sonuç nedir?

a) Harita büyük ölçüde girdiyi yansıtıyor; modelin öğrendiğini anlatmıyor

b) Yöntem çok kararlı; bu iyi bir özelliktir

c) Rastgele ağ da aynı sınıfı tahmin ediyordur

d) Spearman yanlış ölçüdür; Pearson kullanılmalı

**Soru 5.** ResNet-50, 224×224 girdi. Grad-CAM'i `layer4` yerine `layer3`'te hesaplarsan harita boyu ve bir hücrenin kapladığı alan ne olur?

a) 7×7; 32×32 piksel

b) 28×28; 8×8 piksel

c) 14×14; 16×16 piksel

d) 224×224; 1 piksel

### Kendin yap

1. **Elle Grad-CAM ve CAM.** `A^1 = [2 0; 1 1]`, `A^2 = [0 1; 2 1]`, *w*ᶜ = (1, −2), *b*ᶜ = 0,5. *y*ᶜ, *α*, ReLU öncesi harita, Grad-CAM ve CAM'i hesapla. CAM'in ortalaması artı *b*ᶜ'nin *y*ᶜ'ye eşit olduğunu göster. Sonucu kodun 1. bölümündeki satırlarla doğrula. **Cevap:**  *F*¹ = (2 + 0 + 1 + 1)/4 = 1, *F*² = (0 + 1 + 2 + 1)/4 = 1. *y*ᶜ = 1·1 − 2·1 + 0,5 = −0,5. Gradyan: 1/4 ve −2/4; *α* = (0,25; −0,5). ReLU öncesi: `0,25A^1 − 0,5A^2 = [0,5 −0,5; −0,75 −0,25]`. Grad-CAM: `[0,5 0; 0 0]`: yalnız sol üst konum sınıfı destekler. CAM: `A^1 − 2A^2 = [2 −2; −3 −1] = 4×`(ReLU öncesi). Ortalama (2 − 2 − 3 − 1)/4 = −1; −1 + 0,5 = −0,5 = *y*ᶜ. Skor negatiftir ama Grad-CAM boş değildir: ReLU konum bazındadır, skorun işaretine bakmaz.
2. **Adım kuralı ve hata.** *f*(*x*) = *x*₁*x*₂, *x* = (3, 2), *x*′ = (0, 0). IG'yi kapalı biçimde hesapla. Sonra *m* adımlı sağ uç ve orta nokta kurallarının sonucunu *m* cinsinden yaz. Hangi kural hangi *m*'de tam sonucu verir? Kodun `ig_kural` fonksiyonuyla *m* = 1, 2, 4 için doğrula. **Cevap:**  *γ*(*κ*) = (3*κ*, 2*κ*). ∂*f*/∂*x*₁ = *x*₂ = 2*κ*, ∂*f*/∂*x*₂ = *x*₁ = 3*κ*. ∫₀¹ 2*κ* *dκ* = 1, ∫₀¹ 3*κ* *dκ* = 1,5. IG = (3·1; 2·1,5) = (3, 3), toplam 6 = *f*(*x*) − *f*(0). Sağ uç: (1/*m*) Σₛ₌₁ᵐ *s*/*m* = (*m* + 1)/2*m*. IG = (3, 3)·(*m* + 1)/*m*; göreli hata 1/*m* (*m* = 4'te %25). Orta nokta: (1/*m*) Σₛ(*s* − 1/2)/*m* = 1/2, her *m*'de, *m* = 1 dahil, tam sonuç. Sebep: *g*′(*κ*) doğrusaldır; orta nokta kuralı doğrusal fonksiyonu tam integraller. ReLU'lu ağda *g*′ sıçradığı için bu üstünlük kısmen kaybolur (Bölüm 3).
3. **Artık ağırlığının yayılıma etkisi.** Adım 4'teki *A*₁, *A*₂ ile *Ã*ₗ = (1 − *r*)*A*ₗ + *rI* tanımla. *r* = 0 ve *r* = 1 için *R*'nin CLS satırını hesapla. Her iki uç durumu yorumla. *R*'nin her *r* ∈ [0, 1] için satır-stokastik olduğunu ispatla. **Cevap:**  *r* = 0: *R* = *A*₂*A*₁. CLS satırı 0,4·(0,2; 0,6; 0,2) + 0,2·(0,5; 0,5; 0) + 0,4·(0; 0,5; 0,5) = (0,08 + 0,1; 0,24 + 0,1 + 0,2; 0,08 + 0,2) = (0,18; 0,54; 0,28). Artık yol yok sayılır; bilgi tamamen dikkatle akar. *r* = 1: *Ã*ₗ = *I*, *R* = *I*, CLS satırı (1, 0, 0). Dikkat yok sayılır; CLS yalnız kendini görür, yamalar hiç pay almaz. Gerçek ağ ikisinin arasındadır; *r* = 0,5 bir varsayımdır. İspat: *A*ₗ ve *I* satır-stokastik. *Ã*ₗ**1** = (1 − *r*)**1** + *r***1** = **1**; *r* ∈ [0, 1] iken elemanlar negatif değil (dışbükey birleşim). Çarpım satır-stokastikliği korur: (*PQ*)**1** = *P***1** = **1** (Bölüm 8, adım 5).

**Medium yazısı fikri.** Başlık: "Modeliniz zaman damgasına mı bakıyor? Grad-CAM ile kestirme öğrenmeyi yakalamak." Üç şekil: (1) Şekil 1'deki Grad-CAM akışı ve CAM'in özel durum ispatı tek paragrafta; (2) Şekil 10'daki temiz ve sızıntılı modelin haritaları yan yana; (3) Şekil 9'daki akıl sağlığı denetimi: "güzel harita her zaman doğru harita değildir".

## Cevaplar

### Konu 1: Öz-dikkat ve Vision Transformer

#### Önce hatırla

**Soru 1.** *H*ₒᵤₜ = ⌊(224 − 16)/16⌋ + 1 = 13 + 1 = 14. Adım çekirdek boyuna eşit: pencereler örtüşmez ve boşluk bırakmaz. Her piksel tam bir pencereye girer. Bu evrişim görüntüyü 14×14 = 196 ayrık yamaya böler. Bölüm 7'de bunun ViT'nin yama gömmesi olduğunu ispatlayacağız.

**Soru 2.** ∂*p*ᵢ/∂*s*ⱼ = *p*ᵢ([*i* = *j*] − *p*ⱼ), yani *J* = diag(*p*) − *pp*ᵀ. *p* ≈ *e*ₖ ise *J* ≈ diag(*e*ₖ) − *e*ₖ*e*ₖᵀ = 0. Softmax doyar; skora gelen gradyan sıfıra yaklaşır. Bölüm 3'teki √(*d*ₖ) ölçeği bu doygunluğu önler.

**Soru 3.** Son eksen *D* üzerinden: her (*b*, *n*) belirteci kendi *D* özniteliğiyle normalleşir. Batch'e ve belirteç sayısına bağlı değildir. Parametre *γ*, *β* ∈ ℝᴰ: 2*D*. *D* = 192 için 384. ViT bloğunda iki LayerNorm vardır; bu 4*D* Bölüm 10'daki 13*D* teriminin bir parçasıdır.

#### Kendini sına

**Soru 1: c)** Doğru: her baş için *N*×*N*, *N* = 196 + 1 = 197 (CLS dahil). (8, 12, 197, 64) baş başına *Q*, *K* ya da *V*'dir; (8, 197, 768) bloğun çıkışıdır. Tek *N*×*N* matris tek başlı dikkattir (Bölüm 4, Şekil 1).

**Soru 2: a)** Doğru: pay *N*/(6*D* + *N*) ve *N* = 6*D*'de 1/2 olur. *N* − 1 = (*S*/16)² ⇒ *S* ≈ 16√(4607) ≈ 1086 (Bölüm 6, adım 2). *N* = *D*'de pay 1/7'dir. Formül *N* büyüdükçe 1'e gider; "hep küçük" yanlıştır.

**Soru 3: d)** Doğru: Bölüm 3'ün önermesiyle her blok permütasyona eşdeğişkendir. CLS'i yerinde bırakıp yalnız yamaları permüte eden *P* CLS satırını sabit tutar; CLS'in çıkışı Σⱼ *A*₀ⱼ*v*ⱼ bir küme toplamıdır ve sıraya bağlı değildir. Model "yama torbası" görür. "Aynı biçimde permüte olur" yama çıkışları için doğrudur, CLS için değil.

**Soru 4: b)** Doğru: 12·147 456 + 13·384 = 1 769 472 + 4 992 = 1 774 464. MLP 8*D*² + 5*D* = 1 181 568, yani %66,6 (Bölüm 10, adım 4). 4*D*² + 4*D* yalnız dikkattir. Baş sayısı bu sayıyı değiştirmez.

**Soru 5: c)** Doğru: *A* = softmax(*QK*ᵀ/√(*d*ₖ)), *Q* sorgulardan (100×*d*ₖ), *K* görüntüden (850×*d*ₖ): 100×850. Çıkış sayısı sorgu sayısıdır (Bölüm 5). 100×100 sorguların kendi arasındaki öz-dikkatidir; 850×850 kodlayıcının öz-dikkatidir.

### Konu 2: Swin: pencereli hiyerarşik transformer

#### Önce hatırla

**Soru 1.** Yama sayısı (224/16)² = 14² = 196; sınıf belirteciyle *N* = 197. 1024 girdide (1024/16)² = 4096 yama, *N* = 4097. Dikkat matrisi *N*×*N*'dir. Oran (4097/197)² ≈ 20,80² ≈ 432. Girdi kenarı 4{,}6 kat büyüdü; matris 432 kat büyüdü. Bu dersin başlangıç noktası bu kare büyümedir.

**Soru 2.** Kök: 4×4, adım 4 evrişim ("patchify") ve LayerNorm; çıkış 56×56×96. Aşamalar arasında ayrı bir örnek seyreltme katmanı vardır: LayerNorm ve 2×2, adım 2 evrişim. Çıkışlar 56²×96, 28²×192, 14²×384, 7²×768. Aşama oranı 3:3:9:3'tür. ConvNeXt bu düzeni Swin'den aldı (Swin-T: 2:2:6:2, yani 1:1:3:1). Bu derste aynı şekilleri Swin'de türeteceğiz.

**Soru 3.** Çıkış boyu ⌊(*H* − 2)/2⌋ + 1 = *H*/2 (*H* çiftse). Parametre 2·2·*C*·2*C* = 8*C*². Çıkış konumu başına MAC da 8*C*²: her çıkış kanalı 4*C* girdiyi tartar. Adım = çekirdek boyu olduğu için pencereler örtüşmez. Her piksel tam bir pencereye girer. Bölüm 7'de Swin'in yama birleştirmesinin tam bu evrişim olduğunu göstereceğiz.

#### Kendini sına

**Soru 1: c)** Doğru: oran *hw*/*M*² = 12 544/49 = 256, yani pencere sayısı (Bölüm 2, Adım 5). 49, *M*²'dir; 12 544 belirteç sayısıdır. Bütün katmanın oranı ise izdüşüm terimi ortak olduğu için daha küçüktür: 52,85 (Elle örnek 8).

**Soru 2: a)** Doğru: naif bölme (*h*/*M* + 1)(*w*/*M* + 1) pencere ve küçük kenar pencereleri üretir; dolgu ile 2×2 pencere ızgarası 3×3 ızgaraya çıkar, 2,25 kat iş (Bölüm 4). Döngüsel kaydırmada pencere sayısı aynıdır, ama sarılan parçalar komşu değildir: maske şarttır (Bölüm 5). Sapma yine gerekir ve kaydırmadan etkilenmez (Bölüm 5, Adım 7).

**Soru 3: d)** Doğru: tablo (2*M* − 1)² = 13² = 169 girdilidir (Bölüm 6, Adım 3). *u* = Δ*y* + 6 = 5, *v* = Δ*x* + 6 = 8; *ι* = 5·13 + 8 = 73. 2401, tam *B* matrisinin giriş sayısıdır; parametre değildir. 109, eksenleri karıştırınca çıkar: 8·13 + 5 (Hata 4).

**Soru 4: b)** Doğru: (*hw*/4)(2*C*)² = *hwC*² (Bölüm 3, Adım 3). Swin-T'de her aşamada blok başına 346 816 512 MAC. Yarıya inen, dikkat terimi 2*M*²*hwC*'dir: *hw*/4·2*C* = *hwC*/2.

**Soru 5: c)** Doğru: FPN dört ölçek ister; ViT tek ölçek (adım 16) verir ve dikkat maliyeti kareseldir (Bölüm 8, 11). Swin-T'nin parametresi ViT-S'den fazladır (28,3M'ye 22,1M). `timm` Swin'i sabit boyla kurulur (Hata 5). Lisanslar: Swin ağırlıkları MIT, ViT-S augreg Apache-2.0; ikisi de izin verici, ama eğitim verisinin koşulu ayrıca incelenir (Bölüm 13).

### Konu 3: Görü modellerini yorumlama: Grad-CAM ve dikkat haritaları

#### Önce hatırla

**Soru 1.** Toplam adım 32'dir: kök 4 kat küçültür (adım 2'li 7×7 evrişim ve adım 2'li havuzlama), 2., 3. ve 4. aşama başında birer adım 2 daha gelir: 4·2·2·2 = 32. 224/32 = 7. Son aşama 2048 kanal üretir: çıkış (2048, 7, 7). Ardından küresel ortalama havuzlama (global average pooling) 2048 sayılık vektör, sonra 1000 çıkışlı doğrusal katman gelir. Bu "evrişim → küresel ortalama → doğrusal" düzeni, bu dersteki CAM'in tam istediği yapıdır.

**Soru 2.** 224/16 = 14; 14·14 = 196 yama, artı bir sınıf belirteci (CLS): 197 belirteç. Her baş için dikkat matrisi *A* = softmax(*QK*ᵀ/√(*d*ₖ)), şekli 197×197. Softmax satır satır uygulanır; her satırın elemanları negatif değildir ve toplamı 1'dir. Yani her satır bir olasılık dağılımıdır: "bu belirteç, diğer belirteçlerin değerlerini hangi oranda karıştırıyor". ViT-S'de 12 blok ve blok başına 6 baş vardır.

**Soru 3.** Autograd yalnız yaprak (leaf) tensörlerin `.grad`'ını saklar; ara tensörün gradyanı geri geçişte hesaplanır ve hemen atılır. İki yol var: (1) ileri geçişte `A.retain_grad()` çağır; (2) `A.register_hook(f)` ile geri geçişte gradyan geçerken `f(grad)` çağrılsın. Ara tensöre kod içinden ulaşmak için modüle ileri kanca (forward hook) takılır: `modul.register_forward_hook(lambda m, girdi, cikti: ...)`. Kanca `None` dışında bir şey döndürürse modülün çıkışını değiştirir; bu yüzden kancada yalnız kayıt yap. Bu dersin Grad-CAM kodu tam bu iki adımı kullanır.

#### Kendini sına

**Soru 1: b)** Doğru: ∂*Y*ᶜ/∂*A*ᵢⱼᵏ = *w*ₖᶜ/*Z* her konumda aynıdır; *α*ₖᶜ = (1/*Z*) Σᵢⱼ *w*ₖᶜ/*Z* = *w*ₖᶜ/*Z* = 0,98/49 = 0,02 (Bölüm 6). 0,98 makalenin denklem 11'indeki *Zα*'dır. 48,02 = 0,98·49 çarpımı ters yönde uygular. Bu başta gradyan konuma bağlı değildir.

**Soru 2: c)** Doğru: tamlık özelliği Σᵢ IGᵢ = *f*(*x*) − *f*(*x*′) = 19,9 − (−0,4) = 20,3 (Bölüm 3, adım 5). Taban çizgisinin skoru sıfır değilse toplam *f*(*x*)'e eşit değildir. Kodda bu fark 20,25'tir ve *m* = 256'da toplam atıf %1'in altında sapar.

**Soru 3: d)** Doğru: `R = Ã_M⋯Ã_1` yalnız dikkat matrislerinden hesaplanır; sınıf skoru formülde yoktur (Bölüm 8, sınırlar). Sınıfa özgü harita için ViT'ye Grad-CAM uygulanır: kodda limon ve portakal haritalarının sıra korelasyonu 0,45'tir, sağ alt çeyrek payları 0,48 ve 0,24'tür.

**Soru 4: a)** Doğru: açıklama modele bağlıysa model değişince değişmelidir (Bölüm 10). Eğitilmiş ağ ile rastgele ağ aynı haritayı veriyorsa harita ağırlıklardan bağımsızdır; kenar dedektörü gibi davranır (kod: Sobel *ρ* = 1). Kararlılık, model sabitken küçük girdi değişikliğine karşı istenir; model değişimine karşı değil.

**Soru 5: c)** Doğru: `layer3`'e kadar toplam adım 16'dır: 224/16 = 14 (Bölüm 7, tablo). 7×7 `layer4`'tür, 28×28 `layer2`'dir. Daha ince harita bedelsiz değildir: kanallar daha az anlamsaldır ve kanal ağırlığı daha kaba bir doğrusallaştırmadır (Grad-CAM dipnot 3).

## Ders özeti

- Dikkat softmax(*QK*ᵀ/√*d**k*)*V* ile hesaplanır. ViT görüntüyü 16×16 yamalara böler, sınıf belirteci ve öğrenilen konum gömmesi ekler; yerellik ve öteleme önyargısı olmadığı için çok veri ister.
- Swin küresel dikkatin maliyetini 4*hwC*² + 2(*hw*)²*C*'den pencere içinde 4*hwC*² + 2*M*²*hwC*'ye indirir. Kaydırılmış pencere pencereler arası bilgi akışı sağlar; dört aşamalı hiyerarşik öznitelik haritası tespit omurgasına uygundur.
- Grad-CAM kanal ağırlığını α*k**c* = (1/*Z*)Σ ∂*y**c*/∂*A**k**ij* ile alır ve ReLU ile birleştirir; CAM özel durumudur. Bütünleşik gradyanlar tamlık özelliğini sağlar. Ağırlıklar rastgeleleşince harita değişmiyorsa harita güvenilmezdir.

## Gezinme

- Önceki ders: Derin Öğrenme 5.2 — CNN mimarileri (yakında)
- Sonraki ders: Derin Öğrenme 5.4 — Öz-denetimli öğrenme (yakında)
- Aşama dizini: [Derin Öğrenme 5 — Modern bilgisayarlı görü: dizin](https://rose-omer.github.io/ml-yol-haritasi/asama-5/index.html)
- Kod (depo): [https://github.com/rose-omer/ml-yol-haritasi](https://github.com/rose-omer/ml-yol-haritasi)

## Kaynaklar

Kaynak 1: [Prince — Understanding Deep Learning](https://udlbook.github.io/udlbook/) — Konu 1: (MIT Press 2023; PDF sürümü 2026-09-02). §12.2 iç çarpım öz-dikkati, denklem 12.2-12.5 ve Şekil 12.1 (yönlendirme olarak dikkat, s. 208-210); §12.2.4 matris biçimi, denklem 12.6-12.8 (sütun düzeni, s. 212-213); §12.3.1 konum kodlaması ve permütasyon eşdeğişkenliği (s. 213); §12.3.2 ölçekli iç çarpım, denklem 12.9 (s. 214); §12.3.3 çok başlı dikkat, denklem 12.10-12.12 ve Şekil 12.6 (s. 214-215); §12.4 transformer katmanı, denklem 12.13 (son-normalizasyon, s. 216); §12.10.2 Vision Transformer ve Şekil 12.17 (s. 229-231); §12.10.3 çok ölçekli görü transformer'ları (s. 230-232). Konu 2: (MIT Press 2023; PDF sürümü 2026-09-02). §12.10.3 Multi-scale vision transformers (s. 230-232); Şekil 12.18 (kaydırılmış pencere, yama birleştirme ve son aşamada tek pencere, s. 231). Konu 3: (MIT Press 2023; PDF sürümü 2026-09-02). §12.10 görüntü transformer'ları (ViT ve CLS belirteci).

Kaynak 2: [Vaswani ve ark. 2017 — Attention Is All You Need](https://arxiv.org/abs/1706.03762) — Konu 1: (arXiv 1706.03762). §3.2.1 ölçekli iç çarpım dikkati, denklem (1) ve dipnot 4 (*q*·*k*'nın varyansı *d*ₖ); §3.2.2 çok başlı dikkat; §3.2.3 kodlayıcı-çözücü (çapraz) dikkat ve maskeleme; Tablo 1 (öz-dikkatin katman başına karmaşıklığı *O*(*n*²·*d*)). Konu 2: (arXiv 1706.03762). §3.2.1 ölçekli nokta çarpım dikkati, denklem (1); §3.2.2 çok başlı dikkat.

Kaynak 3: [Dosovitskiy ve ark. 2021 — An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale](https://arxiv.org/abs/2010.11929) — Konu 1: (arXiv 2010.11929). §3.1 ViT, denklem (1)-(4), sınıf belirteci, öğrenilen 1B konum gömmesi, "Inductive bias" ve "Hybrid Architecture" paragrafları; §3.2 yüksek çözünürlükte ince ayar ve konum gömmesinin 2B ara değerlemesi; §4.1 ve Tablo 1 model boyları; §4.3 ön eğitim veri ihtiyacı, Şekil 3-4; §4.5 ve Şekil 7 (konum gömmesi benzerliği, ortalama dikkat mesafesi); Ek A, denklem (5)-(8) çok başlı öz-dikkat; Ek D.4 konum gömmesi deneyleri.

Kaynak 4: [Siméoni ve ark. 2025 — DINOv3](https://arxiv.org/abs/2508.10104) — Konu 1: (arXiv 2508.10104). §2 "Dense Transformer Features" paragrafı (kayıt belirteçleri, Darcet ve ark. 2024, s. 7); §4.1 kayıtlarla yama normlarının kararlı kalması (s. 11).

Kaynak 5:  — Konu 1: Adla anılan, bu aşamaya indirilmeyen makaleler: Touvron ve ark. 2021, "Training data-efficient image transformers & distillation through attention" (DeiT); Darcet ve ark. 2024, "Vision Transformers Need Registers". Sayfa ve denklem numarası verilmedi.

Kaynak 6:  — Konu 1: PyTorch belgesi: [`torch.nn.functional.scaled_dot_product_attention`](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html), [`torch.nn.MultiheadAttention`](https://docs.pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html). `timm` 1.0.31: `vit_tiny_patch16_224`, `deit_tiny_distilled_patch16_224`, `vit_base_patch14_dinov2`, `vit_base_patch14_reg4_dinov2`, `timm.layers.resample_abs_pos_embed` (davranışları bu derste kodla ölçüldü).

Kaynak 7: [Liu ve ark. — Swin Transformer: Hierarchical Vision Transformer using Shifted Windows](https://arxiv.org/abs/2103.14030) — Konu 2: (arXiv 2103.14030v2). §3.1 genel mimari, yama bölme ve yama birleştirme, Şekil 3; §3.2 pencere içi dikkat, denklem (1)-(2) ve dipnot 3 (softmax sayılmaz), kaydırılmış pencere ve denklem (3), Şekil 2; döngüsel kaydırma ve maske, Şekil 4, dipnot 4 (sağ alt dolgu); göreli konum sapması, denklem (4); §3.3 Swin-T/S/B/L yapılandırması; Tablo 1 (ImageNet), Tablo 2 (COCO), Tablo 3 (ADE20K), Tablo 4 (kaydırma ve konum ablasyonu), Tablo 5 (gerçek hız); Ek A1 Tablo 7 (ayrıntılı mimari), Ek A2.1-A2.2 (eğitim ayarları).

Kaynak 8: [Liu ve ark. — A ConvNet for the 2020s](https://arxiv.org/abs/2201.03545) — Konu 2: (arXiv 2201.03545). Tablo 1 (ImageNet-1K, Swin-T ile ConvNeXt-T aynı FLOP'ta), Tablo 3 (COCO Mask R-CNN ve Cascade Mask R-CNN), Tablo 4 (ADE20K UperNet), §4 "Remarks on model efficiency" (eğitim belleği 17,4 GB ve 18,5 GB), Ek F (sınırlılıklar).

Kaynak 9: [Zhang, Lipton, Li, Smola — Dive into Deep Learning](https://d2l.ai) — Konu 2: (PDF sürümü). §7.7 ConvNeXt: Modernizing a ResNet Step by Step, giriş (Swin-T %81,3 ve ConvNeXt'in kontrollü deneyi; PDF s. 554).

Kaynak 10:  — Konu 2: `timm` 1.0.31 kaynak kodu: `timm/models/swin_transformer.py` (`window_partition`, `window_reverse`, `get_relative_position_index`, `SwinTransformerBlock.get_attn_mask`, `PatchMerging`). Bu dersin sıfırdan kodu bu fonksiyonlarla birebir karşılaştırıldı.

Kaynak 11:  — Konu 3: Selvaraju, Cogswell, Das, Vedantam, Parikh, Batra — [Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization](https://arxiv.org/abs/1610.02391) (arXiv 1610.02391). §2 CAM'in sınırı (s. 4); §3 denklem 1 (kanal ağırlığı, s. 4) ve denklem 2 (ReLU'lu birleşim, s. 5), dipnot 2 (ortalama ve en büyük havuzlama), dipnot 3 (erken katmanlarda haritanın kötüleşmesi); §3.1 denklem 3-11 (Grad-CAM'in CAM'i genellemesi, s. 5); §5.3 sadakat ve yorumlanabilirlik, örtme haritasıyla sıra korelasyonu (s. 8); §6.1 hata analizi ve §6.3 veri kümesi önyargısı (s. 9); Ek B ablasyonlar.

Kaynak 12:  — Konu 3: Simonyan, Vedaldi, Zisserman — [Deep Inside Convolutional Networks: Visualising Image Classification Models and Saliency Maps](https://arxiv.org/abs/1312.6034) (arXiv 1312.6034). §2 denklem 1 ve softmax öncesi skor gerekçesi (s. 2); §3 denklem 2-4 (doğrusal model ve birinci dereceden Taylor açılımı, s. 2); §3.1 sınıf girdi gradyanı haritası `S_ij = max_c|w_(h(i,j,c))|` (makalede *M*ᵢⱼ) (s. 4).

Kaynak 13:  — Konu 3: Vaswani ve ark. — [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (arXiv 1706.03762). §3.2.1 denklem 1 (ölçekli nokta çarpım dikkati).

Kaynak 14:  — Konu 3: Dosovitskiy ve ark. — [An Image is Worth 16x16 Words](https://arxiv.org/abs/2010.11929) (arXiv 2010.11929). §3.1 denklem 1-4 (yama gömmesi, CLS belirteci, artık bağlantılı blok).

Kaynak 15:  — Konu 3: Kütüphane: [`pytorch-grad-cam`](https://github.com/jacobgil/pytorch-grad-cam) (pip adı `grad-cam`, sürüm 1.5.7; içe aktarma `pytorch_grad_cam`). Ölçekleme yolu (`scale_cam_image`) bu derste kaynak kodundan okundu.

Takıldığın adımı yorumlara yaz; ders numarasını ve adımı belirt.
