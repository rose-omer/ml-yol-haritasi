# Derin Öğrenme 7.2 — Dikkat ve konum kodlama: dikkat, çok başlı dikkat, RoPE ve bağlam uzatma

Derin Öğrenme Türkçe · Aşama 7 · Ders 7.2 · Okuma süresi: yaklaşık 201 dk

**Bu dersin sonunda:**

- Gömmenin one-hot çarpımına eşit olduğunu gösterir, sorgu-anahtar-değer dikkatinin ileri ve geri geçişini türetir, 1/√*d*ₖ ölçeğini varyans hesabıyla açıklar, konumsuz dikkatin permütasyona eşdeğişir olduğunu ispatlarsın.
- Çok başlı dikkati, başlıkların birleştirilmesini ve *W*O izdüşümünü kurar; nedensel ve dolgu maskesini yazar, tümü −∞ olan satırın NaN sorununu çözersin.
- Sinüzoidal kodlamanın kaymayı dönmeyle verdiğini ispatlar, RoPE'yi karmaşık sayıyla ve blok köşegen dönme matrisiyle türetir, iç çarpımın yalnız konum farkına bağlı olduğunu gösterirsin.
- Eğitim uzunluğunun ötesinde RoPE'nin neden bozulduğunu açıklar, konum ara değerlemesi, NTK-farkında ölçekleme ve YaRN yöntemlerini elle hesaplarsın.
- Dikkati NumPy ve PyTorch ile yazar, sayısal gradyan, sızıntı testi ve PyTorch sonucuyla karşılaştırma denetimlerini; RoPE ve ölçekleme kodunu çalıştırırsın.

## Bu derste

- Konu 1: Gömme ve ölçekli nokta çarpımı dikkat
- Konu 2: Çok başlı dikkat ve maskeleme
- Konu 3: Konum kodlama: mutlak ve RoPE
- Konu 4: RoPE ile bağlam uzatma

## Konu 1: Gömme ve ölçekli nokta çarpımı dikkat

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 0001).** Gömme + MLP dil modeli (Bengio tarzı) n-gram tablosundan neden daha iyi genelleyebilir?

**Soru 2 (Ders 0002).** Sözlük boyutu |𝒱| = 50 257, gömme boyutu *d* = 768. Gömme tablosunda kaç parametre vardır?

**Soru 3.** Soru 3 (Aşama 3, Ders 0007): Softmax'ın Jacobian'ı nedir? *p* bir one-hot vektöre yaklaşırsa ne olur?

### Neden gerekli

Bir dil modeli, önceki token'lara bakarak sonraki token'ın dağılımını verir (Ders 0001). Bunun için iki şey gerekir. Birincisi, token kimliklerini (tam sayıları) sayısal vektörlere çevirmek. İkincisi, uzun bir geçmişten gereken bilgiyi seçip toplamak.

- **Gömme (embedding)** birinci işi yapar. Her token kimliği bir tablonun bir satırını seçer. Bu satırlar öğrenilir.
- **Dikkat (attention)** ikinci işi yapar. Her konum, bütün konumlara bakar ve onların değerlerinden girdiye bağlı bir ağırlıklı ortalama alır.

Eski çözümlerin iki sınırı vardı. Sabit pencereli MLP yalnız son *n* − 1 token'ı görür. RNN bütün geçmişi tek bir sabit boyutlu vektöre sıkıştırır ve adım adım, sırayla çalışır. Transformer bu iki sınırı dikkatle kaldırır ("Attention Is All You Need", §1 ve §4). Bugünkü bütün büyük dil modellerinin çekirdek işlemi bu dersteki formüldür:

![Formül: \mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V](gorsel/k1-form-01.png)

Görü tarafında aynı formülü [Aşama 5, Ders 0008](../../asama-5/lessons/0008-oz-dikkat-ve-vit.html)'de ViT için kullandın. Orada ViT'nin gerektirdiği kadarı vardı. Burada formülü baştan kuruyoruz; ölçeğin türetmesini ve geri geçişin tamamını ekliyoruz. Bu tekrar kasıtlıdır. Çok başlı dikkat ve nedensel maske Ders 0004'te, konum kodlama Ders 0005'te gelir.

### Sezgi

**Gömme bir tablodur.** Token kimliği *i* ise tablonun *i*. satırını oku. Matematikte bu işlem one-hot vektörle matris çarpımına eşittir (Şekil 1). Kodda çarpım yapılmaz; doğrudan satır okunur.

![One-hot vektör ile gömme tablosunun çarpımı tablodan bir satır okur](gorsel/k1-sek-01.png)

*Şekil 1. Gömme = one-hot çarpımı. *e*ᵢᵀ*E* çarpımında yalnız *i*. terim sıfırdan farklıdır; sonuç *E*'nin *i*. satırıdır. Geri geçişte de yalnız bu satır gradyan alır.*

**Dikkat yumuşak bir sözlük aramasıdır.** Python sözlüğünde bir anahtar (key) verirsin ve tam eşleşen kaydın değerini (value) alırsın. Dikkatte her konum bir sorgu (query) üretir. Sorgu bütün anahtarlarla karşılaştırılır. Benzerlikler softmax ile ağırlığa çevrilir. Çıktı, bütün değerlerin bu ağırlıklarla ortalamasıdır. Tam eşleşme yerine "ne kadar benziyor" sorusu sorulur. Ağırlıklar girdiden hesaplandığı için her cümlede başka olur.

![Ölçekli nokta çarpımı dikkatin hesap akışı ve tensör şekilleri](gorsel/k1-sek-02.png)

*Şekil 2. Tek başlı ölçekli nokta çarpımı dikkat. Yeşil kutular girdi ve çıktı, mavi kutular *T*×*T* ara matrislerdir. Hesabın ve belleğin *T*² ile büyüyen kısmı mavi kutulardır.*

**Neden √(*d*ₖ)?** Skor *q*ᵀ*k*, *d*ₖ tane çarpımın toplamıdır. Toplanan terim sayısı arttıkça skorların yayılımı da artar. Yayılım büyüyünce softmax en büyük skora neredeyse bütün ağırlığı verir. O noktada Jacobian sıfıra yaklaşır ve öğrenme durur. √(*d*ₖ)'ya bölmek yayılımı *d*ₖ'dan bağımsız yapar.

### Matematik: adım adım

**Gösterim.** *T*: dizi uzunluğu (token sayısı). *d*: model (gömme) boyutu. |𝒱|: sözlük boyutu. Token'lar satırdır: *X* ∈ ℝᵀˣᵈ'nin *t*. satırı *x*ₜᵀ'dir. *L*: skaler kayıp. Bir *M* matrisi için *M̄* kısaltması ∂*L*/∂*M* anlamına gelir; *M̄*, *M* ile aynı şekildedir. ⊙: eleman bazlı çarpım.

#### 1. Token gömmesi: one-hot çarpımı tablodan satır okumadır

Gömme tablosu `E ∈ ℝ^(|𝒱|× d)` olsun. Token kimliği i ∈ {1,…,|𝒱|}. One-hot vektör `e_i ∈ {0,1}^(|𝒱|)`: *i*. bileşeni 1, ötekiler 0.

**İndis kuralı.** Türetmede ve elle örnekte indisler 1'den sayılır. Kodda, Şekil 1'de ve Bölüm 2'deki kod örneğinde token kimlikleri ve konumlar 0'dan sayılır: i ∈ {0,…,|𝒱|−1}.

**Önerme.** `e_i^T E = E_(i,:)` (tablonun *i*. satırı).

![Türetme kartı: 1. Token gömmesi: one-hot çarpımı tablodan satır okumadır](gorsel/k1-tur-01.png)

*Türetme kartı: Token gömmesi: one-hot çarpımı tablodan satır okumadır (adımlar numaralı).*

Bütün dizi için one-hot satırlarını üst üste koy: `H ∈ {0,1}^(T×|𝒱|)`, `H_(t,:) = e_(x_t)^T`. O zaman gömülmüş dizi *X* = *HE* ∈ ℝᵀˣᵈ olur. Çarpım T·|𝒱|· d çarpma ister; tablo okuma yalnız *T*·*d* kopya ister. |𝒱| = 50 257 için fark 50 000 kattır. Bu yüzden `nn.Embedding` çarpım yapmaz; `E[idx]` ile indeksler. Eşitlik yalnız türetmede ve gradyanı anlamada kullanılır. Kodun 1. bölümü max |*HE* − *E*[idx]| = 0 verir.

Transformer makalesi gömme çıktısını ayrıca `√(d_(model))` ile çarpar ve giriş gömmesini çıkış katmanıyla paylaşır ("Attention Is All You Need", §3.4). Ağırlık paylaşımı Ders 0007'nin konusudur.

> **Sonuç: gömme.** *X* = *HE*; satır *t*: `x_t^T = E_(x_t,:)`. Hesapta tablo okunur, matematikte one-hot çarpımı yazılır.

#### 2. Gömme tablosunun gradyanı: yalnız görülen satırlar

Ağın geri kalanı bize *X̄* = ∂*L*/∂*X* ∈ ℝᵀˣᵈ versin. *Ē*'yi arıyoruz.

![Türetme kartı: 2. Gömme tablosunun gradyanı: yalnız görülen satırlar](gorsel/k1-tur-02.png)

*Türetme kartı: Gömme tablosunun gradyanı: yalnız görülen satırlar (adımlar numaralı).*

Kodun 1. bölümünde dizi [3, 1, 3, 7]'dir. Gradyanı sıfır olmayan satırlar [1, 3, 7] çıkar. `Ē_(3,:) = X̄_(0,:) + X̄_(2,:)` farkı 0'dır. PyTorch `nn.Embedding` aynı gradyanı verir (fark 0).

**Eniyileyiciye göre dikkat.** "Yalnız görülen satırlar güncellenir" cümlesi düz SGD için kesindir. Adam'da (Aşama 3, Ders 0011) bir satırın momentumu önceki adımlardan sıfır değilse, bu adımda gradyanı sıfır olsa da satır hareket eder. AdamW'nin ağırlık sönümü (Aşama 3, Ders 0012) her adımda bütün satırları küçültür. Seyrek gradyan için PyTorch `nn.Embedding(sparse=True)` ve `SparseAdam` sunar.

> **Sonuç: gömme gradyanı.** *Ē* = *H*ᵀ*X̄*; satır *v*: o token'ın geçtiği bütün konumların gradyan toplamı. Görülmeyen satırın gradyanı sıfırdır.

#### 3. Sabit bağlam penceresi ve RNN darboğazı

**Sabit pencere (Ders 0001'deki gömme + MLP).** Son *n* − 1 token'ın gömmeleri art arda eklenir: `z = [E_(x_(t−n+1),:), …, E_(x_(t−1),:)] ∈ ℝ^((n−1)d)`. Gizli katman `W₁ ∈ ℝ^((n−1)d× d_(gizli))` kullanır (`d_(gizli)`: gizli katman boyutu). Üç sınır vardır:

- Pencere dışındaki token görülmez. Pencereyi büyütmek *W*₁'i doğrusal büyütür.
- *W*₁'in her *d* satırlık bloğu bir konuma bağlıdır. "kedi" 2. konumda başka, 5. konumda başka ağırlıkla çarpılır. Bir konumda öğrenilen bilgi ötekine geçmez.
- Bağlamdaki her token'ın katkısı sabit ağırlıklarla birleşir. Hangi token'ın önemli olduğu girdiye göre değişmez.

**RNN.** *h*ₜ = tanh(*W*ₕₕ*h*ₜ₋₁ + *W*ₓₕ*x*ₜ + *b*). Burada *h*ₜ gizli durumdur. Bütün geçmiş, sabit boyutlu tek bir *h*ₜ vektöründe tutulur. Üç sorun çıkar:

- **Darboğaz.** 1000 token'lık bir geçmiş de, 10 token'lık bir geçmiş de aynı boyutta bir vektöre sığmak zorundadır.
- **Uzun yol.** *x*₁'in bilgisi `x_T`'ye *T* − 1 adımda ulaşır. Gradyan bu yolda *T* − 1 Jacobian'ın çarpımından geçer; kaybolur ya da patlar (Aşama 3, Ders 0014).
- **Sıralı hesap.** *h*ₜ, *h*ₜ₋₁ bitmeden hesaplanamaz. Eğitimde *T* konum paralel işlenemez.

Makalenin Tablo 1'i (§4) bunu özetler. Öz-dikkat katmanında katman başına hesap *O*(*n*²·*d*), sıralı işlem *O*(1), en uzun yol *O*(1)'dir. RNN'de bunlar *O*(*n*·*d*²), *O*(*n*) ve *O*(*n*)'dir. (Makale dizi uzunluğuna *n* der; biz *T* diyoruz.)

![RNN zinciri ile öz-dikkatin doğrudan bağlantılarının karşılaştırması](gorsel/k1-sek-03.png)

*Şekil 3. Üstte RNN: *x*₁'in bilgisi *h*₆'ya beş ardışık dönüşümden geçerek ve sabit boyutlu bir vektörde sıkışarak ulaşır. Altta öz-dikkat: *x*₆'nın sorgusu her anahtara tek adımda bakar; ağırlıklar girdiye göre hesaplanır. (Kendi kendine bakış ve öteki konumların bağlantıları çizilmedi.)*

#### 4. Dikkat fikri: girdiye bağlı ağırlıklı ortalama

Konum *i*'nin çıktısı, bütün konumların değer vektörlerinin ağırlıklı ortalaması olsun:

![Formül: o_i = \sum_{j=1}^{T} a_{ij}\, v_j, \qquad a_{ij} \ge 0, \qquad \sum_{j=1}^{T} a_{ij} = 1](gorsel/k1-form-02.png)

Ağırlıklar bir olasılık dağılımıdır; çıktı, değerlerin dışbükey bileşimidir. Asıl fark şudur: *a*ᵢⱼ sabit bir parametre değildir; *x*ᵢ ve *x*ⱼ'den hesaplanır. Doğrusal katmanın *W* matrisi her girdide aynıdır. Evrişim çekirdeği her konumda aynıdır. Dikkat ağırlıkları ise her cümlede ve her konumda yeniden hesaplanır. Makale bunu şöyle tanımlar: çıktı değerlerin ağırlıklı toplamıdır; her değerin ağırlığı, sorgunun ilgili anahtarla uyumundan (compatibility function) hesaplanır (§3.2).

#### 5. Sorgu, anahtar, değer izdüşümleri ve şekiller

Her token üç rol üstlenir. Üç öğrenilen matrisle üç izdüşüm alınır:

![Formül: Q = XW_Q, \qquad K = XW_K, \qquad V = XW_V](gorsel/k1-form-03.png)

![Tablo](gorsel/k1-tab-01.png)

Şekil kuralı: *q*ᵢᵀ*k*ⱼ iç çarpımı için *Q* ve *K*'nın sütun sayısı aynı olmalıdır (*d*ₖ). *V*'nin sütun sayısı *d*ᵥ serbesttir. Batch eklenince her tensörün başına *B* gelir: *X* ∈ ℝᴮˣᵀˣᵈ. Çok başlı dikkatte araya başlık ekseni girer; boyu başlık sayısı *h*'dir (Ders 0004). PyTorch `scaled_dot_product_attention` son iki eksende çalışır: (…, *T*, *d*ₖ). Makalede `W_i^Q ∈ ℝ^(d_(model)× dₖ)`, `W_i^V ∈ ℝ^(d_(model)× d_v)`'dir (§3.2.2).

#### 6. Skor matrisi ve satır bazlı softmax

![Türetme kartı: 6. Skor matrisi ve satır bazlı softmax](gorsel/k1-tur-03.png)

*Türetme kartı: Skor matrisi ve satır bazlı softmax (adımlar numaralı).*

Üçü birlikte makalenin Denklem (1)'idir (§3.2.1). **Kararlı hesap.** Her satırdan en büyük skoru çıkar: softmax(*s*) = softmax(*s* − maxₗ *s*ₗ). Pay ve payda aynı *e*⁻ᵐᵃˣˢ çarpanını alır; sonuç değişmez, ama exp taşmaz. Koddaki `softmax` bunu yapar.

> **Sonuç: ileri geçiş.** `Q = XW_Q, K = XW_K, V = XW_V`; *S* = *QK*ᵀ/√(*d*ₖ); `A = softmax_(satır) (S)`; *O* = *AV*.

#### 7. 1/√(*d*ₖ) ölçeğinin türetmesi: Var(*q*ᵀ*k*) = *d*ₖ

**Varsayımlar** (makalenin dipnot 4'ü): `q = (q_1, …, q_(d_k))` ve `k = (k_1, …, k_(d_k))`'nın bütün bileşenleri birbirinden bağımsızdır; her birinin ortalaması 0, varyansı 1'dir. Dağılımın Gauss olması gerekmez; yalnız bu momentler kullanılır.

**Önerme.** 𝔼[*q*ᵀ*k*] = 0 ve Var(*q*ᵀ*k*) = *d*ₖ.

![Türetme kartı: 7. 1/√(dₖ) ölçeğinin türetmesi: Var(qᵀk) = dₖ](gorsel/k1-tur-04.png)

*Türetme kartı: 1/√(dₖ) ölçeğinin türetmesi: Var(qᵀk) = dₖ (adımlar numaralı).*

Kodun 2. bölümü bunu ölçer: *d*ₖ = 4, 16, 64, 256 için Var(*q*ᵀ*k*) değerleri 3,96, 15,98, 64,18, 255,93; ölçekten sonra 0,989 ile 1,003 arası.

**Varsayım ne zaman tutar?** İlklendirmede. Girdinin bileşenleri birim varyanslı ve `W_Q`, `W_K` varyansı 1/*d* olan bir ilklendirmeyle (Aşama 3, Ders 0015) kurulursa, *q* ve *k*'nın bileşenleri yaklaşık birim varyanslıdır. Eğitim ilerledikçe *q* ve *k* ilişkili ve büyük olabilir; ölçek bunu engellemez. Büyük modellerde skorların büyümesi ayrı bir kararsızlık kaynağıdır (Ders 0011, QK-norm). 1/√(*d*ₖ) bir ilklendirme anındaki ölçek ayarıdır.

> **Sonuç: ölçek.** Bağımsız, sıfır ortalamalı, birim varyanslı bileşenlerle Var(*q*ᵀ*k*) = *d*ₖ. √(*d*ₖ)'ya bölünce skor varyansı 1 olur.

#### 8. Ölçeksiz durumda softmax doygunluğu ve gradyanın sönmesi

Makale bunu bir tahmin olarak söyler: büyük *d*ₖ'da iç çarpımlar büyür ve softmax'ı gradyanı çok küçük bölgelere iter (§3.2.1). Burada bunu bir eşitsizlikle kesinleştiriyoruz.

Bir skor satırı *s* ∈ ℝᵀ, *a* = softmax(*s*) olsun. Aşama 3, Ders 0007'den: *J* = ∂*a*/∂*s* = diag(*a*) − *aa*ᵀ, yani *J*ⱼₗ = *a*ⱼ(*δ*ⱼₗ − *a*ₗ). *J* simetriktir. Geri geçişte *s̄* = *J*ᵀ*ā* = *Jā*.

![Türetme kartı: 8. Ölçeksiz durumda softmax doygunluğu ve gradyanın sönmesi](gorsel/k1-tur-05.png)

*Türetme kartı: Ölçeksiz durumda softmax doygunluğu ve gradyanın sönmesi (adımlar numaralı).*

**Ölçek olmadan *a*ₘₐₓ neden 1'e gider?** Ölçeksiz skorların standart sapması √(*d*ₖ)'dır (Bölüm 7). En büyük skor ile ötekiler arasındaki farklar da √(*d*ₖ) ile orantılı büyür. `a_max = 1/(1 + Σ_(l≠max) e^(−(s_max−s_l)))`; farklar büyüdükçe paydadaki üstel terimler sıfıra gider ve *a*ₘₐₓ → 1. Ölçekli skorların standart sapması 1'de sabittir; *a*ₘₐₓ da *d*ₖ'dan bağımsız kalır.

Kodun 3. bölümü (*T* = 32, 200 deneme) bunu ölçer. Ölçeksiz: *d*ₖ = 4'te *a*ₘₐₓ = 0,344, *d*ₖ = 1024'te 0,954; Σ |*J*| ortalaması 1,576'dan 0,132'ye iner. Ölçekli: *a*ₘₐₓ ≈ 0,16 ve Σ |*J*| ≈ 1,85, *d*ₖ ne olursa olsun.

![d_k arttıkça ölçeksiz softmax'ın en büyük ağırlığı 1'e yaklaşır ve Jacobian toplamı düşer; ölçekli durumda ikisi de sabit kalır](gorsel/k1-sek-04.png)

*Şekil 4. Kodun 3. bölümünün çıktısı. Solda satırdaki en büyük ağırlığın ortalaması, sağda Σ |*J*| = 2(1 − Σ *a*²) (log ölçek). Ölçeksiz eğri (mavi) *d*ₖ ile doyar; ölçekli eğri (turuncu) düz kalır.*

> **Sonuç: doygunluk.** `‖J‖_(∞) ≤ 2(1 − a_max)`. Ölçeksiz skorlarda *d*ₖ büyüdükçe *a*ₘₐₓ → 1 ve skora giden gradyan sönür. 1/√(*d*ₖ) bunu önler.

#### 9. Dikkatin geri geçişi

İleri geçiş: *S* = *cQK*ᵀ (*c* = 1/√(*d*ₖ)), `A = softmax_(satır) (S)`, *O* = *AV*. Yukarıdan `Ō = G ∈ ℝ^(T×d_v)` gelir. Sırayla geriye gideriz. Her adımda kullanılan kural: *Y* = *AB* ise *Ā* = *ȲB*ᵀ ve *B̄* = *A*ᵀ*Ȳ* (Aşama 3, Ders 0006).

![Türetme kartı: 9. Dikkatin geri geçişi](gorsel/k1-tur-06.png)

*Türetme kartı: Dikkatin geri geçişi (adımlar numaralı).*

Kodun 5. bölümü bu formülleri merkezi farkla sınar (*T* = 5, *d* = 4, *d*ₖ = 3, *d*ᵥ = 2; *d*ₖ ≠ *d*ᵥ seçildi ki bir transpoz hatası şekil hatası versin). En büyük bağıl hata 1,94×10⁻⁹. 6. bölüm *Q̄*, *K̄*, *V̄*'yi PyTorch autograd ile karşılaştırır.

> **Sonuç: geri geçiş.** *V̄* = *A*ᵀ*G*; *Ā* = *GV*ᵀ; *S̄* = *A*⊙(*Ā* − rowsum(*A*⊙*Ā*)**1**ᵀ); *Q̄* = *c* *S̄K*; *K̄* = *c* *S̄*ᵀ*Q*; *c* = 1/√(*d*ₖ).

#### 10. Hesap ve bellek karmaşıklığı

Çarpma-toplama sayısını say (*B* = 1, tek başlık):

- İzdüşümler: *T*·*d*·(2*d*ₖ + *d*ᵥ).
- *QK*ᵀ: *T*·*T*·*d*ₖ. Softmax: *O*(*T*²). *AV*: *T*·*T*·*d*ᵥ.
- Toplam, *d*ₖ = *d*ᵥ = *d* iken: *O*(*T*²*d* + *Td*²). *T* büyüdükçe *T*²*d* terimi baskın olur. Makalenin Tablo 1'i öz-dikkat için *O*(*n*²·*d*) yazar (§4).

**Bellek.** Geri geçiş *A*'yı ister (Bölüm 9, adım 1 ve 3: *V̄* = *A*ᵀ*G* ve *S̄*). İleri geçişte *T*×*T* matris saklanır: başlık ve batch başına *O*(*T*²). Örnek: *T* = 8192, float32, tek başlık: 8192²·4 bayt = 256 MiB. 12 başlık ve 12 katmanda bu 36 GiB eder. FlashAttention *A*'yı saklamaz; geri geçişte yeniden hesaplar (Ders 0014).

Kodun 8. bölümü *d* = 64 için süreyi ölçer: *T* iki katına çıkınca süre 4,0; 3,4; 4,4 kat artar. Kuramsal oran 4'tür (*T*²). Sapma ölçüm gürültüsü ve işlemci önbelleği etkisidir; süreler her çalıştırmada biraz değişir, ortalama oran 4 civarında kalır. *S*'nin belleği her adımda tam 4 kat artar: 2, 8, 32, 128 MiB.

> **Sonuç: karmaşıklık.** Hesap *O*(*T*²*d*) (izdüşümlerle *O*(*T*²*d* + *Td*²)); bellek *O*(*T*²). Bağlamı iki katına çıkarmak dikkat maliyetini dört katına çıkarır.

#### 11. Konumsuz dikkat permütasyona eşdeğişirdir (ispat)

*π*, {1, …, *T*} üzerinde bir permütasyon olsun. Permütasyon matrisi *P*: `(PX)_(i,:) = X_(π(i),:)`, yani *P* satırları yeniden sıralar. *P* ortogonaldir: *P*ᵀ*P* = *I*. Sağdan *P*ᵀ ile çarpmak sütunları aynı biçimde sıralar: `(MP^T)_ij = M_(iπ(j))`.

**Önerme.** `f(X) = softmax_(satır) (XW_Q (XW_K)^T/√(d_k)) XW_V` için her *P*'de *f*(*PX*) = *P* *f*(*X*). Bu özelliğe permütasyon eşdeğişirliği (permutation equivariance) denir.

![Türetme kartı: 11. Konumsuz dikkat permütasyona eşdeğişirdir (ispat)](gorsel/k1-tur-07.png)

*Türetme kartı: Konumsuz dikkat permütasyona eşdeğişirdir (ispat) (adımlar numaralı).*

**Sonuç.** Girdinin sırasını değiştirmek çıktıyı yalnız aynı biçimde yeniden sıralar. Her konumun çıktı vektörü değişmez. "köpek adamı ısırdı" ile "adamı köpek ısırdı"da (aynı token'lar) "köpek" token'ının çıktısı aynı vektördür. Model, token kümesini görür; sırayı görmez. Aynı token iki yerde geçerse iki konumun çıktısı da birebir aynıdır (Şekil 5b). Bu yüzden konum bilgisi gerekir (Ders 0005). Kodun 7. bölümü: konumsuz max |*f*(*PX*) − *Pf*(*X*)| = 2,7×10⁻¹⁵; her konuma sabit bir vektör eklenince fark 12,00 olur, eşdeğişirlik bozulur. Görü tarafındaki kısa ispat [Aşama 5, Ders 0008](../../asama-5/lessons/0008-oz-dikkat-ve-vit.html)'dedir.

> **Sonuç: permütasyon.** *f*(*PX*) = *Pf*(*X*). Konumsuz dikkat bir "token torbası" görür. Dil modeli için sıra bilgisi ayrıca eklenmelidir.

#### 12. Dikkat ağırlıklarını ısı haritası olarak okuma

*A* matrisi bir ısı haritası olarak çizilir. Okuma kuralları:

- **Satır = sorgu, sütun = anahtar.** Satır *i*, "konum *i* kime bakıyor?" sorusunun cevabıdır. Her satırın toplamı 1'dir.
- **Sütun toplamı serbesttir.** Büyük toplamlı bir sütun, çok konumun baktığı bir token'dır.
- **Keskinlik.** Satırda tek parlak hücre: neredeyse sert seçim. Düzgün satır: ortalama alma. Ölçeksiz büyük *d*ₖ'da satırlar sert çıkar (Şekil 5c); ölçekli hâlde yumuşaktır (Şekil 5d). Kodun 9. bölümünde *d*ₖ = 256 için satır başı en büyük ağırlık ortalaması ölçeksiz 0,874, ölçekli 0,274'tür.
- **Ağırlık ≠ katkı.** *o*ᵢ = Σⱼ *a*ᵢⱼ*v*ⱼ. Katkının büyüklüğü *a*ᵢⱼ‖*v*ⱼ‖'dir. Normu küçük bir değere verilen büyük ağırlık çıktıyı az değiştirir. Isı haritası bir "açıklama" değildir; bir başlığın bir katmandaki karışım ağırlıklarıdır.
- **Maske.** Bu dersteki haritalar tam (çift yönlü) dikkattir. Dil modelinde nedensel maske üst üçgeni sıfırlar (Ders 0004).

![Dört dikkat ısı haritası: elle örnek, tekrar eden token'lar, ölçeksiz ve ölçekli d_k = 256](gorsel/k1-sek-05.png)

*Şekil 5. Kodun 4. ve 9. bölümlerinin çıktısı. (a) Elle örnekteki *A*. (b) Konumsuz dikkat: "a" token'ı 0, 3 ve 7. konumlarda geçer; üç satır birebir aynıdır (fark 0). (c) Ölçeksiz, *d*ₖ = 256: satırlar neredeyse one-hot. (d) Aynı *Q*, *K* ölçekli: ağırlıklar yayılır.*

### Elle örnek: 3 token, *d*ₖ = 2

*T* = 3, *d* = *d*ₖ = *d*ᵥ = 2. Sapma yok. Sayılar küçük tam sayı seçildi:

![Formül: X = \begin{pmatrix}1&0\\0&1\\1&1\end{pmatrix},\quad W_Q = \begin{pmatrix}1&0\\1&1\end{pmatrix},\quad W_K = \begin{pmatrix}0&1\\1&0\end{pmatrix},\quad W_V = \begin{pmatrix}1&0\\0&2\end{pmatrix}](gorsel/k1-form-04.png)

#### İleri geçiş

![Türetme kartı: İleri geçiş](gorsel/k1-tur-08.png)

*Türetme kartı: İleri geçiş (adımlar numaralı).*

#### Geri geçiş

Kayıp *L* = *O*₁₁ + *O*₂₂ olsun. O zaman `G = Ō = [(1, 0); (0, 1); (0, 0)]`. Üçüncü satır kayba girmez.

![Türetme kartı: Geri geçiş](gorsel/k1-tur-09.png)

*Türetme kartı: Geri geçiş (adımlar numaralı).*

Satır 3 kayba girmediği halde `K̄_(3,:)` ve `V̄_(3,:)` sıfır değildir: token 3'ün anahtarı ve değeri, sorgu 1 ve 2'nin çıktısına katkı verir. `Q̄_(3,:)` ise sıfırdır; token 3'ün sorgusu yalnız `O_(3,:)`'ı etkiler. Kodun 4. bölümü bütün bu sayıları verir. Elle hesapta ara sonuçlar dört ondalığa yuvarlandığı için son basamakta 1 birimlik fark çıkabilir (ör. `Q̄_(2,:)`: elle (0,2640, −0,0871), kodda (0,2639, −0,0872)).

### Kod: sıfırdan ve doğrulama

Dosya: `asama-7/kod/0003_dikkat.py`. Çalıştırma: `.venv-gpu\Scripts\python.exe kod\0003_dikkat.py` (bu makinede Python 3.12, NumPy 2.5.4, PyTorch 2.15.0+cu132, Matplotlib 3.11.2; yalnız CPU, birkaç saniye). Tohumlar sabittir. Önce kodun tamamı, sonra satır satır açıklama.

```
"""Ders 0003 — Gömme ve ölçekli nokta çarpımı dikkat.

NumPy ile tek başlı dikkatin ileri ve geri geçişi, sayısal gradyan denetimi,
torch.nn.functional.scaled_dot_product_attention ile karşılaştırma.
Bölümler: (1) gömme = one-hot çarpımı ve gömme gradyanı, (2) Var(q.k) = d_k,
(3) softmax doygunluğu, (4) elle örnek, (5) sayısal gradyan, (6) SDPA,
(7) permütasyon eşdeğişirliği, (8) süre ve bellek, (9) ısı haritaları.
Yalnız CPU. Tohum sabit. Çalıştırma birkaç saniye sürer.
"""
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # ekransız çizim
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

CIKTI = Path(__file__).resolve().parent / "cikti"


def softmax(S):
    """Satır bazlı (son eksen) kararlı softmax: önce satırın en büyüğü çıkarılır."""
    S = S - S.max(axis=-1, keepdims=True)
    E = np.exp(S)
    return E / E.sum(axis=-1, keepdims=True)


def dikkat_ileri(X, Wq, Wk, Wv):
    """X: (T, d). Dönüş: O (T, d_v) ve geri geçiş için önbellek."""
    Q, K, V = X @ Wq, X @ Wk, X @ Wv          # (T, d_k), (T, d_k), (T, d_v)
    c = 1.0 / np.sqrt(Wq.shape[1])            # 1 / sqrt(d_k)
    S = c * (Q @ K.T)                         # (T, T) skor matrisi
    A = softmax(S)                            # (T, T), her satırın toplamı 1
    O = A @ V                                 # (T, d_v)
    return O, (X, Q, K, V, S, A, c)


def dikkat_geri(G, onbellek, Wq, Wk, Wv):
    """G = dL/dO (T, d_v). Dersteki türetmenin birebir kodu."""
    X, Q, K, V, S, A, c = onbellek
    dV = A.T @ G                                          # dL/dV = A^T G
    dA = G @ V.T                                          # dL/dA = G V^T
    dS = A * (dA - (A * dA).sum(axis=-1, keepdims=True))  # satır bazlı softmax VJP
    dQ = c * dS @ K                                       # dL/dQ = c dS K
    dK = c * dS.T @ Q                                     # dL/dK = c dS^T Q
    return {"V": dV, "A": dA, "S": dS, "Q": dQ, "K": dK,
            "Wq": X.T @ dQ, "Wk": X.T @ dK, "Wv": X.T @ dV,
            "X": dQ @ Wq.T + dK @ Wk.T + dV @ Wv.T}       # X üç yoldan kullanılır: toplam


def bolum(baslik):
    print(f"\n=== {baslik} ===")


if __name__ == "__main__":
    np.set_printoptions(precision=4, suppress=True)
    torch.manual_seed(0)
    CIKTI.mkdir(exist_ok=True)

    # ------------------------------------------------------------------
    bolum("1. Gömme: one-hot çarpımı = satır okuma; gradyan yalnız görülen satırlarda")
    rng = np.random.default_rng(0)
    V_boy, d = 10, 4                                   # sözlük boyutu |V| ve gömme boyutu d
    E = rng.normal(size=(V_boy, d))                    # gömme tablosu (|V|, d)
    idx = np.array([3, 1, 3, 7])                       # T = 4 token; 3 iki kez geçiyor
    H = np.eye(V_boy)[idx]                             # one-hot matrisi (T, |V|)
    print("max |H E - E[idx]| =", np.abs(H @ E - E[idx]).max())
    G = rng.normal(size=(len(idx), d))                 # yukarıdan gelen dL/dX (T, d)
    dE = H.T @ G                                       # dL/dE = H^T dL/dX
    print("gradyanı sıfır olmayan satırlar:", np.nonzero(np.abs(dE).sum(axis=1))[0].tolist())
    print("dE[3] - (G[0] + G[2]) en büyük fark:", np.abs(dE[3] - (G[0] + G[2])).max())
    emb = torch.nn.Embedding(V_boy, d, dtype=torch.float64)
    with torch.no_grad():
        emb.weight.copy_(torch.from_numpy(E))
    (emb(torch.from_numpy(idx)) * torch.from_numpy(G)).sum().backward()
    print("nn.Embedding gradyanı ile fark:", np.abs(emb.weight.grad.numpy() - dE).max())

    # ------------------------------------------------------------------
    bolum("2. Var(q.k) = d_k (bağımsız, ortalama 0, varyans 1 bileşenler)")
    rng = np.random.default_rng(1)
    N = 200_000
    for dk in [4, 16, 64, 256]:
        q = rng.normal(size=(N, dk))
        k = rng.normal(size=(N, dk))
        ic = (q * k).sum(axis=1)                       # N tane q.k
        print(f"d_k={dk:4d}: ortalama={ic.mean():+.3f}  Var(q.k)={ic.var():8.2f}  "
              f"Var(q.k/sqrt(d_k))={(ic / np.sqrt(dk)).var():.3f}")

    # ------------------------------------------------------------------
    bolum("3. Softmax doygunluğu: Jacobian'ın mutlak toplamı 2(1 - sum a^2)")
    a = softmax(rng.normal(size=6))
    J = np.diag(a) - np.outer(a, a)                    # softmax Jacobian'ı (Aşama 3, Ders 0007)
    print("özdeşlik denetimi: sum|J| =", round(np.abs(J).sum(), 12),
          " 2(1 - sum a^2) =", round(2 * (1 - (a ** 2).sum()), 12))
    T_d = 32
    dk_list = [4, 16, 64, 256, 1024]
    tablo = {"olceksiz": [], "olcekli": []}
    for dk in dk_list:
        Q = rng.normal(size=(200, T_d, dk))            # 200 deneme, T = 32
        K = rng.normal(size=(200, T_d, dk))
        Sham = Q @ K.transpose(0, 2, 1)                # ölçeksiz skor
        for ad, S in [("olceksiz", Sham), ("olcekli", Sham / np.sqrt(dk))]:
            A = softmax(S)
            amax = A.max(axis=-1).mean()               # satırdaki en büyük ağırlık
            jac = (2 * (1 - (A ** 2).sum(axis=-1))).mean()   # ortalama sum|J|
            tablo[ad].append((amax, jac))
        print(f"d_k={dk:5d}: ölçeksiz max a={tablo['olceksiz'][-1][0]:.3f} sum|J|={tablo['olceksiz'][-1][1]:.4f}"
              f" | ölçekli max a={tablo['olcekli'][-1][0]:.3f} sum|J|={tablo['olcekli'][-1][1]:.4f}")
    fig, eks = plt.subplots(1, 2, figsize=(9, 3.4))
    for ad, etiket in [("olceksiz", "ölçeksiz QKᵀ"), ("olcekli", "ölçekli QKᵀ/√d_k")]:
        eks[0].plot(dk_list, [x[0] for x in tablo[ad]], "o-", label=etiket)
        eks[1].plot(dk_list, [x[1] for x in tablo[ad]], "o-", label=etiket)
    eks[0].set_ylabel("satırdaki en büyük ağırlık (ort.)")
    eks[1].set_ylabel("Σ|J| = 2(1 − Σa²) (ort.)")
    eks[1].set_yscale("log")
    for ax in eks:
        ax.set_xscale("log", base=2)
        ax.set_xlabel("d_k")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle("T = 32, bileşenler N(0, 1): ölçek olmadan softmax doyar")
    fig.tight_layout()
    fig.savefig(CIKTI / "0003_doygunluk.png", dpi=120)
    plt.close(fig)

    # ------------------------------------------------------------------
    bolum("4. Elle örnek: T = 3, d = 2, d_k = d_v = 2")
    X = np.array([[1., 0.], [0., 1.], [1., 1.]])
    Wq = np.array([[1., 0.], [1., 1.]])
    Wk = np.array([[0., 1.], [1., 0.]])
    Wv = np.array([[1., 0.], [0., 2.]])
    O, onb = dikkat_ileri(X, Wq, Wk, Wv)
    _, Q, K, V, S, A, c = onb
    print("Q =\n", Q, "\nK =\n", K, "\nV =\n", V)
    print("Q K^T =\n", Q @ K.T)
    print("S = Q K^T / sqrt(2) =\n", S)
    print("A = softmax(S) =\n", A, "\nsatır toplamları:", A.sum(axis=1))
    print("O = A V =\n", O)
    G = np.array([[1., 0.], [0., 1.], [0., 0.]])       # L = sum(G * O): dL/dO = G
    gr = dikkat_geri(G, onb, Wq, Wk, Wv)
    for ad in ["V", "A", "S", "Q", "K"]:
        print(f"dL/d{ad} =\n", gr[ad])
    print("dL/dS satır toplamlarının en büyük mutlak değeri:", f"{np.abs(gr['S'].sum(axis=1)).max():.1e}")
    A_elle = A.copy()

    # ------------------------------------------------------------------
    bolum("5. Sayısal gradyan denetimi (merkezi fark, h = 1e-6, float64)")
    rng = np.random.default_rng(2)
    T, d, dk, dv = 5, 4, 3, 2                           # d_k != d_v: şekil hatası yakalansın
    par = {"X": rng.normal(size=(T, d)), "Wq": rng.normal(size=(d, dk)),
           "Wk": rng.normal(size=(d, dk)), "Wv": rng.normal(size=(d, dv))}
    G = rng.normal(size=(T, dv))

    def kayip():
        O, _ = dikkat_ileri(par["X"], par["Wq"], par["Wk"], par["Wv"])
        return (G * O).sum()

    _, onb = dikkat_ileri(par["X"], par["Wq"], par["Wk"], par["Wv"])
    analitik = dikkat_geri(G, onb, par["Wq"], par["Wk"], par["Wv"])
    h, en_kotu = 1e-6, 0.0
    for ad, P in par.items():
        sayisal = np.zeros_like(P)
        for i in np.ndindex(P.shape):
            eski = P[i]
            P[i] = eski + h; Lp = kayip()
            P[i] = eski - h; Lm = kayip()
            P[i] = eski
            sayisal[i] = (Lp - Lm) / (2 * h)
        bag = np.abs(analitik[ad] - sayisal).max() / np.abs(sayisal).max()
        en_kotu = max(en_kotu, bag)
        print(f"{ad:3s} şekil={P.shape}  bağıl hata={bag:.2e}")
    print(f"en büyük bağıl hata {en_kotu:.2e} < 1e-7:", "GEÇTİ" if en_kotu < 1e-7 else "KALDI")

    # ------------------------------------------------------------------
    bolum("6. torch scaled_dot_product_attention ile karşılaştırma")
    _, Qn, Kn, Vn, _, An, _ = onb
    for tur, esik in [(torch.float64, 1e-12), (torch.float32, 1e-5)]:
        Qt, Kt, Vt = (torch.tensor(M, dtype=tur).view(1, 1, *M.shape).requires_grad_() for M in (Qn, Kn, Vn))
        Ot = F.scaled_dot_product_attention(Qt, Kt, Vt)   # varsayılan ölçek 1/sqrt(d_k)
        (Ot * torch.tensor(G, dtype=tur).view(1, 1, T, dv)).sum().backward()
        On, _ = dikkat_ileri(par["X"], par["Wq"], par["Wk"], par["Wv"])
        farklar = [np.abs(Ot.detach().numpy()[0, 0] - On).max(),
                   np.abs(Qt.grad.numpy()[0, 0] - analitik["Q"]).max(),
                   np.abs(Kt.grad.numpy()[0, 0] - analitik["K"]).max(),
                   np.abs(Vt.grad.numpy()[0, 0] - analitik["V"]).max()]
        print(f"{str(tur):14s} O={farklar[0]:.1e} dQ={farklar[1]:.1e} dK={farklar[2]:.1e} "
              f"dV={farklar[3]:.1e}  eşik {esik:.0e}:", "GEÇTİ" if max(farklar) < esik else "KALDI")

    # ------------------------------------------------------------------
    bolum("7. Permütasyon eşdeğişirliği: f(PX) = P f(X)")
    rng = np.random.default_rng(3)
    T, d = 6, 8
    X = rng.normal(size=(T, d))
    Wq, Wk, Wv = (rng.normal(size=(d, d)) for _ in range(3))
    P = np.eye(T)[rng.permutation(T)]                   # permütasyon matrisi
    f = lambda Z: dikkat_ileri(Z, Wq, Wk, Wv)[0]
    print("konumsuz:  max|f(PX) - P f(X)| =", f"{np.abs(f(P @ X) - P @ f(X)).max():.1e}")
    konum = rng.normal(size=(T, d))                     # her konuma sabit bir vektör
    print("konumlu:   max|f(PX + C) - P f(X + C)| =",
          f"{np.abs(f(P @ X + konum) - P @ f(X + konum)).max():.2f}")

    # ------------------------------------------------------------------
    bolum("8. Süre ve bellek: T iki katına çıkınca")
    rng = np.random.default_rng(4)
    d = dk = 64
    Wq, Wk, Wv = (rng.normal(size=(d, dk)) / np.sqrt(d) for _ in range(3))
    onceki = None
    for T in [512, 1024, 2048, 4096]:
        X = rng.normal(size=(T, d))
        sureler = []
        for _ in range(5):
            t0 = time.perf_counter()
            dikkat_ileri(X, Wq, Wk, Wv)
            sureler.append(time.perf_counter() - t0)
        s = min(sureler)
        oran = "" if onceki is None else f"  oran={s / onceki:.1f}"
        print(f"T={T:5d}: süre={s * 1e3:8.2f} ms  S matrisi={T * T * 8 / 2**20:6.0f} MiB (float64){oran}")
        onceki = s

    # ------------------------------------------------------------------
    bolum("9. Isı haritaları")
    rng = np.random.default_rng(5)
    tokenlar = ["a", "b", "c", "a", "b", "c", "d", "a"]  # tekrar eden token'lar, konum yok
    sozluk = {t: rng.normal(size=16) for t in "abcd"}
    X = np.stack([sozluk[t] for t in tokenlar])
    Wq, Wk = rng.normal(size=(16, 16)) / 4, rng.normal(size=(16, 16)) / 4
    A_tekrar = dikkat_ileri(X, Wq, Wk, np.eye(16))[1][5]
    ayni = [i for i, t in enumerate(tokenlar) if t == "a"]
    print("aynı token 'a' (konum", ayni, ") satırları arasındaki en büyük fark:",
          f"{np.abs(A_tekrar[ayni] - A_tekrar[ayni[0]]).max():.1e}")
    T, dk = 10, 256
    Q, K = rng.normal(size=(T, dk)), rng.normal(size=(T, dk))
    A_ham, A_olc = softmax(Q @ K.T), softmax(Q @ K.T / np.sqrt(dk))
    print(f"d_k=256, T=10: ölçeksiz satır başı en büyük ağırlık ort.={A_ham.max(1).mean():.3f}, "
          f"ölçekli={A_olc.max(1).mean():.3f}")
    fig, eks = plt.subplots(2, 2, figsize=(9, 8.2))
    paneller = [(A_elle, ["x1", "x2", "x3"], "(a) elle örnek, d_k = 2"),
                (A_tekrar, tokenlar, "(b) konumsuz: aynı token, aynı satır"),
                (A_ham, list(range(T)), "(c) ölçeksiz, d_k = 256"),
                (A_olc, list(range(T)), "(d) ölçekli, d_k = 256")]
    for ax, (M, et, bas) in zip(eks.ravel(), paneller):
        im = ax.imshow(M, cmap="viridis", vmin=0, vmax=1)
        ax.set_xticks(range(len(et)), et)
        ax.set_yticks(range(len(et)), et)
        ax.set_xlabel("anahtar j (bakılan token)")
        ax.set_ylabel("sorgu i (bakan token)")
        ax.set_title(bas, fontsize=10)
        if M.shape[0] <= 3:
            for i in range(3):
                for j in range(3):
                    ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center", color="w" if M[i, j] < 0.6 else "k")
    fig.colorbar(im, ax=eks, shrink=0.6, label="ağırlık a_ij (satır toplamı 1)")
    fig.savefig(CIKTI / "0003_isi_haritalari.png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    print("PNG yazıldı: 0003_doygunluk.png, 0003_isi_haritalari.png")
```

#### Açıklama

- **`softmax`.** `S.max(axis=-1, keepdims=True)` her satırın en büyüğünü (*T*, 1) şeklinde verir; çıkarma broadcast ile her satıra uygulanır. `np.exp` eleman bazlıdır. Bölme yine satır toplamıyla yapılır. `axis=-1` son eksendir; 3 boyutlu tensörde de (batch) satır bazlı çalışır.
- **`dikkat_ileri`.** Bölüm 5 ve 6'nın birebir kodu. `c` değeri `Wq.shape[1]`'den, yani *d*ₖ'dan hesaplanır; *d*'den değil. Önbellek geri geçiş için *X*, *Q*, *K*, *V*, *S*, *A*, *c*'yi tutar. Geri geçiş *S*'yi kullanmaz; yalnız *A* yeter.
- **`dikkat_geri`.** Bölüm 9'un 1, 2, 3, 6 ve 7. adımları sırasıyla (adım 4'teki kısayol burada kullanılmaz). `(A * dA).sum(axis=-1, keepdims=True)` rowsum(*A*⊙*Ā*)'dır; (*T*, 1) şekli çıkarmada her sütuna yayılır. `"X"` anahtarındaki toplam, *X*'in üç yoldan kullanılmasının sonucudur.
- **1. bölüm.** `np.eye(V_boy)[idx]` birim matrisin satırlarını seçerek one-hot matrisi *H* kurar. `H.T @ G` *Ē* = *H*ᵀ*X̄*'tir. `np.nonzero(...)` gradyanı sıfır olmayan satırları listeler. Son satırlar aynı tabloyu `nn.Embedding`'e kopyalar, aynı kaybı (Σ *G*⊙*X*) geri yayar ve gradyanı karşılaştırır.
- **2. bölüm.** 200 000 bağımsız (*q*, *k*) çifti. `(q * k).sum(axis=1)` her çiftin iç çarpımıdır. `ic.var()` örneklem varyansıdır; Bölüm 7'ye göre *d*ₖ çıkmalıdır.
- **3. bölüm.** İlk satırlar Σ |*J*| = 2(1 − Σ *a*²) özdeşliğini bir örnekte denetler. Sonra *T* = 32, her *d*ₖ için 200 deneme kurulur. `Q @ K.transpose(0, 2, 1)` batch'li *QK*ᵀ'dir: (200, 32, *d*ₖ)×(200, *d*ₖ, 32). Her satır için *a*ₘₐₓ ve 2(1 − Σ *a*²) ortalanır. Grafik Şekil 4'tür.
- **4. bölüm.** Elle örneğin sayıları. *G* seçimi *L* = *O*₁₁ + *O*₂₂ kaybına karşılık gelir.
- **5. bölüm.** Merkezi fark: (*L*(*θ* + *h*) − *L*(*θ* − *h*))/(2*h*); hatası *O*(*h*²)'dir. Buradaki *h* sonlu fark adımıdır (10⁻⁶); başlık sayısı değildir. Her parametre elemanı tek tek oynatılır ve geri konur. Bağıl hata: en büyük mutlak fark bölü sayısal gradyanın en büyük mutlak değeri. Kayıp *L* = Σ *G*⊙*O*, böylece *Ō* = *G* olur. Eşik 10⁻⁷ çıktıda görünür.
- **6. bölüm.** `F.scaled_dot_product_attention` varsayılan ölçek olarak 1/√(*d*ₖ) kullanır (son eksenin boyu). Girdiler (1, 1, *T*, *d*) şekline getirilir: batch ve başlık ekseni. Aynı kayıp geri yayılır; `Qt.grad` bizim *Q̄* ile karşılaştırılır. float64'te eşik 10⁻¹², float32'de 10⁻⁵.
- **7. bölüm.** `np.eye(T)[rng.permutation(T)]` bir permütasyon matrisidir. İkinci satır her konuma ayrı bir sabit vektör (`konum`) ekler; bu, konum kodlamasının en kaba biçimidir.
- **8. bölüm.** Her *T* için beş ölçümün en küçüğü alınır (ısınma ve gürültü etkisini azaltır). *S*'nin belleği *T*²·8 bayttır (float64).
- **9. bölüm.** Dört ısı haritası (Şekil 5). Tekrar eden token'lar için `W_V = I` verilir; yalnız *A* çizilir.

Gerçek çıktı (yukarıdaki dosyanın bu makinedeki son çalıştırması):

```
=== 1. Gömme: one-hot çarpımı = satır okuma; gradyan yalnız görülen satırlarda ===
max |H E - E[idx]| = 0.0
gradyanı sıfır olmayan satırlar: [1, 3, 7]
dE[3] - (G[0] + G[2]) en büyük fark: 0.0
nn.Embedding gradyanı ile fark: 0.0

=== 2. Var(q.k) = d_k (bağımsız, ortalama 0, varyans 1 bileşenler) ===
d_k=   4: ortalama=-0.004  Var(q.k)=    3.96  Var(q.k/sqrt(d_k))=0.989
d_k=  16: ortalama=-0.015  Var(q.k)=   15.98  Var(q.k/sqrt(d_k))=0.999
d_k=  64: ortalama=-0.016  Var(q.k)=   64.18  Var(q.k/sqrt(d_k))=1.003
d_k= 256: ortalama=+0.013  Var(q.k)=  255.93  Var(q.k/sqrt(d_k))=1.000

=== 3. Softmax doygunluğu: Jacobian'ın mutlak toplamı 2(1 - sum a^2) ===
özdeşlik denetimi: sum|J| = 1.6395833711  2(1 - sum a^2) = 1.6395833711
d_k=    4: ölçeksiz max a=0.344 sum|J|=1.5759 | ölçekli max a=0.159 sum|J|=1.8485
d_k=   16: ölçeksiz max a=0.627 sum|J|=1.0001 | ölçekli max a=0.161 sum|J|=1.8549
d_k=   64: ölçeksiz max a=0.818 sum|J|=0.5127 | ölçekli max a=0.164 sum|J|=1.8539
d_k=  256: ölçeksiz max a=0.912 sum|J|=0.2510 | ölçekli max a=0.165 sum|J|=1.8538
d_k= 1024: ölçeksiz max a=0.954 sum|J|=0.1319 | ölçekli max a=0.164 sum|J|=1.8549

=== 4. Elle örnek: T = 3, d = 2, d_k = d_v = 2 ===
Q =
 [[1. 0.]
 [1. 1.]
 [2. 1.]] 
K =
 [[0. 1.]
 [1. 0.]
 [1. 1.]] 
V =
 [[1. 0.]
 [0. 2.]
 [1. 2.]]
Q K^T =
 [[0. 1. 1.]
 [1. 1. 2.]
 [1. 2. 3.]]
S = Q K^T / sqrt(2) =
 [[0.     0.7071 0.7071]
 [0.7071 0.7071 1.4142]
 [0.7071 1.4142 2.1213]]
A = softmax(S) =
 [[0.1978 0.4011 0.4011]
 [0.2483 0.2483 0.5035]
 [0.14   0.284  0.576 ]] 
satır toplamları: [1. 1. 1.]
O = A V =
 [[0.5989 1.6044]
 [0.7517 1.5035]
 [0.716  1.7199]]
dL/dV =
 [[0.1978 0.2483]
 [0.4011 0.2483]
 [0.4011 0.5035]]
dL/dA =
 [[1. 0. 1.]
 [0. 2. 2.]
 [0. 0. 0.]]
dL/dS =
 [[ 0.0793 -0.2402  0.1609]
 [-0.3732  0.1233  0.25  ]
 [ 0.      0.      0.    ]]
dL/dQ =
 [[-0.0561  0.1699]
 [ 0.2639 -0.0872]
 [ 0.      0.    ]]
dL/dK =
 [[-0.2078 -0.2639]
 [-0.0827  0.0872]
 [ 0.2905  0.1768]]
dL/dS satır toplamlarının en büyük mutlak değeri: 5.6e-17

=== 5. Sayısal gradyan denetimi (merkezi fark, h = 1e-6, float64) ===
X   şekil=(5, 4)  bağıl hata=1.56e-10
Wq  şekil=(4, 3)  bağıl hata=1.94e-09
Wk  şekil=(4, 3)  bağıl hata=1.66e-09
Wv  şekil=(4, 2)  bağıl hata=8.66e-11
en büyük bağıl hata 1.94e-09 < 1e-7: GEÇTİ

=== 6. torch scaled_dot_product_attention ile karşılaştırma ===
torch.float64  O=4.4e-16 dQ=1.0e-15 dK=7.1e-16 dV=2.2e-16  eşik 1e-12: GEÇTİ
torch.float32  O=2.9e-07 dQ=1.8e-07 dK=2.0e-07 dV=1.8e-07  eşik 1e-05: GEÇTİ

=== 7. Permütasyon eşdeğişirliği: f(PX) = P f(X) ===
konumsuz:  max|f(PX) - P f(X)| = 2.7e-15
konumlu:   max|f(PX + C) - P f(X + C)| = 12.00

=== 8. Süre ve bellek: T iki katına çıkınca ===
T=  512: süre=    4.15 ms  S matrisi=     2 MiB (float64)
T= 1024: süre=   16.43 ms  S matrisi=     8 MiB (float64)  oran=4.0
T= 2048: süre=   56.54 ms  S matrisi=    32 MiB (float64)  oran=3.4
T= 4096: süre=  250.25 ms  S matrisi=   128 MiB (float64)  oran=4.4

=== 9. Isı haritaları ===
aynı token 'a' (konum [0, 3, 7] ) satırları arasındaki en büyük fark: 0.0e+00
d_k=256, T=10: ölçeksiz satır başı en büyük ağırlık ort.=0.874, ölçekli=0.274
PNG yazıldı: 0003_doygunluk.png, 0003_isi_haritalari.png
```

#### Çıktıyı okuma

- **1. bölüm:** tablo okuma = one-hot çarpımı (fark 0). Gradyan yalnız 1, 3, 7. satırlarda; 3. satır iki gradyanın toplamı. `nn.Embedding` aynı sonucu verir.
- **2. bölüm:** Var(*q*ᵀ*k*) ≈ *d*ₖ; ölçekli varyans ≈ 1. Bölüm 7'nin önermesi.
- **3. bölüm:** ölçeksizde *a*ₘₐₓ 0,344'ten 0,954'e çıkar, Σ |*J*| 1,576'dan 0,132'ye düşer. Ölçeklide ikisi de sabit. Bölüm 8'in sonucu.
- **4. bölüm:** elle örnekteki bütün ara sonuçlar. *S̄*'nin satır toplamları 10⁻¹⁷ mertebesinde: sıfır.
- **5. bölüm:** dört parametrenin hepsinde bağıl hata 10⁻⁹ mertebesinde, eşik 10⁻⁷ altında: GEÇTİ. Bölüm 9'un formülleri doğru.
- **6. bölüm:** PyTorch ile fark float64'te 10⁻¹⁵, float32'de 10⁻⁷ mertebesinde: iki eşik de geçildi.
- **7. bölüm:** konumsuz dikkatte eşdeğişirlik makine duyarlığında; konum eklenince bozulur.
- **8. bölüm:** *T* iki kat → süre yaklaşık 4 kat, bellek tam 4 kat.
- **9. bölüm:** aynı token'ın satırları özdeş (fark 0). *d*ₖ = 256'da ölçeksiz satırlar sert (0,874), ölçekli satırlar yumuşak (0,274).

### Sık yapılan hatalar

**Hata 1: softmax'ı yanlış eksende almak.** Belirti: `A.sum(-1)` 1 değil; model eğitilir ama kötü öğrenir. Neden: `softmax(S, dim=0)` sütunları normalleştirir; her anahtar kendi sorgularına dağılır. Düzeltme: skor `(…, T_q, T_k)` şeklinde ise softmax son eksende (`dim=-1`) alınır. Test: `torch.allclose(A.sum(-1), torch.ones(...))`.

**Hata 2: ölçeği yanlış ya da iki kez uygulamak.** Belirti: dikkat çok keskin ya da çok düz; çıktı `scaled_dot_product_attention` ile tutmaz. Neden: √(*d*ₖ) yerine √*d* (model boyutu) ile bölmek; ya da *Q*'yu elle 1/√(*d*ₖ) ile çarpıp SDPA'ya vermek. SDPA varsayılan olarak bir kez daha böler. Düzeltme: ölçeği bir yerde uygula; elle ölçeklediysen SDPA'ya `scale=1.0` ver.

**Hata 3: kararsız softmax.** Belirti: büyük skorlarda `inf` ve `nan`. Neden: *e*¹⁰⁰⁰ float64'te bile taşar. Düzeltme: her satırdan en büyük değeri çıkar (Bölüm 6). Kendi çekirdeğini yazarken de aynı kural geçerlidir.

**Hata 4: gömme gradyanını tekrarlı indekste kaybetmek.** Belirti: elle yazılan gömme geri geçişi sayısal gradyanla tutmaz; yalnız tekrar eden token'larda fark çıkar. Neden: NumPy'da `dE[idx] += G` tekrarlı indekste toplamaz; son yazılan kazanır. Düzeltme: `np.add.at(dE, idx, G)` ya da `H.T @ G`; PyTorch'ta `index_add_`.

**Hata 5: ısı haritasını açıklama sanmak.** Belirti: "model bu kelimeye baktığı için bu kararı verdi" gibi yorumlar. Neden: katkı *a*ᵢⱼ‖*v*ⱼ‖'dir; ayrıca çok başlık ve çok katman vardır, artık bağlantı da bilgiyi taşır. Düzeltme: ağırlığı bir başlığın karışım oranı olarak oku; nedensel iddia için müdahale deneyi yap (Ders 0033).

**Hata 6: konum bilgisini unutmak.** Belirti: model sıraya duyarsız; "köpek adamı ısırdı" ile "adamı köpek ısırdı" aynı çıktıyı verir. Neden: konumsuz dikkat permütasyona eşdeğişirdir (Bölüm 11). Düzeltme: konum kodlaması ekle (Ders 0005).

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** *q*, *k* ∈ ℝ⁶⁴; bileşenler bağımsız, ortalama 0, varyans 1. Ölçeksiz skor *q*ᵀ*k*'nın standart sapması yaklaşık kaçtır?

a) 64

b) 8

c) 1

d) √8 ≈ 2,83

**Soru 2.** Dizi [5, 2, 5], düz SGD. Gömme tablosunda hangi satırlar güncellenir ve 5. satırın gradyanı nedir?

a) Bütün satırlar; görülmeyen satırlar ortalama gradyanı alır

b) 2 ve 5; 5. satır yalnız son geçişin gradyanını alır

c) 2 ve 5; 5. satır iki gradyanın ortalamasını alır

d) 2 ve 5; 5. satır iki gradyanın toplamını alır

**Soru 3.** *S̄* = ∂*L*/∂*S*'nin her satırının toplamı neden sıfırdır?

a) Satırdaki bütün skorlara aynı sabit eklenince softmax değişmez

b) *A*'nın sütun toplamları 1 olduğu için

c) 1/√(*d*ₖ) ölçeği varyansı 1 yaptığı için

d) *G*'nin satır toplamları her zaman sıfır olduğu için

**Soru 4.** Bağlam *T* = 2048'den *T* = 8192'ye çıkıyor. Tek başlığın *A* matrisi için bellek kaç katına çıkar?

a) 4 katına

b) 8 katına

c) 16 katına

d) 2 katına

**Soru 5.** Konum bilgisi olmayan tek bir öz-dikkat katmanına "köpek adamı ısırdı" ve "adamı köpek ısırdı" (aynı token'lar) veriliyor. "köpek" token'ının çıktı vektörü için ne doğrudur?

a) İki cümlede birebir aynıdır; yalnız dizideki yeri değişir

b) İki cümlede farklıdır, çünkü komşuları farklıdır

c) Yalnız 1/√(*d*ₖ) ölçeği kullanılırsa aynıdır

d) Dikkat ağırlıklarının hepsi eşit olur

### Kendin yap

1. **Kaynağa bakmadan yaz.** `dikkat_ileri` ve `dikkat_geri`'yi kâğıttaki formüllerden yeniden yaz. Batch ekseni ekle: *X* ∈ ℝᴮˣᵀˣᵈ. Test: sayısal gradyanla bağıl hata 10⁻⁷ altında; `scaled_dot_product_attention` ile float64 farkı 10⁻¹² altında. **Cevap:** İki şey değişir: transpozlar ve parametre gradyanlarında batch toplamı. Transpozlar: *K*ᵀ yerine `K.transpose(0, 2, 1)` (ya da `np.swapaxes(K, -1, -2)`), *A*ᵀ yerine `A.transpose(0, 2, 1)`. `@` işleci baştaki eksenleri batch olarak işler. `softmax` zaten `axis=-1` ile çalışır. Parametre gradyanları batch üzerinden toplanır: `W̄_Q = Σ_b X_b^T Q̄_b`, yani `np.einsum("btd,btk->dk", X, dQ)`. Toplamı unutursan şekil (*B*, *d*, *d*ₖ) çıkar ve parametreyle uyuşmaz.
2. **Bozup ölç.** Kodun 1. bölümünde `dE = H.T @ G` yerine `dE = np.zeros_like(E); dE[idx] += G` yaz. Hangi satır yanlış çıkar ve neye eşit olur? Sonra `np.add.at` ile düzelt. **Cevap:** Yalnız 3. satır yanlış çıkar, çünkü yalnız token 3 tekrar eder. `dE[idx] += G`, `dE[idx] = dE[idx] + G` anlamına gelir. Sağ taraf dört satırlık bir dizidir; atamada 3. satıra iki kez yazılır ve son yazılan kalır. Sonuç `Ē_(3,:) = X̄_(2,:)` olur; doğrusu `X̄_(0,:) + X̄_(2,:)`'dır. `np.add.at(dE, idx, G)` tamponsuz toplar ve doğru sonucu verir. Bu makinede küçük bir denemeyle denetlendi: *G* satırları (0, 1), (2, 3), (4, 5), (6, 7) iken hatalı yol (4, 5), `np.add.at` (4, 6) verdi.
3. **Kâğıtta ispatla.** (a) rowsum(*A*⊙*Ā*) = rowsum(*G*⊙*O*) eşitliğini indislerle göster. (b) Elle örnekte *L* = *O*₃₁ seç (*G*'nin yalnız (3, 1) elemanı 1). `S̄_(3,:)`'ü hesapla ve satır toplamının 0 olduğunu denetle. **Cevap:** (a) Σₗ *A*ᵢₗ*Ā*ᵢₗ = Σₗ *A*ᵢₗ Σₘ *G*ᵢₘ*V*ₗₘ. Toplamların sırasını değiştir: Σₘ *G*ᵢₘ Σₗ *A*ᵢₗ*V*ₗₘ = Σₘ *G*ᵢₘ*O*ᵢₘ. (b) `Ā_(3,:) = (V_11, V_21, V_31) = (1, 0, 1)`. Σₗ *A*₃ₗ*Ā*₃ₗ = 0,1400 + 0,5760 = 0,7160 = *O*₃₁. `S̄_(3,:) = (0,1400·0,2840, 0,2840·(−0,7160), 0,5760·0,2840) = (0,0398, −0,2033, 0,1636)`. Toplam 0,0398 − 0,2033 + 0,1636 = 0,0001 ≈ 0 (dört ondalık yuvarlama farkı).

**Medium yazısı fikri.** Başlık: "Dikkat neden √(*d*ₖ)'ya böler? Bir varyans hesabı ve bir Jacobian sınırı". Şekil fikirleri: (1) Şekil 2 gibi şekilli akış şeması; (2) Şekil 4'teki doygunluk eğrileri; (3) Şekil 5'teki ölçeksiz ve ölçekli ısı haritaları yan yana.

## Konu 2: Çok başlı dikkat ve maskeleme

### Önce hatırla

Önceki derslerden üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 7.2, Konu 1).** Skorları neden √(*d*ₖ)'ye böleriz?

**Soru 2 (Ders 7.2, Konu 1).** Konumsuz öz-dikkat bir permütasyona nasıl tepki verir?

**Soru 3 (Ders 7.1, Konu 1).** Bir dizinin olasılığını otoregresif olarak nasıl yazarız?

### Neden gerekli

Ders 7.2, Konu 1'deki dikkat her konumda *bir* olasılık dağılımı üretir. Çıktının bütün boyutları bu tek dağılımla karışır. Oysa bir token aynı anda birkaç şeye bakmak ister: öznesine, bir önceki kelimeye, açılan paranteze. Çok başlı dikkat (multi-head attention) bu ihtiyacı karşılar. Her başlık kendi alt uzayında kendi dağılımını kurar.

Dil modeli bir de geleceği görmemelidir. Eğitimde bütün dizi elimizdedir. Maske olmazsa model sonraki token'ı girdiden kopyalamayı öğrenir; eğitim kaybı düşer, ama üretimde işe yaramaz. Nedensel maske (causal mask) bunu engeller. Aynı maske eğitimi hızlandırır: tek ileri geçişte *T* tahmin yapılır.

Gerçek batch'lerde diziler farklı uzunluktadır. Dolgu (padding) ve paketleme (packing) gerekir. Her biri kendi maskesini ister. Maske yanlışsa iki tür hata çıkar: sessiz sızıntı (model hile yapar, kayıp şüpheli biçimde iyi görünür) ya da NaN (eğitim çöker). Bu ders iki hatayı da üretir, ölçer ve düzeltir.

**Kapsam.** Görü tarafı (ViT'de çok başlı dikkat, yama belirteçleri) [Aşama 5, Ders 0008](../../asama-5/lessons/0008-oz-dikkat-ve-vit.html)'dedir. Burada dil modeli tarafı ve maskeleme anlatılır. Konum bilgisi Ders 7.2, Konu 3'te, dikkatin bellek verimli hesabı Ders 7.5'te gelir.

### Sezgi

Bir cümle düşün: "Kedi, dün aldığım mamayı yedi." "yedi" token'ı iki bilgi ister: kim yedi (kedi) ve ne yedi (mama). Tek başlık bunu tek bir karışımla yapmak zorundadır: 0,5 kedi + 0,5 mama gibi. Bu karışım ne özneyi ne nesneyi temiz taşır. İki başlık işi böler. Birinci başlık kendi alt uzayında "kedi"ye, ikinci başlık kendi alt uzayında "mama"ya bakar. Çıkış izdüşümü `W_O` iki sonucu birleştirir.

Başlık sayısını artırmak hesabı büyütmez. *d* boyutlu izdüşüm *h* parçaya bölünür. Her başlık *d*ₖ = *d*/*h* boyutta çalışır. Şekil 1 bu bölmenin tensör şekillerini gösterir: bölme yalnız bir `view` ve bir `transpose`'tur.

![Çok başlı dikkatte tensör şekillerinin akışı](gorsel/k2-sek-01.png)

*Şekil 1. Çok başlı dikkatin tensör şekilleri. Üst satır: izdüşüm ve başlıklara bölme. Alt satır: skor, maske ve softmax, değerlerle çarpım, başlıkları birleştirme. En alttaki şerit *d* sütununun *h* başlığa nasıl paylaştırıldığını gösterir.*

İkinci sezgi maske içindir. Skor matrisinin *i*. satırı "*i*. token kime bakıyor" sorusunun cevabıdır. Dil modelinde *i*. token yalnız kendine ve soluna bakabilir. Sağ üst üçgene −∞ yazarız. Softmax `e^(−∞) = 0` verir. Gelecek token'ın ağırlığı tam olarak sıfır olur (Şekil 2). Böylece *t*. konumun çıktısı *x*ₜ₊₁'i tahmin etmek için meşru bir girdi olur.

![Nedensel maske matrisi ve öğretmen zorlaması](gorsel/k2-sek-02.png)

*Şekil 2. Solda nedensel maske: *T* = 4 için skor matrisi. Mavi hücreler kalır, turuncu hücrelere −∞ yazılır. Sağda öğretmen zorlaması: girdi bir konum kaydırılmış hedefle eşlenir; maske sayesinde dört tahmin tek geçişte ve sızıntısız yapılır.*

### Matematik: adım adım

**Gösterim.** *T* dizi uzunluğu, *d* model boyutu, *h* başlık sayısı, *d*ₖ = *d*/*h* başlık boyutu, *B* batch boyutu. *X* ∈ ℝᵀˣᵈ: satırları token temsilleri `x_1, …, x_T` (satır vektörü). Dikkat makalenin denklem (1)'i (Vaswani ve ark., §3.2.1): Attention(*Q*, *K*, *V*) = softmax(*QK*ᵀ/√(*d*ₖ)) *V*. Softmax satır bazındadır. *L* kayıp için ayrılmıştır; maske için Λ kullanılır.

#### 1. Tek başlığın sınırı

Tek başlıkta *i*. konumun çıktısı (çıkış izdüşümünden önce) şudur:

![Formül: z_i = \sum_{j=1}^{T} a_{ij}\, v_j, \qquad a_{ij} \ge 0, \qquad \sum_{j=1}^{T} a_{ij} = 1.](gorsel/k2-form-01.png)

![Türetme kartı: 1. Tek başlığın sınırı](gorsel/k2-tur-01.png)

*Türetme kartı: Tek başlığın sınırı (adımlar numaralı).*

Not: `W_O` öğrenilebilir olduğu için bu tek örneği bir ölçekleme de kurtarabilir. Asıl kısıt şudur: tek başlık, girdiye bağlı olarak *farklı alt uzaylar için farklı token* seçemez. Makale bunu tek cümleyle söyler: tek başlıkta ortalama alma bunu engeller (Vaswani ve ark., §3.2.2). Elle örnekte bu farkı sayılarla göreceğiz.

> **Sonuç: tek başlığın sınırı.** Tek başlıkta her konumun çıktısı değer vektörlerinin tek bir dışbükey birleşimidir. Bütün boyutlar aynı karışımı kullanır.

#### 2. Çok başlı dikkatin tanımı

Vaswani ve ark. §3.2.2 (numarasız denklem; SLP3 §7.1, denklem (7.15)-(7.19) aynı tanımı tek konum için yazar):

![Formül: \mathrm{head}_i = \mathrm{Attention}\big(XW_Q^{i},\ XW_K^{i},\ XW_V^{i}\big), \qquad i = 1,\dots,h](gorsel/k2-form-02.png)

![Formül: \mathrm{MultiHead}(X) = \mathrm{Concat}(\mathrm{head}_1,\dots,\mathrm{head}_h)\,W_O](gorsel/k2-form-03.png)

Şekiller: `W_Q^i, W_K^i ∈ ℝ^(d×d_k)`, `W_V^i ∈ ℝ^(d×d_v)`, `W_O ∈ ℝ^(hd_v×d)`. Makale *d*ₖ = *d*ᵥ = *d*/*h* seçer (*d* = 512, *h* = 8, *d*ₖ = 64). Bu derste de *d*ᵥ = *d*ₖ = *d*/*h*.

![Türetme kartı: 2. Çok başlı dikkatin tanımı](gorsel/k2-tur-02.png)

*Türetme kartı: Çok başlı dikkatin tanımı (adımlar numaralı).*

#### 3. Tek matris çarpımıyla hesap: blok matris eşdeğerliği

Amaç: *h* ayrı izdüşümü tek bir *d*×*d* matrisle yapmak. Kural: blok matris çarpımı. *X*[*A*₁ *A*₂] = [*XA*₁ *XA*₂] (sütun blokları ayrı ayrı çarpılır).

![Türetme kartı: 3. Tek matris çarpımıyla hesap: blok matris eşdeğerliği](gorsel/k2-tur-03.png)

*Türetme kartı: Tek matris çarpımıyla hesap: blok matris eşdeğerliği (adımlar numaralı).*

**Bellek düzeni.** PyTorch tensörü satır öncelikli (row-major) saklar. (*B*, *T*, *d*) tensöründe son eksen bitişiktir. Sütun indisi *c* ile başlık indisi *i* ve başlık içi indis *r* arasında *c* = *i* *d*ₖ + *r* (0'dan sayarak) bağı vardır. `view(B, T, h, d_k)` tam bu bölmeyi yapar: veri taşınmaz, yalnız indis yorumu değişir. Sonra `transpose(1, 2)` şekli (*B*, *h*, *T*, *d*ₖ) yapar. Artık `@` işlemi son iki eksende matris çarpımı yapar ve önceki (*B*, *h*) eksenlerinde toplu (batched) çalışır. Bütün başlıklar tek çağrıda hesaplanır.

Geri dönüşte sıra terstir: `transpose(1, 2)` (*B*, *T*, *h*, *d*ₖ) verir. Bu görünüm bellekte bitişik değildir; `view` bitişik bellek ister. Önce `contiguous()` (kopya) gerekir, sonra `view(B, T, d)`. `reshape` bu iki adımı gerektiğinde kendisi yapar.

> **Sonuç: tek çarpım.** *h* başlığın izdüşümü tek *d*×*d* çarpımdır; başlıklara bölme `view` + `transpose`, birleştirme `transpose` + `contiguous` + `view`'dur. `Concat(head_i)W_O = Σ_i head_i W_O^i`.

#### 4. Parametre sayısı 4*d*² ve başlık sayısından bağımsızlığı

![Türetme kartı: 4. Parametre sayısı 4d² ve başlık sayısından bağımsızlığı](gorsel/k2-tur-04.png)

*Türetme kartı: Parametre sayısı 4d² ve başlık sayısından bağımsızlığı (adımlar numaralı).*

Örnek: *d* = 512 için 4·512² = 1 048 576 ağırlık; *h* = 1 de *h* = 8 de aynıdır. Hesap da *h*'den bağımsızdır: izdüşümler 4·2*Td*² FLOP; skorlar *h*·2*T*²*d*ₖ = 2*T*²*d* FLOP; *AV* yine 2*T*²*d* FLOP. Makale bunu "toplam hesap maliyeti tam boyutlu tek başlığa benzer" diye belirtir (§3.2.2). Başlık sayısı bir kapasite dağıtma kararıdır. Çok fazla başlık *d*ₖ'yı küçültür; makalenin Tablo 3, (A) satırları tek başlığın 0,9 BLEU geride kaldığını, çok fazla başlıkta da kalitenin düştüğünü raporlar (§6.2).

> **Sonuç: parametre sayısı.** Sapmasız 4*d*², sapmalı 4*d*² + 4*d*. Başlık sayısı parametre ve FLOP sayısını değiştirmez; yalnız *d*'nin nasıl paylaşıldığını değiştirir.

#### 5. Nedensel maske: üst üçgen ve −∞

Toplamsal maske Λ ∈ {0, −∞}ᵀˣᵀ tanımla (SLP3 §7.3, denklem (7.34) ve çevresindeki metin):

![Formül: \Lambda_{ij} = \begin{cases} 0, & j \le i \\ -\infty, & j \gt i \end{cases} \qquad A = \mathrm{softmax}\!\Big(\frac{QK^\top}{\sqrt{d_k}} + \Lambda\Big)](gorsel/k2-form-04.png)

![Türetme kartı: 5. Nedensel maske: üst üçgen ve −∞](gorsel/k2-tur-05.png)

*Türetme kartı: Nedensel maske: üst üçgen ve −∞ (adımlar numaralı).*

**İddia: *y*ᵢ yalnız *x*₁, …, *x*ᵢ'ye bağlıdır.**

![Türetme kartı: 5. Nedensel maske: üst üçgen ve −∞](gorsel/k2-tur-06.png)

*Türetme kartı: Nedensel maske: üst üçgen ve −∞ (adımlar numaralı).*

Kodda iki test bunu sınar: gelecek token'ları değiştirip geçmiş çıktıları karşılaştırmak (sızıntı testi) ve Jacobian'ın ‖∂*y*ₜ/∂*x*ₛ‖ matrisinin üst üçgeninin sıfır olduğunu görmek.

> **Sonuç: nedensel maske.** Üst üçgene −∞ eklenir; softmax orada tam 0 verir, olasılık sol tarafa yeniden dağılır. Her katmanda *y*ᵢ yalnız `x_(≤i)`'ye bağlıdır.

#### 6. Maskenin eğitimde *T* tahmini paralel yaptırması (öğretmen zorlaması)

Dil modeli kaybı (Ders 7.1, Konu 1'in otoregresif ayrıştırması; SLP3 §7.7, denklem (7.54)):

![Formül: L = -\frac{1}{T}\sum_{t=1}^{T} \ln p_\theta\big(x_{t+1} \mid x_1,\dots,x_t\big)](gorsel/k2-form-05.png)

![Türetme kartı: 6. Maskenin eğitimde T tahmini paralel yaptırması (öğretmen zorlaması)](gorsel/k2-tur-07.png)

*Türetme kartı: Maskenin eğitimde T tahmini paralel yaptırması (öğretmen zorlaması) (adımlar numaralı).*

Çıkarımda (üretimde) durum farklıdır: gerçek *x*ₜ₊₁ yoktur; token'lar tek tek üretilir (Ders 7.3, Konu 2, Ders 7.5). Eğitim paralel, üretim ardışıktır.

> **Sonuç: paralel eğitim.** Nedensel maske ve bir konum kaydırma birlikte, tek ileri geçişte *T* bağımsız ve sızıntısız tahmin verir. Her tahmin, kendi önekiyle yapılan ayrı geçişe birebir eşittir.

#### 7. Dolgu maskesi ve iki maskenin birleştirilmesi

Batch'teki *b*. dizinin gerçek uzunluğu `n_b ≤ T` olsun. Sağ dolguda `n_b`'den sonraki konumlar dolgu token'ıdır. Bunlar anlam taşımaz; anahtar olarak görülmemelidir.

![Türetme kartı: 7. Dolgu maskesi ve iki maskenin birleştirilmesi](gorsel/k2-tur-08.png)

*Türetme kartı: Dolgu maskesi ve iki maskenin birleştirilmesi (adımlar numaralı).*

#### 8. Tümü −∞ olan satır: NaN sorunu ve çözümü

Sol dolgu (üretimde batch'i hizalamak için yaygın) ile nedensel maske birleşince ilk satırlar boşalır. `n_b = 5`, *T* = 8 ise ilk 3 konum dolgudur. 1. sorgu yalnız 1. anahtara bakabilir (nedensel), o da dolgudur (dolgu maskesi). Satırın tamamı −∞ olur.

![Türetme kartı: 8. Tümü −∞ olan satır: NaN sorunu ve çözümü](gorsel/k2-tur-09.png)

*Türetme kartı: Tümü −∞ olan satır: NaN sorunu ve çözümü (adımlar numaralı).*

Bu makinede (PyTorch 2.15, CPU, float64) `F.scaled_dot_product_attention` bool maskeyle boş satırlarda NaN değil 0 döndürdü (kod bölüm 8). Bu davranış arka uca (backend) ve sürüme bağlı olabilir; kendi kodunda Çözüm 1 ya da 2'ye güven.

> **Sonuç: NaN.** Tümü −∞ satır 0/0 ve −∞ − (−∞) yüzünden NaN verir; NaN 0·NaN yoluyla sonraki katmanda bütün diziye yayılır. Boş satırı softmax'tan sonra sıfırla ya da −∞ yerine sonlu en küçük değeri kullan.

#### 9. Paketlenmiş dizilerde belge sınırı maskesi

Ön eğitimde dolgu israfını önlemek için kısa belgeler uç uca eklenir ve *T* uzunlukta paketler kurulur (Ders 7.4, Konu 1). Paket içinde bir belge ötekine bakmamalıdır. belge(*i*), *i*. token'ın belge numarası olsun:

![Formül: \text{izin}_{ij} = \big[\mathrm{belge}(i) = \mathrm{belge}(j)\big] \wedge \big[j \le i\big]](gorsel/k2-form-06.png)

![Türetme kartı: 9. Paketlenmiş dizilerde belge sınırı maskesi](gorsel/k2-tur-10.png)

*Türetme kartı: Paketlenmiş dizilerde belge sınırı maskesi (adımlar numaralı).*

Pratikte çok kullanılan bir kısayol yalnız nedensel maske ve belgeler arasına `<|endoftext|>` token'ı koymaktır (Ders 7.1, Konu 2). Model ayırıcıdan sonra önceki belgeyi görmezden gelmeyi öğrenmek zorunda kalır. Belge maskesi bunu yapısal olarak garanti eder. Yoğun (dense) maskeyle hesap yine *T*²'dir; değişken uzunluklu çekirdekler boş blokları atlar (Ders 7.5).

#### 10. Öz-dikkat ve çapraz dikkat

Makale çok başlı dikkati üç yerde kullanır (§3.2.3): kodlayıcı öz-dikkati, kod çözücü maskeli öz-dikkati ve kodlayıcı-kod çözücü dikkati. Tanımlar:

![Formül: \text{öz-dikkat:}\quad Q = XW_Q,\ K = XW_K,\ V = XW_V](gorsel/k2-form-07.png)

![Formül: \text{çapraz dikkat:}\quad Q = H_{\text{dec}}W_Q,\ K = H_{\text{enc}}W_K,\ V = H_{\text{enc}}W_V](gorsel/k2-form-08.png)

![Türetme kartı: 10. Öz-dikkat ve çapraz dikkat](gorsel/k2-tur-11.png)

*Türetme kartı: Öz-dikkat ve çapraz dikkat (adımlar numaralı).*

![Öz-dikkat ve çapraz dikkatte Q, K, V kaynakları](gorsel/k2-sek-03.png)

*Şekil 3. Solda öz-dikkat: Q, K, V aynı *X*'ten. Sağda çapraz dikkat: Q kod çözücüden, K ve V kodlayıcıdan. Skor matrisi dikdörtgen olur; çıktı sorgu dizisinin uzunluğundadır.*

#### 11. Çift yönlü (BERT tarzı) ve nedensel dikkat

Çift yönlü kodlayıcı (BERT ve ardılları) maske kullanmaz: her token bütün diziye bakar (SLP3 §9.2, denklem (9.1); uygulama "maskeleme adımını kaldırmak"tır). Karşılaştırma:

![Tablo](gorsel/k2-tab-01.png)

Son satırın nedeni 5. bölümdeki ispattır: nedensel modelde geçmiş konumların çıktısı gelecekten etkilenmez, bu yüzden saklanıp yeniden kullanılabilir. Çift yönlü modelde bu özellik yoktur; sızıntı testi bunu sayıyla gösterir (kod: maskesiz fark 0,297). Yoğun çekirdeklerde nedensel maske hesabı yarıya indirmez; skorlar yine hesaplanıp sonra maskelenir. Bloklu çekirdekler (Ders 7.5) tamamen maskeli blokları atlar.

#### 12. Dikkat dropout'u

Dropout (Aşama 3, [Ders 0021](../../asama-3/lessons/0021-duzenlilestirme.html)) dikkat ağırlıklarına da uygulanır. Makale "hem dikkat hem artık dropout'u"ndan söz eder (§6.3; artık dropout §5.4, `P_(drop) = 0,1`). Tutma olasılığı `q_(drop)` olsun (Aşama 3 gösterimindeki *q*; sorgu vektörüyle karışmasın diye alt indisli yazıyoruz). PyTorch'un `p` değeri `1 − q_(drop)`'dur.

![Türetme kartı: 12. Dikkat dropout'u](gorsel/k2-tur-12.png)

*Türetme kartı: Dikkat dropout'u (adımlar numaralı).*

Büyük dil modellerinin ön eğitiminde dikkat dropout'u çoğu zaman 0'dır: veri çok, epoch azdır; aşırı öğrenme baskın sorun değildir. İnce ayarda ve küçük veride yeniden açılabilir.

> **Sonuç: dikkat dropout'u.** Softmax'tan sonra *A*'ya uygulanır, tutulanlar `1/q_(drop)` ile ölçeklenir. Beklenen değer korunur; tek örnekte satır toplamı 1 olmaz.

### Elle örnek: *T* = 3, *d* = 4, *h* = 2, nedensel maske

Hesabı kolaylaştırmak için bütün izdüşümler birim matris olsun: `W_Q = W_K = W_V = W_O = I_4`. O zaman *Q* = *K* = *V* = *X*. Başlık 1, 1-2. sütunları; başlık 2, 3-4. sütunları kullanır. *d*ₖ = 2, √(*d*ₖ) = 1,4142.

![Formül: X = \begin{bmatrix} 1 & 0 & 0 & 1 \\ 0 & 1 & 1 & 0 \\ 1 & 1 & 0 & 0 \end{bmatrix}](gorsel/k2-form-09.png)

![Tablo](gorsel/k2-tab-02.png)

#### Başlık 1

![Türetme kartı: Başlık 1](gorsel/k2-tur-13.png)

*Türetme kartı: Başlık 1 (adımlar numaralı).*

#### Başlık 2

![Türetme kartı: Başlık 2](gorsel/k2-tur-14.png)

*Türetme kartı: Başlık 2 (adımlar numaralı).*

#### Birleştirme ve `W_O`

İki başlığı yan yana koy; `W_O = I` olduğu için çıktı budur:

![Formül: Y = \begin{bmatrix} 1 & 0 & 0 & 1 \\ 0{,}3302 & 0{,}6698 & 0{,}6698 & 0{,}3302 \\ 0{,}7517 & 0{,}7517 & 0{,}3333 & 0{,}3333 \end{bmatrix}](gorsel/k2-form-10.png)

#### Karşılaştırma: tek başlık (*h* = 1, *d*ₖ = 4)

![Türetme kartı: Karşılaştırma: tek başlık (h = 1, dₖ = 4)](gorsel/k2-tur-15.png)

*Türetme kartı: Karşılaştırma: tek başlık (h = 1, dₖ = 4) (adımlar numaralı).*

**Yorum.** İki başlıkta 3. token iki farklı dağılım kullanır: 1-2. boyutlarda kendine ağırlık verir (0,5035); 3-4. boyutlarda kendi sorgusu sıfır olduğu için eşit dağılır (0,3333). Tek başlıkta dört boyutun hepsi aynı dağılımdan gelir (0,2741, 0,2741, 0,4519). 1. bölümdeki sınır tam budur. Bütün sayılar kodun 1. bölümünde doğrulanır (çıktıda nokta ondalık ayırıcıdır).

### Kod: sıfırdan ve doğrulama

Dosya: `asama-7/kod/0004_cok_basli_dikkat.py`. Çalıştırma: `asama-7\.venv-gpu\Scripts\python.exe asama-7\kod\0004_cok_basli_dikkat.py`. Yalnız CPU; bu makinede yaklaşık 15 saniye (çoğu içe aktarma). Tohumlar sabit (`torch.manual_seed` 0, 1, 2, 3). Ortam: Python 3.12.10, PyTorch 2.15.0, NumPy 2.5.4, Matplotlib 3.11.2. Bütün hesap float64'tür; karşılaştırma eşiği 10⁻¹².

#### Hazırlık ve yardımcılar

```
"""Ders 0004: çok başlı dikkat ve maskeleme.

MultiHeadAttention sınıfı (sıfırdan), nedensel, dolgu ve belge sınırı maskeleri,
sızıntı testi, NaN sorunu ve nn.MultiheadAttention ile sayısal karşılaştırma.
Yalnız CPU; float64; tohum sabit. Çalıştırma:
  asama-7/.venv-gpu/Scripts/python.exe asama-7/kod/0004_cok_basli_dikkat.py
"""
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_default_dtype(torch.float64)
torch.manual_seed(0)
CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
EPS = 1e-12  # float64 karşılaştırma eşiği


def baslik(s):
    print(f"\n=== {s} ===")


def maxfark(a, b):
    return (a - b).abs().max().item()
```

- `matplotlib.use("Agg")`: ekransız çizim; şekiller dosyaya yazılır.
- `torch.set_default_dtype(torch.float64)`: yeni tensörler ve `nn.Linear` ağırlıkları float64 olur. Böylece iki uygulama arasındaki fark yuvarlama düzeyinde (10⁻¹⁶) kalır ve 10⁻¹² eşiği anlamlıdır.
- `CIKTI`: betiğin yanındaki `cikti/` klasörü; PNG'ler oraya yazılır.
- `baslik`: bölüm başlığını basar. `maxfark`: iki tensörün en büyük mutlak farkı (max |*a* − *b*|) Python sayısı olarak.

#### Maskeler

```
# ---------------------------------------------------------------- maskeler
# Kural: maske bool; True = "bu sorgu bu anahtara bakabilir".
def nedensel_maske(T):
    return torch.tril(torch.ones(T, T, dtype=torch.bool))          # (T, T)


def dolgu_maske(uzunluklar, T, sol=False):
    """Anahtar maskesi (B, 1, 1, T). sol=True: dolgu dizinin başında."""
    j = torch.arange(T)[None, :]                                    # (1, T)
    L = torch.tensor(uzunluklar)[:, None]                           # (B, 1)
    gercek = j >= (T - L) if sol else j < L                         # (B, T)
    return gercek[:, None, None, :]


def belge_maske(belge_no):
    """Paketlenmiş dizi: aynı belge VE nedensel. belge_no (B, T) -> (B, 1, T, T)."""
    ayni = belge_no[:, :, None] == belge_no[:, None, :]             # (B, T, T)
    T = belge_no.shape[1]
    return (ayni & nedensel_maske(T))[:, None]
```

- Kural: maske bool'dur ve `True` "bakabilir" demektir. Bu, `F.scaled_dot_product_attention`'ın bool kuralıyla aynı, `nn.MultiheadAttention`'ınkinin tersidir (Hata 3).
- `nedensel_maske`: birlerden oluşan *T*×*T* matrisin alt üçgeni (`tril`, köşegen dahil). (*i*, *j*) girişi *j* ≤ *i* ise `True`.
- `dolgu_maske`: `j` konum indisleri (1, *T*), `L` uzunluklar (*B*, 1). Karşılaştırma yayınlanır ve (*B*, *T*) verir. Sağ dolguda gerçek konumlar `j < n_b`; sol dolguda `j ≥ T − n_b`. Sonra `[:, None, None, :]` ile (*B*, 1, 1, *T*) yapılır: başlık ve sorgu eksenlerinde yayınlanır.
- `belge_maske`: `belge_no[:, :, None] == belge_no[:, None, :]` her (*i*, *j*) çifti için "aynı belge mi" sorusunu (*B*, *T*, *T*) olarak cevaplar. Nedensel maskeyle VE'lenir; `[:, None]` başlık eksenini ekler: (*B*, 1, *T*, *T*).

#### `MultiHeadAttention` sınıfı

```
# ---------------------------------------------------------------- sınıf
class MultiHeadAttention(nn.Module):
    def __init__(self, d, h, dropout=0.0, bias=False):
        super().__init__()
        assert d % h == 0, "d, h'ye bölünmeli"
        self.d, self.h, self.dk = d, h, d // h
        self.W_q = nn.Linear(d, d, bias=bias)   # h başlığın W_Q^i'leri yan yana
        self.W_k = nn.Linear(d, d, bias=bias)
        self.W_v = nn.Linear(d, d, bias=bias)
        self.W_o = nn.Linear(d, d, bias=bias)
        self.dropout = nn.Dropout(dropout)       # dikkat dropout'u (A üzerinde)

    def bolu(self, x):
        """(B, T, d) -> (B, h, T, dk)"""
        B, T, _ = x.shape
        return x.view(B, T, self.h, self.dk).transpose(1, 2)

    def forward(self, x_q, x_kv=None, maske=None, guvenli=True):
        x_kv = x_q if x_kv is None else x_kv     # None: öz-dikkat; değilse çapraz dikkat
        B, Tq, _ = x_q.shape
        q = self.bolu(self.W_q(x_q))             # (B, h, Tq, dk)
        k = self.bolu(self.W_k(x_kv))            # (B, h, Tk, dk)
        v = self.bolu(self.W_v(x_kv))            # (B, h, Tk, dk)
        S = q @ k.transpose(-2, -1) / math.sqrt(self.dk)   # (B, h, Tq, Tk)
        if maske is not None:
            S = S.masked_fill(~maske, float("-inf"))
        A = torch.softmax(S, dim=-1)
        if maske is not None and guvenli:
            # Tümü maskeli satırda softmax 0/0 = NaN verir; o satırı sıfırla.
            bos = ~maske.any(dim=-1, keepdim=True)
            A = A.masked_fill(bos, 0.0)
        self.son_A = A                           # inceleme için (dropout öncesi)
        A = self.dropout(A)
        O = A @ v                                # (B, h, Tq, dk)
        O = O.transpose(1, 2).contiguous().view(B, Tq, self.d)  # başlıkları birleştir
        return self.W_o(O)
```

- `assert d % h == 0`: *d*ₖ = *d*/*h* tamsayı olmalı.
- `W_q, W_k, W_v`: her biri `nn.Linear(d, d)`; 3. bölümdeki `[W_Q^1⋯W_Q^h]` matrisidir. `nn.Linear` *xW*ᵀ + *b* hesaplar; saklanan `weight` bu yüzden *W*ᵀ'dır (*d*ₒᵤₜ×*d*ᵢₙ).
- `W_o`: çıkış izdüşümü. `bias=False` varsayılanı parametre sayısını tam 4*d*² yapar.
- `self.dropout`: dikkat dropout'u; `A` üzerinde uygulanır (12. bölüm).
- `bolu`: (*B*, *T*, *d*) → `view` (*B*, *T*, *h*, *d*ₖ) → `transpose(1, 2)` (*B*, *h*, *T*, *d*ₖ). Veri kopyalanmaz.
- `x_kv = x_q if x_kv is None else x_kv`: tek satırda öz-dikkat ile çapraz dikkat ayrımı. Anahtar ve değer `x_kv`'den, sorgu `x_q`'dan gelir.
- `S = q @ k.transpose(-2, -1) / math.sqrt(self.dk)`: `(B, h, T_q, d_k)(B, h, d_k, T_k) = (B, h, T_q, T_k)`; ölçek √(*d*ₖ), √*d* değil.
- `masked_fill(~maske, -inf)`: izinsiz girişlere −∞ yazar. Maske (*T*, *T*), (*B*, 1, 1, *T*) ya da (*B*, 1, *T*, *T*) olabilir; yayınlanır.
- `torch.softmax(S, dim=-1)`: anahtar ekseninde (satır bazında) softmax.
- `guvenli` bloğu: `maske.any(dim=-1, keepdim=True)` her satırda en az bir izinli anahtar var mı diye bakar. Yoksa (`bos`) o satırı 0 yapar: 8. bölümün Çözüm 1'i. `guvenli=False` NaN'ı göstermek için vardır.
- `self.son_A`: dropout öncesi *A*; karşılaştırma ve inceleme için saklanır.
- `O = A @ v`: `(B, h, T_q, T_k)(B, h, T_k, d_k) = (B, h, T_q, d_k)`.
- `transpose(1, 2).contiguous().view(B, Tq, self.d)`: başlıkları birleştirir (Concat). `contiguous` olmadan `view` hata verir.
- `self.W_o(O)`: `Σ_i head_i W_O^i`.

#### Bölüm 1: elle örnek

```
# ================================================================ 1
baslik("1. Elle örnek: T=3, d=4, h=2, d_k=2, bütün W = I, nedensel maske")
X = torch.tensor([[1., 0., 0., 1.],
                  [0., 1., 1., 0.],
                  [1., 1., 0., 0.]])[None]       # (1, 3, 4)
m2 = MultiHeadAttention(4, 2)
m1 = MultiHeadAttention(4, 1)
for m in (m1, m2):
    for lin in (m.W_q, m.W_k, m.W_v, m.W_o):
        nn.init.eye_(lin.weight)
M3 = nedensel_maske(3)
with torch.no_grad():
    Y2 = m2(X, maske=M3)
    A2 = m2.son_A[0]
    Y1 = m1(X, maske=M3)
    A1 = m1.son_A[0]
torch.set_printoptions(precision=4, sci_mode=False)
print("başlık 1 dikkat matrisi:\n", A2[0])
print("başlık 2 dikkat matrisi:\n", A2[1])
print("iki başlık çıktısı Y (W_O = I):\n", Y2[0])
print("tek başlık (d_k=4) dikkat matrisi:\n", A1[0])
print("tek başlık çıktısı:\n", Y1[0])
```

Girdi (1, 3, 4). İki model kurulur: *h* = 2 ve *h* = 1. `nn.init.eye_` her ağırlığı birim matris yapar. `m2.son_A[0]` ilk (tek) dizinin (*h*, *T*, *T*) dikkatidir; `A2[0]` başlık 1, `A2[1]` başlık 2. `set_printoptions(precision=4)` elle örnekle aynı basamakta basar.

```
=== 1. Elle örnek: T=3, d=4, h=2, d_k=2, bütün W = I, nedensel maske ===
başlık 1 dikkat matrisi:
 tensor([[1.0000, 0.0000, 0.0000],
        [0.3302, 0.6698, 0.0000],
        [0.2483, 0.2483, 0.5035]])
başlık 2 dikkat matrisi:
 tensor([[1.0000, 0.0000, 0.0000],
        [0.3302, 0.6698, 0.0000],
        [0.3333, 0.3333, 0.3333]])
iki başlık çıktısı Y (W_O = I):
 tensor([[1.0000, 0.0000, 0.0000, 1.0000],
        [0.3302, 0.6698, 0.6698, 0.3302],
        [0.7517, 0.7517, 0.3333, 0.3333]])
tek başlık (d_k=4) dikkat matrisi:
 tensor([[1.0000, 0.0000, 0.0000],
        [0.2689, 0.7311, 0.0000],
        [0.2741, 0.2741, 0.4519]])
tek başlık çıktısı:
 tensor([[1.0000, 0.0000, 0.0000, 1.0000],
        [0.2689, 0.7311, 0.7311, 0.2689],
        [0.7259, 0.7259, 0.2741, 0.2741]])
```

Bütün sayılar elle örnekle aynıdır. Başlık 1'in 3. satır çıktısı 0,7517 çıkar: yuvarlanmamış ağırlıklarla 0,75174.

#### Bölüm 2: şekil dönüşümü ve başlık başlık döngü

```
# ================================================================ 2
baslik("2. Şekil dönüşümü: view/transpose ile tek çarpım = başlık başlık döngü")
B, T, d, h = 2, 5, 12, 3
dk = d // h
mha = MultiHeadAttention(d, h)
x = torch.randn(B, T, d)
with torch.no_grad():
    q = mha.W_q(x)
    print("x:", tuple(x.shape), "-> W_q(x):", tuple(q.shape),
          "-> view:", tuple(q.view(B, T, h, dk).shape),
          "-> transpose(1,2):", tuple(mha.bolu(q).shape))
    S = mha.bolu(q) @ mha.bolu(mha.W_k(x)).transpose(-2, -1)
    print("skor S:", tuple(S.shape))
    y = mha(x)
    # Döngü: i. başlık W_Q'nun i. sütun bloğunu (dk sütun) kullanır.
    Wq, Wk, Wv, Wo = (l.weight.T for l in (mha.W_q, mha.W_k, mha.W_v, mha.W_o))
    bas = []
    for i in range(h):
        s = slice(i * dk, (i + 1) * dk)
        Qi, Ki, Vi = x @ Wq[:, s], x @ Wk[:, s], x @ Wv[:, s]
        bas.append(torch.softmax(Qi @ Ki.transpose(-2, -1) / math.sqrt(dk), -1) @ Vi)
    y_dongu = torch.cat(bas, dim=-1) @ Wo
print(f"en büyük fark (döngü - toplu): {maxfark(y, y_dongu):.2e}  "
      f"eşik {EPS:.0e}: {'GEÇTİ' if maxfark(y, y_dongu) < EPS else 'KALDI'}")
print("transpose sonrası contiguous mi?", mha.bolu(q).is_contiguous(),
      "| transpose+contiguous sonrası:", mha.bolu(q).transpose(1, 2).contiguous().is_contiguous())
```

- *B* = 2, *T* = 5, *d* = 12, *h* = 3, *d*ₖ = 4. Her adımın şekli basılır.
- Döngü 3. bölümün blok ispatını kod olarak yazar. `l.weight.T` gerçek *W*'dir (*d*ᵢₙ×*d*ₒᵤₜ). `Wq[:, s]`, *i*. başlığın *d*ₖ sütunudur: `W_Q^i`. Başlık çıktıları `torch.cat(..., dim=-1)` ile yan yana konur, sonra `@ Wo`.
- Son satır `transpose` sonucunun bitişik olmadığını, `contiguous`'tan sonra bitişik olduğunu gösterir.

```
=== 2. Şekil dönüşümü: view/transpose ile tek çarpım = başlık başlık döngü ===
x: (2, 5, 12) -> W_q(x): (2, 5, 12) -> view: (2, 5, 3, 4) -> transpose(1,2): (2, 3, 5, 4)
skor S: (2, 3, 5, 5)
en büyük fark (döngü - toplu): 1.39e-16  eşik 1e-12: GEÇTİ
transpose sonrası contiguous mi? False | transpose+contiguous sonrası: True
```

Toplu hesap ile döngü 1,39×10⁻¹⁶ farkla aynıdır: `view` + `transpose` tam olarak sütun bloklarına bölmedir.

#### Bölüm 3: parametre sayısı

```
# ================================================================ 3
baslik("3. Parametre sayısı: 4d^2, h'den bağımsız")
d = 64
for h in (1, 2, 4, 8, 16):
    n0 = sum(p.numel() for p in MultiHeadAttention(d, h).parameters())
    n1 = sum(p.numel() for p in MultiHeadAttention(d, h, bias=True).parameters())
    print(f"d={d} h={h:2d} d_k={d // h:2d}: sapmasız {n0} (4d^2={4 * d * d}), "
          f"sapmalı {n1} (4d^2+4d={4 * d * d + 4 * d})")
```

`p.numel()` her tensörün eleman sayısıdır; `parameters()` üzerinden toplanır. *d* = 64 sabit, *h* 1'den 16'ya değişir.

```
=== 3. Parametre sayısı: 4d^2, h'den bağımsız ===
d=64 h= 1 d_k=64: sapmasız 16384 (4d^2=16384), sapmalı 16640 (4d^2+4d=16640)
d=64 h= 2 d_k=32: sapmasız 16384 (4d^2=16384), sapmalı 16640 (4d^2+4d=16640)
d=64 h= 4 d_k=16: sapmasız 16384 (4d^2=16384), sapmalı 16640 (4d^2+4d=16640)
d=64 h= 8 d_k= 8: sapmasız 16384 (4d^2=16384), sapmalı 16640 (4d^2+4d=16640)
d=64 h=16 d_k= 4: sapmasız 16384 (4d^2=16384), sapmalı 16640 (4d^2+4d=16640)
```

Beş satır da 4*d*² = 16 384 ve 4*d*² + 4*d* = 16 640 verir: sayı *h*'den bağımsızdır.

#### Bölüm 4: nedensel maske ve softmax

```
# ================================================================ 4
baslik("4. Nedensel maske: üst üçgen -inf, softmax'ta tam sıfır")
S = torch.randn(4, 4)
Sm = S.masked_fill(~nedensel_maske(4), float("-inf"))
print("maskeli skor:\n", Sm)
P = torch.softmax(Sm, -1)
print("softmax:\n", P)
print("üst üçgen tam olarak 0 mı?", bool((P.triu(1) == 0).all()),
      "| satır toplamları:", P.sum(-1))
```

Rastgele 4×4 skorun üst üçgenine −∞ yazılır. `P.triu(1) == 0` köşegenin üstündeki her girişin *tam* sıfır olduğunu denetler; satır toplamları 1 olmalıdır.

```
=== 4. Nedensel maske: üst üçgen -inf, softmax'ta tam sıfır ===
maskeli skor:
 tensor([[-0.2805,    -inf,    -inf,    -inf],
        [ 0.4885, -0.4063,    -inf,    -inf],
        [-0.7078,  1.2237,  1.1237,    -inf],
        [ 0.4236,  0.2397,  1.5844,  0.3393]])
softmax:
 tensor([[1.0000, 0.0000, 0.0000, 0.0000],
        [0.7099, 0.2901, 0.0000, 0.0000],
        [0.0707, 0.4878, 0.4415, 0.0000],
        [0.1682, 0.1400, 0.5371, 0.1546]])
üst üçgen tam olarak 0 mı? True | satır toplamları: tensor([1.0000, 1.0000, 1.0000, 1.0000])
```

İlk satırda tek izinli giriş vardır; ağırlığı 1'dir. Üst üçgen tam sıfırdır (yaklaşık değil).

#### Bölüm 5: sızıntı testi

```
# ================================================================ 5
baslik("5. Sızıntı testi: gelecek token değişince geçmiş çıktılar değişmez")
torch.manual_seed(1)
B, T, d, h = 2, 8, 32, 4
mha = MultiHeadAttention(d, h).eval()
x = torch.randn(B, T, d)
t0 = 5
x2 = x.clone()
x2[:, t0:] = torch.randn(B, T - t0, d)          # t0 ve sonrası değişti
with torch.no_grad():
    yN, yN2 = mha(x, maske=nedensel_maske(T)), mha(x2, maske=nedensel_maske(T))
    yC, yC2 = mha(x), mha(x2)                    # maskesiz (çift yönlü)
gN = maxfark(yN[:, :t0], yN2[:, :t0])
gC = maxfark(yC[:, :t0], yC2[:, :t0])
print(f"nedensel: konum < {t0} en büyük fark = {gN:.2e}  "
      f"eşik {EPS:.0e}: {'GEÇTİ' if gN < EPS else 'KALDI'}")
print(f"nedensel: konum >= {t0} en büyük fark = {maxfark(yN[:, t0:], yN2[:, t0:]):.2e} (değişmesi beklenir)")
print(f"maskesiz: konum < {t0} en büyük fark = {gC:.2e} (sızıntı var)")


def bagimlilik(mha, x, maske):
    """D[t, s] = ||d y_t / d x_s||_F (B=1). Nedenselde s > t için 0 olmalı."""
    T = x.shape[1]
    J = torch.autograd.functional.jacobian(lambda z: mha(z, maske=maske)[0], x)[:, :, 0]
    return J.pow(2).sum(dim=(1, 3)).sqrt()      # (T, T)


x1 = x[:1].clone()
D_n = bagimlilik(mha, x1, nedensel_maske(T))
D_c = bagimlilik(mha, x1, None)
ust = D_n.triu(1)
print(f"Jacobian: nedensel üst üçgen en büyük = {ust.max().item():.2e}, "
      f"alt üçgen (köşegen dahil) en küçük = {D_n[nedensel_maske(T)].min().item():.2e}; "
      f"maskesiz üst üçgen en küçük = {D_c.triu(1)[D_c.triu(1) > 0].min().item():.2e}")
```

- *B* = 2, *T* = 8, *d* = 32, *h* = 4. `x2`, `x`'in kopyasıdır; yalnız `t0 = 5` ve sonrası yeni rastgele değer alır.
- Nedensel maskeyle: konum < 5 çıktıları değişmemeli. Maskesiz: değişir (sızıntı).
- `bagimlilik`: `torch.autograd.functional.jacobian` çıktının (*T*, *d*) her elemanının girdinin (1, *T*, *d*) her elemanına türevini verir: şekil (*T*, *d*, 1, *T*, *d*). `[:, :, 0]` batch eksenini atar. `pow(2).sum(dim=(1, 3)).sqrt()` her (*t*, *s*) için *d*×*d* bloğun Frobenius normudur: `‖∂y_t/∂x_s‖_F`.
- Üç sayı basılır: nedensel matrisin üst üçgeninin en büyüğü (0 olmalı), alt üçgenin en küçüğü (sıfırdan büyük olmalı: maske gerçek bağımlılığı silmemeli), maskesiz matrisin üst üçgeninin en küçüğü.

```
=== 5. Sızıntı testi: gelecek token değişince geçmiş çıktılar değişmez ===
nedensel: konum < 5 en büyük fark = 0.00e+00  eşik 1e-12: GEÇTİ
nedensel: konum >= 5 en büyük fark = 3.62e-01 (değişmesi beklenir)
maskesiz: konum < 5 en büyük fark = 2.97e-01 (sızıntı var)
Jacobian: nedensel üst üçgen en büyük = 0.00e+00, alt üçgen (köşegen dahil) en küçük = 2.14e-01; maskesiz üst üçgen en küçük = 1.81e-01
```

Geçmiş çıktılardaki fark tam 0'dır: maskeli ağırlıklar tam sıfır, 0·*v* = 0. Gelecek konumlar beklendiği gibi değişir (0,362). Maskesiz modelde geçmiş de değişir (0,297): bu bir sızıntıdır. Jacobian'ın üst üçgeni tam sıfır, alt üçgeni en az 0,214'tür.

![Nedensel ve maskesiz dikkat için çıktı konumu-girdi konumu Jacobian normu ısı haritası](gorsel/k2-sek-04.png)

*Şekil 4. `‖∂y_t/∂x_s‖_F`. Solda nedensel maske: üst üçgen sıfırdır (koyu mor); *t*. çıktı yalnız *s* ≤ *t* girdilerine bağlıdır. Sağda maskesiz: her çıktı her girdiye bağlıdır. Sol üst köşe ve ilk satırlar parlaktır: erken konumlar daha az token'a bölünür, ağırlıkları büyüktür.*

#### Bölüm 6: öğretmen zorlamasının paralel hesabı

```
# ================================================================ 6
baslik("6. Öğretmen zorlaması: tek geçişte T tahmin = T ayrı önek geçişi")
with torch.no_grad():
    y_tum = mha(x1, maske=nedensel_maske(T))     # bir geçiş, T konum
    y_tek = torch.stack([mha(x1[:, :t + 1], maske=nedensel_maske(t + 1))[0, t]
                         for t in range(T)])     # T geçiş, her biri son konum
g = maxfark(y_tum[0], y_tek)
print(f"en büyük fark = {g:.2e}  eşik {EPS:.0e}: {'GEÇTİ' if g < EPS else 'KALDI'}")
print("toplam skor sayısı: paralel", T * T, "| önek geçişleri", sum((t + 1) ** 2 for t in range(T)))
```

`y_tum`: tek geçiş, 8 konum. `y_tek`: *t* = 0..7 için yalnız önek `x1[:, :t + 1]` ile ayrı geçiş; her birinin son konumu (`[0, t]`) alınır ve `torch.stack` ile dizilir. İki sonuç 6. bölümün eşdeğerlik iddiasına göre aynı olmalıdır.

```
=== 6. Öğretmen zorlaması: tek geçişte T tahmin = T ayrı önek geçişi ===
en büyük fark = 4.44e-16  eşik 1e-12: GEÇTİ
toplam skor sayısı: paralel 64 | önek geçişleri 204
```

Fark 4,44×10⁻¹⁶. Tek geçiş 64 skor hesaplar; ayrı geçişler 204. Fark *T* büyüdükçe *T*/3 katına yaklaşır.

#### Bölüm 7: dolgu maskesi ve birleştirme

```
# ================================================================ 7
baslik("7. Dolgu maskesi ve nedensel maskeyle birleştirme (sağ dolgu)")
uz = [8, 5]
xp = x.clone()
xp[1, 5:] = 1e3                                   # dolgu konumlarına çöp değer
Mpad = dolgu_maske(uz, T)                         # (2, 1, 1, 8)
Mbir = nedensel_maske(T) & Mpad                   # broadcast -> (2, 1, 8, 8)
print("şekiller: nedensel", tuple(nedensel_maske(T).shape), "dolgu", tuple(Mpad.shape),
      "birleşik", tuple(Mbir.shape))
print("dizi 2 birleşik maske (1 = bakabilir):\n", Mbir[1, 0].int())
with torch.no_grad():
    yb = mha(xp, maske=Mbir)
    ytek = mha(xp[1:, :5], maske=nedensel_maske(5))
g = maxfark(yb[1, :5], ytek[0])
print(f"dizi 2 gerçek konumlar: batch içi - tek başına = {g:.2e}  "
      f"eşik {EPS:.0e}: {'GEÇTİ' if g < EPS else 'KALDI'}")
with torch.no_grad():
    yn = mha(xp, maske=nedensel_maske(T))
print(f"yalnız nedensel maske (dolgu maskesi yok): fark = {maxfark(yn[1, :5], ytek[0]):.2e}")
print("not: sağ dolguda nedensel maske gerçek konumları zaten korur; "
      "dolgu satırları kayıpta atılır.")
with torch.no_grad():
    yb_cift = mha(xp, maske=Mpad)                 # çift yönlü + dolgu maskesi
    ytek_cift = mha(xp[1:, :5])                   # çift yönlü, dizi tek başına
    yb_cift_maskesiz = mha(xp)                    # çift yönlü, maske yok
g = maxfark(yb_cift[1, :5], ytek_cift[0])
print(f"çift yönlü + dolgu maskesi: fark = {g:.2e}  eşik {EPS:.0e}: {'GEÇTİ' if g < EPS else 'KALDI'}")
print(f"çift yönlü, dolgu maskesi yok: fark = {maxfark(yb_cift_maskesiz[1, :5], ytek_cift[0]):.2e}")
```

- Uzunluklar [8, 5]. 2. dizinin dolgu konumlarına (5-7) bilerek 10³ yazılır: maske kaçarsa fark büyük çıksın.
- `nedensel_maske(T) & Mpad`: (8, 8) ile (2, 1, 1, 8) yayınlanır, (2, 1, 8, 8) olur.
- Doğrulama: batch içinde 2. dizinin ilk 5 çıktısı, aynı diziyi tek başına (*T* = 5) çalıştırmakla aynı olmalı.
- Ek: aynı karşılaştırma yalnız nedensel maskeyle ve çift yönlü (maskesiz) modelde, dolgu maskesiyle ve onsuz.

```
=== 7. Dolgu maskesi ve nedensel maskeyle birleştirme (sağ dolgu) ===
şekiller: nedensel (8, 8) dolgu (2, 1, 1, 8) birleşik (2, 1, 8, 8)
dizi 2 birleşik maske (1 = bakabilir):
 tensor([[1, 0, 0, 0, 0, 0, 0, 0],
        [1, 1, 0, 0, 0, 0, 0, 0],
        [1, 1, 1, 0, 0, 0, 0, 0],
        [1, 1, 1, 1, 0, 0, 0, 0],
        [1, 1, 1, 1, 1, 0, 0, 0],
        [1, 1, 1, 1, 1, 0, 0, 0],
        [1, 1, 1, 1, 1, 0, 0, 0],
        [1, 1, 1, 1, 1, 0, 0, 0]], dtype=torch.int32)
dizi 2 gerçek konumlar: batch içi - tek başına = 1.11e-16  eşik 1e-12: GEÇTİ
yalnız nedensel maske (dolgu maskesi yok): fark = 1.11e-16
not: sağ dolguda nedensel maske gerçek konumları zaten korur; dolgu satırları kayıpta atılır.
çift yönlü + dolgu maskesi: fark = 1.11e-16  eşik 1e-12: GEÇTİ
çift yönlü, dolgu maskesi yok: fark = 8.13e+02
```

Sağ dolgu + nedensel durumda dolgu maskesi gerçek konumları değiştirmez (iki fark da 1,11×10⁻¹⁶). Çift yönlüde dolgu maskesi zorunludur: onsuz fark 813'tür, çünkü gerçek token'lar 10³'lük dolgu değerlerini ortalamaya katar.

#### Bölüm 8: tümü −∞ satır ve NaN

```
# ================================================================ 8
baslik("8. Tümü -inf satır: NaN ve çözümü (sol dolgu)")
uz = [8, 5]
Msol = nedensel_maske(T) & dolgu_maske(uz, T, sol=True)
print("dizi 2 sol dolgu birleşik maske:\n", Msol[1, 0].int())
print("boş satır sayısı (dizi 2):", int((~Msol[1, 0].any(-1)).sum()))
with torch.no_grad():
    y_nan = mha(x, maske=Msol, guvenli=False)
    print("guvenli=False: NaN içeren konum sayısı (dizi 2):",
          int(torch.isnan(y_nan[1]).any(-1).sum()), "/", T)
    # İkinci katman: dolgu satırları anahtar olarak maskeli, ama 0 * NaN = NaN
    y_nan2 = mha(y_nan, maske=Msol, guvenli=False)
    print("ikinci katmandan sonra NaN içeren konum (dizi 2):",
          int(torch.isnan(y_nan2[1]).any(-1).sum()), "/", T,
          "| dizi 1:", int(torch.isnan(y_nan2[0]).any(-1).sum()), "/", T)
    y_ok = mha(mha(x, maske=Msol), maske=Msol)
    print("guvenli=True, iki katman: NaN sayısı =", int(torch.isnan(y_ok).sum()))
    # Çözüm 2: -inf yerine dtype'ın en küçük sonlu değeri
    q_, k_, v_ = mha.bolu(mha.W_q(x)), mha.bolu(mha.W_k(x)), mha.bolu(mha.W_v(x))
    S_ = (q_ @ k_.transpose(-2, -1) / math.sqrt(mha.dk)).masked_fill(~Msol, torch.finfo(x.dtype).min)
    A_ = torch.softmax(S_, -1)
    print("finfo.min ile: NaN =", int(torch.isnan(A_).sum()),
          "| boş satırın ağırlıkları:", A_[1, 0, 0].numpy().round(4))
    o_sdpa = F.scaled_dot_product_attention(q_, k_, v_, attn_mask=Msol)
    print("F.scaled_dot_product_attention (bool maske, True=bak): NaN =",
          int(torch.isnan(o_sdpa).sum()),
          "| boş satırların çıktısı en büyük |değer| =", o_sdpa[1, :, :3].abs().max().item())
```

- `sol=True`: 2. dizinin gerçek token'ları 3-7. konumlardadır. Nedensel maskeyle VE'lenince ilk 3 satır boş kalır.
- `guvenli=False` ile tek katman: boş satırlar NaN olur. Aynı çıktıyı ikinci kez katmandan geçirmek iki katmanlı modeli taklit eder.
- `guvenli=True` ile iki katman: Çözüm 1.
- `finfo.min` satırları: Çözüm 2. Skorlar elle hesaplanır, izinsiz girişlere −∞ yerine float64'ün en küçük sonlu değeri yazılır.
- Son satır `F.scaled_dot_product_attention`'ın aynı maskede ne yaptığını ölçer.

```
=== 8. Tümü -inf satır: NaN ve çözümü (sol dolgu) ===
dizi 2 sol dolgu birleşik maske:
 tensor([[0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 1, 0, 0, 0, 0],
        [0, 0, 0, 1, 1, 0, 0, 0],
        [0, 0, 0, 1, 1, 1, 0, 0],
        [0, 0, 0, 1, 1, 1, 1, 0],
        [0, 0, 0, 1, 1, 1, 1, 1]], dtype=torch.int32)
boş satır sayısı (dizi 2): 3
guvenli=False: NaN içeren konum sayısı (dizi 2): 3 / 8
ikinci katmandan sonra NaN içeren konum (dizi 2): 8 / 8 | dizi 1: 0 / 8
guvenli=True, iki katman: NaN sayısı = 0
finfo.min ile: NaN = 0 | boş satırın ağırlıkları: [0.125 0.125 0.125 0.125 0.125 0.125 0.125 0.125]
F.scaled_dot_product_attention (bool maske, True=bak): NaN = 0 | boş satırların çıktısı en büyük |değer| = 0.0
```

Tek katmanda 3 konum NaN'dır. İkinci katmanda 2. dizinin 8 konumunun hepsi NaN olur; 1. dizi (boş satırı yok) etkilenmez. Çözüm 1 ile NaN yoktur. Çözüm 2 boş satırda düzgün dağılım (1/8 = 0,125) verir. Bu sürümde SDPA boş satırlarda 0 döndürür.

![Dört maske türü: nedensel, sağ dolgulu, sol dolgulu ve belge sınırı](gorsel/k2-sek-05.png)

*Şekil 5. Kodun kurduğu dört maske (koyu: bakabilir). Sağ dolguda dolgu sütunları kapanır. Sol dolguda ilk üç satır tamamen boştur: NaN satırları. Belge sınırı maskesi blok köşegen ve her blok alt üçgendir.*

#### Bölüm 9: belge sınırı maskesi

```
# ================================================================ 9
baslik("9. Paketlenmiş dizi: belge sınırı maskesi")
belge = torch.tensor([[0, 0, 0, 1, 1, 2, 2, 2]])
Mb = belge_maske(belge)
print("belge maskesi (1 = bakabilir):\n", Mb[0, 0].int())
with torch.no_grad():
    yp = mha(x1, maske=Mb)
    parca = [mha(x1[:, belge[0] == b], maske=nedensel_maske(int((belge[0] == b).sum())))[0]
             for b in belge[0].unique()]
    yp_ayri = torch.cat(parca)
    yp_yalniz_nedensel = mha(x1, maske=nedensel_maske(T))
g = maxfark(yp[0], yp_ayri)
print(f"paket + belge maskesi - belgeler ayrı ayrı = {g:.2e}  "
      f"eşik {EPS:.0e}: {'GEÇTİ' if g < EPS else 'KALDI'}")
print(f"yalnız nedensel maske (belge sınırı yok): fark = {maxfark(yp_yalniz_nedensel[0], yp_ayri):.2e}")
```

Paket: 3 + 2 + 3 token'lık üç belge. `parca` her belgeyi (`belge[0] == b` ile seçilen konumlar) kendi nedensel maskesiyle ayrı çalıştırır; `torch.cat` sonuçları sıraya dizer. Paket çıktısıyla karşılaştırılır.

```
=== 9. Paketlenmiş dizi: belge sınırı maskesi ===
belge maskesi (1 = bakabilir):
 tensor([[1, 0, 0, 0, 0, 0, 0, 0],
        [1, 1, 0, 0, 0, 0, 0, 0],
        [1, 1, 1, 0, 0, 0, 0, 0],
        [0, 0, 0, 1, 0, 0, 0, 0],
        [0, 0, 0, 1, 1, 0, 0, 0],
        [0, 0, 0, 0, 0, 1, 0, 0],
        [0, 0, 0, 0, 0, 1, 1, 0],
        [0, 0, 0, 0, 0, 1, 1, 1]], dtype=torch.int32)
paket + belge maskesi - belgeler ayrı ayrı = 4.44e-16  eşik 1e-12: GEÇTİ
yalnız nedensel maske (belge sınırı yok): fark = 7.70e-01
```

Belge maskesiyle fark 4,44×10⁻¹⁶: paket, belgeleri ayrı çalıştırmaya eşittir. Yalnız nedensel maskeyle fark 0,770: sonraki belgeler önceki belgeye bakmıştır.

#### Bölüm 10: çapraz dikkat

```
# ================================================================ 10
baslik("10. Öz-dikkat ve çapraz dikkat")
torch.manual_seed(2)
xq = torch.randn(2, 4, 32)          # kod çözücü: Tq = 4
bellek = torch.randn(2, 6, 32)      # kodlayıcı çıktısı: Tk = 6
with torch.no_grad():
    yc = mha(xq, bellek)
print("çapraz dikkat: sorgu", tuple(xq.shape), "bellek", tuple(bellek.shape),
      "-> çıktı", tuple(yc.shape), "| A", tuple(mha.son_A.shape))
```

Sorgu `T_q = 4`, bellek *T*ₖ = 6. Aynı sınıf, ikinci argüman verilince çapraz dikkat yapar.

```
=== 10. Öz-dikkat ve çapraz dikkat ===
çapraz dikkat: sorgu (2, 4, 32) bellek (2, 6, 32) -> çıktı (2, 4, 32) | A (2, 4, 4, 6)
```

Dikkat matrisi `(B, h, T_q, T_k) = (2, 4, 4, 6)`: dikdörtgendir. Çıktı sorgu uzunluğundadır.

#### Bölüm 11: `nn.MultiheadAttention` ve SDPA ile karşılaştırma

```
# ================================================================ 11
baslik("11. nn.MultiheadAttention ile sayısal karşılaştırma")
B, T, d, h = 2, 8, 32, 4
ref = nn.MultiheadAttention(d, h, bias=False, batch_first=True).eval()
with torch.no_grad():
    ref.in_proj_weight.copy_(torch.cat([mha.W_q.weight, mha.W_k.weight, mha.W_v.weight]))
    ref.out_proj.weight.copy_(mha.W_o.weight)
uz = [8, 5]
Mbir = nedensel_maske(T) & dolgu_maske(uz, T)
with torch.no_grad():
    y_biz = mha(x, maske=Mbir)
    A_biz = mha.son_A
    # PyTorch kuralı TERS: attn_mask ve key_padding_mask'te True = "BAKMA".
    y_ref, A_ref = ref(x, x, x, attn_mask=~nedensel_maske(T),
                       key_padding_mask=~dolgu_maske(uz, T)[:, 0, 0],
                       need_weights=True, average_attn_weights=False)
gy = maxfark(y_biz, y_ref)
gA = maxfark(A_biz, A_ref)
print(f"öz-dikkat (nedensel + dolgu): çıktı farkı {gy:.2e}, dikkat farkı {gA:.2e}  "
      f"eşik {EPS:.0e}: {'GEÇTİ' if max(gy, gA) < EPS else 'KALDI'}")
with torch.no_grad():
    yc_ref, _ = ref(xq, bellek, bellek, need_weights=False)
g = maxfark(yc, yc_ref)
print(f"çapraz dikkat: çıktı farkı {g:.2e}  eşik {EPS:.0e}: {'GEÇTİ' if g < EPS else 'KALDI'}")
with torch.no_grad():
    q_, k_, v_ = mha.bolu(mha.W_q(x)), mha.bolu(mha.W_k(x)), mha.bolu(mha.W_v(x))
    o = F.scaled_dot_product_attention(q_, k_, v_, attn_mask=Mbir)
    y_sdpa = mha.W_o(o.transpose(1, 2).reshape(B, T, d))
    o2 = F.scaled_dot_product_attention(q_, k_, v_, is_causal=True)
    y_sdpa2 = mha.W_o(o2.transpose(1, 2).reshape(B, T, d))
g1 = maxfark(y_biz, y_sdpa)
g2 = maxfark(mha(x, maske=nedensel_maske(T)), y_sdpa2)
print(f"F.scaled_dot_product_attention (bool, True=bak): fark {g1:.2e}; "
      f"is_causal=True: fark {g2:.2e}  eşik {EPS:.0e}: "
      f"{'GEÇTİ' if max(g1, g2) < EPS else 'KALDI'}")
```

- `nn.MultiheadAttention(d, h, bias=False, batch_first=True)`: girdiler (*B*, *T*, *d*) düzeninde, sapmasız.
- `in_proj_weight`: 3*d*×*d*; üç izdüşüm alt alta saklanır. `torch.cat` ile bizim üç ağırlığımızı aynı sırayla (Q, K, V) kopyalarız. `out_proj.weight` `W_O`'dur.
- **Ters kural:** `attn_mask` ve `key_padding_mask` bool olduğunda `True` "bakma" demektir. Bu yüzden maskelerimizin tersi (`~`) verilir. `key_padding_mask` (*B*, *T*) ister: `[:, 0, 0]` ile ara eksenler atılır.
- `average_attn_weights=False`: başlık başına (*B*, *h*, *T*, *T*) ağırlık döner; bizim `son_A` ile doğrudan karşılaştırılır.
- SDPA: bool maskede `True` "bak" demektir (bizim kuralımız); maske ters çevrilmez. `is_causal=True` maskeyi kendisi kurar.

```
=== 11. nn.MultiheadAttention ile sayısal karşılaştırma ===
öz-dikkat (nedensel + dolgu): çıktı farkı 2.78e-16, dikkat farkı 1.67e-16  eşik 1e-12: GEÇTİ
çapraz dikkat: çıktı farkı 1.67e-16  eşik 1e-12: GEÇTİ
F.scaled_dot_product_attention (bool, True=bak): fark 1.67e-16; is_causal=True: fark 1.67e-16  eşik 1e-12: GEÇTİ
```

Beş karşılaştırmanın hepsi 3×10⁻¹⁶ altındadır; eşik 10⁻¹². Sınıfımız, ağırlıkları aynı olduğunda PyTorch'un iki uygulamasıyla aynı sayıyı verir.

#### Bölüm 12: dikkat dropout'u

```
# ================================================================ 12
baslik("12. Dikkat dropout'u")
torch.manual_seed(3)
mdo = MultiHeadAttention(d, h, dropout=0.1)
with torch.no_grad():
    for lin, kaynak in zip((mdo.W_q, mdo.W_k, mdo.W_v, mdo.W_o),
                           (mha.W_q, mha.W_k, mha.W_v, mha.W_o)):
        lin.weight.copy_(kaynak.weight)
    mdo.train()
    S_ = torch.softmax(torch.randn(1, h, T, T), -1)
    Ad = mdo.dropout(S_)
    print("eğitim modu, p=0.1: sıfırlanan oran =", round((Ad == 0).double().mean().item(), 4),
          "| tutulanların ölçeği =", round((Ad[Ad > 0] / S_[Ad > 0]).mean().item(), 4),
          "(1/q =", round(1 / 0.9, 4), ")")
    print("tek örnekte satır toplamları (1'den sapar):", Ad[0, 0].sum(-1).numpy().round(3))
    cok = torch.stack([mdo.dropout(S_) for _ in range(20000)]).mean(0)
    print(f"20000 örnek ortalaması - A en büyük fark: {maxfark(cok, S_):.4f} (beklenen değer A)")
    mdo.eval()
    e1, e2 = mdo(x, maske=nedensel_maske(T)), mdo(x, maske=nedensel_maske(T))
    print(f"değerlendirme modu: iki çağrı farkı {maxfark(e1, e2):.2e}, "
          f"dropoutsuz modelle fark {maxfark(e1, mha(x, maske=nedensel_maske(T))):.2e}")
```

- `mdo`: aynı ağırlıklar, `dropout=0.1` (`q_(drop) = 0,9`).
- `S_`: rastgele bir dikkat matrisi (1, 4, 8, 8) (satırları toplamı 1). `mdo.dropout(S_)` eğitim modunda uygulanır.
- Ölçülenler: sıfırlanan oran (beklenen 0,1); tutulan girişlerin *ã*/*a* oranı (beklenen 1/0,9 = 1,1111); tek örnekte satır toplamları; 20 000 örneğin ortalamasının *A*'dan farkı.
- `mdo.eval()`: iki çağrı aynı olmalı ve dropoutsuz modele eşit olmalı.

```
=== 12. Dikkat dropout'u ===
eğitim modu, p=0.1: sıfırlanan oran = 0.1133 | tutulanların ölçeği = 1.1111 (1/q = 1.1111 )
tek örnekte satır toplamları (1'den sapar): [0.69  0.487 0.972 1.111 0.574 0.855 0.985 0.989]
20000 örnek ortalaması - A en büyük fark: 0.0021 (beklenen değer A)
değerlendirme modu: iki çağrı farkı 0.00e+00, dropoutsuz modelle fark 0.00e+00

şekiller: cikti/0004_maskeler.png cikti/0004_sizinti.png
sürümler: torch 2.15.0+cu132
```

256 girişte sıfırlanan oran 0,1133 (beklenen 0,1; örnek az). Tutulanlar tam 1,1111 ile ölçeklenir. Tek örnekte satır toplamları 0,487 ile 1,111 arasındadır. Ortalama *A*'ya 0,0021 yakınlıkta yakınsar. Değerlendirme modunda dropout yoktur.

#### Şekiller

```
# ================================================================ şekiller
fig, ax = plt.subplots(1, 4, figsize=(14, 3.8))
paneller = [
    (nedensel_maske(8), "Nedensel (T=8)"),
    (Mbir[1, 0], "Nedensel + sağ dolgu (uzunluk 5)"),
    (Msol[1, 0], "Nedensel + sol dolgu (uzunluk 5)"),
    (Mb[0, 0], "Belge sınırı (3 + 2 + 3)"),
]
for a, (m, t) in zip(ax, paneller):
    a.imshow(m.int().numpy(), cmap="Blues", vmin=-0.3, vmax=1.2)
    a.set_title(t, fontsize=10)
    a.set_xlabel("anahtar j")
    a.set_ylabel("sorgu i")
    a.set_xticks(range(8))
    a.set_yticks(range(8))
bos = (~Msol[1, 0].any(-1)).nonzero().flatten()
for i in bos:
    ax[2].text(7.6, int(i), "NaN", color="crimson", fontsize=8, va="center")
fig.suptitle("Maske türleri (koyu = bakabilir, açık = -inf)", fontsize=11)
fig.tight_layout()
fig.savefig(CIKTI / "0004_maskeler.png", dpi=110)

fig, ax = plt.subplots(1, 2, figsize=(9, 4))
for a, (D, t) in zip(ax, [(D_n, "Nedensel maske"), (D_c, "Maskesiz (çift yönlü)")]):
    im = a.imshow(D.numpy(), cmap="viridis")
    a.set_title(t + r": $\|\partial y_t/\partial x_s\|_F$", fontsize=10)
    a.set_xlabel("girdi konumu s")
    a.set_ylabel("çıktı konumu t")
    fig.colorbar(im, ax=a, fraction=0.046)
fig.tight_layout()
fig.savefig(CIKTI / "0004_sizinti.png", dpi=110)
print("\nşekiller:", "cikti/0004_maskeler.png", "cikti/0004_sizinti.png")
print("sürümler: torch", torch.__version__)
```

Birinci şekil dört maskeyi `imshow` ile çizer (Şekil 5); boş satırların yanına "NaN" yazar. İkinci şekil Jacobian normlarını çizer (Şekil 4).

### Sık yapılan hatalar

**Hata 1: contiguous olmadan view.** Belirti: `RuntimeError: view size is not compatible with input tensor's size and stride`. Neden: `transpose` bitişik olmayan bir görünüm verir; `view` bitişik bellek ister. Düzeltme: `transpose(1, 2).contiguous().view(B, T, d)` ya da `reshape(B, T, d)`. Daha sinsi biçimi: `transpose` yapmadan doğrudan `view(B, T, d)` yazmak. Şekil doğru çıkar, hata vermez, ama başlıklar ve konumlar karışır. Kod bölüm 2'deki döngü karşılaştırması bunu yakalar.

**Hata 2: ölçeği √d ile yapmak.** Belirti: dikkat çok düzgün dağılır, model yavaş öğrenir. Neden: her başlığın iç çarpımı *d*ₖ boyutludur; varyansı *d*ₖ'dır (Ders 7.2, Konu 1). √*d*'ye bölmek skorları √*h* kat küçültür. Düzeltme: `math.sqrt(self.dk)`.

**Hata 3: bool maske kuralını karıştırmak.** Belirti: model yalnız geleceğe bakar ya da dolguya bakar; kayıp şüpheli biçimde hızlı düşer veya hiç düşmez. Neden: `nn.MultiheadAttention`'da `True` "bakma", `F.scaled_dot_product_attention`'da `True` "bak" demektir. Düzeltme: projede tek kural seç; kütüphane sınırında açıkça çevir (`~maske`). Sızıntı testini birim testi olarak tut.

**Hata 4: sol dolgu ile NaN.** Belirti: ilk adımdan sonra kayıp `nan`; yalnız bazı batch'lerde. Neden: sol dolgu + nedensel maske boş satır üretir, NaN 0·NaN ile bütün diziye yayılır (kod: 3/8'den 8/8'e). Düzeltme: boş satırı softmax'tan sonra sıfırla ya da −∞ yerine `torch.finfo(dtype).min` kullan.

**Hata 5: −10⁹ ile maskelemek ve yarım duyarlıkta taşma.** Belirti: float16 skorda `masked_fill(mask, -1e9)` hata verir (bu makinede PyTorch 2.15: `value cannot be converted to type c10::Half without overflow`); toplamsal maske olarak eklenen −10⁹ ise float16'ya çevrilince −∞ olur ve boş satır yine NaN üretir. Neden: float16'nın en küçük sonlu değeri −65 504'tür. Düzeltme: sabit sayı yazma; `torch.finfo(S.dtype).min` ya da −∞ + boş satır koruması kullan.

**Hata 6: paketlemede belge sınırını unutmak.** Belirti: doğrulama kaybı paketli ve paketsiz değerlendirmede farklı çıkar. Neden: token'lar önceki ilgisiz belgeye bakar (kod: fark 0,770). Düzeltme: belge sınırı maskesi ya da en azından belge ayırıcı token'ı.

**Hata 7: hedefi kaydırmamak.** Belirti: kayıp hızla sıfıra iner, üretilen metin anlamsızdır. Neden: *t*. çıktı *x*ₜ'yi tahmin eder; *x*ₜ zaten girdide, köşegen izinlidir. Düzeltme: girdi `x_(1..T)`, hedef `x_(2..T+1)` (Ders 7.3, Konu 2).

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** *d* = 768, *h* = 12, sapmasız çok başlı dikkat. *d*ₖ ve parametre sayısı nedir?

a) *d*ₖ = 768, 12·4·768² parametre

b) *d*ₖ = 64, 4·768² = 2 359 296 parametre

c) *d*ₖ = 64, 4·64²·12 = 196 608 parametre

d) *d*ₖ = 64, 3·768² = 1 769 472 parametre

**Soru 2.** Bir katmanda yalnız 3 satırı tamamen maskelenmiş bir dizi NaN verdi. Bir sonraki katmanda neden dizinin bütün konumları NaN olur?

a) Softmax'ın paydası bütün satırlar için ortaktır

b) NaN olan konumlar nedensel maskeyi bozar

c) NaN satırları değer vektörü olur; ağırlık 0 olsa da 0·NaN = NaN

d) `W_O` bütün konumları birbirine karıştırır

**Soru 3.** `nn.MultiheadAttention`'a bool `attn_mask` olarak `torch.tril(torch.ones(T, T, dtype=torch.bool))` verirsen ne olur?

a) Her konum yalnız geleceğine bakar (kendisi de dahil değil); son satır tamamen boş kalır

b) Doğru nedensel maske uygulanır

c) Maske yok sayılır, çift yönlü dikkat yapılır

d) PyTorch tür hatası verir

**Soru 4.** Nedensel maskeli bir dil modeli *T* = 1024 uzunlukta tek bir dizi üzerinde bir ileri geçiş yapıyor. Öğretmen zorlamasıyla kaç sonraki-token tahmini kayba katılır?

a) 1: yalnız son konum

b) 512: maskenin alt yarısı kadar

c) 1024·1025/2: izinli giriş sayısı kadar

d) 1024: her konum kendi sonraki token'ını tahmin eder

**Soru 5.** Çapraz dikkatte sorgu dizisi `T_q = 20`, kodlayıcı dizisi *T*ₖ = 50, *h* = 8, *B* = 4. Dikkat matrisi *A*'nın şekli ve gereken maske nedir?

a) (4, 8, 50, 50); nedensel maske

b) (4, 8, 20, 50); yalnız kodlayıcı dolgusu için anahtar maskesi

c) (4, 8, 20, 20); nedensel + dolgu maskesi

d) (4, 8, 50, 20); maske gerekmez

### Kendin yap

1. **Elle hesap.** Elle örnekte *x*₃'ü (0, 0, 1, 1) yap; öteki her şey aynı. 3. konumun iki başlık çıktısını hesapla. Kodun 1. bölümündeki `X`'i değiştirip doğrula. **Cevap:**  Başlık 1: *q*₃ = (0, 0); bütün skorlar 0; ağırlıklar 1/3. Değerler (1, 0), (0, 1), (0, 0): çıktı (0,3333, 0,3333). Başlık 2: *q*₃ = (1, 1), anahtarlar (0, 1), (1, 0), (1, 1); iç çarpımlar 1, 1, 2. Bu, eski örnekteki başlık 1'in 3. satırıyla aynı skorlardır: ağırlıklar 0,2483, 0,2483, 0,5035. Çıktı 0,2483 (0, 1) + 0,2483 (1, 0) + 0,5035 (1, 1) = (0,7517, 0,7517). Birleşik: (0,3333, 0,3333, 0,7517, 0,7517). İki başlık rol değiştirdi.
2. **Birleşik izdüşüm.** Sınıfı tek `nn.Linear(d, 3 * d)` ile yeniden yaz: `qkv = self.W_qkv(x)`, sonra `q, k, v = qkv.split(d, dim=-1)`. Bu dersin sınıfından ağırlık kopyalayıp çıktıların 10⁻¹² içinde eşit olduğunu göster. Hangi hesap paylaşılır, neden hızlıdır? **Cevap:**  Ağırlık: `W_qkv.weight.copy_(torch.cat([W_q.weight, W_k.weight, W_v.weight]))`; bu, `nn.MultiheadAttention.in_proj_weight`'in düzenidir (kod bölüm 11). `split` son ekseni *d*'lik üç parçaya böler; her parça `xW_Q^T` vb. ile aynıdır, çünkü `[W_Q; W_K; W_V]` satır blokları ayrı ayrı çarpılır (3. bölümün blok kuralı). Fark yuvarlama düzeyinde (10⁻¹⁶ civarı) çıkar. Hızlıdır: üç küçük çarpım yerine tek büyük çarpım yapılır, girdi bir kez okunur. Yalnız öz-dikkatte uygulanabilir; çapraz dikkatte K ve V başka girdiden gelir.
3. **NaN'ı gradyanda yakala.** Kod bölüm 8'deki sol dolgulu batch'le iki katmanlı bir model kur (`guvenli=False`). Yalnız gerçek konumlarda (`Msol`'un dolu satırları) çıktının karesinin ortalamasını kayıp yap; `backward()` çağır. Ağırlık gradyanlarında NaN var mı? Sonra `guvenli=True` ile tekrarla. **Cevap:**  Beklenen: `guvenli=False` ile ikinci katmanın bütün konumları NaN olduğu için (bölüm 8: 8/8) gerçek konumları seçmek kaybı kurtarmaz; kayıp NaN olur, gradyan NaN olur. Tek katmanda kayıp gerçek konumları *indeksleme* ile seçerse ileri değer sonlu kalır, ama gradyan kurtulmaz: `W_V` ve `W_O` gradyanı 0·NaN ile NaN olur (geri geçişte NaN satırlar matris çarpımına girer). Kaybı *maske ile çarpma* (0·NaN) ile hesaplamak ileri değeri de NaN yapar. `guvenli=True` ile NaN yoktur (bölüm 8: NaN sayısı 0). Sonucunu kendi çalıştırmanla doğrula; bu ders bu deneyin çıktısını vermez.

**Medium yazısı fikri.** Başlık: "Dil modeli neden geleceği göremez? Maskelerin dört hali". Üç şekil: (1) Şekil 2 gibi nedensel maske ve kaydırılmış hedef, (2) Şekil 5'teki dört maske, (3) Şekil 4'teki Jacobian ısı haritası ile sızıntı testinin "0 ve 0,297" sonucu.

## Konu 3: Konum kodlama: mutlak ve RoPE

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 ([Ders 0003](0003-gomme-ve-olcekli-nokta-carpimi-dikkat.html)): Konumsuz öz-dikkatte token'ların sırasını *P* permütasyon matrisiyle karıştırırsan çıkışa ne olur?

**Soru 2.** Soru 2 ([Ders 0004](0004-cok-basli-dikkat-ve-maskeleme.html)): Nedensel maske skor matrisine nasıl uygulanır? Bir skora sabit bir sayı eklemek softmax'ı nasıl etkiler?

**Soru 3.** Soru 3 ([Aşama 1, Ders 0002](../../asama-1/lessons/0002-ozayrisim-svd-dusuk-rutbe.html)): *R*ᵀ*R* = *I* olan bir matris iki vektörün iç çarpımını değiştirir mi?

### Neden gerekli

Ders 0003'te konumsuz dikkatin permütasyona eşdeğişir (permutation equivariant) olduğunu ispatladın. Dil modeli için bu kabul edilemez. Sözcük sırası anlamı taşır. Modelin "bu token kaçıncı sırada?" ya da "bu iki token arası kaç adım?" sorusunu cevaplaması gerekir.

Konum bilgisini vermenin üç ailesi vardır:

- **Mutlak konum kodu (absolute position encoding):** her konuma bir vektör verilir ve gömmeye toplanır. Sabit (sinüzoidal) ya da öğrenilmiş olabilir. Orijinal Transformer, BERT ve GPT-2 bunu kullanır.
- **Göreli konum (relative position):** dikkat skoruna, iki token arasındaki uzaklığa bağlı bir terim eklenir. T5 sapması ve ALiBi bu ailedendir.
- **Dönen konum gömmesi (rotary position embedding, RoPE):** sorgu ve anahtar, konumla orantılı bir açıyla döndürülür. Mutlak konumla kodlanır ama skor yalnız göreli konuma bağlı kalır. LLaMA, Qwen, Mistral ve bugünkü açık dil modellerinin çoğu RoPE kullanır.

Bu ders üçünü de kurar. Ağırlık RoPE'dedir: Ders 0006 (bağlam uzatma), Ders 0007 (`Block` sınıfı), Ders 0017 (proje) ve Ders 0031 (M-RoPE) bu derse dayanır. Görü tarafı (ViT'nin öğrenilmiş konum gömmesi ve 2B ara değerleme) [Aşama 5, Ders 0008](../../asama-5/lessons/0008-oz-dikkat-ve-vit.html)'dedir; burada yeniden anlatılmaz. Burada dil modeli tarafı ve nedensel maskeyle birlikte kullanım ele alınır.

### Sezgi

Bir saat düşün. Akrep ve yelkovanın açısı saati gösterir. Saat 3:00 ile 4:00 arasındaki fark, 7:00 ile 8:00 arasındaki farkla aynıdır: ibre aynı açı kadar döner. Açı mutlak zamanı, açı farkı geçen süreyi gösterir.

RoPE bu fikri sorgu ve anahtar vektörlerine uygular. Vektörün boyutları ikişer ikişer çiftlenir. Her çift bir düzlemdir. Konum *m*'deki vektörün her çifti *mθ*ⱼ açısıyla döner. Sorgu *m*'de, anahtar *n*'de ise ikisinin arasındaki açı (*m* − *n*)*θ*ⱼ kadar değişir. İç çarpım açı farkını görür; mutlak açıları görmez. Şekil 1 bunu tek çift için gösterir.

![RoPE: iki konum çiftinde sorgu ve anahtarın dönmesi, açı farkı aynı](gorsel/k3-sek-01.png)

*Şekil 1. Tek çiftte RoPE, *θ* = 30°. Kesikli çizgiler konumsuz *q* (20°) ve *k* (−20°). Solda *q* 60°, *k* 30° döner. Sağda *q* 150°, *k* 120° döner. Mutlak açılar değişir, ama *m* − *n* = 1 olduğu için aradaki açı iki durumda da 40° + 30° = 70°'dir. Uzunluklar değişmez; iç çarpım ‖*q*‖‖*k*‖cos 70° olarak kalır.*

Mutlak kod ise farklı çalışır: konum vektörü gömmeye *toplanır*. Toplama, sorgu-anahtar iç çarpımında içerik ve konumu karıştıran dört terim üretir. Göreli yöntemler konumu skora ekler. RoPE konumu *çarpımla* verir. Şekil 2 konum bilgisinin üç yöntemde nereye girdiğini gösterir.

![Konum bilgisinin girdiği yer: mutlak, ALiBi, RoPE](gorsel/k3-sek-02.png)

*Şekil 2. Konum bilgisinin girdiği yer (turuncu kutu). (a) Mutlak kod girişe bir kez toplanır. (b) ALiBi skora uzaklıkla orantılı negatif sapma ekler. (c) RoPE izdüşümden sonra sorgu ve anahtarı döndürür; değer vektörüne dokunmaz.*

### Matematik: adım adım

**Gösterim.** *T*: dizi uzunluğu. *d*: konum kodunun ya da başlığın boyutu (çift sayı). *p*, *m*, *n*: konum (0'dan sayılır); RoFormer'a uyarak sorgu konumu *m*, anahtar konumu *n*. *ω*ᵢ: sinüzoidal kodun frekansı. *θ*ⱼ: RoPE'nin *j*'inci çiftinin frekansı. Bu derste *θ* parametre değil, *açı frekansıdır* (makalenin gösterimi). *b*: taban (base), varsayılan 10000. Karmaşık birim i ile yazılır; çift indisi *j*'dir, karışmasın diye. *z*\*: *z*'nin eşleniği. Re[*z*]: gerçel kısım. *L* harfi kayba ayrılmıştır; RoFormer en büyük dizi uzunluğunu *L* ile yazar, biz *T*ₘₐₓ yazıyoruz.

#### 1. Konum neden ayrıca verilmeli

Ders 0003'teki ispat: `f(X) = softmax(XW_Q W_K^T X^T/√(d_k)) XW_V` için *f*(*PX*) = *Pf*(*X*). Hiçbir ağırlık matrisi konuma bağlı değildir; her token aynı işlemden geçer. Nedensel maske (Ders 0004) bunu kısmen kırar: *t*'inci token yalnız ilk *t* token'ı görür, dolayısıyla bir sayım sinyali dolaylı olarak oluşabilir. Ama bu zayıf ve dolaylı bir sinyaldir. Açık bir konum bilgisi gerekir. RoFormer bunu genel biçimde yazar (§2.1, denklem 1): sorgu, anahtar ve değer, token gömmesi *x* ve konumun fonksiyonudur: `q_m = f_q (x_m, m)`, *k*ₙ = *f*ₖ(*x*ₙ, *n*), *v*ₙ = *f*ᵥ(*x*ₙ, *n*). Bütün yöntemler bu *f*'lerin seçimidir.

#### 2. Sinüzoidal konum kodu

"Attention Is All You Need" §3.5'teki tanım. Konum *p* için *d* boyutlu vektör PE(*p*):

![Formül: \mathrm{PE}(p)_{2i} = \sin(p\,\omega_i), \qquad \mathrm{PE}(p)_{2i+1} = \cos(p\,\omega_i), \qquad \omega_i = 10000^{-2i/d}, \quad i = 0, 1, \dots, \tfrac{d}{2}-1.](gorsel/k3-form-01.png)

**Frekansların geometrik dizisi.** Ardışık iki frekansın oranı: `ω_(i+1)/ω_i = 10000^(−2(i+1)/d)/10000^(−2i/d) = 10000^(−2/d)`. Oran *i*'ye bağlı değildir; frekanslar geometrik dizidir. Dalga boyu (wavelength) `λ_i = 2π/ω_i = 2π·10000^(2i/d)`. *i* = 0'da 2*π* ≈ 6,28 konum. En büyük *i* = *d*/2 − 1'de `2π·10000^((d−2)/d)`. Makale "2*π*'den 10000·2*π*'ye" der; bu üst uç *d* büyüdükçe yaklaşılan sınırdır. *d* = 16 için kod en uzun dalga boyunu 19 869,2 ölçer (`2π·10000^(0,875)`); 2*π*·10000 = 62 831,9'a ulaşmaz.

**Neden geometrik?** İkili sayma gibi düşün. En hızlı boyut her konumda değişir; en yavaş boyut binlerce konum boyunca az değişir. Hızlı boyutlar yakın konumları ayırır, yavaş boyutlar uzak konumları ayırır. Geometrik dizi her ölçeğe eşit sayıda boyut ayırır (Şekil 4'in sol yarısı).

**Gömmeye toplama.** Kod gömmeyle aynı boyuttadır ve ona toplanır: *h*ₚ⁽⁰⁾ = *x*ₚ + PE(*p*). Orijinal model ayrıca gömme ağırlıklarını `√(d_(model))` ile çarpar (§3.4). Makale gerekçe vermez; yaygın yorum şudur: bu çarpım, küçük ilklendirilen gömmenin ±1 aralığındaki konum kodu tarafından bastırılmasını önler. RoFormer bu toplamayı genel biçimde denklem 3 olarak yazar: *f*ₜ(*x*ᵢ, *i*) = *W*ₜ(*x*ᵢ + *p*ᵢ), *t* ∈ {*q*, *k*, *v*}; denklem 4 sinüzoidal seçimdir.

#### 3. Sabit kayma sinüzoidal kod üzerinde bir dönmedir (ispat)

**Önerme.** Her sabit *k* için *p*'den bağımsız bir *M*ₖ ∈ ℝᵈˣᵈ vardır ve her *p* için PE(*p* + *k*) = *M*ₖ PE(*p*) olur. *M*ₖ bir dönme matrisidir (dik, determinantı 1).

Vaswani ve ark. bunu iddia eder ("PEₚₒₛ₊ₖ, PEₚₒₛ'un doğrusal fonksiyonu olarak yazılabilir", §3.5) ama ispatlamaz. İspat:

![Türetme kartı: 3. Sabit kayma sinüzoidal kod üzerinde bir dönmedir (ispat)](gorsel/k3-tur-01.png)

*Türetme kartı: Sabit kayma sinüzoidal kod üzerinde bir dönmedir (ispat) (adımlar numaralı).*

**Sonuç 1: iç çarpım yalnız kaymaya bağlıdır.** PE(*p*)ᵀPE(*p* + *k*) = Σᵢ[sin *a* sin(*a* + *c*) + cos *a* cos(*a* + *c*)] = Σᵢ cos(*kω*ᵢ). Kullanılan kural: cos(*x* − *y*) = cos *x* cos *y* + sin *x* sin *y*, burada *x* = *a* + *c*, *y* = *a*. Sonuç *p*'ye bağlı değildir. Ama cos çift fonksiyondur: *k* ile −*k* aynı değeri verir. Yani bu iç çarpım "önde mi arkada mı" sorusunu cevaplayamaz.

**Sonuç 2: bu özellik modelin içinde korunmaz.** Skor `q_m^T k_n = (x_m + p_m)^T W_q^T W_k (x_n + p_n)`'dir. Açınca dört terim çıkar (RoFormer denklem 6): içerik-içerik, içerik-konum, konum-içerik, konum-konum. `W_q^T W_k` dönme matrislerine uymak zorunda değildir. Sonuçta skor mutlak konumlara da bağlı kalır. Göreli konum "öğrenilebilir" ama garanti değildir. RoPE bu boşluğu kapatır.

> **Sonuç: sinüzoidal kod.** PE(*p*)₂ᵢ = sin(*p* *ω*ᵢ), PE(*p*)₂ᵢ₊₁ = cos(*p* *ω*ᵢ), `ω_i = 10000^(−2i/d)` (geometrik dizi). Kayma *k*, *p*'den bağımsız bir dönme *M*ₖ'dır. Kod, gömmeye toplanır.

#### 4. Öğrenilmiş mutlak konum gömmesi

Sabit fonksiyon yerine her konum için bir vektör öğrenilir: `P ∈ ℝ^(T_max×d)`, *h*ₚ⁽⁰⁾ = *x*ₚ + *P*ₚ. PyTorch'ta bu bir `nn.Embedding(T_max, d)`'dir. BERT, GPT ve GPT-2 bunu kullanır; GPT-2'nin bağlamı 1024 token'dır (GPT-2 raporu §2.3), konum tablosu da 1024 satırlıktır. Vaswani ve ark. iki yöntemi denedi ve "neredeyse aynı" sonuç buldu (Tablo 3, satır E).

**Eğitim uzunluğunun ötesine genelleyememe.** İki ayrı neden vardır:

1. **Satır yoktur.** Konum *T*ₘₐₓ ve ötesi için tabloda satır yoktur. Kod 2. bölümde 32 satırlık tabloya konum 40 verilince `IndexError` alır. Model daha uzun girdiyi hiç işleyemez.
2. **Satır vardır ama eğitilmemiştir.** Eğitim hep `T_(eğitim) < T_max` uzunluğunda dizilerle yapılırsa, `p ≥ T_(eğitim)` satırları hiç gradyan almaz. Ders 0003'te gördüğün kural: gömme tablosunda yalnız kullanılan satırlar güncellenir. Kod 2. bölümde 16 uzunluklu dizilerle 32 satırın yalnız 16'sı gradyan alır; kalan 16 satırın gradyan normu 0'dır. O satırlar ilklendirmedeki rastgele değerlerini korur.

Vaswani ve ark. sinüzoidal sürümü "eğitimdekinden uzun dizilere dış değerleme yapabilir" diye seçti (§3.5). Bu bir umuttu; sonraki çalışmalar onu doğrulamadı. Position Interpolation makalesi (§1) RoPE dahil yaygın kodların dış değerlemesinin zayıf olduğunu, YaRN (§1) hiçbir yöntemin eğitim uzunluğunun çok ötesine genelleyemediğini yazar. Sinüzoidal kodda da `p > T_(eğitim)` için *x*ₚ + PE(*p*) vektörleri ağın hiç görmediği girdilerdir. Ders 0006 bu sorunu RoPE için ölçer.

#### 5. Göreli konum fikri ve ALiBi

**Fikir.** Dilde çoğu ilişki mutlak konuma değil uzaklığa bağlıdır. "Önceki sözcüğün öznesi" 5. konumda da 500. konumda da aynı ilişkidir. Göreli yöntemler bu yüzden doğrudan skora *m* − *n*'ye bağlı bir terim koyar. RoFormer §2.3 aileyi özetler:

- Shaw ve ark. (denklem 5): anahtara ve değere öğrenilen *p̃*ᵣ vektörü eklenir; *r* = clip(*m* − *n*, *r*ₘᵢₙ, *r*ₘₐₓ). Belli bir uzaklıktan sonra hassas uzaklık bilgisinin yararsız olduğu varsayılır.
- Transformer-XL (Dai ve ark., denklem 7): denklem 6'nın dört teriminde mutlak *p*ₙ yerine göreli *p̃*ₘ₋ₙ, mutlak *p*ₘ yerine öğrenilen *u*, *v* vektörleri.
- T5 (Raffel ve ark., denklem 8): `q_m^T k_n = x_m^T W_q^T W_k x_n + b_(i,j)`; `b_(i,j)` uzaklık kovasına (bucket) bağlı öğrenilen bir sayıdır.

**ALiBi (Attention with Linear Biases; Press ve ark., "Train Short, Test Long", 2022).** Bu kaynak indirilmedi; adla anılır. Yöntem:

![Türetme kartı: 5. Göreli konum fikri ve ALiBi](gorsel/k3-tur-02.png)

*Türetme kartı: Göreli konum fikri ve ALiBi (adımlar numaralı).*

**Etkisi.** "Önce hatırla" Soru 2'deki kural: skora −*s*ₕ(*i* − *j*) eklemek ağırlığı `e^(−s_h(i−j))` ile çarpar. Uzak token üstel olarak bastırılır. Büyük eğimli başlık yerel bağlama bakar; küçük eğimli başlık uzak bağlamı görebilir. Sapma yalnız *i* − *j*'ye bağlıdır (kod 3. bölümde `B_(i+1,j+1) − B_(i,j) = 0`). Hiç parametre yoktur. Uzun girdide yeni bir değer üretmez, yalnız daha büyük uzaklıkla aynı doğruyu sürdürür. Bu yüzden ALiBi'nin sınırlı bir dış değerlemesi vardır (YaRN §1; PI §1). Bedeli: güçlü bir yakınlık önyargısı (recency bias); uzaktaki tek bir bilgiye bakmak zorlaşır.

> **Sonuç: göreli konum.** Göreli yöntemler skora *m* − *n*'ye bağlı bir terim ekler. ALiBi bu terimi −*s*ₕ(*i* − *j*) doğrusu olarak sabitler; eğimler `2^(−8h/H)`.

#### 6. RoPE: hedef koşul

RoFormer başka bir yol seçer (§3.1, denklem 11). Toplama yerine, `f_q` ve *f*ₖ'yı öyle seç ki iç çarpım *yalnız* içerik ve göreli konuma bağlı olsun:

![Formül: \langle f_q(x_m, m),\ f_k(x_n, n)\rangle = g(x_m, x_n, m-n).](gorsel/k3-form-02.png)

Bu bir denklemdir; bilinmeyenler `f_q`, *f*ₖ ve *g* fonksiyonlarıdır. Kısaltma: `q = W_q x_m`, *k* = *W*ₖ*x*ₙ (konumsuz izdüşümler). Hedef koşul müfredattaki yazımla ⟨*f*(*q*, *m*), *f*(*k*, *n*)⟩ = *g*(*q*, *k*, *m* − *n*) olur.

#### 7. 2B durumda karmaşık sayıyla türetme

RoFormer §3.4.1'i izliyoruz (denklem 20-33). *d* = 2 olsun. Düzlemdeki *v* = (*v*₁, *v*₂) vektörünü karmaşık sayı *ṽ* = *v*₁ + i *v*₂ ile eşle.

**Ön bilgi: iç çarpım karmaşık çarpımla.** *ũ* *ṽ*\* = (*u*₁ + i*u*₂)(*v*₁ − i*v*₂) = (*u*₁*v*₁ + *u*₂*v*₂) + i (*u*₂*v*₁ − *u*₁*v*₂). Gerçel kısım iç çarpımdır: ⟨*u*, *v*⟩ = Re[*ũ* *ṽ*\*]. Sanal kısım da işaretli alandır (2B çapraz çarpım).

**Varsayımlar.** (V1) RoFormer gibi biz de koşulu karmaşık sayının tamamına koyarız: `f_q (q, m) f_k (k, n)* = g(q, k, m − n)`. Bu, yalnız gerçel kısım koşulundan daha güçlüdür; gerçel kısım eşitliği bundan çıkar. (V2) Başlangıç koşulu (denklem 22): konum 0'da kodlama hiçbir şey yapmaz: `f_q (q, 0) = q`, *f*ₖ(*k*, 0) = *k*. (V3) Konumlar tam sayıdır.

Not: makale denklem 21 ve 24'te *n* − *m* yazar, denklem 11'de *m* − *n*. Biz baştan sona `f_q f_k*` ve *m* − *n* kullanıyoruz; sonuç aynıdır.

![Türetme kartı: 7. 2B durumda karmaşık sayıyla türetme](gorsel/k3-tur-03.png)

*Türetme kartı: 2B durumda karmaşık sayıyla türetme (adımlar numaralı).*

**Matris biçimi (denklem 13).** `e^imθ = cos mθ + i sin mθ` (Euler). (*q*₁ + i*q*₂)(cos *mθ* + i sin *mθ*) = (*q*₁ cos *mθ* − *q*₂ sin *mθ*) + i (*q*₁ sin *mθ* + *q*₂ cos *mθ*). Gerçel ve sanal kısımları vektör olarak yaz:

![Formül: f_q(q, m) = \begin{pmatrix}\cos m\theta & -\sin m\theta\\ \sin m\theta & \cos m\theta\end{pmatrix}\begin{pmatrix}q_1\\ q_2\end{pmatrix} = R(m\theta)\,q.](gorsel/k3-form-03.png)

Karmaşık sayıyla çarpmak düzlemde dönmedir. RoPE adındaki "rotary" buradan gelir.

> **Sonuç: 2B RoPE.** Hedef koşul, başlangıç koşulu ve kararlılık (uzunluk korunur) birlikte tek çözüm verir: `f(q, m) = q e^imθ`, yani *q*'yu *mθ* kadar döndür. Skor: `Re[q k* e^(i(m−n)θ)]`.

#### 8. *d* boyuta genelleme

İç çarpım boyutlar üzerinde bir toplamdır: *q*ᵀ*k* = Σⱼ(*q*₂ⱼ*k*₂ⱼ + *q*₂ⱼ₊₁*k*₂ⱼ₊₁). Her çift ayrı bir 2B problemdir. Her çifte 2B çözümü kendi frekansıyla uygula (RoFormer §3.2.2, denklem 14-15):

![Formül: f_{\{q,k\}}(x_m, m) = R^d_{\Theta,m}\,W_{\{q,k\}}\,x_m, \qquad R^d_{\Theta,m} = \mathrm{diag}\big(R(m\theta_0),\ R(m\theta_1),\ \dots,\ R(m\theta_{d/2-1})\big),](gorsel/k3-form-04.png)

![Formül: \theta_i = b^{-2i/d}, \qquad b = 10000, \qquad i = 0, 1, \dots, \tfrac{d}{2}-1.](gorsel/k3-form-05.png)

Bundan sonra çift indisini *j* ile yazıyoruz: `θ_j = b^(−2j/d)`. `R(α) = [(cosα, −sinα); (sinα, cosα)]`. Makale denklem 15'te 1'den sayar: `θ_i = 10000^(−2(i−1)/d)`, *i* = 1, …, *d*/2. Küme aynıdır. §3.3'te ise 0'dan sayan `10000^(−2i/d)` yazımını kullanır. Frekanslar sinüzoidal koddakiyle aynı geometrik dizidir; RoPE her başlığın boyutu *d*ₖ üzerinde çalışır, model boyutu üzerinde değil.

Kalan matris elemanları sıfırdır. Matris seyrek, blok köşegendir: her çift kendi düzleminde, kendi hızıyla döner. *θ*₀ = 1 radyan/konum en hızlı çifttir; `θ_(d/2−1) ≈ 1/b` en yavaş çifttir.

#### 9. *R*ₘᵀ*R*ₙ = *R*ₙ₋ₘ (ispat)

*R*ₘ ile `R_(Θ,m)^d`'yi kısaltıyoruz.

![Türetme kartı: 9. RₘᵀRₙ = Rₙ₋ₘ (ispat)](gorsel/k3-tur-04.png)

*Türetme kartı: RₘᵀRₙ = Rₙ₋ₘ (ispat) (adımlar numaralı).*

**İşaret önemlidir.** *R*ₙ₋ₘ ile *R*ₘ₋ₙ aynı değildir (*R*(−*α*) = *R*(*α*)ᵀ). Sinüzoidal koddaki Σ cos(*kω*ᵢ)'nin aksine RoPE skoru "anahtar 3 adım geride" ile "3 adım ileride"yi ayırır. Kod 7. bölümde *m* − *n* = 3 için skor −5,3048, *m* − *n* = −3 için −5,0400 çıkar.

> **Sonuç: göreli konum özelliği.** *R*ₘᵀ*R*ₙ = *R*ₙ₋ₘ ve *R*ₘᵀ*R*ₘ = *I*. Bu yüzden (*R*ₘ*q*)ᵀ(*R*ₙ*k*) = *q*ᵀ*R*ₙ₋ₘ*k*: skor mutlak konumu görmez, yalnız farkı görür.

#### 10. RoPE *Q* ve *K*'ya uygulanır, *V*'ye uygulanmaz

RoPE izdüşümden sonra, skordan önce uygulanır. Her katmanda ve her başlıkta tekrarlanır (Şekil 2c). Değer vektörü döndürülmez: *v*ₙ = *W*ᵥ*x*ₙ. RoFormer denklem 14 yalnız `f_q` ve *f*ₖ'yı tanımlar; değer konumsuz kalır. Transformer-XL de değerden konumu çıkarır (RoFormer §2.3).

**Neden?** Hedef yalnız skorun göreli olmasıdır. Değeri de döndürseydik çıkış *o*ₘ = Σₙ *a*ₘₙ*R*ₙ*v*ₙ olurdu. Bütün konumları *s* kaydır: skorlar değişmez (9. bölüm), ama *R*ₙ₊ₛ*v*ₙ = *R*ₛ*R*ₙ*v*ₙ olur. Çıkış *o*′ₘ = *R*ₛ *o*ₘ olur: mutlak kaymaya bağlı bir dönme taşır. Sonraki `W_O` katmanı *s*'yi bilmediği için aynı içeriği farklı vektörler olarak görür. Kod 8. bölüm: *V* döndürülmezse 0 ve 37 kaymalı çıkışlar 1,6×10⁻¹⁵ farkla aynıdır; döndürülürse fark 2,449'dur ve *O*₃₇ = *R*₃₇*O*₀ eşitliği 3×10⁻¹⁵ ile tutar.

**KV önbelleği (Ders 0013 ve 0017).** Anahtarlar döndürüldükten sonra önbelleğe yazılır. Yeni token'ın konumu, önbellekteki token sayısıdır. Konumu her adımda 0'dan başlatmak sık bir hatadır (Hata 4).

#### 11. Uzun vadeli sönüm

RoFormer §3.3 ve §3.4.3 bir özellik daha gösterir: `θ_j = b^(−2j/d)` seçimiyle, skorun bir üst sınırı göreli uzaklık arttıkça azalır. Adımlar:

![Türetme kartı: 11. Uzun vadeli sönüm](gorsel/k3-tur-05.png)

*Türetme kartı: Uzun vadeli sönüm (adımlar numaralı).*

**Sınırlar (açıkça).** (a) Bu bir *üst sınırdır*, skorun kendisi değildir. Belirli *q*, *k* için skor uzakta da büyük olabilir. (b) Sınır tekdüze azalmaz; salınır. Kod 11. bölüm *d* = 128 için 0-250 arasında 31 yerel tepe sayar. (c) Ortalama eğilim azalır: 0'da 32,5; 10'da 17,95; 100'de 10,23; 1000'de 4,47. Şekil 5 bunu gösterir. Model sönümü kullanmak zorunda değildir; ağırlıklar *h*ⱼ'yi istediği gibi ayarlayabilir. Sönüm, "uzak token'lar daha az ilişkilidir" sezgisine uyan bir başlangıç eğilimidir.

#### 12. Bitişik çift ve yarı bölünmüş çift düzenleri

Matematik yalnız "boyutlar çiftlere ayrılır" der; hangi boyutların çift olacağını söylemez. İki yaygın düzen vardır (Şekil 3):

- **Bitişik çift (interleaved):** (*x*₀, *x*₁), (*x*₂, *x*₃), …; *j*'inci çift (*x*₂ⱼ, *x*₂ⱼ₊₁), frekansı *θ*ⱼ. RoFormer denklem 15 ve 34 bu düzendedir. YaRN §2.1 de karmaşık eşlemeyi böyle tanımlar (denklem 3-4). Meta'nın özgün LLaMA koduyla GPT-J bu düzeni kullanır.
- **Yarı bölünmüş çift (half-split, "rotate\_half"):** `(x_0, x_(d/2)), (x_1, x_(d/2+1)), …`; *j*'inci çift `(x_j, x_(j+d/2))`, frekansı *θ*ⱼ. GPT-NeoX ve Hugging Face Transformers'taki LLaMA uygulaması bu düzendedir. Kurulu transformers 5.23'te `modeling_llama.py` içindeki `rotate_half` fonksiyonu (*a*, *b*) ↦ (−*b*, *a*) yapar; cos tablosu `torch.cat((freqs, freqs))` ile kurulur.

![Bitişik çift ve yarı bölünmüş çift düzenleri, d = 8](gorsel/k3-sek-03.png)

*Şekil 3. *d* = 8 için iki düzen. Üstte çift komşu boyutlardır. Altta çift, ilk yarıdaki bir boyut ile ikinci yarıdaki karşılığıdır. Frekanslar aynıdır; yalnız hangi iki boyutun birlikte döndüğü değişir.*

**İki düzen eşdeğerdir.** *π* = (0, 2, 4, …, *d* − 2, 1, 3, …, *d* − 1) permütasyonu olsun ve *P* onun matrisi olsun: `(Px)_j = x_(π(j))`. *Px*'te *j* ve *j* + *d*/2 konumlarında *x*₂ⱼ ve *x*₂ⱼ₊₁ durur. Yani yarı bölünmüş düzen *Px*'e uygulanınca bitişik düzenin çiftlerini görür: yarıₘ(*Px*) = *P* bitişikₘ(*x*). Skor permütasyondan etkilenmez: (*Pa*)ᵀ(*Pb*) = *a*ᵀ*P*ᵀ*Pb* = *a*ᵀ*b*. `Pq = (PW_q)x` olduğundan, düzeni değiştirmenin yolu `W_q` ve *W*ₖ'nın satırlarını (her başlık içinde) *π* ile yeniden dizmektir. *W*ᵥ ve `W_O` değişmez.

**Ağırlık uyumsuzluğu hatası.** Bitişik düzenle eğitilmiş ağırlıkları yarı bölünmüş koda permütasyonsuz yüklersen hiçbir hata mesajı çıkmaz. Şekiller tutar. Ama yanlış boyutlar birlikte döner. *m* = *n*'de dönme sadeleşir, köşegen skorlar doğru kalır; köşegen dışı skorlar bozulur. Kod 10. bölüm: köşegen farkı 4×10⁻¹⁵, köşegen dışı en büyük fark 28,9, dikkat olasılıklarında en büyük fark 0,469. Model saçma metin üretir ya da perplexity patlar. Satırları *π* ile dizince fark 2×10⁻¹⁶ olur. Meta biçimindeki LLaMA ağırlıkları Hugging Face biçimine dönüştürülürken `W_q` ve *W*ₖ için bu yeniden diziliş yapılır.

#### 13. Verimli uygulama

*R*ₘ*x*'i matrisle hesaplamak israftır: *d*×*d* matrisin yalnız 2*d* elemanı sıfırdan farklıdır. RoFormer §3.4.2 (denklem 34) eleman bazlı biçimi verir. *j*'inci bloğu aç:

![Formül: R(m\theta_j)\begin{pmatrix}x_{2j}\\ x_{2j+1}\end{pmatrix} = \begin{pmatrix}x_{2j}\cos m\theta_j - x_{2j+1}\sin m\theta_j\\ x_{2j+1}\cos m\theta_j + x_{2j}\sin m\theta_j\end{pmatrix} = \begin{pmatrix}x_{2j}\\ x_{2j+1}\end{pmatrix}\cos m\theta_j + \begin{pmatrix}-x_{2j+1}\\ x_{2j}\end{pmatrix}\sin m\theta_j.](gorsel/k3-form-06.png)

Bütün çiftleri yan yana yazınca: *R*ₘ*x* = *x*⊙*c*ₘ + dondur(*x*)⊙*s*ₘ. Burada ⊙ eleman bazlı çarpımdır, *c*ₘ = (cos *mθ*₀, cos *mθ*₀, cos *mθ*₁, cos *mθ*₁, …), *s*ₘ aynı biçimde sinüs; dondur(*x*) = (−*x*₁, *x*₀, −*x*₃, *x*₂, …). Yarı bölünmüş düzende `c_m = (cos mθ_0, …, cos mθ_(D−1), cos mθ_0, …)` ve dondur(*a*, *b*) = (−*b*, *a*).

- **cos/sin önbelleği.** *c*ₘ ve *s*ₘ yalnız konuma ve frekansa bağlıdır; içeriğe bağlı değildir. Model başında bir kez (*T*ₘₐₓ, *d*) tablo olarak hesaplanır. Bütün katmanlar ve başlıklar aynı tabloyu okur. Dizideki konumlarla satır seçilir.
- **Maliyet.** Vektör başına eleman bazlı yol 3*d* işlem (iki çarpım, bir toplam), matris yolu 2*d*² işlem. *d* = 128'de oran 85'tir. Bellek: tablo 2*T*ₘₐₓ*d* sayı, matrisler *T*ₘₐₓ*d*² sayı. Kod 12. bölüm: *T* = 2048, *d* = 128 için 2,0 MiB'a karşı 128,0 MiB.
- **Duyarlık.** Açı *mθ*ⱼ büyük olabilir (*m* binlerce, *θ*₀ = 1). Açıyı float32 ile hesapla, sonra cos/sin değerini modelin türüne çevir. Hugging Face de `inv_freq` ve açıyı float32 hesaplar (kod 9. bölüm). bfloat16'nın 7 bitlik kesirli kısmı (gizli bitle 8 bit duyarlık) yalnız 256'ya kadar tam sayıları tam saklar. Adım 256'dan sonra 2 olur ve her ikinin kuvvetinde iki katına çıkar; 4096-8191 arasında adım 32'dir (Hata 3).

> **Sonuç: uygulama.** *R*ₘ*x* = *x*⊙cos+dondur(*x*)⊙sin. cos/sin tablosu bir kez, float32'de hesaplanır. Yalnız *q* ve *k* döner. Düzen (bitişik ya da yarı) ağırlıklarla aynı olmalıdır.

### Elle örnek

#### Örnek 1: sinüzoidal kayma, *d* = 2, *ω* = 1

- PE(1) = (sin 1, cos 1) = (0,8415; 0,5403).
- PE(2) = (sin 2, cos 2) = (0,9093; −0,4161).
- `M₁ = [(cos 1, sin 1); (−sin 1, cos 1)] = [(0,5403, 0,8415); (−0,8415, 0,5403)]`.
- *M*₁ PE(1): birinci satır 0,5403·0,8415 + 0,8415·0,5403 = 2·0,45466 ≈ 0,9093. İkinci satır −0,8415² + 0,5403² = −0,70812 + 0,29192 = −0,41620 ≈ cos 2 = −0,4161 (fark dört basamaklı girdilerin yuvarlamasından gelir). Sonuç PE(2)'dir.

#### Örnek 2: RoPE, *d* = 2, *θ* = *π*/4 (45°)

*q* = (1, 2), *k* = (2, 1). Konumsuz iç çarpım *q*ᵀ*k* = 2 + 2 = 4. cos 45° = sin 45° = √2/2 ≈ 0,7071.

**Konumlar *m* = 2, *n* = 1.**

![Türetme kartı: Örnek 2: RoPE, d = 2, θ = π/4 (45°)](gorsel/k3-tur-06.png)

*Türetme kartı: Örnek 2: RoPE, d = 2, θ = π/4 (45°) (adımlar numaralı).*

**Konumlar *m* = 5, *n* = 4** (fark yine 1).

![Türetme kartı: Örnek 2: RoPE, d = 2, θ = π/4 (45°)](gorsel/k3-tur-07.png)

*Türetme kartı: Örnek 2: RoPE, d = 2, θ = π/4 (45°) (adımlar numaralı).*

**Karmaşık yol.** *q̃* = 1 + 2i, *k̃* = 2 + i, *k̃*\* = 2 − i.

- *q̃k̃*\* = (1 + 2i)(2 − i) = 2 − i + 4i − 2i² = 4 + 3i. Gerçel kısım 4: konumsuz iç çarpım.
- *m* − *n* = 1: `e^(iπ/4) = 0,7071(1 + i)`. (4 + 3i)·0,7071(1 + i) = 0,7071(4 + 4i + 3i − 3) = 0,7071(1 + 7i). Gerçel kısım 0,7071. İki gerçek hesapla aynı.
- *m* − *n* = 2 (*m* = 3, *n* = 1): `e^(iπ/2) = i`. (4 + 3i)i = −3 + 4i. Skor −3.
- *m* − *n* = −1 (*m* = 1, *n* = 2): `e^(−iπ/4) = 0,7071(1 − i)`. (4 + 3i)·0,7071(1 − i) = 0,7071(4 − 4i + 3i + 3) = 0,7071(7 − i). Skor 4,9497. +1 ile −1 farklı sonuç verir: RoPE yönü ayırır.

![Tablo](gorsel/k3-tab-01.png)

Kodun 1. ve 4. bölümleri bu tabloyu ve Örnek 1'i birebir yazdırır.

### Kod: iki yoldan RoPE ve doğrulama

Dosya: `asama-7/kod/0005_rope.py`. Çalıştırma (depo kökünden): `asama-7\.venv-gpu\Scripts\python.exe asama-7\kod\0005_rope.py`. Yalnız CPU; bu makinede yaklaşık 13 saniye. Tohum sabit (`torch.manual_seed(0)`). Ortam: Python 3.12.10, torch 2.15.0+cu132, NumPy 2.5.4, Matplotlib 3.11.2, transformers 5.23.0 (sürümler çıktının ilk satırında, kurulu paketten okunur). Doğrulamalar float64 ile yapılır; float32 ayrıca denetlenir.

**Fonksiyonlar.**

- `esik(ad, deger, sinir)`: ölçülen hatayı ve eşiği yazar. Eşik aşılırsa `assert` betiği durdurur. Çıktıdaki her "GEÇTİ" satırı bir doğrulamadır.
- `sinuzoidal(T, d, b)`: Bölüm 2'nin formülü. `p[:, None] * w` broadcast ile (*T*, *d*/2) açı tablosu kurar. `PE[:, 0::2]` çift sütunlara sinüs, `PE[:, 1::2]` tek sütunlara kosinüs yazar.
- `kayma_matrisi(k, w)`: Bölüm 3'teki *M*ₖ. Her çift için `[(cos kω, sin kω); (−sin kω, cos kω)]` bloğunu köşegene koyar.
- `frekanslar(d, b)`: `θ_j = b^(−2j/d)`. `torch.arange(0, d, 2)` 2*j* değerlerini verir; bölü *d* ile üs 2*j*/*d* olur.
- `rope_karmasik(x, pos, b)`: **birinci yol**. `x.reshape(..., d//2, 2)` son boyutu çiftlere böler; `view_as_complex` her çifti *x*₂ⱼ + i*x*₂ⱼ₊₁ sayısına çevirir (bitişik düzen). `torch.polar(1, aci)` `e^(imθ_j)`'dir. Çarpım dönmedir (Bölüm 7). `view_as_real` ve `reshape` sonucu geri gerçek vektöre açar.
- `cos_sin_onbellek(T, d, b, duzen)`: Bölüm 13'teki tablo. Bitişik düzende her açı iki kez yan yana (`repeat_interleave`), yarı düzende tablo iki kez arka arkaya (`cat`).
- `dondur_bitisik` ve `dondur_yari`: denklem 34'ün ikinci vektörü. Bitişikte (*x*₀, *x*₁, …) ↦ (−*x*₁, *x*₀, …): `stack([-tek, cift], -1).flatten(-2)` iki diziyi sırayla karıştırır. Yarıda (*a*, *b*) ↦ (−*b*, *a*).
- `rope_gercek(x, cos, sin, duzen)`: **ikinci yol**. *x*⊙cos+dondur(*x*)⊙sin. Karmaşık sayı ve matris kullanmaz.
- `rope_matrisi(m, d, b)`: üçüncü, referans yol. `R_(Θ,m)^d`'yi açıkça kurar (denklem 15). Yalnız doğrulama içindir.
- `dondur2(v, aci)`: elle örnek için 2B dönme.

**Bölümler.** (1) Sinüzoidal kod, frekans oranı, *M*ₖ denetimi, PE(*p*)ᵀPE(*p* + *k*)'nin *p*'ye bağlı olmaması, Örnek 1. (2) Öğrenilmiş gömme: tablo dışı indis, gradyan alan satırlar, GPT-2'nin `n_positions` değeri. (3) ALiBi eğimleri ve sapma matrisi. (4) Örnek 2. (5) Karmaşık, gerçek ve matris yolunun eşitliği; norm korunumu; float32. (6) *R*ₘᵀ*R*ₙ = *R*ₙ₋ₘ. (7) Göreli konum: aynı farklı dört konum çifti, ters işaret, bütün dizinin 1000 kaydırılması. (8) *V*'nin döndürülmemesi. (9) İki düzenin permütasyonla eşdeğerliği ve Hugging Face `apply_rotary_pos_emb` ile `LlamaRotaryEmbedding` karşılaştırması. (10) Ağırlık uyumsuzluğu ve düzeltmesi. (11) Uzun vadeli sönüm ve iki PNG. (12) Eleman bazlı ve matris yolu. (13) bfloat16'da konum.

```
"""Ders 0005 — Konum kodlama: mutlak ve RoPE.

Çalıştırma (depo kökünden):
    asama-7\\.venv-gpu\\Scripts\\python.exe asama-7\\kod\\0005_rope.py
Yalnız CPU, birkaç saniye. Tohum sabit. Çıktı: kod/cikti/0005_cikti.txt ve 0005_*.png.
"""
import math
import statistics
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import transformers  # noqa: E402
from transformers import GPT2Config, LlamaConfig  # noqa: E402
from transformers.models.llama.modeling_llama import (  # noqa: E402
    LlamaRotaryEmbedding,
    apply_rotary_pos_emb,
)

sys.stdout.reconfigure(encoding="utf-8")
torch.manual_seed(0)
torch.set_default_dtype(torch.float64)          # doğrulamalar float64 ile
CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)


def baslik(s):
    print(f"\n=== {s} ===")


def esik(ad, deger, sinir):
    """Bir doğrulamanın sonucunu ve eşiğini yazar; eşik aşılırsa betik durur."""
    durum = "GEÇTİ" if deger < sinir else "KALDI"
    print(f"{ad}: {deger:.2e} (eşik {sinir:.0e}) {durum}")
    assert deger < sinir, ad


# ---------------------------------------------------------------- 1. Sinüzoidal kod
def sinuzoidal(T, d, b=10000.0):
    """PE[p, 2i] = sin(p*w_i), PE[p, 2i+1] = cos(p*w_i), w_i = b^(-2i/d)."""
    p = torch.arange(T)[:, None]                 # (T, 1) konumlar
    w = b ** (-torch.arange(0, d, 2) / d)        # (d/2,) frekanslar w_i
    PE = torch.zeros(T, d)
    PE[:, 0::2] = torch.sin(p * w)               # çift sütunlar: sinüs
    PE[:, 1::2] = torch.cos(p * w)               # tek sütunlar: kosinüs
    return PE, w


def kayma_matrisi(k, w):
    """PE[p+k] = M_k PE[p]. Her (sin, cos) çifti için [[cos kw, sin kw], [-sin kw, cos kw]]."""
    d = 2 * len(w)
    M = torch.zeros(d, d)
    for i, wi in enumerate(w.tolist()):
        c, s = math.cos(k * wi), math.sin(k * wi)
        M[2 * i:2 * i + 2, 2 * i:2 * i + 2] = torch.tensor([[c, s], [-s, c]])
    return M


# ---------------------------------------------------------------- 2. RoPE: üç yol
def frekanslar(d, b=10000.0):
    """theta_i = b^(-2i/d), i = 0..d/2-1 (RoFormer denk. 15'in 0'dan sayılan yazımı)."""
    return b ** (-torch.arange(0, d, 2) / d)


def rope_karmasik(x, pos, b=10000.0):
    """Karmaşık yol: (x0 + i x1, x2 + i x3, ...) çiftlerini e^{i m theta_j} ile çarp."""
    d = x.shape[-1]
    aci = pos[:, None] * frekanslar(d, b)[None, :]                     # (T, d/2): m*theta_j
    z = torch.view_as_complex(x.reshape(*x.shape[:-1], d // 2, 2).contiguous())
    z = z * torch.polar(torch.ones_like(aci), aci)                     # e^{i m theta_j}
    return torch.view_as_real(z).reshape(x.shape)


def cos_sin_onbellek(T, d, b=10000.0, duzen="bitisik"):
    """cos ve sin tablosu (T, d). Bir kez hesaplanır, her katmanda yeniden kullanılır."""
    aci = torch.arange(T)[:, None] * frekanslar(d, b)[None, :]         # (T, d/2)
    if duzen == "bitisik":
        aci = aci.repeat_interleave(2, dim=-1)    # th0, th0, th1, th1, ...
    else:
        aci = torch.cat([aci, aci], dim=-1)       # th0..th_{d/2-1}, th0..th_{d/2-1}
    return aci.cos(), aci.sin()


def dondur_bitisik(x):
    """(x0, x1, x2, x3, ...) -> (-x1, x0, -x3, x2, ...): RoFormer denk. 34'ün ikinci vektörü."""
    cift, tek = x[..., 0::2], x[..., 1::2]
    return torch.stack([-tek, cift], dim=-1).flatten(-2)


def dondur_yari(x):
    """(a, b) -> (-b, a); a ilk yarı, b ikinci yarı (GPT-NeoX, HF LLaMA rotate_half)."""
    a, b_ = x.chunk(2, dim=-1)
    return torch.cat([-b_, a], dim=-1)


def rope_gercek(x, cos, sin, duzen="bitisik"):
    """Gerçek yol: x * cos + dondur(x) * sin. Matris yok, yalnız eleman bazlı çarpım."""
    dondur = dondur_bitisik if duzen == "bitisik" else dondur_yari
    return x * cos + dondur(x) * sin


def rope_matrisi(m, d, b=10000.0):
    """R_{Theta,m}: d x d blok köşegen dönme matrisi (RoFormer denk. 15)."""
    R = torch.zeros(d, d)
    for j, th in enumerate(frekanslar(d, b).tolist()):
        c, s = math.cos(m * th), math.sin(m * th)
        R[2 * j:2 * j + 2, 2 * j:2 * j + 2] = torch.tensor([[c, -s], [s, c]])
    return R


def dondur2(v, aci):
    """2B vektörü aci radyan döndür."""
    c, s = math.cos(aci), math.sin(aci)
    return torch.tensor([c * v[0] - s * v[1], s * v[0] + c * v[1]])


print(f"Python {sys.version.split()[0]}, torch {torch.__version__}, NumPy {np.__version__}, "
      f"Matplotlib {matplotlib.__version__}, transformers {transformers.__version__}")

# ======================================================================
baslik("1. Sinüzoidal kod: frekanslar ve kayma matrisi")
T, d = 64, 16
PE, w = sinuzoidal(T, d)
print("w_i       :", np.round(w.numpy(), 6))
oran = (w[1:] / w[:-1])
print(f"w_(i+1)/w_i: hepsi {oran[0].item():.6f}; kuram 10000^(-2/d) = {10000 ** (-2 / d):.6f}")
print(f"dalga boyu 2*pi/w_i: en kısa {2 * math.pi / w[0].item():.4f}, "
      f"en uzun {2 * math.pi / w[-1].item():.1f} (2*pi*10000 = {2 * math.pi * 1e4:.1f})")
en_kotu = 0.0
for k in (1, 3, 10, 40):
    M = kayma_matrisi(k, w)
    hata = (PE[k:] - PE[:-k] @ M.T).abs().max().item()      # her p için PE[p+k] - M_k PE[p]
    dik = (M.T @ M - torch.eye(d)).abs().max().item()       # M_k dik mi
    en_kotu = max(en_kotu, hata, dik)
    print(f"k={k:2d}: max|PE[p+k] - M_k PE[p]| = {hata:.1e}, max|M_k^T M_k - I| = {dik:.1e}, "
          f"det = {torch.linalg.det(M).item():.6f}")
esik("Kayma doğrusal dönüşüm (en kötü)", en_kotu, 1e-12)
for k in (1, 5, 20):
    ic = (PE[:-k] * PE[k:]).sum(-1)                          # her p için PE[p] . PE[p+k]
    kuram = torch.cos(k * w).sum().item()
    print(f"k={k:2d}: PE[p].PE[p+k] p üzerinde en küçük {ic.min().item():.12f}, "
          f"en büyük {ic.max().item():.12f}; kuram sum cos(k w_i) = {kuram:.12f}")
print("Elle örnek (d = 2, w = 1): PE(1) =", np.round(sinuzoidal(3, 2)[0][1].numpy(), 4),
      " PE(2) =", np.round(sinuzoidal(3, 2)[0][2].numpy(), 4),
      " M_1 PE(1) =", np.round((kayma_matrisi(1, torch.tensor([1.0])) @ sinuzoidal(3, 2)[0][1]).numpy(), 4))

# ======================================================================
baslik("2. Öğrenilmiş mutlak konum gömmesi")
T_max = 32
konum = torch.nn.Embedding(T_max, d)
try:
    konum(torch.tensor([40]))
except IndexError as e:
    print("Konum 40 (tablo 32 satır):", type(e).__name__, "-", e)
kayip = konum(torch.arange(16)).pow(2).sum()          # eğitim hep 16 uzunluklu dizilerle
kayip.backward()
satir = konum.weight.grad.norm(dim=-1)
print("Gradyanı sıfır olmayan satırlar:", int((satir > 0).sum()), "/", T_max,
      "; 16..31 satırlarının gradyan normu toplamı:", satir[16:].sum().item())
print("GPT-2 yapılandırmasında konum tablosu satırı (n_positions):", GPT2Config().n_positions)

# ======================================================================
baslik("3. ALiBi: uzaklığa doğrusal sapma")
h, Ta = 4, 5
egim = torch.tensor([2 ** (-8 * (j + 1) / h) for j in range(h)])   # 2^{-8/h}, 2^{-16/h}, ...
print("Eğimler (h = 4):", egim.tolist())
i_ = torch.arange(Ta)
uzaklik = (i_[:, None] - i_[None, :]).clamp(min=0)                  # i - j (j <= i)
sapma = -egim[:, None, None] * uzaklik                              # (h, T, T)
sapma = sapma.masked_fill(i_[None, :] > i_[:, None], float("-inf"))  # nedensel maske
print("Başlık 0 sapma matrisi:\n", sapma[0])
kayik = (sapma[:, 1:, 1:] - sapma[:, :-1, :-1])
kayik = kayik[torch.isfinite(kayik)].abs().max().item()
esik("ALiBi sapması yalnız i - j'ye bağlı: max|B[i+1,j+1] - B[i,j]|", kayik, 1e-15)

# ======================================================================
baslik("4. Elle örnek: d = 2, theta = pi/4, q = (1, 2), k = (2, 1)")
q2, k2, th = torch.tensor([1.0, 2.0]), torch.tensor([2.0, 1.0]), math.pi / 4
print("q.k (konumsuz) =", (q2 @ k2).item())
for m, n in ((2, 1), (5, 4), (3, 1), (1, 2)):
    qm, kn = dondur2(q2, m * th), dondur2(k2, n * th)
    zq, zk = complex(1, 2), complex(2, 1)
    kar = (zq * zk.conjugate() * complex(math.cos((m - n) * th), math.sin((m - n) * th))).real
    print(f"m={m}, n={n}: q_m = {np.round(qm.numpy(), 4)}, k_n = {np.round(kn.numpy(), 4)}, "
          f"q_m.k_n = {(qm @ kn).item():.4f}, Re[q k* e^(i(m-n)theta)] = {kar:.4f}")

# ======================================================================
baslik("5. RoPE iki yolla (karmaşık ve gerçek) ve matrisle")
B, T, d = 2, 16, 64
x = torch.randn(B, T, d)
pos = torch.arange(T)
y_kar = rope_karmasik(x, pos)
cos_b, sin_b = cos_sin_onbellek(T, d, duzen="bitisik")
y_ger = rope_gercek(x, cos_b, sin_b, "bitisik")
y_mat = torch.stack([x[:, m] @ rope_matrisi(m, d).T for m in range(T)], dim=1)   # R_m x
esik("max|karmaşık - gerçek| (float64)", (y_kar - y_ger).abs().max().item(), 1e-12)
esik("max|gerçek - matris|  (float64)", (y_ger - y_mat).abs().max().item(), 1e-12)
esik("Norm korunur: max| ||R_m x|| - ||x|| |", (y_ger.norm(dim=-1) - x.norm(dim=-1)).abs().max().item(), 1e-12)
x32 = x.float()
c32, s32 = cos_b.float(), sin_b.float()
fark32 = (rope_karmasik(x32, pos.float()) - rope_gercek(x32, c32, s32)).abs().max().item()
esik("max|karmaşık - gerçek| (float32)", fark32, 1e-5)

# ======================================================================
baslik("6. R_m^T R_n = R_{n-m} ve diklik")
en_kotu = 0.0
for m, n in ((0, 0), (3, 7), (7, 3), (100, 250), (4000, 1)):
    hata = (rope_matrisi(m, d).T @ rope_matrisi(n, d) - rope_matrisi(n - m, d)).abs().max().item()
    en_kotu = max(en_kotu, hata)
    print(f"m={m:4d}, n={n:3d}: max|R_m^T R_n - R_(n-m)| = {hata:.1e}")
esik("R_m^T R_n = R_(n-m) (en kötü)", en_kotu, 1e-10)
esik("R_m^T R_m = I (m = 1234)", (rope_matrisi(1234, d).T @ rope_matrisi(1234, d) - torch.eye(d)).abs().max().item(), 1e-12)

# ======================================================================
baslik("7. Göreli konum özelliği")
q, k = torch.randn(d), torch.randn(d)


def skor(m, n):
    """<R_m q, R_n k>: konum m'deki sorgu ile konum n'deki anahtarın iç çarpımı."""
    qm = rope_karmasik(q[None], torch.tensor([float(m)]))[0]
    kn = rope_karmasik(k[None], torch.tensor([float(n)]))[0]
    return (qm @ kn).item()


for m, n in ((5, 2), (105, 102), (1005, 1002), (100005, 100002)):
    print(f"m={m:6d}, n={n:6d} (m-n=3): skor = {skor(m, n):.10f}")
print(f"m-n=-3 (2, 5): skor = {skor(2, 5):.10f}  (işaret önemli: genelde farklı)")
Q, K = torch.randn(T, d), torch.randn(T, d)
S0 = rope_karmasik(Q, torch.arange(T)) @ rope_karmasik(K, torch.arange(T)).T
S1 = rope_karmasik(Q, torch.arange(T) + 1000.0) @ rope_karmasik(K, torch.arange(T) + 1000.0).T
esik("Bütün dizi 1000 kaydırılınca skor matrisi farkı", (S0 - S1).abs().max().item(), 1e-9)
print(f"(Karşılaştırma: konumsuz skorlarla RoPE skorlarının farkı {(S0 - Q @ K.T).abs().max().item():.2f})")

# ======================================================================
baslik("8. V'ye RoPE uygulanmaz")
V = torch.randn(T, d)


def dikkat_cikisi(kayma, v_dondur):
    p = torch.arange(T) + float(kayma)
    S = rope_karmasik(Q, p) @ rope_karmasik(K, p).T / math.sqrt(d)
    A = torch.softmax(S, dim=-1)
    return A @ (rope_karmasik(V, p) if v_dondur else V)


O0, O1 = dikkat_cikisi(0, False), dikkat_cikisi(37, False)
esik("V döndürülmez: kayma 0 ve 37 çıkış farkı", (O0 - O1).abs().max().item(), 1e-10)
O0v, O1v = dikkat_cikisi(0, True), dikkat_cikisi(37, True)
print(f"V döndürülürse: kayma 0 ve 37 çıkış farkı {(O0v - O1v).abs().max().item():.3f}")
esik("V döndürülürse çıkış R_37 ile döner: max|O_37 - R_37 O_0|",
     (O1v - O0v @ rope_matrisi(37, d).T).abs().max().item(), 1e-10)

# ======================================================================
baslik("9. Bitişik ve yarı bölünmüş düzen; Hugging Face LLaMA ile karşılaştırma")
cos_y, sin_y = cos_sin_onbellek(T, d, duzen="yari")
perm = torch.cat([torch.arange(0, d, 2), torch.arange(1, d, 2)])    # (0,2,4,...,1,3,5,...)
y_bit = rope_gercek(x, cos_b, sin_b, "bitisik")
y_yari = rope_gercek(x[..., perm], cos_y, sin_y, "yari")
esik("yarı(x[perm]) = bitişik(x)[perm]", (y_yari - y_bit[..., perm]).abs().max().item(), 1e-12)
# HF: apply_rotary_pos_emb, bizim float64 cos/sin tablosuyla
qh = x[:, None]                                                     # (B, 1 başlık, T, d)
q_hf, _ = apply_rotary_pos_emb(qh, qh, cos_y[None], sin_y[None])
esik("HF apply_rotary_pos_emb ile bizim yarı düzen", (q_hf[:, 0] - rope_gercek(x, cos_y, sin_y, "yari")).abs().max().item(), 1e-12)
# HF kendi cos/sin önbelleğini float32 hesaplar
cfg = LlamaConfig(hidden_size=d * 4, num_attention_heads=4, max_position_embeddings=T,
                  rope_parameters={"rope_type": "default", "rope_theta": 10000.0})
rot = LlamaRotaryEmbedding(cfg)
cos_hf, sin_hf = rot(x, torch.arange(T)[None])
print("HF inv_freq dtype:", rot.inv_freq.dtype, "; head_dim:", d)
esik("HF cos/sin önbelleği ile bizimki (HF float32 hesaplar)",
     max((cos_hf[0] - cos_y).abs().max().item(), (sin_hf[0] - sin_y).abs().max().item()), 1e-5)

baslik("10. Ağırlık uyumsuzluğu hatası")
Dm = 32
X = torch.randn(T, Dm)
Wq, Wk = torch.randn(d, Dm) / math.sqrt(Dm), torch.randn(d, Dm) / math.sqrt(Dm)   # bitişik düzenle "eğitilmiş"
Qx, Kx = X @ Wq.T, X @ Wk.T


def olasilik(Qr, Kr):
    return torch.softmax(Qr @ Kr.T / math.sqrt(d), dim=-1)


A_dogru = olasilik(rope_gercek(Qx, cos_b, sin_b, "bitisik"), rope_gercek(Kx, cos_b, sin_b, "bitisik"))
A_yanlis = olasilik(rope_gercek(Qx, cos_y, sin_y, "yari"), rope_gercek(Kx, cos_y, sin_y, "yari"))
Wq_p, Wk_p = Wq[perm], Wk[perm]                                     # satırları yeniden diz
A_duzelt = olasilik(rope_gercek(X @ Wq_p.T, cos_y, sin_y, "yari"), rope_gercek(X @ Wk_p.T, cos_y, sin_y, "yari"))
print(f"Permütasyonsuz yükleme: dikkat olasılıklarında en büyük fark {(A_dogru - A_yanlis).abs().max().item():.3f}")
S_d = rope_gercek(Qx, cos_b, sin_b, "bitisik") @ rope_gercek(Kx, cos_b, sin_b, "bitisik").T
S_y = rope_gercek(Qx, cos_y, sin_y, "yari") @ rope_gercek(Kx, cos_y, sin_y, "yari").T
print(f"Köşegen (m = n) skor farkı {(S_d.diagonal() - S_y.diagonal()).abs().max().item():.1e}; "
      f"köşegen dışı en büyük fark {(S_d - S_y).abs().max().item():.3f}")
esik("W_q, W_k satırları permütasyonla dizilince fark", (A_dogru - A_duzelt).abs().max().item(), 1e-12)

# ======================================================================
baslik("11. Uzun vadeli sönüm (RoFormer 3.4.3)")
d_s = 128
D = d_s // 2
th_s = frekanslar(d_s)
uz = torch.arange(0, 1001, dtype=torch.float64)                    # göreli uzaklık m - n
faz = torch.polar(torch.ones(len(uz), D), uz[:, None] * th_s[None, :])   # e^{i (m-n) theta_j}
S_j = torch.cumsum(faz, dim=-1)                                     # S_1..S_D (S_j = sum_{i<j})
sinir = S_j.abs().mean(dim=-1)                                      # (1/D) sum_j |S_j|
bir_skor = 2 * faz.real.sum(-1)                                     # q = k = (1,1,...,1): h_i = 2
for r in (0, 1, 10, 50, 100, 250, 500, 1000):
    print(f"m-n = {r:4d}: (1/D) sum|S_j| = {sinir[r].item():7.3f}; q=k=1 skoru = {bir_skor[r].item():8.3f}")
yerel = [(int(a), round(sinir[a].item(), 3)) for a in range(1, 250) if sinir[a] > sinir[a - 1] and sinir[a] > sinir[a + 1]]
print("0-250 arasında yerel tepe sayısı:", len(yerel), "; ilk üçü:", yerel[:3])

fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
ax[0].plot(uz[:251], sinir[:251], color="#1f5fbf")
ax[0].set_xlabel("göreli uzaklık m - n")
ax[0].set_ylabel(r"$(1/D)\,\Sigma|S_j|$  (göreli üst sınır)")
ax[0].set_title("Abel üst sınırı, d = 128, b = 10000")
ax[1].plot(uz, bir_skor, color="#c2571a", lw=0.8)
ax[1].set_xlabel("göreli uzaklık m - n")
ax[1].set_ylabel("skor")
ax[1].set_title("q = k = (1,…,1) için RoPE skoru")
for a in ax:
    a.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(CIKTI / "0005_uzun_vadeli_sonum.png", dpi=130)
plt.close(fig)

PEg, _ = sinuzoidal(128, 64)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
im = ax[0].imshow(PEg.T, aspect="auto", cmap="RdBu_r", origin="lower")
ax[0].set_xlabel("konum p")
ax[0].set_ylabel("boyut")
ax[0].set_title("Sinüzoidal kod, d = 64")
fig.colorbar(im, ax=ax[0])
for j, renk in ((0, "#1f5fbf"), (8, "#c2571a"), (16, "#1a7f37")):
    ax[1].plot(PEg[:, j], color=renk, label=f"boyut {j} (i = {j // 2})")
ax[1].set_xlabel("konum p")
ax[1].set_title("Üç sinüs sütunu")
ax[1].legend(fontsize=8)
ax[1].grid(alpha=0.3)
fig.tight_layout()
fig.savefig(CIKTI / "0005_sinuzoidal_kod.png", dpi=130)
plt.close(fig)
print("PNG: 0005_uzun_vadeli_sonum.png, 0005_sinuzoidal_kod.png")

# ======================================================================
baslik("12. Verimli uygulama: eleman bazlı çarpım ve matris çarpımı")
Tv, dv, Bv = 2048, 128, 8
xv = torch.randn(Bv, Tv, dv, dtype=torch.float32)
cv, sv = (t.float() for t in cos_sin_onbellek(Tv, dv, duzen="yari"))
# (T, d, d) dönme matrisleri, doğrudan yarı düzende: çift (j, j + d/2) bir 2x2 blok
aci_v = torch.arange(Tv)[:, None] * frekanslar(dv)[None, :]          # (T, d/2)
Rv = torch.zeros(Tv, dv, dv)
j, jj = torch.arange(dv // 2), torch.arange(dv // 2) + dv // 2
Rv[:, j, j], Rv[:, j, jj] = aci_v.cos(), -aci_v.sin()
Rv[:, jj, j], Rv[:, jj, jj] = aci_v.sin(), aci_v.cos()
Rv = Rv.float()


def sure(f, tekrar=7):
    f()
    olcum = []
    for _ in range(tekrar):
        t0 = time.perf_counter()
        f()
        olcum.append(time.perf_counter() - t0)
    return statistics.median(olcum)


t_el = sure(lambda: rope_gercek(xv, cv, sv, "yari"))
t_mat = sure(lambda: torch.einsum("tij,btj->bti", Rv, xv))
esik("Eleman bazlı ile matris yolu farkı (float32)",
     (rope_gercek(xv, cv, sv, "yari") - torch.einsum("tij,btj->bti", Rv, xv)).abs().max().item(), 1e-4)
print(f"Önbellek: cos+sin {2 * cv.numel() * 4 / 2**20:.1f} MiB; dönme matrisleri {Rv.numel() * 4 / 2**20:.1f} MiB")
print(f"Çarpma+toplama sayısı: eleman bazlı 3*B*T*d = {3 * Bv * Tv * dv / 1e6:.1f} milyon; "
      f"matris 2*B*T*d^2 = {2 * Bv * Tv * dv * dv / 1e6:.1f} milyon (oran {2 * dv / 3:.0f})")
print(f"Süre (B={Bv}, T={Tv}, d={dv}, CPU, medyan): eleman bazlı {t_el * 1e3:.2f} ms, matris {t_mat * 1e3:.2f} ms")

baslik("13. Düşük duyarlıkta konum")
p = torch.arange(4096, 4128, dtype=torch.float32)
print("4096..4127 konumları bfloat16'da kaç farklı değer:", p.to(torch.bfloat16).unique().numel(), "/ 32")
m = torch.tensor(5000.0)
aci_bf = (m.to(torch.bfloat16) * torch.tensor(1.0, dtype=torch.bfloat16)).float()
print(f"m = 5000, theta_0 = 1: bfloat16 açı {aci_bf.item():.1f} rad; "
      f"cos(5000) = {math.cos(5000):.4f}, cos(bf16 açı) = {math.cos(aci_bf.item()):.4f}")
```

Çıktı (bu makinede, betiğin son çalıştırması; `asama-7/kod/cikti/0005_cikti.txt`):

```
Python 3.12.10, torch 2.15.0+cu132, NumPy 2.5.4, Matplotlib 3.11.2, transformers 5.23.0

=== 1. Sinüzoidal kod: frekanslar ve kayma matrisi ===
w_i       : [1.00000e+00 3.16228e-01 1.00000e-01 3.16230e-02 1.00000e-02 3.16200e-03
 1.00000e-03 3.16000e-04]
w_(i+1)/w_i: hepsi 0.316228; kuram 10000^(-2/d) = 0.316228
dalga boyu 2*pi/w_i: en kısa 6.2832, en uzun 19869.2 (2*pi*10000 = 62831.9)
k= 1: max|PE[p+k] - M_k PE[p]| = 2.6e-15, max|M_k^T M_k - I| = 1.1e-16, det = 1.000000
k= 3: max|PE[p+k] - M_k PE[p]| = 2.2e-15, max|M_k^T M_k - I| = 1.1e-16, det = 1.000000
k=10: max|PE[p+k] - M_k PE[p]| = 1.9e-15, max|M_k^T M_k - I| = 1.1e-16, det = 1.000000
k=40: max|PE[p+k] - M_k PE[p]| = 1.6e-15, max|M_k^T M_k - I| = 2.2e-16, det = 1.000000
Kayma doğrusal dönüşüm (en kötü): 2.64e-15 (eşik 1e-12) GEÇTİ
k= 1: PE[p].PE[p+k] p üzerinde en küçük 7.485166243487, en büyük 7.485166243488; kuram sum cos(k w_i) = 7.485166243487
k= 5: PE[p].PE[p+k] p üzerinde en küçük 6.137039961449, en büyük 6.137039961449; kuram sum cos(k w_i) = 6.137039961449
k=20: PE[p].PE[p+k] p üzerinde en küçük 5.775505269351, en büyük 5.775505269351; kuram sum cos(k w_i) = 5.775505269351
Elle örnek (d = 2, w = 1): PE(1) = [0.8415 0.5403]  PE(2) = [ 0.9093 -0.4161]  M_1 PE(1) = [ 0.9093 -0.4161]

=== 2. Öğrenilmiş mutlak konum gömmesi ===
Konum 40 (tablo 32 satır): IndexError - index out of range in self
Gradyanı sıfır olmayan satırlar: 16 / 32 ; 16..31 satırlarının gradyan normu toplamı: 0.0
GPT-2 yapılandırmasında konum tablosu satırı (n_positions): 1024

=== 3. ALiBi: uzaklığa doğrusal sapma ===
Eğimler (h = 4): [0.25, 0.0625, 0.015625, 0.00390625]
Başlık 0 sapma matrisi:
 tensor([[-0.0000,    -inf,    -inf,    -inf,    -inf],
        [-0.2500, -0.0000,    -inf,    -inf,    -inf],
        [-0.5000, -0.2500, -0.0000,    -inf,    -inf],
        [-0.7500, -0.5000, -0.2500, -0.0000,    -inf],
        [-1.0000, -0.7500, -0.5000, -0.2500, -0.0000]])
ALiBi sapması yalnız i - j'ye bağlı: max|B[i+1,j+1] - B[i,j]|: 0.00e+00 (eşik 1e-15) GEÇTİ

=== 4. Elle örnek: d = 2, theta = pi/4, q = (1, 2), k = (2, 1) ===
q.k (konumsuz) = 4.0
m=2, n=1: q_m = [-2.  1.], k_n = [0.7071 2.1213], q_m.k_n = 0.7071, Re[q k* e^(i(m-n)theta)] = 0.7071
m=5, n=4: q_m = [ 0.7071 -2.1213], k_n = [-2. -1.], q_m.k_n = 0.7071, Re[q k* e^(i(m-n)theta)] = 0.7071
m=3, n=1: q_m = [-2.1213 -0.7071], k_n = [0.7071 2.1213], q_m.k_n = -3.0000, Re[q k* e^(i(m-n)theta)] = -3.0000
m=1, n=2: q_m = [-0.7071  2.1213], k_n = [-1.  2.], q_m.k_n = 4.9497, Re[q k* e^(i(m-n)theta)] = 4.9497

=== 5. RoPE iki yolla (karmaşık ve gerçek) ve matrisle ===
max|karmaşık - gerçek| (float64): 4.44e-16 (eşik 1e-12) GEÇTİ
max|gerçek - matris|  (float64): 4.44e-16 (eşik 1e-12) GEÇTİ
Norm korunur: max| ||R_m x|| - ||x|| |: 8.88e-16 (eşik 1e-12) GEÇTİ
max|karmaşık - gerçek| (float32): 2.11e-07 (eşik 1e-05) GEÇTİ

=== 6. R_m^T R_n = R_{n-m} ve diklik ===
m=   0, n=  0: max|R_m^T R_n - R_(n-m)| = 0.0e+00
m=   3, n=  7: max|R_m^T R_n - R_(n-m)| = 2.2e-16
m=   7, n=  3: max|R_m^T R_n - R_(n-m)| = 2.2e-16
m= 100, n=250: max|R_m^T R_n - R_(n-m)| = 6.4e-15
m=4000, n=  1: max|R_m^T R_n - R_(n-m)| = 3.8e-13
R_m^T R_n = R_(n-m) (en kötü): 3.81e-13 (eşik 1e-10) GEÇTİ
R_m^T R_m = I (m = 1234): 2.22e-16 (eşik 1e-12) GEÇTİ

=== 7. Göreli konum özelliği ===
m=     5, n=     2 (m-n=3): skor = -5.3047978710
m=   105, n=   102 (m-n=3): skor = -5.3047978710
m=  1005, n=  1002 (m-n=3): skor = -5.3047978710
m=100005, n=100002 (m-n=3): skor = -5.3047978710
m-n=-3 (2, 5): skor = -5.0399962106  (işaret önemli: genelde farklı)
Bütün dizi 1000 kaydırılınca skor matrisi farkı: 7.02e-13 (eşik 1e-09) GEÇTİ
(Karşılaştırma: konumsuz skorlarla RoPE skorlarının farkı 17.93)

=== 8. V'ye RoPE uygulanmaz ===
V döndürülmez: kayma 0 ve 37 çıkış farkı: 1.55e-15 (eşik 1e-10) GEÇTİ
V döndürülürse: kayma 0 ve 37 çıkış farkı 2.449
V döndürülürse çıkış R_37 ile döner: max|O_37 - R_37 O_0|: 3.00e-15 (eşik 1e-10) GEÇTİ

=== 9. Bitişik ve yarı bölünmüş düzen; Hugging Face LLaMA ile karşılaştırma ===
yarı(x[perm]) = bitişik(x)[perm]: 0.00e+00 (eşik 1e-12) GEÇTİ
HF apply_rotary_pos_emb ile bizim yarı düzen: 0.00e+00 (eşik 1e-12) GEÇTİ
HF inv_freq dtype: torch.float32 ; head_dim: 64
HF cos/sin önbelleği ile bizimki (HF float32 hesaplar): 3.40e-07 (eşik 1e-05) GEÇTİ

=== 10. Ağırlık uyumsuzluğu hatası ===
Permütasyonsuz yükleme: dikkat olasılıklarında en büyük fark 0.469
Köşegen (m = n) skor farkı 4.4e-15; köşegen dışı en büyük fark 28.905
W_q, W_k satırları permütasyonla dizilince fark: 2.22e-16 (eşik 1e-12) GEÇTİ

=== 11. Uzun vadeli sönüm (RoFormer 3.4.3) ===
m-n =    0: (1/D) sum|S_j| =  32.500; q=k=1 skoru =  128.000
m-n =    1: (1/D) sum|S_j| =  31.538; q=k=1 skoru =  124.187
m-n =   10: (1/D) sum|S_j| =  17.954; q=k=1 skoru =   85.640
m-n =   50: (1/D) sum|S_j| =  12.629; q=k=1 skoru =   69.910
m-n =  100: (1/D) sum|S_j| =  10.227; q=k=1 skoru =   61.087
m-n =  250: (1/D) sum|S_j| =   6.548; q=k=1 skoru =   39.304
m-n =  500: (1/D) sum|S_j| =   6.190; q=k=1 skoru =   38.205
m-n = 1000: (1/D) sum|S_j| =   4.471; q=k=1 skoru =   20.355
0-250 arasında yerel tepe sayısı: 31 ; ilk üçü: [(19, 15.391), (25, 14.237), (31, 13.433)]
PNG: 0005_uzun_vadeli_sonum.png, 0005_sinuzoidal_kod.png

=== 12. Verimli uygulama: eleman bazlı çarpım ve matris çarpımı ===
Eleman bazlı ile matris yolu farkı (float32): 4.77e-07 (eşik 1e-04) GEÇTİ
Önbellek: cos+sin 2.0 MiB; dönme matrisleri 128.0 MiB
Çarpma+toplama sayısı: eleman bazlı 3*B*T*d = 6.3 milyon; matris 2*B*T*d^2 = 536.9 milyon (oran 85)
Süre (B=8, T=2048, d=128, CPU, medyan): eleman bazlı 6.20 ms, matris 7.10 ms

=== 13. Düşük duyarlıkta konum ===
4096..4127 konumları bfloat16'da kaç farklı değer: 2 / 32
m = 5000, theta_0 = 1: bfloat16 açı 4992.0 rad; cos(5000) = 0.1547, cos(bf16 açı) = -1.0000
```

**Çıktıyı oku.**

- **1. bölüm:** frekans oranı her yerde `10000^(−2/16) = 0,316228`. *M*ₖ dört kaymada PE(*p* + *k*)'yi 2,6×10⁻¹⁵ hatayla verir (eşik 10⁻¹²); *M*ₖ dik, determinantı 1. PE(*p*)ᵀPE(*p* + *k*) bütün *p*'lerde Σ cos(*kω*ᵢ)'ye eşit (*k* = 1 için 7,485166).
- **2. bölüm:** tablo dışı konum `IndexError` verir. 32 satırın yalnız 16'sı gradyan alır.
- **3. bölüm:** sapma matrisinin her köşegeni sabittir; fark tam 0.
- **4. bölüm:** Örnek 2'nin tablosu birebir.
- **5. bölüm:** karmaşık ve gerçek yol 4,4×10⁻¹⁶ farkla aynı (float64, eşik 10⁻¹²); float32'de 2,1×10⁻⁷ (eşik 10⁻⁵). Matris yolu da aynı. Norm korunur.
- **6. bölüm:** *R*ₘᵀ*R*ₙ = *R*ₙ₋ₘ en kötü 3,8×10⁻¹³ (*m* = 4000; açı büyüdükçe float64 yuvarlaması büyür; eşik 10⁻¹⁰).
- **7. bölüm:** *m* − *n* = 3 olan dört çift, *m* = 100 005 dahil, 10 basamağa kadar aynı skoru verir. Bütün dizi 1000 kaydırılınca skor matrisi 7×10⁻¹³ farkla aynıdır (eşik 10⁻⁹). RoPE'nin skorları gerçekten değiştirdiği de görülür: konumsuz skorlardan farkı 17,93.
- **8. bölüm:** *V* döndürülmezse kayma çıkışı değiştirmez; döndürülürse çıkış *R*₃₇ kadar döner.
- **9. bölüm:** bizim yarı düzen, Hugging Face `apply_rotary_pos_emb` ile birebir (0 fark). HF'nin kendi cos/sin önbelleği float32'dir; fark 3,4×10⁻⁷.
- **10. bölüm:** permütasyonsuz yüklemede dikkat olasılıkları 0,469'a kadar değişir; köşegen doğru kalır. Satırları dizince fark 2×10⁻¹⁶.
- **11. bölüm:** sınır 32,5'ten (= (64 + 1)/2) 1000 uzaklıkta 4,47'ye iner, ama salınarak (31 yerel tepe). *q* = *k* = (1, …, 1) için skor 128'den 20,4'e iner.
- **12. bölüm:** iki yol 4,8×10⁻⁷ farkla aynıdır (float32). İşlem sayısı oranı 85, bellek oranı 64. Ölçülen süre oranı çok daha küçüktür (bu çalıştırmada 6,20 ms'ye karşı 7,10 ms; CPU'da ve başka işlerle paylaşılan makinede süre her çalıştırmada değişir). Neden: eleman bazlı yol bellek sınırlıdır ve birkaç ara tensör yazar; matris yolu ise BLAS'ın çok çekirdekli çarpımını kullanır. Asıl kazanç bellekte ve büyük *d*'de görünür; GPU'da bu işlem tek çekirdekte birleştirilir (fused).
- **13. bölüm:** 4096-4127 arasındaki 32 konum bfloat16'da yalnız 2 farklı değere iner. *m* = 5000 bfloat16'da 4992 olur; cos 0,1547 yerine −1,0000 çıkar.

![Sinüzoidal konum kodunun ısı haritası ve üç sinüs sütunu](gorsel/k3-sek-04.png)

*Şekil 4. Solda *d* = 64, 128 konum için sinüzoidal kod. Alt boyutlar (yüksek frekans) her konumda değişir; üst boyutlar (düşük frekans) neredeyse sabittir: sinüs sütunları 0'a, kosinüs sütunları 1'e yakın kalır. Sağda boyut 0, 8 ve 16 (*i* = 0, 4, 8): dalga boyları 2*π* ≈ 6,3, `2π·10000^(1/8) ≈ 19,9` ve `2π·10000^(1/4) ≈ 62,8` konum; 128 konumda en yavaşı yaklaşık iki tam dalga çizer.*

![RoPE uzun vadeli sönüm: Abel üst sınırı ve birler vektörü skoru](gorsel/k3-sek-05.png)

*Şekil 5. Solda RoFormer Şekil 2'nin karşılığı: (1/*D*) Σⱼ |*S*ⱼ|, *d* = 128, *b* = 10000, uzaklık 0-250. Sınır hızla iner, sonra salınarak yavaşça azalır. Sağda *q* = *k* = (1, …, 1) için gerçek skor, uzaklık 0-1000: ortalama eğilim azalır, salınım büyüktür. Makalenin şeklindeki ölçek (yaklaşık 8-20) farklı bir *d* seçimine işaret eder; makale *d*'yi yazmaz.*

### Sık yapılan hatalar

**Hata 1: Düzeni ağırlıklarla uyuşturmamak.** Belirti: hazır modeli kendi RoPE kodunla çalıştırınca hata mesajı yok, ama metin saçma ya da perplexity çok yüksek. Neden: ağırlıklar bitişik düzenle eğitilmiş, kod yarı bölünmüş düzende (ya da tersi). Köşegen skorlar doğru kaldığı için ilk denetimler geçebilir. Düzeltme: modelin özgün kodundaki düzeni oku (`rotate_half` mı, karmaşık `view_as_complex` mı). Gerekirse `W_q` ve *W*ₖ satırlarını her başlık içinde *π* = (0, 2, …, 1, 3, …) ile diz (kod 10. bölüm). Tek bir katmanın çıktısını özgün uygulamayla 10⁻⁵ düzeyinde karşılaştırmadan devam etme.

**Hata 2: RoPE'yi V'ye ya da girişe uygulamak.** Belirti: model öğrenir ama uzun dizide ya da kaydırılmış girdide tutarsız davranır. Neden: *V* döndürülünce çıkış mutlak kaymaya bağlı bir dönme taşır (Bölüm 10). Girişe bir kez uygulanınca da `W_q`, *W*ₖ dönmeyi bozar; göreli özellik kaybolur. Düzeltme: RoPE'yi her katmanda, her başlıkta, izdüşümden *sonra* ve yalnız *q*, *k*'ya uygula. Başlıkları ayırdıktan sonra, başlık boyutu *d*ₖ üzerinde uygula; model boyutu `d_(model)` üzerinde uygularsan frekanslar yanlış olur.

**Hata 3: Açıyı düşük duyarlıkta hesaplamak.** Belirti: kısa dizide iyi, birkaç yüz token'dan sonra kalite düşer; bfloat16'da 256'dan sonra adım 2, 4096'dan sonra adım 32 olur. Neden: konum ya da açı bfloat16/float16'da hesaplanıyor. bfloat16'da 4096-8191 arasındaki konumlar 32'lik adımla yuvarlanır (kod 13. bölüm: 32 konum 2 değere iner). Komşu token'lar aynı açıyı alır. Düzeltme: `inv_freq`, konum ve açıyı float32 (ya da float64) hesapla; yalnız cos/sin sonucunu modelin türüne çevir.

**Hata 4: KV önbellekli üretimde konumu 0'dan başlatmak.** Belirti: önbellekli üretim, önbelleksiz üretimden farklı token'lar verir. Neden: yeni token her adımda konum 0 ile döndürülüyor; önbellekteki anahtarlar ise gerçek konumlarıyla döndürülmüş. Göreli uzaklıklar yanlış olur. Düzeltme: yeni token'ın konumu = önbellekteki token sayısı. Önbelleğe *döndürülmüş* anahtarı yaz; okurken yeniden döndürme. Alıştırma 2 bunu sayıyla denetler.

**Hata 5: Öğrenilmiş tabloyu eğitim uzunluğunun ötesinde kullanmak.** Belirti: `IndexError: index out of range in self` ya da (tablo daha büyükse) uzun girdide anlamsız çıktı. Neden: *T*ₘₐₓ'ın ötesinde satır yoktur; `T_(eğitim)`'in ötesindeki satırlar hiç eğitilmemiştir (kod 2. bölüm). Düzeltme: girdiyi *T*ₘₐₓ'a kırp ya da pencereyle işle; uzun bağlam gerekiyorsa RoPE ve Ders 0006'daki ölçekleme yöntemlerini kullan.

**Hata 6: Frekans üssünü yanlış yazmak.** Belirti: kendi kodun ile referans arasında küçük ama sürekli fark. Neden: `θ_j = b^(−2j/d)` yerine `b^(−j/d)` ya da `b^(−2(j+1)/d)` yazmak; ya da *d* yerine *d*/2 ile bölmek. `torch.arange(0, d, 2) / d` doğru; `torch.arange(d // 2) / d` yanlıştır. Düzeltme: *θ*₀ = 1 ve `θ_1 = b^(−2/d)` olduğunu yazdırıp denetle; Hugging Face `inv_freq` ile karşılaştır (kod 9. bölüm).

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Sinüzoidal kodda PE(*p* + *k*) = *M*ₖ PE(*p*). *M*ₖ neye bağlıdır?

a) *p* ve *k*'ya

b) Yalnız *p*'ye

c) Yalnız *k*'ya (ve sabit frekanslara)

d) Gömme vektörü *x*ₚ'ye

**Soru 2.** *d* = 128, *b* = 10000. *θ*₃₂ kaçtır?

a) 0,01

b) 0,0001

c) 0,5

d) 100

**Soru 3.** RoPE'yi *V*'ye de uygularsan ve bütün konumları *s* kadar kaydırırsan dikkat çıkışına ne olur?

a) Değişmez; çünkü skorlar değişmez

b) *R*ₛ kadar döner; çıkış mutlak kaymaya bağlı olur

c) Sıfır olur

d) Softmax ağırlıkları değişir

**Soru 4.** Bitişik düzenle eğitilmiş ağırlıklar yarı bölünmüş koda permütasyonsuz yüklenir. Ne olur?

a) Şekil uyuşmazlığı hatası çıkar

b) Bütün skorlar değişir, köşegen dahil

c) Hiçbir şey değişmez; iki düzen eşdeğerdir

d) Hata mesajı yok; köşegen skorlar aynı kalır, köşegen dışı skorlar bozulur

**Soru 5.** 8 başlıklı ALiBi modelinde ilk ve son başlığın eğimi nedir?

a) 1 ve 1/8

b) 1/8 ve 1

c) 1/2 ve 1/256

d) Eğimler öğrenilir; sabit değildir

### Kendin yap

1. **Elle RoPE.** *d* = 2, *θ* = *π*/3 (60°), *q* = (1, 0), *k* = (0, 1). (*m*, *n*) = (1, 0), (4, 3) ve (0, 1) için skoru hem dönmeyle hem karmaşık yolla hesapla. **Cevap:**  Karmaşık: *q̃* = 1, *k̃* = i, *q̃k̃*\* = −i. *m* − *n* = 1: `−i e^(iπ/3) = −i(0,5 + 0,8660i) = 0,8660 − 0,5i`; skor 0,8660. (4, 3) için fark yine 1: skor 0,8660. *m* − *n* = −1: −i(0,5 − 0,8660i) = −0,8660 − 0,5i; skor −0,8660. Dönmeyle (1, 0): *q*₁ = (cos 60°, sin 60°) = (0,5; 0,8660), *k*₀ = (0, 1); iç çarpım 0,8660. (4, 3): *q*₄ = (cos 240°, sin 240°) = (−0,5; −0,8660); *k*₃ = *R*(180°)(0, 1) = (0; −1); iç çarpım 0,8660. (0, 1): *q*₀ = (1, 0), *k*₁ = *R*(60°)(0, 1) = (−0,8660; 0,5); iç çarpım −0,8660. Kodla denetim: `dondur2(torch.tensor([1.,0.]), m*math.pi/3) @ dondur2(torch.tensor([0.,1.]), n*math.pi/3)`.
2. **KV önbellekli RoPE.** Dosyadaki fonksiyonlarla: *T* = 10, *d* = 64 rastgele *Q*, *K*. Önce bütün dizinin skorlarını hesapla. Sonra önbellek gibi çalış: ilk 9 anahtarı konum 0-8 ile döndürüp sakla; 10. token'ın sorgu ve anahtarını konum 9 ile döndür; son satırın skorlarını karşılaştır. Konumu yanlışlıkla 0 verirsen ne olur?

**Cevap:**

```
torch.manual_seed(1)
T, d = 10, 64
Q, K = torch.randn(T, d), torch.randn(T, d)
p = torch.arange(T, dtype=torch.float64)
S_tam = rope_karmasik(Q, p) @ rope_karmasik(K, p).T          # tam dizi
onbellek = rope_karmasik(K[:9], p[:9])                        # döndürülmüş anahtarlar
q_yeni = rope_karmasik(Q[9:], torch.tensor([9.0]))            # konum = önbellek boyu = 9
k_yeni = rope_karmasik(K[9:], torch.tensor([9.0]))
satir = q_yeni @ torch.cat([onbellek, k_yeni]).T
print((satir[0] - S_tam[9]).abs().max())                      # 0 ya da ~1e-15
q_hata = rope_karmasik(Q[9:], torch.tensor([0.0]))            # HATA: konum 0
print((q_hata @ torch.cat([onbellek, k_yeni]).T - S_tam[9]).abs().max())   # büyük
```

Bu makinede doğru konumla fark tam 0 çıktı (10⁻¹⁵ düzeyi de olabilir). Konum 0 verilirse sorgu ile önbellekteki *n* konumlu anahtar arasındaki fark 9 − *n* yerine −*n* olur; skorlar büyük ölçüde değişir (en büyük fark 14,0; Hata 4).

1. **Sinüzoidal iç çarpım ve yön.** PE(*p*)ᵀPE(*p* + *k*) = Σᵢ cos(*kω*ᵢ)'yi kâğıtta göster. Bu ifadenin *k* ve −*k* için aynı olduğunu göster. Kod 1. bölümün *k* = 1 değerini (7,485166) *d* = 16 için elle (hesap makinesiyle) yeniden bul. Aynı soru RoPE'de neden farklı cevaplanır? **Cevap:**  *i*'inci çiftin katkısı sin *a* sin(*a* + *c*) + cos *a* cos(*a* + *c*) = cos((*a* + *c*) − *a*) = cos *c*, *c* = *kω*ᵢ (Bölüm 3, Sonuç 1). cos çift fonksiyon olduğundan cos(−*c*) = cos *c*. *d* = 16: `ω_i = 10^(−i/2)`, *i* = 0..7. cos 1 + cos 0,3162 + cos 0,1 + cos 0,03162 + … = 0,5403 + 0,9504 + 0,9950 + 0,9995 + 0,99995 + 1,0000 + 1,0000 + 1,0000 ≈ 7,4852. RoPE'de skor `Re[Σ_j h_j e^(i(m−n)θ_j)]`'dir; *h*ⱼ = *q̃*ⱼ*k̃*ⱼ\* genelde gerçel değildir. `Re[h e^iα] = Re h cos α − Im h sin α`; sin tek fonksiyon olduğundan ±*α* farklı sonuç verir (Örnek 2: 0,7071 ile 4,9497).

**Medium yazısı fikri.** Başlık: "Saat ibresiyle konum: RoPE neden döndürür?" Üç şekil: (1) Şekil 1 gibi iki konum çiftinde aynı açı farkı; (2) Şekil 3 gibi bitişik ve yarı bölünmüş düzen, ardından ağırlık uyumsuzluğu hatasının sayısı (dikkat olasılığında 0,469 fark); (3) Şekil 5 gibi uzun vadeli sönüm eğrisi.

## Konu 4: RoPE ile bağlam uzatma

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 0005).** RoPE'de ⟨*R*ₘ*q*, *R*ₙ*k*⟩ neden yalnız *m* − *n*'ye bağlıdır?

**Soru 2 (Ders 0005).** `θ_i = b^(−2i/d)`, *b* = 10000, *d* = 128. En hızlı ve en yavaş çiftin frekansı kaçtır?

**Soru 3 (Ders 0004).** Nedensel maske softmax'tan önce skora ne ekler ve neden?

### Neden gerekli

Bir dil modeli sabit bir bağlam uzunluğunda (context length) eğitilir. Bu derste eğitim uzunluğunu *T* ile, istenen yeni uzunluğu *T*′ ile gösteriyoruz; ölçek çarpanı *s* = *T*′/*T*. (Kaynak makaleler bunlara *L* ve *L*′ der. Bizde *L* kayıp için ayrılmıştır.) *b* bu derste RoPE tabanıdır; genel kuralda sapma için ayrılmıştır, ama bu derste sapma geçmez.

Uygulamada *T* çoğu zaman yetmez: uzun belge özeti, uzun sohbet, büyük kod deposu. Modeli *T*′ ile baştan eğitmek çok pahalıdır. İki ucuz yol akla gelir; ikisi de tek başına çalışmaz:

- **Doğrudan dış değerleme (extrapolation).** Modeli hiç değiştirmeden *T*'den uzun girdiyle çalıştır. LLaMA 7B, *T* = 2048 ile eğitilmiştir. 4096 ve üstünde perplexity 10³'ün üstüne çıkar (PI makalesi, Tablo 1). Bu, eğitilmemiş bir modelin düzeyidir.
- **Doğrudan ince ayar.** Modeli uzun dizilerle biraz daha eğit. PI makalesinde 10 000 adımdan sonra etkin bağlam yalnız 2048'den 2560'a çıktı (Tablo 4). Model yeni konumlara çok yavaş uyum sağlar.

Bu ders sorunun kaynağını gösterir: RoPE'nin bazı boyutları eğitimde hiç görmediği açılara döner. Sonra üç çareyi türetir: konum ara değerlemesi (Position Interpolation, PI), NTK-farkında ölçekleme (NTK-aware scaling) ve YaRN. Üçü de modelin ağırlığına ve mimarisine dokunmaz; yalnız RoPE'nin frekanslarını ya da konum indisini değiştirir. Dersin sonunda bağlamı uzatmanın öbür yüzleri gelir: ince ayar verisi, ölçme (samanlıkta iğne), bellek (kayan pencere) ve dikkat çökme noktası.

Kapsam sınırı: görü tarafındaki öz-dikkat ve ViT'nin konum gömmeleri Aşama 5, Ders 0008'dedir ([Öz-dikkat ve ViT](../../asama-5/lessons/0008-oz-dikkat-ve-vit.html)). Burada dil modeli tarafı ve nedensel maskeleme vardır. Küçük bir modelde perplexity ölçümü Ders 0017'de yapılır; bu ders açıları ve skorları ölçer.

### Sezgi

RoPE'nin her çifti bir saat ibresi gibidir. *i*. ibre her token'da *θ*ᵢ radyan döner. Hızlı ibre (küçük *i*) eğitim boyunca yüzlerce tur atar. Yavaş ibre (büyük *i*) bir turu bile tamamlamaz; eğitimde kadranın yalnız bir dilimini görür.

Şimdi girdiyi dört kat uzat. Hızlı ibre için değişen bir şey yok: her açıyı zaten görmüştü. Yavaş ibre ise kadranın hiç görmediği bölgesine girer. Model o açılarda ne yapacağını öğrenmemiştir. Aşağıdaki şekil dersin elle örneğindeki üç çifti gösterir (*d* = 8, *b* = 10000, *T* = 512, *T*′ = 2048).

![Üç RoPE çiftinin eğitimde ve 4 kat uzunlukta taradığı açılar](gorsel/k4-sek-01.png)

*Şekil 1. Üç RoPE çiftinin açısı. Yeşil yay: eğitimde (*m* < *T* = 512) görülen açılar. Turuncu yay: yalnız *m* ≥ *T* konumlarında görülen açılar. *i* = 1 eğitimde 8 tur atar; her açı görülmüştür. *i* = 2 eğitimde 0,81 tur atar; 2048'e kadar giden konumların %17'si görülmemiş açıya düşer. *i* = 3 yalnız 0,08 tur atar; konumların %75'i görülmemiş açıdadır. Oranlar kodun 2. bölümünden gelir.*

Üç çarenin fikri bu resimle anlaşılır:

- **PI:** bütün ibreleri *s* kat yavaşlat. Yeni konumların açısı eğitim dilimine sığar. Bedeli: komşu iki token arasındaki açı farkı da *s* kat küçülür; yakın token'lar birbirine benzer.
- **NTK-farkında:** hızlı ibreleri hiç, yavaş ibreleri çok yavaşlat; aradakileri geometrik olarak. Bunu tek bir sayıyla, tabanı *b*'den *b*′'ye büyüterek yap.
- **YaRN:** her ibreye dalga boyuna bakarak karar ver: tam tur atanlara dokunma, tur atmayanları tam PI ile yavaşlat, aradakileri doğrusal karıştır. Ayrıca softmax'ı biraz keskinleştir.

![Konum ara değerlemesi: 0 ile 4T arasındaki konumlar 0 ile T aralığına sıkıştırılır](gorsel/k4-sek-02.png)

*Şekil 2. Konum ara değerlemesinin fikri (PI makalesi, Şekil 1). Üstte: 4*T*'ye kadar konumlar olduğu gibi verilir; *T*'nin sağı hiç görülmemiştir. Altta: her konum *s* = 4'e bölünür. Bütün konumlar [0, *T*) içine düşer, ama artık tam sayı değildir. Eski tam sayı konumların arasına üç yeni ara konum girer.*

### Matematik: adım adım

#### 1. Kurulum ve gösterim

Ders 0005'teki RoPE'yi yeniden türetmiyoruz; yalnız sonucunu kullanıyoruz. Bir başlığın sorgu ya da anahtar vektörü *x* ∈ ℝᵈ olsun (*d* çift sayı, başlık boyutu). Vektörü *d*/2 çifte böl: (*x*₂ᵢ, *x*₂ᵢ₊₁), *i* = 0, …, *d*/2 − 1. *m*. konumda her çift *mθ*ᵢ açısıyla döner:

![Formül: \begin{pmatrix} x'_{2i} \\ x'_{2i+1} \end{pmatrix} = \begin{pmatrix} \cos m\theta_i & -\sin m\theta_i \\ \sin m\theta_i & \cos m\theta_i \end{pmatrix} \begin{pmatrix} x_{2i} \\ x_{2i+1} \end{pmatrix}, \qquad \theta_i = b^{-2i/d},\; b = 10000.](gorsel/k4-form-01.png)

Bu RoFormer'ın (15) numaralı denklemidir. Makale indisi 1'den sayar: `θ_i = 10000^(−2(i−1)/d)`. Biz 0'dan sayıyoruz; iki yazım aynı kümeyi verir. Karmaşık yazımla çift *z*ᵢ = *x*₂ᵢ + i *x*₂ᵢ₊₁ olur ve dönme `z_i e^(imθ_i)`'dir (YaRN (5)).

Bir sorgu *q* (konum *m*) ile anahtar *k* (konum *n*) arasındaki dikkat skoru, karmaşık çarpımın gerçel kısmıdır (PI (2), RoFormer (35)):

![Formül: a(m-n) = \mathrm{Re}\left[\sum_{j=0}^{d/2-1} h_j\, e^{\mathrm{i}(m-n)\theta_j}\right], \qquad h_j = (q_{2j} + \mathrm{i}\,q_{2j+1})(k_{2j} - \mathrm{i}\,k_{2j+1}).](gorsel/k4-form-02.png)

Bütün bağlam uzatma yöntemlerini tek kalıpla yazabiliriz (YaRN (7)). Konum *m* yerine *g*(*m*), her frekans *θ*ᵢ yerine *h*(*θ*ᵢ) konur:

![Formül: f'(x, m, \theta) = f\bigl(x,\, g(m),\, h(\theta)\bigr).](gorsel/k4-form-03.png)

Dikkat: *h*ⱼ (PI'nin adlandırması) *q* ile *k̄*'nin karmaşık çarpımı olan bir katsayıdır; *h*(*θ*) ise frekans dönüşümüdür (YaRN'ın adlandırması). Aynı harfi taşırlar ama farklı şeylerdir.

Her yöntem için yalnız *g* ve *h*'yi söyleyeceğiz. Dikkat: *mθ*ᵢ çarpımında *m*'yi *s*'ye bölmek ile *θ*ᵢ'yi *s*'ye bölmek aynı açıyı verir. Bu yüzden her yöntemi "yeni frekans" *θ*′ᵢ ile de yazabiliriz. Kod bu yolu izler. Bu derste *λ*ᵢ dalga boyudur, *α*, *β* YaRN'ın rampa sınırlarıdır ve *t* YaRN'ın sıcaklığıdır; Aşama 3'teki ağırlık sönümü, Leaky ReLU ve güncelleme indisi anlamları burada kullanılmaz.

> **Sonuç: ortak kalıp.** Her yöntem ya konumu *g*(*m*) ile ya frekansı *h*(*θ*ᵢ) ile değiştirir. Skor yine `Re Σ_j h_j e^(iΔθ′_j)` biçimindedir; yalnız açılar değişir.

#### 2. Dalga boyu ve hangi boyutlar tam tur atar

**Tanım.** *i*. çiftin dalga boyu (wavelength), açının 2*π* artması için gereken token sayısıdır (YaRN (8)):

![Formül: \lambda_i = \frac{2\pi}{\theta_i} = 2\pi\, b^{2i/d}.](gorsel/k4-form-04.png)

İkinci eşitlik `1/θ_i = 1/b^(−2i/d) = b^(2i/d)` kuralından gelir. *λ*ᵢ, *i* ile üstel büyür. *i* = 0'da 2*π* ≈ 6,28 token, *d* = 128 için *i* = 63'te `2π·10000^(126/128) ≈ 54 410` token.

**Hangi çiftler eğitimde tam tur atmaz?** Eğitimde göreli uzaklık Δ = *m* − *n* en çok *T* − 1'dir. *i*. çiftin açısı eğitimde [0, (*T* − 1)*θ*ᵢ] aralığını tarar. Çift bir turu tamamlamazsa *λ*ᵢ > *T*'dir. Bu eşitsizliği *i* için çöz:

![Türetme kartı: 2. Dalga boyu ve hangi boyutlar tam tur atar](gorsel/k4-tur-01.png)

*Türetme kartı: Dalga boyu ve hangi boyutlar tam tur atar (adımlar numaralı).*

LLaMA 7B ayarı: *d* = 128, *b* = 10000, *T* = 2048. *T*/2*π* = 325,95, ln 325,95 = 5,7867, ln 10000 = 9,2103. *i*\* = 64·5,7867/9,2103 = 40,21. Demek ki *i* = 41, …, 63: 64 çiftin 23'ü eğitimde tam tur atmaz. Kodun 3. bölümü bu sayıyı verir.

**Yüksek ve düşük frekanslı boyutların rolü** (YaRN §3.2):

- **Yüksek frekans (*λ*ᵢ ≪ *T*):** çift eğitimde çok tur atar. Açı kendini tekrar eder; bu çift mutlak konumu söyleyemez, yalnız yakın token'ların göreli sırasını ayırt eder. Yerel yapı (kelime sırası, sözdizimi) buradan okunur.
- **Düşük frekans (*λ*ᵢ > *T*):** çift eğitimde tur tamamlamaz. Bir çapa token (ör. ilk token) seçilirse her token'ın ona uzaklığı bu çiftte tek bir açıya karşılık gelir. Ağ bu çiftlerden mutlak konuma yakın bir bilgi çıkarabilir (YaRN, §3.2 dipnotu). Bu bilgi tam da *T*'nin ötesinde bozulan bilgidir.

> **Sonuç: dalga boyu.** `λ_i = 2πb^(2i/d)`. *λ*ᵢ > *T* olan çiftler *i* > (*d*/2) ln(*T*/2*π*)/ln *b* koşulunu sağlar. LLaMA 7B'de 64 çiftin 23'ü böyledir; sorun bu çiftlerdedir.

#### 3. Dış değerleme neden patlar

**Görülmemiş açı.** Test sırasında Δ değeri *T*′ − 1'e kadar çıkar. *λ*ᵢ > *T* olan bir çiftin açısı Δ*θ*ᵢ, eğitimde hiç görülmemiş ((*T* − 1)*θ*ᵢ, 2*π*) aralığına girer. Dikkat skoru bu çiftlerin cos ve sin değerlerinin ağırlıklı toplamıdır. Ağırlıkları (*h*ⱼ, yani `W_Q` ve `W_K`) eğitim, yalnız görülen açılarda anlamlı sonuç verecek biçimde ayarlamıştır. Görülmemiş açıda hiçbir şey garanti değildir.

**Neden "biraz bozulma" değil de "patlama"?** PI makalesi (§2.2) bunu baz fonksiyonu açılımıyla gösterir. `a(Δ) = Re Σ_j h_j e^(iΔθ_j)` ifadesini cos(Δ*θ*ⱼ) ve sin(Δ*θ*ⱼ) bazlarının doğrusal birleşimi olarak gör (PI (3)). Sorun düşük frekanslı bazlardadır:

![Türetme kartı: 3. Dış değerleme neden patlar](gorsel/k4-tur-02.png)

*Türetme kartı: Dış değerleme neden patlar (adımlar numaralı).*

Kodun 6. bölümü PI makalesinin Ek C.1 deneyini tekrar eder: *d* = 128, *T* = 2048, 2048 tam sayı noktada rastgele 𝒩(0, 1) hedeflere en küçük kareler uydurması. Sonuç: [0, *T*)'de max |*a*| = 0,65; en büyük katsayı 8,6×10⁹; [*T*, 2*T*)'de max |*a*| = 5,4×10¹⁰. Makale aynı deneyde 8000 civarı gördüğünü söyler; büyüklük çözücüye ve tohuma bağlıdır, ama yön aynıdır (Şekil 5c, sol).

> **Sonuç: patlamanın nedeni.** *λ*ᵢ > *T* olan çiftler *T*'nin ötesinde görülmemiş açıya döner. Trigonometrik bazlar evrensel yaklaştırıcı olduğundan, [0, *T*)'de küçük kalan bir skor fonksiyonu dışarıda keyfî büyüklükte olabilir (PI §2.2).

#### 4. Konum ara değerlemesi (PI)

**Tanım** (PI (4), YaRN (9) ve (16)):

![Formül: f'(x, m) = f\!\left(x,\; m\,\frac{T}{T'}\right) = f\!\left(x,\; \frac{m}{s}\right), \qquad g(m) = \frac{m}{s},\quad h(\theta) = \theta.](gorsel/k4-form-05.png)

Eşdeğer biçim: (*m*/*s*)*θ*ᵢ = *m* *θ*ᵢ/*s*; yani *θ*′ᵢ = *θ*ᵢ/*s*. HF transformers'ın `linear` türü de böyle yazar. Not: YaRN (9) PI'yi *g*(*m*) = *s*·*m* diye yazar; bu bir yazım hatasıdır, (16) ile tutarlı biçim *m*/*s*'dir.

**Açı aralığı korunur.** Yeni konumlar *m* = 0, …, *T*′ − 1. En büyük açı ((*T*′ − 1)/*s*)*θ*ᵢ = (*T* − 1/*s*)*θ*ᵢ < *Tθ*ᵢ. Eğitimde [0, *T*) konum aralığı görüldüğü için (sürekli aralık varsayımı) hiçbir çift görülmemiş açıya gitmez. Bedel: konumlar artık tam sayı değildir. *m* ile *m* + 1 arasındaki açı farkı *θ*ᵢ'den *θ*ᵢ/*s*'ye iner.

**Ara değerleme sınırı (PI Teorem 2.1).** Neden ara değerleme dış değerlemeden güvenlidir? Eğitim skoru tam sayı noktalarda iyi davranıyor. Bir Δ ∈ [Δ₁, Δ₂] ara noktasında skor, iki uç noktanın doğrusal ara değerlemesinden ne kadar sapabilir?

![Formül: a_{\text{lin}}(\Delta) = (1-\mu)\,a(\Delta_1) + \mu\,a(\Delta_2), \qquad \mu = \frac{\Delta-\Delta_1}{\Delta_2-\Delta_1}.](gorsel/k4-form-06.png)

(Makale bu ağırlığa *λ*(*s*) der; dalga boyuyla karışmasın diye *μ* yazıyoruz.) İspat, PI Ek A:

![Türetme kartı: 4. Konum ara değerlemesi (PI)](gorsel/k4-tur-03.png)

*Türetme kartı: Konum ara değerlemesi (PI) (adımlar numaralı).*

**Dikkat: makalenin (14) adımı ters yönde.** Makale `1/(1 − c^(−4/d)) ≤ d/(4 ln c)` yazar ve *c*ˣ ≤ 1 + *x* ln *c* (*x* < 0) eşitsizliğine dayanır. Bu eşitsizlik yanlıştır: *e*ʸ ≥ 1 + *y* her *y* için doğrudur, yani `c^(−4/d) ≥ 1 − (4/d) ln c`. Sonuç ters yöndedir: `1/(1 − c^(−4/d)) ≥ d/(4 ln c)`. Asimptotik olarak 1/(1 − *e*⁻ʸ) ≈ 1/*y* + 1/2; *d* = 128, *c* = 10000 için *d*/(4 ln *c*) = 3,474, doğru değer 3,998 (kodun 6. bölümü). Makalenin (7) numaralı yaklaşık sınırı *d* max |*h*ⱼ|/294,73 yaklaşık %15 iyimserdir. Doğru sınır `max_j|h_j|/ (8(1 − c^(−4/d)))`'dir. Ana mesaj değişmez: sınır, dış değerleme sınırından (PI (8)) yüzlerce kat küçüktür.

Kodun 6. bölümü sınırı dener: rastgele *h*ⱼ (max |*h*ⱼ| = 2,873), [0, 2048] üzerinde her birim aralıkta 63 ara nokta. Ölçülen en büyük sapma 0,520; düzeltilmiş sınır 1,436. Aynı uydurulmuş fonksiyon [25, 75] aralığında 0,125 adımla ara değerlenince max |*a*| = 0,27 kalır (Şekil 5c, sağ).

**Kısa ince ayar neden gerekir?** PI açıları eğitim aralığına sokar, ama iki şeyi değiştirir. (1) Model kesirli konumları hiç görmemiştir. (2) Yerel çözünürlük düşer: en hızlı çiftte komşu token farkı 1 radyandan 1/*s* radyana iner; yüksek frekans bilgisi kaybolur (YaRN §3.1). Kodun 7. bölümünde 1 − *a*(1) değeri temel RoPE'de 0,0298, PI'de 0,0020'dir: komşu iki token'ın skor farkı 15 kat küçülmüştür. Bu yüzden PI'den sonra kısa bir ince ayar yapılır. PI makalesinde: 1000 adım, Pile verisi, öğrenme oranı 2×10⁻⁵, ağırlık sönümü 0 (§3.1). İnce ayarsız (0. adım) bile 8192'de perplexity 20'nin altındadır; dış değerlemede 10³'ün üstündeydi. 200 adımda model, özgün modelin 2048'deki perplexity'sini geçer (Tablo 3).

> **Sonuç: PI.** *g*(*m*) = *m*/*s*, eşdeğeri *θ*′ᵢ = *θ*ᵢ/*s*. Her açı eğitim aralığında kalır; ara değerleme hatası `max |h_j|/(8(1 − c^(−4/d)))` ile sınırlıdır. Bedeli yerel çözünürlüğün *s* kat düşmesidir; kısa ince ayar gerekir.

#### 5. NTK-farkında ölçekleme: tabanı büyütmek

**Fikir** (YaRN §3.1). PI her çifti aynı *s* ile yavaşlatır ve yüksek frekansları gereksiz yere bozar. Oysa yüksek frekanslı çiftler zaten tam tur atmıştır; onlara dokunmaya gerek yoktur. İstenen: en yüksek frekans aynı kalsın, en düşük frekans PI kadar yavaşlasın, aradakiler arada kalsın. "NTK" adı, Fourier özelliklerinin sinir tanjant çekirdeği (Neural Tangent Kernel) analizinden gelir: ağlar düşük boyutlu girdide yüksek frekanslı bileşen olmadan yüksek frekans bilgisini zor öğrenir.

**Türetme** (YaRN Ek A.2, (19)-(22)). Yeni frekans `θ′_i = b′^(−2i/d)` olsun; yalnız taban değişir.

![Türetme kartı: 5. NTK-farkında ölçekleme: tabanı büyütmek](gorsel/k4-tur-04.png)

*Türetme kartı: NTK-farkında ölçekleme: tabanı büyütmek (adımlar numaralı).*

Sayısal: *d* = 128, *s* = 4: `b′ = 10000·4^(128/126) ≈ 40 890`. *d* = 8: `b′ = 10000·4^(4/3) = 63 496,04`.

**Sakıncası: bazı çiftler hâlâ dış değerler.** *λ*ᵢ > *T* olan bir çiftin güvende kalması için *θ*′ᵢ ≤ *θ*ᵢ/*s* gerekir (PI kadar yavaşlama). NTK'da `θ′_i/θ_i = s^(−2i/(d−2))`'dir ve *i* < *d*/2 − 1 için bu 1/*s*'den büyüktür. *T*′ konumundaki açının eğitimdeki en büyük açıya oranı:

![Formül: \frac{T'\,\theta'_i}{T\,\theta_i} = s\cdot s^{-2i/(d-2)} = s^{\,1 - 2i/(d-2)} > 1 \quad (i < d/2-1).](gorsel/k4-form-07.png)

*d* = 128, *s* = 4: *i* = 41'de oran `4^(1−82/126) = 1,623`; *i* = 62'de 1,022. Kodun 3. bölümü: NTK'da 64 çiftin 22'si görülmemiş açıya gider (yalnız *i* = 63 kurtulur). YaRN makalesi de bunu söyler: bazı boyutlar "sınır dışı" değerlere hafifçe dış değerlenir; bu yüzden NTK ile ince ayar PI'den kötü sonuç verir ve *s* beklenenden büyük seçilmelidir (Ek A.2).

**Dinamik ölçekleme** (YaRN §3.4). Üretimde dizi 1 token'dan başlayıp büyür. Sabit *s* yerine her ileri geçişte *s* = max(1, ℓ′/*T*) kullanılabilir; ℓ′ o anki dizi uzunluğudur. Böylece *T*'den kısa dizilerde model hiç değişmez. NTK ile birleşince "Dynamic NTK" adını alır. Bir tuzak: *s* değiştikçe her token'ın RoPE açısı değişir. KV önbelleği RoPE uygulanmadan önceki anahtarları saklamalıdır (YaRN §3.4).

> **Sonuç: NTK-farkında.** `b′ = b s^(d/(d−2))`, `θ′_i = θ_i s^(−2i/(d−2))`. En hızlı çift değişmez, en yavaş çift PI kadar yavaşlar. Aradaki *λ*ᵢ > *T* çiftleri `s^(1−2i/(d−2))` kat dış değerlenir; ince ayarsız kullanımda iyidir, ince ayarda PI'nin gerisinde kalır.

#### 6. YaRN: dalga boyuna göre parçalı ara değerleme ve sıcaklık

**Tur sayısı.** *i*. çiftin eğitim boyunca attığı tur sayısı (YaRN (10)):

![Formül: r(i) = \frac{T}{\lambda_i} = \frac{T}{2\pi\, b^{2i/d}}.](gorsel/k4-form-08.png)

**Rampa fonksiyonu** (YaRN (11)). İki sınır *α* < *β* seç:

![Formül: \gamma(r) = \begin{cases} 0, & r < \alpha \\ 1, & r > \beta \\ \dfrac{r-\alpha}{\beta-\alpha}, & \text{aksi hâlde.} \end{cases}](gorsel/k4-form-09.png)

**NTK-by-parts** (YaRN Tanım 1, (12), (13)):

![Formül: g(m) = m, \qquad h(\theta_i) = \bigl(1-\gamma(r(i))\bigr)\frac{\theta_i}{s} + \gamma(r(i))\,\theta_i .](gorsel/k4-form-10.png)

Yeni frekans, PI frekansı *θ*ᵢ/*s* ile özgün frekans *θ*ᵢ'nin doğrusal karışımıdır. LLaMA ailesi için önerilen değerler *α* = 1, *β* = 32'dir (§3.2).

**Önerme: *α* = 1 iken hiçbir çift görülmemiş açıya gitmez.** Üç durum var:

![Türetme kartı: 6. YaRN: dalga boyuna göre parçalı ara değerleme ve sıcaklık](gorsel/k4-tur-05.png)

*Türetme kartı: YaRN: dalga boyuna göre parçalı ara değerleme ve sıcaklık (adımlar numaralı).*

Varsayım: tam tur atan bir çiftte bütün açılar "görülmüştür" (açının kendisi görülmüştür; hangi turda olduğu bilgisi değil). Bu varsayım altında YaRN'da ve PI'de görülmemiş açı oranı sıfırdır. Kodun 3. bölümü bunu ölçer: *d* = 128, *T* = 2048, *s* = 4 için 17 çift *γ* = 1, 24 çift rampada, 23 çift *γ* = 0.

NTK ile farkı: NTK de yüksek frekansı korur, düşük frekansı yavaşlatır. Ama geçişi tabanın üstel formülü belirler ve *λ*ᵢ > *T* çiftlerini tam 1/*s*'ye indirmez. YaRN geçişi dalga boyuna göre açıkça kurar.

**Dikkat sıcaklığı** (YaRN (14), (15)). Softmax'a bir sıcaklık *t* eklenir:

![Formül: \mathrm{softmax}\!\left(\frac{q_m^\top k_n}{t\sqrt{d}}\right), \qquad \sqrt{\frac{1}{t}} = 0{,}1\,\ln s + 1 .](gorsel/k4-form-11.png)

Uygulama hilesi ("length scaling"): *q* ve *k*'nin ikisini de √(1/*t*) ile çarp. Kanıt tek satırdır: (√(1/*t*) *q*)ᵀ(√(1/*t*) *k*) = (1/*t*) *q*ᵀ*k*. Çarpan RoPE'nin cos ve sin önbelleğine gömülür; dikkat kodu hiç değişmez, ek maliyet sıfırdır (§3.3). *s* = 4 için √(1/*t*) = 0,1·1,3863 + 1 = 1,138629 ve 1/*t* = 1,296477. 1/*t* > 1: logit'ler büyür, softmax keskinleşir.

Sezgi (türetme değil): *n* token'a yayılmış bir dikkatin entropisi kabaca ln *n* ile büyür; bağlam *s* kat uzayınca entropi yaklaşık ln *s* kadar artar. Sıcaklığı düşürmek bu artışı dengeler. Formülün ln *s* biçimi bu sezgiyle uyumludur, ama katsayılar (0,1 ve 1) LLaMA modellerinde ince ayarsız perplexity'ye uydurulmuştur; evrensel olduğu kanıtlanmamıştır (§3.3, Ek A.3). Önerilen değer *s* = 8 için 1,208'dir (YaRN (23)).

**YaRN** = NTK-by-parts + dikkat sıcaklığı (Tanım 2). LLaMA 2 7B ve 13B, *s* = 16 ile 400 adım, sonra *s* = 32 ile 200 adım daha ince ayarla 128k bağlama uzatıldı (§4.1, Tablo 1).

**Dikkat: HF transformers rampayı başka değişkende kurar.** Makalenin (11) rampası tur sayısı *r*'ye göre doğrusaldır. HF transformers 5.23'ün `yarn` türü (ve YaRN'ın başvuru kodu) rampayı çift indisi *i*'ye göre doğrusal kurar: *r* = 32 ve *r* = 1 olan indisleri bulur, alt ucu aşağı, üst ucu yukarı yuvarlar (*i* = 16 ve *i* = 41). *r*, *i*'nin üstel fonksiyonu olduğu için iki rampa rampanın içinde farklıdır. Kodun 5. bölümü: makale formülü ile HF arasında en büyük bağıl fark 0,43; indise göre rampa ile HF arasında 1,6×10⁻⁷ (float32 yuvarlaması). Uçlar (*γ* = 0 ve *γ* = 1 bölgeleri) ve sıcaklık (`attention_factor` = 1,138629) aynıdır. Bir modelin ağırlığını yüklerken onun eğitildiği uygulamayı kullan.

![Her çift için ölçekli frekansın eski frekansa oranı: PI, NTK ve YaRN](gorsel/k4-sek-03.png)

*Şekil 3. Her çift için yeni frekansın eski frekansa oranı *θ*′ᵢ/*θ*ᵢ, log ölçek. Mavi: PI, her çiftte 1/*s* = 0,25. Turuncu: NTK, `s^(−2i/(d−2))`; *i* = 0'da 1, *i* = 63'te 0,25. Yeşil: YaRN (makale rampası); *i* ≤ 16 için 1, *i* ≥ 41 için 0,25, arada doğrusal karışım. Turuncu bölge *λ*ᵢ > *T* çiftleridir: burada oran 1/*s*'yi aşarsa açı görülmemiş bölgeye gider. NTK eğrisi bu bölgede 0,25'in üstündedir.*

#### 7. Tabanı baştan büyük seçmek

Bağlamı sonradan uzatmak yerine RoPE tabanını ön eğitimde büyük seçmek de mümkündür. Code Llama, tabanı elle *b* = 10⁶'ya çıkarır ve buna "adjusted base frequency" (ABF) der (YaRN, §3.1 dipnotu). Müfredatın örnek değeri *b* = 500 000'dir; LLaMA 3 ailesi bu değeri kullanır (bu bilgi dersin kaynak listesindeki makalelerde yoktur).

Büyük taban ne yapar? Her dalga boyu `λ_i = 2πb^(2i/d)` büyür; en uzun dalga boyu `2πb^((d−2)/d)`'dir. Kodun 8. bölümü *d* = 128 için karşılaştırır:

![Tablo](gorsel/k4-tab-01.png)

Okuma. (1) Büyük taban dış değerleme sorununu kendiliğinden çözmez: *T* = 8192 eğitiminde tam tur atmayan çift sayısı 14'ten 29'a *çıkar*. (2) Büyük taban, NTK'nın yaptığını ön eğitimde yapar: düşük frekansları yavaşlatır, yüksek frekansa dokunmaz (*θ*₀ = 1 her tabanda). Sonraki uzun bağlam aşamasında model daha küçük bir değişiklikle karşılaşır. (3) Uzak token'ların skoru daha yavaş söner (son sütun; *q* = *k* = 1 için). Uzun bağlamda uzak token'ların "duyulması" kolaylaşır. Büyük taban bu yüzden hep bir uzun bağlam eğitim aşamasıyla birlikte kullanılır (8. bölüm).

> **Sonuç: büyük taban.** Büyük *b* düşük frekansları baştan yavaşlatır, sönümü azaltır. Görülmemiş açıyı ortadan kaldırmaz; uzun dizilerle eğitim aşamasını kolaylaştırır.

#### 8. Uzun bağlam ince ayarı: veri ve dizi uzunluğu çizelgesi

Frekansları değiştirmek modele uzun bağlamı *kullanmayı* öğretmez. Kısa bir ince ayar gerekir. Kaynaklardaki tarifler:

![Tablo](gorsel/k4-tab-02.png)

**Veri seçimi.** Üç ilke kaynaklardan çıkar:

- **Gerçekten uzun belge.** Uzun bağlamı öğrenmek için tahmin edilecek token'ın uzaktaki bir bilgiye bağlı olması gerekir. Kısa belgeleri art arda eklemek uzun dizi verir ama uzun bağımlılık vermez. YaRN bu yüzden kitap (PG19) kullanır; değerlendirmede de uzun belgeler (GovReport, Proof-pile) seçilir (§4.2).
- **Az veri yeter.** PI'ye göre model yeni bilgi öğrenmiyor, yalnız yeni konum ölçeğine uyum sağlıyor; sonuç örnek seçimine pek duyarlı değil (§2.3). YaRN ön eğitim verisinin binde birinden azıyla yetinir (§1).
- **Kısa bağlam kalitesini izle.** PI'de özgün 2048 penceresinde perplexity biraz kötüleşti (Proof-pile'da 0,01-0,05; §3.2). Uzun bağlam ince ayarından sonra kısa görev ölçütleri ayrıca ölçülür (PI §3.4, YaRN §4.4).

**Dizi uzunluğu çizelgesi.** Uzunluk bir anda değil, aşamalı artırılır. Neden: bir dizide dikkatin skor matrisi *T*² elemanlıdır; token başına dikkat maliyeti *T* ile doğrusal büyür (FLOP sayımı Ders 0007'de). Token'ların çoğunu kısa dizilerde, azını uzun dizilerde harcamak ucuzdur. Qwen2.5-VL ön eğitiminin son aşamasında uzunluğu 8192'den 32768'e çıkarır. YaRN aynı mantığı ölçek çarpanında izler: önce *s* = 16, sonra o noktadan *s* = 32. İkinci aşamada veri 64k olduğu hâlde model 128k'de çalışır: Tablo 1'de 131 072'de perplexity 2,37 (7B).

#### 9. Samanlıkta iğne testi ve sınırları

**Test.** Uzun, anlamsız ya da ilgisiz bir metnin (saman) içine bir bilgi (iğne) gizlenir. Sonunda modelden o bilgi istenir. Kaynaklardaki biçimi "passkey retrieval"dır (Mohtashami ve Jaggi; PI §3.3, YaRN §4.3): dolgu cümleleri tekrarlanır, araya 5 basamaklı rastgele bir anahtar konur. PI, anahtar sondan *k* token uzaktayken testi 10 kez, her seferinde rastgele 5 basamaklı bir anahtarla yapar. "Etkin bağlam penceresi" *k*ₘₐₓ, her *k*′ ≤ *k* için başarının en az %20 olduğu en büyük *k*'dir (§3.3). Yaygın "needle in a haystack" sürümü aynı fikri iki eksende tarar: bağlam uzunluğu ve iğnenin derinliği (yüzde olarak konumu). Sonuç bir başarı ısı haritasıdır.

**Ne ölçer:** uzaktaki tek bir bilgiye dikkatin ulaşabildiğini. Bağlam uzatmanın en temel koşulu budur. Doğrudan ince ayarlı model bu testte 10 000 adımdan sonra bile 2560'ı geçemedi; PI ile 200 adımda *k*ₘₐₓ = *T*′ oldu, 32768'e kadar (PI Tablo 4).

**Sınırları:**

- **Kopyalama yeter.** Soru ile iğne çoğu zaman aynı kelimeleri taşır. Model iğneyi sözcük eşleşmesiyle bulabilir; anlamak ya da çıkarım yapmak gerekmez.
- **Saman dağılım dışıdır.** Tekrarlanan dolgu cümleleri arasında farklı bir cümle göze batar. Gerçek belgelerde ilgili bilgi diğer cümlelere benzer.
- **Tek iğne, tek adım.** Birden çok bilgiyi birleştirme, sayma, sıralama ya da çok adımlı akıl yürütme ölçülmez.
- **Dil modelleme kalitesini ölçmez.** Test geçilse bile uzun belgede perplexity kötü olabilir; tersi de olur. YaRN ve PI ikisini birlikte raporlar.

#### 10. Kayan pencere dikkati ile bellek sınırlama

**Tanım.** Her sorgu yalnız son *W* anahtara bakar. Nedensel maske (Ders 0004) şöyle genişler: *j* > *i* ya da *i* − *j* ≥ *W* ise skora −∞ eklenir. İzin verilen küme *i* − *W* < *j* ≤ *i*'dir.

**Bellek ve hesap.** Tam dikkatte KV önbelleği *T* token tutar; kayan pencerede *W*. KV belleği (Ders 0013): 2·*M*·*H*ₖᵥ·*d*ₕ·*W*· bayt. Örnek: *M* = 32 katman, *H*ₖᵥ = 32, *d*ₕ = 128, fp16 (2 bayt). Token başına 2·32·32·128·2 = 524 288 bayt = 0,5 MiB. *T* = 32 768 ile 16 GiB; *W* = 4096 (+4 çökme token'ı) ile 2,002 GiB (kodun 9. bölümü). Skor matrisi de *T*² yerine *T*·*W* elemanlı olur.

**Etkin erişim katmanla büyür.** Tek katmanda *i*. konum en çok *W* − 1 geriye bakar. İkinci katmanda *i*'nin baktığı her konum da *W* − 1 geriye bakmıştır; erişim 2(*W* − 1) olur. Tümevarım: *M* katmanda erişim *M*(*W* − 1) token'dır. Bu, evrişimli ağlardaki alıcı alanın derinlikle büyümesiyle aynı mantıktır (Aşama 5, Ders 0002). Ama bilgi her katmanda sıkıştırılarak taşınır; uzaktaki ayrıntı kaybolabilir.

**RoPE ile ilişkisi.** RoPE yalnız göreli uzaklığa bağlıdır. Pencerede göreli uzaklık en çok *W* − 1'dir. *W* ≤ *T* ise hiçbir çift görülmemiş açıya gitmez; dizi ne kadar uzarsa uzasın. Bağlam uzatma değil, bellek sınırlama yöntemidir: pencere dışı bilgi doğrudan görülmez. Örnekler: GPT-3, katmanlarda tam dikkat ile "yerel bantlı seyrek" dikkati sırayla kullanır (GPT-3 §2.1); görüde Swin pencereli dikkat kullanır (Aşama 5, Ders 0009).

#### 11. Dikkat çökme noktası

**Gözlem.** Eğitilmiş dil modellerinin birçok başlığı, içeriğinden bağımsız olarak dikkatin büyük kısmını ilk token(lar)a verir. Kayan pencereyle bu ilk token'lar önbellekten atılınca perplexity birden yükselir. İlk birkaç token'ın (ör. 4) KV'si pencereye ek olarak tutulunca düzelir. Bu gözlem StreamingLLM çalışmasından (Xiao ve ark.) bilinir; çalışma dersin kaynak listesinde yoktur, yalnız adıyla anılır.

**Neden ilk token?** Softmax ağırlıkları her satırda 1'e toplanmak zorundadır. Bir başlık "bu konumda hiçbir şeye bakmak istemiyorum" diyemez; ağırlığı bir yere koymalıdır. Nedensel maskede ilk token her sorgunun görebildiği tek token'dır. Eğitim bu yüzden ilk token'ı "boşaltma deposu" (sink) olarak kullanmayı öğrenir; değer vektörü küçük olursa çıktıya katkısı da küçük kalır.

**Atınca ne olur? (türetme)** Bir satırda çökme token'ının ağırlığı *w*₀, diğerlerininki *w*ⱼ olsun; `w_0 + Σ_(j≥1) w_j = 1`. Token 0'ı maskelersen softmax kalan logit'leri yeniden normalleştirir:

![Formül: w'_j = \frac{e^{z_j}}{\sum_{k\ge1} e^{z_k}} = \frac{e^{z_j}/\sum_{k\ge0} e^{z_k}}{1 - w_0} = \frac{w_j}{1-w_0}.](gorsel/k4-form-12.png)

*w*₀ = 0,9 ise kalan her ağırlık 10 kat büyür. Başlık birden "hiçbir şeye bakmama" durumundan "çevresine güçlü bakma" durumuna geçer; çıktı eğitimde görülmemiş bir dağılıma kayar. Çare: ilk birkaç token'ı pencerede sabit tut (Şekil 4). StreamingLLM ayrıca konumları özgün metne göre değil önbellek içindeki sıraya göre verir; yoksa çökme token'ının göreli uzaklığı sınırsız büyür ve 3. bölümdeki sorun geri gelir.

![Sekiz tokenlik dizide pencere genişliği 3 ve bir çökme noktası olan nedensel maske](gorsel/k4-sek-04.png)

*Şekil 4. Kayan pencere ve çökme noktası maskesi, 8 token, *W* = 3. Mavi: pencere (*i* − 3 < *j* ≤ *i*). Turuncu: her satırda tutulan ilk token (çökme noktası). Boş hücreler −∞ alır. Kodun 9. bölümü aynı matrisi basar.*

### Elle örnek: dört çift, üç yöntem

Ayar: *d* = 8 (dört çift), *b* = 10000, *T* = 512, *s* = 4 (*T*′ = 2048), YaRN için *α* = 1, *β* = 32. Her adımı kâğıtta yap; sonra kodun 2. bölümüyle karşılaştır.

#### Adım 1: frekans, dalga boyu, tur sayısı

`θ_i = 10000^(−2i/8) = 10000^(−i/4) = 10^(−i)`. Yani *θ* = (1; 0,1; 0,01; 0,001).

*λ*ᵢ = 2*π*/*θ*ᵢ: 6,2832; 62,832; 628,32; 6283,2.

*r*ᵢ = *T*/*λ*ᵢ = 512/*λ*ᵢ: 81,487; 8,1487; 0,81487; 0,081487.

Okuma: çift 0 eğitimde 81 tur, çift 1 sekiz tur atar. Çift 2 ve 3 tur tamamlamaz (*r* < 1).

#### Adım 2: rampa

- *r*₀ = 81,5 > 32: *γ*₀ = 1.
- 1 ≤ *r*₁ = 8,1487 ≤ 32: *γ*₁ = (8,1487 − 1)/31 = 7,1487/31 = 0,23060.
- *r*₂, *r*₃ < 1: *γ*₂ = *γ*₃ = 0.

#### Adım 3: yeni frekanslar

- **PI:** *θ*/4 = (0,25; 0,025; 0,0025; 0,00025).
- **NTK:** `b′ = 10000·4^(8/6) = 10000·6,349604 = 63 496,04`. `θ′_i = θ_i·4^(−2i/6) = θ_i·4^(−i/3)`. `4^(−1/3) = 0,629961`, `4^(−2/3) = 0,396850`, 4⁻¹ = 0,25. Sonuç: (1; 0,0629961; 0,0039685; 0,00025).
- **YaRN:** *θ*′₀ = *θ*₀ = 1. *θ*′₁ = (1 − 0,23060)·0,025 + 0,23060·0,1 = 0,019235 + 0,023060 = 0,042295. *θ*′₂ = 0,0025, *θ*′₃ = 0,00025 (tam PI). Sıcaklık: √(1/*t*) = 0,1 ln 4 + 1 = 1,138629.

#### Adım 4: en büyük açının eğitimdekine oranı

Eğitimde görülen en büyük açı *Tθ*ᵢ = 512 *θ*ᵢ. Testte en büyük açı (*T*′ − 1)*θ*′ᵢ = 2047 *θ*′ᵢ. Oran 2047 *θ*′ᵢ/(512 *θ*ᵢ):

![Tablo](gorsel/k4-tab-03.png)

Örnek hesap: temel 2047/512 = 3,9980. PI 2047/(4·512) = 0,9995. NTK *i* = 2: 3,9980·0,396850 = 1,5866. Oranın 1'i aşması tek başına sorun değildir: çift 0 ve 1 eğitimde zaten tam tur atmıştır (512*θ*ᵢ ≥ 2*π*). Sorun, tam tur atmamış çiftte (*i* = 2, 3) oranın 1'i aşmasıdır.

#### Adım 5: görülmemiş açı oranı

Tanım: *m* = 0, …, 2047 konumlarından, açısı mod 2π alındığında (*Tθ*ᵢ, 2*π*) aralığına düşenlerin oranı. Tam tur atan çiftte bu oran sıfırdır.

- **Temel, *i* = 3:** açı 0,001 *m* ≤ 2,047 < 2*π*; sarma yok. Görülmemiş: 0,001 *m* > 0,512, yani *m* = 513, …, 2047: 1535 konum. Oran 1535/2048 = 0,7495.
- **Temel, *i* = 2:** *Tθ*₂ = 5,12. Açı 0,01 *m* üç tur atar. Her turda (5,12; 6,2832) dilimi görülmemiştir: *m* = 513..628, 1141..1256, 1769..1884. Her biri 116 konum; toplam 348. Oran 348/2048 = 0,1699.
- **NTK, *i* = 2:** açı 0,0039685 *m*. Görülmemiş dilim 5,12 < 0,0039685 *m* < 2*π*, yani 1290,2 < *m* < 1583,3: *m* = 1291..1583, 293 konum. Sonra açı sarar ve en çok 8,1235 − 2*π* = 1,840 < 5,12 olur; görülmüş bölgeye düşer. Oran 293/2048 = 0,1431.
- **NTK, *i* = 3, PI ve YaRN'ın bütün çiftleri:** en büyük oran 0,9995 < 1; görülmemiş açı yok. Oran 0.

Sonuç tablosu (kodun 2. bölümüyle aynı):

![Tablo](gorsel/k4-tab-04.png)

**Okuma.** NTK en yavaş çifti kurtarır ama bir önceki çifti (*i* = 2) kurtaramaz: 5. bölümdeki `s^(1−2i/(d−2)) = 4^(1−4/6) = 1,587 > 1` sonucu. PI ve YaRN hepsini eğitim aralığında tutar. YaRN ayrıca çift 0 ve 1'in yerel çözünürlüğünü korur; PI bunları da 4 kat yavaşlatmıştır.

### Kod: Ders 0005'in RoPE'sine PI, NTK ve YaRN

Dosya: `asama-7/kod/0006_rope_uzatma.py`. Ders 0005'teki RoPE burada aynı arayüzle yeniden kurulur (iki ders paralel yazıldı; fonksiyonlar Ders 0005'tekilerin aynısıdır). Yalnız CPU, float64, tohum sabit; çalışma 12 saniye sürer. Ortam: Python 3.12, torch 2.15.0, transformers 5.23.0, NumPy 2.5.4, Matplotlib 3.11.2. Çalıştırma: `.venv-gpu\Scripts\python.exe kod\0006_rope_uzatma.py`.

**Kodun parçaları, satır satır mantığıyla:**

- `frekanslar(d, b)`: *i* = 0, …, *d*/2 − 1 için `θ_i = b^(−2i/d)`. `torch.arange(d // 2)` çift indislerini üretir; üs −2*i*/*d* eleman bazlı hesaplanır.
- `rope_gercek`: önce `aci` (*T*, *d*/2) matrisini kurar: `konum[:, None] * theta[None, :]` dış çarpımdır, *mθ*ᵢ. `cos` ve `sin` bir kez hesaplanır (önbellek). `x[..., 0::2]` her çiftin ilk, `x[..., 1::2]` ikinci elemanıdır (bitişik çift düzeni, RoFormer (15)). Sonraki iki satır 2×2 dönme matrisinin iki satırıdır. `olcek` YaRN'ın √(1/*t*) çarpanıdır; cos ve sin ile çarpılır, yani dönme matrisini ölçekler.
- `rope_karmasik`: aynı işi `z_i e^(imθ_i)` ile yapar; `torch.complex` çifti karmaşık sayıya çevirir, sonuç gerçel ve sanal kısma geri ayrılır.
- `rampa`: YaRN (11). `torch.clamp` doğrusal ifadeyi [0, 1]'e kırpar; bu, üç durumlu tanımın tek satırlık yazımıdır.
- `olcekle`: dört yöntem için *θ*′ ve √(1/*t*) döndürür. PI: `theta / s`. NTK: `b * s ** (d / (d - 2))` ile yeni taban, sonra aynı `frekanslar`. YaRN: dalga boyu, *r* = *T*/*λ*, *γ*, (13) karışımı ve (15) sıcaklığı.
- `gorulmemis_oran`: *m* = 0, …, *T*′ − 1 için açıyı `torch.remainder` ile [0, 2*π*)'ye indirir. Eğitimde görülen en büyük açı `A = T * theta` (sürekli [0, *T*) varsayımı). `tam_tur` çiftlerinde her açı görülmüş sayılır. `1e-12` payı kayan nokta eşitliğinde yanlış alarmı önler. Sütun ortalaması, her çiftte görülmemiş konumların oranıdır.
- 1. bölüm: iki RoPE yolunu ve göreli konum özelliğini denetler (Ders 0005'in testi).
- 2. bölüm: elle örneğin bütün ara değerlerini basar.
- 3. bölüm: *d* = 128, *T* = 2048, *s* = 4; müfredatın istediği ölçüm: 4*T*'de her çiftin açısı eğitimde görülen aralıkta mı? Eşik: dışarıda kalan çift sayısı 0.
- 4. bölüm: her yöntemde *q*₅₀₀₀·*k*₄₀₀₀ = *q*₇₀₀₀·*k*₆₀₀₀ mi; YaRN ölçeği skoru 1/*t* ile mi çarpıyor.
- 5. bölüm: HF transformers'ın `ROPE_INIT_FUNCTIONS` sözlüğündeki üç fonksiyonla karşılaştırma. `LlamaConfig` yalnız frekans hesabı için kurulur; model yüklenmez. Son satırlar HF'nin indise göre rampasını elle kurar.
- 6. bölüm: PI Teorem 2.1'in iki sabiti, rastgele *h*ⱼ ile sınır denemesi (her birim aralıkta 63 ara nokta, 256'lık parçalar hâlinde) ve PI Ek C.1'in en küçük kareler deneyi (`torch.linalg.lstsq`).
- 7. bölüm: *q* = *k* = 1 için *a*(Δ)/*d* = (2/*d*) Σᵢ cos(Δ*θ*′ᵢ) (her çiftte *q*·*k* katkısı 2'dir). `egriler["PI"][::4]`, PI eğrisinin 4'ün katlarındaki değeridir; temel eğriyle aynı olmalıdır.
- 8. bölüm: üç taban için dalga boyu ve sönüm. 9. bölüm: `kayan_maske` üç Boole maskenin birleşimidir: `nedensel & (pencere | cokme)`; ardından KV belleği.
- Son kısım üç PNG'yi `kod/cikti/` altına yazar.

```
"""Ders 0006 — RoPE ile bağlam uzatma.

Ders 0005'teki RoPE burada yeniden kurulur (paralel yazım: aynı arayüz).
Sonra PI, NTK-farkında ölçekleme ve YaRN eklenir; açı kapsamı, sönüm eğrisi,
PI ara değerleme sınırı, HF transformers karşılaştırması ve kayan pencere ölçülür.
Yalnız CPU, float64, tohum sabit. Çalıştırma yaklaşık 12 saniye sürer.
"""
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.stdout.reconfigure(encoding="utf-8")   # Windows konsolunda Türkçe harfler için
torch.manual_seed(0)
torch.set_default_dtype(torch.float64)
CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)


# ---------------------------------------------------------------- 1. RoPE
def frekanslar(d, b=10000.0):
    """theta_i = b^(-2i/d), i = 0 .. d/2-1 (RoFormer §3.2, (15); 0'dan sayılır)."""
    i = torch.arange(d // 2, dtype=torch.float64)
    return b ** (-2.0 * i / d)


def rope_gercek(x, konum, theta, olcek=1.0):
    """Gerçek yol: bitişik çift (x0,x1), (x2,x3), ... düzeni; cos/sin önbelleği.
    x: (..., T, d), konum: (T,) gerçek sayı olabilir, theta: (d/2,).
    olcek: YaRN'ın sqrt(1/t) çarpanı (cos ve sin ile birlikte uygulanır)."""
    aci = konum[:, None] * theta[None, :]           # (T, d/2): m * theta_i
    cos, sin = torch.cos(aci) * olcek, torch.sin(aci) * olcek
    x_cift, x_tek = x[..., 0::2], x[..., 1::2]      # çiftin 1. ve 2. elemanı
    y = torch.empty_like(x)
    y[..., 0::2] = x_cift * cos - x_tek * sin       # 2x2 dönme matrisinin 1. satırı
    y[..., 1::2] = x_cift * sin + x_tek * cos       # 2. satırı
    return y


def rope_karmasik(x, konum, theta):
    """Karmaşık yol: (x0 + i x1) e^{i m theta_i}."""
    z = torch.complex(x[..., 0::2], x[..., 1::2])
    z = z * torch.exp(1j * konum[:, None] * theta[None, :])
    y = torch.empty_like(x)
    y[..., 0::2], y[..., 1::2] = z.real, z.imag
    return y


# ---------------------------------------------------------------- 2. Ölçekleme
def rampa(r, alfa=1.0, beta=32.0):
    """YaRN (11): r < alfa -> 0, r > beta -> 1, arada doğrusal."""
    return torch.clamp((r - alfa) / (beta - alfa), 0.0, 1.0)


def olcekle(yontem, d, b, T, s, alfa=1.0, beta=32.0):
    """Döndürür: (theta', sqrt(1/t)). PI konumu m/s yapar; bu theta/s ile aynıdır."""
    theta = frekanslar(d, b)
    if yontem == "temel":
        return theta, 1.0
    if yontem == "PI":
        return theta / s, 1.0
    if yontem == "NTK":
        b_yeni = b * s ** (d / (d - 2))              # YaRN (19), (22)
        return frekanslar(d, b_yeni), 1.0
    if yontem == "YaRN":
        lam = 2 * math.pi / theta                    # dalga boyu, YaRN (8)
        g = rampa(T / lam, alfa, beta)               # r = T / lambda, YaRN (10)
        theta_yeni = (1 - g) * theta / s + g * theta # YaRN (13)
        return theta_yeni, 0.1 * math.log(s) + 1.0   # YaRN (15)
    raise ValueError(yontem)


def gorulmemis_oran(theta, theta_yeni, T, T_yeni):
    """Her boyut için: 0..T'-1 konumlarından kaçının açısı eğitimde görülmedi?
    Varsayım: eğitim konumları sürekli [0, T) aralığıdır; görülen açı [0, T*theta_i].
    T*theta_i >= 2*pi ise boyut tam tur atmıştır; her açı görülmüştür."""
    m = torch.arange(T_yeni, dtype=torch.float64)[:, None]
    aci = torch.remainder(m * theta_yeni[None, :], 2 * math.pi)
    A = T * theta                                    # eğitimde görülen en büyük açı
    tam_tur = A >= 2 * math.pi
    disarida = (aci > A[None, :] + 1e-12) & ~tam_tur[None, :]
    return disarida.double().mean(dim=0)             # (d/2,)


YONTEMLER = ["temel", "PI", "NTK", "YaRN"]

print("=== 1. RoPE iki yol: karmaşık ve gerçek (Ders 0005'in aynısı) ===")
d, n_tok = 64, 16
x = torch.randn(2, n_tok, d)
konum = torch.arange(n_tok, dtype=torch.float64)
th = frekanslar(d)
fark = (rope_gercek(x, konum, th) - rope_karmasik(x, konum, th)).abs().max().item()
print(f"iki yolun en büyük farkı: {fark:.2e}   (eşik 1e-12)")
q, k = torch.randn(d), torch.randn(d)
def skor(m, n, theta, olcek=1.0):
    qm = rope_gercek(q[None], torch.tensor([float(m)]), theta, olcek)[0]
    kn = rope_gercek(k[None], torch.tensor([float(n)]), theta, olcek)[0]
    return (qm @ kn).item()
print(f"q_5.k_2 = {skor(5, 2, th):.6f}   q_105.k_102 = {skor(105, 102, th):.6f}")

print()
print("=== 2. Elle örnek: d=8, b=10000, T=512, s=4 (T'=2048), alfa=1, beta=32 ===")
d, b, T, s = 8, 10000.0, 512, 4
th = frekanslar(d, b)
lam = 2 * math.pi / th
r = T / lam
print("i      theta        lambda        r=T/lambda   gamma")
for i in range(d // 2):
    print(f"{i}  {th[i].item():10.6f}  {lam[i].item():12.4f}  {r[i].item():12.5f}  {rampa(r)[i].item():.5f}")
print(f"NTK yeni taban b' = b*s^(d/(d-2)) = {b * s ** (d / (d - 2)):.2f}")
print("theta' (her yöntem):")
for y in YONTEMLER:
    t_, kok = olcekle(y, d, b, T, s)
    print(f"  {y:5s} " + "  ".join(f"{v:.7f}" for v in t_.tolist()) + f"   sqrt(1/t)={kok:.6f}")
print("en büyük açı (m = T'-1 = 2047) / eğitimde görülen en büyük açı (T*theta):")
for y in YONTEMLER:
    t_, _ = olcekle(y, d, b, T, s)
    oran = (T * s - 1) * t_ / (T * th)
    print(f"  {y:5s} " + "  ".join(f"{v:8.4f}" for v in oran.tolist()))
print("görülmemiş açı oranı (0..2047 konumları; tam tur atan boyut 0):")
for y in YONTEMLER:
    t_, _ = olcekle(y, d, b, T, s)
    print(f"  {y:5s} " + "  ".join(f"{v:.4f}" for v in gorulmemis_oran(th, t_, T, T * s).tolist()))

print()
print("=== 3. d=128, b=10000, T=2048, s=4: 4T'de açı eğitimde görülen aralıkta mı? ===")
d, b, T, s = 128, 10000.0, 2048, 4
th = frekanslar(d, b)
i_esik = (d / 2) * math.log(T / (2 * math.pi)) / math.log(b)
print(f"lambda_i > T koşulu: i > (d/2) ln(T/2pi)/ln b = {i_esik:.3f}  ->  "
      f"{d // 2 - math.floor(i_esik) - 1} boyut tam tur atmaz")
oranlar = {}
for y in YONTEMLER:
    t_, _ = olcekle(y, d, b, T, s)
    o = gorulmemis_oran(th, t_, T, T * s)
    oranlar[y] = o
    print(f"{y:5s}: dışarıda kalan boyut {int((o > 0).sum()):2d} / {d // 2}   "
          f"en büyük görülmemiş oran {o.max().item():.4f}   (eşik: 0 boyut)")
t_ntk, _ = olcekle("NTK", d, b, T, s)
carpan = (t_ntk / th) * s                            # s^(1 - 2i/(d-2)): dış değerleme çarpanı
dis = (oranlar["NTK"] > 0).nonzero().flatten()
print(f"NTK dışarıdaki boyutlar: i = {dis.min().item()} .. {dis.max().item()}; "
      f"açı çarpanı s*theta'/theta bu aralıkta {carpan[dis].max().item():.4f} .. {carpan[dis].min().item():.4f}")
print(f"NTK en düşük frekans: theta'_63/theta_63 = {(t_ntk[-1] / th[-1]).item():.6f} (1/s = {1 / s})")
print(f"NTK en yüksek frekans: theta'_0/theta_0 = {(t_ntk[0] / th[0]).item():.6f}")
t_yarn, kok = olcekle("YaRN", d, b, T, s)
g = rampa(T * th / (2 * math.pi))
print(f"YaRN: gamma=0 (tam PI) {int((g == 0).sum())} boyut, gamma=1 (dokunma) {int((g == 1).sum())} boyut, "
      f"arada {int(((g > 0) & (g < 1)).sum())} boyut")

print()
print("=== 4. Göreli konum özelliği her yöntemde korunur; YaRN sıcaklığı ===")
q, k = torch.randn(d), torch.randn(d)
for y in YONTEMLER:
    t_, kok = olcekle(y, d, b, T, s)
    a1, a2 = skor(5000, 4000, t_, kok), skor(7000, 6000, t_, kok)
    print(f"{y:5s}: q_5000.k_4000 = {a1:+.8f}   q_7000.k_6000 = {a2:+.8f}   fark {abs(a1 - a2):.1e}")
a_yarn = skor(5000, 4000, t_yarn, kok)
a_yarn_sicaksiz = skor(5000, 4000, t_yarn, 1.0)
print(f"sqrt(1/t) = 0.1 ln 4 + 1 = {kok:.6f};  1/t = {kok ** 2:.6f}")
print(f"ölçekli skor / ölçeksiz skor = {a_yarn / a_yarn_sicaksiz:.6f}")

print()
print("=== 5. HF transformers karşılaştırması (rope_init fonksiyonları, float32) ===")
import transformers
from transformers import LlamaConfig
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
print(f"transformers {transformers.__version__}, torch {torch.__version__}")


def hf(rp, maxpos, **kw):
    c = LlamaConfig(hidden_size=4096, num_attention_heads=32, head_dim=d,
                    max_position_embeddings=maxpos, rope_parameters=rp)
    f, a = ROPE_INIT_FUNCTIONS[rp["rope_type"]](c, "cpu", **kw)
    return f.double(), a


def bagil(a, b_):
    return ((a - b_).abs() / b_.abs()).max().item()


f_lin, _ = hf({"rope_type": "linear", "rope_theta": b, "factor": float(s)}, T * s)
f_dyn, _ = hf({"rope_type": "dynamic", "rope_theta": b, "factor": 1.0}, T, seq_len=T * s)
f_yarn, a_hf = hf({"rope_type": "yarn", "rope_theta": b, "factor": float(s),
                   "original_max_position_embeddings": T}, T * s)
print(f"PI   / HF 'linear'             : en büyük bağıl fark {bagil(olcekle('PI', d, b, T, s)[0], f_lin):.1e}")
print(f"NTK  / HF 'dynamic' (T'=8192)  : en büyük bağıl fark {bagil(t_ntk, f_dyn):.1e}")
print(f"YaRN / HF 'yarn' (makale (11)) : en büyük bağıl fark {bagil(t_yarn, f_yarn):.1e}")
# HF rampayı r'ye göre değil, boyut indisine göre doğrusal kurar (taban/tavan yuvarlamalı).
i = torch.arange(d // 2, dtype=torch.float64)
i_dus = math.floor((d * math.log(T / (32 * 2 * math.pi))) / (2 * math.log(b)))   # r = 32 olan indis
i_yuk = math.ceil((d * math.log(T / (1 * 2 * math.pi))) / (2 * math.log(b)))     # r = 1 olan indis
g_ind = 1 - torch.clamp((i - i_dus) / (i_yuk - i_dus), 0, 1)
t_ind = (1 - g_ind) * th / s + g_ind * th
print(f"rampa indisi: r=32 -> i={i_dus}, r=1 -> i={i_yuk}")
print(f"YaRN / HF 'yarn' (indise göre rampa): en büyük bağıl fark {bagil(t_ind, f_yarn):.1e}")
print(f"HF attention_factor = {a_hf:.6f}  (bizim sqrt(1/t) = {kok:.6f})")

print()
print("=== 6. PI makalesi Teorem 2.1: ara değerleme sınırı ve dış değerleme ===")
c = 10000.0
toplam = (th ** 2).sum().item()
print(f"sum theta_j^2           = {toplam:.6f}")
print(f"1/(1 - c^(-4/d))        = {1 / (1 - c ** (-4 / d)):.6f}")
print(f"d/(4 ln c) (makale (14)) = {d / (4 * math.log(c)):.6f}")
# Rastgele h_j ile a(D) = Re sum h_j e^{i D theta_j}; birim aralıkta doğrusal ara değerleme hatası.
h = torch.complex(torch.randn(d // 2), torch.randn(d // 2))
hmax = h.abs().max().item()
def a_fonk(Dpos, theta=th):
    return (h[None, :] * torch.exp(1j * Dpos[:, None] * theta[None, :])).real.sum(dim=1)
s1 = torch.arange(0, 2048, dtype=torch.float64)
ince = torch.linspace(0, 1, 65)[1:-1]
en_buyuk = 0.0
for parca in torch.split(s1, 256):
    sp = (parca[:, None] + ince[None, :]).flatten()
    a_ara = a_fonk(sp).reshape(len(parca), -1)
    a_sol, a_sag = a_fonk(parca), a_fonk(parca + 1)
    dogrusal = a_sol[:, None] * (1 - ince[None, :]) + a_sag[:, None] * ince[None, :]
    en_buyuk = max(en_buyuk, (a_ara - dogrusal).abs().max().item())
duzgun = hmax / (8 * (1 - c ** (-4 / d)))
makale = d * hmax / (32 * math.log(c))
print(f"max|h| = {hmax:.4f}")
print(f"ölçülen en büyük |a - a_lineer| (D in [0,2048], 63 ara nokta) = {en_buyuk:.4f}")
print(f"düzeltilmiş sınır max|h|/(8(1-c^(-4/d))) = {duzgun:.4f}   sınırı aşmaz: {en_buyuk <= duzgun}")
print(f"makalenin sınırı d max|h|/(32 ln c)       = {makale:.4f}")
# Dış değerleme: PI Ek C.1'deki deney (en küçük kareler ile a(D)'yi gürültüye uydur).
torch.manual_seed(1)
xs = torch.arange(0, T, dtype=torch.float64)
y = torch.randn(T)
def taban(Dpos, theta=th):
    xf = Dpos[:, None] * theta[None, :]
    return torch.cat([xf.sin(), xf.cos()], dim=1)
katsayi = torch.linalg.lstsq(taban(xs), y[:, None]).solution[:, 0]
x_genis = torch.arange(0, 4 * T, dtype=torch.float64)
a_genis = taban(x_genis) @ katsayi
x_ara = torch.arange(25, 75, 0.125)
a_ara = taban(x_ara) @ katsayi
print(f"uydurulan a(D): max|a| D<T = {a_genis[:T].abs().max().item():.2f}, "
      f"T<=D<2T = {a_genis[T:2 * T].abs().max().item():.2f}, "
      f"2T<=D<4T = {a_genis[2 * T:].abs().max().item():.2f}")
print(f"en büyük |katsayı| = {katsayi.abs().max().item():.3e}  (düşük frekans sütunları [0,T)'de neredeyse aynı)")
print(f"aynı a(D), D in [25,75] adım 0.125 (ara değerleme): max|a| = {a_ara.abs().max().item():.2f}")

print()
print("=== 7. Sönüm eğrisi: q=k=1, a(D) = (2/d) sum cos(D theta'_i) ===")
D = torch.arange(0, 4 * T, dtype=torch.float64)
egriler = {}
for y_ in YONTEMLER:
    t_, kok_ = olcekle(y_, d, b, T, s)
    egriler[y_] = (2.0 / d) * torch.cos(D[:, None] * t_[None, :]).sum(dim=1)
egriler["YaRN 1/t"] = egriler["YaRN"] * kok ** 2
noktalar = [1, 8, 64, 512, 2047, 4096, 8191]
print("yöntem     " + " ".join(f"D={n:<6d}" for n in noktalar))
for y_, e in egriler.items():
    print(f"{y_:9s} " + " ".join(f"{e[n].item():8.4f}" for n in noktalar))
print("yerel ayırt etme 1 - a(1):  " +
      "  ".join(f"{y_}={1 - egriler[y_][1].item():.5f}" for y_ in YONTEMLER))
pi_kontrol = (egriler["PI"][::4][:T] - egriler["temel"][:T]).abs().max().item()
print(f"PI eğrisi a_PI(4D) = a_temel(D) denetimi: en büyük fark {pi_kontrol:.1e}")

print()
print("=== 8. Taban seçimi: d=128, eğitim uzunluğu T=8192 ===")
for b_ in [10000.0, 500000.0, 1000000.0]:
    th_ = frekanslar(128, b_)
    lam_ = 2 * math.pi / th_
    print(f"b={b_:>9.0f}: en büyük dalga boyu {lam_.max().item():12.1f}   "
          f"tam tur atmayan boyut (lambda > 8192) {int((lam_ > 8192).sum()):2d} / 64   "
          f"(lambda > 131072) {int((lam_ > 131072).sum()):2d} / 64")
    a_ = lambda D_: (2.0 / 128) * torch.cos(D_ * th_).sum().item()
    print(f"           q=k=1 skoru a(D)/d: D=512 {a_(512):.4f}  D=8191 {a_(8191):.4f}  D=131071 {a_(131071):.4f}")

print()
print("=== 9. Kayan pencere maskesi (8 token, W=3, çökme noktası 1) ve KV belleği ===")
def kayan_maske(T, W, n_cokme=0):
    """True = dikkat edilir. Nedensel + son W konum + ilk n_cokme konum."""
    i_ = torch.arange(T)[:, None]
    j_ = torch.arange(T)[None, :]
    nedensel = j_ <= i_
    pencere = (i_ - j_) < W
    cokme = j_ < n_cokme
    return nedensel & (pencere | cokme)
mask = kayan_maske(8, 3, 1)
for satir in mask.int().tolist():
    print("  " + " ".join(str(v) for v in satir))
M_, H_, dh, bayt = 32, 32, 128, 2
token_basi = 2 * M_ * H_ * dh * bayt
print(f"token başına KV: 2*M*H*d_h*bayt = {token_basi} bayt = {token_basi / 2 ** 20:.2f} MiB")
for T_, ad in [(32768, "tam dikkat T=32768"), (4096 + 4, "pencere W=4096 + 4 çökme")]:
    print(f"  {ad:28s}: {token_basi * T_ / 2 ** 30:7.3f} GiB")

# ---------------------------------------------------------------- Grafikler
renk = {"temel": "#555555", "PI": "#1f5fbf", "NTK": "#c2571a", "YaRN": "#1a7f37", "YaRN 1/t": "#7a3fb5"}
ii = np.arange(d // 2)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for y_ in YONTEMLER:
    t_, _ = olcekle(y_, d, b, T, s)
    ax[0].semilogy(ii, (2 * math.pi / t_).numpy(), label=y_, color=renk[y_])
ax[0].axhline(T, ls="--", color="k", lw=0.8)
ax[0].axhline(T * s, ls=":", color="k", lw=0.8)
ax[0].text(1, T * 1.2, "T = 2048", fontsize=9)
ax[0].text(1, T * s * 1.2, "T' = 8192", fontsize=9)
ax[0].set_xlabel("çift indisi i")
ax[0].set_ylabel("dalga boyu λ'_i = 2π/θ'_i (token, log)")
ax[0].set_title("Dalga boyu (d=128, b=10000, s=4)")
ax[0].legend()
for y_ in YONTEMLER:
    ax[1].plot(ii, oranlar[y_].numpy(), label=y_, color=renk[y_], marker=".", ms=4)
ax[1].set_xlabel("çift indisi i")
ax[1].set_ylabel("görülmemiş açı oranı (m < 4T)")
ax[1].set_title("Eğitimde görülmemiş açılar, 4T'de")
ax[1].legend()
fig.tight_layout()
fig.savefig(CIKTI / "0006_dalga_boyu_aci.png", dpi=130)
plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 4.2))
for y_, e in egriler.items():
    ax.plot(D[1:].numpy(), e[1:].numpy(), label=y_, color=renk[y_], lw=0.9,
            ls="--" if y_ == "YaRN 1/t" else "-")
ax.set_xscale("log")
ax.axvline(T, ls="--", color="k", lw=0.8)
ax.set_xlabel("uzaklık Δ = m − n (log)")
ax.set_ylabel("a(Δ) / d   (q = k = 1)")
ax.set_title("Dikkat skorunun uzaklıkla sönümü")
ax.legend()
fig.tight_layout()
fig.savefig(CIKTI / "0006_sonum.png", dpi=130)
plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].plot(x_genis.numpy(), a_genis.numpy(), color="#c2571a", lw=0.7)
ax[0].scatter(xs.numpy(), y.numpy(), s=2, color="#1f5fbf")
ax[0].axvline(T, ls="--", color="k", lw=0.8)
ax[0].set_xlabel("uzaklık Δ")
ax[0].set_ylabel("a(Δ)")
ax[0].set_title("Dış değerleme: Δ > T")
ax[1].plot(x_ara.numpy(), a_ara.numpy(), color="#1a7f37", lw=0.9)
ax[1].scatter(np.arange(25, 75), (taban(torch.arange(25, 75, dtype=torch.float64)) @ katsayi).numpy(),
              s=8, color="k")
ax[1].set_xlabel("uzaklık Δ")
ax[1].set_title("Ara değerleme: Δ ∈ [25, 75], adım 0,125")
fig.tight_layout()
fig.savefig(CIKTI / "0006_dis_ara_degerleme.png", dpi=130)
plt.close(fig)
print()
print("grafikler: 0006_dalga_boyu_aci.png, 0006_sonum.png, 0006_dis_ara_degerleme.png")
```

Gerçek çıktı (yukarıdaki betiğin son çalıştırması, `kod/cikti/0006_cikti.txt`):

```
=== 1. RoPE iki yol: karmaşık ve gerçek (Ders 0005'in aynısı) ===
iki yolun en büyük farkı: 4.44e-16   (eşik 1e-12)
q_5.k_2 = -11.374140   q_105.k_102 = -11.374140

=== 2. Elle örnek: d=8, b=10000, T=512, s=4 (T'=2048), alfa=1, beta=32 ===
i      theta        lambda        r=T/lambda   gamma
0    1.000000        6.2832      81.48733  1.00000
1    0.100000       62.8319       8.14873  0.23060
2    0.010000      628.3185       0.81487  0.00000
3    0.001000     6283.1853       0.08149  0.00000
NTK yeni taban b' = b*s^(d/(d-2)) = 63496.04
theta' (her yöntem):
  temel 1.0000000  0.1000000  0.0100000  0.0010000   sqrt(1/t)=1.000000
  PI    0.2500000  0.0250000  0.0025000  0.0002500   sqrt(1/t)=1.000000
  NTK   1.0000000  0.0629961  0.0039685  0.0002500   sqrt(1/t)=1.000000
  YaRN  1.0000000  0.0422953  0.0025000  0.0002500   sqrt(1/t)=1.138629
en büyük açı (m = T'-1 = 2047) / eğitimde görülen en büyük açı (T*theta):
  temel   3.9980    3.9980    3.9980    3.9980
  PI      0.9995    0.9995    0.9995    0.9995
  NTK     3.9980    2.5186    1.5866    0.9995
  YaRN    3.9980    1.6910    0.9995    0.9995
görülmemiş açı oranı (0..2047 konumları; tam tur atan boyut 0):
  temel 0.0000  0.0000  0.1699  0.7495
  PI    0.0000  0.0000  0.0000  0.0000
  NTK   0.0000  0.0000  0.1431  0.0000
  YaRN  0.0000  0.0000  0.0000  0.0000

=== 3. d=128, b=10000, T=2048, s=4: 4T'de açı eğitimde görülen aralıkta mı? ===
lambda_i > T koşulu: i > (d/2) ln(T/2pi)/ln b = 40.210  ->  23 boyut tam tur atmaz
temel: dışarıda kalan boyut 23 / 64   en büyük görülmemiş oran 0.7499   (eşik: 0 boyut)
PI   : dışarıda kalan boyut  0 / 64   en büyük görülmemiş oran 0.0000   (eşik: 0 boyut)
NTK  : dışarıda kalan boyut 22 / 64   en büyük görülmemiş oran 0.3417   (eşik: 0 boyut)
YaRN : dışarıda kalan boyut  0 / 64   en büyük görülmemiş oran 0.0000   (eşik: 0 boyut)
NTK dışarıdaki boyutlar: i = 41 .. 62; açı çarpanı s*theta'/theta bu aralıkta 1.6227 .. 1.0222
NTK en düşük frekans: theta'_63/theta_63 = 0.250000 (1/s = 0.25)
NTK en yüksek frekans: theta'_0/theta_0 = 1.000000
YaRN: gamma=0 (tam PI) 23 boyut, gamma=1 (dokunma) 17 boyut, arada 24 boyut

=== 4. Göreli konum özelliği her yöntemde korunur; YaRN sıcaklığı ===
temel: q_5000.k_4000 = +6.28078453   q_7000.k_6000 = +6.28078453   fark 6.6e-13
PI   : q_5000.k_4000 = +3.27102988   q_7000.k_6000 = +3.27102988   fark 6.5e-13
NTK  : q_5000.k_4000 = +6.06452444   q_7000.k_6000 = +6.06452444   fark 2.7e-13
YaRN : q_5000.k_4000 = -10.16194436   q_7000.k_6000 = -10.16194436   fark 9.7e-13
sqrt(1/t) = 0.1 ln 4 + 1 = 1.138629;  1/t = 1.296477
ölçekli skor / ölçeksiz skor = 1.296477

=== 5. HF transformers karşılaştırması (rope_init fonksiyonları, float32) ===
transformers 5.23.0, torch 2.15.0+cu132
PI   / HF 'linear'             : en büyük bağıl fark 7.0e-08
NTK  / HF 'dynamic' (T'=8192)  : en büyük bağıl fark 7.9e-08
YaRN / HF 'yarn' (makale (11)) : en büyük bağıl fark 4.3e-01
rampa indisi: r=32 -> i=16, r=1 -> i=41
YaRN / HF 'yarn' (indise göre rampa): en büyük bağıl fark 1.6e-07
HF attention_factor = 1.138629  (bizim sqrt(1/t) = 1.138629)

=== 6. PI makalesi Teorem 2.1: ara değerleme sınırı ve dış değerleme ===
sum theta_j^2           = 3.998308
1/(1 - c^(-4/d))        = 3.998308
d/(4 ln c) (makale (14)) = 3.474356
max|h| = 2.8729
ölçülen en büyük |a - a_lineer| (D in [0,2048], 63 ara nokta) = 0.5203
düzeltilmiş sınır max|h|/(8(1-c^(-4/d))) = 1.4358   sınırı aşmaz: True
makalenin sınırı d max|h|/(32 ln c)       = 1.2477
uydurulan a(D): max|a| D<T = 0.65, T<=D<2T = 53804003562.85, 2T<=D<4T = 28682266047.65
en büyük |katsayı| = 8.608e+09  (düşük frekans sütunları [0,T)'de neredeyse aynı)
aynı a(D), D in [25,75] adım 0.125 (ara değerleme): max|a| = 0.27

=== 7. Sönüm eğrisi: q=k=1, a(D) = (2/d) sum cos(D theta'_i) ===
yöntem     D=1      D=8      D=64     D=512    D=2047   D=4096   D=8191  
temel       0.9702   0.7144   0.4769   0.2194   0.1363  -0.0529  -0.0131
PI          0.9981   0.8966   0.6203   0.3328   0.2159   0.2044   0.1239
NTK         0.9736   0.7506   0.5309   0.3183   0.3011   0.2529   0.0178
YaRN        0.9703   0.7211   0.5801   0.3745   0.2809   0.1671   0.0881
YaRN 1/t    1.2580   0.9349   0.7521   0.4856   0.3642   0.2166   0.1143
yerel ayırt etme 1 - a(1):  temel=0.02979  PI=0.00195  NTK=0.02636  YaRN=0.02968
PI eğrisi a_PI(4D) = a_temel(D) denetimi: en büyük fark 0.0e+00

=== 8. Taban seçimi: d=128, eğitim uzunluğu T=8192 ===
b=    10000: en büyük dalga boyu      54410.1   tam tur atmayan boyut (lambda > 8192) 14 / 64   (lambda > 131072)  0 / 64
           q=k=1 skoru a(D)/d: D=512 0.2194  D=8191 -0.0131  D=131071 -0.0501
b=   500000: en büyük dalga boyu    2559195.5   tam tur atmayan boyut (lambda > 8192) 29 / 64   (lambda > 131072) 15 / 64
           q=k=1 skoru a(D)/d: D=512 0.4703  D=8191 0.2478  D=131071 0.0563
b=  1000000: en büyük dalga boyu    5063255.8   tam tur atmayan boyut (lambda > 8192) 30 / 64   (lambda > 131072) 17 / 64
           q=k=1 skoru a(D)/d: D=512 0.4632  D=8191 0.3016  D=131071 -0.0080

=== 9. Kayan pencere maskesi (8 token, W=3, çökme noktası 1) ve KV belleği ===
  1 0 0 0 0 0 0 0
  1 1 0 0 0 0 0 0
  1 1 1 0 0 0 0 0
  1 1 1 1 0 0 0 0
  1 0 1 1 1 0 0 0
  1 0 0 1 1 1 0 0
  1 0 0 0 1 1 1 0
  1 0 0 0 0 1 1 1
token başına KV: 2*M*H*d_h*bayt = 524288 bayt = 0.50 MiB
  tam dikkat T=32768          :  16.000 GiB
  pencere W=4096 + 4 çökme    :   2.002 GiB

grafikler: 0006_dalga_boyu_aci.png, 0006_sonum.png, 0006_dis_ara_degerleme.png
```

**Doğrulamaların özeti.**

- RoPE'nin karmaşık ve gerçek yolu 4,4×10⁻¹⁶ farkla aynı (eşik 10⁻¹²); *q*₅·*k*₂ = *q*₁₀₅·*k*₁₀₂.
- 4*T*'de görülmemiş açıya giden çift sayısı (eşik 0): temel 23/64, PI 0/64, NTK 22/64, YaRN 0/64.
- Göreli konum özelliği dört yöntemde de korunur (fark < 10⁻¹²); YaRN ölçeği skoru tam 1/*t* = 1,296477 ile çarpar.
- PI ve NTK, HF transformers'ın `linear` ve `dynamic` türleriyle 10⁻⁷ bağıl farkla aynı (float32); YaRN, HF ile ancak rampa indise göre kurulunca aynı (1,6×10⁻⁷).
- PI sınırı: ölçülen 0,520 ≤ 1,436 (düzeltilmiş sınır). Dış değerlemede max |*a*|: içeride 0,65, dışarıda 5,4×10¹⁰.
- PI'nin sönüm eğrisi temel eğrinin *s* kat gerilmişidir: `a_PI (4Δ) = a(Δ)`, fark 0.

![Dalga boyu ve 4T'de görülmemiş açı oranı, dört yöntem](gorsel/k4-sek-05.png)

*Şekil 5a. Sol: her çiftin yeni dalga boyu *λ*′ᵢ = 2*π*/*θ*′ᵢ, log ölçek (*d* = 128, *b* = 10000, *s* = 4). Kesikli çizgi *T* = 2048, noktalı çizgi *T*′ = 8192. YaRN küçük *i*'de temel eğriyle, büyük *i*'de PI eğrisiyle çakışır. Sağ: *m* < 4*T* konumlarında görülmemiş açı oranı. Temel RoPE'de *i* ≥ 41 çiftleri bozulur (en çok %75); NTK'da *i* = 41..62 (en çok %34); PI ve YaRN her yerde sıfır.*

![Dikkat skorunun uzaklıkla sönümü, dört yöntem](gorsel/k4-sek-06.png)

*Şekil 5b. *q* = *k* = 1 için skor *a*(Δ)/*d* = (2/*d*) Σᵢ cos(Δ*θ*′ᵢ), log uzaklık ekseni. PI kısa uzaklıkta (Δ ≲ 100) en yavaş söner ve Δ = 1'de 1'e çok yakındır (yerel ayırt etme 15 kat azalır). Daha uzakta sıralama sabit değildir; eğriler birbirini keser: Δ = 512'de YaRN, Δ = 2047'de NTK ve YaRN PI'nin üstündedir. NTK ve YaRN kısa uzaklıkta temel eğriye yakındır, uzun uzaklıkta yukarıda kalır. Kesikli mor: YaRN'ın sıcaklıklı skoru, bütün eğri 1/*t* = 1,2965 ile çarpılmıştır. Dikey çizgi *T* = 2048. Bu RoFormer'ın uzun vadeli sönüm özelliğinin (§3.4.3) yöntemlere göre görünümüdür.*

![En küçük kareler ile uydurulan skor fonksiyonunun dış ve ara değerlemesi](gorsel/k4-sek-07.png)

*Şekil 5c. PI makalesi Şekil 2'nin tekrarı (Ek C.1 kodu, float64, tohum 1). Sol: [0, *T*)'de rastgele hedeflere uydurulan *a*(Δ) (mavi noktalar) içeride küçük kalır; *T*'den sonra 5×10¹⁰ mertebesine çıkar. Sağ: aynı fonksiyon tam sayılar arasında (0,125 adım) düzgün kalır; siyah noktalar tam sayı konumlardır.*

### Sık yapılan hatalar

**Hata 1: Ölçeklemeyi yalnız sorguya ya da yalnız anahtara uygulamak.** Belirti: kısa dizide bile çıktı bozulur. Neden: göreli konum özelliği *R*ₘᵀ*R*ₙ = *R*ₙ₋ₘ, iki tarafta aynı *θ*′ kullanılırsa geçerlidir. Sorgu *θ*/*s*, anahtar *θ* ile dönerse skor *mθ*/*s* − *nθ* açısına bağlanır; yalnız farka bağlı değildir. Düzeltme: cos/sin önbelleğini bir kez üret, *Q* ve *K*'ye aynısını uygula.

**Hata 2: YaRN sıcaklığını iki kez uygulamak.** Belirti: uzatılmış model kısa dizide bile aşırı keskin dikkat verir, perplexity artar. Neden: √(1/*t*) cos/sin önbelleğine gömülüdür (HF'de `attention_factor`); *q* ve *k*'nin ikisi ölçeklenir, skor zaten 1/*t* ile çarpılır. Bir de softmax'tan önce logit'i *t*'ye bölersen etki 1/*t*² olur. Düzeltme: ölçeği tek yerde uygula; kodun 4. bölümündeki gibi oranı 1/*t* ile denetle.

**Hata 3: Dinamik ölçeklemede RoPE'li anahtarı önbelleğe koymak.** Belirti: üretim uzadıkça çıktı yavaş yavaş anlamsızlaşır. Neden: Dynamic NTK'da *s* = max(1, ℓ′/*T*) her adımda değişir; eski anahtarlar eski *s* ile döndürülmüştür. Yeni sorgu yeni *s* ile döner; göreli konum özelliği bozulur. Düzeltme: KV önbelleğinde RoPE'den önceki anahtarı sakla (YaRN §3.4) ya da ölçeği üretim boyunca sabit tut.

**Hata 4: Rampayı yanlış çift indisiyle kurmak.** Belirti: YaRN'lı model ince ayarsız bile beklenenden kötü. Neden: rampa *γ* her çiftin *θ*ᵢ'sine göre hesaplanır. Yarı bölünmüş çift düzeninde (GPT-NeoX/LLaMA, Ders 0005) *i*. frekans *x*ᵢ ile `x_(i+d/2)`'ye uygulanır; bitişik düzende *x*₂ᵢ ile *x*₂ᵢ₊₁'e. Önbellek bir düzene, ağırlıklar öbürüne göre ise yüksek frekans çiftine düşük frekans ölçeği gider. Ayrıca makale rampası (*r*'ye göre) ile HF rampası (indise göre) farklıdır (6. bölüm). Düzeltme: modelin eğitildiği uygulamayı kullan; *θ*′ᵢ vektörünü referansla karşılaştır.

**Hata 5: factor ile original\_max\_position\_embeddings'i karıştırmak.** Belirti: HF'de YaRN ya da dinamik NTK beklenen *s* ile çalışmaz. Neden: YaRN rampası *r* = *T*/*λ* için özgün *T*'yi ister; dinamik NTK formülü `max_position_embeddings`'i özgün uzunluk sayar ve `b (f ℓ/T − (f − 1))^(d/(d−2))` kullanır. Kodun 5. bölümü `b′ = b s^(d/(d−2))`'yi ancak `factor=1` ve `seq_len` = *T*′ ile elde etti. Düzeltme: üretilen frekans vektörünü yazdır ve elle hesapla karşılaştır.

**Hata 6: Samanlıkta iğneyi geçmeyi "uzun bağlamı anlıyor" sanmak.** Belirti: test %100, ama uzun belge özetinde model ortadaki bilgiyi atlar. Neden: test tek bir sözcük eşleşmesini ölçer (9. bölüm). Düzeltme: uzun belge perplexity'si, çok iğneli ve çıkarım gerektiren testler ve kısa bağlam ölçütleri ile birlikte raporla.

**Hata 7: Kayan pencerede ilk token'ları atmak.** Belirti: pencere dolup ilk token düştüğü anda perplexity sıçrar. Neden: dikkat çökme noktası (11. bölüm); kalan ağırlıklar 1/(1 − *w*₀) kat büyür. Düzeltme: ilk birkaç token'ı pencerede sabit tut ve konumları önbellek içi sıraya göre ver.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** *d* = 128, *b* = 10000, eğitim uzunluğu *T* = 4096. Kaç çift eğitimde tam tur atmaz (*λ*ᵢ > *T*)?

a) 23

b) 46

c) 18

d) 64

**Soru 2.** NTK-farkında ölçeklemede *d* = 4, *s* = 4. Yeni taban *b*′ kaçtır?

a) 16 *b*

b) 4 *b*

c) 8 *b*

d) 2 *b*

**Soru 3.** YaRN, *α* = 1, *β* = 32. Bir çiftin dalga boyu *λ*ᵢ = 2*T*. Yeni frekansı nedir?

a) *θ*ᵢ (dokunulmaz)

b) `θ_is^(−2i/(d−2))`

c) (1/2)(*θ*ᵢ/*s* + *θ*ᵢ)

d) *θ*ᵢ/*s* (tam PI)

**Soru 4.** 24 katmanlı bir modelin her katmanı *W* = 4096 pencereli dikkat kullanıyor. Bir token, katmanlar üzerinden en çok kaç token geriden bilgi alabilir?

a) 4096

b) 98 280

c) 98 304

d) Sınırsız; RoPE göreli olduğu için

**Soru 5.** Bir başlıkta çökme token'ının softmax ağırlığı *w*₀ = 0,8. Bu token maskelenirse kalan ağırlıklara ne olur?

a) Değişmez; softmax her token için ayrı hesaplanır

b) Her biri 0,8 artar

c) Her biri 5 kat büyür

d) Hepsi eşitlenir

### Kendin yap

1. **Elle hesap.** *d* = 8, *b* = 10000, *T* = 1024, *s* = 2, *α* = 1, *β* = 32. Dört çift için *r*ᵢ, *γ*ᵢ, YaRN *θ*′ᵢ ve √(1/*t*) değerlerini bul. Sonucu kodun `olcekle("YaRN", 8, 1e4, 1024, 2)` çağrısıyla denetle. **Cevap:**  *λ* = (6,2832; 62,832; 628,32; 6283,2). *r* = 1024/*λ* = (162,97; 16,297; 1,6297; 0,16297). *γ* = (1; (16,297 − 1)/31 = 0,49347; (1,6297 − 1)/31 = 0,020314; 0). *θ*′₁ = (1 − 0,49347)·0,05 + 0,49347·0,1 = 0,074673. *θ*′₂ = (1 − 0,020314)·0,005 + 0,020314·0,01 = 0,0051016. *θ*′₀ = 1, *θ*′₃ = 0,0005. √(1/*t*) = 0,1 ln 2 + 1 = 1,069315. Dikkat: burada çift 2 (*λ* = 628 < *T* = 1024) tam tur attığı için rampaya girer; *T* = 512 örneğinde girmemişti.
2. **Bozup ölç: Dynamic NTK.** `gorulmemis_oran` fonksiyonunu kullanarak *d* = 128, *T* = 2048 için dinamik NTK'yı dene: ℓ′ = 2048, 3072, …, 8192 her uzunlukta *s* = ℓ′/*T* ile *b*′ hesapla ve *m* < ℓ′ konumlarında dışarıda kalan çift sayısını yazdır. Sabit *s* = 4 NTK ile karşılaştır.

**Cevap (yol):**

Döngüde `t_ = olcekle("NTK", 128, 1e4, 2048, l/2048)[0]` ve `gorulmemis_oran(th, t_, 2048, l)`. Bu makinede ölçülen (ayrı bir denetim betiği, aynı fonksiyonlar):

![Tablo](gorsel/k4-tab-05.png)

ℓ′ = *T*'de *s* = 1: model hiç değişmez. *T*'yi aşar aşmaz 22 çift dışarı taşar; sayı sabit kalır, taşma oranı büyür. *i* = 63 her uzunlukta güvendedir: en yavaş çift her *s* için tam 1/*s* yavaşlar. Dinamik sürümün kazancı kısa dizilerdedir: ℓ′ ≤ *T* iken modeli hiç değiştirmez (YaRN §3.4). ℓ′ = 8192'de sabit *s* = 4 NTK ile aynı sonucu verir (0,3417).

1. **Medium yazısı.** Başlık önerisi: "Saatin akrebi: RoPE'li modeller neden eğitim uzunluğunda duvara çarpar?" Üç şekil fikri: (1) Şekil 1 gibi üç kadran, görülen ve görülmemiş yaylar; (2) Şekil 3'teki *θ*′/*θ* eğrileri ile PI, NTK ve YaRN'ın tek resimde farkı; (3) Şekil 5c'deki dış değerleme patlaması ile ara değerlemenin düzgünlüğü yan yana. **İpucu:**  Yazıyı tek soru üstüne kur: "Göreli bir konum kodu neden uzunluğa genelleşmez?" Cevap üç cümle: düşük frekanslı çiftler tur tamamlamaz; bu çiftler mutlak konum gibi davranır; *T*'nin ötesinde görülmemiş açıya döner. Sonra üç çareyi bu cümleye göre sırala. Makalenin Teorem 2.1 adımındaki eşitsizlik yönü hatasını bir not olarak ekle.

## Cevaplar

### Konu 1: Gömme ve ölçekli nokta çarpımı dikkat

#### Önce hatırla

**Soru 1.** n-gram modeli her bağlamı ayrı bir tablo satırı olarak tutar. "kedi süt içti" ile "köpek süt içti" arasında hiçbir bağ yoktur. Gömme modeli her token'ı *d* boyutlu bir vektöre eşler. Benzer token'ların vektörleri yakın olursa, birinden öğrenilen bilgi diğerine de geçer. Ayrıca parametre sayısı bağlam uzunluğuyla üstel değil, doğrusal büyür. Bu derste aynı gömme tablosunun gradyanını türeteceğiz.

**Soru 2.** Tablo |𝒱| × d şeklindedir: 50 257·768 = 38 597 376 parametre. Sözlük büyüdükçe tablo da doğrusal büyür. Bu derste tablonun bir adımda yalnız küçük bir kısmının gradyan aldığını göreceğiz.

**Soru 3.** ∂*p*ᵢ/∂*z*ⱼ = *p*ᵢ(*δ*ᵢⱼ − *p*ⱼ), yani *J* = diag(*p*) − *pp*ᵀ. *p* → *e*ₖ ise *J* → diag(*e*ₖ) − *e*ₖ*e*ₖᵀ = 0. Softmax doyar ve girdisine gradyan geçirmez. Bu derste 1/√(*d*ₖ) ölçeğinin bu doygunluğu nasıl önlediğini nicel olarak göstereceğiz.

#### Kendini sına

**Soru 1: b)** Doğru: Var(*q*ᵀ*k*) = *d*ₖ = 64; standart sapma √(64) = 8. 64 varyanstır, standart sapma değildir. 1, ölçekli skorun standart sapmasıdır. √8 için bir yerde iki kez kök alınmış olur.

**Soru 2: d)** Doğru: `Ē_(v,:) = Σ_(t:x_t=v) X̄_(t,:)`. Görülmeyen satırın gradyanı sıfırdır. Token 5, konum 0 ve 2'de geçer; iki gradyan toplanır. "Son geçiş" seçeneği NumPy'daki `dE[idx] += G` hatasının sonucudur. Ortalama için bölme gerekirdi; zincir kuralında bölme yoktur.

**Soru 3: a)** Doğru: softmax kaydırmaya değişmezdir; *s* → *s* + *c***1** yönünde türev sıfırdır, yani **1**ᵀ*s̄* = 0. Cebirsel olarak Σⱼ *S̄*ᵢⱼ = Σⱼ *A*ᵢⱼ*Ā*ᵢⱼ − (Σₗ *A*ᵢₗ*Ā*ᵢₗ)·1 = 0. *A*'nın sütun toplamları 1 değildir; satır toplamları 1'dir. *G* herhangi bir matris olabilir.

**Soru 4: c)** Doğru: *A* *T*×*T*'dir; *T* 4 katına çıkınca *T*² 4² = 16 katına çıkar. 4 kat, *T* ile doğrusal büyüyen *Q*, *K*, *V*'nin artışıdır. Kodun 8. bölümünde *T* her iki katına çıktığında bellek 4 kat arttı.

**Soru 5: a)** Doğru: *f*(*PX*) = *Pf*(*X*). Çıktılar yalnız yeniden sıralanır; her token'ın çıktı vektörü aynıdır. Konumsuz dikkat için "komşu" kavramı yoktur; her token bütün token'lara eşit erişimle bakar. Ölçek ispatı değiştirmez. Ağırlıklar eşit olmak zorunda değildir; içeriğe bağlıdır.

### Konu 2: Çok başlı dikkat ve maskeleme

#### Önce hatırla

**Soru 1.** *q* ve *k*'nın bileşenleri bağımsız, ortalaması 0, varyansı 1 olsun. O zaman `q^T k = Σ_(r=1)^(d_k) q_r k_r` toplamının varyansı *d*ₖ olur. Bölme varyansı 1'e indirir. Bölmezsek skorlar büyür, softmax doyar ve gradyan söner. Bu derste *d*ₖ = *d*/*h* olur; ölçek başlık boyutuyla yapılır, model boyutuyla değil.

**Soru 2.** Eşdeğişir (equivariant) davranır. Girdinin satırlarını *P* permütasyon matrisiyle karıştırırsan çıktının satırları da aynı biçimde karışır: *f*(*PX*) = *P* *f*(*X*). Model sırayı göremez. Bu derste nedensel maske sıraya bağlı bir yapı ekler: *i*. konum yalnız *j* ≤ *i* konumlarına bakar.

**Soru 3.** Zincir kuralıyla: `p(x₁,…,x_T) = ∏ₜ₌₁^T p(xₜ | x_(< t))`. Her çarpan yalnız geçmişe bağlıdır. Nedensel maske bu koşulu dikkate taşır: *t*. konumun çıktısı geleceği görmez.

#### Kendini sına

**Soru 1: b)** Doğru: *d*ₖ = 768/12 = 64. Q, K, V izdüşümleri *h*·*d*·*d*ₖ = *d*²'şer, `W_O` *d*²: toplam 4*d*² = 2 359 296. Başlık sayısı sadeleşir. 3*d*² çıkış izdüşümünü unutur; 4·64²·12 her başlığın *d*ₖ×*d*ₖ olduğunu sanır.

**Soru 2: c)** Doğru: dolgu konumu anahtar olarak maskelidir, ağırlığı tam 0'dır. Ama IEEE 754'te 0·NaN = NaN; Σⱼ *a*ᵢⱼ*v*ⱼ NaN olur. Softmax paydası satır bazındadır, ortak değildir. `W_O` konum bazlıdır; konumları karıştırmaz.

**Soru 3: a)** Doğru: bu sınıfta `True` "bakma" demektir. Alt üçgen (köşegen dahil) yasaklanır, yalnız j > i izinli kalır. Son satırda (*i* = *T*) izinli anahtar yoktur: boş satır. Doğrusu `~tril` ya da `triu(..., diagonal=1)`.

**Soru 4: d)** Doğru: her *t* konumu *x*ₜ₊₁'i tahmin eder (hedef bir kaydırılmıştır; son konumun hedefi bir sonraki token'dır). Maske her tahminin yalnız kendi önekini görmesini sağlar. *T*(*T* + 1)/2 izinli dikkat girişi sayısıdır, tahmin sayısı değil.

**Soru 5: b)** Doğru: satırlar sorgular (`T_q = 20`), sütunlar anahtarlar (*T*ₖ = 50). Kaynak cümlenin tamamı bilindiği için nedensel maske yoktur; yalnız kodlayıcı tarafındaki dolgu anahtarları gizlenir. Nedensel maske kod çözücünün öz-dikkatindedir.

### Konu 3: Konum kodlama: mutlak ve RoPE

#### Önce hatırla

**Soru 1.** Çıkış da aynı biçimde karışır: *f*(*PX*) = *P* *f*(*X*). Skor matrisi *PQK*ᵀ*P*ᵀ olur. Satır bazlı softmax permütasyonla değişmez. Sonra *PV* ile çarpım *P* softmax(*QK*ᵀ/√(*d*ₖ)) *V* verir. Model "köpek adamı ısırdı" ile "adam köpeği ısırdı" cümlelerini aynı token torbası olarak görür. Bu dersin konusu, bu torbaya sıra bilgisini eklemektir.

**Soru 2.** Maske, skor matrisinin üst üçgenine −∞ ekler. Softmax'ta `e^(−∞) = 0` olur; gelecek token'ın olasılığı sıfırdır. Genel kural: *s*ᵢⱼ'ye *c* eklemek o token'ın ağırlığını *e*ᶜ katına çıkarır (normalizasyondan önce). Negatif *c* ağırlığı küçültür. ALiBi bu kuralı kullanır: uzak token'ın skoruna uzaklıkla orantılı negatif bir sayı ekler.

**Soru 3.** Değiştirmez: (*Ru*)ᵀ(*Rv*) = *u*ᵀ*R*ᵀ*R* *v* = *u*ᵀ*v*. Böyle bir matris dik matristir (orthogonal matrix). Uzunluğu ve açıyı korur. RoPE'de sorgu ve anahtar farklı açılarla döner; iç çarpım yalnız iki açının farkını görür. Bu dersin ana ispatı bu bilgiye dayanır.

#### Kendini sına

**Soru 1: c)** Doğru: *M*ₖ'nın blokları cos *kω*ᵢ ve sin *kω*ᵢ içerir (Bölüm 3, adım 4). Toplam açı formülünde *pω*ᵢ yalnız sağdaki vektörde kalır. Kod bunu bütün *p*'ler için tek bir *M*ₖ ile 2,6×10⁻¹⁵ hatayla doğrular. *x*ₚ konum koduna hiç girmez.

**Soru 2: a)** Doğru: `θ_32 = 10000^(−64/128) = 10000^(−1/2) = 0,01`. Dalga boyu 2*π*/0,01 ≈ 628 konumdur. 0,0001 10000⁻¹'dir; üs −2*j*/*d* iken *j* = 64 gerekir, ama *j* en çok 63'tür. 0,5 ve 100 üssün yanlış okunmasıdır.

**Soru 3: b)** Doğru: skorlar ve softmax ağırlıkları değişmez (*R*ₘᵀ*R*ₙ = *R*ₙ₋ₘ). Ama *o*′ₘ = Σₙ *a*ₘₙ*R*ₙ₊ₛ*v*ₙ = *R*ₛ Σₙ *a*ₘₙ*R*ₙ*v*ₙ = *R*ₛ *o*ₘ. Kod 8. bölüm *O*₃₇ = *R*₃₇*O*₀'ı 3×10⁻¹⁵ ile doğrular. Sonraki katman *s*'yi bilmez; aynı içerik farklı vektör olur.

**Soru 4: d)** Doğru: şekiller aynı olduğu için hata çıkmaz. *m* = *n*'de dönme sadeleşir; köşegen doğru kalır (kod: 4×10⁻¹⁵). Köşegen dışında yanlış boyutlar birlikte döner (en büyük fark 28,9). İki düzen ancak `W_q`, *W*ₖ satırları *π* ile dizilirse eşdeğerdir.

**Soru 5: c)** Doğru: `s_h = 2^(−8h/H)`, *H* = 8: *s*₁ = 2⁻¹ = 1/2, *s*₈ = 2⁻⁸ = 1/256. Geometrik dizidir ve öğrenilmez. İlk başlık uzak token'ları güçlü bastırır (yerel bakar), son başlık neredeyse hiç bastırmaz.

### Konu 4: RoPE ile bağlam uzatma

#### Önce hatırla

**Soru 1.** *R*ₘ blok köşegen bir dönme matrisidir. Dönme matrisi ortogonaldir ve *R*ₘᵀ*R*ₙ = *R*ₙ₋ₘ olur (Ders 0005'teki ispat). Bu yüzden (*R*ₘ*q*)ᵀ(*R*ₙ*k*) = *q*ᵀ*R*ₘᵀ*R*ₙ*k* = *q*ᵀ*R*ₙ₋ₘ*k*. Sonuç *m* ve *n*'ye ayrı ayrı değil, yalnız farkına bağlıdır. Bu derste bu özellik her ölçekleme yönteminde korunacak.

**Soru 2.** *i* = 0 için *θ*₀ = *b*⁰ = 1 radyan/token. *i* = *d*/2 − 1 = 63 için `θ_63 = 10000^(−126/128) ≈ 1,1548×10^(−4)` radyan/token. İkisi arasında oran yaklaşık 8660 kattır. Bu dersin bütün sorusu bu geniş aralıktan çıkar: hızlı çiftler çok tur atar, yavaş çiftler eğitim boyunca tur bile tamamlamaz.

**Soru 3.** Gelecekteki her konuma (*j* > *i*) −∞ eklenir. `e^(−∞) = 0` olduğu için bu konumların softmax ağırlığı tam sıfır olur; kalan ağırlıkların toplamı yine 1'dir. Bu derste aynı fikri kayan pencere maskesine genişleteceğiz: çok eski konumlar da −∞ alır.

#### Kendini sına

**Soru 1: c)** Doğru: *i*\* = 64·ln(4096/2*π*)/ln 10000 = 64·6,480/9,210 = 45,03. *i* = 46, …, 63: 18 çift. 23, *T* = 2048 için doğru sayıdır; *T* iki katına çıkınca eşik yukarı kayar. 46 eşiğin indisidir, sayı değil.

**Soru 2: a)** Doğru: `b′ = b s^(d/(d−2)) = b·4^(4/2) = 16b`. Denetim: *d* = 4'te iki çift var; son çiftin frekansı `b′^(−1/2) = (16b)^(−1/2) = b^(−1/2)/4`. Tam 1/*s* kadar yavaşlamıştır. 4*b* seçeneği üssü unutur: o zaman son çiftin frekansı 1/4'e değil, yalnız yarıya iner.

**Soru 3: d)** Doğru: *r* = *T*/*λ*ᵢ = 0,5 < *α* = 1, dolayısıyla *γ* = 0 ve *h*(*θ*ᵢ) = *θ*ᵢ/*s*. Çift eğitimde yarım tur atmıştır; dış değerlemeye hiç izin verilmez. İkinci seçenek NTK'nın formülüdür; YaRN bu bölgede NTK'dan farklıdır.

**Soru 4: b)** Doğru: tek katman *W* − 1 = 4095 geriye bakar; *M* katmanda *M*(*W* − 1) = 24·4095 = 98 280. 24·4096 = 98 304, her katmanda token'ın kendisini de bir adım sayar. Bilgi bu yolla gelir ama her katmanda sıkıştırılarak; doğrudan dikkatle değil.

**Soru 5: c)** Doğru: *w*′ⱼ = *w*ⱼ/(1 − *w*₀) = *w*ⱼ/0,2 = 5 *w*ⱼ. Kalan logit'ler değişmez; yalnız payda küçülür. Kalanların birbirine oranı değişmez. Ama toplam ağırlıkları 0,2'den 1'e çıkar; çıktıya katkıları 5 kat büyür. Softmax satır bazlıdır; bir token'ın çıkması bütün satırı etkiler.

## Ders özeti

- Dikkat girdiye bağlı ağırlıklı ortalamadır: *Q* = *XW*Q, *K* = *XW*K, *V* = *XW*V. Skor *QK*ᵀ'dir; Var(*q*ᵀ*k*) = *d*ₖ olduğu için skor 1/√*d*ₖ ile ölçeklenir. Elle örnek *T* = 3, *d*ₖ = 2 alır. Konumsuz dikkat permütasyona eşdeğişirdir, bu yüzden konum bilgisi ayrıca verilir.
- Çok başlı dikkatte *d*ₖ = *d*/*h*; başlıklar birleştirilir ve *W*O uygulanır. Nedensel maske üst üçgene −∞ ekler; eğitimde *T* tahmin paralel yapılır. Elle örnek *T* = 3, *d* = 4, *h* = 2 alır; √*d*ₖ = 1,4142.
- Sinüzoidal kodlamada sabit kayma bir dönmedir. RoPE *Q* ve *K*'ya uygulanır, *V*'ye uygulanmaz; iç çarpım yalnız *m* − *n* farkına bağlıdır. *d* = 2, *θ* = *π*/4 örneğinde *q* = (1, 2), *k* = (2, 1) için konumsuz iç çarpım 4'tür; fark 1 iken skor 0,7071, fark 2 iken −3'tür.
- *d* = 8, *b* = 10000, *T* = 512, *s* = 4 ayarında *θ* = (1; 0,1; 0,01; 0,001) ve eğitimde çift 0 yaklaşık 81, çift 1 yaklaşık 8 tur atar. NTK tabanı 63 496,04 olur. Pozisyon ara değerlemesi (PI) frekansı 4'e böler; YaRN dalga boyuna göre karıştırır ve sıcaklık çarpanı 1,138629'dur.

## Gezinme

- Önceki ders: Derin Öğrenme 7.1 — Dil modelleme ve tokenizasyon (yakında)
- Sonraki ders: Derin Öğrenme 7.3 — Transformer ve sıfırdan GPT (yakında)
- Aşama dizini: [Derin Öğrenme 7 — Transformer, LLM ve görü-dil modelleri: dizin](https://rose-omer.github.io/ml-yol-haritasi/asama-7/index.html)
- Kod (depo): [https://github.com/rose-omer/ml-yol-haritasi](https://github.com/rose-omer/ml-yol-haritasi)

## Kaynaklar

Kaynak 1: [Vaswani ve ark. — Attention Is All You Need (2017)](https://arxiv.org/abs/1706.03762) — Konu 1: . §1 (RNN'lerin sıralı hesabı ve dikkat); §3.2 (dikkatin tanımı: sorgu, anahtar-değer çiftleri, uyum fonksiyonu); §3.2.1 ölçekli nokta çarpımı dikkat, Denklem (1) ve dipnot 4 (*q*·*k*'nın ortalaması 0, varyansı *d*ₖ); §3.2.2 izdüşüm matrislerinin şekilleri; §3.2.3 öz-dikkat; §3.4 gömmeler ve `√(d_(model))` çarpanı; §4 Tablo 1 (katman başına karmaşıklık *O*(*n*²·*d*), sıralı işlem, en uzun yol). Konu 2: . §3.1 (kod çözücü maskesi ve bir konum kaydırılmış çıktı gömmeleri, s. 3); §3.2.1, denklem (1) (ölçekli nokta çarpımı dikkat, s. 4); §3.2.2 (çok başlı dikkat, MultiHead tanımı, `W_Q^i, W_K^i, W_V^i, W_O` şekilleri, *h* = 8, *d*ₖ = *d*ᵥ = 64, tek başlıkta ortalamanın sınırı, hesap maliyetinin tek başlıkla benzerliği, s. 4-5); §3.2.3 (dikkatin üç kullanımı; kod çözücüde −∞ ile maskeleme, s. 5); §5.4 (artık dropout, `P_(drop) = 0,1`, s. 8); §6.2 Tablo 3, (A) satırları (başlık sayısı deneyi, s. 9); §6.3 (dikkat ve artık dropout'u, s. 9). Konu 3: (arXiv 1706.03762). §3.4 (gömmenin `√(d_(model))` ile çarpılması, s. 5); §3.5 (sinüzoidal kod, geometrik dalga boyları, kaymanın doğrusal olması, s. 6); Tablo 3 satır E (öğrenilmiş gömme, s. 9).

Kaynak 2: [Jurafsky, Martin — Speech and Language Processing, 3. baskı taslağı](https://web.stanford.edu/~jurafsky/slp3/) — Konu 2: (19 Ağustos 2026 taslağı). §7.1, denklem (7.15)-(7.20) (çok başlı dikkat, s. 183-184); §7.3, denklem (7.33)-(7.38) (tek matrisle paralel hesap, nedensel maske `M_(ij) = −∞, j > i`, çok başlı dikkatin paralel hali, s. 189-191); §7.7, denklem (7.54) ve "teacher forcing" (s. 201); §9.2, denklem (9.1) (çift yönlü kodlayıcı: maskenin kaldırılması, s. 228-230); §13.3, denklem (13.11)-(13.12) (çapraz dikkat, s. 285).

Kaynak 3: [Su ve ark. — RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864) — Konu 3: (arXiv 2104.09864v5). §2.1 denklem 1-2; §2.2 denklem 3-4 (mutlak kod); §2.3 denklem 5-10 (göreli yöntemler); §3.1 denklem 11 (hedef koşul); §3.2.1 denklem 12-13 (2B çözüm); §3.2.2 denklem 14-16 (genel biçim, `R_(Θ,m)^d`); §3.3 (uzun vadeli sönüm, `θ_i = 10000^(−2i/d)`); §3.4.1 denklem 20-33 (2B türetme); §3.4.2 denklem 34 (verimli uygulama); §3.4.3 denklem 35-37 ve Şekil 2 (sönüm). Konu 4: §3.2, (15)-(16): dönme matrisi ve *θ*ᵢ; §3.3: uzun vadeli sönüm; §3.4.3, (35)-(37): sönümün Abel dönüşümüyle sınırı.

Kaynak 4:  — Konu 3: Radford ve ark. — Language Models are Unsupervised Multitask Learners (GPT-2 raporu). §2.3 (bağlam 512'den 1024 token'a).

Kaynak 5: [Chen ve ark. — Extending Context Window of Large Language Models via Positional Interpolation](https://arxiv.org/abs/2306.15595) — Konu 3: (arXiv 2306.15595). §1: ALiBi'nin dış değerlemesi, RoPE'nin zayıf dış değerlemesi. Ders 0006'nın konusu. Konu 4: §2.1, (1)-(2): RoPE skoru; §2.2, (3): dış değerlemenin baz açılımıyla açıklaması; §2.3, (4)-(8): PI ve Teorem 2.1; Ek A, (9)-(17): ispat; §3.1: ince ayar ayarları; §3.3 ve Tablo 4: passkey ile etkin bağlam; Tablo 1 ve 3: perplexity; Ek C.1: Şekil 2 kodu.

Kaynak 6: [Peng ve ark. — YaRN: Efficient Context Window Extension of Large Language Models](https://arxiv.org/abs/2309.00071) — Konu 3: (arXiv 2309.00071). Giriş (göreli kodların listesi, genelleme sınırı); §2.1 denklem 3-6 (RoPE'nin karmaşık yazımı ve bitişik eşleme, `θ_d = b^(−2d/|D|)`). Konu 4: §2.1-2.2, (5)-(8): kalıp *g*, *h* ve dalga boyu; §3.1: NTK-farkında; §3.2, (10)-(13): NTK-by-parts ve rampa; §3.3, (14)-(15): sıcaklık; §3.4: dinamik ölçekleme; Ek A.1-A.2, (16)-(22): PI ve *b*′ türetmesi; Ek A.3, (23); §4.1 ve Tablo 1: 128k ince ayarı; §3.1 dipnotu: Code Llama ABF (*b* = 10⁶).

Kaynak 7:  — Konu 3: Press ve ark. — Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation (ALiBi, 2022). Bu kaynak indirilmedi; adla anılır.

Kaynak 8:  — Konu 3: Hugging Face Transformers 5.23.0, `models/llama/modeling_llama.py`: `LlamaRotaryEmbedding`, `rotate_half`, `apply_rotary_pos_emb` (kurulu paketten okundu).

Kaynak 9: [Qwen2.5-VL Technical Report](https://arxiv.org/abs/2502.13923) — Konu 4: §2.2.2 ve Tablo 2: ön eğitimde dizi uzunluğu çizelgesi (8192 → 32768).

Kaynak 10: [Brown ve ark. Language Models are Few-Shot Learners (GPT-3)](https://arxiv.org/abs/2005.14165) — Konu 4: §2.1: tam ve yerel bantlı seyrek dikkatin katmanlarda sırayla kullanılması.

Takıldığın adımı yorumlara yaz; ders numarasını ve adımı belirt.
