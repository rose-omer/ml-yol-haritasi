# Derin Öğrenme 7.3 — Transformer ve sıfırdan GPT: transformer bloğu, SwiGLU, GPT modeli ve eğitim

Derin Öğrenme Türkçe · Aşama 7 · Ders 7.3 · Okuma süresi: yaklaşık 109 dk

**Bu dersin sonunda:**

- Transformer bloğunu artık akış görüşüyle kurar, pre-norm ve post-norm yerleşimini, FFN'yi ve SwiGLU'yu (8/3 *d* gizli boyutun parametre eşitliğinden türetilmesiyle) açıklarsın.
- Bir bloğun parametre sayısını (yaklaşık 12*d*²) ve token başına ileri geçiş FLOP'unu (yaklaşık 2*N*) sayar, giriş ve çıkış gömmesinin bağlanmasını ve uzman karışımı fikrini yorumlarsın.
- GPT-2 small için parametre ve FLOP sayımını kâğıtta yapar; yalnız kod çözücü, yalnız kodlayıcı ve kodlayıcı-kod çözücü mimarilerini karşılaştırırsın.
- Hedef kaydırmayı, çapraz entropiyi, başlangıç kaybının ln|𝒱| olmasını, GPT-2 ilklendirmesini ve artık izdüşümlerinin 1/√(2*M*) ölçeğini gerekçesiyle açıklarsın.
- Eğitim döngüsünü (AdamW, warmup + kosinüs, norm kırpma, bfloat16, gradyan biriktirme) elle sayılarla izler, doğrulama perplexity'sini ve bit/bayt değerini hesaplarsın.
- Tek dosyalık GPT'yi PyTorch ile yazar, parametre sayısını formül ve `numel` ile karşılaştırır, tek batch ezberletme testini ve KV önbelleksiz üretimin maliyetini ölçersin.

## Bu derste

- Konu 1: Transformer bloğunun tamamı
- Konu 2: Sıfırdan GPT: model ve eğitim

## Konu 1: Transformer bloğunun tamamı

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 0004).** Sapmasız çok başlı dikkatin parametre sayısı nedir? Başlık sayısı *h* değişince neden değişmez?

**Soru 2 (Ders 0005).** RoPE neden *Q* ve *K*'ya uygulanır, *V*'ye uygulanmaz? Bütün dizi *p* konum kaydırılınca dikkat skoru neden değişmez?

**Soru 3.** Soru 3 (Aşama 3, Ders 0017): RMSNorm'un formülü nedir? Pre-norm ile post-norm bloğu nasıl yazılır?

### Neden gerekli

Önceki dört derste parçaları tek tek kurduk: gömme ve dikkat (Ders 0003), çok başlı dikkat ve maske (Ders 0004), RoPE (Ders 0005 ve 0006). Bir dil modeli bu parçaları tek bir *blok* içinde birleştirir ve bloğu *M* kez üst üste koyar. Bu derste bloğun tamamını kurarız.

- **Mimari kararlar.** Normun yeri, FFN'in türü, gömmelerin paylaşımı modelin boyutunu ve kararlılığını belirler. Bugünkü açık modeller 2017 tasarımından birkaç noktada ayrılır: pre-norm, RMSNorm, RoPE, SwiGLU.
- **Bütçe hesabı.** Bir modelin kaç parametresi olduğunu ve bir token'ın kaç FLOP tuttuğunu kâğıtta hesaplayabilmelisin. Ölçekleme yasaları (Ders 0010) ve bellek planı bu iki sayıya dayanır.
- **Sonraki ders.** Ders 0008'de bu bloğu kullanarak sıfırdan bir GPT eğiteceğiz.

Bu derste gösterim: *d* model boyutu (makalede `d_(model)`), *h* başlık sayısı, *d*ₕ = *d*/*h*, *M* blok sayısı (makalelerde *N* ya da `n_(layer)`), *T* bağlam uzunluğu, *V* sözlük boyutu, `d_ff` FFN gizli boyutu (kodda `h_ff`). Bu derste *N*, gömme dışındaki matris parametrelerinin sayısıdır (Kaplan ve ark. gösterimi). Vektörler satır vektörüdür: *y* = *xW*. PyTorch'un `nn.Linear` katmanı *W*ᵀ saklar.

### Sezgi

Bloğu bir boru hattı gibi değil, bir **ortak hat** gibi düşün. Her token'ın *d* boyutlu bir vektörü vardır: **artık akış (residual stream)**. Akış gömmeyle başlar ve çıkış başına kadar gider. Her alt katman akıştan bir kopya *okur* (önce normalleştirir), bir şey hesaplar ve sonucu akışa *ekler*. Akışı silen ya da değiştiren yoktur; herkes yalnız toplar.

- **Dikkat** token'lar arasında bilgi taşır: bir token, önceki token'ların akışından okur.
- **FFN** her token'ı ayrı işler: aynı ağırlıklar her konuma uygulanır.

![Pre-norm Transformer bloğu ve artık akış](gorsel/k1-sek-01.png)

*Şekil 1. Pre-norm bloğu ve artık akış. Mavi çizgi akıştır. Her alt katman akışı RMSNorm ile okur, sonucunu çıkış matrisiyle (W\_O ya da W₂) akışa ekler. Akış hiçbir yerde normalleştirilmez; bu yüzden çıkış başından önce bir son norm gerekir. Çıkış başı gömme tablosunu paylaşabilir (ağırlık bağlama).*

Kapılı FFN'i şöyle düşün: FFN'in gizli katmanında her birim iki sayının çarpımıdır. Biri "ne kadar geçsin" diyen kapı, öbürü "ne geçsin" diyen değerdir. Uzman karışımı bu fikri bir adım öteye taşır: token başına bütün FFN yerine, bir yönlendiricinin seçtiği birkaç küçük FFN çalışır.

### Matematik: adım adım

#### 1. Özgün mimari: kodlayıcı, kod çözücü, çapraz dikkat

"Attention Is All You Need" (Vaswani ve ark. 2017) bir çeviri modelidir. Kaynak cümleyi okur, hedef cümleyi üretir. Mimari iki yığından oluşur (§3.1):

- **Kodlayıcı (encoder).** *M* = 6 özdeş katman. Her katmanda iki alt katman: maskesiz çok başlı öz-dikkat ve konum bazlı FFN. Kaynak cümlenin her token'ı bütün token'lara bakabilir.
- **Kod çözücü (decoder).** *M* = 6 özdeş katman. Üç alt katman: nedensel öz-dikkat, çapraz dikkat (cross-attention), FFN. Nedensel maske (Ders 0004) *i*. konumun yalnız ≤ *i* konumlara bakmasını sağlar. Kod çözücü girdisi bir konum sağa kaydırılır. Bu iki önlem birlikte, *i*. tahminin yalnız *i*'den önceki çıktılara bağlı olmasını sağlar (§3.1).

**Çapraz dikkat** (§3.2.3, "encoder-decoder attention"). `H ∈ ℝ^(T_x×d)` kodlayıcının son çıktısı, `Y ∈ ℝ^(T_y×d)` kod çözücü akışı olsun. Sorgu kod çözücüden, anahtar ve değer kodlayıcıdan gelir:

![Formül: Q = YW_Q \in \mathbb{R}^{T_y\times d_k},\quad K = HW_K \in \mathbb{R}^{T_x\times d_k},\quad V = HW_V \in \mathbb{R}^{T_x\times d_v},\quad \mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V \in \mathbb{R}^{T_y\times d_v}](gorsel/k1-form-01.png)

- Skor matrisi `T_y×T_x`'tir; kare olmak zorunda değildir.
- Nedensel maske yoktur: kaynak cümlenin tamamı baştan bilinir. Dolgu maskesi (Ders 0004) yine gerekir.
- *H* bir kez hesaplanır. Altı kod çözücü katmanının her biri onu kendi `W_K, W_V` matrisleriyle okur.

**Post-norm yerleşimi.** Her alt katmanın çıktısı LayerNorm(*x* + Sublayer(*x*))'tir (§3.1). Norm, toplamadan *sonra* gelir. Bütün alt katmanlar ve gömmeler *d* = 512 boyutlu çıktı verir; toplama ancak böyle mümkündür. Her alt katman çıktısına, toplamadan önce `P_(drop) = 0,1` dropout uygulanır (§5.4). İki yerleşimin karşılaştırması Aşama 3, Ders 0017'dedir.

**FFN** (§3.3, denklem 2): FFN(*x*) = max(0, *xW*₁ + *b*₁)*W*₂ + *b*₂, `d_ff = 2048 = 4·512`. **Gömme** (§3.4): iki gömme tablosu ve softmax öncesi doğrusal katman aynı matrisi paylaşır; gömme katmanında ağırlıklar √*d* ile çarpılır. Konum bilgisi sinüzoidal koddur (§3.5; Ders 0005). Temel model: *M* = 6, *d* = 512, `d_ff = 2048`, *h* = 8, *d*ₖ = *d*ᵥ = 64, 65 milyon parametre (Tablo 3).

![Özgün Transformer kodlayıcı-kod çözücü mimarisi](gorsel/k1-sek-02.png)

*Şekil 2. Özgün Transformer (2017, temel model). Sol: kodlayıcı, sağ: kod çözücü. "Ekle + LayerNorm" kutusu LayerNorm(x + Sublayer(x)) demektir (post-norm); her alt katmanın artık bağlantısı bu kutuya girer. Mavi yol: kodlayıcı çıktısı H, kod çözücünün her katmanındaki çapraz dikkate K ve V olarak gider. İki gömme tablosu ve çıkış katmanı aynı matrisi paylaşır.*

#### 2. Özgün öğrenme oranı çizelgesi

Eniyileyici Adam'dır: *β*₁ = 0,9, *β*₂ = 0,98, *ε* = 10⁻⁹ (§5.3). Öğrenme oranı adım *s*'ye göre değişir (denklem 3):

![Formül: \eta(s) = d^{-1/2}\cdot\min\!\left(s^{-1/2},\; s\cdot w^{-3/2}\right),\qquad w = 4000](gorsel/k1-form-02.png)

![Türetme kartı: 2. Özgün öğrenme oranı çizelgesi](gorsel/k1-tur-01.png)

*Türetme kartı: Özgün öğrenme oranı çizelgesi (adımlar numaralı).*

Çizelge *d*'ye bağlıdır: geniş model daha küçük öğrenme oranı alır. Warmup'ın gerekçesi Aşama 3, Ders 0013'tedir.

> **Sonuç: özgün çizelge.** s < w: doğrusal artış; s > w: `∝ s^(−1/2)` azalış. Tepe *s* = *w*'de, değeri `(dw)^(−1/2)`.

#### 3. Blok yapısı, pre-norm ve son normalizasyon

Bugünkü yalnız kod çözücü modellerin bloğu (Şekil 1) iki alt katmandan oluşur. *x*⁽ˡ⁾ bloğa giren akış olsun (*T*×*d*):

![Formül: u^{(l)} = x^{(l)} + \mathrm{Attn}\big(\mathrm{Norm}_1(x^{(l)})\big),\qquad x^{(l+1)} = u^{(l)} + \mathrm{FFN}\big(\mathrm{Norm}_2(u^{(l)})\big)](gorsel/k1-form-03.png)

Bu pre-norm yerleşimidir: norm, alt katmanın girdisine uygulanır. GPT-2 bu yerleşime geçmiştir: "LayerNorm her alt bloğun girdisine taşındı" (GPT-2 raporu §2.3). Çıkış:

![Formül: \text{logit} = \mathrm{Norm}_f\big(x^{(M)}\big)\,W_{\text{out}}](gorsel/k1-form-04.png)

**Son norm neden gerekir?** Pre-norm'da akışın kendisi hiçbir yerde normalleştirilmez. Akışın ölçeğini kestirelim.

![Türetme kartı: 3. Blok yapısı, pre-norm ve son normalizasyon](gorsel/k1-tur-02.png)

*Türetme kartı: Blok yapısı, pre-norm ve son normalizasyon (adımlar numaralı).*

Kodun 6. bölümü bunu ölçer: 12 bloklu rastgele ilklendirilmiş modelde pre-norm akışın RMS'i 1,002'den 1,168'e çıkar; son normdan sonra 1,0'dır. Post-norm'da her blok çıkışı zaten normalleştirilmiştir; RMS her blokta 1,000'dır ve ek son norm gerekmez.

> **Sonuç: blok.** *x* ← *x* + Attn(Norm(*x*)), sonra *x* ← *x* + FFN(Norm(*x*)). Pre-norm modelde *M* bloktan sonra bir son norm gelir.

#### 4. Artık akış görüşü

**Önerme.** Pre-norm modelde 2*M* alt katman sırayla *y*ⱼ = *F*ⱼ(Normⱼ(*x*ⱼ₋₁)) yazar ve *x*ⱼ = *x*ⱼ₋₁ + *y*ⱼ olur. O zaman `x_2M = x_0 + Σ_(j=1)^2M y_j`.

**İspat** (tümevarım). *k* = 0: *x*₀ = *x*₀ + Σⱼ₌₁⁰ *y*ⱼ (boş toplam 0). `x_k = x_0 + Σ_(j≤k) y_j` doğru olsun. Tanımdan `x_(k+1) = x_k + y_(k+1) = x_0 + Σ_(j≤k+1) y_j`. ■

Bu basit eşitliğin üç sonucu vardır:

- **Okuma ve yazma.** Alt katman akışı Norm ve giriş matrisleriyle (`W_Q, W_K, W_V` ya da *W*₁, *W*₃) okur. Çıkış matrisiyle (`W_O` ya da *W*₂) yazar. Satır vektörü yazımında `y = zW_O`; yani her yazı `W_O`'nun satır uzayındadır. Akış, alt katmanların ortak iletişim kanalıdır: sonraki bir blok, öncekinin yazdığı alt uzayı okuyabilir.
- **Gradyan yolu.** `∂x_2M/∂x_0` ifadesinde birim matris terimi vardır. Gradyan her bloğun etrafından doğrudan akar (Aşama 3, Ders 0018).
- **Logit'in ayrışımı.** RMSNorm için `Norm_f (x) = (x/ρ)⊙g`, *ρ* = RMS(*x*) bir skalerdir. Demek ki logit = (1/*ρ*)[(*x*₀⊙*g*)*W*ₒᵤₜ + Σⱼ(*y*ⱼ⊙*g*)*W*ₒᵤₜ]. Ortak 1/*ρ* çarpanı dışında her alt katmanın logit'e katkısı ayrı ayrı okunur. Ders 0033'te bu ayrışım yorumlanabilirlikte kullanılır.

Kodun 6. bölümü önermeyi sayıyla doğrular: `max |x_M − (x_0 + Σ y_j)| = 6,66×10^(−16)`.

#### 5. FFN: *d* → 4*d* → *d* ve GELU

FFN her token'a ayrı ayrı ve aynı ağırlıklarla uygulanır ("position-wise", §3.3). *X* ∈ ℝᵀˣᵈ için FFN(*X*)'in *t*. satırı yalnız *X*'in *t*. satırına bağlıdır. Makale bunu "çekirdek boyutu 1 olan iki evrişim" diye de anlatır. Token'lar arasında bilgi yalnız dikkatte taşınır.

![Formül: \mathrm{FFN}_{\text{GELU}}(x) = \mathrm{GELU}(xW_1)\,W_2,\qquad W_1 \in \mathbb{R}^{d\times 4d},\; W_2 \in \mathbb{R}^{4d\times d},\qquad \mathrm{GELU}(x) = x\,\Phi(x)](gorsel/k1-form-05.png)

Φ standart normal dağılımın birikimli dağılım fonksiyonudur (GLU makalesi denklem 3; GELU'nun ayrıntısı Aşama 3, Ders 0002). Parametre: *d*·4*d* + 4*d*·*d* = 8*d*² (sapmasız). Sapmalarla 8*d*² + 5*d*. GPT-3 her boyutta `d_ff = 4d` kullanır (GPT-3 makalesi §2.1).

#### 6. Kapılı FFN: GLU ve SwiGLU

**GLU** (Dauphin ve ark.; GLU makalesi denklem 4): iki doğrusal izdüşümün eleman bazlı çarpımı; biri sigmoid'den geçer:

![Formül: \mathrm{GLU}(x) = \sigma(xW + b)\otimes(xV + c)](gorsel/k1-form-06.png)

Sigmoid yerine başka fonksiyon da konabilir (denklem 5). Swish: Swishᵦ(*x*) = *x* *σ*(*βx*). *β* = 1 için bu SiLU'dur (PyTorch'ta `F.silu`). FFN içinde, sapmasız (denklem 6):

![Formül: \mathrm{FFN}_{\text{SwiGLU}}(x) = \big(\mathrm{Swish}_1(xW)\otimes xV\big)W_2,\qquad W, V \in \mathbb{R}^{d\times d_{ff}},\; W_2 \in \mathbb{R}^{d_{ff}\times d}](gorsel/k1-form-07.png)

Kodda *W* = `W1` (kapı kolu), *V* = `W3` (değer kolu). Gizli birim *j*: *z*ⱼ = Swish(*x*·*w*ⱼ) (*x*·*v*ⱼ). İki doğrusal formun çarpımıdır; girdide çarpımsal etkileşim kurar.

**(8/3)*d* gizli boyutunun türetmesi.** Amaç: GELU FFN ile aynı parametre sayısı.

![Türetme kartı: 6. Kapılı FFN: GLU ve SwiGLU](gorsel/k1-tur-03.png)

*Türetme kartı: Kapılı FFN: GLU ve SwiGLU (adımlar numaralı).*

**Yuvarlama.** (8/3)*d* çoğu zaman tam sayı değildir. Uygulamada donanım verimi için bir katına yukarı yuvarlanır. *d* = 4096: 8/3·4096 = 10922,67; 256'nın katına yuvarlanınca 11008. Bu, `transformers` kitaplığındaki `LlamaConfig` varsayılanıdır (kod, 3. bölüm). Yuvarlama parametreyi 8*d*²'nin biraz üstüne çıkarır.

**Sonuç ne kazandırır?** GLU makalesi Tablo 1: aynı parametre ve hesapta, 65 536 adım sonra ayrılmış kümede log-perplexity ReLU FFN'de 1,997, GELU'da 1,983, SwiGLU'da 1,944'tür. 524 288 adımda 1,677'ye karşı 1,636. Makale bu farkın nedenine kuramsal bir açıklama vermez.

![GELU FFN, SwiGLU ve uzman karışımı karşılaştırması](gorsel/k1-sek-03.png)

*Şekil 3. Üç FFN türü. Üstte klasik FFN (iki matris). Ortada SwiGLU: kapı kolu (W₁, Swish) ile değer kolu (W₃) eleman bazlı çarpılır (⊙), sonra W₂ ile akışa yazılır. Altta uzman karışımı: yönlendirici her token için en yüksek puanlı k uzmanı seçer (yeşil); çıktı, seçilen uzmanların kapı ağırlıklı toplamıdır.*

> **Sonuç: SwiGLU.** FFN(*x*) = (Swish₁(*xW*₁)⊗*xW*₃)*W*₂. GELU FFN ile aynı parametre ve FLOP için `d_ff = (8/3)d`.

#### 7. Üç aile: yalnız kod çözücü, yalnız kodlayıcı, kodlayıcı-kod çözücü

Özgün mimariyi ikiye bölünce iki aile çıkar. Üçüncüsü bütün mimaridir.

![Tablo](gorsel/k1-tab-01.png)

Örnekler: GPT-2 (raporun §2.3'ü) ve GPT-3 (makalenin §2.1'i: "GPT-2 ile aynı model ve mimari") yalnız kod çözücüdür. GLU makalesi deneylerini bir kodlayıcı-kod çözücü olan T5'te yapar (§3.1: kodlayıcı ve kod çözücüde 12'şer katman, *d* = 768). BERT tarzı çift yönlü dikkat Ders 0004'te maskeyle karşılaştırıldı. Bu dersin `Block` sınıfı yalnız kod çözücü bloğudur: çapraz dikkat yoktur.

#### 8. Giriş ve çıkış gömmesinin bağlanması

*E* ∈ ℝⱽˣᵈ gömme tablosu olsun. Giriş tarafı satır okur: `x_t^((0)) = e_(i_t)^T E` (`e_(i_t)`: token *i*ₜ'nin one-hot vektörü; Ders 0003). Çıkış başı *x̂*ₜ*W*ₒᵤₜ hesaplar, *W*ₒᵤₜ ∈ ℝᵈˣⱽ. **Ağırlık bağlama (weight tying)**: *W*ₒᵤₜ = *E*ᵀ. Logit *x̂*ₜ*E*ᵀ olur; *v*. logit, *x̂*ₜ ile *v*. gömme satırının iç çarpımıdır.

- **Tasarruf.** *V*·*d* parametre. GPT-2 small'da 50257·768 = 38 597 376; toplam 124 439 808'in yaklaşık %31'i.
- **Gradyan.** Kayıp *E*'ye iki yoldan bağlıdır. Toplam türev iki yolun toplamıdır (çok değişkenli zincir kuralı):

![Formül: \frac{\partial L}{\partial E} = \underbrace{\sum_t e_{i_t}\,\frac{\partial L}{\partial x^{(0)}_t}}_{\text{giriş: yalnız görülen satırlar}} + \underbrace{\sum_t \Big(\frac{\partial L}{\partial\,\text{logit}_t}\Big)^{\!\top}\hat x_t}_{\text{çıkış: bütün satırlar}}](gorsel/k1-form-08.png)

Çıkış yolunda `∂L/∂ logit_(t,v) = p_(t,v) − y_(t,v)`'dir (Aşama 3, Ders 0007). Softmax her *v* için `p_(t,v) > 0` verir. Bu yüzden bağlı tabloda her satır gradyan alır. Bağsız gömmede yalnız görülen satırlar güncellenirdi (Ders 0003). Kodun 4. bölümü: 1000 satırın 1000'i gradyan alır.

- **PyTorch'ta.** `self.bas.weight = self.emb.weight`. İki modül aynı `Parameter` nesnesini tutar; autograd iki yolun gradyanını aynı tensörde toplar. `model.parameters()` paylaşılan tensörü bir kez verir.
- **Herkes bağlamaz.** Özgün Transformer (§3.4) ve GPT-2 bağlar. `LlamaConfig` varsayılanı `tie_word_embeddings=False`'tur; kodun 4. bölümündeki LLaMA-7B sayımı bağsız formülle tutar. Sözlük *V* büyük, *d* küçükse tasarruf oranı büyüktür.

#### 9. Parametre sayımı: blok başına yaklaşık 12*d*²

![Türetme kartı: 9. Parametre sayımı: blok başına yaklaşık 12d²](gorsel/k1-tur-04.png)

*Türetme kartı: Parametre sayımı: blok başına yaklaşık 12d² (adımlar numaralı).*

Kaplan ve ark. (2020) aynı sayımı genel biçimde yazar (§2.1, denklem 2.1): `N ≈ 2 d n_(layer) (2d_(attn) + d_ff) = 12 n_(layer)d^2`, `d_(attn) = d_ff/4 = d` için. Denetim: 2*d*(2*d* + 4*d*) = 12*d*². Bu *N* gömmeleri ve sapma, norm gibi küçük terimleri dışarıda bırakır.

**Gerçek modellerle denetim** (kodun 4. bölümü, ağırlık indirmeden, yalnız yapılandırmadan):

- **GPT-2 small** (*M* = 12, *d* = 768, *V* = 50257, *T* = 1024; LayerNorm ve sapmalı GELU FFN). Blok başına 12*d*² + 13*d*: sapmalar 3*d* + *d* + 4*d* + *d* = 9*d*, iki LayerNorm 4*d*. Toplam: *Vd* + *Td* + *M*(12*d*² + 13*d*) + 2*d* = 124 439 808. HF `numel` ile aynı. GPT-2 raporu Tablo 2 bu modele 117M der; tam sayım 124,4M'dir.
- **LLaMA-7B** (`LlamaConfig` varsayılanı: *M* = 32, *d* = 4096, `d_ff = 11008`, *V* = 32000, bağsız). Formül: `2Vd + M(4d^2 + 3d d_ff + 2d) + d = 6 738 415 616`. HF `numel` ile aynı. 12*Md*² yaklaşımı 6,44 milyar verir; fark yuvarlanmış `d_ff` ve iki gömme tablosundan gelir.
- **GPT-3 175B** (Tablo 2.1: *M* = 96, *d* = 12288). 12*Md*² = 173,9 milyar. GPT-2 düzeniyle tam sayım 174,6 milyar; tablo 175,0B der.
- **Özgün Transformer** (temel model). Kodlayıcı katmanı: 4(*d*² + *d*) + FFN (2*d*·2048 + 2048 + *d*) + iki LayerNorm 4*d* = 3 152 384. Kod çözücü katmanı: iki dikkat, FFN, üç LayerNorm = 4 204 032. `nn.Transformer` ile aynı (son iki norm dahil 44 140 544). Paylaşılan gömme 37000·512 eklenince 63,1M; Tablo 3: 65M. Fark, makalenin sözlüğü "yaklaşık 37000" diye vermesinden ve sayım ayrıntısının yazılmamasından gelebilir; kesin nedenini kaynaktan çıkaramıyoruz.

> **Sonuç: parametre.** Blok başına 12*d*² (+ küçük terimler). Model: 12*Md*² + *Vd* (bağlı). Kaplan denklem 2.1.

#### 10. İleri geçiş FLOP sayımı: token başına 2*N* ve dikkat terimi

**Kural.** `x ∈ ℝ^(1×d_in)`, `W ∈ ℝ^(d_in×d_out)`. *y* = *xW*'nin her elemanı *d*ᵢₙ çarpma ve *d*ᵢₙ − 1 toplama ister. Toplam *d*ₒᵤₜ(2*d*ᵢₙ − 1) ≈ 2 *d*ᵢₙ*d*ₒᵤₜ. Yani bir token için bir matris çarpımı, matrisin parametre sayısının 2 katı FLOP tutar: her parametre bir çarpma ve bir toplamaya girer. (Kaplan: "2 çarpanı çarp-topla işleminden gelir", §2.1.)

![Türetme kartı: 10. İleri geçiş FLOP sayımı: token başına 2N ve dikkat terimi](gorsel/k1-tur-05.png)

*Türetme kartı: İleri geçiş FLOP sayımı: token başına 2N ve dikkat terimi (adımlar numaralı).*

Eğitimde geri geçiş ileri geçişin yaklaşık iki katıdır; toplam ≈ 6*N* FLOP / token (Kaplan §2.1). Ayrıntısı Ders 0010'da.

![GPT-2 small boyutlarında token başına FLOP terimleri, bağlam uzunluğuna göre](gorsel/k1-sek-04.png)

*Şekil 4. GPT-2 small boyutlarında (M = 12, d = 768) token başına ileri geçiş FLOP'u, log-log. Mavi: 2N, T'den bağımsız. Turuncu: yoğun dikkat 4MTd. Yeşil kesikli: Kaplan'ın 2MTd terimi. Turuncu çizgi T = 6d = 4608'de maviyi keser. GPT-2'nin kendi bağlamında (T = 1024) dikkat terimi 2N'nin 0,22 katıdır.*

> **Sonuç: FLOP.** İleri geçiş ≈ 2*N* + 4*MTd* + 2*dV* FLOP / token (yoğun). Dikkat terimi *T*/(6*d*) oranında; uzun bağlamda baskınlaşır.

#### 11. Uzman karışımı (MoE) FFN

Fikir: FFN'i *E* küçük ağa (uzman, expert) böl. Her token için bir **yönlendirici (router)** birkaç uzman seçer. Yalnız seçilen uzmanlar çalışır.

![Türetme kartı: 11. Uzman karışımı (MoE) FFN](gorsel/k1-tur-06.png)

*Türetme kartı: Uzman karışımı (MoE) FFN (adımlar numaralı).*

Örnek (kodun 7. bölümü): *d* = 64, `d_ff = 171`, *E* = 8, *k* = 2. Toplam 263 168, etkin 66 176 parametre (%25,1). Ölçülen FLOP 2·*n*·66 176'ya birebir eşit.

- **Kazanç.** Toplam parametre (kapasite) *E* ile büyür; token başına hesap *k* ile büyür.
- **Bedel.** Bellekte bütün *E* uzman tutulur. Yönlendirici türevlenemez bir seçim yapar: gradyan yalnız seçilen uzmanlara ve kapı ağırlıkları *g*ᵢ üzerinden yönlendiriciye gider.
- **Yük dengesi.** Yönlendirici hep aynı uzmanları seçebilir. Yük dengeleme kaybı ve yönlendirici çöküşü Ders 0011'dedir.

> **Sonuç: MoE.** Toplam *E* *P*ₑ, etkin *k* *P*ₑ parametre. Hesap etkin parametreyle, bellek toplam parametreyle ölçeklenir.

### Elle örnek

#### A. Tek token'lık blok (*T* = 1, *d* = 4, *h* = 1, `d_ff = 2`)

Ağırlıklar: `W_Q = W_K = W_V = I`, `W_O = 0,5 I`. RMSNorm kazançları 1, *ε* = 10⁻⁶ (etkisi altıncı basamağın altında). FFN (satır vektörü yazımı; matrislerin sütunları):

- *W*₁: sütun 1 = (0,75; 0; 0; 0), sütun 2 = (0; 0; −1,5; 0).
- *W*₃: sütun 1 = (0; 0; 1,5; 0), sütun 2 = (0; −1,5; 0; 0).
- *W*₂: satır 1 = (1; 0; 0; 0), satır 2 = (0; 1; 0; 0).

Girdi *x*₀ = (4; −4; 2; 0).

![Türetme kartı: A. Tek token'lık blok (T = 1, d = 4, h = 1, d_ff = 2)](gorsel/k1-tur-07.png)

*Türetme kartı: A. Tek token'lık blok (T = 1, d = 4, h = 1, d\_ff = 2) (adımlar numaralı).*

Kodun 1. bölümü her ara sonucu aynı değerlerle yazar; `Block` sınıfının çıktısı ile adım adım hesap arasındaki fark 0'dır.

#### B. GPT-2 small: parametre ve FLOP

*M* = 12, *d* = 768, *V* = 50257, *T* = 1024.

- 12*Md*² = 12·12·589 824 = 84 934 656. Bu, *N*'dir.
- Sapma ve LayerNorm: *M*·13*d* = 12·9984 = 119 808.
- Gömmeler: *Vd* = 38 597 376, konum tablosu *Td* = 786 432. Son LayerNorm 2*d* = 1536.
- Toplam: 84 934 656 + 119 808 + 38 597 376 + 786 432 + 1536 = 124 439 808.
- FLOP / token (yoğun, *T* = 1024): 2*N* = 169 869 312; 4*MTd* = 4·12·1024·768 = 37 748 736; 2*dV* = 77 194 752. Toplam 284 812 800.
- Oran: 37 748 736/169 869 312 = 0,222 = 1024/(6·768). Çıkış başı bu küçük modelde dikkatten bile pahalıdır: sözlük büyük, *d* küçük.

#### C. Özgün çizelgenin tepesi

*d* = 512, *w* = 4000. *dw* = 2 048 000; √(2 048 000) = 1431,08; *η*ₘₐₓ = 1/1431,08 = 6,9877×10⁻⁴. Adım 1000'de doğrusal kol: `512^(−1/2)·1000·4000^(−3/2) = 0,044194·1000·3,9528×10^(−6) = 1,7469×10^(−4)` (tepenin dörtte biri, çünkü 1000/4000 = 1/4). Adım 16000'de: `0,044194·16000^(−1/2) = 0,044194·0,0079057 = 3,4939×10^(−4)` (tepenin yarısı, çünkü √(4000/16000) = 1/2). Kodun 8. bölümü aynı sayıları verir.

### Kod: sıfırdan

Dosya: `asama-7/kod/0007_transformer_blogu.py`. Yalnız CPU, yaklaşık 15 saniye, tohum sabit. Yapı taşları: `RMSNorm`, RoPE yardımcıları (Ders 0005'tekiyle aynı yarı bölünmüş düzen), `Dikkat`, `SwiGLU`, `GeluFFN`, `Block`, `MiniGPT`; sayım için `blok_formulu`, `model_formulu`, `flop_sayaci`. Sekiz bölüm dersteki her sonucu ölçer. Her doğrulama eşiğiyle yazılır; eşik aşılırsa betik durur.

Satır satır önemli noktalar:

- `W_qkv` üç izdüşümü tek matriste tutar (*d*×3*d*); `split` onları ayırır. Parametre yine 3*d*²'dir.
- `view(B, T, h, dh).transpose(1, 2)` başlıkları ayırır (Ders 0004). RoPE başlık boyutu *d*ₕ üzerinde çalışır; `ofset` konum tablosunda kaydırma yapar.
- `F.scaled_dot_product_attention(..., is_causal=True)` nedensel maskeyi kendisi uygular; ölçek 1/√(*d*ₕ) varsayılandır.
- `F.silu(self.W1(x)) * self.W3(x)`: SwiGLU'nun kapı ve değer kolu; `W2` akışa yazar.
- `Block.forward`: `x = x + self.attn(self.norm1(x))`. `post_norm=True` özgün yerleşimi verir: `x = self.norm1(x + self.attn(x))`.
- `self.bas.weight = self.emb.weight`: ağırlık bağlama. `numel` fonksiyonu `parameters()` üzerinden sayar; paylaşılan tensör bir kez gelir.
- GPT-2 ve LLaMA modelleri `torch.device("meta")` içinde kurulur: tensörlerin yalnız şekli vardır, bellek ayrılmaz, ağırlık indirilmez.
- `FlopCounterMode` matris çarpımı ve dikkat çekirdeklerinin FLOP'unu sayar; eleman bazlı işlemleri (Swish, norm, toplama) saymaz. Formül de onları saymaz; iki sayı bu yüzden tam eşit çıkabilir.
- `MoEFFN.forward`: `topk` seçer, seçilenler üzerinde softmax alır; her uzman yalnız kendisini seçen token'ları işler (`index_add_` sonuçları yerine toplar).

```
"""Ders 0007 — Transformer bloğunun tamamı.

Çalıştırma (depo kökünden):
    asama-7\\.venv-gpu\\Scripts\\python.exe asama-7\\kod\\0007_transformer_blogu.py > asama-7\\kod\\cikti\\0007_cikti.txt
Yalnız CPU, yarım dakikadan kısa. Tohum sabit. Çıktı: kod/cikti/0007_cikti.txt ve 0007_*.png.
"""
import math
import platform
import sys
from pathlib import Path

import matplotlib
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import transformers  # noqa: E402
from transformers import GPT2Config, GPT2LMHeadModel, LlamaConfig, LlamaForCausalLM  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")        # Windows konsolunda Türkçe harfler için
torch.manual_seed(0)
torch.set_default_dtype(torch.float64)          # sayısal doğrulamalar float64 ile
CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)


def baslik(s):
    print(f"\n=== {s} ===")


def esik(ad, deger, sinir):
    """Doğrulamanın sonucunu ve eşiğini yazar; eşik aşılırsa betik durur."""
    durum = "GEÇTİ" if deger < sinir else "KALDI"
    print(f"{ad}: {deger:.2e} (eşik {sinir:.0e}) {durum}")
    assert deger < sinir, ad


def esit(ad, a, b):
    """Tam sayı eşitliği denetimi."""
    durum = "GEÇTİ" if a == b else "KALDI"
    print(f"{ad}: {a:,} = {b:,} {durum}")
    assert a == b, ad


# ================================================================ yapı taşları
class RMSNorm(nn.Module):
    """RMSNorm (Zhang, Sennrich 2019, denk. 4): x / RMS(x) * g. Aşama 3, Ders 0017."""
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.g = nn.Parameter(torch.ones(d))     # kazanç (gain), başlangıç 1

    def forward(self, x):
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x / rms * self.g


def rope_onbellek(T, dh, b=10000.0):
    """Yarı bölünmüş düzen (GPT-NeoX/LLaMA) için cos, sin tablosu (T, dh). Ders 0005'teki ile aynı."""
    theta = b ** (-torch.arange(0, dh, 2) / dh)                   # theta_i = b^(-2i/dh)
    aci = torch.arange(T)[:, None] * theta[None, :]               # (T, dh/2): m * theta_i
    aci = torch.cat([aci, aci], dim=-1)                           # (T, dh)
    return aci.cos(), aci.sin()


def dondur_yari(x):
    """(a, b) -> (-b, a); a ilk yarı, b ikinci yarı."""
    a, b_ = x.chunk(2, dim=-1)
    return torch.cat([-b_, a], dim=-1)


def rope(x, cos, sin):
    """x: (B, h, T, dh); cos, sin: (T, dh). Eleman bazlı dönme."""
    return x * cos + dondur_yari(x) * sin


class Dikkat(nn.Module):
    """RoPE'li nedensel çok başlı öz-dikkat. Sapma yok: 4 d^2 parametre."""
    def __init__(self, d, h, T_max=4096, b=10000.0):
        super().__init__()
        assert d % h == 0 and (d // h) % 2 == 0
        self.d, self.h, self.dh = d, h, d // h
        self.W_qkv = nn.Linear(d, 3 * d, bias=False)   # W_Q, W_K, W_V yan yana
        self.W_o = nn.Linear(d, d, bias=False)         # çıkış izdüşümü: akışa yazar
        cos, sin = rope_onbellek(T_max, self.dh, b)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def forward(self, x, ofset=0):
        B, T, d = x.shape
        q, k, v = self.W_qkv(x).split(d, dim=-1)                  # her biri (B, T, d)
        q, k, v = (t.view(B, T, self.h, self.dh).transpose(1, 2) for t in (q, k, v))  # (B, h, T, dh)
        cos, sin = self.cos[ofset:ofset + T], self.sin[ofset:ofset + T]
        q, k = rope(q, cos, sin), rope(k, cos, sin)               # RoPE yalnız Q ve K'ya
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True)   # (B, h, T, dh)
        o = o.transpose(1, 2).reshape(B, T, d)                    # başlıkları birleştir
        return self.W_o(o)


def swiglu_gizli(d, kat=1):
    """SwiGLU gizli boyutu: 8d/3, kat'ın katına yukarı yuvarlanır."""
    return kat * math.ceil(8 * d / 3 / kat)


class SwiGLU(nn.Module):
    """FFN_SwiGLU(x) = (Swish(x W1) * x W3) W2 (Shazeer 2020, denk. 6). 3 d h_ff parametre."""
    def __init__(self, d, h_ff):
        super().__init__()
        self.W1 = nn.Linear(d, h_ff, bias=False)   # kapı kolu (Swish'ten geçer)
        self.W3 = nn.Linear(d, h_ff, bias=False)   # değer kolu (doğrusal)
        self.W2 = nn.Linear(h_ff, d, bias=False)   # aşağı izdüşüm: akışa yazar

    def forward(self, x):
        return self.W2(F.silu(self.W1(x)) * self.W3(x))   # silu(z) = z * sigmoid(z) = Swish_1


class GeluFFN(nn.Module):
    """Klasik FFN: d -> 4d -> d, GELU. Sapmasız: 8 d^2 parametre."""
    def __init__(self, d, h_ff=None):
        super().__init__()
        h_ff = h_ff or 4 * d
        self.W1 = nn.Linear(d, h_ff, bias=False)
        self.W2 = nn.Linear(h_ff, d, bias=False)

    def forward(self, x):
        return self.W2(F.gelu(self.W1(x)))


class Block(nn.Module):
    """Pre-norm Transformer bloğu: x + Attn(Norm(x)), sonra x + FFN(Norm(x))."""
    def __init__(self, d, h, h_ff=None, post_norm=False):
        super().__init__()
        self.post_norm = post_norm
        self.norm1, self.norm2 = RMSNorm(d), RMSNorm(d)
        self.attn = Dikkat(d, h)
        self.ffn = SwiGLU(d, h_ff or swiglu_gizli(d))

    def forward(self, x, ofset=0):
        if self.post_norm:                                  # özgün yerleşim (2017): Norm(x + F(x))
            x = self.norm1(x + self.attn(x, ofset))
            return self.norm2(x + self.ffn(x))
        x = x + self.attn(self.norm1(x), ofset)            # akıştan oku (norm), akışa yaz (+)
        x = x + self.ffn(self.norm2(x))
        return x


class MiniGPT(nn.Module):
    """Gömme + M blok + son norm + çıkış başı. bagla=True: çıkış başı gömme tablosunu paylaşır."""
    def __init__(self, V, d, h, M, h_ff=None, bagla=True, post_norm=False):
        super().__init__()
        self.emb = nn.Embedding(V, d)
        self.bloklar = nn.ModuleList(Block(d, h, h_ff, post_norm) for _ in range(M))
        self.son_norm = RMSNorm(d)
        self.bas = nn.Linear(d, V, bias=False)
        if bagla:
            self.bas.weight = self.emb.weight          # ağırlık bağlama: aynı Parameter nesnesi

    def forward(self, idx, akis_kaydi=None):
        x = self.emb(idx)
        if akis_kaydi is not None:
            akis_kaydi.append(x)
        for blok in self.bloklar:
            x = blok(x)
            if akis_kaydi is not None:
                akis_kaydi.append(x)
        return self.bas(self.son_norm(x))


def numel(m):
    return sum(p.numel() for p in m.parameters())   # parameters() paylaşılan tensörü bir kez sayar


def blok_formulu(d, h_ff):
    """Pre-norm SwiGLU bloğu: 4d^2 (dikkat) + 3 d h_ff (FFN) + 2d (iki RMSNorm kazancı)."""
    return 4 * d * d + 3 * d * h_ff + 2 * d


def model_formulu(V, d, M, h_ff, bagla=True):
    return V * d * (1 if bagla else 2) + M * blok_formulu(d, h_ff) + d


def flop_sayaci(V, d, M, h_ff, T, B=1):
    """İleri geçiş matris çarpımı FLOP'u (çarpma + toplama = 2). Yoğun (maskeli kısmı da hesaplayan) dikkat."""
    N = M * (4 * d * d + 3 * d * h_ff)          # gömmesiz matris parametresi (normlar hariç)
    token_basi = {
        "parametre (2N)": 2 * N,
        "dikkat QK^T ve AV (4MTd)": 4 * M * T * d,
        "çıkış başı (2dV)": 2 * d * V,
    }
    return token_basi, B * T * sum(token_basi.values())


print(f"Python {platform.python_version()}, torch {torch.__version__}, transformers {transformers.__version__}")

# ================================================================ 1
baslik("1. Elle örnek: T=1, d=4, h=1, h_ff=2, pre-norm blok")
blk = Block(4, 1, h_ff=2)
with torch.no_grad():
    blk.attn.W_qkv.weight.copy_(torch.cat([torch.eye(4), torch.eye(4), torch.eye(4)]))  # W_Q = W_K = W_V = I
    blk.attn.W_o.weight.copy_(0.5 * torch.eye(4))                                       # W_O = 0.5 I
    # nn.Linear y = x W^T hesaplar; weight satırları, x W yazımındaki W'nun sütunlarıdır.
    blk.ffn.W1.weight.copy_(torch.tensor([[0.75, 0, 0, 0], [0, 0, -1.5, 0]]))
    blk.ffn.W3.weight.copy_(torch.tensor([[0, 0, 1.5, 0], [0, -1.5, 0, 0]]))
    blk.ffn.W2.weight.copy_(torch.tensor([[1.0, 0], [0, 1.0], [0, 0], [0, 0]]))
x0 = torch.tensor([[[4.0, -4.0, 2.0, 0.0]]])
torch.set_printoptions(precision=6, sci_mode=False)
with torch.no_grad():
    n1 = blk.norm1(x0)
    yaz1 = blk.attn(n1)
    x1 = x0 + yaz1
    n2 = blk.norm2(x1)
    a, u = blk.ffn.W1(n2), blk.ffn.W3(n2)
    hgiz = F.silu(a) * u
    yaz2 = blk.ffn.W2(hgiz)
    x2 = x1 + yaz2
    y = blk(x0)
print("x0          :", x0[0, 0])
print("RMS(x0)     :", round(x0.pow(2).mean().sqrt().item(), 6))
print("n1 = Norm(x0):", n1[0, 0])
print("dikkat yazar:", yaz1[0, 0], "(T=1: softmax tek skora 1 verir)")
print("x1 = x0 + yaz:", x1[0, 0])
print("RMS(x1)     :", round(x1.pow(2).mean().sqrt().item(), 6))
print("n2 = Norm(x1):", n2[0, 0])
print("kapı a = n2 W1:", a[0, 0], " değer u = n2 W3:", u[0, 0])
print("Swish(a)    :", F.silu(a)[0, 0])
print("z = Swish(a)*u:", hgiz[0, 0])
print("FFN yazar   :", yaz2[0, 0])
print("x2 = x1 + yaz:", x2[0, 0])
esik("Block(x0) ile adım adım hesabın farkı", (y - x2).abs().max().item(), 1e-12)
esit("Elle örnek bloğunun parametresi", numel(blk), 4 * 16 + 3 * 4 * 2 + 2 * 4)

# ================================================================ 2
baslik("2. Block: RMSNorm, nedensellik ve RoPE denetimleri")
d, h, T = 64, 4, 16
blk = Block(d, h)
x = torch.randn(2, T, d)
ref = nn.RMSNorm(d, eps=1e-6)
esik("RMSNorm ile nn.RMSNorm farkı", (blk.norm1(x) - ref(x)).abs().max().item(), 1e-12)
with torch.no_grad():
    y = blk(x)
    x2_ = x.clone()
    x2_[:, 10:] = torch.randn(2, T - 10, d)            # 10. konumdan sonrasını değiştir
    y2 = blk(x2_)
print("girdi/çıktı şekli:", tuple(x.shape), "->", tuple(y.shape))
esik("Sızıntı: gelecek değişince konum 0..9 çıktılarının farkı", (y[:, :10] - y2[:, :10]).abs().max().item(), 1e-12)
print("konum 10..15 farkı (değişmeli):", f"{(y[:, 10:] - y2[:, 10:]).abs().max().item():.3f}")
with torch.no_grad():
    y_ofset = blk(x, ofset=37)                         # aynı diziyi 37..52 konumlarına yerleştir
esik("RoPE: dizi 37 konum kaydırılınca çıktı farkı", (y - y_ofset).abs().max().item(), 1e-12)
# SwiGLU'yu formülle tek tek karşılaştır: (Swish(xW1) * xW3) W2, Swish(z) = z * sigmoid(z)
W1, W3, W2 = blk.ffn.W1.weight.T, blk.ffn.W3.weight.T, blk.ffn.W2.weight.T
elle = ((x @ W1) * torch.sigmoid(x @ W1) * (x @ W3)) @ W2
esik("SwiGLU sınıfı ile formül farkı", (blk.ffn(x) - elle).abs().max().item(), 1e-12)

# ================================================================ 3
baslik("3. Parametre sayısı: formül ve numel")
print(f"{'d':>5} {'h_ff':>6} {'formül':>12} {'numel':>12} {'12d^2':>12} {'oran':>7}")
for d_, h_ in [(48, 3), (384, 6), (768, 12), (1024, 16)]:
    hff = swiglu_gizli(d_)
    b_ = Block(d_, h_)
    f_ = blok_formulu(d_, hff)
    assert f_ == numel(b_)
    print(f"{d_:>5} {hff:>6} {f_:>12,} {numel(b_):>12,} {12 * d_ * d_:>12,} {f_ / (12 * d_ * d_):>7.4f}")
print("Hepsinde formül = numel: GEÇTİ")
g = GeluFFN(384)
s = SwiGLU(384, swiglu_gizli(384))
print(f"d=384: GELU FFN (d->4d->d) {numel(g):,} = 8d^2 = {8 * 384 * 384:,};  SwiGLU (h_ff=8d/3=1024) {numel(s):,}")
esit("GELU FFN ve SwiGLU parametresi", numel(g), numel(s))
print("d=4096, 256'nın katına yuvarlanmış SwiGLU gizli boyutu:", swiglu_gizli(4096, 256),
      "| LlamaConfig varsayılanı:", LlamaConfig().intermediate_size)

# ================================================================ 4
baslik("4. Ağırlık bağlama ve tam model sayımı")
V, d, h, M = 1000, 384, 6, 4
hff = swiglu_gizli(d)
m_bagli = MiniGPT(V, d, h, M, bagla=True)
m_ayri = MiniGPT(V, d, h, M, bagla=False)
esit("Bağlı model: formül ve numel", model_formulu(V, d, M, hff, True), numel(m_bagli))
esit("Ayrı model : formül ve numel", model_formulu(V, d, M, hff, False), numel(m_ayri))
print(f"Tasarruf = {numel(m_ayri) - numel(m_bagli):,} = V*d = {V * d:,}")
print("Bağlı modelde bas.weight ile emb.weight aynı nesne mi:", m_bagli.bas.weight is m_bagli.emb.weight)
idx = torch.randint(0, V, (2, 8))
m_bagli(idx).logsumexp(-1).mean().backward()
g_emb = m_bagli.emb.weight.grad
satir_var = (g_emb.abs().sum(1) > 0).sum().item()
print(f"Bağlı tablonun gradyanı sıfır olmayan satır: {satir_var} / {V} (çıkış başı her satıra gradyan verir)")

# GPT-2 small (HF yapılandırması, ağırlık indirilmez; meta aygıtında kurulur)
with torch.device("meta"):
    gpt2 = GPT2LMHeadModel(GPT2Config())
c = GPT2Config()
Vg, dg, Mg, Tg = c.vocab_size, c.n_embd, c.n_layer, c.n_positions
gpt2_formul = Vg * dg + Tg * dg + Mg * (12 * dg * dg + 13 * dg) + 2 * dg
esit("GPT-2 small: formül ve HF numel", gpt2_formul, numel(gpt2))
print("GPT-2 bas ve gömme bağlı mı:", gpt2.lm_head.weight is gpt2.transformer.wte.weight,
      f"| bağlanmasaydı +{Vg * dg:,} parametre")
print(f"GPT-2 small blokları: 12*M*d^2 = {12 * Mg * dg * dg:,}; gömmeler V*d + T*d = {Vg * dg + Tg * dg:,}")

# GPT-3 175B (GPT-3 makalesi Tablo 2.1: M=96, d=12288, T=2048; GPT-2 mimarisi ve sözlüğü)
M3, d3, T3 = 96, 12288, 2048
gpt3 = Vg * d3 + T3 * d3 + M3 * (12 * d3 * d3 + 13 * d3) + 2 * d3
print(f"GPT-3: 12*M*d^2 = {12 * M3 * d3 * d3:,}; GPT-2 düzeniyle tam sayım = {gpt3:,} (Tablo 2.1: 175.0B)")

# LLaMA-7B yapılandırması (varsayılan LlamaConfig), meta aygıtında
lc = LlamaConfig()
with torch.device("meta"):
    llama = LlamaForCausalLM(lc)
llama_formul = model_formulu(lc.vocab_size, lc.hidden_size, lc.num_hidden_layers, lc.intermediate_size, bagla=False)
esit("LLaMA-7B: formül ve HF numel", llama_formul, numel(llama))
print(f"LLaMA-7B 12*M*d^2 yaklaşımı: {12 * lc.num_hidden_layers * lc.hidden_size ** 2:,}")

# Özgün Transformer (2017, temel model): nn.Transformer + paylaşılan gömme
tr = nn.Transformer(d_model=512, nhead=8, num_encoder_layers=6, num_decoder_layers=6, dim_feedforward=2048)
d0 = 512
kod_kat = 4 * (d0 * d0 + d0) + (2 * d0 * 2048 + 2048 + d0) + 2 * 2 * d0      # MHA + FFN + 2 LayerNorm
coz_kat = 2 * 4 * (d0 * d0 + d0) + (2 * d0 * 2048 + 2048 + d0) + 3 * 2 * d0  # 2 MHA + FFN + 3 LayerNorm
tr_formul = 6 * kod_kat + 6 * coz_kat + 2 * 2 * d0                            # + nn.Transformer'ın son iki normu
esit("nn.Transformer: formül ve numel", tr_formul, numel(tr))
print(f"kodlayıcı katmanı {kod_kat:,}, kod çözücü katmanı {coz_kat:,}")
print(f"+ paylaşılan gömme 37000*512 = {37000 * 512:,} -> toplam {tr_formul + 37000 * 512:,} (makale Tablo 3: 65 milyon)")

# ================================================================ 5
baslik("5. FLOP sayacı: formül ve FlopCounterMode")
torch.set_default_dtype(torch.float32)
V, d, h, M = 1000, 256, 4, 4
hff = swiglu_gizli(d)
model = MiniGPT(V, d, h, M).eval()
N = M * (4 * d * d + 3 * d * hff)
print(f"Model: V={V}, d={d}, h={h}, M={M}, h_ff={hff}, N (gömmesiz matris) = {N:,}")
for T in [64, 256, 1024]:
    B = 2
    idx = torch.randint(0, V, (B, T))
    with FlopCounterMode(display=False) as fc, torch.no_grad():
        model(idx)
    olcum = fc.get_total_flops()
    parca, formul = flop_sayaci(V, d, M, hff, T, B)
    tb = formul // (B * T)
    print(f"T={T:5d}: formül {formul:>14,}  ölçüm {olcum:>14,}  token başı {tb:>10,}"
          f"  = 2N {parca['parametre (2N)']:,} + 4MTd {parca['dikkat QK^T ve AV (4MTd)']:,}"
          f" + 2dV {parca['çıkış başı (2dV)']:,}")
    esit(f"  T={T} formül ve ölçüm", formul, olcum)
print(f"Dikkat teriminin 2N'ye oranı = 4MTd / 2N; T=1024'te {4 * M * 1024 * d / (2 * N):.3f}")

# GPT-2 small ölçeğinde token başı FLOP (formül): grafik için
dg, Mg, Vg = 768, 12, 50257
Ng = 12 * Mg * dg * dg
Ts = [2 ** k for k in range(7, 18)]
print(f"GPT-2 small, N = 12Md^2 = {Ng:,}: 2N = {2 * Ng:,} FLOP/token; çıkış başı 2dV = {2 * dg * Vg:,}")
for T in [1024, 8192, 32768]:
    print(f"  T={T:6d}: 4MTd = {4 * Mg * T * dg:>13,}  (2N'nin {4 * Mg * T * dg / (2 * Ng):.2f} katı); "
          f"Kaplan 2MTd = {2 * Mg * T * dg:>13,}")
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.loglog(Ts, [2 * Ng] * len(Ts), label="2N (parametre terimi)")
ax.loglog(Ts, [4 * Mg * T * dg for T in Ts], label="4MTd (yoğun dikkat)")
ax.loglog(Ts, [2 * Mg * T * dg for T in Ts], "--", label="2MTd (Kaplan denk. 2.2)")
ax.axvline(6 * dg, color="gray", lw=0.8)
ax.text(6 * dg * 1.08, 3e7, "T = 6d", color="gray")
ax.set_xlabel("bağlam uzunluğu T")
ax.set_ylabel("ileri geçiş FLOP / token")
ax.set_title("GPT-2 small boyutları (M=12, d=768): FLOP/token terimleri")
ax.legend()
ax.grid(alpha=0.3, which="both")
fig.tight_layout()
fig.savefig(CIKTI / "0007_flop_terimleri.png", dpi=130)
plt.close(fig)

# ================================================================ 6
baslik("6. Artık akış: çıktı = gömme + blokların yazdıklarının toplamı")
torch.set_default_dtype(torch.float64)
torch.manual_seed(1)
V, d, h, M = 1000, 128, 4, 12
for post in (False, True):
    m = MiniGPT(V, d, h, M, post_norm=post).eval()
    kayit = []
    with torch.no_grad():
        m(torch.randint(0, V, (1, 32)), akis_kaydi=kayit)
    rms = [k.pow(2).mean().sqrt().item() for k in kayit]
    ad = "post-norm" if post else "pre-norm "
    print(f"{ad}: akış RMS (gömme, blok 3, 6, 9, 12): " + ", ".join(f"{rms[i]:.3f}" for i in [0, 3, 6, 9, 12]))
    if not post:
        yazilar = [kayit[i + 1] - kayit[i] for i in range(M)]      # her bloğun akışa yazdığı
        toplam = kayit[0] + sum(yazilar)
        esik("pre-norm: x_M - (x_0 + toplam yazı)", (kayit[-1] - toplam).abs().max().item(), 1e-12)
        print("son norm sonrası RMS:", round(m.son_norm(kayit[-1]).pow(2).mean().sqrt().item(), 6))

# ================================================================ 7
baslik("7. Uzman karışımı (MoE) FFN: top-k yönlendirme")
torch.manual_seed(2)


class MoEFFN(nn.Module):
    """E uzman (her biri SwiGLU), doğrusal yönlendirici, token başına top-k uzman."""
    def __init__(self, d, h_ff, E=8, k=2):
        super().__init__()
        self.k = k
        self.yonlendirici = nn.Linear(d, E, bias=False)
        self.uzmanlar = nn.ModuleList(SwiGLU(d, h_ff) for _ in range(E))

    def forward(self, x):
        sekil = x.shape
        x = x.reshape(-1, sekil[-1])                         # (n, d): token'lar düzleşir
        logit = self.yonlendirici(x)                          # (n, E)
        ust_deger, ust_indis = logit.topk(self.k, dim=-1)     # (n, k)
        kapi = torch.softmax(ust_deger, dim=-1)               # seçilen k uzman üzerinde yeniden normalleştir
        y = torch.zeros_like(x)
        for e, uzman in enumerate(self.uzmanlar):
            satir, sira = (ust_indis == e).nonzero(as_tuple=True)   # e'yi seçen token'lar
            if satir.numel():
                y.index_add_(0, satir, kapi[satir, sira, None] * uzman(x[satir]))
        return y.reshape(sekil), ust_indis


d, E, k = 64, 8, 2
hff = swiglu_gizli(d)
moe = MoEFFN(d, hff, E, k)
x = torch.randn(4, 16, d)
with torch.no_grad():
    y, secim = moe(x)
    # tek tek token döngüsüyle aynı hesap
    xd = x.reshape(-1, d)
    y_dongu = torch.zeros_like(xd)
    for i in range(xd.shape[0]):
        lg = moe.yonlendirici(xd[i])
        v, ix = lg.topk(k)
        gk = torch.softmax(v, dim=0)
        y_dongu[i] = sum(gk[j] * moe.uzmanlar[ix[j]](xd[i]) for j in range(k))
esik("MoE: toplu hesap ile token döngüsü farkı", (y.reshape(-1, d) - y_dongu).abs().max().item(), 1e-12)
uzman_p = 3 * d * hff
toplam_p, etkin_p = numel(moe), k * uzman_p + d * E
esit("MoE toplam parametre: E*3*d*h_ff + d*E", E * uzman_p + d * E, toplam_p)
print(f"etkin parametre/token = k*3*d*h_ff + d*E = {etkin_p:,}  (toplamın {etkin_p / toplam_p:.3f}'i)")
print("uzman başına seçilen token sayısı:", torch.bincount(secim.flatten(), minlength=E).tolist(),
      f"(toplam {secim.numel()} = n*k)")
with FlopCounterMode(display=False) as fc, torch.no_grad():
    moe(x)
n_tok = x.shape[0] * x.shape[1]
esit("MoE FLOP: ölçüm ve 2 * n * (k*3*d*h_ff + d*E)", fc.get_total_flops(), 2 * n_tok * etkin_p)

# ================================================================ 8
baslik("8. Özgün öğrenme oranı çizelgesi (Vaswani ve ark. denk. 3)")
d_model, w = 512, 4000


def lrate(s):
    return d_model ** -0.5 * min(s ** -0.5, s * w ** -1.5)


for s in [1, 1000, 4000, 16000, 100000]:
    print(f"adım {s:6d}: lrate = {lrate(s):.6e}")
print(f"tepe (s = w) kuramı (d*w)^-0.5 = {(d_model * w) ** -0.5:.6e}")
esik("s = w'de iki kolun farkı", abs(w ** -0.5 - w * w ** -1.5), 1e-15)
fig, ax = plt.subplots(figsize=(8, 3.8))
adimlar = list(range(1, 100001, 50))
for dm, ww in [(512, 4000), (512, 8000), (1024, 4000)]:
    ax.plot(adimlar, [dm ** -0.5 * min(s ** -0.5, s * ww ** -1.5) for s in adimlar],
            label=f"d={dm}, warmup={ww}")
ax.set_xlabel("adım")
ax.set_ylabel("öğrenme oranı")
ax.set_title("lrate = d^-0.5 · min(s^-0.5, s · w^-1.5)")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(CIKTI / "0007_ogrenme_orani.png", dpi=130)
plt.close(fig)
print("Grafikler: 0007_flop_terimleri.png, 0007_ogrenme_orani.png")
```

Gerçek çıktı (bu makinede, son çalıştırma):

```
Python 3.12.10, torch 2.15.0+cu132, transformers 5.23.0

=== 1. Elle örnek: T=1, d=4, h=1, h_ff=2, pre-norm blok ===
x0          : tensor([ 4., -4.,  2.,  0.])
RMS(x0)     : 3.0
n1 = Norm(x0): tensor([ 1.333333, -1.333333,  0.666667,  0.000000])
dikkat yazar: tensor([ 0.666667, -0.666667,  0.333333,  0.000000]) (T=1: softmax tek skora 1 verir)
x1 = x0 + yaz: tensor([ 4.666667, -4.666667,  2.333333,  0.000000])
RMS(x1)     : 3.5
n2 = Norm(x1): tensor([ 1.333333, -1.333333,  0.666667,  0.000000])
kapı a = n2 W1: tensor([ 1.000000, -1.000000])  değer u = n2 W3: tensor([1.000000, 2.000000])
Swish(a)    : tensor([ 0.731059, -0.268941])
z = Swish(a)*u: tensor([ 0.731059, -0.537883])
FFN yazar   : tensor([ 0.731059, -0.537883,  0.000000,  0.000000])
x2 = x1 + yaz: tensor([ 5.397725, -5.204549,  2.333333,  0.000000])
Block(x0) ile adım adım hesabın farkı: 0.00e+00 (eşik 1e-12) GEÇTİ
Elle örnek bloğunun parametresi: 96 = 96 GEÇTİ

=== 2. Block: RMSNorm, nedensellik ve RoPE denetimleri ===
RMSNorm ile nn.RMSNorm farkı: 4.44e-16 (eşik 1e-12) GEÇTİ
girdi/çıktı şekli: (2, 16, 64) -> (2, 16, 64)
Sızıntı: gelecek değişince konum 0..9 çıktılarının farkı: 0.00e+00 (eşik 1e-12) GEÇTİ
konum 10..15 farkı (değişmeli): 4.023
RoPE: dizi 37 konum kaydırılınca çıktı farkı: 4.44e-16 (eşik 1e-12) GEÇTİ
SwiGLU sınıfı ile formül farkı: 1.11e-16 (eşik 1e-12) GEÇTİ

=== 3. Parametre sayısı: formül ve numel ===
    d   h_ff       formül        numel        12d^2    oran
   48    128       27,744       27,744       27,648  1.0035
  384   1024    1,770,240    1,770,240    1,769,472  1.0004
  768   2048    7,079,424    7,079,424    7,077,888  1.0002
 1024   2731   12,585,984   12,585,984   12,582,912  1.0002
Hepsinde formül = numel: GEÇTİ
d=384: GELU FFN (d->4d->d) 1,179,648 = 8d^2 = 1,179,648;  SwiGLU (h_ff=8d/3=1024) 1,179,648
GELU FFN ve SwiGLU parametresi: 1,179,648 = 1,179,648 GEÇTİ
d=4096, 256'nın katına yuvarlanmış SwiGLU gizli boyutu: 11008 | LlamaConfig varsayılanı: 11008

=== 4. Ağırlık bağlama ve tam model sayımı ===
Bağlı model: formül ve numel: 7,465,344 = 7,465,344 GEÇTİ
Ayrı model : formül ve numel: 7,849,344 = 7,849,344 GEÇTİ
Tasarruf = 384,000 = V*d = 384,000
Bağlı modelde bas.weight ile emb.weight aynı nesne mi: True
Bağlı tablonun gradyanı sıfır olmayan satır: 1000 / 1000 (çıkış başı her satıra gradyan verir)
GPT-2 small: formül ve HF numel: 124,439,808 = 124,439,808 GEÇTİ
GPT-2 bas ve gömme bağlı mı: True | bağlanmasaydı +38,597,376 parametre
GPT-2 small blokları: 12*M*d^2 = 84,934,656; gömmeler V*d + T*d = 39,383,808
GPT-3: 12*M*d^2 = 173,946,175,488; GPT-2 düzeniyle tam sayım = 174,604,259,328 (Tablo 2.1: 175.0B)
LLaMA-7B: formül ve HF numel: 6,738,415,616 = 6,738,415,616 GEÇTİ
LLaMA-7B 12*M*d^2 yaklaşımı: 6,442,450,944
nn.Transformer: formül ve numel: 44,140,544 = 44,140,544 GEÇTİ
kodlayıcı katmanı 3,152,384, kod çözücü katmanı 4,204,032
+ paylaşılan gömme 37000*512 = 18,944,000 -> toplam 63,084,544 (makale Tablo 3: 65 milyon)

=== 5. FLOP sayacı: formül ve FlopCounterMode ===
Model: V=1000, d=256, h=4, M=4, h_ff=683, N (gömmesiz matris) = 3,146,752
T=   64: formül    904,658,944  ölçüm    904,658,944  token başı  7,067,648  = 2N 6,293,504 + 4MTd 262,144 + 2dV 512,000
  T=64 formül ve ölçüm: 904,658,944 = 904,658,944 GEÇTİ
T=  256: formül  4,021,288,960  ölçüm  4,021,288,960  token başı  7,854,080  = 2N 6,293,504 + 4MTd 1,048,576 + 2dV 512,000
  T=256 formül ve ölçüm: 4,021,288,960 = 4,021,288,960 GEÇTİ
T= 1024: formül 22,527,606,784  ölçüm 22,527,606,784  token başı 10,999,808  = 2N 6,293,504 + 4MTd 4,194,304 + 2dV 512,000
  T=1024 formül ve ölçüm: 22,527,606,784 = 22,527,606,784 GEÇTİ
Dikkat teriminin 2N'ye oranı = 4MTd / 2N; T=1024'te 0.666
GPT-2 small, N = 12Md^2 = 84,934,656: 2N = 169,869,312 FLOP/token; çıkış başı 2dV = 77,194,752
  T=  1024: 4MTd =    37,748,736  (2N'nin 0.22 katı); Kaplan 2MTd =    18,874,368
  T=  8192: 4MTd =   301,989,888  (2N'nin 1.78 katı); Kaplan 2MTd =   150,994,944
  T= 32768: 4MTd = 1,207,959,552  (2N'nin 7.11 katı); Kaplan 2MTd =   603,979,776

=== 6. Artık akış: çıktı = gömme + blokların yazdıklarının toplamı ===
pre-norm : akış RMS (gömme, blok 3, 6, 9, 12): 1.002, 1.035, 1.074, 1.124, 1.168
pre-norm: x_M - (x_0 + toplam yazı): 6.66e-16 (eşik 1e-12) GEÇTİ
son norm sonrası RMS: 1.0
post-norm: akış RMS (gömme, blok 3, 6, 9, 12): 0.999, 1.000, 1.000, 1.000, 1.000

=== 7. Uzman karışımı (MoE) FFN: top-k yönlendirme ===
MoE: toplu hesap ile token döngüsü farkı: 2.78e-16 (eşik 1e-12) GEÇTİ
MoE toplam parametre: E*3*d*h_ff + d*E: 263,168 = 263,168 GEÇTİ
etkin parametre/token = k*3*d*h_ff + d*E = 66,176  (toplamın 0.251'i)
uzman başına seçilen token sayısı: [17, 19, 10, 17, 18, 14, 19, 14] (toplam 128 = n*k)
MoE FLOP: ölçüm ve 2 * n * (k*3*d*h_ff + d*E): 8,470,528 = 8,470,528 GEÇTİ

=== 8. Özgün öğrenme oranı çizelgesi (Vaswani ve ark. denk. 3) ===
adım      1: lrate = 1.746928e-07
adım   1000: lrate = 1.746928e-04
adım   4000: lrate = 6.987712e-04
adım  16000: lrate = 3.493856e-04
adım 100000: lrate = 1.397542e-04
tepe (s = w) kuramı (d*w)^-0.5 = 6.987712e-04
s = w'de iki kolun farkı: 3.47e-18 (eşik 1e-15) GEÇTİ
Grafikler: 0007_flop_terimleri.png, 0007_ogrenme_orani.png
```

- **1. bölüm:** elle örneğin her ara değeri; `Block` ile fark 0, parametre 96.
- **2. bölüm:** RMSNorm, `nn.RMSNorm` ile 4×10⁻¹⁶ farkla aynı. Gelecek token'lar değişince geçmiş çıktılar hiç değişmez (fark 0); değişen konumlarda fark 4,0. Bütün dizi 37 konum kaydırılınca blok çıktısı 4×10⁻¹⁶ farkla aynı: RoPE'nin göreli konum özelliği blok düzeyinde korunur.
- **3. bölüm:** dört boyutta formül = `numel`; 12*d*²'ye oran 1,0002-1,0035. GELU FFN ve SwiGLU (`d_ff = 1024 = 8/3·384`) aynı 1 179 648 parametre. 256'ya yuvarlanmış gizli boyut `LlamaConfig` ile aynı: 11008.
- **4. bölüm:** bağlama tasarrufu tam *Vd*. GPT-2 small, LLaMA-7B ve `nn.Transformer` sayımları formülle birebir. GPT-3 için 174,6 milyar.
- **5. bölüm:** üç bağlam uzunluğunda formül ve `FlopCounterMode` ölçümü birebir eşit. *T* = 1024'te dikkat terimi 2*N*'nin 0,666 katı; bu küçük modelde *T*/(6*d*) = 1024/1536.
- **6. bölüm:** artık akış ayrışımı 7×10⁻¹⁶ farkla tutar. Pre-norm akış derinlikle büyür (1,002 → 1,168); post-norm 1,000'da kalır.
- **7. bölüm:** MoE toplu hesabı token döngüsüyle aynı; toplam ve etkin parametre formülleri ve FLOP ölçümü tutar. 128 seçimin uzmanlara dağılımı 10 ile 19 arasında.
- **8. bölüm:** çizelgenin değerleri elle örnek C ile aynı; tepe 6,987712×10⁻⁴.

![Özgün Transformer öğrenme oranı çizelgesi, üç ayar](gorsel/k1-sek-05.png)

*Şekil 5. Özgün çizelge (denklem 3). Mavi: makalenin ayarı (d = 512, w = 4000), tepe 6,99·10⁻⁴. Turuncu: warmup iki katı; tepe √2 kat düşer, azalan kol maviyle aynıdır (w'den bağımsız). Yeşil: d iki katı; bütün eğri √2 kat aşağıdadır.*

### Sık yapılan hatalar

**Hata 1: SwiGLU'da gizli boyutu 4d bırakmak.** Belirti: FFN beklenenden %50 büyük çıkar (blok 12*d*² yerine 16*d*²); FFN 3·*d*·4*d* = 12*d*² olur. Neden: üçüncü matris unutulur. Düzeltme: `d_ff = (8/3)d`, donanım için bir katına yuvarla. Parametre sayısını formülle ve `numel` ile karşılaştır.

**Hata 2: Ağırlığı paylaşmak yerine kopyalamak.** Belirti: bağladığını sanırsın ama parametre sayısı *Vd* fazladır; iki tablo eğitimde ayrışır. Neden: `self.bas.weight.data = self.emb.weight.data.clone()` ya da ilklendirmeden sonra `bas`'ı yeniden kurmak. Düzeltme: `self.bas.weight = self.emb.weight`; denetim: `model.bas.weight is model.emb.weight` `True` vermeli. Parametreyi `state_dict()` üzerinden sayarsan paylaşılan tensör iki kez görünür; `parameters()` kullan.

**Hata 3: Pre-norm modelde son normu unutmak.** Belirti: logit'lerin ölçeği derinlikle ve eğitimle kayar; kayıp kararsızlaşır. Neden: pre-norm akış hiç normalleştirilmez (Bölüm 3). Düzeltme: *M* bloktan sonra, çıkış başından önce bir norm koy.

**Hata 4: FLOP yerine çarp-topla saymak ya da dikkat terimini atlamak.** Belirti: hesap bütçesi 2 kat ya da uzun bağlamda birkaç kat yanlış çıkar. Neden: bir çarp-topla 2 FLOP'tur; token başına maliyet *N* değil 2*N*'dir. Ayrıca 4*MTd* terimi T > 6d'de 2*N*'yi geçer. Düzeltme: 2*N* + 4*MTd* + 2*dV* yaz; nedensel hesapta atlanan işleri sayıp saymadığını belirt.

**Hata 5: MoE'de etkin parametreyi bellek sanmak.** Belirti: "etkin 2 uzman" diye bellek planı yapılır, model sığmaz. Neden: her token farklı uzman seçebilir; bütün uzmanlar bellekte olmalı. Düzeltme: belleği toplam parametreyle (*E* *P*ₑ), hesabı etkin parametreyle (*k* *P*ₑ) planla.

**Hata 6: RoPE'yi V'ye uygulamak ya da ofseti unutmak.** Belirti: konum kaydırma testi geçmez; önbellekli üretimde çıktı bozulur. Neden: RoPE yalnız skora girmelidir; sonraki token'lar için konum tablosu doğru ofsetten okunmalıdır. Düzeltme: `rope` yalnız `q` ve `k`'ya; `cos[ofset:ofset+T]`.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** *d* = 1536 olan bir modelde GELU FFN (`d_ff = 4d`) yerine aynı parametreli SwiGLU koyacaksın. `d_ff` kaç olmalı?

a) 6144 (4*d*)

b) 4096 ((8/3)*d*)

c) 3072 (2*d*)

d) 2048 ((4/3)*d*)

**Soru 2.** *d* = 1024, RMSNorm ve SwiGLU (`d_ff = (8/3)d`, yuvarlamasız varsay) içeren bir bloğun parametre sayısı yaklaşık kaçtır?

a) 4,2 milyon (4*d*²)

b) 8,4 milyon (8*d*²)

c) 12,6 milyon (12*d*²)

d) 16,8 milyon (16*d*²)

**Soru 3.** *V* = 32000, *d* = 4096. Giriş ve çıkış gömmesini bağlamak kaç parametre kazandırır ve token başına FLOP'u nasıl etkiler?

a) 131 072 000 parametre; çıkış başı FLOP'u değişmez

b) 131 072 000 parametre; çıkış başı FLOP'u yarıya iner

c) 262 144 000 parametre; FLOP değişmez

d) 65 536 000 parametre; FLOP yarıya iner

**Soru 4.** *d* = 4096 olan bir modelde, yoğun dikkat hesabıyla (4*MTd*), dikkat terimi hangi bağlam uzunluğunda parametre terimine (2*N* ≈ 24*Md*²) eşit olur?

a) *T* = 4096 (*T* = *d*)

b) *T* = 8192 (*T* = 2*d*)

c) *T* = 49152 (*T* = 12*d*)

d) *T* = 24576 (*T* = 6*d*)

**Soru 5.** Bir MoE katmanında *E* = 8 uzman, *k* = 2; her uzman *P*ₑ parametre. Yönlendiriciyi ihmal et. Hangisi doğrudur?

a) Bellek 2*P*ₑ, token başına FLOP 16*P*ₑ

b) Bellek 8*P*ₑ, token başına FLOP 4*P*ₑ

c) Bellek 8*P*ₑ, token başına FLOP 16*P*ₑ

d) Bellek 2*P*ₑ, token başına FLOP 4*P*ₑ

### Kendin yap

1. **GPT-2 medium'u kâğıtta say.** *M* = 24, *d* = 1024, *V* = 50257, *T* = 1024; LayerNorm ve sapmalı GELU FFN. Toplam parametreyi bul. Sonra `GPT2Config(n_layer=24, n_embd=1024, n_head=16)` ile meta aygıtında kurup `numel` ile karşılaştır. **Cevap:** *Vd* = 51 463 168, *Td* = 1 048 576. Blok: 12*d*² + 13*d* = 12 582 912 + 13 312 = 12 596 224; 24 blok: 302 309 376. Son norm 2*d* = 2048. Toplam: 51 463 168 + 1 048 576 + 302 309 376 + 2048 = 354 823 168. GPT-2 raporu Tablo 2 bu modele 345M der.
2. **Nedensel FLOP'u tam say.** Maskeli işleri atlayan bir çekirdekte *t*. konum (1'den) *t* anahtara bakar. Bir katmanda, bütün dizi için *QK*ᵀ ve *AV* FLOP'unu kesin yaz. Token başına ortalamayı bul ve Kaplan'ın 2*MTd* terimiyle karşılaştır. **Cevap:** *t*. konumda *QK*ᵀ: 2*td*, *AV*: 2*td*; toplam 4*td*. Dizi: 4*d* Σₜ₌₁ᵀ *t* = 4*d*·(*T*(*T* + 1))/2 = 2*dT*(*T* + 1). Token başına: 2*d*(*T* + 1). *M* katmanda 2*Md*(*T* + 1) ≈ 2*MTd*. Bu, Kaplan denklem 2.2'deki terimdir. Yoğun hesabın 4*MTd*'sinin yaklaşık yarısı.
3. **İnce taneli MoE.** *d* = 2048. Yoğun SwiGLU FFN `d_ff = (8/3)d`. Bunun yerine *E* = 64 uzman, her biri `d_ff = 1/8·(8/3)d`, *k* = 8 kullan. Toplam ve etkin FFN parametresini (yönlendirici dahil) yoğun FFN ile karşılaştır. **Cevap:** Yoğun: 8*d*² = 33 554 432. Uzman: 3*d*·(1/3)*d* = *d*² = 4 194 304. Toplam: 64*d*² + 64*d* = 268 435 456 + 131 072 = 268 566 528 (yoğunun 8 katı). Etkin: 8*d*² + 64*d* = 33 554 432 + 131 072 = 33 685 504; yoğunla neredeyse aynı hesap. Kapasite 8 kat, hesap yaklaşık aynı.

**Medium yazısı fikri.** Başlık: "Bir Transformer bloğunu kâğıtta saymak: 12d², 8d/3 ve 2N". Üç şekil: (1) Şekil 1 gibi artık akış çizimi, (2) GELU FFN ile SwiGLU'nun matris boyutlarını gösteren kutular, (3) Şekil 4'teki 2*N* ve 4*MTd* kesişimi.

## Konu 2: Sıfırdan GPT: model ve eğitim

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 (Aşama 3, Ders 0012 ve 0013): AdamW'de ağırlık sönümü neden gradyana eklenmez, doğrudan ağırlığa uygulanır? Warmup neden gerekir?

**Soru 2 (Ders 0007).** Pre-norm bloğunda hangi iki matris artık akışa yazar? Akış nerede normalleştirilir?

**Soru 3 (Ders 0001 ve 0002).** Perplexity nedir? İki farklı tokenizer'lı modelin perplexity'si neden doğrudan karşılaştırılmaz?

### Neden gerekli

Önceki yedi derste parçaları tek tek kurduk: tokenizer (Ders 0002), dikkat (0003-0004), konum kodlama (0005-0006), blok (0007). Bu derste hepsini *çalışan, eğitilen* bir modelde birleştiririz. Modelin kendisi kısa bir sınıftır; asıl iş çevresindeki ayrıntıdadır.

- **Sessiz hatalar.** Hedefi kaydırmayı unutmak, ilklendirme ölçeğini yanlış seçmek, gradyan biriktirmede 1/*k* çarpanını atmak kayıp eğrisini yine de aşağı iter. Hatayı yalnız başlangıç kaybı, tek batch testi ve sayısal denkliklerle yakalarsın.
- **Eğitim reçetesi.** AdamW grupları, warmup + kosinüs, norm kırpma ve bfloat16, GPT-3'ten bu yana ön eğitimin standardıdır (GPT-3, Ek B). Bu derste her parçanın ne yaptığını ölçeriz.
- **Sonraki dersler bu modeli kullanır.** Ders 0010 ölçekleme deneyinde bu GPT'nin boyutlarını değiştirir; Ders 0011 kararlılık ekleri koyar; Ders 0012-0016 üretim ve çıkarım hızı üzerinde çalışır. Ağırlık `kod/cikti/0008_gpt.pt` olarak kaydedilir.

Gösterim: *V* sözlük boyutu, *d* model boyutu, *h* başlık, *M* blok, *T* bağlam uzunluğu, *B* batch, *N* gömme dışı matris parametresi (Ders 0007). `x_(0..T−1)` girdi penceresi, `y_(1..T)` hedef. *z*ₜ ∈ ℝⱽ *t*. konumun logit vektörü. Vektörler satır vektörüdür. Ondalık ayracı virgüldür; kod çıktısında nokta görürsün.

### Sezgi

Bir GPT, metnin bir sonraki token'ını tahmin eden bir fonksiyondur. İki fikir her şeyi belirler.

- **Bir pencere, *T* örnek.** Uzunluğu *T* olan bir pencereyi bir kez ileri geçirirsin. Nedensel maske sayesinde *t*. konum yalnız `x_(0..t)`'yi görür; bu yüzden aynı geçişte *T* tahmin yapılır ve *T* kayıp terimi toplanır. Hedef, girdinin bir konum kaydırılmışıdır.
- **Model = Ders 0007 bloğu + giriş ve çıkış.** Token gömmesi akışı başlatır, *M* blok akışı işler, son norm ve LM başı akışı *V* logit'e çevirir. LM başı gömme tablosunu paylaşır.

![GPT: gömme, M blok, son norm, LM başı, çapraz entropi](gorsel/k2-sek-01.png)

*Şekil 1. Bu dersin GPT'si. Sol sütun ileri geçiştir; her kutunun altında Ders 0007'deki karşılığı vardır. Kesikli turuncu yay ağırlık bağlamadır: LM başı, gömme tablosunun devriğini kullanır. Sağda hedef ve kayıp; hedef girdiden bir konum kaydırılarak elde edilir.*

![Hedef kaydırma: x ve y aynı dizinin iki bir konum kaydırılmış dilimidir](gorsel/k2-sek-02.png)

*Şekil 2. Hedef kaydırma. Veriden *T* + 1 ardışık token alınır; ilk *T*'si girdi, son *T*'si hedeftir. Her konumun hedefi, girdideki sonraki token'dır. Rastgele pencere seçerken başlangıç *j* en çok `len(veri) − T − 1` olabilir; yoksa son hedef dizinin dışına taşar.*

### Matematik: adım adım

#### 1. Hedef kaydırma ve kayıp

GPT-2 raporu (§2, denklem 1) dili koşullu olasılıkların çarpımı olarak yazar: *p*(*x*) = ∏ᵢ₌₁ⁿ *p*(*s*ᵢ | *s*₁, …, *s*ᵢ₋₁). Model her konumda bir koşullu dağılım üretir: `p_θ (· | x_(≤t)) = softmax(z_t)`. Nedensel maske (Ders 0004) *z*ₜ'nin yalnız `x_(0..t)`'ye bağlı olmasını sağlar; bu denetlenebilir (bölüm 14).

Bir pencere için girdi `x = (s_j, …, s_(j+T−1))`, hedef `y = (s_(j+1), …, s_(j+T))`; yani *y*ₜ = *x*ₜ₊₁. Tek konumun kaybı, hedef token'ın negatif log-olasılığıdır:

![Formül: \ell(z, y) = -\ln \frac{e^{z_y}}{\sum_j e^{z_j}} = \ln\sum_{j=1}^{V} e^{z_j} - z_y.](gorsel/k2-form-01.png)

Batch kaybı *n* = *BT* terimin ortalamasıdır: `L = (1/n) Σ_(b=1)^B Σ_(t=0)^(T−1) ℓ(z_(b,t), y_(b,t))`. Logit tensörü (*B*, *T*, *V*) şeklindedir; `view(-1, V)` ile (*BT*, *V*)'ye açılır, hedef (*BT*)'ye açılır. *L* en küçüklendiğinde `∏ p_θ` en büyüklenir: en çok olabilirlik. Kayıp *nat/token* cinsindendir (doğal log).

#### 2. Çapraz entropinin gradyanı

`ℓ = ln Σ_k e^(z_k) − z_y` ifadesini *z*ⱼ'ye göre türet:

![Formül: \frac{\partial \ell}{\partial z_j} = \frac{e^{z_j}}{\sum_k e^{z_k}} - \mathbb{1}[j = y] = p_j - \mathbb{1}[j = y].](gorsel/k2-form-02.png)

Ortalama aldığımız için her terimin gradyanı 1/*n* ile çarpılır: `∂L/∂z_(b,t,j) = (p_j − 𝟙[j = y])/n`. İki sonuç: (a) hedef logit'in gradyanı `−(1 − p_y)/n` olur (yukarı itilir), diğerleri *p*ⱼ/*n* (aşağı itilir); (b) Σⱼ ∂ℓ/∂*z*ⱼ = 0, yani logit'lere ortak bir sabit eklemek kaybı değiştirmez. Kod bu gradyanı autograd ile hesaplar; elle örnekte aynı sayıyı doğrularız.

#### 3. Başlangıç kaybı: ln *V* ve sapması

Logit'ler sıfırsa *p*ⱼ = 1/*V* ve ℓ = ln *V*. *V* = 1024 için ln 1024 = 6,9315; tekdüze tahminin perplexity'si *V*'dir. İlklendirilmiş bir model logit'leri tam sıfır üretmez. *z*ⱼ bağımsız, sıfır ortalamalı, varyansı *σ*² olan değerler olsun. `ℓ = ln V + ln S − z_y` yazılır; `S = (1/V) Σ_j e^(z_j)`. `𝔼[e^(z_j)] = e^(σ^2/2)` olduğundan, *V* büyükken `S ≈ e^(σ^2/2)`, ln *S* ≈ *σ*²/2. `𝔼[z_y] = 0`:

![Formül: \mathbb{E}[\ell] \approx \ln V + \frac{\sigma^2}{2}.](gorsel/k2-form-03.png)

Son normdan sonra girdi *x̂*'in RMS'si 1'dir, yani ‖*x̂*‖² = *d*. LM başı ağırlıkları varyansı *s*² olan bağımsız değerlerse *σ*² = *d* *s*². GPT-2 ilklendirmesi (*s* = 0,02, *d* = 384): *σ*² = 0,0004·384 = 0,1536, *σ* = 0,392, sapma *σ*²/2 = 0,077. PyTorch'un `nn.Linear` varsayılanı *U*(−1/√*d*, 1/√*d*) çeker; *s*² = 1/(3*d*), *σ*² = 1/3, *σ* = 0,577, sapma 0,167. Kod çıktısı bu iki tahmini doğrular (bölüm 4).

**Bağlı gömmede ek sorun.** LM başı gömme tablosunu paylaşırsa *z*ⱼ = *x̂*·*E*ⱼ olur ve *x̂* giriş token'ının gömmesine yakındır. Akış yalnızca gömme olsaydı *x̂* = *E*ₜₒₖ/*s* ve token'ın kendi logit'i *x̂*·*E*ₜₒₖ = ‖*E*ₜₒₖ‖²/*s* = *d* *s* olurdu. `nn.Embedding` varsayılanı *N*(0, 1)'dir: *s* = 1, kendi logit'i ≈ *d* = 384; hedef çoğunlukla kendisi olmadığı için kayıp yüzlerce nat olur. *s* = 0,02 ile *d* *s* = 7,7; blok çıkışları akışta gömmeden baskın olduğu için ölçülen değer daha küçüktür (1,97). Sonuç: bağlı gömmede *s* = 0,02 ilklendirmesi bir tercih değil, zorunluluktur.

> **Denetim kuralı.** Eğitime başlamadan ilk batch'in kaybını yaz. Beklenen: ln *V* + *σ*²/2, yani ln *V*'nin birkaç yüzde üstü. Çok yüksekse ilklendirme ölçeği ya da bağlama yanlıştır. ln *V*'nin altındaysa hedef bir yolla girdiden sızıyordur (kaydırma yok, maske yok).

#### 4. GPT-2 ilklendirmesi ve 1/√(2*M*) ölçeği

GPT-2 raporu (§2.3) artık katmanların ağırlıklarını ilklendirmede 1/√*N* çarpanıyla ölçekler; *N* artık katman sayısıdır. Bu derste her blokta iki artık dal vardır (dikkat ve FFN), yani *N* = 2*M*. Bütün matris ve gömme ağırlıkları *N*(0, 0,02²) çekilir; yalnız akışa yazan `W_O` ve *W*₂ *N*(0, (0,02/√(2*M*))²)'den çekilir.

**Gerekçe.** Pre-norm yığında akış *x*⁽²ᴹ⁾ = *x*⁽⁰⁾ + Σₖ₌₁²ᴹ *b*ₖ'dır; *b*ₖ *k*. dalın çıktısı. Her dalın girdisi normalleştirildiği için *b*ₖ'nin büyüklüğü akışın büyüklüğüne bağlı değildir. *b*ₖ sıfır ortalamalı, birbirinden ve *x*⁽⁰⁾'dan bağımsız, eleman başına varyansı `σ_b^2` olsun. Bağımsız değişkenlerin varyansı toplanır:

![Formül: \mathrm{Var}\big(x^{(2M)}\big) = \sigma_0^2 + 2M\,\sigma_b^2.](gorsel/k2-form-04.png)

Akış derinlikle doğrusal büyür. `W_O` ve *W*₂ *c* ile çarpılırsa *b*ₖ da *c* kat olur, varyans *c*² kat: `σ_0^2 + 2Mc^2 σ_b^2`. *c* = 1/√(2*M*) seçilirse toplam `σ_0^2 + σ_b^2` olur; derinlikten bağımsızdır. *M* = 6 için 0,02/√(12) = 0,005774; *M* = 24 için 0,002887.

Bağımsızlık varsayımı gevşektir: dallar aynı akıştan okuduğu için ilişkilidir. Bölüm 5 gerçek davranışı ölçer: ölçeksiz akışın varyansı *M* ile en az doğrusal büyür, ölçekli akış doyar.

#### 5. Parametre sayısı ve eğitim FLOP'u

Ders 0007'den: blok `4d^2 + 3d d_ff + 2d` parametredir; `d_ff = ⌈8d/3⌉` (SwiGLU). Gömme *Vd*, son norm *d*; LM başı bağlı olduğundan ek parametre getirmez. *V* = 1024, *d* = 384, *M* = 6, `d_ff = 1024`:

![Formül: P = Vd + M(4d^2 + 3d\,d_{ff} + 2d) + d = 393\,216 + 6 \cdot 1\,770\,240 + 384 = 11\,015\,040.](gorsel/k2-form-05.png)

İleri geçişin token başına FLOP'u (Ders 0007, yoğun dikkat sayımı): *F*ᵢₗₑᵣᵢ = 2*N* + 4*MTd* + 2*dV*. Geri geçiş: *y* = *xW* için iki matris çarpımı gerekir: ∂*L*/∂*x* = (∂*L*/∂*y*)*W*ᵀ ve ∂*L*/∂*W* = *x*ᵀ(∂*L*/∂*y*). Her biri ileri çarpımla aynı FLOP'tur; geri geçiş 2× ileridir. Bir eğitim adımı 3*F*ᵢₗₑᵣᵢ token başına tutar.

![Formül: F_{\text{ileri}} = 2\cdot 10\,616\,832 + 4\cdot6\cdot256\cdot384 + 2\cdot384\cdot1024 = 24\,379\,392, \qquad 3F_{\text{ileri}} = 73\,138\,176.](gorsel/k2-form-06.png)

Ders 0010'da *C* ≈ 6*ND* olarak türeteceğimiz kural bunun kaba biçimidir: 6*P* = 66 090 240. Fark 7 047 936, dikkat terimi 12*MTd* = 7 077 888 eksi norm kazançları 6·4992 = 29 952 (normlar matris çarpımı değildir). Yani fark tam olarak bilinen iki terimdir. Dikkat terimi 2*N*'nin *T*/(6*d*) = 256/2304 = 0,111 katıdır; ileri FLOP'un %9,7'sidir.

#### 6. Eğitim reçetesi

- **AdamW grupları.** İki boyutlu ve üzeri tensörler (matrisler, gömme) *λ* = 0,1 ile sönümlenir. Bir boyutlu tensörler (RMSNorm kazançları) sönümlenmez: sönüm kazancı 1'den 0'a çeker ve bunun için bir gerekçe yoktur. Bu bir uygulama kuralıdır, teorem değil. *β* = (0,9; 0,95) (GPT-3, Ek B).
- **Norm kırpma.** Gradyanın *global* normu ‖*g*‖ tüm parametreler üzerinden alınır; ‖g‖ > c ise *g* ← *g*·*c*/‖*g*‖ (*c* = 1,0; GPT-3, Ek B). Yön korunur, yalnız boy kısalır (Aşama 3, Ders 0019).
- **Çizelge.** Warmup *w* adım: *η*ₛ = *η*ₘₐₓ(*s* + 1)/*w*. Sonra kosinüs: *η*ₛ = *η*ₘᵢₙ + (1/2)(1 + cos(*π* (*s* − *w*)/(*S* − *w*)))(*η*ₘₐₓ − *η*ₘᵢₙ), *S* toplam adım. GPT-3 kosinüsü tepenin %10'una indirir (Ek B); biz de *η*ₘᵢₙ = *η*ₘₐₓ/10 kullanırız. Orta noktada cos(*π*/2) = 0: *η* = (*η*ₘₐₓ + *η*ₘᵢₙ)/2.
- **bfloat16 autocast.** Matris çarpımları bfloat16'da, parametreler ve AdamW durumu float32'de kalır. Çapraz entropi float32'de hesaplanır (`logit.float()`): *V* yüzlerce-binlerce terimli toplamdır ve bfloat16'nın 8 bitlik mantisi bunu taşıyamaz (Aşama 3, Ders 0027).
- **Hızlandırma.** `F.scaled_dot_product_attention` aynı dikkati tek çekirdekte hesaplar ve (*B*, *h*, *T*, *T*) skor matrisini belleğe yazmaz; sonuç aynıdır (ölçülen fark 2,6×10⁻⁶), bellek ve süre düşer (FlashAttention fikri, Ders 0014). `torch.compile` (inductor) RMSNorm, SwiGLU ve softmax gibi eleman-eleman işlemleri birleştirip HBM okuma-yazmasını azaltır; triton ister. Bu makinede (Windows) triton yoktur, derleme hız ölçümü yapılmadı (bölüm 10).

#### 7. Gradyan biriktirme

Etkin batch *n* örnek, mikro-batch boyutu *n*/*k* olsun. Her mikro-batch ortalama kaybı `L_j = (k/n) Σ_(i∈j) ℓ_i`. Tam batch kaybı *L* = (1/*n*) Σᵢ ℓᵢ = (1/*k*) Σⱼ₌₁ᵏ *L*ⱼ. Gradyan doğrusal olduğundan ∇*L* = (1/*k*) Σⱼ ∇*L*ⱼ: her mikro-batch'in kaybını 1/*k* ile bölüp `backward()` çağırmak, gradyanları `.grad`'da toplar ve tam batch gradyanını verir. Koşul: mikro-batch'lerin token sayıları eşit olmalı. Eşit değilse (dolgu, değişken uzunluk) ortalamaların ortalaması tam ortalamadan sapar (elle örnek F).

#### 8. Perplexity ve bit/bayt

Doğrulama kaybı *L*ᵥₐₗ nat/token ise `PPL = e^(L_val)`. Tokenizer'dan bağımsız ölçü: toplam negatif log-olasılık bayta bölünür. *r* ortalama bayt/token ise bayt başına kayıp *L*ᵥₐₗ/*r* nat, yani bpb = *L*ᵥₐₗ/(*r* ln 2) bit/bayt. GPT-2 raporu (§3.1) perplexity'nin "bir karakter, bayt ya da kelime" gibi kanonik birim başına ortalamayla verildiğini söyler; bayt birimi tokenizer'lar arası ortak paydadır.

#### 9. KV önbelleksiz üretimin maliyeti

Üretim döngüsü her adımda bütün öneki yeniden ileri geçirir ve yalnız son konumun logit'ini kullanır. Uzunluğu *t* olan önekin maliyeti, token başına 2*N* + 2*dV* + 4*Mtd* olduğundan (Ders 0007)

![Formül: F(t) = t\,(2N + 2dV) + 4Md\,t^2.](gorsel/k2-form-07.png)

1 token'lık istemden *n* token üretmek *t* = 1, …, *n* önekleri için toplanır:

![Formül: \sum_{t=1}^{n} F(t) = (2N+2dV)\frac{n(n+1)}{2} + 4Md\,\frac{n(n+1)(2n+1)}{6} \approx (N + dV)\,n^2 + \tfrac43 Md\,n^3.](gorsel/k2-form-08.png)

*n* iki katına çıkınca maliyet 4-8 kat artar: parametre terimi *n*² (4 kat), dikkat terimi *n*³ (8 kat). Önceki token'ların anahtar ve değerleri saklanırsa (KV önbelleği, Ders 0013) her adım yalnız yeni konumu işler: 2*N* + 2*dV* + 4*Mtd*; toplam *n*(2*N* + 2*dV*) + 2*Md* *n*(*n* + 1); parametre terimi *n*²'den *n*'ye iner.

Örnekleme: sıcaklık *τ* ile `p_j ∝ e^(z_j/τ)`; top-*k* yalnız en büyük *k* logit'i tutar, diğerlerini −∞ yapar, sonra yeniden normalleştirir.

### Elle örnek

Her sayı, bölüm 3, 4, 5, 6, 7'deki kod çıktısıyla aynıdır.

#### A. Çapraz entropi (*T* = 3, *V* = 4)

Logit satırları ve hedefler: *z*₀ = (2; 1; 0; −1), *y*₀ = 0; *z*₁ = (0; 0; 0; 0), *y*₁ = 2; *z*₂ = (1; 3; 0,5; 0,5), *y*₂ = 1.

- Konum 0: *e*² + *e*¹ + *e*⁰ + *e*⁻¹ = 7,389056 + 2,718282 + 1 + 0,367879 = 11,475218. ln 11,475218 = 2,440190. `ℓ_0 = 2,440190 − z_(0,0) = 2,440190 − 2 = 0,440190`.
- Konum 1: dört *e*⁰ = 1; toplam 4; ln 4 = 1,386294; ℓ₁ = 1,386294 − 0 = 1,386294 = ln *V* (tekdüze tahmin).
- Konum 2: 2,718282 + 20,085537 + 1,648721 + 1,648721 = 26,101261; ln = 3,261984; ℓ₂ = 3,261984 − 3 = 0,261984.
- Ortalama: (0,440190 + 1,386294 + 0,261984)/3 = 2,088468/3 = 0,696156. Perplexity `e^(0,696156) = 2,006027`: model her konumda yaklaşık 2 eşit olası seçenek arasında kalmış gibidir.
- Konum 0 gradyanı: softmax = (7,389056; 2,718282; 1; 0,367879)/11,475218 = (0,643914; 0,236883; 0,087144; 0,032059). Hedef 0; *p* − onehot = (−0,356086; 0,236883; 0,087144; 0,032059); *n* = 3 ile bölünce (−0,118695; 0,078961; 0,029048; 0,010686). Toplam 0.

#### B. Başlangıç beklentisi

*V* = 1024: ln 1024 = 10 ln 2 = 6,9315. GPT-2 ilklendirmesi, bağsız baş: *σ*² = 0,0004·384 = 0,1536; beklenen kayıp 6,9315 + 0,0768 = 7,0083. Ölçülen 6,9924 (sapma 0,0609). Fark, 1024 satırlık tek bir baş çekilişinin örnekleme gürültüsü kadardır (*S*'nin ve `𝔼[z_y]`'nin standart sapmaları yaklaşık 0,012-0,013). PyTorch varsayılan başı: *σ*² = 1/3, beklenen sapma 0,1667; ölçülen 0,1741.

#### C. İlklendirme ölçeği

*M* = 6: 2*M* = 12, √(12) = 3,4641, `W_O` ve *W*₂ için std 0,02/3,4641 = 0,005774. Ölçeksiz *M* = 24 akışta RMS² = 0,5344 ölçüldü; gömme payı 0,0004. Dal başına eklenen (0,5344 − 0,0004)/48 = 0,01113. Bağımsızlık varsayımıyla ölçekli akış 0,0004 + 48·0,01113/48 = 0,01153 olmalıydı; ölçülen 0,0081. Büyüklük sırası doğru (ölçeksizden 66 kat küçük); sapma, dalların bağımsız olmamasındandır.

#### D. Parametre ve FLOP

Blok: 4·384² = 589 824; 3·384·1024 = 1 179 648; 2·384 = 768. Toplam 1 770 240. Altı blok 10 621 440. +*Vd* = 393 216 + *d* = 384 → 11 015 040. Eğitim FLOP'u: 7 372 800 token × 73 138 176 = 5,392×10¹⁴ FLOP; 27,3 saniyede 19,7 TFLOP/s.

#### E. Öğrenme oranı

*η*ₘₐₓ = 10⁻³, *η*ₘᵢₙ = 10⁻⁴, *w* = 30, *S* = 450. Adım 0: 10⁻³·1/30 = 3,3333×10⁻⁵. Adım 135: *o* = (135 − 30)/420 = 0,25; (1/2)(1 + cos(*π*/4)) = (1/2)(1,707107) = 0,853553; *η* = 10⁻⁴ + 0,853553·9×10⁻⁴ = 8,682×10⁻⁴. Adım 240: *o* = 0,5; *η* = 5,5×10⁻⁴.

#### F. Gradyan biriktirme

Dört örneğin kaybı (1, 2, 3, 6). Tam batch: 12/4 = 3. İki eşit mikro-batch (1, 2) ve (3, 6): ortalamalar 1,5 ve 4,5; ortalamalarının ortalaması 3. Eşit değil: (1, 2, 3) ve (6): 2 ve 6; ortalaması 4 ≠ 3. Kod aynı eşitliği gradyanlarda doğrular: fark 3,8×10⁻¹⁷.

#### G. Perplexity ve bit/bayt

*L*ᵥₐₗ = 3,2828 nat/token: `PPL = e^(3,2828) = 26,65`. *r* = 2,257 bayt/token: 3,2828/ln 2 = 4,7361 bit/token; 4,7361/2,257 = 2,098 bit/bayt.

#### H. Üretim maliyeti, *n* = 512

2*N* + 2*dV* = 21 233 664 + 786 432 = 22 020 096. 4*Md* = 9216. Σ *t* = 512·513/2 = 131 328; Σ *t*² = 512·513·1025/6 = 44 870 400. Toplam: 22 020 096·131 328 + 9216·44 870 400 = 2,8919×10¹² + 4,135×10¹¹ = 3,3054×10¹² FLOP (3305,38 GFLOP). KV önbellekli: 512·22 020 096 + 9216·131 328 = 1,1274×10¹⁰ + 1,210×10⁹ = 12,48 GFLOP; oran 264,8.

### Kod: sıfırdan

Dosya: `asama-7/kod/0008_gpt.py`. Tek GPU, tohum sabit; tek çalıştırma yaklaşık 1,7 dakika, eğitim 27 saniye, tepe GPU belleği 1,48 GiB. Ders 0007'nin `MiniGPT` sınıfı `ders0007_tanimlari` ile içe aktarılır: 0007 bir betiktir, tanımlardan sonra kendi doğrulamalarını çalıştırır; burada yalnız `print(f"Python` satırından önceki kısım çalıştırılır ve 0007'nin float64 ayarı geri alınır. Tokenizer Ders 0002'nin `BaytBPE` sınıfı ve kaydettiği 1024'lük sözlüktür. Python 3.12, torch 2.15.0+cu132, RTX 5070 Ti.

Satır satır önemli noktalar:

- `GPT(MiniGPT)`: 0007'nin sınıfına yalnız ilklendirme, kayıp ve üretim eklenir. `hedef` verilirse `(logit, kayip)` döner. Logit `.float()` ile float32'ye çevrilir.
- `gpt2_ilk`: bütün `Linear` ve `Embedding` ağırlıkları *N*(0, 0,02²); `W_o` ve `W2` 0,02/√(2*M*). Bağlı baş aynı tensör olduğundan ayrıca ilklendirilmez.
- `dropout`: Ders 0007'nin bloğunu değiştirmeden, gömme, dikkat ve FFN çıkışlarına `register_forward_hook` ile `F.dropout` bağlanır (yalnız `training` kipinde etkili). Bölüm 13 ablasyonu gösterir.
- `veri_hazirla`: metin bir kez token'lanır, `uint16` olarak `.bin` dosyasına yazılır, `np.memmap` ile okunur. Token başına 2 bayt; sözlük 65 536'dan küçükken yeter.
- `batch_al`: `torch.randint(0, len(veri) - T, ...)` başlangıçları seçer (son başlangıç `len - T - 1`); `x` ve `y` aynı dizinin bir konum kaydırılmış dilimleridir.
- `dogrulama_kaybi`: doğrulama kümesinin tamamı, örtüşmesiz *T* uzunluklu pencereler; her pencere *T* token. Rastgele alt küme değil; her çalıştırmada aynı sayı çıkar.
- `optimizer_kur`: `p.dim() >= 2` sönümlü, geri kalan sönümsüz; `parameters()` paylaşılan tensörü bir kez verir.
- `egit`: `(kayip / birikim).backward()` ile 1/*k* bölme; `clip_grad_norm_` global norm; öğrenme oranı her adım elle atanır; en iyi doğrulama durumu bellekte saklanır ve sonunda kaydedilir.
- `dikkat_elle`: (*T*, *T*) skor matrisini bellekte kurar; `F.scaled_dot_product_attention` ile karşılaştırılır.
- `GPT.uret`: KV önbelleksiz döngü; `logit[:, -1]` alınır, sıcaklık ve top-*k* uygulanır, `multinomial` ile örneklenir.
- `yukle`: sonraki derslerde `from importlib import import_module; g = import_module("0008_gpt"); model = g.yukle()` ile ağırlık geri yüklenir.

```
"""Ders 0008 — Sıfırdan GPT: model ve eğitim.

Çalıştırma (depo kökünden, GPU kapısıyla):
    python araclar\\gpu_calistir.py asama-7\\.venv-gpu\\Scripts\\python.exe -X utf8 asama-7\\kod\\0008_gpt.py > asama-7\\kod\\cikti\\0008_cikti.txt
Tek GPU, tohum sabit. Eğitim 5 dakikadan kısa. Çıktı: kod/cikti/0008_cikti.txt, 0008_*.png, 0008_gpt.pt.
Başka derslerde içe aktarma:  from importlib import import_module; g = import_module("0008_gpt"); model = g.yukle()
"""
import math
import platform
import sys
import time
import types
from importlib import import_module
from pathlib import Path

import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

KOD = Path(__file__).resolve().parent
CIKTI = KOD / "cikti"
VERI = KOD.parent / "veri" / "tinyshakespeare.txt"
sys.path.insert(0, str(KOD))


def ders0007_tanimlari():
    """Ders 0007 dosyasının tanım kısmını (RMSNorm, Block, MiniGPT, sayaçlar) içe aktarır.

    0007 bir betiktir: tanımlardan sonra kendi doğrulamalarını çalıştırır. Burada yalnız
    'print(f"Python' satırından önceki kısım çalıştırılır; 0007'nin float64 ayarı geri alınır."""
    yol = KOD / "0007_transformer_blogu.py"
    kaynak = yol.read_text(encoding="utf-8").split('print(f"Python {platform')[0]
    mod = types.ModuleType("ders0007")
    mod.__file__ = str(yol)
    exec(compile(kaynak, str(yol), "exec"), mod.__dict__)
    torch.set_default_dtype(torch.float32)
    return mod


d7 = ders0007_tanimlari()
MiniGPT, baslik, esik, esit = d7.MiniGPT, d7.baslik, d7.esik, d7.esit
numel, model_formulu, flop_sayaci, swiglu_gizli = d7.numel, d7.model_formulu, d7.flop_sayaci, d7.swiglu_gizli
bpe = import_module("0002_bpe")                       # Ders 0002: BaytBPE
BPE_JSON = CIKTI / "0002_bpe_1024.json"               # Ders 0002'nin kaydettiği 1024'lük sözlük
AYGIT = "cuda" if torch.cuda.is_available() else "cpu"


# ================================================================ model
class GPT(MiniGPT):
    """Ders 0007'nin MiniGPT'si + GPT-2 ilklendirmesi + kayıp + üretim döngüsü.

    Yapı: gömme -> M x Block (pre-norm, RoPE'li dikkat, SwiGLU) -> son RMSNorm -> LM başı.
    LM başı gömme tablosuyla bağlıdır (bagla=True)."""

    def __init__(self, V, d, h, M, bagla=True, ilk="gpt2", dropout=0.0):
        super().__init__(V, d, h, M, None, bagla)
        self.cfg = dict(V=V, d=d, h=h, M=M, bagla=bagla)
        if ilk == "gpt2":
            self.gpt2_ilk()
        self.dropout_p = dropout
        if dropout > 0:                                       # blokları değiştirmeden: çıkışlara kanca
            ac = lambda mod, girdi, cikti: F.dropout(cikti, dropout, mod.training)   # noqa: E731
            for kanca_yeri in [self.emb] + [a for b in self.bloklar for a in (b.attn, b.ffn)]:
                kanca_yeri.register_forward_hook(ac)          # gömme, dikkat ve FFN çıkışı

    def gpt2_ilk(self, std=0.02, olcek=True):
        """Bütün matris ve gömme ağırlıkları N(0, std^2); artık akışa yazan iki matris
        (dikkat W_o ve FFN W2) std/sqrt(2M) ile. Blok başına 2 artık dal, toplam 2M dal."""
        M = len(self.bloklar)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, 0.0, std)
        if olcek:
            for b in self.bloklar:
                for w in (b.attn.W_o.weight, b.ffn.W2.weight):
                    nn.init.normal_(w, 0.0, std / math.sqrt(2 * M))

    def forward(self, idx, hedef=None, akis_kaydi=None):
        logit = super().forward(idx, akis_kaydi)                       # (B, T, V)
        if hedef is None:
            return logit
        kayip = F.cross_entropy(logit.float().view(-1, logit.size(-1)), hedef.reshape(-1))
        return logit, kayip

    @torch.no_grad()
    def uret(self, idx, n, sicaklik=1.0, top_k=None, gen=None):
        """KV önbelleksiz üretim: her adımda bütün önek yeniden hesaplanır, yalnız son konum kullanılır."""
        for _ in range(n):
            logit = self(idx)[:, -1, :].float() / sicaklik             # (B, V)
            if top_k is not None:
                esik_deger = logit.topk(top_k, dim=-1).values[:, -1:]
                logit = logit.masked_fill(logit < esik_deger, float("-inf"))
            sonraki = torch.multinomial(logit.softmax(-1), 1, generator=gen)
            idx = torch.cat([idx, sonraki], dim=1)
        return idx


CFG = dict(V=1024, d=384, h=6, M=6)                  # 11 milyon parametre
T_BAGLAM = 256


def yukle(yol=CIKTI / "0008_gpt.pt", aygit="cpu"):
    """Kayıtlı GPT'yi kurar (sonraki dersler için)."""
    kayit = torch.load(yol, map_location=aygit, weights_only=True)
    model = GPT(**kayit["cfg"], ilk=None).to(aygit)      # dropout yalnız eğitimde; çıkarımda etkisiz
    model.load_state_dict(kayit["durum"])
    return model


def tokenizer_yukle():
    return bpe.BaytBPE.yukle(BPE_JSON)


# ================================================================ veri
def veri_hazirla(tok):
    """Metni bir kez token'lara çevirir, uint16 dosyalara yazar (%90 eğitim, %10 doğrulama; Ders 0002 ile aynı bölme)."""
    metin = VERI.read_text(encoding="utf-8")
    n = int(0.9 * len(metin))
    for ad, parca in (("egitim", metin[:n]), ("dogrulama", metin[n:])):
        np.array(tok.encode(parca), dtype=np.uint16).tofile(CIKTI / f"0008_{ad}.bin")
    egitim = np.memmap(CIKTI / "0008_egitim.bin", dtype=np.uint16, mode="r")
    dogr = np.memmap(CIKTI / "0008_dogrulama.bin", dtype=np.uint16, mode="r")
    return metin, n, egitim, dogr


def batch_al(veri, B, T, gen):
    """B rastgele pencere: x = veri[j:j+T], y = veri[j+1:j+T+1] (bir kaydırılmış hedef)."""
    j = torch.randint(0, len(veri) - T, (B,), generator=gen).tolist()
    x = torch.stack([torch.from_numpy(veri[i:i + T].astype(np.int64)) for i in j])
    y = torch.stack([torch.from_numpy(veri[i + 1:i + T + 1].astype(np.int64)) for i in j])
    return x.to(AYGIT), y.to(AYGIT)


@torch.no_grad()
def dogrulama_kaybi(model, veri, T, B=64):
    """Doğrulama kümesinin tamamı: örtüşmesiz T uzunluklu pencereler; token ağırlıklı ortalama kayıp."""
    model.eval()
    n = (len(veri) - 1) // T
    toplam, sayi = 0.0, 0
    for b0 in range(0, n, B):
        j = range(b0 * T, min(b0 + B, n) * T, T)
        x = torch.stack([torch.from_numpy(veri[i:i + T].astype(np.int64)) for i in j]).to(AYGIT)
        y = torch.stack([torch.from_numpy(veri[i + 1:i + T + 1].astype(np.int64)) for i in j]).to(AYGIT)
        with torch.autocast(AYGIT, dtype=torch.bfloat16):
            _, kayip = model(x, y)
        toplam += kayip.item() * y.numel()
        sayi += y.numel()
    model.train()
    return toplam / sayi


# ================================================================ eğitim parçaları
def optimizer_kur(model, lr, wd, betas=(0.9, 0.95)):
    """AdamW, iki grup: matrisler ve gömme (>= 2 boyut) ağırlık sönümlü; norm kazançları sönümsüz."""
    sonumlu = [p for p in model.parameters() if p.dim() >= 2]
    sonumsuz = [p for p in model.parameters() if p.dim() < 2]
    gruplar = [{"params": sonumlu, "weight_decay": wd}, {"params": sonumsuz, "weight_decay": 0.0}]
    return torch.optim.AdamW(gruplar, lr=lr, betas=betas, fused=(AYGIT == "cuda")), (len(sonumlu), len(sonumsuz))


def lr_cizelge(adim, lr_max, lr_min, warm, toplam):
    """Doğrusal warmup (adim+1)/warm, sonra kosinüs sönümü lr_max -> lr_min."""
    if adim < warm:
        return lr_max * (adim + 1) / warm
    if adim >= toplam:
        return lr_min
    o = (adim - warm) / (toplam - warm)
    return lr_min + 0.5 * (1 + math.cos(math.pi * o)) * (lr_max - lr_min)


def ornek_yaz(model, tok, istem, n, tohum):
    gen = torch.Generator(device=AYGIT).manual_seed(tohum)
    idx = torch.tensor([tok.encode(istem)], device=AYGIT)
    with torch.autocast(AYGIT, dtype=torch.bfloat16):
        cikti = model.uret(idx, n, sicaklik=0.8, top_k=40, gen=gen)
    model.train()
    return tok.decode(cikti[0].tolist()).replace("\n", " | ")


def egit(model, tok, egitim, dogr, ayar, gen, sessiz=False):
    opt, _ = optimizer_kur(model, ayar["lr"], ayar["wd"])
    kayit, en_iyi, en_iyi_durum = [], (1e9, -1), None
    gecen, ara_kayip, ara_n, jeton = 0.0, 0.0, 0, 0
    for adim in range(ayar["adim"] + 1):
        if adim % ayar["degerlendir"] == 0 or adim == ayar["adim"]:
            val = dogrulama_kaybi(model, dogr, T_BAGLAM)
            tr = ara_kayip / max(ara_n, 1) if ara_n else float("nan")
            kayit.append((adim, tr, val))
            if val < en_iyi[0]:
                en_iyi = (val, adim)
                en_iyi_durum = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            hiz = jeton / gecen if gecen else 0.0
            if not sessiz:
                print(f"adım {adim:5d} | lr {lr_cizelge(adim, ayar['lr'], ayar['lr_min'], ayar['warm'], ayar['adim']):.2e} "
                      f"| eğitim {tr:.4f} | doğrulama {val:.4f} (ppl {math.exp(val):7.2f}) | {hiz / 1e3:6.1f} bin token/s")
            ara_kayip, ara_n = 0.0, 0
            if adim in ayar["ornek_adimlari"] and not sessiz:
                print(f"   örnek: {ornek_yaz(model, tok, 'ROMEO:', 40, 1)}")
        if adim == ayar["adim"]:
            break
        t0 = time.perf_counter()
        lr = lr_cizelge(adim, ayar["lr"], ayar["lr_min"], ayar["warm"], ayar["adim"])
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        toplam_kayip = 0.0
        for _ in range(ayar["birikim"]):
            x, y = batch_al(egitim, ayar["B"], T_BAGLAM, gen)
            with torch.autocast(AYGIT, dtype=torch.bfloat16):
                _, kayip = model(x, y)
            (kayip / ayar["birikim"]).backward()               # ortalamanın ortalaması: 1/k ile böl
            toplam_kayip += kayip.item() / ayar["birikim"]
        torch.nn.utils.clip_grad_norm_(model.parameters(), ayar["klip"])
        opt.step()
        if AYGIT == "cuda":
            torch.cuda.synchronize()
        gecen += time.perf_counter() - t0
        jeton += ayar["B"] * ayar["birikim"] * T_BAGLAM
        ara_kayip += toplam_kayip
        ara_n += 1
    return kayit, en_iyi, en_iyi_durum, gecen, jeton


# ================================================================ bölümler
def bolum_veri(tok):
    baslik("1. Veri: BPE ile bir kez token'la, uint16 sakla")
    metin, n, egitim, dogr = veri_hazirla(tok)
    ids_egitim = np.asarray(egitim)
    print(f"TinyShakespeare: {len(metin)} karakter; BPE sözlüğü {tok.boyut()} (Ders 0002)")
    print(f"eğitim {len(egitim)} token, doğrulama {len(dogr)} token (Ders 0002 doğrulama: 49420); dtype {egitim.dtype}")
    print(f"disk: eğitim {Path(egitim.filename).stat().st_size} bayt, doğrulama {Path(dogr.filename).stat().st_size} bayt (token başına 2 bayt)")
    print(f"token başına bayt: eğitim {len(metin[:n].encode()) / len(egitim):.3f}, doğrulama {len(metin[n:].encode()) / len(dogr):.3f}")
    esit("en büyük id < sözlük (uint16 yeter)", int(ids_egitim.max()) < tok.boyut() <= 65536, True)
    ilk = tok.decode(ids_egitim[:200].tolist())
    esit("ilk 200 token geri çözülünce metnin öneki", metin.startswith(ilk), True)
    return metin, n, egitim, dogr


def bolum_kaydirma(tok, dogr):
    baslik("2. Hedef kaydırma ve pencere örnekleme")
    ids = [int(t) for t in dogr[:9]]
    x, y = ids[:8], ids[1:9]
    print("x (girdi)  :", x)
    print("y (hedef)  :", y)
    print("x parçaları:", [tok.decode([t]) for t in x])
    print("y parçaları:", [tok.decode([t]) for t in y])
    esit("y[:-1] == x[1:]", y[:-1] == x[1:], True)
    gen = torch.Generator().manual_seed(0)
    xb, yb = batch_al(dogr, 4, 16, gen)
    esit("batch: y[:, :-1] == x[:, 1:]", bool((yb[:, :-1] == xb[:, 1:]).all()), True)
    # her pencere gerçekten veri içinden mi: dizi içinde ara
    yer = [bytes(np.asarray(dogr)).find(xb[i].cpu().numpy().astype(np.uint16).tobytes()) for i in range(4)]
    esit("pencereler veri içinde bulundu", all(p >= 0 and p % 2 == 0 for p in yer), True)
    # son geçerli başlangıç: j = len - T - 1 (y'nin son elemanı veri[len-1])
    j = len(dogr) - 16 - 1
    esit("son pencere sınır içinde", len(dogr[j + 1:j + 17]) == 16, True)


def bolum_elle_ornek():
    baslik("3. Elle örnek: T=3, V=4 logit'ten çapraz entropi")
    logit = torch.tensor([[2.0, 1.0, 0.0, -1.0], [0.0, 0.0, 0.0, 0.0], [1.0, 3.0, 0.5, 0.5]], requires_grad=True)
    hedef = torch.tensor([0, 2, 1])
    torch.set_printoptions(precision=6, sci_mode=False)
    kayiplar = []
    for t in range(3):
        e = logit[t].detach().exp()
        lse = e.sum().log()
        k = lse - logit[t, hedef[t]].detach()
        kayiplar.append(k)
        print(f"konum {t}: exp = {[round(v, 6) for v in e.tolist()]}  toplam {e.sum():.6f}  ln(toplam) {lse:.6f}  "
              f"hedef {hedef[t].item()} logit {logit[t, hedef[t]].item():.1f}  kayıp {k:.6f}")
    ortalama = torch.stack(kayiplar).mean()
    f = F.cross_entropy(logit, hedef)
    print(f"ortalama kayıp = {ortalama:.6f}; perplexity = exp = {ortalama.exp():.6f}")
    esik("F.cross_entropy ile fark", abs(ortalama.item() - f.item()), 1e-6)
    f.backward()
    p0 = logit[0].detach().softmax(-1)
    el = (p0 - torch.tensor([1.0, 0, 0, 0])) / 3
    print(f"konum 0 softmax = {[round(v, 6) for v in p0.tolist()]}")
    print(f"konum 0 gradyan (softmax - onehot)/3 elle: {[round(v, 6) for v in el.tolist()]}")
    print(f"konum 0 gradyan autograd              : {[round(v, 6) for v in logit.grad[0].tolist()]}")
    esik("gradyan farkı", (el - logit.grad[0]).abs().max().item(), 1e-6)
    print(f"tekdüze logit (hepsi 0): kayıp = {F.cross_entropy(torch.zeros(5, 4), torch.zeros(5, dtype=torch.long)):.6f}; ln 4 = {math.log(4):.6f}")


def bolum_ilk_kayip(egitim):
    baslik("4. Başlangıç kaybı denetimi: beklenen ln V")
    V = CFG["V"]
    print(f"ln V = ln {V} = {math.log(V):.4f}; tekdüze tahminin perplexity'si = {V}")
    gen = torch.Generator().manual_seed(0)
    gruplar = [(egitim_x, egitim_y) for egitim_x, egitim_y in (batch_al(egitim, 32, T_BAGLAM, gen) for _ in range(8))]
    for ad, bagla, ilk in (("PyTorch varsayılanı, bağlı ", True, None), ("PyTorch varsayılanı, bağsız", False, None),
                           ("GPT-2 ilk. (std 0,02), bağlı ", True, "gpt2"), ("GPT-2 ilk. (std 0,02), bağsız", False, "gpt2")):
        torch.manual_seed(0)
        m = GPT(**CFG, bagla=bagla, ilk=ilk).to(AYGIT)
        with torch.no_grad():
            kayip = np.mean([m(x, y)[1].item() for x, y in gruplar])
            lg = m(gruplar[0][0])
        print(f"{ad}: ilk kayıp {kayip:7.4f} (ln V'den {kayip - math.log(V):+.4f}); logit std {lg.std().item():.4f}")
    # bağlı modelde sızıntı: x ~ E[token] olduğundan token'ın kendi logit'i büyür
    torch.manual_seed(0)
    m = GPT(**CFG).to(AYGIT)
    x, _ = gruplar[0]
    with torch.no_grad():
        lg = m(x)
    kendi = lg.gather(-1, x.unsqueeze(-1)).squeeze(-1).mean().item()
    print(f"bağlı GPT-2 ilk.: token'ın kendi logit'i ortalama {kendi:.3f}; öbür logit'lerin ortalaması {lg.mean().item():.3f}")


def bolum_akis_olcegi():
    baslik("5. İlklendirme: artık akışın büyümesi, 1/sqrt(2M) ölçeği olmadan ve ile")
    print("M blok için son bloktan sonraki akışın RMS^2 değeri (gömme RMS^2 ayrı); girdi rastgele token, B=4, T=128")
    sonuc = {}
    for M in (2, 6, 12, 24, 48):
        satir = []
        for olcek in (False, True):
            torch.manual_seed(0)
            m = GPT(CFG["V"], CFG["d"], CFG["h"], M, ilk=None).to(AYGIT)
            m.gpt2_ilk(olcek=olcek)
            idx = torch.randint(0, CFG["V"], (4, 128), device=AYGIT)
            kayit = []
            with torch.no_grad():
                m(idx, akis_kaydi=kayit)
            v = [k.pow(2).mean().item() for k in kayit]
            satir.append(v)
            sonuc[(M, olcek)] = v
            del m
        print(f"M={M:2d}: gömme {satir[0][0]:.5f} | ölçeksiz {satir[0][-1]:.5f} (gömmenin {satir[0][-1] / satir[0][0]:6.1f} katı) "
              f"| ölçekli {satir[1][-1]:.5f} (gömmenin {satir[1][-1] / satir[1][0]:6.1f} katı)")
    v = sonuc[(24, False)]
    vs = sonuc[(24, True)]
    print("M=24, blok sonrası RMS^2: " + ", ".join(f"{i}:{v[i]:.4f}" for i in (0, 1, 6, 12, 18, 24)) + "  (ölçeksiz)")
    print("M=24, blok sonrası RMS^2: " + ", ".join(f"{i}:{vs[i]:.4f}" for i in (0, 1, 6, 12, 18, 24)) + "  (ölçekli)")
    print(f"hesap: std 0,02/sqrt(2M) M=6 için {0.02 / math.sqrt(12):.6f}; M=24 için {0.02 / math.sqrt(48):.6f}")
    torch.cuda.empty_cache()


def bolum_parametre():
    baslik("6. Parametre sayısı: formül = sayım")
    V, d, h, M = CFG["V"], CFG["d"], CFG["h"], CFG["M"]
    h_ff = swiglu_gizli(d)
    m = GPT(**CFG)
    N_mat = M * (4 * d * d + 3 * d * h_ff)
    print(f"V={V}, d={d}, h={h} (d_h={d // h}), M={M}, h_ff={h_ff}, T={T_BAGLAM}")
    esit("toplam parametre = V d + M (4d^2 + 3 d h_ff + 2d) + d", numel(m), model_formulu(V, d, M, h_ff))
    print(f"matris parametresi N = {N_mat:,}; gömme V d = {V * d:,}; norm kazançları (2M+1) d = {(2 * M + 1) * d:,}")
    print(f"LM başı ayrı olsaydı: {numel(GPT(**CFG, bagla=False)):,}")
    esit("bağlı başın ağırlığı aynı nesne", m.bas.weight is m.emb.weight, True)
    esit("RoPE tabloları state_dict'te yok (kalıcı olmayan buffer)", any("cos" in k for k in m.state_dict()), False)
    _, opt_sayi = optimizer_kur(m.to(AYGIT), 1e-3, 0.1)
    n_decay = sum(p.numel() for p in m.parameters() if p.dim() >= 2)
    n_nodecay = sum(p.numel() for p in m.parameters() if p.dim() < 2)
    print(f"AdamW grupları: sönümlü {opt_sayi[0]} tensör ({n_decay:,} parametre); sönümsüz {opt_sayi[1]} tensör ({n_nodecay:,} parametre)")
    esit("iki grubun toplamı", n_decay + n_nodecay, numel(m))


def bolum_birikim():
    baslik("7. Gradyan biriktirme: 4 x 2 örnek = 8 örneklik batch (float64)")
    torch.manual_seed(0)
    m = GPT(1024, 64, 2, 2).double()
    x = torch.randint(0, 1024, (8, 32))
    y = torch.randint(0, 1024, (8, 32))
    m.zero_grad()
    m(x, y)[1].backward()
    g_tam = [p.grad.clone() for p in m.parameters()]
    m.zero_grad()
    k = 4
    for i in range(k):
        (m(x[2 * i:2 * i + 2], y[2 * i:2 * i + 2])[1] / k).backward()
    fark = max((a - p.grad).abs().max().item() for a, p in zip(g_tam, m.parameters()))
    esik("1/k ile bölünmüş birikim ile tek batch gradyanı", fark, 1e-12)
    m.zero_grad()
    for i in range(k):
        m(x[2 * i:2 * i + 2], y[2 * i:2 * i + 2])[1].backward()
    oran = (m.emb.weight.grad.norm() / g_tam[0].norm()).item()
    print(f"1/k unutulursa gradyan normu tek batch'in {oran:.4f} katı (beklenen {k})")


def bolum_cizelge(ayar):
    baslik("8. Öğrenme oranı çizelgesi: warmup + kosinüs")
    lr, lo, w, T = ayar["lr"], ayar["lr_min"], ayar["warm"], ayar["adim"]
    print(f"lr_max {lr}, lr_min {lo}, warmup {w}, toplam {T} adım")
    for s in (0, w // 2 - 1, w - 1, w, w + (T - w) // 4, w + (T - w) // 2, w + 3 * (T - w) // 4, T - 1, T):
        print(f"adım {s:5d}: lr = {lr_cizelge(s, lr, lo, w, T):.6e}")
    orta = w + (T - w) // 2
    esik("orta noktada lr = (lr_max + lr_min)/2", abs(lr_cizelge(orta, lr, lo, w, T) - (lr + lo) / 2), 1e-12)
    esik("warmup sonunda lr = lr_max", abs(lr_cizelge(w - 1, lr, lo, w, T) - lr), 1e-12)


def bolum_ezber(egitim):
    baslik("9. Tek batch ezberletme testi")
    torch.manual_seed(0)
    m = GPT(**CFG).to(AYGIT)
    gen = torch.Generator().manual_seed(0)
    x, y = batch_al(egitim, 8, 64, gen)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.0, betas=(0.9, 0.95))
    for s in range(301):
        with torch.autocast(AYGIT, dtype=torch.bfloat16):
            _, k = m(x, y)
        if s in (0, 25, 50, 100, 200, 300):
            print(f"adım {s:3d}: kayıp {k.item():.5f}")
        opt.zero_grad(set_to_none=True)
        k.backward()
        opt.step()
    esik("tek batch'te son kayıp", k.item(), 0.05)
    del m, opt


def dikkat_elle(q, k, v):
    """Açık dikkat: (T, T) skor matrisini bellekte kurar."""
    T = q.size(-2)
    s = q @ k.transpose(-1, -2) / math.sqrt(q.size(-1))
    maske = torch.tril(torch.ones(T, T, dtype=torch.bool, device=q.device))
    return s.masked_fill(~maske, float("-inf")).softmax(-1) @ v


def bolum_hiz():
    baslik("10. Hızlandırma: scaled_dot_product_attention ve torch.compile")
    B, h, T, dh = 8, 6, 1024, 64
    torch.manual_seed(0)
    q, k, v = (torch.randn(B, h, T, dh, device=AYGIT, requires_grad=True) for _ in range(3))
    fark = (dikkat_elle(q, k, v) - F.scaled_dot_product_attention(q, k, v, is_causal=True)).abs().max().item()
    esik("float32: açık dikkat ile SDPA farkı", fark, 1e-4)
    for ad, f in (("açık dikkat", dikkat_elle), ("SDPA       ", lambda a, b, c: F.scaled_dot_product_attention(a, b, c, is_causal=True))):
        qb, kb, vb = (t.detach().bfloat16().requires_grad_() for t in (q, k, v))
        for _ in range(3):
            f(qb, kb, vb).sum().backward()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        taban = torch.cuda.memory_allocated()
        t0 = time.perf_counter()
        for _ in range(20):
            f(qb, kb, vb).sum().backward()
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) / 20 * 1e3
        print(f"{ad} (B={B}, h={h}, T={T}, bfloat16): ileri+geri {ms:6.2f} ms, tepe ek bellek {(torch.cuda.max_memory_allocated() - taban) / 2**20:7.1f} MiB")
    try:
        import triton  # noqa: F401
        triton_var = True
    except ImportError:
        triton_var = False
    print(f"triton kurulu mu: {triton_var}")
    m = GPT(**CFG).to(AYGIT)
    x = torch.randint(0, CFG["V"], (32, T_BAGLAM), device=AYGIT)
    try:
        mc = torch.compile(m)
        with torch.autocast(AYGIT, dtype=torch.bfloat16):
            mc(x)
        print("torch.compile: çalıştı")
    except Exception as e:  # noqa: BLE001
        satir = str(e).strip().split("\n")[0][:150]
        print(f"torch.compile (inductor) bu makinede çalışmadı: {type(e).__name__}: {satir}")
    torch._dynamo.reset()
    try:
        mc = torch.compile(m, backend="aot_eager")
        with torch.no_grad():
            fark = (mc(x) - m(x)).abs().max().item()
        print(f"torch.compile(backend='aot_eager'): çalıştı; eager ile logit farkı {fark:.2e}; çekirdek birleştirme yok, hız kazancı beklenmez")
    except Exception as e:  # noqa: BLE001
        print(f"aot_eager de çalışmadı: {type(e).__name__}")
    torch._dynamo.reset()


def bolum_sonuc(model, tok, metin, n, egitim, dogr, kayit, en_iyi, gecen, jeton, ayar):
    baslik("12. Sonuç: kayıp, perplexity, bit/bayt")
    V = CFG["V"]
    ids = np.asarray(egitim)
    sayim = np.bincount(ids, minlength=V) + 1
    p = sayim / sayim.sum()
    val = np.asarray(dogr)
    uni = -np.log(p[val]).mean()
    bayt_tok = len(metin[n:].encode()) / len(dogr)
    val_kayip = en_iyi[0]
    print(f"tekdüze:  kayıp {math.log(V):.4f}, perplexity {V}")
    print(f"unigram (eğitim sayımı, +1 yumuşatma): doğrulama kayıp {uni:.4f}, perplexity {math.exp(uni):.2f}")
    print(f"GPT en iyi doğrulama kaybı: {val_kayip:.4f} (adım {en_iyi[1]}), perplexity {math.exp(val_kayip):.2f}")
    print(f"bit/bayt: {val_kayip / math.log(2) / bayt_tok:.4f} (token başına {bayt_tok:.3f} bayt)")
    son = kayit[-1]
    print(f"son adım {son[0]}: eğitim kaybı {son[1]:.4f}, doğrulama kaybı {son[2]:.4f} -> aradaki fark {son[2] - son[1]:.4f}")
    N = sum(p_.numel() for p_ in model.parameters())
    flop_tok = 3 * sum(flop_sayaci(CFG["V"], CFG["d"], CFG["M"], swiglu_gizli(CFG["d"]), T_BAGLAM)[0].values())
    print(f"eğitim: {jeton:,} token, {gecen:.1f} s, {jeton / gecen / 1e3:.1f} bin token/s, tepe bellek {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    print(f"token başına eğitim FLOP'u (3 x ileri, yoğun dikkat): {flop_tok:,.0f}; erişilen {flop_tok * jeton / gecen / 1e12:.1f} TFLOP/s")
    epoch = jeton / len(egitim)
    print(f"eğitim verisi {epoch:.1f} kez görüldü (epoch); parametre/token oranı {N / jeton:.3f}")
    esit("kayıt tutarlı: en iyi doğrulama <= unigram", val_kayip < uni, True)


def bolum_dropout(tok, egitim, dogr, ana_kayit):
    baslik("13. Dropout ablasyonu: aynı ayar, dropout 0,0 ile")
    torch.manual_seed(0)
    m = GPT(**CFG, dropout=0.0).to(AYGIT)
    kayit, en_iyi, _, _, _ = egit(m, tok, egitim, dogr, dict(AYAR), torch.Generator().manual_seed(0), sessiz=True)
    for ad, k in ((f"dropout {DROPOUT}", ana_kayit), ("dropout 0.0", kayit)):
        en = min(k, key=lambda r_: r_[2])
        print(f"{ad}: en iyi doğrulama {en[2]:.4f} (adım {en[0]}); son adım eğitim {k[-1][1]:.4f}, doğrulama {k[-1][2]:.4f}; fark {k[-1][2] - k[-1][1]:+.4f}")
    del m


def bolum_uretim(model, tok):
    baslik("14. Üretim: nedensellik, örnek, KV önbelleksiz maliyet")
    model.eval()
    torch.manual_seed(0)
    x = torch.randint(0, CFG["V"], (2, 64), device=AYGIT)
    with torch.no_grad():
        a = model(x)
        x2 = x.clone()
        x2[:, 40:] = torch.randint(0, CFG["V"], (2, 24), device=AYGIT)
        b = model(x2)
    esik("gelecek token değişince 0-39. konum logit farkı", (a[:, :40] - b[:, :40]).abs().max().item(), 1e-5)
    print(f"41. konumdan sonra fark (değişmeli): {(a[:, 40:] - b[:, 40:]).abs().max().item():.3f}")
    print("--- örnek (sıcaklık 0,8, top-k 40, 120 token) ---")
    print(ornek_yaz(model, tok, "ROMEO:", 120, 3))
    print("--- üretim maliyeti: 1 token'lık istemden n token, B=1, önek her adımda yeniden hesaplanır ---")
    V, d, M = CFG["V"], CFG["d"], CFG["M"]
    h_ff = swiglu_gizli(d)
    ns, sure, flop = [32, 64, 128, 256, 512], [], []
    ns64, sure64, flop64 = [64, 128, 256], [], []
    gen = torch.Generator(device=AYGIT).manual_seed(0)
    idx0 = torch.zeros((1, 1), dtype=torch.long, device=AYGIT)
    model.uret(idx0, 8, gen=gen)
    for n in ns:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        model.uret(idx0, n, top_k=40, gen=gen)
        torch.cuda.synchronize()
        sure.append(time.perf_counter() - t0)
        flop.append(sum(flop_sayaci(V, d, M, h_ff, t)[1] for t in range(1, n + 1)))
    for n, s, f in zip(ns, sure, flop):
        print(f"n={n:4d}: süre {s:6.3f} s ({s / n * 1e3:5.2f} ms/token); toplam FLOP {f / 1e9:10.2f} GFLOP; FLOP/n {f / n / 1e9:7.3f} GFLOP/token")
    idx64 = torch.zeros((64, 1), dtype=torch.long, device=AYGIT)
    for n in ns64:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        model.uret(idx64, n, top_k=40, gen=gen)
        torch.cuda.synchronize()
        sure64.append(time.perf_counter() - t0)
        flop64.append(sum(flop_sayaci(V, d, M, h_ff, t, B=64)[1] for t in range(1, n + 1)))
        print(f"B=64, n={n:4d}: süre {sure64[-1]:6.3f} s; toplam {flop64[-1] / 1e12:7.2f} TFLOP; erişilen {flop64[-1] / sure64[-1] / 1e12:5.1f} TFLOP/s")
    print("B=64, n 2 katına çıkınca süre oranı: " + ", ".join(f"{sure64[i + 1] / sure64[i]:.2f}" for i in range(2)))
    print(f"n 2 katına çıkınca FLOP oranı: " + ", ".join(f"{flop[i + 1] / flop[i]:.2f}" for i in range(len(ns) - 1)) + "  (n^2 için 4, n^3 için 8)")
    print(f"n 2 katına çıkınca süre oranı : " + ", ".join(f"{sure[i + 1] / sure[i]:.2f}" for i in range(len(ns) - 1)))
    # FLOP formülünü gerçek ileri geçişle doğrula
    for t in (64, 256):
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            model(torch.zeros((1, t), dtype=torch.long, device=AYGIT))
        esit(f"FlopCounterMode = formül, T={t}", fc.get_total_flops(), flop_sayaci(V, d, M, h_ff, t)[1])
    N = M * (4 * d * d + 3 * d * h_ff)
    kv = lambda n: sum(2 * N + 4 * M * t * d + 2 * d * V for t in range(1, n + 1))   # noqa: E731
    print(f"KV önbellekli teorik toplam (Ders 0013 konusu), n=512: {kv(512) / 1e9:.1f} GFLOP; önbelleksize oran {flop[-1] / kv(512):.1f}")
    return ns, sure, flop, ns64, sure64


def ciz(kayit, en_iyi, ayar, ns, sure, flop, ns64, sure64):
    adim = [k[0] for k in kayit]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(adim[1:], [k[1] for k in kayit[1:]], label="eğitim (aralık ortalaması)", color="#1f77b4")
    ax[0].plot(adim, [k[2] for k in kayit], label="doğrulama (tam küme)", color="#d62728")
    ax[0].axhline(math.log(CFG["V"]), color="gray", ls="--", lw=1, label=f"ln V = {math.log(CFG['V']):.2f}")
    ax[0].plot([en_iyi[1]], [en_iyi[0]], "o", color="black", label=f"en iyi doğrulama {en_iyi[0]:.3f} (adım {en_iyi[1]})")
    ax[0].set_xlabel("adım")
    ax[0].set_ylabel("kayıp (nat/token)")
    ax[0].set_ylim(1, 7.2)
    ax[0].legend(fontsize=8)
    ax[0].set_title("Eğitim ve doğrulama kaybı")
    lr = [lr_cizelge(s, ayar["lr"], ayar["lr_min"], ayar["warm"], ayar["adim"]) for s in range(ayar["adim"] + 1)]
    ax[1].plot(lr, color="#2ca02c")
    ax[1].set_xlabel("adım")
    ax[1].set_ylabel("öğrenme oranı")
    ax[1].set_title("Warmup + kosinüs")
    fig.tight_layout()
    fig.savefig(CIKTI / "0008_kayip.png", dpi=130)
    plt.close(fig)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].loglog(ns, [f / 1e9 for f in flop], "o-", label="toplam FLOP (formül)")
    ax[0].loglog(ns, [flop[0] / 1e9 * (n / ns[0]) ** 2 for n in ns], "k--", lw=1, label="n² eğimi")
    ax[0].loglog(ns, [flop[0] / 1e9 * (n / ns[0]) ** 3 for n in ns], "k:", lw=1, label="n³ eğimi")
    ax[0].set_xlabel("üretilen token n")
    ax[0].set_ylabel("GFLOP")
    ax[0].legend(fontsize=8)
    ax[0].set_title("KV önbelleksiz üretim: FLOP")
    ax[1].plot(ns, sure, "o-", color="#d62728", label="ölçülen süre")
    ax[1].plot(ns64, sure64, "s-", color="#1f77b4", label="ölçülen süre, B=64")
    ax[1].plot(ns, [sure[0] * n / ns[0] for n in ns], "k--", lw=1, label="doğrusal (B=1 başlangıcından)")
    ax[1].set_xlabel("üretilen token n")
    ax[1].set_ylabel("saniye")
    ax[1].legend(fontsize=8)
    ax[1].set_title("Ölçülen süre (GPU)")
    fig.tight_layout()
    fig.savefig(CIKTI / "0008_uretim_maliyeti.png", dpi=130)
    plt.close(fig)


DROPOUT = 0.2
AYAR = dict(adim=450, B=32, birikim=2, lr=1e-3, lr_min=1e-4, wd=0.1, warm=30, klip=1.0, degerlendir=25,
            ornek_adimlari=(0, 100, 225, 450))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    CIKTI.mkdir(exist_ok=True)
    torch.manual_seed(0)
    torch.cuda.reset_peak_memory_stats()
    print(f"Python {platform.python_version()}, torch {torch.__version__}, aygıt {torch.cuda.get_device_name(0)}")
    tok = tokenizer_yukle()
    metin, n, egitim, dogr = bolum_veri(tok)
    bolum_kaydirma(tok, dogr)
    bolum_elle_ornek()
    bolum_ilk_kayip(egitim)
    bolum_akis_olcegi()
    bolum_parametre()
    bolum_birikim()
    bolum_cizelge(AYAR)
    bolum_ezber(egitim)
    bolum_hiz()
    baslik("11. Eğitim")
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(0)
    model = GPT(**CFG, dropout=DROPOUT).to(AYGIT)
    print(f"model {numel(model):,} parametre; dropout {DROPOUT}; ayar: {AYAR['B']} x {AYAR['birikim']} birikim x T={T_BAGLAM} = "
          f"{AYAR['B'] * AYAR['birikim'] * T_BAGLAM:,} token/adım; {AYAR['adim']} adım; lr {AYAR['lr']}, wd {AYAR['wd']}, norm kırpma {AYAR['klip']}, bfloat16")
    gen = torch.Generator().manual_seed(0)
    kayit, en_iyi, en_iyi_durum, gecen, jeton = egit(model, tok, egitim, dogr, AYAR, gen)
    bolum_sonuc(model, tok, metin, n, egitim, dogr, kayit, en_iyi, gecen, jeton, AYAR)
    torch.save({"cfg": CFG, "dropout": DROPOUT, "durum": en_iyi_durum, "dogrulama_kaybi": en_iyi[0], "adim": en_iyi[1],
                "tokenizer": BPE_JSON.name, "baglam": T_BAGLAM}, CIKTI / "0008_gpt.pt")
    en_iyi_model = yukle(aygit=AYGIT)
    print(f"kaydedildi: 0008_gpt.pt ({(CIKTI / '0008_gpt.pt').stat().st_size / 2**20:.1f} MiB); yeniden yüklenen modelin doğrulama kaybı "
          f"{dogrulama_kaybi(en_iyi_model, dogr, T_BAGLAM):.4f}")
    bolum_dropout(tok, egitim, dogr, kayit)
    ns, sure, flop, ns64, sure64 = bolum_uretim(en_iyi_model, tok)
    ciz(kayit, en_iyi, AYAR, ns, sure, flop, ns64, sure64)
    print(f"\ntepe GPU belleği: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
```

Çıktı (`kod/cikti/0008_cikti.txt`, gerçek çalıştırma). Bölüm bölüm:

```
=== 1. Veri: BPE ile bir kez token'la, uint16 sakla ===
TinyShakespeare: 1115394 karakter; BPE sözlüğü 1025 (Ders 0002)
eğitim 411158 token, doğrulama 49420 token (Ders 0002 doğrulama: 49420); dtype uint16
disk: eğitim 822316 bayt, doğrulama 98840 bayt (token başına 2 bayt)
token başına bayt: eğitim 2.442, doğrulama 2.257
en büyük id < sözlük (uint16 yeter): 1 = 1 GEÇTİ
ilk 200 token geri çözülünce metnin öneki: 1 = 1 GEÇTİ

=== 2. Hedef kaydırma ve pencere örnekleme ===
x (girdi)  : [63, 10, 10, 71, 82, 69, 77, 393]
y (hedef)  : [10, 10, 71, 82, 69, 77, 393, 58]
x parçaları: ['?', '\n', '\n', 'G', 'R', 'E', 'M', 'IO']
y parçaları: ['\n', '\n', 'G', 'R', 'E', 'M', 'IO', ':']
y[:-1] == x[1:]: 1 = 1 GEÇTİ
batch: y[:, :-1] == x[:, 1:]: 1 = 1 GEÇTİ
pencereler veri içinde bulundu: 1 = 1 GEÇTİ
son pencere sınır içinde: 1 = 1 GEÇTİ
```

- **Bölüm 1:** 411 158 eğitim, 49 420 doğrulama token'ı (Ders 0002'deki doğrulama sayısıyla aynı). Dosyalar token başına 2 bayttır. Bayt/token eğitimde 2,442, doğrulamada 2,257: bölüm 8'deki dönüşümün *r*'si.
- **Bölüm 2:** `y[:-1] == x[1:]`. Örnekte metin `?\n\nGREMIO:`; "GREMIO" tokenizer'da `G R E M IO` olarak bölünmüş (küçük sözlükte bu ad tek parça değil).

```
=== 3. Elle örnek: T=3, V=4 logit'ten çapraz entropi ===
konum 0: exp = [7.389056, 2.718282, 1.0, 0.367879]  toplam 11.475218  ln(toplam) 2.440190  hedef 0 logit 2.0  kayıp 0.440190
konum 1: exp = [1.0, 1.0, 1.0, 1.0]  toplam 4.000000  ln(toplam) 1.386294  hedef 2 logit 0.0  kayıp 1.386294
konum 2: exp = [2.718282, 20.085537, 1.648721, 1.648721]  toplam 26.101261  ln(toplam) 3.261984  hedef 1 logit 3.0  kayıp 0.261984
ortalama kayıp = 0.696156; perplexity = exp = 2.006027
F.cross_entropy ile fark: 1.19e-07 (eşik 1e-06) GEÇTİ
konum 0 softmax = [0.643914, 0.236883, 0.087144, 0.032059]
konum 0 gradyan (softmax - onehot)/3 elle: [-0.118695, 0.078961, 0.029048, 0.010686]
konum 0 gradyan autograd              : [-0.118695, 0.078961, 0.029048, 0.010686]
gradyan farkı: 7.45e-09 (eşik 1e-06) GEÇTİ
tekdüze logit (hepsi 0): kayıp = 1.386294; ln 4 = 1.386294
```

- **Bölüm 3:** elle örnek A ile aynı sayılar; `F.cross_entropy` farkı 1,19×10⁻⁷ (float32 yuvarlaması); autograd gradyanı elle (*p* − onehot)/3 ile aynı.

```
=== 4. Başlangıç kaybı denetimi: beklenen ln V ===
ln V = ln 1024 = 6.9315; tekdüze tahminin perplexity'si = 1024
PyTorch varsayılanı, bağlı : ilk kayıp 357.4947 (ln V'den +350.5633); logit std 22.5198
PyTorch varsayılanı, bağsız: ilk kayıp  7.1055 (ln V'den +0.1741); logit std 0.5757
GPT-2 ilk. (std 0,02), bağlı : ilk kayıp  7.0135 (ln V'den +0.0821); logit std 0.3977
GPT-2 ilk. (std 0,02), bağsız: ilk kayıp  6.9924 (ln V'den +0.0609); logit std 0.3939
bağlı GPT-2 ilk.: token'ın kendi logit'i ortalama 1.968; öbür logit'lerin ortalaması 0.000
```

- **Bölüm 4:** bağlı gömme PyTorch varsayılanıyla 357,49 ile başlar (ln *V*'nin yaklaşık 52 katı); sebep, *N*(0, 1) gömmede token'ın kendi logit'inin ≈ *d* olmasıdır. Bağsız varsayılan baş: +0,1741 (tahmin 0,167). GPT-2 ilklendirmesi: bağlı +0,0821, bağsız +0,0609 (tahmin 0,077). Bağlı modelde token'ın kendi logit'i ortalama 1,968: LM başı ile gömme arasındaki ilişkinin kalıntısı.

```
=== 5. İlklendirme: artık akışın büyümesi, 1/sqrt(2M) ölçeği olmadan ve ile ===
M blok için son bloktan sonraki akışın RMS^2 değeri (gömme RMS^2 ayrı); girdi rastgele token, B=4, T=128
M= 2: gömme 0.00040 | ölçeksiz 0.01484 (gömmenin   37.3 katı) | ölçekli 0.00325 (gömmenin    8.1 katı)
M= 6: gömme 0.00040 | ölçeksiz 0.09944 (gömmenin  249.9 katı) | ölçekli 0.00668 (gömmenin   16.8 katı)
M=12: gömme 0.00040 | ölçeksiz 0.23159 (gömmenin  581.4 katı) | ölçekli 0.00794 (gömmenin   19.9 katı)
M=24: gömme 0.00040 | ölçeksiz 0.53436 (gömmenin 1332.0 katı) | ölçekli 0.00814 (gömmenin   20.4 katı)
M=48: gömme 0.00040 | ölçeksiz 1.07850 (gömmenin 2686.1 katı) | ölçekli 0.00894 (gömmenin   22.4 katı)
M=24, blok sonrası RMS^2: 0:0.0004, 1:0.0042, 6:0.0952, 12:0.2299, 18:0.3584, 24:0.5344  (ölçeksiz)
M=24, blok sonrası RMS^2: 0:0.0004, 1:0.0005, 6:0.0013, 12:0.0032, 18:0.0054, 24:0.0081  (ölçekli)
hesap: std 0,02/sqrt(2M) M=6 için 0.005774; M=24 için 0.002887
```

- **Bölüm 5:** ölçeksiz akışın RMS²'si *M* = 2 → 48 arasında 0,0148'den 1,0785'e çıkar (72,7 kat); *M* iki katına çıkınca 2,33; 2,31; 2,02 kat: en az doğrusal. Ölçekli akış 0,0033'ten 0,0089'a çıkar (2,7 kat) ve *M* ≥ 12'de yatay gider. İlk blok sonrası bile ölçeksiz 0,0042, ölçekli 0,0005. Dallar gömmeden (0,0004) çok büyük: akış baştan beri blok çıktılarıyla doludur.

```
=== 6. Parametre sayısı: formül = sayım ===
V=1024, d=384, h=6 (d_h=64), M=6, h_ff=1024, T=256
toplam parametre = V d + M (4d^2 + 3 d h_ff + 2d) + d: 11,015,040 = 11,015,040 GEÇTİ
matris parametresi N = 10,616,832; gömme V d = 393,216; norm kazançları (2M+1) d = 4,992
LM başı ayrı olsaydı: 11,408,256
bağlı başın ağırlığı aynı nesne: 1 = 1 GEÇTİ
RoPE tabloları state_dict'te yok (kalıcı olmayan buffer): 0 = 0 GEÇTİ
AdamW grupları: sönümlü 31 tensör (11,010,048 parametre); sönümsüz 13 tensör (4,992 parametre)
iki grubun toplamı: 11,015,040 = 11,015,040 GEÇTİ

=== 7. Gradyan biriktirme: 4 x 2 örnek = 8 örneklik batch (float64) ===
1/k ile bölünmüş birikim ile tek batch gradyanı: 3.82e-17 (eşik 1e-12) GEÇTİ
1/k unutulursa gradyan normu tek batch'in 4.0000 katı (beklenen 4)
```

- **Bölüm 6:** 11 015 040 parametre, formülle aynı. Bağlama *Vd* = 393 216 kazandırır (ayrı baş 11 408 256). RoPE tabloları `state_dict`'te yok. AdamW: 31 sönümlü tensör (matrisler ve gömme), 13 sönümsüz (2*M* + 1 = 13 norm kazancı, 4992 parametre).
- **Bölüm 7:** float64'te 1/*k* bölünmüş birikim ile tek batch gradyanı 3,8×10⁻¹⁷ farklı. 1/*k* unutulunca gradyan tam 4 kat çıkar.

```
=== 8. Öğrenme oranı çizelgesi: warmup + kosinüs ===
lr_max 0.001, lr_min 0.0001, warmup 30, toplam 450 adım
adım     0: lr = 3.333333e-05
adım    14: lr = 5.000000e-04
adım    29: lr = 1.000000e-03
adım    30: lr = 1.000000e-03
adım   135: lr = 8.681981e-04
adım   240: lr = 5.500000e-04
adım   345: lr = 2.318019e-04
adım   449: lr = 1.000126e-04
adım   450: lr = 1.000000e-04
orta noktada lr = (lr_max + lr_min)/2: 0.00e+00 (eşik 1e-12) GEÇTİ
warmup sonunda lr = lr_max: 0.00e+00 (eşik 1e-12) GEÇTİ

=== 9. Tek batch ezberletme testi ===
adım   0: kayıp 7.02972
adım  25: kayıp 1.56595
adım  50: kayıp 0.02668
adım 100: kayıp 0.00191
adım 200: kayıp 0.00030
adım 300: kayıp 0.00003
tek batch'te son kayıp: 2.59e-05 (eşik 5e-02) GEÇTİ
```

- **Bölüm 8:** orta noktada çizelge (*η*ₘₐₓ + *η*ₘᵢₙ)/2'ye eşit; adım 135'te 8,682×10⁻⁴ (elle örnek E).
- **Bölüm 9:** tek batch (8 pencere, *T* = 64) 300 adımda ezberlenir: kayıp 7,03 → 2,6×10⁻⁵. Bu test model, kayıp, maske ve optimizasyon zincirinin çalıştığını gösterir; eğitim veri akışını denemez.

```
=== 10. Hızlandırma: scaled_dot_product_attention ve torch.compile ===
float32: açık dikkat ile SDPA farkı: 2.62e-06 (eşik 1e-04) GEÇTİ
açık dikkat (B=8, h=6, T=1024, bfloat16): ileri+geri   5.08 ms, tepe ek bellek   385.0 MiB
SDPA        (B=8, h=6, T=1024, bfloat16): ileri+geri   0.54 ms, tepe ek bellek    48.4 MiB
triton kurulu mu: False
torch.compile (inductor) bu makinede çalışmadı: TritonMissing: Cannot find a working triton installation. Either the package is not installed or it is too old. More information on installing Triton can be found at
torch.compile(backend='aot_eager'): çalıştı; eager ile logit farkı 0.00e+00; çekirdek birleştirme yok, hız kazancı beklenmez
```

- **Bölüm 10:** SDPA açık dikkatle 2,6×10⁻⁶ farklı (float32). *T* = 1024 bfloat16'da SDPA ileri+geri 0,54 ms ve 48 MiB; açık dikkat 5,08 ms ve 385 MiB: yaklaşık 9 kat hız, 8 kat bellek. `torch.compile` (inductor) bu makinede **çalışmadı**: Windows'ta triton kurulu değil. `aot_eager` arka ucu çalışır ve eager ile aynı logit'i verir; çekirdek birleştirmediği için hız kazandırmaz. Derleme hız ölçümü bu derste yapılamadı; Linux'ta ayrıca denenmeli.

```
=== 11. Eğitim ===
model 11,015,040 parametre; dropout 0.2; ayar: 32 x 2 birikim x T=256 = 16,384 token/adım; 450 adım; lr 0.001, wd 0.1, norm kırpma 1.0, bfloat16
adım     0 | lr 3.33e-05 | eğitim nan | doğrulama 6.9945 (ppl 1090.65) |    0.0 bin token/s
   örnek: ROMEO: that yetER� leaan wion their theirFirst if if� bear bear�ngther ownince ke had had was must EDWARD EDWARD was was was princeorn moreageELved noble was s
adım    25 | lr 8.67e-04 | eğitim 5.9586 | doğrulama 5.4430 (ppl  231.14) |  267.9 bin token/s
adım    50 | lr 9.95e-04 | eğitim 5.0069 | doğrulama 4.5516 (ppl   94.78) |  272.5 bin token/s
adım    75 | lr 9.75e-04 | eğitim 4.3289 | doğrulama 4.0630 (ppl   58.15) |  271.7 bin token/s
adım   100 | lr 9.40e-04 | eğitim 3.8758 | doğrulama 3.8654 (ppl   47.72) |  272.7 bin token/s
   örnek: ROMEO: | I could not, good curst, let him, and | Tallly. |  | SLORD: | BUCHENRY VI: | I am little
adım   125 | lr 8.91e-04 | eğitim 3.6298 | doğrulama 3.7119 (ppl   40.93) |  274.4 bin token/s
adım   150 | lr 8.31e-04 | eğitim 3.4515 | doğrulama 3.5957 (ppl   36.44) |  271.8 bin token/s
adım   175 | lr 7.60e-04 | eğitim 3.2762 | doğrulama 3.4992 (ppl   33.09) |  272.3 bin token/s
adım   200 | lr 6.83e-04 | eğitim 3.1433 | doğrulama 3.4161 (ppl   30.45) |  273.0 bin token/s
adım   225 | lr 6.00e-04 | eğitim 3.0151 | doğrulama 3.3819 (ppl   29.43) |  274.5 bin token/s
   örnek: ROMEO: | I could not, thou castlet. There is no others: | I'll never had been fank'd by this, that is braved! | O
adım   250 | lr 5.16e-04 | eğitim 2.9365 | doğrulama 3.3423 (ppl   28.28) |  272.1 bin token/s
adım   275 | lr 4.34e-04 | eğitim 2.8657 | doğrulama 3.3275 (ppl   27.87) |  271.3 bin token/s
adım   300 | lr 3.55e-04 | eğitim 2.8013 | doğrulama 3.2952 (ppl   26.98) |  271.5 bin token/s
adım   325 | lr 2.83e-04 | eğitim 2.7425 | doğrulama 3.2828 (ppl   26.65) |  271.1 bin token/s
adım   350 | lr 2.20e-04 | eğitim 2.7038 | doğrulama 3.2829 (ppl   26.65) |  268.9 bin token/s
adım   375 | lr 1.69e-04 | eğitim 2.6653 | doğrulama 3.2872 (ppl   26.77) |  269.3 bin token/s
adım   400 | lr 1.31e-04 | eğitim 2.6243 | doğrulama 3.2961 (ppl   27.01) |  269.9 bin token/s
adım   425 | lr 1.08e-04 | eğitim 2.6053 | doğrulama 3.2878 (ppl   26.78) |  269.9 bin token/s
adım   450 | lr 1.00e-04 | eğitim 2.5916 | doğrulama 3.2855 (ppl   26.72) |  269.8 bin token/s
   örnek: ROMEO: | I could heard the cause, and let him go. |  | TYBALT: | He's a very very wonder: here comes forth my s
```

- **Bölüm 11:** 450 adım, adım başına 32×2×256 = 16 384 token, toplam 7 372 800 token (eğitim kümesinin 17,9 katı). Doğrulama kaybı 6,99'dan (≈ ln *V*) 3,28'e iner. Adım 0'daki örnek rastgele id'lerdir (geçersiz UTF-8 baytları `�` olarak görünür); adım 100'de sahne biçimi (büyük harfli konuşmacı adı, iki nokta, satırlar) oluşur; adım 450'de konuşmacı adı ve konuşma yapısı tutarlıdır, anlam tutarlı değildir. Eğitim kaybı satırları aralık ortalamasıdır; ilk satır `nan` (henüz adım yok).

```
=== 12. Sonuç: kayıp, perplexity, bit/bayt ===
tekdüze:  kayıp 6.9315, perplexity 1024
unigram (eğitim sayımı, +1 yumuşatma): doğrulama kayıp 5.7090, perplexity 301.55
GPT en iyi doğrulama kaybı: 3.2828 (adım 325), perplexity 26.65
bit/bayt: 2.0984 (token başına 2.257 bayt)
son adım 450: eğitim kaybı 2.5916, doğrulama kaybı 3.2855 -> aradaki fark 0.6938
eğitim: 7,372,800 token, 27.3 s, 269.8 bin token/s, tepe bellek 1.36 GiB
token başına eğitim FLOP'u (3 x ileri, yoğun dikkat): 73,138,176; erişilen 19.7 TFLOP/s
eğitim verisi 17.9 kez görüldü (epoch); parametre/token oranı 1.494
kayıt tutarlı: en iyi doğrulama <= unigram: 1 = 1 GEÇTİ
kaydedildi: 0008_gpt.pt (43.5 MiB); yeniden yüklenen modelin doğrulama kaybı 3.2828

=== 13. Dropout ablasyonu: aynı ayar, dropout 0,0 ile ===
dropout 0.2: en iyi doğrulama 3.2828 (adım 325); son adım eğitim 2.5916, doğrulama 3.2855; fark +0.6938
dropout 0.0: en iyi doğrulama 3.3555 (adım 200); son adım eğitim 1.3230, doğrulama 3.9275; fark +2.6046
```

- **Bölüm 12:** en iyi doğrulama kaybı 3,2828 (adım 325), perplexity 26,65; tekdüze 1024, unigram 301,55. 2,098 bit/bayt. Erişilen 19,7 TFLOP/s (3 × ileri sayımıyla). Parametre/token oranı 1,49: model, kendisinden çok daha az token görmüş (Ders 0010'da hesap-optimal oran kabaca 20 token/parametredir).
- **Bölüm 13:** dropout 0,0 ile aynı ayarda eğitim kaybı 1,32'ye iner ama doğrulama kaybı adım 200'de 3,3555'e ulaşıp 3,9275'e yükselir: ezber. Dropout 0,2'de fark 0,69 ve doğrulama kaybı yatay gider. Veri 411 bin token olduğundan iki durumda da model veriyi ezberlemeye yatkındır; dropout yalnız geciktirir. Gerçek çözüm daha çok veridir (Ders 0009).

```
=== 14. Üretim: nedensellik, örnek, KV önbelleksiz maliyet ===
gelecek token değişince 0-39. konum logit farkı: 0.00e+00 (eşik 1e-05) GEÇTİ
41. konumdan sonra fark (değişmeli): 13.886
--- örnek (sıcaklık 0,8, top-k 40, 120 token) ---
ROMEO: | We are far off withinstrous treason; | And thou shalt prove a lightning and avoided liberty. |  | ROMEO: | Amen, my cousin, and fight in English night, | As we can cursed in love-runken windows. | God for thy kind banishments and church'd, | Devouring fortunes of sleep and fix'd
--- üretim maliyeti: 1 token'lık istemden n token, B=1, önek her adımda yeniden hesaplanır ---
n=  32: süre  0.227 s ( 7.08 ms/token); toplam FLOP      11.73 GFLOP; FLOP/n   0.367 GFLOP/token
n=  64: süre  0.511 s ( 7.98 ms/token); toplam FLOP      46.63 GFLOP; FLOP/n   0.729 GFLOP/token
n= 128: süre  1.015 s ( 7.93 ms/token); toplam FLOP     188.32 GFLOP; FLOP/n   1.471 GFLOP/token
n= 256: süre  2.000 s ( 7.81 ms/token); toplam FLOP     776.22 GFLOP; FLOP/n   3.032 GFLOP/token
n= 512: süre  3.133 s ( 6.12 ms/token); toplam FLOP    3305.38 GFLOP; FLOP/n   6.456 GFLOP/token
B=64, n=  64: süre  0.506 s; toplam    2.98 TFLOP; erişilen   5.9 TFLOP/s
B=64, n= 128: süre  1.326 s; toplam   12.05 TFLOP; erişilen   9.1 TFLOP/s
B=64, n= 256: süre  4.668 s; toplam   49.68 TFLOP; erişilen  10.6 TFLOP/s
B=64, n 2 katına çıkınca süre oranı: 2.62, 3.52
n 2 katına çıkınca FLOP oranı: 3.97, 4.04, 4.12, 4.26  (n^2 için 4, n^3 için 8)
n 2 katına çıkınca süre oranı : 2.25, 1.99, 1.97, 1.57
FlopCounterMode = formül, T=64: 1,447,034,880 = 1,447,034,880 GEÇTİ
FlopCounterMode = formül, T=256: 6,241,124,352 = 6,241,124,352 GEÇTİ
KV önbellekli teorik toplam (Ders 0013 konusu), n=512: 12.5 GFLOP; önbelleksize oran 264.8

tepe GPU belleği: 1.48 GiB
```

- **Bölüm 14:** gelecekteki token'lar değişince önceki konumların logit'i hiç değişmez (fark 0): nedensellik. Örnek metin biçim olarak sahne yazısıdır; anlamı tutarsızdır, bu 11 milyon parametre ve 0,4 milyon token ile beklenir. FLOP oranı *n* iki katına çıkınca 3,97; 4,04; 4,12; 4,26: önce *n*², sonra *n*³ terimi payını artırır. Formül *T* = 64 ve *T* = 256 için `FlopCounterMode` sayımıyla birebir eşit. **Süre FLOP'u izlemez:** *B* = 1'de adım başına 6-8 ms sabit gider (GPU çekirdek başlatma gecikmesi iş yükünden büyük); *n* = 32 → 512 FLOP 282 kat artar, süre 13,8 kat. *B* = 64'te süre oranları 2,62 ve 3,52: iş yükü büyüdükçe *n*² eğilimine yaklaşır. Önbellek (Ders 0013) FLOP'u 265 kat azaltır.

![Eğitim ve doğrulama kaybı; öğrenme oranı çizelgesi](gorsel/k2-sek-03.png)

*Şekil 3. Sol: eğitim (mavi) ve doğrulama (kırmızı) kaybı; kesik çizgi ln *V* = 6,93; siyah nokta en iyi doğrulama kaybı (3,283, adım 325). Eğitim kaybı doğrulamanın altına iner: aradaki 0,69 nat, 17,9 epoch'un bedelidir. Sağ: warmup (30 adım) ve kosinüs çizelgesi.*

![KV önbelleksiz üretimin FLOP ve süre eğrileri](gorsel/k2-sek-04.png)

*Şekil 4. Sol: KV önbelleksiz üretimin toplam FLOP'u *n* ile (log-log); eğri önce *n*² eğimine yapışık, sonra *n*³'e doğru kıvrılır. Sağ: ölçülen süre. *B* = 1 (kırmızı) doğrusala yakın: GPU çekirdek başlatmayla sınırlı. *B* = 64 (mavi) FLOP eğrisine doğru dikleşir.*

![Eğitim döngüsü](gorsel/k2-sek-05.png)

*Şekil 5. Eğitim döngüsü. İki mikro-batch gradyanı toplar (her biri 1/*k* ile ölçeklenmiş), sonra tek bir kırpma ve tek bir AdamW güncellemesi yapılır. Öğrenme oranı güncellemeden önce her adım yeniden atanır.*

### Sık yapılan hatalar

**Hata 1: İlk kaybı denetlememek.** Belirti: kayıp yüzlerce nattan başlar ya da eğri çok geç düşer. Neden: bağlı gömme *N*(0, 1) ile bırakılmış, LM başı ya da gömme yanlış ölçekli. Bu derste ölçüldü: 357,49 (bağlı, varsayılan) ve 7,01 (GPT-2 ilklendirmesi). Düzeltme: eğitimden önce ln *V* + *σ*²/2 ile karşılaştır; ölçülen kayıp bu beklentiden 0,1'den fazla sapıyorsa dur.

**Hata 2: Hedefi kaydırmamak (ya da yanlış kaydırmak).** Belirti: kayıp birkaç adımda sıfıra yakın düşer ve üretim anlamsızdır. Neden: `y = x` ise *t*. konumun hedefi girdide *t*. konumdadır; model kendi girdisini kopyalar. Düzeltme: `y[:, :-1] == x[:, 1:]` ve son pencerenin sınırı *j* ≤ len − *T* − 1 denetle (bölüm 2). Tek batch ezberleme testi bunu yakalamaz; sızıntı testi gerekir: gelecek token'ları değiştir, önceki logit'ler değişmemeli (bölüm 14).

**Hata 3: Gradyan biriktirmede 1/k çarpanını atmak.** Belirti: etkin gradyan *k* kat büyür; norm kırpma sürekli devrededir ve ayarladığın öğrenme oranı ve kırpma eşiği anlamını yitirir. Bu derste ölçüldü: gradyan normu tam 4 kat. Neden: `loss.backward()` `.grad`'a toplar. Düzeltme: `(loss / k).backward()`. Değişken uzunluklu batch'te 1/*k* yetmez; token sayısıyla ağırlıkla.

**Hata 4: Ağırlık sönümünü her parametreye uygulamak.** Belirti: RMSNorm kazançları 1'den uzaklaşamaz, eğitim yavaşlar. Neden: `AdamW(model.parameters(), weight_decay=0.1)` tek grup kurar. Düzeltme: iki grup (bu derste 31 sönümlü, 13 sönümsüz tensör). Kural tensörün boyutuna bakar: iki ve üzeri boyutlular sönümlenir, bir boyutlular sönümlenmez.

**Hata 5: Son kontrol noktasını kaydetmek.** Belirti: kayıp eğrisi güzel, doğrulama kaybı yükseliyor ve kaydedilen model üretimde kötü. Neden: veri küçük ve model büyükse (17,9 epoch, dropout yok) doğrulama kaybı adım 200'de en düşüğe ulaşıp 3,36'dan 3,93'e çıkar. Düzeltme: doğrulama kaybını izle, en iyi durumu sakla (bu derste `0008_gpt.pt` en iyi adımı taşır); kalıcı çözüm daha çok veri ve regularizasyondur.

**Hata 6: Üretim süresinden FLOP sonucu çıkarmak ve tersi.** Belirti: "kareseldir" diye hesapladığın maliyet küçük batch'te doğrusal görünür. Neden: *B* = 1 ve küçük modelde GPU çekirdek başlatma gecikmesi baskındır (6-8 ms/adım). Düzeltme: iki ölçüyü ayrı yaz: FLOP (formül, `FlopCounterMode` ile doğrulanır) ve süre (ölçülür); önbelleksiz maliyeti batch büyütüp yeniden ölç.

**Hata 7: torch.compile hızını denemeden vaat etmek.** Belirti: Windows'ta `TritonMissing`. Neden: inductor triton ister. Düzeltme: ortam sınırını yaz; bu derste derleme ölçülmedi. `aot_eager` doğruluğu denetler, hız vermez.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Bağlı gömmeli bir GPT'yi `nn.Embedding` varsayılanıyla (*N*(0, 1), *d* = 384) bıraktın. İlk kayıp ln *V*'nin yüzlerce nat üstünde. Neden?

a) Softmax *V* büyükken taşar

b) Dikkat skorları √*d* ile bölünmediği için

c) Son normdan sonra *x̂* gömmeyle hizalıdır; token'ın kendi logit'i yaklaşık *d* olur ve hedef çoğunlukla kendisi değildir

d) Çapraz entropi hedefin ağırlığını ikiye katlar

**Soru 2.** *M* = 24 bloklu bir GPT için GPT-2 ilklendirmesinde `W_O` ve *W*₂ ağırlıklarının standart sapması nedir (taban std 0,02)?

a) 0,02

b) 0,02/√(48) = 0,002887

c) 0,02/√(24) = 0,004082

d) 0,02/48 = 0,000417

**Soru 3.** Eğitim kümesi 411 158 token. Adım başına 32×2×256 token, 450 adım. Eğitim kümesi kaç kez (epoch) görülür?

a) yaklaşık 17,9

b) yaklaşık 8,96

c) yaklaşık 1,8

d) yaklaşık 35,9

**Soru 4.** Model A: 3,28 nat/token, 2,257 bayt/token. Model B (daha geniş sözlük): 4,10 nat/token, 3,0 bayt/token. Hangisi dil modeli olarak daha iyidir?

a) A; çünkü token başına kaybı daha düşük

b) İkisi eşit

c) A; çünkü bayt/token oranı küçük

d) B; bayt başına 1,97 bit, A'nın 2,10 bitinden düşük

**Soru 5.** KV önbelleksiz üretimde *n* iki katına çıkıyor. Bu 11 milyon parametreli modelde *n* = 64-512 aralığında toplam FLOP yaklaşık kaç kat artar?

a) 2 kat

b) 4 ile 8 arasında; ölçülen 3,97-4,26, *n*³ terimi büyüdükçe 8'e yaklaşır

c) tam 8 kat

d) 2 ile 4 arasında; süre FLOP'u doğrusal izler

### Kendin yap

1. **Parametre sayımı.** *V* = 1024, *d* = 512, *h* = 8, *M* = 8, SwiGLU `d_ff = ⌈8d/3⌉`, bağlı baş. Toplam parametreyi kâğıtta bul, sonra `GPT(1024, 512, 8, 8)` ile `numel` karşılaştır. **Cevap:** `d_ff = ⌈1365,33⌉ = 1366`. Blok: 4*d*² = 1 048 576; `3 d d_ff = 3·512·1366 = 2 098 176`; 2*d* = 1024; toplam 3 147 776. Sekiz blok 25 182 208. +*Vd* = 524 288 ve son norm 512: 25 707 008. `numel` aynı sayıyı verir (bu derste çalıştırıldı).
2. **Çizelge.** *η*ₘₐₓ = 6×10⁻⁴, *η*ₘᵢₙ = 6×10⁻⁵, *w* = 100, *S* = 1100. Adım 600 ve adım 350'de *η*'yı hesapla. **Cevap:** Adım 600: *o* = 500/1000 = 0,5; *η* = (6×10⁻⁴ + 6×10⁻⁵)/2 = 3,3×10⁻⁴. Adım 350: *o* = 250/1000 = 0,25; (1/2)(1 + cos(*π*/4)) = 0,853553; *η* = 6×10⁻⁵ + 0,853553·5,4×10⁻⁴ = 5,2092×10⁻⁴.
3. **Hesap bütçesi.** Bu GPT'yi 10¹⁰ token ile eğitmek istiyorsun. Tam sayımla (73 138 176 FLOP/token) ve 6*P* kuralıyla toplam FLOP'u bul. Erişilen 19,7 TFLOP/s ile kaç saat sürer? **Cevap:** Tam sayım: 7,3138×10¹⁷ FLOP. 6*P*: 66 090 240·10¹⁰ = 6,609×10¹⁷ (%9,6 az; fark dikkat terimi ile normlar). Süre: 7,3138×10¹⁷/19,7×10¹² = 37 125 s ≈ 10,3 saat. Parametre/token oranı 1,1×10⁻³: model bu veriyle "veri açlığı" değil, "parametre açlığı" tarafında. Ders 0010'da hesap-optimal dengeyi türeteceğiz.

**Medium yazısı fikri.** Başlık: "11 milyon parametreli bir GPT'yi dakikalar içinde eğitmek ve ilk kaybın bize söylediği". Üç şekil: (1) Şekil 1 gibi mimari çizimi, (2) bağlı gömmede ilk kaybın 357 ile 7,01 oluşunun iki çubuğu, (3) Şekil 3'teki eğitim ve doğrulama eğrileri ve dropout ablasyonu.

## Cevaplar

### Konu 1: Transformer bloğunun tamamı

#### Önce hatırla

**Soru 1.** Dört matris vardır: `W_Q, W_K, W_V, W_O`. Her biri *d*×*d*'dir. Toplam 4*d*². *h* başlık, *d* sütunu *h* parçaya böler (*d*ₕ = *d*/*h*); sütun sayısı değişmez. Bu derste bloğun dikkat payı olarak bu 4*d*²'yi kullanacağız.

**Soru 2.** Skor ⟨*R*ₘ*q*, *R*ₙ*k*⟩ = *q*ᵀ*R*ₘᵀ*R*ₙ*k* = *q*ᵀ*R*ₙ₋ₘ*k*'dir; yalnız farka *n* − *m* bağlıdır. Konum bilgisi skorda gerekir; *V* skora girmez. Her konuma *p* eklenince fark aynı kalır; skorlar ve çıktı değişmez. Bu derste bunu bütün blok için sayısal doğrulayacağız.

**Soru 3.** RMSNorm(*x*) = *x*/RMS(*x*)⊙*g*, RMS(*x*) = √((1/*d*) Σᵢ *x*ᵢ² + *ε*). Ortalama çıkarılmaz; yalnız kazanç *g* öğrenilir. Post-norm: *x* ← Norm(*x* + *F*(*x*)). Pre-norm: *x* ← *x* + *F*(Norm(*x*)). İkisinin gradyan davranışı o derste anlatıldı; burada yeniden anlatılmaz.

#### Kendini sına

**Soru 1: b)** Doğru: `3 d d_ff = 8d^2 ⇒ d_ff = 8/3·1536 = 4096`. 6144 seçersen FFN 12*d*² olur (%50 fazla). 3072 ve 2048 parametreyi azaltır.

**Soru 2: c)** Doğru: dikkat 4*d*² + FFN 8*d*² = 12*d*² = 12 582 912; normlar yalnız 2*d* = 2048 ekler. 4*d*² yalnız dikkattir, 8*d*² yalnız FFN'dir.

**Soru 3: a)** Doğru: tasarruf bir tablo, *Vd* = 131 072 000. Çıkış başında *x̂E*ᵀ çarpımı yine yapılır: 2*dV* FLOP / token. Bağlama belleği azaltır, hesabı azaltmaz.

**Soru 4: d)** Doğru: 4*MTd* = 24*Md*² ⇒ *T* = 6*d* = 24 576. *T* = 12*d*, Kaplan'ın yarıya inmiş nedensel sayımında (2*MTd*) eşitlik noktasıdır.

**Soru 5: b)** Doğru: bütün uzmanlar bellekte durur: 8*P*ₑ. Token başına yalnız 2 uzman çalışır; her parametre 2 FLOP: 2·2*P*ₑ = 4*P*ₑ.

### Konu 2: Sıfırdan GPT: model ve eğitim

#### Önce hatırla

**Soru 1.** AdamW adımı *θ* ← *θ* − *η*(*m̂*/(√(*v̂*) + *ε*) + *λθ*)'dır. Sönüm terimi √(*v̂*)'ye bölünmez; her ağırlık aynı oranda (*ηλ*) küçülür. Gradyana eklenseydi uyarlamalı ölçekle bölünür ve etkisi parametreden parametreye değişirdi. Warmup: ilk adımlarda *v̂* birkaç örnekten kestirilir ve gürültülüdür; küçük öğrenme oranıyla başlamak ilk güncellemelerin bozucu olmasını önler.

**Soru 2.** Dikkatin çıkış izdüşümü `W_O` ve SwiGLU'nun aşağı izdüşümü *W*₂. Her alt katman akışı RMSNorm ile *okur*, sonucu akışa *ekler*. Akışın kendisi hiçbir yerde normalleştirilmez; bu yüzden son bloktan sonra bir son norm gerekir. Bu derste ilklendirme ölçeği tam bu iki matrise uygulanacak.

**Soru 3.** PPL = exp(−(1/*N*) Σ ln *p*); token başına ortalama negatif log-olasılığın üstelidir. Paydadaki *N* token sayısıdır. Sözlüğü büyük olan tokenizer metni daha az token'a böler; token başına kayıp yükselir ama bayt başına kayıp aynı kalabilir. Karşılaştırma için kaybı bayta çevirmek gerekir (Ders 0002'deki bayt/token oranı). Bu derste bunu hesaplayacağız.

#### Kendini sına

**Soru 1: c)** Doğru: akış ≈ *E*ₜₒₖ, *x̂* = *E*ₜₒₖ/*s*, kendi logit'i ‖*E*‖²/*s* = *d* *s* = 384. GPT-2 ilklendirmesinde (*s* = 0,02) bu değer küçülür. Softmax kararlı hesaplanır, taşmaz; dikkat ölçeği bu logit'e girmez.

**Soru 2: b)** Doğru: her blokta iki artık dal olduğundan *N* = 2*M* = 48 ve ölçek 1/√(48). 1/√(24) yalnız blok sayar. Varyans *c*² ile ölçeklenir; *c* = 1/48 fazla küçültür.

**Soru 3: a)** Doğru: 450·16 384 = 7 372 800; 7 372 800/411 158 = 17,93. 8,96 birikimi (×2) unutur; 35,9 iki kat sayar.

**Soru 4: d)** Doğru: bpb = *L*/(*r* ln 2). A: 3,28/(2,257·0,6931) = 2,097. B: 4,10/(3,0·0,6931) = 1,972. Token başına kayıp farklı tokenizer'larda karşılaştırılamaz.

**Soru 5: b)** Doğru: (*N* + *dV*)*n*² + (4/3)*Md* *n*³; ilk terim 4 kat, ikincisi 8 kat artar. Bu modelde ilk terim baskındır. Ölçülen *süre* küçük batch'te daha yavaş artar (çekirdek başlatma baskın), ama bu FLOP'un değişmediğini göstermez.

## Ders özeti

- Blok = dikkat + FFN, her biri artık bağlantıyla. Blok başına parametre yaklaşık 12*d*²'dir. GPT-2 small (*M* = 12, *d* = 768, *V* = 50257, *T* = 1024) toplam 124 439 808 parametre taşır; token başına ileri geçiş 284 812 800 FLOP'tur. Dikkatin ek terimi 2*N*'nin 0,222 katıdır; küçük modelde çıkış başı dikkatten bile pahalıdır.
- Eğitim kaybı çapraz entropidir; *V* = 4, *T* = 3 örneğinde ortalama 0,696156, perplexity 2,006027 çıkar. Başlangıç kaybı ln *V*'ye yakın olmalıdır: *V* = 1024 için 6,9315 beklenir, GPT-2 ilklendirmesinde 7,0083 beklenir, ölçülen 6,9924'tür. Altı bloklu model 11 015 040 parametredir; 7 372 800 token için eğitim 5,392×10¹⁴ FLOP'tur. Doğrulama kaybı 3,2828 nat/token ise PPL 26,65, 2,098 bit/bayttır.

## Gezinme

- Önceki ders: Derin Öğrenme 7.2 — Dikkat ve konum kodlama (yakında)
- Sonraki ders: Derin Öğrenme 7.4 — Ön eğitim (yakında)
- Aşama dizini: [Derin Öğrenme 7 — Transformer, LLM ve görü-dil modelleri: dizin](https://rose-omer.github.io/ml-yol-haritasi/asama-7/index.html)
- Kod (depo): [https://github.com/rose-omer/ml-yol-haritasi](https://github.com/rose-omer/ml-yol-haritasi)

## Kaynaklar

Kaynak 1: [Vaswani ve ark. — Attention Is All You Need (2017)](https://arxiv.org/abs/1706.03762) — Konu 1: . §3.1 kodlayıcı ve kod çözücü yığınları, post-norm LayerNorm(*x* + Sublayer(*x*)); §3.2.3 çapraz dikkat; §3.3 FFN, denklem 2; §3.4 gömme paylaşımı ve √*d* çarpanı; §5.3 Adam ayarı ve öğrenme oranı çizelgesi, denklem 3; §5.4 artık dropout; Tablo 3 temel model (65M).

Kaynak 2: [Zhang, Sennrich — Root Mean Square Layer Normalization (2019)](https://arxiv.org/abs/1910.07467) — Konu 1: . §4, denklem 4: RMSNorm.

Kaynak 3: [Shazeer — GLU Variants Improve Transformer (2020)](https://arxiv.org/abs/2002.05202) — Konu 1: . Denklem 1-3: FFN, ReLU, GELU, Swish; denklem 4: GLU; denklem 5-6: GLU türevleri ve FFN biçimleri; §2: 2/3 küçültme; §3.1: T5 temel modeli, `d_ff` 3072 → 2048; Tablo 1: log-perplexity.

Kaynak 4: [Kaplan ve ark. — Scaling Laws for Neural Language Models (2020)](https://arxiv.org/abs/2001.08361) — Konu 1: . §2.1, denklem 2.1 (`N ≈ 12 n_(layer) d^2`), denklem 2.2 (`C_(forward) ≈ 2N + 2n_(layer) n_ctx d`), Tablo 1 (işlem başına parametre ve FLOP).

Kaynak 5:  — Konu 1: Radford ve ark. — Language Models are Unsupervised Multitask Learners (GPT-2 raporu, 2019). §2.3: pre-norm yerleşimi ve son LayerNorm; Tablo 2: model boyutları.

Kaynak 6: [Brown ve ark. — Language Models are Few-Shot Learners (GPT-3, 2020)](https://arxiv.org/abs/2005.14165) — Konu 1: . §2.1 ve Tablo 2.1: model boyutları, `d_ff = 4d`. Konu 2: . §2.1 ve Tablo 2.1: GPT-2'deki ilklendirme ve mimari, model boyutları ve öğrenme oranları (GPT-3 Small: 125M, *η* = 6,0×10⁻⁴); Ek B: Adam (*β*₁ = 0,9, *β*₂ = 0,95, *ε* = 10⁻⁸), global norm kırpma 1,0, kosinüs sönümü tepenin %10'una, doğrusal warmup, ağırlık sönümü 0,1.

Kaynak 7:  — Konu 2: Radford ve ark. — Language Models are Unsupervised Multitask Learners (GPT-2 raporu, 2019). §2, denklem 1: dilin koşullu olasılıkların çarpımı olarak yazılması; §2.3: pre-norm yerleşimi, son LayerNorm ve artık katman ağırlıklarının 1/√*N* ile ölçeklenmesi; §3.1: perplexity'nin kanonik birim başına ortalaması; Tablo 2: model boyutları.

Takıldığın adımı yorumlara yaz; ders numarasını ve adımı belirt.
