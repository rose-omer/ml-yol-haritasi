# Derin Öğrenme 7.5 — Çıkarım: kod çözme, KV önbellek, FlashAttention, nicemleme ve vLLM

Derin Öğrenme Türkçe · Aşama 7 · Ders 7.5 · Okuma süresi: yaklaşık 230 dk

**Bu dersin sonunda:**

- Açgözlü, ışın, sıcaklık, top-k, top-p ve min-p kod çözmeyi elle hesaplar; spekülatif kod çözmenin çıktı dağılımını bozmadığını ispatlarsın.
- KV önbelleğin adım maliyetini *O*(*T*²)'den *O*(*T*)'ye indirdiğini gösterir, önbellek belleğini formülle hesaplar, MQA ve GQA'nın bellek kazancını yorumlarsın.
- Çevrimiçi softmax'ın doğruluğunu ispatlar, döşemeli FlashAttention'ı iki bloklu örnekte elle yürütür, HBM erişimini sayarsın.
- Afin nicemlemeyi, RTN'yi, GPTQ'nun Hessian tabanlı düzeltmesini, AWQ'nun kanal ölçeğini ve GGUF biçimini açıklarsın.
- Sürekli batch'i, PagedAttention blok tablosunu, yazınca kopyalamayı ve bellek israfını elle hesaplar, vLLM kullanımını anlarsın.
- RoPE ve KV önbellekli GPT projesini kurar; doğrulama perplexity'sini, bayt başına biti ve önbellekli üretimin hızını ölçersin.

## Bu derste

- Konu 1: Kod çözme ve örnekleme stratejileri
- Konu 2: KV önbellek, MQA ve GQA
- Konu 3: FlashAttention: çevrimiçi softmax ve döşeme
- Konu 4: LLM nicemleme: GPTQ, AWQ, GGUF
- Konu 5: vLLM ve PagedAttention ile sunum
- Konu 6: Proje: RoPE ve KV önbellekli GPT

## Konu 1: Kod çözme ve örnekleme stratejileri

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 0001, 0008).** Doğrulama kaybı 3,0 nat ise perplexity nedir? Token başına ortalama log olasılık kaçtır?

**Soru 2 (Ders 0008).** Eğitimde bütün konumların kaybı tek ileri geçişle hesaplanır. Üretimde neden hâlâ token token ilerleriz?

**Soru 3 (Ders 0003).** softmax(*z* + *c***1**) = softmax(*z*) neden doğrudur?

### Neden gerekli

Dil modeli yalnız bir dağılım verir: `p(· | x_(<t))`. Metni o dağılımdan nasıl seçtiğin sonucu belirler. Üç ayrı sorun var:

- **Ne seçeceğiz?** En olası token'ı almak (açgözlü) tekrar döngüsüne düşer. Tam dağılımdan örneklemek kuyruktan anlamsız token çeker. Kesme yöntemleri ikisi arasında denge kurar.
- **Çıktı biçimi.** Bir uygulama JSON ister. Model "genelde" geçerli JSON verir; "her zaman" vermez. Maskeleme bunu garantiye çevirir.
- **Hız.** Her token bir ileri geçiştir. Küçük bir taslak modelle birkaç token tahmin edip büyük modelle tek geçişte doğrulamak, dağılımı bozmadan geçiş sayısını azaltır.

Sonraki dersler bu döngünün maliyetine iner: Ders 0013 KV önbellek, Ders 0016 vLLM ile sunum. Burada döngünün *ne yaptığını* kuruyoruz; maliyeti sonra düşüreceğiz.

### Sezgi

Her adımda model *V* tane logit verir. Üretim bu logit'leri bir dizi küçük işlemden geçirir:

1. Cezaları uygula (tekrar, frekans, varlık). Logit'i değiştirir.
2. *T*ₛ'e böl. Dağılımı keskinleştirir ya da düzleştirir.
3. Softmax ile olasılığa çevir.
4. Kes: top-k, top-p ya da min-p ile kuyruğu at. Kalanı yeniden ölçekle.
5. Birini çek (ya da en büyüğünü al).

Şekil 1, *V* = 6 küçük bir örnekte üç kesme kuralının hangi token'ları tuttuğunu gösterir. Üçü de aynı şeyi yapar: bir *maske* koyar. Fark, maskenin nasıl bulunduğudur: sabit sayı (top-k), kümülatif kütle (top-p), en olası token'a oran (min-p).

![Altı token'lık dağılımda top-k, top-p ve min-p kesmeleri](gorsel/k1-sek-01.png)

*Şekil 1. *z* = (2, 1, 0,5, 0, −1, −2) logit'lerinin softmax'ı. Mor kesikli çizgi min-p eşiğidir (*ρ* = 0,1): çizginin üstündeki *a*..*d* kalır. Mavi çubuklar min-p ve top-p kümesidir; top-k=3 yalnız *a*, *b*, *c*'yi tutar. Aynı dağılım sivrileşince top-p ve min-p kümeleri küçülür, düzleşince büyür; top-k hep 3 token tutar (Bölüm 4).*

İkinci sezgi hız içindir. Bir iş yerinde stajyer taslak yazar, usta yalnız okur. Usta, staja güvenebildiği yere kadar onaylar; ilk hatada düzeltir ve kendi yazısına geçer. Okumak yazmaktan ucuzdur, çünkü usta bütün taslağı *tek bakışta* (tek ileri geçişle, paralel) kontrol edebilir. Kural öyle kurulmuştur ki sonuç, ustanın baştan yazacağı metinle *aynı olasılıkla* çıkar. Şekil 2 tek bir token için bu kuralı çizer; Şekil 3 bir yinelemenin zamanlamasını.

![Spekülatif örneklemede p ve q çubukları; kabul edilen ve reddedilen kütle](gorsel/k1-sek-02.png)

*Şekil 2. *V* = 4 için *p* = (0,40; 0,40; 0,15; 0,05) ve *q* = (0,20; 0,50; 0,10; 0,20). Her token'da *p* (yeşil) ve *q* (turuncu) yan yana. Koyu yeşil kısım min(*p*, *q*)'dur: taslak token'ı o kütleyle kabul edilir (toplam *β* = 0,75). *p*'nin kabulle karşılanmayan kısmı (*p* − *q*)₊'dır: *a* için 0,20, *c* için 0,05 (toplam 0,25 = 1 − *β*). Ret olunca bu kütleden çekilir.*

![Bir spekülatif yinelemenin zamanlaması](gorsel/k1-sek-03.png)

*Şekil 3. Bir yineleme (*γ* = 4): taslak model dört token'ı seri önerir (her adım *cT*); hedef model önek ve dört öneriyi tek geçişte işler, beş dağılımı birden verir (*T*). Sonuç *n* + 1 token'dır; *n* kabul edilen öneri sayısıdır. Süre *T*(*cγ* + 1) (Bölüm 8.5).*

### Matematik: adım adım

Kaynaklar: Holtzman ve ark., *The Curious Case of Neural Text Degeneration* (1904.09751; denklem numaraları makalenin); Leviathan ve ark., *Fast Inference from Transformers via Speculative Decoding* (2211.17192). Min-p ve tekrar/frekans/varlık cezaları bu iki makalede yoktur; kaynak notunda da bulunmaz. Onları yaygın kütüphane tanımlarıyla, açıkça işaretleyerek veriyoruz. Gösterim: model uzunluğu *T*, sıcaklık *T*ₛ, sözlük *V*.

#### Bölüm 1. Otoregresif üretim ve durma koşulları

![Türetme kartı: Bölüm 1. Otoregresif üretim ve durma koşulları](gorsel/k1-tur-01.png)

*Türetme kartı: Bölüm 1. Otoregresif üretim ve durma koşulları (adımlar numaralı).*

#### Bölüm 2. Açgözlü ve ışın araması

**Açgözlü.** *x*ₜ₊₁ = arg maxᵥ *p*ₜ(*v*). Her adımda en olası token'ı alır; toplamda en olası diziyi bulmayı garanti etmez. Örnek: ilk adımda *P*(*a*) = 0,5, *P*(*b*) = 0,4, *P*(*c*) = 0,1. *a*'dan sonra olasılık 5 token'a eşit dağılır (her biri 0,2); *b*'den sonra *d* 0,9 alır. Açgözlü *a*'yı seçer ve en iyi iki adımlı dizisi 0,5×0,2 = 0,10 olur. *b* *d* dizisi 0,4×0,9 = 0,36'dır.

**Tekrar döngüsü.** Holtzman ve ark. (Şekil 4) bir ifadenin olasılığının her tekrarda arttığını gösterir: aynı ifade ne kadar çok geçtiyse bir kez daha gelme olasılığı o kadar yükselir. Açgözlü kural bu pozitif geri beslemeyi hiç kırmaz, çünkü rastgelelik yoktur. Bir kez *A* *B* *A* kalıbına girince model aynı bağlamı yeniden görür ve aynı token'ı verir. Bu, tam bağlamlı bir model için kesin bir periyodiklik teoremi değildir; gözlemdir. Ölçüt olarak iki sayı kullanırız: *distinct-n* (benzersiz n-gram oranı) ve *tekrar-3gram* (daha önce görülmüş 3-gram'ların oranı).

**Işın araması (beam search).** Genişlik *b*. Algoritma:

![Türetme kartı: Bölüm 2. Açgözlü ve ışın araması](gorsel/k1-tur-02.png)

*Türetme kartı: Bölüm 2. Açgözlü ve ışın araması (adımlar numaralı).*

*b* = 1 açgözlüdür. Maliyet *b* kat artar (her adımda *b* dizi için ileri geçiş).

**Uzunluk normalizasyonu.** Her ln *p* ≤ 0 olduğundan *S* dizi uzadıkça azalır: normalizasyonsuz (*α* = 0) kısa diziler kayırılır. *α* = 1 ortalama token log olasılığını (−lnperplexity) kullanır; uzun diziler dezavantajını kaybeder. Bu form kaynak notunda yoktur; *α*'lı biçim yaygın uygulamadır. Elle örnek 2 ikisini sayıyla gösterir.

**Açık uçlu üretimde zayıflık.** Çeviri ve özetleme gibi çıktının girdiyle dar sınırlandığı görevlerde ışın iyi çalışır (1904.09751, §2.1). Açık uçlu üretimde Holtzman ve ark. şunu bulur: ışın metni, insan metninden çok daha az şaşırtıcıdır (yüksek olasılık, Şekil 6) ve genişlik arttıkça tekrara düşer (Şekil 3, Şekil 10). Sebep: insan metni model olasılığının tepe noktasında yaşamaz; düşük olasılıklı seçimler içerir. "En olası dizi" ile "iyi metin" aynı şey değildir.

#### Bölüm 3. Sıcaklık

![Türetme kartı: Bölüm 3. Sıcaklık](gorsel/k1-tur-03.png)

*Türetme kartı: Bölüm 3. Sıcaklık (adımlar numaralı).*

#### Bölüm 4. Kesme: top-k, top-p, min-p

Hepsi aynı kalıptır: maske *m* ∈ {0, 1}ⱽ seç,

![Formül: p'_i = \frac{m_i\,p_i}{\sum_j m_j p_j}.](gorsel/k1-form-01.png)

Fark maskenin tanımındadır. `p^(kütle) = Σ_j m_j p_j` tutulan kütledir.

![Türetme kartı: Bölüm 4. Kesme: top-k, top-p, min-p](gorsel/k1-tur-04.png)

*Türetme kartı: Bölüm 4. Kesme: top-k, top-p, min-p (adımlar numaralı).*

#### Bölüm 5. Tekrar, frekans ve varlık cezası (kaynak notunda yok)

![Türetme kartı: Bölüm 5. Tekrar, frekans ve varlık cezası (kaynak notunda yok)](gorsel/k1-tur-05.png)

*Türetme kartı: Bölüm 5. Tekrar, frekans ve varlık cezası (kaynak notunda yok) (adımlar numaralı).*

#### Bölüm 6. Sınırlı (constrained) kod çözme

![Türetme kartı: Bölüm 6. Sınırlı (constrained) kod çözme](gorsel/k1-tur-06.png)

*Türetme kartı: Bölüm 6. Sınırlı (constrained) kod çözme (adımlar numaralı).*

#### Bölüm 7. Dizi log olasılığı ile yanıt puanlama

![Türetme kartı: Bölüm 7. Dizi log olasılığı ile yanıt puanlama](gorsel/k1-tur-07.png)

*Türetme kartı: Bölüm 7. Dizi log olasılığı ile yanıt puanlama (adımlar numaralı).*

#### Bölüm 8. Spekülatif kod çözme (2211.17192)

**8.1 Algoritma.** Hedef model *M*ₚ (dağılım *p*), taslak model `M_q` (dağılım *q*), taslak uzunluğu *γ*. Makale §2.2: top-k, nucleus, sıcaklık gibi her yöntem "ayarlanmış dağılıma" çevrilir; *p* ve *q* bu ayarlanmış dağılımlardır. Açgözlü, one-hot dağılımdır. Algoritma 1 (§2.3):

![Türetme kartı: Bölüm 8. Spekülatif kod çözme (2211.17192)](gorsel/k1-tur-08.png)

*Türetme kartı: Bölüm 8. Spekülatif kod çözme (2211.17192) (adımlar numaralı).*

Her yineleme en az 1 token üretir; seri hedef çağrısı sayısı sade yöntemden hiçbir zaman fazla olmaz.

**8.2 Çıktı dağılımının hedefinkiyle aynı olduğunun ispatı** (Ek A.1). Tek konum için *x*′ ∈ *V* sabit.

![Türetme kartı: Bölüm 8. Spekülatif kod çözme (2211.17192)](gorsel/k1-tur-09.png)

*Türetme kartı: Bölüm 8. Spekülatif kod çözme (2211.17192) (adımlar numaralı).*

**8.3 Kabul oranı.** Tanım 3.2: `D_LK (p, q) = Σ_x|p(x) − M(x)|`, *M* = (*p* + *q*)/2. Lemma 3.3: |*p* − *M*| = |*p* − *q*|/2 olduğundan `D_LK = (1/2) Σ |p − q|`. |*p* − *q*| = *p* + *q* − 2 min(*p*, *q*) yerine koy: `D_LK = (1/2)(2 − 2 Σ min(p, q)) = 1 − Σ_x min(p, q)`. Bu toplam varyasyon uzaklığıdır. Teorem 3.5: `β = 1 − D_LK`. Corollary 3.6: α = 𝔼[β] = 𝔼[min(p,q)]; *α* taslağın hedefe ne kadar benzediğini ölçer.

**8.4 Yineleme başına token sayısı.** *β*'ların bağımsız ve aynı dağılımlı (i.i.d.) olduğunu varsay (makale: yaklaşık varsayım). *P*(*n* ≥ *k*) = *α*ᵏ, *k* = 0..*γ*. Üretilen token sayısı *n* + 1. Beklenti:

![Formül: \mathbb E[n+1] = 1 + \sum_{k=1}^{\gamma} P(n\ge k) = \sum_{k=0}^{\gamma}\alpha^k = \frac{1-\alpha^{\gamma+1}}{1-\alpha}. \tag{1}](gorsel/k1-form-02.png)

Uç durumlar: *α* → 0 ise 1; *α* → 1 ise *γ* + 1; *γ* → ∞ ise 1/(1 − *α*).

**8.5 Duvar saati.** Maliyet katsayısı `c = T_q/T_p` (Tanım 3.7). Bir yineleme *T* *cγ* (taslak) +*T* (hedef) sürer ve ortalama (1) kadar token üretir. Token başına maliyet `T (cγ + 1)(1 − α)/(1 − α^(γ+1))`; sade yöntemde *T*. Oran (Teorem 3.8):

![Formül: \text{hızlanma} = \frac{1-\alpha^{\gamma+1}}{(1-\alpha)(\gamma c + 1)}.](gorsel/k1-form-03.png)

*γ* = 1 için (1 + *α*)/(1 + *c*); bu 1'den büyük iff *α* > *c* (Corollary 3.9). Varsayım: *γ* + 1 hedef değerlendirmesi, bir tanesinden daha uzun sürmeden paralel koşar. Decode bellek bant genişliği sınırlı olduğu için bu yaklaşık doğrudur (Ders 0013).

**8.6 İşlem artışı.** Teorem 3.11: toplam işlem sayısı `(1 − α)(γĉ + γ + 1)/(1 − α^(γ+1))` kat artar (*ĉ*: taslak ve hedefin işlem oranı). Spekülatif kod çözme gecikmeyi işlemle satın alır; reddedilen öneriler için harcanan işlem boşa gider.

**8.7 Sıfır sıcaklık.** *p* ve *q* one-hot ise min(1, *p*/*q*) ∈ {0, 1}: öneri yalnız iki modelin en büyük token'ı aynıysa kabul edilir. Çıktı, hedef modelin açgözlü çıktısıyla özdeştir.

### Elle örnek

#### Örnek 1: *V* = 6, sıcaklık ve üç kesme

*z* = (2; 1; 0,5; 0; −1; −2), token adları *a*..*f*.

- exp(*z*) = (7,3891; 2,7183; 1,6487; 1,0000; 0,3679; 0,1353), toplam 13,2593.
- *p* = (0,5573; 0,2050; 0,1243; 0,0754; 0,0277; 0,0102). Entropi 1,2511 nat (en çok ln 6 = 1,7918).
- Birikimli kütle: (0,5573; 0,7623; 0,8866; 0,9620; 0,9898; 1,0000).
- **top-k=3:** {*a*, *b*, *c*}, kütle 0,8866. Yeni *p*′ = *p*/0,8866 = (0,6285; 0,2312; 0,1402; 0; 0; 0).
- **top-p=0,9:** *c*₃ = 0,8866 < 0,9 olduğundan *d* de girer (*c*₃ < *p* koşulu). *c*₄ = 0,9620 ≥ 0,9. Küme {*a*, *b*, *c*, *d*}, *p*′ = (0,5793; 0,2131; 0,1293; 0,0784; 0; 0). top-p=0,8 ise *c*₂ = 0,7623 < 0,8, *c*₃ = 0,8866 ≥ 0,8: küme {*a*, *b*, *c*}.
- **min-p=0,1:** eşik 0,1×0,5573 = 0,0557. *d* (0,0754) kalır, *e* (0,0277) atılır: {*a*, *b*, *c*, *d*}. min-p=0,15: eşik 0,0836, *d* atılır: {*a*, *b*, *c*}.
- **Sıcaklık.** *T*ₛ = 0,5: *z*/*T*ₛ = (4; 2; 1; 0; −2; −4), *p* = (0,8290; 0,1122; 0,0413; 0,0152; 0,0021; 0,0003), entropi 0,6110. *T*ₛ = 2: *p* = (0,3565; 0,2162; 0,1684; 0,1311; 0,0795; 0,0482), entropi 1,6128. Entropi *T*ₛ ile artıyor: 0,6110 < 1,2511 < 1,6128 < 1,7918.
- **Bağlama göre küme boyutu.** Sivri (*p*ₘₐₓ = 0,9646): top-k=3 → 3 token; top-p=0,9 → 1; min-p=0,1 → 1. Orta (*p*ₘₐₓ = 0,5573): 3, 4, 4. Düz (*p*ₘₐₓ = 0,2109): 3, 6, 6. top-k bağlamı görmez; top-p ve min-p uyum sağlar.

#### Örnek 2: ışın aramasında uzunluk normalizasyonu

Sözlük {*x*, *y*, $}, $ = EOS. Olasılıklar yalnız son token'a bağlı: başlangıçta (*x*, *y*, $) = (0,5; 0,4; 0,1); *x*'ten sonra (0,2; 0,2; 0,6); *y*'den sonra (0,1; 0,85; 0,05). 4 içerik token'ından sonra EOS zorunlu.

- Dizi *x*$: 0,5×0,6 = 0,30; uzunluk 2 (EOS dahil); ln 0,30 = −1,204; *α* = 1 puanı −0,602.
- Dizi *yyyy*$: 0,4×0,85³ = 0,4×0,614125 = 0,2457; uzunluk 5; ln = −1,404; puan −0,281.
- *α* = 0: *x*$ kazanır (0,30 > 0,2457). *α* = 1: *yyyy*$ kazanır (−0,281 > −0,602).
- ***b* = 2 izi.** Adım 1: aday *x* 0,5; *y* 0,4; $ 0,1; tut *x*, *y*. Adım 2: *x*$ 0,30; *yy* 0,34; ... en iyi iki: *yy* 0,34 ve *x*$ 0,30; *x*$ biter. Adım 3: *yyy* 0,289; *yyx* 0,034. Adım 4: *yyyy* 0,2457; *yyyx* 0,0289. Adım 5: zorunlu EOS, *yyyy*$ 0,2457 ve *yyyx*$ 0,0289 biter. Biten: *x*$, *yyyy*$, *yyyx*$. *α* = 0 → *x*$; *α* = 1 → *yyyy*$.
- ***b* = 1** (açgözlü): *x*, sonra *x*$. Tek biten *x*$; *α* = 1 ile bile *yyyy*$'yı bulamaz. Genişlik, normalizasyonun işe yaraması için adaylar bulmak zorundadır.

#### Örnek 3: spekülatif örnekleme, *V* = 4 (Şekil 2)

*p* = (0,40; 0,40; 0,15; 0,05), *q* = (0,20; 0,50; 0,10; 0,20).

- min(*p*, *q*) = (0,20; 0,40; 0,10; 0,05); *β* = 0,75; `D_LK = 0,25`.
- min(1, *p*/*q*) = (1; 0,8; 1; 0,25) (*p*/*q* = 2; 0,8; 1,5; 0,25).
- (*p* − *q*)₊ = (0,20; 0; 0,05; 0), toplam 0,25 = 1 − *β*. *p*′ = (0,8; 0; 0,2; 0).
- Kabul kütlesi *q* min(1, *p*/*q*) = (0,20; 0,40; 0,10; 0,05). Ret kütlesi (1 − *β*)*p*′ = 0,25×(0,8; 0; 0,2; 0) = (0,20; 0; 0,05; 0).
- Toplam: (0,40; 0,40; 0,15; 0,05) = *p*. *q*'da 0,20 olan *d*, *p*'de 0,05'e iner: fazlalık reddedilir ve *p*′'de *d* hiç yoktur.
- *γ* = 3, *α* = 0,75 varsayımıyla (1): (1 − 0,75⁴)/0,25 = (1 − 0,3164)/0,25 = 2,7344 token/yineleme. *c* = 0,1 ile hızlanma 2,7344/(3×0,1 + 1) = 2,1034.

#### Örnek 4: maskeleme neden "koşullu örnekleme" değildir

Geçerli yalnız iki dizi var: *ab* ve *cd*. Model: *P*(*a*) = 0,5, *P*(*c*) = 0,1 (kalan 0,4 geçersiz token'larda); *P*(*b* | *a*) = 0,1, *P*(*d* | *c*) = 0,9.

- Geçerli dizi olasılıkları: *P*(*ab*) = 0,05, *P*(*cd*) = 0,09. Geçerlik koşuluyla: *ab*: 0,05/0,14 = 0,357; *cd*: 0,643.
- Token düzeyinde maskeleme: ilk adım *Z* = 0,6; *P*′(*a*) = 0,5/0,6 = 0,833, *P*′(*c*) = 0,167. İkinci adım zorunlu (*b* ya da *d*). Sonuç: *ab*: 0,833, *cd*: 0,167.
- İki dağılım ters yönlü. Maskeleme gelecekteki geçerlik kütlesini (*P*(*b* | *a*) küçük) görmez. Garanti geçerlik, ama dağılım düzeltilmedi.

### Kod: sıfırdan ve doğrulama

Dosya: `asama-7/kod/0012_kod_cozme.py`. Çalıştırma (depo kökünden): `python araclar\gpu_calistir.py asama-7\.venv-gpu\Scripts\python.exe -X utf8 asama-7\kod\0012_kod_cozme.py > asama-7\kod\cikti\0012_cikti.txt`. Tek GPU, tohum sabit, toplam 60 saniye, tepe GPU belleği 0,53 GiB. Hedef model Ders 0008'in kayıtlı GPT'sidir (`0008_gpt.py` içe aktarılır; yeniden yazılmadı); veri ve BPE de Ders 0008 ve 0002'dendir. Kullanılan sürümler: Python 3.12.10, torch 2.15.0+cu132. Bu derste vLLM yoktur; PagedAttention Ders 0016'dadır.

**Önemli kısıt.** Üretim *KV önbelleksiz*: her adımda bütün önek yeniden işlenir (Ders 0013'te önbellek eklenecek). Mutlak hız sayıları bu yüzden düşüktür ve yalnız aynı kurulumun kendi içinde karşılaştırılabilir.

**Yardımcı fonksiyonlar.**

- `isle(logit, T, top_k, top_p, min_p)`: sıcaklık, softmax, üç kesme, yeniden ölçekleme. Sıra Bölüm 4'teki gibi. top-p'de "kendinden önceki kütle < p" koşulunu kullanır.
- `ceza_uygula(logit, gecmis, tekrar, frekans, varlik)`: Bölüm 5'in üç cezası; geçmiş sayımını `scatter_add_` ile yapar.
- `uret(model, ids, n, mod, ...)`: toplu üretim döngüsü; `uret_tek`: üç durma koşuluyla tek dizi.
- `isin_ara(model, ids, n, b)`: ışın araması; her adımda *b*·*V* adaydan *b* en iyiyi tutar. `dizi_logp`: teacher forcing ile token başına log olasılık.
- `spek_adim` ve `spek_uret`: Algoritma 1. `q_fn` ve `p_fn` arayüzü sayesinde aynı kod hem oyuncak tablolarla (NumPy) hem gerçek modellerle çalışır (`model_fn` bağlar).
- `ngram_orani` (distinct-n) ve `tekrar_orani`: tekrar ölçütleri. `hedef_nll`: üretilen metnin hedef model altındaki token başına NLL'i.

**Bölümler.**

1. Kurulum: model, veri, tokenizer. Doğrulama kaybı Ders 0008'in 3,2828'iyle aynı çıkar.
2. Elle örnek 1: *V* = 6; sıcaklık, top-k, top-p, min-p; sivri/orta/düz bağlamda küme boyutu; top-p kümesi kaba kuvvetle bulunan en küçük kümeyle 2000 rastgele dağılımda eşit.
3. Sıcaklık: limitler, *dH*/*dT*ₛ sonlu farkı ile Varₚ(*z*)/*T*ₛ³, *T*ₛ = 200'de birinci derece açılım, gerçek bağlamda entropi ve %99 kütle için token sayısı.
4. Durma koşulları: en çok uzunluk, EOS (deneme token'ı), durma dizesi.
5. Açgözlü ve ışın: oyuncakta kesin en iyi ve *b* = 1, 2, *α* = 0, 1; gerçek modelde 8 istem, 64 token, *b* = 1, 4, 16; *b* = 1'in açgözlüyle eşitliği; ışın puanının teacher forcing toplamıyla eşitliği.
6. 12 yöntemin karşılaştırması: 8 istem × 4 örnek, 96 token.
7. Cezalar: elle örnek.
8. Sınırlı kod çözme: 26 durumlu DFA ile JSON; 200 örnek; kısıtsız taban.
9. Dizi puanlama: toplam ve token başına log olasılık; adım adım ve tek geçiş eşitliği.
10. Spekülatif: taslak modelin eğitimi (10a); oyuncakta kesin ve deneysel doğruluk (10.1), ardışık çok token'lı ortak dağılım (10.2), gerçek modelde histogram ve ki-kare (10.3), Algoritma 1'in gerçek modellerle kabul oranı ve hızı (10.4), üretilen metnin hedef altındaki NLL'i (10.5).

```
def isle(logit, T=1.0, top_k=None, top_p=None, min_p=None):
    """logit (..., V) -> olasılık (..., V). Sıra: sıcaklık, softmax, top-k, top-p, min-p, yeniden normalleştir.
    top-p: azalan sırada, 'kendinden önceki birikimli kütle < p' olan her token kümede (en küçük küme, kütle >= p)."""
    p = torch.softmax(logit.double() / T, dim=-1)
    tut = torch.ones_like(p, dtype=torch.bool)
    sirali, idx = p.sort(dim=-1, descending=True)
    if top_k is not None:
        sira = torch.arange(p.size(-1), device=p.device).expand_as(p)
        tut &= torch.zeros_like(tut).scatter(-1, idx, sira < top_k)
    if top_p is not None:
        onceki = sirali.cumsum(-1) - sirali
        tut &= torch.zeros_like(tut).scatter(-1, idx, onceki < top_p)
    if min_p is not None:
        tut &= p >= min_p * sirali[..., :1]
    p = p * tut
    return p / p.sum(-1, keepdim=True)


def ceza_uygula(logit, gecmis, tekrar=1.0, frekans=0.0, varlik=0.0):
    """logit (B, V); gecmis (B, L) id. frekans: logit - c_f * sayı; varlık: logit - c_p * [sayı > 0];
    tekrar (HF/CTRL tanımı): görülen token için logit > 0 ise / theta, değilse * theta."""
    sayi = torch.zeros_like(logit).scatter_add_(1, gecmis, torch.ones_like(gecmis, dtype=logit.dtype))
    var = (sayi > 0)
    cikti = logit - frekans * sayi - varlik * var.to(logit.dtype)
    if tekrar != 1.0:
        cikti = torch.where(var, torch.where(cikti > 0, cikti / tekrar, cikti * tekrar), cikti)
    return cikti


def uret(model, ids, n, mod="ornekle", T=1.0, top_k=None, top_p=None, min_p=None, ceza=None, gen=None):
    """ids (B, L) -> (B, L+n). KV önbelleksiz (Ders 0013'te eklenir). mod: 'greedy' ya da 'ornekle'."""
    for _ in range(n):
        logit = sonraki_logit(model, ids)
        if ceza:
            logit = ceza_uygula(logit, ids, **ceza)
        if mod == "greedy":
            sonraki = logit.argmax(-1, keepdim=True)
        else:
            sonraki = torch.multinomial(isle(logit, T, top_k, top_p, min_p).float(), 1, generator=gen)
        ids = torch.cat([ids, sonraki], dim=1)
    return ids


def isin_ara(model, ids, n, b):
    """Işın araması, tek istem. ids (1, L). Model EOS bilmez: bütün adaylar aynı uzunlukta biter (n yeni token).
    Döner: (en iyi dizi, toplam log olasılık)."""
    diziler, puan = ids, torch.zeros(1, device=ids.device, dtype=torch.float64)
    for _ in range(n):
        logp = torch.log_softmax(sonraki_logit(model, diziler), -1).double()       # (b', V)
        V = logp.size(-1)
        aday = (puan[:, None] + logp).view(-1)
        puan, idx = aday.topk(min(b, aday.numel()))
        diziler = torch.cat([diziler[idx // V], (idx % V)[:, None]], dim=1)
    en = int(puan.argmax())
    return diziler[en:en + 1], float(puan[en])


def spek_adim(q_fn, p_fn, onek, gamma, rng):
    """Leviathan ve ark. Algoritma 1 (2211.17192 §2.3). q_fn(önek) -> (V,) ; p_fn(önek, tahminler) -> gamma+1 vektör.
    Döner: (yeni token'lar, kabul edilen n, reddedildi mi)."""
    tahmin, qs = [], []
    for _ in range(gamma):
        q = q_fn(onek + tahmin)
        tahmin.append(ornekle_np(q, rng))
        qs.append(q)
    ps = p_fn(onek, tahmin)
    n = gamma
    for i in range(gamma):
        if rng.random() > ps[i][tahmin[i]] / qs[i][tahmin[i]]:        # r_i > p_i(x)/q_i(x): reddet
            n = i
            break
    if n < gamma:
        rez = np.maximum(ps[n] - qs[n], 0.0)
        t = ornekle_np(rez / rez.sum(), rng)
    else:
        t = ornekle_np(ps[gamma], rng)
    return tahmin[:n] + [t], n, n < gamma


def spek_uret(q_fn, p_fn, onek, n_yeni, gamma, rng, sayac=None):
    cikti = list(onek)
    while len(cikti) - len(onek) < n_yeni:
        yeni, n, red = spek_adim(q_fn, p_fn, cikti, gamma, rng)
        cikti += yeni
        if sayac is not None:
            sayac["iter"] += 1
            sayac["token"] += len(yeni)
            sayac["kabul"] += n
            sayac["deneme"] += n + int(red)
    return cikti[:len(onek) + n_yeni]


# --- bolum_kisitli içinden: DFA ve izinli-token tablosu ---
L1, L2 = '{"ad":"', '","n":'
n1, n2, K, D = len(L1), len(L2), 8, 3          # ad en çok K harf, n en çok D rakam
# durumlar: 0..n1-1 L1 ilerleme | n1+i (i=0..K): i harf yazıldı | L2_BAS.. L2 ilerleme | R0+i (i=0..D): i rakam yazıldı | SON
L2_BAS = n1 + K + 1                # L2'nin 1 karakteri eşleşti
R0 = L2_BAS + (n2 - 1)             # L2 tamam, ilk rakam bekler
SON = R0 + D + 1
NS = SON + 1
harf = lambda c: c.isascii() and c.isalpha()  # noqa: E731
rakam = lambda c: c.isascii() and c.isdigit()  # noqa: E731

def gecis(s, c):
    if s < n1:
        return s + 1 if c == L1[s] else -1
    if s <= n1 + K:
        i = s - n1
        if harf(c) and i < K:
            return s + 1
        return L2_BAS if (i >= 1 and c == L2[0]) else -1
    if s < R0:
        return s + 1 if c == L2[s - L2_BAS + 1] else -1
    if s <= R0 + D:
        i = s - R0
        if rakam(c) and i < D and not (i == 0 and c == "0"):     # JSON'da öndeki sıfır yok
            return s + 1
        return SON if (i >= 1 and c == "}") else -1
    return -1

V = g.CFG["V"]
dizgeler = []
for i in range(V):
    try:
        dizgeler.append(tok.decode_bayt([i]).decode("ascii"))
    except UnicodeDecodeError:
        dizgeler.append(None)
nxt = torch.full((NS, V), -1, dtype=torch.long)
for s in range(NS):
    for i, d in enumerate(dizgeler):
        if not d:
            continue
        c_s = s
        for c in d:
            c_s = gecis(c_s, c)
            if c_s < 0:
                break
        nxt[s, i] = c_s
izinli = (nxt >= 0).sum(1)
print(f"durum sayısı {NS}; ASCII token sayısı {sum(d is not None for d in dizgeler)} / {V}")
print(f"izinli token sayısı: başlangıç {int(izinli[0])}; ilk harf {int(izinli[n1])}; harf döngüsü {int(izinli[n1 + 1])}; sekizinci harftan sonra {int(izinli[n1 + K])}; "
      f"ilk rakam {int(izinli[R0])}; rakam döngüsü {int(izinli[R0 + 1])}; üçüncü rakamdan sonra {int(izinli[R0 + D])}")
```

```
=== 1. Kurulum: hedef model (Ders 0008), veri, tokenizer ===
Python 3.12.10, torch 2.15.0+cu132, aygıt NVIDIA GeForce RTX 5070 Ti
hedef model: 11,015,040 parametre, V=1024, bağlam 256; doğrulama kaybı 3.2828
BPE: sözlük 1025, özel token {'<|endoftext|>': 1024}; modelin çıkış boyu 1024 (EOS id 1024 çıkış dışında)

=== 2. Elle örnek: V=6 logit, sıcaklık, top-k, top-p, min-p ===
z = [2.0, 1.0, 0.5, 0.0, -1.0, -2.0]
exp(z) = [7.3891, 2.7183, 1.6487, 1.0000, 0.3679, 0.1353]  toplam 13.2593
p = [0.5573, 0.2050, 0.1243, 0.0754, 0.0277, 0.0102]  (softmax; entropi 1.2511 nat, ln V = 1.7918)
azalan sırada birikimli kütle = [0.5573, 0.7623, 0.8866, 0.9620, 0.9898, 1.0000]
top-k=3: küme ['a', 'b', 'c'], kütle 0.8866, yeni p = [0.6285, 0.2312, 0.1402, 0.0000, 0.0000, 0.0000]
top-p=0.9: küme ['a', 'b', 'c', 'd'], kütle 0.9620, yeni p = [0.5793, 0.2131, 0.1293, 0.0784, 0.0000, 0.0000]
top-p=0.8: küme ['a', 'b', 'c'], kütle 0.8866, yeni p = [0.6285, 0.2312, 0.1402, 0.0000, 0.0000, 0.0000]
min-p=0.1: eşik 0.1*0.5573 = 0.0557, küme ['a', 'b', 'c', 'd'], yeni p = [0.5793, 0.2131, 0.1293, 0.0784, 0.0000, 0.0000]
min-p=0.15: eşik 0.15*0.5573 = 0.0836, küme ['a', 'b', 'c'], yeni p = [0.6285, 0.2312, 0.1402, 0.0000, 0.0000, 0.0000]
T=0.5: z/T = [4.00, 2.00, 1.00, 0.00, -2.00, -4.00]  p = [0.8290, 0.1122, 0.0413, 0.0152, 0.0021, 0.0003]  entropi 0.6110
T=1.0: z/T = [2.00, 1.00, 0.50, 0.00, -1.00, -2.00]  p = [0.5573, 0.2050, 0.1243, 0.0754, 0.0277, 0.0102]  entropi 1.2511
T=2.0: z/T = [1.00, 0.50, 0.25, 0.00, -0.50, -1.00]  p = [0.3565, 0.2162, 0.1684, 0.1311, 0.0795, 0.0482]  entropi 1.6128
--- küme boyutu bağlama göre (V=6) ---
sivri: p_max 0.9646 entropi 0.200 | top-k=3 -> 3 | top-p=0.9 -> 1 | min-p=0.1 -> 1
orta : p_max 0.5573 entropi 1.251 | top-k=3 -> 3 | top-p=0.9 -> 4 | min-p=0.1 -> 4
düz  : p_max 0.2109 entropi 1.777 | top-k=3 -> 3 | top-p=0.9 -> 6 | min-p=0.1 -> 6
top-p kümesi = kaba kuvvetle bulunan en küçük küme (2000 rastgele): 1 = 1 GEÇTİ

=== 3. Sıcaklık: limitler ve entropi ===
T      | p_a      | entropi  | dH/dT sonlu fark | Var_p(z)/T^3
  0.05 | 1.000000 | 0.000000 | +1.649094e-05    | +1.649091e-05
  0.25 | 0.979301 | 0.109929 | +1.553476e+00    | +1.553476e+00
  0.50 | 0.829014 | 0.611020 | +1.951223e+00    | +1.951223e+00
  1.00 | 0.557275 | 1.251125 | +7.553508e-01    | +7.553508e-01
  2.00 | 0.356475 | 1.612825 | +1.569507e-01    | +1.569507e-01
  5.00 | 0.236518 | 1.759344 | +1.254984e-02    | +1.254984e-02
 50.00 | 0.173121 | 1.791420 | +1.354164e-05    | +1.354164e-05
limitler: T=0.001 -> p_a = 1.000000; T=1e6 -> p = [0.166667, 0.166667, 0.166667, 0.166667, 0.166666, 0.166666] (1/V = 0.166667)
T=200: tam p - birinci derece açılım 1/V + (z_i - zbar)/(V T), en büyük fark 5.50e-06
--- gerçek bağlam (doğrulama[1000:1016]), V=1024: sıcaklığa göre entropi ve en büyük olasılık ---
T=   0.1: entropi 0.0000 nat (ln V = 6.9315), p_max 1.0000, %99 kütle için token sayısı 1
T=   0.3: entropi 0.0314 nat (ln V = 6.9315), p_max 0.9955, %99 kütle için token sayısı 1
T=   0.5: entropi 0.2508 nat (ln V = 6.9315), p_max 0.9494, %99 kütle için token sayısı 3
T=   0.7: entropi 0.7110 nat (ln V = 6.9315), p_max 0.8458, %99 kütle için token sayısı 15
T=   1.0: entropi 2.0890 nat (ln V = 6.9315), p_max 0.5970, %99 kütle için token sayısı 269
T=   1.5: entropi 4.7003 nat (ln V = 6.9315), p_max 0.2208, %99 kütle için token sayısı 692
T=   2.0: entropi 5.8473 nat (ln V = 6.9315), p_max 0.0842, %99 kütle için token sayısı 830
T=   5.0: entropi 6.7864 nat (ln V = 6.9315), p_max 0.0073, %99 kütle için token sayısı 995
T=  20.0: entropi 6.9225 nat (ln V = 6.9315), p_max 0.0017, %99 kütle için token sayısı 1011
T= 100.0: entropi 6.9311 nat (ln V = 6.9315), p_max 0.0011, %99 kütle için token sayısı 1014

=== 4. Üretim döngüsü ve durma koşulları ===
istem: '\nFor fear, I promise you, if I look pale'
deneme EOS'u: id 46 = b'.' (model gerçek EOS bilmez; bu bir yer tutucudur)
[en çok 40] 40 token, sebep: en çok uzunluk; metin: '\nTo make a brief to be a brief.\n\nPOLIXENES:\nI have a traitor to my heart.\n\nHERM'
[EOS] 14 token, sebep: EOS token; metin: '\nTo make a brief to be a brief.'
[durma dizesi '.\n'] 15 token, sebep: durma dizesi; metin: '\nTo make a brief to be a brief'

=== 5. Açgözlü ve ışın araması ===
oyuncak: 31 tam dizi, toplam olasılık 1.000000
kesin en iyi (alpha=0.0): x$ log P -1.2040 P 0.3000 uzunluk 2 puan -1.2040
kesin en iyi (alpha=1.0): yyyy$ log P -1.4038 P 0.2456 uzunluk 5 puan -0.2808
ışın b=1, alpha=0.0: seçilen x$ log P -1.2040 puan -1.2040; bitenler: x$:0.3000
ışın b=1, alpha=1.0: seçilen x$ log P -1.2040 puan -0.6020; bitenler: x$:0.3000
ışın b=2, alpha=0.0: seçilen x$ log P -1.2040 puan -1.2040; bitenler: x$:0.3000, yyyy$:0.2456, yyyx$:0.0289
ışın b=2, alpha=1.0: seçilen yyyy$ log P -1.4038 puan -0.2808; bitenler: x$:0.3000, yyyy$:0.2456, yyyx$:0.0289
--- gerçek model: 8 istem, 64 yeni token ---
ışın b=1 = açgözlü (aynı token'lar): 1 = 1 GEÇTİ
ışın puanı - teacher-forcing toplam log P (mutlak): 3.77e-06 (eşik 1e-03) GEÇTİ
açgözlü   : ortalama toplam log P   -88.493  (token başına -1.383); tekrar-3gram 0.264; distinct-2 0.661
ışın b=4  : ortalama toplam log P   -49.584  (token başına -0.775); tekrar-3gram 0.373; distinct-2 0.577
ışın b=16 : ortalama toplam log P   -37.871  (token başına -0.592); tekrar-3gram 0.480; distinct-2 0.472
istem 0: '.\n\nKATHARINA:\nMoved!'
  açgözlü  : "\n\nKING RICHARD III:\nAlas, my lord.\n\nKING RICHARD III:\nMy lord, I have done: I will not be a king.\n\nKING RICHARD III:\nI am a brief, I'll not be a brief.\n\nKING RICHARD III:"
  ışın b=16: '\n\nPOLIXENES:\nAlas, my lord.\n\nHERMIONE:\nMadam, my lord.\n\nPOLIXENES:\nAlas, my lord.\n\nHERMIONE:\nSir,'

=== 6. Örnekleme stratejileri: aynı 8 istem x 4 örnek, 96 yeni token ===
yöntem                         | NLL (nat) | ppl   | distinct-1 | distinct-2 | distinct-3 | tekrar-3gram
gerçek metin                   |     3.055 |  21.2 |      0.681 |      0.883 |      0.938 | 0.062
açgözlü                        |     1.340 |   3.8 |      0.368 |      0.511 |      0.586 | 0.414
saf örnekleme T=1              |     2.748 |  15.6 |      0.753 |      0.948 |      0.984 | 0.016
T=0.7                          |     1.984 |   7.3 |      0.678 |      0.887 |      0.945 | 0.055
top-k=40                       |     2.382 |  10.8 |      0.726 |      0.941 |      0.981 | 0.019
top-p=0.9                      |     2.355 |  10.5 |      0.742 |      0.937 |      0.973 | 0.027
top-p=0.5                      |     1.649 |   5.2 |      0.612 |      0.834 |      0.899 | 0.101
min-p=0.05                     |     2.081 |   8.0 |      0.671 |      0.896 |      0.945 | 0.055
min-p=0.2                      |     1.726 |   5.6 |      0.620 |      0.859 |      0.926 | 0.074
açgözlü + tekrar cezası 1.3    |     1.453 |   4.3 |      0.746 |      0.921 |      0.976 | 0.024
açgözlü + frekans 0.5          |     1.553 |   4.7 |      0.652 |      0.887 |      0.953 | 0.047
açgözlü + varlık 1.0           |     1.375 |   4.0 |      0.646 |      0.834 |      0.907 | 0.093
--- ilk dizinin ilk 40 token'ı ---
gerçek metin                  :  in good time: let him that moved you hither | Remove you hence: I knew you at the first | You were a moveable.
açgözlü                       :  |  | KING RICHARD III: | Alas, my lord. |  | KING RICHARD III: | My lord, I have done: I will not be a king. |  | KING RICHARD III
saf örnekleme T=1             :  O fortune! how is the dark? |  | TRANIO: | I thank your sighty likeward flowers, | Mover'd to
T=0.7                         :  O, you say, you well moved! |  | DERBY: | Well, then, Camillo! Mercutio, | Master Froth
top-k=40                      :  O, you say, you well. | Good Catesar, tempherherd, drums and trumpets, | Mover'd to
top-p=0.9                     :  O fortune! how is the dark? |  | TRANIO: | I thank your sights and brought it of a power. |  | H
top-p=0.5                     :  O, you fit you well. |  | HERMIONE: | God save your husband! |  | GREMIO: | Here is
min-p=0.05                    :  O, you say, you well. |  | HORTENSIO: | Berham, gentle Camillo! |  | GRUMIO: | What, art
min-p=0.2                     :  |  | KING RICHARD III: | Need, I say, sir. |  | KING RICHARD III: | Madam, my lord. |  | KING RICHARD III: | What, that
açgözlü + tekrar cezası 1.3   :  what's the matter? |  | POLIXENES: | I have done, my lord; and I will not be | shind to-morrow. But now
açgözlü + frekans 0.5         :  what's the matter? |  | POLIXENES: | I have done, my lord. |  | KING RICHARD III: | Say, I will not be so; and
açgözlü + varlık 1.0          :  what's the matter? |  | POLIXENES: | I have done, my lord. |  | KING RICHARD III: | Say, I will not be so; and

=== 7. Cezalar: elle örnek ===
logit = [3.0, 2.0, -1.0, 0.0]; geçmiş sayıları: a=2, b=0, c=1, d=0
frekans c_f=0.5: [2.0, 2.0, -1.5, 0.0]   (3-0.5*2=2, 2, -1-0.5*1=-1.5, 0)
varlık c_p=1.0 : [2.0, 2.0, -2.0, 0.0]   (3-1=2, 2, -1-1=-2, 0)
tekrar theta=1.5: [2.0, 2.0, -1.5, 0.0]   (3/1.5=2, 2, -1*1.5=-1.5, 0)
softmax önce [0.6964, 0.2562, 0.0128, 0.0347]  sonra (tekrar 1.5) [0.4618, 0.4618, 0.0139, 0.0625]

=== 8. Sınırlı kod çözme: DFA ile logit maskeleme ===
durum sayısı 26; ASCII token sayısı 896 / 1024
izinli token sayısı: başlangıç 1; ilk harf 470; harf döngüsü 468; sekizinci harftan sonra 1; ilk rakam 9; rakam döngüsü 11; üçüncü rakamdan sonra 1
kısıtlı: 200 örnekten 200 tanesi json.loads ile ayrışır ve şemaya uyar; 24 adımda bitmeyen: 0
adım başına izinli token kütlesi (aktif dizilerde ortalama): ilk adım 0.0000, ortalama 0.0771, en küçük 0.0000
örnekler: ['{"ad":"ldlylyau","n":333}', '{"ad":"ifesingb","n":333}', '{"ad":"edlyaldW","n":823}', '{"ad":"fulmensD","n":333}', '{"ad":"erneysio","n":333}']
kısıtsız örnek (istem '{"ad":"' + 24 token): '{"ad":" in good sacred love\nOn herauntry was sudden and enjoy\nTo'
kısıtsız: 200 örnekten 0 tanesi json.loads ile ayrışır
kısıtlı örneklerin hepsi geçerli: 200 = 200 GEÇTİ

=== 9. Dizi log olasılığı ile yanıt puanlama ===
istem: '\n\nKATHARINA:\nCall you me d'
aday                           | n  | toplam log P | token başına | ppl
gerçek devam (12 token)        | 12 |      -37.865 |       -3.155 |  23.46
gerçek devamın ilk 4 token'ı   |  4 |      -14.323 |       -3.581 |  35.90
açgözlü devam (12)             | 12 |      -17.208 |       -1.434 |   4.20
gerçeğin karıştırılmışı (12)   | 12 |     -113.330 |       -9.444 | 12633.93
toplam log P'ye göre sıra: ["gerçek devamın ilk 4 token'ı", 'açgözlü devam (12)', 'gerçek devam (12 token)', 'gerçeğin karıştırılmışı (12)']
token başına log P'ye göre sıra: ['açgözlü devam (12)', 'gerçek devam (12 token)', "gerçek devamın ilk 4 token'ı", 'gerçeğin karıştırılmışı (12)']
adım adım toplam - tek geçiş toplam (mutlak): 2.03e-06 (eşik 1e-03) GEÇTİ

=== 10a. Taslak model: aynı mimari, küçük (d=128, h=4, M=2); aynı veri ve BPE ===
taslak: 525,440 parametre (hedef 11,015,040); oran 0.048
adım     0 | doğrulama 6.9299 (ppl 1022.39)
adım   100 | doğrulama 4.2144 (ppl 67.66)
adım   200 | doğrulama 3.6798 (ppl 39.64)
adım   300 | doğrulama 3.5157 (ppl 33.64)
adım   400 | doğrulama 3.4612 (ppl 31.85)
adım   500 | doğrulama 3.4513 (ppl 31.54)
adım   600 | doğrulama 3.3836 (ppl 29.48)
adım   700 | doğrulama 3.3775 (ppl 29.30)
adım   800 | doğrulama 3.3671 (ppl 28.99)
adım   900 | doğrulama 3.3406 (ppl 28.24)
adım  1000 | doğrulama 3.3481 (ppl 28.45)
adım  1100 | doğrulama 3.3458 (ppl 28.38)
adım  1200 | doğrulama 3.3420 (ppl 28.28)
en iyi taslak doğrulama kaybı 3.3406 (adım 900); eğitim 16 s

=== 10. Spekülatif kod çözme ===
--- 10.1 oyuncak, V=4 ---
p = [0.40, 0.40, 0.15, 0.05], q = [0.20, 0.50, 0.10, 0.20]
min(p,q) = [0.20, 0.40, 0.10, 0.05]; beta = sum min = 0.75; D_LK = 1 - beta = 0.25
min(1, p/q) = [1.0000, 0.8000, 1.0000, 0.2500]
(p-q)+ = [0.20, 0.00, 0.05, 0.00], toplam 0.25 = 1 - beta; p' = [0.80, 0.00, 0.20, 0.00]
kabul kütlesi q min(1,p/q) = [0.2000, 0.4000, 0.1000, 0.0500]; ret kütlesi (1-beta) p' = [0.2000, 0.0000, 0.0500, 0.0000]
toplam P(x) = [0.4000, 0.4000, 0.1500, 0.0500]  (p ile aynı mı: True)
kesin: |çıktı dağılımı - p|_max: 1.11e-16 (eşik 1e-12) GEÇTİ
deneysel (200,000 örnek) = [0.4009, 0.3994, 0.1503, 0.0494]; en büyük sapma 0.0009; 3 sigma bandı ~ 0.0034
--- 10.2 oyuncak, V=5, gamma=3: 40,000 deneme, ilk iki token ortak dağılımı ---
ki-kare 22.3, serbestlik 24, z = (ki-kare - dof)/sqrt(2 dof) = -0.25  (|z| < 3 beklenir)
aynı sayımın taslak dağılımına ki-karesi 26271.2 (reddedilir)
ortak dağılım: |z|: 2.47e-01 (eşik 3e+00) GEÇTİ
--- 10.3 gerçek modeller: tek bağlamda dağılım eşliği ---
bu bağlamda: beta = sum min(p,q) = 0.4856, TV(p,q) = 0.5144, 1 - TV = 0.4856
N = 500,000; kabul oranı 0.4863 (beklenen beta 0.4856)
spekülatif          : ki-kare      660.5, serbestlik 606, z =    +1.57; TV(ampirik, p) = 0.00653
hedeften doğrudan   : ki-kare      630.4, serbestlik 606, z =    +0.70; TV(ampirik, p) = 0.00574
yalnız taslak       : ki-kare  2346593.1, serbestlik 606, z = +67386.72; TV(ampirik, p) = 0.51467
--- 10.4 Algoritma 1, gerçek modeller: kabul oranı, token/yineleme, hız ---
gerçek metin bağlamlarında (100 bağlam) E[beta] = 0.7206 (std 0.196)
gamma=1: alpha_hat 0.7124; token/yineleme ölçülen 1.712, formül (1-a^(g+1))/(1-a) = 1.712; hedef çağrısı 226 (üretilen 387 token); 2.1 s
gamma=2: alpha_hat 0.7254; token/yineleme ölçülen 2.237, formül (1-a^(g+1))/(1-a) = 2.252; hedef çağrısı 173 (üretilen 387 token); 1.9 s
gamma=4: alpha_hat 0.7031; token/yineleme ölçülen 2.780, formül (1-a^(g+1))/(1-a) = 2.789; hedef çağrısı 141 (üretilen 392 token); 2.2 s
gamma=8: alpha_hat 0.7352; token/yineleme ölçülen 3.531, formül (1-a^(g+1))/(1-a) = 3.540; hedef çağrısı 113 (üretilen 399 token); 2.9 s
tek ileri geçiş (B=1, T=64): hedef 5.08 ms, taslak 1.79 ms; c = 0.352
sade hedef örneklemesi: 6 x 64 token, 2.0 s = 187.4 token/s
gamma=1: ölçülen  182.8 token/s -> hızlanma 0.98x | Teorem 3.8 (alpha_hat ve ölçülen c ile) 1.27x
gamma=2: ölçülen  204.6 token/s -> hızlanma 1.09x | Teorem 3.8 (alpha_hat ve ölçülen c ile) 1.32x
gamma=4: ölçülen  175.6 token/s -> hızlanma 0.94x | Teorem 3.8 (alpha_hat ve ölçülen c ile) 1.16x
gamma=8: ölçülen  131.9 token/s -> hızlanma 0.70x | Teorem 3.8 (alpha_hat ve ölçülen c ile) 0.93x
Teorem 3.8'e göre en iyi gamma = 2 (1.32x); alpha > c koşulu: 0.725 > 0.352: True
--- 10.5 üretilen metnin hedef altında token başına NLL'si (T=1), 16 dizi x 96 token ---
hedeften doğrudan     : NLL 2.7771 nat (std hatası 0.0611); distinct-2 0.949
yalnız taslak         : NLL 3.2567 nat (std hatası 0.0781); distinct-2 0.946
spekülatif (gamma=4)  : NLL 2.5350 nat (std hatası 0.1075); distinct-2 0.943
PNG: 0012_kesme_ve_sicaklik.png 0012_spekulatif_histogram.png 0012_hizlanma.png

toplam süre 60 s; tepe GPU belleği: 0.53 GiB
```

**Çıktıyı oku.**

- **Bölüm 2:** elle bulunan her sayı tutar (*p*, birikimli kütle, kümeler, yeni *p*′, sıcaklıkla entropi 0,6110 < 1,2511 < 1,6128). Küme boyutları: sivri 3, 1, 1; orta 3, 4, 4; düz 3, 6, 6 (top-k, top-p, min-p).
- **Bölüm 3:** sonlu fark *dH*/*dT*ₛ ile Varₚ(*z*)/*T*ₛ³ altı basamağa kadar aynı (ör. *T*ₛ = 1: +7,553508×10⁻¹). *T*ₛ = 0,001'de *p*ₐ = 1,000000; *T*ₛ = 10⁶'da bütün *p*ᵢ = 0,166667 = 1/*V*. Gerçek bağlamda (V=1024): *T*ₛ = 0,1'de entropi 0,0000, *T*ₛ = 1'de 2,0890 nat, *T*ₛ = 100'de 6,9311 nat (ln *V* = 6,9315). %99 kütle için gereken token sayısı *T*ₛ = 0,5'te 3, *T*ₛ = 1'de 269, *T*ₛ = 2'de 830.
- **Bölüm 4:** EOS yer tutucusu (`.` token'ı) 14 token'da, durma dizesi (`.\n`) 15 token'da durur; EOS'suz 40 token'ın sonuna kadar gider. Durma dizesi eşleşen kısmı kestiği için metin noktasız biter.
- **Bölüm 5, oyuncak:** kesin en iyi *α* = 0 için *x*$ (0,3000), *α* = 1 için *yyyy*$ (puan −0,2808). *b* = 1 her iki *α* için *x*$ bulur. *b* = 2 üç dizi bitirir (*x*$ 0,3000; *yyyy*$ 0,2456; *yyyx*$ 0,0289) ve *α* = 1 ile *yyyy*$'yı seçer: elle iz ile birebir.
- **Bölüm 5, gerçek model:** ışın daha olası dizi bulur ama daha çok tekrar eder. Ortalama toplam log P: açgözlü −88,493 (token başına −1,383), *b* = 4: −49,584, *b* = 16: −37,871 (−0,592). Tekrar-3gram oranı 0,264 → 0,373 → 0,480; distinct-2 0,661 → 0,577 → 0,472. İstem 0'da *b* = 16 metni "Alas, my lord." kalıbını iki kez yineler. Işın puanı teacher forcing toplamından 3,8×10⁻⁶ sapar.
- **Bölüm 6:** gerçek metin 3,055 nat (ppl 21,2); saf örnekleme 2,748; top-p=0,9 2,355; top-k=40 2,382; *T*ₛ = 0,7 1,984; min-p=0,05 2,081; açgözlü 1,340. Açgözlünün tekrar-3gram oranı 0,414 (gerçek metin 0,062). Saf örnekleme gerçek metnin n-gram çeşitliliğine yakın ya da üstündedir (distinct-2 0,948; gerçek 0,883) ama NLL'i düşüktür: kuyruktan seçilen token'lar tutarsız metin üretir (örnekte "sighty likeward flowers"). top-p=0,5 ve min-p=0,2 açgözlüye yaklaşır (tekrar 0,101 ve 0,074). Cezalar tekrarı açgözlüden çok aşağı çeker: tekrar cezası 1,3: 0,024; frekans 0,5: 0,047; varlık 1,0: 0,093.
- **Bölüm 7:** elle hesaplar birebir; *θ* = 1,5 ile *a* ve *b* logit'i eşitlenir, softmax 0,4618 / 0,4618.
- **Bölüm 8:** 200 kısıtlı örneğin 200'ü `json.loads` ile ayrışır ve şemaya uyar; kısıtsız tabanda 200'ün 0'ı. Adım başına izinli kütle ortalama 0,0771, ilk adımda 0,0000 (model "\n"den sonra `{`'ı 5×10⁻⁵'in altında görür): maske modeli güçlü biçimde zorluyor. Örnekler `"n":333` gibi tekrar eden rakamlar ve anlamsız adlar içerir: biçim güvenceli, içerik değil. Dolgu: ad en çok 8 harf, *n* en çok 3 rakam ve öndeki sıfır yok (JSON kuralı); ilk uygulamada rakam sıfırı serbest bıraktığımda 200'ün 197'si geçerli çıkmıştı, 3'ü `"n":033` gibi geçersizdi; DFA'ya kural eklenince 200/200 oldu.
- **Bölüm 9:** toplam log P'ye göre sıra: gerçek devamın ilk 4 token'ı (−14,323) > açgözlü (−17,208) > gerçek 12 token (−37,865) > karıştırılmış (−113,330). Token başına: açgözlü (−1,434) > gerçek 12 token (−3,155) > ilk 4 token (−3,581). Toplam, kısa yanıtı kayırır; token başına ortalama, modelin kendi çıktısını (açgözlü) en yüksek puanlar. Adım adım toplam ile tek geçiş 2,0×10⁻⁶ sapar.
- **Bölüm 10a:** taslak 525 440 parametre (hedefin %4,8'i); en iyi doğrulama kaybı 3,3406 (hedef 3,2828), 16 saniyede eğitildi. Hedef küçük veride aşırı öğrenmişti; taslak neredeyse onun kadar iyi.
- **Bölüm 10.1:** *β* = 0,75, *p*′ = (0,8; 0; 0,2; 0); kabul ve ret kütleleri elle bulunanlarla aynı, toplam *p*'ye eşit (1,1×10⁻¹⁶). 200 000 örnekte en büyük sapma 0,0009 (3 sigma bandı 0,0034).
- **Bölüm 10.2:** *V* = 5, *γ* = 3, 40 000 deneme: ilk iki token'ın ortak dağılımı için ki-kare 22,3 (serbestlik 24, *z* = −0,25). Aynı sayım taslak dağılımına karşı 26 271,2: reddedilir. Ortak dağılım *p*'ye uyar, *q*'ya uymaz.
- **Bölüm 10.3:** gerçek bağlamda *β* = 0,4856, 1 − TV = 0,4856 (Lemma 3.3 doğrulanır); ölçülen kabul oranı 0,4863. 500 000 örnekte ki-kare: spekülatif 660,5 (serbestlik 606, *z* = +1,57), hedeften doğrudan 630,4 (*z* = +0,70), yalnız taslak 2 346 593 (*z* = +67 387). TV(ampirik, *p*): 0,00653 / 0,00574 / 0,51467. Spekülatif örnekler doğrudan örnekler kadar *p*'ye yakındır.
- **Bölüm 10.4:** gerçek metinde *E*[*β*] = 0,7206 (std 0,196). Yineleme başına token: *γ* = 1: 1,712 (denklem (1): 1,712); *γ* = 2: 2,237 (2,252); *γ* = 4: 2,780 (2,789); *γ* = 8: 3,531 (3,540). Hedef çağrısı sayısı sade yöntemin 384 çağrısından (6 dizi x 64 token) 226, 173, 141, 113'e iner. Maliyet katsayısı *c* = 1,79/5,08 = 0,352. Ölçülen duvar saati hızlanması 0,98x, 1,09x, 0,94x, 0,70x; Teorem 3.8'in verdiği 1,27x, 1,32x, 1,16x, 0,93x. **Bu makinede gerçek bir hızlanma yakalanmadı** (en iyisi *γ* = 2 ile 1,09x, 6 dizilik tek ölçüm). Sebebi ölçmedik; olası neden: teori yalnız model ileri geçişlerini sayar, kod ise her çağrıda GPU'dan CPU'ya aktarım, NumPy örnekleme ve Python döngüsü ekler; 11 milyon parametreli model zaten küçük (5 ms). Çağrı sayısı azalması ölçülmüş ve denklem (1) ile tutarlıdır; hızlanmanın gerçekleşmesi büyük hedef model ve düşük ek yük ister.
- **Bölüm 10.5:** 16 dizi × 96 token'ın hedef altında NLL'i: hedeften doğrudan 2,777 (std hatası 0,061), spekülatif 2,535 (0,108), yalnız taslak 3,257 (0,078). Spekülatif ile doğrudan arasındaki fark 0,24 nat; iki std hatasının birleşimi √(0,061² + 0,108²) = 0,124; yani 1,9 sigma. Bu örnek küçüktür (16 dizi, her istem iki kez) ve tek başına kanıt değildir; eşitliği asıl kanıtlayanlar 10.2 ve 10.3'tür. Taslağın sapması (3,257) ise açıkça ayrışır.

![Sıralı olasılıklar, birikimli kütle ve sıcaklığa göre entropi](gorsel/k1-sek-04.png)

*Şekil 4. Gerçek bir bağlamda (doğrulama[1000:1016], *V* = 1024) sonraki token dağılımı. Solda sıralı olasılıklar; ortada birikimli kütle ve top-p = 0,5 ile 0,9'un kümeleri; sağda *T*ₛ ile entropi ve ln *V* üst sınırı (Bölüm 3).*

![Hedef, spekülatif ve taslak dağılımların histogramı; kabul ve artık ayrışımı](gorsel/k1-sek-05.png)

*Şekil 5. Tek bağlamda 500 000 çekilişin histogramı (*p*'nin en olası 30 token'ı). Yeşil spekülatif çubuklar mavi *p* çubuklarını izler; turuncu taslak *q* ayrışır. Sağda *p* = min(*p*, *q*) + (*p* − *q*)₊ ayrışımı (Bölüm 8.2).*

![Denklem (1) ve Teorem 3.8 eğrileri ve ölçümler](gorsel/k1-sek-06.png)

*Şekil 6. Solda denklem (1): yineleme başına token sayısı *α* ve *γ*'ya göre; siyah noktalar ölçümler (eğrilerin üstünde). Sağda Teorem 3.8, *γ* = 4: *c* = 0,05 ve ölçülen *c* = 0,35; eğri 1,0'ın üstünde yalnız *α* yeterince yüksekse.*

### Sık yapılan hatalar

**Hata 1: Işın aramasını açık uçlu üretimde kullanmak.** Belirti: metin "daha olası" ama tekrarlı. Neden: ışın toplam log olasılığı en büyüğe yaklaşır; insan metni model olasılığının tepesinde yaşamaz. Ölçüm: *b* = 16 açgözlüden çok daha olası bir dizi bulur (toplam log P −37,9 karşı −88,5) ve tekrar-3gram oranı 0,264'ten 0,480'e çıkar. Çözüm: açık uçlu üretimde örnekleme (top-p, min-p); ışını çeviri gibi dar görevlerde kullan.

**Hata 2: Sıcaklığı 0 vermek ve top-p koşulunu ters kurmak.** Belirti: sıfıra bölme (`inf`/`nan`), ya da top-p'de boş küme. Neden: *T*ₛ = 0 limittir, bir değer değil; açgözlü için `argmax` kullan. top-p'de "kümülatif ≥ *p* olanı tut" yazarsan *p*ₘₐₓ ≥ *p* iken ilk token bile dışarıda kalır. Doğrusu: j. token *c*ⱼ₋₁ < *p* ise kümededir.

**Hata 3: Spekülatif kod çözmede p ve q'ya farklı işlem uygulamak.** Belirti: çıktı dağılımı hedefinkinden sapar; ki-kare patlar. Neden: ispat (Bölüm 8.2) aynı ayarlanmış dağılımları ister. Hedefe top-p, taslağa saf örnekleme uygularsan min(1, *p*/*q*) yanlış kütleyi yansıtır. Ayrıca ret sonrası artığı normalleştirmeyi unutmak ya da ret edilince *q*'dan yeniden çekmek de dağılımı bozar. Ölçüm: yalnız taslak ki-kare 2 346 593; doğru algoritma 660,5 (serbestlik 606).

**Hata 4: Spekülatif kod çözmenin her zaman hızlandırdığını sanmak.** Belirti: çağrı sayısı düşer ama süre düşmez. Neden: Teorem 3.8, *c*'yi ve paralel doğrulamanın bedelsiz olduğunu varsayar; Python, CPU aktarımı ve küçük hedef model bunu bozar. Ölçüm: çağrı sayısı 384'ten 173'e (*γ* = 2) indi, duvar saati 1,09x, *γ* = 8'de 0,70x (yavaşlama). Bakılacak ilk sayı *α* > *c* mi: burada 0,725 > 0,352 doğru, ama ek yük hâlâ baskın. Çözüm: ölç; *γ*'yı *α* ve *c*'den seç, büyük hedef ve KV önbellekli kurulumda dene.

**Hata 5: Maskeyi token kimliği yerine karakter düzeyinde kurmamak.** Belirti: `"}` gibi çok karakterli token'lar biçimi bozar ya da gereksiz yere yasaklanır. Neden: DFA karakter dizileri üzerinde tanımlıdır; bir token birden fazla karakter geçirir. Doğrusu: her token için karakterlerini sırayla DFA'dan geçir, takılırsa yasakla, bitirirse yeni durumu tabloya yaz (`nxt[s, v]`). Ayrıca öndeki sıfır gibi biçim kurallarını (JSON'da `033` geçersiz) DFA'ya yaz: ilk uygulamada 200'ün 3'ü geçersizdi.

**Hata 6: Dizi puanında uzunluğu yok saymak.** Belirti: "en iyi yanıt" hep en kısası. Neden: her ln *p* ≤ 0, toplam uzadıkça azalır. Ölçüm: gerçek devamın ilk 4 token'ı (−14,3) 12 token'lık gerçek devamı (−37,9) toplamda yener; token başına sıra tersine döner. Çözüm: token başına ortalama ya da bayt başına normalleştir; hangisini seçtiğini göreve göre belirle.

**Hata 7: Negatif logit'e tekrar cezasını bölmeyle uygulamak.** Belirti: ceza, tekrar eden token'ın olasılığını *artırır*. Neden: *z* < 0 için *z*/*θ* sıfıra yaklaşır, yani logit büyür. Tanım: *z* > 0 ise *z*/*θ*, *z* < 0 ise *z*·*θ*. Kodda `-1,0` logit'i *θ* = 1,5 ile −1,5 olur (Bölüm 7 çıktısı).

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Olasılıklar azalan sırada (0,50; 0,30; 0,10; 0,06; 0,04). top-p = 0,85 uygulanır. Küme ve ilk token'ın yeni olasılığı nedir?

a) İlk iki token; 0,50/0,80 = 0,625

b) İlk üç token; 0,50/0,90 = 0,556

c) İlk dört token; 0,50/0,96 = 0,521

d) İlk üç token; 0,50 (yeniden ölçekleme yapılmaz)

**Soru 2.** İki token'lı *z* = (2, 0) logit'inde *T*ₛ = 1'de en olası token'ın olasılığı 0,881'dir. *T*ₛ = 2 yapılırsa ne olur?

a) 0,731'e düşer; entropi artar

b) 0,982'ye çıkar; entropi artar

c) 0,731'e düşer; entropi azalır

d) 0,881 kalır; sıcaklık yalnız örneklemeyi etkiler

**Soru 3.** Spekülatif kod çözmede *α* = 0,6, *γ* = 3, i.i.d. varsayımı. Yineleme başına beklenen token sayısı nedir?

a) 1 + *γα* = 2,8

b) *γα* = 1,8

c) (1 − 0,6⁴)/(1 − 0,6) = 2,176

d) 1/(1 − *α*) = 2,5

**Soru 4.** *p* = (0,5; 0,3; 0,2), *q* = (0,2; 0,3; 0,5). Taslak token'ı reddedilirse yeniden çekilen token hangi dağılımdan gelir ve *β* kaçtır?

a) *p*'den; *β* = 0,7

b) *q*'dan; *β* = 0,3

c) (0,3; 0; 0)'dan, normalleştirmeden; *β* = 0,7

d) norm(max(0, *p* − *q*)) = (1; 0; 0)'dan; *β* = 0,7

**Soru 5.** JSON maskelemede bir adımda izinli token'ların toplam olasılığı *Z* = 0,6; izinli bir token *a*'nın modeldeki olasılığı 0,3'tür. Maskeden sonra *a*'yı çekme olasılığı nedir ve ne anlama gelir?

a) 0,3; maske olasılığı değiştirmez

b) 0,5; model 0,4 kütleyi biçime uymayan token'lara veriyordu

c) 0,18; olasılık *Z* ile çarpılır

d) 0,7; kalan kütle izinli token'lara eklenir

### Kendin yap

1. **Elle kesme.** *z* = (3; 1; 0; −1), *T*ₛ = 1. *p*'yi hesapla. top-p=0,9 ve min-p=0,2 kümelerini ve yeni olasılıkları bul.

**Cevap:**

exp *z* = (20,0855; 2,7183; 1; 0,3679), toplam 24,1717. *p* = (0,8310; 0,1125; 0,0414; 0,0152). Birikimli: (0,8310; 0,9434; …).

top-p=0,9: *c*₁ = 0,8310 < 0,9 olduğundan 2. token girer; *c*₂ = 0,9434 ≥ 0,9, durur. Küme {1, 2}; *p*′ = (0,8310/0,9434; 0,1125/0,9434) = (0,8808; 0,1192).

min-p=0,2: eşik 0,2×0,8310 = 0,1662. 2. token 0,1125 < 0,1662, atılır. Küme {1}, *p*′ = (1; 0; 0; 0). Aynı dağılımda top-p iki, min-p bir token tutar: min-p daha sıkı, çünkü baskın token varken kuyruğu eşiğin altında bırakır.

```
import torch
z = torch.tensor([3., 1., 0., -1.], dtype=torch.float64)
print(torch.softmax(z, 0))
# isle() için kod bölümüne bak: isle(z, top_p=0.9), isle(z, min_p=0.2)
```

1. ***γ* seçimi.** *α* = 0,8, *c* = 0,2. Teorem 3.8 ile *γ* = 1..5 için hızlanmayı hesapla. En iyi *γ* kaçtır? *c* = 0,05 olsaydı? **Cevap:**  Hızlanma `S(γ) = (1 − 0,8^(γ+1))/(0,2 (1 + 0,2γ))`. *γ* = 1: 0,36/0,24 = 1,500. *γ* = 2: 0,488/0,28 = 1,743. *γ* = 3: 0,5904/0,32 = 1,845. *γ* = 4: 0,67232/0,36 = 1,868. *γ* = 5: 0,737856/0,4 = 1,845. En iyi *γ* = 4 (1,868). Sonra düşer: her ek taslak adımı *c* maliyet ekler, ek kabul olasılığı `α^(γ+1)` ile küçülür. *c* = 0,05 için `S(γ) = (1 − 0,8^(γ+1))/(0,2(1 + 0,05γ))`: *S*(4) = 2,801, *S*(6) = 3,040, *S*(7) = 3,084, *S*(8) = 3,092, *S*(9) = 3,078. Taslak ucuzlayınca en iyi *γ* 8'e çıkar. Kodla tara: `max(range(1,20), key=lambda g: (1-a**(g+1))/((1-a)*(1+g*c)))`.
2. **Maskeyle iki seçenek.** Çıktı yalnız `evet` ya da `hayır` olsun. "Bugüne kadar yazılan önek" durumdur. Bir token'ın izinli olması için hangi koşul yeter? `evet` BPE'de tek token olmayabilir; bu neyi değiştirir?

**Cevap:**

Koşul: `önek + token_metni`, iki sözcükten birinin öneki olsun. Token karakter dizisi üzerinde çalıştığı için çok parçalı sözcük sorun olmaz: `ev` ve `et` ayrı token'sa önce `ev` izinli olur (önek), sonra yalnız `et` kalır. Biten dizi tam sözcüğe eşit olunca durulur.

```
SOZ = ("evet", "hayır")
def izinli(onek, token_metni):
    yeni = onek + token_metni
    return any(s.startswith(yeni) for s in SOZ)

def bitti(onek):
    return onek in SOZ
```

Tuzak: `evet` ile başlayan ve daha uzun bir sözcük de varsa (`evetle`) `bitti` erken durdurur; durma dizesini çıktıdan ayrı kural olarak tanımla.

**Medium yazısı fikri.** Başlık: "Aynı model, beş ayrı dil: kod çözme stratejileri ve spekülatif örnekleme". Üç şekil: (1) Şekil 1 gibi kesme kümeleri; (2) ışın genişliği ve tekrar oranı grafiği; (3) Şekil 5 gibi *p*, *q* ve spekülatif örneklerin histogramı. Ana fikir: "çıktı dağılımı aynı kalıyor, geçiş sayısı azalıyor".

## Konu 2: KV önbellek, MQA ve GQA

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 0004).** Çok başlı dikkatte `W_Q, W_K, W_V, W_O` matrislerinin toplam parametre sayısı nedir? Başlık sayısı *h* bunu değiştirir mi?

**Soru 2 (Ders 0005).** RoPE'ta *q*ₘᵀ*k*ₙ hangi nicelikler üzerinden konuma bağlıdır?

**Soru 3 (Ders 0008).** Önbelleksiz üretimde toplam FLOP, üretilen token sayısı *n* iki katına çıkınca yaklaşık kaç katına çıktı? Neden?

### Neden gerekli

Ders 0008'in GPT'si ve Ders 0012'nin üretim döngüsü her adımda bütün öneki yeniden işledi. Üç sonuç doğdu:

- **Boşa hesap.** *t*. adımda ilk *t* − 1 token'ın anahtar ve değerleri bir önceki adımda zaten hesaplanmıştı. Hepsi yeniden hesaplandı. Bu derste ölçülen oran: *t* = 256 için tam geçiş, bir önbellekli adımın tam 256 katı FLOP harcar.
- **Bellek duvarı.** Önbellek hesabı kurtarır ama yeni bir yük getirir: her dizi için 2 *M* *h*ₖᵥ *d*ₖ eleman × token sayısı kadar *K* ve *V* saklanır. 7B ölçekli bir modelde (*M* = 32, *h* = 32, *d*ₖ = 128) 4096 token'lık tek dizi 2 GiB tutar. Ağırlıklar 12,55 GiB'tır; 7 dizilik bir batch (MHA, B\* = 6,28) önbellekle ağırlığı geçer.
- **Bant genişliği.** Kod çözmede her adım bütün önbelleği ve bütün ağırlıkları bellekten okur, çok az hesap yapar. Darboğaz hesap değil, bellek okumasıdır. Önbelleği küçülten her teknik (MQA, GQA, pencere, nicemleme) doğrudan hız demektir.

Bu ders önce önbelleği kurar ve doğrular, sonra *K* ve *V*'yi küçülten tekniklere geçer. Ders 0014 dikkatin *hesaplama* biçimini (FlashAttention), Ders 0016 önbelleğin *bellek yönetimini* (PagedAttention) ele alır; ikisi de burada kurduğumuz önbelleğe dayanır.

### Sezgi

Nedensel dikkatte yeni token yalnız geçmişe bakar ve geçmiş token'ların durumu yeni token'dan etkilenmez. Öyleyse her katmanda geçmişin *K* ve *V* satırlarını bir kez hesaplayıp saklarız. Yeni token yalnız kendi *q*, *k*, *v*'sini hesaplar; *k* ve *v*'yi önbelleğe ekler; *q*'yu önbellekteki bütün anahtarlarla karşılaştırır.

![Önbelleksiz ve önbellekli üretimde 6. adımda hangi token'ların işlendiği](gorsel/k2-sek-01.png)

*Şekil 1. Altıncı adımda önbelleksiz ve önbellekli üretim. Önbelleksiz yöntem 6 token'ı bütün katmanlarda yeniden işler; önbellekli yöntem yalnız yeni token'ı işler ve geçmişin *k*, *v* satırlarını okur.*

İkinci düşünce: önbellek bellekte durur ve her adım bütünüyle okunur. Bellek okuması hesaplamadan yavaştır. Öyleyse önbelleği küçülten her şey kod çözmeyi hızlandırır. Dikkat başlıklarının hepsinin kendi *K*, *V* kümesi olması zorunlu değildir. Sorgu başlıkları ayrı kalır, anahtar/değer başlıkları paylaşılır:

![MHA, GQA ve MQA'da sorgu başlıklarının anahtar/değer başlıklarına eşlenmesi](gorsel/k2-sek-02.png)

*Şekil 2. *h* = 4 sorgu başlığı için üç düzen. Mavi: sorgu başlıkları (hep *h* tane). Yeşil: önbelleğe giren anahtar/değer başlıkları. Baş *i*, grup ⌊*i*/*r*⌋'yu kullanır (*r* = *h*/*G*). Önbellek belleği *G*/*h* oranında küçülür.*

Şekil 2'de MQA ve GQA aynı fikrin iki ucudur. GQA-1 = MQA; GQA-*h* = MHA (GQA makalesi, §2.2). Aradaki değerler kalite ile hız arasında ayar düğmesidir.

### Matematik: adım adım

Kaynaklar: Vaswani ve ark. (1706.03762, §3.2, denklem (1)); Su ve ark., RoFormer (2104.09864, denklem (16)); Shazeer, *Fast Transformer Decoding: One Write-Head is All You Need* (1911.02150, §2.4, §2.4.1, §3 ve ardındaki başarım analizi); Ainslie ve ark., *GQA* (2305.13245, §2.1, §2.2, Şekil 1, 2 ve 4). FLOP formülleri, bellek formülü, aritmetik yoğunluk, pencere ve INT8 kısmı bu kaynaklarda yoktur; bu derste türetilir ve her biri kodla doğrulanır.

#### Bölüm 1. Geçmiş neden değişmez: önbellek geçerlidir

![Türetme kartı: Bölüm 1. Geçmiş neden değişmez: önbellek geçerlidir](gorsel/k2-tur-01.png)

*Türetme kartı: Bölüm 1. Geçmiş neden değişmez: önbellek geçerlidir (adımlar numaralı).*

#### Bölüm 2. Maliyet: *O*(*T*²)'den *O*(*T*)'ye

![Türetme kartı: Bölüm 2. Maliyet: O(T²)'den O(T)'ye](gorsel/k2-tur-02.png)

*Türetme kartı: Bölüm 2. Maliyet: O(T²)'den O(T)'ye (adımlar numaralı).*

#### Bölüm 3. Ön doldurma, kod çözme ve aritmetik yoğunluk

![Türetme kartı: Bölüm 3. Ön doldurma, kod çözme ve aritmetik yoğunluk](gorsel/k2-tur-03.png)

*Türetme kartı: Bölüm 3. Ön doldurma, kod çözme ve aritmetik yoğunluk (adımlar numaralı).*

#### Bölüm 4. Önbellek belleği

![Türetme kartı: Bölüm 4. Önbellek belleği](gorsel/k2-tur-04.png)

*Türetme kartı: Bölüm 4. Önbellek belleği (adımlar numaralı).*

#### Bölüm 5. RoPE ile önbellek: döndürülmüş anahtar ve konum ofseti

![Türetme kartı: Bölüm 5. RoPE ile önbellek: döndürülmüş anahtar ve konum ofseti](gorsel/k2-tur-05.png)

*Türetme kartı: Bölüm 5. RoPE ile önbellek: döndürülmüş anahtar ve konum ofseti (adımlar numaralı).*

#### Bölüm 6. MQA ve GQA

![Türetme kartı: Bölüm 6. MQA ve GQA](gorsel/k2-tur-06.png)

*Türetme kartı: Bölüm 6. MQA ve GQA (adımlar numaralı).*

#### Bölüm 7. MHA'dan GQA'ya dönüşüm (uptraining)

![Türetme kartı: Bölüm 7. MHA'dan GQA'ya dönüşüm (uptraining)](gorsel/k2-tur-07.png)

*Türetme kartı: Bölüm 7. MHA'dan GQA'ya dönüşüm (uptraining) (adımlar numaralı).*

#### Bölüm 8. Kayan pencere

![Türetme kartı: Bölüm 8. Kayan pencere](gorsel/k2-tur-08.png)

*Türetme kartı: Bölüm 8. Kayan pencere (adımlar numaralı).*

#### Bölüm 9. KV önbellek nicemleme ve gizil dikkat (MLA) fikri

![Türetme kartı: Bölüm 9. KV önbellek nicemleme ve gizil dikkat (MLA) fikri](gorsel/k2-tur-09.png)

*Türetme kartı: Bölüm 9. KV önbellek nicemleme ve gizil dikkat (MLA) fikri (adımlar numaralı).*

#### Bölüm 10. Batch'te farklı uzunluk ve dolgu

![Türetme kartı: Bölüm 10. Batch'te farklı uzunluk ve dolgu](gorsel/k2-tur-10.png)

*Türetme kartı: Bölüm 10. Batch'te farklı uzunluk ve dolgu (adımlar numaralı).*

### Elle örnek

#### Örnek 1: tek başlık, *d*ₖ = 2, 3 token

*q*₁ = (1, 0), *q*₂ = (0, 1), *q*₃ = (1, 1); *k*ⱼ = *q*ⱼ; *v*₁ = (1, 2), *v*₂ = (3, 4), *v*₃ = (5, 6). √(*d*ₖ) = √2.

- **Adım 1.** Önbellek {*k*₁, *v*₁}. Skor *q*₁·*k*₁/√2 = 0,7071. Tek anahtar: ağırlık 1. Çıkış *v*₁ = (1; 2).
- **Adım 2.** Önbellek {1, 2}. Skorlar (*q*₂·*k*₁, *q*₂·*k*₂)/√2 = (0; 0,7071). exp = (1; 2,0281), toplam 3,0281. Ağırlık (0,3302; 0,6698). Çıkış 0,3302 (1, 2) + 0,6698 (3, 4) = (2,3395; 3,3395).
- **Adım 3.** Önbellek {1, 2, 3}. Skorlar (1; 1; 2)/√2 = (0,7071; 0,7071; 1,4142). exp = (2,0281; 2,0281; 4,1133), toplam 8,1695. Ağırlık (0,2483; 0,2483; 0,5035). Çıkış (3,5105; 4,5105).
- Tek geçişte nedensel dikkatin 3 satırı aynı üç çıkıştır (kodda fark en çok 8,9×10⁻¹⁶).
- **İş sayımı.** Önbelleksiz: skor sayısı 1 + 4 + 9 = 14; önbellekli: 1 + 2 + 3 = 6. *K*, *V* izdüşümü yapılan token: 1 + 2 + 3 = 6 ve 3. *n* = 1024 için Σ *t*² = 358 438 400, Σ *t* = 524 800: oran (2*n* + 1)/3 = 683,0.

#### Örnek 2: 7B ölçekli önbellek belleği

*M* = 32, *h* = *h*ₖᵥ = 32, *d*ₖ = 128, *T* = 4096, *B* = 1, fp16 (*s* = 2). Bu yapılandırma LLaMA-7B ölçeklidir ve derste varsayımdır (kaynak notunda değil).

- MHA: 2·32 = 64; 64·32 = 2048; 2048·128 = 262 144; 262 144·4096 = 1 073 741 824; ·2 = 2 147 483 648 bayt = 2,000 GiB. Token başına 524 288 bayt (512 KiB).
- GQA-8: *h*ₖᵥ = 8, bellek dörtte bir: 536 870 912 bayt = 0,500 GiB.
- MQA: *h*ₖᵥ = 1: 67 108 864 bayt = 64 MiB.
- Ağırlık: 6 738 415 616 parametre ×2 bayt = 13 476 831 232 bayt = 12,55 GiB. MHA için *B*\* = 12,55/2,000 = 6,28 dizi.

#### Örnek 3: GQA, *h* = 4, *G* = 2, *d*ₖ = 2, 2 anahtar

Grup 0: `K₀ = [(1, 0); (0, 1)]`, `V₀ = [(1, 0); (0, 1)]`. Grup 1: `K₁ = [(1, 1); (1, −1)]`, `V₁ = [(2, 0); (0, 4)]`. Sorgular: *q*₀ = (1, 0), *q*₁ = (0, 1), *q*₂ = (1, 1), *q*₃ = (1, −1). Eşleme *c*(*i*) = ⌊*i*/2⌋ = (0, 0, 1, 1).

- Baş 0: skorlar (1; 0)/√2 = (0,7071; 0). Ağırlık (0,6698; 0,3302). Çıkış = (0,6698; 0,3302).
- Baş 1: skorlar (0; 0,7071). Ağırlık (0,3302; 0,6698). Çıkış (0,3302; 0,6698).
- Baş 2 (grup 1): skorlar (2; 0)/√2 = (1,4142; 0). Ağırlık (0,8044; 0,1956). Çıkış 0,8044 (2, 0) + 0,1956 (0, 4) = (1,6089; 0,7823).
- Baş 3 (grup 1): skorlar (0; 2)/√2 = (0; 1,4142). Ağırlık (0,1956; 0,8044). Çıkış (0,3911; 3,2177).
- Önbellek 2 başlık × 2 anahtar × 2 boyut × 2 (*K*,*V*) = 16 eleman; MHA'da 32. Üç uygulama (genişletmeli, genişletmesiz einsum, `enable_gqa`) bu çıkışlarla aynıdır (fark 0).

#### Örnek 4: pencere *W* = 3, halka tamponu

- Konum *j* yuva j mod 3'e yazılır. *j* = 0, 1, 2: yuvalar [0, 1, 2].
- *j* = 3: yuva 0 üzerine yazılır: [3, 1, 2]. *j* = 4: yuva 1: [3, 4, 2]. *j* = 5: yuva 2: [3, 4, 5].
- *j* = 4 adımının sonunda yuvalar [3, 4, 2]: pencere {2, 3, 4} doğru, yalnız sırası karışık. Softmax toplamı sıraya duyarsız.
- Bellek: 3 yuva × *d*ₖ; *T* ne kadar büyürse büyüsün sabit.

#### Örnek 5: köşe noktası ve alt sınır

- *I*\* = 79,4×10¹²/(646×10⁹) = 122,9 ≈ 123 FLOP/bayt.
- MHA, 7B ölçeği, *T* = 4096, *B* = 16: bayt = 13,48 GB +16·2,147 GB = 47,84 GB. Süre ≥ 47,84/646 = 74,1 ms; dizi başına ≤ 13,5 token/s; önbellek payı %71,8.
- Aynı *B* = 16, GQA-8: önbellek 16·0,5369 = 8,59 GB; süre ≥ (13,48 + 8,59)/646 = 34,2 ms; toplam ≤ 468 token/s. MHA'nın 215,9'una göre 2,2 kat.

### Kod: sıfırdan ve doğrulama

Dosya: `asama-7/kod/0013_kv_onbellek.py`. Çalıştırma (depo kökünden): `python araclar\gpu_calistir.py asama-7\.venv-gpu\Scripts\python.exe -X utf8 asama-7\kod\0013_kv_onbellek.py > asama-7\kod\cikti\0013_cikti.txt`. Tek GPU, tohum sabit, toplam 150 saniye; tepe GPU belleği 1,45 GiB. Önceki derslerin kodunu içe aktarır: `0008_gpt.py` (model, veri, tokenizer, doğrulama kaybı) ve onun üzerinden Ders 0007'nin `RMSNorm`, `SwiGLU`, `rope` tanımları. Ders 0008'in ağırlıkları (`0008_gpt.pt`) kullanılır; yeni eğitilen model yoktur (yalnız Bölüm 10'daki kısa uptraining).

**Önemli sınırlar.** (1) vLLM bu makinede çalışmaz (Windows); bu dersin önbelleği düz bir ön ayrılmış tampondur, blok tablosu Ders 0016'dadır. (2) Model küçüktür (11 milyon parametre); hız ölçümleri çekirdek başlatma yüküyle sınırlıdır ve GPU diğer işlerle paylaşılmıştır, bu yüzden ölçülen süreler gürültülüdür. Dersin güvenilir sonuçları FLOP, bayt ve token eşitliği sayımlarıdır. Bant genişliği etkisi, 7B ölçekli boyutlarda yapılan mikro ölçümle (Bölüm 7) gösterilir.

**Önbelleksiz ve önbellekli üretim:**

```
def uret_onbelleksiz(model, idx, n):
    """Her adımda bütün önek yeniden hesaplanır (Ders 0008, 0012)."""
    for _ in range(n):
        idx = torch.cat([idx, model(idx)[:, -1].argmax(-1, keepdim=True)], 1)
    return idx

def uret_onbellekli(model, idx, n, genislet="sdpa", **kw):
    """Ön doldurma: bütün istem tek ileri geçişte. Kod çözme: her adımda tek token, K ve V önbellekten."""
    onb = onbellek_kur(model, idx.size(0), idx.size(1) + n, **kw)
    logit = model(idx, onb=onb, genislet=genislet)[:, -1]
    for adim in range(n):
        sonraki = logit.argmax(-1, keepdim=True)
        idx = torch.cat([idx, sonraki], 1)
        if adim < n - 1:
            logit = model(sonraki, onb=onb, genislet=genislet)[:, -1]
    return idx, onb
```

**Önbellek sınıfı** (düz tampon, halka tamponu ve INT8 aynı sınıfta):

```
class KVOnbellek:
    """Katman başına ön ayrılmış K ve V tamponu (B, G, kapasite, dh). Anahtar RoPE ile DÖNDÜRÜLMÜŞ saklanır.
    pencere verilirse halka tamponu (kapasite = pencere); nicem=True ise INT8 + (token, grup) başına ölçek."""

    def __init__(self, M, B, G, dh, T_max, aygit, dtype=torch.float32, nicem=False, pencere=None):
        self.nicem, self.pencere, self.uzunluk = nicem, pencere, 0
        self.kap = pencere if pencere else T_max
        kd = torch.int8 if nicem else dtype
        sek = (B, G, self.kap, dh)
        self.K = [torch.zeros(sek, dtype=kd, device=aygit) for _ in range(M)]
        self.V = [torch.zeros(sek, dtype=kd, device=aygit) for _ in range(M)]
        self.sK = [torch.ones(B, G, self.kap, 1, device=aygit) for _ in range(M)] if nicem else None
        self.sV = [torch.ones(B, G, self.kap, 1, device=aygit) for _ in range(M)] if nicem else None

    def bayt(self):
        t = self.K + self.V + (self.sK + self.sV if self.nicem else [])
        return sum(x.numel() * x.element_size() for x in t)

    def _yaz(self, tampon, olcek, x, yer):
        if self.nicem:
            s = x.abs().amax(-1, keepdim=True).clamp_min(1e-8) / 127
            tampon[:, :, yer] = (x / s).round().clamp(-127, 127).to(torch.int8)
            olcek[:, :, yer] = s
        else:
            tampon[:, :, yer] = x

    def _oku(self, tampon, olcek, n):
        x = tampon[:, :, :n]
        return x.float() * olcek[:, :, :n] if self.nicem else x

    def ekle(self, l, k, v):
        """k, v: (B, G, T, dh), yeni token'lar. Dönen: dikkatin okuyacağı K, V."""
        T, P = k.size(2), self.uzunluk
        sk = self.sK[l] if self.nicem else None
        sv = self.sV[l] if self.nicem else None
        if self.pencere is None:
            yer = slice(P, P + T)
            self._yaz(self.K[l], sk, k, yer)
            self._yaz(self.V[l], sv, v, yer)
            return self._oku(self.K[l], sk, P + T), self._oku(self.V[l], sv, P + T)
        W = self.pencere
        assert T == 1 or P == 0, "pencereli önbellekte ön doldurma boş önbelleğe yapılır"
        yer = (torch.arange(P, P + T, device=k.device)[-W:]) % W        # mutlak konum mod W
        self._yaz(self.K[l], sk, k[:, :, -W:], yer)
        self._yaz(self.V[l], sv, v[:, :, -W:], yer)
        if T > 1:
            return k, v                                                # ön doldurma: taze K, V (bant maskesiyle)
        n = min(P + 1, W)
        return self._oku(self.K[l], sk, n), self._oku(self.V[l], sv, n)
```

**Gruplanmış dikkat, genişletmeden** (*h* = *G* *r*; sorgu (*B*, *G*, *r*, *T*, *d*ₖ) olarak görülür):

```
def grup_dikkat(q, K, V, maske=None, nedensel=False):
    """Gruplanmış dikkat, genişletmeden. q: (B, h, T, dh); K, V: (B, G, Tk, dh). h = G r; baş i, grup i // r'dir.
    Sorguları (B, G, r, T, dh) olarak görür: her grubun K'si r sorgu başı için BİR kez okunur."""
    B, h, T, dh = q.shape
    G, Tk = K.size(1), K.size(2)
    q5 = q.reshape(B, G, h // G, T, dh)
    s = torch.einsum("bgrtd,bgkd->bgrtk", q5, K) / math.sqrt(dh)
    if nedensel:
        maske = torch.ones(T, Tk, dtype=torch.bool, device=q.device).tril()
    if maske is not None:
        s = s.masked_fill(~maske, float("-inf"))
    return torch.einsum("bgrtk,bgkd->bgrtd", s.softmax(-1), V).reshape(B, h, T, dh)
```

**GQA'lı dikkat katmanı** (*G* = *h* MHA, *G* = 1 MQA; anahtar döndürülmüş saklanır, ofset `onb.uzunluk`):

```
class GQADikkat(nn.Module):
    """RoPE'li nedensel dikkat, h sorgu başı, G anahtar/değer başı (G = h: MHA, G = 1: MQA). Sapma yok."""

    def __init__(self, d, h, G, T_max=4096, b=10000.0):
        super().__init__()
        assert d % h == 0 and h % G == 0
        self.d, self.h, self.G, self.dh, self.r = d, h, G, d // h, h // G
        self.W_q = nn.Linear(d, d, bias=False)
        self.W_k = nn.Linear(d, G * self.dh, bias=False)
        self.W_v = nn.Linear(d, G * self.dh, bias=False)
        self.W_o = nn.Linear(d, d, bias=False)
        cos, sin = d7.rope_onbellek(T_max, self.dh, b)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def forward(self, x, onb=None, katman=0, ofset=0, pencere=None, genislet="sdpa"):
        B, T, d = x.shape
        q = self.W_q(x).view(B, T, self.h, self.dh).transpose(1, 2)        # (B, h, T, dh)
        k = self.W_k(x).view(B, T, self.G, self.dh).transpose(1, 2)        # (B, G, T, dh)
        v = self.W_v(x).view(B, T, self.G, self.dh).transpose(1, 2)
        cos, sin = self.cos[ofset:ofset + T], self.sin[ofset:ofset + T]
        q, k = d7.rope(q, cos, sin), d7.rope(k, cos, sin)                   # konum: ofset + 0..T-1
        P = 0
        if onb is None:
            K, V = k, v
        else:
            P = onb.uzunluk
            K, V = onb.ekle(katman, k, v)
            pencere = onb.pencere
        Tk = K.size(2)
        maske, nedensel = None, False
        if T > 1:
            if P == 0 and pencere is None:
                nedensel = True
            else:
                i = torch.arange(T, device=x.device)[:, None] + P
                j = torch.arange(Tk, device=x.device)[None, :]
                maske = j <= i
                if pencere:
                    maske &= j > i - pencere
        if genislet == "sdpa":
            o = F.scaled_dot_product_attention(q, K, V, attn_mask=maske, is_causal=nedensel, enable_gqa=self.G != self.h)
        elif genislet == "tekrar":
            o = F.scaled_dot_product_attention(q, K.repeat_interleave(self.r, 1), V.repeat_interleave(self.r, 1),
                                               attn_mask=maske, is_causal=nedensel)
        else:
            o = grup_dikkat(q, K, V, maske, nedensel)
        return self.W_o(o.transpose(1, 2).reshape(B, T, d))
```

**MHA'dan GQA'ya dönüşüm** (ortalama, ilk başlık ya da rastgele):

```
    @classmethod
    def gptden(cls, gpt, G, yontem="ortalama", dropout=0.0, tohum=0):
        """Ders 0008 GPT'sinden G anahtar/değer başlı model. yontem: 'ortalama' (GQA makalesi, Şekil 1), 'ilk', 'rastgele'."""
        c = gpt.cfg
        d, h, M = c["d"], c["h"], c["M"]
        dh, r = d // h, h // G
        h_ff = gpt.bloklar[0].ffn.W1.out_features
        m = cls(c["V"], d, h, M, G, h_ff, dropout).to(gpt.emb.weight.device)
        gen = torch.Generator().manual_seed(tohum)
        with torch.no_grad():
            m.emb.weight.copy_(gpt.emb.weight)
            m.son_norm.g.copy_(gpt.son_norm.g)
            for a, b in zip(m.bloklar, gpt.bloklar):
                a.norm1.g.copy_(b.norm1.g)
                a.norm2.g.copy_(b.norm2.g)
                for ad in ("W1", "W2", "W3"):
                    getattr(a.ffn, ad).weight.copy_(getattr(b.ffn, ad).weight)
                Wq, Wk, Wv = b.attn.W_qkv.weight.split(d, 0)
                a.attn.W_q.weight.copy_(Wq)
                a.attn.W_o.weight.copy_(b.attn.W_o.weight)
                for W, hedef in ((Wk, a.attn.W_k), (Wv, a.attn.W_v)):
                    Wb = W.reshape(G, r, dh, d)                              # satır = baş * dh + j; baş = grup * r + k
                    if yontem == "ortalama":
                        yeni = Wb.mean(1)
                    elif yontem == "ilk":
                        yeni = Wb[:, 0]
                    else:
                        yeni = (torch.randn(G, dh, d, generator=gen) * 0.02).to(W.device)
                    hedef.weight.copy_(yeni.reshape(G * dh, d))
        return m
```

**Bölümler ve doğrulamalar.**

1. Kurulum: Ders 0008'in 11 015 040 parametreli modeli, doğrulama kaybı 3,2828 (Ders 0008 ile aynı).
2. Elle örnek 1: üç adımın her ara sayısı ve iş sayımı (14 / 6 skor; 6 / 3 izdüşüm).
3. Doğrulama: `KVGPT(G=h)` ile Ders 0008'in `GPT`'si logit farkı 3,8×10⁻⁶. Ön doldurma 48 + kod çözme 80 adımlı önbellekli geçiş, tek geçişle 3,8×10⁻⁶ farkla aynı. Dört istem (2, 5, 2, 11 token) + 200 açgözlü token: önbelleksiz ve önbellekli dizi token token aynı (4/4). *B* = 8 batch'te 8/8 dizi aynı.
4. FLOP: *t* = 64, 128, 256 için tam geçiş ve kod çözme adımı, `FlopCounterMode` ile bire bir formül (1,447×10⁹ / 22,6×10⁶, 2,970×10⁹ / 23,2×10⁶, 6,241×10⁹ / 24,4×10⁶); oran tam *t*. 128 token'lık gerçek döngü 2 894 659 584 FLOP, formül aynı. *n* = 512 toplam: 3305,38 GFLOP'a karşı 12,48 (oran 264,8); *n* = 1024: 14859,51 ve 27,39 (oran 542,6).
5. Hız: FLOP oranı 65 ile 543 arası olduğu hâlde ölçülen hızlanma *B* = 1'de 0,79 ile 1,44, *B* = 16'da *n* = 512 için 1,92. Neden: 11 milyonluk modelde bir kod çözme adımı çekirdek başlatma ve Python yüküyle sınırlıdır. Kod çözme adımı 2,81 ms (355 token/s, *B* = 1); 256 token'lık ön doldurma 4,41 ms (58 067 token/s). *B* = 32'de ön doldurma 503 463 token/s, kod çözme 7865 token/s: ön doldurma token başına 64 kat ucuz.
6. Bellek: ölçülen önbellek baytı, formülle 8 kombinasyonda bire bir (*G* = 6: 4,50 MiB; *G* = 3: 2,25; *G* = 2: 1,50; *G* = 1: 0,75 MiB; *T* = 256, *B* = 1, float32). 7B ölçeği tablosu ve MLA sayıları.
7. Aritmetik yoğunluk ve mikro ölçüm: ridge 123 FLOP/bayt; kod çözme dikkati MHA'da 600-700 GB/s okur (kopyalama tavanı 646 GB/s). MHA → GQA-8 süre oranı 3,14 ile 4,59 (bayt oranı 4). `repeat_interleave` ile genişletmek 10-13 kat yavaş (*T* = 1024: 628,9 *μ*s'ye karşı 51,9 *μ*s).
8. RoPE: doğru ofsetle 3,8×10⁻⁶, yanlış ofsetle 7,669 logit farkı. RoPE'un ortalamayla değişmesi 2,4×10⁻⁷.
9. GQA: elle örnek 3'ün sayıları üç uygulamada aynı; GQA-3 ile "grup içinde ağırlıkları kopyalanmış MHA" farkı 0; parametre sayıları 11 015 040 − *M*·2 *d* (*h* − *G*) *d*ₖ ile bire bir.
10. Dönüşüm ve uptraining: başlık ortalaması *G* = 3'te kaybı 3,2828'den 3,8600'e, MQA'da 4,5488'e çıkarır. 150 adım uptraining sonra GQA-3 3,2603, MQA 3,2722 (dönüşümsüz denetim 3,2720). Dönüşümden hemen sonra "ilk başlık" ortalamadan iyi (3,6142 `<` 3,8600), eğitimden sonra kötü (MQA 3,3750 > 3,2722).
11. Pencere: *W* = 32, ön doldurma 20 ve 48 için halka tamponu ile bant maskeli tam geçiş farkı 3,8×10⁻⁶ ve 3,3×10⁻⁶; önbellek 4 kat küçük, *T*'den bağımsız.
12. INT8: logit farkı 0,037; NLL 3,0650 → 3,0652; önbellek float32'ye göre 3,76, fp16'ya göre 1,88 kat küçük; 4 istemde 480/480 açgözlü token aynı.
13. Dolgu: [5, 9, 17, 30] uzunluklu batch'te %49,2 israf; rastgele uzunluklarla %45-60.

Tam çıktı (`asama-7/kod/cikti/0013_cikti.txt`; GPU başka işlerle paylaşıldığı için süre ve token/s satırları çalıştırmadan çalıştırmaya değişir):

```

=== 1. Kurulum: Ders 0008 GPT'si, veri, tokenizer ===
Python 3.12.10, torch 2.15.0+cu132, aygıt NVIDIA GeForce RTX 5070 Ti
model: 11,015,040 parametre; V=1024, d=384, h=6, d_k=64, M=6, h_ff=1024, bağlam 256
doğrulama kaybı (bfloat16 autocast, Ders 0008 ile aynı) 3.2828

=== 2. Elle örnek: tek başlık, d_k=2, 3 token; önbelleksiz ve önbellekli ===
nedensel dikkat, tek geçiş: çıkış satırları
tensor([[1.0000, 2.0000],
        [2.3395, 3.3395],
        [3.5105, 4.5105]], dtype=torch.float64)
adım 1: önbellek K, V 1 satır; skor = q_1·K^T/√2 = [0.7071]; exp = [2.0281], toplam 2.0281
   ağırlık = [1.0]; çıkış = [1.0, 2.0]; tek geçişin 1. satırı = [1.0, 2.0]; fark 0.0e+00
adım 2: önbellek K, V 2 satır; skor = q_2·K^T/√2 = [0.0, 0.7071]; exp = [1.0, 2.0281], toplam 3.0281
   ağırlık = [0.3302, 0.6698]; çıkış = [2.3395, 3.3395]; tek geçişin 2. satırı = [2.3395, 3.3395]; fark 0.0e+00
adım 3: önbellek K, V 3 satır; skor = q_3·K^T/√2 = [0.7071, 0.7071, 1.4142]; exp = [2.0281, 2.0281, 4.1133], toplam 8.1695
   ağırlık = [0.2483, 0.2483, 0.5035]; çıkış = [3.5105, 4.5105]; tek geçişin 3. satırı = [3.5105, 4.5105]; fark 8.9e-16
hesaplanan skor sayısı (3 adım): önbelleksiz 14 = 1+4+9, önbellekli 6 = 1+2+3
K ve V izdüşümü yapılan token sayısı: önbelleksiz 6 = 1+2+3, önbellekli 3 = 3 (adım başına 1)
n=3: Σt² = 14, Σt = 6, oran 2.3 = (2n+1)/3 = 2.3
n=128: Σt² = 707,264, Σt = 8,256, oran 85.7 = (2n+1)/3 = 85.7
n=1024: Σt² = 358,438,400, Σt = 524,800, oran 683.0 = (2n+1)/3 = 683.0
elle örnek: her adımın önbellekli çıkışı tek geçişin satırıyla aynı GEÇTİ

=== 3. Doğrulama: KVGPT(G=h) = Ders 0008 GPT'si; önbellekli = önbelleksiz ===
KVGPT(G=6) ile gpt8.GPT logit farkı: 3.81e-06
KVGPT(G=h) = GPT (eşik 1e-4) GEÇTİ
önbellekli (48 ön doldurma + 80 kod çözme) ile tek geçiş logit farkı: 3.81e-06; önbellek uzunluğu 128
önbellekli logit = tam geçiş logit (eşik 1e-4) GEÇTİ
istem 'ROMEO:'                       (2 token) + 200 token: önbelleksiz = önbellekli True
istem 'To be, or not'                (5 token) + 200 token: önbelleksiz = önbellekli True
istem 'The king'                     (2 token) + 200 token: önbelleksiz = önbellekli True
istem 'First Citizen:\nBefore we proceed' (11 token) + 200 token: önbelleksiz = önbellekli True
açgözlü üretim, B=1: 4/4 istemde token token aynı GEÇTİ
açgözlü üretim, B=8 (8 istem x 8 token + 200): aynı: eşleşen dizi 8/8 GEÇTİ
örnek (önbellekli, açgözlü, 'ROMEO:' + 60 token):
  ROMEO: | Alas, my boy, and I'll be a word, | And I will be brief. |  | ROMEO: | Alas, my lord, | I will not be a man. |  | ROMEO: | Alas, my lord, I will not

=== 4. FLOP: adım başına maliyet O(T²) -> O(T) ===
t | tam geçiş FLOP (ölçülen) | formül | kod çözme adımı FLOP (ölçülen) | formül | oran
 64 |   1,447,034,880 |   1,447,034,880 |   22,609,920 |   22,609,920 | 64.0
t=64: ölçülen = formül (tam geçiş ve kod çözme adımı) GEÇTİ
128 |   2,969,567,232 |   2,969,567,232 |   23,199,744 |   23,199,744 | 128.0
t=128: ölçülen = formül (tam geçiş ve kod çözme adımı) GEÇTİ
256 |   6,241,124,352 |   6,241,124,352 |   24,379,392 |   24,379,392 | 256.0
t=256: ölçülen = formül (tam geçiş ve kod çözme adımı) GEÇTİ
n token üretim toplamı (1 token'lık istemden; ön doldurma 1 token):
n=  128: önbelleksiz     188.32 GFLOP; önbellekli     2.89 GFLOP; oran 65.1
n=  512: önbelleksiz    3305.38 GFLOP; önbellekli    12.48 GFLOP; oran 264.8
n= 1024: önbelleksiz   14859.51 GFLOP; önbellekli    27.39 GFLOP; oran 542.6
n=128 gerçek üretim döngüsü (1 ön doldurma + 127 kod çözme): ölçülen 2,894,659,584; formül Σ_t=1..128 2,894,659,584
üretim döngüsü FLOP = formül GEÇTİ

=== 5. Hız: token/s, ön doldurma ve kod çözme ===
--- B=1, 8 token'lık istemden n token (açgözlü, float32) ---
n=   32: önbelleksiz   0.184 s (      174 token/s); önbellekli   0.231 s (      139 token/s); hızlanma  0.79
n=   64: önbelleksiz   0.406 s (      157 token/s); önbellekli   0.431 s (      149 token/s); hızlanma  0.94
n=  128: önbelleksiz   1.165 s (      110 token/s); önbellekli   0.893 s (      143 token/s); hızlanma  1.30
n=  256: önbelleksiz   2.241 s (      114 token/s); önbellekli   1.964 s (      130 token/s); hızlanma  1.14
n=  512: önbelleksiz   3.681 s (      139 token/s); önbellekli   3.950 s (      130 token/s); hızlanma  0.93
n= 1024: önbelleksiz   6.751 s (      152 token/s); önbellekli   4.704 s (      218 token/s); hızlanma  1.44
--- B=16, 8 token'lık istemden n token (açgözlü, float32) ---
n=   32: önbelleksiz   0.130 s (     3943 token/s); önbellekli   0.131 s (     3904 token/s); hızlanma  0.99
n=   64: önbelleksiz   0.304 s (     3370 token/s); önbellekli   0.261 s (     3924 token/s); hızlanma  1.16
n=  128: önbelleksiz   0.603 s (     3395 token/s); önbellekli   0.581 s (     3525 token/s); hızlanma  1.04
n=  256: önbelleksiz   1.459 s (     2807 token/s); önbellekli   1.171 s (     3496 token/s); hızlanma  1.25
n=  512: önbelleksiz   4.604 s (     1779 token/s); önbellekli   2.393 s (     3424 token/s); hızlanma  1.92
--- ön doldurma ve kod çözme adımı (B=1, B=32), önbellek uzunluğu 255 ---
B= 1: ön doldurma 256 token    4.41 ms (    58067 token/s); kod çözme 1 adım   2.81 ms (    355 token/s)
B=32: ön doldurma 256 token   16.27 ms (   503463 token/s); kod çözme 1 adım   4.07 ms (   7865 token/s)
Not: model küçük (11 M); kod çözme adımı çekirdek başlatma ve Python yüküyle sınırlı, bellek bant genişliğiyle değil (Bölüm 7).

=== 6. Önbellek belleği: formül, ölçüm, 7B ölçeği ===
formül: bayt = 2 · M · G · d_k · T · B · bayt/eleman (2: K ve V)
G=6 (h/G=1), T=256, B= 1, float32: ölçülen    4,718,592 B =    4.50 MiB; formül    4,718,592
G=6 (h/G=1), T=256, B=16, float32: ölçülen   75,497,472 B =   72.00 MiB; formül   75,497,472
G=3 (h/G=2), T=256, B= 1, float32: ölçülen    2,359,296 B =    2.25 MiB; formül    2,359,296
G=3 (h/G=2), T=256, B=16, float32: ölçülen   37,748,736 B =   36.00 MiB; formül   37,748,736
G=2 (h/G=3), T=256, B= 1, float32: ölçülen    1,572,864 B =    1.50 MiB; formül    1,572,864
G=2 (h/G=3), T=256, B=16, float32: ölçülen   25,165,824 B =   24.00 MiB; formül   25,165,824
G=1 (h/G=6), T=256, B= 1, float32: ölçülen      786,432 B =    0.75 MiB; formül      786,432
G=1 (h/G=6), T=256, B=16, float32: ölçülen   12,582,912 B =   12.00 MiB; formül   12,582,912
ölçülen bayt = formül (8 kombinasyon) GEÇTİ
--- LLaMA-7B ölçekli yapılandırma: M=32, d=4096, h=32, d_k=128, h_ff=11008, V=32000 (yaygın yapılandırma; derste varsayım) ---
parametre 6,738,415,616 (6.738 milyar); fp16 ağırlık 13,476,831,232 B = 12.55 GiB
MHA (G=32) : token başına   524,288 B (  512.0 KiB); T=4096, B=1:  2.000 GiB; B=16:   32.00 GiB; MHA'ya oran  1.0
GQA-8      : token başına   131,072 B (  128.0 KiB); T=4096, B=1:  0.500 GiB; B=16:    8.00 GiB; MHA'ya oran  4.0
GQA-4      : token başına    65,536 B (   64.0 KiB); T=4096, B=1:  0.250 GiB; B=16:    4.00 GiB; MHA'ya oran  8.0
MQA (G=1)  : token başına    16,384 B (   16.0 KiB); T=4096, B=1:  0.062 GiB; B=16:    1.00 GiB; MHA'ya oran 32.0
önbellek = ağırlık eşitliği: MHA, T=4096 için B = 6.28 dizi; GQA-8 için B = 25.10
--- MLA fikri: K ve V yerine ortak gizil vektör c (boyut d_c) saklanır; K = c W_UK, V = c W_UV (çıkarımda yeniden kurulur) ---
d_c=512: token başına 512 eleman; MHA 2·h·d_k = 8192 eleman; oran 16.0; GQA-8 2·8·d_k = 2048
d_c=1024: token başına 1024 eleman; MHA 2·h·d_k = 8192 eleman; oran 8.0; GQA-8 2·8·d_k = 2048
--- küçük modelde aynı hesap (bu dersin modeli): G=6 MHA, G=2, G=1 ---
G=6: token başına 18,432 B (float32); T=256: 4.50 MiB
G=3: token başına 9,216 B (float32); T=256: 2.25 MiB
G=2: token başına 6,144 B (float32); T=256: 1.50 MiB
G=1: token başına 3,072 B (float32); T=256: 0.75 MiB

=== 7. Aritmetik yoğunluk ve bellek bant genişliği (ölçüm) ===
matris çarpımı 8192³ bfloat16: 79.4 TFLOP/s; kopyalama (256 MiB fp16, oku+yaz): 646 GB/s; köşe noktası (ridge) = 123 FLOP/bayt
aritmetik yoğunluk (FLOP/bayt, fp16, yalnız ağırlık ve K, V okuması):
  doğrusal katman, N token: 2·N·d² FLOP / (2·d² bayt) = N FLOP/bayt  -> ön doldurma N = B·T büyük; kod çözme N = B
    N=    1:     1 FLOP/bayt < köşe: bellek sınırlı
    N=   16:    16 FLOP/bayt < köşe: bellek sınırlı
    N=   64:    64 FLOP/bayt < köşe: bellek sınırlı
    N=  256:   256 FLOP/bayt >= köşe: hesap sınırlı
    N= 4096:  4096 FLOP/bayt >= köşe: hesap sınırlı
  kod çözme dikkati: 4·h·d_k·T FLOP / (2·G·d_k·T·2 bayt) = h/G FLOP/bayt
    h=32, G=32:  1.0 FLOP/bayt
    h=32, G= 8:  4.0 FLOP/bayt
    h=32, G= 4:  8.0 FLOP/bayt
    h=32, G= 1: 32.0 FLOP/bayt
--- kod çözme dikkati, tek katman, h=32, d_k=128, fp16, B=8, 1 sorgu ---
MHA grup                      : T=1024:   193.0 µs (  695 GB/s okuma); T=2048:   400.2 µs (  671 GB/s okuma); T=4096:   872.5 µs (  615 GB/s okuma); T=8192:  1694.6 µs (  634 GB/s okuma)
GQA-8 grup                    : T=1024:    61.5 µs (  546 GB/s okuma); T=2048:   108.5 µs (  618 GB/s okuma); T=4096:   194.7 µs (  689 GB/s okuma); T=8192:   368.9 µs (  728 GB/s okuma)
MQA grup                      : T=1024:    59.7 µs (   70 GB/s okuma); T=2048:    90.9 µs (   92 GB/s okuma); T=4096:   100.3 µs (  167 GB/s okuma); T=8192:    69.4 µs (  483 GB/s okuma)
GQA-8 sdpa(enable_gqa)        : T=1024:    51.9 µs (  647 GB/s okuma); T=2048:    95.2 µs (  705 GB/s okuma); T=4096:   182.5 µs (  736 GB/s okuma); T=8192:   426.4 µs (  630 GB/s okuma)
GQA-8 repeat_interleave+sdpa  : T=1024:   628.9 µs (   53 GB/s okuma); T=2048:  1077.0 µs (   62 GB/s okuma); T=4096:  2356.6 µs (   57 GB/s okuma); T=8192:  4521.8 µs (   59 GB/s okuma)
T=1024: süre oranı MHA/GQA-8 = 3.14 (bayt oranı 4), MHA/MQA = 3.23 (bayt oranı 32)
T=2048: süre oranı MHA/GQA-8 = 3.69 (bayt oranı 4), MHA/MQA = 4.40 (bayt oranı 32)
T=4096: süre oranı MHA/GQA-8 = 4.48 (bayt oranı 4), MHA/MQA = 8.70 (bayt oranı 32)
T=8192: süre oranı MHA/GQA-8 = 4.59 (bayt oranı 4), MHA/MQA = 24.41 (bayt oranı 32)
--- kod çözme adımı alt sınırı: (ağırlık + B · önbellek) / bant genişliği, 7B ölçeği, T=4096, fp16 ---
(bant genişliği: yukarıda ölçülen kopyalama 646 GB/s; ağırlık 13.48 GB; bir adım bütün ağırlığı bir kez okur)
MHA    B= 1: adım ≥   24.20 ms; dizi başına ≤   41.3 token/s; toplam ≤    41.3 token/s; önbellek payı %13.7
MHA    B=16: adım ≥   74.11 ms; dizi başına ≤   13.5 token/s; toplam ≤   215.9 token/s; önbellek payı %71.8
MHA    B=32: adım ≥  127.34 ms; dizi başına ≤    7.9 token/s; toplam ≤   251.3 token/s; önbellek payı %83.6
GQA-8  B= 1: adım ≥   21.71 ms; dizi başına ≤   46.1 token/s; toplam ≤    46.1 token/s; önbellek payı % 3.8
GQA-8  B=16: adım ≥   34.18 ms; dizi başına ≤   29.3 token/s; toplam ≤   468.0 token/s; önbellek payı %38.9
GQA-8  B=32: adım ≥   47.49 ms; dizi başına ≤   21.1 token/s; toplam ≤   673.8 token/s; önbellek payı %56.0
MQA    B= 1: adım ≥   20.98 ms; dizi başına ≤   47.7 token/s; toplam ≤    47.7 token/s; önbellek payı % 0.5
MQA    B=16: adım ≥   22.54 ms; dizi başına ≤   44.4 token/s; toplam ≤   709.8 token/s; önbellek payı % 7.4
MQA    B=32: adım ≥   24.20 ms; dizi başına ≤   41.3 token/s; toplam ≤  1322.1 token/s; önbellek payı %13.7

=== 8. RoPE ile önbellek: döndürülmüş anahtar, konum ofseti, ortalamayla değişme ===
doğru konum ofseti (ofset = önbellek uzunluğu): en büyük logit farkı 3.81e-06
yanlış ofset (her kod çözme adımında 0): en büyük logit farkı 7.669
doğru ofset eşit, yanlış ofset bozar GEÇTİ
RoPE doğrusal: R(ortalama(k1,k2)) ile ortalama(R k1, R k2) farkı 2.38e-07
başlık ortalaması ile RoPE sırası değişmez (eşik 1e-5) GEÇTİ

=== 9. GQA: şekiller, repeat_interleave, eşdeğerlikler ===
--- elle örnek: h=4 sorgu başı, G=2 anahtar/değer başı, d_k=2, 2 anahtar, tek sorgu konumu ---
grup eşlemesi: baş i -> grup i // r, r = h/G = 2: [0, 0, 1, 1]
baş 0: grup 0; skor [0.7071, 0.0]; ağırlık [0.6698, 0.3302]; çıkış [0.6698, 0.3302]
baş 1: grup 0; skor [0.0, 0.7071]; ağırlık [0.3302, 0.6698]; çıkış [0.3302, 0.6698]
baş 2: grup 1; skor [1.4142, 0.0]; ağırlık [0.8044, 0.1956]; çıkış [1.6089, 0.7823]
baş 3: grup 1; skor [0.0, 1.4142]; ağırlık [0.1956, 0.8044]; çıkış [0.3911, 3.2177]
repeat_interleave ile K'nın baş sırası (grup 0, 0, 1, 1): [1.0, 1.0, 1.0, 1.0] (K[b,:,0,0] ilk bileşen)
elle = repeat_interleave: 0.0e+00; elle = grup einsum: 0.0e+00; elle = sdpa(enable_gqa): 0.0e+00
üç uygulama elle hesapla aynı GEÇTİ
G=3: sdpa(enable_gqa) / repeat_interleave / grup einsum logit farkları: 0.00e+00, 3.81e-06
G=1: sdpa(enable_gqa) / repeat_interleave / grup einsum logit farkları: 0.00e+00, 2.38e-06
GQA-3 ile 'her grupta K, V ağırlıkları kopyalanmış MHA' logit farkı: 0.00e+00
GQA = ağırlıkları paylaşan MHA (eşik 1e-4) GEÇTİ
--- parametre sayıları (W_q, W_o değişmez; W_k ve W_v küçülür) ---
G=6: toplam 11,015,040; W_k+W_v 1,769,472; MHA'ya göre fark 0
G=3: toplam 10,130,304; W_k+W_v 884,736; MHA'ya göre fark 884,736
G=2: toplam 9,835,392; W_k+W_v 589,824; MHA'ya göre fark 1,179,648
G=1: toplam 9,540,480; W_k+W_v 294,912; MHA'ya göre fark 1,474,560
parametre = 11,015,040 − M·2·d·(h−G)·d_k GEÇTİ

=== 10. MHA'dan GQA'ya dönüşüm: başlık ortalaması ve kısa uptraining ===
doğrulama kaybı (bfloat16 autocast, tüm doğrulama kümesi), dönüşümden hemen sonra:
MHA (G=6, özgün): 3.2828
G=3: ortalama 3.8600; ilk 3.6142; rastgele 4.6162
G=2: ortalama 4.3096; ilk 4.1170; rastgele 4.6064
G=1: ortalama 4.5488; ilk 4.4638; rastgele 4.6245
--- kısa uptraining: 150 adım, B=32, T=256, lr 3e-4 -> 3e-5 (kosinüs), dropout 0.2, bfloat16; aynı veri sırası ---
MHA denetim (dönüşümsüz)  : adım 0: 3.2828, adım 25: 3.3107, adım 50: 3.3076, adım 75: 3.2958, adım 100: 3.2789, adım 125: 3.2722, adım 150: 3.2720; en iyi 3.2720
GQA-3 ortalama            : adım 0: 3.8600, adım 25: 3.3368, adım 50: 3.3191, adım 75: 3.2928, adım 100: 3.2721, adım 125: 3.2636, adım 150: 3.2603; en iyi 3.2603
MQA ortalama              : adım 0: 4.5488, adım 25: 3.5553, adım 50: 3.3906, adım 75: 3.3347, adım 100: 3.2923, adım 125: 3.2759, adım 150: 3.2722; en iyi 3.2722
MQA ilk başlık            : adım 0: 4.4638, adım 25: 3.7676, adım 50: 3.6477, adım 75: 3.5060, adım 100: 3.4081, adım 125: 3.3832, adım 150: 3.3750; en iyi 3.3750

=== 11. Kayan pencere: halka tamponlu önbellek ===
pencere W=32, ön doldurma 20: bant maskeli tam geçişle logit farkı 3.81e-06; önbellek 589,824 B
halka tamponlu önbellek = bant maskeli tam geçiş (P0=20) GEÇTİ
pencere W=32, ön doldurma 48: bant maskeli tam geçişle logit farkı 3.34e-06; önbellek 589,824 B
halka tamponlu önbellek = bant maskeli tam geçiş (P0=48) GEÇTİ
pencereli önbellek 589,824 B; tam önbellek (T=128) 2,359,296 B; oran 4.0
pencereli önbellek T'den bağımsız: T_max=100000 verilse de 589,824 B
pencereli çıkış ile tam dikkat çıkışı farkı (model tam dikkatle eğitildi): 2.461; ilk W konumda fark 0.0e+00

=== 12. INT8 önbellek: token ve grup başına mutlak-en-büyük ölçek ===
INT8 önbellek: en büyük logit farkı 0.037; konum başına ortalama toplam değişim uzaklığı 0.00138
aynı 79 konumda NLL: tam 3.0650, INT8 önbellek 3.0652
bayt (T=128, B=1): float32 2,359,296; INT8 + float32 ölçek 626,688; oran 3.76; fp16'ya göre 1.88
istem 0: 120 açgözlü token'dan 120 aynı; ilk ayrışma adımı -1
istem 1: 120 açgözlü token'dan 120 aynı; ilk ayrışma adımı -1
istem 2: 120 açgözlü token'dan 120 aynı; ilk ayrışma adımı -1
istem 3: 120 açgözlü token'dan 120 aynı; ilk ayrışma adımı -1
toplam eşleşme 480/480 = %100.0

=== 13. Batch'te farklı uzunluk: dolgu israfı (Ders 0016'ya köprü) ===
istem uzunlukları [5, 9, 17, 30]; en uzununa dolgu T=30; gereken önbellek konumu 61, ayrılan 120; israf %49.2
B=8: rastgele uzunluklar 16-2048, ortalama 704, en uzun 1744; dolgulu ayırma 13,952 konum, gereken 5,629; israf %59.7
B=32: rastgele uzunluklar 16-2048, ortalama 1092, en uzun 1988; dolgulu ayırma 63,616 konum, gereken 34,948; israf %45.1
dolgu konumları: soldan dolguda konum ofseti dizi başına farklı olmalı ve dikkat maskesi dolgu anahtarlarını kapatmalı (Ders 0016'da bloklarla çözülür)

=== 14. Şekiller ===
şekiller: 0013_hiz_bellek.png, 0013_uptraining.png

toplam süre 150 s; tepe GPU belleği: 1.45 GiB
```

![Üretim hızı, önbellek belleği ve kod çözme dikkati süresi](gorsel/k2-sek-03.png)

*Şekil 3. Solda 11 milyonluk modelde token/s: önbelleksiz (kesikli) ve önbellekli (düz), *B* = 1 ve *B* = 16. Fark küçük model ve çekirdek başlatma yükü yüzünden FLOP oranından çok küçüktür. Ortada 7B ölçeğinde önbellek belleği (fp16, *B* = 1) ve ağırlık çizgisi. Sağda tek katman kod çözme dikkati süresi (*h* = 32, *d*ₖ = 128, *B* = 8, fp16): MHA *T* ile doğrusal artar, GQA-8 dörtte biri, MQA taban gecikmeye (çekirdek başlatma) yaslanır.*

![Dönüşümden sonraki kayıp ve uptraining eğrileri](gorsel/k2-sek-04.png)

*Şekil 4. Solda MHA'dan başlık ortalaması (yeşil) ve ilk başlık (kırmızı) ile yapılan dönüşümden hemen sonra doğrulama kaybı. Sağda 150 adımlık uptraining: GQA-3 ve MQA (ortalama) MHA denetimine yaklaşır; MQA "ilk başlık" 3,375'te kalır.*

### Sık yapılan hatalar

**Hata 1: Yeni token'a yanlış konum ofseti vermek.** Belirti: önbellekli üretim saçmalar, ama ön doldurma doğru görünür. Neden: kod çözme adımında `ofset = 0` bırakılırsa yeni token konum 0'da döner; geçmiş anahtarlar doğru konumlarında. Göreli uzaklıklar bozulur (Bölüm 5, adım 3). Ölçüm: ofset 0 verilince en büyük logit farkı 7,669; doğru ofsetle 3,8×10⁻⁶. Çözüm: ofseti önbellek uzunluğundan türet, elle verme; önbellekli ve önbelleksiz üretimi her yeni mimaride karşılaştır.

**Hata 2: FLOP oranından hız beklemek.** Belirti: önbellek eklendi, süre neredeyse değişmedi. Neden: FLOP oranı 542 (*n* = 1024) ama kod çözme adımı bellek ve çekirdek başlatmasıyla sınırlı; hesap azalması süreye yansımaz (Bölüm 3, adım 5). Ölçüm: *B* = 1, *n* = 1024 için hızlanma 1,44; *n* = 32 için 0,79 (önbellek yazma ve okuma yükü kazancı aştı). Çözüm: önbellek için FLOP değil bayt ve çekirdek sayısını ölç; büyük modelde ve uzun bağlamda ölç.

**Hata 3: GQA'da K ve V'yi genişletip saklamak ya da okumak.** Belirti: GQA modeli MHA'dan neredeyse hızlı değil ve bellek aynı. Neden: `repeat_interleave` önbelleği *r* kat büyütür; okuma baytı yeniden MHA'daki kadar olur. Ölçüm: GQA-8, genişletmeyle *T* = 1024 için 628,9 *μ*s; genişletmesiz `enable_gqa` ile 51,9 *μ*s. Çözüm: önbelleğe *G* başlıkla yaz; sorguyu (*B*, *G*, *r*, …) olarak gruplayarak oku.

**Hata 4: Baş-grup eşlemesini ters kurmak.** Belirti: dönüşümden sonra kayıp beklenenden çok yüksek. Neden: baş *i*, ⌊*i*/*r*⌋ grubunu kullanmalıdır (*h* = 4, *G* = 2 için (0, 0, 1, 1)). `K.repeat(1, r, 1, 1)` ise (0, 1, 0, 1) üretir: farklı bir eşleme. Dönüşümde ortalanan başlık blokları ile çalışma anındaki eşleme aynı olmalı. Bu hatanın kayıp etkisi derste ölçülmedi; çıktıdaki doğru eşleme `[0, 0, 1, 1]`. Çözüm: `repeat_interleave` ya da `reshape(B, G, r, ...)` kullan.

**Hata 5: Dönüşüm yöntemini dönüşümden hemen sonraki kayba bakarak seçmek.** Belirti: eğitimsiz kayıpta "ilk başlık" iyi görünür, sonradan geride kalır. Ölçüm: *G* = 3 için ilk başlık 3,6142, ortalama 3,8600 (ilk daha iyi); 150 adım sonra MQA ortalama 3,2722, ilk başlık 3,3750. Olası neden (derste sınanmadı): ilk başlık bir başlığın bilgisini tam korur, ortalama hepsini bulanıklaştırır; uptraining sonrası ortalamanın hepsini kapsaması öne çıkar. Makalede sıralama (Şekil 4) ortalama > ilk > rastgele. Çözüm: yöntemi uptraining sonrası karşılaştır.

**Hata 6: Eğitilmiş tam dikkatli modele pencere uygulamak.** Belirti: ilk *W* token iyi, sonrası bozulur. Ölçüm: ilk 32 konumda fark 0; tüm konumlarda logit farkı 2,461. Neden: model bütün geçmişe bakmayı öğrenmişti; pencere başka bir fonksiyondur. Çözüm: pencereyi eğitimde de kullan; halka tamponunun doğruluğunu bant maskeli tam geçişle karşılaştır (kod bunu yapar).

**Hata 7: Önbelleği en uzun diziye göre ayırmak.** Belirti: bellek dolu, GPU boş. Neden: dolgu israfı. Ölçüm: uzunluk [5, 9, 17, 30]: 120 yuva ayrılır, 61 gerekir (%49,2 israf). Çözüm: bloklu önbellek (Ders 0016).

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** *M* = 32, *h* = 32, *h*ₖᵥ = 8, *d*ₖ = 128, *T* = 4096, *B* = 1, fp16. KV önbellek belleği nedir?

a) 2 GiB

b) 0,5 GiB

c) 64 MiB

d) 1 GiB

**Soru 2.** Bu dersin modelinde *t* = 256 için, bütün öneki yeniden işleyen adımın FLOP'unun KV önbellekli kod çözme adımına oranı kaçtır ve neden?

a) Yaklaşık 2; yalnız dikkat *t*²'den *t*'ye iner

b) Yaklaşık 16; √*t*

c) Tam 256; `F_tam (t) = t·F_kod (t)`

d) 65 536; her adım *t*² katı iş yapar

**Soru 3.** Köşe noktası *I*\* ≈ 123 FLOP/bayt olan GPU'da fp16 ağırlıklı doğrusal katman, *B* = 8 diziyle kod çözmede çalışır. Sınırlayıcı kaynak nedir?

a) Bellek bant genişliği: `I≈ B = 8 < 123`

b) Hesap gücü: *I* ≈ *B*·123

c) Hesap gücü: tek token olduğu için işlem az olmasına rağmen

d) Hiçbiri: *B* = 8 ön doldurma sayılır

**Soru 4.** Önbellekte 100 token var. Yeni (101.) token'ın RoPE konumu ve ofseti nedir (0 tabanlı)?

a) Konum 0; ofset 0

b) Konum 101; ofset 101

c) Konum 99; ofset 99

d) Konum 100; ofset 100 (önbellek uzunluğu)

**Soru 5.** MHA'dan GQA'ya dönüşümde bir grubun iki başlığının `W_K` satırı (2, 4) ve (6, 0)'dır. Makalenin ortalama kuralı hangi satırı verir ve neden?

a) (8, 4); toplam, çünkü iki başlığın bilgisi korunur

b) (4, 2); ortalama, iki satıra Frobenius uzaklığı toplamını en aza indirir

c) (2, 4); ilk başlık, sonuncu bilgiye zarar verir

d) (3, 1); ortalamanın yarısı, ölçeği korumak için

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

### Kendin yap

1. **Önbellek belleği.** *M* = 40, *h* = 40, *d*ₖ = 128, *T* = 8192, *B* = 4, fp16. MHA, GQA-8 ve MQA için önbellek belleğini hesapla. MHA için 80 GB'lık bir GPU'da 13 milyar parametreli fp16 ağırlıkla (26 GB) bu batch sığar mı?

**Cevap:**

Genel: 2·40·*h*ₖᵥ·128·8192·4·2 = *h*ₖᵥ·671 088 640 bayt.

GQA-8: 8·671 088 640 = 5 368 709 120 bayt = 5,000 GiB. MHA (*h*ₖᵥ = 40): 26 843 545 600 bayt = 25,000 GiB. MQA: 671 088 640 bayt = 0,625 GiB.

MHA: ağırlık 26 GB = 24,2 GiB, önbellek 25 GiB, toplam ≈ 49,2 GiB; 80 GB'a (74,5 GiB) sığar, ama etkinlikler ve çalışma belleği için yer kalır (≈ 25 GiB). Batch'i *B* = 8'e çıkarırsan önbellek 50 GiB olur ve toplam 74,2 GiB ile sınırda kalır. GQA-8'de *B* = 8 için 10 GiB: sığar.

```
M, d_k, T, B, s = 40, 128, 8192, 4, 2
for ad, h_kv in (("MHA", 40), ("GQA-8", 8), ("MQA", 1)):
    bayt = 2 * M * h_kv * d_k * T * B * s
    print(ad, bayt, bayt / 2**30)
```

1. **Köşe noktası ve batch.** Bir GPU'nun tepe hesap gücü 80 TFLOP/s, bant genişliği 650 GB/s. fp16 ağırlıkla doğrusal katman kod çözmede hangi batch'ten sonra hesap sınırlı olur? *h* = 32, *G* = 8 dikkati için batch bunu değiştirir mi? **Cevap:**  *I*\* = 80×10¹²/(650×10⁹) = 123,1 FLOP/bayt. Doğrusal katman *I* ≈ *N* = *B* (Bölüm 3, adım 2). B ≳ 123'ten sonra hesap sınırlı olur; ondan küçük her batch bellek sınırlı. Dikkat için *I* = *h*/*G* = 4 FLOP/bayt ve *B*'den bağımsız (her dizinin kendi *K*, *V*'si var). Batch'i ne kadar büyütürsen büyüt kod çözme dikkati bellek sınırlı kalır; *G* küçültmek *I*'yı *h*/*G*'ye çıkarır (MQA'da 32), yine 123'ün altında. Pratik sonuç: büyük batch ağırlık okumasını paylaşır, ama *B* arttıkça toplam bayt içinde önbellek payı büyür (Bölüm 7 çıktısı: MHA, *B* = 32, önbellek payı %83,6).
2. **Halka tamponu.** *W* = 4, konumlar 0, …, 9 sırayla yazılır. Son durumda 4 yuvanın içeriği nedir? *j* = 9'daki yeni token hangi konumlara bakar?

**Cevap:**

Yuva = j mod 4. Her yuvada en son yazılan kayıt kalır: yuva 0 ← 8, yuva 1 ← 9, yuva 2 ← 6, yuva 3 ← 7. İçerik [8, 9, 6, 7].

*j* = 9, pencere 4: 9, 8, 7, 6 konumlarına bakar; yuvalarda tam bunlar var, sırası karışık. Softmax toplamı sıraya duyarsız, konum bilgisi döndürülmüş *k*'da.

```
W = 4
yuva = [None] * W
for j in range(10):
    yuva[j % W] = j
print(yuva)   # [8, 9, 6, 7]
```

**Medium yazısı fikri.** Başlık: "KV önbellek: 542 kat az FLOP, ama neden 1,4 kat hızlanma?" Üç şekil: (1) Şekil 1 gibi önbelleksiz ve önbellekli adım; (2) Şekil 3 sağ panel: MHA, GQA-8 ve MQA'da kod çözme dikkati süresi; (3) Şekil 4: başlık ortalamasının kaybı ve 150 adımda kapanması.

## Konu 3: FlashAttention: çevrimiçi softmax ve döşeme

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 0003).** Tek başlıkta dizi uzunluğu *T* = 4096 için skor matrisi *QK*ᵀ kaç elemandır? fp16'da kaç MiB tutar?

**Soru 2 (Ders 0013).** Aritmetik yoğunluk nedir ve köşe noktasının altındaki işlem neden bellek sınırlıdır?

**Soru 3 (Ders 0003).** *y* = softmax(*x*) için Jacobian nedir? ∂*L*/∂*x* için hangi vektör çarpımı yeter?

### Neden gerekli

Ders 0003'ün dikkati *S* = *QK*ᵀ ve *P* = softmax(*S*) matrislerini *T*×*T* boyutunda bellekte kurar. Üç sonuç doğar:

- **Bellek duvarı.** Tek başlık, *T* = 8192, fp16: *S* ve *P* 128 MiB'er. Bu derste ölçüldü: 8 başlık, *T* = 8192, ileri geçişte girdilerin ötesinde ayrılan tepe bellek standart dikkatte 2112 MB, SDPA flash arka ucunda 8,3 MB. Standart yol *T* iki katına çıkınca 4 kat bellek ister (ölçüm: *T* = 4096'da 548 MB, *T* = 8192'de 2112 MB); flash yol *T* = 32768'de 33 MB'ta kaldı (*T* ile doğrusal).
- **Hız.** *T*×*T* matrislerin HBM'e yazılıp geri okunması süreyi belirler; FLOP değil. FlashAttention makalesinin Şekil 2'sinde (GPT-2 medium, A100) FLOP'lar 66,6'dan 75,2 GFLOP'a *artar*, HBM trafiği 40,3'ten 4,4 GB'a iner, süre 41,7'den 7,3 ms'ye düşer.
- **Eşdeğerlik.** Bu kazanç yaklaşıklıkla gelmez. Sonuç aynı sayılardır (bu derste farklar 10⁻¹⁶, float64). Uzun bağlam (Ders 0005-0006 ve 0013) ancak *T*² belleği kalktığı için mümkün olur.

Bu ders algoritmayı NumPy'de sıfırdan yazar ve doğrular. Gerçek hızı veren birleştirilmiş CUDA çekirdeğini yazmayız (Triton bu ortamda yok); hızı PyTorch'un hazır arka uçlarında ölçeriz. Ders 0015 nicemlemeyi, Ders 0016 PagedAttention'ı anlatır; ikisi de bu dersin kazandığı belleğin üstüne kurulur.

### Sezgi

Tezgâh benzetmesi: HBM büyük ama uzaktaki depo, SRAM tezgâhın üstü. Standart dikkat her ara sonucu depoya yazıp geri alır. FlashAttention *Q*, *K*, *V*'yi bloklar hâlinde tezgâha taşır, bütün işi orada bitirir, depoya yalnız son çıkışı yazar. Güçlük softmax'tadır: satırın tamamını görmeden normalleştirilemez. Çevrimiçi softmax bu engeli kaldırır: her satır için "şimdiye kadarki en büyük skor" ve "şimdiye kadarki toplam" tutulur; yeni blok gelince eski toplam ve eski çıkış düzeltilir.

![HBM ve SRAM arasında döşeme: K ve V blokları dışta, Q blokları içte](gorsel/k3-sek-01.png)

*Şekil 1. Döşeme. Mavi: SRAM'e alınan bloklar. Skor bloğu *A*ᵢⱼ (şekilde S\_ij) yalnız SRAM'de kurulur ve atılır. HBM'e yalnız *O*ᵢ ve satır istatistikleri geri yazılır (FlashAttention Algoritma 1).*

![Çevrimiçi softmax: iki blokta koşan m ve l ile çıkışın yeniden ölçeklenmesi](gorsel/k3-sek-02.png)

*Şekil 2. İki bloklu çevrimiçi softmax. Blok 1'den sonra (*m*, ℓ, *O*) = (2; 1,3679; (0,7311; 0,5379)). Blok 2 en büyüğü 3'e çıkarır; eski ℓ ve eski *O*, *e*²⁻³ = 0,3679 ile ölçeklenip yeni bloğun katkısı eklenir. Sayılar Bölüm "Elle örnek"te tek tek türetilir ve kodla doğrulanır.*

![Nedensel maskede 4x4 blok ızgarasında hesaplanan ve atlanan bloklar](gorsel/k3-sek-03.png)

*Şekil 3. Nedensel maskede blok atlama. Köşegenin üstündeki bloklar *j*ₘᵢₙ > *i*ₘₐₓ olduğundan hiç hesaplanmaz; her satırda maske yalnız köşegen blokta uygulanır (FlashAttention-2 §3.1.1).*

### Matematik: adım adım

Kaynaklar: Milakov, Gimelshein, *Online normalizer calculation for softmax* (1805.02867: denklem (1), (2), Algoritma 1-3, Teorem 1); Dao ve ark., *FlashAttention* (2205.14135: §2.1, §3.1, Algoritma 0, 1, 2, Teorem 2, Ek B.2 denklem (1)-(6), Ek B.3, Ek C); Dao, *FlashAttention-2* (2307.08691: §2.3, §3.1.1, §3.2, §3.3). Aritmetik yoğunluk, IO sayımı örnekleri, sabitler ve PyTorch arka ucu kısmı bu makalelerde yok ya da farklı sabitlerle var; bu derste türetilir ve her biri kodla doğrulanır.

**Gösterim.** Dizi uzunluğu *T* (makalelerde *N*), başlık boyutu *d*, ölçek *τ* = 1/√*d*. Skor matrisi *A* = *τQK*ᵀ (makalelerde *S*); SRAM boyutu *S* eleman (makalelerde *M*; bu dersin dizisinde *M* katman sayısıdır). Logsumexp lseᵢ (makalelerde *L*; bu dizide *L* kayıptır). Blok boyutları *B*ᵣ (sorgu), `B_c` (anahtar); bu derste batch yok. Birim: "eleman"; bayt için fp16'da 2 ile çarp.

#### Bölüm 1. GPU bellek hiyerarşisi (tek paragraf)

FlashAttention §2.1: A100'de 40-80 GB HBM var, bant genişliği 1,5-2,0 TB/s; SM başına 192 KB çip üstü SRAM var (108 SM), bant genişliği yaklaşık 19 TB/s. SRAM HBM'den bir mertebe hızlı, birkaç mertebe küçüktür. Bir çekirdek girdiyi HBM'den yazmaç ve SRAM'e yükler, hesaplar, çıktıyı HBM'e yazar. İşlem, hesaba göre bellek erişimi baskınsa *bellek sınırlı*dır. Ayrıntı (önbellek satırları, birleşik erişim, doluluk) Aşama 8, Ders 0001 ve 0003'te; bu ders ona dayanmaz.

#### Bölüm 2. Standart dikkatin IO maliyeti (Algoritma 0)

![Türetme kartı: Bölüm 2. Standart dikkatin IO maliyeti (Algoritma 0)](gorsel/k3-tur-01.png)

*Türetme kartı: Bölüm 2. Standart dikkatin IO maliyeti (Algoritma 0) (adımlar numaralı).*

#### Bölüm 3. Saf, güvenli ve çevrimiçi softmax

![Türetme kartı: Bölüm 3. Saf, güvenli ve çevrimiçi softmax](gorsel/k3-tur-02.png)

*Türetme kartı: Bölüm 3. Saf, güvenli ve çevrimiçi softmax (adımlar numaralı).*

#### Bölüm 4. Blok birleştirme: softmax'ın cebirsel toplaması

FlashAttention §3.1, `x∈ℝ^B` için: *m*(*x*) = maxᵢ *x*ᵢ, `f(x) = (e^(x_1−m(x)), …, e^(x_B−m(x)))`, ℓ(*x*) = Σᵢ *f*(*x*)ᵢ, softmax(*x*) = *f*(*x*)/ℓ(*x*).

![Türetme kartı: Bölüm 4. Blok birleştirme: softmax'ın cebirsel toplaması](gorsel/k3-tur-03.png)

*Türetme kartı: Bölüm 4. Blok birleştirme: softmax'ın cebirsel toplaması (adımlar numaralı).*

#### Bölüm 5. Çıkış birikimi: `e^(m_(eski)−m_(yeni))` ile yeniden ölçekleme

Hedef: bir sorgu satırı *i* için *O*ᵢ = Σⱼ *P*ᵢⱼ*v*ⱼ, `P_ij = e^(A_ij−m)/ℓ`. Bloklar `j = 1, 2, …, T_c` sırayla gelir. *O*⁽ʲ⁾, ilk *j* bloğa göre normalleşmiş çıkıştır.

![Türetme kartı: Bölüm 5. Çıkış birikimi: e^(m_(eski)−m_(yeni)) ile yeniden ölçekleme](gorsel/k3-tur-04.png)

*Türetme kartı: Bölüm 5. Çıkış birikimi: e^(m\_(eski)−m\_(yeni)) ile yeniden ölçekleme (adımlar numaralı).*

#### Bölüm 6. Döşeme ve döngü düzeni

![Türetme kartı: Bölüm 6. Döşeme ve döngü düzeni](gorsel/k3-tur-05.png)

*Türetme kartı: Bölüm 6. Döşeme ve döngü düzeni (adımlar numaralı).*

#### Bölüm 7. IO karmaşıklığı (Teorem 2)

![Türetme kartı: Bölüm 7. IO karmaşıklığı (Teorem 2)](gorsel/k3-tur-06.png)

*Türetme kartı: Bölüm 7. IO karmaşıklığı (Teorem 2) (adımlar numaralı).*

#### Bölüm 8. Geri geçiş: *P* saklanmaz, yeniden hesaplanır

![Türetme kartı: Bölüm 8. Geri geçiş: P saklanmaz, yeniden hesaplanır](gorsel/k3-tur-07.png)

*Türetme kartı: Bölüm 8. Geri geçiş: P saklanmaz, yeniden hesaplanır (adımlar numaralı).*

#### Bölüm 9. Nedensel maske ve blok atlama

![Türetme kartı: Bölüm 9. Nedensel maske ve blok atlama](gorsel/k3-tur-08.png)

*Türetme kartı: Bölüm 9. Nedensel maske ve blok atlama (adımlar numaralı).*

#### Bölüm 10. FlashAttention-2: iş bölümü

![Türetme kartı: Bölüm 10. FlashAttention-2: iş bölümü](gorsel/k3-tur-09.png)

*Türetme kartı: Bölüm 10. FlashAttention-2: iş bölümü (adımlar numaralı).*

#### Bölüm 11. Tam dikkat: yaklaşık yöntemlerden farkı

![Türetme kartı: Bölüm 11. Tam dikkat: yaklaşık yöntemlerden farkı](gorsel/k3-tur-10.png)

*Türetme kartı: Bölüm 11. Tam dikkat: yaklaşık yöntemlerden farkı (adımlar numaralı).*

#### Bölüm 12. PyTorch: `scaled_dot_product_attention` arka uç seçimi

![Türetme kartı: Bölüm 12. PyTorch: scaled_dot_product_attention arka uç seçimi](gorsel/k3-tur-11.png)

*Türetme kartı: Bölüm 12. PyTorch: scaled\_dot\_product\_attention arka uç seçimi (adımlar numaralı).*

### Elle örnek

#### Örnek 1: iki bloklu, dört skorluk dizide çevrimiçi softmax (*d* = 2)

Skorlar *s* = (2, 1, 3, 0) (ölçek zaten uygulanmış); *v*₁ = (1, 0), *v*₂ = (0, 2), *v*₃ = (3, 1), *v*₄ = (2, 4). Bloklar: {1, 2} ve {3, 4}.

![Türetme kartı: Örnek 1: iki bloklu, dört skorluk dizide çevrimiçi softmax (d = 2)](gorsel/k3-tur-12.png)

*Türetme kartı: Örnek 1: iki bloklu, dört skorluk dizide çevrimiçi softmax (d = 2) (adımlar numaralı).*

#### Örnek 2: HBM erişim sayımı, *T* = 1024, *d* = 64, *S* = 51 200

![Türetme kartı: Örnek 2: HBM erişim sayımı, T = 1024, d = 64, S = 51 200](gorsel/k3-tur-13.png)

*Türetme kartı: Örnek 2: HBM erişim sayımı, T = 1024, d = 64, S = 51 200 (adımlar numaralı).*

#### Örnek 3: nedensel blok sayımı, *T*ᵣ = 4

Izgara 4×4 = 16 blok. *i* = 1: 1 blok, *i* = 2: 2, *i* = 3: 3, *i* = 4: 4. Toplam 10 hesaplanır, 6 atlanır; oran 10/16 = 0,625 (Şekil 3). *T*ᵣ = 8 için 36/64 = 0,5625; *T*ᵣ = 16 için 136/256 = 0,5312. Kod çıktıları aynı.

#### Örnek 4: fp16 taşması

ln 65504 = 11,0899. *x* = 12 için *e*¹² = 162 754,8 > 65 504: ∞. Güvenli softmax'ta en büyük girdi *e*⁰ = 1 olur: taşma yok. Çevrimiçi softmax'ta `e^(m−m^(yeni)) ≤ 1`: ölçekleyici de taşmaz.

### Kod: sıfırdan ve doğrulama

Dosya: `asama-7/kod/0014_flashattention.py`. Çalıştırma (depo kökünden): `python araclar\gpu_calistir.py asama-7\.venv-gpu\Scripts\python.exe -X utf8 asama-7\kod\0014_flashattention.py > asama-7\kod\cikti\0014_cikti.txt`. Tek GPU, tohum sabit; çalışma süresi yaklaşık 15 saniye (kapıda kuyruk beklemesi hariç); tepe GPU belleği 2,10 GiB.

**Önemli sınırlar.** (1) FlashAttention'ın gerçek hızı tek bir birleştirilmiş CUDA/Triton çekirdeğinden gelir; bu derste çekirdek yazılmaz. NumPy ve PyTorch "döşeme" sürümleri algoritmayı ve belleği gösterir, hızı göstermez. (2) HBM sayımı bir *model*dir (eleman sayar); ölçülen GPU trafiği değildir. *S* = 51 200 eleman, A100'ün SM başına SRAM'inden küçük bir varsayımdır. (3) GPU canlı uygulamayla paylaşıldığı için süreler çalıştırmadan çalıştırmaya değişir; küçük *T* süreleri çekirdek başlatma gürültüsündedir. (4) Bu ders Ders 0008'in GPT'sini kullanmaz: dikkat tek başına, rastgele *Q*, *K*, *V* ile sınanır; model içi kullanımı Ders 0013'ün katmanına `F.scaled_dot_product_attention` çağrısı koymaktır.

**Çevrimiçi softmax döngüsü** (1805.02867 Algoritma 3, satır 3-6):

```
m, d_ = -np.inf, 0.0
for xj in x:
    m_y = max(m, xj)
    d_ = d_ * (0.0 if m == -np.inf else math.exp(m - m_y)) + math.exp(xj - m_y)
    m = m_y
cev = np.exp(x - m) / d_
```

**Bloklu ileri geçiş, FlashAttention-2 sırası** (dosyadan birebir; `ist` sözlüğü blok ve HBM eleman sayacıdır; `sira="fa1"` Algoritma 1 sırasıdır):

```
lse = np.zeros(T)
for i in range(Tr):
    ri = slice(i * Br, min((i + 1) * Br, T))
    n = ri.stop - ri.start
    ist["okunan"] += n * d                                         # Q_i bir kez
    Ot = np.zeros((n, d))
    li = np.zeros(n)
    mi = np.full(n, -np.inf)
    for j in range(Tc):
        if engelle(i, j):
            ist["atlanan"] += 1
            continue
        ist["hesaplanan"] += 1
        _, ci, S = blok_skor(i, j)
        ist["okunan"] += 2 * (ci.stop - ci.start) * d              # K_j, V_j
        mt = S.max(axis=1)
        m_yeni = np.maximum(mi, mt)
        m_k = np.where(np.isfinite(m_yeni), m_yeni, 0.0) if guvenli else m_yeni
        a = np.exp(mi - m_k)
        Pt = np.exp(S - m_k[:, None])
        li = a * li + Pt.sum(axis=1)
        Ot = a[:, None] * Ot + Pt @ V[ci]
        mi = m_yeni
    O[ri] = Ot / np.where(li == 0, 1, li)[:, None]                 # son bölme
    with np.errstate(divide="ignore"):
        lse[ri] = mi + np.log(li)                                  # yalnız logsumexp saklanır
    ist["yazilan"] += n * d + n
```

**Geri geçiş, *P* yeniden hesaplanır** (Ek B.2, denklem (3)-(6)):

```
D = (dO * O).sum(axis=1)                                           # D_i = dO_i . O_i  (denklem (4))
for j in range(math.ceil(T / Bc)):
    cj = slice(j * Bc, min((j + 1) * Bc, T))
    for i in range(math.ceil(T / Br)):
        ri = slice(i * Br, min((i + 1) * Br, T))
        if nedensel and cj.start > ri.stop - 1:
            continue
        S = tau * Q[ri] @ K[cj].T
        if nedensel:
            S = np.where(np.arange(cj.start, cj.stop)[None, :] <= np.arange(ri.start, ri.stop)[:, None], S, -np.inf)
        P = np.exp(S - lse[ri, None])                              # yeniden hesap
        dV[cj] += P.T @ dO[ri]                                     # (3)
        dP = dO[ri] @ V[cj].T
        dS = P * (dP - D[ri, None])                                # dS_ij = P_ij (dP_ij - D_i)
        dQ[ri] += tau * dS @ K[cj]                                 # (5)
        dK[cj] += tau * dS.T @ Q[ri]                               # (6)
return dQ, dK, dV
```

**SDPA arka ucunu zorlama ve ölçüm:**

```
from torch.nn.attention import SDPBackend, sdpa_kernel
with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
    o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
```

Tam çıktı (`asama-7/kod/cikti/0014_cikti.txt`; GPU süreleri paylaşımlı GPU'da çalıştırmadan çalıştırmaya değişir, diğer satırlar sabittir):

```

=== 1. Kurulum ===
Python 3.12.10, torch 2.15.0+cu132, NumPy 2.5.4, aygıt NVIDIA GeForce RTX 5070 Ti

=== 2. Elle örnek: iki blok, dört skor, d=2 (float64) ===
skorlar s = [2. 1. 3. 0.]; V =
[[1. 0.]
 [0. 2.]
 [3. 1.]
 [2. 4.]]
standart: softmax(s) = [0.2369 0.0871 0.6439 0.0321]; O = [2.2327 0.9464]
blok 1: s=[2. 1.], m~=2.0000, P~=[1.     0.3679], l~=1.3679, P~V=[1.     0.7358]
        m_yeni=2.0000, a=e^(m_eski-m_yeni)=0.0000, b=e^(m~-m_yeni)=1.0000, l_yeni=1.3679, O=[0.7311 0.5379]
blok 2: s=[3. 0.], m~=3.0000, P~=[1.     0.0498], l~=1.0498, P~V=[3.0996 1.1991]
        m_yeni=3.0000, a=e^(m_eski-m_yeni)=0.3679, b=e^(m~-m_yeni)=1.0000, l_yeni=1.5530, O=[2.2327 0.9464]
logsumexp = m + ln l = 3.4402; doğrudan ln(sum e^s) = 3.4402
elle örnek: blok blok O = standart O: fark 2.22e-16 GEÇTİ

=== 3. Saf, güvenli ve çevrimiçi softmax; taşma ===
V=1000, x ortalama 900: saf softmax nan sayısı 1000; güvenli toplam 1.000000000000
çevrimiçi softmax = güvenli softmax: fark 1.33e-15 GEÇTİ
m_V = 961.320735 = max x = 961.320735; d_V = 1.002075; 1 <= d_V <= V: True
fp16 e^x: x=(10,11,12) -> [22032.0, 59872.0, inf] (fp16 en büyük 65504; e^11,09 aşar)

=== 4. FlashAttention (NumPy) = standart dikkat, tolerans 1e-6 ===
fa1 Br= 16 Bc= 32 (Tr=7, Tc=4) O: en büyük fark 3.89e-16; lse farkı 8.88e-16 GEÇTİ
fa1 Br=  7 Bc= 13 (Tr=15, Tc=8) O: en büyük fark 3.89e-16; lse farkı 8.88e-16 GEÇTİ
fa1 Br=100 Bc=100 (Tr=1, Tc=1) O: en büyük fark 3.33e-16; lse farkı 0.00e+00 GEÇTİ
fa1 Br=  1 Bc=  1 (Tr=100, Tc=100) O: en büyük fark 6.66e-16; lse farkı 1.78e-15 GEÇTİ
fa2 Br= 16 Bc= 32 (Tr=7, Tc=4) O: en büyük fark 3.33e-16; lse farkı 8.88e-16 GEÇTİ
fa2 Br=  7 Bc= 13 (Tr=15, Tc=8) O: en büyük fark 3.33e-16; lse farkı 8.88e-16 GEÇTİ
fa2 Br=100 Bc=100 (Tr=1, Tc=1) O: en büyük fark 3.33e-16; lse farkı 0.00e+00 GEÇTİ
fa2 Br=  1 Bc=  1 (Tr=100, Tc=100) O: en büyük fark 6.66e-16; lse farkı 1.78e-15 GEÇTİ
nedensel fa1 Br=Bc=16: fark 4.44e-16; blok hesaplanan 28, atlanan 21 GEÇTİ
nedensel fa2 Br=Bc=16: fark 4.44e-16; blok hesaplanan 28, atlanan 21 GEÇTİ
büyük skorlar (q,k x12): fark 6.66e-16 GEÇTİ

=== 5. Nedensel maskede blok atlama (T=256) ===
blok  16: 16x16=256 blok; nedensel hesaplanan 136 (beklenen 136), atlanan 120; oran 0.5312; K,V okuma 0.5455
blok  32: 8x8=64 blok; nedensel hesaplanan 36 (beklenen 36), atlanan 28; oran 0.5625; K,V okuma 0.5882
blok  64: 4x4=16 blok; nedensel hesaplanan 10 (beklenen 10), atlanan 6; oran 0.6250; K,V okuma 0.6667
sınır: Tr büyüdükçe oran (Tr+1)/(2Tr) -> 1/2 (FlashAttention-2 §3.1.1: ~yarı blok atlanır)

=== 6. Geri geçiş: P saklanmaz, lse ile yeniden hesaplanır (float64) ===
geri geçiş nedensel=False (dQ, dK, dV) = otomatik türev: farklar 4.4e-16, 7.2e-16, 5.0e-16 GEÇTİ
geri geçiş nedensel=True (dQ, dK, dV) = otomatik türev: farklar 8.9e-16, 6.7e-16, 1.1e-15 GEÇTİ
geri geçiş için saklanan: standart P 4900 eleman (T^2); FlashAttention lse 70 eleman (T). T=8192: 67,108,864 ve 8,192

=== 7. HBM erişim modeli: standart Theta(Nd+N^2) ve FlashAttention Theta(N^2 d^2 / M) ===
d=64, SRAM M=51200 eleman (~100 KB, fp16)
     N       standart          flash    oran   Br    Bc   Tc
   256        327,680        133,120    2.46   64   200    2
   512      1,179,648        366,592    3.22   64   200    3
  1024      4,456,448      1,335,296    3.34   64   200    6
  2048     17,301,504      4,677,632    3.70   64   200   11
  4096     68,157,440     17,383,424    3.92   64   200   21
  8192    270,532,608     66,879,488    4.05   64   200   41
 16384  1,077,936,128    265,420,800    4.06   64   200   82
N=512: döngüde sayılan okuma+yazma = formül: 366,592 ve 366,592 GEÇTİ
SRAM'e sığma (N=1024, d=64): K_j+V_j 25600 + Q_i+O_i 8192 + S_ij 12800 + (l,m) 256 = 46848 <= M=51200: True
tahmin M/(3 d^2) = 4.17; N=16384 ölçülen oran 4.06
N=1024, Br=64, Bc=200: HBM eleman (okunan+yazılan) FA1 sırası 1,335,296; FA2 sırası 2,229,248
N=1024, Br=128, Bc=128: HBM eleman (okunan+yazılan) FA1 sırası 1,736,704; FA2 sırası 1,180,672
SRAM büyüklüğüne bağımlılık (N=4096, d=64): M büyüdükçe Tc küçülür, erişim ~1/M iner
  M=  12800: Bc=  50, Tc= 82, erişim   66,355,200, standart/flash   1.03
  M=  51200: Bc= 200, Tc= 21, erişim   17,383,424, standart/flash   3.92
  M= 204800: Bc= 800, Tc=  6, erişim    5,341,184, standart/flash  12.76
  M= 819200: Bc=3200, Tc=  2, erişim    2,129,920, standart/flash  32.00

=== 8. Aritmetik yoğunluk: standart dikkat bellek sınırlı ===
T=1024, d=64: FLOP 2.684e+08; standart 8.913e+06 bayt ->  30.1 FLOP/bayt; flash 2.671e+06 bayt -> 100.5 FLOP/bayt
T=4096, d=64: FLOP 4.295e+09; standart 1.363e+08 bayt ->  31.5 FLOP/bayt; flash 3.477e+07 bayt -> 123.5 FLOP/bayt
T=4096, d=128: FLOP 8.590e+09; standart 1.384e+08 bayt ->  62.1 FLOP/bayt; flash 1.324e+08 bayt ->  64.9 FLOP/bayt

=== 9. Hata gösterimleri (float64, T=100, d=16, blok 16) ===
Hata 1: e^(m_eski-m_yeni) çarpanı unutuldu: en büyük fark 0.778 (doğru 3.3e-16)
Hata 2: her bloğun softmax'ı ayrı alınıp ortalandı: en büyük fark 0.252
Hata 3: satır ilk blokta tümüyle maskeli: guvenli=False nan sayısı 128; guvenli=True nan 0, fark 3.3e-16
Hata 4: 'FlashAttention FLOP azaltır' yanlış. İleri FLOP matmul: 4.295e+09 her ikisinde; geri geçişte yeniden hesap QK^T'yi bir kez daha ekler: standart ileri+geri 4+8=12 T^2 d, flash 4+10=14 T^2 d (2205.14135 Şekil 2: 66,6 -> 75,2 GFLOP)
        oran 14/12 = 1.17; kâğıttaki 75,2/66,6 = 1.13

=== 10. GPU: RTX 5070 Ti, fp16, B=1, H=8, d=64 ===
SDPA FLASH_ATTENTION     : çalıştı; fp32 standarda fark 9.66e-04
SDPA EFFICIENT_ATTENTION : çalıştı; fp32 standarda fark 9.66e-04
SDPA MATH                : çalıştı; fp32 standarda fark 9.66e-04
SDPA CUDNN_ATTENTION     : çalıştı; fp32 standarda fark 9.66e-04
SDPA FLASH + bool attn_mask: çalışmadı (RuntimeError)
SDPA EFFICIENT + bool attn_mask: çalıştı
SDPA FLASH + fp32 girdi: çalışmadı (RuntimeError)
PyTorch döşeme (Br=Bc=128): fp32 standarda fark 9.66e-04 (fp16 çıktı yuvarlaması dahil)
fp16 standart (S, P fp16): fp32 standarda fark 1.45e-03

     T | standart ms       MB | SDPA-flash ms      MB | SDPA-verimli ms      MB | döşeme ms      MB
   512 |        0.16     40.5 |          0.05     2.5 |            0.03     0.5 |      3.91    34.8
  1024 |        0.18     65.0 |          0.03     1.0 |            0.07     1.0 |     13.98    35.3
  2048 |        1.01    162.0 |          0.10     2.1 |            0.19     2.0 |     51.20    36.3
  4096 |        4.31    548.0 |          0.28     4.1 |            0.56     4.0 |    210.63    38.3
  8192 |       20.29   2112.0 |          0.92     8.3 |            1.89     8.0 |    856.09    42.3
 16384 |           -      nan |          3.27    16.5 |            6.95    16.0 |         -     nan
 32768 |           -      nan |         13.01    33.0 |           30.08    32.0 |         -     nan
("-": bu T için çalıştırılmadı; standart ve döşeme T<=8192. Bellek: ileri geçişte girdilerin ötesinde ayrılan tepe bellek, MB.)

nedensel / nedensiz süre (SDPA-flash, T=4096): 0.283 ms / 0.401 ms; oran 0.71 (blok atlama FLOP'u yarıya indirir; süre oranı bu T'de 0,5'ten büyük)
ileri+geri T=2048: standart 2.472 ms, tepe 262.0 MB; SDPA-flash 0.409 ms, tepe 16.1 MB; hızlanma 6.04
toplam GPU tepe belleği (ölçüm boyunca): 2.10 GiB

=== 11. Şekiller ===
şekiller: 0014_hbm_erisim.png, 0014_gpu_olcum.png

toplam süre 14 s
```

![HBM erişim sayısı: standart ve FlashAttention](gorsel/k3-sek-04.png)

*Şekil 4. Solda *d* = 64, *S* = 51 200 için HBM erişimi (eleman): ikisi de *T*² ile büyür, ama FlashAttention'ın sabiti ≈ *S*/(3*d*²) kat küçüktür. Sağda *T* = 4096, *d* = 64 için oran SRAM boyutuyla artar; *S* küçükken (`B_c` küçük) kazanç yok.*

![GPU süre ve bellek ölçümü](gorsel/k3-sek-05.png)

*Şekil 5. RTX 5070 Ti, fp16, nedensel, 8 başlık, *d* = 64. Solda süre: standart yol *T*² ile hızla büyür; SDPA flash ve verimli arka uçları çok altında; PyTorch döşeme sürümü (Python döngüsü, çekirdek birleştirmesi yok) daha yavaştır. Sağda ek tepe bellek: standart *T*², diğerleri *T* ile; döşeme sürümü *T*'den neredeyse bağımsız ve küçük.*

### Sık yapılan hatalar

**Hata 1: Eski çıkışı e^(m\_(eski)−m\_(yeni)) ile ölçeklemeyi unutmak.** Belirti: sonuç yaklaşık doğru görünür, ama bazı satırlarda büyük sapma. Neden: eski çıkış eski tabana göre ölçülmüştü; yeni en büyük gelince taban değişir (Bölüm 5, adım 5). Ölçüm (*T* = 100, *d* = 16, blok 16): en büyük fark 0,778; doğru kodda 3,3×10⁻¹⁶. Çözüm: her çıktı güncellemesinde ℓ ve *O*'yu aynı çarpanla ölçekle; blok sayısı 1 olan küçük bir testle (sorun yok) ve çok bloklu testle karşılaştır.

**Hata 2: Her bloğun softmax'ını ayrı alıp ortalamak.** Belirti: çıkış "makul" ama yanlış. Neden: blok içi normalleştirme her bloğa eşit ağırlık verir; gerçek ağırlık ℓ ile orantılıdır (Bölüm 4, adım 3). Ölçüm (4 blok, her biri 25 anahtar): en büyük fark 0,252. Çözüm: normalleştirmeyi ertele; (*m*, ℓ) ile birleştir.

**Hata 3: Tümüyle maskeli satırda −∞ − (−∞).** Belirti: çıkışta nan. Neden: ilk blokta satırın bütün girdileri −∞ ise *m̃* = −∞ ve `e^(m̃−m^(yeni)) = e^(−∞+∞)` tanımsızdır. Ölçüm (ilk 8 satır ilk anahtar bloğunu göremiyor): korumasız kodda 128 nan eleman (8×16); korumalı kodda 0 nan, fark 3,3×10⁻¹⁶. Çözüm: *m* sonlu değilse çıkarılan değeri 0 al; ℓ = 0 kalan satırda bölmeyi koru. Sol dolgulu batch'te bu satırlar gerçekten oluşur (Ders 0013).

**Hata 4: "FlashAttention FLOP azaltır" sanmak.** Belirti: FLOP sayacı artıyor, şaşırırsın. Neden: yeniden hesap *QK*ᵀ'ı geri geçişte bir kez daha yapar; toplam 12*T*²*d*'den 14*T*²*d*'ye (oran 1,17); makalede 66,6'dan 75,2 GFLOP'a (1,13). Kazanç HBM trafiğindedir (40,3'ten 4,4 GB). Çözüm: dikkat çekirdeklerini FLOP'la değil bayt ve süreyle karşılaştır.

**Hata 5: Python döngüsüyle yazılmış döşemeden hız beklemek.** Belirti: bellek düştü, süre fırladı. Neden: her blok için ayrı çekirdek başlar ve ara sonuçlar yine HBM'e gider; birleştirme (kernel fusion) yok (Algoritma 1, "Kernel fusion"). Ölçüm (*T* = 8192, 8 başlık): PyTorch döşeme 42,3 MB, 856,1 ms; standart 2112 MB, 20,3 ms; SDPA flash 8,3 MB, 0,92 ms. Çözüm: üretimde hazır arka uç kullan; kendi sürümünü yalnız algoritmayı öğrenmek ve doğrulamak için yaz.

**Hata 6: Kazancın her başlık boyutunda aynı olduğunu varsaymak.** Belirti: *d* = 128 modelde beklenen hızlanma gelmiyor. Neden: kazanç ≈ *S*/(3*d*²) (Bölüm 7, adım 5); *d* iki katına çıkınca dörtte birine iner. Ölçüm (model): *d* = 64 için standart/flash yoğunluk 31,5 ve 123,5 FLOP/bayt; *d* = 128 için 62,1 ve 64,9. Gerçek çekirdekler bloğu yazmaçlarda ve paylaşılan bellekte ayrı seçer; bu sayı yalnız eleman modelinin sonucudur. Çözüm: *d* büyükken hesabı sabit modelle değil çekirdeği ölçerek yap.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Elle örnekte blok 2'de eski ℓ ve eski *O* hangi çarpanla ölçeklenir? (*m*ₑₛₖᵢ = 2, `m_(yeni) = 3`)

a) *e*³⁻² = 2,718

b) *e*²⁻³ = 0,3679

c) 1/ℓʸᵉⁿⁱ = 0,644

d) *e*⁻³ = 0,0498

**Soru 2.** *T* = 1024, *d* = 64, *S* = 51 200 eleman. Algoritma 1'e göre `T_c` kaçtır?

a) 16

b) 21

c) 6

d) 200

**Soru 3.** FlashAttention standart dikkatten neden hızlıdır?

a) HBM okuma ve yazmasını azaltır; FLOP'lar aynı ya da biraz fazladır

b) FLOP'u *O*(*T*²*d*)'den *O*(*Td*)'ye indirir

c) Softmax'ı yaklaşık hesaplar

d) Skor matrisini fp8'e nicemler

**Soru 4.** Geri geçişte *P* yeniden hesaplanabilsin diye ileri geçişten HBM'de ne saklanır?

a) *S* ve *P* (her biri *T*×*T*)

b) Yalnız *Q*, *K*, *V*; *O* bile yok

c) Yalnız her bloğun *m*'si

d) *O* ve satır başına lseᵢ = *m*ᵢ + ln ℓᵢ (*O*(*T*))

**Soru 5.** Nedensel maskede `T_r = T_c = 8` kare blok. Kaç blok hesaplanır?

a) 64

b) 28

c) 36

d) 32

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

### Kendin yap

1. **Elle çevrimiçi softmax.** *s* = (1, 0, 2, −1), *v* = (1, 2, 3, 4) (*d* = 1), bloklar {1, 0} ve {2, −1}. Her adımda *m*, ℓ, *O*'yu yaz; standart sonuçla karşılaştır. Elle örnekteki *s* ile ilişkisi nedir?

**Cevap:**

Blok 1: *m̃* = 1, *P̃* = (1; 0,3679), ℓ̃ = 1,3679, *P̃V* = 1 + 0,3679·2 = 1,7358. *m* = 1, ℓ = 1,3679, *O* = 1,7358/1,3679 = 1,2690.

Blok 2: *m̃* = 2, *P̃* = (1; *e*⁻³ = 0,0498), ℓ̃ = 1,0498, *P̃V* = 3 + 0,0498·4 = 3,1991. *m*ʸᵉⁿⁱ = 2; eski çarpan *e*¹⁻² = 0,3679; ℓʸᵉⁿⁱ = 0,3679·1,3679 + 1,0498 = 1,5530. *O* = (0,5032·1,2690 + 3,1991)/1,5530 = (0,6386 + 3,1991)/1,5530 = 2,4712 (yuvarlama payı 0,0001).

Standart: *P* = (0,2369; 0,0871; 0,6439; 0,0321), *O* = 0,2369 + 0,1742 + 1,9317 + 0,1283 = 2,4711. Bu *s*, elle örnekteki *s*'nin her elemanından 1 çıkarılmış hâlidir: softmax kaymaya değişmez, *P* aynı çıkar. *m* 1 kayar, ℓ aynı kalır (1,5530), lse 1 kayar.

```
import numpy as np
s = np.array([1, 0, 2, -1.]); v = np.array([1, 2, 3, 4.])
p = np.exp(s - s.max()); p /= p.sum()
print(p, p @ v)   # 2.4711
```

1. **IO sayımı, *d* = 128.** *T* = 2048, *d* = 128, *S* = 65 536 eleman. `B_c`, *B*ᵣ, `T_c` ve standart ile FlashAttention'ın HBM eleman sayısını hesapla. Oran nedir? Neden *d* = 64'ten çok küçük?

**Cevap:**

`B_c = ⌈65 536/512⌉ = 128`; *B*ᵣ = min(128, 128) = 128; `T_c = 2048/128 = 16`.

Standart: 4*T*² + 4*Td* = 16 777 216 + 1 048 576 = 17 825 792. FlashAttention: `2Td + T_c (3Td + 4T) = 524 288 + 16·(786 432 + 8192) = 13 238 272`.

Oran 1,35. Tahmin *S*/(3*d*²) = 65 536/49 152 = 1,33. *d* iki katına çıkınca `B_c = S/(4d)` yarıya iner, `T_c` iki katına çıkar ve her tur iki kat veri taşır: erişim 4 kat artar (sabit *S*'de). Kazanç *d*² ile düşer.

```
import math
N, d, M = 2048, 128, 65536
Bc = math.ceil(M / (4 * d)); Tc = math.ceil(N / Bc)
fl = 2*N*d + Tc*(3*N*d + 4*N); st = 4*N*N + 4*N*d
print(Bc, Tc, fl, st, st / fl)
```

1. **Nedensel blok sayısı.** *T* = 1000, blok 128. Kaç sorgu bloğu, kaç blok çifti var? Nedensel maskede kaçı hesaplanır ve hangi oranda iş kalır? Son blok neden özel?

**Cevap:**

`T_r = T_c = ⌈1000/128⌉ = 8` (7 tam blok = 896 satır, son blok 104 satır). Toplam 64 çift. Nedensel: 8·9/2 = 36 hesaplanır, 28 atlanır; oran 36/64 = 0,5625.

Son blok 104 satır ve 104 sütun içerir (8×8 ızgara tam kare değil); atlama ölçütü yine *j*ₘᵢₙ > *i*ₘₐₓ ile sütun ve satır indeksleriyle yapılır, *T*'nin blok katı olması gerekmez. Kod bunu *T* = 100, blok 16 ve 7/13 gibi bölünmeyen boyutlarda sınadı (farklar 10⁻¹⁶).

```
Tr = -(-1000 // 128)
print(Tr, Tr * Tr, Tr * (Tr + 1) // 2, Tr * (Tr + 1) / 2 / Tr**2)
```

**Medium yazısı fikri.** Başlık: "FlashAttention yaklaşık değil: aynı sayılar, 250 kat az bellek". Üç şekil: (1) Şekil 2 gibi iki blokta (*m*, ℓ, *O*) ve *e*⁻¹ ölçeği; (2) Şekil 5 sağ panel: *T* ile bellek; (3) Şekil 3: nedensel blok ızgarası.

## Konu 4: LLM nicemleme: GPTQ, AWQ, GGUF

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 0013).** 7 milyar parametreli modelin fp16 ağırlığı kaç GB'tır? Bant genişliği 646 GB/s olan GPU'da batch 1 decode için token/s üst sınırı nedir?

**Soru 2 (Ders 0008).** Doğrulama kaybı ℒ=3,2828 olan modelin perplexity'si nedir? Kayıp 0,01 artarsa perplexity kaç kat artar?

**Soru 3.** Soru 3 (doğrusal cebir): `e∈ℝ^(1× n)` bir ağırlık satırının hatası, `X∈ℝ^(n× m)` girdi matrisi olsun. ‖*eX*‖₂²'yi *XX*ᵀ ile yaz.

### Neden gerekli

Büyük dil modelinin üretim maliyeti iki şeyle ölçülür: ağırlıkların kapladığı bellek ve her token'da okunan bayt. Ders 0013'te decode'un bellek bant genişliğiyle sınırlı olduğunu gördün. Bu durumda ağırlığı küçültmek hem sığdırma hem hız kazandırır.

- **Sığdırma.** 7 milyar parametre fp16'da 14,00 GB tutar; 4-bit ve grup 128'de 3,64 GB. 16 GB'lık kartta ilki KV önbelleğe yer bırakmaz, ikincisi bırakır.
- **Hız.** Decode süresi yaklaşık bayt ÷ bant genişliği. 646 GB/s ile üst sınır fp16'da 46,1 token/s, 4-bit g128'de 177,6 token/s (bu derste hesaplandı; int4 çekirdeği ölçülmedi, gerçek hız çekirdeğe bağlıdır).
- **Neden yalnız ağırlık.** Decode'da bir token'ın aktivasyonu *d* elemandır; ağırlık ∼ *d*² elemandır. Okunan baytın neredeyse tamamı ağırlıktır. AWQ makalesi Şekil 3'te aynı sonucu verir: W4A16 aritmetik yoğunluğu 4 kat artırır; üretim aşaması bellek sınırlıdır. Aktivasyonu da nicemlemek (W8A8) hesabı hızlandırır ama aktivasyonda aykırı değerlerle uğraşmayı gerektirir; bu ders yalnız ağırlık yoluna odaklanır. W8A8, PTQ ve QAT genel çerçevesi Aşama 8, Ders 0006-0008'dedir; bu ders onlara dayanmaz.
- **Bedel.** Nicemleme yuvarlama hatası ekler. Önemli olan, bu hatanın modelin *çıkışını* ne kadar bozduğudur. Üç yöntem bu soruya üç cevap verir: RTN hatayı umursamaz; GPTQ çıkış hatasını doğrudan küçültür; AWQ hassas kanalları korur. GGUF ise bir dosya biçimi ve blok düzenidir: hangi bitin nerede durduğunu söyler.

Bu derste çekirdek NumPy'de (float64) yazılır; gerçek bir 4-bit matris çarpımı çekirdeği yoktur. Nicemleme "sahte" yapılır: ağırlık nicemlenir, geri açılır ve fp32 olarak yerine konur. Bu, nicemleme *hatasını* doğru ölçer; *hızı* ölçmez.

### Sezgi

Ağırlıkları bir cetvele yuvarlamak gibi düşün. 4-bit, cetvelde 16 çentik demektir. Çentik aralığı *s* kadardır ve cetvelin boyu grubun en büyük ve en küçük ağırlığına göre kurulur. Gruptaki tek bir büyük ağırlık cetveli uzatır ve bütün çentikleri seyreltir. Grup küçüldükçe cetvel kısalır ve hata düşer; ama her grup kendi ölçeğini saklar, bit/ağırlık artar.

RTN her ağırlığı ayrı ayrı en yakın çentiğe yuvarlar. GPTQ bir sütunu yuvarlar, yaptığı hatayı hemen henüz yuvarlanmamış sütunlara dağıtır: "bu sütunda 0,1 fazla verdim; sonrakiler biraz eksik versin ki çıkışta toplam tutsun". Hatanın nasıl dağıtılacağını veri belirler: *X*'te birlikte değişen kanallar birbirini telafi eder. AWQ ise hatayı azaltmaya değil, *nereye yazılacağını* seçmeye bakar: aktivasyonu büyük olan kanalın ağırlığını yuvarlama hatası çıkışa 10 kat büyür; bu kanalın ağırlığını *s* ile büyütür (çentiğe göre göreli hata *s* kat küçülür), aktivasyonunu *s*'e bölerek işlevi aynen korur.

![GPTQ: sütun sütun nicemle, hatayı kalan sütunlara dağıt; blok sonunda toplu güncelle](gorsel/k4-sek-01.png)

*Şekil 1. GPTQ akışı (2210.17323 Şekil 2 ve Algoritma 1). Yeşil: nicemlenmiş sütunlar. Mavi: işlenen blok; turuncu: o an nicemlenen sütun. Hata, blok içinde hemen, blok dışına blok bitince (tembel toplu güncelleme) dağıtılır.*

![AWQ: W diag(s) ve diag(s)^-1 X ile eşdeğer dönüşüm; salient kanalın nicemleme hatası s kat küçülür](gorsel/k4-sek-02.png)

*Şekil 2. AWQ'nun eşdeğer dönüşümü (2306.00978 denk. (2), (3) ve (4)). Mavi: öne çıkan kanalın ağırlığı. *s* > 1 ile ağırlık çentik aralığına göre büyür, yuvarlama hatası aynı kalır, çıkıştaki katkısı 1/*s* ile küçülür.*

![GGUF dosya düzeni ve Q4_K süper blok düzeni](gorsel/k4-sek-03.png)

*Şekil 3. GGUF düzeni ve Q4\_K süper bloğu. Yerleşim llama.cpp belgesinden bilinen biçimdir; bu ders kaynak notunda yoktur. Kodda bir deneme dosyası yazılıp geri okunarak yalnız *iç tutarlılık* sınandı, llama.cpp ile uyum sınanmadı.*

### Matematik: adım adım

Kaynaklar: Frantar ve ark., *GPTQ* (2210.17323: §3 denk. (1)-(3); §4 Adım 1-3, denk. (4), (5), Algoritma 1; §5 sonuçlar); Lin ve ark., *AWQ* (2306.00978: §3 denk. (1)-(5), Şekil 2-3, Tablo 2-3); Dettmers ve ark., *LLM.int8()* (2208.07339: §2, §3.2 denk. (1)-(8), α = 6,0). GGUF/k-quant düzeni, bit/ağırlık hesapları ve bellek tabloları bu makalelerde yok; derste türetilir ve kodla sayılır.

**Gösterim.** Doğrusal katman *y* = *Wx*, `W∈ℝ^(d_(çık)× d_(gir))` (PyTorch'un `weight`'i). Kalibrasyon girdileri `A∈ℝ^(n× d_(gir))` (satır = token); makalelerdeki *X* = *A*ᵀ. Nicemleme bit sayısı *b* (makalelerde *N*), grup boyutu *g*, ölçek *s*, sıfır noktası *z*. Bu dizide *M* katman sayısıdır, bu derste kullanılmaz.

#### Bölüm 1. Afin ve simetrik nicemleme (tek paragraf)

Bir grup w∈ℝᵍ için afin nicemleme *r* = *s* (*q* − *z*) biçimindedir; *q* ∈ {0, …, 2ᵇ − 1} tam sayı, *s* > 0 ölçek, *z* tam sayı sıfır noktası. Min-maks seçimi: *s* = (max *w* − min *w*)/(2ᵇ − 1), *z* = round(−min *w*/*s*), *q* = clip(round(*w*/*s*) + *z*, 0, 2ᵇ − 1), geri açılmış değer *ŵ* = *s*(*q* − *z*). Simetrik nicemleme *z* = 0 alır ve *q* işaretli tam sayıdır: *s* = max |*w*|/(2ᵇ⁻¹ − 1), *q* ∈ [−(2ᵇ⁻¹ − 1), 2ᵇ⁻¹ − 1]. (AWQ denk. (1) paydayı 2ᴺ⁻¹ yazar; kodda 2ᵇ⁻¹ − 1 kullanıldı, çünkü +2ᵇ⁻¹ *b* bitte yoktur.) Asimetrik dağılımda (örneğin ReLU çıkışı) afin, aralığı boşa harcamaz; ağırlıklarda dağılım yaklaşık simetriktir ama grup küçükken küçük örneklem asimetrisi afini üstün kılar (ölçüm: Bölüm 2'de afin g128 MSE 0,039; simetrik 0,093).

![Türetme kartı: Bölüm 1. Afin ve simetrik nicemleme (tek paragraf)](gorsel/k4-tur-01.png)

*Türetme kartı: Bölüm 1. Afin ve simetrik nicemleme (tek paragraf) (adımlar numaralı).*

#### Bölüm 2. RTN ve grup başına ölçek

RTN (round-to-nearest): her ağırlık kendi grubunun ızgarasında en yakın çentiğe yuvarlanır; veri kullanılmaz. Hata ∝ *s*² ve *s* ∝ grup aralığı olduğundan tek aykırı değer bütün grubu bozar. Satırı gruplara bölmek aykırının etkisini yalnız kendi grubuna hapseder.

![Türetme kartı: Bölüm 2. RTN ve grup başına ölçek](gorsel/k4-tur-02.png)

*Türetme kartı: Bölüm 2. RTN ve grup başına ölçek (adımlar numaralı).*

#### Bölüm 3. Aykırı kanallar ve LLM.int8()

LLM.int8() (2208.07339) iki parça kullanır. Birincisi *vektörel* nicemleme: *X*'in her satırı ve *W*'nin her sütunu kendi mutlak maksimumuyla ölçeklenir (§2.1):

`C ≈ (1/127^2) (X_i8 W_i8)∘(c_x⊗c_w)`, *X*ᵢ₈ = round (127 *X*/*c*ₓ), `W_i8 = round (127 W/c_w)`, `c_x, c_w` satır ve sütun mutlak maksimumları.

İkincisi karışık duyarlıkta ayrıştırma (denk. (8)): eşik *α* = 6,0 üstünde en az bir büyük değer içeren özellik boyutları kümesi *O* fp16'da çarpılır, kalan %99,9'u 8-bitte:

`C_f16 ≈ Σ_(h∈O) X_f16^h W_f16^h + S_f16·Σ_(h∉O) X_i8^h W_i8^h`.

Makalenin gözlemi: yaklaşık 6,7 milyar parametrede bütün katmanlar ve dizi konumlarının %75'i büyüklüğü diğerlerinin 20 katına varan özelliklerden etkilenir; 150 000 aykırı değer yalnız 6 özellik boyutunda toplanır; bu boyutları sıfırlamak doğrulama perplexity'sini %600-1000 bozar, rastgele aynı sayıda boyutu sıfırlamak yaklaşık %0,1 bozar. |*O*| ≤ 7 (13B'ye dek), ek bellek yaklaşık %0,1.

![Türetme kartı: Bölüm 3. Aykırı kanallar ve LLM.int8()](gorsel/k4-tur-03.png)

*Türetme kartı: Bölüm 3. Aykırı kanallar ve LLM.int8() (adımlar numaralı).*

#### Bölüm 4. GPTQ'nun amacı ve OBQ güncellemesi

![Türetme kartı: Bölüm 4. GPTQ'nun amacı ve OBQ güncellemesi](gorsel/k4-tur-04.png)

*Türetme kartı: Bölüm 4. GPTQ'nun amacı ve OBQ güncellemesi (adımlar numaralı).*

#### Bölüm 5. Tembel toplu güncelleme ve Cholesky

![Türetme kartı: Bölüm 5. Tembel toplu güncelleme ve Cholesky](gorsel/k4-tur-05.png)

*Türetme kartı: Bölüm 5. Tembel toplu güncelleme ve Cholesky (adımlar numaralı).*

#### Bölüm 6. AWQ

![Türetme kartı: Bölüm 6. AWQ](gorsel/k4-tur-06.png)

*Türetme kartı: Bölüm 6. AWQ (adımlar numaralı).*

#### Bölüm 7. GGUF ve k-quant

GGUF, llama.cpp'nin tek dosyalık model biçimidir. Aşağıdaki yerleşim llama.cpp belgesinden bilinir; bu dizinin kaynak notunda yoktur, bu yüzden kodda bir deneme dosyası yazılıp okunarak *iç tutarlılık* sınanır ve bayt sayıları elle toplanır. Dış doğrulama (llama.cpp ile okuma) yapılmadı.

![Türetme kartı: Bölüm 7. GGUF ve k-quant](gorsel/k4-tur-07.png)

*Türetme kartı: Bölüm 7. GGUF ve k-quant (adımlar numaralı).*

#### Bölüm 8. Kaybı ölçmek ve biçim seçimi

![Türetme kartı: Bölüm 8. Kaybı ölçmek ve biçim seçimi](gorsel/k4-tur-08.png)

*Türetme kartı: Bölüm 8. Kaybı ölçmek ve biçim seçimi (adımlar numaralı).*

![Tablo](gorsel/k4-tab-01.png)

### Elle örnek

#### Örnek 1: 8 ağırlık, 4-bit afin nicemleme

*w* = (0,12; −0,05; 0,31; −0,22; 0,04; 0,18; −0,30; 0,09).

![Türetme kartı: Örnek 1: 8 ağırlık, 4-bit afin nicemleme](gorsel/k4-tur-09.png)

*Türetme kartı: Örnek 1: 8 ağırlık, 4-bit afin nicemleme (adımlar numaralı).*

#### Örnek 2: grup başına ölçek, 16 ağırlık

Örnek 1'in 8 ağırlığı ve ikinci 8 ağırlık (1,50; −0,02; 0,07; 0,15; −0,11; 0,06; 0,02; −0,09).

![Türetme kartı: Örnek 2: grup başına ölçek, 16 ağırlık](gorsel/k4-tur-10.png)

*Türetme kartı: Örnek 2: grup başına ölçek, 16 ağırlık (adımlar numaralı).*

#### Örnek 3: GPTQ, 1 satır, 3 ağırlık, ızgara adımı 0,5

*w* = (0,7; 0,3; 0,3), quant(*x*) = 0,5 round(2*x*), `H=2XX^ᵀ=[(4, 2, 0); (2, 4, 2); (0, 2, 4)]` (*XX*ᵀ = (1/2)*H*).

![Türetme kartı: Örnek 3: GPTQ, 1 satır, 3 ağırlık, ızgara adımı 0,5](gorsel/k4-tur-11.png)

*Türetme kartı: Örnek 3: GPTQ, 1 satır, 3 ağırlık, ızgara adımı 0,5 (adımlar numaralı).*

#### Örnek 4: AWQ, tek salient kanal (*g* = 8, simetrik 4-bit)

*w* = (0,20; −0,35; 0,28; 0,40; −0,12; 0,31; −0,40; 0,15), *x* = (1, 1, 1, 1, 1, 1, 1, 10). Kanal 7'nin aktivasyonu 10 kat; *w*₇ = 0,15 grubun en büyüğü değil.

![Türetme kartı: Örnek 4: AWQ, tek salient kanal (g = 8, simetrik 4-bit)](gorsel/k4-tur-12.png)

*Türetme kartı: Örnek 4: AWQ, tek salient kanal (g = 8, simetrik 4-bit) (adımlar numaralı).*

#### Örnek 5: LLM.int8() ayrıştırması

*x* = (0,5; −1; 30), *w* = (0,10; −0,07; 0,10). Gerçek: 0,05 + 0,07 + 3,00 = 3,12. Eşik 6,0: boyut 3 aykırı.

![Türetme kartı: Örnek 5: LLM.int8() ayrıştırması](gorsel/k4-tur-13.png)

*Türetme kartı: Örnek 5: LLM.int8() ayrıştırması (adımlar numaralı).*

#### Örnek 6: bellek ve Q4\_K bayt sayımı

![Türetme kartı: Örnek 6: bellek ve Q4_K bayt sayımı](gorsel/k4-tur-14.png)

*Türetme kartı: Örnek 6: bellek ve Q4\_K bayt sayımı (adımlar numaralı).*

### Kod: sıfırdan ve doğrulama

Dosya: `asama-7/kod/0015_nicemleme.py`. Çalıştırma (depo kökünden): `python araclar\gpu_calistir.py asama-7\.venv-gpu\Scripts\python.exe -X utf8 asama-7\kod\0015_nicemleme.py > asama-7\kod\cikti\0015_cikti.txt`. Tek GPU, tohum sabit (15); çalışma süresi 128 saniye (kapıda kuyruk beklemesi hariç); tepe GPU belleği 0,48 GiB. Ders 0008'in GPT'sini (`cikti/0008_gpt.pt`) `import_module("0008_gpt")` ile içe aktarır, yeniden yazmaz.

**Önemli sınırlar.** (1) Nicemleme *sahte* (fake-quant): ağırlık nicemlenir, geri açılır, fp32 olarak yerine yazılır. Bellek ve hız kazancı ölçülmedi; gerçek 4-bit çekirdek (Marlin, ExLlama vb.) bu ortamda yok. (2) Model küçüktür (11 M parametre, *d* = 384); 4-bit bu ölçekte neredeyse bedavadır, büyük modellerdeki davranışı (GPTQ makalesinde 175B) buradan çıkarma. (3) GPTQ ardışıktır (blok *b*, nicemlenmiş 0..*b* − 1 bloklarının çıktısıyla kalibre edilir); blok içindeki beş katmanın girdileri aynı geçişte toplanır. AWQ ise nicemlenmemiş modelin aktivasyonlarını kullanır ve ağırlık kırpma yapmaz. (4) Kalibrasyon: eğitim kümesinden 128 pencere × 256 token (32 768 token); doğrulama kümesine dokunulmaz. (5) Gömme ve bağlı çıkış başı, RMSNorm kazançları fp32 kalır (nicemlenen: 10,62 M / toplam 11,02 M). (6) GGUF yazıcı ve okuyucu yalnız kendi içinde sınandı; llama.cpp ile uyum sınanmadı. Q4\_K ve Q6\_K matematiği llama.cpp düzeninden benzetildi, bit düzeni birebir değildir. (7) GPU canlı uygulamayla paylaşılır; süreler gürültülüdür.

**Afin nicemleme ve RTN** (dosyadan birebir):

```
def afin_param(w, bit):
    """Son eksen boyunca min-maks afin parametreleri: s = (max-min)/(2^N-1), z = round(-min/s). r = s (q - z)."""
    lo, hi = w.min(-1, keepdims=True), w.max(-1, keepdims=True)
    s = (hi - lo) / (2 ** bit - 1)
    s = np.where(s == 0, 1.0, s)
    z = np.round(-lo / s)
    return s, z

def afin_nicemle(w, s, z, bit):
    """q = clip(round(w/s) + z, 0, 2^N-1); geri açılmış deger s (q - z). Döner: (q, w_hat)."""
    q = np.clip(np.round(w / s) + z, 0, 2 ** bit - 1)
    return q, s * (q - z)

def rtn(W, bit, grup=-1, simetrik=False):
    """Yuvarlamaya en yakın nicemleme. W (çıkış, girdi); grup girdi ekseninde; grup <= 0: satır başına tek ölçek."""
    d_out, d_in = W.shape
    g = d_in if grup <= 0 else grup
    assert d_in % g == 0
    Wg = W.reshape(d_out, d_in // g, g)
    if simetrik:
        _, Wh = simetrik_nicemle(Wg, bit)
    else:
        s, z = afin_param(Wg, bit)
        _, Wh = afin_nicemle(Wg, s, z, bit)
    return Wh.reshape(d_out, d_in)
```

**GPTQ** (2210.17323 Algoritma 1; dosyadan birebir):

```
def hessian(A):
    """H = 2 X X^T = 2 A^T A (girdi x girdi)."""
    return 2.0 * A.T @ A

def sogutma(H, oran=0.01):
    """Ölü sütunlar ve sönümleme (damping): H_jj = 0 ise 1; köşegene ortalama köşegenin %1'i eklenir."""
    H = H.copy()
    olu = np.diag(H) == 0
    H[olu, olu] = 1.0
    H += oran * np.mean(np.diag(H)) * np.eye(H.shape[0])
    return H, olu

def gptq(W, H, bit, grup=-1, blok=128, oran=0.01, sira=None, ayrinti=None):
    """GPTQ Algoritma 1 (2210.17323): Cholesky(H^-1)^T, blok blok sütun sütun nicemle, hatayı sağdakilere yay.
    Izgara: grup <= 0 ise başta satır başına tek (min-maks); grup > 0 ise her grubun ilk sütununda,
    o ana dek güncellenmiş ağırlıklardan bulunur (referans uygulama davranışı)."""
    W = W.astype(np.float64).copy()
    d_out, d_in = W.shape
    if sira is not None:
        W, H = W[:, sira], H[np.ix_(sira, sira)]
    Hd, olu = sogutma(H, oran)
    W[:, olu] = 0.0
    Hinv = np.linalg.inv(Hd)
    U = np.linalg.cholesky(Hinv).T                      # üst üçgen; U^T U = H^-1
    Q = np.zeros_like(W)
    if grup <= 0:
        s, z = afin_param(W, bit)
    else:
        assert blok % grup == 0 and d_in % blok == 0
    for i1 in range(0, d_in, blok):
        i2 = min(i1 + blok, d_in)
        W1 = W[:, i1:i2].copy()
        E1 = np.zeros_like(W1)
        U1 = U[i1:i2, i1:i2]
        for i in range(i2 - i1):
            if grup > 0 and i % grup == 0:
                s, z = afin_param(W1[:, i:i + grup], bit)
            w = W1[:, i]
            q = afin_nicemle(w[:, None], s, z, bit)[1][:, 0]
            Q[:, i1 + i] = q
            hata = (w - q) / U1[i, i]
            W1[:, i:] -= hata[:, None] * U1[i, i:][None, :]
            E1[:, i] = hata
        W[:, i2:] -= E1 @ U[i1:i2, i2:]
        if ayrinti is not None:
            ayrinti.append(float((E1 ** 2).sum()))
    if sira is not None:
        Qgeri = np.zeros_like(Q)
        Qgeri[:, sira] = Q
        Q = Qgeri
    return Q
```

**Saf OBQ** (denk. 2 ve 3; Cholesky yolunu doğrulamak için):

```
def obq_saf(W, H, bit, oran=0.0):
    """Aynı sütun sırasında OBQ: denk. (2) ile güncelle, denk. (3) ile ters Hessian'dan satır/sütun at (Cholesky yok).
    Izgara satır başına, başta sabit. gptq(grup=-1, blok=d_in) ile aynı sonucu vermeli."""
    W = W.astype(np.float64).copy()
    d_out, d_in = W.shape
    Hd, olu = sogutma(H, oran)
    W[:, olu] = 0.0
    s, z = afin_param(W, bit)
    Hi = np.linalg.inv(Hd)
    Q = np.zeros_like(W)
    for j in range(d_in):
        # kalan indeksler j..d_in-1; Hi şu an yalnız onların tersi (j. satır/sütun başta)
        w = W[:, j]
        q = afin_nicemle(w[:, None], s, z, bit)[1][:, 0]
        Q[:, j] = q
        delta = -((w - q) / Hi[0, 0])[:, None] * Hi[0:1, :]          # denk. (2): tüm kalan ağırlıklar
        W[:, j:] += delta
        Hi = (Hi - np.outer(Hi[:, 0], Hi[0, :]) / Hi[0, 0])[1:, 1:]  # denk. (3)
    return Q
```

**AWQ ölçek araması** (2306.00978 denk. 5):

```
def awq_ara(W, A, bit, grup, n_izgara=21, n_tok=2048):
    """Denk. (5): s = sX^alpha, alpha in [0,1] ızgara araması; L(s) = ||Q(W diag(s)) diag(s)^-1 X - W X||.
    sX: kanal başına ortalama |aktivasyon|. s, referans uygulamadaki gibi sqrt(max*min) ile normlanır."""
    A = A[:n_tok]
    sx = np.maximum(np.abs(A).mean(0), 1e-8)
    ref = A @ W.T
    en_iyi = (1e300, 0.0, np.ones(W.shape[1]))
    egri = []
    for a in np.linspace(0.0, 1.0, n_izgara):
        s = sx ** a
        s = s / math.sqrt(s.max() * s.min())
        Wh = rtn(W * s[None, :], bit, grup) / s[None, :]
        hata = float(((A @ Wh.T - ref) ** 2).mean())
        egri.append((a, hata))
        if hata < en_iyi[0]:
            en_iyi = (hata, a, s)
    return en_iyi[1], en_iyi[2], rtn(W * en_iyi[2][None, :], bit, grup) / en_iyi[2][None, :], egri
```

**LLM.int8() vektörel nicemleme ve ayrıştırma** (2208.07339 denk. 8):

```
def int8_vektorel(X, W):
    """Satır başına (X) ve sütun başına (W) absmax; C = X_i8 W_i8 * (Cx ⊗ Cw) / 127^2 (2208.07339 Bölüm 2.1)."""
    Cx = np.abs(X).max(1, keepdims=True)
    Cw = np.abs(W).max(0, keepdims=True)
    Xi = np.round(127 * X / Cx)
    Wi = np.round(127 * W / Cw)
    return (Xi @ Wi) * (Cx * Cw) / 127 ** 2

def int8_ayristirma(X, W, esik=6.0):
    """Denk. (8): |x| > esik içeren özellik boyutları O fp'de, kalan 8-bit. Döner (C, |O|)."""
    O = np.abs(X).max(0) > esik
    C = X[:, O] @ W[O, :]
    if (~O).any():
        C = C + int8_vektorel(X[:, ~O], W[~O, :])
    return C, int(O.sum())
```

**Q4\_K süper blok benzetimi:**

```
def q4_k(w):
    """Süper blok 256 = 8 alt blok x 32. Alt blok: w ~ d sc_j q - dmin m_j; sc_j ve m_j 6-bit; d, dmin fp16.
    Bayt: 128 (4-bit q) + 12 (8 sc + 8 m, 6'şar bit) + 2 + 2 = 144 / 256 = 4,5 bit/ağırlık. Bit düzeni birebir değil, matematik aynı."""
    b = w.reshape(-1, 8, 32)
    lo = np.minimum(b.min(2), 0.0)                       # alt blok minimumu, en çok 0 (m_j >= 0)
    hi = b.max(2)
    sc = (hi - lo) / 15.0                                 # alt blok ölçeği
    m = -lo                                               # alt blok kayması (>= 0)
    d = fp16(sc.max(1, keepdims=True) / 63)
    dmin = fp16(m.max(1, keepdims=True) / 63)
    dd = np.where(d == 0, 1.0, d)
    dmm = np.where(dmin == 0, 1.0, dmin)
    scq = np.clip(np.round(sc / dd), 0, 63)
    mq = np.clip(np.round(m / dmm), 0, 63)
    olcek = d * scq
    olcek_g = np.where(olcek == 0, 1.0, olcek)[..., None]
    q = np.clip(np.round((b + (dmin * mq)[..., None]) / olcek_g), 0, 15)
    return (olcek[..., None] * q - (dmin * mq)[..., None]).reshape(w.shape)
```

**GGUF yazıcı** (başlık, üst veri, tensor bilgisi, hizalı veri):

```
def gguf_yaz(yol, ust_veri, tensorlar, hiza=32):
    """GGUF v3: magic 'GGUF', surum u32, tensor sayisi u64, ust veri sayisi u64; ust veri; tensor bilgileri; hizalı veri.
    ust_veri: [(anahtar, tur_kodu, deger)]; tur 4 = UINT32, 6 = FLOAT32, 8 = STRING.
    tensorlar: [(ad, boyutlar (içten dışa: ne[0] en hızlı), tür_adı, bayt)]."""
    def dize(s):
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b
    f = bytearray(b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", len(tensorlar)) + struct.pack("<Q", len(ust_veri) + 1))
    f += dize("general.alignment") + struct.pack("<I", 4) + struct.pack("<I", hiza)
    for ad, tur, deger in ust_veri:
        f += dize(ad) + struct.pack("<I", tur)
        f += struct.pack("<I", deger) if tur == 4 else struct.pack("<f", deger) if tur == 6 else dize(deger)
    ofset, bilgi = 0, bytearray()
    for ad, boy, tur, bayt in tensorlar:
        bilgi += dize(ad) + struct.pack("<I", len(boy)) + b"".join(struct.pack("<Q", x) for x in boy)
        bilgi += struct.pack("<I", GGML_TUR[tur]) + struct.pack("<Q", ofset)
        ofset += (len(bayt) + hiza - 1) // hiza * hiza
    f += bilgi
    f += b"\0" * ((-len(f)) % hiza)
    for ad, boy, tur, bayt in tensorlar:
        f += bytes(bayt) + b"\0" * ((-len(bayt)) % hiza)
    Path(yol).write_bytes(bytes(f))
    return len(f)
```

**Çıktı** (`asama-7/kod/cikti/0015_cikti.txt`'in tamamı, birebir):

```

=== 1. Kurulum ===
Python 3.12.10, torch 2.15.0+cu132, NumPy 2.5.4, aygıt NVIDIA GeForce RTX 5070 Ti

=== 2. Elle örnek: afin ve simetrik nicemleme, grup başına ölçek (8 ağırlık, 4-bit) ===
w          = [0.12, -0.05, 0.31, -0.22, 0.04, 0.18, -0.3, 0.09]
min -0.30  maks 0.31  s = (maks-min)/15 = 0.040667  z = round(-min/s) = round(7.3770) = 7
w/s        = [2.951, -1.23, 7.623, -5.41, 0.984, 4.426, -7.377, 2.213]
q          = [10, 6, 15, 2, 8, 11, 0, 9]   (q = clip(round(w/s)+z, 0, 15))
w_hat=s(q-z)= [0.122, -0.0407, 0.3253, -0.2033, 0.0407, 0.1627, -0.2847, 0.0813]
hata       = [0.002, 0.0093, 0.0153, 0.0167, 0.0007, -0.0173, 0.0153, -0.0087]   |hata| en çok 0.01733 <= s/2 = 0.02033
simetrik: s = absmax/7 = 0.044286; q = [3, -1, 7, -5, 1, 4, -7, 2]; |hata| en çok 0.01286 (<= s/2 = 0.02214)
afin: |hata| <= s/2 GEÇTİ
16 ağırlık (biri 1,50), grup 16: MSE = 1.719e-03
16 ağırlık (biri 1,50), grup  8: MSE = 4.865e-04
16 ağırlık (biri 1,50), grup  4: MSE = 3.192e-04

=== 3. Bellek hesabı: parametre x bit / 8 ve decode üst sınırı ===
N = 7,0e9 parametre; bant genişliği 646 GB/s (Ders 0013 ölçümü)
biçim                        bit/ağırlık       GB  üst sınır token/s
fp16                              16.000    14.00               46.1
int8 (satır başına ölçek)          8.000     7.00               92.3
4-bit, satır başına ölçek          4.000     3.50              184.6
4-bit g128 (fp16 s + 4-bit z)       4.156     3.64              177.6
4-bit g128 (yalnız fp16 s)         4.125     3.61              179.0
4-bit g32 (fp16 s + 4-bit z)       4.625     4.05              159.6
ölçüm: fp16 W(8192x8192) @ x: 232 µs; okunan 128 MiB -> 578 GB/s
int4 çekirdeği bu derste ölçülmedi: üst sınır yalnız bayt sayımıdır (süre ~ bayt / bant genişliği).

=== 4. RTN: grup boyutu, 4-bit, N(0, 1) ağırlık + aykırılar (sentetik) ===
W 512x1024; 8 sütun 8 kat geniş (aykırı kanal)
    grup          MSE  bit/ağırlık (fp16 s+4b z)
   satır      0.20213                      4.020
     256      0.06876                      4.078
     128      0.03908                      4.156
      64      0.02290                      4.312
      32      0.01384                      4.625
      16      0.00834                      5.250
simetrik g128 MSE = 0.09260  (afin g128 0.03908)
küçük grup MSE'yi düşürür (g16 < g128 < satır) GEÇTİ

=== 5. Aykırı kanallar: gerçek GPT girdileri ve LLM.int8() ayrıştırması ===
kanal başına |a| en büyüğü (128 pencere x 256 token), her doğrusal katmanın girdisi
blok katman  en büyük  ortanca kanal    oran  |a|>6 kanal
   0     W1      4.78           3.75     1.3       0/384
   0     W2     18.26           5.02     3.6     370/1024
   0    W_o      1.95           1.04     1.9       0/384
   0  W_qkv      4.15           2.92     1.4       0/384
   1     W1      5.28           3.74     1.4       0/384
   1     W2     11.42           2.98     3.8      57/1024
   1    W_o      3.09           1.14     2.7       0/384
   1  W_qkv      5.08           3.65     1.4       0/384
   2     W1      5.16           3.88     1.3       0/384
   2     W2     10.19           2.69     3.8      21/1024
   2    W_o      3.10           1.69     1.8       0/384
   2  W_qkv      4.80           3.75     1.3       0/384
   3     W1      5.41           3.96     1.4       0/384
   3     W2     11.26           3.09     3.6      36/1024
   3    W_o      3.06           1.48     2.1       0/384
   3  W_qkv      5.30           3.81     1.4       0/384
   4     W1      5.49           4.01     1.4       0/384
   4     W2     13.37           3.48     3.8      70/1024
   4    W_o      2.68           1.54     1.7       0/384
   4  W_qkv      5.09           3.88     1.3       0/384
   5     W1      5.24           3.99     1.3       0/384
   5     W2     16.79           4.00     4.2     130/1024
   5    W_o      2.72           1.50     1.8       0/384
   5  W_qkv      4.75           3.85     1.2       0/384
sentetik X 256x256, 2 kanal x40: |O| = 2; bağıl hata: vektörel int8 0.03367, ayrıştırmalı 0.00282
aykırısız X: vektörel int8 bağıl hata 0.00986
ayrıştırma aykırılı girdide hatayı düşürür GEÇTİ

=== 6. GPTQ elle örnek: 1 satır, 3 ağırlık, ızgara adımı 0,5, H = 2XX^T ===
W = [0.7, 0.3, 0.3]; ızgara: q(x) = 0,5 round(2x); H =
[[4. 2. 0.]
 [2. 4. 2.]
 [0. 2. 4.]]
H^-1 = (1/32) [[12,-8,4],[-8,16,-8],[4,-8,12]] =
[[ 0.375 -0.25   0.125]
 [-0.25   0.5   -0.25 ]
 [ 0.125 -0.25   0.375]]
Cholesky(H^-1)^T = U =
[[ 0.612372 -0.408248  0.204124]
 [ 0.        0.57735  -0.288675]
 [ 0.        0.        0.5     ]]
U^T U - H^-1 en büyük fark: 5.55e-17
--- OBQ yolu (denk. 2, 3) ---
adım 1: w_1 = 0.700000 -> q = 0.5; [H^-1_F]_qq = 0.375000; hata/[H^-1]qq = 0.533333
        güncellenen kalan ağırlıklar = [0.433333, 0.233333]
        yeni H^-1_F =
[[ 0.333333 -0.166667]
 [-0.166667  0.333333]]
adım 2: w_2 = 0.433333 -> q = 0.5; [H^-1_F]_qq = 0.333333; hata/[H^-1]qq = -0.200000
        güncellenen kalan ağırlıklar = [0.2]
        yeni H^-1_F =
[[0.25]]
adım 3: w_3 = 0.200000 -> q = 0.0; [H^-1_F]_qq = 0.250000; hata/[H^-1]qq = 0.800000
        güncellenen kalan ağırlıklar = []
--- Cholesky yolu (Algoritma 1) ---
adım 1: U_jj = 0.612372; E_j = (w-q)/U_jj = 0.326599; q = 0.5
adım 2: U_jj = 0.577350; E_j = (w-q)/U_jj = -0.115470; q = 0.5
adım 3: U_jj = 0.500000; E_j = (w-q)/U_jj = 0.400000; q = 0.0
RTN : [0.5, 0.5, 0.5]  hata^T H hata / 2 (= ||(W-What)X||^2) = 0.240000
GPTQ: [0.5, 0.5, 0.0]  hata^T H hata / 2 = 0.140000
OBQ yolu = Cholesky yolu GEÇTİ
GPTQ hatası < RTN hatası GEÇTİ

=== 7. GPTQ doğrulaması: Cholesky = saf OBQ, sütun sırası, blok boyutu (sentetik katman) ===
Cholesky (Algoritma 1) ile saf OBQ (denk. 2-3) çıktıları: en büyük fark 0.00e+00
Cholesky = saf OBQ (satır başına ızgara, 3-bit, d_in 96) GEÇTİ
blok 96 ile blok 32 (tembel toplu güncelleme): en büyük fark 0.00e+00
tembel toplu güncelleme sonucu değiştirmez GEÇTİ
katman hatası ||WX - W_hat X||^2: RTN 3067.4523  GPTQ 1289.5468  (oran 2.38)
sütun sırası sıralı      : hata 1289.5468
sütun sırası rastgele    : hata 960.7427
sütun sırası azalan H_jj : hata 494.8173
her sıra RTN'den iyi (keyfi sıra içgörüsü) GEÇTİ
sönümleme  0.00: hata 1289.5468
sönümleme  0.01: hata 1281.8847
sönümleme  0.10: hata 1523.5043
sönümleme  1.00: hata 2140.2839
60 örnek, 96 girdi: H'nin rankı 60 (<96) -> sönümsüz ters tanımsız
sönümleme 0,01 ile GPTQ çalışır: hata 1889.1394 (RTN 3067.4523); kalibrasyon dışı örnekler (A[60:]) hata 1862.0569 / RTN 2972.3571

=== 8. Aynı katmanda çıkış hatası: RTN, GPTQ, AWQ (sentetik, aykırı kanallı) ===
W 256x256, grup 64; kalibrasyon A 4096x256; dışarıda tutulan 4096 örnek
bit   yöntem  kalib. bağıl hata  dışarı bağıl hata
  4      RTN            0.00840            0.00838
  4     GPTQ            0.00135            0.00140
  4      AWQ            0.00548            0.00548   (alpha* = 0.30)
  3      RTN            0.03809            0.03812
  3     GPTQ            0.00649            0.00672
  3      AWQ            0.02458            0.02463   (alpha* = 0.35)
AWQ eşdeğerlik (nicemlemesiz): (X/s)(W diag(s))^T - X W^T en büyük fark 4.44e-15
AWQ dönüşümü işlevi değiştirmez GEÇTİ
GPTQ kalibrasyon dışında da RTN'den iyi (4-bit) GEÇTİ
AWQ RTN'den iyi (4-bit) GEÇTİ
AWQ ızgarası (4-bit): 0.00:3.250e-02  0.10:2.538e-02  0.20:2.158e-02  0.30:2.121e-02  0.40:2.209e-02  0.50:2.332e-02  0.60:2.742e-02  0.70:3.360e-02  0.80:4.275e-02  0.90:5.624e-02  1.00:7.538e-02

=== 9. AWQ elle örnek: tek kanalı büyütmenin göreli hatası (denk. 2-3) ===
w = [0.2, -0.35, 0.28, 0.4, -0.12, 0.31, -0.4, 0.15]; x = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 10.0]; simetrik 4-bit, Delta = absmax/7 = 0.057143; salient kanal 7 (w = 0.15)
s=1: w_hat = [0.2286, -0.3429, 0.2857, 0.4, -0.1143, 0.2857, -0.4, 0.1714]; kanal 7: 0.15 -> 0.1714 (hata +0.02143); çıkış hatası x.(w_hat - w) = +0.23714; diğer kanallar toplam |hata| 0.07143
s_7=1.5: w s_7 = 0.225; Delta' = 0.057143 (Delta'/Delta = 1.0000); kanal 7: w_hat = 0.15238 (hata +0.00238); çıkış hatası +0.04667; diğer kanallar toplam |hata| 0.07143
s_7=2.0: w s_7 = 0.300; Delta' = 0.057143 (Delta'/Delta = 1.0000); kanal 7: w_hat = 0.14286 (hata -0.00714); çıkış hatası -0.04857; diğer kanallar toplam |hata| 0.07143
s_7=3.0: w s_7 = 0.450; Delta' = 0.064286 (Delta'/Delta = 1.1250); kanal 7: w_hat = 0.15000 (hata +0.00000); çıkış hatası +0.00143; diğer kanallar toplam |hata| 0.10714
20000 rastgele grup (128 kanal, kanal 3'te |x| x10), simetrik 4-bit: s -> [kanal-3 çıkış MSE, kalan kanallar toplam MSE]
  s = 1.0: kanal 3 4.013e-03  kalan 5.231e-03  toplam 9.244e-03
  s = 1.5: kanal 3 1.719e-03  kalan 5.397e-03  toplam 7.116e-03
  s = 2.0: kanal 3 8.748e-04  kalan 5.928e-03  toplam 6.803e-03
  s = 3.0: kanal 3 3.047e-04  kalan 8.320e-03  toplam 8.625e-03
  s = 4.0: kanal 3 1.368e-04  kalan 1.232e-02  toplam 1.246e-02

=== 10. GGUF: blok biçimleri, bit/ağırlık, hata ve dosya başlığı ===
bayt / blok ve bit/ağırlık (llama.cpp düzeni; bu ders kaynak notunda değil, kodda bayt sayımıyla):
  F16  :   1 ağırlık /   2 bayt = 16.0000 bit/ağırlık
  Q8_0 :  32 ağırlık /  34 bayt = 8.5000 bit/ağırlık
  Q4_0 :  32 ağırlık /  18 bayt = 4.5000 bit/ağırlık
  Q4_K : 256 ağırlık / 144 bayt = 4.5000 bit/ağırlık
  Q6_K : 256 ağırlık / 210 bayt = 6.5625 bit/ağırlık
Q4_K: 128 + 12 + 2 + 2 = 144 bayt GEÇTİ
Q6_K: 192 + 16 + 2 = 210 bayt GEÇTİ
Q4_0: 16 + 2 = 18 bayt GEÇTİ
Q8_0: 32 + 2 = 34 bayt GEÇTİ
ortalama kare hata (MSE) / ağırlık varyansı, 4-bit sınıfı biçimler ve 6/8-bit:
                 biçim  bit/ağırlık   N(0,.03²)  +6 aykırı sütun  GPT blok2 W2
                  Q4_0       4.5000   7.377e-03        1.237e-02     7.434e-03
       Q4_K (benzetim)       4.5000   6.132e-03        7.553e-03     6.165e-03
          RTN g32 afin       4.6250   6.517e-03        8.029e-03     6.551e-03
         RTN g128 afin       4.1562   1.009e-02        1.889e-02     1.017e-02
       Q6_K (benzetim)       6.5625   3.527e-04        4.935e-04     3.553e-04
                  Q8_0       8.5000   2.859e-05        4.851e-05     2.890e-05
Q4_K, Q4_0'dan düşük hata (GPT W2) GEÇTİ
Q6_K < Q4_K < Q4_0 hata sırası GEÇTİ
dosya: 0015_deneme.gguf, 704 bayt; magic b'GGUF', sürüm 3, tensor 2, üst veri 5
  üst veri general.alignment = 32
  üst veri general.architecture = 'llama'
  üst veri general.name = 'ders15-deneme'
  üst veri llama.block_count = 6
  üst veri llama.rope.freq_base = 10000.0
  tensor blk.2.ffn_down.weight: ne = [64, 4] (ne[0] en hızlı = girdi ekseni), tür kodu 8, ofset 0 (veri bölgesi 352. bayttan)
  tensor token_embd.weight: ne = [8, 2] (ne[0] en hızlı = girdi ekseni), tür kodu 0, ofset 288 (veri bölgesi 352. bayttan)
Q8_0 tensoru dosyadan okundu ve açıldı: en büyük |hata| 1.68e-04 (<= d/2 = 1.76e-04)
GGUF yaz-oku-aç turu GEÇTİ

=== 11. Gerçek katmanda GPTQ ve RTN: blok 2, W2 (aşağı izdüşüm) ve W1, 4-bit g128 ve 3-bit g128 ===
katman bit  RTN bağıl hata       GPTQ        AWQ  alpha*
 W_qkv   4         0.00262    0.00085    0.00261    0.20
 W_qkv   3         0.01201    0.00401    0.01201    0.10
   W_o   4         0.00383    0.00151    0.00375    0.10
   W_o   3         0.01769    0.00694    0.01744    0.15
    W1   4         0.00565    0.00201    0.00565    0.00
    W1   3         0.02616    0.00941    0.02616    0.00
    W2   4         0.00453    0.00252    0.00449    0.10
    W2   3         0.02105    0.01177    0.02085    0.20

=== 12. Ders 0008 GPT'sini nicemle: doğrulama kaybı ve perplexity (fp32, Ders 0008 pencereleri) ===
fp32 doğrulama kaybı 3.2828, perplexity 26.650  (Ders 0008'in bf16 autocast ölçümü farklı çıkabilir)
nicemlenen doğrusal ağırlık 10.62 M / toplam 11.02 M (gömme+çıkış başı bağlı, fp32 kalır)
bit     yöntem   grup  val kaybı   Δ kayıp      ppl    Δ ppl  süre s
  4        rtn  satır     3.2819   -0.0009   26.626   -0.024     0.5
  4        rtn    128     3.2821   -0.0007   26.631   -0.019     0.5
  4       gptq    128     3.2822   -0.0006   26.633   -0.017    19.1
  4        awq    128     3.2814   -0.0014   26.614   -0.036    17.2
  3        rtn  satır     3.2943   +0.0115   26.958   +0.308     0.4
  3        rtn    128     3.2937   +0.0109   26.942   +0.292     0.5
  3       gptq    128     3.2844   +0.0016   26.692   +0.042    17.9
  3        awq    128     3.2904   +0.0076   26.853   +0.203    17.2
  2        rtn  satır     3.4163   +0.1335   30.455   +3.805     0.4
  2        rtn    128     3.3635   +0.0807   28.891   +2.241     0.5
  2       gptq    128     3.3250   +0.0422   27.800   +1.150    18.8
  2        awq    128     3.3634   +0.0806   28.887   +2.237    17.8
şekiller: 0015_katman_hatasi.png, 0015_gpt_nicemleme.png
tepe GPU belleği 0.48 GiB
toplam süre 128 s
```

Şekiller: `0015_katman_hatasi.png`, `0015_gpt_nicemleme.png`.

![Grup boyutu, katman hatası ve AWQ ölçek araması](gorsel/k4-sek-04.png)

*Şekil 4. Solda grup boyutuna göre 4-bit RTN hatası (aykırı sütunlu sentetik matris). Ortada sentetik katmanda kalibrasyon dışı bağıl çıkış hatası (log eksen): GPTQ en düşük, AWQ ikinci, RTN en yüksek. Sağda AWQ'nun *α* ızgarası: en iyi *α* = 0,30, *α* = 0 (RTN) ve *α* = 1 daha kötü.*

![GPT nicemleme perplexity ve kanal en büyük aktivasyonu](gorsel/k4-sek-05.png)

*Şekil 5. Solda Ders 0008 GPT'sinin doğrulama perplexity'si: kesikli çizgi fp32; gri RTN, mavi GPTQ, turuncu AWQ. Sağda her doğrusal katmanın girdisinde kanal başına en büyük |*a*|: kırmızı çizgi LLM.int8() eşiği 6,0; yalnız *W*₂ girdileri (SwiGLU ara çıktısı) aşar.*

### Ders 0008'in GPT'sini nicemlemek: bulgular

Ders 0008'in GPT'si (*V* = 1024, *d* = 384, *h* = 6, *M* = 6, 11,02 M parametre) altı blokta 10,62 M doğrusal ağırlık taşır. Hepsi nicemlendi; gömme, bağlı çıkış başı ve normlar fp32 kaldı. Ölçüt: Ders 0008 ile aynı örtüşmesiz *T* = 256 pencereleri üzerinde fp32 doğrulama kaybı (bf16 autocast yok). Taban: kayıp 3,2828, perplexity 26,650.

![Tablo](gorsel/k4-tab-02.png)

![Türetme kartı: ](gorsel/k4-tur-15.png)

*Türetme kartı:  (adımlar numaralı).*

### Sık yapılan hatalar

**Hata 1: "4-bit" etiketine bakıp boyutu N/2 bayt sanmak.** Belirti: dosya beklenenden büyük. Neden: grup başına ölçek ve sıfır noktası ağırlık başına (16 + 4)/*g* bit ekler (Bölüm 1, adım 3). Ölçüm (4-bit, afin, fp16 ölçek + 4-bit *z*): *g* = 128: 4,156; *g* = 64: 4,312; *g* = 32: 4,625; *g* = 16: 5,250 bit/ağırlık. Q4\_K ve Q4\_0 de 4,5'tir. Çözüm: boyutu hep `b + (16 + b_z)/g` ile hesapla, "Q4" dosyasında 4 bit/ağırlık bekleme.

**Hata 2: Aykırı kanallı katmanı satır başına tek ölçekle nicemlemek.** Belirti: 4-bit'te beklenmedik büyük hata. Neden: tek büyük ağırlık satırın bütün çentiklerini seyreltir (Bölüm 2). Ölçüm (512×1024, 8 sütun 8 kat geniş): MSE satır başına 0,202; *g* = 128: 0,039; *g* = 32: 0,0138. Çözüm: grup başına ölçek; aykırı kanal varsa AWQ ya da LLM.int8() ayrıştırması.

**Hata 3: GPTQ'yu sönümlemeden ya da az örnekle çalıştırmak.** Belirti: nan, ya da kalibrasyon dışında RTN'den kötü sonuç. Neden: `m < d_gir` ise *H* = 2*XX*ᵀ tekildir. Ölçüm: 60 örnek, 96 girdi: rank 60; sönümleme 0,01 ile çalışır ama hata 1889,1 (2000 örnekle 1281,9; RTN 3067,5). Çözüm: örnek sayısı `≫ d_gir` olsun (makale: 128 × 2048 token), sönümlemeyi (%1) bırakma, *H*'nin rankını yazdır.

**Hata 4: Sütun sırasının her katmanda önemsiz olduğunu varsaymak.** Belirti: aynı katmanda ardışık sıra ile *H*ⱼⱼ'ye göre sıra farklı hata verir. Neden: makalenin "keyfi sıra" içgörüsü büyük katmanlar içindir (§4 Adım 1). Ölçüm (40×96, 3-bit, kanal ölçekleri lognormal sentetik girdi): sıralı 1289,5; rastgele 960,7; azalan *H*ⱼⱼ 494,8; RTN 3067,5. Çözüm: kendi katmanında sıralamayı bir kez ölç; yaygın uygulamalardaki "aktivasyon sırası" seçeneğini bil (makalede yok). Bu seçenek grup ölçeğiyle birlikte kullanılacaksa sütunların grup üyeliği karışır, uygulamanın bunu nasıl çözdüğüne bak.

**Hata 5: AWQ'nun her modelde kazandıracağını sanmak.** Belirti: AWQ ile RTN aynı çıkar. Neden: AWQ kanallar arasında aktivasyon büyüklüğü farkından kazanır. Ölçüm (gerçek GPT, blok 2, 4-bit g128, bağıl hata): `W_qkv` için RTN 0,00262, AWQ 0,00261; *W*₁ 0,00565 / 0,00565 (girdi kanallarının en büyüğü ortancanın yalnız 1,3 katı). Sentetik katmanda (kanallar 9-15 kat farklı) 0,00838'den 0,00548'e düştü. Çözüm: önce max |*a*|/medyan oranına bak; küçükse AWQ ek fayda vermez.

**Hata 6: Perplexity farkına bakıp 4-bit'in "bedava" olduğunu genellemek.** Belirti: 4-bit tablo satırlarının hepsi fp32 ile aynı. Neden: bu 11 M parametreli modelde 4-bit hata ölçüm gürültüsü düzeyindedir (kayıp farkı −0,0006 ile −0,0014); 3 ve 2 bitte yöntemler ayrışır. Üstelik perplexity görev doğruluğunu garanti etmez. Çözüm: hedef bit genişliğinde, hedef modelde, hedef görevde ölç; bu derstekileri büyük modele taşıma.

**Hata 7: GGUF tensör boyutlarını PyTorch sırasıyla yazmak.** Belirti: llama.cpp'de şekil uyuşmazlığı, ya da matris devrik okunur. Neden: `ne[0]` en hızlı eksendir. `(d_çık, d_gir) = (4, 64)` matrisi dosyada `ne = [64, 4]` olur (deneme dosyasında ölçüldü). Çözüm: boyutları tersine çevir; kuantize eksen `d_gir`'dir ve blok boyutunun (32 ya da 256) katı olmalıdır (Q4\_K için `d_gir = 384` olmaz, 1024 olur).

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Q4\_K süper bloğunda 256 ağırlık kaç bayttır ve bit/ağırlık nedir?

a) 128 bayt; 4,0

b) 144 bayt; 4,5

c) 140 bayt; 4,375

d) 210 bayt; 6,5625

**Soru 2.** GPTQ'nun katman başına minimize ettiği nicelik hangisidir?

a) `‖W − Ŵ‖_F^2` (ağırlık hatası)

b) Doğrulama kaybı (uçtan uca geri yayılım)

c) ‖*WX* − *ŴX*‖₂² (kalibrasyon girdilerinde çıkış hatası)

d) max |*W* − *Ŵ*|

**Soru 3.** GPTQ Algoritma 1'de Cholesky(*H*⁻¹)ᵀ kullanılmasının sonucu nedir?

a) Denk. (2)-(3) ile aynı güncellemeyi, ters Hessian'ı tekrar tekrar güncellemeden ve sayısal olarak kararlı verir

b) Daha az hata veren farklı bir nicemleme sonucu verir

c) Hessian'ı hiç hesaplamayı gereksiz kılar

d) Sütun sırasını otomatik seçer

**Soru 4.** AWQ'da `s = s_X^α` ve *α* = 0 seçilirse ne olur?

a) En saldırgan ölçekleme: aktivasyonu en büyük kanal en çok büyür

b) Bütün ağırlıklar fp16'da kalır

c) Ölçekler sıfır olur ve çıkış sıfırlanır

d) *s* = 1: ölçekleme yok, sonuç RTN ile aynıdır

**Soru 5.** Doğrulama kaybı 3,2828'den 3,2937'ye çıkıyor (3-bit RTN g128). Perplexity yaklaşık kaç kat artar?

a) 1,109 kat

b) 1,011 kat

c) 1,0033 kat

d) 2,718 kat

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

### Kendin yap

1. **Bellek ve decode sınırı.** 13 milyar parametreli model. fp16, Q6\_K (6,5625 bit) ve Q4\_K (4,5 bit) için dosya boyutunu GB olarak ve 646 GB/s'te token/s üst sınırını hesapla. Hangisi 16 GB'lık karta sığar?

**Cevap:**

fp16: 13·10⁹·16/8 = 26,0 GB; 646/26 = 24,8 token/s; sığmaz. Q6\_K: 13·10⁹·6,5625/8 = 10,66 GB; 646/10,66 = 60,6 token/s; sığar (KV önbellek için ~5 GB kalır). Q4\_K: 13·10⁹·4,5/8 = 7,31 GB; 646/7,31 = 88,3 token/s. Bunlar üst sınırdır; gerçek hız çekirdeğe bağlıdır.

```
N, BW = 13e9, 646e9
for ad, b in (("fp16", 16), ("Q6_K", 6.5625), ("Q4_K", 4.5)):
    gb = N * b / 8 / 1e9
    print(ad, round(gb, 2), round(BW / (gb * 1e9), 1))
```

1. **Elle GPTQ, 2 ağırlık.** `H=2XX^ᵀ=[(4, 2); (2, 4)]`, *w* = (0,7; 0,2), ızgara adımı 0,5. RTN ve GPTQ sonuçlarını ve (1/2)*δHδ*ᵀ hatalarını hesapla.

**Cevap:**

`H⁻¹=1/12[(4, −2); (−2, 4)]`, [*H*⁻¹]₁₁ = 1/3. RTN: 0,7 → 0,5, 0,2 → round(0,4) = 0 → 0. *δ* = (−0,2; −0,2); (1/2)(4·0,04 + 2·2·0,04 + 4·0,04) = 1/2·0,48 = 0,24.

GPTQ: *w*₁ → 0,5; (0,7 − 0,5)/(1/3) = 0,6; *w*₂ = 0,2 − 0,6·(−1/6) = 0,3 → round(0,6) = 1 → 0,5. *ŵ* = (0,5; 0,5), *δ* = (−0,2; 0,3); (1/2)(4·0,04 + 2·2·(−0,06) + 4·0,09) = (1/2)(0,16 − 0,24 + 0,36) = 0,14. GPTQ'nun ikinci ağırlığı yukarı yuvarlaması, birinci ağırlığın aşağı yuvarlamasını çıkışta dengeler (*H*₁₂ > 0).

```
import numpy as np
H = np.array([[4., 2], [2, 4]]); Hi = np.linalg.inv(H)
w = np.array([0.7, 0.2]); q = lambda x: 0.5 * np.round(2 * x)
e = (w[0] - q(w[0])) / Hi[0, 0]
w2 = w[1] - e * Hi[0, 1]
g = np.array([q(w[0]), q(w2)]); r = q(w)
f = lambda d: 0.5 * d @ H @ d
print(f(g - w), f(r - w))   # 0.14 0.24
```

1. **AWQ ölçeği ve eşdeğerlik.** `s_X = (0,5; 2; 8)`, *α* = 0,5. Normlanmış *s*'yi hesapla. *w* = (0,2; −0,1; 0,3), *x* = (1; 1; 1) için *Wx* ile (*w*∘*s*)·(*x*/*s*)'in eşit olduğunu göster. Hangi kanalın ağırlığı en çok büyür?

**Cevap:**

`s_X^(0,5) = (0,7071; 1,4142; 2,8284)`. Normlayıcı √(max·min) = √(2,8284·0,7071) = √2 = 1,4142. *s* = (0,5; 1; 2).

*w*∘*s* = (0,1; −0,1; 0,6); *x*/*s* = (2; 1; 0,5); çarpım 0,2 − 0,1 + 0,3 = 0,4; *Wx* = 0,2 − 0,1 + 0,3 = 0,4. Eşit. 3. kanal (aktivasyonu en büyük) 2 kat büyür; 1. kanal yarıya iner. Dikkat: 0,6 artık grubun en büyüğü olabilir (Δ′ > Δ); gerçek AWQ bunu *α* araması ile dengeler (Örnek 4).

```
import numpy as np
sx = np.array([.5, 2, 8]); s = sx ** .5
s = s / np.sqrt(s.max() * s.min())
w = np.array([.2, -.1, .3]); x = np.ones(3)
print(s, w @ x, (w * s) @ (x / s))
```

**Medium yazısı fikri.** Başlık: "4-bit neden neredeyse bedava, 2-bit neden değil: küçük bir GPT'de RTN, GPTQ ve AWQ". Üç şekil: (1) Şekil 1 gibi GPTQ'nun hatayı sağa dağıtışı ve 3 ağırlıklık örnek (0,24'ten 0,14'e); (2) Şekil 5 sol: bit sayısına göre perplexity (RTN, GPTQ, AWQ); (3) Şekil 3: Q4\_K süper blok baytları.

## Konu 5: vLLM ve PagedAttention ile sunum

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 0013).** 40 katmanlı, gizli boyutu 5120 olan fp16 modelde (OPT-13B boyutu) bir token'ın KV önbellek baytı nedir? 2048 token'lık bir istek kaç GB tutar?

**Soru 2 (Ders 0013).** batch 1 decode neden bellek bant genişliğiyle sınırlıdır? Batch'i *B*'ye çıkarmak adım süresini neden hemen *B* katına çıkarmaz?

**Soru 3 (Ders 0014).** softmax'ı bloklara bölerek hesaplarken paydayı neden bütün bloklar üzerinden almak gerekir? Her blok kendi içinde normalleşirse ne olur?

### Neden gerekli

Eğitilmiş modeli kullanıma sunmak ayrı bir mühendislik işidir. Ders 0013'te tek isteğin KV önbelleğini gördün. Sunucuda yüzlerce istek aynı anda gelir. Hepsinin KV'si GPU belleğinde durur; bellek biter, verim düşer. vLLM makalesi (Kwon ve ark., 2309.06180) bu darboğazı bellek yönetimiyle çözer ve aynı gecikmede 2-4 kat verim bildirir (özet).

- **Üç ölçüt.** TTFT (time to first token): isteğin gelişinden ilk token'a kadar süre; kullanıcı beklemeyi hisseder. Token arası süre (ITL): iki ardışık token arası; akışın akıcılığı. Verim: saniyede üretilen toplam token; maliyeti belirler. Üçü birbirini çeker: batch büyütmek verimi artırır, ITL'yi uzatır.
- **KV önbellek bellekle sınırlı.** OPT-13B'de bir token 800 KiB tutar (Soru 1). Sunucunun verimi, aynı anda kaç isteğin KV'sinin sığdığına bağlıdır (makale §3).
- **Bitişik ayırma israf eder.** Çıktı uzunluğu önceden bilinmez; eski sistemler her isteğe en uzun uzunluk kadar bitişik yer ayırır. Makale Şekil 2: eski sistemlerde KV belleğinin gerçek token durumuna giden payı %20,4'e kadar düşer; vLLM'de %96,3. Bu derste aynı ölçüm sıfırdan yazılmış benzetimde yapılır.
- **İşletim sistemi fikri.** Sanal bellek de aynı sorunu çözer: süreç bitişik adres görür, fiziksel sayfalar dağınıktır. PagedAttention KV önbelleği sabit boyutlu bloklara böler ve bir blok tablosuyla eşler.
- **Kapsam sınırı.** Genel dinamik batch ve sunucu araçları (Triton gibi) Aşama 8, Ders 0020-0021'dedir. Bu ders yalnız LLM'e özgü kısmı, yani KV bellek yönetimini ve LLM zamanlamasını işler.

**Ortam notu.** vLLM Windows'ta resmî olarak desteklenmez; bu makinede kurulu değildir (kod çıktısında doğrulandı). Bu derste: (1) blok ayırıcı, blok tablosu, yazınca kopyala, ön ek önbelleği, önleme ve PagedAttention sıfırdan yazılır; Ders 0008'in GPT'si üzerinde gerçek çıktı doğrulanır. (2) vLLM kullanımı yalnız gösterilir; **bu makinede çalıştırılmadı**. (3) Ölçüm, Hugging Face `generate` ile eşzamanlı batch üzerinden yapılır. vLLM'in kendi sayılarını ölçmedik; makale sayıları makaleden alıntıdır ve öyle işaretlenir.

### Sezgi

Kütüphanede kitap rafı düşün. Eski sistem her okura "en kalın kitabın sığacağı" bitişik bir raf ayırır. Okur ince kitap okusa da raf boş kalır; ayrıca ardışık boş raflar parçalanır ve yeni okura bitişik yer bulunmaz. PagedAttention küçük, eşit çekmeceler kullanır. Okur kitabını çekmece çekmece büyütür; çekmeceler odanın her yerinde olabilir. Okurun elinde yalnız bir liste vardır: "1. bölüm: çekmece 7, 2. bölüm: çekmece 1, ...". Bu liste blok tablosudur.

![Blok tablosu: mantıksal KV blokları fiziksel havuzdaki bitişik olmayan bloklara eşlenir](gorsel/k5-sek-01.png)

*Şekil 1. Blok tablosu (2309.06180 Şekil 6 ve 7 gibi; blok numaraları bu dersin kodundan: serbest liste karıştırılır, bloklar bitişik değildir). A isteği 9 token; B isteği (6 token) yeşil. Mavi: tam bloklar; turuncu: kısmen dolu son blok.*

İki istek aynı istemle başlıyorsa (paralel örnekleme, ışın arama, ortak sistem istemi) tablolar aynı fiziksel blokları gösterebilir. Referans sayacı kaç tablonun bir bloğu gösterdiğini tutar. Bir istek ortak ve yarım dolu bloğa yazmak isterse önce bloğu kopyalar; buna yazınca kopyala (copy-on-write) denir.

![Yazınca kopyala: iki örnek aynı bloğu paylaşır; ilk yazan örnek bloğu kopyalar, referans sayacı 2'den 1'e düşer](gorsel/k5-sek-02.png)

*Şekil 2. Yazınca kopyala (2309.06180 Şekil 8). Kod çıktısındaki gerçek blok numaraları: kopya (kaynak 6, hedef 1). Prompt'un tam blokları ortak kalır; yalnız yarım dolu son blok kopyalanır.*

![Statik batch ile sürekli batch: 4 slot, çıktı uzunlukları 10, 40, 25, 100; statik batch'te biten istekler boşta bekler](gorsel/k5-sek-03.png)

*Şekil 3. Statik ve sürekli batch (2309.06180 §2.3: iterasyon düzeyinde zamanlama, Orca). Üstte yalnız ilk grup (10, 40, 25, 100); ince çerçeveli kutular boşa giden slot-adımlardır. Altta aynı 8 istek sürekli batch'te: her slotun satırı soldan sağa biten isteklerin sırasıdır. Sayılar Elle örnek 4'te (statik 160 adım, sürekli 100 adım).*

### Matematik: adım adım

Kaynak: Kwon ve ark., *Efficient Memory Management for Large Language Model Serving with PagedAttention* (2309.06180): §2.2-2.3 (üretim ve batch), §3 ve §3.1 (bellek sorunları, Şekil 2-3), §4.1 denk. (3), (4) (PagedAttention), §4.2-4.4 (KV yöneticisi, paylaşım, yazınca kopyala, ışın arama, ortak ön ek), §4.5 (zamanlama ve önleme), §6.3-6.4, §7.2-7.3 (ölçümler), Tablo 1. Makalede *olmayanlar*: *t*(*B*) = *t*₀ + *aB* maliyet modeli, blok boyutu için kapalı biçimli israf ifadesi, parçalı ön doldurma (sonraki çalışma; vLLM'in sonraki sürümlerinde var) ve otomatik ön ek önbelleği (makale §4.4 yalnız önceden tanımlı ortak ön ekleri anlatır). Bunlar derste kodla sınanarak verilir.

**Gösterim.** *B*: blok boyutu (token); *L*ᵢ: isteğin o anki uzunluğu (istem + üretilen); *p*ᵢ, *o*ᵢ: istem ve çıktı uzunluğu; *κ*: bir token'ın KV baytı; *N*: havuzdaki slot sayısı; *S*: statik batch boyutu. Bu dizide *M* katman sayısıdır; makaledeki blok boyutu *B* ve batch boyutu için de *B* kullanılır: bağlamdan ayırt edilir (batch için bu derste çoğunlukla "eşzamanlı istek sayısı" *n* yazılır).

#### Bölüm 1. Sunum ölçütleri ve adım süresi modeli

![Türetme kartı: Bölüm 1. Sunum ölçütleri ve adım süresi modeli](gorsel/k5-tur-01.png)

*Türetme kartı: Bölüm 1. Sunum ölçütleri ve adım süresi modeli (adımlar numaralı).*

#### Bölüm 2. Statik batch ve sürekli batch

![Türetme kartı: Bölüm 2. Statik batch ve sürekli batch](gorsel/k5-tur-02.png)

*Türetme kartı: Bölüm 2. Statik batch ve sürekli batch (adımlar numaralı).*

#### Bölüm 3. Bitişik ayırmanın üç israfı (§3.1, Şekil 2-3)

Eski sistem isteğe *R*ᵢ slot ayırır (en uzun uzunluk ya da tahmin). *t* anında istek *L*ᵢ(*t*) = *p*ᵢ + *g*ᵢ(*t*) slot kullanır; *g*ᵢ üretilen token. Sonunda *p*ᵢ + *o*ᵢ slot kullanacaktır.

![Türetme kartı: Bölüm 3. Bitişik ayırmanın üç israfı (§3.1, Şekil 2-3)](gorsel/k5-tur-03.png)

*Türetme kartı: Bölüm 3. Bitişik ayırmanın üç israfı (§3.1, Şekil 2-3) (adımlar numaralı).*

#### Bölüm 4. Sayfalı ayırma: israfın sınırı

![Türetme kartı: Bölüm 4. Sayfalı ayırma: israfın sınırı](gorsel/k5-tur-04.png)

*Türetme kartı: Bölüm 4. Sayfalı ayırma: israfın sınırı (adımlar numaralı).*

#### Bölüm 5. PagedAttention: denklem (4)

Başlangıç, denklem (3): *a*ᵢⱼ = (exp(*q*ᵢᵀ*k*ⱼ/√*d*))/(Σₜ₌₁ⁱ exp(*q*ᵢᵀ*k*ₜ/√*d*)), *o*ᵢ = Σⱼ₌₁ⁱ *a*ᵢⱼ*v*ⱼ.

![Türetme kartı: Bölüm 5. PagedAttention: denklem (4)](gorsel/k5-tur-05.png)

*Türetme kartı: Bölüm 5. PagedAttention: denklem (4) (adımlar numaralı).*

#### Bölüm 6. Paylaşım: referans sayacı ve yazınca kopyala

![Türetme kartı: Bölüm 6. Paylaşım: referans sayacı ve yazınca kopyala](gorsel/k5-tur-06.png)

*Türetme kartı: Bölüm 6. Paylaşım: referans sayacı ve yazınca kopyala (adımlar numaralı).*

#### Bölüm 7. Ön ek önbelleği

![Türetme kartı: Bölüm 7. Ön ek önbelleği](gorsel/k5-tur-07.png)

*Türetme kartı: Bölüm 7. Ön ek önbelleği (adımlar numaralı).*

#### Bölüm 8. Önleme: takas ve yeniden hesaplama

![Türetme kartı: Bölüm 8. Önleme: takas ve yeniden hesaplama](gorsel/k5-tur-08.png)

*Türetme kartı: Bölüm 8. Önleme: takas ve yeniden hesaplama (adımlar numaralı).*

#### Bölüm 9. Parçalı ön doldurma (chunked prefill)

![Türetme kartı: Bölüm 9. Parçalı ön doldurma (chunked prefill)](gorsel/k5-tur-09.png)

*Türetme kartı: Bölüm 9. Parçalı ön doldurma (chunked prefill) (adımlar numaralı).*

#### Bölüm 10. vLLM'de kullanım (bu makinede çalıştırılmadı)

![Türetme kartı: Bölüm 10. vLLM'de kullanım (bu makinede çalıştırılmadı)](gorsel/k5-tur-10.png)

*Türetme kartı: Bölüm 10. vLLM'de kullanım (bu makinede çalıştırılmadı) (adımlar numaralı).*

### Elle örnek

#### Örnek 1: blok tablosu, *B* = 4, 7 token'lık istem (makale Şekil 6 gibi)

![Türetme kartı: Örnek 1: blok tablosu, B = 4, 7 token'lık istem (makale Şekil 6 gibi)](gorsel/k5-tur-11.png)

*Türetme kartı: Örnek 1: blok tablosu, B = 4, 7 token'lık istem (makale Şekil 6 gibi) (adımlar numaralı).*

#### Örnek 2: çatallama ve yazınca kopyala (7 token, iki örnek, *B* = 4)

![Türetme kartı: Örnek 2: çatallama ve yazınca kopyala (7 token, iki örnek, B = 4)](gorsel/k5-tur-12.png)

*Türetme kartı: Örnek 2: çatallama ve yazınca kopyala (7 token, iki örnek, B = 4) (adımlar numaralı).*

#### Örnek 3: üç istekte bellek israfı (en uzun uzunluk 512, *B* = 16)

![Türetme kartı: Örnek 3: üç istekte bellek israfı (en uzun uzunluk 512, B = 16)](gorsel/k5-tur-13.png)

*Türetme kartı: Örnek 3: üç istekte bellek israfı (en uzun uzunluk 512, B = 16) (adımlar numaralı).*

#### Örnek 4: statik ve sürekli batch (4 slot, 8 istek)

![Türetme kartı: Örnek 4: statik ve sürekli batch (4 slot, 8 istek)](gorsel/k5-tur-14.png)

*Türetme kartı: Örnek 4: statik ve sürekli batch (4 slot, 8 istek) (adımlar numaralı).*

#### Örnek 5: PagedAttention ile elle dikkat (*d*ₖ = 1, *q* = 1, *k* = (0, 1, 2), *v* = (1, 2, 3), *B* = 2)

![Türetme kartı: Örnek 5: PagedAttention ile elle dikkat (dₖ = 1, q = 1, k = (0, 1, 2), v = (1, 2, 3), B = 2)](gorsel/k5-tur-15.png)

*Türetme kartı: Örnek 5: PagedAttention ile elle dikkat (dₖ = 1, q = 1, k = (0, 1, 2), v = (1, 2, 3), B = 2) (adımlar numaralı).*

### Kod: sıfırdan ve doğrulama

Dosya: `asama-7/kod/0016_vllm_paged.py`. Çalıştırma (depo kökünden): `python araclar\gpu_calistir.py asama-7\.venv-gpu\Scripts\python.exe -X utf8 asama-7\kod\0016_vllm_paged.py > asama-7\kod\cikti\0016_cikti.txt`. Süre 45 s, tepe GPU belleği 1,67 GiB. Tohum sabit. Model: Ders 0008'in GPT'si (`0008_gpt.pt`), Ders 0013'teki `KVGPT` ile yüklenir (`import_module("0013_kv_onbellek")`); dikkat katmanı burada yeniden yazılır: K ve V bitişik tamponda değil, blok havuzunda durur. Ölçüm modeli: `Qwen/Qwen2.5-0.5B-Instruct`, bf16, Hugging Face `generate`.

**Önemli sınırlar.** (1) vLLM çalıştırılmadı; yazılan ayırıcı vLLM'in KV yöneticisinin işlevini (blok tablosu, referans sayacı, yazınca kopyala, ön ek özetleri, önleme) küçük ölçekte yeniden üretir, hızını değil *doğruluğunu ve bellek davranışını* sınar. (2) Dikkat çekirdeği saf PyTorch'tur: önce bloklar toplanır (gather) ya da denk. (4)'ün blok döngüsü kullanılır; gerçek vLLM çekirdeği tek GPU çekirdeğinde bloktan okur. (3) Sürekli batch ve statik batch karşılaştırması *benzetimdir*; maliyet modeli (adım süresi *t*₀ + *an*, ön doldurma *c*ₚ) Hugging Face ölçümünden uydurulmuştur. (4) Sayfalı benzetimdeki "verim" yineleme sayısı oranıdır (her yineleme batch kadar token üretir); önlemenin yeniden hesaplama maliyeti ayrıca hesaplanır (çıktı 15b).

**Blok ayırıcı** (dosyadan birebir):

```
class BlokYoneticisi:
    """Fiziksel blokların ayırıcısı. Serbest liste KARIŞTIRILIR: bloklar bitişik olmak zorunda değildir (Şekil 6)."""

    def __init__(self, n_blok, B, tohum=0):
        self.n, self.B = n_blok, B
        sira = list(range(n_blok))
        random.Random(tohum).shuffle(sira)
        self.serbest = OrderedDict((b, None) for b in sira)
        self.ref = [0] * n_blok
        self.hash_blok, self.blok_hash = {}, {}      # ön ek önbelleği: zincir özeti <-> blok
        self.kopyalar = []                           # bekleyen yazınca-kopyala işleri (kaynak, hedef)
        self.stat = dict(cow=0, onek_blok=0)

    def bos(self):
        return len(self.serbest)

    def _al(self):
        if not self.serbest:
            raise BellekDoldu
        b, _ = self.serbest.popitem(last=False)
        h = self.blok_hash.pop(b, None)              # blok yeniden kullanılıyor: eski özetini sil
        if h is not None:
            self.hash_blok.pop(h, None)
        self.ref[b] = 1
        return b

    def _birak(self, b):
        self.ref[b] -= 1
        if self.ref[b] == 0:
            self.serbest[b] = None                   # listenin sonuna; özeti (varsa) kalır: ön ek önbelleği

    def gerekli_blok(self, dizi, hedef):
        """Dizi n_onb -> hedef token'a ilerlerken gereken YENİ fiziksel blok sayısı (yazınca kopyala dahil)."""
        B = self.B
        yeni = max(0, -(-hedef // B) - len(dizi.tablo))
        bi = dizi.n_onb // B
        if dizi.n_onb % B != 0 and bi < len(dizi.tablo) and self.ref[dizi.tablo[bi]] > 1 and dizi.n_onb < hedef:
            yeni += 1
        return yeni

    def ayir(self, dizi, hedef):
        if self.gerekli_blok(dizi, hedef) > self.bos():
            raise BellekDoldu
        B = self.B
        bi = dizi.n_onb // B
        if dizi.n_onb % B != 0 and bi < len(dizi.tablo) and self.ref[dizi.tablo[bi]] > 1 and dizi.n_onb < hedef:
            eski = dizi.tablo[bi]                    # paylaşılan, yarı dolu blok: yazmadan önce kopyala
            yeni = self._al()
            self.kopyalar.append((eski, yeni))
            self._birak(eski)
            dizi.tablo[bi] = yeni
            self.stat["cow"] += 1
        while len(dizi.tablo) < -(-hedef // B):
            dizi.tablo.append(self._al())

    def catalla(self, dizi):
        """Paralel örnekleme / ışın: tabloyu kopyala, her fiziksel blokun referans sayacını artır (veri kopyalanmaz)."""
        c = Dizi(dizi.tok)
        c.tablo, c.n_onb, c.istem, c.hedef = list(dizi.tablo), dizi.n_onb, dizi.istem, dizi.hedef
        for b in c.tablo:
            self.ref[b] += 1
        return c

    def birak(self, dizi):
        for b in dizi.tablo:
            self._birak(b)
        dizi.tablo = []

    # ---- ön ek önbelleği: tam bloğun özeti = hash(önceki blokların özeti, bu bloğun token'ları)
    def _zincir(self, onceki, tokenlar):
        return hash((onceki, tuple(tokenlar)))

    def onek_esle(self, dizi):
        B, h, n = self.B, 0, 0
        while (n + 1) * B <= len(dizi.tok) - 1:      # son token'ın logit'i gerekir: en az 1 token hesaplanmalı
            h2 = self._zincir(h, dizi.tok[n * B:(n + 1) * B])
            b = self.hash_blok.get(h2)
            if b is None:
                break
            if self.ref[b] == 0:
                del self.serbest[b]                  # serbest listedeki bloğu diriltir
            self.ref[b] += 1
            dizi.tablo.append(b)
            h, n = h2, n + 1
        dizi.n_onb = n * B
        self.stat["onek_blok"] += n
        return n * B

    def kaydet(self, dizi):
        B, h = self.B, 0
        for n in range(dizi.n_onb // B):
            h = self._zincir(h, dizi.tok[n * B:(n + 1) * B])
            b = dizi.tablo[n]
            if h not in self.hash_blok:
                self.hash_blok[h] = b
                self.blok_hash[b] = h
```

**PagedAttention, denk. (4)** ve sayfalı ileri geçiş (tek geçişte ön doldurma ve kod çözme karışık; blok tablosundan okur):

```
def paged_dikkat_blok(q, Kh, Vh, tablo, L, B):
    """Denk. (4): tek sorgu için blok blok skor, tüm bloklar üzerinde softmax, blok blok değer toplamı.
    q: (h, dh); Kh, Vh: (N_blok, h, B, dh) fiziksel havuz; tablo: fiziksel blok kimlikleri; L: önbellekteki token sayısı."""
    dh = q.size(-1)
    skor = []
    for j, b in enumerate(tablo):
        n = min(B, L - j * B)
        skor.append(torch.einsum("hd,hbd->hb", q, Kh[b][:, :n]) / math.sqrt(dh))
    a = torch.cat(skor, 1).softmax(-1)               # (h, L): payda TÜM bloklar üzerinden
    o = torch.zeros_like(q)
    for j, b in enumerate(tablo):
        n = min(B, L - j * B)
        o = o + torch.einsum("hb,hbd->hd", a[:, j * B:j * B + n], Vh[b][:, :n])
    return o
```

```
def ileri(self, isler, blok_dongusu=False):
    """isler: [(dizi, n_yeni)]. Her dizi için tok[n_onb : n_onb + n_yeni] işlenir, K ve V bloklara yazılır.
    Döner: her işin son token logiti (V,). Tek ileri geçişte ön doldurma ve kod çözme karışık olabilir."""
    m, B = self.m, self.B
    ids, pos, blk, ofs, kes = [], [], [], [], []
    for dizi, n in isler:
        self.yon.ayir(dizi, dizi.n_onb + n)
        for t in range(dizi.n_onb, dizi.n_onb + n):
            ids.append(dizi.tok[t]); pos.append(t)
            blk.append(dizi.tablo[t // B]); ofs.append(t % B)
        kes.append(len(ids))
    self._kopyalari_uygula()
    ids, pos, blk, ofs = (torch.tensor(a, device=AYGIT) for a in (ids, pos, blk, ofs))
    x = m.emb(ids)                                # (N, d)
    for l, b in enumerate(m.bloklar):
        a = b.attn
        hh = b.norm1(x)
        cos, sin = a.cos[pos][:, None, :], a.sin[pos][:, None, :]
        q = a.W_q(hh).view(-1, self.h, self.dh)
        k = a.W_k(hh).view(-1, self.G, self.dh)
        v = a.W_v(hh).view(-1, self.G, self.dh)
        q = q * cos + d7.dondur_yari(q) * sin
        k = k * cos + d7.dondur_yari(k) * sin     # anahtar RoPE ile döndürülmüş saklanır (Ders 0013)
        self.K[l][blk, :, ofs] = k
        self.V[l][blk, :, ofs] = v
        o = torch.empty_like(q)
        bas = 0
        for (dizi, n), son in zip(isler, kes):
            P = dizi.n_onb
            L = P + n
            tablo = dizi.tablo[:-(-L // B)]
            qs = q[bas:son]                       # (n, h, dh)
            if blok_dongusu and n == 1:
                o[bas] = paged_dikkat_blok(qs[0], self.K[l], self.V[l], tablo, L, B)
            else:
                Kg = self.K[l][tablo].permute(1, 0, 2, 3).reshape(self.G, -1, self.dh)[:, :L]
                Vg = self.V[l][tablo].permute(1, 0, 2, 3).reshape(self.G, -1, self.dh)[:, :L]
                maske = torch.arange(L, device=AYGIT)[None, :] <= (P + torch.arange(n, device=AYGIT))[:, None]
                og = F.scaled_dot_product_attention(qs.transpose(0, 1)[None], Kg[None], Vg[None], attn_mask=maske)
                o[bas:son] = og[0].transpose(0, 1)
            bas = son
        x = x + a.W_o(o.reshape(-1, self.h * self.dh))
        x = x + b.ffn(b.norm2(x))
    son_idx = torch.tensor([s - 1 for s in kes], device=AYGIT)
    logit = m.bas(m.son_norm(x[son_idx]))
    for dizi, n in isler:
        dizi.n_onb += n
        self.yon.kaydet(dizi)
    self.islenen += len(ids)
    return logit
```

**Önleme** (takas ve yeniden hesaplama):

```
def takas_cik(self, dizi):
    veri = [(self.K[l][dizi.tablo].cpu(), self.V[l][dizi.tablo].cpu()) for l in range(self.M)]
    nb = len(dizi.tablo)
    self.yon.birak(dizi)
    return veri, nb
```

```
def takas_gir(self, dizi, veri, nb):
    for _ in range(nb):
        dizi.tablo.append(self.yon._al())
    for l, (k, v) in enumerate(veri):
        self.K[l][dizi.tablo] = k.to(AYGIT)
        self.V[l][dizi.tablo] = v.to(AYGIT)
```

```
def yeniden_hesaplamaya_at(self, dizi):
    self.yon.birak(dizi)
    dizi.n_onb = 0
```

**Bellek benzetimi** (doymuş kuyruk; bitişik ayırıcı ilk uyan boşluğu arar, sayfalı ayırıcı blok sayar ve havuz dolunca en son kabul edileni önler):

```
def simule_sayfali(p, o, N, B):
    n_blok = N // B
    serbest = n_blok
    kuy = deque((int(i), int(p[i])) for i in range(len(p)))   # (kimlik, KV'si gereken token sayısı); önlenen başa döner
    cal = []                                                   # [kimlik, uzunluk, blok sayısı, üretilen]
    it, onleme, yeniden = 0, 0, 0
    top = dict(kul=0.0, bos_ic=0.0, serbest=0.0)
    batch, n_ol = 0, 0
    while kuy or cal:
        for r in list(cal):                                    # her çalışanın sıradaki token'ı için yer
            if r not in cal:
                continue
            gerek = -(-(r[1] + 1) // B)
            while gerek > r[2]:
                if serbest == 0:
                    v = cal[-1]                                # en son kabul edilen önlenir (FCFS'in tersi)
                    cal.remove(v)
                    serbest += v[2]
                    kuy.appendleft((v[0], v[1]))
                    onleme += 1
                    yeniden += v[1]
                    if v is r:
                        break
                    continue
                serbest -= 1
                r[2] += 1
        while kuy:
            i, L = kuy[0]
            gerek = -(-(L + 1) // B)
            if gerek > serbest:
                break
            kuy.popleft()
            serbest -= gerek
            uretilen = int(L - p[i]) if L >= p[i] else 0
            cal.append([i, L, gerek, uretilen])
        if kuy:
            kul = sum(r[1] for r in cal)
            blok = sum(r[2] for r in cal) * B
            top["kul"] += kul / N
            top["bos_ic"] += (blok - kul) / N
            top["serbest"] += serbest * B / N
            batch += len(cal)
            n_ol += 1
        it += 1
        for r in list(cal):
            r[1] += 1
            r[3] += 1
            if r[3] >= o[r[0]]:
                serbest += r[2]
                cal.remove(r)
    pay = {k: v / max(n_ol, 1) for k, v in top.items()}
    return it, batch / max(n_ol, 1), pay, onleme, yeniden
```

**vLLM kullanımı** (dosyada sabit olarak durur; **bu makinede çalıştırılmadı**, Linux ya da WSL2 gerekir; son satır kabuk komutudur, Python değildir):

```
VLLM_KULLANIM = """from vllm import LLM, SamplingParams
llm = LLM(model="Qwen/Qwen2.5-0.5B-Instruct", gpu_memory_utilization=0.5, max_model_len=2048)
cikti = llm.generate(["Merhaba"], SamplingParams(temperature=0.0, max_tokens=64))
print(cikti[0].outputs[0].text)
vllm serve Qwen/Qwen2.5-0.5B-Instruct --port 8100 --gpu-memory-utilization 0.5 --max-model-len 2048
"""
```

Çıktı (dosyadan birebir, `0016_cikti.txt`):

```


=== 1. Kurulum ===
Python 3.12.10, torch 2.15.0+cu132, aygıt NVIDIA GeForce RTX 5070 Ti, işletim sistemi Windows
vLLM kurulu mu: hayır (Windows'ta resmî destek yok; bu derste vLLM ÇALIŞTIRILMADI)
Ders 0008 GPT'si: V=1024, d=384, h=6, d_k=64, M=6; fp32 KV = 2*M*h*d_k*4 = 18432 bayt/token

=== 2. KV önbellek bayt hesabı (§3) ===
OPT-13B: 2 (K,V) * 5120 * 40 katman * 2 bayt (fp16) = 819200 bayt = 800 KiB/token; 2048 token: 1.562 GiB = 1.678 GB
Qwen2.5-0.5B: M=24, H_kv=2, H=14, d_k=64, bf16: 2*24*2*64*2 = 12288 bayt/token = 12 KiB; blok (B=16) = 192 KiB; 2048 token = 24 MiB

=== 3. Elle örnek: blok tablosu (Şekil 6) ve yazınca kopyala (Şekil 8); B=4, havuz 8 blok ===
serbest liste (karışık): [3, 6, 1, 5, 7, 0, 4, 2]
istem 7 token: ceil(7/4) = 2 blok. dizi 1: tablo [3, 6], dolu 7; son blokta 3 dolu, 1 boş
kod çözme adımı 1: dizi 1: tablo [3, 6], dolu 8; blok sayısı 2
kod çözme adımı 2: dizi 1: tablo [3, 6, 1], dolu 9; blok sayısı 3
7 token -> 2 blok; 8. token blok 2'de değil; 9. token yeni blok GEÇTİ
ikinci istem 6 token: dizi 2: tablo [5, 7], dolu 6; serbest blok 3; fiziksel kimlikler bitişik değil: A=[3, 6, 1], B=[5, 7]
çatallama: iki örnek aynı tabloyu paylaşır: [3, 6] ve [3, 6]; referans sayaçları [2, 2]; kullanılan fiziksel blok 2
örnek 1 8. token'ı yazıyor: kopya (kaynak, hedef) = [(6, 1)]; s1 tablo [3, 1]; sayaçlar [2, 1]; s2 tablo [3, 6], sayaçlar [2, 1]
örnek 2 yazıyor: kopya yok mu? True; s2 tablo [3, 6]; sayaç [2, 1]
yazınca kopyala: 8 token'dan sonra 3 fiziksel blok (paylaşılmasa 4): kullanılan 3, kopya 1 GEÇTİ

=== 4. Elle örnek: bitişik ayırma ve sayfalı ayırma israfı (3 istem, en uzun uzunluk 512, B=16) ===
istem p, çıktı o, üretilen g -> kullanılan p+g | Max rezerv | Pow2 rezerv | Oracle rezerv | sayfalı (ceil((p+g)/16)*16)
  p=  7 o=  5 g=  2 ->    9 |  512 |   16 |   12 |   16
  p= 30 o= 50 g= 20 ->   50 |  512 |  128 |   80 |   64
  p=100 o=300 g=100 ->  200 |  512 |  512 |  400 |  208
toplam kullanılan 259; verim: Max 0.169, Pow2 0.395, Oracle 0.526, sayfalı 0.899
sayfalı israf <= istem başına B-1 slot: 29 <= 45 GEÇTİ

=== 4b. Elle örnek: statik batch ve sürekli batch (4 slot, 8 istek, çıktı uzunlukları verili, ön doldurma maliyeti yok) ===
  statik grup [10, 40, 25, 100]: 100 adım, 400 slot-adım, kullanılan 175
  statik grup [30, 5, 60, 20]: 60 adım, 240 slot-adım, kullanılan 115
toplam token 290; statik: 160 adım, slot doluluğu 0.4531; sürekli: 100 adım, alt sınır ceil(290/4) = 73; sürekli/statik hız 1.60x
sürekli batch adım sayısı <= statik GEÇTİ

=== 4c. vLLM KV havuzu boyutu: blok sayısı = KV'ye kalan bayt / blok baytı ===
makale Tablo 1 (13B, A100 40 GB): parametre 26 GB, KV için 12 GB; 12 GiB / 819200 bayt = 15729 slot (makale 15.7K); B=16 ile 983 blok
Qwen2.5-0.5B, 16 GiB kart, gpu_memory_utilization=0.3: (16*0.3 - 1 - 1) GiB = 2.80 GiB / 196608 bayt/blok = 15291 blok = 244656 token
Qwen2.5-0.5B, 16 GiB kart, gpu_memory_utilization=0.5: (16*0.5 - 1 - 1) GiB = 6.00 GiB / 196608 bayt/blok = 32768 blok = 524288 token
Qwen2.5-0.5B, 16 GiB kart, gpu_memory_utilization=0.9: (16*0.9 - 1 - 1) GiB = 12.40 GiB / 196608 bayt/blok = 67720 blok = 1083520 token

=== 4d. Elle örnek: PagedAttention, d_k=1, q=1, k=(0,1,2), v=(1,2,3), B=2 (bloklar fiziksel 3 ve 0) ===
skor s_j = q k_j = [0.0, 1.0, 2.0]; exp = [1.0, 2.7183, 7.3891]; Z = 11.1073; sıradan dikkat çıkışı = 2.5752
  blok 0: üstel toplamı z = 3.7183; ağırlıklar A = [0.09003, 0.24473]; katkı = 0.5795
  blok 1: üstel toplamı z = 7.3891; ağırlıklar A = [0.66524]; katkı = 1.9957
blok katkılarının toplamı = 2.5752 (payda ortak Z)
yanlış: her blok kendi payda ile = 4.7311
paged_dikkat_blok (tablo [3, 0], L=3) = 2.5752
blok toplamı = sıradan dikkat = kod GEÇTİ

=== 5. PagedAttention = sıradan dikkat (denk. (4)); bitişik olmayan bloklarda ===
L=10, B=4, blok tablosu [7, 2, 9] (son blokta 2 dolu slot); en büyük fark 1.67e-16 (float64)
PagedAttention (blok blok) = sıradan dikkat GEÇTİ
yanlış (her blok kendi içinde softmax, payda ortak değil): fark 1.405
başka blokların içeriği sonucu değiştirmez: fark 1.7e-16 GEÇTİ

=== 6. Gerçek model: sürekli batch + sayfalı KV önbellek; çıktı bitişik önbellekli üretimle aynı mı ===
[gather] 5 istemin üretimi bitişik KV önbellekli üretimle token token aynı: 5/5; 50 yineleme; tepe 8 blok GEÇTİ
  yineleme 0: (dizi, bu adımda işlenen token) [(5, 5), (6, 12), (7, 20)]; kullanılan blok 4
  yineleme 1: (dizi, bu adımda işlenen token) [(5, 1), (6, 1), (7, 1)]; kullanılan blok 4
  yineleme 2: (dizi, bu adımda işlenen token) [(5, 1), (6, 1), (7, 1)]; kullanılan blok 4
  yineleme 10: (dizi, bu adımda işlenen token) [(5, 1), (7, 1), (8, 33)]; kullanılan blok 6
  hesaplanan toplam token 194; bitişik ayırma toplamı 194
[denk.(4) blok döngüsü] 5 istemin üretimi bitişik KV önbellekli üretimle token token aynı: 5/5; 50 yineleme; tepe 8 blok GEÇTİ
33 token'lık istemin blok tablosu (fiziksel): [29, 1, 5] (karışık serbest liste; sıralı değil)

=== 7. Parçalı ön doldurma (chunked prefill): 150 token'lık istem, parça 32 ===
tek geçiş ve 5 parça: son token logit farkı 1.43e-06; hesaplanan token 150 ve 150
parçalı ön doldurma = tek geçiş (eşik 1e-4) GEÇTİ
  sonraki 20 token bitişik üretimle aynı GEÇTİ
  sonraki 20 token bitişik üretimle aynı GEÇTİ

=== 8. Ön ek önbelleği: 48 token'lık ortak sistem istemi, B=16 (3 tam blok), 4 istek ===
önbellek kapalı: ön doldurmada hesaplanan token 238; eşleşen blok 0
önbellek açık: ön doldurmada hesaplanan token 94; eşleşen blok 9
toplam istem token'ı 238; açıkken hesaplanan 94 (= 238 - 3 istek * 48); tasarruf 60.5%
ön ek önbelleği logit'i değiştirmez (eşik 1e-4): fark 2.86e-06 GEÇTİ
tasarruf = 3 * 48 token GEÇTİ

=== 9. Paralel örnekleme: 21 token'lık istem, 3 örnek, sıcaklık 1.0; yazınca kopyala ve blok tasarrufu ===
çatallama sonrası: tablo [4, 12], sayaçlar [3, 3], kullanılan blok 2
ilk kod çözme adımı: yazınca kopyala sayısı 2; kullanılan blok 4; tablolar [[4, 24], [4, 2], [4, 12]]
3 örneğin token'ları bağımsız bitişik üretimle aynı (aynı rastgele sayılar): 3/3 GEÇTİ
fiziksel blok: sayfalı paylaşımlı 7; paylaşımsız 9 (3 * ceil(41/16) = 3 * 3); tasarruf 22.2%
yazınca kopyala toplamı 2; tüm örneklerde hesaplanan token 81 (istem yalnız 1 kez: 21 + 3*20 = 81)
istem KV'si bir kez hesaplandı GEÇTİ

=== 10. Önleme (preemption): takas ve yeniden hesaplama; devamın aynı olduğu ===
kesintisiz: 30 token bitişik üretimle aynı GEÇTİ
takas: 30 token bitişik üretimle aynı: 1179648 bayt takas (1152 KiB), 0 token yeniden hesaplandı GEÇTİ
yeniden hesaplama: 30 token bitişik üretimle aynı: 50 token tek ileri geçişte yeniden hesaplandı GEÇTİ

=== 11. Benzetim: sabit KV havuzunda bitişik ayırma ve sayfalı ayırma (doymuş kuyruk, 300 istek, havuz 15 700 slot) ===
istem uzunluğu: ortanca 150, ortalama 213, en çok 1024; çıktı: ortanca 118, ortalama 169, en çok 808; toplam üretilen token 50844
havuz: 15700 slot (OPT-13B, Tablo 1: 15.7K slot); bitişik Max rezervi 2048 slot/istek -> en çok 7 eşzamanlı istek
şema                   yineleme ort.batch | kullanılan rezerv(gelecek) kullanılmayan iç dış parçalanma  boş artık (havuz payı)
Max (2048 rezerv)          7326       7.0 |      0.162           0.068            0.683          0.000      0.087
Pow2 (2^k >= p+o)          3005      18.1 |      0.418           0.180            0.249          0.148      0.005
Oracle (tam p+o)           2129      26.0 |      0.587           0.260            0.000          0.152      0.001
Sayfalı (B=16)             1410      43.3 |      0.965           0.000            0.023          0.000      0.011
  Max (2048 rezerv)     : Max'a göre verim 1.00x (yineleme sayısı oranı; her yineleme batch kadar token üretir)
  Pow2 (2^k >= p+o)     : Max'a göre verim 2.44x (yineleme sayısı oranı; her yineleme batch kadar token üretir)
  Oracle (tam p+o)      : Max'a göre verim 3.44x (yineleme sayısı oranı; her yineleme batch kadar token üretir)
  Sayfalı (B=16)        : Max'a göre verim 5.20x (yineleme sayısı oranı; her yineleme batch kadar token üretir)
sayfalı: önleme 173 kez, yeniden hesaplanan token 34203
sayfalı ortalama batch > Max ortalama batch GEÇTİ

=== 12. Blok boyutu ve iç parçalanma (aynı 300 istek, son uzunluk L = p+o) ===
   B  ölçülen israf        kuram (B-1)/2/(L+(B-1)/2)  ortalama blok
   1         0.0000                           0.0000          382.1
   2         0.0012                           0.0013          191.3
   4         0.0039                           0.0039           95.9
   8         0.0090                           0.0091           48.2
  16         0.0190                           0.0193           24.3
  32         0.0399                           0.0390           12.4
  64         0.0749                           0.0762            6.5
 128         0.1406                           0.1425            3.5
 256         0.2462                           0.2502            2.0

=== 13. Paylaşım ile blok tasarrufu (paralel örnekleme, n çıktı; B=16) ===
 istem  çıktı   n  paylaşımsız blok  paylaşımlı blok  tasarruf
    21     20   3                 9                7     22.2%
   500    100   4               152               59     61.2%
   100    300   4               100               82     18.0%
  2000     50   8              1032              157     84.8%

=== 14. Ölçüm: Hugging Face generate, Qwen2.5-0.5B-Instruct, bf16, eşzamanlı istek sayısı (vLLM çalıştırılmadı) ===
parametre 494,032,768; istem 64 token, üretim 64 token (EOS kapalı: min_new_tokens), açgözlü
eşzamanlı  TTFT (ms)  adım (ms)  verim token/s  verim/eşz.=1  tepe bellek MiB
        1       42.5      35.77           27.9          1.00             1093
        2       51.6      28.62           69.0          2.48             1096
        4       33.6      28.97          137.7          4.94             1102
        8       28.1      29.61          270.4          9.70             1114
       16       46.0      34.39          462.8         16.60             1137
       32       43.9      36.45          875.0         31.39             1209
       64       66.5      33.06         1905.9         68.37             1365
kod çözme adımı ~ 31.48 ms + 0.051 ms * B (doğrusal uyum); B=64'te adım B=1'in 0.92 katı, verim 68.4 katı
ön doldurma (tek istem, bir ileri geçiş): 128 token 25.4 ms, 512 token 29.0 ms, 1024 token 41.5 ms, 2048 token 47.3 ms; ~ 24.8 ms + 11.84 us/token
512 token'lık KV (6.0 MiB, 32 blok, 48 tensör) GPU->CPU: blok blok 1536 kopya 26.5 ms; katman başına tek toplu kopya 48 kopya 17.83 ms
aynı 512 token'ı yeniden hesaplamak (ön doldurma): 25.0 ms
tepe GPU belleği (bu bölüm): 1.67 GiB

=== 15. Benzetim: statik batch, sürekli batch, parçalı ön doldurma (maliyet modeli HF ölçümünden) ===
maliyet modeli: adım = 31.48 + 0.051*n_kod_çözme + 0.0118*n_ön_doldurma_token  (ms)
120 istek, varış ~ Poisson (ortalama aralık 400 ms); istem ortanca 124 (11 uzun istem 3000-6000); çıktı ortanca 92, ortalama 123, en çok 400
şema                              TTFT ort  TTFT p95  ITL p50  ITL p99  ITL maks  verim tok/s  dolgu israfı
statik S=8                           45087     91421     31.9     31.9      31.9           95         57.9%
statik S=32                          10485     19260     33.1     33.1      33.1          188         68.1%
sürekli (ön doldurma bütün)             56       104     31.9     35.2     104.7          236          0.0%
sürekli + parçalı (bütçe 512)           96       371     32.0     38.0      38.1          235          0.0%
sürekli + parçalı (bütçe 128)          431      1573     32.0     33.6      33.7          228          0.0%
(süreler ms; ITL = iki ardışık token arası süre = adım süresi)

=== 15b. Benzetimdeki önlemenin süre maliyeti (ölçülen ön doldurma maliyetiyle) ===
yeniden hesaplanan 34203 token * 11.84 us/token = 0.40 s; kod çözme süresi 1410 yineleme * (31.48 + 0.051*43.3) ms = 47.5 s; önleme eki 0.9%

=== 16. Şekiller ===
kaydedildi: 0016_bellek_israfi.png, 0016_esli_istek.png

toplam süre 45 s; tepe GPU belleği: 1.67 GiB
```

![Sol: KV havuzunun kime gittiği, Max, Pow2, Oracle ve sayfalı şemada. Sağ: blok boyutuna göre iç parçalanma.](gorsel/k5-sek-04.png)

*Şekil 4. Sol: KV havuzu payları (doymuş dönem ortalaması; yeşil kullanılan, turuncu ileride kullanılacak rezerv, kırmızı hiç kullanılmayacak iç parçalanma, mor dış parçalanma, gri bir isteğe yetmeyen artık). Sağ: blok boyutuna göre iç parçalanma (çıktı 12).*

![Hugging Face generate: eşzamanlı istek sayısına göre verim, TTFT ve kod çözme adımı; benzetimde token arası süre.](gorsel/k5-sek-05.png)

*Şekil 5. Sol ve orta: Qwen2.5-0.5B, Hugging Face `generate`, eşzamanlı istek sayısına göre verim, TTFT ve adım süresi (çıktı 14). Sağ: benzetimde token arası süre (çıktı 15).*

### Bulgular: bu ölçümler neyi gösterir

![Türetme kartı: ](gorsel/k5-tur-16.png)

*Türetme kartı:  (adımlar numaralı).*

**Sınırlar.** vLLM'in kendi çekirdeği, CUDA graph'ı ve zamanlayıcısı çalıştırılmadı; hızlar Hugging Face `generate` ile ölçüldü. Benzetimdeki iş yükü (lognormal uzunluklar) gerçek trafik değildir; sayılar yön gösterir. Makalenin 2-4 kat verim sayısı bu derste yeniden üretilmedi.

### Sık yapılan hatalar

**Hata 1: her isteğe en uzun uzunluk kadar bitişik yer ayırmak.** Belirti: GPU belleği dolu görünür, eşzamanlı istek sayısı çok düşük, verim düşük. Neden: çıktı uzunluğu bilinmez; rezerv ve iç parçalanma havuzu yer (Bölüm 3). Ölçüm (benzetim, 15 700 slot, rezerv 2048): ortalama 7,0 eşzamanlı istek; havuzun yalnız 0,162'si kullanılan token, 0,683'ü iç parçalanma. Çözüm: sayfalı ayırma (43,3 istek) ya da en azından gerçek uzunluğa yakın rezerv.

**Hata 2: blok başına ayrı softmax almak.** Belirti: çıktı bozuk, hata mesajı yok. Neden: payda bütün bloklar üzerinden alınmalıdır (denk. (4)); blok içi normalleştirme ağırlıkların toplamını blok sayısına çıkarır. Ölçüm: elle örnekte 4,7311 (doğrusu 2,5752); *B* = 4, *L* = 10 rastgele örnekte fark 1,405. Çözüm: önce bütün skorlar (ya da çalışan *m*, ℓ), sonra ortak payda; birim testle sıradan dikkatle karşılaştır (fark 10⁻¹⁶ olmalı).

**Hata 3: ortak bloğa kopyalamadan yazmak.** Belirti: paralel örneklemede bir örneğin token'ı öbürünün bağlamında görünür; çıktılar birbirine karışır. Neden: yarım dolu son istem bloğu iki tablodan gösterilir; ikisi de aynı slotlara farklı token'ın KV'sini yazar. Çözüm: yazmadan önce sayaca bak; sayaç > 1 ise bloğu kopyala (Bölüm 6). Kodda sayaçlar [2, 1] olunca ikinci örnek kopyasız yazar ve üç örneğin de çıktısı bağımsız üretimle aynı çıktı (3/3).

**Hata 4: ön ek özetini yalnız bloğun token'larından üretmek.** Belirti: ön ek önbelleği isabet eder ama çıktı farklı olur. Neden: bir bloğun K ve V'si yalnız kendi token'larına değil konumuna (RoPE) ve önündeki bütün bağlama bağlıdır. Aynı 16 token farklı konumda ya da farklı öncülden sonra farklı KV üretir. Çözüm: zincir özeti *h*ⱼ = *H*(*h*ⱼ₋₁, token'lar) (Bölüm 7). Kodda zincirli eşleme logit'i değiştirmedi (fark 2,86·10⁻⁶). İkinci tuzak: istemin tamamı önbellekteyse hiç token hesaplanmaz ve son logit'i yoktur; en az 1 token hesapla.

**Hata 5: önlemede dizinin yalnız bazı bloklarını atmak.** Belirti: dizi geri dönünce KV'nin ortası boş; dikkat çöp okur. Neden: bir dizinin bütün blokları her adımda birlikte okunur. Çözüm: ya hep ya hiç; aynı isteğin dizileri birlikte (§4.5). Geri getirirken ya bütün blokları yaz (takas) ya da bütün token'ları yeniden hesapla. Kodda ikisi de 30 token'ı kesintisiz üretimle aynı verdi.

**Hata 6: benzetim sayısını gerçek hız diye sunmak.** Belirti: "5,2 kat hızlanma" cümlesi. Neden: benzetimde her yineleme aynı süredir, ön doldurma ve önleme maliyeti sayılmaz. Ölçüm: çıktı 15b önlemenin yeniden hesaplama ekini ayrı hesaplar; yine de gerçek vLLM çekirdeği, CUDA graph ve zamanlayıcı ek yükü yoktur. Çözüm: benzetimi "yön gösterir" diye işaretle; sayıyı gerçek sistemde ölç.

**Hata 7: sunucuyu varsayılan portta başlatmak.** Belirti: "address already in use", ya da bağlandığın servis başka bir hizmettir. Neden: 8000 gibi yaygın portlar çoğu makinede başka hizmetle çakışır; bu makinede 8000, 1984, 8554, 8555 canlı kuruluma aittir. Çözüm: `--port 8100` gibi boş bir port seç ve önce dinleyen var mı bak.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Statik batch'te 4 istek var; çıktı uzunlukları 10, 40, 25 ve 100 token. Boşa giden slot-adım oranı nedir?

a) 0,4375

b) 0,5625

c) 0,25

d) 0,175

**Soru 2.** Blok boyutu *B* = 16. 50 token'lık bir dizi kaç fiziksel blok tutar ve kaç slot boşa gider?

a) 3 blok, 14 slot

b) 4 blok, 2 slot

c) 4 blok, 14 slot

d) 4 blok, 64 slot

**Soru 3.** İki örnek, referans sayacı 2 olan, yarım dolu bir bloğu paylaşıyor. Örnek 1 bloğa yeni token yazmak istiyor. Ne olur?

a) Yeni blok alınır, içerik kopyalanır, eski bloğun sayacı 1'e düşer, örnek 1 tablosunu yeni bloğa çevirir ve oraya yazar

b) Örnek 1 doğrudan yazar; örnek 2 de yeni token'ı görür

c) Her iki örneğin tablosu da yeni bloğa taşınır

d) Sayaç 3'e çıkar ve örnek 1 yazar

**Soru 4.** B=16, 48 token'lık ortak sistem istemi, 4 istek, ön ek önbelleği açık, ilk istek önbelleği doldurdu. Ön doldurmada kaç token hesaplanmaz (atlanır)?

a) 48

b) 96

c) 192

d) 144

**Soru 5.** PagedAttention çekirdeği her bloğun skorlarına ayrı ayrı softmax uygular ve çıktıları toplarsa ne olur?

a) Sonuç aynı kalır; yalnız bellek erişimi değişir

b) Ağırlıkların toplamı blok sayısına çıkar; çıktı yanlış olur

c) Sonuç aynı kalır, çünkü softmax bloklara bağımsızdır

d) Çıktı NaN olur

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

### Kendin yap

1. **KV havuzu boyutu.** 32 katmanlı, *H*ₖᵥ = 8, *d*ₖ = 128, fp16 bir model. KV'ye 24 GiB kaldı. (a) *κ* kaç bayt? (b) *B* = 16 ile kaç blok ve kaç token? (c) Max rezerv 4096 ile kaç eşzamanlı istek? (d) Ortalama uzunluğu 600 token olan istekle sayfalı ayırmada yaklaşık kaç istek (istek başına (*B* − 1)/2 israf ekle)?

**Cevap:**

(a) *κ* = 2·32·8·128·2 = 131 072 bayt = 128 KiB. (b) Blok = 16·128 KiB = 2 MiB; 24·1024/2 = 12 288 blok = 196 608 token. (c) ⌊196 608/4096⌋ = 48 istek. (d) 196 608/(600 + 7,5) = 323,6, yani yaklaşık 323 istek; Max rezervin 6,7 katı.

```
kappa = 2 * 32 * 8 * 128 * 2
blok = 16 * kappa
n_blok = 24 * 2**30 // blok
print(kappa, blok, n_blok, n_blok * 16, n_blok * 16 // 4096, (n_blok * 16) / (600 + 7.5))
```

1. **Paylaşım.** İstem *p* = 1000, çıktı *o* = 200, *n* = 5 örnek, *B* = 16. Paylaşımsız ve paylaşımlı blok sayısını ve tasarruf oranını hesapla.

**Cevap:**

*s* = ⌊1000/16⌋ = 62; ⌈1200/16⌉ = 75. Paylaşımsız 5·75 = 375. Paylaşımlı 62 + 5·(75 − 62) = 127. Tasarruf 1 − 127/375 = 0,661; formülle (*n* − 1)*s*/(*n*·75) = 4·62/375 = 0,661.

```
B, p, o, n = 16, 1000, 200, 5
s, tum = p // B, -(-(p + o) // B)
ayri, pay = n * tum, s + n * (tum - s)
print(ayri, pay, 1 - pay / ayri, (n - 1) * s / (n * tum))
```

1. **Parçalı ön doldurma bütçesi.** Maliyet modeli `t = 31,48 + 0,051 n_dec + 0,0118 n_(pref)` ms. Çalışan 20 kod çözme isteği var; yeni istem 4000 token. (a) Parçasız o adımın süresi? (b) Adım bütçesi *T* = 256 iken adım süresi, parça sayısı ve istemin TTFT'si (yalnız bu istemin adımları)?

**Cevap:**

(a) Parçasız: 31,48 + 0,051·20 + 0,0118·4000 = 79,70 ms. Kod çözen 20 istek bir adımda 79,70 ms bekler (normal adım 32,50 ms). (b) *T* = 256: kod çözme 20 token yer, ön doldurmaya 256 − 20 = 236 token kalır. Adım 31,48 + 1,02 + 0,0118·236 = 35,28 ms. Parça sayısı ⌈4000/236⌉ = 17 (son parça 224 token). İstemin TTFT'si ≈ 599,7 ms. Kazanç: kod çözenlerin en kötü adımı 79,70'ten 35,28 ms'ye iner; bedel: bu istemin ilk token'ı 79,7 ms yerine ≈ 600 ms'de gelir.

```
import math
t0, a, cp = 31.48, 0.051, 0.0118
nd, p, T = 20, 4000, 256
print(t0 + a * nd + cp * p)
kalan, toplam = T - nd, 0.0
while p > 0:
    k = min(kalan, p)
    toplam += t0 + a * nd + cp * k
    p -= k
print(t0 + a * nd + cp * kalan, toplam)
```

**Medium yazısı fikri.** Başlık: "KV önbellek neden bitişik olmak zorunda değil: sıfırdan PagedAttention". Üç şekil: (1) Şekil 1 gibi blok tablosu ve 9 token'lık isteğin üç fiziksel bloğu; (2) Şekil 4 sol: Max, Pow2, Oracle ve sayfalı ayırmada KV havuzunun paylaşımı; (3) Şekil 2: yazınca kopyala ve sayaçlar.

## Konu 6: Proje: RoPE ve KV önbellekli GPT

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 0005).** RoPE'ta sorgu *m*. konumda, anahtar *n*. konumdayken skor neye bağlıdır? Neden?

**Soru 2 (Ders 0008).** GPT'nin başlangıç kaybı neden yaklaşık ln *V* olmalıdır? *V* = 1024 için değeri nedir?

**Soru 3 (Ders 0013).** bir token'ın fp32 KV önbellek baytı, *M* = 6, *h* = 6, *d*ₕ = 64 için nedir?

### Neden gerekli

Önceki on altı ders parçaları tek tek verdi: BPE (0002), dikkat (0003-0004), RoPE (0005-0006), blok (0007), GPT (0008), veri ve ölçek (0009-0011), kod çözme (0012), KV önbellek (0013). Gerçek işte parçalar birlikte çalışmalı ve her birinin katkısı ölçülmeli. Bu proje o birleşimdir.

- **Doğrulama.** Parçalar tek başına doğruysa bütün doğru olmayabilir: konum kaydırması, önbellekte yanlış ofset, eğitimde ve çıkarımda farklı RoPE tablosu sessiz hatalardır. Projede "önbellekli çıktı = önbelleksiz çıktı" ve "bu model = Ders 0008 GPT'si" eşitliklerini sayıyla sınarsın.
- **Karşılaştırma.** "RoPE mutlak konumdan iyidir" cümlesi tek koşuyla kanıtlanmaz. Aynı bütçe, üç tohum, ortalama ve standart sapma gerekir (Aşama 3, Ders 0030).
- **Rapor.** Proje bir sonuç tablosu ve yeniden üretilebilirlik kaydıyla biter. Okuyan başka biri aynı sayıyı çıkarabilmelidir.

**Ölçek sınırı.** Model 11 milyon parametrelidir ve 1,1 MB'lık TinyShakespeare üzerinde eğitilir. Müfredattaki "birkaç saat" yerine koşu başına yaklaşık yarım dakika sürer (tek GPU, bellek 6 GB altında). Sonuçlar bu ölçeğe aittir; "RoPE her ölçekte kazanır" çıkarımı yapılamaz.

### Sezgi

Konum bilgisini vermenin iki yolu var. Mutlak konumda her sıraya bir etiket yapıştırırsın: "bu 17. kelime". Etiket tablosu 256 satırdır; 257. sıra için etiket yoktur. RoPE'ta etiket yapıştırmazsın; sorguyu ve anahtarı konumlarına göre *çevirirsin*. İki vektör arasındaki açı farkı yalnız aralarındaki mesafeye bağlıdır. Çeviri bir formüldür; tablo yoktur, 257. sıra için de çalışır, ama model o açıları hiç görmediyse sonuç bozulabilir. PI ve NTK bu açıları sıkıştırır.

KV önbellek ise bir defter tutmaktır. Yeni kelime yazarken önceki kelimelerin anahtar ve değerlerini yeniden hesaplamazsın; defterden okursun. Defterde anahtar *çevrilmiş* hâliyle durur, çünkü çeviri yalnız kendi konumuna bağlıdır, sorgunun konumuna bağlı değildir.

![KV önbellekli üretim: ön doldurma bütün istemi bir geçişte işler, kod çözme her adımda tek token işler ve önbelleğe ekler](gorsel/k6-sek-01.png)

*Şekil 1. KV önbellekli üretim. Ön doldurma bütün istemi bir ileri geçişte işler ve önbelleği doldurur. Kod çözme adımı tek token işler, onun K ve V'sini ekler (anahtar RoPE ile döndürülmüş saklanır). Sarı: önbellekteki eski konumlar; yeşil: bu adımın yazdığı.*

> **Özet.** Proje beş parçadır: `tokenizer` (Ders 0002'nin BPE'si), `model` (GPT + RoPE + önbellek), `train`, `generate`, `eval`. Hepsi tek dosyada, aynı başlıklarla.

### Matematik: adım adım

Kaynaklar: Su ve ark., RoFormer (2104.09864) §3.4, denk. (13), (15), (16), §3.4.2 (34); Chen ve ark., Position Interpolation (2306.15595) denk. (3), (4); Peng ve ark., YaRN (2309.00071) denk. (18), (19), (22); Shazeer, GLU Variants (2002.05202); Radford ve ark., GPT-2 raporu §2.2 (bayt düzeyi BPE); Jurafsky ve Martin, Böl. 3 (perplexity). Kaynakta *olmayanlar*: KV önbellek formülleri ve proje ölçütleri; bunlar derste türetilir ve kodla sınanır.

**Gösterim.** *V*: sözlük; *d*: gizli boyut; *M*: blok sayısı; *h*: baş sayısı; *d*ₕ = *d*/*h*; *T*: bağlam uzunluğu; `h_ff`: SwiGLU gizli boyutu; *N*: parametre; *D*: eğitim token'ı; *L*: kayıp (nat/token); *κ*: bir token'ın KV baytı. Kayıp doğal logaritmayla; taban 2 gerekirse log₂ ya da /ln 2 açıkça yazılır.

#### Bölüm 1. Proje tanımı: parametre sayısı ve token bütçesi

![Türetme kartı: Bölüm 1. Proje tanımı: parametre sayısı ve token bütçesi](gorsel/k6-tur-01.png)

*Türetme kartı: Bölüm 1. Proje tanımı: parametre sayısı ve token bütçesi (adımlar numaralı).*

#### Bölüm 2. RoPE: göreli konumu dönmeden türetmek (RoFormer §3.4)

![Türetme kartı: Bölüm 2. RoPE: göreli konumu dönmeden türetmek (RoFormer §3.4)](gorsel/k6-tur-02.png)

*Türetme kartı: Bölüm 2. RoPE: göreli konumu dönmeden türetmek (RoFormer §3.4) (adımlar numaralı).*

#### Bölüm 3. Öğrenilmiş mutlak konum

![Türetme kartı: Bölüm 3. Öğrenilmiş mutlak konum](gorsel/k6-tur-03.png)

*Türetme kartı: Bölüm 3. Öğrenilmiş mutlak konum (adımlar numaralı).*

#### Bölüm 4. KV önbellek: neden doğru, ne kazandırır

![Türetme kartı: Bölüm 4. KV önbellek: neden doğru, ne kazandırır](gorsel/k6-tur-04.png)

*Türetme kartı: Bölüm 4. KV önbellek: neden doğru, ne kazandırır (adımlar numaralı).*

#### Bölüm 5. Perplexity ve bayt başına bit

![Türetme kartı: Bölüm 5. Perplexity ve bayt başına bit](gorsel/k6-tur-05.png)

*Türetme kartı: Bölüm 5. Perplexity ve bayt başına bit (adımlar numaralı).*

#### Bölüm 6. Eğitim uzunluğunun ötesi: PI ve NTK-aware

![Türetme kartı: Bölüm 6. Eğitim uzunluğunun ötesi: PI ve NTK-aware](gorsel/k6-tur-06.png)

*Türetme kartı: Bölüm 6. Eğitim uzunluğunun ötesi: PI ve NTK-aware (adımlar numaralı).*

### Elle örnek

#### Örnek 1: RoPE ile dikkat, *d*ₕ = 4, üç token (kodun 3. başlığı aynı sayıları basar)

![Türetme kartı: Örnek 1: RoPE ile dikkat, dₕ = 4, üç token (kodun 3. başlığı aynı sayıları basar)](gorsel/k6-tur-07.png)

*Türetme kartı: Örnek 1: RoPE ile dikkat, dₕ = 4, üç token (kodun 3. başlığı aynı sayıları basar) (adımlar numaralı).*

#### Örnek 2: aynı üç token, KV önbellekle

![Türetme kartı: Örnek 2: aynı üç token, KV önbellekle](gorsel/k6-tur-08.png)

*Türetme kartı: Örnek 2: aynı üç token, KV önbellekle (adımlar numaralı).*

#### Örnek 3: kayıptan bayt başına bite

![Türetme kartı: Örnek 3: kayıptan bayt başına bite](gorsel/k6-tur-09.png)

*Türetme kartı: Örnek 3: kayıptan bayt başına bite (adımlar numaralı).*

#### Örnek 4: eğitimde görülen açılar ve NTK çarpanları (*d*ₕ = 64, *T* = 256, *s* = 2)

![Türetme kartı: Örnek 4: eğitimde görülen açılar ve NTK çarpanları (dₕ = 64, T = 256, s = 2)](gorsel/k6-tur-10.png)

*Türetme kartı: Örnek 4: eğitimde görülen açılar ve NTK çarpanları (dₕ = 64, T = 256, s = 2) (adımlar numaralı).*

### Kod: sıfırdan ve doğrulama

Dosya: `asama-7/kod/0017_rope_kv_gpt.py`. Çalıştırma (depo kökünden): `python araclar\gpu_calistir.py asama-7\.venv-gpu\Scripts\python.exe -X utf8 asama-7\kod\0017_rope_kv_gpt.py > asama-7\kod\cikti\0017_cikti.txt`. Süre 227 s, tepe GPU belleği 1,90 GiB. Tohumlar 0, 1, 2. Proje beş parçaya bölünmüştür ve hepsi bu dosyadadır: `tokenizer.py` işi `veri_yukle` (Ders 0002'nin BPE'si, `0002_bpe_1024.json`), `model.py` işi `GPT17`, `train.py` işi `kos` (Ders 0008'in `egit` döngüsü), `generate.py` işi `uret` (Ders 0012'nin `isle` işleviyle), `eval.py` işi `kayip_bpb`, `konum_kaybi`. İçe aktarılanlar: Ders 0007 (RMSNorm, SwiGLU, `rope`), Ders 0008 (`egit`, `dogrulama_kaybi`, `yukle`), Ders 0012 (`isle`), Ders 0013 (doğrulama için `KVGPT`).

**Önemli sınırlar.** (1) Model 11 milyon parametre; koşu 30 s; sonuçlar bu ölçeğe aittir. (2) Veri TinyShakespeare, bölme Ders 0008 ile aynı; ayrı test kümesi yok, en iyi kontrol noktası doğrulama kümesinde seçilir. (3) Hız ölçümü fp32, tek GPU, küçük model; sayılar bu makineye aittir. (4) Mutlak konum modeli aynı adım ve token bütçesiyle eğitildi, ayrıca ayarlanmadı.

**Konum tablosu ve önbellek** (dosyadan birebir):

```
def rope_tablosu(T, dh, b=10000.0, yontem="temel", s=1.0):
    """cos ve sin tablosu (T, dh), yarı bölünmüş düzen. theta_i = b^(-2i/dh) (RoFormer (15)).
    PI (2306.15595 (4)): konum m -> m/s. NTK-aware (2309.00071 (19)): b' = b s^(dh/(dh-2))."""
    i2 = torch.arange(0, dh, 2, dtype=torch.float64)
    if yontem == "NTK":
        b = b * s ** (dh / (dh - 2))
    theta = b ** (-i2 / dh)
    m = torch.arange(T, dtype=torch.float64)
    if yontem == "PI":
        m = m / s
    aci = m[:, None] * theta[None, :]
    aci = torch.cat([aci, aci], dim=-1)
    return aci.cos().float(), aci.sin().float()
```

```
class KVOnbellek:
    """Katman başına ön ayrılmış K ve V tamponu (B, h, kapasite, dh). Anahtar RoPE ile DÖNDÜRÜLMÜŞ saklanır."""

    def __init__(self, M, B, h, dh, kapasite, aygit, dtype=torch.float32):
        sek = (B, h, kapasite, dh)
        self.K = [torch.zeros(sek, dtype=dtype, device=aygit) for _ in range(M)]
        self.V = [torch.zeros(sek, dtype=dtype, device=aygit) for _ in range(M)]
        self.uzunluk = 0

    def bayt(self):
        return sum(t.numel() * t.element_size() for t in self.K + self.V)

    def ekle(self, l, k, v):
        P, T = self.uzunluk, k.size(2)
        self.K[l][:, :, P:P + T] = k
        self.V[l][:, :, P:P + T] = v
        return self.K[l][:, :, :P + T], self.V[l][:, :, :P + T]
```

**Dikkat ve GPT** (dosyadan birebir):

```
class Dikkat(nn.Module):
    """Nedensel çok başlı öz-dikkat; sapma yok (4 d^2 parametre). Konum bilgisi RoPE ile Q ve K'ya girer."""

    def __init__(self, d, h):
        super().__init__()
        self.d, self.h, self.dh = d, h, d // h
        self.W_qkv = nn.Linear(d, 3 * d, bias=False)
        self.W_o = nn.Linear(d, d, bias=False)

    def forward(self, x, cs=None, onb=None, katman=0):
        B, T, d = x.shape
        q, k, v = self.W_qkv(x).split(d, dim=-1)
        q, k, v = (t.view(B, T, self.h, self.dh).transpose(1, 2) for t in (q, k, v))   # (B, h, T, dh)
        if cs is not None:
            q, k = d7.rope(q, *cs), d7.rope(k, *cs)
        if onb is None:
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            P = onb.uzunluk
            K, V = onb.ekle(katman, k, v)
            assert T == 1 or P == 0, "ön doldurma boş önbelleğe yapılır"
            if T == 1:
                o = F.scaled_dot_product_attention(q, K, V)                  # tek sorgu: maske gerekmez
            else:
                o = F.scaled_dot_product_attention(q, K, V, is_causal=True)
        return self.W_o(o.transpose(1, 2).reshape(B, T, d))
```

```
    def forward(self, idx, hedef=None, onb=None):
        B, T = idx.shape
        of = onb.uzunluk if onb is not None else 0            # yeni token'ların ilk konumu
        x = self.emb(idx)
        cs = None
        if self.poz == "mutlak":
            x = x + self.pos_emb(torch.arange(of, of + T, device=idx.device))
        else:
            cs = (self.cos[of:of + T], self.sin[of:of + T])
        x = self._d(x)
        for l, b in enumerate(self.bloklar):
            x = x + self._d(b.attn(b.norm1(x), cs, onb, l))
            x = x + self._d(b.ffn(b.norm2(x)))
        if onb is not None:
            onb.uzunluk += T
        logit = self.bas(self.son_norm(x))
        if hedef is None:
            return logit
        return logit, F.cross_entropy(logit.float().view(-1, logit.size(-1)), hedef.reshape(-1))
```

**Üretim ve değerlendirme** (dosyadan birebir):

```
def sec(logit, mod, T, top_p, gen):
    if mod == "greedy":
        return logit.argmax(-1, keepdim=True)
    p = g12.isle(logit, T=T, top_p=top_p).float()
    return torch.multinomial(p, 1, generator=gen)


@torch.no_grad()
def uret(model, ids, n, mod="greedy", T=1.0, top_p=None, gen=None, onbellekli=True, logit_kaydi=None):
    """ids (B, L) -> (B, L+n). onbellekli=True: ön doldurma bir ileri geçiş, sonra adım başına tek token."""
    model.eval()
    if onbellekli:
        onb = model.onbellek_kur(ids.size(0), ids.size(1) + n)
        logit = model(ids, onb=onb)[:, -1].float()
    for i in range(n):
        if not onbellekli:
            logit = model(ids)[:, -1].float()
        if logit_kaydi is not None:
            logit_kaydi.append(logit.clone())
        sonraki = sec(logit, mod, T, top_p, gen)
        ids = torch.cat([ids, sonraki], dim=1)
        if onbellekli and i < n - 1:
            logit = model(sonraki, onb=onb)[:, -1].float()
    return ids
```

```
def kos(poz, tohum, tok, egitim, dogr, sessiz=True):
    """Bir eğitim koşusu: aynı ayar, aynı token bütçesi. Döndürür: en iyi kontrol noktası yüklü model ve kayıtlar."""
    torch.manual_seed(tohum)
    model = GPT17(**CFG, poz=poz, dropout=DROPOUT).to(AYGIT)
    gen = torch.Generator().manual_seed(tohum)
    kayit, en_iyi, durum, gecen, jeton = g.egit(model, tok, egitim, dogr, AYAR, gen, sessiz)
    model.load_state_dict(durum)
    model.eval()
    with open(CIKTI / "0017_kayit.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(dict(poz=poz, tohum=tohum, en_iyi=en_iyi, gecen=round(gecen, 1), egri=kayit)) + "\n")
    return model, kayit, en_iyi, durum, gecen, jeton
```

```
def bpb(kayip, bt):
    """Bayt başına bit = (nat/token) / ln 2 / (bayt/token)."""
    return kayip / math.log(2) / bt


def kayip_bpb(model, tok, dogr, T):
    k = g.dogrulama_kaybi(model, dogr, T, B=16 if T > 256 else 64)
    return k, math.exp(k), bpb(k, bayt_tok(tok, dogr, T))
```

Çıktı (dosyadan birebir, `0017_cikti.txt`), 1-4. başlıklar: kurulum, yapılandırma, elle örnek, model doğrulamaları.

```
=== 1. Kurulum, tokenizer ve veri (Ders 0002, 0008) ===
Python 3.12.10, torch 2.15.0+cu132, CUDA 13.2, aygıt NVIDIA GeForce RTX 5070 Ti
BPE sözlüğü 1025 (Ders 0002, 0002_bpe_1024.json)
token sayısı: eğitim 411,158, doğrulama 49,420; en büyük id 1023
token başına bayt: eğitim 2.442, doğrulama 2.257
encode-decode gidiş dönüş (ilk 300 karakter): 1 = 1 GEÇTİ

=== 2. Yapılandırma tablosu ===
M (blok) = 6, h (baş) = 6, d = 384, d_h = 64, SwiGLU gizli h_ff = 1024, V = 1024, bağlam T = 256
parametre (RoPE)   : V d + M(4d^2 + 3 d h_ff + 2d) + d = 11,015,040
parametre (mutlak) : + T d = 256 x 384 = 98,304 -> 11,113,344
token bütçesi: 450 adım x 32 x 2 x 256 = 7,372,800 token/koşu
eğitim kümesi 411,158 token: 17.9 epoch; D/N = 0.67 (Chinchilla önerisi ~20)
eniyileyici AdamW, lr 0.001 -> 0.0001 kosinüs, warmup 30, wd 0.1, norm kırpma 1.0, dropout 0.2, bfloat16 autocast

=== 3. Elle örnek: RoPE ve KV önbellek (d_h = 4, 3 token) ===
theta_i = 10000^(-2i/4), i = 0, 1: 1.0000, 0.0100; çiftler (x_0, x_2) ve (x_1, x_3)
q (konum 2) = [1.0000, 2.0000, 0.5000, -1.0000]
k_0 = [0.5000, -1.0000, 2.0000, 1.0000]  v_0 = [1.0000, 0.0000, 0.0000, 0.0000]
k_1 = [1.0000, 1.0000, -0.5000, 0.5000]  v_1 = [0.0000, 1.0000, 0.0000, 0.0000]
k_2 = [2.0000, 0.0000, 1.0000, 1.0000]  v_2 = [0.0000, 0.0000, 1.0000, 1.0000]
-- önbelleksiz (3. adım: bütün anahtarlar yeniden döndürülür; 1 + 2 + 3 = 6 anahtar dönmesi)
R(2) q = [-0.8708, 2.0196, 0.7012, -0.9598]
R(0) k_0 = [0.5000, -1.0000, 2.0000, 1.0000]
R(1) k_1 = [0.9610, 0.9950, 0.5713, 0.5100]
R(2) k_2 = [-1.7416, -0.0200, 1.4024, 0.9998]
skor = q'.k'/sqrt(d_h) = [-1.0062, 0.5418, 0.7500]
softmax = [0.0870, 0.4092, 0.5038] (toplam 1.0000)
çıktı = sum a_m v_m = [0.0870, 0.4092, 0.5038, 0.5038]
-- önbellekli (anahtar yazıldığı adımda bir kez döndürülür, döndürülmüş saklanır; toplam 3 dönme)
adım 0: önbelleğe R(0) k_0 = [0.5000, -1.0000, 2.0000, 1.0000] yazıldı; önbellek uzunluğu 1
adım 1: önbelleğe R(1) k_1 = [0.9610, 0.9950, 0.5713, 0.5100] yazıldı; önbellek uzunluğu 2
adım 2: önbelleğe R(2) k_2 = [-1.7416, -0.0200, 1.4024, 0.9998] yazıldı; önbellek uzunluğu 3
skor (önbellekten) = [-1.0062, 0.5418, 0.7500]
önbellekli skor - önbelleksiz skor: 0.00e+00 (eşik 1e-12) GEÇTİ
-- göreli konum (RoFormer (13), (16)): q konumu 2 -> 7, k_0 konumu 0 -> 5, fark m - n = 2 aynı
skor(2, 0) = -2.012351; skor(7, 5) = -2.012351
kaydırılmış skor farkı: 4.44e-16 (eşik 1e-12) GEÇTİ
modeldeki rope() - elle R(2) q: 4.24e-08 (eşik 1e-06) GEÇTİ
dönme sayısı: önbelleksiz 6, önbellekli 3; n token için n(n+1)/2 ve n

=== 4. Model doğrulamaları ===
parametre sayısı, RoPE = formül: 11,015,040 = 11,015,040 GEÇTİ
parametre sayısı, mutlak = formül + T d: 11,113,344 = 11,113,344 GEÇTİ
bu model - Ders 0008 GPT'si (0008_gpt.pt ağırlıkları), en büyük logit farkı: 2.10e-05 (eşik 1e-03) GEÇTİ
bu model - Ders 0013 KVGPT (G = h, yani MHA), en büyük logit farkı: 1.91e-05 (eşik 1e-03) GEÇTİ
gelecek token değişince 0-39. konum logit farkı (RoPE): 0.00e+00 (eşik 1e-05) GEÇTİ
gelecek token değişince 0-39. konum logit farkı (mutlak): 0.00e+00 (eşik 1e-05) GEÇTİ
önbellekli adım logit'i - tam ileri geçiş (RoPE, 10 adım): 3.81e-06 (eşik 1e-04) GEÇTİ
önbellekli adım logit'i - tam ileri geçiş (mutlak, 10 adım): 6.85e-07 (eşik 1e-04) GEÇTİ
```

5-6. başlıklar: eğitim günlüğü (tohum 0 RoPE), koşu özeti, sonuç 1.

```
=== 5. Eğitim: RoPE ve öğrenilmiş mutlak konum, aynı bütçe, 3 tohum ===
--- koşu: poz=rope, tohum=0 (eğitim günlüğü)
adım     0 | lr 3.33e-05 | eğitim nan | doğrulama 6.9945 (ppl 1090.66) |    0.0 bin token/s
adım    25 | lr 8.67e-04 | eğitim 5.9601 | doğrulama 5.4104 (ppl  223.73) |  230.2 bin token/s
adım    50 | lr 9.95e-04 | eğitim 4.9563 | doğrulama 4.4712 (ppl   87.46) |  242.3 bin token/s
adım    75 | lr 9.75e-04 | eğitim 4.2218 | doğrulama 4.0014 (ppl   54.67) |  247.3 bin token/s
adım   100 | lr 9.40e-04 | eğitim 3.8260 | doğrulama 3.8356 (ppl   46.32) |  254.0 bin token/s
adım   125 | lr 8.91e-04 | eğitim 3.6103 | doğrulama 3.6869 (ppl   39.92) |  257.3 bin token/s
adım   150 | lr 8.31e-04 | eğitim 3.4350 | doğrulama 3.5756 (ppl   35.72) |  257.6 bin token/s
adım   175 | lr 7.60e-04 | eğitim 3.2649 | doğrulama 3.4925 (ppl   32.87) |  257.3 bin token/s
adım   200 | lr 6.83e-04 | eğitim 3.1374 | doğrulama 3.4172 (ppl   30.48) |  259.8 bin token/s
adım   225 | lr 6.00e-04 | eğitim 3.0123 | doğrulama 3.3908 (ppl   29.69) |  259.9 bin token/s
adım   250 | lr 5.16e-04 | eğitim 2.9345 | doğrulama 3.3603 (ppl   28.80) |  260.2 bin token/s
adım   275 | lr 4.34e-04 | eğitim 2.8652 | doğrulama 3.3301 (ppl   27.94) |  262.1 bin token/s
adım   300 | lr 3.55e-04 | eğitim 2.7997 | doğrulama 3.2925 (ppl   26.91) |  263.8 bin token/s
adım   325 | lr 2.83e-04 | eğitim 2.7417 | doğrulama 3.2780 (ppl   26.52) |  265.3 bin token/s
adım   350 | lr 2.20e-04 | eğitim 2.7037 | doğrulama 3.2798 (ppl   26.57) |  265.9 bin token/s
adım   375 | lr 1.69e-04 | eğitim 2.6621 | doğrulama 3.2818 (ppl   26.62) |  266.1 bin token/s
adım   400 | lr 1.31e-04 | eğitim 2.6208 | doğrulama 3.2824 (ppl   26.64) |  267.0 bin token/s
adım   425 | lr 1.08e-04 | eğitim 2.6038 | doğrulama 3.2784 (ppl   26.53) |  267.0 bin token/s
adım   450 | lr 1.00e-04 | eğitim 2.5873 | doğrulama 3.2777 (ppl   26.52) |  268.2 bin token/s
koşu poz=rope, tohum=0: en iyi doğrulama 3.2777 (adım 450), son adım eğitim 2.5873, 268 bin token/s, toplam 30 s
koşu poz=mutlak, tohum=0: en iyi doğrulama 3.5911 (adım 450), son adım eğitim 3.2203, 311 bin token/s, toplam 25 s
koşu poz=rope, tohum=1: en iyi doğrulama 3.2598 (adım 400), son adım eğitim 2.6010, 268 bin token/s, toplam 29 s
koşu poz=mutlak, tohum=1: en iyi doğrulama 3.6645 (adım 450), son adım eğitim 3.3625, 309 bin token/s, toplam 25 s
koşu poz=rope, tohum=2: en iyi doğrulama 3.2767 (adım 400), son adım eğitim 2.5902, 261 bin token/s, toplam 30 s
koşu poz=mutlak, tohum=2: en iyi doğrulama 3.5932 (adım 450), son adım eğitim 3.2402, 305 bin token/s, toplam 26 s

=== 6. Sonuç 1: doğrulama kaybı, perplexity ve bayt başına bit (T = 256) ===
hedef token'ların ortalama baytı: 2.2570 bayt/token; doğrulama 193 pencere x 256
rope   tohum 0: kayıp 3.2777 nat/token, ppl 26.52, bit/bayt 2.0951
rope   tohum 1: kayıp 3.2598 nat/token, ppl 26.04, bit/bayt 2.0837
rope   tohum 2: kayıp 3.2767 nat/token, ppl 26.49, bit/bayt 2.0945
rope   ortalama ± std: kayıp 3.2714 ± 0.0101, ppl 26.35 ± 0.26, bit/bayt 2.0911 ± 0.0064
mutlak tohum 0: kayıp 3.5911 nat/token, ppl 36.27, bit/bayt 2.2955
mutlak tohum 1: kayıp 3.6645 nat/token, ppl 39.04, bit/bayt 2.3424
mutlak tohum 2: kayıp 3.5932 nat/token, ppl 36.35, bit/bayt 2.2968
mutlak ortalama ± std: kayıp 3.6163 ± 0.0418, ppl 37.22 ± 1.57, bit/bayt 2.3116 ± 0.0267
elle: L = 3.2777 nat -> 4.7287 bit/token -> / 2.2570 bayt/token = 2.0951 bit/bayt; exp(L) = 26.52
karşılaştırma: tekdüze tahmin kaybı ln 1024 = 6.9315 (ppl 1024), bit/bayt 4.4307; Ders 0008 (dropout 0,2) doğrulama kaybı 3.2828
```

7-8. başlıklar: üretim örnekleri, önbellek eşitliği ve hız.

```
=== 7. Sonuç 2: aynı tohumla greedy, sıcaklık ve top-p (KV önbellekli, RoPE, tohum 0) ===
istem 'ROMEO:' = [813, 58]; her örnek 100 yeni token; örnekleme tohumu 1234
--- greedy
ROMEO: | O, I am a matter, and nothing but a man. |  | ROMEO: | O, I'll be a matter, and I'll be a wind, | And I will be a torch of a fool. |  | ROMEO: | I'll be a torch of a fellow, and I'll be a | good merry, and I will be a bawd. |  | ROMEO: | I'll be
--- sıcaklık 0,8
ROMEO: | That is the half of the gentleman to the Tower. |  | ROMEO: | Good night, to-day, knock-block, then we are | shalt; 'tis well born.' |  | Nurse: | Canst thou swear me? |  | Nurse: | Why, madam, a sad matter. |  | BENVOLIO: | Good den? |  | M
--- top-p 0,9 (sıcaklık 1,0)
ROMEO: | That is the half of the gentleman to the Tower. |  | ROMEO: | Good night, to put upon him at the way. |  | ROMEO: | He that haven, but that hath fall back in fear. |  | ROMEO: | Can in thy sword, mercy? come, down within. |  | ROMEO: | God keep it in a while! let's name again. |  | ROMEO
aynı tohum, aynı çıktı (sıcaklık 0,8, ikinci çalıştırma): 1 = 1 GEÇTİ
benzersiz token sayısı (100 üzerinden): greedy 39, sıcaklık 0,8 64, top-p 0,9 (sıcaklık 1,0) 63

=== 8. Sonuç 3: KV önbellekli ve önbelleksiz üretim (greedy, fp32, tohum 0 modeli) ===
istem uzunluğu P = 2, yeni token n = 240, toplam 242 <= T = 256
çıktı eşitliği: eşleşen token sayısı (önbelleksiz = önbellekli): 242 = 242 GEÇTİ
adım logit'lerinin en büyük farkı: 3.81e-06 (eşik 1e-04) GEÇTİ
işlenen token sayısı: önbelleksiz sum_(t=2)^(241) t = 29,160; önbellekli P + (n - 1) = 241; oran 121.0
B =  1: önbelleksiz 1.795 s (     134 token/s); önbellekli 1.288 s (     186 token/s); hızlanma 1.4x
B = 16: önbelleksiz 1.444 s (    2659 token/s); önbellekli 1.481 s (    2592 token/s); hızlanma 1.0x
önbellek baytı (B = 1, T = 256, fp32) = 2 M h d_h T 4: 4,718,592 = 4,718,592 GEÇTİ
= 4.50 MiB; token başına 18432 bayt; bf16 olsaydı 2.25 MiB
```

9-11. başlıklar: RoPE ve mutlak konum, uzatma, yeniden üretilebilirlik kaydı.

```
=== 9. Sonuç 4: RoPE ve öğrenilmiş mutlak konum (aynı bütçe) ===
tohum 0: RoPE 3.2777, mutlak 3.5911, fark (mutlak - RoPE) +0.3134 nat/token (ppl oranı 1.368)
tohum 1: RoPE 3.2598, mutlak 3.6645, fark (mutlak - RoPE) +0.4048 nat/token (ppl oranı 1.499)
tohum 2: RoPE 3.2767, mutlak 3.5932, fark (mutlak - RoPE) +0.3165 nat/token (ppl oranı 1.372)
fark ortalama ± std: +0.3449 ± 0.0519; RoPE 3/3 tohumda önde
mutlak konumun fazla parametresi: 98,304 (toplamın %0.89)

=== 10. Sonuç 5: eğitim uzunluğunun 2 katında (T = 512) perplexity ===
d_h = 64: theta_0 = 1.0000, theta_12 = 0.03162, theta_13 = 0.02371, theta_31 = 0.000133
T = 256 içinde tam tur atan çift sayısı (256 theta_i >= 2 pi): 13 / 32; geri kalan 19 çiftin açısı eğitimde hiç 2 pi'ye varmadı
NTK-aware s = 2: b' = 10000 x 2^(64/62) = 20452.23; theta'_i / theta_i = s^(-2i/(d_h-2)):
   i =  0: 1.0000 (formül 1.0000); PI çarpanı 0,5
   i =  1: 0.9779 (formül 0.9779); PI çarpanı 0,5
   i = 16: 0.6992 (formül 0.6992); PI çarpanı 0,5
   i = 31: 0.5000 (formül 0.5000); PI çarpanı 0,5
doğrulama pencere sayısı: T = 256 için 193, T = 512 için 96
mutlak konum, bağlam 2 katı (küçük CPU kopyası, tablo 16 satır, girdi 32): IndexError: index out of range in self
ölçeksiz RoPE      T = 256: kayıp 3.2714 ± 0.0101, ppl    26.35, bit/bayt 2.0911   (tohumlar: 26.5, 26.0, 26.5)
ölçeksiz RoPE      T = 512: kayıp 3.3547 ± 0.0241, ppl    28.64, bit/bayt 2.1445   (tohumlar: 28.5, 28.1, 29.4)
PI (s = 2)         T = 256: kayıp 3.9641 ± 0.0432, ppl    52.67, bit/bayt 2.5339   (tohumlar: 54.1, 50.1, 53.9)
PI (s = 2)         T = 512: kayıp 3.9652 ± 0.0442, ppl    52.73, bit/bayt 2.5348   (tohumlar: 54.1, 50.1, 54.1)
NTK-aware (s = 2)  T = 256: kayıp 3.2966 ± 0.0125, ppl    27.02, bit/bayt 2.1072   (tohumlar: 27.1, 26.7, 27.3)
NTK-aware (s = 2)  T = 512: kayıp 3.2966 ± 0.0179, ppl    27.02, bit/bayt 2.1074   (tohumlar: 27.1, 26.5, 27.5)
ölçeksiz RoPE     : T = 512 kaybı - ölçeksiz T = 256 kaybı = +0.0833 nat/token (ppl oranı 1.087)
PI (s = 2)        : T = 512 kaybı - ölçeksiz T = 256 kaybı = +0.6938 nat/token (ppl oranı 2.001)
NTK-aware (s = 2) : T = 512 kaybı - ölçeksiz T = 256 kaybı = +0.0252 nat/token (ppl oranı 1.026)
-- konuma göre kayıp, T = 512, tohum 0 (64'lük konum dilimleri)
ölçeksiz RoPE     :  3.262  3.228  3.312  3.351  3.331  3.426  3.414  3.467   | ilk yarı 3.2881, ikinci yarı 3.4098
PI (s = 2)        :  3.943  3.934  4.011  4.064  4.012  4.036  3.962  3.962   | ilk yarı 3.9879, ikinci yarı 3.9930
NTK-aware (s = 2) :  3.281  3.249  3.334  3.365  3.333  3.313  3.260  3.267   | ilk yarı 3.3073, ikinci yarı 3.2931

=== 11. Yeniden üretilebilirlik kaydı (Aşama 3, Ders 0030) ===
ortam: {"python": "3.12.10", "torch": "2.15.0+cu132", "cuda": "13.2", "cudnn": 92600, "gpu": "NVIDIA GeForce RTX 5070 Ti", "os": "Windows-11-10.0.26300-SP0", "numpy": "2.5.4", "transformers": "5.23.0"}
yapılandırma: {"model": {"V": 1024, "d": 384, "h": 6, "M": 6}, "T": 256, "dropout": 0.2, "ayar": {"adim": 450, "B": 32, "birikim": 2, "lr": 0.001, "lr_min": 0.0001, "wd": 0.1, "warm": 30, "klip": 1.0, "degerlendir": 25}, "tohumlar": [0, 1, 2]}
veri karması (sha256 ilk 16): eğitim 6e829c96c374e8db, doğrulama f5f42104ae5f5655, tokenizer 425bb0fb7b1f88c2
git: bu klasör git deposu değil; commit karması kaydedilemedi (kayıtta 'yok')
deterministik algoritma bayrağı: False; cudnn.deterministic: False
tohum 0 ikinci koşu (28 s): en iyi doğrulama 3.2777 (ilk koşu 3.2777); fark 0.00e+00
kontrol noktaları bit düzeyinde aynı mı: evet; ağırlıkların en büyük farkı 0.00e+00
günlük: kod/cikti/0017_kayit.jsonl (koşu başına bir satır: poz, tohum, en iyi, süre, eğri)

toplam süre 227 s; tepe GPU belleği: 1.90 GiB
```

### Bulgular: bu ölçümler neyi gösterir

**Sonuç tablosu** (3 tohum, ortalama ± standart sapma; doğrulama kümesi, *T* = 256 için 193 pencere):

![Tablo](gorsel/k6-tab-01.png)

PI ve NTK satırlarının *T* = 256 sütunları, ölçek uygulanmış RoPE tablosuyla eğitim uzunluğunda ölçülmüştür (kodun 10. başlığı).

![Türetme kartı: ](gorsel/k6-tur-11.png)

*Türetme kartı:  (adımlar numaralı).*

![T = 512 pencerede 64'lük konum dilimlerine göre kayıp: ölçeksiz RoPE, PI ve NTK-aware](gorsel/k6-sek-02.png)

*Şekil 2. Eğitim uzunluğunun 2 katında (*T* = 512) konuma göre doğrulama kaybı, tohum 0, 64'lük dilimlerin ortalaması (kodun 10. başlığı). Kesik çizgi eğitim uzunluğu 256. Mavi: ölçeksiz RoPE (ikinci yarıda artar); turuncu: PI (baştan yüksek, düz); yeşil: NTK-aware (düşük kalır).*

![Sol: RoPE ve mutlak konum için doğrulama kaybı eğrileri, üç tohum. Sağ: konuma göre kayıp, T = 512](gorsel/k6-sek-03.png)

*Şekil 3. Koddan üretilen grafik. Sol: doğrulama kaybı eğrileri, mavi RoPE, turuncu mutlak konum, üçer tohum. Sağ: Şekil 2'nin 32'lik dilimli hâli.*

**Emin olunmayanlar.** (a) Mutlak konum farkının bütçe kaynaklı olduğu çıkarımı eğitim kayıplarından geliyor; uzun eğitimle sınanmadı. (b) KV önbellek hızının küçük çıkmasının nedeni (çekirdek başlatma yükü) ölçülmedi. (c) Ölçeksiz RoPE'un 2 katta yalnız ×1,087 bozulması bu küçük, kısa bağlamlı modele ve bu veriye özgü olabilir; nedeni araştırılmadı. (d) Tek GPU, tek veri kümesi; seçim yanlılığı doğrulama kümesinde kaldı.

#### Medium yazısı taslağı

**Başlık:** "11 milyon parametreli bir GPT'yi sıfırdan kurdum: RoPE, KV önbellek ve ölçtüğüm her şey". **Alt başlık:** "Beş ölçüm, üç tohum, bir yenilgi: önbellek 121 kat az iş yaptı ama 1,4 kat hızlandı."

1. **Giriş (150 kelime).** Amaç: parçaları birleştirmek ve her iddiayı sayıya bağlamak. Model tablosu: *M* = 6, *h* = 6, *d* = 384, *T* = 256, 11,0 milyon parametre, 7,4 milyon token.
2. **RoPE'u tek paragrafta türet.** Dönme matrisi, *R*ₘᵀ*R*ₙ = *R*ₙ₋ₘ, *d*ₕ = 4 örneği (Örnek 1).
3. **Sonuç 1.** Perplexity 26,35, bayt başına 2,09 bit; neden bayt başına bit (sözlükten bağımsız).
4. **KV önbellek.** "Çıktı bire bir aynı, işlem sayısı 121 kat az, süre 1,4 kat kısa": neden fark var (tahmin, ölçülmedi).
5. **RoPE ve mutlak konum.** Üç tohumlu tablo; "bu bütçede" kaydı.
6. **Bağlamı 2 katına çıkarmak.** Şekil 2; PI'nin ince ayarsız bedeli; NTK'nin bedeli.
7. **Yeniden üretilebilirlik kutusu.** Ortam, tohum, karma, günlük.
8. **Sınırlar.** Yukarıdaki "Emin olunmayanlar" kutusu.

Şekiller: Şekil 1 (önbellek akışı), Şekil 2 (konuma göre kayıp), Şekil 3 sol (kayıp eğrileri).

### Sık yapılan hatalar

**Hata 1: önbellekli adımda konumu 0'dan başlatmak.** Belirti: ilk birkaç token doğru, sonra önbellekli çıktı önbelleksizden ayrılır; hata mesajı yok. Neden: yeni token'ın konumu *P* (önbellek uzunluğu) olmalı; 0 kullanılırsa sorgu ve anahtar yanlış açıyla döner. Kodda konum `of = onb.uzunluk`'tan gelir. Sınama: önbellekli adım logit'i ile tam ileri geçiş logit'i karşılaştırılır (fark 3,81·10⁻⁶, eşik 10⁻⁴). Bu hata derste yapılmadı; testin yakalayacağı varsayımdır.

**Hata 2: önbelleğe döndürülmemiş anahtar yazıp sonra döndürmek.** Belirti: skorlar çift dönmüş anahtarla hesaplanır; çıktı sessizce bozulur. Neden: RoPE'ta önbellekte döndürülmüş anahtar saklanır; her adımda yeniden döndürmek açıyı 2× yapar. Çözüm: anahtarı yazıldığı adımda bir kez döndür (Örnek 2) ve aynı test.

**Hata 3: mutlak konum modelini eğitim uzunluğunun ötesinde çalıştırmak.** Belirti: `IndexError: index out of range in self` (ölçüldü, kodun 10. başlığı). GPU'da aynı hata asenkron çekirdek hatası olarak görünür ve CUDA bağlamını bozar; bu yüzden gösterim CPU'daki küçük kopyada yapıldı. Çözüm: bağlam sınırını girdi uzunluğunda denetle; ya da göreli konum (RoPE) kullan.

**Hata 4: PI'yi ince ayarsız "bedava uzatma" saymak.** Belirti: uzun bağlamda perplexity kötü. Ölçüm: *T* = 256 uzunluğunda bile 26,35 → 52,67 (×2,0); *T* = 512'de 52,73. Neden: konumlar 1/*s* ile sıkışınca modelin görmediği ince açı farkları ortaya çıkar. Çözüm: PI'yi kısa ince ayarla kullan (PI makalesi), ince ayar yoksa NTK-aware dene (×1,026).

**Hata 5: tek tohumla karşılaştırma.** Belirti: "A, B'den iyi" sonucu tohuma göre değişir. Ölçüm: mutlak konum farkı tohumlara göre +0,31 ile +0,40 nat; RoPE perplexity 26,04 ile 26,52. Fark büyük olduğundan burada 3 tohum yetti; küçük farklarda (NTK ile ölçeksiz arası 0,03 nat gibi) tohum standart sapması (0,01-0,02) farkın büyüklüğündedir. Çözüm: en az 3 tohum, ortalama ± std.

**Hata 6: hız oranını işlem sayısı oranından beklemek.** Belirti: "121 kat az işlem, o hâlde 121 kat hızlı". Ölçüm: 1,4× (*B* = 1) ve 1,0× (*B* = 16). Neden (olası): küçük modelde adım süresi çekirdek başlatma ile sınırlı. Çözüm: hızı her zaman o modelde, o batch'te ölç; FLOP oranıyla tahmin etme.

**Hata 7: en iyi kontrol noktasını doğrulama kümesinde seçip aynı kümeyi raporlamak.** Belirti: rapordaki sayı yeni veride görülenden iyimser. Çözüm: seçim için doğrulama, rapor için ayrı test kümesi; yoksa yanlılığı tabloda yaz (bu derste yazıldı).

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** RoPE'lu bir modelde sorgu konum 9'da, anahtar konum 4'tedir. İkisi birden 100 konum kaydırılırsa (109 ve 104) dikkat skoru ne olur?

a) Büyür, çünkü açılar büyür

b) Küçülür, çünkü yüksek konumda dönme etkisi azalır

c) Değişmez, çünkü yalnız fark *m* − *n* = 5 etkilidir

d) Tanımsız olur, çünkü 100 eğitim uzunluğunu aşar

**Soru 2.** İstem *P* = 4 token, üretim *n* = 10 token. KV önbelleksiz üretimde işlenen toplam token sayısının önbellekliye oranı yaklaşık kaçtır?

a) 6,5

b) 8,5

c) 10

d) 3,25

**Soru 3.** *M* = 12 katman, *h* = 8 KV başı (MHA), *d*ₕ = 64, bf16, *T* = 1024, batch 1. KV önbellek kaç MiB tutar?

a) 12 MiB

b) 24 MiB

c) 48 MiB

d) 96 MiB

**Soru 4.** Bir model *L* = 3,0 nat/token kayıp veriyor; hedef token'ların ortalaması 2,5 bayt. Bayt başına bit kaçtır?

a) 1,20

b) 0,83

c) 4,33

d) 1,73

**Soru 5.** NTK-aware, *s* = 4, *d*ₕ = 64. En düşük frekanslı çiftin (*i* = 31) frekansı ölçeksize göre kaç katıdır? En yüksek frekanslı çiftin (*i* = 0) frekansı?

a) 1/2 ve 1/2

b) 1/4 ve 1

c) 1/16 ve 1

d) 1 ve 1/4

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

### Kendin yap

1. **Eğitim belleği.** Bu projenin modelinde (*M* = 6, *h* = 6, *d*ₕ = 64) batch 32, *T* = 256, bf16 KV önbellek kaç bayt tutar? Kaç MiB?

**Cevap:**

*κ* = 2·6·6·64·2 = 9216 bayt/token. 9216·256·32 = 75 497 472 bayt = 72 MiB. Aynı batch fp32 olursa 144 MiB.

```
kappa = 2 * 6 * 6 * 64 * 2
toplam = kappa * 256 * 32
print(kappa, toplam, toplam / 2**20)
```

1. **NTK tabanı.** *d*ₕ = 64, eğitim *T* = 256, hedef *T*′ = 2048 (*s* = 8). *b*′ kaçtır? *i* = 16 ve *i* = 31 çarpanları?

**Cevap:**

`b′ = 10000·8^(64/62) = 85 550,4`. *i* = 16: `8^(−32/62) = 0,3419`. *i* = 31: 8⁻¹ = 0,125. *i* = 1: `8^(−2/62) = 0,9351`. Ölçeksiz kaydırma bu kadar büyük bir oranda (8×) ince ayarsız kullanılırsa bozulma bu derstekinden (2×) çok büyük olur; bu denenmedi.

```
s, dh = 8, 64
print(10000 * s ** (dh / (dh - 2)))
print(s ** (-32 / 62), s ** (-2 / 62), 1 / s)
```

1. **Tokenizer'dan bağımsız karşılaştırma.** A modeli 3,10 nat/token ve 2,0 bayt/token (küçük sözlük); B modeli 2,80 nat/token ve 2,5 bayt/token (büyük sözlük). Hangisi daha iyi? Neden token başına perplexity yanıltır?

**Cevap:**

A: 3,10/ln 2/2,0 = 2,236 bit/bayt. B: 2,80/ln 2/2,5 = 1,616 bit/bayt. B daha iyi. Perplexity A için `e^(3,10) = 22,2`, B için `e^(2,80) = 16,4`: B yine iyi görünür ama fark bayt başına bitteki farktan farklı büyüklüktedir, çünkü B her token'da daha çok bayt tahmin eder. Sözlük büyüdükçe token başına kayıp artar; ölçüt bayt başına bite çevrilmeden karşılaştırılamaz.

```
import math
for L, c in ((3.10, 2.0), (2.80, 2.5)):
    print(L / math.log(2) / c, math.exp(L))
```

## Cevaplar

### Konu 1: Kod çözme ve örnekleme stratejileri

#### Önce hatırla

**Soru 1.** Perplexity `= exp(−(1/N) Σ ln p) = e^(3,0) = 20,09`. Token başına ortalama log olasılık −3,0 nattır. Bu derste "bir dizinin hedef model altındaki puanı" aynı büyüklüktür.

**Soru 2.** Eğitimde hedef token'lar bilinir (öğretmen zorlaması, teacher forcing); nedensel maske her konumun yalnız öncesini görmesini sağlar. Üretimde *x*ₜ₊₁ henüz yoktur; onu seçmeden *x*ₜ₊₂ için bağlam kurulamaz. Bu seri bağımlılık bu dersin hız sorunudur.

**Soru 3.** `e^(z_i+c)/Σ_j e^(z_j+c) = e^c e^(z_i)/e^c Σ_j e^(z_j) = e^(z_i)/Σ_j e^(z_j)`. Ortak çarpan sadeleşir. Bölüm 3'te *z*ₘₐₓ'ı çıkararak limitleri bu özellikle alacağız.

#### Kendini sına

**Soru 1: b)** Doğru: birikimli kütle (0,50; 0,80; 0,90; …). *c*₂ = 0,80 < 0,85 olduğundan üçüncü token da girer; *c*₃ = 0,90 ≥ 0,85 durur (Bölüm 4: j. token kümededir iff *c*ⱼ₋₁ < *p*). Yeni olasılık 0,50/0,90 = 0,556. İlk şık, *c*₂'de "neredeyse" durmaktır: 0,80 eşiğe ulaşmadı. Üçüncü şık, eşiği aşan tokenı fazladan eklemektir. Dördüncü şık, kesmeden sonra yeniden ölçeklemeyi unutur; *p*′ toplamı 1 olmalı.

**Soru 2: a)** Doğru: *z*/*T*ₛ = (1, 0), *p* = *e*/(*e* + 1) = 0,731. Dağılım düzleşti; entropi Varₚ(*z*)/*T*ₛ³ ≥ 0 türeviyle artar (Bölüm 3, adım 6). 0,982, *T*ₛ = 0,5 değeridir (*z*/*T*ₛ = (4, 0)). Sıcaklık logit'i böler; dağılımın kendisini değiştirir, yalnız örneklemeyi değil: açgözlü seçim değişmez, ama örnekleme dağılımı değişir.

**Soru 3: c)** Doğru: Denklem (1): Σₖ₌₀³ 0,6ᵏ = 1 + 0,6 + 0,36 + 0,216 = 2,176. 2,8, *P*(*n* ≥ *k*)'yi *α* sanıp doğrusal toplamdır; oysa kabuller zincir halinde çarpılır (*α*ᵏ). 1,8 ise "+1" bonus token'ı (ya da düzeltme token'ı) atlar. 2,5, *γ* → ∞ limitidir; *γ* = 3 bu sınırı aşamaz. (*c* = 0,1 ile hızlanma 2,176/1,3 = 1,674.)

**Soru 4: d)** Doğru: min(*p*, *q*) = (0,2; 0,3; 0,2), *β* = 0,7. (*p* − *q*)₊ = (0,3; 0; 0), toplamı 1 − *β* = 0,3; normalleştirince (1; 0; 0). *p*'den çekmek çıktıyı bozar: kabul edilen kütle zaten min(*p*, *q*) kadar *p*'yi doldurmuştur, ret kısmı yalnız eksik kalan kütleyi tamamlamalıdır (Bölüm 8.2). *q*'dan çekmek aynı yanlışın başka biçimidir. Normalleştirmemek, 1'den küçük toplamlı bir dağılımla çekmek demektir.

**Soru 5: b)** Doğru: *p*′(*a*) = 0,3/0,6 = 0,5 (Bölüm 6, adım 3). 1 − *Z* = 0,4 kütle biçime aykırıydı; model bu adımda biçimi pek sevmiyor. 0,3, maskesiz olasılıktır. 0,18 bölme yerine çarpmadır. 0,7, kütleyi toplamak değil, *oranlamak* gerektiğini atlar. Küçük *Z* uyarı işaretidir: model başka bir şey yazmak istiyor, maske onu zorluyor.

### Konu 2: KV önbellek, MQA ve GQA

#### Önce hatırla

**Soru 1.** Her matris *d*×*d* olduğundan toplam 4*d*². *h* değiştirmez: her başlığın *d*ₖ = *d*/*h* boyutlu dilimi aynı *d*×*d* matrisin içindedir. Bu derste `W_K` ve `W_V`'nin boyutunu *h* yerine *G* başlığa göre küçülteceğiz; `W_Q` ve `W_O` aynı kalacak.

**Soru 2.** Yalnız göreli uzaklık *n* − *m* üzerinden (RoFormer, denklem (16)): `q_m^T k_n = x_m^T W_q R_(Θ,n−m) W_k x_n`. Bu derste anahtarı kendi mutlak konumuyla döndürüp saklayacağız; çarpımda *R*ₘᵀ*R*ₙ = *R*ₙ₋ₘ kendiliğinden çıkar.

**Soru 3.** Yaklaşık 4 katına (3,97; 4,04; 4,12; 4,26; Ders 0008 çıktısı). Her adım bütün öneki yeniden işler: *t*. adımda *t* token ⇒ toplam `Σ_(t≤n) t ∝ n^2`. Dikkatin *t*² terimi yavaş yavaş *n*³ payını büyütür; oran 4'ten yukarı sapar. Bu derste bunu *n*'ye doğrusal hâle indireceğiz.

#### Kendini sına

**Soru 1: b)** Doğru: 2·32·8·128·4096·2 = 536 870 912 bayt = 0,5 GiB. 2 GiB, *h*ₖᵥ = *h* = 32 (MHA) değeridir. 64 MiB *h*ₖᵥ = 1 (MQA). 1 GiB, fp16 yerine 4 bayt ya da *h*ₖᵥ = 16 varsaymaktır. GQA'da *h*ₖᵥ grup sayısıdır, sorgu başlığı sayısı değil.

**Soru 2: c)** Doğru: tam geçiş *t* token'ın her birine `F_kod` ile aynı biçimde 2*N* + 2*dV* + 4*Mdt* FLOP harcar, yani `t·F_kod (t)` (Bölüm 2, adım 6). Ölçüm: 6\,241\,124\,352 / 24\,379\,392 = 256,0. Yalnız dikkat terimi azalsa oran 256 olmazdı; ama doğrusal katmanlar da *t* kat azalır. *t*² yalnız dikkat teriminin büyümesidir, toplam oranın değil.

**Soru 3: a)** Doğru: *I* ≈ *N* = *B* = 8 FLOP/bayt, *I*\* = 123'ün çok altında; ağırlık okuması süreyi belirler (Bölüm 3, adım 2 ve 4). Hesap gücü sınırı *I* > *I*\* ister; *B* = 123 civarına ya da ön doldurmaya (*N* = *BP*) gelmek gerekir. Ön doldurma tek dizinin istemidir, *B* dizinin sonraki token'ı değil.

**Soru 4: d)** Doğru: konumlar 0..99 doluysa yeni token 100'dür; ofset önbellek uzunluğu *P*. Konum 0, yeni token'ı geçmişin başına koyar (Hata 1, logit farkı 7,669). 101 bir token atlar; göreli uzaklıklar 1 kayar. 99, son önbellek token'ının konumudur.

**Soru 5: b)** Doğru: (1/2)((2, 4) + (6, 0)) = (4, 2). `min_W Σ ‖W − W_i‖^2` çözümü ortalamadır (Bölüm 7, adım 2). Toplam (8, 4) anahtar büyüklüğünü iki katına çıkarır; softmax girdisi ölçeklenir. İlk başlık yöntemi makalede ikinci sıradadır. (3, 1) hiçbir kuralın sonucu değildir.

### Konu 3: FlashAttention: çevrimiçi softmax ve döşeme

#### Önce hatırla

**Soru 1.** *T*×*T* = 16 777 216 eleman × 2 bayt = 32 MiB. Softmax sonrası *P* için bir 32 MiB daha. 8 başlık ve 32 katman olsa, geri geçiş için saklanan *P* tek başına 8·32·32 MiB = 8 GiB eder. Bu derste bu matrisi hiç saklamayacağız.

**Soru 2.** Aritmetik yoğunluk *I* = FLOP / bellekten taşınan bayt. GPU'nun köşe noktası *I*\* = tepe FLOP/s ÷ bant genişliği (Ders 0013'te yaklaşık 123 FLOP/bayt). \(I

**Soru 3.** ∂*y*/∂*x* = diag(*y*) − *yy*ᵀ. Böylece `g_x = y∘g_y − (y^T g_y) y`: *T*×*T* Jacobian kurmak gerekmez; bir iç çarpım yeter. Bu derste aynı iç çarpım `D_i = P_(i:)^T dP_(i:) = dO_i·O_i` olarak geri geçişi *P*'siz kılacak.

#### Kendini sına

**Soru 1: b)** Doğru: eski toplam *e*ˢ⁻² tabanındaydı; yeni taban *e*ˢ⁻³. Geçiş *e*²⁻³. *e*³⁻² > 1 ölçekler büyütür ve taşmaya yol açabilir; yönü ters. 1/ℓʸᵉⁿⁱ son bölmedir, ölçekleme değil. *e*⁻³, blok 2'deki ikinci skorun *P̃* değeridir.

**Soru 2: c)** Doğru: `B_c = ⌈51 200/(4·64)⌉ = 200`; `T_c = ⌈1024/200⌉ = 6`. 16, *T*ᵣ = 1024/64'tür (sorgu blokları). 21, *T* = 4096 için `T_c`'dir. 200, `B_c`'nin kendisidir.

**Soru 3: a)** Doğru: algoritma tam dikkattir ve FLOP'u *O*(*T*²*d*) kalır (FlashAttention Teorem 1); geri geçişte yeniden hesapla 66,6'dan 75,2 GFLOP'a bile çıkar. Süre *T*² HBM trafiğine bağlıydı; o 40,3'ten 4,4 GB'a indi. Yaklaşık hesap ve nicemleme yoktur; sonuç 10⁻¹⁶ farkla aynıdır.

**Soru 4: d)** Doğru: `P_ij = e^(A_ij−lse_i)` ve *D*ᵢ = *dO*ᵢ·*O*ᵢ için *O* gerekir. *S*, *P* saklamak *T*² bellek demektir (standart yol). *Q*, *K*, *V* girdidir ve zaten vardır, ama *D*ᵢ için *O* şart. Yalnız *m* yetmez, ℓ de gerekir; lse ikisini tek sayıda toplar.

**Soru 5: c)** Doğru: köşegen dahil alt üçgen 8·9/2 = 36 (kod: *T* = 256, blok 32: 36 hesaplanan, 28 atlanan). 64 maskesiz toplamdır. 28 atlanan blok sayısıdır, hesaplanan değil. 32 tam yarıdır; köşegen bloklar da hesaplandığı için yarıdan fazla.

### Konu 4: LLM nicemleme: GPTQ, AWQ, GGUF

#### Önce hatırla

**Soru 1.** 7·10⁹·2 bayt = 14 GB. Her token için ağırlıkların tamamı bellekten okunur: 646/14 = 46,1 token/s. Süreyi bayt sayısı belirler, FLOP değil (Ders 0013'te köşe noktası yaklaşık 123 FLOP/bayt; decode'da aritmetik yoğunluk yaklaşık 1). Ağırlığı 4 bite indirmek bayt sayısını 4'te 1'ine indirir. Bu dersin tüm gerekçesi budur.

**Soru 2.** `ppl=e^ℒ=e^(3,2828)=26,65`. Kayıp Δ kadar artarsa perplexity `e^Δ` kat artar: Δ = 0,01 için `e^(0,01) = 1,0101`, yani yaklaşık %1. Nicemleme kaybını kayıp farkı olarak yazmak bu yüzden doğaldır: fark, perplexity oranının logaritmasıdır.

**Soru 3.** ‖*eX*‖₂² = *eXX*ᵀ*e*ᵀ. Hata, *XX*ᵀ ile ağırlıklı bir ikinci dereceden formdur: veride büyük değişen yönlerdeki hata pahalıdır, hiç değişmeyen yöndeki hata bedavadır. GPTQ bu formu *H* = 2*XX*ᵀ diye adlandırır ve ‖*eX*‖² = (1/2) *eHe*ᵀ olur. Bu derste her şey bu formdan çıkar.

#### Kendini sına

**Soru 1: b)** Doğru: 128 (4-bit *q*) +12 (16 sayı × 6 bit) +2 + 2 (fp16 *d*, *d*ₘᵢₙ) = 144; 144·8/256 = 4,5. 128 yalnız *q*'dur, ölçekleri unutur. 140 bir ölçek çiftini eksik sayar. 210 bayt Q6\_K'dır.

**Soru 2: c)** Doğru: denk. (1). Ağırlık hatasını küçülten yöntem RTN'dir (her ağırlığı ayrı yuvarlar). GPTQ geri yayılım kullanmaz, katman katman çalışır. Ağırlık hatası ile çıkış hatası farklıdır: *H* ağırlıklı formdur, bazı yönlerdeki hata bedavadır.

**Soru 3: a)** Doğru: `U_(j,j:) = [H_(F_j)^(−1)]_(j,j:)/√([H_(F_j)^(−1)]_jj)`, yani güncelleme `E_j U_(j,j:)` denk. (2)'dir; kodda saf OBQ ile fark 0 çıktı. Sonuç iyileşmez, yalnız kararlılık ve hız kazanılır. *H* yine gerekir. Sıra seçimi ayrı bir konudur.

**Soru 4: d)** Doğru: `s_X^0 = 1`. *α* = 1 en saldırgan uçtur (denk. 5 açıklaması). Ağırlıklar yine nicemlenir. Ölçek 1'dir, sıfır değil. Kodda *α* = 0 hatası 3,25×10⁻², en iyi *α* = 0,30 hatası 2,12×10⁻².

**Soru 5: b)** Doğru: `e^Δ = e^(0,0109) = 1,0110` (26,650 → 26,942). 1,109 farkı 10 ile çarpmak olur. 1,0033 Δ'yı 3'e bölmektir. *e* = 2,718 kayıp 1 artınca olur.

### Konu 5: vLLM ve PagedAttention ile sunum

#### Önce hatırla

**Soru 1.** *κ* = 2·*M*·*H*ₖᵥ·*d*ₖ·*s*. Burada *H*ₖᵥ*d*ₖ = 5120 (her başta KV var; MHA), *M* = 40, *s* = 2 bayt. *κ* = 2·40·5120·2 = 819 200 bayt = 800 KiB. 2048 token için 819 200·2048 = 1,678 GB (1,56 GiB). Makale §3 bu sayıyı "800 KB" ve "1,6 GB" diye verir. Bir kartın belleği onlarca GB'tır: yalnız KV'ye ayrılsa bile birkaç on istek sığar.

**Soru 2.** Her adımda ağırlıkların tamamı bellekten bir kez okunur; aritmetik yoğunluk yaklaşık 1 FLOP/bayttır. Batch'teki *B* istek aynı ağırlık okumasını paylaşır: ağırlık baytı *B*'den bağımsızdır, yalnız KV okuması ve hesap *B* ile büyür. Adım süresi *t*₀ + *aB* olur, *t*₀ ağırlık okumasının payıdır. Verimin (token/s) neredeyse *B* ile doğrusal artmasının nedeni budur. Bu ders bunu ölçer.

**Soru 3.** `a_ij = e^(s_ij)/Σ_t e^(s_it)`. Payda bütün anahtarları toplar. Blok başına ayrı softmax, her bloğa toplam 1 ağırlık verir: büyük skorlu bloğun payı küçülür, küçük skorlu bloğun payı şişer. Çevrimiçi softmax (Ders 0014) çalışan en büyük değer ve toplamla paydayı doğru taşır. PagedAttention denklem (4)'te payda açıkça tüm ⌈*i*/*B*⌉ blok üzerinden toplanır. Bu derste yanlış payda ölçülür: fark 1,405.

#### Kendini sına

**Soru 1: b)** Doğru: grup 100 adım sürer, ayrılan 4·100 = 400 slot-adım, kullanılan 10 + 40 + 25 + 100 = 175. Boşa giden 1 − 175/400 = 0,5625. 0,4375 doluluktur (tersi). 0,25 ve 0,175 uydurma oranlardır: 175 toplamı 400'e bölünmeden okunmuş.

**Soru 2: c)** Doğru: ⌈50/16⌉ = 4 blok, 4·16 − 50 = 14 slot. 3 blok yalnız 48 token alır. 2 slot yanlış çıkarımdır (50 mod 16 = 2 son bloktaki dolu slot sayısıdır, boş değil). 64 ayrılan toplam slottur, israf değil. İsraf her zaman ≤ *B* − 1 = 15.

**Soru 3: a)** Doğru: yazınca kopyala (Şekil 2). Doğrudan yazmak diğer örneği bozar. İki tabloyu da taşımak gereksiz kopya ve veri hareketi demektir; ikinci örnek sayaç 1 olduktan sonra yerinde yazar. Sayacı artırmak paylaşımı artırır, yazma sorununu çözmez.

**Soru 4: d)** Doğru: sonraki 3 istek 48'er token atlar: 3·48 = 144 (kodda 238 → 94). 48 yalnız bir isteğin kazancıdır. 192 ilk isteğin de atladığını varsayar; ilk istek hesaplar. 96 iki isteği sayar.

**Soru 5: b)** Doğru: payda bütün anahtarları kapsamalıdır (denk. (4)). Blok başına normalleştirme her bloğa 1 toplam ağırlık verir. Elle örnekte 4,7311 çıktı, doğrusu 2,5752. Softmax bloklara bağımsız değildir: payda toplamdır. NaN çıkmaz; hata sessizdir.

### Konu 6: Proje: RoPE ve KV önbellekli GPT

#### Önce hatırla

**Soru 1.** Yalnız *m* − *n*'ye (ve *q*, *k* içeriğine). Dönme matrisleri dik olduğu için (*R*ₘ*q*)ᵀ(*R*ₙ*k*) = *q*ᵀ*R*ₘᵀ*R*ₙ*k* = *q*ᵀ*R*ₙ₋ₘ*k* (RoFormer (16)). Mutlak konum *m* ve *n* ayrı ayrı skora girmez.

**Soru 2.** İlk ağırlıklar küçük olduğunda logit'ler birbirine yakındır; softmax yaklaşık tekdüze olur ve hedefin olasılığı 1/*V* çıkar. Kayıp ln *V* = ln 1024 = 6,9315 nat. Bundan çok büyük bir ilk kayıp ilklendirme hatasıdır (Ders 0008, bölüm 4).

**Soru 3.** 2·*M*·*h*·*d*ₕ·4 = 2·6·6·64·4 = 18 432 bayt. Çarpan 2: K ve V. Bu derste önbellek baytı bu formülle ölçülür.

#### Kendini sına

**Soru 1: c)** Doğru: (*R*ₘ*q*)ᵀ(*R*ₙ*k*) = *q*ᵀ*R*ₙ₋ₘ*k* (RoFormer (16)); skor yalnız farka bağlıdır. Örnek 1'de (2, 0) ve (7, 5) konum çiftleri için skor −2,012351 iki durumda aynı çıktı. Sayısal olarak yeni konumlar eğitimde görülmediyse model yine de farklı davranabilir; ama skor formülünün kendisi kaymaya duyarsızdır. Büyüme ya da küçülme ifadesi yanlıştır.

**Soru 2: a)** Doğru: önbelleksiz Σₜ₌₄¹³ *t* = 85; önbellekli *P* + *n* − 1 = 13; oran 85/13 = 6,54. 8,5 değeri 85/10'dur (paydada yanlışlıkla *n*). 10 yalnız *n*'dir. 3,25 13/4'tür. Gerçek proje için oran 121,0 çıktı; ölçülen hız oranı ise 1,4 idi.

**Soru 3: b)** Doğru: *κ* = 2·12·8·64·2 = 24 576 bayt/token; ×1024 = 25 165 824 bayt = 24 MiB. 48 MiB fp32 olurdu. 12 MiB K ve V'den yalnız birini sayar. 96 MiB hem fp32'dir hem fazladan 2 çarpanı içerir.

**Soru 4: d)** Doğru: 3,0/ln 2 = 4,328 bit/token; /2,5 = 1,731. 1,20 ln 2 bölmesi unutulmuş (3/2,5). 0,83 ln 2 ile çarpılmış. 4,33 bayta bölünmemiş bit/token değeridir.

**Soru 5: b)** Doğru: `θ′_i/θ_i = s^(−2i/(d_h−2))` (YaRN (19), (22) açılımı). *i* = 31: `4^(−62/62) = 1/4` (PI ile aynı); *i* = 0: 4⁰ = 1. Yüksek frekans korunur, düşük frekans tam *s* kat yavaşlar. Ters sıra yanlıştır; 1/16 üssü yanlış yorumlar.

## Ders özeti

- *V* = 6, *z* = (2; 1; 0,5; 0; −1; −2) için *p* = (0,5573; 0,2050; 0,1243; 0,0754; 0,0277; 0,0102), entropi 1,2511 nat'tır. top-k = 3 kütlesi 0,8866; *T*ₛ = 0,5 entropiyi 0,6110'a, *T*ₛ = 2 ise 1,6128'e getirir. Spekülatif kod çözmede kabul olasılığı min(1, *p*/*q*)'dur ve çıktı dağılımı hedef modelinkiyle aynı kalır.
- KV önbellek geçmiş *K* ve *V* tensörlerini saklar. Üç token'lık örnekte skor sayısı 14'ten 6'ya iner. LLaMA-7B ölçeğinde (*T* = 4096, *B* = 1, fp16) MHA önbelleği 2,000 GiB, GQA-8 0,500 GiB, MQA 64 MiB tutar.
- Çevrimiçi softmax koşan *m* ve *ℓ* ile bloklar halinde çalışır; çıktıyı *e*(meski − myeni) ile yeniden ölçekler. Nedensel maskede 4×4 ızgarada 10 blok hesaplanır, 6 blok atlanır (10/16 = 0,625). fp16'da *e*¹² = 162 754,8 taşar (en büyük değer 65 504).
- Nicemleme bellek bant genişliği sınırlı decode'u hızlandırır: bellek = parametre × bit / 8. GPTQ *H* = 2*XX*ᵀ Hessian'ı ile nicemlenmemiş ağırlıkları düzeltir. AWQ önemli kanalları aktivasyon büyüklüğüyle seçer. GGUF, llama.cpp'nin dosya biçimidir.
- PagedAttention KV önbelleği sabit boyutlu bloklara böler ve blok tablosuyla adresler; sürekli batch iterasyon düzeyinde zamanlar. Çatallamada bloklar yazınca kopyalanır; bitişik ayırmaya karşı bellek israfı üç istekli örnekte (en uzun uzunluk 512, *B* = 16) hesaplanır.
- Proje sıfırdan GPT'yi RoPE ve KV önbellekle birleştirir. Kayıp 3,2828 nat/token iken PPL 26,65'tir; çıktılar: doğrulama perplexity'si, aynı tohumla greedy, sıcaklık ve top-p örnekleri, önbellekli üretimin token/s oranı ve eğitim uzunluğunun 2 katında perplexity.

## Gezinme

- Önceki ders: Derin Öğrenme 7.4 — Ön eğitim (yakında)
- Sonraki ders: Derin Öğrenme 7.6 — İnce ayar, hizalama ve değerlendirme (yakında)
- Aşama dizini: [Derin Öğrenme 7 — Transformer, LLM ve görü-dil modelleri: dizin](https://rose-omer.github.io/ml-yol-haritasi/asama-7/index.html)
- Kod (depo): [https://github.com/rose-omer/ml-yol-haritasi](https://github.com/rose-omer/ml-yol-haritasi)

## Kaynaklar

Kaynak 1: [Holtzman, Buys, Du, Forbes, Choi — The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751) — Konu 1: (ICLR 2020). §2 (denklem (1)), §3.1 nucleus (denklem (2), (3)), §3.2 top-k, §3.3 sıcaklık (denklem (4)); Şekil 4 (tekrarın pozitif geri beslemesi), Şekil 5 (düz ve sivri dağılım), Şekil 6 (ışın ve insan metninin perplexity'si). Konu 6: (2019). Top-p (nucleus) örnekleme.

Kaynak 2: [Leviathan, Kalman, Matias — Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192) — Konu 1: (ICML 2023). §2.2 standartlaştırma, §2.3 ve Algoritma 1; Tanım 3.1, 3.2, Lemma 3.3, Teorem 3.5, denklem (1), Tanım 3.7, Teorem 3.8, Corollary 3.9, Teorem 3.11; Ek A.1 doğruluk ispatı.

Kaynak 3: [Shazeer — Fast Transformer Decoding: One Write-Head is All You Need](https://arxiv.org/abs/1911.02150) — Konu 2: (2019). §2.4 (artımlı çok başlı dikkat), §2.4.1 (başarım analizi, oran Θ(*n*/*d* + 1/*b*)), §3 (çoklu sorgulu dikkat) ve başarım analizi (oran Θ(1/*d* + *n*/(*dh*) + 1/*b*)), Tablo 1 (WMT14: ln PPL 1,424 ve 1,439), §4.3 hız, Tablo 2 (kod çözme adımı 47 ms ve 3,9 ms).

Kaynak 4: [Ainslie ve ark. — GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245) — Konu 2: (2023). §2.1 (uptraining, başlık ortalaması, Şekil 1), §2.2 (grup sorgulu dikkat, Şekil 2), §3.2 (Şekil 3) ve §3.3 (Şekil 4, 5).

Kaynak 5: [Vaswani ve ark. — Attention Is All You Need](https://arxiv.org/abs/1706.03762) — Konu 2: (2017). §3.2.1, denklem (1).

Kaynak 6: [Su ve ark. — RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864) — Konu 2: (2021). §3.2.2, denklem (16). Konu 6: (2021). §3.4, denklem (13), (15), (16); §3.4.2 denklem (34).

Kaynak 7: [Milakov, Gimelshein — Online normalizer calculation for softmax](https://arxiv.org/abs/1805.02867) — Konu 3: (2018). Denklem (1), (2); Algoritma 1, 2, 3; Teorem 1 ve ispatı; erişim sayısı 4'ten 3'e.

Kaynak 8: [Dao ve ark. — FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135) — Konu 3: (2022). §2.1 (bellek hiyerarşisi), Algoritma 0, §3.1 (döşeme, yeniden hesaplama), Algoritma 1, Teorem 1 ve 2, Önerme 3, Şekil 2, Ek B.2 (denklem (1)-(6)), Ek B.3 (Algoritma 2: ayrıntılı ileri geçiş), Ek C (Teorem 1 ve 2 ispatları; çıkış güncellemesinin doğruluğu).

Kaynak 9: [Dao — FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning](https://arxiv.org/abs/2307.08691) — Konu 3: (2023). §2.3, §3.1.1 (ölçeksiz çıkış, logsumexp, nedensel atlama), §3.2 (dizi ekseni paralelliği), §3.3 (warp bölüşümü).

Kaynak 10: [Frantar ve ark. — GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](https://arxiv.org/abs/2210.17323) — Konu 4: (2022). §3 denklem (1)-(3); §4 Adım 1 (keyfi sıra), Adım 2 (tembel toplu güncelleme, denklem (4), (5)), Adım 3 (Cholesky), Algoritma 1; §5 (kalibrasyon verisi, Tablo 2 süreler, OPT-175B sonuçları).

Kaynak 11: [Lin ve ark. — AWQ: Activation-aware Weight Quantization for On-Device LLM Compression and Acceleration](https://arxiv.org/abs/2306.00978) — Konu 4: (2023). §3: denklem (1)-(5), Tablo 1-3, Şekil 2-3; ek: ızgara boyutu 20.

Kaynak 12: [Dettmers ve ark. — LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale](https://arxiv.org/abs/2208.07339) — Konu 4: (2022). §2 (vektörel nicemleme, zeropoint, denklem (1)-(5)); §3.2 (karışık duyarlıkta ayrıştırma, denklem (8), eşik 6,0); aykırı özellik analizi.

Kaynak 13: [Kwon ve ark. — Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180) — Konu 5: (2023). §2.2-2.3 (üretim, iterasyon düzeyinde zamanlama); §3 ve §3.1, Şekil 2-3 (bellek israfı); §4.1 denklem (3), (4); §4.2-4.4 (KV yöneticisi, blok tablosu, paylaşım, yazınca kopyala, ışın arama, ortak ön ek); §4.5 (ya hep ya hiç, takas, yeniden hesaplama); Tablo 1; §6.3-6.4; §7.2-7.3.

Kaynak 14: [Chen ve ark. — Extending Context Window of Large Language Models via Positional Interpolation](https://arxiv.org/abs/2306.15595) — Konu 6: (2023). §2.2-2.3, denklem (3), (4).

Kaynak 15: [Peng ve ark. — YaRN: Efficient Context Window Extension of Large Language Models](https://arxiv.org/abs/2309.00071) — Konu 6: (2023). Ek A.2, denklem (18), (19), (22) (NTK-aware).

Kaynak 16:  — Konu 6: Radford ve ark. — Language Models are Unsupervised Multitask Learners (GPT-2 raporu, 2019). §2.2 (bayt düzeyi BPE).

Kaynak 17: [Shazeer — GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202) — Konu 6: (2020). SwiGLU.

Kaynak 18: [Hoffmann ve ark. — Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556) — Konu 6: (2022). *D*/*N* ≈ 20 önerisi.

Kaynak 19:  — Konu 6: Jurafsky, Martin — Speech and Language Processing, 3. baskı taslağı, Böl. 3 (perplexity).

Takıldığın adımı yorumlara yaz; ders numarasını ve adımı belirt.
