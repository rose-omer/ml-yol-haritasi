# Derin Öğrenme 7.1 — Dil modelleme ve tokenizasyon: n-gram, perplexity ve BPE

Derin Öğrenme Türkçe · Aşama 7 · Ders 7.1 · Okuma süresi: yaklaşık 132 dk

**Bu dersin sonunda:**

- Dil modelini dizinin olasılığı olarak tanımlar, zincir kuralı ve Markov varsayımıyla n-gram modeline indirger, sayımla en büyük olabilirlik kestirimini Lagrange çarpanıyla türetirsin.
- Laplace ve add-*k* yumuşatmayı, geri çekilmeyi, doğrusal ara değerlemeyi ve Kneser-Ney sezgisini elle hesaplar; perplexity'yi ve düzgün modelin perplexity'sinin |𝒱| olduğunu ispatlarsın.
- Bigram modelinin tek katmanlı sinir ağına denk olduğunu gösterir, gömme + MLP dil modeline geçişi açıklarsın.
- Karakter, kelime ve alt kelime düzeylerini karşılaştırır, UTF-8 kodlamasını ve bayt düzeyi BPE'nin eğitim, kodlama ve kod çözme adımlarını elle yürütürsün.
- Ön bölmeyi, özel token'ları, sözlük boyutunu, sıkıştırma oranını, WordPiece ve Unigram'ı ve tokenizasyon kaynaklı hataları açıklarsın.
- Saf Python ile n-gram modelini ve bayt düzeyi BPE'yi yazar, `decode(encode(s)) == s` denetimini ve `tiktoken` eşitliğini çalıştırırsın.

## Bu derste

- Konu 1: Dil modelleme ve n-gram modelleri
- Konu 2: BPE tokenizasyonu sıfırdan

## Konu 1: Dil modelleme ve n-gram modelleri

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 (Aşama 3, Ders 0003): Bir sınıflandırıcının ortalama negatif log-olabilirliği (NLL) ile çapraz entropi arasındaki ilişki nedir?

**Soru 2.** Soru 2 (Aşama 1, Ders 0006): Entropisi *H* nat olan bir dağılımın perplexity'si nedir? *C* elemanlı düzgün dağılımda kaçtır?

**Soru 3.** Soru 3 (Aşama 3, Ders 0007): Logit vektörü *z*, olasılık *q* = softmax(*z*), hedef sınıf *y*. `−ln q_y`'nin *z*'ye göre gradyanı nedir?

### Neden gerekli

Büyük dil modelleri tek bir görevle eğitilir: sıradaki token'ı tahmin et. Bu aşamanın bütün GPT dersleri bu görevin üstüne kurulur. Görevin dili bu derste kurulur:

- **Dil modeli (language model)** bir dizinin olasılığını verir. Zincir kuralı bu olasılığı "sıradaki token" olasılıklarına böler.
- **Kayıp ve ölçü.** Eğitim kaybı token başına NLL'dir. Değerlendirme ölçüsü perplexity ya da bayt başına bittir. Ders 0008'deki GPT'yi de, Ders 0017'deki projeyi de bu sayılarla ölçeceğiz.
- **n-gram modeli** en basit dil modelidir: sayar ve böler. Sinir ağı yok, eğitim yok. Yine de seyreklik, yumuşatma, aşırı öğrenme, örnekleme ve değerlendirme sorunlarının hepsini taşır. Her yeni modeli bir n-gram taban çizgisiyle (baseline) karşılaştırmak iyi bir alışkanlıktır.
- **Sınırı** sinir ağı dil modellerinin varlık nedenidir: bağlam uzadıkça tablo üstel büyür ve benzer bağlamlar arasında bilgi paylaşılmaz.

### Sezgi

Bir metni soldan sağa okuyan bir tahminci düşün. Her adımda o ana kadar okuduğu her şeye bakıp sıradaki karakter için bir olasılık dağılımı verir. Metnin olasılığı bu adımlık olasılıkların çarpımıdır. Sorun şu: "o ana kadar okunan her şey" her adımda yenidir; aynı uzun geçmiş eğitim metninde neredeyse hiç tekrar etmez. n-gram modeli geçmişi kısaltır: yalnız son *n* − 1 token'a bakar (Şekil 1).

![Tam geçmiş ve trigram penceresi](gorsel/k1-sek-01.png)

*Şekil 1. Zincir kuralı her adımda bütün geçmişe koşullar; bu kesin bir eşitliktir. Trigram modeli yalnız son iki token'a (mavi) bakar; bu bir yaklaşımdır. Yeşil kutu tahmin edilen token'dır. ␣ boşluk karakteridir.*

Kısaltılmış bağlamda olasılığı sayımla buluruz: "or" ardından eğitim metninde 100 kez gelmiş, 30'unda boşluk gelmişse *p*(␣ | or) = 0,3. Hiç görülmemiş bir devamın olasılığı sıfır çıkar. Tek bir sıfır, bütün test metninin olasılığını sıfır yapar. Yumuşatma (smoothing) görülen olaylardan biraz olasılık kütlesi alıp görülmeyenlere dağıtır (Şekil 2).

![Bağlam a için MLE, Laplace ve Kneser-Ney olasılıkları](gorsel/k1-sek-02.png)

*Şekil 2. Elle örnekteki bağlam "a" (sayımlar: "." 2, "a" 0, "b" 2). MLE görülmeyen "a"ya sıfır verir. Laplace her sayıma 1 ekler; "a" 0,143 alır, diğerleri 0,5'ten 0,429'a iner. Kneser-Ney her görülen sayımdan sabit 0,75 çıkarır ve boşalan kütleyi devam olasılığına göre dağıtır: "a" 0,107, "b" 0,473 alır. Üç dağılımın da toplamı 1'dir.*

Son fikir: sayım tablosu benzerliği bilmez. "the" ile "The" bağlamları ayrı satırlardır; birinden öğrenilen diğerine geçmez. Sinir ağı dil modeli her token'a bir vektör (gömme, embedding) verir; benzer vektörlü bağlamlar benzer tahmin üretir. Bu dersin sonunda bu geçişi kuracağız.

### Matematik: adım adım

Gösterim. Sözlük (vocabulary) 𝒱: modelin bildiği token'ların kümesi; boyutu |𝒱|. Bu derste token karakterdir (ya da bayttır). Dizi `x_(1:T) = (x_1, …, x_T)`, xₜ ∈ 𝒱. `x_(<t) = x_(1:t−1)`. Sayım *c*(·): eğitim metninde bir alt dizinin geçiş sayısı. ln doğal logaritmadır.

#### 1. Dil modelinin tanımı

Dil modeli, sonlu token dizileri üstünde bir olasılık dağılımıdır: her dizi için `p(x_1, …, x_T) ≥ 0` ve bütün sonlu dizilerin toplamı 1'dir. Aynı model, verilen bir geçmişten sonra sıradaki token için bir dağılım da verir (SLP3 Böl. 3 giriş).

**Bitiş token'ı neden gerekir?** Model "dizi burada bitti" diyemezse, her uzunluk için ayrı bir dağılım tanımlar: uzunluğu *T* olan dizilerin olasılıkları kendi aralarında 1'e toplanır, bütün uzunlukların toplamı sonsuza gider. Bu yüzden her dizinin sonuna özel bir bitiş simgesi eklenir (SLP3 §3.1.2, dipnot 1; Alıştırma 3.5). Başlangıç için de bir simge konur; ilk token'ın bağlamı olur. Elle örnekte iki görevi tek simge "." üstlenir. GPT'de bu simge `<|endoftext|>`'tir (Ders 0002).

#### 2. Zincir kuralı ve otoregresif ayrıştırma

Koşullu olasılığın tanımı: *p*(*A* | *B*) = *p*(*A*, *B*)/*p*(*B*), *p*(*B*) > 0. Buradan *p*(*A*, *B*) = *p*(*B*) *p*(*A* | *B*).

![Türetme kartı: 2. Zincir kuralı ve otoregresif ayrıştırma](gorsel/k1-tur-01.png)

*Türetme kartı: Zincir kuralı ve otoregresif ayrıştırma (adımlar numaralı).*

![Formül: p(x_1,\dots,x_T) = \prod_{t=1}^{T} p(x_t \mid x_{<t}), \qquad x_{<1} = \varnothing](gorsel/k1-form-01.png)

Bu, SLP3 Denklem (3.3)-(3.4)'tür. Hiçbir varsayım yoktur; her ortak dağılım için geçerlidir. Bir modelin bu biçimde yazılmasına **otoregresif (autoregressive)** denir: her token öncekilere koşullu üretilir. Logaritma alınca çarpım toplama döner:

![Formül: \ln p(x_{1:T}) = \sum_{t=1}^{T} \ln p(x_t \mid x_{<t})](gorsel/k1-form-02.png)

Hesaplar hep bu log biçiminde yapılır. Neden: 1'den küçük sayıların çarpımı hızla sıfıra iner ve float taşma altına (underflow) düşer. Log toplamı bu sorunu taşımaz (SLP3 §3.1.3, Denklem 3.13). Örnek: her karakterin olasılığı 0,1 olsun; 400 karakterlik metnin olasılığı 10⁻⁴⁰⁰'dür, float64'ün en küçük normal sayısının (≈ 2,2×10⁻³⁰⁸) ve en küçük subnormal sayısının (≈ 4,9×10⁻³²⁴) altındadır. Log toplamı ise −921,0'dır.

> **Sonuç: zincir kuralı.** `p(x_(1:T)) = ∏_t p(x_t | x_(<t))` kesindir. Dil modellemesi, her *t* için `p(· | x_(<t))` dağılımını kestirmeye indirgenir. Hesap log uzayında yapılır.

#### 3. Markov varsayımı ve n-gram modeli

Zincir kuralı sorunu çözmez, yalnız yeniden yazar. `p(x_t | x_(<t))`'yi sayımla kestirmek için aynı uzun geçmişin eğitim metninde birçok kez görülmesi gerekir. Uzun geçmişler neredeyse hiç tekrar etmez.

**Markov varsayımı**: sıradaki token yalnız son *n* − 1 token'a bağlıdır.

![Formül: p(x_t \mid x_{<t}) \approx p(x_t \mid x_{t-n+1:t-1})](gorsel/k1-form-03.png)

Bu SLP3 Denklem (3.8)'dir; bigram için (3.7): `p(x_t | x_(<t)) ≈ p(x_t | x_(t−1))`. Zincir kuralına koyunca bigram modeli `p(x_(1:T)) ≈ ∏_t p(x_t | x_(t−1))` olur (3.9). *n* = 1 unigram (bağlamsız), *n* = 2 bigram, *n* = 3 trigram'dır. Olasılık kuramında bu, (*n* − 1). mertebeden Markov modelidir (PML1 §3.6.1.2, Denklem 3.108-3.109). Varsayımın ikinci parçası durağanlıktır: *p*(*w* | *u*) metnin her konumunda aynıdır; aynı parametre her konumda paylaşılır.

**Parametre sayısı.** Her bağlam u ∈ 𝒱ⁿ⁻¹ için bir dağılım vardır; her dağılımın |𝒱|−1 serbest değeri vardır (toplam 1 kısıtı). Toplam |𝒱|ⁿ⁻¹(|𝒱|−1). |𝒱| = 65 karakterde trigram için 65²·64 = 270 400; 6-gram için 65⁵·64 ≈ 7,4×10¹⁰. Bölüm 13'te bu büyümeyi ölçeceğiz.

#### 4. Sayımla en büyük olabilirlik kestirimi ve Lagrange türetmesi

Parametreler `θ_(w|u) = p(w | u)`. Eğitim metninde bağlam *u*'yu *w*'nin izlediği konum sayısı *c*(*u*, *w*) olsun (yani *n*-gram *uw*'nin sayımı). Varsayım: eğitim metni bu modelden üretildi; konumlar zincir kuralıyla çarpılır.

![Türetme kartı: 4. Sayımla en büyük olabilirlik kestirimi ve Lagrange türetmesi](gorsel/k1-tur-02.png)

*Türetme kartı: Sayımla en büyük olabilirlik kestirimi ve Lagrange türetmesi (adımlar numaralı).*

Bu MLE, ampirik dağılımla model arasındaki çapraz entropiyi en küçültür ([Aşama 1, Ders 0007](../../asama-1/lessons/0007-en-buyuk-olabilirlik-ve-map.html); Aşama 3, Ders 0003). Kodun 2. bölümü elle örnekteki bir bağlamda 100 000 rastgele dağılımın hiçbirinin sayım oranını geçmediğini gösterir.

> **Sonuç: n-gram MLE.** *p̂*(*w* | *u*) = *c*(*u*, *w*)/*c*(*u*). Problem bağlam başına ayrışır; her bağlamda çözüm göreli sıklıktır. Görülmeyen devam sıfır olasılık alır.

#### 5. Seyreklik ve sıfır olasılık sorunu

Test metninde *c*(*u*, *w*) = 0 olan bir *n*-gram varsa MLE ona 0 verir. O zaman:

- Test metninin olasılığı ∏ₜ *p*(*x*ₜ | *u*ₜ) = 0 olur; log-olabilirlik −∞'dur.
- Perplexity (Bölüm 9) sonsuzdur; sıfıra bölme gerekir (SLP3 §3.6).
- Model, mümkün ama eğitimde rastlanmamış dizilerin olasılığını sistematik olarak küçük kestirir.

TinyShakespeare'de karakter bigram MLE'si test kümesinde 461 konumda, trigram MLE'si 3511 konumda sıfır verir (kodun 3. bölümü). Bağlam da görülmemiş olabilir: *c*(*u*) = 0 ise oran 0/0'dır ve tanımsızdır. 6-gram'da test konumlarının %15,64'ünde bağlam hiç görülmemiştir (kodun 4. bölümü).

#### 6. Laplace (add-one) ve add-k yumuşatma

Her sayıma sabit bir *k* > 0 ekle. Paydayı da dağılımın toplamı 1 kalacak biçimde düzelt:

![Formül: p_{k}(w \mid u) = \frac{c(u,w) + k}{c(u) + k\,|\mathcal{V}|}](gorsel/k1-form-04.png)

**Toplamın 1 olduğu.** `Σ_w (c(u,w) + k) = c(u) + k|𝒱|`; çünkü `Σ_w c(u, w) = c(u)` ve *k*, |𝒱| kez eklenir. Pay toplamı paydaya eşittir. *k* = 1 Laplace yumuşatmasıdır (SLP3 Denklem 3.24, 3.26); genel *k* add-k'dır (3.28). Payda düzeltilmezse dağılımın toplamı 1'den büyük olur. Bağlam hiç görülmemişse (*c*(*u*) = 0) sonuç 1/|𝒱|'dir: düzgün dağılım.

**Düzeltilmiş sayım.** Aynı olasılığı yumuşatmasız paydayla veren sayım `c^*(u,w) = (c(u,w)+1) c(u)/(c(u)+|𝒱|)`'dir (SLP3 3.27). *c*(*u*) küçük, |𝒱| büyükse *c*\* çok küçülür: Laplace görülen olaylardan çok fazla kütle alır. Görülmemiş devamlara giden toplam kütle k z(u)/(c(u)+k|𝒱|)'dir; burada *z*(*u*) bağlam *u*'dan sonra hiç görülmemiş token sayısıdır.

**Bayesçi yorum.** `θ_(·|u)`'ya simetrik Dirichlet(*k*) önseli koy. Sonsal öngörü dağılımı sonsal ortalamadır: p(w | 𝒟) = (c(u,w)+k)/(c(u)+k|𝒱|) (PML1 §4.6.3.4, Denklem 4.162). Yani add-k, Dirichlet önselli kategorik modelin sonsal öngörüsüdür. *k* = 1 düzgün önseldir; iki sonuçlu durumda bu Laplace'ın ardıllık kuralıdır (PML1 4.131). *k* bir hiperparametredir; geliştirme (dev) kümesinde seçilir, test kümesinde asla.

> **Sonuç: add-k.** pₖ(w | u) = (c(u,w)+k)/(c(u)+k|𝒱|). Sıfır kalmaz. *k* büyükse dağılım düzgüne kayar; küçükse MLE'ye. *k* geliştirme kümesinde seçilir.

#### 7. Geri çekilme (backoff) ve doğrusal ara değerleme (interpolation)

Yüksek mertebeli bağlam seyrekse alt mertebenin bilgisini kullan. İki yol vardır (SLP3 §3.6.3-3.6.4).

**Doğrusal ara değerleme** (SLP3 Denklem 3.29):

![Formül: \hat p(w \mid x_{t-2}x_{t-1}) = \lambda_1\, p(w) + \lambda_2\, p(w \mid x_{t-1}) + \lambda_3\, p(w \mid x_{t-2}x_{t-1}), \quad \lambda_i \ge 0,\ \textstyle\sum_i\lambda_i = 1](gorsel/k1-form-05.png)

**Toplamın 1 olduğu.** `Σ_w p̂ = λ_1·1 + λ_2·1 + λ_3·1 = 1`. Her bileşen bir dağılımdır; dağılımların dışbükey birleşimi (convex combination) yine bir dağılımdır. Bir bileşenin bağlamı hiç görülmemişse (*c*(*u*) = 0) o bileşen tanımsızdır; kodumuz onun *λ*'sını bir alt mertebeye aktarır, toplam yine 1 kalır. *λ*'lar bağlama bağlı da olabilir (3.30). Seçim: *n*-gram olasılıkları sabitken *λ*'ları ayrılmış (held-out) kümenin olabilirliğini en büyütecek biçimde seç (ızgara araması ya da EM).

**Geri çekilme.** Yüksek mertebeli sayım sıfırsa bir alt mertebeye in; sayım bulunana kadar in. Gerçek bir dağılım elde etmek için yüksek mertebe olasılıkları indirilmeli (discount) ve boşalan kütle alt mertebeye verilmelidir (Katz geri çekilmesinin fikri; SLP3 onu yalnız Böl. 3 Tarihsel notlarında anar). Burada indirimi Bölüm 8'deki gibi sabit *d* ile yapıyoruz; Katz'ın özgün indirimi Good-Turing'dir.

**İndirimli geri çekilme** (bigram, alt mertebe *p*(*w* | *u*′); bigram için *u*′ boş bağlamdır, yani unigram):

![Formül: p_{BO}(w \mid u) = \begin{cases} \dfrac{c(u,w)-d}{c(u)}, & c(u,w) > 0 \\[2mm] \alpha(u)\; p(w \mid u'), & c(u,w) = 0 \end{cases}](gorsel/k1-form-06.png)

***α*(*u*)'nun türetmesi.** Görülen devamların toplamı (c(u) − d N₁₊(u •))/c(u)'dir. Boşalan kütle d N₁₊(u •)/c(u)'dir. Bu kütle yalnız görülmemiş devamlara dağıtılır, alt mertebenin onlara verdiği paylarla orantılı. Toplamın 1 olması için:

![Formül: \alpha(u)\sum_{w:\,c(u,w)=0} p(w\mid u') = \frac{d\,N_{1+}(u\,\bullet)}{c(u)} \;\Rightarrow\; \alpha(u) = \frac{d\,N_{1+}(u\,\bullet)/c(u)}{\sum_{w:\,c(u,w)=0} p(w\mid u')}](gorsel/k1-form-07.png)

Ara değerlemeden farkı: alt mertebe yalnız görülmemiş devamlarda kullanılır; görülen devamlara eklenmez. Payda `Σ_(w:c(u,w)=0) p(w | u′) = 1 − Σ_(w:c(u,w)>0) p(w | u′)`'dir: alt mertebe görülmemiş devamlar üstünde yeniden normalize edilir. Bağlamdan sonra bütün token'lar görülmüşse payda 0'dır; o bağlamda indirim yapılmaz (MLE kalır). Elle örnek Adım 4 bir satırı sayıyla denetler.

**Stupid backoff** (SLP3 Denklem 3.31) indirim yapmaz: sayım varsa göreli sıklık, yoksa 0,4 çarpı alt mertebe skoru. Bu bir olasılık dağılımı değildir; SLP3 onu *S* ile gösterir. Kodda bağlam "th" için skorların toplamı 1,0288, "Qz" için 0,4838 çıkar. Perplexity hesabında kullanılmaz; çok büyük derlemlerde hızlı sıralama içindir.

#### 8. Kneser-Ney sezgisi

İki fikir birleşir. Bu dersin kaynağı (SLP3, Ağustos 2026 taslağı) Kneser-Ney'i yalnız Böl. 3 Tarihsel notlarında anar ("Modified Interpolated Kneser-Ney", Chen ve Goodman); formülleri aşağıda Chen-Goodman'ın ara değerlemeli biçimiyle veriyoruz.

![Türetme kartı: 8. Kneser-Ney sezgisi](gorsel/k1-tur-03.png)

*Türetme kartı: Kneser-Ney sezgisi (adımlar numaralı).*

Daha yüksek mertebelerde aynı yapı özyinelidir: en üst mertebe ham sayımı, alt mertebeler devam sayımını kullanır. Kodumuzda en alt basamak düzgün 1/|𝒱|'dir; bu, hiç görülmemiş token'a da kütle bırakır. Kod 7 rastgele bağlamda `|1 − Σ_w p| ≤ 2,2×10^(−16)` ölçer.

> **Sonuç: yumuşatma ailesi.** Add-k: sayıma sabit ekle. Ara değerleme: mertebeleri ağırlıklı ortala. Geri çekilme: görülen sayımı indir, kalan kütleyi *α*(*u*) ile görülmeyen devamlara ver. Kneser-Ney: sabit indirim + devam olasılığı. Stupid backoff dağılım değildir.

#### 9. Perplexity: tanım ve dallanma çarpanı yorumu

Test dizisi `x_(1:N)` üstünde token başına ortalama NLL:

![Formül: L = -\frac{1}{N}\sum_{t=1}^{N} \ln p(x_t \mid x_{<t}), \qquad \mathrm{PPL} = \exp(L)](gorsel/k1-form-08.png)

**SLP3 tanımına eşitlik.** SLP3 Denklem (3.14)-(3.15): `PPL = p(x_(1:N))^(−1/N) = (∏_t 1/p(x_t | x_(<t)))^(1/N)`. Logaritma al: `ln PPL = −(1/N) ln p(x_(1:N)) = −(1/N) Σ_t ln p(x_t | x_(<t)) = L` (ikinci adım zincir kuralı). Yani PPL = *e*ᴸ. Ters olasılıkların geometrik ortalamasıdır. Taban önemli değildir: *L* bit cinsinden *L*₂ = *L*/ln 2 ise `2^(L_2) = e^L` (SLP3 §3.7, Denklem 3.42 sonrası; [Aşama 1, Ders 0006](../../asama-1/lessons/0006-bilgi-kurami-entropi-kl.html)). Taban yalnız *L*'nin birimini değiştirir; perplexity aynıdır.

**Çapraz entropi bağı.** *L*, modelin verinin gerçek dağılımına karşı çapraz entropisinin tek uzun örnekten kestirimidir (SLP3 Denklem 3.40; Shannon-McMillan-Breiman, durağan ve ergodik süreç varsayımıyla). Çapraz entropi gerçek entropinin altına inemez (3.41). Bu yüzden perplexity'nin bir taban değeri vardır; daha iyi model ona yaklaşır.

**N'ye ne girer?** Tahmin edilen her token. Başlangıç simgesi tahmin edilmez; sayılmaz. Bitiş simgesi tahmin edilir; sayılır (SLP3 §3.3, dipnot 2). Elle örnekte ".ab." dizisinde *N* = 3'tür: a, b ve bitiş ".".

**Dallanma çarpanı.** Her konumda *m* eşit olasılıklı seçenek olan bir dil düşün: her token 1/*m* olasılıklıdır; *L* = ln *m*, PPL = *m*. Perplexity, modelin her adımdaki belirsizliğini "kaç eşit seçenek arasında kararsız" diye ölçer: ağırlıklı ortalama dallanma çarpanı (SLP3 §3.3.1). SLP3 örneği (3.18)-(3.21): sözlük {red, blue, green}, test "red red red red blue". Düzgün model A: PPL = 3. Model B, *p*(red) = 0,8, *p*(blue) = *p*(green) = 0,1: *p* = 0,8⁴·0,1 = 0,04096, `PPL = 0,04096^(−1/5) = 1,89`. Dallanma yine 3'tür ama ağırlıklı dallanma 1,89'dur.

#### 10. Düzgün dağılımlı modelin perplexity'si |𝒱|'dir (ispat)

![Türetme kartı: 10. Düzgün dağılımlı modelin perplexity'si |𝒱|'dir (ispat)](gorsel/k1-tur-04.png)

*Türetme kartı: Düzgün dağılımlı modelin perplexity'si |𝒱|'dir (ispat) (adımlar numaralı).*

İki sonucu var. (1) Sinir ağı dil modelinin çıkış katmanı sıfırla ilklendirilirse her logit eşittir; softmax düzgündür; başlangıç kaybı ln|𝒱|'dir. Kodda *W* = 0 için kayıp 4,174387 = ln 65. Ders 0008'de GPT'nin ilk kaybını bu sayıyla denetleyeceğiz. (2) Test perplexity'si |𝒱|'den büyük çıkan model düzgün tahminden kötüdür. Elle örnekte Laplace modeli ".aab." için 3,27 verir; düzgün model 3'tür.

> **Sonuç: perplexity.** `PPL = exp(−(1/N) Σ_t ln p(x_t | x_(<t))) = p(x_(1:N))^(−1/N)`. Düzgün modelde tam olarak |𝒱|. Küçük olan iyidir; yalnız aynı sözlük ve aynı token'laştırmada karşılaştırılır.

#### 11. Bayt başına bit ve farklı tokenizer'lı modellerin karşılaştırılması

Perplexity token başınadır. İki model farklı tokenizer kullanıyorsa aynı metin farklı sayıda token'a bölünür ve sözlükler farklıdır. Token başına sayılar karşılaştırılamaz (SLP3 §3.3: "yalnız aynı sözlükle karşılaştırılabilir"). Karşılaştırılabilir olan, *aynı metnin* toplam log-olasılığıdır.

![Türetme kartı: 11. Bayt başına bit ve farklı tokenizer'lı modellerin karşılaştırılması](gorsel/k1-tur-05.png)

*Türetme kartı: Bayt başına bit ve farklı tokenizer'lı modellerin karşılaştırılması (adımlar numaralı).*

GPT-2 raporu (§3.1, Tablo 3) aynı ilkeyi kullanır: veri kümesinin log-olasılığını "kanonik birim" sayısına (karakter, bayt ya da kelime) böler; enwik8 için BPB, text8 için karakter başına bit (BPC) raporlar. Kodun 6. bölümü Türkçe metinde bunu gösterir: bayt düzeyi trigram'ın token perplexity'si (8,911) karakter düzeyi trigram'ınkinden (9,970) küçüktür; ama bayt başına bit bayt modelinde daha kötüdür (3,1556'ya karşı 3,0724). Token perplexity'si yanlış modeli seçtirirdi. Neden: Türkçe "ş, ğ, ı, ö, ü, ç" UTF-8'de 2 bayttır; bayt modeli bu karakterin ikinci baytını neredeyse kesin tahmin eder ve token başına ortalamayı yapay olarak düşürür.

#### 12. n-gram modelinden örnekleme

Otoregresif üretim zincir kuralını ileri yönde çalıştırır: `x_t ∼ p(· | x_(t−n+1:t−1))`, sonra *x*ₜ'yi bağlama ekle, tekrarla. Bitiş simgesi gelince dur (SLP3 §3.4).

**Ters CDF yöntemi** (SLP3 Şekil 3.3). Dağılımın birikimli toplamını kur: `F_j = Σ_(i≤j) p(w_i | u)`. [0, 1) aralığı her token'a olasılığı kadar uzunlukta bir parçaya bölünür. *r* ∼ *U*(0, 1) çek; *F*ⱼ > *r* olan ilk *j*'yi seç. *P*(seç *j*) = *F*ⱼ − *F*ⱼ₋₁ = *p*(*w*ⱼ | *u*): tam istenen dağılım. Kodda `np.searchsorted(cdf, r, side="right")` bu *j*'yi bulur. Sıcaklık ve top-p gibi değişiklikler Ders 0012'nin konusudur.

#### 13. n-gram'ın sınırı

- **Üstel tablo.** Olası bağlam sayısı |𝒱|ⁿ⁻¹'dir. Gerçekte görülen *n*-gram'lar çok daha azdır, ama test metninde görülmemiş olanların payı hızla artar: kodda *n* = 6'da doluluk 3,25×10⁻⁶, görülmemiş 6-gram payı %27,21 (Şekil 3).
- **Aşırı öğrenme.** Eğitim perplexity'si (MLE) *n* ile sürekli düşer (*n* = 6'da 2,637). Test perplexity'si add-k ile *n* = 4'ten sonra yükselir (7,113 → 9,528); Kneser-Ney ile düşüş yavaşlar (5,705 → 5,559). Model bağlamı ezberler (SLP3 §3.5).
- **Genelleme yok.** Her bağlam ayrı bir tablo satırıdır. "KING" ve "King" satırları arasında hiçbir bilgi geçmez. İki bağlam ancak birebir aynıysa istatistik paylaşır. SLP3 Böl. 3 Tarihsel notları n-gram'ın iki temel sorununu böyle özetler: parametre sayısının mertebeyle üstel artması ve aynı kelimeler dışında genelleme olmaması.

#### 14. Bigram = tek katmanlı sinir ağı

Aynı bigram'ı bir sinir ağı olarak yaz. Parametre: `W ∈ ℝ^(|𝒱|×|𝒱|)`. Girdi: bağlam token'ı *u*'nun one-hot vektörü *e*ᵤ. Logit: `z = W^T e_u = W_(u,:)` (one-hot ile çarpım tablodan satır okumaktır; Ders 0003'te ayrıntı). Olasılık: `q_u = softmax(W_(u,:))`.

![Türetme kartı: 14. Bigram = tek katmanlı sinir ağı](gorsel/k1-tur-06.png)

*Türetme kartı: Bigram = tek katmanlı sinir ağı (adımlar numaralı).*

Seyrek satırlar yavaş öğrenir: satırın etkin adımı *η* *n*ᵤ/*N*'dir. TinyShakespeare'de "$" eğitimde bir kez geçer; satırı neredeyse hiç güncellenmez. Bu yüzden bütün satırlar üstünde en büyük olasılık farkı 0,955'tir, ama *n*ᵤ ≥ 1000 olan 52 satırda 8,2×10⁻⁴'tür. Ağırlıklı KL bu satırlara küçük ağırlık verir. *W*'ye L2 cezası eklemek satırları düzgün dağılıma çeker; sayım tarafındaki yumuşatmaya benzer bir etki yapar.

#### 15. Gömme + MLP dil modeline geçiş (Bengio tarzı)

Bengio ve arkadaşlarının ileri beslemeli sinir dil modeli (2003; makemore serisinin MLP'si de bu yapıdadır) üç değişiklik yapar (Şekil 5):

![Türetme kartı: 15. Gömme + MLP dil modeline geçiş (Bengio tarzı)](gorsel/k1-tur-07.png)

*Türetme kartı: Gömme + MLP dil modeline geçiş (Bengio tarzı) (adımlar numaralı).*

**Parametre sayısı:** `|𝒱|d_(emb) + b d_(emb)H + H + H|𝒱| + |𝒱|`. Bağlam *b* ile *doğrusal* büyür; *n*-gram tablosu üstel büyür. |𝒱|=65, `d_emb = 16`, *H* = 256 için: *b* = 5'te 38 481, *b* = 20'de 99 921 parametre; olası 21-gram sayısı 1,18×10³⁸.

**Genelleme.** Eğitimde benzer bağlamlarda görülen token'ların gömmeleri benzer olur. Hiç görülmemiş bir bağlam, bilinen bağlamlara yakın vektörlerden oluşuyorsa model makul bir dağılım verir. Tablo bunu yapamaz.

![Gömme ve MLP dil modeli mimarisi](gorsel/k1-sek-03.png)

*Şekil 5. Gömme + MLP dil modeli, bağlam *b* = 5. Her bağlam token'ı aynı gömme tablosundan bir satır alır. Satırlar art arda eklenir, tanh gizli katmandan geçer, softmax sıradaki token'ın dağılımını verir. Bigram sinir ağı bunun en küçük hâlidir: *b* = 1, gizli katman yok, gömme boyutu |𝒱|.*

Bu dersin bütçesinde (yaklaşık 1 milyon karakter, 8000 adım, CPU) MLP'nin test perplexity'si 6,712'dir; aynı bağlamlı 6-gram Kneser-Ney 5,559 verir. Küçük veri ve kısa eğitimde iyi yumuşatılmış *n*-gram güçlü bir rakiptir. MLP'nin kazancı parametre ekonomisindedir: 38 481 parametreye karşı yalnız en üst mertebede 245 344 farklı 6-gram (alt mertebeler de saklanır). Veri ve bağlam büyüdükçe sinir modelleri öne geçer; Ders 0003'ten başlayan dikkat mekanizması sabit bağlam penceresi sınırını da kaldırır.

### Elle örnek: üç kelimelik derlem

Eğitim derlemi üç kelime: "aba", "ab", "bba". Her kelimenin başına ve sonuna sınır simgesi "." eklenir: ".aba.", ".ab.", ".bba.". Sözlük 𝒱 = {., a, b}, |𝒱| = 3. Model: bigram. Kodun 1. bölümü her sayıyı yeniden hesaplar.

#### Adım 1: sayımlar ve MLE

Çiftler. ".aba.": (.,a) (a,b) (b,a) (a,.). ".ab.": (.,a) (a,b) (b,.). ".bba.": (.,b) (b,b) (b,a) (a,.). Toplam 11 çift.

![Tablo](gorsel/k1-tab-01.png)

MLE *c*(*u*, *w*)/*c*(*u*): satır ".": (0; 2/3 = 0,666667; 1/3 = 0,333333). Satır "a": (0,5; 0; 0,5). Satır "b": (0,25; 0,5; 0,25).

**Lagrange denetimi.** Bağlam "." için ln *L* = 2 ln(2/3) + 1·ln(1/3) = 2(−0,405465) − 1,098612 = −1,909543. 100 000 rastgele dağılımın en iyisi −1,910472'dir; sayım oranını geçen yoktur.

#### Adım 2: test ve sıfır olasılık

Test ".ab.": *N* = 3 tahmin (a, b, bitiş). *p* = *P*(*a* | .) *P*(*b* | *a*) *P*(. | *b*) = 2/3·1/2·1/4 = 1/12 = 0,083333. `PPL = 12^(1/3) = 2,289428`.

Test ".aab.": *N* = 4. *P*(*a* | *a*) = 0; çarpım 0; PPL sonsuz. "aa" ikilisi eğitimde yoktu, ama makul bir kelimedir.

#### Adım 3: Laplace ve add-k

Laplace: (*c* + 1)/(*c*(*u*) + 3). Satır ".": (1/6 = 0,166667; 3/6 = 0,5; 2/6 = 0,333333). Satır "a": (3/7 = 0,428571; 1/7 = 0,142857; 3/7 = 0,428571). Satır "b": (2/7 = 0,285714; 3/7 = 0,428571; 2/7 = 0,285714).

- ".ab.": 0,5·3/7·2/7 = 3/49 = 0,061224; `PPL = (49/3)^(1/3) = 2,537221`. MLE'den kötü: görülen olaylardan kütle alındı.
- ".aab.": 0,5·1/7·3/7·2/7 = 6/686 = 0,008746; `PPL = (686/6)^(1/4) = 3,269966`. Artık sonlu. Ama düzgün modelin 3'ünden büyük: bu test dizisi modelin beklediğine uymuyor.

Add-k, *k* = 0,5: payda *c*(*u*) + 1,5. Satır ".": 0,5/4,5 = 0,111111; 2,5/4,5 = 0,555556; 1,5/4,5 = 0,333333. Görülmeyen ". → ." Laplace'ta 0,166667 almıştı; burada 0,111111 alır. Küçük *k* daha az kütle taşır.

#### Adım 4: ara değerleme ve geri çekilme

Unigram (tahmin edilen token'ların sayımı): "." 3, "a" 4, "b" 4; toplam 11. *P*(.) = 0,272727, *P*(*a*) = *P*(*b*) = 0,363636.

*λ* = 0,7 bigram, 0,3 unigram. Satır "a": *P*(. | *a*) = 0,7·0,5 + 0,3·0,272727 = 0,35 + 0,081818 = 0,431818. *P*(*a* | *a*) = 0 + 0,3·0,363636 = 0,109091. *P*(*b* | *a*) = 0,35 + 0,109091 = 0,459091. Toplam 1,000000.

Stupid backoff: *S*(*a* | *a*) = 0,4·*P*(*a*) = 0,145455. Satır toplamı 0,5 + 0,145455 + 0,5 = 1,145455 ≠ 1. Dağılım değildir.

İndirimli geri çekilme, *d* = 0,75, satır "a": görülen devamlar *P*(. | *a*) = *P*(*b* | *a*) = (2 − 0,75)/4 = 0,3125. Boşalan kütle 0,75·2/4 = 0,375. Görülmeyen tek devam "a": *α*(*a*) = 0,375/*P*(*a*) = 0,375/0,363636 = 1,03125, *P*(*a* | *a*) = 1,03125·0,363636 = 0,375. Toplam 0,3125 + 0,375 + 0,3125 = 1. Satır ".": *α*(.) = 0,5/0,272727 = 1,833333. Satır "b"de görülmeyen devam yoktur; indirim yapılmaz.

#### Adım 5: Kneser-Ney (*d* = 0,75)

- Devam sayımları N₁₊(• w): "." önünde {a, b} → 2; "a" önünde {., b} → 2; "b" önünde {., a, b} → 3. Farklı ikili türü N₁₊(••) = 7. `p_dev = (2/7; 2/7; 3/7) = (0,285714; 0,285714; 0,428571)`.
- λ(u) = d N₁₊(u•)/c(u): "." için 0,75·2/3 = 0,5; "a" için 0,75·2/4 = 0,375; "b" için 0,75·3/4 = 0,5625.
- Satır "a": *P*(. | *a*) = (2 − 0,75)/4 + 0,375·2/7 = 0,3125 + 0,107143 = 0,419643. *P*(*a* | *a*) = 0 + 0,107143 = 0,107143. *P*(*b* | *a*) = 0,3125 + 0,375·3/7 = 0,3125 + 0,160714 = 0,473214. Toplam 1. "b"nin devam olasılığı büyük olduğu için "b" "."dan fazla pay alır (Şekil 2).
- ".ab.": *P*(*a* | .) = 1,25/3 + 0,5·2/7 = 0,416667 + 0,142857 = 0,559524; *P*(*b* | *a*) = 0,473214; *P*(. | *b*) = 0,25/4 + 0,5625·2/7 = 0,0625 + 0,160714 = 0,223214. Çarpım 0,059101; PPL 2,567244.

#### Adım 6: düzgün model ve örnekleme

Düzgün model, ".aab.": `((1/3)^4)^(−1/4) = 3`. Bölüm 10'un sonucu.

Laplace modelinden örnek. Bağlam ".", CDF (0,166667; 0,666667; 1). *r* = 0,81: 0,666667'yi aşan ilk eşik 1 → "b". Bağlam "b", CDF (0,285714; 0,714286; 1). *r* = 0,40 → "a". Bağlam "a", CDF (0,428571; 0,571429; 1). *r* = 0,66 → "b". Bağlam "b", *r* = 0,95 → "b". Dört çekilişte bitiş gelmedi; üretilen "babb". Bitiş simgesi gelene kadar sürerdi.

### Kod: sayım, yumuşatma, perplexity, üretim ve sinir ağı bigram

Dosya: `asama-7/kod/0001_ngram_dil_modeli.py`. Çalıştırma: `asama-7\.venv-gpu\Scripts\python.exe asama-7\kod\0001_ngram_dil_modeli.py`. Yalnız CPU. Aşağıdaki çalıştırma 149 saniye sürdü; makine yüklüyse birkaç dakikaya çıkar. Tohumlar sabit (`default_rng(0)`, `torch.manual_seed(0)`). Ortam: Python 3.12, NumPy 2.5.4, PyTorch 2.15.0, Matplotlib 3.11.2. Veri: `asama-7/veri/tinyshakespeare.txt` (karpathy/char-rnn ham dosyası; yoksa indirilir) ve HF `wikimedia/wikipedia` "20231101.tr" akışının ilk 600 000 karakteri (`asama-7/veri/0001_trwiki.txt` olarak önbelleğe alınır). Sınıflar ve fonksiyonlar `main()` dışında tanımlıdır; dosya içe aktarılabilir.

**Parçalar.**

- `ngram_say(metin, n)`: *n* karakterlik her dilimi sayar. Anahtar dizgidir: "the" trigram'ı, son karakter *w*, ilk iki karakter *u*.
- `baglam_toplami(tablo)`: `c(u) = Σ_w c(u, w)` ve N₁₊(u•) (farklı devam sayısı). Bölüm 4'teki *c*(*u*) tanımını birebir uygular.
- `AddK`: Bölüm 6. *k* = 0 MLE'dir; bağlam görülmemişse 0/0 yerine 1/|𝒱| döner, ama sayım sıfırsa olasılık 0'dır ve `ortalama_nll` bunu "sıfır olasılık" olarak sayar.
- `AraDeger`: Bölüm 7. Mertebeleri yüksekten alçağa gezer; bağlamı görülmemiş mertebenin *λ*'sını `aktar` ile alta geçirir.
- `KneserNey`: Bölüm 8, özyineli. En üst mertebe ham sayım, alt mertebeler devam sayımı. `dev[g[1:]] += 1` satırı: (*m* + 1)-gram *g*'nin her farklı türü, son *m* karakterine bir devam sayımı ekler. Taban 1/|𝒱|.
- `ortalama_nll(model, metin, bas)`: *t* ≥ `bas` konumlarında −(1/*N*) Σ ln *p*. Bütün Shakespeare modelleri `bas = 5` ile aynı 111 535 hedefte ölçülür; böylece *n* = 1..6 karşılaştırılabilir.
- Bölüm 3: veri %80 eğitim, %10 geliştirme, %10 test (ardışık parçalar). *k* ve *λ* geliştirmede seçilir; sonuç testte raporlanır. Bölüm 6'da metin `encode("utf-8").decode("latin-1")` ile bayt başına bir karaktere çevrilir; aynı n-gram kodu bayt modelini kurar.
- Bölüm 7: `kayip_cift` tanımdaki biçimdir (one-hot @ W, çift başına çapraz entropi); `kayip_sayim` yeterli istatistik biçimidir. Eğitim ikincisiyle yapılır (65×65 matris; adım başına milisaniye). `W.grad`, Bölüm 14'teki (*n*ᵤ/*N*)(*q*ᵤ − *p̂*ᵤ)'dur.
- Bölüm 8: MLP, AdamW (Aşama 3, Ders 0012), batch 256, 8000 adım; 5000. adımda öğrenme oranı 10'a bölünür.

```
"""Ders 0001 — Dil modelleme ve n-gram modelleri.

Bölümler:
  1. Elle örnek: üç kelimelik derlemde bigram sayımı, MLE, Laplace, add-k,
     ara değerleme, Kneser-Ney, stupid backoff, indirimli geri çekilme,
     perplexity, örnekleme.
  2. Lagrange sonucu: sayım oranı log-olabilirliği en büyük yapar (rastgele rakipler).
  3. TinyShakespeare: karakter düzeyi unigram/bigram/trigram; MLE, Laplace,
     add-k, ara değerleme, Kneser-Ney; düzgün modelin perplexity'si = |V|.
  4. Seyreklik ve n'nin etkisi (n = 1..6): tablo büyümesi, görülmemiş bağlam.
  5. Metin üretimi (bigram ve trigram).
  6. Türkçe metin: karakter ve bayt düzeyi model; token başına perplexity
     ile bayt başına bit karşılaştırması.
  7. Bigram'ı tek katmanlı sinir ağı olarak gradyan inişiyle eğitme;
     sayım çözümüne yakınsama.
  8. Gömme + MLP dil modeli (Bengio tarzı), aynı bağlam uzunluğundaki n-gram ile.

Çalıştırma (yalnız CPU, ~1-2 dakika):
  asama-7\\.venv-gpu\\Scripts\\python.exe asama-7\\kod\\0001_ngram_dil_modeli.py
"""
import math
import os
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

KOD = Path(__file__).resolve().parent
VERI = KOD.parent / "veri"
CIKTI = KOD / "cikti"
TS_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


# ---------------------------------------------------------------- veri
def tinyshakespeare():
    """Ham dosyayı veri/ altında arar; yoksa indirir (geçici adla, sonra yeniden adlandırır)."""
    yol = VERI / "tinyshakespeare.txt"
    if not yol.exists():
        VERI.mkdir(parents=True, exist_ok=True)
        gecici = VERI / "0001_tinyshakespeare.indiriliyor"
        urllib.request.urlretrieve(TS_URL, gecici)
        os.replace(gecici, yol)
    return yol.read_text(encoding="utf-8")


def turkce_metin(hedef=600_000):
    """HF wikimedia/wikipedia 20231101.tr akışından ilk ~600 bin karakter; veri/ altına önbellek."""
    yol = VERI / "0001_trwiki.txt"
    if not yol.exists():
        from datasets import load_dataset
        ds = load_dataset("wikimedia/wikipedia", "20231101.tr", split="train", streaming=True)
        parca, n = [], 0
        for ornek in ds:
            parca.append(ornek["text"])
            n += len(ornek["text"])
            if n >= hedef:
                break
        yol.write_text("\n\n".join(parca)[:hedef], encoding="utf-8")
    return yol.read_text(encoding="utf-8")


# ---------------------------------------------------------------- n-gram sayımı
def ngram_say(metin, n):
    """Metindeki bütün n-gram'ların sayısı (anahtar: n karakterlik dizgi)."""
    return Counter(metin[i:i + n] for i in range(len(metin) - n + 1))


def baglam_toplami(tablo):
    """c(u) = sum_w c(u w): bağlamın kaç kez bir karakterle devam ettiği (SLP3 Denk. 3.10)."""
    tot, takip = Counter(), Counter()
    for g, c in tablo.items():
        tot[g[:-1]] += c
        takip[g[:-1]] += 1            # N1+(u .): u'dan sonra gelen farklı karakter sayısı
    return tot, takip


class AddK:
    """n-gram, add-k yumuşatma: (c(u w) + k) / (c(u) + k |V|). k = 0 MLE'dir (SLP3 Denk. 3.12, 3.28)."""
    def __init__(self, egitim, n, V, k):
        self.n, self.V, self.k = n, V, k
        self.tab = ngram_say(egitim, n)
        self.tot, _ = baglam_toplami(self.tab)

    def p(self, u, w):
        u = u[len(u) - (self.n - 1):] if self.n > 1 else ""
        pay = self.tab.get(u + w, 0) + self.k
        payda = self.tot.get(u, 0) + self.k * self.V
        return pay / payda if payda > 0 else 1.0 / self.V   # bağlam hiç görülmediyse (yalnız k=0'da) düzgün


class AraDeger:
    """Doğrusal ara değerleme (SLP3 Denk. 3.29): sum_m lam_m P_ML(w | son m-1 karakter).
    Görülmemiş bağlamın ağırlığı bir alt mertebeye aktarılır; böylece toplam yine 1'dir."""
    def __init__(self, egitim, n, V, lam):
        assert abs(sum(lam) - 1) < 1e-12 and len(lam) == n
        self.n, self.V, self.lam = n, V, lam
        self.tab = [None] + [ngram_say(egitim, m) for m in range(1, n + 1)]
        self.tot = [None] + [baglam_toplami(self.tab[m])[0] for m in range(1, n + 1)]

    def p(self, u, w):
        toplam, aktar = 0.0, 0.0
        for m in range(self.n, 0, -1):            # yüksek mertebeden alçağa
            lam = self.lam[m - 1] + aktar
            b = u[len(u) - (m - 1):] if m > 1 else ""
            c_u = self.tot[m].get(b, 0)
            if c_u == 0:
                aktar = lam                        # bu mertebenin ağırlığı alta geçer
                continue
            aktar = 0.0
            toplam += lam * self.tab[m].get(b + w, 0) / c_u
        return toplam


class KneserNey:
    """Ara değerlemeli Kneser-Ney (Chen-Goodman biçimi), sabit indirim d.
    En üst mertebe ham sayım, alt mertebeler devam sayımı N1+(. g) kullanır; taban düzgün 1/|V|."""
    def __init__(self, egitim, n, V, d=0.75):
        self.n, self.V, self.d = n, V, d
        ham = [None] + [ngram_say(egitim, m) for m in range(1, n + 1)]
        self.T = [None] * (n + 1)
        self.T[n] = ham[n]
        for m in range(1, n):
            dev = Counter()
            for g in ham[m + 1]:
                dev[g[1:]] += 1                    # g[1:]'nin farklı sol komşu sayısı
            self.T[m] = dev
        self.tot, self.takip = [None] * (n + 1), [None] * (n + 1)
        for m in range(1, n + 1):
            self.tot[m], self.takip[m] = baglam_toplami(self.T[m])

    def _p(self, m, u, w):
        if m == 0:
            return 1.0 / self.V
        b = u[len(u) - (m - 1):] if m > 1 else ""
        c_u = self.tot[m].get(b, 0)
        alt = self._p(m - 1, u, w)
        if c_u == 0:
            return alt
        ust = max(self.T[m].get(b + w, 0) - self.d, 0.0) / c_u
        lam = self.d * self.takip[m][b] / c_u     # indirimle boşalan kütle
        return ust + lam * alt

    def p(self, u, w):
        return self._p(self.n, u, w)


def ortalama_nll(model, metin, bas):
    """-(1/N) sum ln p(x_t | x_<t), t = bas..len-1. Sıfır olasılık sayısını da döndürür."""
    toplam, sifir = 0.0, 0
    for t in range(bas, len(metin)):
        p = model.p(metin[t - bas:t], metin[t])
        if p <= 0.0:
            sifir += 1
            continue
        toplam -= math.log(p)
    N = len(metin) - bas
    return (math.inf if sifir else toplam / N), sifir, N


def dagilim(model, u, sozluk):
    return np.array([model.p(u, w) for w in sozluk])


# ---------------------------------------------------------------- yardımcı
def baslik(s):
    print(f"\n=== {s} ===")


def elle_ornek():
    baslik("1. Elle örnek: derlem .aba. .ab. .bba.")
    kelimeler = ["aba", "ab", "bba"]
    S = [".", "a", "b"]
    ciftler = Counter()
    for k in kelimeler:
        s = "." + k + "."
        for i in range(len(s) - 1):
            ciftler[(s[i], s[i + 1])] += 1
    C = np.array([[ciftler[(u, w)] for w in S] for u in S], dtype=float)
    print("sayım matrisi C[u, w] (satır u = önceki, sütun w = sonraki; sıra . a b):")
    print(C.astype(int))
    cu = C.sum(1)
    print("c(u) =", cu.astype(int))
    P_mle = C / cu[:, None]
    np.set_printoptions(precision=6, suppress=True)
    print("MLE P(w|u):\n", P_mle)
    P_lap = (C + 1) / (cu[:, None] + 3)
    print("Laplace P(w|u):\n", P_lap)
    P_k = (C + 0.5) / (cu[:, None] + 0.5 * 3)
    print("add-k (k=0.5) P(w|u):\n", P_k)
    hedef = Counter(w for (u, w), c in ciftler.items() for _ in range(c))
    P1 = np.array([hedef[w] for w in S], float) / sum(hedef.values())
    print("unigram P(w) (hedef sayımı", [hedef[w] for w in S], "):", P1)
    lam = 0.7
    P_int = lam * P_mle + (1 - lam) * P1[None, :]
    print("ara değerleme 0.7*bigram + 0.3*unigram:\n", P_int)
    # Kneser-Ney (bigram, d = 0.75)
    d = 0.75
    sol = np.array([(C[:, j] > 0).sum() for j in range(3)], float)   # N1+(. w)
    Pcont = sol / (C > 0).sum()
    takip = (C > 0).sum(1)
    P_kn = np.maximum(C - d, 0) / cu[:, None] + (d * takip / cu)[:, None] * Pcont[None, :]
    print("N1+(. w) =", sol.astype(int), " N1+(..) =", int((C > 0).sum()), " P_cont =", Pcont)
    print("lambda(u) = d*N1+(u .)/c(u) =", d * takip / cu)
    print("Kneser-Ney P(w|u):\n", P_kn)
    print("satır toplamları (MLE, Laplace, add-k, ara, KN):",
          [np.allclose(M.sum(1), 1) for M in (P_mle, P_lap, P_k, P_int, P_kn)])
    # stupid backoff skoru: a'dan sonra a görülmedi -> 0.4 * c(a)/N
    sb_aa = 0.4 * P1[1]
    sb_satir = np.where(C[1] > 0, P_mle[1], 0.4 * P1)
    print(f"stupid backoff S(a|a) = 0.4*P(a) = {sb_aa:.6f}; S(.|a) satır toplamı = {sb_satir.sum():.6f}")
    # indirimli (Katz tipi) geri çekilme, d = 0.75, alt mertebe unigram P1
    bos = ((C == 0) * P1[None, :]).sum(1)                    # görülmemiş devamların alt mertebe kütlesi
    alfa = np.divide(d * takip / cu, bos, out=np.zeros(3), where=bos > 0)
    P_bo = np.where(C > 0, (C - d) / cu[:, None], alfa[:, None] * P1[None, :])
    P_bo[bos == 0] = P_mle[bos == 0]                         # görülmemiş devam yoksa indirim yapılmaz
    print("Katz tipi geri çekilme: alfa(u) =", alfa, " P(w|a) =", P_bo[1], " satır toplamları =", P_bo.sum(1))

    ix = {c: i for i, c in enumerate(S)}
    for test in ["ab", "aab"]:
        s = "." + test + "."
        for ad, P in (("MLE", P_mle), ("Laplace", P_lap), ("KN", P_kn)):
            ps = [P[ix[s[i]], ix[s[i + 1]]] for i in range(len(s) - 1)]
            N = len(ps)
            prod = float(np.prod(ps))
            ppl = math.inf if prod == 0 else prod ** (-1 / N)
            print(f"  test .{test}. {ad:8s} olasılıklar={np.round(ps, 6).tolist()} çarpım={prod:.6f} N={N} PPL={ppl:.6f}")
    ppl_duz = ((1 / 3) ** 4) ** (-1 / 4)
    print(f"  düzgün model (1/3) .aab. PPL = {ppl_duz:.6f}")
    # örnekleme: ters CDF ile, verilen u sayılarıyla
    u_say = [0.81, 0.40, 0.66, 0.95]
    durum, uretim = ".", ""
    for u in u_say:
        cdf = np.cumsum(P_lap[ix[durum]])
        j = int(np.searchsorted(cdf, u, side="right"))
        print(f"  örnek: bağlam '{durum}' CDF={np.round(cdf, 6).tolist()} u={u} -> '{S[j]}'")
        durum = S[j]
        if durum == ".":
            break
        uretim += durum
    print("  üretilen kelime:", repr(uretim))
    return P_mle, C


def lagrange_dogrula(C):
    baslik("2. Lagrange sonucu: sayım oranı en büyük log-olabilirliği verir")
    rng = np.random.default_rng(0)
    c = C[0]                                  # bağlam '.': sayımlar (0, 2, 1), sıra . a b
    p_hat = c / c.sum()
    ll = lambda p: float(np.sum(np.where(c > 0, c * np.log(np.where(c > 0, p, 1.0)), 0.0)))
    en_iyi_rakip = max(ll(q) for q in rng.dirichlet(np.ones(3), size=100_000))
    print(f"bağlam '.': c = {c.astype(int)}, p_hat = {np.round(p_hat, 6)}, logL(p_hat) = {ll(p_hat):.6f}")
    print(f"100000 rastgele dağılımın en iyisi logL = {en_iyi_rakip:.6f}  (p_hat'i geçen: {en_iyi_rakip > ll(p_hat)})")


def shakespeare_bolumu(metin):
    baslik("3. TinyShakespeare, karakter düzeyi")
    sozluk = sorted(set(metin))
    V = len(sozluk)
    n = len(metin)
    a, b = int(0.8 * n), int(0.9 * n)
    egit, gel, test = metin[:a], metin[a:b], metin[b:]
    print(f"karakter: {n}, |V| = {V}, eğitim/geliştirme/test = {len(egit)}/{len(gel)}/{len(test)}")
    print(f"UTF-8 bayt / karakter (test) = {len(test.encode('utf-8')) / len(test):.4f}")
    BAS = 5                                   # her model aynı hedeflerde ölçülür: t >= 5

    class Duz:
        def p(self, u, w):
            return 1.0 / V
    sonuc = {}

    def olc(ad, model, kume=test):
        nll, sifir, N = ortalama_nll(model, kume, BAS)
        sonuc[ad] = nll
        ppl = math.exp(nll) if nll < math.inf else math.inf
        bpc = nll / math.log(2)
        print(f"  {ad:34s} NLL={nll:.4f} nat  PPL={ppl:9.4f}  bit/karakter={bpc:.4f}  sıfır olasılık={sifir}  (N={N})")
        return nll

    olc("düzgün 1/|V|", Duz())
    print(f"  ln|V| = {math.log(V):.4f}, |V| = {V}")
    olc("unigram MLE", AddK(egit, 1, V, 0.0))
    olc("bigram MLE", AddK(egit, 2, V, 0.0))
    olc("bigram Laplace (k=1)", AddK(egit, 2, V, 1.0))
    olc("trigram MLE", AddK(egit, 3, V, 0.0))
    olc("trigram Laplace (k=1)", AddK(egit, 3, V, 1.0))
    # add-k: k geliştirme kümesinde seçilir
    for nn in (2, 3):
        kler = [1.0, 0.3, 0.1, 0.03, 0.01, 0.003]
        dev = [(ortalama_nll(AddK(egit, nn, V, k), gel, BAS)[0], k) for k in kler]
        print(f"  n={nn} add-k geliştirme NLL:", ", ".join(f"k={k}:{v:.4f}" for v, k in dev))
        k_iyi = min(dev)[1]
        olc(f"{'bi' if nn == 2 else 'tri'}gram add-k (k={k_iyi})", AddK(egit, nn, V, k_iyi))
    # ara değerleme: lambda ızgarası geliştirmede
    izgara = [(l1, l2, round(1 - l1 - l2, 2)) for l1 in (0.01, 0.05, 0.1, 0.2)
              for l2 in (0.1, 0.2, 0.3, 0.4) if 1 - l1 - l2 > 0]
    dev = []
    for lam in izgara:
        dev.append((ortalama_nll(AraDeger(egit, 3, V, lam), gel, BAS)[0], lam))
    nll_iyi, lam_iyi = min(dev)
    print(f"  ara değerleme en iyi (lam1, lam2, lam3) = {lam_iyi} (geliştirme NLL {nll_iyi:.4f})")
    olc(f"trigram ara değerleme {lam_iyi}", AraDeger(egit, 3, V, lam_iyi))
    olc("bigram Kneser-Ney (d=0.75)", KneserNey(egit, 2, V))
    kn3 = KneserNey(egit, 3, V)
    olc("trigram Kneser-Ney (d=0.75)", kn3)
    # normalizasyon denetimi
    rng = np.random.default_rng(0)
    baglamlar = [test[i:i + 2] for i in rng.integers(0, len(test) - 2, 5)] + ["Qz", "\n\n"]
    for ad, m in (("ara değerleme", AraDeger(egit, 3, V, lam_iyi)), ("Kneser-Ney", kn3),
                  ("add-k", AddK(egit, 3, V, 0.1))):
        toplamlar = [dagilim(m, u, sozluk).sum() for u in baglamlar]
        print(f"  {ad}: 7 bağlamda sum_w P(w|u) en büyük |1 - toplam| = {max(abs(1 - s) for s in toplamlar):.2e}")
    sb = AraDeger(egit, 3, V, (0, 0, 1))
    # stupid backoff skorları toplamı (dağılım değil)
    tab3, tab2, tab1 = sb.tab[3], sb.tab[2], sb.tab[1]
    tot3, tot2 = sb.tot[3], sb.tot[2]
    def sb_skor(u, w):
        if tab3.get(u + w, 0) > 0:
            return tab3[u + w] / tot3[u]
        if tab2.get(u[-1] + w, 0) > 0:
            return 0.4 * tab2[u[-1] + w] / tot2[u[-1]]
        return 0.16 * tab1[w] / len(egit)
    print("  stupid backoff skor toplamı, bağlam 'th' ve 'Qz':",
          f"{sum(sb_skor('th', w) for w in sozluk):.4f}", f"{sum(sb_skor('Qz', w) for w in sozluk):.4f}")
    return egit, gel, test, sozluk, V, kn3, sonuc


def seyreklik_bolumu(egit, gel, test, V):
    baslik("4. Seyreklik: n = 1..6")
    BAS = 5
    satir = []
    for n in range(1, 7):
        tab = ngram_say(egit, n)
        tot, _ = baglam_toplami(tab)
        test_ng = [test[t - n + 1:t + 1] for t in range(BAS, len(test))]
        gorulmemis = sum(1 for g in test_ng if g not in tab) / len(test_ng)
        baglamsiz = sum(1 for g in test_ng if g[:-1] not in tot) / len(test_ng) if n > 1 else 0.0
        egit_nll = ortalama_nll(AddK(egit, n, V, 0.0), egit, BAS)[0]
        kler = [1.0, 0.1, 0.01, 0.001]
        k_iyi = min((ortalama_nll(AddK(egit, n, V, k), gel, BAS)[0], k) for k in kler)[1]
        addk_nll = ortalama_nll(AddK(egit, n, V, k_iyi), test, BAS)[0]
        kn_nll = ortalama_nll(KneserNey(egit, n, V), test, BAS)[0]
        satir.append((n, len(tab), V ** n, gorulmemis, baglamsiz, egit_nll, k_iyi, addk_nll, kn_nll))
        print(f"  n={n}: farklı n-gram={len(tab):7d}  |V|^n={V ** n:.3e}  doluluk={len(tab) / V ** n:.2e}  "
              f"testte görülmemiş n-gram=%{100 * gorulmemis:5.2f}  görülmemiş bağlam=%{100 * baglamsiz:5.2f}  "
              f"eğitim PPL(MLE)={math.exp(egit_nll):6.3f}  test PPL add-k(k={k_iyi})={math.exp(addk_nll):6.3f}  "
              f"test PPL KN={math.exp(kn_nll):6.3f}")
    S = np.array(satir, dtype=float)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].semilogy(S[:, 0], S[:, 2], "o--", label="olası n-gram |V|^n")
    ax[0].semilogy(S[:, 0], S[:, 1], "o-", label="eğitimde görülen farklı n-gram")
    ax[0].set_xlabel("n"); ax[0].set_ylabel("sayı (log)"); ax[0].legend(); ax[0].grid(alpha=.3)
    ax0b = ax[0].twinx()
    ax0b.plot(S[:, 0], 100 * S[:, 3], "s:", color="C3", label="testte görülmemiş n-gram (%)")
    ax0b.set_ylabel("görülmemiş (%)", color="C3"); ax0b.legend(loc="lower right")
    ax[0].set_title("Tablo büyümesi ve seyreklik")
    ax[1].plot(S[:, 0], np.exp(S[:, 5]), "o-", label="eğitim PPL (MLE)")
    ax[1].plot(S[:, 0], np.exp(S[:, 7]), "s-", label="test PPL (add-k, k geliştirmede)")
    ax[1].plot(S[:, 0], np.exp(S[:, 8]), "^-", label="test PPL (Kneser-Ney)")
    ax[1].set_xlabel("n"); ax[1].set_ylabel("perplexity"); ax[1].set_yscale("log")
    ax[1].legend(); ax[1].grid(alpha=.3); ax[1].set_title("Eğitim ve test perplexity'si")
    fig.tight_layout()
    fig.savefig(CIKTI / "0001_seyreklik_ve_ppl.png", dpi=120)
    plt.close(fig)
    return satir


def ornekle(model, sozluk, bas, uzunluk, rng):
    """Ters CDF ile örnekleme (SLP3 §3.4): u ~ U(0,1), CDF'de u'yu aşan ilk karakter."""
    metin = bas
    for _ in range(uzunluk):
        p = dagilim(model, metin[-2:], sozluk)
        cdf = np.cumsum(p)
        j = min(int(np.searchsorted(cdf, rng.random() * cdf[-1], side="right")), len(sozluk) - 1)
        metin += sozluk[j]
    return metin


def turkce_bolumu():
    baslik("6. Türkçe metin: karakter ve bayt düzeyi model")
    metin = turkce_metin()
    a = int(0.9 * len(metin))
    egit, test = metin[:a], metin[a:]
    egit_b = egit.encode("utf-8").decode("latin-1")   # her bayt tek karakter olur
    test_b = test.encode("utf-8").decode("latin-1")
    nbayt = len(test.encode("utf-8"))
    print(f"test: {len(test)} karakter, {nbayt} bayt, bayt/karakter = {nbayt / len(test):.4f}")
    Vc = len(set(metin))
    Vb = 256
    for ad, e, t, V in (("karakter", egit, test, Vc), ("bayt", egit_b, test_b, Vb)):
        for n in (2, 3):
            m = KneserNey(e, n, V)
            nll, _, N = ortalama_nll(m, "\n\n" + t, 2)    # başa iki satır sonu: her test token'ı tahmin edilir
            bit_toplam = nll * N / math.log(2)
            print(f"  {ad:8s} |V|={V:4d} n={n}: token sayısı={N}  token başına PPL={math.exp(nll):7.3f}  "
                  f"bit/token={nll / math.log(2):.4f}  bayt başına bit={bit_toplam / nbayt:.4f}")


def noral_bigram(egit, test, sozluk, V):
    baslik("7. Bigram = tek katmanlı sinir ağı, gradyan inişi")
    torch.manual_seed(0)
    ix = {c: i for i, c in enumerate(sozluk)}
    x = torch.tensor([ix[c] for c in egit[:-1]])
    y = torch.tensor([ix[c] for c in egit[1:]])
    N = len(y)
    C = torch.zeros(V, V, dtype=torch.float64)
    C.index_put_((x, y), torch.ones(N, dtype=torch.float64), accumulate=True)
    n_u = C.sum(1)
    P_mle = C / n_u[:, None]
    logP = torch.where(C > 0, torch.log(P_mle.clamp_min(1e-300)), torch.zeros_like(P_mle))
    nll_mle = float(-(C * logP).sum() / N)
    print(f"bigram çifti N = {N}; sayım çözümünün eğitim NLL'i = {nll_mle:.6f}")
    en_sik = float(n_u.max() / N)
    print(f"en sık bağlam '{sozluk[int(n_u.argmax())]}' payı n_u/N = {en_sik:.4f}; güvenli adım sınırı 2/(0.5*max n_u/N) = {4 / en_sik:.1f}")

    W = torch.zeros(V, V, dtype=torch.float64, requires_grad=True)

    def kayip_cift(W):        # tanımdaki hâl: one-hot girdi @ W, her çift için çapraz entropi
        top = 0.0
        for s in range(0, N, 200_000):
            xo = F.one_hot(x[s:s + 200_000], V).double()
            top += F.cross_entropy(xo @ W, y[s:s + 200_000], reduction="sum")
        return top / N

    def kayip_sayim(W):       # aynı kayıp, yeterli istatistik C ile: -(1/N) sum C * log_softmax(W)
        return -(C * torch.log_softmax(W, dim=1)).sum() / N

    with torch.no_grad():
        print(f"W = 0: çift kaybı = {float(kayip_cift(W)):.6f}, sayım kaybı = {float(kayip_sayim(W)):.6f}, "
              f"ln|V| = {math.log(V):.6f}")
    eta, adim = 20.0, 50_000
    kayit = []
    for t in range(1, adim + 1):
        L = kayip_sayim(W)
        W.grad = None
        L.backward()
        with torch.no_grad():
            W -= eta * W.grad
        Ld = L.item()
        if t < 100 or t % 100 == 0:
            kayit.append((t, Ld - nll_mle))
        if t in (1, 10, 100, 1000, 10_000, 50_000):
            print(f"  adım {t:6d}: kayıp = {Ld:.6f}  fark (kayıp - sayım NLL) = {Ld - nll_mle:.3e}")
    with torch.no_grad():
        P_nn = torch.softmax(W, 1)
        kl_agirlikli = float(((n_u / N)[:, None] * torch.where(C > 0, P_mle * (logP - torch.log(P_nn)),
                                                                torch.zeros_like(P_mle))).sum())
        Lson = float(kayip_sayim(W))
        Lcift = float(kayip_cift(W))
        sik = n_u >= 1000
        fark_sik = float((P_nn[sik] - P_mle[sik]).abs().max())
        fark_tum = float((P_nn - P_mle).abs().max())
        grad_norm = float(torch.linalg.norm(W.grad))
    print(f"son kayıp (sayım) = {Lson:.6f}, (çift, one-hot) = {Lcift:.6f}, fark = {abs(Lson - Lcift):.1e}")
    print(f"kayıp farkı = {Lson - nll_mle:.3e}; sum_u (n_u/N) KL(P_mle_u || P_nn_u) = {kl_agirlikli:.3e}")
    print(f"sık bağlamlar (n_u >= 1000, {int(sik.sum())} satır): en büyük |P_nn - P_mle| = {fark_sik:.2e}")
    print(f"bütün satırlar: en büyük |P_nn - P_mle| = {fark_tum:.2e}; gradyan normu = {grad_norm:.2e}")
    print(f"ölçüt: kayıp farkı < 1e-3 -> {Lson - nll_mle < 1e-3}; sık satır farkı < 1e-2 -> {fark_sik < 1e-2}")
    # test
    xt = torch.tensor([ix[c] for c in test[:-1]]); yt = torch.tensor([ix[c] for c in test[1:]])
    with torch.no_grad():
        nll_t = float(F.cross_entropy(W[xt], yt))
    print(f"sinir ağı bigram test PPL = {math.exp(nll_t):.4f}")
    K = np.array(kayit)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].loglog(K[:, 0], K[:, 1], "-")
    ax[0].set_xlabel("gradyan inişi adımı"); ax[0].set_ylabel("kayıp − sayım çözümü NLL (nat)")
    ax[0].grid(alpha=.3, which="both"); ax[0].set_title("Kayıp farkı = ağırlıklı KL")
    m = (C > 0).numpy()
    renk = np.log10(n_u.numpy())[:, None].repeat(V, 1)[m]
    sc = ax[1].scatter(P_mle.numpy()[m], P_nn.numpy()[m], c=renk, s=6, cmap="viridis")
    ax[1].plot([0, 1], [0, 1], "k--", lw=.8)
    ax[1].set_xlabel("sayım çözümü P(w|u)"); ax[1].set_ylabel("sinir ağı softmax(W)[u, w]")
    ax[1].set_title("50 000 adım sonra olasılıklar")
    fig.colorbar(sc, ax=ax[1], label="log10 n_u (bağlam sıklığı)")
    fig.tight_layout()
    fig.savefig(CIKTI / "0001_noral_bigram.png", dpi=120)
    plt.close(fig)


def mlp_bolumu(egit, gel, test, sozluk, V, kn_sonuc):
    baslik("8. Gömme + MLP dil modeli (Bengio tarzı), bağlam 5 karakter")
    torch.manual_seed(0)
    ix = {c: i for i, c in enumerate(sozluk)}
    B = 5

    def kume(s):
        d = torch.tensor([ix[c] for c in s])
        X = torch.stack([d[i:len(d) - B + i] for i in range(B)], 1)
        return X, d[B:]
    Xe, Ye = kume(egit); Xg, Yg = kume(gel); Xt, Yt = kume(test)
    d_emb, H = 16, 256
    E = torch.randn(V, d_emb) * 0.1
    W1 = torch.randn(B * d_emb, H) * (5 / 3) / math.sqrt(B * d_emb)
    b1 = torch.zeros(H)
    W2 = torch.randn(H, V) * 0.01
    b2 = torch.zeros(V)
    par = [E, W1, b1, W2, b2]
    for p in par:
        p.requires_grad_(True)
    nparam = sum(p.numel() for p in par)
    opt = torch.optim.AdamW(par, lr=3e-3, weight_decay=0.0)

    def ileri(X):
        h = torch.tanh(E[X].view(len(X), -1) @ W1 + b1)
        return h @ W2 + b2
    adim, bs = 8000, 256
    t0 = time.time()
    for t in range(adim):
        j = torch.randint(0, len(Xe), (bs,))
        L = F.cross_entropy(ileri(Xe[j]), Ye[j])
        opt.zero_grad(); L.backward(); opt.step()
        if t == 5000:
            for g in opt.param_groups:
                g["lr"] = 3e-4
    with torch.no_grad():
        nll_g = float(F.cross_entropy(ileri(Xg), Yg))
        nll_t = float(F.cross_entropy(ileri(Xt), Yt))
        nll_e = float(F.cross_entropy(ileri(Xe[:200_000]), Ye[:200_000]))
    print(f"parametre = {nparam}, adım = {adim}, batch = {bs}, süre = {time.time() - t0:.1f} s")
    print(f"MLP eğitim PPL (ilk 200k) = {math.exp(nll_e):.4f}, geliştirme PPL = {math.exp(nll_g):.4f}, "
          f"test PPL = {math.exp(nll_t):.4f}")
    n6, tab6, _, _, _, _, _, _, kn6 = kn_sonuc[5]
    print(f"aynı bağlam: 6-gram Kneser-Ney test PPL = {math.exp(kn6):.4f}, tablo girdisi (farklı 6-gram) = {int(tab6)}")
    for b in (5, 10, 20):
        print(f"  bağlam {b:2d}: MLP parametresi = {V * d_emb + b * d_emb * H + H + H * V + V:7d}   "
              f"olası (b+1)-gram |V|^(b+1) = {float(V) ** (b + 1):.2e}")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    CIKTI.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"Python {sys.version.split()[0]}, NumPy {np.__version__}, PyTorch {torch.__version__}, "
          f"Matplotlib {matplotlib.__version__}")
    P_mle, C = elle_ornek()
    lagrange_dogrula(C)
    metin = tinyshakespeare()
    egit, gel, test, sozluk, V, kn3, _ = shakespeare_bolumu(metin)
    satir = seyreklik_bolumu(egit, gel, test, V)
    baslik("5. Metin üretimi (tohum 0)")
    rng = np.random.default_rng(0)
    print("[bigram Laplace]\n" + ornekle(AddK(egit, 2, V, 1.0), sozluk, "\n\n", 200, rng)[2:])
    print("[trigram Kneser-Ney]\n" + ornekle(kn3, sozluk, "\n\n", 200, rng)[2:])
    turkce_bolumu()
    noral_bigram(egit, test, sozluk, V)
    mlp_bolumu(egit, gel, test, sozluk, V, satir)
    print(f"\nPNG: 0001_seyreklik_ve_ppl.png 0001_noral_bigram.png; toplam süre {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
```

Gerçek çıktı (bu makinede çalıştırıldı):

```
Python 3.12.10, NumPy 2.5.4, PyTorch 2.15.0+cu132, Matplotlib 3.11.2

=== 1. Elle örnek: derlem .aba. .ab. .bba. ===
sayım matrisi C[u, w] (satır u = önceki, sütun w = sonraki; sıra . a b):
[[0 2 1]
 [2 0 2]
 [1 2 1]]
c(u) = [3 4 4]
MLE P(w|u):
 [[0.       0.666667 0.333333]
 [0.5      0.       0.5     ]
 [0.25     0.5      0.25    ]]
Laplace P(w|u):
 [[0.166667 0.5      0.333333]
 [0.428571 0.142857 0.428571]
 [0.285714 0.428571 0.285714]]
add-k (k=0.5) P(w|u):
 [[0.111111 0.555556 0.333333]
 [0.454545 0.090909 0.454545]
 [0.272727 0.454545 0.272727]]
unigram P(w) (hedef sayımı [3, 4, 4] ): [0.272727 0.363636 0.363636]
ara değerleme 0.7*bigram + 0.3*unigram:
 [[0.081818 0.575758 0.342424]
 [0.431818 0.109091 0.459091]
 [0.256818 0.459091 0.284091]]
N1+(. w) = [2 2 3]  N1+(..) = 7  P_cont = [0.285714 0.285714 0.428571]
lambda(u) = d*N1+(u .)/c(u) = [0.5    0.375  0.5625]
Kneser-Ney P(w|u):
 [[0.142857 0.559524 0.297619]
 [0.419643 0.107143 0.473214]
 [0.223214 0.473214 0.303571]]
satır toplamları (MLE, Laplace, add-k, ara, KN): [True, True, True, True, True]
stupid backoff S(a|a) = 0.4*P(a) = 0.145455; S(.|a) satır toplamı = 1.145455
Katz tipi geri çekilme: alfa(u) = [1.833333 1.03125  0.      ]  P(w|a) = [0.3125 0.375  0.3125]  satır toplamları = [1. 1. 1.]
  test .ab. MLE      olasılıklar=[0.666667, 0.5, 0.25] çarpım=0.083333 N=3 PPL=2.289428
  test .ab. Laplace  olasılıklar=[0.5, 0.428571, 0.285714] çarpım=0.061224 N=3 PPL=2.537221
  test .ab. KN       olasılıklar=[0.559524, 0.473214, 0.223214] çarpım=0.059101 N=3 PPL=2.567244
  test .aab. MLE      olasılıklar=[0.666667, 0.0, 0.5, 0.25] çarpım=0.000000 N=4 PPL=inf
  test .aab. Laplace  olasılıklar=[0.5, 0.142857, 0.428571, 0.285714] çarpım=0.008746 N=4 PPL=3.269966
  test .aab. KN       olasılıklar=[0.559524, 0.107143, 0.473214, 0.223214] çarpım=0.006332 N=4 PPL=3.544946
  düzgün model (1/3) .aab. PPL = 3.000000
  örnek: bağlam '.' CDF=[0.166667, 0.666667, 1.0] u=0.81 -> 'b'
  örnek: bağlam 'b' CDF=[0.285714, 0.714286, 1.0] u=0.4 -> 'a'
  örnek: bağlam 'a' CDF=[0.428571, 0.571429, 1.0] u=0.66 -> 'b'
  örnek: bağlam 'b' CDF=[0.285714, 0.714286, 1.0] u=0.95 -> 'b'
  üretilen kelime: 'babb'

=== 2. Lagrange sonucu: sayım oranı en büyük log-olabilirliği verir ===
bağlam '.': c = [0 2 1], p_hat = [0.       0.666667 0.333333], logL(p_hat) = -1.909543
100000 rastgele dağılımın en iyisi logL = -1.910472  (p_hat'i geçen: False)

=== 3. TinyShakespeare, karakter düzeyi ===
karakter: 1115394, |V| = 65, eğitim/geliştirme/test = 892315/111539/111540
UTF-8 bayt / karakter (test) = 1.0000
  düzgün 1/|V|                       NLL=4.1744 nat  PPL=  65.0000  bit/karakter=6.0224  sıfır olasılık=0  (N=111535)
  ln|V| = 4.1744, |V| = 65
  unigram MLE                        NLL=3.3479 nat  PPL=  28.4422  bit/karakter=4.8300  sıfır olasılık=0  (N=111535)
  bigram MLE                         NLL=inf nat  PPL=      inf  bit/karakter=inf  sıfır olasılık=461  (N=111535)
  bigram Laplace (k=1)               NLL=2.5034 nat  PPL=  12.2241  bit/karakter=3.6117  sıfır olasılık=0  (N=111535)
  trigram MLE                        NLL=inf nat  PPL=      inf  bit/karakter=inf  sıfır olasılık=3511  (N=111535)
  trigram Laplace (k=1)              NLL=2.1473 nat  PPL=   8.5617  bit/karakter=3.0979  sıfır olasılık=0  (N=111535)
  n=2 add-k geliştirme NLL: k=1.0:2.4959, k=0.3:2.4950, k=0.1:2.4954, k=0.03:2.4961, k=0.01:2.4969, k=0.003:2.4979
  bigram add-k (k=0.3)               NLL=2.5067 nat  PPL=  12.2647  bit/karakter=3.6164  sıfır olasılık=0  (N=111535)
  n=3 add-k geliştirme NLL: k=1.0:2.0511, k=0.3:2.0264, k=0.1:2.0235, k=0.03:2.0295, k=0.01:2.0383, k=0.003:2.0492
  trigram add-k (k=0.1)              NLL=2.1628 nat  PPL=   8.6957  bit/karakter=3.1203  sıfır olasılık=0  (N=111535)
  ara değerleme en iyi (lam1, lam2, lam3) = (0.01, 0.1, 0.89) (geliştirme NLL 2.0276)
  trigram ara değerleme (0.01, 0.1, 0.89) NLL=2.1451 nat  PPL=   8.5430  bit/karakter=3.0947  sıfır olasılık=0  (N=111535)
  bigram Kneser-Ney (d=0.75)         NLL=2.5105 nat  PPL=  12.3105  bit/karakter=3.6218  sıfır olasılık=0  (N=111535)
  trigram Kneser-Ney (d=0.75)        NLL=2.1669 nat  PPL=   8.7315  bit/karakter=3.1262  sıfır olasılık=0  (N=111535)
  ara değerleme: 7 bağlamda sum_w P(w|u) en büyük |1 - toplam| = 1.11e-16
  Kneser-Ney: 7 bağlamda sum_w P(w|u) en büyük |1 - toplam| = 2.22e-16
  add-k: 7 bağlamda sum_w P(w|u) en büyük |1 - toplam| = 1.11e-16
  stupid backoff skor toplamı, bağlam 'th' ve 'Qz': 1.0288 0.4838

=== 4. Seyreklik: n = 1..6 ===
  n=1: farklı n-gram=     65  |V|^n=6.500e+01  doluluk=1.00e+00  testte görülmemiş n-gram=% 0.00  görülmemiş bağlam=% 0.00  eğitim PPL(MLE)=27.368  test PPL add-k(k=0.001)=28.442  test PPL KN=28.442
  n=2: farklı n-gram=   1360  |V|^n=4.225e+03  doluluk=3.22e-01  testte görülmemiş n-gram=% 0.41  görülmemiş bağlam=% 0.00  eğitim PPL(MLE)=11.571  test PPL add-k(k=0.1)=12.315  test PPL KN=12.310
  n=3: farklı n-gram=  10899  |V|^n=2.746e+05  doluluk=3.97e-02  testte görülmemiş n-gram=% 3.56  görülmemiş bağlam=% 0.41  eğitim PPL(MLE)= 6.670  test PPL add-k(k=0.1)= 8.696  test PPL KN= 8.732
  n=4: farklı n-gram=  46224  |V|^n=1.785e+07  doluluk=2.59e-03  testte görülmemiş n-gram=% 8.49  görülmemiş bağlam=% 3.56  eğitim PPL(MLE)= 4.411  test PPL add-k(k=0.1)= 7.113  test PPL KN= 6.643
  n=5: farklı n-gram= 125229  |V|^n=1.160e+09  doluluk=1.08e-04  testte görülmemiş n-gram=%15.64  görülmemiş bağlam=% 8.49  eğitim PPL(MLE)= 3.343  test PPL add-k(k=0.01)= 7.486  test PPL KN= 5.705
  n=6: farklı n-gram= 245344  |V|^n=7.542e+10  doluluk=3.25e-06  testte görülmemiş n-gram=%27.21  görülmemiş bağlam=%15.64  eğitim PPL(MLE)= 2.637  test PPL add-k(k=0.01)= 9.528  test PPL KN= 5.559

=== 5. Metin üretimi (tohum 0) ===
[bigram Laplace]
NG ETornetl
UChathan ashe:dwirin se!
Wine, ges o tilo g is LI ar?
As,
Nonthelyoounerdent stt two?; thatr, it sh s
Tht t gethalof finor:
Thuliou, vater h pent t hedve!
Vindy busitroue rl!
Whe me y,
Tur
[trigram Kneser-Ney]
Farciou lood scer; suce the reir? Duke your ther theyes; I to the ne.
3 Kinto yours; of of Let offirse sordox?

PRICINGHARWICHARD RICHASTERCAPULIET:
Yorehe sud.

KINA:
Yet dong he abs to my to us sce!

=== 6. Türkçe metin: karakter ve bayt düzeyi model ===
test: 60000 karakter, 64788 bayt, bayt/karakter = 1.0798
  karakter |V|= 195 n=2: token sayısı=60000  token başına PPL= 15.032  bit/token=3.9100  bayt başına bit=3.6210
  karakter |V|= 195 n=3: token sayısı=60000  token başına PPL=  9.970  bit/token=3.3176  bayt başına bit=3.0724
  bayt     |V|= 256 n=2: token sayısı=64788  token başına PPL= 12.818  bit/token=3.6801  bayt başına bit=3.6801
  bayt     |V|= 256 n=3: token sayısı=64788  token başına PPL=  8.911  bit/token=3.1556  bayt başına bit=3.1556

=== 7. Bigram = tek katmanlı sinir ağı, gradyan inişi ===
bigram çifti N = 892314; sayım çözümünün eğitim NLL'i = 2.448469
en sık bağlam ' ' payı n_u/N = 0.1526; güvenli adım sınırı 2/(0.5*max n_u/N) = 26.2
W = 0: çift kaybı = 4.174387, sayım kaybı = 4.174387, ln|V| = 4.174387
  adım      1: kayıp = 4.174387  fark (kayıp - sayım NLL) = 1.726e+00
  adım     10: kayıp = 3.479983  fark (kayıp - sayım NLL) = 1.032e+00
  adım    100: kayıp = 2.688695  fark (kayıp - sayım NLL) = 2.402e-01
  adım   1000: kayıp = 2.482788  fark (kayıp - sayım NLL) = 3.432e-02
  adım  10000: kayıp = 2.452265  fark (kayıp - sayım NLL) = 3.797e-03
  adım  50000: kayıp = 2.449235  fark (kayıp - sayım NLL) = 7.665e-04
son kayıp (sayım) = 2.449235, (çift, one-hot) = 2.449235, fark = 4.4e-16
kayıp farkı = 7.665e-04; sum_u (n_u/N) KL(P_mle_u || P_nn_u) = 7.665e-04
sık bağlamlar (n_u >= 1000, 52 satır): en büyük |P_nn - P_mle| = 8.21e-04
bütün satırlar: en büyük |P_nn - P_mle| = 9.55e-01; gradyan normu = 2.76e-05
ölçüt: kayıp farkı < 1e-3 -> True; sık satır farkı < 1e-2 -> True
sinir ağı bigram test PPL = 12.2896

=== 8. Gömme + MLP dil modeli (Bengio tarzı), bağlam 5 karakter ===
parametre = 38481, adım = 8000, batch = 256, süre = 49.3 s
MLP eğitim PPL (ilk 200k) = 5.1227, geliştirme PPL = 5.8116, test PPL = 6.7116
aynı bağlam: 6-gram Kneser-Ney test PPL = 5.5591, tablo girdisi (farklı 6-gram) = 245344
  bağlam  5: MLP parametresi =   38481   olası (b+1)-gram |V|^(b+1) = 7.54e+10
  bağlam 10: MLP parametresi =   58961   olası (b+1)-gram |V|^(b+1) = 8.75e+19
  bağlam 20: MLP parametresi =   99921   olası (b+1)-gram |V|^(b+1) = 1.18e+38

PNG: 0001_seyreklik_ve_ppl.png 0001_noral_bigram.png; toplam süre 149 s
```

**Okuma.**

- **1. bölüm:** elle örneğin bütün ara sonuçları birebir çıkar. Beş yöntemin de satır toplamları 1'dir.
- **3. bölüm:** düzgün model PPL = 65,0000 = |𝒱| (Bölüm 10). MLE bigram 461, trigram 3511 test konumunda sıfır verir. Trigram yöntemlerinin test PPL'leri 8,54-8,73 aralığındadır; karakter düzeyinde (küçük sözlük, yoğun sayım) yöntemler arası fark küçüktür. *k* geliştirmede 0,1 seçildi; testte *k* = 1 biraz daha iyi çıktı (8,56'ya karşı 8,70): geliştirme ve test kümeleri metnin farklı bölümlerinden gelir. Kneser-Ney'in *d* = 0,75'i ayarlanmadı. Toplam denetimleri 10⁻¹⁶ düzeyindedir; stupid backoff toplamları 1 değildir.
- **4. bölüm:** Şekil 3. Doluluk *n* = 6'da 3,25×10⁻⁶. En iyi test PPL'i Kneser-Ney 6-gram'dadır (5,559).
- **5. bölüm:** bigram metni harf düzeyinde İngilizceye benzer ama kelimeler kurulmaz. Trigram kelime parçaları ve oyun metni biçimini (büyük harfli konuşmacı adı, iki nokta, satır sonu) yakalar.
- **6. bölüm:** Türkçe testte bayt/karakter 1,0798. Token PPL bayt modelini, bayt başına bit karakter modelini iyi gösterir (Bölüm 11). Doğru ölçü bayt başına bittir.
- **7. bölüm:** *W* = 0'da kayıp ln 65 = 4,174387. 50 000 adım sonra kayıp farkı 7,665×10⁻⁴ (eşik 10⁻³) ve ağırlıklı KL ile aynı sayı. Sık satırlarda en büyük fark 8,2×10⁻⁴ (eşik 10⁻²). Test PPL'i 12,29: Laplace bigram'a (12,22) yakın.
- **8. bölüm:** MLP 38 481 parametreyle 6,712 test PPL'i verir; Kneser-Ney 6-gram 5,559. Geliştirme kümesinde MLP 5,81'dir; test kümesi daha zordur.

![n-gram tablo büyümesi, görülmemiş n-gram oranı ve eğitim-test perplexity'si](gorsel/k1-sek-04.png)

*Şekil 3. Sol: olası *n*-gram sayısı 65ⁿ (kesikli) ile eğitimde görülen farklı *n*-gram sayısı (turuncu), log ölçek; kırmızı noktalı eğri (sağ eksen) test konumlarında görülmemiş *n*-gram yüzdesi. Sağ: eğitim PPL'i (MLE) sürekli düşer; test PPL'i add-k ile *n* = 4'ten sonra yükselir, Kneser-Ney ile düzleşir.*

![Sinir ağı bigram eğitiminde kayıp farkı ve olasılıkların sayım çözümüyle karşılaştırması](gorsel/k1-sek-05.png)

*Şekil 4. Sol: gradyan inişinde kayıp ile sayım çözümü NLL'i arasındaki fark (log-log). Fark Bölüm 14'teki ağırlıklı KL'dir; geç adımlarda kabaca 1/*t* ile azalır. Sağ: 50 000 adım sonra her görülen (*u*, *w*) için ağın olasılığı (dikey) ile sayım oranı (yatay); renk bağlam sıklığı. Sık bağlamlar köşegen üstündedir. Köşegenden uzak birkaç koyu nokta, eğitimde 1-3 kez görülen bağlamlardır ("$" ve "&").*

### Sık yapılan hatalar

**Hata 1: Farklı tokenizer'lı modelleri token perplexity'siyle karşılaştırmak.** Belirti: bayt düzeyi model "daha iyi" görünür. Neden: token sayısı ve sözlük farklıdır; kodda bayt trigram'ı 8,911 token PPL'i ile karakter trigram'ını (9,970) geçer ama bayt başına bitte kaybeder (3,1556'ya karşı 3,0724). Düzeltme: aynı metnin toplam bitini UTF-8 bayt sayısına böl (BPB) ya da aynı tokenizer'ı kullan.

**Hata 2: Perplexity'yi batch PPL'lerinin ortalaması olarak hesaplamak.** Belirti: aynı model farklı batch boyutunda farklı PPL verir. Neden: exp doğrusal değildir; `(1/B) Σ_b e^(L_b) ≥ e^((1/B)Σ_bL_b)` (Jensen). Düzeltme: önce bütün token'ların toplam NLL'ini topla, toplam token sayısına böl, sonra bir kez exp al. Taban karışırsa (`2^(L_nat)`) sonuç da yanlıştır: `e^(L_nat) = 2^(L_bit)`.

**Hata 3: Yumuşatmada paydayı düzeltmemek.** Belirti: olasılıklar 1'den fazla toplanır, perplexity yapay olarak düşük çıkar. Neden: paya *k* eklenip paydaya k|𝒱| eklenmezse dağılım normalize değildir. Aynı hata stupid backoff skorunu olasılık gibi kullanınca da olur (kodda toplam 1,0288). Düzeltme: her yeni modelde birkaç bağlam için `Σ_w p(w | u) = 1` denetimi yap.

**Hata 4: Hiperparametreyi test kümesinde seçmek.** Belirti: raporlanan PPL yeni veride tekrarlanmaz. Neden: *k*, *λ* ya da *d* testte seçilirse test kümesi eğitime sızar (SLP3 §3.3: model test kümesini bilmeden kurulmalı). Düzeltme: üç parça kullan; seçimi geliştirmede yap, testi bir kez ölç.

**Hata 5: N'yi yanlış saymak.** Belirti: kısa cümlelerde PPL tutarsız. Neden: başlangıç simgesi tahmin edilmez ama *N*'ye eklenir, ya da bitiş simgesi tahmin edilir ama sayılmaz. Düzeltme: *N* = tahmin edilen token sayısı; bitiş dahil, başlangıç hariç (SLP3 §3.3, dipnot 2). Belgeleri art arda eklerken sınır simgesini her belge arasına koy.

**Hata 6: Sinir ağı bigram'ının tam olarak sayım çözümüne ulaşmasını beklemek.** Belirti: |*P*ₙₙ − *p̂*| bazı satırlarda büyük kalır. Neden: sıfır sayımlı hücreler −∞ logit ister; seyrek satırların etkin adımı *ηn*ᵤ/*N*'dir. Düzeltme: yakınsamayı ağırlıklı KL (kayıp farkı) ve sık satırlarla ölç; ya da *W*'ye küçük L2 cezası ekleyip yumuşatılmış hedefe yakınsat.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Zincir kuralı `p(x_(1:T)) = ∏_t p(x_t | x_(<t))` hangi varsayımla geçerlidir?

a) Token'lar birbirinden bağımsızsa

b) Dizi durağan bir Markov zinciriyse

c) Hiçbir varsayım gerekmez; koşullu olasılığın tanımından çıkar

d) Sözlük sonlu ve sabit ise

**Soru 2.** Bağlam "q"dan sonra eğitimde "u" 48 kez, "a" 2 kez geldi; |𝒱| = 27. Laplace ile *p*(u | q) kaçtır?

a) 48/50 = 0,96

b) 49/77 ≈ 0,636

c) 49/51 ≈ 0,961

d) 48/77 ≈ 0,623

**Soru 3.** Bir modelin test kümesindeki ortalama NLL'i 1,5 bit/token'dır. Perplexity'si kaçtır?

a) `e^(1,5) ≈ 4,48`

b) 1,5·ln 2 ≈ 1,04

c) `10^(1,5) ≈ 31,6`

d) `2^(1,5) ≈ 2,83`

**Soru 4.** 256 token'lık sözlüğü olan bir model test kümesinde PPL = 300 veriyor. Ne söylenebilir?

a) Düzgün dağılımdan (PPL = 256) daha kötü tahmin ediyor

b) Sözlük 300'den küçük olduğu için hesap kesin yanlıştır

c) Model iyi; PPL sözlükten bağımsızdır

d) Model ezber yapmıştır; eğitim PPL'i de 300'dür

**Soru 5.** Bigram sinir ağında ∂*L*/∂*W*ᵤᵥ = (*n*ᵤ/*N*)(*q*ᵤ(*v*) − *p̂*(*v* | *u*)). Eğitimde yalnız 1 kez görülen bağlam *u*'nun satırı için hangisi doğrudur?

a) Gradyanı sıfırdır; satır hiç değişmez

b) Satır diğerlerinden hızlı öğrenir, çünkü hedefi tek bir one-hot'tur

c) Etkin adımı *η*/*N*'dir; çok yavaş yakınsar ve kayıp farkına katkısı küçüktür

d) Gradyanı *η*'dan bağımsız olarak hemen sayım çözümüne atlar

### Kendin yap

1. **Kaynağa bakmadan yaz.** Kelime düzeyinde bigram modeli kur: SLP3'ün üç cümlelik derlemi "<s> I am Sam </s>", "<s> Sam I am </s>", "<s> I do not like green eggs and ham </s>". *P*(I | <s>), *P*(am | I), *P*(</s> | Sam) değerlerini hesapla; sonra "<s> I am Sam </s>" cümlesinin perplexity'sini bul. **Cevap:** Sayımlar: *c*(<s>) = 3, "<s> I" 2 → 2/3. *c*(I) = 3, "I am" 2 → 2/3. *c*(Sam) = 2, "Sam </s>" 1 → 1/2. "am Sam": *c*(am) = 2, 1 → 1/2. Cümle: 2/3·2/3·1/2·1/2 = 1/9. *N* = 4 (I, am, Sam, </s>): `PPL = 9^(1/4) = √3 ≈ 1,732`. Bu değerler SLP3 §3.1.2'deki hesap listesiyle aynıdır (0,67; 0,67; 0,5).
2. **Bozup ölç.** Kodun 3. bölümünde Kneser-Ney indirimini *d* ∈ {0,25; 0,5; 0,75; 0,9} için geliştirme kümesinde ölç ve en iyisini testte raporla. Sonra `KneserNey` içinde alt mertebeleri devam sayımı yerine ham sayımla kur (mutlak indirimli ara değerleme). Test PPL'i nasıl değişir? **Cevap:** Ne beklenir: karakter düzeyinde *d* arttıkça seyrek bağlamlarda alt mertebeye daha çok kütle gider; trigram için en iyi *d* genellikle 0,75 civarında ya da biraz üstündedir. Ham sayımlı alt mertebeyle fark karakter düzeyinde küçüktür, çünkü 65 karakterin hepsi çok sayıda farklı bağlamda geçer: devam olasılığı ile unigram olasılığı birbirine yakındır. Kelime düzeyinde ("Francisco" türü kelimelerde) fark büyür. Ölçtüğün sayıları geliştirme ve test için ayrı tabloda yaz.
3. **Medium yazısı.** Başlık: "Bir dil modeli neden 'sayıp bölmek'le başlar: n-gram'dan sinir ağına". Üç şekil fikri: (1) Şekil 1 gibi zincir kuralı ve Markov penceresi, (2) Şekil 3'ün sol paneli: 65ⁿ ile görülen n-gram sayısının ayrılışı, (3) bayt ve karakter modelinin token PPL'i ile bayt başına bitinin ters sıralandığı iki çubuklu grafik. **Cevap:** Yazının iskeleti: (a) zincir kuralı kesindir, Markov varsayımı yaklaşımdır; (b) MLE = sayım oranı, Lagrange ile tek satırda; (c) sıfır olasılık ve yumuşatma, Şekil 2 gibi üç çubuklu karşılaştırma; (d) perplexity'nin |𝒱| tavanı ve "başlangıç kaybı ln|𝒱|" denetimi; (e) BPB ile adil karşılaştırma; (f) bigram'ın sinir ağı olarak yeniden doğması ve gömme ile genelleme. Her bölüme kodun bir çıktı satırını koy.

## Konu 2: BPE tokenizasyonu sıfırdan

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 ([Ders 0001](0001-dil-modelleme-ve-n-gram.html)): Düzgün dağılımlı bir dil modelinin perplexity'si nedir? Token başına kaybı nedir?

**Soru 2.** Soru 2 ([Aşama 1, Ders 0006](../../asama-1/lessons/0006-bilgi-kurami-entropi-kl.html)): Bir kayıp nat cinsinden verilmiş. Bit cinsine nasıl çevrilir?

**Soru 3.** Soru 3 ([Ders 0001](0001-dil-modelleme-ve-n-gram.html)): İki model farklı tokenizer kullanıyor. Token başına perplexity'leri neden doğrudan karşılaştırılamaz?

### Neden gerekli

Sinir ağı (neural network) metni okuyamaz; yalnız sayı okur. Metni bir tamsayı dizisine çeviren adıma tokenizasyon (tokenization) denir. Her tamsayı bir token'dır. Bütün token'ların kümesi sözlüktür (vocabulary), 𝒱 ile gösterilir.

Tokenizer modelden önce ve modelden bağımsız eğitilir. Ama modelin her şeyini etkiler:

- **Hesap maliyeti.** Aynı metin ne kadar az token'a sığarsa model o kadar az adım işler. Dikkat katmanının maliyeti dizi uzunluğu *T*'nin karesiyle büyür (Ders 0003).
- **Parametre sayısı.** Gömme tablosunun her satırı bir token'dır: |𝒱|· d parametre.
- **Neyi görebildiği.** " strawberry" GPT-2'de tek token'dır. Model harfleri görmez. "Kaç tane r var?" sorusundaki hatanın bir kaynağı budur.
- **Dil adaleti.** İngilizce ağırlıklı bir tokenizer aynı içeriği Türkçede 2,2 kat daha çok token'la yazar (kodun 8. bölümü). Türkçe kullanıcı aynı iş için daha uzun bağlam ve daha çok hesap öder.

Bayt çifti kodlaması (byte pair encoding, BPE) bugün en yaygın yöntemdir. GPT-2, GPT-3, GPT-4 ve LLaMA ailesi BPE türevleri kullanır. Bu derste onu sıfırdan yazıyoruz. Ders 0008'deki GPT bu dosyadaki tokenizer'la eğitilecek.

### Sezgi

Üç seçenek düşün:

1. **Karakter token'ı.** Sözlük küçüktür (İngilizce metinde 65 karakter). Her kelime yazılabilir. Ama dizi çok uzundur: her harf bir adım. Model "the" kelimesini her seferinde üç parçadan kurmak zorundadır.
2. **Kelime token'ı.** Dizi kısadır. Ama sözlük çok büyür ve hiç bitmez. Eğitimde görülmeyen kelime gelince model ne yapacağını bilemez: bilinmeyen kelime (out-of-vocabulary, OOV). Türkçede bir kökten yüzlerce ekli biçim türer; sorun daha büyüktür.
3. **Alt kelime (subword) token'ı.** Sık dizgiler tek token olur ("the", " brother"), seyrek kelimeler parçalara bölünür (" af", "f", "ab", "il", "ity"). Sözlük sabit bir boyutta kalır, dizi orta uzunluktadır, bilinmeyen kelime yoktur.

BPE alt kelimeleri veriden öğrenir. Fikir basit bir sıkıştırma fikridir: metinde en sık yan yana gelen iki sembolü bul, onları yeni bir sembolle değiştir, tekrarla. Her tekrar sözlüğe bir token ekler ve metni kısaltır. İstenen sözlük boyutuna ulaşınca dur.

Şekil 1 bütün hattı gösterir. Metin önce kurallı ifadeyle parçalara bölünür. Her parça UTF-8 baytlarına çevrilir. Öğrenilmiş birleşmeler sırayla uygulanır. Kod çözme (decode) ters yoldan gider: her id'nin baytlarını uç uca ekle, UTF-8 olarak çöz.

![Tokenizasyon hattı: encode ve decode](gorsel/k2-sek-01.png)

*Şekil 1. Bayt düzeyi BPE hattı, elle örneğin dört birleşmesiyle. Üst sıra kodlama (encode): metin kurallı ifadeyle parçalara bölünür, her parça UTF-8 baytlarına çevrilir, birleşmeler rütbe sırasıyla uygulanır. Alt ok kod çözme (decode): id'lerin baytları uç uca eklenir ve bir kez UTF-8 olarak çözülür. ␣ boşluk karakteridir.*

### Matematik: adım adım

**Gösterim.** *s*: metin (Unicode karakter dizisi). *B*(*s*) = (*b*₁, …, *b*ₙ): *s*'nin UTF-8 bayt dizisi, *b*ᵢ ∈ {0, …, 255}; *n* = |*B*(*s*)| bayt sayısı. 𝒱: sözlük; her token v ∈ 𝒱 bir bayt dizisine karşılık gelir, bu diziyi *β*(*v*) ile yazıyoruz. `enc(s) = (v_1, …, v_T)`: token dizisi, *T* token sayısı. *K*: birleşme sayısı. Dizilerin uç uca eklenmesi ‖ ile gösterilir.

#### 1. Tokenizer'ın tanımı ve kayıpsızlık koşulu

Tokenizer iki fonksiyondur:

![Formül: \mathrm{enc}: \text{metin} \to \mathcal{V}^{*}, \qquad \mathrm{dec}: \mathcal{V}^{*} \to \text{metin}, \qquad \mathrm{dec}(v_1,\dots,v_T) = \mathrm{UTF8}^{-1}\big(\beta(v_1)\Vert\cdots\Vert\beta(v_T)\big).](gorsel/k2-form-01.png)

`𝒱^*`, 𝒱'deki token'lardan kurulan bütün sonlu dizilerin kümesidir. İstenen koşul kayıpsızlıktır: her *s* için dec(enc(*s*)) = *s*. GPT-2 raporu bunu "her Unicode dizgesine olasılık verebilmek" diye ifade eder (GPT-2 §2.2). Küçük harfe çevirme ya da bilinmeyen kelimeyi `<unk>` ile değiştirme bu koşulu bozar: bilgi kaybolur.

Ters yön genelde doğru değildir. enc(dec(*v*)) = *v* her *v* için sağlanmaz. Aynı metni veren birçok token dizisi vardır. Örnek: [" k", "alan"] ve [" k", "al", "an"] ikisi de " kalan" metnine çözülür. enc bunlardan birini, kurallı (canonical) olanı seçer. Model eğitimde yalnız kurallı dizileri görür.

#### 2. Üç düzeyin karşılaştırması

Üç ölçü tanımlıyoruz: sözlük boyutu |𝒱|, dizi uzunluğu *T* ve bilinmeyen birim oranı. Sayılar TinyShakespeare'in son %10'undan ölçüldü; sözlük ilk %90'dan kuruldu (kodun 4. bölümü).

![Tablo](gorsel/k2-tab-01.png)

**Kelime düzeyi neden hep bilinmeyen üretir?** Kelime sıklıkları ağır kuyrukludur. Eğitim kümesinde 12 569 farklı kelimenin 5753'ü (%45,8) yalnız bir kez geçer. Bir kez geçen kelimelerin bu kadar çok olması, yeni metinde ilk kez görülecek kelimelerin de çok olacağını gösterir. Sözlüğü büyütmek sorunu küçültür ama yok etmez. Ayrıca her yeni kelime ayrı bir gömme satırı ister.

**Karakter düzeyi neden pahalıdır?** *T* en büyük değerindedir: 111 540 adım. BPE aynı metni 49 420 adımda, kelime düzeyi 26 844 adımda yazar. Dikkat maliyeti *T*² ile büyüdüğü için karakter düzeyi BPE'ye göre (111 540/49 420)² ≈ 5,1 kat daha çok dikkat hesabı ister.

**Alt kelime iki ucun arasındadır.** Sözlük sabit (1024), dizi orta uzunlukta (karakterin %44'ü), bilinmeyen yok. GPT-2 raporu bunu "sık diziler için kelime düzeyi, seyrek diziler için karakter düzeyi girdisi arasında ara değerleme" diye özetler (GPT-2 §2.2).

#### 3. Unicode kod noktası ve UTF-8 kodlaması

Unicode her karaktere bir tamsayı verir: kod noktası (code point). Aralık `U+0000`–`U+10FFFF`'tir, yani 0 ile 1 114 111 arası (SLP3 §2.3.1). `U+D800`–`U+DFFF` aralığı (2048 değer) vekil (surrogate) olarak ayrılmıştır; tek başına karakter değildir. Geriye 1 114 112 − 2048 = 1 112 064 geçerli değer kalır.

Kod noktası soyut bir sayıdır. Dosyaya yazmak için bir kodlama gerekir. UTF-8 değişken uzunluklu bir kodlamadır: bir kod noktası 1, 2, 3 ya da 4 bayt olur (SLP3 §2.3.2, Şekil 2.5):

![Tablo](gorsel/k2-tab-02.png)

**Her satırdaki kod noktası sayısı.** Kod (2. bölüm) bütün geçerli değerleri sayar. Aynı sayıları elle türetelim:

![Türetme kartı: 3. Unicode kod noktası ve UTF-8 kodlaması](gorsel/k2-tur-01.png)

*Türetme kartı: Unicode kod noktası ve UTF-8 kodlaması (adımlar numaralı).*

**Önerme 1 (UTF-8 tek türlü çözülür).** Geçerli bir UTF-8 bayt dizisi tek bir karakter dizisine çözülür.

![Türetme kartı: 3. Unicode kod noktası ve UTF-8 kodlaması](gorsel/k2-tur-02.png)

*Türetme kartı: Unicode kod noktası ve UTF-8 kodlaması (adımlar numaralı).*

**Geçersiz diziler vardır.** Her bayt dizisi geçerli UTF-8 değildir. Üç örnek: tek başına `C5` (2 baytlık karakterin ilk baytı, devamı yok); `9F` ile başlayan dizi (devam baytıyla başlıyor); `C0 80` (0'ı gereksiz uzun yazar, kural dışı). Bölüm 7'de bunun BPE'deki sonucunu göreceğiz.

![ş harfinin UTF-8 kodlaması](gorsel/k2-sek-02.png)

*Şekil 2. "ş" (`U+015F`) UTF-8'de iki bayttır. 11 yük biti beşli (mavi, yyyyy) ve altılı (yeşil, xxxxxx) bölünür; turuncu bitler önektir (SLP3 Şekil 2.5). Önekler baytın türünü söyler: `110` başlangıç, `10` devam. Bu yüzden yalnız `C5` içeren bir token dizisi geçersizdir.*

#### 4. Bayt alfabesi ve bilinmeyen token'ın ortadan kalkması

BPE'yi kod noktaları üzerinde çalıştırırsak temel sözlük bütün Unicode'u kapsamalıdır. GPT-2 raporu bunun 130 000'in üstünde bir temel sözlük demek olduğunu söyler. Oysa BPE ile genelde 32 000–64 000 token'lık sözlük kullanılır (GPT-2 §2.2). Temel sözlüğü küçültmek için ya seyrek karakterleri atarız (bilinmeyen token geri gelir) ya da baytlara ineriz.

**Önerme 2 (bayt düzeyi BPE'de bilinmeyen token yoktur).** Temel sözlük 256 baytın hepsini içeriyorsa her metin kodlanabilir.

![Türetme kartı: 4. Bayt alfabesi ve bilinmeyen token'ın ortadan kalkması](gorsel/k2-tur-03.png)

*Türetme kartı: Bayt alfabesi ve bilinmeyen token'ın ortadan kalkması (adımlar numaralı).*

Bedel: Türkçe "ş" iki bayttır, Çince bir karakter üç bayttır. BPE önce bu çok baytlı dizileri yeniden keşfetmelidir (SLP3 §2.4.3). Kodun 8. bölümü GPT-2'nin " Ç" dizisini bölüp " \xc3" ve "\x87" diye iki ayrı token'a ayırdığını gösterir: bir karakter iki token'a dağılmıştır.

#### 5. BPE eğitimi

Algoritma Gage'in (1994) veri sıkıştırma yönteminden gelir. Sennrich ve ark. onu kelime bölmeye uyarladı (Sennrich §3.2, Algoritma 1). Biz bayt düzeyi sürümü yazıyoruz.

**Girdi.** Eğitim metni ve istenen sözlük boyutu |𝒱|. Metin önce ön bölmeyle (Bölüm 8) parçalara ayrılır. Aynı parça birçok kez geçebilir. Parçaların kümesine *W*, *w* parçasının sıklığına *f*(*w*) diyelim. Her parça başta bayt dizisidir: *w* = (*w*₁, …, *w*ₘ).

**İkili sayımı (pair counting).** (*x*, *y*) ikilisinin sayısı, bütün parçalardaki yan yana (*x*, *y*) konumlarının sıklıkla ağırlıklı toplamıdır:

![Formül: c(x, y) = \sum_{w \in W} f(w)\,\big|\{\,i : w_i = x,\ w_{i+1} = y\,\}\big|.](gorsel/k2-form-02.png)

Parça sınırını aşan ikili sayılmaz. Sennrich bunu verimlilik için yapar ve algoritmayı "sıklıkla ağırlıklı sözlük" üzerinde çalıştırır (Sennrich §3.2). Aynı parça bir kez tutulur, sıklığıyla çarpılır.

**Bir birleşme adımı.** *k* = 1, 2, …, *K* için (K = |𝒱| − 256):

![Türetme kartı: 5. BPE eğitimi](gorsel/k2-tur-04.png)

*Türetme kartı: BPE eğitimi (adımlar numaralı).*

**Sözlük boyutu.** Her adım tam bir token ekler: |𝒱| = 256 + K. Sennrich'in ifadesiyle son sözlük boyutu, başlangıç sözlüğü artı birleşme sayısıdır ve birleşme sayısı algoritmanın tek hiperparametresidir (Sennrich §3.2). Özel token'lar (Bölüm 9) buna ayrıca eklenir.

**Çıktı.** Sıralı birleşme kuralları listesi `((x_1, y_1) → z_1, …, (x_K, y_K) → z_K)`. Kuralın listedeki yeri onun rütbesidir (rank). Bizim kodda rütbe yeni id'nin kendisidir: küçük id, önce öğrenilmiş kural demektir.

**Önerme 3 (birleşme baytları korur).** Bir birleşmeden önce ve sonra her parçanın bayt açılımı aynıdır.

![Türetme kartı: 5. BPE eğitimi](gorsel/k2-tur-05.png)

*Türetme kartı: BPE eğitimi (adımlar numaralı).*

**Önerme 4 (her birleşme diziyi tam olarak değiştirilen konum sayısı kadar kısaltır).** *r*ₖ bütün metinde yapılan değiştirme sayısı olsun. Toplam token sayısı *N* ise birleşmeden sonra *N* − *r*ₖ olur. Ayrıca *x*ₖ ≠ *y*ₖ ise *r*ₖ = *c*(*x*ₖ, *y*ₖ); *x*ₖ = *y*ₖ ise *r*ₖ ≤ *c*(*x*ₖ, *y*ₖ).

![Türetme kartı: 5. BPE eğitimi](gorsel/k2-tur-06.png)

*Türetme kartı: BPE eğitimi (adımlar numaralı).*

**Sonuç.** *x* ≠ *y* durumunda en sık ikiliyi seçmek, o adımda diziyi en çok kısaltan seçimdir. BPE açgözlü (greedy) bir sıkıştırıcıdır. Her adım yerel olarak en iyidir; *K* adımın toplamı genelde en iyi değildir. GPT-2 raporu da "açgözlü, sıklığa dayalı sezgisel yöntem" der (GPT-2 §2.2).

> **Sonuç: BPE eğitimi.** Say, en sık ikiliyi seç, değiştir, kuralı listeye ekle; *K* kez. |𝒱| = 256 + K. Her adım baytları korur ve metni *r*ₖ token kısaltır.

**Hesap karmaşıklığı.** *U* farklı parça, ortalama parça uzunluğu *m̄* olsun. Saf yöntem her adımda bütün parçaları tarar: adım başına *O*(*Um̄*), toplam *O*(*KUm̄*). Sıklıkla ağırlıklandırma *U*'yu metin uzunluğundan çok küçük yapar: Shakespeare'in 1 milyon karakteri yerine yaklaşık 14 000 farklı parça (toplam 267 000 parça) taranır. Sennrich uygulamada ikilileri dizinleyip artımlı güncellediğini belirtir (Sennrich §3.2, Algoritma 1'in altı). Kodumuz saf yöntemi kullanır: 768 birleşme yaklaşık 20 saniye.

#### 6. Eğitim ve kodlama ayrı işlerdir

Eğitim kuralları öğrenir. Kodlama (encode) öğrenilmiş kuralları yeni metne uygular. Kodlamada yeni metnin sıklıkları hiç kullanılmaz; yalnız eğitimdeki sıra kullanılır (SLP3 §2.4.2). Sennrich test anını şöyle tarif eder: kelimeyi karakterlere böl, sonra öğrenilmiş işlemleri uygula (Sennrich §3.2).

**Tarif A (sıralı kurallar).** *k* = 1, …, *K* için (*x*ₖ, *y*ₖ) → *z*ₖ kuralını bütün diziye uygula.

**Tarif B (en küçük rütbe).** Dizide bulunan ikililer arasından rütbesi en küçük olanı bul; bütün geçişlerini değiştir; uygulanabilir kural kalmayana kadar tekrarla. Tarif B hızlıdır: kuralların çoğu bir parçada hiç bulunmaz ve atlanır.

**Önerme 5 (A ve B aynı diziyi verir).**

![Türetme kartı: 6. Eğitim ve kodlama ayrı işlerdir](gorsel/k2-tur-07.png)

*Türetme kartı: Eğitim ve kodlama ayrı işlerdir (adımlar numaralı).*

Kodun 1. bölümü bu eşitliği elle örnekte ölçer (`sirali_kodla` = `encode`). 7. bölüm Tarif B'nin `tiktoken` ile 338 025 token boyunca birebir aynı sonucu verdiğini gösterir.

**Sıra neden önemli?** Kurallar farklı sırada uygulanırsa sonuç değişir. Elle örnekte " kalan" doğru sırayla [" k", "alan"] olur; ters sırayla [" k", "al", "an"]. İkisi de aynı metne çözülür. Ama model eğitimde " kalan"ı hep [" k", "alan"] olarak gördü. Ters sırayla kodlanmış girdi, modelin hiç görmediği bir token dizisidir. Bu, eğitim ve kullanım arasında dağılım kaymasıdır.

> **Sonuç: kodlama.** Kuralları eğitim sırasıyla uygula (ya da her adımda en küçük rütbeli ikiliyi birleştir; ikisi eşdeğerdir). Kodlama metnin kendi sıklıklarına bakmaz.

#### 7. Kod çözme ve geçersiz UTF-8

Kod çözme iki adımdır: `β(v_1)‖⋯‖β(v_T)` bayt dizisini kur; sonra UTF-8 olarak çöz.

**Önerme 6 (kayıpsızlık).** Ön bölme metni atlamasız (hiçbir karakteri dışarıda bırakmadan) ve örtüşmesiz parçalara ayırıyorsa dec(enc(*s*)) = *s*.

![Türetme kartı: 7. Kod çözme ve geçersiz UTF-8](gorsel/k2-tur-08.png)

*Türetme kartı: Kod çözme ve geçersiz UTF-8 (adımlar numaralı).*

**Ama her token dizisi geçerli değildir.** Model üretim yaparken herhangi bir id dizisi seçebilir. Örnek: "ş" baytları `C5 9F`'tir. Model yalnız `C5` token'ını üretip durursa bayt dizisi yarım kalır. Ayrıca bir token tek başına geçersiz olabilir: 1024'lük sözlüğümüzde 128 token (`0x80`–`0xFF` tek baytları) tek başına UTF-8 değildir. SLP3 de BPE'nin karakter sınırını aşan geçersiz diziler öğrenebileceğini belirtir (SLP3 §2.4.3).

İki seçenek vardır:

- `errors="strict"`: hata fırlatır. Üretim döngüsünü durdurabilir.
- `errors="replace"`: geçersiz baytın yerine U+FFFD (`�`) koyar. GPT-2'nin özgün kodu ve bizim `decode` bunu kullanır.

Akış (streaming) sırasında metni token token basan bir arayüz, bayt dizisi geçerli bir karakterle bitene kadar baytları tamponda tutmalıdır. Yoksa ekranda geçici `�` görünür.

#### 8. Ön bölme: kurallı ifade ve neden gerekli

Ön bölmesiz BPE bütün metni tek dizi sayar. GPT-2 raporu sorunu şöyle anlatır: "dog" kelimesi "dog.", "dog!", "dog?" gibi birçok biçimde geçer; BPE bunların her birine ayrı token harcar. Sınırlı sözlük ve model kapasitesi kötü dağıtılır. Çözüm: BPE'nin farklı karakter sınıflarını birleştirmesini engellemek, boşluk için istisna yapmak (GPT-2 §2.2).

GPT-2 bunu bir kurallı ifadeyle (regular expression) yapar. Ön bölme (pre-tokenization) metni parçalara ayırır; BPE yalnız parça içinde birleştirir. Desen (alternatifler soldan sağa denenir):

```
's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
```

1. `'s|'t|'re|'ve|'m|'ll|'d`: İngilizce kısaltma ekleri ayrı parça olur ("they're" → "they", "'re").
2. ` ?\p{L}+`: isteğe bağlı bir boşluk ve ardından harfler (`\p{L}`: Unicode harf sınıfı; "ş", "ğ", "語" da harftir).
3. ` ?\p{N}+`: isteğe bağlı boşluk ve rakamlar.
4. ` ?[^\s\p{L}\p{N}]+`: isteğe bağlı boşluk ve harf, rakam, boşluk olmayan karakterler (noktalama, simge).
5. `\s+(?!\S)`: ardından boşluk olmayan bir karakter gelmeyen boşluk koşusu. Etki: birden çok boşluğun son boşluğu bırakılır; o boşluk sonraki kelimeye yapışır.
6. `\s+`: kalan boşluk (ör. tek satır sonu).

Örnek: `"  çift"` → `[" ", " çift"]`. Boşluğun kelimeye yapışması GPT-2'nin "boşluk istisnası"dır. Sonuç: " the" ile "the" farklı token'lardır (Bölüm 12).

**Önerme 7 (desen metni atlamasız böler).** `findall` eşleşmeyen karakteri sessizce atlar. Atlama olmadığını göstermeliyiz.

![Türetme kartı: 8. Ön bölme: kurallı ifade ve neden gerekli](gorsel/k2-tur-09.png)

*Türetme kartı: Ön bölme: kurallı ifade ve neden gerekli (adımlar numaralı).*

**Ölçülen etki.** Kodun 6. bölümü aynı 100 000 karakterde 300 birleşmeyi iki kez öğrenir. Ön bölmesiz sözlükte 39 token harf ile noktalamayı karıştırır ("US:\n", "s, ", "e, ") ve 14 token kelime sınırını aşar (".\n\nCO"). Bunlar karakter adlarının ve satır sonlarının tekrarından doğar; dilin birimleri değildir. GPT-2 deseniyle kelime sınırını aşan token sayısı 0'dır; karışık 4 token da desenin bilerek ayırdığı kısaltmalardır ("'s", "'d", "'ll", "'t").

**Sennrich ile fark.** Sennrich kelime sonu sembolü `·` (`</w>`) ekler; böylece "er·" kelime sonu, "er" kelime içi olur (Sennrich §3.2, Şekil 1). GPT-2'de bu rolü baştaki boşluk görür: " er" kelime başı, "er" kelime içi.

#### 9. Özel token'lar

Özel token (special token) metinden gelmeyen, yapısal bir işarettir. GPT-2'de tek özel token vardır: `<|endoftext|>`, id 50 256. Belgeleri birbirinden ayırır. Sohbet modellerinde rol işaretleri, dolgu (padding) token'ı da özel token'dır.

![Türetme kartı: 9. Özel token'lar](gorsel/k2-tur-10.png)

*Türetme kartı: Özel token'lar (adımlar numaralı).*

#### 10. Sözlük boyutu, gömme tablosu ve sıkıştırma oranı

**Gömme tablosu.** Her token bir *d* boyutlu vektördür. Giriş tablosu `E ∈ ℝ^(|𝒱|× d)`: |𝒱| d parametre. Çıkış katmanı (logit) da d×|𝒱|'dir; bağlanmamışsa (weight tying, Ders 0007) bir o kadar daha.

- Bizim sözlük, *d* = 384: 1024·384 = 393 216 parametre.
- GPT-2 küçük, *d* = 768: 50 257·768 = 38 597 376 parametre. GPT-2 raporu en küçük modeli 117M parametre diye verir (Tablo 2); gömme tablosu bunun yaklaşık üçte biridir.

**Seçimin iki yüzü.**

- |𝒱| büyürse *T* kısalır. Aynı bağlam penceresine daha çok metin sığar. Dikkatin *T*² maliyeti düşer.
- |𝒱| büyürse gömme ve çıkış katmanı büyür. Her konumda softmax |𝒱| logit üzerinden hesaplanır: konum başına O(|𝒱| d) çarpım.
- Seyrek token'lar az görülür. Gömme tablosunda yalnız görülen satırlar gradyan alır (Ders 0003). Çok büyük sözlükte birçok satır az eğitilir.
- Başlangıç kaybı ln|𝒱|'dir (Önce hatırla, Soru 1). Bu, eğitimin başında hangi değeri görmemiz gerektiğini söyler (Ders 0008'deki denetim).

**Sıkıştırma oranı (compression ratio).** Tanım:

![Formül: \rho = \frac{n}{T} = \frac{|B(s)|}{|\mathrm{enc}(s)|} \quad \text{(bayt / token)}.](gorsel/k2-form-03.png)

Kodun 8. bölümü *ρ*'yu sözlük boyutuna göre ölçer (Şekil 4). 256'da *ρ* = 1: her bayt bir token. 1024'te doğrulama metninde *ρ* = 2,257. Eğitim metninde oran daha yüksektir (2,450): sözlük eğitim metnine uyar. Bu, tokenizer düzeyinde aşırı öğrenmedir (overfitting); küçüktür ama ölçülebilir.

**Bayt başına bit ile ilişki.** Model token başına *L* nat kayıp veriyor olsun. Bayt başına biti türetelim:

![Türetme kartı: 10. Sözlük boyutu, gömme tablosu ve sıkıştırma oranı](gorsel/k2-tur-11.png)

*Türetme kartı: Sözlük boyutu, gömme tablosu ve sıkıştırma oranı (adımlar numaralı).*

![Formül: \mathrm{bpb} = \frac{L}{\rho\,\ln 2}.](gorsel/k2-form-04.png)

Ders 0001'deki bayt başına bit ölçüsü budur. *ρ* tokenizer'a bağlıdır; bpb bağlı değildir. Farklı tokenizer'lı iki modeli bpb ile karşılaştırırız. Örnek: *L* = 2,0 nat/token, *ρ* = 2,257: bpb = 2/(2,257·0,6931) = 1,2784 (kodun 8. bölümü).

#### 11. Eklemeli dilde token verimi

Türkçe eklemeli bir dildir (agglutinative language): kökün ardına art arda ek gelir. Tek kelime İngilizcede bir cümle parçasını karşılar. Bunun iki sonucu vardır:

- Kelime düzeyi Türkçede çok kötüdür: her ekli biçim ayrı kelimedir; bilinmeyen kelime oranı büyür.
- Alt kelime düzeyi ekleri ayrı token yapabilir; ama yalnız sözlük Türkçeyle eğitildiyse. İngilizce ağırlıklı bir sözlük Türkçe kelimeyi anlamsız parçalara böler.

Ölçüm (kodun 8. bölümü; aynı içeriğin Türkçe ve İngilizce yazımı, Şekil 5):

![Tablo](gorsel/k2-tab-03.png)

Okuma:

- İçerik aynıdır, bayt sayısı neredeyse aynıdır (882 ve 871). Türkçe metin daha az kelimedir (106 ve 161): eklemeli dilin beklenen sonucu.
- GPT-2 Türkçeyi 397, İngilizceyi 180 token'la yazar: 2,21 kat. Türkçe kelime ortalama 3,7 token, İngilizce kelime 1,1 token.
- Türkçe harfler ("ı", "ş", "ğ", "ç", "ö", "ü") 2 bayttır. GPT-2'nin sözlüğünde bu baytların az birleşmesi vardır. "Çekoslovakyalılaştıramadıklarımızdan" 21 token olur; "ı" tek başına sık sık ayrı token'dır.
- Sonuç: aynı bağlam penceresine Türkçe yarısından az içerik sığar; aynı iş için iki katı hesap harcanır. SLP3 aynı olguyu İspanyolca için gösterir: İngilizce 19, İspanyolca 33 token (SLP3 §2.4.3).

Not: Türkçe metin bu kodda yazıldı (yaklaşık 900 bayt). Sayılar bu metne özgüdür; büyük derlemde oran değişir. Proje dersinde (Ders 0024) Türkçe derlemde kendi BPE'ni eğitip aynı karşılaştırmayı büyük ölçekte yapacaksın.

#### 12. WordPiece ve Unigram ile karşılaştırma

İki yaygın yöntem daha vardır. Özgün makaleleri bu dersin kaynak listesinde yok; burada ana fikirlerini veriyoruz. SLP3 yaygın iki algoritmayı BPE ve unigram dil modeli (ULM, Kudo 2018) olarak anar ve SentencePiece kütüphanesinin ikisini de içerdiğini belirtir (SLP3 §2.4).

**WordPiece (BERT).** Aşağıdan yukarıya birleştirir, BPE gibi. Fark seçim ölçütündedir. BPE en sık ikiliyi seçer. WordPiece birleşmenin dil modeli olabilirliğini en çok artıran ikiliyi seçer. Yaygın anlatımda bu puan şudur:

![Formül: \mathrm{puan}(x,y) = \frac{c(x,y)}{c(x)\,c(y)}.](gorsel/k2-form-05.png)

Pay ikilinin sıklığıdır; payda parçaların ayrı ayrı sıklığıdır. Parçaları zaten çok sık olan ikili cezalandırılır. Sezgi: unigram modelde ln *p*(*xy*) − ln *p*(*x*) − ln *p*(*y*) kazancı bu oranın logaritmasına sabit bir ln *N* eklenerek elde edilir (*p* = *c*/*N*); bu yüzden ikilileri aynı sıraya dizer. Elle örnekte BPE "a"+"l"'yi (sayı 4) seçer; WordPiece puanı " "+"k"'yi seçer (2/(3·2) = 0,333, "al" için 4/(7·4) = 0,143). Kodlamada WordPiece kural sırası değil, soldan en uzun eşleşme kullanır. Kelime içi parçalar `##` önekiyle yazılır.

**Unigram (SentencePiece).** Yukarıdan aşağıya çalışır. Büyük bir aday sözlükle başlar, her token'a bir olasılık *p*(*t*) verir. Bir bölümleme **t** = (*t*₁, …, *t*ₘ)'nin olasılığı token'ların bağımsız olduğu varsayımıyla *P*(**t**) = ∏ᵢ *p*(*t*ᵢ)'dir. Kodlama en olası bölümlemeyi seçer. Dinamik programlama (Viterbi) ile bulunur. *V*[*j*], *s*'nin ilk *j* karakterinin en iyi bölümlemesinin olasılığı olsun:

![Formül: V[0] = 1, \qquad V[j] = \max_{\substack{0 \le i < j \\ s[i:j] \in \mathcal{V}}} V[i]\; p\big(s[i:j]\big).](gorsel/k2-form-06.png)

İspat (en iyi alt yapı): *s*[0: *j*]'nin en iyi bölümlemesinin son token'ı *s*[*i*: *j*] olsun. Kalan *s*[0: *i*] bölümlemesi de en iyi olmalıdır; değilse onu daha iyisiyle değiştirmek toplam olasılığı artırırdı (çarpım tek tek terimlerde artandır). Bu yüzden bütün *i*'ler üzerinden en büyüğü almak yeter. Elle örnek Unigram için de bir hesap içerir. Eğitim EM (beklenti-enbüyütme) ile *p*(*t*)'yi günceller ve çıkarılınca olabilirliği en az düşüren token'ları budar. Unigram birden çok bölümleme örnekleyebilir; bu, eğitimde düzenlileştirme olarak kullanılır.

![Tablo](gorsel/k2-tab-04.png)

SentencePiece bir kütüphanedir, algoritma değildir. BPE ve Unigram'ı içerir (SLP3 §2.4, dipnot 2). Metni ham karakter akışı olarak alır, boşluğu "▁" sembolüyle sözlüğe katar (Kudo ve Richardson 2018; kaynak listesinde yok).

#### 13. Tokenizasyon kaynaklı hatalar

Modelin "anlamadığı" sanılan birçok durum, aslında token'ların sonucudur. Kodun 10. bölümü GPT-2 tablosuyla ölçer:

- **Sayılar.** "2024" iki token ("20", "24"), " 2024" tek token. "1234567" → "123", "45", "67". Aynı basamak farklı token'larda farklı konumdadır. Toplama gibi basamak bazlı işlemler zorlaşır. Bazı yeni tokenizer'lar sayıları tek tek rakamlara ya da en çok 3 rakamlık gruplara böler (SLP3 §2.4.3, GPT-4o örneği: sayılar 3 rakamlık parçalara bölünür).
- **Baştaki boşluk.** "hello" (31373), " hello" (23748), "Hello" (15496), " Hello" (18435) dört ayrı token'dır. Aralarında bir ilişki öğrenilmesi gerekir. " HELLO" iki token: " HELL" ve "O".
- **Sondaki boşluk.** "Once upon a" 3 token; "Once upon a " 4 token: son " " ayrı token olur. Eğitimde boşluk hep sonraki kelimeye yapışıktı. Sondaki tek boşluk modelin az gördüğü bir durumdur; üretim kalitesi düşer.
- **Harf sayma.** " strawberry" tek token'dır. Model bu token'ın içindeki üç "r"yi doğrudan görmez; harf bilgisini gömmeden dolaylı öğrenmek zorundadır. " Mississippi" de tek token'dır.
- **Türkçe ekler.** " kitaplarımızdan" 9 token: [" k", "ita", "pl", "ar", "ı", "m", "ı", "z", "dan"]. Kök "kitap" bile bölünmüştür; "pl" sınırı kök ile eki karıştırır.

### Elle örnek

Eğitim metni: `"alan alan kalan kale"`. Dört birleşme öğreneceğiz (|𝒱| = 260). Sonra kodlama, sıra etkisi, UTF-8, WordPiece puanı ve Unigram Viterbi'yi elle yapacağız. Her sayı kodun 1. ve 2. bölümünde doğrulanır.

#### Adım 1: ön bölme ve baytlar

GPT-2 deseni dört parça verir: `'alan'`, `' alan'`, `' kalan'`, `' kale'`. Baştaki boşluk kelimeye yapışır. Her parça bir kez geçer: *f*(*w*) = 1. ASCII baytları: a = 97, l = 108, n = 110, k = 107, e = 101, boşluk = 32 (aşağıda ␣).

- alan: (97, 108, 97, 110) — 4 bayt
- ␣alan: (32, 97, 108, 97, 110) — 5 bayt
- ␣kalan: (32, 107, 97, 108, 97, 110) — 6 bayt
- ␣kale: (32, 107, 97, 108, 101) — 5 bayt

Toplam 20 token. Parça sınırını aşan ikili sayılmaz: "alan" ile "␣alan" arasında (n, ␣) yoktur.

#### Adım 2: birinci birleşme

Her parçanın ikilileri: alan → (a,l), (l,a), (a,n). ␣alan → (␣,a), (a,l), (l,a), (a,n). ␣kalan → (␣,k), (k,a), (a,l), (l,a), (a,n). ␣kale → (␣,k), (k,a), (a,l), (l,e).

![Tablo](gorsel/k2-tab-05.png)

Denetim: ikili sayısı her parçada (uzunluk − 1): 3 + 4 + 5 + 4 = 16. En sık (a,l) = (97, 108), sayı 4. Yeni token 256 = "al". Değiştir:

[al, a, n], [␣, al, a, n], [␣, k, al, a, n], [␣, k, al, e]. Uzunluk 3 + 4 + 5 + 4 = 16 = 20 − 4. Önerme 4: *a* ≠ *l*, değiştirme sayısı sayıya eşit.

#### Adım 3: ikinci birleşme ve eşitlik kuralı

![Tablo](gorsel/k2-tab-06.png)

Eşitlik var: (al, a) = (256, 97) ve (a, n) = (97, 110) ikisi de 3. Kuralımız küçük id çiftini seçer: (97, 110) < (256, 97), çünkü ilk elemanlar 97 < 256. Yeni token 257 = "an". Sonuç: [al, an], [␣, al, an], [␣, k, al, an], [␣, k, al, e]; uzunluk 13.

Eşitlik kuralı sonucu değiştirir. Öbür seçimde 257 = "ala" olurdu ve sonraki birleşmeler farklılaşırdı. Bu yüzden kural yazılı ve belirlenimci olmalıdır.

#### Adım 4: üçüncü ve dördüncü birleşme

Üçüncü: (al, an) = 3, (␣,k) = 2, (k,al) = 2, (␣,al) = 1, (al,e) = 1; toplam 9. Yeni token 258 = "alan" (256 + 257). Diziler: [alan], [␣, alan], [␣, k, alan], [␣, k, al, e]; uzunluk 10.

Dördüncü: (␣,k) = 2; (␣,alan), (k,alan), (k,al), (al,e) birer; toplam 6. Yeni token 259 = "␣k". Diziler: [alan], [␣, alan], [␣k, alan], [␣k, al, e]; uzunluk 8.

![Elle örnekte dört BPE birleşmesi](gorsel/k2-sek-03.png)

*Şekil 3. "alan alan kalan kale" üzerinde BPE eğitimi. Her satır bir birleşmeden sonraki parçaları gösterir; mavi kutu o adımda doğan token'dır. Parçalar arasında birleşme olmaz. Uzunluk 20 → 16 → 13 → 10 → 8: her adımda tam olarak seçilen ikilinin sayısı kadar azalır (Önerme 4).*

Sonuç: 20 bayt 8 token'a indi; eğitim metninde *ρ* = 20/8 = 2,5. Birleşme listesi: 1. (97,108)→256 "al"; 2. (97,110)→257 "an"; 3. (256,257)→258 "alan"; 4. (32,107)→259 "␣k".

#### Adım 5: kodlama (yeni metin)

- "kalan": (k, a, l, a, n) → kural 1: (k, al, a, n) → kural 2: (k, al, an) → kural 3: (k, alan) → kural 4 uygulanmaz. Sonuç [107, 258].
- "␣kalan": aynı yol, sonra kural 4: (␣k, alan). Sonuç [259, 258]. Baştaki boşluk farklı token dizisi verir.
- "␣kale": (␣, k, a, l, e) → (␣, k, al, e) → kural 2, 3 uygulanmaz → (␣k, al, e). Sonuç [259, 256, 101].
- "␣alanlar" (eğitimde yok): (␣, a, l, a, n, l, a, r) → (␣, al, a, n, l, a, r) → (␣, al, an, l, a, r) → (␣, alan, l, a, r). Sonuç [32, 258, 108, 97, 114]. Bilinmeyen kelime yok; yalnız daha çok token var. "␣alan" token'ı yok, çünkü (␣, alan) sayısı 1 idi ve 4. adımda (␣, k)'ye kaybetti.

#### Adım 6: sıra etkisi

"␣kalan"a kuralları ters sırayla (4, 3, 2, 1) uygula: kural 4 → (␣k, a, l, a, n); kural 3: (al, an) ikilisi yok, değişiklik yok; kural 2 → (␣k, a, l, an); kural 1 → (␣k, al, an). Sonuç [259, 256, 257]: 3 token. Doğru sırada 2 token'dı. İkisi de "␣kalan" metnine çözülür. Kod aynı sonucu verir.

#### Adım 7: UTF-8, "ş" harfi

![Türetme kartı: Adım 7: UTF-8, "ş" harfi](gorsel/k2-tur-12.png)

*Türetme kartı: Adım 7: UTF-8, "ş" harfi (adımlar numaralı).*

Dört baytlı örnek "🙂" = `U+1F642` = 128 578. 128 578 ≫ 18 = 0 → bayt 1 = `0xF0`. ⌊128 578/4096⌋ = 31, 31& 63 = 31 → `0x80 | 31 = 0x9F`. ⌊128 578/64⌋ = 2009, 2009& 63 = 25 → `0x99`. 128 578 − 2009·64 = 2 → `0x82`. Sonuç `F0 9F 99 82`; kodla aynı.

#### Adım 8: WordPiece puanı (ilk adım)

Sembol sayıları: a = 7 (alan 2, ␣alan 2, ␣kalan 2, ␣kale 1), l = 4, ␣ = 3, n = 3, k = 2, e = 1.

- (␣,k): 2/(3·2) = 0,3333 — en yüksek
- (l,e): 1/(4·1) = 0,2500
- (a,l): 4/(7·4) = 0,1429; (a,n): 3/(7·3) = 0,1429; (k,a): 2/(2·7) = 0,1429
- (l,a): 3/(4·7) = 0,1071; (␣,a): 1/(3·7) = 0,0476

BPE (a,l)'yi seçer: en sık. WordPiece (␣,k)'yi seçer: "k" yalnız 2 kez geçer ve ikisinde de önünde boşluk vardır. Ölçüt "birlikte geçme sıklık beklentisinin üstünde mi" sorusunu sorar.

#### Adım 9: Unigram Viterbi

Sözlük ve olasılıklar: a 0,25; l 0,10; n 0,10; al 0,15; an 0,20; la 0,15; alan 0,05 (toplam 1). Metin "alan".

![Türetme kartı: Adım 9: Unigram Viterbi](gorsel/k2-tur-13.png)

*Türetme kartı: Adım 9: Unigram Viterbi (adımlar numaralı).*

En olası bölümleme [alan], olasılık 0,05. Kaba kuvvet altı bölümlemenin hepsini sayar: [alan] 0,05; [al, an] 0,03; [a, l, an] 0,005; [al, a, n] ve [a, la, n] 0,00375; [a, l, a, n] 0,000625. Viterbi 5 hücre hesapladı; kaba kuvvet ise uzunlukla üstel sayıda bölümleme dener.

### Kod: sıfırdan ve doğrulama

Dosya: `asama-7/kod/0002_bpe.py`. Çalıştırma: `asama-7\.venv-gpu\Scripts\python.exe asama-7\kod\0002_bpe.py`. Yalnız CPU, toplam yaklaşık 35 saniye. Rastgele dizgeler sabit tohumla üretilir (`random.Random(0)` ve `(1)`). Ortam: Python 3.12.10, tiktoken 0.14.0, regex 2026.11.30, Matplotlib. Veri: `asama-7/veri/tinyshakespeare.txt` (karpathy/char-rnn ham dosyası, 1 115 394 karakter); ilk %90 eğitim, son %10 doğrulama. GPT-2 tablosu `tiktoken.get_encoding("gpt2")` ile yüklenir (ilk çalıştırmada indirilir).

**İçe aktarma.** Dosya adı rakamla başladığı için `import 0002_bpe` yazılamaz. Ders 0008 şöyle kullanır: `sys.path`'e `asama-7/kod` eklenir, `bpe = importlib.import_module("0002_bpe")`, `tok = bpe.BaytBPE.yukle("kod/cikti/0002_bpe_1024.json")`. Betik çalışınca bu JSON dosyasını yazar.

**Kütüphane kısmı, satır satır.**

- `import regex as re`: standart `re` modülü `\p{L}` (Unicode harf sınıfı) tanımaz; `regex` paketi tanır.
- `GPT2_DESENI`: Bölüm 8'deki desen. 7. bölüm bu desenin `tiktoken`'ın kendi deseniyle (`enc._pat_str`; aynı anlamda, sahiplenici niceleyicilerle yazılmış) bütün test metinlerinde aynı parçaları verdiğini doğrular.
- `ikili_say(ids, sayac, agirlik)`: `zip(ids, ids[1:])` her (*i*, *i* + 1) komşu çiftini üretir. Her çift sözlükte `agirlik` kadar artar. Ağırlık parçanın sıklığı *f*(*w*)'dir: *c*(*x*, *y*) formülünün kendisi.
- `birlestir(ids, cift, yeni)`: *i* göstergesiyle soldan sağa yürür. *i* ve *i* + 1 aranan çiftse `yeni` eklenir ve *i* iki ilerler; değilse eleman kopyalanır ve *i* bir ilerler. İki ilerleme çakışmayı önler: "aaa" → [aa, a] (Önerme 4). `i < n - 1` koşulu son elemanda dizinin dışına taşmayı engeller.
- `BaytBPE.__init__`: `sozluk` 256 temel token'la başlar, `sozluk[i] = bytes([i])`. `bayt_id` ham bayttan temel id'ye eşlemedir; kendi eğitimimizde birimdir (bayt *b* → id *b*). `birlesmeler` (*x*, *y*) → *z* sözlüğüdür; *z* aynı zamanda rütbedir. `_onbellek` aynı parçayı ikinci kez kodlamamak içindir.
- `on_bol`: desen varsa `findall`, yoksa bütün metin tek parça (6. bölümdeki ön bölmesiz karşılaştırma için).
- `egit`: `Counter(self.on_bol(metin))` her farklı parçayı sıklığıyla bir kez tutar (Sennrich'in "sıklıkla ağırlıklı sözlük"ü). `kelimeler` her parçanın bayt listesidir, `frekans` sıklıklarıdır. Döngü K = |𝒱| − 256 kez döner. Her turda `sayac` sıfırdan kurulur (saf yöntem). Sayaç boşsa (her parça tek token olmuş) döngü erken biter. `min(sayac, key=lambda c: (-sayac[c], c))`: önce sayının büyüğü (eksi işaretle küçüğe çevrildi), eşitlikte küçük id çifti; Python demetleri soldan sağa karşılaştırır. Yeni id `256 + k`. Tek token'lık parçalar `birlestir`'e gönderilmez (hız). `sozluk[yeni]` iki parçanın baytlarının uç uca eklenmesidir: Önerme 3'ün tanımı. `kayit` verilmişse seçilen çift ve sayısı eklenir. Sonda önbellek boşaltılır, çünkü kurallar değişti.
- `ozel_ekle`: id verilmezse sözlükteki en büyük id + 1. GPT-2'den yüklerken id tablodan gelir (50 256).
- `_parca_kodla`: Tarif B. Parçanın baytları `bayt_id` ile temel id'lere çevrilir. Döngüde `set(zip(ids, ids[1:]))` parçadaki farklı ikililerdir. `min` rütbesi en küçük olanı seçer; kuralı olmayan ikili `SONSUZ` rütbe alır. Seçilen ikilinin bile kuralı yoksa hiçbir kural uygulanamaz: döngü biter. Sonuç önbelleğe yazılır.
- `sirali_kodla`: Tarif A. Kurallar rütbe sırasıyla (`sorted(..., key=lambda x: x[1])`) bütün parçaya uygulanır. Yavaştır; yalnız Önerme 5'i sınamak için vardır.
- `encode`: özel token izinliyse metin özel token dizgeleriyle bölünür. `re.escape` "<|endoftext|>" içindeki `|` karakterini kurallı ifade işlecinden çıkarır. Yakalayan parantez `( )` sayesinde `re.split` ayırıcıyı da listede tutar. Özel token parçası doğrudan id olur; diğer bölümler ön bölme ve `_parca_kodla`'dan geçer.
- `decode_bayt`: her id için ya özel token'ın UTF-8 baytları ya `sozluk[i]`; `b"".join` uç uca ekler. `decode` bu baytları `errors="replace"` ile çözer (Bölüm 7).
- `kesik(k)`: ilk *k* birleşmeyi tutan kopya. Şekil 4'teki eğri her sözlük boyutu için yeniden eğitmeden bununla çizilir: BPE'nin ilk *k* birleşmesi, 256 + *k* boyutlu eğitimin sonucuyla aynıdır, çünkü her adım yalnız önceki adımlara bağlıdır.
- `kaydet` / `yukle`: desen, `bayt_id`, özel token'lar ve sıralı birleşme listesi JSON'a yazılır. Yüklerken `sozluk` birleşmelerden yeniden kurulur: *β*(*z*) = *β*(*x*)‖*β*(*y*).
- `tiktokenden(enc)`: `tiktoken` birleşme listesini değil, rütbe tablosunu saklar: `_mergeable_ranks`, bayt dizisi → rütbe; rütbe aynı zamanda id'dir. İki fark vardır. (1) Temel id'ler birim değildir: GPT-2'de "!" (0x21) id 0, boşluk (0x20) id 220. Bu yüzden `bayt_id` tablodan doldurulur. (2) Birleşme kuralı (*x*, *y*) açıkça yazılı değildir; yeniden kurulmalıdır.
- `_iki_parcaya_ayir(rutbe, token, r)`: *r* rütbeli token'ı baytlarından başlayıp yalnız rütbesi *r*'den küçük birleşmelerle kodlar. Her turda en küçük rütbeli bitişik çifti birleştirir. Durduğunda iki parça kalmalıdır: token'ı doğuran son birleşmenin sol ve sağ parçası. `assert` bunu denetler; 50 000 token'ın hepsinde geçer. Kurulan kuralların doğruluğunu 7. bölümdeki id eşitliği ölçer.

**Betik kısmı, bölüm bölüm.**

1. `bolum1_elle_ornek`: elle örneğin dört birleşmesi, kodlamaları, ters sıra (kurallar `reversed(sirali)` ile teker teker uygulanır), Tarif A = Tarif B denetimi, WordPiece puanları (`tekil`: sembol sayıları, `ikili`: ikili sayıları), `unigram_viterbi` ve `tum_bolumlemeler` (özyinelemeli kaba kuvvet: ilk parçayı seç, kalanı özyinele).
2. `bolum2_utf8`: `utf8_elle` tabloyu bit işlemleriyle yazar: `kod >> 6` sağdaki 6 biti atar, `& 0x3F` son 6 biti alır, `0xC0 |` ve `0x80 |` önek bitlerini koyar. Bütün 1 112 064 değerde `chr(kod).encode("utf-8")` ile karşılaştırılır; vekil aralık atlanır, çünkü Python onu kodlamayı reddeder.
3. `bolum3_egitim`: 1024'lük sözlük, süre, ilk 10 birleşme, son 10 token, en uzun token'lar.
4. `bolum4_duzeyler`: Bölüm 2'deki tablo. Kelime düzeyinde birim `\w+|[^\w\s]`: harf-rakam koşusu ya da tek noktalama.
5. `bolum5_gidis_donus`: dört metin ve 2000 rastgele Unicode dizgesi (1, 2, 3 ve 4 baytlık aralıklardan; vekil aralık dışarıda) için dec(enc(*s*)) = *s*; yarım "ş"; tek başına geçersiz token sayısı.
6. `bolum6_on_bolme`: ilk 100 000 karakterde 300 birleşme, ön bölmeli ve ön bölmesiz. "Karışık": hem harf hem noktalama içeren token; "sınır aşan": içinde boşluk olmayan iki karakter arasında boşluk bulunan token.
7. `bolum7_gpt2`: GPT-2 tablosunu yükler; beş metinde ön bölme eşitliği, token sayısı, id dizisi eşitliği ve gidiş-dönüş; 3000 rastgele dizge (Türkçe, emoji, CJK, rakam, kısaltma karışımı); özel token.
8. `bolum8_sikistirma`: `kesik` ile 6 sözlük boyutunda *ρ*; TR/EN tablosu; bpb örneği; gömme tablosu boyutları.
9. `bolum9_ozel`: kendi sözlüğümüze `<|endoftext|>` ekler; izinli ve izinsiz kodlama.
10. `bolum10_hatalar`: Bölüm 13'teki örnekler.

```
"""Ders 0002 — BPE tokenizasyonu sıfırdan.

Saf Python bayt düzeyi BPE: eğitim, encode, decode, özel token.
İçe aktarılabilir (Ders 0008 bu dosyayı kullanır):
    from importlib import import_module
    bpe = import_module("0002_bpe")          # kod/ klasörü sys.path'te olmalı
    tok = bpe.BaytBPE(); tok.egit(metin, 1024); ids = tok.encode(metin)
Doğrudan çalıştırınca dersin bütün doğrulamalarını yapar.
"""
import json
import math
import random
import time
from collections import Counter
from pathlib import Path

import regex as re  # \p{L} gibi Unicode sınıfları için 'regex' paketi gerekir

# GPT-2'nin ön bölme deseni (GPT-2 encoder.py; tiktoken 'gpt2' ile aynı bölmeyi verir).
GPT2_DESENI = (r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")
SONSUZ = float("inf")


def ikili_say(ids, sayac, agirlik=1):
    """Ardışık her (ids[i], ids[i+1]) ikilisinin sayısına 'agirlik' ekler."""
    for cift in zip(ids, ids[1:]):
        sayac[cift] = sayac.get(cift, 0) + agirlik
    return sayac


def birlestir(ids, cift, yeni):
    """ids içinde 'cift' ikilisini soldan sağa, çakışmadan 'yeni' ile değiştirir."""
    cikti, i, n = [], 0, len(ids)
    while i < n:
        if i < n - 1 and ids[i] == cift[0] and ids[i + 1] == cift[1]:
            cikti.append(yeni)
            i += 2
        else:
            cikti.append(ids[i])
            i += 1
    return cikti


class BaytBPE:
    """Bayt düzeyi BPE tokenizer'ı.

    sozluk:      id -> bayt dizisi
    birlesmeler: (sol_id, sag_id) -> yeni_id ; yeni_id aynı zamanda rütbedir
                 (küçük id = eğitimde önce öğrenilmiş birleşme)
    bayt_id:     ham bayt (0..255) -> temel token id'si (kendi eğitimimizde birim)
    ozel:        özel token metni -> id
    """

    def __init__(self, desen=GPT2_DESENI):
        self.desen = desen
        self.derli = re.compile(desen) if desen else None
        self.bayt_id = list(range(256))
        self.sozluk = {i: bytes([i]) for i in range(256)}
        self.birlesmeler = {}
        self.ozel = {}
        self._onbellek = {}

    # ---------- ön bölme ----------
    def on_bol(self, metin):
        """Metni parçalara böler; desen yoksa bütün metin tek parçadır."""
        return self.derli.findall(metin) if self.derli else [metin]

    # ---------- eğitim ----------
    def egit(self, metin, sozluk_boyutu, kayit=None):
        """sozluk_boyutu - 256 birleşme öğrenir. kayit verilirse (ikili, sayı) ekler."""
        parca_sayisi = Counter(self.on_bol(metin))            # aynı parça bir kez tutulur
        kelimeler = [list(p.encode("utf-8")) for p in parca_sayisi]
        frekans = list(parca_sayisi.values())
        for k in range(sozluk_boyutu - 256):
            sayac = {}
            for ids, f in zip(kelimeler, frekans):
                ikili_say(ids, sayac, f)                       # her parça frekansıyla sayılır
            if not sayac:
                break                                           # birleştirilecek ikili kalmadı
            # en sık ikili; eşitlikte küçük (sol, sağ) id çifti seçilir (belirlenimci)
            cift = min(sayac, key=lambda c: (-sayac[c], c))
            yeni = 256 + k
            kelimeler = [birlestir(ids, cift, yeni) if len(ids) > 1 else ids
                         for ids in kelimeler]
            self.birlesmeler[cift] = yeni
            self.sozluk[yeni] = self.sozluk[cift[0]] + self.sozluk[cift[1]]
            if kayit is not None:
                kayit.append((cift, sayac[cift]))
        self._onbellek = {}
        return self

    # ---------- özel token ----------
    def ozel_ekle(self, ad, id_=None):
        """Özel token'ı sözlüğün sonuna (ya da verilen id'ye) ekler."""
        if id_ is None:
            id_ = max(list(self.sozluk) + list(self.ozel.values())) + 1
        self.ozel[ad] = id_
        return id_

    # ---------- encode ----------
    def _parca_kodla(self, parca):
        if parca in self._onbellek:
            return self._onbellek[parca]
        ids = [self.bayt_id[b] for b in parca.encode("utf-8")]
        while len(ids) >= 2:
            # parçada bulunan ikililer arasında rütbesi en küçük olanı seç
            cift = min(set(zip(ids, ids[1:])),
                       key=lambda c: self.birlesmeler.get(c, SONSUZ))
            if cift not in self.birlesmeler:
                break                                           # uygulanacak kural kalmadı
            ids = birlestir(ids, cift, self.birlesmeler[cift])
        self._onbellek[parca] = ids
        return ids

    def sirali_kodla(self, metin):
        """Sennrich'in test anı tarifi: her kuralı öğrenme sırasıyla bütün diziye uygula."""
        cikti = []
        for parca in self.on_bol(metin):
            ids = [self.bayt_id[b] for b in parca.encode("utf-8")]
            for cift, yeni in sorted(self.birlesmeler.items(), key=lambda x: x[1]):
                ids = birlestir(ids, cift, yeni)
            cikti.extend(ids)
        return cikti

    def encode(self, metin, izinli_ozel="hepsi"):
        """Metni id listesine çevirir. izinli_ozel: 'hepsi' ya da 'hicbiri'."""
        if izinli_ozel == "hepsi" and self.ozel:
            bolucu = "(" + "|".join(re.escape(o) for o in self.ozel) + ")"
            bolumler = re.split(bolucu, metin)                  # özel token'lar ayrı öğe olur
        else:
            bolumler = [metin]
        cikti = []
        for bolum in bolumler:
            if bolum in self.ozel and izinli_ozel == "hepsi":
                cikti.append(self.ozel[bolum])
                continue
            for parca in self.on_bol(bolum):
                cikti.extend(self._parca_kodla(parca))
        return cikti

    # ---------- decode ----------
    def decode_bayt(self, ids):
        ters_ozel = {v: k.encode("utf-8") for k, v in self.ozel.items()}
        return b"".join(ters_ozel[i] if i in ters_ozel else self.sozluk[i] for i in ids)

    def decode(self, ids, hatalar="replace"):
        """Bayt dizisini UTF-8 olarak çözer; geçersiz dizide U+FFFD koyar."""
        return self.decode_bayt(ids).decode("utf-8", errors=hatalar)

    # ---------- yardımcılar ----------
    def kesik(self, k):
        """Yalnız ilk k birleşmeyi tutan kopya (sözlük boyutu 256 + k)."""
        yeni = BaytBPE(self.desen)
        yeni.bayt_id = list(self.bayt_id)
        sirali = sorted(self.birlesmeler.items(), key=lambda x: x[1])[:k]
        yeni.birlesmeler = dict(sirali)
        yeni.sozluk = {i: self.sozluk[i] for i in self.bayt_id}
        for (a, b), y in sirali:
            yeni.sozluk[y] = self.sozluk[y]
        return yeni

    def boyut(self):
        return len(self.sozluk) + len(self.ozel)

    def kaydet(self, yol):
        veri = {"desen": self.desen, "bayt_id": self.bayt_id, "ozel": self.ozel,
                "birlesmeler": [[a, b, y] for (a, b), y in
                                sorted(self.birlesmeler.items(), key=lambda x: x[1])]}
        Path(yol).write_text(json.dumps(veri), encoding="utf-8")

    @classmethod
    def yukle(cls, yol):
        veri = json.loads(Path(yol).read_text(encoding="utf-8"))
        tok = cls(veri["desen"])
        tok.bayt_id = veri["bayt_id"]
        tok.sozluk = {tok.bayt_id[b]: bytes([b]) for b in range(256)}
        for a, b, y in veri["birlesmeler"]:
            tok.birlesmeler[(a, b)] = y
            tok.sozluk[y] = tok.sozluk[a] + tok.sozluk[b]
        tok.ozel = veri["ozel"]
        return tok

    @classmethod
    def tiktokenden(cls, enc, desen=GPT2_DESENI):
        """tiktoken kodlayıcısının rütbe tablosundan birleşme kurallarını geri kurar."""
        rutbe = enc._mergeable_ranks                            # bayt dizisi -> rütbe (= id)
        tok = cls(desen)
        tok.bayt_id = [rutbe[bytes([b])] for b in range(256)]  # GPT-2'de temel id'ler karışık
        tok.sozluk = {r: t for t, r in rutbe.items()}
        for t, r in sorted(rutbe.items(), key=lambda x: x[1]):
            if len(t) == 1:
                continue
            sol, sag = _iki_parcaya_ayir(rutbe, t, r)
            tok.birlesmeler[(rutbe[sol], rutbe[sag])] = r
        tok.ozel = dict(enc._special_tokens)
        return tok


def _iki_parcaya_ayir(rutbe, token, r):
    """token'ı yalnız rütbesi r'den küçük birleşmelerle kur; son adımda iki parça kalır."""
    parcalar = [bytes([b]) for b in token]
    while True:
        en_iyi, yer = None, None
        for i in range(len(parcalar) - 1):
            k = rutbe.get(parcalar[i] + parcalar[i + 1])
            if k is not None and k < r and (en_iyi is None or k < en_iyi):
                en_iyi, yer = k, i
        if en_iyi is None:
            break
        parcalar[yer:yer + 2] = [parcalar[yer] + parcalar[yer + 1]]
    assert len(parcalar) == 2, (token, parcalar)
    return parcalar


# ======================================================================
# Ders betiği
# ======================================================================
KOK = Path(__file__).resolve().parent.parent           # asama-7/
CIKTI = KOK / "kod" / "cikti"
VERI = KOK / "veri" / "tinyshakespeare.txt"

TR_METIN = (
    "Sabah erkenden kalktık ve köyün yukarısındaki tepeye doğru yürümeye başladık. "
    "Yol boyunca çocuklar bize el salladı, köpekler havladı. "
    "Öğretmenimiz, bilgisayarların metni sayılara çevirmeden anlayamadığını anlattı. "
    "Her kelime önce küçük parçalara bölünüyor, sonra her parçaya bir numara veriliyor. "
    "Türkçede ekler kelimenin sonuna art arda eklenir; bu yüzden tek bir kelime uzun bir "
    "cümlenin anlamını taşıyabilir. "
    "Örneğin tek bir kelime, İngilizcede dört beş kelimelik bir ifadeye karşılık gelebilir. "
    "İngilizce için eğitilmiş bir sözlük böyle kelimeleri çok sayıda küçük parçaya ayırır. "
    "Parça sayısı arttıkça modelin işlemesi gereken dizi uzar ve hesap maliyeti büyür. "
    "Akşamüstü tepeden indiğimizde gökyüzü turuncuya dönmüştü. "
    "Annem sıcak çorbayı masaya koydu ve hepimiz sessizce yemeğimizi yedik."
)
EN_METIN = (
    "We got up early in the morning and started walking toward the hill above the village. "
    "Along the way, children waved at us and dogs barked. "
    "Our teacher explained that computers cannot understand text without turning it into numbers. "
    "Each word is first split into small pieces, and then every piece is given a number. "
    "In Turkish, suffixes are added one after another to the end of a word; so a single word "
    "can carry the meaning of a long sentence. "
    "For example, one word can match a phrase of four or five words in English. "
    "A vocabulary trained for English splits such words into many small pieces. "
    "As the number of pieces grows, the sequence the model must process gets longer and the "
    "cost of computation increases. "
    "When we came down from the hill in the late afternoon, the sky had turned orange. "
    "My mother put the hot soup on the table and we all ate our meal in silence."
)


def utf8_elle(kod):
    """Bir kod noktasını UTF-8 tablosuyla (SLP3 Şekil 2.5) baytlara çevirir."""
    if kod < 0x80:
        return bytes([kod])
    if kod < 0x800:
        return bytes([0xC0 | (kod >> 6), 0x80 | (kod & 0x3F)])
    if kod < 0x10000:
        return bytes([0xE0 | (kod >> 12), 0x80 | ((kod >> 6) & 0x3F), 0x80 | (kod & 0x3F)])
    return bytes([0xF0 | (kod >> 18), 0x80 | ((kod >> 12) & 0x3F),
                  0x80 | ((kod >> 6) & 0x3F), 0x80 | (kod & 0x3F)])


def goster(tok, ids):
    """Token'ları okunur biçimde yazar: her token'ın baytları, UTF-8 çözülebiliyorsa metin."""
    parcalar = []
    for i in ids:
        b = tok.sozluk[i] if i in tok.sozluk else [k for k, v in tok.ozel.items() if v == i][0].encode()
        try:
            parcalar.append(repr(b.decode("utf-8")))
        except UnicodeDecodeError:
            parcalar.append(str(b))
    return "[" + ", ".join(parcalar) + "]"


def bolum1_elle_ornek():
    print("=== 1. Elle örnek ===")
    metin = "alan alan kalan kale"
    tok = BaytBPE()
    print("ön bölme:", tok.on_bol(metin))
    print("baytlar :", [list(p.encode()) for p in tok.on_bol(metin)])
    kayit = []
    tok.egit(metin, 256 + 4, kayit)
    for k, ((a, b), sayi) in enumerate(kayit):
        y = 256 + k
        print(f"birleşme {k + 1}: ({a},{b}) = {tok.sozluk[a]!r}+{tok.sozluk[b]!r} "
              f"-> {y} = {tok.sozluk[y]!r}, sayı {sayi}")
    for kelime in ["alan", "kalan", " kalan", " kale", " alanlar"]:
        ids = tok.encode(kelime)
        print(f"encode({kelime!r}) = {ids} {goster(tok, ids)}")
    # birleşme sırasının önemi: aynı kuralları ters sırayla uygula
    sirali = sorted(tok.birlesmeler.items(), key=lambda x: x[1])
    s = " kalan"
    ids = list(s.encode())
    for c, y in reversed(sirali):
        ids = birlestir(ids, c, y)
    print(f"doğru sıra {s!r}: {tok.encode(s)} {goster(tok, tok.encode(s))}")
    print(f"ters sıra  {s!r}: {ids} {goster(tok, ids)}")
    print("ikisi de aynı metne çözülür:", tok.decode(ids) == tok.decode(tok.encode(s)) == s)
    print("rütbe yolu = sıralı kural yolu:", tok.encode(metin) == tok.sirali_kodla(metin))
    print(f"eğitim metni: {len(metin.encode())} bayt -> {len(tok.encode(metin))} token")
    # WordPiece puanı c(xy) / (c(x) c(y)) ilk adımda (aynı bayt sembolleriyle)
    parcalar = [list(p.encode()) for p in tok.on_bol(metin)]
    tekil = Counter(b for p in parcalar for b in p)
    ikili = {}
    for p in parcalar:
        ikili_say(p, ikili)
    puan = {c: n / (tekil[c[0]] * tekil[c[1]]) for c, n in ikili.items()}
    for c in sorted(puan, key=lambda c: -puan[c]):
        print(f"  WordPiece {bytes(c)!r}: c(xy)={ikili[c]}, c(x)={tekil[c[0]]}, "
              f"c(y)={tekil[c[1]]}, puan={puan[c]:.4f}")
    # Unigram: Viterbi ile en olası bölümleme ve kaba kuvvet denetimi
    p_uni = {"a": 0.25, "l": 0.10, "n": 0.10, "al": 0.15, "an": 0.20, "la": 0.15, "alan": 0.05}
    en_iyi, yol = unigram_viterbi("alan", p_uni)
    print("Unigram Viterbi V[j]:", [round(v, 5) for v in en_iyi], "bölümleme:", yol)
    hepsi = sorted(((olas, b) for b, olas in tum_bolumlemeler("alan", p_uni)), reverse=True)
    for olas, b in hepsi:
        print(f"  {b}: {olas:.6f}")
    return tok


def unigram_viterbi(s, p):
    """V[j] = max_i V[i] * p(s[i:j]); en olası bölümlemeyi geri izleyerek verir."""
    V = [1.0] + [0.0] * len(s)
    geri = [0] * (len(s) + 1)
    for j in range(1, len(s) + 1):
        for i in range(j):
            t = s[i:j]
            if t in p and V[i] * p[t] > V[j]:
                V[j], geri[j] = V[i] * p[t], i
    yol, j = [], len(s)
    while j > 0:
        yol.append(s[geri[j]:j])
        j = geri[j]
    return V, yol[::-1]


def tum_bolumlemeler(s, p):
    """s'nin sözlükteki parçalarla bütün bölümlemeleri ve olasılıkları (kaba kuvvet)."""
    if not s:
        yield [], 1.0
        return
    for j in range(1, len(s) + 1):
        if s[:j] in p:
            for geri, olas in tum_bolumlemeler(s[j:], p):
                yield [s[:j]] + geri, p[s[:j]] * olas


def bolum2_utf8():
    print("\n=== 2. Unicode ve UTF-8 ===")
    for ch in ["a", "ş", "ğ", "€", "語", "🙂"]:
        kod = ord(ch)
        b = ch.encode("utf-8")
        print(f"{ch!r}: U+{kod:04X} = {kod:>6d} -> {len(b)} bayt {b.hex(' ').upper()}"
              f"  ikili {' '.join(f'{x:08b}' for x in b)}")
    # bütün skaler değerlerde tabloyu Python'un kodlayıcısıyla karşılaştır
    sayac, hata = Counter(), 0
    for kod in range(0x110000):
        if 0xD800 <= kod <= 0xDFFF:
            continue                                    # vekil (surrogate) aralığı kodlanmaz
        b = utf8_elle(kod)
        if b != chr(kod).encode("utf-8"):
            hata += 1
        sayac[len(b)] += 1
    print("bayt sayısına göre kod noktası:", dict(sorted(sayac.items())),
          "toplam", sum(sayac.values()))
    print("elle tablo ile str.encode farkı:", hata, "(eşik: 0)")
    tr = TR_METIN
    print(f"TR metin: {len(tr)} karakter, {len(tr.encode())} bayt; "
          f"EN metin: {len(EN_METIN)} karakter, {len(EN_METIN.encode())} bayt")


def bolum4_duzeyler(egitim, dogrulama, tok):
    print("\n=== 4. Karakter, kelime, alt kelime ===")
    kelime_deseni = re.compile(r"\w+|[^\w\s]")
    k_egit = set(egitim)
    k_oov = sum(1 for c in dogrulama if c not in k_egit)
    w_egit = kelime_deseni.findall(egitim)
    w_dog = kelime_deseni.findall(dogrulama)
    w_sozluk = Counter(w_egit)
    w_oov = sum(1 for w in w_dog if w not in w_sozluk)
    tek_sayili = sum(1 for w, c in w_sozluk.items() if c == 1)
    bpe_ids = tok.encode(dogrulama)
    # BPE'de bilinmeyen: çözüm metni geri vermiyorsa kayıp var demektir
    bpe_oov = 0 if tok.decode(bpe_ids) == dogrulama else float("nan")
    nb = len(dogrulama.encode())
    print(f"doğrulama: {len(dogrulama)} karakter, {nb} bayt")
    print(f"{'düzey':<12}{'sözlük':>8}{'dizi uz.':>10}{'bayt/birim':>12}{'bilinmeyen':>12}")
    print(f"{'karakter':<12}{len(k_egit):>8}{len(dogrulama):>10}{nb / len(dogrulama):>12.3f}"
          f"{k_oov:>12}")
    print(f"{'kelime':<12}{len(w_sozluk):>8}{len(w_dog):>10}{nb / len(w_dog):>12.3f}"
          f"{w_oov:>12}")
    print(f"{'BPE-1024':<12}{tok.boyut():>8}{len(bpe_ids):>10}{nb / len(bpe_ids):>12.3f}"
          f"{bpe_oov:>12}")
    print(f"kelime düzeyi: bilinmeyen oranı {w_oov / len(w_dog):.4f}; "
          f"eğitimde bir kez geçen kelime {tek_sayili} / {len(w_sozluk)}")
    bilinmeyen = [w for w in w_dog if w not in w_sozluk][:8]
    print("bilinmeyen kelime örnekleri:", bilinmeyen)
    for w in bilinmeyen[:3]:
        print(f"  BPE: {w!r} -> {goster(tok, tok.encode(' ' + w))}")


def bolum3_egitim(egitim):
    print("\n=== 3. Shakespeare üzerinde BPE eğitimi ===")
    t0 = time.perf_counter()
    kayit = []
    tok = BaytBPE().egit(egitim, 1024, kayit)
    print(f"1024 token'lık sözlük ({len(kayit)} birleşme): {time.perf_counter() - t0:.1f} s")
    for k in range(10):
        (a, b), sayi = kayit[k]
        print(f"  {k + 1:>2}. {tok.sozluk[a]!r} + {tok.sozluk[b]!r} -> {tok.sozluk[256 + k]!r}"
              f"  ({sayi})")
    son = [tok.sozluk[i] for i in range(1014, 1024)]
    print("son 10 token:", son)
    uzun = sorted(tok.sozluk.values(), key=len, reverse=True)[:6]
    print("en uzun token'lar:", uzun)
    return tok, kayit


def bolum5_gidis_donus(tok, dogrulama):
    print("\n=== 5. decode(encode(s)) == s ve geçersiz UTF-8 ===")
    rng = random.Random(0)
    ornekler = {"Shakespeare doğrulama": dogrulama, "TR metin": TR_METIN, "EN metin": EN_METIN,
                "karışık": "Çekoslovakyalılaştıramadıklarımızdanmışsınız 🙂 語 € 3.14\n\t  son"}
    for ad, s in ornekler.items():
        print(f"{ad:<24} {len(tok.encode(s)):>7} token, eşit: {tok.decode(tok.encode(s)) == s}")
    # rastgele Unicode dizgeleri: 1-4 baytlık bütün aralıklardan
    araliklar = [(0x20, 0x7E), (0x80, 0x7FF), (0x800, 0xD7FF), (0xE000, 0xFFFF),
                 (0x10000, 0x10FFFF)]
    dogru = 0
    for _ in range(2000):
        s = "".join(chr(rng.randint(*rng.choice(araliklar))) for _ in range(rng.randint(1, 30)))
        dogru += tok.decode(tok.encode(s)) == s
    print(f"rastgele 2000 dizge: {dogru}/2000 eşit (eşik: 2000)")
    s = "ş"
    ids = tok.encode(s)
    print(f"'ş' -> {ids} baytlar {tok.decode_bayt(ids).hex(' ').upper()}")
    yarim = [tok.bayt_id[0xC5]]
    print("yalnız ilk bayt [0xC5] çözülürse:", repr(tok.decode(yarim)))
    try:
        tok.decode(yarim, hatalar="strict")
    except UnicodeDecodeError as e:
        print("strict:", type(e).__name__, "-", e.reason)
    # geçersiz bayt içeren token'lar: tek başına UTF-8 olmayan sözlük girdileri
    gecersiz = tek_bayt = 0
    for i, b in tok.sozluk.items():
        try:
            b.decode("utf-8")
        except UnicodeDecodeError:
            gecersiz += 1
            tek_bayt += len(b) == 1
    print(f"tek başına geçerli UTF-8 olmayan token: {gecersiz} / {len(tok.sozluk)}"
          f" ({tek_bayt} tek bayt, {gecersiz - tek_bayt} çok baytlı)")


def bolum6_on_bolme(egitim):
    print("\n=== 6. Ön bölmenin etkisi (ilk 100 000 karakter, 300 birleşme) ===")
    alt = egitim[:100_000]
    sonuc = {}
    for ad, desen in [("ön bölmesiz", None), ("GPT-2 deseni", GPT2_DESENI)]:
        t0 = time.perf_counter()
        tok = BaytBPE(desen).egit(alt, 256 + 300)
        sure = time.perf_counter() - t0
        yeni = [tok.sozluk[i].decode("utf-8", "replace") for i in range(256, 556)]
        harf = re.compile(r"\p{L}")
        nokta = re.compile(r"[^\s\p{L}\p{N}]")
        karisik = [t for t in yeni if harf.search(t) and nokta.search(t)]
        ic_bosluk = [t for t in yeni if re.search(r"\S\s+\S", t)]
        sonuc[ad] = (karisik, ic_bosluk)
        print(f"{ad:<14} süre {sure:5.1f} s | harf+noktalama karışık token: {len(karisik):>3}"
              f" | kelime sınırını aşan token: {len(ic_bosluk):>3}")
        print("   örnek:", (karisik + ic_bosluk)[:8])
    return sonuc


def bolum9_ozel(tok):
    print("\n=== 9. Özel token ===")
    eot = tok.ozel_ekle("<|endoftext|>")
    s = "son.<|endoftext|>Yeni"
    print("eklenen id:", eot, "sözlük boyutu:", tok.boyut())
    a = tok.encode(s)
    b = tok.encode(s, izinli_ozel="hicbiri")
    print("özel izinli :", a, goster(tok, a))
    print("özel izinsiz:", len(b), "token", goster(tok, b))
    print("ikisi de geri döner:", tok.decode(a) == s, tok.decode(b) == s)


def bolum7_gpt2(enc, dogrulama_tam):
    print("\n=== 7. GPT-2 birleşme tablosu kendi kodlayıcımızda ===")
    t0 = time.perf_counter()
    g = BaytBPE.tiktokenden(enc)
    print(f"yüklendi: {len(g.birlesmeler)} birleşme + 256 bayt + {len(g.ozel)} özel = "
          f"{g.boyut()} ({time.perf_counter() - t0:.1f} s)")
    print("ilk 5 birleşme:", [g.sozluk[i] for i in range(256, 261)])
    print("temel id'ler birim değil: bayt 0x21 '!' ->", g.bayt_id[0x21], "; bayt 0x20 ' ' ->",
          g.bayt_id[0x20])
    # ön bölme: kendi desenimiz ile tiktoken deseni aynı parçaları vermeli
    tdesen = re.compile(enc._pat_str)
    metinler = {"Shakespeare (tamamı)": dogrulama_tam, "TR": TR_METIN, "EN": EN_METIN,
                "zor": "  çift  boşluk\n\n\nsatır\t\tsekme  \n son   ",
                "kısaltma": "I'm can't they're we'll it's DON'T 1,234,567.89 $5 #tag @ad"}
    for ad, s in metinler.items():
        esit_bolme = tdesen.findall(s) == g.on_bol(s)
        biz = g.encode(s)
        tik = enc.encode(s, allowed_special=set())
        print(f"{ad:<22} ön bölme eşit: {esit_bolme} | token {len(biz):>7} vs {len(tik):>7}"
              f" | id dizisi eşit: {biz == tik} | decode eşit: {g.decode(biz) == s}")
    rng = random.Random(1)
    sozcuk = ["the", " cat", "ş", "ğı", "🙂", "語", " ", "\n", "123", "'s", "!!", "Ş", "é"]
    esit = sum(g.encode(s) == enc.encode(s, allowed_special=set())
               for s in ("".join(rng.choice(sozcuk) for _ in range(rng.randint(1, 40)))
                         for _ in range(3000)))
    print(f"rastgele 3000 dizge: {esit}/3000 id dizisi eşit (eşik: 3000)")
    s = "a<|endoftext|>b"
    print("özel token:", g.encode(s), enc.encode(s, allowed_special={"<|endoftext|>"}))
    return g


def bolum8_sikistirma(egitim, dogrulama, kayit_tok, g, enc):
    print("\n=== 8. Sıkıştırma oranı (bayt/token) ===")
    noktalar = [0, 44, 128, 256, 512, 768]
    nb_e = len(egitim[:200_000].encode())
    nb_d = len(dogrulama.encode())
    egri = []
    for k in noktalar:
        t = kayit_tok.kesik(k)
        oe = nb_e / len(t.encode(egitim[:200_000]))
        od = nb_d / len(t.encode(dogrulama))
        egri.append((256 + k, oe, od))
        print(f"sözlük {256 + k:>5}: eğitim {oe:.3f}  doğrulama {od:.3f} bayt/token")
    print(f"GPT-2 (50257) Shakespeare doğrulama: {nb_d / len(enc.encode(dogrulama)):.3f} bayt/token")
    tablo = []
    print(f"{'metin':<4}{'tokenizer':<14}{'kelime':>7}{'bayt':>6}{'token':>7}"
          f"{'bayt/tok':>9}{'tok/kel':>8}")
    for ad, s in [("TR", TR_METIN), ("EN", EN_METIN)]:
        kel = len(s.split())
        for tad, f in [("GPT-2", lambda x: enc.encode(x)), ("BPE-1024 (Sh)", kayit_tok.encode)]:
            n = len(f(s))
            nb = len(s.encode())
            tablo.append((ad, tad, nb / n, n / kel))
            print(f"{ad:<4}{tad:<14}{kel:>7}{nb:>6}{n:>7}{nb / n:>9.3f}{n / kel:>8.3f}")
    L = 2.0
    print(f"bayt başına bit örneği: L = {L} nat/token, oran {nb_d / len(kayit_tok.encode(dogrulama)):.3f}"
          f" -> {L / (nb_d / len(kayit_tok.encode(dogrulama)) * math.log(2)):.4f} bit/bayt")
    print(f"GPT-2: TR token sayısı / EN token sayısı = "
          f"{len(enc.encode(TR_METIN)) / len(enc.encode(EN_METIN)):.3f}")
    print("Türkçe uzun kelime:", goster(g, g.encode(" Çekoslovakyalılaştıramadıklarımızdan")))
    print("İngilizce kelime:  ", goster(g, g.encode(" understanding")))
    # gömme tablosu
    for ad, v, d in [("BPE-1024, d=384", 1024, 384), ("GPT-2 küçük, d=768", 50257, 768),
                     ("GPT-2 en büyük, d=1600", 50257, 1600)]:
        print(f"gömme tablosu {ad}: {v} x {d} = {v * d:,} parametre "
              f"({v * d * 4 / 2**20:.1f} MiB float32)")
    return egri, tablo


def bolum10_hatalar(g):
    print("\n=== 10. Tokenizasyon kaynaklı hatalar (GPT-2 tablosu) ===")
    for s in ["2024", " 2024", "12345", "1234567", " 3.14159", "127+677=804"]:
        ids = g.encode(s)
        print(f"{s!r:<16} -> {len(ids)} token {goster(g, ids)}")
    for s in ["hello", " hello", "Hello", " Hello", " HELLO"]:
        print(f"{s!r:<10} -> {g.encode(s)} {goster(g, g.encode(s))}")
    for s, harf in [(" strawberry", "r"), (" Mississippi", "s"), (" kitaplarımızdan", "a")]:
        ids = g.encode(s)
        print(f"{s!r}: {goster(g, ids)}; metinde {harf!r} sayısı {s.count(harf)}; "
              f"model {len(ids)} token görür")
    print("sondaki boşluk:", goster(g, g.encode("Once upon a")),
          "vs", goster(g, g.encode("Once upon a ")))


def ciz(egri, tablo):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=120)
    v = [e[0] for e in egri]
    ax.plot(v, [e[1] for e in egri], "o-", color="#2a6fdb", label="eğitim (ilk 200 000 karakter)")
    ax.plot(v, [e[2] for e in egri], "s--", color="#e07b00", label="doğrulama (son %10)")
    ax.set_xlabel("sözlük boyutu |V|")
    ax.set_ylabel("bayt / token")
    ax.set_title("Shakespeare üzerinde BPE: sözlük büyüdükçe sıkıştırma")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(CIKTI / "0002_sikistirma.png")
    plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.6), dpi=120)
    etiket = ["GPT-2", "BPE-1024 (Sh)"]
    for j, (olcu, baslik) in enumerate([(2, "bayt / token (büyük iyi)"),
                                        (3, "token / kelime (küçük iyi)")]):
        x = range(len(etiket))
        tr = [r[olcu] for r in tablo if r[0] == "TR"]
        en = [r[olcu] for r in tablo if r[0] == "EN"]
        axs[j].bar([i - 0.2 for i in x], en, 0.4, color="#2a6fdb", label="İngilizce")
        axs[j].bar([i + 0.2 for i in x], tr, 0.4, color="#e07b00", label="Türkçe")
        for i in x:
            axs[j].text(i - 0.2, en[i], f"{en[i]:.2f}", ha="center", va="bottom", fontsize=8)
            axs[j].text(i + 0.2, tr[i], f"{tr[i]:.2f}", ha="center", va="bottom", fontsize=8)
        axs[j].set_xticks(list(x))
        axs[j].set_xticklabels(etiket)
        axs[j].set_title(baslik, fontsize=10)
        axs[j].grid(axis="y", alpha=0.3)
    axs[0].legend(fontsize=8)
    fig.suptitle("Aynı içerik, iki dil: token verimi", fontsize=11)
    fig.tight_layout()
    fig.savefig(CIKTI / "0002_tr_en.png")
    plt.close(fig)
    print("\nPNG: 0002_sikistirma.png 0002_tr_en.png")


def main():
    import sys
    import tiktoken
    sys.stdout.reconfigure(encoding="utf-8")           # Windows konsolunda emoji ve CJK için
    t0 = time.perf_counter()
    CIKTI.mkdir(parents=True, exist_ok=True)
    print(f"tiktoken {tiktoken.__version__}, regex {re.__version__}")
    metin = VERI.read_text(encoding="utf-8")
    n = int(0.9 * len(metin))
    egitim, dogrulama = metin[:n], metin[n:]
    print(f"TinyShakespeare: {len(metin)} karakter; eğitim {len(egitim)}, doğrulama {len(dogrulama)}")
    bolum1_elle_ornek()
    bolum2_utf8()
    tok, _ = bolum3_egitim(egitim)
    bolum4_duzeyler(egitim, dogrulama, tok)
    bolum5_gidis_donus(tok, dogrulama)
    bolum6_on_bolme(egitim)
    enc = tiktoken.get_encoding("gpt2")
    g = bolum7_gpt2(enc, metin)
    egri, tablo = bolum8_sikistirma(egitim, dogrulama, tok, g, enc)
    bolum9_ozel(tok)
    bolum10_hatalar(g)
    ciz(egri, tablo)
    tok.kaydet(CIKTI / "0002_bpe_1024.json")
    print(f"kaydedildi: 0002_bpe_1024.json; yeniden yüklenen aynı id'leri verir: "
          f"{BaytBPE.yukle(CIKTI / '0002_bpe_1024.json').encode(dogrulama) == tok.encode(dogrulama)}")
    print(f"toplam süre: {time.perf_counter() - t0:.1f} s")


if __name__ == "__main__":
    main()
```

**Çıktı** (son çalıştırma, birebir):

```
tiktoken 0.14.0, regex 2026.11.30
TinyShakespeare: 1115394 karakter; eğitim 1003854, doğrulama 111540
=== 1. Elle örnek ===
ön bölme: ['alan', ' alan', ' kalan', ' kale']
baytlar : [[97, 108, 97, 110], [32, 97, 108, 97, 110], [32, 107, 97, 108, 97, 110], [32, 107, 97, 108, 101]]
birleşme 1: (97,108) = b'a'+b'l' -> 256 = b'al', sayı 4
birleşme 2: (97,110) = b'a'+b'n' -> 257 = b'an', sayı 3
birleşme 3: (256,257) = b'al'+b'an' -> 258 = b'alan', sayı 3
birleşme 4: (32,107) = b' '+b'k' -> 259 = b' k', sayı 2
encode('alan') = [258] ['alan']
encode('kalan') = [107, 258] ['k', 'alan']
encode(' kalan') = [259, 258] [' k', 'alan']
encode(' kale') = [259, 256, 101] [' k', 'al', 'e']
encode(' alanlar') = [32, 258, 108, 97, 114] [' ', 'alan', 'l', 'a', 'r']
doğru sıra ' kalan': [259, 258] [' k', 'alan']
ters sıra  ' kalan': [259, 256, 257] [' k', 'al', 'an']
ikisi de aynı metne çözülür: True
rütbe yolu = sıralı kural yolu: True
eğitim metni: 20 bayt -> 8 token
  WordPiece b' k': c(xy)=2, c(x)=3, c(y)=2, puan=0.3333
  WordPiece b'le': c(xy)=1, c(x)=4, c(y)=1, puan=0.2500
  WordPiece b'al': c(xy)=4, c(x)=7, c(y)=4, puan=0.1429
  WordPiece b'an': c(xy)=3, c(x)=7, c(y)=3, puan=0.1429
  WordPiece b'ka': c(xy)=2, c(x)=2, c(y)=7, puan=0.1429
  WordPiece b'la': c(xy)=3, c(x)=4, c(y)=7, puan=0.1071
  WordPiece b' a': c(xy)=1, c(x)=3, c(y)=7, puan=0.0476
Unigram Viterbi V[j]: [1.0, 0.25, 0.15, 0.0375, 0.05] bölümleme: ['alan']
  ['alan']: 0.050000
  ['al', 'an']: 0.030000
  ['a', 'l', 'an']: 0.005000
  ['al', 'a', 'n']: 0.003750
  ['a', 'la', 'n']: 0.003750
  ['a', 'l', 'a', 'n']: 0.000625

=== 2. Unicode ve UTF-8 ===
'a': U+0061 =     97 -> 1 bayt 61  ikili 01100001
'ş': U+015F =    351 -> 2 bayt C5 9F  ikili 11000101 10011111
'ğ': U+011F =    287 -> 2 bayt C4 9F  ikili 11000100 10011111
'€': U+20AC =   8364 -> 3 bayt E2 82 AC  ikili 11100010 10000010 10101100
'語': U+8A9E =  35486 -> 3 bayt E8 AA 9E  ikili 11101000 10101010 10011110
'🙂': U+1F642 = 128578 -> 4 bayt F0 9F 99 82  ikili 11110000 10011111 10011001 10000010
bayt sayısına göre kod noktası: {1: 128, 2: 1920, 3: 61440, 4: 1048576} toplam 1112064
elle tablo ile str.encode farkı: 0 (eşik: 0)
TR metin: 795 karakter, 882 bayt; EN metin: 871 karakter, 871 bayt

=== 3. Shakespeare üzerinde BPE eğitimi ===
1024 token'lık sözlük (768 birleşme): 22.2 s
   1. b' ' + b't' -> b' t'  (21591)
   2. b'h' + b'e' -> b'he'  (16418)
   3. b' ' + b'a' -> b' a'  (12054)
   4. b'o' + b'u' -> b'ou'  (11506)
   5. b' ' + b's' -> b' s'  (10960)
   6. b' ' + b'm' -> b' m'  (9581)
   7. b'i' + b'n' -> b'in'  (9531)
   8. b' ' + b'w' -> b' w'  (9469)
   9. b'r' + b'e' -> b're'  (8863)
  10. b'h' + b'a' -> b'ha'  (8723)
son 10 token: [b' res', b'ult', b'ress', b'akes', b'LUCIO', b'ier', b'os', b'ru', b' acc', b'ork']
en uzun token'lar: [b'GLOUCESTER', b' VINCENTIO', b'CORIOLANUS', b'ORIOLANUS', b' brother', b' RICHARD']

=== 4. Karakter, kelime, alt kelime ===
doğrulama: 111540 karakter, 111540 bayt
düzey         sözlük  dizi uz.  bayt/birim  bilinmeyen
karakter          65    111540       1.000           0
kelime         12569     26844       4.155        1231
BPE-1024        1024     49420       2.257           0
kelime düzeyi: bilinmeyen oranı 0.0459; eğitimde bir kez geçen kelime 5753 / 12569
bilinmeyen kelime örnekleri: ['affability', 'Cunning', 'sciences', 'Licio', 'Saving', 'petitioners', 'Baccare', 'Rheims']
  BPE: 'affability' -> [' af', 'f', 'ab', 'il', 'ity']
  BPE: 'Cunning' -> [' C', 'un', 'n', 'ing']
  BPE: 'sciences' -> [' s', 'ci', 'en', 'c', 'es']

=== 5. decode(encode(s)) == s ve geçersiz UTF-8 ===
Shakespeare doğrulama      49420 token, eşit: True
TR metin                     604 token, eşit: True
EN metin                     351 token, eşit: True
karışık                       69 token, eşit: True
rastgele 2000 dizge: 2000/2000 eşit (eşik: 2000)
'ş' -> [197, 159] baytlar C5 9F
yalnız ilk bayt [0xC5] çözülürse: '�'
strict: UnicodeDecodeError - unexpected end of data
tek başına geçerli UTF-8 olmayan token: 128 / 1024 (128 tek bayt, 0 çok baytlı)

=== 6. Ön bölmenin etkisi (ilk 100 000 karakter, 300 birleşme) ===
ön bölmesiz    süre   5.3 s | harf+noktalama karışık token:  39 | kelime sınırını aşan token:  14
   örnek: ['US:\n', 'IUS:\n', 'NIUS:\n', "'s ", 'INIUS:\n', 's, ', 'e, ', '.\n\nCO']
GPT-2 deseni   süre   1.9 s | harf+noktalama karışık token:   4 | kelime sınırını aşan token:   0
   örnek: ["'s", "'d", "'ll", "'t"]

=== 7. GPT-2 birleşme tablosu kendi kodlayıcımızda ===
yüklendi: 50000 birleşme + 256 bayt + 1 özel = 50257 (0.4 s)
ilk 5 birleşme: [b' t', b' a', b'he', b'in', b're']
temel id'ler birim değil: bayt 0x21 '!' -> 0 ; bayt 0x20 ' ' -> 220
Shakespeare (tamamı)   ön bölme eşit: True | token  338025 vs  338025 | id dizisi eşit: True | decode eşit: True
TR                     ön bölme eşit: True | token     397 vs     397 | id dizisi eşit: True | decode eşit: True
EN                     ön bölme eşit: True | token     180 vs     180 | id dizisi eşit: True | decode eşit: True
zor                    ön bölme eşit: True | token      26 vs      26 | id dizisi eşit: True | decode eşit: True
kısaltma               ön bölme eşit: True | token      27 vs      27 | id dizisi eşit: True | decode eşit: True
rastgele 3000 dizge: 3000/3000 id dizisi eşit (eşik: 3000)
özel token: [64, 50256, 65] [64, 50256, 65]

=== 8. Sıkıştırma oranı (bayt/token) ===
sözlük   256: eğitim 1.000  doğrulama 1.000 bayt/token
sözlük   300: eğitim 1.390  doğrulama 1.381 bayt/token
sözlük   384: eğitim 1.703  doğrulama 1.670 bayt/token
sözlük   512: eğitim 1.946  doğrulama 1.878 bayt/token
sözlük   768: eğitim 2.237  doğrulama 2.117 bayt/token
sözlük  1024: eğitim 2.450  doğrulama 2.257 bayt/token
GPT-2 (50257) Shakespeare doğrulama: 3.093 bayt/token
metintokenizer      kelime  bayt  token bayt/tok tok/kel
TR  GPT-2             106   882    397    2.222   3.745
TR  BPE-1024 (Sh)     106   882    604    1.460   5.698
EN  GPT-2             161   871    180    4.839   1.118
EN  BPE-1024 (Sh)     161   871    351    2.481   2.180
bayt başına bit örneği: L = 2.0 nat/token, oran 2.257 -> 1.2784 bit/bayt
GPT-2: TR token sayısı / EN token sayısı = 2.206
Türkçe uzun kelime: [b' \xc3', b'\x87', 'ek', 'oslov', 'aky', 'al', 'ı', 'la', 'ş', 't', 'ı', 'ram', 'ad', 'ı', 'k', 'lar', 'ı', 'm', 'ı', 'z', 'dan']
İngilizce kelime:   [' understanding']
gömme tablosu BPE-1024, d=384: 1024 x 384 = 393,216 parametre (1.5 MiB float32)
gömme tablosu GPT-2 küçük, d=768: 50257 x 768 = 38,597,376 parametre (147.2 MiB float32)
gömme tablosu GPT-2 en büyük, d=1600: 50257 x 1600 = 80,411,200 parametre (306.7 MiB float32)

=== 9. Özel token ===
eklenen id: 1024 sözlük boyutu: 1025
özel izinli : [115, 275, 46, 1024, 89, 280, 105] ['s', 'on', '.', '<|endoftext|>', 'Y', 'en', 'i']
özel izinsiz: 17 token ['s', 'on', '.', '<', '|', 'end', 'o', 'f', 't', 'e', 'x', 't', '|', '>', 'Y', 'en', 'i']
ikisi de geri döner: True True

=== 10. Tokenizasyon kaynaklı hatalar (GPT-2 tablosu) ===
'2024'           -> 2 token ['20', '24']
' 2024'          -> 1 token [' 2024']
'12345'          -> 2 token ['123', '45']
'1234567'        -> 3 token ['123', '45', '67']
' 3.14159'       -> 4 token [' 3', '.', '14', '159']
'127+677=804'    -> 5 token ['127', '+', '677', '=', '804']
'hello'    -> [31373] ['hello']
' hello'   -> [23748] [' hello']
'Hello'    -> [15496] ['Hello']
' Hello'   -> [18435] [' Hello']
' HELLO'   -> [47899, 46] [' HELL', 'O']
' strawberry': [' strawberry']; metinde 'r' sayısı 3; model 1 token görür
' Mississippi': [' Mississippi']; metinde 's' sayısı 4; model 1 token görür
' kitaplarımızdan': [' k', 'ita', 'pl', 'ar', 'ı', 'm', 'ı', 'z', 'dan']; metinde 'a' sayısı 3; model 9 token görür
sondaki boşluk: ['Once', ' upon', ' a'] vs ['Once', ' upon', ' a', ' ']

PNG: 0002_sikistirma.png 0002_tr_en.png
kaydedildi: 0002_bpe_1024.json; yeniden yüklenen aynı id'leri verir: True
toplam süre: 35.8 s
```

**Çıktıyı oku.**

- **1. bölüm:** elle bulunan dört birleşme, sayılar (4, 3, 3, 2) ve beş kodlama birebir çıkar. Ters sıra 3 token verir; iki yol aynı metne çözülür. Tarif A = Tarif B. 20 bayt → 8 token. WordPiece (␣,k)'yi seçer; Viterbi [alan], 0,05.
- **2. bölüm:** elle UTF-8 tablosu ile Python kodlayıcısı arasında 0 fark (eşik 0). Bayt sayısına göre dağılım elle türetilen 128, 1920, 61 440, 1 048 576'dır. Türkçe metin 795 karakter ama 882 bayttır: 87 karakter 2 bayttır.
- **3. bölüm:** ilk birleşme " t" (21 591 kez): İngilizcede kelime başı "t" ("the", "to", "that"). Son token'lar arasında "LUCIO" var: oyun metnindeki konuşmacı adları sık tekrarlanır. En uzun token'lar da adlardır ("GLOUCESTER"). Tokenizer derlemin kendine özgü yapısını öğrenir.
- **4. bölüm:** Bölüm 2'deki tablo. Bilinmeyen kelimeler BPE'de parçalara bölünür: " af", "f", "ab", "il", "ity". "ity" bir İngilizce ektir; BPE onu sıklıktan bulmuştur.
- **5. bölüm:** bütün gidiş-dönüş denetimleri eşit; 2000/2000 (eşik 2000). Yarım "ş" `'�'` verir; `strict` hata fırlatır. 128 token tek başına geçersizdir.
- **6. bölüm:** Bölüm 8'deki sayılar. Ön bölmeli eğitim daha hızlıdır (bu çalıştırmada 2,4 s ve 5,1 s): farklı parça sayısı az, parçalar kısa.
- **7. bölüm:** 50 000 birleşme + 256 + 1 = 50 257. İlk birleşmeler " t", " a", "he", "in", "re": Shakespeare'de öğrendiklerimize çok benzer. Bütün Shakespeare (338 025 token), TR, EN, boşluk ve kısaltma testleri, 3000 rastgele dizge: id dizileri `tiktoken` ile birebir aynı (eşik: tam eşitlik). Özel token: `[64, 50256, 65]` iki tarafta da.
- **8. bölüm:** *ρ* sözlükle artar ama azalan hızla: ilk 44 birleşme *ρ*'yu 1'den 1,38'e çıkarır; son 256 birleşme yalnız 2,12'den 2,26'ya. Eğitim ve doğrulama arası fark sözlükle büyür (1024'te 2,450 ve 2,257). GPT-2 Shakespeare'de 3,093 verir: 50 kat büyük sözlük, 1,37 kat daha iyi sıkıştırma. TR/EN tablosu Bölüm 11'dedir.
- **9. bölüm:** özel token id 1024 alır; sözlük 1025. İzinli kodlamada 7 token, izinsiz kodlamada "<|endoftext|>" 11 sıradan token'a bölünür; toplam 17. İki yol da metne geri döner.
- **10. bölüm:** Bölüm 13'teki sayılar.

![Sözlük boyutuna göre bayt/token oranı, eğitim ve doğrulama](gorsel/k2-sek-04.png)

*Şekil 4. Shakespeare'de BPE: sözlük boyutu |𝒱| ve sıkıştırma oranı *ρ* (bayt/token). Mavi: eğitim metni (ilk 200 000 karakter), turuncu kesikli: doğrulama (son %10). Eğri bu verilerde içbükeydir: seçilen ikilinin sayısı adımdan adıma artmaz ve hızla düşer, bu yüzden her birleşmenin kazancı azalır (Önerme 4: eğitim metninde kısalma = seçilen ikilinin sayısı). Bu deneysel bir gözlemdir, genel bir teorem değildir: sayı sabit kalsaydı *ρ* dışbükey olurdu. İki eğri arasındaki açıklık tokenizer'ın eğitim metnine uymasıdır.*

![Türkçe ve İngilizce aynı metinde bayt/token ve token/kelime](gorsel/k2-sek-05.png)

*Şekil 5. Aynı içeriğin Türkçe ve İngilizce yazımı; iki tokenizer. Sol: bayt/token (büyük iyi). Sağ: token/kelime (küçük iyi). GPT-2 İngilizcede kelime başına 1,12 token, Türkçede 3,75 token harcar. Shakespeare'de eğitilmiş küçük sözlük iki dilde de kötüdür, Türkçede daha kötüdür.*

### Sık yapılan hatalar

**Hata 1: Kodlamada kuralları yanlış sırayla uygulamak.** Belirti: kendi kodlayıcın `tiktoken`'dan daha çok token üretir; id'ler tutmaz; model saçma çıktı verir. Neden: kurallar sözlük sırasıyla, sıklığa göre ya da "en uzun token önce" diye uygulanmıştır. Elle örnekte ters sıra " kalan"ı 2 yerine 3 token yaptı. Düzeltme: her adımda dizideki en küçük rütbeli ikiliyi birleştir (Tarif B) ya da kuralları eğitim sırasıyla uygula (Tarif A). Kodlamada yeni metnin sıklığını kullanma.

**Hata 2: Token'ları tek tek decode edip birleştirmek.** Belirti: Türkçe ya da emoji içeren çıktıda `�` karakterleri; `strict` modda `UnicodeDecodeError`. Neden: bir karakterin baytları iki token'a bölünmüş olabilir (GPT-2'de " Ç" → " \xc3", "\x87"). Her token'ı ayrı çözmek yarım baytlar üretir. Düzeltme: önce bütün baytları uç uca ekle (`decode_bayt`), sonra bir kez çöz. Akış sırasında baytları tampona al; geçerli karakter tamamlanınca bas.

**Hata 3: Ön bölme desenini değiştirip eski birleşme tablosunu kullanmak.** Belirti: GPT-2 tablosuyla id'ler `tiktoken`'dan farklı çıkar; bazı parçalarda token sayısı artar. Neden: birleşmeler belirli parça sınırlarıyla öğrenildi. Desen farklı sınır çizerse ("'s" ayrılmazsa, boşluk kelimeye yapışmazsa) kurallar hiç görmediği dizilere uygulanır. Ayrıca `findall` eşleşmeyen karakteri sessizce atar: eksik bir desen metin kaybettirir. Düzeltme: tablo ile deseni birlikte sakla (`kaydet` deseni de yazar); deseni değiştirirsen yeniden eğit; dec(enc(*s*)) = *s* denetimini rastgele Unicode dizgeleriyle çalıştır.

**Hata 4: Kullanıcı metnindeki özel token dizgesini özel token'a çevirmek.** Belirti: kullanıcı "<|endoftext|>" yazınca model belgeyi bitmiş sanır ya da sohbet şablonu bozulur. Neden: `encode` her özel dizgeyi id'ye çeviriyor. Düzeltme: kullanıcı metnini `izinli_ozel="hicbiri"` ile kodla; özel token'ları yalnız şablonu kuran kod eklesin. `tiktoken` varsayılan olarak bu durumda hata verir.

**Hata 5: Tokenizer'ı modelle uyumsuz kullanmak.** Belirti: model yüklenir, kayıp ya da üretim anlamsızdır; bazen `index out of range`. Neden: farklı sözlük, farklı id sırası ya da eklenmemiş özel token. Gömme tablosunun *i*. satırı yalnız eğitimdeki tokenizer'ın *i*. token'ı için anlamlıdır. Düzeltme: tokenizer dosyasını model kontrol noktasıyla birlikte sakla; özel token eklediysen gömme tablosunu |𝒱|'ye göre büyüt; başlangıç kaybının ln|𝒱| olduğunu denetle (Ders 0008).

**Hata 6: Farklı tokenizer'lı modelleri token başına kayıpla karşılaştırmak.** Belirti: "1024'lük modelin kaybı 2,9, GPT-2 sözlüklü modelin 3,6; küçük sözlük daha iyi" sonucu. Neden: token'ların boyu farklı. Düzeltme: bpb = *L*/(*ρ* ln 2) ile çevir. Bu örnekte 1,854 ve 1,679 bpb: büyük sözlüklü model daha iyidir (Alıştırma 3).

**Hata 7: Eşitlik kuralını belirsiz bırakmak.** Belirti: eşitlikteki seçim sayma sırasına bağlıdır. Parçalar bir `set`'ten okunursa (karma tohumu her çalıştırmada değişir), sayım paralel yapılırsa ya da veri başka sırayla okunursa birleşme listesi değişir. Neden: `max(sayac, key=sayac.get)` eşitlikte ilk görülen ikiliyi seçer; bu, ekleme sırasına bağlıdır. Düzeltme: açık bir ikinci ölçüt koy (bizde küçük id çifti). Elle örnekte bu kural 2. birleşmeyi belirledi.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Bayt düzeyi BPE 768 birleşme öğrendi ve sonra bir özel token eklendi. Sözlük boyutu kaçtır?

a) 768

b) 1024

c) 1025

d) 769

**Soru 2.** Bir metinde (a, a) ikilisinin sayısı 5'tir. Metinde "a" yalnız tek bir koşu hâlinde, "aaaaaa" (6 a) olarak geçer. (a, a) birleşince metin kaç token kısalır?

a) 5

b) 3

c) 6

d) 2

**Soru 3.** "€" = `U+20AC`. UTF-8'de kaç bayttır ve ilk bayt hangi bitlerle başlar?

a) 2 bayt; `110`

b) 3 bayt; `110`

c) 4 bayt; `11110`

d) 3 bayt; `1110`

**Soru 4.** Model A: token başına kayıp 2,9 nat, *ρ* = 2,257. Model B: 3,6 nat, *ρ* = 3,093. Hangisi metni daha iyi modeller?

a) B; bpb 1,679 ve A'nınki 1,854

b) A; token başına kaybı daha düşük

c) Eşit; ikisi de aynı metin

d) Karşılaştırılamaz; sözlükler farklı

**Soru 5.** Birleşme listesi: 1. (a,b)→ab, 2. (b,c)→bc, 3. (ab,c)→abc. "abc" doğru kodlandığında ve kurallar ters sırayla (3, 2, 1) uygulandığında sonuçlar nedir?

a) İkisi de [abc]

b) Doğru: [abc]; ters: [a, bc]

c) Doğru: [a, bc]; ters: [abc]

d) Doğru: [ab, c]; ters: [a, bc]

### Kendin yap

1. **Elle BPE.** Metin `"ana anne anane nane"`. GPT-2 ön bölmesi ve küçük id çifti eşitlik kuralıyla üç birleşme öğren. Sonra "␣anane", "nane" ve "␣nane"yi kodla. Kodla denetle: `BaytBPE().egit(metin, 259)`. **Cevap:**  Parçalar: ana, ␣anne, ␣anane, ␣nane (her biri 1 kez). 1. adım: (a,n) = 1 + 1 + 2 + 1 = 5; (n,a) = 3; (n,e) = 3; (␣,a) = 2; (n,n) = 1; (␣,n) = 1. Seçim (a,n) → 256 "an". Diziler: [an, a], [␣, an, n, e], [␣, an, an, e], [␣, n, an, e]. 2. adım: (␣,an) = 2, (an,e) = 2, diğerleri 1. Eşitlik: (32, 256) < (256, 101) → 257 "␣an". Diziler: [an, a], [␣an, n, e], [␣an, an, e], [␣, n, an, e]. 3. adım: (an,e) = 2, diğerleri 1 → 258 "ane". Kodlama: "␣anane" → (␣,a,n,a,n,e) → (␣,an,an,e) → (␣an,an,e) → (␣an, ane). "nane" → (n,an,e) → (n, ane). "␣nane" → (␣, n, an, e) → kural 2 uygulanmaz → (␣, n, ane): 3 token. Kod aynı sonucu verir: [b' an', b'ane'], [b'n', b'ane'], [b' ', b'n', b'ane'].
2. **Rakamları tek tek bölen desen.** `GPT2_DESENI`'nde ` ?\p{N}+` yerine `\p{N}` yaz (her rakam ayrı parça, boşluk rakama yapışmaz). "Yıl 2024, fiyat 1234567 TL" metnini iki desenle böl. Bu desenle eğitilen bir BPE'de "2024" en çok kaç token olabilir? Neden bazı modeller bunu seçer? Yeni desenle GPT-2 tablosunu kullanmak neden yanlıştır? **Cevap:**  Eski desen: ['Yıl', ' 2024', ',', ' fiyat', ' 1234567', ' TL']. Yeni desen: ['Yıl', ' ', '2', '0', '2', '4', ',', ' fiyat', ' ', '1', '2', '3', '4', '5', '6', '7', ' TL']. Her rakam ayrı parça olduğu için BPE rakamları birleştiremez: "2024" her zaman 4 token, her basamak kendi token'ı. Kazanç: basamak konumu tutarlıdır; toplama gibi işlemleri öğrenmek kolaylaşır. Bedel: sayılar daha çok token tutar. GPT-2 tablosu eski sınırlarla öğrenildi (" 2024" tek token); yeni desenle o kurallar hiç uygulanmaz ve id dağılımı eğitimdekinden farklı olur (Hata 3).
3. **Bayt başına bit ile karşılaştırma.** Ders 0008'de iki küçük model eğitildiğini düşün. A: kendi 1024'lük BPE'n, doğrulama kaybı 2,9 nat/token, *ρ* = 2,257. B: GPT-2 tokenizer'ı, 3,6 nat/token, *ρ* = 3,093. (a) Her birinin bpb değerini hesapla. (b) Hangisi daha iyi? (c) B'nin perplexity'si A'nınkinden büyük olduğu hâlde bu nasıl olur? **Cevap:**  (a) A: 2,9/(2,257·0,693147) = 2,9/1,564433 = 1,8537 bpb. B: 3,6/(3,093·0,693147) = 3,6/2,143903 = 1,6792 bpb. (b) B: bayt başına daha az bit. (c) Perplexity token başınadır: A'da `e^(2,9) = 18,2`, B'de `e^(3,6) = 36,6`. B'nin token'ları ortalama 3,093 bayttır; bir token'ı tahmin etmek daha çok bilgi taşır. Bayt başına bakınca B daha iyidir. Token başına ölçü ancak aynı tokenizer'la anlamlıdır (Hata 6).

**Medium yazısı fikri.** Başlık: "Türkçe neden iki kat pahalı? Sıfırdan BPE ve token verimi". Üç şekil: (1) Şekil 3 gibi "alan alan kalan kale" üzerinde adım adım birleşme; (2) Şekil 4'teki sıkıştırma eğrisi; (3) Şekil 5'teki Türkçe-İngilizce karşılaştırma ve " kitaplarımızdan"ın 9 token'a bölünmesi.

## Cevaplar

### Konu 1: Dil modelleme ve n-gram modelleri

#### Önce hatırla

**Soru 1.** Aynı şeydir. Veri `y_1, …, y_N`, model *q* ise −(1/*N*) Σₙ ln *q*(*y*ₙ) ampirik dağılım `p_D` ile model arasındaki çapraz entropi `H(p_D, q)`'dur. Bu dersteki dil modeli kaybı da budur; tek fark, *q*'nun bir önceki token'lara koşullu olmasıdır ([Aşama 3, Ders 0003](../../asama-3/lessons/0003-kayip-fonksiyonlari.html)).

**Soru 2.** Perplexity *e*ᴴ'dir; *H* bit ise 2ᴴ. İkisi aynı sayıdır. Düzgün dağılımda *H* = ln *C*, perplexity *C*'dir ([Aşama 1, Ders 0006](../../asama-1/lessons/0006-bilgi-kurami-entropi-kl.html)). Bu derste aynı sonucu bir dil modelinin test perplexity'si için ispatlayacağız.

**Soru 3.** `∂(−ln q_y)/∂z_v = q_v − 𝟙[v = y]`. Gradyan "tahmin eksi one-hot hedef"tir ([Aşama 3, Ders 0007](../../asama-3/lessons/0007-softmax-capraz-entropi-gradyani.html)). Bölüm 14'te bigram sinir ağının gradyanını bu sonuçtan çıkaracağız.

#### Kendini sına

**Soru 1: c)** Doğru: *p*(*A*, *B*) = *p*(*B*)*p*(*A* | *B*) tanımını tümevarımla uygulamak yeter. Bağımsızlık unigram modelini, Markov varsayımı n-gram modelini verir; ikisi de zincir kuralının *yaklaşımıdır*.

**Soru 2: b)** Doğru: (c+1)/(c(u)+|𝒱|) = (48+1)/(50+27) = 49/77. 0,96 MLE'dir. 49/51 paydayı yalnız 1 artırır ve normalize değildir. Laplace kütlenin yaklaşık üçte birini (25/77 = 0,325) görülmeyen 25 harfe dağıttı: küçük *c*(*u*) ve büyük |𝒱|'de çok saldırgandır.

**Soru 3: d)** Doğru: bit cinsinden *L*₂ için PPL `= 2^(L_2)`. Nat cinsinden yazarsak *L* = 1,5 ln 2 = 1,04 nat ve `e^(1,04) = 2,83`; aynı sayı. `e^(1,5)` birimi karıştırır.

**Soru 4: a)** Doğru: her token'a 1/256 veren model tam 256 alır (Bölüm 10). 300, modelin test token'larına ortalamada düzgünden az olasılık verdiğini söyler; mümkün ama kötü bir sonuçtur (elle örnekte 3,27 > 3). Eğitim PPL'i hakkında bilgi yoktur.

**Soru 5: c)** Doğru: *n*ᵤ = 1 olduğundan gradyan 1/*N* ile ölçeklenir. Kodda "$" satırı 50 000 adımda neredeyse yerinde kaldı (en büyük fark 0,955). Ağırlıklı KL'de bu satırın ağırlığı 1/*N*'dir; toplam kayıp yine sayım çözümüne yaklaşır.

### Konu 2: BPE tokenizasyonu sıfırdan

#### Önce hatırla

**Soru 1.** Her token'a 1/|𝒱| olasılık verilir. Token başına kayıp L = −ln(1/|𝒱|) = ln|𝒱|. Perplexity exp(L) = |𝒱|. Bu derste sözlük boyutunu biz seçeceğiz. Sözlük 1024 ise eğitimsiz modelin kaybı ln 1024 = 6,93 nat olur; GPT-2'nin 50 257'lik sözlüğünde 10,82 nat.

**Soru 2.** log₂ *x* = ln *x*/ln 2. O hâlde `L_bit = L_nat/ln 2 ≈ 1,4427 L_nat`. Bölüm 10'da bu dönüşümle bayt başına bit ölçüsünü türeteceğiz.

**Soru 3.** Token'ın boyu farklıdır. Uzun token'lı model aynı metni daha az token'la yazar; her tahmin daha zordur, kaybı token başına daha yüksek çıkar. Ortak birim gerekir: metnin baytı. Bu yüzden bayt başına bit kullanılır. Bu ders o ölçünün paydasını, yani tokenizer'ın sıkıştırma oranını hesaplar.

#### Kendini sına

**Soru 1: c)** Doğru: 256 + 768 + 1 = 1025. Her birleşme tam bir token ekler (Sennrich §3.2); temel sözlük 256 bayttır; özel token ayrıca eklenir. Kodun 9. bölümü 1025 basar. 1024 özel token'ı unutur; 768 ve 769 temel baytları unutur.

**Soru 2: b)** Doğru: ℓ = 6 uzunluklu koşu ℓ − 1 = 5 ikili sayar ama soldan sağa çakışmasız değiştirme ⌊6/2⌋ = 3 kez yapılır: [aa, aa, aa]. Uzunluk 6'dan 3'e iner (Önerme 4). "5" yalnız *x* ≠ *y* olsaydı doğruydu.

**Soru 3: d)** Doğru: `0x20AC` = 8364, `0x800`–`0xFFFF` aralığında: 3 bayt, ilk bayt `1110zzzz`. Kod `E2 82 AC` verir; `E2` = `11100010`. 2 bayt yalnız `0x7FF`'e kadar yeter (11 bit); 4 bayt `0x10000`'dan başlar.

**Soru 4: a)** Doğru: bpb = *L*/(*ρ* ln 2). A: 2,9/(2,257·0,6931) = 1,854. B: 3,6/(3,093·0,6931) = 1,679. B bayt başına daha az bit harcar. Token başına kayıp tokenizer'a bağlıdır; bpb ortak birimdir, bu yüzden karşılaştırma mümkündür.

**Soru 5: b)** Doğru sıra: kural 1 → [ab, c]; kural 2 uygulanmaz ((b,c) yok); kural 3 → [abc]. Ters sıra: kural 3 uygulanmaz ((ab,c) yok); kural 2 → [a, bc]; kural 1 uygulanmaz. Aynı metin, farklı token dizisi (Bölüm 6). [ab, c] yalnız 1. kuraldan sonraki ara durumdur.

## Ders özeti

- Dil modeli *p*(*x*₁, …, *x*T) olasılığını zincir kuralıyla ayrıştırır; bigram modelinde MLE *c*(*u*, *w*)/*c*(*u*)'dur. Üç kelimelik derlemde (|𝒱| = 3) test ".ab." için MLE'nin PPL değeri 2,289428'dir; Laplace ile 2,537221'e çıkar. ".aab." MLE'de sonsuz, Laplace'ta 3,269966'dır. Kneser-Ney (*d* = 0,75) ".ab." için 2,567244 verir; düzgün modelin PPL değeri |𝒱|'dir.
- Bayt düzeyi BPE 256 temel token ile başlar ve bilinmeyen token'ı ortadan kaldırır. "alan alan kalan kale" üzerinde dört birleşme (256 "al", 257 "an", 258 "alan", 259 "␣k") 20 baytı 8 token'a indirir; sıkıştırma oranı 20/8 = 2,5'tir. Eşitlikte küçük id çifti seçilir; kodlamada birleşme sırası sonucu değiştirir.

## Gezinme

- Önceki ders: yok
- Sonraki ders: Derin Öğrenme 7.2 — Dikkat ve konum kodlama (yakında)
- Aşama dizini: [Derin Öğrenme 7 — Transformer, LLM ve görü-dil modelleri: dizin](https://rose-omer.github.io/ml-yol-haritasi/asama-7/index.html)
- Kod (depo): [https://github.com/rose-omer/ml-yol-haritasi](https://github.com/rose-omer/ml-yol-haritasi)

## Kaynaklar

Kaynak 1: [Jurafsky, Martin — Speech and Language Processing, 3. baskı taslağı](https://web.stanford.edu/~jurafsky/slp3/) — Konu 1: (19 Ağustos 2026 taslağı), Böl. 3 "N-gram Language Models": §3.1 zincir kuralı ve Markov varsayımı, Denklem (3.3)-(3.9) (s. 69-71); §3.1.2 MLE, Denklem (3.10)-(3.12) ve dipnot 1 (bitiş simgesi) (s. 71); §3.1.3 log olasılık, Denklem (3.13) (s. 73); §3.3 perplexity, Denklem (3.14)-(3.17) ve dipnot 2 (s. 76-77); §3.3.1 ağırlıklı dallanma çarpanı, Denklem (3.18)-(3.21) (s. 77-78); §3.4 örnekleme ve Şekil 3.3 (s. 78-79); §3.5 genelleme ve aşırı öğrenme (s. 79); §3.6 sıfırlar ve yumuşatma; §3.6.1 Laplace, Denklem (3.24)-(3.27); §3.6.2 add-k, Denklem (3.28); §3.6.3 ara değerleme, Denklem (3.29)-(3.30); §3.6.4 stupid backoff, Denklem (3.31) (s. 81-85); §3.7 perplexity ve çapraz entropi, Denklem (3.32)-(3.42) (s. 85-88); Tarihsel notlar: Modified Interpolated Kneser-Ney (Chen ve Goodman) ve n-gram'ın iki temel sorunu (s. 89). Konu 2: , Böl. 2: §2.3.1 kod noktası; §2.3.2 UTF-8 ve Şekil 2.5 (kodlama tablosu, kendi kendini eşleme); §2.4 alt kelime tokenizasyonu, BPE ve ULM (dipnot 2: SentencePiece); §2.4.1 BPE eğitimi, Şekil 2.6; §2.4.2 BPE kodlayıcı (kurallar öğrenme sırasıyla, test sıklıkları kullanılmaz); §2.4.3 BPE uygulamada (bayt düzeyi BPE, geçersiz UTF-8 dizileri, ön bölme, sayıların 3 rakamlık parçaları, İspanyolca örneğinde çok dilli verimsizlik).

Kaynak 2: [Murphy — Probabilistic Machine Learning: An Introduction (PML1)](https://probml.github.io/pml-book/book1.html) — Konu 1: : §3.6.1.2 Markov zinciri ve *M*. mertebe Markov modeli, Denklem (3.107)-(3.109) (s. 101-102); §4.2.4 kategorik dağılımın MLE'si, Lagrange çarpanıyla, Denklem (4.26)-(4.31) (s. 111); Laplace'ın ardıllık kuralı, Denklem (4.131); §4.6.3.4 Dirichlet-kategorik sonsal öngörü, Denklem (4.161)-(4.163) ve add-one bağı.

Kaynak 3: [Radford ve ark. — Language Models are Unsupervised Multitask Learners (GPT-2)](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) — Konu 1: : §3.1 dil modelleme (log-olasılığı kanonik birim sayısına bölme, ters çevrilebilir de-tokenizer), Tablo 3 (enwik8 BPB, text8 BPC). Konu 2: . §2.2 Input Representation: UTF-8 bayt dizisi, kod noktası BPE'sinin 130 000'i aşan temel sözlüğü, 256'lık bayt temel sözlüğü, "dog. dog! dog?" sorunu ve karakter sınıfları arası birleşmenin engellenmesi, boşluk istisnası; §2.3: sözlüğün 50 257'ye genişletilmesi.

Kaynak 4:  — Konu 1: Adla anılanlar (bu aşamanın kaynak klasöründe değil): Bengio ve ark. (2003) ileri beslemeli sinir dil modeli; Chen ve Goodman (1999) Kneser-Ney karşılaştırması. SLP3 bunları Böl. 3 Tarihsel notlarında anar.

Kaynak 5: [Sennrich, Haddow, Birch — Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909) — Konu 2: (ACL 2016; arXiv 1508.07909v5). §3.2 Byte Pair Encoding: algoritmanın tanımı, parça sınırını aşmayan ikililer, sıklıkla ağırlıklı sözlük, "son sözlük = başlangıç + birleşme sayısı"; Algoritma 1 (Python uygulaması); Şekil 1 (low, lowest, newer, wider örneği ve kelime sonu sembolü); test anında öğrenilmiş işlemlerin uygulanması ve dipnot 3 (test anında bilinmeyen semboller yalnız bilinmeyen karakterler ve bütün geçişleri birleşmiş semboller olabilir, ör. "safeguar").

Takıldığın adımı yorumlara yaz; ders numarasını ve adımı belirt.
