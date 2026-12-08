# Derin Öğrenme 7.4 — Ön eğitim: veri hattı, ölçekleme yasaları ve kararlılık

Derin Öğrenme Türkçe · Aşama 7 · Ders 7.4 · Okuma süresi: yaklaşık 269 dk

**Bu dersin sonunda:**

- Ön eğitim verisinin hattını (metin çıkarma, dil tanıma, sezgisel ve model tabanlı kalite filtresi, tekilleştirme, karışım, bulaşma tespiti) açıklar; MinHash'in Jaccard'ı tahmin ettiğini ispatlar, LSH bantlama eşiğini hesaplarsın.
- Eğitim hesabını *C* ≈ 6*ND* olarak türetir, kuvvet yasasını uydurur, Chinchilla yüzeyinden hesap-optimal *N*\* ve *D*\*'ı Lagrange ile çıkarır, çıkarım maliyetinin aşırı eğitim kararına etkisini yorumlarsın.
- Kayıp sıçramasının belirtilerini ve izlenecek istatistikleri sayar; QK-norm, z-kaybı, logit yumuşak kesme, WSD çizelgesi ve bfloat16 birikim duyarlığının rolünü açıklarsın.
- Küçük metin derleminde filtre, MinHash + LSH ve parçalı token dosyası kodunu; farklı boyutlu GPT'lerle kuvvet yasası uydurmayı; QK-norm ve z-kaybı eklenmiş GPT'nin kararlılık deneyini çalıştırırsın.

## Bu derste

- Konu 1: Ön eğitim verisi ve veri hattı
- Konu 2: Ölçekleme yasaları ve hesap bütçesi
- Konu 3: Ön eğitimde kararlılık

## Konu 1: Ön eğitim verisi ve veri hattı

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 0002 ve 0008).** BPE token'ları neden bir kez üretilip `uint16` dosyasında saklanır? Bu depolama hangi sözlük boyutuna kadar çalışır?

**Soru 2 (Ders 0004).** paketlenmiş bir dizide "belge sınırı maskesi" ne yapar? Maske olmazsa ne olur?

**Soru 3 (Ders 0008).** 0008'de eğitim verisi kaç kez görüldü? Bu sayı neden büyük bir sorundur?

### Neden gerekli

Model mimarisi bir yana, bir dil modelinin davranışını büyük ölçüde okuduğu veri belirler. Üç örnek, FineWeb makalesinden (2406.17557):

- **Metin çıkarma modeli değiştirir.** Common Crawl'ın hazır düz metin dosyaları (WET) menü ve altbilgi metni taşır. Aynı sayfaları WARC dosyasından `trafilatura` ile çıkarmak, yalnız dil süzgeciyle bile, daha iyi bir model verir (FineWeb Şekil 1 ve §3.2).
- **Tekilleştirmenin kapsamı önemlidir.** 96 anlık görüntünün hepsini birlikte tekilleştirmek en eski anlık görüntünün %90'ını attı; geriye kalan %10 atılan %90'dan daha kötü çıktı (FineWeb §3.4). Her anlık görüntüyü ayrı tekilleştirmek 20 trilyon token verdi ve RefinedWeb'e eşit sonuç aldı.
- **Eğitsel değer puanı.** FineWeb-Edu, Llama-3-70B'nin 0-5 arası puanlarını taklit eden küçük bir sınıflandırıcıyla süzüldü. 1,71 milyar parametreli, 350 milyar token'lık deneyde MMLU %33'ten %37'ye, ARC %46'dan %57'ye çıktı (FineWeb §4).

Hat ayrıca üç yaşamsal soruyu çözer. Birincisi: aynı belge ya da aynı test sorusu eğitim verisinde varsa model onu ezberler ve ölçüm yalan söyler (bulaşma, Bölüm 11). İkincisi: veri bitince ne yapılır; kaç epoch'a kadar tekrar işe yarar (Bölüm 10). Üçüncüsü: eğitim çökerse ya da yarıda kesilirse aynı veri sırasıyla devam edilebilir mi (Bölüm 13).

Gösterim: *n* belgedeki sözcük sayısı ya da n-gram boyu (bağlamdan okunur), *w* shingle boyu (5), *J*(*A*, *B*) Jaccard benzerliği, *s* benzerlik (*J*'nin yerine geçen değişken), *k* hash işlevi sayısı, *b* bant, *r* satır (*k* = *br*), *D* eğitimde görülen token sayısı, *n*ᵢ *i*. veri kümesinin token sayısı, *w*ᵢ karışım ağırlığı, *e*ᵢ epoch, *N* gömme dışı parametre sayısı, *T* bağlam uzunluğu. Kayıp *L* (Aşama 3 sözlüğü).

### Sezgi

**Veri kaynakları.** Ön eğitim verisi birkaç alandan gelir; her alanın işi ayrıdır. Web (Common Crawl): en büyük ve en gürültülü kaynak; FineWeb 96 anlık görüntüden 15 trilyon token çıkarır (§3.7), GPT-3'te süzülmüş Common Crawl 410 milyar token ve karışımın %60'ıdır (Tablo 2.2). Kitap: uzun, tutarlı metin; GPT-3'te Books1 (12 milyar) ve Books2 (55 milyar), Chinchilla'da Books karışımın %30'u (Tablo A1). Kod: Chinchilla'da GitHub karışımın %4'ü (142 milyon belge). Ansiklopedi: küçük ama temiz; Vikipedi GPT-3'te %3, Chinchilla'da %1. Akademik metin (makale arşivleri): bilgi yoğunluğu yüksektir; FineWeb-Edu'nun etiket istemi, LLM arXiv gibi teknik sayfaları kayırmasın diye ilkokul-ortaokul düzeyine odaklanır (§4); GPT-3 ve Chinchilla karışımlarında ayrı bir kalem değildir. Alan ağırlıkları Bölüm 9'da hesaplanır. Bu derste yalnız web benzeri sayfalar ve metin kuralları kodlanır; kod ve kitap alanlarının kendi süzgeçleri (dosya uzantısı, lisans, bölüm yapısı) kapsam dışıdır.

Hat bir süzgeç zinciridir. Her adım belge sayısını azaltır; sıra önemlidir, çünkü pahalı adımlar ucuz adımlardan sonra gelir. Şekil 1, bu dersin kodunda 1610 sayfalık sentetik bir taramanın her adımdan nasıl geçtiğini gösterir. Sayfalar gerçek metinden (Türkçe Vikipedi, TinyShakespeare'in eğitim kısmı) yapılır; araya bilinen gürültü, kopya ve kişisel veri koyulur. Böylece her adımın doğru yaptığı ve kaçırdığı şey ölçülebilir.

![Veri hattı: çekilen sayfadan temiz belgeye sekiz adım](gorsel/k1-sek-01.png)

*Şekil 1. Sentetik taramanın hattı. Kutudaki sayı o adımdan sonra kalan belge sayısıdır ([Bölüm 7d çıktısı](#kod)). Mavi: ucuz kural adımları. Turuncu: yakın kopya adımı. Yeşil: model tabanlı kalite. Tam eşleşme 90 kopyayı, yakın eşleşme 24 sayfayı atar; sezgisel süzgeç 240 sayfayı atar.*

Tekilleştirmenin sezgisi şudur. İki belge "ne kadar benzer" sorusunu, belgeleri kümeye çevirerek (5 ardışık sözcüklük parçalar, "shingle") ve kümelerin kesişim oranına bakarak yanıtlarız. Bu oran Jaccard benzerliğidir. Milyarlarca çifti karşılaştırmak imkânsızdır. MinHash, her belgeyi 112 sayılık bir imzaya indirir ve iki imzanın *eşit hücre oranı* Jaccard'ı verir. LSH bantlama imzayı 14 parçaya böler ve yalnız bir parçası tamamen eşit çıkan çiftleri aday sayar. Yüksek benzerlik çifti büyük olasılıkla bir parçada eşit çıkar; düşük benzerlik çifti çıkmaz. Aday olasılığı benzerliğin S şeklinde bir fonksiyonudur (Şekil 2).

![LSH aday olasılığı eğrileri](gorsel/k1-sek-02.png)

*Şekil 2. Aday olasılığı 1 − (1 − *s*ʳ)ᵇ. Mavi: FineWeb'in 14 bant × 8 satır (112 hash) düzeni. Turuncu: RefinedWeb'in 450 × 20 (9000 hash) düzeni. Noktalar FineWeb makalesinin Ek E.1'deki dört değeridir (*s* = 0,70; 0,75; 0,80; 0,85 için %56; %77; %92; %98,8). Kesikli çizgi *s* = 0,75. Çok hash, daha dik eğri verir ama her belge için 9000 değer hesaplanır ve saklanır.*

Son sezgi: veri kararlarının çoğu bir *eşik* kararıdır. Hangi satır oranı "çok düşük"? Hangi benzerlik "kopya"? Kaç epoch "çok fazla"? FineWeb bu eşikleri iyi ve kötü belge kümelerinin histogramına bakarak seçti (§3.6). Biz de aynısını yapacağız ve hazır bir eşiği başka bir veriye kopyalamanın bedelini ölçeceğiz.

### Matematik: adım adım

Bölüm numaraları kod çıktısındaki numaralarla aynıdır. Kaynak göstergeleri: FineWeb = 2406.17557 (§ makale bölümü, Ek E.1 vb.), GPT-3 = 2005.14165, Kaplan = 2001.08361, Chinchilla = 2203.15556.

#### 3. HTML'den metin çıkarma

Common Crawl iki biçim yayımlar. WARC dosyası sayfanın ham HTML'sini ve istek bilgisini taşır. WET dosyası aynı sayfanın düz metin hâlidir. FineWeb §3.2, WET'in gereğinden fazla menü ve kalıp metin taşıdığını bulur; WARC'tan `trafilatura` ile çıkarılan metin daha iyi modeller verir. Bu derste küçük bir çıkarıcı yazarız ve iki kip karşılaştırırız:

- **ham** (WET benzeri): yalnız `script`, `style` ve `title` atılır; kalan her metin tutulur.
- **yoğun** (`trafilatura`'nın yönünde bir basitleştirme): `nav`, `header`, `footer`, `aside` içindeki ve `cookie` sınıflı bloklar atılır. Ayrıca bir bloğun bağlantı yoğunluğu `ρ = ℓ_bağ/ℓ ≥ 0,5` ise blok atılır; ℓ bloğun karakter sayısı, `ℓ_bağ` bunun `<a>` içindeki kısmıdır. Menü satırları neredeyse tamamen bağlantıdır; paragraflar değildir.

Ölçüt: çıkarılan her satırı gerçek (şablonsuz) belge satırlarıyla karşılaştırırız. Karakter kesinliği = doğru satırların karakteri / çıkarılan karakter; anma = bulunan gerçek karakter / gerçek karakter. Sentetik şablon temizdir; gerçek sayfalarda iş çok daha zordur. Sayılar yalnız yöntemin mantığını gösterir.

#### 4. Dil tanıma: fastText mimarisi

fastText sınıflandırıcısı (FineWeb §3.3) üç adımdır. (i) Metni özellik kümesine çevir: sözcükler ve her sözcüğün <w> biçiminde 2-4 karakterlik parçaları. (ii) Her özelliği bir kovaya hash'le: h(f) = crc32(f) mod 2¹⁶. Sözlük yoktur; çakışmalar kabul edilir. (iii) Kova gömmelerinin ortalamasını doğrusal bir katmana ver:

![Formül: v = \frac{1}{|F|}\sum_{f\in F} E_{h(f)}, \qquad p = \mathrm{softmax}(Wv + c), \qquad L = -\ln p_y .](gorsel/k1-form-01.png)

`E ∈ ℝ^(2^16×16)`, *W* ∈ ℝ²ˣ¹⁶. Parametre sayısı 65 536·16 + 2·16 + 2 = 1 048 610; kodun çıktısı da aynısını yazar. Model, ortalamadan sonra doğrusal olduğu için yavaş bir dil modeli değil, bir "torba" sınıflandırıcıdır; milyarlarca belgede CPU'da çalışır.

Güven `max_y p_y`'dir. FineWeb İngilizce'yi "en olası etiket İngilizce ve skor ≥ 0,65" ise tutar (§3.3). Dil oranı, etiketlerin sayımıdır: bizim taramada 1610 sayfanın 474'ü (%29,4) Türkçe, 1136'sı (%70,6) İngilizce çıkar; gerçek taramada bu oranlar dil başına izlenir ve hedef karışımı belirler. Sınıflandırıcı yalnız iki dili ayırdığı için bizim taramada her sayfa yüksek güven alır; gerçek sistemde 100'den fazla dil, kısa ve gürültülü metin vardır.

#### 5. Sezgisel kalite süzgeçleri

Üç belge ölçütü FineWeb §3.6'dan alınmıştır. 𝒮 belgenin boş olmayan satırları, |*s*| satırın karakter sayısıdır:

![Formül: \rho_{\text{nokta}} = \frac{|\{s : s \text{ nokta, ünlem, soru işareti ya da tırnakla biter}\}|}{|\mathcal{S}|}, \quad \rho_{\text{kopya}} = \frac{\sum_{s:\,\#s>1} |s|\,\#s}{\sum_{s} |s|}, \quad \rho_{\text{kısa}} = \frac{|\{s : |s| < 30\}|}{|\mathcal{S}|} .](gorsel/k1-form-02.png)

#*s* satırın belgedeki tekrar sayısıdır. FineWeb'in seçtiği eşikler: *ρ*ₙₒₖₜₐ ≤ 0,12 olanlar (token'ların %10,14'ü), `ρ_(kopya) ≥ 0,1` olanlar (%12,47) ve `ρ_(kısa) ≥ 0,67` olanlar (%3,73) atılır; üçü birlikte token'ların yaklaşık %22'sini atar ve toplu skoru yaklaşık %1 yükseltir (§3.6). C4'ün "noktalamayla bitmeyen satırı at" kuralı tek başına en büyük iyileşmeyi verir ama token'ların yaklaşık %30'unu atar; FineWeb onu kullanmaz (§3.5). Diğer C4 kuralları: "lorem ipsum" ve küme parantezi { içeren belgeyi at.

**Eşik nasıl seçilir.** FineWeb iki veri kümesi karşılaştırır: iyi ve kötü kaliteli kabul ettiği iki sürüm. Ölçütün histogramına bakar; kötü kümenin yoğun olduğu, iyi kümenin seyrek olduğu aralığa eşik koyar. Örnek: *ρ*ₙₒₖₜₐ < 0,12 aralığında kötü kümenin belge yoğunluğu çok daha yüksektir (§3.6). Bu bir *veriye bağlı* karardır: eşik, ölçüldüğü dağılımın dışına taşınmaz. Kodda bunu görürüz. FineWeb'in üç eşiği konuşma biçimli metinde (Shakespeare'de her konuşma "ROMEO:" gibi kısa bir satırla başlar) iyi belgelerin %17,20'sini atar. Biz eşiği iyi belgelerin %30'una bakarak, en uç değerin %5 ötesine koyarız; ayrılmış iyi belgelerde yanlış ret %0,80'e iner.

Heuristik süzgeç bir şeyi yakalayamaz: dilbilgisi olmayan ama noktalaması düzgün metin ("kelime salatası"). Bu 40 sayfa üç süzgeçten de geçer. Onları bir sonraki adım, model tabanlı kalite yakalar.

#### 6. Model tabanlı kalite

**GPT-3 (Ek A).** Yüksek kalite için WebText, Vikipedi ve kitap derlemi "pozitif"; süzülmemiş Common Crawl "negatif" alınır. Lojistik regresyon (Spark'ın `HashingTF` özellikleriyle) her belgeye *s* ∈ [0, 1] puanı verir. Belge şu koşulla tutulur:

![Formül: \texttt{np.random.pareto}(\alpha) > 1 - s, \qquad \alpha = 9 .](gorsel/k1-form-03.png)

*Türetme.* NumPy'nin `pareto` işlevi Lomax (Pareto II) dağılımından örnek alır: `P[X > t] = (1 + t)^(−α)`, *t* ≥ 0. *t* = 1 − *s* ∈ [0, 1] koyalım:

![Formül: P[\text{tut}] = P[X > 1-s] = \big(1 + (1-s)\big)^{-\alpha} = (2 - s)^{-\alpha} .](gorsel/k1-form-04.png)

*s* = 1 için 1; *s* = 0,8 için 2 − *s* = 1,2 olduğundan 1,2⁻⁹ = 0,1938; *s* = 0,5 için 1,5⁻⁹ = 0,0260; *s* = 0 için 2⁻⁹ = 0,00195. Yani yüksek puanlı belge neredeyse hep, düşük puanlı belge neredeyse hiç tutulmaz; ama sıfır olmaz. GPT-3 yazarları "dağılım dışı" belgelerin de bir kısmını tutmak için *α* = 9 seçmiştir.

**FineWeb-Edu (§4).** Llama-3-70B-Instruct, FineWeb'in 460 000 sayfasına 0-5 arası eğitsel puan verir (toplamsal ölçek: her ölçüt bir puan ekler; ilkokul-ortaokul düzeyi bilgiye odaklanır). Sonra donuk bir gömme modelinin (Snowflake-arctic-embed-m) üstüne *doğrusal regresyon* eğitilir: 410 000 örnek eğitim, 50 000 örnek doğrulama, 20 epoch, öğrenme oranı 3·10⁻⁴. Çıktı 0-5 tam sayıya yuvarlanır; eşik 3 seçilir. Bu eşikte doğrulama F1'i %82'dir. 15 trilyon token'a uygulamak 6000 H100 saati sürer. İkili karar için kesinlik, anma ve F1:

![Formül: P = \frac{TP}{TP+FP},\quad R = \frac{TP}{TP+FN},\quad F_1 = \frac{2PR}{P+R} = \frac{2\,TP}{2\,TP + FP + FN} .](gorsel/k1-form-05.png)

Son eşitlik: *P* = *TP*/(*TP* + *FP*) ve *R* = *TP*/(*TP* + *FN*) koyarsan 2*PR*/(*P* + *R*)'nin payı 2*TP*²/((*TP* + *FP*)(*TP* + *FN*)), paydası *TP*(2*TP* + *FP* + *FN*)/((*TP* + *FP*)(*TP* + *FN*)) olur; bölünce 2*TP*/(2*TP* + *FP* + *FN*) kalır.

**Bizim minyatür.** "Öğretmen" bir LLM değil, 5 ölçütlü toplamsal bir kural puanıdır (uzunluk, benzersiz sözcük oranı, başvuru kümesindeki sözcük ikililerinin kapsaması için iki basamak, rakam ya da büyük harf oranı); tutarsız metin (kapsama < 0,02) en çok 1 alır. "Öğrenci", 4. bölümdeki fastText yapısıdır; çıkış 1 boyutlu, kayıp (1/*n*) Σ(*ŷ* − *y*)² (ortalama kare hata). Öğrenci sözcük ve sözcük-ikilisi özellikleriyle öğretmeni taklit eder. Dikkat: F1 burada *kuralı* taklit etmeyi ölçer, "eğitsel değeri" değil. FineWeb-Edu'da etiketi taşıyan bir dil modelidir; mekanik aynıdır.

#### 7. Tekilleştirme

**7.1 Tam eşleşme.**

Metni normalleştir (küçük harf, boşlukları tek boşluğa indir) ve 128 bitlik bir özet (MD5) al; aynı özeti veren belgelerin ilkini tut. *m* bitlik bir hash'te *n* belge için çakışma beklentisi şudur. Her çift 2⁻ᵐ olasılıkla çakışır; C(n, 2) çift vardır; beklentinin doğrusallığı:

![Formül: \mathbb{E}[\text{çakışan çift}] = \binom{n}{2}\,2^{-m} \approx \frac{n^2}{2^{m+1}} .](gorsel/k1-form-06.png)

*n* = 10¹⁰ için *m* = 64 bitte beklenti 2,71; yani 64 bit yetmez. *m* = 128 için 1,5·10⁻¹⁹.

**7.2 Shingle, Jaccard ve düzenleme modeli.**

Belge *d*'den *w* = 5 ardışık sözcükten oluşan "shingle"lar çıkar (FineWeb §3.4, 5-gram); sözcükler küçük harfe çevrilir, noktalama atılır. *S*(*d*) bu kümedir. İki belgenin benzerliği Jaccard indeksidir:

![Formül: J(A,B) = \frac{|A\cap B|}{|A\cup B|} \in [0,1] .](gorsel/k1-form-07.png)

**Yakın kopya nedir?** Bir belgenin kopyasında her sözcük bağımsız olarak *q* olasılıkla değiştirilsin. Bir shingle yalnız 5 sözcüğü de dokunulmamışsa kalır: sağ kalma olasılığı *p* = (1 − *q*)ʷ. |*A*| = |*B*| = *m* alalım. Ortak shingle sayısı ≈ *p* *m*. *B*'de (1 − *p*)*m* yeni shingle vardır; birleşim *m* + (1 − *p*)*m* = (2 − *p*)*m*. Sonuç:

![Formül: J \approx \frac{p\,m}{(2-p)\,m} = \frac{p}{2-p}, \qquad p = (1-q)^5 .](gorsel/k1-form-08.png)

Beş sözcükten biri değişince 5 shingle birden bozulur; bu yüzden küçük bir düzenleme benzerliği hızla düşürür: *q* = 0,05 için *p* = 0,7738, *J* = 0,6310.

**7.3 MinHash ve ispatı.**

Evren *U* (tüm olası shingle'lar), *π* *U*'nun düzgün rastgele bir permütasyonu (her eleman bir rütbe alır). Kümenin min-hash'i, kümedeki en küçük rütbedir: `h_π (A) = min_(x∈A) π(x)`.

**Teorem.** `P_π[h_π (A) = h_π (B)] = J(A, B)`.

![Türetme kartı: 7. Tekilleştirme](gorsel/k1-tur-01.png)

*Türetme kartı: Tekilleştirme (adımlar numaralı).*

**Tahmin edici.** *k* bağımsız permütasyonla imza (*h*₁(*A*), …, *h*ₖ(*A*)) kurulur. Eşit hücre oranı *Ĵ* = (1/*k*) Σᵢ₌₁ᵏ[*h*ᵢ(*A*) = *h*ᵢ(*B*)]. Her terim ortalaması *J* olan Bernoulli'dir. Bağımsız olduklarından *kĴ* ∼ Binom(*k*, *J*):

![Formül: \mathbb{E}[\hat J] = J, \qquad \mathrm{Var}[\hat J] = \frac{J(1-J)}{k}, \qquad \max_J \sqrt{\mathrm{Var}} = \frac{1}{2\sqrt k} .](gorsel/k1-form-09.png)

*k* = 112 için en kötü standart sapma 0,0472. Yani tek bir imza çifti *J*'yi yaklaşık ±0,05 ile verir. Pratikte 2³² elemanlı bir evrende permütasyon saklanamaz. Bunun yerine h(x) = (a x + b) mod p (*p* = 2³¹ − 1 asal) kullanılır; bu aile evrensel (2-universal) bir ailedir ve min-wise bağımsız olmasa da pratikte iyi çalışır. Kod bu yaklaşımı ölçer.

**7.4 LSH bantlama.**

Her belge için *k* = *br* değerlik imza: *b* bant, her bantta *r* satır. İki belge, *en az bir bantta* *r* hücrenin hepsi eşitse aday olur (FineWeb: bir bantta aynı 8 min-hash).

![Türetme kartı: 7. Tekilleştirme](gorsel/k1-tur-02.png)

*Türetme kartı: Tekilleştirme (adımlar numaralı).*

**Eşik (en dik nokta).** *f*(*s*) = 1 − (1 − *s*ʳ)ᵇ. Türev *f*′(*s*) = *b* *r* *s*ʳ⁻¹(1 − *s*ʳ)ᵇ⁻¹. Eğrinin en dik olduğu yer *f*′'nin maksimumudur: (*d*/*ds*) ln *f*′ = 0:

![Formül: \frac{r-1}{s} - \frac{(b-1)\,r\,s^{r-1}}{1-s^r} = 0 \;\Longrightarrow\; (r-1)(1-s^r) = (b-1)\,r\,s^r \;\Longrightarrow\; s^\star = \Big(\frac{r-1}{br-1}\Big)^{1/r} .](gorsel/k1-form-10.png)

Basit yaklaşık kural `s^⋆ ≈ (1/b)^(1/r)`'dir (beklenen eşleşen bant sayısı *bs*ʳ = 1). FineWeb'in *b* = 14, *r* = 8 düzeni için `s^⋆ = (7/111)^(1/8) = 0,7079` (yaklaşık kural 0,7190); orada `f(s^⋆) = 0,5983`. Makalenin Ek E.1 değerleri bu formülle çıkar: *f*(0,70) = 0,5645, *f*(0,75) = 0,7716, *f*(0,80) = 0,9235, *f*(0,85) = 0,9884. RefinedWeb'in 450×20 düzeninin `s^⋆ = 0,7349`'dur; eğri daha diktir ama 9000 hash gerekir. Düşük benzerlikte *f*(0,5) = 0,0533, *f*(0,3) = 0,0009: yanlış aday azdır; aday çiftler tam Jaccard ile doğrulanabilir.

**Kümeleme.** Çiftler geçişli birleştirilir: A-C ve B-C aday ise A, B, C aynı kümedir (union-find). Her kümeden bir belge kalır (FineWeb rastgele seçer; kodda en küçük sıradaki).

**7.5 Kapsam: genel mi, anlık görüntü başına mı**

FineWeb önce 96 anlık görüntünün hepsini birlikte tekilleştirdi: en eski anlık görüntülerde verinin %90'ına varan kısmı atıldı ve bütün veri 4 trilyon token'a indi. Ama kalan veriyle eğitilen model, tekilleştirilmemiş veriyle eğitilenden pek iyi değildi. 2013-48 anlık görüntüsünde bu açıkça ölçüldü: tutulan %10, atılan %90'dan *daha kötü* çıktı (daha çok reklam, anahtar sözcük listesi). Her anlık görüntüyü ayrı tekilleştirmek 20 trilyon token verdi ve RefinedWeb'e eşit skor aldı (§3.4). Yazarların hipotezi: asıl kazanç, her taramada bulunan yüz binlerce belgelik dev kopya kümelerinin atılmasından gelir; birkaç kopyalık küçük kümeleri atmak performansı bozabilir. GPT-3'ün Ek A'sındaki yöntem de benzerdi: Spark MinHashLSH, 10 hash; veriyi ortalama %10 küçülttü.

#### 8. Kişisel veri ve zararlı içerik

FineWeb herkese açık sürümde e-posta ve genel IP adreslerini anonimleştirir (§3.7); ham tarama ise bir URL kara listesiyle yetişkin içeriği süzer (§3.3). Kodda dört desen vardır: e-posta, TR cep telefonu, TC kimlik numarası, IPv4. Düzenli ifade tek başına yanlış pozitif üretir: rastgele bir 11 haneli sayı kimlik numarası gibi görünür. T.C. kimlik numarasının iki sağlama hanesi vardır (*d*₁ ≠ 0):

![Formül: d_{10} = \big(7\,(d_1+d_3+d_5+d_7+d_9) - (d_2+d_4+d_6+d_8)\big) \bmod 10, \qquad d_{11} = \Big(\sum_{i=1}^{10} d_i\Big) \bmod 10 .](gorsel/k1-form-11.png)

Rastgele bir 11 haneli sayı iki sağlamayı 1/10·1/10 = 1/100 olasılıkla geçer. Sağlama, yanlış pozitifi yüzde yüze yakın bir oranda eler ama "kimlik numarası olmayan ama geçerli görünen" sayıları tamamen engelleyemez. IPv4 için her sekizli ≤ 255 olmalıdır. Maskeleme, sayfayı atmaz: eşleşen parça `<EPOSTA>` gibi bir yer tutucuyla değiştirilir.

#### 9. Veri karışımı

Eğitim *D* token görür ve *I* veri kümesinden çeker. *w*ᵢ kümenin *örnek payı* (Σᵢ *w*ᵢ = 1), *n*ᵢ kümedeki token sayısıdır. Eğitimde *i*. kümeden *w*ᵢ*D* token okunur. Kümenin epoch sayısı:

![Formül: e_i = \frac{w_i\,D}{n_i}, \qquad \sum_i e_i\,n_i = D .](gorsel/k1-form-12.png)

Ağırlık kümenin boyutuyla orantılı olsaydı (*w*ᵢ = *n*ᵢ/Σ *n*ⱼ) her küme aynı epoch'u görürdü. GPT-3 bunu bilerek yapmadı: "yüksek kaliteli" kümeler daha sık örneklenir (Tablo 2.2; yazarlar bunu, daha iyi veri karşılığında küçük bir aşırı öğrenmeyi göze almak diye açıklar). 300 milyar token'lık bütçede Common Crawl (410 milyar) *e* = 0,6·300/410 = 0,44 epoch, Vikipedi (3 milyar) 3 epoch civarı görür. Ağırlık toplamı tabloda %101'dir (yuvarlama). Chinchilla'nın Tablo A1'inde MassiveWeb 1,24, Vikipedi 3,40 epoch görür; GitHub ve News bir epoch'tan azdır.

#### 10. Token bütçesi ve veriyi tekrar etmek

Kaplan (4.4) eşitliği, *N* gömme dışı parametreli bir modeli aşırı öğrenmeden eğitmek için gereken veriyi verir:

![Formül: D \;\gtrsim\; (5\times10^{3})\,N^{0{,}74} .](gorsel/k1-form-13.png)

Kaplan bunu, kayıp tohumdan tohuma yaklaşık 0,02 oynadığı için "yakınsamaya 0,02 kala" ölçütüyle kurar ve bunun hesap açısından en verimli yol olmadığını da söyler. 0008'in *N* = 10 621 824 parametreli modeli için `D ≳ 5000· N^(0,74) = 7,9×10⁸` token. Elimizdeki 411 158 token bunun 1/1925'idir; 0008'de ezberin çıkması şaşırtıcı değildir. Chinchilla'nın *D* ≈ 20*N* kuralı (Ders 0010'da türetilir) bu model için 212 milyon token verir; bu da eldeki veriyi 517 kez tekrarlamak demektir. Soru: aynı hesap bütçesi, daha az benzersiz veriyle (çoklu epoch) harcanırsa kayıp ne kadar artar? Bölüm 15 bunu ölçer.

GPT-3 Ek B'ye göre örnekler "epoch sınırına gelene kadar yerine koymadan" çekilir: her epoch'ta her pencere tam bir kez görülür. Kodda aynısı yapılır: epoch *e* için πₑ = default\_rng([tohum, e]).permutation(n).

#### 11. Test kümesi bulaşması

Bir test örneği eğitim verisinde varsa ölçüm değeri şişer. GPT-3 Ek C'nin yöntemi: bir "gram" küçük harfli, noktalamasız, boşlukla ayrılmış sözcüktür. Test örneği, eğitim kümesindeki herhangi bir belgeyle *N* sözcüklük ortak bir diziyi paylaşıyorsa "kirli"dir. *N*, o veri kümesindeki örnek uzunluklarının 5. yüzdeliği olarak seçilir; en az 8, en çok 13. Eğitimde 10'dan fazla belgede geçen 13-gram'lar yok sayılır (ortak kalıplar, yasal metin). Exact çakışmalar Spark ile hesaplanır.

**Tespit sınırı.** Sızıntılı bir kopyada her *m*. sözcük değişmişse, değişmeyen en uzun ardışık dizi ℓ = *m* − 1 sözcüktür. Bir *n*-gram aramasının yakalaması için en az bir değişmemiş *n* sözcüklük pencere gerekir: ℓ ≥ *n*. *m* = 10 için ℓ = 9: *n* ≤ 9 yakalar, *n* = 13 yakalamaz. *m* = 4 için ℓ = 3: hiçbir *n* ≥ 5 yakalamaz. Küçük *n* duyarlıdır ama ortak deyimlerde yanlış pozitif verir; büyük *n* kesindir ama hafif düzenlenmiş sızıntıyı kaçırır. GPT-3'ün kendi notu da bu yöndedir: kısa örneklerde ve arka plan bilgisi içeren veri kümelerinde yanlış pozitif oranı yüksektir (Ek C).

#### 12. Paketleme ve belge sınırı maskesi

*T* = 256 uzunluklu diziye belgeleri sığdırmanın üç yolu: (a) her belge ayrı diziye, sonu dolgu; (b) her belge ilk *T* token'a kırpılır; (c) belgeler EOS ile uç uca eklenir, akış *T* uzunluklu pencerelere bölünür. GPT-3 (c)'yi seçer: belgeler bir dizi içinde özel bir end-of-text token ile ayrılır ve dizilere özel bir maske uygulanmaz (Ek B). Ders 0004'ün belge maskesi bir adım ileri gider: sorgu yalnız kendi belgesine bakar. Belge uzunlukları *L*₁, …, *L*ᵤ olan bir pencerede (EOS belgenin son token'ı sayılır) izinli (sorgu, anahtar) çifti sayısı:

![Formül: \sum_{d=1}^{u} \frac{L_d(L_d+1)}{2} \quad\text{(belge maskesi)}, \qquad \frac{T(T+1)}{2} \quad\text{(yalnız nedensel)} .](gorsel/k1-form-14.png)

Üçgen sayısı: uzunluğu *L* olan belgenin *i*. token'ı *i* anahtara bakar, Σᵢ₌₁ᴸ *i* = *L*(*L* + 1)/2. Kısa belgeler çoksa maske çok çifti kapatır; uzun belgelerde fark küçüktür.

#### 13. Parça dosyaları ve yeniden üretilebilir sıra

Tokenizer'ı eğitim döngüsünde çalıştırmak yerine akışı bir kez token'layıp parçalara (shard) yazarız. Parça: 16 baytlık başlık (sihirli sayı, sürüm, token başına bayt, token sayısı; hepsi küçük-endian `uint32`), ardından `uint16` token'lar. Bir indeks dosyası her parçanın SHA-256 özetini ve tokenizer adını saklar; okuma özeti doğrular, bozuk bayt yakalanır. Okuma `np.memmap` iledir: dosya belleğe yüklenmez, işletim sistemi yalnız dokunulan sayfaları okur.

Yeniden üretilebilirlik için batch'in tamamı bir *fonksiyon* olmalıdır: batch(tohum, adım). Epoch *e* = ⌊adım/*A*⌋ (*A* epoch başına adım), epoch içi adım a = adım mod A; pencerelerin sırası πₑ = default\_rng([tohum, e]).permutation, batch *π*ₑ[*aB*: (*a* + 1)*B*]. Devam etmek için kaydedilecek durum (tohum, adım) çiftidir; sıra hiçbir geçmiş durum taşımaz. NumPy'nin permütasyon akışı sürüme bağlıdır: sürüm kayda yazılır.

### Elle örnek

Dokuz küçük hesap. Hepsini kodun ilgili bölümü doğrular (Bölüm 1 ve sonrası).

#### A. MinHash: 720 permütasyonu saymak

Evren *U* = {0, 1, 2, 3, 4, 5}, *A* = {0, 2, 3}, *B* = {2, 3, 5}. |*A* ∩ *B*| = |{2, 3}| = 2, |*A* ∪ *B*| = |{0, 2, 3, 5}| = 4, *J* = 2/4 = 0,5.

![Türetme kartı: A. MinHash: 720 permütasyonu saymak](gorsel/k1-tur-03.png)

*Türetme kartı: A. MinHash: 720 permütasyonu saymak (adımlar numaralı).*

5-gram örneği: "bir iki üç dört beş altı yedi" yedi sözcüktür; 7 − 5 + 1 = 3 shingle verir: "bir iki üç dört beş", "iki üç dört beş altı", "üç dört beş altı yedi".

#### B. LSH: küçük ve FineWeb ölçeği

*b* = 2 bant, *r* = 2 satır, *s* = 0,5: *s*ʳ = 0,25; (1 − 0,25)² = 0,5625; *P* = 1 − 0,5625 = 0,4375.

FineWeb (*b* = 14, *r* = 8), *s* = 0,8: 0,8⁸ = 0,1678; 1 − 0,1678 = 0,8322; 0,8322¹⁴ = 0,0765; *P* = 1 − 0,0765 = 0,9235. Makalenin "%92" değeri. Eşik `s^⋆ = (7/111)^(1/8)`: 7/111 = 0,06306; ln = −2,7637; /8 = −0,3455; `e^(−0,3455) = 0,7079`.

#### C. Düzenleme oranından Jaccard'a

*q* = 0,05 (her yirmi sözcükten biri değişir): *p* = 0,95⁵ = 0,7738. *J* = 0,7738/(2 − 0,7738) = 0,7738/1,2262 = 0,6310. FineWeb düzeniyle aday olma olasılığı *f*(0,6310) = 0,2999: yani sözcüklerin yalnız %5'i değişse bile kopyanın ancak %30'u yakalanır. *q* = 0,02 için *J* = 0,8247 ve *f* = 0,9656.

#### D. Süzgeç ölçütleri

Dört satırlı belge: "Kedi uyudu." (11 karakter, iki kez), "x y z" (5), "Bugün hava güzel mi?" (20). Toplam 11 + 11 + 5 + 20 = 47 karakter. *ρ*ₙₒₖₜₐ = 3/4 = 0,75 (üç satır "." ya da "?" ile biter). `ρ_(kopya)`: yinelenen satır "Kedi uyudu."; karakteri 11·2 = 22; 22/47 = 0,4681. `ρ_(kısa)`: dört satırın hepsi 30 karakterden kısa; 1,00.

#### E. Pareto yeniden örnekleme

*s* = 0,5, *α* = 9: 2 − *s* = 1,5; 1,5⁹ = 38,44; *P* = 1/38,44 = 0,0260. Yüz belgeden yaklaşık 2,6'sı tutulur.

#### F. TC kimlik sağlaması

"10000000078": *d*₁ = 1, diğer dokuz hane sıfır. d₁₀ = (7·(1+0+0+0+0) − 0) mod 10 = 7. d₁₁ = (1+0+…+0+7) mod 10 = 8. Sağlama geçer. "12345678901": d₁₀ = (7·(1+3+5+7+9) − (2+4+6+8)) mod 10 = (175−20) mod 10 = 5; numaranın *d*₁₀ hanesi 0: sağlama geçmez, maskelenmez.

#### G. Karışım ve epoch

GPT-3, Tablo 2.2, *D* = 300 milyar. Common Crawl: *e* = 0,60·300/410 = 180/410 = 0,439; tabloda 0,44. Books2: 0,08·300/55 = 0,436; tabloda 0,43. WebText2: 0,22·300/19 = 3,47; tabloda 2,9. Tutmuyor: tablodan geri çözülen *n* = 0,22·300/2,9 = 22,8 milyar; Kaplan, WebText2'yi 22 milyar token diye anar. Tablodaki 19 milyar ile epoch sütunu birbirini tutmaz; tablonun kendi içinde bir tutarsızlığı vardır. Diğer dört satır yuvarlama aralığı içinde tutar.

#### H. Kaplan (4.4) ve 0008

*N* = 10 621 824: ln *N* = 16,178; 0,74·16,178 = 11,972; `e^(11,972) ≈ 1,583×10^5`; D ≳ 5000 · 1,583×10⁵ = 7,9×10⁸ token. 0008'in verisi 411 158 token: oran 7,9×10⁸/411 158 ≈ 1925.

#### I. Paketleme maskesi

*T* = 10, belge uzunlukları 4, 3, 3 (EOS her belgenin son token'ı). İzinli çift sayısı: 4·5/2 + 3·4/2 + 3·4/2 = 10 + 6 + 6 = 22. Yalnız nedensel maske: 10·11/2 = 55. Belge maskesi çiftlerin 22/55 = %40'ına izin verir (Şekil 3).

![Paketlenmiş dizi ve belge sınırı maskesi](gorsel/k1-sek-03.png)

*Şekil 3. *T* = 10 uzunluklu paketlenmiş dizi: üç belge (4+3+3 token, her biri EOS ile biter). Sağda sorgu (satır) ve anahtar (sütun) maskesi. Koyu hücre: izinli. Açık gri: yalnız nedensel maske izin verirdi ama belge maskesi kapatır. 22 izinli hücre, 55 nedensel hücrenin %40'ı.*

### Kod: sıfırdan

Dosya: `asama-7/kod/0009_veri_hatti.py`. Tohum sabit; tek çalıştırma 342 saniye, tepe GPU belleği 0,52 GiB. Betik Ders 0008'in `GPT` sınıfını, `optimizer_kur` ve `lr_cizelge` işlevlerini, Ders 0002'nin tokenizer'ını ve Ders 0004'ün `belge_maske` işlevini *içe aktarır*; yeniden yazmaz. Bu ders için model yalnız bir satır farklıdır: sözlük 1025 satırdır (1024 BPE token'ı + EOS), `CFG = dict(g.CFG, V=1025)`.

Veri: `asama-7/veri/0001_trwiki.txt` (Türkçe Vikipedi) ve `tinyshakespeare.txt`'in ilk %90'ı (0008'in eğitim bölümüyle aynı bölme). Doğrulama için 0008'in `0008_dogrulama.bin` dosyası kullanılır; hiçbir belge ona sızmaz. Çalıştırma:

```
python araclar\gpu_calistir.py asama-7\.venv-gpu\Scripts\python.exe -X utf8 asama-7\kod\0009_veri_hatti.py > asama-7\kod\cikti\0009_cikti.txt
```

Satır satır önemli noktalar:

- `derlem_kur`: her sayfanın türü bilinir (`iyi_tr`, `iyi_en`, yedi gürültü türü, `tam_kopya`, `yakin_kopya`). Bu yüzden her adımın kesinliği ve anması ölçülür. Gerçek bir taramada bu etiketler yoktur; ölçüm elle bakılan örneklere dayanır.
- `Cikar`: `HTMLParser` ile yazılmış blok çıkarıcı. `mod="ham"` yalnız betik, stil ve başlığı atar; `mod="yogun"` gezinme, altbilgi, yan kutu, çerez ve bağlantı yoğunluğu ≥ 0,5 olan blokları atar. Bölüm sonlarında boş satır bırakılır; metin 0008'in verisi gibi "konuşma arası boş satır" biçimini korur.
- `Hashli`: `nn.EmbeddingBag(2**16, 16, mode="mean")` + `nn.Linear`. Aynı sınıf dil tanımada (2 çıkış, çapraz entropi) ve kalite öğrencisinde (1 çıkış, ortalama kare hata) kullanılır. Özellikler `zlib.crc32` ile hash'lenir: Python'un `hash()`'i süreçten sürece değiştiği için kullanılmaz.
- `metrikler`, `sezgisel_ret`: üç FineWeb ölçütü ve C4 kuralları. `bolum_sezgisel` önce FineWeb'in eşiklerini olduğu gibi uygular, sonra kalibrasyon kümesinden eşik uyarlar.
- `MinHash`: *k* = 112 hash, h(x) = (ax+b) mod (2³¹−1). İmza tek bir `numpy` işlemidir: `((a[:,None]*x[None,:] + b[:,None]) % P).min(axis=1)`. `a x < 2^(62)` olduğu için `int64` taşmaz.
- `bolum_tekillestirme`: tam eşleşme için MD5; yakın eşleşme için 14 bant × 8 satır. Kova anahtarı `(bant_no, imzanın 8 hücresinin baytları)`. Aday çiftler union-find ile kümelenir; her kümeden en küçük sıralı belge kalır. Aday çiftlerin gerçek *J*'si ayrıca hesaplanır (doğrulama).
- `pii_maskele`: dört düzenli ifade; kimlik ve IP için ek sağlama. Maskeleme belgeyi atmaz.
- `n_gram_kumesi`, `kirli_mi`: GPT-3 Ek C yöntemi. Her *n*-gram'ın bulunduğu belge sayısı sayılır; 10'dan fazla belgede geçenler kümeden çıkarılır.
- `belge_maske_yukle`: Ders 0004 bir betiktir; `ast` ile yalnız `nedensel_maske` ve `belge_maske` işlevleri alınır.
- `parca_yaz`, `parca_oku`, `Okuyucu`: 16 baytlık başlıklı `uint16` parçalar, SHA-256 doğrulaması, `np.memmap` okuma. `Okuyucu.toplu(adim)` bir fonksiyondur: durumu yoktur.
- `egit_havuz`: havuzdaki pencerelerden epoch epoch yerine koymadan çeker (`pencere_sirasi`). Model 0008'in GPT'sidir: gömme + 6 blok, 11 milyon parametre; AdamW (*η* = 10⁻³, ağırlık sönümü 0,1), warmup 20 adım, kosinüs, norm kırpma 1, bfloat16, *dropout yok*. Batch 8 dizi × 256 token.

```
"""Ders 0009 — Ön eğitim verisi ve veri hattı.

Çalıştırma (depo kökünden, GPU kapısıyla):
    python araclar\\gpu_calistir.py asama-7\\.venv-gpu\\Scripts\\python.exe -X utf8 asama-7\\kod\\0009_veri_hatti.py > asama-7\\kod\\cikti\\0009_cikti.txt
Tohum sabit; tek çalıştırma 10 dakikadan kısa. Çıktı: kod/cikti/0009_cikti.txt, 0009_*.png, 0009_parca/ (token'lanmış parçalar).
Ders 0008'in GPT'sini ve Ders 0002'nin BPE'sini içe aktarır; Ders 0004'ten belge sınırı maskesini alır.
"""
import ast
import hashlib
import html
import itertools
import json
import math
import platform
import re
import shutil
import sys
import time
import zlib
from collections import Counter, defaultdict
from html.parser import HTMLParser
from importlib import import_module
from pathlib import Path

import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

KOD = Path(__file__).resolve().parent
CIKTI = KOD / "cikti"
VERI = KOD.parent / "veri"
PARCA = CIKTI / "0009_parca"
sys.path.insert(0, str(KOD))
g = import_module("0008_gpt")                         # Ders 0008: GPT, optimizer, öğrenme oranı çizelgesi
baslik, esit, esik = g.baslik, g.esit, g.esik
AYGIT = g.AYGIT
T = g.T_BAGLAM                                        # 256
EOS = 1024                                            # Ders 0002 sözlüğündeki <|endoftext|>
CFG = dict(g.CFG, V=1025)                             # 0008'in modeli + EOS satırı: yalnız V değişir
SONUC = {}                                            # grafikler için ölçümler


def belge_maske_yukle():
    """Ders 0004 dosyası bir betiktir; yalnız iki maske fonksiyonunun kaynağı alınır."""
    kaynak = (KOD / "0004_cok_basli_dikkat.py").read_text(encoding="utf-8")
    dugumler = [d for d in ast.parse(kaynak).body
                if isinstance(d, ast.FunctionDef) and d.name in ("nedensel_maske", "belge_maske")]
    ns = {"torch": torch}
    exec(compile(ast.Module(dugumler, []), "0004", "exec"), ns)
    return ns["nedensel_maske"], ns["belge_maske"]


def goreli(a, b):
    return float(np.linalg.norm(np.asarray(a, float) - np.asarray(b, float)) / np.linalg.norm(np.asarray(b, float)))


def kelimeler(s):
    """Küçük harf, noktalamasız sözcükler (GPT-3 Ek C'deki 'gram' tanımı gibi)."""
    return re.findall(r"\w+", s.lower())


# ================================================================ 1. elle örnek
def bolum_elle():
    baslik("1. Elle örnek: MinHash, LSH ve süzgeç ölçütleri")
    metin = "bir iki üç dört beş altı yedi"
    w = kelimeler(metin)
    sing = [" ".join(w[i:i + 5]) for i in range(len(w) - 4)]
    print("5-gram'lar:", sing)
    A, B = {0, 2, 3}, {2, 3, 5}
    J = len(A & B) / len(A | B)
    print(f"A = {sorted(A)}, B = {sorted(B)}: |A kesişim B| = {len(A & B)}, |A birleşim B| = {len(A | B)}, J = {J:.4f}")
    esit_say = 0
    for p in itertools.permutations(range(6)):                    # p[x] = x'in rütbesi
        esit_say += min(p[x] for x in A) == min(p[x] for x in B)
    print(f"720 permütasyonun hepsinde min-hash eşit mi: {esit_say}/720 = {esit_say / 720:.4f}")
    esit("tam sayım: eşit sayısı", esit_say, 360)
    perms = [(3, 0, 5, 1, 4, 2), (1, 4, 0, 5, 2, 3), (5, 2, 1, 0, 3, 4), (2, 5, 3, 4, 0, 1)]
    for i, p in enumerate(perms, 1):
        ha, hb = min(p[x] for x in A), min(p[x] for x in B)
        print(f"permütasyon {i}: rütbeler {p}  h(A) = {ha}  h(B) = {hb}  eşit: {ha == hb}")
    imza_a = [min(p[x] for x in A) for p in perms]
    imza_b = [min(p[x] for x in B) for p in perms]
    print(f"imza A = {imza_a}, imza B = {imza_b}; eşit oranı = {np.mean(np.array(imza_a) == np.array(imza_b)):.2f} (4 tahmin, J = 0,50)")
    b, r, s = 2, 2, 0.5
    print(f"LSH b={b} bant, r={r} satır, s={s}: P = 1 - (1 - s^r)^b = {1 - (1 - s ** r) ** b:.4f}")
    satirlar = ["Kedi uyudu.", "Kedi uyudu.", "x y z", "Bugün hava güzel mi?"]
    kisa = np.mean([len(s) < 30 for s in satirlar])
    dup_say = Counter(satirlar)
    dup_kar = sum(len(s) * c for s, c in dup_say.items() if c > 1) / sum(len(s) for s in satirlar)
    noktalama = np.mean([s.endswith((".", "!", "?")) for s in satirlar])
    print(f"4 satırlı belge: noktalamayla biten {noktalama:.2f}; yinelenen satırdaki karakter oranı {dup_kar:.4f}; 30 karakterden kısa satır {kisa:.2f}")


# ================================================================ 2. sentetik tarama
BOILER_NAV = ["Ana sayfa", "Hakkımızda", "İletişim", "Giriş yap", "Üye ol", "Sepetim", "Kategoriler", "Yardım"]
ALAN_ADLARI = ["haber-gunlugu.example", "bilgi-agi.example", "okuma-kosesi.example", "sozluk-sayfasi.example",
               "tarih-notlari.example", "sahne-arsivi.example"]
KARA_LISTE = {"kumar-bahis.example", "yetiskin-icerik.example"}


def sozluk_kur(tr, en):
    sozc = lambda m, n: [w for w, _ in Counter(re.findall(r"[^\W\d_]{3,}", m.lower())).most_common(n)]  # noqa: E731
    return {"tr": sozc(tr, 3000), "en": sozc(en, 3000)}


def tc_kimlik_uret(rng):
    d = [int(rng.integers(1, 10))] + [int(x) for x in rng.integers(0, 10, 8)]
    d10 = ((d[0] + d[2] + d[4] + d[6] + d[8]) * 7 - (d[1] + d[3] + d[5] + d[7])) % 10
    d.append(d10)
    d.append(sum(d) % 10)
    return "".join(map(str, d))


def tc_gecerli(s):
    d = [int(c) for c in s]
    if len(d) != 11 or d[0] == 0:
        return False
    return d[9] == ((d[0] + d[2] + d[4] + d[6] + d[8]) * 7 - (d[1] + d[3] + d[5] + d[7])) % 10 and d[10] == sum(d[:10]) % 10


def pii_satiri(rng, dil):
    ad = ["ayse.demir", "mehmet.kaya", "j.smith", "elif_yilmaz"][int(rng.integers(4))]
    eposta = f"{ad}@{['ornek.com', 'posta.example', 'firma.org'][int(rng.integers(3))]}"
    tel = f"0{int(rng.integers(530, 560))} {int(rng.integers(100, 999))} {int(rng.integers(10, 99))} {int(rng.integers(10, 99))}"
    tc = tc_kimlik_uret(rng)
    ip = ".".join(str(int(x)) for x in rng.integers(1, 255, 4))
    turler = {"eposta": eposta, "telefon": tel, "tckn": tc, "ip": ip}
    s = (f"Bize yazın: {eposta}, ya da {tel} numarasını arayın. Kimlik no {tc}, sunucu adresi {ip}." if dil == "tr"
         else f"Write to {eposta} or call {tel}. ID {tc}, server {ip}.")
    return s, turler


def gurultu_uret(tur, dil, sozluk, rng):
    v = sozluk[dil]
    kel = lambda n: [v[int(i)] for i in rng.integers(0, len(v), n)]  # noqa: E731
    if tur == "anahtar_yigini":                              # noktalamasız anahtar sözcük satırları
        return [" ".join(kel(8)) for _ in range(int(rng.integers(8, 20)))]
    if tur == "sembol":                                      # sembol çorbası
        s = ["#" * 3 + " " + " ".join(kel(2)) + " ... ### ---", "|||| *** ~~~ >>> ###", " ".join(kel(3)) + " ... ... ###"]
        return [s[int(rng.integers(3))] for _ in range(int(rng.integers(30, 50)))]
    if tur == "tekrar":                                      # aynı cümle defalarca
        c = " ".join(kel(6)).capitalize() + "."
        return [c] * int(rng.integers(12, 30))
    if tur == "kisa":                                        # çok kısa parça
        return [" ".join(kel(int(rng.integers(3, 9)))) + "."]
    if tur == "kod":                                         # betik artığı
        return ["function(){ var x = {a: 1, b: [" + ", ".join(kel(3)) + "]}; return x; }" for _ in range(int(rng.integers(10, 20)))]
    if tur == "lorem":
        return ["Lorem ipsum dolor sit amet, consectetur adipiscing elit, sed do eiusmod tempor incididunt ut labore."] * int(rng.integers(8, 15))
    # kelime salatası: noktalaması düzgün ama anlamsız cümleler (sezgisel süzgeçten geçer)
    return [" ".join(kel(int(rng.integers(9, 15)))).capitalize() + "." for _ in range(int(rng.integers(10, 20)))]


def kenar_ekle(satir_bolumleri, rng, dil):
    """Tek sayfa HTML: gezinme, çerez, betik, yan kutu, altbilgi + makale gövdesi."""
    gezin = "".join(f'<a href="/s{i}">{BOILER_NAV[i]}</a> ' for i in rng.permutation(len(BOILER_NAV))[:6])
    yan = "".join(f'<li><a href="/y{i}">Popüler yazı {int(rng.integers(100, 999))}</a></li>' for i in range(5))
    gov = "".join("<section>" + "".join(f"<p>{html.escape(s)}</p>" for s in b) + "</section>" for b in satir_bolumleri)
    return ('<html><head><title>Sayfa</title><script>window.dataLayer=window.dataLayer||[];function gtag(){}</script>'
            '<style>p{margin:0}</style></head><body>'
            f'<header><nav>{gezin}</nav></header><div class="cookie">Bu site çerez kullanır. Kabul et</div>'
            f'<article>{gov}</article><aside><h3>Popüler yazılar</h3><ul>{yan}</ul></aside>'
            '<footer>© 2024 Tüm hakları saklıdır. Gizlilik politikası · Çerez politikası</footer></body></html>')


def derlem_kur(tr, en_egitim, rng, sozluk):
    """Gerçek metinden (Türkçe Vikipedi, TinyShakespeare eğitim kısmı) sentetik bir tarama kurar; her belgenin türü bilinir."""
    belgeler = []

    def ekle(tur, bolumler, dil, kaynak=None, q=None, pii=None):
        kara = rng.random() < 0.04
        alan = sorted(KARA_LISTE)[int(rng.integers(2))] if kara else ALAN_ADLARI[int(rng.integers(len(ALAN_ADLARI)))]
        belgeler.append(dict(no=len(belgeler), tur=tur, dil=dil, bolumler=bolumler, kaynak=kaynak, q=q, pii=pii or {},
                             url=f"https://{alan}/{len(belgeler)}", kara=kara))

    tr_satir = [l.strip() for l in tr.split("\n") if len(l.strip()) >= 200]
    for i in range(0, len(tr_satir) - 2, 3):
        ekle("iyi_tr", [tr_satir[i:i + 3]], "tr")
    konusmalar = [k for k in en_egitim.split("\n\n") if k.strip()]
    for i in range(0, len(konusmalar), 8):
        ekle("iyi_en", [[l.strip() for l in k.split("\n") if l.strip()] for k in konusmalar[i:i + 8]], "en")
    iyi = [b["no"] for b in belgeler]
    for no in rng.choice(iyi, size=len(iyi) // 12, replace=False):          # kişisel veri yerleştir
        b = belgeler[int(no)]
        satir, turler = pii_satiri(rng, b["dil"])
        b["bolumler"] = b["bolumler"][:1] + [[satir]] + b["bolumler"][1:]
        b["pii"] = turler
    for tur in ["anahtar_yigini", "sembol", "tekrar", "kisa", "kod", "lorem", "kelime_salatasi"]:
        for k in range(40):
            dil = "tr" if k % 2 else "en"
            ekle("gurultu_" + tur, [gurultu_uret(tur, dil, sozluk, rng)], dil)
    for no in rng.choice(iyi, size=100, replace=False):                     # tam kopya
        b = belgeler[int(no)]
        ekle("tam_kopya", [list(x) for x in b["bolumler"]], b["dil"], kaynak=b["no"], pii=b["pii"])
    for no in rng.choice(iyi, size=160, replace=False):                     # yakın kopya: her sözcük q olasılıkla değişir
        b = belgeler[int(no)]
        q = float(rng.uniform(0.01, 0.30))
        v = sozluk[b["dil"]]
        yeni = []
        for bol in b["bolumler"]:
            yeni.append([" ".join(v[int(rng.integers(len(v)))] if rng.random() < q else t for t in s.split(" ")) for s in bol])
        ekle("yakin_kopya", yeni, b["dil"], kaynak=b["no"], q=q)
    for b in belgeler:
        b["html"] = kenar_ekle(b["bolumler"], rng, b["dil"])
        b["gercek"] = "\n".join(s.strip() for bol in b["bolumler"] for s in bol)
        b["gercek_satirlar"] = {s.strip() for bol in b["bolumler"] for s in bol}
    return belgeler


# ================================================================ 3. metin çıkarma
BLOK = {"p", "div", "li", "h1", "h2", "h3", "section", "article", "nav", "aside", "footer", "header", "ul"}
BOS_ETIKET = {"br", "meta", "link", "img", "hr", "input"}


class Cikar(HTMLParser):
    """Sayfadan metin çıkarır. mod='ham': yalnız betik/stil atılır (WET benzeri).
    mod='yogun': gezinme/altbilgi/yan kutu/çerez bloklarını ve bağlantı yoğunluğu >= 0,5 olan blokları atar."""

    def __init__(self, mod):
        super().__init__(convert_charrefs=True)
        self.mod, self.yigin, self.atla = mod, [], 0
        self.tampon, self.baglanti, self.satirlar = [], 0, []

    def handle_starttag(self, tag, attrs):
        if tag in BOS_ETIKET:
            return
        sinif = dict(attrs).get("class", "") or ""
        self.yigin.append((tag, "cookie" in sinif))
        if tag in ("script", "style", "title"):
            self.atla += 1

    def handle_data(self, d):
        if self.atla or not d.strip():
            return
        self.tampon.append(d.strip())
        if any(t == "a" for t, _ in self.yigin):
            self.baglanti += len(d.strip())

    def flush(self):
        satir = " ".join(self.tampon).strip()
        atilsin = False
        if self.mod == "yogun":
            atilsin = any(t in ("nav", "footer", "aside", "header") or c for t, c in self.yigin)
            atilsin = atilsin or (satir and self.baglanti / len(satir) >= 0.5)
        if satir and not atilsin:
            self.satirlar.append(satir)
        self.tampon, self.baglanti = [], 0

    def handle_endtag(self, tag):
        if tag in BOS_ETIKET or not any(t == tag for t, _ in self.yigin):
            return
        if tag in BLOK:
            self.flush()
        if tag == "section" and self.satirlar and self.satirlar[-1] != "" and not any(t in ("nav", "footer", "aside") for t, _ in self.yigin[:-1]):
            self.satirlar.append("")
        while self.yigin:
            t, _ = self.yigin.pop()
            if t in ("script", "style", "title"):
                self.atla -= 1
            if t == tag:
                break


def cikar(h, mod):
    p = Cikar(mod)
    p.feed(h)
    p.close()
    return "\n".join(p.satirlar).strip()


def bolum_cikarma(belgeler):
    baslik("3. HTML'den metin çıkarma: ham (WET benzeri) ve yoğunluk tabanlı")
    olcum = {}
    for mod in ("ham", "yogun"):
        dogru = yanlis = toplam_gercek = bulunan_gercek = 0
        for b in belgeler:
            ex = [s for s in cikar(b["html"], mod).split("\n") if s]
            b["metin_" + mod] = cikar(b["html"], mod)
            dogru += sum(len(s) for s in ex if s in b["gercek_satirlar"])
            yanlis += sum(len(s) for s in ex if s not in b["gercek_satirlar"])
            toplam_gercek += sum(len(s.strip()) for bol in b["bolumler"] for s in bol)
            bulunan_gercek += sum(len(s) for s in ex if s in b["gercek_satirlar"])
        olcum[mod] = (dogru / (dogru + yanlis), bulunan_gercek / toplam_gercek, yanlis / (dogru + yanlis))
        print(f"{mod:5s}: karakter kesinliği {olcum[mod][0]:.4f}  anma {olcum[mod][1]:.4f}  kalıp (gezinme/altbilgi) payı {olcum[mod][2]:.4f}")
    ornek = belgeler[0]
    print("örnek sayfa (HTML, ilk 200 karakter):", ornek["html"][:200].replace("\n", " "))
    print("ham çıktı, ilk 4 satır:", ornek["metin_ham"].split("\n")[:4])
    print("yoğun çıktı, ilk 2 satır:", [s[:60] for s in ornek["metin_yogun"].split("\n")[:2]])
    SONUC["cikarma"] = olcum
    assert olcum["yogun"][2] < 0.001 and olcum["ham"][2] > 0.02, olcum


# ================================================================ 4. özellik hash'leme ve fastText benzeri model
KOVA = 2 ** 16


def h32(s):
    return zlib.crc32(s.encode("utf-8")) % KOVA


def oz_dil(metin):
    """fastText'in alt sözcük fikri: her sözcük için '<w>' içindeki 2-4 karakterlik parçalar + sözcüğün kendisi."""
    ozl = []
    for w in kelimeler(metin[:600]):
        ozl.append(h32("w:" + w))
        w2 = f"<{w}>"
        for n in (2, 3, 4):
            ozl.extend(h32(w2[i:i + n]) for i in range(len(w2) - n + 1))
    return ozl or [0]


def oz_kalite(metin):
    w = kelimeler(metin)[:400]
    return [h32("u:" + x) for x in w] + [h32("b:" + a + " " + b) for a, b in zip(w, w[1:])] or [0]


class Hashli(nn.Module):
    """fastText mimarisi: hash'lenmiş özelliklerin gömmelerinin ortalaması -> doğrusal katman."""

    def __init__(self, cikis, boyut=16):
        super().__init__()
        self.emb = nn.EmbeddingBag(KOVA, boyut, mode="mean")
        self.fc = nn.Linear(boyut, cikis)

    def forward(self, idx, ofs):
        return self.fc(self.emb(idx, ofs))


def topla(ozl_listesi):
    idx = torch.tensor([i for o in ozl_listesi for i in o])
    ofs = torch.tensor([0] + list(itertools.accumulate(len(o) for o in ozl_listesi))[:-1])
    return idx, ofs


def egit_hashli(ozl, y, cikis, epoch=12, lr=0.02, regresyon=False, tohum=0):
    torch.manual_seed(tohum)
    m = Hashli(cikis)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    n = len(ozl)
    rng = np.random.default_rng(tohum)
    yt = torch.tensor(y, dtype=torch.float32 if regresyon else torch.long)
    for _ in range(epoch):
        sira = rng.permutation(n)
        for bas in range(0, n, 32):
            sec = sira[bas:bas + 32]
            idx, ofs = topla([ozl[i] for i in sec])
            cikti = m(idx, ofs)
            kayip = F.mse_loss(cikti.squeeze(-1), yt[sec]) if regresyon else F.cross_entropy(cikti, yt[sec])
            opt.zero_grad()
            kayip.backward()
            opt.step()
    return m


@torch.no_grad()
def tahmin(m, ozl):
    idx, ofs = topla(ozl)
    return m(idx, ofs)


def bolum_dil(belgeler, rng):
    baslik("4. Dil tanıma: fastText benzeri hash'li n-gram sınıflandırıcısı")
    iyi = [b for b in belgeler if b["tur"].startswith("iyi_")]
    sec = rng.permutation(len(iyi))
    egitim = [iyi[i] for i in sec[:len(iyi) // 4]]
    sinama = [iyi[i] for i in sec[len(iyi) // 4:]]
    y = [0 if b["dil"] == "tr" else 1 for b in egitim]
    m = egit_hashli([oz_dil(b["metin_yogun"]) for b in egitim], y, 2)
    print(f"eğitim belgesi {len(egitim)}, sınama belgesi {len(sinama)}, kova {KOVA}, gömme boyutu 16, parametre {sum(p.numel() for p in m.parameters()):,}")
    p = tahmin(m, [oz_dil(b["metin_yogun"]) for b in sinama]).softmax(-1)
    tahmin_y = p.argmax(-1).numpy()
    dogru = np.mean(tahmin_y == np.array([0 if b["dil"] == "tr" else 1 for b in sinama]))
    print(f"ayrılmış iyi belgelerde doğruluk {dogru:.4f}; ortalama güven {p.max(-1).values.mean():.4f}")
    esik_g = 0.65
    tum = tahmin(m, [oz_dil(b["metin_yogun"]) for b in belgeler]).softmax(-1)
    for b, pp in zip(belgeler, tum):
        b["dil_tahmin"] = "tr" if pp[0] > pp[1] else "en"
        b["dil_guven"] = float(pp.max())
    sayim = Counter((b["dil_tahmin"], b["dil_guven"] >= esik_g) for b in belgeler)
    print(f"tüm tarama ({len(belgeler)} sayfa): tr {sayim[('tr', True)]}, en {sayim[('en', True)]}, güven < {esik_g}: {sayim[('tr', False)] + sayim[('en', False)]}")
    for tur in ["anahtar_yigini", "kelime_salatasi", "sembol"]:
        gb = [b["dil_guven"] for b in belgeler if b["tur"] == "gurultu_" + tur]
        print(f"  gürültü '{tur}': ortalama güven {np.mean(gb):.3f}, güven < {esik_g} olan {sum(x < esik_g for x in gb)}/{len(gb)}")
    SONUC["dil_dogruluk"] = dogru
    assert dogru > 0.99


# ================================================================ 5. sezgisel süzgeçler
TERMINAL = (".", "'", '"', "!", "?", "”", "’", "…")
SEMBOLLER = ("#", "...", "{", "}", "|", "~", "*")


def metrikler(metin):
    satirlar = [s for s in metin.split("\n") if s.strip()]
    kel = metin.split()
    n = max(len(kel), 1)
    sayac = Counter(satirlar)
    toplam_kar = sum(len(s) for s in satirlar) or 1
    return dict(
        n_kelime=len(kel),
        ort_uzunluk=sum(len(k) for k in kel) / n,
        sembol=sum(metin.count(x) for x in SEMBOLLER) / n,
        nokta_satir=sum(s.endswith(TERMINAL) for s in satirlar) / max(len(satirlar), 1),
        kopya_kar=sum(len(s) * c for s, c in sayac.items() if c > 1) / toplam_kar,
        kisa_satir=sum(len(s) < 30 for s in satirlar) / max(len(satirlar), 1),
        kume_parantez="{" in metin, lorem="lorem ipsum" in metin.lower())


FW_ESIK = dict(nokta=0.12, kopya=0.10, kisa=0.67)          # FineWeb §3.6'daki üç eşik


def sezgisel_ret(m, E=FW_ESIK):
    ned = []
    if m["n_kelime"] < 50: ned.append("kısa")                      # noqa: E701
    if not 3 <= m["ort_uzunluk"] <= 10: ned.append("sözcük_uzunluğu")      # noqa: E701
    if m["sembol"] > 0.1: ned.append("sembol")                      # noqa: E701
    if m["nokta_satir"] <= E["nokta"]: ned.append("noktalama")     # FineWeb: <= 0,12
    if m["kopya_kar"] >= E["kopya"]: ned.append("kopya_satır")     # FineWeb: >= 0,1
    if m["kisa_satir"] >= E["kisa"]: ned.append("kısa_satır")      # FineWeb: >= 0,67
    if m["kume_parantez"]: ned.append("küme_parantezi")            # C4 (FineWeb §3.5)
    if m["lorem"]: ned.append("lorem")                              # C4
    return ned


def tur_tablosu(belgeler, anahtar):
    tur_say = defaultdict(lambda: [0, 0])
    for b in belgeler:
        tur_say[b["tur"]][0] += 1
        tur_say[b["tur"]][1] += bool(b[anahtar])
    for tur, (n, r) in sorted(tur_say.items()):
        print(f"  {tur:24s} {n:4d} belge, reddedilen {r:4d} ({r / n:6.1%})")


def bolum_sezgisel(belgeler, rng):
    baslik("5. Sezgisel kalite süzgeçleri: FineWeb eşikleri, sonra eşik uyarlama")
    for b in belgeler:
        b["metrik"] = metrikler(b["metin_yogun"])
        b["ret_fw"] = sezgisel_ret(b["metrik"], FW_ESIK)
    print("a) FineWeb'in üç eşiği (noktalama <= 0,12; yinelenen satır karakteri >= 0,10; kısa satır >= 0,67) olduğu gibi:")
    tur_tablosu(belgeler, "ret_fw")
    nedenler = Counter(n for b in belgeler for n in b["ret_fw"])
    print("ret nedenleri (bir belge birden çok neden taşıyabilir):", dict(nedenler.most_common()))
    iyi = [b for b in belgeler if b["tur"].startswith("iyi_")]
    yp_fw = sum(bool(b["ret_fw"]) for b in iyi) / len(iyi)
    print(f"iyi belgelerde yanlış ret {yp_fw:.2%}  (iyi_en dizeleri konuşma biçiminde: 'ROMEO:' gibi kısa ve yinelenen satırlar)")
    # b) FineWeb yöntemi: iyi ve kötü belgelerin histogramına bakıp eşiği iyi belgelerin kuyruğunun ötesine koy
    sec = rng.permutation(len(iyi))
    kal, sina = [iyi[i] for i in sec[:len(iyi) * 3 // 10]], [iyi[i] for i in sec[len(iyi) * 3 // 10:]]
    yuzde = lambda anahtar, q: float(np.percentile([b["metrik"][anahtar] for b in kal], q))  # noqa: E731
    E = dict(nokta=min(FW_ESIK["nokta"], 0.95 * yuzde("nokta_satir", 0)),
             kopya=max(FW_ESIK["kopya"], 1.05 * yuzde("kopya_kar", 100)),
             kisa=max(FW_ESIK["kisa"], min(1.0, 1.05 * yuzde("kisa_satir", 100))))
    print(f"b) uyarlanmış eşikler (kalibrasyon: iyi belgelerin %30'u = {len(kal)} belge; en uç değerin %5 ötesi): "
          f"noktalama <= {E['nokta']:.3f}; kopya satır >= {E['kopya']:.3f}; kısa satır >= {E['kisa']:.3f}")
    for b in belgeler:
        b["ret"] = sezgisel_ret(b["metrik"], E)
    tur_tablosu(belgeler, "ret")
    yp = sum(bool(b["ret"]) for b in sina) / len(sina)
    gur = [b for b in belgeler if b["tur"].startswith("gurultu_")]
    kacan = [b["tur"] for b in gur if not b["ret"]]
    print(f"kalibrasyonda kullanılmayan iyi belgelerde yanlış ret {yp:.2%}; gürültüde kaçan {len(kacan)}/{len(gur)} -> {dict(Counter(kacan))}")
    ort = lambda grup: np.mean([b["metrik"]["nokta_satir"] for b in grup])  # noqa: E731
    print(f"noktalamayla biten satır oranı: iyi ortalama {ort(iyi):.3f}, gürültü ortalama {ort(gur):.3f}")
    SONUC["nokta_iyi"] = [b["metrik"]["nokta_satir"] for b in iyi]
    SONUC["nokta_gur"] = [b["metrik"]["nokta_satir"] for b in gur]
    SONUC["yp_fw"], SONUC["yp"] = yp_fw, yp
    assert yp < 0.03


# ================================================================ 6. model tabanlı kalite (FineWeb-Edu benzeri)
def f1_ikili(y, t):
    tp = int(np.sum((y == 1) & (t == 1)))
    fp = int(np.sum((y == 1) & (t == 0)))
    fn = int(np.sum((y == 0) & (t == 1)))
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return p, r, 2 * p * r / max(p + r, 1e-12)


def bolum_kalite(belgeler, rng):
    baslik("6. Model tabanlı kalite: öğretmen puanı (0-5) -> hash'li öğrenci -> eşik 3")
    iyi = [b for b in belgeler if b["tur"].startswith("iyi_") and not b["ret"]]
    ref_no = {b["no"] for b in iyi[::2]}
    ref = {"tr": set(), "en": set()}
    for b in iyi[::2]:                                      # başvuru küme: iyi belgelerin yarısındaki sözcük ikilileri (dil başına)
        w = kelimeler(b["metin_yogun"])
        ref[b["dil"]].update(zip(w, w[1:]))

    def tutarlilik(b):
        w = kelimeler(b["metin_yogun"])
        ikili = list(zip(w, w[1:]))
        return float(np.mean([x in ref[b["dil"]] for x in ikili])) if ikili else 0.0

    def ogretmen(b):
        """LLM'in yerine geçen kural puanı: toplamsal 0-5 ölçek (FineWeb-Edu'daki toplamsal ölçek fikri). Tutarsız metin en çok 1 alır."""
        w = kelimeler(b["metin_yogun"])
        if not w:
            return 0
        t = b["tutarlilik"]
        puan = int(len(w) >= 60) + int(len(set(w[:100])) / len(w[:100]) >= 0.4)
        puan += int(t >= TUT_1) + int(t >= TUT_2)
        puan += int(np.mean([c.isdigit() or c.isupper() for c in re.findall(r"\w", b["metin_yogun"])]) >= 0.03)
        return min(puan, 1) if t < TUT_0 else puan

    for b in belgeler:
        b["tutarlilik"] = tutarlilik(b)
    ayri = [b for b in belgeler if b["no"] not in ref_no and b["kaynak"] not in ref_no]      # başvuru belgeleri ve kopyaları dışarıda
    ort = defaultdict(list)
    for b in ayri:
        ort[b["tur"]].append(b["tutarlilik"])
    print("başvuru bigram kapsaması (başvuru dışı belgeler): ortalama, en küçük:",
          {t: (round(float(np.mean(v)), 3), round(float(np.min(v)), 3)) for t, v in sorted(ort.items())})
    for dil in ("en", "tr"):
        v = [b["tutarlilik"] for b in ayri if b["tur"] == "iyi_" + dil]
        print(f"  iyi_{dil}: yüzdelikler 5/25/50/95 = {np.percentile(v, [5, 25, 50, 95]).round(3).tolist()}")
    puanlar = np.array([ogretmen(b) for b in ayri])
    print("öğretmen puanı dağılımı (0..5):", np.bincount(puanlar, minlength=6).tolist())
    sec = rng.permutation(len(ayri))
    n_egitim = int(0.7 * len(ayri))
    tr_i, va_i = sec[:n_egitim], sec[n_egitim:]
    ozl = [oz_kalite(b["metin_yogun"]) for b in ayri]
    m = egit_hashli([ozl[i] for i in tr_i], puanlar[tr_i].astype(float), 1, epoch=15, lr=0.02, regresyon=True)
    tah = tahmin(m, [ozl[i] for i in va_i]).squeeze(-1).numpy()
    yuvarla = np.clip(np.rint(tah), 0, 5).astype(int)
    gercek = puanlar[va_i]
    print(f"öğrenci: eğitim {len(tr_i)}, ayrılmış {len(va_i)}; tam isabet {np.mean(yuvarla == gercek):.3f}; ortalama mutlak hata {np.mean(np.abs(tah - gercek)):.3f}")
    for esikdeger in (2, 3, 4):
        p, r, f = f1_ikili((yuvarla >= esikdeger).astype(int), (gercek >= esikdeger).astype(int))
        print(f"  eşik >= {esikdeger}: kesinlik {p:.3f} anma {r:.3f} F1 {f:.3f}; tutulan oran {np.mean(yuvarla >= esikdeger):.3f}")
    tum = np.clip(np.rint(tahmin(m, [oz_kalite(b["metin_yogun"]) for b in belgeler]).squeeze(-1).numpy()), 0, 5).astype(int)
    for b, t in zip(belgeler, tum):
        b["kalite"] = int(t)
    kal = defaultdict(list)
    for b in belgeler:
        kal[b["tur"]].append(b["kalite"])
    print("öğrenci puanı ortalaması (tüm tarama), tür başına:", {t: round(float(np.mean(v)), 2) for t, v in sorted(kal.items())})
    salata = [b for b in belgeler if b["tur"] == "gurultu_kelime_salatasi"]
    iyi_hepsi = [b for b in belgeler if b["tur"].startswith("iyi_")]
    print(f"kelime salatası (sezgiselden kaçanlar): puanı >= 3 olan {sum(b['kalite'] >= 3 for b in salata)}/{len(salata)}; iyi belgelerde puanı < 3 olan {sum(b['kalite'] < 3 for b in iyi_hepsi)}/{len(iyi_hepsi)}")
    # GPT-3 Ek A: belge, np.random.pareto(a) > 1 - puan ise tutulur. P = (2 - s)^(-a)
    a = 9
    pr = np.random.default_rng(0).pareto(a, 2_000_000)
    for s in (1.0, 0.8, 0.5, 0.2):
        print(f"  GPT-3 yeniden örnekleme, puan {s:.1f}: ölçülen {np.mean(pr > 1 - s):.5f}  formül (2-s)^-9 = {(2 - s) ** -a:.5f}")
    assert abs(np.mean(pr > 1 - 0.5) - 1.5 ** -9) < 2e-3


TUT_0, TUT_1, TUT_2 = 0.02, 0.04, 0.08                     # tutarlılık eşikleri (bu derste seçildi)


# ================================================================ 7. tekilleştirme
def normal_hash(metin):
    return hashlib.md5(" ".join(metin.lower().split()).encode("utf-8")).hexdigest()


P_ASAL = (1 << 31) - 1


class MinHash:
    """k evrensel hash işlevi h(x) = (a x + b) mod p; imza = her işlevin kümedeki en küçük değeri."""

    def __init__(self, k=112, tohum=0):
        rng = np.random.default_rng(tohum)
        self.a = rng.integers(1, P_ASAL, k, dtype=np.int64)
        self.b = rng.integers(0, P_ASAL, k, dtype=np.int64)

    def imza(self, shingle_kumesi):
        x = np.fromiter((zlib.crc32(s.encode("utf-8")) % P_ASAL for s in shingle_kumesi), dtype=np.int64)
        return ((self.a[:, None] * x[None, :] + self.b[:, None]) % P_ASAL).min(axis=1)


def shingle(metin, n=5):
    w = kelimeler(metin)
    return {" ".join(w[i:i + n]) for i in range(max(len(w) - n + 1, 1))}


def jaccard(a, b):
    return len(a & b) / len(a | b)


def lsh_eslesme(i1, i2, b, r):
    """İki imzanın en az bir bantta (r ardışık satır) tamamen eşit olması."""
    return any(np.array_equal(i1[k * r:(k + 1) * r], i2[k * r:(k + 1) * r]) for k in range(b))


def kume_orani(s, b, r):
    return 1 - (1 - s ** r) ** b


def bolum_minhash_dogrulama(rng, sozluk):
    baslik("7a. MinHash: P[min-hash eşit] = J ve imza tahmincisinin hatası")
    mh = MinHash(112, 0)
    en_metin = (VERI / "tinyshakespeare.txt").read_text(encoding="utf-8")
    kel = kelimeler(en_metin[:200_000])
    n = 400
    a_liste = [" ".join(kel[i:i + 5]) for i in range(0, n * 6, 6)]
    a = set(a_liste)
    for J_hedef in (0.2, 0.5, 0.8):                       # ortak kısım uzunluğuyla hedef J'yi ayarla
        ortak = int(round(2 * J_hedef / (1 + J_hedef) * n))
        b = set(a_liste[:ortak]) | {" ".join(kel[i:i + 5]) for i in range(n * 6 + 3, n * 6 + 3 + (n - ortak) * 6, 6)}
        J = jaccard(a, b)
        tah = np.mean(mh.imza(a) == mh.imza(b))
        std = math.sqrt(J * (1 - J) / 112)
        print(f"J = {J:.4f}: 112 hash ile tahmin {tah:.4f}; kuramsal std = sqrt(J(1-J)/112) = {std:.4f}; fark {abs(tah - J) / std:.2f} std")
    tahminler = []
    for t in range(300):                                  # 300 bağımsız hash ailesi: yansızlık ve yayılma
        m2 = MinHash(112, 1000 + t)
        tahminler.append(np.mean(m2.imza(a) == m2.imza(b)))
    print(f"J = {J:.4f}: 300 bağımsız aile, imza tahmini ortalama {np.mean(tahminler):.4f}, std {np.std(tahminler):.4f} (kuram {math.sqrt(J * (1 - J) / 112):.4f})")
    assert abs(np.mean(tahminler) - J) < 0.01
    print(f"en kötü durum std = 0,5/sqrt(112) = {0.5 / math.sqrt(112):.4f}")


def bolum_lsh(rng, sozluk):
    baslik("7b. LSH bantlama: 1-(1-s^r)^b, eşik ve ampirik S eğrisi")
    for b, r in [(14, 8), (9, 13), (450, 20)]:
        sstar = ((r - 1) / (b * r - 1)) ** (1 / r)
        print(f"b={b:3d}, r={r:2d} (k={b * r}): en dik nokta s* = ((r-1)/(br-1))^(1/r) = {sstar:.4f}; (1/b)^(1/r) = {(1 / b) ** (1 / r):.4f}; P(s*) = {kume_orani(sstar, b, r):.4f}")
    for s in (0.7, 0.75, 0.8, 0.85):
        print(f"  FineWeb (14x8) s={s}: P = {kume_orani(s, 14, 8):.4f}")
    for s in (0.3, 0.5, 0.6):
        print(f"  FineWeb (14x8) s={s}: P = {kume_orani(s, 14, 8):.4f}  (yanlış pozitif tarafı)")
    # ampirik: gerçek belgelerden kopya çiftleri üret
    mh = MinHash(112, 0)
    en_metin = (VERI / "tinyshakespeare.txt").read_text(encoding="utf-8")
    tr_metin = (VERI / "0001_trwiki.txt").read_text(encoding="utf-8")
    kaynak = [kelimeler(en_metin[i:i + 1500]) for i in range(0, 600_000, 1500)] + [kelimeler(tr_metin[i:i + 1500]) for i in range(0, 600_000, 1500)]
    sozl = sozluk["en"] + sozluk["tr"]
    J_l, esl_l, tah_l = [], [], []
    for t in range(3000):
        w = kaynak[int(rng.integers(len(kaynak)))]
        q = float(rng.uniform(0, 0.4))
        w2 = [sozl[int(rng.integers(len(sozl)))] if rng.random() < q else x for x in w]
        sa = {" ".join(w[i:i + 5]) for i in range(len(w) - 4)}
        sb = {" ".join(w2[i:i + 5]) for i in range(len(w2) - 4)}
        ia, ib = mh.imza(sa), mh.imza(sb)
        J_l.append(jaccard(sa, sb))
        esl_l.append(lsh_eslesme(ia, ib, 14, 8))
        tah_l.append(np.mean(ia == ib))
    J_l, esl_l, tah_l = np.array(J_l), np.array(esl_l), np.array(tah_l)
    print(f"{len(J_l)} çift; J aralığı [{J_l.min():.3f}, {J_l.max():.3f}]; imza tahmini ile J arasında ortalama mutlak hata {np.mean(np.abs(tah_l - J_l)):.4f}")
    kenar = np.arange(0, 1.0001, 0.1)
    nokta = []
    for lo, hi in zip(kenar[:-1], kenar[1:]):
        sec = (J_l >= lo) & (J_l < hi if hi < 1 else J_l <= hi)
        if sec.sum() == 0:
            continue
        kuram = np.mean(kume_orani(J_l[sec], 14, 8))
        nokta.append((J_l[sec].mean(), esl_l[sec].mean(), kuram, int(sec.sum())))
        print(f"  J in [{lo:.1f}, {hi:.1f}): {int(sec.sum()):4d} çift, ortalama J {J_l[sec].mean():.3f}, ölçülen eşleşme {esl_l[sec].mean():.3f}, kuram {kuram:.3f}")
    SONUC["s_egrisi"] = nokta
    # q -> J ilişkisi: 5-gram'ın sağ kalma olasılığı (1-q)^5, J = p/(2-p)
    for q in (0.02, 0.05, 0.10, 0.20):
        p = (1 - q) ** 5
        print(f"  sözcük değişim oranı q={q:.2f}: 5-gram sağ kalma p=(1-q)^5 = {p:.4f}, J = p/(2-p) = {p / (2 - p):.4f}; P(eşleşme, 14x8) = {kume_orani(p / (2 - p), 14, 8):.4f}")
    qs = np.array([0.02, 0.05, 0.10, 0.20])
    olc = []
    for q in qs:
        js = []
        for t in range(200):
            w = kaynak[int(rng.integers(len(kaynak)))]
            w2 = [sozl[int(rng.integers(len(sozl)))] if rng.random() < q else x for x in w]
            sa = {" ".join(w[i:i + 5]) for i in range(len(w) - 4)}
            sb = {" ".join(w2[i:i + 5]) for i in range(len(w2) - 4)}
            js.append(jaccard(sa, sb))
        olc.append(np.mean(js))
    print("  ölçülen ortalama J (200 çift):", [round(float(x), 4) for x in olc], " formül:", [round(float(((1 - q) ** 5) / (2 - (1 - q) ** 5)), 4) for q in qs])
    assert max(abs(o - ((1 - q) ** 5) / (2 - (1 - q) ** 5)) for o, q in zip(olc, qs)) < 0.03


class Birlesik:
    def __init__(self, n):
        self.ata = list(range(n))

    def bul(self, x):
        while self.ata[x] != x:
            self.ata[x] = self.ata[self.ata[x]]
            x = self.ata[x]
        return x

    def birlestir(self, a, b):
        a, b = self.bul(a), self.bul(b)
        if a != b:
            self.ata[max(a, b)] = min(a, b)               # küme temsilcisi: en küçük sıra


def bolum_tekillestirme(belgeler):
    baslik("7c. Tekilleştirme: tam eşleşme (hash) ve yakın eşleşme (MinHash + LSH)")
    # tam eşleşme
    gorulen, tam_at = {}, []
    kalan = []
    for b in belgeler:
        h = normal_hash(b["metin_yogun"])
        if h in gorulen:
            tam_at.append(b)
        else:
            gorulen[h] = b["no"]
            kalan.append(b)
    tam_kopya = [b for b in belgeler if b["tur"] == "tam_kopya"]
    print(f"tam eşleşme: {len(belgeler)} -> {len(kalan)} belge; atılan {len(tam_at)}; atılanların türleri {dict(Counter(b['tur'] for b in tam_at))}")
    print(f"  süzgeçlerden geçen tam kopya {len(tam_kopya)}; bulunan {sum(b['tur'] == 'tam_kopya' for b in tam_at)}")
    print(f"  64 bit hash'te 10^10 belgede beklenen çakışma çifti n(n-1)/2 / 2^64 = {1e10 * (1e10 - 1) / 2 / 2 ** 64:.2f}; 128 bit: {1e10 * (1e10 - 1) / 2 / 2 ** 128:.2e}")
    # yakın eşleşme
    mh = MinHash(112, 0)
    sh = {b["no"]: shingle(b["metin_yogun"]) for b in kalan}
    imza = {no: mh.imza(s) for no, s in sh.items()}
    kova = defaultdict(list)
    for b in kalan:
        for k in range(14):
            kova[(k, imza[b["no"]][k * 8:(k + 1) * 8].tobytes())].append(b["no"])
    adaylar = set()
    for liste in kova.values():
        for x, y in itertools.combinations(liste, 2):
            adaylar.add((min(x, y), max(x, y)))
    uf = Birlesik(max(b["no"] for b in belgeler) + 1)
    jlist = []
    for x, y in sorted(adaylar):
        uf.birlestir(x, y)
        jlist.append(jaccard(sh[x], sh[y]))
    jlist = np.array(jlist)
    print(f"LSH aday çifti {len(adaylar)}; gerçek J: >= 0,75 olan {np.sum(jlist >= 0.75)}, 0,5-0,75 arası {np.sum((jlist >= 0.5) & (jlist < 0.75))}, < 0,5 olan {np.sum(jlist < 0.5)}")
    tutulan = [b for b in kalan if uf.bul(b["no"]) == b["no"]]
    yakin = [b for b in belgeler if b["tur"] == "yakin_kopya" and b["no"] in imza]
    jo = np.array([jaccard(sh[b["no"]], sh[b["kaynak"]]) if b["kaynak"] in sh else np.nan for b in yakin])
    bulundu = np.array([uf.bul(b["no"]) != b["no"] for b in yakin])
    for lo, hi in [(0.0, 0.3), (0.3, 0.5), (0.5, 0.75), (0.75, 0.9), (0.9, 1.01)]:
        sec = (jo >= lo) & (jo < hi)
        if sec.sum():
            print(f"  yakın kopya, gerçek J in [{lo:.2f}, {hi:.2f}): {int(sec.sum()):3d} belge, kümeye alınan {bulundu[sec].mean():.3f}  kuram ortalaması {np.mean(kume_orani(jo[sec], 14, 8)):.3f}")
    print(f"küme sayısı: {len(tutulan)} belge tutuldu ({len(kalan)} -> {len(tutulan)}); tutulanlar arasında yakın kopya {sum(b['tur'] == 'yakin_kopya' for b in tutulan)}, iyi orijinal {sum(b['tur'].startswith('iyi_') for b in tutulan)}/{sum(b['tur'].startswith('iyi_') for b in belgeler)}")
    SONUC["yakin_bulunan"] = (jo, bulundu)
    return tutulan


# ================================================================ 8. kişisel veri ve zararlı içerik
RE_EPOSTA = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
RE_TEL = re.compile(r"(?<!\d)(?:\+90|0)\s?\(?5\d{2}\)?\s?\d{3}\s?\d{2}\s?\d{2}(?!\d)")
RE_TCKN = re.compile(r"(?<!\d)[1-9]\d{10}(?!\d)")
RE_IP = re.compile(r"(?<!\d)(?:\d{1,3}\.){3}\d{1,3}(?!\d)")


def pii_maskele(metin):
    say = Counter()

    def sub(rx, ad, dogrula=None):
        nonlocal metin

        def f(m):
            if dogrula and not dogrula(m.group(0)):
                return m.group(0)
            say[ad] += 1
            return f"<{ad}>"
        metin = rx.sub(f, metin)
    sub(RE_EPOSTA, "EPOSTA")
    sub(RE_TEL, "TELEFON")
    sub(RE_TCKN, "TCKN", tc_gecerli)
    sub(RE_IP, "IP", lambda s: all(int(x) <= 255 for x in s.split(".")))
    return metin, say


def bolum_pii(belgeler, rng):
    baslik("8. Kişisel veri maskeleme ve kara liste")
    bulunan, yerlestirilen, yp = Counter(), Counter(), Counter()
    for b in belgeler:
        _, say = pii_maskele(b["metin_yogun"])
        if b["pii"] and b["tur"].startswith("iyi_"):
            yerlestirilen.update({k.upper(): 1 for k in b["pii"]})
            bulunan.update({k: min(v, 1) for k, v in say.items()})
        elif not b["pii"] and b["tur"].startswith(("iyi_", "gurultu_")):
            yp.update(say)
    print("yerleştirilen:", dict(yerlestirilen), " bulunan:", dict(bulunan), " PII olmayan belgelerde yanlış pozitif:", dict(yp))
    rastgele = ["".join(map(str, rng.integers(0, 10, 11))) for _ in range(20000)]
    rastgele = [s for s in rastgele if s[0] != "0"]
    gecen = np.mean([tc_gecerli(s) for s in rastgele])
    print(f"rastgele 11 haneli sayıların TC kimlik sağlamasını geçme oranı {gecen:.4f} (kuram 1/100)")
    gecerli = np.mean([tc_gecerli(tc_kimlik_uret(rng)) for _ in range(2000)])
    print(f"üretilen kimliklerin sağlamayı geçmesi {gecerli:.4f}")
    ornek = "Ulaşın: ayse.demir@ornek.com, 0532 123 45 67, kimlik 10000000078, sayı 12345678901, ip 192.168.1.20, 300.1.1.1."
    print("10000000078 sağlamayı geçer mi:", tc_gecerli("10000000078"), "| 12345678901:", tc_gecerli("12345678901"))
    print("maskeleme örneği:", pii_maskele(ornek)[0])
    kara = [b for b in belgeler if b["kara"]]
    print(f"kara listedeki alan adı: {len(kara)} belge ({len(kara) / len(belgeler):.3f}); alanlar {sorted({b['url'].split('/')[2] for b in kara})}")
    assert yp.total() == 0 and gecen < 0.02


# ================================================================ 9. karışım, bulaşma, bütçe
def bolum_karisim():
    baslik("9. Veri karışımı ve epoch: e_i = w_i D / n_i (GPT-3, Tablo 2.2)")
    tablo = [("Common Crawl (süzülmüş)", 410, 60, 0.44), ("WebText2", 19, 22, 2.9), ("Books1", 12, 8, 1.9),
             ("Books2", 55, 8, 0.43), ("Wikipedia", 3, 3, 3.4)]
    D = 300
    print(f"toplam n = {sum(t[1] for t in tablo)} milyar token; D = {D} milyar; ağırlık toplamı = {sum(t[2] for t in tablo)}%")
    for ad, n, w, e in tablo:
        hesap = w / 100 * D / n
        lo = (w - 0.5) / 100 * D / (n + 0.5)
        hi = (w + 0.5) / 100 * D / (n - 0.5) if n > 0.5 else float("inf")
        print(f"  {ad:24s} n={n:3d}B w={w:2d}%  e = w D/n = {hesap:5.2f}  tablo {e:4.2f}  yuvarlama aralığı [{lo:4.2f}, {hi:4.2f}] içinde: {lo <= e <= hi}"
              f"  (tablonun e'sinden n = {w / 100 * D / e:5.1f}B)")
    print(f"ağırlıklı ortalama epoch = sum(w_i e_i) = {sum(t[2] / 100 * t[3] for t in tablo):.3f}")
    # tablo ağırlığı n ile orantılı olsaydı
    n_top = sum(t[1] for t in tablo)
    print(f"ağırlık n ile orantılı olsaydı her veri kümesi {D / n_top:.3f} epoch görürdü; Common Crawl payı {410 / n_top:.0%} olurdu, GPT-3'te 60% aldı")
    ch = [("MassiveWeb", 45, 1.24), ("Books", 30, 0.75), ("C4", 10, 0.77), ("News", 10, 0.21), ("GitHub", 4, 0.13), ("Wikipedia", 1, 3.40)]
    for ad, w, e in ch:
        print(f"  Chinchilla Tablo A1 {ad:11s} ağırlık {w:2d}%  1,4T token'da epoch {e:4.2f}  -> n = w D / e = {w / 100 * 1400 / e:7.1f} milyar token")


def bolum_butce(model_n_gomme_disi):
    baslik("10. Token bütçesi ve tekrar: Kaplan (4.4) ile 0008'in verisi")
    N = model_n_gomme_disi
    Dmin = 5e3 * N ** 0.74
    egitim_token = (CIKTI / "0008_egitim.bin").stat().st_size // 2
    print(f"gömme dışı parametre N = {N:,}; D >= 5e3 N^0,74 = {Dmin:,.0f} token; 0008'in eğitim verisi {egitim_token:,} token = gereken verinin 1/{Dmin / egitim_token:,.0f}'i")
    print(f"0008: 450 adım x 64 x 256 = {450 * 64 * 256:,} token = {450 * 64 * 256 / egitim_token:.1f} epoch")
    print(f"Chinchilla ön izlemesi (Ders 0010): D ~ 20 N -> {20 * N:,} token; bu da {20 * N / egitim_token:,.0f} epoch eder")


def n_gram_kumesi(belgeler, n, ust_df=10):
    """GPT-3 Ek C: n-gram -> kaç belgede geçtiği; > ust_df belgede geçenler yok sayılır."""
    df = Counter()
    for m in belgeler:
        w = kelimeler(m)
        df.update({zlib.crc32(" ".join(w[i:i + n]).encode()) for i in range(len(w) - n + 1)})
    return {h for h, c in df.items() if c <= ust_df}


def kirli_mi(ogeler, kume, n):
    r = []
    for o in ogeler:
        w = kelimeler(o)
        r.append(any(zlib.crc32(" ".join(w[i:i + n]).encode()) in kume for i in range(len(w) - n + 1)))
    return np.array(r)


def bolum_bulasma(temiz_en, en_dogr, rng):
    baslik("11. Test kümesi bulaşması: n-gram örtüşmesi (GPT-3 Ek C)")
    kel = en_dogr.split()
    bas = list(range(0, len(kel) - 40, 40))
    sec = rng.permutation(len(bas))
    ogeler = [" ".join(kel[bas[i]:bas[i] + 40]) for i in sec[:30]]
    kontrol = [" ".join(kel[bas[i]:bas[i] + 40]) for i in sec[30:60]]
    dolgu = [" ".join(kel[bas[i]:bas[i] + 40]) for i in sec[60:150]]
    sizinti = []
    for k, o in enumerate(ogeler):
        w = o.split()
        if k < 10:
            parca = w
        elif k < 20:                                         # her 10. sözcük değişir: en uzun değişmeyen dizi 9 sözcük
            parca = [("xx" if (i + 1) % 10 == 0 else x) for i, x in enumerate(w)]
        else:                                                # her 4. sözcük değişir: en uzun dizi 3 sözcük
            parca = [("xx" if (i + 1) % 4 == 0 else x) for i, x in enumerate(w)]
        ic = " ".join(dolgu[int(rng.integers(len(dolgu)))] for _ in range(3))
        sizinti.append(ic + " " + " ".join(parca) + " " + dolgu[int(rng.integers(len(dolgu)))])
    belgeler = temiz_en + sizinti
    print(f"temiz İngilizce belge {len(temiz_en)} + sızıntılı belge {len(sizinti)}; test öğesi {len(ogeler)} (40 sözcük), kontrol öğesi {len(kontrol)}")
    satirlar = []
    for n in (5, 8, 13, 20):
        kume = n_gram_kumesi(belgeler, n)
        r1, r2, r3 = (kirli_mi(ogeler[a:b], kume, n).mean() for a, b in ((0, 10), (10, 20), (20, 30)))
        fp = kirli_mi(kontrol, kume, n).mean()
        satirlar.append((n, r1, r2, r3, fp))
        print(f"  n = {n:2d}: birebir {r1:.2f} | her 10. sözcük değişik {r2:.2f} | her 4. sözcük değişik {r3:.2f} | kontrol (yanlış pozitif) {fp:.2f}")
    SONUC["bulasma_tespit"] = satirlar
    assert satirlar[0][1] == 1.0 and satirlar[2][1] == 1.0 and satirlar[2][2] == 0.0 and satirlar[1][2] == 1.0


# ================================================================ 10. paketleme, parça dosyaları, karıştırma
def bolum_paketleme(belge_ids):
    baslik("12. Paketleme (packing) ve belge sınırı maskesi")
    nedensel_maske, belge_maske = belge_maske_yukle()
    L = np.array([len(x) + 1 for x in belge_ids])          # +1: EOS
    toplam = int(L.sum())
    dolgulu = int(np.sum(np.ceil(L / T) * T))
    kirpik = int(np.sum(np.minimum(L, T)))
    print(f"belge sayısı {len(L)}; EOS dahil token {toplam:,}; ortalama {L.mean():.1f}; medyan {int(np.median(L))}; en uzun {int(L.max())}")
    print(f"  her belge ayrı diziye dolgulu: {dolgulu:,} konum, dolgu payı {1 - toplam / dolgulu:.3f}")
    print(f"  her belge ilk {T} token'a kırpılsa: tutulan {kirpik:,} token, atılan pay {1 - kirpik / toplam:.3f}")
    print(f"  paketleme (birleştir, {T} + 1 pencere): {toplam // T * T:,} token kullanılır; son yarım pencere atılır, kayıp {toplam - toplam // T * T} token")
    akis = np.concatenate([np.array(x + [EOS]) for x in belge_ids])
    n_pen = (len(akis) - 1) // T
    belge_no = np.cumsum(np.concatenate([[0], (akis[:-1] == EOS).astype(int)]))[:n_pen * T].reshape(n_pen, T)
    B = min(n_pen, 64)
    maske = belge_maske(torch.from_numpy(belge_no[:B]))
    izinli = maske.sum().item() / B
    tam_nedensel = T * (T + 1) / 2
    formul = np.mean([sum(c * (c + 1) / 2 for c in np.unique(belge_no[i], return_counts=True)[1]) for i in range(B)])
    print(f"ilk {B} pencerede ortalama izinli (sorgu, anahtar) çifti: belge maskeli {izinli:.1f}; yalnız nedensel {tam_nedensel:.1f}; oran {izinli / tam_nedensel:.3f}")
    esit("maske sayımı = sum_d L_d (L_d+1)/2 (64 pencere toplamı)", int(maske.sum().item()), int(round(formul * B)))
    print(f"pencere başına belge sayısı: ortalama {np.mean([len(np.unique(belge_no[i])) for i in range(n_pen)]):.2f}; en çok {max(len(np.unique(belge_no[i])) for i in range(n_pen))}")
    return akis


def parca_yaz(akis, belge_ids, klasor, parca_boyu=2 ** 17):
    if klasor.exists():
        shutil.rmtree(klasor)
    klasor.mkdir(parents=True)
    kayit = []
    for k, bas in enumerate(range(0, len(akis), parca_boyu)):
        x = akis[bas:bas + parca_boyu].astype("<u2")
        yol = klasor / f"parca_{k:03d}.bin"
        baslik_ = np.array([0x49595854, 1, 2, len(x)], dtype="<u4")      # sihirli sayı, sürüm, bayt/token, token sayısı
        with open(yol, "wb") as f:
            f.write(baslik_.tobytes())
            f.write(x.tobytes())
        kayit.append(dict(dosya=yol.name, token=int(len(x)), sha256=hashlib.sha256(yol.read_bytes()).hexdigest()))
    (klasor / "indeks.json").write_text(json.dumps(dict(sihirli="IYXT", surum=1, dtype="uint16", eos=EOS, tokenizer="0002_bpe_1024.json",
                                                      parcalar=kayit, belge_sayisi=len(belge_ids)), indent=1), encoding="utf-8")
    return kayit


def parca_oku(klasor):
    ind = json.loads((klasor / "indeks.json").read_text(encoding="utf-8"))
    out = []
    for p in ind["parcalar"]:
        yol = klasor / p["dosya"]
        if hashlib.sha256(yol.read_bytes()).hexdigest() != p["sha256"]:
            raise ValueError("bozuk parça: " + p["dosya"])
        sihir, surum, bayt, n = np.fromfile(yol, dtype="<u4", count=4)
        out.append(np.memmap(yol, dtype="<u2", mode="r", offset=16, shape=(int(n),)))
    return ind, out


class Okuyucu:
    """Belirlenimli veri sırası: batch = f(tohum, adım). Epoch e'nin permütasyonu default_rng([tohum, e])'den gelir."""

    def __init__(self, parcalar, B, T_, tohum):
        self.p, self.B, self.T, self.tohum = parcalar, B, T_, tohum
        self.pencere = [(k, i * T_) for k, x in enumerate(parcalar) for i in range((len(x) - 1) // T_)]
        self.adim_epoch = len(self.pencere) // B

    def toplu(self, adim):
        e, a = divmod(adim, self.adim_epoch)
        sira = np.random.default_rng([self.tohum, e]).permutation(len(self.pencere))[a * self.B:(a + 1) * self.B]
        x = np.stack([self.p[self.pencere[i][0]][self.pencere[i][1]:self.pencere[i][1] + self.T + 1].astype(np.int64) for i in sira])
        return x

    def ozet(self, bas, son):
        return hashlib.sha256(b"".join(self.toplu(a).tobytes() for a in range(bas, son))).hexdigest()[:16]


def bolum_parca(akis, belge_ids, tok, metinler):
    baslik("13. Token'lanmış parça dosyaları ve yeniden üretilebilir veri sırası")
    kayit = parca_yaz(akis, belge_ids, PARCA)
    boyut = sum((PARCA / k["dosya"]).stat().st_size for k in kayit)
    print(f"{len(kayit)} parça, toplam {sum(k['token'] for k in kayit):,} token, disk {boyut / 1e6:.2f} MB (token başına {boyut / len(akis):.3f} bayt)")
    ind, parcalar = parca_oku(PARCA)
    esit("geri okunan token = yazılan token", int(sum(len(x) for x in parcalar)), len(akis))
    birlesik = np.concatenate([np.asarray(x) for x in parcalar])
    print("geri okunan akış yazılanla aynı:", bool(np.array_equal(birlesik, akis)))
    i0 = int(np.argmax(birlesik == EOS))
    print(f"ilk belge {i0} token; decode(ilk belge) = metin: {tok.decode([int(x) for x in birlesik[:i0]]) == metinler[0]}")
    bozuk = PARCA / "bozuk"
    shutil.copytree(PARCA, bozuk)
    with open(bozuk / "parca_000.bin", "r+b") as f:
        f.seek(100)
        f.write(b"\xff")
    try:
        parca_oku(bozuk)
        print("bozuk parça yakalandı mı: hayır")
    except ValueError:
        print("bozuk parça yakalandı mı: evet (sha256 uyuşmadı)")
    shutil.rmtree(bozuk)
    o1 = Okuyucu(parcalar, 8, T, tohum=7)
    o2 = Okuyucu(parcalar, 8, T, tohum=7)
    o3 = Okuyucu(parcalar, 8, T, tohum=8)
    print(f"pencere sayısı {len(o1.pencere)}, epoch başına {o1.adim_epoch} adım (B=8)")
    print("adım 0-9 özeti: aynı tohum", o1.ozet(0, 10), o2.ozet(0, 10), "| başka tohum", o3.ozet(0, 10))
    print("kaldığı yerden devam (adım 5'ten 10'a): ", o2.ozet(5, 10), "= birinci çalıştırmanın 5-10 özeti:", o1.ozet(5, 10))
    p0 = np.random.default_rng([7, 0]).permutation(len(o1.pencere))
    p1 = np.random.default_rng([7, 1]).permutation(len(o1.pencere))
    print(f"epoch 0 permütasyonu her pencereyi tam bir kez içerir: {bool(np.array_equal(np.sort(p0), np.arange(len(p0))))}; epoch 0 ile 1 aynı sırada mı: {bool(np.array_equal(p0, p1))}")
    assert o1.ozet(0, 10) == o2.ozet(0, 10) != o3.ozet(0, 10) and o1.ozet(5, 10) == o2.ozet(5, 10)
    print(f"numpy {np.__version__} (permütasyon akışı bu sürüme bağlıdır; sürümü kayda yaz)")


# ================================================================ 11. GPU deneyleri
def pencereler(tokenler, adet=None):
    n = (len(tokenler) - 1) // T
    n = n if adet is None else min(n, adet)
    return np.stack([np.asarray(tokenler[i * T:i * T + T + 1], dtype=np.int64) for i in range(n)])


@torch.no_grad()
def kayip_pencere(model, W):
    model.eval()
    toplam, sayi = 0.0, 0
    for b0 in range(0, len(W), 64):
        x = torch.from_numpy(W[b0:b0 + 64]).to(AYGIT)
        with torch.autocast(AYGIT, dtype=torch.bfloat16):
            _, kayip = model(x[:, :-1], x[:, 1:])
        toplam += kayip.item() * (x.shape[0] * T)
        sayi += x.shape[0] * T
    model.train()
    return toplam / sayi


def pencere_sirasi(n, toplam, tohum):
    sira, e = [], 0
    while sum(len(s) for s in sira) < toplam:
        sira.append(np.random.default_rng([tohum, e]).permutation(n))
        e += 1
    return np.concatenate(sira)[:toplam]


def egit_havuz(W, adim, tohum, B=8, lr=1e-3, wd=0.1, warm=20, dropout=0.0):
    """Havuzdaki pencerelerden epoch epoch (yerine koymadan) çeker; Ders 0008'in GPT'si ve AdamW grupları."""
    torch.manual_seed(tohum)
    model = g.GPT(**CFG, dropout=dropout).to(AYGIT)
    opt, _ = g.optimizer_kur(model, lr, wd)
    Wt = torch.from_numpy(W).to(AYGIT)
    sira = pencere_sirasi(len(W), adim * B, tohum)
    for a in range(adim):
        for grup in opt.param_groups:
            grup["lr"] = g.lr_cizelge(a, lr, lr / 10, warm, adim)
        x = Wt[torch.from_numpy(sira[a * B:(a + 1) * B]).to(AYGIT)]
        with torch.autocast(AYGIT, dtype=torch.bfloat16):
            _, kayip = model(x[:, :-1], x[:, 1:])
        opt.zero_grad(set_to_none=True)
        kayip.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    return model


def ort_std(x):
    x = np.array(x)
    return f"{x.mean():.4f} +- {x.std(ddof=1):.4f}"


def deney_hat(ham_ids, temiz_ids, dogr_W):
    baslik("14. GPU deneyi A: ham tarama mı, süzülmüş tarama mı? (aynı token bütçesi)")
    akis = lambda ids: np.concatenate([np.array(x + [EOS]) for x in ids])  # noqa: E731
    Wh, Wt_ = pencereler(akis(ham_ids)), pencereler(akis(temiz_ids))
    adim = 400
    print(f"ham havuz: {len(Wh) * T:,} token ({len(Wh)} pencere), temiz havuz: {len(Wt_) * T:,} token ({len(Wt_)} pencere); bütçe {adim} adım x 8 x {T} = {adim * 8 * T:,} token")
    print(f"epoch: ham {adim * 8 / len(Wh):.2f}, temiz {adim * 8 / len(Wt_):.2f}; doğrulama penceresi {len(dogr_W)}")
    sonuc = {}
    for ad, W in (("ham", Wh), ("temiz", Wt_)):
        v = []
        for tohum in range(3):
            m = egit_havuz(W, adim, tohum)
            v.append(kayip_pencere(m, dogr_W))
            del m
        sonuc[ad] = v
        print(f"  {ad:5s}: doğrulama kaybı {ort_std(v)}  (tohumlar: {', '.join(f'{x:.4f}' for x in v)})")
    fark = np.array(sonuc["ham"]) - np.array(sonuc["temiz"])
    print(f"  ham - temiz = {fark.mean():+.4f} nat/token (3 tohumda hepsi pozitif mi: {bool(np.all(fark > 0))})")
    SONUC["hat"] = sonuc
    torch.cuda.empty_cache()


def deney_epoch(egitim_W, dogr_W):
    baslik("15. GPU deneyi B: aynı token bütçesi, azalan benzersiz veri (epoch arttıkça)")
    adim, B = 200, 8
    print(f"bütçe: {adim} adım x {B} x {T} = {adim * B * T:,} token; havuz = temiz eğitim metninin ilk m penceresi")
    satir = []
    for e in (1, 4, 16, 64):
        m_pen = adim * B // e
        tr_k, va_k = [], []
        for tohum in range(3):
            model = egit_havuz(egitim_W[:m_pen], adim, tohum)
            tr_k.append(kayip_pencere(model, egitim_W[:m_pen]))
            va_k.append(kayip_pencere(model, dogr_W))
            del model
        satir.append((e, m_pen, tr_k, va_k))
        print(f"  epoch {e:2d}: havuz {m_pen:4d} pencere ({m_pen * T:7,} token) | havuz kaybı {ort_std(tr_k)} | doğrulama {ort_std(va_k)} | fark {np.mean(va_k) - np.mean(tr_k):+.3f}")
    SONUC["epoch"] = satir
    torch.cuda.empty_cache()


def deney_bulasma(egitim_W, dogr_W):
    baslik("16. GPU deneyi C: test penceresi eğitim akışına sızarsa")
    adim, B = 400, 8
    test_W, kontrol_W = dogr_W[:16], dogr_W[16:]
    print(f"bütçe {adim} adım x {B} x {T} = {adim * B * T:,} token; havuz {len(egitim_W)} pencere + r kopya x 16 test penceresi; kontrol: sızmayan {len(kontrol_W)} doğrulama penceresi")
    satir = []
    for r in (0, 1, 4, 16):
        W = np.concatenate([egitim_W] + [test_W] * r) if r else egitim_W
        t_k, k_k = [], []
        for tohum in range(3):
            model = egit_havuz(W, adim, tohum)
            t_k.append(kayip_pencere(model, test_W))
            k_k.append(kayip_pencere(model, kontrol_W))
            del model
        satir.append((r, t_k, k_k))
        print(f"  r = {r:2d}: sızan test penceresi kaybı {ort_std(t_k)} | kontrol kaybı {ort_std(k_k)} | fark (kontrol - test) {np.mean(k_k) - np.mean(t_k):+.4f}")
    SONUC["bulasma"] = satir
    torch.cuda.empty_cache()


# ================================================================ grafikler
def ciz():
    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=120)
    s = np.linspace(0, 1, 400)
    ax.plot(s, kume_orani(s, 14, 8), label="FineWeb: 14 bant x 8 satır (112 hash)")
    ax.plot(s, kume_orani(s, 450, 20), "--", label="RefinedWeb: 450 bant x 20 satır (9000 hash)")
    ax.plot(s, kume_orani(s, 9, 13), ":", label="9 bant x 13 satır (117 hash)")
    nk = SONUC["s_egrisi"]
    ax.scatter([x[0] for x in nk], [x[1] for x in nk], color="k", zorder=5, s=18, label="ölçülen (3000 çift, J aralıklarının ortalaması)")
    ax.set_xlabel("5-gram Jaccard benzerliği J")
    ax.set_ylabel("aday eşleşme olasılığı")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(CIKTI / "0009_s_egrisi.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=120)
    ax.hist(SONUC["nokta_iyi"], bins=np.linspace(0, 1, 21), alpha=0.7, label="iyi belgeler")
    ax.hist(SONUC["nokta_gur"], bins=np.linspace(0, 1, 21), alpha=0.7, label="gürültü belgeleri")
    ax.axvline(0.12, color="k", ls="--", lw=1)
    ax.text(0.13, ax.get_ylim()[1] * 0.85, "eşik 0,12", fontsize=8)
    ax.set_xlabel("noktalamayla biten satır oranı")
    ax.set_ylabel("belge sayısı")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(CIKTI / "0009_nokta_orani.png")
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.6), dpi=120)
    ep = SONUC["epoch"]
    x = [e for e, *_ in ep]
    ax[0].errorbar(x, [np.mean(v) for *_, v in ep], [np.std(v, ddof=1) for *_, v in ep], marker="o", label="doğrulama")
    ax[0].errorbar(x, [np.mean(t) for _, _, t, _ in ep], [np.std(t, ddof=1) for _, _, t, _ in ep], marker="s", ls="--", label="havuzun kendisi")
    ax[0].set_xscale("log", base=2)
    ax[0].set_xlabel("epoch (aynı 409 600 token bütçesi)")
    ax[0].set_ylabel("kayıp (nat/token)")
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3)
    bl = SONUC["bulasma"]
    rr = [r for r, *_ in bl]
    ax[1].errorbar(range(len(rr)), [np.mean(t) for _, t, _ in bl], [np.std(t, ddof=1) for _, t, _ in bl], marker="o", label="sızan test pencereleri")
    ax[1].errorbar(range(len(rr)), [np.mean(k) for _, _, k in bl], [np.std(k, ddof=1) for _, _, k in bl], marker="s", ls="--", label="kontrol")
    ax[1].set_xticks(range(len(rr)))
    ax[1].set_xticklabels([str(r) for r in rr])
    ax[1].set_xlabel("sızıntı kopya sayısı r")
    ax[1].set_ylabel("kayıp (nat/token)")
    ax[1].legend(fontsize=8)
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(CIKTI / "0009_epoch_bulasma.png")
    plt.close(fig)


# ================================================================ ana akış
def main():
    sys.stdout.reconfigure(encoding="utf-8")
    CIKTI.mkdir(exist_ok=True)
    t0 = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    print(f"Python {platform.python_version()}, torch {torch.__version__}, numpy {np.__version__}, aygıt {torch.cuda.get_device_name(0)}")
    rng = np.random.default_rng(0)
    tok = g.tokenizer_yukle()
    tr = (VERI / "0001_trwiki.txt").read_text(encoding="utf-8")
    en = (VERI / "tinyshakespeare.txt").read_text(encoding="utf-8")
    n_egitim = int(0.9 * len(en))
    en_egitim, en_dogr = en[:n_egitim], en[n_egitim:]
    sozluk = sozluk_kur(tr, en_egitim)

    bolum_elle()
    baslik("2. Sentetik tarama: gerçek metin + bilinen gürültü, kopya ve kişisel veri")
    belgeler = derlem_kur(tr, en_egitim, rng, sozluk)
    sayim = Counter(b["tur"] for b in belgeler)
    print(f"{len(belgeler)} sayfa; türler:", dict(sorted(sayim.items())))
    print(f"HTML toplam {sum(len(b['html']) for b in belgeler) / 1e6:.2f} MB; gerçek metin {sum(len(b['gercek']) for b in belgeler) / 1e6:.2f} MB; PII yerleştirilen belge {sum(bool(b['pii']) for b in belgeler)}")
    bolum_cikarma(belgeler)
    bolum_dil(belgeler, rng)
    bolum_sezgisel(belgeler, rng)
    bolum_kalite(belgeler, rng)
    bolum_minhash_dogrulama(rng, sozluk)
    bolum_lsh(rng, sozluk)

    cur = [b for b in belgeler if not b["kara"]]
    adimlar = [("çekilen sayfa", belgeler), ("URL kara listesi sonrası", cur)]
    cur = [b for b in cur if b["dil_guven"] >= 0.65]
    adimlar.append(("dil güveni >= 0,65 sonrası", cur))
    cur = [b for b in cur if not b["ret"]]
    adimlar.append(("sezgisel süzgeç sonrası", cur))
    tutulan = bolum_tekillestirme(cur)
    adimlar.append(("tekilleştirme sonrası", tutulan))
    temiz = []
    for b in tutulan:
        m, _ = pii_maskele(b["metin_yogun"])
        temiz.append(dict(b, temiz=m))
    adimlar.append(("PII maskeleme sonrası", temiz))
    temiz = [b for b in temiz if b["kalite"] >= 3]
    adimlar.append(("kalite puanı >= 3 sonrası", temiz))
    baslik("7d. Hat: sayfadan temiz belgeye (sırayla süzme)")
    print("hat özeti:")
    for ad, liste in adimlar:
        print(f"  {ad:30s} {len(liste):5d} belge, {sum(len(b['metin_yogun'].split()) for b in liste):8,} sözcük")
    t_say = Counter(b["tur"] for b in temiz)
    print("temiz derlemin türleri:", dict(sorted(t_say.items())))
    bolum_pii(belgeler, rng)
    bolum_karisim()

    ham_en = [b["metin_ham"] for b in belgeler if b["dil_tahmin"] == "en"]
    temiz_en = [b["temiz"] for b in temiz if b["dil_tahmin"] == "en"]
    bolum_bulasma(temiz_en, en_dogr, rng)
    ham_ids = [tok.encode(m) for m in ham_en]
    temiz_ids = [tok.encode(m) for m in temiz_en]
    tum_ids = [tok.encode(b["temiz"]) for b in temiz]
    akis = bolum_paketleme(tum_ids)
    bolum_parca(akis, tum_ids, tok, [b["temiz"] for b in temiz])

    if "--cpu" in sys.argv:
        return
    bolum_butce(g.numel(g.GPT(**dict(CFG, V=1024))) - 1024 * CFG["d"])
    dogr = np.memmap(CIKTI / "0008_dogrulama.bin", dtype=np.uint16, mode="r")
    egit0 = np.memmap(CIKTI / "0008_egitim.bin", dtype=np.uint16, mode="r")
    dogr_W, egit_W = pencereler(dogr), pencereler(egit0)
    print(f"\n0008 verisi: eğitim {len(egit_W)} pencere, doğrulama {len(dogr_W)} pencere (T={T})")
    deney_hat(ham_ids, temiz_ids, dogr_W)
    deney_epoch(egit_W, dogr_W)
    deney_bulasma(egit_W[:1600], dogr_W)
    ciz()
    print(f"\nPNG: 0009_s_egrisi.png 0009_nokta_orani.png 0009_epoch_bulasma.png")
    print(f"tepe GPU belleği: {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB; toplam süre {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
```

Gerçek çıktı (bu makinede çalıştırıldı):

```
=== 1. Elle örnek: MinHash, LSH ve süzgeç ölçütleri ===
5-gram'lar: ['bir iki üç dört beş', 'iki üç dört beş altı', 'üç dört beş altı yedi']
A = [0, 2, 3], B = [2, 3, 5]: |A kesişim B| = 2, |A birleşim B| = 4, J = 0.5000
720 permütasyonun hepsinde min-hash eşit mi: 360/720 = 0.5000
tam sayım: eşit sayısı: 360 = 360 GEÇTİ
permütasyon 1: rütbeler (3, 0, 5, 1, 4, 2)  h(A) = 1  h(B) = 1  eşit: True
permütasyon 2: rütbeler (1, 4, 0, 5, 2, 3)  h(A) = 0  h(B) = 0  eşit: True
permütasyon 3: rütbeler (5, 2, 1, 0, 3, 4)  h(A) = 0  h(B) = 0  eşit: True
permütasyon 4: rütbeler (2, 5, 3, 4, 0, 1)  h(A) = 2  h(B) = 1  eşit: False
imza A = [1, 0, 0, 2], imza B = [1, 0, 0, 1]; eşit oranı = 0.75 (4 tahmin, J = 0,50)
LSH b=2 bant, r=2 satır, s=0.5: P = 1 - (1 - s^r)^b = 0.4375
4 satırlı belge: noktalamayla biten 0.75; yinelenen satırdaki karakter oranı 0.4681; 30 karakterden kısa satır 1.00
```

```
=== 2. Sentetik tarama: gerçek metin + bilinen gürültü, kopya ve kişisel veri ===
1610 sayfa; türler: {'gurultu_anahtar_yigini': 40, 'gurultu_kelime_salatasi': 40, 'gurultu_kisa': 40, 'gurultu_kod': 40, 'gurultu_lorem': 40, 'gurultu_sembol': 40, 'gurultu_tekrar': 40, 'iyi_en': 786, 'iyi_tr': 284, 'tam_kopya': 100, 'yakin_kopya': 160}
HTML toplam 3.84 MB; gerçek metin 2.13 MB; PII yerleştirilen belge 100
```

```
=== 3. HTML'den metin çıkarma: ham (WET benzeri) ve yoğunluk tabanlı ===
ham  : karakter kesinliği 0.8392  anma 1.0000  kalıp (gezinme/altbilgi) payı 0.1608
yogun: karakter kesinliği 1.0000  anma 1.0000  kalıp (gezinme/altbilgi) payı 0.0000
örnek sayfa (HTML, ilk 200 karakter): <html><head><title>Sayfa</title><script>window.dataLayer=window.dataLayer||[];function gtag(){}</script><style>p{margin:0}</style></head><body><header><nav><a href="/s3">Giriş yap</a> <a href="/s2">İl
ham çıktı, ilk 4 satır: ['Giriş yap İletişim Sepetim Yardım Kategoriler Üye ol', 'Bu site çerez kullanır. Kabul et', "Cengiz Han (doğum adıyla Temuçin,  – 18 Ağustos 1227), Moğol İmparatorluğu'nun kurucusu ve ilk Kağanı olan Moğol komutan ve hükümdardır. Hükümdarlığı döneminde gerçekleştirdiği hiçbir savaşı kaybetmeyen Cengiz Han, dünya tarihinin en büyük askeri liderlerinden birisi olarak kabul edilmektedir. 13. yüzyılın başında Orta Asya'daki tüm göçebe bozkır kavimlerini birleştirip bir ulus hâline getirerek Moğol siyasi kimliği çatısı altında toplamıştır. Cengiz Han, hükümdarlığı döneminde, 1206-1227 arasında, Kuzey Çin'deki Batı Xia ve Jin Hanedanı; Türkistan'daki Kara Hıtay, Maveraünnehir; Harezm, Horasan ve İran'daki Harezmşahlar, Kafkasya'daki Gürcüler, Deşt-i Kıpçak'taki Rus Knezlikleri, Kıpçaklar ile İdil Bulgarları üzerine seferler yaptı ve imparatorluğu döneminde gerçekleştirdiği hiçbir savaşı kaybetmedi. Bunların sonucunda Pasifik Okyanusu'ndan Hazar Denizi'ne ve Karadeniz'in kuzeyine kadar uzanan bir imparatorluk kurdu.", "1162 civarında Moğolistan'daki Onon Nehri yakınlarında doğduğu düşünülen Cengiz Han'ın gerçek adı ''Temuçin''dir. Babası Yesügey, düşman bir kabile olan Tatarlar tarafından zehirlenerek öldürüldüğünde Temuçin henüz 9 yaşındaydı. Temuçin'in kabilesi, küçük yaştaki bir çocuğun liderliğini kabul etmedi ve kardeşleri ve annesiyle birlikte onları ölüme terk ederek kabileden sürdüler. Moğolistan'ın acımasız bozkırlarında kaçarak ve saklanarak hayatta kalmaya çalıştılar. Temuçin daha küçücük bir çocukken, avladıkları bir hayvanı paylaşmak istemeyen üvey kardeşini çıkan bir kavga sonucu öldürdü. 16 yaşına geldiğinde, daha önceden yaptıkları bir anlaşma sayesinde nüfuzlu bir kabileden olan Börte isminde birisiyle evlendi. Henüz 20 yaşına geldiğinde, tüm Moğolistan'da tanınan ve saygı duyulan bir komutan haline gelmeyi başarmıştı. Moğolistan'daki göçebe kavimleri birer birer kendi bayrağı altında birleştirdi. 1206 yılına gelindiğinde Moğolistan'da birlik sağlanmıştı."]
yoğun çıktı, ilk 2 satır: ['Cengiz Han (doğum adıyla Temuçin,  – 18 Ağustos 1227), Moğol', "1162 civarında Moğolistan'daki Onon Nehri yakınlarında doğdu"]
```

```
=== 4. Dil tanıma: fastText benzeri hash'li n-gram sınıflandırıcısı ===
eğitim belgesi 267, sınama belgesi 803, kova 65536, gömme boyutu 16, parametre 1,048,610
ayrılmış iyi belgelerde doğruluk 1.0000; ortalama güven 0.9993
tüm tarama (1610 sayfa): tr 474, en 1136, güven < 0.65: 0
  gürültü 'anahtar_yigini': ortalama güven 0.998, güven < 0.65 olan 0/40
  gürültü 'kelime_salatasi': ortalama güven 0.998, güven < 0.65 olan 0/40
  gürültü 'sembol': ortalama güven 0.992, güven < 0.65 olan 0/40
```

```
=== 5. Sezgisel kalite süzgeçleri: FineWeb eşikleri, sonra eşik uyarlama ===
a) FineWeb'in üç eşiği (noktalama <= 0,12; yinelenen satır karakteri >= 0,10; kısa satır >= 0,67) olduğu gibi:
  gurultu_anahtar_yigini     40 belge, reddedilen   40 (100.0%)
  gurultu_kelime_salatasi    40 belge, reddedilen    0 (  0.0%)
  gurultu_kisa               40 belge, reddedilen   40 (100.0%)
  gurultu_kod                40 belge, reddedilen   40 (100.0%)
  gurultu_lorem              40 belge, reddedilen   40 (100.0%)
  gurultu_sembol             40 belge, reddedilen   40 (100.0%)
  gurultu_tekrar             40 belge, reddedilen   40 (100.0%)
  iyi_en                    786 belge, reddedilen  182 ( 23.2%)
  iyi_tr                    284 belge, reddedilen    2 (  0.7%)
  tam_kopya                 100 belge, reddedilen   18 ( 18.0%)
  yakin_kopya               160 belge, reddedilen   24 ( 15.0%)
ret nedenleri (bir belge birden çok neden taşıyabilir): {'kopya_satır': 312, 'noktalama': 134, 'kısa_satır': 84, 'sembol': 80, 'kısa': 44, 'küme_parantezi': 40, 'lorem': 40}
iyi belgelerde yanlış ret 17.20%  (iyi_en dizeleri konuşma biçiminde: 'ROMEO:' gibi kısa ve yinelenen satırlar)
b) uyarlanmış eşikler (kalibrasyon: iyi belgelerin %30'u = 321 belge; en uç değerin %5 ötesi): noktalama <= 0.000; kopya satır >= 0.297; kısa satır >= 0.919
  gurultu_anahtar_yigini     40 belge, reddedilen   40 (100.0%)
  gurultu_kelime_salatasi    40 belge, reddedilen    0 (  0.0%)
  gurultu_kisa               40 belge, reddedilen   40 (100.0%)
  gurultu_kod                40 belge, reddedilen   40 (100.0%)
  gurultu_lorem              40 belge, reddedilen   40 (100.0%)
  gurultu_sembol             40 belge, reddedilen   40 (100.0%)
  gurultu_tekrar             40 belge, reddedilen   40 (100.0%)
  iyi_en                    786 belge, reddedilen    5 (  0.6%)
  iyi_tr                    284 belge, reddedilen    2 (  0.7%)
  tam_kopya                 100 belge, reddedilen    2 (  2.0%)
  yakin_kopya               160 belge, reddedilen    1 (  0.6%)
kalibrasyonda kullanılmayan iyi belgelerde yanlış ret 0.80%; gürültüde kaçan 40/280 -> {'gurultu_kelime_salatasi': 40}
noktalamayla biten satır oranı: iyi ortalama 0.492, gürültü ortalama 0.571
```

```
=== 6. Model tabanlı kalite: öğretmen puanı (0-5) -> hash'li öğrenci -> eşik 3 ===
başvuru bigram kapsaması (başvuru dışı belgeler): ortalama, en küçük: {'gurultu_anahtar_yigini': (0.0, 0.0), 'gurultu_kelime_salatasi': (0.003, 0.0), 'gurultu_kisa': (0.0, 0.0), 'gurultu_kod': (0.001, 0.0), 'gurultu_lorem': (0.0, 0.0), 'gurultu_sembol': (0.0, 0.0), 'gurultu_tekrar': (0.0, 0.0), 'iyi_en': (0.526, 0.279), 'iyi_tr': (0.179, 0.021), 'tam_kopya': (0.418, 0.08), 'yakin_kopya': (0.337, 0.046)}
  iyi_en: yüzdelikler 5/25/50/95 = [0.422, 0.48, 0.522, 0.638]
  iyi_tr: yüzdelikler 5/25/50/95 = [0.081, 0.128, 0.165, 0.321]
öğretmen puanı dağılımı (0..5): [11, 269, 0, 8, 65, 595]
öğrenci: eğitim 663, ayrılmış 285; tam isabet 0.611; ortalama mutlak hata 0.636
  eşik >= 2: kesinlik 0.784 anma 1.000 F1 0.879; tutulan oran 0.860
  eşik >= 3: kesinlik 0.857 anma 1.000 F1 0.923; tutulan oran 0.786
  eşik >= 4: kesinlik 0.962 anma 0.932 F1 0.947; tutulan oran 0.649
öğrenci puanı ortalaması (tüm tarama), tür başına: {'gurultu_anahtar_yigini': 1.48, 'gurultu_kelime_salatasi': 1.38, 'gurultu_kisa': 1.52, 'gurultu_kod': 1.0, 'gurultu_lorem': 1.0, 'gurultu_sembol': 1.32, 'gurultu_tekrar': 1.32, 'iyi_en': 4.92, 'iyi_tr': 4.06, 'tam_kopya': 4.75, 'yakin_kopya': 4.41}
kelime salatası (sezgiselden kaçanlar): puanı >= 3 olan 6/40; iyi belgelerde puanı < 3 olan 0/1070
  GPT-3 yeniden örnekleme, puan 1.0: ölçülen 1.00000  formül (2-s)^-9 = 1.00000
  GPT-3 yeniden örnekleme, puan 0.8: ölçülen 0.19359  formül (2-s)^-9 = 0.19381
  GPT-3 yeniden örnekleme, puan 0.5: ölçülen 0.02607  formül (2-s)^-9 = 0.02601
  GPT-3 yeniden örnekleme, puan 0.2: ölçülen 0.00503  formül (2-s)^-9 = 0.00504
```

```
=== 7a. MinHash: P[min-hash eşit] = J ve imza tahmincisinin hatası ===
J = 0.1994: 112 hash ile tahmin 0.1518; kuramsal std = sqrt(J(1-J)/112) = 0.0378; fark 1.26 std
J = 0.5009: 112 hash ile tahmin 0.4554; kuramsal std = sqrt(J(1-J)/112) = 0.0472; fark 0.96 std
J = 0.8018: 112 hash ile tahmin 0.8393; kuramsal std = sqrt(J(1-J)/112) = 0.0377; fark 1.00 std
J = 0.8018: 300 bağımsız aile, imza tahmini ortalama 0.8005, std 0.0384 (kuram 0.0377)
en kötü durum std = 0,5/sqrt(112) = 0.0472
```

```
=== 7b. LSH bantlama: 1-(1-s^r)^b, eşik ve ampirik S eğrisi ===
b= 14, r= 8 (k=112): en dik nokta s* = ((r-1)/(br-1))^(1/r) = 0.7079; (1/b)^(1/r) = 0.7190; P(s*) = 0.5983
b=  9, r=13 (k=117): en dik nokta s* = ((r-1)/(br-1))^(1/r) = 0.8399; (1/b)^(1/r) = 0.8445; P(s*) = 0.6257
b=450, r=20 (k=9000): en dik nokta s* = ((r-1)/(br-1))^(1/r) = 0.7349; (1/b)^(1/r) = 0.7368; P(s*) = 0.6137
  FineWeb (14x8) s=0.7: P = 0.5645
  FineWeb (14x8) s=0.75: P = 0.7716
  FineWeb (14x8) s=0.8: P = 0.9235
  FineWeb (14x8) s=0.85: P = 0.9884
  FineWeb (14x8) s=0.3: P = 0.0009  (yanlış pozitif tarafı)
  FineWeb (14x8) s=0.5: P = 0.0533  (yanlış pozitif tarafı)
  FineWeb (14x8) s=0.6: P = 0.2111  (yanlış pozitif tarafı)
3000 çift; J aralığı [0.011, 1.000]; imza tahmini ile J arasında ortalama mutlak hata 0.0269
  J in [0.0, 0.1):  832 çift, ortalama J 0.062, ölçülen eşleşme 0.000, kuram 0.000
  J in [0.1, 0.2):  700 çift, ortalama J 0.144, ölçülen eşleşme 0.000, kuram 0.000
  J in [0.2, 0.3):  409 çift, ortalama J 0.248, ölçülen eşleşme 0.000, kuram 0.000
  J in [0.3, 0.4):  272 çift, ortalama J 0.345, ölçülen eşleşme 0.000, kuram 0.003
  J in [0.4, 0.5):  183 çift, ortalama J 0.446, ölçülen eşleşme 0.038, kuram 0.025
  J in [0.5, 0.6):  170 çift, ortalama J 0.549, ölçülen eşleşme 0.076, kuram 0.117
  J in [0.6, 0.7):  138 çift, ortalama J 0.647, ölçülen eşleşme 0.319, kuram 0.362
  J in [0.7, 0.8):  120 çift, ortalama J 0.742, ölçülen eşleşme 0.708, kuram 0.732
  J in [0.8, 0.9):   93 çift, ortalama J 0.846, ölçülen eşleşme 0.946, kuram 0.975
  J in [0.9, 1.0):   83 çift, ortalama J 0.963, ölçülen eşleşme 1.000, kuram 1.000
  sözcük değişim oranı q=0.02: 5-gram sağ kalma p=(1-q)^5 = 0.9039, J = p/(2-p) = 0.8247; P(eşleşme, 14x8) = 0.9656
  sözcük değişim oranı q=0.05: 5-gram sağ kalma p=(1-q)^5 = 0.7738, J = p/(2-p) = 0.6310; P(eşleşme, 14x8) = 0.2999
  sözcük değişim oranı q=0.10: 5-gram sağ kalma p=(1-q)^5 = 0.5905, J = p/(2-p) = 0.4189; P(eşleşme, 14x8) = 0.0132
  sözcük değişim oranı q=0.20: 5-gram sağ kalma p=(1-q)^5 = 0.3277, J = p/(2-p) = 0.1959; P(eşleşme, 14x8) = 0.0000
  ölçülen ortalama J (200 çift): [0.8303, 0.6362, 0.4295, 0.1989]  formül: [0.8247, 0.631, 0.4189, 0.1959]
```

```
=== 7c. Tekilleştirme: tam eşleşme (hash) ve yakın eşleşme (MinHash + LSH) ===
tam eşleşme: 1306 -> 1216 belge; atılan 90; atılanların türleri {'tam_kopya': 90}
  süzgeçlerden geçen tam kopya 95; bulunan 90
  64 bit hash'te 10^10 belgede beklenen çakışma çifti n(n-1)/2 / 2^64 = 2.71; 128 bit: 1.47e-19
LSH aday çifti 24; gerçek J: >= 0,75 olan 12, 0,5-0,75 arası 12, < 0,5 olan 0
  yakın kopya, gerçek J in [0.00, 0.30):  68 belge, kümeye alınan 0.000  kuram ortalaması 0.000
  yakın kopya, gerçek J in [0.30, 0.50):  35 belge, kümeye alınan 0.000  kuram ortalaması 0.019
  yakın kopya, gerçek J in [0.50, 0.75):  25 belge, kümeye alınan 0.480  kuram ortalaması 0.253
  yakın kopya, gerçek J in [0.75, 0.90):  10 belge, kümeye alınan 0.900  kuram ortalaması 0.964
  yakın kopya, gerçek J in [0.90, 1.01):   3 belge, kümeye alınan 1.000  kuram ortalaması 1.000
küme sayısı: 1192 belge tutuldu (1216 -> 1192); tutulanlar arasında yakın kopya 130, iyi orijinal 1018/1018
```

```
=== 7d. Hat: sayfadan temiz belgeye (sırayla süzme) ===
hat özeti:
  çekilen sayfa                   1610 belge,  346,040 sözcük
  URL kara listesi sonrası        1546 belge,  331,120 sözcük
  dil güveni >= 0,65 sonrası      1546 belge,  331,120 sözcük
  sezgisel süzgeç sonrası         1306 belge,  299,594 sözcük
  tekilleştirme sonrası           1192 belge,  274,238 sözcük
  PII maskeleme sonrası           1192 belge,  274,238 sözcük
  kalite puanı >= 3 sonrası       1159 belge,  269,130 sözcük
temiz derlemin türleri: {'gurultu_kelime_salatasi': 6, 'iyi_en': 746, 'iyi_tr': 272, 'tam_kopya': 5, 'yakin_kopya': 130}
```

```
=== 8. Kişisel veri maskeleme ve kara liste ===
yerleştirilen: {'EPOSTA': 89, 'TELEFON': 89, 'TCKN': 89, 'IP': 89}  bulunan: {'EPOSTA': 89, 'TELEFON': 89, 'TCKN': 89, 'IP': 89}  PII olmayan belgelerde yanlış pozitif: {}
rastgele 11 haneli sayıların TC kimlik sağlamasını geçme oranı 0.0098 (kuram 1/100)
üretilen kimliklerin sağlamayı geçmesi 1.0000
10000000078 sağlamayı geçer mi: True | 12345678901: False
maskeleme örneği: Ulaşın: <EPOSTA>, <TELEFON>, kimlik <TCKN>, sayı 12345678901, ip <IP>, 300.1.1.1.
kara listedeki alan adı: 64 belge (0.040); alanlar ['kumar-bahis.example', 'yetiskin-icerik.example']
```

```
=== 9. Veri karışımı ve epoch: e_i = w_i D / n_i (GPT-3, Tablo 2.2) ===
toplam n = 499 milyar token; D = 300 milyar; ağırlık toplamı = 101%
  Common Crawl (süzülmüş)  n=410B w=60%  e = w D/n =  0.44  tablo 0.44  yuvarlama aralığı [0.43, 0.44] içinde: True  (tablonun e'sinden n = 409.1B)
  WebText2                 n= 19B w=22%  e = w D/n =  3.47  tablo 2.90  yuvarlama aralığı [3.31, 3.65] içinde: False  (tablonun e'sinden n =  22.8B)
  Books1                   n= 12B w= 8%  e = w D/n =  2.00  tablo 1.90  yuvarlama aralığı [1.80, 2.22] içinde: True  (tablonun e'sinden n =  12.6B)
  Books2                   n= 55B w= 8%  e = w D/n =  0.44  tablo 0.43  yuvarlama aralığı [0.41, 0.47] içinde: True  (tablonun e'sinden n =  55.8B)
  Wikipedia                n=  3B w= 3%  e = w D/n =  3.00  tablo 3.40  yuvarlama aralığı [2.14, 4.20] içinde: True  (tablonun e'sinden n =   2.6B)
ağırlıklı ortalama epoch = sum(w_i e_i) = 1.190
ağırlık n ile orantılı olsaydı her veri kümesi 0.601 epoch görürdü; Common Crawl payı 82% olurdu, GPT-3'te 60% aldı
  Chinchilla Tablo A1 MassiveWeb  ağırlık 45%  1,4T token'da epoch 1.24  -> n = w D / e =   508.1 milyar token
  Chinchilla Tablo A1 Books       ağırlık 30%  1,4T token'da epoch 0.75  -> n = w D / e =   560.0 milyar token
  Chinchilla Tablo A1 C4          ağırlık 10%  1,4T token'da epoch 0.77  -> n = w D / e =   181.8 milyar token
  Chinchilla Tablo A1 News        ağırlık 10%  1,4T token'da epoch 0.21  -> n = w D / e =   666.7 milyar token
  Chinchilla Tablo A1 GitHub      ağırlık  4%  1,4T token'da epoch 0.13  -> n = w D / e =   430.8 milyar token
  Chinchilla Tablo A1 Wikipedia   ağırlık  1%  1,4T token'da epoch 3.40  -> n = w D / e =     4.1 milyar token
```

```
=== 10. Token bütçesi ve tekrar: Kaplan (4.4) ile 0008'in verisi ===
gömme dışı parametre N = 10,621,824; D >= 5e3 N^0,74 = 791,329,469 token; 0008'in eğitim verisi 411,158 token = gereken verinin 1/1,925'i
0008: 450 adım x 64 x 256 = 7,372,800 token = 17.9 epoch
Chinchilla ön izlemesi (Ders 0010): D ~ 20 N -> 212,436,480 token; bu da 517 epoch eder

0008 verisi: eğitim 1606 pencere, doğrulama 193 pencere (T=256)
```

```
=== 11. Test kümesi bulaşması: n-gram örtüşmesi (GPT-3 Ek C) ===
temiz İngilizce belge 851 + sızıntılı belge 30; test öğesi 30 (40 sözcük), kontrol öğesi 30
  n =  5: birebir 1.00 | her 10. sözcük değişik 1.00 | her 4. sözcük değişik 0.00 | kontrol (yanlış pozitif) 0.10
  n =  8: birebir 1.00 | her 10. sözcük değişik 1.00 | her 4. sözcük değişik 0.00 | kontrol (yanlış pozitif) 0.00
  n = 13: birebir 1.00 | her 10. sözcük değişik 0.00 | her 4. sözcük değişik 0.00 | kontrol (yanlış pozitif) 0.00
  n = 20: birebir 1.00 | her 10. sözcük değişik 0.00 | her 4. sözcük değişik 0.00 | kontrol (yanlış pozitif) 0.00
```

```
=== 12. Paketleme (packing) ve belge sınırı maskesi ===
belge sayısı 1159; EOS dahil token 877,219; ortalama 756.9; medyan 579; en uzun 5430
  her belge ayrı diziye dolgulu: 1,026,560 konum, dolgu payı 0.145
  her belge ilk 256 token'a kırpılsa: tutulan 291,915 token, atılan pay 0.667
  paketleme (birleştir, 256 + 1 pencere): 877,056 token kullanılır; son yarım pencere atılır, kayıp 163 token
ilk 64 pencerede ortalama izinli (sorgu, anahtar) çifti: belge maskeli 31764.0; yalnız nedensel 32896.0; oran 0.966
maske sayımı = sum_d L_d (L_d+1)/2 (64 pencere toplamı): 2,032,894 = 2,032,894 GEÇTİ
pencere başına belge sayısı: ortalama 1.34; en çok 3
```

```
=== 13. Token'lanmış parça dosyaları ve yeniden üretilebilir veri sırası ===
7 parça, toplam 877,219 token, disk 1.75 MB (token başına 2.000 bayt)
geri okunan token = yazılan token: 877,219 = 877,219 GEÇTİ
geri okunan akış yazılanla aynı: True
ilk belge 1923 token; decode(ilk belge) = metin: True
bozuk parça yakalandı mı: evet (sha256 uyuşmadı)
pencere sayısı 3420, epoch başına 427 adım (B=8)
adım 0-9 özeti: aynı tohum 3c662aefe85cadcf 3c662aefe85cadcf | başka tohum b8410aeafae124da
kaldığı yerden devam (adım 5'ten 10'a):  86427d1fef87c25d = birinci çalıştırmanın 5-10 özeti: 86427d1fef87c25d
epoch 0 permütasyonu her pencereyi tam bir kez içerir: True; epoch 0 ile 1 aynı sırada mı: False
numpy 2.5.4 (permütasyon akışı bu sürüme bağlıdır; sürümü kayda yaz)
```

```
=== 14. GPU deneyi A: ham tarama mı, süzülmüş tarama mı? (aynı token bütçesi) ===
ham havuz: 848,640 token (3315 pencere), temiz havuz: 449,536 token (1756 pencere); bütçe 400 adım x 8 x 256 = 819,200 token
epoch: ham 0.97, temiz 1.82; doğrulama penceresi 193
  ham  : doğrulama kaybı 3.7818 +- 0.0079  (tohumlar: 3.7865, 3.7862, 3.7727)
  temiz: doğrulama kaybı 3.5888 +- 0.0396  (tohumlar: 3.5576, 3.6334, 3.5755)
  ham - temiz = +0.1930 nat/token (3 tohumda hepsi pozitif mi: True)
```

```
=== 15. GPU deneyi B: aynı token bütçesi, azalan benzersiz veri (epoch arttıkça) ===
bütçe: 200 adım x 8 x 256 = 409,600 token; havuz = temiz eğitim metninin ilk m penceresi
  epoch  1: havuz 1600 pencere (409,600 token) | havuz kaybı 4.0066 +- 0.1175 | doğrulama 4.0914 +- 0.0924 | fark +0.085
  epoch  4: havuz  400 pencere (102,400 token) | havuz kaybı 3.4636 +- 0.0141 | doğrulama 4.4045 +- 0.0279 | fark +0.941
  epoch 16: havuz  100 pencere ( 25,600 token) | havuz kaybı 0.6476 +- 0.0796 | doğrulama 5.8313 +- 0.0633 | fark +5.184
  epoch 64: havuz   25 pencere (  6,400 token) | havuz kaybı 0.0031 +- 0.0000 | doğrulama 7.5065 +- 0.0301 | fark +7.503
```

```
=== 16. GPU deneyi C: test penceresi eğitim akışına sızarsa ===
bütçe 400 adım x 8 x 256 = 819,200 token; havuz 1600 pencere + r kopya x 16 test penceresi; kontrol: sızmayan 177 doğrulama penceresi
  r =  0: sızan test penceresi kaybı 3.4041 +- 0.0825 | kontrol kaybı 3.6404 +- 0.0559 | fark (kontrol - test) +0.2363
  r =  1: sızan test penceresi kaybı 3.0736 +- 0.0184 | kontrol kaybı 3.5885 +- 0.0161 | fark (kontrol - test) +0.5148
  r =  4: sızan test penceresi kaybı 2.6043 +- 0.0168 | kontrol kaybı 3.5412 +- 0.0131 | fark (kontrol - test) +0.9369
  r = 16: sızan test penceresi kaybı 1.0291 +- 0.0265 | kontrol kaybı 3.5922 +- 0.0143 | fark (kontrol - test) +2.5631

PNG: 0009_s_egrisi.png 0009_nokta_orani.png 0009_epoch_bulasma.png
tepe GPU belleği: 0.52 GiB; toplam süre 342 s
```

**Çıktıyı oku.**

- **Bölüm 1:** 720 permütasyonun 360'ında min-hash eşit; *J* = 0,5 ile tam uyar. Dört permütasyonlu imza 0,75 verir (*k* = 4 için *σ* = 0,25). LSH 2×2: 0,4375. Dört satırlı belgenin ölçütleri elle hesaplananla aynı: 0,75; 0,4681; 1,00.
- **Bölüm 2:** 1610 sayfa: 786 İngilizce ve 284 Türkçe iyi sayfa, 280 gürültü (7 tür × 40), 100 tam kopya, 160 yakın kopya. 100 sayfaya kişisel veri satırı yerleştirildi.
- **Bölüm 3:** ham kipte çıkarılan karakterlerin %16,08'i gezinme, çerez, yan kutu ve altbilgidir (kesinlik 0,8392). Yoğunluk kipi bunları tamamen atar (kesinlik 1,0000) ve gerçek metnin hiçbirini kaybetmez (anma 1,0000). Şablon temiz olduğu için sonuç iyimserdir.
- **Bölüm 4:** ayrılmış 803 iyi sayfada doğruluk 1,0000; model 1 048 610 parametreli, formülle aynı. 1610 sayfanın 474'ü Türkçe, 1136'sı İngilizce çıktı; güveni 0,65'in altında sayfa yok. Gürültü sayfaları da yüksek güven alır: dil tanıma kaliteyi ölçmez.
- **Bölüm 5:** FineWeb'in üç eşiği web düzyazısı için seçilmiştir. İyi sayfaların %17,20'sini (İngilizce konuşma biçimli sayfaların %23,2'sini) atar; en büyük neden `ρ_(kopya)` (312 ret nedeni). Nedeni: "ROMEO:" gibi kısa, yinelenen satırlar. Eşiği iyi belgelerin %30'una göre uyarlayınca (`ρ_(kopya) ≥ 0,297`, `ρ_(kısa) ≥ 0,919`, *ρ*ₙₒₖₜₐ ≤ 0) kalibrasyona girmemiş iyi sayfalarda yanlış ret %0,80 olur. Gürültünün 240'ı (6 tür × 40) atılır; 40 "kelime salatası" sayfasının hepsi kaçar.
- **Bölüm 6:** öğretmen puanı iki küme yapar: 0-1 (280 sayfa) ve 4-5 (660 sayfa); 3 alan yalnız 8 sayfa. Öğrenci ayrılmış 285 sayfada eşik 3'te kesinlik 0,857, anma 1,000, *F*₁ = 0,923 alır (FineWeb-Edu'nun eşik 3 değeri %82). Sezgiselden kaçan 40 salata sayfasının 34'ü 3'ün altında kalır; 6'sı geçer. İyi sayfalardan 3'ün altına düşen yok (0/1070). Pareto kuralı: ölçülen tutma olasılığı (2 − *s*)⁻⁹ ile üçüncü ondalığa kadar uyar (*s* = 0,5: 0,02607 ve 0,02601).
- **Bölüm 7a:** *k* = 112 ile tek imza çiftinin hatası *J* = 0,2; 0,5; 0,8 için 1,26; 0,96; 1,00 standart sapma. 300 bağımsız hash ailesinde ortalama 0,8005 (*J* = 0,8018), standart sapma 0,0384 (kuram 0,0377): tahmin edici yansız ve varyans formülü tutuyor.
- **Bölüm 7b:** `s^⋆` formülü FineWeb düzeni için 0,7079; Ek E.1 değerleri (0,5645; 0,7716; 0,9235; 0,9884) çıkıyor. 3000 sentetik çiftte ölçülen aday oranı kuramı izler: *J* ∈ [0,7; 0,8) için 0,708 ölçülen ve 0,732 kuram; [0,8; 0,9) için 0,946 ve 0,975; [0,9; 1] için 1,000 ve 1,000. Düşük benzerlikte (*J* < 0,4) hiçbir yanlış aday yok. Sözcük değişim oranı *q*'dan *J*'ye formül: ölçülen ortalama *J* 0,8303; 0,6362; 0,4295; 0,1989 (formül 0,8247; 0,6310; 0,4189; 0,1959).
- **Bölüm 7c:** tam eşleşme 95 tam kopyanın 90'ını atar (5'inin aslı URL kara listesinde atılmış, kopyası tek örnek kaldı). Yakın eşleşmede 24 aday çifti çıkar; gerçek *J* hepsinde ≥ 0,5 (12'si ≥ 0,75). Planlı yakın kopyalardan *J* ≥ 0,75 olanların %90 ile %100'ü yakalanır; *J* < 0,5 olanların hiçbiri yakalanmaz. Bu 103 kopya (68 + 35) hatta kalır: tekilleştirme eşiğin altındaki kopyaları bilerek bırakır. Not: [0,5; 0,75) kutusunda yalnız 25 belge var; 12'si yakalandı, kuram 6,3 bekler. Küçük örneklem; 7b'deki 3000 çift daha güvenilir bir eğri verir.
- **Bölüm 7d:** hat 1610 sayfadan 1159 belgeye iner: kara liste 64, sezgisel 240, tam eşleşme 90, yakın eşleşme 24, kalite 33 belge atar. Temiz derlemde hâlâ 6 salata sayfası, 5 tam kopya (aslı atılmış) ve 130 yakın kopya vardır.
- **Bölüm 8:** yerleştirilen dört kişisel veri türünün hepsi bulundu (her türden 89), kişisel veri içermeyen sayfalarda yanlış pozitif yok. Rastgele 11 haneli sayıların 0,0098'i kimlik sağlamasını geçer (kuram 0,01). Örnekte "12345678901" ve "300.1.1.1" maskelenmez.
- **Bölüm 9:** GPT-3 tablosunun epoch sütunu WebText2 hariç yuvarlama aralığına düşer; WebText2 için tablodan geri çözülen *n* 22,8 milyar çıkar (tabloda 19). Ağırlıklı ortalama epoch 1,19. Chinchilla Tablo A1'de Vikipedi 3,40 epoch görür.
- **Bölüm 10:** D ≳ 7,9×10⁸ token gerekirken eldeki 411 158 token'ın 1/1925'i var. 0008 verisini 17,9, Chinchilla'nın 20 token/parametre kuralı 517 kez tekrarlar.
- **Bölüm 11:** *n* = 5 ve *n* = 8 her 10. sözcüğü değiştirilmiş sızıntıyı yakalar (1,00), *n* = 13 ve 20 kaçırır (0,00); birebir kopyayı hepsi yakalar. Her 4. sözcüğü değişen sızıntıyı hiçbir *n* yakalamaz. Yanlış pozitif (sızmamış kontrol öğeleri): *n* = 5 için 0,10 (ortak deyimler), *n* ≥ 8 için 0. Duyarlılık ile kesinlik arasında takas görünür.
- **Bölüm 12:** 1159 belge, 877 219 token; ortalama 757, medyan 579 token. Dolgulu diziler %14,5 boşa gider; ilk 256 token'a kırpmak token'ların %66,7'sini atar. Paketleme yalnız son 163 token'ı kaybeder. Belge maskesi izinli çiftlerin oranını 0,966'ya indirir (belgeler çoğunlukla pencereden uzun olduğu için etki küçük); maske sayımı `Σ L_d (L_d + 1)/2` ile tam eşit.
- **Bölüm 13:** 7 parça, 877 219 token, token başına 2,000 bayt. Geri okuma bire bir; ilk belge geri çözülünce metne eşit. Bir bayt bozulunca SHA-256 uyuşmaz ve okuma durur. Aynı tohum aynı özeti verir (`3c662aefe85cadcf`), başka tohum başka özeti; adım 5'ten devam eden okuyucu birincinin 5-10 özetini aynen üretir.
- **Bölüm 14:** aynı 819 200 token'lık bütçede ham taramadan (848 640 token: gezinme metni, gürültü, kopya) eğitilen model doğrulamada 3,7818 ± 0,0079; süzülmüş taramadan (449 536 token) eğitilen 3,5888 ± 0,0396 alır. Fark 0,1930 nat/token ve üç tohumun üçünde de aynı yönde. Süzülmüş havuz 1,82 epoch tekrar eder, ham havuz 0,97; yani tekrarın zararına rağmen süzülmüş veri kazanır.
- **Bölüm 15:** bütçe sabit (409 600 token), benzersiz veri azalır. 1 epoch: doğrulama 4,0914. 4 epoch: 4,4045 (+0,31). 16 epoch: 5,8313 (+1,74). 64 epoch: 7,5065 (+3,42). 64 epoch'ta havuz kaybı 0,0031: model 6400 token'ı ezberledi. Doğrulama kaybı ln 1025 = 6,93'ü bile aşar: ezberleyen model yeni veride düzgün dağılımdan daha kötüdür.
- **Bölüm 16:** 16 test penceresi eğitim akışına *r* kez karışır. *r* = 0'da bu pencerelerin kaybı 3,4041 (kontrol 3,6404; ilk 16 pencere biraz kolay). *r* = 1: 3,0736 (−0,33); *r* = 4: 2,6043 (−0,80); *r* = 16: 1,0291 (−2,38). Kontrol kaybı 3,54-3,64 aralığında kalır: etki yalnız sızan pencerelerdedir. Tek bir sızıntı kopyası havuzun %1'i kadardır ve ölçülen değeri 0,33 nat (perplexity'de yaklaşık ×0,72) iyileştirir.

![Noktalamayla biten satır oranı: iyi ve gürültü belgeleri](gorsel/k1-sek-04.png)

*Şekil 4. Noktalamayla biten satır oranı *ρ*ₙₒₖₜₐ histogramı. Mavi: 1070 iyi belge; turuncu: 280 gürültü belgesi. Gürültü iki uçta toplanır: sıfırda (anahtar yığını, sembol, kod) ve bire yakın (tekrar, kısa, lorem, salata). Kesikli çizgi FineWeb'in 0,12 eşiği. Eşik yalnız sıfır tarafını yakalar: tek bir ölçüt "kelime salatası"nı ayıramaz.*

![LSH aday olasılığı eğrileri ve ölçülen noktalar](gorsel/k1-sek-05.png)

*Şekil 5. LSH aday olasılığı. Çizgiler kuramdır (FineWeb 14×8, RefinedWeb 450×20, 9×13); siyah noktalar 3000 gerçek-metin çiftinden *J* aralıklarının ortalamasıdır. Ölçüm 14×8 eğrisini izler.*

![Epoch sayısı ve bulaşma deneyleri](gorsel/k1-sek-06.png)

*Şekil 6. Sol: aynı 409 600 token'lık bütçede benzersiz veri azalırken kayıp (3 tohum, hata çubuğu standart sapma). Doğrulama kaybı (mavi) yükselir, havuzun kendi kaybı (turuncu) sıfıra iner. Sağ: sızan test pencerelerinin kaybı kopya sayısı *r* ile düşer; sızmayan kontrol penceresi değişmez.*

### Sık yapılan hatalar

**Hata 1: Hazır eşiği başka veriye kopyalamak.** Belirti: süzgeç iyi belgeleri atar, veri küçülür, kayıp artar. Neden: FineWeb'in üç eşiği web düzyazısının dağılımından seçildi (§3.6). Bu derste aynı eşikler konuşma biçimli İngilizce sayfaların %23,2'sini attı (iyi sayfalarda toplam %17,20). Düzeltme: her yeni veri türünde iyi ve kötü belgelerin ölçüt histogramına bak; eşiği yeni veriye göre uyarla; kalibrasyona girmemiş iyi belgelerde yanlış ret oranını ölç (uyarlamadan sonra %0,80).

**Hata 2: Python'un hash() ya da tohumsuz karıştırma.** Belirti: MinHash imzaları ve veri sırası her çalıştırmada değişir; deney tekrarlanmaz, eğitim yarıda kesilince aynı sırada devam edilemez. Neden: `hash(str)` her süreçte rastgele tuzlanır (`PYTHONHASHSEED`); `np.random.permutation` tohumsuz çağrılırsa genel durumdan çeker. Düzeltme: `zlib.crc32` ya da `hashlib` kullan; batch'i (tohum, adım)'ın fonksiyonu yap (`default_rng([tohum, epoch])`).

**Hata 3: Doğrulama kümesini tekilleştirmemek.** Belirti: doğrulama kaybı eğitim kaybından beklenmedik biçimde iyi; test sonuçları gerçek kullanımda düşer. Neden: aynı ya da neredeyse aynı belge hem eğitimde hem doğrulamada kalır. Bölüm 16'da yalnız 16 pencere (havuzun %1'i) bir kez sızınca o pencerelerin kaybı 0,33 nat düştü; 16 kopyada 2,38 nat. Düzeltme: eğitim verisini doğrulama ve test kümelerine karşı tekilleştir; n-gram örtüşmesini (Bölüm 11) bir ön koşul olarak çalıştır.

**Hata 4: Tekilleştirme kapsamını sormadan genişletmek.** Belirti: veri çok küçülür ama model daha iyi olmaz. Neden: 96 anlık görüntüyü birlikte tekilleştirmek en eski anlık görüntünün %90'ını attı ve geriye kalan %10, atılan %90'dan daha kötüydü (FineWeb §3.4). Küçük kopya kümelerini atmak performansı bozabilir. Düzeltme: kapsamı (genel ya da kaynak başına) bir ablasyonla seç; ölçmeden "ne kadar çok tekilleştirirsem o kadar iyi" varsayma.

**Hata 5: Kısa hash ile tam eşleşme.** Belirti: iki farklı belge aynı hash'i alır ve biri sessizce silinir. Neden: *m* bitte beklenen çakışma çifti C(n, 2) 2⁻ᵐ'dir; *n* = 10¹⁰ ve 64 bit için 2,71. Düzeltme: 128 bit ya da üstü (MD5, SHA-1, SHA-256), ya da hash eşleşince metni karşılaştır.

**Hata 6: EOS'u sözlüğe eklememek ya da gömme tablosunu büyütmemek.** Belirti: `index out of range` ya da NaN. Neden: Ders 0002'nin sözlüğü 0-1023 numaralı token'lar ve ayrı `<|endoftext|> = 1024`'tür; 0008'in gömme tablosu 1024 satırdır. Düzeltme: `V = 1025`; belgeleri EOS ile birleştir. EOS olmadan model belge sınırını öğrenemez; belge maskesi kullanmıyorsan EOS şarttır.

**Hata 7: uint16 ile 65 536'dan büyük sözlük.** Belirti: bazı token'lar rastgele küçük sayılara dönüşür; model garip metin üretir; hata mesajı yoktur. Neden: NumPy tam sayıyı sessizce mod 65 536 alır. Düzeltme: `V > 65536` ise `uint32`; yazmadan önce `akis.max() < 2**16` doğrula.

**Hata 8: Bütün veri kümelerine aynı epoch'u varsaymak.** Belirti: küçük ama değerli küme (Vikipedi) ezberlenir, büyük küme eksik kullanılır. Neden: *e*ᵢ = *w*ᵢ*D*/*n*ᵢ; GPT-3'te Common Crawl 0,44, Vikipedi 3,4 epoch görür. Düzeltme: karışımı hesaplarken her kümenin *e*ᵢ'sini tabloya yaz ve en yüksek epoch'u bilinçli seç.

**Hata 9: Tek bir n ile bulaşma taraması.** Belirti: ya her şey kirli ya hiçbir şey. Neden: küçük *n* (5) ortak deyimlerle yanlış pozitif verir (kontrolün %10'u); büyük *n* (13) her 10. sözcüğü değişen sızıntıyı kaçırır (Bölüm 11). Düzeltme: GPT-3 gibi örnek uzunluğuna göre *n* seç (en az 8, en çok 13), çok belgede geçen n-gram'ları (GPT-3: 10'dan fazla belgede geçen 13-gram) yok say, sonuçları "kirli" ve "temiz" altkümelerde ayrı raporla.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** *A* = {1, 2, 3, 4}, *B* = {3, 4, 5, 6}. Düzgün rastgele bir permütasyonla bulunan min-hash'lerin eşit olma olasılığı nedir?

a) 1/2 (kesişim / |*A*|)

b) 1/4 (kesişim / (|*A*| + |*B*|))

c) 1/3

d) 2/3

**Soru 2.** 20 bant × 5 satır LSH düzeninde *J* = 0,6 olan bir çiftin aday olma olasılığı nedir?

a) 0,0778

b) 0,8019

c) 0,1981

d) 0,6000

**Soru 3.** *D* = 200 milyar token'lık eğitimde bir veri kümesinin örnek ağırlığı *w* = %15 ve kümede *n* = 25 milyar token var. Bu küme kaç epoch görür?

a) 8,0

b) 0,83

c) 0,019

d) 1,20

**Soru 4.** Bir sızıntı kopyasında her 6. sözcük değiştirilmiş (aralarda 5 değişmemiş sözcük). Hangi *n*-gram boylarıyla yapılan örtüşme taraması bu kopyayı yakalar?

a) Yalnız *n* = 13

b) *n* ≤ 5

c) *n* ≤ 6

d) Hiçbir *n*

**Soru 5.** 10⁹ belgeyi 64 bitlik bir hash ile tam eşleşmeye göre tekilleştiriyorsun. Beklenen çakışma çifti sayısı yaklaşık kaçtır?

a) 0,0542

b) 2,71

c) 0,0271

d) 5,4×10⁻¹¹

### Kendin yap

1. **LSH tasarımı.** *k* = 128 hash'in var. *J* ≥ 0,8 çiftlerinin en az %90'ını aday yapmak, *J* = 0,5 çiftlerinin en çok %10'unu aday yapmak istiyorsun. (*b*, *r*) ∈ {(32, 4), (16, 8), (8, 16)} düzenlerinden hangisi uygundur? Her düzen için `s^⋆`'ı ve iki olasılığı hesapla. **Cevap:**  `s^⋆ = ((r−1)/(br−1))^(1/r)` ve *f*(*s*) = 1 − (1 − *s*ʳ)ᵇ. (32, 4): `s^⋆ = (3/127)^(1/4) = 0,392`. *f*(0,8) = 1,0000; *f*(0,5) = 1 − (1 − 0,0625)³² = 0,873. Eşik çok düşük: *J* = 0,5 çiftlerinin %87'si aday olur. Elenir. (16, 8): `s^⋆ = (7/127)^(1/8) = 0,696`. *f*(0,8) = 1 − (1 − 0,1678)¹⁶ = 0,947; *f*(0,5) = 1 − (1 − 0,0039)¹⁶ = 0,061. İki koşul da sağlanır: 0,947 ≥ 0,9 ve 0,061 ≤ 0,1. (8, 16): `s^⋆ = (15/127)^(1/16) = 0,875`. *f*(0,8) = 1 − (1 − 0,0281)⁸ = 0,204. *J* = 0,8 çiftlerinin yalnız %20'si aday olur. Elenir. Cevap: (16, 8). Kural: `s^⋆` hedef eşiğin biraz altında olmalı.
2. **Kalibrasyon kümesinin büyüklüğü.** Bölüm 5'te eşikler iyi belgelerin %30'una (321 belge) bakılarak, en uç değerin %5 ötesine kondu ve ayrılmış belgelerde yanlış ret %0,80 çıktı. Kalibrasyon kümesi 107 belgeye düşse yanlış ret nasıl değişir? Önce hesapla, sonra %30 → %10 yap ve ölç. **Cevap:**  *n* bağımsız ve aynı dağılımlı değerin en büyüğü *m* olsun. Yeni bir değerin *m*'yi aşma olasılığı 1/(*n* + 1)'dir (*n* + 1 değerden her birinin en büyük olma olasılığı eşit). Üç ölçüt `ρ_(kopya)`, `ρ_(kısa)` ve *ρ*ₙₒₖₜₐ için en kötü durumda toplam yanlış ret 3/(*n* + 1)'dir. *n* = 321 için 3/322 = %0,93; ölçülen %0,80, bu üst sınırın altında (%5 pay ve ölçütlerin birlikte aşılmaması sınırı düşürür). *n* = 107 için 3/108 = %2,8 beklenir. Ölçüm (bu makinede, tohum 100-129 ile 30 rastgele bölme, kod bölümündeki eşik kuralıyla): %30 kalibrasyonda (321 belge) ortalama yanlış ret %0,79 (en küçük %0,13, en büyük %2,54); %10 kalibrasyonda (107 belge) ortalama %1,68 (en küçük %0,21, en büyük %4,98). İkisi de üst sınırın (%0,93 ve %2,8) altında. Tek bir bölmede %5'e yaklaşabilir; deneyi kodda denerken `assert yp < 0.03` satırını gevşet. Sonuç: yanlış ret kalibrasyon kümesi büyüdükçe 1/*n* ile azalır; tek bir bölmeye güvenme.
3. **Belge maskesinin kazancı.** *T* = 2048, bütün belgeler 256 token. Paketlenmiş bir dizide belge maskesi izinli (sorgu, anahtar) çiftlerinin kaçta kaçına izin verir? Belgeler 256 yerine 1024 token olsa oran ne olur? Bunun dikkat hesabı için anlamı nedir? **Cevap:**  *u* = *T*/*L* belge; izinli çift *u* *L*(*L* + 1)/2; oran (*uL*(*L* + 1)/2)/(*T*(*T* + 1)/2) = (*L* + 1)/(*T* + 1) (çünkü *uL* = *T*). *L* = 256: 257/2049 = 0,1254. *L* = 1024: 1025/2049 = 0,5002. Yani maskenin kapattığı çift oranı 1 − (*L* + 1)/(*T* + 1): kısa belgelerde %87, uzun belgelerde %50. Bu yalnız *sayılabilir* çift sayısıdır. Dikkat çekirdeği tam *T*×*T* kareyi hesaplarsa FLOP aynı kalır (maske sonucu değiştirir, hesabı değil). Kazanç için çekirdeğin belge sınırlarını bilmesi gerekir (Ders 0014'ün blok bazlı çekirdekleri). Bu dersin kodundaki 1,34 belge/pencere ortalaması (Bölüm 12) kazancı küçültür: oran 0,966.

**Medium yazısı fikri.** Başlık: "Bir tarama nasıl eğitim verisi olur? 1610 sayfadan 1159 belgeye". Üç şekil: (1) Şekil 1 gibi hat ve her adımda atılan belge sayısı; (2) Şekil 5 gibi LSH S eğrisi ve ölçülen noktalar; (3) Şekil 6 gibi aynı bütçede epoch sayısı arttıkça doğrulama kaybı. Sonuç cümlesi: eşiği ölç, kopyalama.

## Konu 2: Ölçekleme yasaları ve hesap bütçesi

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 0007).** *y* = *xW* işleminde *x* bir (*B*, *n*) matrisi ve *W* bir (*n*, *m*) matrisidir. İleri geçiş kaç FLOP tutar? Token başına, parametre başına kaç FLOP düşer?

**Soru 2 (Ders 0008).** 0008'deki GPT'nin gömmesiz matris parametresi *N* = 10 616 832 ve eğitim 450 adım × 64 dizi × 256 token idi. Bu eğitim yaklaşık kaç FLOP tuttu?

**Soru 3 (Ders 0009).** "Chinchilla kuralı" 20 token/parametre ise 0008'in modelini bu kurala göre eğitmek için kaç token gerekir? Eldeki 411 158 token'lık veri kaç kez tekrarlanır?

### Neden gerekli

Bir ön eğitim koşusu haftalarca sürer ve bir kez yapılır. Başlamadan önce üç karar verilmelidir: model kaç parametre olsun, kaç token görsün, ve bu kararlar toplam hesabın (FLOP) içinde kalsın. Yanlış karar telafi edilmez; koşuyu yeniden yapacak bütçe yoktur.

- **Aynı hesap, farklı sonuç.** Gopher 280 milyar parametre ve 300 milyar token ile eğitildi. Chinchilla aynı hesapla 70 milyar parametre ve 1,4 trilyon token gördü ve Gopher'ı, GPT-3'ü ve daha büyük modelleri geçti (Chinchilla, §4). Fark bütçenin nasıl bölündüğüdür.
- **Küçük koşulardan büyük koşunun kaybını tahmin etmek.** Büyük modeli eğitmeden önce küçük modellerin kayıplarına kuvvet yasası uydurulur ve büyük modelin kaybı tahmin edilir. Tahmin tutarsa karar güvenle verilir; tutmazsa pahalı koşu başlamadan öğrenilir.
- **Çıkarım da hesaptır.** Model bir kez eğitilir, milyarlarca kez çalıştırılır. Eğitim için optimum olan model, kullanım için çok büyük olabilir. Bu yüzden pratikte modeller "hesap-optimal" noktadan daha küçük ve daha uzun eğitilir (Matematik 6; kod bölüm 9).

Bu ders dört işi kâğıtta yapar ve her birini 0008'in GPT'si ile ölçer: (1) 6*ND*'yi türet; (2) kuvvet yasasını uydur ve bir sonraki boyutu tahmin et; (3) Chinchilla yüzeyinden *N*\* ve *D*\*'ı Lagrange ile çıkar; (4) çıkarım maliyetini kat. Gösterim: bu derste *C* hesap bütçesidir (FLOP), sınıf sayısı değil. *N* gömmesiz matris parametre sayısı, *D* token sayısı, *M* blok sayısı, *L* kayıptır. Chinchilla'nın *A* ve *B* katsayıları kaynaktaki adıyla yazılır; batch boyutu bu derste formüllerde yer almaz.

### Sezgi

**Log-log grafikte doğru.** Kayıp `L = (N_c/N)^α` ise her parametre ikiye katlanışında kayıp aynı oranda, `2^(−α)` katına iner. Kaplan'ın `α_N = 0,076` için bu 0,949'dur: parametreyi ikiye katla, kaybın %5,1'ini kazan. Oran sabit olduğundan iki ekseni de logaritmik çizince nokta dizisi bir doğru olur ve eğimi −*α*'dır. Doğru uzatılabilir; tahmin buradan gelir.

**Bütçe iki yere harcanır.** Hesap *C* = 6*ND* sabitse model büyüdükçe token azalır. Çok küçük model veriyi sığdıramaz ("model kısıtlı"). Çok büyük model, az token gördüğü için eğitilmemiş kalır ("veri kısıtlı"). Aralarında bir en iyi vardır. Şekil 2, Chinchilla'nın sabitleriyle çizilmiş üç IsoFLOP eğrisini gösterir: her biri bir vadidir ve vadinin tabanı *N* ekseninde hesapla birlikte kayar.

![Doğrusal katmanda ileri ve geri geçiş FLOP sayımı](gorsel/k2-sek-01.png)

*Şekil 1. Tek bir doğrusal katmanın FLOP muhasebesi. İleri geçiş bir matris çarpımıdır (2*Bnm*). Geri geçiş iki matris çarpımıdır: girdiye gradyan *dx* = *dy* *W*ᵀ ve ağırlığa gradyan *dW* = *x*ᵀ*dy*; ikisi de ileri geçişle aynı boyuttadır. Toplam 6*Bnm*, yani token başına ve parametre başına 6 FLOP.*

![IsoFLOP eğrileri: sabit hesapta kayıp, model boyutunun fonksiyonu](gorsel/k2-sek-02.png)

*Şekil 2. IsoFLOP eğrileri. Chinchilla'nın denklem (10) sabitleriyle (*E* = 1,69, *A* = 406,4, *B* = 410,7, *α* = 0,34, *β* = 0,28) *L̂*(*N*, *C*/6*N*) çizildi; her eğri için *D* = *C*/(6*N*). Noktalar kapalı çözümün *N*\*'ıdır: *C* = 10²⁰ için 6,45×10⁸, 10²¹ için 1,82×10⁹, 10²² için 5,16×10⁹ parametre. Hesap 10 kat artınca *N*\* yaklaşık 2,8 kat artar: `10^(0,4516) = 2,83`.*

**"Ortaya çıkan yetenek" bir ölçüt etkisi olabilir.** Kayıp ölçekle düzgün azalır. Ama "sonraki 8 token'ı birden doğru bil" gibi bir başarı ölçütü, tek token doğruluğunun 8. kuvvetidir: *p*⁸. *p* 0,5'ten 0,9'a düzgün çıkarken *p*⁸ 0,004'ten 0,43'e fırlar. Eğri ölçütün biçiminden keskin görünür. Kod bölüm 11'de bunu kendi modellerimizde ölçeriz; sonuç beklenenden farklı çıkar.

### Matematik: adım adım

Kaynak göstergeleri: Kaplan = 2001.08361 (§ bölüm, (denklem)); Chinchilla = 2203.15556 (§ bölüm, (denklem); Ek D.2'deki denklem (10)); µP = 2203.03466. Her başlıkta, ilgili kod bölümü yazılır. "Matematik N" bu bölümün N. başlığıdır; "kod bölüm N" çıktıdaki N. bölümdür.

#### 1. Eğitim hesabı *C* ≈ 6*ND* (kod bölüm 1)

**Adım 1. Parametre sayısı.** Kaplan *N*'yi gömme tablosu hariç sayar ve nedenini söyler: gömme hariç sayınca yasalar daha temiz çıkar (§2.1). Ders 0007'deki blok için: dikkat `W_QKV` ve `W_O` ile 3*d*² + *d*² = 4*d*²; SwiGLU FFN'de üç matris, `3 d h_ff`. Norm kazançları 2*d* ve gömme *Vd* dışarıda kalır:

![Formül: N = M\,(4d^2 + 3\,d\,h_{ff}), \qquad h_{ff} \approx \tfrac{8}{3}d \;\Rightarrow\; N \approx 12\,M\,d^2 .](gorsel/k2-form-01.png)

Kaplan'ın klasik FFN'i (`d_ff = 4d`) için de *N* ≈ 12*Md*² çıkar (Kaplan (2.1)). SwiGLU'nun (8/3)*d* seçimi parametre sayısını klasik FFN ile eşitler.

**Adım 2. İleri geçiş.** Bir token *x* ∈ ℝⁿ satırı *W* ∈ ℝⁿˣᵐ ile çarpılırken *m* çıktının her biri *n* çarpma ve *n* toplama ister: 2*nm* FLOP. Matris parametre sayısı *nm* olduğundan, bütün matris parametreleri üzerinden toplayınca token başına

![Formül: C_{\text{ileri}} \approx 2N](gorsel/k2-form-02.png)

olur. Kaplan (2.2) aynı sonucu yazar ve 2 çarpanının çarpma-biriktirme işleminden geldiğini belirtir. Kaplan dikkat skorlarının bağlama bağımlı terimini ayrıca yazar: `C_(ileri) ≈ 2N + 2 n_(layer)n_ctxd_(attn)`. Ders 0007'nin sayacı *QK*ᵀ ve *AV* çarpımlarını ayrı ve yoğun sayar: 4*MTd*. Kod bölüm 1 bu formülü ölçümle birebir eşler.

**Adım 3. Geri geçiş.** *y* = *xW* için kayıp *L* ve *g* = ∂*L*/∂*y* verilsin. Zincir kuralı iki gradyan verir:

![Formül: \frac{\partial L}{\partial W} = x^\top g \quad (n\times m), \qquad \frac{\partial L}{\partial x} = g\,W^\top \quad (B\times n) .](gorsel/k2-form-03.png)

Her biri, ileri geçişteki *xW* ile aynı boyutlu bir matris çarpımıdır: 2*Bnm* FLOP. İkisi birlikte ileri geçişin iki katıdır. Kaplan bunu "geri geçiş yaklaşık ileri geçişin iki katı hesap" diye yazar (§2.1). Yani

![Formül: C_{\text{geri}} \approx 2\,C_{\text{ileri}} = 4N .](gorsel/k2-form-04.png)

**Adım 4. Toplam.** Token başına 2*N* + 4*N* = 6*N*. *D* token için

![Formül: \boxed{C \approx 6\,N\,D} \qquad (\text{Kaplan } \S2.1:\ C \approx 6NBS,\ D = BS) .](gorsel/k2-form-05.png)

Burada *B* batch'teki token sayısı, *S* adım sayısıdır. Chinchilla aynı yaklaşımı kullanır: "FLOPs(*N*, *D*) ≈ 6*ND*" (§3.3). Gerçek sayımla uyumu, Chinchilla Tablo 3'ün 6*ND* ile karşılaştırması, kod bölüm 8'de.

**Adım 5. Yaklaşım ne zaman bozulur?** Dikkat terimi 4*MTd* ile matris terimi 2*N* ≈ 24*Md*²'nin oranı *T*/(6*d*)'dir. Bağlam *T* model genişliğinden çok küçükse oran önemsizdir; *T* = 256 ve *d* = 64 için oran 0,67'dir. Çıkış başı 2*dV* da küçük modelde büyüktür. Bu yüzden küçük modellerde 6*ND* gerçek hesabı hafife alır (kod bölüm 1 oranları ölçer). Kaplan'ın ölçütü `d_(model) > n_ctx/12` bu terimin ihmal edilebilir olduğu bölgeyi tanımlar.

#### 2. Kuvvet yasası ve log-log doğru (kod bölüm 4 ve 5)

Kaplan, kaybın üç sınırlayıcıya göre kuvvet yasası izlediğini bulur (§1.2, (1.1)-(1.3)):

![Formül: L(N) = \Big(\frac{N_c}{N}\Big)^{\alpha_N}, \;\; \alpha_N \approx 0{,}076,\; N_c \approx 8{,}8\times10^{13}; \qquad L(D) = \Big(\frac{D_c}{D}\Big)^{\alpha_D}, \;\; \alpha_D \approx 0{,}095,\; D_c \approx 5{,}4\times10^{13} .](gorsel/k2-form-06.png)

`N_c` ve `D_c` belirteç sözlüğüne bağlıdır; temel bir anlamı yoktur (Kaplan, §1.2). İkisi birlikte tek denklemle yazılır (1.5):

![Formül: L(N, D) = \Bigg[\Big(\frac{N_c}{N}\Big)^{\alpha_N/\alpha_D} + \frac{D_c}{D}\Bigg]^{\alpha_D} .](gorsel/k2-form-07.png)

**Sınır denetimi.** *D* → ∞: köşeli parantezde ikinci terim sıfırlanır ve `[(N_c/N)^(α_N/α_D)]^(α_D) = (N_c/N)^(α_N)` kalır. *N* → ∞: birinci terim sıfırlanır ve `(D_c/D)^(α_D)` kalır. Denklem iki sınır yasasını da içerir.

**Log-log doğru.** `L = (N_c/N)^α`'nın doğal logaritması:

![Formül: \ln L = \alpha \ln N_c - \alpha \ln N .](gorsel/k2-form-08.png)

*x* = ln *N*, *y* = ln *L* için bu *y* = *b*₀ + *b*₁*x* doğrusudur: *b*₁ = −*α*, `b_0 = α ln N_c`. Parametre *N*'den 2*N*'e çıkınca ln *L* değişimi −*α* ln 2, yani *L* `2^(−α)` katına iner. Kaplan metni bu sayıyı verir: `2^(−0,076) = 0,95`. On kat için `10^(−0,076) = 0,839`.

**Uydurma.** Noktalar (*x*ᵢ, *y*ᵢ) = (ln *N*ᵢ, ln *L*ᵢ) olsun. En küçük kareler: *b*₁ = (Σ(*x*ᵢ − *x̄*)(*y*ᵢ − *ȳ*))/(Σ(*x*ᵢ − *x̄*)²), *b*₀ = *ȳ* − *b*₁*x̄*; sonra *α* = −*b*₁, `N_c = exp(b_0/α)`. Kodda `numpy.polyfit(x, y, 1)`.

**Saf kuvvet yasasının sınırı.** *N* → ∞ iken *L* → 0 olur; ama metnin entropisi sıfır değildir. Sabit *D* ile eğitilen modellerde ise veri terimi bir taban koyar. Bu yüzden pratikte ofsetli biçim uydurulur: `L = c + (N_c/N)^α`. Üç parametre, az nokta: uydurma esnektir ama uzatma güvenilmez olabilir. Her uydurmada holdout (en büyük boyut) tutulur ve tahmin ölçümle karşılaştırılır.

#### 3. Kaplan'ın bulguları ve öğrenme oranı çizelgesinden gelen yanlılık (kod bölüm 10)

Kaplan'ın sonucu: hesap bütçesi arttıkça bütçenin çoğu model büyüklüğüne gitmeli. Optimal boyut `N_opt ∝ C_min^(0,73)`, veri `D_opt ∝ C_min^(0,27)` (Kaplan Tablo 6); *N* için *N*ₑ = 1,3×10⁹ ve *D* için *D*ₑ = 2×10¹⁰ token ölçek sabitleridir. Chinchilla Tablo 1'e göre güncel büyük modellerin çoğu yaklaşık 300 milyar token görür: GPT-3 175 milyar parametre ve 300 milyar token (1,7 token/parametre), Gopher 280 milyar ve 300 milyar, MT-NLG 530 milyar ve 270 milyar.

Chinchilla bu sonuçtan üç noktada ayrılır (§2, "Related Work"). Birincisi, Kaplan bütün modeller için sabit sayıda token ve sabit çizelge kullanır. Chinchilla'ya göre öğrenme oranı çizelgesinin uzunluğu eğitim token sayısına yaklaşık eşit olunca son kayıp en iyidir (Şekil A1). Daha uzun bir kosinüs çizelgesinin *ortasındaki* kayıp, o noktaya kadar eğitilmiş ama çizelgesi orada biten modelin kaybından daha kötüdür, çünkü öğrenme oranı henüz yüksektir; bu ara kayıpları kullanmak, az veriyle eğitmenin etkinliğini hafife alır ve "model veriden hızlı büyümeli" sonucuna katkıda bulunur. İkincisi, Chinchilla 16 milyara kadar model içerir ve hesap-kayıp sınırında hafif bir eğrilik gördüğünü söyler (Ek E); Kaplan'ın çoğu koşusu 100 milyon parametreden küçüktür. Üçüncüsü ölçüm yöntemidir (Matematik 4 ve 5).

Not: Kaplan'ın kendi Ek D.6'sı, sabit bir uzunlukta çizelge biçiminin "çoğunlukla önemsiz" olduğunu söyler (öğrenme oranı toplamı yeterince büyük, ısınma ve sona doğru sönüm varsa). İki iddia çelişmez: Kaplan sabit uzunlukta biçim farkına, Chinchilla farklı uzunlukların aynı çizelgeden kesilmesine bakar. Kod bölüm 10 Chinchilla'nın savını küçük ölçekte sınar; sonuç beklenenin tersi çıkar (çıktıyı oku ve Hata 6).

#### 4. Chinchilla yüzeyi ve Lagrange çözümü (kod bölüm 7 ve 8)

Chinchilla (§3.3, (2)) kaybı iki değişkenin parametrik fonksiyonu olarak modeller:

![Formül: \hat L(N, D) = E + \frac{A}{N^{\alpha}} + \frac{B}{D^{\beta}} .](gorsel/k2-form-09.png)

Üç terimin anlamı: *E*, ideal üretici sürecin kaybı (metnin entropisi); `A/N^α`, mükemmel eğitilmiş *N* parametreli Transformer'in ideal süreçten farkı; `B/D^β`, eğitimin sonlu sayıda adım ve sonlu örnekle yapılmasının bedeli. Chinchilla'nın nihai uydurması (Ek D.2, denklem (10)):

![Formül: \hat L(N, D) = 1{,}69 + \frac{406{,}4}{N^{0{,}34}} + \frac{410{,}7}{D^{0{,}28}} .](gorsel/k2-form-10.png)

**Problem.** Hesap sabitken kaybı en küçük yapan (*N*, *D*) çiftini bul (Chinchilla (1)):

![Formül: \min_{N,\,D}\ \hat L(N, D) \quad \text{kısıt: } 6ND = C .](gorsel/k2-form-11.png)

**Adım 1.** Kısıttan *D* = *C*/(6*N*). *E* sabit olduğundan tek değişkenli bir problem kalır:

![Formül: f(N) = E + A N^{-\alpha} + B\Big(\frac{6N}{C}\Big)^{\beta} .](gorsel/k2-form-12.png)

**Adım 2.** Türevi sıfıra eşitle:

![Formül: f'(N) = -\alpha A N^{-\alpha-1} + \beta B \Big(\frac{6}{C}\Big)^{\beta} N^{\beta-1} = 0 .](gorsel/k2-form-13.png)

*N* ile çarp ve 6*N*/*C* = 1/*D* yaz:

![Formül: \boxed{\alpha A N^{-\alpha} = \beta B D^{-\beta}}](gorsel/k2-form-14.png)

Yani en iyi noktada iki indirgenebilir terim, kendi üsleriyle çarpılmış olarak eşittir. (Aynı sonuç Lagrange çarpanıyla da çıkar: ℒ = *L̂* + *λ*(6*ND* − *C*); `∂_N` ve `∂_D` denklemleri `αAN^(−α) = λC = βBD^(−β)` verir.)

**Adım 3.** *D* = *C*/(6*N*)'yi kutulu eşitliğe koy: `αAN^(−α) = βB (6N/C)^β`. *N*'leri sola topla:

![Formül: N^{\alpha+\beta} = \frac{\alpha A}{\beta B}\Big(\frac{C}{6}\Big)^{\beta} \;\Rightarrow\; N^*(C) = G\Big(\frac{C}{6}\Big)^{a}, \quad G = \Big(\frac{\alpha A}{\beta B}\Big)^{\frac{1}{\alpha+\beta}},\quad a = \frac{\beta}{\alpha+\beta} .](gorsel/k2-form-15.png)

**Adım 4.** *D*\* = *C*/(6*N*\*):

![Formül: D^*(C) = G^{-1}\Big(\frac{C}{6}\Big)^{b}, \qquad b = \frac{\alpha}{\alpha+\beta} = 1 - a .](gorsel/k2-form-16.png)

Bu, Chinchilla'nın denklem (4)'üdür. *a* + *b* = 1: 6*N*\**D*\* = 6 *G* *G*⁻¹(*C*/6)ᵃ⁺ᵇ = *C*. Kısıt sağlanır.

**Adım 5. Bu bir minimum mu?** *x* = ln *N* alınırsa `f = E + Ae^(−αx) + B(6/C)^β e^βx`. İki pozitif üstel terimin toplamı kesin dışbükeydir (ikinci türev `α^2 Ae^(−αx) + β^2 B(6/C)^β e^βx > 0`). Tek bir kritik nokta vardır ve bu noktada *f* en küçüktür.

**Adım 6. En iyi kayıp.** En iyi noktada `BD^(−β) = (α/β) AN^(−α)`. Yerine koyunca

![Formül: \hat L^* = E + \Big(1 + \frac{\alpha}{\beta}\Big) A\,N^{*-\alpha} .](gorsel/k2-form-17.png)

*N*\* ∝ *C*ᵃ olduğundan indirgenebilir kayıp `L̂* − E ∝ C^(−αa) = C^(−αβ/(α+β))`. Hesaba göre kuvvet yasasıdır; üssü *αβ*/(*α* + *β*) = 0,0952/0,62 = 0,1535 (denklem (10) sabitleriyle).

**Adım 7. "20 kuralı."** Oran `D*/N* = G^(−2) (C/6)^(b−a) = G^(−2) (C/6)^((α−β)/(α+β))`. *α* = *β* ise *C*'ye bağlılık kaybolur ve oran sabittir. *α* ≠ *β* ise yavaşça kayar. Chinchilla Tablo 3'te (Yaklaşım 1) oran 20,0'dan 22,4'e kadar çıkar (kod bölüm 8 hesaplar). Yani "20 token/parametre" bir kural değil, Yaklaşım 1 ve 2'nin ölçtüğü sayıdır. Aynı yüzeyin denklem (10) sabitleriyle kapalı çözümü *C* = 10²¹ için 50 verir. Makale bunu açıkça söyler: üçüncü yaklaşım daha küçük model öngörür (§3.4) ve üç yaklaşımın üsleri farklıdır (Tablo 2: *a* = 0,50; 0,49; 0,46).

#### 5. IsoFLOP yöntemi (Yaklaşım 2) (kod bölüm 6)

Chinchilla §3.2: dokuz sabit hesap düzeyi (6×10¹⁸'den 3×10²¹'e) için model boyutu değiştirilir, token sayısı *D* = *C*/(6*N*) ile belirlenir ve her koşunun son kaybı ölçülür. Her hesap düzeyinde *L*(*N*) bir vadi çizer. Kayıp, *x* = ln *N*'de minimumun yakınında bir parabole benzer (Taylor: *L*(*x*) ≈ *L*\* + (1/2)*L*′′(*x* − *x*\*)²). Chinchilla her eğriye bir parabol uydurur. Parabol *L* = *p*₀ + *p*₁*x* + *p*₂*x*² ise

![Formül: x^* = -\frac{p_1}{2p_2}, \quad N^* = e^{x^*}, \quad D^* = \frac{C}{6N^*}, \quad L^* = p_0 - \frac{p_1^2}{4p_2} .](gorsel/k2-form-18.png)

Sonra {(*C*ⱼ, *N*ⱼ\*)} ve {(*C*ⱼ, *D*ⱼ\*)} noktalarına log-log doğru uydurulur; eğimler *a* ve *b*'dir. Chinchilla bulgusu *a* = 0,49 (10.-90. yüzdelik: 0,462-0,534) ve *b* = 0,51. Güven aralığı, verinin %80'inden 100 kez örnekleme (bootstrap) ile bulunur (Tablo 2 başlığı).

**Uyarı.** Parabol, minimumun iki yanında da noktalar gerektirir. Yalnız tek yanda nokta varsa *p*₂ küçük çıkar ve *N*\* sınırın çok dışına fırlar. Kod bölüm 6 "N\* aralıkta mı" denetimi yazar. Vadinin simetrik olması da gerekir; bizim ölçümümüzde değil (çıktıyı oku, Hata 5).

Yaklaşım 1 (§3.1): her boyutun eğitim eğrisinin alt zarfı alınır; bir hesap düzeyinde en düşük kayba ulaşan model *N*\*'dır. Çizelge uzunluğu kısaltılmış koşular birlikte kullanılır. Yaklaşım 3 ise tüm (*N*, *D*, *L*) noktalarına Matematik 4'teki yüzeyi uydurur; Chinchilla Huber kaybı (*δ* = 10⁻³) ve L-BFGS kullanır, biz kodda (*α*, *β*) ızgarası üzerinde ağırlıklı doğrusal en küçük kare kullanırız.

#### 6. Çıkarım maliyeti ve fazla eğitim (kod bölüm 9)

Modelin ömrü boyunca *Q* token ürettiğini varsayalım. Bir token ileri geçiş 2*N* FLOP ister (Adım 2). Toplam maliyet

![Formül: J(N, D) = 6ND + 2NQ .](gorsel/k2-form-19.png)

Hedef kayıp `L^⋆` sabitlenir ve *J* bu kısıt altında en küçültülür: `L̂(N, D) = L^⋆`. Kısıtın gradyanı, amaç gradyanıyla paraleldir:

![Formül: \frac{\partial J/\partial N}{\partial J/\partial D} = \frac{\partial \hat L/\partial N}{\partial \hat L/\partial D} \;\Rightarrow\; \frac{6D + 2Q}{6N} = \frac{\alpha A N^{-\alpha-1}}{\beta B D^{-\beta-1}} .](gorsel/k2-form-20.png)

İki tarafı *N* ile çarpıp düzenleyince

![Formül: \boxed{\frac{\alpha A N^{-\alpha}}{\beta B D^{-\beta}} = 1 + \frac{Q}{3D}} .](gorsel/k2-form-21.png)

*Q* = 0 için sağ taraf 1'dir ve Adım 2'nin eşitliği geri gelir. *Q* > 0 ise sağ taraf 1'den büyüktür: parametre terimi veri teriminden büyük kalmalıdır; yani model, hesap-optimalden daha küçük ve token sayısı daha büyüktür. *Q* büyüdükçe en iyi *N* küçülür ve *D*/*N* çok büyür (kod bölüm 9 sayısal tablo verir). Bu "fazla eğitim" (over-training) kararıdır: eğitimde fazladan hesap harcanır, çıkarımda tasarruf edilir.

**Sınırlar.** (i) 2*NQ* yalnız FLOP sayar; gerçek çıkarım bellek bant genişliğiyle sınırlıdır (Ders 0013). (ii) *D* çok büyüyünce veri biter (Ders 0009: FineWeb 15 trilyon token). (iii) Denklem (10) sabitleri, uydurma aralığının çok dışında kullanılırsa güvenilmez.

#### 7. Kayıp, alt görev başarısı ve "ortaya çıkan yetenek" (kod bölüm 11)

Kayıp ölçekle düzgün ve öngörülebilir azalır. Alt görev başarısı ise ölçüte bağlıdır. Basit bir model: sonraki token'ı doğru bilme olasılığı *p* olsun ve ardışık *k* token'ın doğru olması bağımsız sayılsın. *k* token'ı birden doğru bilme oranı

![Formül: P_k = p^{k} .](gorsel/k2-form-22.png)

*p* ölçekle düzgün artarken *P*ₖ küçük *p*'de neredeyse sıfır kalır ve *p* bire yaklaşırken hızla yükselir. *k* = 8: *p* = 0,5 ⇒ 0,0039; *p* = 0,7 ⇒ 0,0576; *p* = 0,9 ⇒ 0,4305. Eğri "bir eşikten sonra beliren yetenek" gibi görünür; oysa altta düzgün bir büyüme vardır. Wei ve ark. (2022) bu davranışı "ortaya çıkan yetenek" diye adlandırdı; Schaeffer ve ark. (2023) ise keskinliğin büyük ölçüde doğrusal olmayan ya da süreksiz ölçütlerden (tam eşleşme) geldiğini, sürekli ölçütlerde (örneğin doğru cevabın log olasılığı) eğrinin düzgün kaldığını savundu. İki makale bu derste indirilmedi; adla anılır. Biz iddiayı kendi modellerimizde ölçeriz: bağımsızlık varsayımı *p*ᵏ ile gerçek *k*-baytlık başarıyı kıyaslarız. Bağımsızlık gerçekte tutmaz (kod tekrarlıdır), bu yüzden *p*ᵏ bir tahmin, ölçüm ise gerçektir. Çıktıda ölçüm *p*ᵏ'dan yüksek ve daha düz çıkar: bu veride keskin eşik oluşmaz.

#### 8. Hiperparametre aktarımı ve µP (kod bölüm 3)

Kaplan ve Chinchilla her boyutta öğrenme oranını ayarlar; ayar olmadan karşılaştırma haksızdır (Chinchilla, "Estimating hyperparameters for large models"). Standart parametrizasyonda en iyi öğrenme oranı genişlikle değişir: model büyüdükçe küçülür. Yang ve ark. (2203.03466) "maximal update parametrization" (µP) ile birçok en iyi hiperparametrenin model boyutuyla sabit kaldığını bulur ve µTransfer'i önerir: hedef modeli µP ile parametrele, hiperparametreleri küçük modelde ayarla ve büyük modele sıfır atışla aktar (Özet). Bu ders µP'yi türetmez (Ders 0011'de ayrıntı); yalnız kod bölüm 3'te en iyi öğrenme oranının genişlikle kayıp kaymadığını ölçer ve ölçümden bir kural çıkarır. Kayarsa, bir boyutta ayarlanmış tek bir öğrenme oranıyla bütün boyutları eğitmek ölçekleme eğrisine yanlılık sokar.

#### 9. Ölçekleme deneyinde ölçülecekler ve hata çubukları (kod bölüm 2 ve 4)

- ***N*'nin tanımı.** Gömmesiz matris parametresi mi, toplam mı? Küçük modelde fark büyüktür (kod bölüm 2: *d* = 64 için toplam/*N* = 1,17). Kaplan gömmesiz sayar.
- ***D* ve *C*.** Görülen token sayısı ve *C* = 6*ND*; sayaçla ölçülen gerçek FLOP ile oranı yazılır.
- **Doğrulama kümesi sabit ve eğitimden ayrık.** Aynı belge iki yerde olursa eğri aşağı kayar (Ders 0009, bulaşma).
- **Çizelge uzunluğu *D*'ye eşit.** Aksi hâlde Matematik 3'teki yanlılık girer.
- **Boyuta göre öğrenme oranı.** Ya her boyutta ayarla ya da aynı değeri kullandığını açıkça yaz.
- **Birden çok tohum.** İki tohumun *σ̂* = |*x*₁ − *x*₂|/√2'si çok gürültülüdür; kaba bir fikir verir.
- **Tahmin için bir boyutu ayır.** En büyük boyutu uydurmaya koyma; tahmin et, sonra ölç. Chinchilla'nın ± aralığı bootstrap'tır; biz iki tohumla yetiniyoruz ve bunu açıkça belirtiriz.
- **Uzatma sınırı.** Uydurma aralığının ne kadar ötesine uzatıldığını yaz. Bu derste en büyük boyut en büyük uydurma boyutunun 2,2 katıdır; Chinchilla Tablo 3'teki büyük hesaplar bunun çok üstünde bir uzatmadır.

### Elle örnek

Her sayı kod çıktısında da vardır (kod bölüm 1, 8 ve 9). Hesap makinesi ve kâğıtla tekrar et.

#### Örnek 1. Tek doğrusal katmanda FLOP (kod bölüm 1)

*x*: `(B, n_g) = (32, 64)`; *W*: (64, 48) yani *nm* = 3072 parametre.

- İleri: 2*Bnm* = 2·32·64·48 = 196 608 FLOP.
- *dx* = *dy* *W*ᵀ: (32, 48)·(48, 64): 2·32·48·64 = 196 608 FLOP.
- *dW* = *x*ᵀ*dy*: (64, 32)·(32, 48): 2·64·32·48 = 196 608 FLOP.
- Geri: 196 608 + 196 608 = 393 216 = 2·196 608. Toplam 589 824 = 6·32·3072.

Kontrol: parametre başına ve örnek başına 6 FLOP. `FlopCounterMode` bu üç sayıyı aynen verir.

#### Örnek 2. Kuvvet yasasından tahmin (Kaplan sabitleriyle)

`L(N) = (N_c/N)^(α_N)`, `N_c = 8,8×10^13`, `α_N = 0,076`.

- *N* = 10⁸: `N_c/N = 8,8×10^5`; ln = 13,6877; ×0,076 = 1,04026; `L = e^(1,04026) = 2,830`.
- *N* = 10⁹: `N_c/N = 8,8×10^4`; ln = 11,3851; ×0,076 = 0,86526; *L* = 2,376.
- Oran: `2,376/2,830 = 0,8395 = 10^(−0,076)`. Parametreyi on katla, kaybın %16,1'ini kazan. İki katlamada `2^(−0,076) = 0,9487`.

Birim: Kaplan'ın kaybı BPE token başına nat'tır (WebText2, ~50 bin sözlük). Bizim kodda baytlıdır; sayılar karşılaştırılmaz, yalnız biçim karşılaştırılır.

#### Örnek 3. *C* = 10²¹ FLOP için *N*\* ve *D*\* (Chinchilla denklem (10) sabitleri, kod bölüm 8)

Sabitler: *E* = 1,69, *A* = 406,4, *B* = 410,7, *α* = 0,34, *β* = 0,28.

1. *α* + *β* = 0,62. *a* = *β*/(*α* + *β*) = 0,28/0,62 = 0,451613. *b* = 0,34/0,62 = 0,548387.
2. *αA* = 0,34·406,4 = 138,1760. *βB* = 0,28·410,7 = 114,9960. Oran = 1,201572.
3. `G = 1,201572^(1/0,62)`. ln 1,201572 = 0,183631; /0,62 = 0,296179; `G = e^(0,296179) = 1,344711`.
4. *C*/6 = 10²¹/6 = 1,666667×10²⁰. ln = 46,562527. *a*·ln = 0,451613·46,562527 = 21,028238. `(C/6)^a = e^(21,028238) = 1,356588×10^9`.
5. *N*\* = *G* (*C*/6)ᵃ = 1,344711·1,356588×10⁹ = 1,824×10⁹ parametre (1,824 milyar).
6. *D*\* = *C*/(6*N*\*) = 10²¹/(6·1,824218×10⁹) = 9,136×10¹⁰ token (91,4 milyar). Kontrol: (*C*/6)ᵇ/*G* aynı sayıyı verir.
7. *D*\*/*N*\* = 50,08. Kısıt: 6*N*\**D*\* = 1,0000×10²¹.
8. Kayıp terimleri: `A/N^(*α) = 0,288528`; `B/D^(*β) = 0,350355`; *L̂*\* = 1,69 + 0,288528 + 0,350355 = 2,3289.
9. Doğrulama: `αAN^(*−α) = 0,34·0,288528 = 0,098099` ve `βBD^(*−β) = 0,28·0,350355 = 0,098099`. Eşit. Ayrıca Adım 6: *E* + (1 + *α*/*β*)·0,288528 = 1,69 + 2,2143·0,288528 = 2,3289.

**"20 kuralı" ile karşılaştırma.** *D* = 20*N* ve 6*ND* = *C* ise *N* = √(*C*/120) = 2,887×10⁹, *D* = 5,774×10¹⁰. Denklem (10) yüzeyinde bu çiftin kaybı 2,3352'dir; kapalı çözümden 0,0064 nat fazla. İki seçenek arasındaki fark küçüktür: vadi tabanı düzdür (Şekil 2). Yani çözümün yeri, kaybın kendisinden çok daha belirsiz kalır.

**Gopher ve Chinchilla (aynı yüzey).** Gopher (280 milyar, 300 milyar token): 0,0521 + 0,2511 + 1,69 = 1,9933. Chinchilla (70 milyar, 1,4 trilyon): 0,0835 + 0,1632 + 1,69 = 1,9366. Fark 0,0567 nat. 6*ND*: Gopher 5,04×10²³, Chinchilla 5,88×10²³ (makale her ikisi için 5,76×10²³ der; fark sayım ayrıntısındandır, Ek F). Yüzeyin kendi kapalı çözümü *C* = 5,76×10²³ için *N*\* = 32,2 milyar ve *D*\* = 2,98 trilyon verir; Chinchilla'nın seçtiği 70 milyar bunun iki katından fazladır. Bu da yukarıdaki farkı doğrular: üç yaklaşım aynı sayıyı vermez.

#### Örnek 4. Çıkarım maliyeti ve fazla eğitim (kod bölüm 9)

Aynı sabitler. Hedef kayıp `L^⋆ = 1,94`. `D(N) = (B/(L^⋆ − E − A N^(−α)))^(1/β)` ile her *N* için gereken *D* bulunur; *J* = 6*ND* + 2*NQ* en küçüklenir.

- *Q* = 0: *N* = 2,881×10¹⁰, *D* = 2,607×10¹², *D*/*N* = 90,5, *J* = 4,506×10²³.
- *Q* = 10¹³ token: *N* = 1,504×10¹⁰, *D* = 5,882×10¹², *D*/*N* = 391. Eğitim 5,31×10²³, çıkarım 3,01×10²³, toplam 8,31×10²³. Q=0 optimumunu seçseydin toplam 6·2,881×10¹⁰·2,607×10¹² + 2·2,881×10¹⁰·10¹³ = 4,506×10²³ + 5,76×10²³ = 1,027×10²⁴ olurdu; oran 8,31/10,27 = 0,81.
- *Q* = 10¹⁵: *N* = 5,44×10⁹, *D* = 8,9×10¹³ (D/N = 16 391), toplam 1,38×10²⁵; Q=0 çifti 5,81×10²⁵ tutardı: oran 0,24. Eğitim hesabı 6,5 kat arttı, ama çıkarımdan gelen tasarruf bunu aştı.

İki uyarı. *D* = 8,9×10¹³ token mevcut web verisinin (Ders 0009: 15 trilyon) çok üstündedir; bu satır bir kısıtın varlığını gösterir, bir öneri değildir. Ayrıca bu kısımdaki *L̂* yüzeyi uydurma aralığının çok dışındadır.

### Kod: sıfırdan

Dosya: `asama-7/kod/0010_olcekleme.py`. Tohum sabit; tek çalıştırma 376 saniye, tepe GPU belleği 2,33 GiB. Betik Ders 0008'in `GPT` sınıfını, `optimizer_kur` ve `lr_cizelge` işlevlerini içe aktarır (Ders 0007'nin blokları dolaylı olarak gelir). Model yeniden yazılmadı: bütün boyutlar aynı `GPT(V, d, h, M)` çağrısıdır. S5 (*d* = 384, *M* = 6) 0008'in modelidir; yalnız sözlük farklıdır: token bir bayttır (*V* = 256), tokenizer yoktur.

Müfredat "birkaç saatlik bütçe" der; bu makinede tek çalıştırma 10 dakikayı aşmamalı. Bu yüzden boyutlar 98 bin ile 10,6 milyon matris parametresi arasındadır (IsoFLOP koşularında 25 bin ve 55 bin de var) ve en büyük koşu 4,17×10¹⁴ FLOP'tur. Çıkan yasalar bu aralıkta geçerlidir; gerçek ölçekler için doğrulanmadı.

Veri: kurulu Python paketlerinin `.py` dosyaları (`site-packages`, 18 189 dosya). Dosya yolunun `crc32`'si 20'ye bölünüyorsa dosya doğrulamaya gider (%5); kalanı eğitimdir. Eğitim kümesi ilk 60 milyon bayt, doğrulama 524 289 bayttır. Neden TinyShakespeare değil: ölçekleme deneyi tek epoch ister. 411 bin token'lık bir veri, 20 milyon token'lık bir koşuda 50 kez tekrarlanırdı (Ders 0009: ezberleme). Bu veride en uzun koşu (3100 adım × 64 = 198 400 pencere) 234 374 pencerenin içinde kalır; `egit` bunu `assert` ile denetler. Doğrulama, eğitimde hiç görünmeyen dosyalardandır.

Çalıştırma:

```
python araclar\gpu_calistir.py asama-7\.venv-gpu\Scripts\python.exe -X utf8 asama-7\kod\0010_olcekleme.py > asama-7\kod\cikti\0010_cikti.txt
```

Satır satır önemli noktalar:

- `veri_kur`: dosyaları `crc32` ile sıralar (belirli ama karışık bir sıra); doğrulama dosyaları eğitime hiç girmez.
- `egit`: tek koşu. Pencereler yerine koymadan çekilir (`permutation` dilimi). Çizelge uzunluğu `cizelge` verilmezse adım sayısına eşittir: kosinüs *η* → *η*/10 (Chinchilla Ek A). Isınma toplam adımın %5'i. Öğrenme oranı verilmezse genişliğe göre `lr_kural`.
- `degerlendir`: doğrulama kümesinin tamamı (2048 pencere × 256 bayt). Kayıp, ilk tahmin doğruluğu ve *k* ardışık baytı birden doğru bilme oranı (`unfold` ile pencere, `all` ile "hepsi doğru mu").
- `bolum_flop`: `FlopCounterMode` ile ileri ve ileri+geri sayımı. Formülle (2*N* + 4*MTd* + 2*dV*) tam eşitlik denetlenir (`esit`).
- `bolum_lr`: üç genişlikte öğrenme oranı ızgarası; ızgaradaki en iyinin iki komşusuna ln *η*'da parabol; üç en iyi nokta ln *η* = *a* + *b* ln *d* doğrusuna uydurulur ve bütün koşularda bu kural kullanılır.
- `guc_yasasi`, `guc_yasasi_ofsetli`: Matematik 2'deki log-log doğru ve *c* üzerinde tarama.
- `chinchilla_yuzey`: (*α*, *β*) ızgarası (0,05-1,5; sonra 0,001 adımlı ince tarama); her çift için (*E*, *A*, *B*) 1/*L* ağırlıklı doğrusal en küçük kareler ve *E*, *A*, *B* ≥ 0 kısıtı. Chinchilla Huber kaybı ve L-BFGS kullanır; bu bir sadeleştirmedir ve sonuçlara kısıt koyar.
- `kapali_cozum`: Matematik 4'teki *G*, *a*, *b* ve *N*\*, *D*\*. `bolum_yuzey` aynı optimumu 200 001 noktalı bir *N* ızgarasında sayısal olarak da bulup karşılaştırır.
- `bolum_cizelge`: aynı başlangıç ve aynı veri sırasıyla 400 ve 1200 adımlık çizelge; ikincide 400. adımdaki kayıp alınır.

```
"""Ders 0010 — Ölçekleme yasaları ve hesap bütçesi.

Çalıştırma (depo kökünden, GPU kapısıyla):
    python araclar\\gpu_calistir.py asama-7\\.venv-gpu\\Scripts\\python.exe -X utf8 asama-7\\kod\\0010_olcekleme.py > asama-7\\kod\\cikti\\0010_cikti.txt
Hızlı deneme (adımlar 1/10): ... 0010_olcekleme.py --hizli
Model: Ders 0008'deki GPT (0008_gpt.GPT). Veri: bayt düzeyinde Python kaynak kodu (sözlük 256).
Çıktı: kod/cikti/0010_cikti.txt, 0010_boyut_yasasi.png, 0010_isoflop.png, 0010_lr_ve_olcut.png.
"""
import math
import platform
import sys
import time
import zlib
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
sys.path.insert(0, str(KOD))
g = import_module("0008_gpt")                       # Ders 0008: GPT, optimizer_kur, lr_cizelge
baslik, esit, swiglu_gizli, AYGIT = g.baslik, g.esit, g.swiglu_gizli, g.AYGIT
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
HIZLI = "--hizli" in sys.argv

V, T, B = 256, 256, 64                              # sözlük (bayt), bağlam, batch
TOK_ADIM = B * T                                    # adım başına 16 384 token
# (d, h, M): başlık boyutu 32; h_ff = ceil(8d/3) (Ders 0007)
BOYUTLAR = [(64, 2, 2), (96, 3, 3), (128, 4, 4), (192, 6, 5), (256, 8, 6), (384, 12, 6)]   # S0..S5
KUCUK = [(32, 1, 2), (48, 2, 2)]                    # T0, T1: yalnız IsoFLOP koşularında (küçük C için vadinin sol yanı)
ISO_BOYUT = KUCUK + BOYUTLAR[:5]                    # T0, T1, S0..S4
ISO_AD = ["T0", "T1"] + [f"S{i}" for i in range(5)]
WD, KLIP = 0.1, 1.0
LRK = {}                                            # öğrenme oranı kuralı (bölüm 3): ln lr = a + b ln d
LR_IZGARA = [5e-4, 1e-3, 2e-3, 4e-3, 8e-3]
ADIM0 = 400                                         # sabit token bütçesi: 400 adım = 6 553 600 token
ISO_C = [3e12, 1e13, 3e13]                          # IsoFLOP düzeyleri (FLOP)
NVAL = 2048                                         # doğrulama: 2048 pencere x 256 bayt
EGITIM_BAYT = 60_000_000


def senk():
    if AYGIT == "cuda":
        torch.cuda.synchronize()


def olc(adim):
    return max(4, adim // 10) if HIZLI else adim


def n_matris(d, M):
    """Gömmesiz matris parametresi N = M (4 d^2 + 3 d h_ff) (Ders 0007)."""
    return M * (4 * d * d + 3 * d * swiglu_gizli(d))


# ================================================================ veri
def veri_kur():
    """Python kaynak kodu (kurulu paketler) -> bayt dizisi. Dosya yoluna göre crc32: %5 doğrulama, kalanı eğitim."""
    kok = Path(torch.__file__).resolve().parent.parent
    anahtar = lambda p: zlib.crc32(p.relative_to(kok).as_posix().encode())   # noqa: E731
    dosyalar = sorted(kok.rglob("*.py"))
    egit_d = sorted((p for p in dosyalar if anahtar(p) % 20 != 0), key=anahtar)
    dogr_d = sorted((p for p in dosyalar if anahtar(p) % 20 == 0), key=anahtar)

    def topla(liste, limit):
        parca, n, k = [], 0, 0
        for p in liste:
            b = p.read_bytes() + b"\n"
            parca.append(b)
            n, k = n + len(b), k + 1
            if n >= limit:
                break
        return np.frombuffer(b"".join(parca), dtype=np.uint8)[:limit].copy(), k

    egitim, ke = topla(egit_d, EGITIM_BAYT)
    dogr, kd = topla(dogr_d, NVAL * T + 1)
    return kok, len(dosyalar), egitim, ke, dogr, kd


# ================================================================ eğitim ve ölçüm
@torch.no_grad()
def degerlendir(model, val):
    """Doğrulama kümesinin tamamı: kayıp (nat/bayt), ilk tahmin doğruluğu, k ardışık baytı birden doğru bilme oranı."""
    model.eval()
    kayip, dogru, n = 0.0, 0, 0
    pen = {4: 0, 8: 0}
    npen = {4: 0, 8: 0}
    ar = torch.arange(T + 1, device=AYGIT)
    for b0 in range(0, NVAL, 128):
        i = torch.arange(b0, min(b0 + 128, NVAL), device=AYGIT)
        w = val[(i * T)[:, None] + ar].long()
        x, y = w[:, :-1], w[:, 1:]
        with torch.autocast(AYGIT, dtype=torch.bfloat16):
            logit = model(x)
        logit = logit.float()
        kayip += F.cross_entropy(logit.reshape(-1, V), y.reshape(-1), reduction="sum").item()
        ok = logit.argmax(-1) == y
        dogru += ok.sum().item()
        n += y.numel()
        for k in (4, 8):
            u = ok.unfold(1, k, 1).all(-1)
            pen[k] += u.sum().item()
            npen[k] += u.numel()
    model.train()
    return dict(kayip=kayip / n, dogruluk=dogru / n, p4=pen[4] / npen[4], p8=pen[8] / npen[8])


def lr_kural(d):
    """Bölüm 3'te ölçülen en iyi öğrenme oranlarına uydurulan kural: lr = exp(a) d^b, [5e-4, 8e-3] aralığında."""
    return float(min(8e-3, max(5e-4, math.exp(LRK["a"] + LRK["b"] * math.log(d)))))


def egit(cfg, adim, tohum, egitim, val, npen_egitim, lr=None, cizelge=None, ara=()):
    """Tek koşu. Kosinüs çizelgesi `cizelge` adımda lr -> lr/10 (varsayılan: adim). ara: ara doğrulama adımları.
    lr verilmezse genişliğe göre kural (lr_kural)."""
    d, h, M = cfg
    lr = lr if lr is not None else lr_kural(d)
    torch.manual_seed(tohum)
    model = g.GPT(V, d, h, M).to(AYGIT)
    opt, _ = g.optimizer_kur(model, lr, WD)
    toplam = cizelge or adim
    warm = max(3, round(0.05 * toplam))
    sira = torch.from_numpy(np.random.default_rng(tohum).permutation(npen_egitim)[:adim * B]).to(AYGIT)
    assert len(sira) == adim * B, "eğitim verisi yetmiyor: pencere sayısı < adım x batch"
    ar = torch.arange(T + 1, device=AYGIT)
    son, ara_kayip = [], {}
    senk()
    t0 = time.perf_counter()
    for s in range(adim):
        for grp in opt.param_groups:
            grp["lr"] = g.lr_cizelge(s, lr, lr / 10, warm, toplam)
        w = egitim[(sira[s * B:(s + 1) * B] * T)[:, None] + ar].long()     # pencereler yerine koymadan
        with torch.autocast(AYGIT, dtype=torch.bfloat16):
            _, kayip = model(w[:, :-1], w[:, 1:])
        kayip.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), KLIP)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if s >= adim - 10:
            son.append(kayip.detach())
        if (s + 1) in ara:
            ara_kayip[s + 1] = degerlendir(model, val)["kayip"]
    senk()
    sure = time.perf_counter() - t0
    r = degerlendir(model, val)
    r.update(egitim_kayip=torch.stack(son).mean().item(), sure=sure, adim=adim, ara=ara_kayip,
             N=n_matris(d, M), D=adim * TOK_ADIM, cfg=cfg, lr=lr)
    return r


# ================================================================ uydurmalar (NumPy)
def guc_yasasi(N, L):
    """L = (Nc/N)^alfa: ln L = alfa ln Nc - alfa ln N, log-log doğrusal en küçük kareler."""
    egim, kesen = np.polyfit(np.log(N), np.log(L), 1)
    alfa = -egim
    return alfa, math.exp(kesen / alfa)


def guc_yasasi_ofsetli(N, L):
    """L = c + (Nc/N)^alfa: c üzerinde tarama; her c için ln(L-c) doğrusal; L uzayında en küçük SSE."""
    en_iyi = None
    for c in np.linspace(0.0, L.min() * 0.9999, 4000):
        egim, kesen = np.polyfit(np.log(N), np.log(L - c), 1)
        tahmin = c + np.exp(kesen + egim * np.log(N))
        sse = float(np.sum((tahmin - L) ** 2))
        if en_iyi is None or sse < en_iyi[0]:
            en_iyi = (sse, c, -egim, math.exp(kesen / -egim) if egim < 0 else float("inf"))
    return en_iyi[1], en_iyi[2], en_iyi[3]


def chinchilla_yuzey(N, D, L):
    """L = E + A N^-alfa + B D^-beta. (alfa, beta) ızgarası; her çift için (E, A, B) ağırlıklı doğrusal en küçük kare
    (ağırlık 1/L: göreli hata). E, A, B >= 0."""
    w = 1.0 / L

    def dene(alfa, beta):
        X = np.stack([np.ones_like(N), N ** -alfa, D ** -beta], 1)
        olcek = X.max(0)
        c, *_ = np.linalg.lstsq(X / olcek * w[:, None], L * w, rcond=None)
        c = c / olcek
        if (c < 0).any():
            return None
        return float(np.sum(((X @ c - L) * w) ** 2)), c

    en = None
    for alfa in np.arange(0.05, 1.5, 0.01):
        for beta in np.arange(0.05, 1.5, 0.01):
            r = dene(alfa, beta)
            if r and (en is None or r[0] < en[0]):
                en = (r[0], alfa, beta, r[1])
    _, a0, b0, _ = en
    for alfa in np.arange(a0 - 0.01, a0 + 0.0101, 0.001):
        for beta in np.arange(b0 - 0.01, b0 + 0.0101, 0.001):
            r = dene(alfa, beta)
            if r and r[0] < en[0]:
                en = (r[0], alfa, beta, r[1])
    sse, alfa, beta, c = en
    return dict(E=c[0], A=c[1], B=c[2], alfa=alfa, beta=beta, sse=sse)


def yuzey_L(p, N, D):
    return p["E"] + p["A"] * N ** -p["alfa"] + p["B"] * D ** -p["beta"]


def kapali_cozum(p, C):
    """Lagrange: N* = G (C/6)^a, D* = G^-1 (C/6)^b; G = (alfa A / (beta B))^(1/(alfa+beta)), a = beta/(alfa+beta)."""
    al, be = p["alfa"], p["beta"]
    G = (al * p["A"] / (be * p["B"])) ** (1 / (al + be))
    a, b = be / (al + be), al / (al + be)
    return G * (C / 6) ** a, (C / 6) ** b / G, G, a, b


# ================================================================ bölümler
def bolum_flop():
    baslik("1. FLOP sayımı: ileri 2N, geri 4N, toplam 6N")
    # 1a: tek doğrusal katman, elle
    n_g, n_c, bb = 64, 48, 32
    lin = nn.Linear(n_g, n_c, bias=False).to(AYGIT)
    x = torch.randn(bb, n_g, device=AYGIT, requires_grad=True)
    with FlopCounterMode(display=False) as fi:
        y = lin(x)
    with FlopCounterMode(display=False) as ft:
        y = lin(x)
        y.sum().backward()
    ileri, toplam = fi.get_total_flops(), ft.get_total_flops()
    print(f"nn.Linear({n_g}, {n_c}), batch {bb}: ileri formül 2*B*n_g*n_c = {2 * bb * n_g * n_c:,}")
    esit("  ileri FLOP: ölçüm = 2*B*n_g*n_c", ileri, 2 * bb * n_g * n_c)
    esit("  geri FLOP: ölçüm = 2 x ileri (dW ve dX)", toplam - ileri, 2 * ileri)
    print(f"  parametre n_g*n_c = {n_g * n_c:,}; ileri/(B*parametre) = {ileri / (bb * n_g * n_c):.1f}; "
          f"toplam/(B*parametre) = {toplam / (bb * n_g * n_c):.1f}")
    # 1b: bütün boyutlar
    print("her boyut için: ölçüm B=2, T=256 (512 token), float32, FlopCounterMode")
    print(f"{'d':>4} {'M':>2} {'N (matris)':>11} {'ileri/token':>12} {'= 2N+4MTd+2dV':>14} {'geri/ileri':>10} "
          f"{'dikkat geri/ileri':>17} {'toplam/(6N)':>11}")
    for d, h, M in BOYUTLAR:
        model = g.GPT(V, d, h, M).to(AYGIT)
        N = n_matris(d, M)
        tok = 2 * T
        idx = torch.randint(0, V, (2, T), device=AYGIT)
        with FlopCounterMode(display=False) as fi, torch.no_grad():
            model(idx)
        with FlopCounterMode(display=False) as ft:
            _, kayip = model(idx, idx)
            kayip.backward()
        ileri, toplam = fi.get_total_flops(), ft.get_total_flops()
        beklenen = tok * (2 * N + 4 * M * T * d + 2 * d * V)
        esit(f"  d={d}: ileri ölçüm = token*(2N + 4MTd + 2dV)", ileri, beklenen)
        dik = tok * 4 * M * T * d                                  # dikkat QK^T ve AV (ileri)
        # toplam = 3*(2N + 2dV)*tok + dik*(1 + r)  ->  dikkatin geri/ileri oranı r
        r = (toplam - 3 * tok * (2 * N + 2 * d * V)) / dik - 1
        print(f"{d:>4} {M:>2} {N:>11,} {ileri / tok:>12,.0f} {beklenen / tok:>14,.0f} {(toplam - ileri) / ileri:>10.3f} "
              f"{r:>17.3f} {toplam / (6 * N * tok):>11.3f}")
        del model
    print("toplam/(6N) 1'den büyük: 6N yalnız matris parametresini sayar; çıkış başı (2dV) ve dikkat (4MTd) eklenir.")
    print(f"dikkat/matris oranı = 4MTd/(2N) -> d=64,M=2: {4 * 2 * T * 64 / (2 * n_matris(64, 2)):.3f}; "
          f"d=384,M=6: {4 * 6 * T * 384 / (2 * n_matris(384, 6)):.3f}")


def bolum_veri():
    baslik("2. Veri ve model boyutları")
    kok, n_dosya, egitim, ke, dogr, kd = veri_kur()
    print(f"kaynak: {kok.name}/**/*.py, toplam {n_dosya} dosya; crc32(yol) % 20 == 0 -> doğrulama")
    print(f"eğitim: {len(egitim):,} bayt ({ke} dosya); doğrulama: {len(dogr):,} bayt ({kd} dosya)")
    npen = (len(egitim) - 1) // T
    print(f"eğitim pencereleri (T={T}): {npen:,}; en uzun koşu 3200 adım x {B} = {3200 * B:,} pencere gerektirir (yerine koymadan çekilir): {'yeterli' if 3200 * B <= npen else 'YETERSİZ'}")
    sayim = np.bincount(egitim, minlength=V).astype(np.float64) + 1
    olasilik = sayim / sayim.sum()
    dv = np.bincount(dogr[1:], minlength=V)
    tek_kayip = float(-(dv * np.log(olasilik)).sum() / dv.sum())
    print(f"tekdüze tahmin ln 256 = {math.log(V):.4f} nat/bayt; tek-bayt (unigram) tahmin: doğrulama {tek_kayip:.4f}")
    print("model: Ders 0008 GPT (RMSNorm, RoPE, SwiGLU, bağlı gömme), başlık boyutu 24-32; token = bayt; S5 = 0008'in boyutu")
    print(f"{'boyut':>5} {'d':>4} {'h':>3} {'M':>2} {'h_ff':>5} {'N (matris)':>11} {'gömme V*d':>10} {'toplam':>10} {'toplam/N':>8}")
    for ad, (d, h, M) in zip(["T0", "T1"] + [f"S{i}" for i in range(6)], KUCUK + BOYUTLAR):
        m = g.GPT(V, d, h, M)
        N = n_matris(d, M)
        top = g.numel(m)
        print(f"  {ad}  {d:>4} {h:>3} {M:>2} {swiglu_gizli(d):>5} {N:>11,} {V * d:>10,} {top:>10,} {top / N:>8.3f}")
    print(f"adım başına token = {B} x {T} = {TOK_ADIM:,}; N, gömmesiz matris parametresidir (Kaplan'ın N tanımı)")
    return (torch.from_numpy(egitim).to(AYGIT), torch.from_numpy(dogr).to(AYGIT), npen)


def lr_en_iyi(lrler, kayiplar):
    """Izgaradaki en iyi noktanın iki yanındaki komşularla ln(lr) üzerinde parabol; içerideyse parabolün tabanı."""
    k = int(np.argmin([x if x == x else 1e9 for x in kayiplar]))
    if 0 < k < len(lrler) - 1:
        p2, p1, _ = np.polyfit(np.log(lrler[k - 1:k + 2]), kayiplar[k - 1:k + 2], 2)
        if p2 > 0:
            return math.exp(-p1 / (2 * p2)), lrler[k]
    return lrler[k], lrler[k]


def bolum_lr(egitim, val, npen):
    baslik("3. Öğrenme oranı ve boyut: en iyi lr genişlikle kayar (µP fikrinin motivasyonu)")
    adim = olc(100)
    sizes = [0, 2, 4]
    print(f"S0, S2, S4; {adim} adım ({adim * TOK_ADIM:,} token), tohum 0; lr ızgarası {LR_IZGARA} (diğer her şey aynı)")
    res = {}
    for i in sizes:
        for lr in LR_IZGARA:
            res[(i, lr)] = egit(BOYUTLAR[i], adim, 0, egitim, val, npen, lr=lr)["kayip"]
        print(f"  S{i} (d = {BOYUTLAR[i][0]:>3}): " + " | ".join(f"lr {lr:.0e}: {res[(i, lr)]:.4f}" for lr in LR_IZGARA))
    d_ler, en = [], []
    for i in sizes:
        opt, izgara = lr_en_iyi(LR_IZGARA, [res[(i, lr)] for lr in LR_IZGARA])
        d_ler.append(BOYUTLAR[i][0])
        en.append(opt)
        print(f"  S{i}: ızgaradaki en iyi {izgara:.0e}; parabolle en iyi lr = {opt:.2e}")
    b, a = np.polyfit(np.log(d_ler), np.log(en), 1)
    LRK.update(a=float(a), b=float(b))
    print(f"kural: ln lr = a + b ln d; a = {a:.4f}, b = {b:.4f} (lr ~ d^{b:.2f}); [5e-4, 8e-3] aralığına kırpılır")
    print("kuralın verdiği lr: " + ", ".join(f"d={d}: {lr_kural(d):.2e}" for d in [32, 48, 64, 96, 128, 192, 256, 384]))
    return res


def bolum_sabit_butce(egitim, val, npen):
    baslik("4. Sabit token bütçesiyle boyut taraması (Kaplan benzeri)")
    adim = olc(ADIM0)
    print(f"bütçe D0 = {adim} adım x {TOK_ADIM:,} = {adim * TOK_ADIM:,} token; her boyut 2 tohum (0, 1); "
          f"lr = kural (Bölüm 3), kosinüs lr/10'a (çizelge uzunluğu = adım), warmup %5, AdamW wd {WD}, klip {KLIP}, bfloat16")
    sonuc = {}
    for i, cfg in enumerate(BOYUTLAR):
        for tohum in (0, 1):
            sonuc[(i, tohum)] = egit(cfg, adim, tohum, egitim, val, npen)
            r = sonuc[(i, tohum)]
            print(f"  S{i} tohum {tohum}: N {r['N']:>10,} | lr {r['lr']:.2e} | eğitim {r['egitim_kayip']:.4f} | doğrulama {r['kayip']:.4f} "
                  f"| doğruluk {r['dogruluk']:.4f} | {r['sure']:5.1f} s | {r['D'] / r['sure'] / 1e3:6.0f} bin token/s")
    return sonuc


def bolum_boyut_yasasi(sonuc):
    baslik("5. L(N) kuvvet yasası: uydur, sonraki boyutu tahmin et")
    n = len(BOYUTLAR)
    N = np.array([sonuc[(i, 0)]["N"] for i in range(n)], dtype=np.float64)
    L = np.array([[sonuc[(i, s)]["kayip"] for s in (0, 1)] for i in range(n)])
    ort, std = L.mean(1), L.std(1, ddof=1)
    print("boyut |  N (matris) | doğrulama kaybı (ort ± std, 2 tohum) | ln N | ln L")
    for i in range(n):
        print(f"  S{i}  | {N[i]:>11,.0f} | {ort[i]:.4f} ± {std[i]:.4f} | {math.log(N[i]):.4f} | {math.log(ort[i]):.4f}")
    print(f"tohum std'lerinin ortalaması: {std.mean():.4f} nat/bayt")
    sonuclar = {}
    for ad, ilk_n in (("S5'i S0..S4'ten", n - 1), ("S4'ü S0..S3'ten", n - 2)):
        Nf, Lf = N[:ilk_n], ort[:ilk_n]
        hedef = ilk_n
        al, Nc = guc_yasasi(Nf, Lf)
        c, al2, Nc2 = guc_yasasi_ofsetli(Nf, Lf)
        t1 = (Nc / N[hedef]) ** al
        t2 = c + (Nc2 / N[hedef]) ** al2
        print(f"\n{ad} tahmin ({ilk_n} nokta uydurma):")
        print(f"  saf kuvvet yasası  L = (Nc/N)^alfa : alfa = {al:.4f}, Nc = {Nc:.4g} -> tahmin {t1:.4f}; "
              f"ölçüm {ort[hedef]:.4f} ± {std[hedef]:.4f}; hata {t1 - ort[hedef]:+.4f} ({100 * (t1 / ort[hedef] - 1):+.2f} %)")
        print(f"  ofsetli            L = c + (Nc/N)^alfa : c = {c:.4f}, alfa = {al2:.4f}, Nc = {Nc2:.4g} -> tahmin {t2:.4f}; "
              f"hata {t2 - ort[hedef]:+.4f} ({100 * (t2 / ort[hedef] - 1):+.2f} %)")
        sonuclar[hedef] = (al, Nc, c, al2, Nc2, t1, t2)
    # log-log doğrusallık: R^2 (ilk 5 nokta)
    x, y = np.log(N[:5]), np.log(ort[:5])
    egim, kesen = np.polyfit(x, y, 1)
    r2 = 1 - np.sum((y - (egim * x + kesen)) ** 2) / np.sum((y - y.mean()) ** 2)
    print(f"\nlog-log doğrusu (S0..S4): eğim {egim:.4f}, R^2 = {r2:.4f}; N iki katına çıkınca L, 2^{egim:.4f} = {2 ** egim:.4f} katı")
    print(f"yerel eğim (ardışık boyutlar): " + ", ".join(
        f"S{i}->S{i + 1}: {(math.log(ort[i + 1]) - math.log(ort[i])) / (math.log(N[i + 1]) - math.log(N[i])):.4f}" for i in range(n - 1)))
    return N, ort, std, sonuclar


def bolum_isoflop(egitim, val, npen):
    baslik("6. IsoFLOP koşuları: sabit C = 6ND, N değişir (Chinchilla Yaklaşım 2)")
    kosular = []
    for C in ISO_C:
        for i, (d, h, M) in enumerate(ISO_BOYUT):
            N = n_matris(d, M)
            ham = C / (6 * N * TOK_ADIM)
            if 36 <= ham <= 3200:
                kosular.append((C, i, int(round(ham))))
    toplam_adim = sum(k[2] for k in kosular)
    print(f"{len(kosular)} koşu, toplam {toplam_adim} adım = {toplam_adim * TOK_ADIM / 1e6:.1f} milyon token; "
          f"koşu kuralı: adım = C/(6 N {TOK_ADIM}) en yakın tamsayı, 36 <= adım <= 3200; tohum 0; lr = kural")
    iso = {}
    for C, i, adim in kosular:
        r = egit(ISO_BOYUT[i], olc(adim), 0, egitim, val, npen)
        iso[(C, i)] = r
        Cg = 6 * r["N"] * r["D"]
        print(f"  C={C:.0e} {ISO_AD[i]}: N {r['N']:>10,} adım {r['adim']:>5} D {r['D'] / 1e6:6.2f} M | gerçek 6ND = {Cg:.3e} "
              f"| D/N {r['D'] / r['N']:7.2f} | doğrulama {r['kayip']:.4f}")
    print("\nparabol uydurma (her C için): L = p0 + p1 x + p2 x^2, x = ln N; N* = exp(-p1/(2 p2))")
    paraboller = {}
    for C in ISO_C:
        liste = [(iso[(C, i)]["N"], iso[(C, i)]["kayip"], iso[(C, i)]["D"]) for i in range(len(ISO_BOYUT)) if (C, i) in iso]
        if len(liste) < 3:
            continue
        x = np.log([a[0] for a in liste])
        y = np.array([a[1] for a in liste])
        p2, p1, p0 = np.polyfit(x, y, 2)
        if p2 > 0:
            xs = -p1 / (2 * p2)
            ns = math.exp(xs)
            ls = p0 + p1 * xs + p2 * xs * xs
            iceride = x.min() <= xs <= x.max()
            paraboller[C] = (p0, p1, p2, ns, ls)
            print(f"  C={C:.0e}: {len(liste)} nokta, p2 = {p2:+.4f}; N* = {ns:,.0f}; D* = C/(6N*) = {C / (6 * ns) / 1e6:.2f} M; "
                  f"D*/N* = {C / (6 * ns) / ns:.1f}; L(N*) = {ls:.4f}; en küçük ölçülen kayıp {y.min():.4f}; "
                  f"N* aralıkta: {'evet' if iceride else 'hayır (dışarıdan çıkarım)'}")
        else:
            print(f"  C={C:.0e}: p2 = {p2:+.4f} <= 0: çukur yok (en iyi N uç noktada)")
    return iso, paraboller


def bolum_yuzey(sonuc, iso, paraboller, N, ort):
    baslik("7. Chinchilla yüzeyi L(N,D) = E + A/N^alfa + B/D^beta (Yaklaşım 3) ve Lagrange çözümü")
    n = len(BOYUTLAR)
    nok = []                                            # (N, D, L); S5 yüzey uydurmasının dışında
    for i in range(n - 1):
        for s in (0, 1):
            r = sonuc[(i, s)]
            nok.append((r["N"], r["D"], r["kayip"]))
    for r in iso.values():
        nok.append((r["N"], r["D"], r["kayip"]))
    nok = np.array(nok, dtype=np.float64)
    print(f"uydurma noktası: {len(nok)} ((N, D, L): S0..S4 sabit bütçe x 2 tohum + {len(iso)} IsoFLOP koşusu); S5 dışarıda")
    print("not: E >= 0, A >= 0, B >= 0 kısıtı var; E sınırda (0) çıkarsa veri aralığı E'yi belirlemiyor demektir")
    p = chinchilla_yuzey(nok[:, 0], nok[:, 1], nok[:, 2])
    bag = np.abs(yuzey_L(p, nok[:, 0], nok[:, 1]) / nok[:, 2] - 1)
    print(f"uydurma: E = {p['E']:.4f}, A = {p['A']:.4g}, alfa = {p['alfa']:.4f}, B = {p['B']:.4g}, beta = {p['beta']:.4f}")
    print(f"göreli hata: ortalama %{100 * bag.mean():.2f}, en büyük %{100 * bag.max():.2f}")
    d5 = BOYUTLAR[5]
    N5, D5 = n_matris(d5[0], d5[2]), olc(ADIM0) * TOK_ADIM
    t5 = yuzey_L(p, N5, D5)
    print(f"S5 (N = {N5:,}, D = {D5:,}) için yüzey tahmini {t5:.4f}; ölçüm {ort[5]:.4f}; hata {t5 - ort[5]:+.4f} "
          f"({100 * (t5 / ort[5] - 1):+.2f} %)")
    print("\nLagrange: 6 N D = C altında minimum: alfa A N^-alfa = beta B D^-beta (iki indirgenebilir terimin oranı)")
    print("kapalı çözüm: G = (alfa A/(beta B))^(1/(alfa+beta)), a = beta/(alfa+beta), b = alfa/(alfa+beta); N* = G (C/6)^a, D* = (C/6)^b / G")
    print(f"{'C':>8} {'N* (kapalı)':>12} {'N* (sayısal)':>13} {'D* (kapalı)':>12} {'D/N':>6} {'L̂(N*,D*)':>10} "
          f"{'N* parabol':>11} {'terim oranı alfa A N^-a / beta B D^-b':>38}")
    for C in ISO_C:
        Ns, Ds, G, a, b = kapali_cozum(p, C)
        Ng = np.exp(np.linspace(math.log(1e4), math.log(5e7), 200001))
        Lg = yuzey_L(p, Ng, C / (6 * Ng))
        Nsay = Ng[np.argmin(Lg)]
        t1 = p["alfa"] * p["A"] * Ns ** -p["alfa"]
        t2 = p["beta"] * p["B"] * Ds ** -p["beta"]
        par = f"{paraboller[C][3]:,.0f}" if C in paraboller else "-"
        print(f"{C:>8.0e} {Ns:>12,.0f} {Nsay:>13,.0f} {Ds:>12,.4g} {Ds / Ns:>6.1f} {yuzey_L(p, Ns, Ds):>10.4f} {par:>11} "
              f"{t1:.5f} / {t2:.5f}")
    G = kapali_cozum(p, 1.0)[2]
    a, b = kapali_cozum(p, 1.0)[3:]
    print(f"G = {G:.4f}, a = {a:.4f}, b = {b:.4f}; a + b = {a + b:.4f}; N* ~ C^{a:.3f}, D* ~ C^{b:.3f}")
    # 10 kat hesapta N* ve D* kaç kat artar
    n1, d1, *_ = kapali_cozum(p, 3e13)
    n2, d2, *_ = kapali_cozum(p, 3e14)
    print(f"C 10 kat artınca: N* x{n2 / n1:.3f} (10^a = {10 ** a:.3f}), D* x{d2 / d1:.3f} (10^b = {10 ** b:.3f}); çarpım = {n2 * d2 / (n1 * d1):.3f}")
    # yüzey uzantısı: C = 3e14'te N*, D* (ölçüm yok, uzatma)
    print(f"uzatma (ölçüm yok): C = 3e14 için N* = {n2:,.0f}, D* = {d2:,.4g}; 0010 deneyinin en büyük koşusu 6ND = "
          f"{6 * n_matris(384, 6) * TOK_ADIM * olc(ADIM0):.2e}")
    return p


def bolum_yayimlanmis():
    baslik("8. Yayımlanmış sabitlerle elle örnek: C = 1e21 FLOP (Chinchilla denk. (10))")
    E, A, B_, al, be = 1.69, 406.4, 410.7, 0.34, 0.28
    p = dict(E=E, A=A, B=B_, alfa=al, beta=be)
    C = 1e21
    print(f"sabitler: E = {E}, A = {A}, B = {B_}, alfa = {al}, beta = {be}")
    print(f"alfa + beta = {al + be:.2f}; a = beta/(alfa+beta) = {be / (al + be):.6f}; b = alfa/(alfa+beta) = {al / (al + be):.6f}")
    print(f"alfa A = {al * A:.4f}; beta B = {be * B_:.4f}; oran = {al * A / (be * B_):.6f}")
    G = (al * A / (be * B_)) ** (1 / (al + be))
    print(f"ln oran = {math.log(al * A / (be * B_)):.6f}; 1/(alfa+beta) = {1 / (al + be):.6f}; G = exp({math.log(al * A / (be * B_)) / (al + be):.6f}) = {G:.6f}")
    c6 = C / 6
    a, b = be / (al + be), al / (al + be)
    print(f"C/6 = {c6:.6e}; ln(C/6) = {math.log(c6):.6f}; a ln(C/6) = {a * math.log(c6):.6f}; (C/6)^a = {c6 ** a:.6e}")
    Ns, Ds, *_ = kapali_cozum(p, C)
    print(f"N* = G (C/6)^a = {Ns:.6e} ({Ns / 1e9:.3f} milyar); D* = C/(6N*) = {C / (6 * Ns):.6e}; (C/6)^b/G = {Ds:.6e} ({Ds / 1e9:.1f} milyar)")
    print(f"D*/N* = {Ds / Ns:.2f}; 6 N* D* = {6 * Ns * Ds:.4e}")
    terim_N, terim_D = A * Ns ** -al, B_ * Ds ** -be
    print(f"kayıp terimleri: A/N^alfa = {terim_N:.6f}, B/D^beta = {terim_D:.6f}, E = {E}; L̂ = {E + terim_N + terim_D:.6f}")
    print(f"optimumda alfa*A/N^alfa = {al * terim_N:.6f} ; beta*B/D^beta = {be * terim_D:.6f} (eşit)")
    # 20 kuralı ile karşılaştırma
    N20 = math.sqrt(C / 120)
    D20 = 20 * N20
    L20 = yuzey_L(p, N20, D20)
    print(f"D = 20 N kuralı: N = sqrt(C/120) = {N20:.4e}, D = {D20:.4e}; L̂ = {L20:.6f} (kapalı çözümden {L20 - (E + terim_N + terim_D):+.6f} fazla)")
    print(f"Yaklaşım 1/2 üssü a = 0.49-0.50 iken: N ~ {math.sqrt(C / 120) / 1e9:.2f} milyar; Yaklaşım 3 sabitleri bu C'de daha küçük N, daha çok D verir")
    # Tablo 3 doğrulaması
    print("\nChinchilla Tablo 3 (Yaklaşım 1): 6 N D = FLOP mu? D/N kaçtır?")
    tablo = [(400e6, 1.92e19, 8.0e9), (1e9, 1.21e20, 20.2e9), (10e9, 1.23e22, 205.1e9), (67e9, 5.76e23, 1.5e12),
             (175e9, 3.85e24, 3.7e12), (280e9, 9.90e24, 5.9e12), (520e9, 3.43e25, 11.0e12), (1e12, 1.27e26, 21.2e12),
             (10e12, 1.30e28, 216.2e12)]
    for n_, f_, d_ in tablo:
        print(f"  N = {n_:9.3g}  tablo FLOP = {f_:.2e}  6ND = {6 * n_ * d_:.3e}  oran {6 * n_ * d_ / f_:.3f}  D/N = {d_ / n_:.1f}")
    # Gopher ve Chinchilla
    print("\nGopher (280B, 300B token) ve Chinchilla (70B, 1.4T token): aynı hesap C ~ 5.76e23")
    for ad, n_, d_ in (("Gopher", 280e9, 300e9), ("Chinchilla", 70e9, 1.4e12)):
        print(f"  {ad:10s} 6ND = {6 * n_ * d_:.3e}; D/N = {d_ / n_:.1f}; L̂ = {yuzey_L(p, n_, d_):.4f} "
              f"(terimler: {A * n_ ** -al:.4f} + {B_ * d_ ** -be:.4f} + {E})")
    Nc_, Dc_, *_ = kapali_cozum(p, 5.76e23)
    print(f"  denk. (10) sabitleriyle C = 5.76e23 için kapalı çözüm: N* = {Nc_ / 1e9:.1f} milyar, D* = {Dc_ / 1e12:.2f} trilyon; "
          f"L̂ = {yuzey_L(p, Nc_, Dc_):.4f}")
    # GPT-3
    print(f"GPT-3 (175B, 300B token): D/N = {300e9 / 175e9:.2f}; 6ND = {6 * 175e9 * 300e9:.3e}; L̂ = {yuzey_L(p, 175e9, 300e9):.4f}")
    return p


def bolum_cikarim(p):
    baslik("9. Çıkarım maliyeti ve fazla eğitim (over-training)")
    print("toplam maliyet J = 6 N D (eğitim) + 2 N Q (Q: ömür boyu üretilen token); hedef kayıp L* sabit")
    Ls = 1.94
    al, be, E, A, B_ = p["alfa"], p["beta"], p["E"], p["A"], p["B"]
    print(f"sabitler: Chinchilla denk. (10); L* = {Ls}; N için tarama 1e9..1e13; D(N) = (B/(L* - E - A N^-alfa))^(1/beta)")
    Ng = np.exp(np.linspace(math.log(1.5e9), math.log(1e13), 400001))
    fark = Ls - E - A * Ng ** -al
    gecerli = fark > 0
    Ng = Ng[gecerli]
    Dg = (B_ / fark[gecerli]) ** (1 / be)
    print(f"{'Q (token)':>10} {'N_opt':>10} {'D_opt':>11} {'D/N':>7} {'eğitim 6ND':>11} {'çıkarım 2NQ':>12} {'toplam':>11} {'Q=0 optimumuna göre toplam':>27}")
    j0 = None
    for Q in (0.0, 1e12, 1e13, 1e14, 1e15):
        J = 6 * Ng * Dg + 2 * Ng * Q
        k = int(np.argmin(J))
        if j0 is None:
            j0 = J[k]
            n0, d0 = Ng[k], Dg[k]
        tek = 6 * n0 * d0 + 2 * n0 * Q
        print(f"{Q:>10.0e} {Ng[k]:>10.3e} {Dg[k]:>11.3e} {Dg[k] / Ng[k]:>7.1f} {6 * Ng[k] * Dg[k]:>11.3e} {2 * Ng[k] * Q:>12.3e} "
              f"{J[k]:>11.3e} {J[k] / tek:>27.3f}")
    print("son sütun: aynı L* için, Q=0 optimumundaki (N, D) çifti yerine bu Q'nun optimumunu seçmenin toplam maliyet oranı")
    print(f"Q=0 optimumu: N = {n0:.3e}, D = {d0:.3e}, D/N = {d0 / n0:.1f}; kontrol L̂ = {yuzey_L(p, n0, d0):.4f}")


def bolum_cizelge(egitim, val, npen, sonuc):
    baslik("10. Çizelge yanlılığı: uzun kosinüs çizelgesinin ortasındaki kayıp ile kısa çizelgenin sonu")
    yarim = olc(ADIM0)
    kat = 3
    print(f"S0 ve S1, tohum 0, aynı ilk durum ve aynı veri sırası; A: {kat * yarim} adımlık çizelgenin {yarim}. adımındaki kayıp; "
          f"B: {yarim} adımlık çizelgenin sonu (Bölüm 4'teki koşu)")
    sonuclar = []
    for i in (0, 1):
        uzun = egit(BOYUTLAR[i], kat * yarim, 0, egitim, val, npen, ara=(yarim,))
        kisa = sonuc[(i, 0)]
        a, b = uzun["ara"][yarim], kisa["kayip"]
        print(f"  S{i} (N = {kisa['N']:,}, D/N = {kisa['D'] / kisa['N']:.1f}): A = {a:.4f}  B = {b:.4f}  fark A - B = {a - b:+.4f} nat/bayt; "
              f"A'nın {kat * yarim}. adımdaki kaybı {uzun['kayip']:.4f}")
        sonuclar.append((i, a, b, uzun["kayip"]))
    return sonuclar


def bolum_ortaya_cikan(sonuc, N):
    baslik("11. Ölçüt seçimi: düzgün kayıp, keskin görünen alt görev başarısı")
    print("alt görev: sonraki k baytı birden doğru bilmek (ilk tahmin, doğrulama kümesinin tamamı, tohum 0)")
    print(f"{'boyut':>5} {'N':>11} {'kayıp':>7} {'doğruluk p':>11} {'p^4':>8} {'ölçülen k=4':>12} {'p^8':>8} {'ölçülen k=8':>12}")
    sat = []
    for i in range(len(BOYUTLAR)):
        r = sonuc[(i, 0)]
        p_ = r["dogruluk"]
        sat.append((r["kayip"], p_, r["p4"], r["p8"]))
        print(f"  S{i} {r['N']:>11,} {r['kayip']:>7.4f} {p_:>11.4f} {p_ ** 4:>8.4f} {r['p4']:>12.4f} {p_ ** 8:>8.5f} {r['p8']:>12.5f}")
    ilk, son = sat[0], sat[-1]
    print(f"S0 -> S5: kayıp x{son[0] / ilk[0]:.3f}; doğruluk x{son[1] / ilk[1]:.3f}; k=4 başarısı x{son[2] / max(ilk[2], 1e-9):.2f}; "
          f"k=8 başarısı x{son[3] / max(ilk[3], 1e-9):.2f}")
    return sat


def ciz(N, ort, std, sonuclar, iso, paraboller, p, lr_sonuc, sat, cizelge):
    n = len(BOYUTLAR)
    # --- şekil 1: boyut yasası
    fig, ek = plt.subplots(1, 2, figsize=(11, 4.2))
    xs = np.exp(np.linspace(math.log(N[0] * 0.8), math.log(N[-1] * 1.3), 200))
    al, Nc, c, al2, Nc2, t1, t2 = sonuclar[n - 1]
    ek[0].errorbar(N[:5], ort[:5], std[:5], fmt="o", color="#1f77b4", capsize=3, label="uydurmada kullanılan (S0..S4)")
    ek[0].errorbar(N[5:], ort[5:], std[5:], fmt="s", color="#d62728", capsize=3, label="ölçüm (S5, uydurmada yok)")
    ek[0].plot(xs, (Nc / xs) ** al, "--", color="#888", label=f"saf kuvvet yasası, alfa = {al:.3f}")
    ek[0].plot(xs, c + (Nc2 / xs) ** al2, "-", color="#2ca02c", label=f"ofsetli, c = {c:.3f}, alfa = {al2:.3f}")
    ek[0].plot([N[5]], [t1], "x", color="#888", ms=10, mew=2)
    ek[0].plot([N[5]], [t2], "x", color="#2ca02c", ms=10, mew=2)
    ek[0].set_xscale("log"); ek[0].set_yscale("log")
    ek[0].set_xlabel("N (gömmesiz matris parametresi)"); ek[0].set_ylabel("doğrulama kaybı (nat/bayt)")
    ek[0].set_title("Sabit token bütçesi: L(N)"); ek[0].legend(fontsize=8); ek[0].grid(alpha=0.3, which="both")
    ek[1].plot(N, ort - c, "o-", color="#2ca02c", label="L - c")
    ek[1].plot(xs, (Nc2 / xs) ** al2, "--", color="#888", label="(Nc/N)^alfa")
    ek[1].set_xscale("log"); ek[1].set_yscale("log")
    ek[1].set_xlabel("N"); ek[1].set_ylabel("L - c"); ek[1].set_title("Ofset çıkarılınca log-log doğru")
    ek[1].legend(fontsize=8); ek[1].grid(alpha=0.3, which="both")
    fig.tight_layout(); fig.savefig(CIKTI / "0010_boyut_yasasi.png", dpi=130); plt.close(fig)
    # --- şekil 2: IsoFLOP
    fig, ek = plt.subplots(1, 2, figsize=(11, 4.2))
    renk = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    for k, C in enumerate(ISO_C):
        pts = sorted((iso[(C, i)]["N"], iso[(C, i)]["kayip"]) for i in range(len(ISO_BOYUT)) if (C, i) in iso)
        ek[0].plot([a for a, _ in pts], [b for _, b in pts], "o", color=renk[k], label=f"C = {C:.0e}")
        if C in paraboller:
            p0, p1, p2, ns, ls = paraboller[C]
            xx = np.linspace(math.log(pts[0][0]), math.log(pts[-1][0]), 100)
            ek[0].plot(np.exp(xx), p0 + p1 * xx + p2 * xx ** 2, "-", color=renk[k], alpha=0.6)
            ek[0].plot([ns], [ls], "*", color=renk[k], ms=14, mec="k")
    ek[0].set_xscale("log"); ek[0].set_xlabel("N"); ek[0].set_ylabel("doğrulama kaybı")
    ek[0].set_title("IsoFLOP: sabit C, N değişir (yıldız = parabol en iyisi)"); ek[0].legend(fontsize=8); ek[0].grid(alpha=0.3, which="both")
    Cs = np.exp(np.linspace(math.log(2e12), math.log(1e14), 50))
    Nopt = [kapali_cozum(p, C)[0] for C in Cs]
    Dopt = [kapali_cozum(p, C)[1] for C in Cs]
    ek[1].loglog(Cs, Nopt, "-", color="#1f77b4", label="N*(C) kapalı çözüm")
    ek[1].loglog(Cs, Dopt, "-", color="#d62728", label="D*(C) kapalı çözüm")
    for k, C in enumerate(ISO_C):
        if C in paraboller:
            ek[1].plot([C], [paraboller[C][3]], "*", color="#1f77b4", ms=12, mec="k")
            ek[1].plot([C], [C / (6 * paraboller[C][3])], "*", color="#d62728", ms=12, mec="k")
    ek[1].set_xlabel("C (FLOP)"); ek[1].set_ylabel("N*, D*"); ek[1].set_title("Uydurulan yüzeyden N*(C), D*(C)")
    ek[1].legend(fontsize=8); ek[1].grid(alpha=0.3, which="both")
    fig.tight_layout(); fig.savefig(CIKTI / "0010_isoflop.png", dpi=130); plt.close(fig)
    # --- şekil 3: lr, ölçüt, çizelge
    fig, ek = plt.subplots(1, 3, figsize=(14, 4.0))
    for i, rn in ((0, "#1f77b4"), (2, "#2ca02c"), (4, "#d62728")):
        ek[0].plot(LR_IZGARA, [lr_sonuc[(i, lr)] for lr in LR_IZGARA], "o-", color=rn, label=f"S{i} (d = {BOYUTLAR[i][0]})")
    ek[0].set_xscale("log"); ek[0].set_xlabel("öğrenme oranı"); ek[0].set_ylabel("doğrulama kaybı")
    ek[0].set_title("En iyi lr genişlikle kayar (100 adım)"); ek[0].legend(); ek[0].grid(alpha=0.3, which="both")
    ek[1].plot(N, [s[1] for s in sat], "o-", label="k=1 (doğruluk)")
    ek[1].plot(N, [s[2] for s in sat], "s-", label="k=4 ardışık bayt")
    ek[1].plot(N, [s[3] for s in sat], "^-", label="k=8 ardışık bayt")
    ek[1].set_xscale("log"); ek[1].set_xlabel("N"); ek[1].set_ylabel("başarı oranı")
    ek[1].set_title("Aynı modeller, farklı ölçüt"); ek[1].legend(fontsize=8); ek[1].grid(alpha=0.3, which="both")
    xk = np.arange(len(cizelge))
    ek[2].bar(xk - 0.2, [c[1] for c in cizelge], 0.4, color="#ff7f0e", label="A: uzun çizelgenin ortası")
    ek[2].bar(xk + 0.2, [c[2] for c in cizelge], 0.4, color="#2ca02c", label="B: kısa çizelgenin sonu")
    ek[2].set_xticks(xk)
    ek[2].set_xticklabels([f"S{c[0]}" for c in cizelge])
    ek[2].set_ylim(min(min(c[1], c[2]) for c in cizelge) * 0.9, None)
    ek[2].set_ylabel("doğrulama kaybı"); ek[2].set_title("Çizelge uzunluğu (aynı adım sayısı)"); ek[2].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(CIKTI / "0010_lr_ve_olcut.png", dpi=130); plt.close(fig)
    print("PNG: 0010_boyut_yasasi.png 0010_isoflop.png 0010_lr_ve_olcut.png")


def main():
    t0 = time.perf_counter()
    torch.backends.cuda.matmul.allow_tf32 = True
    gpu_adi = torch.cuda.get_device_name(0) if AYGIT == "cuda" else "cpu"
    print(f"Python {platform.python_version()}, torch {torch.__version__}, aygıt {gpu_adi}"
          f"{' [HIZLI: adımlar 1/10]' if HIZLI else ''}")
    bolum_flop()
    egitim, val, npen = bolum_veri()
    lr_sonuc = bolum_lr(egitim, val, npen)
    sonuc = bolum_sabit_butce(egitim, val, npen)
    N, ort, std, sonuclar = bolum_boyut_yasasi(sonuc)
    iso, paraboller = bolum_isoflop(egitim, val, npen)
    p = bolum_yuzey(sonuc, iso, paraboller, N, ort)
    yayin = bolum_yayimlanmis()
    bolum_cikarim(yayin)
    cizelge = bolum_cizelge(egitim, val, npen, sonuc)
    sat = bolum_ortaya_cikan(sonuc, N)
    baslik("12. Özet ve çizimler")
    ciz(N, ort, std, sonuclar, iso, paraboller, p, lr_sonuc, sat, cizelge)
    print(f"tepe GPU belleği: {(torch.cuda.max_memory_allocated() if AYGIT == 'cuda' else 0) / 2 ** 30:.2f} GiB; toplam süre {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
```

Gerçek çıktı (bu makinede çalıştırıldı):

```
Python 3.12.10, torch 2.15.0+cu132, aygıt NVIDIA GeForce RTX 5070 Ti

=== 1. FLOP sayımı: ileri 2N, geri 4N, toplam 6N ===
nn.Linear(64, 48), batch 32: ileri formül 2*B*n_g*n_c = 196,608
  ileri FLOP: ölçüm = 2*B*n_g*n_c: 196,608 = 196,608 GEÇTİ
  geri FLOP: ölçüm = 2 x ileri (dW ve dX): 393,216 = 393,216 GEÇTİ
  parametre n_g*n_c = 3,072; ileri/(B*parametre) = 2.0; toplam/(B*parametre) = 6.0
her boyut için: ölçüm B=2, T=256 (512 token), float32, FlopCounterMode
   d  M  N (matris)  ileri/token  = 2N+4MTd+2dV geri/ileri dikkat geri/ileri toplam/(6N)
  d=64: ileri ölçüm = token*(2N + 4MTd + 2dV): 184,680,448 = 184,680,448 GEÇTİ
  64  2      98,432      360,704        360,704      2.182             2.500       1.943
  d=96: ileri ölçüm = token*(2N + 4MTd + 2dV): 515,899,392 = 515,899,392 GEÇTİ
  96  3     331,776    1,007,616      1,007,616      2.146             2.500       1.593
  d=128: ileri ölçüm = token*(2N + 4MTd + 2dV): 1,108,344,832 = 1,108,344,832 GEÇTİ
 128  4     787,456    2,164,736      2,164,736      2.121             2.500       1.430
  d=192: ileri ölçüm = token*(2N + 4MTd + 2dV): 2,818,572,288 = 2,818,572,288 GEÇTİ
 192  5   2,211,840    5,505,024      5,505,024      2.089             2.500       1.281
  d=256: ileri ölçüm = token*(2N + 4MTd + 2dV): 5,705,826,304 = 5,705,826,304 GEÇTİ
 256  6   4,720,128   11,144,192     11,144,192      2.071             2.500       1.208
  d=384: ileri ölçüm = token*(2N + 4MTd + 2dV): 12,180,258,816 = 12,180,258,816 GEÇTİ
 384  6  10,616,832   23,789,568     23,789,568      2.050             2.500       1.139
toplam/(6N) 1'den büyük: 6N yalnız matris parametresini sayar; çıkış başı (2dV) ve dikkat (4MTd) eklenir.
dikkat/matris oranı = 4MTd/(2N) -> d=64,M=2: 0.666; d=384,M=6: 0.111

=== 2. Veri ve model boyutları ===
kaynak: site-packages/**/*.py, toplam 18189 dosya; crc32(yol) % 20 == 0 -> doğrulama
eğitim: 60,000,000 bayt (3313 dosya); doğrulama: 524,289 bayt (21 dosya)
eğitim pencereleri (T=256): 234,374; en uzun koşu 3200 adım x 64 = 204,800 pencere gerektirir (yerine koymadan çekilir): yeterli
tekdüze tahmin ln 256 = 5.5452 nat/bayt; tek-bayt (unigram) tahmin: doğrulama 3.2309
model: Ders 0008 GPT (RMSNorm, RoPE, SwiGLU, bağlı gömme), başlık boyutu 24-32; token = bayt; S5 = 0008'in boyutu
boyut    d   h  M  h_ff  N (matris)  gömme V*d     toplam toplam/N
  T0    32   1  2    86      24,704      8,192     33,056    1.338
  T1    48   2  2   128      55,296     12,288     67,824    1.227
  S0    64   2  2   171      98,432     16,384    115,136    1.170
  S1    96   3  3   256     331,776     24,576    357,024    1.076
  S2   128   4  4   342     787,456     32,768    821,376    1.043
  S3   192   6  5   512   2,211,840     49,152  2,263,104    1.023
  S4   256   8  6   683   4,720,128     65,536  4,788,992    1.015
  S5   384  12  6  1024  10,616,832     98,304 10,720,128    1.010
adım başına token = 64 x 256 = 16,384; N, gömmesiz matris parametresidir (Kaplan'ın N tanımı)

=== 3. Öğrenme oranı ve boyut: en iyi lr genişlikle kayar (µP fikrinin motivasyonu) ===
S0, S2, S4; 100 adım (1,638,400 token), tohum 0; lr ızgarası [0.0005, 0.001, 0.002, 0.004, 0.008] (diğer her şey aynı)
  S0 (d =  64): lr 5e-04: 3.4523 | lr 1e-03: 2.8634 | lr 2e-03: 2.5335 | lr 4e-03: 2.4628 | lr 8e-03: 2.4539
  S2 (d = 128): lr 5e-04: 2.6942 | lr 1e-03: 2.3819 | lr 2e-03: 2.2658 | lr 4e-03: 2.7745 | lr 8e-03: 2.6503
  S4 (d = 256): lr 5e-04: 2.2367 | lr 1e-03: 2.0915 | lr 2e-03: 2.5469 | lr 4e-03: 2.6223 | lr 8e-03: 2.5516
  S0: ızgaradaki en iyi 8e-03; parabolle en iyi lr = 8.00e-03
  S2: ızgaradaki en iyi 2e-03; parabolle en iyi lr = 1.61e-03
  S4: ızgaradaki en iyi 1e-03; parabolle en iyi lr = 8.36e-04
kural: ln lr = a + b ln d; a = 1.7886, b = -1.6291 (lr ~ d^-1.63); [5e-4, 8e-3] aralığına kırpılır
kuralın verdiği lr: d=32: 8.00e-03, d=48: 8.00e-03, d=64: 6.83e-03, d=96: 3.53e-03, d=128: 2.21e-03, d=192: 1.14e-03, d=256: 7.14e-04, d=384: 5.00e-04

=== 4. Sabit token bütçesiyle boyut taraması (Kaplan benzeri) ===
bütçe D0 = 400 adım x 16,384 = 6,553,600 token; her boyut 2 tohum (0, 1); lr = kural (Bölüm 3), kosinüs lr/10'a (çizelge uzunluğu = adım), warmup %5, AdamW wd 0.1, klip 1.0, bfloat16
  S0 tohum 0: N     98,432 | lr 6.83e-03 | eğitim 1.7774 | doğrulama 1.7560 | doğruluk 0.5439 |   4.7 s |   1385 bin token/s
  S0 tohum 1: N     98,432 | lr 6.83e-03 | eğitim 1.6991 | doğrulama 1.6817 | doğruluk 0.5591 |   4.5 s |   1458 bin token/s
  S1 tohum 0: N    331,776 | lr 3.53e-03 | eğitim 1.5414 | doğrulama 1.5345 | doğruluk 0.5941 |   5.5 s |   1194 bin token/s
  S1 tohum 1: N    331,776 | lr 3.53e-03 | eğitim 1.5697 | doğrulama 1.5562 | doğruluk 0.5863 |   5.4 s |   1212 bin token/s
  S2 tohum 0: N    787,456 | lr 2.21e-03 | eğitim 1.3833 | doğrulama 1.3851 | doğruluk 0.6257 |   7.6 s |    857 bin token/s
  S2 tohum 1: N    787,456 | lr 2.21e-03 | eğitim 1.3669 | doğrulama 1.3738 | doğruluk 0.6284 |   8.0 s |    821 bin token/s
  S3 tohum 0: N  2,211,840 | lr 1.14e-03 | eğitim 1.2825 | doğrulama 1.2920 | doğruluk 0.6487 |   8.4 s |    782 bin token/s
  S3 tohum 1: N  2,211,840 | lr 1.14e-03 | eğitim 1.2925 | doğrulama 1.3055 | doğruluk 0.6460 |   7.1 s |    928 bin token/s
  S4 tohum 0: N  4,720,128 | lr 7.14e-04 | eğitim 1.2250 | doğrulama 1.2446 | doğruluk 0.6610 |  13.2 s |    497 bin token/s
  S4 tohum 1: N  4,720,128 | lr 7.14e-04 | eğitim 1.2339 | doğrulama 1.2552 | doğruluk 0.6576 |  13.4 s |    490 bin token/s
  S5 tohum 0: N 10,616,832 | lr 5.00e-04 | eğitim 1.1652 | doğrulama 1.1917 | doğruluk 0.6717 |  19.8 s |    331 bin token/s
  S5 tohum 1: N 10,616,832 | lr 5.00e-04 | eğitim 1.1665 | doğrulama 1.1986 | doğruluk 0.6706 |  19.6 s |    335 bin token/s

=== 5. L(N) kuvvet yasası: uydur, sonraki boyutu tahmin et ===
boyut |  N (matris) | doğrulama kaybı (ort ± std, 2 tohum) | ln N | ln L
  S0  |      98,432 | 1.7188 ± 0.0525 | 11.4971 | 0.5416
  S1  |     331,776 | 1.5454 ± 0.0154 | 12.7122 | 0.4353
  S2  |     787,456 | 1.3794 ± 0.0080 | 13.5766 | 0.3217
  S3  |   2,211,840 | 1.2988 ± 0.0096 | 14.6093 | 0.2614
  S4  |   4,720,128 | 1.2499 ± 0.0075 | 15.3673 | 0.2230
  S5  |  10,616,832 | 1.1951 ± 0.0048 | 16.1780 | 0.1783
tohum std'lerinin ortalaması: 0.0163 nat/bayt

S5'i S0..S4'ten tahmin (5 nokta uydurma):
  saf kuvvet yasası  L = (Nc/N)^alfa : alfa = 0.0846, Nc = 5.206e+07 -> tahmin 1.1440; ölçüm 1.1951 ± 0.0048; hata -0.0512 (-4.28 %)
  ofsetli            L = c + (Nc/N)^alfa : c = 0.9832, alfa = 0.2703, Nc = 3.229e+04 -> tahmin 1.1920; hata -0.0031 (-0.26 %)

S4'ü S0..S3'ten tahmin (4 nokta uydurma):
  saf kuvvet yasası  L = (Nc/N)^alfa : alfa = 0.0933, Nc = 3.198e+07 -> tahmin 1.1953; ölçüm 1.2499 ± 0.0075; hata -0.0545 (-4.36 %)
  ofsetli            L = c + (Nc/N)^alfa : c = 0.7602, alfa = 0.1919, Nc = 8.066e+04 -> tahmin 1.2182; hata -0.0317 (-2.53 %)

log-log doğrusu (S0..S4): eğim -0.0846, R^2 = 0.9753; N iki katına çıkınca L, 2^-0.0846 = 0.9430 katı
yerel eğim (ardışık boyutlar): S0->S1: -0.0875, S1->S2: -0.1314, S2->S3: -0.0583, S3->S4: -0.0506, S4->S5: -0.0552

=== 6. IsoFLOP koşuları: sabit C = 6ND, N değişir (Chinchilla Yaklaşım 2) ===
15 koşu, toplam 10194 adım = 167.0 milyon token; koşu kuralı: adım = C/(6 N 16384) en yakın tamsayı, 36 <= adım <= 3200; tohum 0; lr = kural
  C=3e+12 T0: N     24,704 adım  1235 D  20.23 M | gerçek 6ND = 2.999e+12 | D/N  819.07 | doğrulama 1.6406
  C=3e+12 T1: N     55,296 adım   552 D   9.04 M | gerçek 6ND = 3.001e+12 | D/N  163.56 | doğrulama 1.5999
  C=3e+12 S0: N     98,432 adım   310 D   5.08 M | gerçek 6ND = 3.000e+12 | D/N   51.60 | doğrulama 2.0986
  C=3e+12 S1: N    331,776 adım    92 D   1.51 M | gerçek 6ND = 3.001e+12 | D/N    4.54 | doğrulama 2.3848
  C=3e+12 S2: N    787,456 adım    39 D   0.64 M | gerçek 6ND = 3.019e+12 | D/N    0.81 | doğrulama 2.7164
  C=1e+13 T1: N     55,296 adım  1840 D  30.15 M | gerçek 6ND = 1.000e+13 | D/N  545.19 | doğrulama 1.3999
  C=1e+13 S0: N     98,432 adım  1033 D  16.92 M | gerçek 6ND = 9.996e+12 | D/N  171.94 | doğrulama 1.3941
  C=1e+13 S1: N    331,776 adım   307 D   5.03 M | gerçek 6ND = 1.001e+13 | D/N   15.16 | doğrulama 1.6785
  C=1e+13 S2: N    787,456 adım   129 D   2.11 M | gerçek 6ND = 9.986e+12 | D/N    2.68 | doğrulama 2.1347
  C=1e+13 S3: N  2,211,840 adım    46 D   0.75 M | gerçek 6ND = 1.000e+13 | D/N    0.34 | doğrulama 2.5663
  C=3e+13 S0: N     98,432 adım  3100 D  50.79 M | gerçek 6ND = 3.000e+13 | D/N  515.99 | doğrulama 1.2941
  C=3e+13 S1: N    331,776 adım   920 D  15.07 M | gerçek 6ND = 3.001e+13 | D/N   45.43 | doğrulama 1.2444
  C=3e+13 S2: N    787,456 adım   388 D   6.36 M | gerçek 6ND = 3.004e+13 | D/N    8.07 | doğrulama 1.4049
  C=3e+13 S3: N  2,211,840 adım   138 D   2.26 M | gerçek 6ND = 3.001e+13 | D/N    1.02 | doğrulama 1.9034
  C=3e+13 S4: N  4,720,128 adım    65 D   1.06 M | gerçek 6ND = 3.016e+13 | D/N    0.23 | doğrulama 2.4271

parabol uydurma (her C için): L = p0 + p1 x + p2 x^2, x = ln N; N* = exp(-p1/(2 p2))
  C=3e+12: 5 nokta, p2 = +0.0273; N* = 314; D* = C/(6N*) = 1591.29 M; D*/N* = 5064438.3; L(N*) = 1.0601; en küçük ölçülen kayıp 1.5999; N* aralıkta: hayır (dışarıdan çıkarım)
  C=1e+13: 5 nokta, p2 = +0.0713; N* = 33,878; D* = C/(6N*) = 49.20 M; D*/N* = 1452.1; L(N*) = 1.3506; en küçük ölçülen kayıp 1.3941; N* aralıkta: hayır (dışarıdan çıkarım)
  C=3e+13: 5 nokta, p2 = +0.1303; N* = 222,382; D* = C/(6N*) = 22.48 M; D*/N* = 101.1; L(N*) = 1.2107; en küçük ölçülen kayıp 1.2444; N* aralıkta: evet

=== 7. Chinchilla yüzeyi L(N,D) = E + A/N^alfa + B/D^beta (Yaklaşım 3) ve Lagrange çözümü ===
uydurma noktası: 25 ((N, D, L): S0..S4 sabit bütçe x 2 tohum + 15 IsoFLOP koşusu); S5 dışarıda
not: E >= 0, A >= 0, B >= 0 kısıtı var; E sınırda (0) çıkarsa veri aralığı E'yi belirlemiyor demektir
uydurma: E = 0.0001, A = 10.79, alfa = 0.2250, B = 646.2, beta = 0.4180
göreli hata: ortalama %3.47, en büyük %12.85
S5 (N = 10,616,832, D = 6,553,600) için yüzey tahmini 1.1976; ölçüm 1.1951; hata +0.0024 (+0.20 %)

Lagrange: 6 N D = C altında minimum: alfa A N^-alfa = beta B D^-beta (iki indirgenebilir terimin oranı)
kapalı çözüm: G = (alfa A/(beta B))^(1/(alfa+beta)), a = beta/(alfa+beta), b = alfa/(alfa+beta); N* = G (C/6)^a, D* = (C/6)^b / G
       C  N* (kapalı)  N* (sayısal)  D* (kapalı)    D/N  L̂(N*,D*)  N* parabol  terim oranı alfa A N^-a / beta B D^-b
   3e+12       26,466        26,467    1.889e+07  713.8     1.6785         314 0.24549 / 0.24549
   1e+13       57,890        57,889    2.879e+07  497.3     1.4075      33,878 0.20585 / 0.20585
   3e+13      118,242       118,243    4.229e+07  357.6     1.1986     222,382 0.17529 / 0.17529
G = 0.0007, a = 0.6501, b = 0.3499; a + b = 1.0000; N* ~ C^0.650, D* ~ C^0.350
C 10 kat artınca: N* x4.468 (10^a = 4.468), D* x2.238 (10^b = 2.238); çarpım = 10.000
uzatma (ölçüm yok): C = 3e14 için N* = 528,263, D* = 9.465e+07; 0010 deneyinin en büyük koşusu 6ND = 4.17e+14

=== 8. Yayımlanmış sabitlerle elle örnek: C = 1e21 FLOP (Chinchilla denk. (10)) ===
sabitler: E = 1.69, A = 406.4, B = 410.7, alfa = 0.34, beta = 0.28
alfa + beta = 0.62; a = beta/(alfa+beta) = 0.451613; b = alfa/(alfa+beta) = 0.548387
alfa A = 138.1760; beta B = 114.9960; oran = 1.201572
ln oran = 0.183631; 1/(alfa+beta) = 1.612903; G = exp(0.296179) = 1.344711
C/6 = 1.666667e+20; ln(C/6) = 46.562527; a ln(C/6) = 21.028238; (C/6)^a = 1.356588e+09
N* = G (C/6)^a = 1.824218e+09 (1.824 milyar); D* = C/(6N*) = 9.136336e+10; (C/6)^b/G = 9.136336e+10 (91.4 milyar)
D*/N* = 50.08; 6 N* D* = 1.0000e+21
kayıp terimleri: A/N^alfa = 0.288528, B/D^beta = 0.350355, E = 1.69; L̂ = 2.328883
optimumda alfa*A/N^alfa = 0.098099 ; beta*B/D^beta = 0.098099 (eşit)
D = 20 N kuralı: N = sqrt(C/120) = 2.8868e+09, D = 5.7735e+10; L̂ = 2.335242 (kapalı çözümden +0.006359 fazla)
Yaklaşım 1/2 üssü a = 0.49-0.50 iken: N ~ 2.89 milyar; Yaklaşım 3 sabitleri bu C'de daha küçük N, daha çok D verir

Chinchilla Tablo 3 (Yaklaşım 1): 6 N D = FLOP mu? D/N kaçtır?
  N =     4e+08  tablo FLOP = 1.92e+19  6ND = 1.920e+19  oran 1.000  D/N = 20.0
  N =     1e+09  tablo FLOP = 1.21e+20  6ND = 1.212e+20  oran 1.002  D/N = 20.2
  N =     1e+10  tablo FLOP = 1.23e+22  6ND = 1.231e+22  oran 1.000  D/N = 20.5
  N =   6.7e+10  tablo FLOP = 5.76e+23  6ND = 6.030e+23  oran 1.047  D/N = 22.4
  N =  1.75e+11  tablo FLOP = 3.85e+24  6ND = 3.885e+24  oran 1.009  D/N = 21.1
  N =   2.8e+11  tablo FLOP = 9.90e+24  6ND = 9.912e+24  oran 1.001  D/N = 21.1
  N =   5.2e+11  tablo FLOP = 3.43e+25  6ND = 3.432e+25  oran 1.001  D/N = 21.2
  N =     1e+12  tablo FLOP = 1.27e+26  6ND = 1.272e+26  oran 1.002  D/N = 21.2
  N =     1e+13  tablo FLOP = 1.30e+28  6ND = 1.297e+28  oran 0.998  D/N = 21.6

Gopher (280B, 300B token) ve Chinchilla (70B, 1.4T token): aynı hesap C ~ 5.76e23
  Gopher     6ND = 5.040e+23; D/N = 1.1; L̂ = 1.9933 (terimler: 0.0521 + 0.2511 + 1.69)
  Chinchilla 6ND = 5.880e+23; D/N = 20.0; L̂ = 1.9366 (terimler: 0.0835 + 0.1632 + 1.69)
  denk. (10) sabitleriyle C = 5.76e23 için kapalı çözüm: N* = 32.2 milyar, D* = 2.98 trilyon; L̂ = 1.9307
GPT-3 (175B, 300B token): D/N = 1.71; 6ND = 3.150e+23; L̂ = 2.0023

=== 9. Çıkarım maliyeti ve fazla eğitim (over-training) ===
toplam maliyet J = 6 N D (eğitim) + 2 N Q (Q: ömür boyu üretilen token); hedef kayıp L* sabit
sabitler: Chinchilla denk. (10); L* = 1.94; N için tarama 1e9..1e13; D(N) = (B/(L* - E - A N^-alfa))^(1/beta)
 Q (token)      N_opt       D_opt     D/N  eğitim 6ND  çıkarım 2NQ      toplam  Q=0 optimumuna göre toplam
     0e+00  2.881e+10   2.607e+12    90.5   4.506e+23    0.000e+00   4.506e+23                       1.000
     1e+12  2.452e+10   3.089e+12   126.0   4.544e+23    4.903e+22   5.034e+23                       0.991
     1e+13  1.504e+10   5.882e+12   391.2   5.306e+23    3.007e+23   8.314e+23                       0.810
     1e+14  8.321e+09   1.974e+13  2372.0   9.854e+23    1.664e+24   2.650e+24                       0.426
     1e+15  5.439e+09   8.915e+13 16390.7   2.909e+24    1.088e+25   1.379e+25                       0.237
son sütun: aynı L* için, Q=0 optimumundaki (N, D) çifti yerine bu Q'nun optimumunu seçmenin toplam maliyet oranı
Q=0 optimumu: N = 2.881e+10, D = 2.607e+12, D/N = 90.5; kontrol L̂ = 1.9400

=== 10. Çizelge yanlılığı: uzun kosinüs çizelgesinin ortasındaki kayıp ile kısa çizelgenin sonu ===
S0 ve S1, tohum 0, aynı ilk durum ve aynı veri sırası; A: 1200 adımlık çizelgenin 400. adımındaki kayıp; B: 400 adımlık çizelgenin sonu (Bölüm 4'teki koşu)
  S0 (N = 98,432, D/N = 66.6): A = 1.5968  B = 1.7560  fark A - B = -0.1592 nat/bayt; A'nın 1200. adımdaki kaybı 1.3662
  S1 (N = 331,776, D/N = 19.8): A = 1.4398  B = 1.5345  fark A - B = -0.0947 nat/bayt; A'nın 1200. adımdaki kaybı 1.1963

=== 11. Ölçüt seçimi: düzgün kayıp, keskin görünen alt görev başarısı ===
alt görev: sonraki k baytı birden doğru bilmek (ilk tahmin, doğrulama kümesinin tamamı, tohum 0)
boyut           N   kayıp  doğruluk p      p^4  ölçülen k=4      p^8  ölçülen k=8
  S0      98,432  1.7560      0.5439   0.0875       0.2092  0.00766      0.09464
  S1     331,776  1.5345      0.5941   0.1246       0.2429  0.01552      0.11023
  S2     787,456  1.3851      0.6257   0.1533       0.2677  0.02349      0.12454
  S3   2,211,840  1.2920      0.6487   0.1770       0.2901  0.03134      0.13908
  S4   4,720,128  1.2446      0.6610   0.1909       0.3046  0.03644      0.14910
  S5  10,616,832  1.1917      0.6717   0.2036       0.3159  0.04146      0.15548
S0 -> S5: kayıp x0.679; doğruluk x1.235; k=4 başarısı x1.51; k=8 başarısı x1.64

=== 12. Özet ve çizimler ===
PNG: 0010_boyut_yasasi.png 0010_isoflop.png 0010_lr_ve_olcut.png
tepe GPU belleği: 2.33 GiB; toplam süre 376 s
```

**Çıktıyı oku.** Bölüm numaraları çıktıdakilerle aynıdır.

- **Bölüm 1:** `nn.Linear(64, 48)` için ileri 196 608, geri 393 216 FLOP; toplam parametre başına ve örnek başına 6,0 (Örnek 1). Altı modelde ileri sayım token·(2*N* + 4*MTd* + 2*dV*) formülüyle *tam* eşittir. Tüm modelin geri/ileri oranı 2,05-2,18'dir: matris çarpımları tam 2,0; dikkat (`scaled_dot_product_attention`) 2,5 sayılır. Toplam sayım 6*N*'den büyüktür: *d* = 64 için 1,943 katı, *d* = 384 için 1,139 katı. Dikkat/matris oranı *d* = 64'te 0,666, *d* = 384'te 0,111. Yani 6*ND* küçük modelde hesabı yaklaşık iki kat hafife alır; model büyüdükçe doğrulaşır.
- **Bölüm 2:** 18 189 `.py` dosyası; eğitim 60 000 000 bayt (3313 dosya), doğrulama 524 289 bayt (21 dosya). Eğitimde 234 374 pencere var; en uzun koşu 3200 adım × 64 = 204 800 pencere ister: yeterli. Tek-bayt (unigram) tahmin doğrulamada 3,2309 nat/bayt verir; düzgün tahmin ln 256 = 5,5452. Modellerin kaybı 3,2309'un altına inmelidir; inmezse model bayt sıklığından fazlasını öğrenmemiştir. Toplam parametre/*N*: *T*0 1,338; S0 1,170; S5 1,010. Gömme payı küçük modelde büyüktür.
- **Bölüm 3:** 100 adımlık öğrenme oranı taraması. S0 (*d* = 64): kayıp *η* arttıkça sürekli iner (3,4523'ten 2,4539'a); en iyi, ızgaranın ucu olan 8×10⁻³. S2 (*d* = 128): en iyi 2×10⁻³ (2,2658; parabolle 1,61×10⁻³); 4×10⁻³'te 2,7745'e çıkar. S4 (*d* = 256): en iyi 10⁻³ (2,0915; parabolle 8,36×10⁻⁴); 2×10⁻³'te 2,5469. Yani en iyi *η* genişlikle küçülür ve eşiğin üstünde kayıp aniden bozulur. Kural: ln *η* = 1,7886 − 1,6291 ln *d*. Verdiği değerler: *d* = 64 için 6,83×10⁻³, 96: 3,53×10⁻³, 128: 2,21×10⁻³, 192: 1,14×10⁻³, 256: 7,14×10⁻⁴; *d* = 384 için kural 3,7×10⁻⁴ verirdi, alt sınır 5×10⁻⁴'e kırpıldı. Üç noktaya uydurulan bir kuraldır, kanıt değil.
- **Bölüm 4:** *D*₀ = 400×16 384 = 6 553 600 token. Doğrulama kayıpları (iki tohum): S0 1,7560 ve 1,6817; S1 1,5345 ve 1,5562; S2 1,3851 ve 1,3738; S3 1,2920 ve 1,3055; S4 1,2446 ve 1,2552; S5 1,1917 ve 1,1986. Hız 1458 bin token/s'den (S0) 331 bin token/s'ye (S5) iner.
- **Bölüm 5:** tohum ortalaması: 1,7188; 1,5454; 1,3794; 1,2988; 1,2499; 1,1951. Tohum standart sapması S0'da 0,0525, S5'te 0,0048 (ortalama 0,0163). Log-log eğim S0..S4 için −0,0846 (*R*² = 0,9753); ama yerel eğimler sabit değil: −0,0875, −0,1314, −0,0583, −0,0506, −0,0552. Eğri log-log'da düz değil. **S5'i S0..S4'ten tahmin.** Saf kuvvet yasası *α* = 0,0846: tahmin 1,1440; ölçüm 1,1951 ± 0,0048; hata −0,0512 (%−4,28). Ofsetli (*c* = 0,9832, *α* = 0,2703): tahmin 1,1920; hata −0,0031 (%−0,26), ölçümün standart sapmasının 0,65 katı. **S4'ü S0..S3'ten tahmin.** Saf: 1,1953 (%−4,36); ofsetli (*c* = 0,7602): 1,2182, hata −0,0317 (%−2,53), standart sapmanın 4,2 katı. Ofset tahmini iyileştirir ama iki holdout'tan yalnız biri sapma içinde.
- **Bölüm 6:** 15 IsoFLOP koşusu, 10 194 adım, 167,0 milyon token. Gerçek 6*ND* hedeften en çok %0,6 uzakta (3,019×10¹² ve 3×10¹²). En düşük ölçülen kayıp: *C* = 3×10¹² için T1 (*N* = 55 296, 1,5999); 10¹³ için S0 (98 432, 1,3941; T1 1,3999 ile başa baş); 3×10¹³ için S1 (331 776, 1,2444). Her hesapta en iyi *N* büyür, *D*/*N* düşer. Parabol uydurması: *C* = 3×10¹² için *N*\* = 314 (aralığın çok altı; anlamsız); 10¹³ için 33 878 (aralığın dışı); 3×10¹³ için 222 382 (aralıkta; *D*\* = 22,48 milyon, *D*\*/*N*\* = 101, *L*(*N*\*) = 1,2107, ölçülen en düşük 1,2444). Vadi ln *N*'de simetrik değil: büyük *N* tarafı (az token) çok dik, küçük *N* tarafı yassıdır; parabol bu asimetriyi taşıyamaz. Bu yüzden iki hesapta parabol güvenilmez.
- **Bölüm 7:** 25 noktaya yüzey uydurması: *E* = 0,0001 (alt sınırda), *A* = 10,79, *α* = 0,2250, *B* = 646,2, *β* = 0,4180. Göreli hata ortalama %3,47, en büyük %12,85. *E*'nin sınırda çıkması, veri aralığının metin entropisini belirleyemediğini gösterir. **S5 tahmini** (uydurmada yok): 1,1976; ölçüm 1,1951; hata +0,0024 (%0,20). Kapalı çözüm (*G* = 0,0007, *a* = 0,6501, *b* = 0,3499): *C* = 3×10¹² için *N*\* = 26 466; 10¹³ için 57 890; 3×10¹³ için 118 242; sayısal tarama aynı değerleri verir (26 467; 57 889; 118 243). Optimumda `αAN^(−α)` ve `βBD^(−β)` beş basamağa kadar eşit (0,24549; 0,20585; 0,17529). *C* 10 kat artınca *N*\* 4,468 kat (10ᵃ), *D*\* 2,238 kat (10ᵇ) artar; çarpım 10,000. *D*\*/*N*\*: 714, 497, 358 bayt/parametre. Chinchilla'nın 20 token/parametresi bayt cinsinden ortalama 80 bayt/parametre eder (BPE tokenı yaklaşık 4 bayt kabul edilirse; bu bir varsayımdır, ölçmedik). Bizim sayılar 4-9 kat daha veri-ağırlıklıdır. Küçük model ve kısa koşuda yüzey çok farklı üsler verir; sayıyı genelleme.
- **Bölüm 8:** Örnek 3 ve 4'ün her sayısı aynen çıkar. Tablo 3'te 6*ND*, FLOP sütununa 8 satırda %0,9 içinde uyar; tek istisna 67 milyar satırıdır (oran 1,047): tablo 5,76×10²³ yazar, 6*ND* 6,03×10²³ verir; makalenin sayımı (Ek F) 6*ND*'den biraz farklıdır. *D*/*N* 20,0'dan 22,4'e çıkar. Gopher için *L̂* = 1,9933, Chinchilla için 1,9366; GPT-3 için 2,0023.
- **Bölüm 9:** `L^⋆ = 1,94`: *Q* = 0 için *N* = 28,8 milyar, *D*/*N* = 90,5; *Q* = 10¹³ için *N* = 15,0 milyar, *D*/*N* = 391, toplam maliyet Q=0 çiftinin 0,81 katı; *Q* = 10¹⁵ için *N* = 5,44 milyar, *D*/*N* = 16 391, maliyet 0,237 katı. Kontrol: *Q* = 0 çiftinin *L̂*'si 1,9400.
- **Bölüm 10:** aynı başlangıç, aynı veri sırası. S0 (*D*/*N* = 66,6): 1200 adımlık çizelgenin 400. adımında kayıp 1,5968; 400 adımlık çizelgenin sonunda 1,7560. Fark −0,1592. S1 (*D*/*N* = 19,8): 1,4398 ve 1,5345; fark −0,0947. **Sonuç, Chinchilla'nın savunduğunun tersi:** ortadaki kayıp daha *düşük*. Uzun çizelgenin sonu ise çok daha iyi (1,3662 ve 1,1963). Açıklama: bu kısa koşularda kayıp hâlâ dik düşüyor (S0'da 400 adımdan 1200'e 1,60'dan 1,37'ye). Yüksek öğrenme oranı daha çok ilerleme sağlar; sönümün kazancı eğri yatayken büyüktür. Chinchilla'nın savı çok daha büyük modeller ve çok daha uzun koşular içindir; bu ölçekte ve bu kısa süreyle tekrarlanmadı. Nedenini ayrıca denemedik.
- **Bölüm 11:** S0'dan S5'e kayıp ×0,679 düşer; tek token doğruluğu 0,5439'dan 0,6717'ye (×1,235). *k* = 4 başarısı 0,2092'den 0,3159'a (×1,51); *k* = 8 başarısı 0,0946'dan 0,1555'e (×1,64). Bağımsızlık varsayımı *p*⁸ 0,0077'den 0,0415'e (×5,4) çıkacağını söylerdi. Ölçülen *k* = 8 başarısı *p*⁸'in yaklaşık 4 (S5) ile 12 (S0) katıdır ve daha düz yükselir. Neden: kodda baytlar bağımsız değil; uzun öngörülebilir diziler (`self.`, girinti, anahtar sözcük) tek bir "doğru" bayt dizisi gibi çalışır. Bu veride keskin bir eşik çıkmadı; ölçüt seçimi tek başına eşik üretmedi.

![Sabit token bütçesinde kayıp ve model boyutu, kuvvet yasası uydurmaları](gorsel/k2-sek-03.png)

*Şekil 3. Sol: sabit *D*₀ = 6,55 milyon token'da doğrulama kaybı (iki tohum, hata çubuğu standart sapma). Mavi: uydurmada kullanılan S0..S4; kırmızı: S5 (uydurmada yok). Gri kesikli çizgi saf kuvvet yasası, yeşil çizgi ofsetli yasa; çarpılar S5 için tahminlerdir (gri 1,1440, yeşil 1,1920). Sağ: yeşil eğrinin ofseti (*c* = 0,983) çıkarılınca kalan *L* − *c* log-log'da yaklaşık doğrudur; yerel eğimler hâlâ oynar.*

![IsoFLOP eğrileri ve uydurulan yüzeyden en iyi model boyutu ve veri](gorsel/k2-sek-04.png)

*Şekil 4. Sol: üç hesap düzeyinde (*C* = 3×10¹², 10¹³, 3×10¹³) ölçülen kayıp. Eğriler parabol uydurmasıdır; yıldızlar parabolün tabanıdır. Yalnız 3×10¹³ düzeyinde taban ölçülen aralığın içindedir; 3×10¹²'de yıldız grafiğin dışına (*N*\* = 314) düşer. Sağ: *N*\*(*C*) (mavi) ve *D*\*(*C*) (kırmızı) uydurulan yüzeyden kapalı çözümle; yıldızlar parabol sonuçlarıdır. Parabol yıldızları kapalı çözümle uyuşmaz: biri aralığın çok altında (*N*\* = 314), ikisi çizgiden 1,7-1,9 kat uzaktadır.*

![Öğrenme oranı taraması, ölçüt karşılaştırması ve çizelge uzunluğu](gorsel/k2-sek-05.png)

*Şekil 5. Sol: 100 adımda öğrenme oranına göre doğrulama kaybı; en iyi öğrenme oranı *d* = 64'ten *d* = 256'ya inerken küçülür. Orta: aynı modellerde üç başarı ölçütü (tek token, 4 ardışık, 8 ardışık bayt); hiçbirinde keskin eşik yok. Sağ: aynı adım sayısında uzun çizelgenin ortası (turuncu) ve kısa çizelgenin sonu (yeşil); beklenenin tersine turuncu daha düşük (eksen 1,3'ten başlar).*

### Sık yapılan hatalar

**Hata 1: N'yi her yerde "toplam parametre" saymak.** Belirti: küçük modellerde eğri bükülür, uydurulan *α* kayar. Neden: gömme ve çıkış başı *Vd* parametresi küçük modelde büyük paydır (Bölüm 2: *T*0'da toplam/*N* = 1,338; S5'te 1,010) ve hesap 2*N*'e giren bir parametre değildir. Düzeltme: Kaplan gibi gömmesiz matris parametresini say; hangi tanımı kullandığını yaz. Ölçüm olarak her boyut için hem toplam hem *N* yazdır.

**Hata 2: 6ND'yi küçük modelde ve uzun bağlamda gerçek hesap sanmak.** Belirti: ölçülen FLOP 6*ND*'nin çok üstünde. Neden: 6*N* dikkat terimini (4*MTd*) ve çıkış başını (2*dV*) saymaz. Bölüm 1'de *d* = 64 için gerçek sayım 6*N*'in 1,943 katıdır. Düzeltme: boyut ve bağlam için sayaçla oranı ölç (`FlopCounterMode`); oran 1,1'in üstündeyse plan terimi ekle. Uzun bağlamda *T*/(6*d*) büyür (Kendin yap 3).

**Hata 3: Bütün boyutlarda tek öğrenme oranı.** Belirti: büyük model beklenenden kötü, kuvvet yasası eğri. Neden: en iyi öğrenme oranı genişlikle küçülür. Bölüm 3'te S0 için 10⁻³ kaybı 2,8634'e çıkarır (en iyiden +0,41 nat); S4 için 2×10⁻³ kaybı 2,5469'a çıkarır (en iyiden +0,46). Düzeltme: her boyutta tara ya da en az üç boyutta tarayıp bir kural uydur; *μ*P bu işi büyük ölçüde ortadan kaldırmayı amaçlar (Ders 0011). Kural da bir uydurmadır: uç boyutta (*d* = 384) kırpıldı.

**Hata 4: Saf kuvvet yasasıyla uzatma yapmak, ofseti unutmak.** Belirti: tahmin hep fazla iyimser. Neden: sabit *D*'de veri terimi `B/D^β` bir taban koyar; saf yasa bu tabanı görmez. Bölüm 5'te S5 tahmini saf yasayla %−4,28 hatalıdır (ölçüm standart sapmasının 11 katı), ofsetli yasayla %−0,26. Ama ofset iki holdout'tan yalnız birinde yetti (S4: −0,0317, standart sapmanın 4,2 katı). Düzeltme: ofsetli biçimi kullan; tek holdout'a güvenme; en az iki boyutu sırayla sakla.

**Hata 5: Parabolü vadinin tek yanına uydurmak.** Belirti: *N*\* aralığın çok dışına fırlar. Neden: parabol ln *N*'de simetriktir; ölçülen vadi asimetriktir. Bölüm 6'da *C* = 3×10¹² için *N*\* = 314, 10¹³ için 33 878 çıktı; kapalı çözüm 26 466 ve 57 890 verdi. Düzeltme: minimumun iki yanında en az ikişer nokta koy; *N*\* aralığın dışındaysa sonucu kullanma; parabol yerine yüzey uydurmasıyla çapraz kontrol et.

**Hata 6: Çizelge sonucunu rejimi sormadan taşımak.** Belirti: "ara kayıp kötümserdir" savı bir makaleden alınır, kendi koşuda ters çıkar. Neden: kosinüs sönümünün kazancı eğri yataylaşınca büyür; kısa, dik düşen koşuda yüksek öğrenme oranı kazandırır. Bölüm 10'da ara kayıp son kayıptan 0,16 (S0) ve 0,09 (S1) nat *düşük* çıktı. Düzeltme: hesap bütçeni harcamadan önce kendi rejiminde iki koşuyla ölç; çizelge uzunluğunu *D*'ye eşitlemek yine de ara kayıpların başka bir koşunun sonu sayılmasını önler.

**Hata 7: Veri yetmediğinde sessiz bozulma.** Belirti: uzun koşunun sonunda kayıp nan olur ya da çok kısa yazılan bir dilim boş batch döndürür. Neden: koşular yerine koymadan çekilir; bu derste ilk taslak 40 milyon baytla (156 249 pencere) 3100 adım × 64 = 198 400 pencere isteyen bir koşu içeriyordu. Dilim 2441. adımda kısalır, sonraki adımlar boş batch alır. Bu, koşu IsoFLOP bölümüne gelmeden fark edilip durduruldu. Düzeltme: `egit` içinde `assert len(sira) == adim * B`; eğitim verisi 60 milyon bayta çıkarıldı. Sonuç dosyasındaki hiçbir sayı o taslaktan değildir.

**Hata 8: İki tohumun standart sapmasına güvenmek.** Belirti: hata çubuğu bir boyutta 0,05, ötekinde 0,005. Neden: *σ̂* = |*x*₁ − *x*₂|/√2 iki noktadan tahmindir; Bölüm 5'te S0 için 0,0525, S5 için 0,0048 çıktı. Düzeltme: üç ya da beş tohum; olmuyorsa "iki tohum, yalnız kaba fikir" diye yaz. Chinchilla bootstrap kullanır (verinin %80'i, 100 kez).

**Hata 9: "20 token/parametre"yi her ölçek ve her token türü için kural saymak.** Belirti: bayt düzeyinde ya da küçük ölçekte yanlış model boyutu. Neden: 20, Chinchilla'nın Yaklaşım 1 ve 2'sinin ölçtüğü bir sayıdır (Tablo 3: 20,0-22,4); denklem (10) sabitleri *C* = 10²¹'de 50 verir (Örnek 3); bizim bayt düzeyindeki yüzeyimiz 358-714 bayt/parametre verdi (Bölüm 7). Düzeltme: sayıyı kendi veri, token ve ölçeğinde ölç.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Bir model *N* = 7×10⁹ matris parametresiyle *D* = 2×10¹² token görüyor. *C* ≈ 6*ND* ile eğitim hesabı nedir?

a) 1,4×10²² FLOP

b) 8,4×10²² FLOP

c) 2,8×10²² FLOP

d) 5,6×10²² FLOP

**Soru 2.** Hesap bütçesi 100 kat artıyor. Kaplan'ın `N_opt ∝ C^(0,73)` ve Chinchilla'nın `N_opt ∝ C^(0,5)` kuralları en iyi model boyutunu sırasıyla kaç kat büyütür?

a) Chinchilla 10 kat, Kaplan yaklaşık 28,8 kat

b) Chinchilla 50 kat, Kaplan 73 kat

c) Chinchilla yaklaşık 28,8 kat, Kaplan 10 kat

d) İkisi de 100 kat (*N* hesapla orantılı)

**Soru 3.** Sabit *C* = 6*ND* altında `L̂ = E + AN^(−α) + BD^(−β)`'yi en küçük yapan noktada hangi eşitlik tutar?

a) `AN^(−α) = BD^(−β)`

b) `αN^(−α) = βD^(−β)`

c) `αAN^(−α) = βBD^(−β)`

d) `N^(−α) = D^(−β)`

**Soru 4.** Çıkarım maliyeti dahil: *J* = 6*ND* + 2*NQ*, kayıp sabit. En iyi noktada `αAN^(−α)/βBD^(−β) = 1 + Q/3D`. *D* = 3×10¹² ve *Q* = 6×10¹² ise sol taraf kaçtır?

a) 3,00

b) 1,67

c) 0,67

d) 2,00

**Soru 5.** Bir modelin sonraki token'ı doğru bilme olasılığı *p* = 0,8. Ardışık 5 token'ı birden doğru bilme oranı (bağımsız sayılırsa) nedir?

a) 0,800

b) 0,672

c) 0,160

d) 0,328

### Kendin yap

1. **İki noktadan kuvvet yasası.** Bir ölçekleme deneyinde (*N*, *L*) = (10⁶, 3,0) ve (10⁷, 2,4) ölçüldü. (a) `L = (N_c/N)^α` için *α* ve `N_c`'yi bul. (b) *N* = 10⁸ ve 10⁹ için *L*'yi tahmin et. (c) Taban *c* = 1,0 olan ofsetli biçim `L = c + (N_c/N)^α` aynı iki noktaya uydurulsa *N* = 10⁸ tahmini ne olur? **Cevap:**  (a) Bir basamakta oran `2,4/3,0 = 0,8 = 10^(−α)`; *α* = −log₁₀ 0,8 = 0,0969. `N_c`: `3,0 = (N_c/10^6)^(0,0969)` ⇒ `N_c = 10^6·3^(1/0,0969) = 10^6·3^(10,32) = 8,38×10^10`. (b) Her basamakta ×0,8: *L*(10⁸) = 2,4·0,8 = 1,92; *L*(10⁹) = 1,536. (c) *L* − *c* = 2,0 ve 1,4: oran `0,7 = 10^(−α)`; *α* = 0,1549. *L*(10⁸) = 1,0 + 1,4·0,7 = 1,98. Tahmin 1,92'den 1,98'e çıkar; fark 0,06 nat. Tahmin tabana ve biçime duyarlıdır; bu yüzden uzatmayı bir holdout boyutuyla denetle.
2. ***C* = 10²³ FLOP.** Chinchilla denklem (10) sabitleriyle (*E* = 1,69, *A* = 406,4, *B* = 410,7, *α* = 0,34, *β* = 0,28) *N*\*, *D*\* ve *L̂*\*'ı bul. Sonucu "20 token/parametre" kuralıyla karşılaştır. **Cevap:**  *G* = 1,344711 (Örnek 3). ln(*C*/6) = ln(1,6667×10²²) = 51,1677. *a* ln(*C*/6) = 0,451613·51,1677 = 23,1080; `e^(23,1080) = 1,0857×10^10`. *N*\* = 1,344711·1,0857×10¹⁰ = 1,460×10¹⁰ (14,6 milyar). *D*\* = 10²³/(6·1,460×10¹⁰) = 1,142×10¹² (1,14 trilyon). *D*\*/*N*\* = 78,2. *L̂*\* = 2,0050. "20 kuralı": *N* = √(10²³/120) = 2,887×10¹⁰, *D* = 5,77×10¹¹. Denklem (10) sabitleri daha küçük model ve daha çok token ister; oran *C* ile 40'tan 78'e yükselir (10²⁰: 40,1; 10²²: 62,6; 10²³: 78,2). Üç yaklaşım aynı optimumu vermez. Bu fark Matematik 4, Adım 7'deki `(C/6)^((α−β)/(α+β))` çarpanından gelir.
3. **Dikkat terimi ne zaman baskın olur?** *N* ≈ 12*Md*² ve ileri geçişte dikkat terimi 4*MTd*. (a) Oran 4*MTd*/(2*N*)'yi *T*/*d* ile yaz. (b) *d* = 4096 için *T* = 4096 ve *T* = 131 072 oranlarını hesapla. (c) Bu oran 1'i aştığında *C* ≈ 6*ND* neyi hafife alır? **Cevap:**  (a) 4*MTd*/2·12*Md*² = *T*/6*d*. (b) *T* = 4096: 4096/(6·4096) = 0,167. *T* = 131 072: 131 072/(6·4096) = 5,33. (c) *T* = 131 072 iken ileri geçişin hesabı 2*N*'in 1 + 5,33 = 6,3 katıdır. Geri geçişin dikkat kısmı da benzer büyürse (oran 2 sayılırsa) toplam 6*N*(1 + *T*/6*d*) olur: 6*ND* hesabı yaklaşık 6,3 kat hafife alır. Uzun bağlamda hesap bütçesi planı 6*ND* ile yapılmaz; *C* ≈ 6*ND* + 12 *M* *T* *d* *D* gibi bağlam terimi eklenir (Ders 0014 dikkat maliyetini ayrıntılandırır). Kod bölüm 1'de sayaç dikkatin geri/ileri oranını 2,5 bulur; 12*MTd* yerine 14*MTd* gerekir.

**Medium yazısı fikri.** Başlık: "Önce küçük, sonra büyük: bir ölçekleme yasasıyla bir sonraki modelin kaybını tahmin etmek". Üç şekil: (1) Şekil 1 gibi 6*ND* muhasebesi; (2) Şekil 3 gibi boyut yasası grafiği (uydurma ve tahmin edilen nokta); (3) Şekil 2 gibi IsoFLOP vadileri. Sonuç cümlesi: ölçekle tahmin et, sonra ölç; tahmin tutmuyorsa nedenini ara.

## Konu 3: Ön eğitimde kararlılık

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 (Aşama 3, Ders 0019): Gradyan normu ‖*g*‖₂ = 4 ve kırpma eşiği *τ* = 1. Kırpmadan sonra gradyanın normu ve yönü ne olur? Hangi çarpan uygulanır?

**Soru 2.** Soru 2 (Aşama 3, Ders 0026): Parametre normu ‖*θ*‖ = 100 ve bir adımda parametrenin değişimi ‖Δ*θ*‖ = 0,1. Güncelleme/ağırlık oranı kaç? Bu sayı neyi ölçer?

**Soru 3.** Soru 3 (Aşama 3, Ders 0027): bfloat16'da kaç bit anlam (mantis) vardır? 1 + 0,003 bfloat16'da kaça eşittir?

### Neden gerekli

Büyük bir ön eğitim koşusu haftalarca sürer. Kayıp bir noktada aniden yükselir (sıçrama, *loss spike*) ya da sessizce bozulur. Her iki durumda son kontrol noktasına dönmek, saatlerce hesabı çöpe atmak demektir. Kararlılık bu yüzden bir "ince ayar" konusu değil, bütçe konusudur.

- **Büyük modelin sorunu küçük modelde de üretilir.** "Small-scale proxies" makalesi iki bilinen kararsızlığı (dikkat logit büyümesi ve çıkış logit'inin kayması) küçük modellerde yüksek öğrenme oranıyla yeniden üretir ve büyük ölçekte kullanılan çareler (QK-norm, z-kaybı) küçükte de işe yarar (2309.14322, Özet ve §1). Bu derste aynısını 11 milyon parametrede yaparız.
- **İlk belirti kayıp değildir.** ViT-22B'de 8 milyar parametreli modelde dikkat logit'leri 50 000'in üstüne çıktı; dikkat ağırlıkları neredeyse tek-sıcak oldu ve kayıp ancak sonra bozuldu (2302.05442, Ek B). Kaydedilen istatistikler önceden uyarır.
- **Çare tek değil; hangisinin neye iyi geldiğini bilmek gerekir.** QK-norm dikkati, z-kaybı çıkış logit'ini, *ε* ve *β*₂ eniyileyiciyi, çizelge ve batch boyutu ise adım büyüklüğünü ele alır. Hangisini ne zaman kullanacağını, belirtiyi önce ölçerek seçersin.

Gösterim (Aşama 3 sözlüğü ile uyumlu): *L* kayıp, *M* blok sayısı, *η* öğrenme oranı, *β*₁, *β*₂, *ε* Adam sabitleri, *B* batch'teki dizi sayısı (bu derste formüllerde *B* dizi sayısıdır; Ders 0010'daki token sayısı değil). Dikkat logit'i *s*ᵢⱼ, çıkış logit'i *z* ∈ ℝⱽ, `Z = Σ_j e^(z_j)`, *p* = softmax(*z*), *y* tek-sıcak hedef, *d*ₕ başlık boyutu. Kayıp *L* ile kritik batch'in ln terimi karışmasın diye "kayıp" her zaman çapraz entropidir (CE).

### Sezgi

**Dikkat logit'i ağırlıkların ikinci kuvvetidir.** *s*ᵢⱼ = ⟨*q*ᵢ, *k*ⱼ⟩/√(*d*ₕ) ve `q = xW_Q`, `k = xW_K`. `W_Q` ve `W_K` ikisi birden *a* kat büyürse *s*, *a*² kat büyür. Softmax bu büyümeyi bir keskinleşme olarak görür: bir anahtar bütün ağırlığı alır, entropi sıfıra iner, softmax'ın Jacobian'ı da sıfıra iner. Gradyan o noktadan sonra `W_Q, W_K`'yı geri döndürecek sinyal taşımaz. Şekil 2 sol panel: aynı 64 skor, ölçek ×10 olunca entropi 3,51'den 0,004'e iner.

**QK-norm logit'in yarıçapını keser.** *q* ve *k* başlık boyutu üzerinde normalize edilirse uzunlukları sabit olur; logit yalnız yönlere ve öğrenilen kazanca bağlıdır. Ağırlıklar ne kadar büyürse büyüsün |*s*| ≤ *g*²√(*d*ₕ) kalır (Matematik 3). Şekil 1.

![QK-norm: q ve k için RMSNorm, ardından RoPE, logit ve softmax](gorsel/k3-sek-01.png)

*Şekil 1. QK-norm'lu dikkat. *q* ve *k* başlık boyutu üzerinde RMSNorm'dan geçer (ViT-22B: LayerNorm; 2302.05442 §2), ardından RoPE uygulanır, logit hesaplanır. Yeşil kutular eklenen işlemdir: başlık başına 2*d*ₕ kazanç parametresi, yani bu modelde 6·2·64 = 768.*

**Çıkış logit'inin kayma serbestliği.** Çapraz entropi logit vektörüne sabit eklenince değişmez: *CE*(*z* + *c***1**) = *CE*(*z*). Yani ln *Z* kayabilir ve kayıp bunu görmez. Logit'ler ±100 ve üstüne çıkarsa bfloat16 ile ancak kaba gösterilir (64-128 arasında adım 0,5; 128-256 arasında 1). z-kaybı `λ_z ln^2 Z` bu serbestliği bağlar: ln *Z*'yi sıfıra çeker. Yumuşak kesme (soft-cap) ise logit'leri doğrudan ±*c* içine sıkıştırır. Şekil 2 sağ panel.

![Sol: skor ölçeğine göre dikkat entropisi; sağ: yumuşak kesme eğrisi](gorsel/k3-sek-02.png)

*Şekil 2. Sol: 64 anahtarlı bir dikkat satırında skor ölçeği *s* büyürken entropi (u ∼ 𝒩(0,1), skorlar *s* *u*; kod bölüm 5). *s* = 0'da entropi ln 64 = 4,159; *s* = 10'da 0,004. Sağ: yumuşak kesme *c* tanh(*z*/*c*), *c* = 30 (turuncu), özdeşlik (gri kesikli). |*z*| küçükken fark yok, büyük *z* için çıkış ±30'da doyar.*

**Adam: eski *v* ve çok küçük gradyan.** Adam adımı *m̂*/(√(*v̂*) + *ε*)'dur. İki tuzak vardır. (1) Gradyan aniden büyürse *v* (gradyan karesinin üstel ortalaması) eski, küçük değerde kalır ve adım olması gerekenden büyük çıkar; *β*₂ büyükse bu etki daha uzun sürer. (2) Gradyanlar *ε* mertebesine inerse payda *ε* tarafından domine edilir ve adım küçülür; parametre öğrenmez.

**Batch: hız ile hesap arasında bir diz.** Küçük batch'te gradyan gürültülüdür; adımlar ucuz ama çok gerekir. Büyük batch'te adım sayısı daha fazla azalmaz, ama her adım pahalıdır. Aradaki dönüm noktasına kritik batch boyutu denir (Matematik 7).

**WSD: sönüm dalı.** Kosinüs çizelgesi toplam adım sayısına bağlıdır; koşunun ortasında "bundan sonra sönümle" diyemezsin. WSD çizelgesi (warmup-stable-decay) ısınma, uzun bir sabit plato ve kısa bir sönümden oluşur; platodan istediğin an sönüme geçebilirsin (Matematik 8).

### Matematik: adım adım

Kaynak göstergeleri: QK-norm = 2302.05442 (ViT-22B; § bölüm); Small-scale proxies = 2309.14322 (§ bölüm, Şekil); Kaplan = 2001.08361 ((denklem)); GPT-3 = 2005.14165 (Ek B); µP = 2203.03466. "Kod bölüm N" çıktıdaki N. bölümdür. İndirilmeyen kaynaklar (PaLM, Switch Transformer, MiniCPM, McCandlish ve ark. 2018) adla anılır; ilgili türetmeler bu derste yapılır ve kodla sınanır.

#### 1. Belirtiler ve kaydedilecek istatistikler (kod bölüm 11)

Kararsızlığı kayıptan önce gösteren altı sayı. Hepsi her adımda, ucuz hesaplanır.

- **Gradyan normu** (kırpma öncesi): `‖g‖_2 = (Σ_p‖g_p‖_2^2)^(1/2)`. Ani sıçrama, bir adımın bozuk olduğunu söyler.
- **Güncelleme/ağırlık oranı**: *r*ₜ = ‖*θ*ₜ − *θ*ₜ₋₁‖₂/‖*θ*ₜ₋₁‖₂. Adam'da her koordinatın adımı *η* *m̂*/(√(*v̂*) + *ε*) ve |m̂/√(v̂)| ≲ 1 olduğundan (gradyan aniden büyürse 1'i aşar; Matematik 6, Adım 2) ‖Δθ‖ ≲ η√N ve rₜ ≲ η / rms(θ), rms(*θ*) = ‖*θ*‖/√*N*. İlk adımda Adam'ın düzeltilmiş adımı tam ±*η*'dır; sonraki adımlarda gradyan gürültülü olduğundan oran sınırın altında kalır.
- **En büyük dikkat logit'i**: `sᵐᵃˣ = max_(katman, başlık, j ≤ i) s_(ij)`, *s*ᵢⱼ = ⟨*q*ᵢ, *k*ⱼ⟩/√(*d*ₕ) (maske uygulandıktan sonra). Makale bunu 0. katmanda raporlar; biz en kötü katmanı alırız (2309.14322 Şekil 2).
- **Dikkat entropisi**: `H_i = −Σ_(j≤i) p_ij ln p_ij`. Düzgün dağılımda *i*. sorgu için ln *i*; *T* = 256 için ortalama (1/*T*) Σₜ₌₁ᵀ ln *t* = 4,560 nat. Ortalamaya ek olarak *başlık başına ortalamanın en küçüğünü* kaydederiz: tek bir başlığın çöküşü ortalamada kaybolur.
- **Çıkış logit büyüklüğü**: `max_(b,t,v)|z|` ve ln *Z* ortalaması. Kayma serbestliği (Sezgi) ln *Z*'de görünür.
- **Kayıp sıçraması**: *L*ₜ ile önceki 20 adımın medyanının farkı. Kod bölüm 11 bu farkın 0,3 natı aştığı adımları sayar.

Bu altı sayının hiçbiri kayıp eğrisinde kendiliğinden görünmez; QK-norm'suz koşuda *s*ᵐᵃˣ yüzlerce, binlerce olurken kayıp "düşmeye devam eder" (kod bölüm 11 tablo).

#### 2. Dikkat logit büyümesi ve entropi çöküşü (2309.14322 §3.1.1; 2302.05442 Ek B; kod bölüm 5)

**Adım 1. Softmax Jacobian'ı.** `p_j = e^(s_j)/Σ_l e^(s_l)` için `ln p_j = s_j − ln Σ_l e^(s_l)`; *s*ₗ'ye göre türev *δ*ⱼₗ − *p*ₗ. Yani

![Formül: \frac{\partial p_j}{\partial s_l} = p_j(\delta_{jl} - p_l) .](gorsel/k3-form-01.png)

**Adım 2. Doygunlukta gradyan yok olur.** Çıktı *o* = Σⱼ *p*ⱼ*v*ⱼ ve *u*ⱼ = ⟨∂*L*/∂*o*, *v*ⱼ⟩ olsun. Zincir kuralı:

![Formül: \frac{\partial L}{\partial s_l} = \sum_j u_j\,p_j(\delta_{jl} - p_l) = p_l\Big(u_l - \sum_j p_j u_j\Big) .](gorsel/k3-form-02.png)

`p = e_(j*)` (tek-sıcak) ise *l* = *j*\* için `1·(u_(j*) − u_(j*)) = 0`; *l* ≠ *j*\* için *p*ₗ = 0. Bütün türevler sıfırdır: skorlar ne kadar yanlış olursa olsun geri yayılım `W_Q, W_K`'ya sinyal taşımaz. Bu, "entropi çöküşü"nün (2309.14322 §3.1.1: dikkat ağırlıkları tek-sıcağa çöker; 2302.05442 §2: "neredeyse tek-sıcak, sıfıra yakın entropi") matematiğidir.

**Adım 3. Entropi ölçekle tek yönlü azalır.** Skorlar *s* = *αu*, *α* > 0 olsun; `ln Z(α) = ln Σ_j e^(αu_j)` ve *p* = softmax(*αu*). Bilinen özdeşlik: (*d*/*dα*) ln *Z* = 𝔼ₚ[*u*]. Entropi *H* = ln *Z* − *α* 𝔼ₚ[*u*] olduğundan

![Formül: \frac{dH}{d\alpha} = \mathbb{E}_p[u] - \mathbb{E}_p[u] - \alpha\,\frac{d\,\mathbb{E}_p[u]}{d\alpha} = -\alpha\,\mathrm{Var}_p(u) ,](gorsel/k3-form-03.png)

çünkü (*d*/*dα*)𝔼ₚ[*u*] = (*d*²/*dα*²) ln *Z* = Varₚ(*u*). Varyans pozitif olduğu sürece entropi *α* ile *kesin* azalır. Kod bölüm 5, bu eşitliği sonlu farkla sınar.

**Adım 4. Logit neden büyür?** *s* = *q*·*k*/√(*d*ₕ) ve `q = xW_Q`, `k = xW_K`: ağırlıklar *a* katına çıkarsa *s* *a*² katına çıkar. 2309.14322 §3.1.1 bunu bir hipotez olarak söyler ("attention logits'in parametre normlarına ikinci dereceden bağımlılığı") ve Ek Şekil E.1'de büyümenin *q* ve *k* normlarından geldiğini, hizalanmadan gelmediğini gösterir. ViT-22B'de logit'ler 50 000'i aşar (2302.05442 Ek B).

**Adım 5. Sayısal sonuç.** bfloat16'da `2^(11) ≤ |s| < 2^(12)` aralığında ardışık iki sayı arası 2¹¹·2⁻⁷ = 16'dır. Kod bölüm 11'de QK-norm'suz *η* = 10⁻² koşusunun *s*ᵐᵃˣ değeri (2288) bu aralığa girer: logit'ler 16'lık basamaklarla gösterilir. Kod bölüm 13'te *β*₂ = 0,999 koşusu (7744) `2^(12) ≤ |s| < 2^(13)` aralığına çıkar ve basamak 2¹²·2⁻⁷ = 32 olur. İki durumda da softmax girdisinin ince yapısı kaybolur.

#### 3. QK-norm (2302.05442 §2; kod bölüm 4 ve 11)

**Adım 1. Tanım.** ViT-22B dikkati `softmax[(1/√d) LN(XW^Q) LN(XW^K)^T]` olarak yazar. Biz Ders 0007'nin RMSNorm'ını başlık boyutu *d*ₕ üzerinde kullanırız: *q̂* = *g*⊙*q*/rms(*q*), rms(*q*) = √(‖*q*‖²/*d*ₕ + *ε*ₙ). RMSNorm, LayerNorm'dan ortalama çıkarmayı atar; sınır aşağıda aynı çıkar. Sıra: önce norm, sonra RoPE.

**Adım 2. Sınır.** *q̃* = *q*/rms(*q*) için ‖*q̃*‖² = *d*ₕ‖*q*‖²/(‖*q*‖² + *d*ₕ*ε*ₙ) ≤ *d*ₕ. Kazanç *g* = **1** ise ‖*q̂*‖ ≤ √(*d*ₕ), ‖*k̂*‖ ≤ √(*d*ₕ). RoPE her 2×2 bloğu döndürdüğünden normu korur. Cauchy-Schwarz:

![Formül: |s_{ij}| = \frac{|\langle R_i\hat q_i,\, R_j\hat k_j\rangle|}{\sqrt{d_h}} \le \frac{\|\hat q\|\,\|\hat k\|}{\sqrt{d_h}} \le \sqrt{d_h} .](gorsel/k3-form-04.png)

Genel kazançla ‖*g*⊙*q̃*‖ ≤ maxᵢ |*g*ᵢ|‖*q̃*‖ olduğundan

![Formül: |s_{ij}| \le \big(\max_i |g_i|\big)^2\sqrt{d_h} .](gorsel/k3-form-05.png)

*d*ₕ = 64 ve *g* = 1 için sınır 8. Sınır kazançlara bağlıdır ve kazanç ağırlık sönümüne girmez (`optimizer_kur` boyutu 1 olan parametreleri sönümsüz bırakır). Yani QK-norm logit'i *kesinlikle* kısıtlamaz; ağırlık normuna olan *ikinci dereceden* bağımlılığı keser, kazançlar ise ancak yavaş yavaş büyür. Kod bölüm 11'de ölçülen en büyük *s* bu sınırla karşılaştırılır.

**Adım 3. Ölçek değişmezliği.** *f*(*x*) = *x*/rms(*x*) için *f*(*cx*) = *f*(*x*) (*ε*ₙ → 0). *c* = 1'de türev alınca `J_f (x) x = 0`. Kayıp *L* bir *u* = ∂*L*/∂*f* için `∇_x L = J_f^T u` olduğundan

![Formül: \langle x, \nabla_x L\rangle = \langle J_f x,\, u\rangle = 0 .](gorsel/k3-form-06.png)

Gradyan *x*'e diktir: normalizasyondan sonra *q*'nun yarıçapı logit'i etkilemez, yalnız yönü etkiler. SGD adımında ‖*x* − *η*∇‖² = ‖*x*‖² + *η*²‖∇‖² olduğundan yarıçap yavaşça büyür, ama bunun logit'e maliyeti yoktur.

**Adım 4. Maliyet.** Başlık boyutunda iki kazanç vektörü: 2*d*ₕ parametre, *M* blokta 2*Md*ₕ = 768. Ek işlem: *q* ve *k*'da bir RMSNorm.

#### 4. z-kaybı (2309.14322 §3.1.2; PaLM'dan; kod bölüm 2 ve 11)

**Adım 1. Kayma serbestliği.** `CE(z, y) = ln Z − z_y`. *z* → *z* + *c***1** için ln *Z* → ln *Z* + *c*, `z_y → z_y + c`; CE aynı kalır. Gradyan ∂*CE*/∂*z*ᵢ = *p*ᵢ − *y*ᵢ ve toplamı Σᵢ(*p*ᵢ − *y*ᵢ) = 0: kayıp bu yönde düzdür.

**Adım 2. Ceza.** 2309.14322 §3.1.2: çıkış logit'leri *y*, `p_i = e^(y_i)/Z`; Chowdhery ve ark. (PaLM) ln *Z*'yi sıfıra yakın tutmak için log² *Z* cezası ekler, katsayı 10⁻⁴. Bu derste

![Formül: L_{\text{toplam}} = CE + \lambda_z \ln^2 Z , \qquad \lambda_z = 10^{-4} .](gorsel/k3-form-07.png)

**Adım 3. Gradyan.** `∂ln Z/∂z_i = e^(z_i)/Z = p_i`. Zincir kuralı:

![Formül: \frac{\partial}{\partial z_i}\,\lambda_z\ln^2 Z = 2\lambda_z \ln Z \cdot p_i , \qquad \frac{\partial L_{\text{toplam}}}{\partial z_i} = \big(1 + 2\lambda_z\ln Z\big)\,p_i - y_i .](gorsel/k3-form-08.png)

**Adım 4. Yorum.** Gradyanın toplamı artık `2λ_z ln Z`'dir: ln *Z* > 0 ise bütün logit'lerin ortak yönü aşağı itilir, `ln Z < 0` ise yukarı. Denge ln *Z* = 0, yani `Σ_j e^(z_j) = 1`: logit'ler log-olasılıklardır. Kod bölüm 2 elle örneği ve autograd karşılaştırmasını yapar; kaydırma testinde (*c* = ±3) CE değişmezken `L_z` 0,047 → 0,267 ve 0,007 olur.

**Adım 5. Neden önemli?** 2309.14322 Şekil 3 ve 4: çıkış logit'leri aşağı doğru ıraksar ve ln *Z* sıfırdan uzaklaşır; z-kaybı bunu çözer; bu kararsızlık ağırlık sönümsüz koşularda ölçekten bağımsız görülür, sönüm bunu büyük modellerde de hafifletir. Bizim modelde `λ_z = 10^(−4)` gradyanı çok küçük bir ek getirir (ln *Z* ≈ 10 için 2×10⁻³·*p*); beklenti: etkisi dikkat kararsızlığınınkinden çok daha küçük. Kod bölüm 11 bunu ölçer.

#### 5. Logit yumuşak kesme: *c* tanh(*z*/*c*) (kod bölüm 3)

**Adım 1.** *f*(*z*) = *c* tanh(*z*/*c*), *f*′(*z*) = sech²(*z*/*c*) = 1 − tanh²(*z*/*c*) ∈ (0, 1] ve `|f(z)| < c`. Küçük *z* için tanh *x* = *x* − *x*³/3 + … olduğundan *f*(*z*) ≈ *z* − *z*³/(3*c*²): orijin yakınında özdeşliktir. *c* = 30, *z* = 5: 4,9542 (yaklaşıklık 4,9537).

**Adım 2. Doygunlukta gradyan.** *z* = *c* için türev 1 − tanh² 1 = 0,42; *z* = 3,33*c* için 0,005. Yani çok büyük *z* artık geri sinyal taşımaz (Adım 2'deki softmax doygunluğu gibi), ama yalnız aşırı değerlerde.

**Adım 3. ln *Z* aralığı.** Çıkış logit'lerine uygulanırsa `−c < z_j < c`; *Z* *V* terimin toplamı olduğundan `V e^(−c) < Z < V e^c`, yani `ln V − c < ln Z < ln V + c`. *V* = 1024, *c* = 30: [−23,07; 36,93]. Kesme kaymayı *sınırlar*, ln *Z*'yi sıfıra *çekmez*; z-kaybı ile birlikte kullanılabilir. Dikkat skorlarına uygulanırsa `|s| < c` olur ve QK-norm'un *g*²√(*d*ₕ) sınırına bir alternatiftir (bu derste yalnız matematik ve davranış; ilgili makale kaynak notunda yok).

#### 6. Adam: *ε* ve *β*₂ (2309.14322 §3.4 ve §4; GPT-3 Ek B; kod bölüm 6 ve 11)

**Adım 1. *ε* payı küçültür.** Düzeltilmiş Adam adımı Δ = *m̂*/(√(*v̂*) + *ε*). Sabit büyüklükte gradyan *g* için *m̂* = *g*, *v̂* = *g*²: Δ = *g*/(|*g*| + *ε*), ideal adım ±1'e oranı

![Formül: \frac{\Delta}{\Delta_{\text{ideal}}} = \frac{|g|}{|g| + \epsilon} .](gorsel/k3-form-09.png)

|*g*| = *ε* ise yarı. Kod bölüm 6: *ε* = 10⁻⁸ için *g* = 10⁻⁶ → 0,990; *g* = 10⁻⁸ → 0,500; *g* = 10⁻¹⁰ → 0,0099. 2309.14322 §3.4: en büyük modelde ve öğrenme oranında gradyan RMS'si varsayılan *ε* = 10⁻⁸ mertebesine iner; *ε*'u 10⁻¹⁵'e indirmek 4,8 milyar parametreli modelde (LR 0,3) kaybı iyileştirir, 10⁻⁶'ya çıkarmak ıraksatır (Şekil 12, E.15). Mekanizma (Ek C): son norm katmanına giren akışın RMS'si büyür, norm gradyanı girdi RMS'ine bölünerek ölçeklediğinden Transformer'a gelen gradyan küçülür.

Bizim modelde gradyan RMS'si ‖*g*‖/√*N*; kod bölüm 11 sonunda yazılır. Beklenti: *ε* = 10⁻⁸'in çok üstünde, yani bu ölçekte *ε* hiçbir rol oynamaz. Ders: *ε* bir *ölçek* sorunudur; küçük ölçekte görünmez.

**Adım 2. *β*₂ ve eski *v*.** *v*ₜ = *β*₂*v*ₜ₋₁ + (1 − *β*₂)*g*ₜ²; zaman sabiti 1/(1 − *β*₂): 0,95 için 20, 0,99 için 100, 0,999 için 1000 adım. Durağan başlangıç *m* = 1, *v* = 1 (gradyan 1) ve gradyan aniden 10 olsun. İlk adımda *m* = 0,9·1 + 0,1·10 = 1,9; *v* = *β*₂ + (1 − *β*₂)·100.

- *β*₂ = 0,999: *v* = 1,099, √*v* = 1,048, Δ = 1,9/1,048 = 1,81.
- *β*₂ = 0,95: *v* = 5,95, √*v* = 2,439, Δ = 0,78.

Kararlı değer 1'dir (10/10). *β*₂ büyükken adım 60 sonra bile 3,84; yani eski *v* adımı uzun süre şişirir. *β*₂ = 0,95'te 1,02'ye iner (kod bölüm 6). 2309.14322 §4 bu gözlemi literatürle bağlar: *β*₂'yi küçültmek kayıp sıçramalarını çözer ([42,47,52]); Cohen ve ark.'nın "uyarlamalı kararlılık sınırı" çerçevesinde *λ*ₘₐₓ(*P*⁻¹*H*) 38/*η* civarında salınır (Adam, *β*₁ = 0,9); *β*₂ büyükken eğrilik *H* küçülür ve hızlı sıçramalar görülür, küçükken *P*⁻¹ küçülür ve sıçrama görülmez. GPT-3 ve 2309.14322 varsayılanı *β*₁ = 0,9, *β*₂ = 0,95, *ε* = 10⁻⁸, kırpma 1,0 (GPT-3 Ek B; 2309.14322 §2.1). Bu derste de aynı.

#### 7. Öğrenme oranı, batch boyutu ve kritik batch (Kaplan §5.1; kod bölüm 7)

**Adım 1. Tek adımda en iyi kayıp düşüşü.** (McCandlish ve ark. 2018 argümanı; Kaplan §5.1 bu çalışmaya dayanır, makale indirilmedi.) Gerçek gradyan *G*, bir örnek gradyanının kovaryansı Σ, Hessian *H* olsun. Batch *B* için `𝔼[g_B] = G`, `Cov(g_B) = Σ/B`. İkinci mertebe açılım: `L(θ − ηg_B) ≈ L − η G^T g_B + (1/2)η^2 g_B^T Hg_B`. Beklenti alınırsa, *A* = *G*ᵀ*HG* ve *C* = tr(*H*Σ) ile

![Formül: \mathbb{E}[\Delta L] = \eta\,\|G\|^2 - \tfrac12\eta^2\Big(A + \frac{C}{B}\Big) .](gorsel/k3-form-10.png)

**Adım 2. En iyi *η* ve kazanç.** *η*'ya göre türev sıfır: *η*\*(*B*) = ‖*G*‖²/(*A* + *C*/*B*). Yerine koyunca

![Formül: \Delta L^*(B) = \frac{\|G\|^4}{2(A + C/B)} = \frac{\Delta L_{\max}}{1 + B_{\text{gürültü}}/B}, \quad \Delta L_{\max} = \frac{\|G\|^4}{2A},\ B_{\text{gürültü}} = \frac{C}{A} .](gorsel/k3-form-11.png)

En iyi öğrenme oranı da `η*(B) = η_max/(1 + B_(gürültü)/B)` olur: batch büyüdükçe artar ve *η*ₘₐₓ = ‖*G*‖²/*A*'da doyar. Küçük batch'te *η*\* *B* ile doğrusal; kritik batch'in üstünde *η*'yı artırmak fayda etmez.

**Adım 3. Adım sayısı.** Toplam Λ kadar kayıp düşüşü gerekiyorsa `S = Λ/ΔL*(B) = S_min (1 + B_(gürültü)/B)`, *S*ₘᵢₙ = Λ/Δ*L*ₘₐₓ. İşlenen örnek sayısı `E = BS = S_min (B + B_(gürültü)) = E_min (1 + B/B_(gürültü))` ile `E_min = S_min B_(gürültü)`. İki ilişkinin çarpımı

![Formül: \Big(\frac{S}{S_{\min}} - 1\Big)\Big(\frac{E}{E_{\min}} - 1\Big) = \frac{B_{\text{gürültü}}}{B}\cdot\frac{B}{B_{\text{gürültü}}} = 1 ,](gorsel/k3-form-12.png)

Kaplan'ın (5.1) denklemidir. (5.2): `B_(crit) ≡ E_min/S_min = B_(gürültü)`. Kaplan'a göre `B = B_(crit)` tam 2*S*ₘᵢₙ adım ve 2*E*ₘᵢₙ örnek gerektirir ve zaman/hesap arasında kabaca en iyi uzlaşmadır (§5.1).

**Adım 4. Uçlar.** `B ≪ B_(crit)`: `S ≈ S_min B_(crit)/B` (batch'i ikiye katla, adım yarıya iner), *E* ≈ *E*ₘᵢₙ (hesap sabit). `B ≫ B_(crit)`: *S* ≈ *S*ₘᵢₙ, `E ≈ E_min B/B_(crit)` (adım azalmaz, hesap *B* ile doğrusal artar). Kod bölüm 7 tablosu.

**Adım 5. `B_(crit)` kayıpla artar.** Kaplan (1.4): `B_(crit) (L) = B*/L^(1/α_B)`, *B*\* ≈ 2·10⁸ token, `α_B ≈ 0,21`. Kayıp düştükçe kritik batch büyür: kayıp %13 azalırsa `(1/0,87)^(1/0,21) = 1,94` kat. Eğitimin sonunda ilk günkü batch'ten çok daha büyük batch verimli kullanılabilir; GPT-3 batch'i 32 bin token'dan tam değere doğrusal artırır (Ek B, 4-12 milyar token boyunca).

**Adım 6. Genişlikle öğrenme oranı (µP).** µP Tablo 3: Adam için gizli ağırlıkların öğrenme oranı 1/fan\\_in ile ölçeklenir (başlangıç varyansı da 1/fan\\_in); Transformer'da dikkat 1/√*d* yerine 1/*d* ile ölçeklenir (Tanım 4.1). Ders 0010'daki "büyük modelde daha küçük öğrenme oranı" gözleminin ölçülmüş biçimi budur. Bu derste µP kurulmaz; QK-norm ve z-kaybı ise ölçeğe bakmadan aynı kuralla çalışır.

#### 8. Çizelge: kosinüs ve WSD (kod bölüm 10 ve 12)

**Kosinüs** (Ders 0008): `t < W`: *η*ₜ = *η*ₘₐₓ(*t* + 1)/*W*; sonra *η*ₜ = *η*ₘᵢₙ + (1/2)(1 + cos((*π*(*t* − *W*))/(*T* − *W*)))(*η*ₘₐₓ − *η*ₘᵢₙ). *T* eşitliğe girer: çizelge toplam adım sayısını bilmeden yazılamaz. GPT-3 aynı biçimi kullanır: kosinüs, tepe değerin %10'una (Ek B).

**WSD.** Isınma *W*, plato *η*ₘₐₓ, son *ρT* adımda doğrusal sönüm *η*ₘₐₓ → *η*ₘᵢₙ; bu derste *ρ* = 0,2. Plato herhangi bir adımda bir sönüm koluyla kesilebilir: bir kontrol noktasından "şimdi sönümle" demek, *T*'yi sonradan seçmektir. (WSD, MiniCPM makalesinin çizelgesidir; makale indirilmedi.)

**Toplam öğrenme oranı.** Kod bölüm 10: *T* = 300, *W* = 30, *η*ₘₐₓ = 10⁻³ için Σₜ *η*ₜ kosinüste 0,1645, WSD'de 0,2590. WSD aynı adım sayısında platoda daha uzun yüksek adımla gider; sönüm adımları ise gürültüyü keser. Hangisinin daha iyi olduğunu koşu söyler (kod bölüm 12).

#### 9. bfloat16'da birikim (Aşama 3 Ders 0027; kod bölüm 8)

**Adım 1. Adım aralığı.** bfloat16 7 açık anlam bitine sahiptir. `2^e ≤ |w| < 2^(e+1)` aralığında ardışık iki sayı arası ulp(*w*) = 2ᵉ⁻⁷. En yakına yuvarlama (eşitlikte çifte) ile *w* + *δ*, `|δ| < ulp(w)/2 = 2^(e−8)` ise *w*'ya geri döner. Göreli eşik |*δ*|/|*w*|, *w* aralığın tabanındaysa 2⁻⁸ = 0,0039, tavanına yakınsa yaklaşık 0,00195'tir.

**Adım 2. Güncelleme/ağırlık oranıyla karşılaştır.** Adam adımı ≈ *η*. Ağırlık |*w*| ≈ 1 iken η ≲ 0,0039 güncellemesi tamamen kaybolur: kod bölüm 8'de bfloat16 ağırlığa 1000 kez 0,001 eklemek sonucu 1,0000'da bırakır; float32 2,0000 verir. Küçük ağırlıklar (|*w*| ≈ 0,02, başlangıç std) için eşik 6,1×10⁻⁵'tir ve *η* = 10⁻³ rahat geçer. Sorun büyük ağırlıklarda (norm kazançları gibi) ve öğrenme oranı çizelgenin sonunda küçüldükçe çıkar.

**Adım 3. Toplama.** Ardışık toplamda da aynısı: bfloat16 0,5'te adım 2⁻⁸ = 0,0039; 0,001 bu adımın yarısından küçüktür ve toplam 0,500'de takılır (10 000 terim için doğru değer 10). Çözüm: ana ağırlık, eniyileyici durumu, kayıp ve normlar float32; matris çarpımı bfloat16 (`torch.autocast` yalnız ileri/geri geçişte düşürür; ağırlık float32 kalır, Ders 0008'in `egit` işlevi böyle çalışır).

#### 10. MoE: yük dengeleme kaybı ve yönlendirici çöküşü (kod bölüm 9)

(Switch Transformer biçimi; makale indirilmedi.) *N* uzman, bir toplu iş için *f*ᵢ uzmana yönlendirilen token payı (Σ *f*ᵢ = 1; türevsiz, çünkü top-*k* seçimdir) ve *P*ᵢ yönlendiricinin *i*'ye verdiği olasılığın token ortalaması (Σ *P*ᵢ = 1; türevlenebilir):

![Formül: L_{\text{dengeli}} = \alpha\,N\sum_{i=1}^{N} f_i\,P_i .](gorsel/k3-form-13.png)

**Değer aralığı.** Düzgün (*f* = *P* = 1/*N*): *N*·*N*·1/*N*² = 1, kayıp *α*. Çöküş (*f* = *P* = *e*₁): *N*, kayıp *αN*. Yani çöküş *N* kat pahalıdır. *N* = 4, *α* = 0,01: 0,010 ve 0,040 (kod bölüm 9).

**Gradyan.** *f* sabit sayılırsa `∂L_(dengeli)/∂P_i = αNf_i`: en yüklü uzmanın olasılığı en çok aşağı itilir. Çöküşün nedeni bir geri besleme döngüsüdür: çok seçilen uzman çok gradyan alır, iyileşir, daha çok seçilir. Kod bölüm 9'da *f* = (0,7; 0,2; 0,1; 0) için ilk uzmanın logit gradyanı +0,0050, diğerleri negatif ve üç gradyan adımında *P*₁ 0,644 → 0,618 iner. Bu derste MoE *eğitilmedi*; yalnız kaybın değeri ve gradyanın yönü sınandı.

#### 11. Sıçramadan kurtarma ve teşhis protokolü (kod bölüm 11-14)

**Neden-sonuç ayrımı.** Sıçramanın iki kaynağı vardır. (1) *Veri kaynaklı*: bozuk bir parça (hatalı hedefler, tekrar eden metin, kodlama hatası). Aynı parçayı atlayınca sıçrama kaybolur. (2) *Rejim kaynaklı*: yüksek öğrenme oranı, büyüyen logit'ler, bayat *v*. Bu durumda parçayı atlamak sorunu çözmez; model kontrol noktasından aynı rejime tekrar girer.

**Prosedür** (PaLM raporunda anlatılır; makale indirilmedi). (a) Düzenli kontrol noktası (modelin yanında eniyileyici durumu, veri sırası ve rastgelelik durumu). (b) Sıçrama kuralı: kayıp, hareketli ortalamanın *κ* katını aşarsa. (c) Son kontrol noktasına dön. (d) Sıçramayı başlatan batch'ten başlayarak *n* batch'i atla. Kod bölüm 14: *κ* = 1,35, *n* = 8, kontrol noktası her 25 adımda; üç koşu karşılaştırılır (kurtarma yok; dön ama atlama; dön ve atla).

**Teşhis tablosu.** Belirti, ilk bakılacak istatistik, ilk çare:

![Tablo](gorsel/k3-tab-01.png)

**Küçük ölçekte kararsızlığı üretme protokolü.** (1) Kararlı bir referans koşusu. (2) Öğrenme oranını 3-10 kat artır; başka hiçbir şeyi değiştirme. (3) Altı istatistiği kaydet. (4) Çareyi tek tek ekle (yalnız QK-norm, yalnız z-kaybı, ikisi). (5) Belirtiyi ve çareyi aynı grafikte karşılaştır. Kod bölüm 11 tam olarak bunu yapar.

### Elle örnek

Her sayı kod çıktısında da vardır (kod bölüm 2, 3, 4, 6, 7, 8). Hesap makinesi ve kâğıtla tekrar et.

#### Örnek 1. z-kaybı: üç sınıf, *z* = (2, 0, − 1), doğru sınıf 1. (indis 0), `λ_z = 0,01` (kod bölüm 2)

1. Üstelleri: *e*² = 7,389056, *e*⁰ = 1, *e*⁻¹ = 0,367879. *Z* = 8,756936.
2. ln *Z* = 2,169846. Olasılıklar *p* = (0,843795; 0,114195; 0,042010); toplam 1.
3. Çapraz entropi *CE* = ln *Z* − *z*₀ = 2,169846 − 2 = 0,169846 (= −ln 0,843795).
4. `L_z = 0,01·2,169846^2 = 0,01·4,708232 = 0,047082`.
5. Çarpan `1 + 2λ_z ln Z = 1 + 0,02·2,169846 = 1,043397`.
6. Gradyan = 1,043397 *p* − *y*: (0,880413 − 1; 0,119151; 0,043833) = (−0,119587; 0,119151; 0,043833).
7. Toplam: `−0,119587 + 0,119151 + 0,043833 = 0,043397 = 2λ_z ln Z`. CE tek başına (−0,156205; 0,114195; 0,042010) verir ve toplamı 0'dır; ek 0,043397 tamamen z-kaybından gelir.
8. Kayma: logit'lere +3 eklenince CE aynı (0,169846), ln *Z* = 5,169846, `L_z = 0,267273`. −3 eklenince ln *Z* = −0,830154, `L_z = 0,006892`. Ceza, kaymayı görür; CE görmez.

Aynı örnekte yumuşak kesme, *c* = 30: *z* = 5 ⇒ 30 tanh(1/6) = 30·0,165140 = 4,9542; *z* = 60 ⇒ 30 tanh 2 = 30·0,964028 = 28,9208.

#### Örnek 2. QK-norm: *d*ₕ = 4, *q* = (3, − 1, 2, − 2), *k* = (1, 2, − 2, 3) (kod bölüm 4)

1. ‖*q*‖² = 9 + 1 + 4 + 4 = 18; rms(*q*) = √(18/4) = √(4,5) = 2,121320. ‖*k*‖² = 1 + 4 + 4 + 9 = 18, aynı rms.
2. *q̂* = *q*/2,121320 = (1,414214; −0,471405; 0,942809; −0,942809). Kontrol: ‖*q̂*‖² = 2 + 0,2222 + 0,8889 + 0,8889 = 4 = *d*ₕ.
3. *k̂* = (0,471405; 0,942809; −0,942809; 1,414214).
4. *q*·*k* = 3 − 2 − 4 − 6 = −9. Normsuz logit −9/√4 = −4,5.
5. Normlu: *q̂*·*k̂* = (*q*·*k*)/4,5 = −2; logit −2/√4 = −1,0. Sınır √(*d*ₕ) = 2; | − 1| ≤ 2.
6. *q* ve *k* 100 ile çarpılsın: normsuz logit 10⁴·(−4,5) = −45 000; normlu hâlâ −1,0.

Kontrol: *q* = *k* için en kötü durum *q̂*·*q̂*/√(*d*ₕ) = *d*ₕ/√(*d*ₕ) = √(*d*ₕ) (kod bölüm 4: *d*ₕ = 64 için 8,0000).

#### Örnek 3. Adam *ε* ve *β*₂ (kod bölüm 6)

- *ε* = 10⁻⁸, |*g*| = 10⁻⁸: `Δ/Δ_(ideal) = 10^(−8)/(10^(−8) + 10^(−8)) = 0,5`. |*g*| = 10⁻¹⁰: 10⁻¹⁰/(10⁻¹⁰ + 10⁻⁸) = 0,0099. *ε* = 10⁻¹⁵ ile ikisi de 1,0000.
- Gradyan 1'den 10'a: *β*₂ = 0,999: *v* = 0,999 + 0,001·100 = 1,099; Δ₁ = 1,9/√(1,099) = 1,9/1,0484 = 1,812. *β*₂ = 0,95: *v* = 0,95 + 5 = 5,95; Δ₁ = 1,9/2,4393 = 0,779.

#### Örnek 4. Kritik batch, `B_(crit) = 200` dizi, *S*ₘᵢₙ = 1000 adım (kod bölüm 7)

- `E_min = B_(crit) S_min = 200 000` dizi.
- *B* = 100: *S* = 1000 (1 + 200/100) = 3000; *E* = 200 000 (1 + 0,5) = 300 000. Kontrol *E* = *BS* = 100·3000. (5.1): (3 − 1)(1,5 − 1) = 1.
- *B* = 200: *S* = 2000, *E* = 400 000 (2*S*ₘᵢₙ ve 2*E*ₘᵢₙ).
- *B* = 1600: *S* = 1000·1,125 = 1125; *E* = 200 000·9 = 1 800 000. Adım yalnız %44 azaldı (2000 → 1125), hesap 4,5 kat arttı.

#### Örnek 5. bfloat16'da güncelleme (kod bölüm 8)

- *w* = 1,0: *e* = 0, ulp = 2⁻⁷ = 0,0078125, yarısı 0,0039. `δ = 0,003 < 0,0039` olduğundan 1 + 0,003 → 1,0. Bin kez tekrar: 1,0000; float32 2,0000.
- *w* = 2,0: *e* = 1, ulp = 2⁻⁶ = 0,015625, yarısı 0,0078125. *δ* = 0,009 > 0,0078: 2,0 + 0,009 → 2,015625 (kayıp: gerçek 2,009, yuvarlanmış 2,0156).
- *w* = 0,02: *e* = −6, ulp = 2⁻¹³ = 1,22×10⁻⁴, yarısı 6,1×10⁻⁵. *δ* = 10⁻³ bunun çok üstündedir; güncelleme yaşar.

### Kod: sıfırdan

Dosya: `asama-7/kod/0011_kararlilik.py`. Tohum sabit; tek çalıştırma yaklaşık 6,5 dakika (GPU başka süreçlerle paylaşılırken; boş GPU'da yaklaşık 4,5 dakika; kapıda bekleme hariç), tepe GPU belleği 2,12 GiB. Betik Ders 0008'in `0008_gpt` modülünü içe aktarır: `GPT`, `batch_al`, `dogrulama_kaybi`, `lr_cizelge`, `optimizer_kur` yeniden yazılmadı. Ders 0007'nin `Dikkat` ve `RMSNorm` sınıfları da 0008 üzerinden gelir. Değişen tek şey dikkat katmanıdır: `KararliDikkat`, Ders 0007'nin dikkatinden türer; `scaled_dot_product_attention` yerine açık softmax kullanır, çünkü logit'leri görmek gerekir (bedeli: *T*×*T* matrisi bellekte durur; bu ölçekte sorun değil).

Müfredat "büyük modelde" der; bu makinede tek çalıştırma 10 dakikayı aşmamalı. Bu yüzden her koşu 300 adım × 32 dizi × 256 token = 2,46 milyon token'dır; Ders 0008'in 411 158 token'lık TinyShakespeare eğitim kümesinin 6 epoch'u. Dropout kapalıdır (Ders 0008 0,2 kullanmıştı). Bunun bedeli: doğrulama kaybı ile eğitim kaybı kısa sürede ayrılır; bu yüzden tabloda *en iyi* ve *son* doğrulamayı, ayrıca son 20 adımın eğitim kaybını yan yana veriyoruz. Eniyileyici ayarları GPT-3 Ek B ile aynıdır: AdamW (*β*₁ = 0,9, *β*₂ = 0,95, *ε* = 10⁻⁸), norm kırpma 1,0, ağırlık sönümü 0,1, 30 adım ısınma, kosinüs ile tepe değerin %10'una iniş. Toplam 13 eğitim koşusu vardır; hepsi aynı başlangıç ağırlığı ve aynı veri sırasıyla başlar (tohum sabit), tek bir değişken değişir. Her koşu tek tohumlu olduğundan 0,05 nat altındaki farklar yorumlanmaz.

Çalıştırma:

```
python araclar\gpu_calistir.py asama-7\.venv-gpu\Scripts\python.exe -X utf8 asama-7\kod\0011_kararlilik.py > asama-7\kod\cikti\0011_cikti.txt
```

Satır satır önemli noktalar:

- `KararliDikkat.forward`: `q` ve `k` `(B, h, T, d_h)` biçimine getirilir; `qk_norm` açıksa `q_norm` ve `k_norm` (Ders 0007'nin `RMSNorm`'ı, *d*ₕ üzerinde) uygulanır; sonra RoPE; sonra *s* = *qk*ᵀ/√(*d*ₕ). Maske `float32` logit'e uygulanır ve softmax `float32` hesaplanır. `izle` açıksa üç sayı saklanır: en büyük logit, ortalama entropi, başlık başına ortalama entropinin en küçüğü.
- `model_kur`: Ders 0008'in `GPT`'sini kurar, dikkat modüllerini değiştirir ve `gpt2_ilk()`'i aynı tohumla yeniden çağırır. Çıktı bölüm 1: iki sürümün ortak ağırlıkları aynı başlangıçta (`True`); fark yalnız 768 kazanç parametresidir.
- `kos`: bir koşu. Her adımda: `al()` ile batch; parametrelerin kopyası; ileri geçiş `bfloat16` autocast altında; *CE* ve `λ_z ort(ln² Z)` `float32` logit'ten hesaplanır; `clip_grad_norm_` kırpma *öncesi* normu döndürür (kaydedilen budur); `opt.step()`; sonra *r*ₜ, en büyük logit, entropiler, max |*z*|, ort(ln Z). Parametre grubu `eps` değeri ayrıca yazılabilir.
- `lr_wsd`: Matematik 8'deki WSD; kosinüs Ders 0008'in `lr_cizelge`'sidir.
- Kurtarma: `kurtar` verilirse her 25 adımda `deepcopy` ile model, eniyileyici durumu, veri üretecinin durumu, hareketli ortalama ve çekilen batch sayısı saklanır. Kayıp 1,35× hareketli ortalamayı aşarsa son kontrol noktasına dönülür ve sıçramayı başlatan batch'ten `atla` tanesi `atlanan` kümesine eklenir; `al()` bu batch'leri çeker ama kullanmaz. `bozuk=(120, 128)` bu aralıktaki batch'lerin hedeflerini rastgele token ile değiştirir: *veri* konumuna bağlıdır, adım numarasına değil; bu yüzden atlama gerçekten bozuk parçayı atlar.
- `sicrama`: her adımda kayıp eksi önceki 20 adımın medyanı; 0,3 natı aşan adımları sayar. Tabloda "sıç çık" sütunu.

```
"""Ders 0011 — Ön eğitimde kararlılık: QK-norm, z-kaybı, soft-capping, çizelgeler, kurtarma.

Çalıştırma (depo kökünden, GPU kapısıyla):
    python araclar\\gpu_calistir.py asama-7\\.venv-gpu\\Scripts\\python.exe -X utf8 asama-7\\kod\\0011_kararlilik.py > asama-7\\kod\\cikti\\0011_cikti.txt
Model: Ders 0008'deki GPT (0008_gpt.GPT); yalnız dikkat katmanı değiştirilir (QK-norm, logit istatistiği).
Veri: Ders 0008'in kaydettiği BPE token dosyaları. Tohum sabit. Çıktı: kod/cikti/0011_cikti.txt, 0011_*.png.
Hızlı deneme: ... 0011_kararlilik.py --hizli
"""
import copy
import math
import platform
import sys
import time
from importlib import import_module
from pathlib import Path

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

KOD = Path(__file__).resolve().parent
sys.path.insert(0, str(KOD))
g = import_module("0008_gpt")                      # Ders 0008: GPT, batch_al, dogrulama_kaybi, lr_cizelge, optimizer_kur
CIKTI = g.CIKTI
AYGIT = g.AYGIT
T = g.T_BAGLAM
baslik, esik, esit = g.baslik, g.esik, g.esit
Dikkat, RMSNorm, rope = g.d7.Dikkat, g.d7.RMSNorm, g.d7.rope


# ================================================================ model: GPT + QK-norm + istatistik
class KararliDikkat(Dikkat):
    """Ders 0007'nin RoPE'li dikkati; açık softmax (logit'ler görünür) ve isteğe bağlı QK-norm.

    QK-norm (ViT-22B, §2): q ve k, başlık boyutu d_h üzerinde RMSNorm'dan geçer; RoPE bundan sonra gelir.
    Kaydedilen: en büyük dikkat logit'i, ortalama dikkat entropisi, başlık başına en düşük entropi."""

    def __init__(self, d, h, qk_norm=False, T_max=4096):
        super().__init__(d, h, T_max)
        self.qk_norm = qk_norm
        if qk_norm:
            self.q_norm, self.k_norm = RMSNorm(self.dh), RMSNorm(self.dh)
        self.izle = False
        self.stat = None

    def forward(self, x, ofset=0):
        B, T_, d = x.shape
        q, k, v = self.W_qkv(x).split(d, dim=-1)
        q, k, v = (t.view(B, T_, self.h, self.dh).transpose(1, 2) for t in (q, k, v))     # (B, h, T, dh)
        if self.qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)
        cos, sin = self.cos[ofset:ofset + T_], self.sin[ofset:ofset + T_]
        q, k = rope(q, cos, sin), rope(k, cos, sin)
        z = (q @ k.transpose(-1, -2)) / math.sqrt(self.dh)                                # dikkat logit'leri (B, h, T, T)
        z = z.float().masked_fill(torch.ones(T_, T_, dtype=torch.bool, device=x.device).triu(1), float("-inf"))
        p = z.softmax(-1)
        if self.izle:
            with torch.no_grad():
                en_buyuk = z.amax()
                ent = -(p * torch.log(p.clamp_min(1e-30))).sum(-1)                        # (B, h, T) nat
                self.stat = (en_buyuk, ent.mean(), ent.mean(dim=(0, 2)).min())
        o = (p.to(v.dtype) @ v).transpose(1, 2).reshape(B, T_, d)
        return self.W_o(o)


def model_kur(qk_norm, tohum=1234):
    """Ders 0008'in GPT'si; dikkat katmanları KararliDikkat. Aynı tohum -> iki sürümün ortak ağırlıkları aynı."""
    m = g.GPT(**g.CFG)
    for b in m.bloklar:
        b.attn = KararliDikkat(g.CFG["d"], g.CFG["h"], qk_norm)
    torch.manual_seed(tohum)
    m.gpt2_ilk()
    return m.to(AYGIT)


def izle_ac(model, acik):
    for b in model.bloklar:
        b.attn.izle = acik


# ================================================================ çizelgeler
def lr_wsd(adim, lr_max, lr_min, warm, toplam, sonum=0.2):
    """Warmup - stable - decay: doğrusal ısınma, sabit plato, son %20'de doğrusal sönüm."""
    if adim < warm:
        return lr_max * (adim + 1) / warm
    ds = int(toplam * (1 - sonum))
    if adim < ds:
        return lr_max
    o = min(1.0, (adim - ds) / max(toplam - ds, 1))
    return lr_max + (lr_min - lr_max) * o


# ================================================================ eğitim koşusu
def kos(ad, qk, zkat, lr, adim, egitim, dogr, B=32, klip=1.0, warm=30, cizelge="kosinus", wd=0.1,
        eps=1e-8, beta2=0.95, tohum_veri=7, kurtar=None, bozuk=None):
    """Tek koşu; her adımda istatistik kaydeder. zkat: z-kaybı katsayısı (0 = yok).
    kurtar: None ya da dict(K=ara, atla=batch sayısı, kat=eşik, en_cok=geri alma sınırı): kayıp ema*kat'ı aşınca
            son kontrol noktasına dön ve sıçramayı başlatan batch'ten itibaren 'atla' batch'i atla.
    bozuk: None ya da (lo, hi): gen'den çekilen lo..hi-1. batch'lerin hedefleri rastgele token (bozuk veri parçası)."""
    torch.manual_seed(0)
    model = model_kur(qk)
    opt, _ = g.optimizer_kur(model, lr, wd, betas=(0.9, beta2))
    for grup in opt.param_groups:
        grup["eps"] = eps
    gen = torch.Generator().manual_seed(tohum_veri)
    gur = torch.Generator().manual_seed(99)                     # bozuk hedefler için
    poz, atlanan = [0], set()                                   # poz[0]: gen'den çekilen batch sayısı

    def al():
        while poz[0] in atlanan:                                # atlanan batch çekilir, kullanılmaz
            g.batch_al(egitim, B, T, gen)
            poz[0] += 1
        x, y = g.batch_al(egitim, B, T, gen)
        n = poz[0]
        poz[0] += 1
        if bozuk and bozuk[0] <= n < bozuk[1]:
            y = torch.randint(0, g.CFG["V"], y.shape, generator=gur).to(AYGIT)
        return x, y, n
    params = [p for p in model.parameters()]
    lr_f = g.lr_cizelge if cizelge == "kosinus" else lr_wsd
    kay = {k: [] for k in ("kayip", "z", "gnorm", "oran", "dmax", "ent", "entmin", "cmax", "lse", "lr")}
    dkayit = []
    izle_ac(model, True)
    nan_adim = None
    ck, olay = None, []
    s = 0
    ema = None
    t0 = time.perf_counter()
    while s < adim:
        if s % 25 == 0 or s == adim - 1:
            izle_ac(model, False)
            dkayit.append((s, g.dogrulama_kaybi(model, dogr, T)))
            izle_ac(model, True)
        if kurtar and s % kurtar["K"] == 0 and (ck is None or s > ck[0]):
            ck = (s, copy.deepcopy(model.state_dict()), copy.deepcopy(opt.state_dict()), gen.get_state(), ema, poz[0])
        lr_s = lr_f(s, lr, lr / 10, warm, adim)
        for grup in opt.param_groups:
            grup["lr"] = lr_s
        x, y, n_batch = al()
        old = [p.detach().clone() for p in params]
        opt.zero_grad(set_to_none=True)
        with torch.autocast(AYGIT, dtype=torch.bfloat16):
            logit = model(x)
        lf = logit.float()
        ce = F.cross_entropy(lf.view(-1, lf.size(-1)), y.reshape(-1))
        lse = torch.logsumexp(lf, dim=-1)
        zl = zkat * lse.pow(2).mean() if zkat > 0 else torch.zeros((), device=AYGIT)
        (ce + zl).backward()
        gn = torch.nn.utils.clip_grad_norm_(params, klip).item()
        opt.step()
        with torch.no_grad():
            wn = math.sqrt(sum(float(o.float().pow(2).sum()) for o in old))
            dn = math.sqrt(sum(float((p - o).float().pow(2).sum()) for p, o in zip(params, old)))
            st = [b.attn.stat for b in model.bloklar]
            cmax = torch.stack([a[0] for a in st]).max().item()
            ent = torch.stack([a[1] for a in st]).mean().item()
            entmin = torch.stack([a[2] for a in st]).min().item()
            dmax = lf.abs().max().item()
        kayip = ce.item()
        if not math.isfinite(kayip) or not math.isfinite(gn):
            nan_adim = s
            break
        # kurtarma kuralı: kayıp hareketli ortalamanın kat katını aşarsa son kontrol noktasına dön, veri parçasını atla
        if kurtar and ema is not None and kayip > kurtar["kat"] * ema and ck is not None and len(olay) < kurtar["en_cok"]:
            olay.append((s, ck[0], n_batch, kayip, ema))
            atlanan.update(range(n_batch, n_batch + kurtar["atla"]))
            s = ck[0]
            model.load_state_dict(ck[1])
            opt.load_state_dict(copy.deepcopy(ck[2]))
            gen.set_state(ck[3])
            ema = ck[4]
            poz[0] = ck[5]
            for k in kay:
                kay[k] = kay[k][:s]
            dkayit = [d for d in dkayit if d[0] < s]
            continue
        ema = kayip if ema is None else 0.9 * ema + 0.1 * kayip
        for k, v in zip(kay, (kayip, zl.item(), gn, dn / wn, dmax, ent, entmin, cmax, lse.mean().item(), lr_s)):
            kay[k].append(v)
        s += 1
    sure = time.perf_counter() - t0
    izle_ac(model, False)
    son_dogr = g.dogrulama_kaybi(model, dogr, T) if nan_adim is None else float("nan")
    return dict(ad=ad, kay=kay, dogr=dkayit, son=son_dogr, nan=nan_adim, sure=sure, olay=olay)


# ================================================================ kuramsal doğrulamalar (kısa, CPU, float64)
def bolum_zkaybi():
    baslik("2. z-kaybı: L_z = lambda * (ln Z)^2 ve gradyanı")
    z = torch.tensor([2.0, 0.0, -1.0], dtype=torch.float64, requires_grad=True)
    y = 0
    lam = 0.01
    lnZ = torch.logsumexp(z, 0)
    p = z.softmax(0)
    ce = lnZ - z[y]                                   # -ln p_y = ln Z - z_y
    lz = lam * lnZ ** 2
    (ce + lz).backward()
    print(f"z = {z.detach().tolist()}; Z = {math.exp(lnZ.item()):.4f}; ln Z = {lnZ.item():.4f}; p = {[round(v, 4) for v in p.tolist()]}")
    print(f"CE = {ce.item():.4f}; L_z (lambda={lam}) = {lz.item():.5f}")
    formul = (1 + 2 * lam * lnZ.item()) * p.detach()
    formul[y] -= 1.0
    print(f"autograd gradyan : {[round(v, 5) for v in z.grad.tolist()]}")
    print(f"formül (1+2*lam*lnZ)*p - y: {[round(v, 5) for v in formul.tolist()]}")
    esik("autograd - formül, en büyük fark", (z.grad - formul).abs().max().item(), 1e-12)
    print(f"gradyan toplamı: {z.grad.sum().item():.5f}; 2*lam*ln Z = {2 * lam * lnZ.item():.5f} (CE tek başına 0 verir)")
    # kaydırma değişmezliği: CE logit'e sabit eklemekle değişmez; z-kaybı değişir
    for c in (0.0, 3.0, -3.0):
        zc = z.detach() + c
        lc = torch.logsumexp(zc, 0)
        print(f"  logit'lere {c:+.0f} eklenince: CE = {(lc - zc[y]).item():.4f}, ln Z = {lc.item():+.4f}, L_z = {(lam * lc ** 2).item():.5f}")


def bolum_kesme():
    baslik("3. Logit yumuşak kesme: c * tanh(z / c)")
    c = 30.0
    z = torch.tensor([-100.0, -30.0, 0.0, 5.0, 30.0, 100.0], dtype=torch.float64, requires_grad=True)
    out = c * torch.tanh(z / c)
    out.sum().backward()
    for zi, oi, gi in zip(z.tolist(), out.tolist(), z.grad.tolist()):
        print(f"  z = {zi:7.1f} -> {oi:8.3f}; türev sech^2(z/c) = {gi:.5f}")
    kucuk = 5.0
    print(f"küçük z için z - z^3/(3c^2) = {kucuk - kucuk ** 3 / (3 * c * c):.5f}; c*tanh = {c * math.tanh(kucuk / c):.5f}")
    esik("|çıkış| <= c", max(0.0, out.abs().max().item() - c), 1e-9)


def bolum_qknorm_siniri(dh=64):
    baslik("4. QK-norm: dikkat logit'i için kesin üst sınır")
    torch.manual_seed(0)
    norm = RMSNorm(dh).double()
    N = 20000
    print(f"d_h = {dh}; sınır (kazanç g = 1): |q_hat . k_hat| / sqrt(d_h) <= sqrt(d_h) = {math.sqrt(dh):.2f}")
    for olcek in (1.0, 10.0, 100.0):
        q, k = torch.randn(N, dh, dtype=torch.float64) * olcek, torch.randn(N, dh, dtype=torch.float64) * olcek
        ham = (q * k).sum(-1) / math.sqrt(dh)
        qn, kn = norm(q), norm(k)
        nn_ = (qn * kn).sum(-1) / math.sqrt(dh)
        print(f"  girdi ölçeği {olcek:6.1f}: normsuz en büyük |logit| {ham.abs().max().item():10.2f} | QK-norm ile {nn_.abs().max().item():6.3f}")
    # en kötü durum: q = k, bütün genlik aynı işaret
    q = torch.randn(dh, dtype=torch.float64) * 500
    qn = norm(q)
    print(f"  en kötü durum q = k: logit = {(qn * qn).sum().item() / math.sqrt(dh):.4f} (sınır {math.sqrt(dh):.4f})")
    esik("sınır aşımı", max(0.0, (qn * qn).sum().item() / math.sqrt(dh) - math.sqrt(dh)), 1e-9)
    # elle örnek (d_h = 4): q = (3, -1, 2, -2), k = (1, 2, -2, 3)
    qe, ke = torch.tensor([3.0, -1.0, 2.0, -2.0], dtype=torch.float64), torch.tensor([1.0, 2.0, -2.0, 3.0], dtype=torch.float64)
    n4 = RMSNorm(4).double()
    rq, rk = qe.pow(2).mean().sqrt().item(), ke.pow(2).mean().sqrt().item()
    print(f"  elle örnek d_h=4: rms(q) = {rq:.4f}, rms(k) = {rk:.4f}; q_hat = {[round(v, 4) for v in n4(qe).tolist()]}; k_hat = {[round(v, 4) for v in n4(ke).tolist()]}")
    print(f"  q.k = {(qe * ke).sum().item():.1f}; logit normsuz = {(qe * ke).sum().item() / 2:.3f}; QK-norm ile = {(n4(qe) * n4(ke)).sum().item() / 2:.3f} (sınır 2)")
    print(f"  q ve k 100 ile çarpılınca: normsuz {(100 * qe * 100 * ke).sum().item() / 2:.1f}; QK-norm ile {(n4(100 * qe) * n4(100 * ke)).sum().item() / 2:.3f}")
    # kazanç büyüyünce sınır g^2 ile büyür
    for gk in (1.0, 2.0, 4.0):
        print(f"  kazanç g = {gk}: sınır g^2 * sqrt(d_h) = {gk * gk * math.sqrt(dh):.2f}")


def bolum_entropi():
    baslik("5. Logit ölçeği ve dikkat entropisi")
    torch.manual_seed(0)
    n = 64
    u = torch.randn(n, dtype=torch.float64)
    print(f"{n} anahtar, skorlar s*u (u ~ N(0,1)); düzgün dağılımın entropisi ln {n} = {math.log(n):.4f}")
    for s in (0.0, 1.0, 3.0, 10.0, 30.0, 100.0):
        p = (s * u).softmax(0)
        h = -(p * p.clamp_min(1e-300).log()).sum().item()
        print(f"  s = {s:6.1f}: en büyük logit {(s * u).max().item():8.2f}, entropi {h:.4f}, en büyük ağırlık {p.max().item():.4f}")
    # dH/d(alpha) = -alpha * Var_p(u): sonlu fark ile sınama
    for alfa in (0.5, 2.0, 8.0):
        def ent(a):
            q = (a * u).softmax(0)
            return -(q * q.clamp_min(1e-300).log()).sum().item()
        h_ = 1e-6
        fark = (ent(alfa + h_) - ent(alfa - h_)) / (2 * h_)
        q = (alfa * u).softmax(0)
        var = (q * u ** 2).sum() - (q * u).sum() ** 2
        print(f"  alpha = {alfa}: sonlu fark dH/dalpha = {fark:.6f}; -alpha*Var_p(u) = {(-alfa * var).item():.6f}")
        esik("dH/dalpha farkı", abs(fark - (-alfa * var).item()), 1e-6)


def bolum_adam():
    baslik("6. Adam: epsilon ve beta2")
    print("Adam adımı (bias düzeltmesi yok, durağan): Delta = m / (sqrt(v) + eps); sabit gradyan g için m = g, v = g^2.")
    for gk in (1e-2, 1e-4, 1e-6, 1e-8, 1e-10):
        satir = "  ".join(f"eps={e:.0e}: {gk / (abs(gk) + e):.4f}" for e in (1e-8, 1e-15))
        print(f"  g = {gk:.0e}: Delta/Delta_ideal -> {satir}")
    print("Uzun süre g = 1 olan bir parametrede gradyan aniden 10 olur ve sürer (m ve v durağan başlar: m = 1, v = 1):")
    for b2 in (0.999, 0.99, 0.95):
        m, v, tepe = 1.0, 1.0, 0.0
        ilk = None
        for adim in range(1, 61):
            m = 0.9 * m + 0.1 * 10.0
            v = b2 * v + (1 - b2) * 100.0
            d = m / math.sqrt(v)
            if ilk is None:
                ilk = d
            tepe = max(tepe, d)
        print(f"  beta2 = {b2}: ilk adımda |Delta| = {ilk:.3f}; 60 adımdaki tepe {tepe:.3f}; 60. adım {d:.3f} (kararlı değer 1)")


def bolum_kritik_batch():
    baslik("7. Kritik batch boyutu (Kaplan 2001.08361, (5.1)-(5.2), (1.4))")
    print("(S/Smin - 1)(E/Emin - 1) = 1, E = B*S, Bcrit = Emin/Smin  =>  S = Smin(1 + Bcrit/B), E = Emin(1 + B/Bcrit)")
    Bcrit, Smin = 200.0, 1000.0
    Emin = Bcrit * Smin
    print(f"örnek: Bcrit = {Bcrit:.0f} dizi, Smin = {Smin:.0f} adım, Emin = {Emin:.0f} dizi")
    for B in (25, 50, 100, 200, 400, 1600, 6400):
        S = Smin * (1 + Bcrit / B)
        E = Emin * (1 + B / Bcrit)
        assert abs((S / Smin - 1) * (E / Emin - 1) - 1) < 1e-9 and abs(E - B * S) < 1e-6
        print(f"  B = {B:5d}: S = {S:8.0f} adım ({S / Smin:5.2f} Smin); E = {E:9.0f} dizi ({E / Emin:5.2f} Emin)")
    print("B = Bcrit: tam 2 Smin adım ve 2 Emin örnek.")
    print("Bcrit(L) = B* / L^(1/alpha_B), B* = 2e8 token, alpha_B = 0,21 (kayıp Kaplan'ın WebText2 token nat'ı):")
    for L in (4.0, 3.0, 2.5, 2.0, 1.5):
        print(f"  L = {L:.1f}: Bcrit = {2e8 / L ** (1 / 0.21):.3e} token")
    print(f"  kayıp %13 düşünce Bcrit oranı: {(1 / 0.87) ** (1 / 0.21):.3f} (Kaplan: ~2 kat)")


def bolum_bf16():
    baslik("8. bfloat16'da birikim: ağırlık güncellemesi kaybolur")
    print(f"bfloat16: 8 bit anlam (7 açık bit); eps = 2^-7 = {torch.finfo(torch.bfloat16).eps}; float32 eps = {torch.finfo(torch.float32).eps:.3e}")
    w16 = torch.tensor(1.0, dtype=torch.bfloat16)
    w32 = torch.tensor(1.0, dtype=torch.float32)
    master = torch.tensor(1.0, dtype=torch.float32)
    for _ in range(1000):
        w16 = w16 + torch.tensor(1e-3, dtype=torch.bfloat16)
        w32 = w32 + 1e-3
        master = master + 1e-3                                     # ana ağırlık float32; model kopyası bf16'ya yuvarlanır
    print(f"1000 kez w += 0,001: saf bfloat16 -> {w16.item():.4f}; float32 -> {w32.item():.4f}; float32 ana ağırlık -> bf16 kopya {master.to(torch.bfloat16).item():.4f}")
    print(f"w = 1 civarında bf16 aralığı: {(torch.tensor(1.0, dtype=torch.bfloat16).nextafter(torch.tensor(2.0, dtype=torch.bfloat16)) - 1.0).item():.5f}")
    kucuk = torch.tensor(1.0, dtype=torch.bfloat16) + torch.tensor(0.003, dtype=torch.bfloat16)
    print(f"1 + 0,003 bfloat16'da = {kucuk.item():.4f} (adımın yarısından küçük: yuvarlanıp 1'e döner)")
    # toplam: 10000 küçük sayının toplamı
    x = torch.full((10000,), 1e-3)
    s16 = torch.zeros((), dtype=torch.bfloat16)
    for v in x.to(torch.bfloat16):
        s16 = s16 + v
    print(f"10000 x 0,001 ardışık bf16 toplamı = {s16.item():.3f}; float32 toplamı = {x.sum().item():.3f}; bf16 girdi, float32 birikim = {x.to(torch.bfloat16).float().sum().item():.3f}")


def bolum_moe():
    baslik("9. MoE yük dengeleme kaybı: L_dengeli = alpha * N * sum_i f_i * P_i")
    N = 4
    alpha = 0.01
    ornekler = {
        "dengeli (f = P = 1/4)": ([0.25] * 4, [0.25] * 4),
        "hafif dengesiz": ([0.4, 0.3, 0.2, 0.1], [0.4, 0.3, 0.2, 0.1]),
        "çöküş (hepsi uzman 0)": ([1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]),
    }
    for ad, (f, P) in ornekler.items():
        deger = alpha * N * sum(a * b for a, b in zip(f, P))
        print(f"  {ad:26s}: N * sum f*P = {N * sum(a * b for a, b in zip(f, P)):.3f}; kayıp = {deger:.5f}")
    # P_i üzerinden gradyan: dL/dP_i = alpha * N * f_i  (f sabit sayılır)
    logit = torch.tensor([2.0, 1.0, 0.0, -1.0], dtype=torch.float64, requires_grad=True)
    P = logit.softmax(0)
    f = torch.tensor([0.7, 0.2, 0.1, 0.0], dtype=torch.float64)           # gerçek yönlendirme payı (sabit)
    kayip = alpha * N * (f * P).sum()
    kayip.backward()
    print(f"router logit {logit.detach().tolist()}; P = {[round(v, 4) for v in P.tolist()]}; f = {f.tolist()}")
    print(f"gradyan dL/dlogit = {[round(v, 6) for v in logit.grad.tolist()]} (en yüklü uzmanda artı: logit'i azaltmak kaybı düşürür)")
    for adim in range(1, 4):
        with torch.no_grad():
            logit -= 5.0 * logit.grad
        logit.grad = None
        P = logit.softmax(0)
        (alpha * N * (f * P).sum()).backward()
        print(f"  gradyan inişi {adim}. adım: P = {[round(v, 4) for v in P.tolist()]}")


def bolum_cizelge_degerleri(adim, lr, warm):
    baslik("10. Çizelgeler: kosinüs ve WSD (warmup-stable-decay)")
    print(f"adım sayısı {adim}, lr_max {lr:g}, lr_min {lr / 10:g}, ısınma {warm}")
    print("adım   kosinüs     WSD")
    for s in sorted({x for x in (0, 29, 30, 60, 120, 150, 239, 240, 270, adim - 1) if x < adim}):
        print(f"{s:4d}  {g.lr_cizelge(s, lr, lr / 10, warm, adim):.3e}  {lr_wsd(s, lr, lr / 10, warm, adim):.3e}")
    sk = sum(g.lr_cizelge(s, lr, lr / 10, warm, adim) for s in range(adim))
    sw = sum(lr_wsd(s, lr, lr / 10, warm, adim) for s in range(adim))
    print(f"toplam öğrenme oranı (kosinüs) = {sk:.4f}; (WSD) = {sw:.4f}")


# ================================================================ koşu özeti
def sicrama(kayip, pencere=20, esik_nat=0.3, baslangic=40):
    """Her adımda: kayıp - önceki 'pencere' adımın medyanı. Eşiği aşan adımların sayısı ve en büyük fark."""
    k = np.asarray(kayip)
    fark = [k[s] - np.median(k[s - pencere:s]) for s in range(max(baslangic, pencere), len(k))]
    return (int(sum(f > esik_nat for f in fark)), float(max(fark)) if fark else float("nan"))


def ozet_satiri(r):
    ka = r["kay"]
    n = len(ka["kayip"])
    sayi, en_buyuk = sicrama(ka["kayip"])
    en_iyi = min(v for _, v in r["dogr"]) if r["dogr"] else float("nan")
    return (f"{r['ad']:<27s} | {n:4d} | {en_iyi:6.3f} | {r['son']:6.3f} | {np.mean(ka['kayip'][-20:]):6.3f} | {max(ka['cmax']):8.1f} | "
            f"{min(ka['entmin'][20:] or [float('nan')]):6.3f} | {max(ka['gnorm'][20:]):6.2f} | {max(ka['dmax']):6.1f} | {np.mean(ka['lse'][-20:]):6.2f} | {sayi:3d} | {en_buyuk:5.2f}")


def tablo(sonuclar):
    print("koşu                        | adım | en iyi | son    | son 20 | tepe att | min    | tepe   | tepe   | son 20 | sıç | en büyük")
    print("                            |      | dogr.  | dogr.  | eğitim | logit    | entmin | gnorm* | |z_out| | ln Z   | çık | sıçrama")
    for r in sonuclar:
        print(ozet_satiri(r))
    print("* gnorm: adım 20'den sonra (ilk adımlarda gradyan normu 6-7 ile başlar)")


def ciz_kosular(sonuclar, yol):
    renk = {}
    pal = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b", "#17becf"]
    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    for i, r in enumerate(sonuclar):
        ka = r["kay"]
        x = np.arange(len(ka["kayip"]))
        renk[r["ad"]] = pal[i % len(pal)]
        for a, anahtar, y_log in ((ax[0, 0], "kayip", False), (ax[0, 1], "cmax", True), (ax[0, 2], "entmin", False),
                                  (ax[1, 0], "gnorm", True), (ax[1, 1], "oran", True), (ax[1, 2], "lse", False)):
            a.plot(x, ka[anahtar], color=renk[r["ad"]], lw=1.2, label=r["ad"])
            if y_log:
                a.set_yscale("log")
    for a, bas in zip(ax.ravel(), ("eğitim kaybı (CE)", "en büyük dikkat logit'i (en kötü katman)", "en düşük başlık entropisi (nat)",
                                   "gradyan normu (kırpma öncesi)", "güncelleme / ağırlık oranı", "ortalama ln Z (çıkış)")):
        a.set_title(bas, fontsize=10)
        a.set_xlabel("adım")
        a.grid(alpha=0.3)
    ax[0, 0].set_ylim(2.5, 8)
    ax[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(yol, dpi=110)
    plt.close(fig)


def ciz_cizelge_batch(adim, lr, warm, yol):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    s = np.arange(adim)
    ax[0].plot(s, [g.lr_cizelge(i, lr, lr / 10, warm, adim) for i in s], label="kosinüs")
    ax[0].plot(s, [lr_wsd(i, lr, lr / 10, warm, adim) for i in s], label="WSD")
    ax[0].set_xlabel("adım")
    ax[0].set_ylabel("öğrenme oranı")
    ax[0].legend()
    ax[0].grid(alpha=0.3)
    B = np.logspace(0, 4, 200) * 1.0
    Bc = 200.0
    ax[1].plot(B / Bc, 1 + Bc / B, label="S / Smin = 1 + Bcrit/B")
    ax[1].plot(B / Bc, 1 + B / Bc, label="E / Emin = 1 + B/Bcrit")
    ax[1].set_xscale("log")
    ax[1].set_yscale("log")
    ax[1].set_xlabel("B / Bcrit")
    ax[1].legend()
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(yol, dpi=110)
    plt.close(fig)


# ================================================================ ana akış
ADIM = 300
LR_DUSUK = 1e-3          # Ders 0008'in kararlı öğrenme oranı
LR_ORTA = 3e-3
LR_YUKSEK = 1e-2         # bilerek kararsız bölge
ZKAT = 1e-4              # z-kaybı katsayısı (ViT-22B ve küçük ölçek vekilleri makalesindeki değer: 1e-4)
BOZUK = (120, 128)       # bozuk veri parçası: 120.-127. batch'lerin hedefleri rastgele


def ciz_kurtarma(sonuclar, yol):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for r in sonuclar:
        ax[0].plot(r["kay"]["kayip"], lw=1.2, label=r["ad"])
        d = np.array(r["dogr"])
        ax[1].plot(d[:, 0], d[:, 1], marker="o", ms=3, lw=1.2, label=r["ad"])
    ax[0].set_title("eğitim kaybı (CE)")
    ax[1].set_title("doğrulama kaybı")
    for a in ax:
        a.set_xlabel("adım")
        a.grid(alpha=0.3)
    ax[0].set_ylim(2.5, 8)
    ax[1].set_ylim(3.0, 6)
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(yol, dpi=110)
    plt.close(fig)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    hizli = "--hizli" in sys.argv
    adim = 60 if hizli else ADIM
    torch.cuda.reset_peak_memory_stats()
    baslik("1. Kurulum")
    print(f"Python {platform.python_version()}, torch {torch.__version__}, aygıt {torch.cuda.get_device_name(0)}")
    egitim = np.memmap(CIKTI / "0008_egitim.bin", dtype=np.uint16, mode="r")
    dogr = np.memmap(CIKTI / "0008_dogrulama.bin", dtype=np.uint16, mode="r")
    m0 = model_kur(False)
    m1 = model_kur(True)
    print(f"model: Ders 0008'in GPT'si ({g.numel(m0):,} parametre); QK-norm'lu sürüm {g.numel(m1):,} (+{g.numel(m1) - g.numel(m0)}: "
          f"{g.CFG['M']} blok x 2 norm x d_h={g.CFG['d'] // g.CFG['h']})")
    ayni = all(torch.equal(a, b) for (na, a), (nb, b) in zip(m0.state_dict().items(), m1.state_dict().items())
               if na == nb and "_norm" not in na)
    print(f"iki sürümün ortak ağırlıkları aynı başlangıçta: {ayni}")
    nparam = g.numel(m0)
    print(f"veri: {len(egitim):,} eğitim, {len(dogr):,} doğrulama token'ı (Ders 0008); T = {T}; batch 32 x {T} = {32 * T:,} token/adım; "
          f"{adim} adım = {adim * 32 * T / 1e6:.2f} milyon token = {adim * 32 * T / len(egitim):.1f} epoch")
    del m0, m1
    ort = sum(math.log(t) for t in range(1, T + 1)) / T
    print(f"düzgün dikkat entropisi, nedensel maske, ortalama (1/T) sum ln(t) = {ort:.3f} nat")

    bolum_zkaybi()
    bolum_kesme()
    bolum_qknorm_siniri()
    bolum_entropi()
    bolum_adam()
    bolum_kritik_batch()
    bolum_bf16()
    bolum_moe()
    bolum_cizelge_degerleri(adim, LR_DUSUK, 30)

    baslik(f"11. Bilerek kararsızlık: {adim} adım, kırpma 1,0, AdamW(0,9; 0,95), eps 1e-8; kararlı referans lr {LR_DUSUK:g}")
    sonuclar = []

    def calistir(*a, **kw):
        r = kos(*a, **kw)
        sonuclar.append(r)
        print(f"  koşu bitti: {r['ad']} ({r['sure']:.0f} s)", flush=True)
        return r
    r_ref = calistir("taban, lr 1e-3", False, 0.0, LR_DUSUK, adim, egitim, dogr)
    r_t3 = calistir("taban, lr 3e-3", False, 0.0, LR_ORTA, adim, egitim, dogr)
    r_q3 = calistir("QK-norm+z, lr 3e-3", True, ZKAT, LR_ORTA, adim, egitim, dogr)
    r_tab = calistir("taban, lr 1e-2", False, 0.0, LR_YUKSEK, adim, egitim, dogr)
    r_qk = calistir("QK-norm, lr 1e-2", True, 0.0, LR_YUKSEK, adim, egitim, dogr)
    r_z = calistir("z-kaybı, lr 1e-2", False, ZKAT, LR_YUKSEK, adim, egitim, dogr)
    r_qkz = calistir("QK-norm+z, lr 1e-2", True, ZKAT, LR_YUKSEK, adim, egitim, dogr)
    tablo(sonuclar)
    print("\nadım başına istatistikler (taban lr 1e-2 | QK-norm+z lr 1e-2):")
    print("adım | kayıp        | att logit      | min entropi  | gnorm        | güncelleme/ağırlık")
    for s in (0, 10, 20, 30, 40, 60, 100, 200, adim - 1):
        if s >= adim:
            continue
        a, b = r_tab["kay"], r_qkz["kay"]
        print(f"{s:4d} | {a['kayip'][s]:5.2f} {b['kayip'][s]:5.2f} | {a['cmax'][s]:6.1f} {b['cmax'][s]:6.1f} | {a['entmin'][s]:5.2f} {b['entmin'][s]:5.2f} | "
              f"{a['gnorm'][s]:5.2f} {b['gnorm'][s]:5.2f} | {a['oran'][s]:.2e} {b['oran'][s]:.2e}")
    grms = r_tab['kay']['gnorm'][-1] / math.sqrt(nparam)
    print(f"\ngradyan RMS (= gnorm / sqrt(N), N = {nparam:,}), son adım, taban lr 1e-2: {grms:.2e}; Adam eps = 1e-8 bunun {1e-8 / grms:.1e} katı")

    baslik("12. Çizelge: WSD ve kosinüs (kararlı lr 1e-3)")
    r_wsd = calistir("WSD, lr 1e-3", False, 0.0, LR_DUSUK, adim, egitim, dogr, cizelge="wsd")
    for r in (r_ref, r_wsd):
        d = dict(r["dogr"])
        print(f"  {r['ad']:<16s}: adım 150 eğitim kaybı {np.mean(r['kay']['kayip'][140:160]):.4f}; adım {adim - 1} eğitim {np.mean(r['kay']['kayip'][-10:]):.4f}; "
              f"doğrulama en iyi {min(d.values()):.4f}, son {r['son']:.4f}")

    baslik("13. Adam beta2 (taban, lr 1e-2)")
    r_b2 = calistir("taban, lr 1e-2, beta2 0,999", False, 0.0, LR_YUKSEK, adim, egitim, dogr, beta2=0.999)
    print(ozet_satiri(r_tab))
    print(ozet_satiri(r_b2))

    baslik(f"14. Kurtarma: bozuk veri parçası (batch {BOZUK[0]}-{BOZUK[1] - 1}, hedefler rastgele), lr 1e-3, kontrol noktası her 25 adım")
    kur = []
    kur.append(calistir("bozuk, kurtarma yok", False, 0.0, LR_DUSUK, adim, egitim, dogr, bozuk=BOZUK))
    kur.append(calistir("bozuk, dön, atlama yok", False, 0.0, LR_DUSUK, adim, egitim, dogr, bozuk=BOZUK,
                        kurtar=dict(K=25, atla=0, kat=1.35, en_cok=3)))
    kur.append(calistir("bozuk, dön + 8 atla", False, 0.0, LR_DUSUK, adim, egitim, dogr, bozuk=BOZUK,
                        kurtar=dict(K=25, atla=8, kat=1.35, en_cok=3)))
    r_kt = calistir("taban lr 1e-2, dön + 8 atla", False, 0.0, LR_YUKSEK, adim, egitim, dogr,
                    kurtar=dict(K=25, atla=8, kat=1.35, en_cok=3))
    print("koşu                         | geri alma olayları (adım, dönülen kontrol noktası, batch, kayıp, hareketli ort.)")
    for r in kur + [r_kt]:
        print(f"{r['ad']:<28s} | {[(s, c, n, round(k, 2), round(e, 2)) for s, c, n, k, e in r['olay']]}")
    print("\nkoşu                         | en iyi dogr. | son dogr. | adım 100-119 | adım 120-149 ort. eğitim kaybı | adım 280-299")
    for r in [r_ref] + kur + [r_tab, r_kt]:
        k = r["kay"]["kayip"]
        print(f"{r['ad']:<28s} | {min(v for _, v in r['dogr']):12.4f} | {r['son']:9.4f} | {np.mean(k[100:120]):12.3f} | "
              f"{np.mean(k[120:150]):30.3f} | {np.mean(k[-20:]):11.3f}")

    ciz_kosular([r_ref, r_tab, r_qk, r_z, r_qkz], CIKTI / "0011_kosu_karsilastirma.png")
    ciz_cizelge_batch(adim, LR_DUSUK, 30, CIKTI / "0011_cizelge_ve_batch.png")
    ciz_kurtarma([r_ref] + kur, CIKTI / "0011_kurtarma.png")
    print("\nşekiller: 0011_kosu_karsilastirma.png, 0011_cizelge_ve_batch.png, 0011_kurtarma.png")
    print(f"tepe GPU belleği: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
```

Çıktıyı bölüm bölüm oku. Bölüm 1-10 kuramsal doğrulamalardır (CPU, saniyeler); 11-14 eğitim koşularıdır.

```
=== 1. Kurulum ===
Python 3.12.10, torch 2.15.0+cu132, aygıt NVIDIA GeForce RTX 5070 Ti
model: Ders 0008'in GPT'si (11,015,040 parametre); QK-norm'lu sürüm 11,015,808 (+768: 6 blok x 2 norm x d_h=64)
iki sürümün ortak ağırlıkları aynı başlangıçta: True
veri: 411,158 eğitim, 49,420 doğrulama token'ı (Ders 0008); T = 256; batch 32 x 256 = 8,192 token/adım; 300 adım = 2.46 milyon token = 6.0 epoch
düzgün dikkat entropisi, nedensel maske, ortalama (1/T) sum ln(t) = 4.560 nat
```

```
=== 2. z-kaybı: L_z = lambda * (ln Z)^2 ve gradyanı ===
z = [2.0, 0.0, -1.0]; Z = 8.7569; ln Z = 2.1698; p = [0.8438, 0.1142, 0.042]
CE = 0.1698; L_z (lambda=0.01) = 0.04708
autograd gradyan : [-0.11959, 0.11915, 0.04383]
formül (1+2*lam*lnZ)*p - y: [-0.11959, 0.11915, 0.04383]
autograd - formül, en büyük fark: 1.39e-17 (eşik 1e-12) GEÇTİ
gradyan toplamı: 0.04340; 2*lam*ln Z = 0.04340 (CE tek başına 0 verir)
  logit'lere +0 eklenince: CE = 0.1698, ln Z = +2.1698, L_z = 0.04708
  logit'lere +3 eklenince: CE = 0.1698, ln Z = +5.1698, L_z = 0.26727
  logit'lere -3 eklenince: CE = 0.1698, ln Z = -0.8302, L_z = 0.00689
```

Bölüm 2: autograd ile formül 10⁻¹⁷ farkla tutuyor. Gradyan toplamı `0,04340 = 2λ_z ln Z`; CE'nin toplamı 0 verirdi. Kayma testinde CE aynı kalıyor, `L_z` 0,047'den 0,267 ve 0,007'ye gidiyor.

```
=== 3. Logit yumuşak kesme: c * tanh(z / c) ===
  z =  -100.0 ->  -29.924; türev sech^2(z/c) = 0.00508
  z =   -30.0 ->  -22.848; türev sech^2(z/c) = 0.41997
  z =     0.0 ->    0.000; türev sech^2(z/c) = 1.00000
  z =     5.0 ->    4.954; türev sech^2(z/c) = 0.97273
  z =    30.0 ->   22.848; türev sech^2(z/c) = 0.41997
  z =   100.0 ->   29.924; türev sech^2(z/c) = 0.00508
küçük z için z - z^3/(3c^2) = 4.95370; c*tanh = 4.95421
|çıkış| <= c: 0.00e+00 (eşik 1e-09) GEÇTİ
```

```
=== 4. QK-norm: dikkat logit'i için kesin üst sınır ===
d_h = 64; sınır (kazanç g = 1): |q_hat . k_hat| / sqrt(d_h) <= sqrt(d_h) = 8.00
  girdi ölçeği    1.0: normsuz en büyük |logit|       4.45 | QK-norm ile  3.884
  girdi ölçeği   10.0: normsuz en büyük |logit|     431.94 | QK-norm ile  3.947
  girdi ölçeği  100.0: normsuz en büyük |logit|   44248.81 | QK-norm ile  3.580
  en kötü durum q = k: logit = 8.0000 (sınır 8.0000)
sınır aşımı: 0.00e+00 (eşik 1e-09) GEÇTİ
  elle örnek d_h=4: rms(q) = 2.1213, rms(k) = 2.1213; q_hat = [1.4142, -0.4714, 0.9428, -0.9428]; k_hat = [0.4714, 0.9428, -0.9428, 1.4142]
  q.k = -9.0; logit normsuz = -4.500; QK-norm ile = -1.000 (sınır 2)
  q ve k 100 ile çarpılınca: normsuz -45000.0; QK-norm ile -1.000
  kazanç g = 1.0: sınır g^2 * sqrt(d_h) = 8.00
  kazanç g = 2.0: sınır g^2 * sqrt(d_h) = 32.00
  kazanç g = 4.0: sınır g^2 * sqrt(d_h) = 128.00
```

Bölüm 4: normsuz en büyük logit girdi ölçeğiyle 4,45 → 431,9 → 44 248,8 (ölçek ×10 → logit ×100; Sezgi'deki ikinci kuvvet). QK-norm ile 3,6-3,9 kalır; en kötü durum (*q* = *k*) tam 8,0000'dır. Elle örnek (*d*ₕ = 4): normlu logit −1,0, normsuz −4,5; ölçek 100 ile −45 000 ve −1,0 (Örnek 2).

```
=== 5. Logit ölçeği ve dikkat entropisi ===
64 anahtar, skorlar s*u (u ~ N(0,1)); düzgün dağılımın entropisi ln 64 = 4.1589
  s =    0.0: en büyük logit    -0.00, entropi 4.1589, en büyük ağırlık 0.0156
  s =    1.0: en büyük logit     2.83, entropi 3.5120, en büyük ağırlık 0.1609
  s =    3.0: en büyük logit     8.50, entropi 0.9905, en büyük ağırlık 0.7853
  s =   10.0: en büyük logit    28.32, entropi 0.0036, en büyük ağırlık 0.9996
  s =   30.0: en büyük logit    84.96, entropi 0.0000, en büyük ağırlık 1.0000
  s =  100.0: en büyük logit   283.21, entropi 0.0000, en büyük ağırlık 1.0000
  alpha = 0.5: sonlu fark dH/dalpha = -0.658369; -alpha*Var_p(u) = -0.658369
dH/dalpha farkı: 1.46e-10 (eşik 1e-06) GEÇTİ
  alpha = 2.0: sonlu fark dH/dalpha = -1.380940; -alpha*Var_p(u) = -1.380940
dH/dalpha farkı: 1.01e-10 (eşik 1e-06) GEÇTİ
  alpha = 8.0: sonlu fark dH/dalpha = -0.013509; -alpha*Var_p(u) = -0.013509
dH/dalpha farkı: 5.04e-11 (eşik 1e-06) GEÇTİ
```

Bölüm 5: entropi *s* = 3'te 0,99, *s* = 10'da 0,004; sonlu fark ve −*α* Varₚ(*u*) 10⁻¹⁰ içinde eşit (Matematik 2, Adım 3).

```
=== 6. Adam: epsilon ve beta2 ===
Adam adımı (bias düzeltmesi yok, durağan): Delta = m / (sqrt(v) + eps); sabit gradyan g için m = g, v = g^2.
  g = 1e-02: Delta/Delta_ideal -> eps=1e-08: 1.0000  eps=1e-15: 1.0000
  g = 1e-04: Delta/Delta_ideal -> eps=1e-08: 0.9999  eps=1e-15: 1.0000
  g = 1e-06: Delta/Delta_ideal -> eps=1e-08: 0.9901  eps=1e-15: 1.0000
  g = 1e-08: Delta/Delta_ideal -> eps=1e-08: 0.5000  eps=1e-15: 1.0000
  g = 1e-10: Delta/Delta_ideal -> eps=1e-08: 0.0099  eps=1e-15: 1.0000
Uzun süre g = 1 olan bir parametrede gradyan aniden 10 olur ve sürer (m ve v durağan başlar: m = 1, v = 1):
  beta2 = 0.999: ilk adımda |Delta| = 1.812; 60 adımdaki tepe 5.202; 60. adım 3.838 (kararlı değer 1)
  beta2 = 0.99: ilk adımda |Delta| = 1.347; 60 adımdaki tepe 2.131; 60. adım 1.475 (kararlı değer 1)
  beta2 = 0.95: ilk adımda |Delta| = 0.779; 60 adımdaki tepe 1.110; 60. adım 1.022 (kararlı değer 1)
```

```
=== 7. Kritik batch boyutu (Kaplan 2001.08361, (5.1)-(5.2), (1.4)) ===
(S/Smin - 1)(E/Emin - 1) = 1, E = B*S, Bcrit = Emin/Smin  =>  S = Smin(1 + Bcrit/B), E = Emin(1 + B/Bcrit)
örnek: Bcrit = 200 dizi, Smin = 1000 adım, Emin = 200000 dizi
  B =    25: S =     9000 adım ( 9.00 Smin); E =    225000 dizi ( 1.12 Emin)
  B =    50: S =     5000 adım ( 5.00 Smin); E =    250000 dizi ( 1.25 Emin)
  B =   100: S =     3000 adım ( 3.00 Smin); E =    300000 dizi ( 1.50 Emin)
  B =   200: S =     2000 adım ( 2.00 Smin); E =    400000 dizi ( 2.00 Emin)
  B =   400: S =     1500 adım ( 1.50 Smin); E =    600000 dizi ( 3.00 Emin)
  B =  1600: S =     1125 adım ( 1.12 Smin); E =   1800000 dizi ( 9.00 Emin)
  B =  6400: S =     1031 adım ( 1.03 Smin); E =   6600000 dizi (33.00 Emin)
B = Bcrit: tam 2 Smin adım ve 2 Emin örnek.
Bcrit(L) = B* / L^(1/alpha_B), B* = 2e8 token, alpha_B = 0,21 (kayıp Kaplan'ın WebText2 token nat'ı):
  L = 4.0: Bcrit = 2.717e+05 token
  L = 3.0: Bcrit = 1.069e+06 token
  L = 2.5: Bcrit = 2.547e+06 token
  L = 2.0: Bcrit = 7.371e+06 token
  L = 1.5: Bcrit = 2.901e+07 token
  kayıp %13 düşünce Bcrit oranı: 1.941 (Kaplan: ~2 kat)
```

```
=== 8. bfloat16'da birikim: ağırlık güncellemesi kaybolur ===
bfloat16: 8 bit anlam (7 açık bit); eps = 2^-7 = 0.0078125; float32 eps = 1.192e-07
1000 kez w += 0,001: saf bfloat16 -> 1.0000; float32 -> 2.0000; float32 ana ağırlık -> bf16 kopya 2.0000
w = 1 civarında bf16 aralığı: 0.00781
1 + 0,003 bfloat16'da = 1.0000 (adımın yarısından küçük: yuvarlanıp 1'e döner)
10000 x 0,001 ardışık bf16 toplamı = 0.500; float32 toplamı = 10.000; bf16 girdi, float32 birikim = 9.995
```

```
=== 9. MoE yük dengeleme kaybı: L_dengeli = alpha * N * sum_i f_i * P_i ===
  dengeli (f = P = 1/4)     : N * sum f*P = 1.000; kayıp = 0.01000
  hafif dengesiz            : N * sum f*P = 1.200; kayıp = 0.01200
  çöküş (hepsi uzman 0)     : N * sum f*P = 4.000; kayıp = 0.04000
router logit [2.0, 1.0, 0.0, -1.0]; P = [0.6439, 0.2369, 0.0871, 0.0321]; f = [0.7, 0.2, 0.1, 0.0]
gradyan dL/dlogit = [0.004975, -0.002907, -0.001418, -0.00065] (en yüklü uzmanda artı: logit'i azaltmak kaybı düşürür)
  gradyan inişi 1. adım: P = [0.6355, 0.2432, 0.0888, 0.0325]
  gradyan inişi 2. adım: P = [0.6269, 0.2496, 0.0905, 0.033]
  gradyan inişi 3. adım: P = [0.6181, 0.2562, 0.0922, 0.0335]
```

```
=== 10. Çizelgeler: kosinüs ve WSD (warmup-stable-decay) ===
adım sayısı 300, lr_max 0.001, lr_min 0.0001, ısınma 30
adım   kosinüs     WSD
   0  3.333e-05  3.333e-05
  29  1.000e-03  1.000e-03
  30  1.000e-03  1.000e-03
  60  9.729e-04  1.000e-03
 120  7.750e-04  1.000e-03
 150  6.281e-04  1.000e-03
 239  2.087e-04  1.000e-03
 240  2.053e-04  1.000e-03
 270  1.271e-04  5.500e-04
 299  1.000e-04  1.150e-04
toplam öğrenme oranı (kosinüs) = 0.1645; (WSD) = 0.2590
```

Bölüm 6-10: Adam (Örnek 3), kritik batch tablosu (Örnek 4), bfloat16 (Örnek 5), MoE kaybı ve çizelgeler elle örneklerle aynı sayıları verir. bfloat16'da bin kez +0,001 toplamı 1,0000'da kalır; 10 000 terimlik ardışık toplam 0,500'de takılır.

```
=== 11. Bilerek kararsızlık: 300 adım, kırpma 1,0, AdamW(0,9; 0,95), eps 1e-8; kararlı referans lr 0.001 ===
  koşu bitti: taban, lr 1e-3 (27 s)
  koşu bitti: taban, lr 3e-3 (26 s)
  koşu bitti: QK-norm+z, lr 3e-3 (32 s)
  koşu bitti: taban, lr 1e-2 (27 s)
  koşu bitti: QK-norm, lr 1e-2 (31 s)
  koşu bitti: z-kaybı, lr 1e-2 (27 s)
  koşu bitti: QK-norm+z, lr 1e-2 (32 s)
koşu                        | adım | en iyi | son    | son 20 | tepe att | min    | tepe   | tepe   | son 20 | sıç | en büyük
                            |      | dogr.  | dogr.  | eğitim | logit    | entmin | gnorm* | |z_out| | ln Z   | çık | sıçrama
taban, lr 1e-3              |  300 |  3.336 |  3.336 |  2.773 |     27.1 |  1.423 |   6.33 |   15.2 |   9.64 |   0 |  0.12
taban, lr 3e-3              |  300 |  3.754 |  3.750 |  3.570 |    221.0 |  0.052 |   3.11 |   15.1 |   9.64 |   0 |  0.11
QK-norm+z, lr 3e-3          |  300 |  3.558 |  3.554 |  3.251 |     10.1 |  1.206 |   1.86 |   15.9 |   9.73 |   0 |  0.10
taban, lr 1e-2              |  300 |  4.400 |  4.399 |  4.360 |   2288.0 |  0.003 |   6.19 |   17.6 |   8.87 |   0 |  0.10
QK-norm, lr 1e-2            |  300 |  3.678 |  3.676 |  3.438 |     13.5 |  0.565 |   0.68 |   20.5 |  10.24 |   0 |  0.12
z-kaybı, lr 1e-2            |  300 |  4.229 |  4.227 |  4.192 |   2240.0 |  0.004 |   1.34 |   17.6 |   8.91 |   0 |  0.12
QK-norm+z, lr 1e-2          |  300 |  3.728 |  3.727 |  3.476 |     14.1 |  0.744 |   1.48 |   20.4 |   9.67 |   0 |  0.12
* gnorm: adım 20'den sonra (ilk adımlarda gradyan normu 6-7 ile başlar)

adım başına istatistikler (taban lr 1e-2 | QK-norm+z lr 1e-2):
adım | kayıp        | att logit      | min entropi  | gnorm        | güncelleme/ağırlık
   0 |  6.98  6.99 |    0.9    4.9 |  4.55  4.09 |  6.72  6.47 | 1.22e-02 1.17e-02
  10 |  5.73  5.72 |   20.0    7.3 |  2.02  3.05 |  1.87  0.75 | 3.80e-02 3.12e-02
  20 |  5.66  5.60 |  172.0    8.0 |  0.18  2.48 |  0.98  1.48 | 4.17e-02 2.88e-02
  30 |  5.53  5.36 |  374.0    8.7 |  0.05  1.80 |  0.53  0.69 | 2.76e-02 2.78e-02
  40 |  5.37  5.05 |  462.0    9.7 |  0.04  1.37 |  0.41  0.52 | 1.73e-02 2.94e-02
  60 |  5.04  4.69 |  812.0   11.1 |  0.06  1.22 |  0.34  0.35 | 1.78e-02 1.64e-02
 100 |  4.84  4.40 | 1536.0   12.8 |  0.01  0.81 |  0.31  0.28 | 2.24e-02 1.95e-02
 200 |  4.52  3.81 | 2080.0   13.6 |  0.01  0.91 |  0.38  0.23 | 1.17e-02 1.30e-02
 299 |  4.26  3.38 | 1944.0   13.6 |  0.00  0.80 |  0.38  0.22 | 3.55e-03 3.92e-03

gradyan RMS (= gnorm / sqrt(N), N = 11,015,040), son adım, taban lr 1e-2: 1.16e-04; Adam eps = 1e-8 bunun 8.6e-05 katı
```

**Bölüm 11'i oku.** Tablonun anlamı: sütunlar "en iyi doğrulama" ve "son 20 eğitim" model kalitesini; "tepe att logit" ve "min entmin" dikkatin durumunu; "tepe gnorm" gradyan normunu (adım 20'den sonra); "son 20 ln Z" çıkış kaymasını verir.

- **Kararsızlık yavaş ıraksamadır, sıçrama değildir.** Hiçbir koşuda 0,3 natı aşan tek adımlık sıçrama yok (sütun "sıç çık": hepsinde 0). 2309.14322 dipnot 1 de bu ayrımı yapar: makale yavaş ıraksamaya odaklanır, kayıp sıçramalarına değil (§4). Bizim koşularda da kayıp "düşer", yalnız çok daha yavaş.
- **Taban, *η* = 10⁻²:** en büyük dikkat logit'i 2288, en düşük başlık entropisi 0,003 nat (düzgün için 4,56); son 20 adımın eğitim kaybı 4,360 ve doğrulama 4,400. Aynı modelde *η* = 10⁻³ ile en büyük logit 27,1 ve doğrulama 3,336. Adım adım tabloda taban için en büyük logit adım 10'da 20, 20'de 172, 60'ta 812, 100'de 1536: kayıp bir zaman sonra durur.
- **QK-norm:** aynı *η* = 10⁻²'de en büyük logit 13,5, en düşük entropi 0,565 ve doğrulama 3,678 (taban 4,400). Logit 8'i aşıyor: sınır *g*²√(*d*ₕ) ve 13,5/8 = 1,69 = *g*² olduğundan en büyük kazanç en az 1,30'a çıkmış (Matematik 3, Adım 2). QK-norm sınırı kesin yapmaz; büyümeyi ikinci dereceden bağımlılıktan kurtarır.
- **z-kaybı tek başına:** `λ_z = 10^(−4)` ile *η* = 10⁻²'de en büyük logit 2240, entropi 0,004: dikkat çöküşü aynı. Doğrulama 4,229 (taban 4,400): 0,17 nat daha iyi, ama çöküş çözülmedi ve tek tohumlu bir fark olduğundan bir mekanizma iddia etmiyoruz. Neden çözülmedi: z-kaybı *çıkış* logit'ine etki eder, dikkat logit'ine değil (Matematik 4).
- **QK-norm + z-kaybı:** *η* = 3×10⁻³'te doğrulama 3,558 (taban 3,754); *η* = 10⁻²'de 3,728 (yalnız QK-norm 3,678). İkisini birleştirmek bu ölçekte QK-norm'a anlamlı bir şey katmıyor (fark 0,05 nat sınırında, tek tohum). Çıkış tarafındaki etkisi küçük: son 20 adımda ortalama ln *Z* QK-norm'lu koşuda z-kaybıyla 10,24'ten 9,67'ye iner (−0,57); QK-norm'suz tabanda 8,87 ile 8,91 (değişmez). Bütün koşularda ln *Z* başlangıçtaki 7'den 8,9-10,2'ye kayar: z-kaybı `λ_z = 10^(−4)` ile bu kaymayı durdurmaz.
- **Gradyan RMS:** 1,16×10⁻⁴; *ε* = 10⁻⁸ bunun 8,6×10⁻⁵ katıdır. Bu ölçekte *ε*'un hiçbir rolü yok (Matematik 6, Adım 1); makalenin gözlemi 4,8 milyar parametre ve *η* = 0,3 içindi.

```
=== 12. Çizelge: WSD ve kosinüs (kararlı lr 1e-3) ===
  koşu bitti: WSD, lr 1e-3 (27 s)
  taban, lr 1e-3  : adım 150 eğitim kaybı 3.3130; adım 299 eğitim 2.7514; doğrulama en iyi 3.3363, son 3.3356
  WSD, lr 1e-3    : adım 150 eğitim kaybı 3.2999; adım 299 eğitim 2.5839; doğrulama en iyi 3.3207, son 3.3190
```

**Bölüm 12 (WSD).** Kararlı *η* = 10⁻³'te WSD 2,584 eğitim kaybına ve 3,319 doğrulamaya ulaşır; kosinüs 2,751 ve 3,336 (eğitim kayıpları son 10 adımın ortalamasıdır). Fark küçük (0,017 nat doğrulama; tek tohum, bu yüzden "WSD daha iyi" demiyoruz). Eğitim kaybı farkı (0,17) daha büyük, ama bunun nedeni WSD'nin toplam öğrenme oranının 1,57 kat fazlası (0,259'a karşı 0,164) ve aşırı öğrenme (6 epoch, dropout yok): eğitim kaybı fazla öğrenilen veriyi de ölçer.

```
=== 13. Adam beta2 (taban, lr 1e-2) ===
  koşu bitti: taban, lr 1e-2, beta2 0,999 (26 s)
taban, lr 1e-2              |  300 |  4.400 |  4.399 |  4.360 |   2288.0 |  0.003 |   6.19 |   17.6 |   8.87 |   0 |  0.10
taban, lr 1e-2, beta2 0,999 |  300 |  4.829 |  4.828 |  4.850 |   7744.0 |  0.003 |  29.64 |   13.2 |   7.89 |   0 |  0.14
```

**Bölüm 13 (*β*₂).** Aynı tabanda *β*₂ = 0,95 yerine 0,999: en büyük logit 2288'den 7744'e, tepe gradyan normu (adım 20 sonrası) 6,19'dan 29,64'e, doğrulama 4,400'dan 4,829'a çıkar. Matematik 6'daki bayat *v* etkisiyle yönce uyumlu (bu gözlem tek tohumlu; mekanizmayı bu deney kanıtlamaz).

```
=== 14. Kurtarma: bozuk veri parçası (batch 120-127, hedefler rastgele), lr 1e-3, kontrol noktası her 25 adım ===
  koşu bitti: bozuk, kurtarma yok (27 s)
  koşu bitti: bozuk, dön, atlama yok (32 s)
  koşu bitti: bozuk, dön + 8 atla (28 s)
  koşu bitti: taban lr 1e-2, dön + 8 atla (27 s)
koşu                         | geri alma olayları (adım, dönülen kontrol noktası, batch, kayıp, hareketli ort.)
bozuk, kurtarma yok          | []
bozuk, dön, atlama yok       | [(120, 100, 120, 9.92, 3.6), (120, 100, 120, 9.94, 3.6), (120, 100, 120, 9.97, 3.6)]
bozuk, dön + 8 atla          | [(120, 100, 120, 9.92, 3.6)]
taban lr 1e-2, dön + 8 atla  | []

koşu                         | en iyi dogr. | son dogr. | adım 100-119 | adım 120-149 ort. eğitim kaybı | adım 280-299
taban, lr 1e-3               |       3.3363 |    3.3356 |        3.598 |                          3.420 |       2.773
bozuk, kurtarma yok          |       3.4162 |    3.4142 |        3.598 |                          6.282 |       3.038
bozuk, dön, atlama yok       |       3.4204 |    3.4179 |        3.598 |                          6.242 |       3.036
bozuk, dön + 8 atla          |       3.3443 |    3.3439 |        3.598 |                          3.417 |       2.756
taban, lr 1e-2               |       4.4005 |    4.3986 |        4.796 |                          4.762 |       4.360
taban lr 1e-2, dön + 8 atla  |       4.4005 |    4.3986 |        4.796 |                          4.762 |       4.360

şekiller: 0011_kosu_karsilastirma.png, 0011_cizelge_ve_batch.png, 0011_kurtarma.png
tepe GPU belleği: 2.12 GiB
```

**Bölüm 14 (kurtarma).** Veri parçası 120-127. batch'te bozuk (hedefler rastgele). (1) Kurtarma yok: bozuk batch'lerde kayıp 9,9'a çıkar, 120-149 adımları ortalaması 6,28; sonunda doğrulama 3,414 (referans 3,336). (2) Dön ama atlama: aynı batch üç kez aynı sıçramayı üretir (kayıp 9,92; 9,94; 9,97 ve hareketli ortalama 3,60) ve geri alma hakkı biter; sonuç kurtarmasızla aynı (3,418). (3) Dön ve 8 batch atla: tek geri alma olayı; 120-149 ortalaması 3,417 (referans 3,420) ve doğrulama 3,344, yani referansın 0,008 nat üstünde. (4) Aynı kuralı *η* = 10⁻² tabanına uygulayınca *hiç olay çıkmaz* (boş liste): kayıp hiçbir adımda ortalamasının 1,35 katına çıkmıyor; kural yavaş ıraksamayı görmez. Yavaş ıraksamayı görmek için dikkat istatistikleri gerekir (Matematik 11).

![Yüksek öğrenme oranında taban ve QK-norm'lu sürümlerin kayıp, en büyük dikkat logit'i, entropi, gradyan normu, güncelleme oranı ve ln Z eğrileri](gorsel/k3-sek-03.png)

*Şekil 3. Beş koşu, 300 adım: taban *η* = 10⁻³ (mavi, kararlı referans), taban *η* = 10⁻² (kırmızı), QK-norm (yeşil), yalnız z-kaybı (mor), QK-norm + z-kaybı (turuncu); son dört *η* = 10⁻². Üst sıra: eğitim kaybı; en büyük dikkat logit'i (log eksen; QK-norm'suz iki koşu 2000'in üstüne çıkar, QK-norm'lular 13-14'te durur); en düşük başlık entropisi (QK-norm'suz iki koşu 0,01'in altına iner). Alt sıra: gradyan normu (kırmızı eğride 6'ya varan zirveler; QK-norm'lu iki eğri 0,2 civarında düz kalır); güncelleme/ağırlık oranı; ortalama ln *Z* (bütün koşularda 7'den 8,9-10,2'ye kayar).*

![Bozuk veri parçasında üç kurtarma politikasının eğitim ve doğrulama kaybı eğrileri](gorsel/k3-sek-04.png)

*Şekil 4. Bozuk veri parçası (120-127. batch). Mavi: referans. Turuncu: kurtarmasız; yeşil: kontrol noktasına dön, atlama yok (turuncuyla üst üste biner: aynı batch'e üç kez girip sonra dördüncüde kabul eder); kırmızı: dön ve 8 batch atla (mavinin üzerinde, 120. adımda sıçrama yok). Sağ panelde doğrulama kaybı bozuk batch'lerden sonra 150. adıma kadar yüksektir ve 0,08 natlık kalıcı bir fark bırakır; atlayan koşuda fark 0,008.*

![Kosinüs ve WSD çizelgeleri; adım ve örnek sayısının batch boyutuna göre değişimi](gorsel/k3-sek-05.png)

*Şekil 5. Sol: kosinüs ve WSD çizelgeleri (*T* = 300, *W* = 30, *η*ₘₐₓ = 10⁻³); WSD son 60 adımda sönümler. Sağ: `S/S_min = 1 + B_(crit)/B` ve `E/E_min = 1 + B/B_(crit)` (log-log); `B = B_(crit)`'de ikisi de 2'dir.*

### Sık yapılan hatalar

**Hata 1: Yalnız kayıp eğrisine bakmak.** Belirti: koşu "düşüyor", ama taban *η* = 10⁻²'te son 20 adımda eğitim kaybı 4,360 ve doğrulama 4,400; kararlı referans 3,336. Neden: en büyük dikkat logit'i 2288'e, en düşük başlık entropisi 0,003'e çoktan inmiştir (kod bölüm 11); kayıp bunu ancak yavaşlayarak gösterir ve hiçbir adımda 0,3 natlık sıçrama yoktur. Düzeltme: altı istatistiği (gradyan normu, *r*ₜ, *s*ᵐᵃˣ, entropi, max |*z*|, ln *Z*) kaydet ve en azından *s*ᵐᵃˣ ile en düşük başlık entropisini her koşuda aynı grafiğe koy.

**Hata 2: Norm kırpmayı kararsızlığın çaresi saymak.** Belirti: kırpma 1,0 açık olduğu hâlde koşu çöker. Neden: bütün koşularda *τ* = 1 vardı; taban *η* = 10⁻² yine de 2288 logit'e ve 0,003 entropiye gitti. Kırpma gradyanın ölçeğini sınırlar; Adam ise gradyan ölçeğine neredeyse duyarsızdır (Önce hatırla, Soru 1) ve çöküşün kaynağı (*q*·*k*'nın ağırlıklara ikinci dereceden bağlılığı) gradyan büyüklüğü değildir. Düzeltme: kırpmayı koru (GPT-3 de kullanır), ama kaynağı ele al: QK-norm, daha düşük öğrenme oranı.

**Hata 3: z-kaybını her logit sorununa uygulamak.** Belirti: z-kaybı eklendi, dikkat yine çöküyor. Neden: z-kaybı yalnız *çıkış* logit'lerindeki kaymayı hedefler (Matematik 4). Yalnız z-kaybı olan koşuda en büyük dikkat logit'i 2240 ve entropi 0,004; QK-norm'suz tabandan farksız. Düzeltme: belirtiyi önce teşhis et (Matematik 11 tablosu): dikkat logit'i büyüyorsa QK-norm, ln *Z* ve |*z*| kayıyorsa z-kaybı. Bu ölçekte `λ_z = 10^(−4)` gradyanı (ln *Z* ≈ 10 için 2×10⁻³ *p*) küçüktür; etkisi küçük ölçekte zor görünür.

**Hata 4: QK-norm'un logit'i kesin sınırladığını sanmak.** Belirti: "QK-norm var, logit ≤ 8 olmalı" denir, ama ölçülen en büyük logit 13,5'tir. Neden: sınır (max |*g*ᵢ|)²√(*d*ₕ)'dir ve kazanç *g* öğrenilir, ağırlık sönümüne girmez. 13,5/8 = 1,69 = *g*² ⇒ en büyük kazanç ≥ 1,30. Düzeltme: bağımsız sınır gerekiyorsa kazancı sınırla ya da yumuşak kesme (Matematik 5) ekle; her durumda *s*ᵐᵃˣ'ı yine kaydet.

**Hata 5: Kontrol noktasına dönüp veri parçasını atlamamak.** Belirti: geri alma yapıldı, yine aynı yerde sıçrama. Neden: veri üretecinin durumu da geri yüklenir; aynı 120. batch tekrar çekilir. Kod bölüm 14'te "dön ama atlama" koşusu aynı sıçramayı üç kez yaşadı (kayıp 9,92; 9,94; 9,97), geri alma hakkı bitince bozuk parçayı eğitti ve doğrulama 3,418 oldu (kurtarmasız 3,414). Düzeltme: sıçramayı başlatan batch'ten itibaren *n* batch'i atla (burada 8); atlanan konumları saklamayı unutma, yoksa kontrol noktasından sonra tekrar çekilir.

**Hata 6: Kayıp oranı kuralını her kararsızlığa güvenmek.** Belirti: kurtarma düzeneği kurulu, ama koşu çöküyor ve hiç geri alma olayı yok. Neden: kural kayıbın hareketli ortalamasının 1,35 katını bekler; yavaş ıraksamada kayıp hiçbir adımda bunu yapmaz (kod bölüm 14, son satır: boş liste; *η* = 10⁻² tabanı 4,399'da kalır). Düzeltme: tetikleyiciyi yalnız kayba değil, *s*ᵐᵃˣ, gradyan normu ve en düşük entropiye de bağla; sıçrama kuralı ile rejim kuralı ayrı olsun.

**Hata 7: Tek tohumlu küçük farkı "kazanç" diye okumak.** Belirti: WSD ya da z-kaybı "daha iyi" çıkar. Neden: WSD ile kosinüs arasında doğrulama farkı 0,017 nat; QK-norm ve QK-norm+z arasında 0,05 nat. Bu koşular tek tohumludur ve eğitim kümesi 6 epoch yenir (dropout yok), yani doğrulama kaybı aşırı öğrenmeden de etkilenir. Düzeltme: en az üç tohum ya da hata çubuğu (Ders 0023); bu derste yalnız farkı birkaç kat aşan sonuçlar (2288 logit'e karşı 13,5; 4,400 doğrulamaya karşı 3,678) iddia edildi.

**Hata 8: Ağırlığı saf bfloat16 tutmak.** Belirti: eğitim yarı yolda "donar"; *r*ₜ kağıt üstünde 10⁻³ iken ağırlıklar değişmez. Neden: |*w*| ≈ 1'de bfloat16 adımının yarısı 0,0039'dur; 10⁻³ güncelleme yuvarlanıp kaybolur. Kod bölüm 8: bin kez +0,001 toplamı bfloat16'da 1,0000, float32'de 2,0000. Düzeltme: ana ağırlık ve eniyileyici durumu float32 (Ders 0008'in `egit` işlevi bunu `autocast` ile yapar: ağırlıklar float32 kalır, yalnız matris çarpımı bfloat16'dır).

**Hata 9: ε'u küçük modelde ayarlayıp büyüğe taşımak (ya da tersi).** Belirti: *ε* değiştirildi, hiçbir fark yok. Neden: bu modelde gradyan RMS'si 1,16×10⁻⁴, *ε* = 10⁻⁸'in 10⁴ katı; *ε* payda hiçbir rol oynamaz. 2309.14322'nin gözlemi 4,8 milyar parametre ve *η* = 0,3 içindi (gradyan RMS'si *ε* mertebesinde). Düzeltme: büyük ölçekte gradyan RMS'sini kaydet; *ε*'u RMS'nin en az 100 kat altında tut. Küçük ölçekteki "fark yok" sonucu büyük ölçek için kanıt değildir.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Çıkış logit'lerine z-kaybı eklendi: `L = CE + λ_z ln^2 Z`, `λ_z = 10^(−4)`. Bir token'da ln *Z* = 10. Logit gradyanının bileşenlerinin toplamı Σᵢ ∂*L*/∂*z*ᵢ kaçtır?

a) 0

b) 2×10⁻³

c) 10⁻³

d) 2×10⁻⁴

**Soru 2.** QK-norm'da başlık boyutu *d*ₕ = 16 ve eğitim sonunda kazançların en büyüğü maxᵢ |*g*ᵢ| = 2. RoPE norm sonrasında uygulanıyor. Dikkat logit'i için kesin üst sınır kaçtır?

a) 4

b) 8

c) 16

d) 64

**Soru 3.** Büyük bir modelde bir parametrenin gradyan RMS'si 3×10⁻⁸ ve Adam *ε* = 10⁻⁸ (sabit büyüklükte gradyan varsay). Adım, *ε* = 0 durumundaki adımın kaçta kaçıdır?

a) 0,25

b) 0,75

c) 0,97

d) 3,0

**Soru 4.** Bir koşunun kritik batch boyutu `B_(crit)` ve `B = B_(crit)/4` ile eğitiliyor. En az adım sayısına *S*ₘᵢₙ, en az örnek sayısına *E*ₘᵢₙ göre *S* ve *E* kaçtır?

a) *S* = 5 *S*ₘᵢₙ, *E* = 1,25 *E*ₘᵢₙ

b) *S* = 1,25 *S*ₘᵢₙ, *E* = 5 *E*ₘᵢₙ

c) *S* = 4 *S*ₘᵢₙ, *E* = *E*ₘᵢₙ

d) *S* = 2 *S*ₘᵢₙ, *E* = 2 *E*ₘᵢₙ

**Soru 5.** Saf bfloat16 ağırlık *w* = 4,0 ve Adam adımı Δ*w* = +0,02. Toplama sonrası *w* kaç olur? (`4 ≤ w < 8` aralığında bfloat16 sayıları arası 2²⁻⁷ = 0,03125.)

a) 4,02

b) 4,0 (güncelleme kaybolur)

c) 4,0625

d) 4,03125

### Kendin yap

1. **z-kaybı elle.** *z* = (3, 1, 0), doğru sınıf indis 0, `λ_z = 0,05`. (a) *Z*, ln *Z* ve *p*'yi bul. (b) `L = CE + λ_z ln^2 Z`'nin logit gradyanını `(1 + 2λ_z ln Z) p − y` ile hesapla. (c) Bütün logit'lere hangi *c* eklenirse ln *Z* = 0 olur? Yeni *z*'yi ve `Σ_j e^(z_j)`'yi yaz. **Cevap:**  (a) *e*³ = 20,085537, *e*¹ = 2,718282, *e*⁰ = 1; *Z* = 23,803819; ln *Z* = 3,169846; *p* = (0,843795; 0,114195; 0,042010). (Örnek 1 ile aynı *p*: *z* oradakinden 1 büyük, kayma *p*'yi değiştirmez.) (b) Çarpan 1 + 2·0,05·3,169846 = 1,316985. 1,316985 *p* = (1,111265; 0,150393; 0,055327); *y* = (1, 0, 0) çıkarılınca gradyan (0,111265; 0,150393; 0,055327). Toplam `0,316985 = 2λ_z ln Z`. Doğru sınıfın gradyanı *pozitif*: z-kaybı bu `λ_z`'da CE'yi (−0,156) aşar ve doğru logit'i de aşağı iter. `λ_z` küçük tutulduğunda (10⁻⁴) bu olmaz. (c) *c* = −ln *Z* = −3,169846. Yeni *z* = (−0,169846; −2,169846; −3,169846); `Σ e^(z_j) = 0,843795 + 0,114195 + 0,042010 = 1,000000`. *p* ve CE değişmez.
2. **Batch seçimi.** Bir koşu için *S*ₘᵢₙ = 5000 adım, *E*ₘᵢₙ = 10⁷ dizi (yani `B_(crit) = 2000`). (a) *B* = 500 için *S* ve *E*. (b) *B* = 8000 için *S* ve *E*. (c) En az adım sayısının %10 fazlasında (*S* ≤ 1,1 *S*ₘᵢₙ) kalmak için en küçük *B* ve karşılık gelen *E* kaçtır? Bunu istemek ne zaman akıllıcadır? **Cevap:**  (a) *S* = 5000(1 + 2000/500) = 25 000; *E* = 10⁷(1 + 0,25) = 1,25×10⁷. Hesap neredeyse minimum, adım 5 kat. (b) *S* = 5000(1 + 0,25) = 6250; *E* = 10⁷(1 + 4) = 5×10⁷. Adım yalnız 1,25 kat *S*ₘᵢₙ, hesap 5 kat *E*ₘᵢₙ. (c) `1 + B_(crit)/B ≤ 1,1` ⇒ `B ≥ 10 B_(crit) = 20 000`; *E* = 10⁷(1 + 10) = 1,1×10⁸, yani 11 *E*ₘᵢₙ. Kontrol: (1,1 − 1)(11 − 1) = 1. Adım sayısı kısıtı (örneğin kümenin kiralık süresi) hesap bütçesinden daha sıkıysa akıllıcadır; hesap sınırlıysa `B ≈ B_(crit)` (2 *S*ₘᵢₙ ve 2 *E*ₘᵢₙ) daha makuldür.
3. **bfloat16 ve Adam adımı.** Adam adımı ≈ *η* alınsın. (a) *w* = 0,5 saf bfloat16 ağırlığı için hangi *η* altında güncelleme tamamen kaybolur? (b) *w* = 0,02 için aynı eşik. (c) Kosinüs çizelgesinin sonunda *η* = 10⁻⁴ ise *w* = 0,5 ve *w* = 0,02 için ne olur? Çözüm ne? **Cevap:**  (a) 0,5 ∈ [2⁻¹, 2⁰): *e* = −1, ulp = 2⁻⁸ = 0,00390625; yarısı 0,001953. `η < 0,001953` ise *w* + *η*, *w*'ya yuvarlanır. (b) 0,02 ∈ [2⁻⁶, 2⁻⁵) = [0,015625; 0,03125): *e* = −6, ulp = 2⁻¹³, yarısı 2⁻¹⁴ = 6,1×10⁻⁵. (c) *η* = 10⁻⁴: *w* = 0,5 için `10^(−4) < 0,001953`, güncelleme kaybolur; *w* = 0,02 için 10⁻⁴ > 6,1×10⁻⁵, yaşar (ama ulp = 1,2×10⁻⁴'e yuvarlanır, yani adım 1,2×10⁻⁴ olur, %22 hatayla). Çözüm: ağırlığın ana kopyasını float32 tut, bfloat16'yı yalnız ileri ve geri hesabın kopyasında kullan (Aşama 3 Ders 0027; kod bölüm 8).

## Cevaplar

### Konu 1: Ön eğitim verisi ve veri hattı

#### Önce hatırla

**Soru 1.** Tokenizer yavaş bir Python döngüsüdür; eğitimde her adımda çalıştırmak GPU'yu bekletir. Metin bir kez token'lanır ve token numaraları dosyaya yazılır. Sözlük 65 536'dan küçükse her token 2 bayttır (2¹⁶ = 65 536); 0008'de *V* = 1024 idi. Sözlük bunu aşarsa `uint32` gerekir. Bu derste aynı fikri parça (shard) dosyalarına genişletiyoruz.

**Soru 2.** Aynı *T* uzunluklu dizide birden çok belge arka arkaya durur. Nedensel maske yalnız geleceği gizler; sorgu, önceki belgenin token'larına bakabilir. Belge maskesi `M_(ij) = [belge(i) = belge(j)] ∧ [j ≤ i]` yazar: sorgu yalnız kendi belgesinin önceki token'larını görür. Bu derste mask'ın kaç (sorgu, anahtar) çiftine izin verdiğini sayarız.

**Soru 3.** 450 adım × 64 dizi × 256 token = 7 372 800 token; eğitim verisi 411 158 token. Veri 17,9 epoch görüldü. Dropout 0,2 olmadan doğrulama kaybı 3,36'dan 3,93'e yükseldi: model veriyi ezberledi. Bu derste "kaç epoch zararsızdır" sorusunu aynı modelle ölçeriz.

#### Kendini sına

**Soru 1: c)** Doğru: *P* = *J*(*A*, *B*) = |*A* ∩ *B*|/|*A* ∪ *B*| = 2/6 = 1/3 (Bölüm 7.3). İlk iki seçenek paydayı yanlış kurar: birleşimde 6 eleman vardır, 4 ya da 8 değil. 2/3, kesişimde olmayan elemanların birleşime oranıdır.

**Soru 2: b)** Doğru: *s*ʳ = 0,6⁵ = 0,07776; (1 − 0,07776)²⁰ = 0,1981; *P* = 1 − 0,1981 = 0,8019 (Bölüm 7.4). 0,0778 tek bir bandın eşleşme olasılığıdır. 0,1981 hiçbir bandın eşleşmeme olasılığıdır. 0,6 tek bir hücrenin eşleşme olasılığıdır.

**Soru 3: d)** Doğru: *e* = *wD*/*n* = 0,15·200/25 = 30/25 = 1,20 (Bölüm 9). 8,0 *D*/*n*'dir (ağırlık unutulmuş). 0,83 *n*/(*wD*)'dir (ters). 0,019 *w* *n*/*D*'dir (paydaki ve paydadaki büyüklükler yer değiştirmiş).

**Soru 4: b)** Doğru: en uzun değişmemiş dizi 5 sözcüktür; bir *n*-gram'ın eşleşmesi için *n* ardışık değişmemiş sözcük gerekir: *n* ≤ 5 (Bölüm 11). *n* = 6 her pencerede en az bir değişmiş sözcük içerir; eşleşme olmaz. *n* = 13 hiçbir pencere bulamaz. "Hiçbiri" yalnız *n* ≥ 6 için doğrudur.

**Soru 5: c)** Doğru: C(n, 2) 2⁻⁶⁴ ≈ (10¹⁸/2)/1,845×10¹⁹ = 0,0271 (Bölüm 7.1). 0,0542 1/2 çarpanını unutur. 2,71, *n* = 10¹⁰ için değerdir. 5,4×10⁻¹¹, *n*/2⁶⁴'dür: bir belgenin başka bir belgeyle çakışma olasılığının üst sınırı; çift sayısı değildir.

### Konu 2: Ölçekleme yasaları ve hesap bütçesi

#### Önce hatırla

**Soru 1.** Çıktının *B* *m* hücresinin her biri *n* çarpma ve *n* toplama ister. Toplam 2*Bnm* FLOP. Parametre sayısı *nm* olduğundan, *B* token için token başına ve parametre başına 2 FLOP düşer. Ders 0007'de aynı sayım bütün modelin ileri geçişine uygulandı: 2*N* + 4*MTd* + 2*dV* token başına.

**Soru 2.** *D* = 450·64·256 = 7 372 800 token. 6*ND* = 6·10 616 832·7 372 800 = 4,696×10¹⁴ FLOP. Eğitim 27,3 s sürdü: 4,696×10¹⁴/27,3 = 1,72×10¹³, yani yaklaşık 17 TFLOP/s. Bu derste "6" çarpanının nereden geldiğini türetiriz.

**Soru 3.** *D* = 20*N* = 20·10 616 832 = 2,12×10⁸ token. Tekrar sayısı 2,12×10⁸/411 158 = 517 epoch. Ders 0009'da bulduğumuz sayı buydu. Bu derste "20"nin nereden geldiğini ve ne zaman geçerli olduğunu çıkarırız.

#### Kendini sına

**Soru 1: b)** Doğru: 6·7×10⁹·2×10¹² = 8,4×10²² (Matematik 1). 1,4×10²² çarpansız *ND*'dir. 2,8×10²² = 2*ND* yalnız ileri geçiştir. 5,6×10²² = 4*ND* yalnız geri geçiştir; ileri geçiş unutulmuş.

**Soru 2: a)** Doğru: `100^(0,5) = 10` ve `100^(0,73) = e^(0,73·4,605) = 28,8` (Matematik 3 ve 4, Adım 7). Kaplan bütçenin çoğunu model büyüklüğüne verir. İkinci seçenek üssü çarpan sanır. Üçüncü seçenek sırayı ters kurar. Dördüncü, *D* sabit kalsaydı geçerli olurdu; ama *C* = 6*ND* olduğundan *N* ve *D* birlikte büyür.

**Soru 3: c)** Doğru: *f*′(*N*) = 0 şartı `αAN^(−α−1) = βB(6/C)^β N^(β−1)` verir; *N* ile çarpınca `αAN^(−α) = βBD^(−β)` (Matematik 4, Adım 2). İlk seçenek üs türevlerini unutur: terimler eşit değil, üsle ağırlıklı olarak eşittir. İkinci seçenek *A* ve *B* katsayılarını atar. Dördüncüsü hem katsayıları hem üsleri atar.

**Soru 4: b)** Doğru: 1 + 6×10¹²/(3·3×10¹²) = 1 + 0,667 = 1,67 (Matematik 6). 3,00 paydaki 3'ü unutur: 1 + *Q*/*D*. 0,67 yalnız *Q*/(3*D*)'dir, 1 eklenmemiş. 2,00 *Q*/*D*'dir. Sonuç 1'den büyük: en iyi model, hesap-optimale göre daha küçüktür.

**Soru 5: d)** Doğru: *p*⁵ = 0,8⁵ = 0,32768 (Matematik 7). 0,800 tek token'dır. 0,672 1 − *p*⁵'tir: en az bir yanlışın olasılığı. 0,160 *p*/5'tir. Tam eşleşme ölçütü, *p* düzgün artsa bile eğriyi keskinleştirir; ama bağımsızlık tutmazsa (kod bölüm 11) keskinlik de azalır.

### Konu 3: Ön eğitimde kararlılık

#### Önce hatırla

**Soru 1.** *g* ← *g*·min(1, *τ*/‖*g*‖₂). Burada çarpan 1/4 = 0,25; yeni norm 1; yön değişmez. Norm eşiğin altındaysa gradyana dokunulmaz. Bu derste kırpma hep açıktır (*τ* = 1); yine de bir koşunun çökebildiğini göreceksin. Neden: Adam, gradyanın sabit bir çarpanına neredeyse duyarsızdır (*m̂*/√(*v̂*) oranı değişmez); kırpma yalnız adım adım değişen ölçeği düzeltir.

**Soru 2.** *r* = ‖Δ*θ*‖/‖*θ*‖ = 0,1/100 = 10⁻³. Bir adımda ağırlıkların göreli olarak ne kadar oynadığını ölçer. Gradyan normundan farkı: gradyan ölçeği kayıp yüzeyine ve ölçüye bağlıdır; oran, eniyileyicinin gerçekte yaptığı adımın büyüklüğüdür. Bu derste ikisini birlikte kaydederiz.

**Soru 3.** 1 işaret, 8 üs, 7 açık anlam biti (8 anlamlı bit). 1 civarında ardışık iki sayı arasındaki adım 2⁻⁷ = 0,0078125. 0,003, bu adımın yarısından (0,0039) küçüktür; en yakına yuvarlama 1,0 verir. Yani toplama sonuç değiştirmez. Matematik 9 bunu ağırlık güncellemesine uygular.

#### Kendini sına

**Soru 1: b)** Doğru: CE'nin gradyanı *p* − *y* olup toplamı 0'dır. z-kaybının gradyanı `2λ_z ln Z·p_i` ve Σ *p*ᵢ = 1; toplam 2·10⁻⁴·10 = 2×10⁻³ (Matematik 4, Adım 3-4). 0, yalnız CE'yi sayar. 10⁻³ türevdeki 2 çarpanını unutur. 2×10⁻⁴ ln *Z* çarpanını unutur.

**Soru 2: c)** Doğru: |*s*| ≤ (max |*g*ᵢ|)²√(*d*ₕ) = 4·4 = 16 (Matematik 3, Adım 2). 4, *g* = 1 içindir. 8 kazancı yalnız bir kez sayar (*g*√(*d*ₕ)). 64, √(*d*ₕ) yerine *d*ₕ kullanır. Sınır kazanca bağlıdır: kazanç büyürse QK-norm'un güvencesi gevşer.

**Soru 3: b)** Doğru: |*g*|/(|*g*| + *ε*) = 3/(3 + 1) = 0,75 (Matematik 6, Adım 1). 0,25 kaybedilen paydır (*ε*/(|*g*| + *ε*)). 0,97 yanlış büyüklükte bir *ε* ile (10⁻⁹ için 0,97 olurdu). 3,0 |*g*|/*ε* oranıdır; adım oranı 1'i aşamaz.

**Soru 4: a)** Doğru: `S = S_min (1 + B_(crit)/B) = 5S_min` ve `E = E_min (1 + B/B_(crit)) = 1,25E_min`; (5 − 1)(1,25 − 1) = 1 (Matematik 7, Adım 3). İkinci seçenek `B = 4B_(crit)` içindir. Üçüncüsü uçtaki doğrusal yaklaşımdır (4*S*ₘᵢₙ), "1 +" terimini atar. Dördüncüsü `B = B_(crit)` içindir.

**Soru 5: d)** Doğru: adımın yarısı 0,015625 ve 0,02 bundan büyük; en yakın sayı 4,03125'tir (Matematik 9, Adım 1). Uygulanan güncelleme 0,02 yerine 0,03125'tir (1,56 kat büyür). 4,02 bfloat16'da gösterilemez. 4,0 yarı adım eşiğinin altındaki güncellemeler içindir (örneğin 0,01). 4,0625 iki adım (2 × 0,03125) yukarıdır.

## Ders özeti

- MinHash'te iki kümenin imzasının eşit olma olasılığı Jaccard benzerliğine eşittir. Elle örnekte *A* = {0, 2, 3}, *B* = {2, 3, 5} için *J* = 2/4 = 0,5'tir. LSH'de *b* = 2, *r* = 2, *s* = 0,5 için aday olma olasılığı 0,4375'tir. FineWeb ayarında (*b* = 14, *r* = 8) *s* = 0,8 için 0,9235 çıkar; eşik 0,7079'dur. Sözcüklerin yalnız %5'i değişse bile kopyanın ancak %30'u yakalanır.
- İleri geçiş 2*N*, geri geçiş 4*N* FLOP'tur; toplam *C* ≈ 6*ND*'dir. (32, 64) girdili ve (64, 48) ağırlıklı doğrusal katmanda ileri 196 608, geri 393 216, toplam 589 824 FLOP'tur. Kaplan'ın veri ölçütüyle 10 621 824 parametreli model için *D* ≳ 7,9×10⁸ token gerekir; eldeki 411 158 token'ın yaklaşık 1925 katıdır.
- z-kaybı *λ*z ln²*Z*'dir. *z* = (2, 0, −1), *λ*z = 0,01 örneğinde *Z* = 8,756936, ln *Z* = 2,169846, çapraz entropi 0,169846 ve z-kaybı 0,047082 çıkar; gradyanın toplamı 2*λ*z ln *Z* = 0,043397'dir. Logit'lere +3 eklenince çapraz entropi değişmez, z-kaybı 0,267273 olur. *c* = 30 ile yumuşak kesme *z* = 60'ı 28,9208'e indirir.

## Gezinme

- Önceki ders: Derin Öğrenme 7.3 — Transformer ve sıfırdan GPT (yakında)
- Sonraki ders: Derin Öğrenme 7.5 — Çıkarım (yakında)
- Aşama dizini: [Derin Öğrenme 7 — Transformer, LLM ve görü-dil modelleri: dizin](https://rose-omer.github.io/ml-yol-haritasi/asama-7/index.html)
- Kod (depo): [https://github.com/rose-omer/ml-yol-haritasi](https://github.com/rose-omer/ml-yol-haritasi)

## Kaynaklar

Kaynak 1: [Penedo, Kydlíček, Ben Allal, Lozhkov, Mitchell, Raffel, Von Werra, Wolf — The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale](https://arxiv.org/abs/2406.17557) — Konu 1: (2406.17557). §3.2 metin çıkarma (WARC, trafilatura); §3.3 temel süzme (URL kara listesi, fastText skoru ≥ 0,65); §3.4 tekilleştirme (5-gram, 112 hash, 14 × 8); §3.5 C4 süzgeçleri; §3.6 sezgisel süzgeçler ve eşik seçimi; §3.7 nihai veri ve PII; §4 FineWeb-Edu (eğitsel puan, eşik 3, F1 %82); Ek E.1 MinHash parametreleri ve eşleşme olasılığı 1 − (1 − *s*⁸)¹⁴.

Kaynak 2: [Brown ve ark. — Language Models are Few-Shot Learners (GPT-3)](https://arxiv.org/abs/2005.14165) — Konu 1: (2005.14165). §2.2 ve Tablo 2.2 (veri karışımı ve epoch); Ek A (kalite sınıflandırıcısı, Pareto yeniden örnekleme, MinHashLSH); Ek B (örnekleme, paketleme, EOS); Ek C (13-gram bulaşma yöntemi). Konu 2: (2005.14165). §2.2: 300 milyar token ile eğitim. Konu 3: (2005.14165). §2.3 eğitim süreci; Ek B (Adam *β*₁ = 0,9, *β*₂ = 0,95, *ε* = 10⁻⁸, norm kırpma 1,0, kosinüs sönümü, batch artırma).

Kaynak 3: [Kaplan ve ark. — Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361) — Konu 1: (2001.08361). §4, denklem (4.4): `D ≳ (5×10³)N^(0,74)`. Konu 2: (2001.08361). §1.2 özet yasalar (1.1)-(1.5); §2.1 parametre ve hesap sayımı (2.1), (2.2), *C* ≈ 6*NBS*; Tablo 5 ve 6 (sabitler, `N_opt ∝ C^(0,73)`, `D_opt ∝ C^(0,27)`); Ek D.6 (öğrenme oranı çizelgeleri). Konu 3: (2001.08361). §1.2 denklem (1.4); §5.1 denklem (5.1) ve (5.2) (kritik batch boyutu).

Kaynak 4: [Hoffmann ve ark. — Training Compute-Optimal Large Language Models (Chinchilla)](https://arxiv.org/abs/2203.15556) — Konu 1: (2203.15556). Ek A, Tablo A1 (MassiveText karışımı ve epoch); *D*/*N* ≈ 20 kuralı Ders 0010'da türetilir. Konu 2: (2203.15556). §2 ilgili çalışma (Kaplan'dan farklar); §3.1-3.3 üç yaklaşım, denklem (1)-(4); §3.4 ve Tablo 1, 2, 3; §4 Chinchilla; Ek A (Şekil A1, çizelge uzunluğu); Ek D.2 denklem (10) ve sabitler; Ek F (FLOP sayımı).

Kaynak 5:  — Konu 1: Broder — On the resemblance and containment of documents (1997): MinHash'in kaynağı. Bu derste makale indirilmedi; ispat kendi başına yazıldı, numara verilmez.

Kaynak 6: [Yang ve ark. — Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer](https://arxiv.org/abs/2203.03466) — Konu 2: (2203.03466). Özet ve Algoritma 1 (µTransfer). Ayrıntı Ders 0011'de. Konu 3: (2203.03466). Tablo 3 (µP ve SP: Adam öğrenme oranı), Tanım 4.1 (Transformer'da 1/*d* dikkat).

Kaynak 7:  — Konu 2: Wei ve ark. (2022, ortaya çıkan yetenekler) ve Schaeffer ve ark. (2023, ölçüt seçimi): bu derste makaleler indirilmedi; adla anılır, numara verilmez. Matematik 7'deki hesap kendi başına yazıldı.

Kaynak 8: [Dehghani ve ark. — Scaling Vision Transformers to 22 Billion Parameters (ViT-22B)](https://arxiv.org/abs/2302.05442) — Konu 3: (2302.05442). §2 Model mimarisi, "QK Normalization" paragrafı ve denklem; Ek B (ölçeklenebilirlik, logit'lerin 50 000'e çıkması, Şekil 1 ve 11).

Kaynak 9: [Wortsman ve ark. — Small-scale proxies for large-scale Transformer training instabilities](https://arxiv.org/abs/2309.14322) — Konu 3: (2309.14322). §2.1 deney kurulumu; §3.1.1 dikkat logit büyümesi (Şekil 1 ve 2); §3.1.2 çıkış logit ıraksaması ve z-kaybı (Şekil 3 ve 4); §3.4 gradyan RMS ve AdamW *ε* (Şekil 11-13); §4 ilgili çalışma (*β*₂, uyarlamalı kararlılık sınırı).

Kaynak 10:  — Konu 3: PaLM (Chowdhery ve ark. 2022; z-kaybı ve kontrol noktasından dönüp batch atlama), Switch Transformer (yük dengeleme kaybı), MiniCPM (WSD çizelgesi) ve McCandlish ve ark. 2018 (gradyan gürültüsü ve kritik batch): bu derste makaleler indirilmedi; adla anılır, numara verilmez. İlgili türetmeler (Matematik 4, 7, 8, 10, 11) bu derste yazıldı ve kodla sınandı.

Takıldığın adımı yorumlara yaz; ders numarasını ve adımı belirt.
