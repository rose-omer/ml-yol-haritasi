# Derin Öğrenme 9.4 — Teknik yazarlık ve yayın: teknik yazı, şekil üretimi, Manim, Medium, proje

Derin Öğrenme Türkçe · Aşama 9 · Ders 9.4 · Okuma süresi: yaklaşık 253 dk

**Bu dersin sonunda:**

- Yazmanın öğrenmeye ve görünürlüğe katkısını söyler, tek okur kişiliği ve tek soruyla yedi başlıklı bir taslak kurar, Distill tarzının üç aracını kullanır, ek yazım emeğinin kaç okurda geri döndüğünü hesaplar, ölçümü doğru basamak sayısıyla raporlarsın.
- Soruya göre şekil türünü seçer, yazı boyutunu ve DPI'yi yayın ortamından hesaplar, renk körlüğüne uygun palet seçer, hata çubuğunun neyi gösterdiğini yazar, excalidraw ile mimari şema çizersin.
- Manim Community'yi kurar, sahne, nesne ve animasyon arasında seçim yapar, ValueTracker ile değişen değeri canlandırır, gradyan inişi ve nicemleme ızgarası için iki sahne çalıştırır, kalite bayraklarıyla dışa aktarırsın.
- Medium'da başlık, etiket ve dizi planlar, görüntülenme, okunma ve kaydetme sayılarını okur, okunma oranını standart hata ve güven aralığıyla verir, hedef için gereken görüntülenme sayısını hesaplarsın.
- Bir proje dersini yazıya çevirir, iki özgün şekil ve ölçüm tablosu üretir, yayımlar, 1., 7. ve 30. gün sayılarını izler, iki oran farkını z değeri ve Holm düzeltmesiyle yorumlarsın.
- Her konunun Python kodunu çalıştırır, çıktısını elle hesapladığın sayılarla karşılaştırırsın.

## Bu derste

- Konu 1: Teknik yazı ve Distill tarzı anlatım
- Konu 2: Şekil üretimi: matplotlib ve excalidraw
- Konu 3: Manim ile algoritma animasyonu
- Konu 4: Medium'da yayın ve okur büyütme
- Konu 5: Proje: üretim projesinden teknik yazı yayımlamak

## Konu 1: Teknik yazı ve Distill tarzı anlatım

### Önce hatırla

Önceki derslerden üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 0001).** Keshav makale okurlarına üç geçiş önerir. Aynı makalede yazara hangi uyarıyı yapar?

**Soru 2 (Ders 0008).** Bir sonucu raporlarken "80,6" yazmak neden yetmez? Ders 0008 hangi biçimi önerir?

**Soru 3 (Ders 0007).** Bir ablation satırında iki bileşen birlikte çıkarıldı. Bu satırdan tek bileşenin katkısı okunur mu?

### Neden gerekli

Bu aşamada makale okudun, yeniden ürettin, deney tasarladın ve sonuçları istatistikle karşılaştırdın. Bu işler yazılmadıkça yalnız sende kalır. Bu ders, bir sonucu başkasının anlayacağı ve doğrulayacağı biçimde yazmayı öğretir.

Rachel Thomas "Why you (yes, you) should blog" (2017) yazısında mühendise blog yazmayı önerir. Aynı yazarın fast.ai'deki "Making Peace with Personal Branding" (Aralık 2017) yazısı bu gerekçeleri özetler ve ilk yazıya bağlantı verir. Gerekçeler iki gruba ayrılır:

- **Öğrenmeye katkı.** Yazmak bilgiyi düzenler. Bir konuyu başkasına anlatabilmek, onu anladığının iyi bir sınavıdır. Anlatamadığın yer, anlamadığın yerdir.
- **Görünürlüğe katkı.** Blog bir özgeçmiş gibi çalışır. İş teklifi, konuşma daveti ve yeni tanışıklık getirebilir. Sık gelen bir soruyu yazıya çevirmek, aynı cevabı tekrar yazmaktan zaman kazandırır.

Thomas'ın okur tavsiyesi de önemlidir: ünlü uzmanlar için değil, yaklaşık altı ay önceki kendin için yaz. Yeni öğrendiğin şey tazedir. Uzman ise başlangıçta nerede takıldığını çoğu zaman unutmuştur.

Olah ve Carter (2017, "Research Debt") aynı sorunu alan düzeyinde görür. Bir konuyu araştırma düzeyinde öğrenmek dik bir dağa tırmanmaya benzer. Tırmanış ilerleme değildir; ödenmemiş bir borçtur. Kötü anlatılmış her fikir, her okurdan yeniden emek ister. İyi bir açıklama bu borcu öder. Bu dersin "matematik" bölümü, bu borcu basit bir maliyet modeline çevirir ve ek yazım emeğinin kaç okurda geri döndüğünü hesaplar.

Bu ders modülün temelidir. Ders 0013 şekil üretimini, Ders 0014 animasyonu, Ders 0015 Medium'da yayını, Ders 0016 bütün bunları bir projede işler.

### Sezgi

Bir yazıyı bir kez yazarsın. Onu çok kez okurlar. Yazarın harcadığı emek sabittir; okurların toplam emeği okur sayısıyla büyür. Olah ve Carter açıklama ile anlama arasındaki emeğe *yorum emeği* (interpretive labor) der (terimi Van Nostrand'ın 2015 yazısından alırlar) ve ikisinin birbirinin yerine geçtiğini söyler: yazar açıklamaya daha çok emek verirse her okur daha az emek verir.

![Bir yazar bir kez yazar, N okur ayrı ayrı anlamaya çalışır](gorsel/k1-sek-01.png)

*Şekil 1. Yorum emeği. Yazar emeği bir kez öder, her okur kendi anlama emeğini ayrı öder. Okur çoksa, *U*'yu küçültmek için *E*'yi artırmak toplamı düşürür.*

Olah ve Carter bu borcun dört biçimini sayar ("The Debt" bölümü):

- **Kötü anlatım (poor exposition):** önemli bir fikrin iyi bir açıklaması yoktur; her okur onu kendi başına çözer.
- **Sindirilmemiş fikir (undigested ideas):** fikir ilk çıktığı kaba hâliyle kalır; daha iyi bir benzetme ya da dil onu çok kolaylaştırırdı.
- **Kötü soyutlama ve gösterim (bad abstractions and notation):** ilk seçilen gösterim kötü olsa da kalıcı olur ve düşünmeyi biçimlendirir.
- **Gürültü (noise):** çok sayıda yazı çıkar; neyin okunmaya değer olduğunu ayırmak ve tek cümlelik özetini bulmak zorlaşır.

Bu dersin her kuralı bu dört biçimden birini hedefler. Okur kişiliği ve önce sonuç kuralı kötü anlatımı, ara adımlar sindirilmemiş fikri, gösterim tutarlılığı kötü gösterimi, tek soru kuralı gürültüyü azaltır. Olah ve Carter'ın tersine çevrilmiş adı *araştırma damıtması*dır (research distillation): bir fikri açık ve sezgi veren bir açıklamaya dönüştürmek. Onlara göre bu yüzeysel bir cila değildir; çoğu zaman fikrin kendisini dönüştürür ve özgün araştırma kadar derinlik ister. Ayrıca bir fikri açıklamak zor geliyorsa, açıklayan onu henüz tam anlamamış olabilir ("Clear Thinking" bölümü). Bu, Thomas'ın "anlatabilmek, anlamanın sınavıdır" gerekçesiyle aynı sonuca varır.

### Yöntem: adım adım

Bu bir uygulama becerisi dersidir. Bölümün iskeleti bir yöntemdir: yazıdan önce (adım 1-3), yazı sırasında (adım 4-10), yazıdan sonra (adım 11). İki yerde matematik var: yorum emeğinin başabaş noktası (adım 6) ve ölçümde basamak sayısı (adım 10). İkisini adım adım türetiyorum; kod ikisini de doğrular.

#### 1. Neden yazıyorsun: öğrenme ve görünürlük

Yazmaya başlamadan önce yazının sana ne kazandıracağını bil. Thomas'ın iki grubu bunu verir: öğrenme ve görünürlük. Pratik sonucu şudur: yazıyı öğrenmenin bir adımı say, öğrendikten sonraki bir iş sayma. Bir konuyu yazarken takıldığın yer, ders notuna "anlamadım" diye düşülecek yerdir. Ders 0005'teki araştırma günlüğü burada ham malzemedir: günlükteki her "şaşırdım" kaydı bir yazı adayıdır.

> **Sonuç: neden.** Yazı öğrenmenin sınavıdır (anlatamadığın yeri anlamamışsındır) ve görünürlük aracıdır (özgeçmiş, davet, tanışıklık). Takıldığın yer yazının en değerli paragrafıdır.

#### 2. Okur tanımı: tek okur kişiliği ve ön bilgi

"Herkes için" yazılan yazı kimse için yazılmaz. Tek bir okur kişiliği (reader persona) seç ve yazmadan önce bir kart olarak yaz. Kartta dört satır olsun:

![Tablo](gorsel/k1-tab-01.png)

Kart iki karar verdirir. Birincisi: "bildiği" satırındaki terimi tanımlama; tanımlarsan okur sıkılır. İkincisi: "bilmediği" satırındaki her terimi ilk geçişinde tanımla; tanımlamazsan okur kaybolur. Thomas'ın önerisi kartı doldurmanın kolay yoludur: kişi, altı ay önceki sensin. O zaman neyi bilmediğini hatırlıyorsun.

> **Sonuç: okur.** Tek okur, dört satırlık kart: kim, bildiği, bilmediği, okuduktan sonra yapabileceği. "Bilmediği" satırı, adım 11'deki tanımsız terim denetiminin listesidir.

#### 3. Yazının tek sorusu

Her yazı tek bir soruyu yanıtlar. Soruyu yazmadan önce bir cümleyle yaz; cevabını da bir cümleyle yaz. İki cümle yazamıyorsan konu henüz hazır değildir. Ders 0015'teki dizi planının da birimi budur: her yazının tek sorusu.

Sınama: soruyu başlığa koy. Kod bölümündeki iyi taslağın başlığı bir sorudur: "float32 matris çarpımı float64'ten kaç kat hızlı?" Cevap bir sayıdır ve "Ölçüm" başlığı altında, kanıtıyla (Tablo 1) durur. Yazıda bu soruya hizmet etmeyen paragraf, başka bir yazının taslağıdır; onu kes ve ayrı dosyaya koy.

> **Sonuç: tek soru.** Soru bir cümle, cevap bir cümle. Soru başlıkta, cevap kanıtıyla birlikte metinde. Soruya hizmet etmeyen paragraf başka yazıya gider.

#### 4. README'deki yazı şablonu

Yol haritasının README dosyası ("Medium yayın planı → Yazı şablonu") her yazı için yedi başlık verir. Şablon, okurun aklındaki soruların sırasını izler: neden okuyayım, kabaca nasıl, tam olarak ne, nasıl çalıştırırım, işe yarıyor mu, nerede bozulur, nereden doğrularım.

![Yazı şablonunun yedi başlığı ve her birinin sorusu](gorsel/k1-sek-02.png)

*Şekil 2. README'deki yazı şablonu. Yedi başlık okurun soru sırasını izler; "Ölçüm" iddianın kanıtını, "Sınırlar" kanıtın geçerlilik alanını verir.*

1. **Sorun:** bir cümle; okur neden okusun. Adım 3'teki tek soru buraya girer.
2. **Sezgi:** bir şekil ya da küçük örnek. Formülden önce resim gelir; okur formülü görünce neyi hesapladığını zaten bilir.
3. **Matematik:** yalnız gereken formül; her simge tanımlı (adım 8).
4. **Kod:** çalışır en kısa hâl; depo bağlantısı (adım 9).
5. **Ölçüm:** tablo ya da grafik; donanım ve sürüm yazılı (adım 10).
6. **Sınırlar:** yöntemin bozulduğu durum. Bu başlık yazının güvenilirliğini taşır; sınırı yazılmamış yöntem her yerde çalışıyor gibi okunur.
7. **Kaynaklar:** makale ve ders bağlantıları; makalede bölüm ve denklem numarasıyla.

Bu yol haritasının dersleri de aynı sırayı izler: hatırla, neden, sezgi, matematik, örnek, kod, hatalar. Fark şudur: ders bir öğretim aracıdır ve sınav, alıştırma içerir; yazı tek soruya cevap verir ve kısadır (README: 6-10 dakika okuma).

#### 5. Distill tarzı: açıklayıcı şekil, etkileşimli diyagram, ara adımlar

Distill (distill.pub), Olah ve Carter'ın "Research Debt" yazısında anlattığı ekosistemin dergisiydi: geleneksel olmayan, açıklama odaklı katkıları yayımladı ve etkileşimli yazı araçları sundu. Tarzın üç aracı var:

![Türetme kartı: 5. Distill tarzı: açıklayıcı şekil, etkileşimli diyagram, ara adımlar](gorsel/k1-tur-01.png)

*Türetme kartı: Distill tarzı: açıklayıcı şekil, etkileşimli diyagram, ara adımlar (adımlar numaralı).*

**Etkileşimli örnek.** Kaydırıcıyla okur sayısını *N* değiştir. Çubuklar iki yazım sürümünün toplam emeğini gösterir (değerler adım 6'daki elle örnekten).

![Okur sayısına göre iki sürümün toplam emeği](gorsel/k1-sek-03.png)

*Şekil 3. Etkileşimli diyagram. A: *E* = 240, *U* = 30 dakika; B: *E* = 360, *U* = 24 dakika. *N* = 20'de iki çubuk eşitlenir; *N* > 20'de B kazanır.*

(function () { var g = document.getElementById('d12-n'); if (!g) return; function ciz() { var N = Number(g.value), cA = 240 + 30 \* N, cB = 360 + 24 \* N, olcek = 440 / 2100; document.getElementById('d12-nd').textContent = N; document.getElementById('d12-a').setAttribute('width', Math.max(2, cA \* olcek)); document.getElementById('d12-b').setAttribute('width', Math.max(2, cB \* olcek)); document.getElementById('d12-at').setAttribute('x', 48 + cA \* olcek); document.getElementById('d12-bt').setAttribute('x', 48 + cB \* olcek); document.getElementById('d12-at').textContent = cA + ' dk'; document.getElementById('d12-bt').textContent = cB + ' dk'; document.getElementById('d12-k').textContent = cA < cB ? 'A daha az toplam emek ister.' : (cA > cB ? 'B daha az toplam emek ister.' : 'İki sürüm eşit: başabaş noktası.'); } g.addEventListener('input', ciz); ciz(); })();

**Distill bugün: örnek arşiv.** Distill editörleri 2 Temmuz 2021'de bir yıllık ara verdiklerini duyurdu ve aranın süresiz uzayabileceğini yazdı ("Distill Hiatus"). Gerekçeleri arasında gönüllü editörlerin tükenmesi, dergi olmanın getirdiği yük ve yazarların kendi sitelerinde yayımlamasının (self-publication) geleceğin yolu olduğu görüşü vardır. Aradan önce incelemede olan iki grafik sinir ağı (GNN) yazısı 2 Eylül 2021'de çıktı; o günden beri yeni yazı yayımlanmıyor. Bu ders için sonucu şudur: Distill bir yayın yeri değil, bir *örnek arşivi*dir. Yazını oraya gönderemezsin; ama oradaki yazıları açıklama tekniği için incelersin. Bir Distill yazısını okurken üç soru sor: (1) her şeklin tek bulgusu ne? (2) hangi parametreyi okur değiştirebiliyor ve neden o? (3) hangi türetmede ara adım gösterilmiş? Örnek olarak momentum üzerine "Why Momentum Really Works" (Goh, 2017) ve "How to Use t-SNE Effectively" (Wattenberg ve ark., 2016) yazılarına bak. Distill'in yazım kılavuzu ve şablonu hâlâ açıktır; ara duyurusu da yazarların bu şablonla yazmaya ve kendi yayımlamaya devam edebileceğini söyler.

> **Sonuç: Distill tarzı.** Açıklayıcı şekil (tek bulgu, tek cümle başlık), etkileşimli diyagram (okur parametreyi değiştirir), ara adımlar (her adımda kural). Distill 2021'den beri yeni yazı yayımlamıyor: arşivi örnek olarak oku.

#### 6. Ek yazım emeği ne zaman geri döner?

Şekil 1'i bir maliyet modeline çeviriyorum. Olah ve Carter "Interpretive Labor" bölümünde bu gözlemi (açıklama maliyeti sabit, anlama maliyeti okur sayısıyla çoğalır) *O*(*a* + *bN*) biçiminde yazar; burada sabitleri adlandırıp iki sürümü karşılaştırıyorum.

**Varsayımlar.** (V1) Her okur aynı *U* dakikayı harcar. (V2) *U*, okur sayısından bağımsızdır. (V3) Yazarın bir dakikası ile okurun bir dakikası eşit değerdedir. (V4) İki sürüm var: A (hızlı yazılmış) ve B (şekil ve ara adım eklenmiş); `E_B > E_A` ve `U_B < U_A`.

![Türetme kartı: 6. Ek yazım emeği ne zaman geri döner?](gorsel/k1-tur-02.png)

*Türetme kartı: Ek yazım emeği ne zaman geri döner? (adımlar numaralı, sonuç kutusu en altta).*

Modelin sınırı: gerçekte okurlar özdeş değildir. Bazıları ilk paragrafta bırakır; o okurun emeği *U*'dan azdır ama kazancı da sıfırdır. Bu yüzden ilk paragrafın sonucu vermesi gerekir (adım 7). Model yine de yön verir: ek emek okur başına birkaç dakika kazandırıyorsa *N*\* onlarla ölçülür; okur sayısı bunu geçerse şekil ve ara adım için harcanan saat geri döner.

#### 7. Paragraf yapısı: önce sonuç, bir cümlede bir fikir

Paragrafın ilk cümlesi paragrafın sonucudur. Sonraki cümleler kanıtı, ayrıntıyı ve sınırı verir. Okur ilk cümlede durursa yine sonucu almıştır. Bu, Keshav'ın "okurların çoğu tek geçiş yapar" uyarısının paragraf düzeyindeki karşılığıdır.

![Sonucu sona saklayan paragraf ile önce sonuç veren paragrafın karşılaştırılması](gorsel/k1-sek-04.png)

*Şekil 4. Aynı bilgi, iki düzen. Sağdaki ters piramitte her satır bir öncekinden daha az okur tarafından okunur; bu yüzden önem sırasıyla dizilir.*

İkinci kural: bir cümlede bir fikir. "ve", "ayrıca", "bunun da" ile bağlanan iki yargı iki cümle olur. Uzun cümle tek başına hata değildir, ama çoğu zaman iki fikrin işaretidir. Bu derste uzunluk için kaba bir eşik kullanıyoruz: 20 kelimeyi geçen cümle gözden geçirilir. Eşik bir kuraldır, bir kaynaktan gelmez; amacı işaretlemektir, cezalandırmak değil. Kod bölümündeki kötü taslağın ilk cümlesi 30 kelimedir ve dört fikir taşır: konu, kazanç, kazancın büyüklüğü, büyük modellere etkisi.

> **Sonuç: paragraf.** İlk cümle sonuçtur; sonra kanıt, ayrıntı, sınır. Bir cümle bir fikir; 20 kelimeyi geçen cümleyi gözden geçir.

#### 8. Formül yazımı: her simgenin tanımı ve gösterim tutarlılığı

Formül, okurun en yavaş okuduğu satırdır. Üç kural:

![Türetme kartı: 8. Formül yazımı: her simgenin tanımı ve gösterim tutarlılığı](gorsel/k1-tur-03.png)

*Türetme kartı: Formül yazımı: her simgenin tanımı ve gösterim tutarlılığı (adımlar numaralı).*

Simge çatışmasına bir örnek: bu dersin adım 6'sında *C* toplam emektir. NOTES.md'de *C* sınıf sayısıdır. Bu ders sınıflandırma içermediği için çatışma yoktur; ama aynı yazıda ikisi geçseydi biri değişmeliydi (ör. toplam emek *T*ₑₘₑₖ). Bu derste gerçek bir çatışma da var: *n* adım 8'de matris kenarıdır (*n* = 512), adım 10'da tekrar sayısıdır (*n* = 5, 15). İkisi tek yazıda geçseydi matris kenarı *d* ya da *n*ₘₐₜ olmalıydı. NOTES.md bu durumda alt simge önerir (Leaky ReLU eğimi `α_(leaky)` örneği).

> **Sonuç: formül.** Formülden hemen sonra her simge, birimiyle. Gösterim `asama-3/NOTES.md`'ye uyar; bir simge bir kavram. Okurun sorusuna gerekmeyen türetme yazıdan çıkar.

#### 9. Kod parçası seçimi: çalışır en kısa hâl ve depo bağlantısı

Yazıdaki kod okunmak içindir, depodaki kod çalıştırılmak için. Seçim kuralı:

![Türetme kartı: 9. Kod parçası seçimi: çalışır en kısa hâl ve depo bağlantısı](gorsel/k1-tur-04.png)

*Türetme kartı: Kod parçası seçimi: çalışır en kısa hâl ve depo bağlantısı (adımlar numaralı, sonuç kutusu en altta).*

#### 10. Ölçüm sunumu: tablo, donanım ve sürüm satırı

Bir ölçüm sayısı, nasıl ölçüldüğü yazılmadıkça yeniden üretilemez. Ölçümü üç parçayla ver:

1. **Tablo.** Satırlar karşılaştırılan koşullar, sütunlar ölçülen nicelikler. Her sütun başlığında birim ve özet türü: "ort ± s (ms)", "medyan (ms)". Ders 0008'deki gibi ±'nın ne olduğu (standart sapma mı, standart hata mı, güven aralığı mı) ve tekrar sayısı yazılır.
2. **Donanım satırı.** İşlemci ya da GPU, çekirdek ya da iş parçacığı sayısı, CPU/GPU ayrımı. Paylaşılan makinede ölçtüysen bunu da yaz.
3. **Sürüm satırı.** Python, kütüphane (NumPy, PyTorch, CUDA) sürümleri. Aynı kod iki sürümde farklı hızda çalışabilir. Betik bu satırı kendisi üretmelidir (`platform.python_version()`, `np.__version__`); elle yazılan sürüm eskir.

**Zamanlama ölçümünde özet seçimi.** Süre ölçümü simetrik bir gürültü taşımaz: başka bir iş işlemciyi aldığında süre yalnız uzar, kısalmaz. Bu yüzden ortalama ve *s* bir iki yavaş tekrardan çok etkilenir. Tabloya ortalamanın yanında medyanı ve en küçük süreyi de koy. En küçük süre "makine boşken bu kod ne kadar sürer?" sorusunun, medyan "tipik tekrar ne kadar sürer?" sorusunun cevabıdır. Hangisini oran için kullandığını yaz.

**Kaç basamak?** Bir sayıyı "12,7000 ± 0,2915" diye yazmak, *s*'yi dört basamak kesinlikte bildiğimizi ima eder. Bilmiyoruz: *s*'nin kendisi de bir tahmindir. Belirsizliğini türetiyorum.

**Varsayım.** Tekrarlar *x*₁, …, *x*ₙ bağımsız ve normal dağılımlıdır, *x*ᵢ ∼ 𝒩(*μ*, *σ*²). (Zamanlama verisi bunu tam sağlamaz; türetme bir büyüklük sırası verir. Kod sonucu benzetimle denetler.)

![Türetme kartı: 10. Ölçüm sunumu: tablo, donanım ve sürüm satırı](gorsel/k1-tur-05.png)

*Türetme kartı: Ölçüm sunumu: tablo, donanım ve sürüm satırı (adımlar numaralı, sonuç kutusu en altta).*

#### 11. Gözden geçirme listesi: belirsiz kelime, tanımsız terim, kanıtsız iddia

Taslak bittikten sonra, yayından önce bir tur gözden geçirme yap. Üç ana madde:

- **Belirsiz kelime.** "çok", "oldukça", "önemli ölçüde", "genellikle", "iyi", "kabaca": bunlar sayının yerine geçen kelimelerdir. Her birini ya bir sayıyla değiştir ya da sil. "Çok daha hızlı" yerine "2,7 kat hızlı (Tablo 1)".
- **Tanımsız terim.** Okur kartının "bilmediği" satırındaki her terim ilk geçişinde tanımlanır. Kısaltma ilk geçişinde açılır: "BLAS (Basic Linear Algebra Subprograms)". Türkçe terim ilk geçişinde İngilizcesiyle yazılır: "yorum emeği (interpretive labor)". Formüldeki her simge tanımlıdır (adım 8).
- **Kanıtsız iddia.** Karşılaştırma içeren her cümle ("daha hızlı", "daha iyi", "kazanç", "her zaman") bir kanıta bağlanır: tablo, şekil ya da kaynak numarası. Kanıt yoksa iddia ya kanıtlanır ya da yumuşatılır ("bu makinede, bu boyutta").

Bu üç madde makineyle kısmen denetlenebilir. Kod bölümündeki betik sekiz denetim yapar: uzun cümle, belirsiz kelime, kanıtsız iddia, tanımsız kısaltma, tanımsız simge, yasak gösterim (`\log`), eksik şablon başlığı, eksik künye (donanım/sürüm) satırı. Makine şunları denetleyemez; onları elle oku: ilk cümle sonucu veriyor mu, yazının tek sorusu var mı, şekil başlığı bulguyu söylüyor mu, sınırlar dürüst mü. En iyi elle denetim, taslağı okur kartındaki kişiye benzeyen birine okutmaktır.

> **Sonuç: gözden geçirme.** Belirsiz kelime → sayı ya da sil. Tanımsız terim → ilk geçişte tanım. Kanıtsız iddia → tablo, şekil ya da kaynak. Makine sekiz denetimi yapar; "önce sonuç" ve "tek soru"yu sen okursun.

### Elle örnek

#### Örnek 1: Şekil ve ara adım için iki saat değer mi?

Bir yazının ilk taslağı (A) 4 saatte bitti: `E_A = 240` dakika. Okur başına anlama süresi `U_A = 30` dakika. İki şekil ve ara adımlar eklemek 2 saat daha alıyor: `E_B = 360`. Bu sürüm okur başına 6 dakika kazandırıyor: `U_B = 24`.

- Başabaş: *N*\* = (360 − 240)/(30 − 24) = 120/6 = 20 okur.
- *N* = 10: `C_A = 240 + 10·30 = 240 + 300 = 540`. `C_B = 360 + 10·24 = 360 + 240 = 600`. A daha ucuz; fark 540 − 600 = −60 dakika.
- *N* = 20: `C_A = 240 + 600 = 840`. `C_B = 360 + 480 = 840`. Eşit; başabaş noktası.
- *N* = 500: `C_A = 240 + 15 000 = 15 240`. `C_B = 360 + 12 000 = 12 360`. Fark 2880 dakika, yani 48 saat. Denetim (adım 6.6): `(U_A − U_B)N − (E_B − E_A) = 6·500 − 120 = 3000 − 120 = 2880`. Eşit.

Okuma: yazar iki saat harcadı, okurlar toplam 50 saat kazandı; net kazanç 48 saat. Yazı 20'den fazla kişiye ulaşacaksa ek emek kendini öder.

#### Örnek 2: Beş gecikme ölçümünü raporlamak

Bir modelin çıkarım süresi beş kez ölçüldü (ms): 12,4; 12,9; 12,6; 13,1; 12,5.

- Toplam: 12,4 + 12,9 + 12,6 + 13,1 + 12,5 = 63,5. Ortalama: *x̄* = 63,5/5 = 12,7.
- Ortalamadan farklar (sapma, deviation) *x*ᵢ − *x̄*: −0,3; 0,2; −0,1; 0,4; −0,2. Denetim: toplamları 0.
- Kareler: 0,09; 0,04; 0,01; 0,16; 0,04. Toplam 0,34.
- *s*² = 0,34/(5 − 1) = 0,085. *s* = √(0,085) = 0,2915.
- SE = *s*/√5 = 0,2915/2,2361 = 0,1304.
- *s*'nin göreli belirsizliği (adım 10.5): 1/√8 = 0,354. Yani *s* yaklaşık 0,29 ± 0,10'dur; ikinci basamak bilgi taşımaz.
- Yuvarlama (adım 10.6): *s* = 0,2915'in ilk anlamlı basamağı 2, ondalık birinci basamakta. Tek basamak: 0,3. Ortalama da birinci ondalık basamağa: 12,7.
- Rapor satırı: **12,7 ± 0,3 ms (ort ± s, n = 5)**. Altına donanım ve sürüm satırı gelir.

#### Örnek 3: Kötü taslağı elle gözden geçirmek

Kod bölümündeki kötü taslağın beş cümlesi:

1. "Bu yazıda matris çarpımının hızını inceliyoruz ve float32 kullanmanın genellikle oldukça önemli bir hız kazancı sağladığını, bunun da özellikle büyük modellerde eğitimi ve çıkarımı çok daha verimli hâle getirdiğini gösteriyoruz."
2. "float32 her zaman float64'ten daha hızlıdır."
3. "GEMM işlemi BLAS kütüphanesinde yapılır."
4. "Süre $T = \log(F) / v$ ile kabaca tahmin edilir."
5. "Sonuçlar iyi çıktı."

- **Uzunluk** (boşlukla ayrılan parça sayısı): 1. cümle 30 kelime; 2. cümle 6; 3. cümle 5; 4. cümle 10 (formül parçaları da sayılır: `$T`, `=`, `\log(F)`, `/`, `v$`); 5. cümle 3. Ortalama (30 + 6 + 5 + 10 + 3)/5 = 54/5 = 10,8. Eşiği (20) yalnız 1. cümle geçer.
- **Belirsiz kelime** (7): genellikle, oldukça, önemli, çok, verimli (1. cümle); kabaca (4. cümle); iyi (5. cümle).
- **Kanıtsız iddia** (2): 1. cümle ("kazancı", "daha verimli") ve 2. cümle ("her zaman", "daha hızlı"). İkisinde de tablo, şekil ya da kaynak numarası yok. 5. cümle de bir iddiadır ama karşılaştırma kelimesi taşımaz; makine onu belirsiz kelime ("iyi") olarak yakalar.
- **Tanımsız kısaltma** (2): GEMM, BLAS. İkisinin de ilk geçişinden sonra açılım yok.
- **Tanımsız simge** (3): *T*, *F*, *v*. Formülde geçiyorlar, tanımları yok.
- **Gösterim** (1): `\log`; NOTES.md'ye göre ln olmalı. (Formülün kendisi de anlamsızdır: süre işlem sayısının logaritmasıyla büyümez. Bu bir içerik hatasıdır; makine bunu yakalayamaz.)
- **Şablon**: yedi başlığın hiçbiri yok (7 eksik). **Künye**: donanım ve sürüm satırı yok (2 eksik).

Toplam: 1 + 7 + 2 + 2 + 3 + 1 + 7 + 2 = 25 bulgu. Kod bu sayıları birebir bulmalı. İyi taslakta her kategoride 0 bulgu beklenir.

### Kod: gözden geçirme betiği ve ölçüm tablosu

Müfredatta bu dersin kodu yoktur. Yine de elle örnekler bir betikle doğrulanır. Betik dört iş yapar: yorum emeği modelini hesaplar, beş gecikme değerini raporlar ve *s*'nin belirsizliğini benzetimle denetler, gerçek bir ölçüm tablosu üretir (donanım ve sürüm satırıyla), iki taslağı sekiz denetimden geçirir. Ölçülen şey, iyi taslağın tek sorusudur: n = 512 kare matris çarpımında float32, float64'ten kaç kat hızlı?

Çalıştırma (proje kökünden):

```
asama-2/.venv/Scripts/python.exe asama-9/kod/0012_gozden_gecirme.py
```

Fonksiyonlar ve satırlar:

- **İlk satırlar:** `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `OMP_NUM_THREADS` ortam değişkenlerini 1 yapar. NumPy'nin kullandığı BLAS kütüphanesi iş parçacığı sayısını yüklenirken okur; bu yüzden ayar `import numpy`'den önce gelir. `setdefault` kullanıcı değeri önceden verdiyse onu korur. Tek iş parçacığı, başka işlerin çalıştığı makinede ölçümü daha kararlı yapar ve donanım satırına yazılır.
- `yorum_emegi()`: adım 6'nın formülleri. `N_yildiz = (E_B - E_A) / (U_A - U_B)` başabaş noktasıdır. Döngü *N* = 10, 20, 500 için iki toplamı ve farkı basar; elle örnek 1'in her satırı buradan doğrulanır.
- `yuvarla_rapor(x, s)`: adım 10.6'nın kuralı. `np.floor(np.log10(s))`, *s*'nin ilk anlamlı basamağının onluk konumudur (0,2915 için −1). `int(s / 10 ** us)` ilk basamağın kendisidir (2). Ondalık basamak sayısı −konum'dur; ilk basamak 1 ise bir basamak eklenir. `max(…, 0)` *s* ≥ 1 iken negatif basamağı önler. Ortalama ve *s* aynı basamakla biçimlenir.
- `olcum_sunumu()`: elle örnek 2. `t.std(ddof=1)` *n* − 1 ile bölen *s*'dir (`ddof=0` *n* ile böler). Ortalamadan farklar, kareler ve toplam ara sonuç olarak basılır. Son döngü 200 000 normal örneklem (*σ* = 1) üretir, her birinin *s*'sini alır ve *s*'lerin standart sapmasını 1/√(2(*n* − 1)) ile karşılaştırır; eşik |fark| < 0,03.
- `matmul_olc(dtype, n, ic, tekrar)`: sabit tohumla iki *n*×*n* matris üretir. Üç ısınma çağrısı ölçülmez; ilk çağrılar bellek ayırma ve önbellek nedeniyle yavaştır. Her tekrar `ic = 10` çarpımın toplam süresini `time.perf_counter()` ile ölçer ve 10'a böler; tek çarpım saat çözünürlüğüne göre kısa olabileceği için. Sonuç milisaniye cinsinden 15 değerdir.
- `gercek_olcum()`: iki tür için tablo satırı basar: ort ± s (`yuvarla_rapor` ile), medyan, en küçük süre ve en küçük süreden verim *F*/*t*, *F* = 2*n*³. Sonra donanım satırını (`platform.machine()`, `os.cpu_count()`, iş parçacığı sayısı) ve sürüm satırını (`platform.python_version()`, `np.__version__`) betik kendisi üretir. Son satır iki oranı ve gürültü göstergesi *s*/*x̄*'i basar. Oran, iyi taslağa en küçük sürelerden girer.
- Sabitler: `BELIRSIZ_TAM` tam eşleşen belirsiz kelimeler ("çok" önek olarak aranmaz; yoksa "çoklu" da yakalanırdı). `BELIRSIZ_KOK` önek olarak aranan uzun kökler ("önemli" → "önemlidir"). `IDDIA` karşılaştırma kalıpları. `KANIT` "Tablo n", "Şekil n" ya da "[n]" arar. `KUNYE` satırları (donanım, sürüm, simgeler) cümle denetimine girmez; "AMD64" gibi donanım adları kısaltma sayılmasın diye.
- `cumleler(metin)`: başlık (`#`) ve künye satırlarını atlar; kalan satırları nokta, ünlem ya da soru işaretinden sonraki boşlukta böler. Ondalık virgül bölmeyi bozmaz; "numpy.matmul" gibi boşluksuz nokta da bölmez.
- `simgeler(formul)`: önce `\log`, `\frac` gibi komutları siler, sonra yanında harf olmayan tek harfleri toplar. `\log(F)`'den yalnız F kalır.
- `denetle(metin)`: sekiz kategoriyi doldurur. Kelime denetiminde noktalama atılır, küçük harfe çevrilir. Kısaltma denetimi her kısaltmanın *ilk* geçişine bakar; hemen ardından " (" yoksa tanımsızdır. Simge denetimi `$…$` içindeki harfleri `Simgeler:` satırındaki "x = …" tanımlarıyla karşılaştırır. Şablon denetimi `##` başlıklarını, künye denetimi satır başındaki "Donanım:" ve "Sürüm:" ifadelerini arar.
- `KOTU` ve `IYI`: elle örnek 3'ün kötü taslağı ve aynı konunun şablona uygun sürümü. İyi taslaktaki `{oran}`, `{donanim}`, `{surum}` yer tutucuları ölçümün çıktısıyla doldurulur: yazıdaki sayı ölçümden gelir, elle yazılmaz.
- `gozden_gecir()`: iki taslağı denetler ve iki koşulu basar: kötü taslakta her kategoride en az 1 bulgu, iyi taslakta toplam 0 bulgu.
- `ciz()`: `C_A (N)` ve `C_B (N)` doğruları ile *N*\* çizgisi; iki taslağın cümle uzunlukları ve 20 kelimelik eşik.

```
"""Ders 0012 - Teknik yazı ve Distill tarzı anlatım: sayısal denetimler.

1. Yorum emeği modeli: C(N) = E + N*U, iki yazım sürümü, başabaş okur sayısı N*.
2. Ölçüm sunumu: elle örnekteki beş gecikme değerinden ort, s, SE ve rapor satırı.
3. Gerçek ölçüm: n = 512 matris çarpımı, float32 ve float64; tablo + donanım ve sürüm satırı.
4. Gözden geçirme listesi: kötü ve iyi taslakta sekiz denetim.
Çıktı: kod/cikti/0012_yorum_emegi.png, kod/cikti/0012_cumle_uzunlugu.png
"""
import os
# BLAS iş parçacığı sayısını 1'e sabitle: paylaşılan makinede ölçüm daha kararlı olur.
# numpy içe aktarılmadan önce ayarlanmalı.
for _d in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_d, "1")
import platform
import re
import time
from math import sqrt
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CIKTI = Path(__file__).resolve().parent / "cikti"
TOHUM = 12


# ---------------------------------------------------------------- 1. yorum emeği
def yorum_emegi():
    print("=== 1. Yorum emeği: C(N) = E + N*U (dakika) ===")
    E_A, U_A = 240, 30           # A: hızlı yazılmış taslak
    E_B, U_B = 360, 24           # B: şekil + ara adım eklenmiş sürüm
    N_yildiz = (E_B - E_A) / (U_A - U_B)
    print(f"A: E = {E_A}, U = {U_A}   B: E = {E_B}, U = {U_B}")
    print(f"başabaş N* = (E_B - E_A) / (U_A - U_B) = {E_B - E_A} / {U_A - U_B} = {N_yildiz:.1f} okur")
    for N in (10, 20, 500):
        cA, cB = E_A + N * U_A, E_B + N * U_B
        print(f"N = {N:>3}: C_A = {cA:>6}  C_B = {cB:>6}  fark C_A - C_B = {cA - cB:>5}")
    return E_A, U_A, E_B, U_B, N_yildiz


# ---------------------------------------------------------------- 2. ölçüm sunumu
def yuvarla_rapor(x, s):
    """s'yi 1 anlamlı basamağa (ilk basamak 1 ise 2'ye) yuvarla; ortalamayı aynı basamağa."""
    us = int(np.floor(np.log10(s)))           # s'nin ilk anlamlı basamağının konumu
    ilk = int(s / 10 ** us)                   # ilk anlamlı basamak (1-9)
    basamak = -us + (1 if ilk == 1 else 0)    # virgülden sonra kaç basamak
    basamak = max(basamak, 0)
    return f"{x:.{basamak}f} ± {s:.{basamak}f}"


def olcum_sunumu():
    print("\n=== 2. Elle örnek: beş gecikme ölçümü (ms) ===")
    t = np.array([12.4, 12.9, 12.6, 13.1, 12.5])
    n = t.size
    ort = t.mean()
    sap = t - ort
    print("sapmalar:", np.round(sap, 2).tolist())
    print("kareler :", np.round(sap ** 2, 4).tolist(), " toplam =", round(float((sap ** 2).sum()), 4))
    s = t.std(ddof=1)
    se = s / sqrt(n)
    print(f"ort = {ort:.4f}  s (n-1) = {s:.4f}  SE = s/sqrt(5) = {se:.4f}")
    print("rapor satırı:", yuvarla_rapor(ort, s), f"ms (ort ± s, n = {n})")
    # s'nin kendi göreli belirsizliği: delta yöntemi 1/sqrt(2(n-1)); normal veride benzetim
    rng = np.random.default_rng(TOHUM)
    for m in (5, 15):
        s_ben = rng.standard_normal((200_000, m)).std(axis=1, ddof=1)   # sigma = 1
        teori = 1 / sqrt(2 * (m - 1))
        print(f"n = {m:>2}: std(s)/sigma benzetim = {s_ben.std():.4f}  delta yöntemi = {teori:.4f}  "
              f"|fark| < 0.03 -> {abs(s_ben.std() - teori) < 0.03}")


# ---------------------------------------------------------------- 3. gerçek ölçüm
def matmul_olc(dtype, n=512, ic=10, tekrar=15):
    rng = np.random.default_rng(TOHUM)
    a = rng.standard_normal((n, n)).astype(dtype)
    b = rng.standard_normal((n, n)).astype(dtype)
    for _ in range(3):                         # ısınma: ilk çağrıları sayma
        a @ b
    sureler = []
    for _ in range(tekrar):
        t0 = time.perf_counter()
        for _ in range(ic):
            a @ b
        sureler.append((time.perf_counter() - t0) / ic * 1e3)   # ms / çarpım
    return np.array(sureler)


def gercek_olcum():
    print("\n=== 3. Ölçüm: n = 512 kare matris çarpımı (15 tekrar x 10 çağrı, 1 iş parçacığı) ===")
    n = 512
    F = 2 * n ** 3                             # işlem sayısı
    satir = {}
    print("| Tür | ort ± s (ms) | medyan (ms) | en küçük (ms) | verim, en küçükten (GFLOP/s) |")
    print("|---|---|---|---|---|")
    for ad, dt in (("float32", np.float32), ("float64", np.float64)):
        s = matmul_olc(dt, n)
        satir[ad] = s
        print(f"| {ad} | {yuvarla_rapor(s.mean(), s.std(ddof=1))} | {np.median(s):.3f} | "
              f"{s.min():.3f} | {F / (s.min() / 1e3) / 1e9:.1f} |")
    oran_min = satir["float64"].min() / satir["float32"].min()
    oran_med = np.median(satir["float64"]) / np.median(satir["float32"])
    donanim = (f"{platform.machine()}, {os.cpu_count()} mantıksal çekirdek, yalnız CPU, "
               f"BLAS {os.environ['OPENBLAS_NUM_THREADS']} iş parçacığı")
    surum = f"Python {platform.python_version()}, NumPy {np.__version__}"
    print("Donanım:", donanim)
    print("Sürüm:", surum)
    print(f"oran (en küçük) = {oran_min:.2f}   oran (medyan) = {oran_med:.2f}   "
          f"s / ort: float32 = {satir['float32'].std(ddof=1) / satir['float32'].mean():.2f}, "
          f"float64 = {satir['float64'].std(ddof=1) / satir['float64'].mean():.2f}")
    return oran_min, donanim, surum


# ---------------------------------------------------------------- 4. gözden geçirme
BELIRSIZ_TAM = {"çok", "iyi", "kötü", "bazı", "bazen", "biraz", "epey", "makul"}
BELIRSIZ_KOK = ("oldukça", "genellikle", "önemli", "neredeyse", "kabaca", "verimli")
IDDIA = ("daha hızlı", "daha yavaş", "daha iyi", "daha verimli", "kat hızlı",
         "kat yavaş", "kazanç", "kazancı", "üstün", "en iyi", "her zaman")
KANIT = re.compile(r"(Tablo|Şekil) \d|\[\d+\]")
SABLON = ("Sorun", "Sezgi", "Matematik", "Kod", "Ölçüm", "Sınırlar", "Kaynaklar")
KUNYE = ("Donanım:", "Sürüm:", "Simgeler:")   # künye satırları cümle denetimine girmez
YASAK_GOSTERIM = {r"\log": r"\ln (asama-3/NOTES.md)"}
ESIK_KELIME = 20


def cumleler(metin):
    out = []
    for satir in metin.splitlines():
        satir = satir.strip()
        if not satir or satir.startswith("#") or satir.startswith(KUNYE):
            continue
        out += [c for c in re.split(r"(?<=[.!?])\s+", satir) if c]
    return out


def simgeler(formul):
    f = re.sub(r"\\[A-Za-z]+", " ", formul)       # \log, \frac gibi komutları at
    return set(re.findall(r"(?<![A-Za-z])[A-Za-z](?![A-Za-z])", f))


def denetle(metin):
    b = {k: [] for k in ("uzun cümle", "belirsiz kelime", "kanıtsız iddia", "tanımsız kısaltma",
                         "tanımsız simge", "gösterim", "eksik şablon başlığı", "eksik künye satırı")}
    cs = cumleler(metin)
    for c in cs:
        kel = c.split()
        if len(kel) > ESIK_KELIME:
            b["uzun cümle"].append(f"{len(kel)} kelime: {c[:40]}...")
        for w in kel:
            w = re.sub(r"[^\wçğıöşüÇĞİÖŞÜ]", "", w).lower()
            if w in BELIRSIZ_TAM or w.startswith(BELIRSIZ_KOK):
                b["belirsiz kelime"].append(w)
        dusuk = c.lower()
        if any(i in dusuk for i in IDDIA) and not KANIT.search(c):
            b["kanıtsız iddia"].append(c[:50])
    # kısaltma: ilk geçişinden hemen sonra "(" ile açılım gelmeli
    govde = "\n".join(s for s in metin.splitlines() if not s.strip().startswith(KUNYE))
    for k in dict.fromkeys(re.findall(r"\b[A-Z][A-Z0-9]{1,}\b", govde)):
        m = re.search(r"\b%s\b" % k, govde)
        if not govde[m.end():].startswith(" ("):
            b["tanımsız kısaltma"].append(k)
    # simge: formülde geçen her harf "Simgeler:" satırında tanımlı olmalı
    formuller = re.findall(r"\$([^$]+)\$", metin)
    kullanilan = set().union(*[simgeler(f) for f in formuller]) if formuller else set()
    tanim = set()
    for satir in metin.splitlines():
        if satir.strip().startswith("Simgeler:"):
            tanim |= set(re.findall(r"(?:^|;)\s*(?:Simgeler:\s*)?([A-Za-z])\s*=", satir.strip()))
    b["tanımsız simge"] = sorted(kullanilan - tanim)
    for f in formuller:
        for yasak, dogru in YASAK_GOSTERIM.items():
            if yasak in f:
                b["gösterim"].append(f"{yasak} -> {dogru}")
    basliklar = re.findall(r"^##\s+(.+)$", metin, flags=re.M)
    b["eksik şablon başlığı"] = [s for s in SABLON if s not in basliklar]
    b["eksik künye satırı"] = [k for k in KUNYE[:2] if not re.search(r"^" + k, metin, flags=re.M)]
    return cs, b


KOTU = r"""# Matris çarpımında float32 hızı
Bu yazıda matris çarpımının hızını inceliyoruz ve float32 kullanmanın genellikle oldukça önemli bir hız kazancı sağladığını, bunun da özellikle büyük modellerde eğitimi ve çıkarımı çok daha verimli hâle getirdiğini gösteriyoruz.
float32 her zaman float64'ten daha hızlıdır.
GEMM işlemi BLAS kütüphanesinde yapılır.
Süre $T = \log(F) / v$ ile kabaca tahmin edilir.
Sonuçlar iyi çıktı.
"""

IYI = r"""# float32 matris çarpımı float64'ten kaç kat hızlı?
## Sorun
Kare matris çarpımında float32 ile float64 arasındaki süre farkını ölçüyoruz.
## Sezgi
float32 bir sayıyı 4 baytta, float64 ise 8 baytta tutar.
Aynı bellek bant genişliğiyle iki kat sayı taşınır.
## Matematik
Çarpımın kayan nokta işlem sayısı $F = 2 n^3$ olur.
Ölçülen verim $v = F / t$ olur.
Simgeler: n = matris kenarı; F = işlem sayısı; t = süre (s); v = verim (işlem/s).
## Kod
NumPy çarpımı BLAS (Basic Linear Algebra Subprograms) kütüphanesine yaptırır.
Ölçüm betiği depoda: kod/0012_gozden_gecirme.py.
## Ölçüm
n = 512 için float32, float64'ten {oran} kat hızlı çıktı (Tablo 1).
Donanım: {donanim}
Sürüm: {surum}
## Sınırlar
Ölçüm tek makinede ve tek matris boyutunda yapıldı.
Oran başka işlemcide ve başka boyutta değişir.
## Kaynaklar
NumPy belgesi: numpy.matmul.
"""


def gozden_gecir(oran, donanim, surum):
    print("\n=== 4. Gözden geçirme listesi (eşik: cümle > %d kelime) ===" % ESIK_KELIME)
    iyi = IYI.replace("{oran}", f"{oran:.1f}".replace(".", ","))
    iyi = iyi.replace("{donanim}", donanim).replace("{surum}", surum)
    sonuc = {}
    for ad, metin in (("kötü taslak", KOTU), ("iyi taslak", iyi)):
        cs, b = denetle(metin)
        uz = [len(c.split()) for c in cs]
        sonuc[ad] = (uz, b)
        print(f"-- {ad}: {len(cs)} cümle, kelime sayıları {uz}, ortalama {np.mean(uz):.2f}")
        for k, v in b.items():
            print(f"   {k:<22}: {len(v)}  {v if v else ''}")
    kotu_b, iyi_b = sonuc["kötü taslak"][1], sonuc["iyi taslak"][1]
    print("denetim: kötü taslakta her kategoride >= 1 bulgu ->", all(len(v) >= 1 for v in kotu_b.values()))
    print("denetim: iyi taslakta toplam bulgu = 0 ->", sum(len(v) for v in iyi_b.values()) == 0)
    return sonuc


# ---------------------------------------------------------------- şekiller
def ciz(E_A, U_A, E_B, U_B, N_yildiz, sonuc):
    CIKTI.mkdir(exist_ok=True)
    N = np.arange(0, 61)
    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=150)
    ax.plot(N, E_A + N * U_A, color="#c2571a", lw=2, label=f"A: E = {E_A}, U = {U_A}")
    ax.plot(N, E_B + N * U_B, color="#1f5fbf", lw=2, label=f"B: E = {E_B}, U = {U_B}")
    ax.axvline(N_yildiz, color="0.4", ls="--", lw=1)
    ax.annotate(f"N* = {N_yildiz:.0f}", (N_yildiz, E_A + N_yildiz * U_A), xytext=(N_yildiz + 3, 700),
                arrowprops=dict(arrowstyle="->", color="0.3"))
    ax.set_xlabel("okur sayısı N")
    ax.set_ylabel("toplam emek C(N) (dakika)")
    ax.set_title("Yorum emeği: yazar bir kez, okur N kez öder")
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(CIKTI / "0012_yorum_emegi.png")
    plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.2), dpi=150, sharey=True)
    for ax, (ad, (uz, _)), renk in zip(axs, sonuc.items(), ("#c2571a", "#1f5fbf")):
        ax.bar(range(1, len(uz) + 1), uz, color=renk)
        ax.axhline(ESIK_KELIME, color="0.3", ls="--", lw=1)
        ax.set_title(f"{ad} ({len(uz)} cümle)")
        ax.set_xlabel("cümle sırası")
        ax.set_xticks(range(1, len(uz) + 1))
    axs[0].set_ylabel("kelime sayısı")
    axs[0].text(0.98, ESIK_KELIME + 1, f"eşik {ESIK_KELIME}", fontsize=8, color="0.3", ha="right",
                 transform=axs[0].get_yaxis_transform())
    fig.tight_layout()
    fig.savefig(CIKTI / "0012_cumle_uzunlugu.png")
    plt.close(fig)
    print("\nkaydedildi: kod/cikti/0012_yorum_emegi.png, kod/cikti/0012_cumle_uzunlugu.png")


if __name__ == "__main__":
    ya = yorum_emegi()
    olcum_sunumu()
    oran, donanim, surum = gercek_olcum()
    sonuc = gozden_gecir(oran, donanim, surum)
    ciz(*ya, sonuc)
```

Çıktı (bu makinede; ölçüm satırları her çalıştırmada değişir):

```
=== 1. Yorum emeği: C(N) = E + N*U (dakika) ===
A: E = 240, U = 30   B: E = 360, U = 24
başabaş N* = (E_B - E_A) / (U_A - U_B) = 120 / 6 = 20.0 okur
N =  10: C_A =    540  C_B =    600  fark C_A - C_B =   -60
N =  20: C_A =    840  C_B =    840  fark C_A - C_B =     0
N = 500: C_A =  15240  C_B =  12360  fark C_A - C_B =  2880

=== 2. Elle örnek: beş gecikme ölçümü (ms) ===
sapmalar: [-0.3, 0.2, -0.1, 0.4, -0.2]
kareler : [0.09, 0.04, 0.01, 0.16, 0.04]  toplam = 0.34
ort = 12.7000  s (n-1) = 0.2915  SE = s/sqrt(5) = 0.1304
rapor satırı: 12.7 ± 0.3 ms (ort ± s, n = 5)
n =  5: std(s)/sigma benzetim = 0.3409  delta yöntemi = 0.3536  |fark| < 0.03 -> True
n = 15: std(s)/sigma benzetim = 0.1869  delta yöntemi = 0.1890  |fark| < 0.03 -> True

=== 3. Ölçüm: n = 512 kare matris çarpımı (15 tekrar x 10 çağrı, 1 iş parçacığı) ===
| Tür | ort ± s (ms) | medyan (ms) | en küçük (ms) | verim, en küçükten (GFLOP/s) |
|---|---|---|---|---|
| float32 | 1.5 ± 0.7 | 1.328 | 1.174 | 228.6 |
| float64 | 3.7 ± 0.7 | 3.457 | 3.218 | 83.4 |
Donanım: AMD64, 16 mantıksal çekirdek, yalnız CPU, BLAS 1 iş parçacığı
Sürüm: Python 3.12.10, NumPy 2.5.5
oran (en küçük) = 2.74   oran (medyan) = 2.60   s / ort: float32 = 0.49, float64 = 0.20

=== 4. Gözden geçirme listesi (eşik: cümle > 20 kelime) ===
-- kötü taslak: 5 cümle, kelime sayıları [30, 6, 5, 10, 3], ortalama 10.80
   uzun cümle            : 1  ['30 kelime: Bu yazıda matris çarpımının hızını incel...']
   belirsiz kelime       : 7  ['genellikle', 'oldukça', 'önemli', 'çok', 'verimli', 'kabaca', 'iyi']
   kanıtsız iddia        : 2  ['Bu yazıda matris çarpımının hızını inceliyoruz ve ', "float32 her zaman float64'ten daha hızlıdır."]
   tanımsız kısaltma     : 2  ['GEMM', 'BLAS']
   tanımsız simge        : 3  ['F', 'T', 'v']
   gösterim              : 1  ['\\log -> \\ln (asama-3/NOTES.md)']
   eksik şablon başlığı  : 7  ['Sorun', 'Sezgi', 'Matematik', 'Kod', 'Ölçüm', 'Sınırlar', 'Kaynaklar']
   eksik künye satırı    : 2  ['Donanım:', 'Sürüm:']
-- iyi taslak: 11 cümle, kelime sayıları [10, 10, 8, 10, 8, 9, 4, 12, 8, 7, 3], ortalama 8.09
   uzun cümle            : 0  
   belirsiz kelime       : 0  
   kanıtsız iddia        : 0  
   tanımsız kısaltma     : 0  
   tanımsız simge        : 0  
   gösterim              : 0  
   eksik şablon başlığı  : 0  
   eksik künye satırı    : 0  
denetim: kötü taslakta her kategoride >= 1 bulgu -> True
denetim: iyi taslakta toplam bulgu = 0 -> True

kaydedildi: kod/cikti/0012_yorum_emegi.png, kod/cikti/0012_cumle_uzunlugu.png
```

![İki yazım sürümünün toplam emeğinin okur sayısına göre doğruları; 20 okurda kesişirler](gorsel/k1-sek-05.png)

*Şekil 5. Şekil ve ara adım eklenmiş sürüm (B) 20 okurdan sonra toplam emeği düşürür; fark her okurda 6 dakika büyür.*

![Kötü ve iyi taslaktaki cümlelerin kelime sayıları ve 20 kelimelik eşik](gorsel/k1-sek-06.png)

*Şekil 6. Kötü taslağın ilk cümlesi 30 kelimeyle eşiği geçer; iyi taslağın 11 cümlesinin en uzunu 12 kelimedir.*

**Çıktıyı okuma.**

- **Yorum emeği:** *N*\* = 20,0; *N* = 10, 20, 500 satırları elle örnek 1 ile birebir aynı (−60, 0, 2880).
- **Gecikme raporu:** ortalamadan farklar, kareler, toplam 0,34, *s* = 0,2915, SE = 0,1304 ve "12,7 ± 0,3 ms" elle örnek 2 ile aynı.
- ***s*'nin belirsizliği:** benzetim *n* = 5'te 0,3409, *n* = 15'te 0,1869 verdi; delta yöntemi 0,3536 ve 0,1890. İki fark da eşik 0,03'ün altında (`True`). Küçük *n*'de delta yöntemi biraz büyük tahmin eder; adım 10.5'te bunu söyledik.
- **Ölçüm tablosu:** float32 için ort ± s "1,5 ± 0,7" ms, ama medyan 1,328 ve en küçük 1,174 ms. *s*/*x̄* = 0,49: birkaç tekrar çok yavaş geçmiş ve ortalamayı yukarı çekmiş. Makine bu ölçüm sırasında başka işler de çalıştırıyordu. Bu tam adım 10'daki uyarıdır: zamanlamada ort ± s tek başına yanıltır; medyan ve en küçük süre birbirine yakındır ve daha güvenilirdir. İki oran da birbirine yakın: en küçükten 2,74, medyandan 2,60.
- **Oran neden 2'den büyük?** float32 bir sayıyı 4, float64 8 baytta tutar; vektör birimine iki kat float32 sığar. Bu yalnız 2 kat açıklar. Kalan kısmın nedeni bu ölçümle ayrılamaz (önbellek: bir float64 matrisi 2 MB, bir float32 matrisi 1 MB tutar; ya da makinedeki yük). Bu yüzden iyi taslağın "Sınırlar" başlığı ölçümün tek makinede ve tek boyutta yapıldığını söyler. Kendi makinende oran farklı çıkar; kendi çıktını yaz.
- **Gözden geçirme:** kötü taslağın kelime sayıları [30, 6, 5, 10, 3], ortalama 10,80; bulgular 1, 7, 2, 2, 3, 1, 7, 2 (toplam 25). Elle örnek 3 ile birebir aynı. İyi taslakta sekiz kategorinin hepsi 0. İki denetim satırı `True`.

**Makinenin sınırı.** Betik "Sonuçlar iyi çıktı" cümlesini yalnız belirsiz kelime olarak yakaladı; iddia olduğunu anlamadı. `$T = \log(F)/v$` formülünün anlamsız olduğunu da anlamadı. Kelime listesi Türkçenin eklerini kabaca işler: "iyi" tam eşleşir, "iyidir" kaçar. Denetim betiği yazarın yerine geçmez; gözünün kaçırdığı kalıpları yakalar.

### Sık yapılan hatalar

**Hata 1: Herkes için yazmak.** Belirti: yazı bir paragrafta gradyanı tanımlar, sonraki paragrafta Wilcoxon testini tanımsız kullanır. Neden: okur kartı yok; yazar her terimde okuru yeniden tahmin eder. Düzeltme: yazmadan önce dört satırlık okur kartını yaz (adım 2); "bildiği" satırını tanımlama, "bilmediği" satırını ilk geçişte tanımla.

**Hata 2: Sonucu son paragrafa saklamak.** Belirti: okunma oranı düşük; yorumlar "sonuç neydi?" diye sorar. Neden: yazı deneyin yapıldığı sırayla anlatılır (arka plan → yöntem → sonuç). Okurların çoğu tek geçiş yapar ve sonuca varmaz. Düzeltme: ilk paragrafa tek sorunun cevabını sayıyla koy; her paragrafın ilk cümlesi o paragrafın sonucudur (Şekil 4).

**Hata 3: Bir yazıda üç soru.** Belirti: başlık bir şey vaat eder, yazının yarısı başka bir konudadır. Neden: yazar bildiği her şeyi tek yazıya koymak ister. Düzeltme: soruyu ve cevabını iki cümleyle yaz (adım 3); soruya hizmet etmeyen paragrafı ayrı taslağa taşı. Ders 0015'teki dizi planı bu taslakları sıraya koyar.

**Hata 4: Simgeyi tanımsız ya da tutarsız kullanmak.** Belirti: okur formülde *K*'yi sınıf sayısı sanır, oysa yazar onu çekirdek boyutu için kullanmıştır; ya da aynı yazıda log ve ln karışır. Neden: simgeler farklı kaynaklardan kopyalanmıştır. Düzeltme: formülün hemen ardından her simgeyi birimiyle tanımla; `asama-3/NOTES.md` tablosuna uy (ln, *C*, *L*, *M*, *η*).

**Hata 5: Ölçümü donanım ve sürüm olmadan, fazla basamakla vermek.** Belirti: "12,7000 ± 0,2915 ms" ya da yalnız "1,5 ms". Neden: sayı betikten kopyalanmış, nasıl ölçüldüğü yazılmamış. Düzeltme: *s*'yi bir anlamlı basamağa yuvarla (ilk basamak 1 ise iki); tabloya tekrar sayısını, ±'nın ne olduğunu, donanım ve sürüm satırını ekle. Zamanlamada medyan ve en küçük süreyi de yaz; bu dersin çıktısında ort ± s "1,5 ± 0,7" iken medyan 1,328 ms idi.

**Hata 6: Betiğin tamamını yazıya yapıştırmak.** Belirti: 270 satırlık kod bloğu; okur aradığı 16 satırı bulamaz. Ya da kısa ama çalışmayan bir parça: içe aktarma eksiktir. Düzeltme: sorunun cevabını üreten, tek başına çalışan en kısa parçayı al; tam betiği depoya koy ve yolunu yaz (adım 9).

**Hata 7: Distill'i yayın yeri sanmak.** Belirti: yazı Distill'e gönderilmek üzere biçimlenir. Neden: Distill hâlâ çevrimiçidir ve yazıları çok okunur. Gerçek: editörler Temmuz 2021'de ara verdi; Eylül 2021'deki son iki yazıdan (aradan önce incelemede olan GNN yazıları) beri yeni yazı yayımlanmıyor. Düzeltme: Distill'i örnek arşiv olarak oku; kendi yazını kendi sitende ya da Medium'da yayımla (Ders 0015).

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Olah ve Carter'ın "araştırma borcu" için saydığı dört biçimden hangisi *değildir*?

a) Kötü anlatım (poor exposition)

b) Sindirilmemiş fikir (undigested ideas)

c) Kötü soyutlama ve gösterim (bad abstractions and notation)

d) Yayımlanan makale sayısının azlığı

**Soru 2.** A sürümü: `E_A = 100`, `U_A = 20` dakika. B sürümü: `E_B = 160`, `U_B = 15` dakika. Başabaş okur sayısı *N*\* kaçtır?

a) 8

b) 12

c) 20

d) 60

**Soru 3.** Beş tekrarın ortalaması 3,14159 ms, standart sapması *s* = 0,0437 ms. Bu dersin kuralıyla rapor satırı hangisidir?

a) 3,14159 ± 0,0437 ms

b) 3,14 ± 0,04 ms

c) 3,1 ± 0,04 ms

d) 3 ± 0,04 ms

**Soru 4.** Hangi cümle "kanıtsız iddia" denetiminden geçer?

a) Yöntemimiz her zaman daha iyi sonuç verir.

b) Bu yaklaşım önemli bir hız kazancı sağlar.

c) Yeni kodlayıcı 1,8 kat hızlı çıktı (Tablo 2).

d) Sonuçlar temel çizgiden daha iyi.

**Soru 5.** Distill'in bugünkü durumu ve bu dersteki kullanımı için hangisi doğrudur?

a) Temmuz 2021'de ara verdiğini duyurdu; Eylül 2021'deki son iki yazıdan beri yeni yazı yayımlamıyor; arşivi açıklama tekniği için örnek olarak okunur.

b) Haftalık yayına devam ediyor; yazı göndermek için en iyi yerdir.

c) Bütün yazılarını kaldırdı; artık okunamaz.

d) Yalnız hakemli araştırma makalesi kabul ediyor.

### Kendin yap

1. **Okur kartı ve tek soru.** Aşama 3, Ders 0012'deki AdamW konusundan bir Medium yazısı planla. Dört satırlık okur kartını ve yazının tek sorusunu (bir cümle) ile cevabını (bir cümle) yaz. **Örnek cevap:**  **Kim:** PyTorch ile model eğiten, 2-3 yıl deneyimli mühendis. **Bildiği:** Adam, öğrenme oranı, L2 düzenlileştirme, `torch.optim`. **Bilmediği:** makaledeki *c*ₜ çarpanı, "ayrık sönüm" (decoupled weight decay) terimi. **Yapabileceği:** makaledeki *λ* değerini PyTorch'un `weight_decay` değerine çevirir. **Soru:** "Makaledeki AdamW sönüm katsayısı PyTorch'a nasıl aktarılır?" **Cevap:** "PyTorch sönümü öğrenme oranıyla çarpar; eşitlik için `λ_(PyTorch) = λ_(makale)/α` gerekir." Başlık önerisi: "AdamW'de weight\_decay: makaledeki λ PyTorch'ta neden farklı?"
2. **Eşiği değiştir.** Betikte `ESIK_KELIME = 10` yap. Betiği çalıştırmadan önce tahmin et: iyi taslakta kaç cümle işaretlenir, hangisi? Sonra çalıştır ve tahminini denetle. Eşiği çok düşürmenin sakıncası ne? **Cevap:**  Çıktıdaki kelime sayıları [10, 10, 8, 10, 8, 9, 4, 12, 8, 7, 3]. Denetim "> eşik" kullanır; 10 kelimelik cümleler işaretlenmez. Yalnız 8. cümle (12 kelime) işaretlenir: "n = 512 için float32, float64'ten 2,7 kat hızlı çıktı (Tablo 1)." Bu cümlenin 12 "kelimesi"nin üçü (`n`, `=`, `512`) gösterim parçasıdır; cümle aslında tek fikir taşır. Sakınca: eşik düştükçe yanlış alarm artar ve yazar listeyi okumayı bırakır. Eşik bir işaretleme aracıdır; karar okurun yerine yazarın gözüne kalır. Not: oran her çalıştırmada değiştiği için cümledeki sayı senin çıktında farklı olabilir; kelime sayısı aynı kalır.
3. **Paragrafı yeniden yaz.** Şu paragrafı gözden geçirme listesine göre denetle, bulguları say ve önce sonuç kuralıyla yeniden yaz: "Son zamanlarda nicemleme oldukça popüler oldu. Biz de modelimizi INT8'e çevirdik ve TensorRT ile çalıştırdık, sonuçlar genellikle çok iyi çıktı ve model çok daha hızlı oldu, doğruluk da neredeyse hiç düşmedi." **Cevap:**  **Bulgular:** belirsiz kelime: oldukça, genellikle, çok (iki kez), iyi, neredeyse (6). Kanıtsız iddia: "çok daha hızlı" ve "doğruluk düşmedi" (sayı ve tablo yok). Tanımsız kısaltma: INT8 (açılım yok; TensorRT bir ürün adıdır, kısaltma değildir). İkinci cümle 25 kelime ve dört fikir taşır (çevirme, sonuç, hız, doğruluk). Betiğin kalıp listesi yalnız "daha hızlı"yı yakalar; "doğruluk düşmedi" iddiasını elle bulursun. Sonuç sona saklanmış; ilk cümle bilgi taşımaz. **Yeniden yazım:** "INT8 (8 bit tamsayı) nicemleme, modelimizin gecikmesini X ms'den Y ms'ye indirdi (Tablo 1). Doğruluk A'dan B'ye düştü. Ölçümü TensorRT Z sürümüyle, GPU W üzerinde yaptık. Kalibrasyon için 500 görüntü kullandık." X, Y, A, B, Z, W kendi ölçümünden gelir; ölçmediğin sayıyı yazma. Ayrıntılı nicemleme konusu Aşama 8'dedir.

## Konu 2: Şekil üretimi: matplotlib ve excalidraw

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 0008).** 5 tohumun doğrulukları 91,2; 90,8; 91,6; 90,9; 91,5. Bir şekilde "91,2 ± 0,44" yazıyor. 0,44 hangi büyüklüktür? Standart sapma ve standart hata kaçtır?

**Soru 2 (Ders 0007).** ablation tablosunda hangi sütun "bu öğe ne kadar katkı veriyor" sorusunu cevaplar? Ders 0007'nin ablation şekli neyi çizdi?

**Soru 3 (Ders 0001).** Keshav'ın ikinci geçişinde şekiller için hangi iki soru sorulur?

### Neden gerekli

Okur bir yazıda önce şekle bakar. Keshav (Bölüm 2.1) çoğu hakemin ve okurun makaleyi tek geçişte okuduğunu yazar; ikinci geçişte de ilk iş şekillerdir (Bölüm 2.2). Medium'da okur kaydırırken metni atlar, şekilde durur. Şekil yanlış ya da okunmaz ise iyi bir sonuç kaybolur.

Sık görülen dört kusur, dördü de bu derste ölçülür:

- **Okunmayan yazı.** 7 inç genişlikte çizilen şekil makalenin 3,3 inçlik sütununa küçültülür. 10 pt yazı 4,7 pt olur.
- **Ayırt edilmeyen renk.** matplotlib'in varsayılan paletinde turuncu ve yeşil, protanopi benzetiminde neredeyse aynı renktir (renk uzaklığı 4,6; eşik 10).
- **Anlamı yazılmamış hata çubuğu.** "±" standart sapma mı, standart hata mı, güven aralığı mı? Aynı veride 0,35, 0,16 ve 0,44.
- **Bulguyu söylemeyen başlık.** "Şekil N. Sonuçlar." Okur neye bakacağını bilmez.

Bu dersten sonra her şekli tek bir yardımcı modülle üreteceksin. 0016. dersteki proje yazısı en az iki özgün şekil ister: biri matplotlib, biri excalidraw. Bu ders ikisinin de iskeletini verir.

### Sezgi

**Şekil bir nesne ağacıdır.** matplotlib'de ekranda gördüğün her şey bir nesnedir (Artist). En üstte tuval (`Figure`) durur. Tuvalin içinde bir ya da daha çok çizim alanı (`Axes`) vardır. Her çizim alanının iki ekseni (`XAxis`, `YAxis`), çizgileri (`Line2D`), çubukları (`Rectangle`), yazıları (`Text`) ve açıklama kutusu (`Legend`) vardır. Şekli biçimlendirmek bu ağaçtaki nesnelerin özelliklerini ayarlamaktır. Bütün nesnelerin varsayılan değeri tek bir sözlükten gelir: `rcParams`.

![matplotlib nesne ağacı: Figure, Axes, eksenler ve çizim nesneleri](gorsel/k2-sek-01.png)

*Şekil 1. matplotlib nesne ağacı. Tuval (Figure) çizim alanlarını (Axes) taşır; her çizim alanı eksenleri ve çizim nesnelerini taşır. Varsayılanları rcParams verir; tek tek nesneler bu varsayılanı ezer.*

**Görünen yazı boyu DPI'ya bağlı değildir.** Bir PNG'yi 100 DPI ile kaydedersen 10 pt yazı 13,9 piksel olur. 200 DPI ile kaydedersen 27,8 piksel olur. Ama sayfada ikisi de aynı 700 piksellik sütuna sığdırılır. İkinci PNG yarıya küçülür; yazı yine 13,9 pikseldir. Yazının görünen boyunu yalnız iki şey belirler: şeklin inç genişliği ve şeklin gösterildiği genişlik. DPI yalnız keskinliği belirler. Şekil 2 bunu üç senaryoda gösterir.

![Aynı şekil farklı DPI ve farklı ortamda: görünen yazı boyu](gorsel/k2-sek-02.png)

*Şekil 2. Aynı 7 inçlik şekil üç yolda. DPI'yı artırmak görünen yazı boyunu değiştirmez, yalnız keskinliği artırır. Görünen boyu şeklin inç genişliği ile gösterim genişliğinin oranı belirler; büyük çizip küçültmek yazıyı küçültür.*

**Şekil bir cümledir.** İyi bir şekil tek bir bulguyu söyler: "tek bileşen çıkarmaları içinde veri artırma doğruluğu en çok düşürür". Tür, renk, vurgu ve başlık bu cümleye hizmet eder. Bu ders her kararı bu cümleye bağlar: tek renk vurgu bulguyu gösterir, başlık bulguyu yazar, hata çubuğu bulgunun gürültüden büyük olduğunu gösterir.

### Matematik: adım adım

Bu bir uygulama becerisi dersidir. Bu bölüm yöntemin adımlarını sırayla verir. Hesap gereken yerde (yazı boyu, renk uzaklığı, kontrast, güven aralığı, gecikme-verim) türetme adım adım yazılır.

#### 1. Şekil türü seçimi

Önce şeklin cevaplayacağı soruyu tek cümleyle yaz. Tür sorudan çıkar, veriden çıkmaz.

![Tablo](gorsel/k2-tab-01.png)

Kodun 6. bölümü beşini tek şekilde çizer (Şekil 6). Gecikme ile verimin ilişkisi bir ödünleşim (trade-off) eğrisidir: her nokta bir ayar değeridir ve okur bir kısıt altında en iyi noktayı seçer (Bölüm 12).

#### 2. matplotlib nesne yapısı: Figure, Axes, subplots, GridSpec

matplotlib iki arayüz sunar. `plt.plot(...)` "o anki" çizim alanına çizer (pyplot durum makinesi). Nesne yönelimli arayüzde çizim alanını değişkende tutarsın: `ax.plot(...)`. Yayın şekli için ikincisini kullan: birden çok panelde hangi çizimin nereye gittiği açık olur.

1. **Tuval ve tek çizim alanı:** `fig, ax = plt.subplots()`. `fig` bir `Figure`, `ax` bir `Axes` nesnesidir. Boyut `figsize=(genişlik, yükseklik)` ile inç cinsinden verilir.
2. **Izgara:** `fig, (ax1, ax2) = plt.subplots(1, 2)` bir satırda iki çizim alanı verir. `sharex=True` ya da `sharey=True` eksen aralığını ortaklaştırır; karşılaştırılacak panellerde ölçek aynı olmalıdır.
3. **Düzensiz ızgara:** `gs = GridSpec(2, 3, figure=fig)` 2×3 hücre tanımlar. `fig.add_subplot(gs[1, :2])` alt satırın ilk iki hücresini tek panele birleştirir. `height_ratios` ve `width_ratios` satır ve sütun oranlarını verir.
4. **Yerleşim:** `figure.constrained_layout.use = True` eksen adlarının ve başlıkların birbirine ve tuvalin dışına taşmasını önler. Tuval boyutu sabit kalır; yalnız panellerin yeri ayarlanır.
5. **Varsayılanlar:** `rcParams` sözlüğü yazı boyunu, renk döngüsünü, çizgi kalınlığını ve renkleri belirler. `plt.rc_context(sozluk)` bu değerleri yalnız `with` bloğunun içinde değiştirir; blok bitince eski değerler döner. `plt.style.use` ise kalıcı değiştirir ve sonraki bütün şekilleri etkiler. Kodun 1. bölümü bu dönüşü denetler.

> **Sonuç: yapı.** Her şekil `with plt.rc_context(yayin_stili(ortam, tema)):` içinde, `fig, ax = plt.subplots()` ya da `GridSpec` ile kurulur. Çizimler `ax` üzerinden yapılır. Varsayılanlar tek bir fonksiyonda toplanır; her şekil aynı stili alır.

#### 3. Yazı boyutu, çizgi kalınlığı ve DPI: türetme

**Tanımlar.** Nokta (point, pt) bir uzunluk birimidir: 1 inç = 72 pt. matplotlib yazı boyunu (`font.size`) ve çizgi kalınlığını (`lines.linewidth`) pt ile verir. *w*: şeklin inç genişliği (`figsize`'ın ilk öğesi). *ρ*: kaydetme DPI'sı (inç başına piksel). *W*: şeklin ekranda kapladığı genişlik (CSS pikseli). *p*: yazı boyu (pt).

**İddia.** Ekranda görünen yazı boyu `p_(görünen) = p W/(72 w)` pikseldir ve *ρ*'ya bağlı değildir.

![Türetme kartı: 3. Yazı boyutu, çizgi kalınlığı ve DPI: türetme](gorsel/k2-tur-01.png)

*Türetme kartı: Yazı boyutu, çizgi kalınlığı ve DPI: türetme (adımlar numaralı).*

Aynı adımlar çizgi kalınlığına uygulanır: *c* pt kalınlıkta çizgi ekranda *c* *W*/(72 *w*) piksel görünür. Kâğıtta da aynı oran geçerlidir: *w* inçlik şekil `w_(baskı)` inç genişliğe basılırsa *p* pt yazı `p w_(baskı)/w` pt olur.

**DPI ne işe yarar?** Keskinliğe. Yüksek yoğunluklu ekranlar bir CSS pikselini iki fiziksel pikselle çizer. Keskin görüntü için PNG'de en az 2*W* piksel gerekir: *w* *ρ* ≥ 2*W*, yani *ρ* ≥ 2*W*/*w*. *W* = 700, *w* = 7 için *ρ* ≥ 200. Bu, bu sitenin Medium hattındaki "1400 px, 2× ölçek" kuralıdır (`asama-3/YAZI-PLANI.md`, "Medium'un sınırları" tablosu).

**Seçim kuralı.** Şekli *basılacağı ya da gösterileceği gerçek genişlikte* çiz; yazı boyunu o genişlikte seç; DPI'yı yalnız piksel sayısı için ayarla. Kodun ortam profilleri:

![Tablo](gorsel/k2-tab-02.png)

Makale sütun genişliği şablona göre değişir; iki sütunlu konferans şablonlarında yaklaşık 3,3 inçtir. Kesin değeri kendi şablonundaki `\columnwidth` değerinden al. Makalede en küçük yazının metin gövdesinin dipnot boyundan küçük olmaması iyi bir alt sınırdır. Medium sütununun 700 piksel olması bu dersin varsayımıdır; değer temaya ve ekrana göre değişir.

**`bbox_inches="tight"` uyarısı.** Bu seçenek kaydederken tuvalin kenarını içeriğe göre keser ya da genişletir. Piksel boyu artık *w* *ρ* değildir. Kodda 7 inç, 200 DPI şekil 1400 yerine 1423 piksel çıktı. Boyutu hesapladıysan bu seçeneği kullanma; taşmayı `constrained_layout` ile çöz.

> **Sonuç: boyut.** Görünen yazı = *p* *W*/(72 *w*) piksel; DPI'dan bağımsız. Şekli gerçek genişliğinde çiz. Keskinlik için *ρ* ≥ 2*W*/*w*. Medium: 7 in, 200 DPI, 1400 px; küçük yazı 10 pt → 13,9 px.

#### 4. Renk: palet, tutarlı eşleme ve renk körlüğü

**(a) Üç tür renk ölçeği.** Nitel (kategorik) palet sırasız grupları ayırır: yöntemler, koşullar. Sıralı renk haritası (sequential colormap) bir büyüklüğü açıktan koyuya kodlar: ısı haritası, olasılık. Iraksak (diverging) harita bir orta değerin iki yanını kodlar: farkın işareti. matplotlib belgesi ("Choosing Colormaps") algısal olarak düzgün haritaları önerir: `viridis`, `cividis`. Gökkuşağı haritası (`jet`) parlaklığı düzgün artırmaz; olmayan sınırlar gösterir ve gri baskıda sırası kaybolur.

**(b) Nitel palet: Okabe-Ito.** Kod sekiz renkli Okabe-Ito paletini kullanır: mavi #0072B2, kızıl #D55E00, yeşil #009E73, mor #CC79A7, turuncu #E69F00, açık mavi #56B4E9, sarı #F0E442, siyah. Bu palet renk körlüğünde ayırt edilsin diye seçilmiştir. Bu iddiaya güvenmek yerine aşağıdaki benzetimle sınıyoruz.

**(c) Tutarlı renk eşlemesi.** Bir yöntem bir yazıdaki bütün şekillerde aynı renkte olmalıdır. "tam model" bir şekilde mavi, ötekinde turuncuysa okur iki şekli yanlış eşler. Kod rengi sıraya değil ada bağlar: `RENK_ESLEME = {"tam": "mavi", ...}` ve `renk(ad)`. matplotlib'in renk döngüsü (`axes.prop_cycle`) çizim sırasına göre renk verir; seri sırası şekilden şekile değişirse renk de değişir. Bu yüzden önemli serilerde rengi açıkça ver.

**(d) Tek renk vurgusu.** Bir şekilde tek bulgu varsa yalnız onu renklendir, ötekileri gri yap. Göz önce renge gider. Kodun ablation şeklinde yalnız "− veri artırma" çubuğu kızıldır. Koşul adları: "− X", tam modelden yalnız X bileşeni çıkarılmış modeldir. "temel", bütün bileşenleri kapalı modeldir (Ders 0007'deki temel çizgi). Temel tek bir öğe değildir; bu yüzden "en çok düşüren öğe" yalnız tek bileşen çıkarmaları arasında aranır.

**(e) Renk körlüğü benzetimi: adımlar.** Amaç: iki rengin, belirli bir renk görme eksikliği olan bir okura ne kadar farklı göründüğünü bir sayıyla ölçmek.

![Türetme kartı: 4. Renk: palet, tutarlı eşleme ve renk körlüğü](gorsel/k2-tur-02.png)

*Türetme kartı: Renk: palet, tutarlı eşleme ve renk körlüğü (adımlar numaralı).*

**Eşik.** Bu ders en küçük Δ*E*₇₆'nın 10'dan büyük olmasını ister. Bu bir standart değildir: ince çizgi ve küçük nokta gibi küçük alanlarda renk farkı büyük alandakinden zor seçilir; 10 geniş bir paydır. Sonuç (kodun 3. bölümü): şekillerde kullanılan Okabe-Ito seri dörtlüsü (mavi, kızıl, yeşil, mor; kodda `SERI`) her kipte eşiği geçer: normal 53,6, protanopi 22,7, döteranopi 17,9, tritanopi 17,0 (mavi ile yeşil); matplotlib'in varsayılan `tab10` paletinin ilk dört rengi protanopide 4,6 (turuncu ile yeşil). Şekil 3 bu benzetimi gösterir.

![Okabe-Ito ve tab10 paletlerinin normal, protanopi, döteranopi, tritanopi ve gri ton benzetimi](gorsel/k2-sek-03.png)

*Şekil 3. Varsayılan `tab10` paletinin turuncusu ve yeşili protanopide neredeyse aynıdır (ΔE 4,6); Okabe-Ito'nun seri dörtlüsü (mavi, kızıl, yeşil, mor) her kipte ayrılır (en küçük ΔE 17,0). Alt satır gri ton baskıyı gösterir: iki palette de bazı renkler yakındır; renge ek olarak işaretçi ya da çizgi biçimi kullan.*

**(f) Gri ton.** Gri baskıda renk yerine yalnız *Y* kalır. Seri dörtlüsünün *Y* değerleri: mavi 0,152; kızıl 0,222; yeşil 0,257; mor 0,293. Kızıl, yeşil ve mor gri tonda birbirine yakındır (0,222 ile 0,293 arası). Bu yüzden renk tek ayırt edici olmamalıdır: çizgi biçimi (düz, kesikli), işaretçi (daire, kare) ya da doğrudan etiket ekle.

**(g) Zemine kontrast.** İnce bir çizgi zeminden yeterince ayrılmalıdır. Kontrast oranı WCAG 2'nin tanımıyla hesaplanır: (*Y*₁ + 0,05)/(*Y*₂ + 0,05), *Y*₁ ≥ *Y*₂. WCAG grafik öğeler için en az 3:1 ister. Sonuç: turuncu (2,25) ve açık mavi (2,31) beyaz zeminde 3'ün altındadır; koyu zeminde 8'e yakındır. Mavi, kızıl, yeşil ve mor iki zeminde de 3'ün üstündedir. Kod seri sırasını bu dördünden kurar: iki temada da aynı renk eşlemesi çalışır.

> **Sonuç: renk.** Nitel palet: Okabe-Ito. Rengi ada bağla, sıraya bağlama. Tek bulguyu tek renkle vurgula. Paleti benzetimle sına (ΔE ≥ 10). Renge ek olarak biçim ya da etiket kullan. Çizgi renginin zemine kontrastı ≥ 3.

#### 5. Eksen adı, birim ve başlık kuralı

![Türetme kartı: 5. Eksen adı, birim ve başlık kuralı](gorsel/k2-tur-03.png)

*Türetme kartı: Eksen adı, birim ve başlık kuralı (adımlar numaralı).*

#### 6. Hata çubuğu ve güven aralığı bandı

Hata çubuğu üç farklı büyüklükten birini gösterebilir. Formüller Ders 0008'dedir (Bölüm 2 ve 3); burada yalnız seçim kuralı var.

![Aynı beş tohumda üç farklı hata çubuğu: standart sapma, standart hata, güven aralığı](gorsel/k2-sek-04.png)

*Şekil 4. Aynı beş tohum (Ders 0008'in A yöntemi), üç farklı hata çubuğu. Ortalama 91,2 hepsinde aynı; çubuk boyu 0,16 ile 0,44 arasında değişir. Başlıkta hangisinin çizildiği yazılmazsa okur çubuğu yorumlayamaz.*

![Türetme kartı: 6. Hata çubuğu ve güven aralığı bandı](gorsel/k2-tur-04.png)

*Türetme kartı: Hata çubuğu ve güven aralığı bandı (adımlar numaralı, sonuç kutusu en altta).*

#### 7. Açık ve koyu tema için iki sürüm

Bu sitenin ders sayfaları okurun sistem temasına göre açık ya da koyu görünür (`ders.css`, `prefers-color-scheme`). Beyaz zeminli bir PNG koyu sayfada parlak bir dikdörtgen olur. Çözüm: aynı şekli iki temada üret ve tarayıcıya seçtir.

1. Tema yalnız zemin, yazı, eksen ve ızgara rengini değiştirir. Kodda `TEMALAR["acik"]` ve `TEMALAR["koyu"]`. Zemin, yazı ve ızgara renkleri `ders.css`'ten alınır: açık temada zemin `--kagit` (#ffffff), koyu temada `--zemin` (#14171b). Gri değerleri koda özgüdür.
2. Veri renkleri iki temada aynı kalır. Bu yüzden seri renkleri iki zeminde de 3:1 kontrastı geçenlerden seçilir (Bölüm 4g). Gri gibi nötr renkler temaya göre ayarlanır (açıkta #9aa0a6, koyuda #6b7280).
3. Aynı çizim fonksiyonu tema parametresiyle iki kez çağrılır: `ablation_ciz("acik")`, `ablation_ciz("koyu")`. Veri ve düzen tek yerde kalır.
4. HTML'de `<picture>` öğesi kullanılır: `<source srcset="..._koyu.png" media="(prefers-color-scheme: dark)">` ve ardından açık sürümün `<img>`'i. Tarayıcı temaya uyan dosyayı yükler. Bu dersteki ablation şekli böyle gömülüdür.
5. Medium'a açık tema sürümü yüklenir (`asama-3/YAZI-PLANI.md`: "açık tema, 1400 px, 2× ölçek").

#### 8. SVG ve PNG dışa aktarma, Medium'da görüntü genişliği

![Türetme kartı: 8. SVG ve PNG dışa aktarma, Medium'da görüntü genişliği](gorsel/k2-tur-05.png)

*Türetme kartı: SVG ve PNG dışa aktarma, Medium'da görüntü genişliği (adımlar numaralı, sonuç kutusu en altta).*

#### 9. excalidraw ile mimari ve akış şeması

Excalidraw elle çizilmiş görünümlü şemalar için açık kaynak bir çizim aracıdır (excalidraw.com). Sahne bir JSON dosyasıdır (`.excalidraw`): üst düzeyde `type`, `version`, `elements`, `appState`, `files` alanları vardır. Her öğenin `type` (`rectangle`, `arrow`, `text`), konum (`x`, `y`), boyut ve stil alanları vardır. Kutu içindeki yazı `containerId` ile kutuya bağlıdır; ok `startBinding` ve `endBinding` ile iki kutuya bağlıdır. Bağlı oklar kutu taşındığında onunla gelir.

Dört kural:

1. **Kutu:** bir kutu bir bileşendir. Yazı kısa bir addır (1-3 kelime). Aynı düzeydeki kutular aynı boydadır.
2. **Ok:** ok tek bir anlam taşır: veri akışı ya da çağrı. İki anlam gerekiyorsa çizgi biçimini ayır (düz: veri, kesikli: denetim) ve şeklin altında yaz. Ok kutunun kenarından başlar, kenarında biter; kutuya bağlanır.
3. **Hizalama:** ızgarayı aç (`gridSize` 20). Kutuların konum ve boyutu ızgaranın katıdır. Aralıklar eşittir. Akış tek yönlüdür: soldan sağa ya da yukarıdan aşağıya.
4. **Tek renk vurgusu:** bütün kutular renksizdir; yalnız şeklin bulgusu olan kutu renklidir (darboğaz, yeni bileşen, değişen parça). İki renk iki bulgu demektir; o zaman iki şekil yap.

![Dağınık ve hizalı mimari şema karşılaştırması](gorsel/k2-sek-05.png)

*Şekil 5. Aynı dört bileşen iki düzende. Solda renkler ve kayık hizalar dikkati dağıtır. Sağda kutular eşit, aralıklar eşit, akış tek yönlü; tek renk vurgu şeklin söylediği bileşeni gösterir.*

**Çalışma yolu.** (1) Kâğıtta kutuları ve okları listele. (2) Excalidraw'da ızgarayı aç, kutuları çiz, oku kutu kenarına bağla. (3) Vurguyu en son ekle. (4) Dışa aktarırken PNG ya da SVG seç; aracın "sahneyi göm" (embed scene) seçeneği sahneyi görüntü dosyasının içine koyar, dosya sonra yeniden açılıp düzenlenebilir. (5) `.excalidraw` dosyasını kodla aynı depoda tut; şema kodla birlikte sürümlenir.

**Kodla üretim.** Sahne JSON olduğu için kodla da üretilebilir. Kodun 8. bölümü beş kutulu bir video analitiği hattını `0013_mimari.excalidraw` olarak yazar ve dört kuralı otomatik denetler: ızgara katları, eşit boy ve aralık, bağların iki yönlü tutarlılığı, tek vurgu rengi. Dosyadaki bir kutu ve bir ok:

```
{"id": "e001", "type": "rectangle", "x": 40, "y": 120, "width": 160, "height": 80,
 "backgroundColor": "transparent", "roundness": {"type": 3},
 "boundElements": [{"type": "text", "id": "e002"}, {"type": "arrow", "id": "e011"}], ...}
{"id": "e011", "type": "arrow", "x": 208, "y": 160.0, "width": 44, "height": 0,
 "points": [[0, 0], [44, 0]], "endArrowhead": "arrow",
 "startBinding": {"elementId": "e001", "focus": 0, "gap": 8},
 "endBinding": {"elementId": "e003", "focus": 0, "gap": 8}, ...}
```

Ok, kutunun sağ kenarından (40 + 160 = 200) `gap` = 8 kadar sağda (*x* = 208) ve kutunun dikey ortasında (120 + 80/2 = 160) başlar. `points` başlangıca göre görelidir: uç 208 + 44 = 252'dedir, bu da sonraki kutunun sol kenarının (260) 8 solu. Dosyanın Excalidraw'a sürükle-bırak ile açılması bu makinede denenmedi (tarayıcı kullanılmadı). Excalidraw içe aktarırken eksik alanları varsayılanla doldurur; açılmazsa en kolay yol şemayı uygulamada aynı kurallarla elle çizmektir. Kod ayrıca aynı koordinatlardan matplotlib ile bir önizleme çizer (Şekil 9); `path.sketch` ayarı çizgilere elle çizilmiş görünümü verir.

#### 10. Şekli kendin üretme ve başka kaynaktan şekilde kaynak gösterme

1. **Kural: şekli kendin üret.** Kendi verinden, kendi kodunla. Kod depoda durur; okur şekli yeniden üretebilir. Bu, Ders 0006'daki yeniden üretilebilirlik ilkesinin şekle uygulanmasıdır.
2. **Başka bir makalenin şeklini ekran görüntüsüyle alma.** Şekil o yazarların eseridir. Makalenin arXiv sayfası lisansını gösterir. Bazı makaleler açık lisanslıdır (ör. CC BY: atıfla yeniden kullanım serbesttir); arXiv'in varsayılan lisansı ise yalnız arXiv'e dağıtım izni verir, okura yeniden kullanım izni vermez. Lisans izin vermiyorsa şekli kullanma.
3. **Tercih edilen yol: veriden yeniden çiz.** Makalenin tablosundaki sayılardan kendi stilinle yeni şekil çiz. Şekil yazısına kaynağı yaz: "Veri: Ad ve ark. (yıl), Tablo 2." Sayılar senin değil; atıf zorunludur.
4. **Uyarlama:** başkasının şemasını kendi çizimine dönüştürdüysen: "Ad ve ark. (yıl), Şekil 3'ten uyarlanmıştır." Değişikliği yaz ("yalnız kodlayıcı gösterildi").
5. **Doğrudan kullanım (lisans izin veriyorsa):** "Kaynak: Ad ve ark. (yıl), Şekil 1. Lisans: CC BY 4.0." Bağlantıyı ekle.

#### 11. Şekil yazısı (caption): tek cümlede bulgu

Şekil yazısının ilk cümlesi bulguyu söyler. Sonraki cümleler okurun şekli doğru okuması için gerekeni verir. Şablon:

1. **Bulgu (tek cümle):** "Tek bileşen çıkarmaları içinde veri artırma doğruluğu en çok düşürür (−1,80 yüzde puanı); temel (bütün bileşenler kapalı) −3,20."
2. **Ne çizildi:** "Çubuk: tam modele göre ortalama fark; nokta: 5 eşli tohum."
3. **Belirsizlik:** "Hata çubuğu: farkın %95 t güven aralığı."
4. **Gerekirse kaynak ve koşul:** "Yapay örnek veri." ya da "Veri: …, Tablo 2."

Kötü: "Şekil 7. Ablation sonuçları." İyi: "Şekil 7. Tek bileşen çıkarmaları içinde veri artırma doğruluğu en çok düşürür; EMA'nın etkisi gürültü içindedir. Çubuk: tam modele göre ortalama fark; nokta: 5 eşli tohum; hata çubuğu: farkın %95 t güven aralığı." Bu ders bütün şekil yazılarını bu şablonla yazar.

#### 12. Gecikme-verim eğrisinin çizim modeli

Batch boyutu, gecikme ve verim arasındaki ödünleşim Aşama 8, Ders 0020'nin konusudur. Burada yalnız şekli çizmek için gereken üç sonuç kullanılır. Model (Ders 0020): bir batch'in süresi *t*(*B*) = *a* + *b* *B*; *a* sabit yük, *b* örnek başına maliyet. Kod gürültüyü çarpımsal log-normal alır: gecikme `ℓ = t(B) e^σZ`, *Z* ∼ *N*(0, 1). ℓ\*: SLO'nun p95 gecikme sınırı. *V*(*B*): verim.

![Türetme kartı: 12. Gecikme-verim eğrisinin çizim modeli](gorsel/k2-tur-06.png)

*Türetme kartı: Gecikme-verim eğrisinin çizim modeli (adımlar numaralı).*

**Çizim kararları.** Sol panel: x'te batch boyutu (log2 ölçek, çünkü değerler ikiye katlanır), y'de medyan gecikme ve p5-p95 yayılım bandı, SLO yatay çizgisi. Sağ panel: x'te p95 gecikme, y'de verim; her nokta bir batch boyutu ve `annotate` ile etiketlenir. SLO dikey çizgisinin solundaki en yüksek nokta seçimdir; tek renk vurgusuyla gösterilir.

### Elle örnek: boyut, renk, aralık, gecikme, ok

Her adım küçük sayılarla elle yapılır. Sonuçlar kodun çıktısıyla karşılaştırılır (Kod bölümü).

#### Adım 1: Medium şeklinde yazının görünen boyu

*w* = 7 in, *ρ* = 200, *W* = 700 px, küçük yazı *p* = 10 pt.

![Türetme kartı: Adım 1: Medium şeklinde yazının görünen boyu](gorsel/k2-tur-07.png)

*Türetme kartı: Adım 1: Medium şeklinde yazının görünen boyu (adımlar numaralı).*

Kod: `dpi=100: ... 13.89 px` ve `dpi=200: ... 27.78 px ... 700 px'e ölçeklenince kutu 13.89 px`; fark 0,000 px.

#### Adım 2: makaleye küçültme ve çizgi kalınlığı

![Türetme kartı: Adım 2: makaleye küçültme ve çizgi kalınlığı](gorsel/k2-tur-08.png)

*Türetme kartı: Adım 2: makaleye küçültme ve çizgi kalınlığı (adımlar numaralı).*

#### Adım 3: #0072B2'nin parlaklığı ve beyaza kontrastı

![Türetme kartı: Adım 3: #0072B2'nin parlaklığı ve beyaza kontrastı](gorsel/k2-tur-09.png)

*Türetme kartı: Adım 3: #0072B2'nin parlaklığı ve beyaza kontrastı (adımlar numaralı).*

Kod: `doğrusal [0. 0.16827 0.4452]; Y = 0.15249; beyaza kontrast 5.185`.

#### Adım 4: ablation çubuğunun hata çubuğu

Tam model (Ders 0008'in A yöntemi): 91,2; 90,8; 91,6; 90,9; 91,5. "− veri artırma" aynı tohumlarla: 89,4; 89,0; 89,9; 89,1; 89,6.

![Tablo](gorsel/k2-tab-03.png)

![Türetme kartı: Adım 4: ablation çubuğunun hata çubuğu](gorsel/k2-tur-10.png)

*Türetme kartı: Adım 4: ablation çubuğunun hata çubuğu (adımlar numaralı).*

Kod: `- veri artırma d = [-1.8 -1.8 -1.7 -1.8 -1.9] -> ort -1.800, s_d 0.0707, %95 GA [-1.888, -1.712]`. Kod ayrıca çizilen hata çubuğunun uçlarını şekilden geri okur ve bu aralıkla karşılaştırır.

#### Adım 5: gecikme-verim noktası ve SLO sınırı

*a* = 2 ms, *b* = 0,5 ms, *σ* = 0,08, ℓ\* = 15 ms.

![Türetme kartı: Adım 5: gecikme-verim noktası ve SLO sınırı](gorsel/k2-tur-11.png)

*Türetme kartı: Adım 5: gecikme-verim noktası ve SLO sınırı (adımlar numaralı).*

#### Adım 6: excalidraw okunun uçları

![Türetme kartı: Adım 6: excalidraw okunun uçları](gorsel/k2-tur-12.png)

*Türetme kartı: Adım 6: excalidraw okunun uçları (adımlar numaralı).*

### Kod: yayın stili yardımcısı, ablation, gecikme-verim, excalidraw

Dosya: `asama-9/kod/0013_sekil_uretimi.py`. Çalıştırma (depo kökünden): `asama-2/.venv/Scripts/python.exe asama-9/kod/0013_sekil_uretimi.py`. Ortam: Python 3.12.10, NumPy 2.5.5, SciPy 1.18.1, Matplotlib 3.11.2. Yalnız CPU; bu makinede yaklaşık 6 saniye. Bütün sayılar yapay örnek veridir. Çıktılar `asama-9/kod/cikti/0013_*` altına yazılır: altı PNG, bir SVG, bir `.excalidraw`. 30 denetimin her biri `[GEÇTİ]` ya da `[KALDI]` basar.

```
"""Ders 0013: şekil üretimi — matplotlib yayın stili ve excalidraw sahnesi.

Bölümler:
1. Yayın stili yardımcısı: ortam profilleri, tema, palet, rcParams, kaydetme
2. Yazı boyutu, çizgi kalınlığı ve DPI: görünen piksel türetmesinin ölçümle denetimi
3. Renk: renk körlüğü benzetimi, ΔE uzaklığı, gri ton ve kontrast
4. Ablation sonucu: güven aralıklı çubuk grafik (açık ve koyu tema, PNG ve SVG)
5. Gecikme-verim eğrisi (yapay ölçüm)
6. Şekil türleri: GridSpec ile beş panel ve güven aralığı bandı
7. Şekil denetçisi: eksen adı, birim, en küçük yazı, taşma, çakışma
8. Excalidraw sahnesi: mimari şema JSON'u, denetimi ve önizlemesi
Bütün sayılar yapay örnek veridir. Yalnız CPU; tohum sabit; birkaç saniyede biter.
"""
import io
import json
import sys
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from cycler import cycler
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import FuncFormatter
from scipy import stats

CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
TOHUM = 13
sys.stdout.reconfigure(encoding="utf-8")          # Windows konsolunda Δ, ≥ gibi karakterler için
sonuclar = []


def denetle(ad, kosul):
    print(f"  [{'GEÇTİ' if kosul else 'KALDI'}] {ad}")
    sonuclar.append(bool(kosul))


# ============================================================ 1. yayın stili
# Ortam profili: şeklin basıldığı ya da gösterildiği genişlik ve yazı boyutları.
# hedef_px: şeklin ekranda kaplayacağı CSS piksel genişliği (None: kâğıtta gerçek boy).
ORTAMLAR = {
    "medium": dict(genislik_in=7.0, oran=0.62, dpi=200, yazi_pt=11, kucuk_pt=10, cizgi_pt=1.5, hedef_px=700),
    "makale": dict(genislik_in=3.3, oran=0.75, dpi=300, yazi_pt=8, kucuk_pt=7, cizgi_pt=1.0, hedef_px=None),
    "slayt":  dict(genislik_in=10.0, oran=0.56, dpi=150, yazi_pt=18, kucuk_pt=16, cizgi_pt=2.5, hedef_px=1440),
}
# Tema: zemin, yazı ve ızgara ders.css'ten (açıkta --kagit, koyuda --zemin); gri koda özgüdür.
TEMALAR = {
    "acik": dict(zemin="#ffffff", metin="#1f2328", soluk="#5c6570", izgara="#dcd8cf", gri="#9aa0a6"),
    "koyu": dict(zemin="#14171b", metin="#e3e6ea", soluk="#9aa4af", izgara="#343a42", gri="#6b7280"),
}
# Okabe-Ito paleti: renk körlüğünde ayırt edilebilir sekiz renk.
PALET = {"mavi": "#0072B2", "kizil": "#D55E00", "yesil": "#009E73", "mor": "#CC79A7",
         "turuncu": "#E69F00", "acik_mavi": "#56B4E9", "sari": "#F0E442", "siyah": "#000000"}
SERI = ["mavi", "kizil", "yesil", "mor"]          # seri sırası (dördü de iki temada 3:1 kontrastı geçer)
# Tutarlı renk eşlemesi: aynı yöntem her şekilde aynı renkte.
RENK_ESLEME = {"tam": "mavi", "- veri artırma": "kizil", "- mixup": "yesil", "- EMA": "mor", "temel": "gri"}
VURGU_RENK = "#ffc9c9"           # şemada tek vurgu rengi; veri renklerinden ayrı


def renk(ad, tema="acik"):
    anahtar = RENK_ESLEME.get(ad, ad)
    return TEMALAR[tema]["gri"] if anahtar == "gri" else PALET[anahtar]


def yayin_stili(ortam="medium", tema="acik"):
    """plt.rc_context ile kullanılacak rcParams sözlüğü."""
    o, t = ORTAMLAR[ortam], TEMALAR[tema]
    return {
        "figure.figsize": (o["genislik_in"], o["genislik_in"] * o["oran"]),
        "figure.dpi": 100, "savefig.dpi": o["dpi"],
        "figure.constrained_layout.use": True,
        "font.family": "DejaVu Sans",
        "font.size": o["yazi_pt"], "axes.labelsize": o["yazi_pt"], "axes.titlesize": o["yazi_pt"],
        "xtick.labelsize": o["kucuk_pt"], "ytick.labelsize": o["kucuk_pt"], "legend.fontsize": o["kucuk_pt"],
        "lines.linewidth": o["cizgi_pt"], "axes.linewidth": 0.8, "lines.markersize": 5,
        "axes.prop_cycle": cycler(color=[PALET[k] for k in SERI]),
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.linewidth": 0.6, "grid.color": t["izgara"], "axes.axisbelow": True,
        "figure.facecolor": t["zemin"], "axes.facecolor": t["zemin"], "savefig.facecolor": t["zemin"],
        "text.color": t["metin"], "axes.labelcolor": t["metin"], "axes.edgecolor": t["soluk"],
        "xtick.color": t["soluk"], "ytick.color": t["soluk"],
        "xtick.labelcolor": t["metin"], "ytick.labelcolor": t["metin"],
        "legend.frameon": False, "errorbar.capsize": 4,
        "svg.fonttype": "none",            # SVG'de yazı yol (path) değil, düzenlenebilir metin
    }


def virgul_eksen(ax, eksenler="xy"):
    """Eksen sayılarında ondalık virgül ve gerçek eksi işareti."""
    bicim = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",").replace("-", "−"))
    if "x" in eksenler:
        ax.xaxis.set_major_formatter(bicim)
    if "y" in eksenler:
        ax.yaxis.set_major_formatter(bicim)


def kaydet(fig, ad, ortam="medium", svg=False):
    """PNG'yi ortamın DPI'sıyla kaydeder; bbox_inches kullanılmaz, boyut sabit kalır."""
    yol = CIKTI / f"0013_{ad}.png"
    fig.savefig(yol, dpi=ORTAMLAR[ortam]["dpi"])
    yollar = [yol]
    if svg:
        yollar.append(CIKTI / f"0013_{ad}.svg")
        fig.savefig(yollar[-1], format="svg")
    return yollar


def gorunen_px(pt, ortam="medium"):
    """pt boyutlu yazının hedef genişlikte görünen CSS pikseli: pt * W / (72 * w_in)."""
    o = ORTAMLAR[ortam]
    return pt * o["hedef_px"] / (72 * o["genislik_in"])


print("=== 1. Yayın stili yardımcısı ===")
for ad, o in ORTAMLAR.items():
    px = f"{gorunen_px(o['kucuk_pt'], ad):.2f} px" if o["hedef_px"] else "kâğıtta gerçek boy"
    print(f"  {ad:7s}: {o['genislik_in']} in x {o['dpi']} dpi = {round(o['genislik_in'] * o['dpi'])} px; "
          f"yazı {o['yazi_pt']} pt, küçük {o['kucuk_pt']} pt -> {px}")
stil = yayin_stili("medium", "acik")
with plt.rc_context(stil):
    denetle("rc_context içinde font.size = 11", plt.rcParams["font.size"] == 11)
denetle("rc_context dışında font.size eski değerine döndü", plt.rcParams["font.size"] == 10)

# ============================================================ 2. yazı, çizgi, DPI
print("\n=== 2. Yazı boyutu, çizgi kalınlığı ve DPI ===")


def yazi_olc(dpi, pt=10):
    fig = plt.figure(figsize=(7, 4.34), dpi=dpi)
    t = fig.text(0.5, 0.5, "Hg", fontsize=pt)
    fig.canvas.draw()
    h = t.get_window_extent().height
    cizgi = fig.canvas.get_renderer().points_to_pixels(1.5)
    plt.close(fig)
    return h, cizgi


for dpi in (100, 200):
    h, c = yazi_olc(dpi)
    print(f"  dpi={dpi}: 10 pt -> pt*dpi/72 = {10 * dpi / 72:.2f} px (em); 'Hg' kutusu {h:.2f} px; "
          f"1,5 pt çizgi {c:.3f} px; 700 px'e ölçeklenince kutu {h * 700 / (7 * dpi):.2f} px")
h100, c100 = yazi_olc(100)
h200, c200 = yazi_olc(200)
denetle("çizgi: points_to_pixels(1.5) = 1.5*dpi/72 (iki DPI)", np.isclose(c100, 1.5 * 100 / 72) and np.isclose(c200, 1.5 * 200 / 72))
denetle(f"yazı kutusu DPI ile doğrusal büyür: oran {h200 / h100:.4f} ~ 2 (±%2)", abs(h200 / h100 - 2) < 0.04)
fark = abs(h200 * 700 / 1400 - h100 * 700 / 700)
denetle(f"aynı sütuna ölçeklenince görünen boy DPI'dan bağımsız: fark {fark:.3f} px < 0,5", fark < 0.5)
print(f"  makaleye küçültme: 7 in şekil 3,3 in sütuna sığdırılırsa 10 pt -> {10 * 3.3 / 7:.2f} pt")

with plt.rc_context(yayin_stili("medium")):
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    ax.set_xlabel("x (birim)")
    ax.set_ylabel("y (birim)")
    tampon = io.BytesIO()
    fig.savefig(tampon, format="png", dpi=200)
    tampon.seek(0)
    boy = plt.imread(tampon).shape
    tampon = io.BytesIO()
    fig.savefig(tampon, format="png", dpi=200, bbox_inches="tight")
    tampon.seek(0)
    boy_siki = plt.imread(tampon).shape
    plt.close(fig)
print(f"  PNG boyu (yükseklik, genişlik): sabit {boy[:2]}; bbox_inches='tight' ile {boy_siki[:2]}")
denetle("PNG = 7 in x 200 dpi = 1400 px genişlik, 868 px yükseklik", boy[:2] == (868, 1400))
denetle("bbox_inches='tight' piksel boyunu değiştirir", boy_siki[:2] != (868, 1400))

# ============================================================ 3. renk
print("\n=== 3. Renk: renk körlüğü benzetimi, ΔE, gri ton, kontrast ===")
# Machado, Oliveira, Fernandes (2009) tam şiddet benzetim matrisleri (doğrusal RGB'de uygulanır).
CVD = {
    "protan": np.array([[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]]),
    "deutan": np.array([[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.011820, 0.042940, 0.968881]]),
    "tritan": np.array([[1.255528, -0.076749, -0.178779], [-0.078411, 0.930809, 0.147602], [0.004733, 0.691367, 0.303900]]),
}
RGB2XYZ = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
BEYAZ = RGB2XYZ.sum(axis=1)                       # D65 beyazı: RGB = (1, 1, 1)


def hex_rgb(h):
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)]) / 255


def dogrusal(c):
    """sRGB (gama kodlu) -> doğrusal ışık."""
    c = np.asarray(c, dtype=float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def gama(c):
    """doğrusal -> sRGB (gösterim için)."""
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)


def lab(lin):
    t = RGB2XYZ @ lin / BEYAZ
    d = 6 / 29
    f = np.where(t > d ** 3, np.cbrt(t), t / (3 * d ** 2) + 4 / 29)
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


def delta_e(a, b):
    return float(np.linalg.norm(lab(a) - lab(b)))


def benzet(lin, kip):
    return lin if kip == "normal" else np.clip(CVD[kip] @ lin, 0, 1)


def parlaklik(h):
    return float(np.array([0.2126, 0.7152, 0.0722]) @ dogrusal(hex_rgb(h)))


def kontrast(h1, h2):
    l1, l2 = sorted([parlaklik(h1), parlaklik(h2)], reverse=True)
    return (l1 + 0.05) / (l2 + 0.05)


# Elle örnek: #0072B2
c = hex_rgb("#0072B2")
cl = dogrusal(c)
print(f"  #0072B2: sRGB {np.round(c, 4)} -> doğrusal {np.round(cl, 5)}; Y = {parlaklik('#0072B2'):.5f}; "
      f"beyaza kontrast {kontrast('#0072B2', '#ffffff'):.3f}")
OKABE4 = [PALET[k] for k in SERI]                # şekillerde kullanılan seri dörtlüsü
TAB4 = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]       # matplotlib varsayılanı (tab10) ilk dört
ESIK_DE = 10.0
en_kucuk = {}
for ad, p in [("Okabe-Ito", OKABE4), ("tab10", TAB4)]:
    satir = []
    for kip in ["normal", "protan", "deutan", "tritan"]:
        renkler = [benzet(dogrusal(hex_rgb(h)), kip) for h in p]
        m = min(delta_e(a, b) for a, b in combinations(renkler, 2))
        en_kucuk[(ad, kip)] = m
        satir.append(f"{kip} {m:5.1f}")
    print(f"  {ad:9s} en küçük çift ΔE76: " + " | ".join(satir))
denetle(f"Okabe-Ito (4 renk): her kipte en küçük ΔE >= {ESIK_DE:g}", min(v for (a, _), v in en_kucuk.items() if a == "Okabe-Ito") >= ESIK_DE)
denetle(f"tab10 (4 renk): protan kipinde en küçük ΔE < {ESIK_DE:g} (turuncu-yeşil karışır)", en_kucuk[("tab10", "protan")] < ESIK_DE)
gri_ton = sorted(parlaklik(h) for h in OKABE4)
print(f"  Okabe-Ito dört rengin parlaklığı (Y): {[round(v, 3) for v in gri_ton]}")
print("  Kontrast (renk : açık zemin / koyu zemin), eşik 3:")
gecen = []
for k in ["mavi", "kizil", "yesil", "mor", "turuncu", "acik_mavi"]:
    ka, kk = kontrast(PALET[k], TEMALAR["acik"]["zemin"]), kontrast(PALET[k], TEMALAR["koyu"]["zemin"])
    print(f"    {k:9s} {PALET[k]}: {ka:5.2f} / {kk:5.2f}")
    if ka >= 3 and kk >= 3:
        gecen.append(k)
print(f"  iki temada da >= 3: {gecen}")
denetle("seri renklerinin dördü (mavi, kızıl, yeşil, mor) iki temada da kontrast >= 3", all(k in gecen for k in SERI))
denetle("turuncu açık zeminde kontrast < 3 (çizgi rengi olarak seçilmez)", "turuncu" not in gecen)

# Palet şekli: satırlar görme kipi, sütunlar renk
with plt.rc_context(yayin_stili("medium")):
    fig, ax = plt.subplots(figsize=(7, 3.4))
    kipler = ["normal", "protan", "deutan", "tritan", "gri"]
    for i, kip in enumerate(kipler):
        for j, h in enumerate(OKABE4 + TAB4):
            lin = dogrusal(hex_rgb(h))
            if kip == "gri":
                y = float(np.array([0.2126, 0.7152, 0.0722]) @ lin)
                g = gama(np.array([y, y, y]))
            else:
                g = gama(benzet(lin, kip))
            ax.add_patch(plt.Rectangle((j + (0.4 if j >= 4 else 0), -i), 0.9, 0.85, color=g))
    ax.set_xlim(-0.1, 8.4)
    ax.set_ylim(-4.2, 0.95)
    ax.set_yticks([-i + 0.42 for i in range(5)], ["normal", "protanopi", "döteranopi", "tritanopi", "gri ton"])
    ax.set_xticks([1.95, 6.35], ["Okabe-Ito (seri dörtlüsü)", "tab10 (ilk dört)"])
    ax.tick_params(length=0)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    kaydet(fig, "palet")
    plt.close(fig)

# ============================================================ 4. ablation
print("\n=== 4. Ablation: güven aralıklı çubuk grafik ===")
# Yapay örnek: 5 eşli tohum; "tam" satırı Ders 0008'deki A yöntemiyle aynı sayılar.
ABLATION = {
    "tam":            [91.2, 90.8, 91.6, 90.9, 91.5],
    "- veri artırma": [89.4, 89.0, 89.9, 89.1, 89.6],
    "- mixup":        [90.9, 90.2, 91.3, 90.5, 91.1],
    "- EMA":          [91.3, 90.5, 91.6, 90.7, 91.6],
    "temel":          [87.9, 87.5, 88.6, 87.7, 88.3],
}


def t_araligi(x, guven=0.95):
    x = np.asarray(x, dtype=float)
    n = x.size
    s = x.std(ddof=1)
    tk = stats.t.ppf(0.5 + guven / 2, df=n - 1)
    return x.mean(), s, tk, tk * s / np.sqrt(n)


ort, s, tk, yg = t_araligi(ABLATION["tam"])
print(f"  tam: ortalama {ort:.3f}, s {s:.4f}, t* {tk:.4f}, yarı genişlik {yg:.4f}")
kosullar = [k for k in ABLATION if k != "tam"]
farklar = {k: np.round(np.array(ABLATION[k]) - np.array(ABLATION["tam"]), 10) for k in kosullar}
ozet = {}
for k in kosullar:
    m, sd, _, h = t_araligi(farklar[k])
    ozet[k] = (m, m - h, m + h)
    print(f"  {k:15s} d = {farklar[k]} -> ort {m:+.3f}, s_d {sd:.4f}, %95 GA [{m - h:+.3f}, {m + h:+.3f}]"
          f"{'  (sıfırı içerir)' if m - h < 0 < m + h else ''}")
VURGU = "- veri artırma"


def ablation_ciz(tema):
    T = TEMALAR[tema]
    with plt.rc_context(yayin_stili("medium", tema)):
        fig, ax = plt.subplots()
        x = np.arange(len(kosullar))
        m = np.array([ozet[k][0] for k in kosullar])
        alt = np.array([ozet[k][1] for k in kosullar])
        ust = np.array([ozet[k][2] for k in kosullar])
        ax.bar(x, m, width=0.6, color=[renk(k, tema) if k == VURGU else T["gri"] for k in kosullar], zorder=2)
        kap = ax.errorbar(x, m, yerr=[m - alt, ust - m], fmt="none", ecolor=T["metin"], elinewidth=1.2, zorder=3)
        kaydirma = np.linspace(-0.12, 0.12, 5)
        for i, k in enumerate(kosullar):
            ax.scatter(x[i] + kaydirma, farklar[k], s=14, color=T["metin"], alpha=0.75, zorder=4, linewidths=0)
        ax.axhline(0, color=T["metin"], linewidth=0.8)
        ax.set_xticks(x, [k.replace("- ", "− ") for k in kosullar])     # etikette gerçek eksi işareti
        ax.set_ylabel("Test doğruluğu farkı (yüzde puanı)")
        ax.set_xlabel("Ablation koşulu")
        virgul_eksen(ax, "y")
        yollar = kaydet(fig, f"ablation_{tema}", svg=(tema == "acik"))
    return fig, kap, yollar


for tema in ("acik", "koyu"):
    fig, kap, yollar = ablation_ciz(tema)
    if tema == "acik":
        bolumler = kap.lines[2][0].get_segments()
        okunan = [(sg[0][1], sg[1][1]) for sg in bolumler]
        beklenen = [(ozet[k][1], ozet[k][2]) for k in kosullar]
        denetle("hata çubuğu uçları t aralığıyla aynı (şekilden geri okundu)", np.allclose(okunan, beklenen))
        fig_ablation = fig
    else:
        plt.close(fig)
    boy = plt.imread(yollar[0]).shape
    print(f"  {yollar[0].name}: {boy[1]} x {boy[0]} px, {yollar[0].stat().st_size / 1024:.1f} KB")
    denetle(f"{tema}: PNG genişliği 1400 px", boy[1] == 1400)
svg_metin = (CIKTI / "0013_ablation_acik.svg").read_text(encoding="utf-8")
tampon = io.StringIO()
with plt.rc_context({"svg.fonttype": "path"}):
    fig_ablation.savefig(tampon, format="svg")
svg_yol = tampon.getvalue()
print(f"  SVG fonttype='none': {len(svg_metin) / 1024:.1f} KB, <text> sayısı {svg_metin.count('<text')}; "
      f"fonttype='path': {len(svg_yol) / 1024:.1f} KB, <text> sayısı {svg_yol.count('<text')}")
denetle("SVG'de yazı düzenlenebilir metin olarak duruyor (fonttype='none')", svg_metin.count("<text") > 0 and "doğruluğu" in svg_metin)
denetle("fonttype='path' ile SVG'de <text> yok (yazı yola çevrildi)", svg_yol.count("<text") == 0)

# ============================================================ 5. gecikme-verim
print("\n=== 5. Gecikme-verim eğrisi (yapay ölçüm) ===")
rng = np.random.default_rng(TOHUM)
A_MS, B_MS, SIGMA, SLO = 2.0, 0.5, 0.08, 15.0          # t(B) = a + b*B; çarpımsal log-normal gürültü
BATCH = np.array([1, 2, 4, 8, 16, 32, 64])
ornekler = {B: (A_MS + B_MS * B) * np.exp(SIGMA * rng.standard_normal(300)) for B in BATCH}
medyan = np.array([np.median(ornekler[B]) for B in BATCH])
p5 = np.array([np.percentile(ornekler[B], 5) for B in BATCH])
p95 = np.array([np.percentile(ornekler[B], 95) for B in BATCH])
verim = BATCH / medyan * 1000                           # örnek/s
for B, md, a5, a95, v in zip(BATCH, medyan, p5, p95, verim):
    print(f"  B={B:2d}: medyan {md:6.2f} ms, p5 {a5:6.2f}, p95 {a95:6.2f} ms, verim {v:7.1f} örnek/s")
X = np.column_stack([np.ones_like(BATCH, dtype=float), BATCH])
a_hat, b_hat = np.linalg.lstsq(X, medyan, rcond=None)[0]
print(f"  en küçük kareler: a = {a_hat:.3f} ms (gerçek {A_MS}), b = {b_hat:.4f} ms (gerçek {B_MS})")
print(f"  doyma verimi 1/b = {1000 / B_MS:.0f} örnek/s; yarı doyma B = a/b = {A_MS / B_MS:g}")
B_analitik = (SLO / np.exp(1.645 * SIGMA) - A_MS) / B_MS
B_secilen = BATCH[p95 <= SLO].max()
print(f"  SLO p95 <= {SLO:g} ms: analitik B <= {B_analitik:.2f}; ızgarada seçilen B = {B_secilen}, "
      f"verim {verim[BATCH == B_secilen][0]:.1f} örnek/s")
denetle("a ve b tahmini gerçeğe yakın (|Δa| < 0,1 ms, |Δb| < 0,01 ms)", abs(a_hat - A_MS) < 0.1 and abs(b_hat - B_MS) < 0.01)
denetle("ölçülen seçim, analitik sınırın altındaki en büyük ızgara değeri", B_secilen == BATCH[BATCH <= B_analitik].max())
denetle("verim B ile artar ve 1/b'nin altında kalır", np.all(np.diff(verim) > 0) and verim.max() < 1000 / B_MS)

with plt.rc_context(yayin_stili("medium")):
    T = TEMALAR["acik"]
    fig, (ax1, ax2) = plt.subplots(1, 2)
    ax1.fill_between(BATCH, p5, p95, color=PALET["mavi"], alpha=0.2, linewidth=0, label="p5-p95 yayılımı")
    ax1.plot(BATCH, medyan, "o-", color=PALET["mavi"], label="medyan")
    ax1.axhline(SLO, color=T["metin"], linestyle="--", linewidth=1)
    ax1.text(1, SLO + 0.6, "SLO p95 = 15 ms", fontsize=10)
    ax1.set_xscale("log", base=2)
    ax1.set_xticks(BATCH, [str(b) for b in BATCH])
    ax1.minorticks_off()
    ax1.set_xlabel("Batch boyutu B (örnek)")
    ax1.set_ylabel("Gecikme (ms)")
    ax1.legend(loc="upper left", bbox_to_anchor=(0, 0.9))
    secim = BATCH == B_secilen
    ax2.plot(p95, verim, "o-", color=T["gri"])
    ax2.plot(p95[secim], verim[secim], "o", color=PALET["kizil"], markersize=9, zorder=3)
    ax2.axvline(SLO, color=T["metin"], linestyle="--", linewidth=1)
    for B, xv, yv in zip(BATCH, p95, verim):
        ax2.annotate(f"B={B}", (xv, yv), xytext=(4, -12), textcoords="offset points", fontsize=10)
    ax2.set_xscale("log", base=2)
    ax2.set_xticks([4, 8, 16, 32], ["4", "8", "16", "32"])
    ax2.minorticks_off()
    ax2.set_xlabel("p95 gecikme (ms)")
    ax2.set_ylabel("Verim (örnek/s)")
    virgul_eksen(ax1, "y")
    fig_gecikme = fig
    kaydet(fig, "gecikme_verim")

# ============================================================ 6. şekil türleri
print("\n=== 6. Şekil türleri: GridSpec ile beş panel ===")
rng = np.random.default_rng(TOHUM + 1)
epoch = np.arange(1, 31)
egriler = np.array([90 - 30 * np.exp(-epoch / 6) + rng.normal(0, 0.8, epoch.size) for _ in range(5)])
e_ort = egriler.mean(axis=0)
e_yg = stats.t.ppf(0.975, 4) * egriler.std(axis=0, ddof=1) / np.sqrt(5)
print(f"  öğrenme eğrisi: epoch 30'da ortalama {e_ort[-1]:.2f}, %95 GA yarı genişlik {e_yg[-1]:.2f}; "
      f"bant ortalama yarı genişliği {e_yg.mean():.2f}")
param = rng.uniform(5, 90, 20)
dogruluk = 84 + 3 * np.log(param) + rng.normal(0, 0.8, 20)
r = np.corrcoef(np.log(param), dogruluk)[0, 1]
print(f"  ilişki paneli: ln(parametre) ile doğruluk korelasyonu r = {r:.3f}")
with plt.rc_context(yayin_stili("medium")):
    T = TEMALAR["acik"]
    fig = plt.figure(figsize=(7, 5.4))
    gs = GridSpec(2, 3, figure=fig, height_ratios=[1, 1.1])
    axa = fig.add_subplot(gs[0, 0])
    axb = fig.add_subplot(gs[0, 1])
    axc = fig.add_subplot(gs[0, 2])
    axd = fig.add_subplot(gs[1, :2])
    axe = fig.add_subplot(gs[1, 2])
    m = [ozet[k][0] for k in kosullar]
    axa.bar(range(4), m, color=[renk(k) if k == VURGU else T["gri"] for k in kosullar])
    axa.set_xticks(range(4), ["− artırma", "− mixup", "− EMA", "temel"], rotation=90)
    axa.set_xlabel("Koşul")
    axa.set_ylabel("Fark (puan)")
    axa.set_title("(a) Karşılaştırma")
    axb.hist(ornekler[8], bins=20, color=PALET["mavi"], alpha=0.85)
    axb.set_xlabel("Gecikme (ms)")
    axb.set_ylabel("Sayı (adet)")
    axb.set_title("(b) Dağılım")
    axc.scatter(param, dogruluk, s=14, color=PALET["mavi"])
    axc.set_xlabel("Parametre (milyon)")
    axc.set_ylabel("Doğruluk (%)")
    axc.set_title("(c) İlişki")
    for e in egriler:
        axd.plot(epoch, e, color=T["gri"], linewidth=0.6)
    axd.fill_between(epoch, e_ort - e_yg, e_ort + e_yg, color=PALET["mavi"], alpha=0.25, linewidth=0, label="%95 GA (n = 5)")
    axd.plot(epoch, e_ort, color=PALET["mavi"], label="ortalama")
    axd.set_xlabel("Epoch (adet)")
    axd.set_ylabel("Doğruluk (%)")
    axd.set_title("(d) Eğilim")
    axd.legend(loc="lower right")
    axe.set_axis_off()
    axe.set_xlim(0, 1)
    axe.set_ylim(0, 1)
    for yazi, y in [("Girdi", 0.85), ("Model", 0.5), ("Çıktı", 0.15)]:
        axe.add_patch(FancyBboxPatch((0.2, y - 0.09), 0.6, 0.18, boxstyle="round,pad=0.01",
                                     facecolor=VURGU_RENK if yazi == "Model" else T["zemin"],
                                     edgecolor=T["metin"]))
        axe.text(0.5, y, yazi, ha="center", va="center", fontsize=10)
    for y0, y1 in [(0.76, 0.59), (0.41, 0.24)]:
        axe.add_patch(FancyArrowPatch((0.5, y0), (0.5, y1), arrowstyle="-|>", mutation_scale=12, color=T["metin"]))
    axe.set_title("(e) Mimari")
    virgul_eksen(axa, "y")                     # (a) kategorik: x biçimleyicisi etiketleri ezerdi
    for ax in (axb, axc, axd):
        virgul_eksen(ax)
    fig_turler = fig
    kaydet(fig, "sekil_turleri")

# ============================================================ 7. şekil denetçisi
print("\n=== 7. Şekil denetçisi ===")
EN_KUCUK_PX = 12.0


def gorunur_yazilar(fig):
    fig.canvas.draw()
    yazilar = list(fig.texts)
    for ax in fig.axes:
        yazilar += [ax.title, ax.xaxis.label, ax.yaxis.label] + list(ax.texts)
        if ax.get_legend():
            yazilar += list(ax.get_legend().get_texts())
        for eksen, (lo, hi) in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
            lo, hi = min(lo, hi), max(lo, hi)
            yazilar += [tk.label1 for tk in eksen.get_major_ticks() if lo <= tk.get_loc() <= hi]
    return [t for t in yazilar if t.get_visible() and t.get_text().strip()]


def sayi_mi(yazi):
    try:
        float(yazi.replace(",", ".").replace("−", "-"))
        return True
    except ValueError:
        return False


def sekil_denetle(fig, ortam="medium"):
    sorunlar = []
    fig.canvas.draw()
    for i, ax in enumerate(fig.axes):
        if not ax.axison:
            continue
        for ad, eksen in (("x", ax.xaxis), ("y", ax.yaxis)):
            etiket = eksen.get_label_text()
            lo, hi = sorted(eksen.get_view_interval())
            isaretler = [tk.label1.get_text() for tk in eksen.get_major_ticks() if lo <= tk.get_loc() <= hi]
            kategorik = not all(sayi_mi(y) for y in isaretler if y)      # işaret etiketi sayı değilse
            if not etiket.strip():
                sorunlar.append(f"eksen {i}: {ad} adı yok")
            elif not kategorik and "(" not in etiket:
                sorunlar.append(f"eksen {i}: {ad} adında birim yok: '{etiket}'")
    yazilar = gorunur_yazilar(fig)
    r = fig.canvas.get_renderer()
    kutu = fig.bbox
    hedef = ORTAMLAR[ortam]["hedef_px"]
    for t in yazilar:
        px = t.get_fontsize() * hedef / (72 * fig.get_figwidth())      # şekil hedef_px genişliğe ölçeklenir
        if px < EN_KUCUK_PX:
            sorunlar.append(f"küçük yazı {px:.1f} px: '{t.get_text()[:20]}'")
        b = t.get_window_extent(r)
        if b.x0 < kutu.x0 - 1 or b.x1 > kutu.x1 + 1 or b.y0 < kutu.y0 - 1 or b.y1 > kutu.y1 + 1:
            sorunlar.append(f"şekil dışına taşan yazı: '{t.get_text()[:20]}'")
    for ax in fig.axes:
        for eksen in (ax.xaxis, ax.yaxis):
            etiketler = [t for t in yazilar if t in [tk.label1 for tk in eksen.get_major_ticks()]]
            for t1, t2 in combinations(etiketler, 2):
                if t1.get_window_extent(r).overlaps(t2.get_window_extent(r)):
                    sorunlar.append(f"çakışan işaret etiketi: '{t1.get_text()}' / '{t2.get_text()}'")
                    break
    return sorunlar


for ad, f in [("ablation_acik", fig_ablation), ("gecikme_verim", fig_gecikme), ("sekil_turleri", fig_turler)]:
    s = sekil_denetle(f)
    print(f"  {ad}: {len(gorunur_yazilar(f))} yazı denetlendi, sorun {len(s)}")
    for x in s:
        print(f"    - {x}")
    denetle(f"{ad}: denetçi sorun bulmadı", len(s) == 0)
    plt.close(f)
with plt.rc_context(yayin_stili("medium")):
    fig, (ax, ax2) = plt.subplots(1, 2)
    ax.plot(range(12), np.arange(12) ** 1.5)
    ax.set_xticks(range(12), [f"koşul_{i}_uzun_ad" for i in range(12)])
    ax.set_xlabel("Koşul")                      # kategorik eksen: birim gerekmez
    ax.set_ylabel("Gecikme")                    # sayısal eksen: birim eksik
    ax.text(5, 30, "dipnot", fontsize=6)
    ax2.plot([1, 2, 3], [3, 1, 2])
    ax2.set_ylabel("Süre (ms)")                 # x adı hiç yok
    fig.text(0.93, 0.5, "taşan uzun açıklama metni")
    kotu = sekil_denetle(fig)
    plt.close(fig)
print(f"  bilerek bozulmuş şekil: {len(kotu)} sorun")
for s in kotu[:6]:
    print(f"    - {s}")
turler = {"adı yok": any("adı yok" in s for s in kotu), "birim yok": any("birim yok" in s for s in kotu),
          "küçük yazı": any("küçük yazı" in s for s in kotu), "taşan": any("taşan" in s for s in kotu),
          "çakışan": any("çakışan" in s for s in kotu)}
denetle(f"bozuk şekilde beş sorun türünün hepsi yakalandı: {turler}", all(turler.values()))

# ============================================================ 8. excalidraw
print("\n=== 8. Excalidraw sahnesi ===")
IZGARA = 20
CIZGI_RENK = "#1e1e1e"
_sayac = iter(range(1, 10_000))


def _taban(tip, x, y, w, h, **ek):
    n = next(_sayac)
    e = dict(id=f"e{n:03d}", type=tip, x=x, y=y, width=w, height=h, angle=0, strokeColor=CIZGI_RENK,
             backgroundColor="transparent", fillStyle="solid", strokeWidth=2, strokeStyle="solid",
             roughness=1, opacity=100, groupIds=[], frameId=None, roundness=None, seed=1000 + n,
             version=1, versionNonce=2000 + n, isDeleted=False, boundElements=[], updated=1,
             link=None, locked=False)
    e.update(ek)
    return e


def kutu(x, y, w, h, yazi, vurgu=False, boyut=20):
    r = _taban("rectangle", x, y, w, h, roundness={"type": 3},
               backgroundColor=VURGU_RENK if vurgu else "transparent")
    satirlar = yazi.split("\n")
    th = boyut * 1.25 * len(satirlar)
    tw = 0.6 * boyut * max(len(s) for s in satirlar)       # kaba genişlik tahmini
    t = _taban("text", x + (w - tw) / 2, y + (h - th) / 2, tw, th, text=yazi, originalText=yazi,
               fontSize=boyut, fontFamily=1, textAlign="center", verticalAlign="middle",
               containerId=r["id"], autoResize=True, lineHeight=1.25)
    r["boundElements"].append({"type": "text", "id": t["id"]})
    return r, t


def ok(r1, r2, aralik=8):
    x0, y0 = r1["x"] + r1["width"] + aralik, r1["y"] + r1["height"] / 2
    x1 = r2["x"] - aralik
    a = _taban("arrow", x0, y0, x1 - x0, 0, roundness={"type": 2}, points=[[0, 0], [x1 - x0, 0]],
               lastCommittedPoint=None, startArrowhead=None, endArrowhead="arrow", elbowed=False,
               startBinding={"elementId": r1["id"], "focus": 0, "gap": aralik},
               endBinding={"elementId": r2["id"], "focus": 0, "gap": aralik})
    r1["boundElements"].append({"type": "arrow", "id": a["id"]})
    r2["boundElements"].append({"type": "arrow", "id": a["id"]})
    return a


adimlar = ["Kamera\n(RTSP)", "Kod çözme", "Dedektör", "İzleyici", "Olay kaydı"]
kutular, ogeler = [], []
for i, ad in enumerate(adimlar):
    r, t = kutu(40 + i * 220, 120, 160, 80, ad, vurgu=(ad == "Dedektör"))
    kutular.append(r)
    ogeler += [r, t]
for r1, r2 in zip(kutular, kutular[1:]):
    ogeler.append(ok(r1, r2))
baslik = _taban("text", 40, 40, 560, 25, text="Video analitiği hattı: darboğaz dedektörde",
                originalText="Video analitiği hattı: darboğaz dedektörde", fontSize=20, fontFamily=1,
                textAlign="left", verticalAlign="top", containerId=None, autoResize=True, lineHeight=1.25)
ogeler.append(baslik)
sahne = {"type": "excalidraw", "version": 2, "source": "ders-0013",
         "elements": ogeler, "appState": {"viewBackgroundColor": "#ffffff", "gridSize": IZGARA}, "files": {}}
yol = CIKTI / "0013_mimari.excalidraw"
yol.write_text(json.dumps(sahne, ensure_ascii=False, indent=1), encoding="utf-8")
geri = json.loads(yol.read_text(encoding="utf-8"))
E = {e["id"]: e for e in geri["elements"]}
print(f"  {yol.name}: {len(geri['elements'])} öğe ({sum(e['type'] == 'rectangle' for e in E.values())} kutu, "
      f"{sum(e['type'] == 'arrow' for e in E.values())} ok, {sum(e['type'] == 'text' for e in E.values())} yazı), "
      f"{yol.stat().st_size / 1024:.1f} KB")
denetle("kimlikler tekil", len(E) == len(geri["elements"]))
bag_ok = True
for e in E.values():
    for b in e["boundElements"]:
        hedef = E.get(b["id"])
        if hedef is None:
            bag_ok = False
        elif b["type"] == "text":
            bag_ok &= hedef.get("containerId") == e["id"]
        else:
            bag_ok &= e["id"] in (hedef["startBinding"]["elementId"], hedef["endBinding"]["elementId"])
denetle("bağlar iki yönlü tutarlı (kutu <-> yazı, kutu <-> ok)", bag_ok)
uc_ok = True
for a in (e for e in E.values() if e["type"] == "arrow"):
    s, t = E[a["startBinding"]["elementId"]], E[a["endBinding"]["elementId"]]
    bas = (a["x"], a["y"])
    son = (a["x"] + a["points"][-1][0], a["y"] + a["points"][-1][1])
    uc_ok &= bas == (s["x"] + s["width"] + a["startBinding"]["gap"], s["y"] + s["height"] / 2)
    uc_ok &= son == (t["x"] - a["endBinding"]["gap"], t["y"] + t["height"] / 2)
denetle("ok uçları kutu kenarına gap kadar uzakta ve kutu ortasında", uc_ok)
R = [e for e in E.values() if e["type"] == "rectangle"]
denetle(f"kutu konum ve boyutları ızgaranın ({IZGARA}) katı", all(v % IZGARA == 0 for e in R for v in (e["x"], e["y"], e["width"], e["height"])))
denetle("kutular aynı boyda, aynı satırda, eşit aralıklı",
        len({(e["width"], e["height"], e["y"]) for e in R}) == 1 and len(set(np.diff(sorted(e["x"] for e in R)))) == 1)
dolgular = {e["backgroundColor"] for e in E.values()} - {"transparent"}
denetle(f"tek vurgu rengi: {sorted(dolgular)}", len(dolgular) == 1)
sigar = all(E[e["containerId"]]["width"] - 2 * 10 >= e["width"] for e in E.values() if e["type"] == "text" and e["containerId"])
denetle("kutu yazıları kutuya sığıyor (tahmini genişlik + 2 x 10 px pay)", sigar)

with plt.rc_context(yayin_stili("medium") | {"path.sketch": (1.2, 60, 2)}):
    fig, ax = plt.subplots(figsize=(7, 2.0))
    ax.set_axis_off()
    for e in E.values():
        if e["type"] == "rectangle":
            ax.add_patch(FancyBboxPatch((e["x"], -e["y"] - e["height"]), e["width"], e["height"],
                                        boxstyle="round,pad=0,rounding_size=12", linewidth=1.6,
                                        facecolor=e["backgroundColor"] if e["backgroundColor"] != "transparent" else "white",
                                        edgecolor=e["strokeColor"]))
        elif e["type"] == "arrow":
            ax.add_patch(FancyArrowPatch((e["x"], -e["y"]), (e["x"] + e["points"][-1][0], -e["y"]),
                                         arrowstyle="-|>", mutation_scale=14, linewidth=1.6, color=CIZGI_RENK))
        elif e["type"] == "text" and e["containerId"]:
            c = E[e["containerId"]]
            ax.text(c["x"] + c["width"] / 2, -c["y"] - c["height"] / 2, e["text"], ha="center", va="center", fontsize=10)
        else:
            ax.text(e["x"], -e["y"] - 10, e["text"], ha="left", va="center", fontsize=11, fontweight="bold")
    ax.set_xlim(20, 1100)
    ax.set_ylim(-215, -25)
    ax.set_aspect("equal")
    kaydet(fig, "mimari_onizleme")
    plt.close(fig)

print(f"\nSONUÇ: {sum(sonuclar)} / {len(sonuclar)} denetim geçti")
```

Çıktı (bu makinedeki son çalıştırma, birebir):

```
=== 1. Yayın stili yardımcısı ===
  medium : 7.0 in x 200 dpi = 1400 px; yazı 11 pt, küçük 10 pt -> 13.89 px
  makale : 3.3 in x 300 dpi = 990 px; yazı 8 pt, küçük 7 pt -> kâğıtta gerçek boy
  slayt  : 10.0 in x 150 dpi = 1500 px; yazı 18 pt, küçük 16 pt -> 32.00 px
  [GEÇTİ] rc_context içinde font.size = 11
  [GEÇTİ] rc_context dışında font.size eski değerine döndü

=== 2. Yazı boyutu, çizgi kalınlığı ve DPI ===
  dpi=100: 10 pt -> pt*dpi/72 = 13.89 px (em); 'Hg' kutusu 13.89 px; 1,5 pt çizgi 2.083 px; 700 px'e ölçeklenince kutu 13.89 px
  dpi=200: 10 pt -> pt*dpi/72 = 27.78 px (em); 'Hg' kutusu 27.78 px; 1,5 pt çizgi 4.167 px; 700 px'e ölçeklenince kutu 13.89 px
  [GEÇTİ] çizgi: points_to_pixels(1.5) = 1.5*dpi/72 (iki DPI)
  [GEÇTİ] yazı kutusu DPI ile doğrusal büyür: oran 2.0000 ~ 2 (±%2)
  [GEÇTİ] aynı sütuna ölçeklenince görünen boy DPI'dan bağımsız: fark 0.000 px < 0,5
  makaleye küçültme: 7 in şekil 3,3 in sütuna sığdırılırsa 10 pt -> 4.71 pt
  PNG boyu (yükseklik, genişlik): sabit (868, 1400); bbox_inches='tight' ile (891, 1423)
  [GEÇTİ] PNG = 7 in x 200 dpi = 1400 px genişlik, 868 px yükseklik
  [GEÇTİ] bbox_inches='tight' piksel boyunu değiştirir

=== 3. Renk: renk körlüğü benzetimi, ΔE, gri ton, kontrast ===
  #0072B2: sRGB [0.     0.4471 0.698 ] -> doğrusal [0.      0.16827 0.4452 ]; Y = 0.15249; beyaza kontrast 5.185
  Okabe-Ito en küçük çift ΔE76: normal  53.6 | protan  22.7 | deutan  17.9 | tritan  17.0
  tab10     en küçük çift ΔE76: normal  40.3 | protan   4.6 | deutan   7.3 | tritan  17.9
  [GEÇTİ] Okabe-Ito (4 renk): her kipte en küçük ΔE >= 10
  [GEÇTİ] tab10 (4 renk): protan kipinde en küçük ΔE < 10 (turuncu-yeşil karışır)
  Okabe-Ito dört rengin parlaklığı (Y): [0.152, 0.222, 0.257, 0.293]
  Kontrast (renk : açık zemin / koyu zemin), eşik 3:
    mavi      #0072B2:  5.19 /  3.47
    kizil     #D55E00:  3.87 /  4.65
    yesil     #009E73:  3.42 /  5.25
    mor       #CC79A7:  3.06 /  5.87
    turuncu   #E69F00:  2.25 /  7.98
    acik_mavi #56B4E9:  2.31 /  7.79
  iki temada da >= 3: ['mavi', 'kizil', 'yesil', 'mor']
  [GEÇTİ] seri renklerinin dördü (mavi, kızıl, yeşil, mor) iki temada da kontrast >= 3
  [GEÇTİ] turuncu açık zeminde kontrast < 3 (çizgi rengi olarak seçilmez)

=== 4. Ablation: güven aralıklı çubuk grafik ===
  tam: ortalama 91.200, s 0.3536, t* 2.7764, yarı genişlik 0.4390
  - veri artırma  d = [-1.8 -1.8 -1.7 -1.8 -1.9] -> ort -1.800, s_d 0.0707, %95 GA [-1.888, -1.712]
  - mixup         d = [-0.3 -0.6 -0.3 -0.4 -0.4] -> ort -0.400, s_d 0.1225, %95 GA [-0.552, -0.248]
  - EMA           d = [ 0.1 -0.3  0.  -0.2  0.1] -> ort -0.060, s_d 0.1817, %95 GA [-0.286, +0.166]  (sıfırı içerir)
  temel           d = [-3.3 -3.3 -3.  -3.2 -3.2] -> ort -3.200, s_d 0.1225, %95 GA [-3.352, -3.048]
  [GEÇTİ] hata çubuğu uçları t aralığıyla aynı (şekilden geri okundu)
  0013_ablation_acik.png: 1400 x 868 px, 44.2 KB
  [GEÇTİ] acik: PNG genişliği 1400 px
  0013_ablation_koyu.png: 1400 x 868 px, 40.7 KB
  [GEÇTİ] koyu: PNG genişliği 1400 px
  SVG fonttype='none': 15.6 KB, <text> sayısı 14; fonttype='path': 36.1 KB, <text> sayısı 0
  [GEÇTİ] SVG'de yazı düzenlenebilir metin olarak duruyor (fonttype='none')
  [GEÇTİ] fonttype='path' ile SVG'de <text> yok (yazı yola çevrildi)

=== 5. Gecikme-verim eğrisi (yapay ölçüm) ===
  B= 1: medyan   2.51 ms, p5   2.14, p95   2.87 ms, verim   397.6 örnek/s
  B= 2: medyan   3.00 ms, p5   2.63, p95   3.45 ms, verim   666.0 örnek/s
  B= 4: medyan   4.01 ms, p5   3.50, p95   4.49 ms, verim   997.7 örnek/s
  B= 8: medyan   5.97 ms, p5   5.23, p95   6.79 ms, verim  1340.1 örnek/s
  B=16: medyan  10.04 ms, p5   8.83, p95  11.38 ms, verim  1593.2 örnek/s
  B=32: medyan  17.97 ms, p5  15.63, p95  20.27 ms, verim  1781.1 örnek/s
  B=64: medyan  34.00 ms, p5  29.89, p95  38.80 ms, verim  1882.2 örnek/s
  en küçük kareler: a = 2.004 ms (gerçek 2.0), b = 0.4998 ms (gerçek 0.5)
  doyma verimi 1/b = 2000 örnek/s; yarı doyma B = a/b = 4
  SLO p95 <= 15 ms: analitik B <= 22.30; ızgarada seçilen B = 16, verim 1593.2 örnek/s
  [GEÇTİ] a ve b tahmini gerçeğe yakın (|Δa| < 0,1 ms, |Δb| < 0,01 ms)
  [GEÇTİ] ölçülen seçim, analitik sınırın altındaki en büyük ızgara değeri
  [GEÇTİ] verim B ile artar ve 1/b'nin altında kalır

=== 6. Şekil türleri: GridSpec ile beş panel ===
  öğrenme eğrisi: epoch 30'da ortalama 89.82, %95 GA yarı genişlik 0.62; bant ortalama yarı genişliği 0.90
  ilişki paneli: ln(parametre) ile doğruluk korelasyonu r = 0.944

=== 7. Şekil denetçisi ===
  ablation_acik: 14 yazı denetlendi, sorun 0
  [GEÇTİ] ablation_acik: denetçi sorun bulmadı
  gecikme_verim: 41 yazı denetlendi, sorun 0
  [GEÇTİ] gecikme_verim: denetçi sorun bulmadı
  sekil_turleri: 56 yazı denetlendi, sorun 0
  [GEÇTİ] sekil_turleri: denetçi sorun bulmadı
  bilerek bozulmuş şekil: 5 sorun
    - eksen 0: y adında birim yok: 'Gecikme'
    - eksen 1: x adı yok
    - şekil dışına taşan yazı: 'taşan uzun açıklama '
    - küçük yazı 8.3 px: 'dipnot'
    - çakışan işaret etiketi: 'koşul_0_uzun_ad' / 'koşul_1_uzun_ad'
  [GEÇTİ] bozuk şekilde beş sorun türünün hepsi yakalandı: {'adı yok': True, 'birim yok': True, 'küçük yazı': True, 'taşan': True, 'çakışan': True}

=== 8. Excalidraw sahnesi ===
  0013_mimari.excalidraw: 15 öğe (5 kutu, 4 ok, 6 yazı), 12.0 KB
  [GEÇTİ] kimlikler tekil
  [GEÇTİ] bağlar iki yönlü tutarlı (kutu <-> yazı, kutu <-> ok)
  [GEÇTİ] ok uçları kutu kenarına gap kadar uzakta ve kutu ortasında
  [GEÇTİ] kutu konum ve boyutları ızgaranın (20) katı
  [GEÇTİ] kutular aynı boyda, aynı satırda, eşit aralıklı
  [GEÇTİ] tek vurgu rengi: ['#ffc9c9']
  [GEÇTİ] kutu yazıları kutuya sığıyor (tahmini genişlik + 2 x 10 px pay)

SONUÇ: 30 / 30 denetim geçti
```

#### Satır satır açıklama

**Başlangıç.**

- `matplotlib.use("Agg")`: pencere açmayan, yalnız dosyaya çizen arka uç. `pyplot`'tan önce çağrılır.
- `CIKTI`: betiğin yanındaki `cikti` klasörü; `mkdir(exist_ok=True)` yoksa açar.
- `sys.stdout.reconfigure(encoding="utf-8")`: Windows konsolunun varsayılan kod sayfası Δ gibi karakterleri basamaz; çıktı UTF-8'e çevrilir.
- `denetle(ad, kosul)`: bir doğrulamayı basar ve sonucu `sonuclar` listesine ekler. Son satır geçenleri sayar.

**1. Yayın stili yardımcısı.**

- `ORTAMLAR`: her ortam için inç genişliği, en-boy oranı, DPI, yazı ve küçük yazı boyu (pt), çizgi kalınlığı (pt) ve gösterim genişliği `hedef_px`. Makalede `hedef_px=None`: kâğıtta gerçek boy basılır.
- `TEMALAR`: zemin, yazı, soluk (eksen), ızgara ve nötr gri. Zemin, yazı ve ızgara `ders.css`'ten alınır (açıkta `--kagit`, koyuda `--zemin`); gri koda özgüdür.
- `PALET`: Okabe-Ito'nun sekiz rengi, Türkçe adlarla. `SERI`: renk döngüsünün sırası; dördü de iki temada 3:1 kontrastı geçer (3. bölüm denetler).
- `RENK_ESLEME` ve `renk(ad, tema)`: yöntem adını renge bağlar. `"gri"` temaya göre değişen nötr renge çevrilir. `VURGU_RENK` (#ffc9c9): şemalardaki tek vurgu rengi. Veri renklerinden ayrıdır; böylece kızıl yalnız "− veri artırma" anlamını taşır.
- `yayin_stili(ortam, tema)`: rcParams sözlüğü döndürür. `figure.figsize` = (genişlik, genişlik × oran). `figure.dpi` 100'dür (ekran ve ölçüm için), `savefig.dpi` ortamın DPI'sıdır. `constrained_layout` taşmayı önler. Yazı boyları: eksen adı ve başlık `yazi_pt`, işaret etiketleri ve açıklama `kucuk_pt`. `axes.prop_cycle`: `cycler(color=[...])` ile seri renkleri. Üst ve sağ çerçeve kapalı (`axes.spines.top/right`): veri dışı mürekkep azalır. `axes.axisbelow`: ızgara verinin arkasında. Renk anahtarları temadan gelir. `xtick.labelcolor` etiketleri yazı renginde, işaret çizgilerini soluk renkte tutar. `svg.fonttype="none"`: SVG'de yazı metin kalır.
- `virgul_eksen(ax, eksenler)`: `FuncFormatter` her işaret değerini `f"{v:g}"` ile yazar, noktayı virgüle, kısa çizgiyi eksi işaretine (−) çevirir. Yalnız sayısal eksene uygulanır.
- `kaydet(fig, ad, ortam, svg)`: PNG'yi ortamın DPI'sıyla, `bbox_inches` olmadan kaydeder; istenirse SVG de yazar. Ad her zaman `0013_` ile başlar.
- `gorunen_px(pt, ortam)`: Bölüm 3'ün formülü, *p* *W*/(72 *w*).
- Bölüm sonu: üç profil basılır. `plt.rc_context(stil)` içinde `font.size` 11'dir; blok bitince matplotlib varsayılanı 10'a döner. İki denetim bunu doğrular.

**2. Yazı, çizgi, DPI.**

- `yazi_olc(dpi)`: 7 × 4,34 inçlik boş tuvale 10 pt "Hg" yazar. `fig.canvas.draw()` yerleşimi hesaplatır; ondan sonra `get_window_extent()` yazının piksel kutusunu verir. "H" büyük harf yüksekliğini, "g" alt uzantıyı temsil eder. `points_to_pixels(1.5)` 1,5 pt'nin bu DPI'daki pikselidir.
- Denetimler: çizgi pikseli 1,5 *ρ*/72'ye eşit; yazı kutusu DPI ile doğrusal büyür (oran 2); 700 piksele ölçeklenince iki DPI'daki kutu aynı (fark 0,000 px). Bu, Bölüm 3'teki ispatın ölçümle denetimidir.
- Son kısım aynı şekli belleğe (`io.BytesIO`) iki kez kaydeder ve `plt.imread(...).shape` ile piksel boyunu okur. Sabit kayıt (868, 1400); `bbox_inches="tight"` ile (891, 1423).

**3. Renk.**

- `CVD`: Machado ve ark. (2009) tam şiddet benzetim matrisleri. `RGB2XYZ`: sRGB → XYZ (D65). `BEYAZ`: matrisin satır toplamları, yani RGB = (1, 1, 1)'in XYZ'si.
- `hex_rgb`: "#0072B2"'nin 1-2, 3-4, 5-6. karakterlerini 16 tabanında okur, 255'e böler.
- `dogrusal` ve `gama`: Bölüm 4(e), adım 2 ve tersi. `np.where` parçalı tanımı vektörel uygular.
- `lab`: adım 4-5. `np.cbrt` küp köktür. `delta_e`: iki Lab vektörünün Öklid uzaklığı.
- `benzet(lin, kip)`: `CVD[kip] @ lin` ve [0, 1]'e kırpma. `"normal"` kipi rengi değiştirmez.
- `parlaklik`: *Y* = doğrusal RGB'nin (0,2126; 0,7152; 0,0722) ile iç çarpımı. `kontrast`: WCAG oranı.
- `OKABE4`: şekillerde kullanılan seri dörtlüsü (`SERI`); `TAB4`: `tab10`'un ilk dört rengi. Döngü: her palet ve her kip için `combinations(renkler, 2)` bütün renk çiftlerini üretir; en küçük ΔE saklanır. İki denetim: Okabe-Ito ≥ 10; `tab10` protanopide < 10.
- Kontrast döngüsü altı rengi iki zeminde ölçer. İki denetim: seri renklerinin dördü iki temada geçer; turuncu açık zeminde geçmez.
- Palet şekli: her (kip, renk) için bir `plt.Rectangle`. Gösterim için benzetilen doğrusal renk `gama` ile sRGB'ye geri çevrilir. Gri ton satırı *Y*'yi üç kanala koyar. Eksen çerçevesi ve ızgara kapatılır.

**4. Ablation.**

- `ABLATION`: beş koşul, beş eşli tohum; yapay örnek. `t_araligi`: ortalama, *s* (`ddof=1`), *t*\* (`stats.t.ppf(0.975, 4)`) ve yarı genişlik. Ders 0008'deki fonksiyonun kısaltılmış hâlidir.
- `farklar`: her koşulun tam modelden eşli farkı. `np.round(..., 10)` kayan nokta artığını siler (89,4 − 91,2 aksi hâlde −1,7999… olur).
- `ablation_ciz(tema)`: `ax.bar` farkları sıfırdan başlayan çubuklarla çizer; rengi yalnız `VURGU` koşulunda `renk(k, tema)`, ötekilerde gri. `ax.errorbar(..., fmt="none")` yalnız hata çubuğunu çizer; `yerr=[alt fark, üst fark]` asimetrik biçimdir (burada simetrik). `ax.scatter` tohum noktalarını sabit kaydırmayla koyar. `axhline(0)` sıfır çizgisi. `set_xticks(x, [...])` kategorik etiketler; sözlük anahtarındaki kısa çizgi etikette gerçek eksi işaretine (−) çevrilir, anahtarlar değişmez. y ekseni virgüllü.
- Geri okuma: `errorbar` bir kap döndürür; `kap.lines[2][0]` dikey çubukları taşıyan `LineCollection`'dır. `get_segments()` her çubuğun iki ucunu verir; uçlar t aralığıyla karşılaştırılır. Bu, "şekil hesapla aynı mı" sorusunun otomatik cevabıdır.
- Her tema için PNG genişliği denetlenir. Açık temada SVG de yazılır. Aynı şekil `svg.fonttype="path"` ile belleğe kaydedilir; iki dosyadaki `<text` sayısı karşılaştırılır.

**5. Gecikme-verim.**

- `ornekler`: her batch boyutu için 300 yapay ölçüm, `t(B) e^σZ`. `np.median`, `np.percentile(..., 5)` ve `(..., 95)` özetler. Verim *B*/medyan·1000 örnek/s.
- `np.linalg.lstsq(X, medyan)`: *X* = [1, *B*] tasarım matrisiyle en küçük kareler; *a* ve *b*'yi geri bulur (2,004 ve 0,4998).
- `B_analitik`: Bölüm 12, adım 3. `B_secilen`: ölçülen p95'i SLO altında kalan en büyük *B*. Denetim ikisinin aynı ızgara noktasını verdiğini gösterir.
- Şekil: `plt.subplots(1, 2)`. Solda `fill_between` p5-p95 bandı, `plot(..., "o-")` medyan, `axhline` SLO. `set_xscale("log", base=2)` ve `set_xticks(BATCH, [...])` işaretleri gerçek değerlerle yazar; `minorticks_off` ara işaretleri kaldırır. Sağda ödünleşim eğrisi gri, seçilen nokta kızıl (tek vurgu); `annotate` her noktaya "B=…" yazar (`xytext` noktaya göre ofset, `textcoords="offset points"`).

**6. Şekil türleri.**

- Öğrenme eğrileri: 5 tohum, `90 − 30 e^(−epoch/6)` + gürültü. Her epoch'ta t aralığı: `egriler.std(axis=0, ddof=1)` tohum ekseninde hesaplar.
- `GridSpec(2, 3, height_ratios=[1, 1.1])`: üst satırda üç panel; `gs[1, :2]` alt satırın iki hücresini eğilim paneline birleştirir; `gs[1, 2]` mimari panel. (a) panelinin x adı "Koşul"dur; vurgu rengi `renk(k)`'dan gelir. Kategorik etiketler `rotation=90` ile dikey yazılır: 45 derecede "− artırma" ile "− mixup" kutuları çakıştı, denetçi yakaladı.
- Mimari panel: `set_axis_off()`; `FancyBboxPatch` yuvarlak köşeli kutu, `FancyArrowPatch` ok. "Model" kutusu `VURGU_RENK` ile dolar; veri renkleri kullanılmaz. Bu panel yalnız örnektir; gerçek şema excalidraw ile çizilir.
- `virgul_eksen(axa, "y")`: (a) panelinin x ekseni kategoriktir; biçimleyici uygulanmaz (aşağıdaki nota bak).

**7. Şekil denetçisi.**

- `gorunur_yazilar(fig)`: tuval yazıları, her çizim alanının başlığı, eksen adları, serbest yazıları, açıklama yazıları ve görünür aralıktaki işaret etiketleri. Görünmeyen ve boş yazılar atılır.
- `sayi_mi`: bir işaret etiketi sayı mı (virgül ve eksi işareti dahil)? Değilse eksen kategoriktir; birim aranmaz.
- `sekil_denetle`: beş kural. (1) Her sayısal eksenin adı var. (2) Adında parantez içinde birim var. (3) Her yazının görünen boyu *p* *W*/(72 *w*) ≥ 12 px. (4) Yazının kutusu tuvalin içinde (1 px pay). (5) Aynı eksendeki işaret etiketlerinin kutuları kesişmiyor (`Bbox.overlaps`).
- Üç yayın şekli denetlenir: sorun 0. Sonra beş kuralı da bozan bir şekil kurulur; denetçi beş sorun türünü de bulur.

**Not: denetçi bu dersin yazımında iki gerçek hata buldu.** İlk çalıştırmada Şekil 6'nın (a) panelinde x ekseninin adı yoktu. Ad eklenince denetçi "birim yok" dedi: (a) panelinin işaret etiketleri sayıydı. Neden: `virgul_eksen(ax)` bütün panellere x ve y için uygulanmıştı; biçimleyici kategorik etiketleri ("artırma", "mixup", …) 0, 1, 2, 3 sayılarıyla ezmişti. Şekil göze yanlış değildi, ama okur hangi çubuğun hangi koşul olduğunu göremezdi. Düzeltme: kategorik eksene biçimleyici uygulanmaz. Otomatik denetim gözden kaçanı yakalar.

**8. Excalidraw.**

- `_taban(tip, x, y, w, h, **ek)`: her öğede ortak alanlar: kimlik, tür, konum, boyut, açı, çizgi ve dolgu rengi, çizgi biçimi, `roughness` (elle çizim pürüzü), saydamlık, grup, `seed` (pürüzün rastgele tohumu), sürüm, `boundElements`. Sayaç sabit kimlik ve tohum üretir: dosya her çalıştırmada aynıdır.
- `kutu(...)`: dikdörtgen ve ona bağlı yazı. Yazının `containerId`'si kutunun kimliği; kutunun `boundElements`'ında yazının kimliği. Yazı genişliği kaba tahmindir (0,6· yazı boyu · karakter); Excalidraw açılınca gerçek ölçüyle yeniden hesaplar.
- `ok(r1, r2)`: başlangıç ve bitiş noktası Adım 6'daki gibi hesaplanır. `startBinding`/`endBinding` iki kutuya bağlar; iki kutunun `boundElements`'ına okun kimliği eklenir.
- Sahne `json.dumps(..., ensure_ascii=False)` ile yazılır (Türkçe karakterler okunur kalır), sonra dosyadan geri okunur; denetimler okunan dosya üzerindedir.
- Denetimler: tekil kimlik; iki yönlü bağ; ok uçları; ızgara katları; eşit boy, aynı satır, eşit aralık (`np.diff` ile ardışık x farkları tek değer); tek vurgu rengi (`"transparent"` dışında tek dolgu); yazı kutuya sığıyor.
- Önizleme: `"path.sketch": (1.2, 60, 2)` (genlik, uzunluk, rastgelelik) çizgileri titreterek elle çizim görünümü verir. Excalidraw'ın y ekseni aşağı doğru artar; matplotlib'de yukarı. Bu yüzden y değerleri eksiyle çizilir.

#### Şekiller

![Beş şekil türü: karşılaştırma, dağılım, ilişki, eğilim, mimari](gorsel/k2-sek-06.png)

*Şekil 6. Beş soru, beş tür: (a) karşılaştırma için sıfırdan başlayan çubuk (− X: X çıkarıldı; temel: bütün bileşenler kapalı), (b) dağılım için histogram, (c) ilişki için saçılım, (d) eğilim için ortalama çizgisi ve %95 t güven bandı (gri: tek tek tohumlar), (e) mimari için kutu-ok şeması. GridSpec ile alt satırda iki hücre birleştirildi. Yapay örnek veri.*

![Dört ablation koşulunun tam modele göre test doğruluğu farkı; çubuk ortalama, hata çubuğu %95 t aralığı, noktalar tohumlar](gorsel/k2-sek-07.png)

*Şekil 7. Tek bileşen çıkarmaları içinde veri artırma doğruluğu en çok düşürür (−1,80 yüzde puanı); EMA'nın etkisi gürültü içindedir (aralık sıfırı içerir). Temel (bütün bileşenler kapalı) −3,20. Çubuk: tam modele göre ortalama fark; nokta: 5 eşli tohum; hata çubuğu: farkın %95 t güven aralığı. Yapay örnek veri. Sayfa koyu temadaysa koyu sürüm yüklenir.*

![Solda batch boyutuna göre gecikme, sağda p95 gecikmeye göre verim](gorsel/k2-sek-08.png)

*Şekil 8. 15 ms p95 sınırı altında en yüksek verimi B = 16 verir (1593 örnek/s); B = 32 sınırı aşar. Sol: medyan gecikme ve p5-p95 yayılım bandı (güven aralığı değil). Sağ: her nokta bir batch boyutu; kesikli çizgi SLO. Yapay ölçüm, t(B) = 2 + 0,5·B ms.*

![Excalidraw sahnesinin matplotlib önizlemesi: beş kutulu video analitiği hattı, dedektör vurgulu](gorsel/k2-sek-09.png)

*Şekil 9. Hattın darboğazı dedektördür; şema onu tek renkle gösterir. Kutular eşit, aralıklar eşit, oklar kutu kenarına bağlı. Görüntü `0013_mimari.excalidraw` sahnesinin koordinatlarından matplotlib ile çizilmiş önizlemedir.*

**Çıktıyı okuma.** 2. bölüm Bölüm 3'ün ispatını ölçümle doğrular: DPI iki katına çıkınca yazı pikseli iki katına çıkar, ölçeklenmiş boy değişmez. 3. bölümde renk sorunu sayıdır: `tab10`'un 4,6'lık en küçük uzaklığı protanopide turuncu ile yeşilin karışmasıdır. 4. bölümde EMA satırının aralığı sıfırı içerir; şekil yazısı bunu "gürültü içinde" diye söyler. 5. bölümde ölçülen seçim (B = 16) analitik sınırla (22,30) uyumludur. 7. bölümde bozuk şekildeki beş sorun beş farklı kuraldan gelir.

### Sık yapılan hatalar

**Hata 1: büyük çizip küçültmek.** Belirti: makalede eksen yazıları okunmaz. Neden: 7 in genişlikte çizilen şekil 3,3 in sütuna sığdırılınca 10 pt yazı 4,7 pt olur (`p w_(baskı)/w`). Düzeltme: `figsize`'ı sütun genişliğinde ver, yazıyı o boyda seç. DPI'yı artırmak çözüm değildir; yalnız keskinliği değiştirir.

**Hata 2: bbox\_inches="tight" ile boyutu kaybetmek.** Belirti: aynı stille üretilen şekiller sayfada farklı boyda; yazılar şekilden şekile değişiyor. Neden: tight kesim her şekilde farklı genişlik verir (kodda 1400 yerine 1423 px). Sayfa her PNG'yi aynı sütuna sığdırınca ölçek değişir. Düzeltme: sabit `figsize` ve `constrained_layout`; tight kullanma.

**Hata 3: renge tek başına güvenmek.** Belirti: renk körü okur ya da gri baskı iki seriyi ayıramaz. Neden: varsayılan `tab10`'da turuncu-yeşil protanopide ΔE 4,6; Okabe-Ito'da bile kızıl ve yeşil gri tonda yakındır (Y 0,222 ve 0,257). `jet` haritası sahte sınırlar gösterir. Düzeltme: Okabe-Ito ve `viridis`/`cividis`; renge ek olarak çizgi biçimi, işaretçi ya da doğrudan etiket.

**Hata 4: "±" işaretini açıklamamak.** Belirti: okur çubuğu yanlış yorumlar; iki aralık üst üste bindi diye "fark yok" der. Neden: aynı veride s = 0,35, SE = 0,16, %95 t-GA = 0,44. Ayrı aralıkların çakışması eşli farkın sıfırdan farklı olmasını engellemez. Düzeltme: şekil yazısına "hata çubuğu: %95 t-GA, n = 5 eşli tohum" yaz; fark sorusunda farkın aralığını çiz.

**Hata 5: sıfırdan başlamayan çubuk.** Belirti: 91,2 ile 90,8 arasındaki küçük fark çubukta üç kat görünür. Neden: çubuğun boyu değeri kodlar; y ekseni 90,6'dan başlarsa çubuk boyları 0,6 ve 0,2 olur, oran 3. Gerçek oran 91,2/90,8 = 1,004. Düzeltme: çubuk sıfırdan başlar. Fark küçükse ya farkı çiz (ablation şekli) ya da nokta ve aralık grafiği kullan; nokta grafiğinde eksen sıfırdan başlamak zorunda değildir.

**Hata 6: renk eşlemesini şekilden şekile değiştirmek.** Belirti: okur bir şekildeki mavi seriyi ötekindeki maviyle eşler; ama mavi başka yöntemdir. Neden: `axes.prop_cycle` rengi çizim sırasına göre verir. Düzeltme: `RENK_ESLEME` gibi tek bir ad → renk sözlüğü; her önemli seride `color=renk(ad)`.

**Hata 7: kategorik eksene sayı biçimleyicisi uygulamak.** Belirti: çubukların altında koşul adları yerine 0, 1, 2, 3 yazar. Neden: `set_major_formatter` `set_xticks(x, etiketler)`'in koyduğu etiketleri ezer. Bu dersin kodunda oldu; denetçi yakaladı. Düzeltme: biçimleyiciyi yalnız sayısal eksene uygula; şekli otomatik denetle.

**Hata 8: başka makalenin şeklini ekran görüntüsüyle almak.** Belirti: yazıda bulanık, başka yazı tipinde, başka renkte bir şekil; kaynak satırı yok. Neden: kolaylık. Sorun: telif ve lisans; ayrıca okur şekli doğrulayamaz. Düzeltme: lisansa bak; tercihen makalenin tablosundan kendi stilinle yeniden çiz ve "Veri: …, Tablo N" yaz.

**Hata 9: bulguyu söylemeyen şekil yazısı.** Belirti: "Şekil 3. Sonuçlar." Okur neye bakacağını bilmez; bulguyu kendisi çıkarmaya çalışır, ya da hiç çıkarmaz. Düzeltme: ilk cümle bulgu; sonra ne çizildi, belirsizlik, kaynak.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** 7 inç genişliğinde bir şekli 300 DPI ile PNG olarak kaydediyorsun. Sayfa onu 700 piksel genişlikte gösteriyor. 10 pt bir yazı ekranda kaç piksel görünür?

a) 41,7 px (10·300/72)

b) 13,9 px (10·700/(72·7))

c) 4,7 px (10·3,3/7)

d) 27,8 px (10·200/72)

**Soru 2.** Kodun renk benzetimine göre matplotlib'in varsayılan `tab10` paletinin ilk dört renginden hangi çift protanopide en çok karışır?

a) mavi ve turuncu

b) turuncu ve yeşil

c) mavi ve kırmızı

d) yeşil ve mavi

**Soru 3.** Bir şekilde 5 tohumun ortalaması "91,2 ± 0,44" diye çizilmiş; şekil yazısı yalnız "± hata" diyor. Ders 0008'in sayılarıyla 0,44 nedir ve şekil yazısında ne yazmalıydı?

a) Standart sapma; "± s" yazmalıydı

b) Standart hata; "± SE" yazmalıydı

c) %95 t güven aralığının yarı genişliği; "hata çubuğu: %95 t-GA, n = 5" yazmalıydı

d) p95 yayılımı; "p5-p95 bandı" yazmalıydı

**Soru 4.** Aynı ablation şekli için hangi şekil yazısı bu dersin kuralına uyar?

a) "Şekil 7. Ablation sonuçları."

b) "Şekil 7. Dört koşulun tam modele göre farkı gösterilmiştir."

c) "Şekil 7. Yöntemimiz bütün bileşenleriyle en iyisidir ve çok daha iyidir."

d) "Şekil 7. Tek bileşen çıkarmaları içinde veri artırma doğruluğu en çok düşürür; EMA'nın etkisi gürültü içindedir. Çubuk: ortalama fark; nokta: 5 eşli tohum; hata çubuğu: farkın %95 t-GA'sı."

**Soru 5.** Bir makale için SVG'yi `svg.fonttype="none"` ile kaydettin. Bu seçenek ne sağlar, riski nedir?

a) Yazı `<text>` öğesi kalır; dosya küçük, yazı aranabilir ve düzenlenebilir. Risk: açan makinede yazı tipi yoksa başka yazı tipiyle gösterilir.

b) Yazı yola çevrilir; dosya her yerde aynı görünür. Risk: yok.

c) SVG içine PNG gömülür; dosya küçülür. Risk: bulanıklık.

d) Yazılar silinir; yalnız çizgiler kalır. Risk: eksen adları kaybolur.

### Kendin yap

1. **Kâğıtta: makale şekli.** İki sütunlu şablonda sütun 3,3 in. Elinde 6 in genişliğinde çizilmiş, işaret etiketleri 10 pt olan bir şekil var. (a) Sütuna sığdırılınca etiketler kaç pt olur? (b) Etiketin basıldığında 8 pt kalması için şekli en çok kaç inç genişlikte çizmelisin? (c) 3,3 in şekil için 600 piksellik bir raster katman gerekiyorsa en az kaç DPI gerekir? **Cevap:**  (a) 10·3,3/6 = 5,5 pt. (b) `p w_(baskı)/w ≥ 8` ⇒ *w* ≤ 10·3,3/8 = 4,125 in. Daha iyisi: *w* = 3,3 in çiz, etiketi 8 pt seç; ölçek 1 olur. (c) *ρ* ≥ 600/3,3 = 181,8; yuvarla: 200 DPI. Çizgi grafiği için PDF/SVG vektör çıktısı DPI sorusunu ortadan kaldırır.
2. **Kodu genişlet: makale profilinde denetçi.** `sekil_denetle` şu an yalnız ekran ortamını bilir (`hedef_px`). Makale profili için kâğıtta görünen boyu (`p·w_(baskı)/w`, `w_(baskı) = 3,3`) hesaplayan ve 7 pt altını işaretleyen bir dal ekle. Ablation şeklini `yayin_stili("makale")` ile yeniden üret ve denetle. Sonra aynı şekli Medium profiliyle üretip makale denetçisinden geçir: kaç yazı işaretlenir? **Cevap:**  Dal: `if ORTAMLAR[ortam]["hedef_px"] is None:` → `pt_gorunen = t.get_fontsize() * ORTAMLAR[ortam]["genislik_in"] / fig.get_figwidth()`; `pt_gorunen < 7` ise sorun. Makale profiliyle üretilen şekilde `w = w_(baskı)`; 7 ve 8 pt yazılar olduğu gibi kalır, sorun 0. Medium profiliyle üretilen şekil (7 in, 10-11 pt) 3,3 in'e küçülür: 10 pt → 4,71 pt, 11 pt → 5,19 pt. Görünen bütün yazılar işaretlenir; bu dersin denemesinde 14 yazı (2 eksen adı 5,19 pt; 12 işaret etiketi 4,71 pt: 4 kategori, 8 y değeri). Makale profiliyle üretilen şekilde çubuk etiketleri bu denemede çakışmadı; daha uzun etiketlerde denetçinin çakışma kuralı uyarır, çözüm etiketi döndürmek ya da kısaltmaktır.
3. **Excalidraw ve Medium yazısı.** `0013_mimari.excalidraw` dosyasını Excalidraw'da aç (açılmazsa beş kutuyu aynı kurallarla elle çiz). "Olay kaydı"ndan sonra kesikli okla bağlanan bir "Uyarı" kutusu ekle. Vurguyu dedektörden kod çözmeye taşı ve şekil yazısını yeni bulguya göre yeniden yaz. PNG'yi "sahneyi göm" seçeneğiyle dışa aktar. Ardından şu Medium yazısını planla: "Bir şekil, bir bulgu: matplotlib yayın stili ve excalidraw şemaları"; yazıya Şekil 3, Şekil 7 ve kendi şemanı koy. **Cevap için denetim listesi:**  Şema: kutular aynı boyda ve ızgara katlarında; yeni kutu ana akışın altında, kesikli ok farklı anlamı (yan akış) gösterir ve şekil yazısında açıklanır; tek dolgu rengi. Şekil yazısı: "Hattın darboğazı kod çözmedir; …" gibi tek cümlelik bulgu, iddia ölçümle destekleniyorsa ölçümün kaynağı. Medium: görseller 1400 px PNG, açık tema; her şeklin altında tek cümlelik bulgu; yapay veri kullandıysan "örnek veri" yaz; kod deposuna bağlantı.

## Konu 3: Manim ile algoritma animasyonu

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 0013).** Bir şekil başlığı (caption) ne söylemeli? Açık ve koyu tema için neden iki sürüm üretilir?

**Soru 2.** Soru 2 (Aşama 1, Ders 0010; Aşama 3, Ders 0009): *L*(*θ*) = (1/2)*θ*ᵀ*Aθ* için sabit öğrenme oranıyla gradyan inişi hangi koşulda yakınsar?

**Soru 3.** Soru 3 (Aşama 8, Ders 0006): Asimetrik nicemlemede ölçek *s* ve sıfır noktası *z* nasıl hesaplanır? Gerçel sıfır neden tam temsil edilir?

### Neden gerekli

Bir algoritma bir süreçtir. Durağan şekil yalnız bir anı gösterir. Okur aradaki adımları kafasında kurmak zorunda kalır.

- **Süreç görünür olur.** Gradyan inişinin zikzakı tek bir şekilde de görünür. Ama öğrenme oranı arttıkça zikzakın nasıl doğup ıraksamaya döndüğü yalnız hareketle görünür.
- **Ara adım gösterilir.** Ders 0012'deki Distill ilkesi: ara adımları göster. Animasyon bu ilkenin en doğrudan aracıdır.
- **Kod ile görüntü aynı kaynaktan gelir.** Manim'de sahne Python kodudur. Doğrulama hesabını yapan fonksiyon, sahneyi de çizer. Şekil ile sayı ayrışmaz.
- **Yazı ve video bir arada büyür.** Medium yazısına bir GIF, YouTube'a üç dakikalık bir anlatım çıkar. İkisi aynı koddan üretilir (Ders 0015 ve 0016).

Bu ders iki sahne kurar: 2B kayıp yüzeyinde gradyan inişi ve nicemleme ızgarası. Ardından sahneleri üç dakikalık bir anlatıma ve Medium'a taşır.

### Sezgi

Manim'i bir film setine benzet. Sahne (`Scene`) settir. Nesneler (`Mobject`) oyunculardır. `construct` metodu senaryodur. `self.play(...)` bir çekimdir: kamera kayıttayken oyuncu hareket eder. `self.wait(...)` kamerayı hareketsiz sahnede çalıştırır. Senaryo bittiğinde Manim çekimleri birleştirip video yazar.

Şekil 1 bu akışı gösterir. Üst sıra her sahnede çalışır. Alt sıra yalnız `MathTex` ve sayı etiketleri için çalışır; LaTeX ister. Düz metin (`Text`) LaTeX istemez; Pango kütüphanesiyle çizilir.

![Manim çizim hattı: construct, animasyon, kare çizimi, parça videolar, birleştirme; alt sırada MathTex için LaTeX ve dvisvgm](gorsel/k3-sek-01.png)

*Şekil 1. Manim hattı: her `play` çağrısı kareleri Cairo ile çizer ve bir parça video yazar; sonunda parçalar birleşir. LaTeX yalnız formül ve sayı etiketleri için gerekir.*

İkinci sezgi: **değişen değer**. Öğrenme oranını 0,10'dan 0,52'ye kaydırmak istiyorsun. Her ara değerde yörünge yeniden hesaplanmalı. Manim bunu iki parçayla yapar. `ValueTracker` bir sayıyı tutar ve bu sayı animasyonla değişir. `always_redraw` her karede bir fonksiyonu çağırır ve çizimi o anki sayıyla yeniden kurar. Böylece tek bir sayı hareket eder; yörünge, metin ve imleç onu izler.

### Yöntem: adım adım

Bu bir uygulama becerisi dersidir. Bölüm önce aracın yapısını sırayla kurar (1-11). Sonra iki sahnenin arkasındaki matematiği türetir (12-13). Türetmeler başka aşamaların konusudur; burada yalnız sahnenin ihtiyaç duyduğu kadar ve kaynağıyla verilir.

#### 1. Kurulum: Manim Community, FFmpeg ve LaTeX

Kurulum tek komuttur. Bu derste `asama-2/.venv` ortamına kuruldu:

```
asama-2/.venv/Scripts/python.exe -m pip install manim
```

pip günlüğünün son satırı (bu makinede, birebir):

```
Successfully installed av-19.0.2 beautifulsoup4-4.15.0 click-8.5.1 cloup-4.0.0 decorator-5.3.2 glcontext-3.2.0 isosurfaces-0.1.2 manim-0.22.1 manimpango-0.7.1 mapbox-earcut-2.1.0 markdown-it-py-4.3.0 mdurl-0.1.2 moderngl-5.13.0 moderngl-window-3.1.1 pycairo-1.29.2 pydub-0.25.1 pyglet-2.1.19 pyglm-2.8.4 pygments-2.21.0 rich-15.0.0 screeninfo-0.8.1 skia-pathops-0.9.2 soupsieve-4.1.3 srt-3.5.3 svgelements-1.9.6 watchdog-7.1.1
```

Paketlerin rolleri:

- `pycairo`: kareleri çizen 2B grafik kütüphanesi (varsayılan çizici, renderer).
- `manimpango`: `Text` nesnesini Pango ile yazı tipinden çizer. LaTeX istemez.
- `av` (PyAV): FFmpeg kütüphanelerini Python'a bağlar ve videoyu kodlar. Bu makinede PATH'te `ffmpeg` yoktu; video yine de yazıldı. Bu sürümde ayrı FFmpeg kurulumu gerekmedi. Eski bir sürüm kullanıyorsan belgedeki kurulum sayfasına bak; eski sürümler PATH'te `ffmpeg` ister.
- `moderngl`: isteğe bağlı OpenGL çizici (`--renderer opengl`).

**LaTeX.** `MathTex` ve `Tex` formülü LaTeX ile derler. Hat: `latex` → DVI → `dvisvgm` → SVG → vektör nesne (Şekil 1, alt sıra). Windows'ta MiKTeX ya da TeX Live kurulur. Dikkat: `DecimalNumber` ve eksen sayıları da içeride `MathTex` kullanır (kurulu kaynakta `mob_class=MathTex`). LaTeX yoksa bunlar da çalışmaz.

Denetim komutu `checkhealth`'tir. Bu makinedeki çıktı (birebir):

```
asama-2/.venv/Scripts/python.exe -m manim checkhealth
```

```
Manim Community v0.22.1

Python executable: C:\iyex\githup\ml-yol-haritasi\asama-2\.venv\Scripts\python.exe

Checking whether your installation of Manim Community is healthy...
- Checking whether manim is on your PATH ... FAILED
- Checking whether the executable belongs to manim ... SKIPPED
- Checking whether latex is available ... FAILED
- Checking whether dvisvgm is available ... SKIPPED
```

İki sonuç var. (1) `manim` komutu PATH'te değil; çünkü ortamın `Scripts` klasörü PATH'te değil. Çözüm: `python -m manim`. (2) LaTeX yok. Bu yüzden bu makinede `MathTex` dalı **çalıştırılmadı**. Kod LaTeX'in varlığını denetler; yoksa aynı formülü `Text` ile yazar. LaTeX kurulu bir makinede kod değişmeden `MathTex`'e geçer.

**3Blue1Brown sürümü (ManimGL) ile fark.** Manim'i Grant Sanderson 3Blue1Brown videoları için yazdı. 2020'de topluluk bir çatal (fork) açtı: Manim Community (ManimCE). İki proje ayrı yaşar:

![Tablo](gorsel/k3-tab-01.png)

Kod iki sürüm arasında doğrudan taşınmaz. Örnek: çizerek gösterme animasyonu ManimCE'de `Create`, ManimGL'de `ShowCreation` adını taşır. İnternetteki bir örneği kopyalamadan önce hangi sürüm için yazıldığına bak: ilk satırdaki içe aktarma bunu söyler.

#### 2. Temel kavramlar: `Scene`, `construct`, `Mobject`, `play`, `wait`

- **`Scene`**: bir videonun sınıfı. Bir dosyada birden çok sahne olabilir; komut satırında adıyla seçilir.
- **`construct(self)`**: senaryonun yazıldığı metot. Manim onu çizim sırasında çağırır. Senaryonun tamamı burada yazılır. (`setup` ve `tear_down` metotları ayrıca vardır; `construct`'tan önce ve sonra çalışır.)
- **`Mobject`** (matematiksel nesne, mathematical object): ekrandaki her şeyin taban sınıfı. Vektör çizimle tanımlananlar `VMobject`'tir. `VGroup` birden çok nesneyi tek nesne gibi taşır.
- **`self.play(anim1, anim2, run_time=t)`**: animasyonları aynı anda *t* saniye oynatır. Varsayılan *t* = 1.
- **`self.wait(t)`**: *t* saniye hareketsiz kare yazar. Anlatımın nefes aldığı yer burasıdır.
- **`self.add(nesne)`**: nesneyi animasyonsuz, anında ekler.

Koordinat sistemi: varsayılan çerçeve yaklaşık 14,2 birim geniş ve 8 birim yüksektir; merkez (0, 0)'dır. `UP`, `DOWN`, `LEFT`, `RIGHT` birim vektörlerdir. `RIGHT * 3.6 + UP * 2` bir noktadır.

#### 3. Geometrik nesne, metin ve `MathTex`

- Geometri: `Dot`, `Line`, `Circle`, `Ellipse(width, height)`, `Rectangle`, `Arrow`. Hepsi `color` ve `stroke_width` alır.
- Metin: `Text("...", font_size=...)`. Türkçe harfler ve Yunan harfleri (η, ρ, θ) sorunsuz çizilir.
- Formül: `MathTex(r"\theta_t = \theta_{t-1} - \eta\, g_t")`. Ham dize (`r"..."`) şarttır; yoksa Python `\t`'yi sekme karakterine çevirir.
- Yerleşim: `.to_edge(UP)`, `.move_to(nokta)`, `.next_to(nesne, DOWN, buff=0.5)`. Sabit piksel yerine göreli yerleşim kullan; çözünürlük değişince düzen bozulmaz.

#### 4. Dönüşümler: `Create`, `Transform`, `FadeIn`, `ReplacementTransform`

![Tablo](gorsel/k3-tab-02.png)

Fark yalnız sonradan görünür. `Transform`'dan sonra `b`'yi oynatırsan Manim `b`'yi sahneye ekler; ekranda `a`'nın yanında ikinci bir nesne belirir. Çünkü ekrandaki nesne `a`'dır; `b` sahnede değildir. Kural: dönüşen nesneyle sonra çalışacaksan `ReplacementTransform` kullan. Kodda eşik yazısı en iyi değer yazısına `ReplacementTransform` ile döner (satır 174). Veri noktalarının ızgaraya oturması ise `Transform` ile olur (satır 233); çünkü kopya hemen ardından `FadeOut` ile silinir.

`.animate` sözdizimi kısa yoldur: `self.play(baslik.animate.scale(0.6).to_edge(UP))`, nesnenin bir metodunun etkisini animasyonla gösterir.

#### 5. `ValueTracker` ve `always_redraw`

Değişen bir parametreyi göstermek üç adımdır:

1. `eta = ValueTracker(0.10)`: sayıyı tutan görünmez nesne.
2. `yol = always_redraw(yol_ciz)`: `yol_ciz` her karede çağrılır ve `eta.get_value()`'yu okuyarak yeni bir `VGroup` döndürür.
3. `self.play(eta.animate.set_value(0.40), run_time=4)`: sayı 4 saniyede 0,10'dan 0,40'a kayar. Her karede `yol` yeniden çizilir.

Bedel: fonksiyon her karede çalışır. `Text` her karede yeniden yazı tipinden çizilir. Bu makinede 23,4 saniyelik nicemleme sahnesi düşük kalitede 79 saniyede çizildi (kod çıktısı). Ağır hesabı karenin dışına al. Bu kodda yörünge yalnız 11 adımdır; her karede yeniden hesaplanması ucuzdur.

#### 6. Eksen ve grafik: `Axes`, `plot`

- `Axes(x_range=[-3, 3, 1], y_range=[-2.5, 2.5, 1], x_length=6, y_length=5)`: veri aralığı ve ekrandaki uzunluk ayrı verilir. Burada iki eksende 1 veri birimi = 1 ekran birimidir. Oranları farklı seçersen daire elips görünür.
- `eksen.c2p(x, y)` (coords to point): veri koordinatını ekran noktasına çevirir. Eksene bir şey koyarken hep bunu kullan.
- `eksen.plot(f, x_range=[a, b, adim])`: *f*'nin grafiğini çizer. *ρ*(*η*)'nın bir köşesi var; `use_smoothing=False` köşeyi korur. Varsayılan yumuşatma köşeyi yuvarlar.
- Eksen sayıları (`add_coordinates` ya da `include_numbers=True`) LaTeX ister. LaTeX yoksa etiketleri `Text` ile elle koy (nicemleme sahnesinde satır 192-194).

#### 7. Kamera hareketi ve odaklama

Sahne `MovingCameraScene`'den türerse kameranın çerçevesi (`self.camera.frame`) bir nesne olur. Onu ölçekleyip taşıyınca görüntü yakınlaşır:

1. `self.camera.frame.save_state()`: tam görünümü kaydet.
2. `self.play(self.camera.frame.animate.scale(0.45).move_to(nokta))`: çerçeve %45'e küçülür; görüntü yaklaşık 2,2 kat büyür.
3. `self.play(Restore(self.camera.frame))`: kayıtlı görünüme dön.

Odaklamanın kuralı: yakınlaştırmadan önce seyirci neye bakacağını bilmeli. Kodda önce *η* = 0,40 ayarlanır, sonra minimumun çevresine yaklaşılır. 3B sahne için `ThreeDScene` ve kamera yönelimi kullanılır; bu ders 2B ile sınırlı kalır.

#### 8. Senaryo: üç dakikada sahne listesi

Kod yazmadan önce senaryo yazılır. Kural: her sahnenin tek fikri olur. Bir sahne iki şey anlatıyorsa ikiye böl. Senaryo bir tablodur: sahne, tek fikir, süre, anlatım metni. Kodda `SENARYO` listesi bu tablodur ve toplamın 180 saniye olduğu denetlenir.

![Tablo](gorsel/k3-tab-03.png)

Süre nereden gelir? Anlatım hızından. Kod bir varsayım kullanır: saniyede 2 kelime (`ANLATIM_HIZI`). Bu bir ölçüm değildir; kendi okuma hızını bir paragrafı sesli okuyup ölç. 25 saniyelik sahneye en çok yaklaşık 50 kelime sığar. Koddaki anlatım cümleleri özettir; gerçek metni yazınca denetim aynı biçimde çalışır.

#### 9. Çıkış kalitesi bayrakları ve önizleme

Kurulu sürümün `manim render --help` çıktısından:

![Tablo](gorsel/k3-tab-04.png)

Diğer bayraklar: `-p` (çizimden sonra dosyayı aç), `-s` (yalnız son kareyi PNG yaz; animasyonları atlar), `--format gif|mp4|webm|mov|png`, `--fps` (kare hızını değiştir), `-r W,H` (çözünürlük), `-t` (saydam arka plan), `-n 3,5` (yalnız 3-5. animasyonlar), `--save_sections` (her bölümü ayrı video yaz), `--media_dir` (çıktı klasörü). Önizleme düzeni: geliştirirken `-ql -p`; düzen bitince `-s` ile son kareyi denetle; en son bir kez `-qh`.

#### 10. GIF ve MP4 dışa aktarma; Medium'a gömme

- **MP4**: varsayılan biçim. Ses taşır. Aynı nicemleme sahnesi bu makinede 0,31 MB çıktı.
- **GIF**: `--format gif`. Ses taşımaz. Aynı sahne 0,73 MB çıktı: MP4'ün 2,4 katı. GIF'i küçültmek için `--fps 10` ve daha küçük çözünürlük kullan.
- **Medium**: GIF bir görsel olarak yüklenir ve yazının içinde oynar. MP4 doğrudan yüklenmez; video YouTube'a (ya da Vimeo'ya) yüklenir ve bağlantı yazıya yapıştırılınca gömülür. Medium'un güncel kurallarını ve boyut sınırını yardım merkezinden doğrula (Ders 0015).
- Arka plan: Manim'in varsayılanı siyahtır. Beyaz Medium sayfası için `config.background_color = WHITE` ve koyu nesne renkleri seç; ya da Ders 0013'teki gibi iki sürüm üret.

#### 11. Anlatım sesi ile senkron

İki yol var:

1. **Önce ses.** Anlatımı sahne sahne kaydet. Her parçanın süresini ölç. `run_time` ve `wait` sürelerini bu ölçüye göre ayarla. Sesi sahnenin içine `self.add_sound("s3.wav")` ile koy; ses o anki zaman damgasından başlar. Kod bu yolu sınar: bir "tık" sesi ızgaraya oturma animasyonunun başına eklenir; çıktıdaki MP4'te ses akışı vardır (`ses=True`).
2. **Önce görüntü.** Sessiz video çiz. `self.next_section("S3")` ile sahneleri bölümle ve `--save_sections` ile ayrı dosyalar al. Sesi bir video düzenleyicide bölüm sınırlarına yerleştir.

Kural: senkron sahne sınırında kurulur. Bir sahnenin içinde ses ile görüntü kayarsa yalnız o sahne düzeltilir (Şekil 2). Topluluğun `manim-voiceover` adlı bir eklentisi metinden ses üretip süreyi otomatik eşler; bu derste denenmedi.

![Üç dakikalık senaryonun zaman çizelgesi: yedi sahne ve her sahnenin başında başlayan anlatım parçası](gorsel/k3-sek-02.png)

*Şekil 2. Üç dakikalık senaryo: yedi sahne toplam 180 saniye; her anlatım parçası kendi sahnesinin içinde kalır, böylece kayma bir sahneyi aşmaz.*

#### 12. Birinci sahnenin matematiği: 2B kayıp yüzeyinde gradyan inişi

**Varsayımlar.** Kayıp ikinci derecedendir ve eksenlere hizalıdır:

![Formül: L(x, y) = \tfrac12\left(a\,x^2 + b\,y^2\right), \qquad a = 1,\ b = 4.](gorsel/k3-form-01.png)

Burada *a* ve *b* iki eksenin eğriliğidir (Hessian'ın özdeğerleri); *b* sapma (bias) değildir. Başlangıç *θ*₀ = (2, 1). Öğrenme oranı *η* sabittir. Bu, Boyd ve Vandenberghe'nin §9.3.2'deki "ℝ²'de ikinci dereceden problem" örneğinin (s. 469, *f* = (1/2)(*x*₁² + *γx*₂²)) *γ* = 4 hâlidir; orada adım tam doğru aramasıyla (exact line search) seçilir, burada sabittir.

**Adım 1: gradyan.** Kısmi türev kuralı: ∂*L*/∂*x* = *a* *x*, ∂*L*/∂*y* = *b* *y*. Yani *g* = (*a* *x*, *b* *y*).

**Adım 2: güncelleme kuralı** (NOTES gösterimi, *θ*ₜ = *θ*ₜ₋₁ − *η* *g*ₜ). Bileşen bileşen yaz:

![Formül: x_t = x_{t-1} - \eta\,a\,x_{t-1} = (1 - \eta a)\,x_{t-1}, \qquad y_t = (1 - \eta b)\,y_{t-1}.](gorsel/k3-form-02.png)

İki eksen birbirinden bağımsızdır; çünkü Hessian köşegendir.

**Adım 3: kapalı biçim.** Adım 2'yi *t* kez uygula (tümevarım: *t* = 0'da doğru; *t* − 1'de doğruysa bir çarpım daha *t*'yi verir):

![Formül: x_t = (1 - \eta a)^t\,x_0, \qquad y_t = (1 - \eta b)^t\,y_0.](gorsel/k3-form-03.png)

Kod bu formülü yinelemeyle karşılaştırır (`kapali_bicim`); fark makine duyarlığındadır (≤ 1,3×10⁻¹⁵).

**Adım 4: yakınsama koşulu.** *x*ₜ → 0 ancak ve ancak |1 − *ηa*| < 1, yani 0 < *η* < 2/*a*. Aynısı *y* için: *η* < 2/*b*. İkisi birden gerekir: *η* < 2/max(*a*, *b*) = 2/4 = 0,5. Bu, PML1 Denklem (8.20)'nin *λ*ₘₐₓ = *b* hâlidir.

**Adım 5: yakınsama hızı.** Hatanın en yavaş küçülen bileşeni hızı belirler:

![Formül: \rho(\eta) = \max\left(|1 - \eta a|,\ |1 - \eta b|\right).](gorsel/k3-form-04.png)

**Adım 6: en iyi öğrenme oranı.** |1 − *ηa*| *η* ile azalır (*η* ≤ 1/*a* bölgesinde; ilgilenilen *η* < 0,5 aralığı bunun içindedir). |1 − *ηb*| önce azalır, *η* = 1/*b*'de sıfır olur, sonra artar. Maksimumların en küçüğü, iki çizginin kesiştiği yerdedir (Şekil 3). Kesişimde 1 − *ηa* = −(1 − *ηb*):

![Formül: 1 - \eta a = \eta b - 1 \ \Rightarrow\ 2 = \eta(a + b) \ \Rightarrow\ \eta^* = \frac{2}{a + b} = \frac{2}{5} = 0{,}40.](gorsel/k3-form-05.png)

Yerine koy: *ρ*\* = 1 − 2*a*/(*a* + *b*) = (*b* − *a*)/(*b* + *a*) = (*κ* − 1)/(*κ* + 1), *κ* = *b*/*a* = 4. Sayıyla *ρ*\* = 3/5 = 0,60. Bu, BV §9.3.2'de *x*⁽⁰⁾ = (*γ*, 1) başlangıcı için tam doğru aramasıyla elde edilen oranla ((*γ* − 1)/(*γ* + 1)) aynıdır. Koşul sayısı (Aşama 1, Ders 0004) büyüdükçe *ρ*\* 1'e yaklaşır.

**Adım 7: işaret ve zikzak.** 1 − *ηb* < 0 ise *y*ₜ'nin işareti her adımda değişir: yol dar eksende zikzak çizer. Bu *η* > 1/*b* = 0,25'te başlar. Sahnedeki dört değer:

- *η* = 0,10: çarpanlar (0,90; 0,60). Zikzak yok, yavaş: *ρ* = 0,90.
- *η* = 0,40: (0,60; −0,60). En hızlı: *ρ* = 0,60.
- *η* = 0,48: (0,52; −0,92). Güçlü zikzak, yine yakınsar: *ρ* = 0,92.
- *η* = 0,52: (0,48; −1,08). *y* büyür: ıraksama, *ρ* = 1,08.

![Rho eta grafiği: iki çarpanın mutlak değeri, en iyi nokta 0,40'ta 0,60, eşik 0,50](gorsel/k3-sek-03.png)

*Şekil 3. *ρ*(*η*) iki çizginin üst zarfıdır; en küçük değeri iki çizginin kesiştiği *η*\* = 0,40'tadır ve *η* > 0,5'te 1'i geçer. Sahnedeki küçük grafik bu eğriyi `plot` ile çizer.*

**Adım 8: sahne için kırpma.** *η* = 0,52'de |*y*ₜ| = 1,08ᵗ. 1,08¹¹ = 2,33 ≤ 2,5 ama 1,08¹² = 2,52 > 2,5. Eksen *y* ∈ [−2,5; 2,5] olduğu için `ADIM = 11` seçildi ve eksen dışına çıkan noktalar süzülür (satır 141).

#### 13. İkinci sahnenin matematiği: nicemleme ızgarası

Türetme Aşama 8, Ders 0006'dadır. Sahne için gereken adımlar:

**Adım 1: ızgara.** *k* bitlik işaretsiz tamsayı *q* ∈ {0, 1, …, 2ᵏ − 1} (*k*: bit sayısı; kodda `BIT`). Her *q* bir gerçel değere eşlenir: *r̂* = *s* (*q* − *z*). Izgara noktaları eşit aralıklıdır; aralık *s*'dir. *q* = *z* noktası *r̂* = 0'dır.

**Adım 2: ölçek.** Uç noktalar eşlensin: *r*ₘᵢₙ ↦ *q*ₘᵢₙ, *r*ₘₐₓ ↦ *q*ₘₐₓ. Aralıkların oranı: *s* = (*r*ₘₐₓ − *r*ₘᵢₙ)/(*q*ₘₐₓ − *q*ₘᵢₙ).

**Adım 3: sıfır noktası.** *r*ₘᵢₙ = *s* (*q*ₘᵢₙ − *z*) koşulundan *z* = *q*ₘᵢₙ − *r*ₘᵢₙ/*s*. *z* tamsayı olmalı; yuvarlanır. Bedel: yuvarlama ızgarayı en çok *s*/2 kaydırır. Izgaranın uçları artık tam *r*ₘᵢₙ ve *r*ₘₐₓ değildir; *s* (*q*ₘᵢₙ − *z*) ve *s* (*q*ₘₐₓ − *z*)'dir.

**Adım 4: nicemleme.** *q* = clip(round(*r*/*s*) + *z*, *q*ₘᵢₙ, *q*ₘₐₓ). Izgara içindeki bir değerin hatası |*r̂* − *r*| ≤ *s*/2'dir; çünkü en yakın ızgara noktası en çok yarım aralık uzaktadır. Izgara dışındaki değer kırpılır; hatası *s*/2'yi aşabilir.

**Adım 5: hata varyansı.** Hata [−*s*/2, *s*/2]'de düzgün kabul edilirse varyansı *s*²/12'dir (Aşama 8, Ders 0006). Kod bunu 200 000 düzgün örnekle INT8'de sınar: oran 0,9991.

Sahne *r*ₘₐₓ'ı bir `ValueTracker`'a bağlar. *r*ₘₐₓ küçülünce *s* küçülür, ızgara sıklaşır; *z* bir tamsayıdan ötekine atlar. Sarı çizgi (*q* = *z*) hep 0'ın üstünde kalır. Bu, Soru 3'teki "sıfır tam temsil edilir" iddiasının görüntüsüdür.

### Elle örnek: iki sahnenin sayıları

Her ara sonuç kâğıtta hesaplanır. Kod çıktısı aynı sayıları verir (Kod bölümü).

#### Adım 1: gradyan inişi, iki adım (*η* = 0,40)

- Çarpanlar: 1 − 0,40·1 = 0,60; 1 − 0,40·4 = −0,60.
- *θ*₀ = (2; 1). *L*₀ = (1/2)(1·4 + 4·1) = 4.
- *θ*₁ = (0,60·2; −0,60·1) = (1,2; −0,6). *L*₁ = (1/2)(1,44 + 4·0,36) = (1/2)(1,44 + 1,44) = 1,44.
- *θ*₂ = (0,72; 0,36). *L*₂ = (1/2)(0,5184 + 4·0,1296) = 0,5184.
- Oran: *L*₁/*L*₀ = *L*₂/*L*₁ = 0,36 = *ρ*\*². Kayıp karesel olduğu için hata oranının karesiyle küçülür.

Kod: `elle ornek eta=0.40: [[2.0, 1.0], [1.2, -0.6], [0.72, 0.36]] L: [4.0, 1.44, 0.5184]`.

#### Adım 2: *ρ*(*η*) ve eşik

- *η*\* = 2/(1 + 4) = 0,40; *ρ*\* = (4 − 1)/(4 + 1) = 0,60.
- Eşik: 2/*b* = 0,50. *η* = 0,52 eşiği geçer.
- *L* < 10⁻³ için gereken adım, kabaca *L*ₜ ≈ *L*₀ *ρ*²ᵗ'den: *η* = 0,40 için 4·0,36ᵗ < 10⁻³ ⇒ *t* > ln(4000)/ln(1/0,36) = 8,29/1,022 = 8,1, yani 9 adım. Kod 9 buldu. *η* = 0,10'da yavaş bileşen *x*'tir: 1/2·4·0,81ᵗ < 10⁻³ ⇒ *t* > ln(2000)/ln(1/0,81) = 7,60/0,2107 = 36,1, yani 37 adım. Kod 37 buldu.

#### Adım 3: nicemleme, 3 bit, *r* ∈ [−1; 2,5]

- *q*ₘᵢₙ = 0, *q*ₘₐₓ = 2³ − 1 = 7.
- *s* = (2,5 − (−1))/7 = 3,5/7 = 0,5.
- *z* = round(0 − (−1)/0,5) = round(2) = 2.
- Izgara *s*(*q* − *z*), *q* = 0..7: −1; −0,5; 0; 0,5; 1; 1,5; 2; 2,5.
- Veri *r* = (−0,8; 0; 0,3; 1,1; 2,4). *r*/*s* = (−1,6; 0; 0,6; 2,2; 4,8). Yuvarla: (−2; 0; 1; 2; 5). +*z*: *q* = (0; 2; 3; 4; 7).
- Geri: *r̂* = 0,5(*q* − 2) = (−1; 0; 0,5; 1; 2,5). Hata: (−0,2; 0; 0,2; −0,1; 0,1). En büyük 0,2 ≤ *s*/2 = 0,25.

#### Adım 4: aralık daralınca (*r*ₘₐₓ = 1,5)

- *s* = 2,5/7 = 0,3571. −*r*ₘᵢₙ/*s* = 2,8 ⇒ *z* = 3.
- Izgara uçları: *s*(0 − 3) = −1,0714 ve *s*(7 − 3) = 1,4286. Yuvarlanan *z*, ızgarayı 0,2 *s* sola kaydırdı; uçlar tam −1 ve 1,5 değil.
- *r*/*s* = (−2,24; 0; 0,84; 3,08; 6,72) ⇒ yuvarla (−2; 0; 1; 3; 7) ⇒ +3: (1; 3; 4; 6; 10) ⇒ kırp: *q* = (1; 3; 4; 6; 7).
- *r̂* = (−0,7143; 0; 0,3571; 1,0714; 1,4286). 2,4 kırpıldı: hata −0,9714. Diğer hatalar ≤ *s*/2 = 0,179.

Sahnede bu an görünür: *r*ₘₐₓ 1,5'e inince en sağdaki turuncu nokta 1,43'e çekilir. Kırpma hatası yuvarlama hatasından çok büyüktür. Aralık seçimi (kalibrasyon, Aşama 8, Ders 0007) bu yüzden önemlidir.

#### Adım 5: INT8 ve *s*²/12

- *s* = 3,5/255 = 0,013725. *z* = round(1/0,013725) = round(72,86) = 73.
- *s*²/12 = 1,570×10⁻⁵. Kodun ölçtüğü ortalama kare hata bu değerin 0,9991 katıdır.

#### Adım 6: video süresi ve kare sayısı

- `-ql`: 15 kare/sn. Nicemleme sahnesi 351 kare ⇒ 351/15 = 23,4 sn.
- Gradyan sahnesi 509 kare ⇒ 509/15 = 33,9 sn. Aynı sahne `-qh`'de (60 kare/sn) dört kat kare ister; her kare yaklaşık beş kat piksel taşır (1920·1080 / (854·480) ≈ 5,06). Bu yüzden geliştirme `-ql`'de yapılır.

#### Adım 7: senaryo toplamı

15 + 25 + 25 + 35 + 30 + 30 + 20 = 180 sn. Saniyede 2 kelime varsayımıyla toplam anlatım en çok 360 kelimedir.

### Kod: iki Manim sahnesi ve doğrulama

Dosya: `asama-9/kod/0014_manim_animasyon.py`. Ortam: `asama-2/.venv` (Python 3.12, NumPy, SciPy, Matplotlib, pandas) ve bu derste kurulan Manim Community 0.22.1. Yalnız CPU. Çalıştırma:

```
asama-2/.venv/Scripts/python.exe asama-9/kod/0014_manim_animasyon.py
```

Betik beş iş yapar: (1) gradyan inişini kapalı biçimle ve kuramla karşılaştırır; (2) nicemleme ızgarasını hesaplar; (3) senaryo süresini denetler; (4) matplotlib ile iki denetim karesi çizer; (5) Manim'i alt süreçle çağırıp iki sahneyi MP4, GIF ve son kare PNG olarak çizer, sonra dosyaları açıp çözünürlük, kare hızı, kare sayısı ve ses akışını ölçer. Medya dosyaları `asama-9/.denetim/0014_medya` altına yazılır; son kareler `kod/cikti/`'ya kopyalanır. Tek sahneyi elle önizlemek için:

```
asama-2/.venv/Scripts/python.exe -m manim render -ql -p asama-9/kod/0014_manim_animasyon.py GradyanInisiSahnesi
```

```
"""Ders 0014: Manim ile algoritma animasyonu.

İki kullanım:
  python 0014_manim_animasyon.py
      -> sayısal doğrulama, matplotlib kareleri, manim çizimi ve medya denetimi
  python -m manim render -ql 0014_manim_animasyon.py GradyanInisiSahnesi
      -> yalnız bir sahnenin çizimi (elle önizleme için)
"""
import shutil
import subprocess
import sys
import time
import wave
from pathlib import Path

import numpy as np

KOD = Path(__file__).resolve().parent
CIKTI = KOD / "cikti"
MEDYA = KOD.parent / ".denetim" / "0014_medya"
LATEX_VAR = shutil.which("latex") is not None

# ---------------------------------------------------------------- 1. kayıp ve GD
A_KAT, B_KAT = 1.0, 4.0                 # L(x, y) = 1/2 (a x^2 + b y^2)
BASLANGIC = np.array([2.0, 1.0])
ETALAR = [0.10, 0.40, 0.48, 0.52]
ADIM = 11


def kayip(p):
    return 0.5 * (A_KAT * p[..., 0] ** 2 + B_KAT * p[..., 1] ** 2)


def gradyan(p):
    return np.array([A_KAT * p[0], B_KAT * p[1]])


def gd_yorunge(eta, adim=ADIM, baslangic=BASLANGIC):
    noktalar = [baslangic.copy()]
    for _ in range(adim):
        noktalar.append(noktalar[-1] - eta * gradyan(noktalar[-1]))
    return np.array(noktalar)


def kapali_bicim(eta, adim=ADIM, baslangic=BASLANGIC):
    t = np.arange(adim + 1)[:, None]
    carpan = np.array([1 - eta * A_KAT, 1 - eta * B_KAT])
    return baslangic * carpan ** t


def oran(eta):
    return max(abs(1 - eta * A_KAT), abs(1 - eta * B_KAT))


# ------------------------------------------------------- 2. nicemleme ızgarası
def olcek_sifir(r_min, r_max, bit):
    q_min, q_max = 0, 2 ** bit - 1
    s = (r_max - r_min) / (q_max - q_min)
    z = int(np.round(q_min - r_min / s))
    return s, z, q_min, q_max


def nicemle(r, s, z, q_min, q_max):
    return np.clip(np.round(r / s) + z, q_min, q_max).astype(int)


def geri_nicemle(q, s, z):
    return s * (q - z)


R_MIN, R_MAX, BIT = -1.0, 2.5, 3
VERI = np.array([-0.8, 0.0, 0.3, 1.1, 2.4])

# -------------------------------------------------------------- 3. senaryo
SENARYO = [  # (sahne, tek fikir, ayrılan saniye, anlatım)
    ("S1", "Soru: neden bazı öğrenme oranları ıraksar?", 15,
     "Aynı kayıp, aynı başlangıç. Tek fark öğrenme oranı."),
    ("S2", "Kayıp yüzeyi: eş yükselti elipsleri", 25,
     "Elipsler eşit kayıp çizgileridir. Dar eksen dik yöndür."),
    ("S3", "Tek adım: eksi gradyan yönünde eta kadar", 25,
     "Her adım gradyanın tersine gider. Adım boyu eta çarpı gradyandır."),
    ("S4", "Öğrenme oranını artır: yavaş, hızlı, zikzak", 35,
     "Eta büyüdükçe yol kısalır. Bir eşikten sonra dik yönde zikzak başlar."),
    ("S5", "Eşik: eta, iki bölü b'yi geçince ıraksama", 30,
     "Dik eksende çarpan eksi birin altına iner. Yol dışarı kaçar."),
    ("S6", "Yakınlaştır: en iyi eta'da iki eksen eşit hızda", 30,
     "En iyi eta iki çarpanın mutlak değerini eşitler."),
    ("S7", "Özet ve kural", 20,
     "Kural: eta, iki bölü en büyük eğrilikten küçük olmalı."),
]
ANLATIM_HIZI = 2.0  # kelime/saniye: varsayım; kendi okuma hızını ölç


# ------------------------------------------------------------ 4. Manim sahneleri
try:
    from manim import (BLUE, GREY_B, LEFT, ORANGE, RED, RIGHT, UP, DOWN,
                       WHITE, YELLOW, Axes, Create, Dot, Ellipse,
                       FadeIn, FadeOut, Line, LaggedStart, MathTex,
                       MovingCameraScene, NumberLine, ReplacementTransform,
                       Restore, Scene, Text, Transform, ValueTracker, VGroup,
                       VMobject, Write, always_redraw)
    MANIM_VAR = True
except ImportError:
    MANIM_VAR = False

if MANIM_VAR:

    def formul(latex, duz, boyut=32):
        """LaTeX varsa MathTex, yoksa düz Text."""
        if LATEX_VAR:
            return MathTex(latex, font_size=boyut)
        return Text(duz, font_size=boyut * 0.7)

    class GradyanInisiSahnesi(MovingCameraScene):
        def construct(self):
            baslik = Text("Gradyan inişi: öğrenme oranının etkisi", font_size=36)
            self.play(Write(baslik))
            self.play(baslik.animate.scale(0.6).to_edge(UP))

            eksen = Axes(x_range=[-3, 3, 1], y_range=[-2.5, 2.5, 1],
                         x_length=6, y_length=5, tips=False).to_edge(LEFT)
            birim_x = eksen.x_length / 6
            birim_y = eksen.y_length / 5
            elipsler = VGroup(*[
                Ellipse(width=2 * np.sqrt(2 * c / A_KAT) * birim_x,
                        height=2 * np.sqrt(2 * c / B_KAT) * birim_y,
                        color=GREY_B, stroke_width=2).move_to(eksen.c2p(0, 0))
                for c in (0.25, 1.0, 2.25, 4.0)])
            self.play(Create(eksen))
            self.play(LaggedStart(*[Create(e) for e in elipsler], lag_ratio=0.3))

            kural = formul(r"\theta_t = \theta_{t-1} - \eta\, g_t",
                           "θ_t = θ_(t-1) − η · g_t")
            kural.move_to(RIGHT * 3.6 + UP * 2)
            self.play(FadeIn(kural))

            eta = ValueTracker(0.10)

            def yol_ciz():
                p = gd_yorunge(eta.get_value())
                p = p[np.all(np.abs(p) <= [3, 2.5], axis=1)]
                kose = [eksen.c2p(x, y) for x, y in p]
                cizgi = VMobject(color=YELLOW, stroke_width=3)
                cizgi.set_points_as_corners(kose)
                noktalar = VGroup(*[Dot(k, radius=0.05, color=YELLOW)
                                    for k in kose])
                return VGroup(cizgi, noktalar)

            yol = always_redraw(yol_ciz)
            eta_yazi = always_redraw(lambda: Text(
                f"η = {eta.get_value():.2f}   ρ = {oran(eta.get_value()):.2f}",
                font_size=28).next_to(kural, DOWN, buff=0.6))
            self.play(FadeIn(yol), FadeIn(eta_yazi))

            mini = Axes(x_range=[0, 0.6, 0.1], y_range=[0, 1.5, 0.5],
                        x_length=4, y_length=2, tips=False)
            mini.move_to(RIGHT * 3.6 + DOWN * 2)
            egri = mini.plot(oran, x_range=[0, 0.6, 0.005],
                             use_smoothing=False, color=BLUE)
            sinir = mini.plot(lambda e: 1.0, x_range=[0, 0.6], color=RED)
            imlec = always_redraw(lambda: Dot(
                mini.c2p(eta.get_value(), oran(eta.get_value())), color=YELLOW))
            self.play(Create(mini), Create(egri), Create(sinir), FadeIn(imlec))
            self.wait(1)
            for hedef, sure in ((0.40, 4), (0.48, 3), (0.52, 3)):
                self.play(eta.animate.set_value(hedef), run_time=sure)
                self.wait(1)

            esik = Text("kararlılık: η < 2/b = 0.50", font_size=24, color=RED)
            esik.next_to(eta_yazi, DOWN, buff=0.5)
            self.play(FadeIn(esik))
            en_iyi = Text("en iyi: η* = 2/(a+b) = 0.40", font_size=24,
                          color=BLUE).move_to(esik)
            self.play(ReplacementTransform(esik, en_iyi))
            self.play(eta.animate.set_value(0.40), run_time=2)

            self.camera.frame.save_state()
            self.play(self.camera.frame.animate.scale(0.45)
                      .move_to(eksen.c2p(0.4, 0)), run_time=2)
            self.wait(2)
            self.play(Restore(self.camera.frame), run_time=2)
            self.wait(1)

    class NicemlemeIzgarasiSahnesi(Scene):
        def construct(self):
            baslik = Text("Nicemleme ızgarası: ölçek s ve sıfır noktası z",
                          font_size=34).to_edge(UP)
            self.play(Write(baslik))

            dogru = NumberLine(x_range=[-1.5, 3.0, 0.5], length=12,
                               include_tip=False, color=WHITE)
            sayilar = VGroup(*[Text(str(k), font_size=18, color=GREY_B)
                               .move_to(dogru.n2p(k) + DOWN * 0.45)
                               for k in (-1, 0, 1, 2, 3)])
            self.play(Create(dogru), FadeIn(sayilar))
            r_max = ValueTracker(R_MAX)

            def izgara_ciz():
                s, z, q_min, q_max = olcek_sifir(R_MIN, r_max.get_value(), BIT)
                grup = VGroup()
                for q in range(q_min, q_max + 1):
                    x = dogru.n2p(geri_nicemle(q, s, z))
                    renk = YELLOW if q == z else BLUE
                    grup.add(Line(x + DOWN * 0.25, x + UP * 0.25,
                                  color=renk, stroke_width=4))
                    grup.add(Text(str(q), font_size=20, color=renk)
                             .next_to(x + UP * 0.25, UP, buff=0.1))
                return grup

            def ozet_ciz():
                s, z, _, _ = olcek_sifir(R_MIN, r_max.get_value(), BIT)
                return Text(f"r_max = {r_max.get_value():.2f}   s = {s:.3f}"
                            f"   z = {z}", font_size=26).to_edge(DOWN)

            izgara = always_redraw(izgara_ciz)
            ozet = always_redraw(ozet_ciz)
            self.play(FadeIn(izgara), FadeIn(ozet))

            veri = VGroup(*[Dot(dogru.n2p(r) + DOWN * 0.8, color=ORANGE)
                            for r in VERI])
            self.play(LaggedStart(*[FadeIn(d) for d in veri], lag_ratio=0.2))

            def hedefler():
                s, z, q_min, q_max = olcek_sifir(R_MIN, r_max.get_value(), BIT)
                r_sapka = geri_nicemle(nicemle(VERI, s, z, q_min, q_max), s, z)
                return VGroup(*[Dot(dogru.n2p(r), color=ORANGE)
                                for r in r_sapka])

            kopya = veri.copy()
            ses = MEDYA / "0014_tik.wav"
            if ses.exists():
                self.add_sound(str(ses))
            self.play(Transform(kopya, hedefler()), run_time=1.5)
            self.wait(1)
            self.play(FadeOut(kopya))

            for hedef in (1.5, R_MAX):
                self.play(r_max.animate.set_value(hedef), run_time=3)
                kopya = veri.copy()
                self.play(Transform(kopya, hedefler()), run_time=1.5)
                self.wait(1)
                self.play(FadeOut(kopya))
            self.wait(1)


# -------------------------------------------------------------- 5. yardımcılar
def tik_sesi(yol, sure=0.15, frekans=880, ornek=44100):
    t = np.arange(int(sure * ornek)) / ornek
    dalga = 0.4 * np.sin(2 * np.pi * frekans * t) * np.exp(-t * 25)
    with wave.open(str(yol), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(ornek)
        w.writeframes((dalga * 32767).astype(np.int16).tobytes())


def manim_ciz(sahne, *bayraklar):
    komut = [sys.executable, "-m", "manim", "render", *bayraklar,
             "--media_dir", str(MEDYA), "--progress_bar", "none",
             "-v", "WARNING", str(Path(__file__).resolve()), sahne]
    t0 = time.perf_counter()
    sonuc = subprocess.run(komut, capture_output=True, text=True)
    return sonuc.returncode, time.perf_counter() - t0


def video_bilgi(yol):
    import av
    with av.open(str(yol)) as kap:
        v = kap.streams.video[0]
        sesli = len(kap.streams.audio) > 0
        kare = sum(1 for _ in kap.decode(video=0))
        return v.width, v.height, float(v.average_rate), kare, sesli


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    CIKTI.mkdir(exist_ok=True)
    MEDYA.mkdir(parents=True, exist_ok=True)

    print("=== 1. GD: kapalı biçim ve kararlılık ===")
    for eta in ETALAR:
        fark = np.max(np.abs(gd_yorunge(eta) - kapali_bicim(eta)))
        yol = gd_yorunge(eta, adim=200)
        L = kayip(yol)
        esik = np.argmax(L < 1e-3) if np.any(L < 1e-3) else None
        print(f"eta={eta:.2f}  carpanlar=({1 - eta * A_KAT:+.2f}, "
              f"{1 - eta * B_KAT:+.2f})  rho={oran(eta):.2f}  "
              f"max|yineleme-kapali|={fark:.1e}  "
              f"L<1e-3 adimi={esik}  L_200={L[-1]:.3e}")
    eta_izgara = np.linspace(0.01, 0.6, 5901)
    rho = np.array([oran(e) for e in eta_izgara])
    print(f"sayisal en iyi eta={eta_izgara[np.argmin(rho)]:.4f} "
          f"(kuram 2/(a+b)={2 / (A_KAT + B_KAT):.4f}), "
          f"rho*={rho.min():.4f} (kuram (k-1)/(k+1)={(4 - 1) / (4 + 1):.4f})")
    print(f"rho<1 olan en buyuk eta={eta_izgara[rho < 1].max():.4f} "
          f"(kuram 2/b={2 / B_KAT:.4f})")
    y = gd_yorunge(0.4, adim=2)
    print("elle ornek eta=0.40:", np.round(y, 4).tolist(),
          "L:", np.round(kayip(y), 4).tolist())

    print("\n=== 2. Nicemleme: olcek ve sifir noktasi ===")
    s, z, q_min, q_max = olcek_sifir(R_MIN, R_MAX, BIT)
    q = nicemle(VERI, s, z, q_min, q_max)
    r_sapka = geri_nicemle(q, s, z)
    print(f"bit={BIT}  s={s:.4f}  z={z}  ızgara="
          f"{np.round(geri_nicemle(np.arange(q_min, q_max + 1), s, z), 4).tolist()}")
    print("r     :", VERI.tolist())
    print("r/s   :", np.round(VERI / s, 4).tolist())
    print("q     :", q.tolist())
    print("r_sapka:", np.round(r_sapka, 4).tolist())
    print(f"max|hata|={np.max(np.abs(r_sapka - VERI)):.4f}  s/2={s / 2:.4f}  "
          f"gercel sifir -> {geri_nicemle(nicemle(np.array([0.0]), s, z, q_min, q_max), s, z)[0]:.4f}")
    s2, z2, _, _ = olcek_sifir(R_MIN, 1.5, BIT)
    q2 = nicemle(VERI, s2, z2, q_min, q_max)
    print(f"r_max=1.5 icin: s={s2:.4f}  z={z2}  ızgara uclari="
          f"[{geri_nicemle(q_min, s2, z2):.4f}, {geri_nicemle(q_max, s2, z2):.4f}]")
    print("q     :", q2.tolist())
    print("r_sapka:", np.round(geri_nicemle(q2, s2, z2), 4).tolist(),
          " hata:", np.round(geri_nicemle(q2, s2, z2) - VERI, 4).tolist())
    rng = np.random.default_rng(14)
    u = rng.uniform(-1.0, 2.5, 200_000)
    s8, z8, a8, b8 = olcek_sifir(-1.0, 2.5, 8)
    mse = np.mean((geri_nicemle(nicemle(u, s8, z8, a8, b8), s8, z8) - u) ** 2)
    print(f"INT8 (0..255): s={s8:.6f} z={z8}  MSE/(s^2/12)={mse / (s8 ** 2 / 12):.4f}")

    print("\n=== 3. Senaryo: 3 dakikalık anlatım ===")
    toplam = 0
    for ad, fikir, sure, metin in SENARYO:
        gerek = len(metin.split()) / ANLATIM_HIZI
        toplam += sure
        print(f"{ad} {sure:3d} sn  anlatim {gerek:4.1f} sn  "
              f"{'sigar' if gerek <= sure else 'SIGMAZ'}  | {fikir}")
    print(f"toplam={toplam} sn (hedef 180) -> {'tamam' if toplam == 180 else 'HATA'}")

    print("\n=== 4. Matplotlib kareleri ===")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    xs, ys = np.meshgrid(np.linspace(-3, 3, 301), np.linspace(-2.5, 2.5, 251))
    Z = kayip(np.stack([xs, ys], axis=-1))
    fig, eksenler = plt.subplots(1, 4, figsize=(14, 3.6), sharey=True)
    for ax, eta in zip(eksenler, ETALAR):
        ax.contour(xs, ys, Z, levels=[0.25, 1, 2.25, 4], colors="0.6")
        p = gd_yorunge(eta)
        ax.plot(p[:, 0], p[:, 1], "o-", color="#d55e00", ms=3, lw=1.5)
        ax.set_title(f"η = {eta:.2f}, ρ = {oran(eta):.2f}")
        ax.set_xlim(-3, 3), ax.set_ylim(-2.5, 2.5), ax.set_aspect("equal")
        ax.set_xlabel("x")
    eksenler[0].set_ylabel("y")
    fig.tight_layout()
    fig.savefig(CIKTI / "0014_gd_yorunge.png", dpi=110)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 2.8))
    for satir, rmax in enumerate((2.5, 1.5)):
        s_, z_, a_, b_ = olcek_sifir(R_MIN, rmax, BIT)
        izg = geri_nicemle(np.arange(a_, b_ + 1), s_, z_)
        yv = 1 - satir
        ax.plot(izg, [yv] * len(izg), "|", ms=18, color="#0072b2", mew=2)
        ax.plot([0], [yv], "|", ms=22, color="#e69f00", mew=3)
        ax.plot(VERI, [yv - 0.25] * len(VERI), "o", color="#d55e00", ms=5)
        ax.text(-1.55, yv + 0.12, f"r_max={rmax}: s={s_:.3f}, z={z_}", fontsize=9)
    ax.set_yticks([]), ax.set_xlim(-1.6, 3.0), ax.set_ylim(-0.5, 1.4)
    ax.set_xlabel("gerçel değer r (mavi: ızgara, turuncu çizgi: sıfır, nokta: veri)")
    fig.tight_layout()
    fig.savefig(CIKTI / "0014_nicemleme_izgara.png", dpi=110)
    plt.close(fig)
    print("kaydedildi: 0014_gd_yorunge.png, 0014_nicemleme_izgara.png")

    print("\n=== 5. Manim cizimi ===")
    print(f"manim kurulu: {MANIM_VAR}  latex: {LATEX_VAR}")
    if not MANIM_VAR:
        return
    tik_sesi(MEDYA / "0014_tik.wav")
    isler = [("GradyanInisiSahnesi", ("-ql",)),
             ("GradyanInisiSahnesi", ("-ql", "-s")),
             ("NicemlemeIzgarasiSahnesi", ("-ql",)),
             ("NicemlemeIzgarasiSahnesi", ("-ql", "--format", "gif")),
             ("NicemlemeIzgarasiSahnesi", ("-ql", "-s"))]
    for sahne, bayrak in isler:
        kod, sure = manim_ciz(sahne, *bayrak)
        print(f"{sahne:26s} {' '.join(bayrak):16s} donus={kod}  sure={sure:5.1f} sn")
    for mp4 in sorted(MEDYA.rglob("*.mp4")):
        if "partial" in str(mp4):
            continue
        g, y_, fps, kare, sesli = video_bilgi(mp4)
        print(f"{mp4.name}: {g}x{y_} {fps:.0f} fps  {kare} kare = "
              f"{kare / fps:.1f} sn  ses={sesli}  {mp4.stat().st_size / 1e6:.2f} MB")
    from PIL import Image
    for gif in sorted(MEDYA.rglob("*.gif")):
        with Image.open(gif) as im:
            print(f"{gif.name}: {im.size[0]}x{im.size[1]}  {im.n_frames} kare  "
                  f"{gif.stat().st_size / 1e6:.2f} MB")
    for png in sorted(MEDYA.rglob("*.png")):
        hedef = {"GradyanInisiSahnesi": "0014_gd_sahne_son_kare.png",
                 "NicemlemeIzgarasiSahnesi": "0014_nicemleme_sahne_son_kare.png"}
        for ad, dosya in hedef.items():
            if png.name.startswith(ad):
                shutil.copy(png, CIKTI / dosya)
                print(f"son kare -> {dosya}")


if __name__ == "__main__":
    main()
```

Çıktı (bu makinede son çalıştırma, birebir):

```
=== 1. GD: kapalı biçim ve kararlılık ===
eta=0.10  carpanlar=(+0.90, +0.60)  rho=0.90  max|yineleme-kapali|=2.2e-16  L<1e-3 adimi=37  L_200=9.955e-19
eta=0.40  carpanlar=(+0.60, -0.60)  rho=0.60  max|yineleme-kapali|=5.6e-17  L<1e-3 adimi=9  L_200=7.287e-89
eta=0.48  carpanlar=(+0.52, -0.92)  rho=0.92  max|yineleme-kapali|=1.1e-16  L<1e-3 adimi=46  L_200=6.549e-15
eta=0.52  carpanlar=(+0.48, -1.08)  rho=1.08  max|yineleme-kapali|=1.3e-15  L<1e-3 adimi=None  L_200=4.683e+13
sayisal en iyi eta=0.4000 (kuram 2/(a+b)=0.4000), rho*=0.6000 (kuram (k-1)/(k+1)=0.6000)
rho<1 olan en buyuk eta=0.5000 (kuram 2/b=0.5000)
elle ornek eta=0.40: [[2.0, 1.0], [1.2, -0.6], [0.72, 0.36]] L: [4.0, 1.44, 0.5184]

=== 2. Nicemleme: olcek ve sifir noktasi ===
bit=3  s=0.5000  z=2  ızgara=[-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5]
r     : [-0.8, 0.0, 0.3, 1.1, 2.4]
r/s   : [-1.6, 0.0, 0.6, 2.2, 4.8]
q     : [0, 2, 3, 4, 7]
r_sapka: [-1.0, 0.0, 0.5, 1.0, 2.5]
max|hata|=0.2000  s/2=0.2500  gercel sifir -> 0.0000
r_max=1.5 icin: s=0.3571  z=3  ızgara uclari=[-1.0714, 1.4286]
q     : [1, 3, 4, 6, 7]
r_sapka: [-0.7143, 0.0, 0.3571, 1.0714, 1.4286]  hata: [0.0857, 0.0, 0.0571, -0.0286, -0.9714]
INT8 (0..255): s=0.013725 z=73  MSE/(s^2/12)=0.9991

=== 3. Senaryo: 3 dakikalık anlatım ===
S1  15 sn  anlatim  4.0 sn  sigar  | Soru: neden bazı öğrenme oranları ıraksar?
S2  25 sn  anlatim  4.0 sn  sigar  | Kayıp yüzeyi: eş yükselti elipsleri
S3  25 sn  anlatim  5.0 sn  sigar  | Tek adım: eksi gradyan yönünde eta kadar
S4  35 sn  anlatim  5.5 sn  sigar  | Öğrenme oranını artır: yavaş, hızlı, zikzak
S5  30 sn  anlatim  5.0 sn  sigar  | Eşik: eta, iki bölü b'yi geçince ıraksama
S6  30 sn  anlatim  4.0 sn  sigar  | Yakınlaştır: en iyi eta'da iki eksen eşit hızda
S7  20 sn  anlatim  4.5 sn  sigar  | Özet ve kural
toplam=180 sn (hedef 180) -> tamam

=== 4. Matplotlib kareleri ===
kaydedildi: 0014_gd_yorunge.png, 0014_nicemleme_izgara.png

=== 5. Manim cizimi ===
manim kurulu: True  latex: False
GradyanInisiSahnesi        -ql              donus=0  sure= 36.0 sn
GradyanInisiSahnesi        -ql -s           donus=0  sure=  5.3 sn
NicemlemeIzgarasiSahnesi   -ql              donus=0  sure= 64.5 sn
NicemlemeIzgarasiSahnesi   -ql --format gif donus=0  sure= 64.0 sn
NicemlemeIzgarasiSahnesi   -ql -s           donus=0  sure=  5.8 sn
GradyanInisiSahnesi.mp4: 854x480 15 fps  509 kare = 33.9 sn  ses=False  0.77 MB
NicemlemeIzgarasiSahnesi.mp4: 854x480 15 fps  351 kare = 23.4 sn  ses=True  0.31 MB
NicemlemeIzgarasiSahnesi_ManimCE_v0.22.1.gif: 854x480  351 kare  0.73 MB
son kare -> 0014_gd_sahne_son_kare.png
son kare -> 0014_nicemleme_sahne_son_kare.png
```

#### Satır satır açıklama

- **1-8:** belge dizesi. Dosyanın iki kullanımını yazar: düz Python ile bütün denetim, `manim render` ile tek sahne.
- **9-16:** içe aktarmalar. `shutil` LaTeX'i arar ve dosya kopyalar; `subprocess` Manim'i ayrı süreçte çalıştırır; `time` çizim süresini ölçer; `wave` test sesini yazar.
- **18-21:** yollar. `MEDYA` ders numarasını taşır (`0014_medya`); başka derslerin dosyalarına dokunmaz. `LATEX_VAR`: PATH'te `latex` var mı. Bu makinede `False`.
- **24-27:** kayıp katsayıları *a* = 1, *b* = 4; başlangıç (2, 1); dört öğrenme oranı; 11 adım (Yöntem 12, Adım 8).
- **30-31:** `kayip`. `p[..., 0]` son eksenden seçer; böylece aynı fonksiyon tek nokta, yörünge dizisi ve matplotlib ızgarası için çalışır.
- **34-35:** `gradyan`: (*ax*, *by*) (Yöntem 12, Adım 1).
- **38-42:** `gd_yorunge`: *θ*ₜ = *θ*ₜ₋₁ − *ηg*ₜ'yi `adim` kez uygular. `baslangic.copy()` varsayılan diziyi korur; kopyasız ilk eleman paylaşılan nesne olurdu.
- **45-48:** `kapali_bicim`: *θ*₀⊙(1 − *ηa*, 1 − *ηb*)ᵗ. `t` sütun vektörüdür (`[:, None]`); yayma (broadcast) ile (*t* + 1)×2 dizi çıkar.
- **51-52:** `oran`: *ρ*(*η*) (Adım 5). Sahne ve doğrulama aynı fonksiyonu çağırır.
- **56-60:** `olcek_sifir`: Yöntem 13, Adım 2-3. `int(np.round(...))`: *z* tamsayıdır.
- **63-64:** `nicemle`: yuvarla, *z* ekle, kırp, tamsayıya çevir (Adım 4). Not: `np.round` yarımları çifte yuvarlar (2,5 → 2). Veri bu yüzden yarım değer içermez.
- **67-68:** `geri_nicemle`: *r̂* = *s*(*q* − *z*).
- **71-72:** 3 bitlik örnek aralık ve beş veri değeri (Elle örnek, Adım 3).
- **75-91:** `SENARYO`: sahne, tek fikir, ayrılan süre, anlatım. `ANLATIM_HIZI` bir varsayımdır; yorum bunu söyler.
- **95-104:** Manim'den yalnız kullanılan adlar alınır. `from manim import *` kısa yoldur ama hangi adın nereden geldiğini gizler. İçe aktarma başarısızsa `MANIM_VAR = False`; betiğin ilk dört bölümü Manim'siz de çalışır.
- **108-112:** `formul`: LaTeX varsa `MathTex`, yoksa `Text`. `Text` aynı punto değerinde daha büyük göründüğü için `0.7` ile küçültülür. Bu makinede yalnız `Text` dalı çalıştı.
- **114:** sahne `MovingCameraScene`'den türer; kamera çerçevesi canlandırılabilir.
- **116-118:** başlık `Write` ile yazılır, sonra `.animate` ile küçülüp üste taşınır.
- **120-123:** eksen. `.to_edge(LEFT)` sol yarıya koyar. `birim_x`, `birim_y`: veri biriminin ekran uzunluğu; ikisi de 1'dir ama elips boyutu bu değişkenlerle yazılır, eksen değişince elips doğru kalır.
- **124-128:** eş yükselti elipsleri. *L* = *c* için *x* yarı ekseni √(2*c*/*a*), *y* yarı ekseni √(2*c*/*b*); genişlik ve yükseklik bunların iki katıdır. *c* = 4 elipsi başlangıç noktasından geçer (*L*₀ = 4). `move_to(eksen.c2p(0, 0))`: elipsin merkezi eksenin orijinine.
- **129-130:** eksen çizilir; elipsler `LaggedStart` ile kademeli çizilir (`lag_ratio=0.3`: biri %30'a gelince öteki başlar).
- **132-135:** güncelleme kuralı sağ sütuna konur ve `FadeIn` ile belirir.
- **137:** `eta = ValueTracker(0.10)`: sahnenin tek değişen sayısı.
- **139-147:** `yol_ciz`: o anki *η* ile yörüngeyi hesaplar (aynı `gd_yorunge`), eksen dışındaki noktaları atar, her noktayı `c2p` ile ekrana çevirir, `set_points_as_corners` ile kırık çizgi kurar ve her köşeye `Dot` koyar.
- **149-153:** `always_redraw` yörüngeyi ve *η*, *ρ* yazısını her karede yeniden kurar. Yazı `next_to(kural, DOWN)` ile kurala bağlıdır.
- **155-163:** küçük eksen ve `plot`: *ρ*(*η*) mavi, *ρ* = 1 kırmızı. `x_range`'in üçüncü öğesi (0,005) örnekleme adımıdır; `use_smoothing=False` köşeyi korur. `imlec` o anki (*η*, *ρ*(*η*)) noktasını izler.
- **164-167:** *η* sırayla 0,40 (4 sn), 0,48 (3 sn), 0,52 (3 sn) değerine kayar; aralarda 1 sn bekleme. Bu, senaryonun S4 ve S5 sahneleridir.
- **169-174:** eşik yazısı kırmızı belirir, sonra `ReplacementTransform` ile en iyi değer yazısına döner. Sahnede artık yalnız `en_iyi` vardır.
- **175:** *η* 0,40'a geri döner.
- **177-182:** kamera: durumu kaydet, %45'e küçült ve (0,4; 0) noktasına taşı, 2 sn bekle, geri yükle (S6).
- **184-188:** ikinci sahne düz `Scene`'dir; kamera hareketi yok.
- **190-195:** sayı doğrusu [−1,5; 3], 12 birim. Sayı etiketleri LaTeX'siz `Text` ile elle konur.
- **196:** `r_max = ValueTracker(R_MAX)`.
- **198-208:** `izgara_ciz`: o anki *r*ₘₐₓ ile *s*, *z* hesaplanır; her *q* için ızgara çizgisi ve üstüne *q* etiketi. *q* = *z* sarı, diğerleri mavi.
- **210-213:** alt satırda *r*ₘₐₓ, *s*, *z* değerleri.
- **215-217:** ikisi de `always_redraw` ile bağlanır ve belirir.
- **219-221:** veri noktaları doğrunun 0,8 birim altına turuncu konur; kademeli belirir.
- **223-227:** `hedefler`: o anki ızgarada her verinin *r̂* noktası.
- **229-235:** veri kopyası `Transform` ile ızgaraya oturur; asıl veri yerinde kalır. Ses dosyası varsa oturma anına eklenir (`add_sound`). Kopya sonra silinir.
- **237-243:** *r*ₘₐₓ 1,5'e iner (3 sn), veri yeniden oturur; sonra 2,5'e döner ve tekrar oturur.
- **247-254:** `tik_sesi`: 0,15 sn, 880 Hz, üstel sönen sinüs; 16 bit tek kanallı WAV. Senkron sınaması için.
- **257-263:** `manim_ciz`: `python -m manim render` komutunu kurar (PATH sorunu yok), `--media_dir` ile çıktıyı ders klasörüne yollar, ilerleme çubuğunu ve günlüğü kısar, dönüş kodunu ve süreyi döndürür.
- **266-272:** `video_bilgi`: PyAV ile MP4'ü açar; genişlik, yükseklik, kare hızı, ses akışı var mı ve bütün kareler çözülerek gerçek kare sayısı.
- **276-278:** konsolu UTF-8'e çevirir (Windows konsolunda η ve ρ için); klasörleri açar.
- **280-299:** bölüm 1. Her *η* için yineleme ile kapalı biçim farkı; 200 adımda *L* < 10⁻³'e ilk inilen adım (`np.argmax` ilk `True`'yu verir); 200. adımdaki kayıp. Sonra 5901 noktalı *η* ızgarasında *ρ*'nun en küçüğü ve *ρ* < 1 olan en büyük *η*: kuramdaki 0,40, 0,60 ve 0,50 ile karşılaştırılır. Son satır elle örneği basar.
- **301-324:** bölüm 2. 3 bitlik örnek; ızgara; *r*/*s*, *q*, *r̂*; en büyük hata ve *s*/2; 0'ın geri dönüşü; *r*ₘₐₓ = 1,5 durumu; tohumu sabit (14) 200 000 düzgün örnekle INT8 hata varyansı / *s*²/12.
- **326-333:** bölüm 3. Her sahne için anlatımın gerektirdiği süre ve toplamın 180 olduğu.
- **335-367:** bölüm 4. Dört *η* için yörünge ve eş yükselti (Şekil 5) ve iki aralık için ızgara (Şekil 6b). `Agg` ekransız çizicidir.
- **369-381:** bölüm 5. LaTeX durumu basılır; tık sesi yazılır; beş çizim işi sırayla çalışır: gradyan MP4, gradyan son kare, nicemleme MP4, nicemleme GIF, nicemleme son kare.
- **382-392:** üretilen MP4'ler (parça videolar hariç) ve GIF ölçülür. GIF'i Pillow açar: boyut ve kare sayısı.
- **393-399:** son kare PNG'leri ders numaralı adla `kod/cikti/`'ya kopyalanır.

#### Çıktıyı okuma

- **Kapalı biçim:** dört *η*'da fark ≤ 1,3×10⁻¹⁵. Yöntem 12, Adım 3 doğru.
- **Kuram ile sayısal arama:** en iyi *η* = 0,4000, *ρ*\* = 0,6000, eşik 0,5000. Üçü de kuramla aynı.
- **Iraksama:** *η* = 0,52'de 200 adımda kayıp 4,7×10¹³; *L* < 10⁻³'e hiç inmez (`None`). *η* = 0,48 yakınsar ama 46 adım ister; *η* = 0,40 yalnız 9.
- **Nicemleme:** en büyük hata 0,2 ≤ *s*/2 = 0,25; 0 tam 0'a döner; *s*²/12 oranı 0,9991.
- **Senaryo:** toplam 180 sn, eşik tuttu.
- **Medya:** `-ql` gerçekten 854×480 ve 15 kare/sn yazdı. Nicemleme MP4'ünde ses akışı var (`add_sound` çalıştı); gradyan MP4'ünde yok. Aynı sahne GIF'te 0,73 MB, MP4'te 0,31 MB. Çizim süresi video süresinin 1,4-3,8 katı; nicemleme sahnesi her karede dokuz `Text` yeniden yazdığı için daha yavaş.

![Manim gradyan inişi sahnesinin son karesi: elipsler, η = 0,40 yörüngesi, sağda formül ve ρ(η) grafiği](gorsel/k3-sek-04.png)

*Şekil 4. Gradyan sahnesinin son karesi (Manim, `-ql -s`): *η* = 0,40'ta yol dar eksende her adımda yön değiştirerek (zikzak) hızla minimuma iner; sağ alttaki `plot` imleci *ρ*'nun en küçük noktasındadır. Formül LaTeX'siz `Text` ile yazıldı.*

![Dört öğrenme oranı için gradyan inişi yörüngesi, matplotlib](gorsel/k3-sek-05.png)

*Şekil 5. Aynı fonksiyondan matplotlib denetim karesi: *η* 0,10'dan 0,52'ye çıkınca yol yavaş inişten zikzaka, sonra dikey ıraksamaya geçer. Animasyon bu dört karenin arasını doldurur.*

![Manim nicemleme sahnesinin son karesi: 3 bitlik ızgara, sıfır noktası sarı](gorsel/k3-sek-06.png)

*Şekil 6a. Nicemleme sahnesinin son karesi: *r*ₘₐₓ = 2,5'te *s* = 0,5, *z* = 2; sarı çizgi *q* = 2 tam 0'ın üstündedir.*

![İki aralık için nicemleme ızgarası, matplotlib](gorsel/k3-sek-07.png)

*Şekil 6b. *r*ₘₐₓ 2,5'ten 1,5'e inince ızgara sıklaşır ve *z* 2'den 3'e atlar; sıfır yine ızgaradadır, ama 2,4 artık ızgaranın dışında kalır ve kırpılır.*

### Sık yapılan hatalar

**Hata 1: LaTeX'siz makinede sayı ve formül kullanmak.** Belirti: `MathTex`, `DecimalNumber` ya da sayılı `Axes` satırında çizim LaTeX hatasıyla durur. Neden: üçü de LaTeX hattından geçer (Şekil 1). Düzeltme: önce `python -m manim checkhealth`; LaTeX yoksa ya kur ya da `Text` ile yaz (koddaki `formul` fonksiyonu).

**Hata 2: Transform'dan sonra hedef nesneyle çalışmak.** Belirti: `Transform(a, b)` sonra `self.play(b.animate.shift(UP))` ekranda ikinci bir kopya belirir. Neden: `Transform` sonunda sahnede `a` kalır; `b` sahneye eklenmemiştir; `play` onu yeni nesne olarak ekler. Düzeltme: sonra `b` ile çalışacaksan `ReplacementTransform` kullan.

**Hata 3: always\_redraw içinde ağır iş.** Belirti: 20 saniyelik sahne dakikalarca çizilir. Neden: fonksiyon her karede çalışır; `-qh`'de saniyede 60 kez. Bu makinede 23,4 sn'lik sahne `-ql`'de bile 79 sn sürdü. Düzeltme: değişmeyen nesneleri dışarıda bir kez kur; ağır hesabı önceden yap ve karede yalnız tablodan oku; geliştirmeyi `-ql`'de yap.

**Hata 4: Veri koordinatı yerine ekran koordinatı kullanmak.** Belirti: nokta eğrinin yanına düşer; eksen ölçeği değişince bütün çizim kayar. Neden: `Dot([2, 1, 0])` ekran noktasıdır, veri noktası değildir. Düzeltme: her zaman `eksen.c2p(x, y)`; boyutları `birim_x`, `birim_y` ile çarp. *x* ve *y* birimleri farklıysa daire elips görünür; bunu bilerek seç.

**Hata 5: Iraksayan yörüngeyi kırpmamak.** Belirti: *η* = 0,52'de çizgi çerçeveden fırlar; uzun kenarlar bütün ekranı kaplar. Neden: |*y*ₜ| = 1,08ᵗ büyür. Düzeltme: adım sayısını eksene göre seç ve eksen dışındaki noktaları süz (satır 141).

**Hata 6: Başka sürümün örneğini kopyalamak.** Belirti: `ImportError: No module named manimlib` ya da `NameError: ShowCreation`. Neden: örnek ManimGL için yazılmış. Düzeltme: ilk satırdaki içe aktarmaya bak; ManimCE adlarına çevir (`Create`) ya da örneği belgede ara.

**Hata 7: Senaryosuz başlamak.** Belirti: video 6 dakika sürer, bir sahne üç şey anlatır, ses görüntüye yetişmez. Neden: kod senaryodan önce yazıldı. Düzeltme: önce sahne listesi, tek fikir ve süre; sonra kod. Ses sahne sınırlarında eşlenir.

**Hata 8: Medium'a MP4 yüklemeye çalışmak ya da dev GIF koymak.** Belirti: video yüklenmez ya da sayfa yavaş açılır. Neden: Medium görsel yükler; video için gömme bağlantısı ister. GIF, MP4'ten büyüktür (burada 2,4 kat). Düzeltme: kısa döngü için düşük kare hızlı GIF; anlatımlı video için YouTube bağlantısı.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** `self.play(Transform(a, b))` çalıştı. Sonra ekrandaki nesneyi sağa kaydırmak istiyorsun. Hangi satır doğru çalışır?

a) `self.play(b.animate.shift(RIGHT))`

b) `self.play(a.animate.shift(RIGHT))`

c) İkisi de; `a` ve `b` artık aynı nesnedir

d) Hiçbiri; `Transform` sonrası nesne dondurulur

**Soru 2.** LaTeX kurulu olmayan bir makinede hangi nesne çizilir?

a) `MathTex(r"\eta")`

b) `DecimalNumber(0.4)`

c) Sayıları açık `Axes(..., axis_config={"include_numbers": True})`

d) `Text("η = 0.40")`

**Soru 3.** *L* = (1/2)(*x*² + 9*y*²) için sabit öğrenme oranlı gradyan inişinin en iyi *η*'sı ve yakınsama oranı nedir?

a) *η*\* = 2/9, *ρ*\* = 7/9

b) *η*\* = 1/9, *ρ*\* = 8/9

c) *η*\* = 0,2, *ρ*\* = 0,8

d) *η*\* = 1/5, *ρ*\* = 0

**Soru 4.** 3 bitlik işaretsiz nicemleme, *r* ∈ [−1; 2,5]. *r* = 1,1 hangi değere geri döner?

a) 1,0

b) 1,1

c) 1,5

d) 0,5

**Soru 5.** 23 saniyelik bir animasyonu hem Medium yazısına hem anlatımlı videoya koyacaksın. Hangi düzen doğru?

a) Tek `-qk` MP4 üret; Medium'a doğrudan yükle

b) Yazıya düşük kare hızlı GIF; anlatımlı MP4'ü YouTube'a yükleyip bağlantıyı yazıya göm

c) Anlatımı GIF'in içine `add_sound` ile göm

d) Geliştirmeyi `-qh`'de yap ki son çizimde sürpriz olmasın

### Kendin yap

1. **Koşul sayısını büyüt.** `B_KAT = 10` yap. (a) Kâğıtta *η*\*, *ρ*\* ve eşiği hesapla. (b) `ETALAR`'ı yeni eşiğe göre seç (yavaş, en iyi, zikzak, ıraksama). (c) Sahneyi `-ql` ile çiz. Hangi satırlardaki sabit sayıları da değiştirmen gerekir? **Cevap:**  (a) *η*\* = 2/11 = 0,1818; *ρ*\* = 9/11 = 0,818; eşik 2/10 = 0,20. (b) Örnek: 0,05; 0,18; 0,195; 0,21. (c) Elips yüksekliği formülden gelir; değişmez. Ama sabit yazılar değişmeli: satır 169'daki "2/b = 0.50" ve satır 172'deki "2/(a+b) = 0.40"; satır 165 ve 175'teki hedef *η* değerleri; satır 294'teki `(4 - 1) / (4 + 1)`. Ders: yazıları sabit dize yerine `f"{2 / B_KAT:.2f}"` ile üret; o zaman tek sabit değişir. *L*₀ = (1/2)(4 + 10) = 7. *η*\*'da iki çarpanın mutlak değeri eşittir; *L*ₜ = 7 (9/11)²ᵗ. *L* < 10⁻³ için *t* > ln(7 000)/ln(121/81) = 8,854/0,4013 = 22,1, yani 23 adım. 11 adımda *L*₁₁ = 0,085; sahne minimuma ulaşmaz. `ADIM`'ı da büyüt.
2. **Simetrik nicemleme sahnesi.** *z* = 0, *q* ∈ [−3, 3] (3 bitin simetrik karşılığı; Aşama 8, Ders 0006'daki [-127, 127]'nin küçüğü), *s* = max |*r*|/3. (a) Aynı veri için *s*, *q*, *r̂* ve en büyük hatayı kâğıtta hesapla. (b) `olcek_sifir`'in simetrik sürümünü yazıp sahneye ekle. (c) Asimetrik ile karşılaştır: hangi hata büyüdü, neden? **Cevap:**  (a) max |*r*| = 2,5 (aralığın ucu) ⇒ *s* = 0,8333. *r*/*s* = (−0,96; 0; 0,36; 1,32; 2,88) ⇒ *q* = (−1; 0; 0; 1; 3) ⇒ *r̂* = (−0,833; 0; 0; 0,833; 2,5). Hatalar (−0,033; 0; −0,3; −0,267; 0,1); en büyük 0,3 ≤ *s*/2 = 0,417. (c) Asimetrikte en büyük hata 0,2 idi. Simetrik ızgara [−2,5; 2,5]'i kaplar ama veri [−1; 2,5]'tedir: −2,5 ile −1 arasındaki ızgara noktaları boşa gider; 7 nokta yerine fiilen 5 nokta kullanılır, *s* büyür. Sıfır yine tam temsil edilir (*z* = 0).
3. **Üç dakikalık video ve Medium yazısı.** (a) S1-S7 için 360 kelimeyi aşmayan anlatım metnini yaz ve kendi okuma hızını ölç. (b) Her sahne için ses kaydı al; süreleri ölç; `run_time` ve `wait` değerlerini ayarla; `add_sound` ile sesleri ekle; `-qh` ile çiz. (c) Nicemleme sahnesinden `-qm --fps 10 --format gif` ile GIF üret ve boyutunu ölç. (d) Medium yazısı taslağı: başlık, GIF, YouTube bağlantısı, kod deposu bağlantısı. **Cevap için denetim listesi:**  Her sahnenin tek fikri var mı? Anlatım süresi ayrılan süreye sığıyor mu (kodun 3. bölümü)? Ses sahne başında mı başlıyor? Son video süresi 180 sn ± 10 sn mi? GIF ses gerektirmeden anlaşılıyor mu (ekranda yazı var mı)? Arka plan Medium sayfasıyla uyumlu mu? Yazıdaki her sayı kodun çıktısıyla aynı mı? Başlık önerisi: "Öğrenme oranı neden ıraksar? Gradyan inişini Manim ile canlandırmak". Kod deposu ve README bağlantısı yazının sonunda.

## Konu 4: Medium'da yayın ve okur büyütme

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 0005).** Araştırma günlüğünün beş zorunlu alanı nedir? Gözden geçirme hangi sıklıkta yapılır?

**Soru 2 (Ders 0008).** *N* bağımsız denemede başarı oranı *p̂* ise oranın standart hatası nedir? Standart sapmadan farkı ne?

**Soru 3 (Ders 0013).** Bir şeklin başlığı (caption) ne söylemelidir? Medium'a şekil hangi biçimde girer?

### Neden gerekli

Yazmak, öğrendiğini sınar. Yol haritasının ilkesi şudur: "Anlatamadığın yer, anlamadığın yerdir" (`README.md`, öğrenme döngüsü). Ama yazı okura ulaşmazsa ikinci yarar kaybolur: soru gelmez, hata bildirilmez, yeni bağlantı kurulmaz.

Okura ulaşmak şans işi değildir. Üç karar okuru belirler:

- **Bulunma:** okur yazını arar ya da akışında görür. Başlık, arama terimi, etiket ve yayın (publication) bunu belirler.
- **Okunma:** okur sayfayı açar ve okur. Başlığın verdiği söz ile ilk paragrafın tutarlılığı bunu belirler.
- **Dönme:** okur kaydeder, yorum yazar, sonraki yazıyı okur. Dizi planı, yorumlara yanıt ve düzenli yayın bunu belirler.

Her kararın bir sayısı vardır. Görüntülenme bulunmayı, okunma oranı okunmayı, kaydetme ve yorum dönmeyi ölçer. Mühendis olarak bu sayıları bir deneyin ölçümü gibi okuyacaksın: toplam üzerinden oran, standart hata ve önceden yazılmış hedef. Ders 0016'da bir üretim projesinden yazı yayımlayıp bu dersin betiğiyle 30 gün izleyeceksin.

**Kaynak notu.** Medium'un arayüzü, dağıtım kuralları ve istatistik tanımları zamanla değişir. Bu dersin birincil kaynağı Medium yardım merkezidir (help.medium.com). Bu ders yazılırken yardım merkezine otomatik erişim engellendi (HTTP 403); bu yüzden arayüze özgü ayrıntıları (ör. okunmanın tam tanımı, istatistik sayfasındaki alan adları) kesin sayı olarak yazmıyoruz. Yayımlamadan önce yardım merkezinden oku. Yol haritasının kendi yayın kuralları (`README.md`, "Medium yayın planı") ve aktarma pilotunda denenmiş sınırlar (`asama-3/YAZI-PLANI.md`) doğrudan kullanılır. İstatistik bölümü Murphy'nin PML1 kitabına dayanır. Bütün sayılar kodla üretilmiş örnek veridir; gerçek Medium sayısı değildir.

### Sezgi

Yazının okurla yolculuğunu bir huni (funnel) olarak düşün. Her katmanda okurun bir kısmı kalır:

![Okur hunisi: görüntülenme, okunma, kaydetme ve yorum; her katmanı belirleyen karar](gorsel/k4-sek-01.png)

*Şekil 1. Okur hunisi: her katmanı ayrı bir karar belirler, bu yüzden her katman kendi oranıyla ölçülür. Sayılar Bölüm 7'nin elle örneğidir (örnek veri).*

Huni bir sınıflandırıcıya benzer. Başlık bir tahmindir: "bu yazı sana şunu kazandırır". Okunma oranı bu tahminin kesinliğidir (precision): başlığı görüp sayfayı açanların ne kadarı gerçekten okudu? Abartılı başlık görüntülenmeyi artırır ama okunma oranını düşürür; tıpkı eşiği çok düşük bir dedektörün çok kutu çizip kesinliği düşürmesi gibi.

İkinci sezgi: oran her zaman bir toplamın oranıdır. 240 görüntülenmeli bir hafta ile 40 görüntülenmeli bir gün aynı ağırlıkta sayılmaz. Bunu Bölüm 7'de ispatlayacağız; Hata 1 bu ilkenin ihlalidir.

### Yöntem: adım adım yapı ve ölçütler

Bu ders bir beceri dersidir. Bölüm 1-6 ve 8-10 yöntemin adımlarını verir. Bölüm 7 istatistik okumayı, Bölüm 11 ölçülebilir hedefi tam türetmeyle kurar. İki bölümün dayanağı PML1'in Bernoulli ve güven aralığı bölümleridir; testlerin tam kuramı Ders 0008'dedir.

#### 1. Medium yayın akışı: taslaktan yayına

![Medium yayın akışı: taslak, başlık ve alt başlık, kapak görseli, etiketler, depo bağlantısı, yayımla ya da yayına gönder, ölçüm](gorsel/k4-sek-02.png)

*Şekil 2. Yayın akışı sekiz adımlı bir döngüdür: ölçüm bir sonraki taslağın kararını besler.*

1. **Taslak (draft).** Medium'da yazı önce taslak olarak durur; yalnız sen görürsün. Taslağı önizleme bağlantısıyla bir arkadaşına okutabilirsin. Yol haritasında taslak dersten üretilir ve içe aktarma (import) ile Medium'a girer; kod blokları Gist olarak gömülür, çünkü uzun `<pre>` içe aktarmayı bozar (`asama-3/YAZI-PLANI.md`, "denenmiş yol").
2. **Başlık ve alt başlık (subtitle).** Başlık yazının ilk satırıdır; alt başlık hemen altındaki tek cümledir. Alt başlık başlığın vaadini somutlaştırır: hangi veri, hangi ölçüm, hangi sonuç. Akışta ve aramada okur yalnız başlığı, alt başlığı ve kapak görselini görür; bu üçü yazının vitrinidir. Önizleme başlığını 100 karakterin altında tut: pilot yayında daha uzun başlık ilk ayırıcıda kesildi (`YAZI-PLANI.md`).
3. **Kapak görseli (featured image).** Önizlemede yazının yanında görünen görseldir. Kural: kendi ürettiğin bir şekil kullan; başkasının şeklini kullanırsan kaynağını yaz (`README.md`, yayın kuralları; Ders 0013). En iyi kapak, yazının ana bulgusunu gösteren şekildir: ölçüm grafiği ya da mimari çizim. Stok fotoğraf yazının ne kazandırdığını söylemez.
4. **Etiketler (tags): en çok 5.** Medium bir yazıya en çok beş etiket verir. Etiket okurun konuyu takip ettiği kanaldır. Yol haritasının seçimi: üç sabit etiket ("Derin Öğrenme", "Yapay Zeka", "Türkçe") ve konuya özgü iki etiket (`YAZI-PLANI.md`, adlandırma). Beşini de geniş etiketlerle doldurma; en az biri okurun aradığı dar konu olsun (ör. "Object Tracking").
5. **Depo bağlantısı.** Yazıdan koda, koddan yazıya bağlantı (Bölüm 10).
6. **Yayımla ya da yayına gönder.** Kendi profilinde yayımlarsın ya da bir yayının editörüne gönderirsin (Bölüm 5). Pilotta görülen sınır: 24 saatte en çok 5 yazı yayımlanır ya da zamanlanır; zamanlanan yazı da sayılır (`YAZI-PLANI.md`).
7. **Ölçüm.** 1., 7. ve 30. günde istatistik sayfasındaki sayıları CSV'ye gir (Bölüm 7, Kod).
8. **Karar.** Sonuca göre bir sonraki yazı için iki değişiklik seç (Ders 0016). Döngü kapanır.

#### 2. Başlık kuralı: yöntem adı + okurun kazancı

Yol haritasının yayın kuralı: "Başlık özgül olur: yöntem adı + okurun kazancı" (`README.md`, yayın kuralları). Örnek: "ByteTrack'i Sıfırdan Yazmak: Düşük Skorlu Kutular Neden Atılmaz". Başlığı dört adımda kur:

1. **Yöntem adını yaz.** Okurun tanıdığı ya da arayacağı ad: "ByteTrack", "INT8 nicemleme", "Kalman filtresi". Genel sözcük ("takip", "optimizasyon") yöntem adı değildir.
2. **Eylemi seç.** Ne yaptın? "Sıfırdan yazmak", "ölçmek", "karşılaştırmak", "hızlandırmak".
3. **Kazancı tek soruya bağla.** Okur yazıyı bitirince neyi bilir ya da yapar? Kazanç ya bir soru-cevaptır ("Düşük skorlu kutular neden atılmaz") ya da sayıdır ("Gecikmeyi 3 kat düşürmek").
4. **Sözü denetle.** Başlığın verdiği söz yazıda ölçümle karşılanıyor mu? Karşılanmıyorsa başlığı küçült, yazıyı değil. Abartılı söz okunma oranını düşürür (Şekil 1).

![Tablo](gorsel/k4-tab-01.png)

Sağ sütundaki son iki başlık `README.md`'deki Aşama 8 yazı başlıklarındandır.

#### 3. Arama terimi seçimi

Arama terimi (search term), okurun bir sorunu çözmek için arama kutusuna yazdığı ifadedir. Bu derste şu varsayımı kullanırız: yazının kalıcı okuru aramadan gelir; akıştan gelen okur birkaç gün sonra biter. Örnek veri bu varsayımla üretildi (ilk günler yüksek, sonra düşük ama sıfır olmayan bir kuyruk); bu yüzden örnek veri varsayımı kanıtlamaz. Kendi verinde 1., 7. ve 30. gün sayılarıyla doğrula. Seçim beş adımdır:

1. **Okurun ağzından yaz.** Okur senin yöntem adını değil, kendi sorununu arar: "YOLO TensorRT INT8 doğruluk kaybı", "ByteTrack kimlik değişimi", "PyTorch modeli ONNX hatası". Kendi sorunun ilk günü hangi ifadeyi arardın?
2. **3-5 aday yaz.** Her aday 2-5 sözcük olsun. Tek sözcük ("takip") çok geniştir; cümle çok dardır.
3. **Dil ve terim karışımını seç.** Türkçe okur çoğu teknik terimi İngilizce arar. Bu yüzden ilk geçişte ikisini birlikte yaz: "nicemleme (quantization)". Bu kural yol haritasının terim kuralıyla aynıdır (`NOTES.md`: "Türkçe (English)").
4. **Birini seç ve üç yere koy.** Başlıkta, ilk paragrafta ve bir ara başlıkta geçsin. İlk paragraf okura "doğru yerdesin" der; arama sonucundaki önizleme de çoğu zaman ilk cümleleri gösterir.
5. **Doldurma yapma.** Terimi her paragrafa sokmak (keyword stuffing) metni bozar ve okunma oranını düşürür. Terim doğal yerlerinde geçer: başlık, giriş, bir ara başlık, belki sonuç.

#### 4. Dizi planlama

Tek yazı bir okur getirir; dizi okuru geri getirir. Yol haritası beş dizi tanımlar: Sıfırdan, Makale Okuyorum, Görü Mühendisliği, Hız Defteri, Saha Notları (`README.md`, "Yazı dizileri"). Dizi üç kurala uyar:

![Dizi yapısı: dokuz yazı iki yönlü bağlı, onuncu yazı özet yazısı ve her yazıya bağlanır](gorsel/k4-sek-03.png)

*Şekil 3. Dizi bir zincir ve bir haritadır: zincir okuru sıradaki yazıya, özet yazısı okuru dizinin tamamına götürür.*

1. **Her yazının tek sorusu.** Yazı bir soruyu yanıtlar ve orada biter. Karpathy'nin makale kuralının yazıdaki karşılığıdır: tek çekirdek katkı; katkılar toplanmaz, ikinci katkı birinciyi sulandırır (Ders 0005, Bölüm 3b). Denetim: soruyu tek cümleyle, tek soru işaretiyle yazabiliyor musun? İki soru varsa iki yazı vardır.
2. **Dizi içi bağlantılar.** "Dizi yazıları birbirine bağlanır: baş kısımda önceki, son kısımda sonraki yazı" (`README.md`). Bağlantı iki yönlüdür: yeni yazıyı yayımlayınca önceki yazının sonuna da bağlantısını eklersin. Yayımlanmamış yazı için "yakında" yaz (`YAZI-PLANI.md`, gezinme).
3. **Her 10 yazıda bir özet yazısı.** "Dizinin haritası ve bağlantıları" (`README.md`). Özet yazısı yeni içerik getirmez; okura dizinin yapısını ve okuma sırasını verir. Yeni okur diziye çoğu zaman ortadan girer; özet onu başa götürür.

Plan bir tablo olarak yazılır: sıra no, tek soru, başlık, arama terimi, önceki, sonraki, özet mi. Kodun 4. bölümü bu üç kuralı denetler. Denetimin hata yakaladığını göstermek için bozuk bir plan da sınar: bir bağlantı kopuk, bir soruda iki "?", özet 9. sırada. Üç hata da yakalanır.

#### 5. Yayınlara (publication) gönderme

Yayın, Medium içinde editörlü bir dergidir. Kendi takipçisi vardır; yayına kabul edilen yazı o takipçilere de ulaşır. Yeni bir yazar için bu, takipçi sayısının sınırını aşmanın en kısa yoludur. Gönderim beş adımdır:

1. **Yayını seç.** Konu ve dil uyuşmalı. Yol haritasının iki örneği: Towards AI (yapay zekâ ve ML odaklı) ve Level Up Coding (programlama odaklı) (`README.md`, yayın kuralları). İkisi de İngilizce yayındır; bu yüzden gönderilen sürüm İngilizce çeviridir (Bölüm 6).
2. **Gönderim kurallarını (submission guidelines) oku.** Her yayının yazar sayfası vardır. Tipik başlıklar: başvuru yolu, yazar olarak ekleme, özgünlük (başka yerde yayımlanmış mı), konu kapsamı, uzunluk, biçim (görsel izni, alt yazı, kod), yapay zekâ kullanımı, editörün düzenleme hakkı, yanıt süresi. İki örnek yayının kuralları aşağıdaki tabloda. Kurallar değişir; her gönderimden önce yayının kendi sayfasını yeniden oku.
3. **Gönderim yolunu izle.** İki yol var. (a) Medium içinden: taslak düzenleyicide üç nokta menüsü → "Submit to publication" → yayını seç → "Send for review". (b) Yayın dışından: e-postayla ya da formla taslak bağlantısını gönderirsin; yayın kabul ederse seni yazar olarak ekler, sonra taslak yayına bağlanır.
4. **Taslağı gönder ve bekle.** Aynı taslağı aynı anda birden çok yayına gönderme; editörün zamanına saygı kurallarda çoğu zaman açıkça istenir.
5. **Sonucu kaydet.** Kabul, ret ve süre CSV'de ya da günlükte durur. Medium'da gönderimin durumunu Stories → Submissions altında izlersin. Reddedilen yazı kendi profilinde yayımlanabilir.

**İki örnek: Towards AI ve Level Up Coding.**

![Tablo](gorsel/k4-tab-02.png)

Kaynak ve tarih: Towards AI sütunu yayının katkı sayfasından (towardsai.com/contribute) 1 Aralık 2026'da okundu. Level Up Coding'in "How to get published on Level Up Coding" yazısı tarihsizdir ve doğrudan erişim engellendi (HTTP 403); sütun bu yazının arama motoru özetinden alındı. Bu yüzden Level Up Coding sütunu kesin kural değildir: göndermeden önce yayının Medium sayfasından doğrula. "Belirtilmemiş" hücresi "kural yok" demek değildir; yalnız okunan kaynakta yoktur.

#### 6. Çift dil: Türkçe yazı, İngilizce çeviri

Yol haritasının kuralı: "Türkçe yaz; en çok okunan yazıyı sonra İngilizceye çevir ve bir yayına gönder" (`README.md`). Neden önce Türkçe? Bu yol haritasının amacı Türkçe bir derin öğrenme kaynağı kurmaktır (`YAZI-PLANI.md`). Neden yalnız en çok okunan? Çeviri emek ister; okur verisi, hangi yazının emeği hak ettiğini söyler. Süreç:

1. **Seçim kuralını önceden yaz.** Örnek: "8. haftanın sonunda, ilk 8 haftada en çok okunma alan Türkçe yazı çevrilir." Ölçüt okunmadır, görüntülenme değil: okunma, yazının gerçekten okunduğunu gösterir. Kodun 2. bölümü bu kuralı uygular.
2. **Çevir, yerelleştir.** Sözcük sözcük çeviri yetmez. İngilizce arama terimi farklıdır (Bölüm 3); başlık yeniden kurulur. Türkçe okura özel açıklamalar (terim parantezleri) kalkar.
3. **Bağla.** İki sürüm birbirine bağlanır: Türkçe yazının başında "English version", İngilizce yazının sonunda "Türkçe sürüm".
4. **Yayına gönder** (Bölüm 5).

**İki okur kitlesinin farkı.**

![Tablo](gorsel/k4-tab-03.png)

Örnek veride bu fark bir varsayım olarak kuruldu: İngilizce sürüm daha çok görüntülenir ama okunma oranı daha düşüktür (rakip çok, okur daha seçici). Gerçek fark kendi sayılarınla ölçülür; bu tablo ölçmeden önceki beklentidir.

#### 7. İstatistik okuma: tanımlar ve tam türetme

**7a. Beş sayı.** Medium yazara her yazı için istatistik sayfası verir. Bu derste beş sayı kullanılır:

- **Görüntülenme (views):** yazının sayfasının açılma sayısı. Bulunmayı ölçer.
- **Okunma (reads):** sayfayı açanlardan yazıyı gerçekten okuyanların sayısı. Medium okunmayı okurun yazıda belirli bir süre kalmasıyla tanımlar; tanım zaman içinde değişti. Güncel tanımı yardım merkezinden oku ve günlüğüne yaz; tanım değişirse eski ve yeni haftaları karşılaştırma.
- **Okunma oranı (read ratio):** okunma / görüntülenme. Başlığın verdiği sözün tutulup tutulmadığını ölçer.
- **Kaydetme (save):** okurun yazıyı bir listeye eklemesi. "Sonra dönerim" demektir; dönmeyi ölçer. Arayüz bu sayıyı göstermiyorsa sütunu boş bırak; uydurma.
- **Yorum (response):** okurun yazdığı yanıt. En güçlü ilişki işaretidir (Bölüm 8).

**7b. Notasyon.** Bir dönemde (ör. bir hafta) *n* satır var; her satır bir (gün, yazı) çiftidir. Satır *i*'de görüntülenme *v*ᵢ > 0, okunma *r*ᵢ, 0 ≤ *r*ᵢ ≤ *v*ᵢ. Satırın oranı *p*ᵢ = *r*ᵢ/*v*ᵢ. Toplamlar *V* = Σᵢ₌₁ⁿ *v*ᵢ, *R* = Σᵢ₌₁ⁿ *r*ᵢ. *K*: dönemdeki toplam kaydetme sayısı.

**7c. Önerme 1: dönemin okunma oranı, satır oranlarının görüntülenmeyle ağırlıklı ortalamasıdır.** Tanım: dönemin okunma oranı *p̂* = *R*/*V* (toplam okunma / toplam görüntülenme). İspat:

![Türetme kartı: 7. İstatistik okuma: tanımlar ve tam türetme](gorsel/k4-tur-01.png)

*Türetme kartı: İstatistik okuma: tanımlar ve tam türetme (adımlar numaralı).*

**7d. Önerme 2: düz ortalama ile fark.** Satır oranlarının düz ortalaması *p̄* = (1/*n*) Σᵢ *p*ᵢ olsun. O zaman

![Formül: \hat p - \bar p = \sum_{i=1}^{n} \left(w_i - \frac{1}{n}\right)\left(p_i - \bar p\right).](gorsel/k4-form-01.png)

![Türetme kartı: 7. İstatistik okuma: tanımlar ve tam türetme](gorsel/k4-tur-02.png)

*Türetme kartı: İstatistik okuma: tanımlar ve tam türetme (adımlar numaralı).*

Sonuç: fark, ağırlık sapması ile oran sapmasının çarpımlarının toplamıdır (ölçeklenmiş bir kovaryans). İki ortalama yalnız şu durumlarda eşittir: bütün *v*ᵢ eşitse ya da bütün *p*ᵢ eşitse ya da sapmalar birbirini götürürse. Medium'da ikisi de olmaz: yayın günü görüntülenme yüksektir ve okunma oranı da farklıdır. Az görüntülenmeli gün (ör. 3 görüntülenme, 0 okunma → oran 0) düz ortalamayı tek başına sarsar. Haftalık oran her zaman *R*/*V* ile hesaplanır.

**7e. Önerme 3: oranın standart hatası.** Model ve varsayımlar:

- (V1) Her görüntülenme *j* = 1, …, *V* bir Bernoulli denemesidir: *Y*ⱼ = 1 okundu, *Y*ⱼ = 0 okunmadı.
- (V2) *P*(*Y*ⱼ = 1) = *θ*, dönem boyunca sabit.
- (V3) Denemeler bağımsızdır.

Tahminci *θ̂* = (1/*V*) Σⱼ *Y*ⱼ = *R*/*V*. Bu Bernoulli dağılımının en büyük olabilirlik tahminidir: *θ̂*ₘₗₑ = *N*₁/(*N*₀ + *N*₁) (PML1, Bölüm 4.2.3, Denklem 4.25); burada *N*₁ = *R*, *N*₀ + *N*₁ = *V*.

![Türetme kartı: 7. İstatistik okuma: tanımlar ve tam türetme](gorsel/k4-tur-03.png)

*Türetme kartı: İstatistik okuma: tanımlar ve tam türetme (adımlar numaralı).*

**7f. Güven aralığı.** Örnekleme dağılımı normal kabul edilirse *θ̂* ≈ 𝒩(*θ*, SÊ²) ve yaklaşık yüzde 100(1 − *α*)'lık aralık

![Formül: I = \left(\hat\theta - z_{\alpha/2}\,\widehat{\mathrm{SE}},\; \hat\theta + z_{\alpha/2}\,\widehat{\mathrm{SE}}\right)](gorsel/k4-form-02.png)

olur (PML1, Bölüm 4.7.4, Denklem 4.227). Yüzde 95 için `z_(α/2) = 1,96`. Bernoulli için bu aralığın adı Wald aralığıdır. Murphy iki uyarı yapar (PML1, Bölüm 4.7.5). Birincisi yorumla ilgilidir: yüzde 95 güven aralığı "gerçek değer yüzde 95 olasılıkla bu aralıkta" demek değildir; aralığı üreten yöntem, tekrarlanan örneklemlerde gerçek değeri yüzde 95 sıklıkla kapsar. İkincisi Wald aralığıyla ilgilidir: Murphy, Wald aralığının büyük *N*'de ve uç olmayan oranda bile kötü davranabileceğini yazar. Bu derste Wald aralığını haftalık okunma oranı için (yüzlerce görüntülenme, oran 0,3-0,5 arası) basit bir yaklaşım olarak kullanırız; kaynak bu kullanımı güvenceye almaz. Daha güvenilir bir seçenek Wilson aralığıdır. Kaydetme oranı gibi küçük oranlarda ve az okunmada aralığı yorumlamayız, yalnız eğilimine bakarız.

**Varsayımların sınırı.** (V1) Aynı kişi yazıyı iki kez açabilir; iki görüntülenme bağımsız değildir. (V2) Yayın günü akıştan gelen okur ile aramadan gelen okur farklı *θ*'ya sahiptir. (V3) Bir yazıyı paylaşan kişi bir grup okur getirir; okurlar birlikte gelir. Üç ihlal de gerçek belirsizliği büyütür. Bu yüzden SÊ belirsizliğin alt sınırı gibi okunur: aralık dışındaki fark "muhtemelen gerçek", aralık içindeki fark "kesin gürültü değil ama kanıt da değil" demektir. Tam test ve bootstrap Ders 0008'dedir.

**7g. Kaydetme ve yorum oranı.** Kaydetme okunmadan sonra gelir; doğru payda okunmadır, görüntülenme değil: kaydetme oranı = 100·*K*/*R* ("100 okunma başına kaydetme"). Payda görüntülenme olursa başlığın etkisi (okunma oranı) ile içeriğin etkisi (kaydetme) karışır. Yorum için de aynı payda kullanılır. Bunlar küçük sayılardır: 92 okunmada 6 kaydetme gibi. Tek haftanın kaydetme oranından karar çıkarma; 4 haftalık toplamlara bak.

**7h. Ne zaman ölçülür?** Bir yazının sayıları zamanla birikir: ilk günler akıştan, sonra aramadan gelir. Bu yüzden iki yazıyı aynı yaşta karşılaştır: 1., 7. ve 30. gün (Ders 0016'nın ölçüm noktaları). 12. haftada yayımlanan yazının toplam görüntülenmesini 1. haftada yayımlananınkiyle karşılaştırmak yanlıştır (Hata 3).

#### 8. Yorumlara yanıt ve okurla ilişki

1. **Hızlı yanıt.** Yorumu 1-2 gün içinde yanıtla. Yorum yazan okur o an yazının içindedir; geç yanıt o anı kaçırır.
2. **Teşekkür + içerik.** Yalnız "teşekkürler" yazma. Soruyu yanıtla, ek bir kaynak ya da kodun ilgili satırını ver.
3. **Hata bildirimi en değerli yorumdur.** Doğrula. Doğruysa yazıyı düzelt, yazının sonuna tarihli bir "düzeltme" notu ekle ve okura teşekkür et. Bu, Hamming'in "açık kapı"sının yazıdaki karşılığıdır (Ders 0005).
4. **Soruyu günlüğe yaz.** Okurun sorusu çoğu zaman bir sonraki yazının tek sorusudur. Ders 0005'teki günlüğe "okur sorusu" diye ekle.
5. **Tartışmada kanıt.** Görüş ayrılığında ölçüm, kaynak ya da kodla yanıt ver. Kaba ya da konu dışı yoruma uzun yanıt verme.

#### 9. Yayın düzeni: haftada bir yazı ve takvim

Kural: "Haftada bir yazı; uzunluk 6-10 dakika okuma" (`README.md`). Düzenli yayın iki şey kazandırır: okur ne zaman yeni yazı geleceğini bilir; sen de her hafta bir ölçüm noktası alırsın. Haftalık iş akışı:

1. **Pazar:** hazır yazıyı yayımla; README'yi güncelle. Önceki yazının sonuna bu yazının bağlantısını ekle (Bölüm 4).
2. **Pazartesi-Cuma:** ders, makale ve kod (README'deki düzen); sıradaki yazının kodunu depoya koy.
3. **Cumartesi:** ölçüm, şekil ve yazı taslağı. İstatistikleri CSV'ye gir; betiği çalıştır; haftalık gözden geçirmeyi günlüğe yaz (Ders 0005).

Bu günler yol haritasının "Haftalık düzen" tablosundan gelir (`README.md`: Cumartesi ölçüm, şekil, yazı taslağı; Pazar yayın). Gün bir seçimdir; önemli olan sabit kalmasıdır. Kodun örnek verisi de yazıları Pazar günü yayımlar; kendi yayın günün farklıysa denetimdeki gün numarasını değiştir.

**Tampon kuralı.** Takvimde en az bir hazır taslak tut. Hastalık ya da yoğun iş haftası takvimi bozmaz. Yayın günü sabittir; kodun 4. bölümü yayın aralıklarının hep 7 gün olduğunu ve günün değişmediğini denetler.

#### 10. Yazı ile GitHub deposunun karşılıklı bağlanması

Kural: "Her yazının kodu GitHub'da ayrı klasörde durur; yazı depoya, depo yazıya bağlanır" (`README.md`).

1. **Ayrı klasör.** Her yazının kodu kendi klasöründe: betik, `requirements.txt` ya da ortam notu, kısa README.
2. **Yazıdan depoya.** Kod bölümünün başında klasörün bağlantısı. Yazı yayımlandığı anki kodu göstermeli: bağlantıyı belirli bir commit'e ya da sürüm etiketine (tag) ver; ana dal (main) değişir.
3. **Depodan yazıya.** Klasörün README'sinin ilk satırında Medium yazısının bağlantısı.
4. **Ölçüm sürümü.** Yazıdaki her ölçüm sayısı donanım ve sürümle yazılır (`YAZI-PLANI.md`, kurallar); aynı bilgi README'de de durur.

Bu bağlantı okuru iki yönde taşır: GitHub'da kodu bulan okur yazıyı okur; yazıyı okuyan okur kodu çalıştırır ve sorun bildirir.

#### 11. Ölçülebilir hedef: tam türetme

"Daha çok okur" bir hedef değildir. Ölçülebilir hedefin beş alanı vardır: metrik, başlangıç değeri, hedef değer, süre, ölçüm penceresi. Örnek: "Türkçe yazıların okunma oranını 3 ayda (12 hafta) ilk 4 haftanın değerinden 0,05 yukarı çıkarmak; ölçüm: hafta 1-4 ile hafta 9-12'nin toplam oranları." Hedefi verilerden önce yaz; sonradan yazılan hedef her sonucu başarı gösterir (Ders 0005'teki önceden yazılmış karar kuralının aynısı).

**11a. Önerme 4: gereken görüntülenme sayısı.** Okunma oranını yarı genişliği en çok *h* olan yüzde 95 aralıkla ölçmek için

![Formül: V \ge \frac{z_{\alpha/2}^2\, \theta(1-\theta)}{h^2}.](gorsel/k4-form-03.png)

![Türetme kartı: 11. Ölçülebilir hedef: tam türetme](gorsel/k4-tur-04.png)

*Türetme kartı: Ölçülebilir hedef: tam türetme (adımlar numaralı).*

Not: Önerme 4 gerçek *θ* ile kurulur; Wald aralığı ise *θ̂* kullanır. Planlamada *θ* yerine önceki dönemin *θ̂*'sı konur; sonuç yaklaşıktır.

*θ* bilinmiyorsa en kötü durum kullanılır: *θ*(1 − *θ*) en büyük değerini *θ* = 1/2'de alır (birinci türev 1 − 2*θ* = 0; ikinci türev −2 < 0, yani maksimum), değeri 1/4'tür. O zaman `V ≥ z_(α/2)^2/(4h^2)`.

**11b. Önerme 5: iki dönemin farkının standart hatası.** Başlangıç dönemi *θ̂*₀ (*V*₀ görüntülenme), son dönem *θ̂*₁ (*V*₁ görüntülenme). İki dönem farklı görüntülenmelerdir; bağımsız kabul edilir (V3).

![Türetme kartı: 11. Ölçülebilir hedef: tam türetme](gorsel/k4-tur-05.png)

*Türetme kartı: Ölçülebilir hedef: tam türetme (adımlar numaralı).*

**11c. Karar.** İki ayrı soru sorulur:

- **Hedefe ulaşıldı mı?** *θ̂*₁ ≥ *θ̂*₀ + 0,05.
- **İyileşme gürültüden ayrılıyor mu?** Farkın yüzde 95 aralığının alt ucu sıfırın üstünde mi: (*θ̂*₁ − *θ̂*₀) − 1,96 SÊfark > 0?

İkisi farklı cevap verebilir. Kodun 6. bölümünde tam bu olur: iyileşme gerçektir, ama hedefe ulaşılmamıştır.

> **Sonuç: yöntem.** Taslak → başlık (yöntem + kazanç) ve alt başlık → kendi şeklinle kapak → en çok 5 etiket → arama terimi başlıkta ve ilk paragrafta → depo bağlantısı (iki yönlü) → yayımla ya da yayına gönder → yorumlara 1-2 günde yanıt → haftalık CSV → *p̂* = *R*/*V*, SÊ = √(*p̂*(1 − *p̂*)/*V*) → önceden yazılmış hedefle karşılaştır → sonraki yazıya iki değişiklik.

### Elle örnek: bir yazının üç günü

Bir yazının yayından sonraki üç günü (örnek veri):

![Tablo](gorsel/k4-tab-04.png)

Üç günde toplam 6 kaydetme var.

![Türetme kartı: ](gorsel/k4-tur-06.png)

*Türetme kartı:  (adımlar numaralı).*

Kodun 1. bölümü bu sayıların hepsini yeniden hesaplar: `0.3500`, `0.3833`, ağırlıklar `[0.5 0.3333 0.1667]`, SE `0.031384`, aralık `[0.3218, 0.4448]`, `6.52` ve `1025`.

### Kod: Medium istatistik betiği

Dosya: `asama-9/kod/0015_medium_istatistik.py`. Çalıştırma: `asama-2\.venv\Scripts\python.exe asama-9\kod\0015_medium_istatistik.py`. Yalnız CPU, birkaç saniye. Tohum sabit (`TOHUM = 0`). Ortam: Python 3.12.10, NumPy 2.5.5, pandas 3.1.2, Matplotlib 3.11.2. Bu ortamda PyTorch yoktur; `tohum_sabitle` bunu yakalar ve `None` döndürür.

**Örnek veri.** Betik CSV'yi kendisi üretir (`cikti/0015_medium_ornek.csv`). Sayılar gerçek bir Medium hesabından gelmez; görüntülenme Poisson, okunma ve kaydetme binom dağılımından çekilir. Kendi verinle kullanırken 2. bölümü atla, `csv_yolu`'nu kendi dosyana çevir. CSV'ye kişisel veri (okur adı, e-posta) girme; yalnız sayılar.

**CSV biçimi (elle girilen tablo).** Her satır bir (gün, yazı) çiftidir:

```
tarih,yazi,dil,goruntulenme,okunma,kaydetme,yorum
2026-01-04,T01,tr,81,39,6,1
2026-01-05,T01,tr,61,19,0,0
```

**Yardımcılar.**

- `tohum_sabitle(tohum)`: Aşama 3, Ders 0030'daki fonksiyon (kısaltılmış: deterministik CUDA dalı bu derste gereksiz). Örnekleme ayrı bir üreteçle yapılır: `rng = np.random.default_rng(TOHUM)`.
- `denetle(ad, kosul)`: bir denetimi "GEÇTİ" ya da "KALDI" diye yazar; sonuç `sonuclar` listesine eklenir ve sonda sayılır.
- `oran_ve_aralik(okunma, goruntulenme)`: Önerme 1 (*R*/*V*), Önerme 3 (SE) ve Bölüm 7f'nin Wald aralığı. `Z = 1.96`.
- `gereken_goruntulenme(p, h)`: Önerme 4; `math.ceil` yukarı yuvarlar.

**Bölümler.**

1. **Elle örnek.** `r / v` NumPy'da eleman eleman böler. `agirlik = v / v.sum()` Önerme 1'in *w*ᵢ'leridir. Eşikler: oranlar 10⁻¹², SE 10⁻⁶, aralık uçları 10⁻⁴ içinde elle hesaba eşit; gereken görüntülenme tam 1025.
2. **Örnek CSV.** 12 Türkçe yazı, her biri bir Pazar (`7 * i` gün; `BASLANGIC` bir Pazar). Her yazının çekimi `A` ve okunma olasılığı `p_oku` var; `p_oku` her yazıda 0,01 artar (yazar gelişiyor varsayımı). T03 arama teriminde tutan yazıdır (`A = 160`). `gunluk_satirlar` her gün için `λ = A(e^(−yaş/3) + 0,08)` ile görüntülenme çeker: ilk terim akıştan gelen ve hızla sönen okur, 0,08 aramadan gelen kalıcı kuyruk. Okunma `binomial(g, p_oku)`: her görüntülenme bir Bernoulli denemesi (V1-V3'ün tam karşılığı). Kaydetme okunmanın 0,06'sı, yorum 0,01'i. Çift dil kuralı (Bölüm 6) burada uygulanır: `idxmax` ilk 8 haftada en çok okunan yazıyı bulur; çevirisi 56. günde, daha büyük çekim (260) ve daha düşük okunma olasılığıyla (0,30) eklenir.
3. **Okuma ve giriş denetimi.** `parse_dates` tarihi zamana çevirir. `giris_hatalari` beş hatayı sayar: eksik değer, negatif sayı, okunma > görüntülenme, kaydetme > okunma, yinelenen (tarih, yazı). Elle girişte en sık hata sütun kaymasıdır; bozuk tabloda bir kayma ve bir yineleme yapay olarak üretilir ve ikisi de yakalanmalıdır.
4. **Yayın düzeni ve dizi.** Her yazının ilk tarihi yayın tarihidir (`groupby(...).min()`). `diff()` ardışık yayınlar arasındaki gün farkıdır; hepsi 7 olmalı. `day_of_week` 6 Pazardır. `plan_denetle` dizi planının üç kuralını sınar: her yazının sorusunda tek "?", önceki/sonraki bağlantılar iki yönlü tutarlı, özet yazısı yalnız 10. sırada. `bozuk_plan` üç kuralı da bilerek bozar (kopuk bağlantı, iki soru, 9. sıradaki özet); denetim üçünü de yakalamalıdır.
5. **Haftalık oran.** `hafta = gün farkı // 7 + 1`. `groupby("hafta")[SAYI].sum()` toplamları alır; oran toplamlardan hesaplanır (Önerme 1). Karşılaştırma için `duz_ort` günlük oranların düz ortalamasıdır; `where(... > 0)` sıfır görüntülenmeli günü sıfıra bölmeden çıkarır.
6. **Hedef.** Hafta 1-4 ve 9-12 toplamları; `hedef = p0 + 0.05`; Önerme 5 ile farkın aralığı; iki karar ayrı yazılır. Ayrıca haftalık oranı ±0,02 ile ölçmek için gereken görüntülenme (Önerme 4) haftalık ortanca görüntülenmeyle karşılaştırılır.
7. **Yazı tablosu ve çift dil.** Yazı ömrü toplamları; çeviri ile asıl yazı aynı 28 günde (hafta 9-12) karşılaştırılır, çünkü yaşları farklıdır (Bölüm 7h).
8. **Şekiller.** `FuncFormatter` eksen sayılarında noktayı virgüle çevirir (görsellerde ondalık virgül kuralı). `fill_between` yüzde 95 bandını çizer.

```
"""Ders 0015: Medium istatistiklerinden haftalık okunma oranı ve kaydetme grafiği.

Bölümler:
1. Elle örnek: üç günlük küçük tablo (ağırlıklı oran, standart hata, güven aralığı)
2. Örnek CSV üretimi (ÖRNEK VERİ: gerçek Medium sayısı değil; kod üretir)
3. CSV okuma ve elle giriş denetimi
4. Yayın düzeni ve dizi planı denetimi
5. Haftalık okunma oranı, kaydetme oranı ve güven aralığı
6. Ölçülebilir hedef: 3 ayda okunma oranı
7. Yazı bazında tablo ve çift dil karşılaştırması
8. Şekiller
Yalnız CPU; tohum sabit; birkaç saniyede biter.
"""
import importlib
import math
import os
import random
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # ekran yok; PNG'ye çiz
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")   # Windows konsolunda Türkçe harfler
CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
TOHUM = 0
Z = 1.96                                   # yüzde 95 için normal dağılım çeyreği


def tohum_sabitle(tohum):
    """Aşama 3, Ders 0030'daki fonksiyonun kısaltılmış sürümü (deterministik CUDA dalı yok)."""
    os.environ["PYTHONHASHSEED"] = str(tohum)
    random.seed(tohum)
    np.random.seed(tohum)
    try:
        torch = importlib.import_module("torch")
    except ImportError:
        return None                        # bu ortamda torch yok: burada biter
    torch.manual_seed(tohum)
    torch.cuda.manual_seed_all(tohum)
    return torch


def denetle(ad, kosul):
    print(f"  [{'GEÇTİ' if kosul else 'KALDI'}] {ad}")
    return bool(kosul)


def oran_ve_aralik(okunma, goruntulenme):
    """Toplam okunma / toplam görüntülenme, standart hata ve yüzde 95 Wald aralığı."""
    p = okunma / goruntulenme
    se = math.sqrt(p * (1 - p) / goruntulenme)
    return p, se, p - Z * se, p + Z * se


def gereken_goruntulenme(p, h):
    """Yarı genişliği en çok h olan aralık için n >= z^2 p (1-p) / h^2."""
    return math.ceil(Z**2 * p * (1 - p) / h**2)


tohum_sabitle(TOHUM)
rng = np.random.default_rng(TOHUM)
sonuclar = []

# ---------------------------------------------------------------- 1
print("=== 1. Elle örnek: bir yazının üç günü ===")
v = np.array([120, 80, 40])                # görüntülenme
r = np.array([54, 28, 10])                 # okunma
k = 6                                      # üç günde toplam kaydetme
gunluk = r / v
print("günlük oranlar:", gunluk)
ort_gunluk = gunluk.mean()
p, se, alt, ust = oran_ve_aralik(r.sum(), v.sum())
agirlik = v / v.sum()
print(f"günlük oranların düz ortalaması = {ort_gunluk:.4f}")
print(f"toplam oran = {r.sum()}/{v.sum()} = {p:.4f}")
print(f"ağırlıklar = {np.round(agirlik, 4)}; ağırlıklı ortalama = {(agirlik * gunluk).sum():.4f}")
print(f"SE = {se:.6f}; yüzde 95 aralık = [{alt:.4f}, {ust:.4f}]")
print(f"kaydetme / 100 okunma = {100 * k / r.sum():.2f}")
n_gerek = gereken_goruntulenme(0.40, 0.03)
print(f"p=0.40, h=0.03 için gereken görüntülenme = {n_gerek}")
sonuclar.append(denetle("toplam oran 92/240 = 0.3833", abs(p - 92 / 240) < 1e-12))
sonuclar.append(denetle("ağırlıklı ortalama = toplam oran", abs((agirlik * gunluk).sum() - p) < 1e-12))
sonuclar.append(denetle("düz ortalama 0.35 toplam orandan farklı", abs(ort_gunluk - 0.35) < 1e-12 and abs(ort_gunluk - p) > 0.03))
sonuclar.append(denetle("SE 0.031384 (elle hesap, 1e-6)", abs(se - 0.031384) < 1e-6))
sonuclar.append(denetle("aralık [0.3218, 0.4448] (elle hesap, 1e-4)", abs(alt - 0.3218) < 1e-4 and abs(ust - 0.4448) < 1e-4))
sonuclar.append(denetle("gereken görüntülenme 1025", n_gerek == 1025))

# ---------------------------------------------------------------- 2
print("\n=== 2. Örnek CSV üretimi (ÖRNEK VERİ, gerçek değil) ===")
BASLANGIC = pd.Timestamp("2026-01-04")     # Pazar (README haftalık düzeni); örnek tarih
GUN = 84                                   # 12 hafta
yazilar = []                               # (kimlik, dil, yayın günü, çekim A, okunma olasılığı)
for i in range(12):                        # haftada bir Türkçe yazı, Pazar
    A = rng.uniform(40, 90)                # yazının ilk gün çekimi (görüntülenme ölçeği)
    p_oku = 0.33 + 0.01 * i + rng.normal(0, 0.015)   # yazdıkça okunma oranı artıyor (varsayım)
    yazilar.append((f"T{i + 1:02d}", "tr", 7 * i, A, p_oku))
yazilar[2] = ("T03", "tr", 14, 160.0, yazilar[2][4])  # bir yazı arama teriminde tutar (varsayım)


def gunluk_satirlar(kimlik, dil, yayin, A, p_oku):
    satirlar = []
    for gun in range(yayin, GUN):
        yas = gun - yayin
        lam = A * (math.exp(-yas / 3) + 0.08)   # ilk günler akış, sonra arama kuyruğu
        g = int(rng.poisson(lam))
        o = int(rng.binomial(g, p_oku))
        kay = int(rng.binomial(o, 0.06))
        yor = int(rng.binomial(o, 0.01))
        tarih = (BASLANGIC + pd.Timedelta(days=gun)).date().isoformat()
        satirlar.append((tarih, kimlik, dil, g, o, kay, yor))
    return satirlar


satir = []
for y in yazilar:
    satir += gunluk_satirlar(*y)
tr = pd.DataFrame(satir, columns=["tarih", "yazi", "dil", "goruntulenme", "okunma", "kaydetme", "yorum"])
# çift dil kuralı: 8. haftanın sonunda en çok okunan Türkçe yazı İngilizceye çevrilir
ilk8 = tr[tr["tarih"] < (BASLANGIC + pd.Timedelta(days=56)).date().isoformat()]
en_cok = ilk8.groupby("yazi")["okunma"].sum().idxmax()
print(f"ilk 8 haftada en çok okunan Türkçe yazı: {en_cok}")
satir += gunluk_satirlar(f"E-{en_cok}", "en", 56, 260.0, 0.30)   # daha büyük ama daha seçici kitle (varsayım)
ham = pd.DataFrame(satir, columns=tr.columns).sort_values(["tarih", "yazi"])
csv_yolu = CIKTI / "0015_medium_ornek.csv"
ham.to_csv(csv_yolu, index=False)
print(f"yazıldı: {csv_yolu.name}, {len(ham)} satır")

# ---------------------------------------------------------------- 3
print("\n=== 3. CSV okuma ve elle giriş denetimi ===")
df = pd.read_csv(csv_yolu, parse_dates=["tarih"])
print(df.head(3).to_string(index=False))
SAYI = ["goruntulenme", "okunma", "kaydetme", "yorum"]


def giris_hatalari(d):
    """Elle girilen tabloda mantık hatalarını sayar."""
    return {
        "eksik değer": int(d[SAYI].isna().sum().sum()),
        "negatif": int((d[SAYI] < 0).sum().sum()),
        "okunma > görüntülenme": int((d["okunma"] > d["goruntulenme"]).sum()),
        "kaydetme > okunma": int((d["kaydetme"] > d["okunma"]).sum()),
        "yinelenen (tarih, yazı)": int(d.duplicated(["tarih", "yazi"]).sum()),
    }


hata = giris_hatalari(df)
print("örnek CSV:", hata)
sonuclar.append(denetle("örnek CSV'de giriş hatası 0", sum(hata.values()) == 0))
bozuk = pd.concat([df.head(2), df.head(1)], ignore_index=True)
bozuk.loc[1, "okunma"] = bozuk.loc[1, "goruntulenme"] + 5   # sütun kayması gibi bir yazım hatası
hata_b = giris_hatalari(bozuk)
print("bozuk tablo:", hata_b)
sonuclar.append(denetle("bozuk tabloda 1 kayma + 1 yineleme yakalandı",
                        hata_b["okunma > görüntülenme"] == 1 and hata_b["yinelenen (tarih, yazı)"] == 1))

# ---------------------------------------------------------------- 4
print("\n=== 4. Yayın düzeni ve dizi planı ===")
yayin = df.groupby("yazi")["tarih"].min().sort_values()
tr_yayin = yayin[[y.startswith("T") for y in yayin.index]]
araliklar = tr_yayin.diff().dropna().dt.days.to_numpy()
print("Türkçe yayın aralıkları (gün):", araliklar.tolist())
sonuclar.append(denetle("haftada bir yazı: bütün aralıklar 7 gün", (araliklar == 7).all()))
sonuclar.append(denetle("yayın günü hep aynı (Pazar)", set(tr_yayin.dt.day_of_week) == {6}))
plan = [{"no": i, "soru": f"Soru {i}?", "ozet": i % 10 == 0} for i in range(1, 13)]
plan[9]["soru"] = "Dizinin ilk 9 yazısı nasıl bağlanır?"      # 10. yazı özet yazısıdır
for i, y in enumerate(plan):                                   # dizi içi bağlantılar
    y["onceki"] = plan[i - 1]["no"] if i > 0 else None
    y["sonraki"] = plan[i + 1]["no"] if i + 1 < len(plan) else None


def plan_denetle(plan):
    """Üç dizi kuralı: tek soru, iki yönlü bağlantı, özet yalnız 10. sırada."""
    tek_soru = all(y["soru"].count("?") == 1 for y in plan)
    baglanti = all(plan[i]["sonraki"] == plan[i + 1]["no"] and plan[i + 1]["onceki"] == plan[i]["no"]
                   for i in range(len(plan) - 1))
    ozet_yerleri = [y["no"] for y in plan if y["ozet"]]
    return tek_soru, baglanti, ozet_yerleri


tek_soru, baglanti, ozet_yerleri = plan_denetle(plan)
print(f"özet yazısı sırası: {ozet_yerleri}")
sonuclar.append(denetle("her yazıda tek soru, bağlantılar iki yönlü, 10. yazı özet",
                        tek_soru and baglanti and ozet_yerleri == [10]))
bozuk_plan = [dict(y) for y in plan]
bozuk_plan[4]["sonraki"] = None                                # 5 → 6 bağlantısı koptu
bozuk_plan[6]["soru"] = "Neden yavaş? Nasıl hızlanır?"         # iki soru
bozuk_plan[9]["ozet"], bozuk_plan[8]["ozet"] = False, True     # özet 9. sıraya kaydı
tek_soru_b, baglanti_b, ozet_b = plan_denetle(bozuk_plan)
print(f"bozuk plan: tek soru {tek_soru_b}, bağlantı {baglanti_b}, özet sırası {ozet_b}")
sonuclar.append(denetle("bozuk planda üç hata yakalandı",
                        not tek_soru_b and not baglanti_b and ozet_b != [10]))

# ---------------------------------------------------------------- 5
print("\n=== 5. Haftalık okunma oranı ve kaydetme ===")
d_tr = df[df["dil"] == "tr"].copy()
d_tr["hafta"] = (d_tr["tarih"] - BASLANGIC).dt.days // 7 + 1
h = d_tr.groupby("hafta")[SAYI].sum()
h["oran"] = h["okunma"] / h["goruntulenme"]
h["se"] = np.sqrt(h["oran"] * (1 - h["oran"]) / h["goruntulenme"])
h["alt"] = h["oran"] - Z * h["se"]
h["ust"] = h["oran"] + Z * h["se"]
h["kay100"] = 100 * h["kaydetme"] / h["okunma"]
d_tr["gunluk_oran"] = d_tr["okunma"] / d_tr["goruntulenme"].where(d_tr["goruntulenme"] > 0)
h["duz_ort"] = d_tr.groupby("hafta")["gunluk_oran"].mean()
pd.set_option("display.width", 120)
print(h[["goruntulenme", "okunma", "kaydetme", "yorum", "oran", "alt", "ust", "kay100", "duz_ort"]]
      .round(4).to_string())
h1 = d_tr[d_tr["hafta"] == 1]
sonuclar.append(denetle("hafta 1 oranı = toplam okunma / toplam görüntülenme",
                        abs(h.loc[1, "oran"] - h1["okunma"].sum() / h1["goruntulenme"].sum()) < 1e-12))
sonuclar.append(denetle("12 hafta, her hafta görüntülenme > 0", len(h) == 12 and (h["goruntulenme"] > 0).all()))
fark = (h["duz_ort"] - h["oran"]).abs().max()
print(f"düz ortalama ile toplam oran arasındaki en büyük fark = {fark:.4f}")

# ---------------------------------------------------------------- 6
print("\n=== 6. Ölçülebilir hedef: 12 haftada okunma oranı ===")
bas = h.loc[1:4, ["okunma", "goruntulenme"]].sum()
son = h.loc[9:12, ["okunma", "goruntulenme"]].sum()
p0, se0, _, _ = oran_ve_aralik(bas["okunma"], bas["goruntulenme"])
p1, se1, _, _ = oran_ve_aralik(son["okunma"], son["goruntulenme"])
hedef = p0 + 0.05                          # hedef: ilk 4 haftaya göre +5 puan
fark_se = math.sqrt(se0**2 + se1**2)
fark_alt, fark_ust = (p1 - p0) - Z * fark_se, (p1 - p0) + Z * fark_se
print(f"hafta 1-4: {int(bas['okunma'])}/{int(bas['goruntulenme'])} = {p0:.4f}")
print(f"hafta 9-12: {int(son['okunma'])}/{int(son['goruntulenme'])} = {p1:.4f}")
print(f"hedef = {hedef:.4f}; fark = {p1 - p0:.4f}; farkın yüzde 95 aralığı = [{fark_alt:.4f}, {fark_ust:.4f}]")
print(f"hedefe ulaşıldı mı: {'evet' if p1 >= hedef else 'hayır'}; "
      f"iyileşme gürültüden ayrılıyor mu: {'evet' if fark_alt > 0 else 'hayır'}")
n_hafta = gereken_goruntulenme(p0, 0.02)
print(f"haftalık oranı ±0.02 ile ölçmek için gereken görüntülenme = {n_hafta}; "
      f"haftalık ortanca görüntülenme = {h['goruntulenme'].median():.0f}")
sonuclar.append(denetle("farkın SE'si = sqrt(se0^2 + se1^2)", abs(fark_se - math.hypot(se0, se1)) < 1e-15))

# ---------------------------------------------------------------- 7
print("\n=== 7. Yazı bazında tablo ve çift dil ===")
y = df.groupby(["yazi", "dil"])[SAYI].sum().reset_index()
y["oran"] = y["okunma"] / y["goruntulenme"]
y["kay100"] = 100 * y["kaydetme"] / y["okunma"]
print(y.sort_values("okunma", ascending=False).head(5).round(4).to_string(index=False))
asil = y[y["yazi"] == en_cok].iloc[0]
cev = y[y["yazi"] == f"E-{en_cok}"].iloc[0]
asil_son = df[(df["yazi"] == en_cok) & (df["tarih"] >= BASLANGIC + pd.Timedelta(days=56))][SAYI].sum()
print(f"aynı 28 gün: {en_cok} (tr) görüntülenme {int(asil_son['goruntulenme'])}, "
      f"okunma oranı {asil_son['okunma'] / asil_son['goruntulenme']:.4f}; "
      f"E-{en_cok} (en) görüntülenme {int(cev['goruntulenme'])}, okunma oranı {cev['oran']:.4f}")
sonuclar.append(denetle("çevrilen yazı ilk 8 haftanın en çok okunanı", en_cok == "T03"))

# ---------------------------------------------------------------- 8
print("\n=== 8. Şekiller ===")
virgul = FuncFormatter(lambda x, _: f"{x:g}".replace(".", ","))
fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 6.4), sharex=True, dpi=175)   # 8 inç × 175 dpi = 1400 piksel
a1.fill_between(h.index, h["alt"], h["ust"], color="#1f5fbf", alpha=0.18, label="yüzde 95 aralık")
a1.plot(h.index, h["oran"], "o-", color="#1f5fbf", label="toplam okunma / toplam görüntülenme")
a1.plot(h.index, h["duz_ort"], "x--", color="#c2571a", lw=1, label="günlük oranların düz ortalaması")
a1.axhline(p0, color="gray", lw=1, ls=":", label="başlangıç (hafta 1-4)")
a1.axhline(hedef, color="#1a7f37", lw=1.2, ls="--", label="hedef (+0,05)")
a1.set_ylabel("okunma oranı")
a1.yaxis.set_major_formatter(virgul)
a1.legend(fontsize=7.5, loc="lower right")
a1.set_title("Örnek veri: Türkçe yazıların haftalık okunma oranı")
a2.bar(h.index, h["kay100"], color="#1a7f37", alpha=0.8)
a2.set_ylabel("kaydetme / 100 okunma")
a2.set_xlabel("hafta")
a2.set_xticks(h.index)
a2.yaxis.set_major_formatter(virgul)
fig.tight_layout()
fig.savefig(CIKTI / "0015_haftalik_oran.png")
plt.close(fig)

ys = y.sort_values("yazi")
fig, ax = plt.subplots(figsize=(8, 3.6), dpi=175)
renk = ["#c2571a" if d == "en" else "#1f5fbf" for d in ys["dil"]]
ax.bar(ys["yazi"], ys["oran"], color=renk)
for xi, (o, g) in enumerate(zip(ys["oran"], ys["goruntulenme"])):
    ax.text(xi, o + 0.01, f"{g}", ha="center", fontsize=7)
ax.set_ylim(0, ys["oran"].max() * 1.12)
ax.set_ylabel("okunma oranı (yazı ömrü)")
ax.yaxis.set_major_formatter(virgul)
ax.set_title("Örnek veri: yazı bazında okunma oranı (sayı: toplam görüntülenme; turuncu: İngilizce)")
ax.title.set_fontsize(9)
plt.setp(ax.get_xticklabels(), rotation=45, fontsize=8)
fig.tight_layout()
fig.savefig(CIKTI / "0015_yazi_oranlari.png")
plt.close(fig)
print("şekiller: 0015_haftalik_oran.png, 0015_yazi_oranlari.png")

print(f"\nSONUÇ: {sum(sonuclar)} / {len(sonuclar)} denetim geçti")
```

Çıktı (son çalıştırma):

```
=== 1. Elle örnek: bir yazının üç günü ===
günlük oranlar: [0.45 0.35 0.25]
günlük oranların düz ortalaması = 0.3500
toplam oran = 92/240 = 0.3833
ağırlıklar = [0.5    0.3333 0.1667]; ağırlıklı ortalama = 0.3833
SE = 0.031384; yüzde 95 aralık = [0.3218, 0.4448]
kaydetme / 100 okunma = 6.52
p=0.40, h=0.03 için gereken görüntülenme = 1025
  [GEÇTİ] toplam oran 92/240 = 0.3833
  [GEÇTİ] ağırlıklı ortalama = toplam oran
  [GEÇTİ] düz ortalama 0.35 toplam orandan farklı
  [GEÇTİ] SE 0.031384 (elle hesap, 1e-6)
  [GEÇTİ] aralık [0.3218, 0.4448] (elle hesap, 1e-4)
  [GEÇTİ] gereken görüntülenme 1025

=== 2. Örnek CSV üretimi (ÖRNEK VERİ, gerçek değil) ===
ilk 8 haftada en çok okunan Türkçe yazı: T03
yazıldı: 0015_medium_ornek.csv, 574 satır

=== 3. CSV okuma ve elle giriş denetimi ===
     tarih yazi dil  goruntulenme  okunma  kaydetme  yorum
2026-01-04  T01  tr            81      39         6      1
2026-01-05  T01  tr            61      19         0      0
2026-01-06  T01  tr            43      14         2      1
örnek CSV: {'eksik değer': 0, 'negatif': 0, 'okunma > görüntülenme': 0, 'kaydetme > okunma': 0, 'yinelenen (tarih, yazı)': 0}
  [GEÇTİ] örnek CSV'de giriş hatası 0
bozuk tablo: {'eksik değer': 0, 'negatif': 0, 'okunma > görüntülenme': 1, 'kaydetme > okunma': 0, 'yinelenen (tarih, yazı)': 1}
  [GEÇTİ] bozuk tabloda 1 kayma + 1 yineleme yakalandı

=== 4. Yayın düzeni ve dizi planı ===
Türkçe yayın aralıkları (gün): [7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7]
  [GEÇTİ] haftada bir yazı: bütün aralıklar 7 gün
  [GEÇTİ] yayın günü hep aynı (Pazar)
özet yazısı sırası: [10]
  [GEÇTİ] her yazıda tek soru, bağlantılar iki yönlü, 10. yazı özet
bozuk plan: tek soru False, bağlantı False, özet sırası [9]
  [GEÇTİ] bozuk planda üç hata yakalandı

=== 5. Haftalık okunma oranı ve kaydetme ===
       goruntulenme  okunma  kaydetme  yorum    oran     alt     ust   kay100  duz_ort
hafta                                                                                 
1               275      97        11      2  0.3527  0.2963  0.4092  11.3402   0.3196
2               213      64         4      0  0.3005  0.2389  0.3620   6.2500   0.2930
3               664     235        18      8  0.3539  0.3175  0.3903   7.6596   0.3299
4               511     192        12      4  0.3757  0.3337  0.4177   6.2500   0.3292
5               406     145         9      5  0.3571  0.3105  0.4038   6.2069   0.3689
6               548     216        10      0  0.3942  0.3532  0.4351   4.6296   0.3865
7               658     247        10      3  0.3754  0.3384  0.4124   4.0486   0.3586
8               613     219         9      1  0.3573  0.3193  0.3952   4.1096   0.3735
9               691     254        12      2  0.3676  0.3316  0.4035   4.7244   0.3328
10              623     242        19      1  0.3884  0.3502  0.4267   7.8512   0.3495
11              628     257        17      4  0.4092  0.3708  0.4477   6.6148   0.3604
12              783     333        17      4  0.4253  0.3907  0.4599   5.1051   0.3908
  [GEÇTİ] hafta 1 oranı = toplam okunma / toplam görüntülenme
  [GEÇTİ] 12 hafta, her hafta görüntülenme > 0
düz ortalama ile toplam oran arasındaki en büyük fark = 0.0489

=== 6. Ölçülebilir hedef: 12 haftada okunma oranı ===
hafta 1-4: 588/1663 = 0.3536
hafta 9-12: 1086/2725 = 0.3985
hedef = 0.4036; fark = 0.0450; farkın yüzde 95 aralığı = [0.0155, 0.0744]
hedefe ulaşıldı mı: hayır; iyileşme gürültüden ayrılıyor mu: evet
haftalık oranı ±0.02 ile ölçmek için gereken görüntülenme = 2196; haftalık ortanca görüntülenme = 618
  [GEÇTİ] farkın SE'si = sqrt(se0^2 + se1^2)

=== 7. Yazı bazında tablo ve çift dil ===
 yazi dil  goruntulenme  okunma  kaydetme  yorum   oran  kay100
  T03  tr          1425     537        34     13 0.3768  6.3315
E-T03  en          1490     451        35      5 0.3027  7.7605
  T01  tr           767     263        22      3 0.3429  8.3650
  T06  tr           618     254        12      2 0.4110  4.7244
  T04  tr           565     217        10      2 0.3841  4.6083
aynı 28 gün: T03 (tr) görüntülenme 354, okunma oranı 0.3870; E-T03 (en) görüntülenme 1490, okunma oranı 0.3027
  [GEÇTİ] çevrilen yazı ilk 8 haftanın en çok okunanı

=== 8. Şekiller ===
şekiller: 0015_haftalik_oran.png, 0015_yazi_oranlari.png

SONUÇ: 16 / 16 denetim geçti
```

**Okuma.**

- 16 denetimin hepsi geçti. Elle örneğin her sayısı (0,35; 0,3833; 0,031384; [0,3218; 0,4448]; 6,52; 1025) çıktıda aynıdır.
- Düz ortalama ile toplam oran arasındaki fark bir haftada 0,0489'a çıkıyor (hafta 11: doğru oran 0,4092, düz ortalama 0,3604). Bu, hedefin neredeyse tamamı (0,05) büyüklüğünde bir hatadır: yanlış ortalama tek başına hedefi "ulaşılmış" ya da "ulaşılmamış" gösterebilir.
- Haftalık aralıklar geniştir (hafta 2: [0,2389; 0,3620]). Ardışık iki haftanın farkı çoğu zaman aralığın içinde kalır; tek haftalık iniş çıkış karar gerektirmez.
- Hedef: hafta 1-4'te 588/1663 = 0,3536; hafta 9-12'de 1086/2725 = 0,3985. Fark 0,0450, aralığı [0,0155; 0,0744]. Alt uç sıfırın üstünde: iyileşme gürültüden ayrılıyor. Ama 0,3985 < 0,4036: hedefe ulaşılmadı. İki soru ayrı cevap verdi (Bölüm 11c).
- Haftalık oranı ±0,02 ile ölçmek için 2196 görüntülenme gerekir; örnek verinin haftalık ortancası 618'dir. Sonuç: bu ölçekte haftalık değil 4 haftalık pencereyle karar verilir.
- Çift dil: aynı 28 günde İngilizce sürüm 1490, Türkçe asıl 354 görüntülenme aldı; okunma oranı İngilizcede 0,3027, Türkçede 0,3870. Bu fark örnek verinin varsayımından gelir (Bölüm 6); kendi verinde ölçülür.
- Kaydetme oranı haftadan haftaya 4 ile 11 arasında oynuyor; hafta 1'deki 11,34 yalnız 97 okunmadan gelir. Küçük sayıda tek hafta yorumlanmaz (Bölüm 7g).

![Örnek veride Türkçe yazıların haftalık okunma oranı, yüzde 95 bandı, başlangıç ve hedef çizgileri; altta 100 okunma başına kaydetme](gorsel/k4-sek-04.png)

*Şekil 4. Örnek veride okunma oranı 12 haftada 0,35'ten 0,40'a yaklaştı ama +0,05 hedef çizgisini 4 haftalık toplamda geçemedi; günlük oranların düz ortalaması (turuncu) doğru oranın çoğu hafta altında kalıyor.*

![Örnek veride yazı bazında okunma oranı; İngilizce çeviri turuncu, sayılar toplam görüntülenme](gorsel/k4-sek-05.png)

*Şekil 5. Örnek veride İngilizce çeviri en çok görüntülenen yazı oldu ama okunma oranı en düşüklerden; geç yayımlanan yazıların görüntülenmesi az, çünkü yaşları küçük.*

### Sık yapılan hatalar

**Hata 1: Günlük oranların düz ortalamasını almak.** Belirti: istatistik sayfasından her günün oranını yazıp ortalamasını alırsın; sonuç haftadan haftaya anlamsız zıplar. Neden: 3 görüntülenmeli bir gün 300 görüntülenmeli günle aynı ağırlığı alır (Önerme 2). Örnek veride fark bir haftada 0,0489'du: hedefin kendisi kadar. Düzeltme: toplam okunma / toplam görüntülenme.

**Hata 2: Görüntülenmeyi başarı ölçütü yapmak.** Belirti: abartılı başlıkla görüntülenme artar, okunma oranı ve kaydetme düşer; takipçi gelmez. Neden: görüntülenme yalnız bulunmayı ölçer (Şekil 1). Düzeltme: hedefi okunma oranı ya da 100 okunma başına kaydetme üzerine kur; görüntülenmeyi yalnız payda olarak kullan.

**Hata 3: Farklı yaştaki yazıları karşılaştırmak.** Belirti: "son yazılarım daha az okunuyor" sonucu. Neden: 12. haftanın yazısı 7 gün, 1. haftanınki 84 gün birikti (Şekil 5). Düzeltme: 1., 7. ve 30. gün değerlerini karşılaştır; çeviri gibi geç eklenen sürümü asıl yazıyla aynı takvim penceresinde karşılaştır (kodun 7. bölümü).

**Hata 4: Küçük örnekte karar vermek.** Belirti: bir hafta oran 0,30'a düşer (örnek veride hafta 2), başlık stilini değiştirirsin; sonraki hafta oran kendiliğinden 0,35'e döner (hafta 3). Neden: 213 görüntülenmede aralık ±0,06'dır (hafta 2). Düzeltme: Önerme 4 ile gereken görüntülenmeyi hesapla; erişmiyorsan 4 haftalık pencere kullan.

**Hata 5: Hedefi sonuç gelince yazmak.** Belirti: her sonuç "başarı" görünür. Neden: hedef verilere bakılarak seçildi. Düzeltme: beş alanlı hedefi (metrik, başlangıç, hedef, süre, pencere) ilk haftadan önce günlüğe yaz; "hedefe ulaşıldı mı" ve "gürültüden ayrılıyor mu" sorularını ayrı yanıtla.

**Hata 6: Beş etiketi de geniş seçmek.** Belirti: yazı genel etiketlerde binlerce yazının arasında kaybolur. Neden: geniş etiketin rakibi çoktur. Düzeltme: sabit etiketlerin yanında en az bir dar konu etiketi (yöntem ya da görev adı) kullan.

**Hata 7: Depo bağlantısını ana dala vermek.** Belirti: bir yıl sonra yazıdaki kod depodakiyle uyuşmaz; okur hata bildirir. Neden: ana dal değişti. Düzeltme: yazıdan belirli bir commit'e ya da sürüm etiketine bağlan (Bölüm 10).

**Hata 8: CSV'ye ya da yazıya kişisel veri koymak.** Belirti: yorum yapan okurların adları ya da şirket içi sayılar tabloda ya da yazıda durur. Düzeltme: CSV'de yalnız toplam sayılar; yazıda şirket verisi yerine örnek veri ya da oran (`asama-9/kaynaklar/ortak.md`, kurallar).

### Kendini sına

Beş soru. Bir seçeneğe tıkla; açıklama açılır. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Bir haftada üç günün görüntülenmesi 300, 50, 10; okunması 120, 10, 5. Haftalık okunma oranı hangisidir?

a) (0,40 + 0,20 + 0,50)/3 = 0,3667

b) 135/360 = 0,375

c) en yüksek günlük oran: 0,50

d) ortanca günlük oran: 0,40

**Soru 2.** Medium bir yazıya en çok kaç etiket verir?

a) 3

b) 10

c) 5

d) Sınır yok

**Soru 3.** Bir hafta 200 görüntülenme ve 50 okunma var. Okunma oranının standart hatası yaklaşık kaçtır?

a) 0,25

b) 0,0009

c) 0,0600

d) 0,0306

**Soru 4.** Hangisi "yöntem adı + okurun kazancı" kuralına uyar?

a) Kalman Filtresini NumPy ile Yazmak: Takipte Kutu Titremesi Nasıl Azalır

b) Takip Üzerine Düşüncelerim

c) İnanılmaz Bir Hızlanma!

d) Hız Defteri, Bölüm 7

**Soru 5.** Okunma oranın yaklaşık 0,35. Haftalık oranı ±0,02 yarı genişlikli yüzde 95 aralıkla ölçmek için en az kaç görüntülenme gerekir?

a) 547

b) 1115

c) 2185

d) 8740

### Kendin yap

1. **Kendi CSV'n.** Medium'daki yazılarının (ya da henüz yazın yoksa ilk yazının) istatistiklerini 4 hafta boyunca her Cumartesi CSV'ye gir. Betikte 2. bölümü atla, `csv_yolu`'nu kendi dosyana çevir, `BASLANGIC`'ı ilk yayın gününe ayarla (örnekte Pazar). Haftalık oranı, aralığı ve 4 haftalık toplam oranı hesapla. Gereken görüntülenmeye (Önerme 4) ulaşıyor musun? **Cevap:**  Adımlar: (1) Sütunları aynı adla tut (`tarih,yazi,dil,goruntulenme,okunma,kaydetme,yorum`); arayüz kaydetmeyi göstermiyorsa sütunu boş bırak ve 5. bölümdeki `kay100` satırını çıkar. (2) `giris_hatalari` sıfır döndürmeden devam etme; en sık hata sütun kaymasıdır (okunma > görüntülenme). (3) Yeni bir yazarın haftalık görüntülenmesi çoğu zaman birkaç yüzdür; *θ* ≈ 0,35 ve *h* = 0,05 için 3,8416·0,2275/0,0025 = 349,6, yani 350 görüntülenme gerekir. Bunun altındaysan tek hafta yorumlama; 4 haftalık toplamı kullan. (4) Kişisel veri girme: okur adı, e-posta ya da şirket sayısı yok.
2. **İki haftanın karşılaştırması.** Hafta A: 300 görüntülenme, 105 okunma. Hafta B: 500 görüntülenme, 200 okunma. (a) Her haftanın oranı ve SE'si nedir? (b) Farkın yüzde 95 aralığı nedir? İyileşme gürültüden ayrılıyor mu? (c) İki haftanın birleşik oranı ile iki haftalık oranın düz ortalaması nedir? **Cevap:**  (a) `p̂_A = 105/300 = 0,35`; `SE_A = √(0,35·0,65/300) = √(0,000758333) = 0,027538`. `p̂_B = 200/500 = 0,40`; `SE_B = √(0,24/500) = √(0,00048) = 0,021909`. (b) Fark 0,05. `SE_(fark) = √(0,000758333 + 0,00048) = √(0,001238333) = 0,035190` (Önerme 5). 1,96·0,035190 = 0,068972. Aralık [−0,0190; 0,1190]. Sıfırı içeriyor: iki haftalık veriyle iyileşme gürültüden ayrılmıyor. (c) Birleşik: 305/800 = 0,38125. Düz ortalama: (0,35 + 0,40)/2 = 0,375. Fark 0,00625; B haftası daha çok görüntülendiği ve oranı daha yüksek olduğu için birleşik oran düz ortalamanın üstündedir (Önerme 2). Betikte `oran_ve_aralik(105, 300)` ve `oran_ve_aralik(200, 500)` aynı sayıları verir.
3. **Dizi planı ve Medium yazısı.** "Hız Defteri" dizisi için 10 yazılık bir plan yaz: her satırda sıra no, tek soru, başlık (yöntem + kazanç), arama terimi, önceki, sonraki. 10. yazı özet yazısı olsun. Sonra bu dersi şu başlıkla bir Medium yazısına dönüştür: "Medium'da Dizi Planlamak: Her Yazının Tek Sorusu". Planı kodun 4. bölümündeki `plan` listesine yazıp denetle. **Cevap:**  Örnek ilk üç satır (Aşama 8 başlıklarından): (1) Soru: "PTQ ile QAT arasındaki doğruluk farkı ne kadar?" Başlık: "Nicemleme ile Modeli Küçültmek: PTQ ile QAT Arasındaki Doğruluk Farkı". Arama terimi: "PTQ QAT doğruluk farkı". Önceki: -; sonraki: 2. (2) Soru: "Gecikme bütçesine göre budama mı damıtma mı?" Başlık: "Budama mı, Damıtma mı? Gecikme Bütçesine Göre Seçim". Arama terimi: "budama damıtma karşılaştırma (pruning distillation)". (3) Soru: "ONNX'ten TensorRT'ye dönüşümde hangi operatörler kırılır?" Başlık: "ONNX'ten TensorRT Motoruna: Dönüşümde Kırılan Operatörler". ... (10) Soru: "Hız Defteri'nin ilk 9 yazısı hangi sırayla okunur?" Özet yazısı. Denetim: `plan`'da her sorunun tek "?" içerdiğini, bağlantıların iki yönlü olduğunu ve `ozet_yerleri == [10]` olduğunu gör. Yazıda Şekil 3 (dizi yapısı) ve Şekil 4 (haftalık oran) kullanılabilir; sayıların örnek veri olduğu yazılır.

## Konu 5: Proje: üretim projesinden teknik yazı yayımlamak

### Önce hatırla

Önceki derslerden üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Konu 1).** README'deki yazı şablonunun yedi parçası nedir? Hangisi donanım ve sürüm satırı ister?

**Soru 2 (Konu 4).** Okunma oranı nasıl hesaplanır? Bir yazıya en çok kaç etiket verilir?

**Soru 3 (Ders 9.2, Konu 4).** Dört karşılaştırma yaptın; p değerleri 0,004, 0,011, 0,031 ve 0,40. Holm düzeltmesinden sonra hangileri 0,05 düzeyinde anlamlıdır?

### Neden gerekli

Yol haritasının her aşaması üç çıktıyla biter: sıfırdan kod, ölçüm sonucu, Medium yazısı. Bu son ders üçüncü çıktının tam döngüsünü kurar. Döngü yayın düğmesinde bitmez. Yayından sonra sayılar gelir. Sayılar bir sonraki yazıyı değiştirmelidir; yoksa yazı yazmak öğrenme olmaz, tekrar olur.

Bu derste dört şey birleşir:

- **Konu 1-3'ün yazım araçları:** şablon, şekil, gözden geçirme listesi.
- **Konu 4'ün yayın araçları:** başlık, arama terimi, etiket, istatistik okuma.
- **Ders 9.2'nin deney ve istatistik araçları:** önceden yazılan ölçüt, güven aralığı, Holm düzeltmesi. Bu kez deney bir yazıdır.
- **Bir proje dersinin doğrulanmış çıktısı:** yazının her sayısı bir rapor dosyasından gelir.

Proje kaynağı olarak Aşama 2, Ders 0014'teki kalibrasyon projesi seçildi (seçim Bölüm 2'de). Medium istatistikleri için gerçek değer kullanılmaz. Bütün istatistikler kodla üretilen **örnek veridir**. Kendi yazında aynı betiği kendi CSV'nle çalıştırırsın.

### Sezgi

Yazıyı bir deney gibi düşün. Deneyden önce soruyu ve ölçütü yazarsın (Ders 9.2, Konu 3). Deneyi koşarsın. Sonucu güven aralığıyla okursun (Ders 9.2, Konu 4). Sonuca göre bir sonraki deneyi değiştirirsin. Yazıda karşılıkları şöyledir:

- **Soru:** yazının tek sorusu ve okur kişiliği.
- **Ölçüt:** 1., 7. ve 30. günde görüntülenme, okunma, okunma oranı, kaydetme, yorum.
- **Temel çizgi:** önceki yazıların aynı gündeki sayıları.
- **Karar:** temel çizgiden gürültüden büyük ayrılan iki ölçü, iki değişiklik.

Şekil 1 on adımı sırayla gösterir. İlk beş adım yazıyı üretir. Son beş adım yazıyı yayımlar, ölçer ve sonraki yazıya bağlar.

![Üretim projesinden yayımlanmış yazıya ve sonraki yazıya on adım](gorsel/k5-sek-01.png)

*Şekil 1. Projeden yazıya on adım. Üst sıra yazıyı üretir; alt sıra sağdan sola yayımlar, ölçer ve karar verir. Kesikli ok döngüyü kapatır: 9. adımın iki kararı bir sonraki yazının taslağına (3. adım) girer.*

Bir yazının sayıları neden 1., 7. ve 30. günde alınır? Görüntülenme ilk günlerde hızla gelir, sonra azalır. Az bir taban kalır: aramadan ve bağlantılardan gelen okur. Bu derste örnek veri bu biçimle üretilir: 7. günde beklenen görüntülenmenin yaklaşık %81'i gelmiş olur (Bölüm 10.1). 1. gün yayın anını, 7. gün ilk dalganın toplamını, 30. gün uzun kuyruğu (long tail) gösterir.

### Yöntemin adım adım yapısı ve ölçütleri

Bu bir uygulama projesidir. Bu bölüm yöntemi adım adım kurar; ölçüm bölümünde (10-11) her formülü türetir.

#### 1. Proje adımları

1. Kaynak projeyi ölçütle seç (Bölüm 2).
2. Tek soruyu ve okur kişiliğini yaz (Bölüm 3).
3. README yazı şablonuyla taslağı kur (Bölüm 4).
4. İki özgün şekli ve ölçüm tablosunu üret (Bölüm 5).
5. Yazıyı kod deposuna, depoyu yazıya bağla (Bölüm 6).
6. Gözden geçirme listesiyle bir düzeltme turu yap (Bölüm 7).
7. Başlığı, arama terimini ve etiketleri seç (Bölüm 8).
8. Medium'da yayımla; bir yayına gönder (Bölüm 9).
9. 1., 7. ve 30. günde beş sayıyı kaydet (Bölüm 10).
10. İki değişiklik kararı ver; en çok okunan yazının İngilizce sürümünü planla (Bölüm 11-12).

#### 2. Kaynak proje seçimi

Müfredat iki örnek verir: Aşama 8, Ders 0019'daki TensorRT projesi ya da Aşama 8, Ders 0026'daki DeepStream projesi. Bu derste üçüncü bir aday da tartılır: Aşama 2, Ders 0014'teki kalibrasyon projesi. Dört ölçüt kullanılır:

- **(a) Doğrulanmış çıktı:** raporu ve sayıları bir dosyada hazır mı?
- **(b) Yeniden üretim:** okur kodu kendi makinesinde çalıştırabilir mi?
- **(c) Tek soruya sığma:** projenin sonucu tek bir soruya cevap veriyor mu?
- **(d) Okur ilgisi:** hedef okur bu sorunu işte yaşıyor mu?

![Tablo](gorsel/k5-tab-01.png)

**Karar.** Bu ders yalnız CPU ile çalışır ve her sayıyı bir rapor dosyasından okur. Aşama 8'in 0019 ve 0026 dersleri ve kod çıktıları bu dersin yazıldığı gün henüz yoktur; yalnız müfredatta başlıkları vardır. Bu yüzden iki Aşama 8 adayında (a) bugün sağlanmaz. Tablodaki (b), (c) ve (d) hücreleri de müfredat başlığından yapılan varsayımdır; doğrulanmış değildir. (a) ve (b) yalnız kalibrasyon projesinde ikisi birden sağlanır. Bu yüzden örnek proje Aşama 2, Ders 0014'tür. TensorRT ya da DeepStream projesi için yöntem aynıdır; yalnız ölçüm tablosunun sütunları değişir (Kendin yap 1).

**Sınır: bu bir üretim projesi değil.** Ders başlığı "üretim projesinden" der. Aşama 2, Ders 0014 bir üretim projesi değildir: veri sentetiktir (`make_classification`), model bir hizmette koşmaz, gerçek kullanıcı yoktur. Müfredat kaynağı "ör." ile verdiği için seçim kurala uyar. Ama yazı bu farkı "Sınırlar" parçasında açıkça söyler (Bölüm 4, madde 6). Gerçek bir üretim projesiyle (ör. Aşama 8 dersleri yazılınca TensorRT ya da DeepStream) yazıya iki şey eklenir: üretim ortamının satırı (donanım, yük, sürüm) ve üretimde gözlenen sayı ile laboratuvar sayısının farkı.

#### 3. Tek soru ve okur kişiliği

**Okur kişiliği (reader persona).** Tek bir kişi yaz, kitle yazma. Bu yazının okuru: 2-3 yıl deneyimli ML mühendisi; sınıflandırıcıyı üretime koymuş; eşiği olasılıkla seçiyor; AUC'yi biliyor, ECE'yi bilmiyor; scikit-learn kullanıyor; yazıyı iş arasında 8-10 dakikada okuyacak.

**Tek soru.** "Modelin %80 dediği örneklerin gerçekten %80'i pozitif mi; değilse hangi düzeltme, AUC'yi bozmadan, bunu düzeltir?" Yazının her paragrafı bu soruya hizmet eder. Hizmet etmeyen paragraf (ör. ECE'nin tarihçesi) çıkar ya da bağlantıya döner.

**Sınama: tek soru mu?.** Soruyu okura yüksek sesle sor. Cevabı tek paragrafta verebiliyorsan soru tektir. Bu yazının cevap paragrafı: "Değil: rastgele ormanın test ECE'si 0,0616. Isotonic onu 0,0103'e indirir; sıcaklık ve Platt AUC'yi hiç değiştirmez. Ama 200 ve daha az kalibrasyon örneğinde isotonic sıcaklıktan kötüdür."

#### 4. README yazı şablonuna göre taslak

README'nin yazı şablonu yedi parçadır. Her parçayı kaynak projenin hangi çıktısının doldurduğu aşağıda. Parantez içindeki sayıların hepsi `0014_rapor.md`'dendir.

1. **Sorun** (bir cümle): AUC'si 0,9222 olan rastgele orman, olasılıkta 0,0616 ECE hatası yapar.
2. **Sezgi**: veri akışı şekli (Şekil 2) ve reliability diyagramı (Aşama 2, Ders 0014, çıktı 2).
3. **Matematik**: yalnız ECE tanımı ve sıcaklık ölçeklemesi; her simge tanımlı. Türetmeler yazıya girmez, Aşama 2, Ders 0012 ve 0014'e bağlantı olur.
4. **Kod**: çalışan en kısa hâl (kalibrasyon kümesinde *T*'yi bulmak, test ECE'sini ölçmek); tam kod depoda.
5. **Ölçüm**: Tablo 1 (Bölüm 5) ve Şekil 3; donanım ve sürüm satırı.
6. **Sınırlar**: veri yapaydır (`make_classification`) ve proje bir üretim projesi değildir (Bölüm 2); 200 ve daha az kalibrasyon örneğinde isotonic her modelde sıcaklıktan kötüdür; LR'de sıcaklık ECE'yi anlamlı değiştirmez (0,0198 → 0,0204; eşli bootstrap farkı [−0,0027; +0,0013], 0'ı içerir); isotonic'in LR'deki kazancı da sınırdadır (0,0204 → 0,0100; eşli farkın yüzdelik aralığı [−0,0005; +0,0159] 0'ı içerir, temel aralığı [+0,0049; +0,0213] içermez).
7. **Kaynaklar**: kaynak projenin birincil kaynakları ve ders bağlantıları.

#### 5. İki özgün şekil ve bir ölçüm tablosu

Her şekil kendi üretimindir (README yayın kuralı). Her şeklin başlığı bulguyu tek cümlede söyler (Konu 2).

- **Şekil A (excalidraw):** veri akışı. Kod, sahneyi `.excalidraw` JSON dosyası olarak yazar. Dosya excalidraw.com'da "Open" ile açılır; oradan PNG dışa aktarılır. Şekil 2 aynı düzenin SVG kopyasıdır.
- **Şekil B (matplotlib):** üç model, üç durum için test ECE'si ve %95 bootstrap aralığı (Şekil 3, kod bölümünde). Genişlik 1400 piksel; renkler renk körlüğüne uygun Okabe-Ito paletinden.

![Kalibrasyon projesinin veri akışı: üç ayrık küme, model, eşleme ve ölçüm](gorsel/k5-sek-02.png)

*Şekil 2. Kaynak projenin veri akışı (excalidraw sahnesinin SVG kopyası). Model yalnız eğitim kümesini, eşleme (*T*, Platt *a*, *b*, isotonic) yalnız kalibrasyon kümesini görür; bütün ölçüler test kümesindedir. Mavi kutu yazının konusudur.*

**Ölçüm tablosu.** Kod tabloyu rapordan okur ve `kod/cikti/0016_olcum_tablosu.md`'ye yazar. Aşağıdaki kopya ondalık virgülle yazıldı. Köşeli ayraç %95 yüzdelik bootstrap aralığıdır.

![Tablo](gorsel/k5-tab-02.png)

Tablo 1. Test ECE'si (eşit genişlik, *M* = 15 bölme) ve AUC. *M* burada ECE'nin bölme (bin) sayısıdır: Aşama 2, Ders 0014'ün simgesi korundu. `asama-3/NOTES.md`'de *M* katman ve blok sayısı için ayrılmıştır; bu derste katman geçmez, karışma olmaz. Test 10000 örnek, *B* = 1000. Donanım satırı: AMD64 Family 26 Model 68, yalnız CPU; Python 3.12.10, NumPy 2.5.5, pandas 3.1.2, Matplotlib 3.11.2; kaynak ölçüm scikit-learn 1.9.1. Sıcaklık sütununda AUC "önce" ile aynıdır (Aşama 2, Ders 0014, Bölüm 8); bu yüzden ayrı sütun almadı.

#### 6. Kod deposu ve README bağlantısı

Kural iki yönlüdür: yazı depoya, depo yazıya bağlanır.

- **Yazıdan depoya:** kod parçasının hemen altında dosyanın tam yolu: `https://github.com/rose-omer/ml-yol-haritasi` içinde `asama-2/kod/0014_kalibrasyon_projesi.py`. Okur tek tıkla çalışan dosyaya ulaşır.
- **Depodan yazıya:** kod klasörünün README'sine (ya da dosyanın başındaki açıklamaya) yazının Medium adresi yayından sonra eklenir.
- **Sürüm sabitleme:** yazı yayımlanınca depodaki o anki commit'in kısa özeti yazının sonuna yazılır. Kod sonra değişirse okur yazıdaki sayıları hangi sürümün ürettiğini bilir.
- **Kod blokları:** Medium içe aktarmada uzun `<pre>` bozulur; kod ve çıktı GitHub Gist olarak gömülür (`asama-3/YAZI-PLANI.md`, "denenmiş yol").

#### 7. Gözden geçirme listesi ve düzeltme turu

Konu 1'in listesi üç insan denetimi verir: belirsiz kelime, tanımsız terim, kanıtsız iddia. Bunların bir kısmı makineyle denetlenebilir. Kod altı maddeyi otomatik sınar:

1. Başlık en çok 100 karakter (Medium önizleme başlığı sınırı, `YAZI-PLANI.md`).
2. Arama terimi başlıkta geçer.
3. Arama terimi ilk paragrafta geçer.
4. Etiket sayısı en çok 5.
5. Belirsiz kelime yok: "çok", "oldukça", "ciddi", "büyük ölçüde", "her zaman", "asla", "kesinlikle", "neredeyse".
6. İddiadaki her ondalık sayı kaynak raporda birebir geçer.

Altıncı madde kanıtsız iddiayı yakalar. "0,06'dan 0,01'e" yuvarlak görünür ama raporda yoktur. Okur bu sayıyı depoda arar, bulamaz, güvenini kaybeder. Doğrusu raporun sayısıdır: "0,0616'dan 0,0103'e". Tanımsız terim ve gösterim tutarlılığı (`asama-3/NOTES.md`) insan denetiminde kalır: her terim ilk geçişte "Türkçe (English)" yazılır; ECE, Brier, AUC ilk geçişte tanımlanır.

Düzeltme turu tek geçiştir: ilk taslak listeden geçer, her "HAYIR" bir düzeltme olur, düzeltilmiş taslak listeden yeniden geçer. Kod iki taslağı da yazdırır: ilk taslak 0/6, düzeltilmiş taslak 6/6.

#### 8. Başlık, arama terimi ve etiketler

- **Arama terimi:** okurun arama kutusuna yazacağı ifade. Bu yazıda "model kalibrasyonu". "ECE" tek başına zayıftır: okur sorunu bilir, kısaltmayı bilmez.
- **Başlık kuralı:** yöntem adı + okurun kazancı (README). Seçilen başlık: "Model Kalibrasyonu: Rastgele Ormanın ECE'sini 0,0616'dan 0,0103'e İndirmek" (74 karakter). Arama terimi başta; kazanç somut bir sayı.
- **Alt başlık:** soruyu söyler: "Modelin %80 dediği gerçekten %80 mi? Üç sınıflandırıcı, üç düzeltme, bootstrap aralıklarıyla."
- **Etiketler (en çok 5):** Makine Öğrenmesi, Yapay Zeka, Türkçe, Kalibrasyon, Python.

#### 9. Medium'da yayın ve bir yayına gönderim

1. Taslağı Medium'a aktar. Bu dizinin denenmiş yolu: yazı HTML'i GitHub Pages'te yayımlanır, `medium.com/p/import` sayfasına adres verilir; şekiller PNG olur, kod Gist olur (`asama-3/YAZI-PLANI.md`).
2. Taslakta başlığı, alt başlığı, kapak görselini (Şekil 3) ve 5 etiketi gir.
3. Önizlemede şekil sayısını, Gist sayısını ve boş başlık sayısını (0) denetle.
4. Yayımla. Yayın tarihini ve saatini kaydet: 1., 7. ve 30. gün bu andan sayılır.
5. **Yayına gönderim:** Türkçe yazı yalnız Türkçe yazı kabul eden bir yayına gönderilir; dili yayının kural sayfasında denetle. Konu 4'teki iki örnek (Towards AI, Level Up Coding) İngilizce yayındır ve Türkçe yazı almaz; onlara İngilizce sürüm gönderilir (Bölüm 12, adım 5). Türkçe yazıyı alan uygun bir yayın yoksa Türkçe yazı kendi profilinde kalır; yayına gönderim İngilizce sürümle yapılır. Yayının gönderim kurallarını kendi sayfasından oku; kural her yayında farklıdır ve değişir. Bazı yayınlar yalnız yayımlanmamış taslak kabul eder. Kural buysa sıra tersine döner: önce gönder, kabul gelince yayımla. Gönderim tarihini ve yanıtı izleme CSV'sinin yanına not et.

**Dikkat: istatistik tanımları değişir.** Medium'un istatistik sayfasındaki alanlar ve "okunma" tanımı zamanla değişti. Kesin tanım için Medium yardım merkezine bak ve CSV'ye hangi tanımla yazdığını not et. Bu dersin kodu yalnız sayıların oranlarını kullanır; tanım değişse de hesap aynıdır. Ama tanım değişikliğinden önceki ve sonraki yazıyı aynı tabloda karşılaştırma.

#### 10. Ölçülecek çıktılar ve türetmeler

Her yazı için 1., 7. ve 30. günde beş sayı kaydedilir: görüntülenme *G*, okunma *O*, okunma oranı *O*/*G*, kaydetme *K*, yorum *Y*. Sayılar birikimlidir: *G*₇ = Σₜ₌₁⁷ *g*ₜ, burada *g*ₜ *t*'inci günün görüntülenmesidir.

**10.1 Görüntülenme modeli ve 7. gün payı.** Örnek veri şu varsayımla üretilir. Bu varsayım Medium'un bir özelliği değildir; yalnız örnek verinin üretim modelidir.

Varsayım: *t*'inci günün beklenen görüntülenmesi *λ*ₜ = *Ar*ᵗ⁻¹ + *b*. *A*: ilk gün dalgası; 0 < *r* < 1: günlük sönüm; *b*: aramadan gelen sabit taban.

1. Toplamı iki parçaya ayır (toplamın doğrusallığı): `S_T = Σ_(t=1)^T λ_t = A Σ_(t=1)^T r^(t−1) + bT`.
2. Geometrik toplamı *Q* = 1 + *r* + … + *r*ᵀ⁻¹ diye adlandır.
3. *Q*'yu *r* ile çarp: *rQ* = *r* + *r*² + … + *r*ᵀ.
4. İkisini çıkar; ortadaki terimler sadeleşir: *Q* − *rQ* = 1 − *r*ᵀ.
5. *r* ≠ 1 olduğundan (1 − *r*)'ye böl: *Q* = (1 − *r*ᵀ)/(1 − *r*).
6. Yerine koy: `S_T = A (1 − r^T)/(1 − r) + bT`.

7. gün payı *S*₇/*S*₃₀'dur. "kalibrasyon" yazısının parametreleriyle (*A* = 220, *r* = 0,58, *b* = 5): *S*₃₀ = 673,81, *S*₇/*S*₃₀ = 0,8122. Kod formülü 4000 benzetimle sınar. Görüntülenme Poisson dağılımlıdır ve Poisson'un beklenen değeri *λ*ₜ'dir; bu yüzden benzetim ortalaması *S*₃₀'a yakınsamalıdır.

**10.2 Dönem oranı: oranların oranı, oranların ortalaması değil.** Bir dönemin okunma oranı *R* = Σₜ *o*ₜ/Σₜ *g*ₜ olarak tanımlanır.

1. Dönemin toplam görüntülenmesini *G* = Σₜ *g*ₜ diye yaz.
2. Her terimi *g*ₜ/*g*ₜ ile çarp (*g*ₜ > 0 varsayımı): *R* = Σₜ *g*ₜ/*G*·*o*ₜ/*g*ₜ.
3. *w*ₜ = *g*ₜ/*G* ağırlıkları negatif değildir ve toplamları 1'dir: Σₜ *w*ₜ = *G*/*G* = 1.
4. Sonuç: *R* = Σₜ *w*ₜ (*o*ₜ/*g*ₜ), günlük oranların *görüntülenmeyle ağırlıklı* ortalaması.

Günlük oranların düz ortalaması her güne eşit ağırlık verir. 2 görüntülenmeli bir gün, 200 görüntülenmeli günle aynı oyu alır. Uzun kuyrukta günlük sayılar küçüktür; tek okur oranı 0'dan 1'e oynatır. Düz ortalama bu gürültüyü büyütür. Kodda iki hesap arasındaki en büyük haftalık fark 0,0807'dir.

**10.3 Okunma oranının standart hatası.** Varsayım: her görüntülenme, diğerlerinden bağımsız olarak, *p* olasılıkla okunmaya döner. O zaman *N* görüntülenmedeki okunma sayısı *O* ∼ Bin(*N*, *p*)'dir. Gösterim: görüntülenme sayısı bir örnek sayısıdır; `asama-3/NOTES.md`'ye göre *N* ile yazılır (MML'nin binom örneğindeki *N* ile aynı).

1. Binom dağılımının beklenen değeri ve varyansı: 𝔼[*O*] = *Np*, 𝕍[*O*] = *Np*(1 − *p*) (MML, Örnek 6.9, denklem 6.96-6.97).
2. Kestirici *p̂* = *O*/*N*, *O*'nun 1/*N* ile ölçeklenmesidir.
3. Ölçekleme kuralı 𝕍[*aX*] = *a*² 𝕍[*X*] (MML, denklem 6.51'in skaler hâli: *A* = *a* = 1/*N*, *b* = 0): 𝕍[*p̂*] = (1/*N*²) *Np*(1 − *p*) = *p*(1 − *p*)/*N*.
4. Bilinmeyen *p* yerine *p̂* konur: SE(*p̂*) = √(*p̂*(1 − *p̂*)/*N*).
5. *N* büyükken *p̂* yaklaşık normaldir; %95 aralık *p̂* ± 1,96 SE (Ders 9.2, Konu 4'teki *z* aralığı).

**10.4 İki oranın farkı.** Yeni yazının oranı *p̂*₁ (*N*₁ görüntülenme), önceki yazıların birleşik oranı *p̂*₂ (*N*₂).

1. Fark: *D* = *p̂*₁ − *p̂*₂.
2. Fark varyansı (MML, denklem 6.49): 𝕍[*D*] = 𝕍[*p̂*₁] + 𝕍[*p̂*₂] − 2 Cov[*p̂*₁, *p̂*₂].
3. İki yazının okurları ayrı kabul edilir: bağımsızlık, Cov = 0.
4. 10.3'ü iki kez uygula: SE(*D*) = √((*p̂*₁(1 − *p̂*₁))/*N*₁ + (*p̂*₂(1 − *p̂*₂))/*N*₂).
5. Standart değer: *z* = *D*/SE(*D*). |*z*| ≥ 1,96 ise fark %5 düzeyinde gürültüden ayrılır (iki yönlü *p* = 2 (1 − Φ(|*z*|))).

**Varsayımlar açık.** (1) Bağımsız görüntülenme: aynı kişi yazıyı iki kez açabilir; o zaman görüntülenmeler bağımsız değildir ve gerçek SE daha büyüktür. (2) Sabit *p*: önceki üç yazıyı birleştirmek onların oranının aynı olduğunu varsayar; değilse birleşik oran bir ortalamadır ve SE küçük çıkar. (3) Normal yaklaşım: *Np̂* ve *N*(1 − *p̂*) en az 10 olmalıdır. Yorumda bu sağlanmaz (30 günde 4 yorum); yorum karşılaştırmasını yalnız yön için oku. (4) Aynı gün: iki yazı aynı gün sayısında (ör. ikisi de 30. gün) karşılaştırılır.

Kodun karşılaştırdığı dört ölçü: okunma/görüntülenme, kaydetme/okunma, yorum/okunma ve 8-30. gün payı (uzun kuyruk: 8-30. günlerin görüntülenmesi / 30 günlük görüntülenme).

#### 11. Karar kuralı: iki değişiklik

Kural yayından *önce* yazılır (Ders 9.2, Konu 3: önceden yazılan beklenti). Aksi hâlde sayılara bakıp istenen hikâye seçilir.

1. Her ölçü için 30. günde *z* ve iki yönlü *p* hesapla (Bölüm 10.4).
2. Dört karşılaştırma vardır: Holm düzeltmesi uygula (Ders 9.2, Konu 4).
3. Eşik: |*z*| ≥ 1,96 *ve* Holm *p* < 0,05.
4. Eşiği geçenlerden |*z*|'si en büyük iki ölçüyü seç. Her ölçünün önceden yazılmış bir eylemi vardır.
5. İkiden az ölçü geçerse geçmeyen yer için karar verme; "veri yetmedi" yaz ve bir sonraki yazıda yeniden ölç.

![Tablo](gorsel/k5-tab-03.png)

Kod tek eylem metni taşır (düşük ya da koruma yönüne göre). Örnek veride eşiği geçen iki ölçü ikisi de "düşük" yöndedir.

#### 12. En çok okunan yazının İngilizce sürümü planı

1. **Seçim:** 30 günde en çok *okunan* yazı (görüntülenme değil; okunma, ilginin daha güçlü işaretidir).
2. **Okur farkı:** İngilizce okur Türkçe ders bağlantılarını okuyamaz. Ders bağlantıları yazının içinde özetlenir ya da çıkarılır.
3. **Sayılar ve şekiller:** metinde ondalık nokta; şekiller ve tablo ondalık noktayla yeniden üretilir (aynı kod, `virgul` biçimlendiricisi kapalı).
4. **Başlık ve arama terimi:** İngilizce arama terimiyle yeniden seçilir (ör. "model calibration"); çeviri değil, yeniden seçim.
5. **Gönderim:** İngilizce sürüm bir İngilizce yayına (ör. Towards AI, Level Up Coding) gönderilir (README kuralı; Konu 4). Türkçe sürüm kendi profilinde ya da Türkçe yazı kabul eden bir yayında kalır (Bölüm 9, adım 5). İki yazı birbirine bağlanır.
6. **Ölçüm:** İngilizce sürüm de 1., 7. ve 30. günde aynı beş sayıyla izlenir; ama Türkçe yazılarla aynı temel çizgide karşılaştırılmaz (farklı okur kitlesi).

### Elle örnek

Küçük sayılarla dört hesap. Kodun 5. bölümü her birini yeniden hesaplar.

#### 1. Geometrik toplam: 7 günlük beklenen görüntülenme

*A* = 100, *r* = 0,5, *b* = 2, *T* = 7. Günlük değerler *λ*ₜ = 100·0,5ᵗ⁻¹ + 2: 102; 52; 27; 14,5; 8,25; 5,125; 3,5625.

Düz toplam: 102 + 52 = 154; +27 = 181; +14,5 = 195,5; +8,25 = 203,75; +5,125 = 208,875; +3,5625 = 212,4375.

Formül: 0,5⁷ = 0,0078125; *Q* = (1 − 0,0078125)/0,5 = 1,984375; *AQ* = 198,4375; *bT* = 14; *S*₇ = 212,4375. İki yol aynı sonucu verir.

#### 2. Oranların oranı ve oranların ortalaması

İki gün: *g* = (50, 30), *o* = (20, 6). Günlük oranlar 20/50 = 0,4 ve 6/30 = 0,2.

- Oranların ortalaması: (0,4 + 0,2)/2 = 0,3.
- Oranların oranı: 26/80 = 0,325.
- Ağırlıklı ortalama denetimi: *w* = (50/80, 30/80) = (0,625; 0,375); 0,625·0,4 + 0,375·0,2 = 0,25 + 0,075 = 0,325. Bölüm 10.2 doğrulanır.

#### 3. Standart hata ve %95 aralık

*p̂* = 0,325, *N* = 80. *p̂*(1 − *p̂*) = 0,325·0,675 = 0,219375. /80 = 0,00274219. Karekök: SE = 0,052366. 1,96·0,052366 = 0,102637. Aralık: [0,2224; 0,4276]. 80 görüntülenmeyle oran ±0,10 belirsizdir: ilk günlerin oranına göre karar verilmez.

#### 4. İki oranın farkı

Önceki yazılar: *p̂*₂ = 0,40, *N*₂ = 200. *p̂*₂(1 − *p̂*₂)/*N*₂ = 0,24/200 = 0,0012; SE₂ = 0,034641.

Fark: *D* = 0,325 − 0,40 = −0,075. 𝕍[*D*] = 0,00274219 + 0,0012 = 0,00394219; SE(*D*) = 0,062787. *z* = −0,075/0,062787 = −1,1945. |*z*| < 1,96: fark gürültüden ayrılmaz; karar yok.

#### 5. Holm: kodun gerçek çıktısıyla

Kodun 9. bölümündeki dört iki yönlü *p*: 0,0039 (okunma), 0,0107 (8-30. gün payı), 0,0312 (kaydetme), 0,4028 (yorum). Sıralı çarpanlar 4, 3, 2, 1. Yuvarlanmış değerlerle: 0,0039·4 = 0,0156; 0,0107·3 = 0,0321; 0,0312·2 = 0,0624; 0,4028·1 = 0,4028. Kod yuvarlanmamış *p* ile çarpar ve 0,0158; 0,0322; 0,0623; 0,4028 yazar; son basamak farkı yuvarlamadandır. Dizi zaten artandır; birikimli en büyüğü almak bir şey değiştirmez. 0,05'in altında iki ölçü kalır: okunma oranı ve 8-30. gün payı. Kaydetme |*z*| = 2,16 ≥ 1,96 olduğu hâlde Holm'dan sonra 0,0623 ile eşiğin üstündedir: karar olmaz.

### Kod: ölçüm tablosu, şekiller, gözden geçirme ve 30 günlük izleme

Dosya: `asama-9/kod/0016_yazi_izleme.py`. Çalıştırma: `asama-2\.venv\Scripts\python.exe asama-9\kod\0016_yazi_izleme.py`. Yalnız CPU; bu makinede 6-12 saniye. Tohum sabit (`TOHUM = 16`). Ortam: Python 3.12.10, NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.2, Matplotlib 3.11.2. Girdi: `asama-2/kod/cikti/0014_rapor.md`. Çıktılar (`asama-9/kod/cikti/`): `0016_olcum_tablosu.md`, `0016_sekil_ece.png`, `0016_veri_akisi.excalidraw`, `0016_medium_ornek.csv`, `0016_izleme_30gun.png`.

**Konu 4'ün istatistik betiğiyle bağ.** Müfredat 30 günlük izleme grafiğini Konu 4'teki betikle (`asama-9/kod/0015_medium_istatistik.py`) ister. Bu betik dört tanımı doğrudan oradan alır:

- `Z` (1,96) ve `SAYI` (görüntülenme, okunma, kaydetme, yorum sütunları).
- `oran_ve_aralik(okunma, goruntulenme)`: toplam oran, SE ve %95 Wald aralığı. Haftalık tablonun `alt` ve `ust` sütunları ve 9. bölümdeki iki SE bu fonksiyondan gelir.
- `giris_hatalari(d)`: eksik, negatif, okunma > görüntülenme, kaydetme > okunma ve yinelenen (tarih, yazı) satır sayısı.

0015 betiği `import` ile alınamaz: modül düzeyinde çalışır, kendi CSV'sini ve PNG'lerini yazar. Bu yüzden `ders15_tanimlari` dosyayı `ast` ile ayrıştırır ve yalnız adı verilen tanımları çalıştırır. 0015'in dosyası değişirse bu betik aynı tanımların yeni hâlini alır.

İki fark kalır; ikisi de bilerek bırakıldı:

- **Hafta tanımı:** Konu 4'te hafta takvim haftasıdır (`(tarih - BASLANGIC).dt.days // 7 + 1`); bütün yazılar aynı takvim haftasında toplanır. Burada hafta, yayından sonraki 7 günlük bloktur (`(gun - 1) // 7 + 1`); her yazı kendi 1. gününden sayılır. Yazıları aynı yaşta karşılaştırmak için bu gerekir (Hata 2). Bu yüzden `gun_ozeti` ve `haftalik` bu dosyada yazıldı. Oran tanımı (Σokunma/Σgörüntülenme) Konu 4'inkiyle aynıdır.
- **Veri biçimi:** Konu 4'ün CSV'sinde `tarih` ve `dil` sütunları vardır. Bu dersin CSV'si `tarih` sütununu tutar (giriş denetimi için) ve `gun` sütununu (yayından sonraki gün) ekler. Tek dil olduğu için `dil` sütunu yoktur. Konu 4'ün CSV'sini bu betiğe vermek için önce her yazıya `gun = tarih - yayın tarihi + 1` sütunu eklenir.

**CSV ÖRNEK VERİDİR.** Sayılar gerçek bir Medium hesabından gelmez. Kod onları Bölüm 10.1'in modeliyle üretir. Kendi yazında `df = pd.read_csv(...)` satırını kendi CSV'ne yönelt; sütun adları aynı kalsın. Gerçek istatistiğini depoya koyma.

#### Satır satır açıklama

**Ortak parçalar.**

- `KOK`: dosyanın iki üst klasörü, yani depo kökü. `RAPOR` buradan Aşama 2'nin rapor dosyasına gider; betik hangi klasörden çalışırsa çalışsın aynı dosyayı bulur.
- `virgul`: eksen sayılarını ondalık virgülle yazan biçimlendirici. `OKABE`: Okabe-Ito paletinden beş renk (Konu 2: renk körlüğüne uygun palet).
- `denetle(ad, kosul)`: her doğrulamayı `[GEÇTİ]` ya da `[KALDI]` diye yazar. Ders 9.2, Konu 4'ün betiğindeki aynı yardımcıdır.
- `ders15_tanimlari(adlar)`: `ast.parse` 0015 dosyasını sözdizimi ağacına çevirir. Gövdedeki `FunctionDef` (fonksiyon) ve `Assign` (sabit) düğümlerinden adı listede olanlar seçilir. Seçilen düğümler tek modül olarak derlenir ve `math`, `np`, `pd` içeren bir ad alanında çalışır. Dosyanın geri kalanı (CSV yazımı, şekiller) çalışmaz.

**1. Kaynak rapor.** `tablo_oku` metni `"## " + baslik`'tan böler; bir sonraki `"\n## "`'ye kadar olan parçayı alır. Parçada yalnız ilk bitişik tablo bloğunu toplar: "Çıktı 5" bölümünde iki tablo vardır; ikincisi (eşli bootstrap) farklı sütunludur ve okunmamalıdır. İlk satır başlıktır, ikinci satır `|---|` ayırıcısıdır, gerisi veridir. `astype(float)` metni sayıya çevirir. Üç denetim: 12 satır; iki tablonun ECE'si aynı; sıcaklıkta AUC farkı tam 0 (monoton dönüşüm sıralamayı değiştirmez; Aşama 2, Ders 0014, Bölüm 8). `pivot` tabloyu model × yöntem matrisine çevirir. Tablo satırı her hücreye ECE'yi ve köşeli ayraçta aralığı yazar. `donanim` satırı `platform` modülünden işlemciyi ve sürümleri okur.

**2. matplotlib şekli.** `figsize=(7.0, 3.6)` ve `dpi=200`: 7·200 = 1400 piksel genişlik. Her yöntem bir renk, her model bir x konumu; yöntemler ±0,25 kaydırılır. `errorbar`'ın `yerr`'i asimetrik aralık ister: `[[aşağı], [yukarı]]`. Başlık bulguyu söyler. `mpimg.imread` kaydedilen PNG'yi geri okur; genişlik sınanır.

**3. excalidraw sahnesi.** Excalidraw dosyası bir JSON'dur: `type`, `version`, `elements`, `appState`, `files`. `ORTAK` her öğenin ortak alanlarıdır (renk, kalınlık, `roughness=1` el çizimi görünümü). `kutu` bir dikdörtgen ve ona bağlı bir metin ekler: dikdörtgenin `boundElements`'ı metni, metnin `containerId`'si dikdörtgeni gösterir. Metin genişliği 0,6× yazı boyutu × en uzun satırın karakter sayısı diye tahmin edilir; metin kutunun ortasına konur. `ok` iki kutunun kenar ortalarını birleştirir; kutular aynı yükseklikteyse sağ kenardan sol kenara gider. `startBinding`/`endBinding` oku kutulara bağlar; kutu taşınınca ok da gelir. Kutular oku kendi `boundElements` listesine ekler: iki yönlü bağ. Dosya yazılır, geri okunur; üç denetim: her bağ var olan bir kutuya gider; kutular oku tanır; her metin kutunun %90'ına sığar.

**4. Gözden geçirme.** `rapor_sayilari` rapordaki bütün ondalık sayıların kümesidir (`\d+\.\d+`). `gozden_gecir` giriş ve iddiaları küçük harfe çevirir. Belirsiz kelimeyi `(?<!\w)kelime(?!\w)` ile arar: önünde ve arkasında harf yoksa eşleşir; "çok" "çokgen" içinde yakalanmaz. İddialardaki `\d+,\d+` sayıları noktaya çevrilir ve kümede aranır. Fonksiyon altı maddeyi, başlık uzunluğunu, bulunan belirsiz kelimeleri ve raporda olmayan sayıları döndürür.

**5. Elle örnek.** Bölüm "Elle örnek"in 1-4'ü: düz toplam ile kapalı formül; iki oran tanımı; SE ve aralık; fark ve *z*.

**6. Örnek CSV.** `YAZILAR` her yazının altı parametresidir: *A*, *r*, *b* (Bölüm 10.1), okunma olasılığı *p*, okunma başına kaydetme *s*, okunma başına yorum *c*. `lam` 30 günün beklenen görüntülenmesidir. `poisson` günlük görüntülenmeyi, `binomial(gorunt, p)` okunmayı çeker: her görüntülenme *p* olasılıkla okunur. Kaydetme ve yorum okunmadan çekilir; bu yüzden okunmayı aşamaz. `YAYIN` her yazının örnek yayın tarihidir; `tarih` sütunu yayın tarihi + (gün − 1)'dir. CSV yazılır ve hemen geri okunur: betiğin geri kalanı yalnız CSV'yi kullanır, gerçek veriyle aynı yol. Üç denetim: Konu 4'ün `giris_hatalari`'nda hata 0; yorum ≤ okunma (0015'in denetiminde bu madde yoktur); her yazıda 30 gün tam.

**7. Özetler.** `gun_ozeti` sütunları `cumsum` ile birikimli yapar; 1., 7., 30. günü seçer; okunma oranını ve kaydetme/okunmayı ekler. Aynı birikimli görüntülenme düz döngüyle de hesaplanır ve karşılaştırılır. `haftalik`: `(gun - 1) // 7 + 1` hafta numarasıdır (1-7. gün 1. hafta; 29-30. gün 5. hafta). `oran_toplam` oranların oranı, `oran_ortalama` günlük oranların ortalamasıdır. `alt` ve `ust`, Konu 4'ün `oran_ve_aralik`'inden gelen %95 aralıktır. Bir denetim, o fonksiyonun oranının her hafta `oran_toplam`'a eşit olduğunu sınar. Sonra *S*₃₀ ve *S*₇/*S*₃₀ formülle hesaplanır ve 4000 Poisson benzetiminin ortalamasıyla karşılaştırılır.

**8. İzleme grafiği.** Üç panel: birikimli görüntülenme ve okunma (1., 7., 30. gün noktalı çizgi); günlük oran (gri nokta), haftalık oran (yeşil çizgi, her hafta kendi gün aralığında) ve önceki üç yazının birleşik oranı (kesikli); birikimli kaydetme ve yorum. Başlıkta "ÖRNEK VERİ" yazar. Şekil 10,5 inç geniştir; `savefig(dpi=1400 / 10.5)` onu 1400 piksele indirir (Medium için 1400 px kuralı, Hata 5). Genişlik geri okunur ve sınanır.

**9. Karar.** `son` her yazının 30 günlük toplamıdır. `oran_karsilastir` Bölüm 10.4'ü uygular: iki oranın SE'si Konu 4'ün `oran_ve_aralik`'inden gelir; `math.hypot` √(SE₁² + SE₂²)'yi hesaplar. Eşik `Z` da Konu 4'tendir. `stats.norm.sf(|z|)` standart normalin sağ kuyruğudur; 2 ile çarpınca iki yönlü *p*. Holm: *p*'ler küçükten büyüğe dizilir; `len(K) - np.arange(len(K))` çarpanları 4, 3, 2, 1'dir; `cummax` diziyi azalmaz yapar; `clip` 1'e keser; `reindex` özgün sıraya döner. Eşiği geçenler |*z*|'ye göre azalan sıralanır, ilk ikisi karar olur. Son olarak en çok okunan yazı İngilizce sürüm için seçilir.

```
"""Ders 0016: üretim projesinden teknik yazı yayımlamak (kaynak: Aşama 2, Ders 0014).

Bölümler:
1. Kaynak projenin raporunu okumak; yazının ölçüm tablosu (donanım ve sürüm satırıyla)
2. Özgün şekil 1 (matplotlib): ECE ve %95 bootstrap aralığı, 1400 piksel genişlik
3. Özgün şekil 2 (excalidraw): veri akışı sahnesi (.excalidraw JSON), bağ ve sığma denetimi
4. Gözden geçirme listesi: ilk taslak ve düzeltilmiş taslak (başlık, arama terimi,
   etiket, belirsiz kelime, kanıtsız sayı)
5. Elle örnek: geometrik seri, oranların oranı, standart hata, iki oran farkı
6. Örnek Medium istatistikleri (ÖRNEK VERİ, gerçek değil): 4 yazı x 30 gün, CSV;
   Ders 0015 betiğinin giriş denetimi (giris_hatalari)
7. 1., 7. ve 30. gün özeti; haftalık okunma oranı ve Ders 0015'in oran_ve_aralik'i ile
   %95 aralık; beklenen toplam ile benzetim
8. 30 günlük izleme grafiği (Medium için 1400 piksel)
9. Sonuçlara göre iki değişiklik kararı; İngilizce sürüm için yazı seçimi
Yalnız CPU; tohum sabit; birkaç saniyede biter.
"""
import ast
import json
import math
import platform
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

KOK = Path(__file__).resolve().parents[2]                     # ml-yol-haritasi
RAPOR = KOK / "asama-2" / "kod" / "cikti" / "0014_rapor.md"   # kaynak projenin çıktısı
CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
TOHUM = 16
virgul = lambda v, _: f"{v:g}".replace(".", ",")              # eksende ondalık virgül
OKABE = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7"]  # renk körlüğüne uygun


def denetle(ad, kosul):
    print(f"  [{'GEÇTİ' if kosul else 'KALDI'}] {ad}")
    return kosul


def ders15_tanimlari(adlar):
    """Ders 0015 betiğinden yalnız adı verilen fonksiyon ve sabitleri yükler.

    0015 betiği modül düzeyinde çalışır (CSV ve PNG yazar); import onu baştan koşar.
    Bu yüzden dosya ast ile ayrıştırılır ve yalnız seçilen tanımlar çalıştırılır.
    """
    yol = Path(__file__).resolve().parent / "0015_medium_istatistik.py"
    agac = ast.parse(yol.read_text(encoding="utf-8"))
    secilen = [d for d in agac.body
               if (isinstance(d, ast.FunctionDef) and d.name in adlar)
               or (isinstance(d, ast.Assign) and any(getattr(h, "id", None) in adlar for h in d.targets))]
    ad_alani = {"math": math, "np": np, "pd": pd}
    exec(compile(ast.Module(body=secilen, type_ignores=[]), str(yol), "exec"), ad_alani)
    return [ad_alani[a] for a in adlar]


# Ders 0015'in istatistik tanımları: Z = 1,96; SAYI sütunları; oran, SE ve Wald aralığı; giriş denetimi
Z, SAYI, oran_ve_aralik, giris_hatalari = ders15_tanimlari(["Z", "SAYI", "oran_ve_aralik", "giris_hatalari"])


# ================================================================ 1. kaynak rapor
def tablo_oku(metin, baslik):
    """Rapordaki '## <baslik>' bölümünün ilk Markdown tablosunu satır listesi olarak döndürür."""
    bolum = metin.split("## " + baslik, 1)[1].split("\n## ", 1)[0]
    satirlar = []
    for s in bolum.splitlines():                             # yalnız ilk bitişik tablo bloğu
        if s.startswith("|"):
            satirlar.append(s)
        elif satirlar:
            break
    hucre = lambda s: [h.strip() for h in s.strip("|").split("|")]
    return hucre(satirlar[0]), [hucre(s) for s in satirlar[2:]]   # [1] ayırıcı satır


print("=== 1. Kaynak proje: Aşama 2, Ders 0014 raporu ===")
rapor = RAPOR.read_text(encoding="utf-8")
bas1, olcum = tablo_oku(rapor, "Çıktı 1")
bas5, bootstrap = tablo_oku(rapor, "Çıktı 5")
print(f"  Çıktı 1: {len(olcum)} satır, sütunlar: {bas1}")
print(f"  Çıktı 5: {len(bootstrap)} satır")
o = pd.DataFrame(olcum, columns=bas1)
b = pd.DataFrame(bootstrap, columns=bas5).iloc[:, :5]
b.columns = ["model", "yöntem", "ECE", "alt", "üst"]
for t in (o, b):
    for s in t.columns[2:]:
        t[s] = t[s].astype(float)
denetle("12 model-yöntem satırı iki tabloda da var", len(o) == 12 and len(b) == 12)
denetle("iki tablodaki ECE değerleri aynı (eşit genişlik)",
        np.allclose(o["ECE (eşit genişlik)"].values, b["ECE"].values))
auc = o.pivot(index="model", columns="yöntem", values="AUC")
denetle("sıcaklık AUC'yi değiştirmez (|fark| = 0)", (auc["sıcaklık"] - auc["önce"]).abs().max() == 0)

ece = o.pivot(index="model", columns="yöntem", values="ECE (eşit genişlik)").loc[["LR", "RF", "GB"]]
sira = ["önce", "sıcaklık", "isotonic"]
satirlar = ["| model | ECE önce | ECE sıcaklık | ECE isotonic | AUC önce | AUC isotonic |",
            "|---|---|---|---|---|---|"]
for m in ece.index:
    a = b[(b.model == m)].set_index("yöntem")
    hucreler = [f"{ece.loc[m, y]:.4f} [{a.loc[y, 'alt']:.4f}; {a.loc[y, 'üst']:.4f}]" for y in sira]
    satirlar.append(f"| {m} | " + " | ".join(hucreler)
                    + f" | {auc.loc[m, 'önce']:.4f} | {auc.loc[m, 'isotonic']:.4f} |")
donanim = (f"Donanım: {platform.processor() or platform.machine()}, yalnız CPU. "
           f"Python {platform.python_version()}, NumPy {np.__version__}, pandas {pd.__version__}, "
           f"Matplotlib {matplotlib.__version__}. Kaynak ölçüm: Aşama 2, Ders 0014 "
           f"(scikit-learn 1.9.1), test 10000 örnek, %95 yüzdelik bootstrap, B = 1000.")
tablo_md = "\n".join(satirlar) + "\n\n" + donanim + "\n"
(CIKTI / "0016_olcum_tablosu.md").write_text(tablo_md, encoding="utf-8")
print(tablo_md)
denetle("tabloda donanım ve sürüm satırı var", "Python" in tablo_md and "NumPy" in tablo_md)

# ================================================================ 2. matplotlib şekli
print("=== 2. Özgün şekil 1: matplotlib ===")
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(7.0, 3.6), dpi=200)      # 7 inç x 200 DPI = 1400 piksel
gen = 0.25
for j, y in enumerate(sira):
    for i, m in enumerate(ece.index):
        a = b[(b.model == m) & (b["yöntem"] == y)].iloc[0]
        x = i + (j - 1) * gen
        ax.errorbar(x, a.ECE, yerr=[[a.ECE - a.alt], [a["üst"] - a.ECE]], fmt="o",
                    color=OKABE[j], capsize=3, label=y if i == 0 else None)
ax.set_xticks(range(3), ["LR", "RF", "GB"])
ax.set_ylabel("Test ECE (eşit genişlik, M = 15)")
ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(virgul))
ax.set_ylim(0, 0.072)
ax.legend(frameon=False, loc="upper right")
ax.set_title("Kalibrasyon RF'de ECE'yi en çok düşürür; LR zaten kalibre", fontsize=11)
fig.tight_layout()
yol1 = CIKTI / "0016_sekil_ece.png"
fig.savefig(yol1, facecolor="white")
plt.close(fig)
gor = mpimg.imread(yol1)
print(f"  {yol1.name}: {gor.shape[1]} x {gor.shape[0]} piksel")
denetle("PNG genişliği 1400 piksel (Medium için 1400 px kuralı)", gor.shape[1] == 1400)

# ================================================================ 3. excalidraw sahnesi
print("=== 3. Özgün şekil 2: excalidraw sahnesi ===")
ORTAK = dict(angle=0, strokeColor="#1e1e1e", backgroundColor="transparent", fillStyle="solid",
             strokeWidth=2, strokeStyle="solid", roughness=1, opacity=100, groupIds=[],
             frameId=None, isDeleted=False, link=None, locked=False, version=1,
             versionNonce=1, updated=1, roundness=None)
ogeler, sayac = [], [0]


def yeni_id(on):
    sayac[0] += 1
    return f"{on}{sayac[0]}"


def kutu(x, y, w, h, yazi, vurgu=False, boyut=20):
    kid, tid = yeni_id("k"), yeni_id("t")
    satir = yazi.split("\n")
    ogeler.append(dict(ORTAK, id=kid, type="rectangle", x=x, y=y, width=w, height=h,
                       seed=sayac[0], roundness={"type": 3},
                       backgroundColor="#a5d8ff" if vurgu else "transparent",
                       boundElements=[{"type": "text", "id": tid}]))
    tw, th = max(len(s) for s in satir) * 0.6 * boyut, len(satir) * 1.25 * boyut
    ogeler.append(dict(ORTAK, id=tid, type="text", x=x + (w - tw) / 2, y=y + (h - th) / 2,
                       width=tw, height=th, seed=sayac[0], text=yazi, originalText=yazi,
                       fontSize=boyut, fontFamily=1, textAlign="center", verticalAlign="middle",
                       containerId=kid, lineHeight=1.25, autoResize=True, boundElements=None))
    return kid


def ok(k1, k2):
    a = next(e for e in ogeler if e["id"] == k1)
    z = next(e for e in ogeler if e["id"] == k2)
    x1, y1 = a["x"] + a["width"] / 2, a["y"] + a["height"]          # kaynak alt orta
    x2, y2 = z["x"] + z["width"] / 2, z["y"]                         # hedef üst orta
    if abs(y2 - y1) < 5:                                             # yan yana: sağ kenardan sola
        x1, y1 = a["x"] + a["width"], a["y"] + a["height"] / 2
        x2, y2 = z["x"], z["y"] + z["height"] / 2
    oid = yeni_id("o")
    ogeler.append(dict(ORTAK, id=oid, type="arrow", x=x1, y=y1, width=abs(x2 - x1),
                       height=abs(y2 - y1), seed=sayac[0], points=[[0, 0], [x2 - x1, y2 - y1]],
                       startBinding={"elementId": k1, "focus": 0, "gap": 4},
                       endBinding={"elementId": k2, "focus": 0, "gap": 4},
                       startArrowhead=None, endArrowhead="arrow", lastCommittedPoint=None,
                       roundness={"type": 2}, boundElements=None))
    for e in (a, z):
        e["boundElements"].append({"type": "arrow", "id": oid})


veri = kutu(330, 0, 260, 60, "Veri: 30000 örnek")
egt = kutu(20, 130, 260, 70, "Eğitim\n10000")
kal = kutu(330, 130, 260, 70, "Kalibrasyon\n10000")
tst = kutu(640, 130, 260, 70, "Test\n10000")
mdl = kutu(20, 270, 260, 70, "Model\nLR, RF, GB")
esl = kutu(330, 270, 260, 70, "Eşleme\nT, Platt, isotonic", vurgu=True)
olc = kutu(640, 270, 260, 70, "Ölçüm\nECE, Brier, AUC")
for k in (egt, kal, tst):
    ok(veri, k)
ok(egt, mdl)
ok(kal, esl)
ok(tst, olc)
ok(mdl, esl)
ok(esl, olc)
sahne = {"type": "excalidraw", "version": 2, "source": "asama-9/kod/0016_yazi_izleme.py",
         "elements": ogeler, "appState": {"viewBackgroundColor": "#ffffff", "gridSize": None},
         "files": {}}
yol2 = CIKTI / "0016_veri_akisi.excalidraw"
yol2.write_text(json.dumps(sahne, ensure_ascii=False, indent=1), encoding="utf-8")
geri = json.loads(yol2.read_text(encoding="utf-8"))
kimlik = {e["id"]: e for e in geri["elements"]}
oklar = [e for e in geri["elements"] if e["type"] == "arrow"]
yazilar = [e for e in geri["elements"] if e["type"] == "text"]
bag_ok = all(e["startBinding"]["elementId"] in kimlik and e["endBinding"]["elementId"] in kimlik
             for e in oklar)
geri_bag = all(any(g["id"] == e["id"] for g in kimlik[e["startBinding"]["elementId"]]["boundElements"])
               for e in oklar)
sigma = [(e["text"].split("\n")[0], e["width"], kimlik[e["containerId"]]["width"]) for e in yazilar]
print(f"  {yol2.name}: {len(geri['elements'])} öğe ({len(sigma)} kutu, {len(oklar)} ok)")
print(f"  en geniş yazı / kutu genişliği oranı: {max(w / k for _, w, k in sigma):.3f}")
denetle("her okun iki ucu var olan bir kutuya bağlı", bag_ok)
denetle("kutular da oku boundElements içinde tanıyor", geri_bag)
denetle("her yazı kutusuna sığar (tahmini genişlik <= 0,9 x kutu)", all(w <= 0.9 * k for _, w, k in sigma))

# ================================================================ 4. gözden geçirme listesi
print("=== 4. Gözden geçirme listesi: ilk taslak ve düzeltilmiş taslak ===")
ARAMA = "model kalibrasyonu"
BELIRSIZ = ["çok", "oldukça", "ciddi", "büyük ölçüde", "her zaman", "asla", "kesinlikle", "neredeyse"]
rapor_sayilari = set(re.findall(r"\d+\.\d+", rapor))           # rapordaki bütün ondalık sayılar

ilk = {
    "baslik": "Sınıflandırıcıların Olasılıkları Neden Yanlış Çıkar ve Sıcaklık, Platt, Isotonic "
              "ile Bunu Nasıl Düzeltiriz: Kapsamlı Bir Rehber",
    "etiketler": ["Makine Öğrenmesi", "Yapay Zeka", "Türkçe", "Kalibrasyon", "Python", "Scikit-learn"],
    "giris": "Sınıflandırıcıların olasılıkları çoğu zaman yanlıştır. Bu yazıda bunu düzeltiyoruz.",
    "iddialar": ["Rastgele ormanın ECE'si 0,06'dan 0,01'e ciddi biçimde düştü.",
                 "Isotonic her zaman en iyi yöntemdir.",
                 "AUC hiç değişmedi."],
}
duzeltilmis = {
    "baslik": "Model Kalibrasyonu: Rastgele Ormanın ECE'sini 0,0616'dan 0,0103'e İndirmek",
    "etiketler": ["Makine Öğrenmesi", "Yapay Zeka", "Türkçe", "Kalibrasyon", "Python"],
    "giris": "Model kalibrasyonu, modelin %80 dediği örneklerin gerçekten yaklaşık %80'inin "
             "pozitif çıkmasıdır. Üç sınıflandırıcıda bunu ölçtüm ve düzelttim.",
    "iddialar": ["Rastgele ormanın test ECE'si isotonic ile 0,0616'dan 0,0103'e indi "
                 "(%95 aralık [0,0092; 0,0184]).",
                 "200 ve daha az kalibrasyon örneğinde isotonic her modelde sıcaklıktan kötüdür.",
                 "Sıcaklık ve Platt AUC'yi değiştirmez; isotonic RF'de 0,9222'den 0,9217'ye indirir."],
}


def gozden_gecir(t):
    metin = " ".join([t["giris"]] + t["iddialar"]).lower()
    belirsiz = [k for k in BELIRSIZ if re.search(rf"(?<!\w){k}(?!\w)", metin)]
    sayilar = [s.replace(",", ".") for d in t["iddialar"] for s in re.findall(r"\d+,\d+", d)]
    kanitsiz = [s for s in sayilar if s not in rapor_sayilari]
    return {
        "başlık <= 100 karakter": len(t["baslik"]) <= 100,
        "arama terimi başlıkta": ARAMA in t["baslik"].lower(),
        "arama terimi ilk paragrafta": ARAMA in t["giris"].lower(),
        "etiket sayısı <= 5": len(t["etiketler"]) <= 5,
        "belirsiz kelime yok": not belirsiz,
        "her ondalık sayı raporda var": not kanitsiz,
    }, len(t["baslik"]), belirsiz, sayilar, kanitsiz


for ad, t in (("ilk taslak", ilk), ("düzeltilmiş taslak", duzeltilmis)):
    sonuc, n, belirsiz, sayilar, kanitsiz = gozden_gecir(t)
    print(f"  -- {ad}: başlık {n} karakter, {len(t['etiketler'])} etiket, "
          f"belirsiz kelime {belirsiz}, sayı {len(sayilar)} (raporda olmayan: {kanitsiz})")
    for k, v in sonuc.items():
        print(f"     {k:30s} {'evet' if v else 'HAYIR'}")
    print(f"     geçen madde: {sum(sonuc.values())}/{len(sonuc)}")
denetle("düzeltilmiş taslak 6/6 maddeyi geçer", all(gozden_gecir(duzeltilmis)[0].values()))

# ================================================================ 5. elle örnek
print("=== 5. Elle örnek ===")
A_, r_, b_, T_ = 100, 0.5, 2, 7
seri = sum(A_ * r_ ** (t - 1) + b_ for t in range(1, T_ + 1))
formul = A_ * (1 - r_ ** T_) / (1 - r_) + b_ * T_
print(f"  beklenen 7 günlük görüntülenme: toplam {seri:.4f}, formül {formul:.4f}")
gor_h, oku_h = np.array([50, 30]), np.array([20, 6])
p_top = oku_h.sum() / gor_h.sum()
p_ort = (oku_h / gor_h).mean()
print(f"  oranların oranı {p_top:.4f}, oranların ortalaması {p_ort:.4f}")
se1 = np.sqrt(p_top * (1 - p_top) / gor_h.sum())
p2, n2 = 0.40, 200
se2 = np.sqrt(p2 * (1 - p2) / n2)
fark, se_f = p_top - p2, np.sqrt(se1 ** 2 + se2 ** 2)
print(f"  SE1 = {se1:.6f}, %95 aralık [{p_top - 1.96 * se1:.4f}; {p_top + 1.96 * se1:.4f}]")
print(f"  SE2 = {se2:.6f}, fark = {fark:.4f}, SE(fark) = {se_f:.6f}, z = {fark / se_f:.4f}")
denetle("seri toplamı ile kapalı formül aynı (|fark| < 1e-9)", abs(seri - formul) < 1e-9)
denetle("|z| < 1,96: fark gürültüden ayrılmaz", abs(fark / se_f) < 1.96)

# ================================================================ 6. örnek CSV
print("=== 6. Örnek Medium istatistikleri (ÖRNEK VERİ, gerçek değil) ===")
# yazı: (1. gün beklenen görüntülenme A, günlük sönüm r, arama tabanı b, okunma p, kaydetme s, yorum c)
YAZILAR = {
    "onceki-1": (180, 0.55, 6, 0.38, 0.08, 0.015),
    "onceki-2": (260, 0.60, 10, 0.45, 0.10, 0.020),
    "onceki-3": (150, 0.50, 4, 0.40, 0.07, 0.012),
    "kalibrasyon": (220, 0.58, 5, 0.33, 0.12, 0.010),
}
YAYIN = {"onceki-1": "2026-01-05", "onceki-2": "2026-02-02",   # örnek yayın tarihleri (Pazartesi)
         "onceki-3": "2026-03-02", "kalibrasyon": "2026-03-30"}
GUN = 30
rng = np.random.default_rng(TOHUM)
kayit = []
for yazi, (A, r, bb, p, s, c) in YAZILAR.items():
    lam = A * r ** np.arange(GUN) + bb                  # gün t = 1..30 için beklenen görüntülenme
    gorunt = rng.poisson(lam)
    okun = rng.binomial(gorunt, p)
    kayd = rng.binomial(okun, s)
    yorum = rng.binomial(okun, c)
    for t in range(GUN):
        tarih = (pd.Timestamp(YAYIN[yazi]) + pd.Timedelta(days=t)).date().isoformat()
        kayit.append((tarih, yazi, t + 1, gorunt[t], okun[t], kayd[t], yorum[t]))
df = pd.DataFrame(kayit, columns=["tarih", "yazi", "gun", "goruntulenme", "okunma", "kaydetme", "yorum"])
csv = CIKTI / "0016_medium_ornek.csv"
df.to_csv(csv, index=False)
df = pd.read_csv(csv)                                    # betiğin geri kalanı CSV'den okur
print(f"  {csv.name}: {len(df)} satır, {df.yazi.nunique()} yazı, sütunlar {list(df.columns)}")
hata = giris_hatalari(df)                                # Ders 0015'in giriş denetimi
print(f"  Ders 0015 giris_hatalari: {hata}")
denetle("Ders 0015 giriş denetiminde hata 0", sum(hata.values()) == 0)
denetle("yorum <= okunma (her satır)", (df.yorum <= df.okunma).all())
denetle("her yazıda 1..30 günün hepsi var", df.groupby("yazi").gun.apply(lambda g: sorted(g) == list(range(1, 31))).all())

# ================================================================ 7. 1/7/30. gün ve haftalık oran
print("=== 7. 1., 7. ve 30. gün özeti ===")


def gun_ozeti(d, gunler=(1, 7, 30)):
    """Bir yazının günlük satırlarından birikimli değerleri ve okunma oranını çıkarır."""
    d = d.sort_values("gun")
    bir = d[["goruntulenme", "okunma", "kaydetme", "yorum"]].cumsum()
    bir["gun"] = d["gun"].values
    sec = bir[bir.gun.isin(gunler)].set_index("gun")
    sec["okunma_orani"] = sec.okunma / sec.goruntulenme
    sec["kaydetme_okunma"] = sec.kaydetme / sec.okunma
    return sec


def haftalik(d):
    """Hafta = 7 günlük blok; oran = Σokunma / Σgörüntülenme (oranların ortalaması değil)."""
    h = d.assign(hafta=(d.gun - 1) // 7 + 1).groupby("hafta")
    t = h[["goruntulenme", "okunma", "kaydetme"]].sum()
    t["oran_toplam"] = t.okunma / t.goruntulenme
    t["oran_ortalama"] = h.apply(lambda g: (g.okunma / g.goruntulenme).mean())
    aralik = [oran_ve_aralik(o_, g_) for o_, g_ in zip(t.okunma, t.goruntulenme)]  # Ders 0015
    t["alt"], t["ust"] = [a[2] for a in aralik], [a[3] for a in aralik]
    return t


yeni = df[df.yazi == "kalibrasyon"]
oz = gun_ozeti(yeni)
pd.set_option("display.width", 120)
print(oz.round(4).to_string())
# iki yoldan birikimli toplam: pandas cumsum ve düz döngü
dongu = {g: int(sum(yeni.goruntulenme[yeni.gun <= g])) for g in (1, 7, 30)}
denetle("cumsum ile döngü aynı birikimli görüntülenmeyi verir",
        all(int(oz.loc[g, "goruntulenme"]) == dongu[g] for g in dongu))
hf = haftalik(yeni)
print("  haftalık (5. hafta = 29-30. gün):")
print(hf.round(4).to_string())
denetle("oran_ve_aralik'in oranı = oran_toplam (her hafta)",
        all(abs(oran_ve_aralik(o_, g_)[0] - v) < 1e-12
            for o_, g_, v in zip(hf.okunma, hf.goruntulenme, hf.oran_toplam)))
fark_max = (hf.oran_toplam - hf.oran_ortalama).abs().max()
print(f"  oranların oranı ile oranların ortalaması arasındaki en büyük fark: {fark_max:.4f}")

A, r, bb = YAZILAR["kalibrasyon"][:3]
E30 = A * (1 - r ** 30) / (1 - r) + bb * 30
E7 = A * (1 - r ** 7) / (1 - r) + bb * 7
benz = np.array([rng.poisson(A * r ** np.arange(GUN) + bb).sum() for _ in range(4000)])
print(f"  beklenen 30 günlük görüntülenme (formül) {E30:.2f}; 4000 benzetimin ortalaması {benz.mean():.2f}")
print(f"  beklenen ilk 7 gün payı E7/E30 = {E7 / E30:.4f}; bu örnekte gözlenen "
      f"{oz.loc[7, 'goruntulenme'] / oz.loc[30, 'goruntulenme']:.4f}")
denetle("benzetim ortalaması formülün %1'i içinde", abs(benz.mean() / E30 - 1) < 0.01)

# ================================================================ 8. 30 günlük izleme grafiği
print("=== 8. 30 günlük izleme grafiği ===")
fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(10.5, 3.4), dpi=200)
d = yeni.sort_values("gun")
a1.plot(d.gun, d.goruntulenme.cumsum(), color=OKABE[0], label="görüntülenme")
a1.plot(d.gun, d.okunma.cumsum(), color=OKABE[1], label="okunma")
for g in (1, 7, 30):
    a1.axvline(g, color="0.7", lw=0.8, ls=":")
a1.set_xlabel("gün")
a1.set_ylabel("birikimli sayı")
a1.legend(frameon=False)
a1.set_title("Birikimli görüntülenme ve okunma", fontsize=10)
a2.plot(d.gun, d.okunma / d.goruntulenme, ".", color="0.6", label="günlük oran")
for h, v in hf.oran_toplam.items():                    # her hafta kendi gün aralığında yatay çizgi
    a2.hlines(v, (h - 1) * 7 + 1, min(h * 7, GUN), color=OKABE[2], lw=2,
              label="haftalık Σokunma/Σgör." if h == 1 else None)
onceki = df[df.yazi != "kalibrasyon"]
p_once = onceki.okunma.sum() / onceki.goruntulenme.sum()
a2.axhline(p_once, color=OKABE[3], ls="--", label="önceki 3 yazı")
a2.set_xlabel("gün")
a2.set_ylabel("okunma oranı")
a2.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(virgul))
a2.legend(frameon=False, fontsize=8)
a2.set_title("Okunma oranı", fontsize=10)
a3.plot(d.gun, d.kaydetme.cumsum(), color=OKABE[4], label="kaydetme")
a3.plot(d.gun, d.yorum.cumsum(), color=OKABE[0], ls="--", label="yorum")
a3.set_xlabel("gün")
a3.set_ylabel("birikimli sayı")
a3.legend(frameon=False)
a3.set_title("Kaydetme ve yorum", fontsize=10)
fig.suptitle("ÖRNEK VERİ: 'kalibrasyon' yazısının ilk 30 günü", fontsize=10)
fig.tight_layout()
yol3 = CIKTI / "0016_izleme_30gun.png"
fig.savefig(yol3, facecolor="white", dpi=1400 / 10.5)   # 10,5 inç x 133,3 DPI = 1400 piksel
plt.close(fig)
gen3 = mpimg.imread(yol3).shape[1]
print(f"  {yol3.name}: {gen3} piksel genişlik")
denetle("PNG genişliği 1400 piksel (Medium için 1400 px kuralı)", gen3 == 1400)

# ================================================================ 9. karar ve İngilizce sürüm
print("=== 9. İki değişiklik kararı (yeni yazı - önceki 3 yazının birleşimi, 30. gün) ===")
son = df.groupby("yazi")[["goruntulenme", "okunma", "kaydetme", "yorum"]].sum()
y, on = son.loc["kalibrasyon"], son.drop("kalibrasyon").sum()
uzun_y = df[(df.yazi == "kalibrasyon") & (df.gun > 7)].goruntulenme.sum()
uzun_o = df[(df.yazi != "kalibrasyon") & (df.gun > 7)].goruntulenme.sum()


def oran_karsilastir(ad, py_, ny, po, no, eylem):
    """İki bağımsız oranın farkı, standart hatası ve z değeri (normal yaklaşım)."""
    p1, se1, _, _ = oran_ve_aralik(py_, ny)               # Ders 0015: oran ve SE
    p2, se2, _, _ = oran_ve_aralik(po, no)
    se = math.hypot(se1, se2)                             # bağımsız iki oran: SE kareleri toplanır
    return dict(olcu=ad, yeni=p1, onceki=p2, fark=p1 - p2, se=se, z=(p1 - p2) / se, eylem=eylem)


K = pd.DataFrame([
    oran_karsilastir("okunma/görüntülenme", y.okunma, y.goruntulenme, on.okunma, on.goruntulenme,
                     "giriş paragrafını kısalt, sonucu ilk 3 cümleye al"),
    oran_karsilastir("kaydetme/okunma", y.kaydetme, y.okunma, on.kaydetme, on.okunma,
                     "ölçüm tablosu + kod biçimini koru"),
    oran_karsilastir("yorum/okunma", y.yorum, y.okunma, on.yorum, on.okunma,
                     "sona okura tek soru ekle"),
    oran_karsilastir("8-30. gün payı", uzun_y, y.goruntulenme, uzun_o, on.goruntulenme,
                     "arama terimini alt başlıkta ve ara başlıklarda tekrarla"),
])
K["p"] = 2 * stats.norm.sf(K.z.abs())                    # iki yönlü p değeri
sira_p = K.p.sort_values().index                          # Holm: küçükten büyüğe
holm = (K.p[sira_p] * (len(K) - np.arange(len(K)))).cummax().clip(upper=1)
K["p_holm"] = holm.reindex(K.index)
print(K.drop(columns="eylem").round(4).to_string(index=False))
anlamli = K[(K.z.abs() >= Z) & (K.p_holm < 0.05)].reindex(K.z.abs().sort_values(ascending=False).index).dropna()
karar = anlamli.head(2)
print("  eşik: |z| >= 1,96 ve Holm p < 0,05; en büyük |z| değerli iki ölçü karar olur:")
for _, k in karar.iterrows():
    yon = "düşük" if k.z < 0 else "yüksek"
    print(f"   - {k.olcu}: {yon} (z = {k.z:.2f}) -> {k.eylem}")
print(f"  eşiği geçen ölçü sayısı: {len(anlamli)} / {len(K)}")
denetle("iki karar seçildi ve ikisi de iki eşiği geçti",
        len(karar) == 2 and (karar.z.abs() >= Z).all() and (karar.p_holm < 0.05).all())

print("=== İngilizce sürüm: 30 günde en çok okunan yazı ===")
print(son.sort_values("okunma", ascending=False).to_string())
en = son.okunma.idxmax()
print(f"  seçilen: {en} ({int(son.loc[en, 'okunma'])} okunma)")
```

Çıktı (bu makinede son çalıştırma):

```
=== 1. Kaynak proje: Aşama 2, Ders 0014 raporu ===
  Çıktı 1: 12 satır, sütunlar: ['model', 'yöntem', 'ECE (eşit genişlik)', 'ECE (eşit kütle)', 'Brier', 'log-kayıp', 'AUC']
  Çıktı 5: 12 satır
  [GEÇTİ] 12 model-yöntem satırı iki tabloda da var
  [GEÇTİ] iki tablodaki ECE değerleri aynı (eşit genişlik)
  [GEÇTİ] sıcaklık AUC'yi değiştirmez (|fark| = 0)
| model | ECE önce | ECE sıcaklık | ECE isotonic | AUC önce | AUC isotonic |
|---|---|---|---|---|---|
| LR | 0.0198 [0.0161; 0.0282] | 0.0204 [0.0171; 0.0290] | 0.0100 [0.0100; 0.0206] | 0.8380 | 0.8373 |
| RF | 0.0616 [0.0567; 0.0676] | 0.0278 [0.0237; 0.0345] | 0.0103 [0.0092; 0.0184] | 0.9222 | 0.9217 |
| GB | 0.0258 [0.0228; 0.0338] | 0.0150 [0.0133; 0.0228] | 0.0129 [0.0105; 0.0200] | 0.9237 | 0.9229 |

Donanım: AMD64 Family 26 Model 68 Stepping 0, AuthenticAMD, yalnız CPU. Python 3.12.10, NumPy 2.5.5, pandas 3.1.2, Matplotlib 3.11.2. Kaynak ölçüm: Aşama 2, Ders 0014 (scikit-learn 1.9.1), test 10000 örnek, %95 yüzdelik bootstrap, B = 1000.

  [GEÇTİ] tabloda donanım ve sürüm satırı var
=== 2. Özgün şekil 1: matplotlib ===
  0016_sekil_ece.png: 1400 x 720 piksel
  [GEÇTİ] PNG genişliği 1400 piksel (Medium için 1400 px kuralı)
=== 3. Özgün şekil 2: excalidraw sahnesi ===
  0016_veri_akisi.excalidraw: 22 öğe (7 kutu, 8 ok)
  en geniş yazı / kutu genişliği oranı: 0.831
  [GEÇTİ] her okun iki ucu var olan bir kutuya bağlı
  [GEÇTİ] kutular da oku boundElements içinde tanıyor
  [GEÇTİ] her yazı kutusuna sığar (tahmini genişlik <= 0,9 x kutu)
=== 4. Gözden geçirme listesi: ilk taslak ve düzeltilmiş taslak ===
  -- ilk taslak: başlık 127 karakter, 6 etiket, belirsiz kelime ['ciddi', 'her zaman'], sayı 2 (raporda olmayan: ['0.06', '0.01'])
     başlık <= 100 karakter         HAYIR
     arama terimi başlıkta          HAYIR
     arama terimi ilk paragrafta    HAYIR
     etiket sayısı <= 5             HAYIR
     belirsiz kelime yok            HAYIR
     her ondalık sayı raporda var   HAYIR
     geçen madde: 0/6
  -- düzeltilmiş taslak: başlık 74 karakter, 5 etiket, belirsiz kelime [], sayı 6 (raporda olmayan: [])
     başlık <= 100 karakter         evet
     arama terimi başlıkta          evet
     arama terimi ilk paragrafta    evet
     etiket sayısı <= 5             evet
     belirsiz kelime yok            evet
     her ondalık sayı raporda var   evet
     geçen madde: 6/6
  [GEÇTİ] düzeltilmiş taslak 6/6 maddeyi geçer
=== 5. Elle örnek ===
  beklenen 7 günlük görüntülenme: toplam 212.4375, formül 212.4375
  oranların oranı 0.3250, oranların ortalaması 0.3000
  SE1 = 0.052366, %95 aralık [0.2224; 0.4276]
  SE2 = 0.034641, fark = -0.0750, SE(fark) = 0.062787, z = -1.1945
  [GEÇTİ] seri toplamı ile kapalı formül aynı (|fark| < 1e-9)
  [GEÇTİ] |z| < 1,96: fark gürültüden ayrılmaz
=== 6. Örnek Medium istatistikleri (ÖRNEK VERİ, gerçek değil) ===
  0016_medium_ornek.csv: 120 satır, 4 yazı, sütunlar ['tarih', 'yazi', 'gun', 'goruntulenme', 'okunma', 'kaydetme', 'yorum']
  Ders 0015 giris_hatalari: {'eksik değer': 0, 'negatif': 0, 'okunma > görüntülenme': 0, 'kaydetme > okunma': 0, 'yinelenen (tarih, yazı)': 0}
  [GEÇTİ] Ders 0015 giriş denetiminde hata 0
  [GEÇTİ] yorum <= okunma (her satır)
  [GEÇTİ] her yazıda 1..30 günün hepsi var
=== 7. 1., 7. ve 30. gün özeti ===
     goruntulenme  okunma  kaydetme  yorum  okunma_orani  kaydetme_okunma
gun                                                                      
1             214      80        14      0        0.3738           0.1750
7             519     170        29      3        0.3276           0.1706
30            658     222        37      4        0.3374           0.1667
  [GEÇTİ] cumsum ile döngü aynı birikimli görüntülenmeyi verir
  haftalık (5. hafta = 29-30. gün):
       goruntulenme  okunma  kaydetme  oran_toplam  oran_ortalama     alt     ust
hafta                                                                            
1               519     170        29       0.3276         0.3241  0.2872  0.3679
2                58      21         2       0.3621         0.3854  0.2384  0.4858
3                44      17         4       0.3864         0.4286  0.2425  0.5302
4                23       8         1       0.3478         0.4286  0.1532  0.5425
5                14       6         1       0.4286         0.4286  0.1693  0.6878
  [GEÇTİ] oran_ve_aralik'in oranı = oran_toplam (her hafta)
  oranların oranı ile oranların ortalaması arasındaki en büyük fark: 0.0807
  beklenen 30 günlük görüntülenme (formül) 673.81; 4000 benzetimin ortalaması 674.45
  beklenen ilk 7 gün payı E7/E30 = 0.8122; bu örnekte gözlenen 0.7888
  [GEÇTİ] benzetim ortalaması formülün %1'i içinde
=== 8. 30 günlük izleme grafiği ===
  0016_izleme_30gun.png: 1400 piksel genişlik
  [GEÇTİ] PNG genişliği 1400 piksel (Medium için 1400 px kuralı)
=== 9. İki değişiklik kararı (yeni yazı - önceki 3 yazının birleşimi, 30. gün) ===
               olcu   yeni  onceki    fark     se       z      p  p_holm
okunma/görüntülenme 0.3374  0.3994 -0.0620 0.0215 -2.8827 0.0039  0.0158
    kaydetme/okunma 0.1667  0.1077  0.0590 0.0274  2.1551 0.0312  0.0623
       yorum/okunma 0.0180  0.0269 -0.0089 0.0106 -0.8367 0.4028  0.4028
     8-30. gün payı 0.2112  0.2591 -0.0478 0.0187 -2.5518 0.0107  0.0322
  eşik: |z| >= 1,96 ve Holm p < 0,05; en büyük |z| değerli iki ölçü karar olur:
   - okunma/görüntülenme: düşük (z = -2.88) -> giriş paragrafını kısalt, sonucu ilk 3 cümleye al
   - 8-30. gün payı: düşük (z = -2.55) -> arama terimini alt başlıkta ve ara başlıklarda tekrarla
  eşiği geçen ölçü sayısı: 2 / 4
  [GEÇTİ] iki karar seçildi ve ikisi de iki eşiği geçti
=== İngilizce sürüm: 30 günde en çok okunan yazı ===
             goruntulenme  okunma  kaydetme  yorum
yazi                                              
onceki-2             1000     451        55     10
kalibrasyon           658     222        37      4
onceki-1              561     179        15      6
onceki-3              392     150        14      5
  seçilen: onceki-2 (451 okunma)
```

#### Çıktının okunması

- **Bölüm 1-3:** ölçüm tablosu rapordaki sayılarla birebir; Şekil 3 1400 piksel; excalidraw sahnesi 7 kutu, 8 ok, en geniş metin kutunun 0,831'i.
- **Bölüm 4:** ilk taslak altı maddenin hepsinden kalır: başlık 127 karakter, arama terimi yok, 6 etiket, "ciddi" ve "her zaman", raporda olmayan 0,06 ve 0,01. Düzeltilmiş taslak 6/6.
- **Bölüm 7:** 30. günde 658 görüntülenme, 222 okunma, oran 0,3374. 1. günün oranı (0,3738) 30. günden yüksektir; ilk gün sayısıyla karar verilmez. Haftalık tabloda oranların ortalaması 3., 4. ve 5. haftada aynı (0,4286) çıktı. Bu rastlantıdır: günlük oranların toplamı 3. ve 4. haftada tam 3,0'tır (3/7 = 0,4286); 5. haftada iki günün ortalaması (5/7 + 1/7)/2 = 3/7'dir. Oranların oranı ise 0,3864, 0,3478 ve 0,4286'dır. Konu 4'ün `oran_ve_aralik`'i bu sayıların belirsizliğini gösterir: 1. haftanın %95 aralığı [0,2872; 0,3679], 5. haftanınki [0,1693; 0,6878]. 7. gün payı formülde 0,8122, bu örnekte 0,7888: tek örnekte rastgele sapma.
- **Bölüm 9:** iki karar: okunma oranı düşük (*z* = −2,88) → giriş paragrafını kısalt, sonucu ilk 3 cümleye al; 8-30. gün payı düşük (*z* = −2,55) → arama terimini alt başlıkta ve ara başlıklarda tekrarla. İngilizce sürüm için seçilen yazı `onceki-2`'dir (451 okunma), yeni yazı değil.

![Üç model için kalibrasyon öncesi, sıcaklık ve isotonic sonrası test ECE değerleri ve yüzde 95 bootstrap aralıkları](gorsel/k5-sek-03.png)

*Şekil 3 (yazının Şekil B'si, matplotlib). Test ECE'si (nokta) ve %95 yüzdelik bootstrap aralığı. RF'de ECE 0,0616'dan isotonic ile 0,0103'e iner; aralıklar örtüşmez. LR'de sıcaklık ECE'yi anlamlı değiştirmez (0,0198 → 0,0204; eşli aralık 0'ı içerir); isotonic'in LR'deki kazancı da sınırdadır. Isotonic aralıkları yukarı doğru uzundur: bootstrap ECE'yi yukarı kaydırır (Aşama 2, Ders 0014).*

![Örnek veri: kalibrasyon yazısının 30 günlük birikimli görüntülenme, okunma, okunma oranı, kaydetme ve yorum grafiği](gorsel/k5-sek-04.png)

*Şekil 4. ÖRNEK VERİ: "kalibrasyon" yazısının ilk 30 günü. Sol: görüntülenmenin yaklaşık %79'u ilk 7 günde gelir. Orta: günlük oran 0 ile 1 arasında oynar; haftalık oran (yeşil) ilk dört hafta önceki yazıların birleşik oranının (kesikli, 0,3994) altındadır; 5. hafta yalnız 2 gün ve 14 görüntülenmedir, üstte kalması gürültüdür. Sağ: kaydetme ilk haftada birikir; 30 günde 4 yorum, normal yaklaşım için az. PNG 1400 piksel geniştir; Medium'a doğrudan konur.*

#### Proje çıktıları

- **Taslak:** Bölüm 4'ün yedi parçası; düzeltilmiş başlık, giriş ve iddialar kodun 4. bölümünde.
- **Şekiller:** `0016_veri_akisi.excalidraw` (excalidraw.com'da açılıp PNG dışa aktarılır; bu dosya bu makinede excalidraw'da açılıp denenmedi, yalnız JSON yapısı sınandı) ve `0016_sekil_ece.png`.
- **Ölçüm tablosu:** `0016_olcum_tablosu.md`, donanım satırıyla.
- **İzleme:** `0016_medium_ornek.csv` ve `0016_izleme_30gun.png`; 1., 7., 30. gün tablosu çıktıda.
- **Kararlar:** (1) sonraki yazıda giriş paragrafı kısalır, sonuç ilk 3 cümlede; (2) arama terimi alt başlıkta ve ara başlıklarda tekrarlanır. Kaydetme oranı yüksek ama Holm'dan sonra eşiğin üstünde: "ölçüm tablosu + kod" biçimi bir sonraki yazıda yeniden ölçülür.
- **İngilizce sürüm:** `onceki-2`; Bölüm 12'nin altı adımıyla.

### Sık yapılan hatalar

**Hata 1: Günlük oranların ortalamasını almak.** Belirti: haftalık okunma oranı uzun kuyrukta zıplar (örnek veride 4. hafta: oranların oranı 0,3478, ortalama 0,4286). Neden: düz ortalama 2 görüntülenmeli güne 200 görüntülenmeli günle aynı ağırlığı verir (Bölüm 10.2). Görüntülenmesi 0 olan günde oran tanımsızdır (0/0). pandas `.mean()` bu günü sessizce atar (`skipna=True`); NumPy `np.mean` ise `NaN` verir. İki durumda da sonuç yanıltıcıdır. Düzeltme: dönemin toplamlarını böl: `t.okunma.sum() / t.goruntulenme.sum()`.

**Hata 2: Farklı yaştaki yazıları karşılaştırmak.** Belirti: "yeni yazı eskilerden kötü" sonucu, ama yeni yazı 7 günlük, eskiler 30 günlük. Neden: birikimli sayılar yaşla artar; oranlar da yaşla değişir (örnekte 1. gün 0,3738, 30. gün 0,3374). Düzeltme: her yazıyı aynı gün sayısında karşılaştır; CSV'yi gün numarasıyla (yayından sonraki gün) tut, takvim tarihiyle değil.

**Hata 3: Her ölçüyü ayrı ayrı test edip "anlamlı" olanı seçmek.** Belirti: dört ölçüden |*z*| ≥ 1,96 çıkan her biri karar olur. Neden: dört testte en az birinin rastlantıyla eşiği geçme olasılığı %5'ten büyüktür (Ders 9.2, Konu 4). Örnekte kaydetme *z* = 2,16 ile geçer ama Holm *p* = 0,0623 ile kalır. Düzeltme: kuralı yayından önce yaz; Holm uygula; yorum gibi küçük sayılı ölçüde (*Np̂* < 10) normal yaklaşıma güvenme.

**Hata 4: Sayıyı yuvarlayıp kaynaksız bırakmak.** Belirti: yazıda "0,06'dan 0,01'e"; depoda bu sayılar yok. Okur yorumda sorar, cevap veremezsin. Neden: yuvarlama kanıt zincirini koparır. Düzeltme: sayıyı rapordan birebir al (0,0616 → 0,0103) ve yanına aralığını yaz; kodun 4. bölümündeki sayı denetimini her taslakta çalıştır.

**Hata 5: Şekli Medium'a HTML ya da SVG olarak koymak.** Belirti: içe aktarmada şekil kaybolur ya da `<figcaption>`'lı figür tümüyle atılır. Neden: Medium HTML kabul etmez; figcaption'lı figürü içe aktarmada siler (`YAZI-PLANI.md`). Düzeltme: şekli PNG (1400 piksel, açık tema) olarak koy; alt yazıyı ayrı paragraf yap. Excalidraw şeklini PNG olarak dışa aktar.

**Hata 6: Gerçek istatistiği ya da kişisel veriyi depoya koymak.** Belirti: depoda takipçi adları, gelir ya da hesap istatistikleri. Neden: CSV "nasılsa benim verim" diye eklenir. Düzeltme: depoya yalnız örnek CSV ve betik girer; gerçek CSV yerel klasörde, `.gitignore` altında kalır. Yazıda yalnız oranları ve kendi seçtiğin sayıları paylaş.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Bir haftada iki gün var: *g* = (100, 10), *o* = (30, 9). Haftanın okunma oranı nedir?

a) 0,6 (günlük oranların ortalaması)

b) 0,9 (en yüksek günlük oran)

c) 0,3545 (39 / 110)

d) 0,3 (ilk günün oranı)

**Soru 2.** 600 görüntülenme, 240 okunma. Okunma oranının standart hatası ve %95 aralığın yarı genişliği nedir?

a) 0,0004 ve 0,0008

b) 0,02 ve 0,0392

c) 0,2 ve 0,392

d) 0,04 ve 0,0784

**Soru 3.** Arama terimi "model kalibrasyonu". Hangi başlık Bölüm 7'nin başlık ve arama terimi maddelerinden ikisini de geçer?

a) "Olasılıklar Neden Yanlış? Sıcaklık, Platt ve Isotonic ile Sınıflandırıcı Olasılıklarını Düzeltmek İçin Kapsamlı ve Uygulamalı Bir Rehber"

b) "ECE Nedir?"

c) "Kalibrasyon Hakkında Her Şey"

d) "Model Kalibrasyonu: Rastgele Ormanın ECE'sini 0,0616'dan 0,0103'e İndirmek"

**Soru 4.** Görüntülenme modeli *λ*ₜ = 200·0,5ᵗ⁻¹ (*b* = 0). 30 günde beklenen toplamın yaklaşık ne kadarı 1. günde gelir?

a) %50

b) %3,3 (1/30)

c) %25

d) %100

**Soru 5.** Yeni yazıda kaydetme/okunma önceki yazılardan yüksek: *z* = 2,16, iki yönlü *p* = 0,031. Dört ölçü karşılaştırıldı; Holm sırasında bu *p* üçüncü sırada. Karar kuralına göre ne yapılır?

a) Karar olur: |*z*| ≥ 1,96

b) Karar olur: *p* < 0,05

c) Karar olmaz: Holm *p* = 0,031·2 ≈ 0,062 > 0,05; sonraki yazıda yeniden ölçülür

d) Karar olmaz: kaydetme hiçbir zaman ölçülmez

### Kendin yap

1. **Kaynak projeyi değiştir: Aşama 8, Ders 0019 (TensorRT).** Bölüm 3-4'ü bu proje için yaz: okur kişiliği, tek soru, README şablonunun yedi parçası. Ölçüm tablosunun sütunlarını ve donanım satırının alanlarını belirle. Arama terimini ve 74 karakterlik başlık kuralına uyan bir başlık seç. **Cevap:** Okur: modeli PyTorch'tan üretime taşıyan, GPU'da gecikme hedefi olan görüntü işleme mühendisi; ONNX'i bilir, TensorRT kurulumunu bilmez. Tek soru: "Aynı modelde FP32, FP16 ve INT8 motoru gecikmeyi ve doğruluğu ne kadar değiştirir?" Şablon: sorun (gecikme hedefi ve mevcut gecikme), sezgi (dönüşüm hattı şekli: PyTorch → ONNX → TensorRT motoru; excalidraw), matematik (yalnız nicemleme ölçeği ve sıfır noktası; Aşama 8 dersine bağlantı), kod (motoru kuran ve ölçen en kısa betik; depo yolu), ölçüm (tablo: hassasiyet, batch, gecikme p50 ve p99 ms, verim görüntü/s, doğruluk metriği ve farkı; şekil: gecikme-verim eğrisi, matplotlib), sınırlar (INT8'de kalibrasyon verisinin temsil gücü; farklı GPU'da sayılar değişir), kaynaklar. Donanım satırı: GPU adı, sürücü, CUDA, TensorRT, ONNX ve PyTorch sürümleri, saat hızı kilidi var mı. Arama terimi: "TensorRT INT8". Başlık örneği: "TensorRT INT8: Gecikmeyi Ölçerek Düşürmek ve Doğruluk Kaybını Raporlamak". Sayılar, Aşama 8, Ders 0019 yazılınca o dersin raporundan birebir alınır. Bu rapor bugün yoktur; o güne kadar tablo yalnız sütun başlıklarıyla kalır. Burada sayı uydurma.
2. **7. gün kararı.** Kodun 9. bölümünü 30. gün yerine 7. gün verisiyle çalıştır (`df[df.gun <= 7]`). 8-30. gün payı bu durumda hesaplanamaz; kalan üç ölçüyle Holm uygula. Kaç karar çıkar? 30. günün kararıyla karşılaştır. **Cevap:** Bu makinede aynı CSV ile koşuldu: okunma/görüntülenme yeni 0,3276, önceki 0,4015, *z* = −3,0440, *p* = 0,0023 (*N*₁ = 519, *N*₂ = 1447); kaydetme/okunma 0,1706 ve 0,1033, *z* = 2,1377, *p* = 0,0325; yorum/okunma 0,0176 ve 0,0310, *z* = −1,0757, *p* = 0,2821. Holm (üç test): 0,0023·3 = 0,0069; 0,0325·2 = 0,065; 0,2821. Yalnız bir karar çıkar: giriş paragrafını kısalt. İkinci karar için "veri yetmedi" yazılır (Bölüm 11, adım 5). 30. günde ikinci karar uzun kuyruk ölçüsünden geldi; o ölçü 7. günde yoktur. Ders: uzun kuyruk kararı 30. günü bekler.
3. **İngilizce sürüm planı.** Kodun seçtiği `onceki-2` için Bölüm 12'nin altı adımını kendi yazına uygula: hangi ders bağlantılarını çıkarırsın, hangi şekilleri yeniden üretirsin, İngilizce arama terimin ne, hangi yayına gönderirsin, hangi ölçüyle izlersin? **Cevap:** Plan iskeleti: (1) seçim gerekçesi: 30 günde 451 okunma, ikinci yazının yaklaşık iki katı; (2) Türkçe ders bağlantıları yazı içinde iki cümlelik özetlere dönüşür, depo bağlantısı kalır; (3) bütün şekiller aynı kodla ondalık noktayla yeniden üretilir, eksen ve başlık İngilizce; (4) İngilizce arama terimi yeniden seçilir: okurun İngilizce arama kutusuna yazacağı iki-üç kelimelik ifade, başlığın başında; (5) gönderim: yayının kendi kural sayfası okunur; taslak, yayımlanmadan önce gönderilir; Türkçe yazının sonuna İngilizce sürümün bağlantısı eklenir; (6) izleme: 1., 7., 30. gün aynı beş sayı, ayrı bir CSV'de; temel çizgi yalnız İngilizce yazılardır. İlk İngilizce yazıda temel çizgi yoktur: kararı ikinci İngilizce yazıdan sonra ver.

**Medium yazısı fikri.** Bu dersin kendisi bir "Saha Notları" yazısıdır: "Bir Teknik Yazının İlk 30 Günü: Okunma Oranını Standart Hatasıyla Okumak". Üç şekil: (1) Şekil 1'in on adımı; (2) Şekil 4'ün izleme grafiği, kendi gerçek verinle; (3) karar tablosu, *z* ve Holm *p* sütunlarıyla.

## Cevaplar

### Konu 1: Teknik yazı ve Distill tarzı anlatım

#### Önce hatırla

**Soru 1.** Hakemlerin ve okurların çoğu makaleye tek geçiş yapar (Keshav, Bölüm 2.1). Bu yüzden başlıklar tutarlı, özet kısa ve kapsamlı olmalıdır. Beş dakikada ana fikri anlatamayan yazı büyük olasılıkla okunmaz. Bu dersteki "önce sonuç" kuralı bu uyarının paragraf düzeyindeki karşılığıdır.

**Soru 2.** Tek sayı belirsizliği gizler. Ders 0008'in biçimi: "ortalama ± güven aralığı, tohum sayısı, test adı". Okur ± değerinin standart sapma mı (*s*), standart hata mı (SE = *s*/√*n*) olduğunu da bilmelidir. Bu derste aynı kuralı yazı tarafından ele alacağız: ± kaç basamakla yazılır, tabloya hangi satır eklenir?

**Soru 3.** Okunmaz. Tek değişken kuralı: iki koşul arasında yalnız bir şey değişir. Yazıda da aynı kural geçerlidir: bir paragraf tek fikir taşır, bir şekil tek bulguyu gösterir. İki fikri bir cümleye koyan yazar, iki bileşeni bir satırda çıkaran deneyci gibi davranır.

#### Kendini sına

**Soru 1: d)** Doğru: dördüncü biçim gürültüdür (noise), yani makale sayısının *çokluğu*: neyin okunmaya değer olduğunu ayırmak zorlaşır. Az makale bir borç biçimi olarak sayılmaz.

**Soru 2: b)** Doğru: *N*\* = (160 − 100)/(20 − 15) = 60/5 = 12. 60 yalnız pay farkıdır (`E_B − E_A`); 20, `U_A`'nın kendisidir. 12 okurdan sonra B toplam emeği düşürür.

**Soru 3: b)** Doğru: *s*'nin ilk anlamlı basamağı 4, ikinci ondalık basamakta; tek basamak: 0,04. Ortalama aynı basamağa: 3,14. *n* = 5'te *s* yaklaşık %35 belirsizdir; "0,0437" sahte kesinliktir. Ortalama ile *s*'yi farklı basamağa yuvarlamak (3,1 ya da 3) tutarsızdır.

**Soru 4: c)** Doğru: karşılaştırma bir tabloya bağlı ve büyüklüğü sayıyla verilmiş. Diğer üçü karşılaştırma içerir ("her zaman", "daha iyi", "kazanç") ama tablo, şekil ya da kaynak göstermez; ikincisi ayrıca belirsiz kelime ("önemli") taşır.

**Soru 5: a)** Doğru: editörler 2 Temmuz 2021'de bir yıllık, süresiz uzayabilecek bir ara duyurdu. Aradan önce incelemede olan iki GNN yazısı 2 Eylül 2021'de çıktı; ondan sonra yeni yazı yok. Yayımlanmış yazılar duruyor; bu ders onları örnek arşiv olarak kullanır. Yeni yazı gönderilecek bir yer değildir.

### Konu 2: Şekil üretimi: matplotlib ve excalidraw

#### Önce hatırla

**Soru 1.** *s* = 0,354 (tohumlar arası yayılım). SE = *s*/√5 = 0,158 (ortalamanın belirsizliği). `0,44 = t_(4,0,975)·SE = 2,776·0,158`: %95 t güven aralığının yarı genişliğidir. Üçü farklı büyüklüklerdir. Bu ders, şekilde hangisinin çizildiğini başlıkta yazmayı kural yapar.

**Soru 2.** Fark sütunu (Δ test): her koşulun tam modele göre farkı. Ders 0007'nin şekli her satırın farkını çubukla, tohumları noktayla gösterdi. Bu ders aynı fikri bir yayın stiliyle yeniden çizer: çubuk sıfırdan başlar, hata çubuğu eşli farkın %95 t aralığıdır, tek bulgu tek renkle vurgulanır.

**Soru 3.** Eksenler doğru adlandırılmış mı? Sonuçlar hata çubuğuyla verilmiş mi, yani sonuç istatistiksel olarak anlamlı mı? (Keshav 2007, Bölüm 2.2, madde 1.) Keshav bu hataların aceleyle yapılmış işi iyi işten ayırdığını yazar. Bu ders aynı iki soruyu yazar tarafından sorar: okur bu soruları sorduğunda şeklin cevabı hazır olmalı.

#### Kendini sına

**Soru 1: b)** Doğru: görünen boy *p* *W*/(72 *w*)'dir; DPI sadeleşir. 41,7 px PNG içindeki boydur; tarayıcı PNG'yi 700/2100 = 1/3 ölçeğe küçültür ve 13,9 px kalır. 4,7 makale sütununa küçültmede pt cinsinden sonuçtur; 27,8 px 200 DPI PNG içindeki boydur.

**Soru 2: b)** Doğru: protanopide kırmızı koni yoktur; turuncu ile yeşil aynı sarımsı-zeytin tona kayar (ΔE 4,6, eşik 10). Mavi bütün kiplerde ayrı kalır. Okabe-Ito'nun seri dörtlüsü (mavi, kızıl, yeşil, mor) en kötü kipte bile 17,0 uzaklıktadır.

**Soru 3: c)** Doğru: *s* = 0,354, SE = 0,158, `t_(4,0,975)·SE = 2,776·0,158 = 0,439`. Yazı belirsizliğin türünü ve *n*'yi söylemelidir; aksi hâlde okur çubuğun boyunu yorumlayamaz.

**Soru 4: d)** Doğru: ilk cümle bulgudur, sonra ne çizildiği ve belirsizliğin türü gelir. İlk iki seçenek bulguyu söylemez. Üçüncü seçenek kanıtsız ve abartılı bir iddiadır; EMA satırının aralığı sıfırı içerdiği için "bütün bileşenler katkı verir" denemez.

**Soru 5: a)** Doğru: kodda "none" 15,6 KB ve 14 `<text>`, "path" 36,1 KB ve 0 `<text>`. "path" taşınabilirdir ama yazı düzenlenemez. Makale gönderirken derleyicinin yazı tipini bulamayacağı durumda "path" ya da PDF daha güvenlidir.

### Konu 3: Manim ile algoritma animasyonu

#### Önce hatırla

**Soru 1.** Başlık tek cümlede bulguyu söyler; "Şekil 3: kayıp eğrisi" değil, "η = 0,52'de kayıp ıraksar" gibi. İki sürüm gerekir; çünkü okurun sayfası açık ya da koyu olabilir. Bu derste aynı kural animasyona geçer. Manim'in varsayılan arka planı siyahtır. Medium sayfası beyazdır. Arka plan rengini bilinçli seçersin.

**Soru 2.** *η* < 2/*λ*ₘₐₓ(*A*) koşulunda. Murphy PML1 §8.2.2.1, Denklem (8.20) bunu "ancak ve ancak" diye verir. Neden: her özvektör yönünde hata 1 − *ηλ*ᵢ ile çarpılır. Çarpanın mutlak değeri 1'i geçerse o yön büyür. Bu dersin ilk sahnesi bu eşiği canlandırır.

**Soru 3.** *s* = (*r*ₘₐₓ − *r*ₘᵢₙ)/(*q*ₘₐₓ − *q*ₘᵢₙ), *z* = round(*q*ₘᵢₙ − *r*ₘᵢₙ/*s*). Geri dönüş *r* = *s* (*q* − *z*). *z* bir tamsayıdır ve ızgaranın bir noktasıdır; *q* = *z* için *r* = 0 çıkar. Dolgu (padding) ve ReLU sıfırı bu yüzden hatasız taşınır. Bu dersin ikinci sahnesi *s* ve *z*'nin aralıkla nasıl değiştiğini gösterir.

#### Kendini sına

**Soru 1: b)** Doğru: `Transform` sonunda sahnede `a` kalır, yalnız biçimi `b`'ye dönmüştür. `b` sahneye hiç eklenmedi. `b` ile çalışmak istiyorsan `ReplacementTransform(a, b)` kullan.

**Soru 2: d)** Doğru: `Text` Pango ile çizilir; LaTeX istemez. `DecimalNumber` ve eksen sayıları içeride `MathTex` kullanır; LaTeX olmadan durur.

**Soru 3: c)** Doğru: *η*\* = 2/(*a* + *b*) = 2/10 = 0,2; *ρ*\* = (*κ* − 1)/(*κ* + 1) = 8/10 = 0,8. 2/9 kararlılık eşiğidir; orada *ρ* = 1. 1/9 dik yönü tek adımda sıfırlar ama yatay yön 8/9 ile yavaş kalır.

**Soru 4: a)** Doğru: *s* = 0,5, *z* = 2. 1,1/0,5 = 2,2 ⇒ 2 ⇒ *q* = 4 ⇒ *r̂* = 0,5·2 = 1,0. Hata 0,1 ≤ *s*/2.

**Soru 5: b)** Doğru: Medium GIF'i görsel olarak gösterir; MP4 doğrudan yüklenmez, bağlantıyla gömülür. GIF ses taşımaz. `-qh`'de geliştirmek her denemeyi yaklaşık yirmi kat yavaşlatır (4 kat kare, 5 kat piksel).

### Konu 4: Medium'da yayın ve okur büyütme

#### Önce hatırla

**Soru 1.** Tarih, soru, deney, sonuç, sonraki adım. Gözden geçirme 1-2 haftada bir yapılır (Schulman'ın önerisi). Bu derste aynı düzeni yazılarına uygulayacağız: her hafta istatistikleri bir CSV'ye girer, haftalık gözden geçirmede okunma oranını hesaplar ve bir sonraki yazı için karar verirsin.

**Soru 2.** SE(*p̂*) = √(*p̂*(1 − *p̂*)/*N*). Standart sapma tek bir denemenin yayılımıdır (Bernoulli için √(*p*(1 − *p*))); standart hata, *N* denemeden hesaplanan oranın belirsizliğidir ve √*N* ile küçülür. Bu derste "deneme" bir görüntülenmedir, "başarı" bir okunmadır.

**Soru 3.** Başlık bulguyu tek cümlede söyler ("okunma oranı 12 haftada 0,35'ten 0,40'a çıktı"), şeklin içeriğini saymaz. Medium SVG ve HTML kabul etmez; şekil PNG olarak girer (yol haritasının pilotunda açık tema, 1400 piksel genişlik, 2× ölçek seçildi; `asama-3/YAZI-PLANI.md`). Bu dersin iki grafiği 1400 piksel genişlikte üretilir (8 inç × 175 dpi).

#### Kendini sına

**Soru 1: b)** Doğru: Önerme 1'e göre dönemin oranı toplam okunma / toplam görüntülenmedir: 135/360 = 0,375. Düz ortalama 10 görüntülenmeli günü 300 görüntülenmeli günle eşit sayar. En yüksek ve ortanca değer ise dönemi özetlemez.

**Soru 2: c)** Doğru: en çok 5 etiket. Yol haritası üçünü sabit ("Derin Öğrenme", "Yapay Zeka", "Türkçe"), ikisini konuya özgü seçer.

**Soru 3: d)** Doğru: *p̂* = 0,25; √(0,25·0,75/200) = √(0,0009375) = 0,0306. 0,25 oranın kendisidir. 0,0009 karekökü alınmamış varyanstır. 0,0600 yaklaşık 1,96·SE, yani aralığın yarı genişliğidir.

**Soru 4: a)** Doğru: birinci başlıkta yöntem (Kalman filtresi, NumPy ile yazmak) ve okurun kazancı (kutu titremesinin nasıl azaldığı) var. İkincide ikisi de yok. Üçüncüde yöntem yok ve ölçülmemiş bir söz var. Dördüncü dizi dışında anlamsızdır.

**Soru 5: c)** Doğru: 1,96²·0,35·0,65/0,02² = 3,8416·0,2275/0,0004 = 2184,9; yukarı yuvarla: 2185. 547 *h* = 0,04 içindir; 8740 *h* = 0,01 içindir. 1115, *z*² yerine *z* yazma hatasıdır.

### Konu 5: Proje: üretim projesinden teknik yazı yayımlamak

#### Önce hatırla

**Soru 1.** Sorun, sezgi, matematik, kod, ölçüm, sınırlar, kaynaklar. Donanım ve sürüm satırını ölçüm parçası ister: tablo ya da grafiğin altında hangi donanım, hangi sürüm. Bu derste taslak bu yedi parçayla kurulur (Bölüm 4).

**Soru 2.** Okunma oranı = okunma / görüntülenme. Bir dönemin oranı, dönemin toplamlarının oranıdır: Σ *o*ₜ/Σ *g*ₜ. Günlük oranların ortalaması değildir (Bölüm 10.2 bunun nedenini türetir). Medium bir yazıya en çok 5 etiket verir.

**Soru 3.** Holm: p değerlerini küçükten büyüğe sırala; *i*'inci değeri (*m* − *i* + 1) ile çarp; dizi azalmasın diye birikimli en büyüğü al; 1'in üstünü 1'e kes. 0,004·4 = 0,016; 0,011·3 = 0,033; 0,031·2 = 0,062; 0,40·1 = 0,40. İlk ikisi anlamlıdır. Bu derste karar kuralı aynı düzeltmeyi kullanır (Bölüm 11).

#### Kendini sına

**Soru 1: c)** Doğru: dönem oranı toplamların oranıdır: (30 + 9)/(100 + 10) = 39/110 = 0,3545. Bu, günlük oranların görüntülenmeyle ağırlıklı ortalamasıdır: 100/110·0,3 + 10/110·0,9 = 0,3545 (Bölüm 10.2). 0,6 düz ortalamadır; 10 görüntülenmeli güne 100'lük günle aynı ağırlığı verir.

**Soru 2: b)** Doğru: *p̂* = 0,4; *p̂*(1 − *p̂*)/*N* = 0,24/600 = 0,0004; SE = √(0,0004) = 0,02; yarı genişlik 1,96·0,02 = 0,0392 (Bölüm 10.3). 0,0004 varyanstır, kökü alınmamıştır.

**Soru 3: d)** Doğru: 74 karakter, arama terimi başta, kazanç somut sayı. Birinci başlık 100 karakteri aşar ve arama terimi yoktur. "ECE Nedir?" kısadır ama arama terimi yoktur ve kazanç söylemez. Üçüncüsünde "model kalibrasyonu" ifadesi geçmez; "her şey" de belirsiz bir vaattir.

**Soru 4: a)** Doğru: *S*₃₀ = 200 (1 − 0,5³⁰)/(1 − 0,5) ≈ 400; 1. gün 200; pay ≈ 0,5 = 1 − *r* (Bölüm 10.1). %3,3 her günün eşit olduğunu varsayar; sönümlü modelde doğru değildir.

**Soru 5: c)** Doğru: kural iki eşik ister: |*z*| ≥ 1,96 ve Holm *p* < 0,05 (Bölüm 11). Üçüncü sırada çarpan *m* − *i* + 1 = 4 − 3 + 1 = 2'dir; 0,062 eşiğin üstündedir. Bu, kodun çıktısındaki durumdur (Holm *p* = 0,0623).

## Ders özeti

- İlk taslak 240 dakikada biter, okur başına anlama süresi 30 dakikadır; şekil ve ara adımlar 360 dakikaya çıkarır ve süreyi 24 dakikaya indirir. Başabaş *N*\* = 120/6 = 20 okurdur. *N* = 500 okurda net kazanç 2880 dakika, yani 48 saattir. Beş gecikme ölçümü 12,7 ± 0,3 ms (*n* = 5) olarak raporlanır.
- *w* = 7 in ve *ρ* = 200 ile Medium'daki küçük yazı 13,89 px görünür. #0072B2'nin beyaza kontrastı 5,185'tir. Şekil başlığı tek cümlelik bulgudur; hata çubuğunun neyi gösterdiği yazılır.
- Gradyan inişinde *η* = 0,40 için kayıp 4 → 1,44 → 0,5184 olur; oran 0,36'dır. Eşik 2/*b* = 0,50'dir. 3 bitlik nicemlemede *s* = 0,5 ve *z* = 2'dir; aralık daralınca *s* = 0,3571 olur ve 2,4 kırpılır.
- Üç günlük örnekte oran 0,3500 ve 0,3833'tür; SE 0,031384, aralık [0,3218; 0,4448], gereken görüntülenme 1025'tir. Oranların ortalaması 0,3, oranların oranı 0,325'tir.
- 7 günlük beklenen görüntülenme *S*₇ = 212,4375'tir. *p̂* = 0,325 ve *N* = 80 için SE = 0,052366 ve aralık [0,2224; 0,4276] çıkar. İki oran farkında *z* = −1,1945'tir; fark gürültüden ayrılmaz. Holm dört *p* değerini 0,0039, 0,0107, 0,0312 ve 0,4028 ile sınar.

## Gezinme

- Önceki ders: Derin Öğrenme 9.3 — Açık kaynak ve Kaggle (yakında)
- Sonraki ders: yok
- Aşama dizini: [Derin Öğrenme 9 — Araştırma becerisi ve teknik yazarlık: dizin](https://rose-omer.github.io/ml-yol-haritasi/asama-9/index.html)
- Kod (depo): [https://github.com/rose-omer/ml-yol-haritasi](https://github.com/rose-omer/ml-yol-haritasi)

## Kaynaklar

Kaynak 1: [C. Olah, S. Carter. Research Debt. Distill, 2017](https://distill.pub/2017/research-debt/) — Konu 1: giriş (dağa tırmanma benzetmesi); "The Debt" (dört biçim: kötü anlatım, sindirilmemiş fikir, kötü soyutlama ve gösterim, gürültü); "Interpretive Labor" (açıklama ve anlama emeğinin takası; adım 6'daki modelin dayanağı); "Clear Thinking"; "Research Distillation"; "An Ecosystem for Distillation". Yazının bölümleri numarasızdır; adlarıyla verildi.

Kaynak 2: [Distill yazım kılavuzu (guide)](https://distill.pub/guide/) — Konu 1: şablon, kaynak gösterme, dipnot, denklem (MathJax/KaTeX), diyagram (durağan şekil için vektör araçları, etkileşimli şekil için D3.js), yerleşim.

Kaynak 3: [Distill Hiatus, 2 Temmuz 2021](https://distill.pub/2021/distill-hiatus/) — Konu 1: bir yıllık, süresiz uzayabilecek ara; gerekçeler; yayımlanmış yazıların durumu.

Kaynak 4: [R. Thomas. Why you (yes, you) should blog. 2017](https://medium.com/@racheltho/why-you-yes-you-should-blog-7d2544ac1045) — Konu 1: yazmanın öğrenmeye ve görünürlüğe katkısı; "altı ay önceki kendin için yaz" önerisi. Gerekçelerin özeti aynı yazarın fast.ai yazısında da var ("Making Peace with Personal Branding", Aralık 2017), ve o yazı bu yazıya bağlantı verir.

Kaynak 5: [S. Keshav. How to Read a Paper. ACM SIGCOMM CCR 37(3), 2007](https://doi.org/10.1145/1273445.1273458) — Konu 1: Bölüm 2.1: okurların çoğu tek geçiş yapar; yazar için tutarlı başlık ve kısa özet uyarısı (Ders 0001).

Kaynak 6:  — Konu 1: K. P. Murphy. Probabilistic Machine Learning: An Introduction (PML1) — Bölüm 2.7, denklem (2.142) Gamma dağılımının varyansı, (2.144) `χ_ν^2`'nin Gamma olarak tanımı (adım 10.2).

Kaynak 7:  — Konu 1: Yol haritası README'si, "Medium yayın planı → Yazı şablonu" ve "Yayın kuralları"; `asama-3/NOTES.md`, "Gösterim kuralları" tablosu.

Kaynak 8: [Matplotlib belgesi](https://matplotlib.org) — Konu 2: "Quick start guide" (Figure, Axes, Axis, Artist ayrımı; nesne yönelimli ve pyplot arayüzü); "Customizing Matplotlib with style sheets and rcParams" (`rcParams`, `rc_context`, `style.use`); "Arranging multiple Axes in a Figure" (`subplots`, `GridSpec`) ve "Constrained layout guide"; "Choosing Colormaps" (nitel, sıralı, ıraksak haritalar; `viridis`, `cividis`); API: `Figure.savefig` (`dpi`, `bbox_inches`, `transparent`, `format`), `Axes.errorbar`, `Axes.fill_between`, `svg.fonttype` ayarı. Konu 5: `rcParams`, `savefig` (DPI ve piksel genişliği), `errorbar`.

Kaynak 9: [Excalidraw](https://excalidraw.com) — Konu 2: sahne dosyası (`.excalidraw`, JSON), ızgara, bağlı oklar, PNG/SVG dışa aktarma ve sahneyi gömme seçeneği.

Kaynak 10: [Medium yardım merkezi](https://help.medium.com) — Konu 2: görsel ekleme ve yerleşim seçenekleri. Bu sitenin Medium kuralları: `asama-3/YAZI-PLANI.md` ("Medium'un sınırları ve karşılığı", "Kurallar"). Konu 5: yayın akışı, etiketler, istatistik sayfası ve alanların tanımı. Tanımlar zamanla değişir; yayın günündeki tanımı oku ve CSV'ye not et.

Kaynak 11:  — Konu 2: Keshav. How to Read a Paper. ACM SIGCOMM CCR 37(3), 2007 — Bölüm 2.1 (çoğu okurun tek geçişi), Bölüm 2.2 madde 1 (şekil, eksen adı, hata çubuğu denetimi).

Kaynak 12: [Manim Community belgesi](https://docs.manim.community) — Konu 3: kurulum (Installation; yerel kurulum ve LaTeX), hızlı başlangıç (Quickstart: `Scene`, `construct`, `play`), başvuru kılavuzu (Reference Manual: `Mobject`, `VMobject`, `Text`, `MathTex`, `Create`, `Transform`, `ReplacementTransform`, `FadeIn`, `ValueTracker`, `always_redraw`, `Axes.plot`, `MovingCameraScene`, `Scene.add_sound`, `Scene.next_section`) ve komut satırı bayrakları. Bu dersteki bayrak ve varsayılan değerleri kurulu 0.22.1 sürümünün `manim render --help` çıktısından ve kaynak kodundan doğrulandı.

Kaynak 13:  — Konu 4: Medium yardım merkezi (dağıtım, etiketler, yayınlar, istatistikler) — [help.medium.com](https://help.medium.com). Kullanılan yerler: yayın akışı (taslak, başlık, alt başlık, kapak görseli, en çok 5 etiket), yayınlara gönderim, istatistik sayıları (görüntülenme, okunma, okunma oranı). Not: bu ders yazılırken sayfaya otomatik erişim engellendi (HTTP 403); arayüze özgü tanımlar yayımlamadan önce buradan doğrulanır.

Kaynak 14:  — Konu 4: Towards AI katkı sayfası — [towardsai.com/contribute](https://towardsai.com/contribute/) (1 Aralık 2026'da okundu). Level Up Coding, "How to get published on Level Up Coding" — [levelup.gitconnected.com](https://levelup.gitconnected.com/how-to-get-published-on-gitconnected-dac547ef556b) (tarihsiz; doğrudan erişim engellendi, HTTP 403). Kullanılan yer: Bölüm 5, iki yayının gönderim kuralları.

Kaynak 15:  — Konu 4: Murphy, K. P. Probabilistic Machine Learning: An Introduction (PML1). MIT Press. Bölüm 4.2.3 (Bernoulli için en büyük olabilirlik, Denklem 4.25: *θ̂*ₘₗₑ = *N*₁/(*N*₀ + *N*₁)); Bölüm 4.7.4 (normal yaklaşımlı güven aralığı, Denklem 4.227); Bölüm 4.7.5 (güven aralığının yorumu; Bernoulli için Wald aralığı büyük *N*'de ve uç olmayan oranda bile kötü davranabilir).

Kaynak 16:  — Konu 4: Yol haritası `README.md`, "Medium yayın planı": yazı dizileri, yazı şablonu, yayın kuralları (haftada bir yazı; yazı ↔ depo; başlık = yöntem adı + okurun kazancı; dizi içi bağlantı; İngilizce çeviri ve Towards AI, Level Up Coding; şekli kendin üret; her 10 yazıda özet).

Kaynak 17:  — Konu 4: `asama-3/YAZI-PLANI.md`: adlandırma ve etiketler, önizleme başlığı 100 karakter, 24 saatte 5 yazı sınırı, içe aktarma ve Gist yolu, PNG şekil kuralı.

Kaynak 18:  — Konu 4: Ders 0005 (araştırma günlüğü ve haftalık gözden geçirme), Ders 0008 (standart hata, güven aralığı, testler), Ders 0013 (yayın kalitesinde şekil ve şekil başlığı).

Kaynak 19:  — Konu 4: Aşama 3, Ders 0030 ([deney takibi ve yeniden üretilebilirlik](../../asama-3/lessons/0030-deney-takibi-yeniden-uretilebilirlik.html)): `tohum_sabitle`.

Kaynak 20: [Deisenroth, Faisal, Ong — Mathematics for Machine Learning](https://mml-book.github.io/book/mml-book.pdf) — Konu 5: (taslak 2024-01-15). §6.4.4, denklem 6.46-6.51 (toplamın ve farkın beklenen değeri ve varyansı, afin dönüşüm; PDF s. 199-200); Örnek 6.9, denklem 6.95-6.97 (binom dağılımı, beklenen değer *Nμ*, varyans *Nμ*(1 − *μ*); PDF s. 212).

Kaynak 21:  — Konu 5: Excalidraw — `.excalidraw` sahne dosyası (JSON) ve PNG dışa aktarma.

Takıldığın adımı yorumlara yaz; ders numarasını ve adımı belirt.
