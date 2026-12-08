# Derin Öğrenme 9.2 — Araştırma yönü, yeniden üretme ve deney tasarımı: araştırma günlüğü, yeniden üretme, ablation, istatistik, proje

Derin Öğrenme Türkçe · Aşama 9 · Ders 9.2 · Okuma süresi: yaklaşık 281 dk

**Bu dersin sonunda:**

- Hamming, Schulman ve Karpathy'nin araştırma yönü önerilerini kendi işine uygular, bir üretim probleminden ölçülebilir bir araştırma sorusu çıkarır, küçük ve hızlı deneyin neden önce geldiğini olasılıkla gösterir, araştırma günlüğü tutarsın.
- Yeniden üretme ile tekrarlamayı ayırır, makaleden eksiksiz ayar tablosu çıkarır, ek ile resmî kod çelişince karar kuralı uygular, hatayı sabit bir sırayla arar, hedefe uzaklığı dört sayıyla raporlarsın.
- Her deneyi bir soruya bağlar ve beklentiyi koşudan önce sayıyla yazar, üç ablation türünü doğru soruya uygular, iki bileşenin etkileşimini 2×2 tam faktöriyel tasarımla ölçer, adil karşılaştırma kurar, deney matrisini YAML'da önceden yazıp bütçelersin.
- Tohum varyansının kaynaklarını sayar, standart sapma ile standart hatayı ayırır, t dağılımıyla ve bootstrap ile güven aralığı kurar, eşli t testi ve Wilcoxon testiyle karşılaştırır, etki büyüklüğünü p-değerinden ayırır, Holm düzeltmesini uygular, sonucu "ortalama ± güven aralığı, tohum sayısı, test adı" biçiminde raporlarsın.
- Seçilen planı küçük kopya olarak yürütür, modeli 5 tohumla eğitir, hedefin yüzde kaçına ulaştığını, güven aralığını ve GPU saatini raporlar, üç ablation tablosu kurar, bulguları bir Medium taslağına çevirirsin.
- Her konunun Python kodunu çalıştırır, çıktısını elle hesapladığın sayılarla karşılaştırırsın.

## Bu derste

- Konu 1: Araştırma yönü ve araştırma günlüğü
- Konu 2: Makale yeniden üretme
- Konu 3: Deney tasarımı ve ablation
- Konu 4: Deney sonuçlarının istatistiksel karşılaştırması
- Konu 5: Proje: bir makalenin ana sonucunu yeniden üretmek

## Konu 1: Araştırma yönü ve araştırma günlüğü

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 0001).** Makale okuma notu şablonunun beş alanı nedir?

**Soru 2 (Ders 0004).** Bir yeniden üretme planı hangi beş alanı içerir?

**Soru 3.** Soru 3 (Aşama 3, Ders 0030): Tek tohumla (seed) verilen bir sonuç neden risklidir? `tohum_sabitle` ne yapar?

### Neden gerekli

Mühendis olarak çoğu gün iç döngüde (inner loop) geçer: verilen problemi çözersin. Araştırma bir adım daha ister: hangi problemin çözülmeye değer olduğunu seçmek. Karpathy buna dış döngü (outer loop) der. İç döngü problemi çözmektir; dış döngü çözülmeye değer ve çözülmeye hazır problemi bulmaktır (Karpathy 2016, "Research topics: An exercise in the outer loop").

Dış döngüdeki hata pahalıdır. Schulman'ın gözlemi: hem çok zeki hem çok çalışkan insanlar bile önemsiz problem üzerinde çalıştıkları için büyük iş çıkaramaz (Schulman 2020, "Aim High, and Climb Incrementally Towards High Goals"). Hamming aynı şeyi daha sert söyler: önemli problem üzerinde çalışmıyorsan önemli iş yapman olası değildir (Hamming 1986).

İkinci sorun hafızadır. Üç hafta önce hangi hiperparametrenin işe yaradığını, hangi fikrin neden bırakıldığını unutursun. Schulman 5 yıl doktora ve 2 yıl OpenAI boyunca her gün bir araştırma günlüğü (research notebook) tuttu ve bunu çok yararlı bulduğunu yazar (Schulman 2020, "Keep a Notebook, and Review It").

Bu ders üç şey verir:

- **Yön:** üç kaynaktan problem seçme ölçütleri ve bir üretim probleminden araştırma sorusu çıkarma yöntemi.
- **Hız:** küçük ve hızlı deneyin neden önce geldiğini gösteren basit bir olasılık modeli.
- **Hafıza ve karar:** günlük şablonu, haftalık gözden geçirme ölçütleri ve önceden yazılmış bir yön değiştirme kuralı.

**Kaynak notu.** Üç kaynak deneme (essay) türündedir; numaralı bölüm ya da denklem içermez. Atıflarda yazının kendi bölüm başlığını tırnak içinde veriyoruz. Dersteki sayısal modeller (Bölüm 7 ve 8) bu derse aittir; kaynakların sözünü sayıya çeviren yardımcı araçlardır.

### Sezgi

Araştırmayı iki iç içe döngü olarak düşün. İç döngü hızlıdır: soru → küçük deney → günlük kaydı. Bir gün içinde birkaç kez döner. Dış döngü yavaştır: her 1-2 haftada bir günlüğü okur, kararı verirsin. Karar üç yoldan birini seçer:

- **Devam:** sinyal var ya da bütçe sürüyor. İç döngüye dön.
- **Yeniden çerçevele:** soruyu biraz değiştir. Hamming'in yolu: çözemediğin problemde "neden çözülmüyor" sorusunu sor.
- **Yön değiştir:** bütçe bitti, sinyal yok. Problem listesine dön, başka problem seç.

![Araştırma döngüsü: problem listesi, soru, küçük deney, günlük, gözden geçirme ve üç yollu karar](gorsel/k1-sek-01.png)

*Şekil 1. Araştırma döngüsü. Mavi kutular (soru, küçük deney, günlük kaydı) iç döngüdür ve günde birkaç kez döner. Gözden geçirme (yeşil) dış döngünün girişidir. Karar üç oktan birini seçer: devam (küçük deneye), yeniden çerçevele (soruya), yön değiştir (problem listesine).*

Bir benzetme: günlük, eğitim sırasındaki kayıp eğrisidir; gözden geçirme ise doğrulama adımıdır. Kayıp eğrisine bakmadan eğitimi 100 epoch sürdürmezsin. Günlüğe bakmadan da bir projeyi aylarca sürdürmemelisin.

### Yöntem: adım adım yapı ve ölçütler

Bu ders bir beceri dersidir. Bölüm 1-6 yöntemin yapısını ve ölçütlerini verir. Bölüm 7 küçük deney için, Bölüm 8 yön değiştirme eşiği için tam türetme içerir. Tohum gürültüsünün tam istatistiği (t dağılımı, bootstrap, testler) Ders 0008'dedir; burada yalnız kaba bir eşik kurulur.

#### 1. Hamming: "You and Your Research" (1986)

Richard Hamming bu konuşmayı 7 Mart 1986'da Bell Communications Research (Bellcore) kolokyumunda yaptı; konuşma J. F. Kaiser tarafından metne döküldü. Hamming 30 yıl Bell Labs'ta çalıştı. Soru şudur: neden bazı bilim insanları önemli iş yapar, çoğu yapmaz? Dört öneri bu dersin konusudur.

1. **Önemli problem listesi.** Büyük bilim insanları alanlarında 10 ile 20 arasında önemli problem bilir ve bunlara bir saldırı yolu (attack) arar. Yeni bir fikir çıkınca "bu şu probleme dokunur" der ve ona yönelir. Hamming'in tanımı kritiktir: problemi önemli yapan sonucunun büyüklüğü değildir; makul bir saldırı yolunun olmasıdır. Zaman yolculuğu, ışınlanma ve yerçekimi karşıtlığı büyük ödül getirirdi ama saldırı yolu olmadığı için "önemli" değildir.
2. **Büyük düşünce zamanı.** Hamming, John Tukey ve başkalarının ısrarıyla "Great Thoughts Time" uyguladı: Cuma öğle yemeğinden sonra yalnız büyük sorular konuştu ("bilgisayarlar bilimi nasıl değiştirecek?"). Bunu zamanının yüzde 10'u olarak verir. Bu zaman, problem listesini güncel tutan zamandır.
3. **Açık kapı.** Kapısı kapalı çalışan bugün ve yarın daha çok iş çıkarır. Ama 10 yıl sonra hangi problemin değerli olduğunu tam bilemez; "biraz yanlış şey" üzerinde çalışır. Kapısı açık çalışan çok kesilir, ama dünyanın neyi önemsediğine dair ipucu toplar. Hamming bunu nedensellik olarak değil, iyi bir korelasyon olarak sunar. Mühendis için karşılığı: kullanıcının, saha ekibinin ve müşterinin şikâyetini duymak.
4. **Cesaret.** Önemli problemi çözebileceğine inanırsan çözebilirsin; inanmazsan neredeyse kesin çözemezsin. Hamming'in örneği Shannon'dır: iyi bir kod kuramayınca "ortalama rastgele kod ne yapar?" diye sordu ve ortalamanın iyi olduğunu, dolayısıyla en az bir iyi kodun var olduğunu kanıtladı.
5. **Problemi yeniden çerçeveleme (reframing).** Hamming'in en çok örnek verdiği beceri budur.  *Kusuru varlığa çevirmek:* programcı yetmiyordu; Hamming "makineler programı kendisi yazamaz mı?" diye sorup otomatik programlamaya erken geçti. *Problemi biraz değiştirmek:* analog bilgisayarın yapamadığı bir integrali sayısal makinede çözüyordu. Asıl problemin "cevabı bulmak" değil, "sayısal makinenin analog makineyi kendi alanında yendiğini kuşkusuz göstermek" olduğunu fark etti. Yöntemi yeniden kurdu; sonuç yıllarca "Hamming'in yöntemi" diye anıldı. *Tek problem yerine sınıf:* art arda tek problem çözmek yerine gelecek yılın problemlerini de çözecek yöntemi hazırlamaya karar verdi. *Çözemediğini çalışmak:* çözülemeyen problemde "neden çözülmüyor" sorusu çoğu zaman kendisi önemli bir sonuçtur.

#### 2. Schulman: "An Opinionated Guide to ML Research" (2020)

John Schulman bu rehberi Aralık 2017'de OpenAI Fellows programı için yazdı; blogunda 24 Ocak 2020'de yayımladı. Ona göre başarının üç anahtarı vardır: doğru problem üzerinde çalışmak, sürekli ilerlemek ve sürekli kişisel gelişim.

**2a. Hedef odaklı ve fikir odaklı araştırma.**

![Tablo](gorsel/k1-tab-01.png)

Schulman çoğu kişiye hedef odaklı araştırmayı önerir. Kendi örneği: doktorasının ikinci yarısında hedefi, bir 3B robotun pekiştirmeli öğrenmeyle sıfırdan koşmayı öğrenmesiydi. DQN Atari sonuçları çıkınca çoğu kişi Q-öğrenmeye yöneldi. Schulman Q-öğrenmeyi kendi hedefi için uygun bulmamıştı; politika gradyanında kaldı. Bu yol TRPO, GAE ve sonra PPO'ya götürdü. Ders: farklı bir hedef seni farklı fikirlere götürür.

**Genel çözüm kısıtı.** Hedef odaklı araştırmanın tuzağı hedefi fazla harfiyen almaktır. Her yeteneği ilginç olmayan, alana özel bir hileyle elde etmenin bir yolu vardır. Schulman aramayı başka problemlere de uygulanabilecek genel çözümlerle sınırlar. Mühendis için karşılığı: üretimdeki problemi çözerken yöntemi yalnız bu kameraya, bu sahneye bağlama.

**2b. Problem seçme ve zevk (taste).** Doğru problemi seçme becerisi ham teknik beceriden daha önemlidir. Bu beceri hangi fikirlerin yaşayıp hangilerinin unutulduğunu izleyerek gelişir. Schulman dört hızlandırıcı verir: (1) çok makale oku ve eleştirel değerlendir; (2) benzer konuda çalışan bir grupta çalış; (3) deneyimli araştırmacıdan konu önerisi iste ("fikirler ucuzdur"; beceri, hangisini seçtiğinde ve nasıl uyguladığındadır); (4) hangi araştırmanın yararlı olduğu üzerine düşün: kuram ne zaman işe yarar, deneysel sonuç ne zaman aktarılır, alanın eğilimi ne?

**Yükseğe hedefle, adım adım tırman.** Her projeye başlarken sor: olası kazanç yüzde 10 mu, 10 kat mı? Yüzde 10'luk artımlı (incremental) iş, ancak büyük bir hedefin parçası olduğunda değerlidir. Schulman'ın örneği AlexNet makalesidir: radikal yeni bileşen yoktur; birçok küçük iyileştirme üst üste konup beklenmedik bir sonuca ulaşılır. Artımlı yöntemin karmaşıklığı kazancıyla orantılı olmalı: yüzde 10 kazanç 2 satır kod, yüzde 50 kazanç 10 satır kod gibi (Schulman bu sayıların yalnız örnek olduğunu açıkça yazar).

**2c. Kişisel gelişim.** Zamanın bir kesrini o anki projeye değil, genel ML bilgisine ayır; yoksa bilgin günlük işin gerektirdiği düzeyde düzleşir. Yollar: ders kitabı, doktora tezi ve makale okumak; makaledeki algoritmaları yeniden yazmak. Kariyerin başında zamanı kitaplar ve makaleler arasında yaklaşık eşit böl. Kitap, makaleden çok daha yoğun bilgi verir: onlarca yılın fikrini doğru sırada ve tek gösterimle sunar. Tezlerin giriş ve sonuç bölümleri bir uzmanın alanı birleştiren görüşünü verir. Başlangıçta makaleleri yeniden üretmek çok öğreticidir: hedef sayı bilindiği için geri bildirim hızlıdır (Ders 0006 ve 0009 bunu yapar).

#### 3. Karpathy: "A Survival Guide to a PhD" (2016)

Andrej Karpathy bu yazıyı 7 Eylül 2016'da blogunda yayımladı. Yazı doktora öğrencisine seslenir; üç bölümü mühendise de doğrudan uyar.

**3a. Problem seçimi.**

- **Zevk gelişir.** Karpathy doktoraya "berbat bir zevkle" başladığını yazar; ilk yıllardaki notları bunu gösterir. Zevk pratik ve çıraklıkla gelişir.
- **Verimli zemin (fertile ground).** Makaleler birbirinin üzerine kurulur; birkaç adım ileriyi düşün: bu problemin arkasında ek iş için yer var mı?
- **Hırslı ol: zorluk doğrusal ölçeklenmez.** Karpathy'nin deneyiminde 10 kat daha önemli bir problem en çok 2-3 kat daha zordur. 10 kat hedef seni ilk ilkelerden düşünmeye zorlar.
- **Hırslı ama saldırı yolu olan.** Karpathy burada Hamming'i alıntılar: önemli problem, saldırı yolu olan problemdir (Bölüm 1).
- **Olumsuz örnekler.** Var olan bir yöntemi daha karmaşık yapıp bir ölçütte yüzde 2 kazandıran "artımlı" makale. Kabul edilme şansı yüksektir ama etkisi düşüktür. "Havadaki sıradaki mantıklı adımı ben yapayım" ya da "kolay bir poster olur" düşüncesi de kötü işarettir.
- **"X'i yapan kişi".** Hedef, sonunda hızlı anlatılabilen bir alanın sahibi olmaktır: "o, X'i yapan kişi".

**3b. Yazma.** Yazmaya başlamadan önce makalenin *tek* çekirdek katkısını belirle. Katkılar toplanmaz: Karpathy kendi video sınıflandırma makalesine ikinci, küçük bir katkı ekledi; bu makaleyi sulandırdı ve kimse ilgilenmedi. Varsayılan yapı: Giriş, İlgili Çalışma, Model, Deneyler, Sonuç. Her paragraf ilk cümlesindeki tek bir noktayı destekler. Kaçınılacak hata "çamaşır listesi"dir (laundry list): "önce X yaptık, sonra Y, sonra Z". Her adım gerekçelendirilir: neden X? Seçenekler neydi? Makale kronolojik notların LaTeX'e çevirisi değildir. Bu son cümle günlük ile makale arasındaki farkı da söyler: günlük kronolojiktir, makale değildir.

**3c. Verimlilik.** Yazıda "verimlilik" başlıklı bir bölüm yoktur; ama üç alışkanlık doğrudan verimlilik üzerinedir:

- **Son tarihten 2 hafta önce iç son tarih.** Karpathy'nin danışmanı Fei-Fei Li, son tarihten 2 hafta önce bütün son deneyleri içeren en az 5 sayfalık bir taslak ister ve onu dış hakem süreciyle aynı formla değerlendirtir. Makalenin tamamını erken yazmak, eksik kritik deneyleri ortaya çıkarır.
- **Kodu yayımla.** Yayımlama kararı daha iyi kodlama alışkanlığına, birim testine ve belgelemeye zorlar; uzun vadede zaman kazandırır. Bağımlılık sorunları için Docker kabı önerir.
- **Gelecekteki sen için yaz.** Birkaç ay sonra kendi kodunda kaybolursun. Karpathy her deposuna, kodun nasıl çalıştığını ve nasıl çalıştırıldığını anlatan ayrıntılı bir `readme.txt` yazmayı alışkanlık edindi. Araştırma günlüğü aynı işi deneyler için yapar.

Karpathy uzmanlık süresini de hesaplar: 5 yıl × 260 iş günü × 8 saat = 10 400 saat. Seçtiğin alanda bu kadar saat geçireceksin; seçimi buna göre yap.

#### 4. Araştırma günlüğü: Schulman'ın önerisi ve şablon

Schulman'ın uygulaması üç parçadır:

1. **Her gün bir kayıt.** Ne yaptığını, aklına gelen fikirleri ve deney sonuçlarını (şekil ve tablo yapıştırarak) yazar.
2. **Her 1 ya da 2 haftada gözden geçirme.** Bütün günlük kayıtları okur, bir özete sıkıştırır. Özetin bölümleri: deney bulguları, içgörüler (kendinden, arkadaşlarından, okuduklarından), kod ilerlemesi (ne yazıldı), sonraki adımlar / gelecek iş.
3. **Önceki haftanın takibi.** Gözden geçirmeden sonra önceki haftaya bakar: o hafta düşündüğü her şeyin takibini yaptı mı? Bazı bilgileri başka notlara taşır; örneğin arka plana atılan fikirleri (backburner) ayrı bir listede tutar.

Schulman günlüğün üç yararını sayar: (1) fikir geldiği anda yazılır; gözden geçirmede eksik parça sonradan tamamlanır. (2) Deney sonuçları tek yerde durur; hangi hiperparametrenin fark yarattığı unutulmaz. (3) Zaman kullanımı izlenir: "geçen hafta nereye gitti?" sorusu yanıtlanır; aylar içinde fikirler arasında çok atlayıp yarım projeler biriktirdiğin görülür.

**Şablon.** Bu yol haritasının şablonu Schulman'ın önerisinin sabit alanlı bir uyarlamasıdır. Beş alan zorunludur; üç alan karar ölçütleri için eklenir.

![Tablo](gorsel/k1-tab-02.png)

Neden sabit alan? Schulman serbest metin yazar. Sabit alan iki şey kazandırır: gözden geçirme ölçütleri (Bölüm 8) betikle hesaplanır; eksik alan (ör. sonucu yazılmamış deney) hemen görünür.

#### 5. Mühendis için uyarlama: üretim probleminden araştırma sorusu

Mühendisin problem listesi hazırdır: üretimdeki şikâyetler. Hamming'in "açık kapı"sı burada saha ekibi ve kullanıcıdır. Ama şikâyet araştırma sorusu değildir. Beş adımlı bir dönüşüm uygula:

![Üretim belirtisinden araştırma sorusuna beş adım](gorsel/k1-sek-02.png)

*Şekil 2. Üretim belirtisinden araştırma sorusuna. Belirti (turuncu) ölçülemez. Metrik, koşul ve yöntem eklenince soru (yeşil) ölçülebilir olur ve bir beklenti ile bütçe taşır.*

1. **Belirtiyi yaz.** Kullanıcının kendi sözüyle: "gece çok yanlış alarm var".
2. **Metriğe çevir.** Belirtiyi ölçen bir sayı ve sabit bir değerlendirme kümesi seç: saat başına yanlış alarm, gece doğrulama kümesinde AP50. Metrik yoksa soru yoktur.
3. **Koşulu daralt.** Hata analizi yap: hatalar hangi alt kümede toplanıyor? (gece, IR, düşük ışık, belirli bir kamera). Koşul, sorunun geçerli olduğu alandır.
4. **Yöntemi ve temel çizgiyi seç.** Tek bir değişiklik (Ders 0007'deki tek değişken kuralı) ve onu karşılaştıracağın temel çizgi (baseline).
5. **Beklenti ve bütçe yaz.** Deneyden önce: "en az +2 AP50 bekliyorum; 2 hafta ve 20 GPU saati harcarım". Beklenti, sonucu yorumlamanın ölçüsüdür. Bütçe, yön değiştirme kararının girdisidir (Bölüm 8).

**Genelleme denetimi.** Schulman'ın genel çözüm kısıtını (Bölüm 2a) uygula: Y yöntemi yalnız bu kameraya özel bir eşik ayarı mı, yoksa başka gece veri kümelerinde de denenebilir mi? Hamming'in sınıf ilkesi aynı şeyi söyler: tek problemi değil, problem sınıfını çöz. Genellenebilir soru hem üretimi düzeltir hem yazılabilir (Medium yazısı, atölye bildirisi) bir sonuç verir.

#### 6. Soru biçimi: "X koşulunda Y yöntemi Z metriğini ne kadar değiştirir"

Soru altı alandan kurulur. İlk dördü soru cümlesindedir; son ikisi soruya eşlik eder.

![Tablo](gorsel/k1-tab-03.png)

"Ne kadar" sözcüğü önemlidir. "Y işe yarar mı?" evet/hayır sorusudur. "Ne kadar değiştirir?" bir fark ister: Δ = *Z*(Y) − *Z*(temel). Bu fark bir sayıdır; bir eşikle karşılaştırılabilir (Bölüm 8). Beklenti de sayı olmalıdır; "işe yarar" bir beklenti değildir. Koddaki `soru_denetle` bu altı alanı ve beklentide sayı olup olmadığını denetler.

#### 7. Küçük, hızlı deneyle başlama

Schulman'ın yeniden üretme önerisi ve Karpathy'nin iç döngüsü aynı şeyi söyler: geri bildirim hızı öğrenme hızıdır. Bunu basit bir modelle sayıya çevirelim.

**Varsayımlar.** (H1) Haftada deneye ayrılan süre *T* saattir. (H2) Bir deney döngüsü (kurma, koşma, okuma) *c* saat sürer; haftada *n* = ⌊*T*/*c*⌋ deney yapılır. (H3) Her deney birbirinden bağımsız olarak *s* olasılıkla "başarılı" olur: fikrin çalıştığına dair açık bir sinyal verir. *s* deneme başına başarı olasılığıdır.

**7a. Haftada en az bir başarı olasılığı.**

![Türetme kartı: 7. Küçük, hızlı deneyle başlama](gorsel/k1-tur-01.png)

*Türetme kartı: Küçük, hızlı deneyle başlama (adımlar numaralı).*

0 < *s* < 1 için 0 < 1 − *s* < 1 olduğundan (1 − *s*)ⁿ, *n* arttıkça azalır; *P*ₙ artar. *c* küçüldükçe *n* büyür. Yani aynı haftalık bütçede kısa döngü hiçbir zaman daha düşük *P*ₙ vermez; *n* arttığında kesin olarak daha yüksek verir. *n* basamaklıdır: *T* = 20 için *c* = 8 ve *c* = 7 ikisi de *n* = 2 verir; *P*ₙ aynıdır (Şekil 4'teki düz basamaklar).

**7b. Hedef güven için gereken deney sayısı.** *P*ₙ ≥ *g* olsun istiyoruz (*g* hedef güven, ör. 0,9).

![Türetme kartı: 7. Küçük, hızlı deneyle başlama](gorsel/k1-tur-02.png)

*Türetme kartı: Küçük, hızlı deneyle başlama (adımlar numaralı).*

**7c. İlk başarıya kadar beklenen deney sayısı.** *N* ilk başarının geldiği deneyin sırası olsun. *N* = *k* olması için ilk *k* − 1 deney başarısız, *k*'ıncı başarılı olmalıdır: *P*(*N* = *k*) = (1 − *s*)ᵏ⁻¹*s*. Bu geometrik dağılımdır.

![Türetme kartı: 7. Küçük, hızlı deneyle başlama](gorsel/k1-tur-03.png)

*Türetme kartı: Küçük, hızlı deneyle başlama (adımlar numaralı).*

**7d. Küçük deney ucuz ama daha az güvenilir.** Küçük deney (alt küme, az epoch) büyük ölçekteki sonucu her zaman taşımaz. Bunu bir aktarım payı *a* ile modelle: küçük deneyin başarı olasılığı *s*ₖ = *as*, 0 < *a* ≤ 1. Bu bir varsayımdır; *a* projeden projeye değişir. Elle örnekte *a* = 0,5 ile bile küçük deneyin üstünlüğü sürer. Doğru sıra: önce küçük deneyle sinyal ara; sinyal görünce tek bir büyük koşuyla doğrula.

**Modelin sınırı.** Gerçek deneyler bağımsız değildir: bir deneyden öğrendiğin bir sonrakini iyileştirir. Bu, kısa döngünün üstünlüğünü azaltmaz, artırır: her döngü bir öğrenme fırsatıdır. Model yalnız yönü gösterir; *s* ve *a* ölçülmüş değerler değil, varsayımlardır.

#### 8. Haftalık gözden geçirme ve yön değiştirme ölçütü

Gözden geçirme dört ölçüt hesaplar. Günlükte *h*ᵢ, *i*'nci kaydın saatidir; *H* = Σᵢ *h*ᵢ toplam saattir.

![Türetme kartı: 8. Haftalık gözden geçirme ve yön değiştirme ölçütü](gorsel/k1-tur-04.png)

*Türetme kartı: Haftalık gözden geçirme ve yön değiştirme ölçütü (adımlar numaralı).*

**Yön değiştirme ölçütü.** Schulman'ın uyarısı iki yönlüdür. Deneysel ML'de bir fikri yeterince denediğini bilmek zordur: tek bir ayrıntı yanlışsa çalışabilecek fikir hiç yaşam belirtisi göstermez. Öte yandan bazı fikirler ne yapılırsa yapılsın başarısız olur. Ona göre problemi çok sık değiştirmek (umut verici fikirleri bırakmak), yeterince değiştirmemekten daha yaygın bir hatadır (Schulman 2020, "When to Switch Problems"). Bu yüzden kararı önceden yazılmış iki girdiye bağlarız: sinyal ve bütçe.

**8a. Sinyal eşiği (türetme).** Varsayımlar: (S1) Bir kolun (temel ya da yöntem) her tohumdaki sonucu bağımsızdır ve aynı standart sapma *σ*'ya sahiptir. (S2) *σ*, temel çizginin birden çok tohumundan tahmin edilir (Aşama 3, Ders 0030). Temel kolda *k*₂, yöntem kolunda *k*₁ tohum olsun.

![Türetme kartı: 8. Haftalık gözden geçirme ve yön değiştirme ölçütü](gorsel/k1-tur-05.png)

*Türetme kartı: Haftalık gözden geçirme ve yön değiştirme ölçütü (adımlar numaralı).*

Bu eşik kabadır: *k* küçükken *σ̂*'nın kendisi belirsizdir ve doğru araç t dağılımıdır. Bunun tam hâli, güven aralığı ve eşli testler Ders 0008'dedir. Burada eşik yalnız haftalık karar için bir başparmak kuralıdır.

**8b. Karar kuralı.** Projeye başlarken yazılır; gözden geçirmede uygulanır.

![Yön değiştirme karar şeması: sinyal ve bütçe soruları](gorsel/k1-sek-03.png)

*Şekil 3. Yön değiştirme kararı. Önce sinyal sorulur; sinyal varsa deney büyütülür. Sinyal yok ama bütçe sürüyorsa iş sürer ve deneyin ayrıntısı denetlenir (Schulman: tek yanlış ayrıntı sinyali gizler). Sinyal yok ve bütçe bittiyse soru yeniden çerçevelenir (Hamming: neden çalışmadığını incele) ya da problem değişir. Yarım bırakılan pay `π_(yarım)` ayrıca odak için denetlenir.*

- **Neden bütçe önceden?** Sonuç gelince bütçeyi değiştirmek kolaydır: kötü sonuçta "biraz daha" denirsin, ya da yeni parlak fikir geldiğinde erken bırakırsın. Önceden yazılan bütçe iki hatayı da sınırlar.
- **Yeni fikir gelince?** Schulman'ın kuralı: yeni fikir hızlı denenir ve olası kazancı büyükse dene. Değilse arka plan listesine yaz; keşif gününe (`π_(keşif)`) bırak.

#### 9. Bu yol haritasında aşama sonunda bir araştırma sorusu

Alışkanlık: her aşamanın sonunda, o aşamada öğrendiklerinden bir araştırma sorusu yaz. Bölüm 6 biçiminde, altı alanıyla. Soruyu problem listene ekle (Hamming'in 10-20 problemi). Hepsini çözmen gerekmez; amaç listeyi canlı tutmaktır. Ders 0009'daki proje bu listeden ya da Ders 0004'teki planlardan beslenebilir. Örnek sorular (yalnız soru; konular kendi aşamalarında):

![Tablo](gorsel/k1-tab-04.png)

> **Sonuç: yöntem.** Problem listesi (Hamming) → hedef odaklı seçim, genel çözüm kısıtı (Schulman) → altı alanlı soru → küçük deney (*P*ₙ = 1 − (1 − *s*)ⁿ) → günlük (tarih, soru, deney, sonuç, sonraki adım) → 1-2 haftada gözden geçirme (*π*ⱼ, `π_(yarım)`, `π_(keşif)`, *F*) → karar (|Δ| > *e*? bütçe?).

### Elle örnek: bir gece IR projesinin iki haftası

Her ara sonucu yazıyoruz. Kod (bir sonraki bölüm) her sonucu yeniden hesaplar. Günlükteki sayılar **örnek veridir**; gerçek bir deneyden gelmez. Amaç hesap yolunu göstermektir.

#### Adım 1: kaynaklardaki sayılar

- Hamming yüzde 10. 40 saatlik haftada Cuma öğleden sonrası 4 saat olsun: 4/40 = 0,10.
- Karpathy: 5×260 = 1300 gün; 1300×8 = 10 400 saat.
- Schulman keşif günü: *ε* = 1/5 = 0,2.
- Karpathy'nin 10 kat önem, 2-3 kat zorluk sözü: harcanan emek zorlukla orantılı varsayılırsa birim emek başına değer 10/3 ≈ 3,33 ile 10/2 = 5 kat arasıdır. Bu bir okuma yardımıdır, Karpathy'nin hesabı değildir.

#### Adım 2: soru

Belirti: "gece çok yanlış alarm var". Altı alan: X = gece IR görüntüsü; Y = sensör gürültüsü artırması; Z = doğrulama AP50; temel = artırmasız ince ayar; beklenti = +2 puan ya da daha çok; bütçe = 2 hafta, 20 GPU saati. Soru: "Gece IR görüntüsü koşulunda sensör gürültüsü artırması, artırmasız ince ayara göre doğrulama AP50'yi ne kadar değiştirir?"

Karşı örnek: "Gürültü artırması işe yarar mı?" Yöntem var; beklenti var ama sayı içermiyor ("işe yarar"). Koşul, metrik, temel ve bütçe boş. Eksik: 4 boş alan + 1 sayısız beklenti = 5.

#### Adım 3: hızlı deney hesabı

*T* = 20 saat, *s* = 0,1.

- Tam eğitim, *c* = 8: *n* = ⌊20/8⌋ = 2. 0,9² = 0,81. *P*₂ = 1 − 0,81 = 0,19.
- Küçük deney, *c* = 0,5: *n* = 40. Kuvveti kare alarak hesapla: 0,9² = 0,81; 0,9⁴ = 0,6561; 0,9⁸ = 0,43046721; 0,9¹⁶ ≈ 0,18530202; 0,9³² ≈ 0,03433684. 0,9⁴⁰ = 0,9³²·0,9⁸ ≈ 0,03433684×0,43046721 ≈ 0,01478088. *P*₄₀ ≈ 0,985219.
- *g* = 0,9 için: ln 0,1 ≈ −2,302585; ln 0,9 ≈ −0,1053605. Oran ≈ 21,854; yukarı yuvarla: *n*\* = 22. Süre: *c* = 0,5 ile 22×0,5 = 11 saat. *c* = 8 ile 22×8 = 176 saat = 176/20 = 8,8 hafta.
- Beklenen süre *c*/*s*: 0,5/0,1 = 5 saat; 8/0,1 = 80 saat.
- Aktarım *a* = 0,5: *s*ₖ = 0,05, *n* = 40. 0,95² = 0,9025; 0,95⁴ ≈ 0,81450625; 0,95⁸ ≈ 0,66342043; 0,95¹⁶ ≈ 0,44012667; 0,95³² ≈ 0,19371148. 0,95⁴⁰ ≈ 0,19371148×0,66342043 ≈ 0,12851216. *P* ≈ 0,871488. Yarı güvenilir küçük deney bile 0,19'un dört katından fazlasını verir.

#### Adım 4: iki haftalık günlük

![Tablo](gorsel/k1-tab-05.png)

![Türetme kartı: Adım 4: iki haftalık günlük](gorsel/k1-tur-06.png)

*Türetme kartı: Adım 4: iki haftalık günlük (adımlar numaralı).*

#### Adım 5: yön kararı (P1)

![Türetme kartı: Adım 5: yön kararı (P1)](gorsel/k1-tur-07.png)

*Türetme kartı: Adım 5: yön kararı (P1) (adımlar numaralı).*

### Kod: günlük şablonu ve doğrulama betiği

Bu dersin müfredatında kod yoktur. Bu bölüm iki şey verir: (1) kopyalanacak günlük ve gözden geçirme şablonu; (2) dersteki her elle hesabı yeniden yapan ve örnek günlükten gözden geçirme taslağı üreten kısa bir betik.

#### 1. Günlük ve gözden geçirme şablonu (Markdown)

Her gün bir kayıt ekle. Köşeli parantezleri kendi değerinle doldur. Başlık satırındaki dört alan ve "- Alan: değer" biçimi betiğin okuduğu biçimdir.

```
# Araştırma günlüğü: [proje adı]

## Problem listesi (Hamming: 10-20 önemli problem; her ay güncelle)
1. [problem] — saldırı yolu: [var / yok: neden]

## Soru (P1)
X koşulu: [ ]   Y yöntemi: [ ]   Z metriği: [ ]
Temel çizgi: [ ]   Beklenti (sayı): [ ]   Bütçe: [hafta, GPU saati]
Karar kuralı: |Δ| > 2·σ·sqrt(1/k1 + 1/k2) ise büyüt; bütçe bitti ve sinyal yok ise yeniden çerçevele

## [YYYY-AA-GG] | [P1] | [saat] saat | [e01]
- Soru: [soru ya da "aynı (P1)"]
- Deney: [deney kimliği; değişen tek öğe; veri; epoch; tohum]
- Sonuç: [sayı + bir cümle; olumsuz sonuç da]
- Ölçüm: [kol=değer, kol=değer ya da -]
- Sonraki adım: [tek somut eylem ya da -]
- Kapatır: [önceki kayıt kimliği ya da -]
- Durum: [sürüyor / keşif / bırakıldı / bitti]

# Hafta [n] gözden geçirme ([tarih] / [tarih])
## Deney bulguları
## İçgörüler
## Kod ilerlemesi
## Sonraki adımlar
## Ölçütler
- saat: [H]; pi_yarim = [ ]; pi_kesif = [ ]; F (önceki hafta) = [ ]
- karar: [devam: büyüt / devam: denetle / yeniden çerçevele / yön değiştir]
## Arka plan listesi (backburner)
```

#### 2. Doğrulama betiği

Dosya: `asama-9/kod/0005_arastirma_gunlugu.py`. Çalıştırma: `asama-2\.venv\Scripts\python.exe asama-9\kod\0005_arastirma_gunlugu.py`. Yalnız CPU, birkaç saniye. Tohum sabit (`TOHUM = 0`). Ortam: Python 3.12.10, NumPy 2.5.5, Matplotlib 3.11.2. Bu ortamda PyTorch yoktur; `tohum_sabitle` bunu yakalar ve `None` döndürür.

**Yardımcılar.**

- `tohum_sabitle(tohum)`: Aşama 3, Ders 0030'daki fonksiyonun aynısı. `random`, NumPy global üreteci ve varsa PyTorch tohumlanır. Monte Carlo ise ayrı bir üreteçle yapılır: `rng = np.random.default_rng(TOHUM)`.
- `denetle(ad, kosul)`: bir denetimi "GEÇTİ" ya da "KALDI" diye yazar ve sonucu döndürür. Betiğin sonunda geçen denetimler sayılır.
- `soru_denetle(soru)`: altı alanın (`ALANLAR`) boş olanlarını listeler. Beklenti doluysa ama içinde rakam yoksa "beklenen (sayı yok)" ekler (`ch.isdigit()`). `soru_cumlesi` alanları Bölüm 6'nın cümle kalıbına yerleştirir.
- `en_az_bir(s, n)`: 1 − (1 − *s*)ⁿ (Bölüm 7a). `gereken_n(s, g)`: ⌈ln(1 − *g*)/ln(1 − *s*)⌉ (Bölüm 7b); `math.log` doğal logaritmadır.
- `gunluk_oku(metin)`: metni `"\n## "` ile kayıtlara böler. İlk satır `|` ile dört alana ayrılır (tarih, proje, saat, kimlik); saat "4 saat" metninin ilk sözcüğüdür. Sonraki her satırda `partition(": ")` alan adını değerden ayırır. `re.findall(r"(\w+)=([\d.]+)", ...)` "Ölçüm" alanındaki `kol=değer` çiftlerini sayıya çevirir.
- `esik(sigma, k1, k2, kappa=2.0)`: *e* = *κσ̂*√(1/*k*₁ + 1/*k*₂) (Bölüm 8a). `yon_karari(delta, e, butce_bitti)`: Şekil 3'ün üç yolu.

**Bölümler.**

1. Ölçek hesapları (Adım 1). Eşik: 4/40 = 0,10 ve 10 400 saat tam eşitlikle.
2. Soru denetimi (Adım 2). İyi soruda eksik alan sayısı 0; kötü soruda 5.
3. Hızlı deney (Adım 3). Analitik değerler elle hesapla 5·10⁻⁷ içinde. Monte Carlo: `rng.random((N, n)) < s` her satırı bir hafta, her sütunu bir deney olan bir başarı matrisi kurar; `.any(axis=1)` haftada en az bir başarıyı, `.mean()` kesrini verir. Eşik 0,005. `rng.geometric(s)` ilk başarıya kadar deneme sayısını çeker; ortalaması 1/*s* = 10'a 0,1 içinde olmalı.
4. Günlük (Adım 4). Beş zorunlu alan her kayıtta dolu mu (`ZORUNLU`)? `hafta_no` tarihi haftaya çevirir; ISO tarih biçimi metin olarak karşılaştırılabilir (`"2026-11-20" <= "2026-11-22"`). `defaultdict(float)` (hafta, proje) başına saat toplar. `durum` sözlüğü her projenin *son* durumunu tutar, çünkü kayıtlar tarih sırasındadır ve sonraki atama öncekini ezer. `π_(yarım)`, `π_(keşif)`, *F* hesaplanır; *F* için kapatan kaydın tarihi `gg_hafta` ile süzülür (gözden geçirme anına kadar kapananlar); sonra Schulman'ın dört bölümlü gözden geçirme taslağı yazılır. İçgörüler ve kod ilerlemesi elle yazılır; betik yalnız iskeleti ve sayıları verir.
5. Yön kararı (Adım 5). `temel.std(ddof=1)` örneklem standart sapmasıdır (*k* − 1'e böler); eşik √(0,21)'e 10⁻¹² içinde. İki haftanın eşiği elle hesapla 5·10⁻⁵ içinde; hafta 1'de sinyal yok, hafta 2'de var.

```
"""Ders 0005: araştırma sorusu, hızlı deney modeli ve araştırma günlüğü.

Bölümler:
1. Ölçek hesapları (Hamming yüzde 10, Karpathy 10 400 saat, Schulman keşif günü)
2. Soru biçimi denetimi: "X koşulunda Y yöntemi Z metriğini ne kadar değiştirir?"
3. Hızlı deney modeli: P(en az bir başarı) = 1 - (1 - s)^n, gereken deney sayısı, Monte Carlo
4. Araştırma günlüğü (örnek veri): şablon denetimi ve haftalık gözden geçirme
5. Yön değiştirme ölçütü: tohum gürültüsü eşiği ve karar
Yalnız CPU; tohum sabit; birkaç saniyede biter.
"""
import importlib
import math
import os
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # ekran yok; PNG'ye çiz
import matplotlib.pyplot as plt
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")   # Windows konsolunda Türkçe harfler
CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
TOHUM = 0


def tohum_sabitle(tohum, deterministik=False):
    """Aşama 3, Ders 0030'daki fonksiyon: bütün rastgelelik kaynaklarını tek tohumdan kur."""
    os.environ["PYTHONHASHSEED"] = str(tohum)
    random.seed(tohum)
    np.random.seed(tohum)
    try:
        torch = importlib.import_module("torch")
    except ImportError:
        return None                        # bu ortamda torch yok: burada biter
    torch.manual_seed(tohum)
    torch.cuda.manual_seed_all(tohum)
    if deterministik:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":16:8")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)
    return torch


def denetle(ad, kosul):
    print(f"  [{'GEÇTİ' if kosul else 'KALDI'}] {ad}")
    return kosul


tohum_sabitle(TOHUM)
rng = np.random.default_rng(TOHUM)
sonuclar = []

# ---------------------------------------------------------------- 1
print("=== 1. Ölçek hesapları ===")
hafta, cuma = 40, 4                        # 40 saatlik hafta, Cuma öğleden sonra 4 saat (örnek)
print(f"Hamming 'büyük düşünce zamanı': {cuma} / {hafta} saat = {cuma / hafta:.2f}")
sonuclar.append(denetle("Cuma öğleden sonrası haftanın 0.10'u (Hamming: %10)", cuma / hafta == 0.10))
uzman = 5 * 260 * 8
print(f"Karpathy: 5 yıl x 260 iş günü x 8 saat = {uzman} saat")
sonuclar.append(denetle("Karpathy çarpımı 10400 saat", uzman == 10400))
eps = 1 / 5
print(f"Schulman: haftada 1 gün keşif / 5 iş günü = {eps:.2f}")
for zorluk in (2, 3):
    print(f"Karpathy: 10 kat önem, {zorluk} kat zorluk -> birim emek başına değer {10 / zorluk:.2f} kat")

# ---------------------------------------------------------------- 2
print("\n=== 2. Soru biçimi denetimi ===")
ALANLAR = ("kosul", "yontem", "metrik", "temel", "beklenen", "butce")


def soru_denetle(soru):
    """Eksik alanların listesini döndürür; boş liste soru tamam demektir."""
    eksik = [a for a in ALANLAR if not str(soru.get(a, "")).strip()]
    beklenen = str(soru.get("beklenen", ""))
    if beklenen.strip() and not any(ch.isdigit() for ch in beklenen):
        eksik.append("beklenen (sayı yok)")
    return eksik


def soru_cumlesi(s):
    return (f"{s['kosul']} koşulunda {s['yontem']} yöntemi, {s['temel']} temel çizgisine göre "
            f"{s['metrik']} metriğini ne kadar değiştirir? "
            f"Beklenti: {s['beklenen']}. Bütçe: {s['butce']}.")


iyi = {"kosul": "gece IR görüntüsü", "yontem": "sensör gürültüsü artırması",
       "metrik": "doğrulama AP50", "temel": "artırmasız ince ayar",
       "beklenen": "+2 puan ya da daha çok", "butce": "2 hafta, 20 GPU saati"}
kotu = {"yontem": "gürültü artırması", "beklenen": "işe yarar"}
print("iyi soru :", soru_cumlesi(iyi))
print("eksik    :", soru_denetle(iyi))
print("kötü soru: 'Gürültü artırması işe yarar mı?'")
print("eksik    :", soru_denetle(kotu))
sonuclar.append(denetle("iyi soruda eksik alan yok", soru_denetle(iyi) == []))
sonuclar.append(denetle("kötü soruda 5 eksik (4 boş alan + sayısız beklenti)", len(soru_denetle(kotu)) == 5))

# ---------------------------------------------------------------- 3
print("\n=== 3. Hızlı deney modeli ===")


def en_az_bir(s, n):
    """n bağımsız denemede en az bir başarı olasılığı."""
    return 1 - (1 - s) ** n


def gereken_n(s, g):
    """P(en az bir) >= g için en küçük n."""
    return math.ceil(math.log(1 - g) / math.log(1 - s))


T, s = 20.0, 0.1                           # haftalık deney saati, deneme başına başarı olasılığı
print(f"T = {T} saat/hafta, s = {s}")
p_hafta = {}
for c in (8.0, 0.5):
    n = int(T // c)
    p_hafta[c] = en_az_bir(s, n)
    print(f"c = {c:>4} saat: n = {n:>2}, P(en az bir) = {p_hafta[c]:.6f}, "
          f"beklenen süre c/s = {c / s:.1f} saat")
sonuclar.append(denetle("c = 8: P = 0.19", abs(p_hafta[8.0] - 0.19) < 1e-12))
sonuclar.append(denetle("c = 0.5: P = 0.985219 (elle hesap)", abs(p_hafta[0.5] - 0.985219) < 5e-7))
n90 = gereken_n(s, 0.9)
print(f"g = 0.9 için gereken n = ceil({math.log(0.1):.6f} / {math.log(0.9):.7f}) = "
      f"ceil({math.log(0.1) / math.log(0.9):.3f}) = {n90}")
print(f"  süre: c = 0.5 -> {n90 * 0.5:.1f} saat; c = 8 -> {n90 * 8:.0f} saat = {n90 * 8 / T:.1f} hafta")
sonuclar.append(denetle("gereken n = 22", n90 == 22))
a = 0.5                                    # küçük deneyin büyük ölçeğe aktarım payı (varsayım)
p_kucuk = en_az_bir(a * s, 40)
print(f"aktarım a = {a}: s_k = {a * s}, n = 40 -> P = {p_kucuk:.6f}")
sonuclar.append(denetle("aktarımlı P = 0.871488 (elle hesap)", abs(p_kucuk - 0.871488) < 5e-7))

N = 200_000                                # benzetilen hafta sayısı
en_buyuk = 0.0
for c in (8.0, 0.5):
    n = int(T // c)
    basari = rng.random((N, n)) < s        # her satır bir hafta, her sütun bir deney
    mc = basari.any(axis=1).mean()
    en_buyuk = max(en_buyuk, abs(mc - en_az_bir(s, n)))
    print(f"Monte Carlo c = {c:>4}: {mc:.4f} (analitik {en_az_bir(s, n):.4f})")
sonuclar.append(denetle(f"MC ile analitik farkı < 0.005 (en büyük {en_buyuk:.4f})", en_buyuk < 0.005))
geo = rng.geometric(s, size=N)             # ilk başarıya kadar deneme sayısı
print(f"ilk başarıya kadar deneme: MC ortalama {geo.mean():.3f}, kuram 1/s = {1 / s:.1f}")
sonuclar.append(denetle("geometrik ortalama 10 ± 0.1", abs(geo.mean() - 10) < 0.1))

# ---------------------------------------------------------------- 4
print("\n=== 4. Araştırma günlüğü (örnek veri) ===")
GUNLUK = """
## 2026-11-16 | P1 | 4 saat | e01
- Soru: Gece IR koşulunda sensör gürültüsü artırması AP50'yi ne kadar değiştirir?
- Deney: d01 temel; 2000 görüntülük alt küme, 3 epoch, artırma yok, tohum 0
- Sonuç: temel AP50 41.2; boru hattı uçtan uca çalışıyor
- Ölçüm: temel=41.2
- Sonraki adım: d02 zayıf gürültü artırması (sigma 0.05), aynı ayar
- Kapatır: -
- Durum: sürüyor

## 2026-11-17 | P1 | 4 saat | e02
- Soru: aynı (P1)
- Deney: d02 zayıf artırma, tohum 0
- Sonuç: AP50 42.0; tek tohumla fark küçük, gürültü bilinmiyor
- Ölçüm: zayif=42.0
- Sonraki adım: temel için 2 tohum daha (tohum gürültüsünü ölç)
- Kapatır: e01
- Durum: sürüyor

## 2026-11-18 | P1 | 3 saat | e03
- Soru: aynı (P1)
- Deney: d03 temel, tohum 1 ve 2
- Sonuç: 40.6 ve 41.5; temel üç tohumda yayılıyor
- Ölçüm: temel=40.6, temel=41.5
- Sonraki adım: d04 güçlü artırma (sigma 0.10 + bulanıklık), 3 tohum
- Kapatır: e02
- Durum: sürüyor

## 2026-11-19 | P2 | 4 saat | e04
- Soru: Gece IR koşulunda sıcaklık ölçekleme ECE'yi ne kadar düşürür?
- Deney: d05 doğrulama kümesinde sıcaklık ayarı
- Sonuç: ECE 0.081 -> 0.074
- Ölçüm: -
- Sonraki adım: eşik başına yanlış alarm/saat ölç
- Kapatır: -
- Durum: sürüyor

## 2026-11-20 | P3 | 3 saat | e05
- Soru: SAM maskeleri gece etiketlemesini hızlandırır mı? (keşif günü)
- Deney: d06 50 görüntüye göz ile bakış
- Sonuç: gündüz maskeleri iyi, gece maskeleri zayıf (göz kararı)
- Ölçüm: -
- Sonraki adım: 50 görüntüde maske IoU ölç
- Kapatır: -
- Durum: keşif

## 2026-11-23 | P1 | 4 saat | e06
- Soru: aynı (P1)
- Deney: d04 güçlü artırma, tohum 0
- Sonuç: AP50 43.9
- Ölçüm: guclu=43.9
- Sonraki adım: güçlü artırma, tohum 1 ve 2
- Kapatır: e03
- Durum: sürüyor

## 2026-11-24 | P2 | 2 saat | e07
- Soru: aynı (P2)
- Deney: d07 eşik başına yanlış alarm/saat, yarıda kesildi
- Sonuç: sonuç yok; P1 öncelikli
- Ölçüm: -
- Sonraki adım: -
- Kapatır: e04
- Durum: bırakıldı

## 2026-11-25 | P1 | 4 saat | e08
- Soru: aynı (P1)
- Deney: d08 güçlü artırma, tohum 1 ve 2
- Sonuç: 43.5 ve 44.2
- Ölçüm: guclu=43.5, guclu=44.2
- Sonraki adım: tam veride tek koşu (d09) hazırla
- Kapatır: e06
- Durum: sürüyor

## 2026-11-26 | P1 | 3 saat | e09
- Soru: aynı (P1)
- Deney: d09 hazırlığı; tam veri yapılandırması ve veri yükleme denetimi
- Sonuç: yükleme hızı yeterli; koşu hafta sonu
- Ölçüm: -
- Sonraki adım: d09 tam veri koşusu
- Kapatır: e08
- Durum: sürüyor

## 2026-11-27 | P3 | 3 saat | e10
- Soru: Düşük ışık iyileştirme ön işlemi tespite yardım eder mi? (keşif günü)
- Deney: d10 bir makalenin birinci geçişi
- Sonuç: yöntem ağır; kenar cihazda pahalı
- Ölçüm: -
- Sonraki adım: -
- Kapatır: -
- Durum: keşif
"""
ZORUNLU = ("tarih", "Soru", "Deney", "Sonuç", "Sonraki adım")   # müfredattaki şablon


def gunluk_oku(metin):
    """'## tarih | proje | saat | kimlik' başlıklı kayıtları sözlük listesine çevirir."""
    kayitlar = []
    for blok in metin.strip().split("\n## ")[0:]:
        satirlar = blok.strip().lstrip("# ").splitlines()
        tarih, proje, saat, kimlik = [x.strip() for x in satirlar[0].split("|")]
        k = {"tarih": tarih, "proje": proje, "saat": float(saat.split()[0]), "kimlik": kimlik}
        for satir in satirlar[1:]:
            ad, _, deger = satir.lstrip("- ").partition(": ")
            k[ad] = deger.strip()
        k["olcum"] = [(kol, float(v)) for kol, v in re.findall(r"(\w+)=([\d.]+)", k.get("Ölçüm", ""))]
        kayitlar.append(k)
    return kayitlar


kayitlar = gunluk_oku(GUNLUK)
eksikli = [k["kimlik"] for k in kayitlar if any(not k.get(a, "").strip() for a in ZORUNLU)]
print(f"kayıt sayısı: {len(kayitlar)}, zorunlu alanı eksik kayıt: {eksikli}")
sonuclar.append(denetle("10 kaydın hepsinde beş zorunlu alan dolu", len(kayitlar) == 10 and not eksikli))

hafta_no = lambda t: 1 if t <= "2026-11-22" else 2           # 16-20 Kasım: hafta 1
saat = defaultdict(float)                                    # (hafta, proje) -> saat
for k in kayitlar:
    saat[(hafta_no(k["tarih"]), k["proje"])] += k["saat"]
projeler = sorted({k["proje"] for k in kayitlar})
print(f"{'proje':<6}{'hafta 1':>9}{'hafta 2':>9}{'toplam':>8}{'pay':>8}")
toplam = sum(saat.values())
pay = {}
for p in projeler:
    h1, h2 = saat[(1, p)], saat[(2, p)]
    pay[p] = (h1 + h2) / toplam
    print(f"{p:<6}{h1:>9.1f}{h2:>9.1f}{h1 + h2:>8.1f}{pay[p]:>8.4f}")
print(f"{'toplam':<6}{sum(saat[(1, p)] for p in projeler):>9.1f}{sum(saat[(2, p)] for p in projeler):>9.1f}{toplam:>8.1f}")
sonuclar.append(denetle("toplam 34 saat (elle hesap)", toplam == 34))

durum = {k["proje"]: k["Durum"] for k in kayitlar}            # her projenin son durumu
yarim = sum(k["saat"] for k in kayitlar if durum[k["proje"]] == "bırakıldı") / toplam
kesif = sum(k["saat"] for k in kayitlar if durum[k["proje"]] == "keşif") / toplam
print(f"yarım bırakılan projeye giden pay pi_yarim = {yarim:.4f} (eşik 0.25)")
print(f"keşif payı pi_kesif = {kesif:.4f} (Schulman örneği: 1 gün / 5 = {eps:.2f})")
sonuclar.append(denetle("pi_yarim = 6/34", abs(yarim - 6 / 34) < 1e-12))

gg_hafta = 2                                                 # gözden geçirme: hafta 2 sonu
kapanan = {k["Kapatır"] for k in kayitlar
           if k["Kapatır"] != "-" and hafta_no(k["tarih"]) <= gg_hafta}   # o güne kadar kapananlar
h1_adim = [k["kimlik"] for k in kayitlar if hafta_no(k["tarih"]) == 1 and k["Sonraki adım"] != "-"]
takip = sum(i in kapanan for i in h1_adim) / len(h1_adim)
acik_h1 = [i for i in h1_adim if i not in kapanan]
print(f"hafta 1'in sonraki adımları: {h1_adim}; kapanan oran F = {takip:.2f}; açık: {acik_h1}")
sonuclar.append(denetle("takip oranı F = 4/5 = 0.80", abs(takip - 0.8) < 1e-12))

print("\n--- Haftalık gözden geçirme taslağı (hafta 2, Markdown) ---")
print("# Hafta 2 gözden geçirme (2026-11-23 / 2026-11-27)")
print("## Deney bulguları")
for k in kayitlar:
    if hafta_no(k["tarih"]) == 2:
        print(f"- {k['kimlik']} [{k['proje']}] {k['Sonuç']}")
print("## İçgörüler\n- (elle yaz)")
print("## Kod ilerlemesi\n- (elle yaz)")
print("## Sonraki adımlar")
for k in kayitlar:
    if k["Sonraki adım"] != "-" and k["kimlik"] not in kapanan:
        print(f"- [ ] {k['Sonraki adım']} ({k['kimlik']})")
print(f"## Ölçütler\n- saat: {toplam:.0f}; pi_yarim = {yarim:.2f}; pi_kesif = {kesif:.2f}; F (hafta 1) = {takip:.2f}")

# ---------------------------------------------------------------- 5
print("\n=== 5. Yön değiştirme ölçütü (P1) ===")
kol = defaultdict(list)
for k in kayitlar:
    for ad, v in k["olcum"]:
        kol[ad].append(v)
for ad in ("temel", "zayif", "guclu"):
    print(f"{ad:<6} {kol[ad]}")
temel = np.array(kol["temel"])
sigma = temel.std(ddof=1)                  # tohum std'si (örneklem, n-1)
print(f"temel ortalama = {temel.mean():.4f}, tohum std sigma = {sigma:.6f}")
sonuclar.append(denetle("sigma = sqrt(0.21) (elle hesap)", abs(sigma - math.sqrt(0.21)) < 1e-12))


def esik(sigma, k1, k2, kappa=2.0):
    """İki kolun ortalama farkı için kaba gürültü eşiği: kappa * sigma * sqrt(1/k1 + 1/k2)."""
    return kappa * sigma * math.sqrt(1 / k1 + 1 / k2)


def yon_karari(delta, e, butce_bitti):
    if abs(delta) > e:
        return "devam: sinyal var, deneyi büyüt"
    if not butce_bitti:
        return "devam: sinyal yok ama bütçe sürüyor; deney ayrıntısını denetle"
    return "yeniden çerçevele ya da yön değiştir"


d1 = np.mean(kol["zayif"]) - temel.mean()
e1 = esik(sigma, len(kol["zayif"]), len(temel))
print(f"hafta 1: zayıf - temel = {d1:.4f}, eşik (k1=1, k2=3) = {e1:.4f} -> {yon_karari(d1, e1, False)}")
d2 = np.mean(kol["guclu"]) - temel.mean()
e2 = esik(sigma, len(kol["guclu"]), len(temel))
print(f"hafta 2: güçlü - temel = {d2:.4f}, eşik (k1=3, k2=3) = {e2:.4f} -> {yon_karari(d2, e2, False)}")
sonuclar.append(denetle("hafta 1 eşiği 1.0583 (elle hesap)", abs(e1 - 1.0583) < 5e-5))
sonuclar.append(denetle("hafta 2 eşiği 0.7483 (elle hesap)", abs(e2 - 0.7483) < 5e-5))
sonuclar.append(denetle("hafta 1 sinyal yok, hafta 2 sinyal var", abs(d1) <= e1 and abs(d2) > e2))
print(f"aynı fark, bütçe bitmiş ve sinyal yok: {yon_karari(0.5, e2, True)}")

# ---------------------------------------------------------------- şekiller
virgul = lambda v, _: f"{v:g}".replace(".", ",")              # eksende ondalık virgül
cler = np.geomspace(0.25, 20, 200)                           # uçlar tam: son değer 20.0
fig, ax = plt.subplots(figsize=(7, 4.2), dpi=120)
for ss, renk in ((0.05, "#c2571a"), (0.1, "#1f5fbf"), (0.2, "#1a7f37")):
    ax.plot(cler, [en_az_bir(ss, int(T // c)) for c in cler], color=renk, lw=2,
            label=f"s = {ss:g}".replace(".", ","))
ax.axhline(0.9, color="gray", ls=":", lw=1)
ax.plot([0.5, 8.0], [p_hafta[0.5], p_hafta[8.0]], "ko")
ax.set_xscale("log")
ax.set_xticks([0.25, 0.5, 1, 2, 4, 8, 16])
ax.xaxis.set_major_formatter(virgul)
ax.yaxis.set_major_formatter(virgul)
ax.set_xlabel("deney döngüsü c (saat, log ölçek)")
ax.set_ylabel("haftada en az bir başarı olasılığı")
ax.set_title("T = 20 saat/hafta: döngü kısaldıkça başarı olasılığı")
ax.grid(alpha=0.3)
ax.legend(loc="upper right", fontsize=9)
fig.tight_layout()
fig.savefig(CIKTI / "0005_hizli_deney.png")
plt.close(fig)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.8), dpi=120)
renkler = {"P1": "#1f5fbf", "P2": "#c2571a", "P3": "#1a7f37"}
adlar = {"P1": "P1 ana proje", "P2": "P2 (bırakıldı)", "P3": "P3 keşif"}
alt = np.zeros(2)
for p in projeler:
    h = np.array([saat[(1, p)], saat[(2, p)]])
    ax1.bar(["hafta 1", "hafta 2"], h, bottom=alt, color=renkler[p], label=adlar[p])
    alt += h
ax1.yaxis.set_major_formatter(virgul)
ax1.set_ylabel("saat")
ax1.set_title("Günlükten zaman dağılımı")
ax1.set_ylim(0, 27)                                          # göstergeye çubuk üstünde yer
ax1.legend(fontsize=8, loc="upper right")
ax2.axhspan(temel.mean() - e2, temel.mean() + e2, color="gray", alpha=0.2, label="temel ± eşik (k1=k2=3)")
ax2.plot([1, 1], [temel.mean(), temel.mean() + e1], "--", color="#c2571a", marker="_", ms=14,
         label="eşik (k1=1, k2=3)")
ax2.axhline(temel.mean(), color="gray", lw=1)
for i, (ad, renk) in enumerate((("temel", "gray"), ("zayif", "#c2571a"), ("guclu", "#1f5fbf"))):
    ax2.plot([i] * len(kol[ad]), kol[ad], "o", color=renk)
ax2.set_xticks([0, 1, 2])
ax2.set_xticklabels(["temel", "zayıf", "güçlü"])
ax2.yaxis.set_major_formatter(virgul)
ax2.set_ylabel("AP50 (alt küme)")
ax2.set_title("P1 kolları ve gürültü eşiği")
ax2.legend(fontsize=8, loc="upper left")
fig.tight_layout()
fig.savefig(CIKTI / "0005_gunluk_ozet.png")
plt.close(fig)
print("\nşekiller: 0005_hizli_deney.png, 0005_gunluk_ozet.png")
print(f"\nSONUÇ: {sum(sonuclar)} / {len(sonuclar)} denetim geçti")
```

Çıktı:

```
=== 1. Ölçek hesapları ===
Hamming 'büyük düşünce zamanı': 4 / 40 saat = 0.10
  [GEÇTİ] Cuma öğleden sonrası haftanın 0.10'u (Hamming: %10)
Karpathy: 5 yıl x 260 iş günü x 8 saat = 10400 saat
  [GEÇTİ] Karpathy çarpımı 10400 saat
Schulman: haftada 1 gün keşif / 5 iş günü = 0.20
Karpathy: 10 kat önem, 2 kat zorluk -> birim emek başına değer 5.00 kat
Karpathy: 10 kat önem, 3 kat zorluk -> birim emek başına değer 3.33 kat

=== 2. Soru biçimi denetimi ===
iyi soru : gece IR görüntüsü koşulunda sensör gürültüsü artırması yöntemi, artırmasız ince ayar temel çizgisine göre doğrulama AP50 metriğini ne kadar değiştirir? Beklenti: +2 puan ya da daha çok. Bütçe: 2 hafta, 20 GPU saati.
eksik    : []
kötü soru: 'Gürültü artırması işe yarar mı?'
eksik    : ['kosul', 'metrik', 'temel', 'butce', 'beklenen (sayı yok)']
  [GEÇTİ] iyi soruda eksik alan yok
  [GEÇTİ] kötü soruda 5 eksik (4 boş alan + sayısız beklenti)

=== 3. Hızlı deney modeli ===
T = 20.0 saat/hafta, s = 0.1
c =  8.0 saat: n =  2, P(en az bir) = 0.190000, beklenen süre c/s = 80.0 saat
c =  0.5 saat: n = 40, P(en az bir) = 0.985219, beklenen süre c/s = 5.0 saat
  [GEÇTİ] c = 8: P = 0.19
  [GEÇTİ] c = 0.5: P = 0.985219 (elle hesap)
g = 0.9 için gereken n = ceil(-2.302585 / -0.1053605) = ceil(21.854) = 22
  süre: c = 0.5 -> 11.0 saat; c = 8 -> 176 saat = 8.8 hafta
  [GEÇTİ] gereken n = 22
aktarım a = 0.5: s_k = 0.05, n = 40 -> P = 0.871488
  [GEÇTİ] aktarımlı P = 0.871488 (elle hesap)
Monte Carlo c =  8.0: 0.1910 (analitik 0.1900)
Monte Carlo c =  0.5: 0.9853 (analitik 0.9852)
  [GEÇTİ] MC ile analitik farkı < 0.005 (en büyük 0.0010)
ilk başarıya kadar deneme: MC ortalama 10.015, kuram 1/s = 10.0
  [GEÇTİ] geometrik ortalama 10 ± 0.1

=== 4. Araştırma günlüğü (örnek veri) ===
kayıt sayısı: 10, zorunlu alanı eksik kayıt: []
  [GEÇTİ] 10 kaydın hepsinde beş zorunlu alan dolu
proje   hafta 1  hafta 2  toplam     pay
P1         11.0     11.0    22.0  0.6471
P2          4.0      2.0     6.0  0.1765
P3          3.0      3.0     6.0  0.1765
toplam     18.0     16.0    34.0
  [GEÇTİ] toplam 34 saat (elle hesap)
yarım bırakılan projeye giden pay pi_yarim = 0.1765 (eşik 0.25)
keşif payı pi_kesif = 0.1765 (Schulman örneği: 1 gün / 5 = 0.20)
  [GEÇTİ] pi_yarim = 6/34
hafta 1'in sonraki adımları: ['e01', 'e02', 'e03', 'e04', 'e05']; kapanan oran F = 0.80; açık: ['e05']
  [GEÇTİ] takip oranı F = 4/5 = 0.80

--- Haftalık gözden geçirme taslağı (hafta 2, Markdown) ---
# Hafta 2 gözden geçirme (2026-11-23 / 2026-11-27)
## Deney bulguları
- e06 [P1] AP50 43.9
- e07 [P2] sonuç yok; P1 öncelikli
- e08 [P1] 43.5 ve 44.2
- e09 [P1] yükleme hızı yeterli; koşu hafta sonu
- e10 [P3] yöntem ağır; kenar cihazda pahalı
## İçgörüler
- (elle yaz)
## Kod ilerlemesi
- (elle yaz)
## Sonraki adımlar
- [ ] 50 görüntüde maske IoU ölç (e05)
- [ ] d09 tam veri koşusu (e09)
## Ölçütler
- saat: 34; pi_yarim = 0.18; pi_kesif = 0.18; F (hafta 1) = 0.80

=== 5. Yön değiştirme ölçütü (P1) ===
temel  [41.2, 40.6, 41.5]
zayif  [42.0]
guclu  [43.9, 43.5, 44.2]
temel ortalama = 41.1000, tohum std sigma = 0.458258
  [GEÇTİ] sigma = sqrt(0.21) (elle hesap)
hafta 1: zayıf - temel = 0.9000, eşik (k1=1, k2=3) = 1.0583 -> devam: sinyal yok ama bütçe sürüyor; deney ayrıntısını denetle
hafta 2: güçlü - temel = 2.7667, eşik (k1=3, k2=3) = 0.7483 -> devam: sinyal var, deneyi büyüt
  [GEÇTİ] hafta 1 eşiği 1.0583 (elle hesap)
  [GEÇTİ] hafta 2 eşiği 0.7483 (elle hesap)
  [GEÇTİ] hafta 1 sinyal yok, hafta 2 sinyal var
aynı fark, bütçe bitmiş ve sinyal yok: yeniden çerçevele ya da yön değiştir

şekiller: 0005_hizli_deney.png, 0005_gunluk_ozet.png

SONUÇ: 18 / 18 denetim geçti
```

Okuma. 18 denetimin hepsi geçti. Elle bulunan her sayı (0,10; 10 400; 0,19; 0,985219; 22; 0,871488; 34; 6/34; 0,80; 0,4583; 1,0583; 0,7483) çıktıda yuvarlanınca aynıdır (ör. 0,4583 çıktıda 0.458258; 6/34 çıktıda 0.1765). Monte Carlo ile analitik değer en çok 0,0010 farklıdır. Bu örnekleme hatası düzeyindedir: *N* = 200 000 ve *P* = 0,19 için standart hata √(0,19·0,81/200 000) ≈ 0,0009; fark yaklaşık bir standart hatadır.

![Deney döngüsü süresine göre haftada en az bir başarı olasılığı, üç başarı olasılığı için](gorsel/k1-sek-04.png)

*Şekil 4. *T* = 20 saatlik haftada döngü süresi *c* ile `P_n = 1 − (1 − s)^(⌊T/c⌋)`. Eğriler basamaklıdır, çünkü *n* tam sayıdır. Siyah noktalar elle örnektir: *c* = 0,5 saatte 0,985; *c* = 8 saatte 0,19. Noktalı çizgi *g* = 0,9 hedefidir.*

![Örnek günlükten haftalık proje saatleri ve P1 kollarının AP50 değerleri ile gürültü eşiği](gorsel/k1-sek-05.png)

*Şekil 5. Solda: örnek günlükten haftalık saat dağılımı. Sağda: P1'in üç kolu. Gri bant temel ortalama ± *e*₂ (*k*₁ = *k*₂ = 3) aralığıdır; güçlü artırmanın üç tohumu bandın çok üstündedir. Turuncu kesikli çizgi zayıf artırmanın tek tohumlu eşiğidir (*e*₁ ≈ 1,06); 42,0 bu eşiğe ulaşmaz.*

### Sık yapılan hatalar

**Hata 1: Soruyu metriksiz ve beklentisiz yazmak.** Belirti: iki hafta sonra sonuca bakıp "fena değil" dersin; devam mı bırak mı bilemezsin. Neden: "Y işe yarar mı?" biçimi metrik, temel çizgi ve sayısal beklenti içermez; her sonuç sonradan yorumlanabilir. Düzeltme: altı alanı deneyden önce yaz; `soru_denetle` boş liste döndürmeden başlama.

**Hata 2: İlk deneyi tam ölçekte başlatmak.** Belirti: haftada iki deney; çoğu bir ayrıntı hatasıyla boşa gider. Neden: *c* = 8 saatte *P*₂ = 0,19; aynı haftada *c* = 0,5 saatle *P*₄₀ ≈ 0,985. Düzeltme: alt küme ve az epoch ile sinyal ara; büyük koşuyu yalnız doğrulama için kullan.

**Hata 3: Tek tohumlu farkı iyileşme sanmak.** Belirti: günlüğe "+0,9 AP50, gürültü artırması işe yarıyor" yazılır; sonraki hafta fark kaybolur. Neden: tohum std 0,46 iken tek tohumla temel ortalamasına karşı eşik 1,06'dır; 0,9 bunun altındadır. Düzeltme: önce temel çizginin tohum std'sini ölç (Aşama 3, Ders 0030); farkı *e* ile karşılaştır; tam test için Ders 0008.

**Hata 4: Günlüğü yazıp hiç okumamak.** Belirti: günlük kalabalıklaşır ama kararlar yine sezgiyle verilir; açık "sonraki adım"lar unutulur. Neden: Schulman'ın yararının çoğu gözden geçirmeden gelir: eksik parçayı fark etmek, zamanı ölçmek, takibi denetlemek. Düzeltme: takvime 1-2 haftada bir sabit gözden geçirme saati koy; *F*'yi hesapla; açık adımı ya yap ya arka plan listesine taşı.

**Hata 5: Her yeni fikirde yön değiştirmek.** Belirti: üç ay sonra dört yarım proje, sıfır çıktı; `π_(yarım)` yüksek. Neden: Schulman'a göre problemi çok sık değiştirmek, yeterince değiştirmemekten daha yaygın hatadır; yeni fikrin ilk sonuçları da çoğu zaman hayal kırıklığıdır. Düzeltme: bütçeyi önceden yaz; yeni fikri yalnız hızlı denenir ve kazancı büyükse dene; değilse keşif gününe bırak.

**Hata 6: Yalnız başarılı deneyleri yazmak.** Belirti: aynı başarısız ayarı aylar sonra yeniden denersin. Neden: olumsuz sonuç "yazmaya değmez" sanılır. Düzeltme: "Sonuç" alanı zorunludur; olumsuz sonuç bir cümleyle ve sayıyla yazılır. Olumsuz sonucun raporlanması Ders 0007'de ayrıca işlenir.

**Hata 7: Üretim problemini yalnız bu kameraya özel çözmek.** Belirti: yöntem bir sahnede çalışır, ikinci sahada çöker; yazılabilir bir sonuç kalmaz. Neden: hedef fazla harfiyen alındı (Schulman'ın genel çözüm uyarısı). Düzeltme: yöntemi en az bir başka gece veri kümesinde ya da kamerada dene; sorunun X koşulunu bir sınıf olarak tanımla (Hamming).

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Hamming'e göre bir problemi "önemli" yapan nedir?

a) Çözülürse büyük ödül ve ün getirmesi

b) Alanda çok kişinin onun üzerinde çalışması

c) Makul bir saldırı yolunun olması

d) Çözümünün kısa sürede yayımlanabilmesi

**Soru 2.** Schulman'a göre fikir odaklı araştırmanın ana riski nedir?

a) Herkes aynı literatürü okuduğu için aynı fikre başkasının önce ulaşması ya da işin tekrarlanması

b) Ekip çalışmasının fazla büyümesi

c) Hedefi fazla harfiyen alıp alana özel çözüm üretmek

d) Ders kitabı okumaya vakit kalmaması

**Soru 3.** Haftada 5 küçük deney yapıyorsun; her biri bağımsız olarak 0,2 olasılıkla sinyal veriyor. Haftada en az bir sinyal olasılığı nedir?

a) 1,0

b) 0,2

c) 0,32768

d) 0,67232

**Soru 4.** Temel çizginin tohum std'si 0,5. Yöntem ve temel ikişer tohumla ölçüldü; ortalama farkı 0,8. Bütçe sürüyor. Bu dersin kuralına (*κ* = 2) göre karar nedir?

a) Devam: sinyal var, deneyi büyüt

b) Devam: sinyal yok ama bütçe sürüyor; deney ayrıntısını denetle

c) Yön değiştir

d) Fark 0,8 olduğu için yöntemi üretime al

**Soru 5.** Hangisi bu dersin soru biçimine tam uyar?

a) Gürültü artırması gece tespitine yardım eder mi?

b) Gece IR görüntüsünde daha iyi bir tespitçi geliştirmek

c) Gece IR görüntüsü koşulunda gürültü artırması, artırmasız ince ayara göre AP50'yi ne kadar değiştirir? Beklenti +2 puan; bütçe 2 hafta.

d) AP50'yi artırmak için hangi yöntem en iyisidir?

### Kendin yap

1. **Kendi üretim probleminden soru.** İşindeki bir şikâyeti seç (ör. "takip, insanlar kesişince kimlik değiştiriyor"). Bölüm 5'in beş adımını uygula ve altı alanlı soruyu yaz. Sonra betikteki `soru_denetle`'yi kendi sözlüğünle çalıştır. **Cevap:**  Örnek: belirti "kesişmede kimlik değişiyor". Metrik Z: IDF1 ve kimlik değişimi (ID switch) sayısı, kendi sahandan 20 videoluk sabit doğrulama kümesinde. Koşul X: iki ya da daha çok kişinin kutularının örtüştüğü kareler (hata analizi değişimlerin buralarda toplandığını göstermeli). Yöntem Y: hareket modeline ek olarak görünüm benzerliği. Temel: yalnız hareket modeli. Beklenti: kimlik değişimi en az yüzde 20 azalır. Bütçe: 2 hafta, 10 GPU saati. Soru: "Kutuların örtüştüğü kareler koşulunda görünüm benzerliği eklemek, yalnız hareket modeline göre kimlik değişimi sayısını ne kadar değiştirir?" `soru_denetle` boş liste döndürmelidir. Genelleme denetimi: yöntemi ikinci bir kamerada da dene.
2. **Bütçe hesabı.** Haftada *T* = 15 saat deney zamanın var. Bir deney döngüsü *c* = 1,5 saat; her deney *s* = 0,08 olasılıkla sinyal veriyor. (a) Haftada en az bir sinyal olasılığı nedir? (b) *g* = 0,9 için kaç deney ve kaç hafta gerekir? (c) Döngüyü *c* = 0,5 saate indirirsen (b)'nin süresi ne olur? **Cevap:**  (a) *n* = ⌊15/1,5⌋ = 10. ln 0,92 ≈ −0,0833816; 10× bu ≈ −0,833816; `0,92^10 = e^(−0,833816) ≈ 0,434388`. *P*₁₀ ≈ 0,565612. (b) ln 0,1/ln 0,92 ≈ 2,302585/0,0833816 ≈ 27,615; *n*\* = 28. Süre 28×1,5 = 42 saat = 42/15 = 2,8 hafta. (c) 28×0,5 = 14 saat: bir haftadan kısa. Betikte `en_az_bir(0.08, 10)` ve `gereken_n(0.08, 0.9)` aynı sayıları verir.
3. **İki haftalık günlük ve Medium yazısı.** İki hafta boyunca şablonla günlük tut. Sonunda betiğin `GUNLUK` metnini kendi kayıtlarınla değiştir ve *π*ⱼ, `π_(yarım)`, `π_(keşif)`, *F* ile yön kararını hesapla. Sonra şu başlıkla bir Medium yazısı taslağı çıkar: "Araştırma Günlüğü Tutmak: Hamming, Schulman ve Karpathy'den Bir Mühendis İçin Yöntem". Kişisel veri ya da şirket verisi yazma; sayıları "örnek veri" diye işaretle ya da oranlara çevir. **Cevap:**  Beklenen gözlemler: (1) ilk haftada *F* düşük çıkar; "sonraki adım" alanı çoğu zaman belirsiz yazılır ("biraz daha dene"). Düzeltme: tek ve somut eylem. (2) Keşif payı ya sıfırdır ya da plansız biçimde yüksektir; haftada bir günü takvime koy. (3) Tohum gürültüsü ölçülmeden verilen ilk "iyileşme"lerin bir kısmı eşiğin altında kalır. Yazı için üç şekil fikri: Şekil 1'deki iki döngü, Şekil 4'teki *P*ₙ eğrisi, Şekil 5'teki zaman dağılımı ve eşik bandı. Ana cümle: "Günlük hafızadır; gözden geçirme karardır. Kararı sonuç gelmeden yaz."

## Konu 2: Makale yeniden üretme

### Önce hatırla

Önceki derslerden üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 9.1, Konu 1).** Keshav'ın üçüncü geçişinde okur ne yapar? Bu derste o işin hangi biçimi yapılır?

**Soru 2 (Ders 9.1, Konu 4).** Yeniden üretme planının beş alanı nedir? GPU saati hangi formülle hesaplanır?

**Soru 3 (Ders 9.2, Konu 1).** Schulman'ın araştırma günlüğü önerisinde bir kaydın alanları nelerdir?

### Neden gerekli

Bir makaleyi okumak onu anlamak değildir. Sonucunu yeniden üretmek, makalenin gerçekten ne yaptığını gösterir. Sayılar bunun zor olduğunu söyler:

- **Yeniden üretme çoğu zaman başarısız olur.** Pineau ve ark. (Bölüm 1) bir ankete göre araştırmacıların %70'inden fazlasının başkasının deneyini yeniden üretemediğini aktarır (Baker, 2016).
- **Yazarla iletişim farkı belirler.** Aynı makale (Bölüm 2) Raff'ın (2019) çalışmasını aktarır: 255 makaledeki sonuçların %63,5'i yeniden üretildi. Yazar yardım edince oran %85, yazar yanıt vermeyince %4 oldu. Pineau ve ark. seçilim yanlılığı olabileceğini de yazar. Pineau ve ark.'na göre sorunun bir yeniden üretme sorunu mu yoksa raporlama sorunu mu olduğu henüz belli değildir; yazar yardımının etkisi raporlama sorununa işaret eder.
- **Mühendis için doğrudan değer.** Bir yöntemi ürüne almadan önce makalenin sayısını kendi hattında görmek istersin. Göremezsen nedenini bilmelisin: yöntem mi zayıf, senin kodun mu hatalı, yoksa makalenin protokolü mü farklı?
- **Ders 9.2, Konu 5'e hazırlık.** Ders 9.2, Konu 5'te Ders 9.1, Konu 4'teki planlardan birini seçip ana sonucu yeniden üretirsin. Bu ders o projenin iskeletini kurar: yapılandırma dosyası, tohum sabitleme, hata ayıklama günlüğü.

Bu ders yöntem dersidir. Hata ayıklamanın teknik ayrıntısı (başlangıç kaybı, tek batch ezberleme, gradyan istatistikleri) Aşama 3, Ders 0026'dadır. Tohum ve yapılandırma kaydı Aşama 3, Ders 0030'dadır. Burada bu araçlar bir makaleyi yeniden üretme sürecine yerleştirilir.

### Sezgi

İlk sezgi: **"yeniden ürettim" cümlesi iki soruya bağlıdır.** Aynı veriyi mi kullandın? Aynı analiz araçlarını (kod, protokol) mı kullandın? Pineau ve ark. (Bölüm 2.1, Şekil 1) dört durumu ayırır. Şekil 1 bu dört durumu bir tabloda gösterir.

![Veri ve analiz aynı mı farklı mı: dört durumlu terim tablosu](gorsel/k2-sek-01.png)

*Şekil 1. Pineau ve ark.'nın terim tablosu (Bölüm 2.1, Şekil 1; Whitaker'ın şemasından uyarlanmış). Satır analizi, sütun veriyi gösterir. Makaleyi resmî kodla aynı veride çalıştırmak "yeniden üretme"dir. Kodu makaleden sıfırdan yazmak bu tabloda "sağlamlık" (robustness) sınamasıdır. Yeni veri kümesinde aynı yöntemi denemek "tekrarlama"dır.*

Terimler alanlar arasında farklı kullanılır. Pineau ve ark. de terimlerin "bazen birbirinin yerine" kullanıldığını yazar. Bu yüzden raporda terimi tek başına yazma; neyin aynı, neyin farklı olduğunu açık yaz: "aynı veri, resmî kod, farklı donanım" gibi.

İkinci sezgi: **hata ayıklama bir eleme sırasıdır.** Her adım hattın bir katmanını doğrular. Bir adım geçmeden sonrakine gidilmez; çünkü sonraki adımın belirtisi önceki katmandaki bir hatadan gelebilir. Şekil 2 sırayı ve her kapının eşiğini gösterir.

![Yeniden üretmede hata ayıklama sırası ve her adımın eşiği](gorsel/k2-sek-02.png)

*Şekil 2. Hata ayıklama sırası. Üst satır dört kapıdır; her kapının altındaki satır o kapının doğruladığı katmandır. Eşikler bu dersin kodundan gelir: ln 10 = 2,3026, tek batch kaybı 0,01, resmî ağırlıkta 0,05 puan. Resmî ağırlık varsa 4. kapı eğitimden bağımsızdır; en ucuz kapı olduğu için erkenden de koşulabilir. Alt kutu her adımın kaydını tutar.*

Üçüncü sezgi: **yakın sayı yeterli değildir; uzaklığın birimi önemlidir.** %97,69 ile %97,87 arasında 0,18 puan vardır. Bu, hedefin %99,82'sidir; "neredeyse aynı" görünür. Ama hata oranı %2,31'e karşı %2,13'tür: %8 daha çok hata. İki model arasındaki fark tam bu hata oranındadır. Bu yüzden ders dört sayı ister (Bölüm 8).

### Yöntemin adım adım yapısı ve ölçütleri

Bu derste kuramsal bir ispat yoktur. Yerine yeniden üretme sürecinin adımları, her adımın karar kuralı ve beş ölçüt vardır. Her ölçütün formülü burada türetilir; elle örnek ve kod aynı formülleri kullanır. Güven aralığı ve istatistiksel testin tam türetmesi Ders 9.2, Konu 4'tedir.

#### 1. Terimler: yeniden üretme ve tekrarlama

Pineau ve ark. (Bölüm 2.1) dört terim tanımlar:

- **Yeniden üretme (reproduction).** Deneyi aynı veri ve aynı analiz araçlarıyla yeniden yapmak. Küçük farklar (başka bilgisayar) ihmal edilir.
- **Tekrarlama (replication).** Farklı veriyle (benzer dağılımdan) aynı yöntemi denemek.
- **Sağlamlık (robustness).** Aynı veri, farklı analiz: ör. kodu makaleden yeniden yazmak, farklı mimaride koşmak.
- **Genellenebilirlik (generalisability).** Farklı veri ve farklı analizle aynı sonuca varmak.

Mühendis pratiğinde "yeniden üretme" çoğu zaman yeniden üretme ile sağlamlığın karışımıdır: resmî kodu alırsın, bir ayrıntısını değiştirirsin. Raporda hangisini yaptığını açık yaz. Bu dersin kuralı: önce yeniden üretme (resmî kod, aynı veri), sonra sağlamlık (kendi kodun), en son tekrarlama (kendi verin). Sıra hatanın yerini daraltır: kendi verinde sayı düşerse, kodun ve protokolün zaten doğrulanmıştır.

> **Sonuç: terim.** Yeniden üretme = aynı veri + aynı kod. Tekrarlama = yeni veri + aynı yöntem. Raporda terimin yanına neyin değiştiğini yaz.

#### 2. Makaleden eksiksiz ayar çıkarma

Ayarı üç kaynaktan toplarsın: ana metin, ek (appendix), resmî kod. Her ayar için iki şey yazılır: değer ve kaynak. Kaynak dört türlüdür: "makale Bölüm n", "ek Tablo n", "resmî kod dosya.py", "varsayım". Zorunlu alanlar:

![Tablo](gorsel/k2-tab-01.png)

Bu liste Pineau ve ark.'nın kontrol listesiyle örtüşür (Bölüm 5, Ek Şekil 9). Listenin "deney sonuçları" kısmı şunları ister: bütün hiperparametrelerin değeri ve nasıl seçildiği, eğitim ve değerlendirme koşularının tam sayısı, raporlanan ölçütün açık tanımı, merkezî eğilim ve yayılım (ortalama ve hata çubuğu), ortalama çalışma süresi ve hesap altyapısı. Veri kısmı bölmelerin ayrıntısını ve her ön işleme adımını ister. Makaleyi okurken bu maddeleri tek tek işaretle. "Hayır" çıkan her madde ayar tablosunda bir "varsayım" satırıdır.

Denetim kuralı: ayar tablosunda eksik alan kalmaz. Bilinmeyen alan silinmez; "varsayım" kaynağıyla yazılır. Varsayım sayısı, yeniden üretmenin risk ölçüsüdür. Kod bu denetimi `ayar_denetle` ile yapar: eksik, varsayım ve çelişki listesi döner.

> **Sonuç: ayar tablosu.** Her ayar = değer + kaynak. Zorunlu alanların hiçbiri boş kalmaz. Bilinmeyen alan "varsayım" diye işaretlenir ve hata ayıklamada ilk şüphelidir.

#### 3. Ek ile resmî kod çelişince karar kuralı

Çelişki sık görülür: ek *λ* = 10⁻⁴ der, resmî config 5·10⁻⁴ der. Karar şu sırayla verilir:

1. **Hedefi belirle.** Amaç makalenin *sayısını* üretmekse, sayıyı üreten şey koddur. Amaç makalenin *tarif ettiği yöntemi* sınamaksa (sağlamlık), metin esastır.
2. **Kodun sürümünü eşle.** Depoda makale sürümüne karşılık gelen etiket (tag) ya da commit var mı? README "makaledeki sayılar bu config ile" diyor mu? Eşleşmeyen bir commit'teki değer güçlü kanıt değildir.
3. **Sayıyı üretmek için kodu seç.** Kod ile ek çelişiyorsa ve kod sürümü eşleşiyorsa kodun değeri kullanılır. Gerekçe: tabloyu kod üretti; ek elle yazıldı ve yazım hatası taşıyabilir.
4. **İkisini de kaydet.** Ayar dosyasında çelişki alanı açılır: `"celiski": "ek Tablo 5: 1e-4"`.
5. **Etkisini ucuz bir deneyle ölç.** İki değerle kısa koşu (az epoch, 3 tohum). Fark gürültü içindeyse çelişki bu sonuç için önemsizdir. Değilse sorun (issue) açılır (Bölüm 10).

Bu kural bu dersin önerisidir; Pineau ve ark. bir öncelik sırası vermez. Pineau ve ark. ise başka bir uyarı yapar (Bölüm 3): kodun varlığı kodun doğru olduğunu göstermez; yöntemi metinden yeniden yazmanın ayrı bir değeri vardır. Bu yüzden 1. adımda hedef açıkça seçilir.

> **Sonuç: çelişki.** Sayı için sürümü eşleşen resmî kod; yöntem için metin. İki değer de ayar dosyasına girer; etkisi kısa deneyle ölçülür.

#### 4. Hesap bütçesi ve küçültülmüş deney

Tam deneyin maliyeti örnek geçişi sayısıyla ölçülür. *n* tohum, *E* epoch, *N* eğitim örneği için:

![Türetme kartı: 4. Hesap bütçesi ve küçültülmüş deney](gorsel/k2-tur-01.png)

*Türetme kartı: Hesap bütçesi ve küçültülmüş deney (adımlar numaralı).*

Küçültülmüş deneyin amacı makalenin sayısını almak değildir. Amacı hattın uçtan uca çalıştığını göstermektir. Başarı ölçütleri: kayıp düşer, doğruluk şans düzeyinin (100/*C*) belirgin üstüne çıkar, betik hatasız biter, günlük ve kontrol noktası yazılır. Bu dersin kuralı: ilk deneyde *r* yüzde birkaçı geçmez. Küçük deney ayrıca *v*'yi ölçer; *H* bu ölçümle yeniden hesaplanır. Varsayımlar açık: *v* veri boyutundan bağımsızdır; değerlendirme süresi eğitimin yanında küçüktür. Küçük veride bu varsayımlar kabadır (yükleme ve derleme payı büyüktür), bu yüzden *H* bir alt tahmin sayılır.

> **Sonuç: bütçe.** *H* = *nEN*/(3600 *v*), *r* = *n*ₖ*E*ₖ*N*ₖ/(*nEN*). Önce *r* küçük bir deney; hat çalışınca tam deney.

#### 5. Hata ayıklama sırası

Dört kapı vardır (Şekil 2). Teknik ayrıntı Aşama 3, Ders 0026'dadır; burada yalnız kapının eşiği ve neyi doğruladığı yazılır.

![Türetme kartı: 5. Hata ayıklama sırası](gorsel/k2-tur-02.png)

*Türetme kartı: Hata ayıklama sırası (adımlar numaralı).*

Neden bu sıra? Her kapı bir önceki katmanı varsayar. Başlangıç kaybı doğru veri ister. Tek batch ezberleme doğru kayıp ister. Tam eğitimin sonucu, doğrulanmış değerlendirme koduyla ölçülmezse anlamsızdır. Bir kapıyı atlayan kişi, sonraki kapıdaki belirtiyi yanlış katmana bağlar.

> **Sonuç: sıra.** Veri → başlangıç kaybı (ln *C*) → tek batch (kayıp < 0,01) → resmî ağırlık (fark < 0,05). Geçmeyen kapıda dur.

#### 6. Hata ayıklama günlüğü

Her hata ayıklama adımı bir kayıttır. Kayıt dört alan ve bir karardan oluşur:

- **Belirti:** gözlenen sayı ve beklenen sayı. "İlk kayıp 15,87; beklenen 2,30." Yorum yazılmaz.
- **Hipotez:** tek bir neden. "Girdi ölçeklenmemiş."
- **Deney:** hipotezi çürütebilecek en ucuz sınama. "Aynı ağırlıkla ölçekli girdide kaybı ölç."
- **Sonuç:** deneyin sayısı. "2,47: hipotez doğru."
- **Karar:** kodda ya da planda ne değişti.

Kayıtlar JSONL dosyasına eklenir: her satır bağımsız bir JSON nesnesidir; yarım kalan çalışmada da okunur (Aşama 3, Ders 0030, Bölüm 5). Günlüğün üç kullanımı vardır: aynı hipotezi iki kez denemezsin; yazarlara açılan sorun günlükten yazılır; Ders 9.2, Konu 5'teki Medium yazısının iskeleti günlüktür.

> **Sonuç: günlük.** Belirti, hipotez, deney, sonuç, karar. Bir kayıtta tek hipotez. Kayıt hata ayıklarken yazılır, sonra değil.

#### 7. Değerlendirme kodunun ayrıca doğrulanması

Eğitim kodu doğru, değerlendirme kodu yanlış olabilir. O zaman bütün karşılaştırmalar yanlıştır. Doğrulama: resmî ağırlık + senin değerlendirme kodun = makale sayısı. Fark eşikten büyükse fark değerlendirme kodundadır, çünkü ağırlık aynıdır.

Sık neden: test kümesi farklıdır. Bölmenin farklı olması yalnız gürültü eklemez; sızıntı (leakage) da yaratır. Türetme:

![Türetme kartı: 7. Değerlendirme kodunun ayrıca doğrulanması](gorsel/k2-tur-03.png)

*Türetme kartı: Değerlendirme kodunun ayrıca doğrulanması (adımlar numaralı).*

%25 test bölmesinde bu oran yaklaşık %75'tir. Resmî model bu örnekleri eğitimde görmüştür; sayı şişer. Bu yüzden resmî ağırlıkla ölçülen sayı makaleden *yüksek* çıkarsa da hata ararsın.

> **Sonuç: değerlendirme.** Resmî ağırlıkla makale sayısı alınmadan eğitim sonucu yorumlanmaz. Farklı bölmede sızıntının beklenen oranı *N*/*N*ₜₒₚ'dur.

#### 8. Hedefe uzaklık: dört sayı

`x̄_b` bizim ortalamamız, *x̄*ₕ hedef (makale) ortalaması olsun; ikisi de yüzde doğruluk. Dört sayı raporlanır.

**(a) Mutlak fark.** `Δ = x̄_b − x̄_h` (puan). Birimi metrik birimidir.

**(b) Hedefin yüzdesi.** "Hedefin yüzde kaçına ulaşıldı" sorusu:

![Formül: \rho = 100\,\frac{\bar x_b}{\bar x_h}](gorsel/k2-form-01.png)

**(c) Hata oranı oranı.** Hata oranı *e* = 100 − *x̄*. Oran `e_b/e_h`. Neden gerekli? *ρ*'yu hata oranıyla yaz:

![Türetme kartı: 8. Hedefe uzaklık: dört sayı](gorsel/k2-tur-04.png)

*Türetme kartı: Hedefe uzaklık: dört sayı (adımlar numaralı).*

Hedef doğruluk yüksekse payda 100 − *e*ₕ yaklaşık 100'dür. O zaman `100 − ρ ≈ e_b − e_h`: *ρ* yalnız puan farkını gösterir. Hatanın göreli artışı `e_b/e_h − 1` ise büyük olabilir. Yüksek doğrulukta *ρ* her zaman %99'un üstünde çıkar ve yanıltır; hata oranı oranı farkı görünür kılar.

**(d) Kapanan aralık.** Makalenin katkısı bir temel çizgiye (baseline) göre ölçülür. Temel çizginin doğruluğu *x̄*₀ olsun. Kapanan aralık:

![Formül: g = 100\,\frac{\bar x_b - \bar x_0}{\bar x_h - \bar x_0}](gorsel/k2-form-02.png)

Türetme: makalenin temel çizgiye üstünlüğü *x̄*ₕ − *x̄*₀'dır; bizim üstünlüğümüz `x̄_b − x̄_0`'dır; oranı yüzdeye çevir. *g* = 100 tam yeniden üretmedir; *g* = 0 yöntemin hiçbir katkısını alamamaktır. Varsayım: temel çizgi aynı veri, aynı bölme ve aynı değerlendirme koduyla ölçülmüştür. Bu ölçüt "yöntemin kendi katkısının yüzde kaçını aldım?" sorusunu yanıtlar; *ρ* bunu yanıtlamaz.

**Kaba eleme.** Fark gürültü içinde mi? `n_b` ve *n*ₕ bağımsız tohumla `s_b` ve *s*ₕ örnek standart sapmaları verilmiş olsun. İki ortalamanın farkının standart hatası (Aşama 3, Ders 0030, Bölüm 6; Ders 9.1, Konu 4, Ölçüt 3):

![Türetme kartı: 8. Hedefe uzaklık: dört sayı](gorsel/k2-tur-05.png)

*Türetme kartı: Hedefe uzaklık: dört sayı (adımlar numaralı).*

Varsayımlar: tohumlar bağımsızdır; iki taraf aynı test kümesini kullanır ama farklı tohumlardır; *n* = 5 ile *s*'nin kendisi gürültülüdür ve 2 katsayısı iyimserdir (serbestlik derecesi 8 için %95 iki yanlı kritik değer 2,31'dir). Bu bir okuma aracıdır, test değildir; doğru test Ders 9.2, Konu 4'tedir.

**Ölçüm çözünürlüğü.** Test kümesinde *N*ₜₑ örnek varsa bir örnek 100/*N*ₜₑ puandır. 450 örnekte bir örnek 0,222 puandır. Bu birimden küçük farklar tek koşuda görülemez; tohum ortalamaları ise bu birimin beşte biri adımlarla değişir.

> **Sonuç: uzaklık raporu.** Dört sayı: Δ, *ρ*, `e_b/e_h`, *g*. Yanında 2 SE ve tohum sayısı. Yalnız *ρ* yazmak yüksek doğrulukta farkı gizler.

#### 9. Hedeften uzaklaşmanın sık görülen kaynakları

- **Farklı değerlendirme protokolü.** Makale epoch'lar içinde test kümesindeki en iyi sonucu raporlar; sen son epoch'u raporlarsın. Ya da makale tek ölçekli değil çok ölçekli test yapar; ya da metrik uygulaması farklıdır (ör. COCO AP için resmî araç yerine başka bir uygulama). Test kümesinde en iyi epoch'u seçmek, en iyi *m* gürültülü ölçümün en büyüğünü almaktır; beklenen değeri tek ölçümden büyüktür. Bu iyimser yanlılıktır (Elle örnek, Adım 6'da +0,18 puan).
- **Gizli ayrıntı.** Metinde yazmayan ama kodda olan bir adım: girdi ölçeği, ilklendirme, ağırlık sönümünün hangi parametrelere uygulandığı, warmup, gradyan kırpma, etiket yumuşatma. Ayar tablosundaki "varsayım" satırları bu adımların adayıdır.
- **Kütüphane sürümü.** Varsayılan değerler sürümle değişebilir. Örnek: scikit-learn 0.22 sürümünde `LogisticRegression`'ın varsayılan çözücüsü `liblinear`'dan `lbfgs`'e geçti. Aynı kod iki sürümde farklı model eğitir. Bu yüzden sürümler kaydedilir (Aşama 3, Ders 0030, Bölüm 4) ve sorun raporuna yazılır.
- **Donanım ve deterministik olmayan işlemler.** GPU'da toplama sırası değişir; sonuç son basamaklarda oynar (Aşama 3, Ders 0030, Bölüm 3). Bu fark tohum yayılımından küçükse hedeften uzaklaşmanın nedeni değildir.
- **Tohum seçimi.** Makale *n* tohumun ortalaması yerine en iyi tohumu raporlamış olabilir. Ayar tablosunda "tohum sayısı" alanı bu yüzden zorunludur.

#### 10. Sonucu yazarlarla paylaşmak ve sorun açmak

Raff'ın bulgusu (Pineau ve ark., Bölüm 2): yazar yardım edince başarı oranı %85, etmeyince %4. Yazara ulaşmak yeniden üretmenin bir adımıdır. Kanal sırası: resmî deponun sorun (issue) sayfası; depo yoksa makaledeki iletişim adresi; ICLR ve NeurIPS gibi OpenReview kullanan konferanslarda makalenin sayfası. Pineau ve ark. (Bölüm 4) NeurIPS 2019 yeniden üretme yarışmasında katılımcı ile yazar arasındaki iletişim için OpenReview'ın kullanıldığını yazar; seçilen raporlar ReScience C dergisinde yayımlandı.

İyi bir sorunun yapısı: kısa başlık (soru biçiminde); ortam (Python, kütüphane sürümleri, donanım); adımlar (tam komut, config, commit); beklenen sayı (tablo numarasıyla); gözlenen sayı (ortalama ± std, tohum sayısı); sorunun kendisi (tek soru); ek (resmî ağırlıkla değerlendirme sonucu: değerlendirme kodunun doğru olduğunu gösterir). Ton suçlayıcı olmaz: "sonuç yanlış" değil, "hangi protokolle üretildi?" diye sorulur. Bu yapının taslağını kod günlükten üretir.

> **Sonuç: paylaşım.** Sorun günlükten yazılır: ortam, adımlar, beklenen, gözlenen, tek soru. Resmî ağırlık sonucu eklenir.

### Elle örnek: "Makale K"yı yeniden üretmek

**Örnek düzeni.** "Makale K" bu ders için kurgulanmış bir makaledir; gerçek bir yayın değildir. Görev: scikit-learn'ün `digits` veri kümesi (1797 görüntü, 8×8 piksel, değer 0-16, *C* = 10 sınıf). Model: 64-64-10 MLP, ReLU. "Resmî kod" bu dersin betiğinde çalışır; makale sayısı ve resmî ağırlık oradan gelir. Böylece süreç baştan sona bu makinede yaklaşık 12 saniyede koşar. Bütün sayılar kod çıktısından alındı (Kod bölümü). Test kümesi 450 örnektir; doğruluklar 100/450 ≈ 0,222 puanın katlarıdır (doğru örnek sayısı/450). Hesabı tam sayılarla (doğru örnek sayısı) yaparız; böylece yuvarlama hatası olmaz.

#### Adım 1: hedef sayı

Makale (Tablo 1): 97,87 ± 0,25 (*n* = 5, ± std). Yazarların beş tohumu: 98,22; 97,78; 97,56; 98,00; 97,78. Doğru sayıları: 442, 440, 439, 441, 440.

![Türetme kartı: Adım 1: hedef sayı](gorsel/k2-tur-06.png)

*Türetme kartı: Adım 1: hedef sayı (adımlar numaralı).*

#### Adım 2: ayar tablosu ve çelişki

Ana metin değerlendirme protokolünü yazmıyor. İlk taslakta `degerlendirme` alanı eksik çıkar. Kural: alan silinmez; "son epoch test doğruluğu" değeriyle "varsayım" kaynağı yazılır. Ağırlık sönümünde çelişki var: ek 10⁻⁴, resmî config 5·10⁻⁴. Kural (Bölüm 3): sayıyı üretmek için kodun değeri. Ucuz deney: 10 epoch, 3 tohum. İki değerde de son epoch doğrulukları 96,67; 96,44; 96,67 (ortalama 96,59). Fark 0,00: bu çelişki bu sonuç için önemsiz. Günlüğe kayıt 1 olarak yazılır.

#### Adım 3: dört kapı

![Türetme kartı: Adım 3: dört kapı](gorsel/k2-tur-07.png)

*Türetme kartı: Adım 3: dört kapı (adımlar numaralı).*

#### Adım 4: küçültülmüş deney

Tam deney: *n* = 5, *E* = 30, *N* = 1347. Örnek geçişi 5·30·1347 = 202 050. Küçük deney: *n*ₖ = 1, *E*ₖ = 5, *N*ₖ = ⌊1347/4⌋ = 336. Örnek geçişi 1·5·336 = 1680. Oran *r* = 1680/202 050 = 0,00831, yani %0,83. Sonuç: test doğruluğu %90,22; şans düzeyi 100/10 = 10. Hat çalışıyor; tam deneye geçilir. Bu makinede tam deney birkaç saniyedir: *H* < 0,01 saat.

#### Adım 5: tam deney ve dört sayı

Bizim beş tohum (son epoch): 97,56; 97,78; 97,33; 97,78; 98,00. Doğru sayıları: 439, 440, 438, 440, 441.

![Türetme kartı: Adım 5: tam deney ve dört sayı](gorsel/k2-tur-08.png)

*Türetme kartı: Adım 5: tam deney ve dört sayı (adımlar numaralı).*

Okuma: *ρ* = 99,82% "tam" der; *g* = 81,8% yöntemin katkısının beşte birinin eksik olduğunu söyler; kaba eleme farkın gürültü içinde olabileceğini söyler. Üçü birlikte okununca karar: fark küçük, ama bir nedeni olabilir; günlükte kayıt 5 açılır.

#### Adım 6: protokol hipotezi

Hipotez: resmî `train.py` test kümesinde epoch'lar içindeki en iyi doğruluğu raporluyor. Deney: aynı beş koşuda her epoch'un test doğruluğu zaten kayıtlı; her tohumun en büyüğünü al. Sonuç (epoch 18, 15, 16, 19, 20'de): 97,56; 98,00; 98,00; 97,78; 98,00. Doğru sayıları 439, 441, 441, 440, 441; toplam 2202; ortalama 440,4 örnek = 97,87. Hedefle aynı. Ortalamadan farklar −1,4; 0,6; 0,6; −0,4; 0,6; kareler toplamı 3,2; *s* = √(0,8)·0,2222 = 0,1988 ≈ 0,20. İyimser pay: 97,87 − 97,69 = +0,18 puan. Kayıt 6: rapora iki sayı girer ve yazarlara protokol sorusu açılır.

Not: en iyi epoch protokolüyle ortalamanın hedefle tam aynı çıkması (440,4 = 440,4) bir rastlantıdır. Yeniden üretmede beklenen, tohum gürültüsü içinde bir uyumdur; birebir eşitlik değil.

### Kod: yeniden üretme proje iskeleti

Dosya: `asama-9/kod/0006_yeniden_uretme_iskeleti.py`. Müfredatın üç parçası buradadır: yapılandırma dosyası (`cikti/0006_ayar.json`), tohum sabitleme (Aşama 3, Ders 0030'daki `tohum_sabitle`, değiştirilmeden kopyalandı), hata ayıklama günlüğüne kayıt ekleyen yardımcı (`gunluge_yaz`, `cikti/0006_hata_gunlugu.jsonl`). Bu makinede Aşama 2 ortamıyla (Python 3.12, NumPy 2.5.5, scikit-learn 1.9.1) çalıştırıldı; tek koşu yaklaşık 12 saniye sürer. PyTorch bu ortamda kurulu olduğu için `tohum_sabitle` onu da tohumlar; MLP yalnız NumPy'dadır.

```
"""Ders 0006 — Makale yeniden üretme: proje iskeleti.

Bu betik küçük bir yeniden üretme projesini baştan sona yürütür:
  0. Ortak parçalar: tohum_sabitle (Aşama 3, Ders 0030), yapılandırma denetimi,
     hata ayıklama günlüğü yardımcısı (belirti, hipotez, deney, sonuç).
  1. "Makale K": bu ders için kurgulanmış kısa makale. Resmî kodu bu betikte çalışır;
     makale sayısı ve resmî ağırlık buradan gelir (gerçek bir yayın değildir).
  2. Yapılandırma dosyası: her ayarın değeri ve kaynağı; ek ile kod çelişkisi.
  3. Hata ayıklama sırası: veri yükleme, başlangıç kaybı, tek batch ezberleme,
     resmî ağırlıkla değerlendirme.
  4. Küçültülmüş deney ve hesap bütçesi.
  5. Tam yeniden üretme (5 tohum), hedefe uzaklık ve "yüzde kaç" hesabı.
  6. Hedeften uzaklaşmanın nedeni: değerlendirme protokolü; sorun (issue) taslağı.
Yalnız CPU, NumPy + scikit-learn (yalnız veri ve temel çizgi); tohum sabit.
"""
import importlib
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")                          # ekran yok; PNG'ye çiz
import matplotlib.pyplot as plt
import sklearn
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

sys.stdout.reconfigure(encoding="utf-8")       # Windows konsolunda Türkçe harfler
KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
CIKTI.mkdir(exist_ok=True)
GUNLUK = CIKTI / "0006_hata_gunlugu.jsonl"


# ================================================================ 0. ortak parçalar
def tohum_sabitle(tohum, deterministik=False):
    """Bütün rastgelelik kaynaklarını tek tohumdan kur. Torch varsa onu da kur."""
    os.environ["PYTHONHASHSEED"] = str(tohum)        # yalnız alt süreçlere etkir; bu süreç zaten başladı
    random.seed(tohum)                               # Python rastgele sayıları
    np.random.seed(tohum)                            # NumPy global üreteci
    try:
        torch = importlib.import_module("torch")
    except ImportError:
        return None                                  # torch yok: burada biter
    torch.manual_seed(tohum)                         # CPU ve CUDA üreteçleri
    torch.cuda.manual_seed_all(tohum)                # çok GPU için açık çağrı (zararsız)
    if deterministik:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":16:8")   # CUDA başlamadan önce kurulmalı
        torch.backends.cudnn.benchmark = False       # algoritma seçimi sabit
        torch.backends.cudnn.deterministic = True    # cuDNN evrişimleri deterministik
        torch.use_deterministic_algorithms(True, warn_only=True)   # deterministiği olmayan işlem uyarı verir
    return torch


ZORUNLU = ["mimari", "on_isleme", "artirma", "eniyileyici", "ogrenme_orani", "momentum",
           "agirlik_sonumu", "cizelge", "batch", "epoch", "tohum_sayisi", "bolme", "degerlendirme"]


def ayar_denetle(ayar):
    """Eksik alanı, kaynağı 'varsayım' olanı ve çelişkiyi listeler."""
    eksik = [a for a in ZORUNLU if a not in ayar]
    varsayim = [a for a in ZORUNLU if a in ayar and ayar[a]["kaynak"].startswith("varsayım")]
    celiski = [a for a in ZORUNLU if a in ayar and "celiski" in ayar[a]]
    return eksik, varsayim, celiski


def gunluge_yaz(belirti, hipotez, deney, sonuc, karar=""):
    """Hata ayıklama günlüğüne bir kayıt ekler (JSONL: her satır bir kayıt). Sıra numarası döner."""
    onceki = GUNLUK.read_text(encoding="utf-8").splitlines() if GUNLUK.exists() else []
    kayit = {"no": len(onceki) + 1, "zaman": time.strftime("%Y-%m-%d %H:%M:%S"),
             "belirti": belirti, "hipotez": hipotez, "deney": deney, "sonuc": sonuc, "karar": karar}
    with GUNLUK.open("a", encoding="utf-8") as f:
        f.write(json.dumps(kayit, ensure_ascii=False) + "\n")
    return kayit["no"]


def gunlugu_md():
    """JSONL günlüğünü Markdown tablosuna çevirir (zaman sütunu yazılmaz)."""
    satirlar = [json.loads(s) for s in GUNLUK.read_text(encoding="utf-8").splitlines()]
    cikis = ["| no | belirti | hipotez | deney | sonuç | karar |", "|---|---|---|---|---|---|"]
    for k in satirlar:
        cikis.append(f"| {k['no']} | {k['belirti']} | {k['hipotez']} | {k['deney']} | {k['sonuc']} | {k['karar']} |")
    return "\n".join(cikis)


# ---- küçük MLP (NumPy): 64 -> H -> 10, ReLU, softmax çapraz entropi
def mlp_kur(gizli, rng):
    """He ilklendirme (ReLU için), sapmalar sıfır."""
    return {"W1": rng.normal(0, np.sqrt(2 / 64), (64, gizli)), "b1": np.zeros(gizli),
            "W2": rng.normal(0, np.sqrt(2 / gizli), (gizli, 10)), "b2": np.zeros(10)}


def ileri(p, X):
    h = np.maximum(0, X @ p["W1"] + p["b1"])
    return h, h @ p["W2"] + p["b2"]                 # gizli çıkış ve logit


def kayip_ve_gradyan(p, X, y):
    h, z = ileri(p, X)
    z = z - z.max(axis=1, keepdims=True)             # sayısal kararlılık: logsumexp kaydırması
    pr = np.exp(z)
    pr /= pr.sum(axis=1, keepdims=True)
    B = len(y)
    kayip = -np.log(pr[np.arange(B), y]).mean()
    dz = pr.copy()
    dz[np.arange(B), y] -= 1
    dz /= B                                          # ortalama kaybın logit gradyanı: (p - onehot)/B
    g = {"W2": h.T @ dz, "b2": dz.sum(0)}
    dh = (dz @ p["W2"].T) * (h > 0)                  # ReLU türevi
    g["W1"] = X.T @ dh
    g["b1"] = dh.sum(0)
    return kayip, g


def dogruluk(p, X, y):
    return 100.0 * (ileri(p, X)[1].argmax(1) == y).mean()


def egit(ayar, X_tr, y_tr, X_te, y_te, tohum, epoch=None):
    """SGD + momentum, kosinüs çizelgesi (adım başına), L2 ağırlık sönümü (gradyana eklenir).
    Her epoch sonunda test doğruluğu da kaydedilir (yalnız protokol karşılaştırması için)."""
    tohum_sabitle(tohum)
    rng = np.random.default_rng(tohum)
    p = mlp_kur(ayar["mimari"]["deger"]["gizli"], rng)
    v = {k: np.zeros_like(w) for k, w in p.items()}
    E = epoch or ayar["epoch"]["deger"]
    B = ayar["batch"]["deger"]
    eta0, beta = ayar["ogrenme_orani"]["deger"], ayar["momentum"]["deger"]
    lam = ayar["agirlik_sonumu"]["deger"]
    adim_epoch = int(np.ceil(len(y_tr) / B))
    T, t = E * adim_epoch, 0
    kayiplar, test_acc, en_iyi = [], [], (-1.0, None)
    for e in range(E):
        sira = rng.permutation(len(y_tr))
        for i in range(adim_epoch):
            idx = sira[i * B:(i + 1) * B]
            L, g = kayip_ve_gradyan(p, X_tr[idx], y_tr[idx])
            eta = 0.5 * eta0 * (1 + np.cos(np.pi * t / T))   # kosinüs: eta0'dan 0'a
            for k in p:
                gk = g[k] + (lam * p[k] if k.startswith("W") else 0)   # sapmaya sönüm yok
                v[k] = beta * v[k] + gk
                p[k] = p[k] - eta * v[k]
            kayiplar.append(L)
            t += 1
        acc = dogruluk(p, X_te, y_te)
        test_acc.append(acc)
        if acc > en_iyi[0]:
            en_iyi = (acc, {k: w.copy() for k, w in p.items()})
    return p, np.array(kayiplar), np.array(test_acc), en_iyi


# ================================================================ 1. Makale K ve resmî kod
print("=== 1. Makale K (kurgusal): resmî kodun çalıştırılması ===")
if GUNLUK.exists():
    GUNLUK.unlink()                                  # her koşu temiz günlükle başlar
X_ham, y = load_digits(return_X_y=True)              # 1797 görüntü, 8x8 = 64 piksel, değer 0..16
print(f"veri: X {X_ham.shape}, y {y.shape}, piksel aralığı {X_ham.min():.0f}..{X_ham.max():.0f}, "
      f"sınıf sayısı {len(np.unique(y))}")

RESMI = {   # resmî depodaki config (makale metni ve ekle çelişebilir)
    "mimari": {"deger": {"gizli": 64, "aktivasyon": "ReLU"}, "kaynak": "makale Bölüm 3"},
    "on_isleme": {"deger": "x / 16", "kaynak": "resmî kod data.py"},
    "artirma": {"deger": "yok", "kaynak": "makale Bölüm 4"},
    "eniyileyici": {"deger": "SGD + momentum", "kaynak": "makale Bölüm 4"},
    "ogrenme_orani": {"deger": 0.05, "kaynak": "makale Tablo 5 (ek)"},
    "momentum": {"deger": 0.9, "kaynak": "makale Tablo 5 (ek)"},
    "agirlik_sonumu": {"deger": 5e-4, "kaynak": "resmî kod config.yaml",
                       "celiski": "ek Tablo 5: 1e-4"},
    "cizelge": {"deger": "kosinüs, adım başına, warmup yok", "kaynak": "resmî kod train.py"},
    "batch": {"deger": 32, "kaynak": "makale Bölüm 4"},
    "epoch": {"deger": 30, "kaynak": "makale Bölüm 4"},
    "tohum_sayisi": {"deger": 5, "kaynak": "makale Tablo 1 dipnotu"},
    "bolme": {"deger": "test_size=0.25, stratify=y, random_state=0", "kaynak": "resmî kod data.py"},
    "degerlendirme": {"deger": "epoch'lar içinde en yüksek test doğruluğu", "kaynak": "resmî kod train.py"},
}


def resmi_bolme(X):
    return train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)


X_tr, X_te, y_tr, y_te = resmi_bolme(X_ham / 16.0)
yazar = []
for s in range(5):                                   # yazarların 5 tohumu (resmî protokol: en iyi epoch)
    _, _, acc_e, en_iyi = egit(RESMI, X_tr, y_tr, X_te, y_te, tohum=s)
    yazar.append(en_iyi[0])
    if s == 0:
        RESMI_AGIRLIK = en_iyi[1]                    # "yayımlanan" ağırlık: tohum 0, en iyi epoch
hedef_ort, hedef_std = np.mean(yazar), np.std(yazar, ddof=1)
print("yazarların tohum sonuçları (%):", np.round(yazar, 2))
print(f"MAKALE SAYISI (Tablo 1): test doğruluğu {hedef_ort:.2f} ± {hedef_std:.2f} (n=5, ± std)")
print(f"resmî ağırlık için makale sayısı (ek Tablo 6, tohum 0): {yazar[0]:.2f}")

# ================================================================ 2. yapılandırma dosyası
print("\n=== 2. Yapılandırma: makale + ek + resmî koddan çıkarılan ayarlar ===")
BIZIM = json.loads(json.dumps(RESMI))                # derin kopya
del BIZIM["degerlendirme"]                           # makale metni protokolü yazmıyor: önce eksik
eksik, varsayim, celiski = ayar_denetle(BIZIM)
print("ilk taslak -> eksik:", eksik, "| varsayım:", varsayim, "| çelişki:", celiski)
BIZIM["degerlendirme"] = {"deger": "son epoch test doğruluğu",
                          "kaynak": "varsayım (makale metni yazmıyor)"}
eksik, varsayim, celiski = ayar_denetle(BIZIM)
print("ikinci taslak -> eksik:", eksik, "| varsayım:", varsayim, "| çelişki:", celiski)
(CIKTI / "0006_ayar.json").write_text(json.dumps(BIZIM, ensure_ascii=False, indent=2), encoding="utf-8")
print("yazıldı: cikti/0006_ayar.json")

# çelişki için ucuz deney: iki değerle 3 tohum, kısa koşu (10 epoch)
print("-- çelişki deneyi: ağırlık sönümü 1e-4 (ek) ile 5e-4 (kod), 10 epoch, 3 tohum, son epoch --")
celiski_sonuc = {}
for lam in (1e-4, 5e-4):
    a = json.loads(json.dumps(BIZIM))
    a["agirlik_sonumu"]["deger"] = lam
    acc = [egit(a, X_tr, y_tr, X_te, y_te, tohum=s, epoch=10)[2][-1] for s in range(3)]
    celiski_sonuc[lam] = acc
    print(f"lambda={lam:.0e}: {np.round(acc, 2)}  ortalama {np.mean(acc):.2f}")
fark = np.mean(celiski_sonuc[5e-4]) - np.mean(celiski_sonuc[1e-4])
gunluge_yaz("ek Tablo 5 ağırlık sönümü 1e-4, resmî config 5e-4",
            "makale sayısını resmî kod üretti; kodun değeri geçerli",
            "10 epoch, 3 tohum, iki değer", f"ortalama fark {fark:+.2f} puan",
            "karar kuralı: sayıyı üretmek için resmî kod (5e-4); ikisi de ayar dosyasında")

# ================================================================ 3. hata ayıklama sırası
print("\n=== 3. Hata ayıklama sırası ===")
print("-- 3a. veri yükleme --")
X_tr_h, X_te_h, _, _ = resmi_bolme(X_ham)            # ilk sürümümüz: ölçekleme unutuldu
print(f"bizim yükleyici: eğitim {X_tr_h.shape}, test {X_te_h.shape}, max piksel {X_tr_h.max():.1f} "
      f"(beklenen 1.0), sınıf sayımları eğitim {np.bincount(y_tr).min()}..{np.bincount(y_tr).max()}")
gunluge_yaz("girdi en büyük değeri 16.0, beklenen 1.0", "x/16 ölçeklemesi atlandı",
            "yükleyici çıktısının min/max değerine bak", "max 16.0: hipotez doğru", "yükleyiciye x/16 eklendi")

print("-- 3b. başlangıç kaybı (beklenen ln 10) --")
rng0 = np.random.default_rng(0)
p0 = mlp_kur(64, rng0)
L_ham, _ = kayip_ve_gradyan(p0, X_tr_h, y_tr)
L_olcekli, _ = kayip_ve_gradyan(p0, X_tr, y_tr)
print(f"ln 10 = {np.log(10):.4f} | ölçeksiz girdiyle ilk kayıp {L_ham:.4f} | x/16 ile ilk kayıp {L_olcekli:.4f}")
L_son = None
for olcek in (1.0, 0.01):
    p0s = dict(p0, W2=p0["W2"] * olcek)
    L_son, _ = kayip_ve_gradyan(p0s, X_tr, y_tr)
    print(f"  son katman ölçeği {olcek}: ilk kayıp {L_son:.4f}  |fark ln10| = {abs(L_son - np.log(10)):.4f}")
gunluge_yaz(f"ölçeksiz girdide ilk kayıp {L_ham:.2f} >> ln10",
            "büyük girdi büyük logit üretiyor", "aynı ağırlıkla x/16 girdiyle kaybı ölç",
            f"x/16 ile {L_olcekli:.2f}", "ölçekleme doğrulandı; ilk kayıp ln10 civarında")

print("-- 3c. tek batch ezberleme (32 örnek, ağırlık sönümü yok, eşik 0.01) --")
tohum_sabitle(0)
rng1 = np.random.default_rng(0)
p1 = mlp_kur(64, rng1)
v1 = {k: np.zeros_like(w) for k, w in p1.items()}
Xb, yb = X_tr[:32], y_tr[:32]
ezber = []
for adim in range(300):
    L, g = kayip_ve_gradyan(p1, Xb, yb)
    ezber.append(L)
    for k in p1:
        v1[k] = 0.9 * v1[k] + g[k]
        p1[k] -= 0.05 * v1[k]
ilk_alt = next(i for i, x in enumerate(ezber) if x < 0.01)
print(f"adım 0: {ezber[0]:.4f}  adım 100: {ezber[100]:.4f}  adım 299: {ezber[-1]:.5f}  "
      f"ilk kez < 0.01: adım {ilk_alt}  -> {'geçti' if ezber[-1] < 0.01 else 'KALDI'}")
print(f"batch doğruluğu: {dogruluk(p1, Xb, yb):.1f}%")

print("-- 3d. resmî ağırlıkla değerlendirme (eşik: makale sayısından fark < 0.05 puan) --")
X_tr2, X_te2, y_tr2, y_te2 = train_test_split(X_ham / 16.0, y, test_size=0.25, random_state=42)
acc_yanlis = dogruluk(RESMI_AGIRLIK, X_te2, y_te2)   # ilk değerlendirme kodumuz: bölme farklı
print(f"bizim ilk değerlendirme kodu (random_state=42, stratify yok): {acc_yanlis:.2f}  "
      f"makale {yazar[0]:.2f}  fark {acc_yanlis - yazar[0]:+.2f} -> "
      f"{'geçti' if abs(acc_yanlis - yazar[0]) < 0.05 else 'KALDI'}")
X_ham_tr, X_ham_te = resmi_bolme(X_ham)[:2]
sizinti = np.mean([any((r == X_ham_tr).all(1)) for r in train_test_split(
    X_ham, y, test_size=0.25, random_state=42)[1]])
print(f"  bu test kümesinin {100 * sizinti:.1f}%'i resmî eğitim kümesinde (sızıntı: sayı şişer)")
acc_dogru = dogruluk(RESMI_AGIRLIK, X_te, y_te)
print(f"düzeltilmiş değerlendirme (resmî bölme): {acc_dogru:.2f}  makale {yazar[0]:.2f}  "
      f"fark {acc_dogru - yazar[0]:+.2f} -> {'geçti' if abs(acc_dogru - yazar[0]) < 0.05 else 'KALDI'}")
gunluge_yaz(f"resmî ağırlıkla {acc_yanlis:.2f}, makale {yazar[0]:.2f}",
            "test kümesi farklı (bölme ayarı)", "resmî data.py'deki bölmeyi kullan",
            f"{acc_dogru:.2f}: makaleyle aynı", "değerlendirme kodu doğrulandı")

# ================================================================ 4. küçültülmüş deney ve bütçe
print("\n=== 4. Küçültülmüş deney ve hesap bütçesi ===")
n_kucuk = len(y_tr) // 4
t0 = time.perf_counter()
_, k_kayip, k_acc, _ = egit(BIZIM, X_tr[:n_kucuk], y_tr[:n_kucuk], X_te, y_te, tohum=0, epoch=5)
sure = time.perf_counter() - t0
v_olcum = 5 * n_kucuk / sure                         # saniyede işlenen örnek (değerlendirme dahil)
print(f"küçük deney: {n_kucuk} örnek, 5 epoch, 1 tohum -> son test doğruluğu {k_acc[-1]:.2f}% "
      f"(şans düzeyi 10%)")
E, N, n_tohum = BIZIM["epoch"]["deger"], len(y_tr), BIZIM["tohum_sayisi"]["deger"]
H_tam = n_tohum * E * N / (v_olcum * 3600)
oran_kucuk = (5 * n_kucuk) / (n_tohum * E * N)
print(f"tam deney maliyeti (örnek geçişi): {n_tohum} x {E} x {N} = {n_tohum * E * N}; "
      f"küçük deney bunun {100 * oran_kucuk:.2f}%'i")
print(f"ölçülen hız ve tam deney tahmini: v ve H makineye bağlı; H < 0.01 saat "
      f"-> {'evet' if H_tam < 0.01 else 'hayır'}")

# ================================================================ 5. tam yeniden üretme
print("\n=== 5. Tam yeniden üretme: 5 tohum, bizim ayar (son epoch) ===")
bizim, egriler, tum_acc = [], [], []
for s in range(5):
    _, kay, acc_e, en_iyi = egit(BIZIM, X_tr, y_tr, X_te, y_te, tohum=100 + s)   # yazarlarınkinden farklı tohum
    bizim.append(acc_e[-1])
    egriler.append(kay)
    tum_acc.append(acc_e)
bizim = np.array(bizim)
tum_acc = np.array(tum_acc)
ort, std = bizim.mean(), bizim.std(ddof=1)
print("bizim tohum sonuçları (%):", np.round(bizim, 2))
print(f"bizim: {ort:.2f} ± {std:.2f} (n=5)   hedef: {hedef_ort:.2f} ± {hedef_std:.2f} (n=5)")
delta = ort - hedef_ort
rho = 100 * ort / hedef_ort
e_b, e_h = 100 - ort, 100 - hedef_ort
taban = LogisticRegression(max_iter=2000).fit(X_tr, y_tr).score(X_te, y_te) * 100
kapanan = 100 * (ort - taban) / (hedef_ort - taban)
se = np.sqrt(std ** 2 / 5 + hedef_std ** 2 / 5)
print(f"mutlak fark      Delta = {delta:+.2f} puan")
print(f"hedefin yüzdesi  rho   = {rho:.2f}%")
print(f"hata oranı       bizim {e_b:.2f}%  hedef {e_h:.2f}%  oran {e_b / e_h:.2f}x")
print(f"temel çizgi (lojistik regresyon) {taban:.2f}% -> kapanan aralık {kapanan:.1f}%")
print(f"kaba eleme: |Delta| = {abs(delta):.2f}, 2*SE = {2 * se:.2f} -> "
      f"{'gürültü içinde' if abs(delta) < 2 * se else 'belirgin fark'}")
gunluge_yaz(f"5 tohum ortalaması {ort:.2f}, hedef {hedef_ort:.2f} (Delta {delta:+.2f})",
            "fark değerlendirme protokolünden (makale en iyi epoch'u raporluyor olabilir)",
            "aynı koşularda epoch'lar içindeki en yüksek test doğruluğunu hesapla",
            "aşağıda (bölüm 6)", "")

# ================================================================ 6. hedeften uzaklaşmanın nedeni ve issue taslağı
print("\n=== 6. Hedeften uzaklaşmanın nedeni: değerlendirme protokolü ===")
bizim_maks = tum_acc.max(axis=1)
ort_m, std_m = bizim_maks.mean(), bizim_maks.std(ddof=1)
se_m = np.sqrt(std_m ** 2 / 5 + hedef_std ** 2 / 5)
print(f"aynı koşular, en iyi epoch protokolü: {ort_m:.2f} ± {std_m:.2f}  hedef {hedef_ort:.2f}  "
      f"Delta {ort_m - hedef_ort:+.2f}  2*SE {2 * se_m:.2f} -> "
      f"{'gürültü içinde' if abs(ort_m - hedef_ort) < 2 * se_m else 'belirgin fark'}")
print(f"en iyi epoch seçiminin iyimser payı (bizim koşular): {ort_m - ort:+.2f} puan")
en_iyi_epoch = tum_acc.argmax(axis=1) + 1
print("en iyi epoch (tohum başına):", en_iyi_epoch.tolist(), "| o epoch doğrulukları:", np.round(bizim_maks, 2))
gunluge_yaz("son epoch ile hedef arasında fark", "protokol farkı",
            "en iyi epoch protokolüyle yeniden hesap", f"{ort_m:.2f} (hedef {hedef_ort:.2f})",
            "rapora iki sayı: son epoch (dürüst) ve en iyi epoch (makale protokolü); yazarlara sorun aç")

print("\n-- hata ayıklama günlüğü (Markdown) --")
print(gunlugu_md())
print("\n-- sorun (issue) taslağı --")
print(f"""Başlık: Tablo 1 değerlendirme protokolü: son epoch mu, en iyi epoch mu?
Ortam: Python {sys.version.split()[0]}, NumPy {np.__version__}, scikit-learn {sklearn.__version__}, CPU
Adımlar: resmî config + resmî bölme, 5 tohum, 30 epoch.
Beklenen: Tablo 1 {hedef_ort:.2f} ± {hedef_std:.2f}
Gözlenen: son epoch {ort:.2f} ± {std:.2f}; en iyi epoch {ort_m:.2f} ± {std_m:.2f}
Soru: train.py test kümesinde en iyi epoch'u seçiyor. Tablo 1 bu protokolle mi üretildi?
Ek: resmî ağırlıkla değerlendirme makale sayısını veriyor ({acc_dogru:.2f}).""")

# ---------------------------------------------------------------- şekiller
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
ax[0].semilogy(ezber, color="#4C72B0")
ax[0].axhline(np.log(10), color="gray", ls="--", lw=1)
ax[0].text(299, np.log(10) * 1.15, "ln 10", ha="right", fontsize=8)
ax[0].axhline(0.01, color="#C44E52", ls=":", lw=1)
ax[0].text(299, 0.0115, "eşik 0,01", ha="right", fontsize=8, color="#C44E52")
ax[0].set_ylim(top=5)
ax[0].set_xlabel("adım")
ax[0].set_ylabel("kayıp (log ölçek)")
ax[0].set_title("Tek batch ezberleme (32 örnek)", fontsize=10)
for kay in egriler:
    ax[1].plot(np.convolve(kay, np.ones(43) / 43, mode="valid"), lw=1)
ax[1].set_yscale("log")
ax[1].set_xlabel("adım (43 adımlık kayan ortalama)")
ax[1].set_title("Tam eğitim, 5 tohum", fontsize=10)
fig.tight_layout()
fig.savefig(CIKTI / "0006_kayip_egrileri.png", dpi=120)
plt.close(fig)

fig, ax = plt.subplots(figsize=(7.5, 3.4))
ax.axhspan(hedef_ort - hedef_std, hedef_ort + hedef_std, color="#DD8452", alpha=0.25,
           label="makale: ortalama ± std")
ax.axhline(hedef_ort, color="#DD8452", lw=1.5)
x = np.arange(1, tum_acc.shape[1] + 1)
for i, a in enumerate(tum_acc):
    ax.plot(x, a, color="#4C72B0", lw=0.8, alpha=0.7, label="bizim 5 tohum (her epoch)" if i == 0 else None)
ax.scatter(np.full(5, x[-1] + 0.6), bizim, color="#4C72B0", zorder=3, s=18, label="son epoch")
ax.scatter(en_iyi_epoch, bizim_maks, color="#C44E52", marker="^", zorder=3, s=22, label="en iyi epoch")
ax.set_ylim(93, 100)
ax.set_xlabel("epoch")
ax.set_ylabel("test doğruluğu (%)")
ax.set_title("Hedefe uzaklık: son epoch ile en iyi epoch protokolü", fontsize=10)
ax.legend(fontsize=7, loc="lower right")
fig.tight_layout()
fig.savefig(CIKTI / "0006_hedef_uzaklik.png", dpi=120)
plt.close(fig)
print("\nPNG: 0006_kayip_egrileri.png, 0006_hedef_uzaklik.png")
```

Gerçek çıktı:

```
=== 1. Makale K (kurgusal): resmî kodun çalıştırılması ===
veri: X (1797, 64), y (1797,), piksel aralığı 0..16, sınıf sayısı 10
yazarların tohum sonuçları (%): [98.22 97.78 97.56 98.   97.78]
MAKALE SAYISI (Tablo 1): test doğruluğu 97.87 ± 0.25 (n=5, ± std)
resmî ağırlık için makale sayısı (ek Tablo 6, tohum 0): 98.22

=== 2. Yapılandırma: makale + ek + resmî koddan çıkarılan ayarlar ===
ilk taslak -> eksik: ['degerlendirme'] | varsayım: [] | çelişki: ['agirlik_sonumu']
ikinci taslak -> eksik: [] | varsayım: ['degerlendirme'] | çelişki: ['agirlik_sonumu']
yazıldı: cikti/0006_ayar.json
-- çelişki deneyi: ağırlık sönümü 1e-4 (ek) ile 5e-4 (kod), 10 epoch, 3 tohum, son epoch --
lambda=1e-04: [96.67 96.44 96.67]  ortalama 96.59
lambda=5e-04: [96.67 96.44 96.67]  ortalama 96.59

=== 3. Hata ayıklama sırası ===
-- 3a. veri yükleme --
bizim yükleyici: eğitim (1347, 64), test (450, 64), max piksel 16.0 (beklenen 1.0), sınıf sayımları eğitim 131..137
-- 3b. başlangıç kaybı (beklenen ln 10) --
ln 10 = 2.3026 | ölçeksiz girdiyle ilk kayıp 15.8734 | x/16 ile ilk kayıp 2.4686
  son katman ölçeği 1.0: ilk kayıp 2.4686  |fark ln10| = 0.1660
  son katman ölçeği 0.01: ilk kayıp 2.3021  |fark ln10| = 0.0005
-- 3c. tek batch ezberleme (32 örnek, ağırlık sönümü yok, eşik 0.01) --
adım 0: 2.3387  adım 100: 0.0119  adım 299: 0.00374  ilk kez < 0.01: adım 118  -> geçti
batch doğruluğu: 100.0%
-- 3d. resmî ağırlıkla değerlendirme (eşik: makale sayısından fark < 0.05 puan) --
bizim ilk değerlendirme kodu (random_state=42, stratify yok): 100.00  makale 98.22  fark +1.78 -> KALDI
  bu test kümesinin 75.1%'i resmî eğitim kümesinde (sızıntı: sayı şişer)
düzeltilmiş değerlendirme (resmî bölme): 98.22  makale 98.22  fark +0.00 -> geçti

=== 4. Küçültülmüş deney ve hesap bütçesi ===
küçük deney: 336 örnek, 5 epoch, 1 tohum -> son test doğruluğu 90.22% (şans düzeyi 10%)
tam deney maliyeti (örnek geçişi): 5 x 30 x 1347 = 202050; küçük deney bunun 0.83%'i
ölçülen hız ve tam deney tahmini: v ve H makineye bağlı; H < 0.01 saat -> evet

=== 5. Tam yeniden üretme: 5 tohum, bizim ayar (son epoch) ===
bizim tohum sonuçları (%): [97.56 97.78 97.33 97.78 98.  ]
bizim: 97.69 ± 0.25 (n=5)   hedef: 97.87 ± 0.25 (n=5)
mutlak fark      Delta = -0.18 puan
hedefin yüzdesi  rho   = 99.82%
hata oranı       bizim 2.31%  hedef 2.13%  oran 1.08x
temel çizgi (lojistik regresyon) 96.89% -> kapanan aralık 81.8%
kaba eleme: |Delta| = 0.18, 2*SE = 0.32 -> gürültü içinde

=== 6. Hedeften uzaklaşmanın nedeni: değerlendirme protokolü ===
aynı koşular, en iyi epoch protokolü: 97.87 ± 0.20  hedef 97.87  Delta +0.00  2*SE 0.29 -> gürültü içinde
en iyi epoch seçiminin iyimser payı (bizim koşular): +0.18 puan
en iyi epoch (tohum başına): [18, 15, 16, 19, 20] | o epoch doğrulukları: [97.56 98.   98.   97.78 98.  ]

-- hata ayıklama günlüğü (Markdown) --
| no | belirti | hipotez | deney | sonuç | karar |
|---|---|---|---|---|---|
| 1 | ek Tablo 5 ağırlık sönümü 1e-4, resmî config 5e-4 | makale sayısını resmî kod üretti; kodun değeri geçerli | 10 epoch, 3 tohum, iki değer | ortalama fark +0.00 puan | karar kuralı: sayıyı üretmek için resmî kod (5e-4); ikisi de ayar dosyasında |
| 2 | girdi en büyük değeri 16.0, beklenen 1.0 | x/16 ölçeklemesi atlandı | yükleyici çıktısının min/max değerine bak | max 16.0: hipotez doğru | yükleyiciye x/16 eklendi |
| 3 | ölçeksiz girdide ilk kayıp 15.87 >> ln10 | büyük girdi büyük logit üretiyor | aynı ağırlıkla x/16 girdiyle kaybı ölç | x/16 ile 2.47 | ölçekleme doğrulandı; ilk kayıp ln10 civarında |
| 4 | resmî ağırlıkla 100.00, makale 98.22 | test kümesi farklı (bölme ayarı) | resmî data.py'deki bölmeyi kullan | 98.22: makaleyle aynı | değerlendirme kodu doğrulandı |
| 5 | 5 tohum ortalaması 97.69, hedef 97.87 (Delta -0.18) | fark değerlendirme protokolünden (makale en iyi epoch'u raporluyor olabilir) | aynı koşularda epoch'lar içindeki en yüksek test doğruluğunu hesapla | aşağıda (bölüm 6) |  |
| 6 | son epoch ile hedef arasında fark | protokol farkı | en iyi epoch protokolüyle yeniden hesap | 97.87 (hedef 97.87) | rapora iki sayı: son epoch (dürüst) ve en iyi epoch (makale protokolü); yazarlara sorun aç |

-- sorun (issue) taslağı --
Başlık: Tablo 1 değerlendirme protokolü: son epoch mu, en iyi epoch mu?
Ortam: Python 3.12.10, NumPy 2.5.5, scikit-learn 1.9.1, CPU
Adımlar: resmî config + resmî bölme, 5 tohum, 30 epoch.
Beklenen: Tablo 1 97.87 ± 0.25
Gözlenen: son epoch 97.69 ± 0.25; en iyi epoch 97.87 ± 0.20
Soru: train.py test kümesinde en iyi epoch'u seçiyor. Tablo 1 bu protokolle mi üretildi?
Ek: resmî ağırlıkla değerlendirme makale sayısını veriyor (98.22).

PNG: 0006_kayip_egrileri.png, 0006_hedef_uzaklik.png
```

Satır satır açıklama:

- **Baş kısım.** `matplotlib.use("Agg")` ekran olmadan PNG çizer. `sys.stdout.reconfigure(encoding="utf-8")` Windows konsolunda Türkçe harfleri korur. `CIKTI` betiğin yanındaki `cikti/` klasörüdür; `GUNLUK` günlük dosyasının yoludur.
- **`tohum_sabitle`.** Aşama 3, Ders 0030'daki fonksiyonun aynısıdır: Python, NumPy global üreteci ve (kuruluysa) PyTorch tohumlanır. `deterministik=True` GPU'da cuDNN'i sabitler; bu betikte gerekmez. MLP ayrıca kendi `np.random.default_rng(tohum)` üretecini kullanır; böylece tohum her koşuyu tek başına belirler.
- **`ZORUNLU` ve `ayar_denetle`.** Bölüm 2'deki zorunlu alanlar. Fonksiyon üç liste döner: eksik alan, kaynağı "varsayım" ile başlayan alan, `celiski` anahtarı olan alan.
- **`gunluge_yaz`.** Var olan satırları sayıp sıra numarası verir; kaydı zaman damgasıyla JSONL dosyasının sonuna ekler. `ensure_ascii=False` Türkçe harfleri okunur bırakır. `gunlugu_md` dosyayı okuyup Markdown tablosu döndürür; zaman sütunu çıktıda yazılmaz, böylece çıktı koşudan koşuya aynıdır.
- **MLP.** `mlp_kur` He ilklendirmesidir: varyans 2/giriş. `kayip_ve_gradyan` softmax çapraz entropiyi hesaplar; logit'ten en büyüğü çıkarılır (sonuç değişmez, taşma önlenir). Logit gradyanı (*p* − onehot)/*B*'dir; ReLU türevi `h > 0` maskesidir.
- **`egit`.** Her epoch'ta veri karılır. Kosinüs çizelgesi adım başına: *η*ₜ = (1/2)*η*₀(1 + cos(*πt*/*T*)). Ağırlık sönümü gradyana *λW* olarak eklenir; sapmalara eklenmez. Momentum `v = beta*v + g`. Her epoch sonunda test doğruluğu kaydedilir: bu yalnız protokol karşılaştırması içindir. Gerçek bir projede model seçimi doğrulama kümesinde yapılır.
- **1. bölüm.** `RESMI` sözlüğü resmî deponun config'idir; her alanın kaynağı yazılıdır. `resmi_bolme` resmî bölmedir. Yazarların beş tohumu "en iyi epoch" protokolüyle koşulur; ortalama ve std makale sayısıdır. Tohum 0'ın en iyi epoch ağırlığı "resmî ağırlık"tır.
- **2. bölüm.** `json.loads(json.dumps(...))` derin kopyadır. Önce `degerlendirme` alanı silinir (metin yazmıyor) ve denetim eksik alanı yakalar. Alan "varsayım" ile eklenir; dosya yazılır. Çelişki deneyi iki *λ* değerini 10 epoch ve 3 tohumla karşılaştırır.
- **3. bölüm.** 3a ölçeksiz yükleyicinin en büyük değerini basar. 3b ilk kaybı ln 10 ile karşılaştırır; son katmanı 0,01 ile ölçeklemenin etkisini de gösterir. 3c 32 örneği 300 adım ezberletir ve 0,01 eşiğini denetler. 3d resmî ağırlığı iki bölmede ölçer; sızıntı oranı, test satırlarının resmî eğitim satırlarında birebir bulunup bulunmadığıyla sayılır.
- **4. bölüm.** Eğitim kümesinin dörtte biri, 5 epoch, 1 tohum. `v_olcum` saniyede işlenen örnek sayısıdır; makineye bağlı olduğu için çıktıya yalnız *H* < 0,01 saat denetimi yazılır.
- **5. bölüm.** Bizim beş tohum (100-104) son epoch protokolüyle. Bölüm 8'in dört sayısı ve kaba eleme. Temel çizgi scikit-learn `LogisticRegression`'dır.
- **6. bölüm.** `tum_acc.max(axis=1)` her tohumun en iyi epoch doğruluğudur. Sonra günlük Markdown olarak basılır ve sorun taslağı günlükteki sayılarla doldurulur; sürümler çalışan ortamdan okunur.
- **Şekiller.** Sol: tek batch kaybı (log ölçek), ln 10 ve 0,01 çizgileri. Sağ: beş tohumun kaybı, 43 adımlık (bir epoch) kayan ortalamayla. İkinci PNG: her epoch'un test doğruluğu, makale bandı, son epoch ve en iyi epoch noktaları.

**Doğrulama özeti.** Başlangıç kaybı 2,4686 (ln 10 = 2,3026; son katman 0,01 ölçekte 2,3021). Tek batch kaybı 299. adımda 0,00374 < 0,01: geçti. Resmî ağırlık: yanlış bölmede fark +1,78 (kaldı), resmî bölmede +0,00 < 0,05 (geçti). Küçük deney maliyetin %0,83'ü. Hedefe uzaklık: Δ = −0,18, *ρ* = 99,82%, hata oranı oranı 1,08, kapanan aralık %81,8; |Δ| = 0,18 < 2 SE = 0,32. En iyi epoch protokolüyle 97,87 = hedef. Bütün sayılar elle örnekle aynıdır.

![Sol: tek batch ezberlemede kayıp 2,34'ten 0,004'e iner. Sağ: beş tohumun tam eğitim kaybı](gorsel/k2-sek-03.png)

*Şekil 3. Sol: tek batch kapısı. Kayıp ln 10 civarından başlar ve 118. adımda 0,01 eşiğinin altına iner. Sağ: tam eğitimde beş tohumun kaybı; eğriler birbirine yakındır. İki tohumdaki 450. adım civarındaki tümsekler, momentumlu SGD'de olağan dalgalanmalardır.*

![Beş tohumun epoch başına test doğruluğu, makale bandı, son epoch ve en iyi epoch noktaları](gorsel/k2-sek-04.png)

*Şekil 4. Hedefe uzaklık. Turuncu bant makalenin ortalama ± std aralığıdır. Mavi noktalar bizim son epoch sonuçlarımızdır (ortalama 97,69). Kırmızı üçgenler aynı koşuların en iyi epoch'larıdır (ortalama 97,87 = hedef). Fark yöntemden değil, raporlama protokolünden gelir.*

#### Hata ayıklama günlüğü şablonu (Markdown)

Kod JSONL yazar. Elle tutmak istersen aynı alanlarla bu şablonu kullan.

```
# Yeniden üretme: <makale adı> — <tablo, hedef sayı>
Ortam: Python / kütüphane sürümleri / donanım / commit

## Ayar tablosu
| alan | değer | kaynak (makale / ek / kod / varsayım) | çelişki |
|---|---|---|---|

## Kapılar
- [ ] veri yükleme (şekil, aralık, sınıf sayımı)
- [ ] başlangıç kaybı ≈ ln C
- [ ] tek batch kaybı < 0,01
- [ ] resmî ağırlıkla fark < yuvarlama payı

## Günlük
| no | tarih | belirti | hipotez | deney | sonuç | karar |
|---|---|---|---|---|---|---|

## Hedefe uzaklık
Δ = ; ρ = ; e_b/e_h = ; g = ; 2·SE = ; tohum sayısı =
```

### Sık yapılan hatalar

**Hata 1: Değerlendirme kodunu doğrulamadan eğitime başlamak.** Belirti: günlerce eğitilen modelin sayısı makaleden 1-2 puan farklı; neden bulunamaz. Neden: fark değerlendirme kodunda (bölme, metrik uygulaması), eğitimde değil. Düzeltme: önce resmî ağırlıkla makale sayısını al (4. kapı). Bu derste yanlış bölme 100,00 verdi; hata ancak bu kapıda görüldü.

**Hata 2: Makale sayısından yüksek sonuca sevinmek.** Belirti: resmî ağırlık ya da kendi modelin makaleden iyi çıkar. Neden: çoğu zaman sızıntı ya da daha kolay bir test kümesi. Bu derste farklı bölmenin test örneklerinin %75,1'i resmî eğitim kümesindeydi. Düzeltme: yüksek sonucu da belirti say; bölmeyi ve test kümesini doğrula.

**Hata 3: Bilinmeyen ayarı sessizce varsayılanla doldurmak.** Belirti: ayar dosyasında bütün alanlar dolu, ama hangisinin makaleden geldiği bilinmiyor. Neden: "makale yazmıyor, varsayılan neyse o" kararı kayda geçmedi. Düzeltme: her alanın kaynağını yaz; bilinmeyeni "varsayım" diye işaretle. Hedeften uzaklaşma çıkınca ilk şüpheliler bu satırlardır.

**Hata 4: Yalnız "hedefin yüzdesi"ni raporlamak.** Belirti: "makalenin %99,8'ini yeniden ürettik." Neden: yüksek doğrulukta *ρ* her zaman %99 civarındadır. Düzeltme: Δ, hata oranı oranı (1,08) ve kapanan aralık (%81,8) ile birlikte yaz; yanında 2 SE ve tohum sayısı.

**Hata 5: Aynı anda birden çok şeyi değiştirmek.** Belirti: üç ayarı birden düzeltince sayı tuttu; hangisinin önemli olduğu bilinmiyor. Neden: günlükte bir kayıtta birden çok hipotez. Düzeltme: bir kayıtta tek hipotez, tek değişiklik. Ders 9.2, Konu 3'teki tek değişken kuralının hata ayıklamadaki karşılığıdır.

**Hata 6: Tam deneyle başlamak.** Belirti: ilk koşu 20 GPU saati sonra bir yol hatasıyla düşer. Neden: hat uçtan uca sınanmadı. Düzeltme: *r* yüzde birkaç olan küçük deney; günlük, kontrol noktası ve değerlendirme yazılıyor mu bak; sonra tam deney.

**Hata 7: Yazara suçlayıcı ve eksik bir sorun açmak.** Belirti: "kodunuz çalışmıyor, sonuç yanlış" başlıklı, sürüm ve komut içermeyen bir sorun; yanıt gelmez. Düzeltme: ortam, adımlar, beklenen, gözlenen, tek soru; resmî ağırlık sonucunu ekle.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Pineau ve ark.'nın terimlerine göre, bir makalenin yöntemini resmî kodu kullanmadan, makaleden sıfırdan yazıp aynı veri kümesinde sınamak hangisidir?

a) Yeniden üretme (reproduction)

b) Sağlamlık (robustness)

c) Tekrarlama (replication)

d) Genellenebilirlik (generalisability)

**Soru 2.** Ek, ağırlık sönümünü 10⁻⁴ verir; makale sürümüyle etiketlenmiş resmî config 5·10⁻⁴ verir. Amaç Tablo 1'deki sayıyı yeniden üretmek. Bu dersin kuralına göre ne yapılır?

a) Ek kullanılır; hakemden geçen metin esastır

b) İki değerin ortalaması kullanılır

c) Alan "varsayım" diye işaretlenir ve kütüphanenin varsayılanı kullanılır

d) Config değeri kullanılır; iki değer de kaydedilir; etkisi kısa deneyle ölçülür

**Soru 3.** 100 sınıflı bir sınıflandırıcıda rastgele ilklendirilmiş ağın ilk kaybı 41,7 çıkıyor. Hangi kapı kaldı ve en olası neden nedir?

a) Başlangıç kaybı kapısı; logit'ler çok büyük (girdi ölçeği ya da son katman ilklendirmesi)

b) Tek batch kapısı; öğrenme oranı küçük

c) Resmî ağırlık kapısı; bölme farklı

d) Hiçbiri; 100 sınıfta beklenen kayıp budur

**Soru 4.** Hedef %99,0, bizim sonuç %98,5. Hedefin yüzdesi *ρ* ve hata oranı oranı `e_b/e_h` kaçtır?

a) *ρ* = 99,5%; `e_b/e_h = 0,5`

b) *ρ* = 0,5%; `e_b/e_h = 1,5`

c) *ρ* = 99,49%; `e_b/e_h = 1,5`

d) *ρ* = 99,49%; `e_b/e_h = 1,01`

**Soru 5.** Senin değerlendirme kodun resmî ağırlıkla makalenin verdiği 98,22 yerine 100,00 ölçüyor. Test kümesi %25'lik, resmî bölmeden bağımsız rastgele bir bölme. En olası açıklama nedir?

a) Resmî ağırlık makaledekinden iyi; makale sayısı eski

b) Test örneklerinin yaklaşık %75'i resmî eğitim kümesinde; sızıntı sayıyı şişiriyor

c) Tohum farkı; başka tohumla 98,22 çıkar

d) Kütüphane sürümü farkı; argmax farklı çalışıyor

### Kendin yap

1. **Ders 9.1, Konu 4'teki bir plan için ayar tablosu.** Ders 9.1, Konu 4'te planladığın üç makaleden birini seç (ör. ConvNeXt-T). Bölüm 2'deki zorunlu alanların hepsini makale, ek ve resmî koddan doldur. Her satıra kaynak yaz. Kaç "varsayım" ve kaç çelişki çıktı? **Cevap ipucu:** ConvNeXt için çoğu ayar makalenin ek tablosunda ve resmî deponun eğitim komutunda vardır. Tipik çelişki ve gizli ayrıntı adayları: toplam batch (GPU sayısı × GPU başına batch × gradyan biriktirme), warmup epoch sayısı, EMA kullanımı ve hangi ağırlığın raporlandığı, değerlendirmede kırpma oranı. Toplam batch'i hesapla ve tek GPU'da gradyan biriktirmeyle nasıl eşleyeceğini yaz. Tabloyu `RESMI` sözlüğü biçiminde yazıp `ayar_denetle`'ye ver; eksik ve varsayım listesi otomatik çıkar.
2. **Protokol farkının büyüklüğü.** Betikte epoch sayısını 30'dan 60'a çıkar (yalnız `RESMI["epoch"]`). En iyi epoch protokolünün iyimser payı (6. bölümdeki "+0.18 puan") nasıl değişir? Neden? **Cevap:** Beklenti: pay büyür ya da aynı kalır, küçülmez. Neden: en iyi epoch, *m* gürültülü ölçümün en büyüğüdür; *m* arttıkça en büyüğün beklenen değeri artar. Kosinüs çizelgesi sonda öğrenme oranını sıfıra indirir; son epoch'lar birbirine yakın olur, bu yüzden artış sınırlıdır. Kendi sayını günlüğe "belirti: pay X; hipotez: m arttı; deney: E=60; sonuç: …" diye yaz. Test kümesi 450 örnek olduğu için pay 0,222 puanlık adımlarla (tohum ortalamasında 0,044) değişir.
3. **Sorun taslağını gerçek biçime getir.** Betiğin bastığı sorun taslağını GitHub sorun şablonuna dönüştür: başlık, ortam, yeniden üretme adımları (tam komut), beklenen ve gözlenen davranış, ek. Taslağa günlükten en önemli iki kaydı ekle. Medium için de bir paragraf yaz: "Makalenin sayısını neden alamadım: bir değerlendirme protokolü hikâyesi." **Cevap ipucu:** Başlık soru biçiminde kalsın ve tablo numarasını içersin. Adımlarda `python 0006_yeniden_uretme_iskeleti.py` ve config dosyasının yolu olsun. Gözlenen kısımda iki sayı birlikte yer alır: son epoch 97,69 ± 0,25, en iyi epoch 97,87 ± 0,20 (n = 5). Ek olarak resmî ağırlıkla 98,22 sonucunu yaz: yazara "değerlendirme kodum doğru" mesajını verir. Günlükten 4 ve 6 numaralı kayıtlar en bilgilendirici olanlardır. Medium paragrafı tek fikir taşısın: "fark yöntemde değil, raporlamadaydı"; Şekil 4'ün sadeleştirilmiş hâli yazının ana görseli olur.

## Konu 3: Deney tasarımı ve ablation

### Önce hatırla

Önceki derslerden üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 (Aşama 3, Ders 0030): Beş tohumla doğruluk ölçtün. Hangi üç sayıyı ve hangi iki bilgiyi raporlarsın?

**Soru 2 (Ders 0005).** Araştırma sorusu hangi biçimde yazılır? Günlük girdisinde hangi alanlar vardır?

**Soru 3 (Ders 0006).** Hata ayıklama günlüğünün dört alanı nedir? Resmî ağırlıkla değerlendirme neden ayrıca yapılır?

### Neden gerekli

Bir makale "yöntemimiz %2 daha iyi" der. Bu cümlenin arkasında üç soru vardır. Kazanç hangi bileşenden geliyor? Temel çizgi aynı özenle ayarlandı mı? Fark tohum gürültüsünden büyük mü? Deney tasarımı bu üç soruyu koşudan önce cevaplanabilir hâle getirir.

Kaynaklar sorunun gerçek olduğunu sayıyla gösterir:

- **Tohum.** Henderson ve ark. aynı ayarla 10 koşu yaptı ve koşuları beşerli iki gruba böldü. İki grubun ortalama eğrileri istatistiksel olarak farklı çıktı (t = −9,09; p = 0,0016). Yöntem aynı, yalnız tohum farklıydı ("Random Seeds and Trials" bölümü, Şekil 5).
- **Ayar bütçesi.** Dodge ve ark. bir okuma-anlama modelinin makaledeki doğrulama sayısına ancak yaklaşık 18 GPU günlük ayar bütçesiyle ulaşıldığını kestirdi; bu bütçe makalede yazılmamıştı (Bölüm 4.4). Aynı çalışmada rastgele seçilen 50 EMNLP 2018 makalesinin hiçbiri önerilen kontrol listesinin bütün maddelerini raporlamamıştı (Bölüm 5).
- **Varyans kaynakları.** Bouthillier ve ark. veri bölmesinin, ilklendirmenin ve hiperparametre seçiminin sonuçları belirgin biçimde etkilediğini gösterdi; tek bir sabit test kümesindeki küçük farkların genellemediğini belirtti (Bölüm 5).

Bu derste aynı tuzakları kendi küçük deneyimizde görüyoruz. Testte tam model, aynı ızgarayla ayarlanmış sade temel çizgiyi yalnız 0,40 puan geçiyor ve bu fark gürültü içinde. Ayrı bir rastgele aramada (Dodge eğrisi, doğrulama doğruluğu) ikisine 20'şer deneme verilince beklenen en iyi değerlerin farkı +0,73 puan. Aynı aramada tam modele 20, temel çizgiye 1 deneme verilseydi beklenen fark +4,15 puan olurdu.

### Sezgi

Deneyi bir harita gibi düşün. Merkezde tam model (referans) durur. Her ablation satırı merkezden tek adım uzaklaşır: yalnız bir düğme değişir. İki düğmenin birlikte ne yaptığını görmek için kare çizilir: dört köşe, iki düğmenin dört birleşimi.

![Tek değişken düzeni ve 2x2 faktöriyel kare](gorsel/k3-sek-01.png)

*Şekil 1. Sol: tek değişken düzeni; her satır referanstan bir öğeyle ayrılır. Sağ: G ve C'nin 2×2 kare tasarımı, kodun gerçek test ortalamaları (%, 5 tohum). G'nin etkisi C'nin varlığına bağlı: iki etki toplamsal değil. (Kod yuvarlanmamış ortalamalardan −1,75 bulur.)*

İkinci sezgi: deney bir döngüdür, tek atış değil. Soru ve beklenti yazılır, matris bütçelenir, koşu yapılır, tablo okunur, günlüğe yazılır. Günlük haftada bir gözden geçirilir ve sonraki soru oradan çıkar. Döngü ne kadar kısa olursa o kadar çok soru sorarsın. Bu dersteki bütün matris bu makinede yaklaşık bir dakikada koşar.

![Deney döngüsü: soru, beklenti, bütçe, koşu, tablo, günlük, gözden geçirme](gorsel/k3-sek-02.png)

*Şekil 2. Deney döngüsü. Günlük ve düzenli gözden geçirme Schulman'ın önerisidir ("Keep a Notebook, and Review"); döngünün kısa tutulması küçük ve hızlı deneyle sağlanır.*

Üçüncü sezgi: verinin üç parçası üç ayrı işe ayrılır. Eğitim parametreyi öğrenir. Doğrulama her kararı verir: öğrenme oranı, hangi koşulun "en iyi" olduğu, bileşenin kalıp kalmayacağı. Test yalnız sonda, kararlar bittikten sonra bir kez okunur.

![Eğitim, doğrulama ve test kümelerinin görevleri](gorsel/k3-sek-03.png)

*Şekil 3. Kodun bölmesi (rakam kümesi, tohum 0 ile karıştırılmış, bütün koşullarda aynı). Ok yönü bilginin akışıdır: testten geriye bilgi akmaz.*

### Yöntem: adım adım yapı ve ölçütler

Bu ders uygulamalı bir araştırma becerisidir. İstatistik testlerinin türetmesi Ders 0008'de yapılır. Burada deney tasarımının her adımını tanımlıyor, gereken yerde cebirle türetiyoruz: 2×2 tasarımın etki formülleri, ayar bütçesinin beklenen en iyi değeri (Dodge ve ark., Denklem 1-8), test kümesinde seçim yanlılığı ve koşu bütçesi.

#### 1. Deneyi bir soruya bağla, beklentiyi önceden yaz

Her deney tek bir soruyu cevaplar. Soru Ders 0005'teki biçimdedir: "X koşulunda Y yöntemi Z metriğini ne kadar değiştirir?". Bu dersin sorusu: "8×8 rakam sınıflandırmada (X) tam modelin üç bileşeni (Y: S, G, C) test doğruluğunu (Z) ayrı ayrı ne kadar değiştirir?"

Beklenti, sonucu görmeden yazılan sayısal tahmindir. İki parçası vardır: yön ve eşik. Örnek: "G çıkarılınca test doğruluğu en az 1,0 puan düşer". Ya da: "σ = 0,05 ile fark mutlak değerce 0,5 puandan küçük kalır". Neden önceden?

- Sonucu gördükten sonra yazılan beklenti her sonuca uyar. Hiçbir şey öğrenmezsin.
- Sayısal eşik, "tuttu / tutmadı" kararını makineye bırakır. Kod bu kararı kendisi verir (kod çıktısının 6a bölümü).
- Tutmayan beklenti en değerli bilgidir: modelin hakkındaki zihinsel resmin yanlış. Bölüm 10'da raporlanır.

Beklenti YAML matrisinde koşulla aynı satırda durur: `beklenti: {yon: dusus, esik: 1.0}`. Dosya koşudan önce yazılır ve sürüm kontrolüne girer. Commit zamanı, beklentinin sonuçtan önce yazıldığının kanıtıdır.

#### 2. Tek değişken kuralı

Bir koşulu ayar vektörüyle tanımla: *θ* = (*θ*₁, …, *θ*ₘ). Bu derste *m* = 5: standardizasyon, artırma türü, σ, kopya sayısı, L2 katsayısı. Referans koşul *θ*⁽ʳ⁾, koşul *k* ise *θ*⁽ᵏ⁾ olsun. İki koşul arasındaki farkı değişen öğe sayısıyla ölç:

![Formül: d(k, r) = \bigl\lvert \{\, j : \theta^{(k)}_j \neq \theta^{(r)}_j \,\} \bigr\rvert](gorsel/k3-form-01.png)

**Kural:** çıkarma, değiştirme ve tarama satırlarında *d*(*k*, *r*) = 1. Neden? İki öğe birlikte değişirse gözlenen fark ikisinin toplam etkisidir. Hangisinin ne kadar katkı yaptığını bu tek sayıdan ayıramazsın. Bu, iki bilinmeyenli tek denklemdir.

Kuralın iki bilinçli istisnası vardır: faktöriyel hücreler (*d* = 2) ve temel çizgi (bütün bileşenler kapalı). İstisna matrisde `tur` alanıyla açıkça yazılır. Kod her satır için *d*'yi hesaplar ve kuralı bozan satırı koşudan önce reddeder (kod çıktısının 2. bölümü).

**Gizli ikinci değişken.** *d* = 1 yazılı olarak sağlansa bile başka bir şey değişebilir. Örnek: veri artırma verisini 5 katına çıkarır. Epoch sayısı sabit kalırsa gradyan adımı da 5 katına çıkar. Artık iki şey değişti: veri ve hesap. Bu yüzden bütçe ayar vektörüne değil, ayrı bir sabite bağlanır (bölüm 6).

#### 3. Kontrol koşulu ve güçlü temel çizgi

- **Kontrol koşulu**, incelenen öğenin olmadığı ama geri kalan her şeyin aynı olduğu koşuldur. Ablation'da her çıkarma satırının kontrolü referanstır; fark Δ = *x̄*⁽ᵏ⁾ − *x̄*⁽ʳ⁾ ile ölçülür.
- **Temel çizgi (baseline)**, yöntemin hiçbir yeni bileşeni olmayan, alanda kabul görmüş yoldur. **Güçlü** temel çizgi aynı ayar çabasıyla ayarlanmış olandır. Varsayılan ayarlı temel çizgi zayıf rakiptir; kazancı şişirir.

Henderson ve ark. bunu iki öneriyle söyler ("Discussion and Conclusion"): temel çizginin ayarı en az özgün makaledeki başarımı yakalayacak kadar aranmalı; karşılaştırmada kullanılan yeni temel çizgi uygulaması varsa özgün kodun sonucunu tutturmalı. Dodge ve ark. aynı noktayı ayar bütçesiyle ölçer: bir örnekte temel çizgiye ayrılan bütçenin çok küçük olduğunu gösterir (Bölüm 4.4).

#### 4. Ablation türleri

![Tablo](gorsel/k3-tab-01.png)

Değiştirmede kopya sayısı aynı tutulur (4). Böylece veri boyu ve adım bütçesi değişmez; tek fark kopyanın nasıl üretildiğidir. Çıkarma ile değiştirme farklı soru cevaplar: çıkarma "G gerekli mi?" sorusunu, değiştirme "G'nin bu biçimi gerekli mi?" sorusunu cevaplar.

#### 5. Toplamsal ve etkileşimli bileşenler: 2×2 tam faktöriyel

İki bileşen A ve B olsun. Her biri açık ya da kapalı. Dört hücre vardır: *y*₀₀, *y*₁₀, *y*₀₁, *y*₁₁. İlk indis A, ikinci indis B; 1 = açık. Kodlamayı *x* ∈ {−1, +1} seç (−1 kapalı, +1 açık). Varsayılan model:

![Formül: y(x_A, x_B) = \mu + a\,x_A + b\,x_B + c\,x_A x_B](gorsel/k3-form-02.png)

Dört bilinmeyen (*μ*, *a*, *b*, *c*), dört hücre. Her hücreyi yerine koy:

![Formül: \begin{aligned} y_{00} &= \mu - a - b + c \\ y_{10} &= \mu + a - b - c \\ y_{01} &= \mu - a + b - c \\ y_{11} &= \mu + a + b + c \end{aligned}](gorsel/k3-form-03.png)

Çözüm, denklemleri işaretlerle toplamaktır. Her katsayı için kendi işaret sütunuyla çarpıp topla; öteki katsayıların işaretleri birbirini götürür (her sütun öteki sütunlara diktir):

![Türetme kartı: 5. Toplamsal ve etkileşimli bileşenler: 2×2 tam faktöriyel](gorsel/k3-tur-01.png)

*Türetme kartı: Toplamsal ve etkileşimli bileşenler: 2×2 tam faktöriyel (adımlar numaralı).*

Şimdi ablation'ın ölçtüğü iki farkı modelle yaz:

![Formül: \underbrace{y_{11} - y_{01}}_{\text{tamdan A'yı çıkarma}} = (\mu + a + b + c) - (\mu - a + b - c) = 2a + 2c](gorsel/k3-form-04.png)

![Formül: \underbrace{y_{10} - y_{00}}_{\text{temele A'yı ekleme}} = (\mu + a - b - c) - (\mu - a - b + c) = 2a - 2c](gorsel/k3-form-05.png)

İki farkın farkı etkileşimi verir:

![Formül: D_{AB} = (y_{11} - y_{01}) - (y_{10} - y_{00}) = 4c](gorsel/k3-form-06.png)

**Tanım.** A ve B **toplamsal**tır ancak ve ancak *c* = 0, yani `D_AB = 0`. Toplamsal durumda A'nın katkısı B'nin varlığından bağımsızdır; çıkarma ve ekleme aynı sayıyı verir. *c* ≠ 0 ise bileşenler **etkileşimli**dir. `c < 0`: ikisi aynı işi kısmen görür (birbirinin yerine geçer; birlikte, ayrı ayrı toplamlarından az kazandırır). *c* > 0: biri ötekini güçlendirir.

**Tek tek çıkarmanın neden yetmediği.** İkisini birlikte çıkarma *y*₀₀ − *y*₁₁ = −2*a* − 2*b*. Tek tek çıkarmaların toplamı (*y*₀₁ − *y*₁₁) + (*y*₁₀ − *y*₁₁) = −2*a* − 2*b* − 4*c*. Fark:

![Formül: (y_{00} - y_{11}) - \bigl[(y_{01} - y_{11}) + (y_{10} - y_{11})\bigr] = 4c = D_{AB}](gorsel/k3-form-07.png)

Yani `c < 0` iken ikisini birlikte çıkarmak tek tek çıkarmaların toplamından daha büyük kayıp verir. Tablo yalnız tek tek çıkarmaları gösterirse iki bileşenin önemi küçük görünür. Bu derste tam olarak bu oluyor: G ve C'nin tek tek kaybı −2,01 ve −1,40, toplamı −3,41; ikisi birlikte −5,16.

**Kaç tohum?** Varsayım: her hücre *n* tohumun ortalaması; tohum başına varyans her hücrede *σ*²; hücreler bağımsız. Bağımsız değişkenlerde toplamın varyansı varyansların toplamıdır ve Var(*ȳ*) = *σ*²/*n*. Buradan:

![Formül: \operatorname{Var}(\bar y_{11} - \bar y_{01}) = \frac{2\sigma^2}{n}, \qquad \operatorname{Var}(\hat D_{AB}) = \operatorname{Var}(\bar y_{11} - \bar y_{01} - \bar y_{10} + \bar y_{00}) = \frac{4\sigma^2}{n}](gorsel/k3-form-08.png)

Etkileşim tahmininin varyansı tek bir çıkarma farkınınkinin iki katıdır. Aynı kesinlik için iki kat tohum gerekir. Aynı tohumlar bütün hücrelerde kullanılırsa (bu derste olduğu gibi) hücreler bağımsız değildir; kovaryans terimleri işin içine girer. Eşli analiz Ders 0008'dedir.

**Ölçek.** *m* bileşen için tek değişken düzeni *m* + 1 koşul ister (referans + her çıkarma). Tam faktöriyel 2ᵐ ister: *m* = 3 için 8, *m* = 6 için 64. Bu yüzden önce tek değişken düzeni koşulur; tam faktöriyel yalnız etkileşimden şüphelenilen çift için kurulur. Şüphe işareti: iki bileşen aynı işi görüyor gibi (ikisi de düzenlileştirme) ya da biri ötekinin yan etkisini düzeltiyor.

#### 6. Adil karşılaştırma: üç "aynı"

**(a) Aynı hesap bütçesi.** Bütçeyi gradyan adımı *T* olarak sabitle. Veri boyu *N*′, batch *B* ise bir epoch ⌈*N*′/*B*⌉ adımdır. Epoch sayısı:

![Formül: E = \left\lfloor \frac{T}{\lceil N'/B \rceil} \right\rfloor](gorsel/k3-form-09.png)

Kodda *T* = 600, *B* = 50. Artırmasız koşulda *N*′ = 100: ⌈100/50⌉ = 2 adım/epoch, *E* = 300. Dört kopyalı artırmada *N*′ = 5·100 = 500: 10 adım/epoch, *E* = 60. İki koşul da 600 adım atar. Epoch sabit tutulsaydı artırmalı koşul 3000 adım atardı. Bütçe birimi adım, FLOP ya da duvar saati olabilir; hangisini sabitlediğini yaz.

**(b) Aynı ayar çabası.** Her koşul aynı öğrenme oranı ızgarasından Λ = {0,001; 0,003; 0,01; 0,03; 0,1} seçilir; her koşula |Λ|·*n* = 25 koşu düşer. Ayar çabasının sonuca etkisini Dodge ve ark. ölçülebilir kılar. Türetme (Bölüm 3, Denklem 1-8):

![Türetme kartı: 6. Adil karşılaştırma: üç "aynı"](gorsel/k3-tur-02.png)

*Türetme kartı: Adil karşılaştırma: üç "aynı" (adımlar numaralı).*

İki özellik doğrudan çıkar (makale, Bölüm 3.1 "Discussion"): *n* = 1 iken değer gözlemlerin ortalamasıdır; her *n* için değer gözlenen en büyük değerden küçük ya da eşittir. Eğri *n* ile artar. Demek ki "A, B'den iyi" yargısı ayar bütçesine bağlıdır. A'yı 20, B'yi 1 denemeyle karşılaştırmak A'ya hediye vermektir. Dodge ve ark. bu eğrinin *n* ∈ {1, …, *N*} için rapor edilmesini önerir.

**(c) Aynı değerlendirme kodu.** Bütün koşullar tek bir değerlendirme fonksiyonundan geçer: aynı test örnekleri, aynı ön işleme, aynı metrik. Ön işleme istatistikleri (standardizasyonun ortalaması ve standart sapması) yalnız eğitim verisinden hesaplanır. Koşul başına ayrı yazılmış değerlendirme kodu, farkı yönteme değil koda bağlar.

#### 7. Doğrulamada karar, testte yalnız son ölçüm

Neden test kümesinde seçim yapılmaz? *k* aday (ör. *k* öğrenme oranı) için test doğruluklarını *X*₁, …, *X*ₖ rastgele değişkenleri olarak düşün. Her *j* için maxᵢ *X*ᵢ ≥ *X*ⱼ her zaman doğrudur. Beklenen değer sıralamayı korur (monotonluk):

![Formül: \mathbb{E}\bigl[\max_i X_i\bigr] \ge \mathbb{E}[X_j] \quad \text{her } j \text{ için} \quad \Longrightarrow \quad \mathbb{E}\bigl[\max_i X_i\bigr] \ge \max_j \mathbb{E}[X_j]](gorsel/k3-form-10.png)

Eşitlik yalnız aynı aday her zaman en büyük çıkıyorsa olur. Gürültü yüzünden farklı adaylar en büyük çıkabiliyorsa eşitsizlik kesindir: test üzerinde seçilen adayın test sayısı, o adayın gerçek başarımından yukarı yanlıdır. Bu, bölüm 6'daki Dodge eğrisinin artmasıyla aynı olgudur. Seçim doğrulamada yapılırsa test sayısı seçimden bağımsız kalır ve yansız olur.

Kod bunu yapıyla zorlar: ayar döngüsü yalnız doğrulamayı ölçer ve kaydeder. Seçimden sonra seçilen lr ile her tohum yeniden eğitilir; test fonksiyonu yalnız bu adımda çağrılır. Yeniden eğitimin aynı doğrulama sayısını verdiği de denetlenir (tohum sabitlemenin kanıtı; aksi hâlde betik durur).

Kodun σ taraması bu kuralın sınavıdır. `sigma_0.30` testte referanstan +0,24 puan iyi, ama doğrulamada 89,43 < 89,51. Karar doğrulamada verilir: referans σ = 0,15 kalır. Test sayısı tabloya olduğu gibi yazılır; geriye dönüp σ değiştirilmez.

#### 8. Ablation tablosunun düzeni

Temel biçim Aşama 3, Ders 0030'daki tablodur. Bu derste satır ve sütun kurallarını kesinleştiriyoruz:

![Türetme kartı: 8. Ablation tablosunun düzeni](gorsel/k3-tur-03.png)

*Türetme kartı: Ablation tablosunun düzeni (adımlar numaralı).*

#### 9. Hızlı deney döngüsü ve deney günlüğü (Schulman)

Schulman "An Opinionated Guide to ML Research" yazısının "Making Continual Progress" bölümünde şunu önerir: "keep a notebook, where you record your daily ideas and experiments". Önerinin yapısı:

- **Günlük girdi.** Her gün için bir girdi: ne yapıyorsun, hangi fikirler geldi, deney sonuçları (grafik ve tablo yapıştırılır).
- **Gözden geçirme.** 1-2 haftada bir bütün girdiler okunur ve özetlenir. Özetin bölümleri: deneysel bulgular, içgörüler, kod ilerlemesi, sonraki adımlar. Sonra bir önceki haftanın sonraki adımları yapıldı mı diye bakılır.
- **Neden işe yarar.** Fikri hemen yazarsın; sonuçlar tek yerde durur (hangi hiperparametre fark yarattı unutulur); zamanın nereye gittiğini görürsün; yarım bırakılmış çok sayıda projeyi fark edersin.
- **Hız.** Yazı denemesi hızlı ve getirisi büyük olan fikrin hemen denenmesini söyler ("When to Switch Problems"). Hedef sayısı bilinen yeniden üretme işinin özgün araştırmadan çok daha hızlı geri bildirim verdiğini belirtir ("Personal Development").

Bu derste "hızlı döngü"yü ölçülebilir kılıyoruz: bir matrisin uçtan uca süresi. Küçük veri ve küçük modelle matris dakikalar içinde biter; aynı gün birkaç kez döngü kurarsın. Büyük deneye yalnız küçük döngüde tutan beklentiler taşınır. Betik her koşunun sonunda günlük girdisini kendisi yazar: tarih, soru, yapılan, beklenti-sonuç tablosu, olumsuz sonuçlar, sonraki adım. Senin işin "sonraki adım"ı düzeltmek ve haftalık özeti yazmaktır.

"Hızlı deney döngüsü" deyimi yazıda başlık olarak geçmez. Yukarıdaki dört madde yazının günlük, gözden geçirme ve hızlı geri bildirim önerilerinden derlenmiştir.

#### 10. Olumsuz sonucun raporlanması

Olumsuz sonuç iki türlüdür: tutmayan beklenti ("C kaldırılınca düşüş beklemiştim, olmadı") ve işe yaramayan bileşen ("S hiçbir şey katmıyor"). İkisi de raporlanır. Kurallar:

- Beklenti ve gözlenen değer yan yana yazılır. Beklenti sonradan değiştirilmez.
- "Etkisi yok" değil "bu bütçede, bu ayarda, *n* tohumla ayırt edilemedi" yazılır; ölçümün çözünürlüğü (`s_d`) eklenir. Küçük *n* ile "fark yok" demek ile "fark ölçülemedi" demek aynı şey değildir.
- İşe yaramayan bileşen tablodan silinmez. Okur, aynı denemeyi yapmaktan bu satır sayesinde kurtulur.
- Iraksayan ya da NaN veren koşular sessizce atılmaz; sayıları raporlanır (Aşama 3, Ders 0030).

#### 11. Deney matrisinin önceden yazılıp bütçelenmesi

Matris koşudan önce YAML'da yazılır: soru, karar ölçütü, bütçe, referans ayar, koşullar ve beklentiler. Bütçe hesabı:

![Formül: R = \underbrace{K \cdot \lvert\Lambda\rvert \cdot n}_{\text{ayar koşuları}} + \underbrace{K \cdot n}_{\text{son ölçüm}} + R_{\text{ek}}, \qquad T_{\text{tahmin}} = R \cdot \bar t](gorsel/k3-form-11.png)

*K* koşul sayısı, |Λ| ızgara boyu, *n* tohum sayısı, *R*ₑₖ ek analizler (burada Dodge araması ve eşit epoch denemesi). *t̄* koşu başına süredir ve tahmin edilmez, **ölçülür**: bir pilot koşu yapılır. Pilot süresine tek seferlik maliyetler (kütüphane yükleme) katılmaz. *T*ₜₐₕₘᵢₙ sınırı aşıyorsa matris koşulmaz; küçültülür. Küçültme sırası: önce ızgara (|Λ|), sonra koşul (*K*); tohum sayısı *n* en son düşürülür, çünkü her satırın güvenilirliği ona bağlıdır.

GPU işinde birim GPU saatidir; Dodge ve ark. de bütçeyi GPU saatine ya da kiralama ücretine çevirmenin çoğu durumda doğrudan olduğunu not eder (Bölüm 3.1, dipnot 9).

### Elle örnek

Dört küçük hesap. Her biri kodun 1. bölümünde yeniden hesaplanır.

#### Örnek 1: 2×2 etkiler

Uydurma hücre değerleri (test doğruluğu, %): *y*₀₀ = 90, *y*₁₀ = 93 (yalnız A), *y*₀₁ = 91 (yalnız B), *y*₁₁ = 93,5 (tam).

![Türetme kartı: Örnek 1: 2×2 etkiler](gorsel/k3-tur-04.png)

*Türetme kartı: Örnek 1: 2×2 etkiler (adımlar numaralı).*

Ders: aynı bileşenin "katkısı" hangi koşulda ölçüldüğüne bağlıdır. Ablation tablosu tamdan çıkarmayı gösterir (2,5); temele eklemeyi (3,0) göstermez.

#### Örnek 2: Dodge Denklem 8

*N* = 4 doğrulama değeri: *v* = {0,90; 0,92; 0,92; 0,95}. Farklı değerler ve ampirik dağılım fonksiyonu:

![Tablo](gorsel/k3-tab-02.png)

![Türetme kartı: Örnek 2: Dodge Denklem 8](gorsel/k3-tur-05.png)

*Türetme kartı: Örnek 2: Dodge Denklem 8 (adımlar numaralı).*

Eğri artar (0,9225 → 0,9319 → 0,9404) ve gözlenen en büyük değeri (0,95) aşmaz. Aynı aile, yalnız daha çok deneme: daha yüksek sayı.

#### Örnek 3: eşli fark

Üç tohum. Referans: 91,2; 90,8; 91,5. Bir çıkarma satırı: 89,9; 89,6; 90,4.

![Türetme kartı: Örnek 3: eşli fark](gorsel/k3-tur-06.png)

*Türetme kartı: Örnek 3: eşli fark (adımlar numaralı).*

#### Örnek 4: matris bütçesi

![Türetme kartı: Örnek 4: matris bütçesi](gorsel/k3-tur-07.png)

*Türetme kartı: Örnek 4: matris bütçesi (adımlar numaralı).*

### Kod: YAML'dan deney matrisi ve ablation tablosu

Dosya: `asama-9/kod/0007_ablation_matrisi.py`. Çalıştırma (depo kökünden): `asama-2\.venv\Scripts\python.exe asama-9\kod\0007_ablation_matrisi.py`. Yalnız CPU; bu makinede yaklaşık bir dakika. Ortam: Python 3.12.10, NumPy 2.5.5, scikit-learn 1.9.1, PyYAML 6.0.4, Matplotlib 3.11.2. Tek dosya iki betiğin işini görür: matrisi YAML'dan üretip klasörleri açan kısım (bölüm 2-4) ve klasörlerdeki sonuçları Markdown tablosuna çeviren kısım (bölüm 5). İkinci kısım tek başına da çalışır: `--yalniz-tablo` seçeneği yalnız matris dosyasını ve klasörleri okuyup tabloyu yeniden üretir (koşu yapmaz).

**Deney.** Veri: scikit-learn rakam kümesi (1797 adet 8×8 gri görüntü, 10 sınıf). Eğitim kümesi bilerek küçük (100 örnek); düzenlileştirmenin önemli olduğu bölge budur. Model: 32 nöronlu tek gizli katmanlı MLP, Adam (scikit-learn `MLPClassifier`). Tam modelin üç bileşeni:

- **S — girdi standardizasyonu:** her piksel, eğitim verisinin ortalaması ve standart sapmasıyla ölçeklenir.
- **G — gürültü artırması:** her eğitim görüntüsüne 4 gürültülü kopya eklenir; gürültü 𝒩(0, *σ*²), *σ* = 0,15, sonuç [0, 1] aralığına kırpılır (veri artırma: Aşama 3, Ders 0022).
- **C — L2 cezası:** kayba eklenen ağırlık karesi cezası, katsayı `alpha = 0.03`. Adam ile birlikte bu, ayrık ağırlık sönümüyle aynı şey değildir; bu yüzden "ağırlık sönümü" demiyoruz (fark: Aşama 3, Ders 0012).

Kodun bölümleri ve satır satır görevleri:

![Türetme kartı: ](gorsel/k3-tur-08.png)

*Türetme kartı:  (adımlar numaralı).*

```
"""Ders 0007: deney tasarımı ve ablation.

Ne yapar:
  1. Elle örnekleri doğrular: 2x2 faktöriyel etkiler, Dodge ve ark. beklenen en iyi doğrulama
     başarımı (Denklem 8), deney matrisinin koşu sayısı.
  2. Deney matrisini YAML'dan okur; tek değişken kuralını denetler; her koşul için ayrı çalışma
     klasörü açar (config.yaml yazar).
  3. Pilot koşuyla süre tahmin eder; bütçeyi aşan matrisi çalıştırmaz.
  4. Her koşulu aynı hesap bütçesiyle (aynı gradyan adımı), aynı ayar çabasıyla (aynı öğrenme oranı
     ızgarası) ve aynı değerlendirme fonksiyonuyla koşar. Karar doğrulamada; test yalnız sonda.
  5. Klasörlerdeki sonuc.json dosyalarını okuyup Markdown ablation tablosu üretir. Bu kısım ikinci
     betik olarak tek başına da çalışır: --yalniz-tablo seçeneği yalnız klasörlerden tablo üretir.
  6. 2x2 faktöriyel etkileşimi, beklenti-sonuç karşılaştırmasını (olumsuz sonuçlar dahil) ve
     eşit olmayan ayar çabasının etkisini (Dodge eğrisi) raporlar; deney günlüğü yazar; 3 PNG çizer.

Veri: scikit-learn rakam kümesi (8x8 gri görüntü, 1797 örnek). Model: tek gizli katmanlı MLP.
Çalıştırma (depo kökünden):
  asama-2/.venv/Scripts/python.exe asama-9/kod/0007_ablation_matrisi.py
  asama-2/.venv/Scripts/python.exe asama-9/kod/0007_ablation_matrisi.py --yalniz-tablo
"""
import importlib
import json
import math
import os
import platform
import random
import sys
import time
import warnings
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sklearn
import yaml
from sklearn.datasets import load_digits
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier

sys.stdout.reconfigure(encoding="utf-8")

CIKTI = Path(__file__).resolve().parent / "cikti"
KOSU_KOK = CIKTI / "0007_kosular"                  # her koşul için bir alt klasör
MATRIS_DOSYASI = CIKTI / "0007_deney_matrisi.yaml"

# Deney matrisi koşudan ÖNCE yazılır: soru, ölçüt, bütçe, koşullar ve her koşulun beklentisi.
MATRIS_YAML = """\
soru: >-
  8x8 rakam sınıflandırmada tam modelin üç bileşeni (S: girdi standardizasyonu,
  G: gürültü artırması, C: L2 cezası) test doğruluğuna ayrı ayrı ne kadar katkı yapar?
karar_olcutu: dogrulama_dogrulugu      # öğrenme oranı seçimi doğrulamada; test yalnız sonda
butce:
  adim: 600                            # her koşulda gradyan güncellemesi (aynı hesap bütçesi)
  batch: 50
  gizli: 32
  tohumlar: [0, 1, 2, 3, 4]
  lr_izgarasi: [0.001, 0.003, 0.01, 0.03, 0.1]   # her koşul için aynı ayar çabası
  en_cok_saniye: 600
referans:                              # tam model
  standardizasyon: true
  artirma: gurultu                     # yok | gurultu | kaydirma
  sigma: 0.15
  kopya: 4
  alpha: 0.03                          # L2 cezası; 0.0 = bileşen yok
kosullar:
  - {ad: tam, tur: referans, degisiklik: {}}
  - {ad: eksi_G, tur: cikarma, degisiklik: {artirma: yok},
     beklenti: {yon: dusus, esik: 1.0}}
  - {ad: eksi_S, tur: cikarma, degisiklik: {standardizasyon: false},
     beklenti: {yon: dusus, esik: 0.5}}
  - {ad: eksi_C, tur: cikarma, degisiklik: {alpha: 0.0},
     beklenti: {yon: dusus, esik: 0.5}}
  - {ad: G_yerine_kaydirma, tur: degistirme, degisiklik: {artirma: kaydirma},
     beklenti: {yon: fark_yok, esik: 0.5}}
  - {ad: sigma_0.05, tur: tarama, degisiklik: {sigma: 0.05},
     beklenti: {yon: fark_yok, esik: 0.5}}
  - {ad: sigma_0.30, tur: tarama, degisiklik: {sigma: 0.30},
     beklenti: {yon: fark_yok, esik: 0.5}}
  - {ad: eksi_G_eksi_C, tur: faktoriyel, degisiklik: {artirma: yok, alpha: 0.0}}
  - {ad: temel, tur: temel_cizgi, degisiklik: {artirma: yok, standardizasyon: false, alpha: 0.0},
     beklenti: {yon: dusus, esik: 2.0}}
"""
TUR_SIRASI = ["referans", "cikarma", "degistirme", "tarama", "faktoriyel", "temel_cizgi"]
TEK_DEGISKEN_TURLERI = {"cikarma", "degistirme", "tarama"}


# ---------------------------------------------------------------- tohum (Aşama 3, Ders 0030)
def tohum_sabitle(tohum, deterministik=False):
    """Bütün rastgelelik kaynaklarını tek tohumdan kur. Torch varsa onu da kur."""
    os.environ["PYTHONHASHSEED"] = str(tohum)        # yalnız alt süreçlere etkir; bu süreç zaten başladı
    random.seed(tohum)                               # Python rastgele sayıları
    np.random.seed(tohum)                            # NumPy global üreteci
    try:
        torch = importlib.import_module("torch")
    except ImportError:
        return None                                  # torch yok: burada biter
    torch.manual_seed(tohum)                         # CPU ve CUDA üreteçleri
    torch.cuda.manual_seed_all(tohum)                # çok GPU için açık çağrı (zararsız)
    if deterministik:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":16:8")   # CUDA başlamadan önce kurulmalı
        torch.backends.cudnn.benchmark = False       # algoritma seçimi sabit
        torch.backends.cudnn.deterministic = True    # cuDNN evrişimleri deterministik
        torch.use_deterministic_algorithms(True, warn_only=True)   # deterministiği olmayan işlem uyarı verir
    return torch


# ---------------------------------------------------------------- 1. elle örnek yardımcıları
def faktoriyel_etkiler(y00, y10, y01, y11):
    """2x2 tasarım. İlk indis A, ikinci indis B (0 = yok, 1 = var). x = -1/+1 kodlamasıyla
    y = mu + a*xA + b*xB + c*xA*xB modelinin katsayıları ve farkların farkı."""
    mu = (y00 + y10 + y01 + y11) / 4
    a = (-y00 + y10 - y01 + y11) / 4
    b = (-y00 - y10 + y01 + y11) / 4
    c = (y00 - y10 - y01 + y11) / 4
    farklarin_farki = (y11 - y01) - (y10 - y00)
    return mu, a, b, c, farklarin_farki


def beklenen_en_iyi(degerler, n):
    """Dodge ve ark. (2019) Denklem 8: N gözlemden, n denemelik bütçede beklenen en iyi değer.
    Makalede Denklem 7'de payda n yazılı; ampirik dağılım N gözlemle kurulduğu için burada N kullanılır."""
    v = np.asarray(degerler, dtype=float)
    N = len(v)
    toplam = 0.0
    for u in np.unique(v):
        f_le = np.sum(v <= u) / N                    # P(V <= u)
        f_lt = np.sum(v < u) / N                     # P(V < u)
        toplam += u * (f_le ** n - f_lt ** n)        # u * P(V*_n = u)
    return toplam


def kosu_sayisi(K, izgara, tohum):
    """Ayar koşuları K*|izgara|*n, test için yeniden koşu K*n."""
    return K * izgara * tohum + K * tohum


# ---------------------------------------------------------------- 2. matris ve klasörler
def matris_oku(yol):
    with open(yol, encoding="utf-8") as f:
        return yaml.safe_load(f)


def kosul_ayari(matris, kosul):
    """Referans ayarın üstüne koşulun değişikliğini yazar."""
    ayar = dict(matris["referans"])
    for anahtar, deger in kosul["degisiklik"].items():
        if anahtar not in ayar:
            raise KeyError(f"{kosul['ad']}: bilinmeyen anahtar {anahtar}")
        ayar[anahtar] = deger
    return ayar


def matris_denetle(matris):
    """Tek değişken kuralı: çıkarma, değiştirme ve taramada referanstan tam bir öğe farklı olmalı."""
    adlar = [k["ad"] for k in matris["kosullar"]]
    if len(set(adlar)) != len(adlar):
        raise ValueError("koşul adları tekrar ediyor")
    if sum(k["tur"] == "referans" for k in matris["kosullar"]) != 1:
        raise ValueError("tam bir referans koşulu olmalı")
    satirlar = []
    for k in matris["kosullar"]:
        ayar = kosul_ayari(matris, k)
        fark = [a for a in ayar if ayar[a] != matris["referans"][a]]
        if k["tur"] in TEK_DEGISKEN_TURLERI and len(fark) != 1:
            raise ValueError(f"{k['ad']}: tek değişken kuralı bozuk, değişen öğeler {fark}")
        satirlar.append((k["ad"], k["tur"], fark))
    return satirlar


def klasorleri_ac(matris, kok):
    """Her koşul için kok/<ad>/config.yaml yazar. Var olan klasörün üstüne yazar (silmez)."""
    for k in matris["kosullar"]:
        klasor = kok / k["ad"]
        klasor.mkdir(parents=True, exist_ok=True)
        config = {"ad": k["ad"], "tur": k["tur"], "ayar": kosul_ayari(matris, k),
                  "butce": matris["butce"], "beklenti": k.get("beklenti")}
        with open(klasor / "config.yaml", "w", encoding="utf-8") as f:
            yaml.safe_dump(config, f, allow_unicode=True, sort_keys=False)
    return sorted(p.name for p in kok.iterdir() if p.is_dir())


# ---------------------------------------------------------------- 3-4. veri, eğitim, tek değerlendirme
def veri_yukle():
    X, y = load_digits(return_X_y=True)
    X = X / 16.0                                     # piksel 0..16 -> 0..1
    p = np.random.default_rng(0).permutation(len(y)) # bölme bütün koşullarda aynı (tohum 0)
    eg, dg, ts = p[:100], p[100:800], p[800:]
    return (X[eg], y[eg]), (X[dg], y[dg]), (X[ts], y[ts])


def artir(X, y, ayar, rng):
    """G: Gaussian gürültü kopyaları; basit karşılığı: 1 piksel dairesel kaydırma kopyaları."""
    if ayar["artirma"] == "yok":
        return X, y
    kopyalar = []
    if ayar["artirma"] == "gurultu":
        for _ in range(ayar["kopya"]):
            kopyalar.append(np.clip(X + rng.normal(0.0, ayar["sigma"], X.shape), 0.0, 1.0))
    elif ayar["artirma"] == "kaydirma":
        im = X.reshape(-1, 8, 8)
        for dy, dx in [(0, 1), (0, -1), (1, 0), (-1, 0)][:ayar["kopya"]]:
            kopyalar.append(np.roll(im, (dy, dx), axis=(1, 2)).reshape(-1, 64))
    else:
        raise ValueError(ayar["artirma"])
    return np.concatenate([X] + kopyalar), np.tile(y, 1 + len(kopyalar))


def egit(ayar, butce, lr, tohum, egitim):
    """Bir koşu. Dönüş: (model, dönüştürücü, atılan adım sayısı)."""
    tohum_sabitle(tohum)
    rng = np.random.default_rng(tohum)
    X, y = artir(*egitim, ayar, rng)
    if ayar["standardizasyon"]:
        ort, ss = X.mean(axis=0), X.std(axis=0) + 1e-8   # yalnız eğitim verisinden
        donustur = lambda Z: (Z - ort) / ss
    else:
        donustur = lambda Z: Z
    adim_epoch = math.ceil(len(X) / butce["batch"])
    epoch = butce["adim"] // adim_epoch              # aynı adım bütçesi: artırılmış veri daha az epoch
    model = MLPClassifier(hidden_layer_sizes=(butce["gizli"],), alpha=ayar["alpha"],
                          batch_size=butce["batch"], learning_rate_init=lr, max_iter=epoch,
                          tol=0.0, n_iter_no_change=epoch + 1, random_state=tohum)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(donustur(X), y)
    return model, donustur, model.n_iter_ * adim_epoch


def degerlendir(model, donustur, veri):
    """Bütün koşulların kullandığı TEK değerlendirme kodu: doğruluk (%)."""
    X, y = veri
    return 100.0 * float(np.mean(model.predict(donustur(X)) == y))


def kosulu_calistir(matris, kosul, veri):
    """Ayar: lr ızgarası x tohumlar, yalnız doğrulama. Seçim: ortalama doğrulaması en yüksek lr.
    Son ölçüm: seçilen lr ile her tohum yeniden eğitilir; test burada ve yalnız bir kez okunur."""
    egitim, dogrulama, test = veri
    butce, ayar = matris["butce"], kosul_ayari(matris, kosul)
    klasor = KOSU_KOK / kosul["ad"]
    t0 = time.perf_counter()
    kayit = []
    with open(klasor / "ayar_kayitlari.jsonl", "w", encoding="utf-8") as f:
        for lr in butce["lr_izgarasi"]:
            for s in butce["tohumlar"]:
                model, don, adim = egit(ayar, butce, lr, s, egitim)
                d = degerlendir(model, don, dogrulama)
                kayit.append((lr, s, d))
                f.write(json.dumps({"lr": lr, "tohum": s, "dogrulama": d, "adim": adim}) + "\n")
    ort = {lr: np.mean([d for l, _, d in kayit if l == lr]) for lr in butce["lr_izgarasi"]}
    lr_sec = max(butce["lr_izgarasi"], key=lambda lr: ort[lr])   # eşitlikte ızgaradaki ilk lr
    dog, tst, adimlar = [], [], []
    for s in butce["tohumlar"]:
        model, don, adim = egit(ayar, butce, lr_sec, s, egitim)
        d = degerlendir(model, don, dogrulama)
        onceki = [x for l, t, x in kayit if l == lr_sec and t == s][0]
        if d != onceki:
            raise RuntimeError(f"{kosul['ad']} tohum {s}: yeniden koşu aynı doğrulamayı vermedi")
        dog.append(d)
        tst.append(degerlendir(model, don, test))
        adimlar.append(adim)
    sonuc = {"ad": kosul["ad"], "tur": kosul["tur"], "lr": lr_sec, "tohumlar": butce["tohumlar"],
             "dogrulama": dog, "test": tst, "adim": adimlar,
             "sure_sn": round(time.perf_counter() - t0, 2)}
    with open(klasor / "sonuc.json", "w", encoding="utf-8") as f:
        json.dump(sonuc, f, indent=1)
    return sonuc


# ---------------------------------------------------------------- 5. ablation tablosu (Markdown)
def sonuclari_oku(kok):
    sonuclar = {}
    for yol in sorted(kok.glob("*/sonuc.json")):
        with open(yol, encoding="utf-8") as f:
            s = json.load(f)
        sonuclar[s["ad"]] = s
    return sonuclar


def tablo_uret(matris, sonuclar):
    """Satır sırası: referans, çıkarmalar, değiştirme, tarama, faktöriyel, temel çizgi.
    Δ: aynı tohumdaki test farklarının ortalaması (satır - tam); s_d: bu farkların standart sapması."""
    ref_ad = next(k["ad"] for k in matris["kosullar"] if k["tur"] == "referans")
    ref = np.array(sonuclar[ref_ad]["test"])
    sira = sorted(matris["kosullar"], key=lambda k: TUR_SIRASI.index(k["tur"]))
    satirlar = ["| # | Koşul | Tür | Değişiklik | lr | Doğrulama (%) | Test (%) | Δ test | s_d | n | Not |",
                "|---|---|---|---|---|---|---|---|---|---|---|"]
    for i, k in enumerate(sira, 1):
        s = sonuclar[k["ad"]]
        dg, ts = np.array(s["dogrulama"]), np.array(s["test"])
        degisiklik = ", ".join(f"{a}={v}" for a, v in k["degisiklik"].items()) or "—"
        if k["tur"] == "referans":
            delta, sd, not_ = "—", "—", "referans satırı"
        else:
            d = ts - ref                             # eşli: aynı tohum, aynı test örnekleri
            delta, sd = f"{d.mean():+.2f}", f"{d.std(ddof=1):.2f}"
            not_ = "gürültü içinde" if abs(d.mean()) < d.std(ddof=1) else ""
        satirlar.append(f"| {i} | {k['ad']} | {k['tur']} | {degisiklik} | {s['lr']:g} | "
                        f"{dg.mean():.2f} ± {dg.std(ddof=1):.2f} | {ts.mean():.2f} ± {ts.std(ddof=1):.2f} | "
                        f"{delta} | {sd} | {len(ts)} | {not_} |")
    return "\n".join(satirlar)


def beklenti_denetle(kosul, delta):
    b = kosul.get("beklenti")
    if not b:
        return "—"
    if b["yon"] == "dusus":
        return "tuttu" if delta <= -b["esik"] else "TUTMADI"
    return "tuttu" if abs(delta) < b["esik"] else "TUTMADI"


# ---------------------------------------------------------------- 6. Dodge: ayar çabası
def rastgele_arama(matris, kosul_ad, N, veri):
    """lr log-düzgün [1e-4, 1e-1] aralığından N deneme (ızgarayı kapsar); deneme i tohum i ile.
    Yalnız doğrulama."""
    kosul = next(k for k in matris["kosullar"] if k["ad"] == kosul_ad)
    ayar = kosul_ayari(matris, kosul)
    lrler = 10 ** np.random.default_rng(100).uniform(-4, -1, N)   # iki ailede aynı lr listesi
    sonuc = []
    for i, lr in enumerate(lrler):
        model, don, _ = egit(ayar, matris["butce"], float(lr), i, veri[0])
        sonuc.append(degerlendir(model, don, veri[1]))
    return sonuc


def yalniz_tablo():
    """İkinci betik: yalnız matris dosyasını ve klasörlerdeki sonuc.json dosyalarını okur."""
    matris = matris_oku(MATRIS_DOSYASI)
    tablo = tablo_uret(matris, sonuclari_oku(KOSU_KOK))
    (CIKTI / "0007_ablation.md").write_text("# Ablation tablosu\n\n" + tablo + "\n", encoding="utf-8")
    print(tablo)


def main():
    CIKTI.mkdir(exist_ok=True)
    print("Ortam: Python", platform.python_version(), "| NumPy", np.__version__,
          "| scikit-learn", sklearn.__version__, "| PyYAML", yaml.__version__)

    print("\n=== 1. Elle örnekler ===")
    mu, a, b, c, ff = faktoriyel_etkiler(90.0, 93.0, 91.0, 93.5)
    print(f"2x2: mu={mu:.3f} a(A)={a:.3f} b(B)={b:.3f} c(AxB)={c:.3f} farkların farkı={ff:.2f}")
    print(f"     tamdan A çıkarma farkı y11-y01={93.5 - 91.0:.2f} = 2a+2c={2 * a + 2 * c:.2f};"
          f" temele A ekleme farkı y10-y00={93.0 - 90.0:.2f} = 2a-2c={2 * a - 2 * c:.2f}")
    v = [0.90, 0.92, 0.92, 0.95]
    print("Dodge Denk. 8, v =", v)
    for n in (1, 2, 4):
        print(f"  n={n}: E[V*_n] = {beklenen_en_iyi(v, n):.6f}")
    print(f"  n=1 ortalamaya eşit mi: {abs(beklenen_en_iyi(v, 1) - np.mean(v)) < 1e-12}")
    tam_e, eksi_e = np.array([91.2, 90.8, 91.5]), np.array([89.9, 89.6, 90.4])
    d = eksi_e - tam_e                               # aynı tohumdaki fark (eşli)
    print(f"Eşli fark: d={np.round(d, 2)} Δ={d.mean():+.2f} s_d={d.std(ddof=1):.2f}")
    print("Koşu sayısı K=9, |lr|=5, n=5:", kosu_sayisi(9, 5, 5), "+ Dodge 2x20 =", kosu_sayisi(9, 5, 5) + 40,
          "+ eşit epoch denemesi 5 =", kosu_sayisi(9, 5, 5) + 45)

    print("\n=== 2. Matris: YAML -> denetim -> klasörler ===")
    MATRIS_DOSYASI.write_text(MATRIS_YAML, encoding="utf-8")
    matris = matris_oku(MATRIS_DOSYASI)
    print("Soru:", matris["soru"])
    for ad, tur, fark in matris_denetle(matris):
        print(f"  {ad:18s} {tur:12s} değişen öğe sayısı={len(fark)} {fark}")
    bozuk = {"referans": matris["referans"],
             "kosullar": [{"ad": "tam", "tur": "referans", "degisiklik": {}},
                          {"ad": "kotu", "tur": "cikarma", "degisiklik": {"alpha": 0.0, "sigma": 0.3}}]}
    try:
        matris_denetle(bozuk)
    except ValueError as e:
        print("  Bozuk matris yakalandı:", e)
    klasorler = klasorleri_ac(matris, KOSU_KOK)
    print(f"  {len(klasorler)} klasör:", ", ".join(klasorler))

    print("\n=== 3. Bütçe: pilot koşu ile süre tahmini ===")
    veri = veri_yukle()
    print("Bölme (eğitim/doğrulama/test):", len(veri[0][1]), len(veri[1][1]), len(veri[2][1]))
    b = matris["butce"]
    K = len(matris["kosullar"])
    R = kosu_sayisi(K, len(b["lr_izgarasi"]), len(b["tohumlar"])) + 2 * 20 + len(b["tohumlar"])
    tohum_sabitle(0)                                 # ilk çağrı torch'u yükler; pilot süresine katma
    t0 = time.perf_counter()
    for kosul_ad in ("tam", "temel"):
        k = next(k for k in matris["kosullar"] if k["ad"] == kosul_ad)
        egit(kosul_ayari(matris, k), b, 0.001, 99, veri[0])
    t_pilot = (time.perf_counter() - t0) / 2
    tahmin = R * t_pilot
    print(f"Toplam koşu R={R}, pilot ortalama {t_pilot:.2f} sn/koşu, tahmin {tahmin:.0f} sn,"
          f" sınır {b['en_cok_saniye']} sn -> {'BAŞLA' if tahmin <= b['en_cok_saniye'] else 'DUR'}")
    if tahmin > b["en_cok_saniye"]:
        sys.exit("Bütçe aşılıyor: matrisi küçült.")

    print("\n=== 4. Koşular (ayar doğrulamada, test yalnız sonda) ===")
    t_bas = time.perf_counter()
    for k in matris["kosullar"]:
        s = kosulu_calistir(matris, k, veri)
        print(f"  {k['ad']:18s} lr={s['lr']:<7g} adım={s['adim'][0]} doğrulama={np.mean(s['dogrulama']):.2f}"
              f" test={np.mean(s['test']):.2f} ({s['sure_sn']:.1f} sn)")
        if s["lr"] in (b["lr_izgarasi"][0], b["lr_izgarasi"][-1]):
            print("    UYARI: seçilen lr ızgaranın kenarında; ızgarayı o yönde genişlet")

    print("\n=== 5. Ablation tablosu (klasörlerden okunarak) ===")
    sonuclar = sonuclari_oku(KOSU_KOK)
    tablo = tablo_uret(matris, sonuclar)
    (CIKTI / "0007_ablation.md").write_text("# Ablation tablosu\n\n" + tablo + "\n", encoding="utf-8")
    print(tablo)

    print("\n=== 6a. Beklenti ve sonuç (olumsuz sonuçlar dahil) ===")
    ref = np.array(sonuclar["tam"]["test"])
    beklenti_satirlari = []
    for k in matris["kosullar"]:
        if k["tur"] == "referans":
            continue
        delta = float(np.mean(np.array(sonuclar[k["ad"]]["test"]) - ref))
        durum = beklenti_denetle(k, delta)
        b_ = k.get("beklenti")
        metin = "—" if not b_ else (f"en az {b_['esik']} puan düşüş" if b_["yon"] == "dusus"
                                    else f"mutlak Δ < {b_['esik']}")
        beklenti_satirlari.append((k["ad"], metin, delta, durum))
        print(f"  {k['ad']:18s} beklenti: {metin:22s} Δ={delta:+.2f} -> {durum}")

    print("\n=== 6b. 2x2 faktöriyel (G x C, S açık), test ===")
    hucre = {(0, 0): "eksi_G_eksi_C", (1, 0): "eksi_C", (0, 1): "eksi_G", (1, 1): "tam"}
    y = {g: np.array(sonuclar[ad]["test"]) for g, ad in hucre.items()}
    mu, a, b2, c, ff = faktoriyel_etkiler(*(y[g].mean() for g in [(0, 0), (1, 0), (0, 1), (1, 1)]))
    ff_tohum = (y[(1, 1)] - y[(0, 1)]) - (y[(1, 0)] - y[(0, 0)])
    for g, ad in hucre.items():
        print(f"  G={g[0]} C={g[1]} ({ad:14s}): {y[g].mean():.2f}")
    print(f"  mu={mu:.3f} a(G)={a:.3f} b(C)={b2:.3f} c(GxC)={c:.3f}")
    print(f"  G'nin etkisi C yokken {y[(1, 0)].mean() - y[(0, 0)].mean():+.2f}, C varken"
          f" {y[(1, 1)].mean() - y[(0, 1)].mean():+.2f}; farkların farkı={ff:+.2f}")
    tek_toplam = (y[(0, 1)].mean() - y[(1, 1)].mean()) + (y[(1, 0)].mean() - y[(1, 1)].mean())
    print(f"  Tek tek çıkarma farklarının toplamı {tek_toplam:+.2f}; ikisini birlikte çıkarma"
          f" {y[(0, 0)].mean() - y[(1, 1)].mean():+.2f}")
    print("  tohum başına farkların farkı:", np.round(ff_tohum, 2), f"s={ff_tohum.std(ddof=1):.2f}")

    print("\n=== 6c. Ayar çabası: Dodge beklenen en iyi doğrulama (N=20 rastgele lr) ===")
    arama = {ad: rastgele_arama(matris, ad, 20, veri) for ad in ("temel", "tam")}
    egriler = {ad: [beklenen_en_iyi(v, n) for n in range(1, 21)] for ad, v in arama.items()}
    for ad in arama:
        e = egriler[ad]
        print(f"  {ad:6s} E[V*_1]={e[0]:.2f} E[V*_5]={e[4]:.2f} E[V*_20]={e[19]:.2f} gözlenen en iyi={max(arama[ad]):.2f}")
    print(f"  Adil fark (ikisi de n=20): {egriler['tam'][19] - egriler['temel'][19]:+.2f}")
    print(f"  Adil olmayan fark (tam n=20, temel n=1): {egriler['tam'][19] - egriler['temel'][0]:+.2f}")
    print("\n=== 6d. Hesap bütçesi: eşit epoch (G'li model 5 kat adım) ve eşit adım ===")
    k_tam = next(k for k in matris["kosullar"] if k["ad"] == "tam")
    b_epoch = dict(b, adim=5 * b["adim"])           # artırılmış veri 5 kat: eşit epoch = 5 kat adım
    tam_uzun = []
    for s_ in b["tohumlar"]:
        model, don, adim = egit(kosul_ayari(matris, k_tam), b_epoch, sonuclar["tam"]["lr"], s_, veri[0])
        tam_uzun.append(degerlendir(model, don, veri[2]))
    eksi_g = np.array(sonuclar["eksi_G"]["test"])
    print(f"  tam {adim} adım: test {np.mean(tam_uzun):.2f}; eksi_G {b['adim']} adım: test {eksi_g.mean():.2f}")
    print(f"  G'nin katkısı eşit epoch ile {np.mean(tam_uzun) - eksi_g.mean():+.2f},"
          f" eşit adım ile {ref.mean() - eksi_g.mean():+.2f}")
    toplam_sure = time.perf_counter() - t_bas
    print(f"\nGerçek süre (koşular + arama): {toplam_sure:.0f} sn; tahmin {tahmin:.0f} sn")

    # deney günlüğü (Schulman'ın günlük girdisi biçiminde: ne yapıldı, sonuç, sonraki adım)
    gunluk = [f"# Deney günlüğü — {date.today().isoformat()}", "", "## Soru", matris["soru"], "",
              "## Yapılan", f"{K} koşul x {len(b['lr_izgarasi'])} lr x {len(b['tohumlar'])} tohum;"
              f" her koşul {b['adim']} adım. Süre {toplam_sure:.0f} sn.", "", "## Beklenti ve sonuç",
              "| Koşul | Beklenti | Δ test | Durum |", "|---|---|---|---|"]
    gunluk += [f"| {ad} | {m} | {d:+.2f} | {du} |" for ad, m, d, du in beklenti_satirlari]
    gunluk += ["", "## Olumsuz sonuçlar (tutmayan beklentiler)"]
    gunluk += [f"- {ad}: beklenti {m}, gözlenen Δ {d:+.2f}" for ad, m, d, du in beklenti_satirlari
               if du == "TUTMADI"] or ["- yok"]
    gunluk += ["", "## Sonraki adım",
               f"- G x C farkların farkı {ff:+.2f} puan: G ve C toplamsal değil; tek satırlık çıkarma yetmez.",
               "- Test kümesi bu soru için kullanıldı; yeni soru yeni doğrulama ölçümüyle başlar."]
    (CIKTI / "0007_deney_gunlugu.md").write_text("\n".join(gunluk) + "\n", encoding="utf-8")

    # şekil 1: ablation farkları
    sira = [k for k in sorted(matris["kosullar"], key=lambda k: TUR_SIRASI.index(k["tur"]))
            if k["tur"] != "referans"]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for i, k in enumerate(sira):
        d = np.array(sonuclar[k["ad"]]["test"]) - ref
        ax.barh(i, d.mean(), color="#1f5fbf" if d.mean() >= 0 else "#c2571a", alpha=0.6)
        ax.plot(d, np.full(len(d), i), "k.", ms=5)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(range(len(sira)), [k["ad"] for k in sira])
    ax.invert_yaxis()
    ax.set_xlabel("Δ test doğruluğu (puan), tam modele göre; nokta = bir tohum")
    ax.set_title("Ablation: her satır tam modelden ne kadar farklı")
    fig.tight_layout()
    fig.savefig(CIKTI / "0007_ablation.png", dpi=130)
    plt.close(fig)

    # şekil 2: etkileşim grafiği
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for s_, renk in ((0, "#c2571a"), (1, "#1f5fbf")):
        ax.plot([0, 1], [y[(0, s_)].mean(), y[(1, s_)].mean()], "o-", color=renk,
                label=f"C {'var' if s_ else 'yok'}")
    ax.set_xticks([0, 1], ["G yok", "G var"])
    ax.set_ylabel("test doğruluğu (%), 5 tohum ortalaması")
    ax.set_title("2x2 faktöriyel: paralel değilse etkileşim var")
    ax.legend()
    fig.tight_layout()
    fig.savefig(CIKTI / "0007_etkilesim.png", dpi=130)
    plt.close(fig)

    # şekil 3: Dodge eğrileri
    fig, ax = plt.subplots(figsize=(6, 4))
    n = np.arange(1, 21)
    for ad, renk in (("temel", "#c2571a"), ("tam", "#1f5fbf")):
        ax.plot(n, egriler[ad], "-", color=renk, label=f"{ad}: E[V*_n]")
        ax.axhline(max(arama[ad]), color=renk, ls=":", lw=1)
    ax.set_xlabel("n (ayar denemesi sayısı)")
    ax.set_ylabel("beklenen en iyi doğrulama doğruluğu (%)")
    ax.set_title("Dodge ve ark. Denk. 8: sonuç ayar bütçesine bağlı")
    ax.legend()
    fig.tight_layout()
    fig.savefig(CIKTI / "0007_beklenen_en_iyi.png", dpi=130)
    plt.close(fig)
    print("Yazıldı: 0007_deney_matrisi.yaml, 0007_kosular/, 0007_ablation.md, 0007_deney_gunlugu.md,"
          " 0007_ablation.png, 0007_etkilesim.png, 0007_beklenen_en_iyi.png")


if __name__ == "__main__":
    yalniz_tablo() if "--yalniz-tablo" in sys.argv else main()
```

Çıktı (bu makinede, olduğu gibi):

```
Ortam: Python 3.12.10 | NumPy 2.5.5 | scikit-learn 1.9.1 | PyYAML 6.0.4

=== 1. Elle örnekler ===
2x2: mu=91.875 a(A)=1.375 b(B)=0.375 c(AxB)=-0.125 farkların farkı=-0.50
     tamdan A çıkarma farkı y11-y01=2.50 = 2a+2c=2.50; temele A ekleme farkı y10-y00=3.00 = 2a-2c=3.00
Dodge Denk. 8, v = [0.9, 0.92, 0.92, 0.95]
  n=1: E[V*_n] = 0.922500
  n=2: E[V*_n] = 0.931875
  n=4: E[V*_n] = 0.940430
  n=1 ortalamaya eşit mi: True
Eşli fark: d=[-1.3 -1.2 -1.1] Δ=-1.20 s_d=0.10
Koşu sayısı K=9, |lr|=5, n=5: 270 + Dodge 2x20 = 310 + eşit epoch denemesi 5 = 315

=== 2. Matris: YAML -> denetim -> klasörler ===
Soru: 8x8 rakam sınıflandırmada tam modelin üç bileşeni (S: girdi standardizasyonu, G: gürültü artırması, C: L2 cezası) test doğruluğuna ayrı ayrı ne kadar katkı yapar?
  tam                referans     değişen öğe sayısı=0 []
  eksi_G             cikarma      değişen öğe sayısı=1 ['artirma']
  eksi_S             cikarma      değişen öğe sayısı=1 ['standardizasyon']
  eksi_C             cikarma      değişen öğe sayısı=1 ['alpha']
  G_yerine_kaydirma  degistirme   değişen öğe sayısı=1 ['artirma']
  sigma_0.05         tarama       değişen öğe sayısı=1 ['sigma']
  sigma_0.30         tarama       değişen öğe sayısı=1 ['sigma']
  eksi_G_eksi_C      faktoriyel   değişen öğe sayısı=2 ['artirma', 'alpha']
  temel              temel_cizgi  değişen öğe sayısı=3 ['standardizasyon', 'artirma', 'alpha']
  Bozuk matris yakalandı: kotu: tek değişken kuralı bozuk, değişen öğeler ['sigma', 'alpha']
  9 klasör: G_yerine_kaydirma, eksi_C, eksi_G, eksi_G_eksi_C, eksi_S, sigma_0.05, sigma_0.30, tam, temel

=== 3. Bütçe: pilot koşu ile süre tahmini ===
Bölme (eğitim/doğrulama/test): 100 700 997
Toplam koşu R=315, pilot ortalama 0.14 sn/koşu, tahmin 45 sn, sınır 600 sn -> BAŞLA

=== 4. Koşular (ayar doğrulamada, test yalnız sonda) ===
  tam                lr=0.03    adım=600 doğrulama=89.51 test=91.15 (3.5 sn)
  eksi_G             lr=0.03    adım=600 doğrulama=88.69 test=89.15 (3.9 sn)
  eksi_S             lr=0.01    adım=600 doğrulama=89.34 test=90.99 (3.5 sn)
  eksi_C             lr=0.01    adım=600 doğrulama=88.20 test=89.75 (3.9 sn)
  G_yerine_kaydirma  lr=0.01    adım=600 doğrulama=88.60 test=90.11 (3.7 sn)
  sigma_0.05         lr=0.03    adım=600 doğrulama=88.91 test=89.79 (3.7 sn)
  sigma_0.30         lr=0.03    adım=600 doğrulama=89.43 test=91.39 (3.6 sn)
  eksi_G_eksi_C      lr=0.01    adım=600 doğrulama=84.80 test=86.00 (4.0 sn)
  temel              lr=0.003   adım=600 doğrulama=88.86 test=90.75 (3.9 sn)

=== 5. Ablation tablosu (klasörlerden okunarak) ===
| # | Koşul | Tür | Değişiklik | lr | Doğrulama (%) | Test (%) | Δ test | s_d | n | Not |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | tam | referans | — | 0.03 | 89.51 ± 0.85 | 91.15 ± 0.24 | — | — | 5 | referans satırı |
| 2 | eksi_G | cikarma | artirma=yok | 0.03 | 88.69 ± 0.27 | 89.15 ± 0.19 | -2.01 | 0.33 | 5 |  |
| 3 | eksi_S | cikarma | standardizasyon=False | 0.01 | 89.34 ± 0.59 | 90.99 ± 0.63 | -0.16 | 0.69 | 5 | gürültü içinde |
| 4 | eksi_C | cikarma | alpha=0.0 | 0.01 | 88.20 ± 0.85 | 89.75 ± 0.82 | -1.40 | 0.65 | 5 |  |
| 5 | G_yerine_kaydirma | degistirme | artirma=kaydirma | 0.01 | 88.60 ± 0.67 | 90.11 ± 0.67 | -1.04 | 0.88 | 5 |  |
| 6 | sigma_0.05 | tarama | sigma=0.05 | 0.03 | 88.91 ± 0.41 | 89.79 ± 0.37 | -1.36 | 0.46 | 5 |  |
| 7 | sigma_0.30 | tarama | sigma=0.3 | 0.03 | 89.43 ± 1.51 | 91.39 ± 0.47 | +0.24 | 0.26 | 5 | gürültü içinde |
| 8 | eksi_G_eksi_C | faktoriyel | artirma=yok, alpha=0.0 | 0.01 | 84.80 ± 0.64 | 86.00 ± 1.13 | -5.16 | 1.23 | 5 |  |
| 9 | temel | temel_cizgi | artirma=yok, standardizasyon=False, alpha=0.0 | 0.003 | 88.86 ± 0.86 | 90.75 ± 0.66 | -0.40 | 0.65 | 5 | gürültü içinde |

=== 6a. Beklenti ve sonuç (olumsuz sonuçlar dahil) ===
  eksi_G             beklenti: en az 1.0 puan düşüş   Δ=-2.01 -> tuttu
  eksi_S             beklenti: en az 0.5 puan düşüş   Δ=-0.16 -> TUTMADI
  eksi_C             beklenti: en az 0.5 puan düşüş   Δ=-1.40 -> tuttu
  G_yerine_kaydirma  beklenti: mutlak Δ < 0.5         Δ=-1.04 -> TUTMADI
  sigma_0.05         beklenti: mutlak Δ < 0.5         Δ=-1.36 -> TUTMADI
  sigma_0.30         beklenti: mutlak Δ < 0.5         Δ=+0.24 -> tuttu
  eksi_G_eksi_C      beklenti: —                      Δ=-5.16 -> —
  temel              beklenti: en az 2.0 puan düşüş   Δ=-0.40 -> TUTMADI

=== 6b. 2x2 faktöriyel (G x C, S açık), test ===
  G=0 C=0 (eksi_G_eksi_C ): 86.00
  G=1 C=0 (eksi_C        ): 89.75
  G=0 C=1 (eksi_G        ): 89.15
  G=1 C=1 (tam           ): 91.15
  mu=89.012 a(G)=1.439 b(C)=1.138 c(GxC)=-0.436
  G'nin etkisi C yokken +3.75, C varken +2.01; farkların farkı=-1.75
  Tek tek çıkarma farklarının toplamı -3.41; ikisini birlikte çıkarma -5.16
  tohum başına farkların farkı: [-1.4  -3.41  0.2  -3.01 -1.1 ] s=1.47

=== 6c. Ayar çabası: Dodge beklenen en iyi doğrulama (N=20 rastgele lr) ===
  temel  E[V*_1]=86.39 E[V*_5]=89.25 E[V*_20]=89.82 gözlenen en iyi=90.00
  tam    E[V*_1]=86.74 E[V*_5]=89.88 E[V*_20]=90.54 gözlenen en iyi=90.86
  Adil fark (ikisi de n=20): +0.73
  Adil olmayan fark (tam n=20, temel n=1): +4.15

=== 6d. Hesap bütçesi: eşit epoch (G'li model 5 kat adım) ve eşit adım ===
  tam 3000 adım: test 91.35; eksi_G 600 adım: test 89.15
  G'nin katkısı eşit epoch ile +2.21, eşit adım ile +2.01

Gerçek süre (koşular + arama): 42 sn; tahmin 45 sn
Yazıldı: 0007_deney_matrisi.yaml, 0007_kosular/, 0007_ablation.md, 0007_deney_gunlugu.md, 0007_ablation.png, 0007_etkilesim.png, 0007_beklenen_en_iyi.png
```

Bir koşul klasörünün içeriği (`cikti/0007_kosular/eksi_C/`): `config.yaml`, `ayar_kayitlari.jsonl` (25 satır: 5 lr × 5 tohum), `sonuc.json`. Betik ayrıca `0007_ablation.md` (yukarıdaki tablo) ve `0007_deney_gunlugu.md` yazar. Aynı betik iki kez çalıştırıldı; ablation tablosu bit bit aynı çıktı (yalnız süre satırları değişir). `--yalniz-tablo` ile klasörlerden yeniden üretilen tablo da bit bit aynı.

#### Çıktıyı okumak

- **Tek değişken denetimi.** Referansta *d* = 0, altı satırda *d* = 1, faktöriyel satırda 2, temel çizgide 3. Bozuk matris (`alpha` ve `sigma` birlikte) koşudan önce reddedildi.
- **Bütçe.** Her satırda adım = 600: artırmalı ve artırmasız koşullar aynı hesabı harcadı. Hiçbir seçilen lr ızgaranın kenarında değil; uyarı çıkmadı. (Bu ızgara ilk denemede {0,0003; 0,001; 0,003} idi; o denemede bütün koşullar 0,003'ü, yani kenarı seçti ve ızgara genişletildi. Bu ön deneme ayrı bir eğitim kümesi boyuyla yapıldı; tablodaki sayılar yalnız son matristen gelir.)
- **Çıkarmalar.** G'yi çıkarmak −2,01 (`s_d` 0,33), C'yi çıkarmak −1,40 (`s_d` 0,65). S'yi çıkarmak −0,16; gürültü içinde.
- **Değiştirme.** Gürültü yerine aynı sayıda kaydırma kopyası −1,04. Kazanç "kopya sayısından" değil, kopyanın türünden geliyor. Rakamlar kümede ortalanmış durur; kaydırma test dağılımında olmayan görüntüler üretir (bu bir açıklama önerisidir, ayrıca test edilmedi).
- **Tarama.** σ = 0,05 −1,36: gürültü çok küçükse G'nin işi azalır. σ = 0,30 testte +0,24 ama doğrulamada daha düşük; karar referansta kalır (bölüm 7).
- **Etkileşim.** G'nin etkisi C yokken +3,75, C varken +2,01; *D* = −1,75, *c* = −0,436. Tek tek kayıpların toplamı −3,41; birlikte −5,16. Fark −5,16 − (−3,41) = −1,75 = *D*: bölüm 5'teki özdeşlik gerçek veride sağlandı. Tohum başına *D* değerlerinin beşte dördü negatif, ama yayılımları büyük (*s* = 1,47): tek değişken satırlarından daha gürültülü, bölüm 5'teki varyans hesabının söylediği gibi.
- **Temel çizgi.** Hiçbir bileşen olmadan 90,75; tam model 91,15. Fark −0,40, gürültü içinde. Tablodan bir hipotez daha çıkar: 8. ve 9. satırlar yalnız S'de ayrılır (*d* = 1 çifti). G ve C yokken S açık 86,00, S kapalı 90,75. Yani S tek başına zarar veriyor; G ve C büyük ölçüde S'nin zararını onarıyor olabilir. Bu bir hipotezdir; sonraki matrisin sorusudur (alıştırma 1).
- **Ayar çabası.** Dodge eğrisinde, doğrulamada, tam model her *n*'de temel çizginin üstünde: *n* = 20 için 90,54'e 89,82. Aynı çabayla fark +0,73; ızgaradaki ortalama doğrulama farkıyla (89,51 − 88,86 = 0,65) aynı yönde. Tam modele 20, temel çizgiye 1 deneme verilseydi fark +4,15 görünürdü. Arama aralığı [10⁻⁴, 10⁻¹] ızgaranın bütün değerlerini kapsar. Bu dersin ilk sürümünde aralık [10⁻⁴, 10⁻²] idi: tam modelin ızgarada seçtiği 0,03 aralığın dışında kaldı, temel çizginin 0,003'ü içinde kaldı ve "adil" fark −0,42 çıktı. Aralığın kenarı da ızgaranın kenarı gibi sonucu çevirir (Hata 5).
- **Hesap bütçesi.** Eşit epoch (3000 adım) ile G'nin katkısı +2,21, eşit adım ile +2,01. Bu küçük problemde fark yalnız 0,2 puan; artırmasız model 600 adımda zaten doymuş. Büyük modelde bu fark büyüyebilir; ölçmeden bilinemez. Bu yüzden bütçe hep sabitlenir.

![Her ablation satırının tam modele göre test farkı; çubuk ortalama, noktalar tohumlar](gorsel/k3-sek-04.png)

*Şekil 4. Ablation farkları. Çubuk eşli farkın ortalaması, nokta tek tohum. `eksi_S`, `sigma_0.30` ve `temel` satırlarında noktalar sıfırın iki yanına dağılıyor: fark gürültü içinde.*

![G ve C için 2x2 etkileşim grafiği](gorsel/k3-sek-05.png)

*Şekil 5. Etkileşim grafiği. Çizgiler paralel olsaydı G ve C toplamsal olurdu. C yokken G'nin eğimi daha dik: iki bileşen kısmen aynı işi görüyor.*

![Temel çizgi ve tam model için beklenen en iyi doğrulama doğruluğu, deneme sayısına göre](gorsel/k3-sek-06.png)

*Şekil 6. Dodge ve ark. Denklem 8 ile beklenen en iyi doğrulama doğruluğu. Noktalı çizgiler gözlenen en büyük değer. Eğriler bu üst sınırın altında kalır ve *n* ile artar.*

### Sık yapılan hatalar

**Hata 1: Bir satırda iki şeyi birden değiştirmek.** Belirti: "artırmayı kaldırınca ve L2'yi sıfırlayınca 5 puan düştü; artırma çok önemli" diye yazarsın. Neden: satırda *d* = 2; düşüş iki bileşenin ve etkileşimlerinin toplamıdır. Bu derste o satır −5,16, G'nin tek başına payı −2,01. Düzeltme: matrisi koşmadan önce *d*(*k*, *r*)'yi hesaplayan bir denetim koy; iki öğeli satırı yalnız faktöriyel tasarımın hücresi olarak, adıyla yaz.

**Hata 2: Artırmalı koşula fazladan hesap vermek.** Belirti: artırmanın katkısı büyük çıkar; aynı adım sayısında küçülür. Neden: epoch sabit tutuldu; veri 5 katına çıkınca adım da 5 katına çıktı. Düzeltme: bütçeyi adım (ya da FLOP, GPU saati) olarak sabitle; atılan adımı her koşunun sonucuna yaz ve tabloda denetle.

**Hata 3: Temel çizgiyi zayıf bırakmak.** Belirti: yöntemin kazancı başkasının yeniden üretiminde kaybolur. Neden: yöntem 20 denemeyle, temel çizgi varsayılan ayarla koşuldu. Bu derste bu düzen doğrulamada +4,15 puan fark gösterdi; aynı çabayla fark +0,73. Kazancın yaklaşık 3,4 puanı ayar çabası farkından geliyor. Düzeltme: aynı ızgara ya da aynı sayıda rastgele deneme; arama aralığı her adayın en iyi ayarını kapsamalı; deneme sayısını ve arama aralığını raporla (Dodge ve ark., Text Box 1).

**Hata 4: Testte seçmek ya da testi tekrar tekrar okumak.** Belirti: raporlanan sayı yeni veride tutmaz. Neden: 𝔼[maxᵢ *X*ᵢ] ≥ maxⱼ 𝔼[*X*ⱼ]; test üzerinde seçilen aday yukarı yanlıdır. Düzeltme: ayar döngüsünde test fonksiyonunu hiç çağırma; seçimi doğrulamada yap; testi seçimden sonra tek bir yerde oku. Test bir soru için kullanıldıysa yeni soru yeni bir doğrulama ölçümüyle başlar.

**Hata 5: Izgaranın kenarındaki değeri "en iyi" saymak.** Belirti: bütün koşullar ızgaranın en büyük lr'sini seçer. Neden: gerçek en iyi ızgaranın dışında; koşullar ayarı eksik karşılaştırılıyor ve bileşenlerin etkisi ayar eksikliğiyle karışıyor. Düzeltme: seçilen değer kenardaysa ızgarayı o yönde genişlet; kod bunun için uyarı basar.

**Hata 6: Etkisiz bileşeni ya da tutmayan beklentiyi tablodan silmek.** Belirti: tablo yalnız işe yarayan satırları gösterir; okur S'yi kendi deneyinde yeniden dener. Neden: olumsuz sonuç "başarısızlık" sayıldı. Düzeltme: satırı tut; "bu bütçede ve *n* = 5 ile ayırt edilemedi, `s_d = 0,69`" yaz; beklenti-sonuç tablosunu günlüğe koy.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Referans: standardizasyon açık, artırma gürültü, σ = 0,15, alpha = 0,03. Hangi satır tek değişken kuralını bozar?

a) Artırma = kaydırma (öteki her şey aynı)

b) σ = 0,30 ve alpha = 0 (öteki her şey aynı)

c) Standardizasyon kapalı (öteki her şey aynı)

d) alpha = 0 (öteki her şey aynı)

**Soru 2.** 2×2 tasarımda *y*₀₀ = 80, *y*₁₀ = 84, *y*₀₁ = 83, *y*₁₁ = 87. Hangisi doğru?

a) Etkileşim var; `D_AB = 4`

b) Etkileşim var; *c* = −1

c) A'yı tamdan çıkarmak −3 puan verir

d) Bileşenler toplamsal; A'nın katkısı B'den bağımsız olarak 4 puan

**Soru 3.** Dodge ve ark. Denklem 8 ile *N* = 10 doğrulama değerinden *n* = 1 için beklenen en iyi değeri hesapladın. Bu sayı nedir?

a) On değerin ortalaması

b) On değerin en büyüğü

c) On değerin ortancası

d) En büyük değer eksi standart sapma

**Soru 4.** σ taramasında σ = 0,30 testte referanstan 0,24 puan iyi, doğrulamada 0,08 puan kötü. Ne yaparsın?

a) Referansı σ = 0,30 yapar, tabloyu yeniden yazarım

b) İki σ'nın test ortalamasını alır, onu raporlarım

c) Referansı değiştirmem; satırı test sayısıyla olduğu gibi yazarım

d) σ = 0,30 satırını tablodan çıkarırım; kafa karıştırıyor

**Soru 5.** 6 koşul, 4 değerli lr ızgarası, 3 tohum; seçilen lr ile son ölçüm için yeniden eğitim var. Pilot 2 dakika/koşu. Toplam süre?

a) 144 dakika

b) 180 dakika

c) 36 dakika

d) 48 dakika

### Kendin yap

1. **S hipotezini test et: 2³ tam faktöriyel.** Kod çıktısı "S tek başına zarar veriyor; G ve C onu onarıyor" hipotezini doğurdu. Matrise S, G, C'nin bütün sekiz birleşimini ekle (eksik olanlar: S kapalıyken yalnız G, S kapalıyken yalnız C). Koşmadan önce beklentiyi yaz: "S'nin etkisi G ve C kapalıyken en az 3 puan negatif, ikisi açıkken mutlak değerce 0,5'ten küçük". Koşu sayısını ve süreyi önceden hesapla. Sonra koş ve S'nin etkisini dört bağlamda raporla. **Yol gösterme:** Mevcut 9 koşul sekiz hücrenin altısını zaten kapsar: tam (S, G, C açık), `eksi_G`, `eksi_S` (S kapalı, G + C açık), `eksi_C`, `eksi_G_eksi_C`, `temel`. Matrise 2 koşul eklenir: *K* = 11. *R* = 11·5·5 + 11·5 = 330 (Dodge ve eşit epoch kısmını kapatırsan). Pilot 0,14 s ile yaklaşık 46 s. Yeni satırların `tur` alanı `faktoriyel` olmalı; aksi hâlde tek değişken denetimi onları reddeder. S'nin etkisi dört bağlamda: (G, C) = (0, 0), (1, 0), (0, 1), (1, 1) için S açık eksi S kapalı. Bağlamlar arasında işaret değişiyorsa "S'nin katkısı" diye tek bir sayı yazılamaz; tabloya bağlamı da yaz. Olası açıklama: standardizasyon hemen hiç değişmeyen kenar piksellerini çok küçük bir standart sapmaya böler; test görüntüsünde o pikseldeki küçük bir değer çok büyük bir girdiye dönüşür. Gürültü bu piksellerin standart sapmasını büyütür; L2 büyük ağırlığı cezalandırır. Bu açıklamayı da ayrı bir deneyle sına (ör. standart sapmaya alt sınır koy).
2. **Testte seçimin yanlılığını ölç.** `kosulu_calistir`'ın bir kopyasında ayar döngüsünde testi de ölç (yalnız bu alıştırma için). İki seçim kuralını karşılaştır: lr'yi doğrulamada seç / lr'yi testte seç. Her iki kuralın raporladığı test ortalamasını dokuz koşul için yaz. Fark hep aynı yönde mi? **Yol gösterme:** Testte seçilen kuralın test sayısı, tanım gereği her koşulda doğrulamada seçilenden büyük ya da eşittir; bölüm 7'deki eşitsizliğin örnekteki karşılığı budur. Asıl soru yanlılığın büyüklüğüdür: ızgara büyüdükçe (5 yerine 20 lr) fark büyümeli. Bunu da dene. Yanlılığın gerçek olduğunu görmek için üçüncü bir küme gerekir: tohum 1 ile ayrı bir bölme yap ve iki kuralın seçtiği lr'yi o kümede ölç. Bu alıştırmadan sonra ana betikte testi ayar döngüsüne koyma.
3. **Kendi projen için matris ve Medium yazısı.** Bir tespit modeli (ör. Ultralytics YOLO) için bileşenler seç: mozaik artırma, çok ölçekli eğitim, EMA. YAML matrisini yaz: soru, beklentiler, bütçe (GPU saati), koşullar (3 çıkarma, 1 değiştirme, 1 tarama, şüphelendiğin çift için 2×2). Koşmadan bütçeyi hesapla. Medium yazısı başlığı önerisi: "Ablation Nasıl Yapılır: Tek Değişken, 2×2 Tasarım ve Eşit Ayar Bütçesi". **Yol gösterme:** Bütçeyi koşu sayısı × GPU saati olarak yaz; pilotu kısaltılmış bir eğitimle ölç (ör. 1 epoch) ve tam eğitime oranla. GPU işinde aynı anda tek süreç çalıştır ve önce boş belleğe bak. Değiştirme satırı için mozaik yerine basit karşılık seç (ör. rastgele kırpma); kopya ya da görüntü sayısı aynı kalsın. Yazı için üç şekil: (1) Şekil 1 gibi tek değişken ve 2×2 düzeni, (2) kendi ablation farkların (Şekil 4 biçimi), (3) etkileşim grafiği. Yazıya en az bir olumsuz sonuç koy. Bu matris Ders 0009'daki projenin ablation tablosuna temel olur.

## Konu 4: Deney sonuçlarının istatistiksel karşılaştırması

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 (Aşama 3, Ders 0030'daki özetle uyumlu değerler): 5 tohumla doğruluklar 91,2; 90,8; 91,6; 90,9; 91,5. Standart sapma *s* ve standart hata SE kaçtır? İkisi neyi ölçer?

**Soru 2 (Ders 0007).** ablation tablosunda hangi sütunlar bulunur? Tek değişken kuralı nedir?

**Soru 3.** Soru 3 (Aşama 2, Ders 0010): iki modeli aynı test kümesinde neden eşli karşılaştırırız?

### Neden gerekli

Bir makale "yöntemimiz temel çizgiden 0,5 puan iyi" der. Bu cümle üç soruyu açık bırakır:

- **Kaç koşu?** Tek tohumla alınan sayı rastgele bir örnektir. Henderson ve ark. (Bölüm "Random Seeds and Trials", Şekil 5) aynı ayarla 10 TRPO koşusunu ikiye ayırdı. 5 koşuluk iki grup "istatistiksel olarak farklı" çıktı: *t* = −9,09, *p* = 0,0016. Değişen tek şey tohumdu.
- **Hangi belirsizlik?** "± 0,3" standart sapma mı, standart hata mı, güven aralığı mı? Üçü farklı büyüklüklerdir.
- **Fark gürültüden büyük mü?** İki ortalama arasındaki fark, ancak bir test ya da aralıkla anlam kazanır. Fark anlamlı olsa bile pratikte önemli olmayabilir.

Bu ders bu üç soruya kâğıt ve kodla cevap verir. 0009. derste kendi yeniden üretim sonucunu bu araçlarla raporlayacaksın.

### Sezgi

Aşama 3, Ders 0030'daki örneği hatırla. O ders yalnız özeti verdi; aşağıdaki beş tohumluk değerler o özetle uyumlu örnek değerlerdir. A yöntemi: 91,2; 90,8; 91,6; 90,9; 91,5. B yöntemi: 91,5; 91,1; 91,9; 91,3; 91,7. Ortalamalar 91,2 ve 91,5. Standart sapmalar 0,35 ve 0,32. İki grup üst üste biner. Ders 0030 "bu veriyle B daha iyi denemez" dedi.

Şimdi bir bilgi ekleyelim: her satır aynı tohumla eğitildi. Tohum 1'de A 91,2 ve B 91,5 aldı; tohum 2'de 90,8 ve 91,1; vb. Şekil 1'in sol yarısı bunu çizgilerle gösterir. Her çizgi yukarı gider. Sağ yarı yalnız farkları gösterir: 0,3; 0,3; 0,3; 0,4; 0,2. Farklar sıfırdan çok uzaktır ve birbirine çok yakındır.

![Eşli ve eşsiz bakış: tohum çiftleri ve farklar](gorsel/k4-sek-01.png)

*Şekil 1. Aynı beş koşu iki biçimde. Solda gruplar ayrı ayrı: aralıklar geniş ve üst üste biner. Sağda her tohumun farkı: aralık dar ve sıfırdan uzaktır. Bilgi aynıdır; eşleme tohumdan gelen ortak gürültüyü sadeleştirir.*

Ana fikir: bir tohum iki modeli aynı yönde etkiler (aynı veri sırası, aynı artırma, benzer başlangıç). Farkı alınca bu ortak etki silinir. Geriye yalnız modelin kendi etkisi ve küçük bir artık gürültü kalır. Bu dersin yarısı bu fikrin matematiğidir.

İkinci fikir: belirsizliğin *iki ayrı kaynağı* vardır. Tohumlar arası yayılım bir kaynaktır. Test kümesinin sonlu olması öteki kaynaktır: 2000 örnekte %88 doğruluk, aynı modelle başka 2000 örnekte %87 ya da %89 olabilirdi. t aralığı birinciyi, test örneklerini yeniden örnekleyen bootstrap ikinciyi ölçer.

### Matematik: adım adım

#### 1. Tohum varyansının kaynakları ve tek tohumun riski

Bouthillier ve ark. (Bölüm 2, Şekil 1) bir öğrenme hattının (pipeline) ölçülen başarımını rastgele değişken olarak modeller. Kaynaklar iki gruptur:

- **Öğrenme sürecinden (`ξ_O`):** veri örneklemesi, ağırlık ilklendirmesi (initialization), veri sırası, rastgele veri artırma (data augmentation), dropout, sayısal gürültü (GPU'da deterministik olmayan toplamalar).
- **Hiperparametre aramasından (`ξ_H`):** rastgele arama, ızgara aralığının keyfî seçimi, Bayesçi eniyileme.

`ξ_O`'nun ilk ve en büyük kaynağı veri örneklemesidir: eğitim ve test kümesi sonlu bir örnektir. Makalenin beş vaka çalışmasında en büyük kaynak budur. İlklendirmenin varyansı çoğunlukla bunun yarısından azdır; veri sırasıyla aynı düzeydedir.

Makale ayrıca bir uyarı yapar: kaynaklar bağımsız değildir; varyanslar toplanarak toplam varyans bulunmaz. Ek C.1 öneri verir: mümkün olan her kaynağı rastgele bırak, ama her koşuda iki yönteme aynı tohumu ver (eşleme, Ek C.2).

**Tek tohumun riski, sayıyla.** Varsayım: A ve B'nin tohum başına sonucu bağımsız normal, *σ* = 0,35; B'nin gerçek üstünlüğü *δ* = 0,3. Tek tohumla bakan biri B'yi kötü görür mü?

![Türetme kartı: 1. Tohum varyansının kaynakları ve tek tohumun riski](gorsel/k4-tur-01.png)

*Türetme kartı: Tohum varyansının kaynakları ve tek tohumun riski (adımlar numaralı).*

Dört koşudan biri ters sonuç verir. Kodun 2. bölümü bunu Monte Carlo ile 0,2718 ölçer.

**"En iyi tohum" yanlılığı.** Beş tohum koşup en iyisini raporlamak, *n* = 5 için beklenen maksimumu raporlamaktır. Standart normal için *E*[max(*Z*₁, …, *Z*₅)] = 1,163. Sonuç ortalamanın 1,163 *σ* üstünde çıkar; *σ* = 0,35 ile +0,41 puan. Bu, B'nin gerçek üstünlüğünden büyüktür. Dodge ve ark. aynı ilkeyi hiperparametre denemeleri için kurar: *n* denemenin en iyisinin beklenen değeri *n*'ye bağlıdır (Denklem 1-2, "Expected Validation Performance Given Budget"). Bu yüzden bütçe raporlanmadan "en iyi" sonuç karşılaştırılamaz. Henderson ve ark. de top-N koşuyu seçip raporlamanın yanıltıcı olduğunu yazar (aynı bölüm).

> **Sonuç: tek tohum.** Tek koşu bir rastgele örnektir. *σ* ≈ *δ* iken tek tohum yaklaşık dörtte bir olasılıkla ters sonuç verir. En iyi tohumu seçmek sonucu *E*[max] kadar yukarı kaydırır.

#### 2. Standart sapma ve ortalamanın standart hatası

*x*₁, …, *x*ₙ: *n* tohumun sonuçları. Varsayım: bağımsız ve aynı dağılımlı (i.i.d.), ortalama *μ*, varyans *σ*². Tohumlar ayrı ayrı çekildiği ve test kümesi sabit tutulduğu için bu varsayım tohum düzeyinde makuldür.

**(a) Ortalamanın varyansı.**

![Türetme kartı: 2. Standart sapma ve ortalamanın standart hatası](gorsel/k4-tur-02.png)

*Türetme kartı: Standart sapma ve ortalamanın standart hatası (adımlar numaralı).*

**(b) *s*² yansızdır.** *s*² = (1/(*n* − 1)) Σᵢ(*x*ᵢ − *x̄*)².

![Türetme kartı: 2. Standart sapma ve ortalamanın standart hatası](gorsel/k4-tur-03.png)

*Türetme kartı: Standart sapma ve ortalamanın standart hatası (adımlar numaralı).*

Bu yüzden NumPy'da `np.std(x, ddof=1)` yazılır. Tahmini standart hata SE = *s*/√*n*'dir. Murphy (PML1, Bölüm 4.5.5.1) ayrımı açık yazar: *σ* örnekler arası doğal yayılımdır; se(*μ̂*) ortalama hakkındaki belirsizliğimizdir.

> **Sonuç: s ve SE.** *s* tohumlar arası yayılımdır, *n* arttıkça *σ*'ya yaklaşır ama küçülmez. SE = *s*/√*n* ortalamanın belirsizliğidir ve √*n* ile küçülür. Raporda hangisinin yazıldığı belirtilmelidir.

#### 3. t dağılımı ve güven aralığı

*σ* bilinseydi *Z* = (*x̄* − *μ*)/(*σ*/√*n*) ∼ *N*(0, 1) olurdu (normal veri ya da büyük *n*'de merkezî limit teoremi, PML1 Bölüm 2.8.6). *σ* bilinmez; yerine *s* konur. Yeni istatistik:

![Formül: T = \frac{\bar x - \mu}{s/\sqrt n}](gorsel/k4-form-01.png)

**İddia.** *x*ᵢ ∼ *N*(*μ*, *σ*²) i.i.d. ise *T* serbestlik derecesi *n* − 1 olan Student t dağılımına uyar (Student t yoğunluğu: PML1 Denklem 2.130). **İspat** (Helmert dönüşümü):

![Türetme kartı: 3. t dağılımı ve güven aralığı](gorsel/k4-tur-04.png)

*Türetme kartı: t dağılımı ve güven aralığı (adımlar numaralı).*

**Aralığı kur.** `t* = t_(n−1,1−α/2)` dağılımın üst *α*/2 noktası olsun. t simetriktir:

![Formül: P\!\left(-t^* \le \frac{\bar x - \mu}{s/\sqrt n} \le t^*\right) = 1-\alpha](gorsel/k4-form-02.png)

Eşitsizliği *μ* için çöz (her yanı *s*/√*n* ile çarp, *x̄*'ten çıkar, yönü çevir):

![Formül: P\!\left(\bar x - t^*\frac{s}{\sqrt n} \le \mu \le \bar x + t^*\frac{s}{\sqrt n}\right) = 1-\alpha](gorsel/k4-form-03.png)

Bu, PML1 Denklem 4.223'teki güven aralığı tanımını sağlar. Rastgele olan aralıktır, *μ* değildir: işlem tekrarlanırsa aralıkların %95'i *μ*'yü içerir (PML1 Bölüm 4.7.5).

**Neden 1,96 değil?** Küçük *n*'de *t*\* büyüktür: *n* = 2 için 12,71, *n* = 3 için 4,30, *n* = 5 için 2,776, *n* = 10 için 2,262, *n* = 30 için 2,045. Normal değer 1,960'dır. Kodun 3. bölümü 20 000 benzetimle *n* = 5'te kapsamayı ölçer: t aralığı 0,9497; 1,96 ile kurulan aralık 0,8781. Normal kritik değer aralığı daraltır ve söz verilen %95'i tutmaz.

> **Sonuç: t güven aralığı.** `x̄ ± t_(n−1,0,975)s/√n`. Varsayım: tohum sonuçları bağımsız ve yaklaşık normal. *n* = 5 için *t*\* = 2,776.

#### 4. Bootstrap güven aralığı: test örneklerini yeniden örnekleme

t aralığı tohum yayılımını ölçer. Test kümesinin sonluluğu başka bir belirsizliktir. Doğruluk gibi basit bir metrikte formül vardır; mAP, F1 ya da AUC gibi metriklerde yoktur. Bootstrap her metrik için çalışır (PML1 Bölüm 4.7.3).

**Fikir.** Gerçek dağılımı bilseydik ondan çok sayıda test kümesi çekip metriğin dağılımını görürdük. Bilmiyoruz. Elimizdeki *N* örneği dağılımın yerine koyarız (eklenti, plug-in ilkesi) ve ondan yerine koyarak çekeriz.

![Bootstrap algoritmasının akışı](gorsel/k4-sek-02.png)

*Şekil 2. Yüzdelik (percentile) bootstrap. Birim, bağımsız kabul edilen öğedir: sınıflamada test örneği, tespitte görüntü (Bölüm 9). İki modeli karşılaştırırken her yinelemede aynı indisler iki modele de uygulanır.*

**Algoritma** (yüzdelik bootstrap). Bouthillier ve ark. (Bölüm 4.1) yüzdelik bootstrap'ı açıkça kullanır.

![Türetme kartı: 4. Bootstrap güven aralığı: test örneklerini yeniden örnekleme](gorsel/k4-tur-05.png)

*Türetme kartı: Bootstrap güven aralığı: test örneklerini yeniden örnekleme (adımlar numaralı).*

**Bir yeniden örnekte kaç farklı öğe var?** Belirli bir öğe bir çekilişte seçilmez: olasılık 1 − 1/*N*. *N* bağımsız çekilişte hiç seçilmez: (1 − 1/*N*)ᴺ. En az bir kez seçilir: 1 − (1 − 1/*N*)ᴺ. *N* → ∞ iken (1 − 1/*N*)ᴺ → *e*⁻¹; oran 1 − *e*⁻¹ = 0,632'ye gider (PML1 Bölüm 4.7.3). Kod 0,6323 ölçer.

**Doğrulukta beklenen genişlik.** *c*ᵢ ∈ {0, 1} bağımsız ve *P*(*c*ᵢ = 1) = *p* ise doğruluk *p̂* bir binom oranıdır: sd(*p̂*) = √(*p*(1 − *p*)/*N*). Bouthillier ve ark. (Bölüm 2, Şekil 2) veri örneklemesinden gelen yayılımın bu binom modeline uyduğunu gösterir. Kodun 4. bölümünde *N* = 2000, *p̂* = 0,8745: binom SE 0,00741, bootstrap sd 0,00749.

**Bootstrap ne zaman işe yaramaz?** Yeniden örneklenecek öğe sayısı az olduğunda. 5 tohum değerini bootstrap'lamak 5⁵ = 3125 olası örnekten oluşan kaba bir dağılım verir; aralık fazla dardır. Kodun 3. bölümü: 5 tohumda bootstrap kapsaması 0,8375. Kural: bootstrap'ı binlerce test örneği ya da yüzlerce görüntü üzerinde kullan; 5 tohum için t aralığını kullan.

**Not.** PML1 Denklem 4.224–4.226, Δ = *θ*\* − *θ̂* dağılımının yüzdeliklerinden kurulan "temel" (basic) aralığı da verir. Dağılım simetrikken iki aralık neredeyse aynıdır. Bu ders yüzdelik aralığı kullanır; çünkü Bouthillier onu kullanır ve `scipy.stats.bootstrap(method="percentile")` ile karşılaştırılabilir.

> **Sonuç: bootstrap.** Birimi (test örneği, görüntü) yerine koyarak *N* kez çek, metriği hesapla, *B* kez yinele, yüzdelikleri al. Tohum varyansını değil, sabit modellerin test kümesi belirsizliğini ölçer.

#### 5. Eşli karşılaştırma: aynı tohum, aynı test örnekleri

*a*ᵢ, *b*ᵢ: *i*. tohumda A ve B'nin sonucu. *d*ᵢ = *b*ᵢ − *a*ᵢ. Varyanslar `σ_A^2, σ_B^2`, korelasyon *ρ*.

![Türetme kartı: 5. Eşli karşılaştırma: aynı tohum, aynı test örnekleri](gorsel/k4-tur-06.png)

*Türetme kartı: Eşli karşılaştırma: aynı tohum, aynı test örnekleri (adımlar numaralı).*

Elle örnekte kov(*A*, *B*) = 0,11, *ρ* = 0,984. Var(*d*) = 0,125 + 0,100 − 2·0,11 = 0,005. Eşsiz düzende bu 0,225 olurdu; 45 kat fazla.

**Kaynaklarda bir yanlış.** Bouthillier ve ark. Ek C.2 eşsiz farkın standart sapmasını `σ_A + σ_B` diye yazar. Doğrusu `√(σ_A^2 + σ_B^2)`'dir (yukarıdaki 2. adım); `σ_A + σ_B` yalnız bir üst sınırdır. Makalenin vardığı sonuç ("eşleme varyansı düşürür") değişmez.

Eşleme iki düzeyde kurulur. **Tohum düzeyi:** *i*. koşuda iki modele aynı tohum (aynı veri sırası, aynı artırma dizisi). Ek C.2: farklı mimarilerde ilklendirmeyi eşlemek az yarar ama zarar da vermez; "şüphede eşle". **Örnek düzeyi:** iki model aynı test örneklerinde ölçülür; bootstrap'ta aynı indisler kullanılır. Örnek düzeyinde iki modelin eşli karşılaştırmasına ilk giriş Aşama 2, Ders 0010'dadır (McNemar ve eşli bootstrap); LLM ölçütlerinde kullanımı Aşama 7, Ders 0023'tedir.

#### 6. Eşli t testi ve Wilcoxon işaretli sıra testi

**Eşli t testi.** Varsayım: *d*ᵢ i.i.d. `N(δ, σ_d^2)`. Sıfır hipotezi *H*₀: *δ* = 0. 3. bölümdeki ispat *d*ᵢ'ye aynen uygulanır:

![Formül: T = \frac{\bar d}{s_d/\sqrt n} \;\sim\; t_{n-1} \quad (H_0 \text{ altında}),\qquad p = 2\,P\!\left(t_{n-1} \ge |T|\right)](gorsel/k4-form-04.png)

Demšar (Bölüm 3.1.2) aynı istatistiği veri kümeleri üzerinden yazar: `t = d̄/σ_d` (burada `σ_d` ortalamanın standart hatası anlamındadır), *N* − 1 serbestlik. Eşli t testinin eşsiz t testinden tek farkı paydadır: eşli test kovaryans kadar küçük bir standart hata kullanır.

**Wilcoxon işaretli sıra testi** (Demšar Bölüm 3.1.3) normallik varsaymaz. Adımlar:

![Türetme kartı: 6. Eşli t testi ve Wilcoxon işaretli sıra testi](gorsel/k4-tur-07.png)

*Türetme kartı: Eşli t testi ve Wilcoxon işaretli sıra testi (adımlar numaralı).*

**Sıfır hipotezi altındaki dağılım.** *H*₀: *d*ᵢ'nin dağılımı sıfır etrafında simetrik. O zaman her işaret, büyüklükten bağımsız olarak yarı yarıya + ya da −'dir. *I*ₖ = *k* sıralı farkın pozitif olma göstergesi olsun; *I*ₖ bağımsız Bernoulli(1/2). *R*⁺ = Σₖ₌₁ⁿ *k* *I*ₖ (bağ yoksa).

![Türetme kartı: 6. Eşli t testi ve Wilcoxon işaretli sıra testi](gorsel/k4-tur-08.png)

*Türetme kartı: Eşli t testi ve Wilcoxon işaretli sıra testi (adımlar numaralı).*

**Önemli sonuç: en küçük p.** Bütün farklar aynı işaretliyse *R*⁻ = 0. Bunun olasılığı *H*₀ altında 1/2ⁿ; iki yanlı p 2/2ⁿ. *n* = 5: *p* ≥ 0,0625. *n* = 6: 0,03125. Yani *5 tohumla Wilcoxon hiçbir zaman *α* = 0,05'te ret veremez.*

**Hangisi ne zaman?**

![Tablo](gorsel/k4-tab-01.png)

Demšar (Bölüm 3.1.2-3.1.3) birçok veri kümesi üzerinden karşılaştırmada Wilcoxon'u önerir: veri kümeleri arası farklar ölçekçe karşılaştırılamaz ve normal değildir. Tek veri kümesinde tohum farkları ise aynı birimdedir ve çoğunlukla yaklaşık normaldir; orada eşli t testi uygundur. Wilcoxon'u yanında bir sağlamlık denetimi olarak ver. Demšar bir uyarı daha yapar: farkları bir-iki ondalığa yuvarlamak bağ sayısını artırır ve testin gücünü düşürür.

> **Sonuç: iki test.** Eşli t: `T = d̄/(s_d/√n)`, *t*ₙ₋₁. Wilcoxon: |*d*| sıraları, *T* = min(*R*⁺, *R*⁻), kesin ya da normal yaklaşım. *n* = 5'te Wilcoxon'un en küçük p'si 0,0625'tir.

#### 7. Etki büyüklüğü: anlamlı ama önemsiz

p-değeri "fark sıfır olsaydı bu kadar uç bir sonuç ne kadar olasıydı" sorusunu cevaplar. Farkın ne kadar büyük olduğunu söylemez. Eşli t istatistiğini yeniden yaz:

![Formül: T = \frac{\bar d}{s_d/\sqrt n} = \underbrace{\frac{\bar d}{s_d}}_{d_z}\cdot\sqrt n](gorsel/k4-form-05.png)

`d_z` eşli etki büyüklüğüdür (Cohen'in `d_z`'si): ortalama fark, farkların standart sapması biriminde. *T*, `d_z`'nin √*n* katıdır. Sonuç: `d_z` ne kadar küçük olursa olsun, *n* yeterince büyürse *T* büyür ve p küçülür. Kodun 7. bölümü: gerçek fark 0,05 puan, `d_z ≈ 0,3`; *n* = 5'te *p* = 0,67, *n* = 50'de 0,048, *n* = 500'de 5×10⁻¹³. Fark aynıdır; yalnız *n* değişti.

Üç ölçü birlikte okunur:

- **Metriğin kendi biriminde fark ve aralığı:** "+0,30 puan [0,21; 0,39]". Önemli mi değil mi kararını bu verir; eşik problemden gelir (ör. "ürün için 0,5 puan altı önemsiz").
- **Standartlaştırılmış etki:** `d_z` ya da gruplar arası Cohen *d* = (*b̄* − *ā*)/*s*ₒᵣₜₐₖ. Elle örnekte `d_z = 4,24`, Cohen *d* = 0,3/√((0,125 + 0,1)/2) = 0,89. `d_z` eşlemeden dolayı büyüktür; iki sayıyı karıştırma.
- **Üstün gelme olasılığı:** Bouthillier ve ark. (Bölüm 4.1, Denklem 9): `P(A > B) = (1/k) ∑_{i=1..k} I{R̂^A_(e_i) > R̂^B_(e_i)}`, yani eşli koşuların kaçında A'nın daha iyi ölçüldüğü. Önerileri: sonucu hem anlamlı (*P*(*A* > *B*) aralığının alt ucu 0,5'in üstünde) hem de "anlamlı derecede büyük" (*P*(*A* > *B*) ≥ *γ*, *γ* = 0,75) olduğunda kabul et. Elle örnekte *P*(*B* > *A*) = 5/5 = 1.

> **Sonuç: etki büyüklüğü.** `T = d_z √n`. p, *n* ile her zaman küçülebilir; etki büyüklüğü küçülmez. "Önemli mi" sorusunu metriğin biriminde fark ve aralık cevaplar.

#### 8. Çoklu karşılaştırma ve Holm düzeltmesi

**Sorun.** Ablation tablosunda *m* satır temele karşı test edilir. Her test *α* = 0,05'te. Hepsinde *H*₀ doğru ve testler bağımsız olsun. En az bir yanlış ret (I. tür hata) olasılığı:

![Formül: \text{FWER} = 1 - (1-\alpha)^m](gorsel/k4-form-06.png)

*m* = 5: 1 − 0,95⁵ = 0,226. *m* = 10: 0,401. Kodun 6. bölümü 5 karşılaştırmada 0,2259 ölçer. Demšar (Bölüm 3.2) bu durumu tarif eder: yedi algoritma için 21 eşli test yapıp anlamlı çıkanları listelemek anlamsızdır. Hedef aile boyu hata oranını (family-wise error rate, FWER) *α* altında tutmaktır.

**Bonferroni.** Her p'yi *α*/*m* ile karşılaştır. Birleşim sınırı (union bound) ile FWER ≤ *m*·*α*/*m* = *α*. Doğru ama tutucudur.

**Holm'un adım adım azalan yöntemi** (Demšar Bölüm 3.2.2):

![Türetme kartı: 8. Çoklu karşılaştırma ve Holm düzeltmesi](gorsel/k4-tur-09.png)

*Türetme kartı: Çoklu karşılaştırma ve Holm düzeltmesi (adımlar numaralı).*

Demšar *k* sınıflayıcıyı bir kontrole karşı test eder; hipotez sayısı *k* − 1'dir ve eşiği *α*/(*k* − *i*) diye yazar (dipnot 1). *m* = *k* − 1 koyunca *α*/(*m* − *i* + 1) çıkar; iki yazım aynıdır.

**Düzeltilmiş p.** Kararı tek sayıyla vermek için:

![Formül: \tilde p_{(i)} = \min\!\left(1,\ \max_{j \le i}\,(m-j+1)\,p_{(j)}\right)](gorsel/k4-form-07.png)

*p̃*₍ᵢ₎ ≤ *α* olması, Holm'un *H*₍ᵢ₎'yi reddetmesine denktir: max, "önceki bütün adımlar da geçti" koşulunu kodlar.

**İspat: Holm FWER'i *α*'da tutar.** Varsayım yalnız şudur: her doğru *H*₀ için *P*(*p*ⱼ ≤ *u*) ≤ *u* (geçerli p-değeri). Testler arasında bağımsızlık gerekmez.

![Türetme kartı: 8. Çoklu karşılaştırma ve Holm düzeltmesi](gorsel/k4-tur-10.png)

*Türetme kartı: Çoklu karşılaştırma ve Holm düzeltmesi (adımlar numaralı).*

Holm, Bonferroni'nin reddettiği her şeyi reddeder (ilk eşik aynı, sonrakiler daha gevşek). Demšar: Holm Bonferroni-Dunn'dan güçlüdür ve ek varsayım istemez; Hochberg ve Hommel biraz daha güçlüdür ama Simes varsayımına dayanır.

![Holm basamakları: sıralı p-değerleri ve eşikler](gorsel/k4-sek-03.png)

*Şekil 3. Holm basamakları (elle örnekteki dört p). Kısa turuncu çizgiler her adımın eşiğidir. İlk üç nokta eşiğinin altındadır: reddedilir. Dördüncüde durulur. Kesikli yeşil çizgi Bonferroni'nin tek eşiğidir; yalnız ilk noktayı reddeder.*

> **Sonuç: Holm.** Sırala; *p*₍ᵢ₎ ≤ *α*/(*m* − *i* + 1) olduğu sürece reddet; ilk başarısızlıkta dur. FWER ≤ *α*, bağımsızlık gerekmez. Bonferroni'den her zaman en az onun kadar güçlü.

#### 9. Kaç tohum gerekir

Hedef: ortalamanın %95 aralığının yarı genişliği en çok *h* olsun. Yarı genişlik `t_(n−1,0,975)s/√n`'dir. Koşul:

![Formül: t_{n-1,\,0{,}975}\,\frac{s}{\sqrt n} \le h](gorsel/k4-form-08.png)

![Türetme kartı: 9. Kaç tohum gerekir](gorsel/k4-tur-11.png)

*Türetme kartı: Kaç tohum gerekir (adımlar numaralı).*

Henderson ve ark. ("Power Analysis") tohum sayısı için bootstrap güç analizini önerir: örneği belli bir oranda kaydır, yeniden örnekle, anlamlı çıkanların oranına bak. Bouthillier ve ark. (Ek C.3, Şekil C.1) *P*(*A* > *B*) > *γ*'yı güvenilir tespit için en az örnek sayısını verir: *γ* = 0,75'te 29 koşu.

![Tohum sayısına göre güven aralığı yarı genişliği](gorsel/k4-sek-04.png)

*Şekil 4. *s* = 0,35 için %95 aralığın yarı genişliği. Mavi: t ile (doğru). Turuncu kesikli: 1,96 ile; küçük *n*'de aralığı olduğundan dar gösterir. *h* = 0,2 çizgisini ilk kez *n* = 15 geçer.*

#### 10. mAP gibi küme düzeyi metrikte görüntü düzeyi bootstrap

Doğruluk örnek başına bir sayının ortalamasıdır; ayrışabilir (decomposable). AP ve mAP değildir. AP, bütün görüntülerdeki tespitleri skorla sıralar ve kesinlik-duyarlılık eğrisinden hesaplanır. Tek görüntünün AP'si tanımlı bile olmayabilir (nesnesi yoksa). Görüntü başına AP'lerin ortalaması küme AP'sine eşit değildir: kodda 0,7908'e karşı 0,7701.

Bu yüzden ne örnek başına t testi ne de "tespit başına" bootstrap doğrudur. Doğru birim görüntüdür:

![Türetme kartı: 10. mAP gibi küme düzeyi metrikte görüntü düzeyi bootstrap](gorsel/k4-tur-12.png)

*Türetme kartı: mAP gibi küme düzeyi metrikte görüntü düzeyi bootstrap (adımlar numaralı).*

Neden görüntü? Aynı görüntüdeki tespitler bağımlıdır (aynı ışık, aynı kalabalık, aynı zorluk) ve TP/FP kararı aynı görüntüdeki diğer tespitlere bağlıdır (bir gerçek kutuya yalnız bir TP eşleşir). Görüntüyü birim almak bu bağımlılığı korur. Kodun 9. bölümü: AP1 = 0,7701, %95 GA [0,7451; 0,7950]; iki dedektörün eşli farkı 0,0537, GA [0,0198; 0,0872].

Kodun AP'si enterpolasyonsuz biçimdir: AP = Σₖ(*r*ₖ − *r*ₖ₋₁) *p*ₖ. Bütün gerçek nesneler bulunduğunda bu, `sklearn.metrics.average_precision_score` ile aynıdır; kod bunu denetler. COCO ve VOC enterpolasyonlu kesinlik kullanır; bootstrap yöntemi aynı kalır, yalnız AP fonksiyonu değişir.

#### 11. Sonuç raporu biçimi

Bir sonuç satırı şu öğeleri taşır:

- **Ortalama ± güven aralığı** ve ± işaretinin ne olduğu (%95 t-GA, standart sapma değil).
- **Tohum sayısı** *n* ve eşli olup olmadığı.
- **Test adı**, iki yanlı mı, p-değeri; çoklu karşılaştırmada düzeltme adı ve *m*.
- Fark için metriğin biriminde aralık; gerekiyorsa etki büyüklüğü ya da *P*(*A* > *B*).
- Belirsizliğin hangi kaynağı ölçtüğü: tohum (t aralığı) mı, test örnekleri (bootstrap) mi.

**Örnek rapor satırı (kodun 10. bölümü).** Doğruluk (%): A 88,34 ± 0,89; B 88,89 ± 0,90; fark B − A +0,55 [0,34; 0,76] (%95 t-GA, *n* = 5 eşli tohum; eşli t testi, iki yanlı, *p* = 0,002; Holm düzeltmeli *p* = 0,007, *m* = 4). Test örneği bootstrap'ı (5000 yineleme, eşli): fark [0,41; 0,70].

### Elle örnek: beş tohum, iki yöntem

Veri: Aşama 3, Ders 0030'daki özet (91,2 ± 0,35 ve 91,5 ± 0,32) ile uyumlu beş tohumluk örnek değerler. Her satır aynı tohumla eğitilmiş A ve B.

![Tablo](gorsel/k4-tab-02.png)

#### Adım 1: her yöntemin t aralığı

- A: *ā* = 456,0/5 = 91,2. Sapma kareleri 0; 0,16; 0,16; 0,09; 0,09, toplam 0,50. `s_A^2 = 0,50/4 = 0,125`, `s_A = 0,353553`. SE = 0,353553/√5 = 0,158114.
- `t_(4,0,975) = 2,776445`. Yarı genişlik 2,776445·0,158114 = 0,438995. GA [90,7610; 91,6390].
- B: *b̄* = 457,5/5 = 91,5. Sapma kareleri 0; 0,16; 0,16; 0,04; 0,04, toplam 0,40. `s_B^2 = 0,1`, `s_B = 0,316228`, SE = 0,141421. Yarı genişlik 0,392649. GA [91,1074; 91,8926].
- İki aralık üst üste biner. Bu, farkın sıfır olduğunu göstermez; yalnız eşsiz bakışın yetersiz olduğunu gösterir.

#### Adım 2: eşsiz (Welch) t testi

- SE `= √(s_A^2/5 + s_B^2/5) = √(0,025 + 0,020) = √(0,045) = 0,212132`.
- *t* = 0,3/0,212132 = 1,4142.
- Welch serbestliği: *ν* = 0,045²/(0,025²/4 + 0,020²/4) = 0,002025/(0,00015625 + 0,0001) = 7,9024.
- *p* = 0,1955. Eşsiz test farkı göremez.

#### Adım 3: eşli t testi ve aralık

- *d̄* = 1,5/5 = 0,3. Σ(*d* − *d̄*)² = 0,02. `s_d^2 = 0,02/4 = 0,005`, `s_d = 0,070711`.
- SE = 0,070711/√5 = 0,031623.
- *T* = 0,3/0,031623 = 9,4868, serbestlik 4. *p* = 2 *P*(*t*₄ ≥ 9,4868) = 0,000689.
- GA: 0,3 ± 2,776445·0,031623 = 0,3 ± 0,087798 → [0,2122; 0,3878]. Sıfırı içermez.
- Neden bu kadar fark? kov(*A*, *B*) = 0,11, *ρ* = 0,98387. Var(*d*) = 0,125 + 0,1 − 2·0,11 = 0,005. Eşsiz testin kullandığı toplam 0,225'tir.

#### Adım 4: Wilcoxon

- |*d*|: 0,3; 0,3; 0,3; 0,4; 0,2. En küçük 0,2 → sıra 1. Üç tane 0,3 → sıra 2, 3, 4; ortalama 3. 0,4 → sıra 5.
- Sıralar: 3; 3; 3; 5; 1. Hepsi pozitif: *R*⁺ = 15, *R*⁻ = 0, *T* = 0.
- 2⁵ = 32 işaret atamasından yalnız biri *R*⁺ = 15 verir; simetrik uçta biri *R*⁺ = 0 verir. Kesin iki yanlı *p* = 2/32 = 0,0625.
- Sonuç: 0,05'te ret yok. Bu bir zayıflık değil, *n* = 5'in sınırıdır.

#### Adım 5: etki büyüklüğü

- `d_z = 0,3/0,070711 = 4,2426`. Denetim: `d_z √5 = 4,2426·2,23607 = 9,4868 = T`.
- Cohen *d* = 0,3/√(0,1125) = 0,3/0,335410 = 0,8944.
- *P*(*B* > *A*) = 5/5 = 1.
- Fark gerçek ama 0,3 puandır. Önemli olup olmadığına problem karar verir.

#### Adım 6: Holm (dört ablation satırı)

Dört karşılaştırmanın p'leri: K1 0,020; K2 0,004; K3 0,300; K4 0,015. *α* = 0,05, *m* = 4.

![Tablo](gorsel/k4-tab-03.png)

3. satırda (*m* − *i* + 1)*p* = 0,040 önceki 0,045'ten küçüktür; birikimli maksimum 0,045'i korur. Bonferroni (4*p*): 0,08; 0,016; 1; 0,06. Yalnız K2'yi reddeder. Holm üçünü reddeder.

#### Adım 7: bootstrap'ın küçük bir örneği

5 test örneği, doğru/yanlış: *c* = (1, 1, 0, 1, 0); doğruluk 0,6. Üç yeniden örnek:

- İndisler (0, 0, 2, 3, 4) → (1, 1, 0, 1, 0) → 0,6.
- İndisler (1, 3, 3, 3, 0) → (1, 1, 1, 1, 1) → 1,0.
- İndisler (2, 4, 4, 1, 2) → (0, 0, 0, 1, 0) → 0,2.

5 örnekte dağılım çok kaba ve geniştir. Gerçek kullanımda *N* binlerce, *B* binlerce olur (kodun 4. bölümü: *N* = 2000, *B* = 10 000).

#### Adım 8: tohum sayısı

- *s* = 0,35, hedef *h* = 0,2. Normal yaklaşım: (1,96·0,35/0,2)² = 3,43² = 11,76 → 12.
- t ile denetle: *n* = 12: 2,200985 · 0,35/√12 = 0,2224 > 0,2. *n* = 14: 2,160369 · 0,35/√14 = 0,2021 > 0,2. *n* = 15: 2,144787·0,35/√(15) = 0,1938 ≤ 0,2. Cevap: 15.
- Fark için `s_d = 0,0707`, *h* = 0,1: *n* = 5 yeter (yarı genişlik 0,0878). Aynı hedefte (fark için *h* = 0,1) eşsiz düzen *s* = √(0,125 + 0,1) = 0,474 ile 89 tohum ister; eşli düzen 5 tohumla yetinir.

Kodun 1., 4., 5., 6. ve 8. bölümleri bu sayıları yeniden üretir (Cohen *d* dışında; o tek satırlık bir bölmedir).

### Kod: istatistik yardımcıları ve örnek rapor

Dosya: `asama-9/kod/0008_istatistik_karsilastirma.py`. Çalıştırma: `asama-2/.venv/Scripts/python.exe asama-9/kod/0008_istatistik_karsilastirma.py` (Python 3.12, NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.9.1). Yalnız CPU, bu makinede 9 saniye. 21 denetimin her biri `[GEÇTİ]` ya da `[KALDI]` basar.

```
"""Ders 0008: deney sonuçlarının istatistiksel karşılaştırması.

Bölümler:
1. Elle örnek: 5 tohum, iki yöntem (Aşama 3, Ders 0030'daki özetle uyumlu sayılar)
2. Tek tohumun riski ve "en iyi tohum" yanlılığı (Monte Carlo)
3. Güven aralığı kapsama denetimi: t, z ve 5 tohum üzerinde bootstrap
4. Test örneklerini yeniden örnekleyen bootstrap (doğruluk), scipy ile karşılaştırma
5. Wilcoxon işaretli sıra testi: kesin dağılım ve scipy
6. Holm düzeltmesi: elle örnek, iki uygulama, aile boyu hata (FWER) benzetimi
7. Etki büyüklüğü: anlamlı ama önemsiz fark
8. Kaç tohum gerekir
9. mAP gibi küme düzeyi metrikte görüntü düzeyi bootstrap
10. İki model, 5 tohum: yapay sonuçlarla örnek rapor
Yalnız CPU; tohum sabit; birkaç saniyede biter.
"""
from itertools import product
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from sklearn.metrics import average_precision_score

CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
TOHUM = 0
virgul = lambda v, _: f"{v:g}".replace(".", ",").replace("-", "−")   # eksende ondalık virgül


def denetle(ad, kosul):
    print(f"  [{'GEÇTİ' if kosul else 'KALDI'}] {ad}")
    return kosul


# ================================================================ yardımcılar
def t_araligi(x, guven=0.95):
    """Ortalama, s, SE ve t dağılımıyla güven aralığı (Student, n-1 serbestlik)."""
    x = np.asarray(x, dtype=float)
    n = x.size
    ort = x.mean()
    s = x.std(ddof=1)                                   # örneklem standart sapması
    se = s / np.sqrt(n)                                 # ortalamanın standart hatası
    tk = stats.t.ppf(0.5 + guven / 2, df=n - 1)         # iki yanlı kritik değer
    return ort, s, se, tk, (ort - tk * se, ort + tk * se)


def bootstrap_yuzdelik(istatistik, n, B, rng, guven=0.95):
    """Yüzdelik bootstrap: n öğeli veriden B kez yerine koyarak n indis çek.
    istatistik(indisler) bir sayı döndürür. Aralık ve bütün bootstrap değerleri döner."""
    degerler = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, n, size=n)                # yerine koyarak örnekleme
        degerler[b] = istatistik(idx)
    a = (1 - guven) / 2
    return np.quantile(degerler, [a, 1 - a]), degerler


def esli_t(a, b):
    """Eşli t testi: d = b - a; T = d_ort / (s_d / sqrt(n)), n-1 serbestlik."""
    d = np.asarray(b, float) - np.asarray(a, float)
    n = d.size
    t = d.mean() / (d.std(ddof=1) / np.sqrt(n))
    p = 2 * stats.t.sf(abs(t), df=n - 1)                # iki yanlı p
    return t, p


def wilcoxon_kesin(d):
    """Wilcoxon işaretli sıra testi, kesin p (bütün 2^n işaret ataması sayılır).
    Sıfır farklar atılır (scipy'nin zero_method='wilcox' kuralı); bağlara ortalama sıra verilir."""
    d = np.asarray(d, float)
    d = d[d != 0]
    n = d.size
    sira = stats.rankdata(np.abs(d))                    # bağlara ortalama sıra
    r_arti = sira[d > 0].sum()
    r_eksi = sira[d < 0].sum()
    T = min(r_arti, r_eksi)
    # H0 altında her işaret bağımsız ve yarı yarıya: 2^n eşit olasılıklı atama
    toplamlar = np.array([sira[np.array(s, bool)].sum() for s in product([0, 1], repeat=n)])
    orta = sira.sum() / 2
    p = np.mean(np.abs(toplamlar - orta) >= abs(r_arti - orta) - 1e-12)   # iki yanlı
    return r_arti, r_eksi, T, p


def holm(p, alfa=0.05):
    """Holm adım adım azalan düzeltme. Düzeltilmiş p ve ret kararları (girdi sırasıyla)."""
    p = np.asarray(p, float)
    m = p.size
    sira = np.argsort(p)
    carpan = m - np.arange(m)                           # m, m-1, ..., 1
    duz = np.minimum(1.0, np.maximum.accumulate(carpan * p[sira]))
    sonuc = np.empty(m)
    sonuc[sira] = duz
    return sonuc, sonuc <= alfa


def holm_dongu(p, alfa=0.05):
    """Holm'un tanımı: en küçük p'den başla, p_(i) <= alfa/(m-i+1) olduğu sürece reddet."""
    p = np.asarray(p, float)
    m = p.size
    ret = np.zeros(m, bool)
    for i, j in enumerate(np.argsort(p), start=1):
        if p[j] <= alfa / (m - i + 1):
            ret[j] = True
        else:
            break                                        # ilk kabulde dur
    return ret


def tohum_sayisi(s, h, guven=0.95, n_en_az=2):
    """Yarı genişlik t_{n-1} * s / sqrt(n) <= h olan en küçük n."""
    n = n_en_az
    while stats.t.ppf(0.5 + guven / 2, n - 1) * s / np.sqrt(n) > h:
        n += 1
    return n


def ap_hesapla(skor, dogru_mu, n_gt):
    """Tek sınıf AP (enterpolasyonsuz): sum_k (r_k - r_{k-1}) * p_k.
    skor: tespit skorları; dogru_mu: eşleştirmeden gelen TP bayrağı; n_gt: gerçek nesne sayısı."""
    sira = np.argsort(-skor, kind="stable")
    tp = np.cumsum(dogru_mu[sira])
    fp = np.cumsum(~dogru_mu[sira])
    kesinlik = tp / (tp + fp)
    duyarlilik = tp / n_gt
    onceki = np.concatenate([[0.0], duyarlilik[:-1]])
    return np.sum((duyarlilik - onceki) * kesinlik)


sonuclar = []
rng = np.random.default_rng(TOHUM)

# ---------------------------------------------------------------- 1
print("=== 1. Elle örnek: 5 tohum, iki yöntem ===")
A = np.array([91.2, 90.8, 91.6, 90.9, 91.5])
B = np.array([91.5, 91.1, 91.9, 91.3, 91.7])
for ad, x in (("A", A), ("B", B)):
    ort, s, se, tk, (alt, ust) = t_araligi(x)
    print(f"{ad}: ort={ort:.4f} s={s:.6f} SE={se:.6f} t_kritik={tk:.6f} "
          f"%95 GA=[{alt:.4f}, {ust:.4f}] yarı genişlik={tk * se:.6f}")
d = np.round(B - A, 10)                                  # kayan nokta gürültüsünü temizle
print("d = B - A:", d)
ort_d, s_d, se_d, tk, (alt_d, ust_d) = t_araligi(d)
print(f"d_ort={ort_d:.4f} s_d={s_d:.6f} SE_d={se_d:.6f} %95 GA=[{alt_d:.4f}, {ust_d:.4f}]")
t_el, p_el = esli_t(A, B)
t_sp, p_sp = stats.ttest_rel(B, A)
print(f"eşli t (elle): t={t_el:.4f} p={p_el:.6f} | scipy ttest_rel: t={t_sp:.4f} p={p_sp:.6f}")
sonuclar.append(denetle("eşli t, scipy ile aynı (|fark| < 1e-9)", abs(t_el - t_sp) < 1e-9 and abs(p_el - p_sp) < 1e-9))
sonuclar.append(denetle("eşli t = 9.4868 ± 0.0001 (elle hesap)", abs(t_el - 9.4868) < 1e-4))
w = stats.ttest_ind(B, A, equal_var=False)
se_w = np.sqrt(A.var(ddof=1) / 5 + B.var(ddof=1) / 5)
df_w = se_w ** 4 / ((A.var(ddof=1) / 5) ** 2 / 4 + (B.var(ddof=1) / 5) ** 2 / 4)
print(f"eşsiz (Welch): SE={se_w:.6f} t={w.statistic:.4f} df={df_w:.4f} p={w.pvalue:.4f}")
sonuclar.append(denetle("Welch df elle = scipy df", abs(df_w - w.df) < 1e-9))
kov = np.cov(A, B, ddof=1)[0, 1]
rho = np.corrcoef(A, B)[0, 1]
print(f"kov(A,B)={kov:.4f} rho={rho:.5f}; var(d)={d.var(ddof=1):.4f} = "
      f"{A.var(ddof=1):.4f} + {B.var(ddof=1):.4f} - 2*{kov:.4f}")
sonuclar.append(denetle("var(d) = var(A) + var(B) - 2 kov",
                        abs(d.var(ddof=1) - (A.var(ddof=1) + B.var(ddof=1) - 2 * kov)) < 1e-12))
dz = ort_d / s_d
print(f"etki büyüklüğü d_z = {dz:.4f}; t = d_z*sqrt(n) = {dz * np.sqrt(5):.4f}")
p_ust = np.mean(B > A)
print(f"P(B > A) eşli tohumlarda = {p_ust:.2f}")

# ---------------------------------------------------------------- 2
print("\n=== 2. Tek tohumun riski ===")
sigma, fark = 0.35, 0.3
tek = rng.normal(91.2, sigma, 200_000), rng.normal(91.2 + fark, sigma, 200_000)
mc = np.mean(tek[1] < tek[0])
analitik = stats.norm.cdf(-fark / (sigma * np.sqrt(2)))
print(f"tek tohum, B < A görünme olasılığı: analitik={analitik:.4f} Monte Carlo={mc:.4f}")
sonuclar.append(denetle("Monte Carlo analitikten 0.005'ten az sapar", abs(mc - analitik) < 0.005))
z5 = rng.normal(0, 1, (200_000, 5)).max(axis=1).mean()
print(f"5 tohumun en iyisi: E[max] = ort + {z5:.4f} sigma (kesin değer 1.1630)")
sonuclar.append(denetle("E[max of 5] = 1.163 ± 0.01", abs(z5 - 1.1630) < 0.01))
print(f"sigma=0.35 ile en iyi tohumu raporlamanın beklenen yanlılığı: +{z5 * sigma:.3f} puan")

# ---------------------------------------------------------------- 3
print("\n=== 3. Güven aralığı kapsama denetimi (n=5, normal veri) ===")
R = 20_000
X = rng.normal(0.0, 1.0, (R, 5))
m_ = X.mean(1)
se_ = X.std(1, ddof=1) / np.sqrt(5)
kap_t = np.mean(np.abs(m_) <= stats.t.ppf(0.975, 4) * se_)
kap_z = np.mean(np.abs(m_) <= 1.959964 * se_)
Rb, Bb = 4000, 1000
kap_b = 0
for r in range(Rb):
    orn = X[r][rng.integers(0, 5, (Bb, 5))].mean(1)
    alt, ust = np.quantile(orn, [0.025, 0.975])
    kap_b += alt <= 0.0 <= ust
kap_b /= Rb
print(f"kapsama: t aralığı={kap_t:.4f}  z aralığı (1.96)={kap_z:.4f}  5 tohumda bootstrap={kap_b:.4f}")
sonuclar.append(denetle("t aralığı kapsaması 0.94-0.96", 0.94 <= kap_t <= 0.96))
sonuclar.append(denetle("z aralığı kapsaması 0.90'ın altında", kap_z < 0.90))
sonuclar.append(denetle("5 tohumda bootstrap kapsaması 0.90'ın altında", kap_b < 0.90))

# ---------------------------------------------------------------- 4
print("\n=== 4. Test örneklerini yeniden örnekleyen bootstrap ===")
c_el = np.array([1, 1, 0, 1, 0])
el_idx = [np.array([0, 0, 2, 3, 4]), np.array([1, 3, 3, 3, 0]), np.array([2, 4, 4, 1, 2])]
print("elle örnek, 3 yeniden örnek:", [float(c_el[i].mean()) for i in el_idx])
N = 2000
c = rng.random(N) < 0.88                                 # tek modelin örnek başına doğruluğu
p_hat = c.mean()
(alt, ust), dagilim = bootstrap_yuzdelik(lambda i: c[i].mean(), N, 10_000, rng)
se_binom = np.sqrt(p_hat * (1 - p_hat) / N)
print(f"doğruluk={p_hat:.4f}; bootstrap %95=[{alt:.4f}, {ust:.4f}] genişlik={ust - alt:.4f}; "
      f"binom normal yaklaşımı genişlik={2 * 1.96 * se_binom:.4f}; bootstrap sd={dagilim.std():.5f} "
      f"binom SE={se_binom:.5f}")
sonuclar.append(denetle("bootstrap sd binom SE'den %5'ten az sapar", abs(dagilim.std() / se_binom - 1) < 0.05))
sp = stats.bootstrap((c.astype(float),), np.mean, n_resamples=10_000, method="percentile",
                     random_state=np.random.default_rng(1)).confidence_interval
print(f"scipy.stats.bootstrap (percentile): [{sp.low:.4f}, {sp.high:.4f}]")
sonuclar.append(denetle("uçlar scipy'den 0.003'ten az sapar",
                        abs(sp.low - alt) < 0.003 and abs(sp.high - ust) < 0.003))
print(f"tekil öğe oranı (ortalama, 2000 yeniden örnek): "
      f"{np.mean([np.unique(rng.integers(0, N, N)).size / N for _ in range(2000)]):.4f} (kuram 1-(1-1/N)^N={1 - (1 - 1 / N) ** N:.4f})")

# ---------------------------------------------------------------- 5
print("\n=== 5. Wilcoxon işaretli sıra testi ===")
r_arti, r_eksi, T, p_w = wilcoxon_kesin(d)
print(f"elle örnek: sıralar={stats.rankdata(np.abs(d))} R+={r_arti} R-={r_eksi} T={T} kesin p={p_w:.4f}")
sw = stats.wilcoxon(B, A)
sw_y = stats.wilcoxon(d)
print(f"scipy wilcoxon(B, A) ham fark: stat={sw.statistic} p={sw.pvalue:.4f}  | yuvarlanmış d: p={sw_y.pvalue:.4f}")
print("ham farkların kayan nokta değerleri:", [f"{x:.17g}" for x in (B - A)])
print("ham farklarla sıralar:", stats.rankdata(np.abs(B - A)), "| yuvarlanmış farklarla:", stats.rankdata(np.abs(d)))
sonuclar.append(denetle("kesin p = 2/32 = 0.0625", abs(p_w - 0.0625) < 1e-12))
for n_ in (5, 6, 8, 10):
    print(f"  n={n_}: en küçük iki yanlı p = 2/2^n = {2 / 2 ** n_:.5f}")
dw = rng.normal(0.4, 1.0, 12)                            # bağsız, sıfırsız sürekli farklar
_, _, Tw, pw_el = wilcoxon_kesin(dw)
sw2 = stats.wilcoxon(dw, method="exact")
print(f"bağsız 12 fark: elle T={Tw} p={pw_el:.6f} | scipy exact T={sw2.statistic} p={sw2.pvalue:.6f}")
sonuclar.append(denetle("bağsız veride kesin p scipy exact ile aynı", abs(pw_el - sw2.pvalue) < 1e-12 and Tw == sw2.statistic))
n_ = 12
print(f"normal yaklaşım: E[R+]={n_ * (n_ + 1) / 4} Var={n_ * (n_ + 1) * (2 * n_ + 1) / 24}")

# ---------------------------------------------------------------- 6
print("\n=== 6. Holm düzeltmesi ===")
p_el4 = np.array([0.020, 0.004, 0.300, 0.015])
duz, ret = holm(p_el4)
print("p          :", p_el4)
print("Holm düz. p:", np.round(duz, 4), "ret:", ret)
print("Bonferroni :", np.minimum(1, 4 * p_el4), "ret:", 4 * p_el4 <= 0.05)
sonuclar.append(denetle("Holm iki uygulama aynı karar", np.array_equal(ret, holm_dongu(p_el4))))
uyum = all(np.array_equal(holm(q)[1], holm_dongu(q)) for q in rng.random((5000, 6)) ** 3)
sonuclar.append(denetle("5000 rastgele p kümesinde iki uygulama aynı", uyum))
R, m = 20_000, 5
D = rng.normal(0, 1, (R, m, 5))                          # 5 karşılaştırma, hepsinde H0 doğru, n=5 tohum
pler = stats.ttest_1samp(D, 0.0, axis=2).pvalue
fwer_ham = np.mean((pler <= 0.05).any(1))
fwer_holm = np.mean([holm(q)[1].any() for q in pler])
print(f"FWER (m=5, hepsi H0): düzeltmesiz={fwer_ham:.4f} (kuram {1 - 0.95 ** 5:.4f}), Holm={fwer_holm:.4f}")
sonuclar.append(denetle("Holm FWER <= 0.05 + 0.005", fwer_holm <= 0.055))
sonuclar.append(denetle("düzeltmesiz FWER 0.226 ± 0.01", abs(fwer_ham - (1 - 0.95 ** 5)) < 0.01))

# ---------------------------------------------------------------- 7
print("\n=== 7. Anlamlı ama önemsiz ===")
for n_ in (5, 50, 500):
    dd = rng.normal(0.05, 0.15, n_)                      # gerçek fark 0.05 puan, fark sd 0.15
    t_, p_ = stats.ttest_1samp(dd, 0.0)
    print(f"n={n_:4d}: d_ort={dd.mean():.4f} d_z={dd.mean() / dd.std(ddof=1):.3f} t={t_:.3f} p={p_:.2e}")

# ---------------------------------------------------------------- 8
print("\n=== 8. Kaç tohum gerekir ===")
for s_, h_ in ((0.35, 0.3), (0.35, 0.2), (0.35, 0.1), (0.0707, 0.1)):
    n_t = tohum_sayisi(s_, h_)
    n_z = int(np.ceil((1.959964 * s_ / h_) ** 2))
    print(f"s={s_}, hedef yarı genişlik h={h_}: t ile n={n_t} "
          f"(yarı genişlik {stats.t.ppf(0.975, n_t - 1) * s_ / np.sqrt(n_t):.4f}); z yaklaşımı n={n_z}")
n02 = tohum_sayisi(0.35, 0.2)
sonuclar.append(denetle("s=0.35, h=0.2 için n=15", n02 == 15))
fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=120)
nn = np.arange(2, 31)
ax.plot(nn, stats.t.ppf(0.975, nn - 1) * 0.35 / np.sqrt(nn), "o-", ms=3, label="t ile yarı genişlik (s = 0,35)")
ax.plot(nn, 1.96 * 0.35 / np.sqrt(nn), "--", label="z = 1,96 ile (iyimser)")
ax.axhline(0.2, color="gray", lw=0.8)
ax.axvline(n02, color="gray", lw=0.8, ls=":")
ax.annotate(f"h = 0,2 → n = {n02}", (n02, 0.2), xytext=(n02 + 2, 0.45))
ax.set_ylim(0, 1.2)
ax.yaxis.set_major_formatter(virgul)
ax.set_xlabel("tohum sayısı n")
ax.set_ylabel("%95 GA yarı genişliği (puan)")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(CIKTI / "0008_tohum_sayisi.png")
plt.close(fig)

# ---------------------------------------------------------------- 9
print("\n=== 9. mAP: görüntü düzeyi bootstrap ===")


def dedektor_uret(n_goruntu, p_bul, ort_yanlis, rng):
    """Her görüntü için (skorlar, TP bayrakları, GT sayısı). Eşleştirme görüntü içinde yapılmış sayılır."""
    goruntuler = []
    for _ in range(n_goruntu):
        n_gt = rng.integers(0, 5)
        bulunan = rng.random(n_gt) < p_bul
        s_tp = rng.beta(5, 2, bulunan.sum())
        n_fp = rng.poisson(ort_yanlis)
        s_fp = rng.beta(2, 5, n_fp)
        goruntuler.append((np.concatenate([s_tp, s_fp]),
                           np.concatenate([np.ones(s_tp.size, bool), np.zeros(n_fp, bool)]), n_gt))
    return goruntuler


def ap_kume(goruntuler, idx):
    skor = np.concatenate([goruntuler[i][0] for i in idx])
    tp = np.concatenate([goruntuler[i][1] for i in idx])
    n_gt = sum(goruntuler[i][2] for i in idx)
    return ap_hesapla(skor, tp, n_gt)


tam = dedektor_uret(300, 1.0, 1.0, np.random.default_rng(5))   # her GT bulundu: sklearn ile aynı olmalı
sk = np.concatenate([g[0] for g in tam]); tb = np.concatenate([g[1] for g in tam])
ap_el, ap_sk = ap_kume(tam, range(len(tam))), average_precision_score(tb, sk)
print(f"bütün GT bulunduğunda: elle AP={ap_el:.6f} sklearn={ap_sk:.6f}")
sonuclar.append(denetle("AP, sklearn ile aynı (|fark| < 1e-12)", abs(ap_el - ap_sk) < 1e-12))
G = 500
rng_g = np.random.default_rng(7)
det1 = dedektor_uret(G, 0.80, 1.0, rng_g)
# ikinci dedektör aynı görüntülerde: aynı GT sayısı, biraz daha iyi bulma
det2 = []
for (s, t, n_gt) in det1:
    bulunan = rng_g.random(n_gt) < 0.84
    s_tp = rng_g.beta(5, 2, bulunan.sum()); n_fp = rng_g.poisson(1.0); s_fp = rng_g.beta(2, 5, n_fp)
    det2.append((np.concatenate([s_tp, s_fp]), np.concatenate([np.ones(s_tp.size, bool), np.zeros(n_fp, bool)]), n_gt))
ap1, ap2 = ap_kume(det1, range(G)), ap_kume(det2, range(G))
goruntu_ap = [ap_hesapla(s, t, n) for s, t, n in det1 if n > 0 and s.size > 0]
print(f"AP1={ap1:.4f} AP2={ap2:.4f} fark={ap2 - ap1:.4f}; görüntü başına AP ortalaması (yanlış)={np.mean(goruntu_ap):.4f}")
Bm = 2000
deg1, degf = np.empty(Bm), np.empty(Bm)
for b in range(Bm):
    idx = rng.integers(0, G, G)                          # görüntüleri yerine koyarak çek
    deg1[b] = ap_kume(det1, idx)
    degf[b] = ap_kume(det2, idx) - deg1[b]               # aynı görüntüler: eşli
ga1 = np.quantile(deg1, [0.025, 0.975]); gaf = np.quantile(degf, [0.025, 0.975])
print(f"AP1 %95 GA=[{ga1[0]:.4f}, {ga1[1]:.4f}]  fark %95 GA (eşli)=[{gaf[0]:.4f}, {gaf[1]:.4f}]")
sonuclar.append(denetle("AP1 aralığı nokta tahmini içerir", ga1[0] <= ap1 <= ga1[1]))

# ---------------------------------------------------------------- 10
print("\n=== 10. İki model, 5 tohum: örnek rapor ===")
rng_r = np.random.default_rng(42)
N, K = 2000, 5
zorluk = rng_r.normal(0, 1, N)                           # örnek zorluğu: iki modelde ortak
tohum_ortak = rng_r.normal(0, 1, K)                      # aynı tohum: aynı veri sırası ve artırma
U = rng_r.random((K, N))                                 # aynı tohumun rastgele sayıları iki modelde ortak


def model_dogruluklari(mu, rng_):
    """K x N doğru/yanlış matrisi. Aynı tohumda rastgelelik ortak (eşleme anlamlı olsun)."""
    tohum = 0.06 * (0.8 * tohum_ortak + 0.6 * rng_.normal(0, 1, K))
    logit = mu + tohum[:, None] - 4.0 * zorluk[None, :]
    olasilik = 1 / (1 + np.exp(-logit))
    return U < olasilik


CA = model_dogruluklari(5.00, rng_r)
CB = model_dogruluklari(5.15, rng_r)
accA, accB = 100 * CA.mean(1), 100 * CB.mean(1)
print("A (tohum başına %):", np.round(accA, 2))
print("B (tohum başına %):", np.round(accB, 2))
for ad, x in (("A", accA), ("B", accB)):
    o, s, se, tk, (al, us) = t_araligi(x)
    print(f"{ad}: {o:.2f} ± {tk * se:.2f} (%95 t-GA, n=5 tohum; s={s:.2f})")
dR = accB - accA
o, s, se, tk, (al, us) = t_araligi(dR)
tR, pR = stats.ttest_rel(accB, accA)
wR = wilcoxon_kesin(np.round(dR, 10))
print(f"fark B-A: {o:.2f} ± {tk * se:.2f} [{al:.2f}, {us:.2f}]; eşli t={tR:.3f} p={pR:.4f}; "
      f"Wilcoxon R+={wR[0]} R-={wR[1]} p={wR[3]:.4f}; d_z={o / s:.2f}; P(B>A)={np.mean(dR > 0):.2f}")
Bt = 5000
deg = np.empty(Bt)
degsiz = np.empty(Bt)
for b in range(Bt):
    idx = rng_r.integers(0, N, N)
    deg[b] = 100 * (CB[:, idx].mean() - CA[:, idx].mean())          # eşli: aynı test örnekleri
    idx2 = rng_r.integers(0, N, N)
    degsiz[b] = 100 * (CB[:, idx2].mean() - CA[:, idx].mean())      # eşsiz: bağımsız indisler (yanlış)
gaE = np.quantile(deg, [0.025, 0.975]); gaS = np.quantile(degsiz, [0.025, 0.975])
print(f"test örneği bootstrap'ı, fark (5 tohum ortalaması): eşli [{gaE[0]:.2f}, {gaE[1]:.2f}] "
      f"genişlik {gaE[1] - gaE[0]:.2f}; eşsiz [{gaS[0]:.2f}, {gaS[1]:.2f}] genişlik {gaS[1] - gaS[0]:.2f}")
sonuclar.append(denetle("eşli bootstrap aralığı eşsizden dar", (gaE[1] - gaE[0]) < (gaS[1] - gaS[0])))
# ablation: üç ek değişken A ile karşılaştırılır; dört p-değerine Holm
varyant = {"B": accB}
for ad, mu in (("C", 5.00), ("D", 5.05), ("E", 4.98)):
    varyant[ad] = 100 * model_dogruluklari(mu, rng_r).mean(1)
p_v = np.array([stats.ttest_rel(v, accA).pvalue for v in varyant.values()])
duz_v, ret_v = holm(p_v)
for (ad, v), p_, q_, r_ in zip(varyant.items(), p_v, duz_v, ret_v):
    print(f"  {ad} - A: fark={np.mean(v - accA):+.2f} p={p_:.4f} Holm p={q_:.4f} {'ret' if r_ else 'kabul'}")
print("\nRAPOR SATIRI:")
oA = t_araligi(accA); oB = t_araligi(accB)
print(f"A: {oA[0]:.2f} ± {oA[3] * oA[2]:.2f} | B: {oB[0]:.2f} ± {oB[3] * oB[2]:.2f} | "
      f"B-A: {o:+.2f} [{al:.2f}, {us:.2f}] (%95 t-GA, n=5 eşli tohum, eşli t testi p={pR:.3f}, "
      f"Holm düzeltmeli p={duz_v[0]:.3f}, m=4)")

fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=120)
kutular = np.linspace(min(degsiz.min(), deg.min()), max(degsiz.max(), deg.max()), 121)   # iki histogramda aynı kutular
ax.hist(degsiz, bins=kutular, alpha=0.5, density=True, label="eşsiz (bağımsız indis)")
ax.hist(deg, bins=kutular, alpha=0.7, density=True, label="eşli (aynı indis)")
for x in gaE:
    ax.axvline(x, color="C1", lw=1)
for x in gaS:
    ax.axvline(x, color="C0", lw=1, ls="--")
ax.axvline(0, color="k", lw=0.8)
ax.xaxis.set_major_formatter(virgul)
ax.yaxis.set_major_formatter(virgul)
ax.set_xlabel("B − A doğruluk farkı (puan), 5 tohum ortalaması")
ax.set_ylabel("yoğunluk")
ax.legend()
fig.tight_layout()
fig.savefig(CIKTI / "0008_bootstrap_fark.png")
plt.close(fig)

print(f"\nSONUÇ: {sum(sonuclar)} / {len(sonuclar)} denetim geçti")
```

Çıktı (bu makinede, birebir):

```
=== 1. Elle örnek: 5 tohum, iki yöntem ===
A: ort=91.2000 s=0.353553 SE=0.158114 t_kritik=2.776445 %95 GA=[90.7610, 91.6390] yarı genişlik=0.438995
B: ort=91.5000 s=0.316228 SE=0.141421 t_kritik=2.776445 %95 GA=[91.1074, 91.8926] yarı genişlik=0.392649
d = B - A: [0.3 0.3 0.3 0.4 0.2]
d_ort=0.3000 s_d=0.070711 SE_d=0.031623 %95 GA=[0.2122, 0.3878]
eşli t (elle): t=9.4868 p=0.000689 | scipy ttest_rel: t=9.4868 p=0.000689
  [GEÇTİ] eşli t, scipy ile aynı (|fark| < 1e-9)
  [GEÇTİ] eşli t = 9.4868 ± 0.0001 (elle hesap)
eşsiz (Welch): SE=0.212132 t=1.4142 df=7.9024 p=0.1955
  [GEÇTİ] Welch df elle = scipy df
kov(A,B)=0.1100 rho=0.98387; var(d)=0.0050 = 0.1250 + 0.1000 - 2*0.1100
  [GEÇTİ] var(d) = var(A) + var(B) - 2 kov
etki büyüklüğü d_z = 4.2426; t = d_z*sqrt(n) = 9.4868
P(B > A) eşli tohumlarda = 1.00

=== 2. Tek tohumun riski ===
tek tohum, B < A görünme olasılığı: analitik=0.2722 Monte Carlo=0.2718
  [GEÇTİ] Monte Carlo analitikten 0.005'ten az sapar
5 tohumun en iyisi: E[max] = ort + 1.1624 sigma (kesin değer 1.1630)
  [GEÇTİ] E[max of 5] = 1.163 ± 0.01
sigma=0.35 ile en iyi tohumu raporlamanın beklenen yanlılığı: +0.407 puan

=== 3. Güven aralığı kapsama denetimi (n=5, normal veri) ===
kapsama: t aralığı=0.9497  z aralığı (1.96)=0.8781  5 tohumda bootstrap=0.8375
  [GEÇTİ] t aralığı kapsaması 0.94-0.96
  [GEÇTİ] z aralığı kapsaması 0.90'ın altında
  [GEÇTİ] 5 tohumda bootstrap kapsaması 0.90'ın altında

=== 4. Test örneklerini yeniden örnekleyen bootstrap ===
elle örnek, 3 yeniden örnek: [0.6, 1.0, 0.2]
doğruluk=0.8745; bootstrap %95=[0.8595, 0.8890] genişlik=0.0295; binom normal yaklaşımı genişlik=0.0290; bootstrap sd=0.00749 binom SE=0.00741
  [GEÇTİ] bootstrap sd binom SE'den %5'ten az sapar
scipy.stats.bootstrap (percentile): [0.8600, 0.8890]
  [GEÇTİ] uçlar scipy'den 0.003'ten az sapar
tekil öğe oranı (ortalama, 2000 yeniden örnek): 0.6323 (kuram 1-(1-1/N)^N=0.6322)

=== 5. Wilcoxon işaretli sıra testi ===
elle örnek: sıralar=[3. 3. 3. 5. 1.] R+=15.0 R-=0.0 T=0.0 kesin p=0.0625
scipy wilcoxon(B, A) ham fark: stat=0.0 p=0.0625  | yuvarlanmış d: p=0.0625
ham farkların kayan nokta değerleri: ['0.29999999999999716', '0.29999999999999716', '0.30000000000001137', '0.39999999999999147', '0.20000000000000284']
ham farklarla sıralar: [2.5 2.5 4.  5.  1. ] | yuvarlanmış farklarla: [3. 3. 3. 5. 1.]
  [GEÇTİ] kesin p = 2/32 = 0.0625
  n=5: en küçük iki yanlı p = 2/2^n = 0.06250
  n=6: en küçük iki yanlı p = 2/2^n = 0.03125
  n=8: en küçük iki yanlı p = 2/2^n = 0.00781
  n=10: en küçük iki yanlı p = 2/2^n = 0.00195
bağsız 12 fark: elle T=35.0 p=0.791016 | scipy exact T=35.0 p=0.791016
  [GEÇTİ] bağsız veride kesin p scipy exact ile aynı
normal yaklaşım: E[R+]=39.0 Var=162.5

=== 6. Holm düzeltmesi ===
p          : [0.02  0.004 0.3   0.015]
Holm düz. p: [0.045 0.016 0.3   0.045] ret: [ True  True False  True]
Bonferroni : [0.08  0.016 1.    0.06 ] ret: [False  True False False]
  [GEÇTİ] Holm iki uygulama aynı karar
  [GEÇTİ] 5000 rastgele p kümesinde iki uygulama aynı
FWER (m=5, hepsi H0): düzeltmesiz=0.2259 (kuram 0.2262), Holm=0.0507
  [GEÇTİ] Holm FWER <= 0.05 + 0.005
  [GEÇTİ] düzeltmesiz FWER 0.226 ± 0.01

=== 7. Anlamlı ama önemsiz ===
n=   5: d_ort=-0.0432 d_z=-0.206 t=-0.462 p=6.68e-01
n=  50: d_ort=0.0441 d_z=0.286 t=2.025 p=4.84e-02
n= 500: d_ort=0.0512 d_z=0.332 t=7.415 p=5.25e-13

=== 8. Kaç tohum gerekir ===
s=0.35, hedef yarı genişlik h=0.3: t ile n=8 (yarı genişlik 0.2926); z yaklaşımı n=6
s=0.35, hedef yarı genişlik h=0.2: t ile n=15 (yarı genişlik 0.1938); z yaklaşımı n=12
s=0.35, hedef yarı genişlik h=0.1: t ile n=50 (yarı genişlik 0.0995); z yaklaşımı n=48
s=0.0707, hedef yarı genişlik h=0.1: t ile n=5 (yarı genişlik 0.0878); z yaklaşımı n=2
  [GEÇTİ] s=0.35, h=0.2 için n=15

=== 9. mAP: görüntü düzeyi bootstrap ===
bütün GT bulunduğunda: elle AP=0.981739 sklearn=0.981739
  [GEÇTİ] AP, sklearn ile aynı (|fark| < 1e-12)
AP1=0.7701 AP2=0.8238 fark=0.0537; görüntü başına AP ortalaması (yanlış)=0.7908
AP1 %95 GA=[0.7451, 0.7950]  fark %95 GA (eşli)=[0.0198, 0.0872]
  [GEÇTİ] AP1 aralığı nokta tahmini içerir

=== 10. İki model, 5 tohum: örnek rapor ===
A (tohum başına %): [87.1  88.5  88.55 88.6  88.95]
B (tohum başına %): [87.65 89.2  88.85 89.3  89.45]
A: 88.34 ± 0.89 (%95 t-GA, n=5 tohum; s=0.72)
B: 88.89 ± 0.90 (%95 t-GA, n=5 tohum; s=0.73)
fark B-A: 0.55 ± 0.21 [0.34, 0.76]; eşli t=7.416 p=0.0018; Wilcoxon R+=15.0 R-=0.0 p=0.0625; d_z=3.32; P(B>A)=1.00
test örneği bootstrap'ı, fark (5 tohum ortalaması): eşli [0.41, 0.70] genişlik 0.29; eşsiz [-1.09, 2.15] genişlik 3.24
  [GEÇTİ] eşli bootstrap aralığı eşsizden dar
  B - A: fark=+0.55 p=0.0018 Holm p=0.0071 ret
  C - A: fark=-0.02 p=0.6885 Holm p=1.0000 kabul
  D - A: fark=+0.13 p=0.3396 Holm p=1.0000 kabul
  E - A: fark=-0.02 p=0.8033 Holm p=1.0000 kabul

RAPOR SATIRI:
A: 88.34 ± 0.89 | B: 88.89 ± 0.90 | B-A: +0.55 [0.34, 0.76] (%95 t-GA, n=5 eşli tohum, eşli t testi p=0.002, Holm düzeltmeli p=0.007, m=4)

SONUÇ: 21 / 21 denetim geçti
```

#### Satır satır açıklama

**Yardımcılar.**

- `denetle(ad, kosul)`: bir doğrulamayı yazdırır ve sonucu `sonuclar` listesine ekletir. Son satır geçenleri sayar.
- `t_araligi`: `x.std(ddof=1)` *n* − 1 paydalı *s*'dir (Bölüm 2b). `stats.t.ppf(0.5 + guven/2, df=n-1)` `t_(n−1,0,975)`'tir. Dönüş: ortalama, *s*, SE, *t*\*, aralık.
- `bootstrap_yuzdelik(istatistik, n, B, rng)`: her yinelemede `rng.integers(0, n, size=n)` yerine koyarak *n* indis çeker. `istatistik` indisleri alır; böylece aynı fonksiyon tek model, eşli fark ya da AP için kullanılır. `np.quantile(..., [a, 1-a])` yüzdelik aralığı verir.
- `esli_t`: `T = d̄/(s_d/√n)`; `stats.t.sf(|t|, n-1)` üst kuyruk olasılığıdır, 2 ile çarpılınca iki yanlı p olur.
- `wilcoxon_kesin`: sıfır farkları atar (`d[d != 0]`). `stats.rankdata` bağlara ortalama sıra verir. `product([0, 1], repeat=n)` 2ⁿ işaret atamasını üretir; her atamada pozitif sıralar toplanır. İki yanlı p: |*R*⁺ − orta| gözlenen değer kadar ya da daha uç olan atamaların oranı. `1e-12` payı kayan nokta eşitliği içindir.
- `holm`: `np.argsort(p)` sıralar; `carpan` *m*, *m* − 1, …, 1'dir; `np.maximum.accumulate` birikimli maksimumu, `np.minimum(1.0, ...)` 1'de kesmeyi yapar. Sonuç girdi sırasına geri yazılır.
- `holm_dongu`: tanımın birebir kodu (Bölüm 8, adım 2-3). İki uygulama birbirini denetler.
- `tohum_sayisi`: Bölüm 9'daki artan *n* döngüsü.
- `ap_hesapla`: skora göre azalan sıralar (`kind="stable"` bağlarda sırayı korur). `np.cumsum` her eşikteki TP ve FP sayısını verir. Kesinlik *TP*/(*TP* + *FP*), duyarlılık `TP/n_gt`. Toplam Σ(*r*ₖ − *r*ₖ₋₁)*p*ₖ. Bulunamayan nesneler `n_gt`'de sayılır; duyarlılık 1'e ulaşmayabilir.

**Bölümler.**

- **1.** Elle örneğin bütün sayıları. `np.round(B - A, 10)`: 91,5 − 91,2 kayan noktada `0.29999999999999716` olur; yuvarlama bağları geri getirir (5. bölümde etkisini göreceksin). `stats.ttest_rel` ve `stats.ttest_ind(equal_var=False)` (Welch) karşılaştırma içindir. `np.cov(..., ddof=1)` kovaryansı verir; Var(*d*) özdeşliği denetlenir.
- **2.** 200 000 eşsiz tohum çifti: B'nin A'dan kötü görünme oranı, Φ(−*δ*/(*σ*√2)) ile karşılaştırılır. `rng.normal(0, 1, (200_000, 5)).max(axis=1).mean()` 5 tohumun en iyisinin beklenen değerini ölçer.
- **3.** 20 000 tane 5 elemanlı normal örnek. t ve 1,96 aralığının gerçek ortalamayı (0) kaç kez içerdiği sayılır. Bootstrap için 4000 örnek ve her birinde 1000 yeniden örnek: `X[r][rng.integers(0, 5, (Bb, 5))]` tek satırda 1000 yeniden örnek üretir.
- **4.** Elle örneğin üç yeniden örneği; sonra 2000 örnekli bir modelin doğruluğu için 10 000 yinelemeli bootstrap. Binom SE ile ve `scipy.stats.bootstrap(method="percentile")` ile karşılaştırılır. Son satır tekil öğe oranını 1 − (1 − 1/*N*)ᴺ ile karşılaştırır.
- **5.** Wilcoxon kesin p (0,0625). Ham farklarda sıralar 2,5; 2,5; 4; 5; 1 çıkar: kayan nokta hatası üç bağı ikiye ayırır. Bu örnekte bütün işaretler pozitif olduğu için p değişmez; işaretler karışık olsaydı değişebilirdi. Bağsız 12 farkta elle kesin p, `stats.wilcoxon(method="exact")` ile aynıdır.
- **6.** Holm elle örneği; iki uygulamanın 5000 rastgele p kümesinde aynı karar verdiği; 20 000 benzetimde 5 eşli t testinin (hepsinde *H*₀ doğru) FWER'i: düzeltmesiz 0,2259, Holm 0,0507 (Monte Carlo hatası ≈ 0,0015 içinde 0,05).
- **7.** Aynı gerçek fark (0,05), üç farklı *n*. p'nin *n* ile çöktüğünü, `|d_z|`'nin 0,2-0,33 bandında kaldığını gösterir. *n* = 5'te örnek ortalama negatif bile çıktı.
- **8.** Dört (*s*, *h*) çifti için tohum sayısı; Şekil 4'ü çizer.
- **9.** `dedektor_uret`: her görüntüde 0-4 gerçek nesne; her nesne `p_bul` olasılıkla bulunur (TP skoru Beta(5,2)); Poisson sayıda yanlış tespit (skor Beta(2,5)). Eşleştirme görüntü içinde yapılmış sayılır. `ap_kume` seçilen görüntülerin tespitlerini birleştirir, nesne sayılarını toplar. Önce `p_bul=1.0` ile sklearn denetimi; sonra iki dedektör aynı 500 görüntüde ve 2000 yinelemeli görüntü düzeyi bootstrap.
- **10.** Yapay deney: 2000 test örneği, her örneğin zorluğu iki modelde ortaktır. `U` matrisi aynı tohumun rastgele sayılarıdır ve iki modelde ortaktır; bu, "aynı tohum" eşlemesinin benzetimidir. Bir örnek, `U` modelin olasılığının altındaysa doğru sayılır. B'nin logiti 0,15 yüksektir. Rapor: iki t aralığı, eşli fark, eşli t, Wilcoxon, `d_z`, *P*(*B* > *A*), eşli ve eşsiz test örneği bootstrap'ı (Şekil 5), C, D, E ablation satırları ve Holm.

![Eşli ve eşsiz bootstrap fark dağılımları](gorsel/k4-sek-05.png)

*Şekil 5. Kodun 10. bölümü: B − A farkının test örneği bootstrap dağılımı. Turuncu: iki modele aynı indisler (eşli); aralık [0,41; 0,70]. Mavi: bağımsız indisler (eşsiz, yanlış); aralık [−1,09; 2,15], sıfırı içerir. Eşsiz yöntem iki modelin aynı örneklerde ölçüldüğü bilgisini atar.*

**Çıktıyı okuma.** 10. bölümde iki belirsizlik yan yanadır: tohum düzeyi t aralığı [0,34; 0,76], test örneği bootstrap'ı [0,41; 0,70]. İkisi farklı kaynakları ölçer. Bu yapay deneyde ikisi de sıfırı dışlar. Gerçek bir raporda ikisini de ver ya da en azından hangisini verdiğini yaz. Wilcoxon yine 0,0625'te kalır: 5 tohumun sınırı. Holm'dan sonra yalnız B satırı anlamlıdır (*p̃* = 0,0071).

**0009. derse not.** Proje dersi bu yardımcıları (`t_araligi`, `bootstrap_yuzdelik`, `esli_t`, `wilcoxon_kesin`, `holm`, `tohum_sayisi`) kendi dosyasında yeniden kurar ve en az 3 tohumla rapor satırı üretir. 3 tohumda `t_(2,0,975) = 4,30`'dur; aralık geniş çıkacaktır. Bunu saklama; raporla.

### Sık yapılan hatalar

**Hata 1: tek ya da en iyi tohumu raporlamak.** Belirti: sonuç tekrarlanınca düşer. Neden: tek koşu rastgele örnektir; en iyisini seçmek *E*[max] kadar yukarı kayar (5 tohumda +1,16*σ*). Düzeltme: bütün tohumların ortalamasını ve aralığını raporla; kaç koşu yapıldığını yaz.

**Hata 2: ± işaretinin ne olduğunu yazmamak, 1,96 kullanmak.** Belirti: okur "91,2 ± 0,16" sayısını standart sapma sanır. Neden: *s*, SE ve GA farklı büyüklüklerdir. 5 tohumda ±1,96 SE aralığı yalnız %88 kapsar. Düzeltme: "± %95 t-GA, n=5" yaz; *t*ₙ₋₁ kullan.

**Hata 3: eşli veride eşsiz test.** Belirti: aynı tohumlu deneyde "fark anlamlı değil" (elle örnekte Welch *p* = 0,20, eşli *p* = 0,0007). Neden: eşsiz test ortak tohum etkisini gürültü sayar. Düzeltme: aynı tohumu ve aynı test örneklerini kullan; eşli test ve eşli bootstrap uygula. Bootstrap'ta iki modele aynı indisleri ver.

**Hata 4: 5 tohumu bootstrap'lamak.** Belirti: aralık şüpheli dar. Neden: 5 öğeden yeniden örnekleme kaba bir dağılım verir; kapsama %84. Düzeltme: tohum düzeyinde t aralığı; bootstrap'ı binlerce test örneğinde ya da yüzlerce görüntüde kullan. Not: Henderson ve ark. Tablo 3'te 5 koşuyu bootstrap'lar; 3. bölümdeki kapsama denetimi bu aralıkların fazla dar olabileceğini gösterir.

**Hata 5: Wilcoxon'u 5 tohumda kullanıp "fark yok" demek.** Belirti: bütün tohumlarda B daha iyi, ama p = 0,0625. Neden: *n* = 5'te en küçük iki yanlı p 2/32'dir. Ayrıca kayan nokta hatası gerçek bağları bozar; aşırı yuvarlama yapay bağ üretir. Düzeltme: *n* ≥ 6 tohum ya da eşli t; yalnız kayan nokta gürültüsünü temizle (ör. `np.round(d, 10)`), ölçüm duyarlığının altına yuvarlama; sıfır kuralını (`wilcox` / `zsplit`) yaz.

**Hata 6: ablation tablosunda her satırı ayrı ayrı 0,05'te test etmek.** Belirti: 10 satırdan biri "anlamlı" çıkar ve makalenin iddiası olur. Neden: 10 testte en az bir yanlış ret olasılığı 0,40'tır. Düzeltme: Holm; düzeltilmiş p'yi ve *m*'yi raporla.

**Hata 7: mAP'i tespit ya da görüntü başına AP üzerinden test etmek.** Belirti: aralık çok dar ya da nokta tahmini küme AP'sinden farklı. Neden: AP küme düzeyi metriktir; aynı görüntüdeki tespitler bağımlıdır. Düzeltme: görüntüleri yeniden örnekle, AP'yi her seferinde baştan hesapla.

**Hata 8: küçük p'yi büyük etki sanmak.** Belirti: "p < 0,001, yöntemimiz çok daha iyi". Neden: `T = d_z √n`; p *n* ile küçülür. Düzeltme: farkı metriğin biriminde aralıkla ver; önemli fark eşiğini önceden yaz.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Beş tohumun standart sapması *s* = 0,40. Ortalamanın %95 t güven aralığının yarı genişliği yaklaşık kaçtır?

a) 0,40 (standart sapmanın kendisi)

b) 0,35 (1,96·0,40/√5)

c) 0,50 (2,776·0,40/√5)

d) 0,18 (0,40/√5)

**Soru 2.** Aynı tohumlarla eğitilen A ve B'nin sonuçları arasında korelasyon *ρ* = 0,9, `σ_A = σ_B = σ`. Farkın varyansı nedir?

a) 0,2 *σ*²

b) 2 *σ*²

c) 1,8 *σ*²

d) *σ*²

**Soru 3.** 5 eşli tohumda B, A'yı her seferinde geçti. Wilcoxon işaretli sıra testinin iki yanlı kesin p'si kaçtır?

a) 0, çünkü *R*⁻ = 0

b) 1/32 = 0,031

c) Farkların büyüklüğüne bağlıdır; hesaplanmadan bilinemez

d) 2/32 = 0,0625

**Soru 4.** Üç ablation satırının p'leri: 0,01; 0,02; 0,04. *α* = 0,05. Holm kaç hipotezi reddeder? Bonferroni kaç?

a) Holm 1, Bonferroni 1

b) Holm 3, Bonferroni 1

c) Holm 2, Bonferroni 2

d) Holm 3, Bonferroni 3

**Soru 5.** Bir dedektörün test kümesindeki mAP'i için bootstrap güven aralığı kuracaksın. Yeniden örneklenecek birim nedir?

a) Tek tek tespit kutuları, çünkü sayıları en fazladır

b) Görüntü başına AP değerleri; aralık bunların ortalamasından kurulur

c) Görüntüler; her yinelemede seçilen görüntülerden AP baştan hesaplanır

d) Tohumlar; test kümesi belirsizliği önemsizdir

### Kendin yap

1. **Kâğıtta tohum planı.** Ön deneyde 3 tohum: A için 76,1; 75,4; 76,6. B (aynı tohumlar) için 76,5; 76,0; 77,1. (a) Eşli farkın `s_d`'sini hesapla. (b) Farkın %95 aralığının yarı genişliği en çok 0,15 olsun diye kaç tohum gerekir? (c) Eşsiz düzende (A'nın *s*'si ile, √2 *s* fark sd'si varsayımıyla) kaç gerekirdi? **Cevap:**  (a) *d* = 0,4; 0,6; 0,5; *d̄* = 0,5; sapmalar −0,1; 0,1; 0; kareler toplamı 0,02; `s_d = √(0,01) = 0,1`. (b) `tohum_sayisi(0.1, 0.15)`: *n* = 4 için 3,182·0,1/2 = 0,159, *n* = 5 için 2,776·0,1/2,236 = 0,124; cevap 5. (c) A'nın *s* = 0,603; fark sd'si ≈ 0,853; `tohum_sayisi(0.853, 0.15)` = 127. Eşleme gereken koşuyu yirmi beş kattan fazla düşürür. Not: 3 tohumluk *s* tahmini kaba bir tahmindir; planı birkaç tohum sonra güncelle.
2. **Bozup ölç.** Kodun 10. bölümünde `U`'yu iki model için ayrı çek (`model_dogruluklari` içinde `rng_.random((K, N))`). Eşli t'nin p'si, `s_d` ve eşli bootstrap aralığı nasıl değişir? Neden? **Cevap:**  Ortak rastgelelik kalkınca eşleme zayıflar: *ρ* düşer, `s_d` büyür, eşli t'nin p'si artar. Bu makinedeki bir çalıştırmada `s_d` yaklaşık 0,17'den 0,72'ye çıktı. Eşli t'nin p'si 0,0018'den 0,035'e çıktı. Eşli bootstrap aralığının genişliği 0,29'dan 1,18'e çıktı. Holm'dan sonra B satırı artık anlamlı değil (*p̃* = 0,106). Test örneği bootstrap'ı genişler; çünkü aynı örnekte iki modelin doğru/yanlış kararları artık daha az bağımlıdır. Bu, Bouthillier ve ark. Ek C.2'nin önerisinin nedenidir: her kaynağı iki yönteme aynı tohumla ver. Not: değişiklik C, D, E satırlarının rastgeleliğini de değiştirir; tam sayılar kodun durumuna bağlıdır.
3. **Medium yazısı.** Başlık önerisi: "5 tohum, 0,3 puan: fark gerçek mi? Eşli testler, Holm ve bootstrap'ın pratik rehberi". Üç şekil fikri: (1) Şekil 1 gibi eşsiz ve eşli bakış; (2) Şekil 4'teki tohum sayısı eğrisi; (3) Holm basamakları. Yazının sonuna kendi deneyinden bir rapor satırı koy. **Cevap için denetim listesi:**  Rapor satırında: ortalama ± %95 t-GA, tohum sayısı ve eşli olduğu, test adı ve iki yanlı p, çoklu karşılaştırma varsa Holm ve *m*, fark için metriğin biriminde aralık, belirsizliğin kaynağı (tohum ya da test örneği). Yazıda "anlamlı" kelimesini her kullandığında yanına etki büyüklüğünü koy.

## Konu 5: Proje: bir makalenin ana sonucunu yeniden üretmek

### Önce hatırla

Önceki derslerden üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 9.1, Konu 4).** Hesap bütçesinin formülü nedir? Üç plandan en ucuzu hangisiydi?

**Soru 2 (Ders 9.2, Konu 2).** Yeniden üretmede hata ayıklama sırası nedir? Günlüğe her kayıtta hangi dört alan yazılır?

**Soru 3 (Ders 9.2, Konu 4).** 5 tohumun ortalaması için %95 güven aralığı nasıl kurulur? Üç karşılaştırma yapınca p değerine ne yapılır?

### Neden gerekli

Ders 9.1, Konu 4 bir plan yazdı. Konu 2-4 araçları verdi. Bu ders araçları tek bir projede birleştirir. Projenin çıktısı bir sayıdır ve o sayının yanında belirsizliği, maliyeti ve sapma nedenleri yazar.

- **"Yeniden ürettim" iddiası sınanabilir olmalı.** Ana sonuç tek bir sayı olmazsa iddia sınanamaz. "Model ezberliyor" bir cümledir. "Tablo 1, MLP 1×512, rastgele etiket, eğitim doğruluğu 99,34" bir hedeftir.
- **Topluluğun kontrol listesi aynı şeyi ister.** NeurIPS 2019 yeniden üretilebilirlik kontrol listesi (reproducibility checklist) her tablo için şunları sorar: kullanılan ölçütün açık tanımı, açıkça tanımlı hata çubukları, ortalama ve yayılım, deneylerin nasıl koşulduğu (Pineau ve ark., Bölüm 5 ve Şekil 4). Bu projenin raporu bu dört maddeyi doldurur.
- **Hata ayıklama günlüğü yazının ham maddesidir.** Bir yeniden üretme yazısını değerli yapan şey sonuç değil, yoldaki sürprizlerdir. Bu derste üç gerçek sürpriz çıkar ve Medium taslağına girer.
- **Terim dürüstlüğü.** Pineau ve ark. (Bölüm 2.1, Şekil 1) dört terimi ayırır. Yeniden üretilebilir (reproducible): aynı veri, aynı analiz araçları. Tekrarlanabilir (replicable): farklı veri. Sağlam (robust): aynı veri, farklı analiz (ör. kodun yeniden yazılması). Genellenebilir (generalisable): farklı veri ve farklı araç, aynı sonuç. Bu dersin örneği küçük bir veri kümesi ve sıfırdan yazılmış kod kullanır; Pineau'nun terimiyle bir genellenebilirlik denemesidir. Raporda bu açıkça yazılır.

Aşama sınırı: Zhang ve ark.'nın kuramsal yorumu (Rademacher karmaşıklığı, VC boyutu) Aşama 1, Ders 0013'te anlatıldı. Burada yalnız deneyin kendisi ve yeniden üretme süreci vardır.

### Sezgi

Proje dokuz adımlı bir boru hattıdır. Her adım bir sonrakine girdi verir. Sonuç hedefe uzaksa hata ayıklamaya dönülür. Şekil 1 akışı gösterir.

![Yeniden üretme projesinin dokuz adımı](gorsel/k5-sek-01.png)

*Şekil 1. Yeniden üretme projesinin dokuz adımı. Üst satır eğitimden önce yapılır: plan, hedef sayı, değerlendirme kodunun doğrulanması, hata ayıklama. Alt satır eğitimden sonradır: ölçüler, ablation, sapma listesi. Adım 3 eğitimden önce gelir; değerlendirme kodu yanlışsa bütün eğitimler boşa gider.*

İkinci sezgi: **seçilen deney bir rastgeleleştirme testidir (randomization test).** Zhang ve ark. aynı ağı iki veri kopyasında eğitir. Birinde etiketler gerçektir. Ötekinde etiketler rastgele sınıflarla değiştirilir (Bölüm 2). Model, boyut, eniyileyici ve öğrenme oranı aynıdır. Yalnız etiket değişir. Şekil 2 bu küçük kopyanın düzenini gösterir.

![Gerçek etiket ve rastgele etiket deneyinin karşılaştırması](gorsel/k5-sek-02.png)

*Şekil 2. Bu dersin küçük kopyası. Sol: gerçek etiketle eğitim. Sağ: aynı görüntüler, düzgün dağılımlı rastgele etiket. İki tarafta da ağ eğitim kümesini ezberler. Gerçek etikette test doğruluğu yüksek, rastgele etikette şans düzeyindedir. Sayılar kodun 3. bölümünün 5 tohum ortalamasıdır. Görüntü kutuları temsilîdir; tırnak içindeki rakamlar örnek etiketlerdir.*

Üçüncü sezgi: **küçük kopya, ana sonucun dayandığı oranı korumalıdır.** CIFAR10'u bu makinede 15 dakikada beş tohumla koşturamazsın. Ama ana sonucun dayanağı "parametre sayısı örnek sayısından çok büyük" oranıdır. Digits (1347 eğitim görüntüsü, 8×8) ile aynı MLP 1×512 bu oranı korur: örnek başına 28,5 parametre; makalede 24,2 (Bölüm 4'te türetilir). Oran korunursa sonuç taşınabilir; korunmazsa küçük kopya başka bir soruyu cevaplar.

### Yöntemin adım adım yapısı ve ölçütleri

Bu derste kuramsal bir teorem yoktur. Yerine projenin adımları ve her adımın ölçütü vardır. Ölçütlerin formülleri burada türetilir. İstatistik testlerinin türetmesi Ders 9.2, Konu 4'tedir; burada yalnız kullanılan biçimleri ve iki yeni hesap (başlangıç kaybı açılımı, Wilcoxon'un en küçük p değeri) türetilir.

#### 1. Proje adımları

1. **Plan seçimi.** Ders 9.1, Konu 4'teki üç planı bütçe ölçütüyle karşılaştır (Bölüm 2). Bir tanesini seç.
2. **Hedef sayı.** Ana sonucu altı alanlı tek bir sayı olarak yaz (Bölüm 3).
3. **Ölçek eşleştirme.** Küçük kopya kuruluyorsa sonucun dayandığı oranı koru (Bölüm 4).
4. **Değerlendirme doğrulaması.** Değerlendirme kodunu eğitimden önce bağımsız bir uygulamayla sına (Bölüm 5).
5. **Hata ayıklama.** Başlangıç kaybı (Bölüm 6), tek batch ezberleme, makaledeki ayarın yorumu (Bölüm 8). Her bulguyu günlüğe yaz.
6. **Eğitim.** Sıfırdan ya da resmî kodla; en az 3 tohum. Bu derste sıfırdan, 5 tohum.
7. **Ölçüler.** Hedefin yüzdesi, ortalama ± güven aralığı, GPU saati (Bölüm 9).
8. **Ablation.** Makalenin ana bileşenlerinden en az ikisini çıkar; eşli testle karşılaştır (Bölüm 10).
9. **Sapma listesi ve yazı.** Sapmanın olası nedenlerini yaz (Bölüm 11); günlükten üç bulgu seç; Medium taslağını kur.

#### 2. Plan seçimi

Ders 9.1, Konu 4'teki üç plan şunlardı. Bütçeler o dersin hesabıdır (*v* varsayımlarıyla). Ders 9.1, Konu 4 bir üst sınır koymaz; bu proje için sınırı burada koyarız: **proje bütçesi 20 GPU saati** (RTX 5070 Ti ile bir hafta sonu).

![Tablo](gorsel/k5-tab-01.png)

**Karar kuralı.** Üç koşul: (a) değerlendirme 1 GPU saatinden kısa; (b) ana sonucu üreten tek koşu ≤ 20 GPU saati; (c) bu koşunun 3 tekrarı ≤ 20 GPU saati. RT-DETR (b)'yi geçer (15,73 ≤ 20), (c)'de kalır: 3×15,73 = 47,2 > 20. ConvNeXt (b)'de kalır: 250 > 20. OC-SORT üçünü de geçer: tespit bir kez üretilir (0,29), izleyici CPU'da çalışır; 3 tekrar da 0,29 GPU saatidir.

**Seçilen plan nasıl yürütülür?** OC-SORT planı DanceTrack videolarını ve YOLOX ağırlığını ister. İkisi de bu makinede yoktur; bu ders indirme yapmaz. Bu yüzden plan iki parçada yürütülür:

- **OC-SORT küçük kopyası (ikinci betik, `0009_ocsort_kopya.py`).** İzleyici sıfırdan yazılır; DanceTrack'in iki özelliğini (benzer görünüşlü kişiler, doğrusal olmayan hareket ve sık örtüşme) taklit eden yapay dizilerde koşar. HOTA kodu elle hesaplanan durumlarla doğrulanır; belirlenimcilik 3 koşuyla sınanır; ORU, OCM ve OCR çıkarılır. Sınanan şey Tablo 5'teki bileşen etkilerinin yönüdür; mutlak HOTA veri farklı olduğu için karşılaştırılamaz.
- **Zhang ve ark. küçük kopyası (ana betik, `0009_rastgele_etiket.py`).** OC-SORT'ta eğitim yoktur. Müfredatın eğitim, tohum ve ezberleme adımlarını göstermek için ikinci bir küçük sonuç seçilir: Zhang ve ark. (ICLR 2017), Tablo 1, MLP 1×512 rastgele etiket satırı. Bu makaleyi Aşama 1, Ders 0013'te okudun. Dokuz adım ayrıntılı olarak bu sonuç üzerinde gösterilir.

Gerçek DanceTrack-val ile tam koşu "Kendin yap" 2'dedir. Aşağıdaki tablo her adımın üç yerdeki karşılığını verir.

![Tablo](gorsel/k5-tab-02.png)

#### 3. Ana sonucun tek sayı olarak tanımı

Hedef sayı altı alanla yazılır: *S* = (makale, tablo, satır, veri ve küme, ölçüt, değer). Bir alan eksikse sayı sınanamaz. Örnek: ConvNeXt-T için Tablo 1'de 82,1, Tablo 10'da 81,97 yazar (Ders 9.1, Konu 4, Hata 3). Tablo alanı olmadan hangisinin hedef olduğu belli olmaz.

> **Bu dersin hedef sayısı.** Makale: Zhang ve ark., arXiv 1611.03530. Tablo: 1 (s. 6). Satır: MLP 1×512, "fitting random labels", rastgele kırpma yok, ağırlık sönümü yok. Veri ve küme: CIFAR10 eğitim kümesi (50 000 görüntü), rastgele etiketli. Ölçüt: eğitim top-1 doğruluğu (%). Değer: **99,34**. Yan sayı: aynı satırda test doğruluğu 10,61; şans düzeyi 100/*C* = 10.

Hedefin yüzdesi (Ders 9.2, Konu 2): ölçülen ortalama *μ̂*, hedef *μ*\* ise

![Formül: R = 100 \cdot \frac{\hat\mu}{\mu^\ast}.](gorsel/k5-form-01.png)

*R* 100'ü geçebilir. Bu durumda sonuç "hedefe ulaştı" diye yazılır; fazlası iyilik sayılmaz, sapma listesine girer.

#### 4. Ölçek eşleştirme: parametre sayısı

MLP 1×512'de iki tam bağlı katman vardır. Girdi boyutu *d*, gizli birim `h_g = 512`, sınıf *C* = 10. Parametreler: `W_1 ∈ ℝ^(d×h_g)`, `b_1 ∈ ℝ^(h_g)`, `W_2 ∈ ℝ^(h_g×C)`, `b_2 ∈ ℝ^C`. Toplam:

![Formül: P(d) = d\,h_g + h_g + h_g\,C + C = h_g\,(d + 1) + C\,(h_g + 1).](gorsel/k5-form-02.png)

![Türetme kartı: 4. Ölçek eşleştirme: parametre sayısı](gorsel/k5-tur-01.png)

*Türetme kartı: Ölçek eşleştirme: parametre sayısı (adımlar numaralı).*

#### 5. Değerlendirme kodunun doğrulanması

Değerlendirme ölçütü yüzde doğruluktur:

![Formül: \mathrm{acc} = \frac{100}{N} \sum_{i=1}^{N} \mathbb{1}\!\left[\arg\max_k z_k(x_i) = y_i\right].](gorsel/k5-form-03.png)

Ders 9.2, Konu 2'nin kuralı: değerlendirme kodu resmî ağırlıkla sınanır; resmî ağırlık makaledeki sayıyı vermelidir. Zhang ve ark. ağırlık yayımlamaz. Yerine bağımsız bir uygulama kullanılır: scikit-learn'ün `MLPClassifier` sınıfı aynı mimariyle eğitilir. Onun ağırlıkları bizim `ileri` fonksiyonumuza yüklenir. Ölçüt: 450 test tahmininin hepsi aynı olmalı; doğruluk sklearn'ün `score` ve `accuracy_score` sonuçlarıyla aynı olmalı; softmax olasılıklarının en büyük farkı 10⁻⁹'dan küçük olmalı. Varsayım: sklearn'ün ağırlık düzeni *xW* + *b* biçimindedir (`coefs_` şekli `d×h_g`). Kod bu varsayımı olasılık farkıyla dolaylı olarak sınar.

**Sınır.** Bu sınama Ders 9.2, Konu 2'deki kapının yerini tutmaz. Ders 9.2, Konu 2'nin kapısı "resmî ağırlık makaledeki sayıyı verir" der. Buradaki sınama yalnız uygulama tutarlılığını gösterir: ileri geçiş ve `argmax` sklearn ile aynıdır. Makaledeki sayıya karşı değerlendirme kapısı bu projede uygulanamaz (resmî ağırlık yok). Bu sınır rapora ve sapma listesine yazılır.

#### 6. Başlangıç kaybının açılımı

Aşama 3, Ders 0026: logitler küçükken başlangıç kaybı ln *C* olur. Logitler küçük değilse kayıp nedir? Bunu türetiriz; çünkü bu projede ilk kayıp ln 10'dan büyük çıkar ve günlükte açıklanması gerekir.

![Türetme kartı: 6. Başlangıç kaybının açılımı](gorsel/k5-tur-02.png)

*Türetme kartı: Başlangıç kaybının açılımı (adımlar numaralı).*

**Varsayım.** |*u*ₖ| küçüktür; yüksek dereceden terimler ihmal edilir. ortalama *σ**z*² büyüdükçe açılımın hatası büyür. Kod bunu sınar: son katmanı 1, 0,1 ve 0,01 ile çarpar. 0,1 ölçeğinde açılım ile ölçüm 10⁻³'ten yakın olmalı; 0,01 ölçeğinde *L*₀ ln 10'a 0,01'den yakın olmalı.

**ortalama *σ**z*² neden 1 civarında?** He ilklendirmesi (Aşama 3, Ders 0015) gizli birimin ikinci momentini yaklaşık *E*[*x*²] düzeyinde tutar. Görüntü başına beyazlatma *E*[*x*²] ≈ 1 yapar. Son katman `1/√(h_g)` ölçekli olunca her logitin varyansı yaklaşık 1 olur. Bu kaba bir beklentidir; kod gerçek ortalama *σ**z*²'yi ölçer (çıktıda `σ²`; *δ* çıktıda `δ`).

#### 7. Etiket bozma

Zhang ve ark. (Bölüm 2.1): her etiket bağımsız olarak *p* olasılıkla düzgün dağılımlı rastgele bir sınıfla değiştirilir. Rastgele sınıf eski sınıfa eşit çıkabilir. Etiketin gerçekten değişme olasılığı:

![Formül: P(\text{değişir}) = P(\text{seçilir}) \cdot P(\text{yeni} \neq \text{eski} \mid \text{seçilir}) = p \cdot \frac{C - 1}{C}.](gorsel/k5-form-04.png)

Adımlar: seçilme olayı Bernoulli(*p*); seçilirse yeni sınıf *C* sınıftan düzgün çekilir ve eski sınıfa eşit olma olasılığı 1/*C*'dir; iki çekiliş bağımsızdır, olasılıklar çarpılır. *p* = 1 ve *C* = 10 için etiketlerin %90'ı değişir.

**Rastgele etikette beklenen test doğruluğu.** Test etiketleri temizdir. *p* = 1'de eğitim etiketi görüntüden bağımsızdır. Eğitilmiş tek bir modelde *ŷ* test görüntüsünün belirlenimci bir fonksiyonudur; bağımsızlık orada yoktur. Ama rastgele etiket çekilişi üzerinden beklenen değer alınınca *ŷ*, *y*'den bağımsızdır: *P*(*ŷ* = *y*) = Σₖ *P*(*ŷ* = *k*) *P*(*y* = *k*). Sınıflar dengeliyse *P*(*y* = *k*) = 1/*C* ve toplam (1/*C*) Σₖ *P*(*ŷ* = *k*) = 1/*C* olur. Beklenen test doğruluğu %10, test hatası %90'dır. Tek bir modelde sapma olabilir: tohum 4'te test doğruluğu %12,89 çıkar. Makale de *p* → 1'de genelleme hatasının %90'a yaklaştığını yazar (Bölüm 2.1, s. 5).

#### 8. Öğrenme oranı çizelgesinin aktarımı

Ek A: MLP için başlangıç öğrenme oranı 0,01, momentum 0,9, her epoch'ta 0,95 çarpanı. Çizelge

![Formül: \eta_t = \eta_0\, \gamma^{t/S}, \qquad \eta_0 = 0{,}01,\; \gamma = 0{,}95,](gorsel/k5-form-05.png)

biçimindedir; *t* adım sayısı, *S* bir epoch'taki adım sayısıdır. Bir sorun var: epoch veri boyutuna bağlıdır. CIFAR10'da *S* = ⌈50 000/*B*⌉. Makale batch boyutunu *B* vermez; bu bir gizli ayrıntıdır (Ders 9.2, Konu 2). Varsayım: *B* = 128, `S_ref = ⌈390,6⌉ = 391`. Digits'te *B* = 32 ile *S* = ⌈1347/32⌉ = 43.

![Türetme kartı: 8. Öğrenme oranı çizelgesinin aktarımı](gorsel/k5-tur-03.png)

*Türetme kartı: Öğrenme oranı çizelgesinin aktarımı (adımlar numaralı).*

Hangisi doğru aktarımdır? Makale "epoch" der, ama sonucun dayandığı şey ağın aldığı toplam güncelleme miktarıdır. Kod iki aktarımı da koşar ve günlüğe yazar (Kayıt 5). Ders, adım başına aktarımı kullanır ve bu kararı sapma listesine yazar.

![İki öğrenme oranı çizelgesinin karşılaştırması](gorsel/k5-sek-03.png)

*Şekil 3. Ek A'daki "epoch başına 0,95" çizelgesinin iki aktarımı. Kesintisiz mavi: adım başına aktarım; CIFAR10'un varsayılan 391 adımlık epoch'una göre. Turuncu: harfiyen aktarım; digits'in 43 adımlık epoch'unda öğrenme oranı 1000. adımda 0,0030'dur (adım başına aktarımın son değeri kadar); yaklaşık 1930. adımda başlangıç değerinin %10'unun, 3860. adımda %1'inin altına iner. Eğriler `η_t = 0,01·0,95^(t/S)` formülünden 215 adım aralıkla hesaplandı.*

#### 9. Ölçüler

- **Hedefin yüzdesi.** *R* = 100 *μ̂*/*μ*\* (Bölüm 3).
- **Tohumlar üzerinde güven aralığı.** `μ̂ ± t_(0,975;n−1)s/√n`; *μ̂* tohum sonuçlarının ortalaması, *s* örneklem standart sapması (*n* − 1 ile). Türetme ve varsayımlar Ders 9.2, Konu 4'tedir: tohum sonuçları bağımsız ve yaklaşık normal. Kod Ders 9.2, Konu 4'ün `t_araligi` fonksiyonunu kullanır.
- **Test örnekleri üzerinde bootstrap güven aralığı.** Tek modelin 450 test tahmini yerine koyarak 10 000 kez yeniden örneklenir; doğrulukların %2,5 ve %97,5 yüzdelikleri alınır (Ders 9.2, Konu 4). Bu aralık yalnız test kümesinin sonluluğundan gelen belirsizliği ölçer; tohum belirsizliğini ölçmez.
- **GPU saati.** Ders 9.1, Konu 4'teki *H* bu kez ölçülür: `H = Σ_(koşu) süre/3600`. Bu projede GPU kullanılmaz; GPU saati 0'dır. Yerine iki süre raporlanır: süreç CPU süresi (`time.process_time`) ve duvar saati (`time.perf_counter`, sklearn ve çizim dahil). Tek iş parçacığında ikisi birbirine yakındır.
- **Uyum süresi.** Zhang ve ark. Şekil 1b "time to overfit" çizer ama eşik vermez. Tanımımız: `e*(p) = min{e: acc_(eğitim) (e) ≥ 99}`; göreli süre *e*\*(*p*)/*e*\*(0). Eşik 99 bizim seçimimizdir; sapma listesine girer.

#### 10. Ablation tasarımı ve eşli karşılaştırma

Zhang ve ark.'nın ana sonucu iki iddia taşır: (i) ağın etkin kapasitesi rastgele etiketi ezberlemeye yeter (Bölüm 2); (ii) açık düzenlileştirme genelleme için ne gerekli ne de tek başına yeterlidir (Bölüm 3, Tablo 1). Her iddia için bir ablation tablosu kurulur. Tek değişken kuralı (Ders 9.2, Konu 3): her satırda temel çizgiden yalnız bir öğe değişir.

- **Ablation A (iddia i), ölçüt: rastgele etikette eğitim doğruluğu.** Temel: MLP 1×512, sabit rastgele etiket. Çıkarılan bileşenler: gizli katman (doğrusal softmax kalır), genişlik (512 → 16), etiket tutarlılığı (her epoch yeni rastgele etiket). Eklenen: ağırlık sönümü *λ* = 5·10⁻⁴ (Ek E, Tablo 4'ün karşılığı; makale katsayıyı vermez, değer varsayımdır).
- **Ablation B (iddia ii), ölçüt: gerçek etikette test doğruluğu.** Temel: artırma ve ağırlık sönümü açık. Çıkarılan: artırma (±1 piksel kaydırma, rastgele kırpmanın 8×8 karşılığı), ağırlık sönümü, ikisi birden. "İkisi birden" satırı Tablo 1'in "no / no" satırıdır. Makale MLP'de rastgele kırpma kullanmaz: Tablo 1'de MLP 1×512 için yalnız ağırlık sönümü açık/kapalı satırları vardır (50,39 ve 50,51). Bu yüzden temel satırın ve artırma satırının makalede karşılığı yoktur; artırma bu kopyanın ekidir. Makaleyle karşılaştırılabilen satır yalnız ağırlık sönümüdür.

**Eşli fark.** Aynı tohum aynı etiketi, aynı test kümesini ve aynı batch sırasını verir. Artırmanın rastgeleliği ayrı bir akıştan gelir; bu yüzden artırmayı açmak batch sırasını değiştirmez. Bu yüzden koşullar tohum tohum eşlenir: *d*ⱼ = *a*ⱼ − *b*ⱼ, *j* = 1, …, *n*. Eşli t istatistiği (Ders 9.2, Konu 4):

![Formül: t = \frac{\bar d}{s_d / \sqrt n}, \qquad \text{serbestlik derecesi } n - 1.](gorsel/k5-form-06.png)

**Wilcoxon'un 5 tohumla verebileceği en küçük p.** Wilcoxon işaretli sıra testinde sıfır hipotezi altında her farkın işareti bağımsızdır ve + ya da − olasılığı 1/2'dir (Ders 9.2, Konu 4). *n* = 5 farkta 2⁵ = 32 eşit olasılıklı işaret düzeni vardır. En uç düzen "beşi de aynı işaret"tir; tek yönde olasılığı 1/32'dir. İki yanlı test iki ucu sayar: *p*ₘᵢₙ = 2/32 = 0,0625. Sonuç: 5 tohumla Wilcoxon hiçbir zaman *p* < 0,05 veremez. Bu testin raporda yeri vardır, ama karar eşli t ve etki büyüklüğüyle verilir.

**Çoklu karşılaştırma.** Her tabloda temel çizgiye karşı *m* = 3 ya da *m* = 4 karşılaştırma vardır. p değerleri Holm ile düzeltilir. Karar kuralı: Holm düzeltmeli eşli t p değeri < 0,05 ve farkın %95 güven aralığı sıfırı içermiyor.

#### 11. Sapmanın olası nedenleri: kontrol listesi

Ders 9.2, Konu 2'nin üç sık kaynağı (değerlendirme protokolü, gizli ayrıntı, kütüphane sürümü) bu projeye uyarlanır. Listenin dolu hâli kod bölümünün sonundadır.

1. Veri: küme, boyut, ön işleme farkı.
2. Gizli ayrıntı: makalenin vermediği ayarlar (batch, ilklendirme, katsayılar, epoch sayısı).
3. Ayar yorumu: makaledeki birimin (epoch, adım) aktarımı.
4. Ölçüm tanımı: ölçüt nasıl hesaplanıyor (son epoch mu, koşan ortalama mı; eşik ne).
5. Yazılım ve donanım: çerçeve, sayı duyarlığı (float32), iş parçacığı sayısı.

### Elle örnek

Sayılar kodun gerçek çıktısından alınır; ara sonuçların hepsi elle hesaplanır. Kod aynı sonuçları verir (kod bölümündeki çıktı).

#### 1. Hedefin yüzdesi

Beş tohumun eğitim doğrulukları: 100,00; 100,00; 100,00; 100,00; 99,93. Toplam 499,93; ortalama *μ̂* = 99,986. Hedef *μ*\* = 99,34. *R* = 100·99,986/99,34 = 100,65. Hedefe ulaşıldı. Kod çıktısı: "hedefin %100.65'i". Fazla 0,65 puan iyilik sayılmaz; sapma listesine girer.

#### 2. Test doğruluğunun t güven aralığı

Test kümesi 450 görüntüdür; her doğruluk 100·*k*/450 biçimindedir. Beş tohumda doğru tahmin sayıları: *k* = 38, 41, 42, 43, 58 (yani 8,44; 9,11; 9,33; 9,56; 12,89).

![Türetme kartı: 2. Test doğruluğunun t güven aralığı](gorsel/k5-tur-04.png)

*Türetme kartı: Test doğruluğunun t güven aralığı (adımlar numaralı).*

#### 3. Etiket bozma oranı

*p* = 0,4, *C* = 10: *P*(değişir) = 0,4·9/10 = 0,36, yani %36. Kod 3 tohumda ortalama %35,56 sayar (1347 etiket, örnekleme dalgalanması). *p* = 1: beklenen %90; kod %90,74 sayar.

#### 4. Eşli t: "ikisi de çıkarıldı" satırı (Ablation B)

Doğru tahmin sayıları (450 üzerinden). Temel (artırma + ağırlık sönümü): 446, 444, 446, 445, 444. İkisi de kapalı: 442, 440, 441, 439, 441.

![Türetme kartı: 4. Eşli t: "ikisi de çıkarıldı" satırı (Ablation B)](gorsel/k5-tur-05.png)

*Türetme kartı: Eşli t: "ikisi de çıkarıldı" satırı (Ablation B) (adımlar numaralı).*

Aynı yoldan "artırma çıkarıldı" satırı (442, 441, 441, 439, 441): farklar −4, −3, −5, −6, −3; *d̄* = −4,2; sapma kareleri toplamı 6,8; `s_d = 1,3038`; *t* = −7,203; p = 0,00197. Kod: "0.0020". "Ağırlık sönümü çıkarıldı" satırı (446, 444, 446, 445, 442): farklar 0, 0, 0, 0, −2; *d̄* = −0,4; sapma kareleri toplamı 4·0,16 + 2,56 = 3,2; `s_d = √(0,8) = 0,8944`; *t* = −0,4/(0,8944/2,2361) = −1,000; p = 0,374. Kod: "0.3739". Wilcoxon sıfır farkları atar; tek fark kalır; 2¹ = 2 işaret düzeninin ikisi de en az o kadar uçtur: p = 1. Kod: "1.0000".

#### 5. Holm düzeltmesi (Ablation B)

Ham p değerleri: artırma 0,00197; ağırlık sönümü 0,3739; ikisi 0,00099. Sıralı: 0,00099 < 0,00197 < 0,3739. *m* = 3.

![Türetme kartı: 5. Holm düzeltmesi (Ablation B)](gorsel/k5-tur-06.png)

*Türetme kartı: Holm düzeltmesi (Ablation B) (adımlar numaralı).*

Karar: artırmanın ve "ikisinin" etkisi düzeltmeden sonra da belirgindir; ağırlık sönümünün etkisi değildir. Kod: "0.0039", "0.3739", "0.0030".

#### 6. Wilcoxon ve çizelge sayıları

Ablation A ve B'de bütün tohum farkları aynı işaretli satırlarda Wilcoxon p'si 2/32 = 0,0625'tir (Bölüm 10). Kod: "0.0625" (Ders 9.2, Konu 4'ün `wilcoxon_kesin` fonksiyonu aynı değeri verir). Çizelge: `0,95^(1/391) = 0,999869`; 0,01·0,95¹⁹⁹ = 3,69·10⁻⁷; `0,01·0,95^(21,99) = 3,24·10^(−3)`. Kod, Kayıt 5: "3.69e-07", "3.24e-03".

### Kod: eğitim, değerlendirme, rapor ve ablation

İki dosya vardır. Ana dosya: `asama-9/kod/0009_rastgele_etiket.py` (Zhang ve ark. küçük kopyası; eğitim, değerlendirme, rapor, ablation). İkinci dosya: `asama-9/kod/0009_ocsort_kopya.py` (seçilen OC-SORT planının küçük kopyası; bu bölümün sonunda). İki dosya da istatistiği Ders 9.2, Konu 4'ün dosyasından (`0008_istatistik_karsilastirma.py`) alır: `t_araligi`, `esli_t`, `wilcoxon_kesin`, `holm` ve ana dosyada `bootstrap_yuzdelik`. Bu makinede Aşama 2 ortamıyla (Python 3.12, NumPy 2.5, SciPy 1.18, scikit-learn 1.9, Matplotlib 3.11) çalıştırıldı. GPU gerekmez. Tek iş parçacığıyla ana betik yaklaşık 2 dakika, ikinci betik yaklaşık 20 saniye sürer. Tohumlar sabittir; doğruluklar her koşuda aynı çıkar. Süre satırları makinenin yüküne göre değişir.

Çalıştırma: `C:/iyex/githup/ml-yol-haritasi/asama-2/.venv/Scripts/python.exe asama-9/kod/0009_rastgele_etiket.py`

```
"""Ders 0009 — Proje: bir makalenin ana sonucunu yeniden üretmek.

Makale: Zhang, Bengio, Hardt, Recht, Vinyals (ICLR 2017), arXiv 1611.03530.
Ana sonuç (Tablo 1): MLP 1x512, CIFAR10, rastgele etiket -> eğitim doğruluğu 99.34, test 10.61.
Küçük kopya: aynı MLP 1x512, sklearn digits (8x8), CPU, tek iş parçacığı.

Bölümler:
  0. Yapılandırma, tohum, veri.
  1. Model, eğitim ve değerlendirme (sıfırdan, NumPy).
  2. Hata ayıklama günlüğü: parametre sayısı, değerlendirme doğrulaması,
     başlangıç kaybı, tek batch ezberleme, öğrenme oranı çizelgesi.
  3. Ana sonuç: 5 tohum, hedefin yüzdesi, ortalama ± güven aralığı, süre.
  4. Etiket bozma taraması (Şekil 1b-1c karşılığı).
  5. Ablation A (rastgele etiket) ve ablation B (gerçek etiket); Ders 08 yardımcılarıyla eşli t,
     kesin Wilcoxon ve Holm.
  6. Şekiller ve özet.
Tohum sabit; bütün koşu birkaç dakikadan kısa sürer.
"""
import os

for _ad in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_ad, "1")        # numpy yüklenmeden önce: tek iş parçacığı

import ast
import importlib
import random
import sys
import time
import warnings
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy import stats
import matplotlib

matplotlib.use("Agg")                      # ekran yok; PNG'ye çiz
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

sys.stdout.reconfigure(encoding="utf-8")   # Windows konsolunda Türkçe harfler
CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
F32 = np.float32


# ================================================================ 0. yapılandırma
@dataclass(frozen=True)
class Ayar:
    gizli: int = 512            # MLP 1x512; 0 = gizli katman yok (doğrusal softmax)
    eta0: float = 0.01          # Zhang ve ark. Ek A: MLP için başlangıç öğrenme oranı
    beta: float = 0.9           # Ek A: momentum
    azalma: float = 0.95        # Ek A: epoch başına çarpan (CIFAR10 epoch'u)
    adim_ref: int = 391         # VARSAYIM: 50000 / 128 = 390.6 -> CIFAR10 epoch'u 391 adım
    cizelge: str = "adim"       # "adim": 0.95 her 391 adımda; "epoch": 0.95 bizim her epoch'ta
    batch: int = 32             # VARSAYIM: makale batch boyutunu vermez
    epoch: int = 200
    lam: float = 0.0            # ağırlık sönümü; Tablo 1 rastgele etiket satırı: kapalı
    artirma: bool = False       # ±1 piksel rastgele kaydırma (rastgele kırpmanın karşılığı)
    tutarli: bool = True        # rastgele etiketler bütün epoch'larda aynı mı


TAM = Ayar()
TOHUMLAR = [0, 1, 2, 3, 4]
C = 10                                       # sınıf sayısı
HEDEF_EGITIM, HEDEF_TEST = 99.34, 10.61      # Tablo 1, MLP 1x512, rastgele etiket


def tohum_sabitle(tohum, deterministik=False):
    """Aşama 3, Ders 0030'daki yardımcı: bütün rastgelelik kaynaklarını tek tohumdan kur."""
    os.environ["PYTHONHASHSEED"] = str(tohum)
    random.seed(tohum)
    np.random.seed(tohum)
    try:
        torch = importlib.import_module("torch")
    except ImportError:
        return None                          # torch yoksa burada biter (bu dosya torch kullanmaz)
    torch.manual_seed(tohum)
    torch.cuda.manual_seed_all(tohum)
    if deterministik:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":16:8")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)
    return torch


def beyazlat(x):
    """TensorFlow per_image_whitening (Ek A): her görüntüden kendi ortalamasını çıkar, düzeltilmiş std'ye böl."""
    ort = x.mean(axis=1, keepdims=True)
    std = np.maximum(x.std(axis=1, keepdims=True), 1.0 / np.sqrt(x.shape[1]))
    return ((x - ort) / std).astype(F32)


def kaydir(x_ham, rng):
    """8x8 görüntüyü sıfır dolgu ile her eksende -1, 0 ya da +1 piksel kaydır."""
    n = len(x_ham)
    img = np.pad(x_ham.reshape(n, 8, 8), ((0, 0), (1, 1), (1, 1)))
    dy, dx = rng.integers(0, 3, n), rng.integers(0, 3, n)
    sat = dy[:, None] + np.arange(8)
    sut = dx[:, None] + np.arange(8)
    return img[np.arange(n)[:, None, None], sat[:, :, None], sut[:, None, :]].reshape(n, 64)


veri = load_digits()
X_ham = veri.data / 16.0                     # piksel 0..16 -> [0, 1] (Ek A'da /255)
y_tum = veri.target
Xh_egt, Xh_tst, y_egt, y_tst = train_test_split(
    X_ham, y_tum, test_size=450, stratify=y_tum, random_state=0)   # bölme bütün tohumlarda aynı
X_egt, X_tst = beyazlat(Xh_egt), beyazlat(Xh_tst)
N, D = X_egt.shape


def etiket_boz(y, p, rng):
    """Zhang §2.1: her etiket p olasılıkla düzgün dağılımlı rastgele bir sınıfla değişir."""
    degis = rng.random(len(y)) < p
    y2 = y.copy()
    y2[degis] = rng.integers(0, C, degis.sum())
    return y2


# ================================================================ 1. model, eğitim, değerlendirme
def ilklendir(d, h, rng):
    """He (Kaiming) ilk katman, 1/sqrt(fan_in) son katman, sapmalar sıfır."""
    if h == 0:
        return {"W2": rng.normal(0, np.sqrt(1 / d), (d, C)).astype(F32), "b2": np.zeros(C, F32)}
    return {"W1": rng.normal(0, np.sqrt(2 / d), (d, h)).astype(F32), "b1": np.zeros(h, F32),
            "W2": rng.normal(0, np.sqrt(1 / h), (h, C)).astype(F32), "b2": np.zeros(C, F32)}


def ileri(P, x):
    """Logit ve geri geçiş için ara değerler."""
    if "W1" in P:
        a = x @ P["W1"] + P["b1"]
        h = np.maximum(a, 0)
    else:
        a, h = None, x
    return h @ P["W2"] + P["b2"], (x, a, h)


def kayip_ve_gradyan(P, x, y):
    """Ortalama çapraz entropi ve gradyanlar (Aşama 3, Ders 0006-0007)."""
    z, (x, a, h) = ileri(P, x)
    z = z - z.max(axis=1, keepdims=True)                  # taşmayı önle
    lse = np.log(np.exp(z).sum(axis=1))
    kayip = float(np.mean(lse - z[np.arange(len(y)), y]))
    g = np.exp(z - lse[:, None])                           # softmax olasılıkları
    g[np.arange(len(y)), y] -= 1.0
    g /= len(y)                                            # dL/dz = (p - e_y) / B
    G = {"W2": h.T @ g, "b2": g.sum(axis=0)}
    if a is not None:
        ga = (g @ P["W2"].T) * (a > 0)
        G["W1"], G["b1"] = x.T @ ga, ga.sum(axis=0)
    return kayip, G


def tahmin(P, x):
    return ileri(P, x)[0].argmax(axis=1)


def dogruluk(P, x, y):
    """Değerlendirme kodu: yüzde doğruluk = 100 * ortalama 1[argmax z = y]."""
    return 100.0 * float(np.mean(tahmin(P, x) == y))


def egit(y_etiket, ayar, tohum, x_ham=None, x=None):
    """SGD + momentum (PyTorch biçimi: v <- beta v + g; theta <- theta - eta v)."""
    tohum_sabitle(tohum)
    x_ham = Xh_egt if x_ham is None else x_ham
    x = X_egt if x is None else x
    r_model = np.random.default_rng([tohum, 1])            # ilklendirme
    r_batch = np.random.default_rng([tohum, 2])            # yalnız batch sırası
    r_etiket = np.random.default_rng([tohum, 3])           # tutarsız etiket için yeni çekiliş
    r_artirma = np.random.default_rng([tohum, 4])          # artırma: batch sırasını kaydırmaz
    P = ilklendir(x.shape[1], ayar.gizli, r_model)
    V = {k: np.zeros_like(v) for k, v in P.items()}
    adim, gecmis, y_aktif = 0, [], y_etiket
    bas = time.perf_counter()
    for e in range(ayar.epoch):
        if not ayar.tutarli:                               # HATA biçimi: her epoch yeni rastgele etiket
            y_aktif = r_etiket.integers(0, C, len(y_etiket))
        sira = r_batch.permutation(len(x))
        toplam = 0.0
        for i in range(0, len(x), ayar.batch):
            j = sira[i:i + ayar.batch]
            xb = beyazlat(kaydir(x_ham[j], r_artirma)) if ayar.artirma else x[j]
            kayip, G = kayip_ve_gradyan(P, xb, y_aktif[j])
            toplam += kayip * len(j)
            if ayar.cizelge == "adim":
                eta = ayar.eta0 * ayar.azalma ** (adim / ayar.adim_ref)
            else:
                eta = ayar.eta0 * ayar.azalma ** e
            for k in P:
                if ayar.lam > 0 and k.startswith("W"):
                    G[k] = G[k] + ayar.lam * P[k]          # L2 ağırlık sönümü yalnız ağırlıklara
                V[k] = ayar.beta * V[k] + G[k]
                P[k] = P[k] - eta * V[k]
            adim += 1
        gecmis.append((toplam / len(x), dogruluk(P, x, y_aktif)))   # (ortalama kayıp, eğitim doğruluğu)
    sure = time.perf_counter() - bas
    return {"P": P, "gecmis": gecmis, "sure": sure, "adim": adim, "y_son": y_aktif}


def uyum_epochu(gecmis, esik=99.0):
    """Eğitim doğruluğunun ilk kez eşiği geçtiği epoch (1'den sayılır); yoksa None."""
    for e, (_, acc) in enumerate(gecmis, start=1):
        if acc >= esik:
            return e
    return None


ONBELLEK = {}


def kosu(ayar, p, tohum):
    """Bir koşul + bir tohum. Etiketler tohuma bağlıdır; aynı tohum bütün koşullarda aynı etiketi alır."""
    anahtar = (ayar, p, tohum)
    if anahtar not in ONBELLEK:
        y_boz = etiket_boz(y_egt, p, np.random.default_rng([tohum, 0]))
        s = egit(y_boz, ayar, tohum)
        s["egitim"] = s["gecmis"][-1][1]                   # son epoch, eğitildiği etiketlere göre
        s["test"] = dogruluk(s["P"], X_tst, y_tst)
        s["y_boz"] = y_boz
        ONBELLEK[anahtar] = s
    return ONBELLEK[anahtar]


# ================================================================ istatistik (Ders 08 yardımcıları)
def ders08_yukle(adlar=("t_araligi", "bootstrap_yuzdelik", "esli_t", "wilcoxon_kesin", "holm")):
    """Ders 08 dosyasından yalnız importları ve istenen fonksiyonları al (dosyanın kendi deneyleri koşmaz)."""
    yol = Path(__file__).resolve().parent / "0008_istatistik_karsilastirma.py"
    agac = ast.parse(yol.read_text(encoding="utf-8"))
    govde = [d for d in agac.body if isinstance(d, (ast.Import, ast.ImportFrom))
             or (isinstance(d, ast.FunctionDef) and d.name in adlar)]
    alan = {}
    exec(compile(ast.Module(govde, type_ignores=[]), str(yol), "exec"), alan)
    return [alan[ad] for ad in adlar]


t_araligi, bootstrap_yuzdelik, esli_t, wilcoxon_kesin, holm = ders08_yukle()


def ort_ga(x):
    """t_araligi'ndan ortalama ve %95 GA yarı genişliği: t_{0.975; n-1} * s / sqrt(n)."""
    ort, _, se, tk, _ = t_araligi(x)
    return ort, tk * se


def esli_p(kosul, temel):
    """Ders 08 esli_t (d = kosul - temel). Bütün farklar eşitse s_d = 0 olur, t tanımsızdır: p elle verilir."""
    d = np.asarray(kosul, float) - np.asarray(temel, float)
    if np.all(d == d[0]):
        return 1.0 if d[0] == 0 else 0.0
    return float(esli_t(temel, kosul)[1])


def ozet(degerler):
    m, y = ort_ga(degerler)
    return f"{m:6.2f} ± {y:5.2f}"


def md_tablo(basliklar, satirlar):
    cizgi = "| " + " | ".join(basliklar) + " |"
    ayrac = "|" + "|".join("---" for _ in basliklar) + "|"
    return "\n".join([cizgi, ayrac] + ["| " + " | ".join(str(h) for h in s) + " |" for s in satirlar])


def baslik(metin):
    print(f"\n=== {metin} ===")


BASLANGIC = time.perf_counter()
BASLANGIC_CPU = time.process_time()
print(f"veri: eğitim {N} x {D}, test {len(X_tst)}; sınıf {C}; tohumlar {TOHUMLAR}")
print(f"ayar: {TAM}")

# ================================================================ 2. hata ayıklama günlüğü
baslik("2. Hata ayıklama günlüğü")
gunluk = []


def gunluge_yaz(belirti, hipotez, deney, sonuc, gecti):
    gunluk.append((belirti, hipotez, deney, sonuc, "GEÇTİ" if gecti else "KALDI"))
    print(f"[{len(gunluk)}] {belirti}\n    hipotez: {hipotez}\n    deney  : {deney}\n"
          f"    sonuç  : {sonuc} -> {'GEÇTİ' if gecti else 'KALDI'}")


def param_sayisi(d, h, c):
    return d * h + h + h * c + c


ps_cifar = param_sayisi(28 * 28 * 3, 512, C)
ps_digits = param_sayisi(D, 512, C)
gunluge_yaz("Tablo 1'de MLP 1x512 için 1,209,866 parametre yazıyor; bizim mimari aynı mı?",
            "28x28x3 girdi, 512 gizli, 10 çıktı, sapmalı iki tam bağlı katman",
            "d*h + h + h*C + C formülü",
            f"CIFAR10 girdisiyle {ps_cifar:,d} (tablo 1,209,866); digits ile {ps_digits:,d}; "
            f"örnek başına parametre CIFAR10 {ps_cifar / 50000:.1f}, digits {ps_digits / N:.1f}",
            ps_cifar == 1_209_866)

# Resmî ağırlık yok: bağımsız bir uygulamanın (scikit-learn) eğittiği ağırlıkları "resmî ağırlık" sayarız.
with warnings.catch_warnings():
    warnings.simplefilter("ignore", ConvergenceWarning)
    skl = MLPClassifier(hidden_layer_sizes=(512,), activation="relu", max_iter=60, random_state=0)
    skl.fit(X_egt.astype(np.float64), y_egt)
P_skl = {"W1": skl.coefs_[0], "b1": skl.intercepts_[0], "W2": skl.coefs_[1], "b2": skl.intercepts_[1]}
X_tst64 = X_tst.astype(np.float64)
bizim = dogruluk(P_skl, X_tst64, y_tst)
onlarin = 100 * skl.score(X_tst64, y_tst)
ucuncu = 100 * accuracy_score(y_tst, skl.predict(X_tst64))
farkli = int(np.sum(tahmin(P_skl, X_tst64) != skl.predict(X_tst64)))
z = ileri(P_skl, X_tst64)[0]
p_biz = np.exp(z - z.max(1, keepdims=True))
p_biz /= p_biz.sum(1, keepdims=True)
olas_fark = float(np.abs(p_biz - skl.predict_proba(X_tst64)).max())
gunluge_yaz("Değerlendirme kodumuz doğru mu? Makalenin resmî ağırlığı yok.",
            "dogruluk() bağımsız bir uygulamanın ağırlığıyla onun kendi skorunu vermeli",
            "sklearn MLPClassifier ağırlıklarını ileri() içine yükle; skor, accuracy_score, olasılık karşılaştır",
            f"bizim {bizim:.4f}, sklearn.score {onlarin:.4f}, accuracy_score {ucuncu:.4f}; "
            f"farklı tahmin {farkli}/450; olasılık farkı en çok {olas_fark:.2e}",
            farkli == 0 and bizim == onlarin == ucuncu and olas_fark < 1e-9)

y_rast0 = etiket_boz(y_egt, 1.0, np.random.default_rng([0, 0]))
P0 = ilklendir(D, 512, np.random.default_rng([0, 1]))
acilim = {}
for olcek in (1.0, 0.1, 0.01):                             # son katmanı küçült: logitler küçülür
    Pk = dict(P0, W2=P0["W2"] * olcek)
    zk = ileri(Pk, X_egt)[0]
    s2 = float(zk.var(axis=1).mean())                      # örnek içi logit varyansı σ_z² (ddof=0), ortalama
    delta = float((zk.mean(axis=1) - zk[np.arange(N), y_rast0]).mean())   # δ: ortalama (z_ort - z_y)
    Lk, _ = kayip_ve_gradyan(Pk, X_egt, y_rast0)
    acilim[olcek] = (Lk, np.log(C) + delta + s2 / 2, s2, delta)   # ikinci dereceden açılım: ln C + δ + σ²/2
satir = "; ".join(f"ölçek {k}: L0 = {L:.4f}, açılım {T:.4f} (σ² = {s2:.4f}, δ = {dl:.4f})"
                  for k, (L, T, s2, dl) in acilim.items())
L0 = acilim[1.0][0]
gunluge_yaz("Başlangıç kaybı ln 10 = 2.3026 olmalıydı; 2.82 çıktı.",
            "logitler küçük değil; kayıp yaklaşık ln C + δ + σ²/2 (σ²: örnek içi logit varyansı)",
            "son katmanı 1, 0.1, 0.01 ile ölçekle; kaybı açılımla karşılaştır",
            satir + f"; ln 10 = {np.log(C):.4f}",
            abs(acilim[0.1][0] - acilim[0.1][1]) < 1e-3 and abs(acilim[0.01][0] - np.log(C)) < 0.01)

TEK_ADIM = 200
tek = egit(y_rast0[:32], replace(TAM, epoch=TEK_ADIM), 0, x_ham=Xh_egt[:32], x=X_egt[:32])
gunluge_yaz("Eğitim döngüsü öğrenebiliyor mu?",
            "32 örneklik tek batch ezberlenebilmeli (Ders 06 sırası; eşik: kayıp < 0.01)",
            f"32 örnek, rastgele etiket, {TEK_ADIM} adım",
            f"son eğitim doğruluğu {tek['gecmis'][-1][1]:.1f}%, son kayıp {tek['gecmis'][-1][0]:.4f}",
            tek["gecmis"][-1][1] == 100.0 and tek["gecmis"][-1][0] < 0.01)

ep = egit(y_rast0, replace(TAM, cizelge="epoch"), 0)
ad = kosu(TAM, 1.0, 0)
eta_son_epoch = TAM.eta0 * TAM.azalma ** (TAM.epoch - 1)
eta_son_adim = TAM.eta0 * TAM.azalma ** ((ad["adim"] - 1) / TAM.adim_ref)
gunluge_yaz("Makaledeki çizelge harfiyen (0.95 her epoch'ta) uygulanınca rastgele etiket ezberlenmiyor.",
            "digits epoch'u 43 adım, CIFAR10 epoch'u 391 adım; 0.95/epoch bizde öğrenme oranını ~9 kat hızlı söndürür",
            "aynı tohum: 0.95 her epoch'ta ile 0.95 her 391 adımda",
            f"epoch çizelgesi: eğitim {ep['gecmis'][-1][1]:.2f}% (son eta {eta_son_epoch:.2e}); "
            f"adım çizelgesi: eğitim {ad['egitim']:.2f}% (son eta {eta_son_adim:.2e})",
            ad["egitim"] > ep["gecmis"][-1][1] + 20)

# ================================================================ 3. ana sonuç
baslik("3. Ana sonuç: MLP 1x512, rastgele etiket (p = 1), 5 tohum")
ana = [kosu(TAM, 1.0, t) for t in TOHUMLAR]
egt = [s["egitim"] for s in ana]
tst = [s["test"] for s in ana]
for t, s in zip(TOHUMLAR, ana):
    degisen = 100 * np.mean(s["y_boz"] != y_egt)
    print(f"tohum {t}: eğitim {s['egitim']:6.2f}%  test {s['test']:6.2f}%  "
          f"uyum epoch'u {uyum_epochu(s['gecmis'])}  süre {s['sure']:.1f} s  (değişen etiket {degisen:.1f}%)")
m_egt, y_egt_ga = ort_ga(egt)
m_tst, y_tst_ga = ort_ga(tst)
print(f"eğitim doğruluğu: {m_egt:.2f} ± {y_egt_ga:.2f} (t, %95, n=5); hedef {HEDEF_EGITIM} "
      f"-> hedefin %{100 * m_egt / HEDEF_EGITIM:.2f}'i")
print(f"test doğruluğu  : {m_tst:.2f} ± {y_tst_ga:.2f} (t, %95, n=5); aralık "
      f"[{m_tst - y_tst_ga:.2f}, {m_tst + y_tst_ga:.2f}]; şans düzeyi {100 / C:.2f}; makale {HEDEF_TEST}")
dogru0 = tahmin(ana[0]["P"], X_tst) == y_tst
(alt, ust), _ = bootstrap_yuzdelik(lambda idx: 100 * dogru0[idx].mean(), len(dogru0), 10_000,
                                    np.random.default_rng(9))
print(f"tohum 0 test doğruluğu {100 * dogru0.mean():.2f}; bootstrap %95 GA (450 örnek, B=10000): [{alt:.2f}, {ust:.2f}]")

baslik("3b. Kontrol: gerçek etiket (p = 0), aynı ayar")
gercek = [kosu(TAM, 0.0, t) for t in TOHUMLAR]
print(f"eğitim {ozet([s['egitim'] for s in gercek])}   test {ozet([s['test'] for s in gercek])}   "
      f"uyum epoch'ları {[uyum_epochu(s['gecmis']) for s in gercek]}")
print(f"genelleme açığı: gerçek {np.mean([s['egitim'] - s['test'] for s in gercek]):.2f} puan, "
      f"rastgele {np.mean([s['egitim'] - s['test'] for s in ana]):.2f} puan")

# ================================================================ 4. bozulma taraması
baslik("4. Etiket bozma taraması (Şekil 1b ve 1c karşılığı), 3 tohum")
P_LISTE = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
tarama = {}
for p in P_LISTE:
    ss = [kosu(TAM, p, t) for t in TOHUMLAR[:3]]
    tarama[p] = ss
uyum0 = np.mean([uyum_epochu(s["gecmis"]) for s in tarama[0.0]])
print(" p    değişen%  beklenen%  eğitim%   test hatası%   uyum epoch'u  göreli süre")
onceki = -1.0
monoton = True
for p, ss in tarama.items():
    degisen = np.mean([100 * np.mean(s["y_boz"] != y_egt) for s in ss])
    hata = np.mean([100 - s["test"] for s in ss])
    uy = np.mean([uyum_epochu(s["gecmis"]) for s in ss])
    monoton &= hata > onceki
    onceki = hata
    print(f"{p:3.1f}   {degisen:7.2f}   {100 * p * (C - 1) / C:7.2f}   {np.mean([s['egitim'] for s in ss]):6.2f}"
          f"   {hata:9.2f}      {uy:8.1f}      {uy / uyum0:6.2f}")
print(f"test hatası p ile kesin artıyor mu: {monoton}")

def ablation_tablosu(sonuc, olcut):
    adlar = list(sonuc)
    temel = sonuc[adlar[0]]
    pler, wler, dler = [], [], []
    for ad_ in adlar[1:]:
        d = np.asarray(sonuc[ad_]) - np.asarray(temel)
        pler.append(esli_p(sonuc[ad_], temel))
        wler.append(wilcoxon_kesin(d)[3])                  # Ders 08: kesin p; bütün farklar sıfırsa 1
        dler.append(d)
    ph = holm(pler)[0]
    satirlar = [[adlar[0], ozet(temel), "—", "—", "—", "—", len(temel)]]
    for i, ad_ in enumerate(adlar[1:]):
        m, y = ort_ga(dler[i])
        satirlar.append([ad_, ozet(sonuc[ad_]), f"{m:+.2f} ± {y:.2f}", f"{pler[i]:.4f}",
                         f"{ph[i]:.4f}", f"{wler[i]:.4f}", len(temel)])
    print(md_tablo(["koşul", f"{olcut} (ort ± GA)", "fark (ort ± GA)", "p eşli t", "p Holm",
                    "p Wilcoxon", "tohum"], satirlar))
    return ph


# ================================================================ 5. ablation
baslik("5a. Ablation A: rastgele etiket, eğitim doğruluğu (ana bileşenler çıkarılır)")
kosullar_a = [
    ("tam: MLP 1x512, sabit etiket", TAM),
    ("- gizli katman (doğrusal)", replace(TAM, gizli=0)),
    ("- genişlik (512 -> 16)", replace(TAM, gizli=16)),
    ("- etiket tutarlılığı", replace(TAM, tutarli=False)),
    ("+ ağırlık sönümü 5e-4", replace(TAM, lam=5e-4)),
]
sonuc_a = {ad_: [kosu(a, 1.0, t)["egitim"] for t in TOHUMLAR] for ad_, a in kosullar_a}
ph_a = ablation_tablosu(sonuc_a, "eğitim %")
for ad_, d in sonuc_a.items():
    print(f"{ad_:30s} tohumlar: {[round(v, 2) for v in d]}")
baslik("5b. Ablation B: gerçek etiket, test doğruluğu (açık düzenlileştirme çıkarılır)")
REG = replace(TAM, lam=5e-4, artirma=True)
kosullar_b = [
    ("tam: artırma + ağırlık sönümü", REG),
    ("- artırma", replace(REG, artirma=False)),
    ("- ağırlık sönümü", replace(REG, lam=0.0)),
    ("- ikisi de (Tablo 1 'no/no')", TAM),
]
sonuc_b = {ad_: [kosu(a, 0.0, t)["test"] for t in TOHUMLAR] for ad_, a in kosullar_b}
ph_b = ablation_tablosu(sonuc_b, "test %")
for ad_, d in sonuc_b.items():
    print(f"{ad_:30s} tohumlar: {[round(v, 2) for v in d]}")
print("Wilcoxon, n=5, iki yanlı en küçük p:", 2 / 2 ** 5, "| wilcoxon_kesin, beş fark aynı işaretli:",
      wilcoxon_kesin([-1.0, -2.0, -3.0, -4.0, -5.0])[3])

# ================================================================ 6. şekiller ve özet
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
renk = plt.cm.viridis(np.linspace(0, 0.9, len(P_LISTE)))
for k, p in enumerate(P_LISTE):
    g = np.array(tarama[p][0]["gecmis"])
    ax[0].plot(np.arange(1, len(g) + 1) * ana[0]["adim"] / TAM.epoch / 1000, g[:, 0], color=renk[k],
               label=f"p = {p:.1f}")
ax[0].set_xlabel("bin adım")
ax[0].set_ylabel("eğitim kaybı (ortalama)")
ax[0].set_title("(a) öğrenme eğrileri, tohum 0")
ax[0].legend(fontsize=8)
uy = [np.mean([uyum_epochu(s["gecmis"]) for s in tarama[p]]) / uyum0 for p in P_LISTE]
ax[1].plot(P_LISTE, uy, "o-")
ax[1].set_xlabel("etiket bozma oranı p")
ax[1].set_ylabel("göreli uyum süresi (p=0'a göre)")
ax[1].set_title("(b) yakınsama yavaşlaması, 3 tohum")
hata = [np.mean([100 - s["test"] for s in tarama[p]]) for p in P_LISTE]
ax[2].plot(P_LISTE, hata, "o-", label="ölçülen")
ax[2].axhline(100 * (1 - 1 / C), ls="--", color="gray", label="şans: 90")
ax[2].set_xlabel("etiket bozma oranı p")
ax[2].set_ylabel("test hatası (%)")
ax[2].set_title("(c) genelleme hatası, 3 tohum")
ax[2].legend(fontsize=8)
fig.tight_layout()
fig.savefig(CIKTI / "0009_bozulma.png", dpi=120)
plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
for eks, sonuc, etik in ((ax[0], sonuc_a, "eğitim doğruluğu (%), rastgele etiket"),
                         (ax[1], sonuc_b, "test doğruluğu (%), gerçek etiket")):
    adlar = list(sonuc)
    for i, ad_ in enumerate(adlar):
        eks.scatter(sonuc[ad_], np.full(len(sonuc[ad_]), i), s=18)
        m, y = ort_ga(sonuc[ad_])
        eks.errorbar(m, i, xerr=y, fmt="k|", capsize=4)
    eks.set_yticks(range(len(adlar)))
    eks.set_yticklabels(adlar, fontsize=8)
    eks.invert_yaxis()
    eks.set_xlabel(etik)
ax[0].set_title("Ablation A: nokta = tohum, çubuk = %95 t GA")
ax[1].set_title("Ablation B: nokta = tohum, çubuk = %95 t GA")
fig.tight_layout()
fig.savefig(CIKTI / "0009_ablation.png", dpi=120)
plt.close(fig)

baslik("6. Özet ve eşikler")
toplam_sure = time.perf_counter() - BASLANGIC
cpu_sure = time.process_time() - BASLANGIC_CPU             # süreç CPU süresi (bütün iş parçacıkları)
egitim_sure = sum(s["sure"] for s in ONBELLEK.values())
print(f"koşu sayısı (önbellekte tekil) {len(ONBELLEK)}; eğitim süresi toplamı {egitim_sure:.0f} s; "
      f"betik toplamı {toplam_sure:.0f} s")
print(f"GPU saati: 0 (yalnız CPU); CPU süresi (process_time): {cpu_sure:.0f} s = {cpu_sure / 3600:.3f} saat; "
      f"duvar saati {toplam_sure / 3600:.3f} saat")
esikler = [
    ("E1 parametre sayısı Tablo 1 ile aynı", gunluk[0][4] == "GEÇTİ"),
    ("E2 değerlendirme kodu bağımsız uygulamayla aynı (resmî ağırlık yok)", gunluk[1][4] == "GEÇTİ"),
    ("E3 başlangıç kaybı: açılım (ölçek 0.1) ve ln 10 (ölçek 0.01)", gunluk[2][4] == "GEÇTİ"),
    ("E4 tek batch ezberlendi (kayıp < 0.01)", gunluk[3][4] == "GEÇTİ"),
    (f"E5 ana sonuç: eğitim ort. >= hedefin %99'u ({0.99 * HEDEF_EGITIM:.2f})", m_egt >= 0.99 * HEDEF_EGITIM),
    ("E6 rastgele etikette test GA'sı şans düzeyini (10) içerir",
     m_tst - y_tst_ga <= 100 / C <= m_tst + y_tst_ga),
    ("E7 test hatası p ile kesin artar", monoton),
    ("E8 gerçek etikette eğitim doğruluğu 100", all(s["egitim"] == 100.0 for s in gercek)),
    ("E9 en az 3 tohum", len(TOHUMLAR) >= 3),
]
for ad_, ok in esikler:
    print(f"{ad_:70s} {'GEÇTİ' if ok else 'KALDI'}")
print("PNG: 0009_bozulma.png, 0009_ablation.png")
```

Gerçek çıktı:

```
veri: eğitim 1347 x 64, test 450; sınıf 10; tohumlar [0, 1, 2, 3, 4]
ayar: Ayar(gizli=512, eta0=0.01, beta=0.9, azalma=0.95, adim_ref=391, cizelge='adim', batch=32, epoch=200, lam=0.0, artirma=False, tutarli=True)

=== 2. Hata ayıklama günlüğü ===
[1] Tablo 1'de MLP 1x512 için 1,209,866 parametre yazıyor; bizim mimari aynı mı?
    hipotez: 28x28x3 girdi, 512 gizli, 10 çıktı, sapmalı iki tam bağlı katman
    deney  : d*h + h + h*C + C formülü
    sonuç  : CIFAR10 girdisiyle 1,209,866 (tablo 1,209,866); digits ile 38,410; örnek başına parametre CIFAR10 24.2, digits 28.5 -> GEÇTİ
[2] Değerlendirme kodumuz doğru mu? Makalenin resmî ağırlığı yok.
    hipotez: dogruluk() bağımsız bir uygulamanın ağırlığıyla onun kendi skorunu vermeli
    deney  : sklearn MLPClassifier ağırlıklarını ileri() içine yükle; skor, accuracy_score, olasılık karşılaştır
    sonuç  : bizim 98.4444, sklearn.score 98.4444, accuracy_score 98.4444; farklı tahmin 0/450; olasılık farkı en çok 0.00e+00 -> GEÇTİ
[3] Başlangıç kaybı ln 10 = 2.3026 olmalıydı; 2.82 çıktı.
    hipotez: logitler küçük değil; kayıp yaklaşık ln C + δ + σ²/2 (σ²: örnek içi logit varyansı)
    deney  : son katmanı 1, 0.1, 0.01 ile ölçekle; kaybı açılımla karşılaştır
    sonuç  : ölçek 1.0: L0 = 2.8161, açılım 2.7639 (σ² = 0.8135, δ = 0.0546); ölçek 0.1: L0 = 2.3122, açılım 2.3121 (σ² = 0.0081, δ = 0.0055); ölçek 0.01: L0 = 2.3032, açılım 2.3032 (σ² = 0.0001, δ = 0.0005); ln 10 = 2.3026 -> GEÇTİ
[4] Eğitim döngüsü öğrenebiliyor mu?
    hipotez: 32 örneklik tek batch ezberlenebilmeli (Ders 06 sırası; eşik: kayıp < 0.01)
    deney  : 32 örnek, rastgele etiket, 200 adım
    sonuç  : son eğitim doğruluğu 100.0%, son kayıp 0.0091 -> GEÇTİ
[5] Makaledeki çizelge harfiyen (0.95 her epoch'ta) uygulanınca rastgele etiket ezberlenmiyor.
    hipotez: digits epoch'u 43 adım, CIFAR10 epoch'u 391 adım; 0.95/epoch bizde öğrenme oranını ~9 kat hızlı söndürür
    deney  : aynı tohum: 0.95 her epoch'ta ile 0.95 her 391 adımda
    sonuç  : epoch çizelgesi: eğitim 68.00% (son eta 3.69e-07); adım çizelgesi: eğitim 100.00% (son eta 3.24e-03) -> GEÇTİ

=== 3. Ana sonuç: MLP 1x512, rastgele etiket (p = 1), 5 tohum ===
tohum 0: eğitim 100.00%  test   8.44%  uyum epoch'u 82  süre 2.2 s  (değişen etiket 91.0%)
tohum 1: eğitim 100.00%  test   9.11%  uyum epoch'u 84  süre 2.2 s  (değişen etiket 91.0%)
tohum 2: eğitim 100.00%  test   9.33%  uyum epoch'u 82  süre 2.3 s  (değişen etiket 90.2%)
tohum 3: eğitim 100.00%  test   9.56%  uyum epoch'u 86  süre 2.4 s  (değişen etiket 89.5%)
tohum 4: eğitim  99.93%  test  12.89%  uyum epoch'u 83  süre 2.3 s  (değişen etiket 90.3%)
eğitim doğruluğu: 99.99 ± 0.04 (t, %95, n=5); hedef 99.34 -> hedefin %100.65'i
test doğruluğu  : 9.87 ± 2.16 (t, %95, n=5); aralık [7.71, 12.03]; şans düzeyi 10.00; makale 10.61
tohum 0 test doğruluğu 8.44; bootstrap %95 GA (450 örnek, B=10000): [6.00, 11.11]

=== 3b. Kontrol: gerçek etiket (p = 0), aynı ayar ===
eğitim 100.00 ±  0.00   test  97.91 ±  0.31   uyum epoch'ları [4, 5, 5, 5, 7]
genelleme açığı: gerçek 2.09 puan, rastgele 90.12 puan

=== 4. Etiket bozma taraması (Şekil 1b ve 1c karşılığı), 3 tohum ===
 p    değişen%  beklenen%  eğitim%   test hatası%   uyum epoch'u  göreli süre
0.0      0.00      0.00   100.00        2.00           4.7        1.00
0.2     17.87     18.00   100.00       12.37          66.7       14.29
0.4     35.56     36.00   100.00       27.11          80.0       17.14
0.6     53.53     54.00   100.00       45.63          84.3       18.07
0.8     70.58     72.00   100.00       66.81          82.7       17.71
1.0     90.74     90.00   100.00       91.04          82.7       17.71
test hatası p ile kesin artıyor mu: True

=== 5a. Ablation A: rastgele etiket, eğitim doğruluğu (ana bileşenler çıkarılır) ===
| koşul | eğitim % (ort ± GA) | fark (ort ± GA) | p eşli t | p Holm | p Wilcoxon | tohum |
|---|---|---|---|---|---|---|
| tam: MLP 1x512, sabit etiket |  99.99 ±  0.04 | — | — | — | — | 5 |
| - gizli katman (doğrusal) |  23.24 ±  0.41 | -76.75 ± 0.40 | 0.0000 | 0.0000 | 0.0625 | 5 |
| - genişlik (512 -> 16) |  31.49 ±  3.89 | -68.49 ± 3.85 | 0.0000 | 0.0000 | 0.0625 | 5 |
| - etiket tutarlılığı |  10.82 ±  1.29 | -89.16 ± 1.29 | 0.0000 | 0.0000 | 0.0625 | 5 |
| + ağırlık sönümü 5e-4 |  99.96 ±  0.08 | -0.03 ± 0.05 | 0.1778 | 0.1778 | 0.5000 | 5 |
tam: MLP 1x512, sabit etiket   tohumlar: [100.0, 100.0, 100.0, 100.0, 99.93]
- gizli katman (doğrusal)      tohumlar: [22.94, 23.68, 23.46, 22.94, 23.16]
- genişlik (512 -> 16)         tohumlar: [33.18, 31.63, 30.81, 35.12, 26.73]
- etiket tutarlılığı           tohumlar: [9.35, 11.43, 12.1, 10.47, 10.76]
+ ağırlık sönümü 5e-4          tohumlar: [100.0, 100.0, 99.93, 100.0, 99.85]

=== 5b. Ablation B: gerçek etiket, test doğruluğu (açık düzenlileştirme çıkarılır) ===
| koşul | test % (ort ± GA) | fark (ort ± GA) | p eşli t | p Holm | p Wilcoxon | tohum |
|---|---|---|---|---|---|---|
| tam: artırma + ağırlık sönümü |  98.89 ±  0.28 | — | — | — | — | 5 |
| - artırma |  97.96 ±  0.30 | -0.93 ± 0.36 | 0.0020 | 0.0039 | 0.0625 | 5 |
| - ağırlık sönümü |  98.80 ±  0.46 | -0.09 ± 0.25 | 0.3739 | 0.3739 | 1.0000 | 5 |
| - ikisi de (Tablo 1 'no/no') |  97.91 ±  0.31 | -0.98 ± 0.31 | 0.0010 | 0.0030 | 0.0625 | 5 |
tam: artırma + ağırlık sönümü  tohumlar: [99.11, 98.67, 99.11, 98.89, 98.67]
- artırma                      tohumlar: [98.22, 98.0, 98.0, 97.56, 98.0]
- ağırlık sönümü               tohumlar: [99.11, 98.67, 99.11, 98.89, 98.22]
- ikisi de (Tablo 1 'no/no')   tohumlar: [98.22, 97.78, 98.0, 97.56, 98.0]
Wilcoxon, n=5, iki yanlı en küçük p: 0.0625 | wilcoxon_kesin, beş fark aynı işaretli: 0.0625

=== 6. Özet ve eşikler ===
koşu sayısı (önbellekte tekil) 57; eğitim süresi toplamı 117 s; betik toplamı 125 s
GPU saati: 0 (yalnız CPU); CPU süresi (process_time): 119 s = 0.033 saat; duvar saati 0.035 saat
E1 parametre sayısı Tablo 1 ile aynı                                   GEÇTİ
E2 değerlendirme kodu bağımsız uygulamayla aynı (resmî ağırlık yok)    GEÇTİ
E3 başlangıç kaybı: açılım (ölçek 0.1) ve ln 10 (ölçek 0.01)           GEÇTİ
E4 tek batch ezberlendi (kayıp < 0.01)                                 GEÇTİ
E5 ana sonuç: eğitim ort. >= hedefin %99'u (98.35)                     GEÇTİ
E6 rastgele etikette test GA'sı şans düzeyini (10) içerir              GEÇTİ
E7 test hatası p ile kesin artar                                       GEÇTİ
E8 gerçek etikette eğitim doğruluğu 100                                GEÇTİ
E9 en az 3 tohum                                                       GEÇTİ
PNG: 0009_bozulma.png, 0009_ablation.png
```

#### Satır satır açıklama

- **Baş kısım.** `OMP_NUM_THREADS` ve benzerleri NumPy yüklenmeden önce 1 yapılır. Küçük matrislerde tek iş parçacığı daha hızlıdır ve sonuç iş parçacığı sayısından bağımsız olur. `matplotlib.use("Agg")` ekran olmadan PNG çizer. `sys.stdout.reconfigure` Türkçe harfleri bozmaz. `F32`: ağırlıklar float32 tutulur; float64'e göre yaklaşık iki kat hızlıdır.
- **`Ayar`.** Yapılandırma tek bir donmuş (frozen) dataclass'tır. Donmuş olduğu için sözlük anahtarı olabilir; `kosu` önbelleği bunu kullanır. `replace(TAM, gizli=0)` yalnız bir alanı değiştirip yeni ayar döndürür: tek değişken kuralı kodda böyle uygulanır. Yorumlarda "VARSAYIM" yazan iki alan makalede yoktur.
- **`tohum_sabitle`.** Aşama 3, Ders 0030'daki fonksiyonun aynısıdır. Bu ortamda torch (2.15, yalnız CPU) kuruludur; fonksiyon Python, NumPy ve torch üreteçlerini kurar, ama bu dosya torch kullanmaz. Asıl rastgelelik `np.random.default_rng([tohum, akış])` ile gelir: akış 0 etiket, 1 ilklendirme, 2 batch sırası, 3 tutarsız etiket, 4 artırma. Ayrı akışlar sayesinde gizli katmanı çıkarmak ya da artırmayı açmak batch sırasını değiştirmez; eşleme bozulmaz.
- **`beyazlat`.** Ek A'daki TensorFlow `per_image_whitening`'in karşılığı: her görüntüden kendi ortalaması çıkar; kendi standart sapmasına bölünür; standart sapma 1/√(64)'ten küçükse bu alt sınır kullanılır. Görüntü başına olduğu için eğitim kümesinin istatistiği test kümesine sızmaz.
- **`kaydir`.** 8×8 görüntüyü her kenardan 1 piksel sıfırla doldurur (10×10). Her görüntü için satır ve sütun başlangıcı {0, 1, 2}'den çekilir. `sat[:, :, None]` ve `sut[:, None, :]` yayınlanınca (broadcast) her görüntünün 8×8 penceresi tek indeksleme işlemiyle kesilir.
- **Veri.** `load_digits` 1797 görüntü verir; piksel 0-16 aralığındadır, 16'ya bölünür. `train_test_split(..., stratify=y_tum, random_state=0)` sınıf oranını koruyarak 450 test görüntüsü ayırır. Bölme bütün tohumlarda aynıdır: tohum yalnız etiket, ilklendirme ve batch sırasını değiştirir.
- **`etiket_boz`.** Bölüm 7'nin tanımı: `rng.random(n) < p` seçilen etiketleri işaretler; seçilenlere `rng.integers(0, C)` ile yeni sınıf yazılır. Yeni sınıf eskisine eşit olabilir.
- **`ilklendir`, `ileri`.** İlk katman He ilklendirmesi (√(2/*d*)), son katman `√(1/h_g)`, sapmalar sıfır. Makale ilklendirmeyi vermez. `gizli == 0` doğrusal softmax modelidir. `ileri` logitlerin yanında geri geçiş için *x*, *a* (ReLU öncesi) ve *h*'yi döndürür.
- **`kayip_ve_gradyan`.** Önce her satırın en büyük logiti çıkarılır; bu *e*ᶻ'nin taşmasını önler ve sonucu değiştirmez. `lse` log-toplam-üsteldir. Kayıp `lse − z_y` ortalamasıdır. Softmax olasılığından doğru sınıfta 1 çıkarılıp *B*'ye bölünür: `∂L/∂z = (p − e_y)/B` (Aşama 3, Ders 0007). Sonra matris biçiminde geri yayılım (Aşama 3, Ders 0006): ∂*L*/∂*W*₂ = *h*ᵀ*g*, ∂*L*/∂*a* = (*gW*₂ᵀ)⊙𝟙[*a* > 0], ∂*L*/∂*W*₁ = *x*ᵀ*g*ₐ.
- **`dogruluk`.** Bölüm 5'teki formül: `argmax` tahmini etiketle karşılaştırılır, ortalama 100 ile çarpılır.
- **`egit`.** Her epoch'ta batch sırası karıştırılır. `ayar.tutarli` yanlışsa her epoch yeni rastgele etiket çekilir; bu, Ablation A'daki "etiket tutarlılığı" satırıdır ve aynı zamanda gerçek bir veri hattı hatasının taklididir. Artırma açıksa batch ham görüntülerden kaydırılıp yeniden beyazlatılır; kaydırma sayıları `r_artirma` akışından çekilir, `r_batch` yalnız permütasyon üretir. Öğrenme oranı Bölüm 8'deki iki aktarımdan biriyle hesaplanır. Ağırlık sönümü yalnız `W` ile başlayan anahtarlara eklenir (sapmalara değil). Güncelleme PyTorch biçimindedir: *v* ← *βv* + *g*, *θ* ← *θ* − *ηv* (Aşama 3, Ders 0010). Her epoch sonunda ortalama kayıp ve bütün eğitim kümesinde doğruluk kaydedilir.
- **`uyum_epochu`.** Bölüm 9'daki *e*\*: eğitim doğruluğunun ilk kez 99'u geçtiği epoch.
- **`kosu`.** Bir (ayar, *p*, tohum) üçlüsünü bir kez eğitir ve önbelleğe koyar. Aynı üçlü tekrar istenince yeniden eğitmez. Örneğin ana sonucun tohum 0-2 koşuları bozulma taramasının *p* = 1 satırında yeniden kullanılır. Eğitim doğruluğu son epoch'ta, modelin eğitildiği (bozuk) etiketlere göre ölçülür; test doğruluğu temiz test etiketlerine göredir.
- **İstatistik yardımcıları.** Ders 9.2, Konu 4'ün fonksiyonları yeniden yazılmaz; `ders08_yukle` onları Ders 9.2, Konu 4 dosyasından alır. Ders 9.2, Konu 4 dosyası içe aktarılınca kendi deneylerini de koşar; bunu önlemek için `ast.parse` dosyayı okur ve yalnız `import` satırlarını ve adı verilen fonksiyonları derleyip çalıştırır. Kullanılanlar: `t_araligi` (ortalama, *s*, SE, *t* kritik değeri, aralık), `bootstrap_yuzdelik` (indis fonksiyonuyla yüzdelik bootstrap), `esli_t` (*d* = *b* − *a*), `wilcoxon_kesin` (2ⁿ işaret düzeninin hepsini sayan kesin p; sıfır farkları atar), `holm` (düzeltilmiş p ve ret kararı). İki ince sarmalayıcı vardır. `ort_ga`: `t_araligi`'ndan ortalama ve yarı genişliği `t_(0,975;n−1)·SE` döndürür. `esli_p`: bütün farklar eşitse `s_d = 0` olur ve `esli_t` sıfıra böler; bu durumda p elle verilir (fark 0 ise 1, değilse 0).
- **2. bölüm: günlük.** `gunluge_yaz` dört alanı ve geçti/kaldı kararını yazar. Kayıt 1 parametre sayısı (Bölüm 4). Kayıt 2 değerlendirme doğrulaması (Bölüm 5): sklearn 60 iterasyonla eğitilir (yakınsama uyarısı susturulur; amaç iyi model değil, bağımsız ağırlıktır). Kayıt 3 başlangıç kaybı açılımı (Bölüm 6): `dict(P0, W2=...)` yalnız son katmanı ölçekler. Kayıt 4 tek batch ezberleme: 32 örnek, 200 epoch (her epoch bir adım); eşik Ders 9.2, Konu 2'deki gibi kayıp < 0,01 ve doğruluk 100. 100 adımda kayıp 0,0158'de kalıyordu; adım sayısı bu yüzden 200'dür. Kayıt 5 çizelge karşılaştırması (Bölüm 8).
- **3. bölüm: ana sonuç.** Beş tohum; her tohumda değişen etiket oranı da yazılır. Ardından *R*, t aralığı ve tohum 0 için bootstrap aralığı. 3b gerçek etiket kontrolüdür: aynı ayarla genelleme açığı.
- **4. bölüm: tarama.** Altı *p* değeri, 3 tohum. "beklenen%" sütunu Bölüm 7'deki 100 *p* (*C* − 1)/*C*'dir. `monoton` test hatasının her adımda kesin arttığını denetler.
- **5. bölüm: ablation.** `ablation_tablosu` ilk satırı temel çizgi alır; her satır için eşli t, Wilcoxon ve farkın t aralığını hesaplar; p'leri Holm ile düzeltir; Markdown tablosu basar. Tablo README'ye ya da yazıya doğrudan yapıştırılır.
- **6. bölüm.** İki PNG, süreler ve eşik denetimi. `cpu_sure` süreç CPU süresidir (`time.process_time`); `toplam_sure` duvar saatidir. Her eşik bir satırda GEÇTİ ya da KALDI yazar. E2'nin etiketi resmî ağırlığın olmadığını hatırlatır.

**Doğrulama özeti.** Dokuz eşiğin dokuzu geçti. Tek batch 200 adımda kayıp 0,0091 ile ezberlendi. Parametre sayısı Tablo 1 ile aynı: 1 209 866. Değerlendirme kodu sklearn ile 450 tahminde de aynı; doğruluk 98,4444; olasılık farkı 0. Başlangıç kaybı 2,8161; açılım 0,1 ölçeğinde 2,3121 ile ölçüm 2,3122 uyuşur; 0,01 ölçeğinde kayıp 2,3032 (ln 10 = 2,3026). Ana sonuç: eğitim doğruluğu 99,99 ± 0,04, hedefin %100,65'i; test 9,87 ± 2,16, şans düzeyi 10 aralıkta. Test hatası *p* ile 2,00'den 91,04'e kesin artar.

![Etiket bozma oranına göre öğrenme eğrileri, göreli uyum süresi ve test hatası](gorsel/k5-sek-04.png)

*Şekil 4. Zhang ve ark. Şekil 1'in küçük kopyası. (a) Tohum 0'da her bozulma oranı için eğitim kaybı; *p* arttıkça kayıp daha geç düşer ama sonunda sıfıra iner. (b) Göreli uyum süresi: *p* = 0,2'de 14 katına çıkar, *p* ≥ 0,4'te 17-18 katında durur. (c) Test hatası *p* ile kesin artar (eğri hafif yukarı bükülür) ve *p* = 1'de şans düzeyine (90) ulaşır.*

![İki ablation tablosunun tohum başına sonuçları ve güven aralıkları](gorsel/k5-sek-05.png)

*Şekil 5. Ablation A (sol) ve B (sağ). Noktalar tek tohumdur; siyah çubuk 5 tohumun %95 t güven aralığıdır. Solda üç bileşenin her biri ezberlemeyi bozar; ağırlık sönümü bozmaz. Sağda artırmanın çıkarılması yaklaşık 0,9 puan kaybettirir; ağırlık sönümünün çıkarılması belirgin bir fark yaratmaz. Eksen ölçekleri farklıdır.*

#### Seçilen plan: OC-SORT küçük kopyası

Dosya: `asama-9/kod/0009_ocsort_kopya.py`. Bölüm 2'deki karşılık tablosunun orta sütunu bu betiktir. Çalıştırma: `C:/iyex/githup/ml-yol-haritasi/asama-2/.venv/Scripts/python.exe asama-9/kod/0009_ocsort_kopya.py`

```
"""Ders 0009 — Seçilen plan: OC-SORT (Cao ve ark., CVPR 2023), küçük kopya.

Hedef (Ders 04): Tablo 5, DanceTrack-val, HOTA. Satırlar: temel 47.8, +ORU 48.5, +OCM 52.1, +OCR 52.1.
DanceTrack videoları ve YOLOX ağırlığı bu makinede yok; indirme yapılmaz. Bu yüzden:
  - veri: DanceTrack'in iki özelliğini taklit eden yapay sahne (benzer görünüşlü kişiler,
    doğrusal olmayan hareket, sık örtüşme); tespitler gürültülü ve örtülünce kaybolur;
  - izleyici: OC-SORT sıfırdan NumPy ile (Kalman, ORU, OCM, OCR); makaledeki sayı değil,
    Tablo 5'teki bileşen etkilerinin yönü sınanır.
Bölümler:
  1. Yapay sahne ve tespitler.
  2. HOTA (TrackEval'in algoritması) ve elle hesaplanan üç durumla doğrulama.
  3. İzleyici: SORT temeli + ORU + OCM + OCR (bayraklarla).
  4. Belirlenimcilik: aynı girdiyle 3 koşu, SHA-256 özetleri.
  5. Ana sonuç ve ablation: 10 dizi; Ders 08 yardımcılarıyla GA, eşli t, kesin Wilcoxon, Holm.
Yalnız CPU; birkaç saniye sürer.
"""
import os

for _ad in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_ad, "1")

import ast
import hashlib
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.stdout.reconfigure(encoding="utf-8")
BASLANGIC, BASLANGIC_CPU = time.perf_counter(), time.process_time()


def ders08_yukle(adlar=("t_araligi", "esli_t", "wilcoxon_kesin", "holm")):
    """Ders 08 dosyasından yalnız importları ve istenen fonksiyonları al (dosyanın kendi deneyleri koşmaz)."""
    yol = Path(__file__).resolve().parent / "0008_istatistik_karsilastirma.py"
    agac = ast.parse(yol.read_text(encoding="utf-8"))
    govde = [d for d in agac.body if isinstance(d, (ast.Import, ast.ImportFrom))
             or (isinstance(d, ast.FunctionDef) and d.name in adlar)]
    alan = {}
    exec(compile(ast.Module(govde, type_ignores=[]), str(yol), "exec"), alan)
    return [alan[ad] for ad in adlar]


t_araligi, esli_t, wilcoxon_kesin, holm = ders08_yukle()
TABLO5 = {"temel": 47.8, "+ORU": 48.5, "+OCM": 52.1, "+OCR": 52.1}   # DanceTrack-val HOTA


# ================================================================ 1. yapay sahne
def sahne(tohum, n_kisi=8, n_kare=300, w=50.0, h=120.0):
    """Her kişi: merkez = taban + genlik * sin(omega t + faz), x ve y için ayrı frekans.
    Döndürür: gt[t] = (kimlikler, kutular x1y1x2y2), tespit[t] = kutular."""
    rng = np.random.default_rng([tohum, 0])
    taban = np.c_[rng.uniform(150, 850, n_kisi), rng.uniform(150, 350, n_kisi)]
    genlik = np.c_[rng.uniform(60, 160, n_kisi), rng.uniform(20, 60, n_kisi)]
    omega = rng.uniform(2 * np.pi / 90, 2 * np.pi / 40, (n_kisi, 2))    # 40-90 karelik dönem
    faz = rng.uniform(0, 2 * np.pi, (n_kisi, 2))
    gt, tespit = [], []
    for t in range(n_kare):
        c = taban + genlik * np.sin(omega * t + faz)
        kutu = np.c_[c[:, 0] - w / 2, c[:, 1] - h / 2, c[:, 0] + w / 2, c[:, 1] + h / 2]
        gt.append((np.arange(n_kisi), kutu))
        on = kutu[:, 3]                                            # alt kenarı büyük olan öndedir
        kayip = rng.random(n_kisi) < 0.03                          # tespitçinin rastgele kaçırması
        for i in range(n_kisi):
            for j in range(n_kisi):
                if on[j] > on[i] and ortu_orani(kutu[i], kutu[j]) > 0.5 and rng.random() < 0.8:
                    kayip[i] = True                                # yarısından çoğu örtülü
        d = kutu[~kayip] + rng.normal(0, 3.0, (int((~kayip).sum()), 4))   # 3 piksel köşe gürültüsü
        tespit.append(d)
    return gt, tespit


def ortu_orani(a, b):
    """a kutusunun b tarafından örtülen alan oranı."""
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return iw * ih / ((a[2] - a[0]) * (a[3] - a[1]))


def iou(a, b):
    """a: (n,4), b: (m,4), x1y1x2y2 -> (n,m) IoU matrisi."""
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    kes = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    alan_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    alan_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return kes / (alan_a[:, None] + alan_b[None, :] - kes)


# ================================================================ 2. HOTA
ALFALAR = np.arange(0.05, 0.99, 0.05)                              # TrackEval: 19 eşik


def hota(gt, iz):
    """Luiten ve ark. (2020) HOTA, TrackEval hota.py algoritmasıyla.
    gt, iz: kare başına (kimlikler, kutular). Döndürür: HOTA, DetA, AssA (19 eşiğin ortalaması)."""
    g_id = {k: i for i, k in enumerate(sorted({int(k) for ids, _ in gt for k in ids}))}
    t_id = {k: i for i, k in enumerate(sorted({int(k) for ids, _ in iz for k in ids}))}
    G, T = len(g_id), len(t_id)
    olasi = np.zeros((G, T))
    g_say, t_say = np.zeros(G), np.zeros(T)
    benz = []
    for (gi, gk), (ti, tk) in zip(gt, iz):                         # 1. geçiş: küresel hizalama puanı
        gi = np.array([g_id[int(k)] for k in gi], int)
        ti = np.array([t_id[int(k)] for k in ti], int)
        s = iou(gk, tk) if len(gi) and len(ti) else np.zeros((len(gi), len(ti)))
        payda = s.sum(0)[None, :] + s.sum(1)[:, None] - s
        s_iou = np.divide(s, payda, out=np.zeros_like(s), where=payda > 1e-10)
        olasi[gi[:, None], ti[None, :]] += s_iou
        g_say[gi] += 1
        t_say[ti] += 1
        benz.append((gi, ti, s))
    hiza = olasi / np.maximum(1e-10, g_say[:, None] + t_say[None, :] - olasi)
    TP, FN, FP = (np.zeros(len(ALFALAR)) for _ in range(3))
    eslesme = np.zeros((len(ALFALAR), G, T))
    for gi, ti, s in benz:                                          # 2. geçiş: kare başına eşleme
        if len(gi) == 0 or len(ti) == 0:
            FN += len(gi)
            FP += len(ti)
            continue
        r, c = linear_sum_assignment(-(hiza[gi[:, None], ti[None, :]] * s))
        for a, alfa in enumerate(ALFALAR):
            tut = s[r, c] >= alfa - 1e-10
            n = int(tut.sum())
            TP[a] += n
            FN[a] += len(gi) - n
            FP[a] += len(ti) - n
            eslesme[a, gi[r[tut]], ti[c[tut]]] += 1
    AssA = np.zeros(len(ALFALAR))
    for a in range(len(ALFALAR)):
        m = eslesme[a]
        ass = m / np.maximum(1, g_say[:, None] + t_say[None, :] - m)
        AssA[a] = (m * ass).sum() / max(1, TP[a])
    DetA = TP / np.maximum(1, TP + FN + FP)
    return {"HOTA": float(np.mean(np.sqrt(DetA * AssA))), "DetA": float(DetA.mean()),
            "AssA": float(AssA.mean())}


def kutu_kaydir(k, dx):
    return k + np.array([dx, 0, dx, 0])


print("=== 2. HOTA doğrulaması (elle hesaplanan üç durum) ===")
k0 = np.array([[0.0, 0, 50, 100]])
gt_dz = [(np.array([0]), k0) for _ in range(10)]
d1 = hota(gt_dz, gt_dz)
d2 = hota(gt_dz, [(np.array([1 if t < 5 else 2]), k0) for t in range(10)])
dx06 = 50 * (1 - 0.6) / (1 + 0.6)                                   # IoU = (50-dx)/(50+dx) = 0.6
d3 = hota(gt_dz, [(np.array([1]), kutu_kaydir(k0, dx06)) for _ in range(10)])
print(f"(a) izleyici = GT          : HOTA {d1['HOTA']:.4f} DetA {d1['DetA']:.4f} AssA {d1['AssA']:.4f}  beklenen 1")
print(f"(b) 5. karede kimlik değişir: HOTA {d2['HOTA']:.4f} AssA {d2['AssA']:.4f}  beklenen sqrt(0.5) = {np.sqrt(0.5):.4f}")
print(f"(c) her karede IoU 0.6     : HOTA {d3['HOTA']:.4f}  beklenen 12/19 = {12 / 19:.4f} (19 eşiğin 12'si <= 0.6)")
hota_dogru = (abs(d1["HOTA"] - 1) < 1e-9 and abs(d2["HOTA"] - np.sqrt(0.5)) < 1e-9
              and abs(d3["HOTA"] - 12 / 19) < 1e-9)


# ================================================================ 3. izleyici
@dataclass(frozen=True)
class Ayar:
    oru: bool = True            # ORU: gözlem merkezli yeniden güncelleme
    ocm: bool = True            # OCM: gözlem merkezli momentum
    ocr: bool = True            # OCR: gözlem merkezli kurtarma
    iou_esik: float = 0.3
    ocm_agirlik: float = 0.2    # resmî koddaki inertia
    delta_t: int = 3            # OCM yönü için gözlem aralığı
    max_yas: int = 30
    min_vurus: int = 3


def xysr(k):
    w, h = k[2] - k[0], k[3] - k[1]
    return np.array([k[0] + w / 2, k[1] + h / 2, w * h, w / h])


def kutu(z):
    w = np.sqrt(max(z[2] * z[3], 1e-6))
    h = z[2] / w
    return np.array([z[0] - w / 2, z[1] - h / 2, z[0] + w / 2, z[1] + h / 2])


class Iz:
    """SORT Kalman süzgeci: durum [x, y, s, r, vx, vy, vs], ölçüm [x, y, s, r] (Bewley ve ark. 2016)."""
    F = np.eye(7)
    F[[0, 1, 2], [4, 5, 6]] = 1
    H = np.eye(4, 7)

    def __init__(self, k, kimlik, t, ayar):
        self.x = np.r_[xysr(k), 0, 0, 0]
        self.P = np.diag([10, 10, 10, 10, 1e4, 1e4, 1e4]).astype(float)
        self.Q = np.diag([1, 1, 1, 1, 0.01, 0.01, 1e-4])
        self.R = np.diag([1, 1, 10, 10]).astype(float)
        self.kimlik, self.ayar = kimlik, ayar
        self.gozlem = {t: k}                                        # kare -> gözlenen kutu
        self.son_t, self.vurus, self.kayip = t, 1, 0
        self.donmus = None                                          # ORU için kaybolma anındaki durum
        self.hiz = None                                             # OCM: gözlemlerden birim yön (dy, dx)

    def tahmin(self):
        if self.x[2] + self.x[6] <= 0:
            self.x[6] = 0
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        self.kayip += 1
        if self.kayip > 1:
            self.vurus = 0
        return kutu(self.x)

    def _guncelle(self, z):
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (z - self.H @ self.x)
        self.P = (np.eye(7) - K @ self.H) @ self.P

    def kayip_kare(self):
        """Bu karede gözlem yok: ilk kayıpta durumu dondur (resmî kodda freeze)."""
        if self.donmus is None:
            self.donmus = (self.x.copy(), self.P.copy())

    def guncelle(self, k, t):
        bosluk = t - self.son_t
        if self.ayar.oru and self.donmus is not None and bosluk > 1:
            # ORU: donmuş duruma dön; son gözlemden yeni gözleme doğrusal sanal gözlemlerle yeniden süz
            self.x, self.P = self.donmus
            a, b = xysr(self.gozlem[self.son_t]), xysr(k)
            wa, ha = np.sqrt(a[2] * a[3]), np.sqrt(a[2] / a[3])
            wb, hb = np.sqrt(b[2] * b[3]), np.sqrt(b[2] / b[3])
            for i in range(1, bosluk + 1):
                f = i / bosluk
                x, y = a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1])
                w, h = wa + f * (wb - wa), ha + f * (hb - ha)
                self._guncelle(np.array([x, y, w * h, w / h]))
                if i < bosluk:
                    self.x = self.F @ self.x
                    self.P = self.F @ self.P @ self.F.T + self.Q
        else:
            self._guncelle(xysr(k))
        self.donmus = None
        self.hiz = birim_yon(self.onceki_gozlem(t), k)
        self.gozlem[t] = k
        self.son_t, self.kayip = t, 0
        self.vurus += 1

    def onceki_gozlem(self, t):
        """t - delta_t, ..., t - 1 karelerinden ilk bulunan gözlem; yoksa son gözlem (resmî k_previous_obs)."""
        for d in range(self.ayar.delta_t, 0, -1):
            if t - d in self.gozlem:
                return self.gozlem[t - d]
        return self.gozlem[self.son_t]


def birim_yon(a, b):
    ca = np.array([(a[0] + a[2]) / 2, (a[1] + a[3]) / 2])
    cb = np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])
    d = cb - ca
    n = np.hypot(*d) + 1e-6
    return np.array([d[1], d[0]]) / n


def esle(maliyet_artisi, iou_m, esik):
    """Macar algoritmasıyla en büyük (IoU + ek puan); IoU eşiğin altındaki eşleşmeler atılır."""
    if iou_m.size == 0:
        return []
    r, c = linear_sum_assignment(-(iou_m + maliyet_artisi))
    return [(i, j) for i, j in zip(r, c) if iou_m[i, j] >= esik]


def izle(tespit, ayar):
    izler, kimlik, cikti = [], 0, []
    for t, D in enumerate(tespit):
        tah = np.array([iz.tahmin() for iz in izler]).reshape(-1, 4)
        M = iou(D, tah) if len(D) and len(izler) else np.zeros((len(D), len(izler)))
        ek = np.zeros_like(M)
        if ayar.ocm and M.size:                                     # OCM: yön tutarlılığı puanı
            for j, iz in enumerate(izler):
                if iz.hiz is None:
                    continue
                v, onceki = iz.hiz, iz.onceki_gozlem(t)
                for i in range(len(D)):
                    u = birim_yon(onceki, D[i])
                    aci = np.arccos(np.clip(v @ u, -1, 1))
                    ek[i, j] = ayar.ocm_agirlik * (np.pi / 2 - abs(aci)) / np.pi
        eslesen = esle(ek, M, ayar.iou_esik)
        bos_d = sorted(set(range(len(D))) - {i for i, _ in eslesen})
        bos_i = sorted(set(range(len(izler))) - {j for _, j in eslesen})
        if ayar.ocr and bos_d and bos_i:                             # OCR: son gözleme göre ikinci tur
            son = np.array([izler[j].gozlem[izler[j].son_t] for j in bos_i])
            M2 = iou(D[bos_d], son)
            ek2 = esle(np.zeros_like(M2), M2, ayar.iou_esik)
            eslesen += [(bos_d[i], bos_i[j]) for i, j in ek2]
            bos_d = sorted(set(bos_d) - {bos_d[i] for i, _ in ek2})
            bos_i = sorted(set(bos_i) - {bos_i[j] for _, j in ek2})
        for i, j in eslesen:
            izler[j].guncelle(D[i], t)
        for j in bos_i:
            izler[j].kayip_kare()
        for i in bos_d:
            izler.append(Iz(D[i], kimlik, t, ayar))
            kimlik += 1
        ids, kutular = [], []
        for iz in izler:
            if iz.kayip < 1 and (iz.vurus >= ayar.min_vurus or t < ayar.min_vurus):
                ids.append(iz.kimlik)
                kutular.append(kutu(iz.x))
        cikti.append((np.array(ids, int), np.array(kutular).reshape(-1, 4)))
        izler = [iz for iz in izler if iz.kayip <= ayar.max_yas]
    return cikti


# ================================================================ 4. belirlenimcilik
print("\n=== 4. Belirlenimcilik: aynı tespitlerle 3 koşu ===")
TAM = Ayar()
gt0, tespit0 = sahne(0)
ozetler = []
for k in range(3):
    c = izle(tespit0, TAM)
    h = hashlib.sha256()
    for ids, kt in c:
        h.update(ids.tobytes())
        h.update(np.round(kt, 6).tobytes())
    ozetler.append(h.hexdigest()[:16])
print("SHA-256 (ilk 16):", ozetler, "-> aynı" if len(set(ozetler)) == 1 else "-> FARKLI")

# ================================================================ 5. ana sonuç ve ablation
print("\n=== 5. Ana sonuç ve ablation: 10 yapay dizi (8 kişi, 300 kare) ===")
DIZILER = list(range(10))
veri = [sahne(s) for s in DIZILER]
n_gt = sum(len(ids) for g, _ in veri for ids, _ in g)
n_tes = sum(len(d) for _, ts in veri for d in ts)
print(f"GT kutusu {n_gt}, tespit {n_tes} (kaçırma %{100 * (1 - n_tes / n_gt):.1f})")
kosullar = [
    ("tam OC-SORT", TAM),
    ("- ORU", replace(TAM, oru=False)),
    ("- OCM", replace(TAM, ocm=False)),
    ("- OCR", replace(TAM, ocr=False)),
    ("SORT temeli (üçü de yok)", replace(TAM, oru=False, ocm=False, ocr=False)),
]
sonuc = {}
for ad, a in kosullar:
    sonuc[ad] = [hota(g, izle(ts, a)) for g, ts in veri]


def ort_ga(x):
    ort, _, se, tk, _ = t_araligi(x)
    return ort, tk * se


print("| koşul | HOTA (ort ± GA) | DetA | AssA | fark (ort ± GA) | p eşli t | p Holm | p Wilcoxon |")
print("|---|---|---|---|---|---|---|---|")
temel = np.array([100 * r["HOTA"] for r in sonuc["tam OC-SORT"]])
pler, satir = [], []
for ad, _ in kosullar:
    x = np.array([100 * r["HOTA"] for r in sonuc[ad]])
    det = np.mean([100 * r["DetA"] for r in sonuc[ad]])
    ass = np.mean([100 * r["AssA"] for r in sonuc[ad]])
    m, y = ort_ga(x)
    if ad == "tam OC-SORT":
        satir.append([ad, f"{m:.2f} ± {y:.2f}", f"{det:.2f}", f"{ass:.2f}", "—", "—", None, "—"])
        continue
    d = x - temel
    md, yd = ort_ga(d)
    p = float(esli_t(temel, x)[1]) if np.ptp(d) > 0 else (1.0 if d[0] == 0 else 0.0)
    pler.append(p)
    satir.append([ad, f"{m:.2f} ± {y:.2f}", f"{det:.2f}", f"{ass:.2f}", f"{md:+.2f} ± {yd:.2f}",
                  f"{p:.4f}", len(pler) - 1, f"{wilcoxon_kesin(d)[3]:.4f}"])
ph = holm(pler)[0]
for s in satir:
    s[6] = "—" if s[6] is None else f"{ph[s[6]]:.4f}"
    print("| " + " | ".join(s) + " |")
print(f"Wilcoxon, n={len(DIZILER)}, iki yanlı en küçük p: {2 / 2 ** len(DIZILER):.4f}")
ocm_etki = -ort_ga(np.array([100 * r["HOTA"] for r in sonuc["- OCM"]]) - temel)[0]
print(f"Tablo 5 farkları (DanceTrack-val): ORU {TABLO5['+ORU'] - TABLO5['temel']:+.1f}, "
      f"OCM {TABLO5['+OCM'] - TABLO5['+ORU']:+.1f}, OCR {TABLO5['+OCR'] - TABLO5['+OCM']:+.1f}; "
      f"tam {TABLO5['+OCR']}")
print(f"OCM etkisi: ölçülen {ocm_etki:+.2f}, Tablo 5 {TABLO5['+OCM'] - TABLO5['+ORU']:+.1f} -> "
      f"hedef etkinin %{100 * ocm_etki / (TABLO5['+OCM'] - TABLO5['+ORU']):.0f}'i (mutlak HOTA karşılaştırılamaz: veri farklı)")

sure, cpu = time.perf_counter() - BASLANGIC, time.process_time() - BASLANGIC_CPU
print(f"\nGPU saati: 0; CPU süresi (process_time) {cpu:.1f} s; duvar saati {sure:.1f} s")
esikler = [
    ("O1 HOTA elle hesaplanan üç durumda doğru", hota_dogru),
    ("O2 izleyici belirlenimci (3 koşu aynı)", len(set(ozetler)) == 1),
    ("O3 en az 3 dizi", len(DIZILER) >= 3),
]
for ad, ok in esikler:
    print(f"{ad:45s} {'GEÇTİ' if ok else 'KALDI'}")
```

Gerçek çıktı:

```
=== 2. HOTA doğrulaması (elle hesaplanan üç durum) ===
(a) izleyici = GT          : HOTA 1.0000 DetA 1.0000 AssA 1.0000  beklenen 1
(b) 5. karede kimlik değişir: HOTA 0.7071 AssA 0.5000  beklenen sqrt(0.5) = 0.7071
(c) her karede IoU 0.6     : HOTA 0.6316  beklenen 12/19 = 0.6316 (19 eşiğin 12'si <= 0.6)

=== 4. Belirlenimcilik: aynı tespitlerle 3 koşu ===
SHA-256 (ilk 16): ['7762935814640b23', '7762935814640b23', '7762935814640b23'] -> aynı

=== 5. Ana sonuç ve ablation: 10 yapay dizi (8 kişi, 300 kare) ===
GT kutusu 24000, tespit 22157 (kaçırma %7.7)
| koşul | HOTA (ort ± GA) | DetA | AssA | fark (ort ± GA) | p eşli t | p Holm | p Wilcoxon |
|---|---|---|---|---|---|---|---|
| tam OC-SORT | 42.44 ± 5.67 | 67.71 | 27.31 | — | — | — | — |
| - ORU | 42.29 ± 5.49 | 67.78 | 27.04 | -0.15 ± 0.62 | 0.5968 | 0.5968 | 0.9219 |
| - OCM | 39.17 ± 6.03 | 67.52 | 23.46 | -3.27 ± 2.52 | 0.0167 | 0.0334 | 0.0137 |
| - OCR | 39.39 ± 5.14 | 68.85 | 23.09 | -3.04 ± 1.68 | 0.0026 | 0.0079 | 0.0059 |
| SORT temeli (üçü de yok) | 35.85 ± 5.41 | 68.50 | 19.31 | -6.59 ± 1.74 | 0.0000 | 0.0001 | 0.0020 |
Wilcoxon, n=10, iki yanlı en küçük p: 0.0020
Tablo 5 farkları (DanceTrack-val): ORU +0.7, OCM +3.6, OCR +0.0; tam 52.1
OCM etkisi: ölçülen +3.27, Tablo 5 +3.6 -> hedef etkinin %91'i (mutlak HOTA karşılaştırılamaz: veri farklı)

GPU saati: 0; CPU süresi (process_time) 20.7 s; duvar saati 27.0 s
O1 HOTA elle hesaplanan üç durumda doğru      GEÇTİ
O2 izleyici belirlenimci (3 koşu aynı)        GEÇTİ
O3 en az 3 dizi                               GEÇTİ
```

- **`sahne`.** Her dizide 8 kişi, 300 kare. Kişinin merkezi x ve y'de ayrı frekanslı sinüs izler (40-90 karelik dönem); hareket doğrusal değildir ve kişiler sık sık kesişir. Bütün kutular aynı boyuttadır: görünüşle ayırt etme yoktur. Tespit: GT kutusuna 3 piksel gürültü; kutunun yarısından çoğu öndeki bir kişi tarafından örtülüyse 0,8 olasılıkla kaçırılır; ayrıca %3 rastgele kaçırma. Dizi tohumu *s* için üreteç `default_rng([s, 0])`'dır.
- **`hota`.** TrackEval `hota.py` algoritması. Birinci geçiş her GT–iz çifti için küresel hizalama puanını kurar. İkinci geçiş her karede Macar algoritmasıyla (hizalama × IoU) en iyi eşlemeyi bulur. Her eşik *α* ∈ {0,05, …, 0,95} için DetA = TP/(TP + FN + FP), AssA eşleşmelerin ortalama ilişki puanıdır; `HOTA_α = √(DetA_α·AssA_α)`; HOTA 19 eşiğin ortalamasıdır.
- **HOTA doğrulaması.** TrackEval kurulu olmadığı için resmî kodla karşılaştırma yapılamaz. Yerine elle hesaplanan üç durum: (a) iz = GT ise her şey 1. (b) 10 karelik tek GT, iz kimliği 5. karede değişir: TP = 10, her eşleşmenin ilişki puanı 5/(10 + 5 − 5) = 0,5; AssA = 0,5, DetA = 1, HOTA = √(0,5) = 0,7071. (c) Her karede IoU tam 0,6: *α* ≤ 0,6 olan 12 eşikte HOTA 1, öteki 7 eşikte 0; ortalama 12/19 = 0,6316. Kaydırma: IoU (50 − Δ)/(50 + Δ) = 0,6 ise Δ = 12,5 piksel.
- **`Iz`.** SORT'un Kalman süzgeci: durum `[x, y, s, r, v_x, v_y, v_s]` (merkez, alan, en-boy oranı ve hızları); sabit hız modeli. Gürültü matrisleri SORT'un varsayılanlarıdır. `kayip_kare` ilk kayıpta durumu dondurur. `guncelle`: ORU açıksa ve iz en az bir kare kayıpsa donmuş duruma döner; son gözlemle yeni gözlem arasında doğrusal sanal gözlemler kurar ve süzgeci bunlarla yeniden günceller (Ders 9.1, Konu 4, Şekil 2'deki sanal yörünge). `hiz`: Δ*t* = 3 kare önceki gözlemden yeni gözleme birim yön.
- **`izle`.** Her karede önce bütün izler tahmin edilir. Maliyet: IoU + OCM puanı. OCM puanı 0,2·(*π*/2 − |*θ*|)/*π*; *θ* izin yönü ile izin Δ*t* önceki gözleminden tespite giden yön arasındaki açıdır. Eşleşme IoU < 0,3 ise atılır. OCR: eşleşmeyen tespitler eşleşmeyen izlerin son gözlemleriyle IoU'ya göre bir kez daha eşlenir. İz en az 3 vuruştan sonra çıktıya girer; 30 kare kayıp kalırsa silinir.
- **Bölüm 4.** İzleyicide rastgelelik yoktur. Aynı tespitlerle 3 koşu aynı SHA-256 özetini vermelidir; bu, Kendin yap 2'deki belirlenimcilik denetiminin aynısıdır.
- **Bölüm 5.** 10 dizi, 5 koşul. Fark sütunu dizi dizi eşlenmiştir: *d*ⱼ = HOTAⱼ(koşul) − HOTAⱼ(tam). İstatistik Ders 9.2, Konu 4 fonksiyonlarıyla: `t_araligi`, `esli_t`, `wilcoxon_kesin`, `holm` (*m* = 4). *n* = 10'da Wilcoxon'un en küçük p'si 2/2¹⁰ = 0,0020'dir.

**Sonuç.** OCM'nin katkısı Tablo 5 ile uyumludur: +3,27 HOTA (hedef +3,6; %91). Katkı AssA'dan gelir (27,31 → 23,46); DetA neredeyse aynıdır. Bu, OCM'nin bir ilişkilendirme bileşeni olmasıyla tutarlıdır. ORU'nun katkısı belirgin değildir. OCR'nin katkısı Tablo 5'ten büyüktür; neden adayı sapma listesindedir.

#### Sonuç raporu

> **Rapor: Zhang ve ark. (2017), Tablo 1, MLP 1×512, rastgele etiket — küçük kopya.** **Hedef.** CIFAR10 rastgele etiket, eğitim top-1 99,34 (Tablo 1). **Kurulum.** sklearn digits, 1347 eğitim / 450 test; MLP 1×512 (38 410 parametre; örnek başına 28,5, makalede 24,2); SGD, momentum 0,9, *η*₀ = 0,01, adım başına çizelge, batch 32, 200 epoch; düzenlileştirme yok; sıfırdan NumPy.
>
> **Sonuç.** Eğitim doğruluğu 99,99 ± 0,04 (%95 t GA, 5 tohum); hedefin %100,65'i. Test doğruluğu 9,87 ± 2,16 (makale 10,61; şans 10). Kontrol (gerçek etiket): eğitim 100,00, test 97,91 ± 0,31.
>
> **Ablation (eşli t, Holm, 5 tohum).** Gizli katman, genişlik ve etiket tutarlılığı ezberleme için gereklidir (her biri ≥ 68 puan kayıp, p < 0,0001). Ağırlık sönümü ezberlemeyi engellemez (−0,03 ± 0,05; p = 0,18). Gerçek etikette artırma 0,93 ± 0,36 puan katar (Holm p = 0,0039); ağırlık sönümünün etkisi belirgin değil (−0,09 ± 0,25; p = 0,37). Wilcoxon 5 tohumla en az 0,0625 verebilir; karar için kullanılmadı.
>
> **Maliyet.** GPU saati 0; süreç CPU süresi 119 s (0,033 saat), duvar saati 0,035 saat (57 koşu, tek iş parçacığı; süre makine yüküne göre değişir).
>
> **Sınır.** Makaledeki sayıya karşı değerlendirme kapısı uygulanamadı (resmî ağırlık yok). Yalnız uygulama tutarlılığı sınandı (sklearn ile 450 tahminde aynı).
>
> **Seçilen plan: OC-SORT küçük kopyası.** 10 yapay dizi; tam OC-SORT HOTA 42,44 ± 5,67. OCM çıkarılınca −3,27 ± 2,52 (Holm p = 0,033); Tablo 5'teki +3,6'nın %91'i. ORU çıkarılınca −0,15 ± 0,62 (p = 0,60; Tablo 5: +0,7). OCR çıkarılınca −3,04 ± 1,68 (Holm p = 0,0079; Tablo 5: 0,0). HOTA kodu üç elle hesaplanan durumda doğru; izleyici belirlenimci. Mutlak HOTA DanceTrack ile karşılaştırılamaz.
>
> **Terim.** Farklı veri ve yeniden yazılmış kod: Pineau ve ark.'nın Şekil 1'ine göre bir genellenebilirlik denemesi.

#### Hata ayıklama günlüğünden en önemli üç bulgu

1. **Makaledeki "epoch" birimi veri boyutuna bağlıdır.** Belirti: "0,95 her epoch'ta" harfiyen uygulanınca rastgele etiket %68,00'de kalır. Hipotez: digits epoch'u 43 adım, CIFAR10 epoch'u yaklaşık 391 adım; öğrenme oranı 9 kat hızlı söner. Deney: aynı tohumla iki çizelge. Sonuç: adım başına çizelgeyle %100,00. Ders: makaledeki her ayarın birimini yaz (epoch, adım, örnek) ve veri boyutu değişince aktar.
2. **Rastgele etiket bir kez çekilmelidir.** Belirti: her epoch yeni rastgele etiket çekilince eğitim doğruluğu 10,82 ± 1,29'da, yani şans düzeyinde kalır. Neden: ağ ezberleyecek sabit bir hedef görmez. Makale bunu açıkça yazar: rastgele etiketler epoch'lar boyunca sabittir (s. 4; Ek A, s. 13). Gerçek projede bu hata etiketi `__getitem__` içinde rastgele çeken bir veri sınıfında saklanır.
3. **Başlangıç kaybı ln *C* değil, ama hata yok.** Belirti: *L*₀ = 2,8161, beklenen 2,3026. Hipotez: logit varyansı küçük değil. Deney: Bölüm 6'daki açılım ve son katman ölçeklemesi. Sonuç: açılım küçük ölçekte dördüncü ondalığa kadar tutar; 0,01 ölçeğinde kayıp ln 10'a iner. Karar: ilklendirme değiştirilmedi; makale ilklendirmeyi vermediği için bu bir gizli ayrıntıdır ve rapora yazıldı.

#### Sapmanın olası nedenleri

- **Veri.** Digits (8×8 gri, 1347 eğitim, *d* = 64) CIFAR10 değildir (28×28×3, 50 000 eğitim, *d* = 2352). Gerçek etiket görevi çok kolaydır: test %97,9; makalede MLP 1×512 test %50,51.
- **Göreli uyum süresi.** Bizde *p* = 1 için 17,7 kat; makale "küçük bir sabit katsayı" der (s. 2) ve Şekil 1b'nin dikey ekseni 4'e kadar gider. Neden adayı: digits gerçek etiketi 5 epoch'ta öğrenir; payda çok küçüktür. Bu sayı makaleyle doğrudan karşılaştırılamaz.
- **Gizli ayrıntılar.** Batch boyutu (32 seçildi; CIFAR10 için 128 varsayıldı), ilklendirme, ağırlık sönümü katsayısı (5·10⁻⁴ seçildi), epoch sayısı (200), uyum eşiği (99).
- **Ayar yorumu.** Çizelge adım başına aktarıldı (Bulgu 1).
- **Ölçüm tanımı.** *R* = %100,65: digits'te 1347 örneği ezberlemek CIFAR10'un 50 000 örneğinden kolaydır; fazla 0,65 puan iyilik sayılmaz. Eğitim doğruluğunu epoch sonunda bütün eğitim kümesinde ölçtük. Makale Tablo 4'ün dipnotunda, artırmalı deneyler için mini-batch'lerdeki çevrimiçi doğruluğun ortalamasını raporladığını yazar (Ek E, s. 15). Tablo 1 için tanım açık değildir.
- **Yazılım.** Makale TensorFlow kullanır; biz NumPy float32 kullandık. Bu fark sonuçta küçük bir oynama yaratır; sonucun yönünü değiştirmez.
- **Değerlendirme kapısı.** Makaledeki sayıya karşı değerlendirme kapısı uygulanamadı (resmî ağırlık yok). Yalnız uygulama tutarlılığı sınandı.
- **Ablation B'nin karşılığı.** Makale MLP'de rastgele kırpma kullanmaz. Temel satır ve artırma satırı bu kopyanın ekidir; makaleyle karşılaştırılabilen satır yalnız ağırlık sönümüdür.
- **OC-SORT kopyası: veri.** Yapay diziler DanceTrack değildir: hareket sinüs biçimlidir, tespitçi yoktur (GT kutusuna 3 piksel gürültü ve örtülünce kaçırma). Mutlak HOTA (42,44) Tablo 5'teki 52,1 ile karşılaştırılamaz.
- **OC-SORT kopyası: ablation düzeni.** Tablo 5 bileşenleri sırayla ekler; biz tam modelden tek tek çıkardık (Ders 9.2, Konu 3'ün tek değişken kuralı). İki düzende bir bileşenin katkısı farklı çıkabilir.
- **OC-SORT kopyası: OCR.** Bizde OCR'nin çıkarılması 3,04 HOTA kaybettirir; Tablo 5'te katkısı 0,0'dır. Neden adayı: yapay sahnede kaçırma kısa sürer ve kişi kaçırma boyunca az yer değiştirir; son gözleme göre eşleme bu durumda işe yarar. ORU'nun katkısı (−0,15, p = 0,60) belirgin değildir; Tablo 5'te +0,7'dir.

#### Medium yazısı taslağı

Planı: başlık, kanca, hedef sayı, kurulum, üç bulgu, sonuç tablosu, sapma, açık soru. Şekiller: Şekil 2 (deney düzeni), Şekil 3 (iki çizelge), Şekil 4 (bozulma taraması).

**Yazı: Bir Makaleyi Sıfırdan Yeniden Üretmek: Hata Ayıklama Günlüğü.** 2017'de Zhang ve arkadaşları basit bir deney yaptı. Bir sinir ağını CIFAR10'da eğittiler. Sonra etiketleri rastgele değiştirip aynı ağı yeniden eğittiler. Ağ rastgele etiketleri de ezberledi: Tablo 1'de MLP 1×512 için eğitim doğruluğu 99,34. Ben bu sayıyı kendi dizüstü bilgisayarımda, GPU olmadan yeniden üretmeye çalıştım.

**Kurulum.** CIFAR10 yerine sklearn'ün digits kümesini aldım: 1347 eğitim görüntüsü. Aynı MLP 1×512 burada 38 410 parametre eder; görüntü başına 28,5 parametre. Makalede bu oran 24,2'dir. Ağı NumPy ile sıfırdan yazdım; beş tohumla eğittim.

**Bulgu 1: "epoch" bir birim değildir.** Makale öğrenme oranını her epoch'ta 0,95 ile çarpar. Bunu harfiyen uyguladım. Rastgele etiket %68'de kaldı. Benim epoch'um 43 adım, CIFAR10'unki yaklaşık 391 adım. Öğrenme oranım dokuz kat hızlı sönüyordu. Çizelgeyi adım başına çevirince doğruluk %100 oldu.

**Bulgu 2: rastgele etiket bir kez çekilir.** Etiketleri her epoch yeniden çekince ağ hiçbir şey ezberlemedi: %10,8, şans düzeyi. Makale bunu bir cümleyle söyler. Veri hattında bu hata kolayca saklanır.

**Bulgu 3: başlangıç kaybı 2,30 değildi.** On sınıfta ilk kayıp ln 10 = 2,30 beklenir. Benimki 2,82 çıktı. Hata sandım. İkinci dereceden bir açılım farkı açıkladı: logitlerin varyansı 0,8 civarındaydı. Son katmanı küçültünce kayıp 2,303'e indi.

**Sonuç.** Eğitim doğruluğu 99,99 ± 0,04 (beş tohum, %95 güven aralığı): hedefin %100,65'i. Test doğruluğu 9,87 ± 2,16: şans düzeyi. Ağırlık sönümü ezberlemeyi bozmadı; bu Tablo 4 ile (MLP 1×512, %99,21) uyumludur. Gizli katman, genişlik ve etiket tutarlılığı ablation'ları makalede yoktur; bunlar bu küçük kopyanın kendi denetimleridir: üçü de ezberlemeyi bozdu.

**Uymayan sayı.** Rastgele etiketi ezberlemek gerçek etikete göre 17,7 kat uzun sürdü. Makale "küçük bir sabit katsayı" diyor. Benim gerçek etiket görevim çok kolaydı; oranın paydası küçüldü. Bu sayıyı makaleyle karşılaştırmıyorum.

**Açık soru.** Aynı deneyi CIFAR10'un küçük bir alt kümesinde yapınca oran makaleye yaklaşır mı? Sonraki yazıda bunu ölçeceğim.

### Sık yapılan hatalar

**Hata 1: Makaledeki ayarı birimiyle birlikte kopyalamamak.** Belirti: "0,95 her epoch'ta" küçük veriye aynen konur; ağ öğrenmez. Neden: epoch veri boyutuna bağlıdır; digits'te 43, CIFAR10'da yaklaşık 391 adımdır. Düzeltme: her ayarı adım cinsinden yaz; veri boyutu değişince aktar; aktarımı rapora yaz.

**Hata 2: Rastgele etiketi her epoch yeniden çekmek.** Belirti: rastgele etikette eğitim doğruluğu %10'da kalır; "ağ ezberlemiyor, makale yanlış" sonucu çıkar. Neden: hedef her epoch değişir. Düzeltme: etiketi bir kez, tohuma bağlı ayrı bir üreteçle çek ve sakla. Kodda `tutarli=False` satırı bu hatayı gösterir.

**Hata 3: Değerlendirme kodunu eğitimden sonra sınamak.** Belirti: 57 koşu biter, sonra doğruluk fonksiyonunda hata bulunur. Neden: değerlendirme doğrulaması atlanmıştır. Düzeltme: resmî ağırlık varsa onunla, yoksa bağımsız bir uygulamanın ağırlığıyla, eğitimden önce sına. Eşik "yaklaşık aynı" değil, tahmin tahmin aynıdır.

**Hata 4: 5 tohumla Wilcoxon'dan p < 0,05 beklemek.** Belirti: bütün tohumlarda 70 puan fark var ama Wilcoxon p = 0,0625; "fark anlamlı değil" yazılır. Neden: *n* = 5'te iki yanlı en küçük p 2/2⁵ = 0,0625'tir. Düzeltme: karar için eşli t ve farkın güven aralığını kullan; Wilcoxon'u yön denetimi olarak raporla ya da tohum sayısını artır.

**Hata 5: Küçük kopyayı "makaleyi yeniden ürettim" diye sunmak.** Belirti: digits sonucu başlıkta "Zhang ve ark. yeniden üretildi" olarak yazılır. Neden: veri ve kod farklıdır; Pineau ve ark.'nın terimiyle bu bir genellenebilirlik denemesidir. Düzeltme: başlıkta "küçük kopya" de; ölçek eşleştirmesini (örnek başına parametre) ve terimi raporda yaz.

**Hata 6: Uyumayan sayıyı rapordan çıkarmak.** Belirti: 17,7 katlık uyum süresi "garip" bulunup silinir. Neden: rapor yalnız uyan sayılardan oluşur; okur sapmayı göremez. Düzeltme: uymayan sayıyı neden adayıyla birlikte sapma listesine yaz; karşılaştırılamıyorsa bunu açıkça söyle.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Etiketler *p* = 0,4 olasılıkla düzgün dağılımlı rastgele bir sınıfla değiştiriliyor; *C* = 10. Bir etiketin gerçekten değişme olasılığı kaçtır?

a) 0,40

b) 0,36

c) 0,04

d) 0,44

**Soru 2.** Beş tohumla iki yanlı Wilcoxon işaretli sıra testinin verebileceği en küçük p kaçtır?

a) 0,05

b) 0,03125

c) 0,0625

d) 0,001

**Soru 3.** MLP 1×512, girdi *d* = 64, *C* = 10, iki katmanda da sapma var. Parametre sayısı kaçtır?

a) 33 280

b) 38 410

c) 38 922

d) 1 209 866

**Soru 4.** Makale öğrenme oranını her epoch'ta 0,95 ile çarpar; makalenin epoch'u (*B* = 128 varsayımıyla) 391 adım, seninki 43 adım. Aynı sönümü adım başına uygulamak için her adımda hangi çarpanı kullanırsın?

a) `0,95^(1/43)`

b) `0,95^(1/391)`

c) `0,95^(43/391)`

d) 0,95

**Soru 5.** Bir sonucu farklı bir veri kümesiyle ve kodu sıfırdan yeniden yazarak denedin; aynı sonuca vardın. Pineau ve ark.'nın Şekil 1 terimleriyle bu nedir?

a) Yeniden üretilebilir (reproducible)

b) Tekrarlanabilir (replicable)

c) Sağlam (robust)

d) Genellenebilir (generalisable)

### Kendin yap

1. **Karıştırılmış piksel.** Zhang ve ark. Bölüm 2.1'deki "shuffled pixels" varyantını ekle: tek bir rastgele piksel permütasyonu seç; eğitim ve test görüntülerinin hepsine aynı permütasyonu uygula; gerçek etiketle eğit. Koşmadan önce beklentini yaz: MLP 1×512'de test doğruluğu ne olur? **Cevap:** Kod: `perm = np.random.default_rng(7).permutation(64)`; `X_egt[:, perm]` ve `X_tst[:, perm]` ile yeni dizilerle `egit` çağrılır (`beyazlat` piksel sırasından bağımsızdır, yeniden çağırmaya gerek yok; artırma kapalı olmalı, çünkü `kaydir` uzamsal komşuluğu varsayar). Beklenti: test doğruluğu değişmez (≈ 97,9). Neden: tam bağlı ilk katman piksel sırasına duyarsızdır. Permütasyonlu girdi *xP* ile ağırlık *P*ᵀ*W*₁ aynı ön aktivasyonu verir: (*xP*)(*P*ᵀ*W*₁) = *xW*₁. Fark yalnız ilklendirmenin hangi satıra düştüğünden gelir; dağılım aynıdır. Makale bu varyantı evrişimli ağlar için anlamlı bulur; MLP için deney bir "kontrol"dür. Bunu sapma listesine değil, kurulum notuna yaz.
2. **Kendi projen: OC-SORT planı, gerçek veriyle.** Bu derste planın yapay veriyle küçük kopyası koştu (`0009_ocsort_kopya.py`). Şimdi DanceTrack-val ile tam koşuyu planla. Bölüm 2'deki karşılık tablosunun son sütununu doldur. Hedef sayıyı altı alanla yaz; değerlendirme doğrulamasını, belirlenimcilik denetimini, en az iki bileşenli ablation tablosunu ve bütçeyi planla. **Cevap:** Hedef: (Cao ve ark. OC-SORT, CVPR 2023; Tablo 5; tam OC-SORT satırı; DanceTrack-val; HOTA; 52,1). Değerlendirme doğrulaması: resmî depodaki örnek bir çıktı dosyasını (varsa) resmî TrackEval ile değerlendir; depoda yoksa tek bir videoda HOTA'yı iki farklı çağrıyla (TrackEval komut satırı ve Python arayüzü) hesaplayıp eşitliğini sına. Belirlenimcilik: aynı tespitlerle izleyiciyi 3 kez koştur; çıktı dosyalarının özetleri (ör. SHA-256) aynı olmalı. Belirsizlik: 25 val videosu üzerinde video düzeyinde bootstrap ile HOTA güven aralığı (Ders 9.2, Konu 4). Ablation: Tablo 5'in satırları; ORU'yu çıkar, OCM'yi çıkar (OCR'yi de çıkarırsan üç satır), hepsi aynı tespitlerle. Bütçe: tespit üretimi ≈ 0,29 GPU saati (Ders 9.1, Konu 4 varsayımı; ilk koşuda *v*'yi ölç), her izleyici koşusu CPU'da ≈ 38 saniye; 3 koşu + 3 ablation satırı ≈ 4 dakika CPU. Sapma listesine tespit dosyasının kaynağını (kendi ürettiğin mi, depodaki mi) yaz.
3. **Gizli ayrıntıya duyarlılık.** Batch boyutunu 32'den 128'e çıkar (`replace(TAM, batch=128)`), öteki her şeyi sabit tut. Adım başına çizelge değişmediği hâlde 200 epoch'ta kaç adım atılır? Rastgele etiketin ezberlenmesi için ne beklersin? Raporda hesap bütçesini neden adım cinsinden yazmalısın? **Cevap:** Adım sayısı: ⌈1347/128⌉ = 11 adım/epoch; 200 epoch'ta 2200 adım (önce 8600). Her adımın öğrenme oranı aynı formülden gelir, ama toplam güncelleme sayısı yaklaşık 4 kat azalır. Ana koşuda uyum yaklaşık 82-86. epoch'ta, yani 3500-3700. adımda oldu; 2200 adım bu eşiğin altında kalır. Bu yüzden 200 epoch'ta ezberlemenin tamamlanmaması beklenir; bunu koşup sınayarak doğrula. Ders: "200 epoch" iki farklı batch boyutunda iki farklı deneydir. Raporda adım sayısını ve batch boyutunu birlikte yaz; karşılaştırmayı aynı adım bütçesiyle yap (Ders 9.2, Konu 3: aynı hesap bütçesi).

## Cevaplar

### Konu 1: Araştırma yönü ve araştırma günlüğü

#### Önce hatırla

**Soru 1.** Sorun, fikir, formül, sonuç, zayıf yan. Not şablonu okumayı tek biçime sokar; sonra notlar karşılaştırılabilir. Bu derste aynı ilkeyi kendi deneylerine uygulayacağız: araştırma günlüğünün de sabit beş alanı olacak.

**Soru 2.** Kod ve ağırlık durumu, veri, hesap bütçesi (GPU saati), hedef sayı, ilk deney. Plan bir bütçe ve bir hedef sayı koyar. Bu derste her araştırma sorusuna da bir bütçe ve sayısal bir beklenti yazacağız; yön değiştirme kararı bu ikisine dayanır.

**Soru 3.** Aynı ayar farklı tohumla farklı sonuç verir. Tek tohumla görülen küçük fark yalnız tohum gürültüsü olabilir. Bu yüzden birden çok tohumla ortalama ve standart sapma verilir. `tohum_sabitle(tohum)` Python `random`, NumPy ve (varsa) PyTorch üreteçlerini tek tohumdan kurar; aynı tohum aynı sayıları üretir. Bu derste tohum standart sapmasını kaba bir "sinyal var mı" eşiğine çevireceğiz. Tam istatistik Ders 0008'dedir.

#### Kendini sına

**Soru 1: c)** Doğru: Hamming'e göre problemi önemli yapan sonucu değil, makul bir saldırı yolunun olmasıdır. Zaman yolculuğu büyük ödül getirirdi ama saldırı yolu olmadığı için önemli değildir. Çok kişinin çalışması ve hızlı yayın Hamming'in ölçütü değildir.

**Soru 2: a)** Doğru: fikir odaklı araştırmada herkes aynı makaleleri okur ve benzer fikirlere ulaşır. "Hedefi fazla harfiyen almak" hedef odaklı araştırmanın tuzağıdır. Schulman'a göre fikir odaklı iş en iyi 1-2 kişiyle yürür; ekip büyümesi onun riski değildir.

**Soru 3: d)** Doğru: *P*₅ = 1 − 0,8⁵ = 1 − 0,32768 = 0,67232. 0,32768 hiç sinyal olmama olasılığıdır. 5×0,2 = 1,0 olasılıkları toplamak hatasıdır; olaylar ayrık değildir.

**Soru 4: b)** Doğru: *e* = 2×0,5×√(1/2 + 1/2) = 1,0. 0,8 < 1,0: sinyal yok. Bütçe bitmediği için yön değiştirilmez; Schulman'ın uyarısıyla deneyin ayrıntısı denetlenir ve tohum sayısı artırılabilir.

**Soru 5: c)** Doğru: üçüncü seçenekte X (gece IR), Y (gürültü artırması), Z (AP50), temel çizgi, sayısal beklenti ve bütçe vardır. Birinci evet/hayır sorusudur, metrik ve temel yoktur. İkinci bir hedeftir, soru değildir. Dördüncü koşul ve yöntem içermez.

### Konu 2: Makale yeniden üretme

#### Önce hatırla

**Soru 1.** Okur makaleyi sanal olarak yeniden kurar: yazarın varsayımlarıyla işi baştan yaratır ve kendi kurgusunu makaleyle karşılaştırır (Keshav, Bölüm 2.3). Böylece örtük varsayımları ve eksik deneyleri bulur. Bu ders aynı işin gerçek biçimidir: makaleyi kodla ve veriyle yeniden kurarsın. Kâğıt üstünde fark edilmeyen ayrıntılar (ör. değerlendirme protokolü) burada sayıya dönüşür.

**Soru 2.** Beş alan: kod ve ağırlık durumu, veri, hesap bütçesi (compute budget), hedef sayı, ilk deney. GPU saati *H* = *EN*/(3600 *v*): *E* epoch sayısı, *N* eğitim örneği sayısı, *v* saniyede işlenen örnek sayısı. *v* makaleden alınmaz; ilk deneyde ölçülür. Bu ders planı uygulamaya geçirir: hedef sayıya ne kadar yaklaşıldığını ölçer.

**Soru 3.** Tarih, soru, deney, sonuç, sonraki adım. Bu dersteki hata ayıklama günlüğü aynı fikrin dar bir biçimidir: belirti, hipotez, deney, sonuç (ve karar). Araştırma günlüğü "ne öğrenmek istiyorum" sorusunu izler; hata ayıklama günlüğü "neden makalenin sayısını alamıyorum" sorusunu izler.

#### Kendini sına

**Soru 1: b)** Doğru: aynı veri, farklı analiz (yeniden yazılmış kod) sağlamlıktır (Bölüm 2.1, Şekil 1). Yeniden üretme aynı veri ve aynı kod ister. Tekrarlama farklı veri ister. Genellenebilirlik hem veriyi hem analizi değiştirir.

**Soru 2: d)** Doğru: sayıyı üreten şey sürümü eşleşen koddur. Çelişki ayar dosyasına yazılır ve ucuz bir deneyle etkisi ölçülür; önemliyse sorun açılır. Ek, yöntemin sağlamlığını sınarken esas alınır. Ortalama ve varsayılan değer iki kaynağın hiçbirine dayanmaz.

**Soru 3: a)** Doğru: beklenen değer ln 100 = 4,6052. 41,7 bunun yaklaşık 9 katıdır: logit'ler büyüktür, softmax tek bir sınıfa yığılır. Bu derste ölçeksiz girdi 10 sınıfta 15,87 verdi. Henüz eğitim yapılmadığı için öğrenme oranı ve bölme nedeni olamaz.

**Soru 4: c)** Doğru: *ρ* = 100·98,5/99,0 = 99,49%. `e_b = 1,5`, *e*ₕ = 1,0; oran 1,5: %50 daha çok hata. *ρ* "neredeyse tam" der; hata oranı oranı farkın büyüklüğünü gösterir. 0,5 mutlak farktır; 1,01 doğrulukların oranıdır.

**Soru 5: b)** Doğru: bağımsız bir bölmede bir test örneğinin resmî eğitimde olma olasılığı *N*/*N*ₜₒₚ = 1347/1797 ≈ 0,75. Model bu örnekleri eğitimde gördü. Değerlendirmede tohum yoktur (ağırlık sabit). Önce bölmeyi resmî koddan al.

### Konu 3: Deney tasarımı ve ablation

#### Önce hatırla

**Soru 1.** Ortalama *x̄*, örneklem standart sapması *s* (*n* − 1 paydalı, NumPy'da `ddof=1`) ve gerekirse ortalamanın standart hatası *s*/√*n*. Yanına iki bilgi: tohum sayısı *n* ve "±" işaretinin neyi gösterdiği (standart sapma mı, standart hata mı). Bu derste ablation tablosunun her satırı bu kuralla yazılır; satırlar arası fark da aynı tohumlarda eşli olarak hesaplanır.

**Soru 2.** Soru biçimi: "X koşulunda Y yöntemi Z metriğini ne kadar değiştirir?". Günlük şablonu: tarih, soru, deney, sonuç, sonraki adım. Bu derste soru deney matrisinin ilk satırı olur; günlük girdisini betik kendisi yazar.

**Soru 3.** Belirti, hipotez, deney, sonuç. Resmî ağırlıkla değerlendirme, senin değerlendirme kodunun makaledeki sayıyı verdiğini gösterir; eğitim kodundan önce ölçüm kodunu doğrular. Bu dersin "aynı değerlendirme kodu" kuralı bunun devamıdır: bütün koşullar tek ve doğrulanmış bir değerlendirme fonksiyonundan geçer.

#### Kendini sına

**Soru 1: b)** Doğru: bu satırda *d*(*k*, *r*) = 2. Gözlenen fark σ ve L2'nin toplam etkisidir; ikisi ayrılamaz. Kaydırma bir değiştirme satırıdır ve yalnız artırma türünü değiştirir (*d* = 1). Kodun bozuk matris denetimi tam bu satırı reddeder.

**Soru 2: d)** Doğru: *y*₁₁ − *y*₀₁ = 4, *y*₁₀ − *y*₀₀ = 4; `D_AB = 0`, yani *c* = (80 − 84 − 83 + 87)/4 = 0. A'yı tamdan çıkarmak −4 verir; −3 B'yi çıkarmaktır (*y*₁₀ − *y*₁₁).

**Soru 3: a)** Doğru: *n* = 1 iken kütle *P̂*(*V* ≤ *v*) − *P̂*(*V* < *v*), yani her değerin ampirik olasılığıdır; toplam ortalamayı verir (makale, Bölüm 3.1). En büyük değer yalnız üst sınırdır: eğri *n* arttıkça ona yaklaşır.

**Soru 4: c)** Doğru: karar doğrulamada verilir; doğrulamaya göre referans kalır. Test sayısını görüp σ'yı değiştirmek testte seçim yapmaktır ve sayıyı yukarı yanlı yapar. Satırı silmek olumsuz sonucu gizlemektir. Yeni bir σ sorusu varsa yeni doğrulama ölçümüyle sorulur.

**Soru 5: b)** Doğru: *R* = 6·4·3 + 6·3 = 72 + 18 = 90 koşu; 90·2 = 180 dakika. 144 dakika son ölçüm koşularını unutur. Bütçe bunu kaldırmıyorsa önce ızgarayı daralt; tohum sayısı en son düşürülür.

### Konu 4: Deney sonuçlarının istatistiksel karşılaştırması

#### Önce hatırla

**Soru 1.** *x̄* = 91,2. Sapmaların kareleri toplamı 0,50. *s* = √(0,50/4) = 0,354. SE = *s*/√5 = 0,158. *s* tohumdan tohuma yayılımı ölçer; tohum sayısı artınca küçülmez. SE ortalamanın belirsizliğini ölçer; √*n* ile küçülür. Bu ders SE'yi bir güven aralığına çevirir.

**Soru 2.** Satır sırası, temel çizgi satırı, fark sütunu ve tohum sayısı. Tek değişken kuralı: her koşulda yalnız bir öğe değişir. Bu ders fark sütununa bir güven aralığı ve bir test adı ekler. Ayrıca tablodaki birçok satırın aynı temele karşı test edilmesini (çoklu karşılaştırma) düzeltir.

**Soru 3.** İki doğruluk aynı test örneklerinden hesaplanır; birbirine bağlıdır. Eşli yöntem (McNemar ya da eşli bootstrap) ortak kolay ve ortak zor örnekleri sadeleştirir; yalnız farkın belirsizliğini ölçer. Bu derste aynı fikri tohum düzeyine taşıyoruz: aynı tohumla eğitilen iki modelin farkı.

#### Kendini sına

**Soru 1: c)** Doğru: SE = 0,40/√5 = 0,179; `t_(4,0,975) = 2,776`; yarı genişlik 0,497. 1,96 ile 0,35 çıkar ve aralık %95'i tutmaz (kapsama yaklaşık %88). 0,18 yalnız SE'dir; aralık değildir.

**Soru 2: a)** Doğru: *σ*² + *σ*² − 2·0,9 *σ*² = 0,2 *σ*². 2*σ*² eşsiz (bağımsız) durumdur. Eşleme farkın varyansını on kat düşürür; aynı *n* ile çok daha dar aralık verir.

**Soru 3: d)** Doğru: *H*₀ altında 32 işaret atamasından yalnız biri "hepsi pozitif", biri "hepsi negatif"tir. İki yanlı *p* = 2/32. Büyüklükler sıraları belirler ama bu uç durumda p'yi değiştirmez. 1/32 tek yanlı değerdir.

**Soru 4: b)** Doğru: Holm: 0,01 ≤ 0,05/3 = 0,0167 ret; 0,02 ≤ 0,025 ret; 0,04 ≤ 0,05 ret. Bonferroni her p'yi 0,0167 ile karşılaştırır: yalnız 0,01 geçer. Holm, Bonferroni'nin reddettiğini her zaman reddeder ve daha fazlasını reddedebilir.

**Soru 5: c)** Doğru: AP küme düzeyidir; aynı görüntüdeki tespitler bağımlıdır ve TP/FP kararı görüntü içinde verilir. Görüntü başına AP'lerin ortalaması küme AP'sine eşit değildir (kodda 0,7908'e karşı 0,7701). Tohumlar ayrı bir belirsizlik kaynağıdır; birinin yerine ötekini koymak bir kaynağı yok sayar.

### Konu 5: Proje: bir makalenin ana sonucunu yeniden üretmek

#### Önce hatırla

**Soru 1.** *H* = *EN*/(3600 *v*): *E* epoch, *N* örnek sayısı, *v* saniyede işlenen örnek. En ucuz plan OC-SORT'tu: eğitim yok, DanceTrack-val tespitleri yaklaşık 0,29 GPU saati, izleyici CPU'da yaklaşık 38 saniye. RT-DETR 1× eğitimi 15,73, ConvNeXt-T 300 epoch eğitimi 250 GPU saatiydi. Bu derste ilk iş bu tabloya bakıp plan seçmektir.

**Soru 2.** Sıra: veri yükleme, başlangıç kaybı, tek batch ezberleme, resmî ağırlıkla değerlendirme (Aşama 3, Ders 0026'ya gönderme). Günlük alanları: belirti, hipotez, deney, sonuç. Bu derste kodun 2. bölümü bu dört alanı her kayıtta yazdırır.

**Soru 3.** `x̄ ± t_(0,975;n−1)s/√n`; *n* = 5 için `t_(0,975;4) = 2,776`. Üç karşılaştırmada Holm düzeltmesi uygulanır: p değerleri küçükten büyüğe sıralanır; *i*'inci p (*m* − *i* + 1) ile çarpılır; dizi azalmayacak biçimde düzeltilir; 1'in üstü 1'e kesilir.

#### Kendini sına

**Soru 1: b)** Doğru: *p* (*C* − 1)/*C* = 0,4·0,9 = 0,36. 0,40 rastgele sınıfın eski sınıfa eşit çıkabileceğini unutur. 0,04 "seçilip aynı kalma" olasılığıdır (0,4·0,1). 0,44 anlamsız bir toplamdır. Kod 3 tohumda %35,56 sayar.

**Soru 2: c)** Doğru: 2⁵ = 32 eşit olasılıklı işaret düzeni; en uç düzenin tek yönlü olasılığı 1/32 = 0,03125; iki yanlı test iki ucu sayar: 0,0625. 0,03125 tek yanlı değerdir. Bu yüzden 5 tohumla Wilcoxon hiçbir zaman *p* < 0,05 vermez.

**Soru 3: b)** Doğru: `h_g (d + 1) + C(h_g + 1) = 512·65 + 10·513 = 33 280 + 5130 = 38 410`. 33 280 yalnız ilk katmandır. 38 922 ilk katmanın sapmasını iki kez sayar. 1 209 866 CIFAR10 girdisiyle (*d* = 2352) Tablo 1'deki sayıdır.

**Soru 4: b)** Doğru: 391 adımda toplam çarpan 0,95 olmalı: `γ_(adım)^391 = 0,95`, yani `γ_(adım) = 0,95^(1/391) = 0,999869`. `0,95^(1/43)` harfiyen aktarımdır; sönüm 9 kat hızlanır. `0,95^(43/391)` senin bir epoch'undaki toplam çarpandır, adım başına değil. 0,95'i her adımda uygulamak öğrenme oranını birkaç yüz adımda sıfırlar.

**Soru 5: d)** Doğru: farklı veri ve farklı analiz aracı genellenebilirliktir (Bölüm 2.1). Yeniden üretilebilir aynı veri ve aynı araçtır. Tekrarlanabilir farklı veridir ama araç aynıdır. Sağlam aynı veri, farklı analizdir (ör. yeniden yazılmış kod).

## Ders özeti

- Hamming'in yüzde 10'u 40 saatlik haftada 4/40 = 0,10'dur. Hızlı deney hesabında *s* = 0,1 ile tam eğitim (*c* = 8) için *P*₂ = 0,19, küçük deney (*c* = 0,5) için *P*₄₀ ≈ 0,985219 çıkar; *g* = 0,9 için *n*\* = 22 gerekir.
- "Makale K" hedefi 97,87 ± 0,25'tir (*n* = 5). Küçültülmüş deney tam deneyin 0,00831'i kadar örnek geçişi harcar (%0,83) ve test doğruluğu %90,22 verir. Ağırlık sönümünde ek 10⁻⁴, resmî config 5·10⁻⁴ der; sayıyı üretmek için kodun değeri alınır.
- 2×2 tasarımda tamdan çıkarma 2,5, temele ekleme 3,0 gösterir; ablation tablosu yalnız birincisini verir. Eşli farkta aynı tohum kullanılır. Deney matrisi YAML'da önceden yazılır ve bütçelenir.
- Beş tohumda Welch testi *t* = 1,4142 ve *p* = 0,1955 verir; eşli t testi *T* = 9,4868 ve *p* = 0,000689 verir. Kesin Wilcoxon *p* = 2/32 = 0,0625'tir. Dört satırlı Holm üç satırı reddeder, Bonferroni yalnız birini.
- Beş tohumun eğitim doğruluğu ortalaması 99,986'dır; hedef 99,34 ise *R* = 100,65 çıkar. Ablation B'de ham *p* değerleri 0,00197, 0,3739 ve 0,00099'dur; Holm sonrası 0,0039, 0,3739 ve 0,0030 olur.

## Gezinme

- Önceki ders: Derin Öğrenme 9.1 — Makale okuma ve takip (yakında)
- Sonraki ders: Derin Öğrenme 9.3 — Açık kaynak ve Kaggle (yakında)
- Aşama dizini: [Derin Öğrenme 9 — Araştırma becerisi ve teknik yazarlık: dizin](https://rose-omer.github.io/ml-yol-haritasi/asama-9/index.html)
- Kod (depo): [https://github.com/rose-omer/ml-yol-haritasi](https://github.com/rose-omer/ml-yol-haritasi)

## Kaynaklar

Kaynak 1:  — Konu 1: Hamming, R. W. You and Your Research. Bell Communications Research Colloquium Seminar, 7 Mart 1986; metne döken J. F. Kaiser — [metin](https://www.cs.virginia.edu/~robins/YouAndYourResearch.html). Kullanılan yerler: önemli problem tanımı ve 10-20 problem; "Great Thoughts Time" (Cuma, zamanın yüzde 10'u); açık ve kapalı kapı; cesaret ve Shannon örneği; kusuru varlığa çevirme, problemi biraz değiştirme (Hamming'in yöntemi), tek problem yerine sınıf.

Kaynak 2:  — Konu 1: Schulman, J. An Opinionated Guide to ML Research. 24 Ocak 2020 (ilk yazım Aralık 2017, OpenAI Fellows) — [yazı](http://joschu.net/blog/opinionated-guide-ml-research.html). Bölümler: "Honing Your Taste", "Idea-Driven vs Goal-Driven Research", "Goal Driven Research: Restrict Yourself to General Solutions", "Aim High, and Climb Incrementally Towards High Goals", "Keep a Notebook, and Review It", "When to Switch Problems", "Personal Development".

Kaynak 3:  — Konu 1: Karpathy, A. A Survival Guide to a PhD. 7 Eylül 2016 — [yazı](https://karpathy.github.io/2016/09/07/phd/). Bölümler: "Research topics" (outer loop, taste, fertile ground, sublinear scaling of hardness, ambitious but with an attack, negative examples), "Writing papers" (core contribution, structure, laundry list, internal deadline 2 weeks prior), "Writing code" (release your code, think of the future you).

Kaynak 4:  — Konu 1: Keshav, S. How to Read a Paper. ACM SIGCOMM CCR 37(3), 2007 — okuma notu şablonunun dayanağı (Ders 0001); günlük şablonu aynı sabit alan ilkesini kullanır.

Kaynak 5:  — Konu 1: Aşama 3, Ders 0030 ([deney takibi ve yeniden üretilebilirlik](../../asama-3/lessons/0030-deney-takibi-yeniden-uretilebilirlik.html)): `tohum_sabitle` ve birden çok tohumla ortalama ve standart sapma.

Kaynak 6: [J. Pineau, P. Vincent-Lamarre, K. Sinha, V. Larivière, A. Beygelzimer, F. d'Alché-Buc, E. Fox, H. Larochelle. Improving Reproducibility in Machine Learning Research (A Report from the NeurIPS 2019 Reproducibility Program). arXiv:2003.12206, 2020](https://arxiv.org/abs/2003.12206) — Konu 2: Bölüm 1 (Baker 2016 anketi), Bölüm 2 (Raff 2019: %63,5; yazar yardımıyla %85, yardımsız %4; "raporlama sorunu"), Bölüm 2.1 ve Şekil 1 (yeniden üretilebilir, tekrarlanabilir, sağlam, genellenebilir), Bölüm 3 (kodun hata kopyalaması ve yeniden yazmanın değeri), Bölüm 4 (yeniden üretme yarışması, OpenReview, ReScience C), Bölüm 5 ve Ek Şekil 9 (ML yeniden üretilebilirlik kontrol listesi). Kontrol listesinin maddeleri yazarın sitesindeki sürüm 2.0 belgesinden doğrulandı: [ReproducibilityChecklist.pdf](https://www.cs.mcgill.ca/~jpineau/ReproducibilityChecklist.pdf). Konu 5: Bölüm 2.1 ve Şekil 1 (yeniden üretilebilir, tekrarlanabilir, sağlam, genellenebilir; s. 4), Bölüm 5 ve Şekil 4 (kontrol listesi soruları: ölçütün tanımı, hata çubukları, ortalama ve yayılım; s. 11-12), Şekil 9 (kontrol listesi sürüm 1.2).

Kaynak 7:  — Konu 3: Dodge, J., Gururangan, S., Card, D., Schwartz, R., Smith, N. A. Show Your Work: Improved Reporting of Experimental Results. EMNLP 2019. [arXiv:1909.03004](https://arxiv.org/abs/1909.03004) — Bölüm 3 ve 3.1: beklenen en iyi doğrulama başarımı, Denklem 1-8 (bu dersin türetmesi); Bölüm 3.2: bootstrap ile karşılaştırma; Bölüm 4.4: önceki raporlardaki bütçenin kestirimi (yaklaşık 18 GPU günü); Bölüm 5 ve Text Box 1: deney sonuçları kontrol listesi (hiperparametre sınırları, deneme sayısı, seçim yöntemi ve ölçütü). Not: Denklem 7'nin payda yazımı 1/*n*'dir; ampirik dağılım *N* gözlem üzerinden kurulduğu için bu derste ve kodda 1/*N* kullanıldı.

Kaynak 8:  — Konu 3: Henderson, P., Islam, R., Bachman, P., Pineau, J., Precup, D., Meger, D. Deep Reinforcement Learning that Matters. AAAI 2018. [arXiv:1709.06560](https://arxiv.org/abs/1709.06560) — "Random Seeds and Trials" bölümü ve Şekil 5 (aynı ayarla beşer tohumlu iki grup, t = −9,09; p = 0,0016); "Discussion and Conclusion" bölümü (temel çizginin özgün başarımı yakalayacak kadar ayarlanması, çok tohum, anlamlılık testi, bütün ayrıntıların raporlanması).

Kaynak 9:  — Konu 3: Bouthillier, X. ve ark. Accounting for Variance in Machine Learning Benchmarks. MLSys 2021. [arXiv:2103.03098](https://arxiv.org/abs/2103.03098) — Bölüm 1'deki üç öneri ve Bölüm 5 ("Our Recommendations: Good Benchmarks with a Budget"): varyans kaynaklarını rastgeleleştirme, çok veri bölmesi, ortalama yanında varyansı hesaba katma. Ayrıntısı Ders 0008'de.

Kaynak 10:  — Konu 3: Pineau, J. ve ark. Improving Reproducibility in Machine Learning Research (A Report from the NeurIPS 2019 Reproducibility Program). [arXiv:2003.12206](https://arxiv.org/abs/2003.12206) — kontrol listesinin sonuç maddeleri (Şekil 4 civarı, PDF s. 12): metrik tanımı, hata çubukları, merkezî eğilim ve yayılım.

Kaynak 11:  — Konu 3: Schulman, J. An Opinionated Guide to ML Research (2020). [joschu.net/blog/opinionated-guide-ml-research.html](http://joschu.net/blog/opinionated-guide-ml-research.html) — "Making Continual Progress" altında "Keep a Notebook, and Review" (günlük girdi, 1-2 haftalık gözden geçirme ve bölümleri) ve "When to Switch Problems"; "Personal Development" (yeniden üretmenin hızlı geri bildirimi). Yazının ayrıntılı anlatımı Ders 0005'tedir.

Kaynak 12: [Henderson ve ark. Deep Reinforcement Learning that Matters (AAAI 2018)](https://arxiv.org/abs/1709.06560) — Konu 4: "Random Seeds and Trials" bölümü ve Şekil 5 (aynı ayarla iki 5'li tohum grubu, *t* = −9,09, *p* = 0,0016; top-N seçimi uyarısı); "Reporting Evaluation Metrics" altında "Confidence Bounds" (bootstrap, Tablo 3), "Power Analysis" (bootstrap güç analizi), "Significance" (2 örneklem t, KS, bootstrap yüzde fark).

Kaynak 13: [Bouthillier ve ark. Accounting for Variance in Machine Learning Benchmarks (MLSys 2021)](https://arxiv.org/abs/2103.03098) — Konu 4: Bölüm 2 ve Şekil 1 (varyans kaynakları, `ξ_O`, `ξ_H`), Şekil 2 (binom modeli); Bölüm 4.1 ve Denklem 9 (*P*(*A* > *B*), *γ* = 0,75); Ek C.1 (rastgeleleştirme), C.2 (eşleme), C.3 ve Şekil C.1 (örnek sayısı).

Kaynak 14: [Dodge ve ark. Show Your Work: Improved Reporting of Experimental Results (EMNLP 2019)](https://arxiv.org/abs/1909.03004) — Konu 4: "Expected Validation Performance Given Budget" bölümü, Denklem 1-2 (*n* denemenin en iyisinin beklenen değeri).

Kaynak 15: [Demšar. Statistical Comparisons of Classifiers over Multiple Data Sets (JMLR 7, 2006)](https://jmlr.org/papers/v7/demsar06a.html) — Konu 4: Bölüm 3.1.2 (eşli t testi ve zayıflıkları), 3.1.3 (Wilcoxon: *R*⁺, *R*⁻, sıfır kuralı, normal yaklaşım, Tablo 2 örneği), 3.2 (aile boyu hata), 3.2.2 (Holm, Hochberg, Hommel; dipnot 1).

Kaynak 16: [Zhang, Bengio, Hardt, Recht, Vinyals. Understanding Deep Learning Requires Rethinking Generalization (ICLR 2017)](https://arxiv.org/abs/1611.03530) — Konu 5: Bölüm 2 ve 2.1 (rastgeleleştirme testi, etiket bozma tanımı, s. 3-5), Şekil 1 (öğrenme eğrileri, yakınsama yavaşlaması, genelleme hatası, s. 4), Bölüm 3 ve Tablo 1 (MLP 1×512 satırları, s. 6), Ek A (deney kurulumu: ön işleme, SGD, momentum 0,9, öğrenme oranı 0,01, epoch başına 0,95; s. 12), Ek E ve Tablo 4 (açık düzenlileştirmeyle rastgele etiket, s. 14-15).

Kaynak 17: [Cao, Pang, Weng, Khirodkar, Kitani. Observation-Centric SORT: Rethinking SORT for Robust Multi-Object Tracking (CVPR 2023)](https://arxiv.org/abs/2203.14360) — Konu 5: Tablo 5 (ORU, OCM, OCR ablation'ı, DanceTrack-val HOTA). Sayılar Ders 9.1, Konu 4'teki okumadan alındı.

Kaynak 18: [Luiten ve ark. HOTA: A Higher Order Metric for Evaluating Multi-Object Tracking (IJCV 2021)](https://arxiv.org/abs/2009.07736) — Konu 5: HOTA, DetA, AssA tanımı. Kodumuz TrackEval'in `hota.py` algoritmasını izler; TrackEval bu ortamda kurulu değildir, karşılaştırma yapılmadı.

Kaynak 19: [Deisenroth, Faisal, Ong. Mathematics for Machine Learning](https://mml-book.github.io/book/mml-book.pdf) — Konu 5: Bölüm 5.1.1, Denklem 5.7-5.8 (Taylor polinomu ve serisi; başlangıç kaybı açılımında *e*ᵘ ve ln(1 + *x*)).

Takıldığın adımı yorumlara yaz; ders numarasını ve adımı belirt.
