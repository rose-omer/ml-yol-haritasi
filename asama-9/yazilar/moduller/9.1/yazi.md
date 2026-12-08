# Derin Öğrenme 9.1 — Makale okuma ve takip: üç geçiş, takip kaynakları, hakem süreci, CVPR projesi

Derin Öğrenme Türkçe · Aşama 9 · Ders 9.1 · Okuma süresi: yaklaşık 169 dk

**Bu dersin sonunda:**

- Bir ML makalesini Keshav'ın üç geçişli yöntemiyle okur, birinci geçişin sonunda beş soruyu yanıtlar, ikinci geçişte bir tablonun hata çubuklarını sayıyla denetler, üçüncü geçişte örtük varsayımları ve eksik deneyleri listeler, haftalık okuma bütçeni dakika olarak hesaplarsın.
- arXiv kategorisini, günlük listesini ve sürümlerini doğru okur, Hugging Face Papers, alphaXiv ve OpenReview'u ayrı süzgeçler olarak kullanır, Papers with Code'un kapanmasıyla neyin kaybolduğunu bilir, günlük 10 dakikalık bir takip düzeni kurar, süzgecini kesinlik ve duyarlılıkla ölçersin.
- Altı büyük ML ve görü konferansının yıllık döngüsünü resmî takvimden okur, son tarihi Türkiye saatine çevirir, çift kör kurallarına uyan bir başvuru hazırlar, kabul oranının ve hakem tutarlılığının ne söyleyip ne söylemediğini olasılıkla hesaplarsın.
- Kendi alanından üç CVPR makalesini gerekçeyle seçer, her birini üç geçişle okur, tablodaki sayılardan metnin iddiasını yeniden hesaplar, her makale için bir sayfalık özet ve GPU saatiyle bütçelenmiş bir yeniden üretme planı yazarsın.
- Her konunun Python kodunu çalıştırır; denetim betiğinin ve arXiv API'den okuma listesi çeken betiğin çıktısını elle hesapladığın sayılarla karşılaştırırsın.

## Bu derste

- Konu 1: Üç geçişli makale okuma
- Konu 2: Makale takip kaynakları
- Konu 3: Konferanslar ve hakem süreci
- Konu 4: Proje: üç CVPR makalesini Keshav yöntemiyle okumak

## Konu 1: Üç geçişli makale okuma

### Önce hatırla

Önceki aşamalardan üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 (Aşama 3, Ders 0012): Makaledeki AdamW ile PyTorch'taki `torch.optim.AdamW` aynı sönüm katsayısında aynı adımı atar mı?

**Soru 2.** Soru 2 (Aşama 3, Ders 0030): Bir tabloda "80,57 ± 0,14 (3 tohum)" yazıyor. "± 0,14" neyi gösterir? Ortalamanın belirsizliği bu kadar mıdır?

**Soru 3.** Soru 3 (Aşama 3, Ders 0026): Yeni bir mimari, eski temel çizgiyi (baseline) 2 puan geçiyor. Temel çizgi 90 epoch eski reçeteyle, yeni mimari 300 epoch modern reçeteyle eğitilmiş. Fark mimariden mi gelir?

### Neden gerekli

Keshav'a göre tipik bir araştırmacı yılda yüzlerce saat makale okur (Bölüm 1). Bu beceri nadiren öğretilir. Yeni başlayan, deneme yanılmayla öğrenir ve çok zaman kaybeder.

Mühendis için sorun daha somuttur. Her hafta yeni bir tespit, takip ya da omurga makalesi çıkar. Hepsini baştan sona okuyamazsın. Bir makaleyi ürüne almadan önce de şu soruları yanıtlaman gerekir:

- Bu makale benim problemimle ilgili mi? (5-10 dakikada karar)
- İddia ettiği kazanç gerçek mi, yoksa zayıf bir temel çizgiden mi geliyor?
- Yeniden üretmek için gereken her ayar makalede var mı?

Üç geçişli yöntem (three-pass approach) bu soruları sıraya koyar. Her geçişin bir hedefi, bir süresi ve bir çıktısı vardır. 1. ve 2. geçişin sonunda "bırak, sonra dön ya da devam et" kararı verilir. Böylece zamanını en çok işine yarayan makaleye harcarsın.

Bu ders aşamanın temelidir. Ders 0002 makaleleri nereden bulacağını, Ders 0003 konferans ve hakem sürecini, Ders 0004 bu yöntemi üç makalede uygulamayı işler.

### Sezgi

Bir makaleyi haritaya bakar gibi oku. Önce ülkeyi görürsün (birinci geçiş), sonra şehirleri ve yolları (ikinci geçiş), en son sokakları (üçüncü geçiş). Sokaktan başlarsan, doğru şehirde olup olmadığını geç anlarsın. Keshav bunu "ayrıntılarda boğulmadan önce kuşbakışı görmek" diye özetler (Bölüm 4).

![Üç geçişli okumanın adımları, süreleri ve çıktıları](gorsel/k1-sek-01.png)

*Şekil 1. Üç geçiş. Her geçiş bir öncekinin üstüne kurulur ve kendi çıktısını verir. Süreler Keshav'ın Bölüm 2.1-2.3'teki değerleridir.*

Geçişler bir huni gibi çalışır. Çok makale birinci geçişe girer; azı ikinciye, çok azı üçüncüye geçer. Üçüncü geçiş pahalıdır: yeni bir okurda birinci geçişin yaklaşık 24-30 katı sürer (4-5 saat / 10 dakika). Bu yüzden huninin daralması bilinçli bir karardır, tembellik değildir.

ML makalesinde bir ek sezgi daha var: *makale bir iddiadır, tablo kanıttır, ek (appendix) kanıtın ayrıntısıdır.* Özet iddiayı söyler. Kanıtın gücünü yalnız tabloyu ve eki okuyan görür. Elle örnekte bunu ConvNeXt'in Ek C'sindeki bir tabloyla sayıyla göreceğiz.

### Yöntem: adım adım

Bu derste ispat yok; bir yöntem var. Her adımı Keshav'ın makalesindeki bölüm numarasıyla veriyorum. Sayısal ölçütleri (hata çubuğu oranı, bütçe, ortak kaynak sayımı) türetiyorum; kod bunları doğrular.

#### 1. Birinci geçiş: kuşbakışı (5-10 dakika)

Amaç: makalenin genel fikrini almak ve devam edip etmeme kararı vermek (Keshav, Bölüm 2.1). Adımlar:

1. **Başlık, özet (abstract) ve girişi dikkatle oku.** Girişin son paragrafı çoğu ML makalesinde katkı listesidir. Onu ayrıca işaretle.
2. **Bölüm ve alt bölüm başlıklarını oku; gerisini atla.** Başlıklar makalenin iskeletidir. ConvNeXt'te 2.1-2.6 başlıkları (eğitim teknikleri, makro tasarım, ResNeXt'leştirme, ters darboğaz, büyük çekirdek, mikro tasarım) yöntemin bütün yol haritasını verir.
3. **Sonuç (conclusion) bölümünü oku.** Yazarın kendi özetidir. Girişle karşılaştır: aynı iddia mı?
4. **Kaynakçaya göz at.** Okuduklarını zihnen işaretle. Çok kaynağı tanıyorsan makale senin alanındadır; hiçbirini tanımıyorsan önce arka plan gerekir.

Birinci geçişin sonunda beş soruyu yanıtlayabilmelisin. Keshav bunlara "beş C" der:

![Tablo](gorsel/k1-tab-01.png)

Bu yanıtlarla durabilirsin. Keshav üç durma nedeni sayar: konu seni ilgilendirmez, alanı anlamak için yeterli bilgin yoktur ya da yazarlar geçersiz varsayım yapar. Birinci geçiş, alanın dışında ama bir gün işe yarayabilecek makaleler için yeterlidir.

Keshav bir yazar uyarısı da ekler: hakemlerin ve okurların çoğu makaleye tek geçiş yapar. Başlıklar tutarlı, özet kısa ve kapsamlı olmalıdır. Beş dakikada ana fikri anlatamayan makale büyük olasılıkla okunmaz. Bu uyarı Ders 0012'deki yazı kurallarının da temelidir.

> **Sonuç: birinci geçiş.** Başlık + özet + giriş, bölüm başlıkları, sonuç, kaynakça. Süre 5-10 dakika. Çıktı: beş sorunun yanıtı ve devam kararı.

#### 2. İkinci geçiş: içerik (en çok 1 saat)

Amaç: içeriği kavramak, ama ispat gibi ayrıntılara girmemek (Keshav, Bölüm 2.2). Okurken kilit noktaları yaz, kenara not al.

1. **Şekil, diyagram ve grafikleri dikkatle incele.** Keshav özellikle grafiklere dikkat çeker: eksenler doğru adlandırılmış mı? Sonuçlar hata çubuğuyla (error bar) verilmiş mi, yani sonuç istatistiksel olarak anlamlı mı? Ona göre bu tür hatalar aceleye getirilmiş işi iyi işten ayırır.
2. **Okunmamış ilgili kaynakları işaretle.** Bu, makalenin arka planını öğrenmenin iyi bir yoludur. İşaretlediğin kaynaklar okuma kuyruğuna girer (adım 7).

ML makalesinde bir tabloyu okurken şu listeyi uygula:

- **Ölçüt ve yön:** metrik ne (top-1, mAP, FID)? Büyük mü iyi, küçük mü?
- **Hangi küme:** doğrulama mı, test mi? Ayar kararları hangi kümede verilmiş?
- **Temel çizgi satırı:** hangisi? Aynı reçeteyle mi eğitilmiş, yoksa başka makaleden mi kopyalanmış?
- **Maliyet sütunu:** parametre, FLOP, gecikme ya da epoch eşit mi? Eşit değilse kazanç neye karşı?
- **Belirsizlik:** ± var mı? Kaç tohum? ± standart sapma mı, standart hata mı?
- **Farkın büyüklüğü:** fark, belirsizliğin kaç katı? (Adım 2'nin sayısal ölçütü aşağıda.)

**Sayısal ölçüt: farkın standart hatası.** İki satır olsun: ortalamalar *x̄*₁, *x̄*₂, standart sapmalar *s*₁, *s*₂, her biri *n* tohumla. Varsayımlar: her tohum bağımsız bir koşudur ve iki satırın koşuları birbirinden bağımsızdır.

![Türetme kartı: 2. İkinci geçiş: içerik (en çok 1 saat)](gorsel/k1-tur-01.png)

*Türetme kartı: İkinci geçiş: içerik (en çok 1 saat) (adımlar numaralı, sonuç kutusu en altta).*

İkinci geçişin sonunda makalenin ana fikrini, kanıtıyla birlikte başkasına özetleyebilmelisin. Bu düzey, ilgilendiğin ama tam uzmanlık alanında olmayan makale için yeterlidir. Makaleyi hâlâ anlamıyorsan Keshav üç seçenek verir: (a) bir kenara koy, (b) arka plan okuyup sonra dön, (c) direnip üçüncü geçişe geç. Anlamamanın nedeni konu yeniliği, bilinmeyen teknik, kötü yazım ya da yorgunluk olabilir.

#### 3. Üçüncü geçiş: sanal yeniden kurma

Amaç: makaleyi derinlemesine anlamak; hakemsen bu geçiş zorunludur (Keshav, Bölüm 2.3). Anahtar fikir: makaleyi *sanal olarak yeniden kurmak* (virtually re-implement). Yazarlarla aynı varsayımları yapıp işi kafanda yeniden yaratırsın. Kendi kurgunu gerçek makaleyle karşılaştırınca yenilikleri, gizli zayıflıkları ve örtük varsayımları kolayca görürsün.

1. **Her ifadedeki her varsayımı belirle ve sorgula.** "Bu cümle hangi koşulda doğru?" diye sor.
2. **Bir fikri sen nasıl sunardın, düşün.** Gerçekle sanalın karşılaştırması ispat ve sunum tekniklerini gösterir; bunları kendi araç kutuna eklersin.
3. **Gelecek iş fikirlerini not al.**

Süre: yeni başlayan için 4-5 saat, deneyimli okur için yaklaşık 1 saat. Geçişin sonunda makalenin bütün yapısını ezberden kurabilmeli, güçlü ve zayıf yanlarını söyleyebilmelisin. Özellikle şunları bulabilmelisin: örtük varsayımlar, ilgili çalışmalara eksik atıflar, deney ya da çözümleme tekniklerindeki olası sorunlar.

ML makalesinde "sanal yeniden kurma" somut bir iştir: eğitim betiğini kâğıda yazmaya çalışırsın. Yazamadığın her satır bir boşluktur. Tipik eksik deney ve örtük varsayım türleri:

- **Tohum:** ana tablo tek tohum mu? Kazanç, tohum varyansından büyük mü?
- **Ayar çabası:** önerilen yöntem için 50 deneme, temel çizgi için varsayılan ayar mı?
- **Bileşen ayrıştırma:** iki yenilik birlikte mi eklendi? Her birinin tek başına etkisi ölçülmüş mü? (Ablation, Ders 0007.)
- **Ölçek:** yalnız bir model boyutunda mı denendi? Sonuç küçük ve büyük modelde aynı mı?
- **Dağılım:** yalnız ImageNet mi? Başka veri ya da görevde (tespit, bölütleme, video) geçerli mi?
- **Maliyet:** FLOP eşit, ama gecikme ve bellek eşit mi?

> **Sonuç: üçüncü geçiş.** Makaleyi yazarın varsayımlarıyla kafanda yeniden kur, gerçeğiyle karşılaştır. Çıktı: örtük varsayımlar, eksik atıflar, eksik deney listesi, gelecek iş fikirleri.

#### 4. ML makalesine uyarlama

Keshav'ın yöntemi bütün alanlar içindir. ML makalesinde iki denetim ekliyoruz.

**(a) Yöntem bölümünde denklem ile kod karşılığı.** Resmî kod varsa, yöntemdeki her denklemi koddaki bir fonksiyona ya da satıra eşle. Bir tablo kur:

![Tablo](gorsel/k1-tab-02.png)

Eşleşmeyen satır iki şeyden biridir: makalede yazım kolaylığı (gösterim farkı) ya da gerçek fark. Gerçek farksa, tablodaki sayıları hangisinin ürettiğini not et. Ek ile resmî kod çelişince karar kuralı Ders 0006'dadır.

**(b) Deney bölümünde temel çizgi ve ayar çabası denetimi.** Dört soru sor:

1. **Temel çizgi aynı reçeteyle mi eğitildi?** ConvNeXt bunu doğru yapar: önce ResNet-50'yi modern reçeteyle yeniden eğitir (%76,1 → %78,8, Bölüm 2.1) ve bütün modernleştirme adımlarında bu sabit reçeteyi kullanır. Kazançlar 78,8'e karşı ölçülür, 76,1'e karşı değil.
2. **Hesap bütçesi eşit mi?** ConvNeXt her adımı FLOP ile birlikte verir (Tablo 10'da GFLOPs sütunu). FLOP artan bir adımın kazancı kısmen kapasiteden gelir.
3. **Ayar çabası eşit mi?** Dodge ve ark. (2019, Özet) yalnız test skorunun hangi modelin iyi olduğuna karar vermek için yetersiz olduğunu gösterir: sonuç, hiperparametre deneme sayısına (hesap bütçesine) bağlıdır ve bütçe değişince karşılaştırmanın yönü değişebilir. Makale her model için kaç deneme yapıldığını söylemiyorsa bunu eksik bilgi olarak yaz. Beklenen doğrulama başarımı yöntemi Ders 0007-0008'de gelir.
4. **Sayılar başka makaleden mi kopyalandı?** Kopyalanan sayının değerlendirme protokolü (çözünürlük, kırpma, test kümesi sürümü) farklı olabilir. Tablodaki köşeli parantezli atıf ("[45]") bunun işaretidir.

**Dikkat: ConvNeXt'in kendi denetimi.** ConvNeXt modernleştirme adımlarında temel çizgiyi doğru kurar. Ama son satırdaki Swin-T değeri (81,30) ± içermez ve "[45]" atıfıyla Swin makalesinden alınmıştır (Ek C, Tablo 10). Yani tablonun son karşılaştırması, öteki satırlarla aynı tohum düzeninde değildir. Bunu bir okuma notu olarak yaz; hata diye değil, sınır diye.

#### 5. Kaynakça üzerinden literatür taraması

Keshav literatür taramasını (literature survey) üç adımda yapar (Bölüm 3):

1. **3-5 yeni makale bul.** Bir akademik arama motoru (Keshav: Google Scholar ya da CiteSeer) ve iyi seçilmiş anahtar kelimeler kullan. Her makaleye bir geçiş yap; sonra ilgili çalışmalar (related work) bölümlerini oku. Orada yakın işlerin kısa özetini, belki bir derleme (survey) makalesi bulursun. Derleme varsa onu oku; iş biter.
2. **Ortak kaynakları ve tekrarlanan yazar adlarını bul.** Kaynakçalarda birden çok kez geçen makaleler alanın anahtar makaleleridir; tekrarlanan adlar anahtar araştırmacılardır. Anahtar makaleleri indir, bir kenara koy. Anahtar araştırmacıların sayfalarına bak: son yayınlarını nerede yaptıkları, alanın üst konferanslarını gösterir.
3. **Üst konferansların son bildirilerini tara.** Hızlı bir tarama, yüksek kaliteli yeni işleri bulur. Bunlar ve ayırdığın makaleler taramanın ilk sürümüdür. Hepsine iki geçiş yap. Hepsi senin bulmadığın bir anahtar makaleye atıf yapıyorsa onu da al ve oku; gerektikçe yinele.

![Keshav'ın literatür tarama akışı](gorsel/k1-sek-02.png)

*Şekil 2. Keshav'ın literatür tarama akışı (Bölüm 3). Mavi kutular üç adımın başlangıcıdır. Derleme makalesi bulunursa iş erken biter; bulunmazsa ortak kaynaklar alanın çekirdeğini gösterir.*

**Ortak kaynak sayımı.** *K*₁, *K*₂, *K*₃ üç makalenin kaynakça kümeleri olsun. Her kaynak *r* için kaç kaynakçada geçtiğini say:

![Formül: c(r) = \sum_{i=1}^{3} \mathbf{1}[r \in K_i]](gorsel/k1-form-01.png)

*c*(*r*) = 3 olanlar en güçlü adaylardır; *c*(*r*) = 2 olanlar ikinci sıradır. İki denetim formülü kullanacağız:

![Türetme kartı: 5. Kaynakça üzerinden literatür taraması](gorsel/k1-tur-02.png)

*Türetme kartı: Kaynakça üzerinden literatür taraması (adımlar numaralı).*

Pratik sorun eşlemedir: aynı makale iki kaynakçada farklı yazılır. "K. He" ile "Kaiming He", arXiv yılı ile konferans yılı, "pre-training" ile "pretraining" aynı şeydir. Kod bu yüzden anahtar olarak *ilk yazarın baş harfi + soyadı* ve *başlığın ilk üç kelimesini* (harf ve rakam dışı karakterler atılmış) kullanır. Yılı anahtara koymaz; neden koymadığını kod çıktısı gösterir.

> **Sonuç: literatür taraması.** 3-5 makale → bir geçiş + ilgili çalışmalar → derleme yoksa ortak kaynaklar ve tekrarlanan yazarlar → üst konferansların son bildirileri → iki geçiş, yinele. Denetim: Σᵢ |*K*ᵢ| = Σᵣ *c*(*r*) ve içerme-dışarma.

#### 6. Makale okuma notu şablonu

Her okumanın sonunda tek sayfalık bir not yaz. Beş başlık kullan; bu biçim Medium'daki "Makale Okuyorum" dizisinin de biçimidir. Her not doğrudan bir yazı taslağına dönüşür.

![Tablo](gorsel/k1-tab-03.png)

Notun başına künyeyi (başlık, yazarlar, yıl, arXiv kimliği), geçiş sayısını ve her geçişin süresini yaz. Süreler bütçe hesabının verisidir (adım 7) ve Ders 0004'ün ölçülecek çıktısıdır. Markdown şablonu Kod bölümündedir.

#### 7. Okuma kuyruğu ve haftalık okuma bütçesi

Okuma kuyruğu, her makalenin durumunu tutan basit bir listedir. Durumlar: *gelen* → *1. geçiş* → *2. geçiş* → *3. geçiş* → *arşiv*; her aşamadan *bırakıldı* durumuna da çıkılabilir. Gelen makaleler Ders 0002'deki takip kaynaklarından ve ikinci geçişte işaretlenen kaynaklardan gelir.

**Bütçe hesabı.** *T*ₘₐₓ haftalık okuma süren (dakika), *t*₁, *t*₂, *t*₃ geçiş başına süreler, *n*₁, *n*₂, *n*₃ o hafta her geçişe giren makale sayısı olsun.

![Türetme kartı: 7. Okuma kuyruğu ve haftalık okuma bütçesi](gorsel/k1-tur-03.png)

*Türetme kartı: Okuma kuyruğu ve haftalık okuma bütçesi (adımlar numaralı, sonuç kutusu en altta).*

### Elle örnek

#### Örnek 1: ConvNeXt'te çekirdek boyutu kararı (ikinci geçiş)

ConvNeXt'in ana metni (Bölüm 2.5) şunu söyler: çekirdek boyutu 3×3'ten 7×7'ye çıkınca doğruluk %79,9'dan %80,6'ya çıkar; kazanç 7×7'de doyar. Bu, özeti ve şekli okuyanın göreceği iddiadır. Ana metindeki Şekil 2 çubuk grafiktir; başlığı ayrıntılı sonuçların ekte olduğunu söyler. Ayrıntılı sayılar Ek C'deki Tablo 10'dadır; ResNet-50 rejiminde her sayı 3 tohumun ortalaması ± standart sapmasıdır.

![Tablo](gorsel/k1-tab-04.png)

Ara sonuçlar (√3 = 1,7321):

- 3×3 → 5×5: fark 80,35 − 79,92 = 0,43. `SE_Δ = √(0,0462^2 + 0,0462^2) = √(0,002133 + 0,002133) = √(0,004267) = 0,0653`. *z* = 0,43/0,0653 = 6,58. Açık kazanç.
- 5×5 → 7×7: fark 0,22. `SE_Δ = √(0,002133 + 0,006533) = √(0,008667) = 0,0931`. *z* = 0,22/0,0931 = 2,36. Kaba eşiğin hemen üstünde.
- 7×7 → 9×9: fark 0,00. *z* = 0. Ayırt edilemez.
- 9×9 → 11×11: fark −0,10. `SE_Δ = √(0,0012 + 0,004033) = √(0,005233) = 0,0723`. *z* = −1,38. Ayırt edilemez.

***s*'nin tanımı.** Makale *s*'yi *n* ile mi *n* − 1 ile mi hesapladığını söylemez. *n* ile hesapladıysa düzeltme çarpanı √(3/2) = 1,2247'dir. 5×5 → 7×7 için *z* = 2,36/1,2247 = 1,93; eşiğin altına düşer.

**Okuma.** "7×7'de doyum" iddiası tabloyla tutarlıdır: 7, 9 ve 11 arasında ayırt edilebilir fark yok. Ama "7×7, 5×5'ten iyidir" iddiası sınırdadır: 3 tohumla *z* 1,93 ile 2,36 arasında, *s*'nin tanımına bağlı. Kararı yalnız doğruluk vermiyor olabilir; FLOP sütunu 5×5'te 4,10, 7×7'de 4,15 GFLOPs'tur, yani maliyet neredeyse aynıdır. İkinci geçiş notuna şunu yaz: "7×7 seçimi makul; 5×5'e göre kazanç 3 tohumda sınırda. Kendi verimde 5×5 ve 7×7'yi birlikte dene." Bu not, yalnız özeti okuyanın göremeyeceği bir bilgidir.

#### Örnek 2: Haftalık okuma bütçesi

Haftada *T*ₘₐₓ = 420 dakika (günde 1 saat). *t*₁ = 10 dk (Keshav'ın üst sınırı), *t*₂ = 60 dk. Hafta başına *n*₃ = 1, *n*₂ = 2.

- **Yeni okur** (*t*₃ = 240 dk, Keshav'ın 4-5 saatinin alt ucu): kalan süre 420 − 2·60 − 1·240 = 420 − 120 − 240 = 60 dk. *n*₁ = ⌊60/10⌋ = 6. Denetim: *T* = 6·10 + 2·60 + 1·240 = 60 + 120 + 240 = 420. Koşul *n*₁ = 6 ≥ *n*₂ = 2 sağlanır. Derin okumanın payı 240/420 = 0,571.
- **Deneyimli okur** (*t*₃ = 60 dk): kalan 420 − 120 − 60 = 240 dk. *n*₁ = ⌊240/10⌋ = 24. *T* = 240 + 120 + 60 = 420. Pay 60/420 = 0,143.

Aynı bütçede deneyimli okur dört kat fazla makaleyi birinci geçişten geçirir (24'e karşı 6). Fark tamamen *t*₃'ten gelir. Yıllık toplam (48 hafta): 48·420/60 = 336 saat. Bu, Keshav'ın "yılda yüzlerce saat" tahminiyle uyumludur.

#### Örnek 3: Üç küçük kaynakçada ortak kaynak

`K_A = {R1, R2, R3, R4}`, `K_B = {R2, R3, R5}`, `K_C = {R3, R4, R5, R6}`.

- Sayım: *c*(*R*1) = 1, *c*(*R*2) = 2 (A, B), *c*(*R*3) = 3, *c*(*R*4) = 2 (A, C), *c*(*R*5) = 2 (B, C), *c*(*R*6) = 1.
- Üçünde ortak: {*R*3}. Tam ikisinde: {*R*2, *R*4, *R*5}.
- Toplam eşitliği: Σᵢ |*K*ᵢ| = 4 + 3 + 4 = 11. Σᵣ *c*(*r*) = 1 + 2 + 3 + 2 + 2 + 1 = 11. Eşit.
- İçerme-dışarma: `|K_A ∩ K_B| = |{R2, R3}| = 2`, `|K_A ∩ K_C| = |{R3, R4}| = 2`, `|K_B ∩ K_C| = |{R3, R5}| = 2`, üçlü kesişim 1. Birleşim = 11 − (2 + 2 + 2) + 1 = 6. Elle liste: {*R*1, …, *R*6}, 6 eleman. Eşit.

Okuma önceliği: önce R3, sonra R2, R4, R5. R1 ve R6 yalnız bir makalenin özel bağlamıdır.

### Kod: denetim betiği ve okuma şablonu

Müfredatta bu dersin kodu yoktur. Yine de elle örneklerin sayısı bir betikle doğrulanır ve aynı betik gerçek üç makalenin kaynakçasında ortak kaynak arar. Betiğin son bölümü Keshav'ın Bölüm 3'teki ikinci adımını otomatikleştirir. Bölümün sonunda okuma notu şablonu ve geçiş kontrol listesi var.

**Neden bu üç makale?** Swin (arXiv 2103.14030), MAE (arXiv 2111.06377) ve ConvNeXt (arXiv 2201.03545) aynı soruya bakar: 2021-2022'de görü omurgası (backbone) nasıl kurulmalı ve nasıl eğitilmeli? Üçü de Aşama 5'te ayrı ders olarak işlenir (Ders 0009, 0012, 0007). Metinleri `asama-5/kaynaklar/metin/` altındadır ve üçünün kaynakçası numaralı ("[1] …") biçimdedir; ayrıştırma basit kalır. "Bu alana yeni giren biri olsaydım hangi makaleleri okumalıydım?" sorusunun cevabı, üç kaynakçanın kesişimidir.

Çalıştırma (proje kökünden; metin dosyaları git'e girmez, önce Aşama 5 kaynak metinleri yerel olarak bulunmalıdır):

```
asama-2/.venv/Scripts/python.exe asama-9/kod/0001_ortak_kaynak.py
```

Fonksiyonlar ve satırlar:

- `hata_cubugu()`: Tablo 10'un beş satırını elle yazar (değerler Ek C'den). Her satır için SE = *s*/√*n* basar. `zip(satir, satir[1:])` komşu satır çiftlerini üretir. Her çift için fark, `SE_Δ = √(s_1^2/n + s_2^2/n)` ve *z* hesaplanır; |*z*| ≥ 2 kaba eşiğiyle karar yazılır. Son satır √(*n*/(*n* − 1)) düzeltmesini 5×5 → 7×7 çiftine uygular.
- `butce()`: *t*₁ = 10, *t*₂ = 60 sabit; iki okur tipi için *t*₃ 240 ve 60. `kalan = Tmax - n3*t3 - n2*t2` derin okumadan artan süredir; `floor(kalan / t1)` *n*₁'dir. Sonra *T* yeniden toplanır ve *T*ₘₐₓ'a eşit mi diye gözle denetlenir; derin okumanın payı ve 48 haftalık toplam basılır.
- `kucuk_ornek()`: Örnek 3'ün üç kümesi. `Counter` her kaynağın kaç kümede geçtiğini sayar; bu, *c*(*r*)'nin tanımıdır.
- `kaynakca_girdileri(yol)`: metni okur; boş (`\x00`) karakterleri ve "=== SAYFA n ===" işaretlerini atar. Son "References" başlığından sonrasını alır. Sonra `[1]`, `[2]`, … numaralarını *sırayla* arar; sıradaki numara bulunamayınca durur. Sıralı arama, ekteki "[36]" gibi metin içi atıfların girdi sanılmasını önler. Her girdide yalnız sayıdan oluşan satırlar (sayfa numarası) silinir, satır sonu tirelemesi birleştirilir ("Zis-\nserman" → "Zisserman"; büyük harfle devam ederse tire korunur: "Jean-Baptiste"). Son girdi ilk boş satırda kesilir.
- `sade(x)`: PDF'ten gelen ayrık aksanları ("H´enaff") siler, Unicode NFKD ayrıştırmasıyla birleşik aksanları atar ("Dollár" → "Dollar").
- `coz(g)`: yazar listesinin sonunu "küçük harften sonra gelen ilk nokta" olarak bulur. Bu kural "K. He" gibi baş harfli adlarda bölmez (nokta büyük harften sonradır), "Hinton." ya da "et al." sonunda böler. Yazar kısmında ":" ya da girdinin herhangi bir yerinde "http" varsa girdi bir web sayfası ya da depodur; atlanır. Kural tektir: URL içeren her girdi atlanır (yazarlı depo da). Her ad "baş harf. soyad" biçimine indirgenir; tek kelimelik yazar ("Anonymous") ad sayılmaz ve girdi atlanır. Başlık, yazarlardan sonraki ilk cümledir; anahtar = (küçük harfe çevrilmiş ilk yazar, başlığın harf-rakam dışı karakterleri atılmış ilk üç kelimesi). Küçük harf, "MMSegmentation Contributors" ile "MMSegmentation contributors" gibi yazım farklarını birleştirir. Yıl yalnız görüntüleme içindir; arXiv kimlikleri (`2106.08254` gibi) önce silinir, yoksa "2106" yıl sanılır.
- `gercek_kaynakcalar()`: üç kaynakçayı ayrıştırır. Denetim: ayrıştırılan girdi sayısı, makaledeki son kaynak numarasına (85, 72, 92) eşit mi? Sonra *c*(*r*) sayılır; Venn bölgeleri, üçünde ortak liste, yılı farklı yazılan ortak kaynak sayısı ve "(ilk yazar, yıl)" anahtarıyla bulunacak ortak sayı basılır. Bu sayım da küme üyeliğiyle yapılır: aynı kaynakçada aynı (yazar, yıl) iki kez geçse de 1 sayılır. Kod, bu anahtarın kaçırdığı gerçek ortakları ve eklediği sahte ortakları ayrıca basar. Tekrarlanan yazarlar birleşimdeki *tekil* makaleler üzerinden sayılır; aynı makale üç kaynakçada geçince yazar üç kez sayılmaz.
- `ciz()`: sol panelde *c*(*r*) = 1, 2, 3 olan kaynak sayıları, sağ panelde en sık yazarlar. Liste 10. yazarın sayısında kesilir ve bu sayıya eşit olanların hepsi girer; eşitlikte keyfi kesme olmaz.

```
"""Ders 0001 - Üç geçişli makale okuma: sayısal denetimler.

1. Hata çubuğu okuma: ConvNeXt Tablo 10 (Ek C), çekirdek boyutu satırları.
2. Haftalık okuma bütçesi: üç geçişin dakika hesabı.
3. Ortak kaynak bulma: elle örnekteki küçük üç kaynakça.
4. Ortak kaynak bulma: Swin, MAE ve ConvNeXt kaynakçaları (PDF metninden).
Çıktı: kod/cikti/0001_ortak_kaynak.png
"""
import re
import unicodedata
from collections import Counter, defaultdict
from math import sqrt, floor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

KOK = Path(__file__).resolve().parents[2]          # ml-yol-haritasi/
METIN = KOK / "asama-5" / "kaynaklar" / "metin"
CIKTI = Path(__file__).resolve().parent / "cikti"


# ---------------------------------------------------------------- 1. hata çubuğu
def hata_cubugu():
    print("=== 1. Hata çubuğu: ConvNeXt Tablo 10, çekirdek boyutu (n = 3 tohum) ===")
    n = 3
    satir = [("3x3", 79.92, 0.08), ("5x5", 80.35, 0.08), ("7x7", 80.57, 0.14),
             ("9x9", 80.57, 0.06), ("11x11", 80.47, 0.11)]
    for ad, ort, s in satir:
        print(f"{ad:>6}: ort = {ort:.2f}  s = {s:.2f}  SE = s/sqrt(3) = {s / sqrt(n):.4f}")
    print("komşu satır farkı / farkın standart hatası (kaba eşik: |oran| >= 2):")
    for (a1, m1, s1), (a2, m2, s2) in zip(satir, satir[1:]):
        fark = m2 - m1
        se = sqrt(s1 ** 2 / n + s2 ** 2 / n)
        oran = fark / se
        karar = "ayırt edilir" if abs(oran) >= 2 else "ayırt edilemez"
        print(f"  {a1:>5} -> {a2:<5} fark = {fark:+.2f}  SE_fark = {se:.4f}  oran = {oran:+.2f}  {karar}")
    # tablo s'yi n ile bölünmüş (yanlı) hesaplamışsa n-1'li s, sqrt(n/(n-1)) kat büyüktür
    duz = sqrt(n / (n - 1))
    oran57 = (80.57 - 80.35) / sqrt(0.08 ** 2 / n + 0.14 ** 2 / n)
    print(f"s n ile hesaplandıysa düzeltme çarpanı sqrt(3/2) = {duz:.4f}; "
          f"5x5 -> 7x7 oranı {oran57:.2f} / {duz:.4f} = {oran57 / duz:.2f} olur")


# ---------------------------------------------------------------- 2. bütçe
def butce():
    print("\n=== 2. Haftalık okuma bütçesi ===")
    t1, t2 = 10, 60                       # dakika: 1. geçiş (üst sınır), 2. geçiş
    for etiket, t3, Tmax in [("yeni okur", 240, 420), ("deneyimli okur", 60, 420)]:
        n3, n2 = 1, 2
        kalan = Tmax - n3 * t3 - n2 * t2
        n1 = floor(kalan / t1)
        T = n1 * t1 + n2 * t2 + n3 * t3
        print(f"{etiket}: Tmax = {Tmax} dk, t3 = {t3} dk -> n1 = floor({kalan}/{t1}) = {n1}, "
              f"T = {n1}*{t1} + {n2}*{t2} + {n3}*{t3} = {T} dk ({T / 60:.2f} saat)")
        print(f"  3. geçişin payı: {n3 * t3 / T:.3f}   yıllık (48 hafta): {48 * T / 60:.0f} saat")


# ---------------------------------------------------------------- 3. küçük örnek
def kucuk_ornek():
    print("\n=== 3. Elle örnek: üç küçük kaynakça ===")
    kaynakca = {"A": {"R1", "R2", "R3", "R4"},
                "B": {"R2", "R3", "R5"},
                "C": {"R3", "R4", "R5", "R6"}}
    say = Counter(r for k in kaynakca.values() for r in k)
    for r in sorted(say):
        print(f"  {r}: {say[r]} kaynakçada")
    print("  üçünde ortak:", sorted(r for r, c in say.items() if c == 3))
    print("  tam ikisinde :", sorted(r for r, c in say.items() if c == 2))
    print("  birleşim boyutu:", len(say))


# ---------------------------------------------------------------- 4. gerçek kaynakçalar
def kaynakca_girdileri(yol):
    """'References' başlığından sonra [1], [2], ... sırasıyla girdileri ayırır."""
    t = yol.read_text(encoding="utf-8", errors="replace").replace("\x00", "")
    t = re.sub(r"\n=== SAYFA \d+ ===\n", "\n", t)          # sayfa işaretlerini at
    bas = [m.end() for m in re.finditer(r"\n(?:References|REFERENCES)\s*\n", t)][-1]
    s = t[bas:]
    konum, k, p = [], 1, 0
    while True:                                           # numaraları sırayla ara
        m = re.search(r"(?:^|\n)\[%d\]\s" % k, s[p:])
        if not m:
            break
        konum.append(p + m.start())
        p += m.end()
        k += 1
    girdiler = []
    for i, a in enumerate(konum):
        son = i + 1 == len(konum)
        g = s[a:konum[i + 1]] if not son else s[a:a + 600]
        if son:
            g = re.split(r"\n\s*\n", g.strip())[0]           # son girdi boş satırda biter
        g = re.sub(r"^\s*\[\d+\]\s*", "", g)
        g = re.sub(r"\n\d+(?:\s*\n|$)", "\n", g)            # yalnız sayı olan satır (sayfa no)
        g = re.sub(r"-\n(?=[a-z])", "", g)                   # satır sonu tirelemesi
        g = re.sub(r"-\n(?=[A-Z])", "-", g)
        girdiler.append(re.sub(r"\s+", " ", g).strip())
    return girdiler


def sade(x):
    x = re.sub(r"[´`¨˜ˆ]", "", x)                            # PDF'te ayrık aksan işaretleri
    x = unicodedata.normalize("NFKD", x)
    return "".join(c for c in x if not unicodedata.combining(c))


def coz(g):
    """Girdi -> yazarlar, başlık, anahtar (ilk yazar, başlığın ilk 3 kelimesi), yıl."""
    g = sade(g)
    m = re.search(r"(?<=[a-z}])\.\s", g)                    # küçük harften sonraki ilk nokta
    if not m:
        return None
    yazar, kalan = g[:m.start()], g[m.end():]
    if ":" in yazar or "http" in g:
        return None                                       # URL içeren girdi: web sayfası, depo vb.
    adlar = []
    for ad in re.split(r",\s*(?:and\s+)?|\s+and\s+", yazar):
        tok = re.findall(r"[A-Za-z][A-Za-z'\-]*", ad.replace("et al", ""))
        if len(tok) >= 2:
            adlar.append(f"{tok[0][0]}. {tok[-1]}")         # "Kaiming He" -> "K. He"
    if not adlar:
        return None                                       # tek kelimelik yazar ("Anonymous")
    baslik = re.split(r"[.?]\s", kalan)[0]
    kel = [re.sub(r"[^a-z0-9]", "", w.lower()) for w in baslik.split()]
    kel = [w for w in kel if w][:3]
    yillar = re.findall(r"(?<!\d)(19[5-9]\d|20[0-2]\d)(?!\d)", re.sub(r"\d{4}\.\d{4,5}", "", g))
    return {"adlar": adlar, "baslik": baslik, "anahtar": (adlar[0].lower(), " ".join(kel)),
            "yil": yillar[-1] if yillar else "?"}


def gercek_kaynakcalar():
    print("\n=== 4. Gerçek kaynakçalar: Swin, MAE, ConvNeXt ===")
    makale = {"Swin (2103.14030)": "2103.14030", "MAE (2111.06377)": "2111.06377",
              "ConvNeXt (2201.03545)": "2201.03545"}
    kum = {}
    for ad, kimlik in makale.items():
        G = kaynakca_girdileri(METIN / f"{kimlik}.txt")
        cozulen = [c for c in map(coz, G) if c]
        kum[ad] = {c["anahtar"]: c for c in cozulen}
        print(f"{ad:<22} girdi = {len(G):3d}  yazarlı = {len(cozulen):3d}  "
              f"tekil anahtar = {len(kum[ad]):3d}")
    beklenen = {"Swin (2103.14030)": 85, "MAE (2111.06377)": 72, "ConvNeXt (2201.03545)": 92}
    print("denetim: girdi sayısı = son kaynak numarası ->",
          all(len(kaynakca_girdileri(METIN / f"{makale[a]}.txt")) == n for a, n in beklenen.items()))

    say = Counter(k for d in kum.values() for k in d)
    uc = sorted(k for k, c in say.items() if c == 3)
    iki = sorted(k for k, c in say.items() if c == 2)
    print(f"birleşim = {len(say)}  üçünde ortak = {len(uc)}  tam ikisinde = {len(iki)}  "
          f"yalnız birinde = {sum(1 for c in say.values() if c == 1)}")
    adlar = list(kum)
    print("Venn bölgeleri (yalnız o makale(ler)de):")
    for i, a in enumerate(adlar):
        yalniz = sum(1 for k, c in say.items() if c == 1 and k in kum[a])
        print(f"  yalnız {a.split()[0]:<9}: {yalniz}")
    for i in range(3):
        for j in range(i + 1, 3):
            a, b = adlar[i], adlar[j]
            ikili = sum(1 for k in iki if k in kum[a] and k in kum[b])
            print(f"  {a.split()[0]} + {b.split()[0]}: {ikili}")
    print("üç makalenin ortak kaynakları:")
    for k in uc:
        yillar = sorted({d[k]["yil"] for d in kum.values()})
        ilk = next(iter(kum.values()))[k]
        print(f"  {ilk['adlar'][0]:<15} {ilk['baslik'][:58]:<58} yıl: {'/'.join(yillar)}")
    farkli_yil = [k for k in uc + iki if len({d[k]["yil"] for d in kum.values() if k in d}) > 1]
    print(f"ortak kaynaklardan yılı kaynakçalar arasında farklı yazılan: {len(farkli_yil)}")
    # yıl anahtarıyla eşleştirseydik ne olurdu?
    # küme üyeliğiyle say: bir kaynakçada aynı (yazar, yıl) iki kez geçse de 1 sayılır
    kum_yil = {a: {(c["adlar"][0], c["yil"]) for c in d.values()} for a, d in kum.items()}
    say_yil = Counter(k for v in kum_yil.values() for k in v)
    uc_yil = {k for k, c in say_yil.items() if c == 3}
    kacan = [k for k in uc if not all((d[k]["adlar"][0], d[k]["yil"]) in uc_yil for d in kum.values())]
    tutan = {(d[k]["adlar"][0], d[k]["yil"]) for k in uc if k not in kacan for d in kum.values()}
    print(f"(ilk yazar, yıl) anahtarıyla üçünde ortak = {len(uc_yil)}")
    print(f"  kaçırılan gerçek ortak ({len(kacan)}):",
          ", ".join(next(iter(kum.values()))[k]["baslik"][:24].rstrip() for k in kacan))
    for k in sorted(uc_yil - tutan):                      # üçünde eşleşen ama aynı makale olmayan
        print(f"  sahte ortak {k[0]} {k[1]}:", " / ".join(
            c["baslik"][:24].rstrip() for d in kum.values() for c in d.values() if (c["adlar"][0], c["yil"]) == k))

    # tekrarlanan yazar adları: birleşimdeki tekil makaleler üzerinden
    tekil = {}
    for d in kum.values():
        for k, c in d.items():
            tekil.setdefault(k, c)
    yazar_say = Counter(a for c in tekil.values() for a in set(c["adlar"]))
    esik = yazar_say.most_common(10)[-1][1]               # 10. yazarın sayısı; eşitler de girer
    ust = sorted(((a, c) for a, c in yazar_say.items() if c >= esik), key=lambda x: (-x[1], x[0]))
    print(f"birleşimde en çok geçen yazarlar (tekil makale sayısı >= {esik}, eşitler dahil):")
    for a, c in ust:
        print(f"  {a:<15} {c}")
    return say, ust


def ciz(say, ust):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.2))
    dag = Counter(say.values())
    x = [1, 2, 3]
    a1.bar(x, [dag[i] for i in x], color=["#9aa5b1", "#4c78a8", "#e45756"])
    for i in x:
        a1.text(i, dag[i] + 2, str(dag[i]), ha="center")
    a1.set_ylim(0, max(dag.values()) * 1.12)
    a1.set_xticks(x, ["1 makalede", "2 makalede", "3 makalede"])
    a1.set_ylabel("kaynak sayısı")
    a1.set_title("Swin, MAE, ConvNeXt kaynakçalarının örtüşmesi")
    ust = ust[::-1]
    a2.barh([a for a, _ in ust], [c for _, c in ust], color="#4c78a8")
    a2.set_xlabel("birleşimde tekil makale sayısı")
    a2.set_title("En sık geçen yazarlar")
    fig.tight_layout()
    CIKTI.mkdir(exist_ok=True)
    fig.savefig(CIKTI / "0001_ortak_kaynak.png", dpi=120)
    print("\nkaydedildi: kod/cikti/0001_ortak_kaynak.png")


if __name__ == "__main__":
    hata_cubugu()
    butce()
    kucuk_ornek()
    s, y = gercek_kaynakcalar()
    ciz(s, y)
```

Çıktı (bu makinede çalıştırıldı, Python 3.12):

```
=== 1. Hata çubuğu: ConvNeXt Tablo 10, çekirdek boyutu (n = 3 tohum) ===
   3x3: ort = 79.92  s = 0.08  SE = s/sqrt(3) = 0.0462
   5x5: ort = 80.35  s = 0.08  SE = s/sqrt(3) = 0.0462
   7x7: ort = 80.57  s = 0.14  SE = s/sqrt(3) = 0.0808
   9x9: ort = 80.57  s = 0.06  SE = s/sqrt(3) = 0.0346
 11x11: ort = 80.47  s = 0.11  SE = s/sqrt(3) = 0.0635
komşu satır farkı / farkın standart hatası (kaba eşik: |oran| >= 2):
    3x3 -> 5x5   fark = +0.43  SE_fark = 0.0653  oran = +6.58  ayırt edilir
    5x5 -> 7x7   fark = +0.22  SE_fark = 0.0931  oran = +2.36  ayırt edilir
    7x7 -> 9x9   fark = +0.00  SE_fark = 0.0879  oran = +0.00  ayırt edilemez
    9x9 -> 11x11 fark = -0.10  SE_fark = 0.0723  oran = -1.38  ayırt edilemez
s n ile hesaplandıysa düzeltme çarpanı sqrt(3/2) = 1.2247; 5x5 -> 7x7 oranı 2.36 / 1.2247 = 1.93 olur

=== 2. Haftalık okuma bütçesi ===
yeni okur: Tmax = 420 dk, t3 = 240 dk -> n1 = floor(60/10) = 6, T = 6*10 + 2*60 + 1*240 = 420 dk (7.00 saat)
  3. geçişin payı: 0.571   yıllık (48 hafta): 336 saat
deneyimli okur: Tmax = 420 dk, t3 = 60 dk -> n1 = floor(240/10) = 24, T = 24*10 + 2*60 + 1*60 = 420 dk (7.00 saat)
  3. geçişin payı: 0.143   yıllık (48 hafta): 336 saat

=== 3. Elle örnek: üç küçük kaynakça ===
  R1: 1 kaynakçada
  R2: 2 kaynakçada
  R3: 3 kaynakçada
  R4: 2 kaynakçada
  R5: 2 kaynakçada
  R6: 1 kaynakçada
  üçünde ortak: ['R3']
  tam ikisinde : ['R2', 'R4', 'R5']
  birleşim boyutu: 6

=== 4. Gerçek kaynakçalar: Swin, MAE, ConvNeXt ===
Swin (2103.14030)      girdi =  85  yazarlı =  83  tekil anahtar =  83
MAE (2111.06377)       girdi =  72  yazarlı =  72  tekil anahtar =  72
ConvNeXt (2201.03545)  girdi =  92  yazarlı =  85  tekil anahtar =  85
denetim: girdi sayısı = son kaynak numarası -> True
birleşim = 178  üçünde ortak = 16  tam ikisinde = 30  yalnız birinde = 132
Venn bölgeleri (yalnız o makale(ler)de):
  yalnız Swin     : 50
  yalnız MAE      : 41
  yalnız ConvNeXt : 41
  Swin + MAE: 2
  Swin + ConvNeXt: 15
  MAE + ConvNeXt: 13
üç makalenin ortak kaynakları:
  A. Dosovitskiy  An image is worth 16x16 words: Transformers for image reco yıl: 2021
  A. Krizhevsky   Imagenet classification with deep convolutional neural net yıl: 2012
  A. Vaswani      Attention is all you need                                  yıl: 2017
  B. Zhou         Semantic understanding of scenes through the ade20k datase yıl: 2018/2019
  E. Cubuk        Randaugment: Practical automated data augmentation with a  yıl: 2020
  G. Huang        Deep networks with stochastic depth                        yıl: 2016
  H. Touvron      Training data-efficient image transformers & distillation  yıl: 2020/2021
  H. Zhang        mixup: Beyond empirical risk minimization                  yıl: 2017/2018
  I. Loshchilov   Decoupled weight decay regularization                      yıl: 2019
  J. Deng         Imagenet: A large-scale hierarchical image database        yıl: 2009
  K. He           Deep residual learning for image recognition               yıl: 2016
  K. He           Mask r-cnn                                                 yıl: 2017
  K. Simonyan     Very deep convolutional networks for large-scale image rec yıl: 2015
  S. Yun          Cutmix: Regularization strategy to train strong classifier yıl: 2019
  T. Lin          Microsoft coco: Common objects in context                  yıl: 2014
  T. Xiao         Unified perceptual parsing for scene understanding         yıl: 2018
ortak kaynaklardan yılı kaynakçalar arasında farklı yazılan: 6
(ilk yazar, yıl) anahtarıyla üçünde ortak = 14
  kaçırılan gerçek ortak (3): Semantic understanding o, Training data-efficient, mixup: Beyond empirical
  sahte ortak H. Touvron 2021: Resmlp: Feedforward netw / Training data-efficient / Grafit: Learning fine-gr / Going deeper with image
birleşimde en çok geçen yazarlar (tekil makale sayısı >= 7, eşitler dahil):
  K. He           16
  R. Girshick     15
  P. Dollar       12
  H. Hu           10
  Q. Le           10
  Y. Li           9
  H. Touvron      8
  H. Jegou        7
  I. Sutskever    7
  M. Tan          7
  S. Xie          7

kaydedildi: kod/cikti/0001_ortak_kaynak.png
```

![Swin, MAE ve ConvNeXt kaynakçalarında 1, 2 ve 3 makalede geçen kaynak sayıları ve en sık geçen yazarlar](gorsel/k1-sek-03.png)

*Şekil 3. Sol: 178 tekil kaynaktan 16'sı üç makalede, 30'u iki makalede geçer. Sağ: birleşimde en çok makalesi bulunan yazarlar (7'de eşitlik var; 7 makaleli dört yazarın hepsi listede); Keshav'ın "tekrarlanan yazar adları" adımının çıktısı.*

![Swin, MAE ve ConvNeXt kaynakçalarının Venn şeması](gorsel/k1-sek-04.png)

*Şekil 4. Üç kaynakçanın kesişimi (kod çıktısındaki Venn bölgeleri). URL içeren girdiler atlanır: Swin'in 85 girdisinden 2'si (MMSegmentation ve timm depoları), ConvNeXt'in 92 girdisinden 6'sı (web sayfaları ve depolar). ConvNeXt'te 1 girdi daha atlanır: yazarı "Anonymous" olan OpenReview makalesi (ConvMixer). Kalan: 83, 72 ve 85 yazarlı girdi. Denetim: 83 + 72 + 85 − (18 + 31 + 29) + 16 = 178.*

**Çıktıyı okuma.**

- **Ayrıştırma denetimi geçti:** girdi sayıları 85, 72 ve 92; son kaynak numaralarıyla aynı (`True`).
- **Toplam eşitliği:** Σᵢ |*K*ᵢ| = 83 + 72 + 85 = 240. Σᵣ *c*(*r*) = 132·1 + 30·2 + 16·3 = 132 + 60 + 48 = 240. Eşit.
- **İçerme-dışarma:** çift kesişimler üçlü kesişimi de içerir: Swin∩MAE = 2 + 16 = 18, Swin∩ConvNeXt = 15 + 16 = 31, MAE∩ConvNeXt = 13 + 16 = 29. Birleşim = 240 − 78 + 16 = 178. Koddaki birleşim de 178.
- **Üçünde ortak 16 kaynak** alanın çekirdeğidir: veri (ImageNet, COCO, ADE20K), mimari (AlexNet, VGG, ResNet, Transformer, ViT, DeiT, Mask R-CNN, UPerNet), eğitim reçetesi (AdamW, RandAugment, mixup, CutMix, stokastik derinlik). Son grup dikkat çekicidir: üç makale de reçeteyi mimari kadar önemli sayar. Bu, adım 4'teki temel çizgi denetiminin neden gerekli olduğunu kaynakçadan gösterir.
- **Yıl anahtar olamaz:** 16 ortak kaynağın 3'ünde (ADE20K, DeiT, mixup) yıl kaynakçalar arasında farklıdır; ortak kaynakların toplam 6'sında fark vardır (arXiv yılı ile konferans yılı). "(ilk yazar, yıl)" anahtarı bu 3 gerçek ortağı kaçırır. Ad-yıl çakışmasıyla 1 sahte ortak da ekler: "H. Touvron 2021" Swin'de ResMLP, MAE'de DeiT ve Grafit, ConvNeXt'te CaiT'dir; üç farklı makale tek anahtarda birleşir. Sonuç: 16 − 3 + 1 = 14. Sayının 14 çıkması iki hatanın toplamıdır; doğru sayıyı vermez.
- **Swin ile ConvNeXt'in ikili ortaklığı (15) MAE ile Swin'inkinden (2) çok büyüktür.** ConvNeXt doğrudan Swin'e karşı tasarlanmıştır; MAE ise dil modellerindeki maskeli ön eğitime (BERT, BEiT, ELECTRA) bağlanır. Kaynakça, makalenin *bağlamını* (beşli sorunun ikincisi) sayıyla gösterir.

#### Okuma notu şablonu (Markdown)

```
# Künye
- Başlık / yazarlar / yıl / arXiv kimliği:
- Resmî kod ve ağırlık: var / yok (bağlantı)
- Geçişler ve süre: 1. geçiş __ dk · 2. geçiş __ dk · 3. geçiş __ dk

## Beş soru (1. geçiş)
- Kategori:
- Bağlam (temel çizgiler, hangi ailenin devamı):
- Doğruluk (varsayımlar akla yatkın mı):
- Katkı (girişteki liste + kanıtladığı tablo):
- Açıklık:
- Karar: bırak / sonra dön / devam

## Sorun
## Fikir
## Formül
| Denklem | Kod yeri | Aynı mı? | Not |
|---|---|---|---|
## Sonuç
| Model | Metrik (küme) | ± (tohum, s tanımı) | Maliyet (FLOP/param/epoch) | Kaynak (kendi/kopya) |
|---|---|---|---|---|
## Zayıf yan
- Örtük varsayımlar:
- Eksik deneyler:
- Eksik atıflar:
- Gelecek iş fikri:

## Okunacak kaynaklar (2. geçişte işaretlenen)
- [ ] ...
```

#### Geçiş kontrol listesi

```
1. geçiş (5-10 dk)   [ ] başlık, özet, giriş   [ ] bölüm başlıkları
                     [ ] sonuç                 [ ] kaynakça: tanıdıklar işaretli
                     [ ] beş soru yanıtlandı   [ ] karar yazıldı
2. geçiş (≤ 60 dk)   [ ] her şekilde eksen adı ve birimi
                     [ ] her tabloda metrik, küme, temel çizgi, maliyet, ±, tohum
                     [ ] |fark| / SE_fark hesaplandı (ana iddia için)
                     [ ] ek (appendix) tabloları ve ayar listesi okundu
                     [ ] okunmamış kaynaklar kuyruğa eklendi
3. geçiş             [ ] eğitim betiği kâğıtta yazıldı; boşluklar listelendi
                     [ ] denklem-kod tablosu dolduruldu
                     [ ] temel çizgi: aynı reçete? aynı bütçe? aynı ayar çabası?
                     [ ] eksik deney listesi
                     [ ] süreler nota yazıldı
```

### Sık yapılan hatalar

**Hata 1: Özeti kabul edip tabloyu okumamak.** Belirti: "makale X'in Y'den iyi olduğunu gösteriyor" dersin, ama farkın büyüklüğünü ve belirsizliğini bilmezsin. Neden: özet iddiadır, kanıt değildir. Örnek: ConvNeXt'in "7×7'de doyum, 7×7'yi seçiyoruz" kararında 5×5'e göre kazanç 3 tohumda sınırdadır (*z* 1,93-2,36). Düzeltme: ana iddia için tabloyu aç; fark, ± ve tohum sayısını nota yaz; *z*'yi hesapla.

**Hata 2: Ek (appendix) bölümünü atlamak.** Belirti: yeniden üretmede ayarlar tutmaz; ya da tabloların belirsizliğini hiç görmezsin. Neden: ML makaleleri ayarları ve ayrıntılı sonuçları eke koyar. ConvNeXt'te bütün hiperparametreler Ek A.1'de, ± değerli adım adım sonuçlar Ek C'de (Tablo 10) yer alır; ana metin bu sayıları ± olmadan, tek ondalıkla verir (ör. %80,6). Düzeltme: ikinci geçişte ekteki tabloları da oku; yeniden üretme planını (Ders 0006) ekten çıkar.

**Hata 3: Birinci geçişte baştan sona okumak.** Belirti: bir makaleye iki saat verirsin, sonra ilgisiz olduğunu anlarsın. Neden: Keshav'ın uyardığı "ayrıntıda boğulma". Düzeltme: zamanlayıcı kur; 10 dakikada beş soruyu yanıtla ve karar ver. Karar "bırak" ise bu bir başarıdır, kayıp değil.

**Hata 4: Kopyalanmış temel çizgiyle yapılan karşılaştırmayı adil sanmak.** Belirti: yöntem tabloda temel çizgiyi geçer, ama kendi deneyinde geçemez. Neden: temel çizgi başka makaleden, başka reçete ve protokolle alınmıştır; ya da ayar çabası eşit değildir (Dodge ve ark. 2019). Düzeltme: tablodaki her satırın kaynağını (kendi eğitimi mi, atıf mı) not et; reçete farkını ConvNeXt'in +2,7'si gibi ayrı say.

**Hata 5: ± değerini ortalamanın belirsizliği sanmak.** Belirti: "± 0,14, demek ki fark 0,22 anlamlı değil" ya da tersi. Neden: ± çoğu zaman tohumların standart sapmasıdır; ortalamanın standart hatası *s*/√*n*'dir ve fark için iki satırın SE'si birleşir. *s*'nin *n* ya da *n* − 1 ile hesaplandığı da çoğu zaman yazmaz. Düzeltme: `SE_Δ` formülünü kullan; tanım belirsizse iki değeri de yaz.

**Hata 6: Kaynakçaları yazar ve yılla eşlemek.** Belirti: ortak kaynak eksik çıkar. Neden: aynı makale bir kaynakçada arXiv yılıyla, ötekinde konferans yılıyla geçer (DeiT 2020/2021, mixup 2017/2018). Kodda "(ilk yazar, yıl)" anahtarı 3 gerçek ortağı kaçırdı (ADE20K, DeiT, mixup) ve 1 sahte ortak ekledi (Touvron 2021: ResMLP/DeiT/CaiT); sonuç 14. Yıl anahtarı hem eksik hem fazla eşler. Düzeltme: başlığın normalleştirilmiş ilk kelimelerini anahtara koy; şüpheli eşleşmeleri gözle denetle.

**Hata 7: Tekrarlanan yazar sayımında ad çakışmasını unutmak.** Belirti: "Y. Li" listede üst sıralarda çıkar. Neden: "baş harf + soyad" anahtarı aynı soyadlı farklı kişileri birleştirir; yaygın soyadlarında (Li, Wang, Zhang, Chen) sayı şişer. Düzeltme: üst sıradaki yaygın soyadları tam adla yeniden denetle; anahtar araştırmacı kararını sayı değil, yazar sayfası verir (Keshav'ın 2. adımı).

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Keshav'a göre birinci geçişte hangisi *yapılmaz*?

a) Başlık, özet ve girişi dikkatle okumak

b) Bölüm ve alt bölüm başlıklarını okumak

c) İspatları ve türetmeleri satır satır doğrulamak

d) Kaynakçada okunmuş olanları zihnen işaretlemek

**Soru 2.** "Bu makale eşit FLOP varsayımıyla karşılaştırıyor; varsayım akla yatkın mı?" sorusu beş sorudan hangisidir?

a) Kategori (Category)

b) Doğruluk (Correctness)

c) Katkı (Contributions)

d) Açıklık (Clarity)

**Soru 3.** Bir tabloda A: 80,57 ± 0,14, B: 80,35 ± 0,08 (ikisi de 3 tohum, ± standart sapma). Hangi okuma doğrudur?

a) Fark 0,22 > 0,14 olduğu için A kesin olarak iyidir

b) Aralıklar çakıştığı için iki model kesin olarak aynıdır

c) Fark tek tohumda ölçülmüş gibi yorumlanmalıdır

d) *z* ≈ 2,36; *s* *n* ile hesaplandıysa ≈ 1,93; fark sınırdadır

**Soru 4.** |*K*₁| = 40, |*K*₂| = 30, |*K*₃| = 50; çift kesişimler 10, 8, 12; üçlü kesişim 5. Birleşimde kaç tekil kaynak var?

a) 95

b) 120

c) 85

d) 90

**Soru 5.** Haftalık *T*ₘₐₓ = 300 dk; *t*₁ = 10, *t*₂ = 60, *t*₃ = 120 dk; *n*₃ = 1, *n*₂ = 2. Kaç makaleye birinci geçiş yapabilirsin?

a) 30

b) 18

c) 6

d) 0

### Kendin yap

1. **Birinci geçişi ölç.** MAE makalesini (arXiv 2111.06377) zamanlayıcıyla 10 dakikada birinci geçişten geçir. Beş soruyu yanıtla ve süreyi yaz. Sonra cevabı aç. **Örnek cevap:**  **Kategori:** yeni yöntem (öz-denetimli ön eğitim). **Bağlam:** dildeki maskeli modelleme (BERT), ViT, BEiT; kaynakçası Swin ile yalnız 18, ConvNeXt ile 29 kaynak paylaşır (kod çıktısı). **Doğruluk:** ana varsayım, görüntüde yüksek oranda maskelemenin anlamlı bir görev olmasıdır; özet %75 oranını verir. **Katkı:** özete göre iki çekirdek tasarım: yalnız görünen yamaları işleyen asimetrik kodlayıcı-çözücü ve yüksek maske oranı; eğitimi 3 kat ya da daha çok hızlandırma; yalnız ImageNet-1K kullanan yöntemler arasında ViT-Huge ile %87,8. **Açıklık:** kendi notun. Karar: bu ders için "devam"; MAE Aşama 5, Ders 0012'nin konusudur.
2. **Betiği başka üçlüde çalıştır.** `makale` sözlüğünü Swin, ConvNeXt ve ResNet (arXiv 1512.03385) ile değiştir. ResNet kaynakçası "K. He" gibi baş harfli yazılır; anahtar yine çalışır mı? Ortak kaynak sayısı neden çok düşer? **Cevap:**  Anahtar çalışır: `coz` her adı zaten "baş harf. soyad" biçimine indirir, ve baş harften sonraki nokta büyük harften sonra geldiği için yazar listesi bölünmez. Bu makinede üçünde ortak kaynak 16'dan 4'e düştü (AlexNet, VGG, GoogLeNet, COCO). İki neden var. (1) Bir makale kendine atıf yapmaz: "Deep residual learning" artık ortak olamaz. (2) ResNet 2015 tarihlidir: Transformer, ViT, DeiT, AdamW ve modern artırmalar o tarihte yoktu. Kaynakça örtüşmesi yalnız konu yakınlığını değil, zaman yakınlığını da ölçer. Literatür taramasına aynı döneme ait makalelerle başla. Çıktıdaki gerçek sayıyı kendi notuna yaz.
3. **Medium yazısı taslağı.** Başlık: "Makale Okuyorum: ConvNeXt — bir CNN'i adım adım transformer'a benzetmek". Beş başlıklı şablonu doldur. "Zayıf yan" başlığına en az iki madde yaz. **İpucu:**  **Sorun:** ViT'lerin üstünlüğü mimariden mi, reçeteden mi? **Fikir:** ResNet-50'yi Swin'in tasarım kararlarıyla adım adım değiştirmek (Şekil 2). **Formül:** her adımda FLOP'u sabit tutma kuralı; derinlik ayrık evrişim. **Sonuç:** reçete tek başına +2,7; ConvNeXt-T 81,97 ± 0,06 (Tablo 10). **Zayıf yan:** (1) son satırdaki Swin-T değeri atıfla alınmış, ± yok; (2) 5×5 ile 7×7 farkı 3 tohumda sınırda; (3) adımlar tek bir sırayla eklenmiş; sıra değişince katkılar değişebilir (etkileşim, Ders 0007).

## Konu 2: Makale takip kaynakları

### Önce hatırla

Önceki dersten üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 0001).** Birinci geçişin sonunda hangi beş soruyu yanıtlarsın?

**Soru 2 (Ders 0001).** Birinci ve ikinci geçiş en çok ne kadar sürer? Bu süre bu derste neden önemli?

**Soru 3 (Ders 0001).** Keshav'a göre yeni bir alanda literatür taraması nasıl başlar?

### Neden gerekli

Yayın akışı bir insanın okuyabileceğinden çok büyüktür. Bir örnek: arXiv'in cs.CV günlük listesinin 30 Kasım 2026 Pazartesi tarihli sayısı 604 kayıt gösterdi; bunların 342'si yeni başvuruydu, gerisi çapraz liste ve yeni sürümdü. Bu, tek bir kategorinin tek bir günüdür. Her başlığa 3 saniye versen bile 604 başlık yaklaşık 30 dakika sürer.

Takip sisteminin iki hedefi vardır ve ikisi birbirine ters çeker:

- **Kaçırmamak.** Kendi problemine (tespit, takip, video) doğrudan dokunan makaleyi ilk haftada görmek.
- **Boğulmamak.** Günde 10 dakikadan fazla harcamamak; okuma zamanını taramaya değil, seçilen makaleye ayırmak.

Bu iki hedef bilgi erişimindeki iki ölçüte karşılık gelir: duyarlılık (recall) ve kesinlik (precision). Bu ders kaynakları tek tek tanıtır, sonra onları bir süzgeç zinciri olarak birleştirir ve zinciri sayıyla ölçer.

### Sezgi

Her kaynak farklı bir süzgeçtir. arXiv hiç süzmez: gelen her ön baskıyı listeler. Senin betiğin anahtar kelimeyle süzer. Hugging Face Papers ve alphaXiv topluluğun ilgisiyle süzer. OpenReview hakemlerin görüşünü gösterir. Bültenler bir insanın haftalık seçimidir. Sonunda seçtiğin az sayıdaki makale okuma kuyruğuna, oradan not arşivine gider.

![Makale takip kaynaklarının süzgeç zinciri](gorsel/k2-sek-01.png)

*Şekil 1. Takip zinciri. Her katman bir öncekinin çıktısını daraltır. Yalnız en alttaki katman zaman ister; üstteki katmanlar o zamanı korumak için vardır.*

İkinci sezgi: bir makaleyi her yerde aynı anahtar bağlar. Bu anahtar arXiv kimliğidir. Kimliği bilirsen PDF'e, TeX kaynağına, sürüm geçmişine, Hugging Face sayfasına ve alphaXiv tartışmasına aynı kalıpla gidersin. Not arşivinde de dosya adını kimlikle başlatırsan iki sistem kendiliğinden bağlanır.

![arXiv kimliğinin parçaları ve türetilen adresler](gorsel/k2-sek-02.png)

*Şekil 2. Bir arXiv kimliğinin parçaları ve aynı kimlikten türetilen beş adres. Kimlik bütün kaynakları ve not arşivini bağlayan ortak anahtardır.*

### Yöntem: adım adım yapı ve ölçütler

Bu derste ispatlanacak bir teorem yok. Onun yerine her kaynağın ne verdiğini, nasıl okunduğunu ve takip zincirinin hangi sayılarla ölçüldüğünü adım adım kuruyoruz. Her adımda kaynak belirtilir.

#### 1. arXiv: kategori, günlük liste, sürüm, ön baskı

**Kategori.** Her arXiv başvurusunun bir ana kategorisi (primary category) vardır. Yazar isterse başka kategorilere çapraz liste (cross-list) ekler. Bu yolda en çok üç kategori önemlidir:

![Tablo](gorsel/k2-tab-01.png)

Bir kategoriye abone olmak, ana kategorisi başka olan ama oraya çapraz listelenmiş makaleleri de getirir. Kodun 4. bölümünde `cat:cs.CV OR cat:cs.LG` sorgusuyla gelen 200 kaydın 50'sinin ana kategorisi başkaydı (cs.RO, cs.AI, cs.CL, stat.ML gibi).

**Günlük liste.** Her kategorinin "new" sayfası vardır: `arxiv.org/list/cs.CV/new`. Sayfa üç bölümdür: New submissions (ilk kez duyurulan), Cross-lists (başka kategoriden çapraz listelenen), Replacements (yeni sürümü gelen eski başvuru). Duyuru takvimi arXiv'in [duyuru sayfasına](https://info.arxiv.org/help/availability.html) göre şöyledir (ABD Doğu saati, ET):

![Tablo](gorsel/k2-tab-02.png)

Cuma ve cumartesi duyuru yoktur. Türkiye saati ET'den kışın 8, yazın 7 saat ileridedir. Bu yüzden yeni liste Türkiye'de Pazartesi-Cuma sabahları, 03:00-04:00 civarında çıkar. Kodun çıktısında bunun izi görünür: en yeni kaydın gönderim zamanı 27 Kasım 2026 Cuma, 18:59:54 UTC'dir; bu 13:59:54 ET'dir, yani Cuma 14:00 son saatinden hemen öncedir. Daha sonraki başvurular henüz duyurulmamıştı. API yalnız duyurulmuş kayıtları gösterir.

**Sürüm.** Yazar makaleyi düzeltirse yeni sürüm yükler: v1, v2, … Eski sürümler silinmez. Örnek: ConvNeXt (2201.03545) v1 10 Ocak 2022'de, v2 2 Mart 2022'de geldi; yorum alanı "CVPR 2022" der. Kabul sonrası sürüm, hakem düzeltmelerini içerebilir. Notuna hangi sürümü okuduğunu yaz. API kaydında iki zaman vardır: `<published>` v1'in gönderim zamanıdır, `<updated>` dönen sürümün gönderim zamanıdır.

**Hakemsiz ön baskı.** arXiv bir ön baskı (preprint) sunucusudur. Moderatörler başvurunun kategoriye ve biçime uygunluğuna bakar; hakem değerlendirmesi yapmaz. Sonuç: arXiv'de olmak "doğru" ya da "kabul edildi" demek değildir. Yorum alanındaki "CVPR 2022" gibi bir not, yazarın beyanıdır; kabulü konferansın kabul listesinden doğrularsın (Ders 0003).

> **Sonuç: arXiv.** Kategori = ana + çapraz. Günlük liste = yeni + çapraz + yeni sürüm. Sürüm numarası okuduğun metni sabitler. arXiv'de olmak hakemden geçmek değildir.

#### 2. arXiv kimliğinden PDF, kaynak ve sürüm geçmişi

Kimlik biçimi arXiv'in [kimlik sayfasına](https://info.arxiv.org/help/arxiv_identifier.html) göre şöyledir:

1. **Yeni biçim (Nisan 2007'den beri).** `YYMM.NNNNN`: yıl, ay, o aydaki sıra numarası. Ocak 2015'ten (1501) beri sıra numarası 5 hanelidir; 0704-1412 arasında 4 haneliydi.
2. **Sürüm eki.** `v` ve sürüm numarası: `2201.03545v1`. Ek yoksa kimlik en son sürümü gösterir.
3. **Eski biçim (1991 - Mart 2007).** `arşiv/YYMMNNN`, örneğin `cs/0112017`. Eski makaleye atıf yaparken bu biçimle karşılaşırsın; kodun `kimlik_ayir` fonksiyonu ikisini de ayırır.

Kimlikten adresler (Şekil 2):

- `arxiv.org/abs/<kimlik>`: özet sayfası. "Submission history" kısmı her sürümün tarihini ve boyutunu verir. Yorum alanı (Comments) çoğu zaman konferansı ve kod adresini söyler.
- `arxiv.org/pdf/<kimlik>` ya da `…/pdf/<kimlik>v1`: son ya da belirli sürümün PDF'i. İki sürümü yan yana açıp tabloları karşılaştırmak, hangi sayının değiştiğini gösterir.
- `arxiv.org/src/<kimlik>`: TeX kaynağı (özet sayfasında "TeX Source"). Yazar yalnız PDF yüklediyse kaynak yoktur. Kaynakta tabloların ham hâli, yorum satırına alınmış metin ve şekil dosyaları bulunabilir. Yeniden üretmede (Ders 0006) bir ayar PDF'te yoksa önce buraya bak.
- Özet sayfasında deneysel bir HTML sürümü de olabilir; formülleri ve tabloları kopyalamak için kullanışlıdır.

#### 3. Hugging Face Daily Papers ve Trending Papers

`huggingface.co/papers` günlük bir makale listesidir. Kullanıcılar makale gönderir ve oylar. Her makalenin sayfası arXiv kimliğiyle açılır: `huggingface.co/papers/<kimlik>`. Sayfa oyları, yorumları ve bu makaleye bağlı Hub modellerini, veri kümelerini ve Space'leri gösterir. "Model var mı?" sorusunun en hızlı yanıtı buradadır.

`huggingface.co/papers/trending` ise Günlük, Haftalık ve Aylık sekmeleri olan bir sıralamadır. Her satırda başlık, kısa özet, oy sayısı, bağlı GitHub deposunun yıldız sayısı, GitHub ve arXiv bağlantıları görünür. Sayfa günlük e-posta aboneliği de sunar.

Okuma kuralı: oy ve yıldız ilgiyi ölçer, doğruluğu ölçmez. Büyük bir kurumun makalesi ilk gün çok oy alır; küçük bir grubun daha iyi ölçülmüş makalesi hiç görünmeyebilir. Bu katman duyarlılığı artırmak için değil, kodu olan ve topluluğun kullandığı makaleyi hızlı bulmak içindir.

#### 4. Papers with Code'un kapanması ve kaybolan kıyaslama tabloları

Papers with Code yıllarca iki iş yaptı: makaleyi kod deposuna bağladı ve görev bazlı kıyaslama tabloları (leaderboard) tuttu. Bir görev ve veri kümesi seçince (ör. COCO'da nesne tespiti) yöntemler bir metrikle sıralanırdı. Meta bu siteyi Temmuz 2025'te kapattı. Alan adı Hugging Face Trending Papers sayfasına yönlendirildi.

Kaybolan şey makale listesi değildi; o Trending Papers'ta sürüyor. Kaybolan şey şunlardı:

- Görev ve veri kümesi bazlı kıyaslama tabloları ("bu görevde en iyi sonuç kimin?").
- Yöntem sayfaları (bir yöntemi kullanan makalelerin listesi).
- Eski bağlantılar: blog yazılarında ve makalelerde verilen `paperswithcode.com/sota/…` adresleri artık o tabloyu açmaz.

Gelişme: Hugging Face ekibinden Niels Rogge 24 Mayıs 2026'da Hugging Face blogunda `paperswithcode.co` adresinde bir yeniden canlandırma duyurdu. Yazıya göre bu sürümde kıyaslama başına birden çok metrikli tablolar, yöntem sayfaları ve arXiv dışından (GitHub, blog) makale ekleme var. Bu yeni bir sitedir; eski veri ve tabloların ne kadarının taşındığını kendin denetle.

Pratik sonuç: bir tablodaki "en iyi sonuç" iddiasını tek bir siteye bırakma. Karşılaştırma yaparken makalelerin kendi tablolarını oku ve şunu denetle: aynı bölme (val ya da test-dev), aynı girdi çözünürlüğü, aynı ön eğitim verisi. Kıyaslama sitesi bu farkları çoğu zaman tek sütunda göstermez.

#### 5. alphaXiv: makale üzerinde tartışma ve özet

alphaXiv, arXiv makaleleri için bir tartışma katmanıdır. Stanford'da iki yüksek lisans öğrencisi tarafından başlatıldı. Kullanımı tek adımdır: adreste `arxiv` yerine `alphaxiv` yaz. Aynı makale açılır; metnin bir bölümünü seçip satır içi yorum yazabilirsin, başkalarının sorularını ve yazarların yanıtlarını görebilirsin. Ana sayfa makale kartlarında kısa özetler ve bazı makaleler için açıklama videoları gösterir.

Sınırlar: alphaXiv arXiv'in resmî parçası değildir; yorumlar arXiv'deki kaydı değiştirmez. Yalnız arXiv makalelerini kapsar. Yapay zekâ ile üretilmiş özet bir giriş kapısıdır; özeti okuyup makaleyi okumuş sayma (Ders 0001'deki "özeti kabul edip tabloyu okumamak" hatası).

#### 6. OpenReview: hakem yorumları, puanlar, yazar yanıtları

OpenReview, bazı toplantıların hakem sürecini açık yürüttüğü platformdur (ICLR ve NeurIPS gibi; ayrıntı Ders 0003'te). Her başvurunun bir forum sayfası vardır. Sayfada sırayla şunlar bulunur: hakem değerlendirmeleri (özet, güçlü yanlar, zayıf yanlar, sorular, puan, hakemin güveni), yazar yanıtları ve tartışma, alan başkanının üst değerlendirmesi (meta-review) ve karar.

Okuma sırası önerisi:

1. **Karar ve üst değerlendirme.** Alan başkanı hangi itirazı belirleyici buldu?
2. **Puanların ortalaması ve yayılımı.** Ortalama tek başına yetmez. Dört puan 8, 6, 5, 3 ise ortalama 5,5'tir, ama aralık 5'tir: hakemler anlaşamamıştır. Bu tür makalede tartışma en öğretici yerdir.
3. **En düşük puanlı hakemin itirazları.** Her itirazı şu üç türden birine koy: deney eksikliği (eksik temel çizgi, tek tohum (seed)), iddia-kanıt uyuşmazlığı, sunum sorunu. İlk ikisi senin yeniden üretme planını doğrudan etkiler.
4. **Yazar yanıtı.** Yanıtta yeni deney var mı? Hakem puanını değiştirdi mi? Yeni deney makalenin son sürümüne girdi mi (arXiv v2, v3)?

**Kabul edilmemiş makalenin değerlendirmesi.** ICLR'de geri çekilen başvurular herkese açık bir "withdrawn" bölümünde kalır; ICLR'nin yazar rehberine göre başvurular silinemez. ICLR blogu reddedilen başvuruların da süreç sonunda açık hâle geldiğini yazar. Görünürlük kuralları toplantıdan toplantıya değişir; her yıl o toplantının sayfasından bak. Reddedilmiş makaleyi okurken iki şeyi ayır: (1) yöntem fikri hâlâ işine yarayabilir; (2) hakemlerin somut deney itirazları, o makalenin sayılarına güvenmeden önce kapatman gereken açıklardır. Reddedilmiş bir makale arXiv'de "yayımlanmış" gibi görünebilir; OpenReview sayfası sana resmin öbür yarısını verir.

#### 7. Bültenler, bloglar ve videolar

![Tablo](gorsel/k2-tab-03.png)

Bu katman bir insanın seçimidir: senin anahtar kelimelerinin kaçırdığı, alan dışından gelen önemli makaleyi yakalar. Kural: bültendeki özet birincil kaynak değildir. Bir makale bültende ilgini çektiyse arXiv kimliğini bul ve onu Şekil 1'in betik katmanına geri koy: kuyruğa giren her şey aynı yoldan girer.

#### 8. Takip düzeni: RSS ya da e-posta, günlük 10 dakika, haftalık seçim

Kanallar:

- **RSS.** arXiv her kategori için akış verir: `https://rss.arxiv.org/rss/cs.CV`. Kategorileri artı işaretiyle birleştirirsin: `https://rss.arxiv.org/rss/cs.CV+cs.LG`. arXiv'in [RSS sayfasına](https://info.arxiv.org/help/rss.html) göre akışlar her gün gece yarısı (ET) güncellenir.
- **E-posta.** arXiv kategori bültenleri duyuru gecesi ya da ertesi sabah gelir. Hugging Face Trending Papers günlük e-posta aboneliği sunar.
- **API.** Bu dersin betiği: `export.arxiv.org/api/query`. RSS'ten farkı: anahtar kelimeyi, alanı (başlık `ti:`, özet `abs:`, kategori `cat:`) ve sıralamayı kendin seçersin.

**Zaman bütçesi.** *N* taranan başlık sayısı, *n* özeti okunan makale sayısı, `t_b` başlık başına süre, *t*ₒ özet başına süre olsun. Günlük süre:

![Formül: T = N\,t_b + n\,t_o \le T_{\max} = 600\ \text{s}](gorsel/k2-form-01.png)

Varsayım: `t_b = 3` s, *t*ₒ = 20 s. Gözle bütün başlıkları tarama: *N* = 200 için `Nt_b = 600` s. Bütçe özet okumadan biter. Bu yüzden başlık taramasını betiğe bırakırsın; göz yalnız seçilenleri okur: `T = n (t_b + t_o) = 23 n`. Bütçe *n* ≤ 600/23 ≈ 26 makaleye izin verir.

**Haftalık seçim.** Günlük taramada kuyruğa değil, bir "aday" listesine eklersin. Haftada bir (ör. cumartesi) adayları 9. adımdaki ölçütle puanlar, 2-4 makaleyi okuma kuyruğuna alırsın. Gerisini silersin; silmek takip sisteminin parçasıdır.

![Haftalık takip takvimi](gorsel/k2-sek-03.png)

*Şekil 3. Bir takip haftası (Türkiye saati). Yeni liste hafta içi her sabah gelir; tarama da hafta içi her gün 10 dakikadır. Seçim haftada bir kez yapılır.*

#### 9. Filtreleme ölçütleri

**Birinci aşama: betik puanı.** *K* anahtar kelime kümesi, ℬ(*x*) ve 𝒪(*x*) makale *x*'in başlığında ve özetinde geçen anahtar kelimelerin kümesi olsun. Puan:

![Formül: s(x) = w_b\,\lvert \mathcal{B}(x)\rvert + w_o\,\lvert \mathcal{O}(x)\rvert, \qquad w_b = 2,\; w_o = 1](gorsel/k2-form-02.png)

Kurallar ve gerekçeleri:

![Türetme kartı: 9. Filtreleme ölçütleri](gorsel/k2-tur-01.png)

*Türetme kartı: Filtreleme ölçütleri (adımlar numaralı).*

**Süzgecin ölçümü.** *S* seçilen makaleler, *I* senin elle "ilgili" dediğin makaleler olsun:

![Formül: P = \frac{\lvert S \cap I\rvert}{\lvert S\rvert}, \qquad R = \frac{\lvert S \cap I\rvert}{\lvert I\rvert}](gorsel/k2-form-03.png)

*P* kesinliktir: seçtiklerinin ne kadarı işe yarar. *R* duyarlılıktır: işe yarayanların ne kadarını yakaladın. Düşük *P* zamanını yer; düşük *R* önemli makaleyi kaçırtır. Eşiği düşürmek ya da kelime eklemek seçilen kümeyi büyütür. *R* artar ya da değişmez. *P* çoğu zaman düşer, ama artabilir (elle örneğin Adım 2'sinde arttı). Ölçmek için ayda bir 30-50 başlığı elle etiketle ve *P*, *R*'yi hesapla.

**İkinci aşama: haftalık seçim ölçütü.** Aday her makaleye üç soruyu sor ve her birine 0, 1 ya da 2 ver:

![Tablo](gorsel/k2-tab-04.png)

![Formül: F(x) = \text{kod} + \text{adil} + \text{ilgi} \in \{0, \dots, 6\}, \qquad \text{kuyruğa al} \iff F(x) \ge 4 \;\text{ve}\; \text{ilgi} \ge 1](gorsel/k2-form-04.png)

İkinci koşulun gerekçesi: kodu ve ölçümü kusursuz ama işinle ilgisiz bir makale (*F* = 4, ilgi = 0) kuyruğu doldurmamalı. "Ölçüm adil mi" sorusu birinci geçişte tam yanıtlanamaz; özet ve deney tablosuna bakarak ilk tahmini verirsin, ikinci geçişte düzeltirsin. Adil karşılaştırmanın ayrıntısı Ders 0007'de, istatistiği Ders 0008'dedir.

#### 10. Okuma kuyruğu ile not arşivini bağlama

![Türetme kartı: 10. Okuma kuyruğu ile not arşivini bağlama](gorsel/k2-tur-02.png)

*Türetme kartı: Okuma kuyruğu ile not arşivini bağlama (adımlar numaralı).*

```
# 2201.03545 — ConvNeXt (A ConvNet for the 2020s)
- okunan sürüm: v2 (CVPR 2022)       - kaynak: betik (cs.CV, "convnet")
- F: kod=2, adil=?, ilgi=?            - OpenReview: yok (CVPR süreci açık değil)
- geçiş: 1 (8 dk)

## Sorun
## Fikir
## Formül
## Sonuç
## Zayıf yan
```

Bu şablondaki "adil" ve "ilgi" değerlerini kendi işine göre sen doldurursun; burada bilerek boş bırakıldı.

> **Sonuç: takip yöntemi.** Ham akış → betik puanı *s* ≥ 2 → topluluk ve hakem sinyali → haftalık *F* ≥ 4 → kuyruk → not. Süzgeç *P* ve *R* ile ölçülür; günlük süre `T = Nt_b + nt_o ≤ 600` s ile sınırlanır. Her şey arXiv kimliğiyle bağlanır.

### Elle örnek: beş makalelik bir gün

Beş uydurma kayıt (kimlikler 9901.0000x, gerçek değil). Anahtar kelimeler *K*₁ = {tracking, detection, video}. Senin elle etiketin: ilgili olanlar A, B, E (takip ve tespit üzerine çalışıyorsun; video üretimi ve dil modeli ilgisiz).

![Tablo](gorsel/k2-tab-05.png)

#### Adım 1: *K*₁ ile puanlar

- **A.** Başlık belirteçleri: real, time, multi, object, tracking, with, motion, cues. ℬ = {tracking}, |ℬ| = 1. Özette "video" ve "detection" geçer; "tracker" belirteci "tracking" ile aynı değildir. 𝒪 = {detection, video}, |𝒪| = 2. *s* = 2·1 + 1·2 = 4.
- **B.** ℬ = {detection}; özette "Detection" küçük harfe çevrilince eşleşir: 𝒪 = {detection}. *s* = 2 + 1 = 3.
- **C.** Hiçbir eşleşme yok. *s* = 0.
- **D.** ℬ = {video}, 𝒪 = {video}. *s* = 2 + 1 = 3.
- **E.** "Tracker" iki kez geçer ama *K*₁'de yoktur. *s* = 0.

Eşik *s*ₘᵢₙ = 2: *S* = {*A*, *B*, *D*}. *I* = {*A*, *B*, *E*}. *S* ∩ *I* = {*A*, *B*}, yani 2 doğru pozitif.

![Formül: P = \frac{2}{3} = 0{,}667, \qquad R = \frac{2}{3} = 0{,}667](gorsel/k2-form-05.png)

D yanlış pozitiftir: "video" kelimesi video *üretimi* makalesini de getirir. E yanlış negatiftir: kök farkı ("tracker" ↔ "tracking") ilgili makaleyi kaçırtır.

#### Adım 2: *K*₂ = *K*₁ ∪ {tracker}

- **A.** Özete "tracker" eklenir: 𝒪 = {detection, tracker, video}. *s* = 2·1 + 3 = 5.
- **B, C, D.** Değişmez: 3, 0, 3.
- **E.** ℬ = {tracker}, 𝒪 = {tracker}. *s* = 2 + 1 = 3.

*S* = {*A*, *B*, *D*, *E*}, *S* ∩ *I* = {*A*, *B*, *E*}:

![Formül: P = \frac{3}{4} = 0{,}750, \qquad R = \frac{3}{3} = 1{,}000](gorsel/k2-form-06.png)

Bu örnekte bir kelime eklemek iki ölçütü de artırdı, çünkü eklenen kelime yalnız ilgili makalelerde geçiyordu. Genel durumda kelime eklemek *R*'yi artırır, *P*'yi düşürebilir. D'yi atmak için "video" kelimesini çıkarmak gerekir; o zaman videoda takip yapan bir makale de kaçabilir. Bu bir karardır; sayıyla verilir.

#### Adım 3: haftalık seçim

Aday dört makaleye elle verilen ölçüt değerleri (kod, adil, ilgi):

- A: yorum alanındaki depoya bakıldı; eğitim kodu ve ağırlık açık (2), tek tohum (1), doğrudan ilgili (2). *F* = 2 + 1 + 2 = 5 → kuyruğa.
- B: kod yok (0), aynı protokol ve güçlü temel çizgi (2), doğrudan ilgili (2). *F* = 0 + 2 + 2 = 4 → kuyruğa.
- D: kod yok (0), kısmen adil (1), ilgisiz (0). *F* = 1 → geç.
- E: depoya bakıldı; eğitim kodu ve ağırlık açık (2), kısmen adil (1), doğrudan ilgili (2). *F* = 5 → kuyruğa.

#### Adım 4: bir OpenReview sayfasının puanları

Dört hakem puanı 8, 6, 5, 3 olsun (uydurma; ölçeğin 1-10 olduğu varsayımı).

- Ortalama: (8 + 6 + 5 + 3)/4 = 22/4 = 5,5.
- Sapmalar: 2,5; 0,5; −0,5; −2,5. Kareleri: 6,25; 0,25; 0,25; 6,25. Toplam 13.
- Standart sapma (*N*'ye bölerek): √(13/4) = √(3,25) = 1,803. (*N* − 1'e bölerek: √(13/3) = 2,082.)
- Aralık: 8 − 3 = 5.

Okuma: ortalama sınırda, yayılım büyük. Önce 3 veren hakemin itirazını ve yazar yanıtını oku.

#### Adım 5: zaman bütçesi

`t_b = 3` s, *t*ₒ = 20 s. Yalnız seçilen makalelerin başlığı ve özeti okunursa *T* = 23 *n*. Kodun gerçek verisinde eşik 2 ile *n* = 27: *T* = 621 s = 10,35 dk; bütçeyi aşar. Eşik 3 ile *n* = 21: *T* = 483 s = 8,05 dk; bütçenin içinde. Kodun 1. ve 5. bölümü bütün bu sayıları yeniden hesaplar.

### Kod: arXiv API'den okuma listesi

Dosya: `asama-9/kod/0002_arxiv_takip.py`. Çalıştırma (depo kökünden): `asama-2\.venv\Scripts\python.exe asama-9\kod\0002_arxiv_takip.py`. Yalnız CPU, birkaç saniye. Ortam: Python 3.12.10, NumPy 2.5.5, Matplotlib 3.11.2. Ağ için yalnız standart kütüphane (`urllib`, `xml.etree`) kullanılır.

Betik arXiv API kılavuzundaki kurallara uyar:

- **Tek istek.** Bütün çalıştırma bir GET isteği atar. `api_cek`, önceki istekten 3 saniye geçmeden yenisini göndermez (kılavuz: istekler arasında 3 saniye).
- **Önbellek.** Ham yanıt `kod/cikti/0002_arxiv_ham.xml` dosyasına yazılır. Sonraki çalıştırmalar onu okur; yeni istek yalnız `--yenile` ile atılır (kılavuz: sonuçları önbelleğe al).
- **Sorgu.** `search_query=cat:cs.CV OR cat:cs.LG`, `sortBy=submittedDate`, `sortOrder=descending`, `max_results=200`. Kılavuza göre `max_results` tek seferde en çok 2000, toplamda 30 000 sonuç döner; daha fazlası için `start` ile sayfalanır. Alan önekleri: `ti` (başlık), `au` (yazar), `abs` (özet), `co` (yorum), `cat` (kategori), `all`; bağlaçlar `AND`, `OR`, `ANDNOT`. Tarih aralığı `submittedDate:[YYYYMMDDTTTT TO YYYYMMDDTTTT]` biçimindedir (GMT).
- **Neden anahtar kelimeyi sorguya koymadık?** Bilerek. Kategori sorgusu ham akışı getirir; puanı yerelde hesaplarız. Böylece puan dağılımını görür, eşiği ve kelime listesini ağ isteği atmadan deneriz. Akış çok büyükse `AND (abs:tracking OR abs:tracker)` ile sunucu tarafında da süzebilirsin.

```
"""Ders 0002: arXiv API ile makale takibi.

Ne yapar:
  1. Elle örnek: uydurma 5 kayıtlık bir Atom metnini ayrıştırır, anahtar kelime puanını,
     kesinliği ve duyarlılığı hesaplar (ağ yok).
  2. arXiv kimliğinden bağlantı üretir: özet, PDF, kaynak, belirli sürüm, HF, alphaXiv.
  3. Gerçek istek: cs.CV ya da cs.LG kategorisindeki en yeni 200 başvuruyu TEK istekle çeker
     (sonuç önbelleğe yazılır; --yenile verilmezse önbellek kullanılır).
  4. Çekilen kayıtları denetler, anahtar kelimeyle süzer, zaman bütçesini hesaplar.
  5. Süzülen kayıtları Markdown okuma listesine yazar; iki PNG çizer.

Çalıştırma (depo kökünden):
  asama-2/.venv/Scripts/python.exe asama-9/kod/0002_arxiv_takip.py            # önbellek varsa onu kullanır
  asama-2/.venv/Scripts/python.exe asama-9/kod/0002_arxiv_takip.py --yenile   # yeni istek atar
"""
import re
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

CIKTI = Path(__file__).resolve().parent / "cikti"
API = "http://export.arxiv.org/api/query"          # kılavuzdaki temel adres
NS = {"a": "http://www.w3.org/2005/Atom",           # Atom ad alanları
      "arxiv": "http://arxiv.org/schemas/atom",
      "os": "http://a9.com/-/spec/opensearch/1.1/"}
BEKLEME_SN = 3.0                                    # kılavuz: istekler arasında 3 saniye
_son_istek = [-1e9]                                 # son isteğin zamanı (monotonic saniye)


# ---------------------------------------------------------------- ağ ve ayrıştırma
def api_cek(params):
    """arXiv API'ye tek GET isteği atar. Önceki istekten 3 saniye geçmeden göndermez."""
    gecen = time.monotonic() - _son_istek[0]
    if gecen < BEKLEME_SN:
        time.sleep(BEKLEME_SN - gecen)
    url = API + "?" + urllib.parse.urlencode(params)
    istek = urllib.request.Request(url, headers={"User-Agent": "ders-0002-arxiv-takip/1.0"})
    with urllib.request.urlopen(istek, timeout=60) as yanit:
        veri = yanit.read()
    _son_istek[0] = time.monotonic()
    return url, veri


def kimlik_ayir(abs_url):
    """'http://arxiv.org/abs/2201.03545v2' -> ('2201.03545', 2)."""
    m = re.search(r"abs/(.+?)(?:v(\d+))?$", abs_url)
    return m.group(1), int(m.group(2) or 1)


def atom_ayristir(veri):
    """Atom metnini (bytes ya da str) kayıt listesine çevirir."""
    kok = ET.fromstring(veri)
    toplam = int(kok.findtext("os:totalResults", namespaces=NS))
    sayfa = int(kok.findtext("os:itemsPerPage", namespaces=NS))
    kayitlar = []
    for e in kok.findall("a:entry", NS):
        abs_url = e.findtext("a:id", namespaces=NS).strip()
        if "api/errors" in abs_url:                         # API hatası da bir entry olarak döner
            raise RuntimeError("arXiv API hatası: " + e.findtext("a:summary", namespaces=NS))
        kimlik, surum = kimlik_ayir(abs_url)
        pdf = next((l.get("href") for l in e.findall("a:link", NS) if l.get("title") == "pdf"), None)
        kayitlar.append({
            "kimlik": kimlik,
            "surum": surum,
            "baslik": " ".join(e.findtext("a:title", namespaces=NS).split()),
            "ozet": " ".join(e.findtext("a:summary", namespaces=NS).split()),
            "yayin": e.findtext("a:published", namespaces=NS),     # v1'in gönderim zamanı
            "guncel": e.findtext("a:updated", namespaces=NS),      # bu sürümün gönderim zamanı
            "ana_kat": e.find("arxiv:primary_category", NS).get("term"),
            "katlar": [c.get("term") for c in e.findall("a:category", NS)],
            "yorum": " ".join((e.findtext("arxiv:comment", default="", namespaces=NS)).split()),
            "pdf": pdf,
            "yazar_sayisi": len(e.findall("a:author", NS)),
        })
    return toplam, sayfa, kayitlar


# ---------------------------------------------------------------- süzme ölçütleri
def belirtecler(metin):
    """Küçük harfe çevir, harf-rakam dizilerine böl: 'Multi-Object' -> ['multi', 'object']."""
    return re.findall(r"[a-z0-9]+", metin.lower())


def eslesen(metin, anahtarlar):
    """Metinde geçen anahtar kelimelerin kümesi. Çok kelimeli anahtar ardışık belirteç olarak aranır."""
    b = belirtecler(metin)
    bulunan = set()
    for k in anahtarlar:
        kb = belirtecler(k)
        n = len(kb)
        if any(b[i:i + n] == kb for i in range(len(b) - n + 1)):
            bulunan.add(k)
    return bulunan


def puan(kayit, anahtarlar, w_baslik=2, w_ozet=1):
    """s = w_baslik * |başlıkta eşleşen| + w_ozet * |özette eşleşen| (tür sayılır, tekrar sayılmaz)."""
    return (w_baslik * len(eslesen(kayit["baslik"], anahtarlar))
            + w_ozet * len(eslesen(kayit["ozet"], anahtarlar)))


def kod_var_mi(kayit):
    """Yorum ya da özette kod deposu bağlantısı var mı? (yalnız ilk süzgeç; kesin değil)"""
    return bool(re.search(r"github\.com|gitlab\.com", kayit["yorum"] + " " + kayit["ozet"], re.I))


def kesinlik_duyarlilik(secilen, ilgili):
    dp = len(secilen & ilgili)
    return dp / len(secilen), dp / len(ilgili), dp


def baglantilar(kimlik, surum=None):
    """arXiv kimliğinden okumada gereken bütün adresler."""
    s = f"v{surum}" if surum else ""
    return {
        "özet sayfası": f"https://arxiv.org/abs/{kimlik}{s}",
        "PDF": f"https://arxiv.org/pdf/{kimlik}{s}",
        "kaynak (TeX)": f"https://arxiv.org/src/{kimlik}{s}",
        "HF makale sayfası": f"https://huggingface.co/papers/{kimlik}",
        "alphaXiv": f"https://www.alphaxiv.org/abs/{kimlik}",
    }


# ---------------------------------------------------------------- 1. elle örnek
ORNEK_ATOM = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom"
      xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/">
 <opensearch:totalResults>5</opensearch:totalResults>
 <opensearch:startIndex>0</opensearch:startIndex>
 <opensearch:itemsPerPage>5</opensearch:itemsPerPage>
 <entry><id>http://arxiv.org/abs/9901.00001v1</id>
  <published>2099-01-05T10:00:00Z</published><updated>2099-01-05T10:00:00Z</updated>
  <title>Real-Time Multi-Object Tracking with Motion Cues</title>
  <summary>We build a tracker for video streams that links detection boxes over time.</summary>
  <author><name>A</name></author><arxiv:comment>Code: https://github.com/ornek/a</arxiv:comment>
  <link title="pdf" href="http://arxiv.org/pdf/9901.00001v1" rel="related"/>
  <arxiv:primary_category term="cs.CV"/><category term="cs.CV"/></entry>
 <entry><id>http://arxiv.org/abs/9901.00002v2</id>
  <published>2099-01-04T10:00:00Z</published><updated>2099-01-09T10:00:00Z</updated>
  <title>Efficient Object Detection for Edge Devices</title>
  <summary>Detection accuracy stays high while latency drops on small boards.</summary>
  <author><name>B</name></author>
  <link title="pdf" href="http://arxiv.org/pdf/9901.00002v2" rel="related"/>
  <arxiv:primary_category term="cs.CV"/><category term="cs.CV"/><category term="cs.LG"/></entry>
 <entry><id>http://arxiv.org/abs/9901.00003v1</id>
  <published>2099-01-04T09:00:00Z</published><updated>2099-01-04T09:00:00Z</updated>
  <title>Scaling Laws for Language Model Pretraining</title>
  <summary>We fit power laws to loss as a function of compute and data.</summary>
  <author><name>C</name></author>
  <link title="pdf" href="http://arxiv.org/pdf/9901.00003v1" rel="related"/>
  <arxiv:primary_category term="cs.CL"/><category term="cs.CL"/><category term="cs.LG"/></entry>
 <entry><id>http://arxiv.org/abs/9901.00004v1</id>
  <published>2099-01-03T10:00:00Z</published><updated>2099-01-03T10:00:00Z</updated>
  <title>Video Diffusion Models for Long Clips</title>
  <summary>We generate video with a diffusion model that keeps scenes consistent.</summary>
  <author><name>D</name></author>
  <link title="pdf" href="http://arxiv.org/pdf/9901.00004v1" rel="related"/>
  <arxiv:primary_category term="cs.CV"/><category term="cs.CV"/></entry>
 <entry><id>http://arxiv.org/abs/9901.00005v1</id>
  <published>2099-01-02T10:00:00Z</published><updated>2099-01-02T10:00:00Z</updated>
  <title>A Tracker That Learns From Unlabeled Clips</title>
  <summary>We train a tracker on clips without boxes by learning association.</summary>
  <author><name>E</name></author><arxiv:comment>Code: https://github.com/ornek/e</arxiv:comment>
  <link title="pdf" href="http://arxiv.org/pdf/9901.00005v1" rel="related"/>
  <arxiv:primary_category term="cs.CV"/><category term="cs.CV"/></entry>
</feed>"""

K1 = ["tracking", "detection", "video"]
K2 = K1 + ["tracker"]
ESIK = 2
ILGILI = {"9901.00001", "9901.00002", "9901.00005"}     # okurun elle verdiği etiket: A, B, E

print("=== 1. Elle örnek: uydurma 5 kayıt, anahtar kelime puanı ===")
_, _, ornek = atom_ayristir(ORNEK_ATOM)
harf = dict(zip([k["kimlik"] for k in ornek], "ABCDE"))
beklenen = {"K1": [4, 3, 0, 3, 0], "K2": [5, 3, 0, 3, 3]}
for ad, K in [("K1", K1), ("K2", K2)]:
    puanlar = [puan(k, K) for k in ornek]
    secilen = {k["kimlik"] for k, p in zip(ornek, puanlar) if p >= ESIK}
    P, R, dp = kesinlik_duyarlilik(secilen, ILGILI)
    print(f"{ad} = {K}")
    for k, p in zip(ornek, puanlar):
        b = sorted(eslesen(k["baslik"], K)); o = sorted(eslesen(k["ozet"], K))
        print(f"  {harf[k['kimlik']]} v{k['surum']} kod={'var' if kod_var_mi(k) else 'yok'}  "
              f"başlık={b}  özet={o}  puan={p}  {'SEÇİLDİ' if p >= ESIK else '-'}")
    print(f"  seçilen={sorted(harf[i] for i in secilen)}  doğru pozitif={dp}  "
          f"kesinlik={P:.3f}  duyarlılık={R:.3f}")
    assert puanlar == beklenen[ad], (ad, puanlar)
print("elle örnek puanları beklenenle aynı: TAMAM")

# Haftalık seçim: üç ölçüt, her biri 0/1/2 (okurun elle verdiği değer). F >= 4 ve ilgi >= 1 ise kuyruğa.
OLCUT = {"A": (2, 1, 2), "B": (0, 2, 2), "D": (0, 1, 0), "E": (2, 1, 2)}   # (kod, adil ölçüm, ilgi)
print("haftalık seçim F = kod + adil + ilgi:")
for h, (kd, ad, ilg) in OLCUT.items():
    F = kd + ad + ilg
    print(f"  {h}: kod={kd} adil={ad} ilgi={ilg}  F={F}  {'KUYRUĞA' if F >= 4 and ilg >= 1 else 'geç'}")

# OpenReview örneği: dört hakem puanı (uydurma, ölçek 1-10 varsayımı)
hp = np.array([8, 6, 5, 3])
print(f"hakem puanları {hp.tolist()}: ortalama={hp.mean():.2f}  "
      f"std(ddof=0)={hp.std():.3f}  std(ddof=1)={hp.std(ddof=1):.3f}  aralık={hp.max() - hp.min()}")

print("\n=== 2. arXiv kimliğinden bağlantılar (ağ yok) ===")
for ad, adres in baglantilar("2201.03545").items():
    print(f"  {ad:18s} {adres}")
print(f"  {'v1 PDF':18s} {baglantilar('2201.03545', 1)['PDF']}")
print("  kimlik ayrıştırma:", kimlik_ayir("http://arxiv.org/abs/2201.03545v2"),
      kimlik_ayir("http://arxiv.org/abs/cs/0112017v1"))

# ---------------------------------------------------------------- 3. gerçek istek (tek)
print("\n=== 3. Gerçek istek: cs.CV ya da cs.LG, en yeni 200 başvuru ===")
CIKTI.mkdir(exist_ok=True)
onbellek = CIKTI / "0002_arxiv_ham.xml"
PARAMS = {"search_query": "cat:cs.CV OR cat:cs.LG", "sortBy": "submittedDate",
          "sortOrder": "descending", "start": 0, "max_results": 200}
if "--yenile" in sys.argv or not onbellek.exists():
    t0 = time.monotonic()
    url, veri = api_cek(PARAMS)
    onbellek.write_bytes(veri)
    print("istek URL:", url)
    print(f"yanıt: {len(veri)} bayt, {time.monotonic() - t0:.1f} s; önbelleğe yazıldı")
else:
    veri = onbellek.read_bytes()
    print("istek URL:", API + "?" + urllib.parse.urlencode(PARAMS))
    print(f"önbellekten okundu: {len(veri)} bayt (yeni istek için --yenile)")
toplam, sayfa, kayitlar = atom_ayristir(veri)
print(f"totalResults={toplam}  itemsPerPage={sayfa}  alınan kayıt={len(kayitlar)}")

# ---------------------------------------------------------------- 4. denetimler
print("\n=== 4. Denetimler ===")
d1 = len(kayitlar) == sayfa == PARAMS["max_results"]
d2 = all(re.fullmatch(r"\d{4}\.\d{5}", k["kimlik"]) for k in kayitlar)
d3 = all(k["pdf"] for k in kayitlar)
yayinlar = [k["yayin"] for k in kayitlar]
d4 = all(a >= b for a, b in zip(yayinlar, yayinlar[1:]))
d5 = all({"cs.CV", "cs.LG"} & set(k["katlar"]) for k in kayitlar)
print(f"kayıt sayısı = itemsPerPage = max_results (200): {d1}")
print(f"her kimlik YYMM.NNNNN biçiminde: {d2}")
print(f"her kayıtta PDF bağlantısı var: {d3}")
print(f"published azalan sırada (sortBy=submittedDate): {d4}")
print(f"her kayıtta cs.CV ya da cs.LG etiketi var (ana ya da çapraz): {d5}")
assert d1 and d2 and d3 and d4 and d5
ana = {}
for k in kayitlar:
    ana[k["ana_kat"]] = ana.get(k["ana_kat"], 0) + 1
capraz = sum(1 for k in kayitlar if k["ana_kat"] not in ("cs.CV", "cs.LG"))
cok_surum = sum(1 for k in kayitlar if k["surum"] > 1)
print("ana kategori (ilk 6):", sorted(ana.items(), key=lambda x: -x[1])[:6])
print(f"ana kategorisi cs.CV/cs.LG dışında olan (çapraz listelenmiş): {capraz}")
print(f"sürümü v2 ya da sonrası olan: {cok_surum}")
print(f"en yeni published: {yayinlar[0]}   en eski published: {yayinlar[-1]}")
print("bütün denetimler: TAMAM")

# ---------------------------------------------------------------- 5. süzme ve zaman bütçesi
print("\n=== 5. Süzme (K2, eşik 2) ve günlük zaman bütçesi ===")
puanlar = np.array([puan(k, K2) for k in kayitlar])
secilen = [k for k, p in zip(kayitlar, puanlar) if p >= ESIK]
kodlu = sum(kod_var_mi(k) for k in secilen)
t_baslik, t_ozet = 3, 20                       # saniye; varsayım (dersteki hesap)
print(f"puan dağılımı: " + "  ".join(f"{s}:{int((puanlar == s).sum())}" for s in range(int(puanlar.max()) + 1)))
print(f"eşiği geçen: {len(secilen)} / {len(kayitlar)}  (oran {len(secilen) / len(kayitlar):.3f}); "
      f"kod bağlantılı: {kodlu}")
T_hepsi = len(kayitlar) * t_baslik + len(kayitlar) * t_ozet
T_suzgec = len(kayitlar) * t_baslik + len(secilen) * t_ozet
print(f"hepsinin başlık+özeti: {T_hepsi} s = {T_hepsi / 60:.1f} dk")
print(f"bütün başlıklar + yalnız süzülenlerin özeti: {T_suzgec} s = {T_suzgec / 60:.1f} dk")
print(f"yalnız süzülenlerin başlık+özeti: {len(secilen) * (t_baslik + t_ozet)} s = "
      f"{len(secilen) * (t_baslik + t_ozet) / 60:.1f} dk  (eşik 10 dk: "
      f"{'İÇİNDE' if len(secilen) * (t_baslik + t_ozet) <= 600 else 'AŞIYOR'})")
for esik in (2, 3, 4):
    n = int((puanlar >= esik).sum())
    T = n * (t_baslik + t_ozet)
    print(f"  eşik {esik}: {n:3d} makale, {T:4d} s = {T / 60:4.1f} dk  "
          f"{'İÇİNDE' if T <= 600 else 'AŞIYOR'} (bütçe 600 s)")

# ---------------------------------------------------------------- 6. Markdown listesi
md = CIKTI / "0002_arxiv_liste.md"
bugun = datetime.now(timezone.utc).strftime("%Y-%m-%d")
satirlar = [f"# arXiv takip listesi — {bugun}", "",
            f"Sorgu: `{PARAMS['search_query']}`, en yeni {PARAMS['max_results']} başvuru. "
            f"Anahtar kelimeler: {', '.join(K2)}. Eşik: puan >= {ESIK}.", ""]
sirali = sorted(sorted(secilen, key=lambda k: k["yayin"], reverse=True), key=lambda k: -puan(k, K2))
for k in sirali:
    b = baglantilar(k["kimlik"])
    satirlar.append(
        f"- [ ] **{k['baslik']}** — arXiv:{k['kimlik']}v{k['surum']} ({k['ana_kat']}), "
        f"puan {puan(k, K2)}, kod: {'var' if kod_var_mi(k) else 'yok'} — "
        f"[özet]({b['özet sayfası']}) · [PDF]({b['PDF']}) · [HF]({b['HF makale sayfası']}) · "
        f"[alphaXiv]({b['alphaXiv']})")
md.write_text("\n".join(satirlar) + "\n", encoding="utf-8")
print(f"\n=== 6. Markdown listesi: {md.name}, {len(secilen)} madde ===")
print("ilk satırların biçimi (başlıklar kısaltıldı):")
for s in satirlar[:3]:
    print("  " + s)
for k in sirali[:2]:
    print(f"  - [ ] **{k['baslik'][:40]}…** — arXiv:{k['kimlik']}v{k['surum']} ({k['ana_kat']}), "
          f"puan {puan(k, K2)}, kod: {'var' if kod_var_mi(k) else 'yok'} — [özet](…) · [PDF](…) · …")

# ---------------------------------------------------------------- 7. şekiller
fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=150)
deg = np.arange(int(puanlar.max()) + 1)
say = [(puanlar == s).sum() for s in deg]
ax.bar(deg, say, color=["#9aa4af" if s < ESIK else "#1f5fbf" for s in deg])
ax.axvline(ESIK - 0.5, color="#c2571a", ls="--", lw=1.5, label=f"eşik: puan ≥ {ESIK}")
ax.set_xlabel("puan s = 2·|başlık eşleşmesi| + |özet eşleşmesi|")
ax.set_ylabel("makale sayısı")
ax.set_title(f"cs.CV/cs.LG en yeni {len(kayitlar)} başvuru: {len(secilen)} tanesi eşiği geçti")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(CIKTI / "0002_puan_dagilimi.png")
plt.close(fig)

fig, ax = plt.subplots(figsize=(6.4, 3.0), dpi=150)
deger = []
for K in (K1, K2):
    sec = {k["kimlik"] for k in ornek if puan(k, K) >= ESIK}
    deger.append(kesinlik_duyarlilik(sec, ILGILI)[:2])
x = np.arange(2)
ax.bar(x - 0.18, [d[0] for d in deger], 0.36, label="kesinlik", color="#1f5fbf")
ax.bar(x + 0.18, [d[1] for d in deger], 0.36, label="duyarlılık", color="#c2571a")
ax.set_xticks(x, ["K1: tracking, detection, video", "K2: K1 + tracker"])
ax.set_ylim(0, 1.3)
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.1f}".replace(".", ","))   # ondalık virgül
ax.set_ylabel("oran")
ax.set_title("Elle örnek: 'tracker' eklenince duyarlılık 0,67 → 1,00")
ax.legend(frameon=False, loc="upper left", ncol=2)
fig.tight_layout()
fig.savefig(CIKTI / "0002_kesinlik_duyarlilik.png")
plt.close(fig)
print("\nşekiller: 0002_puan_dagilimi.png, 0002_kesinlik_duyarlilik.png")
```

Satır satır önemli noktalar:

- `NS`: Atom yanıtında üç ad alanı vardır. `findtext("a:title", namespaces=NS)` ad alanı olmadan hiçbir şey bulamaz; en sık ayrıştırma hatası budur.
- `atom_ayristir`: sorgu hatalıysa API HTTP 200 ile bir "hata kaydı" döndürebilir; kimliği `api/errors` içerir. Fonksiyon bu durumda durur. `" ".join(...split())` başlık ve özetteki satır sonlarını tek boşluğa indirir.
- `kimlik_ayir`: `(.+?)` tembel eşleşmedir; sondaki isteğe bağlı `v(\d+)` grubunu yutmaz. Sürüm yoksa 1 kabul edilir.
- `eslesen`: çok kelimeli anahtar (ör. "object detection") ardışık belirteç dizisi olarak aranır. Kelime türleri bir kümeye eklenir; tekrar sayılmaz.
- `kod_var_mi`: yalnız yorum ve özet metnine bakar. Kaba bir ilk süzgeçtir; kesin yanıt Hugging Face sayfasındaki bağlı depo ya da makalenin kendisidir.
- 4. bölüm denetimleri: kayıt sayısı, kimlik biçimi, PDF bağlantısı, tarih sırası ve kategori. Biri tutmazsa `assert` betiği durdurur.
- Markdown satırları önce tarihe göre (yeni önce), sonra kararlı sıralamayla puana göre dizilir: aynı puanlı makalelerde yenisi üstte kalır.

Gerçek çıktı. İlk çalıştırma isteği attı (yanıt 486 171 bayt, 1,5 s) ve önbelleğe yazdı. Aşağıdaki çıktı ikinci çalıştırmanındır; aynı veriyi önbellekten okur. Tarihler 30 Kasım 2026 akşamı (UTC) atılan isteğe aittir; senin çalıştırman başka makaleler getirir.

```
=== 1. Elle örnek: uydurma 5 kayıt, anahtar kelime puanı ===
K1 = ['tracking', 'detection', 'video']
  A v1 kod=var  başlık=['tracking']  özet=['detection', 'video']  puan=4  SEÇİLDİ
  B v2 kod=yok  başlık=['detection']  özet=['detection']  puan=3  SEÇİLDİ
  C v1 kod=yok  başlık=[]  özet=[]  puan=0  -
  D v1 kod=yok  başlık=['video']  özet=['video']  puan=3  SEÇİLDİ
  E v1 kod=var  başlık=[]  özet=[]  puan=0  -
  seçilen=['A', 'B', 'D']  doğru pozitif=2  kesinlik=0.667  duyarlılık=0.667
K2 = ['tracking', 'detection', 'video', 'tracker']
  A v1 kod=var  başlık=['tracking']  özet=['detection', 'tracker', 'video']  puan=5  SEÇİLDİ
  B v2 kod=yok  başlık=['detection']  özet=['detection']  puan=3  SEÇİLDİ
  C v1 kod=yok  başlık=[]  özet=[]  puan=0  -
  D v1 kod=yok  başlık=['video']  özet=['video']  puan=3  SEÇİLDİ
  E v1 kod=var  başlık=['tracker']  özet=['tracker']  puan=3  SEÇİLDİ
  seçilen=['A', 'B', 'D', 'E']  doğru pozitif=3  kesinlik=0.750  duyarlılık=1.000
elle örnek puanları beklenenle aynı: TAMAM
haftalık seçim F = kod + adil + ilgi:
  A: kod=2 adil=1 ilgi=2  F=5  KUYRUĞA
  B: kod=0 adil=2 ilgi=2  F=4  KUYRUĞA
  D: kod=0 adil=1 ilgi=0  F=1  geç
  E: kod=2 adil=1 ilgi=2  F=5  KUYRUĞA
hakem puanları [8, 6, 5, 3]: ortalama=5.50  std(ddof=0)=1.803  std(ddof=1)=2.082  aralık=5

=== 2. arXiv kimliğinden bağlantılar (ağ yok) ===
  özet sayfası       https://arxiv.org/abs/2201.03545
  PDF                https://arxiv.org/pdf/2201.03545
  kaynak (TeX)       https://arxiv.org/src/2201.03545
  HF makale sayfası  https://huggingface.co/papers/2201.03545
  alphaXiv           https://www.alphaxiv.org/abs/2201.03545
  v1 PDF             https://arxiv.org/pdf/2201.03545v1
  kimlik ayrıştırma: ('2201.03545', 2) ('cs/0112017', 1)

=== 3. Gerçek istek: cs.CV ya da cs.LG, en yeni 200 başvuru ===
istek URL: http://export.arxiv.org/api/query?search_query=cat%3Acs.CV+OR+cat%3Acs.LG&sortBy=submittedDate&sortOrder=descending&start=0&max_results=200
önbellekten okundu: 486171 bayt (yeni istek için --yenile)
totalResults=469498  itemsPerPage=200  alınan kayıt=200

=== 4. Denetimler ===
kayıt sayısı = itemsPerPage = max_results (200): True
her kimlik YYMM.NNNNN biçiminde: True
her kayıtta PDF bağlantısı var: True
published azalan sırada (sortBy=submittedDate): True
her kayıtta cs.CV ya da cs.LG etiketi var (ana ya da çapraz): True
ana kategori (ilk 6): [('cs.CV', 96), ('cs.LG', 54), ('cs.RO', 12), ('cs.AI', 10), ('cs.CL', 8), ('stat.ML', 6)]
ana kategorisi cs.CV/cs.LG dışında olan (çapraz listelenmiş): 50
sürümü v2 ya da sonrası olan: 0
en yeni published: 2026-11-27T18:59:54Z   en eski published: 2026-11-27T09:11:09Z
bütün denetimler: TAMAM

=== 5. Süzme (K2, eşik 2) ve günlük zaman bütçesi ===
puan dağılımı: 0:147  1:26  2:6  3:20  4:1
eşiği geçen: 27 / 200  (oran 0.135); kod bağlantılı: 3
hepsinin başlık+özeti: 4600 s = 76.7 dk
bütün başlıklar + yalnız süzülenlerin özeti: 1140 s = 19.0 dk
yalnız süzülenlerin başlık+özeti: 621 s = 10.3 dk  (eşik 10 dk: AŞIYOR)
  eşik 2:  27 makale,  621 s = 10.3 dk  AŞIYOR (bütçe 600 s)
  eşik 3:  21 makale,  483 s =  8.1 dk  İÇİNDE (bütçe 600 s)
  eşik 4:   1 makale,   23 s =  0.4 dk  İÇİNDE (bütçe 600 s)

=== 6. Markdown listesi: 0002_arxiv_liste.md, 27 madde ===
ilk satırların biçimi (başlıklar kısaltıldı):
  # arXiv takip listesi — 2026-11-30
  
  Sorgu: `cat:cs.CV OR cat:cs.LG`, en yeni 200 başvuru. Anahtar kelimeler: tracking, detection, video, tracker. Eşik: puan >= 2.
  - [ ] **ZEGO: Large-Scale Egocentric Human Manip…** — arXiv:2611.37282v1 (cs.CV), puan 4, kod: yok — [özet](…) · [PDF](…) · …
  - [ ] **4EVER: Efficient and Exact Rendering for…** — arXiv:2611.37956v1 (cs.CV), puan 3, kod: yok — [özet](…) · [PDF](…) · …

şekiller: 0002_puan_dagilimi.png, 0002_kesinlik_duyarlilik.png
```

- **1. bölüm:** elle örneğin bütün sayıları: *K*₁ ile *P* = *R* = 0,667; *K*₂ ile *P* = 0,750, *R* = 1,000. Puanlar beklenen dizilerle (`[4, 3, 0, 3, 0]` ve `[5, 3, 0, 3, 3]`) aynıdır. *F* değerleri ve hakem puanlarının ortalaması, yayılımı da elle hesapla aynıdır.
- **2. bölüm:** kimlikten beş adres; eski biçim `cs/0112017v1` da doğru ayrılır.
- **3-4. bölüm:** 200 kaydın hepsi beş denetimden geçti. `totalResults = 469498`: bu sorgu arXiv'in bütün geçmişindeki cs.CV ya da cs.LG kayıtlarını sayar. En yeni 200 kayıt yalnız yaklaşık 10 saatlik bir gönderim aralığını (09:11-18:59 UTC) kapsar. 50 kaydın ana kategorisi başkadır (çapraz liste). Hepsi v1'dir; yeni kayıtlarda bu beklenir.
- **5. bölüm:** 200 kaydın 27'si eşiği geçti (oran 0,135). Hepsini gözle tarasaydın başlık ve özet 76,7 dk sürerdi. Eşik 2 bütçeyi az farkla aşar; eşik 3 bütçeye sığar. 27 adayın yalnız 3'ünde yorum ya da özette depo bağlantısı var: kodun durumu çoğu zaman ilk gün belli değildir.
- **6. bölüm:** Markdown dosyasının ilk satırları. Listenin üst sıralarında "video" eşleşmesiyle gelen video üretimi ve görüntüleme makaleleri var. Bu, elle örnekteki D'nin gerçek veride karşılığıdır: "video" kelimesi kesinliği düşürür.

![Gerçek 200 başvurunun anahtar kelime puanı dağılımı ve eşik](gorsel/k2-sek-04.png)

*Şekil 4. cs.CV ya da cs.LG'deki en yeni 200 başvurunun puan dağılımı. 147 makale sıfır puan alır; eşiği (puan ≥ 2) 27 makale geçer.*

![Elle örnekte iki anahtar kelime listesinin kesinliği ve duyarlılığı](gorsel/k2-sek-05.png)

*Şekil 5. Elle örnek: "tracker" eklenince duyarlılık 0,667'den 1,000'e, kesinlik 0,667'den 0,750'ye çıkar.*

### Sık yapılan hatalar

**Hata 1: arXiv'deki makaleyi hakemden geçmiş saymak.** Belirti: bir sonucu "makalede gösterildi" diye aktarırsın; sonra makale reddedilir ya da v2'de sayılar değişir. Neden: arXiv ön baskı sunucusudur; moderasyon hakem değerlendirmesi değildir. Düzeltme: notuna sürümü yaz (ör. v1); kabul iddiasını toplantının kabul listesinden, açık süreçse OpenReview'dan doğrula.

**Hata 2: Sürümü kaydetmemek ve published ile updated'i karıştırmak.** Belirti: notundaki tablo ile makaledeki tablo uyuşmaz. Neden: kimliği sürümsüz kaydettin; arXiv şimdi v3'ü gösteriyor. Ya da API'deki `updated` alanını ilk yayın tarihi sandın; o alan dönen sürümün tarihidir, ilk sürümünki `published`'tır. Düzeltme: kimliği sürümle kaydet (`2201.03545v2`); "Submission history"ye bak.

**Hata 3: API'yi döngüde sınırsız çağırmak.** Belirti: istekler boş ya da hatalı döner, ya da erişimin kısıtlanır. Neden: istekler arasında bekleme yok, her çalıştırmada aynı veri yeniden çekiliyor, `max_results` büyük bir döngüde artırılıyor. Düzeltme: istekler arasında en az 3 saniye; sonucu önbelleğe yaz; günlük takip için tek istek yeter.

**Hata 4: Anahtar kelime listesini ölçmeden büyütmek.** Belirti: liste her gün uzar; ya da önemli bir makaleyi bir hafta sonra bültende görürsün. Neden: kök farkları ("tracker" ↔ "tracking") ve çok anlamlı kelimeler ("video" hem takip hem üretim) ölçülmedi. Düzeltme: ayda bir 30-50 başlığı elle etiketle, *P* ve *R*'yi hesapla, kelimeyi ve eşiği sayıya göre değiştir.

**Hata 5: Oy ve yıldızı kalite ölçüsü sanmak.** Belirti: kuyruk yalnız büyük kurumların makaleleriyle dolar. Neden: Trending Papers ve GitHub yıldızı ilgiyi ölçer. Düzeltme: topluluk sinyalini yalnız "kod var mı" ve "insanlar kullanıyor mu" sorusu için kullan; "ölçüm adil mi" ölçütünü makalenin tablosundan sen ver.

**Hata 6: Eski Papers with Code bağlantısına ve tablosuna güvenmek.** Belirti: bir yazıdaki `paperswithcode.com/sota/…` bağlantısı artık o tabloyu açmaz. Neden: site Temmuz 2025'te kapandı. Düzeltme: karşılaştırmayı makalelerin kendi tablolarından, aynı protokolü denetleyerek kur.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Notuna "arXiv:2201.03545" yazdın, sürüm yazmadın. Bir yıl sonra bu kimlik hangi metni gösterir?

a) Her zaman v1'i, çünkü kimlik ilk gönderimi gösterir

b) Konferansta kabul edilen sürümü

c) O gün arXiv'deki en son sürümü

d) Hiçbirini; sürümsüz kimlik geçersizdir

**Soru 2.** Bir ICLR başvurusu reddedilmiş; OpenReview'da dört hakem puanı 8, 6, 5, 3. Önce ne yaparsın?

a) Makaleyi okumam; reddedildiyse yöntem yanlıştır

b) Üst değerlendirmeyi ve en düşük puanlı hakemin itirazlarıyla yazar yanıtını okurum

c) Yalnız ortalamaya bakarım; 5,5 olduğu için sınırdadır, okumaya değmez

d) Yalnız en yüksek puanlı hakemi okurum; o makaleyi en iyi anlamıştır

**Soru 3.** Süzgecin 4 makale seçti; bunların 3'ü ilgili. O gün toplam 3 ilgili makale vardı. Kesinlik ve duyarlılık nedir?

a) *P* = 1,00, *R* = 0,75

b) *P* = 0,75, *R* = 0,75

c) *P* = 0,50, *R* = 1,00

d) *P* = 0,75, *R* = 1,00

**Soru 4.** Papers with Code Temmuz 2025'te kapanınca en çok ne kayboldu?

a) Görev ve veri kümesi bazlı kıyaslama tabloları ile eski tablo bağlantıları

b) arXiv'deki makalelerin PDF'leri

c) Hugging Face'teki model ağırlıkları

d) OpenReview'daki hakem yorumları

**Soru 5.** Günde 200 başlık geliyor; başlık başına 3 s, özet başına 20 s. Bütçe 600 s. Hangi düzen bütçeye sığar?

a) Bütün başlıkları gözle tara, ilginç 20 makalenin özetini oku

b) Bütün başlıkları ve özetleri gözle oku

c) Betik puanla süzsün; yalnız seçilen 21 makalenin başlık ve özetini oku

d) Bütün başlıkları gözle tara, ilginç 5 makalenin özetini oku

### Kendin yap

1. **Kendi süzgecini ölç.** `K2` listesini kendi işine göre yeniden yaz (ör. "re-identification", "multi-object", "detr"). Betiği bir gün sonra `--yenile` ile çalıştır. Gelen ilk 40 başlığı süzgece bakmadan elle "ilgili / ilgisiz" diye etiketle. Eşik 2 ve 3 için *P* ve *R*'yi hesapla. Hangi eşiği seçersin? **Yol gösterme:** Etiketi süzgeç sonucunu görmeden ver; görürsen etiketin süzgece kayar. Her eşik için *S*, *I* ve *S* ∩ *I*'yı yaz, sonra iki kesri hesapla. Seçim kuralı: önce *R*'nin kabul edilebilir alt sınırını koy (ör. 0,8). Bu sınırı sağlayan eşikler arasında `n(t_b + t_o) ≤ 600` s koşulunu sağlayan en düşük eşiği seç. Hiçbiri sağlamıyorsa kelime listesini daralt (çok anlamlı kelimeyi çıkar ya da `ti:` ile yalnız başlıkta ara).
2. **Reddedilmiş bir makaleyi değerlendir.** OpenReview'da kendi alanına yakın, reddedilmiş ya da geri çekilmiş bir ICLR başvurusu bul. Puanların ortalamasını, standart sapmasını ve aralığını hesapla. En düşük puanlı hakemin üç itirazını "deney eksikliği / iddia-kanıt uyuşmazlığı / sunum" diye sınıfla. Yazar yanıtı hangilerini kapattı? Makale daha sonra başka bir yerde yayımlandı mı (arXiv yorum alanı, yeni sürüm)? **Yol gösterme:** Sonucu bir tabloya yaz: itiraz, tür, yazar yanıtı (yeni deney var / açıklama / yanıt yok), kapandı mı. Deney eksikliği türündeki kapanmamış itirazlar senin yeniden üretme planının (Ders 0004 ve 0006) "eksik deney listesi"ne girer. Ret kararı makalenin fikrini değil, o sürümdeki kanıtı değerlendirir; notuna bu ayrımı yaz.
3. **Bir haftalık takip düzeni ve Medium yazısı.** RSS okuyucuna `https://rss.arxiv.org/rss/cs.CV+cs.LG` akışını, e-postana Hugging Face Trending Papers günlük bültenini ekle. Bir hafta boyunca her gün tarama süresini dakika olarak ve kuyruğa eklenen aday sayısını yaz. Haftanın sonunda *F* ≥ 4 ölçütüyle seçim yap. Medium yazısı başlığı önerisi: "Günde 10 Dakikada Makale Takibi: arXiv API, Hugging Face Papers ve OpenReview ile Bir Süzgeç Zinciri". **Yol gösterme:** Ölçülecek tablo: gün, tarama süresi (dk), görülen başlık, aday, kaynak (betik / HF / bülten). Haftanın sonunda ortalama süre 10 dakikayı aşıyorsa eşiği artır ya da bir kanalı kapat. Yazı için üç şekil fikri: (1) Şekil 1 gibi süzgeç zinciri, (2) kendi verinle puan dağılımı (Şekil 4), (3) iki kelime listesinin kesinlik-duyarlılık karşılaştırması (Şekil 5).

## Konu 3: Konferanslar ve hakem süreci

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 0001).** Keshav'ın birinci geçişinin sonunda hangi beş soru yanıtlanır?

**Soru 2 (Ders 0002).** arXiv'deki bir makalenin v1 sürümü hakemden geçmiş midir?

**Soru 3 (Ders 0002).** OpenReview'da bir makalenin sayfasında neler okunur?

### Neden gerekli

ML ve bilgisayarlı görüde (computer vision) en güncel sonuçlar dergide değil, konferansta yayımlanır. Bir makalenin "CVPR 2026" etiketi şunu söyler: makale bir son tarihe (deadline) yetişti, çift kör hakem sürecinden geçti ve bir alan başkanı (area chair, AC) kabul önerdi.

Mühendis olarak bu süreci üç nedenle bilmelisin:

- **Okur olarak:** kabul etiketi bir kalite işaretidir ama gürültülüdür. Ne kadar gürültülü olduğunu sayıyla bilmek, makaleyi doğru tartmanı sağlar.
- **Yazar olarak:** son tarihi kaçırmak bir yıl kaybettirebilir. Anonimlik kuralını çiğnemek, makaleyi okunmadan reddettirir.
- **Takipçi olarak:** kabul listesi, sözlü sunumlar ve eğitim oturumları alanın yönünü en hızlı gösteren kaynaktır. Keshav da literatür taramasında en iyi konferansların son bildiri kitaplarını (proceedings) taramayı önerir (Keshav 2007, Bölüm 3).

**Tarih kuralı.** Bu dersteki her tarih ilgili konferansın resmî "Dates" sayfasından 2026-12-01'de okundu. Tarihler her yıl değişir. Başvurmadan önce takvimi her yıl resmî sayfadan yeniden doğrula. Bu kuralın kendisi dersin konusudur (Bölüm 4).

### Sezgi

Bir konferans bildirisinin yolu bir boru hattıdır. Makale son tarihte girer. Önce biçim ve anonimlik denetiminden geçer. Sonra hakemlere atanır. Hakemler yorum yazar. Yazar kısa bir yanıt (rebuttal) verir. Hakemler ve alan başkanı tartışır. Alan başkanı meta değerlendirme (meta-review) yazar. Program başkanları (program chairs, PC) son kararı verir. Kabul edilen makale bir sunum türü alır.

![Konferans hakem süreci: başvurudan karara ve sunum türüne](gorsel/k3-sek-01.png)

*Şekil 1. Hakem sürecinin iki aşaması. Masa denetiminde anonimliği bozan ya da sayfa sınırını aşan makale okunmadan reddedilir (masa reddi). CVPR'da alan başkanı kararını iki AC ile birlikte "AC üçlüsü" içinde tartışır; son kararı program başkanları verir (CVPR 2026 Reviewer Guidelines).*

İkinci sezgi takvimle ilgilidir. Her konferans yılda bir kez bu boru hattını çalıştırır. Boru hatları birbirine eklenir: bir konferansın karar günü, öbürünün son tarihinden birkaç hafta öncedir. Reddedilen makale düzeltilip bir sonrakine gönderilir. Aşağıdaki şekil 2026 takvim yılını gösterir.

![2026 takvim yılında beş konferansın son tarih, yanıt, karar ve konferans günleri](gorsel/k3-sek-02.png)

*Şekil 2. 2026 takvim yılında beş konferansın son tarih, yanıt, karar ve ana oturum günleri (resmî Dates sayfaları). Görü topluluğunun yılı CVPR ile başlar. CVPR kararından (20 Şubat) 13 gün sonra ECCV son tarihi gelir (5 Mart). 2025'te ECCV'nin yerinde ICCV vardı (son tarih 7 Mart 2025). ICML satırındaki kısa çubuk yalnız yanıtın son gününü (30 Mart) gösterir.*

Üçüncü sezgi hakem kararının gürültüsüyle ilgilidir. Aynı makaleyi iki ayrı kurula verirsen iki kurul her zaman aynı kararı vermez. NeurIPS bunu iki kez ölçtü (2014 ve 2021). Bölüm 8 bu ölçümü olasılıkla okur.

### Yöntem: adım adım yapı ve ölçütler

Bu derste türetilecek az formül var. Bölümlerin çoğu sürecin yapısını ve her adımdaki ölçütü verir. Bölüm 8 kabul oranı ve hakem tutarlılığı için tam türetme içerir.

#### 1. Altı konferans

Altısı iki gruba ayrılır. Görü (vision) konferansları: CVPR, ICCV, ECCV. Genel ML konferansları: NeurIPS, ICLR, ICML. Görü makalesi altısına da gönderilebilir; tespit ve takip gibi uygulamalı işler çoğunlukla ilk üçe gider.

![Tablo](gorsel/k3-tab-01.png)

Notlar. CVPR'ın şehri resmî takvim sayfasında yazılı değil; sayfa "Visiting Denver" bağlantısı verir ve Denver saat dilimini kullanır. ICLR 2026 ve ICML 2026 takvim sayfaları yer adı vermez; bu yüzden tabloda yer yoktur. NeurIPS 2026 üç şehirde ayrı ayrı yapılır; ana oturum günleri şehre göre değişir (Sidney 8-10 Aralık; Atlanta 9-11 Aralık; Paris 9-11 Aralık).

#### 2. Yıllık döngü: beş evre

Her konferansın döngüsü aynı beş evreden geçer. Adları resmî takvimlerdeki adlardır:

1. **Başvuru.** Çoğu konferansta iki son tarih vardır: önce özet ya da kayıt (abstract / paper registration), birkaç gün sonra tam metin. CVPR'da ek materyal (supplementary material) için bir hafta daha süre verilir.
2. **Hakem değerlendirmesi.** Hakemler yorum ve puan yazar. Son tarihten yorumların açılmasına 1,5-2,5 ay geçer (ICLR 2026: 48 gün; CVPR 2027: 70 gün). Yazar bu sürede beklemekten başka bir şey yapamaz.
3. **Yanıt (rebuttal) ya da tartışma.** Yorumlar yazara açılır. CVPR'da yazar bir hafta içinde tek sayfalık bir PDF yanıt yükler. OpenReview kullanan ICLR ve NeurIPS'te yazar, hakem ve AC belirli bir süre boyunca yazışır.
4. **Karar.** AC meta değerlendirme yazar; program başkanları kararı açıklar. Kabul edilen makale kamera hazır (camera-ready) sürümü yükler.
5. **Konferans.** Atölye (workshop) ve eğitim oturumu (tutorial) günleri ana oturumun bir yanına eklenir.

Evrelerin süresini resmî tarihlerden gün farkıyla ölçeriz. Kural: iki tarih arasındaki gün sayısı = başlangıç ayında kalan gün + aradaki tam ayların gün sayısı + bitiş ayındaki gün. CVPR 2027 için elle hesap Elle örnek, Adım 2'dedir. Kod bütün konferansların farkını tablo olarak verir.

![Tablo](gorsel/k3-tab-02.png)

Bu tablodan çıkan kalıp: genel ML konferansları yıla yayılır (ICML yaz, NeurIPS kış, ICLR bahar). Görü konferansları yazın ve sonbaharda toplanır. Her konferansta son tarihten karara 3-5 ay geçer (kod çıktısı: 92 ile 141 gün arası).

#### 3. ICCV tek yıllarda, ECCV çift yıllarda

ICCV ve ECCV iki yılda bir yapılır ve birbirini tamamlar. ICCV 2025 sayfası konferansı "biennial" (iki yılda bir) diye tanımlar. ECCV sayfası ECCV'nin çift yıllarda yapıldığını açıkça yazar. Sonuç: görü topluluğunun her yıl iki büyük toplantısı olur. Yaz başında CVPR; sonbaharda ICCV (tek yıl) ya da ECCV (çift yıl).

Pratik sonucu: ICCV ve ECCV'nin son tarihi Mart başındadır. CVPR kararı Şubat sonunda gelir. CVPR'dan reddedilen makalenin yazarı, yorumları okuyup makaleyi düzeltmek için birkaç hafta bulur. 2026'da bu ara 13 gündü (Adım 2). Bu ara kısadır: düzeltme planını karar gelmeden yapmak gerekir.

#### 4. Son tarih takibi ve saat dilimi

Son tarih bir an'dır; gün değildir. Konferanslar bu anı farklı saat dilimleriyle yazar:

- **AoE (Anywhere on Earth):** UTC−12. Dünyanın herhangi bir yerinde o gün bitmediyse süre devam eder. CVPR, ICLR, ICML ve NeurIPS son tarihleri AoE'dir.
- **HST:** Hawaii saati, UTC−10. ICCV 2025 son tarihi böyle yazıldı.
- **UTC:** ECCV 2026 son tarihi "22:00 UTC" idi.

Çeviri kuralı. Yerel saat *t*, dilim farkı Δ (saat) olsun. UTC saati `t_UTC = t − Δ` olur. Türkiye saati (TSİ) UTC+3'tür; `t_TSİ = t_UTC + 3`. İkisini birleştir:

![Formül: t_{\text{TSİ}} = t - \Delta + 3](gorsel/k3-form-01.png)

AoE için Δ = −12: `t_TSİ = t + 15` saat. 23:59 AoE, ertesi gün 14:59 TSİ eder. HST için Δ = −10: *t* + 13 saat. UTC için Δ = 0: *t* + 3 saat. Dikkat: ECCV 2026'nın 22:00 UTC son tarihi TSİ'de ertesi gün 01:00'dir. AoE'ye alışan biri bunu 14 saat geç sanabilir.

Takip araçları ve doğrulama kuralı:

- **Konferansın resmî "Dates" sayfası** tek bağlayıcı kaynaktır. Her konferans her yıl yeni sayfa açar (ör. `cvpr.thecvf.com/Conferences/2027/Dates`).
- **AI Deadlines listesi** (`aideadlin.es`) birçok konferansın geri sayımını tek sayfada verir. Sayfanın kendi notuna göre 2016-2021 arasında ilk yazarı bakımını yaptı, sonra Papers with Code devraldı. 2026-12-01'de sayfadaki en yeni kayıtlar 2024 etkinlikleriydi; saatler America/New\_York dilimindeydi. Hugging Face'te de "AI Deadlines" adlı bir Space var. İkisi de yardımcıdır; bağlayıcı değildir.
- **Kural:** listeden tarihi gör, resmî sayfadan doğrula, takvimine resmî saat dilimiyle ve TSİ karşılığıyla yaz. Kayıt (özet) son tarihini de yaz: kaçırırsan tam metni yükleyemezsin.

#### 5. Çift kör hakem süreci ve anonimlik kuralları

Çift kör (double-blind) süreçte yazar hakemi bilmez, hakem de yazarı bilmez. CVPR'da yazar AC'yi de bilmez (CVPR 2026 Author Guidelines). ICLR 2026 ve TMLR de çift kördür. Amaç: kararın kişiye ya da kuruma göre değil, makaleye göre verilmesi.

CVPR 2026 yazar kurallarından somut ölçütler:

1. **Metin anonim olur.** Teşekkür bölümünde, ek materyalde ve tanıtım videosunda yazar ya da kurum adı geçmez. Anonim olmayan makale hakeme gitmeden reddedilir (masa reddi, desk reject).
2. **Kendine atıf:** eşzamanlı başvurduğun başka bir makalen varsa anonim sürümünü ek materyale koyarsın, ona atıf yaparsın ve farkı açıklarsın.
3. **arXiv serbesttir.** arXiv'e koymak anonimlik ihlali sayılmaz. Ama arXiv sayfasında makaleyi "CVPR'a gönderildi" diye anmak ihlaldir. Basına konuşmak kabul kararına kadar yasaktır.
4. **Hakem de kurala uyar.** Hakem yazarı bulmak için web'de ön baskı aramaz. Benzer fikir arXiv'de çıktı diye makaleyi yalnız bu gerekçeyle reddetmez (CVPR 2026 Reviewer Guidelines).
5. **Yanıt da anonimdir.** CVPR yanıtı tek sayfadır; dış bağlantı (kod, video) içeremez. Yazar yeni katkı ya da yeni deney sonucu, hakem özellikle istemedikçe eklememelidir; istenmeyen yeni sonuçları hakem dikkate almaz.
6. **Sayfa sınırı:** CVPR'da 8 sayfa (şekil ve tablolar dahil), kaynakça ayrı. ICLR 2026'da başvuruda 9 sayfa; yanıt evresinde ve kamera hazır sürümde 10 sayfa.
7. **Çift başvuru (dual submission):** CVPR'da hakem süresince başka bir başvuruyla yüzde 20 ya da daha çok örtüşen içerik yasaktır. Kaynakça hariç 4 sayfadan uzun, hakemli bir atölye bildirisi "yayın" sayılır. arXiv sürümü yayın sayılmaz.
8. **Karşılıklı hakemlik (reciprocal reviewing):** CVPR 2026'da yazarlar muaf tutulmadıkça hakem havuzuna otomatik eklenir. ICLR 2026'da 3 ya da daha çok başvurusu olan yazar en az 6 makaleye hakemlik yapar.
9. **LLM kuralı:** CVPR 2026'da var olmayan kaynağa atıf yapan makale fark edildiğinde reddedilir. Hakemi ya da otomatik aracı yönlendirmek için makaleye gizli talimat koymak etik ihlal sayılır.

#### 6. Hakem puanı ölçekleri ve alan başkanı kararı

Her konferans kendi hakem formunu kullanır ve formu yıldan yıla değiştirebilir. Somut bir örnek: NeurIPS 2025 hakem formu.

![Tablo](gorsel/k3-tab-03.png)

Ölçekte "orta" yoktur: 6 basamak, kabul ile ret arasında bir sınır çizer (4 ve üstü kabul tarafı). ICLR ve CVPR kendi ölçeklerini kullanır. ICLR 2026 ve CVPR 2026 hakem rehberi sayfaları puan basamaklarını vermez (2026-12-01'de okundu); form OpenReview'da yalnız hakemlere açıktır. Bu iki konferansın basamakları bu derste verilmez; resmî siteden ve OpenReview formundan bakılır. CVPR yanıt sonrası hakemden "son öneri" (final recommendation) ister. Başvurduğun yılın formunu resmî hakem rehberinden oku.

**Karar ortalama değildir.** Puanları özetlemenin iki basit yolu vardır. *n* hakemin puanı *s*ᵢ, güveni *w*ᵢ olsun:

![Formül: \bar s = \frac{1}{n}\sum_{i=1}^{n} s_i, \qquad \bar s_w = \frac{\sum_{i=1}^{n} w_i s_i}{\sum_{i=1}^{n} w_i}](gorsel/k3-form-02.png)

İkisi de yardımcı sayıdır. AC kararı bu sayılardan biri değildir. AC yorumların gerekçesini, yazar yanıtını ve tartışmayı okur. Bir hakemin "yöntem yanlış" gerekçesi doğruysa, öbür iki yüksek puan makaleyi kurtarmaz. Tersine, düşük puan yanıtta çürütülmüşse AC onu az tartar.

CVPR 2027 takvimi bu adımları sırayla gösterir: hakemlerin son önerisi 5 Şubat, AC meta değerlendirme taslağı 11 Şubat, son meta değerlendirme ve AC kararı 19 Şubat, ilan 25 Şubat 2027. CVPR'da AC taslak kararını iki AC ile "AC üçlüsü" (AC triplet) içinde tartışır. Son kararı program başkanları verir (CVPR 2026 Reviewer Guidelines).

#### 7. Ana oturum, poster, sözlü sunum ve atölye

- **Ana oturum (main conference) bildirisi:** yukarıdaki hakem sürecinden geçen makaledir. Konferansın bildiri kitabına girer.
- **Poster:** kabul edilen makalelerin büyük çoğunluğu posterle sunulur. Yazar posterin başında durur, okuyucuyla konuşur.
- **Sözlü sunum (oral):** kabul edilenlerin küçük bir kesri sahnede sunulur. Ara düzey de vardır: CVPR'da "öne çıkan" (highlight), NeurIPS'te "spotlight". Bu etiketler konferansın içinde ek bir seçimdir; NeurIPS 2021 deneyi bu seçimin kabul kararından da gürültülü olduğunu buldu (Bölüm 8).
- **Atölye (workshop):** ana oturumun öncesinde ya da sonrasında, dar bir konuda bir günlük toplantıdır. Kendi çağrısı, kendi son tarihi ve kendi hakemleri vardır. Hakem süreci çoğu zaman daha hafiftir. Dikkat: CVPR kuralına göre kaynakça hariç 4 sayfadan uzun, hakemli atölye bildirisi yayın sayılır; aynı işi sonra ana oturuma gönderemezsin.
- **Eğitim oturumu (tutorial):** bir konuyu baştan anlatan yarım ya da tam günlük derstir. Makale değildir; yeni bir alana girmenin en hızlı yoludur.

#### 8. Kabul oranının anlamı ve sınırı

**Tanım.** *N* başvuru, *K* kabul varsa kabul oranı (acceptance rate) *r* = *K*/*N*. CVPR 2025: 2872/13008 ≈ 0,2208. CVPR 2026: 4089/16092 ≈ 0,2541 (resmî basın metinleri; Adım 1).

**Anlamı.** *r* seçiciliği ölçer: başvuranların ne kadarı kabul aldı. CVPR 2026 metni son beş yılda oranın "yüzde 20'lerin alt-orta" aralığında kaldığını yazar.

**Sınırı 1: payda değişir.** Başvuru sayısı 2025'ten 2026'ya yüzde 24 arttı. Oran bir kalite eşiği değildir; havuzun büyüklüğüne ve bileşimine bağlıdır. İki yılın oranını karşılaştırmak iki farklı havuzu karşılaştırmaktır.

**Sınırı 2: tek bir kararın gürültüsü.** Bunu ölçmenin yolu tutarlılık deneyidir (consistency experiment). NeurIPS 2021'de başvuruların yaklaşık yüzde 10'u rastgele seçildi ve iki ayrı kurula verildi. 882 çift makalenin 203'ünde iki kurul farklı karar verdi: yüzde 23,0. Çift makalelerin ortalama kabul oranı yüzde 22,7 idi. 2014 deneyinde bu oran yüzde 25,9'du (NeurIPS blogu, 2021). Bu sayıları anlamak için bir taban gerekir.

**8a. Rastgele karar tabanı (türetme).**

Varsayım R: her kurul her makaleyi öbür kuruldan bağımsız olarak *p* olasılıkla kabul eder (makalenin kendisine bakmaz). *A* ve *B* iki kurulun kararı olsun; 1 kabul, 0 ret.

![Türetme kartı: 8. Kabul oranının anlamı ve sınırı](gorsel/k3-tur-01.png)

*Türetme kartı: Kabul oranının anlamı ve sınırı (adımlar numaralı).*

*p* = 0,227 koy: `D_(rastgele) = 2·0,227·0,773 = 0,350942`. Blogun verdiği yüzde 35,1 tabanı budur. Gözlenen yüzde 23,0 bu tabandan belirgin biçimde küçüktür: kararlar rastgele değildir. Ama sıfırdan da çok uzaktır.

**8b. Bağımlılık altında genel özdeşlik.** Şimdi R varsayımını bırak. Yalnız iki kurulun da aynı oranda kabul ettiğini varsay: *P*(*A* = 1) = *P*(*B* = 1) = *p*. *P*₁₁ = *P*(*A* = 1, *B* = 1) olsun.

![Türetme kartı: 8. Kabul oranının anlamı ve sınırı](gorsel/k3-tur-02.png)

*Türetme kartı: Kabul oranının anlamı ve sınırı (adımlar numaralı).*

Bu özdeşlik hiçbir dağılım varsayımı istemez. NeurIPS 2021 sayılarıyla: *D*/(2*p*) = 0,2302/0,454 ≈ 0,507. Blog bu sayıyı ayrıca yüzde 50,6 olarak verir. Okuyuşu: bir kurulun kabul ettiği makalelerin yaklaşık yarısını öbür kurul reddetti. Küçük fark *p*'nin yuvarlanmasından ya da iki kurulun kabul oranlarının tam eşit olmamasından gelebilir; blog ayrı oranları vermez. Uç durumlar: *P*₁₁ = *p* ise (tam uyum) *D* = 0. *P*₁₁ = *p*² ise (bağımsızlık) *D* = 2*p*(1 − *p*); 8a'nın sonucu geri gelir.

**8c. Gürültülü puan modeli.** Tutarsızlığı kurulun gürültüsüne bağlayan basit bir model kuralım. Bu model bir okuma aracıdır; NeurIPS'in kendi modeli değildir.

Varsayımlar (bu derste *q* kalite demektir; dropout tutma olasılığı değildir): (M1) Makalenin gerçek kalitesi *q* ∼ 𝒩(0, 1). (M2) Kurulun puanı `s_A = q + σε_A`, `s_B = q + σε_B`; `ε_A, ε_B ∼ 𝒩(0, 1)`, birbirinden ve *q*'dan bağımsız. (M3) Her kurul puanı en yüksek *p* kesri kabul eder.

![Türetme kartı: 8. Kabul oranının anlamı ve sınırı](gorsel/k3-tur-03.png)

*Türetme kartı: Kabul oranının anlamı ve sınırı (adımlar numaralı).*

**Ayar.** *D*(*σ*) = 0,2302 denklemini *σ* için sayısal olarak çözeriz (kod, `brentq`). Sonuç: *σ* ≈ 0,893, *ρ* ≈ 0,556. Okuyuşu: bu modelde iki kurulun puanı arasındaki korelasyon yaklaşık 0,56'dır. Kurul puanının varyansının yaklaşık yüzde 44'ü (1 − *ρ*) kurula özgü gürültüdür.

**Hakem sayısının etkisi.** Kurul *m* hakemin ortalamasını alırsa ve her hakemin gürültüsü bağımsız *σ*ₕ ise, ortalamanın gürültüsü *σ* = *σ*ₕ/√*m* olur (bağımsız değişkenlerin ortalamasının varyansı *σ*ₕ²/*m*). Hakem sayısını 4 katına çıkarmak gürültüyü yalnız yarıya indirir. Gerçekte hakemler bağımsız değildir (aynı tartışmayı okur); bu formül iyimser bir sınırdır.

**Modelin sınırı.** Kalite tek boyutlu ve normal dağılımlı varsayıldı. Gerçekte "kalite" konuya ve okura göre değişir. Ayarlanan *σ* bir ölçüm değil, gözlemle uyumlu bir değerdir. Doğru okuma şudur: sınırdaki makalelerde tek bir kabul ya da ret kararı zayıf bir kanıttır. Çok iyi ve çok zayıf makalelerde kurullar daha çok uyuşur (8c'nin modelinde bu, eşikten uzak *q* değerlerine karşılık gelir).

#### 9. OpenReview'da açık hakem süreci (ICLR, NeurIPS)

OpenReview (`openreview.net`) hakem sürecini web üzerinde yürüten bir platformdur. Konferans neyin açık olacağını kendisi seçer:

- **ICLR 2026:** resmî hakem yorumları anonimdir ve OpenReview'da herkese açıktır. Giriş yapan herkes herkese açık yorum yazabilir; yazar, hakem ya da AC olmayanın yorumu isimlidir. Reddedilen makalenin yorumları ve başvurduğu sürüm sitede kalır. Son tarihten sonra geri çekilen makale açık bir "geri çekilenler" bölümünde kalır ve anonimliği hemen kalkar (ICLR 2026 Author Guide).
- **NeurIPS 2025:** kabul edilen makalelerin hakem yorumları, meta değerlendirmesi ve yazarla tartışma karardan sonra açılır. Reddedilen makalenin yazarı isterse bunları açabilir (NeurIPS 2025 Reviewer Guidelines).
- **CVPR:** yazar rehberi bütün yazarlar için güncel bir OpenReview profili ister. Rehber, hakem yorumlarının yayımlanmasından söz etmez.

Okur için anlamı: ICLR ve NeurIPS makalesinin OpenReview sayfası bir ikinci geçiş notu gibidir (Ders 0001). Hakemlerin bulduğu zayıf yanları, yazarın yanıtını ve AC'nin gerekçesini oradan okursun. Bunu Ders 0002'deki takip düzenine ekle.

#### 10. Dergi (TPAMI, IJCV, TMLR) ile konferans farkı

![Tablo](gorsel/k3-tab-04.png)

TPAMI (IEEE Transactions on Pattern Analysis and Machine Intelligence) ve IJCV (International Journal of Computer Vision) görünün köklü dergileridir. Konferans makalesinin genişletilmiş sürümü sık sık bu dergilerde yayımlanır.

TMLR (Transactions on Machine Learning Research) daha yeni bir dergidir. Hakem sürecini OpenReview'da yürütür, çift kördür, sürekli başvuru alır ve kısa hakem süresi hedefler. Kabul ölçütü iki sorudur: (1) iddialar doğru ve ikna edici kanıtla destekleniyor mu? (2) TMLR okurlarından bazılarını bulgular ilgilendirir mi ve makale bulguları açıkça anlatır mı? TMLR teknik doğruluğu öznel önem yargısının önüne koyar (TMLR acceptance criteria). Yani "yeterince yeni değil" tek başına ret gerekçesi değildir. Bu, yeniden üretme ve dikkatli olumsuz sonuç makaleleri (Modül 2) için iyi bir yerdir.

#### 11. Konferans bildirisini takip yolu

1. **Kabul listesi.** Karar gününden sonra konferans sitesinde kabul edilen makaleler listelenir. CVPR ve ICCV makalelerinin açık erişim sürümleri CVF Open Access'te (`openaccess.thecvf.com`) yayımlanır; son sürüm IEEE Xplore'dadır. ICLR ve NeurIPS makaleleri OpenReview'da da bulunur.
2. **Öne çıkan makaleler.** Sözlü sunum, öne çıkan ve ödül alan makaleler listeyi daraltır. Ama Bölüm 8'i hatırla: bu seçim de gürültülüdür. Kendi filtreni (Ders 0002: kod var mı, ölçüm adil mi, problemimle ilgisi) yine uygula.
3. **Eğitim oturumu kayıtları.** Tutorial ve atölye sayfaları slaytları ve çoğu zaman kayıtları verir. Yeni bir alana girerken önce bir tutorial izle, sonra makale oku.
4. **Literatür taraması.** Keshav'ın yöntemi: anahtar makalelerin yazarlarının nerede yayımladığına bak; bu sana en iyi konferansları verir. Sonra bu konferansların son bildiri kitaplarını hızlıca tara (Keshav 2007, Bölüm 3).

### Elle örnek: oranlar, takvim, saat ve iki kurul

Her ara sonucu yazıyoruz. Kod (bir sonraki bölüm) her sonucu yeniden hesaplar.

#### Adım 1: kabul oranı ve başvuru artışı

CVPR 2025: 2872/13008. 13008×0,22 = 2861,76. Kalan 2872 − 2861,76 = 10,24. 10,24/13008 ≈ 0,00079. Toplam ≈ 0,2208. Resmî metin "yüzde 22" der.

CVPR 2026: 4089/16092. 16092×0,25 = 4023. Kalan 66. 66/16092 ≈ 0,0041. Toplam ≈ 0,2541.

Başvuru artışı: 16092/13008 = 1 + 3084/13008. 3084/13008 ≈ 0,2371. Resmî metin "yüzde 24" der.

#### Adım 2: CVPR 2027 takviminde gün sayısı

Son tarih 16 Kasım 2026. Yorumlar 25 Ocak 2027. Kasım'da kalan gün: 30 − 16 = 14. Aralık: 31. Ocak'ta 25 gün. Toplam 14 + 31 + 25 = 70 gün.

Karar 25 Şubat 2027: 25 Ocak'tan Ocak sonuna 6 gün, Şubat'ta 25 gün. 70 + 6 + 25 = 101 gün.

Ana oturum 22 Haziran 2027. 2027 artık yıl değil; Şubat 28 gün. 25 Şubat'tan Şubat sonuna 3 gün; Mart 31; Nisan 30; Mayıs 31; Haziran'da 22. 3 + 31 + 30 + 31 + 22 = 117. Toplam 101 + 117 = 218 gün.

CVPR 2026 kararı (20 Şubat 2026) ile ECCV 2026 son tarihi (5 Mart 2026) arası: Şubat'ta 28 − 20 = 8 gün, Mart'ta 5 gün. Toplam 13 gün.

#### Adım 3: son anın Türkiye saati

Kural: `t_TSİ = t − Δ + 3`.

- CVPR 2027, 16 Kasım 23:59 AoE, Δ = −12: 23: 59 + 15 saat = 38: 59. 24 saat çıkar: 17 Kasım 14:59 TSİ.
- ICCV 2025, 7 Mart 23:59 HST, Δ = −10: 23: 59 + 13 = 36: 59. 8 Mart 12:59 TSİ.
- ECCV 2026, 5 Mart 22:00 UTC, Δ = 0: 22: 00 + 3 = 25: 00. 6 Mart 01:00 TSİ.

#### Adım 4: üç hakemin puanı

NeurIPS 2025 ölçeği. Puanlar 5, 4, 3; güvenler 4, 3, 2.

Düz ortalama: (5 + 4 + 3)/3 = 12/3 = 4,0. Güven ağırlıklı ortalama: pay 5·4 + 4·3 + 3·2 = 20 + 12 + 6 = 38; payda 4 + 3 + 2 = 9; 38/9 ≈ 4,222. Yayılım 5 − 3 = 2: bir hakem "Accept", bir hakem "Borderline reject" diyor. İki özet de "Borderline accept" sınırında. Karar, 3 veren hakemin gerekçesine ve yanıtın onu çürütüp çürütmediğine bağlıdır (Bölüm 6).

#### Adım 5: oyuncak örnek, iki kurul

8 makale (A-H). Gerçek kalite *q* bilinsin. Her kurul kendi gürültüsünü ekler (*e*₁, *e*₂) ve en yüksek puanlı 2 makaleyi kabul eder. Kabul oranı *p* = 2/8 = 0,25.

![Tablo](gorsel/k3-tab-05.png)

![Türetme kartı: Adım 5: oyuncak örnek, iki kurul](gorsel/k3-tur-04.png)

*Türetme kartı: Adım 5: oyuncak örnek, iki kurul (adımlar numaralı).*

![Oyuncak örnekte sekiz makalenin iki kuruldaki puanı ve kabul bölgeleri](gorsel/k3-sek-03.png)

*Şekil 3. Oyuncak örnekte iki kurulun puanı. Kesikli çizgiler her kurulun kabul eşiğidir (en iyi 2 makale). B iki kurulda da kabul alır. A yalnız kurul 2'de, C yalnız kurul 1'de kabul alır. Bu iki makale tutarsız kararı oluşturur: *D* = 2/8.*

#### Adım 6: NeurIPS 2021 sayıları

*p* = 0,227. Taban: 0,227·0,773 = 0,175471; iki katı 0,350942. Gözlem: 203/882. 882×0,23 = 202,86; kalan 0,14/882 ≈ 0,00016; *D* ≈ 0,23016. Koşullu ret: *D*/(2*p*) = 0,23016/0,454 ≈ 0,507.

Modelin ayarı (*σ* ≈ 0,893) elle çözülmez; Φ₂ kapalı biçimde hesaplanmaz. Kod bunu sayısal olarak çözer ve Monte Carlo ile denetler.

### Kod: kontrol listesi ve doğrulama betiği

Bu dersin müfredatında kod yoktur. Bu bölüm iki şey verir: (1) başvuru için bir kontrol listesi şablonu; (2) dersteki her elle hesabı yeniden yapan kısa bir betik.

#### 1. Başvuru kontrol listesi (Markdown şablonu)

Bu şablonu her başvuru için kopyala. Köşeli parantezleri kendi değerinle doldur.

```
# Başvuru: [konferans + yıl]

## Takvim (resmî Dates sayfasından, [kontrol tarihi])
- [ ] Kayıt / özet son tarihi: [tarih, saat, dilim] = [TSİ karşılığı]
- [ ] Tam metin son tarihi:     [tarih, saat, dilim] = [TSİ karşılığı]
- [ ] Ek materyal son tarihi:   [tarih, saat, dilim] = [TSİ karşılığı]
- [ ] Yorumların açılışı ve yanıt penceresi: [tarih – tarih]
- [ ] Karar günü: [tarih]   Sonraki hedef konferansın son tarihi: [tarih]

## Biçim
- [ ] Resmî şablon, güncel yılın sürümü
- [ ] Sayfa sınırı: [n] sayfa (kaynakça hariç mi?) — PDF'te sayıldı
- [ ] Şekil ve tablo yazı tipleri okunur; hata çubukları var

## Anonimlik
- [ ] Yazar adı, kurum, teşekkür, fon numarası yok
- [ ] Kendine atıf üçüncü kişi ağzından; eşzamanlı işler anonim ek materyalde
- [ ] Kod / proje bağlantısı yok ya da anonim
- [ ] Ek materyal videosu ve PDF üst verisi (yazar alanı) temiz
- [ ] arXiv sürümünde "[konferans]'a gönderildi" ifadesi yok

## Kurallar
- [ ] Çift başvuru: başka yerde hakemde olan örtüşen iş yok
- [ ] Atölye bildirisi varsa uzunluğu ve "yayın" sayılıp sayılmadığı denetlendi
- [ ] Karşılıklı hakemlik: bütün yazarların OpenReview profili güncel
- [ ] LLM kuralı okundu; bütün kaynaklar gerçek ve denetlendi

## Yanıt (rebuttal) planı
- [ ] Biçim ve uzunluk: [ör. CVPR: 1 sayfa PDF, dış bağlantı yok]
- [ ] Her hakemin ana itirazı, bir satırlık yanıt, kanıt yeri
- [ ] Yeni deney koymak serbest mi? [konferans kuralı]
```

#### 2. Doğrulama betiği

Dosya: `asama-9/kod/0003_hakem_tutarliligi.py`. Çalıştırma: `asama-2\.venv\Scripts\python.exe asama-9\kod\0003_hakem_tutarliligi.py`. Yalnız CPU, birkaç saniye. Tohum sabit (`TOHUM = 0`). Ortam: Python 3.12, NumPy 2.5.5, SciPy 1.18.1, Matplotlib 3.11.2.

**Yardımcılar.**

- `denetle(ad, kosul)`: bir denetimi "GEÇTİ" ya da "KALDI" diye yazar ve sonucu döndürür. Betiğin sonunda geçen denetimler sayılır.
- `tutarsizlik(sigma, p)`: Bölüm 8c'nin formülü. *ρ* = 1/(1 + *σ*²); *c* = `norm.ppf(1 - p)` (Φ⁻¹); Φ₂(*c*, *c*; *ρ*) = `multivariate_normal(...).cdf([c, c])`; sonra *P*₁₁ ve *D* = 2(*p* − *P*₁₁).
- `tutarsizlik_mc(sigma, p, n, rng)`: aynı *D*'yi benzetimle bulur. *n* makale için *q* çeker, iki kurulun gürültüsünü ekler. Her kurul kendi puanının 1 − *p* nicelini (`np.quantile`) eşik alır; böylece her kurul tam *p* kesri kabul eder (varsayım M3). `np.mean(ka != kb)` tutarsız makalelerin kesridir.

**Bölümler.**

1. Kabul oranı ve başvuru artışı (Adım 1). Eşik: resmî metindeki yüzde 22 ve yüzde 24'e 0,005 içinde.
2. Takvim tablosu: `datetime` farkının `.days` alanı gün sayısını verir (Adım 2). 2b: saat dilimi `timezone(timedelta(hours=...))` ile sabit farkla kurulur; `astimezone(TSI)` TSİ'ye çevirir (Adım 3). Türkiye 2016'dan beri yaz saati uygulamadığı için sabit UTC+3 yeterlidir.
3. Puan özeti (Adım 4): `(puan * guven).sum() / guven.sum()` güven ağırlıklı ortalamadır.
4. Oyuncak örnek (Adım 5): `np.argsort(-s1)[:k]` puanı en yüksek *k* makalenin sırasını verir (eksi işareti sıralamayı büyükten küçüğe çevirir). `kabul1 ^ kabul2` iki kümenin simetrik farkıdır: tutarsız makaleler.
5. Rastgele taban 2*p*(1 − *p*) (Bölüm 8a). Eşik: blogdaki 0,351'e 0,0005 içinde.
6. Gürültü modeli: beş *σ* değerinde analitik ve Monte Carlo (400 000 makale) karşılaştırması; eşik 0,005. Sonra `brentq` ile *D*(*σ*) = 203/882 denklemi [0,05; 20] aralığında çözülür. Bu aralıkta *D* artan olduğu için tek kök vardır. Son denetim: *D*/(2*p*) blogdaki 0,506'ya 0,005 içinde.

```
"""Ders 0003: konferans takvimi ve hakem tutarlılığı hesapları.

Bölümler:
1. Kabul oranı (CVPR 2025, CVPR 2026 resmî sayıları)
2. Takvim: gün farkları ve saat dilimi çevirisi (AoE, HST, UTC -> TSİ)
3. Hakem puanı özeti (NeurIPS 1-6 ölçeği, güven ağırlıklı ortalama)
4. Oyuncak örnek: 8 makale, iki kurul, her kurul 2 makale kabul eder
5. Rastgele karar tabanı: 2p(1-p)
6. Gürültü modeli: analitik tutarsızlık, Monte Carlo denetimi, NeurIPS 2021'e ayar
Yalnız CPU; tohum sabit; birkaç saniyede biter.
"""
from datetime import datetime, timedelta, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq
from scipy.stats import multivariate_normal, norm

CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
TOHUM = 0


def denetle(ad, kosul):
    print(f"  [{'GEÇTİ' if kosul else 'KALDI'}] {ad}")
    return kosul


sonuclar = []

# ---------------------------------------------------------------- 1
print("=== 1. Kabul oranı ===")
resmi = {"CVPR 2025": (13008, 2872), "CVPR 2026": (16092, 4089)}
for ad, (basvuru, kabul) in resmi.items():
    print(f"{ad}: {kabul} / {basvuru} = {kabul / basvuru:.4f}")
oran25 = 2872 / 13008
sonuclar.append(denetle("CVPR 2025 oranı 0.22 ± 0.005 (resmî metin: %22)", abs(oran25 - 0.22) < 0.005))
artis = 16092 / 13008 - 1
print(f"Başvuru artışı 2025 -> 2026: {artis:.4f}")
sonuclar.append(denetle("artış 0.24 ± 0.005 (resmî metin: %24)", abs(artis - 0.24) < 0.005))

# ---------------------------------------------------------------- 2
print("\n=== 2. Takvim: gün farkları ===")
# (ad, son tarih, karar, konferans ana oturum başlangıcı) — resmî Dates sayfaları
takvim = [
    ("ICCV 2025", "2025-03-07", "2025-06-25", "2025-10-21"),
    ("CVPR 2026", "2025-11-13", "2026-02-20", "2026-06-05"),
    ("ICLR 2026", "2025-09-24", "2026-01-25", "2026-04-23"),
    ("ICML 2026", "2026-01-28", "2026-04-30", "2026-07-07"),
    ("ECCV 2026", "2026-03-05", "2026-06-17", "2026-09-10"),
    ("NeurIPS 2026", "2026-05-06", "2026-09-24", "2026-12-08"),
    ("CVPR 2027", "2026-11-16", "2027-02-25", "2027-06-22"),
]
g = lambda s: datetime.strptime(s, "%Y-%m-%d")
print(f"{'konferans':<13}{'son tarih':>12}{'->karar':>9}{'->konferans':>13}")
gunler = {}
for ad, son, karar, konf in takvim:
    a, b = (g(karar) - g(son)).days, (g(konf) - g(son)).days
    gunler[ad] = (a, b)
    print(f"{ad:<13}{son:>12}{a:>9}{b:>13}")
sonuclar.append(denetle("CVPR 2027: son tarih -> karar 101 gün (elle hesap)", gunler["CVPR 2027"][0] == 101))
sonuclar.append(denetle("CVPR 2027: son tarih -> konferans 218 gün (elle hesap)", gunler["CVPR 2027"][1] == 218))
yorum = (g("2027-01-25") - g("2026-11-16")).days
print(f"CVPR 2027: son tarih -> hakem yorumları: {yorum} gün")
sonuclar.append(denetle("CVPR 2027: son tarih -> yorumlar 70 gün (elle hesap)", yorum == 70))
ara = (g("2026-03-05") - g("2026-02-20")).days
print(f"CVPR 2026 kararı -> ECCV 2026 son tarihi: {ara} gün")
sonuclar.append(denetle("CVPR 2026 kararından ECCV 2026 son tarihine 13 gün (elle hesap)", ara == 13))

print("\n=== 2b. Saat dilimi: son anın Türkiye saati (TSİ = UTC+3) ===")
TSI = timezone(timedelta(hours=3))
dilimler = [
    ("CVPR 2027 (AoE = UTC-12)", datetime(2026, 11, 16, 23, 59, tzinfo=timezone(timedelta(hours=-12)))),
    ("ICCV 2025 (HST = UTC-10)", datetime(2025, 3, 7, 23, 59, tzinfo=timezone(timedelta(hours=-10)))),
    ("ECCV 2026 (UTC)", datetime(2026, 3, 5, 22, 0, tzinfo=timezone.utc)),
]
for ad, an in dilimler:
    print(f"{ad:<26} {an.isoformat()} -> TSİ {an.astimezone(TSI).strftime('%Y-%m-%d %H:%M')}")
cvpr_tsi = dilimler[0][1].astimezone(TSI)
sonuclar.append(denetle("CVPR 2027 son anı TSİ 2026-11-17 14:59", cvpr_tsi.strftime("%Y-%m-%d %H:%M") == "2026-11-17 14:59"))

# ---------------------------------------------------------------- 3
print("\n=== 3. Hakem puanı özeti (NeurIPS 2025 ölçeği: 1-6, güven 1-5) ===")
puan = np.array([5, 4, 3])
guven = np.array([4, 3, 2])
ort = puan.mean()
agirlikli = (puan * guven).sum() / guven.sum()
print(f"puanlar {puan.tolist()}, güvenler {guven.tolist()}")
print(f"düz ortalama = {ort:.4f}, güven ağırlıklı = {agirlikli:.4f}, yayılım (max-min) = {puan.max() - puan.min()}")
sonuclar.append(denetle("güven ağırlıklı ortalama 38/9", abs(agirlikli - 38 / 9) < 1e-12))

# ---------------------------------------------------------------- 4
print("\n=== 4. Oyuncak örnek: 8 makale, iki kurul, k = 2 kabul ===")
adlar = list("ABCDEFGH")
q = np.array([2.0, 1.5, 1.0, 0.5, 0.0, -0.5, -1.0, -1.5])     # gerçek kalite
e1 = np.array([-1.2, 0.3, 0.6, -0.2, 1.1, 0.0, 0.4, -0.3])    # kurul 1 gürültüsü
e2 = np.array([0.1, -0.1, -0.4, 0.6, 0.2, 1.3, -0.2, 0.5])    # kurul 2 gürültüsü
s1, s2 = q + e1, q + e2
k = 2
kabul1 = {adlar[i] for i in np.argsort(-s1)[:k]}
kabul2 = {adlar[i] for i in np.argsort(-s2)[:k]}
gercek = {adlar[i] for i in np.argsort(-q)[:k]}
print("s1 =", np.round(s1, 2).tolist())
print("s2 =", np.round(s2, 2).tolist())
print(f"kurul 1 kabul: {sorted(kabul1)}, kurul 2 kabul: {sorted(kabul2)}, gerçek en iyi: {sorted(gercek)}")
tutarsiz = kabul1 ^ kabul2
print(f"tutarsız makaleler: {sorted(tutarsiz)} -> oran {len(tutarsiz) / 8:.4f}")
print(f"kurul 1'in kabul edip kurul 2'nin reddettiği pay: {len(kabul1 - kabul2) / k:.4f}")
sonuclar.append(denetle("oyuncak: tutarsızlık 2/8 = 0.25", len(tutarsiz) / 8 == 0.25))

# ---------------------------------------------------------------- 5
print("\n=== 5. Rastgele karar tabanı ===")
p = 0.227                     # NeurIPS 2021 çift makalelerinin ortalama kabul oranı
D_rastgele = 2 * p * (1 - p)
print(f"p = {p}: 2p(1-p) = {D_rastgele:.6f}; P(B reddeder | A kabul) = 1-p = {1 - p:.3f}")
sonuclar.append(denetle("taban 0.351 (blog: %35,1) ± 0.0005", abs(D_rastgele - 0.351) < 0.0005))
print(f"oyuncak örnek için (p = 0.25): 2p(1-p) = {2 * 0.25 * 0.75:.4f}")

# ---------------------------------------------------------------- 6
print("\n=== 6. Gürültü modeli: s = q + sigma*e, iki bağımsız kurul ===")


def tutarsizlik(sigma, p):
    """Analitik: D = 2(p - P(Z1>c, Z2>c)), rho = 1/(1+sigma^2), c = Phi^-1(1-p)."""
    rho = 1.0 / (1.0 + sigma ** 2)
    c = norm.ppf(1 - p)
    phi2 = multivariate_normal(mean=[0, 0], cov=[[1, rho], [rho, 1]]).cdf([c, c])
    ikisi = 1 - 2 * norm.cdf(c) + phi2
    return 2 * (p - ikisi)


def tutarsizlik_mc(sigma, p, n, rng):
    qq = rng.standard_normal(n)
    a = qq + sigma * rng.standard_normal(n)
    b = qq + sigma * rng.standard_normal(n)
    ka = a > np.quantile(a, 1 - p)
    kb = b > np.quantile(b, 1 - p)
    return np.mean(ka != kb)


rng = np.random.default_rng(TOHUM)
print(f"{'sigma':>6}{'rho':>8}{'analitik':>10}{'MC':>9}{'fark':>10}")
en_buyuk = 0.0
for sigma in [0.0, 0.5, 1.0, 2.0, 5.0]:
    an = tutarsizlik(sigma, p) if sigma > 0 else 0.0
    mc = tutarsizlik_mc(sigma, p, 400_000, rng)
    en_buyuk = max(en_buyuk, abs(an - mc))
    print(f"{sigma:>6.1f}{1 / (1 + sigma ** 2):>8.3f}{an:>10.4f}{mc:>9.4f}{an - mc:>10.5f}")
sonuclar.append(denetle(f"analitik ile MC farkı < 0.005 (en büyük {en_buyuk:.4f})", en_buyuk < 0.005))
sonuclar.append(denetle("sigma = 5'te analitik tabana yakın (< 0.02)", abs(tutarsizlik(5.0, p) - D_rastgele) < 0.02))

D_gozlem = 203 / 882
sigma_ayar = brentq(lambda s: tutarsizlik(s, p) - D_gozlem, 0.05, 20)
rho_ayar = 1 / (1 + sigma_ayar ** 2)
print(f"\nNeurIPS 2021 gözlemi D = 203/882 = {D_gozlem:.4f}")
print(f"modele ayar: sigma = {sigma_ayar:.3f}, rho = {rho_ayar:.3f}, gürültü payı 1-rho = {1 - rho_ayar:.3f}")
kosullu = D_gozlem / (2 * p)
print(f"P(B reddeder | A kabul) = D/(2p) = {kosullu:.4f} (blog: 0.506)")
sonuclar.append(denetle("D/(2p) blogdaki 0.506'ya 0.005 içinde", abs(kosullu - 0.506) < 0.005))

# ---------------------------------------------------------------- şekiller
sig = np.linspace(0.05, 4, 80)
D = [tutarsizlik(s, p) for s in sig]
fig, ax = plt.subplots(figsize=(7, 4.2), dpi=120)
ax.plot(sig, D, color="#1f5fbf", lw=2, label="model: D(σ), p = 0,227")
ax.axhline(D_rastgele, color="#c2571a", ls="--", label="rastgele karar: 2p(1−p) = 0,351")
ax.axhline(D_gozlem, color="#1a7f37", ls=":", label="NeurIPS 2021 gözlemi: 0,230")
ax.plot([sigma_ayar], [D_gozlem], "o", color="#1a7f37")
ax.set_xlabel("kurul gürültüsü σ (kalite std = 1)")
ax.set_ylabel("tutarsız karar oranı D")
ax.set_ylim(0, 0.4)
ax.xaxis.set_major_formatter(lambda v, _: f"{v:g}".replace(".", ","))   # ondalık virgül
ax.yaxis.set_major_formatter(lambda v, _: f"{v:g}".replace(".", ","))
ax.grid(alpha=0.3)
ax.legend(loc="lower right", fontsize=9)
ax.set_title("İki bağımsız kurulun karar tutarsızlığı")
fig.tight_layout()
fig.savefig(CIKTI / "0003_tutarsizlik_egrisi.png")
plt.close(fig)

fig, ax = plt.subplots(figsize=(7.5, 3.8), dpi=120)
for i, (ad, son, karar, konf) in enumerate(takvim):
    y = len(takvim) - 1 - i
    ax.plot([g(son), g(karar)], [y, y], color="#1f5fbf", lw=6, solid_capstyle="butt")
    ax.plot([g(karar), g(konf)], [y, y], color="#c2571a", lw=6, solid_capstyle="butt")
    ax.plot([g(son)], [y], "k|", ms=12)
ax.set_yticks(range(len(takvim)))
ax.set_yticklabels([t[0] for t in reversed(takvim)])
ax.plot([], [], color="#1f5fbf", lw=6, label="son tarih → karar")
ax.plot([], [], color="#c2571a", lw=6, label="karar → ana oturum")
ax.legend(loc="upper right", fontsize=8)
ax.grid(axis="x", alpha=0.3)
ax.set_title("Resmî takvimler (Dates sayfaları)")
fig.autofmt_xdate()
fig.tight_layout()
fig.savefig(CIKTI / "0003_takvim.png")
plt.close(fig)
print("\nşekiller: 0003_tutarsizlik_egrisi.png, 0003_takvim.png")
print(f"\nSONUÇ: {sum(sonuclar)} / {len(sonuclar)} denetim geçti")
```

Çıktı:

```
=== 1. Kabul oranı ===
CVPR 2025: 2872 / 13008 = 0.2208
CVPR 2026: 4089 / 16092 = 0.2541
  [GEÇTİ] CVPR 2025 oranı 0.22 ± 0.005 (resmî metin: %22)
Başvuru artışı 2025 -> 2026: 0.2371
  [GEÇTİ] artış 0.24 ± 0.005 (resmî metin: %24)

=== 2. Takvim: gün farkları ===
konferans       son tarih  ->karar  ->konferans
ICCV 2025      2025-03-07      110          228
CVPR 2026      2025-11-13       99          204
ICLR 2026      2025-09-24      123          211
ICML 2026      2026-01-28       92          160
ECCV 2026      2026-03-05      104          189
NeurIPS 2026   2026-05-06      141          216
CVPR 2027      2026-11-16      101          218
  [GEÇTİ] CVPR 2027: son tarih -> karar 101 gün (elle hesap)
  [GEÇTİ] CVPR 2027: son tarih -> konferans 218 gün (elle hesap)
CVPR 2027: son tarih -> hakem yorumları: 70 gün
  [GEÇTİ] CVPR 2027: son tarih -> yorumlar 70 gün (elle hesap)
CVPR 2026 kararı -> ECCV 2026 son tarihi: 13 gün
  [GEÇTİ] CVPR 2026 kararından ECCV 2026 son tarihine 13 gün (elle hesap)

=== 2b. Saat dilimi: son anın Türkiye saati (TSİ = UTC+3) ===
CVPR 2027 (AoE = UTC-12)   2026-11-16T23:59:00-12:00 -> TSİ 2026-11-17 14:59
ICCV 2025 (HST = UTC-10)   2025-03-07T23:59:00-10:00 -> TSİ 2025-03-08 12:59
ECCV 2026 (UTC)            2026-03-05T22:00:00+00:00 -> TSİ 2026-03-06 01:00
  [GEÇTİ] CVPR 2027 son anı TSİ 2026-11-17 14:59

=== 3. Hakem puanı özeti (NeurIPS 2025 ölçeği: 1-6, güven 1-5) ===
puanlar [5, 4, 3], güvenler [4, 3, 2]
düz ortalama = 4.0000, güven ağırlıklı = 4.2222, yayılım (max-min) = 2
  [GEÇTİ] güven ağırlıklı ortalama 38/9

=== 4. Oyuncak örnek: 8 makale, iki kurul, k = 2 kabul ===
s1 = [0.8, 1.8, 1.6, 0.3, 1.1, -0.5, -0.6, -1.8]
s2 = [2.1, 1.4, 0.6, 1.1, 0.2, 0.8, -1.2, -1.0]
kurul 1 kabul: ['B', 'C'], kurul 2 kabul: ['A', 'B'], gerçek en iyi: ['A', 'B']
tutarsız makaleler: ['A', 'C'] -> oran 0.2500
kurul 1'in kabul edip kurul 2'nin reddettiği pay: 0.5000
  [GEÇTİ] oyuncak: tutarsızlık 2/8 = 0.25

=== 5. Rastgele karar tabanı ===
p = 0.227: 2p(1-p) = 0.350942; P(B reddeder | A kabul) = 1-p = 0.773
  [GEÇTİ] taban 0.351 (blog: %35,1) ± 0.0005
oyuncak örnek için (p = 0.25): 2p(1-p) = 0.3750

=== 6. Gürültü modeli: s = q + sigma*e, iki bağımsız kurul ===
 sigma     rho  analitik       MC      fark
   0.0   1.000    0.0000   0.0000   0.00000
   0.5   0.800    0.1532   0.1532   0.00001
   1.0   0.500    0.2448   0.2448   0.00000
   2.0   0.200    0.3125   0.3139  -0.00141
   5.0   0.038    0.3439   0.3430   0.00092
  [GEÇTİ] analitik ile MC farkı < 0.005 (en büyük 0.0014)
  [GEÇTİ] sigma = 5'te analitik tabana yakın (< 0.02)

NeurIPS 2021 gözlemi D = 203/882 = 0.2302
modele ayar: sigma = 0.893, rho = 0.556, gürültü payı 1-rho = 0.444
P(B reddeder | A kabul) = D/(2p) = 0.5070 (blog: 0.506)
  [GEÇTİ] D/(2p) blogdaki 0.506'ya 0.005 içinde

şekiller: 0003_tutarsizlik_egrisi.png, 0003_takvim.png

SONUÇ: 13 / 13 denetim geçti
```

Okuma. 13 denetimin hepsi geçti. Elle bulunan her sayı (0,2208; 101 gün; 218 gün; 70 gün; 13 gün; 14:59; 38/9; 0,25; 0,350942; 0,507) çıktıda aynen görünür. Analitik formül ile benzetim en çok 0,0014 farklıdır. Bu fark Monte Carlo örnekleme hatası düzeyindedir: *n* = 400 000 ve *D* ≈ 0,3 için standart hata √(0,3·0,7/400 000) ≈ 0,0007; 0,0014 yaklaşık iki standart hatadır.

![Kurul gürültüsüne göre tutarsız karar oranı eğrisi, rastgele taban ve NeurIPS 2021 gözlemi](gorsel/k3-sek-04.png)

*Şekil 4. Modelde tutarsızlık *D*(*σ*), *p* = 0,227. Gürültü arttıkça eğri rastgele tabana (0,351) yaklaşır. Yeşil nokta NeurIPS 2021 gözlemine (0,230) karşılık gelen *σ* ≈ 0,893 değeridir.*

![Yedi konferans döngüsünün son tarih, karar ve ana oturum aralıkları](gorsel/k3-sek-05.png)

*Şekil 5. Yedi döngünün son tarihten karara (mavi) ve karardan ana oturuma (turuncu) süresi. Bütün döngülerde son tarihten ana oturuma 5-8 ay geçer (160 ile 228 gün).*

### Sık yapılan hatalar

**Hata 1: Takvimi geçen yıldan ya da bir listeden kopyalamak.** Belirti: son tarih sandığın günden bir hafta önce geçmiş olur. Neden: tarihler her yıl kayar (CVPR 2026: 13 Kasım; CVPR 2027: 16 Kasım). Liste siteleri eski kalabilir; `aideadlin.es` 2026 sonunda 2024 kayıtlarını gösteriyordu. Düzeltme: her yıl resmî "Dates" sayfasını aç; kayıt son tarihini de takvimine yaz.

**Hata 2: Her son tarihi AoE sanmak.** Belirti: ECCV'ye yüklemeye 6 Mart öğleden sonra oturursun; sistem kapalıdır. Neden: ECCV 2026 son tarihi 22:00 UTC idi; TSİ'de 6 Mart 01:00. AoE olsaydı 6 Mart 14:59 olurdu. Düzeltme: her son tarihi dilimiyle birlikte oku ve *t* − Δ + 3 ile TSİ'ye çevir.

**Hata 3: Anonimliği farkında olmadan bozmak.** Belirti: makale hakeme gitmeden reddedilir. Neden: teşekkür bölümünde kurum adı, makalede GitHub bağlantısı, ek videoda logo ya da arXiv yorumunda "CVPR'a gönderildi" ifadesi. Düzeltme: kontrol listesinin "Anonimlik" bölümünü yüklemeden önce satır satır işaretle.

**Hata 4: Uzun atölye bildirisiyle ana oturum yolunu kapatmak.** Belirti: CVPR başvurusu çift başvuru gerekçesiyle reddedilir. Neden: CVPR kuralında kaynakça hariç 4 sayfadan uzun, hakemli atölye bildirisi yayın sayılır. Düzeltme: işi ana oturuma götürmek istiyorsan atölyeye kısa (4 sayfa ya da altı) ya da arşivsiz sürüm gönder; atölyenin kuralını oku.

**Hata 5: Kabul ya da reddi kesin hüküm sanmak.** Belirti: "CVPR'da kabul edildi, o zaman doğrudur" ya da "reddedildi, fikir kötü" diye düşünmek. Neden: NeurIPS 2021'de bir kurulun kabul ettiği makalelerin yaklaşık yarısını öbür kurul reddetti. Düzeltme: makaleyi kendi okumanla tart (Ders 0001); reddi bir sonraki konferans için geri bildirim say.

**Hata 6: Yanıta yeni sonuç ve bağlantı koymak.** Belirti: CVPR yanıtının bir kısmı dikkate alınmaz. Neden: CVPR yanıtı tek sayfadır; dış bağlantı içeremez; yazar yeni katkı ya da yeni deney sonucu, hakem özellikle istemedikçe eklememelidir; istenmeyen yeni sonuçları hakem dikkate almaz. Düzeltme: yanıtta yanlış anlaşılmaları düzelt, mevcut sonuçlara işaret et. Konferansın yanıt kuralını her yıl oku; OpenReview kullanan konferansların kuralı farklıdır.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Bir son tarih "16 Kasım 23:59 AoE" diye yazılmış. Bu an Türkiye saatiyle (UTC+3) nedir?

a) 16 Kasım 23:59

b) 17 Kasım 14:59

c) 17 Kasım 02:59

d) 16 Kasım 08:59

**Soru 2.** 2027 sonbaharında CVPR dışında hangi büyük görü konferansı beklenir?

a) ECCV 2027

b) Hem ICCV 2027 hem ECCV 2027

c) ICCV 2027

d) Hiçbiri; ikisi de dört yılda birdir

**Soru 3.** İki kurul kararlarını birbirinden bağımsız ve rastgele veriyor; her biri yüzde 25 kabul ediyor. Çift makalelerin yüzde kaçında kurullar farklı karar verir?

a) Yüzde 37,5

b) Yüzde 25

c) Yüzde 50

d) Yüzde 6,25

**Soru 4.** CVPR 2026 kurallarına göre aşağıdakilerden hangisi anonimlik ihlali *değildir*?

a) Teşekkür bölümünde fon veren kurumun adını yazmak

b) Yanıtta (rebuttal) kendi kurumunun GitHub hesabındaki kod bağlantısını vermek

c) arXiv yorum alanına "CVPR 2026'ya gönderildi" yazmak

d) Başvuru sürecinde makaleyi arXiv'e koymak

**Soru 5.** TMLR'nin kabul ölçütü hangisidir?

a) Yeni bir en iyi sonuç (state of the art) ve yüksek önem

b) Doğru ve ikna edici kanıtla desteklenen iddialar; bazı okurları ilgilendiren, açık anlatılmış bulgular

c) Yalnız açık kaynak kod ve yeniden üretilebilirlik

d) Konferansta kabul edilmiş olmak

### Kendin yap

1. **Hedef konferans planı.** NeurIPS 2026 takvimini kullan: özet 4 Mayıs, tam metin 6 Mayıs, karar 24 Eylül 2026 (hepsi AoE). (a) İki son tarihin TSİ karşılığını yaz. (b) Tam metinden karara kaç gün var? (c) Kontrol listesini bu konferans için doldur. **Cevap:**  (a) AoE + 15 saat: özet 5 Mayıs 14:59 TSİ; tam metin 7 Mayıs 14:59 TSİ. (b) Mayıs'ta kalan 31 − 6 = 25; Haziran 30; Temmuz 31; Ağustos 31; Eylül'de 24. 25 + 30 + 31 + 31 + 24 = 141 gün. Kod çıktısındaki tabloda da 141 görünür. (c) Yanıt satırına "tartışma 27 Temmuz - 3 Ağustos 2026" yazılır; biçimi NeurIPS'in yazar rehberinden okursun.
2. **Tutarlılığı kendin hesapla.** Bir konferans tutarlılık deneyi yapıyor. Çift makalelerde kabul oranı *p* = 0,25, tutarsızlık *D* = 0,20. (a) Rastgele taban nedir? (b) Bir kurulun kabul ettiği makalelerin yüzde kaçını öbürü reddeder? (c) Bölüm 8c'deki modelde *σ*'yı bul: betikteki `brentq` satırını *p* = 0,25 ve *D* = 0,20 ile çalıştır. **Cevap:**  (a) 2·0,25·0,75 = 0,375. (b) *D*/(2*p*) = 0,20/0,50 = 0,40: yüzde 40. (Rastgele kararda bu 1 − *p* = 0,75 olurdu.) (c) `brentq(lambda s: tutarsizlik(s, 0.25) - 0.20, 0.05, 20)`. Sonuç *σ* ≈ 0,659, *ρ* ≈ 0,697. NeurIPS 2021 ayarından (*σ* ≈ 0,893) küçüktür: bu kurullar daha uyumludur.
3. **OpenReview okuma ve Medium yazısı.** ICLR'ın son yılından kendi alanına yakın bir kabul ve bir ret alan makale seç. Her biri için hakem puanlarını, güvenleri ve AC'nin meta değerlendirmesindeki ana gerekçeyi tabloya yaz. Sonra şu başlıkla bir Medium yazısı taslağı çıkar: "Hakem süreci bir piyango mu? NeurIPS tutarlılık deneyini sayılarla okumak". Üç şekil fikri: (1) Şekil 1 gibi hakem süreci akışı, (2) Şekil 3 gibi iki kurul dağılımı, (3) Şekil 4'teki *D*(*σ*) eğrisi. **Cevap:**  Beklenen gözlem: kabul ve ret alan makalenin puan ortalamaları çoğu zaman birbirine yakındır; fark AC gerekçesindedir (yanıtın bir itirazı çürütüp çürütmediği). Yazının ana cümlesi: "Kabul oranı seçiciliği ölçer; tek bir kararın güvenilirliğini ölçmez. NeurIPS 2021'de iki kurul çift makalelerin yüzde 23'ünde farklı karar verdi; rastgele kararda bu yüzde 35 olurdu." Kişisel veri ya da hakem kimliği yazma; OpenReview'daki yorumlar anonimdir.

## Konu 4: Proje: üç CVPR makalesini Keshav yöntemiyle okumak

### Önce hatırla

Önceki derslerden üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 9.1, Konu 1).** Keshav'ın üç geçişi kaçar dakika sürer? Birinci geçişin sonunda hangi beş soru yanıtlanır?

**Soru 2 (Ders 9.1, Konu 2).** Bir makaleyi okuma kuyruğuna almadan önce hangi üç filtre sorusunu sorarsın?

**Soru 3 (Ders 9.1, Konu 3).** Bir makalenin CVPR ana konferansında mı yoksa bir atölyede (workshop) mi yayımlandığını nereden doğrularsın?

### Neden gerekli

Ders 9.1, Konu 1 yöntemi verdi. Yöntem okunarak öğrenilmez; uygulanarak öğrenilir. Bu ders bir projedir: üç gerçek makaleyi baştan sona okursun ve ölçülebilir çıktı üretirsin.

- **Ölçülebilir çıktı.** Projenin sonunda elinde 3 özet, 3 yeniden üretme planı ve geçiş başına okuma süresi olur. "Okudum" demek yerine bunları gösterirsin.
- **Sonraki projeye girdi.** Ders 9.2, Konu 5'te bu üç plandan birini seçip ana sonucu yeniden üretirsin. Plan burada kötü yazılırsa Ders 9.2, Konu 5 bütçeyi aşar.
- **Okuma hızı.** Süreyi ölçmeyen kişi haftalık okuma bütçesini (Ders 9.1, Konu 1) kuramaz. Üç makalelik ölçüm ilk gerçek veri noktasıdır.
- **Eleştirel okuma.** Hakem (Ders 9.1, Konu 3) metne değil tabloya bakar. Bu projede metindeki her sayısal iddiayı tablodan yeniden hesaplarsın.

Seçilen üç makalenin yöntemi Aşama 5'te anlatılır. ConvNeXt: Aşama 5, Ders 0007 (yazıldı). RT-DETR: Aşama 5, Ders 0020; OC-SORT: Aşama 5, Ders 0033 (ikisi müfredatta planlı, henüz yazılmadı). O dersler yazılana kadar yöntemin kısa özeti bu dersin Adım 6'sındaki özetlerin "Fikir" alanındadır. Bu ders yöntemleri ayrıntılı anlatmaz. Burada konu okuma sürecidir: not, tablo çözümlemesi, sanal yeniden kurma, eksik deney, plan.

### Sezgi

Proje bir boru hattıdır. Her geçiş bir sonrakine girdi verir. Her geçişin bir çıktısı ve bir süre sınırı vardır. Bir makale bir geçişte elenebilir; elenen makalenin yerine yenisi seçilir.

![Üç makalelik okuma projesinin akışı](gorsel/k4-sek-01.png)

*Şekil 1. Projenin akışı. Üst satır üç geçiştir; her geçişin süre sınırı Keshav'ın Bölüm 2.1-2.3'ünden gelir. Orta satır geçişlerin çıktısıdır. Alt satır projenin teslim edilen çıktılarıdır: süre günlüğü, 3 özet, 3 plan, karşılaştırma tablosu ve bir Medium yazısı.*

İkinci sezgi: **metin tablonun özetidir, tablo değil.** Yazar tablodan hangi satırları karşılaştıracağını seçer. Okur aynı tabloda başka bir satır çifti seçerse başka bir sonuç görebilir. RT-DETR örneğinde metin E varyantını D ile karşılaştırır ve gecikmede %24 düşüş bildirir. Aynı tabloda E'yi DS5 ile karşılaştırınca gecikme %17,7 artar. İki cümle de doğrudur; ikisini birlikte okuyan okur tasarım dengesini görür.

Üçüncü sezgi: **sanal yeniden kurma (virtual re-implementation) kâğıt ve kalemle başlar, kodla biter.** Keshav üçüncü geçişte makaleyi "aynı varsayımlarla yeniden yaratmayı" ister (Bölüm 2.3). ML makalesinde bunun en ucuz biçimi, makaledeki bir formülü küçük bir benzetimle sınamaktır. Şekil 2, OC-SORT'un ana fikrini bu biçimde gösterir.

![OC-SORT sanal yörünge ile Kalman tahmininin karşılaştırması](gorsel/k4-sek-02.png)

*Şekil 2. OC-SORT'un gözlem merkezli yeniden güncellemesi (ORU), tek koordinatta. Mavi noktalar gerçek gözlemdir. Örtülme sırasında Kalman filtresi (KF) eski hızla ilerler (kesikli çizgi) ve 13. karede 115'te kalır. Nesne 130'da yeniden görülür ve iz yeniden eşleşir. KF'nin 115'i şuradan gelir: 9. kare gözlemi 95, 10. kare gözlemi 100; eski hız 5 piksel/kare; 13. kare tahmini 100 + 3·5 = 115. ORU, 10. ve 13. karedeki iki gözlemi doğru parçasıyla birleştirir (Denklem 6'nın sabit hız uygulaması) ve 11. ile 12. karedeki sanal gözlemlerle (110 ve 120) filtreyi yeniden günceller. Sanal gözlemler (110 ve 120) elle örnekten ve kodun 3. bölümünden gelir; 95 ve 115 yalnız bu şekil için seçilmiş örnek değerlerdir.*

### Yöntemin adım adım yapısı ve ölçütleri

Bu derste kuramsal bir türetme yoktur. Yerine projenin adımları, her adımın çıktısı ve dört ölçüt vardır. Her ölçütün formülü burada türetilir; elle örnek ve kod aynı formülleri kullanır.

#### 1. Proje adımları

1. **Aday listesi.** Kendi alanından (tespit, takip, video) 5-8 aday makale topla. Kaynak: CVPR kabul listesi ve Ders 9.1, Konu 2'deki takip araçları.
2. **Seçim.** Adayları beş ölçütle puanla (Bölüm 2). En yüksek üç makaleyi seç. Gerekçeyi bir cümleyle yaz.
3. **Birinci geçiş.** Her makale için başlık, özet, giriş, bölüm başlıkları, sonuç ve kaynakça. Süreyi ölç. Beş sorunun yanıtını yaz. Karar ver: devam ya da ele.
4. **İkinci geçiş.** Şekil ve tabloları oku. Eksenleri, birimleri, hata çubuklarını denetle. Metindeki her sayısal iddiayı tablodan yeniden hesapla (Ölçüt 2). Okunmamış önemli kaynakları işaretle.
5. **Üçüncü geçiş.** Makaleyi sanal olarak yeniden kur: bir formülü ya da bir algoritma adımını küçük bir benzetimle sına. Örtük varsayımları yaz. Eksik deney listesini çıkar.
6. **Bir sayfalık özet.** Beş alan: sorun, fikir, formül, sonuç, zayıf yan (Ders 9.1, Konu 1'deki not şablonu).
7. **Yeniden üretme planı.** Beş alan: kod ve ağırlık durumu, veri, hesap bütçesi (compute budget, GPU saati), hedef sayı, ilk deney.
8. **Karşılaştırma tablosu ve yazı.** Üç makaleyi tek tabloda yan yana koy. Birini Medium "Makale Okuyorum" yazısına dönüştür.

#### 2. Seçim ölçütleri

Her aday için beş evet/hayır sorusu. Her "evet" 1 puandır.

![Tablo](gorsel/k4-tab-01.png)

#### 3. Ölçüt 1: okuma süresi

`t_(m,g)`, *m* makalesinin *g* geçişinde harcanan dakika olsun (*g* = 1, 2, 3). Makale başına ve proje toplamı süre:

![Formül: T_m = \sum_{g=1}^{3} t_{m,g}, \qquad T = \sum_{m=1}^{3} T_m](gorsel/k4-form-01.png)

Keshav'ın aralıkları (Bölüm 2.1-2.3) şunlardır: `5 ≤ t_(m,1) ≤ 10`, `t_(m,2) ≤ 60`, `60 ≤ t_(m,3) ≤ 300`. Üçüncü geçişin alt sınırı deneyimli okur, üst sınırı yeni okur içindir. Bir geçiş aralığın dışına çıkarsa günlüğe nedeni yazılır: terim bilinmiyor mu, makale kötü mü yazılmış, yoksa okur yorgun mu (Keshav, Bölüm 2.2 bu nedenleri sayar).

> **Sonuç: süre ölçütü.** Geçiş başına dakika ölçülür. Üç makalelik toplam *T*, haftalık okuma bütçesinin ilk gerçek tahminidir.

#### 4. Ölçüt 2: tablodan iddia denetimi

Metin çoğu zaman göreli değişim bildirir: "gecikme %54 arttı". *a* eski değer, *b* yeni değer olsun. Göreli değişim (yüzde):

![Formül: r = 100\left(\frac{b}{a} - 1\right)](gorsel/k4-form-02.png)

Türetme: değişim *b* − *a*'dır; bunu eski değere böl: (*b* − *a*)/*a* = *b*/*a* − 1; yüzde için 100 ile çarp. Farklı bir tanım da kullanılır: puan farkı *b* − *a*. AP gibi yüzde birimli ölçütte "1,9% AP artış" puan farkıdır, göreli değişim değildir. Denetimde ikisini ayır.

Karar kuralı: metindeki sayı ile hesaplanan sayı arasındaki fark yuvarlama payından küçükse iddia "uyuyor"dur. Kodda pay AP için 0,05 puan, gecikme için 0,5 yüzde puanıdır. Gerekçe: metin gecikme değişimini tam sayıya yuvarlar; tam sayıya yuvarlamanın en büyük hatası 0,5'tir.

> **Sonuç: iddia denetimi.** Her sayısal cümle için tablodan *b* − *a* ya da 100(*b*/*a* − 1) hesaplanır. Ayrıca metnin *seçmediği* satır çiftlerine bakılır.

#### 5. Ölçüt 3: fark gürültüden büyük mü (kaba eleme)

Makale bir adımın katkısını *n* tohumun ortalaması ve standart sapmasıyla verirse, farkın gürültüden büyük olup olmadığı kabaca elenebilir. Türetme dört adımdır:

![Türetme kartı: 5. Ölçüt 3: fark gürültüden büyük mü (kaba eleme)](gorsel/k4-tur-01.png)

*Türetme kartı: Ölçüt 3: fark gürültüden büyük mü (kaba eleme) (adımlar numaralı).*

Varsayımlar açık yazılsın: koşular bağımsızdır; *s* değerleri güvenilirdir. *n* = 3 ile *s*'nin kendisi çok gürültülüdür ve normal yaklaşıma dayanan 2 katsayısı iyimserdir. *n* = 3'ten iki örneklemde havuzlanmış serbestlik derecesi 2*n* − 2 = 4'tür; iki yanlı %95 kritik değer 2,78'dir. Welch yaklaşımında serbestlik derecesi 2'ye kadar iner; kritik değer 4,30'a kadar çıkar. İki durumda da 2 katsayısı iyimserdir. Bu yüzden bu yalnız bir *okuma aracıdır*, test değildir. Doğru güven aralığı ve eşli test Ders 9.2, Konu 4'ün konusudur.

> **Sonuç: kaba eleme.** |Δ| ≥ 2√((*s*₁² + *s*₂²)/*n*) değilse farkı gerçek katkı diye özete yazma; "gürültü içinde" diye işaretle.

#### 6. Ölçüt 4: hesap bütçesi (GPU saati)

*E* epoch sayısı, *N* eğitim görüntüsü sayısı, *v* saniyede işlenen görüntü sayısı (throughput) olsun. (*s* bu derste Ölçüt 3'te örnek standart sapmasıdır; karışmasın diye hız *v* ile yazılır.) Türetme:

![Türetme kartı: 6. Ölçüt 4: hesap bütçesi (GPU saati)](gorsel/k4-tur-02.png)

*Türetme kartı: Ölçüt 4: hesap bütçesi (GPU saati) (adımlar numaralı).*

*k* GPU ile aynı iş yaklaşık *H*/*k* duvar saati sürer, ama GPU saati *H* kalır. *v* makaleden alınmaz: makalenin donanımı, batch boyutu ve karışık duyarlık ayarı seninkinden farklıdır. Planda *v* önce varsayım olarak yazılır; ilk deneyde ölçülür ve yerine konur. Değerlendirme için aynı formül *E* = 1 ve *N* = doğrulama kümesi boyutu ile kullanılır. Videoda *N* kare sayısıdır.

> **Sonuç: bütçe.** *H* = *EN*/(3600 *v*). Planda her zaman üç satır olur: değerlendirme, kısa eğitim, tam eğitim.

#### 7. Sanal yeniden kurma örneği: OC-SORT Denklem 4

OC-SORT'un Bölüm 3.2.1'i şunu söyler: konum tahmini *u* ∼ 𝒩(*μ*ᵤ, *σ*ᵤ²) ise, iki adım arasındaki hız tahmininin gürültüsü `δ_(u̇) ∼ 𝒩(0, 2σ_u^2/(Δt)^2)`'dir. Üçüncü geçişte bunu kendin türet ve sına.

![Türetme kartı: 7. Sanal yeniden kurma örneği: OC-SORT Denklem 4](gorsel/k4-tur-03.png)

*Türetme kartı: Sanal yeniden kurma örneği: OC-SORT Denklem 4 (adımlar numaralı).*

Açık ama basitleştirici varsayım: gürültüler bağımsızdır. Makale bunu açıkça yazar ("if we assume that the state noises are independent") ve analizin basitleştirme olduğunu kabul eder; sıkı çözümlemeyi Ek G'ye gönderir. Kalman filtresinin ardışık durum tahminleri bağımsız değildir; filtre geçmişi taşır. Bu yüzden formül KF tahminleri için yaklaşıktır. Üçüncü geçişte Ek G'yi oku. OCM'de tahmin yerine gözlem kullanmanın gerekçesi makalede başkadır: gözlemlerde zamanla büyüyen hata (temporal error magnification) yoktur, tahminlerde vardır (Bölüm 4.2). Varsayımın açık mı örtük mü olduğunu ayırmak ve makalenin kendi gerekçesini bulmak, üçüncü geçişin tipik çıktısıdır.

Aynı geçişte Denklem 6'nın uygulamasını da yeniden kur. Makale sanal yörüngeyi sabit hız varsayımıyla üretir (Bölüm 5.1):

![Formül: \tilde{\mathbf z}_t = \mathbf z_{t_1} + \frac{t - t_1}{t_2 - t_1}\left(\mathbf z_{t_2} - \mathbf z_{t_1}\right), \qquad t_1 \lt t \lt t_2](gorsel/k4-form-03.png)

Bu, iki gözlem arasındaki doğru parçasıdır: *t* = *t*₁ için `z_(t_1)`, *t* = *t*₂ için `z_(t_2)` verir; aradaki her karede eşit adım atar. Sonra Denklem 7'deki Kalman güncellemesi bu sanal gözlemlerle çalıştırılır (Kalman güncellemesinin türetmesi Aşama 5, Ders 0028'de anlatılacak; müfredatta planlı, henüz yazılmadı).

### Elle örnek: projenin tamamı, üç makale ile

Bu bölüm projeyi baştan sona bir kez yapar. Sayıların hepsi makalelerin tablolarından ya da Ölçüt 1-4'teki formüllerden gelir. Okuma süreleri *örnek kayıttır*; kendi süreni ölçüp yerine koyacaksın.

**Simge notu.** Aşağıda *C* (OC-SORT'ta maliyet matrisi, ConvNeXt'te kanal sayısı), *B* (ConvNeXt'te aşama başına blok sayısı) ve *λ* (OC-SORT'ta yön teriminin ağırlığı) makalelerin kendi simgeleridir. NOTES'taki anlamları (sınıf sayısı, batch boyutu, ağırlık sönümü) burada geçerli değildir. Makaleyle karşılaştırmayı kolaylaştırmak için simgeler değiştirilmedi.

#### Adım 1-2: seçim ve gerekçe

Aday havuzu bu yol haritasının kaynak klasörleridir (Aşama 5). Yer bilgisi her makalenin resmî deposundaki README satırından doğrulandı.

![Tablo](gorsel/k4-tab-02.png)

**Gerekçe.** Üç makale bir video analitiği hattının üç katmanını kapsar: omurga (ConvNeXt), kare başına tespit (RT-DETR), kareler arası takip (OC-SORT). Üçü de farklı kategoridedir; böylece üç farklı okuma becerisi çalışır: yeni sistemde sistem tasarımı, çözümlemede formül sınaması, ölçüm makalesinde tablo istatistiği. YOLO-World "Çeşitlilik" ölçütünde elendi: RT-DETR ile aynı kategoride ve aynı görevdedir. Yer bilgisi bu derste doğrulanmadığı için tabloda boş bırakıldı.

**Yakın tarihli bildiri.** Üç ana makale 2022-2024 bildirileridir. "Yakın tarihli" koşulu için dördüncü bir bildiri işlenir: MOTIP (CVPR 2025). Yeri CVF Open Access'te doğrulandı (CVPR 2025 bildirileri, s. 27883-27893). Puanı 4'tür: "Çeşitlilik" ölçütünde RT-DETR ile aynı kategoridedir (yeni sistem). OC-SORT'un yerine alınırsa projede iki "yeni sistem" olur. Bu yüzden ek okuma olarak birinci ve ikinci geçişi yapılır (aşağıda "Yakın tarihli bildiri: MOTIP"). Bu ders yazılırken (Aralık 2026) CVPR 2026 bildirileri için yer doğrulaması yapılmadı. Alıştırma 1'de en son kabul listesini kullan; süreç aynıdır.

#### Adım 3: birinci geçiş notları ve beş soru

**RT-DETR** (örnek süre: 12 dk)

- **Okunanlar.** Özet, Bölüm 1, başlıklar (3. NMS çözümlemesi, 4. RT-DETR, 5. Deneyler, 6. Sınırlar), Bölüm 7 sonuç, kaynakça (DETR, Deformable-DETR, DINO, YOLO serisi).
- **Kategori.** Yeni sistem: gerçek zamanlı uçtan uca dedektör.
- **Bağlam.** DETR ailesi (sorgu tabanlı, NMS'siz) ile YOLO ailesi (NMS'li). DINO'nun eğitim ayarlarını izler.
- **Doğruluk.** Varsayım: NMS süresi YOLO'ların gerçek hızını düşürür. Bölüm 3.1 bunu ölçer (Tablo 1). Makul görünüyor; ikinci geçişte hız ölçümünün koşulları denetlenecek.
- **Katkı.** (1) Verimli melez kodlayıcı, (2) belirsizlik-en-az sorgu seçimi (uncertainty-minimal query selection), (3) çözücü katman sayısıyla yeniden eğitimsiz hız ayarı.
- **Açıklık.** Akış açık. Denklem 2 kısa ve tanımı eksik (üçüncü geçişe not).
- **Karar.** Devam.

**OC-SORT** (örnek süre: 8 dk)

- **Okunanlar.** Özet, Bölüm 1 katkı listesi, başlıklar (3. SORT'un sınırları, 4. OC-SORT, 5. Deneyler), sonuç, kaynakça (SORT, DeepSORT, ByteTrack, HOTA).
- **Kategori.** Mevcut bir sistemin (SORT) çözümlemesi ve buna dayanan yöntem.
- **Bağlam.** Kalman filtresi tabanlı takip; ByteTrack'in tespitleri ile adil kıyas.
- **Doğruluk.** Ana varsayım: kısa aralıkta hareket doğrusaldır; durum gürültüsü adımlar arasında bağımsızdır. İkincisini makale açıkça basitleştirme diye yazar ve Ek G'ye gönderir; KF tahminleri için yaklaşıktır (bu dersin 7. alt bölümündeki not).
- **Katkı.** SORT'un üç sınırını adlandırır; ORU, OCM ve OCR'yi önerir.
- **Açıklık.** İyi. Ek A'da yön gürültüsünün türetmesi var.
- **Karar.** Devam.

**ConvNeXt** (örnek süre: 9 dk)

- **Okunanlar.** Özet, Bölüm 1, başlıklar (2. yol haritası, 3. ImageNet, 4. alt görevler), Bölüm 6, Ek F (sınırlar).
- **Kategori.** Ölçüm ve tasarım taraması: yeni bir modül önermez; bilinen tasarım kararlarını sırayla ölçer.
- **Bağlam.** ResNet, ResNeXt, MobileNetV2 (ters darboğaz), Swin Transformer, DeiT eğitim reçetesi.
- **Doğruluk.** Varsayım: FLOPs yaklaşık sabit tutulursa adımlar adil karşılaştırılır. Ara adımlarda FLOPs değişir (Bölüm 2 bunu kabul eder).
- **Katkı.** Saf evrişimli bir ailenin Swin ile yarıştığını gösterir; hangi adımın ne kattığını ölçer.
- **Açıklık.** Çok iyi; Şekil 2 tek bakışta yol haritasını verir.
- **Karar.** Devam.

#### Adım 4: ikinci geçiş, tablo ve şekil çözümlemesi

**RT-DETR, Tablo 3 (kodlayıcı varyantları).** Metnin beş iddiasını tablodan yeniden hesapla. B ile A: AP farkı 44,9 − 43,0 = 1,9 puan; gecikme 100(11,1/7,2 − 1) = 100(1,5417 − 1) = +54,2%. Metin "%54" der: uyuyor. Aynı yolla C-B: +0,7 ve 100(13,3/11,1 − 1) = +19,8%; D-C: +0,8 ve −8,3%; DS5-D: +0,4 ve −35,2%; E-D: +1,5 ve 100(9,3/12,2 − 1) = −23,8%. Beşi de uyuyor.

Şimdi metnin seçmediği çifte bak: E ile DS5. AP 47,9 − 46,8 = +1,1 puan; gecikme 100(9,3/7,9 − 1) = 100(1,1772 − 1) = +17,7%. Yani E, en hızlı varyanttan daha yavaştır. Not: "E, D'ye göre hızlı; DS5'e göre 1,1 AP için %17,7 yavaş. Gerçek zamanlı bütçede DS5 de aday."

**RT-DETR, Tablo 4.** Sütun başlığı "Prop

cls

(%)" der ama değerler 0,35 ve 0,82'dir; metin de "0.82% vs 0.35%" yazar. Tablo açıklaması bunları "oran" (proportion) diye tanımlar; değerler oransa doğrusu %82 ve %35'tir. Birim tutarsızlığı not edilir. Ayrıca artış: 100(0,82/0,35 − 1) = 134% ve 100(0,67/0,30 − 1) = 123%. Şekil 6 metni %138 ve %120 der. Fark yuvarlamadan gelebilir mi? Tablo iki ondalığa yuvarlar; gerçek değer ±0,005 içindedir. En küçük artış 100(0,815/0,355 − 1) = 130%, en büyük 100(0,825/0,345 − 1) = 139%. İkinci sütunda aralık %118-%129'dur. Metnin %138 ve %120'si iki aralığın içindedir. Not: "Tablo 4 ile Şekil 6 metni yuvarlama içinde tutarlı; birim (%) yanlış."

**RT-DETR, Tablo 1 ve hız ölçümü.** NMS süresi yalnız `EfficientNMS` çekirdeğidir; filtreleme ve sıralama çekirdekleri sayılmaz (Bölüm 3.1). Hız T4 GPU, TensorRT FP16 ile ölçülür. Not: "Kendi donanımımda FPS farklı çıkar; hedef sayı AP olmalı, FPS değil."

**OC-SORT, Tablo 5 (bileşen ablation'ı).** HOTA farkları: ORU MOT17-val'de 66,3 − 64,9 = +1,4, DanceTrack-val'de 48,5 − 47,8 = +0,7. OCM: +0,1 ve 52,1 − 48,5 = +3,6. OCR: +0,1 ve 0,0. Metin "OCM yalnız DanceTrack'te belirgin yardım eder" der: uyuyor. Ablation eklemelidir: bileşenler sırayla eklenir; ORU'suz OCM satırı yoktur. Bu, eksik deney listesine girer.

**OC-SORT, Tablo 3.** DanceTrack test: OC-SORT HOTA 54,6; ByteTrack 47,3; aynı tespitler. Fark 7,3 puan. Tespit ortak olduğu için fark izleyiciden gelir; bu adil bir kıyastır. DetA OC-SORT'ta 80,4, ByteTrack'te 71,6: tespit aynıyken DetA neden farklı? DetA izleyicinin çıktı kutularından hesaplanır; izleyici tespitleri eşikle eler, iz başlatır ve siler (HOTA tanımı Aşama 5, Ders 0029'da anlatılacak; müfredatta planlı). Bu yüzden aynı dedektörle DetA farklı çıkabilir. Not: "DetA farkını HOTA tanımından doğrula."

**Şekil denetimi: eksen, birim, hata çubuğu.** İkinci geçişte her önemli şekle aynı dört soruyu sor: eksenin adı ve birimi ne? Eksen nereden başlıyor? Hata çubuğu ya da tohum sayısı var mı? Metin şekilden ne okuyor, şekil bunu gösteriyor mu?

- **RT-DETR, Şekil 1 (hız-doğruluk).** Yatay eksen "End-to-end Latency T4 TensorRT FP16 (ms)": birim ms, donanım ve duyarlık eksen adında yazılı. Dikey eksen "COCO AP (%)", 44'ten başlar. Sıfırdan başlamayan eksen 1-2 AP'lik farkı büyük gösterir. Hata çubuğu yok: her nokta tek eğitim, tek ölçümdür. Not: "Şekil 1'deki aralıkları Tablo 2'deki sayılarla oku; görsel uzaklığa güvenme."
- **RT-DETR, Şekil 2 (güven eşiğine göre kutu sayısı).** Yatay eksendeki eşikler 0,001, 0,005, 0,01, 0,05, 0,1, 0,25'tir. İşaretler eşit aralıklı, değerler değil; eğim doğrusal okunmaz. Dikey eksen "Number of boxes": birim kutu sayısı. Metin sayımın "on the same input" yapıldığını söyler: tek girdi, ortalama ya da hata çubuğu yok. Not: "Eğilim gösterir; büyüklük için tek görüntü yetmez."
- **RT-DETR, Şekil 6 (seçilen özniteliklerin skorları).** İki eksen birimsiz skordur (IoU skoru 0-1, sınıf skoru 0,5-1). Dikey eksen 0,5'ten başlar, çünkü yalnız sınıf skoru 0,5'ten büyük noktalar çizilir. Metindeki %138 ve %120 nokta sayımıdır; şekilden okunamaz. Yukarıdaki yuvarlama aralığı bu sayıları Tablo 4 ile bağlar.
- **ConvNeXt, Şekil 2 (yol haritası).** Yatay eksen "ImageNet Top1 Acc (%)"; çubuğun yanında GFLOPs yazılır. Değerler bir ondalığa yuvarlıdır (78,8; Tablo 10'da 78,82). Şekilde hata çubuğu yok, ama Ek Tablo 10 üç tohumun std'sini verir. Taralı çubuk benimsenmeyen adımı, gri çubuk ResNet-200 rejimini gösterir. Not: "Gürültü kararı şekilden verilmez; Tablo 10'a git." Aşağıdaki kaba eleme bunu yapar.

**ConvNeXt, Tablo 10 (3 tohum, ortalama ± std).** Her adımı Ölçüt 3'teki kaba elemeden geçir. Örnek, "patchify stem" adımı: Δ = 79,51 − 79,36 = 0,15. *s*₁ = 0,07, *s*₂ = 0,18: *s*₁² = 0,0049, *s*₂² = 0,0324, toplam 0,0373, 3'e böl: 0,012433, kök: SE = 0,1115, 2 SE = 0,223. 0,15 < 0,223: gürültü içinde. "BN → LN" adımı: Δ = 0,06, *s*₁ = *s*₂ = 0,09, SE = √(0,0162/3) = √(0,0054) = 0,0735, 2 SE = 0,147: gürültü içinde. Kodun 2. bölümü on beş adımın hepsini hesaplar; beşi gürültü içindedir (Şekil 4b).

Toplam tablo: reçete ResNet-50'yi 78,82 − 76,13 = 2,69 puan yükseltir; mimari adımlar 81,97 − 78,82 = 3,15 puan. Swin-T'nin 81,3'ü Swin makalesinden alınmıştır, tek sayıdır; ConvNeXt-T'nin 81,97'si 3 tohum ortalamasıdır. Ayrıca Tablo 1'de ConvNeXt-T 82,1 görünür. Not: "İki tablo farklı sayı verir; hedef sayıyı hangi tablodan aldığını yaz."

#### Adım 5: üçüncü geçiş, sanal yeniden kurma ve eksik deneyler

**OC-SORT.** Denklem 4'ü bu dersin 7. alt bölümündeki gibi türet. Sayıyla: *σ*ᵤ = 1 piksel, Δ*t* = 1 için hız gürültüsünün standart sapması √2·1/1 = 1,4142 piksel/kare; Δ*t* = 3 için 1,4142/3 = 0,4714. Kod bunu 200 000 örnekle sınar. ORU sanal yörüngesi (Şekil 2): *t*₁ = 10, `z_(t_1) = (100, 50)`; *t*₂ = 13, `z_(t_2) = (130, 62)`. *t* = 11: oran 1/3, fark (30, 12), **z̃**₁₁ = (100 + 10, 50 + 4) = (110, 54). *t* = 12: oran 2/3, **z̃**₁₂ = (100 + 20, 50 + 8) = (120, 58).

**RT-DETR.** Denklem 2'yi yeniden kurmaya çalış: *U*(*X̂*) = ‖*P*(*X̂*) − *C*(*X̂*)‖. *P* konum dağılımı, *C* sınıf dağılımıdır. İkisi farklı uzaylardadır; farklarının normu nasıl alınır? Makale açıklamaz. Aşama 5, Ders 0020 (müfredatta planlı) bu adımı IoU farkında sorgu seçimi olarak anlatacak; şimdilik resmî kodla karşılaştır. Not: "Denklem 2 kodla birlikte okunmalı; tek başına yeniden kurulamıyor." Bu, açıklık sorusuna düşük puan demektir.

**ConvNeXt.** Yol haritasını kâğıtta yeniden kur: hangi adım FLOPs'u nasıl değiştirir? "depthwise conv" adımı FLOPs'u 4,42G'den 2,35G'ye indirir ve doğruluğu 1,23 puan düşürür; ardından "increase width" FLOPs'u 5,27G'ye çıkarır ve 2,22 puan ekler. İkisi birlikte okunmalıdır: tek başına derinlemesine evrişim kötü görünür.

![Tablo](gorsel/k4-tab-03.png)

#### Yakın tarihli bildiri: MOTIP (CVPR 2025), birinci ve ikinci geçiş

Aynı süreç yakın tarihli bir bildiriye uygulanır. Kaynak: arXiv 2403.16848 ve CVF Open Access sayfası. Kod ve ağırlık: resmî depo (github.com/MCG-NJU/MOTIP); özet "code and checkpoints are released" der.

- **Okunanlar (1. geçiş).** Özet, Bölüm 1, başlıklar (3.1 bağlam içi ID tahmini, 3.2 mimari, 3.3 eğitim, 3.4 çıkarım, 4 deneyler, 5 sınırlar), Bölüm 6 sonuç, kaynakça (MOTR, OC-SORT, ByteTrack, Deformable DETR).
- **Kategori.** Yeni sistem: ilişkilendirmeyi (association) öğrenilen bir ID tahmini görevine çevirir.
- **Bağlam.** Sezgisel eşlemeli izleyiciler (SORT ailesi, OC-SORT) ile uçtan uca dönüştürücü izleyiciler (MOTR). Dedektör: ResNet-50 omurgalı Deformable DETR.
- **Doğruluk.** Varsayım: iz geçmişindeki gömmeler ve ID etiketleri, standart bir dönüştürücü çözücüsüyle yeni karedeki ID'yi tahmin etmeye yeter. Sınırlar Bölüm 5'te tartışılır.
- **Katkı.** ID'yi sınıflama gibi tahmin eden basit bir çerçeve; DanceTrack ve SportsMOT'ta güçlü sonuç.
- **Açıklık.** Akış açık; eğitim ayrıntıları Ek B'de.
- **Karar.** İkinci geçişe devam (ek okuma).

**İkinci geçiş, Tablo 1 (DanceTrack test).** MOTIP ek veri olmadan 69,6 HOTA, 80,4 DetA, 60,4 AssA; ek veriyle 72,0 HOTA. Fark: 69,6 − 55,1 = 14,5 HOTA. DetA neredeyse aynıdır (80,4 ve 80,3); fark büyük ölçüde ilişkilendirmeden gelir. Şimdi temel çizgi sayılarını kaynağıyla denetle. MOTIP Tablo 1, OC-SORT için 55,1 HOTA ve 80,3 DetA verir. OC-SORT'un ana Tablo 3'ü ise 54,6 ve 80,4 der. 55,1 / 80,3 OC-SORT'un Ek Tablo 11 satırıyla örtüşür. ByteTrack için MOTIP 47,7 verir; OC-SORT Tablo 3'te ByteTrack 47,3'tür. Not: "Temel çizgi sayıları farklı tablolardan alınmış; kıyas 0,5 HOTA kadar oynar. Ana fark (14,5) bundan çok büyük; sonuç değişmez."

**Plan satırı.** Ağırlık var; ilk deney DanceTrack-val'de resmî ağırlıkla değerlendirmedir. DanceTrack 100 video, 105 855 karedir; bölme 40 / 25 / 35 videodur (DanceTrack, Tablo 1). Bölme başına kare sayısı verilmez. Tahmin: 25 video × 52,9 sn × 20 FPS ≈ 26 450 kare. Makale RTX A5000'de FP16 ile 22,8 FPS bildirir (Tablo 8). Bütçe, *v* = 20 varsayımıyla: *H* = 26 450/(20·3600) = 0,37 GPU saati. Tam eğitim 8 RTX 4090 ile yapılmıştır; tek GPU'da plan dışıdır. Test kümesi yalnız sunucuda değerlendirilir; hedef sayı val kümesinden seçilmelidir.

#### Adım 6: bir sayfalık özetler

![Bir sayfalık özetin beş alanı](gorsel/k4-sek-03.png)

*Şekil 3. Bir sayfalık özetin düzeni. Beş alan Ders 9.1, Konu 1'deki not şablonundan ve Medium "Makale Okuyorum" dizisinin biçiminden gelir. Her sayı tablo numarasıyla yazılır.*

**Özet 1 — RT-DETR (CVPR 2024).** **Sorun.** YOLO dedektörleri NMS'e bağlıdır. NMS hem süreyi hem doğruluğu iki eşiğe bağlar (Tablo 1). DETR'ler NMS'siz ama gerçek zamanlı değildir.

**Fikir.** Çok ölçekli dikkatin maliyetini düşüren verimli melez kodlayıcı: ölçek içi etkileşim yalnız en üst düzeyde (AIFI), ölçekler arası kaynaştırma evrişimle (CCFF). Sorguları sınıf ve konum kalitesini birlikte gözeten bir seçimle başlat. Hızı çözücü katman sayısıyla, yeniden eğitmeden ayarla.

**Formül.** Denklem 2: *U*(*X̂*) = ‖*P*(*X̂*) − *C*(*X̂*)‖. Denklem 3: `L = L_box (b̂, b) + L_cls (U(X̂), ĉ, c)`.

**Sonuç.** RT-DETR-R50: COCO val2017'de 53,1 AP, T4'te 108 FPS; R101: 54,3 AP, 74 FPS (Tablo 2). DINO-Deformable-DETR-R50'ye göre +2,2 AP ve yaklaşık 21 kat hız. Objects365 ön eğitimiyle 55,3 / 56,2 AP.

**Zayıf yan.** Denklem 2 tanımsız kalır. Tablo 4'te birim tutarsız. Ablation'lar tek koşu ve 1× ayarda. Küçük nesnede YOLO'lardan geri (Bölüm 6).

**Özet 2 — OC-SORT (CVPR 2023).** **Sorun.** Kalman filtresi tabanlı takip, örtülmede gözlem yokken kendi tahminine güvenir. Hata birikir; nesne yeniden görülünce iz kaybolur. Doğrusal olmayan harekette bu ağırlaşır.

**Fikir.** Tahmin yerine gözleme dayan. ORU: iz yeniden eşleşince örtülme aralığını sanal gözlemlerle yeniden güncelle. OCM: eşleme maliyetine hareket yönü tutarlılığını ekle. OCR: eşleşmeyen izleri son gözlemleriyle bir kez daha eşle.

**Formül.** Denklem 4 ve sonucu: hız gürültüsü 𝒩(0, 2*σ*ᵤ²/(Δ*t*)²). Denklem 8: `C(X̂, Z) = C_IoU(X̂, Z) + λ C_v(𝒵, Z)`, *λ* = 0,2, yön Δ*t* = 3 kareyle.

**Sonuç.** DanceTrack test: HOTA 54,6, AssA 40,2; aynı tespitlerle ByteTrack 47,3 (Tablo 3). Tespitler verilince tek CPU'da 700+ FPS.

**Zayıf yan.** OCR sezgiseldir ve katkısı 0,1 / 0,0 HOTA'dır (Tablo 5). *λ* taranmaz. Bağımsızlık varsayımı KF tahminleri için yaklaşıktır (makale kabul eder, Ek G). FPS tespit süresini içermez.

**Özet 3 — ConvNeXt (CVPR 2022).** **Sorun.** Hiyerarşik görü dönüştürücülerinin (Swin) evrişimli ağları geçmesi dikkat mekanizmasına mı, tasarım ve eğitim reçetesine mi bağlı? Bu ayrılmamıştı.

**Fikir.** ResNet-50'yi dikkat eklemeden, adım adım Swin-T tasarımına yaklaştır ve her adımı ölç: reçete, makro tasarım, ResNeXt, ters darboğaz, büyük çekirdek, mikro tasarım.

**Formül.** Kuramsal formül yok. Yerine tasarım sayıları: aşama oranı 1:1:3:1, ConvNeXt-T için *B* = (3, 3, 9, 3), *C* = (96, 192, 384, 768); 7×7 derinlemesine evrişim; 4×4, adım 4 "patchify" gövde.

**Sonuç.** ResNet-50 rejiminde 76,13 → 78,82 (reçete) → 81,97 ± 0,06 (ConvNeXt-T), Swin-T 81,30 (Tablo 10). Tablo 1'de ConvNeXt-T 82,1, 4,5G FLOPs. ImageNet-22K ön eğitimiyle en iyi 87,8.

**Zayıf yan.** On beş adımın beşi tohum gürültüsü içinde (kaba eleme). Adım sırası tek. Kazancın 2,69 puanı reçeteden gelir; kıyas adaleti reçeteye çok bağlı.

#### Adım 7: yeniden üretme planları

Hesap bütçesi Ölçüt 4'teki formülle hesaplanır. *v* değerleri **varsayımdır**; ilk deneyde ölçülür. Veri kümesi boyutları: COCO train2017 yaklaşık 118 bin, val2017 5 bin görüntü (DETR, Bölüm 4; Swin, Bölüm 4.2); ImageNet-1K 1,2 milyon eğitim (ConvNeXt, Bölüm 3.1) ve 50 bin doğrulama görüntüsü (ResNet, Bölüm 4.1).

**RT-DETR bütçesi, elle.** 6× ayar 72 epoch'tur (Ek, Bölüm 1). *E*·*N* = 72·118 000 = 8 496 000 görüntü geçişi. *v* = 25 varsayımıyla 8 496 000/25 = 339 840 saniye. 339 840/3600 = 94,4 GPU saati. 1× (12 epoch): 12·118 000/(25·3600) = 1 416 000/90 000 = 15,73 GPU saati. Değerlendirme: 5000/(50·3600) = 0,028 GPU saati, yani yaklaşık 100 saniye.

**ConvNeXt bütçesi, elle.** 300·1 200 000 = 360 000 000 görüntü geçişi. *v* = 400 varsayımıyla 900 000 saniye, yani 250 GPU saati. Değerlendirme: 50 000/(1000·3600) = 0,014 GPU saati.

**OC-SORT bütçesi, elle.** Eğitim yoktur. Makale hazır tespit dosyası vermez; ByteTrack'in YOLOX ağırlıklarını kullanır (Bölüm 5.1). Bu yüzden tespitler bir kez GPU'da üretilir. *N* = DanceTrack-val kare sayısı ≈ 25·52,9·20 = 26 450 (DanceTrack, Tablo 1'den tahmin; ilk deneyde say). *E* = 1, *v* = 25 kare/saniye varsayımıyla *H* = 26 450/(25·3600) = 26 450/90 000 = 0,29 GPU saati. İzleyici CPU'da koşar: makale i9-9980XE'de 793 FPS bildirir (tespit hariç); temkinli 700 FPS ile 26 450/700 ≈ 38 saniye.

![Tablo](gorsel/k4-tab-04.png)

Ders 9.2, Konu 5 için en ucuz plan OC-SORT'tur: eğitim yoktur; tespitler bir kez GPU'da üretilir (≈ 0,3 GPU saati), sonra izleyici CPU'da koşar. En pahalısı ConvNeXt'tir: tam eğitim tek GPU'da plan dışıdır; küçültülmüş deney gerekir (Ders 9.2, Konu 2).

#### Adım 8: karşılaştırma tablosu ve ölçülecek çıktılar

![Tablo](gorsel/k4-tab-05.png)

**Süre toplamı, elle.** RT-DETR 12 + 70 + 210 = 292 dk; OC-SORT 8 + 50 + 240 = 298 dk; ConvNeXt 9 + 55 + 150 = 214 dk. Toplam *T* = 804 dk = 13,4 saat. RT-DETR'nin birinci geçişi (12 dk) ve ikinci geçişi (70 dk) Keshav aralığını aşar. Günlük notu: "Kodlayıcı varyantlarını gösteren Şekil 3'te kısaltmalar (SSE, MSE, CSF) tanıdık değildi."

**Ölçülecek çıktılar.** Projenin sonunda şunlar teslim edilir: 3 özet (Şekil 3 düzeni), 3 plan (yukarıdaki tablo), geçiş başına dakika (süre günlüğü), 1 karşılaştırma tablosu, 1 Medium yazısı taslağı.

#### Medium "Makale Okuyorum" yazısına dönüştürme

Seçim: OC-SORT. Neden: tek bir fikir (gözleme güven) tek bir şekille anlatılır (Şekil 2) ve okur kendi bilgisayarında formülü sınayabilir.

- **Başlık (100 karakterden kısa).** "Makale Okuyorum: OC-SORT — Kalman filtresi örtülmede neden yolunu kaybeder?"
- **Kanca.** İki dansçı kesişir; izleyici kimliklerini karıştırır. Neden?
- **Sorun.** Gözlem yokken KF'nin kendi tahminine güvenmesi (Özet 2).
- **Fikir.** Şekil 2'nin sadeleştirilmiş hâli: sanal yörünge ile kesikli KF tahmini.
- **Formül.** Tek satır: hız gürültüsünün standart sapması √2 *σ*/Δ*t*; kendi benzetimimin iki sayısı (1,4156 ve 0,4707).
- **Sonuç.** Tablo 3'ten üç satır (SORT, ByteTrack, OC-SORT) PNG olarak.
- **Zayıf yan ve açık soru.** *λ* taraması yok; OCR'nin katkısı sıfıra yakın.

Plan yazıya şöyle döner. Aşağıdaki metin taslağın kendisidir; Medium'a bu biçimde konur.

**Yazı: Makale Okuyorum: OC-SORT — Kalman filtresi örtülmede neden yolunu kaybeder?.** İki dansçı sahnede kesişir. Biri ötekinin arkasında üç kare kaybolur. Çıkınca izleyici ona yeni bir kimlik verir. Hata dedektörde değildir; dedektör iki kişiyi de doğru bulur. Hata izleyicinin belleğindedir.

**Sorun.** SORT ailesi her izi bir Kalman filtresiyle (KF) taşır. Gözlem varken filtre tahminini gözlemle düzeltir. Örtülmede gözlem yoktur; filtre kendi tahminine güvenir ve eski hızla ilerler. Nesne bu sürede yön değiştirirse tahmin uzaklaşır. Nesne yeniden görülünce tahmin ile gözlem eşleşmez; iz kopar.

**Fikir.** OC-SORT'un cevabı tek cümledir: tahmine değil, gözleme güven. Nesne yeniden eşleşince izleyici geri döner. Son gözlem ile yeni gözlem arasına doğru parçası çizer. Bu parça üzerindeki sanal gözlemlerle filtreyi baştan günceller. Örnekte gözlemler 10. karede 100, 13. karede 130 pikseldir. Sanal gözlemler 110 ve 120 olur. Filtre ise 115'te kalmıştı.

**Formül.** Hız iki konumun farkının zamana bölümüdür. Her konumda *σ* kadar gürültü varsa hızın gürültüsü √2 *σ*/Δ*t* olur. Bunu kendi bilgisayarımda 200 000 örnekle sınadım. *σ* = 1 piksel için Δ*t* = 1'de 1,4156, Δ*t* = 3'te 0,4707 çıktı; kuram 1,4142 ve 0,4714 der. OC-SORT bu yüzden yönü üç kare aralıklı gözlemlerle hesaplar.

**Sonuç.** DanceTrack testinde, aynı YOLOX tespitleriyle, ByteTrack 47,3 HOTA, OC-SORT 54,6 HOTA alır (Tablo 3). Tespit ortak olduğu için 7,3 puanlık fark izleyiciden gelir. İzleyici tespitler hazırken tek CPU'da 793 FPS koşar; bu sayıya tespit süresi dahil değildir.

**Zayıf yan.** Yön teriminin ağırlığı *λ* = 0,2 taranmamıştır. Üçüncü bileşen OCR'nin katkısı 0,1 ve 0,0 HOTA'dır (Tablo 5). Gürültü formülü bağımsızlık varsayımıyla basitleştirilmiştir; makale bunu kabul eder ve Ek G'ye gönderir.

**Açık soru.** *λ* 0'dan 0,8'e taranırsa DanceTrack'teki kazanç nerede durur? Bir sonraki yazıda bunu ölçeceğim.

### Kod: denetim betiği ve okuma şablonu

Müfredatta bu ders için kod yoktur. Yine de projenin sayısal kısmı elle yapılınca hata çıkar. Aşağıdaki betik elle örnekteki her sayıyı yeniden hesaplar. Dosya: `asama-9/kod/0004_uc_makale_okuma.py`. Bu makinede Aşama 2 ortamıyla (Python 3.12, NumPy, Matplotlib) çalıştırıldı; tek koşu birkaç saniye sürer.

```
"""Ders 0004 — Proje: üç CVPR makalesini Keshav yöntemiyle okumak.

Bu betik okuma projesinin sayısal kısmını denetler:
  1. Okuma süresi günlüğü (örnek kayıt) ve Keshav süre aralıkları.
  2. İkinci geçiş: tablo sayılarından metindeki iddiaları yeniden hesaplama.
  3. Üçüncü geçiş: OC-SORT Denklem 4 ve Denklem 6'yı sanal olarak yeniden kurma.
  4. Yeniden üretme planı: hesap bütçesi (GPU saati).
  5. Üç makalenin karşılaştırma tablosu (Markdown).
Yalnız CPU; tohum sabit; birkaç saniye sürer.
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")                      # ekran yok; PNG'ye çiz
import matplotlib.pyplot as plt

sys.stdout.reconfigure(encoding="utf-8")   # Windows konsolunda Türkçe harfler
CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
rng = np.random.default_rng(4)             # tek tohum: bütün rastgele sayılar buradan


def md_tablo(basliklar, satirlar):
    """Satır listesini Markdown tablosuna çevirir (tabulate paketine gerek yok)."""
    cizgi = "| " + " | ".join(basliklar) + " |"
    ayrac = "|" + "|".join("---" for _ in basliklar) + "|"
    govde = ["| " + " | ".join(str(h) for h in s) + " |" for s in satirlar]
    return "\n".join([cizgi, ayrac] + govde)


# ---------------------------------------------------------------- 1
print("=== 1. Okuma süresi günlüğü (ÖRNEK kayıt, gerçek ölçüm değil) ===")
# Keshav (2007), Bölüm 2.1-2.3: 1. geçiş 5-10 dk, 2. geçiş en çok 60 dk,
# 3. geçiş deneyimli okurda ~60 dk, yeni başlayanda 240-300 dk.
ARALIK = {1: (5, 10), 2: (0, 60), 3: (60, 300)}
gunluk = {                                  # dakika: (1. geçiş, 2. geçiş, 3. geçiş)
    "ConvNeXt": (9, 55, 150),
    "RT-DETR": (12, 70, 210),
    "OC-SORT": (8, 50, 240),
}
genel = 0
for ad, sureler in gunluk.items():
    toplam = sum(sureler)
    genel += toplam
    uyarilar = []
    for gecis, dk in enumerate(sureler, start=1):
        alt, ust = ARALIK[gecis]
        if not alt <= dk <= ust:
            uyarilar.append(f"{gecis}. geçiş {dk} dk, aralık {alt}-{ust}")
    durum = "aralıkta" if not uyarilar else "; ".join(uyarilar)
    print(f"{ad:9s} geçişler={sureler} toplam={toplam} dk ({toplam / 60:.2f} sa)  -> {durum}")
print(f"üç makale toplamı: {genel} dk = {genel / 60:.2f} saat")

fig, ax = plt.subplots(figsize=(7.5, 3.6))
renk = ["#4C72B0", "#DD8452", "#55A868"]
adlar = list(gunluk)
sol = np.zeros(len(adlar))
for g in range(3):
    deger = np.array([gunluk[a][g] for a in adlar])
    ax.barh(adlar, deger, left=sol, height=0.6, color=renk[g], label=f"{g + 1}. geçiş")
    for i, (x0, d) in enumerate(zip(sol, deger)):
        if d >= 15:                         # geniş çubuk: etiket çubuğun içinde
            ax.text(x0 + d / 2, i, str(d), ha="center", va="center", color="white", fontsize=9)
        else:                               # dar çubuk: etiket çubuğun üstünde
            ax.text(x0 + d / 2, i + 0.33, str(d), ha="center", va="bottom", fontsize=8)
    sol += deger
ax.axvline(10 + 60 + 300, color="gray", ls="--", lw=1)
ax.text(365, 2.85, "Keshav üst sınırı\n(yeni okur) 370 dk", ha="right", va="top", fontsize=8)
ax.set_ylim(-0.6, 2.9)
ax.set_xlabel("dakika (örnek kayıt)")
ax.set_title("Makale başına okuma süresi, geçişlere göre")
ax.legend(loc="lower right", fontsize=8)
fig.tight_layout()
fig.savefig(CIKTI / "0004_okuma_suresi.png", dpi=120)
plt.close(fig)

# ---------------------------------------------------------------- 2
print("\n=== 2. İkinci geçiş: tablodan iddia denetimi ===")
print("-- RT-DETR Tablo 3 (AP %, parametre M, gecikme ms) ile Bölüm 5.2 metni --")
t3 = {"A": (43.0, 31, 7.2), "B": (44.9, 32, 11.1), "C": (45.6, 32, 13.3),
      "D": (46.4, 35, 12.2), "DS5": (46.8, 35, 7.9), "E": (47.9, 42, 9.3)}
# (yeni, eski, metindeki AP farkı, metindeki gecikme değişimi %)
# eşik: metin AP'yi 0,1'e, gecikmeyi tam sayıya yuvarlar; tam sayıya yuvarlamanın payı 0,5
iddialar = [("B", "A", 1.9, +54), ("C", "B", 0.7, +20), ("D", "C", 0.8, -8),
            ("DS5", "D", 0.4, -35), ("E", "D", 1.5, -24)]
hepsi_tamam = True
for yeni, eski, ap_metin, gec_metin in iddialar:
    d_ap = t3[yeni][0] - t3[eski][0]
    d_gec = 100 * (t3[yeni][2] / t3[eski][2] - 1)
    tamam = abs(d_ap - ap_metin) < 0.05 and abs(d_gec - gec_metin) < 0.5
    hepsi_tamam &= tamam
    print(f"{yeni:3s} - {eski:3s}: dAP={d_ap:+.1f} (metin {ap_metin:+.1f})  "
          f"gecikme {d_gec:+.1f}% (metin {gec_metin:+d}%)  {'uyuyor' if tamam else 'UYMUYOR'}")
print("E/D parametre artışı: %.1f%% (metin +20%%)" % (100 * (t3["E"][1] / t3["D"][1] - 1)))
print(f"bütün iddialar (eşik: AP 0.05, gecikme 0.5 puan): {'uyuyor' if hepsi_tamam else 'uymuyor'}")
d_ap = t3["E"][0] - t3["DS5"][0]
d_gec = 100 * (t3["E"][2] / t3["DS5"][2] - 1)
print(f"metnin seçmediği karşılaştırma E - DS5: dAP={d_ap:+.1f}  gecikme {d_gec:+.1f}%")

print("-- RT-DETR Tablo 4: oranlar ve metindeki yüzdeler --")
prop_cls = (0.35, 0.82)   # (vanilla, belirsizlik-en-az); başlık (%) der ama değerler 0-1 oranı
prop_both = (0.30, 0.67)
print(f"Prop_cls artışı: {100 * (prop_cls[1] / prop_cls[0] - 1):.0f}%  "
      f"Prop_both artışı: {100 * (prop_both[1] / prop_both[0] - 1):.0f}%  (Şekil 6 metni: 138% ve 120%)")
# tablo iki ondalığa yuvarlar: gerçek değer ±0,005 içindedir; artışın alabileceği aralık
for ad, (a, b) in (("Prop_cls", prop_cls), ("Prop_both", prop_both)):
    alt = 100 * ((b - 0.005) / (a + 0.005) - 1)
    ust = 100 * ((b + 0.005) / (a - 0.005) - 1)
    print(f"{ad} artışı yuvarlama aralığı: {alt:.0f}% - {ust:.0f}%")

print("-- OC-SORT Tablo 5: bileşen başına HOTA farkı --")
t5 = [("temel", 64.9, 47.8), ("+ORU", 66.3, 48.5), ("+OCM", 66.4, 52.1), ("+OCR", 66.5, 52.1)]
for (ad0, m0, d0), (ad1, m1, d1) in zip(t5, t5[1:]):
    print(f"{ad1:5s}: MOT17-val {m1 - m0:+.1f}   DanceTrack-val {d1 - d0:+.1f}")

print("-- ConvNeXt Tablo 10 (ResNet-50 rejimi, 3 tohum ortalama ± std) --")
# (adım, doğruluk, std, ebeveyn adım): ebeveyn = karşılaştırılan önceki model
t10 = [
    ("enhanced recipe", 78.82, 0.07, None),
    ("stage ratio", 79.36, 0.07, "enhanced recipe"),
    ("patchify stem", 79.51, 0.18, "stage ratio"),
    ("depthwise conv", 78.28, 0.08, "patchify stem"),
    ("increase width", 80.50, 0.02, "depthwise conv"),
    ("inverting dims", 80.64, 0.03, "increase width"),
    ("move up dw conv", 79.92, 0.08, "inverting dims"),
    ("kernel 5", 80.35, 0.08, "move up dw conv"),
    ("kernel 7", 80.57, 0.14, "kernel 5"),
    ("kernel 9", 80.57, 0.06, "kernel 7"),
    ("kernel 11", 80.47, 0.11, "kernel 9"),
    ("ReLU->GELU", 80.62, 0.14, "kernel 7"),
    ("fewer activations", 81.27, 0.06, "ReLU->GELU"),
    ("fewer norms", 81.41, 0.09, "fewer activations"),
    ("BN->LN", 81.47, 0.09, "fewer norms"),
    ("separate d.s. conv", 81.97, 0.06, "BN->LN"),
]
tablo = {ad: (acc, s) for ad, acc, s, _ in t10}
n_tohum = 3
cubuk = []
for ad, acc, s, eb in t10[1:]:
    acc0, s0 = tablo[eb]
    fark = acc - acc0
    se = np.sqrt((s ** 2 + s0 ** 2) / n_tohum)      # iki ortalamanın farkının standart hatası
    karar = "belirgin" if abs(fark) >= 2 * se else "gürültü içinde"
    cubuk.append((ad, fark, 2 * se, karar))
    print(f"{ad:19s} fark={fark:+.2f}  2*SE={2 * se:.3f}  -> {karar}")
toplam = tablo["separate d.s. conv"][0] - tablo["enhanced recipe"][0]
print(f"reçeteden ConvNeXt-T'ye toplam: {toplam:+.2f} puan; reçetenin katkısı: {78.82 - 76.13:+.2f} puan")

fig, ax = plt.subplots(figsize=(7.5, 4.2))
y = np.arange(len(cubuk))
farklar = np.array([c[1] for c in cubuk])
hata = np.array([c[2] for c in cubuk])
renkler = ["#55A868" if c[3] == "belirgin" else "#C44E52" for c in cubuk]
ax.barh(y, farklar, xerr=hata, color=renkler, capsize=3)
ax.set_yticks(y, [c[0] for c in cubuk], fontsize=8)
ax.invert_yaxis()
ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel("top-1 farkı (puan), hata çubuğu = 2·SE (3 tohum)")
ax.set_title("ConvNeXt yol haritası: her adımın katkısı (yeşil belirgin, kırmızı gürültü içinde)", fontsize=9)
fig.tight_layout()
fig.savefig(CIKTI / "0004_convnext_adimlar.png", dpi=120)
plt.close(fig)

# ---------------------------------------------------------------- 3
print("\n=== 3. Üçüncü geçiş: OC-SORT'u sanal olarak yeniden kurma ===")
sigma, n = 1.0, 200_000                     # konum gürültüsü 1 piksel
for dt in (1, 3):
    u0 = 100 + rng.normal(0, sigma, n)      # gerçek konum 100, iki bağımsız ölçüm
    u1 = 100 + 2 * dt + rng.normal(0, sigma, n)   # gerçek hız 2 piksel/kare
    hiz = (u1 - u0) / dt                    # Denklem 4
    kuram = np.sqrt(2) * sigma / dt
    goreli = abs(hiz.std() - kuram) / kuram
    print(f"dt={dt}: ölçülen std={hiz.std():.4f}  kuram sqrt(2)*sigma/dt={kuram:.4f}  "
          f"göreli hata={100 * goreli:.2f}%  {'geçti' if goreli < 0.01 else 'KALDI'} (eşik 1%)")

t1, t2 = 10, 13
z1, z2 = np.array([100.0, 50.0]), np.array([130.0, 62.0])
for t in range(t1 + 1, t2):
    z = z1 + (t - t1) / (t2 - t1) * (z2 - z1)   # sabit hız varsayımıyla sanal gözlem
    print(f"sanal gözlem t={t}: {z}")

# ---------------------------------------------------------------- 4
print("\n=== 4. Hesap bütçesi: GPU saati = E * N / (v * 3600) ===")
print("v (saniyede görüntü) VARSAYIMDIR; ilk deneyde ölçülüp yerine konur.")
planlar = [
    # (iş, epoch E, görüntü N, varsayılan v)
    ("RT-DETR-R50 6x (72 epoch)", 72, 118_000, 25),
    ("RT-DETR-R50 1x (12 epoch)", 12, 118_000, 25),
    ("RT-DETR-R50 değerlendirme", 1, 5_000, 50),
    ("ConvNeXt-T 300 epoch", 300, 1_200_000, 400),
    ("ConvNeXt-T değerlendirme", 1, 50_000, 1000),
    # DanceTrack-val: 25 video x 52,9 sn x 20 FPS ~ 26 450 kare (DanceTrack, Tablo 1; tahmin)
    ("OC-SORT YOLOX tespiti (val)", 1, 26_450, 25),
    ("MOTIP değerlendirme (val)", 1, 26_450, 20),
]
for is_adi, E, N, v in planlar:
    saat = E * N / (v * 3600)
    print(f"{is_adi:27s} E={E:3d} N={N:>9,d} v={v:4d}  ->  {saat:8.2f} GPU saati")
print(f"OC-SORT izleyici: eğitim yok; CPU'da 700 FPS ile {26_450 / 700:.0f} saniye (tespit hariç).")

# ---------------------------------------------------------------- 5
print("\n=== 5. Karşılaştırma tablosu (Markdown) ===")
satirlar = [
    ["ConvNeXt", "CVPR 2022", "omurga, sınıflama", "ImageNet-1K top-1",
     "82,1 (T)", "var / var", "ölçüm ve tasarım taraması"],
    ["RT-DETR", "CVPR 2024", "gerçek zamanlı tespit", "COCO val2017 AP",
     "53,1 (R50)", "var / var", "yeni sistem"],
    ["OC-SORT", "CVPR 2023", "çoklu nesne takibi", "DanceTrack HOTA",
     "54,6 (test)", "var / ByteTrack YOLOX", "çözümleme + yöntem"],
]
print(md_tablo(["makale", "yer", "görev", "ana ölçüt", "hedef sayı", "kod / ağırlık", "kategori"],
               satirlar))
print("\nPNG: 0004_okuma_suresi.png, 0004_convnext_adimlar.png")
```

Gerçek çıktı:

```
=== 1. Okuma süresi günlüğü (ÖRNEK kayıt, gerçek ölçüm değil) ===
ConvNeXt  geçişler=(9, 55, 150) toplam=214 dk (3.57 sa)  -> aralıkta
RT-DETR   geçişler=(12, 70, 210) toplam=292 dk (4.87 sa)  -> 1. geçiş 12 dk, aralık 5-10; 2. geçiş 70 dk, aralık 0-60
OC-SORT   geçişler=(8, 50, 240) toplam=298 dk (4.97 sa)  -> aralıkta
üç makale toplamı: 804 dk = 13.40 saat

=== 2. İkinci geçiş: tablodan iddia denetimi ===
-- RT-DETR Tablo 3 (AP %, parametre M, gecikme ms) ile Bölüm 5.2 metni --
B   - A  : dAP=+1.9 (metin +1.9)  gecikme +54.2% (metin +54%)  uyuyor
C   - B  : dAP=+0.7 (metin +0.7)  gecikme +19.8% (metin +20%)  uyuyor
D   - C  : dAP=+0.8 (metin +0.8)  gecikme -8.3% (metin -8%)  uyuyor
DS5 - D  : dAP=+0.4 (metin +0.4)  gecikme -35.2% (metin -35%)  uyuyor
E   - D  : dAP=+1.5 (metin +1.5)  gecikme -23.8% (metin -24%)  uyuyor
E/D parametre artışı: 20.0% (metin +20%)
bütün iddialar (eşik: AP 0.05, gecikme 0.5 puan): uyuyor
metnin seçmediği karşılaştırma E - DS5: dAP=+1.1  gecikme +17.7%
-- RT-DETR Tablo 4: oranlar ve metindeki yüzdeler --
Prop_cls artışı: 134%  Prop_both artışı: 123%  (Şekil 6 metni: 138% ve 120%)
Prop_cls artışı yuvarlama aralığı: 130% - 139%
Prop_both artışı yuvarlama aralığı: 118% - 129%
-- OC-SORT Tablo 5: bileşen başına HOTA farkı --
+ORU : MOT17-val +1.4   DanceTrack-val +0.7
+OCM : MOT17-val +0.1   DanceTrack-val +3.6
+OCR : MOT17-val +0.1   DanceTrack-val +0.0
-- ConvNeXt Tablo 10 (ResNet-50 rejimi, 3 tohum ortalama ± std) --
stage ratio         fark=+0.54  2*SE=0.114  -> belirgin
patchify stem       fark=+0.15  2*SE=0.223  -> gürültü içinde
depthwise conv      fark=-1.23  2*SE=0.227  -> belirgin
increase width      fark=+2.22  2*SE=0.095  -> belirgin
inverting dims      fark=+0.14  2*SE=0.042  -> belirgin
move up dw conv     fark=-0.72  2*SE=0.099  -> belirgin
kernel 5            fark=+0.43  2*SE=0.131  -> belirgin
kernel 7            fark=+0.22  2*SE=0.186  -> belirgin
kernel 9            fark=+0.00  2*SE=0.176  -> gürültü içinde
kernel 11           fark=-0.10  2*SE=0.145  -> gürültü içinde
ReLU->GELU          fark=+0.05  2*SE=0.229  -> gürültü içinde
fewer activations   fark=+0.65  2*SE=0.176  -> belirgin
fewer norms         fark=+0.14  2*SE=0.125  -> belirgin
BN->LN              fark=+0.06  2*SE=0.147  -> gürültü içinde
separate d.s. conv  fark=+0.50  2*SE=0.125  -> belirgin
reçeteden ConvNeXt-T'ye toplam: +3.15 puan; reçetenin katkısı: +2.69 puan

=== 3. Üçüncü geçiş: OC-SORT'u sanal olarak yeniden kurma ===
dt=1: ölçülen std=1.4156  kuram sqrt(2)*sigma/dt=1.4142  göreli hata=0.10%  geçti (eşik 1%)
dt=3: ölçülen std=0.4707  kuram sqrt(2)*sigma/dt=0.4714  göreli hata=0.16%  geçti (eşik 1%)
sanal gözlem t=11: [110.  54.]
sanal gözlem t=12: [120.  58.]

=== 4. Hesap bütçesi: GPU saati = E * N / (v * 3600) ===
v (saniyede görüntü) VARSAYIMDIR; ilk deneyde ölçülüp yerine konur.
RT-DETR-R50 6x (72 epoch)   E= 72 N=  118,000 v=  25  ->     94.40 GPU saati
RT-DETR-R50 1x (12 epoch)   E= 12 N=  118,000 v=  25  ->     15.73 GPU saati
RT-DETR-R50 değerlendirme   E=  1 N=    5,000 v=  50  ->      0.03 GPU saati
ConvNeXt-T 300 epoch        E=300 N=1,200,000 v= 400  ->    250.00 GPU saati
ConvNeXt-T değerlendirme    E=  1 N=   50,000 v=1000  ->      0.01 GPU saati
OC-SORT YOLOX tespiti (val) E=  1 N=   26,450 v=  25  ->      0.29 GPU saati
MOTIP değerlendirme (val)   E=  1 N=   26,450 v=  20  ->      0.37 GPU saati
OC-SORT izleyici: eğitim yok; CPU'da 700 FPS ile 38 saniye (tespit hariç).

=== 5. Karşılaştırma tablosu (Markdown) ===
| makale | yer | görev | ana ölçüt | hedef sayı | kod / ağırlık | kategori |
|---|---|---|---|---|---|---|
| ConvNeXt | CVPR 2022 | omurga, sınıflama | ImageNet-1K top-1 | 82,1 (T) | var / var | ölçüm ve tasarım taraması |
| RT-DETR | CVPR 2024 | gerçek zamanlı tespit | COCO val2017 AP | 53,1 (R50) | var / var | yeni sistem |
| OC-SORT | CVPR 2023 | çoklu nesne takibi | DanceTrack HOTA | 54,6 (test) | var / ByteTrack YOLOX | çözümleme + yöntem |

PNG: 0004_okuma_suresi.png, 0004_convnext_adimlar.png
```

Satır satır açıklama:

- **Baş kısım.** `matplotlib.use("Agg")` ekran olmadan PNG çizer. `sys.stdout.reconfigure(encoding="utf-8")` Windows konsolunda Türkçe harfleri bozmaz. `CIKTI` betiğin yanındaki `cikti/` klasörüdür. `np.random.default_rng(4)` tek tohumdur; 3. bölümün sayıları her koşuda aynıdır.
- **`md_tablo`.** Başlık satırını, `|---|` ayracını ve gövdeyi birleştirip Markdown tablosu döndürür. `tabulate` paketi kurulu değil; on satırlık yardımcı yeterlidir.
- **1. bölüm.** `ARALIK` Keshav'ın aralıklarıdır (Ölçüt 1). `gunluk` örnek kayıttır; kendi sürelerinle değiştir. Döngü her geçişi aralıkla karşılaştırır ve dışarıda kalanı yazar. `barh` ile yığılmış çubuk çizilir: `left=sol` bir önceki geçişin bittiği yerdir. 15 dakikadan kısa çubuğun değeri çubuğa sığmaz; etiket çubuğun üstüne yazılır. Kesikli çizgi yeni okurun üst sınırıdır: 10 + 60 + 300 = 370 dk.
- **2. bölüm, RT-DETR.** `t3` Tablo 3'ün sayılarıdır. `iddialar` metindeki beş cümledir. Her çift için `d_ap` puan farkı, `d_gec` Ölçüt 2'deki göreli değişimdir. Eşikler: AP 0,05 puan, gecikme 0,5 yüzde puanı (tam sayıya yuvarlamanın payı). Son satır metnin seçmediği E-DS5 çiftidir. Tablo 4 satırı oran artışını hesaplar; ardından iki ondalığa yuvarlamanın izin verdiği artış aralığını yazar (±0,005).
- **2. bölüm, OC-SORT.** `zip(t5, t5[1:])` ardışık satır çiftlerini verir; her bileşenin katkısı bir önceki satıra göre farktır.
- **2. bölüm, ConvNeXt.** `t10` her adımın doğruluğu, std'si ve *ebeveyn* adımıdır. Ebeveyn önemlidir: çekirdek 9 ve 11 benimsenmeyen dallardır; "ReLU→GELU" çekirdek 7 üstüne kurulur (Şekil 2'de taralı çubuklar). `se` Ölçüt 3'teki standart hatadır; karar |Δ| ≥ 2 SE kuralıdır. Grafik farkı ve 2 SE hata çubuğunu çizer.
- **3. bölüm.** Gerçek konum 100, gerçek hız 2 piksel/kare. İki bağımsız gürültülü ölçüm üretilir; Denklem 4 ile hız hesaplanır; ölçülen standart sapma √2 *σ*/Δ*t* ile karşılaştırılır. Eşik %1 göreli hatadır. Sonra Denklem 6'nın sabit hız biçimiyle sanal gözlemler yazılır.
- **4. bölüm.** Ölçüt 4'teki *H* = *EN*/(3600 *v*). OC-SORT satırı yalnız YOLOX tespit çıkarımıdır; MOTIP satırı resmî ağırlıkla değerlendirmedir. Son satır izleyicinin CPU süresidir. `{N:>9,d}` sayıyı binlik ayraçla sağa yaslar.
- **5. bölüm.** Karşılaştırma tablosunun Markdown hâli; README'ye ya da notlara yapıştırılır.

**Doğrulama özeti.** RT-DETR metnindeki beş iddianın beşi tablo ile uyuyor. Tablo 4 artışları %134 ve %123 (metin %138 ve %120). OC-SORT Denklem 4'ün benzetimi göreli hata %0,10 ve %0,16 ile geçti (eşik %1). Yuvarlama aralıkları %130-%139 ve %118-%129; metnin sayıları bu aralıklarda. ConvNeXt'in on beş adımından beşi gürültü içinde. Bütçeler elle örnekle aynı: 94,40, 15,73, 250,00, 0,29 ve 0,37 GPU saati.

![Üç makale için geçiş başına okuma süresi, yığılmış çubuk](gorsel/k4-sek-04.png)

*Şekil 4a. Örnek süre günlüğü. Üçüncü geçiş toplamın büyük kısmıdır. Kesikli çizgi Keshav'a göre yeni bir okurun üç geçişlik üst sınırıdır (370 dk). Dar çubukların değeri çubuğun üstünde yazılıdır.*

![ConvNeXt yol haritasında her adımın doğruluk farkı ve iki standart hata çubuğu](gorsel/k4-sek-05.png)

*Şekil 4b. ConvNeXt Tablo 10'un ikinci geçiş çözümlemesi. Kırmızı adımlarda fark 2 SE'den küçüktür: "patchify stem", çekirdek 9, çekirdek 11, ReLU→GELU, BN→LN.*

#### Okuma notu şablonu (Markdown)

Her makale için bir dosya aç ve bu şablonu doldur. Süreleri okurken yaz, sonra değil.

```
# <Makale adı> — <yer, yıl>
arXiv: <kimlik> | kod: <depo> | ağırlık: var/yok | yer doğrulaması: <kaynak>

## Süre günlüğü (dakika)
| geçiş | başlangıç | bitiş | dakika | Keshav aralığı | aşım nedeni |
|---|---|---|---|---|---|
| 1 | | | | 5-10 | |
| 2 | | | | ≤ 60 | |
| 3 | | | | 60-300 | |

## 1. geçiş
- Kategori:
- Bağlam:
- Doğruluk (varsayımlar):
- Katkı:
- Açıklık:
- Karar: devam / ele (neden)

## 2. geçiş
- [ ] Her şekilde eksen adı ve birimi var mı?
- [ ] Hata çubuğu ya da tohum sayısı var mı?
- [ ] Metindeki her sayısal iddia tablodan yeniden hesaplandı mı? (fark ya da 100(b/a-1))
- [ ] Metnin seçmediği satır çiftlerine bakıldı mı?
- [ ] Hedef sayı hangi tabloda, hangi kümede (val/test)?
- Okunacak kaynaklar:

## 3. geçiş
- Sanal yeniden kurulan formül / adım ve sonucu:
- Örtük varsayımlar:
- Eksik deneyler:

## Bir sayfalık özet
- Sorun:
- Fikir:
- Formül (denklem no):
- Sonuç (tablo no):
- Zayıf yan:

## Yeniden üretme planı
- Kod ve ağırlık durumu:
- Veri:
- Hesap bütçesi: H = E*N/(3600*v); v varsayımı = ; değerlendirme / kısa / tam:
- Hedef sayı (tablo no):
- İlk deney:
```

### Sık yapılan hatalar

**Hata 1: Metnin karşılaştırmasını tek gerçek sanmak.** Belirti: özete "E varyantı gecikmeyi %24 düşürür" yazılır. Neden: yazar referans satırı seçer (RT-DETR'de D). Düzeltme: tablodaki öteki çiftlere de bak; E ile DS5 karşılaştırmasında gecikme %17,7 artar.

**Hata 2: Tohum gürültüsü içindeki farkı katkı diye yazmak.** Belirti: "BN→LN 0,06 puan kazandırır" cümlesi özete girer. Neden: 3 tohumla 2 SE = 0,147; fark bunun altında. Düzeltme: Ölçüt 3'teki kaba elemeyi uygula; şüpheliyi "gürültü içinde" diye işaretle; kesin karar için Ders 9.2, Konu 4.

**Hata 3: Hedef sayıyı yanlış tablodan ya da yanlış kümeden almak.** Belirti: OC-SORT'u DanceTrack-val'de çalıştırıp test sayısı 54,6 ile karşılaştırmak. Neden: test sayısı Tablo 3'te, doğrulama sayısı (52,1) Tablo 5'tedir. ConvNeXt-T için de Tablo 1 (82,1) ile Tablo 10 (81,97) farklıdır. Düzeltme: planda hedef sayının yanına tablo numarasını ve kümeyi yaz.

**Hata 4: Bütçeyi makalenin donanımından kopyalamak.** Belirti: "makale 4 GPU ile eğitti, ben de bir haftada bitiririm" planı. Neden: makale GPU saatini vermez; throughput senin GPU'nda, batch boyutunda ve duyarlık ayarında farklıdır. ConvNeXt'in batch 4096'sı tek GPU'ya sığmaz. Düzeltme: *v*'yi varsayım olarak yaz, ilk deneyde ölç, *H*'yi yeniden hesapla.

**Hata 5: FPS'yi koşulundan koparmak.** Belirti: "OC-SORT 700 FPS, gerçek zamanlı sistem kurarım." Neden: bu sayı tespit hariçtir. RT-DETR'nin 108 FPS'i T4 + TensorRT FP16 içindir. Düzeltme: hızı her zaman donanım, duyarlık ve kapsam (tespit dahil mi) ile birlikte yaz.

**Hata 6: Süreyi sonradan tahmin etmek.** Belirti: günlükte bütün geçişler tam 10, 60, 60 dakika. Neden: süre okuma bitince hatırlanarak yazılmış. Düzeltme: geçişin başında ve sonunda saati yaz; aşım nedenini aynı anda not et.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Keshav'a göre birinci geçişin sonunda yanıtlanması gereken beş soru hangileridir?

a) Sorun, fikir, formül, sonuç, zayıf yan

b) Kod, ağırlık, veri, bütçe, hedef sayı

c) Kategori, bağlam, doğruluk, katkı, açıklık

d) Başlık, özet, giriş, sonuç, kaynakça

**Soru 2.** RT-DETR Tablo 3: DS5 gecikmesi 7,9 ms, E gecikmesi 9,3 ms. E'nin DS5'e göre göreli gecikme değişimi kaçtır?

a) +17,7%

b) −15,1%

c) +1,4%

d) −23,8%

**Soru 3.** İki adımın 3 tohumlu sonuçları 81,41 ± 0,09 ve 81,47 ± 0,09. Ölçüt 3'teki kaba elemeye göre karar nedir?

a) Belirgin; fark 0,06 pozitif

b) Belirgin; fark std'den küçük olsa da ortalama arttı

c) Karar verilemez; std'ler eşit

d) Gürültü içinde; 0,06 < 2 SE ≈ 0,147

**Soru 4.** *E* = 12 epoch, *N* = 118 000 görüntü, ölçülen *v* = 25 görüntü/saniye. GPU saati kaçtır?

a) 1,31

b) 15,73

c) 94,40

d) 56 640

**Soru 5.** OC-SORT Denklem 4'e göre Δ*t* 1'den 3'e çıkınca hız gürültüsünün *standart sapması* nasıl değişir?

a) Değişmez; gürültü konuma bağlıdır

b) 9'da birine iner

c) 3'te birine iner

d) √3'te birine iner

### Kendin yap

1. **Yakın tarihli makaleyle tekrarla.** En son CVPR kabul listesinden kendi alanında (tespit, takip, video) bir makale seç. Yerini CVF Open Access ya da resmî kabul listesinden doğrula. Şablonu baştan sona doldur. Süreni ölç ve bu dersteki örnek kayıtla karşılaştır. **Cevap ipucu:** Seçim tablosunu yeniden kur: beş ölçütün her birine evet/hayır yaz. Yeni makalede ağırlık yoksa "Kod" ölçütü 0 olur ve plan pahalanır; bunu planın risk satırına yaz. Süre kayıtları bu ders gibi dakika cinsinden, geçiş başına olmalı. Kodun 1. bölümündeki `gunluk` sözlüğüne kendi sürelerini ekleyip betiği çalıştır; aralık dışı geçişler otomatik listelenir.
2. **Eksik deneyi tasarla.** OC-SORT'un eksik deneyi: *λ* taraması (Denklem 8). Bir deney matrisi yaz: hangi değerler, hangi veri kümesi, hangi ölçüt, kaç koşu? Sabit tutulanları listele. **Cevap:** Değerler: *λ* ∈ {0; 0,05; 0,1; 0,2; 0,4; 0,8} (0 kontrol koşuludur: OCM kapalı). Veri: DanceTrack-val ve MOT17-val (makalenin ablation kümeleri; test kümesi karar için kullanılmaz). Ölçüt: HOTA, AssA, IDF1. Sabitler: aynı YOLOX tespitleri, Δ*t* = 3, IoU eşiği 0,3, tespit güven eşiği 0,6, ORU ve OCR açık. Koşu: izleyici belirlenimcidir; tohum tekrarı bilgi vermez. Belirsizlik için dizi düzeyinde bootstrap gerekir (Ders 9.2, Konu 4). Bütçe: GPU yok; tespitler bir kez üretilir, altı koşu CPU'da. Beklenti önceden yazılır: DanceTrack'te 0'dan 0,2'ye artış, sonra düzlük ya da düşüş; MOT17'de neredeyse düz (Tablo 5'te OCM'nin katkısı +0,1).
3. **Medium yazısı.** Başlık: "Makale Okuyorum: OC-SORT — Kalman filtresi örtülmede neden yolunu kaybeder?" Elle örnekteki yedi maddelik planı ve örnek yazıyı model al; yazıyı kendi cümlelerinle, kendi benzetim sayılarınla yaz. Üç şekil fikri: (1) Şekil 2'nin sadeleştirilmiş hâli, (2) Δ*t*'ye karşı hız gürültüsü eğrisi √2 *σ*/Δ*t* ve benzetim noktaları, (3) Tablo 3'ten SORT, ByteTrack ve OC-SORT satırları PNG tablo olarak. **Cevap ipucu:** Yazı tek bir fikri taşır: tahmine değil gözleme güven. Formül bölümü bir satırdan uzun olmamalı. "Zayıf yan" bölümü yazının güvenilirliğini artırır; ikinci geçişteki notlarından (OCR katkısı 0,1 / 0,0; *λ* taranmamış) al. Kendi benzetim sayıların (1,4156 ve 0,4707) yazıyı makale özetinden ayırır. Başlık 100 karakterin altındadır; önizleme kesilmez.

## Cevaplar

### Konu 1: Üç geçişli makale okuma

#### Önce hatırla

**Soru 1.** Hayır. Makalenin Algoritma 2'sinde sönüm *c*ₜ*λ* *θ*ₜ₋₁'dir; temel öğrenme oranı *α* ile çarpılmaz. PyTorch sönümü `lr` ile çarpar: *ηλ* *θ*ₜ₋₁. Eşitlik için `λ_(PyTorch) = λ_(makale)/α` gerekir. Bu derste aynı sorunun genel hâlini göreceğiz: makaledeki denklem ile koddaki satır her zaman aynı değildir.

**Soru 2.** Genellikle üç tohumun (seed) standart sapmasıdır (*s*). Ortalamanın belirsizliği ise standart hatadır: *s*/√*n* = 0,14/√3 ≈ 0,081. İkisi farklı niceliklerdir. Makale hangisini yazdığını ve *s*'yi *n* ile mi *n* − 1 ile mi böldüğünü söylemezse, okur bunu not eder.

**Soru 3.** Bilinmez. Fark reçeteden de gelebilir. ConvNeXt makalesi bunu ölçtü: yalnız eğitim reçetesini modernleştirmek ResNet-50'yi %76,1'den %78,8'e çıkardı (+2,7; Bölüm 2.1). Adil karşılaştırma için iki model aynı reçeteyle eğitilir. Bu derste buna "temel çizgi denetimi" diyeceğiz.

#### Kendini sına

**Soru 1: c)** Doğru: ispat gibi ayrıntılar birinci geçişte atlanır; ikinci geçişte bile "ispatları yok say" denir. Ayrıntılı doğrulama üçüncü geçişin işidir. Diğer üç seçenek Bölüm 2.1'deki dört adımın üçüdür.

**Soru 2: b)** Doğru: Keshav doğruluğu "varsayımlar geçerli görünüyor mu?" diye tanımlar. Kategori makalenin türünü, katkı ana katkıları, açıklık yazımın kalitesini sorar.

**Soru 3: d)** Doğru: `SE_Δ = √(0,14^2/3 + 0,08^2/3) = 0,0931`, *z* = 0,22/0,0931 = 2,36. *s*ₙ ise çarpan √(3/2) ile *z* = 1,93. Farkı tek bir standart sapmayla karşılaştırmak ya da aralık çakışmasına bakmak yanlış ölçüttür; doğru test Ders 0008'dedir.

**Soru 4: a)** Doğru: içerme-dışarma ile 40 + 30 + 50 − (10 + 8 + 12) + 5 = 120 − 30 + 5 = 95. 120 kesişimleri hiç çıkarmaz; 90 üçlü kesişimi geri eklemeyi unutur; 85 üçlü kesişimi bir kez daha çıkarır.

**Soru 5: c)** Doğru: kalan = 300 − 2·60 − 1·120 = 60 dk; *n*₁ = ⌊60/10⌋ = 6. Koşul 6 ≥ 2 sağlanır. 30, derin okumayı hesaba katmaz; 18, *t*₃'ü saymaz: (300 − 120)/10.

### Konu 2: Makale takip kaynakları

#### Önce hatırla

**Soru 1.** Keshav'ın beş sorusu (Bölüm 2.1): kategori (ne tür bir makale: ölçüm makalesi mi, var olan sistemin analizi mi, araştırma prototipinin tanımı mı?), bağlam (hangi makalelerle ilgili, hangi kurama dayanıyor?), doğruluk (varsayımlar geçerli görünüyor mu?), katkı (ana katkılar ne?), açıklık (iyi yazılmış mı?). Bu derste birinci geçişi *hangi* makaleye yapacağını seçmeyi öğreniyoruz. Takip sistemi birinci geçişten önce gelen süzgeçtir.

**Soru 2.** Birinci geçiş 5-10 dakika, ikinci geçiş en çok 1 saat sürer (Keshav, Bölüm 2.1 ve 2.2). Haftalık okuma bütçen sınırlıdır. Bu yüzden bir makaleye birinci geçişi bile yapmadan önce daha ucuz bir süzgeç gerekir: başlık ve özet taraması. Bu derste o süzgecin süresini hesaplayacağız.

**Soru 3.** Bir akademik arama motoru ve iyi seçilmiş anahtar kelimelerle üç-beş yakın tarihli makale bulunur. Her birine bir geçiş yapılır. Kaynakçalardaki ortak atıflar ve tekrar eden yazar adları anahtar makaleleri ve araştırmacıları gösterir (Keshav, Bölüm 3). Bu ders aynı fikri sürekli hâle getirir: anahtar kelimeyle her gün yeni makaleyi yakalamak.

#### Kendini sına

**Soru 1: c)** Doğru: arXiv'in kimlik kuralına göre sürüm eki yoksa kimlik en son sürümü gösterir. Bu yüzden okuduğun sürümü (ör. v2) notuna yazarsın. arXiv hangi sürümün kabul edilen sürüm olduğunu bilmez; yorum alanı yazarın beyanıdır.

**Soru 2: b)** Doğru: aralık 5, yani hakemler anlaşamamış. Üst değerlendirme hangi itirazın belirleyici olduğunu söyler; en düşük puanlı hakemin itirazları ve yazar yanıtı, sayılara güvenmeden önce kapatman gereken açıkları gösterir. Ret, yöntemin yanlış olduğunu kanıtlamaz; ortalama ise anlaşmazlığı gizler.

**Soru 3: d)** Doğru: *P* = |*S* ∩ *I*|/|*S*| = 3/4 = 0,75; *R* = |*S* ∩ *I*|/|*I*| = 3/3 = 1,00. Bu, elle örnekteki *K*₂ durumudur. İlk seçenek iki oranın paydalarını karıştırır.

**Soru 4: a)** Doğru: alan adı Hugging Face Trending Papers'a yönlendirildi; makale-kod listesi orada sürdü, ama görev bazlı kıyaslama tabloları ve `paperswithcode.com/sota/…` bağlantıları kayboldu. arXiv, Hub ve OpenReview ayrı sistemlerdir; etkilenmediler.

**Soru 5: c)** Doğru: *T* = 21·(3 + 20) = 483 s. Başlıkları gözle taramak tek başına 200·3 = 600 s sürer; üstüne her özet bütçeyi aşırır (ilk seçenek 1000 s, son seçenek 700 s). Hepsini okumak 4600 s'dir.

### Konu 3: Konferanslar ve hakem süreci

#### Önce hatırla

**Soru 1.** Kategori, bağlam, doğruluk, katkı, açıklık (Keshav 2007, Bölüm 2.1). Keshav aynı bölümde bir uyarı da yapar: hakemlerin çoğu makaleye tek geçiş yapar; tek geçişte ana fikir anlaşılmazsa makale büyük olasılıkla reddedilir. Bu ders o hakemin çalıştığı düzeni anlatır.

**Soru 2.** Hayır. arXiv ön baskı (preprint) sunucusudur; makale hakemsiz yayımlanır. Bu derste bunun bir sonucunu göreceğiz: CVPR, arXiv'e koymayı anonimlik ihlali saymaz; ama arXiv sürümü "yayın" da sayılmaz.

**Soru 3.** Hakem yorumları, puanlar, yazar yanıtları ve alan başkanının meta değerlendirmesi. Bazı konferanslarda reddedilen makalenin değerlendirmesi de görülür. Bu derste hangi konferansın neyi açtığını ayrıntıyla göreceğiz.

#### Kendini sına

**Soru 1: b)** Doğru: AoE = UTC−12. `t_TSİ = t − (−12) + 3 = t + 15` saat. 23: 59 + 15 = 38: 59, yani ertesi gün 14:59. 02:59 UTC−12 yerine UTC hesabıdır; 08:59 farkı ters yönde uygular.

**Soru 2: c)** Doğru: ICCV iki yılda bir ve tek yıllarda yapılır (ICCV 2025). ECCV çift yıllarda yapılır (ECCV 2026). 2027 tek yıl olduğu için ICCV beklenir. Tarihini yine resmî sayfadan doğrula.

**Soru 3: a)** Doğru: *D* = 2*p*(1 − *p*) = 2·0,25·0,75 = 0,375. Yüzde 6,25 iki kurulun da kabul etme olasılığıdır (*p*²). Yüzde 50, kararların yarı yarıya ayrıldığı yanlış sezgisidir. Yüzde 25 yalnız *p*'dir.

**Soru 4: d)** Doğru: CVPR arXiv'e koymayı ihlal saymaz. Teşekkür bölümündeki kimlik bilgisi, yanıtta kurumu açan kod bağlantısı (yanıtta dış bağlantı zaten yasaktır) ve makaleyi "CVPR'a gönderildi" diye anmak kurala aykırıdır.

**Soru 5: b)** Doğru: TMLR'nin iki sorusu doğruluk ve ilgi/açıklıktır. TMLR teknik doğruluğu öznel önem yargısının önüne koyar. Yenilik ya da "en iyi sonuç" ölçüt değildir.

### Konu 4: Proje: üç CVPR makalesini Keshav yöntemiyle okumak

#### Önce hatırla

**Soru 1.** Birinci geçiş 5-10 dakika, ikinci geçiş en çok 1 saat, üçüncü geçiş yeni okurda 4-5 saat, deneyimli okurda yaklaşık 1 saattir (Keshav, Bölüm 2.1-2.3). Beş soru: kategori (category), bağlam (context), doğruluk (correctness), katkı (contributions), açıklık (clarity). Bu derste her makale için bu beş sorunun yanıtını yazacaksın.

**Soru 2.** Kodu var mı? Ölçüm adil mi? Kendi problemimle ilgisi var mı? Bu derste ağırlık ayrı bir evet/hayır sorusu olur (Ders 9.1, Konu 2'de "Kod var mı?" ölçütünün 2 puanlık düzeyiydi: eğitim kodu ve ağırlık açık). Ağırlık yoksa yeniden üretme planı çok pahalıya çıkar.

**Soru 3.** Konferansın resmî kabul listesinden ve CVF Open Access sayfasından. Atölye bildirileri ayrı listelenir. arXiv sayfası yer bilgisini vermeyebilir; yazarın beyanı tek başına yeterli değildir. Bu derste yer bilgisi her makalenin resmî kod deposundaki README satırından alındı; sen CVF Open Access listesinden de doğrula.

#### Kendini sına

**Soru 1: c)** Doğru: beş soru kategori, bağlam, doğruluk, katkı ve açıklıktır (Keshav, Bölüm 2.1). İlk seçenek bir sayfalık özetin alanlarıdır; ikincisi yeniden üretme planının alanlarıdır; dördüncüsü birinci geçişte okunan kısımlardır.

**Soru 2: a)** Doğru: 100(9,3/7,9 − 1) = 100(1,1772 − 1) = +17,7%. −15,1% ters yöndür (7,9/9,3 − 1). 1,4 ms mutlak farktır, yüzde değildir. −23,8% metnin seçtiği E-D çiftidir.

**Soru 3: d)** Doğru: SE = √((0,0081 + 0,0081)/3) = √(0,0054) = 0,0735; 2 SE = 0,147. Fark 0,06 bunun altındadır. Pozitif ortalama farkı tek başına katkı göstermez. Std'lerin eşit olması kararı engellemez.

**Soru 4: b)** Doğru: 12·118 000 = 1 416 000; 25·3600 = 90 000; 1 416 000/90 000 = 15,73. 94,40 72 epoch'luk 6× ayardır. 56 640 saniye cinsinden değerdir (1 416 000/25); saate çevrilmemiştir. 1,31 epoch sayısı unutulmuş hâlidir: 118 000/(25·3600) = 1,31.

**Soru 5: c)** Doğru: standart sapma √2 *σ*ᵤ/Δ*t*; Δ*t* 3 katına çıkınca 3'te birine iner (1,4142 → 0,4714). 9'da biri varyansın değişimidir. Varsayım: iki konum gürültüsü bağımsızdır.

## Ders özeti

- Birinci geçiş 5-10 dakika, ikinci geçiş en çok 1 saat sürer. Haftada 420 dakikayla yeni okur 6 makaleye birinci geçiş yapar; deneyimli okur 24 makaleye yapar. ConvNeXt'te 5×5 → 7×7 farkı 3 tohumda *z* = 2,36'dır; *s* *n* ile bölünürse 1,93 olur. Üç kaynakçada ortak kaynak {*R*3}'tür.
- *K*₁ ile puanlama *P* = 2/3 ve *R* = 2/3 verir; "tracker" eklenince *P* = 3/4 ve *R* = 3/3 olur. Dört hakem puanı 8, 6, 5, 3 ise ortalama 5,5 ve standart sapma 1,803'tür. Eşik 3 ile *n* = 21 makale 8,05 dakikada okunur.
- CVPR 2025 kabul oranı yaklaşık 0,2208, CVPR 2026 yaklaşık 0,2541'dir. CVPR 2027 son tarihi ile ana oturum arası 218 gündür. 16 Kasım 23:59 AoE son tarihi 17 Kasım 14:59 TSİ'dir. NeurIPS 2021'de tutarsız karar oranı *D* ≈ 0,23016, koşullu ret ≈ 0,507'dir.
- RT-DETR, OC-SORT ve ConvNeXt üç geçişle okunur. DanceTrack testinde OC-SORT 54,6, ByteTrack 47,3 HOTA alır. ResNet-50 76,13 → 78,82 (reçete) → 81,97 (ConvNeXt-T) olur. RT-DETR 6× ayar 94,4 GPU saati, ConvNeXt 250 GPU saati, OC-SORT 0,29 GPU saati sürer. Üç makalenin toplam okuma süresi 804 dakikadır.

## Gezinme

- Önceki ders: yok
- Sonraki ders: Derin Öğrenme 9.2 — Araştırma yönü, yeniden üretme ve deney tasarımı (yakında)
- Aşama dizini: [Derin Öğrenme 9 — Araştırma becerisi ve teknik yazarlık: dizin](https://rose-omer.github.io/ml-yol-haritasi/asama-9/index.html)
- Kod (depo): [https://github.com/rose-omer/ml-yol-haritasi](https://github.com/rose-omer/ml-yol-haritasi)

## Kaynaklar

Kaynak 1: [S. Keshav. How to Read a Paper. ACM SIGCOMM Computer Communication Review 37(3), s. 83-84, 2007](https://doi.org/10.1145/1273445.1273458) — Konu 1: Bölüm 2: üç geçiş (2.1 birinci geçiş ve beş C, 2.2 ikinci geçiş, 2.3 üçüncü geçiş); Bölüm 3: literatür taraması; Bölüm 4: deneyim. Konu 4: Bölüm 2.1 (birinci geçiş, beş soru), 2.2 (ikinci geçiş, şekil ve hata çubukları), 2.3 (üçüncü geçiş, sanal yeniden kurma), 3 (literatür taraması).

Kaynak 2: [Liu ve ark. A ConvNet for the 2020s (ConvNeXt)](https://arxiv.org/abs/2201.03545) — Konu 1: Bölüm 2.1 (eğitim reçetesi, 76,1 → 78,8), Bölüm 2.5 (çekirdek boyutu), Şekil 2; Ek A.1 (hiperparametreler), Ek C ve Tablo 10 (3 tohumlu ayrıntılı sonuçlar). Elle örnek 1'in verisi. Konu 4: Bölüm 2 ve Şekil 2 (yol haritası), Bölüm 3.1, Tablo 1, Tablo 10-11, Ek F; kod: [github.com/facebookresearch/ConvNeXt](https://github.com/facebookresearch/ConvNeXt).

Kaynak 3: [Liu ve ark. Swin Transformer](https://arxiv.org/abs/2103.14030) — Konu 1: ve [He ve ark. Masked Autoencoders Are Scalable Vision Learners (MAE)](https://arxiv.org/abs/2111.06377) — yalnız kaynakçaları (References) kod çıktısında veri olarak kullanıldı; MAE özeti alıştırma 1'in cevabıdır.

Kaynak 4: [Dodge ve ark. Show Your Work: Improved Reporting of Experimental Results (2019)](https://arxiv.org/abs/1909.03004) — Konu 1: Özet: yalnız test skoru karşılaştırma için yetersizdir; sonuç ayar bütçesine bağlıdır. Ayrıntısı Ders 0007-0008'de.

Kaynak 5: [arXiv API User's Manual](https://info.arxiv.org/help/api/user-manual.html) — Konu 2: temel adres `export.arxiv.org/api/query`; sorgu parametreleri (`search_query`, `id_list`, `start`, `max_results`, `sortBy`, `sortOrder`); alan önekleri ve bağlaçlar; Atom çıktısındaki `published`, `updated`, `arxiv:primary_category`, PDF bağlantısı; istekler arasında 3 saniye bekleme ve önbellek önerisi.

Kaynak 6: [Hugging Face Papers](https://huggingface.co/papers) — Konu 2: günlük makale listesi ve makale sayfaları; Trending Papers sekmesi; Papers with Code alan adının yönlendirildiği yer.

Kaynak 7: [OpenReview](https://openreview.net) — Konu 2: başvuru forum sayfaları: hakem değerlendirmeleri, yazar yanıtları, üst değerlendirme ve karar.

Kaynak 8:  — Konu 2: Keshav, S. How to Read a Paper. ACM SIGCOMM Computer Communication Review 37(3), 2007 — Bölüm 2.1 (birinci geçiş ve beş soru), Bölüm 3 (literatür taraması: üç-beş yakın tarihli makaleden başlama, ortak atıflar). Ders 0001'in kaynağı; bu derste takip sisteminin ürettiği makaleye uygulanır.

Kaynak 9:  — Konu 3: Keshav. How to Read a Paper. ACM SIGCOMM CCR 37(3), 2007 — Bölüm 2.1 (birinci geçiş; hakemin tek geçişi), Bölüm 3 (literatür taraması: en iyi konferansların bildiri kitapları).

Kaynak 10:  — Konu 3: CVPR resmî sitesi: [CVPR 2026 Dates](https://cvpr.thecvf.com/Conferences/2026/Dates), [CVPR 2027 Dates](https://cvpr.thecvf.com/Conferences/2027/Dates), [CVPR 2026 Author Guidelines](https://cvpr.thecvf.com/Conferences/2026/AuthorGuidelines) (anonimlik, sayfa sınırı, yanıt, çift başvuru, LLM, karşılıklı hakemlik), [CVPR 2026 Reviewer Guidelines](https://cvpr.thecvf.com/Conferences/2026/ReviewerGuidelines) (AC üçlüsü, arXiv kuralı), [CVPR 2025 Technical Program](https://cvpr.thecvf.com/Conferences/2025/News/Technical_Program) ve [CVPR 2026 Technical Program](https://cvpr.thecvf.com/Conferences/2026/News/Technical_Program) (başvuru ve kabul sayıları).

Kaynak 11:  — Konu 3: ICCV resmî sitesi: [ICCV 2025 Dates](https://iccv.thecvf.com/Conferences/2025/Dates) (HST son tarihleri, "biennial").

Kaynak 12:  — Konu 3: ECCV resmî sitesi: [ECCV ana sayfa](https://eccv.ecva.net/) (çift yıllar, Malmö), [ECCV 2026 Dates](https://eccv.ecva.net/Conferences/2026/Dates).

Kaynak 13:  — Konu 3: NeurIPS resmî sitesi: [NeurIPS 2026 Dates](https://neurips.cc/Conferences/2026/Dates), [NeurIPS 2025 Reviewer Guidelines](https://neurips.cc/Conferences/2025/ReviewerGuidelines) (puan, güven ve alt puan ölçekleri; yorumların açılması), [The NeurIPS 2021 Consistency Experiment](https://blog.neurips.cc/2021/12/08/the-neurips-2021-consistency-experiment) (882 çift makale, yüzde 23,0 tutarsızlık, yüzde 35,1 taban, yüzde 50,6).

Kaynak 14:  — Konu 3: ICLR resmî sitesi: [ICLR 2026 Dates](https://iclr.cc/Conferences/2026/Dates), [ICLR 2027 Dates](https://iclr.cc/Conferences/2027/Dates), [ICLR 2026 Author Guide](https://iclr.cc/Conferences/2026/AuthorGuide) (OpenReview'da açıklık, sayfa sınırı, karşılıklı hakemlik).

Kaynak 15:  — Konu 3: ICML resmî sitesi: [ICML 2026 Dates](https://icml.cc/Conferences/2026/Dates).

Kaynak 16:  — Konu 3: TMLR: [TMLR ana sayfa](https://jmlr.org/tmlr/) (sürekli başvuru, çift kör, OpenReview), [TMLR acceptance criteria](https://jmlr.org/tmlr/acceptance-criteria.html).

Kaynak 17:  — Konu 3: OpenReview: [openreview.net](https://openreview.net). Son tarih listeleri: [AI Deadlines](https://aideadlin.es/), [Hugging Face AI Deadlines](https://huggingface.co/spaces/huggingface/ai-deadlines) (yardımcı; bağlayıcı değil).

Kaynak 18: [Zhao ve ark. DETRs Beat YOLOs on Real-time Object Detection (RT-DETR), CVPR 2024](https://arxiv.org/abs/2304.08069) — Konu 4: Bölüm 3.1 ve Tablo 1 (NMS), Denklem 2-3, Tablo 2-5, Bölüm 6; kod: [github.com/lyuwenyu/RT-DETR](https://github.com/lyuwenyu/RT-DETR).

Kaynak 19: [Cao ve ark. Observation-Centric SORT (OC-SORT), CVPR 2023](https://arxiv.org/abs/2203.14360) — Konu 4: Bölüm 3.2.1 ve Denklem 4, Denklem 6-8, Bölüm 5.1, Tablo 3, 5, 6, 7; kod: [github.com/noahcao/OC\_SORT](https://github.com/noahcao/OC_SORT).

Takıldığın adımı yorumlara yaz; ders numarasını ve adımı belirt.
