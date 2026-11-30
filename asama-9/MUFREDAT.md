# Aşama 9 müfredatı — Araştırma becerisi ve teknik yazarlık

16 ders, 4 modül. Her ders `lessons/` altında tek HTML dosyasıdır. "Kapsam" satırındaki her madde derste yer alır; hiçbiri atlanmaz.

## Modül 1 — Makale okuma ve takip

### 0001-uc-gecisli-makale-okuma.html — Üç geçişli makale okuma
Kapsam: "How to Read a Paper" (Keshav, 2007) yöntemi; birinci geçiş (5-10 dakika): başlık, özet, giriş, bölüm başlıkları, sonuç, kaynakça taraması; birinci geçişin sonunda yanıtlanacak beş soru (kategori, bağlam, doğruluk, katkı, açıklık); ikinci geçiş (en çok 1 saat): şekil, tablo, eksen ve hata çubuğu okuma, okunmamış kaynakları işaretleme; üçüncü geçiş: makaleyi sanal olarak yeniden kurma, örtük varsayımları ve eksik deneyleri bulma; ML makalesine uyarlama: yöntem bölümünde denklem ile kod karşılığı, deney bölümünde temel çizgi ve ayar çabası denetimi; kaynakça üzerinden literatür taraması (üç makaleden başlayıp ortak kaynakları bulma); makale okuma notu şablonu: sorun, fikir, formül, sonuç, zayıf yan (Medium "Makale Okuyorum" dizisi biçimi); sık okuma hataları: özeti kabul edip tabloyu okumamak, ek (appendix) bölümünü atlamak; okuma kuyruğu ve haftalık okuma bütçesi. Kod: yok.

### 0002-makale-takip-kaynaklari.html — Makale takip kaynakları
Kapsam: arXiv: kategori (cs.CV, cs.LG, cs.CL), günlük liste, sürüm (v1, v2) ve hakemsiz ön baskı olmanın anlamı; arXiv kimliğinden PDF, kaynak ve sürüm geçmişi bulma; Hugging Face Daily Papers ve Trending Papers; Papers with Code'un Temmuz 2025'te kapanıp Hugging Face Trending Papers sayfasına yönlendirilmesi ve kıyaslama tablolarının kaybı; alphaXiv: makale üzerinde tartışma ve özet; OpenReview: hakem yorumları, puanlar ve yazar yanıtlarını okuma, kabul edilmemiş makalenin değerlendirmesi; bültenler ve bloglar: Ahead of AI, The Batch, Import AI, Yannic Kilcher videoları; takip düzeni: RSS ya da e-posta ile günlük 10 dakika tarama, haftalık seçim; filtreleme ölçütü: kodu var mı, ölçüm adil mi, kendi problemimle ilgisi; okuma kuyruğu ile not arşivini bağlama. Kod: arXiv API ile belirli kategorilerden anahtar kelime eşleşen yeni makaleleri çeken ve Markdown listesine yazan betik.

### 0003-konferanslar-hakem-sureci.html — Konferanslar ve hakem süreci
Kapsam: ML ve görü konferansları: CVPR, ICCV, ECCV, NeurIPS, ICLR, ICML; yıllık döngü: başvuru, hakem, yanıt (rebuttal), karar ve konferans ayları; ICCV'nin tek, ECCV'nin çift yıllarda yapılması; son tarih takibi (konferans sayfası ve AI Deadlines listesi), takvimin her yıl resmî sayfadan doğrulanması; çift kör hakem süreci ve anonimlik kuralları; hakem puanı ölçekleri ve alan başkanı (area chair) kararı; ana oturum, poster, sözlü sunum ve atölye (workshop) farkı; kabul oranlarının anlamı ve sınırı; OpenReview'da açık hakem süreci (ICLR, NeurIPS); dergi (TPAMI, IJCV, TMLR) ile konferans farkı; konferans bildirisini takip yolu: kabul listesi, öne çıkan makaleler, eğitim (tutorial) kayıtları. Kod: yok.

### 0004-proje-uc-cvpr-makalesi.html — Proje: üç CVPR makalesini Keshav yöntemiyle okumak
Kapsam: yakın tarihli CVPR bildirilerinden kendi alanına (tespit, takip, video) yakın üç makale seçimi ve seçim gerekçesi; her makale için birinci geçiş notu ve beş sorunun yanıtı; ikinci geçişte tablo ve şekil çözümlemesi; üçüncü geçişte sanal yeniden kurma ve eksik deney listesi; her makale için 1 sayfalık özet (sorun, fikir, formül, sonuç, zayıf yan); her makale için yeniden üretme planı: kod ve ağırlık durumu, veri, hesap bütçesi (GPU saati), hedef sayı, ilk deney; üç makalenin karşılaştırma tablosu; ölçülecek çıktılar: 3 özet, 3 plan, okuma süresi (geçiş başına dakika); bir makalenin Medium "Makale Okuyorum" yazısına dönüştürülmesi. Kod: yok.

## Modül 2 — Araştırma yönü, yeniden üretme ve deney tasarımı

### 0005-arastirma-yonu-gunluk.html — Araştırma yönü ve araştırma günlüğü
Kapsam: "You and Your Research" (Hamming, 1986): önemli problem listesi, açık kapı, cesaret ve problemi yeniden çerçeveleme; "An Opinionated Guide to ML Research" (Schulman, 2020): hedef odaklı ve fikir odaklı araştırma, problem seçme, kişisel gelişim; Schulman'ın araştırma günlüğü önerisi ve günlük şablonu (tarih, soru, deney, sonuç, sonraki adım); "A Survival Guide to a PhD" (Karpathy, 2016): problem seçimi, yazma, verimlilik; mühendis için uyarlama: üretim problemlerinden araştırma sorusu çıkarma; soru biçimi: "X koşulunda Y yöntemi Z metriğini ne kadar değiştirir"; küçük, hızlı deneyle başlama; haftalık gözden geçirme ve yön değiştirme ölçütü; bu yol haritasında aşama sonunda bir araştırma sorusu yazma alışkanlığı. Kod: yok.

### 0006-makale-yeniden-uretme.html — Makale yeniden üretme
Kapsam: yeniden üretme (reproduction) ile tekrarlama (replication) farkı; makaleden eksiksiz ayar çıkarma: mimari, veri ön işleme, artırma, eniyileyici, çizelge, batch, epoch, tohum sayısı; ek ve resmî kod arasında çelişki çıkınca karar kuralı; hesap bütçesi ve küçültülmüş deney (küçük veri, kısa eğitim) ile ilk doğrulama; hata ayıklama sırası: veri yükleme, başlangıç kaybı, tek batch ezberleme, resmî ağırlıkla değerlendirme (Aşama 3, Ders 0026'ya gönderme); hata ayıklama günlüğü: belirti, hipotez, deney, sonuç; değerlendirme kodunun ayrıca doğrulanması (resmî ağırlık ile makale sayısı); hedef sayıya uzaklığın raporlanması ve "yüzde kaç" hesabı; sık görülen kaynaklar: farklı değerlendirme protokolü, gizli ayrıntı, kütüphane sürümü; sonucu yazarlarla paylaşma ve sorun (issue) açma. Kod: yeniden üretme proje iskeleti: yapılandırma dosyası, tohum sabitleme (Aşama 3, Ders 0030'daki `tohum_sabitle`), hata ayıklama günlüğüne kayıt ekleyen yardımcı.

### 0007-deney-tasarimi-ablation.html — Deney tasarımı ve ablation
Kapsam: deneyin bir soruya bağlanması ve önceden yazılan beklenti; tek değişken kuralı: her koşulda yalnız bir öğe değişir; kontrol koşulu ve güçlü temel çizgi; ablation türleri: bileşen çıkarma, bileşeni basit karşılıkla değiştirme, hiperparametre taraması; toplamsal ve etkileşimli bileşenler, etkileşimde 2×2 tam faktöriyel tasarım; adil karşılaştırma: aynı hesap bütçesi, aynı ayar çabası, aynı değerlendirme kodu; doğrulama kümesinde karar, test kümesinde yalnız son ölçüm; ablation tablosu düzeni: satır sırası, temel çizgi satırı, fark sütunu, tohum sayısı (temeli Aşama 3, Ders 0030'da); Schulman'ın önerdiği hızlı deney döngüsü ve deney günlüğü; olumsuz sonucun raporlanması; deney matrisinin önceden yazılıp bütçelenmesi. Kod: deney matrisini YAML'dan üreten ve her koşul için ayrı çalışma klasörü açan betik; sonuçları ablation tablosuna (Markdown) çeviren betik.

### 0008-istatistiksel-karsilastirma.html — Deney sonuçlarının istatistiksel karşılaştırması
Kapsam: Ön koşul: Aşama 3, Ders 0030 (birden çok tohumla ortalama ve standart sapma). Tohum varyansının kaynakları ve tek tohumla verilen sonucun riski; standart sapma ile ortalamanın standart hatası farkı; t dağılımı ile güven aralığı; bootstrap güven aralığı: test örneklerini yeniden örnekleme algoritması; eşli (paired) karşılaştırma: aynı tohum ve aynı test örnekleri üzerinde fark (McNemar ve eşli bootstrap'a ilk giriş Aşama 2, Ders 0010'da; LLM ölçütlerinde kullanımı Aşama 7, Ders 0023'te); eşli t testi ve Wilcoxon işaretli sıra testi, hangisi ne zaman; etki büyüklüğü ve "istatistiksel olarak anlamlı ama önemsiz" farkı; çoklu karşılaştırma sorunu ve Holm düzeltmesi; kaç tohum gerekir: istenen güven aralığı genişliğinden tohum sayısı hesabı; mAP gibi küme düzeyi metrikte görüntü düzeyi bootstrap; sonuç raporu biçimi: ortalama ± güven aralığı, tohum sayısı, test adı. Kod: NumPy ve SciPy ile bootstrap güven aralığı, eşli t testi, Wilcoxon ve Holm düzeltmesi; iki model için 5 tohumlu yapay sonuçlarla örnek rapor.

### 0009-proje-makale-yeniden-uretme.html — Proje: bir makalenin ana sonucunu yeniden üretmek
Kapsam: 0004. dersteki üç plandan birinin seçimi; ana sonucun tek bir sayı olarak tanımı (ör. bir veri kümesinde mAP ya da top-1); resmî ağırlıkla değerlendirme kodunun doğrulanması; sıfırdan ya da resmî kodla eğitim; en az 3 tohum; ölçülecek çıktılar: hedef değerin yüzde kaçına ulaşıldığı, ortalama ± güven aralığı, GPU saati; ablation tablosu: makalenin ana bileşenlerinden en az ikisinin çıkarılması; hata ayıklama günlüğünden en önemli üç bulgu; sapmanın olası nedenleri listesi; Medium yazısı taslağı ("Bir Makaleyi Sıfırdan Yeniden Üretmek: Hata Ayıklama Günlüğü"). Kod: eğitim ve değerlendirme betikleri; 0008. dersteki istatistik yardımcılarıyla sonuç raporu; ablation tablosu üretimi.

## Modül 3 — Açık kaynak ve Kaggle

### 0010-acik-kaynak-katki.html — Açık kaynağa katkı
Kapsam: katkı yeri seçme: kullandığın kütüphane (ör. PyTorch, Ultralytics, ONNX Runtime, timm), "good first issue" etiketi; `CONTRIBUTING.md`, davranış kuralları ve katkı lisans sözleşmesi (CLA); çatallama (fork), dal, yukarı akış (upstream) ile eşitleme; iyi sorun (issue) raporu: en küçük yeniden üretim örneği, sürüm bilgisi, beklenen ve gözlenen davranış; çekme isteği (pull request): tek konu, küçük boyut, açıklama şablonu; test yazma ve projenin CI'ını yerelde çalıştırma; kod stili araçları (ör. `ruff`, `pre-commit`); hakem yorumuna yanıt verme ve isteği güncelleme; makale sonucunu açık kaynak koda ekleme: yöntemin ayrı modül olması, ölçüm betiği, belgeleme; kendi deposunu yayımlama: README, lisans, kurulum, örnek, ağırlık paylaşımı (Hugging Face Hub). Kod: küçük bir kütüphaneye eklenecek yöntem için modül, birim testi ve `pre-commit` yapılandırması örneği.

### 0011-kaggle-cozum-arsivleri.html — Kaggle ve çözüm arşivleri
Kapsam: Kaggle yarışma türleri (kod yarışması, tablo, görüntü) ve kurallar; açık (public) ve gizli (private) sıralama tablosu ayrımı ve açık tabloya aşırı uyum; yerel doğrulama stratejisi: k katlı, gruplu ve zaman tabanlı bölme (veri sızıntısı Aşama 2, Ders 0011'de); doğrulama skoru ile açık tablo skorunun ilişkisini izleme; kazanan çözüm yazılarını okuma yöntemi: veri, doğrulama, model, artırma, topluluk (ensemble), son işleme başlıkları; çözüm arşivinden yinelenen teknikler listesi (ör. sözde etiket, TTA, model topluluğu); kod yarışmalarında çıkarım süresi sınırı ve bu aşamadaki hızlandırma bilgisinin kullanımı; ekip kurma ve katkı paylaşımı; Kaggle çözümünü makaleye ya da teknik yazıya dönüştürme: ablation ile bileşen katkısı. Kod: gruplu k katlı doğrulama iskeleti ve doğrulama/açık tablo skor kaydı; iki modelin olasılık ortalaması ile basit topluluk.

## Modül 4 — Teknik yazarlık ve yayın

### 0012-teknik-yazi-distill-tarzi.html — Teknik yazı ve Distill tarzı anlatım
Kapsam: "Why you should blog" (Rachel Thomas, 2017): yazmanın öğrenmeye ve görünürlüğe katkısı; okur tanımı: tek okur kişiliği ve ön bilgi; yazının tek sorusu; README'deki yazı şablonu: sorun, sezgi, matematik, kod, ölçüm, sınırlar, kaynaklar; Distill tarzı: açıklayıcı şekil, etkileşimli diyagram, ara adımların gösterilmesi; Distill'in 2021'den beri yeni yazı yayımlamadığı ve örnek arşiv olarak kullanımı; paragraf yapısı: önce sonuç, bir cümlede bir fikir; formül yazımı: her simgenin tanımı ve gösterim tutarlılığı (`asama-3/NOTES.md`); kod parçası seçimi: çalışır en kısa hâl ve depo bağlantısı; ölçüm sunumu: tablo, donanım ve sürüm satırı; gözden geçirme listesi: belirsiz kelime, tanımsız terim, kanıtsız iddia. Kod: yok.

### 0013-sekil-uretimi-matplotlib-excalidraw.html — Şekil üretimi: matplotlib ve excalidraw
Kapsam: şekil türü seçimi: karşılaştırma, dağılım, eğilim, ilişki, mimari; matplotlib nesne yapısı: `Figure`, `Axes`, alt grafikler (`subplots`, `GridSpec`); yazı tipi boyutu, çizgi kalınlığı ve DPI'nin yayın ortamına göre seçimi; renk körlüğüne uygun palet ve tutarlı renk eşlemesi; eksen adı, birim ve başlık kuralı; hata çubuğu ve güven aralığı bandı; açık ve koyu tema için iki sürüm; SVG ve PNG dışa aktarma, Medium'da görüntü genişliği; excalidraw ile mimari ve akış şeması: kutu, ok, hizalama, tek renk vurgusu; şekli kendin üretme kuralı ve başka kaynaktan şekilde kaynak gösterme; şekil başlığının (caption) tek cümlede bulguyu söylemesi. Kod: yayın stili matplotlib yardımcısı (rcParams, palet, kaydetme fonksiyonu); ablation sonucu için güven aralıklı çubuk grafik; gecikme-verim eğrisi.

### 0014-manim-animasyon.html — Manim ile algoritma animasyonu
Kapsam: Manim Community kurulumu (FFmpeg ve LaTeX bağımlılığı) ve 3Blue1Brown sürümünden farkı; `Scene`, `construct`, `Mobject`, `play`, `wait` kavramları; geometrik nesneler, metin ve `MathTex` ile formül; dönüşümler: `Create`, `Transform`, `FadeIn`, `ReplacementTransform`; `ValueTracker` ve `always_redraw` ile değişen değer; eksen ve grafik (`Axes`, `plot`); kamera hareketi ve odaklama; senaryo yazma: üç dakikalık anlatımda sahne listesi ve her sahnenin tek fikri; çıkış kalitesi bayrakları ve önizleme; GIF ve MP4 dışa aktarma, Medium'a gömme; anlatım sesi ile senkron. Kod: gradyan inişinin 2B kayıp yüzeyinde yörüngesini ve öğrenme oranının etkisini gösteren Manim sahnesi; nicemleme ızgarasının (ölçek ve sıfır noktası) animasyonu.

### 0015-medium-okur-buyutme.html — Medium'da yayın ve okur büyütme
Kapsam: Medium yayın akışı: taslak, etiket (en çok 5), kapak görseli, alt başlık; başlık kuralı: yöntem adı + okurun kazancı (README yayın kuralları); arama terimi seçimi: okurun aradığı ifade, başlıkta ve ilk paragrafta geçmesi; dizi planlama: her yazının tek sorusu, dizi içi bağlantılar, her 10 yazıda özet yazısı; yayınlara (publication) gönderme: gönderim kuralları, Towards AI ve Level Up Coding örnekleri; çift dil: Türkçe yazı, en çok okunanın İngilizce çevirisi, iki okur kitlesinin farkı; istatistik okuma: görüntülenme, okunma, okunma oranı, kaydetme, yorum; yorumlara yanıt ve okurla ilişki; yayın düzeni: haftada bir yazı ve takvim; yazı ile GitHub deposunun karşılıklı bağlanması; ölçülebilir hedef koyma (ör. 3 ayda okunma oranı). Kod: Medium istatistiklerinin elle girildiği CSV'den haftalık okunma oranı ve kaydetme grafiği üreten betik.

### 0016-proje-teknik-yazi-yayini.html — Proje: üretim projesinden teknik yazı yayımlamak
Kapsam: kaynak proje seçimi (ör. Aşama 8, Ders 0019'daki TensorRT projesi ya da Aşama 8, Ders 0026'daki DeepStream projesi); yazının tek sorusu ve okur kişiliği; README yazı şablonuna göre taslak; en az iki özgün şekil (matplotlib ve excalidraw) ve bir ölçüm tablosu; kod deposu ve README bağlantısı; gözden geçirme listesi ile düzeltme turu; başlık ve arama terimi seçimi, etiketler; Medium'da yayın ve bir yayına gönderim; ölçülecek çıktılar: 1, 7 ve 30. günde görüntülenme, okunma, okunma oranı, kaydetme ve yorum sayısı; sonuçlara göre bir sonraki yazı için iki değişiklik kararı; en çok okunan yazının İngilizce sürümü planı. Kod: 0015. dersteki istatistik betiğiyle 30 günlük izleme grafiği.

## Kapsam eşlemesi

### Konular
- Makale okuma: Keshav'ın üç geçişli yöntemi → 0001, 0004
- Makale yeniden üretme: kod, veri ve hata ayıklama günlüğü → 0006, 0009
- Deney tasarımı ve ablation: tek değişken kuralı, tekrar ve istatistik → 0007, 0008, 0009
- Konferanslar: CVPR, ICCV, ECCV, NeurIPS, ICLR, ICML takvimi → 0003
- Takip yolları: arXiv, HF Papers, alphaXiv, OpenReview; Papers with Code'un Hugging Face Papers'a yönlendirilmesi → 0002 (OpenReview hakem süreci 0003)
- Açık kaynağa katkı ve Kaggle çözüm arşivleri → 0010, 0011
- Teknik yazı: Distill tarzı görsel anlatım → 0012
- Şekil üretimi: manim, matplotlib, excalidraw → 0013, 0014
- Medium'da okur büyütme: dizi, yayın, SEO, çift dil → 0015, 0016
- Araştırma yönü: Hamming, Schulman ve Karpathy yazıları → 0005

### Okunacak makaleler
- How to Read a Paper (2007) → 0001
- You and Your Research (1986) → 0005
- A Survival Guide to a PhD (2016) → 0005
- An Opinionated Guide to ML Research (2020) → 0005, 0007
- Why you should blog (2017) → 0012

### Uygulama projeleri
- Üç yakın tarihli CVPR makalesini Keshav yöntemiyle oku; özet ve yeniden üretme planı yaz → 0004
- Bir makalenin ana sonucunu yeniden üret; hedef değerin yüzdesini ve ablation tablosunu raporla → 0009
- Bir üretim projesinden teknik yazı yaz; Medium'da yayınla ve okunma, kaydetme, yorum sayılarını takip et → 0016
