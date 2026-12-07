# Derin Öğrenme 5.9 — Video, poz, OCR, derinlik, veri ve anomali: VideoMAE, ViTPose, CTC, PatchCore

Derin Öğrenme Türkçe · Aşama 5 · Ders 5.9 · Okuma süresi: yaklaşık 311 dk

**Bu dersin sonunda:**

- Video için kare örnekleme, 3B ve (2+1)B evrişim, tüpcük gömme ve TimeSformer'ı açıklar, VideoMAE'nin tüp maskelemesini ve V-JEPA 2'nin gizli uzay tahminini yorumlarsın.
- COCO'nun 17 anahtar noktasını, ısı haritası ve SimCC kod çözmesini, OKS'yi ve ViTPose ile RTMPose'u açıklar, titreşimi yumuşatırsın.
- OCR hattını, DBNet'in türevlenebilir ikilileştirmesini, CRNN'i ve CTC'nin ileri algoritmasını türetir, CER ve WER ile Türkçe karakter tuzaklarını değerlendirirsin.
- Ölçek belirsizliğini, ters derinliği ve ölçek-kaymaya değişmez kaybın kapalı biçimli çözümünü türetir, Depth Anything V2 ve 3'ü AbsRel ile ölçersin.
- Etiket şemasını, etiketleyiciler arası uyumu, model destekli ön etiketlemeyi, belirsizlik ölçütlerini ve açgözlü k-merkezi uygulayarak aktif öğrenme döngüsü kurarsın.
- PatchCore'un hafıza bankasını, çekirdek küme alt örneklemesini, yama skorunu ve AUROC, PRO metriklerini açıklarsın.
- anomalib ile PatchCore'u eğitim kare sayısı taramasıyla değerlendirir, süre, bellek ve yanlış alarm örneklerini raporlarsın.
- Tüpcük gömme, ısı haritası hedefi, OKS, CTC ileri algoritması, ölçek-kayma hizalaması, entropi ve marj seçimi ile PatchCore'u sıfırdan yazar, kütüphane sonuçlarıyla karşılaştırırsın.

## Bu derste

- Konu 1: Video anlama: VideoMAE ve V-JEPA 2
- Konu 2: Poz tahmini: ViTPose ve RTMPose
- Konu 3: OCR: metin tespiti ve tanıma
- Konu 4: Tek gözle derinlik: Depth Anything
- Konu 5: Veri etiketleme ve aktif öğrenme
- Konu 6: Anomali tespiti: PatchCore
- Konu 7: Proje: anomalib ile PatchCore

## Konu 1: Video anlama: VideoMAE ve V-JEPA 2

### Önce hatırla

Ön koşul: [Ders 0008](0008-oz-dikkat-ve-vit.html) (ViT blok FLOP'u), [Ders 0012](0012-maskeli-otokodlayici-mae.html) (MAE) ve [Ders 0013](0013-dino-dinov2-dinov3.html) (EMA öğretmen). Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 ([Ders 0008](0008-oz-dikkat-ve-vit.html)): Bir ViT bloğunun ileri geçiş FLOP'u *n* jeton ve *D* genişlikte nedir? Jeton sayısı 8 kat artarsa iki terim kaç kat büyür?

**Soru 2.** Soru 2 ([Ders 0012](0012-maskeli-otokodlayici-mae.html)): MAE'de kayıp hangi yamalarda hesaplanır, kodlayıcı hangi yamaları görür ve maske oranı neden %75'tir?

**Soru 3.** Soru 3 ([Ders 0013](0013-dino-dinov2-dinov3.html)): DINO'da öğretmen nasıl güncellenir ve öğretmenden gelen gradyan neden kesilir?

### Neden gerekli

- **Güvenlik ve izleme videosunda soru hareketle ilgilidir.** "Bu karede insan var mı" sorusunu tek görüntü modeli çözer (Ders 0014-0021). "Kişi koşuyor mu, düşüyor mu, kapıdan çıkıyor mu, nesneyi bıraktı mı" sorusu karelerin sırasına bağlıdır. Bu derste ölçeceğiz: kare torbası modeli zaman yönü görevinde tam 0,5 verir; video modelleri 0,8-0,9 verir.
- **Etiketli video pahalıdır, etiketsiz video bolcadır.** VideoMAE yalnızca 3,5 bin klipli HMDB51 gibi küçük kümelerde bile ön eğitimle kullanılabilir (VideoMAE özet, §4.3). V-JEPA 2 22 milyon video ile ön eğitilir (V-JEPA 2 §2.2). Kamera akışlarından etiketsiz video toplayan bir kurulum bu yöntemlerin doğal kullanıcısıdır.
- **Maliyet kısıtı gerçektir.** Aynı ViT, 16 karede 1568-2048 jeton, 64 karede 8192 jeton işler; FLOP 7 kat artar (Bölüm 16). Klip uzunluğu hem doğruluğu hem karar gecikmesini belirler. Bu dersin son bölümü bunu sayıyla verir.
- **Dünya modeli ve planlama.** V-JEPA 2-AC, 62 saatlik etiketsiz robot videosuyla eylem koşullu bir gizil dünya modeli kurar ve sıfır örnekle robot kolunu planlar (V-JEPA 2 §3-4). Kamera analitiği doğrudan robot kullanmaz; ama "gelecek kareyi gizil uzayda tahmin et" fikri olay öngörüsünün (anticipation) temelidir.
- **Hazır modellerin içini anlamak.** VideoMAE'nin K400 ince ayarlı ağırlıkları ve V-JEPA 2 kontrol noktası bu derste dondurulmuş omurga olarak kullanılır. Hangi protokolle (doğrusal yoklama, dikkatli yoklama, ince ayar) ölçtüğünü bilmeden iki modeli karşılaştıramazsın.

### Sezgi

Video bir görüntü yığınıdır: boyutu 3×*T*×*H*×*W*. Yığını ViT'ye sokmanın en basit yolu her kareyi ayrı jetonlaştırmaktır; ama art arda iki kare neredeyse aynıdır. VideoMAE ve V-JEPA 2 bu yüzden iki kareyi bir arada kesen küçük küpler kullanır: 2×16×16 piksellik *tüpçük*. Bir tüpçük, 16 pikselli bir yamanın iki kare boyunca kısa bir hareket parçasıdır. Jeton sayısı yarıya iner; her jeton küçük bir hareket de taşır.

MAE fikri videoya taşınırken bir tuzak çıkar. Her kareyi bağımsız maskelersen, silinen bir tüpçüğün bir sonraki karedeki karşılığı çoğu zaman görünürdür. Model eksik parçayı yan kareden kopyalar ve anlam öğrenmez. Çözüm: aynı uzamsal maskeyi bütün karelere uygula. Silinen yer bütün zaman boyunca silinir, bir *tüp* oluşur; model bu boşluğu doldurmak için sahneyi anlamak zorundadır (Bölüm 7).

V-JEPA 2 bir adım daha atar: eksik parçanın *piksellerini* değil, *gizil temsilini* tahmin eder. Pikseller yaprakların konumu gibi tahmin edilemez ayrıntılarla doludur. Piksel kaybı modeli o ayrıntıya zorlar; gizil tahmin yalnız tahmin edilebilir yapıyı (nesne, hareket) ister (V-JEPA 2 §1). Aynı gizil uzay sonra bir dünya modeline dönüşür: "şu eylemi yaparsam bir sonraki karenin temsili ne olur" sorusu bu uzayda cevaplanır ve bir planlayıcı hedefe yaklaşan eylem dizisini bulur.

Ölçme tarafında iki ayrım önemlidir. Birincisi *görünüm* ile *hareket*: bir sahnenin hangi dizi olduğunu tek kare söyler; bir klibin ileri mi geri mi aktığını yalnız kare sırasını bilen model söyler. İkincisi *doğrusal* ile *dikkatli* yoklama: dondurulmuş jetonlardan doğrusal bir sınıflandırıcı mı, yoksa öğrenilebilir bir sorguyla jetonlara bakan bir havuzlama mı daha çok bilgi çıkarır. Dersin deneyi bu ikisini aynı tabloda toplar.

### Matematik: adım adım

**Gösterim.** Video *V* ∈ ℝ³ˣᴸˣᴴˣᵂ (*L* kare). Klip: *T* kare, başlangıç *b*, kare adımı *τ*; *x* ∈ ℝ³ˣᵀˣᴴˣᵂ. Tüpçük boyutu (*τ*ₜ, *p*, *p*) = (2, 16, 16). Zaman dilimi sayısı *T*′ = *T*/*τ*ₜ, uzamsal konum sayısı *S* = (*H*/*p*)(*W*/*p*), jeton sayısı *N* = *T*′*S*. Jeton sırası zaman öncelikli: *n* = *t*′*S* + *j*, *t*′ ∈ [0, *T*′), *j* ∈ [0, *S*). Maske oranı *ρ*, görünür konum sayısı *n*ᵥ. Kodlayıcı genişliği *D*. Sayısal örneklerde VideoMAE ViT-B için *T* = 16, *H* = *W* = 224, *T*′ = 8, *S* = 196, *N* = 1568, *D* = 768; V-JEPA 2 ViT-L için *H* = *W* = 256, *S* = 256, *N* = 2048 (16 kare), *D* = 1024.

#### 1. Video, klip ve kare örnekleme

![Türetme kartı: 1. Video, klip ve kare örnekleme](gorsel/k1-tur-01.png)

*Türetme kartı: Video, klip ve kare örnekleme (adımlar numaralı).*

#### 2. 3B evrişim ve (2+1)B ayrıştırma

Bu bölüm transformer öncesi klasik video omurgasının maliyetini kurar; ViT tabanlı modellere (VideoMAE, V-JEPA 2) geçişte neyin değiştiğini görmek için gerekir. (2+1)B evrişim bu dersin kaynak notunda yoktur (R(2+1)D, adla anılır; makale indirilmedi); aşağıdaki türetme parametre eşitlemesidir ve kodla doğrulanır.

![Türetme kartı: 2. 3B evrişim ve (2+1)B ayrıştırma](gorsel/k1-tur-02.png)

*Türetme kartı: 3B evrişim ve (2+1)B ayrıştırma (adımlar numaralı).*

#### 3. Tüpçük gömme

Kaynak: VideoMAE §3.3, "Cube embedding" (2×16×16 küp bir jeton, *T*/2×*H*/16×*W*/16 jeton); V-JEPA 2 §2.1 (tüpçük 2×16×16).

![Türetme kartı: 3. Tüpçük gömme](gorsel/k1-tur-03.png)

*Türetme kartı: Tüpçük gömme (adımlar numaralı).*

#### 4. Uzay-zaman dikkatinin maliyeti

![Türetme kartı: 4. Uzay-zaman dikkatinin maliyeti](gorsel/k1-tur-04.png)

*Türetme kartı: Uzay-zaman dikkatinin maliyeti (adımlar numaralı).*

#### 5. Eylem tanıma: görünüm ve hareket

![Türetme kartı: 5. Eylem tanıma: görünüm ve hareket](gorsel/k1-tur-05.png)

*Türetme kartı: Eylem tanıma: görünüm ve hareket (adımlar numaralı).*

#### 6. VideoMAE: kayıp ve hedef

![Türetme kartı: 6. VideoMAE: kayıp ve hedef](gorsel/k1-tur-06.png)

*Türetme kartı: VideoMAE: kayıp ve hedef (adımlar numaralı).*

#### 7. Tüp maskeleme, zamansal artıklık ve %90 oranı

![Türetme kartı: 7. Tüp maskeleme, zamansal artıklık ve %90 oranı](gorsel/k1-tur-07.png)

*Türetme kartı: Tüp maskeleme, zamansal artıklık ve %90 oranı (adımlar numaralı).*

#### 8. VideoMAE'nin verimliliği ve doğrusal yoklama

![Türetme kartı: 8. VideoMAE'nin verimliliği ve doğrusal yoklama](gorsel/k1-tur-08.png)

*Türetme kartı: VideoMAE'nin verimliliği ve doğrusal yoklama (adımlar numaralı).*

![Tüpçük gömme ve rastgele ile tüp maskeleme karşılaştırması](gorsel/k1-sek-01.png)

*Şekil 1. Tüpçük gömme ve maske türleri. Üstte: 2×16×16 küp bir jetona gömülür (Bölüm 3). Altta: 4 zaman diliminde 4×4 uzamsal harita, yeşil hücre görünür. Rastgele maskede (üst satır) bir konum bir dilimde maskeli, komşu dilimde görünür olabilir; model oradan kopyalar. Tüpte (alt satır) harita bütün dilimlerde aynıdır ve görünür karşılık yoktur (Bölüm 7). Sağdaki olasılıklar *N* = 1568, *ρ* = 0,9 için formül ve Monte Carlo sonuçlarıdır.*

![Üç maske türünün 8 zaman dilimli 14x14 haritaları ve ön eğitimli VideoMAE'nin maske türüne ve oranına göre piksel kaybı](gorsel/k1-sek-02.png)

*Şekil 2. Sol: üç satır (tüp %90, rastgele %90, kare 7/8), her satırda 8 zaman diliminin 14×14 haritası (koyu: maskeli, beyaz: görünür); tüp satırında harita her dilimde aynıdır. Sağ: `MCG-NJU/videomae-base` ile 32 test klibinde piksel kaybı (küçük: kolay görev). Model tüp %90 ile eğitildi; rastgele maskede kayıp daha düşüktür (kopya mümkün). Kare maskesi bu modelin görmediği dağılımdır; sayısı "zorluk" değil uyumsuzluk gösterir (Bölüm 7, adım 8).*

![MOT17 test klibinde dört kare: özgün, tüp maskeli girdi, tüp tahmini, rastgele maskeli girdi, rastgele tahmin](gorsel/k1-sek-03.png)

*Şekil 3. Ön eğitimli VideoMAE'nin MOT17 test klibinde yeniden yapılandırması (kareler 0, 5, 10, 15). "Girdi": görünür tüpçükler; gri: maskeli. "Tahmin": maskeli küpler modelden, görünür küpler gerçek. Tahmin, maskeli küpün gerçek ortalama ve standart sapmasıyla ölçeklenir (Bölüm 6, adım 6): renk ve parlaklık modelden değil gerçek görüntüden gelir. Tüp maskede yer boyunca bütün zamanlarda silinen alanlar bulanık dolar; rastgele maskede görünür komşu dilimler tahmini keskinleştirir.*

#### 9. JEPA: pikseller yerine gizil uzayda tahmin

![Türetme kartı: 9. JEPA: pikseller yerine gizil uzayda tahmin](gorsel/k1-tur-09.png)

*Türetme kartı: JEPA: pikseller yerine gizil uzayda tahmin (adımlar numaralı).*

#### 10. V-JEPA 2: mimari, 3B-RoPE, maske ve ölçekleme

![Türetme kartı: 10. V-JEPA 2: mimari, 3B-RoPE, maske ve ölçekleme](gorsel/k1-tur-10.png)

*Türetme kartı: V-JEPA 2: mimari, 3B-RoPE, maske ve ölçekleme (adımlar numaralı).*

![V-JEPA 2: bağlam kodlayıcısı, öngörücü, EMA hedef kodlayıcısı ve L1 kaybı](gorsel/k1-sek-04.png)

*Şekil 4. V-JEPA 2 ön eğitim akışı (V-JEPA 2 Şekil 2, soldaki panelin şematik hâli). Kodlayıcı yalnız görünür (bağlam) tüpçük jetonlarını işler; öngörücü maske belirteçleriyle silinen konumların gizil temsilini tahmin eder. Hedef, EMA kodlayıcının tam klipteki çıktısıdır ve gradyan taşımaz. Kayıp L1'dir ve yalnız maskeli konumlarda hesaplanır.*

#### 11. Doğrusal ve dikkatli yoklama

![Türetme kartı: 11. Doğrusal ve dikkatli yoklama](gorsel/k1-tur-11.png)

*Türetme kartı: Doğrusal ve dikkatli yoklama (adımlar numaralı).*

#### 12. Eylem öngörüsü

![Türetme kartı: 12. Eylem öngörüsü](gorsel/k1-tur-12.png)

*Türetme kartı: Eylem öngörüsü (adımlar numaralı).*

#### 13. V-JEPA 2-AC: eylem koşullu dünya modeli

![Türetme kartı: 13. V-JEPA 2-AC: eylem koşullu dünya modeli](gorsel/k1-tur-13.png)

*Türetme kartı: V-JEPA 2-AC: eylem koşullu dünya modeli (adımlar numaralı).*

#### 14. CEM ile planlama

![Türetme kartı: 14. CEM ile planlama](gorsel/k1-tur-14.png)

*Türetme kartı: CEM ile planlama (adımlar numaralı).*

#### 15. Dil modeliyle hizalama

V-JEPA 2 kodlayıcısı dil modeline hizalanıp video soru-cevap görevlerine bağlanır; dil denetimi olmadan ön eğitilmiş bir kodlayıcının 8 milyar parametreli dil modeli sınıfında en iyi sonuçlara ulaşması makalenin ana bulgularından biridir: MVP 44,5 (eşli doğruluk), PerceptionTest 84,0, TempCompass 76,9, TemporalBench 36,7, TOMATO 40,3 (V-JEPA 2 §1, s. 3). Hizalama yöntemi ve ayrıntıları bu derste anlatılmaz; **Aşama 7, Ders 0032**'dedir.

#### 16. Gerçek zamanlı video analitiği: klip uzunluğu ve gecikme

![Türetme kartı: 16. Gerçek zamanlı video analitiği: klip uzunluğu ve gecikme](gorsel/k1-tur-15.png)

*Türetme kartı: Gerçek zamanlı video analitiği: klip uzunluğu ve gecikme (adımlar numaralı).*

![V-JEPA 2-AC ile CEM planlama döngüsü: eylem örnekle, gizil dünya modeliyle ileri sar, hedefe L1 enerji, elit seç, dağılımı güncelle](gorsel/k1-sek-05.png)

*Şekil 5. V-JEPA 2-AC ile planlama döngüsü (V-JEPA 2 Şekil 7'nin şematik hâli). Eylem dizileri örneklenir, gizil dünya modeli ileri sarar, hedef temsile L1 uzaklık enerjidir. En düşük enerjili *k* dizi örnekleme dağılımını günceller; son ortalamanın ilk eylemi uygulanır.*

### Elle örnek

#### Örnek 1: 4×4×4 videoda tüpçük gömme

Tek kanallı video, *T* = *H* = *W* = 4, *v*(*t*, *y*, *x*) = 10*t* + 4*y* + *x*. Tüpçük 2×2×2, yani *N* = 2·2·2 = 8 jeton. Ağırlık *w*[*a*, *b*, *e*] = 1 + 4*a* + 2*b* + *e*, yani (1, 2, …, 8); *D* = 1, bias 0. Jeton dizini *n* = 4*t*′ + 2*i* + *j*.

![Türetme kartı: Örnek 1: 4×4×4 videoda tüpçük gömme](gorsel/k1-tur-16.png)

*Türetme kartı: Örnek 1: 4×4×4 videoda tüpçük gömme (adımlar numaralı).*

Kod bölüm 1 sekiz jetonu birebir yazar; `F.conv3d` ile fark 0.

#### Örnek 2: tüp maskeleme, *T*′ = 3, *S* = 6, *ρ* = 2/3

2×3 konum ızgarası (*S* = 6), 3 zaman dilimi, *N* = 18 jeton. *n*ᵥ = ⌊6·(1 − 2/3)⌋ = 2. Gürültü *u* = (0,71; 0,12; 0,55; 0,93; 0,30; 0,64).

![Türetme kartı: Örnek 2: tüp maskeleme, T′ = 3, S = 6, ρ = 2/3](gorsel/k1-tur-17.png)

*Türetme kartı: Örnek 2: tüp maskeleme, T′ = 3, S = 6, ρ = 2/3 (adımlar numaralı).*

#### Örnek 3: sızıntı olasılığını tüm seçimleri sayarak bul

*N* = 8: 2 zaman dilimi, 4 konum; rastgele maskede 2 jeton görünür (*ρ* = 0,75). Jeton *i*'nin aynı konumdaki karşılığı `(i + 4) mod 8`.

![Türetme kartı: Örnek 3: sızıntı olasılığını tüm seçimleri sayarak bul](gorsel/k1-tur-18.png)

*Türetme kartı: Örnek 3: sızıntı olasılığını tüm seçimleri sayarak bul (adımlar numaralı).*

#### Örnek 4: dikkatli havuzlama

Üç jeton *h*₁ = (1, 0), *h*₂ = (0, 1), *h*₃ = (1, 1), sorgu *q* = (1, 2), *d* = 2, izdüşüm yok.

![Türetme kartı: Örnek 4: dikkatli havuzlama](gorsel/k1-tur-19.png)

*Türetme kartı: Örnek 4: dikkatli havuzlama (adımlar numaralı).*

#### Örnek 5: L1, L2 ve CEM turu

L1 ve L2 sayıları Bölüm 9, adım 3'te, CEM'in elle bir turu Bölüm 14, adım 3'tedir; kod bölüm 9 hepsini yazdırır: L1 0,8333, MSE 1,5000; CEM elit dizinler {0, 2, 5}, yeni ortalama 0,1167, yeni standart sapma 0,0764.

### Kod: sıfırdan ve doğrulama

Dosya: `asama-5/kod/0035_video_anlama.py`. Çalıştırma (GPU kilidi ve bellek kapısıyla): `asama-5\.venv-gpu\Scripts\python.exe araclar\gpu_calistir.py asama-5\.venv-gpu\Scripts\python.exe asama-5\kod\0035_video_anlama.py`. Ortam: Python 3.12, PyTorch 2.15.0+cu132, `transformers` 5.24.1, `timm` 1.0.31, OpenCV 5.1.0, NumPy 2.5.4, Matplotlib 3.11.2; GPU RTX 5070 Ti. Tohum sabit (0). Veri: MOT17 eğitim dizilerinin FRCNN kopyaları (`asama-5/veri/MOT17`). Bu makinede eylem etiketli klip yoktur; bu yüzden yoklama görevleri insan eylemi değil, kodla üretilen etiketlerdir: dizi (görünüm), zaman yönü (ileri/geri), hız (adım 1 ve 4). Kinetics ve SSv2 sınıflandırması bu derste ölçülmez; ilk çalıştırmada üç ağırlık dosyası Hugging Face'ten indirilir (`MCG-NJU/videomae-base`, `MCG-NJU/videomae-base-finetuned-kinetics`, `facebook/vjepa2-vitl-fpc64-256`). Önceki dersten `rastgele_maskele` ve `geri_sirala` `0012_mae_maskeleme.py` dosyasından, dosyanın deneylerini çalıştırmadan alınır (`ast` ile yalnız bu iki fonksiyon). Öznitelik önbelleği `asama-5/veri/0035_onbellek` altındadır; silinirse yeniden üretilir. Bölüm 1-4, 9 ve 8'in RoPE kısmı CPU'da; öteki bölümler GPU'da, fp16 otomatik karışık duyarlıkla ([Aşama 3, Ders 0027](../../asama-3/lessons/0027-amp-karisik-duyarlik.html)) çalışır. Tek çalıştırma yaklaşık 5-6 dakika, tepe GPU belleği 3,93 GB.

**Fonksiyonlar ve sınıflar.**

- `tupcuk_ayir(v, t, p, kanal_once)`, `tupcuk_gomme(v, W, b, t, p)`: Bölüm 3. `(B, C, T, H, W)` → `(B, N, K)`; jeton sırası zaman, satır, sütun. `kanal_once=True` Conv3d ağırlık düzeni (kanal, zaman, satır, sütun), `False` VideoMAE hedef düzeni (zaman, satır, sütun, kanal).
- `kup_hedefi`, `kup_birlestir`: Bölüm 6. HF'nin normalleştirilmiş küp hedefi ve tersi (görsel için).
- `tup_maskele`, `rastgele_jeton_maskesi`, `kare_maskesi`: Bölüm 7. Üçü de `True = maskeli` bool döndürür; `hiper(N, n_v, k)` sızıntı formülünün tümleyenini verir; `vit_blok_flop(n, D)` Ders 0008'in blok formülüdür.
- `kare_indeksleri`, `esit_aralikli`: Bölüm 1. Adımlı, ters ve TSN örnekleme.
- `seq_yukle`: bir MOT17 dizisini 8 iş parçacığıyla okur, kısa kenarı 256'ya getirir, ortadan 256×256 keser. `klipleri_tensore` klibi GPU tensörüne çevirir (VideoMAE için 224'e küçültür).
- `kopya_mse`: Bölüm 7, adım 7'nin ölçekli kopya tabanı. `c_d` regresyon katsayılarını kullanır.
- `lojistik`, `dogrusal_yoklama`: standartlaştırma + L-BFGS ile *L*₂'li lojistik regresyon; *λ* pencere gruplu 4 katlı çapraz doğrulamayla. `DikkatliYoklama`, `dikkatli_yoklama`: Bölüm 11'deki tek sorgulu çapraz dikkat; AdamW, tek çevrimli öğrenme oranı, 40 epoch, 3 tohum.
- `jepa_ileri`: V-JEPA 2'nin bağlam-yalnız kodlayıcı ve öngörücü akışı (HF modülleriyle, `position_mask` geçirerek). `blok_maskesi`: uzamsal dikdörtgenler, bütün dilimlerde aynı. `jepa_deneyi`: öngörücü L1 ve bağlam-ortalaması tabanı.
- `rope_standart`, `rope_hf`, `rope_3b`: Bölüm 10, adım 5-6. `cokus_denemesi`: Bölüm 9'daki üç kipli oyuncak. `l1_topu_izdusumu`, `cem_planla`: Bölüm 14.
- `olc`: GPU süre ölçümü (2 ısınma, 15 ölçümün ortancası); `FlopCounterMode` ile FLOP sayımı.

**Bölümler ve eşikler.**

1. Tüpçük gömme: Örnek 1'in 8 jetonu birebir; `conv3d` ve HF Conv3d farkı 0; parametre 1 180 416; şişirme farkı < 10⁻⁹ (float64).
2. 3B ve (2+1)B parametre ve MAC eşitliği; ortak ve ayrıştırılmış dikkat çifti sayıları ve oranı 7,69.
3. Kare örnekleme: adımlı, ters ve TSN indeksleri.
4. Tüp maske: Örnek 2 ve 3; görünür jeton 152; sızıntı olasılığı formül ile Monte Carlo farkı < 0,002; tüpte 0; FLOP ve çözücü maliyeti.
5. Veri ve gerçek klipler: 5316 kare, 121 pencere, 726 klip; zamansal artıklık ve kopya tabanı.
6. Ön eğitimli VideoMAE: HF kaybı ile kendi kaybımız farkı < 10⁻⁴; maske türü ve oran taraması; iki PNG.
7. Öznitelik çıkarımı (4 model) ve yoklama: 3 görev x 4 model x doğrusal ve dikkatli.
8. V-JEPA 2: tam bağlamda sarmalayıcı ile HF farkı 0; gizil L1 ve taban; RoPE (HF düzeni farkı 0; standart RoPE öteleme farkı < 10⁻¹⁰).
9. Oyuncak: L1 ve L2 eniyilemesi, çöküş, elle örnekler, CEM.
10. Gecikme: formül ile `FlopCounterMode` farkı 0; kare sayısına göre FLOP ve süre.

```
"""Ders 0035 - Video anlama: VideoMAE ve V-JEPA 2.

Bölümler:
  1. Tüpcük gömme sıfırdan: elle örnek, Conv3d ve HF VideoMAE ağırlıklarıyla karşılaştırma, parametre sayısı
  2. 3B evrişim ve (2+1)B ayrıştırma parametre eşitlemesi; ortak ve ayrıştırılmış uzay-zaman dikkat maliyeti
  3. Kare örnekleme: klip, adım, kapsanan süre
  4. Tüp maskeleme sıfırdan: görünür jeton sayısı, zamansal komşu sızıntısı (formül, Monte Carlo)
  5. Gerçek MOT17 kliplerinde zamansal artıklık ve kopya tabanı: rastgele ve tüp maskede MSE
  6. Ön eğitimli VideoMAE (HF): kendi kayıp hesabımız = HF kaybı; maske türü ve oranına göre kayıp; görsel
  7. Öznitelik çıkarımı (kare torbası ResNet-18, VideoMAE öz-denetimli, VideoMAE K400 ince ayarlı, V-JEPA 2 ViT-L)
     ve doğrusal ile dikkatli yoklama: görünüm, zaman yönü, hız görevleri
  8. V-JEPA 2: bağlam-yalnız kodlayıcı + öngörücü sıfırdan sarma (HF ile karşılaştırma), gizil L1 kaybı, 3B-RoPE
  9. Oyuncak denemeler: L1 ve L2 eniyilemesi, çöküş ve stop-gradient, CEM ile planlama
 10. Gerçek zamanlı: klip uzunluğu, FLOP, gecikme

Çalıştırma (GPU): python araclar/gpu_calistir.py <python> asama-5/kod/0035_video_anlama.py > asama-5/kod/cikti/0035_cikti.txt
"""
import ast
import math
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")
KOD = Path(__file__).resolve().parent
CIKTI = KOD / "cikti"
CIKTI.mkdir(exist_ok=True)
VERI = KOD.parent / "veri"
ONBELLEK = VERI / "0035_onbellek"
ONBELLEK.mkdir(exist_ok=True)
DEV = "cuda"
t_bas = time.time()
torch.manual_seed(0)
np.random.seed(0)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
np.set_printoptions(precision=4, suppress=True)


def baslik(s):
    print(f"\n=== {s} ===", flush=True)


def onceki_fonksiyonlar(dosya, adlar):
    """Önceki dersin dosyasından yalnız adı verilen fonksiyonları alır (dosyanın deneylerini çalıştırmaz)."""
    agac = ast.parse((KOD / dosya).read_text(encoding="utf-8"))
    ns = {"torch": torch, "math": math, "nn": nn, "F": F}
    for d in agac.body:
        if isinstance(d, ast.FunctionDef) and d.name in adlar:
            exec(compile(ast.Module([d], []), dosya, "exec"), ns)
    return [ns[a] for a in adlar]


rastgele_maskele, geri_sirala = onceki_fonksiyonlar("0012_mae_maskeleme.py", ["rastgele_maskele", "geri_sirala"])


# ---------------------------------------------------------------- yardımcılar
def tupcuk_ayir(v, t, p, kanal_once=True):
    """(B, C, T, H, W) -> (B, N, K). N = (T/t)(H/p)(W/p), jeton sırası (zaman, satır, sütun).
    kanal_once=True: yama içi sıra (C, t, p, p) = Conv3d ağırlık düzeni; False: (t, p, p, C) = VideoMAE hedef düzeni."""
    B, C, T, H, W = v.shape
    x = v.reshape(B, C, T // t, t, H // p, p, W // p, p)
    if kanal_once:
        x = x.permute(0, 2, 4, 6, 1, 3, 5, 7)     # B, T', H', W', C, t, p, p
    else:
        x = x.permute(0, 2, 4, 6, 3, 5, 7, 1)     # B, T', H', W', t, p, p, C
    return x.reshape(B, (T // t) * (H // p) * (W // p), -1)


def tupcuk_gomme(v, W, b, t, p):
    """Tüpcük gömme = düzleştir + doğrusal izdüşüm. W: (D, C, t, p, p)."""
    return tupcuk_ayir(v, t, p) @ W.reshape(W.shape[0], -1).T + b


def kup_hedefi(kare01, t=2, p=16, eps=1e-6):
    """VideoMAE hedefi (HF kodu): kare01 (B, T, C, H, W) in [0,1]. Her tüpçükte her kanal ayrı normalleştirilir
    (t*p*p değer üzerinden ortalama, yansız varyans). Döner: hedef (B,N,t*p*p*C), ort, std (B,N,1,C)."""
    B, T, C, H, W = kare01.shape
    x = kare01.reshape(B, T // t, t, C, H // p, p, W // p, p)
    x = x.permute(0, 1, 4, 6, 2, 5, 7, 3).reshape(B, (T // t) * (H // p) * (W // p), t * p * p, C)
    ort = x.mean(dim=-2, keepdim=True)
    std = x.var(dim=-2, unbiased=True, keepdim=True).sqrt() + eps
    return ((x - ort) / std).reshape(B, x.shape[1], -1), ort, std


def kup_birlestir(tok, T, H, W, t=2, p=16, C=3):
    """kup_hedefi düzenindeki (B,N,t*p*p*C) jetonları (B, T, H, W, C) kareye geri yerleştirir."""
    B = tok.shape[0]
    x = tok.reshape(B, T // t, H // p, W // p, t, p, p, C)
    x = x.permute(0, 1, 4, 2, 5, 3, 6, 7)          # B, T', t, H', p, W', p, C
    return x.reshape(B, T, H, W, C)


def tup_maskele(B, T_t, Nxy, oran, uretec=None, aygit="cpu"):
    """Tüp maske. Döner: maske (B, T_t*Nxy) bool (True: maskeli); jeton sırası zaman öncelikli n = t*Nxy + j."""
    tut_xy = int(Nxy * (1 - oran))
    gurultu = torch.rand(B, Nxy, device=aygit, generator=uretec)
    ids_xy = gurultu.argsort(1)[:, :tut_xy]                           # görünür uzamsal konumlar
    gor = torch.zeros(B, Nxy, dtype=torch.bool, device=aygit)
    gor.scatter_(1, ids_xy, True)
    return ~gor.repeat(1, T_t)                                        # aynı harita her zaman diliminde


def rastgele_jeton_maskesi(B, N, oran, uretec=None, aygit="cpu"):
    """Her jeton bağımsız seçilir (0012'deki argsort hilesi): True: maskeli."""
    _, m, _, _ = rastgele_maskele(torch.zeros(B, N, 1, device=aygit), oran, uretec)
    return m.bool()


def kare_maskesi(B, T_t, Nxy, tut_t, uretec=None, aygit="cpu"):
    """Kare maskeleme: yalnız tut_t zaman dilimi görünür, öbürleri tümüyle maskeli."""
    gurultu = torch.rand(B, T_t, device=aygit, generator=uretec)
    ids = gurultu.argsort(1)[:, :tut_t]
    gor = torch.zeros(B, T_t, dtype=torch.bool, device=aygit)
    gor.scatter_(1, ids, True)
    return ~gor.repeat_interleave(Nxy, dim=1)


def hiper(N_toplam, N_gor, k):
    """Maskeli bir jetonun, belirli k başka jetonun hepsinin maskeli olma olasılığı (0012 Bölüm 9)."""
    return math.comb(N_toplam - 1 - k, N_gor) / math.comb(N_toplam - 1, N_gor)


def vit_blok_flop(n, D):
    return 24 * n * D * D + 4 * n * n * D


# ---------------------------------------------------------------- 1. tüpcük gömme
baslik("1. Tüpcük gömme")
v = torch.zeros(1, 1, 4, 4, 4)
for t_ in range(4):
    for y_ in range(4):
        for x_ in range(4):
            v[0, 0, t_, y_, x_] = 10 * t_ + 4 * y_ + x_
W1 = torch.arange(1., 9.).view(1, 1, 2, 2, 2)
tok = tupcuk_gomme(v, W1, torch.zeros(1), 2, 2)
print("Elle örnek: video 4x4x4, tüpçük 2x2x2, v(t,y,x) = 10t + 4y + x, w = (1..8)")
print("tüpçük (0,0,0) değerleri:", tupcuk_ayir(v, 2, 2)[0, 0].tolist())
print("8 jeton (sıra: zaman, satır, sütun):", tok[0, :, 0].tolist())
conv = F.conv3d(v, W1, stride=2).flatten(2).transpose(1, 2)
print("Conv3d ile fark (maks):", float((conv - tok).abs().max()))

from transformers import VideoMAEForPreTraining, VideoMAEModel, VJEPA2Model

vmae_on = VideoMAEForPreTraining.from_pretrained("MCG-NJU/videomae-base").to(DEV).eval()
proj = vmae_on.videomae.embeddings.patch_embeddings.projection
xr = torch.randn(2, 3, 16, 224, 224, device=DEV)
hf_tok = proj(xr).flatten(2).transpose(1, 2)
ben_tok = tupcuk_gomme(xr, proj.weight, proj.bias, 2, 16)
print(f"HF VideoMAE Conv3d ile fark (maks): {float((hf_tok - ben_tok).abs().max()):.2e}; jeton şekli {tuple(ben_tok.shape)}")
D_ = proj.weight.shape[0]
print(f"parametre: Conv3d {sum(p.numel() for p in proj.parameters())} = 3*2*16*16*{D_} + {D_}")
n_param_2d = 3 * 16 * 16 * D_ + D_
print(f"2B yama gömme (ViT-B/16): {n_param_2d}; 3B / 2B = {sum(p.numel() for p in proj.parameters()) / n_param_2d:.3f}")
# 2B ağırlığı zamana şişirme: W3D[:, :, k] = W2D / t  -> durağan videoda 2B gömmeyle aynı
W2 = torch.randn(D_, 3, 16, 16, dtype=torch.float64)
W3 = (W2.unsqueeze(2) / 2).repeat(1, 1, 2, 1, 1)
img = torch.randn(1, 3, 1, 224, 224, dtype=torch.float64)
stat = img.repeat(1, 1, 2, 1, 1)
e2 = F.conv2d(img[:, :, 0], W2, stride=16).flatten(2).transpose(1, 2)
e3 = tupcuk_gomme(stat, W3, torch.zeros(D_, dtype=torch.float64), 2, 16)
print(f"şişirme: durağan videoda 3B gömme = 2B gömme, fark {float((e2 - e3).abs().max()):.2e}")
T_t, Nxy = 8, 196
print(f"jeton sayısı 16 kare 224: {T_t}*14*14 = {T_t * Nxy}; 64 kare 256 (V-JEPA 2): {32 * 16 * 16}; 16 kare 256: {8 * 16 * 16}")

# ---------------------------------------------------------------- 2. 3B, (2+1)B, dikkat maliyeti
baslik("2. 3B evrişim, (2+1)B ve dikkat maliyeti")
C_in = C_out = 64
t_k, d_k = 3, 3
M_ara = math.floor(t_k * d_k * d_k * C_in * C_out / (d_k * d_k * C_in + t_k * C_out))
c3 = nn.Conv3d(C_in, C_out, (t_k, d_k, d_k), bias=False)
c21 = nn.Sequential(nn.Conv3d(C_in, M_ara, (1, d_k, d_k), bias=False), nn.Conv3d(M_ara, C_out, (t_k, 1, 1), bias=False))
n3 = sum(p.numel() for p in c3.parameters())
n21 = sum(p.numel() for p in c21.parameters())
print(f"3B 3x3x3, 64->64: {n3} parametre; ara kanal M = floor(t d^2 Ci Co / (d^2 Ci + t Co)) = {M_ara}")
print(f"(2+1)B: {n21} parametre (uzamsal {C_in * M_ara * d_k * d_k} + zamansal {M_ara * C_out * t_k})")
H_, W_ = 14, 14
mac3 = n3 * 8 * H_ * W_
mac21 = n21 * 8 * H_ * W_
print(f"MAC (8 zaman, 14x14 çıkış): 3B {mac3}, (2+1)B {mac21}; ek doğrusal olmayan katman: 1")
D_b = 768
n_ortak = T_t * Nxy
cift_ortak = n_ortak ** 2
cift_ayr = T_t * Nxy ** 2 + Nxy * T_t ** 2
print(f"dikkat çifti: ortak (1568)^2 = {cift_ortak}; ayrıştırılmış uzay {T_t * Nxy ** 2} + zaman {Nxy * T_t ** 2} = {cift_ayr}; oran {cift_ortak / cift_ayr:.2f}")
print(f"QK^T ve AV FLOP (4 n^2 D, D=768): ortak {4 * cift_ortak * D_b / 1e9:.3f} GFLOP; ayrıştırılmış {4 * cift_ayr * D_b / 1e9:.3f} GFLOP")
print(f"bir ViT-B bloğu (24 n D^2 + 4 n^2 D), n=1568: {vit_blok_flop(1568, D_b) / 1e9:.3f} GFLOP; yalnız dikkat payı {4 * cift_ortak * D_b / vit_blok_flop(1568, D_b):.3f}")

# ---------------------------------------------------------------- 3. kare örnekleme
baslik("3. Kare örnekleme")


def kare_indeksleri(bas, T=16, adim=2, ters=False):
    idx = bas + adim * np.arange(T)
    return idx[::-1].copy() if ters else idx


def esit_aralikli(n_kare, T, rng):
    """TSN tarzı: videoyu T eşit parçaya böl, her parçadan rastgele bir kare."""
    kenar = np.linspace(0, n_kare, T + 1).astype(int)
    return np.array([rng.integers(kenar[i], max(kenar[i] + 1, kenar[i + 1])) for i in range(T)])


rng = np.random.default_rng(0)
for adim in (1, 2, 4):
    idx = kare_indeksleri(100, 16, adim)
    print(f"adım {adim}: kareler {idx[:4].tolist()} ... {idx[-2:].tolist()}; kapsanan {16 * adim} kare = {16 * adim / 30:.2f} sn (30 fps)")
print("TSN eşit aralıklı, 600 kareli video, T=16:", esit_aralikli(600, 16, rng).tolist())
print("ters klip (adım 2, başlangıç 100) ilk 4:", kare_indeksleri(100, 16, 2, True)[:4].tolist())

# ---------------------------------------------------------------- 4. tüp maskeleme
baslik("4. Tüp maskeleme")
g = torch.Generator().manual_seed(0)
Tt, Nxy_k = 3, 6
gur = torch.tensor([[0.71, 0.12, 0.55, 0.93, 0.30, 0.64]])
tut_k = int(Nxy_k * (1 - 2 / 3))
ids_k = gur.argsort(1)[:, :tut_k]
print(f"Elle örnek: T'={Tt}, Nxy={Nxy_k} (2x3 ızgara), oran 2/3; gürültü {[round(float(x), 2) for x in gur[0]]}")
print("argsort:", gur.argsort(1)[0].tolist(), "-> görünür uzamsal konumlar:", ids_k[0].tolist())
gor = torch.zeros(1, Nxy_k, dtype=torch.bool)
gor.scatter_(1, ids_k, True)
maske_k = ~gor.repeat(1, Tt)
print("maske (satır = zaman dilimi, 1 = maskeli):")
print(maske_k.view(Tt, Nxy_k).int().numpy())
print("görünür jeton:", int((~maske_k).sum()), "/", Tt * Nxy_k)
import itertools
say_g = say_t = 0
for gor_k in itertools.combinations(range(8), 2):          # N=8 (2 dilim x 4 konum), 2 görünür jeton, 28 seçim
    for i in range(8):
        if i not in gor_k:
            say_t += 1
            say_g += ((i + 4) % 8) in gor_k                   # aynı konumdaki öteki dilim jetonu görünür mü
print(f"Elle örnek 3: N=8 (2 dilim x 4 konum), 2 görünür jeton, 28 seçimin hepsi: maskeli jetonun karşılığı görünür = {say_g}/{say_t} = {say_g / say_t:.4f}; formül 1 - C(6,2)/C(7,2) = {1 - hiper(8, 2, 1):.4f}")

B_ = 4096
N_ = T_t * Nxy
oran = 0.9
mt = tup_maskele(B_, T_t, Nxy, oran, g)
mr = rastgele_jeton_maskesi(B_, N_, oran, g)
mf = kare_maskesi(B_, T_t, Nxy, 1, g)
print(f"görünür jeton (tüp, oran 0.9): {int((~mt[0]).sum())} = {int(Nxy * 0.1)} konum x {T_t} zaman; rastgele: {int((~mr[0]).sum())}; kare (7/8 dilim maskeli): {int((~mf[0]).sum())}")
print("tüp maskede her örnekte 8 dilimin haritası aynı mı:", bool((mt.view(B_, T_t, Nxy) == mt.view(B_, T_t, Nxy)[:, :1]).all()))
n_gor = int((~mr[0]).sum())


def zaman_komsu_gorunur(m):
    """Maskeli jeton için aynı konumda başka herhangi bir zaman diliminde görünür jeton var mı; ve t±1 komşusu."""
    mm = m.view(m.shape[0], T_t, Nxy)
    gor_ = ~mm
    herhangi = gor_.sum(1, keepdim=True).expand(-1, T_t, -1) > 0           # (B,T,N)
    ust = torch.zeros_like(gor_)
    ust[:, 1:] |= gor_[:, :-1]
    ust[:, :-1] |= gor_[:, 1:]
    mask_say = mm.sum()
    return float((herhangi & mm).sum() / mask_say), float((ust & mm).sum() / mask_say)


for ad, m in (("tüp", mt), ("rastgele", mr), ("kare", mf)):
    h, k1 = zaman_komsu_gorunur(m)
    print(f"{ad:9s} P(maskeli jetonun aynı konumda görünür zaman komşusu var) = {h:.4f}; t±1 komşusu görünür = {k1:.4f}")
Nn = N_
print(f"formül (rastgele, 7 diğer dilim): 1 - C(N-8, n_v)/C(N-1, n_v) = {1 - hiper(Nn, n_gor, 7):.4f}; yaklaşık 1 - 0.9^7 = {1 - 0.9 ** 7:.4f}")
p_ic, p_kenar = 1 - hiper(Nn, n_gor, 2), 1 - hiper(Nn, n_gor, 1)
print(f"formül (t±1): iç dilim {p_ic:.4f}; kenar dilim (tek komşu) {p_kenar:.4f}; 6 iç + 2 kenar dilim ağırlıklı {(6 * p_ic + 2 * p_kenar) / 8:.4f}")
fl_tam = 12 * vit_blok_flop(N_, 768)
fl_gor = 12 * vit_blok_flop(int((~mt[0]).sum()), 768)
print(f"ViT-B kodlayıcı blokları: {N_} jeton {fl_tam / 1e9:.1f} GFLOP; {int((~mt[0]).sum())} jeton {fl_gor / 1e9:.2f} GFLOP; oran {fl_tam / fl_gor:.1f}")
n_g = int((~mt[0]).sum())
fl_dec = 4 * vit_blok_flop(N_, 384) + 2 * N_ * 768 * 384 + 2 * N_ * 384 * 1536
fl_mae = fl_gor + fl_dec
print(f"çözücü (4 blok, D=384, {N_} jeton + köprü ve tahmin başı): {fl_dec / 1e9:.1f} GFLOP; MAE toplamı {fl_mae / 1e9:.1f} GFLOP; maskesiz kodlayıcıya oran {fl_tam / fl_mae:.1f}")

# ---------------------------------------------------------------- veri: MOT17 klipleri
baslik("5. Veri: MOT17 klipleri")
SEQLER = ["02", "04", "05", "09", "10", "11", "13"]
BOY = 256


def seq_yukle(ad):
    d = VERI / "MOT17" / "train" / f"MOT17-{ad}-FRCNN" / "img1"
    dosyalar = sorted(d.glob("*.jpg"))

    def oku(p):
        im = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        h, w = im.shape[:2]
        s = BOY / min(h, w)
        im = cv2.resize(im, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        h, w = im.shape[:2]
        y, x = (h - BOY) // 2, (w - BOY) // 2
        return im[y:y + BOY, x:x + BOY]

    with ThreadPoolExecutor(8) as ex:
        return np.stack(list(ex.map(oku, dosyalar)))


t0 = time.time()
KARELER = [seq_yukle(a) for a in SEQLER]
print("diziler:", {a: k.shape[0] for a, k in zip(SEQLER, KARELER)}, f"toplam {sum(k.shape[0] for k in KARELER)} kare, ortadan {BOY}x{BOY} kırpım")
VARYANT = [("s1", 1, False), ("s2", 2, False), ("s2r", 2, True), ("s4", 4, False), ("s1r", 1, True), ("s4r", 4, True)]
PENCERE = []
for si, k in enumerate(KARELER):
    for bas in range(0, k.shape[0] - 64 + 1, 32):
        if bas % 128 > 64:
            continue
        PENCERE.append(dict(seq=si, bas=bas, test=((bas // 128) % 3 == 2)))
KLIP = []
for wi, w in enumerate(PENCERE):
    for vi, (vad, adim, ters) in enumerate(VARYANT):
        KLIP.append(dict(pencere=wi, seq=w["seq"], varyant=vi, test=w["test"], idx=kare_indeksleri(w["bas"], 16, adim, ters)))
n_test_w = sum(w["test"] for w in PENCERE)
print(f"pencere {len(PENCERE)} (eğitim {len(PENCERE) - n_test_w}, test {n_test_w}); klip {len(KLIP)} = pencere x 6 varyant (adım 1, 2, 4; her biri ileri ve ters)")
print("bölme: 128 karelik blok b test ⇔ b mod 3 = 2; blok içinde 32 kare aralıklı pencereler; süre", f"{time.time() - t0:.0f} sn (okuma)")


def klip_np(kl):
    return np.stack([KARELER[kl["seq"]][i] for i in kl["idx"]])               # (16, 256, 256, 3) uint8


MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEV).view(1, 1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=DEV).view(1, 1, 3, 1, 1)


def klipleri_tensore(kliplar, boyut, normal=True):
    x = torch.from_numpy(np.stack([klip_np(k) for k in kliplar])).to(DEV).permute(0, 1, 4, 2, 3).float() / 255
    if boyut != BOY:
        B, T, C, H, W = x.shape
        x = F.interpolate(x.reshape(B * T, C, H, W), size=boyut, mode="bilinear", antialias=True, align_corners=False).reshape(B, T, C, boyut, boyut)
    return (x - MEAN) / STD if normal else x


# ---------------------------------------------------------------- 5. zamansal artıklık ve kopya tabanı
test_s2 = [k for k in KLIP if k["test"] and VARYANT[k["varyant"]][0] == "s2"]
yer = torch.Generator().manual_seed(1)
ornek = [test_s2[i] for i in torch.randperm(len(test_s2), generator=yer)[:32].tolist()]
X01 = klipleri_tensore(ornek, 224, normal=False)                                # (32,16,3,224,224) in [0,1]
hedef, _, _ = kup_hedefi(X01, 2, 16)
print(f"hedef şekli {tuple(hedef.shape)}; ortalama kare değeri {float((hedef ** 2).mean()):.4f} (yansız normalleştirme, birim varyans)")
h4 = hedef.view(32, T_t, Nxy, -1)
ardisik = ((h4[:, 1:] - h4[:, :-1]) ** 2).mean().item()
rast = ((h4[:, 1:] - h4[:, :-1][:, :, torch.randperm(Nxy)]) ** 2).mean().item()
print(f"aynı konum, ardışık tüpçük: normalleştirilmiş MSE {ardisik:.4f}; aynı zaman dilimi, rastgele başka konum: {rast:.4f}")
print(f"aynı konum, iki dilim arayla: {((h4[:, 2:] - h4[:, :-2]) ** 2).mean().item():.4f}; 7 dilim arayla (ilk-son): {((h4[:, 7:] - h4[:, :1]) ** 2).mean().item():.4f}")


# aynı konumda d dilim arayla regresyon katsayısı: c_d = <h_t, h_t+d> / <h_t, h_t>
c_d = [0.0]
for d in range(1, T_t):
    c_d.append(float((h4[:, d:] * h4[:, :-d]).sum() / (h4[:, :-d] ** 2).sum()))
print("aynı konum, d dilim arayla regresyon katsayısı c_d (d = 1..7):", [round(c, 3) for c in c_d[1:]])
c_t = torch.tensor(c_d, device=DEV)


def kopya_mse(hh, maske):
    """Maskeli her jeton için aynı konumda zamanca en yakın GÖRÜNÜR jetonu (d dilim uzakta) c_d ile ölçekleyerek kopyalar:
    tahmin = c_d * h_j; görünür dilim yoksa 0 (normalleştirilmiş ortalama) tahmin eder.
    hh (B,T,N,K), maske (B,T*N) bool. Döner: toplam MSE, kopyalanabilen maskeli jeton oranı."""
    B = hh.shape[0]
    m = maske.view(B, T_t, Nxy)
    toplam, say, kop = 0.0, 0, 0
    ar = torch.arange(T_t, device=hh.device)
    dt = (ar.view(T_t, 1) - ar.view(1, T_t)).abs()
    for b in range(B):
        hb = hh[b]                                                     # (T,N,K)
        hata = ((hb.unsqueeze(1) - c_t[dt].view(T_t, T_t, 1, 1) * hb.unsqueeze(0)) ** 2).mean(-1)   # (T,T',N): t, t'nin ölçekli kopyasıyla
        gorun = ~m[b]                                                  # (T,N)
        uzak = dt.float().unsqueeze(-1) + (~gorun).unsqueeze(0).float() * 100 + 1e-3 * ar.view(1, T_t, 1)
        en = uzak.argmin(dim=1)                                        # (T,N): en yakın görünür dilim
        bulundu = gorun.any(0).unsqueeze(0).expand(T_t, -1)
        kopya_hata = torch.gather(hata, 1, en.unsqueeze(1)).squeeze(1)  # (T,N)
        sifir_hata = (hb ** 2).mean(-1)
        e = torch.where(bulundu, kopya_hata, sifir_hata)
        mm = m[b]
        toplam += float(e[mm].sum())
        say += int(mm.sum())
        kop += int((bulundu & mm).sum())
    return toplam / say, kop / say


gen_m = torch.Generator(device=DEV).manual_seed(0)
for ad, oranx in (("tüp", 0.9), ("rastgele", 0.9), ("rastgele", 0.75), ("tüp", 0.75)):
    mk = tup_maskele(32, T_t, Nxy, oranx, gen_m, DEV) if ad == "tüp" else rastgele_jeton_maskesi(32, N_, oranx, gen_m, DEV)
    mse, kopo = kopya_mse(h4, mk)
    print(f"ölçekli kopya tabanı, {ad:8s} oran {oranx}: maskeli jetonlarda MSE {mse:.4f}; kopyalanabilen maskeli jeton oranı {kopo:.4f}")

# ---------------------------------------------------------------- 6. ön eğitimli VideoMAE
baslik("6. Ön eğitimli VideoMAE (MCG-NJU/videomae-base)")
vmae_on.config.norm_pix_loss = True
Xn = (X01 - MEAN) / STD
with torch.no_grad():
    mk = tup_maskele(32, T_t, Nxy, 0.9, gen_m, DEV)
    cikis = vmae_on(Xn[:8], bool_masked_pos=mk[:8])
logit = cikis.logits.float()
benim = F.mse_loss(logit, hedef[:8][mk[:8]].view(8, -1, 1536))
print(f"HF kaybı {float(cikis.loss):.5f}; kendi hedefimizle MSE {float(benim):.5f}; fark {abs(float(cikis.loss) - float(benim)):.2e}")


def vm_kayip(maske_fn, n=32, tekrar=3):
    ks = []
    for r in range(tekrar):
        for i in range(0, n, 8):
            mk = maske_fn(8)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                o = vmae_on(Xn[i:i + 8], bool_masked_pos=mk)
            ks.append(float(o.loss))
    return float(np.mean(ks)), float(np.std(ks))


print("maske türü ve orana göre piksel yeniden yapılandırma kaybı (32 test klibi, 3 tekrar; küçük = kolay görev):")
vm_sonuc = {}
for ad, fn in (("tüp 0.90", lambda b: tup_maskele(b, T_t, Nxy, 0.90, gen_m, DEV)),
               ("rastgele 0.90", lambda b: rastgele_jeton_maskesi(b, N_, 0.90, gen_m, DEV)),
               ("kare 7/8 (0.875)", lambda b: kare_maskesi(b, T_t, Nxy, 1, gen_m, DEV)),
               ("tüp 0.75", lambda b: tup_maskele(b, T_t, Nxy, 0.75, gen_m, DEV)),
               ("rastgele 0.75", lambda b: rastgele_jeton_maskesi(b, N_, 0.75, gen_m, DEV)),
               ("tüp 0.50", lambda b: tup_maskele(b, T_t, Nxy, 0.50, gen_m, DEV)),
               ("tüp 0.95", lambda b: tup_maskele(b, T_t, Nxy, 0.95, gen_m, DEV))):
    ort_, sd_ = vm_kayip(fn)
    vm_sonuc[ad] = ort_
    print(f"  {ad:18s} kayıp {ort_:.4f} ± {sd_:.4f}")

# görsel: özgün, tüp maskeli girdi, tüp tahmini, rastgele maskeli girdi, rastgele tahmini
gorsel_klip = Xn[:1]
satir_t = [0, 5, 10, 15]


def tahmin_goruntusu(maske):
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        o = vmae_on(gorsel_klip, bool_masked_pos=maske)
    h_, ort_k, std_k = kup_hedefi(X01[:1], 2, 16)
    tam = h_.clone()
    pred = o.logits.float().view(1, -1, 1536)
    tam[maske] = pred.reshape(-1, 1536)
    # tüpçüğü geri ölçekle: (B,N,t*p*p,C) düzeni
    tt = tam.view(1, N_, 512, 3) * std_k + ort_k
    tt = tt.view(1, N_, -1)
    kare_ = kup_birlestir(tt, 16, 224, 224)
    gor_ = h_.clone().view(1, N_, 512, 3) * std_k + ort_k
    gor_[maske.view(1, -1)] = 0.5
    girdi = kup_birlestir(gor_.view(1, N_, -1), 16, 224, 224)
    return girdi[0].clamp(0, 1).cpu().numpy(), kare_[0].clamp(0, 1).cpu().numpy()


mk_t = tup_maskele(1, T_t, Nxy, 0.9, gen_m, DEV)
mk_r = rastgele_jeton_maskesi(1, N_, 0.9, gen_m, DEV)
g_t, p_t = tahmin_goruntusu(mk_t)
g_r, p_r = tahmin_goruntusu(mk_r)
orijinal = X01[0].permute(0, 2, 3, 1).cpu().numpy()
fig, eks = plt.subplots(5, 4, figsize=(8.6, 10.2))
for j, tt_ in enumerate(satir_t):
    for r_, (im_, ad_) in enumerate(((orijinal, "özgün"), (g_t, "tüp %90 girdi"), (p_t, "tüp tahmin"), (g_r, "rastgele %90 girdi"), (p_r, "rastgele tahmin"))):
        eks[r_, j].imshow(im_[tt_])
        eks[r_, j].set_xticks([])
        eks[r_, j].set_yticks([])
        if j == 0:
            eks[r_, j].set_ylabel(ad_, fontsize=8)
        if r_ == 0:
            eks[r_, j].set_title(f"kare {tt_}", fontsize=9)
fig.suptitle("VideoMAE (öz-denetimli): tüp ve rastgele maske, özgün klip MOT17 (test)", fontsize=9)
fig.tight_layout()
fig.savefig(CIKTI / "0035_yeniden_yapilandirma.png", dpi=110)
plt.close(fig)
del vmae_on
torch.cuda.empty_cache()

# şekil: maske türleri (8 zaman dilimi, 14x14) ve ön eğitimli modelin kaybı
fig = plt.figure(figsize=(11, 3.3))
gs = fig.add_gridspec(3, 10, width_ratios=[1] * 8 + [2.5, 7], wspace=0.08, hspace=0.35)
for r, (ad, m) in enumerate((("tüp %90", mt[0]), ("rastgele %90", mr[0]), ("kare 7/8", mf[0]))):
    mm = m.view(T_t, 14, 14).float().numpy()
    for t in range(T_t):
        ek = fig.add_subplot(gs[r, t])
        ek.imshow(mm[t], cmap="gray_r", vmin=0, vmax=1)
        ek.set_xticks([])
        ek.set_yticks([])
        if t == 0:
            ek.set_ylabel(ad, fontsize=7, rotation=0, ha="right", va="center")
        if r == 0:
            ek.set_title(f"t'={t}", fontsize=7)
ek = fig.add_subplot(gs[:, 9])
ad_l = list(vm_sonuc.keys())
ek.barh(range(len(ad_l)), [vm_sonuc[a] for a in ad_l], color="#3b7dd8")
ek.set_yticks(range(len(ad_l)))
ek.set_yticklabels(ad_l, fontsize=7)
ek.invert_yaxis()
ek.set_xlabel("piksel kaybı (küçük = kolay)", fontsize=8)
fig.subplots_adjust(left=0.09, right=0.98, top=0.9, bottom=0.17)
fig.savefig(CIKTI / "0035_tup_maske.png", dpi=110)
plt.close(fig)

# ---------------------------------------------------------------- 7. öznitelikler ve yoklama
baslik("7. Öznitelikler ve yoklama")
import timm

ONB = ONBELLEK / "oznitelik.pt"
if ONB.exists():
    ozn = torch.load(ONB)
    print("öznitelik önbellekten yüklendi")
else:
    ozn = {}
    t0 = time.time()

    def cikar(ad, model, boyut, ileri, bs=8):
        ort_l, tok_l = [], []
        for i in range(0, len(KLIP), bs):
            x = klipleri_tensore(KLIP[i:i + bs], boyut)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                m_, t_ = ileri(model, x)
            ort_l.append(m_.float().cpu())
            tok_l.append(None if t_ is None else t_.half().cpu())
        ozn[ad] = (torch.cat(ort_l), None if tok_l[0] is None else torch.cat(tok_l))
        print(f"  {ad}: ortalama {tuple(ozn[ad][0].shape)}, jeton {None if ozn[ad][1] is None else tuple(ozn[ad][1].shape)}; {time.time() - t0:.0f} sn", flush=True)

    rn = timm.create_model("resnet18.a1_in1k", pretrained=True, num_classes=0).to(DEV).eval()

    def ileri_rn(m, x):
        B, T = x.shape[:2]
        f = m(x.flatten(0, 1)).view(B, T, -1)
        return f.mean(1), None

    cikar("kare torbası (ResNet-18)", rn, 224, ileri_rn)
    del rn

    def ileri_vm(m, x):
        h = m(x.float()).last_hidden_state                              # (B, 1568, 768)
        B, N, D = h.shape
        g_ = h.view(B, 8, 14, 14, D).permute(0, 4, 1, 2, 3)
        g_ = F.avg_pool3d(g_.float(), (1, 2, 2)).permute(0, 2, 3, 4, 1).reshape(B, 8 * 7 * 7, D)
        return h.float().mean(1), g_

    for ad, rep in (("VideoMAE öz-denetimli", "MCG-NJU/videomae-base"), ("VideoMAE K400 ince ayarlı", "MCG-NJU/videomae-base-finetuned-kinetics")):
        mdl = VideoMAEModel.from_pretrained(rep).to(DEV).eval()
        cikar(ad, mdl, 224, ileri_vm)
        del mdl
        torch.cuda.empty_cache()

    def ileri_vj(m, x):
        h = m(x, skip_predictor=True).last_hidden_state                 # (B, 2048, 1024)
        B, N, D = h.shape
        g_ = h.view(B, 8, 16, 16, D).permute(0, 4, 1, 2, 3)
        g_ = F.avg_pool3d(g_.float(), (1, 2, 2)).permute(0, 2, 3, 4, 1).reshape(B, 8 * 8 * 8, D)
        return h.float().mean(1), g_

    vj = VJEPA2Model.from_pretrained("facebook/vjepa2-vitl-fpc64-256").to(DEV).eval()
    cikar("V-JEPA 2 ViT-L", vj, 256, ileri_vj)
    del vj
    torch.cuda.empty_cache()
    torch.save(ozn, ONB)
    print(f"öznitelik çıkarımı {time.time() - t0:.0f} sn; tepe GPU belleği {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")

pencere_id = torch.tensor([k["pencere"] for k in KLIP])
seq_id = torch.tensor([k["seq"] for k in KLIP])
var_id = torch.tensor([k["varyant"] for k in KLIP])
test_m = torch.tensor([k["test"] for k in KLIP])
GOREV = {
    "görünüm (7 dizi)": (torch.ones(len(KLIP), dtype=torch.bool), seq_id, 7),
    "zaman yönü (ileri/geri)": (torch.ones(len(KLIP), dtype=torch.bool), ((var_id == 2) | (var_id == 4) | (var_id == 5)).long(), 2),
    "hız (adım 1 / adım 4)": ((var_id == 0) | (var_id == 3) | (var_id == 4) | (var_id == 5), ((var_id == 3) | (var_id == 5)).long(), 2),
}
for ad, (sec, y, K) in GOREV.items():
    print(f"görev {ad}: eğitim {int((sec & ~test_m).sum())}, test {int((sec & test_m).sum())}, şans {1 / K:.3f}")


def lojistik(X, y, K, lam):
    W = torch.zeros(X.shape[1], K, device=DEV, requires_grad=True)
    b = torch.zeros(K, device=DEV, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=200, history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        l = F.cross_entropy(X @ W + b, y) + 0.5 * lam * (W ** 2).sum()
        l.backward()
        return l

    opt.step(closure)
    return W.detach(), b.detach()


def dogrusal_yoklama(Xtr, ytr, gtr, Xte, yte, K):
    """Standartlaştırma + L2'li lojistik regresyon; lambda pencere-gruplu 4 katlı çapraz doğrulamayla (yalnız eğitimde)."""
    ort, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr, Xte = (Xtr - ort) / sd, (Xte - ort) / sd
    gu = gtr.unique()
    kat = {int(g_): i % 4 for i, g_ in enumerate(gu[torch.randperm(len(gu), generator=torch.Generator().manual_seed(0))])}
    kat_id = torch.tensor([kat[int(g_)] for g_ in gtr])
    en, en_acc = None, -1
    for lam in (1e-4, 1e-3, 1e-2, 1e-1):
        acc = []
        for k in range(4):
            tr, va = (kat_id != k).to(DEV), (kat_id == k).to(DEV)
            W, b = lojistik(Xtr[tr], ytr[tr], K, lam)
            acc.append(float(((Xtr[va] @ W + b).argmax(1) == ytr[va]).float().mean()))
        if np.mean(acc) > en_acc:
            en, en_acc = lam, float(np.mean(acc))
    W, b = lojistik(Xtr, ytr, K, en)
    return float(((Xte @ W + b).argmax(1) == yte).float().mean()), en


class DikkatliYoklama(nn.Module):
    """Tek öğrenilebilir sorgulu çapraz dikkat havuzlaması + doğrusal sınıflandırıcı (V-JEPA 2'nin 4 bloklu probunun küçük hâli)."""

    def __init__(self, D, K, d=256, kafa=8):
        super().__init__()
        self.ln = nn.LayerNorm(D)
        self.proj = nn.Linear(D, d)
        self.q = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.dikkat = nn.MultiheadAttention(d, kafa, batch_first=True)
        self.cikis = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, K))

    def forward(self, tok):
        h = self.proj(self.ln(tok))
        z, _ = self.dikkat(self.q.expand(tok.shape[0], -1, -1), h, h)
        return self.cikis(z[:, 0])


print(f"dikkatli yoklama parametre sayısı (D=1024, K=2): {sum(p.numel() for p in DikkatliYoklama(1024, 2).parameters())}; doğrusal yoklama: {1024 * 2 + 2}")


def dikkatli_yoklama(Ttr, ytr, Tte, yte, K, tohum, epok=40):
    torch.manual_seed(tohum)
    m = DikkatliYoklama(Ttr.shape[-1], K).to(DEV)
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=0.05)
    n = len(Ttr)
    adim = epok * math.ceil(n / 64)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=adim, pct_start=0.1)
    for ep in range(epok):
        perm = torch.randperm(n)
        for i in range(0, n, 64):
            idx = perm[i:i + 64]
            kayip = F.cross_entropy(m(Ttr[idx].to(DEV).float()), ytr[idx].to(DEV))
            opt.zero_grad()
            kayip.backward()
            opt.step()
            sch.step()
    m.eval()
    with torch.no_grad():
        p = torch.cat([m(Tte[i:i + 64].to(DEV).float()).argmax(1).cpu() for i in range(0, len(Tte), 64)])
    return float((p == yte).float().mean())


MODELLER = list(ozn.keys())
sonuc = {}
t0 = time.time()
print("\nTest doğruluğu (yoklama; öznitelikler dondurulmuş):")
print(f"{'görev':28s} {'model':28s} {'doğrusal':>9s} {'dikkatli (3 tohum)':>22s}")
for gad, (sec, y, K) in GOREV.items():
    tr = sec & ~test_m
    te = sec & test_m
    for md in MODELLER:
        ort_f, tok_f = ozn[md]
        Xtr, Xte = ort_f[tr].to(DEV), ort_f[te].to(DEV)
        acc_d, lam = dogrusal_yoklama(Xtr, y[tr].to(DEV), pencere_id[tr], Xte, y[te].to(DEV), K)
        if tok_f is None or gad.startswith("görünüm"):
            dik = None
            dik_s = "-"
        else:
            dik = [dikkatli_yoklama(tok_f[tr], y[tr], tok_f[te], y[te], K, s) for s in range(3)]
            dik_s = f"{np.mean(dik):.3f} ± {np.std(dik):.3f}"
        sonuc[(gad, md)] = (acc_d, dik)
        print(f"{gad:28s} {md:28s} {acc_d:9.3f} {dik_s:>22s}   (n_test {int(te.sum())}, lambda {lam:g})", flush=True)
print(f"yoklama süresi {time.time() - t0:.0f} sn")
n_te_yon = int((test_m).sum())
print(f"binom standart hatası sqrt(p(1-p)/n): p=0.85, n={n_te_yon} (yön) -> {math.sqrt(0.85 * 0.15 / n_te_yon):.3f}; aynı pencerenin klipleri bağımlı olduğundan gerçek belirsizlik daha büyüktür")

fig, eks = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
renk = {"doğrusal": "#8aa6c8", "dikkatli": "#1f5fa8"}
for ek, (gad, (sec, y, K)) in zip(eks, GOREV.items()):
    xs = np.arange(len(MODELLER))
    ek.bar(xs - 0.2, [sonuc[(gad, m)][0] for m in MODELLER], 0.4, color=renk["doğrusal"], label="doğrusal")
    ek.bar(xs + 0.2, [np.mean(sonuc[(gad, m)][1]) if sonuc[(gad, m)][1] else 0 for m in MODELLER], 0.4, color=renk["dikkatli"], label="dikkatli")
    ek.axhline(1 / K, color="k", ls="--", lw=0.8)
    ek.set_title(gad, fontsize=9)
    ek.set_xticks(xs)
    ek.set_xticklabels(["torba", "VMAE\nöz-den.", "VMAE\nK400", "V-JEPA 2"], fontsize=7)
    ek.set_ylim(0, 1.05)
eks[0].set_ylabel("test doğruluğu", fontsize=8)
h_, l_ = eks[0].get_legend_handles_labels()
fig.legend(h_, l_, fontsize=7, loc="lower center", ncol=2)
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(CIKTI / "0035_yoklama.png", dpi=110)
plt.close(fig)

# ---------------------------------------------------------------- 8. V-JEPA 2
baslik("8. V-JEPA 2: bağlam-yalnız kodlayıcı, öngörücü, gizil L1 kaybı")
vj = VJEPA2Model.from_pretrained("facebook/vjepa2-vitl-fpc64-256").to(DEV).eval()
print(f"kodlayıcı {sum(p.numel() for p in vj.encoder.parameters()) / 1e6:.1f} M parametre ({vj.config.num_hidden_layers} blok, D={vj.config.hidden_size}); "
      f"öngörücü {sum(p.numel() for p in vj.predictor.parameters()) / 1e6:.1f} M ({vj.config.pred_num_hidden_layers} blok, D={vj.config.pred_hidden_size})")


def jepa_ileri(model, x, ctx_ids, tgt_ids):
    """Kodlayıcı yalnız bağlam jetonlarını görür; öngörücü hedef konumlar için gizil öznitelik üretir."""
    enc, P = model.encoder, model.predictor
    h = enc.embeddings(x)
    D = h.shape[-1]
    hc = torch.gather(h, 1, ctx_ids.unsqueeze(-1).expand(-1, -1, D))
    for layer in enc.layer:
        hc = layer(hc, ctx_ids)[0]
    hc = enc.layernorm(hc)
    emb, masks = P.embeddings(hc, [ctx_ids], [tgt_ids])
    sirala = torch.argsort(masks, dim=1)
    hh, pm = P.sort_tokens(emb, masks, sirala)
    for layer in P.layer:
        hh = layer(hh, pm)[0]
    hh = P.layernorm(hh)
    hh = P.unsort_tokens(hh, sirala)[:, ctx_ids.shape[1]:]
    return P.proj(hh), hc


xj = klipleri_tensore(ornek[:4], 256)
N_j = 2048
tum = torch.arange(N_j, device=DEV).unsqueeze(0).repeat(4, 1)
with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
    hf_o = vj(xj, skip_predictor=False)
    ben_p, ben_h = jepa_ileri(vj, xj, tum, tum)
print(f"tam bağlam: kendi sarmalayıcımız ile HF öngörücü çıktısı farkı (maks) {float((hf_o.predictor_output.last_hidden_state.float() - ben_p.float()).abs().max()):.2e}; "
      f"kodlayıcı farkı {float((hf_o.last_hidden_state.float() - ben_h.float()).abs().max()):.2e}")


def blok_maskesi(B, oran_hedef, gen, kare_sayisi=8, G=16):
    """V-JEPA tarzı uzamsal blok maskesi: dikdörtgen bloklar bütün zaman dilimlerinde maskeli. Döner (B, N) bool, True: maskeli."""
    m = torch.zeros(B, G, G, dtype=torch.bool)
    for b in range(B):
        while m[b].float().mean() < oran_hedef:
            alan = float(torch.empty(1).uniform_(0.15, 0.40, generator=gen))
            en_boy = float(torch.empty(1).uniform_(0.75, 1.5, generator=gen))
            h = max(2, min(G, round(math.sqrt(alan * G * G * en_boy))))
            w = max(2, min(G, round(math.sqrt(alan * G * G / en_boy))))
            y0 = int(torch.randint(0, G - h + 1, (1,), generator=gen))
            x0 = int(torch.randint(0, G - w + 1, (1,), generator=gen))
            m[b, y0:y0 + h, x0:x0 + w] = True
        k_xy = round(oran_hedef * G * G)
        fazla = int(m[b].sum()) - k_xy
        if fazla > 0:                                                 # eşit sayıda maskeli jeton için fazlayı rastgele aç
            ids = m[b].flatten().nonzero().flatten()
            sec = ids[torch.randperm(len(ids), generator=gen)[:fazla]]
            f = m[b].flatten().clone()
            f[sec] = False
            m[b] = f.view(G, G)
    return m.view(B, 1, G * G).expand(B, kare_sayisi, G * G).reshape(B, -1)


def jepa_deneyi(mask_fn, n_klip=24, bs=4):
    l1, l1_ort, l1_ham, l1_ort_ham, ham_sd = [], [], [], [], []
    for i in range(0, n_klip, bs):
        x = klipleri_tensore(ornek[i:i + bs] if i + bs <= len(ornek) else ornek[i:], 256)
        mk = mask_fn(x.shape[0]).to(DEV)
        n_m = int(mk[0].sum())
        tgt = mk.nonzero()[:, 1].view(x.shape[0], n_m)
        ctx = (~mk).nonzero()[:, 1].view(x.shape[0], -1)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            hedef_t = vj(x, skip_predictor=True).last_hidden_state.float()
            tah, hc = jepa_ileri(vj, x, ctx, tgt)
        D = hedef_t.shape[-1]
        ham_sd.append(float(hedef_t.std()))
        ham_hd = torch.gather(hedef_t, 1, tgt.unsqueeze(-1).expand(-1, -1, D))
        ham_taban = torch.gather(hedef_t, 1, ctx.unsqueeze(-1).expand(-1, -1, D)).mean(1, keepdim=True)
        l1_ham.append(float((tah.float() - ham_hd).abs().mean()))
        l1_ort_ham.append(float((ham_taban - ham_hd).abs().mean()))
        hedef_t = F.layer_norm(hedef_t, (D,))                       # hedef: afinsiz LayerNorm'dan geçmiş kodlayıcı çıktısı (birim varyans)
        hd = torch.gather(hedef_t, 1, tgt.unsqueeze(-1).expand(-1, -1, D))
        l1.append(float((tah.float() - hd).abs().mean()))
        taban = torch.gather(hedef_t, 1, ctx.unsqueeze(-1).expand(-1, -1, D)).mean(1, keepdim=True)
        l1_ort.append(float((taban - hd).abs().mean()))
    print(f"  (ham kodlayıcı çıktısının standart sapması {np.mean(ham_sd):.3f})")
    return float(np.mean(l1)), float(np.mean(l1_ort)), float(np.mean(l1_ham)), float(np.mean(l1_ort_ham))


gj = torch.Generator().manual_seed(0)
print("gizil L1 kaybı (24 test klibi; hedef = tam girdinin kodlayıcı çıktısı + afinsiz LayerNorm; bağlam-ortalaması tabanı yanda):")
for ad, fn in (("uzamsal blok, tüm zamanlarda, ~%60", lambda b: blok_maskesi(b, 0.6, gj)),
               ("rastgele jeton, %60", lambda b: rastgele_jeton_maskesi(b, N_j, 0.6, None, "cpu"))):
    l1, taban, l1h, tabanh = jepa_deneyi(fn)
    print(f"  {ad:38s} öngörücü L1 {l1:.4f}; bağlam-ortalaması L1 {taban:.4f}; oran {l1 / taban:.3f}; LayerNorm'suz hedefte {l1h:.4f} ve {tabanh:.4f}")


def rope_standart(x, poz):
    """Standart 1B RoPE: (2i, 2i+1) çifti aynı açıyla döner (Su ve ark.)."""
    D = x.shape[-1]
    omega = 1.0 / 10000 ** (torch.arange(D // 2, dtype=x.dtype) / (D / 2))
    aci = poz.unsqueeze(-1) * omega
    c, s_ = aci.cos(), aci.sin()
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack((x1 * c - x2 * s_, x1 * s_ + x2 * c), dim=-1).flatten(-2)


def rope_hf(x, poz):
    """HF düzeni: cos ve sin D/2 uzunluğunda üretilip art arda tekrarlanır; j. elemanın açısı omega[j mod D/2]."""
    D = x.shape[-1]
    omega = 1.0 / 10000 ** (torch.arange(D // 2, dtype=x.dtype) / (D / 2))
    aci = poz.unsqueeze(-1) * omega
    c, s_ = torch.cat([aci.cos()] * 2, dim=-1), torch.cat([aci.sin()] * 2, dim=-1)
    y1, y2 = x.unflatten(-1, (-1, 2)).unbind(dim=-1)
    y = torch.stack((-y2, y1), dim=-1).flatten(-2)
    return x * c + y * s_


from transformers.models.vjepa2.modeling_vjepa2 import rotate_queries_or_keys

xq = torch.randn(1, 2, 5, 64, dtype=torch.float64)
pz = torch.arange(5, dtype=torch.float64).view(1, 1, 5).expand(1, 2, 5)
print(f"HF düzeni: kendi rope_hf ile HF rotate_queries_or_keys farkı (maks) {float((rope_hf(xq, pz) - rotate_queries_or_keys(xq, pz)).abs().max()):.2e}")
D_h = 64
q_, k_ = torch.randn(D_h, dtype=torch.float64), torch.randn(D_h, dtype=torch.float64)


def rope_3b(x, t, h, w, f):
    d = 2 * ((D_h // 3) // 2)
    parcalar = [f(x[s:s + d], torch.tensor(float(p), dtype=torch.float64)) for s, p in zip((0, d, 2 * d), (t, h, w))]
    return torch.cat(parcalar + [x[3 * d:]])


d_ = 2 * ((D_h // 3) // 2)
print(f"3B bölme: baş boyutu {D_h} = 3 x {d_} (zaman, yükseklik, genişlik) + {D_h - 3 * d_} döndürülmeyen")
for ad_f, f in (("standart", rope_standart), ("HF düzeni", rope_hf)):
    sk1 = rope_3b(q_, 2, 5, 7, f) @ rope_3b(k_, 3, 9, 4, f)
    sk2 = rope_3b(q_, 12, 15, 20, f) @ rope_3b(k_, 13, 19, 17, f)
    sk3 = rope_3b(q_, 2, 5, 7, f) @ rope_3b(k_, 3, 9, 5, f)
    print(f"  {ad_f:10s}: skor {float(sk1):+.4f}; aynı göreli konum, (+10,+10,+13) ötelenmiş {float(sk2):+.4f} (fark {float((sk1 - sk2).abs()):.2e}); göreli konum değişince fark {float((sk1 - sk3).abs()):.3f}")
del vj
torch.cuda.empty_cache()

# ---------------------------------------------------------------- 9. oyuncak denemeler
baslik("9. Oyuncak denemeler: L1/L2, çöküş, CEM")
c_grid = np.linspace(-1, 11, 12001)
y_v, y_p = np.array([0.0, 10.0]), np.array([0.7, 0.3])
l2 = [(y_p * (y_v - c) ** 2).sum() for c in c_grid]
l1_ = [(y_p * np.abs(y_v - c)).sum() for c in c_grid]
print(f"hedef 0 (olasılık 0.7) ve 10 (0.3): L2 en iyi c = {c_grid[int(np.argmin(l2))]:.2f} (ortalama 3), L1 en iyi c = {c_grid[int(np.argmin(l1_))]:.2f} (medyan 0)")
print(f"  L2 en iyi kayıp {min(l2):.2f}; L1 en iyi kayıp {min(l1_):.2f}")


def cokus_denemesi(mod, adim=1500, tohum=0):
    g_ = torch.Generator().manual_seed(tohum)
    d_in, d_z = 8, 4
    A = torch.randn(d_in, d_in, generator=g_) / math.sqrt(d_in)
    E = nn.Linear(d_in, d_z, bias=False)
    P = nn.Linear(d_z, d_z, bias=False)
    Eh = nn.Linear(d_in, d_z, bias=False)
    Eh.load_state_dict(E.state_dict())
    opt = torch.optim.Adam(list(E.parameters()) + list(P.parameters()), lr=3e-3)
    for _ in range(adim):
        x = torch.randn(256, d_in, generator=g_)
        y = x @ A + 0.1 * torch.randn(256, d_in, generator=g_)             # ikinci görünüm
        if mod == "stop-gradient yok":
            hedef = E(y)
        elif mod == "stop-gradient (EMA'sız)":
            hedef = E(y).detach()
        else:
            with torch.no_grad():
                hedef = Eh(y)
        kayip = (P(E(x)) - hedef).abs().mean()
        opt.zero_grad()
        kayip.backward()
        opt.step()
        if mod == "stop-gradient + EMA":
            with torch.no_grad():
                for a, b in zip(Eh.parameters(), E.parameters()):
                    a.mul_(0.99).add_(b, alpha=0.01)
    with torch.no_grad():
        xs = torch.randn(2000, d_in, generator=g_)
        z = E(xs)
        return float(kayip), float(z.std(0).mean())


for mod in ("stop-gradient yok", "stop-gradient (EMA'sız)", "stop-gradient + EMA"):
    kay, sd = cokus_denemesi(mod)
    print(f"  {mod:26s} son L1 {kay:.4f}; öznitelik standart sapması (boyut ortalaması) {sd:.4f}")


tah_e = torch.tensor([[1., 2., 3.], [0., 1., 0.]])
hed_e = torch.tensor([[2., 2., 1.], [0., 3., 0.]])
print(f"elle örnek L1/L2: |fark| = {(tah_e - hed_e).abs().tolist()}; L1 ortalama {float((tah_e - hed_e).abs().mean()):.4f}; MSE {float(((tah_e - hed_e) ** 2).mean()):.4f}")
h_e = torch.tensor([[1., 0.], [0., 1.], [1., 1.]])
q_e = torch.tensor([1., 2.])
sk_e = h_e @ q_e / math.sqrt(2)
w_e = torch.softmax(sk_e, 0)
print(f"elle örnek dikkatli havuzlama: skorlar {[round(float(x), 4) for x in sk_e]}, ağırlıklar {[round(float(x), 4) for x in w_e]}, havuz {[round(float(x), 4) for x in (w_e @ h_e)]}; ortalama havuz {[round(float(x), 4) for x in h_e.mean(0)]}")
a_e = torch.tensor([0.2, -0.1, 0.05, 0.3, -0.3, 0.1])
E_e = (a_e - 0.15).abs()
el_e = E_e.argsort()[:3]
print(f"elle örnek CEM (tek boyut, hedef 0.15): enerji {[round(float(x), 2) for x in E_e]}; elit dizinler {sorted(el_e.tolist())}; yeni ortalama {float(a_e[el_e].mean()):.4f}, yeni std {float(a_e[el_e].std()):.4f}")


def l1_topu_izdusumu(a, r):
    n = a.abs().sum(-1, keepdim=True)
    return a * torch.clamp(r / n.clamp_min(1e-9), max=1.0)


def cem_planla(z0, zg, Bm, T, tohum, N=256, k=32, tur=6, r=0.075):
    g_ = torch.Generator().manual_seed(tohum)
    mu, sg = torch.zeros(T, Bm.shape[1]), torch.ones(T, Bm.shape[1])
    gecmis = []
    for _ in range(tur):
        a = l1_topu_izdusumu(mu + sg * torch.randn(N, T, Bm.shape[1], generator=g_), r)
        zT = z0 + (a @ Bm.T).sum(1)                                     # doğrusal gizil dünya: z_{k+1} = z_k + B a_k
        E = (zT - zg).abs().sum(1)                                      # L1 enerji, denklem (5)
        en = E.argsort()[:k]
        mu, sg = a[en].mean(0), a[en].std(0) + 1e-4
        gecmis.append(float(E[en].mean()))
    return mu, gecmis


gp = torch.Generator().manual_seed(3)
Bm = torch.randn(6, 3, generator=gp)
z0 = torch.randn(6, generator=gp)
a_dogru = l1_topu_izdusumu(torch.randn(4, 3, generator=gp), 0.075)
zg = z0 + (a_dogru @ Bm.T).sum(0)
mu, gec = cem_planla(z0, zg, Bm, 4, 0)
print(f"CEM (gizil boyut 6, eylem 3, ufuk 4, N 256, k 32, tur 6, L1 topu r=0.075):")
print(f"  başlangıç enerjisi (eylemsiz) {float((z0 - zg).abs().sum()):.4f}")
print("  tur başına elit ortalama enerji:", [round(e, 4) for e in gec])
mu_proj = l1_topu_izdusumu(mu, 0.075)
print(f"  planın enerjisi {float((z0 + (mu_proj @ Bm.T).sum(0) - zg).abs().sum()):.4f}; gerçek eylem dizisinin enerjisi 0")
print(f"  eylem toplamı (plan) {[round(float(x), 4) for x in mu_proj.sum(0)]}; gerçek eylem toplamı {[round(float(x), 4) for x in a_dogru.sum(0)]} (z yalnız toplama bağlı)")

# ---------------------------------------------------------------- 10. gecikme
baslik("10. Gerçek zamanlı: klip uzunluğu ve gecikme")
vj = VJEPA2Model.from_pretrained("facebook/vjepa2-vitl-fpc64-256").to(DEV).eval()
vm = VideoMAEModel.from_pretrained("MCG-NJU/videomae-base").to(DEV).eval()


def olc(fn, x, n=15):
    for _ in range(2):
        fn(x)
    torch.cuda.synchronize()
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        fn(x)
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t)
    return float(np.median(ts))


def ileri_j(x):
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        return vj(x, skip_predictor=True).last_hidden_state


def ileri_v(x):
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        return vm(x).last_hidden_state


print(f"{'model':16s} {'kare':>5s} {'jeton':>6s} {'FLOP formül':>12s} {'FLOP ölçülen':>13s} {'ms':>8s}  pencere(sn, 30fps, adım 2)  karar gecikmesi")
gec_tablo = []
for T in (8, 16, 32, 64):
    x = torch.randn(1, T, 3, 256, 256, device=DEV)
    n = (T // 2) * 256
    form = 24 * vit_blok_flop(n, 1024) + 2 * n * 3 * 2 * 16 * 16 * 1024
    with FlopCounterMode(display=False) as fc:
        ileri_j(x)
    ms = olc(ileri_j, x) * 1000
    pencere = T * 2 / 30
    gec_tablo.append((T, n, form, fc.get_total_flops(), ms, pencere))
    print(f"{'V-JEPA 2 ViT-L':16s} {T:5d} {n:6d} {form / 1e9:10.1f} G {fc.get_total_flops() / 1e9:11.1f} G {ms:8.1f}  {pencere:6.2f} {pencere + ms / 1000:19.2f}")
x = torch.randn(1, 16, 3, 224, 224, device=DEV)
with FlopCounterMode(display=False) as fc:
    ileri_v(x)
form_v = 12 * vit_blok_flop(1568, 768) + 2 * 1568 * 3 * 2 * 16 * 16 * 768
ms_v = olc(ileri_v, x) * 1000
print(f"{'VideoMAE ViT-B':16s} {16:5d} {1568:6d} {form_v / 1e9:10.1f} G {fc.get_total_flops() / 1e9:11.1f} G {ms_v:8.1f}  {16 * 2 / 30:6.2f} {16 * 2 / 30 + ms_v / 1000:19.2f}")
print(f"FLOP oranı 64 kare / 16 kare (formül): {gec_tablo[3][2] / gec_tablo[1][2]:.2f}; ölçülen süre oranı {gec_tablo[3][4] / gec_tablo[1][4]:.2f}")
print(f"tepe GPU belleği {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
fig, ek = plt.subplots(1, 2, figsize=(8.6, 3.1))
Ts = [g[0] for g in gec_tablo]
ek[0].plot(Ts, [g[2] / 1e9 for g in gec_tablo], "o-", label="formül")
ek[0].plot(Ts, [g[3] / 1e9 for g in gec_tablo], "s--", label="ölçülen")
ek[0].set_xlabel("kare sayısı", fontsize=8)
ek[0].set_ylabel("GFLOP", fontsize=8)
ek[0].legend(fontsize=7)
ek[1].plot(Ts, [g[4] for g in gec_tablo], "o-", label="hesap (ms)")
ek[1].plot(Ts, [g[5] * 1000 for g in gec_tablo], "s--", label="pencere süresi (ms)")
ek[1].set_xlabel("kare sayısı", fontsize=8)
ek[1].legend(fontsize=7)
fig.tight_layout()
fig.savefig(CIKTI / "0035_gecikme.png", dpi=110)
plt.close(fig)
print(f"\ntoplam süre {time.time() - t_bas:.0f} sn")
```

**Çıktı** (bu makinede, GPU kilidi beklemesi hariç yaklaşık 350 saniye; ağırlıklar önceden indirilmiş, öznitelik önbelleği boş, kaynak okuma ve öznitelik çıkarımı dahil; süre satırları her çalıştırmada değişir):

```

=== 1. Tüpcük gömme ===
Elle örnek: video 4x4x4, tüpçük 2x2x2, v(t,y,x) = 10t + 4y + x, w = (1..8)
tüpçük (0,0,0) değerleri: [0.0, 1.0, 4.0, 5.0, 10.0, 11.0, 14.0, 15.0]
8 jeton (sıra: zaman, satır, sütun): [368.0, 440.0, 656.0, 728.0, 1088.0, 1160.0, 1376.0, 1448.0]
Conv3d ile fark (maks): 0.0
HF VideoMAE Conv3d ile fark (maks): 0.00e+00; jeton şekli (2, 1568, 768)
parametre: Conv3d 1180416 = 3*2*16*16*768 + 768
2B yama gömme (ViT-B/16): 590592; 3B / 2B = 1.999
şişirme: durağan videoda 3B gömme = 2B gömme, fark 5.97e-13
jeton sayısı 16 kare 224: 8*14*14 = 1568; 64 kare 256 (V-JEPA 2): 8192; 16 kare 256: 2048

=== 2. 3B evrişim, (2+1)B ve dikkat maliyeti ===
3B 3x3x3, 64->64: 110592 parametre; ara kanal M = floor(t d^2 Ci Co / (d^2 Ci + t Co)) = 144
(2+1)B: 110592 parametre (uzamsal 82944 + zamansal 27648)
MAC (8 zaman, 14x14 çıkış): 3B 173408256, (2+1)B 173408256; ek doğrusal olmayan katman: 1
dikkat çifti: ortak (1568)^2 = 2458624; ayrıştırılmış uzay 307328 + zaman 12544 = 319872; oran 7.69
QK^T ve AV FLOP (4 n^2 D, D=768): ortak 7.553 GFLOP; ayrıştırılmış 0.983 GFLOP
bir ViT-B bloğu (24 n D^2 + 4 n^2 D), n=1568: 29.749 GFLOP; yalnız dikkat payı 0.254

=== 3. Kare örnekleme ===
adım 1: kareler [100, 101, 102, 103] ... [114, 115]; kapsanan 16 kare = 0.53 sn (30 fps)
adım 2: kareler [100, 102, 104, 106] ... [128, 130]; kapsanan 32 kare = 1.07 sn (30 fps)
adım 4: kareler [100, 104, 108, 112] ... [156, 160]; kapsanan 64 kare = 2.13 sn (30 fps)
TSN eşit aralıklı, 600 kareli video, T=16: [31, 61, 93, 122, 161, 188, 227, 262, 306, 367, 399, 446, 468, 510, 560, 589]
ters klip (adım 2, başlangıç 100) ilk 4: [130, 128, 126, 124]

=== 4. Tüp maskeleme ===
Elle örnek: T'=3, Nxy=6 (2x3 ızgara), oran 2/3; gürültü [0.71, 0.12, 0.55, 0.93, 0.3, 0.64]
argsort: [1, 4, 2, 5, 0, 3] -> görünür uzamsal konumlar: [1, 4]
maske (satır = zaman dilimi, 1 = maskeli):
[[1 0 1 1 0 1]
 [1 0 1 1 0 1]
 [1 0 1 1 0 1]]
görünür jeton: 6 / 18
Elle örnek 3: N=8 (2 dilim x 4 konum), 2 görünür jeton, 28 seçimin hepsi: maskeli jetonun karşılığı görünür = 48/168 = 0.2857; formül 1 - C(6,2)/C(7,2) = 0.2857
görünür jeton (tüp, oran 0.9): 152 = 19 konum x 8 zaman; rastgele: 156; kare (7/8 dilim maskeli): 196
tüp maskede her örnekte 8 dilimin haritası aynı mı: True
tüp       P(maskeli jetonun aynı konumda görünür zaman komşusu var) = 0.0000; t±1 komşusu görünür = 0.0000
rastgele  P(maskeli jetonun aynı konumda görünür zaman komşusu var) = 0.5210; t±1 komşusu görünür = 0.1669
kare      P(maskeli jetonun aynı konumda görünür zaman komşusu var) = 1.0000; t±1 komşusu görünür = 0.2499
formül (rastgele, 7 diğer dilim): 1 - C(N-8, n_v)/C(N-1, n_v) = 0.5208; yaklaşık 1 - 0.9^7 = 0.5217
formül (t±1): iç dilim 0.1893; kenar dilim (tek komşu) 0.0996; 6 iç + 2 kenar dilim ağırlıklı 0.1668
ViT-B kodlayıcı blokları: 1568 jeton 357.0 GFLOP; 152 jeton 26.67 GFLOP; oran 13.4
çözücü (4 blok, D=384, 1568 jeton + köprü ve tahmin başı): 40.1 GFLOP; MAE toplamı 66.7 GFLOP; maskesiz kodlayıcıya oran 5.3

=== 5. Veri: MOT17 klipleri ===
diziler: {'02': 600, '04': 1050, '05': 837, '09': 525, '10': 654, '11': 900, '13': 750} toplam 5316 kare, ortadan 256x256 kırpım
pencere 121 (eğitim 89, test 32); klip 726 = pencere x 6 varyant (adım 1, 2, 4; her biri ileri ve ters)
bölme: 128 karelik blok b test ⇔ b mod 3 = 2; blok içinde 32 kare aralıklı pencereler; süre 12 sn (okuma)
hedef şekli (32, 1568, 1536); ortalama kare değeri 0.9980 (yansız normalleştirme, birim varyans)
aynı konum, ardışık tüpçük: normalleştirilmiş MSE 0.9240; aynı zaman dilimi, rastgele başka konum: 1.9809
aynı konum, iki dilim arayla: 1.1294; 7 dilim arayla (ilk-son): 1.3511
aynı konum, d dilim arayla regresyon katsayısı c_d (d = 1..7): [0.537, 0.434, 0.385, 0.361, 0.342, 0.328, 0.323]
ölçekli kopya tabanı, tüp      oran 0.9: maskeli jetonlarda MSE 0.9980; kopyalanabilen maskeli jeton oranı 0.0000
ölçekli kopya tabanı, rastgele oran 0.9: maskeli jetonlarda MSE 0.8950; kopyalanabilen maskeli jeton oranı 0.5235
ölçekli kopya tabanı, rastgele oran 0.75: maskeli jetonlarda MSE 0.8131; kopyalanabilen maskeli jeton oranı 0.8684
ölçekli kopya tabanı, tüp      oran 0.75: maskeli jetonlarda MSE 0.9980; kopyalanabilen maskeli jeton oranı 0.0000

=== 6. Ön eğitimli VideoMAE (MCG-NJU/videomae-base) ===
HF kaybı 0.76361; kendi hedefimizle MSE 0.76361; fark 0.00e+00
maske türü ve orana göre piksel yeniden yapılandırma kaybı (32 test klibi, 3 tekrar; küçük = kolay görev):
  tüp 0.90           kayıp 0.7603 ± 0.0298
  rastgele 0.90      kayıp 0.6397 ± 0.0097
  kare 7/8 (0.875)   kayıp 0.9873 ± 0.0023
  tüp 0.75           kayıp 0.5786 ± 0.0322
  rastgele 0.75      kayıp 0.4619 ± 0.0108
  tüp 0.50           kayıp 0.4365 ± 0.0274
  tüp 0.95           kayıp 0.8707 ± 0.0225

=== 7. Öznitelikler ve yoklama ===
  kare torbası (ResNet-18): ortalama (726, 512), jeton None; 3 sn
  VideoMAE öz-denetimli: ortalama (726, 768), jeton (726, 392, 768); 12 sn
  VideoMAE K400 ince ayarlı: ortalama (726, 768), jeton (726, 392, 768); 22 sn
  V-JEPA 2 ViT-L: ortalama (726, 1024), jeton (726, 512, 1024); 64 sn
öznitelik çıkarımı 66 sn; tepe GPU belleği 3.66 GB
görev görünüm (7 dizi): eğitim 534, test 192, şans 0.143
görev zaman yönü (ileri/geri): eğitim 534, test 192, şans 0.500
görev hız (adım 1 / adım 4): eğitim 356, test 128, şans 0.500
dikkatli yoklama parametre sayısı (D=1024, K=2): 528898; doğrusal yoklama: 2050

Test doğruluğu (yoklama; öznitelikler dondurulmuş):
görev                        model                         doğrusal     dikkatli (3 tohum)
görünüm (7 dizi)             kare torbası (ResNet-18)         1.000                      -   (n_test 192, lambda 0.0001)
görünüm (7 dizi)             VideoMAE öz-denetimli            1.000                      -   (n_test 192, lambda 0.0001)
görünüm (7 dizi)             VideoMAE K400 ince ayarlı        1.000                      -   (n_test 192, lambda 0.0001)
görünüm (7 dizi)             V-JEPA 2 ViT-L                   1.000                      -   (n_test 192, lambda 0.0001)
zaman yönü (ileri/geri)      kare torbası (ResNet-18)         0.500                      -   (n_test 192, lambda 0.0001)
zaman yönü (ileri/geri)      VideoMAE öz-denetimli            0.870          0.823 ± 0.009   (n_test 192, lambda 0.1)
zaman yönü (ileri/geri)      VideoMAE K400 ince ayarlı        0.776          0.882 ± 0.002   (n_test 192, lambda 0.01)
zaman yönü (ileri/geri)      V-JEPA 2 ViT-L                   0.797          0.910 ± 0.011   (n_test 192, lambda 0.0001)
hız (adım 1 / adım 4)        kare torbası (ResNet-18)         0.469                      -   (n_test 128, lambda 0.1)
hız (adım 1 / adım 4)        VideoMAE öz-denetimli            0.906          0.956 ± 0.013   (n_test 128, lambda 0.0001)
hız (adım 1 / adım 4)        VideoMAE K400 ince ayarlı        0.969          0.953 ± 0.006   (n_test 128, lambda 0.0001)
hız (adım 1 / adım 4)        V-JEPA 2 ViT-L                   0.969          0.961 ± 0.011   (n_test 128, lambda 0.0001)
yoklama süresi 232 sn
binom standart hatası sqrt(p(1-p)/n): p=0.85, n=192 (yön) -> 0.026; aynı pencerenin klipleri bağımlı olduğundan gerçek belirsizlik daha büyüktür

=== 8. V-JEPA 2: bağlam-yalnız kodlayıcı, öngörücü, gizil L1 kaybı ===
kodlayıcı 303.9 M parametre (24 blok, D=1024); öngörücü 22.1 M (12 blok, D=384)
tam bağlam: kendi sarmalayıcımız ile HF öngörücü çıktısı farkı (maks) 0.00e+00; kodlayıcı farkı 0.00e+00
gizil L1 kaybı (24 test klibi; hedef = tam girdinin kodlayıcı çıktısı + afinsiz LayerNorm; bağlam-ortalaması tabanı yanda):
  (ham kodlayıcı çıktısının standart sapması 3.129)
  uzamsal blok, tüm zamanlarda, ~%60     öngörücü L1 0.5735; bağlam-ortalaması L1 0.6042; oran 0.949; LayerNorm'suz hedefte 1.9210 ve 1.8849
  (ham kodlayıcı çıktısının standart sapması 3.129)
  rastgele jeton, %60                    öngörücü L1 0.5734; bağlam-ortalaması L1 0.5931; oran 0.967; LayerNorm'suz hedefte 1.9240 ve 1.8557
HF düzeni: kendi rope_hf ile HF rotate_queries_or_keys farkı (maks) 0.00e+00
3B bölme: baş boyutu 64 = 3 x 20 (zaman, yükseklik, genişlik) + 4 döndürülmeyen
  standart  : skor -4.2968; aynı göreli konum, (+10,+10,+13) ötelenmiş -4.2968 (fark 3.55e-15); göreli konum değişince fark 1.356
  HF düzeni : skor -0.0325; aynı göreli konum, (+10,+10,+13) ötelenmiş -4.0671 (fark 4.03e+00); göreli konum değişince fark 0.595

=== 9. Oyuncak denemeler: L1/L2, çöküş, CEM ===
hedef 0 (olasılık 0.7) ve 10 (0.3): L2 en iyi c = 3.00 (ortalama 3), L1 en iyi c = 0.00 (medyan 0)
  L2 en iyi kayıp 21.00; L1 en iyi kayıp 3.00
  stop-gradient yok          son L1 0.0008; öznitelik standart sapması (boyut ortalaması) 0.0006
  stop-gradient (EMA'sız)    son L1 0.0852; öznitelik standart sapması (boyut ortalaması) 1.0475
  stop-gradient + EMA        son L1 0.0880; öznitelik standart sapması (boyut ortalaması) 1.0894
elle örnek L1/L2: |fark| = [[1.0, 0.0, 2.0], [0.0, 2.0, 0.0]]; L1 ortalama 0.8333; MSE 1.5000
elle örnek dikkatli havuzlama: skorlar [0.7071, 1.4142, 2.1213], ağırlıklar [0.14, 0.284, 0.576], havuz [0.716, 0.86]; ortalama havuz [0.6667, 0.6667]
elle örnek CEM (tek boyut, hedef 0.15): enerji [0.05, 0.25, 0.1, 0.15, 0.45, 0.05]; elit dizinler [0, 2, 5]; yeni ortalama 0.1167, yeni std 0.0764
CEM (gizil boyut 6, eylem 3, ufuk 4, N 256, k 32, tur 6, L1 topu r=0.075):
  başlangıç enerjisi (eylemsiz) 0.2493
  tur başına elit ortalama enerji: [0.1546, 0.1214, 0.1062, 0.0795, 0.0839, 0.0712]
  planın enerjisi 0.0159; gerçek eylem dizisinin enerjisi 0
  eylem toplamı (plan) [0.0033, -0.0169, 0.0446]; gerçek eylem toplamı [0.003, -0.0164, 0.0475] (z yalnız toplama bağlı)

=== 10. Gerçek zamanlı: klip uzunluğu ve gecikme ===
model             kare  jeton  FLOP formül  FLOP ölçülen       ms  pencere(sn, 30fps, adım 2)  karar gecikmesi
V-JEPA 2 ViT-L       8   1024      724.8 G       724.8 G     92.9    0.53                0.63
V-JEPA 2 ViT-L      16   2048     1655.7 G      1655.7 G    101.1    1.07                1.17
V-JEPA 2 ViT-L      32   4096     4136.1 G      4136.1 G    165.0    2.13                2.30
V-JEPA 2 ViT-L      64   8192    11570.6 G     11570.6 G    311.6    4.27                4.58
VideoMAE ViT-B      16   1568      360.7 G       360.7 G     11.5    1.07                1.08
FLOP oranı 64 kare / 16 kare (formül): 6.99; ölçülen süre oranı 3.08
tepe GPU belleği 3.93 GB

toplam süre 350 sn
```

**Okuma.**

- **1. bölüm:** Örnek 1'in sekiz jetonu birebir çıkar (368, 440, 656, 728, 1088, 1160, 1376, 1448). `F.conv3d` ile fark 0; HF VideoMAE'nin `Conv3d` ağırlıklarıyla fark 0,00 (jeton şekli 2×1568×768). Parametre 1 180 416; 2B yama gömmesi 590 592 (oran 1,999). Şişirme: durağan videoda 3B ve 2B gömme farkı 5,97×10⁻¹³ (float64). Jeton sayıları 1568, 8192, 2048.
- **2. bölüm:** 3B ve (2+1)B ikisi de 110 592 parametre (ara kanal 144; uzamsal 82 944, zamansal 27 648); MAC ikisinde 173 408 256. Ortak dikkat 2 458 624 çift, ayrıştırılmış 307 328 + 12 544 = 319 872 (oran 7,69). Çarpım FLOP'u 7,553 ve 0,983 GFLOP; ViT-B bloğu 29,749 GFLOP, dikkat payı 0,254.
- **3. bölüm:** adım 1, 2, 4 için 0,53; 1,07; 2,13 sn. TSN indeksleri her parçadan bir kare (31, 61, 93, ...). Ters klip indeksi 130, 128, 126, 124.
- **4. bölüm:** Örnek 2 satırları birebir (`argsort` (1, 4, 2, 5, 0, 3), görünür konumlar {1, 4}, 6/18 görünür). Örnek 3: 48/168 = 0,2857; formül 0,2857. Tüp maskede 152 jeton (19 konum × 8); rastgele 156; kare 196. 4096 maskede 8 dilimin haritası her örnekte aynı: `True`. Aynı konumda görünür karşılık olasılığı: tüp 0,0000; rastgele 0,5210 (formül 0,5208); kare 1,0000. *t* ± 1 komşusu: tüp 0,0000; rastgele 0,1669 (formül 0,1668); kare 0,2499. ViT-B kodlayıcı 357,0 → 26,67 GFLOP (13,4 kat); çözücü 40,1; MAE toplamı 66,7 GFLOP (5,3 kat).
- **5. bölüm:** 7 dizi, 5316 kare; 121 pencere (89 eğitim, 32 test); 726 klip. Hedefin ortalama karesi 0,9980 (=511/512). Ardışık tüpçük MSE 0,9240; rastgele konum 1,9809; `c_d` 0,537'den 0,323'e düşer. Ölçekli kopya tabanı: tüp (iki oran) 0,9980 ve kopyalanabilir 0; rastgele %90 0,8950 (kopyalanabilir 0,5235); rastgele %75 0,8131 (0,8684).
- **6. bölüm:** HF kaybı 0,76361 ve kendi hedefimizle MSE 0,76361: fark 0. Piksel kaybı (32 klip, 3 tekrar): tüp %90 0,7603 ± 0,0298; rastgele %90 0,6397 ± 0,0097; kare 7/8 0,9873; tüp %75 0,5786; rastgele %75 0,4619; tüp %50 0,4365; tüp %95 0,8707. Tüp oranı arttıkça kayıp artar; aynı oranda rastgele maske tüpten kolaydır. Şekil 2-3 bu bölümden gelir.
- **7. bölüm:** öznitelik çıkarımı toplam 66 sn (726 klip, 4 model); tepe GPU belleği 3,66 GB. İleri/geri: kare torbası tam 0,500; VideoMAE öz-denetimli 0,870 (doğrusal) ve 0,823 (dikkatli); VideoMAE K400 0,776 ve 0,882; V-JEPA 2 0,797 ve 0,910. Dikkatli yoklama doğrusaldan K400'de +10,6, V-JEPA 2'de +11,3 puan iyi; öz-denetimli VideoMAE'de 4,7 puan kötü. Hız: torba 0,469; video modelleri 0,906-0,969 (doğrusal), 0,953-0,961 (dikkatli). Görünüm: hepsi 1,000 (doygun). Test 192 klip için standart hata 0,026; modeller arası farklar büyük ölçüde gürültü düzeyindedir (Hata 8). Dikkatli yoklama 528 898 parametre, doğrusal 2050.
- **8. bölüm:** öngörücü ve kodlayıcı sarmalayıcımızla HF farkı 0,00. Gizil L1 (afinsiz LayerNorm'lu hedef): blok maskesi 0,5735, taban 0,6042 (oran 0,949); rastgele jeton 0,5734, taban 0,5931 (0,967). Ham hedefte L1 1,92 ve taban 1,85-1,89: öngörücü tabanın altında değil. RoPE: `rope_hf` ile HF farkı 0; standart RoPE'de öteleme farkı 3,55×10⁻¹⁵, HF düzeninde 4,03.
- **9. bölüm:** L2 eniyisi 3,00 (kayıp 21,00), L1 eniyisi 0,00 (3,00). Çöküş denemesi: stop-gradient yok 0,0008 ve 0,0006; stop-gradient 0,0852 ve 1,0475; stop-gradient + EMA 0,0880 ve 1,0894. Elle örneklerin sayıları birebir çıkar. CEM: başlangıç enerjisi 0,2493; elit ortalama enerji 0,1546'dan 0,0712'ye iner; plan enerjisi 0,0159; eylem toplamları eşleşir.
- **10. bölüm:** formül ile ölçülen FLOP eşit (724,8; 1655,7; 4136,1; 11570,6 GFLOP; VideoMAE ViT-B 360,7). Süreler (ms, GPU paylaşımlı, her çalıştırmada değişir): 8 kare 92,9; 16 kare 101,1; 32 kare 165,0; 64 kare 311,6; VideoMAE 11,5. 64/16 kare: FLOP 6,99 kat, süre 3,08 kat. Tepe GPU belleği 3,93 GB.

![Üç görevde dört modelin doğrusal ve dikkatli yoklama test doğruluğu](gorsel/k1-sek-06.png)

*Şekil 6. Yoklama sonuçları (dondurulmuş öznitelikler, MOT17 test blokları). Sol: 7 dizili görünüm görevi (hepsi 1,000, doygun). Orta: zaman yönü (ileri/geri; kesikli çizgi şans 0,5). Sağ: hız (adım 1 ve 4). "torba": ResNet-18 kare özniteliklerinin ortalaması, ileri/geri görevinde tam 0,5. Dikkatli yoklama çubukları üç tohumun ortalamasıdır; torba için dikkatli yoklama yoktur. Test kümesi küçüktür (Hata 8).*

![V-JEPA 2 ViT-L için kare sayısına göre FLOP ve hesap süresi, pencere süresi](gorsel/k1-sek-07.png)

*Şekil 7. Sol: V-JEPA 2 ViT-L ileri geçiş FLOP'u, formül ve `FlopCounterMode` (üst üste biner). Sağ: hesap süresi (ms) ve klip pencere süresi (30 fps, adım 2). Pencere süresi hesap süresini kısa kliplerden itibaren geçer; gecikmeyi belirleyen pencere süresidir (Bölüm 16).*

### Sık yapılan hatalar

**Hata 1: Sırasız kare özniteliğiyle zaman yönü ya da hız beklemek.** Belirti: ileri/geri görevinde doğruluk tam 0,5'te takılır, eğitimle değişmez. Neden: kare özniteliklerini ortalayan ya da torbalayan bir model ters klibe aynı çıktıyı verir (Bölüm 5, önerme). Düzeltme: zaman eksenini koruyan bir model kullan (tüpçük jetonları, ortak uzay-zaman dikkati) ya da kare özniteliklerini sıra bilgisiyle birleştir. Kodda kare torbası ResNet-18: ileri/geri 0,500; video modelleri 0,78-0,91.

**Hata 2: Video MAE'de maskeyi her jetona bağımsız uygulamak.** Belirti: kayıp çabuk düşer ama temsil zayıf kalır. Neden: maskeli bir tüpçüğün komşu dilimdeki karşılığı çoğu zaman görünürdür; model kopyalar (Bölüm 7). %90'da bile aynı konumda görünür karşılık olasılığı 0,5208'dir. Düzeltme: uzamsal harita *S* uzunluklu üretilir ve bütün dilimlere kopyalanır (tüp maske). Ön eğitimli VideoMAE aynı oranda rastgele maskede 0,6397, tüp maskede 0,7603 kayıp verir: rastgele maske görevi kolaylaştırır.

**Hata 3: Tüp maskeyi yanlış eksenle yaymak.** Belirti: görünür jeton sayısı doğru ama harita her dilimde farklı ya da konumlar karışık. Neden: jeton sırası zaman öncelikli (*n* = *t*′*S* + *j*); *S* uzunluklu haritayı *T*′ kez art arda yazmak `repeat(1, T')` ister; `repeat_interleave(T')` her konumu *T*′ kez ardışık yazar ve sıra *j*-öncelikli olur. Kare maskesi tersini ister: dilim başına bir değer, her biri *S* kez (`repeat_interleave(S)`). Düzeltme: tüp maskede her örnek için `maske.view(T', S)` satırlarının eşit olduğunu denetle; kod bölüm 4 bunu yapar.

**Hata 4: Hedef normalleştirmesini görüntü MAE'siyle karıştırmak.** Belirti: kayıp ölçeği beklenenden farklı; "ortalama yama" tabanı 1'e değil başka bir sayıya düşer. Neden: görüntü MAE'si yamayı bütün kanallarda birlikte normalleştirir (Ders 0012); VideoMAE (HF kodu) her tüpçükte her kanalı ayrı normalleştirir ve *ε* standart sapmaya eklenir. Ortalama kare her iki durumda (*n* − 1)/*n* (bu derste 511/512 = 0,998). Ayrıca görselleştirmede gerçek *μ*, *s* kullanmak renk sızıntısı verir (Şekil 3). Düzeltme: HF'nin `norm_pix_loss` hedefini kullan; kodda kendi hedefimizle HF kaybı farkı 0.

**Hata 5: Yoklamada aynı klibin varyantlarını eğitim ve teste bölmek.** Belirti: doğruluk gerçekçi olmayacak kadar yüksek. Neden: bir pencerenin ileri, ters, adım 1, 2, 4 varyantı neredeyse aynı görüntü içeriğidir; rastgele bölmede biri eğitimde, kardeşi testte olur. Aynı sorun çapraz doğrulamada da vardır. Düzeltme: bölmeyi pencere (ve bu derste zaman bloğu) düzeyinde yap; çapraz doğrulama katlarını pencereye göre grupla. Kodda test blokları `b mod 3 = 2` (128 kare) ve *λ* pencere gruplu 4 katla seçilir. Bu bölmeyle bile komşu bloklar benzer görünür: "görünüm" görevi bu yüzden 1,000'de doyar ve modelleri ayıramaz.

**Hata 6: V-JEPA hedefini ölçeksiz karşılaştırmak.** Belirti: öngörücünün L1 hatası "ortalama bağlam" tabanından kötü ya da eşit çıkar. Neden: HF kodlayıcının çıktısı ham hâlde 3,13 standart sapmalıdır (kod bölüm 8); öngörücü bu ölçeğe değil, afinsiz LayerNorm'dan geçmiş hedefe uyar. Ham hedefle L1 ≈ 1,9, taban ≈ 1,9; LayerNorm'lu hedefle 0,57 ve 0,60. Düzeltme: hedefi *F*.layer\\_norm ile birim varyansa getir ve öngörücü kaybını bu ölçekte oku. Makale hedef ölçeğini yazmaz; bu bir ölçüm tercihidir ve derste belirtilmiştir.

**Hata 7: Klip uzunluğunu kare sayısıyla ölçmek.** Belirti: aynı "16 kare, adım 2" ayarı iki kamerada çok farklı hareket görür. Neden: kapsanan süre *Tτ*/*f* fps'e bağlıdır. MOT17-05 14 fps: 32/14 = 2,29 sn; MOT17-02 30 fps: 32/30 = 1,07 sn. Düzeltme: klip süresini saniye cinsinden belirle, adımı fps'e göre seç. Gecikme hesabında da süre (kare/fps) kullanılır (Bölüm 16).

**Hata 8: Küçük test kümesinde model sıralaması iddia etmek.** Belirti: "V-JEPA 2 en iyi, 0,910" sonucu. Neden: ileri/geri testinde 192 klip var; bunlar 32 pencerenin 3 adım değeri ve iki yönüdür (32·3·2); *p* ≈ 0,85 için binom standart hatası √(*p*(1 − *p*)/*n*) = 0,026 ve klipler bağımsız olmadığından gerçek belirsizlik büyüktür. V-JEPA 2 dikkatli 0,910, VideoMAE K400 dikkatli 0,882: fark bir standart hata kadardır. Doğrusal ve dikkatli yoklama aynı modelde 0,776 ile 0,882 arasında oynar. Düzeltme: birden çok tohum, daha çok pencere, güven aralığı ve yalnız büyük farkları yorumla. Bu dersin güvenilir bulgusu "kare torbası 0,5, video modelleri 0,8-0,9"dur.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** VideoMAE ViT-B: 16 kare, 224 piksel, tüpçük 2×16×16, tüp maske, *ρ* = 0,9 ve *n*ᵥ = ⌊*S*(1 − *ρ*)⌋ kuralı. Kodlayıcı kaç jeton işler?

a) 156

b) 152

c) 160

d) 1568

**Soru 2.** Bir ekip her kareden ResNet özniteliği çıkarıp 16 kareyi ortalayarak klip özniteliği yapıyor ve üstüne lojistik regresyon eğitiyor. Dengeli ileri/geri görevinin (ters klip çiftleri) test doğruluğu nedir?

a) Tam 0,5; ters klip aynı öznitelik vektörünü verir

b) 0,5'ten yüksek; hareket bulanıklığı yönü sızdırır

c) Eğitim kümesinin büyüklüğüne bağlı olarak 1'e yaklaşır

d) Yaklaşık 0,5; ama eğitim kaybı arttıkça 0,5'in altına iner

**Soru 3.** Oyuncak JEPA'da hedef kolundan stop-gradient kaldırılırsa (hedef de aynı kodlayıcıdan gradyan alır) eğitim sonunda ne gözlenir?

a) L1 yüksek kalır; öznitelikler çeşitlenir

b) L1 düşer; öznitelikler daha iyi ayrışır

c) L1 neredeyse 0 olur; öznitelik standart sapması neredeyse 0'dır (çöküş)

d) Eğitim sayısal olarak patlar; L1 sonsuz olur

**Soru 4.** V-JEPA 2'nin ön eğitim hiperparametrelerinde "zamansal maske ölçeği [1,0; 1,0]" yazar. Bu ne demektir?

a) Klibin yalnız bir zaman dilimi maskelenir

b) Her maske bloğu bütün zaman dilimlerini kapsar; maske tüp biçimindedir

c) Maske oranı %100'dür; kodlayıcı hiç jeton görmez

d) Maske zamanda rastgele dağılır ve her dilimde farklıdır

**Soru 5.** 30 fps'te 16 kare, adım 2 ile V-JEPA 2 ViT-L'nin karar gecikmesi üst sınırı 1,07 + 0, 10 = 1, 17 sn. Klibi 64 kareye (adım 2) çıkarırsan yaklaşık ne olur ve ana neden nedir?

a) Yaklaşık 1,5 sn; hesap süresi zaten küçük

b) Yaklaşık 2,4 sn; FLOP'un 7 katına çıkması gecikmeyi 2 katına çıkarır

c) Değişmez; GPU paralel çalışır

d) Yaklaşık 4,6 sn; pencere 4 kat uzar ve gecikmenin ana kaynağı pencere süresidir

### Kendin yap

1. **Elle tüp maskeleme ve sızıntı.** *T*′ = 4, *S* = 8 (2×4 ızgara), *ρ* = 0,5, gürültü *u* = (0,9; 0,2; 0,6; 0,1; 0,8; 0,4; 0,7; 0,3). Görünür konumları, görünür jeton dizinlerini (*n* = *t*′*S* + *j*) ve her dilimin maske satırını bul. Aynı *N* = 32 jetonda ve aynı sayıda görünür jetonla (16) *rastgele* maske seçilseydi, maskeli bir jetonun aynı konumdaki diğer 3 dilimden en az birinde görünür karşılığı olma olasılığı ne olurdu?

**Cevap:**

*n*ᵥ = ⌊8·0,5⌋ = 4. Sıralı: 0,1 (3), 0,2 (1), 0,3 (7), 0,4 (5), 0,6 (2), 0,7 (6), 0,8 (4), 0,9 (0). `argsort` = (3, 1, 7, 5, 2, 6, 4, 0), görünür konumlar {1, 3, 5, 7}. Satır (konum 0..7, 1 = maskeli): (1, 0, 1, 0, 1, 0, 1, 0), 4 dilimde aynı. Görünür jeton dizinleri: *t*′ = 0: 1, 3, 5, 7; *t*′ = 1: 9, 11, 13, 15; *t*′ = 2: 17, 19, 21, 23; *t*′ = 3: 25, 27, 29, 31; yani 4·4 = 16 jeton. Rastgele maskede (*N* = 32, *n*ᵥ = 16, *k* = 3): `1 − C(28, 16)/C(31, 16) = 0,8988`; yaklaşık 1 − 0,5³ = 0,875. Tüp maskede 0. Oran 0,5 olduğundan rastgele maskede sızıntı çok yüksektir; bu yüzden video için oran yükseltilir.

```
import math, torch
u = torch.tensor([0.9, 0.2, 0.6, 0.1, 0.8, 0.4, 0.7, 0.3])
print(u.argsort().tolist())                       # [3, 1, 7, 5, 2, 6, 4, 0]
print(1 - math.comb(28, 16) / math.comb(31, 16))  # 0.8987764182424917
```

1. **V-JEPA 2 FLOP'unu elle hesapla.** ViT-L (*M* = 24, *D* = 1024), 256 piksel (*S* = 256), 32 kare, adım 2. Jeton sayısını, bir blok FLOP'unu, 24 bloğu, patch gömmeyi ve toplamı bul; Bölüm 16 tablosuyla karşılaştır. Kare sayısını 16'dan 32'ye çıkarmak karesel terimin payını nasıl değiştirir?

**Cevap:**

*N* = (32/2)·256 = 4096. Blok: 24·4096·1024² + 4·4096²·1024 = 103 079 215 104 + 68 719 476 736 = 171 798 691 840. 24 blok: 4 123,17 GFLOP. Patch gömme: 2·4096·1536·1024 = 12,88 GFLOP. Toplam 4 136,05 GFLOP: tablodaki 4136,1 ile aynı. Karesel pay *N*/(6*D* + *N*): *N* = 2048 için 0,25; *N* = 4096 için 4096/10240 = 0,40. Kare sayısı iki katına çıkınca FLOP 2,50 kat artar (doğrusal 2 kat, karesel 4 kat arasında).

```
f = lambda n, D: 24 * n * D * D + 4 * n * n * D
print((24 * f(4096, 1024) + 2 * 4096 * 1536 * 1024) / 1e9)   # 4136.053506048
```

1. **Dikkatli havuzlama elle.** Jetonlar *h* = ((1, 0), (0, 1), (1, 1)), sorgu *q* = (2, 0), *d* = 2, izdüşüm yok (*V* = *K* = *H*). Skorları, ağırlıkları ve havuzlanmış vektörü bul. Ortalama havuzla ve Bölüm 11'deki *q* = (1, 2) sorgusunun sonucuyla karşılaştır.

**Cevap:**

Skor *Hq*/√2 = (2, 0, 2)/1,4142 = (1,4142; 0; 1,4142). `e^(1,4142) = 4,1133`, *e*⁰ = 1; toplam 9,2266. Ağırlıklar (0,4458; 0,1084; 0,4458). Havuz = 0,4458·(1, 0) + 0,1084·(0, 1) + 0,4458·(1, 1) = (0,8916; 0,5542). Ortalama havuz (0,6667; 0,6667). Bölüm 11 / Örnek 4'teki *q* = (1, 2) sorgusu ağırlıkları (0,14; 0,284; 0,576) ve havuzu (0,716; 0,86) verir. Sorgu, hangi jetona bakılacağını öğrenir; ortalama hepsine eşit bakar.

```
import math, torch
h = torch.tensor([[1., 0.], [0., 1.], [1., 1.]]); q = torch.tensor([2., 0.])
w = torch.softmax(h @ q / math.sqrt(2), 0)
print(w.tolist(), (w @ h).tolist())   # [0.4458, 0.1084, 0.4458] [0.8916, 0.5542]
```

**Medium yazısı fikri.** Başlık: "Videoyu tersine çevir: kare torbası neden zamanı göremez ve VideoMAE ile V-JEPA 2 ne görür?" Üç şekil: (1) Şekil 1'deki tüp ve rastgele maske karşılaştırması; (2) ileri/geri ve hız görevlerinin yoklama tablosu (Şekil 6); (3) gecikme grafiği ve "gecikmeyi pencere belirler" cümlesi (Şekil 7).

## Konu 2: Poz tahmini: ViTPose ve RTMPose

### Önce hatırla

Ön koşul: [Ders 0008](0008-oz-dikkat-ve-vit.html) (ViT blok FLOP'u), [Ders 0012](0012-maskeli-otokodlayici-mae.html) (MAE ön eğitimi), [Ders 0014](0014-tespit-degerlendirme-iou-nms-map.html) (IoU, NMS, AP) ve [Aşama 3, Ders 0022](../../asama-3/lessons/0022-veri-artirma.html) (veri artırma). Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 ([Ders 0008](0008-oz-dikkat-ve-vit.html)): 192 jetonlu, *D* = 768 genişlikli bir ViT bloğunun FLOP'u nedir ve karesel terim payı kaçtır?

**Soru 2.** Soru 2 ([Ders 0014](0014-tespit-degerlendirme-iou-nms-map.html)): Tespitte AP nasıl hesaplanır ve IoU neyi ölçer? Poz için IoU'nun karşılığı ne olmalı?

**Soru 3.** Soru 3 ([Aşama 3, Ders 0022](../../asama-3/lessons/0022-veri-artirma.html)): Sınıflandırmada yatay çevirme neden bedavadır? Poz tahmininde neden bedava değildir?

### Neden gerekli

- **İskelet, piksellerden daha az veridir.** 17 nokta × 2 koordinat = 34 sayı. Bu sayılarla düşme, kavga, ergonomi, el kol hareketiyle işlem gibi olaylar kurallarla ya da küçük bir zaman modeliyle tanınır; ham videoya (Ders 0035) göre hem hafif hem açıklanabilirdir.
- **Gecikme bütçesi.** Güvenlik kamerası kişi sayısı değişen sahnedir. Yukarıdan aşağı yaklaşımda maliyet ∝ kişi sayısıdır; kişi başına 8-12 ms ile 6 kişili kare 50 ms'dir (Bölüm 8). Model seçimi bu doğrusal ölçeğe göre yapılır.
- **Küçük bir nicemleme ayrıntısı doğruluğu belirler.** Isı haritası 64×48'dir; bir ısı pikseli girdide yaklaşık 4,06 piksel eder. Alt piksel kod çözme olmadan hata tabanı eksen başına 1,17 pikseldir. Modeller arasındaki bir AP farkı çoğu zaman kod çözme ayrıntısından gelir.
- **Titreşim ve çevirme tuzakları üretim hatalarıdır.** Kareler arası titreşim kuralları (düşme, sayım) bozar. Çevirme testinde sol-sağ değişimi unutmak OKS'i 0,92'den 0,31'e düşürür (Bölüm 9, ölçüldü).

### Sezgi

**Görev.** Bir kişi için 17 anahtar nokta bul: burun, 2 göz, 2 kulak, 2 omuz, 2 dirsek, 2 bilek, 2 kalça, 2 diz, 2 ayak bileği (COCO sırası). Her nokta (*x*, *y*, *v*); *v* görünürlük (0: etiketsiz, 1: görünmez ama etiketli, 2: görünür).

**İki yaklaşım.** Yukarıdan aşağı (top-down): önce kişi tespiti (kutu), sonra her kutuyu sabit boyuta kırpıp tek kişilik poz ağından geçir. Maliyet kişi sayısıyla doğrusal artar; kutu kalitesine bağımlıdır; ama ağ tek ölçeğe ve tek kişiye uzmanlaşır, doğruluğu yüksektir. Aşağıdan yukarı (bottom-up): bütün resimdeki bütün noktaları bul, sonra noktaları kişilere grupla. Maliyet kişi sayısına neredeyse bağlı değildir; gruplama adımı ve küçük ölçek zordur. Bu ders ikinci yaklaşımı kavramsal anar (kaynak notunda makalesi yok); koda ve ölçüme yukarıdan aşağı girer. ViTPose ve RTMPose ikisi de yukarıdan aşağıdır.

**Üç gösterim.** Aynı noktayı üç yolla gösterebilirsin:

- *Isı haritası:* her anahtar nokta için bir 64×48 harita; tepe noktanın yeri. Uzamsal yapıyı korur; evrişimlerle uyumludur; bedeli: büyük çıktı ve nicemleme.
- *Koordinat regresyonu:* ağ doğrudan (*x*, *y*) söyler. Çıktı küçüktür ve nicemleme yoktur; ama uzamsal önyargı yoktur, tam bağlı katman gerekir, genelleme zayıftır.
- *SimCC:* *x* ekseni ve *y* ekseni ayrı birer sınıflandırma problemi: ekseni *k*-kat ince kutulara böl, hangi kutuda olduğunu seç. Isı haritasının uzamsal sezgisini (yumuşak Gauss etiket) regresyonun küçük çıktısıyla birleştirir.

**İki model.** ViTPose: düz bir ViT'i MAE ile önceden eğit, üstüne bir tek evrişimlik "basit çözücü" ekle, ısı haritası al. Güç: ölçek ve ön eğitim. RTMPose: küçük bir evrişimli gövde (CSPNeXt), SimCC başlığı ve tek bir kapılı dikkat birimi (GAU); gücü: CPU'da gerçek zamanlı.

![Yukarıdan aşağı poz hattı ve üç anahtar nokta gösterimi](gorsel/k2-sek-01.png)

*Şekil 1. Yukarıdan aşağı hat ve üç anahtar nokta gösterimi. Isı haritası uzamsal yapıyı korur ama tam piksel konumuna kilitlenir; regresyon küçüktür ama uzamsal önyargısızdır; SimCC iki ekseni ince kutulara böler.*

### Matematik: adım adım

**Gösterim.** Kişi kırpması *I* ∈ ℝᴴˣᵂˣ³, *H* = 256, *W* = 192. Anahtar nokta *j* için gerçek konum **p**ⱼ = (*x*ⱼ, *y*ⱼ) kırpma pikselinde. Isı haritası `K ∈ ℝ^(N_k×H_m×W_m)`, *N*ₖ = 17, *H*ₘ×*W*ₘ = 64×48. OKS ölçeği *s*² kişi alanı; *k*ᵢ = 2*σ*ᵢ COCO sabitleri.

#### 1. Gauss hedef ve argmax nicemleme hatası

![Türetme kartı: 1. Gauss hedef ve argmax nicemleme hatası](gorsel/k2-tur-01.png)

*Türetme kartı: Gauss hedef ve argmax nicemleme hatası (adımlar numaralı).*

#### 2. Alt piksel kod çözme

![Türetme kartı: 2. Alt piksel kod çözme](gorsel/k2-tur-02.png)

*Türetme kartı: Alt piksel kod çözme (adımlar numaralı).*

![Tek boyutlu ısı haritasında argmax, çeyrek kaydırma ve log-parabol kayması](gorsel/k2-sek-02.png)

*Şekil 2. Elle örnek 1: 1B ısı haritası. Argmax tam piksele kilitlenir (hata 0,3); çeyrek kaydırma 0,05 hata bırakır; log-parabol tam konumu verir.*

#### 3. Standart sapma seçimi ve yuvarlanmış hedef

![Türetme kartı: 3. Standart sapma seçimi ve yuvarlanmış hedef](gorsel/k2-tur-03.png)

*Türetme kartı: Standart sapma seçimi ve yuvarlanmış hedef (adımlar numaralı).*

#### 4. Koordinat regresyonu ve SimCC

![Türetme kartı: 4. Koordinat regresyonu ve SimCC](gorsel/k2-tur-04.png)

*Türetme kartı: Koordinat regresyonu ve SimCC (adımlar numaralı).*

#### 5. OKS ve anahtar nokta AP'si

![Türetme kartı: 5. OKS ve anahtar nokta AP'si](gorsel/k2-tur-05.png)

*Türetme kartı: OKS ve anahtar nokta AP'si (adımlar numaralı).*

#### 6. ViTPose: düz ViT, basit çözücü, ölçek

![Türetme kartı: 6. ViTPose: düz ViT, basit çözücü, ölçek](gorsel/k2-tur-06.png)

*Türetme kartı: ViTPose: düz ViT, basit çözücü, ölçek (adımlar numaralı).*

#### 7. RTMPose: SimCC başlığı ve GAU

![Türetme kartı: 7. RTMPose: SimCC başlığı ve GAU](gorsel/k2-tur-07.png)

*Türetme kartı: RTMPose: SimCC başlığı ve GAU (adımlar numaralı).*

#### 8. Yukarıdan aşağı maliyet modeli

![Türetme kartı: 8. Yukarıdan aşağı maliyet modeli](gorsel/k2-tur-08.png)

*Türetme kartı: Yukarıdan aşağı maliyet modeli (adımlar numaralı).*

#### 9. Yatay çevirmede sol-sağ

![Türetme kartı: 9. Yatay çevirmede sol-sağ](gorsel/k2-tur-09.png)

*Türetme kartı: Yatay çevirmede sol-sağ (adımlar numaralı).*

#### 10. Videoda titreşim, süzgeç ve düşme kuralı

![Türetme kartı: 10. Videoda titreşim, süzgeç ve düşme kuralı](gorsel/k2-tur-10.png)

*Türetme kartı: Videoda titreşim, süzgeç ve düşme kuralı (adımlar numaralı).*

### Elle örnek

#### Örnek 1: 1B ısı haritasında alt piksel

*σ* = 1, *μ* = 3,3, *x* = 2, 3, 4 noktaları.

![Türetme kartı: Örnek 1: 1B ısı haritasında alt piksel](gorsel/k2-tur-11.png)

*Türetme kartı: Örnek 1: 1B ısı haritasında alt piksel (adımlar numaralı).*

#### Örnek 2: SimCC yumuşak etiketi, 8 kutu

*k* = 1, *μ* = 3,4, *σ* = 1, *τ* = 0,1.

![Türetme kartı: Örnek 2: SimCC yumuşak etiketi, 8 kutu](gorsel/k2-tur-12.png)

*Türetme kartı: Örnek 2: SimCC yumuşak etiketi, 8 kutu (adımlar numaralı).*

#### Örnek 3: OKS

*s*² = 10 000 (*s* = 100); üç görünür nokta, her birinde *d* = 6 px.

![Türetme kartı: Örnek 3: OKS](gorsel/k2-tur-13.png)

*Türetme kartı: Örnek 3: OKS (adımlar numaralı).*

#### Örnek 4: gövde açısı

![Türetme kartı: Örnek 4: gövde açısı](gorsel/k2-tur-14.png)

*Türetme kartı: Örnek 4: gövde açısı (adımlar numaralı).*

#### Örnek 5: UDP kırpma uçları

Kutu merkezi `(c_x, c_y)`, ölçek (dolgulu, oran 3:4'e sabitlenmiş) `(s_x, s_y)`; kırpma 192×256.

![Türetme kartı: Örnek 5: UDP kırpma uçları](gorsel/k2-tur-15.png)

*Türetme kartı: Örnek 5: UDP kırpma uçları (adımlar numaralı).*

### Kod: sıfırdan ve doğrulama

Dosya: `asama-5/kod/0036_poz_tahmini.py`. Çalıştırma (GPU kilidi ve bellek kapısıyla): `asama-5\.venv-gpu\Scripts\python.exe araclar\gpu_calistir.py asama-5\.venv-gpu\Scripts\python.exe asama-5\kod\0036_poz_tahmini.py`. Ağırlıklar: HF `usyd-community/vitpose-base-simple`, RTMPose-m (rtmlib 0.0.16, `onnxruntime` CPU; bu ortamda CUDA sağlayıcısı yok), tespit için HF `PekingU/rtdetr_r18vd`. `rtmlib` ve `onnx` bu ortama pip ile kuruldu. Veri: `asama-5/veri/coco` (diskteki 500 resim) ve `asama-4/veri/opencv/vtest.avi`. COCO val2017'de yalnız `instances` açıklaması var: anahtar nokta etiketi (GT) yok. Bu yüzden iki model arasındaki *uyum* ölçülür, insan etiketine karşı AP ölçülmez.

**Fonksiyonlar.**

- `gauss_hedef`, `argmax_coz`, `ceyrek_coz`, `log_parabol_coz`, `dark_coz`: Bölüm 1-3. Hepsi tek ısı haritası alır.
- `simcc_etiket`: Bölüm 4, denklem (3)-(5). Gauss *ϕ* ve sıcaklıklı softmax.
- `oks`, `ap_hesapla`: Bölüm 5. Sentetik veride pycocotools ile fark 5×10⁻¹⁷.
- `kutu_cs`, `udp_kirp`, `isi_to_resim`, `vit_isi`, `vit_poz`: ViTPose hattı. HF işlemcisinin yerine geçer; çevirme (`flip`, `flip_degis`) seçeneklidir.
- `RTM`: rtmlib ONNX oturumu; `kod_coz` SimCC argmax ve ters dönüşümü bizim.
- `BirEuro`, `ema_suz`, `titresim`, `govde_acisi`: Bölüm 10.

**Çekirdek kod.** Aşağıdaki bloklar dosyadan birebir alındı.

```
def gauss_hedef(mu, h, w, sigma, yuvarla=False):
    """mu=(x, y) ısı haritası koordinatında (ondalık olabilir); (h, w) Gauss hedef."""
    mu = np.round(mu) if yuvarla else np.asarray(mu, dtype=np.float64)
    ys, xs = np.mgrid[0:h, 0:w]
    return np.exp(-((xs - mu[0]) ** 2 + (ys - mu[1]) ** 2) / (2 * sigma ** 2))

def ceyrek_coz(hm):
    """Argmax + komşu farkının işaretine doğru çeyrek piksel (klasik sezgisel düzeltme)."""
    x, y = argmax_coz(hm)
    xi, yi = int(x), int(y)
    h, w = hm.shape
    if 0 < xi < w - 1:
        x += 0.25 * np.sign(hm[yi, xi + 1] - hm[yi, xi - 1])
    if 0 < yi < h - 1:
        y += 0.25 * np.sign(hm[yi + 1, xi] - hm[yi - 1, xi])
    return x, y

def log_parabol_1d(a, b, c):
    """Tepe b, komşular a (sol) ve c (sağ); ln h parabolünün tepe kayması (Gauss için tam)."""
    la, lb, lc = np.log(max(a, 1e-3)), np.log(max(b, 1e-3)), np.log(max(c, 1e-3))
    pay = la - lc
    payda = 2 * (la - 2 * lb + lc)
    return pay / payda if payda != 0 else 0.0

def dark_coz(hm, bulaniklastir=False, sigma_b=0.8, yaricap=5, zirve=None):
    """ln h için 2B Taylor açılımı: d = -H^-1 g. HF ViTPose son işlemiyle aynı adımlar (bulanıklaştırma isteğe bağlı)."""
    if zirve is None:
        zirve = argmax_coz(hm)
    h = gaussian_filter(hm, sigma=sigma_b, radius=(yaricap, yaricap), axes=(0, 1)) if bulaniklastir else hm
    lg = np.log(np.clip(h, 0.001, 50))
    lg = np.pad(lg, 1, mode="edge")
    x, y = int(zirve[0]), int(zirve[1])
    xp, yp = x + 1, y + 1
    ix1, ix_ = lg[yp, xp + 1], lg[yp, xp - 1]
    iy1, iy_ = lg[yp + 1, xp], lg[yp - 1, xp]
    i0 = lg[yp, xp]
    g = np.array([0.5 * (ix1 - ix_), 0.5 * (iy1 - iy_)])
    dxx = ix1 - 2 * i0 + ix_
    dyy = iy1 - 2 * i0 + iy_
    dxy = 0.5 * (lg[yp + 1, xp + 1] - ix1 - iy1 + 2 * i0 - ix_ - iy_ + lg[yp - 1, xp - 1])
    H = np.array([[dxx, dxy], [dxy, dyy]]) + np.finfo(np.float32).eps * np.eye(2)
    d = -np.linalg.inv(H) @ g
    return float(zirve[0] + d[0]), float(zirve[1] + d[1])
```

```
def simcc_etiket(mu_px, n_bin, k, sigma, tau=0.1, yumusat=True):
    """mu_px: giriş pikseli; kutu = mu_px * k. Gauss phi (en çok 1), sonra sıcaklıklı softmax (RTMPose denk. 3-5)."""
    r = np.arange(n_bin)
    phi = np.exp(-((mu_px * k) - r) ** 2 / (2 * sigma ** 2))
    if not yumusat:
        return phi
    e = np.exp(phi / tau - (phi / tau).max())
    return e / e.sum()

def oks(gt, dt, alan, sg):
    """gt, dt: (17, 3) (x, y, v); alan: s^2; sg: COCO sigma dizisi (k_i = 2 sigma_i)."""
    k = 2 * sg
    vis = gt[:, 2] > 0
    if vis.sum() == 0:
        return 0.0
    d2 = ((gt[:, :2] - dt[:, :2]) ** 2).sum(1)
    e = d2 / (2 * (alan + np.spacing(1)) * k ** 2)
    return float(np.exp(-e[vis]).mean())
```

```
def kutu_cs(kutu_xywh, w=192, h=256, dolgu=1.25):
    """COCO biçimli kutu -> merkez, ölçek (piksel; en-boy oranı w/h'ye sabitlenir, dolgu çarpılır)."""
    x, y, bw, bh = kutu_xywh[:4]
    c = np.array([x + bw / 2, y + bh / 2], np.float64)
    oran = w / h
    if bw > oran * bh:
        bh = bw / oran
    else:
        bw = bh * oran
    return c, np.array([bw, bh]) * dolgu

def udp_kirp(img, c, s, w=192, h=256, donme=0.0):
    """UDP kırpma: kutunun iki ucu çıktı piksellerinin (0 ve w-1) ve (0 ve h-1) uçlarına gider."""
    sx, sy = (w - 1) / s[0], (h - 1) / s[1]
    t = math.radians(donme)
    M = np.array([[math.cos(t) * sx, -math.sin(t) * sx, sx * (-c[0] * math.cos(t) + c[1] * math.sin(t) + 0.5 * s[0])],
                  [math.sin(t) * sy, math.cos(t) * sy, sy * (-c[0] * math.sin(t) - c[1] * math.cos(t) + 0.5 * s[1])]])
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR)

def isi_to_resim(p, c, s, hm_w, hm_h):
    """ısı haritası koordinatı -> özgün resim koordinatı (UDP: ölçek s/(Wm-1))."""
    q = np.array(p, np.float64).copy()
    q[..., 0] = q[..., 0] * s[0] / (hm_w - 1) + c[0] - s[0] / 2
    q[..., 1] = q[..., 1] * s[1] / (hm_h - 1) + c[1] - s[1] / 2
    return q

def kod_coz(self, cikti, c, s, k=2.0):
    sx, sy = cikti
    x = sx[0].argmax(-1) / k
    y = sy[0].argmax(-1) / k
    skor = 0.5 * (sx[0].max(-1) + sy[0].max(-1))
    kp = np.stack([x, y], -1) / np.array([192, 256]) * s + c - s / 2
    return kp, skor
```

```
class BirEuro:
    """One Euro süzgeci (Casiez ve ark. 2012): hıza göre değişen kesim frekansı. Te örnekleme aralığı (sn)."""

    def __init__(self, fc_min=1.0, beta=0.01, fc_d=1.0, Te=0.1):
        self.fc_min, self.beta, self.fc_d, self.Te = fc_min, beta, fc_d, Te
        self.x = None
        self.dx = 0.0

    @staticmethod
    def alfa(fc, Te):
        tau = 1 / (2 * math.pi * fc)
        return 1 / (1 + tau / Te)

    def __call__(self, v):
        if self.x is None:
            self.x = np.array(v, np.float64)
            self.dx = np.zeros_like(self.x)
            return self.x.copy()
        d = (np.array(v) - self.x) / self.Te
        a_d = self.alfa(self.fc_d, self.Te)
        self.dx = a_d * d + (1 - a_d) * self.dx
        fc = self.fc_min + self.beta * np.abs(self.dx)
        a = 1 / (1 + (1 / (2 * math.pi * fc)) / self.Te)
        self.x = a * np.array(v) + (1 - a) * self.x
        return self.x.copy()

def titresim(seri):
    """ikinci fark büyüklüğü ortalaması (px): ||x_{t+1} - 2 x_t + x_{t-1}||."""
    return float(np.linalg.norm(seri[2:] - 2 * seri[1:-1] + seri[:-2], axis=-1).mean())

def govde_acisi(kp):
    """gövde (omuz ortası - kalça ortası) ile dikey arasındaki açı, derece."""
    om = 0.5 * (kp[5] + kp[6])
    ka = 0.5 * (kp[11] + kp[12])
    v = om - ka
    return math.degrees(math.atan2(abs(v[0]), abs(v[1]) + 1e-9))
```

**Bölümler ve eşikler.**

1. Isı haritası: Örnek 1 (3,25 ve 3,3000); 2B RMS argmax 0,4097, çeyrek 0,2025, log-parabol ve DARK 0,0000; yuvarlak hedef 0,4060; gürültü tablosu; UDP farkı 3,00 px.
2. SimCC: Örnek 2 birebir; *σ*ₑₜₖᵢₙ 1,557; nicemleme *k* için; KL 8,177368 (torch = elle).
3. Oyuncak: aynı gövde üç başlık (1500 adım). Isı haritası + argmax 1,675 px; + DARK 0,357; regresyon 0,345; SimCC 0,240.
4. OKS: Örnek 3 birebir (0,7883 ve 0,7377); pycocotools farkı 5,55×10⁻¹⁷.
5. ViTPose: parametre, FLOP, HF ile karşılaştırma (kırpma farkı ve kod çözme farkı 7×10⁻⁵ px), *σ* ölçümü.
6. RTMPose-m: ONNX parametre ve başlık şekilleri.
7. COCO: 160 kişide ViTPose-B ile RTMPose-m OKS uyumu; çevirme.
8. Video: gecikme, atlamalı tespit, titreşim, süzgeç, düşme kuralı.

**Çıktı** (`kod/cikti/0036_cikti.txt`, gerçek çalıştırma; süreler çalıştırmadan çalıştırmaya değişir).

```
=== 1. Isı haritası hedefi, nicemleme ve alt piksel kod çözme ===
elle örnek 1B: h(2), h(3), h(4) = [0.4296, 0.956, 0.7827]
  ln h = [-0.845, -0.045, -0.245]
  çeyrek kaydırma: 3 + 0.25 = 3.25
  log-parabol: pay -0.6000, payda -2.0000, kayma 0.3000 -> 3.3000 (gerçek 3.3)
  ln h ikinci farkı: -1.0 = -1/sigma^2 = -1.0

gürültüsüz Gauss hedef (sigma 2.0, ısı haritası 64x48), 2000 rastgele ondalık merkez; RMS hata (ısı haritası pikseli):
  argmax             2B RMS 0.4097
  çeyrek             2B RMS 0.2025
  log-parabol        2B RMS 0.0000
  DARK (2B Taylor)   2B RMS 0.0000
  kuram (argmax): sqrt(2/12) = 0.4082; eksen başına 1/sqrt(12) = 0.2887
  giriş pikseli (kırpma 192 genişlik, 48 sütun, adım ~4.06): argmax eksen başına 1.173 px
yuvarlanmış merkezli hedefi mükemmel öğrenen model + DARK: 2B RMS 0.4060 (yuvarlama hatası kalır)

gürültülü ısı haritası (N(0, 0.05) piksel gürültüsü, bulanıklaştırmasız log-parabol / DARK ve bulanık DARK), 1000 deneme:
  sigma   argmax  çeyrek  log-par  DARK   DARK+bulanık  soft-5x5
   0.7   0.414   0.213   0.072   5.789   0.062        0.125
   1.0   0.429   0.223   0.094   0.133   0.058        0.092
   1.5   0.464   0.282   0.181   0.260   0.076        0.180
   2.0   0.550   0.363   0.285   1.483   0.111        0.327
   3.0   0.748   0.577   0.533   0.630   0.228        0.598
   4.0   0.925   0.781   0.762   0.827   0.392        0.819

klasik (x_giriş = 4 x_ısı) ile UDP (x_giriş = x_ısı (W-1)/(Wm-1)) arasındaki fark: en çok 3.00 px (sağ kenarda); adım 4.0638

=== 2. SimCC: koordinatı sınıflandırma olarak kurmak ===
elle örnek: 8 kutu, mu=3.4, sigma=1 (k=1)
  phi             [0.0031, 0.0561, 0.3753, 0.9231, 0.8353, 0.278, 0.034, 0.0015]
  softmax tau=1   [0.0858, 0.0904, 0.1244, 0.2152, 0.1971, 0.1129, 0.0885, 0.0856]
  softmax tau=0.1 [0.0001, 0.0001, 0.0029, 0.7034, 0.2922, 0.0011, 0.0001, 0.0001]  toplam 1.0
  argmax kutusu: 3 (gerçek 3.4 -> kutu 3)
  sigma=4.899, tau=1.0: tepe yakını ölçülen sigma_etkin 4.925; kuram sigma*sqrt(tau) = 4.899
  sigma=4.899, tau=0.1: tepe yakını ölçülen sigma_etkin 1.557; kuram sigma*sqrt(tau) = 1.549
RTMPose sigma = sqrt(W_S/16): x (192 px, k=2): W_S=384 -> 4.8990
RTMPose sigma = sqrt(W_S/16): y (256 px, k=2): W_S=512 -> 5.6569

SimCC nicemleme: eksen başına RMS hata (giriş pikseli), mükemmel etiketten argmax ile:
  k=1: RMS 0.2889; kuram 1/(k sqrt(12)) = 0.2887
  k=2: RMS 0.1454; kuram 1/(k sqrt(12)) = 0.1443
  k=3: RMS 0.0966; kuram 1/(k sqrt(12)) = 0.0962
  k=4: RMS 0.0726; kuram 1/(k sqrt(12)) = 0.0722
  ısı haritası (adım 4.06 px) için: 1.1731

çıktı boyutu (256x192 giriş, 17 anahtar nokta):
  ısı haritası 64x48: 52224 değer; SimCC k=2: 15232 değer (oran 3.43)
  yükseltilmiş ısı haritası 256x192 (aynı nicemleme ~1 px):  835584 değer;  SimCC k=2: 15232
KL(etiket || softmax(logit/tau)) torch 8.177368, elle 8.177368
```

```
=== 3. Oyuncak karşılaştırma: ısı haritası, regresyon, SimCC (aynı gövde) ===
1500 adım, parti 128, Adam 2e-3 kosinüs; test 4000 görüntü (64x64, Gauss benek sigma 3, gürültü 0.1)
yöntem                       RMS hata (px)   parametre
  ısı haritası + argmax        1.675        18849
  ısı haritası + DARK          0.357        18849
  koordinat regresyonu (L1)    0.345        2116738
  SimCC (k=2) + argmax         0.240        2182016
  tek nicemleme tabanı (adım 4 argmax): 1.633 (2B)

=== 4. OKS ve anahtar nokta AP'si sıfırdan ===
COCO sigma_i (pycocotools): [0.026, 0.025, 0.025, 0.035, 0.035, 0.079, 0.079, 0.072, 0.072, 0.062, 0.062, 0.107, 0.107, 0.087, 0.087, 0.089, 0.089]
k_i = 2 sigma_i: [0.052, 0.05, 0.05, 0.07, 0.07, 0.158, 0.158, 0.144, 0.144, 0.124, 0.124, 0.214, 0.214, 0.174, 0.174, 0.178, 0.178]

elle örnek: s^2 = 10000 (s = 100), üç görünür nokta, hepsinde d = 6 px
  burun      sigma 0.026 k 0.052  2 s^2 k^2 = 54.08  d^2/(2 s^2 k^2) = 0.66568  exp(-.) = 0.5139
  sol bilek  sigma 0.062 k 0.124  2 s^2 k^2 = 307.52  d^2/(2 s^2 k^2) = 0.11707  exp(-.) = 0.8895
  sol kalça  sigma 0.107 k 0.214  2 s^2 k^2 = 915.92  d^2/(2 s^2 k^2) = 0.03930  exp(-.) = 0.9615
  OKS = ortalama = 0.7883
  kodla oks(): 0.7883
  sol bilek v=0 olunca: 0.7377 = (0.5139+0.9615)/2 = 0.7377
  aynı 6 px hata nokta türüne göre farklı puan alır; ölçek s*k (piksel), s=100 için: [5.2, 5.0, 5.0, 7.0, 7.0, 15.8, 15.8, 14.4, 14.4, 12.4, 12.4, 21.4, 21.4, 17.4, 17.4, 17.8, 17.8]

sentetik veri: 60 resim, 157 gerçek kişi, 165 tespit
  pycocotools  AP 0.440697  AP50 0.662059  AP75 0.460747
  bizim kodumuz AP 0.440697  AP50 0.662059  AP75 0.460747
  en büyük fark 5.55e-17
  gürültü / boy oranına göre ortalama OKS (kişi yüksekliği H, hata ~ N(0, (r H)^2) her koordinat):
    r=0.005: OKS 0.984
    r=0.010: OKS 0.949
    r=0.020: OKS 0.837
    r=0.040: OKS 0.624
    r=0.080: OKS 0.353
```

```
=== 5. ViTPose (HF usyd-community/vitpose-base-simple) ===
parametre: toplam 85,912,337; gövde (ViT-B) 85,794,816; basit çözücü 117,521 (= 768*17*9 + 17 = 117,521)
klasik çözücü (2 x Deconv 4x4 256 + 1x1) parametresi: 4,200,209 (BN dahil, kuramsal)
jeton sayısı: 192 (16x12); ısı haritası 64x48 (basit çözücü: x4 bilineer)
FLOP (2 x MAC): ölçülen 34.92 G; formül bloklar 33.97 + yama gömme 0.226 + çözücü 0.722 = 34.92 G
  MAC (yarısı): 17.46 G; karesel terim payı 0.0400
ölçeklenme (formül, 256x192, n=192, yalnız bloklar + 12 D^2 parametre/blok):
  ViT-B: D=768, 12 blok; parametre ~ 85 M; FLOP 34.0 G
  ViT-L: D=1024, 24 blok; parametre ~ 302 M; FLOP 119.6 G
  ViT-H: D=1280, 32 blok; parametre ~ 629 M; FLOP 247.6 G
  makale Tablo 2 (COCO val, algılayıcı kutularıyla; §4.1): ViTPose-B klasik 75.8 / basit 75.5; -L 78.3 / 78.2; -H 79.1 / 78.9 AP

COCO val2017 (diskteki 500 resim): iscrowd=0 ve alan >= 96^2 olan kişi sayısı 285
kendi UDP kırpmamız ile HF işlemcisi (16 kişi): normalleşmiş piksel farkı ortalama 0.0038; farkı 0.5'ten büyük piksel oranı 0.0023 (kenar piksellerinde scipy ve cv2 enterpolasyonu)
aynı ısı haritası, kendi DARK kod çözmemiz ile HF: en çok 6.95e-05 px
kendi kırpma + kendi kod çözme ile HF tüm hat, 272 nokta: medyan fark 0.037 px; farkı 0.5 px altında olanlar 0.904; tepe > 0.5 olan noktalarda en çok 1.406 px; tepe <= 0.5 olanlarda en çok 109.0 px (zayıf tepe: iki tepe arasında argmax atlaması)

48 kişi: DARK ile argmax arasındaki fark: ortalama 2.742 px, en çok 8.657 px; ısı pikseli ~ 6.62 resim pikseli
ViTPose ısı haritasında ölçülen sigma (tepe >0.6, ln h ikinci farkı): medyan 2.122, 1162 ölçüm; eğitim hedefi mmpose varsayılanı 2 (ısı pikseli)
  tepe değeri: medyan 0.840, %10-%90 aralığı 0.159-0.983
load C:\Users\MSI\.cache\rtmlib\hub\checkpoints\rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.onnx with onnxruntime backend

=== 6. RTMPose-m (ONNX, rtmlib 0.0.16, CPU) ===
parametre (ONNX başlangıç değerleri): 13,576,002 (makale Şekil 3: 13.59 M)
  başlık ağırlıkları: [(48, 256), (256, 1152), (512, 256), (256, 384), (256, 512)]
  SimCC sınıflandırıcıları: x 256*384 = 98,304, y 256*512 = 131,072 ağırlık (toplam 229,376); makalede 17 x (512+384) çıktı
  GAU öncesi tam bağlı katman: 48 -> 256 (6x8 = 48 konum, 17 anahtar nokta kanalı)
```

```
=== 7. COCO val2017 kişilerinde ViTPose ile RTMPose uyumu; yatay çevirme ===
160 kişi (GT kutu, alan >= 96^2); OKS(ViTPose-B, RTMPose-m), s^2 = COCO alanı, 17 nokta görünür sayıldı
  ortalama OKS 0.8195; medyan 0.9027; OKS>=0.5: 0.906; >=0.75: 0.738; >=0.9: 0.506
  anahtar nokta başına medyan fark / sqrt(alan) ve bunun k_i'ye oranı (OKS'te payda 2 s^2 k^2):
    burun            0.0127   /k = 0.245
    sol göz          0.0102   /k = 0.205
    sağ göz          0.0102   /k = 0.204
    sol kulak        0.0145   /k = 0.208
    sağ kulak        0.0142   /k = 0.203
    sol omuz         0.0170   /k = 0.108
    sağ omuz         0.0169   /k = 0.107
    sol dirsek       0.0225   /k = 0.156
    sağ dirsek       0.0226   /k = 0.157
    sol bilek        0.0256   /k = 0.206
    sağ bilek        0.0237   /k = 0.191
    sol kalça        0.0339   /k = 0.158
    sağ kalça        0.0323   /k = 0.151
    sol diz          0.0344   /k = 0.197
    sağ diz          0.0320   /k = 0.184
    sol ayak bileği  0.0709   /k = 0.398
    sağ ayak bileği  0.0647   /k = 0.364
  ViTPose-B skoru (tepe) ile RTMPose SimCC skoru arasında Spearman: 0.890
  çevrilmiş girdi, doğru (ısı haritası çevir + sol-sağ değiştir): OKS(özgün, çevrilmiş) ortalama 0.9191, >=0.9 oranı 0.719
  çevrilmiş girdi, yanlış (yalnız çevir, kanalları değiştirme): OKS(özgün, çevrilmiş) ortalama 0.3105, >=0.9 oranı 0.006
  çevirme testi (iki ısı haritasının ortalaması): kod çözülmüş noktalar özgüne göre ortalama 3.777 px kayar
  sol-sağ çifti indeksleri (COCO): [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16)]
  şablon ayna görüntüsü, kanallar değişmeden: en büyük fark 0.34 ; değişimle:  0.0
```

```
=== 8. Kendi videosu: gecikme, titreşim, yumuşatma, düşme kuralı ===
vtest.avi: 300 kare, 10 fps, 768x576
örnek kare 100: 5 kişi
tek kişi, bir kare (kırpma + ağ + kod çözme + koordinat dönüşümü), medyan:
  RT-DETR r18 (GPU) tespit                 28.4 ms
  ViTPose-B  GPU (fp32)                    12.1 ms
  ViTPose-B  CPU (8 iş parçacığı)         183.3 ms
  RTMPose-m  CPU (onnxruntime)              7.6 ms
6 kişi, bir kare: ViTPose-B GPU parti 33.7 ms; RTMPose-m CPU döngü 50.1 ms
ViTPose-B CPU / RTMPose-m CPU = 24.1; (makale: RTMPose-m 90+ FPS i7-11700 CPU, 430+ FPS GTX 1660 Ti)
atlamalı tespit (RTMPose §3.5): her K karede tespit, aradaki karelerde kutu önceki pozdan; kare başına ms = tespit/K + 5.33 kişi x poz
  K= 1: ViTPose GPU 58.4 ms; RTMPose CPU 72.9 ms
  K= 3: ViTPose GPU 39.4 ms; RTMPose CPU 54.0 ms
  K= 5: ViTPose GPU 35.6 ms; RTMPose CPU 50.2 ms
  K=10: ViTPose GPU 32.8 ms; RTMPose CPU 47.3 ms

300 karede 1598 kişi tespiti (kare başına ortalama 5.33); toplam süre (kişi sayısına bağlı):
  det: kare başına ortalama 52.4 ms
  vit: kare başına ortalama 34.5 ms
  rtm: kare başına ortalama 52.8 ms
31 iz; kesintisiz 30+ karelik iz sayısı 11
titreşim = ortalama ||x_(t+1) - 2 x_t + x_(t-1)|| (px), 11 iz x 17 nokta (gerçek hareket de içerir):
  ViTPose-B  ham 3.514  One Euro(1.0, 0.05) sonrası 2.382
  RTMPose-m  ham 3.400  One Euro(1.0, 0.05) sonrası 2.343
  One Euro süzgecinin ViTPose ham noktasından ortalama sapması 1.80 px
  iki modelin aynı noktada ortalama uzaklığı 1.25 px (kişi yüksekliği ~ 84 px)

sentetik yol (yürüyüş 30 px/sn + 1 Hz kol salınımı 15 px + t=10 sn'de 60 px sıçrama; gürültü sigma 1.5 px; 30 fps):
  gerçek yol (alt sınır)     RMSE 0.000   sıçrama gecikmesi 0.00 sn   titreşim 0.429
  ham ölçüm                  RMSE 1.470   sıçrama gecikmesi 0.00 sn   titreşim 2.758
  EMA alfa=0.5               RMSE 2.493   sıçrama gecikmesi 0.03 sn   titreşim 1.097
  EMA alfa=0.3               RMSE 5.035   sıçrama gecikmesi 0.10 sn   titreşim 0.657
  EMA alfa=0.15              RMSE 9.454   sıçrama gecikmesi 0.23 sn   titreşim 0.354
  One Euro ızgara (fc_min, beta), ilk yolda RMSE (sıçrama dışı):
    fc_min 0.3: beta 0.0: 18.311  beta 0.01: 5.646  beta 0.05: 2.724  beta 0.2: 1.650  beta 1.0: 1.429
    fc_min 1.0: beta 0.0: 8.485  beta 0.01: 4.514  beta 0.05: 2.440  beta 0.2: 1.583  beta 1.0: 1.418
    fc_min 3.0: beta 0.0: 3.665  beta 0.01: 2.816  beta 0.05: 1.925  beta 0.2: 1.465  beta 1.0: 1.400
    fc_min 10.0: beta 0.0: 1.563  beta 0.01: 1.514  beta 0.05: 1.416  beta 0.2: 1.350  beta 1.0: 1.385
  en iyi: fc_min 10.0, beta 0.2  (ilk yolda); ikinci yolda (başka tohum):
  ham ölçüm (2. yol)         RMSE 1.503   sıçrama gecikmesi -0.03 sn   titreşim 2.808
  One Euro 10.0, 0.2 (2. yol) RMSE 1.379   sıçrama gecikmesi 0.00 sn   titreşim 2.080
  One Euro 1.0, 0.05 (2. yol) RMSE 2.428   sıçrama gecikmesi 0.00 sn   titreşim 1.259
  EMA alfa=0.3 (2. yol)      RMSE 4.968   sıçrama gecikmesi 0.10 sn   titreşim 0.664

düşme kuralı: gövde açısı > 60 derece en az 5 ardışık kare (10 fps: 0.5 sn) ve gövde açısı bir önceki saniyede < 30 dereceydi
  doğal kareler: 533 kişi-kare, gövde açısı medyan 2.4; > 60 derece oranı 0.000
  90 derece döndürülmüş kareler (yatay duruş benzetimi): 531 kişi-kare, medyan 87.2; > 60 derece oranı 1.000
  (gerçek düşme videosu yok: döndürme yalnız kuralın yatay duruşu yakaladığını gösterir, düşmenin doğru tespitini değil)
  sentetik açı dizisi (60 kare dik, 6 karede yatay, 20 yatay): olay karesi 68 (düşme başlangıcı 60-66)

=== 9. Şekiller ===
yazıldı: 0036_isi_haritasi.png, 0036_iskelet.png, 0036_gecikme_titresim.png

tepe GPU belleği 5.34 GB
toplam süre 96 sn
```

**Okuma.**

- **Bölüm 1.** Argmax 0,4097 ≈ √(2/12) = 0,4082: kuram doğrulandı. Log-parabol ve DARK Gauss'ta tam. Gürültüde en iyisi bulanık DARK; bulanıklaştırmasız DARK *σ* = 0,7 ve 2'de aşırı sapmalarla 5,789 ve 1,483 verir. Yuvarlak hedef 0,4060'ta kalır: hedef kodlamasındaki yuvarlama, kod çözmeyle düzelmez.
- **Bölüm 2.** *τ* = 0,1 etiketi √(10) kat keskinleştirir (4,925 → 1,557). SimCC nicemleme tabanı ısı haritasınınkinden 8 kat küçüktür (0,1454 ve 1,1731), çıktı 3,43 kat küçüktür.
- **Bölüm 3.** Oyuncakta tek başına argmax 1,675 px (taban 1,633); alt piksel kod çözme 0,357'ye indirir. SimCC k=2 en iyi (0,240) ve regresyonla aynı büyüklükte parametre (2,18 M ve 2,12 M); ısı haritası başlığı 18 849 parametre ile 0,357'ye ulaşır. Tek tohum, tek oyuncak görev: sıralama gerçek veriye genellenmez.
- **Bölüm 4.** Elle örnek ve pycocotools tam. 4 piksel hata (*r* = 0,02) ortalama OKS 0,837'dir.
- **Bölüm 5.** Ölçülen FLOP formülle birebir (34,92 G). Kendi kırpmamız HF'ninkinden ortalama 0,0038 birim farklıdır (yalnız kenar pikselleri); aynı ısı haritasında kod çözme farkı 7×10⁻⁵ px. Tam hatta medyan fark 0,037 px; tepesi güçlü noktalarda en çok 1,406 px. Tepesi ≤ 0,5 olan noktalarda (örtülü ya da zayıf) fark 109 piksele çıkar: iki zayıf tepe arasında argmax atlar. Ölçülen *σ* 2,122: model, eğitim hedefinin *σ*'sına yakın bir tepe üretir.
- **Bölüm 6.** Parametre makaleyle (13,59 M) uyumlu. Başlık şekilleri kuramla aynı: 48 → 256, GAU, 256 → 384, 256 → 512.
- **Bölüm 7.** İki model arasında ortalama OKS 0,8195, medyan 0,9027; OKS ≥ 0,5: %90,6. En çok ayrışan: ayak bilekleri (medyan fark/√(alan) 0,0709 ve 0,0647, *k*'ye oran 0,40 ve 0,36); en az: omuzlar (0,108). Çevirmede sol-sağ değişimi OKS'i 0,3105'ten 0,9191'e çıkarır; %72 kişide 0,9 üstü.
- **Bölüm 8.** RTMPose-m CPU tek kişide 7,6 ms; ViTPose-B GPU 12,1 ms; ViTPose-B CPU 183,3 ms (oran 24). 6 kişide ViTPose GPU 33,7, RTMPose CPU 50,1 ms. Titreşim ham 3,514 ve 3,400; One Euro (1,0; 0,05) ile 2,382 ve 2,343, süzgeç noktayı ortalama 1,80 px oynatır; iki model aynı noktada ortalama 1,25 px ayrışır. Süzgeç sapması, iki modelin birbirinden ayrılığından büyüktür: aşırı süzme model hatasından fazla hata katar. Doğal karelerde *θ* > 60° oranı 0,000; 90° döndürülmüş karelerde 1,000.

![Gauss hedef, nicemleme hatası dağılımı ve SimCC yumuşak etiketi](gorsel/k2-sek-03.png)

*Şekil 3. Sol: 64×48 ısı haritasında Gauss hedef (*σ* = 2), gerçek merkez ve argmax ile DARK. Orta: 1500 rastgele merkezde argmax hatası (RMS 0,411); DARK hatası 10⁻⁶ altındadır. Sağ: SimCC etiketi (*k* = 2, *σ* = 4,9 kutu): *ϕ*, *τ* = 1 ve *τ* = 0,1 softmax (tepeye bölünmüş).*

![vtest.avi karesinde ViTPose-B ve RTMPose-m iskeletleri yan yana](gorsel/k2-sek-04.png)

*Şekil 4. vtest.avi kare 100, dört kat büyütülmüş kesit. Sol: ViTPose-B; sağ: RTMPose-m. Aynı RT-DETR kutuları, skor eşiği 0,3. İki iskelet birbirine yakındır; ayrışma ayak bileklerinde (Bölüm 7).*

![Kişi başına gecikme, sentetik süzgeç karşılaştırması ve gerçek videoda sağ bilek izi](gorsel/k2-sek-05.png)

*Şekil 5. Sol: tek kişi için süre (log ölçek). Orta: sentetik yolda EMA 0,3 ve One Euro (10; 0,2); EMA gerçek sinyalin gerisinde kalır. Sağ: vtest.avi'de bir izin sağ bilek *x* koordinatı ve One Euro (1,0; 0,05) süzgeci.*

### Sık yapılan hatalar

**Hata 1: Isı haritasında yalnız argmax okumak.** Belirti: modeller ayarlandığı hâlde doğruluk tavana çarpar. Neden: argmax tam piksel verir; 1/√(12) ısı pikseli, girdide eksen başına 1,17 px hata tabanıdır (Bölüm 1). Düzeltme: DARK (bulanık) ya da en az log-parabol; yeni modelle karşılaştırırken kod çözmenin aynı olduğunu doğrula.

**Hata 2: Hedefi yuvarlanmış merkezle kurmak.** Belirti: alt piksel kod çözme işe yaramaz. Neden: model tam sayı merkezli tepeyi öğrenir; kalıcı 2B RMS 0,4060. Düzeltme: hedef Gauss'u ondalık merkezle üret; koordinat eşlemesini UDP ile yap (klasik 4*x* eşleme sağ kenarda 3 px kayar).

**Hata 3: Bulanıklaştırmasız DARK ve gürültülü ısı haritası.** Belirti: nadir noktalar çok uzağa sıçrar. Neden: *H*⁻¹ eğriliği tersler; eğrilik sıfıra yakınsa kayma patlar (kod: *σ* = 0,7'de RMS 5,789). Düzeltme: `σ_b = 0,8` bulanıklaştırma, [0,001, 50] kırpma ve kaymayı ±1 ile sınırla.

**Hata 4: Çevirmede sol-sağ kanallarını değiştirmemek.** Belirti: çevirme testi ya da çevirme artırması sonrası AP birden düşer. Neden: çevrilmiş resimde sol bilek haritası sağ bileğin kanalındadır. Ölçüm: OKS(özgün, çevrilmiş) 0,9191 → 0,3105. Düzeltme: kanalları *π* ile değiştir ve *x* eksenini *W* − 1 − *x* ile yansıt; artırmada *v*'yi de aynı sıraya taşı.

**Hata 5: Atlamalı tespitte kutuyu eski konumdan taşımak.** Belirti: hızlı hareket eden kişide poz kutunun dışına çıkar. Neden: ara karelerde kutu önceki pozdan üretilir; hızlı hareketle kutu eskir. Düzeltme: *K* küçük tut, kutuyu poz uçlarından genişlet, güven düşünce tespiti zorla çalıştır. (RTMPose §3.5 fikri; bu derste *K* ile süre ölçüldü, doğruluk kaybı ölçülmedi.)

**Hata 6: Titreşim süzgecini düşme kuralının önüne koymak.** Belirti: düşme alarmı geç gelir ya da gelmez. Neden: güçlü süzgeç ani hareketi geciktirir (EMA 0,15: 0,23 sn) ve gerçek veride süzgeç noktayı 1,80 px oynatır (iki model arası 1,25 px). Düzeltme: kuralı ham ya da hafif süzülmüş noktada çalıştır; süzgeç parametresini gerçek veriden, gecikme ve titreşim birlikte ölçerek seç.

**Hata 7: Döndürme denemesini düşme doğruluğu sanmak.** Belirti: "kuralımız yatay duruşu yüzde yüz yakaladı". Neden: 90° döndürülmüş kare yalnız gövde açısını sınar; gerçek düşme, sahne, mobilya, çömelme ve kameranın açısını içerir. Düzeltme: gerçek düşme klipleri ve yanlış alarm oranıyla ölç; bu derste gerçek düşme verisi yok.

**Hata 8: İki modeli farklı kutu ve donanımla karşılaştırıp "hızlı" demek.** Belirti: "RTMPose 20 kat hızlı". Neden: ViTPose-B CPU 183,3 ms ve RTMPose-m CPU 7,6 ms (oran 24) karşılaştırması adildir; ViTPose GPU 12,1 ms ile RTMPose CPU 7,6 ms farklı donanımdır. Süreler kişi sayısına ve paylaşımlı GPU'ya bağlıdır. Düzeltme: aynı kutu, aynı donanım, medyan ve kişi sayısı raporla.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** 64×48 ısı haritasında argmax ile okunan nokta, ısı pikseli başına 4,0638 giriş pikseli ile eşlenir. Gerçek merkez ızgarada düzgün dağılımlıysa argmax kod çözmenin eksen başına RMS hatası girdide yaklaşık nedir?

a) 0,29 px

b) 1,17 px

c) 2,03 px

d) 4,06 px

**Soru 2.** RTMPose soft etiketinde *σ* = 4,899 kutu ve *τ* = 0,1 ile tepe civarında etiketin etkin standart sapması nedir?

a) 4,899; *τ* yalnız ölçeği değiştirir

b) 0,490; *στ*

c) 15,49; *σ*/√*τ*

d) 1,549; *σ*√*τ*

**Soru 3.** ViTPose'ta ViT yerine ResNet gövdeyle basit çözücü kullanılınca AP yaklaşık 18 düşer; ViT'te 0,1-0,3 düşer. Makalenin gerekçesi hangisidir?

a) ViT gövdenin temsili zaten güçlüdür; hafif çözücü yetmektedir

b) ViT'in dikkati ısı haritasını doğrudan üretir, çözücü gerekmez

c) ResNet'in yama boyutu 16 olduğu için ısı haritası küçülür

d) Basit çözücü yalnız ViT ağırlığını dondurduğunda çalışır

**Soru 4.** Yatay çevirme testinde heatmap'i yalnız uzamsal çevirip kanalları değiştirmezsen COCO val kişilerinde OKS(özgün, çevrilmiş) ne olur (ViTPose-B, bu derste ölçüldü)?

a) 0,92 civarı; sol-sağ fark etmez

b) 0,5 civarı; yalnız bilekler bozulur

c) 0,31 civarı; 8 çiftin tümü yanlış taraftadır

d) Sıfır; model çöker

**Soru 5.** Sentetik 30 fps yolda (gürültü *σ* = 1,5 px) bir ekip güçlü süzgeç (EMA *a* = 0,15) seçti. Düşme gibi ani bir sıçramada ölçülen etkisi nedir?

a) Gecikme yok; EMA gürültüyü yalnız bastırır

b) Sıçramaya ulaşma 0,23 sn gecikir ve RMSE 1,47'den 9,45'e çıkar

c) Gecikme 2 sn; RMSE aynı kalır

d) Sıçrama tamamen yok olur

### Kendin yap

1. **Elle log-parabol.** *σ* = 1,5, *μ* = 5,8, ızgara *x* = 5, 6, 7 için *h* değerlerini, argmax'ı, çeyrek kaydırmayı ve log-parabol kaymasını bul. Sonra *σ*'yı ikinci farktan geri çıkar.

**Cevap:**

*h*(*x*) = exp(−(*x* − 5,8)²/4,5): `h(5) = e^(−0,1422) = 0,8674`; `h(6) = e^(−0,00889) = 0,9911`; `h(7) = e^(−0,32) = 0,7261`. Argmax 6 (hata 0,2); `h(7) < h(5)` olduğundan çeyrek kaydırma yönü −: 5,75 (hata 0,05). ln *h* = (−0,1422; −0,00889; −0,32). Pay: −0,1422 + 0,32 = 0,1778; payda: 2(−0,1422 + 0,01778 − 0,32) = −0,8889; *δ* = −0,2 → 5,8: tam. İkinci fark −0,4444 = −1/*σ*²: *σ*² = 2,25, *σ* = 1,5.

```
import math
s, mu = 1.5, 5.8
h = [math.exp(-(x - mu) ** 2 / (2 * s * s)) for x in (5, 6, 7)]
l = [math.log(v) for v in h]
d = (l[0] - l[2]) / (2 * (l[0] - 2 * l[1] + l[2]))
print(6 + d, math.sqrt(-1 / (l[0] - 2 * l[1] + l[2])))   # 5.8 1.5
```

1. **OKS ile bilek ve kalça.** *s*² = 22 500 (*s* = 150). Sağ bilekte (*σ* = 0,062) ve sağ kalçada (*σ* = 0,107) hata 9 px. Her biri için exp(−*d*²/(2*s*²*k*²)) ve ikisinin OKS ortalamasını bul. Hangi noktada hata daha ucuzdur ve neden?

**Cevap:**

Bilek: *k* = 0,124, 2*s*²*k*² = 2·22500·0,015376 = 691,9; 81/691,9 = 0,1171; `e^(−0,1171) = 0,8895`. Kalça: *k* = 0,214, 2*s*²*k*² = 2060,8; 81/2060,8 = 0,0393; 0,9615. OKS (0,8895 + 0,9615)/2 = 0,9255. Kalçada hata daha ucuzdur: *k* büyüktür (etiketleme belirsizliği, kalça eklemi cilt altında); *sk* piksel ölçeği 32,1 px, bilekte 18,6 px. Not: sonuç Örnek 3'teki *d* = 6, *s* = 100 durumuyla aynıdır, çünkü *d*/*s* oranı aynıdır (0,06).

```
import math
s2 = 22500.0
for sg in (0.062, 0.107):
    k = 2 * sg
    print(math.exp(-81 / (2 * s2 * k * k)))   # 0.8895 0.9615
```

1. **One Euro katsayısı.** *T*ₑ = 1/30 sn, `f_(c,min) = 1` Hz, *β* = 0,05, süzülmüş hız 0 ve 100 px/sn için `f_c`, *τ* ve *α*'yı bul. Hangisi daha güçlü süzer ve neden?

**Cevap:**

Hız 0: `f_c = 1` Hz; *τ* = 1/(2*π*) = 0,1592 sn; *α* = 1/(1 + 0,1592·30) = 1/5,775 = 0,1732. Hız 100: `f_c = 1 + 0,05·100 = 6` Hz; *τ* = 0,02653; *α* = 1/(1 + 0,7958) = 0,5568. Hız 0'da *α* küçüktür: yeni ölçümün ağırlığı %17, güçlü süzme (titreşim azalır). Hızlı harekette *α* %56: süzgeç ölçümü izler, gecikme azalır.

```
import math
Te = 1 / 30
for v in (0.0, 100.0):
    fc = 1.0 + 0.05 * v
    tau = 1 / (2 * math.pi * fc)
    print(fc, tau, 1 / (1 + tau / Te))   # 1.0 0.159 0.1732 / 6.0 0.0265 0.5568
```

**Medium yazısı fikri.** Başlık: "Isı haritasında yarım piksel: argmax neden poz modellerinin gizli tavanı?" Üç şekil: (1) nicemleme histogramı ve DARK (Şekil 3 orta); (2) üç başlığın oyuncak karşılaştırması tablosu; (3) çevirme testinde sol-sağ değişiminin OKS'e etkisi (0,92 ve 0,31).

## Konu 3: OCR: metin tespiti ve tanıma

### Önce hatırla

Ön koşul: [Ders 0014](0014-tespit-degerlendirme-iou-nms-map.html) (IoU ve NMS), [Ders 0008](0008-oz-dikkat-ve-vit.html) (dikkat) ve ikili çapraz entropi ile sigmoid türevi. Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Sigmoid çıkışlı *f*(*z*) ve ikili çapraz entropi *l* = −*y* ln *f* − (1 − *y*) ln(1 − *f*) için ∂*l*/∂*z* nedir?

**Soru 2.** Soru 2 ([Ders 0014](0014-tespit-degerlendirme-iou-nms-map.html)): Tespit kutusu için IoU nasıl hesaplanır ve metin çokgeni için ne değişir?

**Soru 3.** Soru 3 ([Ders 0008](0008-oz-dikkat-ve-vit.html)): Dikkat ile yinelemeli ağ (LSTM) arasındaki hesap farkı nedir? Bir satır görüntüsünün *T* = 80 sütununda hangisi yeter?

### Neden gerekli

- **Metin, görüntüden en ucuz anlamdır.** Plaka, tabela, etiket, belge ve ekran görüntüsü tek bir karakter dizisine iner. Bir plaka 10 bayttır; aynı bilgi video karesinde yüzlerce kilobayttır.
- **İki ayrı problem vardır.** Tespit (nerede?) bir yoğun tahmin problemidir; tanıma (ne yazıyor?) bir dizi problemidir. İkisi farklı kayıp, farklı metrik, farklı hata türü taşır. Bir hat, en zayıf aşamasının kadar iyidir.
- **CTC bir kez öğrenilir, her yerde çıkar.** Konuşma tanıma, el yazısı, plaka ve tabela aynı kaybı kullanır. İleri algoritmasının log uzayı hesabı ve *T* ≥ |*l*| + tekrar koşulu, eğitim çöktüğünde ilk bakılacak yerdir.
- **Sözlük sessizce doğruluğu keser.** Ölçüm (Bölüm 7): PP-OCRv4'ün çok dilli (Çince-İngilizce) tanıyıcısının çıktı sözlüğünde ç, ğ, ı, İ, ö, ş yoktur. Kendi Türkçe satırlarımızda CER 0,197 çıktı; aynı satırlarda küçük bir CRNN CER 0,0075 verdi. Fark mimariden değil, sözlük ve eğitim dağılımındandır.
- **Metrik tuzağı gerçektir.** `"İSTANBUL".lower()` Python'da 9 kod noktası döndürür (`i` ile birleşik nokta). CER'i bu dizgilerle hesaplayan bir betik, model hatası olmayan yerde hata sayar (Bölüm 5).

### Sezgi

**Hat.** Bir OCR hattı dört iş yapar. (1) *Tespit:* kare içinde metin bölgelerini bul; çıktı dörtgen ya da çokgen. (2) *Düzeltme ve kırpma:* her bölgeyi sabit yükseklikte düz bir şeride çevir (eğik metin için dörtgenden perspektif dönüşümü; kavisli metin için bu derste yalnız anılır, kaynak notunda makalesi yok). (3) *Yön sınıflandırma:* şerit baş aşağı mı? 0 ya da 180 derece. (4) *Tanıma:* şeritten karakter dizisi. İki model ayrı eğitilir: tespit bir yoğun tahmin ağıdır (DBNet), tanıma bir dizi ağıdır (CRNN ve CTC). PaddleOCR'ın PP-OCR hattı bu dört adımın ortak adıdır.

**Tespitin püf noktası.** Bitişik iki metin satırı olasılık haritasında birleşir. Sabit eşik ikisini tek kutu yapar. DBNet eşiği de öğrenir: her piksele ayrı eşik `T_(i,j)`, ve ikilileştirmeyi yumuşak bir basamakla (sigmoid, dik) yapar. Böylece eşik haritası ağın parçası olur ve kayıp onu da eğitir.

**Tanımanın püf noktası.** Satır görüntüsünde her karakterin tam yeri etiketli değildir; yalnız "kapı" dizgisi vardır. CTC her çerçeveye ya bir harf ya da *boş* der ve "harf, boş, tekrarlar"ı kısaltan bir eşleme ile dizgiyi geri kurar. Kayıp, dizgiyi veren *bütün* hizalamaların olasılık toplamıdır. Üstel sayıdaki hizalama dinamik programlama ile *O*(*T*·|*l*|) adımda toplanır.

![OCR hattı: tespit, kırpma, yön sınıflandırma, tanıma, kod çözme ve kareler arası oylama](gorsel/k3-sek-01.png)

*Şekil 1. Üst: dört aşamalı OCR hattı. Orta: bu derste eğitilen CRNN'in boyutları (kod bölüm 6). Alt: kareler arası oylama; adayın skoru, her karedeki CTC olasılığının logaritmaları toplamıdır (Bölüm 9).*

### Matematik: adım adım

**Gösterim.** Girdi görüntüsü *I*; olasılık haritası *P*, eşik haritası *T*, yaklaşık ikili harita *B̂* (hepsi *H*×*W*); *k* büyütme çarpanı. Tanımada satır görüntüsünün *T* sütunu (çerçeve) vardır. DBNet'in eşik haritası da makalede *T* adını taşır; karışmasın diye eşik haritası hep iki indisle (`T_(i,j)`), çerçeve sayısı indissiz yazılır. Sınıf sayısı *C*, boş simgesi indeks 0, çerçeve olasılıkları *y*ₜ(*k*), etiket `l = (l_1, …, l_U)`, uzatılmış etiket *l*′ (uzunluk *S* = 2*U* + 1). Doğal logaritma ln.

#### 1. Metin tespiti: standart ve türevlenebilir ikilileştirme (DBNet §3)

![Türetme kartı: 1. Metin tespiti: standart ve türevlenebilir ikilileştirme (DBNet §3)](gorsel/k3-tur-01.png)

*Türetme kartı: Metin tespiti: standart ve türevlenebilir ikilileştirme (DBNet §3) (adımlar numaralı).*

#### 2. Etiket üretimi ve çokgen çıktı (DBNet §3, denk. (6), (10))

![Türetme kartı: 2. Etiket üretimi ve çokgen çıktı (DBNet §3, denk. (6), (10))](gorsel/k3-tur-02.png)

*Türetme kartı: Etiket üretimi ve çokgen çıktı (DBNet §3, denk. (6), (10)) (adımlar numaralı).*

#### 3. Tanıma: CRNN ve LSTM kapıları (CRNN §2.1-2.2)

![Türetme kartı: 3. Tanıma: CRNN ve LSTM kapıları (CRNN §2.1-2.2)](gorsel/k3-tur-03.png)

*Türetme kartı: Tanıma: CRNN ve LSTM kapıları (CRNN §2.1-2.2) (adımlar numaralı).*

#### 4. CTC: boş simgesi, yollar ve ileri algoritması (CRNN §2.3.1, Graves ve ark. 2006)

![Türetme kartı: 4. CTC: boş simgesi, yollar ve ileri algoritması (CRNN §2.3.1, Graves ve ark. 2006)](gorsel/k3-tur-04.png)

*Türetme kartı: CTC: boş simgesi, yollar ve ileri algoritması (CRNN §2.3.1, Graves ve ark. 2006) (adımlar numaralı).*

#### 5. CTC kod çözme

![Türetme kartı: 5. CTC kod çözme](gorsel/k3-tur-05.png)

*Türetme kartı: CTC kod çözme (adımlar numaralı).*

#### 6. Dikkat tabanlı tanıyıcılar (kısa)

1. **Fark.** CTC tek yönlü hizalama ve çerçeveler arası koşullu bağımsızlık varsayar. Dikkat tabanlı çözücü karakteri özyinelemeli üretir ve her adımda görüntü belirteçlerine dikkat eder: hizalama varsayımı gevşer, ama çözücü zayıf görüntü kanıtında dil modelinin alışkanlığıyla "uydurabilir". TrOCR (2109.10282): görüntü Transformer'ı ve metin Transformer'ı ile uçtan uca tanıma, kelime parçası düzeyinde üretim. Dikkatin ayrıntısı Aşama 7, Ders 0004'tedir; bu derste kodlanmaz.

#### 7. Metrikler: düzenleme uzaklığı, CER, WER

![Türetme kartı: 7. Metrikler: düzenleme uzaklığı, CER, WER](gorsel/k3-tur-06.png)

*Türetme kartı: Metrikler: düzenleme uzaklığı, CER, WER (adımlar numaralı).*

#### 8. Türkçe tuzakları

![Türetme kartı: 8. Türkçe tuzakları](gorsel/k3-tur-07.png)

*Türetme kartı: Türkçe tuzakları (adımlar numaralı).*

### Elle örnek

#### Örnek 1: DB gradyanı ve ofsetler

*k* = 50; `x = P − T_(i,j)`.

![Türetme kartı: Örnek 1: DB gradyanı ve ofsetler](gorsel/k3-tur-08.png)

*Türetme kartı: Örnek 1: DB gradyanı ve ofsetler (adımlar numaralı).*

#### Örnek 2: CTC ileri tablosu, etiket "ab"

Sınıflar: 0 = boş, 1 = a, 2 = b. *T* = 3 çerçeve, *y*₁ = (0,2; 0,6; 0,2), *y*₂ = (0,3; 0,4; 0,3), *y*₃ = (0,1; 0,3; 0,6). *l*′ = (−, *a*, −, *b*, −), *S* = 5.

![Türetme kartı: Örnek 2: CTC ileri tablosu, etiket "ab"](gorsel/k3-tur-09.png)

*Türetme kartı: Örnek 2: CTC ileri tablosu, etiket "ab" (adımlar numaralı).*

![CTC ileri ızgarası: etiket ab, T = 3, uzatılmış etiket beş konum](gorsel/k3-sek-02.png)

*Şekil 2. Elle örnek 2: "ab" etiketi için CTC ızgarası (*T* = 3, *S* = 5). Düğümdeki sayı *α*ₜ(*s*); kesikli ok yalnız *l*′₄ = *b* için geçerli olan atlama geçişidir. Yeşil düğümler *p* = 0,408 + 0,018 = 0,426 toplamına girer.*

#### Örnek 3: açgözlü ve ışın araması

![Türetme kartı: Örnek 3: açgözlü ve ışın araması](gorsel/k3-tur-10.png)

*Türetme kartı: Örnek 3: açgözlü ve ışın araması (adımlar numaralı).*

#### Örnek 4: CER ve WER

![Türetme kartı: Örnek 4: CER ve WER](gorsel/k3-tur-11.png)

*Türetme kartı: Örnek 4: CER ve WER (adımlar numaralı).*

### Kod: sıfırdan ve doğrulama

Dosya: `asama-5/kod/0037_ocr.py`. Çalıştırma (GPU kilidi ve bellek kapısıyla): `asama-5\.venv-gpu\Scripts\python.exe araclar\gpu_calistir.py asama-5\.venv-gpu\Scripts\python.exe asama-5\kod\0037_ocr.py > asama-5\kod\cikti\0037_cikti.txt`. Toplam süre 288,7 sn, tepe GPU belleği 1,34 GB, tohum 37. Aşağıdaki çıktı blokları bu dosyadan birebir alındı.

**Ortam notu.** Kaynak notu PaddleOCR'ı önerir. Ortak ortamda `pip install paddlepaddle paddleocr --dry-run` NumPy ve OpenCV sürümlerini değiştireceğini gösterdi (NumPy 2.3.5, opencv-contrib 4.10.0.84; kurulu opencv 5.1.0.95). Başka modüller aynı ortamı kullandığından kurulmadı. Yerine `rapidocr-onnxruntime` 1.4.4 kuruldu: paket PP-OCRv4 tespit (`ch_PP-OCRv4_det_infer.onnx`), PP-OCRv4 tanıma (`ch_PP-OCRv4_rec_infer.onnx`) ve yön sınıflandırıcısı (`ch_ppocr_mobile_v2.0_cls_infer.onnx`) modellerini ONNX Runtime ile çalıştırır. Yani ölçülen şey PP-OCR modelleridir; PaddleOCR'ın Python hattı değil. PP-OCR'ın kendi makalesi bu aşamanın kaynak notunda olmadığından hat ayrıntıları yalnız model dosyalarından ve ölçümden alındı.

**Fonksiyonlar.**

- `db_ikili`, `db_turev`, `poligon_ofset`, `alan_cevre`: Bölüm 1-2; denklem (2), (4), (6), (10). Ofset Vatti kırpma (pyclipper), alan ve çevre Shapely ile.
- `uzat`, `ctc_ileri`, `ctc_geri`, `ctc_kayip_grad`, `kaba_kuvvet`: Bölüm 4. Log uzayında *α*, *β* ve gradyan formülü; kaba kuvvet *C*ᵀ yolu sayar.
- `acgozlu`, `isin_arama`, `en_iyi_etiket_kaba`: Bölüm 5. Önek ışın araması ve gerçek en iyi etiket.
- `duzenleme`, `cer`, `wer`, `tr_kucuk`, `tr_buyuk`, `fold`: Bölüm 7-8.
- `render`, `veri_uret`, `CRNN`, `egit`: sentetik Türkçe satırlar (PIL), CRNN ve CTC eğitimi. `rapid_oku` RapidOCR çağrısı. `etiket_logp`, `oy_olasilik`, `oy_cogunluk`: plaka oylaması.

**Çekirdek kod.** Aşağıdaki bloklar dosyadan birebir alındı.

**1. Tespit: DB ve çokgen ofseti.**

```
def db_ikili(P, T, k=50.0):
    """Denklem (2): yaklaşık ikili harita 1 / (1 + exp(-k (P - T)))."""
    return 1.0 / (1.0 + np.exp(-k * (P - T)))

def db_turev(x, k=50.0):
    """Denklem (4): dl+/dx = -k f(x) exp(-kx) ve dl-/dx = k f(x); f(x) = sigmoid(kx)."""
    f = 1.0 / (1.0 + np.exp(-k * x))
    return -k * f * np.exp(-k * x), k * f

def poligon_ofset(pts, d, olcek=1000):
    """Vatti kırpma (pyclipper) ile çokgeni d kadar kaydır (d < 0: küçült)."""
    import pyclipper
    po = pyclipper.PyclipperOffset()
    po.AddPath([(int(round(x * olcek)), int(round(y * olcek))) for x, y in pts],
               pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
    out = po.Execute(d * olcek)
    return [[(x / olcek, y / olcek) for x, y in p] for p in out]

def alan_cevre(pts):
    from shapely.geometry import Polygon
    p = Polygon(pts)
    return p.area, p.length
```

```
=== 1. DBNet: türevlenebilir ikilileştirme ===
x = P - T; k = 50 (makale); f = sigmoid(kx); dl+/dx = -k(1-f); dl-/dx = k f
   x      f(k=1)  f(k=50)   dl+/dx(k=1) dl+/dx(k=50)  dl-/dx(k=1) dl-/dx(k=50)
 -0.30    0.4256   0.0000       -0.5744     -50.0000       0.4256       0.0000
 -0.10    0.4750   0.0067       -0.5250     -49.6654       0.4750       0.3346
 -0.02    0.4950   0.2689       -0.5050     -36.5529       0.4950      13.4471
  0.00    0.5000   0.5000       -0.5000     -25.0000       0.5000      25.0000
  0.02    0.5050   0.7311       -0.4950     -13.4471       0.5050      36.5529
  0.10    0.5250   0.9933       -0.4750      -0.3346       0.5250      49.6654
  0.30    0.5744   1.0000       -0.4256      -0.0000       0.5744      50.0000
autograd ile fark: dl+ 1.42e-14, dl- 7.11e-15
yanlış bölgede (x=-0.1) |dl+/dx| = 49.665 (k=1: 0.525); doğru bölgede (x=+0.1) 0.33464
1B kesit, P >= T (uyarlanır eşik)  : 01110001110 (iki metin ayrı)
1B kesit, DB > 0.5                 : 01110001110 | DB değerleri: [0.0, 1.0, 1.0, 1.0, 0.076, 0.076, 0.076, 1.0, 1.0, 1.0, 0.0]
1B kesit, sabit eşik P >= 0.5      : 01111111110 (iki metin birleşir)
kavisli bant: A = 7657.9, L = 572.5, D = A(1-r^2)/L = 11.236 (r = 0.4)
küçültülmüş: A' = 1732.6, L' = 482.2, D' = A' r'/L' = 5.390 (r' = 1.5)
genişletilmiş: A'' = 4422.7; özgün çokgenle IoU = 0.5775
bu çokgende IoU'yu en büyük yapan r' = 3.25 (IoU 0.9611); r' makalede ampirik sabit, küçültmenin tersi değil
dikdörtgen 200x40: A = 8000, L = 480, D = 14.000; küçülmüş A' = 2064.0, L' = 368.0 (A - L D + 4 D^2 = 2064.0)
  D' = 8.413; genişletilmiş alan 5382.3 (A' + L' D' + pi D'^2 = 5382.4); özgün alana oran 0.6728
```

Yorum. Autograd ile fark 1,4×10⁻¹⁴: denk. (4) doğru. 1B kesitte öğrenilmiş eşik iki metni ayırır (`01110001110`), sabit eşik birleştirir (`01111111110`). Dikdörtgende *A* − *LD* + 4*D*² = 2064 ve ölçülen *A*′ = 2064: ofset çarpıcı biçimde tam. Genişletme formülü *A*′ + *L*′*D*′ + *πD*′² = 5382,4 ölçülen 5382,3 ile uyuşur. Kavisli bantta genişletilmiş çokgenin özgün çokgenle IoU'su 0,5775'tir; *r*′ = 3,25 iken 0,9611: *r*′ küçültmenin tersi değil, ayarlanan bir sabittir.

**2. CTC: ileri, geri, gradyan.**

```
def uzat(etiket):
    """l -> l' : boş, l1, boş, l2, ..., boş (boş = 0)."""
    out = [0]
    for c in etiket:
        out += [int(c), 0]
    return out

def lse(a, axis=None):
    m = np.max(a, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    return (m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True))).squeeze() if axis is not None \
        else float(m.squeeze() + np.log(np.sum(np.exp(a - m))))

def ctc_ileri(logp, etiket):
    """alpha_t(s) log uzayında; logp (T, C) log-olasılık; blank = 0. Dönüş: logalpha (T, S), log p(l|y)."""
    T = logp.shape[0]
    lp = uzat(etiket)
    S = len(lp)
    la = np.full((T, S), NEG)
    la[0, 0] = logp[0, lp[0]]
    if S > 1:
        la[0, 1] = logp[0, lp[1]]
    for t in range(1, T):
        for s in range(S):
            a = la[t - 1, s]
            if s >= 1:
                a = np.logaddexp(a, la[t - 1, s - 1])
            if s >= 2 and lp[s] != 0 and lp[s] != lp[s - 2]:
                a = np.logaddexp(a, la[t - 1, s - 2])
            la[t, s] = a + logp[t, lp[s]]
    toplam = la[T - 1, S - 1] if S == 1 else np.logaddexp(la[T - 1, S - 1], la[T - 1, S - 2])
    return la, float(toplam)

def ctc_geri(logp, etiket):
    """beta_t(s): t anındaki yayımı içeren geri değişken (Graves 2006 gösterimi)."""
    T = logp.shape[0]
    lp = uzat(etiket)
    S = len(lp)
    lb = np.full((T, S), NEG)
    lb[T - 1, S - 1] = logp[T - 1, lp[S - 1]]
    if S > 1:
        lb[T - 1, S - 2] = logp[T - 1, lp[S - 2]]
    for t in range(T - 2, -1, -1):
        for s in range(S):
            b = lb[t + 1, s]
            if s + 1 < S:
                b = np.logaddexp(b, lb[t + 1, s + 1])
            if s + 2 < S and lp[s] != 0 and lp[s] != lp[s + 2]:
                b = np.logaddexp(b, lb[t + 1, s + 2])
            lb[t, s] = b + logp[t, lp[s]]
    return lb

def ctc_kayip_grad(logits, etiket):
    """-log p(l|x) ve logits üzerinden gradyan: y - (1 / (p y)) sum_{s: l'_s = k} alpha beta."""
    logits = np.asarray(logits, dtype=np.float64)
    logp = logits - np.array([lse(r) for r in logits])[:, None]
    la, lpl = ctc_ileri(logp, etiket)
    lb = ctc_geri(logp, etiket)
    lp = uzat(etiket)
    T, C = logp.shape
    g = np.exp(logp).copy()
    for k in range(C):
        idx = [s for s, c in enumerate(lp) if c == k]
        if idx:
            sl = np.array([lse(la[t, idx] + lb[t, idx]) for t in range(T)])
            g[:, k] -= np.exp(sl - lpl - logp[:, k])
    return -lpl, g

def yol_birlestir(yol):
    """B: önce tekrarları sil, sonra boşları sil."""
    cikti, onceki = [], None
    for c in yol:
        if c != onceki and c != 0:
            cikti.append(c)
        onceki = c
    return tuple(cikti)

def kaba_kuvvet(logp, etiket):
    """Denklem (1): B(pi) = l olan bütün yolların olasılık toplamı; C^T yol."""
    T, C = logp.shape
    top, sayi = 0.0, 0
    for yol in itertools.product(range(C), repeat=T):
        if yol_birlestir(yol) == tuple(etiket):
            sayi += 1
            top += math.exp(sum(logp[t, c] for t, c in enumerate(yol)))
    return math.log(top), sayi
```

```
=== 2. CTC ileri-geri algoritması ===
elle örnek: etiket 'ab', l' = [-, a, -, b, -], T = 3
alpha_t(s) (olasılık uzayı), satır t, sütun s:
[[0.2   0.6   0.    0.    0.   ]
 [0.06  0.32  0.18  0.18  0.   ]
 [0.006 0.114 0.05  0.408 0.018]]
p(l|y) = alpha_3(5) + alpha_3(4) = 0.4260; kaba kuvvet: 0.4260 (5 yol)
T=5 C=3 l=[1, 2]: ileri -1.1209637971  kaba kuvvet -1.1209637971  yol sayısı 35  fark 2.2e-16
T=5 C=3 l=[1, 1]: ileri -4.7082135081  kaba kuvvet -4.7082135081  yol sayısı 15  fark 0.0e+00
T=6 C=3 l=[2, 1, 2]: ileri -3.0181802737  kaba kuvvet -3.0181802737  yol sayısı 84  fark 4.4e-16
T=4 C=4 l=[3, 1, 3]: ileri -4.2521263826  kaba kuvvet -4.2521263826  yol sayısı 7  fark 8.9e-16
torch.nn.CTCLoss ile 6 durum: en büyük kayıp farkı 2.13e-14, en büyük gradyan farkı 2.09e-14
T=4 (etiket [1,1,2] için en az gereken), log p = -7.4371: tek yol 1 0 1 2
T=3, etiket [1,1,2] (en az 4 gerekir): log p = -1.000e+30 (yaklaşık -inf); torch (sıfır sonsuzluk kapalı): inf
```

Yorum. Elle örnek tablosu (Bölüm "Elle örnek", Örnek 2) birebir çıkar: *α*₃ = (0,006; 0,114; 0,05; 0,408; 0,018), *p* = 0,426. Kaba kuvvet ile fark ≤ 8,9×10⁻¹⁶; `torch.nn.CTCLoss` (float64, `blank=0`, `reduction="sum"`) ile 6 durumda (tekrarlı etiket [1, 1, 2, 3, 3], [2, 2, 2], *T* = 20, *C* = 30 dahil) kayıp farkı 2,1×10⁻¹⁴, logit gradyanı farkı 2,1×10⁻¹⁴. Sığmayan durumda (*T* = 3, etiket [1, 1, 2]) bizim log olasılık −10³⁰ (yani ≈ −∞), PyTorch `inf` kayıp verir.

**3. Kod çözme.**

```
def acgozlu(logp):
    """Her t için argmax, sonra B."""
    return yol_birlestir(np.argmax(logp, axis=1).tolist())

def isin_arama(logp, genislik=10):
    """Önek ışın araması (log uzayı): her önek için (boşla biten, boşsuz biten) log olasılıkları."""
    T, C = logp.shape
    huzme = {(): (0.0, NEG)}
    for t in range(T):
        yeni = {}

        def ekle(pre, pb, pnb):
            ob, onb = yeni.get(pre, (NEG, NEG))
            yeni[pre] = (np.logaddexp(ob, pb), np.logaddexp(onb, pnb))

        for pre, (pb, pnb) in huzme.items():
            top = np.logaddexp(pb, pnb)
            ekle(pre, top + logp[t, 0], NEG)                      # boş: önek değişmez
            if pre:
                ekle(pre, NEG, pnb + logp[t, pre[-1]])            # son harf tekrarı: önek değişmez
            for c in range(1, C):
                p = logp[t, c]
                if pre and pre[-1] == c:
                    ekle(pre + (c,), NEG, pb + p)                 # tekrar ancak boştan sonra yeni harf
                else:
                    ekle(pre + (c,), NEG, top + p)
        huzme = dict(sorted(yeni.items(), key=lambda kv: -np.logaddexp(*kv[1]))[:genislik])
    en = max(huzme.items(), key=lambda kv: np.logaddexp(*kv[1]))
    return en[0], float(np.logaddexp(*en[1]))

def en_iyi_etiket_kaba(logp):
    """Her etiket dizisinin toplam olasılığı (C^T yol); gerçek en iyi etiket."""
    T, C = logp.shape
    d = {}
    for yol in itertools.product(range(C), repeat=T):
        l = yol_birlestir(yol)
        d[l] = d.get(l, 0.0) + math.exp(sum(logp[t, c] for t, c in enumerate(yol)))
    return max(d.items(), key=lambda kv: kv[1])
```

```
=== 3. CTC kod çözme: açgözlü ve ışın araması ===
T=2, {boş, a}: y_t = (0.6, 0.4)
açgözlü: () (yol olasılığı 0.36); p('') = 0.36; p('a') = 0.16 + 0.24 + 0.24 = 0.64
ışın araması (genişlik 4): (1,), p = 0.64
rastgele T=7, C=4, 300 deneme: gerçek en iyi etiketten ayrılan: açgözlü 218, ışın(genişlik 16) 26, ışın(genişlik 1) 189
```

Yorum. Rastgele (düşük güvenli, *σ* = 0,8 logit) *T* = 7, *C* = 4 durumunda açgözlü 300'ün 218'inde gerçek en iyi etiketten ayrılır; genişlik 16 ışın 26'da; genişlik 1 ışın 189'da (tek önek tutsa bile boşla biten ve boşsuz biten olasılıkları toplar, bu yüzden açgözlüden iyidir). Bu oran gerçek modelde çok daha düşüktür: eğitilmiş CRNN'de açgözlü ve genişlik 8 ışın aynı CER'i verdi (Bölüm 6): çıktılar keskin olduğunda toplam ve en olası yol aynı etikete gider.

**4. Düzenleme uzaklığı, CER, WER, Türkçe tuzakları.**

```
def duzenleme(a, b):
    """Levenshtein uzaklığı (ikame, silme, ekleme maliyeti 1); a, b dizgi ya da liste."""
    D = np.zeros((len(a) + 1, len(b) + 1), dtype=np.int64)
    D[:, 0] = np.arange(len(a) + 1)
    D[0, :] = np.arange(len(b) + 1)
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + (a[i - 1] != b[j - 1]))
    return int(D[-1, -1])

def cer(ref, hip):
    return duzenleme(ref, hip) / max(len(ref), 1)

def wer(ref, hip):
    r, h = ref.split(), hip.split()
    return duzenleme(r, h) / max(len(r), 1)

def tr_kucuk(s):
    return s.replace("I", "ı").replace("İ", "i").lower()

def tr_buyuk(s):
    return s.replace("i", "İ").replace("ı", "I").upper()

def fold(s):
    """Türkçe harfleri ASCII karşılığına katlar (sözlükte olmayan harflerin en iyi durumu)."""
    tablo = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")
    return s.translate(tablo)
```

```
=== 4. Düzenleme uzaklığı, CER, WER; Türkçe tuzakları ===
özyinelemeli tanımla uyum: 300/300; kitten -> sitting = 3
CER 0.2632  WER 1.0000  | kapiyi acik birakma
CER 0.0000  WER 0.0000  | kapıyı açık bırakma
CER 0.4211  WER 0.3333  | kapıyı açık
CER 1.1053  WER 1.0000  | kapıyı açık bırakma lütfen tekrar tekrar
Büyük-küçük harf:
  ISPARTA: lower() = 'isparta' (7 kod noktası), tr_kucuk = 'ısparta'; upper() = 'ISPARTA', tr_buyuk = 'ISPARTA'
  İSTANBUL: lower() = 'i̇stanbul' (9 kod noktası), tr_kucuk = 'istanbul'; upper() = 'İSTANBUL', tr_buyuk = 'İSTANBUL'
  ışık: lower() = 'ışık' (4 kod noktası), tr_kucuk = 'ışık'; upper() = 'IŞIK', tr_buyuk = 'IŞIK'
  iğne: lower() = 'iğne' (4 kod noktası), tr_kucuk = 'iğne'; upper() = 'IĞNE', tr_buyuk = 'İĞNE'
  CER(tr_kucuk, lower) = 0.2308 (3 işlem / 13); CER(lower, tr_kucuk) ters yönde: 0.2143
  NFC uzunluk 11, NFD uzunluk 15; görünüşte aynı: CER(NFC, NFD) = 0.7273; normalize sonrası 0.0000
  katla (ç ğ ı ö ş ü -> c g i o s u): 'cagri suphe ISTANBUL'; CER(özgün, katlanmış) = 0.4545
```

Yorum. Özyinelemeli tanımla 300 rastgele çiftte tam uyum. `"IŞIK İSTANBUL".lower()` ile Türkçe doğru küçültme arasında 3 işlem vardır (iki `\textttI→\texttti` ikamesi ve `İ`'nin birleşik nokta eki): 3/13 = 0,2308. NFC/NFD farkı 11 ve 15 uzunlukta CER 0,7273 üretir.

**5. PP-OCR sözlüğü.**

```
=== 5. PP-OCR sözlüğü ve Türkçe harf denetimi ===
rapidocr-onnxruntime 1.4.4; modeller: ['ch_PP-OCRv4_det_infer.onnx', 'ch_PP-OCRv4_rec_infer.onnx', 'ch_ppocr_mobile_v2.0_cls_infer.onnx']
tanıyıcı çıktı şekli: ['p2o.DynamicDimension.2', 'p2o.DynamicDimension.3', 6625] -> sözlük 6623 simge + boş + boşluk = 6625
Türkçe harf sözlükte mi: Ç:YOK Ö:YOK Ü:var ç:YOK ö:YOK ü:var Ğ:YOK ğ:YOK İ:YOK ı:YOK Ş:YOK ş:YOK
ASCII Latin harf (A-Z a-z) sözlükte: 52/52
```

Yorum. Tanıyıcının çıktısı 6625 boyutludur: 6623 sözlük simgesi, bir boş ve bir boşluk. Sözlükte `ü` ve `Ü` vardır; `ç ğ ı İ ö ş` ve büyük karşılıkları `Ç Ğ Ö Ş` yoktur. 52 ASCII Latin harfinin hepsi vardır.

**6. Kendi CRNN + CTC tanıyıcımız ve RapidOCR.** Eğitim verisi PIL ile sentetik üretilir: 24 000 satır, 9 yazı tipi, 21-25 punto, kelime listesi A (87 kelime; her satırda 1-3 kelime) + rastgele karakter dizileri + plaka biçimi, ardından rastgele bulanıklık ve gürültü (güç ≤ 1,0). Test: kelime listesi B (55 kelime, A ile kesişmez), küçük harf, Başlık ve BÜYÜK harf (`tr_buyuk` ile), 60 satır; eğitimde olmayan Tahoma ve Verdana ile bir de eğitimde olan yazı tipleriyle.

```
class CRNN(nn.Module):
    """CNN (yükseklik 32 -> 1) + çift yönlü LSTM + doğrusal; T = W / 4 (CRNN, Şekil 1)."""

    def __init__(self, c, gizli=128):
        super().__init__()

        def blok(i, o):
            return [nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True)]

        self.cnn = nn.Sequential(*blok(1, 64), nn.MaxPool2d(2, 2), *blok(64, 128), nn.MaxPool2d(2, 2),
                                 *blok(128, 256), *blok(256, 256), nn.MaxPool2d((2, 1), (2, 1)),
                                 *blok(256, 256), nn.MaxPool2d((4, 1), (4, 1)))
        self.rnn = nn.LSTM(256, gizli, num_layers=2, bidirectional=True, batch_first=True)
        self.cikis = nn.Linear(2 * gizli, c)

    def forward(self, x):
        f = self.cnn(x).squeeze(2).transpose(1, 2)        # (B, T, 256)
        f, _ = self.rnn(f)
        return self.cikis(f)                               # (B, T, C) logit

def egit(adim=3500, tohum=37):
    torch.manual_seed(tohum)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    Xtr, Ytr = veri_uret(24000, SOZ_A, FONT_EGITIM, tohum, guc=1.0)
    model = CRNN(C_SAYI).to(DEV)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"CRNN parametre: {n_par:,}; eğitim {len(Xtr)} satır, yazı tipleri: {len(FONT_EGITIM)}; T = {320 // 4}; sınıf sayısı {C_SAYI}")
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=adim, pct_start=0.15)
    rng = np.random.default_rng(tohum)
    Xg = torch.tensor(Xtr, device=DEV)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    for adim_i in range(adim):
        model.train()
        idx = rng.integers(0, len(Xtr), 64)
        x = Xg[idx].float().unsqueeze(1) / 255.0
        x = x + torch.randn_like(x) * 0.03 * float(rng.random())
        hedef = [[A2I[c] for c in Ytr[i]] for i in idx]
        flat = torch.tensor([c for h in hedef for c in h], dtype=torch.long)
        uz = torch.tensor([len(h) for h in hedef], dtype=torch.long)
        lg = model((x - 0.5) / 0.5)
        lp = F.log_softmax(lg, dim=2).transpose(0, 1).cpu()      # CPU'da CTC: belirlenimci geri geçiş
        kayip = ctc(lp, flat, torch.full((64,), lg.shape[1], dtype=torch.long), uz)
        opt.zero_grad(set_to_none=True)
        kayip.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sch.step()
        if adim_i % 500 == 0 or adim_i == adim - 1:
            print(f"  adım {adim_i:4d}  CTC kayıp {kayip.item():.4f}")
    return model
```

```
=== 6a. CRNN eğitimi ===
CRNN parametre: 2,360,844; eğitim 24000 satır, yazı tipleri: 9; T = 80; sınıf sayısı 76
  adım    0  CTC kayıp 33.9504
  adım  500  CTC kayıp 0.2227
  adım 1000  CTC kayıp 0.0234
  adım 1500  CTC kayıp 0.0070
  adım 2000  CTC kayıp 0.0053
  adım 2500  CTC kayıp 0.0030
  adım 3000  CTC kayıp 0.0039
  adım 3499  CTC kayıp 0.0012
```

```
=== 6. Kendi CRNN + CTC tanıyıcımız ve RapidOCR (PP-OCRv4): CER ===
[görülmemiş yazı tipi (tahoma, verdana)] 60 satır, 532 karakter
  CRNN açgözlü   CER 0.0075  satır doğruluğu 0.933
  CRNN ışın(8)   CER 0.0075  satır doğruluğu 0.933
  RapidOCR       CER 0.1974  satır doğruluğu 0.267
  RapidOCR, ASCII'ye katlanmış referansla CER 0.0733 (sözlük tavanı)
  referansta Türkçe harf (ç ğ ı İ ö ş ü ve büyükleri): 79 adet
  WER: CRNN 0.0417  RapidOCR 0.5917
[görülen yazı tipi (arial, calibri, times)] 60 satır, 523 karakter
  CRNN açgözlü   CER 0.0000  satır doğruluğu 1.000
  CRNN ışın(8)   CER 0.0000  satır doğruluğu 1.000
  RapidOCR       CER 0.2084  satır doğruluğu 0.367
  RapidOCR, ASCII'ye katlanmış referansla CER 0.0956 (sözlük tavanı)
  referansta Türkçe harf (ç ğ ı İ ö ş ü ve büyükleri): 85 adet
  WER: CRNN 0.0000  RapidOCR 0.5417
örnek satırlar (referans | CRNN | RapidOCR):
  'ÇORAP GÖMLEK' | 'ÇORAP GÖMLEK' | 'CORAP GOMLEK'
  'Buz' | 'Buz' | 'Buz'
  'yolcu durak' | 'yolcu durak' | 'yolcu durak'
  'Durak' | 'Durak' | 'Durak'
  'Mağaza' | 'Mağaza' | 'Magaza'
  'Gömlek' | 'Gömlek' | 'Gomlek'
RapidOCR eşit uzunlukta satırlarda Türkçe harf dönüşümleri (en sık): [(('ı', 'i'), 13), (('Ç', 'C'), 6), (('ö', 'o'), 6), (('ç', 'c'), 6), (('Ğ', 'G'), 5), (('Ş', 'S'), 5), (('ü', 'u'), 5), (('Ö', 'O'), 4)]
```

Yorum. (1) RapidOCR'ın ASCII'ye katlanmış referansla CER'i 0,0733: Türkçe harf farkı silinse bile yüzde 7'lik bir hata kalır; kalanın nedenini (tespit kaçakları, boşluk kararları, harf karışmaları) ayrıştırmadık. (2) Ham CER 0,1974 ile katlanmış 0,0733 arasındaki 0,124'lük fark doğrudan sözlük ve Türkçe harf dağılımıdır. En sık dönüşümler: ı→i (13), Ç→C, ö→o, ç→c (6'şar), Ğ→G, Ş→S (5'er). (3) CRNN görülmemiş yazı tipinde CER 0,0075 (satır doğruluğu 0,933), görülen yazı tipinde 0,0000. Bu bir *aynı üretecin içinde* ölçümdür; gerçek sahne ölçülmedi. Karşılaştırma mimari üstünlüğü değil, dağılım ve sözlük farkını gösterir: RapidOCR çok dilli genel bir modeldir. (4) Açgözlü ve ışın (8) aynı sonucu verdi.

**7. Yön sınıflandırıcısı.** 30 tek kelimelik satır 180 derece döndürüldü. (Çok kelimeli döndürülmüş satırda okuma sırası da ters döner; sıra farkı CER'e karışmasın diye tek kelime kullanıldı.)

```
=== 7. Yön sınıflandırıcısı (180 derece dönmüş, tek kelimelik satırlar) ===
  dönmüş satırlar, sınıflandırıcı açık : CER 0.1635  ASCII-katlı CER 0.0314
  dönmüş satırlar, sınıflandırıcı kapalı: CER 0.9497  ASCII-katlı CER 0.9497
```

Yorum. Sınıflandırıcı kapalıyken tanıyıcı baş aşağı şeridi okuyamaz (CER 0,9497); açıkken CER 0,1635 ve katlanmış referansta 0,0314. Yani yön sınıflandırıcısı küçük ve ucuzdur, kaldırılırsa baş aşağı metin tamamen kaybolur.

**8. Plaka senaryosu.** Biçim: il kodu (01-81), 1-3 harf, 2-4 rakam (örnek: `34 ABC 1234`). Her plaka için aynı görüntüden 5 kare üretilir: rastgele ±2 derece dönme, bulanıklık ve gürültü (güç 0,8). CRNN tek kare okur; oylama iki yoldan yapılır: çoğunluk (en sık görülen dizgi) ve olasılık (adayların her karedeki CTC log olasılıklarının toplamı).

```
def etiket_logp(lp, s):
    """log p(s | y) = -CTC kayıp (torch)."""
    hedef = torch.tensor([[A2I[c] for c in s]])
    return -F.ctc_loss(torch.tensor(lp).unsqueeze(1), hedef, torch.tensor([lp.shape[0]]),
                       torch.tensor([len(s)]), blank=0, reduction="sum", zero_infinity=False).item()

def oy_olasilik(lp, kareler):
    """Aday dizgiler: karelerin açgözlü okumaları; skor: sum_f log p(aday | kare f) (CTC ileri)."""
    oku = ["".join(ALFABE[i] for i in acgozlu(lp[f])) for f in kareler]
    aday = list(dict.fromkeys(oku))
    skor = [sum(etiket_logp(lp[f], a) if a else -1e9 for f in kareler) for a in aday]
    return aday[int(np.argmax(skor))]

def oy_cogunluk(lp, kareler):
    oku = ["".join(ALFABE[i] for i in acgozlu(lp[f])) for f in kareler]
    sayac = {}
    for o in oku:
        sayac[o] = sayac.get(o, 0) + 1
    return max(sayac.items(), key=lambda kv: (kv[1], -oku.index(kv[0])))[0]
```

```
=== 8. Plaka senaryosu: kareler arası oylama ===
150 plaka x 5 kare; bozulma gücü 0.8; kare başına rastgele ±2 derece dönme
  tek kare (750 okuma)  satır doğruluğu 0.863  CER 0.0215
  çoğunluk oyu (5 kare)  satır doğruluğu 0.960  CER 0.0052
  olasılık oyu (5 kare)  satır doğruluğu 0.987  CER 0.0015
  olasılık oyu, ilk 1 kare: satır doğruluğu 0.833
  olasılık oyu, ilk 2 kare: satır doğruluğu 0.940
  olasılık oyu, ilk 3 kare: satır doğruluğu 0.980
  olasılık oyu, ilk 5 kare: satır doğruluğu 0.987
```

Yorum. Tek kare satır doğruluğu 0,863 (CER 0,0215). Beş kareyle çoğunluk 0,960, olasılık oyu 0,987 (CER 0,0015). Olasılık oyu çoğunluktan iyidir çünkü eşit sayıda oy alan adaylar arasında karelerin güvenini kullanır; kare sayısı arttıkça kazanç doygunlaşır (ilk 3 kare 0,980, ilk 5 kare 0,987). Bu ölçüm sentetik plakadır; gerçek kamera hareket bulanıklığı, farklı plaka yazı tipleri ve izin kopması içermez.

**9. Şekiller.**

![DB ikilileştirmesi ve türevi, kavisli metin çokgeni: özgün, küçültülmüş ve genişletilmiş](gorsel/k3-sek-03.png)

Şekil 3. Sol: DB ikilileştirmesi *k* = 1 ve *k* = 50 ile sert eşik. Orta: ∂*l*₊/∂*x* ve ∂*l*₋/∂*x*. Sağ: kavisli metin çokgeni (siyah), küçültülmüş (mavi, *r* = 0,4) ve genişletilmiş (yeşil, *r*′ = 1,5) hâli.

![Bir satır görüntüsü ve CRNN'in çerçeve başına CTC olasılıkları](gorsel/k3-sek-04.png)

Şekil 4. Bir test satırı ve CRNN çıktısı: her renk bir harfin çerçeve olasılığıdır. Olasılık her harf için bir ya da iki çerçevede tepe yapar, çerçevelerin çoğunda boş baskındır (CTC'nin tipik sivri çıktısı; metin bitince 40. çerçeveden sonra yalnız boş). Açgözlü çıktı, boş olmayan tepelerin sırayla birleşimidir. Renkler döngüsel olduğundan R ile boş aynı maviyi paylaşır.

### Sık yapılan hatalar

**Hata 1: Tanıyıcı sözlüğünü denetlemeden modeli seçmek.** Belirti: Türkçe satırlarda ç, ğ, ı, ö, ş yerine c, g, i, o, s çıkar; doğru modelle ilgisiz görünür. Neden: PP-OCRv4 çok dilli tanıyıcının sözlüğünde bu harfler yok (kod bölüm 5); model onları üretemez. Ölçüm: CER 0,1974, katlanmış referansla 0,0733. Düzeltme: eğitimden ya da seçimden önce hedef alfabenin her harfini sözlükte ara; yoksa Latin ya da Türkçe sözlüklü bir model kullan ya da ince ayar yap. Dikkat: ü sözlükte var, ama yine de 5 kez `u` okundu; sözlükte var olmak yeterli değildir.

**Hata 2: Türkçe metni lower() ve upper() ile normalleştirmek.** Belirti: CER ya da WER, model doğru okuduğu hâlde sıfırdan farklı. Neden: `"I".lower()` = `i` (Türkçe: ı), `"İ".lower()` iki kod noktası, `"iğne".upper()` = IĞNE (Türkçe: İĞNE). Ölçüm: CER(`tr_kucuk`, `lower`) = 0,2308. Düzeltme: önce `\textttI,\textttİ,\texttti,\textttı` elle eşle, sonra `lower()`/`upper()`.

**Hata 3: Unicode biçimini (NFC/NFD) yok saymak.** Belirti: iki aynı görünen dizgi arasında büyük CER. Neden: "ş" tek kod noktası ya da "s" + birleşik çengel olabilir; "çağrı şüphe" NFC 11, NFD 15 uzunluktadır. Ölçüm: CER 0,7273. Düzeltme: referans ve hipotezi karşılaştırmadan önce `unicodedata.normalize("NFC", ...)`.

**Hata 4: CTC'de çerçeve sayısını ve zero\_infinity'yi gözden kaçırmak.** Belirti: kayıp `inf` ya da `zero_infinity=True` ile kayıp "iyi" görünür ama doğruluk yükselmez. Neden: etiket |*l*| ve ardışık eş harf çifti sayısı *r* için `T < |l| + r` iken hiçbir yol *l*'yi vermez, *p* = 0. Örnek: [1, 1, 2] için *T* = 3 yetmez (*T* ≥ 4). `zero_infinity=True` bu örnekleri sessizce atar. Düzeltme: *T* = *W*/4 çerçevenin en uzun etikete yettiğini önce say; kaç örneğin `inf` verdiğini günlükle. Ayrıca boş simgesi indeksi (`blank=0`) etiket indekslerinden ayrı olmalı: etiketi 0'dan başlatma.

**Hata 5: Açgözlü çıktıyı "en iyi etiket" saymak.** Belirti: belirsiz bölgelerde boş ya da kısa dizgi. Neden: en olası yol, en olası etiket değildir. Örnek: *y* = (0,6; 0,4) iki çerçevede: açgözlü boş (0,36), doğru "a" (0,64). Ölçüm: 300 düşük güvenli durumun 218'inde ayrılık; ışın (16) ile 26. Düzeltme: belirsiz modelde ışın araması; keskin modelde fark azdır (bu derste CRNN'de CER eşit), ama ölç.

**Hata 6: Genişletme oranını küçültmenin tersi sanmak.** Belirti: kutular metnin kenarında kırpılır ya da komşu satıra taşar. Neden: *r*′ = 1,5 ve *r* = 0,4 birbirinin tersi değildir. Ölçüm: kavisli bantta *r*′ = 1,5 ile IoU 0,5775; en iyi *r*′ = 3,25 ile 0,9611; dikdörtgende genişletilmiş alan özgün alanın 0,6728'i. Düzeltme: `unclip_ratio` gibi parametreyi kendi doğrulama kümende tara.

**Hata 7: Tek kare okumayla plaka kararı vermek.** Belirti: aynı plakanın kareleri farklı dizgiler verir; sistem ardışık alarm üretir. Ölçüm: tek kare 0,863, beş kare çoğunluk 0,960, olasılık oyu 0,987. Düzeltme: iz başına kareleri topla; adayı CTC olasılıklarının toplamıyla seç; eşit uzunluk ve biçim denetimi (il kodu 01-81) ekle. Bu derste gerçek plaka verisi yok.

**Hata 8: Yön sınıflandırıcısını atmak ya da döndürülmüş satırda okuma sırasını unutmak.** Belirti: baş aşağı etiketlerde boş ya da anlamsız çıktı. Ölçüm: sınıflandırıcı kapalı CER 0,9497, açık 0,1635. 180 derece dönmüş satırda ayrıca kelime sırası da tersine döner; çok kelimeli satırı soldan sağa sıralayan bir betik CER'i yapay biçimde şişirir (bu yüzden deney tek kelimeyle yapıldı). Düzeltme: 90 ve 270 derece için ayrı sınıf ya da belge yönü tespiti; satırları sınıflandırıcı sonrası yeniden sırala.

**Hata 9: Sentetik başarıyı gerçek sahneye taşımak.** Belirti: "CRNN CER 0,0075, RapidOCR 0,1974; CRNN 26 kat iyi". Neden: CRNN test satırlarını üreten aynı üretecin yazı tipi ailesinde eğitildi, RapidOCR çok dilli genel model; test yazı tipleri farklı olsa da arka plan, perspektif, lens bulanıklığı, JPEG ve dil modeli etkisi yok. Düzeltme: gerçek kamera karelerinden etiketli doğrulama kümesi kur; sentetik veriyi eğitimde destek olarak kullan, ölçümde değil.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** DB'de *k* = 50 ve `x = P − T_(i,j) = −0,1` iken pozitif etiketli bir piksel için |∂*l*₊/∂*x*| nedir?

a) 0,335

b) 5,0

c) 49,67

d) Tam olarak 50 (= *k*)

**Soru 2.** "elli" etiketini CTC ile eğitirken bir örnek en az kaç çerçeve gerektirir?

a) 4: etiketteki harf sayısı

b) 5: harf sayısı artı "ll" için araya girmesi gereken boş

c) 6: her harf için bir boş

d) 8: iki kat harf sayısı

**Soru 3.** Etiket "aa" için *l*′ = (−, *a*, −, *a*, −). *α*ₜ(4) özyinelemesinde *α*ₜ₋₁(2)'den atlama terimi neden yoktur?

a) *l*′₂ bir boştur

b) *l*′₄ bir boştur

c) *α*ₜ₋₁(2) her zaman sıfırdır

d) *l*′₄ = *l*′₂: atlarsak iki "a" bitişir ve `B` onları tek "a" yapar

**Soru 4.** İki çerçeve ve {−, *a*} için her çerçevede *y* = (0,6; 0,4). *p*("a" | *y*) kaçtır?

a) 0,36

b) 0,40

c) 0,64

d) 0,76

**Soru 5.** `"IŞIK İSTANBUL".lower()` ile Türkçe doğru küçültme (`tr_kucuk`) arasındaki CER kaçtır (13 karakterlik referans)?

a) 0,1538 (2/13)

b) 0,2308 (3/13)

c) 0,3077 (4/13)

d) 0: iki dizgi aynı görünür

### Kendin yap

1. **DB gradyanı.** *k* = 50 ve *k* = 10 için *x* = −0,04 noktasında *f*, ∂*l*₊/∂*x* ve ∂*l*₋/∂*x* değerlerini bul. Hangi *k* yanlış bölgede daha güçlü gradyan verir ve bunun bedeli ne olur?

**Cevap:**

*k* = 50: *f* = 1/(1 + *e*²) = 0,1192; ∂*l*₊/∂*x* = −50·0,8808 = −44,04; ∂*l*₋/∂*x* = 50·0,1192 = 5,96. *k* = 10: `f = 1/(1 + e^(0,4)) = 0,4013`; ∂*l*₊/∂*x* = −10·0,5987 = −5,99; ∂*l*₋/∂*x* = 4,01. *k* büyüdükçe yanlış bölgedeki gradyan büyür (44,0 ve 6,0); ama geçiş bandı daralır, yani |*x*| küçükken (*P* ≈ *T*) gradyan birden sönmeye başlar ve eğitim keskin kararlara kilitlenir. Makale *k* = 50 seçmiştir.

```
import math
for k in (50, 10):
    f = 1 / (1 + math.exp(-k * -0.04))
    print(k, round(f, 4), round(-k * (1 - f), 2), round(k * f, 2))   # 50 0.1192 -44.04 5.96 / 10 0.4013 -5.99 4.01
```

1. **CTC elle.** {−, *a*} ve her çerçevede *y* = (0,5; 0,5), *T* = 3. *p*("aa") ve *p*("a") kaçtır? İleri tablosu ile ve yol sayarak bul.

**Cevap:**

"aa" için tek yol `a-a`: 0,5³ = 0,125. "a" için `B(π) = a` olan yollar: tek bir bitişik "a" öbeği; öbek uzunluğu 3 (1 yol), 2 (2 yol: `aa-`, `-aa`), 1 (3 yol): toplam 6 yol, 6·0,125 = 0,75. İleri tablosu aynı sonucu verir; *T* = 3 "aa" için asgari uzunluktur: tek yol.

```
import itertools
def B(p):
    out, prev = [], None
    for c in p:
        if c != prev and c != 0:
            out.append(c)
        prev = c
    return tuple(out)
for et in ((1, 1), (1,)):
    print(et, sum(0.5 ** 3 for p in itertools.product((0, 1), repeat=3) if B(p) == et))   # (1, 1) 0.125 / (1,) 0.75
```

1. **CER ve WER.** Referans "şehir köprüsü", hipotez "sehir kopru". Düzenleme uzaklığını, CER'i ve WER'i bul. Doğru yazılmış "şehir köprüsü"yü kendisinin NFD biçimiyle normalize etmeden karşılaştırırsan CER kaç çıkar?

**Cevap:**

Referans 13 karakter: ş→s (1), ö→o (1), ü→u (1), sondaki "sü" silinir (2): 5 işlem; CER = 5/13 = 0,3846. İki kelimenin ikisi de yanlış: WER = 1,0. NFD biçimde ş = s + birleşik çengel, ö = o + birleşik nokta, ü = u + birleşik nokta: 4 birleşik harf (ş, ö, ü, ü) her biri bir ikame ve bir ekleme ister, düzenleme uzaklığı 8, CER 8/13 = 0,6154 (NFD uzunluk 17). Metin aynıdır: iki tarafı da NFC'ye çevir.

```
import unicodedata
def d(a, b):
    D = [[i + j if i * j == 0 else 0 for j in range(len(b) + 1)] for i in range(len(a) + 1)]
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            D[i][j] = min(D[i-1][j] + 1, D[i][j-1] + 1, D[i-1][j-1] + (a[i-1] != b[j-1]))
    return D[-1][-1]
print(d("şehir köprüsü", "sehir kopru"), d("şehir köprüsü", unicodedata.normalize("NFD", "şehir köprüsü")))   # 5 8
```

**Medium yazısı fikri.** Başlık: "OCR'ın Türkçe sorunu modelde değil, sözlükte". Üç şekil: (1) PP-OCRv4 sözlüğünde olan ve olmayan Türkçe harfler; (2) ham CER 0,1974, katlanmış CER 0,0733 ve kendi CRNN'imiz 0,0075; (3) CTC ızgarası (Şekil 2) ile *T* ≥ |*l*| + *r* kuralı.

## Konu 4: Tek gözle derinlik: Depth Anything

### Önce hatırla

Ön koşul: [Aşama 4, Ders 0018](../../asama-4/lessons/0018-stereo-duzeltme-ve-disparite.html) (disparite ve derinlik) ve [Ders 0032](../../asama-4/lessons/0032-vggt-ileri-beslemeli-geometri.html) (VGGT). Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 ([Ders 0018](../../asama-4/lessons/0018-stereo-duzeltme-ve-disparite.html)): Düzeltilmiş stereo çiftte odak *f* (piksel), baz çizgisi *B*, disparite *d* iken derinlik *Z* nedir? *d*'deki sabit hata derinliği nasıl bozar?

**Soru 2.** Soru 2 ([Ders 0032](../../asama-4/lessons/0032-vggt-ileri-beslemeli-geometri.html)): VGGT bir görüntü kümesinden ne çıkarır ve çıktıların ölçeği neyle belirlenir?

**Soru 3.** *y* ≈ *s* *x* + *t* doğrusunu en küçük kareler ile uydurmak için normal denklemler nelerdir?

### Neden gerekli

- **Tek kamera yeter.** Sabit güvenlik kamerasında stereo çifti, LiDAR ya da derinlik sensörü yoktur. Tek görüntüden derinlik, mevcut kameradan "ne kadar uzakta?" bilgisi çıkarır: mesafe kuralı, bölge kuralı, 3B yerleşim.
- **Derinlik ölçeği bilinmez.** Bir görüntü, sahnenin her ölçeği için aynıdır (Matematik 1. bölüm). Model göreli derinlik verir; metre için ek bilgi gerekir. Ölçüm: yalnız ölçek hizalaması AbsRel 0,0413 verir; her görüntü için ölçek ve kayma hizalaması 0,0066; 13 görüntünün ortak (*s*, *t*) değeri 0,1342.
- **Hizalama uzayı sonucu değiştirir.** Depth Anything V2 ters derinlik üretir. Aynı çıktıyı derinlik uzayında hizalamak TUM'da AbsRel'i 0,0340'tan 0,0710'a çıkarır (kod bölüm 2 ve 8).
- **Metrik model her sahnede doğru değildir.** DA3 metrik modeli, 0,2-0,4 m'deki satranç tahtasını 0,63-0,87 m'de görür (AbsRel 1,3297). Bilinen bir nesneyle ölçek düzeltmesi bunu 0,1420'ye indirir (kod bölüm 7).
- **Çok görünüm ölçeği sabitler.** Aynı sekiz TUM karesinde görünüm başına ölçek *s*ᵢ'nin değişim katsayısı tek görünümde 0,138, çok görünümde 0,045 çıkar (kod bölüm 8). DA3'ün asıl katkısı budur.
- **Derinlik mesafe değildir.** Görüntü köşesinde √(1 + *x*² + *y*²) çarpanı 1,2654'e çıkar (kod bölüm 7): kural "mesafe < 3 m" ise Z ile mesafe farkı karar değiştirir.

### Sezgi

**Ölçek belirsizliği.** Kamera *X* noktasını piksele *p* ∼ *KX* olarak izdüşürür. *X* yerine *λX* koyunca *K*(*λX*) = *λKX* aynı pikseli verir. Tek görüntü bu iki sahneyi ayıramaz. Model, "kanepe yaklaşık bu büyüklükte olur" gibi öğrendiği bilgiyle ölçeği tahmin eder; bu tahmin sahneye bağlıdır. İkinci belirsizlik kayma: model, ters derinliği keyfi bir ofsetle de verebilir (eğitim verisi farklı kamera ve işlemden gelir). Bu yüzden "göreli derinlik" yalnız ölçek ve kaymaya kadar doğrudur.

**Çözüm: değişmez kayıp.** MiDaS'ın fikri, kaybı hesaplamadan önce tahmini GT'ye en iyi uyan ölçek ve kaymayla hizalamaktır. Böylece model ölçeği ezberlemeye zorlanmaz; yalnız göreli yapıyı (hangisi daha yakın, ne kadar) öğrenir. Depth Anything V2 aynı kaybı kullanır (§5.2). Metrik derinlik gerekirse model sonradan metrik veriyle ince ayar görür (V2 §7.3; DA3 §4.4).

![Sol: dört nokta için tahmin ile GT ters derinlik arasındaki doğru ve artıklar. Sağ: aynı piksele düşen X ve lambda X noktaları](gorsel/k4-sek-01.png)

*Şekil 1. Sol: dört nokta ve en küçük karelerle bulunan doğru (kırmızı dikey çizgiler artıklardır, ölçek büyütülmemiştir). Sağ: kameradan geçen ışın üzerindeki bütün noktalar aynı piksele düşer; tek görüntü ölçeği ayıramaz.*

**Depth Anything hattı.** V2 üç adımdır (§5.1): (1) en güçlü öğretmeni (DINOv2-G) yalnız kesin etiketli sentetik görüntüyle eğit; (2) öğretmenle büyük, etiketsiz gerçek görüntü kümesine sahte derinlik etiketi bas; (3) öğrencileri (S, B, L, G) yalnız bu sahte etiketli gerçek görüntülerle eğit. Sentetik veri keskin kenar verir ama gerçek dünyadan farklıdır (§3); gerçek veri çeşitlidir ama etiketi kaba ve eksiktir. Sahte etiket ikisini birleştirir (§4).

![Depth Anything V2 üç adımlı eğitim hattı](gorsel/k4-sek-02.png)

*Şekil 2. Depth Anything V2'nin eğitim hattı. Sayılar makaleden (§5.2, §7.1); ben ölçmedim.*

### Matematik: adım adım

**Gösterim.** *Z*: derinlik (kamera ekseni boyunca, metre); *d* = 1/*Z*: ters derinlik; *d̂*: modelin ters derinlik çıktısı (ölçeksiz); *M*: geçerli piksel sayısı; (*s*, *t*): ölçek ve kayma; *r*ᵢ = *sd̂*ᵢ + *t* − *d*ᵢ: hizalama artığı. *K*: iç parametre; (*R*, *t*): kamera pozu; *p* = (*u*, *v*, 1)ᵀ: piksel. Makalelerde ters derinlik "disparity" diye geçer; stereo disparitesi (Ders 0018) bunun *fB* ile çarpılmış hâlidir.

#### 1. Tek görüntüden derinlik: belirsizlik, göreli ve metrik (V2 §5.2, dipnot 2; DA3 §4.4)

![Türetme kartı: 1. Tek görüntüden derinlik: belirsizlik, göreli ve metrik (V2 §5.2, dipnot 2; DA3 §4.4)](gorsel/k4-tur-01.png)

*Türetme kartı: Tek görüntüden derinlik: belirsizlik, göreli ve metrik (V2 §5.2, dipnot 2; DA3 §4.4) (adımlar numaralı).*

#### 2. Ölçek ve kaymaya değişmez kayıp: kapalı çözüm (V2 §5.2; MiDaS; DA3 denk. (8))

![Türetme kartı: 2. Ölçek ve kaymaya değişmez kayıp: kapalı çözüm (V2 §5.2; MiDaS; DA3 denk. (8))](gorsel/k4-tur-02.png)

*Türetme kartı: Ölçek ve kaymaya değişmez kayıp: kapalı çözüm (V2 §5.2; MiDaS; DA3 denk. (8)) (adımlar numaralı).*

#### 3. Metrikler: AbsRel ve *δ* < 1,25

![Türetme kartı: 3. Metrikler: AbsRel ve δ < 1,25](gorsel/k4-tur-03.png)

*Türetme kartı: Metrikler: AbsRel ve δ < 1,25 (adımlar numaralı).*

#### 4. Gradyan eşleme kaybı ve kenar keskinliği (V2 §5.2, B.7)

![Türetme kartı: 4. Gradyan eşleme kaybı ve kenar keskinliği (V2 §5.2, B.7)](gorsel/k4-tur-04.png)

*Türetme kartı: Gradyan eşleme kaybı ve kenar keskinliği (V2 §5.2, B.7) (adımlar numaralı).*

#### 5. DPT başlığı: ViT belirteçlerinden çok ölçekli yoğun tahmin (V2 §7.1)

![Türetme kartı: 5. DPT başlığı: ViT belirteçlerinden çok ölçekli yoğun tahmin (V2 §7.1)](gorsel/k4-tur-05.png)

*Türetme kartı: DPT başlığı: ViT belirteçlerinden çok ölçekli yoğun tahmin (V2 §7.1) (adımlar numaralı).*

![DPT başlığı: dört ViT bloğundan reassemble, fusion ve başlık](gorsel/k4-sek-03.png)

*Şekil 3. DPT başlığı: dört ara blok, reassemble ile dört çözünürlüğe, fusion ile 64 kanallı piramide, başlık ile tek kanallı ters derinliğe dönüşür. Şekiller kod çıktısındadır (girdi 518×518).*

#### 6. Depth Anything V2: veri ve öğretmen-öğrenci (V2 §3, §4, §5)

1. **Gerçek etiketin sorunu.** Gerçek derinlik verisi (HRWSI, DIML gibi) kaba, seyrek ve gürültülüdür; sentetik veri (Hypersim, vKITTI gibi) tam ve kesindir (§3). Bu yüzden V2 gerçek etiketli görüntüyü tümüyle sentetikle değiştirir.
2. **Sentetik verinin sorunları.** (a) Dağılım kayması: sentetik görüntüler fazla "temiz" ve "düzenli". (b) Sahne kapsamı sınırlı ve yineleyici. Küçük modeller sentetikten gerçeğe kendi başına geçemez; yalnız DINOv2-G tatmin edici sonuç verir (§3, Şekil 5).
3. **Çözüm: sahte etiket.** Öğretmen sentetikle eğitilir, etiketsiz gerçek görüntülere sahte derinlik basar, öğrenci yalnız bunlarla eğitilir (§4, §5.1). Damıtma *etiket düzeyindedir*: öğrenci öğretmenin çıktısını taklit eder, özelliklerini değil (özellik düzeyi damıtma öğretmen-öğrenci boyut farkı büyükken her zaman işe yaramaz, §4).
4. **Sayılar.** Beş sentetik veri kümesi (595 bin görüntü), sekiz sahte etiketli gerçek veri kümesi (62 milyon görüntü). Öğretmen DINOv2-G (1,3 milyar parametre). Dört öğrenci: DINOv2 S, B, L, G (§5.2).
5. **Ölçüm ayarları.** Eğitim 518×518; öğretmen için 160 bin adım, öğrenci için 480 bin adım; kodlayıcı ve kod çözücü öğrenme hızı 5e-6 ve 5e-5 (§7.1). Küçük model bu derste ölçülür: HF'de V2 Small 24,785 milyon parametre.

#### 7. Depth Anything 3: ışın gösterimi, tek transformer, VGGT ile ilişki (DA3 §3, §4)

![Türetme kartı: 7. Depth Anything 3: ışın gösterimi, tek transformer, VGGT ile ilişki (DA3 §3, §4)](gorsel/k4-tur-06.png)

*Türetme kartı: Depth Anything 3: ışın gösterimi, tek transformer, VGGT ile ilişki (DA3 §3, §4) (adımlar numaralı).*

![Depth Anything 3: tek transformer, kamera belirteci, Dual-DPT, derinlik ve ışın çıktısı](gorsel/k4-sek-04.png)

*Şekil 4. DA3'ün yapısı. Tek görüntüde model tek gözlü derinliğe indirgenir; çoklu görüntüde çapraz görünüm dikkati ölçeği ve pozu tutarlı kılar. Kaynak: DA3 §3.2.*

#### 8. Sabit kamerada derinlikten mesafe ve bölge kuralı

![Türetme kartı: 8. Sabit kamerada derinlikten mesafe ve bölge kuralı](gorsel/k4-tur-07.png)

*Türetme kartı: Sabit kamerada derinlikten mesafe ve bölge kuralı (adımlar numaralı).*

### Elle örnek

#### Örnek 1: ölçek ve kayma, dört nokta

*d̂* = (2, 4, 5, 9), GT ters derinlik *d* = (0,30; 0,55; 0,62; 1,10).

![Türetme kartı: Örnek 1: ölçek ve kayma, dört nokta](gorsel/k4-tur-08.png)

*Türetme kartı: Örnek 1: ölçek ve kayma, dört nokta (adımlar numaralı).*

#### Örnek 2: AbsRel ve *δ*₁, beş piksel

*z* = (1; 2; 4; 5; 10) m, tahmin *ẑ* = (1,1; 1,6; 4,0; 7,5; 9,0).

![Türetme kartı: Örnek 2: AbsRel ve δ₁, beş piksel](gorsel/k4-tur-09.png)

*Türetme kartı: Örnek 2: AbsRel ve δ₁, beş piksel (adımlar numaralı).*

#### Örnek 3: derinlik, mesafe ve yer düzlemi

Kamera: `f_x = f_y = 535,916`, *c* = (342,283; 235,571) (satranç kamerası).

![Türetme kartı: Örnek 3: derinlik, mesafe ve yer düzlemi](gorsel/k4-tur-10.png)

*Türetme kartı: Örnek 3: derinlik, mesafe ve yer düzlemi (adımlar numaralı).*

### Kod: sıfırdan ve doğrulama

Dosya: `asama-5/kod/0038_derinlik.py`. Çalıştırma (GPU kilidi ve bellek kapısıyla):

```
asama-5\.venv-gpu\Scripts\python.exe araclar\gpu_calistir.py asama-5\.venv-gpu\Scripts\python.exe -X utf8 asama-5\kod\0038_derinlik.py > asama-5\kod\cikti\0038_cikti.txt
```

**Ortam notu.** Depth Anything V2 Small, `transformers` içinde hazırdır (`depth-anything/Depth-Anything-V2-Small-hf`). Depth Anything 3 için PyPI'daki `depth-anything-3` 0.1.1 paketi, ortak ortamı bozmasın diye bağımlılıksız ve ayrı klasöre kuruldu; modeller HF'den (`depth-anything/DA3-SMALL`, `depth-anything/DA3METRIC-LARGE`):

```
asama-5\.venv-gpu\Scripts\python.exe -m pip install einops omegaconf addict
asama-5\.venv-gpu\Scripts\python.exe -m pip install depth-anything-3==0.1.1 --no-deps --target asama-5\kod\_0038_da3pkg
```

Paketin dışa aktarma modülleri (`moviepy`, `plyfile`, `open3d` gibi) bu derste kullanılmaz; kodun başındaki `_Bos` sınıfı bunları içe aktarma sırasında boş modülle karşılar. Model ağırlıkları ve ileri geçiş bu kısıttan etkilenmez. Önceki ders kodu: `umeyama` Ders 0032'den (`asama-4/kod/0032_vggt_yorunge.py`) içe aktarılır; `cv2.RQDecomp3x3` Ders 0014'teki gibi kullanılır.

**Fonksiyonlar.**

- `hizala`, `hizala_det`, `ssi_kayip`, `hizala_medmad`, `ssi_kayip_torch`: Matematik 2.
- `abs_rel`, `delta1`: Matematik 3. `lgm`, `artik`: Matematik 4.
- `tahta_gt`: solvePnP ile tahta düzleminden her piksel için GT derinlik ve mesafe (bozulma giderilmiş ışınlarla). `uc_hizalama`: ters derinlikte, derinlikte ve yalnız ölçek hizalaması.
- `zemin_derinligi`: Matematik 8. `isin_haritasi`, `dlt_homografi`, `rq`: Matematik 7.
- `DA2`, `da3_yukle`, `tum_kareleri`, `umeyama`: model sarmalayıcıları ve TUM verisi.

**Çekirdek kod.** Aşağıdaki bloklar dosyadan birebir alındı.

**1. Ölçek ve kayma: kapalı çözüm, kayıp, dayanıklı alternatif, torch.**

```
def hizala(dh, d, w=None):
    """min_{s,t} sum_i w_i (s dh_i + t - d_i)^2 kapalı çözümü (normal denklemler).

    s = kov(dh, d) / var(dh),  t = ort(d) - s ort(dh). w: geçerlilik maskesi ya da ağırlık."""
    dh = np.asarray(dh, float).ravel()
    d = np.asarray(d, float).ravel()
    w = np.ones_like(dh) if w is None else np.asarray(w, float).ravel()
    sw = w.sum()
    mx, my = (w * dh).sum() / sw, (w * d).sum() / sw
    vxx = (w * (dh - mx) ** 2).sum()
    vxy = (w * (dh - mx) * (d - my)).sum()
    s = vxy / vxx if vxx > 0 else np.nan
    return s, my - s * mx

def hizala_det(dh, d):
    """Aynı çözüm, normal denklemlerin determinantlı biçimi (elle örnek için)."""
    n = len(dh)
    sx, sy, sxx, sxy = dh.sum(), d.sum(), (dh * dh).sum(), (dh * d).sum()
    det = n * sxx - sx ** 2
    return (n * sxy - sx * sy) / det, (sxx * sy - sx * sxy) / det, (n, sx, sy, sxx, sxy, det)

def ssi_kayip(dh, d, w=None):
    """Ölçek ve kaymaya değişmez kayıp: hizalamadan sonra 1/(2M) sum r^2."""
    s, t = hizala(dh, d, w)
    r = s * np.ravel(dh) + t - np.ravel(d)
    w = np.ones_like(r) if w is None else np.ravel(w)
    return (w * r * r).sum() / (2 * w.sum())

def hizala_medmad(dh, d):
    """Dayanıklı hizalama: ortanca ve ortalama mutlak sapma ile normalleştir (MiDaS tarzı)."""
    dh, d = np.ravel(dh), np.ravel(d)
    md, mh = np.median(d), np.median(dh)
    s = np.abs(d - md).mean() / np.abs(dh - mh).mean()
    return s, md - s * mh

def ssi_kayip_torch(dh, d, kapali_grad=True):
    """torch sürümü: (s, t) hesabı grafın içinde (kapali_grad=True) ya da kopuk (False)."""
    mx, my = dh.mean(), d.mean()
    s = ((dh - mx) * (d - my)).sum() / ((dh - mx) ** 2).sum()
    t = my - s * mx
    if not kapali_grad:
        s, t = s.detach(), t.detach()
    return ((s * dh + t - d) ** 2).mean() / 2
```

```
=== 1. Ölçek ve kayma: kapalı çözüm ve doğrulama ===
ölçek belirsizliği: X ve lambda*X (lambda = 0.1, 2, 37) piksel farkı en çok 2.27e-13
elle örnek: dh = [2.0, 4.0, 5.0, 9.0], d = [0.3, 0.55, 0.62, 1.1]
  n = 4, sum dh = 20.0, sum d = 2.57, sum dh^2 = 126.0, sum dh*d = 15.80, det = 104.0
  s = 0.113462, t = 0.075192
  d_hiza = [0.3021, 0.529, 0.6425, 1.0963], artık = [0.0021, -0.021, 0.0225, -0.0037]
  L_ssi = 0.000120  (elle: 1/(2*4) * sum r^2 = 0.000120)
  merkezli biçim: s = 0.113462, t = 0.075192
lstsq ile fark: |ds| = 8.88e-16, |dt| = 1.22e-15   (s = 2.49948, t = 0.30143)
normal denklem artığı: sum r*dh = 2.06e-12, sum r = -4.96e-13
Hessian özdeğerleri = [994.99, 18976.01]; det = 1.8881e+07; N^2 var = 1.8881e+07
değişmezlik: L(dh) = 0.0012185889; L(7 dh - 3) = 0.0012185889; L(dh, 4d + 11)/16 = 0.0012185889
(s, t) çevresinde dört sapma kaybı artırıyor mu: True
dejenere: dh sabit -> s = nan  (var(dh) = 0: det = 0, çözüm tek değil)
autograd: tam gradyan ile (s,t) kopuk gradyan farkı 1.15e-17 (zarf teoremi); sonlu farktan fark 1.75e-12
ağır kuyruklu gürültü, 200 deneme (gerçek s = 2.5, t = 0.3): ortanca |hata| en küçük kareler (s 0.0115, t 0.0169); ortanca/MAD (s 0.0157, t 0.0347); en kötü |s hatası| 0.523 ve 0.396
maske = alt küme: |ds| = 8.88e-16, |dt| = 1.33e-15
```

Yorum. Kapalı çözüm lstsq ile 10⁻¹⁵ mertebesinde aynı; normal denklem artığı 10⁻¹² (5000 nokta toplamı). Hessian özdeğerleri pozitif ve det = *N*²var (1,8881e+07). Değişmezlik üç yazımda on basamak aynı. Zarf teoremi: gradyan farkı 10⁻¹⁷. Ağır kuyrukta ortanca/MAD tipik hatayı artırır (0,0157'ye karşı 0,0115), en kötü durumu azaltır (0,396'ya karşı 0,523).

**2. Hizalama uzayı (sentetik, *Z* ∼ *U*(0,5; *Z*ₘₐₓ)) ve AbsRel, *δ*₁.**

```
def abs_rel(z_hat, z):
    return float(np.mean(np.abs(z_hat - z) / z))

def delta1(z_hat, z, esik=1.25):
    return float(np.mean(np.maximum(z_hat / z, z / z_hat) < esik))
```

```
=== 2. Ters derinlik: hangi uzayda hizalanır ===
Z ~ U(0.5, 10) m: s, t = (1.8989, 0.0701); kaybolan nokta (s dh + t <= 0): 0.00%; Z tavanı 100 m
   ters derinlikte hizalama   AbsRel 0.0319  delta1 0.9994
   derinlikte hizalama (yanlış) AbsRel 0.4030  delta1 0.3650
   yalnız ölçek (t = 0)       AbsRel 0.6199  delta1 0.3698
Z ~ U(0.5, 80) m: s, t = (1.8956, 0.0700); kaybolan nokta (s dh + t <= 0): 0.93%; Z tavanı 100 m
   ters derinlikte hizalama   AbsRel 0.2207  delta1 0.6062
   derinlikte hizalama (yanlış) AbsRel 0.9251  delta1 0.2538
   yalnız ölçek (t = 0)       AbsRel 1.7160  delta1 0.0274
hata yayılımı: ters derinlikte sabit hata 0.01 1/m için göreli derinlik hatası Z * 0.01:
   Z =  0.5 m ->   0.5%
   Z =    1 m ->   1.0%
   Z =    2 m ->   2.0%
   Z =    5 m ->   5.0%
   Z =   10 m ->  10.0%
   Z =   50 m ->  50.0%
```

```
=== 3. Metrikler: AbsRel ve delta < 1.25 ===
z  = [1.0, 2.0, 4.0, 5.0, 10.0]; zh = [1.1, 1.6, 4.0, 7.5, 9.0]
|zh - z|/z = [0.1, 0.2, 0.0, 0.5, 0.1] -> AbsRel = 0.1800
max(zh/z, z/zh) = [1.1, 1.25, 1.0, 1.5, 1.1111] -> delta1 = 0.60
ölçek 2 kat yanlışsa (zh = 2 z): AbsRel = 1.00, delta1 = 0.00
ölçek 1.2 kat yanlışsa: AbsRel = 0.20, delta1 = 1.00; 1.3 kat: AbsRel = 0.30, delta1 = 0.00
AbsRel asimetrik: zh = 2z -> 1.00; zh = z/2 -> 0.50
```

Yorum. Ters derinlikte hizalama AbsRel 0,0319; derinlikte hizalama 0,4030; yalnız ölçek 0,6199 (*t* kayması yok). Uzakta (80 m) ters derinlikte tek-bölü-sıfır riski belirir: pikselin %0,93'ü kaybolur, AbsRel 0,2207'ye çıkar. Ters derinlikte sabit hata, derinlik hatasını *Z* ile büyütür (tablo).

**3. Gradyan eşleme ve sahte etiket temizleme.**

```
def lgm(R, K=4):
    """Çok ölçekli gradyan eşleme: sum_k mean(|dx R^k| + |dy R^k|); R hizalanmış artık, 2x2 ortalamayla küçülür."""
    top = 0.0
    for _ in range(K):
        top += np.abs(np.diff(R, axis=1)).mean() + np.abs(np.diff(R, axis=0)).mean()
        h, w = (R.shape[0] // 2) * 2, (R.shape[1] // 2) * 2
        R = R[:h, :w].reshape(h // 2, 2, w // 2, 2).mean((1, 3))
    return top

def artik(dh, d):
    s, t = hizala(dh, d)
    return s * dh + t - d
```

```
=== 4. Gradyan eşleme kaybı ve en büyük kayıp bölgeleri ===
  keskin + düşük frekans hata    L_ssi = 0.006779   L_gm = 0.14471   (1 ölçek: 0.01046)
  bulanık (Gauss, sigma = 2)     L_ssi = 0.006779   L_gm = 0.22731   (1 ölçek: 0.05336)
  sahte etiket (%6.4 kaba hata): gerçek (2.5, 0.3)
    hepsi        s, t = (2.5105, 0.4617)
    en büyük %10 atılır (tek tur) (2.5014, 0.3019); (dört tur) (2.4996, 0.3003)
    atılan piksellerin kaba hatalı olma oranı (son tur): 0.643
```

Yorum. Aynı `L_(ssi)` (0,006779) iken `L_(gm)` bulanıkta 0,22731, keskinde 0,14471; tek ölçekte fark 5 kat (0,05336'ya karşı 0,01046). En büyük %10'u atmak *t* hatasını 0,1617'den 0,0003'e indirir; atılanların yalnız %64,3'ü gerçek kaba hatadır.

**4. DPT şekilleri.** Kod bölüm 5 (`bolum5`): HF modelinin gövde, `reassemble_stage`, `neck` ve başlık çıkışlarına kanca takar; iki girdi boyutu dener.

```
=== 5. DPT başlığı: şekiller ve parametreler ===
DA V2 Small (HF): ViT-S/14, gömme 384, blok 12, çıkış blokları [3, 6, 9, 12], neck kanalları [48, 96, 192, 384], yeniden yapılandırma çarpanları [4, 2, 1, 0.5], birleştirme kanalı 64, başlık kanalı 32
parametre (milyon): gövde 22.057, neck (DPT) 2.701, başlık 0.028, toplam 24.785
girdi 518x518: belirteç ızgarası 37x37 = 1369 belirteç
   ViT çıkışları (4 blok): [(1, 1370, 384), (1, 1370, 384), (1, 1370, 384), (1, 1370, 384)]
   yeniden yapılandırma:   [(1, 48, 148, 148), (1, 96, 74, 74), (1, 192, 37, 37), (1, 384, 19, 19)]
   DPT birleştirme çıkışı: [(1, 64, 37, 37), (1, 64, 74, 74), (1, 64, 148, 148), (1, 64, 296, 296)]
   başlık: conv1 (1, 32, 296, 296) -> yukarı örnekleme x2 -> conv2 -> conv3 -> (1, 518, 518)
girdi 336x448: belirteç ızgarası 24x32 = 768 belirteç
   ViT çıkışları (4 blok): [(1, 769, 384), (1, 769, 384), (1, 769, 384), (1, 769, 384)]
   yeniden yapılandırma:   [(1, 48, 96, 128), (1, 96, 48, 64), (1, 192, 24, 32), (1, 384, 12, 16)]
   DPT birleştirme çıkışı: [(1, 64, 24, 32), (1, 64, 48, 64), (1, 64, 96, 128), (1, 64, 192, 256)]
   başlık: conv1 (1, 32, 192, 256) -> yukarı örnekleme x2 -> conv2 -> conv3 -> (1, 336, 448)
son etkinleştirme: ReLU -> çıktı negatif olamaz; min = 0.49
DA3 Small modülleri: ['backbone', 'head', 'cam_dec', 'cam_enc']
parametre (milyon): backbone 22.059, head 3.874, cam_dec 1.188, cam_enc 7.178, toplam 34.299
DA3 başlık: DualDPT (derinlik ve ışın dalları ortak yeniden yapılandırma, ayrı birleştirme)
```

Yorum. Şekiller Matematik 5. bölüm ve Şekil 3 ile birebir. 336×448 girdi 24×32 belirteç verir; son fusion haritası 192×256, başlık çıktısı 336×448.

**5. Satranç tahtası: bilinen uzaklıkla AbsRel (DA V2 Small).** Kamera ve bozulma `left_intrinsics.yml`'den; kare boyu 25 mm; GT: `solvePnP` ile tahta pozu, bölge 10×7 karelik desenin içi (9 piksel aşındırılmış), her piksel için bozulması giderilmiş ışının düzlemle kesişimi.

```
def tahta_gt(gri):
    """Satranç tahtası düzleminden her piksel için GT derinlik (Z) ve mesafe; bölge dışı NaN."""
    ok, c = cv2.findChessboardCorners(gri, (9, 6))
    c = cv2.cornerSubPix(gri, c, (11, 11), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-4))
    obj = np.array([[i, j, 0] for j in range(6) for i in range(9)], np.float64) * KARE
    _, rv, tv = cv2.solvePnP(obj, c, K_SA, DIST_SA)
    R, _ = cv2.Rodrigues(rv)
    t = tv.ravel()
    yeni, _ = cv2.projectPoints(obj, rv, tv, K_SA, DIST_SA)
    rms = float(np.sqrt(((yeni.reshape(-1, 2) - c.reshape(-1, 2)) ** 2).sum(1).mean()))
    kose = np.array([[-1, -1], [9, -1], [9, 6], [-1, 6]], float)    # 10x7 karelik desenin dış köşeleri
    kenar = []
    for a, b in zip(kose, np.roll(kose, -1, 0)):
        for u in np.linspace(0, 1, 40, endpoint=False):
            p = a + u * (b - a)
            kenar.append([p[0] * KARE, p[1] * KARE, 0.0])
    poly, _ = cv2.projectPoints(np.array(kenar), rv, tv, K_SA, DIST_SA)
    mask = np.zeros(gri.shape, np.uint8)
    cv2.fillPoly(mask, [np.round(poly.reshape(-1, 2)).astype(np.int32)], 1)
    mask = cv2.erode(mask, np.ones((9, 9), np.uint8)).astype(bool)
    vu = np.argwhere(mask)
    xn = cv2.undistortPoints(vu[:, ::-1].reshape(-1, 1, 2).astype(np.float64), K_SA, DIST_SA).reshape(-1, 2)
    ray = np.c_[xn, np.ones(len(xn))]
    n = R[:, 2]
    Z = (n @ t) / (ray @ n)
    Zh = np.full(gri.shape, np.nan)
    Mh = np.full(gri.shape, np.nan)
    Zh[mask] = Z
    Mh[mask] = Z * np.linalg.norm(ray, axis=1)
    return Zh, Mh, rms, t

def uc_hizalama(p, Z):
    """DA V2 çıktısı p (ters derinlik, ölçeksiz) ile GT Z: üç hizalama, AbsRel ve delta1."""
    d = 1.0 / Z
    s, t = hizala(p, d)
    Zs = np.minimum(1.0 / np.maximum(s * p + t, 1e-6), ZTAVAN)
    sz, tz = hizala(p, Z)
    Zz = np.clip(sz * p + tz, 1e-3, ZTAVAN)
    so = (p * d).sum() / (p * p).sum()
    Zo = np.minimum(1.0 / np.maximum(so * p, 1e-6), ZTAVAN)
    return (s, t), [(abs_rel(Zs, Z), delta1(Zs, Z)), (abs_rel(Zz, Z), delta1(Zz, Z)), (abs_rel(Zo, Z), delta1(Zo, Z))], Zs
```

```
=== 6. Satranç tahtası: bilinen uzaklıkla AbsRel (Depth Anything V2 Small) ===
13 görüntü; kare boyu 2.5 cm (left_intrinsics.yml); K ve bozulma aynı dosyadan; GT: solvePnP ile tahta düzlemi, bölge: 10x7 karelik desen
ad      piksel  Z aralığı (m)   PnP yeniden izdüşüm  corr(p,1/Z)   s        t       AbsRel  delta1
left01   74568  0.336-0.430        0.193 px             +0.998    0.3844  0.6726  0.0024  1.000
left02  115711  0.197-0.368        1.221 px             +0.994    0.7251  0.4357  0.0136  1.000
left03  130312  0.233-0.328        0.173 px             +0.992    0.4111  1.7466  0.0074  1.000
left04  119434  0.262-0.338        0.194 px             +0.988    0.5194  0.8994  0.0073  1.000
left05  136634  0.214-0.332        0.158 px             +0.991    0.4138  1.9146  0.0119  1.000
left06   75647  0.325-0.418        0.180 px             +0.997    0.4454  0.0027  0.0038  1.000
left07   59750  0.372-0.437        0.237 px             +0.995    0.2259  1.4537  0.0034  1.000
left08  113076  0.241-0.363        0.243 px             +0.995    0.4083  1.3002  0.0065  1.000
left09   94462  0.265-0.396        0.300 px             +0.995    0.5080  0.8212  0.0082  1.000
left11   94377  0.254-0.372        0.167 px             +0.995    0.4402  1.2511  0.0076  1.000
left12  125573  0.239-0.339        0.201 px             +0.999    0.3707  1.5667  0.0024  1.000
left13   83551  0.277-0.417        0.463 px             +0.998    0.4258  0.9380  0.0045  1.000
left14  104774  0.251-0.371        0.174 px             +0.994    0.4375  1.0557  0.0068  1.000
ortalama AbsRel: ters derinlikte hizalama 0.0066; derinlikte hizalama 0.0077; yalnız ölçek 0.0413
ortalama delta1: 1.000; 1.000; 0.991
ortak (s, t) = (0.4258, 1.0557) (13 görüntünün ortancası) hepsine uygulanırsa AbsRel 0.1342 (görüntü başına en kötü 0.2684)
s değişimi: en küçük 0.2259, en büyük 0.7251, değişim katsayısı 0.243
tahta bölgesinde hizalanmış derinliğin düzlemsellik artığı (düzleme dik rms): ortalama 1.64 mm, en büyük 2.35 mm
```

Yorum. Ters derinlikte hizalama, AbsRel 0,0066 (13 görüntü ortalaması), *δ*₁ 1,000. Derinlikte hizalama 0,0077, yalnız ölçek 0,0413. Ters derinlikle model çıktısı arasındaki korelasyon 0,988-0,999. Üç şeye dikkat: (1) Tahta 0,2-0,44 m aralığında, yani dar bir derinlik aralığı; *δ*₁ bu yüzden saturasyon yapar, bilgi taşıyan metrik AbsRel'dir. (2) Her görüntünün (*s*, *t*) değeri farklıdır (*s* 0,2259-0,7250, değişim katsayısı 0,243); 13 görüntünün ortanca (*s*, *t*) değeri hepsine uygulanınca AbsRel 0,1342'e çıkar. Hizalama görüntü başınadır. (3) Tahta bölgesinde hizalanmış derinliğin düzlemselliği: düzleme dik rms ortalama 1,64 mm; yani model düz bir tahtayı düz görüyor. GT kalitesi: PnP yeniden izdüşüm hatası 0,16-0,46 piksel (left02: 1,221 piksel, kalibrasyonun kendi dosyasında da en kötü görüntü).

**6. Metrik model ve bölge kuralı (DA3METRIC-LARGE).**

```
def zemin_derinligi(K, h, v):
    """Yatay bakan sabit kamera, yer düzlemi y = h (aşağı pozitif): v satırındaki yer noktası için Z = f_y h / (v - c_y)."""
    return K[1, 1] * h / (v - K[1, 2])
```

```
=== 7. Metrik model (DA3METRIC-LARGE), mesafe ve bölge kuralı ===
parametre (milyon): 334.2; kanonik odak f_c = 300 (DA3 makalesi §4.4); metrik Z = D_kanonik * f / 300
işlenen çözünürlük 504x378; odak 422.0 piksel (işlenen görüntüde)
ad      GT Z ort (m)  tahmin Z ort (m)  oran   AbsRel  delta1
left01     0.380          0.695         1.843  0.8294  0.000
left02     0.253          0.627         2.454  1.4186  0.000
left03     0.277          0.771         2.781  1.7770  0.000
left04     0.296          0.639         2.152  1.1477  0.000
left05     0.257          0.695         2.693  1.6567  0.000
left06     0.369          0.691         1.865  0.8637  0.000
left07     0.401          0.772         1.917  0.9143  0.000
left08     0.294          0.746         2.538  1.5223  0.000
left09     0.319          0.709         2.232  1.2088  0.000
left11     0.303          0.851         2.807  1.7913  0.000
left12     0.280          0.664         2.359  1.3418  0.000
left13     0.335          0.872         2.597  1.5819  0.000
left14     0.305          0.684         2.235  1.2322  0.000
ortalama AbsRel 1.3297, delta1 0.000, ortanca oran 2.359
derinlik (Z) ile mesafe (menzil) farkı: x_n = (u - cx)/f, y_n = (v - cy)/f; mesafe = Z * sqrt(1 + x_n^2 + y_n^2)
   piksel (342, 236): sqrt(1 + x^2 + y^2) = 1.0000
   piksel (100, 100): sqrt(1 + x^2 + y^2) = 1.1262
   piksel (  0,   0): sqrt(1 + x^2 + y^2) = 1.2654
   piksel (639, 479): sqrt(1 + x^2 + y^2) = 1.2300
bölge kuralı 'yakın bölge: mesafe < 0.311 m' (eşik = 13 GT mesafesinin ortancası): 13 görüntüden 7 karar GT ile aynı
   mesafe: GT [0.388, 0.259, 0.288, 0.304, 0.264, 0.392, 0.412, 0.302, 0.324, 0.311, 0.286, 0.34, 0.313]
   mesafe: tahmin [0.711, 0.642, 0.802, 0.653, 0.711, 0.725, 0.791, 0.765, 0.724, 0.874, 0.682, 0.887, 0.702]
ölçek çapası (bir görüntü dışarıda, kalan 12'nin ortanca oranı k): AbsRel 0.1420, delta1 0.793; bölge kuralı 7/13 doğru; k aralığı 1.84-2.81
yer düzlemi (kamera yüksekliği h = 3.0 m, yatay bakış): Z = f_y h / (v - c_y); v - c_y = 1 piksel hata -> göreli hata 1 / (v - c_y)
   v = 250: Z = 111.423 m, ters kontrol v = 250.000000, 1 piksel satır hatasında Z hatası 6.93%
   v = 300: Z =  24.954 m, ters kontrol v = 300.000000, 1 piksel satır hatasında Z hatası 1.55%
   v = 400: Z =   9.778 m, ters kontrol v = 400.000000, 1 piksel satır hatasında Z hatası 0.61%
   v = 479: Z =   6.605 m, ters kontrol v = 479.000000, 1 piksel satır hatasında Z hatası 0.41%
```

Yorum. Tahta 0,25-0,40 m'de iken model 0,63-0,87 m der (oran 1,84-2,81, AbsRel 1,3297, *δ*₁ 0). Model, ele tutulmuş yakın bir nesneyi bu uzaklıkta görmeye alışık değil; bunu eğitim dağılımı olarak yorumluyorum, doğrulamadım. Bilinen nesneyle ölçek çapası AbsRel'i 0,1420'ye indirir. Bölge kuralı 7/13; eşik medyanda ve mesafe farkları (0,26-0,41 m) model hatasının altında olduğundan şans düzeyidir.

**7. TUM fr1/xyz: V2 ve DA3, tek ve çok görünüm.** Sekiz kare `rgb.txt` boyunca eşit aralıkla; RGB, `K_TUM` ile bozulması giderilmiş; GT: Kinect derinliği (orta kırpma, 0,4-4,5 m). Poz GT'si `groundtruth.txt`; ATE Sim(3) hizalı (Ders 0032'nin `umeyama` fonksiyonu).

```
=== 8. TUM fr1/xyz: DA V2 ve DA3 (tek ve çok görünüm) ===
8 kare (rgb.txt boyunca eşit aralık); RGB K_TUM ile bozulması giderildi; GT: Kinect derinliği (5000 = 1 m), orta kırpma ve 0.4-4.5 m; en büyük rgb-derinlik zaman farkı 14.9 ms
geçerli GT piksel (kare başına): ortalama 156945; GT derinlik aralığı 0.65-3.72 m
DA V2 Small: görüntü başına hizalama (AbsRel / delta1)
   ters derinlikte hizalama  AbsRel 0.0340  delta1 0.992
   derinlikte hizalama       AbsRel 0.0710  delta1 0.966
   yalnız ölçek (t = 0)      AbsRel 0.4183  delta1 0.811
DA3 Small: tek görünüm 8 çağrı 1.60 s, çok görünüm 1 çağrı (8 görünüm) 0.34 s; tepe GPU belleği 1.70 GB
çok görünüm çıktısı: depth (8, 378, 504), extrinsics (8, 3, 4), intrinsics (8, 3, 3), is_metric {}
DA3 Small, derinlik uzayında hizalama (denk. 8) ve ortak ölçek (8 görünümün ortanca ölçeği):
   tek görünüm            ölçek+kayma AbsRel 0.0763 d1 0.962 | yalnız ölçek 0.0787 d1 0.934 | tek ortak ölçek 0.1483 d1 0.808
                          (aynı çıktı, ters derinlikte hizalama: AbsRel 0.0794 d1 0.968)
   çok görünüm (8 görünüm) ölçek+kayma AbsRel 0.0501 d1 0.980 | yalnız ölçek 0.1024 d1 0.957 | tek ortak ölçek 0.1007 d1 0.958
                          (aynı çıktı, ters derinlikte hizalama: AbsRel 0.1781 d1 0.937)
   görünümler arası ölçek s_i: tek görünüm değişim katsayısı 0.138; çok görünüm 0.045
   s_i (tek): [1.558, 1.032, 1.28, 1.306, 1.076, 1.289, 1.217, 1.013]
   s_i (çok): [1.214, 1.129, 1.107, 1.102, 1.076, 1.182, 1.173, 1.06]
poz: GT yolu uzunluğu 0.970 m; Sim(3) hizalı ATE rmse 2.12 cm; Umeyama ölçeği 1.094
göreli dönme (tüm 28 çift): açı hatası ortalama 3.24 derece, ortanca 3.23; GT dönme açısı ortalama 6.51, tahmin 4.13 derece
   dönme açısı büyüklüklerinin korelasyonu 0.781
odak: tahmin [698.5, 727.8, 701.4, 702.3, 694.1, 721.0, 693.3, 696.7] piksel; K_TUM fx = 517.3; bağıl hata ortalama 36.2%
```

Yorum. (a) V2 Small, ters derinlikte hizalı: AbsRel 0,0340, *δ*₁ 0,992; yanlış uzayda 0,0710; yalnız ölçek 0,4183. (b) DA3 Small (derinlik uzayında): tek görünüm 0,0763, çok görünüm 0,0501. Ters derinlikte hizalamak tek görünümde az kötüleştirir (0,0794'e karşı 0,0763) ama çok görünümde bozar (0,1781'e karşı 0,0501). Küçük modeller arası bu karşılaştırma iki farklı hizalama uzayını içerir; V2 Small ile DA3 Small'u aynı sayıyla sıralamak için daha çok kare gerekir (8 kare, tek dizi). (c) Ölçek tutarlılığı: görünüm başına en uygun ölçek *s*ᵢ'nin değişim katsayısı tek görünümde 0,138, çok görünümde 0,045. Tek ortak ölçekle AbsRel tek görünümde 0,1483, çok görünümde 0,1007. (d) Poz: ATE 2,12 cm (yol 0,970 m); göreli dönme hatası ortalama 3,24 derece, ama tahmin edilen dönme açısı GT'den küçük (4,13'e karşı 6,51 derece, korelasyon 0,781). (e) Odak: tahmin 693-728 piksel, gerçek 517,3: %36,2 hata. DA3 Small kendi odak tahminine güvenilmemeli. Bu ders poz karşılaştırmasında TUM GT çerçevesinin kamera optik çerçevesi olduğunu varsayar; dönme hatasının bir kısmı bu varsayımdan gelebilir.

**8. Işın gösterimi, DLT, RQ ve DA3 çıktısında tutarlılık.**

```
def isin_haritasi(K, R_cw, h, w):
    """d = R K^-1 p (normalleştirilmemiş): (h, w, 3). R_cw: kameradan dünyaya dönme."""
    v, u = np.mgrid[0:h, 0:w]
    p = np.stack([u + 0.5, v + 0.5, np.ones_like(u)], -1).astype(np.float64)
    return p @ (R_cw @ np.linalg.inv(K)).T

def dlt_homografi(p, d):
    """d_i ~ H p_i (paralel): her çift için d x (H p) = 0'ın iki bağımsız satırı; SVD ile H.
    Piksel koordinatları önce ortalaması 0, ölçeği 1 olacak biçimde normalleştirilir (Hartley)."""
    mu = p[:, :2].mean(0)
    sc = np.sqrt(((p[:, :2] - mu) ** 2).sum(1).mean() / 2)
    T = np.array([[1 / sc, 0, -mu[0] / sc], [0, 1 / sc, -mu[1] / sc], [0, 0, 1.0]])
    pn = p @ T.T
    A = []
    for (x, y, _), (a, b, c) in zip(pn, d):
        A.append([0, 0, 0, -c * x, -c * y, -c, b * x, b * y, b])
        A.append([c * x, c * y, c, 0, 0, 0, -a * x, -a * y, -a])
    _, _, vt = np.linalg.svd(np.array(A))
    return vt[-1].reshape(3, 3) @ T

def rq(M):
    """M = K R (K üst üçgen, köşegeni pozitif, K[2,2] = 1; R dönme). OpenCV RQDecomp3x3 (Ders 0014 gibi)."""
    K, R = cv2.RQDecomp3x3(M)[1:3]
    S = np.diag(np.sign(np.diag(K)))
    K, R = K @ S, S @ R
    if np.linalg.det(R) < 0:
        K, R = -K, -R
    return K / K[2, 2], R
```

```
=== 9. Işın gösterimi: P = t + D d ===
P = t + D d ile kurulan 307200 noktanın kameraya izdüşümü piksel merkezine döner: en büyük fark 2.77e-13 px
ışın yönü normalleştirilmedi: |d| aralığı 1.0000-1.2755; R^T d'nin z bileşeni 1 olduğundan D, kamera Z'sine eşit çıkar
   kamera Z'si ile D farkı: 1.78e-15
DLT + RQ: K geri kazanma fark 1.31e-12; dönme farkı 1.50e-15
ışına 1e-3 gürültü: fx 520.03 (gerçek 520), fy 514.97 (515), dönme açısı hatası 0.0029 derece
DA3 Small çok görünüm: görünüm i -> i+1 yeniden izdüşüm: kareye düşen oran 0.806; derinlik tutarsızlığı |z_i->j - D_j| / D_j ortanca 1.66%
```

Yorum. *P* = *t* + *Dd* kurulumu izdüşümle 10⁻¹³ pikselde kapanır; DLT ve RQ ışın haritasından *K* ve *R*'yi 10⁻¹² farkla geri verir; 10⁻³ gürültüde odak %0,01'den az sapar. Gerçek DA3 çıktısında: görünüm *i* derinliğiyle noktaları *i* + 1'e izdüşürünce piksellerin %80,6'si karede kalır ve ortanca derinlik tutarsızlığı %1,66'dır.

**9. Şekiller.**

```
=== 10. Şekiller ===
yazıldı: kod/cikti/0038_tahta.png, kod/cikti/0038_tum.png

tepe GPU belleği: 1.70 GB
```

![Satranç tahtası: görüntü, DA V2 ters derinlik, GT derinlik, hizalanmış tahmin, göreli hata](gorsel/k4-sek-05.png)

Şekil 5. Satranç tahtası görüntüleri (left01, left08): V2 çıktısı, PnP düzleminden GT derinlik, (*s*, *t*) ile hizalanmış tahmin ve göreli hata (renk ölçeği ±%5). Hata dağılımı tahtanın uzak ve yakın kenarında toplanır.

![TUM karesi: GT, V2 ve DA3 hizalanmış derinlik, saçılım grafikleri, kamera yörüngesi](gorsel/k4-sek-06.png)

Şekil 6. TUM karesi 3: Kinect GT, V2 (ters derinlikte hizalı) ve DA3 Small çok görünüm (derinlik uzayında hizalı); alt sıra: GT ile saçılım ve Sim(3) hizalı kamera merkezleri. Uzak yüzeylerde (2 m ötesi) iki modelin de ölçek sapması var.

### Sık yapılan hatalar

**Hata 1: Göreli derinliği metre sanmak ya da ortak ölçekle hizalamak.** Belirti: iki görüntü arasında tutarsız mesafe; "model 2,1 m dedi" ama GT 0,6 m. Neden: model çıktısı yalnız ölçek ve kaymaya kadar doğrudur. Ölçüm: tahtada her görüntü için (*s*, *t*) ile AbsRel 0,0066; yalnız ölçek 0,0413; 13 görüntünün ortak (*s*, *t*) değeri 0,1342; *s* değişim katsayısı 0,243. Düzeltme: her görüntüde en az iki GT'li piksel ya da bilinen bir nesne ile hizala; yoksa mesafe verme.

**Hata 2: Yanlış uzayda hizalamak.** Belirti: aynı çıktıda AbsRel iki kat kötü; yakın bölge iyi, uzak bölge çökmüş. Neden: V2 ters derinlik verir; DA3 derinlik verir. Hizalama modelin ürettiği uzayda olmalıdır. Ölçüm: V2, TUM: ters derinlikte 0,0340; derinlikte 0,0710; sentetik 0,0319'a karşı 0,4030. DA3 çok görünüm: derinlikte 0,0501; ters derinlikte 0,1781. Düzeltme: hangi uzayı döndürdüğünü model kartından ve makaleden oku (V2 §5.2: ters derinlik; DA3 §4.1: derinlik), hizalamayı orada yap.

**Hata 3: Ters derinliği sıfıra yakın bölgede ters çevirmek.** Belirti: gökyüzünde ya da çok uzakta sonsuz ya da negatif derinlik; AbsRel patlar. Neden: *Ẑ* = 1/(*sd̂* + *t*) ve *sd̂* + *t* ≤ 0 olabilir. Ölçüm: *Z* 80 m'ye dek örneklenince piksellerin %0,93'ü *sd̂* + *t* ≤ 0; *t* = 0 zorlanınca AbsRel 1,7160. Düzeltme: derinliğe tavan koy (bu derste 100 m), gökyüzü maskesi kullan ve metrikte geçerlilik maskesini yaz.

**Hata 4: Metrik modelin ölçeğine yakın mesafede güvenmek.** Belirti: bölge kuralı yanlış alarm ya da kaçırma üretir. Ölçüm: DA3 metrik modeli 0,25-0,40 m'deki tahtayı 0,63-0,87 m görür (AbsRel 1,3297, *δ*₁ 0); bölge kuralı 13'ün 7'si (şans); ölçek çapası AbsRel'i 0,1420'ye indirir, *k* 1,84-2,81. Düzeltme: sahnede boyutu bilinen nesne ya da yer düzlemi ile kalibre et; kendi sahnende doğrulama kümesi kur.

**Hata 5: Z-derinliği mesafe sanmak.** Belirti: görüntü kenarında nesneler gerçekte olduğundan yakın sayılır. Neden: mesafe = *Z*√(1 + *x*ₙ² + *y*ₙ²). Ölçüm: çarpan merkezde 1,0000, (100, 100)'de 1,1262, köşede 1,2654. Düzeltme: bölge kuralını mesafe ya da yer düzlemi koordinatı üzerinden yaz; *Z* eşiği ancak merkez bandında yaklaşık doğrudur.

**Hata 6: Modelin kendi odak ve poz tahminine güvenmek.** Belirti: nokta bulutu ölçeği ya da eksen eğimi tutarsız. Ölçüm: DA3 Small çok görünüm odak tahmini 693,3-727,8 piksel; gerçek 517,3 (%36,2 hata). Poz: ATE 2,12 cm, ama dönme açısı 4,13 derece (GT 6,51). Düzeltme: iç parametre biliniyorsa kameraya ver (DA3 buna izin verir: kamera belirteci) ya da kalibrasyondaki *K*'yı kullan (Ders 0013).

**Hata 7: Dar derinlik aralığında δ₁'e bakmak.** Belirti: *δ*₁ = 1,000, "mükemmel" görünür. Neden: oran eşiği 1,25; tahtada derinlik 0,2-0,44 m, hizalanmış tahmin zaten bu aralıkta. Ölçüm: tahta *δ*₁ 1,000 iken göreli hata hâlâ yüzde 0,2-1,4 arası. Düzeltme: geniş derinlik aralıklı GT (TUM: 0,65-3,72 m) ya da AbsRel kullan.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** *d̂* = (1, 3) ve GT ters derinlik *d* = (0,5; 0,9) için ölçek ve kaymaya değişmez hizalama (*s*, *t*) nedir?

a) *s* = 0,2, *t* = 0,3

b) *s* = 0,3, *t* = 0,2

c) *s* = 0,4, *t* = 0,1

d) *s* = 0,2, *t* = 0: kayma yok

**Soru 2.** Depth Anything V2 çıktısını GT derinlikle AbsRel için hizalarken en doğru yol hangisidir?

a) *Z* ≈ *s* *d̂* + *t* en küçük kareleri ile, doğrudan derinlikte

b) Yalnız ölçek: *Z* ≈ *s* *d̂*

c) 1/*Z* ≈ *s* *d̂* + *t* en küçük kareleri ile, sonra *Ẑ* = 1/(*sd̂* + *t*)

d) Hizalamaya gerek yok: V2 metrik derinlik verir

**Soru 3.** Bir model her pikseli gerçeğin 1,3 katı tahmin ediyor (*ẑ* = 1,3 *z*). AbsRel ve *δ*₁ nedir?

a) AbsRel 0,23; *δ*₁ = 1

b) AbsRel 0,30; *δ*₁ = 0

c) AbsRel 0,30; *δ*₁ = 1

d) AbsRel 1,30; *δ*₁ = 0

**Soru 4.** DA3 metrik modelinin kanonik çıktısı `D_c = 2,0` ve kameranın odak uzunluğu *f* = 600 piksel. Kanonik odak `f_c = 300`. Metrik derinlik kaçtır?

a) 1,0 m

b) 2,0 m

c) 2,5 m

d) 4,0 m

**Soru 5.** Bir pikselin normalleştirilmiş koordinatları *x*ₙ = 0,3, *y*ₙ = 0,4 ve Z-derinliği 5 m. Kameraya Öklid mesafesi (menzil) nedir?

a) 5,00 m

b) 5,25 m

c) 5,59 m

d) 6,50 m

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

### Kendin yap

1. **Hizalama ve kayıp.** *d̂* = (1, 2, 4), *d* = (0,50; 0,80; 1,30). *s*, *t*, artıklar ve `L_(ssi)` kaçtır? *d̂*′ = 3*d̂* − 2 için (*s*′, *t*′) kaçtır?

**Cevap:**

*n* = 3, Σ *d̂* = 7, Σ *d* = 2,6, Σ *d̂*² = 21, Σ *d̂d* = 0,5 + 1,6 + 5,2 = 7,3, Δ = 63 − 49 = 14. *s* = (21,9 − 18,2)/14 = 0,264286; *t* = (54,6 − 51,1)/14 = 0,25. Hizalanmış: (0,5143; 0,7786; 1,3071); artık (0,0143; −0,0214; 0,0071); `L = (0,000204 + 0,000459 + 0,000051)/6 = 0,000119`. *d̂*′ = 3*d̂* − 2 için *a* = 3, *b* = −2: *s*′ = *s*/3 = 0,088095, *t*′ = *t* − *sb*/*a* = 0,25 + 0,264286·2/3 = 0,426190.

```
import numpy as np
dh = np.array([1.0, 2.0, 4.0]); d = np.array([0.50, 0.80, 1.30])
s, t = np.polyfit(dh, d, 1)
r = s * dh + t - d
print(round(s, 6), round(t, 6), np.round(r, 4), round((r ** 2).sum() / 6, 6))   # 0.264286 0.25 [ 0.0143 -0.0214  0.0071] 0.000119
s2, t2 = np.polyfit(3 * dh - 2, d, 1)
print(round(s2, 6), round(t2, 6))   # 0.088095 0.42619
```

1. **Metrik derinlik ve mesafe.** Odak 450 piksel, *c* = (320, 240), DA3 metrik kanonik çıktısı `D_c = 1,8` (kanonik odak 300). Piksel (545, 240) için metrik derinlik ve mesafe kaçtır?

**Cevap:**

*Z* = 1,8×450/300 = 2,70 m. *x*ₙ = (545 − 320)/450 = 0,5, *y*ₙ = 0. Mesafe = 2,70√(1 + 0,25) = 2,70×1,1180 = 3,019 m. Aynı pikselin derinliği 2,70 m, mesafesi 3,02 m: "3 m içinde" kuralı Z ile "yakın", mesafe ile "uzak" verir.

```
import math
Z = 1.8 * 450 / 300
xn = (545 - 320) / 450
print(round(Z, 3), round(Z * math.sqrt(1 + xn ** 2), 3))   # 2.7 3.019
```

1. **Işın ve nokta.** *R* = *I*, *t* = (1, 0, 0), *K* = diag(500, 500, 1) (ana nokta (0, 0)), piksel *p* = (100, −50, 1), *D* = 2. *d*, *P* kaçtır? *P*'yi kameraya geri izdüşür.

**Cevap:**

*d* = *RK*⁻¹*p* = (0,2; −0,1; 1). *P* = *t* + *Dd* = (1 + 0,4; −0,2; 2) = (1,4; −0,2; 2). Geri izdüşüm: *P* − *t* = (0,4; −0,2; 2); *K*(*P* − *t*)/*Z* = (500·0,4/2, 500·(−0,2)/2) = (100, −50). Piksel geri gelir.

```
import numpy as np
K = np.diag([500.0, 500.0, 1.0]); t = np.array([1.0, 0.0, 0.0]); p = np.array([100.0, -50.0, 1.0])
d = np.linalg.inv(K) @ p
P = t + 2.0 * d
q = K @ (P - t); print(d, P, q[:2] / q[2])   # [ 0.2 -0.1  1. ] [ 1.4 -0.2  2. ] [ 100.  -50.]
```

## Konu 5: Veri etiketleme ve aktif öğrenme

### Önce hatırla

Ön koşul: [Aşama 2, Ders 0010](../../asama-2/lessons/0010-siniflandirma-metrikleri.html) (sınıflandırma metrikleri), [Ders 0011](../../asama-2/lessons/0011-veri-sizintisi-dogru-bolme.html) (veri sızıntısı) ve [Ders 0014](0014-tespit-degerlendirme-iou-nms-map.html) (IoU). Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 ([Ders 0010](../../asama-2/lessons/0010-siniflandirma-metrikleri.html)): TP, FP, FN cinsinden duyarlık, duyarma ve F1 nedir? Neden doğruluk (accuracy) dengesiz veride yanıltır?

**Soru 2.** Soru 2 ([Ders 0011](../../asama-2/lessons/0011-veri-sizintisi-dogru-bolme.html)): Test kümesi neden eğitim kümesinin seçimine hiç karışmamalıdır? Aktif öğrenmede bu kural nasıl çiğnenir?

**Soru 3.** Soru 3 ([Ders 0014](0014-tespit-degerlendirme-iou-nms-map.html)): İki kutunun IoU'su nedir? Aynı boyutlu iki kutu yatayda *s* kadar kayarsa IoU kaç olur?

### Neden gerekli

- **Etiket, modelin tavanıdır.** Model etiketten öğrenir; etiket gürültüsü ve tutarsız kılavuz, mimari değişikliğinden fazla doğruluk kaybettirir. Önceki derslerdeki bütün ölçümler (mAP, AUROC, AbsRel) etiketi "gerçek" kabul etti. Bu ders o varsayımı ölçer.
- **Etiket pahalıdır, veri ucuzdur.** Saniyede 10 kare kayıt günde 864000 kare eder; etiketlenebilen birkaç yüz ya da birkaç bindir. Hangi kareyi etiketleyeceğin, kaç kare etiketleyeceğin kadar önemlidir.
- **Eleme ve seçim aynı iştir.** Art arda benzer kareleri elemek ile etiketlenecek kareleri seçmek aynı geometrik problemdir: öznitelik uzayında örneği kapsamak. PatchCore ([Ders 0040](0040-anomali-tespiti-patchcore.html)) aynı algoritmayı hafıza bankasını küçültmek için kullanır.
- **Model etiket üretir, insan düzeltir.** Açık sözlüklü tespit ([Ders 0023](0023-acik-sozluk-tespit.html)) ve SAM ailesi ([Ders 0027](0027-sam-ailesi.html)) ön etiket basar; etiketleme, sıfırdan çizimden düzeltmeye döner. Düzeltmenin ne zaman ucuz olduğunu hesaplayacağız.
- **Etiket hatası eğitim döngüsünde bulunur.** Eğitilmiş modelin en yüksek kayıplı örnekleri, etiket hatası adayıdır. Üretimde güvenli öğrenmeyle tarama Aşama 8, Ders 0030'da.

### Sezgi

**Etiket şeması ve kılavuz.** Şema, sınıfların listesi ve her sınıfın tanımıdır. Sınıflar ayrık ve kapsayıcı olmalıdır: her nesne tam bir sınıfa girer; girmeyenler için açık bir "diğer" ya da "yoksay" bölgesi bulunur. Kılavuz, kenar durumlarının kararını yazılı hâle getirir. Aşağıdaki maddeler örnek şablondur; sayıları projeye göre sen belirlersin ve kılavuza yazarsın:

- *Kesik nesne* (görüntü kenarında): görünen kısmı çerçevele; kutu görüntü sınırında kesilir.
- *Örtülü nesne*: yalnız görünen bölgeyi mi, örtülen kısmı da tahminle mi çerçeveleyeceğini seç ve her yerde aynı uygula. İkisi karışırsa aynı nesne için iki etiketleyicinin IoU'su düşer.
- *Küçük nesne*: en küçük etiketlenecek alanı (piksel) belirle; altındakiler "yoksay" bölgesine gider.
- *Kalabalık*: tek tek ayrılamayan grup için tek "kalabalık" kutusu ve değerlendirmede yoksayma bayrağı.
- *Belirsiz nesne*: etiketleyici kararsızsa "belirsiz" bayrağı ver; bu örnekler uzman incelemesine gider.

Her kuralın yanına bir örnek görüntü eklenir. Etiketleyiciler arası uyum, kılavuzun ne kadar açık olduğunu ölçer (Matematik 1 ve 2): uyum düşükse sorun etiketleyicide değil, kılavuzdadır.

**Araçlar.** CVAT ve Label Studio, kutu, çokgen ve iz etiketlemeyi tarayıcıdan yaptıran, ön etiket yükleyen ve dışa aktaran etiketleme araçlarıdır; ikisi de model çıktısını "öneri" olarak içe alıp insanın düzeltmesine izin verir. Bu makinede kurulmadı ve çalıştırılmadı; derste anlatılan akış, kodla benzetimle ölçüldü. *İz etiketleme*: videoda nesne her karede çizilmez; iki anahtar kare arasında kutu doğrusal enterpole edilir, sapan kareler düzeltilir (Matematik 9).

**Model destekli ön etiketleme.** Grounding DINO metin istemiyle kutu üretir; SAM 2 ya da SAM 3 kutudan maske çıkarır ve videoda izler. Hat: model ön etiket basar, insan siler, ekler, kutuyu oynatır. Kazanç ya da kayıp, güven eşiğine bağlıdır: eşik düşükse çok yanlış kutu silinir, eşik yüksekse çok nesne elle eklenir. Matematik 3 eşiği maliyetten çıkarır; kod bölüm 3 RT-DETR ile ölçer. Risk: etiketleyici model çıktısını denetlemeden kabul edebilir (otomasyon yanlılığı). Bu derste ölçülmedi; çözüm, etiket kalitesini rastgele bir alt kümede bağımsız ikinci etiketleyiciyle ölçmektir.

**Aktif öğrenme.** Etiketsiz bir havuz, küçük bir etiketli küme ve bir model vardır. Her turda model havuzdaki örnekleri puanlar, bir strateji *q* örnek seçer, insan etiketler, model yeniden eğitilir. Şekil 1 döngüyü gösterir. Strateji iki aile: *belirsizlik* (model en az emin olduğu örneği seçer) ve *çeşitlilik* (seçilenler öznitelik uzayında havuzu kapsar). Birincisi karar sınırını, ikincisi dağılımı öğrenir. Biri tek başına yetmeyebilir; sonuçlar bunu gösterecek.

![Aktif öğrenme döngüsü: havuz, model, seçim, insan etiketi, etiketli küme, yeniden eğitim; ayrı bir rastgele test kümesi](gorsel/k5-sek-01.png)

*Şekil 1. Havuz tabanlı aktif öğrenme döngüsü. Kutular bu dersin kodundaki bileşenleri gösterir (`sec_strateji`, `dongu`).*

**Çeşitlilik: açgözlü k-merkez.** Hedef, her havuz noktasının seçilmiş bir noktaya en çok *r* uzakta olduğu en küçük *r*'yi bulmaktır (en büyük "boşluğu" küçültmek). Açgözlü kural: şu an seçilene en uzak noktayı al. Şekil 2 altı noktalı tek boyutlu örneği gösterir: ilk seçim 0, sonra 10 (r = 10), sonra 6 (r = 4), sonunda r = 2. En iyi çözüm yarıçap 1 verir; açgözlü çözüm tam 2 kat: 2-yaklaşıklık sınırı bu örnekte sıkıdır.

![Tek boyutta altı nokta; açgözlü k-merkez seçimleri 0, 10, 6 ve yarıçapın 10, 4, 2 olarak küçülmesi](gorsel/k5-sek-02.png)

*Şekil 2. Açgözlü k-merkez adımları (elle örnek 4; kod bölüm 6 yarıçap geçmişini 10, 4, 2 verir). Her adımda seçilmemiş noktaların seçilmişlere uzaklığının en büyüğü yarıçaptır; adım sonunda küçülür.*

**Sonuç şekli.** Şekil 3 kodun ölçtüğü etiket-doğruluk eğrisidir. Marj ve marj + k-merkez rastgeleden yukarıdadır; yalnız k-merkez aşağıdadır. Ayrıntı ve nedenleri Kod ve Ölçüm yorumunda.

![CIFAR-10 havuzunda etiket sayısına göre test doğruluğu: rastgele, marj, entropi, k-merkez, marj artı k-merkez](gorsel/k5-sek-03.png)

*Şekil 3. Kod bölüm 8'in ortalama eğrileri (dondurulmuş resnet18 öznitelikleri + doğrusal baş; başlangıç 100 rastgele etiket). 1000 etikette: marj 0,7911; marj + k-merkez 0,7897; rastgele 0,7803; entropi 0,7768; k-merkez 0,7626. En düşük güven (0,7850) çizilmedi. 1000 etikette tohumlar arası std 0,003-0,010.*

### Matematik: adım adım

**Gösterim.** *C*: sınıf sayısı; *N*: havuz boyutu; *n*: etiketli örnek sayısı; *q*: bir turda etiketlenecek örnek sayısı; `p = (p_1, …, p_C)`: modelin softmax çıktısı (`Σ_c p_c = 1`); *p*₍₁₎ ≥ *p*₍₂₎: en büyük iki olasılık; `L`: etiketli küme, `U`: etiketsiz havuz; *d*(*x*, *y*) = ‖*x* − *y*‖₂: öznitelik uzayında uzaklık; `ℓ_i = −ln p_(y_i) (x_i)`: örnek başına kayıp. Logaritma doğal (ln); bit için log₂ açıkça yazılır.

#### 1. Etiketleyiciler arası uyum: Cohen kappa

![Türetme kartı: 1. Etiketleyiciler arası uyum: Cohen kappa](gorsel/k5-tur-01.png)

*Türetme kartı: Etiketleyiciler arası uyum: Cohen kappa (adımlar numaralı).*

#### 2. Kutu uyumu, kayma formülü ve uzlaşma

![Türetme kartı: 2. Kutu uyumu, kayma formülü ve uzlaşma](gorsel/k5-tur-02.png)

*Türetme kartı: Kutu uyumu, kayma formülü ve uzlaşma (adımlar numaralı).*

#### 3. Model destekli ön etiketleme: güven eşiği

![Türetme kartı: 3. Model destekli ön etiketleme: güven eşiği](gorsel/k5-tur-03.png)

*Türetme kartı: Model destekli ön etiketleme: güven eşiği (adımlar numaralı).*

#### 4. Belirsizlik ölçütleri (PML1 §19.4)

![Türetme kartı: 4. Belirsizlik ölçütleri (PML1 §19.4)](gorsel/k5-tur-04.png)

*Türetme kartı: Belirsizlik ölçütleri (PML1 §19.4) (adımlar numaralı).*

#### 5. Tespitte kutu belirsizliğini görüntü skoruna toplama

![Türetme kartı: 5. Tespitte kutu belirsizliğini görüntü skoruna toplama](gorsel/k5-tur-05.png)

*Türetme kartı: Tespitte kutu belirsizliğini görüntü skoruna toplama (adımlar numaralı).*

#### 6. Çeşitlilik: açgözlü k-merkez (PatchCore §3.2, denk. (5))

![Türetme kartı: 6. Çeşitlilik: açgözlü k-merkez (PatchCore §3.2, denk. (5))](gorsel/k5-tur-06.png)

*Türetme kartı: Çeşitlilik: açgözlü k-merkez (PatchCore §3.2, denk. (5)) (adımlar numaralı).*

#### 7. Aktif öğrenme: bütçe, soğuk başlangıç ve değerlendirme

![Türetme kartı: 7. Aktif öğrenme: bütçe, soğuk başlangıç ve değerlendirme](gorsel/k5-tur-07.png)

*Türetme kartı: Aktif öğrenme: bütçe, soğuk başlangıç ve değerlendirme (adımlar numaralı).*

#### 8. Etiket hatasını yüksek kayıpla bulma

![Türetme kartı: 8. Etiket hatasını yüksek kayıpla bulma](gorsel/k5-tur-08.png)

*Türetme kartı: Etiket hatasını yüksek kayıpla bulma (adımlar numaralı).*

#### 9. Video: iz etiketleme ve benzer kare eleme

![Türetme kartı: 9. Video: iz etiketleme ve benzer kare eleme](gorsel/k5-tur-09.png)

*Türetme kartı: Video: iz etiketleme ve benzer kare eleme (adımlar numaralı).*

### Elle örnek

Dört örnek, her ara sayı. Kod bölüm numaraları parantezde.

**Örnek 1: kappa (bölüm 1).** 100 kutu; "kusurlu" ya da "normal". A 15 kutuya "kusurlu" dedi, B 15 kutuya; ikisi birden 10'una.

![Türetme kartı: ](gorsel/k5-tur-10.png)

*Türetme kartı:  (adımlar numaralı).*

**Örnek 2: IoU (bölüm 2).** A = (10, 10, 110, 70), B = (20, 15, 120, 75).

![Türetme kartı: ](gorsel/k5-tur-11.png)

*Türetme kartı:  (adımlar numaralı).*

**Örnek 3: entropi, marj, en düşük güven (bölüm 4).** A = (0,5; 0,25; 0,25), B = (0,45; 0,45; 0,10).

![Türetme kartı: ](gorsel/k5-tur-12.png)

*Türetme kartı:  (adımlar numaralı).*

**Örnek 4: açgözlü k-merkez (bölüm 6).** Noktalar {0, 1, 2, 6, 7, 10}, *k* = 3, ilk seçim 0.

![Türetme kartı: ](gorsel/k5-tur-13.png)

*Türetme kartı:  (adımlar numaralı).*

### Kod: sıfırdan ve ölçüm

Dosya: `asama-5/kod/0039_etiketleme_aktif_ogrenme.py`. Çalıştırma (GPU kilidi ve bellek kapısıyla):

```
asama-5\.venv-gpu\Scripts\python.exe araclar\gpu_calistir.py asama-5\.venv-gpu\Scripts\python.exe -X utf8 asama-5\kod\0039_etiketleme_aktif_ogrenme.py > asama-5\kod\cikti\0039_cikti.txt
```

**Ortam.** torch 2.15.0 (cu132), timm 1.0.31, transformers 5.24.1, scikit-learn, SciPy. Öznitelik: `timm` `resnet18.a1_in1k` (ImageNet, dondurulmuş, *d* = 512); CIFAR görüntüleri 32 → 128 piksele bilineer büyütülür. Baş: L2'li softmax regresyonu (LBFGS, *λ* = 10⁻²); her tur sıfırdan eğitilir. Bir ağın uçtan uca ince ayarı değildir: eğri, öznitelik uzayında seçimin etkisini ölçer; tam ince ayarda farklar değişebilir. Havuz: CIFAR-10 eğitim kümesinden 10000 görüntü (tohum 0); test: resmî 10000 test görüntüsü. Süre 264,9 s, tepe GPU belleği 1,22 GB. CIFAR okuma kodu kısa olduğundan yeniden yazıldı (Ders 0017 betiği içe aktarılabilir bir modül değil).

**Fonksiyonlar.**

- `cohen_kappa`, `iou_xyxy`, `iou_kayma`, `jitter`: Matematik 1 ve 2.
- `esle`: ön etiket eşlemesi (TP, FP, FN, IoU'lar): Matematik 3 ve 5.
- `en_dusuk_guven`, `marj`, `entropi`, `bern_h`: Matematik 4 ve 5.
- `k_merkez`, `yaricap`: Matematik 6. `ardisik_ele`: Matematik 9.
- `egit_bas`, `olasilik`, `sec_strateji`, `dongu`: Matematik 7. `gurultu`, `auroc`: Matematik 8.

Aşağıdaki bloklar dosyadan birebir alındı; çıktılar `0039_cikti.txt`'ten.

**1. Kappa.**

```
def cohen_kappa(a, b, C=None):
    """a, b: tamsayı etiket dizileri. kappa = (po - pe) / (1 - pe)."""
    a = np.asarray(a); b = np.asarray(b)
    C = C or int(max(a.max(), b.max())) + 1
    M = np.zeros((C, C))
    np.add.at(M, (a, b), 1)
    n = M.sum()
    po = np.trace(M) / n
    pe = (M.sum(1) * M.sum(0)).sum() / n ** 2
    return (po - pe) / (1 - pe), po, pe, M
```

```
=== 1. Etiketleyiciler arası uyum: Cohen kappa ===
elle örnek 1: tablo [[TT, TN],[NT, NN]] = 10 5 5 80
  po = 0.9000, pA(kusurlu) = 0.15, pB(kusurlu) = 0.15, pe = 0.7450, kappa = 0.6078
elle örnek 2 (kappa paradoksu): ortak kusurlu 0, tek taraflı 5 + 5, NN 90: po = 0.9000, pe = 0.9050, kappa = -0.0526
sklearn.cohen_kappa_score ile 200 rastgele durumda en büyük fark: 2.22e-16
simülasyon: n = 20000, gerçek kusur oranı 0,05 ve 0,5; her etiketleyici doğruluğu 0,95
  kusur oranı 0.05: po = 0.9071, pe = 0.8273, kappa = 0.4621
  kusur oranı 0.50: po = 0.9048, pe = 0.5000, kappa = 0.8096
```

**2. Kutu uyumu.**

```
def iou_xyxy(a, b):
    """a: (N,4), b: (M,4) xyxy -> (N,M)."""
    a = np.asarray(a, float).reshape(-1, 4); b = np.asarray(b, float).reshape(-1, 4)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    i = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return i / (aa[:, None] + ab[None, :] - i)


def iou_kayma(w, h, sx, sy):
    kx, ky = max(w - abs(sx), 0), max(h - abs(sy), 0)
    return kx * ky / (2 * w * h - kx * ky)

def jitter(b, sig, rng):
    """Her kenar, kutunun kendi genişlik/yükseklik oranının sig katı Gauss gürültüyle kayar."""
    w = b[:, 2] - b[:, 0]; h = b[:, 3] - b[:, 1]
    d = rng.normal(0, sig, b.shape) * np.stack([w, h, w, h], 1)
    r = b + d
    r[:, 2] = np.maximum(r[:, 2], r[:, 0] + 1); r[:, 3] = np.maximum(r[:, 3], r[:, 1] + 1)
    return r
```

```
=== 2. Kutu uyumu: IoU, kayma formülü, jitter ve üç etiketleyicinin ortalaması (COCO128) ===
elle örnek: A = (10, 10, 110, 70), B = (20, 15, 120, 75): IoU = 0.702128; formül (w=100, h=60, sx=10, sy=5): 0.702128
tek eksen kayma, w = h = 100, s = 5, 10, 20: IoU(sx) = [0.9048, 0.8182, 0.6667] (= (w-s)/(w+s) için [0.9048, 0.8182, 0.6667])
COCO128: 126 görüntü, 929 kutu (GT = COCO etiketi, 'gerçek' kabul edilir)
jitter sigma (kenar başına, kutu boyutunun oranı) -> ortalama IoU(etiketleyici, GT), IoU(iki etiketleyici), %IoU<0,5; üç kişinin ortalaması: IoU(ort, GT)
  sigma 0.02: IoU(A,GT) 0.9386; IoU(A,B) 0.9152; %IoU(A,GT)<0,5 = 0.00; IoU(3'lü ort., GT) 0.9638; hata std oranı: 0.5838 (1/sqrt(3) = 0.5774)
  sigma 0.05: IoU(A,GT) 0.8571; IoU(A,B) 0.8044; %IoU(A,GT)<0,5 = 0.00; IoU(3'lü ort., GT) 0.9152; hata std oranı: 0.5716 (1/sqrt(3) = 0.5774)
  sigma 0.10: IoU(A,GT) 0.7339; IoU(A,B) 0.6541; %IoU(A,GT)<0,5 = 0.86; IoU(3'lü ort., GT) 0.8371; hata std oranı: 0.5639 (1/sqrt(3) = 0.5774)
sınıf etiketi: etiketleyici hatası 0,05 (yanlışsa 80 sınıftan biri); 3 kişi çoğunluk oyu
  kappa(A,B) = 0.9005, po = 0.9085; hata A: 0.0484; çoğunluk oyu hata: 0.0032
```

**3. Ön etiketleme (RT-DETR-R18 çıktısı `esle` ile eşlenir).**

```
def esle(ad, esik, iou_esik=0.5):
    """Açgözlü eşleme (skora göre). Dönüş: TP, FP, FN, eşleşen çiftlerin IoU'ları."""
    s, c, xy = tahm[ad]; k = s >= esik
    s, c, xy = s[k], c[k], xy[k]
    gc, gxy, _ = gt[ad]
    sira = np.argsort(-s)
    kullan = np.zeros(len(gc), bool); ious = []
    tp = 0
    if len(gc) and len(s):
        I = iou_xyxy(xy, gxy)
        for i in sira:
            j = [(I[i, j], j) for j in range(len(gc)) if not kullan[j] and gc[j] == c[i] and I[i, j] >= iou_esik]
            if j:
                v, jj = max(j); kullan[jj] = True; tp += 1; ious.append(v)
    return tp, len(s) - tp, len(gc) - tp, ious
```

```
=== 3. Model destekli ön etiketleme: RT-DETR-R18, COCO128 ===
not: RT-DETR COCO train2017 ile eğitildi; COCO128 onun alt kümesi, yani sonuçlar iyimser (üst sınır).
eşik | tahmin | TP | FP | FN | duyarlık | duyarma | sil + ekle + (IoU<0,9) düzelt | sıfırdan çizim = GT kutusu
  0.3 |  1210 |  671 |  539 |  258 | 0.5545 | 0.7223 | 539 + 258 + 367 = 1164 | 929
  0.5 |   608 |  503 |  105 |  426 | 0.8273 | 0.5414 | 105 + 426 + 224 = 755 | 929
  0.7 |   374 |  357 |   17 |  572 | 0.9545 | 0.3843 | 17 + 572 + 122 = 711 | 929
```

**4. Belirsizlik ölçütleri.**

```
def softmax_np(z):
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def en_dusuk_guven(p):
    return 1 - p.max(-1)


def marj(p):
    q = np.sort(p, -1)
    return q[..., -1] - q[..., -2]          # küçük = belirsiz


def entropi(p):
    return -(p * np.log(np.clip(p, 1e-12, 1))).sum(-1)
```

```
=== 4. Belirsizlik ölçütleri: en düşük güven, marj, entropi ===
p | en düşük güven 1-max | marj p1-p2 | entropi (doğal log)
  [0.5, 0.25, 0.25] | 0.5000 | 0.2500 | 1.0397
  [0.45, 0.45, 0.1] | 0.5500 | 0.0000 | 0.9489
  [0.9, 0.05, 0.05] | 0.1000 | 0.8500 | 0.3944
  [0.333, 0.333, 0.333] | 0.6667 | 0.0000 | 1.0986
  [0.7, 0.3, 0.0] | 0.3000 | 0.4000 | 0.6109
  ln 3 = 1.0986; scipy.stats.entropy ile en büyük fark: 0.00e+00
sıralama çelişkisi: A = [0.5, 0.25, 0.25], B = [0.45, 0.45, 0.1]: en düşük güven B daha belirsiz (0.55 > 0.50), marj B (0.00 < 0.25), entropi A (1.0397 > 0.9489)
C = 2: p arttıkça en düşük güven, -marj ve entropi hep azalır: Spearman(p, ölçüt) = [1.0, 1.0, 1.0]
C = 10, 50000 Dirichlet(0,3) olasılık vektörü: Spearman(LC, marj) = 0.9061; (LC, entropi) = 0.8708; (marj, entropi) = 0.6364
  en belirsiz %1 kümelerinin ortak elemanı: LC∩marj 56/500; LC∩entropi 207/500; marj∩entropi 18/500
  sınırlar: LC en çok 0.8402 (1-1/C = 0.9000); marj en az 2.44e-06 en çok 0.9658; entropi en çok 2.1879 (ln 10 = 2.3026)
```

**5. Kutu belirsizliğinden görüntü skoruna.**

```
def bern_h(c):
    c = np.clip(c, 1e-12, 1 - 1e-12)
    return -(c * np.log(c) + (1 - c) * np.log(1 - c))


ESIK_ADAY = 0.1
hata_im, skorlar = [], {"max(1-c)": [], "ort(1-c)": [], "toplam H(c)": [], "gri bölge sayısı": [], "kutu sayısı": []}
for ad in adlar:
    tp, fp, fn, _ = esle(ad, 0.5)
    hata_im.append(1 - 2 * tp / max(2 * tp + fp + fn, 1))
    s = tahm[ad][0]; s = s[s >= ESIK_ADAY]
    u = 1 - s
    skorlar["max(1-c)"].append(u.max() if len(u) else 1.0)
    skorlar["ort(1-c)"].append(u.mean() if len(u) else 1.0)
    skorlar["toplam H(c)"].append(bern_h(s).sum())
    skorlar["gri bölge sayısı"].append(int(((s > 0.1) & (s < 0.5)).sum()))
    skorlar["kutu sayısı"].append(int((s >= 0.5).sum()))
```

```
=== 5. Tespitte kutu belirsizliğini görüntü skoruna toplama (RT-DETR, COCO128) ===
görüntü hatası = 1 - F1 (eşik 0,5, IoU 0,5): ortalama 0.2650; hatasız görüntü 38/126
skor | Spearman(skor, hata) | en yüksek skorlu 32 görüntünün ortalama hatası (rastgele 32: beklenen = genel ortalama)
  max(1-c)           |  0.4264 | 0.3157
  ort(1-c)           |  0.5652 | 0.4510
  toplam H(c)        |  0.6814 | 0.4590
  gri bölge sayısı   |  0.6840 | 0.4590
  kutu sayısı        |  0.2799 | 0.3240
```

**CIFAR-10 öznitelikleri ve baş.**

```
def egit_bas(Fx, y, lam=LAM, C=10):
    """L2'li softmax regresyonu, LBFGS. Kayıp = ort. CE + lam/2 * ||W||^2 (sapma düzenlileşmez)."""
    W = torch.zeros(Fx.shape[1], C, device=cihaz, requires_grad=True)
    b = torch.zeros(C, device=cihaz, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=100, history_size=20, line_search_fn="strong_wolfe")

    def kap():
        opt.zero_grad()
        l = F.cross_entropy(Fx @ W + b, y) + lam / 2 * (W ** 2).sum()
        l.backward()
        return l
    opt.step(kap)
    return W.detach(), b.detach()


def olasilik(Fx, Wb):
    return torch.softmax(Fx @ Wb[0] + Wb[1], -1)


def dogruluk(Wb):
    return (olasilik(Fte, Wb).argmax(1) == Yte_t).float().mean().item()
tam = egit_bas(Fhav, Yhav_t)
```

```
=== CIFAR-10 öznitelikleri (dondurulmuş resnet18.a1_in1k) ===
havuz (10000, 512), test (10000, 512), öznitelik süresi 1.7 s; havuzdaki sınıf sayıları [1029, 998, 1024, 975, 1030, 968, 977, 992, 1017, 990]
üst sınır: havuzun tamamı (10000 etiket) ile doğruluk = 0.8351
```

**6. Açgözlü k-merkez.**

```
def k_merkez(X, k, etiketli=None, ilk=0):
    """Açgözlü k-merkez: X (n,d) torch. etiketli: zaten seçili indeksler (dizi). Dönüş: yeni indeksler, yarıçap geçmişi.
    min_d[i] = i'nin seçili kümeye uzaklığı; her adımda en büyük min_d'li nokta seçilir."""
    n = len(X)
    mind = torch.full((n,), float("inf"), device=X.device)
    yeni, yar = [], []
    if etiketli is not None and len(etiketli):
        for s in range(0, len(etiketli), 1024):
            mind = torch.minimum(mind, torch.cdist(X, X[torch.as_tensor(etiketli[s:s + 1024], device=X.device)]).min(1).values)
    else:
        yeni.append(ilk); mind = torch.cdist(X, X[ilk:ilk + 1])[:, 0]; yar.append(float(mind.max())); k -= 1
    for _ in range(k):
        j = int(mind.argmax())
        yeni.append(j)
        mind = torch.minimum(mind, torch.cdist(X, X[j:j + 1])[:, 0])
        yar.append(float(mind.max()))
    return np.array(yeni), yar


def yaricap(X, secili):
    return float(torch.cdist(X, X[torch.as_tensor(secili, device=X.device)]).min(1).values.max())
```

```
=== 6. Açgözlü k-merkez (sıfırdan) ===
elle örnek: noktalar [0.0, 1.0, 2.0, 6.0, 7.0, 10.0], ilk = 0, k = 3: seçilenler (değer) = [0.0, 10.0, 6.0], yarıçap geçmişi = [10.0, 4.0, 2.0]
300 rastgele örnek (n = 14, k = 3, 2B): greedy / OPT yarıçap oranı: ortalama 1.2988, en büyük 1.9023, 2'yi aşan 0
CIFAR öznitelikleri (512B), kapsama yarıçapı max_i min_j ||x_i - x_j||:
  k | greedy k-merkez | rastgele (10 tohum ort.) | rastgele en iyisi
   50 | 40.9802 | 62.9700 | 52.8644
  100 | 37.7938 | 62.1199 | 52.8644
  200 | 35.1351 | 61.9603 | 52.8644
  500 | 31.6778 | 58.0473 | 49.1081
JL izdüşümü 512 -> 128: uzaklık oranı ortalama 0.9990, std 0.0619, aralık [0.762, 1.251]
k = 500 seçim: 512B yarıçap (özgün uzayda) 31.6778 süre 0.19 s; 128B ile seçim, yarıçap (özgün uzayda) 34.3460 süre 0.19 s; ortak seçim 293/500
```

**7. Etiket hatası: yüksek kayıp.**

```
def gurultu(y, oran, seed):
    r = np.random.default_rng(seed)
    y2 = y.copy(); k = r.random(len(y)) < oran
    y2[k] = (y[k] + r.integers(1, 10, k.sum())) % 10
    return y2, k


def auroc(skor, pozitif):
    return float(stats.mannwhitneyu(skor[pozitif], skor[~pozitif]).statistic / (pozitif.sum() * (~pozitif).sum()))


print("gürültü oranı | kayıp türü | AUROC | en yüksek kayıplı 1000'de gerçek hata oranı | ilk %10'da yakalanan hata oranı")
for oran_ in (0.05, 0.10, 0.20):
    yn, kirli = gurultu(Yhav, oran_, 7)
    yn_t = torch.from_numpy(yn).to(cihaz)
    # içeride: tüm havuzla eğit, aynı havuzda kayıp
    Wb = egit_bas(Fhav, yn_t)
    kay_ic = F.cross_entropy(Fhav @ Wb[0] + Wb[1], yn_t, reduction="none").cpu().numpy()
    # katlama dışı: 5 katlama
    kay_dis = np.zeros(len(yn))
    kat = np.random.default_rng(8).permutation(len(yn)) % 5
    for f in range(5):
        tr = torch.from_numpy(np.where(kat != f)[0]).to(cihaz); va = torch.from_numpy(np.where(kat == f)[0]).to(cihaz)
        Wb = egit_bas(Fhav[tr], yn_t[tr])
        kay_dis[va.cpu().numpy()] = F.cross_entropy(Fhav[va] @ Wb[0] + Wb[1], yn_t[va], reduction="none").cpu().numpy()
    for ad_, kay in (("içeride", kay_ic), ("katlama dışı", kay_dis)):
        sira = np.argsort(-kay)
        ust = sira[:1000]; yuz = sira[:1000]
        print(f"  {oran_:.2f} | {ad_:12s} | {auroc(kay, kirli):.4f} | {kirli[ust].mean():.4f} | {kirli[sira[:1000]].sum()/kirli.sum():.4f}")
```

```
=== 7. Etiket hatasını yüksek kayıpla bulma (CIFAR-10 havuzu) ===
gürültü oranı | kayıp türü | AUROC | en yüksek kayıplı 1000'de gerçek hata oranı | ilk %10'da yakalanan hata oranı
  0.05 | içeride      | 0.9841 | 0.4630 | 0.9335
  0.05 | katlama dışı | 0.9853 | 0.4670 | 0.9415
  0.10 | içeride      | 0.9808 | 0.8140 | 0.8004
  0.10 | katlama dışı | 0.9809 | 0.8130 | 0.7994
  0.20 | içeride      | 0.9743 | 0.9700 | 0.4889
  0.20 | katlama dışı | 0.9743 | 0.9580 | 0.4829
  (temiz etiketli havuzda katlama dışı kayıp hatası: model doğruluğu ~0.84 olduğundan, yüksek kayıplı örneklerin bir kısmı gerçek etiket hatası değil, zor örnektir)
```

**8. Aktif öğrenme döngüsü.**

```
def sec_strateji(ad, Wb, etiketli, b, rng_t):
    n = len(Fhav)
    maske = np.ones(n, bool); maske[etiketli] = False
    aday = np.where(maske)[0]
    if ad == "rastgele":
        return rng_t.choice(aday, b, replace=False)
    p = olasilik(Fhav[aday], Wb).cpu().numpy().astype(np.float64)
    if ad == "k-merkez":
        yeni, _ = k_merkez(Fhav, b, etiketli=etiketli)
        return yeni
    if ad == "en düşük güven":
        sk = en_dusuk_guven(p)
    elif ad == "marj":
        sk = -marj(p)
    elif ad == "entropi":
        sk = entropi(p)
    elif ad == "marj + k-merkez":
        sk = -marj(p)
        on = aday[np.argsort(-sk)[:3 * b]]            # en belirsiz 3b aday
        Xon = Fhav[torch.as_tensor(on, device=cihaz)]
        # çeşitlilik: seçili küme = etiketli + yeni; aday uzayında k-merkez
        mind = torch.cdist(Xon, Fhav[torch.as_tensor(etiketli, device=cihaz)]).min(1).values
        yeni = []
        for _ in range(b):
            j = int(mind.argmax()); yeni.append(on[j])
            mind = torch.minimum(mind, torch.cdist(Xon, Xon[j:j + 1])[:, 0]); mind[j] = -1
        return np.array(yeni)
    return aday[np.argsort(-sk)[:b]]


def dongu(strateji, tohum_, boyutlar, ilk_n):
    r = np.random.default_rng(1000 + tohum_)
    etiketli = r.choice(len(Fhav), ilk_n, replace=False)
    acc = {}
    Wb = egit_bas(Fhav[torch.as_tensor(etiketli, device=cihaz)], Yhav_t[torch.as_tensor(etiketli, device=cihaz)])
    if ilk_n in boyutlar:
        acc[ilk_n] = dogruluk(Wb)
    for hedef in [x for x in boyutlar if x > ilk_n]:
        yeni = sec_strateji(strateji, Wb, etiketli, hedef - len(etiketli), r)
        assert len(set(yeni.tolist()) & set(etiketli.tolist())) == 0 and len(set(yeni.tolist())) == len(yeni)
        etiketli = np.concatenate([etiketli, yeni])
        ix = torch.as_tensor(etiketli, device=cihaz)
        Wb = egit_bas(Fhav[ix], Yhav_t[ix])
        acc[hedef] = dogruluk(Wb)
    return acc


t = time.time()
```

```
=== 8. Aktif öğrenme döngüsü: CIFAR-10 havuzu (10000), test (10000) ===
süre 177.6 s; başlangıç 100 rastgele etiket, her tur sonunda baş sıfırdan eğitilir, 5 tohum
doğruluk (ortalama ± std, 5 tohum):
etiket |        rastgele |  en düşük güven |            marj |         entropi |        k-merkez | marj + k-merkez
   100 | 0.6458±0.0151 | 0.6458±0.0151 | 0.6458±0.0151 | 0.6458±0.0151 | 0.6458±0.0151 | 0.6458±0.0151
   150 | 0.6899±0.0129 | 0.6862±0.0185 | 0.6948±0.0176 | 0.6792±0.0247 | 0.6633±0.0162 | 0.6870±0.0212
   200 | 0.7125±0.0032 | 0.7041±0.0104 | 0.7186±0.0112 | 0.6937±0.0173 | 0.6820±0.0143 | 0.7160±0.0136
   250 | 0.7213±0.0056 | 0.7162±0.0086 | 0.7324±0.0072 | 0.7092±0.0130 | 0.6946±0.0144 | 0.7317±0.0167
   300 | 0.7307±0.0035 | 0.7253±0.0082 | 0.7423±0.0099 | 0.7239±0.0130 | 0.7002±0.0164 | 0.7427±0.0134
   350 | 0.7355±0.0018 | 0.7301±0.0062 | 0.7498±0.0111 | 0.7278±0.0125 | 0.7095±0.0107 | 0.7482±0.0141
   400 | 0.7421±0.0016 | 0.7391±0.0083 | 0.7582±0.0076 | 0.7382±0.0107 | 0.7177±0.0090 | 0.7565±0.0093
   450 | 0.7498±0.0039 | 0.7456±0.0052 | 0.7629±0.0063 | 0.7419±0.0110 | 0.7248±0.0098 | 0.7645±0.0085
   500 | 0.7537±0.0046 | 0.7538±0.0048 | 0.7662±0.0047 | 0.7455±0.0091 | 0.7324±0.0107 | 0.7689±0.0099
   600 | 0.7624±0.0044 | 0.7637±0.0024 | 0.7725±0.0047 | 0.7545±0.0089 | 0.7459±0.0103 | 0.7751±0.0044
   700 | 0.7698±0.0047 | 0.7705±0.0032 | 0.7795±0.0047 | 0.7613±0.0089 | 0.7479±0.0091 | 0.7808±0.0050
   800 | 0.7730±0.0036 | 0.7778±0.0023 | 0.7856±0.0032 | 0.7662±0.0080 | 0.7552±0.0070 | 0.7863±0.0043
   900 | 0.7781±0.0047 | 0.7805±0.0043 | 0.7876±0.0015 | 0.7739±0.0054 | 0.7577±0.0107 | 0.7883±0.0031
  1000 | 0.7803±0.0047 | 0.7850±0.0045 | 0.7911±0.0026 | 0.7768±0.0053 | 0.7626±0.0102 | 0.7897±0.0029
rastgeleye göre fark (yüzde puanı), eşleşmiş tohumlar; t-testi p değeri:
  en düşük güven  : 300 etikette -0.55 (p=0.170); 500: +0.01 (p=0.971); 1000: +0.47 (p=0.193); ortalama fark -0.15
  marj            : 300 etikette +1.16 (p=0.066); 500: +1.25 (p=0.024); 1000: +1.09 (p=0.014); ortalama fark +1.02
  entropi         : 300 etikette -0.68 (p=0.374); 500: -0.82 (p=0.269); 1000: -0.35 (p=0.503); ortalama fark -0.76
  k-merkez        : 300 etikette -3.05 (p=0.020); 500: -2.13 (p=0.044); 1000: -1.77 (p=0.020); ortalama fark -2.18
  marj + k-merkez : 300 etikette +1.19 (p=0.121); 500: +1.51 (p=0.070); 1000: +0.94 (p=0.001); ortalama fark +0.97
etiket tasarrufu: hedef doğruluk = rastgelenin 600 ve 1000 etiketteki ortalaması; hedefe ilk ulaşılan boyut (ortalama eğri)
  hedef 0.7624 (rastgele, 600 etiket): rastgele         -> 600 etiket
  hedef 0.7624 (rastgele, 600 etiket): en düşük güven   -> 600 etiket
  hedef 0.7624 (rastgele, 600 etiket): marj             -> 450 etiket
  hedef 0.7624 (rastgele, 600 etiket): entropi          -> 800 etiket
  hedef 0.7624 (rastgele, 600 etiket): k-merkez         -> 1000 etiket
  hedef 0.7624 (rastgele, 600 etiket): marj + k-merkez  -> 450 etiket
  hedef 0.7803 (rastgele, 1000 etiket): rastgele         -> 1000 etiket
  hedef 0.7803 (rastgele, 1000 etiket): en düşük güven   -> 900 etiket
  hedef 0.7803 (rastgele, 1000 etiket): marj             -> 800 etiket
  hedef 0.7803 (rastgele, 1000 etiket): entropi          -> ulaşılmadı
  hedef 0.7803 (rastgele, 1000 etiket): k-merkez         -> ulaşılmadı
  hedef 0.7803 (rastgele, 1000 etiket): marj + k-merkez  -> 700 etiket
500 etikette sınıf sayıları (tohum 0): marj [57, 39, 64, 56, 44, 49, 52, 43, 76, 20]; k-merkez [31, 24, 99, 92, 28, 97, 45, 31, 29, 24]
```

**9. Soğuk başlangıç.** Aynı `dongu` işlevi, başlangıç boyutu 10, 50, 200 ile çağrılır (kodun bölüm 9 döngüsü).

```
=== 9. Soğuk başlangıç: başlangıç etiketi 10, 50, 200; hedef 500 etiket ===
başlangıç | strateji | 200 | 300 | 500 etikette doğruluk (5 tohum ort.)
    10 | rastgele         | 0.7069 | 0.7312 | 0.7571
    10 | marj             | 0.6659 | 0.7277 | 0.7651
    10 | marj + k-merkez  | 0.6924 | 0.7355 | 0.7603
    50 | rastgele         | 0.7043 | 0.7331 | 0.7540
    50 | marj             | 0.7171 | 0.7376 | 0.7605
    50 | marj + k-merkez  | 0.7097 | 0.7380 | 0.7666
   200 | rastgele         | 0.7169 | 0.7346 | 0.7584
   200 | marj             | 0.7169 | 0.7352 | 0.7627
   200 | marj + k-merkez  | 0.7169 | 0.7469 | 0.7674
```

**10. Video kareleri.**

```
def ardisik_ele(Fv, delta):
    """Kareyi, son tutulan kareye öklid uzaklığı (birim vektörlerde) > delta ise tut."""
    tut = [0]
    for i in range(1, len(Fv)):
        if float((Fv[i] - Fv[tut[-1]]).norm()) > delta:
            tut.append(i)
    return np.array(tut)
```

```
=== 10. Video kareleri: art arda benzer kareleri eleme (vtest.avi) ===
kare sayısı 795, boyut (168, 224, 3)
art arda kareler arası uzaklık: ortalama 0.1635, ortanca 0.1594, en büyük 0.3153
delta | tutulan | oran | kapsama yarıçapı (tüm kareler -> en yakın tutulan) | eşit sayıda düzgün adım yarıçapı | eşit sayıda k-merkez yarıçapı
  0.15 |  551 |  69.3% | 0.1499 (<= delta) | 0.2589 | 0.1475
  0.25 |  161 |  20.3% | 0.2497 (<= delta) | 0.2983 | 0.2359
  0.35 |   48 |   6.0% | 0.3310 (<= delta) | 0.4100 | 0.3129
  0.50 |    6 |   0.8% | 0.4573 (<= delta) | 0.4360 | 0.4523
```

**11. Şekiller.** Betik iki PNG yazar: `asama-5/kod/cikti/0039_aktif_ogrenme_egri.png` (eğriler ve rastgeleye göre fark) ve `0039_kmerkez_oyuncak.png` (2B oyuncakta rastgele ve k-merkez seçimi).

```
=== 11. Şekiller ===
oyuncak 2B (450 + 12 aykırı nokta): rastgele 12 yarıçap 5.3439; k-merkez 12 yarıçap 1.4196; k-merkez aykırı kümeden seçilen: 1; rastgele: 0
kaydedildi: 0039_aktif_ogrenme_egri.png, 0039_kmerkez_oyuncak.png
toplam süre 264.9 s; tepe GPU bellek 1.22 GB
```

#### Ölçüm yorumu

- **Marj kazanır, entropi ve en düşük güven kazanmaz.** Rastgeleye göre ortalama fark (14 etiket boyutu, 5 tohum): marj +1,02 puan; marj + k-merkez +0,97; en düşük güven −0,15; entropi −0,76; k-merkez −2,18. 1000 etikette marj +1,09 (*p* = 0,014), marj + k-merkez +0,94 (*p* = 0,001); 500 etikette marj +1,25 (*p* = 0,024). En düşük güven ve entropide fark anlamlı değil (her boyutta *p* ≥ 0,17). Olası neden: *C* = 10'da entropi, karar sınırıyla ilgisiz kuyruk olasılıklarını da sayar (Matematik 4, adım 5: marj ve entropinin en belirsiz %1 kümeleri 500 örnekten yalnız 18'inde örtüşür); bunu ayrıca sınamadık.
- **Etiket tasarrufu.** Rastgelenin 600 etikette ulaştığı doğruluğa (0,7624) marj 450 etikette, marj + k-merkez 450 etikette ulaşır: %25 tasarruf (ızgara adımı ±50). Rastgelenin 1000 etiketteki 0,7803'üne marj 800 (%20), marj + k-merkez 700 (%30), en düşük güven 900 etikette ulaşır; entropi ve k-merkez 1000 etikette ulaşamaz.
- **k-merkez tek başına zayıf.** Uzak noktaları seçer; 500 etikette sınıf sayıları 24 ile 99 arasında dağılır (rastgele havuz her sınıftan ~1000'dir). Kapsama yarıçapı rastgeleden çok iyi (500 noktada 31,68 'e karşı 58,05) ama doğruluk düşük: kapsama (en kötü durum) ile doğruluk (ortalama) farklı amaçlardır.
- **Çeşitlilik eklemek ek kazanç getirmedi.** Marj + k-merkez ile marj arasında fark 0,05 puan, gürültü içinde. Tur boyutu 50-100'dür; seçilen *q* örneğin birbirine benzemesi (artıklık) büyük turlarda daha çok sorun olur. Bu derste büyük tur denenmedi.
- **Soğuk başlangıç.** 10 etiketle başlayınca ilk turda marj geride (0,6659'a karşı 0,7069, 200 etikette), 500 etikette önde (0,7651'e karşı 0,7571). 50 ve 200 başlangıçta marj 500 etikette 0,7605 ve 0,7627 (rastgele 0,7540 ve 0,7584). Farklar küçük; 5 tohumun ortalaması.
- **Etiket hatası taraması.** Doğrusal baş ezberlemediğinden içeride ve katlama dışı kayıp aynı. Kesinlik gürültüyle artar (0,4670 → 0,8130 → 0,9580), yakalama oranı düşer (0,9415 → 0,7994 → 0,4829).
- **Ön etiketleme.** Eşik 0,3'te 1164 eylem (sıfırdan çizimin 929 kutusundan çok); 0,5'te 755; 0,7'de 711. RT-DETR, COCO128'i eğitimde gördü: gerçek veride bu sayılar kötüleşir.

### Sık yapılan hatalar

**Hata 1: Yüzde uyumu etiket kalitesi sanmak.** Belirti: "etiketleyiciler %90 uyuşuyor" raporu, ama kusurlu örneklerde kimse hemfikir değil. Neden: nadir sınıfta *p*ₑ büyüktür. Ölçüm: *p*ₒ = 0,90 ile *κ* = 0,6078 (ortak kusurlu 10) ve *κ* = −0,0526 (ortak kusurlu 0). Simülasyonda iki %95 doğruluklu etiketleyici nadir sınıfta (*π* = 0,05) kappa 0,46 aldı, dengeli sınıfta 0,81. Düzeltme: kappa ve sınıf başına uyumu birlikte raporla.

**Hata 2: Entropiyi her durumda en iyi belirsizlik sanmak.** Belirti: 10 sınıfta entropiyle seçilen örnekler rastgele seçimden daha az öğretici. Neden: entropi kuyruk olasılıklarını da sayar; karar sınırından bağımsız dağınık örnekleri öne alır; doğası gereği belirsiz ya da yanlış etiketli örnekleri de seçer (PML1 §19.4.2). Ölçüm: ortalama fark −0,76 puan (marj +1,02); en belirsiz %1 kümelerinde marj ve entropi 500 örnekten 18'inde örtüşür. Düzeltme: stratejileri havuzunda ve rastgele bir karşılaştırmayla ölç; marjla başla.

**Hata 3: Yalnız çeşitlilikle (k-merkez) etiket seçmek.** Belirti: kapsama yarıçapı çok iyi, doğruluk rastgeleden kötü, sınıf sayıları dengesiz. Neden: açgözlü k-merkez uzaktaki ve aykırı noktaları seçer. Ölçüm: 500 noktada yarıçap 31,68 (rastgele 58,05) ama 300 etikette doğruluk −3,05 puan (*p* = 0,020); 500 etikette sınıf sayıları 24-99. Düzeltme: belirsizlikle birleştir (marj + k-merkez); aykırı değerleri önce ele.

**Hata 4: Soğuk başlangıçta modelin belirsizliğine güvenmek.** Belirti: ilk turlarda aktif strateji rastgeleden kötü. Neden: 10 etiketle eğitilmiş modelin olasılıkları anlamsızdır. Ölçüm: başlangıç 10, 200 etikette marj 0,6659, rastgele 0,7069 (tur boyutu da 190 olduğundan iki etki karışıktır). Düzeltme: başlangıçta sınıf başına birkaç rastgele ya da çeşitlilik temelli etiket; tur boyutunu küçük tut.

**Hata 5: Ön etiket eşiğini düşük tutup "otomatik" saymak.** Belirti: etiketleme süresi azalmaz, bazen artar. Neden: yanlış kutunun silinmesi de iştir. Ölçüm (COCO128, RT-DETR-R18): eşik 0,3'te 539 sil + 258 ekle + 367 düzelt = 1164 eylem, sıfırdan çizim 929 kutu; eşik 0,5'te 755; 0,7'de 711. Düzeltme: *c*\* = *c*ₛᵢₗ/(*c*ₛᵢₗ + *c*ₑₖₗₑ) ile eşik seç; süreleri kendi aracında ölç; sonuç iyimserdir (model bu görüntüleri gördü).

**Hata 6: Tek tohumla strateji karşılaştırmak.** Belirti: bir çalıştırmada marj önde, ötekinde geride. Neden: başlangıç kümesi ve eğitim rastgeleliği. Ölçüm: tohumlar arası std 0,15-2,5 puan (örn. 150 etikette entropi ±2,47), ortalama farklar ~1 puan; 300 etikette marj farkı +1,16 ama *p* = 0,066. Düzeltme: en az 5 eşleşmiş tohum, *t*-testi, aynı başlangıç kümesi.

**Hata 7: Yüksek kayıplı her örneği etiket hatası saymak.** Belirti: incelenen "hatalı" etiketlerin yarısı doğru. Neden: model de yanılır; zor örnek ve etiket hatası aynı yüksek kaybı verir. Ölçüm: %5 gürültüde en yüksek kayıplı 1000'in yalnız 0,467'si gerçekten yanlış etiketli (temiz havuzda model doğruluğu 0,8351 olduğundan örneklerin yaklaşık altıda biri zaten zordur). Düzeltme: bütçeyle sınırlı incele; kesinlik ve yakalama oranını gürültü oranına göre bil.

**Hata 8: Üç etiketleyici anlaşamayınca ilkinin etiketini almak.** Belirti: çoğunluk oyu bazen yine yanlış. Neden: üç cevap farklıysa karar A'ya düşer. Ölçüm: tek etiketleyici hatası 0,0484; çoğunluk oyundan sonra 0,0032 (929 kutuda 3 hata), beklenen ~0,0046. Düzeltme: üç cevap farklıysa uzman incelemesine gönder.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** İki etiketleyici 100 kutuyu "kusurlu" ya da "normal" diye etiketledi. A 20, B 30 kutuya "kusurlu" dedi; 15 kutuda ikisi de "kusurlu" dedi. Cohen kappa nedir?

a) 0,80

b) 0,47

c) 0,18

d) 0,62

**Soru 2.** Üç sınıflı modelin çıktısı *p* = (0,6; 0,3; 0,1). En düşük güven, marj ve entropi (doğal logaritma) sırasıyla nedir?

a) 0,60; 0,30; 0,30

b) 0,40; 0,50; 0,90

c) 0,40; 0,30; 0,90

d) 0,40; 0,30; 1,30

**Soru 3.** Tek boyutlu noktalar {0, 2, 3, 9, 10}, etiketli küme {0}, açgözlü k-merkez ile iki nokta seçilecek. Seçilenler ve son kapsama yarıçapı?

a) 10 ve 3; yarıçap 1

b) 10 ve 9; yarıçap 3

c) 9 ve 3; yarıçap 2

d) 3 ve 2; yarıçap 7

**Soru 4.** Hangi ifade doğrudur?

a) İki sınıflı problemde entropi ve marj farklı örnekleri en belirsiz bulur.

b) Üç sınıflı bir problemde en düşük güven ve marj her zaman aynı sıralamayı verir.

c) Entropi, yalnız iki en büyük olasılığa bakar.

d) İki sınıflı problemde en düşük güven, marj ve entropi aynı sıralamayı verir; üç sınıfta ayrışabilirler.

**Soru 5.** Model ön etiket kutusu üretir; kutuyu silmek 1 birim, elle çizmek 4 birimdir. Kalibre güven *c* için kutuyu göstermek hangi eşikten sonra ucuzdur?

a) *c* > 0,5

b) *c* > 0,2

c) *c* > 0,8

d) *c* > 0,25

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

### Kendin yap

1. **Üç sınıflı kappa.** A ve B'nin etiketleri (satır A, sütun B): `[30 5 5; 4 25 6; 2 3 20]`. *p*ₒ, *p*ₑ ve *κ* kaçtır?

**Cevap:**

*n* = 100; *p*ₒ = (30 + 25 + 20)/100 = 0,75. Satır toplamları (40, 35, 25), sütun toplamları (36, 33, 31): *p*ₑ = (40·36 + 35·33 + 25·31)/100² = (1440 + 1155 + 775)/10000 = 0,337. *κ* = (0,75 − 0,337)/0,663 = 0,6229.

```
import numpy as np
M = np.array([[30, 5, 5], [4, 25, 6], [2, 3, 20]]); n = M.sum()
po = np.trace(M) / n; pe = (M.sum(1) * M.sum(0)).sum() / n ** 2
print(n, po, pe, round((po - pe) / (1 - pe), 4))   # 100 0.75 0.337 0.6229
```

1. **İz etiketleme.** Anahtar kareler *t* = 0 ve *t* = 10; *b*₀ = (100, 50, 200, 150), *b*₁ = (160, 70, 280, 190). Kare 4'ün enterpole kutusu nedir? Gerçek kutu (130, 58, 235, 168) ise IoU? 100 karelik klipte her 10 karede bir anahtar kare konursa kaç kutu çizilir (ilk ve son dahil)?

**Cevap:**

*λ* = 0,4; *b*(4) = 0,6*b*₀ + 0,4*b*₁ = (124, 58, 232, 166). IoU: kesişim *x* ∈ [130, 232] = 102, *y* ∈ [58, 166] = 108 → 11016; alanlar 108·108 = 11664 ve 105·110 = 11550; birleşim 11664 + 11550 − 11016 = 12198; IoU = 0,9031. Kare 0-100 (101 kare) için anahtar kare 0, 10, ..., 100 = 11 kutu; 101 yerine 11 çizilir (%89 az), aradaki 90 kare enterpolasyon ve düzeltmeyle.

```
import numpy as np
b0 = np.array([100, 50, 200, 150.]); b1 = np.array([160, 70, 280, 190.])
b = 0.6 * b0 + 0.4 * b1; print(b)   # [124.  58. 232. 166.]
def iou(a, c):
    x1, y1 = max(a[0], c[0]), max(a[1], c[1]); x2, y2 = min(a[2], c[2]), min(a[3], c[3])
    i = max(0, x2 - x1) * max(0, y2 - y1)
    return i / ((a[2]-a[0])*(a[3]-a[1]) + (c[2]-c[0])*(c[3]-c[1]) - i)
print(round(iou(b, np.array([130, 58, 235, 168.])), 4), 11, round(1 - 11 / 101, 4))   # 0.9031 11 0.8911
```

1. **Başka başlangıçla k-merkez.** Noktalar {0, 1, 2, 6, 7, 10}, *k* = 3, ilk seçim 6. Seçilenler ve yarıçap geçmişi? İlk seçim yarıçapı etkiler mi?

**Cevap:**

İlk seçim 6: *μ* = (6, 5, 4, 0, 1, 4), max *μ* = 6 (nokta 0). 0'ı seç: *μ* = (0, 1, 2, 0, 1, 4), max *μ* = 4 (nokta 10). 10'u seç: *μ* = (0, 1, 2, 0, 1, 0), max *μ* = 2. Geçmiş [6, 4, 2], seçilenler {6, 0, 10}. Son yarıçap yine 2: bu örnekte ilk seçim sonucu değiştirmedi; genel durumda değiştirebilir, ama 2-yaklaşıklık sınırı her ilk seçimde geçerlidir.

```
import numpy as np
x = np.array([0, 1, 2, 6, 7, 10.]); sel = [3]; m = abs(x - x[3]); yar = [m.max()]
for _ in range(2):
    j = int(m.argmax()); sel.append(j); m = np.minimum(m, abs(x - x[j])); yar.append(m.max())
print(x[sel], yar)   # [ 6.  0. 10.] [np.float64(6.0), np.float64(4.0), np.float64(2.0)]
```

## Konu 6: Anomali tespiti: PatchCore

### Önce hatırla

Ön koşul: [Aşama 2, Ders 0010](../../asama-2/lessons/0010-siniflandirma-metrikleri.html) (metrikler), [Ders 0005](0005-resnet-ailesi.html) (ResNet blokları) ve [Ders 0039](0039-veri-etiketleme-aktif-ogrenme.html) (açgözlü k-merkez). Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 ([Ders 0010](../../asama-2/lessons/0010-siniflandirma-metrikleri.html)): AUROC neyin olasılığıdır? Eşik seçmeden hangi niceliği ölçer, hangisini ölçmez?

**Soru 2.** Soru 2 ([Ders 0039](0039-veri-etiketleme-aktif-ogrenme.html)): Açgözlü k-merkez her adımda neyi seçer? Neden en iyi çözümün en çok 2 katı kapsama yarıçapı verir?

**Soru 3.** Soru 3 ([Ders 0005](0005-resnet-ailesi.html)): ResNet-50'nin dört aşamasının çıkış adımı (stride) ve kanal sayısı nedir? 224 × 224 girişte her aşamanın harita boyu kaçtır?

### Neden gerekli

- **Kusurun örneği yoktur.** Üretim hattında normal parça çoktur; kusur nadirdir ve türü önceden bilinmez. Denetimli sınıflandırıcı (Aşama 2) kusurlu örnek ister. Anomali tespiti yalnız normal örnekten öğrenir ve normalden uzağı işaretler.
- **Yer de gerekir, yalnız "var/yok" yetmez.** Operatör kusurun nerede olduğunu görmek ister. PatchCore aynı hesapla hem görüntü skoru hem anomali haritası verir.
- **Eğitim yok, ayar azdır.** Omurga dondurulmuştur; "eğitim", özniteliklerin saklanmasıdır. Bu makinede 209 görüntülük sınıf için omurga ileri geçişi 2,9 ms/görüntüdür (toplu); bankanın kurulması saniyeler sürer.
- **Hesap ve bellek ayarlanabilir.** Banka eğitim kümesiyle büyür. Açgözlü çekirdek küme (Ders 0039) bankayı 10 ya da 100 kat küçültür; bu derste skorlama süresi 30,15 ms'den 3,23 ms'ye ve 1,04 ms'ye iner.
- **Sınırı bilmek gerekir.** Sabit kamerada ışık değişimi ya da küçük kayma "normal" görüntüyü anomali yapar (Kod bölüm 6: parlaklığı 0,7 ile çarpmak 20 normal görüntünün 20'sini yanlış alarm yaptı). Proje ([Ders 0041](0041-proje-anomali-tespiti.html)) bu sınırları kendi kameranda ölçer.

### Sezgi

**Ayar.** `X_N`: yalnız normal eğitim görüntüleri. Test görüntüsü *x* için model bir skor *s*(*x*) üretir (görüntü düzeyi) ve her piksel için *S*(*x*)(*u*, *v*) üretir (piksel düzeyi, anomali haritası). Karar: *s*(*x*) ≥ *τ* ise anomali. Eşik *τ* eğitimde bilinmez; ayrı bir doğrulama kümesinde seçilir (Matematik 9). Anomali türü önceden bilinmez; bu yüzden "bu kusur şuna benzer" diye öğrenilemez, yalnız "bu, gördüğüm normallere benzemiyor" denir.

**MVTec AD.** Endüstriyel anomali kıyas veri seti: 15 alt veri seti, toplam 5354 görüntü, 1725'i test (PatchCore makalesi §4.1). Her alt kümede eğitim yalnız normaldir; test hem normal hem kusurlu görüntü içerir ve kusurlu görüntülerin piksel maskesi vardır. Bu derste `bottle` sınıfı kullanılır: 209 eğitim görüntüsü; 83 test görüntüsü (20 normal, 20 `broken_large`, 22 `broken_small`, 21 `contamination`); 63 kusurlu görüntüde 68 bağlantılı kusur bölgesi. Veri CC BY-NC-SA 4.0 lisanslıdır. Resmî indirme bağlantısı bu makinede 404 verdi; aynı dosya düzeniyle bir Hugging Face yansısı (`TheoM55/mvtec_anomaly_detection`) kullanıldı.

**Fikir.** Her görüntüyü küçük yamalara böl; her yamayı önceden eğitilmiş bir CNN'in öznitelik vektörüyle temsil et. Normal görüntülerin bütün yama vektörlerini bir bankaya koy. Test yamasının normal yamalardan en yakınına uzaklığı yamanın anomali skorudur: bankada benzeri varsa normaldir, yoksa anomalidir. Görüntü, en kötü yamasıyla anomalidir (Denk. 6). Şekil 1 hattı gösterir.

![PatchCore hattı: eğitimde normal görüntülerden yama bankası ve çekirdek küme; testte en yakın komşu uzaklığı, görüntü skoru ve anomali haritası](gorsel/k6-sek-01.png)

*Şekil 1. PatchCore hattı (`bottle`, giriş 224 × 224). Sayılar kod bölüm 2-4 çıktısındandır: 209 × 28 × 28 = 163 856 yama; çekirdek küme %10 → 16 386.*

**Neden orta seviye öznitelik.** Son blok ImageNet sınıflandırmasına özelleşmiştir ve uzamsal çözünürlüğü kaba kalır: 224 girişte 7×7 ızgara, yani her hücre 32×32 piksel. Küçük bir kusur hücrenin içinde kaybolur. Orta bloklar (blok 2 ve 3) yerel doku ve yapıyı taşır, çözünürlüğü korur (28×28 ve 14×14). Makale iki nedeni söyler: son seviye yerel normal bilgiyi kaybeder ve ImageNet sınıflandırma görevine yanlıdır (§3.1). Ölçüm (Kod bölüm 5a): piksel AUROC blok 4'te 0,9280, blok 2+3'te 0,9835.

**Neden yerel komşuluk.** Tek bir öznitelik haritası konumu, alıcı alanı küçük olduğundan, yerleşimden ve küçük kaymadan etkilenir. Komşu konumların ortalaması alıcı alanı genişletir ve küçük konum sapmalarına dayanıklılık verir, çözünürlüğü düşürmez (Denk. 1-3). Ölçüm (bölüm 5b): *p* = 1 için görüntü AUROC 0,9976; *p* = 3 için 1,0000.

**Neden çekirdek küme.** Banka *N* ile büyür (209 görüntüde 640 MiB). Rastgele alt örnekleme bankanın kapsamını bozar: nadir ama normal bir yama (ör. şişenin altın rengi halkası) bankada kalmazsa test'te yanlış alarm olur. Çekirdek küme "her normal yama seçilmişlerden birine yakın olsun" ister (Denk. 5). Bölüm 3'te %1 banka için kapsama yarıçapı açgözlüde 0,9595, rastgelede 1,6946.

![Altı noktalı iki boyutlu örnekte açgözlü çekirdek küme: A, sonra F, sonra E](gorsel/k6-sek-02.png)

*Şekil 2. Açgözlü çekirdek küme, altı noktalı 2B örnek (elle örnek 2; kod bölüm 0b). Her adımda seçilmemiş noktaların seçilmişlere uzaklığının en büyüğü yarıçaptır. l = 2'de açgözlü yarıçap en iyinin 1,3038 katıdır; sınır 2'dir.*

**Metrikler.** *Görüntü AUROC*: normal ve kusurlu görüntü skorlarının ayrımı. *Piksel AUROC*: bütün piksellerin skoru ile maske. Kusurlu piksel oranı küçüktür (bottle test: 0,07518), bu yüzden büyük kusurlar baskındır. *PRO*: her bağlantılı kusur bölgesinin yüzde kaçının yakalandığı, yanlış pozitif oranı 0,3'e kadar ortalaması; küçük ve büyük bölgeler eşit ağırlıkta sayılır (Matematik 8). *F1 ve eşik*: görüntü başına karar için (Ders 0010).

**Diğer yöntemler.** *PaDiM* (makalede [14]) her yama konumu için bir Gauss (ortalama ve kovaryans) saklar ve Mahalanobis uzaklığı hesaplar; bellek eğitim kümesinin büyüklüğünden bağımsızdır, ama konum başına tek mod varsayar ve konuma sabit bağlıdır. Bu derste sıfırdan yazıldı (Kod bölüm 7). *EfficientAD* öğrenci-öğretmen yaklaşımıyla hafıza bankası kullanmadan milisaniye düzeyi gecikmeyi hedefler; bu ders için ayrılan kaynak notunda yoktur, derste ölçülmedi ve sayı verilmez. *anomalib* bu yöntemleri tek kütüphanede toplar (makale 2202.08341); PatchCore için `KCenterGreedy` bileşeni vardır ve makaledeki örnek `bottle` sınıfında PatchCore eğitir. Kod bölüm 8 anomalib 2.8.0 ile aynı sınıfı çalıştırır.

**Sabit kamera ve video.** Banka yalnız eğitimde görülen normal görünümü kapsar. Işık değişimi, gölge, kamera kayması ya da sahnedeki meşru ama eğitimde görülmeyen değişim bankada karşılık bulamaz ve anomali gibi skorlanır. Bu derste ölçülen: parlaklık, kontrast ve kayma (Kod bölüm 6b). Makale, aynı yöntemi video karelerine (mSTC: sabit kameralı yaya videoları, her beşinci kare) uygular ve anomali denetimi kullanmaz (§4.1); ama bu veride ölçüm yapılmadı. Ek olarak PatchCore yamaları konumdan bağımsız karşılaştırır (Denk. 6): "doğru nesne yanlış yerde" gibi mantıksal anomaliyi, yamaların tek tek normal görünmesi nedeniyle, yapısal olarak yakalayamaz. Çözümler Ders 0041'de ve Aşama 8'de (zamansal tutarlılık, sahne başına banka).

![Dört bottle test görüntüsü: broken_large, broken_small, contamination ve normal; gerçek maske, anomali haritası ve üst üste bindirme](gorsel/k6-sek-03.png)

*Şekil 3. Ana ayarla (blok 2+3, p = 3, çekirdek %10) anomali haritaları. Satırlar: `broken_large` (s = 1,73), `broken_small` (1,73), `contamination` (1,47), normal (0,73). Renk ölçeği dört satırda ortaktır. Haritalar 224 × 224'e büyütülüp Gauss ile yumuşatılmıştır; kusur bölgesi sıcak renk, normal görüntü soğuk renktir.*

![Banka oranına göre piksel AUROC: çekirdek küme ve rastgele alt örnekleme, MVTec bottle](gorsel/k6-sek-04.png)

*Şekil 4. Banka oranına göre piksel AUROC (kod bölüm 5c; 3 tohum; çubuk yok, std en çok 0,0013). Fark yalnız %0,1'de görünür (0,9811 ile 0,9761); %1 ve üstünde iki yöntem de 0,983 civarındadır. `bottle` kolay bir sınıftır; kapsama yarıçapındaki fark (bölüm 3) AUROC'a çok yansımaz.*

### Matematik: adım adım

**Gösterim.** `X_N`: normal eğitim görüntüleri, `N = |X_N|` (209); *ϕ*ⱼ: önceden eğitilmiş ağın *j*. aşama çıkışı; `φ_(i,j) = φ_j(x_i) ∈ ℝ^(c^* × h^* × w^*)`; `φ_(i,j)(h,w) ∈ ℝ^(c^*)`: konum (*h*, *w*)'deki öznitelik; *p*: komşuluk boyu (tek sayı); *s*: adım (kodda 1); `M`: hafıza bankası; `M_C`: çekirdek küme; *d*: yama öznitelik boyu (1024); *d*\*: izdüşüm boyu (128); *b*: ağırlıktaki komşu sayısı (9); ‖·‖: öklid normu. Denklem numaraları PatchCore makalesindendir (arXiv 2106.08265).

#### Matematik 1. Yerel komşuluk ve yama özniteliği (Denk. 1-3, §3.1)

![Türetme kartı: Matematik 1. Yerel komşuluk ve yama özniteliği (Denk. 1-3, §3.1)](gorsel/k6-tur-01.png)

*Türetme kartı: Matematik 1. Yerel komşuluk ve yama özniteliği (Denk. 1-3, §3.1) (adımlar numaralı).*

#### Matematik 2. Son katman neden değil (§3.1)

![Türetme kartı: Matematik 2. Son katman neden değil (§3.1)](gorsel/k6-tur-02.png)

*Türetme kartı: Matematik 2. Son katman neden değil (§3.1) (adımlar numaralı).*

#### Matematik 3. Anomali skoru (Denk. 6, §3.3)

![Türetme kartı: Matematik 3. Anomali skoru (Denk. 6, §3.3)](gorsel/k6-tur-03.png)

*Türetme kartı: Matematik 3. Anomali skoru (Denk. 6, §3.3) (adımlar numaralı).*

#### Matematik 4. Çekirdek küme, 2-yaklaşıklık, rastgele izdüşüm (Denk. 5, Algoritma 1, §3.2)

![Türetme kartı: Matematik 4. Çekirdek küme, 2-yaklaşıklık, rastgele izdüşüm (Denk. 5, Algoritma 1, §3.2)](gorsel/k6-tur-04.png)

*Türetme kartı: Matematik 4. Çekirdek küme, 2-yaklaşıklık, rastgele izdüşüm (Denk. 5, Algoritma 1, §3.2) (adımlar numaralı).*

#### Matematik 5. Yeniden ağırlık (Denk. 7, §3.3)

![Türetme kartı: Matematik 5. Yeniden ağırlık (Denk. 7, §3.3)](gorsel/k6-tur-05.png)

*Türetme kartı: Matematik 5. Yeniden ağırlık (Denk. 7, §3.3) (adımlar numaralı).*

#### Matematik 6. Haritanın büyütülmesi ve yumuşatma (§3.3)

![Türetme kartı: Matematik 6. Haritanın büyütülmesi ve yumuşatma (§3.3)](gorsel/k6-tur-06.png)

*Türetme kartı: Matematik 6. Haritanın büyütülmesi ve yumuşatma (§3.3) (adımlar numaralı).*

#### Matematik 7. AUROC ve piksel AUROC

![Türetme kartı: Matematik 7. AUROC ve piksel AUROC](gorsel/k6-tur-07.png)

*Türetme kartı: Matematik 7. AUROC ve piksel AUROC (adımlar numaralı).*

#### Matematik 8. PRO (makale §4.1; tanım [6]'dan)

![Türetme kartı: Matematik 8. PRO (makale §4.1; tanım [6]'dan)](gorsel/k6-tur-08.png)

*Türetme kartı: Matematik 8. PRO (makale §4.1; tanım [6]'dan) (adımlar numaralı).*

#### Matematik 9. Eşik seçimi ve F1 (Ders 0010)

![Türetme kartı: Matematik 9. Eşik seçimi ve F1 (Ders 0010)](gorsel/k6-tur-09.png)

*Türetme kartı: Matematik 9. Eşik seçimi ve F1 (Ders 0010) (adımlar numaralı).*

#### Matematik 10. Bellek, süre ve karşılaştırma

![Türetme kartı: Matematik 10. Bellek, süre ve karşılaştırma](gorsel/k6-tur-10.png)

*Türetme kartı: Matematik 10. Bellek, süre ve karşılaştırma (adımlar numaralı).*

### Elle örnek

Üç örnek, her ara sayı. Kod bölüm 0 aynı sayıları basar.

**Örnek 1: yerel komşuluk ortalaması (bölüm 0a).** Tek kanal 5×5 harita: satırlar (1, 2, 3, 4, 5), (2, 3, 4, 5, 6), (3, 4, 5, 9, 7), (4, 5, 6, 7, 8), (5, 6, 7, 8, 9); *p* = 3.

![Türetme kartı: ](gorsel/k6-tur-11.png)

*Türetme kartı:  (adımlar numaralı).*

**Örnek 2: açgözlü çekirdek küme (bölüm 0b).** *A*(0, 0), *B*(1, 0), *C*(0, 1), *D*(4, 0), *E*(4, 1), *F*(9, 5); *l* = 3; ilk seçim *A*.

![Türetme kartı: ](gorsel/k6-tur-12.png)

*Türetme kartı:  (adımlar numaralı).*

**Örnek 3: yama skoru ve yeniden ağırlık (bölüm 0c).** Banka {*A*, …, *F*} (yukarıdaki 6 nokta); test yamaları *t*₁ = (0,5; 0,5), *t*₂ = (4; 3), *t*₃ = (8; 5); *b* = 3.

![Türetme kartı: ](gorsel/k6-tur-13.png)

*Türetme kartı:  (adımlar numaralı).*

### Kod: sıfırdan ve ölçüm

Dosya: `asama-5/kod/0040_patchcore.py`. Çalıştırma (GPU kilidi ve bellek kapısıyla):

```
asama-5\.venv-gpu\Scripts\python.exe araclar\gpu_calistir.py asama-5\.venv-gpu\Scripts\python.exe -X utf8 asama-5\kod\0040_patchcore.py > asama-5\kod\cikti\0040_cikti.txt
```

**Ortam.** torch 2.15.0 (cu132), timm 1.0.31 (`wide_resnet50_2.tv_in1k`, ImageNet, dondurulmuş), anomalib 2.8.0, lightning 2.6.6, scikit-learn, SciPy. Tohum sabit. Tepe GPU belleği 4,26 GiB, toplam süre 297 s (anomalib dahil). Veri: `asama-5/veri/mvtec_0040/bottle`; 256 × 256 yeniden boyut, 224 × 224 merkez kırpma, ImageNet normalizasyonu, artırma yok (makale §4.1).

**Not.** Ders 0039'daki `k_merkez` modül düzeyinde deney çalıştıran bir dosyada durduğundan içe aktarılamadı; aynı algoritma, izdüşümlü ve yalnız mesafe-karesi güncellemesiyle `acgozlu_cekirdek` olarak yeniden yazıldı. anomalib, bu makinede önce yoktu; `pip install anomalib` ile kuruldu (torch sürümü değişmedi).

**Fonksiyonlar.**

- `yerel_ortalama`, `yama_ozniteligi`: Matematik 1 (Denk. 1-4).
- `acgozlu_cekirdek`, `kapsama_yaricapi`: Matematik 4 (Denk. 5, Algoritma 1).
- `en_yakin_komsu`, `goruntu_skoru`: Matematik 3 ve 5 (Denk. 6-7).
- `harita_olustur`: Matematik 6. `auroc_gpu`, `pro_skoru`, `f1_en_iyi`: Matematik 7-9.
- `degerlendir`: bir banka ve test yamalarından bütün ölçümleri çıkarır.

**1. Yama özniteliği (Matematik 1).**

```
def yerel_ortalama(f, p):
    """Denk. 1-3: f (N,C,h,w) -> her konumda p x p komşuluğun ortalaması (adım 1, aynı çözünürlük).
    Kenarlarda sıfır dolgu ve bölen p*p (torch varsayılanı)."""
    if p == 1:
        return f
    return F.avg_pool2d(f, kernel_size=p, stride=1, padding=p // 2)

def yama_ozniteligi(feats, katmanlar, p=3, d=1024, bs=16):
    """feats: {ad: (N,C,h,w)}. Her katman: komşuluk ortalaması; sonra ilk (en yüksek çözünürlüklü) katmanın
    boyutuna çift doğrusal büyütme; kanalda birleştirme; d verilmişse kanal ekseninde uyarlamalı ortalama ile d'ye indirme.
    Görüntü gruplarıyla işler (bellek). Dönüş: (N,h,w,D)."""
    h, w = feats[katmanlar[0]].shape[-2:]
    N = feats[katmanlar[0]].shape[0]
    out = None
    for s in range(0, N, bs):
        parca = []
        for k in katmanlar:
            g = yerel_ortalama(feats[k][s:s + bs], p)
            if g.shape[-2:] != (h, w):
                g = F.interpolate(g, size=(h, w), mode="bilinear", align_corners=False)
            parca.append(g)
        z = torch.cat(parca, 1).permute(0, 2, 3, 1)       # (b,h,w,sum C)
        if d is not None and z.shape[-1] != d:
            z = F.adaptive_avg_pool1d(z.reshape(-1, 1, z.shape[-1]), d).reshape(-1, h, w, d)
        if out is None:
            out = torch.empty(N, h, w, z.shape[-1], device=z.device)
        out[s:s + bs] = z
    return out
```

**2. Açgözlü çekirdek küme ve kapsama yarıçapı (Matematik 4).** `mind` karesel uzaklıkları tutar; ‖*a* − *b*‖² = ‖*a*‖² − 2*a*·*b* + ‖*b*‖² ile her adım bir matris-vektör çarpımıdır (`argmax` GPU'da kalır, eşzamanlama yok).

```
def acgozlu_cekirdek(M, l, proj=128, seed=0):
    """Algoritma 1: açgözlü minimaks çekirdek küme (Denk. 5'in açgözlü yaklaşıklığı), rastgele izdüşümlü.
    M (n,D) GPU. proj=None: izdüşümsüz. Dönüş: seçilen indeksler (l,)"""
    g = torch.Generator().manual_seed(seed)
    if proj is not None and proj < M.shape[1]:
        P = (torch.randn(M.shape[1], proj, generator=g) / math.sqrt(proj)).to(M.device)
        Z = M @ P
    else:
        Z = M
    n = len(Z)
    ilk = int(torch.randint(n, (1,), generator=g))
    sec = torch.empty(l, dtype=torch.long, device=M.device)
    sec[0] = ilk
    z2 = (Z ** 2).sum(1)
    mind = (z2 - 2 * Z @ Z[ilk] + z2[ilk]).clamp_min_(0)
    for i in range(1, l):
        j = torch.argmax(mind)
        sec[i] = j
        mind = torch.minimum(mind, (z2 - 2 * Z @ Z[j] + z2[j]).clamp_min_(0))
    return sec

def kapsama_yaricapi(M, S, chunk=8192):
    """Denk. 5 hedefi: max_{m in M} min_{n in S} ||m-n||_2 (tam uzayda)."""
    r = 0.0
    for s in range(0, len(M), chunk):
        r = max(r, float(torch.cdist(M[s:s + chunk], S).min(1).values.max()))
    return r
```

**3. Skor ve yeniden ağırlık (Matematik 3, 5).**

```
def en_yakin_komsu(Q, M, chunk=1024):
    """Q (n,D), M (m,D) -> en yakın uzaklık (n,), indeks (n,)"""
    ds, ix = [], []
    for s in range(0, len(Q), chunk):
        d = torch.cdist(Q[s:s + chunk], M)
        v, i = d.min(1)
        ds.append(v); ix.append(i)
    return torch.cat(ds), torch.cat(ix)

def goruntu_skoru(Q, s_yama, ix, M, b=9, yeniden=True):
    """Q (N,hw,D) test yamaları, s_yama (N,hw) en yakın komşu uzaklığı, ix (N,hw) en yakın bankadaki indeks.
    Denk. 6: s* = max yama uzaklığı. Denk. 7: ağırlık w = 1 - exp(s*) / sum_{m in Nb(m*)} exp(||m_test* - m||)."""
    N = Q.shape[0]
    smax, jmax = s_yama.max(1)
    if not yeniden:
        return smax
    out = torch.empty(N, device=Q.device)
    for n in range(N):
        mt = Q[n, jmax[n]]
        mstar = M[ix[n, jmax[n]]]
        nb = torch.cdist(mstar[None], M)[0].topk(b, largest=False).indices        # m*'ın kendisi dahil b en yakın
        dj = torch.cdist(mt[None], M[nb])[0].double()
        w = 1.0 - 1.0 / torch.exp(dj - smax[n].double()).sum()                    # exp(s*)/sum exp(d_j), kararlı biçim
        out[n] = (w * smax[n].double()).float()
    return out
```

**4. Harita ve metrikler (Matematik 6-9).**

```
def harita_olustur(s_yama, h, w, boy, sigma=4.0):
    """(N,hw) -> (N,boy,boy): çift doğrusal büyütme + Gauss yumuşatma (sigma=4)."""
    m = s_yama.reshape(-1, 1, h, w)
    m = F.interpolate(m, size=(boy, boy), mode="bilinear", align_corners=False)
    ks = int(8 * sigma + 1) | 1
    ax = torch.arange(ks, device=m.device, dtype=torch.float32) - ks // 2
    g = torch.exp(-ax ** 2 / (2 * sigma ** 2)); g = g / g.sum()
    m = F.pad(m, (ks // 2,) * 4, mode="reflect")
    m = F.conv2d(m, g.view(1, 1, 1, ks))
    m = F.conv2d(m, g.view(1, 1, ks, 1))
    return m[:, 0]

def auroc_gpu(skor, poz):
    """Sıralama toplamı (Mann-Whitney) ile AUROC; bağsız varsayım (kayan nokta skorlarında)."""
    skor = skor.reshape(-1).double(); poz = poz.reshape(-1)
    sira = torch.empty(len(skor), dtype=torch.float64, device=skor.device)
    o = torch.argsort(skor)
    sira[o] = torch.arange(1, len(skor) + 1, dtype=torch.float64, device=skor.device)
    P = int(poz.sum()); Nn = len(skor) - P
    return float((sira[poz].sum() - P * (P + 1) / 2) / (P * Nn))

def pro_skoru(harita, maske, fpr_max=0.3, n=1000):
    """PRO (Bergmann ve ark.): bölge başına örtüşme oranının, YP oranı 0..fpr_max aralığında eğri altı alanı (fpr_max'a bölünmüş).
    Bağlantılı bileşenler: 8 komşuluk. Eşikler: normal piksel skorlarının kuantilleri (YP oranı tam ızgarada)."""
    H = harita.cpu().numpy(); Mk = maske.cpu().numpy()
    neg = np.sort(H[~Mk]); M = len(neg)
    fprs = np.linspace(0, fpr_max, n + 1)
    t = neg[np.clip(np.ceil((1 - fprs) * M).astype(int) - 1, 0, M - 1)]
    oran = []
    for i in range(len(H)):
        if not Mk[i].any():
            continue
        lab, k = ndimage.label(Mk[i], structure=np.ones((3, 3)))
        for r in range(1, k + 1):
            v = np.sort(H[i][lab == r])
            oran.append(1 - np.searchsorted(v, t, side="right") / len(v))
    pro = np.mean(oran, 0)
    return float(np.trapezoid(pro, fprs) / fpr_max), len(oran)

def f1_en_iyi(skor, y):
    """Görüntü düzeyi: F1 en büyük eşik; o eşikteki yanlış sınıflama sayısı (YP+YN). y: 1 = anomali."""
    p, r, t = precision_recall_curve(y, skor)
    f1 = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-12, None)
    i = int(np.argmax(f1))
    tahmin = skor >= t[i]
    return float(f1[i]), float(t[i]), int((tahmin != y.astype(bool)).sum())
```

**5. Değerlendirme çevrimi.**

```
def degerlendir(M, Q_, h, w, boy=224, yeniden=True, b=9, maske=pozitif_piksel, pro=False):
    """M banka; Q_ (83,hw,D). Dönüş sözlüğü."""
    t0 = zaman()
    s_y, ix = en_yakin_komsu(Q_.reshape(-1, Q_.shape[-1]), M)
    s_y = s_y.reshape(Q_.shape[0], -1); ix = ix.reshape(Q_.shape[0], -1)
    sg = goruntu_skoru(Q_, s_y, ix, M, b=b, yeniden=yeniden)
    sure = (zaman() - t0) / Q_.shape[0] * 1000
    hr = harita_olustur(s_y, h, w, boy)
    r = dict(img=roc_auc_score(y, sg.cpu().numpy()), pix=auroc_gpu(hr, maske), sure=sure, skor=sg.cpu().numpy(), harita=hr, s_yama=s_y)
    if pro:
        r["pro"], r["nbolge"] = pro_skoru(hr, maske)
    return r
```

**0. Elle örnekler.** Çıktı, Elle örnek bölümündeki sayılardır.

```
=== 0. Elle örnekler (oyuncak sayılar) ===
--- 0a. Yerel komşuluk ortalaması (Denk. 1-3), p=3, tek kanal, 5x5 öznitelik haritası
merkez (2,2) komşuluğu (satır 1-3, sütun 1-3): [[3, 4, 5], [4, 5, 9], [5, 6, 7]] toplam 48 ortalama 48/9 = 5.3333
avg_pool2d (p=3) merkez: 5.3333
köşe (0,0): komşuluk [[1,2],[2,3]] toplam 8; bölen 9 (sıfır dolgu) -> 0.8889 ; bölen 4 olsaydı -> 2.0
--- 0b. Açgözlü çekirdek küme, 2B, 6 nokta, l=3 (Denk. 5 hedefi: kapsama yarıçapı)
başlangıç A=(0,0); min uzaklıklar: ['A:0.0000', 'B:1.0000', 'C:1.0000', 'D:4.0000', 'E:4.1231', 'F:10.2956']
adım 1: en uzak -> F; güncel min uzaklıklar: ['A:0.0000', 'B:1.0000', 'C:1.0000', 'D:4.0000', 'E:4.1231', 'F:0.0000'] | yarıçap 4.1231
adım 2: en uzak -> E; güncel min uzaklıklar: ['A:0.0000', 'B:1.0000', 'C:1.0000', 'D:1.0000', 'E:0.0000', 'F:0.0000'] | yarıçap 1.0000
açgözlü seçim: ['A', 'F', 'E'] yarıçap 1.0000
--- l=2 için (açgözlü: A, F)
  açgözlü {A, F} yarıçap 4.1231; kaba kuvvet en iyi ['B', 'F'] yarıçap 3.1623; oran 1.3038 (sınır: 2)
l=3: kaba kuvvet en iyi 3'lü: ['A', 'D', 'F'] yarıçap 1.0000; açgözlü/en iyi = 1.0000 (sınır: 2)
--- 0c. Skor ve yeniden ağırlık (Denk. 6-7), b=3: banka 6 nokta (üstteki), test yamaları 3 nokta
test-banka uzaklık matrisi (satır: test yaması; sütun A..F):
   [0.7071, 0.7071, 0.7071, 3.5355, 3.5355, 9.6177]
   [5.0, 4.2426, 4.4721, 3.0, 2.0, 5.3852]
   [9.434, 8.6023, 8.9443, 6.4031, 5.6569, 1.0]
yama skorları s (en yakın komşu uzaklığı): [0.7071, 2.0, 1.0] ; en yakın: ['A', 'E', 'F']
s* = max = 2.0000 (test yaması 2); m* = E
m*'a en yakın 3 (kendisi dahil): ['E', 'D', 'B']
test yaması - komşu uzaklıkları: [2.0, 3.0, 4.2426] exp: [7.3891, 20.0855, 69.5914]
w = 1 - exp(s*)/toplam = 1 - 7.3891/97.0660 = 0.9239; s = w s* = 1.8478
```

**1-2. Veri ve öznitelik.**

```
=== 1. Veri: MVTec AD bottle ===
eğitim (yalnız normal): 209; test: 83 = good 20, broken_large 20, broken_small 22, contamination 21
görüntü (3, 224, 224); anomali pikseli oranı (test, tüm pikseller): 0.07518; anomalili görüntülerde: 0.09905
anomali bileşeni sayısı (8 komşuluk): 68

=== 2. Öznitelik: WideResNet-50 (timm wide_resnet50_2.tv_in1k), blok 2-3-4 ===
  l2: eğitim (209, 512, 28, 28)  -> yama ızgarası 28x28, kanal 512
  l3: eğitim (209, 1024, 14, 14)  -> yama ızgarası 14x14, kanal 1024
  l4: eğitim (209, 2048, 7, 7)  -> yama ızgarası 7x7, kanal 2048
omurga ileri geçiş: 2.9 ms/görüntü (toplu 16), 7.5 ms/görüntü (tek tek)
yama özniteliği: (209, 28, 28, 1024)  -> tam banka M: (163856, 1024) = 640 MiB (float32)
  (209 görüntü x 784 yama = 163856; boyut: l2 512 + l3 1024 = 1536 -> d=1024)
```

**3. Çekirdek küme.** Kapsama yarıçapı tam uzayda (1024 boyut) ölçülür; açgözlü seçim izdüşümlü uzayda yapılmış olsa bile.

```
=== 3. Çekirdek küme: Denk. 5 hedefi, rastgele izdüşüm, rastgele alt örnekleme ===
n = 163856; %1 -> l = 1639
  açgözlü, izdüşümsüz (d*=1024)  : seçim   5.94 s, kapsama yarıçapı (tam uzayda) 0.8686
  açgözlü, d*=128                : seçim   1.04 s, kapsama yarıçapı (tam uzayda) 0.9595
  açgözlü, d*=16                 : seçim   0.40 s, kapsama yarıçapı (tam uzayda) 1.0284
  rastgele, aynı l          : kapsama yarıçapı 1.6946 (3 deneme: 1.6200, 1.8401, 1.6237)
  (kıyas: tek nokta (ilk yama) ile kapsama yarıçapı 3.2823)
  banka noktasının çekirdeğe uzaklığı: açgözlü(d*=128) ort 0.6314, maks 0.9595; rastgele ort 0.5204, maks 1.6200
```

**4. Ana yapılandırma** (blok 2+3, *p* = 3, *d* = 1024, çekirdek %10, *d*\* = 128, *b* = 9).

```
=== 4. Ana yapılandırma: blok 2+3, p=3, d=1024, çekirdek %10 (d*=128), b=9 ===
banka 16386 yama (64 MiB), seçim süresi 9.95 s
görüntü AUROC 1.0000 | piksel AUROC 0.9835 | PRO(YP<=0,3) 0.9296 (68 bölge) | skorlama 3.87 ms/görüntü (omurga hariç)
F1-optimal eşik (test üzerinde, iyimser): eşik 1.0583, F1 1.0000, yanlış sınıflama 0/83
tür başına görüntü skoru ort ± std:
   good           0.7107 ± 0.0555  (en küçük 0.6058, en büyük 0.8136)
   broken_large   1.7895 ± 0.1039  (en küçük 1.5627, en büyük 1.9597)
   broken_small   1.7255 ± 0.1593  (en küçük 1.4050, en büyük 2.0714)
   contamination  1.5676 ± 0.3209  (en küçük 1.0583, en büyük 2.1824)
doğrulama: piksel AUROC sklearn 0.983469 vs GPU sıralama 0.983469 (fark 1.22e-09); 1.0 s
yeniden ağırlık KAPALI: görüntü AUROC 1.0000; yanlış sınıflama 0; açık: 1.0000; 0
ağırlık w = s/s*: en küçük 0.8938, ortalama 0.8997, en büyük 0.9089; [1-1/b, 1) = [0.8889, 1)
```

**5. Ablasyonlar.** 5a katman, 5b komşuluk, 5c çekirdek oranı (çekirdek küme ve rastgele, 3 tohum). Her ayarda tek tohum ortalaması; bank oranı %100'de tek deney.

```
=== 5. Ablasyonlar (çekirdek %10, d*=128, tohum 0; AUROC görüntü / piksel) ===
--- 5a. Katman seçimi (p=3)
  blok 2         ızgara 28x28, D=1024, banka  16386: görüntü 1.0000 piksel 0.9872
  blok 3         ızgara 14x14, D=1024, banka   4096: görüntü 1.0000 piksel 0.9747
  blok 4 (son)   ızgara  7x 7, D=1024, banka   1024: görüntü 0.9929 piksel 0.9280
  blok 2+3       ızgara 28x28, D=1024, banka  16386: görüntü 1.0000 piksel 0.9835
  blok 3+4       ızgara 14x14, D=1024, banka   4096: görüntü 0.9905 piksel 0.9281
--- 5b. Komşuluk boyu p (blok 2+3)
  p=1: görüntü 0.9976 piksel 0.9826
  p=3: görüntü 1.0000 piksel 0.9835
  p=5: görüntü 1.0000 piksel 0.9792
--- 5c. Çekirdek oranı: çekirdek küme ve rastgele alt örnekleme, 3 tohum (ort ± std)
oran | banka | yöntem | görüntü AUROC | piksel AUROC | skorlama ms/görüntü | seçim s (ort) | bellek MiB
100.0% | 163856 | tam      | 1.0000 ± 0.0000 | 0.9835 ± 0.0000 |   30.15 |   0.00 |   640.1
 25.0% |  40964 | çekirdek | 1.0000 ± 0.0000 | 0.9835 ± 0.0000 |    7.89 |  25.26 |   160.0
 25.0% |  40964 | rastgele | 1.0000 ± 0.0000 | 0.9836 ± 0.0000 |    7.99 |   0.00 |   160.0
 10.0% |  16386 | çekirdek | 1.0000 ± 0.0000 | 0.9834 ± 0.0001 |    3.23 |  10.10 |    64.0
 10.0% |  16386 | rastgele | 1.0000 ± 0.0000 | 0.9835 ± 0.0001 |    3.21 |   0.00 |    64.0
  1.0% |   1639 | çekirdek | 1.0000 ± 0.0000 | 0.9830 ± 0.0001 |    1.04 |   0.99 |     6.4
  1.0% |   1639 | rastgele | 0.9987 ± 0.0010 | 0.9832 ± 0.0001 |    1.12 |   0.00 |     6.4
  0.1% |    164 | çekirdek | 1.0000 ± 0.0000 | 0.9811 ± 0.0005 |    1.17 |   0.11 |     0.6
  0.1% |    164 | rastgele | 0.9796 ± 0.0120 | 0.9761 ± 0.0013 |    0.88 |   0.00 |     0.6
```

**4b. PRO, F1 ve yanlış sınıflama.**

```
=== 4b. Ana ayarlar: PRO, F1-optimal eşik, yanlış sınıflama (tohum 0) ===
ayar | görüntü AUROC | piksel AUROC | PRO | F1 | yanlış/83
tam banka     | 1.0000 | 0.9835 | 0.9301 | 1.0000 | 0
çekirdek %10  | 1.0000 | 0.9835 | 0.9296 | 1.0000 | 0
çekirdek %1   | 1.0000 | 0.9828 | 0.9265 | 1.0000 | 0
rastgele %1   | 1.0000 | 0.9831 | 0.9307 | 1.0000 | 0
```

**6. Eşik ve duyarlılık.**

```
=== 6. Eşik seçimi ve duyarlılık ===
--- 6a. Eşik: 20 eğitim görüntüsü doğrulama normali olarak ayrılır; banka kalan 189'dan (çekirdek %10)
  eşik = doğrulama normallerinin en büyüğü  0.9961: test yanlış alarm 0/20, kaçan anomali 0/63
  eşik = ortalama + 3 std                   0.9594: test yanlış alarm 0/20, kaçan anomali 0/63
  doğrulama skorları: ort 0.7202, std 0.0797, en küçük 0.6123, en büyük 0.9961; test normal ort 0.7188, test anomali ort 1.6990
--- 6b. Işık ve kayma duyarlılığı: 20 normal test görüntüsü; banka: 209 görüntüden çekirdek %10; eşik: bölüm 4'ün F1-optimal eşiği
  F1-optimal eşik 1.0583
  özgün                             : skor ort 0.7107 (en büyük 0.8136); eşik üstü (yanlış alarm) 0/20
  parlaklık x0.7                    : skor ort 1.1432 (en büyük 1.1667); eşik üstü (yanlış alarm) 20/20
  parlaklık x1.3                    : skor ort 0.7824 (en büyük 0.8798); eşik üstü (yanlış alarm) 0/20
  kontrast x0.7 (ortalamaya doğru)  : skor ort 1.0166 (en büyük 1.0307); eşik üstü (yanlış alarm) 0/20
  kayma 8 px sağa                   : skor ort 1.6420 (en büyük 1.7408); eşik üstü (yanlış alarm) 20/20
  kayma 16 px sağa                  : skor ort 1.8533 (en büyük 1.9267); eşik üstü (yanlış alarm) 20/20
```

**7. PaDiM** (sıfırdan; konum başına Gauss, Mahalanobis).

```
def padim_oznitelik(FE_):
    z = yama_ozniteligi(FE_, ["l2", "l3"], 1, None)       # (N,h,w,1536), komşuluk ortalaması yok
    return z
Zp = padim_oznitelik(FE); Zpq = padim_oznitelik(FT)
kan = torch.from_numpy(np.random.default_rng(0).choice(Zp.shape[-1], 100, replace=False)).to(cihaz)
Zp = Zp[..., kan].reshape(len(Zp), -1, 100); Zpq = Zpq[..., kan].reshape(len(Zpq), -1, 100)    # (N,hw,100)
mu = Zp.mean(0)                                               # (hw,100)
xc = (Zp - mu).permute(1, 0, 2)                               # (hw,N,100)
cov = xc.transpose(1, 2) @ xc / (len(Zp) - 1) + 0.01 * torch.eye(100, device=cihaz)
icov = torch.linalg.inv(cov)
dq = (Zpq - mu).permute(1, 0, 2)                              # (hw,83,100)
maha = torch.sqrt(torch.einsum("pnd,pde,pne->pn", dq, icov, dq).clamp_min(0)).T   # (83,hw)
hr = harita_olustur(maha, H0, W0, 224)
sg_p = maha.max(1).values.cpu().numpy()
```

```
=== 7. PaDiM (sıfırdan): konum başına Gauss + Mahalanobis; blok 2+3, 100 rastgele kanal ===
PaDiM (kendi): görüntü AUROC 0.9873 | piksel AUROC 0.9776 | PRO 0.9416 | yanlış sınıflama 2/83
  model belleği: ortalama 0.30 MiB + ters kovaryans 29.91 MiB (konum sayısıyla, eğitim sayısından bağımsız)
  (bölüm 7 sonu tepe GPU belleği 4.26 GiB)
```

**8. anomalib karşılaştırması.** Önce kendi PatchCore'um anomalib'in ayarına yaklaştırıldı (256 × 256, kırpma yok, *d* = 1536 indirgemesiz, çekirdek %10, *b* = 9); sonra anomalib 2.8.0 `Patchcore` aynı sınıfta eğitildi ve sınandı.

```
anomalib_sonuc = None
try:
    import logging, warnings
    warnings.filterwarnings("ignore")
    logging.getLogger("lightning.pytorch").setLevel(logging.ERROR)
    import anomalib
    from lightning.pytorch import seed_everything
    from anomalib.data import MVTecAD
    from anomalib.engine import Engine
    from anomalib.models import Patchcore
    seed_everything(0, verbose=False)
    dm = MVTecAD(root=VERI.parent, category="bottle", train_batch_size=16, eval_batch_size=16, num_workers=0)
    mdl = Patchcore(backbone="wide_resnet50_2", layers=("layer2", "layer3"), pre_trained=True, coreset_sampling_ratio=0.1, num_neighbors=9)
    eng = Engine(default_root_dir=str(CIKTI / "0040_anomalib"), accelerator="gpu", devices=1, logger=False, enable_progress_bar=False, enable_model_summary=False)
    tt = time.time(); eng.fit(model=mdl, datamodule=dm); t_fit = time.time() - tt
    tt = time.time(); res = eng.test(model=mdl, datamodule=dm, verbose=False); t_test = time.time() - tt
    anomalib_sonuc = res[0]
    print(f"anomalib {anomalib.__version__} Patchcore(wide_resnet50_2, layer2+layer3, çekirdek %10, b=9): bellek bankası {tuple(mdl.model.memory_bank.shape)}")
    print("  " + ", ".join(f"{k} {v:.4f}" for k, v in anomalib_sonuc.items()))
    print(f"  eğitim (Lightning dahil) {t_fit:.1f} s; test turu {t_test:.1f} s")
except Exception as e:                                                      # noqa
    print("anomalib çalıştırılamadı:", type(e).__name__, str(e)[:300])
```

```
=== 8. 256x256 (kırpmasız), d=1536 (indirgemesiz) ile kendi PatchCore; anomalib PatchCore ===
kendi PatchCore (256, kırpma yok, ızgara 32x32, D=1536, banka 21401 / 214016, çekirdek %10): görüntü AUROC 1.0000 | piksel AUROC 0.9871
anomalib 2.8.0 Patchcore(wide_resnet50_2, layer2+layer3, çekirdek %10, b=9): bellek bankası (21401, 1536)
  image_AUROC 1.0000, image_F1Score 0.9920, pixel_AUROC 0.9856, pixel_F1Score 0.7260
  eğitim (Lightning dahil) 36.8 s; test turu 6.2 s
```

**9. Şekiller.** Betik üç PNG yazar: `0040_anomali_haritalari.png` (Şekil 3), `0040_cekirdek_orani.png` (oran eğrileri), `0040_oyuncak_cekirdek.png` (2B oyuncakta açgözlü ve rastgele seçim).

```
=== 9. Şekiller ===
2B oyuncak (1500 + 300 + 60 nokta, l=30): kapsama yarıçapı açgözlü 1.1082, rastgele 2.7330; kümelere düşen seçim sayısı açgözlü [22, 6, 2], rastgele [26, 3, 1]
PNG: 0040_anomali_haritalari.png, 0040_cekirdek_orani.png, 0040_oyuncak_cekirdek.png
tepe GPU belleği (torch ayrılan): 4.26 GiB; toplam süre 297 s
```

#### Ölçüm yorumu

- **Sonuç, doygun bir sınıfta.** Ana ayarda görüntü AUROC 1,0000, F1 1,0000, yanlış sınıflama 0/83; piksel AUROC 0,9835; PRO 0,9296. Normal skorların en büyüğü 0,8136, kusurlu skorların en küçüğü 1,0583. Makale, 15 sınıf ortalamasında 99,0 ve piksel için 98,1 verir (PatchCore−10%, Tablo 1-2); tek sınıf ve farklı veri kopyası olduğundan bu sayılarla doğrudan karşılaştırma yapılmaz.
- **Çekirdek küme, hız ve bellek getirir, doğruluk kaybettirmez.** Tam banka, %10, %1: piksel AUROC 0,9835, 0,9835, 0,9828; PRO 0,9301, 0,9296, 0,9265. Süre 30,15, 3,23, 1,04 ms/görüntü; bellek 640, 64, 6,4 MiB. Seçim ek maliyettir: %10 için 10,10 s, %25 için 25,26 s (*l* ile doğrusal).
- **Çekirdek küme ile rastgele fark, kapsama yarıçapında net, AUROC'ta yalnız uçta.** %1'de kapsama yarıçapı 0,9595 ile 1,6946; piksel AUROC 0,9830 ile 0,9832, görüntü AUROC 1,0000 ile 0,9987 (± 0,0010). %0,1'de fark ortaya çıkar: görüntü 1,0000 ile 0,9796 ± 0,0120, piksel 0,9811 ile 0,9761. Makalenin bulgusuyla (çekirdek küme rastgeleden iyidir, özellikle küçük bankada) uyumlu; ancak %1'de bu sınıfta fark ölçülemedi.
- **Son katman kötü.** Blok 4: piksel 0,9280; blok 3+4: 0,9281; blok 2+3: 0,9835; blok 2 tek başına: 0,9872; blok 3: 0,9747. Bu sınıfta blok 2 tek başına blok 2+3'ten iyi çıktı; makale blok 2+3'ü genel seçim olarak alır (15 sınıf); bu sınıf bunu doğrulamak için fazla kolaydır. Blok 2 tek başına kullanıldığında 512'den 1024'e uyarlamalı havuzlama kanalları yineler (kodun her yapılandırmada *d* = 1024 kullanmasının sonucu).
- **Komşuluk.** *p* = 1: görüntü 0,9976, piksel 0,9826; *p* = 3: 1,0000, 0,9835; *p* = 5: 1,0000, 0,9792. Küçük fark: *p* = 3 en iyi, ama *p* = 5 piksel haritayı bulanıklaştırır.
- **Yeniden ağırlık.** *w* ∈ [0,8938; 0,9089]; görüntü AUROC değişmedi. Bu sınıfta katkısı ölçülemedi.
- **Eşik.** Test üzerinde F1-optimal 1,0583 (en küçük kusurlu skoruna eşit); 189 görüntülük bankada 20 doğrulama normalinin en büyüğü 0,9961 ve ort + 3 std 0,9594; üç eşikte de test 0 yanlış alarm, 0 kaçan. Normal ve kusurlu aralığı (0,81-1,06 dolayı) bu sınıfta geniştir; zor sınıfta aynı sonuç beklenmez.
- **Işık ve kayma.** Eşik 1,0583. Özgün: 0/20 yanlış alarm. Parlaklık ×0,7: ortalama skor 1,1432, 20/20 yanlış alarm; parlaklık ×1,3: 0,7824, 0/20; kontrast ×0,7: 1,0166, 0/20 (eşiğe yakın); 8 piksel kayma: 1,6420, 20/20; 16 piksel: 1,8533, 20/20. Kayma, görüntü kenarında sarmalanma ve kenar dolgusu etkisi de taşır; nedeni ayrıştırılmadı. Sonuç: bankada olmayan normal değişim anomali olarak skorlanır.
- **PaDiM.** Görüntü 0,9873 (2 yanlış), piksel 0,9776, PRO 0,9416. PatchCore'un piksel AUROC'u yüksek (0,9835), PRO'su düşük (0,9296): sıralama metriğe göre değişti. PaDiM'in belleği 30,2 MiB ve eğitim sayısından bağımsız. Makalenin tüm sınıf ortalaması: PRO 93,5 (PatchCore(-10%)) ve 92,1 (PaDiM); bu tek sınıfta tersi çıktı.
- **anomalib.** Aynı sınıf ve benzer ayar: kendi kodum görüntü 1,0000, piksel 0,9871; anomalib 1,0000, 0,9856 (piksel F1 0,7260, görüntü F1 0,9920). Banka boyutu ikisinde 21401 × 1536. Piksel AUROC farkı (0,0015): rastgele başlangıç ve izdüşüm, harita yumuşatma çekirdeği ve değerlendirme ayrıntıları farklı olabilir; ayrıştırılmadı. Anomalib eğitimi (Lightning dahil) 36,8 s, 83 görüntülük test 6,2 s.
- **2B oyuncak.** 1500 + 300 + 60 noktada 30 seçim: kapsama yarıçapı açgözlü 1,1082, rastgele 2,7330; en küçük kümeye açgözlü 2, rastgele 1 nokta seçti. Çekirdek küme küçük kümeyi kaçırmaz (makale Şekil 3 aynı gözlemi gösterir).

### Sık yapılan hatalar

**Hata 1: En derin katmanı almak.** Belirti: görüntü skoru iyi, harita kaba ve yanlış yerde. Neden: blok 4'te 224 girişte yalnız 7 × 7 ızgara vardır, her hücre 32 × 32 piksel; öznitelik ImageNet sınıflarına yanlıdır. Ölçüm: piksel AUROC blok 4'te 0,9280, blok 2+3'te 0,9835; görüntü AUROC 0,9929 (kolay sınıfta saklar). Düzeltme: blok 2 ve 3'ü birleştir; piksel metriğini her zaman raporla.

**Hata 2: Çekirdek kümeyi görüntü AUROC'unda sınamak.** Belirti: "rastgele de aynı sonucu veriyor, çekirdek küme boşuna". Neden: bottle doygun; bankanın kapsama farkı büyük ama görüntü AUROC 1,0000'a tavan yapar. Ölçüm: %1'de kapsama yarıçapı 0,9595 (çekirdek) ve 1,6946 (rastgele); AUROC aynı. %0,1'de görüntü AUROC 1,0000 ile 0,9796 ± 0,0120. Düzeltme: kapsama yarıçapını ve uç oranları (%0,1) ölç; zor sınıf ekle.

**Hata 3: Eşiği test setinde seçip F1 raporlamak.** Belirti: "F1 1,0000" ama canlıda yanlış alarm ya da kaçırma. Neden: F1-optimal eşik, test kusurunun skoruna oturur. Ölçüm: eşik 1,0583, en küçük test kusurunun skoruna eşit; normalin en büyüğü 0,8136. Düzeltme: banka dışı doğrulama normallerinden seç (max ya da ort + 3 std); beklenen yanlış alarm oranı 1/(*n*ᵥ + 1); test'te bir kez ölç.

**Hata 4: Tek bir metrikle sıralamak.** Belirti: PatchCore PaDiM'den "iyi", ama bölgeleri PaDiM daha iyi yakalıyor. Neden: piksel AUROC piksel ağırlıklıdır, PRO bölge ağırlıklıdır; kusurlu piksel oranı %7,5. Ölçüm: piksel AUROC 0,9835 ve 0,9776, PRO 0,9296 ve 0,9416 (PatchCore ve PaDiM). Düzeltme: görüntü AUROC, piksel AUROC, PRO ve yanlış alarm oranını birlikte raporla.

**Hata 5: Sabit kamerada ışık ve kayma değişimini görmezden gelmek.** Belirti: gün batımında ya da kamera çarpmasından sonra bütün kareler alarm. Neden: banka yalnız eğitimde görülen normali kapsar; yeni normal, uzak yama olur. Ölçüm: 20 normal görüntüde parlaklık ×0,7 → 20/20 yanlış alarm; 8 piksel kayma → 20/20 (kenarda sarmalanma etkisi karışık); parlaklık ×1,3 → 0/20. Düzeltme: eğitim kümesine ışık değişimini kat, ışığı normalleştir, kaymayı hizala; eşiği her kamerada doğrula.

**Hata 6: Yeniden ağırlığı büyük bir iyileştirme sanmak.** Belirti: Denk. 7'ye ayrı bir hat ayırmak. Neden: *w* ∈ [1 − 1/*b*, 1); *b* = 9'da ölçek en çok %11 değişir. Ölçüm: *w* 0,8938-0,9089; görüntü AUROC ve yanlış sınıflama açık ve kapalıda aynı. Düzeltme: hesap ucuzdur; ama kazancı kendi verinde ölç, varsayma.

**Hata 7: İki gerçeklemenin aynı sayıyı vermesini beklemek.** Belirti: anomalib ile kendi kodun arasında piksel AUROC farkı. Neden: rastgele başlangıç ve izdüşüm, yumuşatma çekirdeği, değerlendirme çözünürlüğü, normalleştirme ayrıntıları. Ölçüm: kendi kodum piksel 0,9871, anomalib 0,9856 (aynı banka boyutu 21401 × 1536). Düzeltme: farkı tohum ve ayrıntı payı olarak not et; kıyası tek ayarda yap.

**Hata 8: Banka belleğini sabit sanmak.** Belirti: eğitim kümesi büyüyünce çıkarım yavaşlar, bellek tükenir. Neden: `|M| = N h^* w^*`. Ölçüm: 209 görüntü, 163 856 yama, 640 MiB, 30,15 ms/görüntü; %10 ile 64 MiB, 3,23 ms. PaDiM sabit 30,2 MiB. Düzeltme: çekirdek küme oranını ve eğitim kare sayısını bütçeyle birlikte seç (Ders 0041 bunu tarar).

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Denk. 7'deki ağırlık `w = 1 − exp(s^*)/Σ_(m∈N_b(m^*))exp‖m^(test,*)−m‖`, *m*\* kendisi kümede olmak üzere *b* = 5 için en az kaç olabilir?

a) 0,20

b) 0,80

c) 0,50

d) 0,96

**Soru 2.** 100 normal görüntü, 224 × 224 giriş, blok 2 ızgarası 28 × 28, öznitelik boyu *d* = 1024 (float32). %1 çekirdek küme kaç yama ve yaklaşık kaç MiB tutar?

a) 78 400 yama; 306 MiB

b) 7 840 yama; 30,6 MiB

c) 784 yama; 3,06 MiB

d) 784 yama; 30,6 MiB

**Soru 3.** Tek boyutlu noktalar {0, 1, 5, 6, 12}, ilk seçim 0, *l* = 3 için açgözlü çekirdek küme: seçilenler ve son kapsama yarıçapı?

a) 12 ve 6; yarıçap 1

b) 12 ve 5; yarıçap 1

c) 6 ve 12; yarıçap 6

d) 1 ve 5; yarıçap 2

**Soru 4.** Hangi durumda piksel AUROC yüksek, PRO düşük kalabilir?

a) Anomali haritası bulanık olduğunda, çünkü PRO bulanıklığı cezalandırmaz.

b) Görüntü AUROC 1,0000 olduğunda, çünkü PRO görüntü düzeyidir.

c) Yanlış alarm oranı 0 olduğunda, çünkü PRO yanlış alarmı sayar.

d) Büyük kusurlar iyi yakalanıp çok sayıda küçük kusur kaçırıldığında.

**Soru 5.** 20 doğrulama normalinin skorunun en büyüğü eşik seçildi. Skorlar bağsız ve değiştirilebilir ise yeni bir normal görüntünün yanlış alarm olasılığı beklenen olarak nedir?

a) 1/20

b) 1/21

c) 1/40

d) 20/21

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

### Kendin yap

1. **Görüntü AUROC ve F1 eşiği.** Normal skorlar {0,61; 0,70; 0,81}, kusurlu skorlar {0,75; 1,50; 1,90}. AUROC, F1-optimal eşik, o eşikteki F1 ve yanlış sınıflama sayısı nedir?

**Cevap:**

9 çiftten kusurlu 0,75 iki normalden büyük (0,61; 0,70), 0,81'den küçük: 2; 1,50 ve 1,90 üç normalden büyük: 3 + 3. Toplam 8; AUROC = 8/9 = 0,8889. Eşik 0,75: *TP* = 3, *FP* = 1 (0,81), *FN* = 0; *F*₁ = 6/(6 + 1 + 0) = 0,8571; yanlış sınıflama 1. Eşik 1,50: *TP* = 2, *FN* = 1, *FP* = 0; *F*₁ = 4/5 = 0,8. Eşik 0,81: *TP* = 2, *FN* = 1, *FP* = 1: *F*₁ = 4/6 = 0,6667. Eşik 0,61: *TP* = 3, *FP* = 3: 6/9 = 0,6667. En iyi eşik 0,75.

```
import numpy as np
from sklearn.metrics import roc_auc_score, precision_recall_curve
s = np.array([0.61, 0.70, 0.81, 0.75, 1.50, 1.90]); y = np.array([0, 0, 0, 1, 1, 1])
print(round(roc_auc_score(y, s), 4))                                    # 0.8889
p, r, t = precision_recall_curve(y, s)
f1 = 2 * p[:-1] * r[:-1] / (p[:-1] + r[:-1]); i = f1.argmax()
print(t[i], round(f1[i], 4), int(((s >= t[i]) != y.astype(bool)).sum()))   # 0.75 0.8571 1
```

1. **Bellek ve maliyet.** 50 normal görüntü, 28×28 ızgara, *d* = 1024, %1 çekirdek küme. Tam banka boyutu, çekirdek küme boyutu, çekirdek bellek (MiB) ve görüntü başına en yakın komşu çarpma-toplama sayısı?

**Cevap:**

Tam banka 50·784 = 39 200; çekirdek round(0,01·39 200) = 392. Bellek 392·1024·4 = 1 605 632 bayt = 1,5313 MiB. Arama: 784·392·1024 = 314 703 872 (3,15·10⁸); tam bankada 784·39 200·1024 = 3,15·10¹⁰, 100 kat fazla.

```
n = 50 * 784; l = round(n * 0.01)
print(n, l, l * 1024 * 4 / 2**20, 784 * l * 1024)   # 39200 392 1.53125 314703872
```

1. **Yeniden ağırlık.** *b* = 9, *s*\* = 1,2. (a) Dokuz komşunun hepsi test yamasına 1,2 uzaklıkta; (b) biri 1,2, sekizi 3,2 uzaklıkta. Her durumda *w* ve *s* nedir? Hangisi nadir normal yamaya karşılık gelir?

**Cevap:**

(a) Toplam Σₖ exp(*d*ₖ − *s*\*) = 9·1 = 9; *w* = 1 − 1/9 = 0,8889; *s* = 0,8889·1,2 = 1,0667. (b) 1 + 8 exp(2) = 1 + 8·7,3891 = 60,113; *w* = 1 − 1/60,113 = 0,9834; *s* = 1,18. (b), *m*\*'ın komşularının uzak olduğu (seyrek) durumdur: nadir normal yama; skor daha az küçülür.

```
import math
def w(dj, s): return 1 - 1 / sum(math.exp(d - s) for d in dj)
print(round(w([1.2] * 9, 1.2), 4), round(1.2 * w([1.2] * 9, 1.2), 4))   # 0.8889 1.0667
dj = [1.2] + [3.2] * 8; print(round(w(dj, 1.2), 4), round(1.2 * w(dj, 1.2), 4))   # 0.9834 1.18
```

## Konu 7: Proje: anomalib ile PatchCore

### Önce hatırla

Ön koşul: [Ders 0040](0040-anomali-tespiti-patchcore.html) (PatchCore), [Aşama 2, Ders 0010](../../asama-2/lessons/0010-siniflandirma-metrikleri.html) (F1, AUROC) ve [Aşama 2, Ders 0011](../../asama-2/lessons/0011-veri-sizintisi-dogru-bolme.html) (test setinin seçime karışmaması). Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 ([Ders 0040](0040-anomali-tespiti-patchcore.html)): Banka kaç satırdır ve çekirdek küme oranı *r* bellek ile skorlama süresini nasıl değiştirir?

**Soru 2.** Soru 2 ([Ders 0010](../../asama-2/lessons/0010-siniflandirma-metrikleri.html)): F1'i TP, FP, FN ile yaz. Eşiği neden test setinde seçmeyiz?

**Soru 3.** Soru 3 ([Ders 0040](0040-anomali-tespiti-patchcore.html), Kod bölüm 6): Ders 0040'ta parlaklığı 0,7 ile çarpmak 20 normal görüntünün kaçını yanlış alarm yaptı ve neden?

### Neden gerekli

- **"Kaç normal kare toplayayım?" ilk soru.** Etiketleme yok ama çekim, saklama ve banka büyür. Ölçüm sonucu: bu sınıfta piksel AUROC n = 25'ten sonra 0,9874 ile 0,9877 arasında kalır; bütçe n = 25-50'de doyar (Kod bölüm 3).
- **Doğrulama olmadan sayı anlamsızdır.** Ders 0040 eşiği test üzerinde seçti ve F1 1,0000 çıktı. Burada eşik doğrulamada seçilir, testte bir görüntü kaçar ve F1 0,9885 olur. Bu gerçekçi sayıdır.
- **İki gerçekleme aynı sayıyı vermez.** anomalib ve kendi kodun aynı altkümede piksel F1 0,7455 ve 0,7256 verir; ham skor ölçeği yaklaşık 20 kat farklıdır (eşik 1,972 ve 37,203). Farkı bulmak ve açıklamak mühendislik işidir (Kod bölüm 5b).
- **Üretimde yanlış alarm pahalıdır.** Işık ve gölge, nominal ölçümde görünmez ve hat kurulunca devreye girer. Yarı düzlem gölgede 20 normal görüntünün 20'si alarm verdi; artırımlı bankada 0 (Kod bölüm 6).
- **Çıkarım bütçesi.** Tam banka (n = 200, %100) görüntü başına 65,27 ms skorlama ve 1200,0 MiB; %10: 7,52 ms ve 120,0 MiB; %1: 1,56 ms ve 12,0 MiB. Hat bütçesine göre bir satır seçilir.

### Sezgi

**Proje sorusu.** Sabit bir kameradan yalnız normal kareler var. Kaç kareyle, hangi çekirdek küme oranıyla, hangi eşikle çalışmaya başlarsın ve bu seçimin yanlış alarm, kaçan anomali, süre ve bellek karşılığı nedir? Bu derste kamera yerine MVTec AD `bottle` sınıfı kullanılır: 209 normal eğitim, 83 test karesi (20 normal, 63 anomali; her anomaliye maske vardır). Kendi kameranda aynı betik, klasör düzeni (`train/good`, `test/<tür>`, `ground_truth/<tür>`) korunarak çalışır.

**Protokol.** Test karelerinin yaklaşık %30'u, tür başına yuvarlanarak, doğrulama olur (`broken_large` 6, `broken_small` 7, `contamination` 6, `good` 6): 25 kare, 6 normal ve 19 anomali. Kalan 58 kare test olur: 14 normal ve 44 anomali. İki küme kesişmez. Eşik doğrulamada seçilir; test bir kez ölçülür. Eğitim altkümeleri sabit bir rastgele sıralamanın ilk *n* karesidir (iç içe); üç ayrı sıralama (tohum) kullanılır.

![Proje hattı: 209 normal eğitim karesinden n kare seçilir ve banka kurulur; 83 test karesi 25 doğrulama ve 58 test karesine bölünür; eşik doğrulamada seçilir, test bir kez ölçülür](gorsel/k7-sek-01.png)

*Şekil 1. Proje hattı. Sayılar Kod bölüm 1 çıktısındandır: eğitim 209; doğrulama 25 (6 normal + 19 anomali); test 58 (14 + 44); kesişim 0. Tarama ekseni: *n* ∈ {10, 25, 50, 100, 200} ve çekirdek küme oranı *r*.*

**Neden iç içe altküme.** *n* büyüdükçe bankaya yalnız yeni satırlar eklenir. Tam bankada bir yamanın en yakın komşu uzaklığı, bankaya satır eklenince artamaz. Yani *n* arttıkça normal skorlar düşer; ama kusurlu yamaların skoru da düşer. Önemli olan ikisinin ayrımıdır. Şekil 2 bunu ölçer.

![Tam banka ve iç içe altkümelerde ortalama skorlar eğitim kare sayısına göre](gorsel/k7-sek-02.png)

*Şekil 2. Tam banka, iç içe altküme (tohum 0). *n* = 10 → 200: normal yama skoru ortalaması 0,6692 → 0,5512; kusurlu görüntünün normal pikselinde harita ortalaması 0,8261 → 0,7202; kusur pikselinde 2,6211 → 2,5067. Kusur / normal piksel oranı 3,173 → 3,481: ayrım küçük ama tek yönde artar. Değerler Kod bölüm 3 monotonluk denetimindendir.*

**Piksel F1 neden AUROC'tan düşük.** Piksel AUROC 0,9877; piksel F1 0,7450. Aynı harita, farklı soru: AUROC her piksel çiftinin sırasını sayar; F1 bir eşikte tahmin maskesinin gerçek maskeyle örtüşmesini ölçer. Test piksellerinin yalnız %5,329'u kusurludur; yanlış pozitif piksel sayısı, doğru pozitif sayısına çabuk yetişir. Harita Gauss ile yumuşatıldığından kusur sınırı da bulanıktır. Bu yüzden F1 daha sert bir ölçüttür (Matematik 5).

**Işık ve gölge.** Banka, eğitimde görülen normali tutar. Gölge ya da ışık değişimi normal bir sahneyi bankadan uzaklaştırır. Çare iki yönlüdür: (i) eğitim karelerini ışık ve gölge artırımıyla çoğalt, (ii) eşiği ve oranı her yeni kamerada yeniden doğrula. Şekil 3, ölçülen haritaları gösterir.

![Üç satır: broken_small ve contamination için n=10 ve n=200 anomali haritaları; yarı düzlem gölgeli normal görüntü için düz ve artırımlı banka haritaları](gorsel/k7-sek-03.png)

*Şekil 3. Anomali haritaları (renk ölçeği ortak). Üst iki satır: `broken_small` ve `contamination`, *n* = 10 ve *n* = 200 bankası; harita iki bankada da kusuru gösterir, *n* = 200'de arka plan biraz daha sakindir. Alt satır: yarı düzlem gölgeli normal görüntü; düz *n* = 50 bankası köşelerde yüksek skor (3,54) verir, artırımlı banka 1,53 verir.*

![Eğitim kare sayısına göre görüntü AUROC, piksel AUROC ve piksel F1; kendi PatchCore ve anomalib](gorsel/k7-sek-04.png)

*Şekil 4. Eğitim kare sayısına göre görüntü AUROC, piksel AUROC ve piksel F1. Mavi: kendi PatchCore, 3 altküme tohumu (ortalama ± std); kırmızı kesikli: anomalib (tohum 0 altkümesi). Görüntü AUROC n = 25'ten sonra 1,0000'a tavan yapar; piksel ölçütleri n = 50'de doyar. Piksel F1'de anomalib sistematik olarak daha düşük (Kod bölüm 5b nedenini inceler).*

![Çekirdek küme oranına göre banka belleği, skorlama süresi, piksel AUROC ve piksel F1](gorsel/k7-sek-05.png)

*Şekil 5. Çekirdek küme oranı (n = 200; 2 tohum): banka belleği, skorlama süresi ve doğruluk. Bellek ve süre oranla doğrusal düşer; doğruluk %10'dan %1'e hemen hemen aynı kalır, %0,1'de piksel AUROC 0,9855 ve piksel F1 0,7333'e düşer.*

### Matematik: adım adım

**Gösterim.** *N* = 209: normal eğitim kare sayısı; *n*: bankaya alınan kare sayısı; *h*\**w*\* = 32·32 = 1024: kare başına yama; *D* = 1536: yama öznitelik boyu (blok 2 + blok 3: 512 + 1024); *r*: çekirdek küme oranı; *l*: çekirdek küme satır sayısı; *s*(*x*): görüntü skoru; *S*(*x*)(*u*, *v*): piksel skoru; `τ_g`, *τ*ₚ: görüntü ve piksel eşiği; `V`: doğrulama kümesi (25), `T`: test kümesi (58). PatchCore denklem numaraları makaledendir (arXiv 2106.08265); anomalib için arXiv 2202.08341.

#### Matematik 1. Banka boyutu, bellek ve maliyet (Denk. 4-5, §3.1-3.2)

![Türetme kartı: Matematik 1. Banka boyutu, bellek ve maliyet (Denk. 4-5, §3.1-3.2)](gorsel/k7-tur-01.png)

*Türetme kartı: Matematik 1. Banka boyutu, bellek ve maliyet (Denk. 4-5, §3.1-3.2) (adımlar numaralı).*

#### Matematik 2. Banka büyüdükçe skor azalır (Denk. 6)

![Türetme kartı: Matematik 2. Banka büyüdükçe skor azalır (Denk. 6)](gorsel/k7-tur-02.png)

*Türetme kartı: Matematik 2. Banka büyüdükçe skor azalır (Denk. 6) (adımlar numaralı).*

#### Matematik 3. Doğrulamada eşik, testte tek ölçüm (Ders 0010, Ders 0011)

![Türetme kartı: Matematik 3. Doğrulamada eşik, testte tek ölçüm (Ders 0010, Ders 0011)](gorsel/k7-tur-03.png)

*Türetme kartı: Matematik 3. Doğrulamada eşik, testte tek ölçüm (Ders 0010, Ders 0011) (adımlar numaralı).*

#### Matematik 4. AUROC, sıralama toplamı (Ders 0010; Ders 0040, Matematik 7)

![Türetme kartı: Matematik 4. AUROC, sıralama toplamı (Ders 0010; Ders 0040, Matematik 7)](gorsel/k7-tur-04.png)

*Türetme kartı: Matematik 4. AUROC, sıralama toplamı (Ders 0010; Ders 0040, Matematik 7) (adımlar numaralı).*

#### Matematik 5. Piksel F1 ve piksel eşiği

![Türetme kartı: Matematik 5. Piksel F1 ve piksel eşiği](gorsel/k7-tur-05.png)

*Türetme kartı: Matematik 5. Piksel F1 ve piksel eşiği (adımlar numaralı).*

#### Matematik 6. İki gerçeklemeyi aynı çerçevede karşılaştırmak (anomalib makalesi)

![Türetme kartı: Matematik 6. İki gerçeklemeyi aynı çerçevede karşılaştırmak (anomalib makalesi)](gorsel/k7-tur-06.png)

*Türetme kartı: Matematik 6. İki gerçeklemeyi aynı çerçevede karşılaştırmak (anomalib makalesi) (adımlar numaralı).*

#### Matematik 7. Işık ve gölge: eşik de n ile oynar

![Türetme kartı: Matematik 7. Işık ve gölge: eşik de n ile oynar](gorsel/k7-tur-07.png)

*Türetme kartı: Matematik 7. Işık ve gölge: eşik de n ile oynar (adımlar numaralı).*

### Elle örnek

Üç örnek, her ara sayı. Kod bölüm 0 aynı sayıları basar.

**Örnek 1: AUROC, sıralama toplamından (bölüm 0a).** Normal skorlar 0,6; 0,7; 0,8; 0,9; anomali skorları 0,85; 1,2; 1,5.

![Türetme kartı: ](gorsel/k7-tur-08.png)

*Türetme kartı:  (adımlar numaralı).*

**Örnek 2: eşik doğrulamada, test tek ölçüm (bölüm 0b).** Doğrulama normal {0,60; 0,70; 0,75; 0,95}, anomali {0,85; 1,10; 1,30; 1,60}.

![Türetme kartı: ](gorsel/k7-tur-09.png)

*Türetme kartı:  (adımlar numaralı).*

**Örnek 3: piksel F1 ve banka belleği (bölüm 0c, 0d).**

![Türetme kartı: ](gorsel/k7-tur-10.png)

*Türetme kartı:  (adımlar numaralı).*

### Kod: tarama betiği

Dosya: `asama-5/kod/0041_anomalib_proje.py`. Tek komut (GPU kilidi ve bellek kapısıyla), çıktı dosyaya yazılır:

```
asama-5\.venv-gpu\Scripts\python.exe araclar\gpu_calistir.py asama-5\.venv-gpu\Scripts\python.exe -X utf8 asama-5\kod\0041_anomalib_proje.py > asama-5\kod\cikti\0041_cikti.txt
```

**Ortam.** torch 2.15.0 (cu132), timm 1.0.31, anomalib 2.8.0, lightning 2.6.6, scikit-learn, SciPy. Tohum sabit (altküme sıralamaları 100, 101, 102; seçim tohumu = sıralama numarası; anomalib `seed_everything(0)`). Veri: `asama-5/veri/mvtec_0040/bottle` (Ders 0040'ta kurulan kopya; CC BY-NC-SA 4.0). Tepe GPU belleği 5,80 GiB; toplam süre 340 s.

**Ders 0040 kodu içe aktarılır.** `0040_patchcore.py` modül düzeyinde deney çalıştırdığından normal `import` deneyi yeniden koşturur. Bu yüzden dosyayı `ast` ile ayrıştırıp yalnız izinli işlev tanımlarını (`yama_ozniteligi`, `acgozlu_cekirdek`, `en_yakin_komsu`, `goruntu_skoru`, `harita_olustur`, `auroc_gpu` ve veri yardımcıları) yürütürüz. Yeniden yazma yoktur; Ders 0040'ta düzeltme yapılırsa bu ders de alır.

```
def ders40_yukle():
    izin = {"yerel_ortalama", "yama_ozniteligi", "acgozlu_cekirdek", "kapsama_yaricapi", "en_yakin_komsu",
            "goruntu_skoru", "harita_olustur", "auroc_gpu", "liste", "goruntu_oku", "maske_oku", "kirp", "normalle"}
    ortak = {"ORT", "STD"}
    kaynak = (KOK / "0040_patchcore.py").read_text(encoding="utf-8")
    ns = {"math": math, "torch": torch, "F": F, "np": np, "Image": Image, "ndimage": ndimage, "Path": Path,
          "precision_recall_curve": precision_recall_curve}
    for dugum in ast.parse(kaynak).body:
        ad = dugum.name if isinstance(dugum, ast.FunctionDef) else (
            dugum.targets[0].id if isinstance(dugum, ast.Assign) and isinstance(dugum.targets[0], ast.Name) else None)
        if ad in izin or ad in ortak:
            exec(compile(ast.Module([dugum], []), "0040_patchcore.py", "exec"), ns)
    return ns
```

**Ölçütler (Matematik 3, 5).** `esik_f1`: doğrulamada aday eşikler, en büyük F1 kümesinin ortancası. `piksel_esik`: 4096 kutulu histogramla piksel eşiği. `f1_skor`: TP, FP, FN ve F1.

```
def f1_skor(y, tahmin):
    tp = int(((tahmin == 1) & (y == 1)).sum()); fp = int(((tahmin == 1) & (y == 0)).sum()); fn = int(((tahmin == 0) & (y == 1)).sum())
    return 2 * tp / max(2 * tp + fp + fn, 1), tp, fp, fn

def esik_f1(skor, y):
    """Görüntü eşiği (doğrulamada): ardışık farklı skorların orta noktaları aday; F1 en büyük aday kümesinin ortancası.
    Tahmin: skor >= eşik -> anomali. Dönüş: (eşik, doğrulama F1)."""
    u = np.unique(skor)
    aday = np.r_[u[0] - 1e-6, (u[:-1] + u[1:]) / 2, u[-1] + 1e-6]
    f = np.array([f1_skor(y, (skor >= a).astype(int))[0] for a in aday])
    en = np.flatnonzero(f >= f.max() - 1e-12)
    return float(aday[en[len(en) // 2]]), float(f.max())

def piksel_esik(H, Mk, kutu=4096):
    """Piksel eşiği: 4096 kutulu histogramla her adayda TP, FP, FN; F1 = 2TP/(2TP+FP+FN). Dönüş (eşik, F1)."""
    hi = float(H.max())
    poz = torch.histc(H[Mk].float(), bins=kutu, min=0, max=hi)
    neg = torch.histc(H[~Mk].float(), bins=kutu, min=0, max=hi)
    tp = poz.flip(0).cumsum(0).flip(0).double(); fp = neg.flip(0).cumsum(0).flip(0).double()
    fn = poz.sum().double() - tp
    f1 = 2 * tp / (2 * tp + fp + fn).clamp_min(1)
    i = int(f1.argmax())
    return hi * i / kutu, float(f1[i])
```

**Banka, skorlama, ölçüt.** `banka_al`: iç içe altkümeden banka (`oran < 1` ise açgözlü çekirdek küme; Ders 0040'ın `acgozlu_cekirdek`'i, *d*\* = 128). `skorla`: en yakın komşu, görüntü skoru (Denk. 6-7, *b* = 9), harita, ms/görüntü. `olc`: eşikler `V` üzerinde seçilir; sonuçlar `T` üzerinde, tek sefer.

```
def banka_al(idx, oran, tohum_=0, ozn=ZE):
    """İndekslerden tam banka; oran<1 ise açgözlü çekirdek küme. Dönüş (M, seçim süresi s, tam banka satırı)."""
    M = ozn[torch.as_tensor(idx, device=cihaz)].reshape(-1, D)
    n_tam = len(M)
    if oran >= 1.0:
        return M, 0.0, n_tam
    t = zaman()
    sec = acgozlu_cekirdek(M, int(n_tam * oran), 128, seed=tohum_)
    Mc = M[sec]
    return Mc, zaman() - t, n_tam

def skorla(M, Q=QT):
    """Q (83,hw,D) -> görüntü skoru (83,), harita (83,256,256), yama skoru (83,hw), ms/görüntü."""
    t0 = zaman()
    s_y, ix = en_yakin_komsu(Q.reshape(-1, D), M)
    s_y = s_y.reshape(len(Q), -1); ix = ix.reshape(len(Q), -1)
    sg = goruntu_skoru(Q, s_y, ix, M, b=9, yeniden=True)
    ms = (zaman() - t0) / len(Q) * 1000
    return sg, harita_olustur(s_y, H0, W0, BOY), s_y, ms

def olc(sg, H, Vx=V, Tx=T):
    """Eşikler doğrulamada seçilir; test bölümünde tek ölçüm. Dönüş sözlüğü."""
    s = sg.detach().cpu().numpy() if torch.is_tensor(sg) else sg
    ei, _ = esik_f1(s[Vx], y[Vx])
    f1i, tp, fp, fn = f1_skor(y[Tx], (s[Tx] >= ei).astype(int))
    auc_i = float(roc_auc_score(y[Tx], s[Tx]))
    vt = torch.from_numpy(Vx).to(cihaz); tt_ = torch.from_numpy(Tx).to(cihaz)
    ep, _ = piksel_esik(H[vt], MK[vt])
    Ht, Mt = H[tt_], MK[tt_]
    tp_ = int(((Ht >= ep) & Mt).sum()); fp_ = int(((Ht >= ep) & ~Mt).sum()); fn_ = int(((Ht < ep) & Mt).sum())
    f1p = 2 * tp_ / max(2 * tp_ + fp_ + fn_, 1)
    _, f1p_orak = piksel_esik(Ht, Mt)
    return dict(auc_i=auc_i, f1_i=f1i, ya=fp, ka=fn, auc_p=auroc_gpu(Ht, Mt), f1_p=f1p, f1_p_orak=f1p_orak, esik_i=ei, esik_p=ep)
```

**Tarama döngüsü (bölüm 3).** *n* ∈ {10, 25, 50, 100, 200}, üç altküme tohumu, çekirdek %10.

```
NLER = [10, 25, 50, 100, 200]
SONUC = {}
sure_n = {}
for n in NLER:
    for s in range(3):
        idx = PERM[s][:n]
        M, ts_, ntam = banka_al(idx, 0.1, tohum_=s)
        sg, H, s_y, ms = skorla(M)
        r = olc(sg, H)
        r.update(banka=len(M), mib=len(M) * D * 4 / 2**20, secim=ts_, ms=ms)
        SONUC[(n, s)] = r
        if s == 0:
            SONUC[(n, "sg")] = sg.cpu().numpy(); SONUC[(n, "H")] = H.cpu()
        del M, H
    rr = [SONUC[(n, s)] for s in range(3)]
    ort = lambda k: float(np.mean([a[k] for a in rr]))
    print(f"n={n:3d} banka {rr[0]['banka']:6d} ({rr[0]['mib']:6.1f} MiB), seçim {ort('secim'):5.1f} s, skorlama {ort('ms'):5.2f} ms/görüntü | görüntü AUROC {ort('auc_i'):.4f} F1 {ort('f1_i'):.4f} (YA {ort('ya'):.1f}/14, KA {ort('ka'):.1f}/44) | piksel AUROC {ort('auc_p'):.4f} F1 {ort('f1_p'):.4f} (test-en-iyi {ort('f1_p_orak'):.4f})", flush=True)
```

**anomalib (bölüm 5).** Her *n* için eğitim altkümesi, sabit bağlarla (`os.link`) MVTec düzeninde geçici bir klasöre kurulur; `MVTecAD` veri modülü, `Patchcore` modeli (`post_processor=False`, `evaluator=False`), `Engine.fit` ve `Engine.predict` kullanılır. Ham skor ve harita alınır; ölçütler yukarıdaki `olc` ile hesaplanır (aynı `V`, `T`). Geçici klasör silinir.

```
    def baglan(kaynak, hedef):
        hedef.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(kaynak, hedef)
        except OSError:
            shutil.copy2(kaynak, hedef)

    print(f"anomalib {anomalib.__version__}; Patchcore(wide_resnet50_2, layer2+layer3, çekirdek %10, b=9); post_processor ve evaluator kapalı (ham skor)")
    for n in NLER:
        kok = GECICI / f"n{n}"
        if kok.exists():
            shutil.rmtree(kok)
        b = kok / "bottle"
        for i in PERM[0][:n]:
            baglan(egit_yol[i], b / "train" / "good" / egit_yol[i].name)
        for p in test_yol:
            baglan(p, b / "test" / p.parent.name / p.name)
            if p.parent.name != "good":
                m = VERI / "ground_truth" / p.parent.name / (p.stem + "_mask.png")
                baglan(m, b / "ground_truth" / p.parent.name / m.name)
        seed_everything(0, verbose=False)
        dm = MVTecAD(root=kok, category="bottle", train_batch_size=16, eval_batch_size=16, num_workers=0)
        mdl = Patchcore(backbone="wide_resnet50_2", layers=("layer2", "layer3"), pre_trained=True, coreset_sampling_ratio=0.1,
                        num_neighbors=9, post_processor=False, evaluator=False, visualizer=False)
        eng = Engine(default_root_dir=str(GECICI / "kayit"), accelerator="gpu", devices=1, logger=False,
                     enable_progress_bar=False, enable_model_summary=False)
        tt = time.time(); eng.fit(model=mdl, datamodule=dm); t_fit = time.time() - tt
        dm.setup("test")
        tt = time.time(); out = eng.predict(model=mdl, dataloaders=dm.test_dataloader()); t_pred = time.time() - tt
        sg = np.zeros(len(test_yol), np.float32); Hh = torch.zeros(len(test_yol), BOY, BOY)
        say = 0
        anahtar = {a: i for i, a in enumerate(ad)}
        for bt in out:
            for j, yol in enumerate(bt.image_path):
                k = anahtar[f"{Path(yol).parent.name}/{Path(yol).name}"]
                sg[k] = float(bt.pred_score[j]); Hh[k] = bt.anomaly_map[j].reshape(BOY, BOY).float().cpu(); say += 1
        assert say == len(test_yol), say
        r = olc(sg, Hh.to(cihaz))
        mb = tuple(mdl.model.memory_bank.shape)
        r.update(banka=mb[0], mib=mb[0] * mb[1] * 4 / 2**20, fit=t_fit, ms=t_pred / len(test_yol) * 1000)
        ANOM[n] = r
        ANOM[(n, "H")] = Hh; ANOM[(n, "sg")] = sg
        print(f"  n={n:3d}: banka {mb}, {r['mib']:.1f} MiB, eğitim (Lightning dahil) {t_fit:.1f} s, çıkarım (veri yükleme dahil) {r['ms']:.1f} ms/görüntü | görüntü AUROC {r['auc_i']:.4f} F1 {r['f1_i']:.4f} (YA {r['ya']}/14, KA {r['ka']}/44) | piksel AUROC {r['auc_p']:.4f} F1 {r['f1_p']:.4f} (test-en-iyi {r['f1_p_orak']:.4f})", flush=True)
        del eng, mdl, dm, out
```

**Işık ve gölge (bölüm 6).** Artırımda gölge açısı ve kaydırması rastgele çekilir; testteki yarı düzlem gölgeler aynı aileden, farklı parametrelidir.

```
def golge_yari(X, aci, kayma, gucu=0.55, yumusak=8.0):
    """Yarı düzlem gölgesi: yumuşak kenarlı (sigmoid), taraf: konum·(cos,sin) < kayma."""
    yy, xx = torch.meshgrid(torch.arange(BOY, dtype=torch.float32), torch.arange(BOY, dtype=torch.float32), indexing="ij")
    c = (xx - BOY / 2) * math.cos(aci) + (yy - BOY / 2) * math.sin(aci)
    m = torch.sigmoid((kayma - c) / yumusak)
    return (X * (1 - m * (1 - gucu))).clamp(0, 1)

def artirim(X, s):
    """Eğitim artırımı: x0.7, x1.3 ve rastgele yarı düzlem gölgesi (açı rastgele, kayma -60..60, güç 0.55). Testteki yarı düzlem gölgeleri aynı aile; parametreleri çekilenlerden biri değil."""
    g = np.random.RandomState(500 + s)
    gol = torch.stack([golge_yari(X[i:i + 1], float(g.uniform(0, 2 * math.pi)), float(g.uniform(-60, 60)))[0] for i in range(len(X))])
    return torch.cat([X, parlaklik(X, 0.7), parlaklik(X, 1.3), gol])
```

#### Çıktı (gerçek çalıştırma)

**Bölüm 0. Elle örneklerin kodla doğrulaması.**

```
=== 0. Elle örnekler (oyuncak sayılar) ===
--- 0a. AUROC = sıralama toplamından: normal 4, anomali 3 görüntü
sıralı skorlar (sıra: skor, sınıf): [(1, 0.6, 'N'), (2, 0.7, 'N'), (3, 0.8, 'N'), (4, 0.85, 'A'), (5, 0.9, 'N'), (6, 1.2, 'A'), (7, 1.5, 'A')]
anomali sıra toplamı R = 17; U = R - 3*4/2 = 11; çift sayımı (anomali > normal) = 11 / 12; AUROC = 11/12 = 0.9167; sklearn 0.9167
--- 0b. Eşik doğrulamada seçilir, testte tek ölçüm
doğrulama skorları: [0.6, 0.7, 0.75, 0.95, 0.85, 1.1, 1.3, 1.6] etiket: [0, 0, 0, 0, 1, 1, 1, 1]
  eşik 0.6000: TP 4 FP 4 FN 0 F1 = 2*4/(2*4+4+0) = 0.6667
  eşik 0.6500: TP 4 FP 3 FN 0 F1 = 2*4/(2*4+3+0) = 0.7273
  eşik 0.7250: TP 4 FP 2 FN 0 F1 = 2*4/(2*4+2+0) = 0.8000
  eşik 0.8000: TP 4 FP 1 FN 0 F1 = 2*4/(2*4+1+0) = 0.8889
  eşik 0.9000: TP 3 FP 1 FN 1 F1 = 2*3/(2*3+1+1) = 0.7500
  eşik 1.0250: TP 3 FP 0 FN 1 F1 = 2*3/(2*3+0+1) = 0.8571
  eşik 1.2000: TP 2 FP 0 FN 2 F1 = 2*2/(2*2+0+2) = 0.6667
  eşik 1.4500: TP 1 FP 0 FN 3 F1 = 2*1/(2*1+0+3) = 0.4000
  eşik 1.6000: TP 0 FP 0 FN 4 F1 = 2*0/(2*0+0+4) = 0.0000
seçilen eşik (en büyük F1 kümesinin ortancası) = 0.8000, doğrulama F1 = 0.8889
test (tek ölçüm): TP 3 FP 2 FN 1; F1 = 2*3/(2*3+2+1) = 0.6667
--- 0c. Piksel F1: 3x3 harita, eşik 0.5
tahmin maskesi [[0, 0, 1], [0, 1, 1], [0, 1, 0]]; gerçek [[0, 0, 0], [0, 1, 1], [0, 1, 0]]; TP 3 FP 1 FN 0; F1 = 2*3/(2*3+1+0) = 0.8571
--- 0d. Banka belleği: n görüntü x 32x32 yama x D=1536 x 4 bayt x oran
  n=50, oran 1.0: 51200 yama -> 51200 satır x 1536 x 4 B = 300.0 MiB
  n=50, oran 0.1: 51200 yama -> 5120 satır x 1536 x 4 B = 30.0 MiB
  n=200, oran 1.0: 204800 yama -> 204800 satır x 1536 x 4 B = 1200.0 MiB
  n=200, oran 0.1: 204800 yama -> 20480 satır x 1536 x 4 B = 120.0 MiB
```

**Bölüm 1-2. Veri ve öznitelik.** 209 / 25 / 58 bölünmesi; 32×32 ızgara; omurga 3,1 ms/görüntü (toplu).

```
=== 1. Veri: MVTec AD bottle; doğrulama / test bölünmesi ===
eğitim (yalnız normal): 209; test dosyası: 83 = good 20, broken_large 20, broken_small 22, contamination 21
doğrulama 25 (normal 6, anomali 19); test 58 (normal 14, anomali 44); kesişim 0
görüntü (3, 256, 256); anomali piksel oranı: doğrulama 0.06825, test 0.05329

=== 2. Öznitelik: WideResNet-50 (timm wide_resnet50_2.tv_in1k), blok 2+3, p=3, D=1536 ===
eğitim özniteliği (209, 32, 32, 1536), test (83, 32, 32, 1536); yama ızgarası 32x32 = 1024 yama/görüntü, D = 1536
omurga + yama öznitelik: 3.1 ms/görüntü (toplu 16), 5.6 ms/görüntü (tek tek)
```

**Bölüm 3. Eğitim kare sayısı taraması.** Üç tablo (doğruluk, süre-bellek) ve monotonluk denetimi. Görüntü ölçütleri 58 test karesinde; bir kare *F*₁'i yaklaşık 0,004, AUROC'u 1/616 kadar oynatır.

```
=== 3. Eğitim kare sayısı taraması (kendi PatchCore, çekirdek %10, 3 altküme tohumu; doğrulamada eşik, testte tek ölçüm) ===
n= 10 banka   1024 (   6.0 MiB), seçim   0.3 s, skorlama  1.55 ms/görüntü | görüntü AUROC 0.9973 F1 0.9808 (YA 0.3/14, KA 1.3/44) | piksel AUROC 0.9872 F1 0.7372 (test-en-iyi 0.7403)
n= 25 banka   2560 (  15.0 MiB), seçim   0.6 s, skorlama  1.39 ms/görüntü | görüntü AUROC 1.0000 F1 0.9885 (YA 0.0/14, KA 1.0/44) | piksel AUROC 0.9874 F1 0.7434 (test-en-iyi 0.7446)
n= 50 banka   5120 (  30.0 MiB), seçim   1.4 s, skorlama  1.95 ms/görüntü | görüntü AUROC 1.0000 F1 0.9923 (YA 0.0/14, KA 0.7/44) | piksel AUROC 0.9875 F1 0.7455 (test-en-iyi 0.7462)
n=100 banka  10240 (  60.0 MiB), seçim   4.6 s, skorlama  4.03 ms/görüntü | görüntü AUROC 1.0000 F1 0.9885 (YA 0.0/14, KA 1.0/44) | piksel AUROC 0.9877 F1 0.7451 (test-en-iyi 0.7467)
n=200 banka  20480 ( 120.0 MiB), seçim  14.7 s, skorlama  7.22 ms/görüntü | görüntü AUROC 1.0000 F1 0.9885 (YA 0.0/14, KA 1.0/44) | piksel AUROC 0.9877 F1 0.7450 (test-en-iyi 0.7452)
--- tablo: ort ± std (3 altküme tohumu); görüntü: test 58 (14 normal, 44 anomali); eşikler doğrulamada
n   | görüntü AUROC   | görüntü F1      | YA/14 | KA/44 | piksel AUROC    | piksel F1       | piksel F1 (test-en-iyi)
 10 | 0.9973 ± 0.0038 | 0.9808 ± 0.0054 |   0.3 |   1.3 | 0.9872 ± 0.0003 | 0.7372 ± 0.0047 | 0.7403 ± 0.0021
 25 | 1.0000 ± 0.0000 | 0.9885 ± 0.0000 |   0.0 |   1.0 | 0.9874 ± 0.0001 | 0.7434 ± 0.0009 | 0.7446 ± 0.0002
 50 | 1.0000 ± 0.0000 | 0.9923 ± 0.0054 |   0.0 |   0.7 | 0.9875 ± 0.0001 | 0.7455 ± 0.0007 | 0.7462 ± 0.0004
100 | 1.0000 ± 0.0000 | 0.9885 ± 0.0000 |   0.0 |   1.0 | 0.9877 ± 0.0000 | 0.7451 ± 0.0023 | 0.7467 ± 0.0006
200 | 1.0000 ± 0.0000 | 0.9885 ± 0.0000 |   0.0 |   1.0 | 0.9877 ± 0.0000 | 0.7450 ± 0.0007 | 0.7452 ± 0.0008
--- süre ve bellek tablosu (çekirdek %10)
n   | tam banka | çekirdek banka | MiB    | seçim s (ort) | skorlama ms/görüntü | uçtan uca ms/görüntü (omurga tek + skorlama)
 10 |     10240 |           1024 |    6.0 |          0.28 |                1.55 | 7.14
 25 |     25600 |           2560 |   15.0 |          0.60 |                1.39 | 6.99
 50 |     51200 |           5120 |   30.0 |          1.45 |                1.95 | 7.55
100 |    102400 |          10240 |   60.0 |          4.62 |                4.03 | 9.63
200 |    204800 |          20480 |  120.0 |         14.66 |                7.22 | 12.82
--- monotonluk denetimi: tam banka, iç içe altkümeler (tohum 0); yama skoru n arttıkça azalmalı
  n= 10: normal test yamalarında ort skor 0.6692; normal görüntü skoru ort 1.4134; anomali görüntü skoru ort 2.9829; anomali pikselinde harita ort 2.6211; normal pikselinde 0.8261
  n= 25: normal test yamalarında ort skor 0.6283; normal görüntü skoru ort 1.3212; anomali görüntü skoru ort 2.9569; anomali pikselinde harita ort 2.5851; normal pikselinde 0.7906; önceki n'e göre en büyük artış 0.00e+00 (<= 0 beklenir; sayısal gürültü ~1e-3)
  n= 50: normal test yamalarında ort skor 0.6039; normal görüntü skoru ort 1.2730; anomali görüntü skoru ort 2.9140; anomali pikselinde harita ort 2.5473; normal pikselinde 0.7657; önceki n'e göre en büyük artış 0.00e+00 (<= 0 beklenir; sayısal gürültü ~1e-3)
  n=100: normal test yamalarında ort skor 0.5676; normal görüntü skoru ort 1.2173; anomali görüntü skoru ort 2.8899; anomali pikselinde harita ort 2.5271; normal pikselinde 0.7442; önceki n'e göre en büyük artış 0.00e+00 (<= 0 beklenir; sayısal gürültü ~1e-3)
  n=200: normal test yamalarında ort skor 0.5512; normal görüntü skoru ort 1.1675; anomali görüntü skoru ort 2.8672; anomali pikselinde harita ort 2.5067; normal pikselinde 0.7202; önceki n'e göre en büyük artış 0.00e+00 (<= 0 beklenir; sayısal gürültü ~1e-3)
```

**Bölüm 4. Çekirdek küme oranı (n = 200).** Tam banka 1200,0 MiB ve 65,27 ms; %1 için 12,0 MiB ve 1,56 ms. Piksel F1: 0,7461 → 0,7381. %0,1 ve %1'de skorlama süresi (2,24 ve 1,56 ms) oranla orantılı düşmez: sabit adımlar baskın.

```
=== 4. Çekirdek oranı taraması (n=200; 2 tohum; doğrulamada eşik, testte tek ölçüm) ===
oran   | banka  | MiB    | seçim s | skorlama ms/görüntü | görüntü AUROC | görüntü F1 | piksel AUROC | piksel F1
100.0% | 204800 | 1200.0 |    0.00 |               65.27 | 1.0000        | 0.9885     | 0.9877       | 0.7461
 25.0% |  51200 |  300.0 |   39.50 |               17.83 | 1.0000        | 0.9885     | 0.9877       | 0.7452
 10.0% |  20480 |  120.0 |   15.71 |                7.52 | 1.0000        | 0.9885     | 0.9877       | 0.7445
  1.0% |   2048 |   12.0 |    1.52 |                1.56 | 1.0000        | 0.9885     | 0.9872       | 0.7381
  0.1% |    204 |    1.2 |    0.15 |                2.24 | 1.0000        | 0.9884     | 0.9855       | 0.7333
tepe GPU belleği (torch ayrılan) şimdiye dek: 5.80 GiB
```

**Bölüm 5. anomalib.** Aynı altküme ve aynı ölçüt kodu. Görüntü ölçütlerinde anomalib 1,0000 ve 1,0000; kendi kodum AUROC 1,0000, *F*₁ 0,9885 (bir kaçan; bölüm 5b).

```
=== 5. anomalib PatchCore: aynı altkümeler (tohum 0), aynı doğrulama/test bölünmesi, aynı ölçüt kodu ===
anomalib 2.8.0; Patchcore(wide_resnet50_2, layer2+layer3, çekirdek %10, b=9); post_processor ve evaluator kapalı (ham skor)
  n= 10: banka (1024, 1536), 6.0 MiB, eğitim (Lightning dahil) 3.3 s, çıkarım (veri yükleme dahil) 25.4 ms/görüntü | görüntü AUROC 1.0000 F1 1.0000 (YA 0/14, KA 0/44) | piksel AUROC 0.9861 F1 0.7242 (test-en-iyi 0.7277)
  n= 25: banka (2560, 1536), 15.0 MiB, eğitim (Lightning dahil) 3.9 s, çıkarım (veri yükleme dahil) 27.6 ms/görüntü | görüntü AUROC 1.0000 F1 1.0000 (YA 0/14, KA 0/44) | piksel AUROC 0.9861 F1 0.7260 (test-en-iyi 0.7283)
  n= 50: banka (5120, 1536), 30.0 MiB, eğitim (Lightning dahil) 5.8 s, çıkarım (veri yükleme dahil) 25.7 ms/görüntü | görüntü AUROC 1.0000 F1 1.0000 (YA 0/14, KA 0/44) | piksel AUROC 0.9864 F1 0.7256 (test-en-iyi 0.7292)
  n=100: banka (10240, 1536), 60.0 MiB, eğitim (Lightning dahil) 11.8 s, çıkarım (veri yükleme dahil) 26.5 ms/görüntü | görüntü AUROC 1.0000 F1 1.0000 (YA 0/14, KA 0/44) | piksel AUROC 0.9865 F1 0.7279 (test-en-iyi 0.7300)
  n=200: banka (20480, 1536), 120.0 MiB, eğitim (Lightning dahil) 34.3 s, çıkarım (veri yükleme dahil) 30.3 ms/görüntü | görüntü AUROC 1.0000 F1 1.0000 (YA 0/14, KA 0/44) | piksel AUROC 0.9865 F1 0.7268 (test-en-iyi 0.7285)
--- kendi PatchCore (tohum 0, aynı altküme) ve anomalib yan yana
n   | kendi görüntü AUROC | anomalib | kendi piksel AUROC | anomalib | kendi piksel F1 | anomalib | kendi banka | anomalib banka
 10 | 1.0000              | 1.0000   | 0.9874             | 0.9861   | 0.7408          | 0.7242   |   1024      |   1024
 25 | 1.0000              | 1.0000   | 0.9875             | 0.9861   | 0.7441          | 0.7260   |   2560      |   2560
 50 | 1.0000              | 1.0000   | 0.9875             | 0.9864   | 0.7455          | 0.7256   |   5120      |   5120
100 | 1.0000              | 1.0000   | 0.9877             | 0.9865   | 0.7473          | 0.7279   |  10240      |  10240
200 | 1.0000              | 1.0000   | 0.9877             | 0.9865   | 0.7447          | 0.7268   |  20480      |  20480
```

**Bölüm 5b. Eşik tanısı ve omurga ağırlığı.** Kendi kodun eşiği, doğrulama anomalilerinin en küçüğünden (2,423) çok altında kalan bir test anomalisini (1,884) kaçırdı. anomalib'de test anomalilerinin en küçüğü (40,746) eşiğin (37,203) üstünde kaldı: ölçek farkı ve altküme, tek örnek. Aynı ağırlıkla (`racm_in1k`) kendi kod da kaçırmaz.

```
=== 5b. Eşik tanısı (n=50, tohum 0) ve omurga ağırlığı farkı ===
kendi PatchCore (tv_in1k): doğrulama normal en büyük 1.521, doğrulama anomali en küçük 2.423, eşik 1.972 (doğrulama F1 1.0000); test normal en büyük 1.536, test anomali en küçük 1.884
   eşiğin altında kalan test anomalileri: contamination/003.png 1.884
anomalib (racm_in1k)   : doğrulama normal en büyük 30.721, doğrulama anomali en küçük 43.686, eşik 37.203 (doğrulama F1 1.0000); test normal en büyük 30.578, test anomali en küçük 40.746
   eşiğin altında kalan test anomalileri: yok
anomalib, timm varsayılan etiketiyle wide_resnet50_2 kurar: wide_resnet50_2.racm_in1k; kendi kod: wide_resnet50_2.tv_in1k
kendi PatchCore, racm_in1k, n=50: görüntü AUROC 1.0000 F1 1.0000 (YA 0/14, KA 0/44) | piksel AUROC 0.9862 F1 0.7210 (test-en-iyi 0.7270)
anomalib n=50                   : görüntü AUROC 1.0000 F1 1.0000 (YA 0/14, KA 0/44) | piksel AUROC 0.9864 F1 0.7256 (test-en-iyi 0.7292)
kendi PatchCore (racm_in1k): doğrulama normal en büyük 29.657, doğrulama anomali en küçük 43.274, eşik 36.466 (doğrulama F1 1.0000); test normal en büyük 31.813, test anomali en küçük 41.403
   eşiğin altında kalan test anomalileri: yok
```

**Bölüm 6. Yanlış alarm incelemesi.** Her satır: 20 normal test dosyası, doğrulamada seçilen nominal eşik, bozulma türü, yanlış alarm sayısı ve ortalama skor.

```
=== 6. Yanlış alarm incelemesi: ışık ve gölge (20 normal test dosyası; eşik doğrulamada seçilmiş) ===
düz banka n=10  eşik 2.1046
   özgün: 0/20 (ort 1.562) | parlaklık x0.7: 0/20 (ort 2.027) | parlaklık x1.3: 0/20 (ort 1.636) | yarı düzlem gölge (0.55): 20/20 (ort 3.526) | eliptik gölge (0.55): 0/20 (ort 1.770) | yarı düzlem gölge (0.40, başka açı): 20/20 (ort 3.626)
düz banka n=50  eşik 1.9719
   özgün: 0/20 (ort 1.368) | parlaklık x0.7: 20/20 (ort 2.011) | parlaklık x1.3: 0/20 (ort 1.459) | yarı düzlem gölge (0.55): 20/20 (ort 3.499) | eliptik gölge (0.55): 0/20 (ort 1.686) | yarı düzlem gölge (0.40, başka açı): 20/20 (ort 3.568)
düz banka n=200  eşik 1.8504
   özgün: 0/20 (ort 1.234) | parlaklık x0.7: 20/20 (ort 2.023) | parlaklık x1.3: 0/20 (ort 1.353) | yarı düzlem gölge (0.55): 20/20 (ort 3.517) | eliptik gölge (0.55): 0/20 (ort 1.619) | yarı düzlem gölge (0.40, başka açı): 20/20 (ort 3.555)
ışık/gölge artırımlı banka (n=50 x 4)  eşik 1.9063
   özgün: 0/20 (ort 1.351) | parlaklık x0.7: 0/20 (ort 1.318) | parlaklık x1.3: 0/20 (ort 1.378) | yarı düzlem gölge (0.55): 0/20 (ort 1.458) | eliptik gölge (0.55): 0/20 (ort 1.417) | yarı düzlem gölge (0.40, başka açı): 0/20 (ort 1.569)
  artırımlı banka: 20480 satır (120.0 MiB); nominal test: görüntü AUROC 1.0000 F1 0.9885 (YA 0/14, KA 1/44), piksel AUROC 0.9875 F1 0.7436
  karşılaştırma düz n=50: görüntü AUROC 1.0000 F1 0.9885 (YA 0/14, KA 1/44), piksel AUROC 0.9875 F1 0.7455
--- gerçek test setinde yanlış alarm veren normal dosyalar (n=10, tohum 0; eşik doğrulamada)
  eşik 2.1046: yok
  test normallerinin skor aralığı: en küçük 1.400, en büyük 1.674; test anomalilerinin en küçüğü 1.949
```

**Bölüm 7. Şekiller.** Betik üç PNG yazar: `0041_egitim_sayisi.png` (Şekil 4), `0041_cekirdek_bellek_sure.png` (Şekil 5), `0041_haritalar.png` (Şekil 3).

```
=== 7. Şekiller ===
PNG: 0041_egitim_sayisi.png, 0041_cekirdek_bellek_sure.png, 0041_haritalar.png
tepe GPU belleği (torch ayrılan): 5.80 GiB; toplam süre 340 s
```

#### Ölçüm yorumu

- **Eğitim kare sayısı.** Görüntü AUROC: n = 10'da 0,9973 ± 0,0038, n ≥ 25'te 1,0000. Piksel AUROC: 0,9872 → 0,9877; piksel F1: 0,7372 ± 0,0047 → 0,7455 ± 0,0007 (n = 50), sonra 0,7451 ve 0,7450. n = 50 ile 200 arasındaki fark tohum std'sinin altında: bütçe n = 50'de doyar. Bu sınıf kolaydır (aynı pozlama, tek nesne); zor sınıfta doyma daha geç gelir.
- **n = 10 sınırda.** Üç tohumun ortalamasında 0,3 yanlış alarm ve 1,3 kaçan anomali; std'ler en büyük. Makale §4.5, 1 ile 50 eğitim örneği aralığında PatchCore'un örnek verimliliğini ölçer (Şekil 6); burada tek sınıf ve farklı ölçüt olduğundan sayılar makaleninkilerle karşılaştırılmaz.
- **Süre ve bellek.** %10 çekirdek: n = 10 → 200 için 6,0 → 120,0 MiB; skorlama 1,55 → 7,22 ms/görüntü; seçim 0,28 → 14,66 s; uçtan uca (omurga tek tek 5,6 ms + skorlama) 7,14 → 12,82 ms/görüntü. Seçim ek maliyettir ve *n* ile yaklaşık kare büyür.
- **Çekirdek küme oranı.** n = 200: %100, %25, %10, %1: piksel AUROC 0,9877, 0,9877, 0,9877, 0,9872; piksel F1 0,7461, 0,7452, 0,7445, 0,7381. %0,1: 0,9855 ve 0,7333. Görüntü AUROC hep 1,0000. Doğruluk kaybı %10'a kadar ihmal edilebilir, %1'de 0,008 puan (piksel F1). Banka: 1200,0 → 12,0 MiB; skorlama 65,27 → 1,56 ms. Bu sınıfta %1-%10 bölgesi iyi bir çalışma noktasıdır.
- **Eşik taşınmaz.** Doğrulama eşiği n = 10, 50, 200'de 2,1046, 1,9719, 1,8504; anomalib'de 37,203 (n = 50). Kendi kodum `racm_in1k` ile 36,466.
- **Test-en-iyi ile doğrulama eşiği.** Piksel F1: n = 50'de 0,7455 ve 0,7462; fark 0,0007. Piksel eşiği doğrulamadan test'e iyi taşındı; görüntü eşiği taşınmadı (bir kaçan anomali).
- **anomalib ve kendi kod.** Banka boyutları aynıdır (1024, 2560, 5120, 10 240, 20 480 satır). Piksel AUROC 0,9861-0,9865 (anomalib) ve 0,9874-0,9877 (kendi kod); piksel F1 0,7242-0,7279 ve 0,7408-0,7473. Aynı ağırlıkla (`racm_in1k`, n = 50) kendi kod 0,7210; anomalib 0,7256. Yani fark büyük ölçüde ağırlık etiketinden; kalan 0,0046 ayrıştırılmadı.
- **anomalib süreleri.** Eğitim (Lightning dahil) n = 10'da 3,3 s, n = 200'de 34,3 s; çıkarım 25,4-30,3 ms/görüntü (veri yükleme ve Lightning dahil; kendi kodun yalnız skorlamasıyla doğrudan karşılaştırılmaz).
- **Işık ve gölge.** Parlaklık ×0,7: 0/20 (n = 10), 20/20 (n = 50), 20/20 (n = 200); eşik 2,1046 → 1,8504 düşerken skor 2,0 civarında. Yarı düzlem gölge (0,55) ve (0,40): üç düz bankada 20/20. Eliptik gölge: 0/20 (skor 1,619-1,770; nedeni ayrıştırılmadı). Parlaklık ×1,3: 0/20. Artırımlı banka: bütün altı durumda 0/20.
- **Artırımın bedeli.** Piksel F1 0,7455 → 0,7436; piksel AUROC 0,9875 aynı; görüntü F1 0,9885 ve KA 1 aynı. Banka 120,0 MiB (düz n = 200 ile eşit boyut).
- **Gerçek yanlış alarm.** n = 10 bankasında eşik 2,1046 ve 14 test normalinin hiçbiri alarm vermedi (en büyük skor 1,674); n = 10'da yanlış alarm tohum ortalaması 0,3: bir tohumda bir normal eşik üstüne çıkmış. Hangi dosya olduğu tohum başına saklanmadı.

### Sık yapılan hatalar

**Hata 1: Eğitim kare sayısını yalnız görüntü AUROC'u ile seçmek.** Belirti: "n = 25 yeter, AUROC 1,0000". Neden: sınıf kolay; görüntü AUROC n = 25'ten sonra tavan yapar. Ölçüm: n = 10'da 0,9973 ± 0,0038; piksel F1 0,7372 ± 0,0047 → 0,7455 ± 0,0007 (n = 50). Düzeltme: piksel F1, kaçan anomali ve tohum std'sini birlikte oku; doymayı n = 50'de kabul et.

**Hata 2: Eşiği boşluğun ortasından seçip yeterli sanmak.** Belirti: doğrulama F1 1,0000 ama testte kaçan anomali. Neden: doğrulamadaki 19 anomalinin en küçüğü iyimser; 44 test anomalisinden 44/20 = 2,2 tanesinin doğrulama minimumunun altına düşmesi beklenir. Ölçüm: eşik 1,972; test anomalisi 1,884 kaçtı; F1 0,9885, AUROC 1,0000. Düzeltme: doğrulamaya daha çok anomali ekle ya da eşiği normal tarafa kaydır ve yanlış alarm bütçesine karşı ölç.

**Hata 3: Eşiği başka n, ağırlık ya da sisteme taşımak.** Belirti: aynı ışıkta, eğitim kümesi büyüyünce hat alarm vermeye başlar. Neden: *n* arttıkça normal skorlar ve dolayısıyla doğrulama eşiği düşer (Matematik 2); bankada olmayan ışığın skoru aynı kalır. Ölçüm: parlaklık ×0,7: eşik 2,1046 → 1,9719 → 1,8504; skor 2,027, 2,011, 2,023; alarm 0/20, 20/20, 20/20. anomalib eşiği 37,203; kendi kod 1,972. Düzeltme: eşiği her banka değişiminde doğrulamada yeniden seç; ışık dayanıklılığını ayrı bir sınama olarak ölç.

**Hata 4: Gölgeyi ve ışığı eğitimde görmemek.** Belirti: gün batımında ya da gölgede bütün kareler alarm. Neden: banka yalnız eğitimdeki normali kapsar. Ölçüm: yarı düzlem gölge (0,55): düz n = 10, 50, 200 bankalarında 20/20; artırımlı banka 0/20. Nominal bedel: piksel F1 0,7455 → 0,7436. Not: parlaklık sonucu (×0,7: 20/20 → 0/20) artırımda aynı çarpanla eğitildiği için genelleme değildir; yarı düzlem gölge ailesi içinde genellemedir. Düzeltme: eğitim karelerini parlaklık ve gölgeyle çoğalt; artırım parametrelerini testteki bozulmanın aynısı yapma.

**Hata 5: İki gerçeklemeyi ham skorla ya da eşikle kıyaslamak.** Belirti: "anomalib 37, benim kodum 1,97; biri yanlış". Neden: ağırlık etiketi farklı (`racm_in1k` ve `tv_in1k`); öznitelik ve skor ölçeği farklı. Ölçüm: doğrulama normal en büyük 30,721 ve 1,521; aynı ağırlıkla kendi kod 29,657. Düzeltme: ağırlık etiketini kütüphane çağrısında açıkça yaz; AUROC ve doğrulamada seçilmiş eşikli F1 ile kıyasla.

**Hata 6: Küçük test kümesinde küçük farkı yorumlamak.** Belirti: "n = 100, n = 50'den iyi". Neden: test 58 kare (14 normal); bir kare görüntü F1'ini yaklaşık 0,004 oynatır. Ölçüm: piksel F1 n = 50: 0,7455 ± 0,0007; n = 100: 0,7451 ± 0,0023; n = 200: 0,7450 ± 0,0007. Düzeltme: tohum std'sinin altındaki farkı rapor etme; mümkünse kendi kameranda test kümesini büyüt.

**Hata 7: Çekirdek küme oranını yalnız AUROC ile seçmek.** Belirti: "%0,1 de AUROC 1,0000, o halde 1,2 MiB yeter". Neden: görüntü AUROC tavanda; piksel ölçütleri düşer. Ölçüm (n = 200): görüntü AUROC hep 1,0000; piksel F1 0,7445 (%10), 0,7381 (%1), 0,7333 (%0,1); piksel AUROC 0,9877, 0,9872, 0,9855. Düzeltme: oranı piksel F1 ve süre-bellek bütçesiyle birlikte seç; %1-%10 aralığında kal.

**Hata 8: Seçim süresini ihmal etmek.** Belirti: "çekirdek küme ücretsiz". Neden: seçim *O*(*r* (*n* *h*\**w*\*)²); *r* ile doğrusal, *n* ile ikinci dereceden. Ölçüm (n = 200): %10 → 15,71 s; %25 → 39,50 s. Düzeltme: seçimi bir kez, çevrimdışı yap ve bankayı sakla; her yeni kamerada yeniden kurma süresini bütçeye kat.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** *n* = 100 normal kare, 32×32 yama ızgarası, *D* = 1536, float32. %5 çekirdek küme kaç MiB tutar?

a) 3,0 MiB

b) 30,0 MiB

c) 60,0 MiB

d) 300,0 MiB

**Soru 2.** Normal skorlar {0,5; 0,7}, anomali skorları {0,6; 0,9}. AUROC kaçtır?

a) 0,75

b) 0,50

c) 0,875

d) 1,00

**Soru 3.** Doğrulamada 19 anomali var; test'te 44 anomali var; skorlar değiştirilebilir. Test anomalilerinden kaçının, doğrulama anomalilerinin en küçüğünün altında kalması beklenir?

a) 0,05

b) 22

c) 2,2

d) 2,3

**Soru 4.** Düz bankada parlaklık ×0,7 altında normal görüntülerin ortalama skoru n = 10'da 2,027, n = 50'de 2,011. Yanlış alarm 0/20'den 20/20'ye çıktı. En doğru açıklama hangisidir?

a) Skor ciddi biçimde arttı; n = 50 bankası ışığa daha duyarlıdır.

b) Eşik değişmedi; sadece 20 görüntünün rastgele tohumu değişti.

c) Işık değişimi n = 10'da banka tarafından görüldü.

d) Skor neredeyse sabit kaldı; doğrulamada seçilen eşik 2,1046'dan 1,9719'a düştü.

**Soru 5.** Piksel sayıları: *TP* = 300, *FP* = 100, *FN* = 200. Piksel F1 kaçtır?

a) 0,750

b) 0,667

c) 0,600

d) 0,500

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

### Kendin yap

1. **Seçim süresi tahmini.** n = 200 ve %10'da seçim 15,71 s sürdü. Seçim süresi *r* ile doğrusal ise %25'te kaç saniye beklenir? Ölçülen 39,50 s ile kıyasla. *n* = 400 için (*r* sabit) ikinci dereceden büyüme ne verir?

**Cevap:**

%25 için 15,71·25/10 = 39,275 s; ölçülen 39,50 s; fark %0,6. *n* = 400: (400/200)² = 4 kat; 15,71·4 = 62,84 s. Ölçüm (n = 100 → 200: 3,17 kat) kare beklentiden küçüktür; gerçek süre 62,84 s'den biraz az beklenir.

```
t10 = 15.71
print(t10 * 25 / 10, 39.50 / (t10 * 25 / 10))   # 39.275 1.0057
print(t10 * (400 / 200) ** 2)                   # 62.84
```

1. **Piksel F1, duyarma ve yanlış pozitif oranından.** Test kusurlu piksel oranı *π* = 0,05329. Duyarma *R* = 0,8, yanlış pozitif oranı *f* = 0,02 ise *TP*, *FP*, *FN* (tüm piksellerin oranı olarak), duyarlık ve *F*₁ kaçtır?

**Cevap:**

*TP* = 0,8·0,05329 = 0,04263; *FP* = 0,02·(1 − 0,05329) = 0,01893; *FN* = 0,2·0,05329 = 0,01066. Duyarlık 0,04263/(0,04263 + 0,01893) = 0,6925. *F*₁ = 2·0,04263/(2·0,04263 + 0,01893 + 0,01066) = 0,08526/0,11485 = 0,7424. Yani yalnız %2 yanlış pozitif oranı ve %80 duyarma, F1'i 0,74'e indirir; bu derste ölçülen 0,745'e yakındır.

```
pi, R, f = 0.05329, 0.8, 0.02
TP, FP, FN = R * pi, f * (1 - pi), (1 - R) * pi
print(round(TP / (TP + FP), 4), round(2 * TP / (2 * TP + FP + FN), 4))   # 0.6925 0.7424
```

1. **Kendi kameran için protokol.** Sabit kamera, 5 kare/s, 50 normal doğrulama karesi. Eşik, doğrulama normallerinin en büyüğü ise kareler bağsız varsayımıyla beklenen yanlış alarm oranı ve saatte yanlış alarm sayısı nedir? Varsayım neden zayıftır?

**Cevap:**

Oran 1/(*n*ᵥ + 1) = 1/51 = 0,0196 kare başına. Saatte 5·3600 = 18 000 kare: 18 000/51 = 352,9 yanlış alarm. Varsayım zayıf: ardışık kareler neredeyse aynıdır (bağımlı); alarmlar kümelenir (aynı gölge birkaç saniye sürer). Üretimde bu yüzden alarm, *k* ardışık karede eşik üstü kalınca verilir, ve oran bir kare değil olay başına ölçülür.

```
nv = 50
p = 1 / (nv + 1)
print(round(p, 4), round(p * 5 * 3600, 1))   # 0.0196 352.9
```

## Cevaplar

### Konu 1: Video anlama: VideoMAE ve V-JEPA 2

#### Önce hatırla

**Soru 1.** 24*nD*² + 4*n*²*D*. İlk terim izdüşümler ve MLP'dir, *n* ile doğrusal büyür: 8 kat. İkinci terim *QK*ᵀ ve *AV* çarpımlarıdır, *n*² ile büyür: 64 kat. Video bu yüzden pahalıdır: 16 karelik bir klip 224 pikselde 1568 jeton verir; tek bir görüntünün 196 jetonunun 8 katıdır (Bölüm 4).

**Soru 2.** Kayıp yalnız maskeli yamalarda hesaplanır; kodlayıcı yalnız görünen yamaları görür (asimetrik kodlayıcı-çözücü). Görüntü uzamsal olarak artıklıdır: maskeli yama komşularından kolay kurtarılırsa görev anlam öğretmez. Oran yükselince görev zorlaşır ve kodlayıcı hesabı (1 − *r*) ile küçülür. Bu derste aynı mantığı zaman eksenine taşıyacağız: video görüntüden de artıklıdır, oran %90 olur (Bölüm 7).

**Soru 3.** Öğretmen ağırlıkları öğrencinin üstel hareketli ortalamasıdır (EMA): *θ̄* ← *mθ̄* + (1 − *m*)*θ*. Öğretmen çıktısı sabit bir hedef gibi davranır (stop-gradient). İki ağ da hedef üzerinden gradyan alırsa her girdiyi sabit bir vektöre götürmek kaybı 0 yapar: temsil çöker. V-JEPA 2 aynı çözümü gizil uzayda tahmin için kullanır (Bölüm 9, adım 4-6).

#### Kendini sına

**Soru 1: b)** Doğru: *S* = 196, *n*ᵥ = ⌊196·0,1⌋ = 19 konum; 8 zaman diliminde aynı harita: 19·8 = 152. 156 rastgele (jeton başına) maskenin sayısıdır (⌊1568·0,1⌋); tüp maskede sayı konum sayısının *T*′ katıdır. 160, konum sayısını yukarı yuvarlamaktır (⌈19,6⌉ = 20, 20·8); bu derste kural aşağı yuvarlamadır. 1568 maskesiz kodlayıcıdır. Bölüm 7, adım 2.

**Soru 2: a)** Doğru: ortalama sırasızdır; *f*(*x*) = *f*(*x*ᵗᵉʳˢ). Her çiftte tam bir tahmin doğrudur, doğruluk tam 0,5'tir (Bölüm 5, önerme; kod bölüm 7: 0,500). Hareket bulanıklığı tek kare içindedir ve ters klipte de aynen vardır; öznitelik aynı olduğundan yön bilgisi taşımaz. Hız görevi bunun dışındadır: adım değişince kare kümesi de değişir (0,469).

**Soru 3: c)** Doğru: *E* ≡ *c* ve *P* = id kaybı 0 yapar. Kod bölüm 9: stop-gradient yokken son L1 0,0008, öznitelik standart sapması 0,0006; stop-gradient ile 0,0852 ve 1,0475 (Bölüm 9, adım 4-5). EMA'nın bu küçük oyuncakta ek etkisi görülmedi (1,0894); sonuç EMA'nın gereksiz olduğunu kanıtlamaz.

**Soru 4: b)** Doğru: zamansal ölçek bloğun zaman eksenindeki uzunluğunun klibin uzunluğuna oranıdır; 1,0 tam kapsar. Böylece VideoMAE'nin tüp maskesi gibi aynı konum bütün dilimlerde maskelidir ve komşu dilimden kopyalama sızıntısı olmaz (V-JEPA 2 Ek A.1, Tablo 9; Bölüm 10, adım 3). Uzamsal ölçek [0,15; 0,7] bloğun alanını belirler.

**Soru 5: d)** Doğru: pencere 64·2/30 = 4,27 sn, hesap 0,31 sn; toplam 4,58 sn. Hesap süresi 16 karede 0,10 sn, 64 karede 0,31 sn (FLOP 7 kat, süre 3,08 kat), ama pencere 1,07'den 4,27'ye çıkar: gecikmeyi pencere belirler (Bölüm 16, adım 5). Çare kayan pencere ve görevin gerektirdiği en kısa klip.

### Konu 2: Poz tahmini: ViTPose ve RTMPose

#### Önce hatırla

**Soru 1.** 24*nD*² + 4*n*²*D* (2 × MAC sayımı). 24·192·768² = 2,718 GFLOP, 4·192²·768 = 0,113 GFLOP. Toplam 2,831 GFLOP; karesel pay 0,040. Poz için jeton sayısı küçüktür (kırpma 256×192, yama 16), bu yüzden dikkat maliyeti ihmal edilebilir (Bölüm 6).

**Soru 2.** Tespitleri skora göre sırala, her tespiti IoU eşiğiyle eşle, kesinlik-duyarlık eğrisinin altındaki alanı al; eşikler 0,50-0,95. IoU iki kutunun örtüşmesini ölçer. Anahtar noktalar için kutu örtüşmesi anlamsızdır: iki iskelet arasındaki benzerlik anahtar nokta uzaklıklarından kurulur. Bu benzerlik OKS'tir (Bölüm 5); AP'nin geri kalanı aynıdır.

**Soru 3.** Sınıflandırmada etiket çevirmeye göre değişmezdir. Poz tahmininde etiket konumdur ve *sol* ve *sağ* kavramı vardır: çevrilmiş resimde sol bilek, resmin öbür yanına gider ve sağ bilek olur. Çevirme artırması ya da çevirme testi koordinatı yansıtmanın yanında 8 çift anahtar noktanın etiketini de değiştirmelidir (Bölüm 9). Bu, Ders 0022'ye eklenen bir ayrıntıdır.

#### Kendini sına

**Soru 1: b)** Doğru: hata *U*[−1/2, 1/2] ısı pikseli; RMS 1/√(12) = 0,2887 ısı pikseli. Girdide ×4,0638 = 1,173 px. 0,29 ısı pikselidir, giriş değil. 2,03 yarı adımdır (en büyük hata, RMS değil); 4,06 tam adımdır.

**Soru 2: d)** Doğru: *ϕ* ≈ 1 − *d*²/(2*σ*²), `e^(ϕ/τ) ∝ exp(−d^2/(2σ^2 τ))`, yani *σ*ₑₜₖᵢₙ = *σ*√*τ* = 1,549. Kod: ölçülen 1,557; *τ* = 1'de 4,925. Diğer seçenekler üstel biçimi atlar.

**Soru 3: a)** Doğru: makale, ViT'in güçlü temsil gücü sayesinde basit çözücünün klasiğe yakın sonuç verdiğini söyler (Tablo 2: -B 75,8 → 75,5). Isı haritası çözücü tarafından üretilir (bilineer ×4 ve 3×3 evrişim). Yama boyutu ve dondurma bu sonuçla ilgili değildir.

**Soru 4: c)** Doğru: doğru değişimle 0,9191; değişimsiz 0,3105 (kod bölüm 7). Burun hariç 16 nokta (8 çift) yanlış tarafa yazılır; burun doğru kalır ve simetriye yakın duran noktalar kısmen puan alır; bu yüzden OKS sıfır olmaz.

**Soru 5: b)** Doğru: +40 px düzeyine ulaşma farkı EMA 0,15 için 0,23 sn; sıçrama dışı RMSE 9,454 (ham 1,470). Titreşim 2,758 → 0,354 düşer ama gerçek hareket de yassılaşır (sabit hızda gecikme *vT*ₑ(1 − *a*)/*a*). Bu yüzden düşme gibi olay kuralı ham ya da hafif süzülmüş veriyle çalışmalıdır.

### Konu 3: OCR: metin tespiti ve tanıma

#### Önce hatırla

**Soru 1.** *f*′ = *f*(1 − *f*). *y* = 1 için ∂*l*/∂*z* = −*f*′/*f* = −(1 − *f*); *y* = 0 için *f*′/(1 − *f*) = *f*. Birleşik: *f* − *y*. Bölüm 2'de *z* = *k*(*P* − *T*) olduğunda zincir kuralı bu sonucu *k* ile çarpar.

**Soru 2.** IoU = |*A* ∩ *B*|/|*A* ∪ *B*|. Çokgende kesişim ve birleşim alanı çokgen kırpma ile bulunur (bu derste Shapely). Hesap aynı, ama kutu ile kavisli metin arasındaki kayıp büyüktür: kavisli bir bandın sınırlayıcı kutusu bandın yanında çok miktarda boş alan da içerir, bu yüzden metin tespiti çokgen çıktı verir (Bölüm 2).

**Soru 3.** Dikkat tüm çiftleri *O*(*T*²) bağlar ve paralel çalışır; LSTM *T* adımı sırayla işler, adım başına sabit iş yapar. Bir satırda *T* = 80 sütun vardır ve sütunlar soldan sağa sıralıdır: çift yönlü LSTM yeter ve küçüktür (Bölüm 3). Dikkat tabanlı tanıyıcılar Bölüm 6'da anılır; ayrıntısı Aşama 7, Ders 0004'tedir.

#### Kendini sına

**Soru 1: c)** Doğru: ∂*l*₊/∂*x* = −*k*(1 − *f*), *f* = 1/(1 + *e*⁵) = 0,0067; 50·0,9933 = 49,67 (kod: 49,665). 0,335 *x* = +0,1 (doğru bölge) değeridir. *k* yalnız *f* → 0 sınırında tam olarak ulaşılır; *k* = 1 için 0,525 çıkar.

**Soru 2: b)** Doğru: *T* ≥ |*l*| + *r*, *r* ardışık eş harf çifti sayısıdır. "elli": |*l*| = 4, "ll" bir çift: 5; yol `e l - l i`. Boş olmadan `ll` `B` ile tek "l" olur. Altı ve sekiz yeterli olsa da en az değildir.

**Soru 3: d)** Doğru: atlama koşulu *l*′ₛ ≠ − ve *l*′ₛ ≠ *l*′ₛ₋₂. Burada *l*′₄ = *l*′₂ = *a*; aradaki boşu atlarsak `aa` olur ve `B` tekrarı siler. Bu yüzden "aa" en az *T* = 3 ister. *l*′₂ ve *l*′₄ boş değil, *a* harfleridir; *α*ₜ₋₁(2) genel olarak sıfır değildir.

**Soru 4: c)** Doğru: `B(π) = a` olan yollar: `aa` (0,16), `a-` (0,24), `-a` (0,24); toplam 0,64. 0,36 boş dizginin olasılığıdır (`--`); açgözlü onu seçer. 0,40 tek çerçevenin "a" olasılığıdır.

**Soru 5: b)** Doğru: iki `\textttI→\texttti` ikamesi (yerine `\textttı` olmalıydı) ve `İ`'nin `i` + birleşik nokta (iki kod noktası) üretmesi nedeniyle bir ek: 3 işlem, 3/13 = 0,2308 (kod bölüm 4). Görünüş aynı olsa da kod noktaları farklıdır.

### Konu 4: Tek gözle derinlik: Depth Anything

#### Önce hatırla

**Soru 1.** *Z* = *fB*/*d*. Derinlik disparite ile ters orantılıdır. Türev: d*Z*/d*d* = −*fB*/*d*² = −*Z*²/(*fB*). Aynı disparite hatası uzak noktada derinliği çok daha fazla bozar: göreli hata |*δZ*|/*Z* = *Z*|*δd*|/(*fB*), derinlikle doğru orantılıdır. Matematik 1. bölüm bunu "ters derinlik" için yeniden kullanır.

**Soru 2.** Tek ileri geçişte her görüntü için kamera parametresi (9 sayı: dönme, öteleme, görüş alanı), derinlik haritası, nokta haritası ve iz öznitelikleri. Dünya ilk kameraya bağlanır; ölçek mutlak değil, normalleştirmeyle belirlenir. Yani çoklu görüntü modelleri de metre vermez. Matematik 7. bölüm Depth Anything 3'ü bu tabloya yerleştirir.

**Soru 3.** Kayıp Σᵢ(*sx*ᵢ + *t* − *y*ᵢ)². *s* ve *t*'ye göre türevi sıfır yapınca Σᵢ *r*ᵢ*x*ᵢ = 0 ve Σᵢ *r*ᵢ = 0 (*r*ᵢ = *sx*ᵢ + *t* − *y*ᵢ). Matris biçimi: `[Σ x^2 Σ x; Σ x n][s; t] = [Σ xy; Σ y]`. Matematik 2. bölüm bunu derinlik hizalamasına uygular.

#### Kendini sına

**Soru 1: a)** Doğru: iki noktadan geçen doğru: *s* = (0,9 − 0,5)/(3 − 1) = 0,2; *t* = 0,5 − 0,2·1 = 0,3. Normal denklemler de aynı sonucu verir (*n* = 2, Σ *d̂* = 4, Σ *d* = 1,4, Σ *d̂*² = 10, Σ *d̂d* = 3,2, Δ = 4; *s* = (6,4 − 5,6)/4 = 0,2). *t* = 0 zorlamak ters derinlikte kaymayı yok sayar; kod bölüm 2'de AbsRel'i 0,0319'dan 0,6199'a çıkarır.

**Soru 2: c)** Doğru: V2 "ölçek ve kaymaya değişmez ters derinlik" üretir (§5.2). Bu yüzden hizalama ters derinlikte yapılır ve sonra derinliğe dönülür. Kod: TUM'da 0,0340; derinlik uzayında 0,0710; yalnız ölçek 0,4183. Temel V2 modeli metrik değildir; metrik için ayrı ince ayar gerekir (§7.3).

**Soru 3: b)** Doğru: |*ẑ* − *z*|/*z* = 0,30 her pikselde; max(*ẑ*/*z*, *z*/*ẑ*) = 1,3 ≥ 1,25: hiçbir piksel *δ*₁ eşiğini geçmez, *δ*₁ = 0 (kod bölüm 3). 1,2 katında AbsRel 0,20 ve *δ*₁ = 1 olurdu: *δ*₁ eşikte basamaktır.

**Soru 4: d)** Doğru: `Z = D_cf/f_c = 2,0×600/300 = 4,0` m. Aynı nesne, odak iki katına çıkınca görüntüde iki kat büyük görünür; kanonik uzay bunu `f/f_c` ile dengeler. 1,0 m bölmenin yanlış yönde yapılmış hâlidir (`D_c f_c/f`).

**Soru 5: c)** Doğru: ‖*X*‖ = *Z*√(1 + *x*ₙ² + *y*ₙ²) = 5√(1 + 0,09 + 0,16) = 5√(1,25) = 5,590 m. 5,00 yalnız Z'dir. 6,50, √(1 + 0,09 + 0,16) yerine 1 + 0,3 (*x*ₙ toplanmış) gibi bir hatanın sonucudur.

### Konu 5: Veri etiketleme ve aktif öğrenme

#### Önce hatırla

**Soru 1.** Duyarlık *P* = *TP*/(*TP* + *FP*), duyarma *R* = *TP*/(*TP* + *FN*), *F*₁ = 2*PR*/(*P* + *R*) = 2*TP*/(2*TP* + *FP* + *FN*). Doğruluk TN'yi sayar; nadir sınıfta "hep negatif" tahmini yüksek doğruluk verir. Bu derste hem etiket uyumu (kappa) hem ön etiket kalitesi bu nicelikleri kullanır; görüntü hatası 1 − *F*₁ olarak tanımlanır (Matematik 5).

**Soru 2.** Seçim, test örneğinden bilgi taşırsa ölçüm iyimser olur (sızıntı). Aktif öğrenmede etiketlenen küme modelin zorlandığı örneklerden oluşur: dağılımı havuzdan farklıdır. Bu kümeden ayrılan doğrulama kümesi "kolay" ya da "zor" yanlıdır. Bu derste test kümesi, havuzdan bağımsız resmî CIFAR-10 test kümesidir (10000 görüntü); seçime hiç girmez.

**Soru 3.** IoU = |*A* ∩ *B*|/|*A* ∪ *B*|. Genişlik *w*, yatay kayma *s* için kesişim (*w* − *s*)*h*, birleşim (*w* + *s*)*h*: IoU = (*w* − *s*)/(*w* + *s*). Matematik 2 bunu iki eksene genelleştirir ve etiketleyici uyumu için kullanır.

#### Kendini sına

**Soru 1: b)** Doğru: ikisi normal 100 − (20 + 30 − 15) = 65; *p*ₒ = (15 + 65)/100 = 0,80. *p*ₑ = 0,2·0,3 + 0,8·0,7 = 0,06 + 0,56 = 0,62. *κ* = (0,80 − 0,62)/0,38 = 0,4737. 0,80 yalnız yüzde uyumdur; 0,62 şansla uyumdur; 0,18 pay *p*ₒ − *p*ₑ'dir (paydaya bölünmemiş).

**Soru 2: c)** Doğru: 1 − 0,6 = 0,4; 0,6 − 0,3 = 0,3; *H* = −(0,6 ln 0,6 + 0,3 ln 0,3 + 0,1 ln 0,1) = 0,3065 + 0,3612 + 0,2303 = 0,898. Marj 0,5 olsaydı 0,6 - 0,1 (birinci ve üçüncü) alınmış olurdu. Entropi ln 3 = 1,0986'yı aşamaz; 1,30 imkânsızdır.

**Soru 3: a)** Doğru: *μ* = (0, 2, 3, 9, 10), en büyük 10 → seç; *μ* = (0, 2, 3, 1, 0), en büyük 3 (nokta 3) → seç; *μ* = (0, 1, 0, 1, 0), yarıçap 1. Önce 9'u seçmek yanlıştır: 10 en uzaktır. Kod bölüm 6'daki `k_merkez` aynı mantıkla yarıçap geçmişini üretir.

**Soru 4: d)** Doğru: *p* = (*q*, 1 − *q*) için üçü de |*q* − 0,5| ile tek yönde değişir (Spearman 1,0). Üç sınıfta A = (0,5; 0,25; 0,25), B = (0,45; 0,45; 0,10): LC ve marj B'yi, entropi A'yı seçer. Entropi bütün olasılıklara bakar; marj yalnız ilk ikisine.

**Soru 5: b)** Doğru: göster ⇔ (1 − *c*)·1 < *c*·4 ⇔ *c* > 1/5 = 0,2. 0,5 silme ve çizme eşit maliyetliyse geçerlidir; 0,8 maliyetler ters olsaydı; 0,25 *c*ₛᵢₗ/*c*ₑₖₗₑ'dir (paydada toplam yok).

### Konu 6: Anomali tespiti: PatchCore

#### Önce hatırla

**Soru 1.** AUROC, rastgele seçilen bir pozitifin skorunun rastgele seçilen bir negatifin skorundan büyük olma olasılığıdır (eşitlikte yarım sayılır). Eşiğe bağlı değildir: skor sıralamasını ölçer. Bir çalışma noktası (hangi eşikte kaç yanlış alarm) vermez; bunun için F1, duyarlık ve duyarma gerekir. Bu derste ikisi de gerekir: AUROC ile yöntemler karşılaştırılır, F1 ile eşik seçilir.

**Soru 2.** Seçilmiş kümeye en uzak noktayı seçer. Sebep: *l* seçimden sonra (*l* + 1)'inci en uzak nokta *r* uzaktadır; bu *l* + 1 nokta ikişer ikişer en az *r* aralıklıdır. Yarıçapı *r*\* olan herhangi bir *l*-merkezli çözümde iki nokta aynı merkeze düşer (güvercin yuvası) ve birbirine en çok 2*r*\* uzaktır; yani *r* ≤ 2*r*\*. Bu derste aynı algoritma banka noktalarını seçer (Matematik 4).

**Soru 3.** Adım 4, 8, 16, 32; kanal 256, 512, 1024, 2048 (WideResNet-50-2'de iç kanallar iki kat geniş, çıkış kanalları aynıdır). Harita boyu 224/4 = 56, 28, 14, 7. Bu derste blok 2 (28×28×512) ve blok 3 (14×14×1024) kullanılır; kod bölüm 2 bu boyutları basar.

#### Kendini sına

**Soru 1: b)** Doğru: her komşu uzaklığı *d*ₖ ≥ *s*\*; toplam ≥ *b* terim, her biri ≥ exp(*s*\*); oran ≤ 1/*b* = 0,2; *w* ≥ 1 − 0,2 = 0,8. 0,20 oranın kendisidir; 0,50 *b* = 2 içindir; 0,96 *w*'nin bu derste gözlenen değeri değil (0,89-0,91).

**Soru 2: c)** Doğru: 100·784 = 78 400 yama; %1 → 784. Bellek 784·1024·4 = 3 211 264 bayt = 3,0625 MiB. 78 400 yama tam bankadır (306 MiB); 7 840 %10'dur; 784 yama ve 30,6 MiB onda biri yanlış hesaptır.

**Soru 3: a)** Doğru: *μ* = (0, 1, 5, 6, 12), en büyük 12 → seç; *μ* = (0, 1, 5, 6, 0), en büyük 6 (nokta 6) → seç; *μ* = (0, 1, 1, 0, 0), yarıçap 1. 5 değil 6 seçilir (6 > 5). Yarıçap 6 ilk adımdan sonrasıdır (*μ* en büyüğü 6) ve 3 nokta seçilince 1 olur.

**Soru 4: d)** Doğru: piksel AUROC, her pikseli eşit sayar; büyük kusurun pikselleri baskındır. PRO her bağlantılı bölgenin yakalanma oranını ortalar; küçük bölgeler büyükler kadar ağırlıklıdır. PRO piksel düzeyidir (görüntü düzeyi değil); yanlış pozitif oranı 0,3'e kadar sınırlı integralde yer alır.

**Soru 5: b)** Doğru: yeni normal ile 20 doğrulama normali toplam 21 değiştirilebilir skor; yenisinin hepsinden büyük olma olasılığı 1/21. 1/20 yanlış bir toplam; 20/21 tersidir (eşiğin altında kalma olasılığı).

### Konu 7: Proje: anomalib ile PatchCore

#### Önce hatırla

**Soru 1.** Tam banka `|M| = N h^* w^*` satırdır (*N*: eğitim görüntüsü, *h*\**w*\*: yama ızgarası). Çekirdek küme `l = ⌊ r |M|⌋` satır tutar. Bellek *l* *D*·4 bayttır; en yakın komşu araması *l* ile doğrusal büyür. Ders 0040'ta 209 görüntüde %10 ile 640 MiB, 64 MiB'a ve 30,15 ms, 3,23 ms'ye indi. Bu derste aynı hesap *N* ile *r* iki eksenli taranır.

**Soru 2.** *F*₁ = 2*TP*/(2*TP* + *FP* + *FN*). Eşiği test skorlarına bakarak seçersen, eşik test örneklerine uyar ve F1 iyimser çıkar (Ders 0040: F1-optimal eşik, en küçük kusurlu test skoruna eşit çıktı). Doğru yol: eşiği ayrı bir doğrulama kümesinde seç; test kümesini bir kez, eşik sabitken ölç ([Ders 0011](../../asama-2/lessons/0011-veri-sizintisi-dogru-bolme.html)).

**Soru 3.** 20'sinin 20'sini (ortalama skor 0,7107'den 1,1432'ye çıktı; eşik 1,0583). Banka yalnız eğitimde görülen normali kapsar; yeni ışıkta yamalar bankaya uzak kalır. Bu derste aynı sınama farklı eğitim kare sayılarında ve gölgeyle yapılır, ve bankaya artırım eklenerek giderilir.

#### Kendini sına

**Soru 1: b)** Doğru: 100·1024 = 102 400 yama; %5 ⇒ 5120 satır; 5120·1536·4 = 31 457 280 bayt = 30,0 MiB. 60,0 MiB %10'dur (10 240 satır); 300,0 MiB *n* = 50 karenin tam bankasıdır; 3,0 MiB %0,5'tir.

**Soru 2: a)** Doğru: sıralı skorlar 0,5 (1), 0,6 (2), 0,7 (3), 0,9 (4); *R*₊ = 2 + 4 = 6; *U* = 6 − 2·3/2 = 3; *U*/(*PN*₋) = 3/4 = 0,75. Çiftlerle: 0,6 > 0,5 doğru, 0,6 > 0,7 yanlış, 0,9 iki çiftte doğru. 0,50 *U*'yu yanlış sıraya bölmek; 0,875 ve 1,00 çift sayımı hatasıdır.

**Soru 3: c)** Doğru: yeni bir anomali 19 doğrulama anomalisiyle 20 değiştirilebilir skordan biridir; en küçük olma olasılığı 1/20. 44 test anomalisi için beklenen sayı 44/20 = 2,2. 0,05 tek bir test anomalisinin olasılığıdır; 2,3 44/19'dur (paydada 19 yanlış); 22 ise 44/2'dir (olasılığı yarım sanmak).

**Soru 4: d)** Doğru: skor 2,027 → 2,011 (hafif azaldı); eşik 2,1046 → 1,9719. Skor, n = 10 eşiğinin altında, n = 50 eşiğinin üstünde kaldı. Banka daha büyük olunca normal skorlar ve eşik düşer (Matematik 2). Eşik değişti; ışık bankada yok.

**Soru 5: b)** Doğru: *F*₁ = 2·300/(2·300 + 100 + 200) = 600/900 = 0,667. 0,750 duyarlıktır 300/(300 + 100); 0,600 duyarmadır 300/(300 + 200); 0,500 *TP*/(*TP* + *FP* + *FN*) (Jaccard) değeridir.

## Ders özeti

- VideoMAE tüp maskelemeyi %90 oranında uygular; zamansal artıklık bunu mümkün kılar. V-JEPA 2 pikseli değil gizli uzayı tahmin eder ve dikkatli yoklamayla değerlendirilir.
- Poz tahmininde ısı haritası Gauss hedefle, SimCC koordinatı eksen başına sınıflandırmayla kurulur. OKS anahtar nokta AP'sinin temelidir; ViTPose düz ViT, RTMPose CSPNeXt ve SimCC kullanır.
- CTC boş simge ve hizalama yollarıyla ileri algoritmasından türetilir; kod çözme açgözlü ya da ışın aramasıdır. Türkçe için ç, ğ, ı, İ, ö, ş, ü ve büyük-küçük harf dönüşümü denetlenir.
- Tek görüntüde derinlik ölçek belirsizdir; MiDaS kaybı ölçek ve kaymayı en küçük karelerle çözer. Depth Anything V2 sahte etiketle öğrenci eğitir; AbsRel ve δ < 1,25 ölçülür.
- Etiket kalitesi etiketleyiciler arası uyumla ölçülür. Aktif öğrenme belirsizlik (en düşük güven, marj, entropi) ve çeşitlilik (çekirdek küme) ile örnek seçer; model destekli ön etiketleme bütçeyi düşürür.
- PatchCore yalnız normal örnekle çalışır; WideResNet-50 orta seviye öznitelikleri hafıza bankasına koyar, en yakın komşu uzaklığı yama skorunu verir.
- Proje çıktısı: eğitim kare sayısına göre AUROC ve piksel F1, süre ve bellek tablosu; eşik doğrulamada seçilir, testte bir kez ölçülür.

## Gezinme

- Önceki ders: Derin Öğrenme 5.8 — Çoklu nesne takibi, metrik öğrenme ve ReID (yakında)
- Sonraki ders: yok
- Aşama dizini: [Derin Öğrenme 5 — Modern bilgisayarlı görü: dizin](https://rose-omer.github.io/ml-yol-haritasi/asama-5/index.html)
- Kod (depo): [https://github.com/rose-omer/ml-yol-haritasi](https://github.com/rose-omer/ml-yol-haritasi)

## Kaynaklar

Kaynak 1: [Tong ve ark. 2022 — VideoMAE: Masked Autoencoders are Data-Efficient Learners for Self-Supervised Video Pre-Training](https://arxiv.org/abs/2203.12602) — Konu 1: (arXiv 2203.12602). §3.1 görüntü MAE'sinin özeti ve denklem (1); §3.2 zamansal artıklık ve korelasyon; §3.3 zamansal örnekleme, küp gömme, tüp maskeleme, ortak uzay-zaman dikkati; §4.1 veri kümeleri; §4.2 Tablo 1 (çözücü derinliği, maske türü ve oranı, hedef, ön eğitim stratejisi, kayıp); §4.3 Tablo 2-4, Şekil 3 (maske oranı); Ek: mimari ve normalleştirilmiş küp pikselleri.

Kaynak 2: [Assran ve ark. 2025 — V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning](https://arxiv.org/abs/2506.09985) — Konu 1: (arXiv 2506.09985). §1 giriş ve katkılar; §2.1 mask-denoising, denklem (1), mimari ve 3B-RoPE; §2.2 ölçekleme (Şekil 3); §3.1 V-JEPA 2-AC, denklem (2)-(4); §3.2 enerji, denklem (5), CEM; §4 planlama deneyleri (Tablo 2-3); §5 dikkatli yoklama, Tablo 4; §6 eylem öngörüsü, Tablo 5; Ek A.1 (Tablo 9), A.3, C.1-C.2.

Kaynak 3:  — Konu 1: Ağırlıklar (Hugging Face, kurulu `transformers` 5.24.1): `MCG-NJU/videomae-base`, `MCG-NJU/videomae-base-finetuned-kinetics`, `facebook/vjepa2-vitl-fpc64-256`; ResNet-18 için `timm` 1.0.31, `resnet18.a1_in1k`. Veri: MOT17 eğitim dizileri (FRCNN), `asama-5/veri/MOT17`; etiket: dizi, yön, adım (kodla üretilir; insan etiketi yok).

Kaynak 4:  — Konu 1: Adla anılan, bu aşamaya indirilmeyen çalışmalar: R(2+1)D (Tran ve ark. 2018), TimeSformer (Bertasius ve ark. 2021), TSN (Wang ve ark. 2016), RoPE (Su ve ark. 2024), Cross-Entropy Method (Rubinstein 1997), V-JEPA birinci sürüm (Bardes ve ark. 2024), MoCo v3, DINOv2 (Ders 0013), Octo, Cosmos. Sayfa ve denklem numarası verilmedi; sayılar VideoMAE ve V-JEPA 2 makalelerinden aktarıldı.

Kaynak 5: [Xu ve ark. 2022 — ViTPose: Simple Vision Transformer Baselines for Human Pose Estimation](https://arxiv.org/abs/2204.12484) — Konu 2: (arXiv 2204.12484). §3.1 yapı sadeliği, denklem (1)-(3) (blok, klasik ve basit çözücü); §3.2 ölçeklenebilirlik; §3.3 esneklik; §3.4 damıtma, denklem (4)-(6); §4.1 uygulama ayrıntıları ve Tablo 1; §4.2 ve Tablo 2 (çözücü ve gövde).

Kaynak 6: [Jiang ve ark. 2023 — RTMPose: Real-Time Multi-Person Pose Estimation based on MMPose](https://arxiv.org/abs/2303.07399) — Konu 2: (arXiv 2303.07399). §3.1 SimCC ve Tablo 1; §3.2 eğitim teknikleri; §3.3 modül tasarımı, GAU, denklem (1)-(2); §3.4 mikro tasarım, denklem (3)-(6), Tablo 2 ve 3; §3.5 çıkarım hattı; Şekil 3 adım adım kazanç.

Kaynak 7:  — Konu 2: Ağırlıklar ve paketler (kurulu sürümler): HF `usyd-community/vitpose-base-simple` (`transformers` 5.24.1), HF `PekingU/rtdetr_r18vd`, RTMPose-m body7 256×192 ONNX (openmmlab, `rtmlib` 0.0.16, `onnxruntime` 1.32.0), `pycocotools` (OKS *σ*ᵢ sabitleri ve AP karşılaştırması). Veri: COCO val2017 kişi kutuları (`asama-5/veri/coco`), `vtest.avi` (OpenCV örnek videosu, Aşama 4).

Kaynak 8:  — Konu 2: Adla anılan, bu aşamaya indirilmeyen çalışmalar: SimCC (Li ve ark. 2022), UDP (Huang ve ark. 2020), DARK (Zhang ve ark. 2020), SORD (Diaz ve Marathe 2019), One Euro süzgeci (Casiez ve ark. 2012), BlazePose, CSPNeXt, COCO anahtar nokta değerlendirmesi. Sayfa ve denklem numarası verilmedi; sayısal ifadeler yalnız yukarıdaki iki makaleden ve bu dersin çalıştırmasından alındı. Aşağıdan yukarı yaklaşımın tek tek makaleleri bu ders için indirilmedi; Bölüm "Sezgi"deki karşılaştırma kavramsaldır.

Kaynak 9: [Liao ve ark. 2020 — Real-time Scene Text Detection with Differentiable Binarization](https://arxiv.org/abs/1911.08947) — Konu 3: (arXiv 1911.08947). §3 yöntem: yaklaşık basamak denk. (2), kayıp türevleri denk. (3)-(4), uyarlanır eşik, etiket üretimi denk. (6), kayıp denk. (7)-(9), çıkarım ve genişletme denk. (10).

Kaynak 10: [Shi ve ark. 2015 — An End-to-End Trainable Neural Network for Image-based Sequence Recognition and Its Application to Scene Text Recognition](https://arxiv.org/abs/1507.05717) — Konu 3: (arXiv 1507.05717). §2.1 öznitelik dizisi çıkarma, §2.2 dizi etiketleme (çift yönlü LSTM), §2.3 çeviri katmanı: CTC olasılığı denk. (1), sözlüksüz ve sözlüklü çözme (denk. (2)), §2.4 eğitim denk. (3).

Kaynak 11: [Li ve ark. 2021 — TrOCR: Transformer-based Optical Character Recognition with Pre-trained Models](https://arxiv.org/abs/2109.10282) — Konu 3: (arXiv 2109.10282). Özet: görüntü Transformer'ı ve metin Transformer'ı ile uçtan uca tanıma (Bölüm 6'da yalnız anıldı; kodlanmadı).

Kaynak 12:  — Konu 3: Paketler ve veri (kurulu sürümler): `rapidocr-onnxruntime` 1.4.4 ve içindeki PP-OCRv4 ONNX modelleri (`onnxruntime` 1.32.0), `pyclipper` 1.4.0 ve `shapely` 2.2.0 (Vatti ofseti, alan, çevre), PyTorch (`torch.nn.CTCLoss`), PIL (sentetik satırlar; Windows yazı tipleri). Bu ders için gerçek görüntü indirilmedi; bütün satırlar kodla üretildi.

Kaynak 13:  — Konu 3: Adla anılan, bu aşamaya indirilmeyen çalışmalar: CTC'nin özgün makalesi (Graves ve ark. 2006; denk. ve ileri-geri değişkenler Bölüm 4'te dersin kendi türetmesidir), PP-OCR (Du ve ark.), PaddleOCR, LSTM (Hochreiter ve Schmidhuber 1997; unutma kapısı Gers ve ark. 2000; kapı denklemleri ders kitabı metni `d2l` bölüm 12.1.2, denk. 12.5-12.6), BK ağacı, kavisli metin düzeltmesi (TPS tabanlı). Sayfa ve denklem numarası verilmedi.

Kaynak 14: [Yang ve ark. 2024 — Depth Anything V2](https://arxiv.org/abs/2406.09414) — Konu 4: (arXiv 2406.09414). §3 sentetik verinin kesinliği ve sınırları; §4 etiketsiz gerçek görüntülerin rolü; §5.1 üç adımlı hat; §5.2 veri sayıları, ters derinlik, `L_(ssi)` ve `L_(gm)`, en büyük %10 kayıp bölgesini atma; §7.1 DPT kod çözücü, eğitim ayarları, kayıp oranı 1:2; B.7 gradyan eşleme kaybının etkisi.

Kaynak 15: [Lin ve ark. 2025 — Depth Anything 3: Recovering the Visual Space from Any Views](https://arxiv.org/abs/2511.10647) — Konu 4: (arXiv 2511.10647). §3.1 formülasyon ve ışın gösterimi, denk. (1)-(2) kamera merkezi ve DLT; §3.2 tek transformer, kamera belirteci, Dual-DPT, Tablo 6 minimal hedef; §3.3 ve §4 öğretmen-öğrenci, denk. (8) ölçek ve kayma hizalaması; §4.4 metrik model, kanonik odak 300.

Kaynak 16:  — Konu 4: Paketler, modeller ve veri (kurulu sürümler): `depth-anything-3` 0.1.1 (PyPI, bağımlılıksız kuruldu), HF modelleri `depth-anything/Depth-Anything-V2-Small-hf`, `depth-anything/DA3-SMALL` ve `depth-anything/DA3METRIC-LARGE`; `transformers` 5.24.1, PyTorch 2.15; OpenCV `left*.jpg` ve `left_intrinsics.yml` (satranç tahtası, kare 25 mm); TUM RGB-D fr1/xyz (`asama-4/veri/tum`). Kaynak notundaki "bilinen uzaklık" varsayımı: tahta düzlemi, kare boyu 25 mm, kamera `left_intrinsics.yml`.

Kaynak 17:  — Konu 4: Adla anılan, bu aşamaya indirilmeyen çalışmalar: MiDaS (V2 metninde [56, 7]; ölçek ve kaymaya değişmez kayıp ve gradyan eşleme kaybı oradan), DPT (V2 metninde [55]), DINOv2, Metric3D, VGGT (Aşama 4, Ders 0032). Sayfa ve denklem numarası verilmedi.

Kaynak 18: [Roth ve ark. 2022 — Towards Total Recall in Industrial Anomaly Detection (PatchCore)](https://arxiv.org/abs/2106.08265) — Konu 5: (arXiv 2106.08265). §3.2 çekirdek küme ile azaltılmış hafıza bankası: minimax tesis yeri amacı (denk. (5)), açgözlü yaklaşım, NP-zorluk, Johnson-Lindenstrauss rastgele izdüşümü; Algoritma 1. Bu ders açgözlü k-merkezi ve izdüşümü buradan alır; PatchCore'un kendisi Ders 0040'ta. Konu 6: (arXiv 2106.08265). §3.1 yerel yama özniteliği ve hafıza bankası (denk. (1)-(4)), §3.2 çekirdek küme (denk. (5), Algoritma 1, Johnson-Lindenstrauss izdüşümü), §3.3 anomali skoru ve yeniden ağırlık (denk. (6)-(7)), harita büyütme ve Gauss *σ* = 4; §4.1 veri ve metrikler (AUROC, piksel AUROC, PRO); Tablo 1-2 (MVTec AD ortalamaları); ek A (WideResNet-50, blok 2 ve 3). Konu 7: (arXiv 2106.08265). §3.1-3.3 (yama özniteliği, çekirdek küme, skor ve yeniden ağırlık; denk. (4)-(7), Algoritma 1); §4.3 çıkarım süresi (omurga dahil); §4.5 az örnekli (low-shot) anomali tespiti ve Şekil 6 (1 ile 50 eğitim örneği); ek C.1 ve C.4 (az örnek sayıları ve kalan yanlış sınıflamalar, F1-optimal çalışma noktası).

Kaynak 19:  — Konu 5: Murphy, *Probabilistic Machine Learning: An Introduction* (PML1, çevrimiçi sürüm, 18 Nisan 2025), §19.4 Aktif öğrenme (s. 650-651): havuz tabanlı, akış tabanlı, sorgu sentezi; denk. (19.46) karar kuramsal, (19.47)-(19.51) bilgi kuramsal fayda, en büyük entropi örneklemesi ve BALD; §19.4.3 toplu aktif öğrenme.

Kaynak 20: [Akcay ve ark. 2022 — anomalib](https://arxiv.org/abs/2202.08341) — Konu 5: (arXiv 2202.08341). Çekirdek küme yaklaşımının (Sener ve Savarese, ICLR 2018) anomalib'de kullanıldığı yer; kaynak listesinde [19]. Konu 6: (arXiv 2202.08341). Kütüphane yapısı, `KCenterGreedy` bileşeni, PatchCore ve PaDiM uygulamaları, MVTec `bottle` örneği (§4.2). Konu 7: (arXiv 2202.08341). Kütüphane yapısı; skor normalleştirme ve doğrulamada F1'e göre uyarlamalı eşik; PatchCore örneği (§4.2).

Kaynak 21:  — Konu 5: Veri ve yazılım: CIFAR-10 (`asama-5/veri/cifar-10-batches-py`), COCO128 (`asama-5/veri/coco128`), `asama-4/veri/opencv/vtest.avi`; `timm` 1.0.31 `resnet18.a1_in1k`; `transformers` 5.24.1 `PekingU/rtdetr_r18vd`; PyTorch 2.15.0; scikit-learn `cohen_kappa_score` doğrulama için.

Kaynak 22:  — Konu 5: Adla anılan, bu aşamaya indirilmeyen çalışmalar: Sener ve Savarese 2018 (çekirdek küme ile aktif öğrenme), Cohen 1960 (kappa), Settles'ın aktif öğrenme derlemesi (PML1'de [Set12]), CVAT ve Label Studio belgeleri, Grounding DINO ve SAM ailesi (Ders 0023 ve 0027'nin kaynağı), BALD (Houlsby ve ark., PML1'de [Hou+12]). Sayfa ve denklem numarası verilmedi; CVAT ve Label Studio bu makinede çalıştırılmadı.

Kaynak 23:  — Konu 6: Veri ve yazılım: MVTec AD `bottle` sınıfı (CC BY-NC-SA 4.0; Hugging Face yansısı `TheoM55/mvtec_anomaly_detection`, `asama-5/veri/mvtec_0040`); `timm` 1.0.31 `wide_resnet50_2.tv_in1k`; anomalib 2.8.0; lightning 2.6.6; PyTorch 2.15.0; scikit-learn `roc_auc_score` ve `precision_recall_curve` doğrulama için.

Kaynak 24:  — Konu 6: Adla anılan, bu aşamaya indirilmeyen çalışmalar: MVTec AD (makalede [5]), PRO tanımı ([6]), PaDiM ([14]), SPADE ([10]), Johnson-Lindenstrauss teoremi ([11]), EfficientAD. Sayfa ve denklem numarası verilmedi; EfficientAD hakkında sayı verilmedi ve ölçülmedi.

Kaynak 25:  — Konu 7: Veri ve yazılım: MVTec AD `bottle` sınıfı (CC BY-NC-SA 4.0; `asama-5/veri/mvtec_0040`); `timm` 1.0.31 (`wide_resnet50_2.tv_in1k` ve `wide_resnet50_2.racm_in1k`); anomalib 2.8.0; lightning 2.6.6; PyTorch 2.15.0; scikit-learn `roc_auc_score`.

Kaynak 26:  — Konu 7: Ders 0040 (PatchCore, bu dersin kod ve metin temeli): [Anomali tespiti: PatchCore](0040-anomali-tespiti-patchcore.html).

Takıldığın adımı yorumlara yaz; ders numarasını ve adımı belirt.
