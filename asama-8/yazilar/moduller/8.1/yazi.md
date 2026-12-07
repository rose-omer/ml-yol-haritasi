# Derin Öğrenme 8.1 — GPU, CUDA ve profil çıkarma: roofline, CUDA, bellek, akışlar ve Nsight

Derin Öğrenme Türkçe · Aşama 8 · Ders 8.1 · Okuma süresi: yaklaşık 291 dk

**Bu dersin sonunda:**

- CPU ile GPU'nun tasarım farkını gecikme ve verimle açıklar, doluluğu elle hesaplar, matris çarpımı, toplama, evrişim ve softmax için aritmetik yoğunluğu türetir, roofline sınırını ispatlar ve ölçtüğün noktaları üzerine koyarsın.
- Çekirdeği ızgara, blok ve iş parçacığı olarak kurar, 1B ve 2B küresel indisi, tavan bölmeyle blok sayısını ve sınır denetimini yazar, warp ayrışmasını ve doluluğu hesaplarsın.
- Her bellek alanını kapsam, gecikme ve bant genişliğiyle sıralar, birleştirilmiş erişimi sektör sayısıyla hesaplar, transpozu paylaşımlı bellek ve +1 dolguyla yazar, karo matris çarpımında küresel okumanın azalmasını ispatlarsın.
- Akışların sıra kuralını, kopya-hesap örtüşmesinin üç koşulunu ve hat süresi formülünü türetir, çift tampon kurar, küçük bir CNN'i CUDA Graph ile yakalayıp batch 1 gecikmesini ölçersin.
- Gecikmeyi ve verimi ayırır, p50, p95, p99'u hesaplar, Little yasasını ispatlar, ResNet-50 hattını nsys ve PyTorch profiler ile ölçüp darboğazı dört sınıftan birine koyarsın.
- Her konunun CuPy ve PyTorch kodunu çalıştırır, ölçtüğün değeri kâğıttaki hesapla karşılaştırırsın.

## Bu derste

- Konu 1: GPU mimarisi ve roofline modeli
- Konu 2: CUDA iş parçacığı hiyerarşisi
- Konu 3: CUDA bellek hiyerarşisi ve birleştirilmiş erişim
- Konu 4: Akışlar, eşzamansız kopya ve CUDA Graphs
- Konu 5: Çıkarım profili: Nsight Systems ve PyTorch profiler

## Konu 1: GPU mimarisi ve roofline modeli

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 (Aşama 3, Ders 0028): `t0 = time.perf_counter(); C = A @ B; t1 = time.perf_counter()` GPU'da neden yanlış süre verir?

**Soru 2.** Soru 2 (Aşama 3, Ders 0006): *A* ∈ ℝᵐˣᵏ, *B* ∈ ℝᵏˣⁿ. *C* = *AB* kaç kayan nokta işlemi (FLOP) tutar?

**Soru 3.** Soru 3 (Aşama 3, Ders 0027): float16 ile bfloat16'nın bit düzeni nasıl ayrılır? Hangisi float32 ile aynı aralığı kapsar?

### Neden gerekli

Aşama 8 bir modeli hızlı ve ucuz çalıştırmayı öğretir. Nicemleme, budama, TensorRT, kaynaştırma: hepsi "daha hızlı" vaat eder. Ama bir işlemi hızlandırmanın yolu, onu neyin yavaşlattığına bağlıdır. İki olası darboğaz vardır:

- **Hesap sınırlı (compute-bound) işlem.** Hesap birimleri tam meşguldür. Hızlandırmak için daha hızlı hesap birimi gerekir: tensör çekirdeği, daha düşük duyarlıklı tip (FP16, FP8, INT8).
- **Bellek sınırlı (memory-bound) işlem.** Hesap birimleri veri bekler. Hızlandırmak için daha az bayt taşımak gerekir: kaynaştırma (Aşama 3, Ders 0028), daha küçük tip, ara sonucu belleğe yazmamak.

Yanlış teşhis boşa emektir. Bellek sınırlı bir eleman bazlı işlemi tensör çekirdeğine taşımak hiçbir şey kazandırmaz. Roofline modeli bu teşhisi iki sayıyla yapar: işlemin aritmetik yoğunluğu ve donanımın kırılma noktası. Bu ders iki sayıyı da sıfırdan kurar. Modülün sonraki dersleri (CUDA iş parçacığı ve bellek hiyerarşisi, akışlar, profil çıkarma) bu dersin dilini kullanır.

### Sezgi

**CPU bir spor araba, GPU bir otobüs filosudur.** Spor araba bir kişiyi en kısa sürede götürür: gecikme (latency) düşüktür. Otobüs filosu saatte en çok kişiyi taşır: verim (throughput) yüksektir. Tek bir yolcu için otobüs yavaştır. Bir milyon yolcu için spor araba umutsuzdur.

CPU çekirdeği tek bir komut akışını hızlı bitirmek için tasarlanır. Alanının büyük kısmı hesaba değil, beklemeyi azaltmaya gider: büyük önbellek, dallanma tahmini, sıra dışı yürütme. GPU ise aynı alana binlerce basit hesap birimi koyar. Bellekten veri beklemeyi azaltmaz; *gizler*. Bir grup iş parçacığı veri beklerken başka bir grup hesap yapar (Şekil 3). Bunun için çok sayıda iş parçacığı hazır beklemelidir. "Doluluk" bu hazır bekleyen iş parçacığının ölçüsüdür.

![CPU ile GPU'nun alan dağılımı](gorsel/k1-sek-01.png)

*Şekil 1. Alan dağılımının şeması (ölçekli değildir). CPU alanını denetime ve önbelleğe ayırır; az ama güçlü çekirdeği vardır. GPU aynı alanı çok sayıda basit hesap birimine ayırır (yeşil kareler). Kesin sayılar Bölüm 2'de: RTX 5070 Ti'de 70 SM × 128 = 8960 CUDA çekirdeği.*

**Roofline sezgisi.** Bir mutfak düşün. Aşçı dakikada en çok *P*ₜₑₚₑ yemek yapar. Kiler kapısından dakikada en çok *B* kilo malzeme gelir. Bir yemek 1/*I* kilo malzeme ister. O hâlde kapı dakikada en çok *I*·*B* yemeklik malzeme getirir. Aşçı ne kadar hızlı olursa olsun, dakikada min(*P*ₜₑₚₑ, *I*·*B*) yemekten fazlası çıkmaz. Malzemesi çok, işçiliği az yemekte (küçük *I*) kapı darboğazdır. İşçiliği çok yemekte (büyük *I*) aşçı darboğazdır. Roofline modeli budur.

### Matematik: adım adım

**Gösterim.** *W*: bir işlemin kayan nokta işlemi sayısı (FLOP). *Q*: işlemin DRAM ile çip arasında taşıdığı bayt. *t*: süre (s). *P* = *W*/*t*: başarım (FLOP/s). *P*ₜₑₚₑ: donanımın tepe hesap gücü. *B*: DRAM bant genişliği (bandwidth, bayt/s). *I* = *W*/*Q*: aritmetik yoğunluk. *s*: bir elemanın bayt sayısı (FP32 için 4, FP16 için 2). Bu derste *B* batch boyutu *değildir*; batch boyutunu *N* ile yazıyoruz. Kısaltmalar: 1 TFLOP/s = 10¹² FLOP/s, 1 GB/s = 10⁹ bayt/s (veri sayfası ondalık birim kullanır). 1 KB = 1024 bayt, 1 MB = 2²⁰ bayt (bellek boyutlarında).

#### 1. CPU ile GPU: gecikme odaklı ve verim odaklı tasarım

Bir bellek okuması yüzlerce saat döngüsü sürer. Bu süre boyunca okuyan iş parçacığı bekler. İki çözüm vardır:

1. **Beklemeyi azalt (CPU).** Veriyi önbellekte tut, sonraki adresi tahmin et, bağımsız komutları sıra dışı yürüt. Tek iş parçacığı hızlanır; alan ve güç bu işe harcanır.
2. **Beklemeyi gizle (GPU).** Beklerken başka iş parçacığına geç. Geçiş bedava olmalı. Bu yüzden GPU her warp'ın yürütme bağlamını (program sayacı, yazmaçlar) warp'ın ömrü boyunca çipte tutar; CUDA Programming Guide §3.2.2.2: "switching between warps incurs no cost". Bir SM'de aynı anda en çok 48 warp, yani 1536 iş parçacığı yerleşik kalabilir (hesap yeteneği 12.x; CUDA Programming Guide, Tablo 33).

**Kaç iş parçacığı gerekir?** Belleği tam hızda kullanmak için, her an "yolda" belli miktarda veri olmalıdır: yolda bayt = *B*×gecikme. Bu ilişkinin genel biçimi (Little yasası) Ders 0005'tedir. Burada yalnız büyüklüğü görelim. *Varsayım:* DRAM gecikmesi 500 ns olsun (bu sayı örnek içindir; veri sayfasında yoktur). 896·10⁹×500·10⁻⁹ = 448 000 bayt yolda olmalı. 70 SM'e bölünce SM başına 6400 bayt. Bir warp tek komutla 32 × 4 = 128 bayt okursa, SM başına 50 okuma komutu aynı anda yolda olmalıdır. Bunu tek iş parçacığı sağlayamaz; çok sayıda warp sağlar.

> **Sonuç: tasarım farkı.** CPU gecikmeyi azaltır; GPU gecikmeyi çok sayıda hazır warp ile gizler. GPU'da hız, yeterince iş parçacığı ve yeterince bağımsız işle gelir.

#### 2. Akış çoklu işlemcisi (streaming multiprocessor, SM)

CUDA Programming Guide, §1.2.2: "the GPU can be considered to be a collection of Streaming Multiprocessors (SMs)". Bir iş parçacığı bloğunun (thread block) bütün iş parçacıkları tek bir SM'de çalışır; bloklar SM'lere hiçbir sıra garantisi olmadan dağıtılır (§1.2.2.1). Blok kavramının ayrıntısı Ders 0002'dedir.

RTX Blackwell mimari belgesi (whitepaper, s. 10) SM'yi şöyle verir: 128 CUDA çekirdeği, 4 adet 5. nesil tensör çekirdeği, 1 RT çekirdeği, 4 doku birimi, 256 KB yazmaç dosyası (register file), 128 KB L1/paylaşımlı bellek. Aynı belgenin Şekil 5'i (s. 11) SM'yi dört işlem bölümüne ayırır. Her bölümde:

- **Warp zamanlayıcı ve gönderim birimi (warp scheduler + dispatch).** Şekildeki etiket: "32 thread/clk". Her saat döngüsünde hazır bir warp seçer, onun bir komutunu 32 iş parçacığına birden verir.
- **Yazmaç dosyası:** 16 384 × 32 bit = 64 KB. Dört bölüm × 64 KB = 256 KB; metindeki değerle aynı. SM başına 4×16 384 = 65 536 adet 32 bit yazmaç eder; CUDA Programming Guide Tablo 34 de "64 K" verir.
- **FP32/INT32 çekirdekleri.** 128/4 = 32 tane (bölme bizim; şekil sayıyı yazmaz). Blackwell'de bu çekirdekler birleşiktir: bir saat döngüsünde ya FP32 ya INT32 işler (whitepaper, s. 12). CUDA çekirdeği (CUDA core) bu birimlerin pazarlama adıdır; "çekirdek fonksiyonu" (kernel) ile karıştırma.
- **Bir tensör çekirdeği (tensor core).** Küçük matris çarpımını tek komutla yapar (Bölüm 9).
- Yükle/sakla birimleri (LD/ST) ve özel fonksiyon birimi (SFU; üs, sinüs gibi).

Dört bölüm 128 KB L1 veri önbelleğini ve paylaşımlı belleği (shared memory) paylaşır. Paylaşımlı bellek, bloğun iş parçacıklarının ortak kullandığı, yazılımla yönetilen hızlı bellektir (Ders 0003). RTX 5070 Ti'de 70 SM vardır (whitepaper Tablo 5; `torch.cuda.get_device_properties` da 70 verir).

![Blackwell SM'sinin dört işlem bölümü](gorsel/k1-sek-02.png)

*Şekil 2. Bir Blackwell SM'si, whitepaper Şekil 5'e (s. 11) göre sadeleştirilmiş. Her bölümde bir warp zamanlayıcı, 64 KB yazmaç dosyası, 32 FP32/INT32 çekirdeği ve bir tensör çekirdeği vardır. Çizilmeyenler: LD/ST birimleri, SFU, doku birimleri, RT çekirdeği. "32 FP32/INT32" sayısı 128/4 bölmesinden gelir.*

#### 3. SIMT yürütme ve warp

CUDA Programming Guide §1.2.2.2: "Within a thread block, threads are organized into groups of 32 threads called warps." Aynı bölüm devam eder: warp, çekirdek fonksiyonunu SIMT (single instruction, multiple threads; tek komut, çok iş parçacığı) biçiminde yürütür. Anlamı:

![Türetme kartı: 3. SIMT yürütme ve warp](gorsel/k1-tur-01.png)

*Türetme kartı: SIMT yürütme ve warp (adımlar numaralı).*

![Dört warp ile bellek gecikmesinin gizlenmesi](gorsel/k1-sek-03.png)

*Şekil 3. Gecikmeyi gizleme, örnek sayılarla. Her warp 40 döngü hesap yapar, sonra 120 döngü bellek bekler. Dört warp sırayla çalışınca zamanlayıcı hiç boş kalmaz: 4×40 = 160 ≥ 40 + 120. Tek warp olsaydı zamanlayıcı her 160 döngünün 120'sinde boş kalırdı. Sayılar gösterim içindir, ölçüm değildir.*

Şekil 3 genel bir kural verir. Bir warp *c* döngü hesap yapıp *w* döngü bekliyorsa, zamanlayıcıyı doldurmak için en az ⌈(*c* + *w*)/*c*⌉ warp gerekir. Örnekte ⌈160/40⌉ = 4.

#### 4. Doluluk (occupancy)

**Tanım** (CUDA C++ Best Practices Guide §11.1): "Occupancy is the ratio of the number of active warps per multiprocessor to the maximum number of possible active warps." Hesap yeteneği 12.x için en çok etkin warp 48'dir. Yani

![Formül: \text{doluluk} = \frac{\text{SM başına etkin warp}}{48}. \tag{1}](gorsel/k1-form-01.png)

Bir SM'ye kaç blok sığar? Dört kaynak sınırlar. Değerler hesap yeteneği 12.x için, CUDA Programming Guide Tablo 33 ve 34'ten. Bu makinede `torch.cuda.get_device_properties` aynı değerleri verir (kodun 2. bölümü).

![Tablo](gorsel/k1-tab-01.png)

Son satırdaki *S*ᵣ, sürücünün her blok için ayırdığı paylaşımlı bellektir. Yeni belge bu sayıyı açıkça vermez; SM (100 KB) ile blok (99 KB) sınırı arasındaki 1 KB fark bununla uyumludur. Kodun 3. bölümü onu ölçer: sürücünün occupancy API'si 32 durumun 32'sinde *S*ᵣ = 1 KB ile, ancak 27'sinde *S*ᵣ = 0 ile uyar. Bu derste *S*ᵣ = 1 KB alıyoruz ve bunu bir ölçüm olarak işaretliyoruz.

**Formül.** SM başına blok sayısı dört sınırın en küçüğüdür:

![Formül: n_b = \min\left( \left\lfloor \frac{48}{W_b} \right\rfloor,\; 24,\; \left\lfloor \frac{65\,536}{r\,T} \right\rfloor,\; \left\lfloor \frac{100}{S_b + S_r} \right\rfloor \right), \qquad \text{doluluk} = \frac{n_b\, W_b}{48}. \tag{2}](gorsel/k1-form-02.png)

**Türetme.** Her sınır aynı akıldan çıkar.

![Türetme kartı: 4. Doluluk (occupancy)](gorsel/k1-tur-02.png)

*Türetme kartı: Doluluk (occupancy) (adımlar numaralı).*

**Varsayımlar.** (a) Yazmaçlar gerçekte belli birimlerle (granülerlik) ayrılır; *r* yukarı yuvarlanabilir. Bu derste *r*'yi 8'in katı seçiyoruz; kodun sürücüyle karşılaştırması bu durumda tam uyar. (b) Paylaşımlı bellek, L1 ile aynı 128 KB'tan bölünür; bölme çekirdek fonksiyonu başına ayarlanabilir (CUDA Programming Guide §3.2.6, "carveout"; 12.0 için seçenekler 0, 8, 16, 32, 64 ve 100 KB). Formül, paylaşımlı belleğe en çok payın (100 KB) verildiğini varsayar. (c) Doluluk "teorik" bir üst sınırdır. Gerçekte bloklar farklı anlarda biter; ölçülen (achieved) doluluk daha düşük olabilir.

**Doluluk amaç değildir.** Doluluk yalnız gecikmeyi gizlemenin bir aracıdır. Şekil 3'teki koşul sağlandıktan sonra daha çok warp bir şey kazandırmaz. Çok yazmaç kullanan bir çekirdek fonksiyonu düşük dolulukla en hızlı olabilir: veriyi yazmaçta tuttuğu için bellek trafiği azalır. Best Practices Guide §10.2.7.1 tersine durumu da anar: yazmaç yetmezse (register pressure) derleyici veriyi yavaş yerel belleğe taşır.

#### 5. Veri sayfasından tepe FLOP/s ve bant genişliği

Kaynak: NVIDIA RTX Blackwell GPU Architecture, Ek B, Tablo 5 (s. 51-53), RTX 5070 Ti sütunu. Tablonun dipnotu: "Peak rates are based on GPU Boost Clock." Ürün sayfası (nvidia.com) aynı çekirdek sayısını, saat hızını ve bellek genişliğini verir; bant genişliğini vermez.

![Tablo](gorsel/k1-tab-02.png)

Tablo her tensör değerini iki kez verir: biri yoğun (dense), ötekisi seyreklik (sparsity) özelliğiyle. Yukarıda yalnız yoğun değerler var; seyrek değer tam iki katıdır (ör. FP4 1406). Ürün sayfasındaki "1406 AI TOPS" seyrek FP4 değeridir.

**Tepe FP32'yi türet.**

![Türetme kartı: 5. Veri sayfasından tepe FLOP/s ve bant genişliği](gorsel/k1-tur-03.png)

*Türetme kartı: Veri sayfasından tepe FLOP/s ve bant genişliği (adımlar numaralı).*

![Formül: P_{tepe} = (\text{SM sayısı}) \times (\text{birim/SM}) \times (\text{FLOP/birim/döngü}) \times f_{saat}. \tag{3}](gorsel/k1-form-03.png)

**Tensör çekirdeğinin döngü başına işi.** (3)'ü tersine çöz: 87,9·10¹²/(2×280×2,452·10⁹) = 64,0 FMA. Yani tablo, her tensör çekirdeğinin her döngüde 64 FP16 FMA yaptığını (FP32 birikimle) söyler. FP16 birikimle 128.

**Bant genişliğini türet.**

![Türetme kartı: 5. Veri sayfasından tepe FLOP/s ve bant genişliği](gorsel/k1-tur-04.png)

*Türetme kartı: Veri sayfasından tepe FLOP/s ve bant genişliği (adımlar numaralı).*

![Formül: B = \frac{(\text{hat başına veri hızı}) \times (\text{arayüz genişliği, bit})}{8}. \tag{4}](gorsel/k1-form-04.png)

**Veri sayfası bir taban değildir.** Değerler boost saatinde hesaplanır. Kart bu saatin üstüne çıkabilir: `nvidia-smi` bu kartta en yüksek SM saatini 3090 MHz gösterir (kodun 2. bölümü). Saat yükselirse hesap tepesi (3)'e göre orantılı yükselir; bant genişliği değişmez. Bu yüzden ölçülen FP16 matris çarpımı 87,9 TFLOP/s'yi geçebilir (Bölüm 5 çıktısı). Ayrıca ürün sayfasının notu: kart üreticileri değerleri değiştirebilir.

#### 6. Aritmetik yoğunluk (arithmetic intensity)

**Tanım.**

![Formül: I = \frac{W}{Q} \quad \left[\frac{\text{FLOP}}{\text{bayt}}\right]. \tag{5}](gorsel/k1-form-05.png)

*W* işlemin FLOP sayısıdır. *Q* ise DRAM ile çip arasında taşınan bayttır; önbellek içindeki trafik sayılmaz. Bu derste *Q* için *en az trafiği* kullanıyoruz: her girdi bir kez okunur, her çıktı bir kez yazılır. Gerçek trafik bundan büyük olabilir (önbelleğe sığmayan veri yeniden okunur). O hâlde gerçek yoğunluk ≤ hesapladığımız yoğunluktur. Tersine bir durum da var: ölçüm döngüsünde veri bir önceki çağrıdan L2'de kalırsa DRAM trafiği en az trafiğin de altına iner. Bölüm 5'teki ölçümde bunu göreceğiz.

#### 7. Roofline modeli

Model Williams, Waterman ve Patterson'ındır (Communications of the ACM, 2009). Kaynak notundaki formül:

![Formül: P \le \min\left(P_{tepe},\; I\cdot B\right). \tag{6}](gorsel/k1-form-06.png)

**Varsayımlar.** (V1) İşlem *W* FLOP yapar ve DRAM'den *Q* bayt taşır. (V2) Hesap birimleri saniyede en çok *P*ₜₑₚₑ FLOP yapar. (V3) Bellek saniyede en çok *B* bayt taşır. (V4) Hesap ile bellek trafiği birbirini bekletmez; en iyi durumda tam örtüşür.

**İspat.**

![Türetme kartı: 7. Roofline modeli](gorsel/k1-tur-05.png)

*Türetme kartı: Roofline modeli (adımlar numaralı).*

**(V4) ne işe yarar?** (V4) sınırı geçerli kılmaz; ulaşılabilir kılar. Tam örtüşmede süre max(*W*/*P*ₜₑₚₑ, *Q*/*B*)'ye inebilir. Örtüşme yoksa daha sıkı sınır *t* ≥ *W*/*P*ₜₑₚₑ + *Q*/*B* olur.

**Kırılma noktası (ridge point).** İki terim eşit olduğunda: `I^⋆ B = P_(tepe)`, yani

![Formül: I^\star = \frac{P_{tepe}}{B}. \tag{7}](gorsel/k1-form-07.png)

- `I < I^⋆`: *IB* < *P*ₜₑₚₑ. Sınırı bellek koyar: **bellek sınırlı**. Başarım *I*'yla doğru orantılı büyür.
- `I > I^⋆`: sınırı hesap koyar: **hesap sınırlı**. Başarım *P*ₜₑₚₑ'de düzleşir.

**Neden log-log çizilir?** *P* = *IB* iki yanın logaritmasıyla log₁₀ *P* = log₁₀ *I* + log₁₀ *B* olur: eğimi 1 olan doğru. *B* değişince doğru kayar, eğim değişmez. Tavan yatay doğrudur. Grafik bu yüzden bir "çatı" gibi görünür (Şekil 4).

**RTX 5070 Ti'nin kırılma noktaları** (Tablo 5 ve (7)):

- FP32 (CUDA çekirdeği) ve TF32 (tensör): 43,9·10¹²/896·10⁹ = 49,0 FLOP/bayt.
- FP16/BF16 tensör, FP32 birikim: 87,9/0,896 = 98,1.
- FP16 tensör, FP16 birikim: 196,2. INT8 tensör: 392,3 işlem/bayt.

Hızlı tip kırılma noktasını sağa iter. Aynı işlem FP32'de hesap sınırlıyken FP16 tensörde bellek sınırlı olabilir.

**Çok tavan, çok çatı.** Her hesap birimi kendi tavanını, her bellek düzeyi kendi eğik doğrusunu verir. Çalışma kümesi L2'ye (48 MB) sığarsa DRAM doğrusunun üstündeki L2 doğrusu geçerli olur (hiyerarşik roofline). Nsight Compute bu grafikleri çizer (aşağıda komut).

![Roofline modelinin şeması](gorsel/k1-sek-04.png)

*Şekil 4. Roofline şeması. Mavi çatı: min(*P*ₜₑₚₑ, *IB*). Turuncu kesikli: aynı eğimde ama daha yüksek L2 doğrusu; çalışma kümesi L2'ye sığınca geçerli olur. Noktalar işlem türlerinin tipik yeridir: eleman bazlı toplama ve softmax eğik bölgede, büyük matris çarpımı tavanda. Küçük matris çarpımı çatının altında kalır: çekirdek fonksiyonu başlatma yükü baskındır (kodda ölçülür). Gerçek ölçümler Şekil 5'tedir.*

#### 8. Dört işlemin aritmetik yoğunluğu

**(a) Matris çarpımı** *C* = *AB*, *A*: *m*×*k*, *B*: *k*×*n*, eleman *s* bayt.

![Türetme kartı: 8. Dört işlemin aritmetik yoğunluğu](gorsel/k1-tur-06.png)

*Türetme kartı: Dört işlemin aritmetik yoğunluğu (adımlar numaralı).*

**(b) Eleman bazlı toplama** *c* = *a* + *b*, *n* eleman.

![Türetme kartı: 8. Dört işlemin aritmetik yoğunluğu](gorsel/k1-tur-07.png)

*Türetme kartı: Dört işlemin aritmetik yoğunluğu (adımlar numaralı).*

**(c) Evrişim** (kanal simgeleri Aşama 5, Ders 0001'deki gibi; genişliği *W* FLOP sayısıyla karışmasın diye *G* yazıyoruz), girdi *N*×*C*ᵢₙ×*H*×*G*, *C*ₒᵤₜ çıkış kanalı, *k*×*k* çekirdek, adım 1, dolgu ⌊*k*/2⌋ (çıktı *H*×*G*), grup sayısı *g*.

![Türetme kartı: 8. Dört işlemin aritmetik yoğunluğu](gorsel/k1-tur-08.png)

*Türetme kartı: Dört işlemin aritmetik yoğunluğu (adımlar numaralı).*

**(d) Softmax**, *R* satır, *C* sütun, satır boyunca.

![Türetme kartı: 8. Dört işlemin aritmetik yoğunluğu](gorsel/k1-tur-09.png)

*Türetme kartı: Dört işlemin aritmetik yoğunluğu (adımlar numaralı, sonuç kutusu en altta).*

#### 9. Tensör çekirdeği: veri tipleri ve 8'in katı boyut

**Desteklenen girdi tipleri.** CUDA Programming Guide Tablo 36, hesap yeteneği 12.x satırı: TF32, BF16, FP16, FP8, FP6, FP4, INT8. FP64 ve INT4 bu satırda yoktur. Hızları Tablo 5'te (Bölüm 5) okuduk. Üç gözlem:

- FP16 ile BF16 aynı hızdadır (87,9; FP32 birikim). Seçim hıza değil, aralığa göre yapılır (Soru 3).
- FP16 birikimli hız (175,8) FP32 birikimlinin iki katıdır. PyTorch'un FP16 matris çarpımı FP32'de biriktirir; doğru tavan 87,9'dur.
- TF32 (19 bitlik iç format: 8 bit üs, 10 bit mantis) FP32 tensörleri tensör çekirdeğinde çarpar. Tavanı 43,9: bu kartta CUDA çekirdeği FP32 tavanıyla aynıdır. PyTorch'ta matris çarpımı için TF32 varsayılan olarak kapalıdır; kod onu açıkça kapatır (`torch.backends.cuda.matmul.allow_tf32 = False`).

**Boyutlar neden 8'in ya da 16'nın katı?**

![Türetme kartı: 9. Tensör çekirdeği: veri tipleri ve 8'in katı boyut](gorsel/k1-tur-10.png)

*Türetme kartı: Tensör çekirdeği: veri tipleri ve 8'in katı boyut (adımlar numaralı).*

Kodun 6. bölümü bunu ölçer: *n* = 4095 ve 4097, 8'in katı komşularından belirgin yavaş çıkar. *n* = 4096 ise 8'in katı komşularından da hızlıdır: 4096 daha büyük karolara da tam bölünür. Kütüphanenin hangi karoyu seçtiğini ölçmedik; bu yalnız bir açıklama adayıdır.

#### 10. `nvidia-smi` ile GPU durumunu okumak

`nvidia-smi` sürücüyle gelir. Sorgu biçimi CSV verir; alan adlarının tam listesi `nvidia-smi --help-query-gpu` ile basılır:

```
nvidia-smi --query-gpu=name,driver_version,clocks.sm,clocks.max.sm,clocks.mem,clocks.max.mem,power.draw,power.limit,temperature.gpu,utilization.gpu,memory.used,memory.total --format=csv
```

- `clocks.sm` anlık SM saatidir; `clocks.max.sm` en yüksek değerdir. Boşta saat yüzlerce MHz'e iner; bu yüzden ölçümden önce ısınma gerekir. Kod çıktısındaki başlangıç değeri (2647 MHz, kullanım %9) GPU'yu paylaşan canlı uygulamanın yükünden gelir.
- `clocks.mem` bu kartta en çok 14 001 MHz gösterir. Veri sayfasındaki hat başına 28 Gbps bunun iki katıdır; ilişkiyi yalnız sayı olarak not ediyoruz.
- `power.draw` ve `power.limit`: anlık güç ve sınır (300 W, TGP ile aynı). Güç sınırına dayanan kart saatini düşürür.
- `temperature.gpu`: sıcaklık arttıkça saat düşebilir. Uzun ölçümlerde saati ve sıcaklığı rapora yaz.
- `utilization.gpu`: son örnekleme aralığında en az bir çekirdek fonksiyonu çalışan zamanın yüzdesidir. %100 olması hesap birimlerinin dolu olduğu anlamına gelmez.

**Bu makinede çalıştırılmadı: Nsight Compute.** Teorik ve ölçülen doluluğu ve bir çekirdek fonksiyonunun roofline üzerindeki yerini Nsight Compute (`ncu`) ölçer. Bölüm adları Nsight Compute Profiling Guide'dan:

```
ncu --section SpeedOfLight --section SpeedOfLight_RooflineChart --section Occupancy --section LaunchStats -o rapor0001 python asama-8/kod/0001_roofline.py
ncu --import rapor0001.ncu-rep --page details
```

`ncu` bu makinede kurulu değildir. Yerine: doluluk için sürücünün occupancy API'si (kodun 3. bölümü), roofline için CUDA olaylarıyla süre ve elle sayılmış *W*, *Q* (kodun 5. bölümü).

### Elle örnek

#### Adım 1: RTX 5070 Ti'nin roofline'ı

- `P_(FP32) = 8960×2×2,452·10^9 = 43 940·10^9` FLOP/s = 43,94 TFLOP/s.
- *B* = 28·10⁹×256/8 = 896·10⁹ bayt/s.
- `I^⋆_(FP32) = 43,9/0,896 = 49,00`; `I^⋆_(FP16) = 87,9/0,896 = 98,10`.
- Tensör çekirdeği başına döngü başına FMA: 87,9·10¹²/(2×70×4×2,452·10⁹) = 87,9·10¹²/1,373·10¹² = 64,0.

#### Adım 2: doluluk

Blok *T* = 256 iş parçacığı, *r* = 64 yazmaç, `S_b = 32` KB paylaşımlı bellek. *S*ᵣ = 1 KB.

![Türetme kartı: Adım 2: doluluk](gorsel/k1-tur-11.png)

*Türetme kartı: Adım 2: doluluk (adımlar numaralı).*

*S*ᵣ'nin etkisi: *T* = 128, `S_b = 20` KB. *S*ᵣ = 0 ile ⌊100/20⌋ = 5; *S*ᵣ = 1 ile ⌊100/21⌋ = ⌊4,76⌋ = 4. Sürücü 4 der (kod çıktısı, 3. bölüm).

#### Adım 3: aritmetik yoğunluk ve roofline tahmini

![Tablo](gorsel/k1-tab-03.png)

Ara sonuçlar:

- Matris-vektör: *W* = 2·4096·4096; *Q* = 2(4096 + 4096² + 4096) = 2·16 785 408 = 33 570 816; *I* = 33 554 432/33 570 816 = 0,9995.
- Evrişim: girdi 64·56·56 = 200 704 eleman = 401 408 bayt; ağırlık 64·64·9 = 36 864 eleman = 73 728 bayt; çıktı 401 408 bayt. *Q* = 876 544. *W* = 2·64·3136·64·9 = 231 211 008. *I* = 263,78.
- Derinlemesine: *W* = 2·64·3136·1·9 = 3 612 672; ağırlık 64·9·2 = 1152 bayt; *Q* = 802 816 + 1152 = 803 968; *I* = 4,494. Aynı girdide yoğunluk 59 kat düşer.
- Kodun ölçtüğü evrişimde batch *N* = 32: *W* 32 katına çıkar, ağırlık trafiği sabit kalır; *I* = 7 398 752 256/25 763 840 = 287,18.

**Roofline tahmini.** *t*ₘᵢₙ = max(*W*/*P*ₜₑₚₑ, *Q*/*B*).

- matmul FP16 *n* = 64: *P* ≤ 21,33×0,896 = 19,11 TFLOP/s. *t*ₘᵢₙ = max(5,96 ns, 27,4 ns) = 27,4 ns. Ölçüm on mikrosaniyeler mertebesinde çıkar: süreyi başlatma yükü belirler, roofline değil.
- matmul FP16 *n* = 4096: *I* = 1365 ≫ 98,1. *t*ₘᵢₙ = 137,44·10⁹/87,9·10¹² = 1,5636 ms.
- toplama FP32 *n* = 2²⁶: *P* ≤ 0,0833×896 = 74,7 GFLOP/s. *t*ₘᵢₙ = 805 306 368/896·10⁹ = 0,8988 ms. Hesap süresi 67·10⁶/43,9·10¹² = 1,5 *μ*s: önemsiz.

Kodun 4. bölümü bu sayıları basar; 5. bölüm ölçer.

### Kod: ölçüm ve doğrulama

Dosya: `asama-8/kod/0001_roofline.py`. Çalıştırma (GPU kuralı; tek GPU süreci ve bellek kapısı):

```
py -3.12 araclar/gpu_calistir.py asama-8/.venv-gpu/Scripts/python.exe asama-8/kod/0001_roofline.py
```

Ortam: Python 3.12, torch 2.15.0+cu132 (CUDA 13.2), CuPy 14.2.0, NumPy 2.4.6, Matplotlib 3.11.2, sürücü 621.14. Tohum sabit (`torch.manual_seed(0)`). Süre yaklaşık bir dakika; tepe GPU belleği 1,5 GB. GPU bu makinede canlı bir uygulamayla paylaşılır; ölçümler birkaç yüzde oynar.

**Satır satır yardımcılar.**

- `os.environ.setdefault("CUDA_PATH", ...)`: CuPy, NVRTC ile derlerken CUDA başlık dosyalarını arar. Araç seti kurulu değildir; pip paketi başlıkları `.venv-gpu/Lib/site-packages/nvidia/cu13` altına koyar. Satır CuPy'yi oraya yönlendirir. `import cupy`'den önce gelmelidir.
- `VS` sözlüğü: Tablo 5'in değerleri. Kod hiçbir tepe değerini kendisi uydurmaz; (3) ve (4)'le yeniden hesaplar ve tabloyla karşılaştırır.
- `doluluk(blok_ip, yazmac_ip, pb_kb, ayrilmis_kb)`: formül (2). `-(-a // b)` tavan bölmedir: ⌈*a*/*b*⌉. Sınır uygulanmayan kaynak için 10⁹ döner (min'i etkilemesin diye).
- `cp.RawKernel(kod, "kopya")`: küçük bir çekirdek fonksiyonu. `extern __shared__` dinamik paylaşımlı bellektir: boyutu başlatırken verilir. `f.num_regs` derleyicinin ayırdığı yazmaç sayısıdır. `cp.cuda.driver.occupancyMaxActiveBlocksPerMultiprocessor(f.kernel.ptr, blok, pb)` sürücüye sorar: bu blok boyutu ve bu paylaşımlı bellekle SM'ye kaç blok sığar? RawKernel'in ayrıntısı Ders 0002'dedir.
- `ay_matmul`, `ay_toplama`, `ay_evrisim`, `ay_softmax`: Bölüm 8'in formülleri; (*W*, *Q*, *I*) döndürür.
- `zamanla(fn, tekrar, ic)`: 3 ısınma; sonra iç döngü sayısı `ic`, bir ölçüm yaklaşık 2 ms sürecek biçimde seçilir (en çok 1000). Her ölçüm iki `torch.cuda.Event` arasında `ic` çağrıdır; süre `ic`'ye bölünür. Medyan döner (Aşama 3, Ders 0028).
- `torch.add(a, b, out=c)`: çıktıyı önceden ayrılmış tampona yazar; ölçüme bellek ayırma girmez. Matris çarpımında da `out=C`.
- Denetim: çalışma kümesi *Q* L2'nin iki katını (96 MB) aşan noktalar DRAM'den çalışır. Bunlar için *P*/min(*k* *P*ₜₑₚₑ, *IB*) ≤ 1,05 istenir; *k* = en yüksek SM saati / boost saati. Küçük noktalar L2'den çalışabilir ve DRAM çatısını geçebilir; denetime girmez.
- Yük altında saat: 1500 tane 4096 FP16 matris çarpımı kuyruğa konur (yaklaşık 2 s iş), GPU çalışırken `nvidia-smi` okunur.

```
"""Ders 0001 — GPU mimarisi ve roofline modeli.

Bölümler:
  1. Veri sayfası: tepe FLOP/s, bant genişliği, kırılma noktaları
  2. Bu makinedeki GPU: nvidia-smi ve torch.cuda.get_device_properties
  3. Doluluk (occupancy): elle hesap ve sürücünün occupancy API'si
  4. Aritmetik yoğunluk: matris çarpımı, toplama, evrişim, softmax
  5. Ölçüm: eleman bazlı toplama ve matris çarpımı (FP32, FP16), roofline denetimi
  6. Boyut 8'in katı mı: FP16 matris çarpımında 4096 ile komşuları
  7. Şekiller: roofline ve toplamanın bant genişliği eğrisi

Çalıştırma (GPU kuralı):
  py -3.12 araclar/gpu_calistir.py asama-8/.venv-gpu/Scripts/python.exe asama-8/kod/0001_roofline.py
"""
import os
import subprocess
import sys

# CuPy, NVRTC için CUDA başlık dosyalarını arar. Araç seti yok; pip paketi
# nvidia/cu13 başlıkları getirir. CUDA_PATH oraya yönlendirilir.
os.environ.setdefault(
    "CUDA_PATH", os.path.join(sys.prefix, "Lib", "site-packages", "nvidia", "cu13"))

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

torch.manual_seed(0)
np.random.seed(0)
CIKTI = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cikti")
os.makedirs(CIKTI, exist_ok=True)

# ---------------------------------------------------------------- 1
# NVIDIA RTX Blackwell GPU Architecture, Tablo 5 (RTX 5070 Ti sütunu).
# "Peak rates are based on GPU Boost Clock." Seyrek değil (dense) değerler.
VS = {
    "sm": 70,
    "cuda_cekirdek_sm": 128,
    "tensor_cekirdek_sm": 4,
    "boost_mhz": 2452,
    "bellek_gbps_pin": 28,          # Memory Clock (Data Rate), Gbps
    "bellek_bit": 256,              # Memory Interface
    "fp32": 43.9e12,                # Peak FP32 TFLOPS (non-Tensor)
    "fp16_tc_fp32acc": 87.9e12,     # Peak FP16 Tensor, FP32 accumulate
    "fp16_tc_fp16acc": 175.8e12,    # Peak FP16 Tensor, FP16 accumulate
    "bf16_tc_fp32acc": 87.9e12,
    "tf32_tc": 43.9e12,
    "fp8_tc_fp32acc": 175.8e12,
    "int8_tc": 351.5e12,            # TOPS
    "bant": 896e9,                  # Memory Bandwidth, GB/sec
}


def bolum1():
    print("=== 1. Veri sayfası ===")
    cekirdek = VS["sm"] * VS["cuda_cekirdek_sm"]
    p32 = cekirdek * 2 * VS["boost_mhz"] * 1e6           # FMA = 2 FLOP
    b = VS["bellek_gbps_pin"] * 1e9 * VS["bellek_bit"] / 8
    print(f"CUDA çekirdeği          : {VS['sm']} x {VS['cuda_cekirdek_sm']} = {cekirdek}")
    print(f"FP32 tepe (hesap)       : {cekirdek} x 2 x {VS['boost_mhz']} MHz = {p32/1e12:.3f} TFLOP/s"
          f"  (veri sayfası {VS['fp32']/1e12:.1f})")
    print(f"Bant genişliği (hesap)  : {VS['bellek_gbps_pin']} Gbps x {VS['bellek_bit']} bit / 8"
          f" = {b/1e9:.1f} GB/s  (veri sayfası {VS['bant']/1e9:.0f})")
    for ad in ("fp32", "tf32_tc", "fp16_tc_fp32acc", "fp16_tc_fp16acc", "int8_tc"):
        print(f"kırılma noktası {ad:16s}: {VS[ad]/1e12:6.1f} T / {VS['bant']/1e9:.0f} G"
              f" = {VS[ad]/VS['bant']:7.2f} FLOP/bayt")
    # Tensör çekirdeği başına saat başına FP16 FMA (FP32 biriktirme)
    fma = VS["fp16_tc_fp32acc"] / 2 / (VS["sm"] * VS["tensor_cekirdek_sm"] * VS["boost_mhz"] * 1e6)
    print(f"tensör çekirdeği başına saat başına FP16 FMA (FP32 birikim): {fma:.1f}")
    print()


# ---------------------------------------------------------------- 2
def bolum2():
    print("=== 2. Bu makinedeki GPU ===")
    alanlar = ("name,driver_version,clocks.sm,clocks.max.sm,clocks.mem,clocks.max.mem,"
               "power.draw,power.limit,temperature.gpu,utilization.gpu,memory.used,memory.total")
    r = subprocess.run(["nvidia-smi", f"--query-gpu={alanlar}", "--format=csv"],
                       capture_output=True, text=True)
    print(r.stdout.strip())
    p = torch.cuda.get_device_properties(0)
    print(f"torch {torch.__version__}, CUDA {torch.version.cuda}")
    print(f"ad={p.name}  hesap yeteneği={p.major}.{p.minor}  SM={p.multi_processor_count}")
    print(f"warp boyu={p.warp_size}  SM başına en çok iş parçacığı={p.max_threads_per_multi_processor}"
          f"  -> en çok warp={p.max_threads_per_multi_processor // p.warp_size}")
    print(f"SM başına yazmaç={p.regs_per_multiprocessor}  "
          f"SM başına paylaşımlı bellek={p.shared_memory_per_multiprocessor // 1024} KB  "
          f"blok başına (opt-in)={p.shared_memory_per_block_optin // 1024} KB")
    print(f"L2={p.L2_cache_size / 2**20:.0f} MB  bellek yolu={p.memory_bus_width} bit")
    print()
    return p


# ---------------------------------------------------------------- 3
SINIR = {"warp_sm": 48, "blok_sm": 24, "yazmac_sm": 65536, "pb_sm_kb": 100}  # CC 12.x


def doluluk(blok_ip, yazmac_ip, pb_kb, ayrilmis_kb=0.0):
    """SM başına blok sayısını dört sınırdan hesaplar; (bloklar, doluluk, sınırlar)."""
    warp_blok = -(-blok_ip // 32)                      # tavan bölme
    s = {
        "warp": SINIR["warp_sm"] // warp_blok,
        "blok": SINIR["blok_sm"],
        "yazmac": SINIR["yazmac_sm"] // (yazmac_ip * blok_ip) if yazmac_ip else 10**9,
        "paylasimli": int(SINIR["pb_sm_kb"] // (pb_kb + ayrilmis_kb)) if pb_kb + ayrilmis_kb > 0 else 10**9,
    }
    n = min(s.values())
    return n, n * warp_blok / SINIR["warp_sm"], s


def bolum3():
    print("=== 3. Doluluk ===")
    for blok, yaz, pb in ((256, 32, 0), (256, 64, 0), (256, 64, 32), (128, 128, 0), (1024, 32, 0)):
        n, d, s = doluluk(blok, yaz, pb)
        print(f"blok={blok:4d} yazmaç={yaz:3d} paylaşımlı={pb:2d} KB -> sınırlar {s} -> "
              f"{n} blok, doluluk {d:.4f}")
    # Sürücüye sor: dinamik paylaşımlı bellekli küçük bir çekirdek.
    try:
        import cupy as cp
        kod = r'''
extern "C" __global__ void kopya(const float* x, float* y, int n) {
    extern __shared__ float tampon[];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) tampon[threadIdx.x] = x[i];
    __syncthreads();
    if (i < n) y[i] = 2.0f * tampon[threadIdx.x];
}'''
        f = cp.RawKernel(kod, "kopya")
        f.compile()
        yaz = f.num_regs
        print(f"CuPy {cp.__version__}; çekirdeğin yazmaç sayısı (NVRTC): {yaz}")
        print("blok  pb_KB  sürücü  formül(ayrılmış 0)  formül(ayrılmış 1 KB)")
        esit0 = esit1 = toplam = 0
        for blok in (128, 256, 512, 1024):
            for pb in (0, 8, 16, 20, 24, 32, 40, 48):
                sur = cp.cuda.driver.occupancyMaxActiveBlocksPerMultiprocessor(
                    f.kernel.ptr, blok, pb * 1024)
                f0 = doluluk(blok, yaz, pb, 0.0)[0]
                f1 = doluluk(blok, yaz, pb, 1.0)[0]
                esit0 += sur == f0
                esit1 += sur == f1
                toplam += 1
                print(f"{blok:4d}  {pb:5d}  {sur:6d}  {f0:18d}  {f1:21d}")
        print(f"eşleşme: ayrılmış 0 -> {esit0}/{toplam}, ayrılmış 1 KB -> {esit1}/{toplam}")
    except Exception as e:                                # CuPy derleyemezse
        print("CuPy occupancy denetimi çalışmadı:", repr(e)[:200])
    print()


# ---------------------------------------------------------------- 4
def ay_matmul(m, n, k, s):
    flop = 2 * m * n * k
    bayt = (m * k + k * n + m * n) * s
    return flop, bayt, flop / bayt


def ay_toplama(n, s):
    return n, 3 * n * s, 1 / (3 * s)


def ay_evrisim(nb, cg, cc, h, w, k, s, grup=1):
    """Adım 1, dolgu k//2 (çıktı h x w). Doğrudan evrişim FLOP'u ve en az trafik."""
    flop = 2 * nb * cc * h * w * (cg // grup) * k * k
    bayt = (nb * cg * h * w + cc * (cg // grup) * k * k + nb * cc * h * w) * s
    return flop, bayt, flop / bayt


def ay_softmax(satir, sutun, s, flop_eleman=5):
    flop = flop_eleman * satir * sutun
    bayt = 2 * satir * sutun * s
    return flop, bayt, flop / bayt


def bolum4():
    print("=== 4. Aritmetik yoğunluk (elle örnekler) ===")
    for n in (64, 256, 1024, 4096):
        f, b, i = ay_matmul(n, n, n, 2)
        print(f"matmul FP16 n={n:5d}: FLOP={f:,} bayt={b:,} I={i:.3f}")
    f, b, i = ay_matmul(4096, 4096, 4096, 4)
    print(f"matmul FP32 n= 4096: FLOP={f:,} bayt={b:,} I={i:.3f}")
    f, b, i = ay_matmul(1, 4096, 4096, 2)
    print(f"matris-vektör FP16 (m=1, n=k=4096): I={i:.4f}")
    f, b, i = ay_toplama(2**26, 4)
    print(f"toplama FP32 n=2^26: FLOP={f:,} bayt={b:,} I={i:.5f}")
    f, b, i = ay_evrisim(1, 64, 64, 56, 56, 3, 2)
    print(f"evrişim 3x3 FP16 1x64x56x56 -> 64: FLOP={f:,} bayt={b:,} I={i:.3f}")
    f, b, i = ay_evrisim(1, 64, 64, 56, 56, 3, 2, grup=64)
    print(f"derinlemesine 3x3 FP16 1x64x56x56: FLOP={f:,} bayt={b:,} I={i:.4f}")
    f, b, i = ay_softmax(4096, 4096, 4)
    print(f"softmax FP32 4096x4096 (5 FLOP/eleman): I={i:.4f}")
    print("roofline tahmini (FP16 tensör tavanı 87.9 T, 896 GB/s):")
    for ad, (f, b, i) in {"matmul n=64": ay_matmul(64, 64, 64, 2),
                          "matmul n=4096": ay_matmul(4096, 4096, 4096, 2),
                          "toplama 2^26 FP32": ay_toplama(2**26, 4)}.items():
        p = min(VS["fp16_tc_fp32acc"], i * VS["bant"])
        t = max(f / VS["fp16_tc_fp32acc"], b / VS["bant"])
        print(f"  {ad:18s}: P={p/1e12:9.4f} TFLOP/s  t={t*1e3:.4f} ms")
    print()


# ---------------------------------------------------------------- 5
def zamanla(fn, tekrar=20, ic=None, isinma=3):
    """Medyan süre (s). Her ölçüm ic kez çalıştırılır; olaylar GPU zamanını verir."""
    for _ in range(isinma):
        fn()
    torch.cuda.synchronize()
    if ic is None:                                       # ~2 ms'lik iç döngü seç
        bas, bit = torch.cuda.Event(True), torch.cuda.Event(True)
        bas.record(); fn(); bit.record(); torch.cuda.synchronize()
        ic = max(1, min(1000, int(2.0 / max(bas.elapsed_time(bit), 1e-3))))
    sure = []
    for _ in range(tekrar):
        bas, bit = torch.cuda.Event(True), torch.cuda.Event(True)
        bas.record()
        for _ in range(ic):
            fn()
        bit.record()
        torch.cuda.synchronize()
        sure.append(bas.elapsed_time(bit) / 1e3 / ic)
    return float(np.median(sure))


def bolum5():
    print("=== 5. Ölçüm ===")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    noktalar = []          # (etiket, tür, I, P, çalışma kümesi bayt)

    print("toplama FP32: n, MB, süre_us, GB/s, GFLOP/s")
    for us in range(12, 28, 1):
        n = 2 ** us
        a = torch.randn(n, device="cuda"); b = torch.randn(n, device="cuda")
        c = torch.empty_like(a)
        t = zamanla(lambda: torch.add(a, b, out=c))
        f, by, i = ay_toplama(n, 4)
        print(f"  2^{us:2d} {by/2**20:9.2f} {t*1e6:10.2f} {by/t/1e9:8.1f} {f/t/1e9:8.2f}")
        noktalar.append((f"toplama 2^{us}", "toplama", i, f / t, by))
        del a, b, c

    for tur, dt, s in (("matmul FP32", torch.float32, 4), ("matmul FP16", torch.float16, 2)):
        print(f"{tur}: n, I, süre_ms, TFLOP/s")
        for n in (64, 128, 256, 512, 1024, 2048, 4096, 8192):
            A = torch.randn(n, n, device="cuda", dtype=dt)
            B = torch.randn(n, n, device="cuda", dtype=dt)
            C = torch.empty(n, n, device="cuda", dtype=dt)
            t = zamanla(lambda: torch.matmul(A, B, out=C), tekrar=10)
            f, by, i = ay_matmul(n, n, n, s)
            print(f"  {n:5d} {i:9.2f} {t*1e3:10.4f} {f/t/1e12:8.2f}")
            noktalar.append((f"{tur} {n}", tur, i, f / t, by))
            del A, B, C

    # Yük altında saat: 4096 FP16 matmul kuyruğu dolu iken nvidia-smi oku.
    A = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
    B = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
    for _ in range(1500):                                # ~2 s iş kuyruğa girer
        A @ B
    yuk = subprocess.run(["nvidia-smi", "--query-gpu=clocks.sm,power.draw,temperature.gpu",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()
    torch.cuda.synchronize()
    sm_mhz = float(yuk.split(",")[0])
    print(f"yük altında (SM MHz, güç W, sıcaklık C): {yuk}")
    print(f"bu saatte FP16 tensör tepe: 87.9 x {sm_mhz:.0f} / {VS['boost_mhz']} = "
          f"{87.9 * sm_mhz / VS['boost_mhz']:.1f} TFLOP/s")
    del A, B

    # Ek noktalar: evrişim (FP16, channels_last) ve softmax (FP32)
    x = torch.randn(32, 64, 56, 56, device="cuda", dtype=torch.float16).to(memory_format=torch.channels_last)
    for ad, grup in (("evrişim 3x3", 1), ("derinlemesine 3x3", 64)):
        conv = torch.nn.Conv2d(64, 64, 3, padding=1, groups=grup, bias=False).cuda().half()
        conv = conv.to(memory_format=torch.channels_last)
        with torch.no_grad():
            t = zamanla(lambda: conv(x))
        f, by, i = ay_evrisim(32, 64, 64, 56, 56, 3, 2, grup)
        print(f"{ad} FP16 32x64x56x56: I={i:.3f} süre={t*1e3:.4f} ms {f/t/1e12:.3f} TFLOP/s {by/t/1e9:.1f} GB/s")
        noktalar.append((ad, "evrişim", i, f / t, by))
    s_x = torch.randn(4096, 4096, device="cuda")
    t = zamanla(lambda: torch.softmax(s_x, dim=1))
    f, by, i = ay_softmax(4096, 4096, 4)
    print(f"softmax FP32 4096x4096: I={i:.3f} süre={t*1e3:.4f} ms {f/t/1e9:.1f} GFLOP/s {by/t/1e9:.1f} GB/s")
    noktalar.append(("softmax", "softmax", i, f / t, by))
    del x, s_x

    # Denetim: çalışma kümesi L2'nin iki katından büyük noktalar roofline altında mı?
    saat = float(subprocess.run(["nvidia-smi", "--query-gpu=clocks.max.sm", "--format=csv,noheader,nounits"],
                                capture_output=True, text=True).stdout.strip())
    k = saat / VS["boost_mhz"]
    print(f"saat katsayısı: en yüksek SM saati {saat:.0f} MHz / boost {VS['boost_mhz']} = {k:.3f}")
    L2 = 48 * 2**20
    en_kotu = 0.0
    for et, tur, i, p, by in noktalar:
        tavan = VS["fp16_tc_fp32acc"] if tur in ("matmul FP16", "evrişim") else VS["fp32"]
        cati = min(tavan * k, i * VS["bant"])
        if by > 2 * L2:
            en_kotu = max(en_kotu, p / cati)
    print(f"DRAM noktalarında en büyük P/çatı oranı: {en_kotu:.3f} (eşik 1.05) -> "
          f"{'GEÇTİ' if en_kotu <= 1.05 else 'KALDI'}")
    sozluk = {et: (i, p, by) for et, tur, i, p, by in noktalar}
    bw = sozluk["toplama 2^27"][1] * 12 / VS["bant"]
    m16 = sozluk["matmul FP16 4096"][1] / VS["fp16_tc_fp32acc"]
    m32 = sozluk["matmul FP32 4096"][1] / VS["fp32"]
    print(f"toplama 2^27 bant oranı: {bw:.3f} (eşik >= 0.60) -> {'GEÇTİ' if bw >= 0.6 else 'KALDI'}")
    print(f"matmul FP16 4096 / 87.9 T: {m16:.3f} (eşik >= 0.50) -> {'GEÇTİ' if m16 >= 0.5 else 'KALDI'}")
    print(f"matmul FP32 4096 / 43.9 T: {m32:.3f} (eşik >= 0.50) -> {'GEÇTİ' if m32 >= 0.5 else 'KALDI'}")
    print()
    return noktalar, k


# ---------------------------------------------------------------- 6
def bolum6():
    print("=== 6. Boyut 8'in katı mı (FP16 matmul) ===")
    sonuc = {}
    for n in (4088, 4095, 4096, 4097, 4104):
        A = torch.randn(n, n, device="cuda", dtype=torch.float16)
        B = torch.randn(n, n, device="cuda", dtype=torch.float16)
        t = zamanla(lambda: A @ B, tekrar=10)
        sonuc[n] = 2 * n**3 / t / 1e12
        print(f"  n={n}: n%8={n % 8}  {t*1e3:.4f} ms  {sonuc[n]:.2f} TFLOP/s")
        del A, B
    kat_degil = max(sonuc[4095], sonuc[4097])
    komsu = min(sonuc[4088], sonuc[4104])
    print(f"8'in katı olmayanların en iyisi / 4096       : {kat_degil / sonuc[4096]:.3f}")
    print(f"8'in katı olmayanların en iyisi / 4088-4104 en kötüsü: {kat_degil / komsu:.3f}"
          f" (eşik < 0.90) -> {'GEÇTİ' if kat_degil / komsu < 0.9 else 'KALDI'}")
    print()


# ---------------------------------------------------------------- 7
def bolum7(noktalar, k):
    I = np.logspace(-2, 4, 400)
    fig, ax = plt.subplots(figsize=(8, 5.2), dpi=120)
    ax.loglog(I, np.minimum(VS["fp16_tc_fp32acc"], I * VS["bant"]) / 1e12, "C0-",
              label="FP16 tensör çatısı (87,9 T)")
    ax.loglog(I, np.minimum(VS["fp32"], I * VS["bant"]) / 1e12, "C1-",
              label="FP32 çatısı (43,9 T)")
    ax.loglog(I, I * VS["bant"] / 1e12, "k:", lw=0.8)
    for ridge, ad, hiza in ((VS["fp32"] / VS["bant"], "49,0", "right"),
                            (VS["fp16_tc_fp32acc"] / VS["bant"], "98,1", "left")):
        ax.axvline(ridge, color="gray", lw=0.6, ls="--")
        ax.text(ridge * (0.93 if hiza == "right" else 1.07), 2e-3, f"I*={ad}",
                fontsize=8, color="gray", ha=hiza)
    stil = {"toplama": ("C2", "o"), "matmul FP32": ("C1", "s"), "matmul FP16": ("C0", "^"),
            "evrişim": ("C3", "D"), "softmax": ("C4", "v")}
    goruldu = set()
    for et, tur, i, p, by in noktalar:
        renk, isaret = stil[tur]
        dolu = by > 2 * 48 * 2**20
        ax.loglog(i, p / 1e12, isaret, color=renk, mfc=renk if dolu else "none", ms=6,
                  label=tur if tur not in goruldu else None)
        goruldu.add(tur)
    ax.set_xlabel("aritmetik yoğunluk I (FLOP/bayt)")
    ax.set_ylabel("başarım P (TFLOP/s)")
    ax.set_title("RTX 5070 Ti roofline (veri sayfası) ve ölçülen noktalar")
    ax.set_xlim(1e-2, 1e4); ax.set_ylim(1e-3, 300)
    ax.grid(True, which="both", lw=0.3)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(CIKTI, "0001_roofline.png"))
    plt.close(fig)

    top = [(by, p * 12) for et, tur, i, p, by in noktalar if tur == "toplama"]
    fig, ax = plt.subplots(figsize=(8, 4), dpi=120)
    ax.semilogx([b / 2**20 for b, _ in top], [g / 1e9 for _, g in top], "C2o-", label="ölçülen")
    ax.axhline(VS["bant"] / 1e9, color="k", ls="--", lw=0.8, label="veri sayfası 896 GB/s")
    ax.axvline(48, color="gray", ls=":", lw=0.8)
    ax.text(50, 50, "L2 = 48 MB", fontsize=8, color="gray")
    ax.set_xlabel("çalışma kümesi 3·n·4 bayt (MB)")
    ax.set_ylabel("etkin bant genişliği (GB/s)")
    ax.set_title("Eleman bazlı toplama c = a + b (FP32)")
    ax.grid(True, which="both", lw=0.3); ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(CIKTI, "0001_toplama_bant.png"))
    plt.close(fig)
    print("=== 7. Şekiller ===")
    print("kaydedildi: cikti/0001_roofline.png, cikti/0001_toplama_bant.png")
    print(f"tepe GPU belleği: {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")


if __name__ == "__main__":
    bolum1()
    bolum2()
    bolum3()
    bolum4()
    noktalar, k = bolum5()
    bolum6()
    bolum7(noktalar, k)
```

**Çıktı** (bu makinede, tek çalıştırma):

```
=== 1. Veri sayfası ===
CUDA çekirdeği          : 70 x 128 = 8960
FP32 tepe (hesap)       : 8960 x 2 x 2452 MHz = 43.940 TFLOP/s  (veri sayfası 43.9)
Bant genişliği (hesap)  : 28 Gbps x 256 bit / 8 = 896.0 GB/s  (veri sayfası 896)
kırılma noktası fp32            :   43.9 T / 896 G =   49.00 FLOP/bayt
kırılma noktası tf32_tc         :   43.9 T / 896 G =   49.00 FLOP/bayt
kırılma noktası fp16_tc_fp32acc :   87.9 T / 896 G =   98.10 FLOP/bayt
kırılma noktası fp16_tc_fp16acc :  175.8 T / 896 G =  196.21 FLOP/bayt
kırılma noktası int8_tc         :  351.5 T / 896 G =  392.30 FLOP/bayt
tensör çekirdeği başına saat başına FP16 FMA (FP32 birikim): 64.0

=== 2. Bu makinedeki GPU ===
name, driver_version, clocks.current.sm [MHz], clocks.max.sm [MHz], clocks.current.memory [MHz], clocks.max.memory [MHz], power.draw [W], power.limit [W], temperature.gpu, utilization.gpu [%], memory.used [MiB], memory.total [MiB]
NVIDIA GeForce RTX 5070 Ti, 621.14, 2647 MHz, 3090 MHz, 13801 MHz, 14001 MHz, 61.99 W, 300.00 W, 44.36, 9 %, 5098 MiB, 16303 MiB
torch 2.15.0+cu132, CUDA 13.2
ad=NVIDIA GeForce RTX 5070 Ti  hesap yeteneği=12.0  SM=70
warp boyu=32  SM başına en çok iş parçacığı=1536  -> en çok warp=48
SM başına yazmaç=65536  SM başına paylaşımlı bellek=100 KB  blok başına (opt-in)=99 KB
L2=48 MB  bellek yolu=256 bit

=== 3. Doluluk ===
blok= 256 yazmaç= 32 paylaşımlı= 0 KB -> sınırlar {'warp': 6, 'blok': 24, 'yazmac': 8, 'paylasimli': 1000000000} -> 6 blok, doluluk 1.0000
blok= 256 yazmaç= 64 paylaşımlı= 0 KB -> sınırlar {'warp': 6, 'blok': 24, 'yazmac': 4, 'paylasimli': 1000000000} -> 4 blok, doluluk 0.6667
blok= 256 yazmaç= 64 paylaşımlı=32 KB -> sınırlar {'warp': 6, 'blok': 24, 'yazmac': 4, 'paylasimli': 3} -> 3 blok, doluluk 0.5000
blok= 128 yazmaç=128 paylaşımlı= 0 KB -> sınırlar {'warp': 12, 'blok': 24, 'yazmac': 4, 'paylasimli': 1000000000} -> 4 blok, doluluk 0.3333
blok=1024 yazmaç= 32 paylaşımlı= 0 KB -> sınırlar {'warp': 1, 'blok': 24, 'yazmac': 2, 'paylasimli': 1000000000} -> 1 blok, doluluk 0.6667
CuPy 14.2.0; çekirdeğin yazmaç sayısı (NVRTC): 8
blok  pb_KB  sürücü  formül(ayrılmış 0)  formül(ayrılmış 1 KB)
 128      0      12                  12                     12
 128      8      11                  12                     11
 128     16       5                   6                      5
 128     20       4                   5                      4
 128     24       4                   4                      4
 128     32       3                   3                      3
 128     40       2                   2                      2
 128     48       2                   2                      2
 256      0       6                   6                      6
 256      8       6                   6                      6
 256     16       5                   6                      5
 256     20       4                   5                      4
 256     24       4                   4                      4
 256     32       3                   3                      3
 256     40       2                   2                      2
 256     48       2                   2                      2
 512      0       3                   3                      3
 512      8       3                   3                      3
 512     16       3                   3                      3
 512     20       3                   3                      3
 512     24       3                   3                      3
 512     32       3                   3                      3
 512     40       2                   2                      2
 512     48       2                   2                      2
1024      0       1                   1                      1
1024      8       1                   1                      1
1024     16       1                   1                      1
1024     20       1                   1                      1
1024     24       1                   1                      1
1024     32       1                   1                      1
1024     40       1                   1                      1
1024     48       1                   1                      1
eşleşme: ayrılmış 0 -> 27/32, ayrılmış 1 KB -> 32/32

=== 4. Aritmetik yoğunluk (elle örnekler) ===
matmul FP16 n=   64: FLOP=524,288 bayt=24,576 I=21.333
matmul FP16 n=  256: FLOP=33,554,432 bayt=393,216 I=85.333
matmul FP16 n= 1024: FLOP=2,147,483,648 bayt=6,291,456 I=341.333
matmul FP16 n= 4096: FLOP=137,438,953,472 bayt=100,663,296 I=1365.333
matmul FP32 n= 4096: FLOP=137,438,953,472 bayt=201,326,592 I=682.667
matris-vektör FP16 (m=1, n=k=4096): I=0.9995
toplama FP32 n=2^26: FLOP=67,108,864 bayt=805,306,368 I=0.08333
evrişim 3x3 FP16 1x64x56x56 -> 64: FLOP=231,211,008 bayt=876,544 I=263.776
derinlemesine 3x3 FP16 1x64x56x56: FLOP=3,612,672 bayt=803,968 I=4.4936
softmax FP32 4096x4096 (5 FLOP/eleman): I=0.6250
roofline tahmini (FP16 tensör tavanı 87.9 T, 896 GB/s):
  matmul n=64       : P=  19.1147 TFLOP/s  t=0.0000 ms
  matmul n=4096     : P=  87.9000 TFLOP/s  t=1.5636 ms
  toplama 2^26 FP32 : P=   0.0747 TFLOP/s  t=0.8988 ms

=== 5. Ölçüm ===
toplama FP32: n, MB, süre_us, GB/s, GFLOP/s
  2^12      0.05      11.99      4.1     0.34
  2^13      0.09      11.59      8.5     0.71
  2^14      0.19      12.62     15.6     1.30
  2^15      0.38      12.02     32.7     2.73
  2^16      0.75      11.30     69.6     5.80
  2^17      1.50      11.31    139.0    11.58
  2^18      3.00      11.02    285.4    23.79
  2^19      6.00      13.50    466.2    38.85
  2^20     12.00      15.59    807.3    67.27
  2^21     24.00      12.53   2008.0   167.34
  2^22     48.00      18.02   2793.7   232.80
  2^23     96.00     114.99    875.4    72.95
  2^24    192.00     255.57    787.7    65.65
  2^25    384.00     516.26    779.9    65.00
  2^26    768.00    1013.38    794.7    66.22
  2^27   1536.00    2120.54    759.5    63.29
matmul FP32: n, I, süre_ms, TFLOP/s
     64     10.67     0.0279     0.02
    128     21.33     0.0234     0.18
    256     42.67     0.0278     1.21
    512     85.33     0.0308     8.73
   1024    170.67     0.0882    24.34
   2048    341.33     0.5958    28.83
   4096    682.67     4.2876    32.05
   8192   1365.33    34.2041    32.15
matmul FP16: n, I, süre_ms, TFLOP/s
     64     21.33     0.0154     0.03
    128     42.67     0.0153     0.27
    256     85.33     0.0180     1.86
    512    170.67     0.0209    12.86
   1024    341.33     0.0307    69.96
   2048    682.67     0.1840    93.36
   4096   1365.33     1.5425    89.10
   8192   2730.67    12.2562    89.71
yük altında (SM MHz, güç W, sıcaklık C): 2692, 268.77, 63.13
bu saatte FP16 tensör tepe: 87.9 x 2692 / 2452 = 96.5 TFLOP/s
evrişim 3x3 FP16 32x64x56x56: I=287.176 süre=0.1010 ms 73.260 TFLOP/s 255.1 GB/s
derinlemesine 3x3 FP16 32x64x56x56: I=4.500 süre=0.0332 ms 3.482 TFLOP/s 773.7 GB/s
softmax FP32 4096x4096: I=0.625 süre=0.1700 ms 493.4 GFLOP/s 789.4 GB/s
saat katsayısı: en yüksek SM saati 3090 MHz / boost 2452 = 1.260
DRAM noktalarında en büyük P/çatı oranı: 0.887 (eşik 1.05) -> GEÇTİ
toplama 2^27 bant oranı: 0.848 (eşik >= 0.60) -> GEÇTİ
matmul FP16 4096 / 87.9 T: 1.014 (eşik >= 0.50) -> GEÇTİ
matmul FP32 4096 / 43.9 T: 0.730 (eşik >= 0.50) -> GEÇTİ

=== 6. Boyut 8'in katı mı (FP16 matmul) ===
  n=4088: n%8=0  2.2029 ms  62.03 TFLOP/s
  n=4095: n%8=7  2.8436 ms  48.30 TFLOP/s
  n=4096: n%8=0  1.4931 ms  92.05 TFLOP/s
  n=4097: n%8=1  3.2750 ms  42.00 TFLOP/s
  n=4104: n%8=0  2.0762 ms  66.59 TFLOP/s
8'in katı olmayanların en iyisi / 4096       : 0.525
8'in katı olmayanların en iyisi / 4088-4104 en kötüsü: 0.779 (eşik < 0.90) -> GEÇTİ

=== 7. Şekiller ===
kaydedildi: cikti/0001_roofline.png, cikti/0001_toplama_bant.png
tepe GPU belleği: 1.50 GB
```

**Sonuçların okunuşu.**

- **1. bölüm:** (3) ve (4) tabloyu yeniden üretir: 43,940 TFLOP/s ve 896,0 GB/s. Kırılma noktaları 49,00 (FP32, TF32), 98,10 (FP16 tensör, FP32 birikim), 196,21 (FP16 birikim), 392,30 (INT8). Tensör çekirdeği başına döngü başına 64,0 FMA.
- **2. bölüm:** hesap yeteneği 12.0, 70 SM, warp 32, SM başına 1536 iş parçacığı (48 warp), 65 536 yazmaç, 100 KB paylaşımlı bellek (blok başına 99 KB), L2 48 MB, 256 bit yol: Tablo 33-34 ve Tablo 5 ile aynı. Ölçüm başında SM saati 2647 MHz ve kullanım %9: GPU'yu paylaşan canlı uygulama çalışıyordu.
- **3. bölüm:** elle hesaplanan beş doluluk (1,0; 0,667; 0,50; 0,333; 0,667) Adım 2 ile aynı. Sürücünün occupancy API'si 32 durumun 32'sinde *S*ᵣ = 1 KB'lı formülle aynı sayıyı verir; *S*ᵣ = 0 ile yalnız 27'sinde. Ayrım 8, 16 ve 20 KB'ta görünür: örneğin 128'lik blok ve 20 KB'ta sürücü 4 der, ⌊100/20⌋ = 5 değil.
- **4. bölüm:** Elle örnek tablosunun her satırı birebir çıkar.
- **5. bölüm, toplama:** 2¹²-2¹⁸ elemanda süre 11-13 µs'de sabit kalır: iş, başlatma yükünün altında kalır. GPU başka işlerle paylaşıldığı için küçük boyutlu süreler ve L2 bölgesindeki değerler çalıştırmadan çalıştırmaya iki kata kadar değişir; eşikler yine geçer. 24-48 MB arasında etkin bant genişliği 896 GB/s'yi aşar (48 MB'ta 2793,7 GB/s): tamponlar L2'de kalır (Şekil 6). 96 MB ve üstünde DRAM'e iner: 759,5-875,4 GB/s (denetim yalnız 96 MB'ı aşanları alır); 2²⁷'de veri sayfasının 0,848'i (eşik ≥ 0,60). *n* = 2²⁶ için süre 1,0134 ms; roofline sınırı 0,8988 ms.
- **5. bölüm, matris çarpımı:** FP16 *n* = 4096 89,10 TFLOP/s ölçüldü: veri sayfası tavanının 1,014 katı. Yük altında okunan saat 2692 MHz (268,77 W, 63,13 °C); bu saatte (3)'e göre tavan 87,9×2692/2452 = 96,5 TFLOP/s. Ölçüm bu tavanın altındadır. FP32 (TF32 kapalı) 32,05 TFLOP/s: CUDA çekirdeği tavanının 0,730'u. *n* ≤ 256'da süre 15-30 µs'de sabittir; nokta çatının çok altındadır (Hata 5).
- **5. bölüm, ek noktalar:** softmax 789,4 GB/s ile DRAM sınırına yakındır; *I* = 0,625'te başarım 493,4 GFLOP/s. Derinlemesine evrişim *I* = 4,5'te 3,48 TFLOP/s; standart evrişim *I* = 287'de 73,26 TFLOP/s. İkisi de yaklaşık 24,6 MB'lık kümeyle L2'den çalışır; DRAM denetimine girmez.
- **Roofline denetimi:** çalışma kümesi 96 MB'ı aşan her noktada *P*/çatı ≤ 0,887 (eşik 1,05). Hiçbir DRAM noktası çatıyı geçmez.
- **6. bölüm:** 8'in katı olmayan *n* = 4095 ve 4097 en iyi 48,30 TFLOP/s verir; 8'in katı komşular (4088, 4104) en az 62,03; 4096 ise 92,05. Oran 0,779 (eşik < 0,90).

![RTX 5070 Ti roofline ve ölçülen noktalar](gorsel/k1-sek-05.png)

*Şekil 5. Veri sayfası değerleriyle RTX 5070 Ti roofline'ı (log-log). Mavi: FP16 tensör çatısı, turuncu: FP32 çatısı; eğik kısım ikisinde ortaktır (896 GB/s). Dolu işaretler çalışma kümesi 96 MB'ı aşan (DRAM'den çalışan) noktalardır; boş işaretler L2'ye sığar. Yeşil toplama noktaları aynı *I* = 1/12'de dikey bir sütun oluşturur: küçük boyutlar başlatma yüküyle aşağıda, L2'ye sığanlar çatının üstünde, büyükler çatının hemen altında. Büyük FP16 matris çarpımları mavi tavanın üstüne çıkar: saat boost değerinin üstündedir.*

![Eleman bazlı toplamanın etkin bant genişliği](gorsel/k1-sek-06.png)

*Şekil 6. FP32 *c* = *a* + *b* için etkin bant genişliği 12*n*/*t*, çalışma kümesine göre. 6 MB ve altında süre on mikrosaniye mertebesinde sabit kalır: başlatma yükü baskındır (bu çalıştırmada 11-14 µs; paylaşılan GPU'da iki kata kadar değişir). Kesikli dikey çizgi L2 boyutudur (48 MB): küme L2'ye sığınca etkin değer 896 GB/s'yi (yatay kesikli) aşar. Küme L2'yi aşınca değer DRAM'e iner ve yaklaşık 760-875 GB/s'de durur.*

### Sık yapılan hatalar

**Hata 1: Seyrek ya da FP16 birikimli değeri tepe sanmak.** Belirti: ölçülen başarım "tepenin %25'i" çıkar; boşuna optimizasyon aranır. Neden: ürün sayfasındaki "1406 AI TOPS" seyrek FP4 değeridir. Tablo 5'te her tensör değerinin yanında seyrek değer (iki katı) vardır. FP16 için de 175,8 FP16 birikimli değerdir; PyTorch FP32'de biriktirir. Düzeltme: tavan olarak yoğun ve doğru birikimli satırı kullan: FP16 için 87,9 TFLOP/s.

**Hata 2: Küçük çalışma kümesiyle bant genişliği ölçmek.** Belirti: eleman bazlı toplama 896 GB/s'yi aşar; kodda 48 MB'ta 2793,7 GB/s. Neden: aynı tamponlar ölçüm döngüsünde tekrar okunur; 48 MB L2'ye sığar. DRAM'e hiç gidilmez. Düzeltme: DRAM bant genişliği için çalışma kümesini L2'nin birkaç katı seç (kodda 96 MB'tan büyük). Küçük kümeyi ölçüyorsan L2 çatısıyla karşılaştır.

**Hata 3: Trafiği yanlış saymak.** Belirti: toplama için *I* = 1/8 bulunur; tahmin edilen süre %33 kısa çıkar. Neden: yalnız okumalar sayılmış, çıktının yazılması unutulmuş. Ya da eleman sayısı bayt sayısı sanılmış (*s* çarpanı unutulmuş). Düzeltme: *Q*'yu her tensör için "okunur mu, yazılır mı, kaç bayt" diye tek tek yaz. Yerinde (in-place) işlemde de okuma ve yazma ayrı sayılır.

**Hata 4: Boyutları 8'in katı seçmemek.** Belirti: 4097×4097 FP16 matris çarpımı 4096×4096'nın yarı hızında çalışır (kodda 42,00 / 92,05 TFLOP/s). Neden: tensör çekirdeği 16×16×16 gibi sabit karolarla ve 16 baytlık hizalamayla çalışır (§5.4.11). Düzeltme: gizli boyutu, kanal sayısını ve sözlük boyutunu 8'in katına (FP16/BF16) ya da 16'nın katına (INT8/FP8) dolgu ile yuvarla.

**Hata 5: Küçük işin düşük başarımını roofline'a bağlamak.** Belirti: *n* = 64 matris çarpımı çatının yüzlerce kat altında kalır; "bellek sınırlı" denir. Neden: çatı 19,1 TFLOP/s izin verir; süre on mikrosaniye mertebesindedir ve çekirdek fonksiyonu başlatma yükünden gelir. Roofline bu yükü modellemez (varsayım V1-V4'te yok). Düzeltme: küçük işleri birleştir (batch), kaynaştır ya da CUDA Graphs kullan (Ders 0004).

**Hata 6: Doluluğu en üste çıkarmaya çalışmak.** Belirti: yazmaç sayısı zorla düşürülür (`-maxrregcount`); çekirdek fonksiyonu yavaşlar. Neden: azalan yazmaç, veriyi yerel belleğe taşır (register pressure, Best Practices §10.2.7.1); bellek trafiği artar. Düzeltme: doluluğu yalnız gecikme gizlenmiyorsa artır. Önce ölç: süre doluluk arttıkça kısalıyor mu?

**Hata 7: Saat hızını ve sıcaklığı yazmadan sonuç raporlamak.** Belirti: aynı kod farklı günlerde %10-20 farklı çıkar. Neden: GPU Boost saati güce ve sıcaklığa göre değiştirir; boşta saat yüzlerce MHz'e iner. Düzeltme: ısın, yük altında `nvidia-smi` ile saati, gücü, sıcaklığı oku ve rapora yaz (kodun 5. bölümü bunu yapar).

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Bir GPU'nun FP16 tensör tavanı 87,9 TFLOP/s, bant genişliği 896 GB/s. Aritmetik yoğunluğu 20 FLOP/bayt olan bir işlemin roofline sınırı nedir?

a) 87,9 TFLOP/s

b) 4,4 TFLOP/s

c) 17,9 TFLOP/s

d) 44,8 TFLOP/s

**Soru 2.** Blok 256 iş parçacığı, iş parçacığı başına 64 yazmaç, paylaşımlı bellek yok. Hesap yeteneği 12.x (48 warp, 64 K yazmaç). Doluluk nedir?

a) 0,667

b) 1,0

c) 0,5

d) 0,333

**Soru 3.** FP32 *c* = *a* + *b* işleminin aritmetik yoğunluğu nedir? Eleman sayısı *n* artınca ne olur?

a) 1/8; *n* ile artar

b) 1/4; sabit kalır

c) *n*/12; doğrusal artar

d) 1/12; sabit kalır

**Soru 4.** Ölçülen FP16 matris çarpımı 89 TFLOP/s verdi; veri sayfası tavanı 87,9. En olası açıklama hangisi?

a) Ölçüm hatalıdır; tavan aşılamaz.

b) Tavan boost saatinde (2452 MHz) hesaplanır; kart yük altında daha yüksek saatte çalışmıştır.

c) Seyreklik özelliği kendiliğinden devreye girmiştir.

d) Veri L2'ye sığdığı için hesap hızlanmıştır.

**Soru 5.** Hesap yeteneği 12.x'in tensör çekirdeği hangi girdi tipini desteklemez (CUDA Programming Guide Tablo 36)?

a) BF16

b) FP8

c) FP64

d) INT8

### Kendin yap

1. **FP8 kırılma noktası.** RTX 5070 Ti'nin FP8 tensör tavanını (FP32 birikim) Tablo 5'ten oku. Kırılma noktasını hesapla. *n* = 1024 kare FP8 matris çarpımı (*s* = 1) hesap sınırlı mı? *n* = 128 için yanıt ne? **Cevap:**  Tavan 175,8 TFLOPS. `I^⋆ = 175,8·10^(12)/896·10^9 = 196,2` FLOP/bayt. Kare matmul *I* = 2*n*/(3*s*) = 2*n*/3. *n* = 1024: *I* = 682,7 > 196,2: hesap sınırlı; *t*ₘᵢₙ = 2·1024³/175,8·10¹² = 12,2 *μ*s. *n* = 128: *I* = 85,3 < 196,2: bellek sınırlı; çatı 85,3×0,896 = 76,5 TFLOP/s. Gözlem: tip küçüldükçe hem tavan yükselir hem *s* küçülür; ama kırılma noktası tavanla birlikte sağa kayar. Küçük matrisler FP8'den beklenen kazancı vermez.
2. **Doluluk ve sürücü.** Blok 128 iş parçacığı, 96 yazmaç, 12 KB paylaşımlı bellek. Formül (2) ile SM başına blok sayısını ve doluluğu bul. Sonra kodun 3. bölümündeki çekirdek fonksiyonuyla sürücüye sor (yazmaç sayısı farklı olacak; formülü onun yazmaç sayısıyla da çalıştır).

**Cevap:**

`W_b = 4`. Warp: ⌊48/4⌋ = 12. Blok yuvası 24. Yazmaç: 96×128 = 12 288; ⌊65 536/12 288⌋ = ⌊5,33⌋ = 5. Paylaşımlı: ⌊100/13⌋ = 7. `n_b = 5`; etkin warp 20; doluluk 20/48 = 0,417. Sınırı yazmaç koyar. Kodun çekirdeği 8 yazmaç kullanır; onunla yazmaç sınırı ⌊65 536/1024⌋ = 64, sınır paylaşımlı bellekten gelir: 7 blok. Sorgu:

```
cp.cuda.driver.occupancyMaxActiveBlocksPerMultiprocessor(f.kernel.ptr, 128, 12 * 1024)   # 7 beklenir
```

1. **Kaynaştırmanın kazancı.** *y* = GELU(*x*) + *z*, *n* = 2²⁶ FP16 eleman. (a) İki ayrı çekirdek fonksiyonu (önce GELU, sonra toplama) ve (b) tek kaynaşmış çekirdek için en az trafiği ve roofline süresini hesapla. Sonra PyTorch'ta (a)'yı ölç; `zamanla` fonksiyonunu kullan.

**Cevap:**

(a) GELU: *x*'i oku, ara sonucu yaz: 2*ns*. Toplama: ara sonucu ve *z*'yi oku, *y*'yi yaz: 3*ns*. Toplam 5*ns* = 5·2²⁶·2 = 671 088 640 bayt; *t* = 671 088 640/896·10⁹ = 0,749 ms. (b) *x* ve *z*'yi oku, *y*'yi yaz: 3*ns* = 402 653 184 bayt; *t* = 0,449 ms. Kazanç 5/3 = 1,67 kat. İkisi de bellek sınırlıdır: GELU'nun birkaç on FLOP'u bile *I*'yı 98'e yaklaştırmaz. Ölçüm iskeleti:

```
x = torch.randn(2**26, device="cuda", dtype=torch.float16)
z = torch.randn_like(x)
t = zamanla(lambda: torch.nn.functional.gelu(x) + z)
print(t * 1e3, "ms; model 0.749 ms (ayrı) / 0.449 ms (kaynaşmış)")
```

Ölçtüğün süreyi 0,749 ms ile karşılaştır. Bu derste toplama, DRAM bant genişliğinin yaklaşık %85'ini kullandı (kod çıktısı); benzer bir oran beklenir. Kaynaştırılmış sürümü `torch.compile` ile kur (Aşama 3, Ders 0028) ve 0,449 ms'lik sınıra ne kadar yaklaştığını ölç. Bu iki ölçüm derste yapılmadı; alıştırmanın parçasıdır.

**Medium yazısı fikri.** Başlık: "Kartının iki sayısı: 87,9 TFLOP/s ve 896 GB/s". Üç şekil: (1) Şekil 3 gibi warp'larla gecikme gizleme; (2) Şekil 5 gibi ölçülmüş roofline; (3) Şekil 6 gibi L2 tepesi olan bant genişliği eğrisi.

## Konu 2: CUDA iş parçacığı hiyerarşisi

### Önce hatırla

Önceki derslerden üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 8.1, Konu 1).** float32 vektör toplama *c*ᵢ = *a*ᵢ + *b*ᵢ için aritmetik yoğunluk kaçtır? İşlem bellek sınırlı mı, hesap sınırlı mı?

**Soru 2 (Ders 8.1, Konu 1).** Warp nedir? Doluluk (occupancy) neyin oranıdır?

**Soru 3.** Soru 3 (Aşama 3, Ders 0028): GPU'da süre ölçerken neden `torch.cuda.synchronize()` çağrılır?

### Neden gerekli

PyTorch'ta `a + b` yazarsın; arkada bir CUDA çekirdeği çalışır. Hazır işlemler çoğu işi görür. Ama üretimde üç durumda kendi çekirdeğine ya da en az onun mantığına ihtiyaç duyarsın:

- **Ön ve son işleme.** Video hattında kare başına renk dönüşümü, parlaklık, normalizasyon ve kırpma yapılır. Bunları tek çekirdekte birleştirmek bellek trafiğini azaltır.
- **Profil okumak.** Nsight çıktısı "grid 8160 × 1 × 1, block 256 × 1 × 1, achieved occupancy 0,83" der. Bu dersin terimleri olmadan bu satır okunmaz (Konu 3 ve 5).
- **Hata ayıklamak.** "Sonuç son 3 elemanda bozuk", "çekirdek hiç hata vermedi ama çıktı sıfır", "süre ölçümü 0,01 ms" gibi belirtilerin çoğu indis, sınır denetimi ya da eşzamansızlık hatasıdır.

Bu ders CUDA'nın programlama modelini kurar: kim nerede çalışır, iş parçacıkları nasıl numaralanır, nasıl eşzamanlanır, bloklar donanıma nasıl yerleşir. Bellek türleri ve birleştirilmiş erişim Ders 8.1, Konu 3'ün, akışlar Ders 8.1, Konu 4'ün konusudur.

### Sezgi

CUDA programı iki işlemcide çalışır. **Ana makine (host)**, CPU ve ona bağlı bellektir. **Cihaz (device)**, GPU ve ona bağlı bellektir. Ana makine işi düzenler: bellek ayırır, veri kopyalar, çekirdek başlatır. Cihaz ağır hesabı yapar.

**Çekirdek (kernel)**, GPU'da çok sayıda iş parçacığı tarafından aynı anda çalıştırılan bir fonksiyondur. Her iş parçacığı aynı kodu çalıştırır. Farkları yalnız kimlikleridir: her biri kendi numarasından hangi veriye bakacağını hesaplar.

İş parçacıkları üç katmanlı düzenlenir. Bir **ızgara (grid)**, çekirdeğin bir başlatmasıdır. Izgara **bloklara (thread block)** bölünür. Her blok **iş parçacıklarından (thread)** oluşur. Donanımda blok bir SM'e yerleşir ve 32'lik **warp**lara bölünerek yürütülür.

![Izgara, blok, warp ve iş parçacığı hiyerarşisi ve SM'e atama](gorsel/k2-sek-01.png)

*Şekil 1. Üç katman: ızgara → blok → iş parçacığı. Donanımda blok bir SM'e yerleşir ve 32'lik warplara bölünür. Bloklar birbirinden bağımsız ve herhangi bir sırada çalışır; bu yüzden aynı çekirdek 10 SM'li de 70 SM'li de bir GPU'da değişmeden çalışır.*

Neden iki katman (blok ve iş parçacığı), tek düz liste değil? Çünkü iki ayrı ihtiyaç var. **Ölçeklenme:** bloklar bağımsızdır, istenen sırada çalışabilir; GPU ne kadar SM'e sahipse o kadar blok aynı anda koşar. **İşbirliği:** aynı bloktaki iş parçacıkları aynı SM'dedir; paylaşımlı belleği ortak kullanır ve `__syncthreads()` ile birbirini bekleyebilir. Farklı bloklar arasında böyle bir bekleme yoktur.

Bu makinenin GPU'su (RTX 5070 Ti, hesap yeteneği 12.0) 70 SM'e sahiptir; her SM aynı anda en çok 1536 iş parçacığı (48 warp) ve 24 blok barındırır (Bölüm 1 çıktısı; CUDA Programming Guide, Tablo 33 ile aynı). Yani GPU'da aynı anda yaklaşık 107 bin iş parçacığı yerleşik olabilir. Milyonlarca elemanlı bir dizi için daha fazla blok başlatılır; zamanlayıcı biten bloğun yerine yenisini koyar.

### Matematik: adım adım

#### 1. Ana makine, cihaz ve çekirdek belirteçleri

CUDA Programming Guide (v13.5, §1.2.1) tanımı: CPU ve ona bağlı bellek ana makine ve ana makine belleğidir; GPU ve ona bağlı bellek cihaz ve cihaz belleğidir. İki bellek ayrı adres alanıdır (birleşik bellek bu dersin konusu değil). Ana makinedeki bir işaretçiyi çekirdeğe verirsen çekirdek yanlış adrese bakar.

Fonksiyon belirteçleri (§2.1.2.1 ve §2.1.8):

![Tablo](gorsel/k2-tab-01.png)

Kodumuzda `kuresel_indis_1b()` bir `__device__` fonksiyondur; bütün 1B çekirdekler onu çağırır. CuPy kaynakta `extern "C"` ister: C++ ad bozma (name mangling) kapanır, `get_function("vektor_topla")` fonksiyonu adıyla bulur.

#### 2. Yerleşik değişkenler

Her iş parçacığı dört yerleşik değişkeni okur. Hepsi üç bileşenlidir (`.x`, `.y`, `.z`):

- `threadIdx`: iş parçacığının blok içindeki numarası. `0 ≤ threadIdx.x < blockDim.x`.
- `blockIdx`: bloğun ızgara içindeki numarası. `0 ≤ blockIdx.x < gridDim.x`.
- `blockDim`: bir bloktaki iş parçacığı sayısı (her boyutta). Bütün bloklarda aynıdır.
- `gridDim`: ızgaradaki blok sayısı (her boyutta).

Sınırlar (Tablo 33 ve Bölüm 1 çıktısı): blok başına en çok 1024 iş parçacığı (`blockDim.x·blockDim.y·blockDim.z ≤ 1024`), `blockDim.z` en çok 64, `gridDim.x` en çok 2³¹ − 1, `gridDim.y` ve `gridDim.z` en çok 65535.

#### 3. 1B küresel indis ve tekliği (ispat)

Izgara *G* blok, her blok *B* iş parçacığı olsun. Bu derste *B* blok boyutudur, batch boyutu değil. Blok *b*, iş parçacığı *t* için (§2.1.2.3):

![Formül: i = b\,B + t, \qquad 0 \le b < G,\; 0 \le t < B](gorsel/k2-form-01.png)

**Önerme.** (*b*, *t*) ↦ *bB* + *t* eşlemesi {0, …, *G* − 1}×{0, …, *B* − 1} kümesinden {0, …, *GB* − 1} kümesine birebir ve örtendir. Yani her iş parçacığı farklı bir indis alır ve hiçbir indis boşta kalmaz.

![Türetme kartı: 3. 1B küresel indis ve tekliği (ispat)](gorsel/k2-tur-01.png)

*Türetme kartı: 1B küresel indis ve tekliği (ispat) (adımlar numaralı).*

Sonuç: iki iş parçacığı aynı *c*ᵢ'ye yazmaz. Yarış (race) olmaz. Bu, eleman bazlı çekirdeklerin eşzamanlama gerektirmemesinin nedenidir.

> **Sonuç: 1B indis.** `i = blockIdx.x·blockDim.x + threadIdx.x`. Eşleme birebirdir; ters dönüşüm *b* = ⌊*i*/*B*⌋, `t = i mod B`.

#### 4. Blok sayısı: tavan bölme (ispat)

*n* eleman için en az *n* iş parçacığı gerekir. Blok boyutu *B* sabitse en küçük blok sayısı *G* = ⌈*n*/*B*⌉'dir. Tamsayı aritmetiğinde (§2.1.2.3.1) şöyle yazılır:

![Formül: G = \left\lfloor \frac{n + B - 1}{B} \right\rfloor](gorsel/k2-form-02.png)

**Önerme.** *n* ≥ 1, *B* ≥ 1 tamsayıları için ⌊(*n* + *B* − 1)/*B*⌋ = ⌈*n*/*B*⌉.

![Türetme kartı: 4. Blok sayısı: tavan bölme (ispat)](gorsel/k2-tur-02.png)

*Türetme kartı: Blok sayısı: tavan bölme (ispat) (adımlar numaralı).*

Neden kayan nokta `ceil(n / B)` değil? Tamsayı yolu yuvarlama hatası taşımaz ve C'de tamsayı bölme zaten tabana yuvarlar (pozitif sayılar için). Python'da aynı formül `(n + B - 1) // B`'dir; kodda `tavan_bol` fonksiyonudur.

#### 5. Sınır denetimi neden gerekir

Başlatılan iş parçacığı sayısı *GB*'dir. Fazla iş parçacığı sayısı:

![Formül: GB - n = \begin{cases} 0 & r = 0 \\ B - r & r \ge 1 \end{cases} \;\le\; B - 1](gorsel/k2-form-03.png)

(Yukarıdaki iki durumdan: *r* ≥ 1 ise *GB* = (*q* + 1)*B* = *n* − *r* + *B*.) Yani *n* blok boyutunun katı değilse son blokta *B* − *r* iş parçacığı fazladır. Bu iş parçacıklarının indisi *n* ≤ *i* < *GB* aralığındadır. Denetim yoksa `c[i]`'ye yazarlar: dizinin sonundan sonraki belleğe. Sonuç üç türlü olabilir: başka bir tamponun verisi bozulur, erişim hatası oluşur ya da hiçbir belirti görülmez. Üçüncüsü en tehlikelisidir. Çözüm (§2.1.2.3.1): `if (i < n)`. Fazla iş parçacığı hiçbir şey yapmadan biter. Kodun 4. bölümü taşan yazmayı nöbetçi değerli bir dolgu bölgesinde sayar.

> **Sonuç: tavan bölme ve sınır.** *G* = ⌊(*n* + *B* − 1)/*B*⌋ = ⌈*n*/*B*⌉. Fazla iş parçacığı en çok *B* − 1'dir ve hepsi son bloktadır. `if (i < n)` onları susturur.

#### 6. Çekirdek başlatma sözdizimi

CUDA C++'ta yürütme yapılandırması (execution configuration) üçlü açılı ayraçla verilir (§2.1.2.2.1):

```
int B = 256;
int G = (n + B - 1) / B;
vektor_topla<<<G, B>>>(d_a, d_b, d_c, n);          // 1B: tamsayılar dim3(G,1,1), dim3(B,1,1) olur
dim3 blok(16, 16);
dim3 izgara((W + 15) / 16, (H + 15) / 16);
parlaklik<<<izgara, blok>>>(d_in, d_out, W, H, 1.3f, -20.0f);   // 2B
```

Ayraç içinde iki isteğe bağlı parametre daha vardır: dinamik paylaşımlı bellek baytı ve akış: `<<<G, B, smem, akis>>>`. CuPy'de aynı başlatma `cekirdek((G,), (B,), (args...), shared_mem=smem, stream=...)` biçimindedir. İlk demet `gridDim`, ikinci demet `blockDim`'dir. Tamsayı argümanlar `np.int32`, kayan noktalı argümanlar `np.float32` olarak verilmelidir; C imzasıyla tipleri aynı olmalıdır.

#### 7. 2B küresel indis

*H* satır, *W* sütunlu bir görüntü satır öncelikli (row-major) saklanır: piksel (*x*, *y*) (sütun *x*, satır *y*) düz bellekte *i* = *yW* + *x* adresindedir. 2B blok `(B_x, B_y)` ve 2B ızgara `(G_x, G_y)` ile:

![Formül: x = \texttt{blockIdx.x}\,B_x + \texttt{threadIdx.x}, \qquad y = \texttt{blockIdx.y}\,B_y + \texttt{threadIdx.y}, \qquad i = yW + x](gorsel/k2-form-04.png)

Gerekçe: her eksende 3. maddedeki birebir eşleme ayrı ayrı uygulanır. *x* ekseni [0, *G*ₓ*B*ₓ), *y* ekseni `[0, G_y B_y)` aralığını tek tek kaplar. Sınır denetimi iki koşuldur: `x < W && y < H`. 0 ≤ *x* < *W* ve 0 ≤ *y* < *H* iken *i* = *yW* + *x* yine bölme algoritmasıyla birebirdir (*x* kalan, *y* bölüm). Izgara boyutu: *G*ₓ = ⌈*W*/*B*ₓ⌉, `G_y = ⌈H/B_y⌉`.

**Neden *x* sütun?** Blok içinde iş parçacıklarının doğrusal numarası `t_(lin) = threadIdx.y B_x + threadIdx.x`'tir; warp bu numaranın ardışık 32'lisidir. 16×16 blokta warp 0, `threadIdx.y ∈ {0,1}` satırlarının 16'şar pikselidir. `threadIdx.x` sütuna bağlanırsa warp içindeki komşu iş parçacıkları bellekte komşu baytlara bakar. Ters bağlarsan komşu iş parçacıkları *W* bayt arayla okur. Bunun bant genişliğine etkisi Ders 8.1, Konu 3'ün konusudur (birleştirilmiş erişim).

![1920 x 1080 görüntü için 16 x 16 bloklu 2B ızgara ve son satırdaki fazla iş parçacıkları](gorsel/k2-sek-02.png)

*Şekil 2. 2B ızgara. Yatayda 1920 = 120 · 16 tam bölünür; dikeyde 1080/16 = 67,5 olduğundan 68 blok satırı gerekir ve son blok satırının alt 8 satırı sınır dışıdır. `if (x < W && y < H)` bu 15 360 iş parçacığını susturur.*

#### 8. Izgara adımlı döngü (grid-stride loop)

Şimdiye kadar "eleman başına bir iş parçacığı" kurduk; *G* veriye bağlıydı. Alternatif: ızgarayı sabit tut (ör. SM başına birkaç blok), her iş parçacığı birden çok elemanı işlesin. Toplam iş parçacığı `T = blockDim.x·gridDim.x` olsun. İş parçacığı *i*, *i*, *i* + *T*, *i* + 2*T*, … elemanlarını işler (Programming Guide §2.3.3.8'deki histogram çekirdeği bu deseni kullanır):

```
for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
    c[i] = a[i] + b[i];
```

**Önerme.** Her *j* ∈ {0, …, *n* − 1} tam bir kez işlenir.

![Türetme kartı: 8. Izgara adımlı döngü (grid-stride loop)](gorsel/k2-tur-03.png)

*Türetme kartı: Izgara adımlı döngü (grid-stride loop) (adımlar numaralı).*

Kazançlar: (1) aynı çekirdek her *n* için çalışır; *n* ızgara sınırını aşsa bile. (2) Tek blokla (`<<<1, 32>>>`) çalıştırıp sıralı hata ayıklama yapılabilir; sonuç aynıdır (kodun 5. bölümü). (3) İş parçacığı başına sabit maliyet (indis hesabı, ilklendirme) birden çok elemana bölünür. Sınır denetimi döngü koşulunun içindedir; ayrı `if` gerekmez.

#### 9. Blok tek SM'e atanır; `__syncthreads()`

Programming Guide §1.2.2.1: bir bloğun bütün iş parçacıkları tek SM'de yürür; ızgaradaki bloklar SM'lere dağıtılır ve herhangi bir sırada çalışabilir. İki sonucu var:

- **Blok içi işbirliği mümkündür.** Aynı bloğun iş parçacıkları SM'in paylaşımlı belleğini görür. `__syncthreads()` (§2.1.5, §2.3.3.2) bloktaki bütün iş parçacıkları çağrıya ulaşana kadar her birini bekletir. Çağrıdan önce yapılan paylaşımlı bellek yazmaları çağrıdan sonra bütün blok tarafından görülür.
- **Bloklar arası bekleme yoktur.** Blok 5, blok 3'ün sonucunu bekleyemez; blok 3 belki henüz başlamamıştır, belki aynı anda yerleşecek yer yoktur. Bloklar arası bağımlılık ya ikinci bir çekirdek başlatmasıyla (çekirdek sınırı tam bir eşzamanlama noktasıdır) ya da atomik işlemle çözülür.

**Örnek: blok toplamı.** *B* iş parçacığı, paylaşımlı dizi *s*[0..*B* − 1]. Ağaç indirgeme: adım *d* = *B*/2, *B*/4, …, 1 için *t* < *d* olan iş parçacığı `s[t] += s[t+d]` yapar. Doğruluk için iki bekleme noktası gerekir:

![Türetme kartı: 9. Blok tek SM'e atanır; __syncthreads()](gorsel/k2-tur-04.png)

*Türetme kartı: Blok tek SM'e atanır; \_\_syncthreads() (adımlar numaralı).*

**Uyarı: koşullu \_\_syncthreads().** Çağrı bloktaki bütün iş parçacıklarının ulaşmasını bekler. `if (t < d) { ...; __syncthreads(); }` yazarsan *t* ≥ *d* olanlar oraya hiç ulaşmaz. Davranış tanımsızdır: çekirdek kilitlenebilir ya da yanlış sonuç verebilir. Bekleme noktasını koşulun dışına koy (kodda olduğu gibi).

#### 10. Warp ayrışması ve dallanmanın bedeli

Warp 32 iş parçacığıdır ve SIMT ile yürür: bir komut warpın bütün etkin iş parçacıklarına aynı anda uygulanır (§1.2.2.2). Warp içindeki iş parçacıkları bir `if`'te farklı yöne giderse buna warp ayrışması (warp divergence) denir. Best Practices Guide §13.1'e göre ayrışan yollar ayrı ayrı yürütülür ve warpın komut sayısı artar.

**Maliyet modeli.** Warpın iki yolu olsun: A yolunun süresi `t_A`, B'ninki `t_B`. Varsayım: iki yol sıralı yürütülür; bir yol yürürken diğer yolun iş parçacıkları maskelenir (boşta bekler).

- Warpın bütün iş parçacıkları aynı yolda: süre `t_A` ya da `t_B`.
- Warp içinde iki yol da var: süre `t_A + t_B`.
- `t_A = t_B = t` ve yarı yarıya bölünme: süre 2*t*. Her yol yürürken 32 şeridin 16'sı çalışır; SIMT verimi 16/32 = 0,5.

Önemli ayrıntı: ayrışma *warp içinde* sayılır. Dal koşulu warp numarasına bağlıysa (`(threadIdx.x / 32) % 2`) her warp tek yol izler; ayrışma yoktur. Dal koşulu iş parçacığı numarasına bağlıysa (`threadIdx.x % 2`) her warp ikiye bölünür. Kodun 8. bölümü üç deseni aynı iş miktarıyla ölçer.

Sınır denetimi de bir dallanmadır, ama ucuzdur: yalnız son bloğun bir warpı ayrışır ve kısa yol "hiçbir şey yapma"dır.

![Warp ayrışmasında iki yolun sıralı yürütülmesi](gorsel/k2-sek-03.png)

*Şekil 3. Ayrışmanın bedeli. Warp içinde iki yol varsa ikisi sırayla yürür; her biri sırasında şeritlerin yarısı maskelidir. Aynı iş için süre t'den 2t'ye çıkar. Dal koşulu warp sınırına hizalıysa bedel yoktur.*

#### 11. Bellek akışı ve hata denetimi

CUDA C++'ta açık bellek yönetimiyle (§2.1.3.2) tipik akış beş adımdır:

1. `cudaMalloc(&d_a, n * sizeof(float))`: cihazda bellek ayır. İşaretçi cihaz adresidir; ana makinede onu dereferans etme.
2. `cudaMemcpy(d_a, h_a, bayt, cudaMemcpyHostToDevice)`: ana makineden cihaza kopyala.
3. `cekirdek<<<G, B>>>(...)`: başlat.
4. `cudaMemcpy(h_c, d_c, bayt, cudaMemcpyDeviceToHost)`: sonucu geri al. Bu kopya varsayılan akışta önceki çekirdeğin bitmesini bekler.
5. `cudaFree(d_a)`: belleği bırak.

CuPy bu adımları sarar: `cp.asarray(h)` = ayır + kopyala; `cp.empty_like` = ayır; `.get()` = geri kopyala; nesne silinince bellek CuPy'nin bellek havuzuna döner (havuz `cudaFree`'yi geciktirir).

**Hata denetimi.** CUDA API çağrıları `cudaError_t` döndürür. Çekirdek başlatması değer döndürmez. Bu yüzden iki tür hata ayrı yakalanır (§2.1.7):

- **Başlatma hatası** (ör. blok başına 2048 iş parçacığı, sınır 1024): başlatma anında saptanır. `cudaGetLastError()` hemen sonra çağrılırsa döndürür; çağrı hata durumunu `cudaSuccess`'e sıfırlar.
- **Yürütme hatası** (ör. geçersiz adrese yazma): çekirdek çalışırken oluşur. Başlatma çoktan dönmüştür. Hata ancak sonraki eşzamanlayıcı çağrıda (`cudaDeviceSynchronize`, `cudaMemcpy`) görünür.

Kılavuzun kalıbı: başlatmadan hemen sonra `CUDA_CHECK(cudaGetLastError())`, sonra `CUDA_CHECK(cudaDeviceSynchronize())`. Hata ayıklarken ikisini her çekirdekten sonra koy; üretimde ikinciyi kaldır, çünkü eşzamanlama boru hattını durdurur. CuPy sürücü API'sini (`cuLaunchKernel`) kullanır ve başlatma hatasını Python istisnası olarak fırlatır (kodun 9. bölümü).

#### 12. Çekirdek başlatma eşzamansızdır

Programming Guide §2.1.2.2.1: "Kernel launches are asynchronous with respect to the host thread." Başlatma, işi GPU'nun komut kuyruğuna koyar ve döner. Çekirdek arka planda çalışır. Üç sonucu:

- **Zaman ölçümü.** CPU saatiyle ölçerken önce ve sonra `cudaDeviceSynchronize()` gerekir (Best Practices Guide §9.1.1). Ya da CUDA olayları kullanılır; kodumuz `cp.cuda.Event` ile ölçer.
- **Örtüşme.** CPU, GPU çalışırken sonraki karenin ön işlemesini hazırlayabilir. Akışlar ve kopya örtüşmesi Ders 8.1, Konu 4'te.
- **Hata konumu.** Yürütme hatası, hatayı yapan satırda değil, sonraki eşzamanlama noktasında raporlanır. Hata ayıklarken `CUDA_LAUNCH_BLOCKING=1` ortam değişkeni başlatmaları eşzamanlı yapar.

#### 13. Doluluk hesabı ve blok boyutu seçimi

Doluluk (Best Practices §11.1): SM başına etkin warp sayısının en çok etkin warp sayısına oranı. Bir SM'e kaç blok sığar? Dört kaynak ayrı ayrı sınır koyar; en küçüğü geçerlidir. *B* blok boyutu, *w* = ⌈*B*/32⌉ blok başına warp, *r* iş parçacığı başına yazmaç, *s* blok başına paylaşımlı bellek (bayt) olsun. Hesap yeteneği 12.0 sınırları (Tablo 33, 34): SM başına 1536 iş parçacığı (48 warp), 24 blok, 65 536 yazmaç, 102 400 bayt paylaşımlı bellek; ayrıca blok başına 1024 bayt sistem payı (`reservedSharedMemPerBlock`, Bölüm 1 çıktısı).

![Formül: b_{SM} = \min\left( \left\lfloor \frac{1536}{32w} \right\rfloor,\; 24,\; \left\lfloor \frac{65536}{r \cdot 32w} \right\rfloor,\; \left\lfloor \frac{102400}{s + 1024} \right\rfloor \right), \qquad \text{doluluk} = \frac{b_{SM}\, w}{48}](gorsel/k2-form-05.png)

Varsayım: yazmaç ve paylaşımlı bellek ayırma tanecikleri (allocation granularity) yok sayıldı. Gerçek donanım yazmaçları warp başına belirli bir birim katına yuvarlar; bu formül o yüzden üst sınırdır. Kesin değeri sürücünün doluluk API'si (`cudaOccupancyMaxActiveBlocksPerMultiprocessor`) ya da Nsight Compute'taki doluluk hesaplayıcısı verir (Best Practices §11.1.1). Kodun 10. bölümü elle hesabı API ile karşılaştırır. Paylaşımlı bellek kullanmayan çekirdekte dördüncü terim yoktur.

**Elle tablo** (vektör toplama, yazmaç sınırı bağlamıyor, *s* = 0):

![Tablo](gorsel/k2-tab-02.png)

İki uç ders verir. *B* = 32: blok sınırı (24) devreye girer, SM yarı boş kalır. *B* = 1024: 1536, 1024'ün katı değildir; ikinci blok sığmaz, 16 warplık yer boşa gider. **Yazmaç sınırı örneği:** *r* = 64, *B* = 256 ise ⌊65536/(64·256)⌋ = 4 blok, 32 warp, doluluk 0,67. **Paylaşımlı bellek sınırı örneği:** *s* = 40 960 bayt, *B* = 256 ise ⌊102400/41984⌋ = 2 blok, 16 warp, doluluk 0,33.

**Blok boyutu kuralı** (Best Practices §11.3): blok boyutu 32'nin katı olmalı; 128 ile 256 arası deneme için iyi bir başlangıç aralığıdır; en az 64, o da yalnız SM başına birden çok eşzamanlı blok varsa. 32'nin katı olmayan blok son warpı yarım bırakır: *B* = 100 için *w* = 4 warp ayrılır, 128 şeritten 28'i hiç çalışmaz. 128-256 aralığının gerekçesi tablodadır: tam doluluk verir, SM başına birden çok blok bırakır (biri `__syncthreads()`'te beklerken diğeri çalışır) ve yazmaç ya da paylaşımlı bellek arttığında doluluk birden düşmez.

Doluluk tek başına hız değildir. Bellek sınırlı bir çekirdekte bellek isteklerini havada tutacak kadar warp gerekir; ondan sonrası kazanç getirmez. Kodun 10. bölümündeki tarama bunu gösterir.

> **Sonuç: doluluk.** `b_SM = min(iş parçacığı, blok, yazmaç, paylaşımlı bellek sınırı)`; doluluk `= b_SMw/48` (CC 12.0). Başlangıç: *B* ∈ {128, 256}, 32'nin katı.

### Elle örnek

#### A. 1B: *n* = 10, *B* = 4

1. Blok sayısı: *G* = ⌊(10 + 4 − 1)/4⌋ = ⌊13/4⌋ = 3. Kontrol: 10 = 2·4 + 2, *r* = 2 ≥ 1, tavan *q* + 1 = 3.
2. Başlatılan iş parçacığı: 3·4 = 12. Fazla: 12 − 10 = 2 = *B* − *r*.
3. İndisler *i* = 4*b* + *t*:

![Tablo](gorsel/k2-tab-03.png)

1. Blok 2'nin *t* = 2, 3 iş parçacıkları (*i* = 10, 11) sınır denetiminde durur. Kodun 2. bölümü ilk 10 sütunu basar.

#### B. 1B: *n* = 1 000 003, *B* = 256

![Türetme kartı: B. 1B: n = 1 000 003, B = 256](gorsel/k2-tur-05.png)

*Türetme kartı: B. 1B: n = 1 000 003, B = 256 (adımlar numaralı).*

#### C. 2B: 1920 × 1080 parlaklık

1. Blok (16, 16) = 256 iş parçacığı = 8 warp.
2. *G*ₓ = ⌊(1920 + 15)/16⌋ = ⌊1935/16⌋ = 120. `G_y = ⌊(1080 + 15)/16⌋ = ⌊1095/16⌋ = 68`.
3. İş parçacığı: 120·68·256 = 2 088 960. Piksel: 1920·1080 = 2 073 600. Fazla: 15 360 = 1920·8 (son blok satırında 68·16 − 1080 = 8 boş satır).
4. Piksel (*x*, *y*) = (17, 1): `blockIdx = (⌊17/16⌋, ⌊1/16⌋) = (1, 0)`; `threadIdx = (17 mod 16, 1 mod 16) = (1, 1)`; *i* = 1·1920 + 17 = 1937.
5. Piksel (1919, 1079): `blockIdx = (119, 67)`, `threadIdx = (15, 7)`, *i* = 1079·1920 + 1919 = 2 071 680 + 1919 = 2 073 599 (son piksel, *HW* − 1).
6. Dönüşüm *y* = clip(rint(1,3 *x* − 20), 0, 255):

![Tablo](gorsel/k2-tab-04.png)

`rintf` (CUDA) ve `np.rint` (NumPy) yarımı çifte yuvarlar: 12,5 → 12, 25,5 → 26.

1. **Float32 ve FMA uyarısı.** 1,3 float32'de tam gösterilemez: fl(1,3) = 1,29999995…. Girdi 35 için tam çarpım 45,4999983…'tür. İki yol vardır:  Önce çarp, float32'ye yuvarla (NumPy): 45,5 çıkar (45 civarında float32 aralığı 2⁻¹⁸ ≈ 3,8×10⁻⁶; fark 1,7×10⁻⁶ yarım aralıktan küçük). 45,5 − 20 = 25,5 → 26. FMA (çarpıp yuvarlamadan topla, tek yuvarlama): 25,4999983… → 25.  Sonuç 1 gri düzeyi farklıdır. Derleyici `a * x + b` ifadesini varsayılan olarak FMA'ya birleştirir. Kodun 6. bölümü bunu ölçer: farkın çıktığı girdiler 35 ve 55'tir (55 için 71,5 − 20 = 51,5: NumPy 52, FMA 51). Tablonun öteki satırları iki yolda aynıdır.

#### D. Doluluk

Tablodaki *B* = 1024 satırı: *w* = 32; iş parçacığı sınırı ⌊1536/1024⌋ = 1; `b_SM = 1`; etkin warp 32; doluluk 32/48 = 0,667. Paylaşımlı bellekli blok toplamı (*s* = 40 960, *B* = 256): ⌊102 400/(40 960 + 1024)⌋ = ⌊2,439⌋ = 2 blok; 2·8 = 16 warp; doluluk 16/48 = 0,333. Kodun 10. bölümü iki sayıyı sürücü API'siyle karşılaştırır.

### Kod: CuPy RawKernel ile

Dosya: `asama-8/kod/0002_cuda_hiyerarsi.py`. Çekirdekler CUDA C++ kaynağıdır; CuPy `RawModule` onları NVRTC ile çalışma anında derler. Bu yol `nvcc` ve MSVC istemez. Ortam: CuPy 14.2.0, NumPy 2.4.6, RTX 5070 Ti, sürücü 621.14. Betik `araclar/gpu_calistir.py` ile çalıştırıldı (tek GPU süreci, bellek kapısı):

```
py -3.12 araclar/gpu_calistir.py asama-8/.venv-gpu/Scripts/python.exe asama-8/kod/0002_cuda_hiyerarsi.py
```

Satır satır anahtar noktalar:

- `KAYNAK`: bütün çekirdekler tek C++ dizgesindedir. `extern "C"` adları korur. `kuresel_indis_1b` bir `__device__` yardımcıdır.
- `cp.RawModule(code=KAYNAK)`: NVRTC ile derler; `get_function` bir `RawKernel` döndürür. İkinci modül `--fmad=false` ile derlenir (Bölüm 6).
- `k((G,), (B,), (args))`: `<<<G, B>>>` karşılığıdır. Skaler argümanlar `np.int32`/`np.float32` ile tiplenir.
- `sure_ms`: ısınma, sonra CUDA olaylarıyla 20 ölçüm; ortanca döner. Olay GPU zaman çizelgesine yazılır; eşzamansızlıktan etkilenmez.
- Bölüm 4: sınır denetimsiz çekirdek yalnız dolgulu tamponda çalıştırılır. Taşan iş parçacıkları kendi ayrılmış belleğimize yazar; başka tampon bozulmaz.
- Bölüm 7: `shared_mem=B * 4`, `extern __shared__` dizisinin bayt sayısıdır (ayracın üçüncü parametresi).
- Bölüm 10: `k.num_regs` derleyicinin iş parçacığı başına ayırdığı yazmaç sayısıdır (`nvcc --resource-usage` karşılığı). `driver.occupancyMaxActiveBlocksPerMultiprocessor` sürücünün doluluk hesabıdır.

```
"""Ders 0002 — CUDA iş parçacığı hiyerarşisi.

Bölümler:
  1. Cihaz özellikleri (cudaGetDeviceProperties karşılığı)
  2. Elle örnek: n = 10, blok = 4 -> 3 blok; her iş parçacığının indisi
  3. Vektör toplama: RawKernel, tavan bölme, sınır denetimi, NumPy ile karşılaştırma
  4. Sınır denetimi olmadan: dolgu bölgesine taşan yazma sayısı
  5. Izgara adımlı döngü: sabit, küçük ızgara ile aynı sonuç
  6. 2B parlaklık/kontrast çekirdeği: dim3 blok (16, 16), NumPy ile birebir karşılaştırma
  7. Blok içi __syncthreads(): paylaşımlı bellekte blok toplamı
  8. Warp ayrışması: aynı iş, üç dallanma deseni, süre oranı
  9. Eşzamansız başlatma ve hata denetimi
 10. Blok boyutu taraması ve doluluk: elle hesap ile sürücü API'si
Çalıştırma: araclar/gpu_calistir.py ile (tek GPU süreci). Tohum sabit. Birkaç saniye sürer.
"""
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
import cupy as cp
from cupy_backends.cuda.api import driver

CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
rng = np.random.default_rng(0)             # tohum sabit


def tavan_bol(a, b):
    """ceil(a / b), yalnız tamsayı işlemiyle: (a + b - 1) // b."""
    return (a + b - 1) // b


def sure_ms(fn, tekrar=20, isinma=3):
    """GPU süresini CUDA olaylarıyla ölçer; ortanca değeri (ms) döndürür."""
    for _ in range(isinma):
        fn()
    cp.cuda.Device().synchronize()
    sureler = []
    for _ in range(tekrar):
        bas, son = cp.cuda.Event(), cp.cuda.Event()
        bas.record()
        fn()
        son.record()
        son.synchronize()
        sureler.append(cp.cuda.get_elapsed_time(bas, son))
    return float(np.median(sureler))


# ---------------------------------------------------------------- çekirdekler
KAYNAK = r'''
extern "C" {

// __device__: yalnız GPU'dan çağrılır; ana makine onu başlatamaz.
__device__ int kuresel_indis_1b() {
    return blockIdx.x * blockDim.x + threadIdx.x;
}

// Her iş parçacığı kendi kimliğini yazar (elle örneği doğrulamak için).
__global__ void kimlik_yaz(int* blok, int* is, int* kuresel, int n) {
    int i = kuresel_indis_1b();
    if (i < n) {                       // sınır denetimi
        blok[i] = blockIdx.x;
        is[i] = threadIdx.x;
        kuresel[i] = i;
    }
}

// Vektör toplama: c = a + b. Sınır denetimli.
__global__ void vektor_topla(const float* a, const float* b, float* c, int n) {
    int i = kuresel_indis_1b();
    if (i < n) c[i] = a[i] + b[i];
}

// Aynı çekirdek, sınır denetimi YOK (yalnız Bölüm 4'te, dolgulu tamponda).
__global__ void vektor_topla_denetimsiz(const float* a, const float* b, float* c, int n) {
    int i = kuresel_indis_1b();
    c[i] = a[i] + b[i];
}

// Izgara adımlı döngü: her iş parçacığı i, i + T, i + 2T, ... elemanlarını işler.
__global__ void vektor_topla_adimli(const float* a, const float* b, float* c, int n) {
    int T = blockDim.x * gridDim.x;    // ızgaradaki toplam iş parçacığı
    for (int i = kuresel_indis_1b(); i < n; i += T) c[i] = a[i] + b[i];
}

// 2B parlaklık/kontrast: y = clamp(rint(alfa * x + beta), 0, 255). x: sütun, y: satır.
__global__ void parlaklik(const unsigned char* girdi, unsigned char* cikti,
                          int genislik, int yukseklik, float alfa, float beta) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < genislik && y < yukseklik) {
        int i = y * genislik + x;      // satır öncelikli düz indis
        float v = alfa * (float)girdi[i] + beta;
        v = fminf(fmaxf(rintf(v), 0.0f), 255.0f);
        cikti[i] = (unsigned char)v;
    }
}

// Blok toplamı: paylaşımlı bellekte ağaç indirgeme; her adım arasında __syncthreads().
__global__ void blok_toplam(const float* a, float* blok_sonuc, int n) {
    extern __shared__ float s[];       // boyutu başlatmada verilir (blockDim.x * 4 bayt)
    int t = threadIdx.x;
    int i = blockIdx.x * blockDim.x + t;
    s[t] = (i < n) ? a[i] : 0.0f;      // sınır dışı iş parçacığı 0 katar
    __syncthreads();                   // bütün s[] dolmadan kimse okumasın
    for (int adim = blockDim.x / 2; adim > 0; adim >>= 1) {
        if (t < adim) s[t] += s[t + adim];
        __syncthreads();               // bu turun yazmaları bitmeden sonraki tur başlamasın
    }
    if (t == 0) blok_sonuc[blockIdx.x] = s[0];
}

// Warp ayrışması: desen 0 -> dal yok; 1 -> çift/tek iş parçacığı (warp içi ayrışma);
// 2 -> çift/tek warp (warp içinde herkes aynı dal).
__global__ void dallan(float* out, int n, int desen, int tur) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = (float)(i & 1023) * 1e-3f;
    int yol = 0;
    if (desen == 1) yol = threadIdx.x & 1;
    if (desen == 2) yol = (threadIdx.x >> 5) & 1;
    if (yol == 0) { for (int k = 0; k < tur; ++k) x = x * 0.9999f + 0.5f; }
    else          { for (int k = 0; k < tur; ++k) x = x * 1.0001f - 0.5f; }
    out[i] = x;
}

}
'''
mod = cp.RawModule(code=KAYNAK)            # NVRTC ile derlenir; nvcc ve MSVC gerekmez
k_kimlik = mod.get_function("kimlik_yaz")
k_topla = mod.get_function("vektor_topla")
k_topla_d = mod.get_function("vektor_topla_denetimsiz")
k_adimli = mod.get_function("vektor_topla_adimli")
k_parlak = mod.get_function("parlaklik")
k_toplam = mod.get_function("blok_toplam")
k_dallan = mod.get_function("dallan")
# FMA birleştirmesi kapalı sürüm (Bölüm 6 için)
mod_nofma = cp.RawModule(code=KAYNAK, options=("--fmad=false",))
k_parlak_nofma = mod_nofma.get_function("parlaklik")

# ---------------------------------------------------------------- 1
print("=== 1. Cihaz özellikleri ===")
p = cp.cuda.runtime.getDeviceProperties(0)
print("ad:", p["name"].decode(), "| hesap yeteneği:", f"{p['major']}.{p['minor']}",
      "| SM sayısı:", p["multiProcessorCount"])
for ad in ["warpSize", "maxThreadsPerBlock", "maxThreadsDim", "maxGridSize",
           "maxThreadsPerMultiProcessor", "maxBlocksPerMultiProcessor",
           "regsPerMultiprocessor", "sharedMemPerMultiprocessor", "sharedMemPerBlock",
           "sharedMemPerBlockOptin", "reservedSharedMemPerBlock"]:
    print(f"  {ad}: {p[ad]}")
SM = p["multiProcessorCount"]
print("SM başına en çok warp:", p["maxThreadsPerMultiProcessor"] // p["warpSize"],
      "| GPU'da aynı anda yerleşik en çok iş parçacığı:", SM * p["maxThreadsPerMultiProcessor"])

# ---------------------------------------------------------------- 2
print("\n=== 2. Elle örnek: n = 10, blockDim = 4 ===")
n, B = 10, 4
G = tavan_bol(n, B)
print("blok sayısı = ceil(10/4) =", G, "| başlatılan iş parçacığı =", G * B,
      "| boşta kalan =", G * B - n)
blok = cp.full(n, -1, cp.int32); isp = cp.full(n, -1, cp.int32); kur = cp.full(n, -1, cp.int32)
k_kimlik((G,), (B,), (blok, isp, kur, np.int32(n)))
print("blockIdx.x :", blok.get())
print("threadIdx.x:", isp.get())
print("i          :", kur.get())

# ---------------------------------------------------------------- 3
print("\n=== 3. Vektör toplama (sınır denetimli) ===")
n = 1_000_003                               # 256'nın katı değil
a_h = rng.standard_normal(n).astype(np.float32)
b_h = rng.standard_normal(n).astype(np.float32)
a = cp.asarray(a_h); b = cp.asarray(b_h)    # cudaMalloc + cudaMemcpy(HostToDevice)
c = cp.empty_like(a)                         # cudaMalloc
B = 256
G = tavan_bol(n, B)
print("n =", n, "| blok =", B, "| ızgara =", G, "| fazla iş parçacığı =", G * B - n)
k_topla((G,), (B,), (a, b, c, np.int32(n)))
c_h = c.get()                                # cudaMemcpy(DeviceToHost); örtük eşzamanlama
print("NumPy ile en büyük mutlak fark:", np.abs(c_h - (a_h + b_h)).max())
print("birebir eşit mi:", np.array_equal(c_h, a_h + b_h))

# ---------------------------------------------------------------- 4
print("\n=== 4. Sınır denetimi olmadan ===")
DOLGU = G * B - n                            # taşacak iş parçacığı sayısı
NOBET = np.float32(-12345.0)                 # nöbetçi değer
a_d = cp.zeros(n + DOLGU, cp.float32); a_d[:n] = a
b_d = cp.zeros(n + DOLGU, cp.float32); b_d[:n] = b
c_d = cp.full(n + DOLGU, NOBET, cp.float32)  # dolgu bölgesi nöbetçiyle dolu
k_topla_d((G,), (B,), (a_d, b_d, c_d, np.int32(n)))
degisen = int((c_d[n:] != NOBET).sum())
print(f"dolgu bölgesi {DOLGU} eleman; çekirdeğin yazdığı: {degisen}")
c_d2 = cp.full(n + DOLGU, NOBET, cp.float32)
k_topla((G,), (B,), (a_d, b_d, c_d2, np.int32(n)))
print("sınır denetimli sürümde dolguya yazılan:", int((c_d2[n:] != NOBET).sum()))
del a_d, b_d, c_d, c_d2

# ---------------------------------------------------------------- 5
print("\n=== 5. Izgara adımlı döngü ===")
G_kucuk = 4 * SM                             # SM başına 4 blok
c2 = cp.empty_like(a)
k_adimli((G_kucuk,), (B,), (a, b, c2, np.int32(n)))
toplam_is = G_kucuk * B
print("ızgara =", G_kucuk, "blok x", B, "=", toplam_is, "iş parçacığı;",
      "iş parçacığı başına eleman ~", round(n / toplam_is, 2))
print("tek geçişli sürümle birebir eşit mi:", bool(cp.array_equal(c, c2)))
c3 = cp.empty_like(a)
k_adimli((1,), (32,), (a, b, c3, np.int32(n)))   # uç durum: tek warp
print("1 blok x 32 iş parçacığı ile de eşit mi:", bool(cp.array_equal(c, c3)))

# ---------------------------------------------------------------- 6
print("\n=== 6. 2B parlaklık çekirdeği ===")
H, W = 1080, 1920
img_h = rng.integers(0, 256, size=(H, W), dtype=np.uint8)
alfa, beta = np.float32(1.3), np.float32(-20.0)
img = cp.asarray(img_h)
out = cp.empty_like(img)
blok2 = (16, 16)                             # (x, y): 256 iş parçacığı
izgara2 = (tavan_bol(W, 16), tavan_bol(H, 16))
print("blok =", blok2, "| ızgara =", izgara2, "| toplam iş parçacığı =",
      izgara2[0] * izgara2[1] * 256, "| piksel =", H * W)
ref = np.clip(np.rint(alfa * img_h.astype(np.float32) + beta), 0, 255).astype(np.uint8)
k_parlak(izgara2, blok2, (img, out, np.int32(W), np.int32(H), alfa, beta))
fark = out.get() != ref
print("FMA açık (varsayılan): farklı piksel =", int(fark.sum()))
print("  farkın çıktığı girdi değerleri:", np.unique(img_h[fark]).tolist())
# elle örnekteki girdiler: 256 değerin hepsi tek satırlık bir "görüntü"
tum = cp.arange(256, dtype=cp.uint8)
o_fma = cp.empty_like(tum); o_nofma = cp.empty_like(tum)
k_parlak((1, 1), (256, 1), (tum, o_fma, np.int32(256), np.int32(1), alfa, beta))
k_parlak_nofma((1, 1), (256, 1), (tum, o_nofma, np.int32(256), np.int32(1), alfa, beta))
ref256 = np.clip(np.rint(alfa * np.arange(256, dtype=np.float32) + beta), 0, 255).astype(np.uint8)
for xv in [10, 25, 35, 100, 200, 250]:
    print(f"  girdi {xv:3d}: float32 alfa*x = {float(alfa * np.float32(xv)):.7f}  NumPy={ref256[xv]}"
          f"  FMA açık={int(o_fma[xv])}  FMA kapalı={int(o_nofma[xv])}")
k_parlak_nofma(izgara2, blok2, (img, out, np.int32(W), np.int32(H), alfa, beta))
print("FMA kapalı (--fmad=false): farklı piksel =", int((out.get() != ref).sum()))
# elle örnekteki üç piksel
for xp, yp in [(0, 0), (17, 1), (1919, 1079)]:
    i = yp * W + xp
    print(f"  piksel (x={xp}, y={yp}): blockIdx=({xp // 16},{yp // 16}) threadIdx=({xp % 16},{yp % 16})"
          f" i={i}  girdi={img_h[yp, xp]} çıktı={int(out[yp, xp])}")

# ---------------------------------------------------------------- 7
print("\n=== 7. __syncthreads() ile blok toplamı ===")
B = 256
G = tavan_bol(n, B)
bs = cp.empty(G, cp.float32)
k_toplam((G,), (B,), (a, bs, np.int32(n)), shared_mem=B * 4)
pad = np.zeros(G * B, np.float64); pad[:n] = a_h
ref_bs = pad.reshape(G, B).sum(axis=1)
print("blok sayısı:", G, "| float64 referansa en büyük mutlak fark:",
      f"{np.abs(bs.get() - ref_bs).max():.3e}")
print("blok toplamlarının toplamı:", f"{float(bs.sum()):.4f}", "| float64:", f"{a_h.astype(np.float64).sum():.4f}")

# ---------------------------------------------------------------- 8
print("\n=== 8. Warp ayrışması ===")
nd, tur = 1 << 22, 4096
od = cp.empty(nd, cp.float32)
Gd = tavan_bol(nd, 256)
sureler = {}
for desen, ad in [(0, "dal yok"), (2, "warp başına dal"), (1, "warp içi ayrışma")]:
    sureler[desen] = sure_ms(lambda: k_dallan((Gd,), (256,), (od, np.int32(nd), np.int32(desen), np.int32(tur))), tekrar=10)
    print(f"desen {desen} ({ad}): {sureler[desen]:.3f} ms")
print("warp içi ayrışma / dal yok oranı:", round(sureler[1] / sureler[0], 2))
print("warp başına dal / dal yok oranı:", round(sureler[2] / sureler[0], 2))

# ---------------------------------------------------------------- 9
print("\n=== 9. Eşzamansız başlatma ve hata denetimi ===")
cp.cuda.Device().synchronize()
t0 = time.perf_counter()
k_dallan((Gd,), (256,), (od, np.int32(nd), np.int32(1), np.int32(4 * tur)))
t1 = time.perf_counter()
cp.cuda.Device().synchronize()               # cudaDeviceSynchronize
t2 = time.perf_counter()
print(f"başlatma çağrısının dönüş süresi: {(t1 - t0) * 1e3:.3f} ms")
print(f"eşzamanlamaya kadar geçen süre : {(t2 - t0) * 1e3:.3f} ms")
try:
    k_topla((1,), (2048,), (a, b, c, np.int32(n)))   # blok sınırı 1024
    cp.cuda.Device().synchronize()
    print("hata yok (beklenmiyordu)")
except Exception as e:
    print("blok = 2048 ile başlatma:", type(e).__name__, "-", str(e).splitlines()[0])
k_topla((G,), (256,), (a, b, c, np.int32(n)))
cp.cuda.Device().synchronize()
print("sonraki doğru başlatma çalıştı mı:", bool(cp.array_equal(c, cp.asarray(a_h + b_h))))

# ---------------------------------------------------------------- 10
print("\n=== 10. Blok boyutu ve doluluk ===")
print("vektor_topla yazmaç/iş parçacığı:", k_topla.num_regs,
      "| blok_toplam yazmaç:", k_toplam.num_regs, "| dallan yazmaç:", k_dallan.num_regs)


def doluluk_elle(B, yazmac, smem_blok):
    """Basitleştirilmiş doluluk: yazmaç ve paylaşımlı bellek ayırma tanecikleri yok sayılır."""
    warp_blok = tavan_bol(B, 32)
    s_is = p["maxThreadsPerMultiProcessor"] // (warp_blok * 32)
    s_blok = p["maxBlocksPerMultiProcessor"]
    s_reg = p["regsPerMultiprocessor"] // (yazmac * warp_blok * 32) if yazmac else 10**9
    s_smem = (p["sharedMemPerMultiprocessor"] // (smem_blok + p["reservedSharedMemPerBlock"])
              if smem_blok else 10**9)
    blok_sm = min(s_is, s_blok, s_reg, s_smem)
    return blok_sm, blok_sm * warp_blok / (p["maxThreadsPerMultiProcessor"] // 32)


n_t = 1 << 24
at = cp.asarray(rng.standard_normal(n_t).astype(np.float32))
bt = cp.asarray(rng.standard_normal(n_t).astype(np.float32))
ct = cp.empty_like(at)
boyutlar = [32, 64, 128, 256, 512, 1024]
ms_list = []
print(" blok | blok/SM elle | blok/SM API | doluluk | süre (ms) | GB/s")
for B in boyutlar:
    Gt = tavan_bol(n_t, B)
    ms = sure_ms(lambda: k_topla((Gt,), (B,), (at, bt, ct, np.int32(n_t))))
    ms_list.append(ms)
    bsm, dol = doluluk_elle(B, k_topla.num_regs, 0)
    api = driver.occupancyMaxActiveBlocksPerMultiprocessor(k_topla.kernel.ptr, B, 0)
    gbs = 3 * 4 * n_t / (ms * 1e-3) / 1e9
    print(f" {B:4d} | {bsm:12d} | {api:11d} | {dol:7.2f} | {ms:9.4f} | {gbs:6.1f}")
print("paylaşımlı bellek sınırlı durum: blok_toplam, B = 256, dinamik paylaşımlı bellek 40960 bayt")
bsm, dol = doluluk_elle(256, k_toplam.num_regs, 40960)
api = driver.occupancyMaxActiveBlocksPerMultiprocessor(k_toplam.kernel.ptr, 256, 40960)
print(f"  elle: {bsm} blok/SM, doluluk {dol:.3f} | API: {api} blok/SM")
onerilen = driver.occupancyMaxPotentialBlockSize(k_topla.kernel.ptr, 0, 0)
print("occupancyMaxPotentialBlockSize (vektor_topla):", onerilen)

# PNG 1: blok boyutu taraması
fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=120)
gbs_list = [3 * 4 * n_t / (m * 1e-3) / 1e9 for m in ms_list]
ax.plot(boyutlar, gbs_list, "o-")
ax.set_xscale("log", base=2)
ax.set_xticks(boyutlar, [str(x) for x in boyutlar])
ax.set_xlabel("blok boyutu (iş parçacığı)")
ax.set_ylabel("etkin bant genişliği (GB/s)")
ax.set_ylim(0, max(gbs_list) * 1.1)               # eksen sıfırdan başlar
ax.set_title(f"vektör toplama, n = 2^24, {p['name'].decode()}")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(CIKTI / "0002_blok_boyutu.png")

# PNG 2: 2B ızgarada blockIdx haritası (küçük görüntü: 40 x 24, blok 16 x 16)
Wk, Hk = 40, 24
gx, gy = tavan_bol(Wk, 16), tavan_bol(Hk, 16)
harita = np.full((gy * 16, gx * 16), np.nan)
for by in range(gy):
    for bx in range(gx):
        harita[by * 16:(by + 1) * 16, bx * 16:(bx + 1) * 16] = by * gx + bx
maske = np.zeros_like(harita, dtype=bool); maske[:Hk, :Wk] = True
fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=120)
ax.imshow(np.where(maske, harita, np.nan), cmap="tab10", vmin=0, vmax=9, interpolation="nearest")
ax.imshow(np.where(~maske, 1.0, np.nan), cmap="Greys", vmin=0, vmax=2, alpha=0.6, interpolation="nearest")
for by in range(gy):
    for bx in range(gx):
        cx = (bx * 16 + min((bx + 1) * 16, Wk)) / 2 - 0.5   # bloğun görüntü içindeki kısmının ortası
        cy = (by * 16 + min((by + 1) * 16, Hk)) / 2 - 0.5
        ax.text(cx, cy, f"({bx},{by})", ha="center", va="center", fontsize=9)
ax.axvline(Wk - 0.5, color="k", lw=1.5); ax.axhline(Hk - 0.5, color="k", lw=1.5)
ax.set_title(f"40 x 24 görüntü, blok 16 x 16, ızgara {gx} x {gy}; gri: sınır dışı iş parçacığı")
ax.set_xlabel("x (sütun)"); ax.set_ylabel("y (satır)")
fig.tight_layout()
fig.savefig(CIKTI / "0002_izgara_haritasi.png")
dis = gx * gy * 256 - Wk * Hk
print(f"\nharita: ızgara {gx} x {gy}, iş parçacığı {gx * gy * 256}, piksel {Wk * Hk}, sınır dışı {dis}")
print("PNG yazıldı:", "0002_blok_boyutu.png, 0002_izgara_haritasi.png")
print("tepe GPU belleği (CuPy havuzu, MB):", round(cp.get_default_memory_pool().total_bytes() / 2**20, 1))
```

Gerçek çıktı:

```
=== 1. Cihaz özellikleri ===
ad: NVIDIA GeForce RTX 5070 Ti | hesap yeteneği: 12.0 | SM sayısı: 70
  warpSize: 32
  maxThreadsPerBlock: 1024
  maxThreadsDim: (1024, 1024, 64)
  maxGridSize: (2147483647, 65535, 65535)
  maxThreadsPerMultiProcessor: 1536
  maxBlocksPerMultiProcessor: 24
  regsPerMultiprocessor: 65536
  sharedMemPerMultiprocessor: 102400
  sharedMemPerBlock: 49152
  sharedMemPerBlockOptin: 101376
  reservedSharedMemPerBlock: 1024
SM başına en çok warp: 48 | GPU'da aynı anda yerleşik en çok iş parçacığı: 107520

=== 2. Elle örnek: n = 10, blockDim = 4 ===
blok sayısı = ceil(10/4) = 3 | başlatılan iş parçacığı = 12 | boşta kalan = 2
blockIdx.x : [0 0 0 0 1 1 1 1 2 2]
threadIdx.x: [0 1 2 3 0 1 2 3 0 1]
i          : [0 1 2 3 4 5 6 7 8 9]

=== 3. Vektör toplama (sınır denetimli) ===
n = 1000003 | blok = 256 | ızgara = 3907 | fazla iş parçacığı = 189
NumPy ile en büyük mutlak fark: 0.0
birebir eşit mi: True

=== 4. Sınır denetimi olmadan ===
dolgu bölgesi 189 eleman; çekirdeğin yazdığı: 189
sınır denetimli sürümde dolguya yazılan: 0

=== 5. Izgara adımlı döngü ===
ızgara = 280 blok x 256 = 71680 iş parçacığı; iş parçacığı başına eleman ~ 13.95
tek geçişli sürümle birebir eşit mi: True
1 blok x 32 iş parçacığı ile de eşit mi: True

=== 6. 2B parlaklık çekirdeği ===
blok = (16, 16) | ızgara = (120, 68) | toplam iş parçacığı = 2088960 | piksel = 2073600
FMA açık (varsayılan): farklı piksel = 16264
  farkın çıktığı girdi değerleri: [35, 55]
  girdi  10: float32 alfa*x = 13.0000000  NumPy=0  FMA açık=0  FMA kapalı=0
  girdi  25: float32 alfa*x = 32.5000000  NumPy=12  FMA açık=12  FMA kapalı=12
  girdi  35: float32 alfa*x = 45.5000000  NumPy=26  FMA açık=25  FMA kapalı=26
  girdi 100: float32 alfa*x = 130.0000000  NumPy=110  FMA açık=110  FMA kapalı=110
  girdi 200: float32 alfa*x = 260.0000000  NumPy=240  FMA açık=240  FMA kapalı=240
  girdi 250: float32 alfa*x = 325.0000000  NumPy=255  FMA açık=255  FMA kapalı=255
FMA kapalı (--fmad=false): farklı piksel = 0
  piksel (x=0, y=0): blockIdx=(0,0) threadIdx=(0,0) i=0  girdi=212 çıktı=255
  piksel (x=17, y=1): blockIdx=(1,0) threadIdx=(1,1) i=1937  girdi=77 çıktı=80
  piksel (x=1919, y=1079): blockIdx=(119,67) threadIdx=(15,7) i=2073599  girdi=154 çıktı=180

=== 7. __syncthreads() ile blok toplamı ===
blok sayısı: 3907 | float64 referansa en büyük mutlak fark: 4.809e-06
blok toplamlarının toplamı: 1000.5239 | float64: 1000.5239

=== 8. Warp ayrışması ===
desen 0 (dal yok): 2.334 ms
desen 2 (warp başına dal): 2.377 ms
desen 1 (warp içi ayrışma): 5.219 ms
warp içi ayrışma / dal yok oranı: 2.24
warp başına dal / dal yok oranı: 1.02

=== 9. Eşzamansız başlatma ve hata denetimi ===
başlatma çağrısının dönüş süresi: 0.077 ms
eşzamanlamaya kadar geçen süre : 26.790 ms
blok = 2048 ile başlatma: CUDADriverError - CUDA_ERROR_INVALID_VALUE: invalid argument
sonraki doğru başlatma çalıştı mı: True

=== 10. Blok boyutu ve doluluk ===
vektor_topla yazmaç/iş parçacığı: 12 | blok_toplam yazmaç: 11 | dallan yazmaç: 10
 blok | blok/SM elle | blok/SM API | doluluk | süre (ms) | GB/s
   32 |           24 |          24 |    0.50 |    0.2818 |  714.4
   64 |           24 |          24 |    1.00 |    0.2502 |  804.8
  128 |           12 |          12 |    1.00 |    0.2489 |  808.8
  256 |            6 |           6 |    1.00 |    0.2560 |  786.3
  512 |            3 |           3 |    1.00 |    0.2460 |  818.3
 1024 |            1 |           1 |    0.67 |    0.2685 |  749.7
paylaşımlı bellek sınırlı durum: blok_toplam, B = 256, dinamik paylaşımlı bellek 40960 bayt
  elle: 2 blok/SM, doluluk 0.333 | API: 2 blok/SM
occupancyMaxPotentialBlockSize (vektor_topla): (140, 768)

harita: ızgara 3 x 2, iş parçacığı 1536, piksel 960, sınır dışı 576
PNG yazıldı: 0002_blok_boyutu.png, 0002_izgara_haritasi.png
tepe GPU belleği (CuPy havuzu, MB): 238.5
```

Çıktının okunuşu. Her bölümün doğrulama ölçütü (eşik) ayraç içindedir.

- **1. bölüm:** sürücünün bildirdiği sınırlar CUDA Programming Guide Tablo 33 ve 34'ün 12.x sütunuyla aynıdır: SM başına 1536 iş parçacığı, 48 warp, 24 blok, 65 536 yazmaç, 102 400 bayt (100 KB) paylaşımlı bellek. 70 SM × 1536 = 107 520 yerleşik iş parçacığı.
- **2. bölüm:** elle örnek A'nın tablosunun ilk 10 sütunu birebir çıktı. *i* = 10, 11 sınır denetiminde durdu; diziye yazılmadı (eşik: birebir eşitlik).
- **3. bölüm:** 3907 blok, 189 fazla iş parçacığı (elle örnek B). NumPy ile en büyük fark 0,0 (eşik: birebir eşitlik). Tek float32 toplama IEEE 754'te iki tarafta aynı yuvarlanır; bu yüzden tolerans gerekmez.
- **4. bölüm:** denetimsiz çekirdek dolgu bölgesine tam 189 = *B* − *r* = 256 − 67 kez yazdı. Denetimli sürüm 0 kez yazdı. Gerçek programda bu 189 yazma başka bir tensörün belleğine düşer.
- **5. bölüm:** 280 bloklu ızgara adımlı sürüm ve 1 blok × 32 iş parçacıklı sürüm, tek geçişli sürümle birebir aynıdır (eşik: `array_equal`). 8. maddedeki ispatın sayısal karşılığıdır.
- **6. bölüm:** ızgara (120, 68), elle örnek C ile aynı. Üç pikselin indisleri elle hesapla aynı; çıktılar: rint(1,3·77 − 20) = rint(80,1) = 80, rint(1,3·154 − 20) = rint(180,2) = 180, 1,3·212 − 20 = 255,6 → 256 → 255 (kırpma). **Beklenmeyen sonuç:** varsayılan derlemede 16 264 piksel NumPy'den farklı çıktı; yalnız girdi 35 ve 55'te. Neden: NVRTC `alfa * x + beta` ifadesini tek FMA (fused multiply-add) komutuna birleştirir. FMA çarpımı yuvarlamadan toplar; NumPy önce çarpımı float32'ye yuvarlar. Girdi 35'te: float32 1,3 = 1,29999995…; tam çarpım 45,4999983…. NumPy bunu 45,5'e yuvarlar, 45,5 − 20 = 25,5, yarımda çifte yuvarlama 26 verir. FMA 25,4999983… görür ve 25 verir. Fark 1 gri düzeyidir. `--fmad=false` ile fark 0'dır (eşik: birebir eşitlik). Kontrol: 256 değerden 2'si farklıysa beklenen piksel sayısı 2073600·2/256 = 16 200; ölçülen 16 264. Ders: GPU sonucu CPU referansıyla "birebir" karşılaştırılırken FMA hesaba katılır; ya FMA kapatılır ya da 1 birimlik tolerans tanınır.
- **7. bölüm:** 3907 blok toplamının float64 referansa en büyük farkı 4,8×10⁻⁶. Blok toplamları onlarca birim büyüklüğündedir (256 standart normalin toplamının standart sapması √(256) = 16); float32'nin göreli duyarlığı yaklaşık 6×10⁻⁸'dir; 50·6×10⁻⁸ = 3×10⁻⁶ mertebesinde hata beklenir (eşik: 10⁻⁴ altında). İki `__syncthreads()` noktasından biri silinirse sonuç yarışa bağlı olur.
- **8. bölüm:** warp içi ayrışma süresi dal yok durumunun 2,24 katı; warp başına dal 1,02 katı. Model öngörüsü: 2*t* ve *t*. Toplam iş üç desende aynıdır; fark yalnız iş parçacıklarının warplara dağılışındadır. Gürültü: bu çıktı GPU başka bir işle %92-95 meşgulken alındı. Altı koşuda oranlar 2,15-4,39 ve 1,02-1,74 arasında oynadı; boş GPU'daki önceki koşu 2,0 ve 0,99 verdi. Sıralama her koşuda aynı kaldı: warp içi ayrışma en yavaştır.
- **9. bölüm:** başlatma çağrısı 0,077 ms'de döndü; çekirdeğin bitmesi 26,8 ms sürdü (GPU meşgul; altı koşuda 23,7-50,8 ms). Saat başlatmadan hemen sonra durdurulsaydı süre yaklaşık 350 kat küçük ölçülürdü. Blok = 2048 başlatması `CUDA_ERROR_INVALID_VALUE` verdi; bu bir başlatma hatasıdır, hemen saptandı. Sonraki doğru başlatma çalıştı: başlatma hatası bağlamı bozmaz. (Yürütme hatasını, ör. geçersiz adrese yazmayı, betikte bilerek üretmedik; o hata ancak eşzamanlamada görünür.)
- **10. bölüm:** vektör toplama 12 yazmaç kullanır; *r*·32*w* terimi hiçbir blok boyutunda bağlamaz. Elle hesaplanan blok/SM değerleri altı satırda da sürücü API'siyle aynıdır; paylaşımlı bellek sınırlı durumda da (2 blok, doluluk 0,333). Hız (bu çıktı): *B* = 32'de 714 GB/s (doluluk 0,50); 64-512 arası 786-818 GB/s; 1024'te 750 GB/s (doluluk 0,67). Tarama altı kez koşturuldu; ortancalar sırayla 715 / 805 / 803 / 795 / 809 / 754 GB/s. Bellek sınırlı bu çekirdekte doluluk 0,5'ten 1'e çıkınca yaklaşık %13 kazanç var; tam doluluk bloklar (64-512) arasındaki fark ölçüm gürültüsü düzeyindedir. 1024'teki düşüş koşudan koşuya oynar: 512'ye göre beş koşuda %3-9, bir koşuda %60 (306,5 GB/s); boş GPU'daki önceki koşuda %2. Ortancada düşüş yaklaşık %7'dir. Tek koşudan 1024 için kesin sonuç çıkarılmaz. Not: makinede başka GPU işleri de çalışıyor; tek koşuya değil, birkaç koşunun ortancasına bak. Ölçülen değerin veri sayfası tepe bant genişliğine oranı Ders 8.1, Konu 3'ün konusudur.
- **`occupancyMaxPotentialBlockSize`** (140, 768) döndürdü: en yüksek doluluğu veren en büyük blok 768'dir (2·768 = 1536); en küçük ızgara 140 = 2·70 bloktur. API doluluğu en büyükler, hızı değil. Bizim tarama 64-512 arası farkın gürültü düzeyinde olduğunu gösterdi.

![Vektör toplamada blok boyutuna göre etkin bant genişliği: 32'de 714 GB/s, 64 ile 512 arasında 786-818 GB/s, 1024'te 750 GB/s](gorsel/k2-sek-04.png)

*Şekil 4. Blok boyutu taraması (kodun 10. bölümü, eksen sıfırdan başlar). 32'lik blokta SM başına 24 blok sınırı doluluğu 0,5'e indirir ve bant genişliği düşer. 1024'te ikinci blok SM'e sığmaz (doluluk 0,67).*

![40 x 24 görüntü üzerinde 16 x 16 bloklu 3 x 2 ızgara; her blok ayrı renkte, sağdaki 8 sütun ve alttaki 8 satır gri sınır dışı bölge](gorsel/k2-sek-05.png)

*Şekil 5. Küçük bir 2B ızgara: 40 × 24 görüntü, blok 16 × 16, ızgara 3 × 2. Her renk bir bloğun kapladığı piksellerdir. Gri bölge sınır dışıdır: 1536 iş parçacığından 576'sı `if (x < W && y < H)` koşulunda durur. Sağ sütundaki bloklar (2, ·) yalnız 8 sütun kaplar.*

### Ek: aynı çekirdek CUDA C++ ve `nvcc` ile

**Bu makinede çalıştırılmadı:** CUDA araç seti (`nvcc`) ve Nsight Compute (`ncu`) kurulu değil. Aşağıdaki dosya ve komutlar tam yazıldı; araç setli bir makinede çalışır. Bu makinedeki eşdeğeri yukarıdaki CuPy betiğidir (aynı çekirdek kaynağı, NVRTC derleyicisi).

```
// vektor_topla.cu — derle: nvcc -O3 -arch=sm_120 vektor_topla.cu -o vektor_topla
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>

// Her CUDA API çağrısının dönüş kodunu denetle; hata varsa dosya/satır ile çık.
#define CUDA_CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
    std::exit(1); } } while (0)

__device__ int kuresel_indis_1b() { return blockIdx.x * blockDim.x + threadIdx.x; }

__global__ void vektor_topla(const float* a, const float* b, float* c, int n) {
    int i = kuresel_indis_1b();
    if (i < n) c[i] = a[i] + b[i];               // sınır denetimi
}

int main() {
    const int n = 1000003;
    const size_t bayt = n * sizeof(float);
    std::vector<float> h_a(n), h_b(n), h_c(n);
    for (int i = 0; i < n; ++i) { h_a[i] = 0.5f * i; h_b[i] = 2.0f; }

    float *d_a, *d_b, *d_c;                       // cihaz işaretçileri
    CUDA_CHECK(cudaMalloc(&d_a, bayt));
    CUDA_CHECK(cudaMalloc(&d_b, bayt));
    CUDA_CHECK(cudaMalloc(&d_c, bayt));
    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), bayt, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), bayt, cudaMemcpyHostToDevice));

    const int B = 256;
    const int G = (n + B - 1) / B;                // tavan bölme: 3907
    vektor_topla<<<G, B>>>(d_a, d_b, d_c, n);    // eşzamansız: hemen döner
    CUDA_CHECK(cudaGetLastError());               // başlatma hatası (ör. B > 1024)
    CUDA_CHECK(cudaDeviceSynchronize());          // yürütme hatası burada görünür

    CUDA_CHECK(cudaMemcpy(h_c.data(), d_c, bayt, cudaMemcpyDeviceToHost));
    int hata = 0;
    for (int i = 0; i < n; ++i) hata += (h_c[i] != h_a[i] + h_b[i]);
    std::printf("G=%d B=%d hatali eleman=%d\n", G, B, hata);

    CUDA_CHECK(cudaFree(d_a)); CUDA_CHECK(cudaFree(d_b)); CUDA_CHECK(cudaFree(d_c));
    return 0;
}
```

Komutlar (bu makinede çalıştırılmadı):

```
nvcc -O3 -arch=sm_120 vektor_topla.cu -o vektor_topla      # sm_120: hesap yeteneği 12.0
nvcc -O3 -arch=sm_120 --resource-usage -c vektor_topla.cu  # yazmaç ve paylaşımlı bellek kullanımı
./vektor_topla
ncu --section Occupancy --section LaunchStats ./vektor_topla   # kuramsal ve ulaşılan doluluk
```

Satır satır: `CUDA_CHECK` makrosu her API dönüşünü denetler. `-arch=sm_120` kodu bu GPU'nun mimarisi için derler. `--resource-usage`, CuPy'deki `num_regs` ve `shared_size_bytes` değerlerini derleme anında basar. `ncu`'nun "Occupancy" bölümü kuramsal doluluğu (bizim formülümüz, taneciklerle) ve ölçülen ulaşılan doluluğu (achieved occupancy) verir. Bu makinede yerine sürücünün doluluk API'si kullanıldı (kodun 10. bölümü).

### Sık yapılan hatalar

**Hata 1: Sınır denetimini unutmak.** Belirti: *n* 256'nın katıyken her şey doğru; *n* = 1 000 003 olunca başka bir tensörün son elemanları bozulur ya da erişim hatası çıkar. Neden: son blokta *B* − *r* fazla iş parçacığı dizinin dışına yazar (kodun 4. bölümünde 189 yazma). Düzeltme: her çekirdekte `if (i < n)`; 2B'de iki koşul.

**Hata 2: Blok sayısını taban bölmeyle hesaplamak.** Belirti: dizinin son birkaç yüz elemanı hiç işlenmez, hata da vermez. Neden: `n / B` = 3906 blok, 3906·256 = 999 936 eleman kaplar; son 67 eleman eski değerinde kalır. Düzeltme: `(n + B - 1) / B`.

**Hata 3: Eşzamanlamadan süre ölçmek.** Belirti: çekirdek "0,02 ms" çıkar; giriş boyutu 10 katına çıksa da süre değişmez. Neden: başlatma eşzamansızdır; saat yalnız kuyruğa koymayı ölçer (kodun 9. bölümü). Düzeltme: CUDA olayları ya da ölçüm öncesi ve sonrası `cudaDeviceSynchronize()`.

**Hata 4: Koşul içinde \_\_syncthreads().** Belirti: çekirdek bazen kilitlenir, bazen yanlış sonuç verir; hata ayıklayıcıda kaybolur. Neden: bloktaki bütün iş parçacıkları çağrıya ulaşmalıdır. Düzeltme: bekleme noktasını `if`'in dışına al; koşulu yalnız işe uygula.

**Hata 5: 2B'de threadIdx.x'i satıra bağlamak.** Belirti: sonuç doğru ama çekirdek beklenenden birkaç kat yavaş. Neden: warp içindeki komşu iş parçacıkları bellekte *W* bayt arayla okur; erişim birleşmez (Ders 8.1, Konu 3). Düzeltme: *x* (sütun) = `threadIdx.x` eksenidir; *i* = *yW* + *x*.

**Hata 6: Bloklar arası sıra varsaymak.** Belirti: "blok 0 bitti, blok 1 onun sonucunu okur" mantığı küçük girdide çalışır, büyük girdide bozulur. Neden: bloklar herhangi bir sırada ve aynı anda çalışabilir (§1.2.2.1). Düzeltme: bloklar arası bağımlılığı ikinci çekirdek başlatmasıyla ya da atomik işlemle kur.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** *n* = 5000, *B* = 128. Kaç blok başlatılır ve kaç iş parçacığı sınır denetiminde durur?

a) 39 blok; 0 iş parçacığı durur

b) 40 blok; 8 iş parçacığı durur

c) 40 blok; 120 iş parçacığı durur

d) 41 blok; 248 iş parçacığı durur

**Soru 2.** 2B çekirdek, blok (32, 8), görüntü *W* = 640. Piksel (*x*, *y*) = (100, 20) hangi blokta ve hangi iş parçacığındadır?

a) blockIdx = (2, 3), threadIdx = (4, 4)

b) blockIdx = (3, 2), threadIdx = (4, 4)

c) blockIdx = (3, 2), threadIdx = (4, 20)

d) blockIdx = (12, 0), threadIdx = (4, 20)

**Soru 3.** Hesap yeteneği 12.0, paylaşımlı bellek yok, yazmaç sınırı bağlamıyor. *B* = 768 için doluluk kaçtır?

a) 0,50 (bir blok sığar)

b) 0,67 (1024'teki gibi)

c) 0,75 (blok sınırı)

d) 1,00 (iki blok tam sığar)

**Soru 4.** Bir çekirdekte `if (threadIdx.x % 2 == 0) A(); else B();` var; A ve B aynı süreyi alır. Koşul `(threadIdx.x / 32) % 2 == 0` yapılırsa ne beklenir?

a) Süre yaklaşık yarıya iner, çünkü her warp tek yol izler

b) Süre değişmez, çünkü toplam iş aynıdır

c) Süre iki katına çıkar, çünkü bloklar ayrışır

d) Sonuç yanlış olur, çünkü warp bölünemez

**Soru 5.** Bir çekirdek geçersiz adrese yazıyor. Hata ilk nerede görünür?

a) Çekirdek başlatma satırında, Python istisnası olarak

b) Hiçbir yerde; CUDA yürütme hatası raporlamaz

c) Sonraki eşzamanlayıcı çağrıda (`cudaDeviceSynchronize`, `cudaMemcpy`)

d) Yalnız `cudaFree` çağrıldığında

### Kendin yap

1. **RGB'ye genişlet.** Parlaklık çekirdeğini *H*×*W*×3 uint8 görüntüye uyarla: her iş parçacığı bir pikselin üç kanalını işlesin. İndis formülünü yaz ve NumPy ile birebir karşılaştır. **Cevap:** HWC düzeninde piksel (*x*, *y*), kanal *k* adresi *i* = (*yW* + *x*)·3 + *k*'dir. Çekirdek gövdesi: `int p = (y * W + x) * 3; for (int k = 0; k < 3; ++k) { float v = alfa * girdi[p + k] + beta; cikti[p + k] = (unsigned char)fminf(fmaxf(rintf(v), 0.f), 255.f); }`. Izgara aynı kalır: (⌈*W*/16⌉, ⌈*H*/16⌉). Sınır denetimi aynı iki koşul. NumPy referansı: `np.clip(np.rint(alfa * img.astype(np.float32) + beta), 0, 255).astype(np.uint8)`. FMA farkını önlemek için `--fmad=false` ile derle.
2. **Doluluğu elle hesapla.** Bir çekirdek iş parçacığı başına 40 yazmaç ve blok başına 12 KB (12 288 bayt) statik paylaşımlı bellek kullanıyor. CC 12.0'da *B* = 128 ve *B* = 256 için `b_SM` ve doluluğu bul (ayırma taneciklerini yok say). Hangi kaynak bağlıyor? **Cevap:** *B* = 128, *w* = 4: iş parçacığı ⌊1536/128⌋ = 12; blok 24; yazmaç ⌊65536/(40·128)⌋ = ⌊12,8⌋ = 12; paylaşımlı bellek ⌊102400/(12288 + 1024)⌋ = ⌊7,69⌋ = 7. `b_SM = 7`, warp 28, doluluk 28/48 ≈ 0,58; paylaşımlı bellek bağlıyor. *B* = 256, *w* = 8: iş parçacığı 6; yazmaç ⌊65536/10240⌋ = 6; paylaşımlı bellek 7. `b_SM = 6`, warp 48, doluluk 1,00. Blok başına paylaşımlı bellek sabitse büyük blok onu daha çok iş parçacığına böler. Kodun `doluluk_elle` fonksiyonu ve `occupancyMaxActiveBlocksPerMultiprocessor` ile kontrol et.
3. **Izgara adımlı blok toplamı.** Bölüm 7'deki `blok_toplam` çekirdeğini ızgara adımlı yap: ızgara 4·70 blokla sabit kalsın, her iş parçacığı önce kendi elemanlarını yazmaçta toplasın, sonra paylaşımlı bellekte indirgesin. Sonucu float64 toplamla karşılaştır. Medium yazısı fikri: "Bir CUDA çekirdeğinde iş parçacığı nasıl kendini bulur? Üç formül, üç hata". Şekil fikirleri: Şekil 1 gibi hiyerarşi, Şekil 2 gibi 2B ızgara, ayrışma zaman çizelgesi. **Cevap:** Gövde: `float yerel = 0.f; for (int i = blockIdx.x*blockDim.x + threadIdx.x; i < n; i += blockDim.x*gridDim.x) yerel += a[i]; s[threadIdx.x] = yerel; __syncthreads();` ve sonra aynı ağaç döngüsü. Çıktı 280 blok toplamıdır; ana makinede (ya da ikinci bir çekirdekle) toplanır. Doğruluk ölçütü: float32 toplamanın yuvarlama hatası *n* ile büyür; göreli hatayı 10⁻⁶ mertebesinde bekle, birebir eşitlik bekleme. Toplama sırası değiştiği için sonuç Bölüm 7'dekinden son basamaklarda farklı olabilir.

## Konu 3: CUDA bellek hiyerarşisi ve birleştirilmiş erişim

### Önce hatırla

Önceki iki dersten üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 8.1, Konu 1).** float32 eleman bazlı toplama *c*ᵢ = *a*ᵢ + *b*ᵢ işleminin aritmetik yoğunluğu kaçtır? Roofline'da nereye düşer?

**Soru 2 (Ders 8.1, Konu 2).** 2B ızgarada `x = blockIdx.x*blockDim.x + threadIdx.x`, `y = blockIdx.y*blockDim.y + threadIdx.y`. Satır öncelikli (row-major) *H*×*W* dizide (*y*, *x*) elemanının doğrusal indisi nedir? Ardışık `threadIdx.x` değerleri bellekte nasıl yerleşir?

**Soru 3 (Ders 8.1, Konu 2).** `__syncthreads()` ne yapar? Yalnız bazı iş parçacıklarının girdiği bir `if` dalında çağrılırsa ne olur?

### Neden gerekli

Ders 8.1, Konu 1'deki roofline şunu gösterdi: ön işleme, normalizasyon, aktivasyon, transpoz ve kopya gibi işlemlerin çoğu bellek sınırlıdır. Bu işlemlerde FLOP sayısı önemsizdir. Süreyi taşınan bayt ve taşıma biçimi belirler.

Aynı veriyi taşıyan iki çekirdek çok farklı sürede bitebilir. Bu makinede 8192×8192 float32 matrisin transpozu, saf sürümde 1,271 ms, paylaşımlı bellekli karo sürümde 0,738 ms sürdü. İki çekirdek aynı 512 MiB'yi okuyup yazar. Fark yalnız adreslerin warp içindeki dizilişidir. Adımlı okumada fark daha büyüktür: her 8. elemanı okumak, ardışık okumanın 4,5 katı yavaştır.

Görüntü işleme mühendisi bunu her gün yaşar: NHWC ile NCHW arasında dönüşüm bir transpozdur. Kanal ortalamasını çıkarmak adımlı okumaya dönebilir. Özel bir CUDA işlemi yazınca hız farkı çoğunlukla bellek deseninden gelir. Bu ders, deseni kâğıtta hesaplamayı ve ölçümle doğrulamayı öğretir.

### Sezgi

GPU belleği katmanlıdır. Üstte küçük ve hızlı alanlar, altta büyük ve yavaş alanlar vardır. Her iş parçacığının kendi yazmaçları (register) vardır. Her SM'in (Ders 8.1, Konu 1) içinde paylaşımlı bellek (shared memory) ve L1 önbellek vardır; ikisi aynı fiziksel yapıyı paylaşır. Bütün SM'ler tek bir L2 önbelleği paylaşır. En altta DRAM (cihaz belleği) vardır; küresel (global), yerel (local) ve sabit (constant) bellek fiziksel olarak oradadır.

![GPU bellek hiyerarşisi](gorsel/k3-sek-01.png)

*Şekil 1. RTX 5070 Ti'nin bellek katmanları ve bu makinede ölçülen bağımlı okuma gecikmeleri (SM saat döngüsü). Kapasiteler cihaz özelliklerinden okundu. Sabit bellek DRAM'dedir; SM içinde ayrı bir sabit önbellek üzerinden okunur.*

İkinci fikir: DRAM'den tek tek bayt gelmez. Bellek, 32 baytlık hizalı parçalar hâlinde taşınır; bunlara sektör (sector) denir. Bir warp'ın 32 iş parçacığı aynı anda bir okuma komutu verir. Donanım bu 32 adresi toplar ve dokunulan farklı sektörleri getirir. Adresler ardışıksa 32 × 4 bayt = 128 bayt, tam 4 sektördür: hiç bayt boşa gitmez. Buna birleştirilmiş erişim (coalesced access) denir. Adresler aralıklıysa her sektörden yalnız birkaç bayt kullanılır; kalan baytlar boşuna taşınır.

![Adıma göre warp başına sektör](gorsel/k3-sek-02.png)

*Şekil 2. Bir warp'ın float32 okuması, adım *s* için. Her kutu 32 baytlık bir sektördür; ilk 32 sektör gösterildi. Mavi: sektörün tamamı kullanılır. Turuncu: sektör taşınır ama kısmen kullanılır (adım 2'de 32 baytın 16'sı, adım 8'de 4'ü). Adım 8'de warp 32 sektör getirir, verim 1/8'e düşer.*

Üçüncü fikir: paylaşımlı bellek hızlıdır ama 32 bankaya (bank) bölünmüştür. Bir warp'ın iki iş parçacığı aynı bankadaki iki farklı kelimeye erişirse istekler sıraya girer. Buna banka çatışması (bank conflict) denir. Bir sütunu okumak, satır uzunluğu 32 kelime olan bir dizide bütün iş parçacıklarını aynı bankaya gönderir. Diziye bir sütun dolgu (padding) eklemek bu çakışmayı kaldırır.

### Matematik: adım adım

#### 1. Bellek alanları: kapsam, ömür, konum

CUDA Programming Guide (v13.5) §2.3.3, Tablo 1 bellek alanlarını şöyle verir. Son iki sütun bu makinede ölçüldü (kodun 1. ve 3. bölümü).

![Tablo](gorsel/k3-tab-01.png)

Tablodaki üç noktayı ayrıca açalım.

- **L1 ve paylaşımlı bellek aynı yapıdır.** Programming Guide §3.2.6: SM üzerindeki L1 ve paylaşımlı bellek "birleşik veri önbelleği" (unified data cache) denen aynı fiziksel kaynağı kullanır. Paylaşımlı belleğe ayrılan pay çekirdek başına ayarlanır (`cudaFuncAttributePreferredSharedMemoryCarveout`; sürücü bunu öneri olarak alır). 48 KiB'nin üstünde paylaşımlı bellek isteyen çekirdek dinamik paylaşımlı bellek kullanmalı ve `cudaFuncAttributeMaxDynamicSharedMemorySize` ile izin almalıdır. Bu yüzden cihaz özelliği 48 KiB (varsayılan) ve 99 KiB (izinle) diye iki sayı verir.
- **Yerel bellek "yerel" değildir.** §2.3.3.4: yerel belleğin fiziksel yeri küresel bellek alanıdır. Derleyici bir değişkeni iki durumda oraya koyar: indisi derleme anında bilinmeyen diziler ve yazmaç taşması (register spilling). Best Practices Guide §10.2.4 de aynı şeyi söyler: yerel bellek yonga dışıdır; erişim bedeli küresel bellekle aynı sınıftadır. Ad, hızı değil kapsamı anlatır.
- **Sabit bellek küçüktür.** §2.3.3.5: genellikle cihaz başına 64 KiB. Bu makinede `totalConstMem` da 64 KiB verdi. `__constant__` ile her fonksiyonun dışında bildirilir; ana makineden `cudaMemcpyToSymbol` ile doldurulur.

**Gecikme sırası.** Ölçüm: yazmaç 4,44 < paylaşımlı 34,0 < L1 44,1 < L2 365,0 < DRAM 854,4 döngü. Best Practices Guide §10.2 aynı sırayı verir: küresel, yerel ve doku belleği en yüksek gecikmeye sahiptir; ardından sabit bellek, paylaşımlı bellek ve yazmaç dosyası gelir. DRAM okuması bir FMA'nın yaklaşık 192 katı sürer. GPU bu gecikmeyi çok sayıda warp arasında geçiş yaparak gizler (doluluk, Ders 8.1, Konu 1).

**Bant genişliği sırası.** Paylaşımlı bellek için kuramsal üst sınır: Programming Guide §2.3.4.2'ye göre 32 banka vardır ve her banka saat başına 32 bit (4 bayt) verir. SM başına saat başına 32·4 = 128 bayt. 70 SM ve 2,482 GHz en yüksek saatle:

![Formül: B_{\text{paylaşımlı}} \le 128\ \text{B} \cdot 70 \cdot 2{,}482\times10^{9}\ \text{s}^{-1} \approx 22{,}2\ \text{TB/s}](gorsel/k3-form-01.png)

Bu, gerçek saat hızı daha düşükse daha küçüktür; ölçülmüş değil, hesaplanmış üst sınırdır. L2'ye sığan kopyada ölçülen hız 2082,1 GB/s oldu (toplam 32 MiB). DRAM'e giden ölçümler bu çalıştırmada şunu verdi: 256 MiB kopya 771,3 GB/s, 1 GiB kopya 672,2 GB/s, 5. bölümün 128 MiB'lik adım 1 okuması 818,2 GB/s, 6. bölümün 512 MiB'lik kopyası 774,0 GB/s. Fark canlı yükün gürültüsüdür ve aynı boyut çalıştırmadan çalıştırmaya oynar (1 GiB kopya başka bir çalıştırmada 608,3 GB/s verdi). DRAM'e giden kopya hızı bu makinede yaklaşık 610-820 GB/s arasındadır. L1 ayrı bir sayı almaz: L1 ve paylaşımlı bellek aynı fiziksel yapıdır (yukarıdaki ilk madde), bu yüzden bant genişlikleri de aynı sınıftadır. Sıra: yazmaç > paylaşımlı = L1 > L2 > DRAM.

> **Sonuç: hiyerarşi.** Yukarı çıktıkça kapasite küçülür, hız artar. Yazmaç ve paylaşımlı bellek SM içindedir ve programcı yönetir. L1 ve L2'yi donanım yönetir. Küresel, yerel ve sabit bellek DRAM'dedir.

#### 2. Kuramsal ve etkin bant genişliği

Best Practices Guide §9.2.1 kuramsal bant genişliğini veri sayfası değerlerinden hesaplar: bellek saati (Hz) × arayüz genişliği (bayt) × 2 (çift veri hızı) / 10⁹. Bu GPU'nun sürücüsü `memoryClockRate` = 14 001 000 kHz ve `memoryBusWidth` = 256 bit bildirir. NVIDIA ürün sayfası da 256 bit GDDR7 arayüz verir.

![Türetme kartı: 2. Kuramsal ve etkin bant genişliği](gorsel/k3-tur-01.png)

*Türetme kartı: Kuramsal ve etkin bant genişliği (adımlar numaralı).*

Not: ürün sayfası bant genişliğini ayrıca yazmıyor. 896,06 GB/s burada sürücünün bildirdiği bellek saatinden §9.2.1 formülüyle hesaplanmış sayıdır; veri sayfası değeri olarak değil, hesap olarak okunmalıdır.

§9.2.2 etkin bant genişliğini tanımlar:

![Formül: B_{\text{etkin}} = \frac{(B_r + B_w)/10^{9}}{t}](gorsel/k3-form-02.png)

*B*ᵣ okunan, `B_w` yazılan bayt, *t* saniye. Kural: *B*ᵣ ve `B_w` programın *gerekli* baytlarıdır, donanımın taşıdığı bayt değil. Böylece boşa taşınan bayt etkin hızı düşürür ve görünür olur. Kılavuz, iki hesapta aynı böleni (10⁹ ya da 1024³) kullanmayı da ister.

**Oran.** *ρ* = *B*ₑₜₖᵢₙ/*B*ₜₑₚₑ. Bu makinede 1 GiB kopya: *ρ* = 672,2/896,06 = 0,750. Saf kopya bile tepeye ulaşmaz; DRAM yenileme, okuma-yazma yön değişimi ve denetleyici yükü payı alır. Kopya hızı da çalıştırmaya göre oynar (§1). Bu yüzden bir çekirdeği, aynı çalıştırmada aynı boyutla ölçülen kopyayla karşılaştır, 896 ile değil. 6. bölümde transpozların başvurusu, aynı *n* = 8192 matrisle ölçülen kopyadır (774,0 GB/s).

**Dikkat: L2'ye sığan ölçüm.** Kodun 4. bölümünde toplam 32 MiB'lik kopya 2082,1 GB/s verdi: tepe değerin 2,32 katı. Bu bir hata değildir. 16 MiB okuma ve 16 MiB yazma 48 MiB L2'ye sığar; tekrarlanan çağrılar DRAM'e gitmez. DRAM bant genişliğini ölçerken çalışma kümesini L2'nin birkaç katı seç.

#### 3. Birleştirilmiş erişim: sektör sayısının türetmesi

Best Practices Guide §10.2.1: bir warp'ın küresel bellek okuma ve yazmaları mümkün olan en az işleme birleştirilir. Hesaplama yeteneği 6.0 ve üstünde işlem sayısı, warp'ın bütün iş parçacıklarına hizmet etmek için gereken 32 baytlık işlem sayısıdır. Programming Guide §2.3.4.1 aynı şeyi söyler: küresel bellek 32 baytlık işlemlerle okunur. Nsight Compute kılavuzu bu 32 baytlık hizalı parçaya *sektör* der; bir önbellek satırı 4 sektördür (128 B).

**Kurulum.** Warp'ta *t* = 0, 1, …, 31. İş parçacığı *t*, *e* baytlık elemanı okur. Adres *a*ₜ = *a*₀ + *e* *s* *t*; *s* adım (eleman cinsinden). Sektör numarası ⌊*a*ₜ/32⌋. İstek başına sektör sayısı *k*(*s*) = farklı sektör numaralarının sayısı.

**Önerme.** *e* = 4 (float32) ve *a*₀ 32'ye hizalı ise *k*(*s*) = 4 min(*s*, 8).

![Türetme kartı: 3. Birleştirilmiş erişim: sektör sayısının türetmesi](gorsel/k3-tur-02.png)

*Türetme kartı: Birleştirilmiş erişim: sektör sayısının türetmesi (adımlar numaralı).*

**Verim.** Warp 128 yararlı bayt ister; donanım 32 *k*(*s*) bayt taşır. Verim:

![Formül: \eta(s) = \frac{128}{32 \cdot 4\min(s,8)} = \frac{1}{\min(s,8)}](gorsel/k3-form-03.png)

Best Practices Guide §10.2.1.4 adım 2 için %50 yükleme/saklama verimi verir; formül *η*(2) = 1/2 ile uyuşur.

**Hizasız başlangıç.** *a*₀ = 4 (bir eleman kayma) ve *s* = 1: adresler 4 ile 131 arasıdır. Sektörler 0, 1, 2, 3, 4: *k* = 5, *η* = 128/160 = 0,8. Ama komşu warp, sınırdaki sektörün kalanını ister. O sektör L2'de zaten vardır; DRAM'e ikinci kez gidilmez. Bu yüzden kayma ölçümde neredeyse hiç fark yaratmaz (kodun 5. bölümü: kayma 0, 1, 8 için 821,1, 818,4, 814,5 GB/s).

**Süre modeli.** Çekirdek cikti[*i*] = girdi[*i* *s*] olsun; *n* eleman. Varsayım: süre DRAM'den taşınan baytla orantılıdır ve okunan sektörler L2'de tekrar kullanılmaz (*s* ≥ 1 için warp'lar farklı bölgelere dokunur). Eleman başına taşınan bayt: okuma 32 *k*(*s*)/32 = 4 min(*s*, 8), yazma 4. Gerekli bayt 8. Öyleyse

![Formül: \frac{B_{\text{etkin}}(s)}{B_{\text{etkin}}(1)} = \frac{8}{4\min(s,8)+4} \cdot \frac{4+4}{8} = \frac{2}{\min(s,8)+1}](gorsel/k3-form-04.png)

*s* = 2: 2/3 ≈ 0,667. *s* = 4: 0,4. *s* ≥ 8: 2/9 ≈ 0,222. Ölçüm (kodun 5. bölümü, Şekil 6) bu eğriyi 0,96 ile 1,02 oranları arasında izler. *s* ≥ 8 için hız sabitlenir: her eleman bir sektör ister ve artık daha kötüsü yoktur.

> **Sonuç: birleştirme.** float32 ve hizalı başlangıçta istek başına sektör *k*(*s*) = 4 min(*s*, 8), verim 1/min(*s*, 8). Warp'ın ardışık iş parçacıkları ardışık adreslere erişmelidir.

#### 4. Matris transpozu ve banka çatışması

**Saf sürüm.** *B* = *A*ᵀ, *n*×*n*, satır öncelikli. İş parçacığı (*x*, *y*) şunu yapar: `b[x*n + y] = a[y*n + x]`. Warp içinde *x* ardışık, *y* sabittir (blok 32×8; bir warp bir satırdır). Okuma adresi 4(*yn* + *x*): adım 1, *k* = 4. Yazma adresi 4(*xn* + *y*): adım *n*. *n* = 8192 için *n* ≥ 8; 3. bölüme göre *k* = 32. Programming Guide §2.3.4.1.1 aynısını söyler: *a*'nın okuması tam birleştirilmiştir, *c*'nin yazması değildir.

**Karo sürüm.** Blok 32×32'lik bir karoyu paylaşımlı belleğe *satır satır* okur (birleştirilmiş). `__syncthreads()` ile bekler. Sonra karonun *sütununu* okuyup hedefe satır satır yazar (birleştirilmiş). Küresel bellekte iki yön de ardışık olur. Transpoz paylaşımlı bellekte yapılır.

![Paylaşımlı bellekte sütun okuma ve dolgu](gorsel/k3-sek-03.png)

*Şekil 3. Paylaşımlı bellekte sütun okuma. Yatay eksen 32 banka, satırlar warp'ın ilk 8 iş parçacığı. Üstte `karo[32][32]`: iş parçacığı *t*, 32*t* kelimesini okur; hepsi banka 0'dadır ve sıraya girer. Altta `karo[32][33]`: 33*t* kelimesi *t* bankasındadır; her iş parçacığı ayrı bankaya gider.*

**Banka eşlemesi.** Programming Guide §2.3.4.2: paylaşımlı bellek 32 bankadır; ardışık 32 bitlik kelimeler ardışık bankalara düşer. Yani *w* numaralı kelimenin bankası `w mod 32`'dir. Aynı bankadaki farklı kelimelere erişim sıraya girer (§2.3.4.2.2; Best Practices §10.2.3.1). Aynı kelimeye erişim ise yayındır (broadcast) ve çatışma sayılmaz.

**Önerme.** `float karo[32][d]` dizisinin bir sütununu (sabit *c*) 32 iş parçacığı okursa çatışma derecesi (en kalabalık bankadaki farklı kelime sayısı) `g = gcd(d, 32)`'dir.

![Türetme kartı: 4. Matris transpozu ve banka çatışması](gorsel/k3-tur-03.png)

*Türetme kartı: Matris transpozu ve banka çatışması (adımlar numaralı).*

Karo sürümün ilk yarısı `karo[ty+j][tx]` yazar: warp içinde *tx* değişir, kelime *w* = *d*(*ty* + *j*) + *tx*, bankalar ardışıktır, çatışma yok. Çatışma yalnız ikinci yarıdaki sütun okumasındadır. Best Practices §10.2.3 (*C* = *AA*ᵀ örneği) aynı çareyi verir: diziye bir sütun eklemek çatışmayı tamamen kaldırır.

**Ölçüm (kodun 6. bölümü, *n* = 8192).** Kopya üst sınırı 774,0 GB/s. Saf transpoz 422,5 GB/s. Karo dolgusuz 712,1 GB/s. Karo +1 dolgu 727,4 GB/s (*ρ* = 0,812). Dolgunun kazancı küçüktür (%2,1). Neden: çekirdek DRAM sınırlıdır; 32 yollu çatışma paylaşımlı bellek isteğini 32 kat uzatır ama paylaşımlı bellek DRAM'den çok hızlı olduğundan bu gecikme büyük ölçüde gizlenir. Çatışma, paylaşımlı belleğin darboğaz olduğu çekirdeklerde (karo matris çarpımı gibi) çok daha pahalıdır.

> **Sonuç: transpoz.** Saf transpozun yazması istek başına 32 sektördür. Karo sürüm iki yönü de 4 sektöre indirir. Sütun okumasında dolgu *d* = 33 çatışma derecesini `gcd(d,32)` formülüyle 32'den 1'e düşürür.

#### 5. Karo matris çarpımı: küresel okuma sayısı

*C* = *AB*, üçü de *n*×*n*. Saf çekirdekte iş parçacığı (*i*, *j*) şunu hesaplar: *C*ᵢⱼ = Σₖ₌₀ⁿ⁻¹ *A*ᵢₖ*B*ₖⱼ.

**Saf sürümün okuma sayısı.** Her iş parçacığı *n* eleman *A*'dan, *n* eleman *B*'den okur: 2*n*. İş parçacığı sayısı *n*². Toplam `R_saf = 2n^3`. Her *A*ᵢₖ elemanı *n* kez (satırdaki her *j* için) okunur; her *B*ₖⱼ de *n* kez.

![Karo matris çarpımında şeritler ve karolar](gorsel/k3-sek-04.png)

*Şekil 4. Karo matris çarpımı, *n*/*T* = 4. Yeşil blok *C*'nin *T*×*T*'lik parçasıdır ve tek bir CUDA bloğu tarafından hesaplanır. Blok, *A*'nın mavi satır şeridini ve *B*'nin mavi sütun şeridini *n*/*T* aşamada gezer. Turuncu karolar *p* = 1 aşamasında paylaşımlı belleğe yüklenen iki karodur.*

**Karo sürüm.** Blok *T*×*T* iş parçacığıdır ve *C*'nin bir *T*×*T* parçasını hesaplar. *k* toplamı *n*/*T* aşamaya bölünür (varsayım: *T* *n*'yi böler). Aşama *p*'de:

![Türetme kartı: 5. Karo matris çarpımı: küresel okuma sayısı](gorsel/k3-tur-04.png)

*Türetme kartı: Karo matris çarpımı: küresel okuma sayısı (adımlar numaralı).*

**Önerme.** Karo sürümün küresel okuma sayısı *R*ₖₐᵣₒ = 2*n*³/*T*'dir.

![Türetme kartı: 5. Karo matris çarpımı: küresel okuma sayısı](gorsel/k3-tur-05.png)

*Türetme kartı: Karo matris çarpımı: küresel okuma sayısı (adımlar numaralı).*

Best Practices Guide §10.2.3'ün matris çarpımı örneği aynı fikri anlatır: paylaşımlı bellek, karodaki her elemanı küresel bellekten yalnız bir kez ve birleştirilmiş biçimde okumayı sağlar. Kodun 7. bölümü *n* = 64 için her küresel okumayı atomik sayaçla saydı: saf 524 288 = 2·64³, *T* = 16 için 32 768, *T* = 32 için 16 384. Üçü de formüle birebir eşit.

**Karo boyutunun sınırları.**

- İş parçacığı sayısı: *T*² ≤ 1024 (blok başına en çok 1024 iş parçacığı). *T* ≤ 32.
- Paylaşımlı bellek: blok başına 2*T*²·4 bayt. *T* = 16: 2 KiB. *T* = 32: 8 KiB. İkisi de 48 KiB sınırının çok altındadır.
- Doluluk: SM başına en çok 1536 iş parçacığı. *T* = 32'de blok 1024 iş parçacığıdır; SM'e yalnız 1 blok sığar: doluluk 1024/1536 = 0,667. *T* = 16'da blok 256 iş parçacığıdır; 6 blok sığar: doluluk 1. Sürücü API'si (`occupancyMaxActiveBlocksPerMultiprocessor`) de 1 ve 6 blok verdi.

**Aritmetik yoğunlukla bağ (Ders 8.1, Konu 1).** FLOP sayısı 2*n*³. Küresel bellekten *istenen* bayt 4·2*n*³/*T*. İstenen bayta göre yoğunluk *I* = 2*n*³/(8*n*³/*T*) = *T*/4 FLOP/bayt. *T* = 16: *I* = 4; *T* = 32: *I* = 8. Bütün istekler DRAM'e gitseydi tavan *I*·*B*ₜₑₚₑ olurdu: *T* = 16 için 4·896 = 3584 GFLOP/s. Ölçülen 4134 GFLOP/s bu tavanı aşar. Açıklama: *n* = 2048'de *A* ve *B* 16'şar MiB'dir ve 48 MiB L2'ye sığar; isteklerin çoğu L2'den döner. Saf sürümde istenen trafik 12336 GB/s'dir (DRAM'in 15 katından fazla). Saf çekirdek 16×16 blokla başlatılır; bu yüzden bir warp iki satırı (*ty* = 0, 1) ve 16 sütunu kapsar. Her *k* adımında warp *A*'dan yalnız 2 farklı adres okur (her satırın 16 iş parçacığı aynı *A*ᵢₖ'yı alır: yayın). *B*'den 16 ardışık float okur: 64 bayt, 2 sektör. L1 tekrar eden okumaların çoğunu karşılar. Bu yüzden saf ile karo arasındaki fark burada yalnız 1,34 kattır. cuBLAS (`cupy.matmul`) 30944 GFLOP/s verir. Bu derste yazılan karo çekirdekte her iş parçacığı tek bir *C* elemanı hesaplar ve her çarp-topla için iki paylaşımlı bellek okuması yapar. Daha hızlı çekirdekler her iş parçacığına birden çok çıktı verir (yazmaç karolama); böylece okunan her değer yazmaçta birden çok kez kullanılır. Bu teknik bu dersin kapsamı dışındadır.

> **Sonuç: karo çarpım.** Küresel okuma 2*n*³ → 2*n*³/*T*. İki `__syncthreads()` zorunludur: biri karo dolunca, biri karo ezilmeden önce. Büyük *T* okumayı azaltır ama doluluğu düşürebilir: bu makinede *T* = 16 (4,156 ms), *T* = 32'den (5,083 ms) hızlı çıktı. Fark çalıştırmaya göre oynar (başka bir çalıştırmada 4,185 ve 4,427 ms: 1,06 kat).

#### 6. Sabit bellek ve salt okunur önbellek

Best Practices Guide §10.2.6: bir warp'ın bütün iş parçacıkları aynı sabit bellek adresini okursa erişim yazmaç kadar hızlı olabilir. Farklı adresler sıraya girer; bedel, warp'taki farklı adres sayısıyla doğrusal artar. Model: *u* farklı adres için süre ≈ *u*·*t*₁.

- **Doğru kullanım.** Evrişim katsayıları: aşama *j*'de bütün iş parçacıkları aynı *k*ⱼ'yi okur (yayın). Kodun 8. bölümünde 65 katsayılı 1B evrişim, *n* = 2²⁴: sabit bellek 0,371 ms, küresel işaretçi 0,694 ms (1,87 kat fark).
- **Yanlış kullanım.** Her iş parçacığı farklı indisle okursa (*u* = 32): sabit bellek 52,784 ms, aynı iş küresel bellekle 1,358 ms. Oran 38,9. Model *u* = 32 kat öngörür: tek adresli sabit okuma 1,358 ms sürdü ve iki yol orada eşittir. Ölçülen oran aynı büyüklük sınıfındadır; çalıştırmadan çalıştırmaya değişir (bu dersin denemelerinde 32 ile 39 arası). 32'nin üstündeki pay, sıraya giren isteklerin ek gecikmesinden ve canlı yükten gelir; bu ölçüm ikisini ayıramaz.
- **Salt okunur önbellek.** Programming Guide §5.4.1.4: `const` ve `__restrict__` ile işaretlenmiş çekirdek işaretçisi erişimleri salt okunur önbellek yüklemesi olarak derlenebilir; bu, PTX `ld.global.nc` ya da `__ldg()` ile aynı yoldur. `__restrict__` derleyiciye "bu işaretçiler örtüşmez" sözünü verir; söz yanlışsa sonuç tanımsızdır. Bu ölçümde `__ldg` (0,694 ms) düz işaretçiden (0,694 ms) hızlı çıkmadı: bu GPU'da küresel okumalar zaten L1'de önbelleklenir (cihaz özelliği `globalL1CacheSupported = 1`). Kazanç, derleyicinin örtüşme yüzünden okumaları yeniden sıralayamadığı çekirdeklerde ortaya çıkar.

> **Sonuç: sabit bellek.** Warp'ın hep aynı adresi okuduğu küçük, değişmeyen veri (katsayı, parametre) için `__constant__`. İş parçacığına göre değişen tablo için küresel bellek ya da paylaşımlı bellek.

#### 7. Nsight Compute ile tek çekirdeği ölçmek

Nsight Compute (`ncu`) çekirdeği donanım sayaçlarıyla ölçer. Bu makinede `ncu` kurulu değil (kodun 9. bölümü: `shutil.which("ncu")` → `None`). Aşağıdaki komutlar **bu makinede çalıştırılmadı**. Seçenekler Nsight Compute CLI belgesinden alındı: `--kernel-name` (`-k`) çekirdek adını eşler, `--launch-count` (`-c`) ölçülen başlatma sayısını sınırlar, `--section` bölüm ekler, `--metrics` metrik listesi alır, `-o` rapor dosyası yazar, `--set full` bütün bölümleri toplar.

```
# 1) Üç bölüm: Speed Of Light, bellek tabloları, doluluk (bu makinede çalıştırılmadı)
ncu --kernel-name transpoz_saf --launch-count 1 ^
    --section SpeedOfLight --section MemoryWorkloadAnalysis_Tables --section Occupancy ^
    -o transpoz_saf asama-8\.venv-gpu\Scripts\python.exe asama-8\kod\0003_bellek_hiyerarsisi.py

# 2) Sektör ve istek sayaçları (bu makinede çalıştırılmadı; metrik adlarını
#    kendi sürümünde "ncu --query-metrics" ile denetle)
ncu -k transpoz_saf -c 1 --metrics ^
l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum,^
l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum,l1tex__t_requests_pipe_lsu_mem_global_op_st.sum,^
l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum ^
    -o transpoz_sektor asama-8\.venv-gpu\Scripts\python.exe asama-8\kod\0003_bellek_hiyerarsisi.py

# 3) Rapor dosyasını aç, ham metrikleri CSV olarak yaz (bu makinede çalıştırılmadı)
ncu --import transpoz_sektor.ncu-rep --page raw --csv --print-units base > transpoz_sektor.csv
```

NVRTC ile derlenen `extern "C"` çekirdekler kaynaktaki adlarıyla görünür; `-k` bu adla eşleşir.

**Rapordan sektör sayısını okumak.** `-o` raporu `transpoz_sektor.ncu-rep` dosyasına yazar. `--import` bu dosyayı yeniden açar; GPU gerekmez. `--page raw` toplanan bütün metrikleri verir; `--csv` bunları virgülle ayrılmış tablo yapar. `--print-units base` sayıları birim öneki olmadan (ör. "8,39 M" yerine 8388608) basar. Tabloda her satır bir çekirdek başlatmasıdır; her metrik bir sütundur. Adımlar:

![Türetme kartı: 7. Nsight Compute ile tek çekirdeği ölçmek](gorsel/k3-tur-06.png)

*Türetme kartı: Nsight Compute ile tek çekirdeği ölçmek (adımlar numaralı).*

Aynı işi grafik arayüzde de yapabilirsin: `ncu-ui transpoz_sektor.ncu-rep` açılır, "Raw" sayfası aynı metrikleri listeler.

**Raporda neye bakılır.**

- **Speed Of Light (`SpeedOfLight`).** Profiling Guide: hesap ve bellek kaynaklarının verimine üst düzey bakış; her birimin kuramsal en yüksek değerin yüzde kaçında çalıştığını verir. Bellek yüzdesi yüksek, hesap yüzdesi düşükse çekirdek bellek sınırlıdır (roofline'ın sol tarafı).
- **Bellek verimi (`MemoryWorkloadAnalysis`).** DRAM'den okunan ve yazılan bayt, L1 ve L2 isabet oranı, istek başına sektör. Buradaki DRAM baytı donanımın *taşıdığı* bayttır. *B*ₑₜₖᵢₙ ise §2'deki tanıma göre yalnız *gerekli* baytı sayar. İkisi aynı sayı değildir; farkları boşa taşınan bayttır.
- **İstek başına sektör.** Profiling Guide tanımları: *sektör* önbellek satırında ya da cihaz belleğinde 32 baytlık hizalı parçadır; *istek* bir donanım birimine verilen komuttur ve bir ya da daha çok sektöre erişir. Sektör sayacını istek sayacına bölünce 3. bölümdeki *k*(*s*) çıkar.
- **Doluluk (`Occupancy`).** SM başına etkin warp sayısının olası en çok warp sayısına oranı. Kuramsal değer ile ulaşılan değeri ayrı verir.

**Beklenen değerler** (3. ve 4. bölümün formülleri; kodun 9. bölümü basar). *n* = 8192, *n*² = 67 108 864 eleman. Bir warp isteği 32 eleman taşır; istek sayısı *n*²/32 = 2 097 152.

![Tablo](gorsel/k3-tab-02.png)

Dolgusuz karo transpozda ikinci yarının her paylaşımlı okuma isteği 32 yolludur. İstek başına 31 fazladan tur beklenir; sayacın tam tanımı sürüme göre değişebilir, bu yüzden sayıyı değil, dolgulu sürümde sıfıra inmesini denetle.

**Ölçülen bant genişliğinin tepeye oranı.** *ρ* değerleri bu makinede: kopya 0,750, saf transpoz 0,472, karo +1 dolgu 0,812. `ncu` varsa SOL bölümündeki "DRAM Throughput" yüzdesine bak. Bu yüzde donanımın *taşıdığı* baytın tepeye oranıdır. *ρ* ise *gerekli* baytın oranıdır. İkisini karşılaştır: DRAM Throughput *ρ*'dan belirgin büyükse aradaki fark boşa taşınan bayttır (ör. hizasız ya da adımlı erişim). İkisi yakınsa çekirdek gereksiz bayt taşımıyordur.

### Elle örnek

#### A. Bir warp kaç sektöre dokunur?

float32, *a*₀ = 0, 32 iş parçacığı. Son adres *a*₃₁ = 4·*s*·31.

- *s* = 1: adresler 0, 4, …, 124. Son bayt 127. Sektörler ⌊0/32⌋ = 0 ile ⌊124/32⌋ = 3: *k* = 4. Taşınan 128 B, kullanılan 128 B. Verim 1.
- *s* = 2: adresler 0, 8, …, 248. ⌊248/32⌋ = 7: *k* = 8. Taşınan 256 B. Verim 128/256 = 0,5.
- *s* = 4: son adres 496, ⌊496/32⌋ = 15: *k* = 16. Verim 0,25.
- *s* = 8: adres 32*t*; her iş parçacığı kendi sektöründe: *k* = 32. Taşınan 1024 B. Verim 0,125.
- *s* = 1, *a*₀ = 4: adresler 4 ile 128 arası (son bayt 131). Sektörler 0 ile ⌊128/32⌋ = 4: *k* = 5. Verim 128/160 = 0,8.

Kodun 2. bölümü aynı tabloyu basar: 4, 8, 16, 32, 32, 32 ve kayma için 5 sektör.

#### B. Banka çatışması

`karo[32][32]`, sütun *c* = 0. İş parçacığı 0 kelime 0, iş parçacığı 1 kelime 32, iş parçacığı 2 kelime 64, iş parçacığı 31 kelime 992 okur. Bankalar: `0 mod 32 = 0`, `32 mod 32 = 0`, `64 mod 32 = 0`, `992 mod 32 = 0`. Hepsi banka 0. Derece 32 `= gcd(32, 32)`.

`karo[32][33]`: kelimeler 0, 33, 66, …, 1023. Bankalar 0, `33 mod 32 = 1`, `66 mod 32 = 2`, …, `1023 mod 32 = 31`. Hepsi farklı. Derece 1 `= gcd(33,32)`.

Başka bir örnek: `karo[32][48]`. `gcd(48, 32) = 16`. İş parçacığı 0 ve 2: kelime 0 ve 96; `96 mod 32 = 0`. Aynı banka. 16 yollu çatışma. Kod 2. bölümde 32 ve 1'i doğrular; yayın durumu (bütün iş parçacıkları aynı kelime) da derece 1 verir.

#### C. Karo çarpımda okuma sayısı

*n* = 4, *T* = 2.

- **Saf:** 16 iş parçacığı × (4 *A* + 4 *B*) = 128. Formül 2·4³ = 128.
- **Karo:** blok sayısı (4/2)² = 4. Aşama sayısı 4/2 = 2. Aşama başına 2·2² = 8 okuma. Toplam 4·2·8 = 64. Formül 2·4³/2 = 64. Oran 128/64 = 2 = *T*.

*n* = 64 için kod saydı: 524 288, 32 768 (*T* = 16), 16 384 (*T* = 32). 524 288/32 768 = 16 ve 524 288/16 384 = 32.

#### D. Etkin bant genişliği ve oran

Transpoz, *n* = 8192, karo +1 dolgu, süre 0,738 ms.

![Türetme kartı: D. Etkin bant genişliği ve oran](gorsel/k3-tur-07.png)

*Türetme kartı: D. Etkin bant genişliği ve oran (adımlar numaralı).*

Kod çıktısı 727,4 ve 422,5 GB/s basar (*ρ* 0,812 ve 0,472). Fark yuvarlamadandır: kod yuvarlanmamış süreyi kullanır, burada süre üç ondalığa yuvarlandı.

### Kod: CuPy RawKernel ile ölçüm

Dosya: `asama-8/kod/0003_bellek_hiyerarsisi.py`. Çekirdekler CuPy `RawModule` ile NVRTC üzerinden derlenir; `nvcc` gerekmez. Aynı kaynak `-DKARO=16`, `-DDOLGU=1` ve `-DSAYAC_AC` seçenekleriyle beş kez derlenir. Çalıştırma (tek GPU süreci ve bellek kapısı için):

```
asama-8\.venv-gpu\Scripts\python.exe araclar\gpu_calistir.py asama-8\.venv-gpu\Scripts\python.exe asama-8\kod\0003_bellek_hiyerarsisi.py
```

Ortam: Python 3.12, CuPy 14.2.0, PyTorch 2.15.0+cu132, NVRTC 13.2, sürücü 621.14, RTX 5070 Ti. Tohum sabit (`default_rng(0)`). GPU sırası boşsa yaklaşık 2 dakika sürer. En büyük dizi adımlı okumanın 2 GiB'lik girdisidir; 6 GB sınırının altındadır.

**Kurulum notu.** CuPy `RawKernel` derlerken CUDA başlık dosyalarını arar. Bu ortamda CUDA araç seti yok. Başlıklar ve NVRTC, araç seti olmadan pip ile eklendi: `pip install "nvidia-cuda-runtime==13.2.*" "nvidia-cuda-nvrtc==13.2.*"`. `cupy.matmul` cuBLAS ister; betik önce `import torch` yapar, cuBLAS DLL'leri PyTorch'tan yüklenir.

**Ölçüm notu.** Bu GPU'yu aynı anda canlı bir uygulama da kullanıyor (ölçümden hemen önce `nvidia-smi` %19 kullanım gösterdi). Dış yük süreyi yalnız uzatır. Bu yüzden `kararli_ms` 5 turun ortancalarından en küçüğünü alır; gecikmede 5 ölçümün en küçüğü alınır. Adımlı okumada turlar iç içe döner: bir yük patlaması tek bir adımı bozmaz. Yine de sayılar çalıştırmadan çalıştırmaya birkaç yüzde oynar.

**Yardımcılar.**

- `tavan_bol(a, b)`: blok sayısı için ⌈*a*/*b*⌉ (Ders 8.1, Konu 2).
- `sure_ms(fn)`: 3 ısınma, sonra 10 tekrar (bütün çağrılar `tekrar=10` geçirir; varsayılan 20 kullanılmaz); her tekrar iki CUDA olayı (event) arasında ölçülür; ortanca döner. Olay GPU zamanını ölçer; CPU'nun başlatma süresini katmaz.
- `kararli_ms(fn)`: `sure_ms`'i 5 kez çalıştırır, en küçük ortancayı döndürür.
- `goreli(a, b)`: max |*a* − *b*|/max |*b*|. float32 eşiği 10⁻⁴.
- `sektor_sayisi(adresler)`: ⌊*a*/32⌋ kümesinin boyu (3. bölümün *k*'si).
- `banka_derecesi(kelimeler)`: her bankaya düşen *farklı* kelime kümesi; en büyüğünün boyu. Aynı kelime bir kez sayılır (yayın).

**Çekirdekler.**

- `kovala`: tek iş parçacığı `j = sonraki[j]` zincirini izler. Her okuma bir öncekinin sonucuna bağlıdır; GPU sonraki okumayı önceden başlatamaz. `clock64()` SM saat döngüsünü okur. Zincir rastgele bir permütasyondur ve her düğüm ayrı 128 B satırdadır: önceden getirme (prefetch) ve aynı satırdan yararlanma olmaz. Isınma turu önbelleği doldurur. Son `j` `batak`'a yazılır; yazılmazsa derleyici döngüyü siler.
- `kovala_paylasimli`: zinciri 4096 elemanlık `__shared__` diziye kopyalar, `__syncthreads()` sonrası tek iş parçacığı izler.
- `fma_zinciri`: `x = fmaf(x, a, b)`; her işlem öncekini bekler. `#pragma unroll 16` döngü sayacının payını küçültür. Sonuç yazmaç gecikmesi değil, bağımlı FMA gecikmesidir; yazmaç okuması bunun içindedir.
- `adimli_kopya`: `cikti[i] = girdi[(size_t)i * adim]`. `size_t` çevrimi *i*·*s*'nin 32 bit taşmasını önler (2²⁴·32 = 2²⁹ sınıra yakındır).
- `kaymali_kopya`: `girdi[i + kayma]`; hizasız başlangıç.
- `kopya_karo`, `transpoz_saf`, `transpoz_karo`: blok 32×8; her iş parçacığı `for j` döngüsüyle karonun 4 satırını işler (32/8 = 4). `DOLGU` makrosu karo genişliğini 32 ya da 33 yapar. Hedef karonun konumu için blok indisleri yer değiştirir (`blockIdx.y` ↔ `blockIdx.x`).
- `matmul_saf`, `matmul_karo`: 5. bölümdeki algoritma. Karo sürümde sınır denetimi *n*'nin *T*'ye bölünmediği durumda dışarıyı sıfırla doldurur; böylece toplam değişmez. `OKU_SAY()` yalnız `-DSAYAC_AC` ile derlenince her küresel okumada `atomicAdd` yapar; ölçülen sürümde boş makrodur.
- `k_sabit`: 65 elemanlık `__constant__` dizi. Ana makineden `M32.get_global("k_sabit")` adres verir; üzerine kurulan `cupy.ndarray`'in `.set()` çağrısı `cudaMemcpyToSymbol` karşılığıdır (CuPy `RawModule.get_global` belgesi).
- `evrisim_*`: *y*ᵢ = Σⱼ₌₀⁶⁴ *k*ⱼ*x*ᵢ₊ⱼ, üç bellek yolu. `sabit_okuma`/`kuresel_okuma`: `dagin = 1` ise indis `(threadIdx.x + j) & 63`, yani warp'ta 32 farklı adres.

**Doğrulamalar ve eşikler.** Adımlı kopya `girdi[::s][:n]` ile birebir (`assert`). Transpoz `cp.ascontiguousarray(A.T)` ile birebir (`array_equal`). Üç matris çarpımı `cupy.matmul` ile göreli hata < 10⁻⁴. Üç evrişim kaydırmalı toplam başvurusuyla göreli hata < 10⁻⁴. Okuma sayacı formüle tam eşit.

```
"""Ders 0003 — CUDA bellek hiyerarşisi ve birleştirilmiş erişim.

Bölümler:
  1. Cihaz özellikleri ve kuramsal bant genişliği (Best Practices Guide 9.2.1)
  2. Elle örnek: warp başına 32 baytlık sektör sayısı (adım, kayma); banka çatışması derecesi
  3. Gecikme merdiveni: yazmaç (bağımlı FMA), paylaşımlı bellek, L1, L2, DRAM (işaretçi kovalama)
  4. Kopya bant genişliği: L2'ye sığan ve sığmayan çalışma kümesi
  5. Adımlı (strided) okuma: etkin GB/s, sektör modeli ile karşılaştırma
  6. Transpoz: saf, karo (dolgusuz), karo (+1 dolgu); kopya üst sınırı
  7. Matris çarpımı: saf ve karo (16, 32); küresel okuma sayacı; cupy.matmul ile doğrulama
  8. Sabit bellek ve salt okunur önbellek: 65 katsayılı 1B evrişim; dağınık sabit okuma
  9. ncu yerine: her çekirdek için beklenen istek başına sektör tablosu
Çalıştırma: araclar/gpu_calistir.py ile (tek GPU süreci). Tohum sabit. Yaklaşık 2 dakika.
"""
import shutil
from pathlib import Path

import torch  # noqa: F401  # cuBLAS DLL'lerini yükler; cupy.matmul onları kullanır
import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
import cupy as cp
from cupy_backends.cuda.api import driver

CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
rng = np.random.default_rng(0)             # tohum sabit
ESIK_HATA = 1e-4                           # float32 doğrulama eşiği (göreli)
TUR = 5                                    # ölçüm turu (bkz. kararli_ms)


def tavan_bol(a, b):
    """ceil(a / b), yalnız tamsayı işlemiyle."""
    return (a + b - 1) // b


def sure_ms(fn, tekrar=20, isinma=3):
    """GPU süresini CUDA olaylarıyla ölçer; ortanca değeri (ms) döndürür."""
    for _ in range(isinma):
        fn()
    cp.cuda.Device().synchronize()
    sureler = []
    for _ in range(tekrar):
        bas, son = cp.cuda.Event(), cp.cuda.Event()
        bas.record()
        fn()
        son.record()
        son.synchronize()
        sureler.append(cp.cuda.get_elapsed_time(bas, son))
    return float(np.median(sureler))


def kararli_ms(fn, tekrar=10):
    """TUR turun ortancalarından en küçüğü: GPU canlı uygulamayla paylaşıldığı için."""
    return min(sure_ms(fn, tekrar=tekrar) for _ in range(TUR))


def goreli(a, b):
    """max |a-b| / max |b|."""
    return float(cp.abs(a - b).max() / cp.abs(b).max())


# ---------------------------------------------------------------- çekirdekler
KAYNAK = r'''
#ifndef KARO
#define KARO 32
#endif
#ifndef DOLGU
#define DOLGU 0
#endif
#define SATIR 8                               // transpozda blok: KARO x SATIR iş parçacığı
#ifdef SAYAC_AC
#define OKU_SAY() atomicAdd(sayac, 1ULL)      // her küresel okumayı say
#else
#define OKU_SAY()
#endif

extern "C" {

// ---------- 3. Gecikme: tek iş parçacığı bağımlı okuma zinciri ----------
__global__ void kovala(const int* sonraki, int isinma, int adim, long long* sure, int* batak) {
    int j = 0;
    for (int k = 0; k < isinma; ++k) j = sonraki[j];   // önbelleği ısıt
    long long t0 = clock64();
    for (int k = 0; k < adim; ++k) j = sonraki[j];     // her okuma bir öncekine bağlı
    long long t1 = clock64();
    sure[0] = t1 - t0;
    batak[0] = j;                                      // derleyici döngüyü silmesin
}

__global__ void kovala_paylasimli(const int* sonraki, int n, int adim, long long* sure, int* batak) {
    __shared__ int s[4096];
    for (int k = threadIdx.x; k < n; k += blockDim.x) s[k] = sonraki[k];
    __syncthreads();
    if (threadIdx.x == 0) {
        int j = 0;
        long long t0 = clock64();
        for (int k = 0; k < adim; ++k) j = s[j];
        long long t1 = clock64();
        sure[0] = t1 - t0;
        batak[0] = j;
    }
}

__global__ void fma_zinciri(float a, float b, int adim, long long* sure, float* batak) {
    float x = threadIdx.x;
    long long t0 = clock64();
    #pragma unroll 16
    for (int k = 0; k < adim; ++k) x = fmaf(x, a, b);  // her FMA bir öncekini bekler
    long long t1 = clock64();
    sure[0] = t1 - t0;
    batak[0] = x;
}

// ---------- 4-5. Kopya ve adımlı okuma ----------
__global__ void adimli_kopya(const float* girdi, float* cikti, int n, int adim) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) cikti[i] = girdi[(size_t)i * adim];
}

__global__ void kaymali_kopya(const float* girdi, float* cikti, int n, int kayma) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) cikti[i] = girdi[i + kayma];
}

// ---------- 6. Transpoz (n, KARO'nun katı) ----------
__global__ void kopya_karo(const float* a, float* b, int n) {   // üst sınır: aynı desen, transpoz yok
    int x = blockIdx.x * KARO + threadIdx.x;
    int y = blockIdx.y * KARO + threadIdx.y;
    for (int j = 0; j < KARO; j += SATIR)
        b[(y + j) * n + x] = a[(y + j) * n + x];
}

__global__ void transpoz_saf(const float* a, float* b, int n) {
    int x = blockIdx.x * KARO + threadIdx.x;
    int y = blockIdx.y * KARO + threadIdx.y;
    for (int j = 0; j < KARO; j += SATIR)
        b[x * n + (y + j)] = a[(y + j) * n + x];      // okuma ardışık, yazma n adımlı
}

__global__ void transpoz_karo(const float* a, float* b, int n) {
    __shared__ float karo[KARO][KARO + DOLGU];
    int x = blockIdx.x * KARO + threadIdx.x;
    int y = blockIdx.y * KARO + threadIdx.y;
    for (int j = 0; j < KARO; j += SATIR)
        karo[threadIdx.y + j][threadIdx.x] = a[(y + j) * n + x];   // ardışık oku, satıra yaz
    __syncthreads();
    x = blockIdx.y * KARO + threadIdx.x;              // hedef karo: blok indisleri yer değiştirir
    y = blockIdx.x * KARO + threadIdx.y;
    for (int j = 0; j < KARO; j += SATIR)
        b[(y + j) * n + x] = karo[threadIdx.x][threadIdx.y + j];   // sütundan oku, ardışık yaz
}

// ---------- 7. Matris çarpımı C = A B (n x n, satır öncelikli) ----------
__global__ void matmul_saf(const float* A, const float* B, float* C, int n,
                           unsigned long long* sayac) {
    int sat = blockIdx.y * blockDim.y + threadIdx.y;
    int sut = blockIdx.x * blockDim.x + threadIdx.x;
    if (sat < n && sut < n) {
        float t = 0.f;
        for (int k = 0; k < n; ++k) {
            t += A[sat * n + k] * B[k * n + sut];
            OKU_SAY(); OKU_SAY();
        }
        C[sat * n + sut] = t;
    }
}

__global__ void matmul_karo(const float* A, const float* B, float* C, int n,
                            unsigned long long* sayac) {
    __shared__ float As[KARO][KARO];
    __shared__ float Bs[KARO][KARO];
    int tx = threadIdx.x, ty = threadIdx.y;
    int sat = blockIdx.y * KARO + ty;
    int sut = blockIdx.x * KARO + tx;
    float t = 0.f;
    for (int p = 0; p < (n + KARO - 1) / KARO; ++p) {
        int ka = p * KARO + tx;                       // A karosunun sütunu
        int kb = p * KARO + ty;                       // B karosunun satırı
        As[ty][tx] = (sat < n && ka < n) ? A[sat * n + ka] : 0.f;
        Bs[ty][tx] = (kb < n && sut < n) ? B[kb * n + sut] : 0.f;
        OKU_SAY(); OKU_SAY();
        __syncthreads();                              // 1: karo dolmadan kimse okumasın
        for (int k = 0; k < KARO; ++k) t += As[ty][k] * Bs[k][tx];
        __syncthreads();                              // 2: herkes bitirmeden karo ezilmesin
    }
    if (sat < n && sut < n) C[sat * n + sut] = t;
}

// ---------- 8. Sabit bellek ve salt okunur önbellek ----------
__constant__ float k_sabit[65];

__global__ void evrisim_sabit(const float* x, float* y, int m) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < m) {
        float t = 0.f;
        for (int j = 0; j < 65; ++j) t += k_sabit[j] * x[i + j];   // warp aynı j'yi okur
        y[i] = t;
    }
}

__global__ void evrisim_kuresel(const float* x, const float* k, float* y, int m) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < m) {
        float t = 0.f;
        for (int j = 0; j < 65; ++j) t += k[j] * x[i + j];
        y[i] = t;
    }
}

__global__ void evrisim_saltoku(const float* __restrict__ x, const float* __restrict__ k,
                                float* __restrict__ y, int m) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < m) {
        float t = 0.f;
        for (int j = 0; j < 65; ++j) t += __ldg(&k[j]) * __ldg(&x[i + j]);
        y[i] = t;
    }
}

__global__ void sabit_okuma(float* y, int n, int dagin) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float t = 0.f;
        for (int j = 0; j < 256; ++j) {
            int idx = dagin ? ((threadIdx.x + j) & 63) : (j & 63);   // dagin=1: warp'ta 32 farklı adres
            t += k_sabit[idx];
        }
        y[i] = t;
    }
}

__global__ void kuresel_okuma(const float* k, float* y, int n, int dagin) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float t = 0.f;
        for (int j = 0; j < 256; ++j) {
            int idx = dagin ? ((threadIdx.x + j) & 63) : (j & 63);
            t += k[idx];
        }
        y[i] = t;
    }
}

}  // extern "C"
'''


def modul(*secenekler):
    return cp.RawModule(code=KAYNAK, options=tuple(secenekler))


M32 = modul("-DKARO=32")
M32_DOLGU = modul("-DKARO=32", "-DDOLGU=1")
M16 = modul("-DKARO=16")
M32_SAY = modul("-DKARO=32", "-DSAYAC_AC")
M16_SAY = modul("-DKARO=16", "-DSAYAC_AC")

# ================================================================ 1. Cihaz
print("=== 1. Cihaz özellikleri ===")
oz = cp.cuda.runtime.getDeviceProperties(0)
saat_ghz = oz["clockRate"] / 1e6                   # kHz -> GHz
bellek_saat_ghz = oz["memoryClockRate"] / 1e6
veri_yolu = oz["memoryBusWidth"]
B_TEPE = bellek_saat_ghz * 1e9 * (veri_yolu / 8) * 2 / 1e9   # Best Practices 9.2.1
print("ad:", oz["name"].decode(), "| hesaplama yeteneği:", f"{oz['major']}.{oz['minor']}",
      "| SM:", oz["multiProcessorCount"])
print(f"SM saati (en çok): {saat_ghz:.3f} GHz | bellek saati: {bellek_saat_ghz:.3f} GHz | veri yolu: {veri_yolu} bit")
print(f"kuramsal bant genişliği = {bellek_saat_ghz:.3f}e9 * {veri_yolu // 8} B * 2 = {B_TEPE:.2f} GB/s")
print(f"L2: {oz['l2CacheSize'] / 2**20:.0f} MiB | SM başına paylaşımlı: {oz['sharedMemPerMultiprocessor'] // 1024} KiB"
      f" | blok başına (varsayılan/en çok): {oz['sharedMemPerBlock'] // 1024}/{oz['sharedMemPerBlockOptin'] // 1024} KiB")
print(f"SM başına yazmaç: {oz['regsPerMultiprocessor']} (x 4 B = {oz['regsPerMultiprocessor'] * 4 // 1024} KiB)"
      f" | sabit bellek: {oz['totalConstMem'] // 1024} KiB | warp: {oz['warpSize']}")
pay_tepe = 32 * 4 * oz["multiProcessorCount"] * saat_ghz   # GB/s: 32 banka x 4 B x SM x saat
print(f"paylaşımlı bellek kuramsal üst sınır: 32 banka * 4 B * {oz['multiProcessorCount']} SM * {saat_ghz:.3f} GHz"
      f" = {pay_tepe / 1000:.1f} TB/s")


# ================================================================ 2. Elle örnek
def sektor_sayisi(adresler, sektor=32):
    """Bir warp isteğinin dokunduğu farklı 32 B sektör sayısı."""
    return len({a // sektor for a in adresler})


def banka_derecesi(kelime_indisleri):
    """Paylaşımlı bellek isteğinde en kalabalık bankadaki FARKLI kelime sayısı (yayın sayılmaz)."""
    bankalar = {}
    for w in kelime_indisleri:
        bankalar.setdefault(w % 32, set()).add(w)
    return max(len(s) for s in bankalar.values())


print("\n=== 2. Elle örnek: warp başına sektör (float32, 32 iş parçacığı) ===")
print("adım | bayt aralığı | sektör | kullanılan bayt / taşınan bayt")
for s in [1, 2, 4, 8, 16, 32]:
    adres = [4 * s * t for t in range(32)]
    k = sektor_sayisi(adres)
    print(f"{s:4d} | {adres[-1] + 4:12d} | {k:6d} | {128 / (32 * k):.4f}")
adres = [4 * (t + 1) for t in range(32)]
print("kayma 1 (hizasız):", sektor_sayisi(adres), "sektör, verim", f"{128 / (32 * sektor_sayisi(adres)):.4f}")
print("banka derecesi, karo[32][32] sütun okuma :", banka_derecesi([t * 32 + 0 for t in range(32)]))
print("banka derecesi, karo[32][33] sütun okuma :", banka_derecesi([t * 33 + 0 for t in range(32)]))
print("banka derecesi, karo[32][32] satır okuma :", banka_derecesi([0 * 32 + t for t in range(32)]))
print("banka derecesi, aynı kelime (yayın)      :", banka_derecesi([5] * 32))


# ================================================================ 3. Gecikme
print("\n=== 3. Gecikme merdiveni (tek iş parçacığı, clock64) ===")
sure_d = cp.zeros(1, cp.int64)
batak_i = cp.zeros(1, cp.int32)
batak_f = cp.zeros(1, cp.float32)

M32.get_function("fma_zinciri")((1,), (1,), (np.float32(0.999), np.float32(0.001), np.int32(100000),
                                             sure_d, batak_f))
M32.get_function("fma_zinciri")((1,), (1,), (np.float32(0.999), np.float32(0.001), np.int32(100000),
                                             sure_d, batak_f))
fma_dongu = int(sure_d.get()[0]) / 100000
print(f"yazmaç (bağımlı FMA): {fma_dongu:.2f} döngü/işlem")

n_pay = 4096
zincir = np.empty(n_pay, np.int32)
sira = rng.permutation(n_pay)
zincir[sira] = np.roll(sira, -1)                    # tek döngülü rastgele permütasyon
pay_adim = 100000
M32.get_function("kovala_paylasimli")((1,), (256,), (cp.asarray(zincir), np.int32(n_pay),
                                                     np.int32(pay_adim), sure_d, batak_i))
pay_dongu = int(sure_d.get()[0]) / pay_adim
print(f"paylaşımlı bellek: {pay_dongu:.1f} döngü/okuma")

SATIR_B = 128                                       # her düğüm ayrı 128 B satırda
boyutlar = [8 << 10, 16 << 10, 32 << 10, 64 << 10, 128 << 10, 256 << 10, 1 << 20, 4 << 20, 8 << 20,
            16 << 20, 32 << 20, 48 << 20, 64 << 20, 128 << 20, 256 << 20, 512 << 20]
gecikme = []
kovala = M32.get_function("kovala")
for W in boyutlar:
    dugum = W // SATIR_B
    sira = rng.permutation(dugum)
    zincir = np.zeros(W // 4, np.int32)
    zincir[sira * 32] = np.roll(sira, -1) * 32      # düğüm d -> sonraki düğüm (int indisi)
    z = cp.asarray(zincir)
    adim = 20000
    isinma = min(2 * dugum, 300000)
    olc = []
    for _ in range(TUR):                            # canlı yük yalnız gecikmeyi artırır: en küçüğü al
        kovala((1,), (1,), (z, np.int32(isinma), np.int32(adim), sure_d, batak_i))
        olc.append(int(sure_d.get()[0]) / adim)
    d = min(olc)
    gecikme.append(d)
    print(f"çalışma kümesi {W / 1024:9.0f} KiB: {d:7.1f} döngü = {d / saat_ghz:6.1f} ns")
    del z
cp.get_default_memory_pool().free_all_blocks()

fig, ax = plt.subplots(figsize=(7, 4))
ax.semilogx([w / 1024 for w in boyutlar], gecikme, "o-", label="küresel okuma (kovalama)")
ax.axhline(pay_dongu, ls="--", c="C2", label=f"paylaşımlı bellek ({pay_dongu:.0f} döngü)")
ax.axhline(fma_dongu, ls=":", c="C3", label=f"yazmaç / bağımlı FMA ({fma_dongu:.0f} döngü)")
ax.axvline(oz["l2CacheSize"] / 1024, c="gray", lw=0.8)
ax.text(oz["l2CacheSize"] / 1024 * 1.08, max(gecikme) * 0.5, "L2 = 48 MiB", color="gray")
ax.set_xlabel("çalışma kümesi (KiB, log)")
ax.set_ylabel("okuma başına döngü")
ax.set_title("RTX 5070 Ti: bağımlı okuma gecikmesi")
ax.legend(loc="upper left", fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(CIKTI / "0003_gecikme.png", dpi=120)
plt.close(fig)


# ================================================================ 4. Kopya bant genişliği
print("\n=== 4. Kopya bant genişliği (okuma + yazma baytı / süre) ===")
adimli = M32.get_function("adimli_kopya")
BLOK = 256
for mib in [8, 16, 32, 64, 256, 1024]:
    n = mib * 2**20 // 8                            # okunan + yazılan = mib MiB
    a = cp.ones(n, cp.float32)
    b = cp.empty(n, cp.float32)
    tekrar = 50 if mib <= 64 else 5

    def is_():
        for _ in range(tekrar):
            adimli((tavan_bol(n, BLOK),), (BLOK,), (a, b, np.int32(n), np.int32(1)))
    t = kararli_ms(is_) / tekrar
    gbs = 8 * n / (t * 1e-3) / 1e9
    print(f"toplam {mib:5d} MiB: {t * 1e3:8.1f} µs, {gbs:7.1f} GB/s, tepe oranı {gbs / B_TEPE:.3f}")
    del a, b
cp.get_default_memory_pool().free_all_blocks()


# ================================================================ 5. Adımlı okuma
print("\n=== 5. Adımlı okuma: cikti[i] = girdi[i * adim], n = 2^24 ===")
n = 1 << 24
adimlar = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32]
girdi = cp.asarray(rng.standard_normal(n * 32, dtype=np.float32))
cikti = cp.empty(n, cp.float32)
olculen, model = [], []
for s in adimlar:                                  # önce doğruluk
    adimli((tavan_bol(n, BLOK),), (BLOK,), (girdi, cikti, np.int32(n), np.int32(s)))
    assert bool(cp.all(cikti == girdi[::s][:n]))
turlar = {s: [] for s in adimlar}
for _ in range(TUR):                               # turlar iç içe: canlı yükün patlaması tek adımı bozmasın
    for s in adimlar:
        turlar[s].append(sure_ms(lambda: adimli((tavan_bol(n, BLOK),), (BLOK,),
                                                (girdi, cikti, np.int32(n), np.int32(s))), tekrar=10))
t1 = min(turlar[1])                                # adım 1: modelin taban hızı
for s in adimlar:
    t = min(turlar[s])
    etkin = 8 * n / (t * 1e-3) / 1e9               # yararlı bayt: 4 oku + 4 yaz
    tasinan = n * min(4 * s, 32) + 4 * n            # sektör modeli: okunan sektör baytı + yazılan
    m = 8 * n / (t1 * 1e-3 * tasinan / (8 * n)) / 1e9   # model: süre taşınan baytla orantılı, adım 1'e göre
    olculen.append(etkin)
    model.append(m)
    print(f"adım {s:2d}: {t * 1e3:7.1f} µs, etkin {etkin:6.1f} GB/s, model {m:6.1f} GB/s, oran {etkin / m:.2f}")
kaymali = M32.get_function("kaymali_kopya")
for kay in [0, 1, 8]:
    t = kararli_ms(lambda: kaymali((tavan_bol(n, BLOK),), (BLOK,), (girdi, cikti, np.int32(n), np.int32(kay))))
    print(f"kayma {kay}: {8 * n / (t * 1e-3) / 1e9:6.1f} GB/s")
del girdi, cikti
cp.get_default_memory_pool().free_all_blocks()

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(adimlar, olculen, "o-", label="ölçülen etkin GB/s")
ax.plot(adimlar, model, "s--", label="sektör modeli")
ax.set_xlabel("adım (eleman)")
ax.set_ylabel("etkin bant genişliği (GB/s)")
ax.set_title("Adımlı okuma: n = 2^24 float32")
ax.set_xticks(adimlar)
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(CIKTI / "0003_adimli.png", dpi=120)
plt.close(fig)


# ================================================================ 6. Transpoz
print("\n=== 6. Transpoz, n = 8192 (her matris 256 MiB) ===")
N = 8192
A = cp.asarray(rng.standard_normal((N, N), dtype=np.float32))
B = cp.empty_like(A)
beklenen = cp.ascontiguousarray(A.T)
izgara, blok = (N // 32, N // 32), (32, 8)
tablo = []
for ad, mod, fn in [("kopya (üst sınır)", M32, "kopya_karo"), ("saf", M32, "transpoz_saf"),
                    ("karo, dolgusuz", M32, "transpoz_karo"), ("karo, +1 dolgu", M32_DOLGU, "transpoz_karo")]:
    k = mod.get_function(fn)
    B.fill(0)
    k(izgara, blok, (A, B, np.int32(N)))
    dogru = bool(cp.array_equal(B, A if fn == "kopya_karo" else beklenen))
    t = kararli_ms(lambda: k(izgara, blok, (A, B, np.int32(N))))
    gbs = 2 * N * N * 4 / (t * 1e-3) / 1e9
    tablo.append((ad, t, gbs))
    print(f"{ad:18s}: {t:6.3f} ms, {gbs:6.1f} GB/s, tepe oranı {gbs / B_TEPE:.3f}, doğru: {dogru}")
del A, B, beklenen
cp.get_default_memory_pool().free_all_blocks()


# ================================================================ 7. Matris çarpımı
print("\n=== 7. Matris çarpımı ===")
n_k = 64                                            # sayaç için küçük boyut
Ak = cp.asarray(rng.standard_normal((n_k, n_k), dtype=np.float32))
Bk = cp.asarray(rng.standard_normal((n_k, n_k), dtype=np.float32))
Ck = cp.empty_like(Ak)
sayac = cp.zeros(1, cp.uint64)
for ad, mod, fn, T in [("saf", M32_SAY, "matmul_saf", 1), ("karo 16", M16_SAY, "matmul_karo", 16),
                       ("karo 32", M32_SAY, "matmul_karo", 32)]:
    sayac.fill(0)
    b = 16 if T == 1 else T
    mod.get_function(fn)((tavan_bol(n_k, b), tavan_bol(n_k, b)), (b, b), (Ak, Bk, Ck, np.int32(n_k), sayac))
    beklenen_say = 2 * n_k**3 // T
    print(f"{ad:8s}: sayılan küresel okuma {int(sayac.get()[0]):7d}, formül 2n^3/T = {beklenen_say:7d}")

N = 2048
A = cp.asarray(rng.standard_normal((N, N), dtype=np.float32))
Bm = cp.asarray(rng.standard_normal((N, N), dtype=np.float32))
C = cp.empty_like(A)
ref = cp.matmul(A, Bm)
bos = cp.zeros(1, cp.uint64)
print(f"n = {N}; GFLOP/s = 2n^3 / süre; istenen okuma = 2n^3/T * 4 B")
for ad, mod, fn, T in [("saf", M32, "matmul_saf", 1), ("karo 16", M16, "matmul_karo", 16),
                       ("karo 32", M32, "matmul_karo", 32)]:
    k = mod.get_function(fn)
    b = 16 if T == 1 else T
    arg = ((tavan_bol(N, b), tavan_bol(N, b)), (b, b), (A, Bm, C, np.int32(N), bos))
    k(*arg)
    hata = goreli(C, ref)
    t = kararli_ms(lambda: k(*arg))
    istek = 2 * N**3 / T * 4
    print(f"{ad:8s}: {t:7.3f} ms, {2 * N**3 / (t * 1e-3) / 1e9:8.1f} GFLOP/s, istenen okuma {istek / 2**30:6.2f} GiB"
          f" ({istek / (t * 1e-3) / 1e9:7.1f} GB/s), göreli hata {hata:.1e} < {ESIK_HATA}: {hata < ESIK_HATA}")
    bsm = driver.occupancyMaxActiveBlocksPerMultiprocessor(k.kernel.ptr, b * b, 0)
    print(f"          yazmaç/iş parçacığı {k.num_regs}, paylaşımlı {k.shared_size_bytes} B/blok,"
          f" SM başına blok {bsm}, doluluk {bsm * b * b}/{oz['maxThreadsPerMultiProcessor']}"
          f" = {bsm * b * b / oz['maxThreadsPerMultiProcessor']:.3f}")
t = kararli_ms(lambda: cp.matmul(A, Bm))
print(f"cupy.matmul: {t:7.3f} ms, {2 * N**3 / (t * 1e-3) / 1e9:8.1f} GFLOP/s")
del A, Bm, C, ref
cp.get_default_memory_pool().free_all_blocks()


# ================================================================ 8. Sabit bellek
print("\n=== 8. Sabit bellek ve salt okunur önbellek ===")
n = 1 << 24
m = n - 64
x = cp.asarray(rng.standard_normal(n, dtype=np.float32))
kat = rng.standard_normal(65).astype(np.float32)
kat_d = cp.asarray(kat)
y = cp.empty(m, cp.float32)
sabit_ptr = M32.get_global("k_sabit")              # __constant__ dizinin adresi
cp.ndarray((65,), cp.float32, sabit_ptr).set(kat)  # cudaMemcpyToSymbol karşılığı
ref = cp.zeros(m, cp.float32)
for j in range(65):
    ref += kat_d[j] * x[j:j + m]
izg = (tavan_bol(m, BLOK),)
for ad, fn, arg in [("sabit (__constant__)", "evrisim_sabit", (x, y, np.int32(m))),
                    ("küresel işaretçi", "evrisim_kuresel", (x, kat_d, y, np.int32(m))),
                    ("salt okunur (__ldg)", "evrisim_saltoku", (x, kat_d, y, np.int32(m)))]:
    k = M32.get_function(fn)
    y.fill(0)
    k(izg, (BLOK,), arg)
    hata = goreli(y, ref)
    t = kararli_ms(lambda: k(izg, (BLOK,), arg))
    print(f"evrişim, {ad:22s}: {t:6.3f} ms, göreli hata {hata:.1e} < {ESIK_HATA}: {hata < ESIK_HATA}")
yy = cp.empty(n, cp.float32)
for dagin in [0, 1]:
    ks = M32.get_function("sabit_okuma")
    kk = M32.get_function("kuresel_okuma")
    ts = kararli_ms(lambda: ks((tavan_bol(n, BLOK),), (BLOK,), (yy, np.int32(n), np.int32(dagin))))
    tk = kararli_ms(lambda: kk((tavan_bol(n, BLOK),), (BLOK,), (kat_d, yy, np.int32(n), np.int32(dagin))))
    print(f"tablo okuma, warp'ta {'32 farklı adres' if dagin else 'tek adres     '}: sabit {ts:6.3f} ms,"
          f" küresel {tk:6.3f} ms")
del x, y, yy, ref
cp.get_default_memory_pool().free_all_blocks()


# ================================================================ 9. ncu yerine
print("\n=== 9. Beklenen istek başına sektör (ncu: l1tex__t_sectors / l1tex__t_requests) ===")
print("ncu bu makinede:", shutil.which("ncu"))
satirlar = [
    ("adımlı kopya s=1, okuma", [4 * t for t in range(32)]),
    ("adımlı kopya s=32, okuma", [4 * 32 * t for t in range(32)]),
    ("transpoz saf, okuma", [4 * t for t in range(32)]),
    ("transpoz saf, yazma (n=8192)", [4 * 8192 * t for t in range(32)]),
    ("transpoz karo, yazma", [4 * t for t in range(32)]),
]
for ad, adres in satirlar:
    print(f"{ad:30s}: {sektor_sayisi(adres):2d} sektör/istek")
print("\nPNG:", "0003_gecikme.png", "0003_adimli.png")
```

Gerçek çıktı (bu makinede çalıştırıldı):

```
=== 1. Cihaz özellikleri ===
ad: NVIDIA GeForce RTX 5070 Ti | hesaplama yeteneği: 12.0 | SM: 70
SM saati (en çok): 2.482 GHz | bellek saati: 14.001 GHz | veri yolu: 256 bit
kuramsal bant genişliği = 14.001e9 * 32 B * 2 = 896.06 GB/s
L2: 48 MiB | SM başına paylaşımlı: 100 KiB | blok başına (varsayılan/en çok): 48/99 KiB
SM başına yazmaç: 65536 (x 4 B = 256 KiB) | sabit bellek: 64 KiB | warp: 32
paylaşımlı bellek kuramsal üst sınır: 32 banka * 4 B * 70 SM * 2.482 GHz = 22.2 TB/s

=== 2. Elle örnek: warp başına sektör (float32, 32 iş parçacığı) ===
adım | bayt aralığı | sektör | kullanılan bayt / taşınan bayt
   1 |          128 |      4 | 1.0000
   2 |          252 |      8 | 0.5000
   4 |          500 |     16 | 0.2500
   8 |          996 |     32 | 0.1250
  16 |         1988 |     32 | 0.1250
  32 |         3972 |     32 | 0.1250
kayma 1 (hizasız): 5 sektör, verim 0.8000
banka derecesi, karo[32][32] sütun okuma : 32
banka derecesi, karo[32][33] sütun okuma : 1
banka derecesi, karo[32][32] satır okuma : 1
banka derecesi, aynı kelime (yayın)      : 1

=== 3. Gecikme merdiveni (tek iş parçacığı, clock64) ===
yazmaç (bağımlı FMA): 4.44 döngü/işlem
paylaşımlı bellek: 34.0 döngü/okuma
çalışma kümesi         8 KiB:    44.1 döngü =   17.8 ns
çalışma kümesi        16 KiB:    44.1 döngü =   17.8 ns
çalışma kümesi        32 KiB:    44.1 döngü =   17.8 ns
çalışma kümesi        64 KiB:    44.1 döngü =   17.8 ns
çalışma kümesi       128 KiB:   294.9 döngü =  118.8 ns
çalışma kümesi       256 KiB:   365.1 döngü =  147.1 ns
çalışma kümesi      1024 KiB:   365.0 döngü =  147.0 ns
çalışma kümesi      4096 KiB:   365.5 döngü =  147.3 ns
çalışma kümesi      8192 KiB:  1148.2 döngü =  462.6 ns
çalışma kümesi     16384 KiB:   849.9 döngü =  342.4 ns
çalışma kümesi     32768 KiB:  1118.2 döngü =  450.5 ns
çalışma kümesi     49152 KiB:   850.1 döngü =  342.5 ns
çalışma kümesi     65536 KiB:   848.3 döngü =  341.8 ns
çalışma kümesi    131072 KiB:   849.2 döngü =  342.1 ns
çalışma kümesi    262144 KiB:   849.5 döngü =  342.3 ns
çalışma kümesi    524288 KiB:   854.4 döngü =  344.2 ns

=== 4. Kopya bant genişliği (okuma + yazma baytı / süre) ===
toplam     8 MiB:     14.8 µs,   567.9 GB/s, tepe oranı 0.634
toplam    16 MiB:     13.0 µs,  1292.1 GB/s, tepe oranı 1.442
toplam    32 MiB:     16.1 µs,  2082.1 GB/s, tepe oranı 2.324
toplam    64 MiB:     75.8 µs,   885.3 GB/s, tepe oranı 0.988
toplam   256 MiB:    348.0 µs,   771.3 GB/s, tepe oranı 0.861
toplam  1024 MiB:   1597.2 µs,   672.2 GB/s, tepe oranı 0.750

=== 5. Adımlı okuma: cikti[i] = girdi[i * adim], n = 2^24 ===
adım  1:   164.0 µs, etkin  818.2 GB/s, model  818.2 GB/s, oran 1.00
adım  2:   249.7 µs, etkin  537.6 GB/s, model  545.5 GB/s, oran 0.99
adım  3:   328.6 µs, etkin  408.4 GB/s, model  409.1 GB/s, oran 1.00
adım  4:   404.4 µs, etkin  331.9 GB/s, model  327.3 GB/s, oran 1.01
adım  6:   566.9 µs, etkin  236.8 GB/s, model  233.8 GB/s, oran 1.01
adım  8:   738.5 µs, etkin  181.7 GB/s, model  181.8 GB/s, oran 1.00
adım 12:   732.9 µs, etkin  183.1 GB/s, model  181.8 GB/s, oran 1.01
adım 16:   726.0 µs, etkin  184.9 GB/s, model  181.8 GB/s, oran 1.02
adım 24:   721.9 µs, etkin  185.9 GB/s, model  181.8 GB/s, oran 1.02
adım 32:   772.8 µs, etkin  173.7 GB/s, model  181.8 GB/s, oran 0.96
kayma 0:  821.1 GB/s
kayma 1:  818.4 GB/s
kayma 8:  814.5 GB/s

=== 6. Transpoz, n = 8192 (her matris 256 MiB) ===
kopya (üst sınır) :  0.694 ms,  774.0 GB/s, tepe oranı 0.864, doğru: True
saf               :  1.271 ms,  422.5 GB/s, tepe oranı 0.472, doğru: True
karo, dolgusuz    :  0.754 ms,  712.1 GB/s, tepe oranı 0.795, doğru: True
karo, +1 dolgu    :  0.738 ms,  727.4 GB/s, tepe oranı 0.812, doğru: True

=== 7. Matris çarpımı ===
saf     : sayılan küresel okuma  524288, formül 2n^3/T =  524288
karo 16 : sayılan küresel okuma   32768, formül 2n^3/T =   32768
karo 32 : sayılan küresel okuma   16384, formül 2n^3/T =   16384
n = 2048; GFLOP/s = 2n^3 / süre; istenen okuma = 2n^3/T * 4 B
saf     :   5.571 ms,   3084.0 GFLOP/s, istenen okuma  64.00 GiB (12336.0 GB/s), göreli hata 2.1e-06 < 0.0001: True
          yazmaç/iş parçacığı 33, paylaşımlı 0 B/blok, SM başına blok 6, doluluk 1536/1536 = 1.000
karo 16 :   4.156 ms,   4133.5 GFLOP/s, istenen okuma   4.00 GiB ( 1033.4 GB/s), göreli hata 2.1e-06 < 0.0001: True
          yazmaç/iş parçacığı 40, paylaşımlı 2048 B/blok, SM başına blok 6, doluluk 1536/1536 = 1.000
karo 32 :   5.083 ms,   3380.0 GFLOP/s, istenen okuma   2.00 GiB (  422.5 GB/s), göreli hata 2.1e-06 < 0.0001: True
          yazmaç/iş parçacığı 40, paylaşımlı 8192 B/blok, SM başına blok 1, doluluk 1024/1536 = 0.667
cupy.matmul:   0.555 ms,  30944.5 GFLOP/s

=== 8. Sabit bellek ve salt okunur önbellek ===
evrişim, sabit (__constant__)  :  0.371 ms, göreli hata 2.5e-07 < 0.0001: True
evrişim, küresel işaretçi      :  0.694 ms, göreli hata 2.5e-07 < 0.0001: True
evrişim, salt okunur (__ldg)   :  0.694 ms, göreli hata 2.5e-07 < 0.0001: True
tablo okuma, warp'ta tek adres     : sabit  1.358 ms, küresel  1.355 ms
tablo okuma, warp'ta 32 farklı adres: sabit 52.784 ms, küresel  1.358 ms

=== 9. Beklenen istek başına sektör (ncu: l1tex__t_sectors / l1tex__t_requests) ===
ncu bu makinede: None
adımlı kopya s=1, okuma       :  4 sektör/istek
adımlı kopya s=32, okuma      : 32 sektör/istek
transpoz saf, okuma           :  4 sektör/istek
transpoz saf, yazma (n=8192)  : 32 sektör/istek
transpoz karo, yazma          :  4 sektör/istek

PNG: 0003_gecikme.png 0003_adimli.png
```

**Okuma.**

- **1. bölüm:** kuramsal bant genişliği 896,06 GB/s; L2 48 MiB; SM başına paylaşımlı 100 KiB.
- **2. bölüm:** elle örnek A ve B birebir.
- **3. bölüm:** 64 KiB'ye kadar 44,1 döngü: zincir L1'e sığar. 128 KiB'de 294,9 döngü: kümenin bir kısmı L1'e sığar, bir kısmı L2'den gelir. 256 KiB ile 4 MiB arasında 365,0 döngü: L2. DRAM düzeyi 854,4 döngü. Geçiş 48 MiB'de değil, daha erken başlar: tek iş parçacığının rastgele deseni L2'nin tamamını kullanamaz ve canlı uygulama da L2'yi paylaşır. Bazı boyutlarda (bu çalıştırmada 8 ve 32 MiB) DRAM düzeyinin de üstünde değer çıktı; bu değerler çalıştırmadan çalıştırmaya değişti (bir önceki denemede 8 ve 16 MiB L2 düzeyindeydi). Nedeni (L2 bölümleri, değiştirme politikası, TLB, canlı yük) bu ölçümle ayrılamaz. Güvenilir olan basamakların sırasıdır: L1 < L2 < DRAM.
- **4. bölüm:** 8 MiB'de çekirdek çok kısadır (≈14,8 µs); başlatma ve kuyruk etkisi baskındır. Değer çalıştırmaya göre çok oynar: bu çalıştırmada 16 MiB (13,0 µs) 8 MiB'den kısa sürdü; başka bir çalıştırmada 8 MiB 11,2 µs ve 750,3 GB/s verdi. 16 ve 32 MiB L2'den döner (tepe üstü). 256 MiB ve 1 GiB DRAM hızını verir.
- **5. bölüm:** etkin hız, 2/(min(*s*, 8) + 1) modelini 0,96–1,02 oranıyla izler (Şekil 6).
- **6. bölüm:** karo transpoz kopya üst sınırının %94'ine ulaşır; saf sürüm %55'inde kalır.
- **7. bölüm:** sayaç formülü doğrular. Doluluk satırları *T* = 32'nin yavaşlığı için en olası açıklamayı verir: SM başına 1 blok, doluluk 0,667. Bu ölçüm nedeni kanıtlamaz; 1024 iş parçacıklı blokta `__syncthreads()` beklemesi gibi başka etkenler de var. Fark da çalıştırmaya göre oynar: bu çalıştırmada 1,22 kat, başka bir çalıştırmada 1,06 kat.
- **8. bölüm:** sabit bellek yayında 1,87 kat kazandırır, dağınık okumada 38,9 kat kaybettirir.

![Çalışma kümesi boyutuna göre bağımlı okuma gecikmesi](gorsel/k3-sek-05.png)

*Şekil 5. Bağımlı okuma gecikmesi, çalışma kümesine göre (log ölçek). Basamaklar: L1 (≤ 64 KiB), L2, DRAM. Kesikli: paylaşımlı bellek; noktalı: bağımlı FMA. Dikey gri çizgi L2 boyu (48 MiB).*

![Adımlı okumada etkin bant genişliği ve sektör modeli](gorsel/k3-sek-06.png)

*Şekil 6. Adımlı okuma, *n* = 2²⁴. Daireler ölçülen etkin GB/s; kareler, adım 1 ölçümünden 2/(min(*s*, 8) + 1) ile ölçeklenen sektör modeli. *s* ≥ 8'de iki eğri de düzleşir.*

### Sık yapılan hatalar

**Hata 1: threadIdx.x'i satır indisine bağlamak.** Belirti: aynı çekirdek beklenenden 3-5 kat yavaş. Neden: satır öncelikli dizide `a[threadIdx.x * n + y]` warp'ı *n* adımlı okumaya iter; her iş parçacığı ayrı sektör ister (*k* = 32). Düzeltme: en hızlı değişen indis (`threadIdx.x`) dizinin en içteki boyutuna gitsin; gerekmezse diziyi ya da ızgarayı yeniden düzenle.

**Hata 2: paylaşımlı karoda sütun okurken dolguyu unutmak.** Belirti: paylaşımlı bellekli sürüm beklenenden yavaş; `ncu` paylaşımlı okumada banka çatışması gösterir. Neden: `karo[32][32]` sütunu 32 yollu çatışmadır (`gcd(32,32) = 32`). Düzeltme: `karo[32][33]`. Genel kural: satır uzunluğu *d* için `gcd(d, 32) = 1` olsun. float64'te kelime 8 bayttır; kuralı yeniden türet.

**Hata 3: karo döngüsünde ikinci \_\_syncthreads()'i atlamak.** Belirti: sonuç çoğu çalıştırmada doğru, bazen yanlış; hata boyuta ve GPU'ya göre değişir. Neden: hızlı warp bir sonraki karoyu yazarken yavaş warp eski karoyu hâlâ okur (yarış durumu). Düzeltme: iki engel de zorunlu; ikisini de bütün iş parçacıklarının geçtiği yere koy (koşullu dalın içine değil). Doğrulamayı birden çok boyutla yap.

**Hata 4: L2'ye sığan veriyle DRAM bant genişliği ölçmek.** Belirti: ölçülen hız tepe değeri aşar (bu makinede 32 MiB kopyada 2082,1 GB/s). Neden: tekrarlanan çağrılar 48 MiB L2'den beslenir. Düzeltme: çalışma kümesini L2'nin birkaç katı seç (burada 256 MiB ve 1 GiB); küçük çekirdekte başlatma yükünü de ayır.

**Hata 5: sabit belleği iş parçacığına göre değişen tablo için kullanmak.** Belirti: "hızlı bellek" kullanılan çekirdek on kat yavaşlar. Neden: warp'taki farklı adresler sıraya girer (Best Practices §10.2.6). Bu makinede 32 farklı adres 38,9 kat yavaşlattı. Düzeltme: warp'ın aynı adresi okuduğu veri için sabit bellek; diğerleri için küresel ya da paylaşımlı bellek.

**Hata 6: yerel belleği hızlı sanmak.** Belirti: çekirdeğe küçük bir dizi (`float tmp[16]`) ekleyince hız düşer. Neden: dizi indisi derleme anında bilinmiyorsa dizi yerel belleğe, yani DRAM'e gider (§2.3.3.4). Düzeltme: indisleri sabit tut (döngüyü aç), diziyi küçült ya da paylaşımlı belleğe al.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Hizalı float32 okumada warp'ın adımı *s* = 4. İstek başına kaç sektör taşınır ve verim kaçtır?

a) 4 sektör, verim 1

b) 8 sektör, verim 0,5

c) 16 sektör, verim 0,25

d) 32 sektör, verim 0,125

**Soru 2.** `__shared__ float t[32][48]` dizisinin bir sütununu warp okur. Banka çatışmasının derecesi kaçtır?

a) 1 (çatışma yok)

b) 16

c) 32

d) 48

**Soru 3.** *n* = 1024, *T* = 16 karo matris çarpımı. Küresel bellekten kaç eleman okunur?

a) 2*n*³/*T* = 134 217 728

b) 2*n*³ = 2 147 483 648

c) 2*n*² = 2 097 152

d) 2*n*³/*T*² = 8 388 608

**Soru 4.** Hangi veri `__constant__` bellek için en uygundur?

a) Her iş parçacığının kendi pikseline göre indislediği 256 elemanlı renk tablosu

b) Çekirdeğin yazdığı ara sonuçlar

c) 1 MiB'lik ağırlık matrisi

d) Bütün iş parçacıklarının aynı sırayla okuduğu 65 evrişim katsayısı

**Soru 5.** Bu makinede *T* = 32 karo çarpım, *T* = 16'dan yavaş çıktı. En iyi açıklama hangisi?

a) *T* = 32 daha çok küresel okuma yapar

b) 1024 iş parçacıklı blokta SM'e tek blok sığar; doluluk 0,667'ye düşer

c) *T* = 32'de paylaşımlı bellek 48 KiB sınırını aşar

d) *T* = 32'de `As[ty][k]` okuması 32 yollu banka çatışması yapar

### Kendin yap

1. **Kaynağa bakmadan yaz.** `transpoz_karo`'yu *n*'nin 32'ye bölünmediği durum için yaz (ör. 1000×1500, dikdörtgen). İki yarıda da sınır denetimi gerekir. Test: `cp.array_equal(B, A.T)`. **Cevap:** Izgara (⌈*W*/32⌉, ⌈*H*/32⌉). Okuma yarısında `if (x < W && y + j < H)` ile `karo[ty+j][tx] = a[(y+j)*W + x]`. Yazma yarısında hedefin genişliği *H*'dir: `x = blockIdx.y*32 + tx`, `y = blockIdx.x*32 + ty`, `if (x < H && y + j < W) b[(y+j)*H + x] = karo[tx][ty+j]`. `__syncthreads()` denetimlerin dışında kalmalı; yoksa sınır bloklarında kilitlenme olur.
2. **Formülü genelle.** Eleman boyu *e* bayt (*e* 32'yi böler) için hizalı adımlı okumada *k*(*s*)'yi ve verimi türet. float64 (*e* = 8) ve uint8 (*e* = 1) için tablo yap. **Cevap:** Warp 32*e* yararlı bayt ister. Ardışık adres farkı *es*. Durum *es* ≥ 32: her iş parçacığı ayrı sektördedir, *k* = 32. Durum *es* ≤ 32: boşluk yoktur ve *k* = ⌊31*es*/32⌋ + 1. 31*es*/32 = *es* − *es*/32. *es* < 32 ise 0 < *es*/32 < 1, taban *es* − 1, *k* = *es*. *es* = 32 ise *k* = 31 + 1 = 32 = *es*. Birleşik: *k* = min(*es*, 32). Verim 32*e*/(32*k*) = *e*/min(*es*, 32). float32 için 1/min(*s*, 8) çıkar (3. bölüm). float64: *k* = 8 min(*s*, 4), verim 1/min(*s*, 4); verim *s* = 4'te tabana iner. uint8: *s* = 1'de *k* = 1, verim 1 ama warp yalnız 32 bayt taşır; *s* ≥ 32'de verim 1/32.
3. **Bozup ölç.** `matmul_karo`'dan ikinci `__syncthreads()`'i sil, *n* = 2048 ve *n* = 1000 ile 20 kez çalıştır, en büyük göreli hatayı kaydet. Sonra karo yükleme satırında `Bs[ty][tx]` yerine `Bs[tx][ty]` yazıp (ve iç döngüyü `Bs[tx][k]` yapıp) süreyi ölç; çatışma derecesini hesapla. **Cevap:** Engel silinince hata bazı çalıştırmalarda 10⁻⁴'ü aşar, bazılarında aşmaz: yarış zamanlamaya bağlıdır. Tek çalıştırmanın geçmesi doğruluk kanıtı değildir. İkinci değişiklikte iç döngü `Bs[tx][k]`'yı okur; kelime *T*·*tx* + *k*. *T* = 32: warp'ta 32 farklı *tx* var, derece `gcd(32,32) = 32`. *T* = 16: warp iki *ty* satırını kapsar ama *tx* yalnız 16 değer alır; aynı *tx*'li iki iş parçacığı aynı kelimeyi okur (yayın). 16 *tx* + *k* yalnız 2 bankaya düşer, her bankaya 8 farklı kelime: derece 8. Süre belirgin artar; burada paylaşımlı bellek darboğazdır, transpozdaki gibi gizlenmez. `Bs[T][T+1]` dolgusu çatışmayı kaldırır.

**Yazı fikri.** Başlık: "Aynı bayt, farklı süre: GPU'da birleştirilmiş erişim". Üç şekil: (1) Şekil 2 gibi sektör çubukları, (2) bu makinenin gecikme merdiveni, (3) adımlı okuma eğrisi ve 2/(min(*s*, 8) + 1) modeli.

## Konu 4: Akışlar, eşzamansız kopya ve CUDA Graphs

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 0002).** `topla<<<g, b>>>(...)` satırından hemen sonra CPU'da saati okursan ne ölçersin?

**Soru 2 (Ders 0001).** 64 Mi elemanlı float32 dizide `y = sin(x)` bellek sınırlı mı, hesap sınırlı mı?

**Soru 3.** Soru 3 (Aşama 3, Ders 0028): Sayfa kilitli (pinned) bellek neden sayfalı (pageable) bellekten hızlı kopyalanır? `non_blocking=True` ile GPU'dan CPU'ya kopyada sonucu ne zaman okuyabilirsin?

### Neden gerekli

Bir video çıkarım hattını düşün. Her kare üç iş geçirir: ana bellekten GPU'ya kopya (H2D), ön işleme ve model (hesap), sonucun geri kopyası (D2H). Bu işler sırayla yapılırsa GPU kopya sırasında boşta kalır. Kopya motoru da hesap sırasında boşta kalır. İki birim de yarı zamanında çalışır.

İkinci sorun küçük işlerde çıkar. Batch 1'de bir CNN onlarca küçük çekirdek başlatır. Her başlatma CPU'da birkaç mikrosaniye sürer. Çekirdek GPU'da bundan kısa sürerse GPU, CPU'yu bekler. Hızlı GPU, yavaş Python döngüsünün arkasında boşta kalır.

Bu dersin iki aracı bu iki sorunu çözer:

- **Akış (stream):** bağımsız işleri ayrı kuyruklara koyar. Kopya bir kuyrukta, hesap başka kuyrukta koşar; ikisi örtüşür (overlap).
- **CUDA Graphs:** çekirdek dizisini bir kez kaydeder. Sonra bütün diziyi tek çağrıyla yeniden oynatır. CPU başlatma yükü bir kez ödenir.

Gerçek sistemlerde (DeepStream, TensorRT çalışma zamanı, Triton) bu iki teknik her yerdedir. Modül 4 ve 5'teki dağıtım derslerinde aynı kavramları yeniden göreceksin.

### Sezgi

Bir akışı bir sıra (kuyruk) gibi düşün. Aynı sıradaki işler sırayla yapılır. Farklı sıralardaki işler arasında sıra yoktur. GPU'da üç ayrı donanım birimi vardır: kopya motoru (copy engine, DMA), SM'ler (hesap) ve varsa ikinci kopya motoru. İşler farklı birimlerde ve farklı sıralardaysa aynı anda yürür.

Şekil 1, elle örneğin sayılarıyla (parça başına H2D 2 ms, hesap 3 ms, D2H 2 ms; 4 parça) üç çizelgeyi gösterir. Seri hatta bir anda yalnız bir birim çalışır. Hatta (pipeline) birimler aynı anda çalışır; süre en yavaş aşamaya yaklaşır.

![Seri, iki motorlu ve tek motorlu hat zaman çizelgesi](gorsel/k4-sek-01.png)

*Şekil 1. Aynı iş üç biçimde. Mavi: H2D kopya, turuncu: hesap (K), yeşil: D2H kopya. Seri: 28 ms. İki kopya motorlu hat: 16 ms; SM sürekli doludur (darboğaz hesap). Tek kopya motorunda H2D ve D2H aynı birimi paylaşır; önce bütün H2D'ler, sonra bütün D2H'ler verilirse (genişlik önce sıra) süre yine 16 ms'dir. Bu makinedeki RTX 5070 Ti tek kopya motoru bildirir (kodun 1. bölümü).*

Şekil 2 ikinci sorunu gösterir. Eager çalışmada CPU her çekirdeği tek tek başlatır. Başlatma çekirdekten uzunsa GPU iki çekirdek arasında bekler. CUDA Graph'ta CPU tek bir "graf başlat" çağrısı verir; çekirdekler GPU'da arka arkaya koşar.

![Eager başlatma ile CUDA Graph başlatmasının karşılaştırması](gorsel/k4-sek-02.png)

*Şekil 2. Başlatma yükü. Üstte eager: her çekirdek 5 birimlik CPU başlatmasından sonra gelir; GPU çekirdeği 2 birimde biter ve 3 birim boş bekler. Altta CUDA Graph: tek başlatma, sonra çekirdekler arada küçük bir boşlukla ardışık koşar. Sayılar örnektir; bu makinedeki ölçüm kodun 8. bölümündedir.*

### Matematik: adım adım

#### 1. Akış ve sıra kuralı

**Tanım.** CUDA akışı (stream), ana makinenin (host) cihaza (device) verdiği işlerin sıralı kuyruğudur. CUDA Programming Guide (§2.5, Asynchronous Execution) akışı, işlerin verildiği sırayla yürütüldüğü bir dizi olarak tanımlar. PyTorch belgesi de aynı şeyi söyler: akış, belirli bir cihaza ait doğrusal bir yürütme dizisidir (CUDA semantics, "CUDA streams").

Kuralı biçimsel yazalım. *X* ve *Y* iki işlem (çekirdek, kopya, olay kaydı) olsun. `X ≺ Y`, "*Y*, *X* bittikten sonra başlar" demektir.

![Türetme kartı: 1. Akış ve sıra kuralı](gorsel/k4-tur-01.png)

*Türetme kartı: Akış ve sıra kuralı (adımlar numaralı).*

**Varsayılan akış.** Akış belirtmeden verilen iş varsayılan akışa (default stream, NULL stream, akış 0) gider. Programming Guide §2.5.6 iki tür akış ayırır:

- **Bloklu akış (blocking stream):** `cudaStreamCreate()` ile yaratılan akış varsayılan olarak bloklu akıştır.
- **Bloksuz akış (non-blocking stream):** `cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking)` ile yaratılır.

Eski (legacy) varsayılan akış bloklu bir akıştır ve kendisine iş verildiğinde bütün öteki bloklu akışlarla eşzamanlanır (§2.5.6.1). Sonuç (§2.5.8, Implicit Synchronization): iki farklı akıştaki işlemin arasına varsayılan akışa verilen bir işlem girerse, akışlar bloksuz değilse bu iki işlem örtüşemez. Biçimsel olarak: *X* bloklu *A*'da, sonra *N* varsayılan akışta, sonra *Y* bloklu *B*'de verildiyse `X ≺ N ≺ Y`, yani geçişlilikle `X ≺ Y`. Kodun 2. bölümü bunu ölçer: iki 20 ms'lik çekirdek bloklu iki akışta ~20 ms sürer; araya varsayılan akışta boş bir çekirdek girince ~40 ms sürer; bloksuz akışlarda yine ~20 ms.

Üçüncü seçenek iş parçacığı başına varsayılan akıştır (per-thread default stream, §2.5.6.2). `nvcc --default-stream per-thread` ile derlenirse her ana makine iş parçacığı kendi bağımsız varsayılan akışını alır; bu akış öteki akışlarla örtük eşzamanlanmaz.

**PyTorch'ta.** Her cihazın kendi varsayılan akışı vardır; sıradan PyTorch kodu hep onu kullanır (CUDA semantics). `torch.cuda.Stream()` yeni bir akış verir. Kodun 2. bölümündeki son satır bu akışların eski varsayılan akışla eşzamanlanıp eşzamanlanmadığını ölçer: bu makinede eşzamanlanmadılar, bloksuz akış gibi davrandılar.

> **Sonuç: sıra kuralı.** Aynı akış: sıralı. Farklı akış: sırasız (eşzamanlı olabilir). Eski varsayılan akış bütün bloklu akışlarla eşzamanlanır; araya girerse örtüşmeyi bozar.

#### 2. Sayfa kilitli bellek ve `cudaMemcpyAsync`

Sayfalı ve sayfa kilitli belleğin farkını Aşama 3, Ders 0028 anlattı ([Performans: GPU ölçümü ve torch.compile](../../asama-3/lessons/0028-performans-torch-compile.html), Bölüm 6). Burada yalnız akışla ilişkisini kuruyoruz.

- **Ayırma.** Sayfa kilitli (page-locked) ana bellek `cudaMallocHost(&p, bayt)` ya da `cudaHostAlloc` ile ayrılır, `cudaFreeHost(p)` ile bırakılır. PyTorch karşılığı `torch.empty(..., pin_memory=True)` ya da `t.pin_memory()`.
- **Eşzamansız kopya.** `cudaMemcpyAsync(hedef, kaynak, bayt, tür, akış)` kopyayı verilen akışa koyar ve hemen döner. `cudaMemcpy` ise kopya bitene kadar CPU'yu bekletir ve varsayılan akışı kullanır.
- **Koşul.** Programming Guide §2.5.2.3: CPU belleği içeren eşzamansız kopyalarda ana makine tamponları sayfa kilitli (pinned, page-locked) olmalıdır. Değilse kopya eşzamanlı davranışa döner ve öteki işlerle örtüşmez. Best Practices Guide §10.1.2 de eşzamansız sürümün sayfa kilitli bellek *gerektirdiğini* yazar.
- **Bedel.** Best Practices Guide §10.1.1: sayfa kilitli bellek aşırı kullanılmamalıdır; kıt bir kaynaktır ve fazlası sistemin genel başarımını düşürür.

PyTorch'ta `x.to("cuda", non_blocking=True)` ve `y.copy_(x, non_blocking=True)`, `cudaMemcpyAsync`'in karşılığıdır. Kopya o anki akışa (`torch.cuda.current_stream()`) girer.

#### 3. Kopya ile hesabın örtüşmesi için üç koşul

Kaynakları birleştirince örtüşme için üç koşul çıkar. Biri eksikse örtüşme olmaz.

![Türetme kartı: 3. Kopya ile hesabın örtüşmesi için üç koşul](gorsel/k4-tur-02.png)

*Türetme kartı: Kopya ile hesabın örtüşmesi için üç koşul (adımlar numaralı).*

Ayrıca işler gerçekten bağımsız olmalıdır. Parça *i*'nin hesabı parça *i*'nin kopyasını bekler; ama parça *i* + 1'in kopyası parça *i*'nin hesabıyla aynı anda yürüyebilir. Bu yüzden veri parçalara bölünür.

> **Sonuç: üç koşul.** (1) sayfa kilitli ana bellek, (2) farklı ve varsayılan olmayan akışlar, araya varsayılan akış işi girmeden, (3) `asyncEngineCount` ≥ 1. Bu makinede değer: kodun 1. bölümü.

#### 4. Olaylar: zaman ölçümü ve akışlar arası bağımlılık

**Olay (event)**, akışa konan bir işarettir. `cudaEventRecord(e, A)` olayı akış *A*'ya koyar (Programming Guide §2.5.3.2). Olay, *A*'da kendinden önce verilen bütün işler bitince "tamamlanır".

- **Zaman ölçümü (§2.5.3.3).** İki olay *e*₁, *e*₂ aynı akışa bir işin önüne ve arkasına konur. Akış eşzamanlandıktan sonra `cudaEventElapsedTime(&ms, e1, e2)` aradaki GPU süresini milisaniye olarak verir. Süre GPU zaman çizgisinden okunur; CPU'nun ne zaman döndüğünden etkilenmez.
- **Bağımlılık (§2.5.7).** `cudaStreamWaitEvent(B, e)` çağrısından *sonra* *B*'ye verilen bütün işler, *e* tamamlanana kadar bekler. CPU beklemez; bekleme GPU'da olur.

**Önerme.** *X* akış *A*'ya verildi, sonra *e* *A*'ya kaydedildi, sonra *B* *e*'yi bekledi, sonra *Y* *B*'ye verildi. O zaman `X ≺ Y`.

**İspat.** (i) Akış içi sıra kuralından (Bölüm 1, adım 1) `X ≺ e`: olay, *A*'da kendinden önce verilen her iş bitince tamamlanır. (ii) `cudaStreamWaitEvent` tanımından (§2.5.7) `e ≺ Y`: *Y*, bekleme çağrısından sonra *B*'ye verildi. (iii) Geçişlilikten `X ≺ Y`. `∎`

Bekleme olmazsa (ii) yoktur; *X* ile *Y* arasında sıra kalmaz. Kodun 3. bölümü bunu gösterir: üretici çekirdek 20 ms bekleyip `x = 42` yazar; tüketici `y = x` okur. Bekleme yokken tüketici eski değeri (0) okur; bekleme varken 42 okur.

PyTorch karşılıkları: `e = torch.cuda.Event(enable_timing=True)`, `e.record(akis)`, `e1.elapsed_time(e2)`, `akis.wait_event(e)`. Kısayol: `B.wait_stream(A)`, *A*'ya bir olay kaydeder ve *B*'yi onu bekletir.

#### 5. PyTorch akış API'si ve `record_stream`

Temel kalıp şöyledir:

```
yan = torch.cuda.Stream()                        # yeni akış
yan.wait_stream(torch.cuda.current_stream())     # A'yı üreten iş bitmeden başlama
with torch.cuda.stream(yan):                     # bu blokta verilen işler 'yan' akışına gider
    toplam = A.sum()
A.record_stream(yan)                             # A'nın belleği yan akışın işi bitmeden yeniden kullanılmasın
torch.cuda.current_stream().wait_stream(yan)     # 'toplam'ı okumadan önce yan akışı bekle
```

Her satırın gerekçesi:

- `wait_stream`: *A* varsayılan akışta üretildi. Yan akış onu okumadan önce üretimin bitmesi gerekir (Bölüm 4, önerme).
- `record_stream`: PyTorch önbellekli bellek ayırıcı (caching allocator) kullanır. Ayırıcı bir tensörün yalnız yaratıldığı akışı bilir. `del A` sonrası bellek, yaratıldığı akışta hemen yeniden verilebilir; oysa yan akış hâlâ okuyor olabilir. `record_stream(yan)` tensörü yan akışın kullandığı diye işaretler; tensör serbest bırakıldığında, o anda yan akışta kuyrukta olan bütün işler bitene kadar bellek başka tensöre verilmez (`torch.Tensor.record_stream` belgesi). Ölçüt işaretin anı değil, serbest bırakmanın (`del A`) anıdır. Belge bunun yan akış hesabıyla yarışabileceğini ve belleğin bazen beklenenden geç geri kazanılacağını da yazar. Seçenek: tensörü serbest bırakmadan önce yan akışı yaratıldığı akışa eşzamanla.
- `non_blocking=True`: Bölüm 2'deki eşzamansız kopyadır; kaynak sayfa kilitli bellekte olmalı.

#### 6. Parça parça kopya-hesap hattının süresi (ispat)

**Kurulum.** Veri *n* eşit parçaya bölünür. Her parça üç aşamadan geçer: *j* = 1 (H2D), *j* = 2 (hesap), *j* = 3 (D2H). Parça başına aşama süreleri *t*₁ = *h*, *t*₂ = *k*, *t*₃ = *d*. Bütün dizi için süreler `t_H = nh`, `t_K = nk`, `t_D = nd`.

**Varsayımlar.** (V1) Her aşamanın kendi donanım birimi vardır ve birim bir anda tek parça işler (iki kopya motoru: H2D motoru, SM'ler, D2H motoru). (V2) Parçalar her aşamaya 1, 2, …, *n* sırasıyla girer. (V3) Bir parça bir aşamaya, önceki aşaması bitince ve birim boşalınca hemen girer (yeterli akış var, araya başka iş girmez). (V4) Süreler sabittir; başlatma yükü yoktur.

*F*(*i*, *j*), parça *i*'nin aşama *j*'yi bitirdiği an olsun. V1-V3'ten özyineleme:

![Formül: F(i, j) = \max\big(F(i-1, j),\; F(i, j-1)\big) + t_j, \qquad F(0, j) = F(i, 0) = 0](gorsel/k4-form-01.png)

Birinci terim: birim *j*, parça *i* − 1'i bitirmeden boşalmaz (V1, V2). İkinci terim: parça *i*, aşama *j* − 1'i bitirmeden aşama *j*'ye giremez.

**Önerme.** `S_j = Σ_(l≤j) t_l` ve `μ_j = max_(l≤j) t_l` olsun. O zaman *F*(*i*, *j*) = *S*ⱼ + (*i* − 1) *μ*ⱼ.

**İspat** (*i* + *j* üzerinden tümevarım).

![Türetme kartı: 6. Parça parça kopya-hesap hattının süresi (ispat)](gorsel/k4-tur-03.png)

*Türetme kartı: Parça parça kopya-hesap hattının süresi (ispat) (adımlar numaralı).*

**Sonuç.** Toplam süre *T*ₙ = *F*(*n*, 3):

![Formül: T_n = h + k + d + (n-1)\max(h, k, d) = \frac{t_H + t_K + t_D}{n} + \frac{n-1}{n}\max(t_H, t_K, t_D).](gorsel/k4-form-02.png)

İkinci eşitlik `h = t_H/n` gibi yazmaktan çıkar. Seri süre `T_(seri) = t_H + t_K + t_D`. *n* → ∞ iken `T_n → max(t_H, t_K, t_D)`: hat en yavaş aşamanın hızına iner. Kazancın üst sınırı:

![Formül: \frac{T_{\text{seri}}}{T_\infty} = \frac{t_H + t_K + t_D}{\max(t_H, t_K, t_D)} \le 3.](gorsel/k4-form-03.png)

**Kaynakla karşılaştırma.** Best Practices Guide §10.1.2 iki aşamalı durum (kopya `t_T`, çalışma `t_E`) için kaba tahmin verir: `t_E > t_T` ise kademeli sürüm yaklaşık `t_E + t_T/n_(akış)`; `t_T > t_E` ise `t_T + t_E/n_(akış)`; seri sürüm `t_E + t_T`. Bizim formülde iki aşama koy (`t_1 = t_T/n`, `t_2 = t_E/n`, `t_E ≥ t_T`): `T_n = (t_T + t_E)/n + (n − 1)t_E/n = t_E + t_T/n`. Rehberin tahminiyle aynıdır (rehberde parça sayısı akış sayısına eşittir).

**Tek kopya motoru.** `asyncEngineCount` = 1 ise H2D ve D2H aynı birimi paylaşır; V1 bozulur ve özyineleme geçerli olmaz. Yine de iki alt sınır kesindir:

![Türetme kartı: 6. Parça parça kopya-hesap hattının süresi (ispat)](gorsel/k4-tur-04.png)

*Türetme kartı: Parça parça kopya-hesap hattının süresi (ispat) (adımlar numaralı).*

Böylece *T* ≥ max(*n*(*h* + *d*), *h* + *nk* + *d*). Gerçek süre, kopyaların motora hangi sırayla girdiğine bağlıdır.

**Verme sırası.** Ek varsayım (V5): tek kopya motoru kopyaları, akışlardan bağımsız olarak, verildikleri sırayla yürütür (ilk giren ilk çıkar, FIFO). Programming Guide'ın §2.5 sayfası bunu açıkça yazmaz; kodun 5. bölümündeki zaman çizelgesi (Şekil 4) bu makinede bu davranışı gösterir. Hattı üç akışla kuralım: H2D akışı, hesap akışı, D2H akışı. Parça *i*'nin hesabı H2D'sinin bitiş olayını, D2H'si hesabının bitiş olayını bekler (Bölüm 4). Hesaplar tek akışta olduğu için SM'de sırayla yürür. İki verme sırasını karşılaştıralım.

**İki akış da yeter.** Hattı iki akışla da kurabiliriz: kopya akışı (H2D ve D2H) ve hesap akışı. Genişlik önce sırada kopya akışının sırası *H*₁, …, *H*ₙ, *D*₁, …, *D*ₙ olur; bu, üç akıştaki motor kuyruğunun aynısıdır. Önerme B iki akışta da geçerlidir. Derinlik önce sırada kopya akışında *D*ᵢ, *H*ᵢ₊₁'den önce gelir; Önerme A'nın sonucu V5 olmadan, yalnız akış içi sıra kuralından (Bölüm 1) çıkar. Üçüncü akış (ayrı D2H akışı) yalnız iki kopya motorlu GPU'da kazandırır: orada D2H, H2D ile aynı anda yürüyebilir; aynı akışta olsalardı akış içi sıra bunu engellerdi. Kodun 5. bölümü iki düzeni de ölçer.

- **Derinlik önce (depth-first):** parça parça verilir: *H*₁, *K*₁, *D*₁, *H*₂, *K*₂, *D*₂, …. Motorun kuyruğu *H*₁, *D*₁, *H*₂, *D*₂, … olur.
- **Genişlik önce (breadth-first):** aşama aşama verilir: önce *H*₁, …, *H*ₙ, sonra *K*₁, …, *K*ₙ, sonra *D*₁, …, *D*ₙ. Motorun kuyruğu *H*₁, …, *H*ₙ, *D*₁, …, *D*ₙ olur.

**Önerme A (derinlik önce, tek motor).** V5 altında *T* = *n*(*h* + *k* + *d*): hiç örtüşme olmaz.

**İspat.** Motorda *D*ᵢ, *H*ᵢ₊₁'den önce gelir (FIFO). *D*ᵢ, *K*ᵢ'nin bitiş olayını bekler; *K*ᵢ de *H*ᵢ'ninkini bekler (Bölüm 4). Yani *H*ᵢ₊₁, *H*ᵢ → *K*ᵢ → *D*ᵢ zinciri bitmeden başlayamaz. Her parça öncekinin tamamen bitmesini bekler; süre *n*(*h* + *k* + *d*)'dir, seri süreyle aynı. `∎`

**Önerme B (genişlik önce, tek motor).** V5 altında ve hesaplar tek akışta (sırayla) yürürse

![Formül: T = \max\big(n(h+d),\; h + nk + d,\; h + k + nd,\; nh + k + d\big).](gorsel/k4-form-04.png)

**İspat.**

![Türetme kartı: 6. Parça parça kopya-hesap hattının süresi (ispat)](gorsel/k4-tur-05.png)

*Türetme kartı: Parça parça kopya-hesap hattının süresi (ispat) (adımlar numaralı).*

**Sonuç.** *k* ≤ (*n* − 1) min(*h*, *d*) ise son iki terim *n*(*h* + *d*)'yi geçmez: *h* + *k* + *nd* ≤ *nh* + *nd* ⇔ *k* ≤ (*n* − 1)*h*; *nh* + *k* + *d* ≤ *nh* + *nd* ⇔ *k* ≤ (*n* − 1)*d*. O zaman *T* = max(*n*(*h* + *d*), *h* + *nk* + *d*), yani alt sınıra eşittir: genişlik önce sıra tek motorda en iyi çizelgeyi verir. Derinlik önce sıra ise hiç kazanç vermez. Aynı iş, yalnız verme sırası değişince seriden en iyiye geçer.

> **Sonuç: hat süresi.** İki kopya motoru: *T*ₙ = *h* + *k* + *d* + (*n* − 1) max(*h*, *k*, *d*) (kesin, V1-V4 altında). Tek motor: *T* ≥ max(*n*(*h* + *d*), *h* + *nk* + *d*); genişlik önce sıra bu sınıra ulaşır (*k* ≤ (*n* − 1) min(*h*, *d*) iken), derinlik önce sıra seri kalır. Parça sayısı arttıkça süre darboğaza iner; ama her parça başlatma yükü ekler (V4 bozulur).

#### 7. Video hattında çift tampon

Video hattında aşamalar: kare kopyası (*c*), ön işleme (*p*), çıkarım (*m*). İki akış kur: *ön işleme akışı* kopya ve ön işlemeyi yapar; *çıkarım akışı* modeli koşar. Kare *i* + 1 hazırlanırken kare *i*'nin çıkarımı yürür. Bölüm 6'daki önerme iki aşamayla (*t*₁ = *c* + *p*, *t*₂ = *m*) uygulanır: *N* kare için

![Formül: T_N = (c + p) + m + (N-1)\max(c + p,\; m), \qquad T_{\text{seri}} = N(c + p + m).](gorsel/k4-form-05.png)

Not: ön işleme de SM'lerde koşar. Çıkarım SM'leri doldurursa ikisi aynı birimi paylaşır ve V1 yalnız kopya kısmı için doğrudur. Kazancın garanti olan kısmı, darboğaz GPU'dayken kopyanın gizlenmesidir. CPU işleri GPU'dan yavaş veriyorsa akış kazandırmaz; hat CPU'da tıkanır (Bölüm 8). GPU tarafında çekirdek başına gönderim yükü büyükse ölçülen süre formülün de üstüne çıkar (kodun 7. bölümü).

**Neden iki tampon yeter?** Ön işleme akışı kare *i*'yi tampon `i mod 2`'ye (tampon 0 ya da tampon 1) yazar. Çıkarım akışı aynı tampondan okur. İki kural gerekir:

![Türetme kartı: 7. Video hattında çift tampon](gorsel/k4-tur-06.png)

*Türetme kartı: Video hattında çift tampon (adımlar numaralı).*

İki kural birlikte her tamponu "yaz, oku, yaz, oku" sırasına sokar. Tek tamponla ön işleme kare *i* + 1'i, çıkarım kare *i*'yi bitirmeden yazamazdı; örtüşme kalmazdı. İki tamponla bir tampon yazılırken öteki okunur. Şekil 3 elle örneği gösterir.

![Çift tampon ile ön işleme ve çıkarımın örtüşmesi](gorsel/k4-sek-03.png)

*Şekil 3. Çift tampon, *c* + *p* = 2 ms, *m* = 3 ms, 4 kare. Aşağı oklar `ev_hazir` (tampon doldu), yukarı oklar `ev_bos` (tampon boşaldı). Kare 2, tampon 0'ın boşalmasını (t = 5) bekler. Darboğaz çıkarım olduğu için ön işleme akışında boşluk vardır; toplam 2 + 3 + 3·3 = 14 ms. Seri 20 ms.*

#### 8. Çekirdek başlatma yükü

*n* küçük çekirdek düşün. CPU'nun bir çekirdeği başlatması `c_L`, GPU'da yürümesi *g* sürsün. Başlatma eşzamansızdır: CPU çekirdeği kuyruğa koyar ve devam eder.

![Türetme kartı: 8. Çekirdek başlatma yükü](gorsel/k4-tur-07.png)

*Türetme kartı: Çekirdek başlatma yükü (adımlar numaralı).*

Bu, küçük batch'te CPU'nun neden darboğaz olduğunu açıklar. Python'da her PyTorch işlemi ayrıca dağıtım (dispatch) yükü ekler; `c_L` çıplak CUDA başlatmasından büyüktür.

#### 9. CUDA Graphs: yakalama, örnekleme, yeniden oynatma

Programming Guide §4.2: graf, yürütülmesinden ayrı tanımlanır; kurulumun büyük kısmı önceden yapıldığı için CPU başlatma maliyeti akışa göre düşer. Graf ile iş verme üç aşamadır: tanım (definition), örnekleme (instantiation), yürütme (execution).

1. **Tanım.** Graf, düğümleri (çekirdek, kopya, bellek ayarı) ve kenarları (bağımlılık) olan bir yönlü çevrimsiz graftır. İki yolla kurulur: düğümleri API ile tek tek ekleyerek ya da **akış yakalama** (stream capture) ile. `cudaStreamBeginCapture(s)` ile `cudaStreamEndCapture(s, &graf)` arasında akışa verilen işler yürütülmez; grafa kaydedilir.
2. **Örnekleme.** `cudaGraphInstantiate(&gexec, graf, ...)` grafı denetler ve yürütülebilir graf (`cudaGraphExec_t`) üretir. Kurulum maliyeti burada bir kez ödenir.
3. **Yürütme.** `cudaGraphLaunch(gexec, s)` bütün grafı tek çağrıyla akışa koyar. İstenen kadar tekrarlanır.

**Yakalama kuralları (§4.2).** Yakalanan bir akışı eşzamanlamak ya da durumunu sorgulamak geçersizdir. Bağlamdaki bir akış yakalanırken, bloksuz yaratılmamış akışlar varken eski varsayılan akışı kullanmak geçersizdir. Akışlar arası bağımlılık `cudaEventRecord` ve `cudaStreamWaitEvent` ile yakalanabilir; çatallanan akışlar `cudaStreamEndCapture`'dan önce asıl akışa yeniden katılmalıdır.

**Sabit adres ve sabit şekil koşulu.** Yakalama sırasında her çekirdek düğümü, parametrelerini o anki değerleriyle kaydeder: ızgara ve blok boyutu, işaretçiler (bellek adresleri), skaler argümanlar. Yeniden oynatma bu değerleri aynen kullanır. Sonuçlar:

- Girdi her oynatmada *aynı adreste* olmalı. Yeni veri bu adrese kopyalanır (`statik_giris.copy_(yeni)`). Python adını yeni tensöre bağlamak grafı değiştirmez (kodun 10. bölümü).
- Şekil sabit olmalı. Batch boyutu değişirse ızgara boyutu ve bellek boyutu değişir; yeni şekil için ayrı graf yakalanır.
- Graf içi dallanma CPU'da karar verilerek yapılamaz; yakalama sırasında alınan dal kaydedilir.

Programming Guide §4.2 grafı yeniden örneklemeden güncellemeye de izin verir: `cudaGraphExecUpdate` ile düğüm parametreleri (çekirdek parametreleri, bellek adresleri) değişebilir; ama güncelleyen grafın topolojisi özgün grafla aynı olmalıdır. Güncelleme sonraki başlatmada etkili olur. PyTorch'un `CUDAGraph` sınıfı bu yolu kullanmaz; sabit adres kuralını uygular.

Aynı akışın CUDA C++ biçimi aşağıdadır. **Bu makinede çalıştırılmadı**: `nvcc` kurulu değil. Derleme komutu: `nvcc -O2 -o graf graf.cu`. Eşdeğeri bu makinede PyTorch ile kodun 8. ve 9. bölümünde ölçüldü.

```
// graf.cu — n küçük çekirdeği yakala, örnekle, oynat (bu makinede derlenmedi: nvcc yok)
__global__ void artir(float* x) { x[0] += 1.0f; }

int main() {
    float* x;  cudaMalloc(&x, sizeof(float));  cudaMemset(x, 0, sizeof(float));
    cudaStream_t s;  cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);   // bloksuz akış
    cudaGraph_t graf;  cudaGraphExec_t gexec;

    cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal);   // 1. tanım: yakalamayı başlat
    for (int i = 0; i < 2000; ++i) artir<<<1, 1, 0, s>>>(x);   //    çekirdekler çalışmaz, kaydedilir
    cudaStreamEndCapture(s, &graf);                           //    graf hazır

    cudaGraphInstantiate(&gexec, graf, 0);                    // 2. örnekleme (CUDA 12+ imzası)
    cudaGraphLaunch(gexec, s);                                // 3. yürütme: 2000 çekirdek, tek çağrı
    cudaStreamSynchronize(s);

    cudaGraphExecDestroy(gexec);  cudaGraphDestroy(graf);
    cudaStreamDestroy(s);  cudaFree(x);
    return 0;
}
```

#### 10. PyTorch'ta CUDA Graphs

PyTorch iki arayüz verir (CUDA semantics, "CUDA Graphs" bölümü):

- **`torch.cuda.CUDAGraph`**: graf nesnesi. `replay()` grafı oynatır.
- **`torch.cuda.graph(g)`**: bağlam yöneticisi. İçinde verilen CUDA işini yakalar. Yakalanan akışa verilen iş GPU'da çalışmaz; kaydedilir. Çıkışta graf örneklenir.
- **`torch.cuda.make_graphed_callables`**: verilen her fonksiyon ya da modül için ileri ve geri geçişi ayrı graflar olarak yakalar. Modelin yalnız yakalanabilen parçasını grafa almak (kısmi yakalama) için kullanılır.

Belgenin kuralları ve gerekçeleri:

1. **Isınma yan akışta yapılmalı.** Yakalamadan önce birkaç eager çağrı yapılır. cuDNN algoritma seçimi, bellek ayırma gibi bir kerelik işler yakalamaya girmez.
2. **Girdi ve çıktı tensörleri yaşamalı.** Yakalamada kullanılan girdi ve çıktı tensörlerine uzun ömürlü başvuru tutulur. Oynatma aynı adresleri kullanır.
3. **CPU-GPU eşzamanlaması yasak.** `.item()` gibi CPU'yu GPU ile eşzamanlayan işlemler yasaktır (Bölüm 9'daki yakalama kuralı).
4. **Dinamik şekil ve dinamik denetim akışı yasak.** Veriye bağlı dal için belge `torch.cond()`'u gösterir.
5. **Bellek havuzu.** Yakalama sırasında ayrılan bellek grafa özel bir havuzdan gelir. Havuz, `CUDAGraph` nesnesi ve yakalamada yaratılan bütün tensörler kapsam dışına çıkana kadar yaşar.

Belgenin özeti: grafı oynatmak, eager çalışmanın dinamik esnekliğini çok daha düşük CPU yükü karşılığında bırakır.

#### 11. `torch.compile` "reduce-overhead" ve CUDA Graphs

`torch.compile`'ın modlarını Aşama 3, Ders 0028 anlattı ([Bölüm 8](../../asama-3/lessons/0028-performans-torch-compile.html)). Bağlantı şudur: `torch.compile` API belgesine (sürüm 2.15) göre `mode="reduce-overhead"`, Python yükünü CUDA graflarıyla azaltır ve küçük batch'lerde işe yarar. Bedeli daha çok bellektir. Yük azaltmanın her durumda çalışması garanti edilmez: yalnız girdisini değiştirmeyen (mutate etmeyen), yalnız CUDA işinden oluşan graflarda uygulanır; uygulanmadığı yerler `TORCH_LOGS=perf_hints` ile görülür. `mode="max-autotune"` da GPU'da CUDA graflarını varsayılan olarak açar.

Yani "reduce-overhead", bu derste elle yaptığımız işi (ısınma, yakalama, sabit tampona kopya, oynatma) derleyiciye yaptırır. Aşama 3, Ders 0028'de bu makinede Inductor arka ucunun Triton olmadan çalışmadığı görüldü. Kodun 11. bölümü yalnız CUDA graf sarmalayıcısını kullanan `backend="cudagraphs"`'ı dener.

### Elle örnek

#### Örnek 1: dört parçalık hat

*n* = 4 parça. Parça başına *h* = 2 ms, *k* = 3 ms, *d* = 2 ms.

- **Seri.** *T*ₛₑᵣᵢ = *n*(*h* + *k* + *d*) = 4·7 = 28 ms.
- **İki kopya motoru.** max(*h*, *k*, *d*) = 3. *T*₄ = 2 + 3 + 2 + (4 − 1)·3 = 7 + 9 = 16 ms. Hızlanma 28/16 = 1,75.
- **Özyinelemeyle denetim.** *F*(*i*, 1) = 2*i*: 2, 4, 6, 8. *F*(1, 2) = 2 + 3 = 5; *F*(2, 2) = max(5, 4) + 3 = 8; *F*(3, 2) = max(8, 6) + 3 = 11; *F*(4, 2) = max(11, 8) + 3 = 14. *F*(1, 3) = 5 + 2 = 7; *F*(2, 3) = max(7, 8) + 2 = 10; *F*(3, 3) = max(10, 11) + 2 = 13; *F*(4, 3) = max(13, 14) + 2 = 16. Formülle aynı: 16 ms. Şekil 1'in orta satırı bu sayılardır.
- **Tek kopya motoru, alt sınırlar.** Motor yükü *n*(*h* + *d*) = 4·4 = 16. Hesap yolu *h* + *nk* + *d* = 2 + 12 + 2 = 16. *T* ≥ 16 ms.
- **Tek motor, genişlik önce (Önerme B).** Motor: H1 [0, 2], H2 [2, 4], H3 [4, 6], H4 [6, 8]. SM: K1 [2, 5], K2 [max(5, 4), 8], K3 [8, 11], K4 [11, 14]. Motor D'lere 8'de geçer: D1 [max(8, 5), 10], D2 [max(10, 8), 12], D3 [max(12, 11), 14], D4 [max(14, 14), 16]. Toplam 16 ms. Formül: max(16, 2 + 12 + 2, 2 + 3 + 8, 8 + 3 + 2) = max(16, 16, 13, 13) = 16. Koşul *k* = 3 ≤ (*n* − 1) min(*h*, *d*) = 6 sağlanır; süre alt sınıra eşit. Şekil 1'in alt satırı.
- **Tek motor, derinlik önce (Önerme A).** Motor kuyruğu H1, D1, H2, D2, … Her parça öncekini bekler: 4·7 = 28 ms, seri ile aynı.
- **Tek motor, başka bir kural.** "Motor boşalınca hazır D2H varsa önce onu yap" kuralı (kodda `greedy_1motor`): H1 [0, 2], H2 [2, 4], H3 [4, 6], D1 [6, 8], D2 [8, 10], H4 [10, 12], D3 [12, 14], D4 [15, 17]. Toplam 17 ms. H4 geç başladığı için K4 [12, 15] gecikir; motor 14-15 arası boş kalır. Sezgisel kural en iyisi değildir.

#### Örnek 2: başlatma yükü

*n* = 2000 çekirdek, `c_L = 5` µs, *g* = 2 µs, `c_G = 50` µs, *δ* = 1 µs (varsayım).

- Eager: `T = c_L + g + (n − 1) max(c_L, g) = 5 + 2 + 1999·5 = 10 002` µs ≈ 10,0 ms. GPU'nun meşgul olduğu süre *ng* = 4 ms; GPU zamanın %40'ında çalışır.
- Graf: *T* ≈ 50 + 2000·(2 + 1) = 6 050 µs ≈ 6,05 ms.
- Kazanç: 10,0/6,05 ≈ 1,65. Formül `max(c_L, g)/(g + δ) = 5/3 ≈ 1,67` (büyük *n* sınırı).

#### Örnek 3: çift tampon

*N* = 4 kare, *c* + *p* = 2 ms, *m* = 3 ms. Seri: 4·5 = 20 ms. Hat: 2 + 3 + 3·max(2, 3) = 14 ms. Hızlanma 20/14 ≈ 1,43. Şekil 3: kare 2 tampon 0'a ancak *t* = 5'te yazılabilir, çünkü tampon 0'ı okuyan çıkarım *t* = 5'te biter. Bu bekleme süreyi uzatmaz; darboğaz zaten çıkarımdır.

Kodun 4. bölümü Örnek 1'in sayılarını aynen üretir.

### Kod

Dosya: `asama-8/kod/0004_akislar_cuda_graphs.py`. Ortam: `asama-8/.venv-gpu` (Python 3.12, torch 2.15.0+cu132, CuPy 14.2.0). Çekirdekler CuPy `RawModule` ile NVRTC'de derlenir; `nvcc` gerekmez. Çalıştırma komutu (tek GPU süreci ve bellek kapısı için):

```
python araclar/gpu_calistir.py asama-8/.venv-gpu/Scripts/python.exe asama-8/kod/0004_akislar_cuda_graphs.py
```

Bölümlerin ne yaptığı:

- **1.** `cudaDeviceProp` alanlarını okur: `asyncEngineCount` (üçüncü koşul) ve `concurrentKernels`.
- **2.** `bekle` çekirdeği `clock64()` ile verilen sayıda saat vuruşu bekler. Önce 1 ms'nin kaç vuruş olduğunu ölçer, sonra ~20 ms'lik iki çekirdeği iki akışa verir. Üç durum: bloklu akışlar; araya eski varsayılan akışta (`cp.cuda.Stream.null`) boş çekirdek; bloksuz akışlar. Son satır aynı deneyi `torch.cuda.Stream` ile yapar (`cp.cuda.ExternalStream`, PyTorch akışının işaretçisini sarar).
- **3.** Üretici-tüketici: `wait_event` yokken ve varken `y` değeri.
- **4.** Elle örnek 1: formül, alt sınır, açgözlü çizelge.
- **5.** 256 MiB veri, 8 parça (32 MiB). Önce tüm dizi için `t_H, t_K, t_D`, sonra tek parça için *h*, *k*, *d* olaylarla ölçülür. Sonra sekiz deney: 1 akış (seri); kopya akışı ve hesap akışı (2 akış), derinlik önce ve genişlik önce; parça başına bir akış (8 akış), derinlik önce ve genişlik önce; üç aşama akışı (3 akış), derinlik önce ve genişlik önce; sayfalı bellekle 3 akış genişlik önce. Her parçanın altı olayı (aşama başı ve sonu) Şekil 4'ü çizer. Doğruluk: ilk 4096 eleman CPU'ya alınıp ayrı hesapla karşılaştırılır. Eşik: 2 ve 3 akış genişlik önce süresi, Önerme B formülünün %10 içinde. Hızlanma (seri / genişlik önce) da yazılır, ama eşik ona bağlanmaz: paylaşımlı GPU'da kopya hızı oynar.
- **6.** `wait_stream` ve `record_stream` kalıbı; yan akış toplamı varsayılan akış toplamına eşit olmalı.
- **7.** 16 kare 2160×3840×3 uint8 (4K, sayfa kilitli), ön işleme (HWC→NCHW, /255, 384×640'a yeniden boyutlama, normalleştirme), daha geniş bir CNN (64-256 kanal). Önce kare başına *c*, *p*, *m* ölçülür ve formül hesaplanır. Sonra seri hat ile çift tampon; CPU'nun işleri verme süresi de yazılır. İki hattın çıktısı aynı olmalı.
- **8.** 2000 tane `x.add_(1)`: eager CPU ve GPU süresi; aynı dizi CUDA Graph ile. *x* = 2000 doğruluk denetimidir.
- **9.** Aynı küçük CNN, 224×224, batch 1, 8, 32: eager ve graf gecikmesi (istek başına, `synchronize` dahil, 200 ölçüm medyanı). Graf çıktısı yeni girdide eager çıktısıyla karşılaştırılır. Eşik: batch 1 hızlanması > 1,5.
- **10.** Sabit adres: adı yeniden bağlamak ile `copy_`.
- **11.** `torch.compile(backend="cudagraphs")` ve `mode="reduce-overhead"`.
- **12.** Yakalamada `.item()` hatası. En sondadır, çünkü hata CUDA bağlamını bozar; sonraki bir CUDA çağrısı denetlenir.

```
"""Ders 0004 — Akışlar, eşzamansız kopya ve CUDA Graphs.

Bölümler:
  1. Cihaz bilgisi: kopya motoru sayısı (asyncEngineCount), eşzamanlı çekirdek desteği
  2. Varsayılan akışın eşzamanlayıcı davranışı (CuPy, bekleme çekirdeği)
  3. Olay ile akışlar arası bağımlılık: bekleme yokken yarış, varken doğru sonuç
  4. Elle örnek: 4 parça, h = 2, k = 3, d = 2 ms için hat süresi formülü
  5. Parça parça kopya + hesap örtüşmesi: tek akış, 2, 3 ve 8 akış, derinlik önce ve genişlik önce sırası, sayfalı bellek
  6. PyTorch akış API'si: wait_stream ve record_stream
  7. Video hattı (4K kare): çift tampon ile ön işleme ve çıkarımın örtüşmesi
  8. Çekirdek başlatma yükü: 2000 küçük çekirdek, eager ve CUDA Graph
  9. Küçük CNN'i CUDA Graph ile yakala: batch 1, 8, 32 gecikme
 10. Sabit adres koşulu
 11. torch.compile ile CUDA Graphs (backend="cudagraphs", mode="reduce-overhead")
 12. Yakalama sırasında yasak işlem (.item()); en sonda, çünkü bağlamı bozar
GPU gerekir. Çalıştırma: araclar/gpu_calistir.py ile. Tohum sabit. Birkaç dakikadan kısa.
"""
import statistics
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import torch                               # CUDA DLL'leri önce torch'tan gelsin
import torch.nn as nn
import torch.nn.functional as F
import cupy as cp

CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
torch.manual_seed(0)                       # tohum sabit
cihaz = torch.device("cuda")


def ms_olc(fn, tekrar=5):
    """fn'i tekrar kez çalıştırır; her seferin süresini CUDA olaylarıyla (ms) ölçer, medyanı döndürür."""
    sureler = []
    for _ in range(tekrar):
        bas = torch.cuda.Event(enable_timing=True)
        bit = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        bas.record()
        fn()
        bit.record()
        torch.cuda.synchronize()
        sureler.append(bas.elapsed_time(bit))
    return statistics.median(sureler)


# ---------------------------------------------------------------- 1
print("=== 1. Cihaz bilgisi ===")
p = cp.cuda.runtime.getDeviceProperties(0)
print("GPU:", torch.cuda.get_device_name(0), "| hesap yeteneği", f"{p['major']}.{p['minor']}",
      "| SM:", p["multiProcessorCount"])
print("asyncEngineCount (kopya motoru):", p["asyncEngineCount"], "| concurrentKernels:", p["concurrentKernels"],
      "| L2:", p["l2CacheSize"] // 2**20, "MiB")
print("torch", torch.__version__, "| CuPy", cp.__version__)

# ---------------------------------------------------------------- 2
print("\n=== 2. Varsayılan akış eşzamanlar (CuPy, iki 20 ms'lik bekleme çekirdeği) ===")
kaynak = r"""
extern "C" __global__ void bekle(long long dongu, int* bayrak, int deger) {
    long long bas = clock64();                     // SM saat sayacı
    while (clock64() - bas < dongu) { }           // dongu kadar saat vuruşu bekle
    if (threadIdx.x == 0 && blockIdx.x == 0) bayrak[0] = deger;   // sonra bayrağa yaz
}
extern "C" __global__ void kopyala(const int* x, int* y) { y[0] = x[0]; }
extern "C" __global__ void bos() { }
"""
modul = cp.RawModule(code=kaynak)
k_bekle = modul.get_function("bekle")
k_kopyala = modul.get_function("kopyala")
k_bos = modul.get_function("bos")
bayrak = cp.zeros(1, dtype=cp.int32)
cop = cp.zeros(1, dtype=cp.int32)

# ayar: 1 ms kaç saat vuruşu? (10^7 vuruşluk çekirdeği ölç)
k_bekle((1,), (32,), (cp.int64(10_000_000), cop, cp.int32(0)))
cp.cuda.Device().synchronize()
t0 = time.perf_counter()
k_bekle((1,), (32,), (cp.int64(10_000_000), cop, cp.int32(0)))
cp.cuda.Device().synchronize()
vurus_ms = 10_000_000 / ((time.perf_counter() - t0) * 1e3)
D20 = cp.int64(int(20 * vurus_ms))                 # yaklaşık 20 ms
print(f"ölçülen saat: {vurus_ms / 1e3:.0f} MHz")


def iki_akis(bloklu, arada_varsayilan):
    sA = cp.cuda.Stream(non_blocking=not bloklu)
    sB = cp.cuda.Stream(non_blocking=not bloklu)
    cp.cuda.Device().synchronize()
    t = time.perf_counter()
    k_bekle((1,), (32,), (D20, cop, cp.int32(0)), stream=sA)
    if arada_varsayilan:
        k_bos((1,), (1,), (), stream=cp.cuda.Stream.null)   # eski (legacy) varsayılan akış
    k_bekle((1,), (32,), (D20, cop, cp.int32(0)), stream=sB)
    cp.cuda.Device().synchronize()
    return (time.perf_counter() - t) * 1e3


iki_akis(True, False)                               # ısınma
for bloklu, arada in [(True, False), (True, True), (False, True)]:
    ad = "bloklu " if bloklu else "bloksuz"
    print(f"akışlar {ad} | arada varsayılan akışta boş çekirdek: {str(arada):5s} -> "
          f"{iki_akis(bloklu, arada):5.1f} ms")
# torch.cuda.Stream() bloklu mu? Aynı deneyi PyTorch akışlarıyla yap (CuPy ExternalStream ile sar)
tA, tB = torch.cuda.Stream(), torch.cuda.Stream()
sA, sB = cp.cuda.ExternalStream(tA.cuda_stream), cp.cuda.ExternalStream(tB.cuda_stream)
cp.cuda.Device().synchronize()
t = time.perf_counter()
k_bekle((1,), (32,), (D20, cop, cp.int32(0)), stream=sA)
k_bos((1,), (1,), (), stream=cp.cuda.Stream.null)
k_bekle((1,), (32,), (D20, cop, cp.int32(0)), stream=sB)
cp.cuda.Device().synchronize()
print(f"torch.cuda.Stream ikilisi | arada varsayılan akışta boş çekirdek: True  -> "
      f"{(time.perf_counter() - t) * 1e3:5.1f} ms")

# ---------------------------------------------------------------- 3
print("\n=== 3. Olay ile bağımlılık (cudaStreamWaitEvent) ===")
for bekle_olay in [False, True]:
    sA = cp.cuda.Stream(non_blocking=True)
    sB = cp.cuda.Stream(non_blocking=True)
    x = cp.zeros(1, dtype=cp.int32)
    y = cp.full(1, -1, dtype=cp.int32)
    cp.cuda.Device().synchronize()
    k_bekle((1,), (32,), (D20, x, cp.int32(42)), stream=sA)   # üretici: 20 ms sonra x = 42
    olay = cp.cuda.Event()
    olay.record(sA)
    if bekle_olay:
        sB.wait_event(olay)                                    # tüketici akışı olayı bekler
    k_kopyala((1,), (1,), (x, y), stream=sB)                   # tüketici: y = x
    cp.cuda.Device().synchronize()
    print(f"wait_event: {str(bekle_olay):5s} -> y = {int(y[0]):2d} (beklenen 42)")

# ---------------------------------------------------------------- 4
print("\n=== 4. Elle örnek: hat süresi formülü ===")


def hat_suresi(h, k, d, n):
    """2 kopya motoru (H2D ve D2H ayrı): n parça, parça başına h, k, d ms. Kesin formül."""
    return h + k + d + (n - 1) * max(h, k, d)


def alt_sinir_1motor(h, k, d, n):
    """1 kopya motoru: H2D ve D2H aynı motoru paylaşır. Kaynak yükünden alt sınır."""
    return max(n * (h + d), h + n * k + d)


def greedy_1motor(h, k, d, n):
    """1 motor için açgözlü çizelge: motor boşalınca hazır olan en eski kopyayı yapar (önce H2D)."""
    motor = sm = 0.0
    h_bit, k_bit = [None] * n, [None] * n
    yapilan_h = yapilan_d = 0
    while yapilan_d < n:
        # hesap: H2D'si bitmiş, sırası gelen parçaları SM'e ver
        for i in range(n):
            if h_bit[i] is not None and k_bit[i] is None and (i == 0 or k_bit[i - 1] is not None):
                sm = max(sm, h_bit[i]) + k
                k_bit[i] = sm
        hazir_d = yapilan_d < yapilan_h and k_bit[yapilan_d] is not None and k_bit[yapilan_d] <= motor
        if yapilan_h < n and not hazir_d:
            motor += h
            h_bit[yapilan_h] = motor
            yapilan_h += 1
        else:
            motor = max(motor, k_bit[yapilan_d]) + d
            yapilan_d += 1
    return motor


def genislik_1motor(h, k, d, n):
    """1 motor, kopyalar verildiği sırayla (FIFO): önce H1..Hn, sonra D1..Dn. Ders, Bölüm 6."""
    return max(n * (h + d), h + n * k + d, h + k + n * d, n * h + k + d)


h, k, d, n = 2.0, 3.0, 2.0, 4
print("seri (tek akış):", n * (h + k + d), "ms")
print("hat, 2 kopya motoru (formül):", hat_suresi(h, k, d, n), "ms")
print("hat, 1 kopya motoru: alt sınır", alt_sinir_1motor(h, k, d, n), "ms | açgözlü çizelge",
      greedy_1motor(h, k, d, n), "ms | genişlik önce", genislik_1motor(h, k, d, n), "ms")

# ---------------------------------------------------------------- 5
print("\n=== 5. Kopya + hesap örtüşmesi (64 Mi float32 = 256 MiB) ===")
N, PARCA, TUR = 64 * 2**20, 8, 24          # TUR: hesap çekirdeğinde sin_ tekrarı
xh_sabit = torch.randn(N).pin_memory()     # sayfa kilitli (pinned) kaynak
yh_sabit = torch.empty(N).pin_memory()
xh_sayfali = xh_sabit.clone()              # sayfalı (pageable) kopya
yh_sayfali = torch.empty(N)
xg = torch.empty(N, device=cihaz)
yg = torch.empty(N, device=cihaz)


def hesap(a, b):
    """b = sin^TUR(a): bellek sınırlı, yerinde çalışan TUR çekirdek."""
    torch.sin(a, out=b)
    for _ in range(TUR - 1):
        b.sin_()


M = N // PARCA                              # parça boyu: 8 Mi eleman = 32 MiB
tH = ms_olc(lambda: xg.copy_(xh_sabit, non_blocking=True))
tK = ms_olc(lambda: hesap(xg, yg))
tD = ms_olc(lambda: yh_sabit.copy_(yg, non_blocking=True))
print(f"tüm dizi : H2D {tH:.2f} ms ({4 * N / tH / 1e6:.1f} GB/s) | hesap {tK:.2f} ms | "
      f"D2H {tD:.2f} ms ({4 * N / tD / 1e6:.1f} GB/s)")
# tek parçanın süreleri (h, k, d): 32 MiB'lik parça L2'ye sığar, hesap parçada daha hızlıdır
h = ms_olc(lambda: xg[:M].copy_(xh_sabit[:M], non_blocking=True))
k = ms_olc(lambda: hesap(xg[:M], yg[:M]))
d = ms_olc(lambda: yh_sabit[:M].copy_(yg[:M], non_blocking=True))
print(f"tek parça: h = {h:.3f} ms | k = {k:.3f} ms | d = {d:.3f} ms  (8k = {8 * k:.2f} ms < hesap {tK:.2f} ms)")

zaman = {}                                  # Şekil için olay zamanları


def hat(xh, yh, duzen, sira="derinlik", kaydet=None):
    """PARCA parçalık kopya-hesap-kopya hattı.
    duzen="tek"  : her şey tek akışta (seri).
    duzen="iki"  : iki akış: kopya akışı (H2D ve D2H), hesap akışı; olaylarla bağlı.
    duzen="parca": her parça kendi akışında (8 akış).
    duzen="asama": üç akış: H2D akışı, hesap akışı, D2H akışı; olaylarla bağlı.
    sira="derinlik": parça parça verilir (H1 K1 D1 H2 ...).
    sira="genislik": aşama aşama verilir (H1..H8, K1..K8, D1..D8)."""
    if duzen == "tek":
        tek = torch.cuda.Stream()
        akis = lambda i, j: tek                                      # noqa: E731
    elif duzen == "iki":
        akislar = [torch.cuda.Stream() for _ in range(2)]
        akis = lambda i, j: akislar[j % 2]                           # noqa: E731  (H2D, D2H -> 0; hesap -> 1)
    elif duzen == "parca":
        akislar = [torch.cuda.Stream() for _ in range(PARCA)]
        akis = lambda i, j: akislar[i]                               # noqa: E731
    else:
        akislar = [torch.cuda.Stream() for _ in range(3)]
        akis = lambda i, j: akislar[j]                               # noqa: E731
    ana = torch.cuda.current_stream()
    bas = torch.cuda.Event(enable_timing=True)
    bit = torch.cuda.Event(enable_timing=True)
    # e[i] = [H başı, H sonu, K başı, K sonu, D başı, D sonu]
    e = [[torch.cuda.Event(enable_timing=True) for _ in range(6)] for _ in range(PARCA)]
    sl = [slice(i * M, (i + 1) * M) for i in range(PARCA)]
    kullanilan = set()
    torch.cuda.synchronize()
    bas.record()

    def asama(i, j):                        # parça i'nin aşama j'sini verir
        s = akis(i, j)
        if s not in kullanilan:
            s.wait_stream(ana)              # akış başlangıç olayından sonra başlasın
            kullanilan.add(s)
        with torch.cuda.stream(s):
            if j > 0:
                s.wait_event(e[i][2 * j - 1])  # önceki aşamanın bitiş olayını bekle (aynı akışta etkisiz)
            e[i][2 * j].record()
            if j == 0:
                xg[sl[i]].copy_(xh[sl[i]], non_blocking=True)    # H2D
            elif j == 1:
                hesap(xg[sl[i]], yg[sl[i]])                      # hesap
            else:
                yh[sl[i]].copy_(yg[sl[i]], non_blocking=True)    # D2H
            e[i][2 * j + 1].record()

    sirali = ([(i, j) for i in range(PARCA) for j in range(3)] if sira == "derinlik"
              else [(i, j) for j in range(3) for i in range(PARCA)])
    for i, j in sirali:
        asama(i, j)
    for s in kullanilan:
        ana.wait_stream(s)                  # ana akış hepsini beklesin
    bit.record()
    torch.cuda.synchronize()
    if kaydet is not None:
        zaman[kaydet] = (duzen, [[bas.elapsed_time(x) for x in e[i]] for i in range(PARCA)])
    return bas.elapsed_time(bit)


def medyan(fn, tekrar=7):
    fn()                                    # ısınma
    return statistics.median(fn() for _ in range(tekrar))


deneyler = [("1 akış (seri)", xh_sabit, yh_sabit, "tek", "derinlik"),
            ("2 akış, derinlik önce", xh_sabit, yh_sabit, "iki", "derinlik"),
            ("2 akış, genişlik önce", xh_sabit, yh_sabit, "iki", "genislik"),
            ("8 akış, derinlik önce", xh_sabit, yh_sabit, "parca", "derinlik"),
            ("8 akış, genişlik önce", xh_sabit, yh_sabit, "parca", "genislik"),
            ("3 akış, derinlik önce", xh_sabit, yh_sabit, "asama", "derinlik"),
            ("3 akış, genişlik önce", xh_sabit, yh_sabit, "asama", "genislik"),
            ("3 akış, genişlik, sayfalı", xh_sayfali, yh_sayfali, "asama", "genislik")]
sonuc = {}
for ad, xh, yh, duzen, sira in deneyler:
    sonuc[ad] = medyan(lambda: hat(xh, yh, duzen, sira))
    print(f"{ad:26s}: {sonuc[ad]:6.2f} ms")
sekil_ad = ["1 akış (seri)", "3 akış, derinlik önce", "3 akış, genişlik önce"]
for ad, xh, yh, duzen, sira in [dn for dn in deneyler if dn[0] in sekil_ad]:
    hat(xh, yh, duzen, sira)                # ısınma
    hat(xh, yh, duzen, sira, kaydet=ad)
dogru = torch.sin(xh_sabit[:4096].to(cihaz))
for _ in range(TUR - 1):
    dogru = dogru.sin()
print("sonuç doğru mu (ilk 4096 eleman, en büyük fark):",
      f"{(yh_sabit[:4096] - dogru.cpu()).abs().max().item():.1e}")
print(f"model (h, k, d ölçülen; bu GPU'da motor = {p['asyncEngineCount']}): seri 8(h+k+d) = {PARCA * (h + k + d):.2f} ms | "
      f"1 motor alt sınır {alt_sinir_1motor(h, k, d, PARCA):.2f} ms | 2 motor formülü {hat_suresi(h, k, d, PARCA):.2f} ms")
print(f"1 motor, genişlik önce formülü: {genislik_1motor(h, k, d, PARCA):.2f} ms | "
      f"1 motor, derinlik önce (FIFO): n(h+k+d) = {PARCA * (h + k + d):.2f} ms")
print(f"hızlanma seri / 3 akış genişlik önce: {sonuc['1 akış (seri)'] / sonuc['3 akış, genişlik önce']:.2f} | "
      f"seri / 2 akış genişlik önce: {sonuc['1 akış (seri)'] / sonuc['2 akış, genişlik önce']:.2f}")
formul_B = genislik_1motor(h, k, d, PARCA)
print(f"ölçülen / Önerme B formülü: 2 akış {sonuc['2 akış, genişlik önce'] / formul_B:.2f} | "
      f"3 akış {sonuc['3 akış, genişlik önce'] / formul_B:.2f}")
# eşik: aynı akışlarda yalnız verme sırası değişir (Önerme A ve B); oran > 1.1 olmalı
for n_akis in [2, 3]:
    oran = sonuc[f"{n_akis} akış, derinlik önce"] / sonuc[f"{n_akis} akış, genişlik önce"]
    print(f"{n_akis} akış, derinlik önce / genişlik önce: {oran:.2f}  (eşik > 1.1: {'GEÇTİ' if oran > 1.1 else 'KALDI'})")

# zaman çizelgesi şekli: her satır bir donanım işi (H2D, hesap, D2H)
fig, eksenler = plt.subplots(3, 1, figsize=(9, 5.6), sharex=True)
renk = ["#4C72B0", "#DD8452", "#55A868"]
asama_ad = ["H2D", "hesap", "D2H"]
for ax, (ad, (duzen, olay)) in zip(eksenler, zaman.items()):
    for i, t in enumerate(olay):
        for j in range(3):
            satir = 0 if duzen == "tek" else j
            ax.barh(satir, t[2 * j + 1] - t[2 * j], left=t[2 * j], color=renk[j], edgecolor="white",
                    height=0.8, label=asama_ad[j] if i == 0 else None)
            if duzen != "tek" and t[2 * j + 1] - t[2 * j] > 0.45:
                ax.text((t[2 * j] + t[2 * j + 1]) / 2, satir, str(i + 1), ha="center", va="center", fontsize=7)
    ax.set_yticks([0] if duzen == "tek" else [0, 1, 2])
    ax.set_yticklabels(["akış"] if duzen == "tek" else ["H2D akışı", "hesap akışı", "D2H akışı"], fontsize=8)
    ax.set_title(f"{ad}: toplam {max(t[5] for t in olay):.1f} ms", fontsize=10)
    ax.invert_yaxis()
tutamak, etiket = eksenler[0].get_legend_handles_labels()
fig.legend(tutamak, etiket, loc="upper center", fontsize=8, ncol=3, frameon=False)   # gösterge eksen dışında
eksenler[-1].set_xlabel("zaman (ms, başlangıç olayından); çubuk = olaylar arası süre (bekleme dahil)")
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(CIKTI / "0004_zaman_cizelgesi.png", dpi=120)
plt.close(fig)
del xh_sabit, yh_sabit, xh_sayfali, yh_sayfali, xg, yg
torch.cuda.empty_cache()

# ---------------------------------------------------------------- 6
print("\n=== 6. PyTorch: wait_stream ve record_stream ===")
yan = torch.cuda.Stream()
A = torch.empty(4096, 4096, device=cihaz).normal_(generator=torch.Generator(cihaz).manual_seed(0))
beklenen = A.sum().item()
yan.wait_stream(torch.cuda.current_stream())   # A'nın üretimi bitmeden yan akış başlamasın
with torch.cuda.stream(yan):
    toplam = A.sum()
A.record_stream(yan)                           # A serbest kalınca bellek, yan akışın işi bitene dek tutulur
del A
torch.cuda.current_stream().wait_stream(yan)
print(f"yan akıştaki toplam: {toplam.item():.4f} | varsayılan akıştaki: {beklenen:.4f}")

# ---------------------------------------------------------------- 7
print("\n=== 7. Video hattı: çift tampon (16 kare, 2160x3840x3 uint8, model girişi 384x640) ===")


def kucuk_cnn(kanallar=(32, 32, 64, 64, 128, 128)):
    katman, c = [], 3
    for cikis in kanallar:
        katman += [nn.Conv2d(c, cikis, 3, stride=2 if cikis != c else 1, padding=1, bias=False),
                   nn.BatchNorm2d(cikis), nn.ReLU(inplace=True)]
        c = cikis
    katman += [nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(c, 10)]
    return nn.Sequential(*katman).to(cihaz).eval()


model = kucuk_cnn((64, 64, 128, 128, 256, 256))       # video hattı için daha geniş CNN
KARE, YUK, GEN = 16, 2160, 3840                       # 4K kare: 24,9 MB
kareler = [torch.randint(0, 256, (YUK, GEN, 3), dtype=torch.uint8).pin_memory() for _ in range(KARE)]
cpu_ms = {}                                           # CPU'nun işleri verme süresi
ort = torch.tensor([0.485, 0.456, 0.406], device=cihaz).view(1, 3, 1, 1)
ss = torch.tensor([0.229, 0.224, 0.225], device=cihaz).view(1, 3, 1, 1)


def on_isle(ham_gpu):
    x = ham_gpu.permute(2, 0, 1).unsqueeze(0).float().div_(255)            # HWC uint8 -> NCHW float
    x = F.interpolate(x, size=(384, 640), mode="bilinear", align_corners=False)
    return (x - ort) / ss


@torch.no_grad()
def seri_hat():
    t = time.perf_counter()
    cikislar = []
    for kare in kareler:                                  # her şey varsayılan akışta, sırayla
        ham = kare.to(cihaz, non_blocking=True)
        cikislar.append(model(on_isle(ham)))
    cpu_ms["seri"] = (time.perf_counter() - t) * 1e3
    torch.cuda.synchronize()
    return torch.cat(cikislar)


@torch.no_grad()
def cift_tampon():
    t = time.perf_counter()
    on_akis, cik_akis = torch.cuda.Stream(), torch.cuda.Stream()
    ham = [torch.empty(YUK, GEN, 3, dtype=torch.uint8, device=cihaz) for _ in range(2)]
    hazir = [torch.empty(1, 3, 384, 640, device=cihaz) for _ in range(2)]
    ev_hazir = [torch.cuda.Event() for _ in range(2)]     # tampon j dolu
    ev_bos = [torch.cuda.Event() for _ in range(2)]       # tampon j tüketildi
    for e in ev_bos:
        e.record(cik_akis)
    on_akis.wait_stream(torch.cuda.current_stream())
    cik_akis.wait_stream(torch.cuda.current_stream())
    cikislar = []
    for i, kare in enumerate(kareler):
        j = i % 2
        with torch.cuda.stream(on_akis):
            on_akis.wait_event(ev_bos[j])                 # tampon j boşalmadan üzerine yazma
            ham[j].copy_(kare, non_blocking=True)
            hazir[j].copy_(on_isle(ham[j]))
            ev_hazir[j].record(on_akis)
        with torch.cuda.stream(cik_akis):
            cik_akis.wait_event(ev_hazir[j])              # tampon j dolmadan okuma
            cikislar.append(model(hazir[j]))
            ev_bos[j].record(cik_akis)
    torch.cuda.current_stream().wait_stream(cik_akis)
    cpu_ms["cift"] = (time.perf_counter() - t) * 1e3
    torch.cuda.synchronize()
    return torch.cat(cikislar)


a, b = seri_hat(), cift_tampon()                         # ısınma + doğruluk
print(f"iki hattın çıktısı arasındaki en büyük fark: {(a - b).abs().max().item():.1e}")
t_seri = statistics.median(ms_olc(seri_hat, 1) for _ in range(5))
t_cift = statistics.median(ms_olc(cift_tampon, 1) for _ in range(5))
ham0 = kareler[0].to(cihaz)
with torch.no_grad():
    hazir0 = on_isle(ham0)
    c_ = ms_olc(lambda: ham0.copy_(kareler[0], non_blocking=True), 9)
    p_ = ms_olc(lambda: on_isle(ham0), 9)
    m_ = ms_olc(lambda: model(hazir0), 9)
print(f"kare başına GPU süresi: kopya c = {c_:.3f} ms | ön işleme p = {p_:.3f} ms | model m = {m_:.3f} ms")
print(f"formül: seri N(c+p+m) = {KARE * (c_ + p_ + m_):.1f} ms | hat (c+p)+m+(N-1)max(c+p, m) = "
      f"{c_ + p_ + m_ + (KARE - 1) * max(c_ + p_, m_):.1f} ms | yalnız kopya gizlenirse N(p+m)+c = {KARE * (p_ + m_) + c_:.1f} ms")
print(f"seri: {t_seri:.1f} ms ({KARE / t_seri * 1e3:.0f} kare/s) | çift tampon: {t_cift:.1f} ms "
      f"({KARE / t_cift * 1e3:.0f} kare/s) | hızlanma {t_seri / t_cift:.2f}")
print(f"CPU'nun işleri verme süresi: seri {cpu_ms['seri']:.1f} ms | çift tampon {cpu_ms['cift']:.1f} ms")
del kareler, ham0, hazir0
torch.cuda.empty_cache()

# ---------------------------------------------------------------- 8
print("\n=== 8. Başlatma yükü: 2000 küçük çekirdek (x.add_(1), tek eleman) ===")
x = torch.zeros(1, device=cihaz)
ADET = 2000
for _ in range(100):
    x.add_(1)
torch.cuda.synchronize()
x.zero_()
bas, bit = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
torch.cuda.synchronize()
t0 = time.perf_counter()
bas.record()
for _ in range(ADET):
    x.add_(1)
t_cpu = (time.perf_counter() - t0) * 1e3
bit.record()
torch.cuda.synchronize()
t_gpu = bas.elapsed_time(bit)
print(f"eager: CPU'nun 2000 çağrıyı vermesi {t_cpu:.2f} ms ({t_cpu / ADET * 1e3:.2f} us/çekirdek) | "
      f"GPU süresi {t_gpu:.2f} ms ({t_gpu / ADET * 1e3:.2f} us/çekirdek) | x = {x.item():.0f}")

g = torch.cuda.CUDAGraph()
yan = torch.cuda.Stream()
yan.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(yan):                 # ısınma yan akışta (PyTorch belgesi)
    for _ in range(3):
        x.add_(1)
torch.cuda.current_stream().wait_stream(yan)
with torch.cuda.graph(g):                    # yakalama: çekirdekler çalışmaz, kaydedilir
    for _ in range(ADET):
        x.add_(1)
torch.cuda.synchronize()
x.zero_()
g.replay()                                   # ısınma
torch.cuda.synchronize()
x.zero_()
torch.cuda.synchronize()
t0 = time.perf_counter()
bas.record()
g.replay()
t_cpu_g = (time.perf_counter() - t0) * 1e3
bit.record()
torch.cuda.synchronize()
t_gpu_g = bas.elapsed_time(bit)
print(f"graf : CPU'nun replay çağrısı {t_cpu_g:.3f} ms | GPU süresi {t_gpu_g:.2f} ms "
      f"({t_gpu_g / ADET * 1e3:.2f} us/çekirdek) | x = {x.item():.0f}")
print(f"hızlanma (GPU süresi, eager / graf): {t_gpu / t_gpu_g:.1f}")
del g

# ---------------------------------------------------------------- 9
print("\n=== 9. Küçük CNN, 224x224, eager ve CUDA Graph gecikmesi (200 ölçüm medyanı) ===")


def gecikme(fn, tekrar=200):
    for _ in range(20):
        fn()
    torch.cuda.synchronize()
    s = []
    for _ in range(tekrar):
        t = time.perf_counter()
        fn()
        torch.cuda.synchronize()             # istek başına gecikme: sonuç hazır olana kadar
        s.append((time.perf_counter() - t) * 1e3)
    return statistics.median(s)


def graf_yakala(model, statik_giris):
    yan = torch.cuda.Stream()
    yan.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(yan), torch.no_grad():
        for _ in range(3):
            model(statik_giris)
    torch.cuda.current_stream().wait_stream(yan)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g), torch.no_grad():
        statik_cikis = model(statik_giris)
    return g, statik_cikis


torch.backends.cudnn.benchmark = False
model = kucuk_cnn()                          # küçük CNN (32-128 kanal)
tablo = {}
for B in [1, 8, 32]:
    girdi = torch.randn(B, 3, 224, 224, device=cihaz)
    statik_giris = girdi.clone()
    g, statik_cikis = graf_yakala(model, statik_giris)
    with torch.no_grad():
        beklenen = model(girdi)
    yeni = torch.randn(B, 3, 224, 224, device=cihaz)
    statik_giris.copy_(yeni)                 # yeni veri sabit adrese kopyalanır
    g.replay()
    with torch.no_grad():
        fark = (statik_cikis - model(yeni)).abs().max().item()

    def eager():
        with torch.no_grad():
            model(girdi)

    def graf():
        statik_giris.copy_(girdi)
        g.replay()

    te, tg = gecikme(eager), gecikme(graf)
    tablo[B] = (te, tg)
    print(f"B={B:2d}: eager {te:.3f} ms | graf {tg:.3f} ms | hızlanma {te / tg:.2f} | "
          f"graf-eager çıktı farkı {fark:.1e}")
    del g, statik_cikis, statik_giris
print(f"batch 1 hızlanması: {tablo[1][0] / tablo[1][1]:.2f}  (eşik > 1.5: "
      f"{'GEÇTİ' if tablo[1][0] / tablo[1][1] > 1.5 else 'KALDI'})")

fig, ax = plt.subplots(figsize=(6.5, 3.4))
xs = range(len(tablo))
ax.bar([i - 0.2 for i in xs], [v[0] for v in tablo.values()], 0.4, label="eager", color="#4C72B0")
ax.bar([i + 0.2 for i in xs], [v[1] for v in tablo.values()], 0.4, label="CUDA Graph", color="#DD8452")
for i, (te, tg) in enumerate(tablo.values()):
    ax.text(i + 0.2, tg, f"{te / tg:.2f}x", ha="center", va="bottom", fontsize=9)
ax.set_xticks(list(xs))
ax.set_xticklabels([f"batch {B}" for B in tablo])
ax.set_ylabel("gecikme (ms, medyan)")
ax.set_title("Küçük CNN, 224x224, RTX 5070 Ti", fontsize=10)
ax.legend()
fig.tight_layout()
fig.savefig(CIKTI / "0004_cuda_graph_gecikme.png", dpi=120)
plt.close(fig)

# ---------------------------------------------------------------- 10
print("\n=== 10. Sabit adres koşulu ===")
statik_giris = torch.randn(1, 3, 224, 224, device=cihaz)
g, statik_cikis = graf_yakala(model, statik_giris)
yeni = torch.randn(1, 3, 224, 224, device=cihaz)
with torch.no_grad():
    hedef = model(yeni)
statik_giris = yeni                          # YANLIŞ: ad yeni tensöre bağlanır, grafın adresi değişmez
g.replay()
print("ad yeniden bağlanınca doğru mu:", torch.allclose(statik_cikis, hedef, atol=1e-5))
g2_giris = torch.randn(1, 3, 224, 224, device=cihaz)
g2, g2_cikis = graf_yakala(model, g2_giris)
g2_giris.copy_(yeni)                         # DOĞRU: veri sabit adrese kopyalanır
g2.replay()
print("copy_ ile doğru mu:              ", torch.allclose(g2_cikis, hedef, atol=1e-5))
del g, g2

# ---------------------------------------------------------------- 11
print("\n=== 11. torch.compile ve CUDA Graphs ===")
girdi = torch.randn(1, 3, 224, 224, device=cihaz)
try:
    derli = torch.compile(model, backend="cudagraphs")
    with torch.no_grad():
        t = time.perf_counter()
        derli(girdi)
        torch.cuda.synchronize()
        print(f"backend='cudagraphs' ilk çağrı {(time.perf_counter() - t) * 1e3:.0f} ms")

        def derlenmis():
            derli(girdi)
        print(f"backend='cudagraphs' batch 1 gecikme {gecikme(derlenmis):.3f} ms "
              f"(eager {tablo[1][0]:.3f}, elle graf {tablo[1][1]:.3f})")
except Exception as e:                       # noqa: BLE001 — iletiyi göstermek için
    print("backend='cudagraphs' hata:", type(e).__name__, str(e).splitlines()[0][:90])
try:
    torch._dynamo.reset()
    derli = torch.compile(model, mode="reduce-overhead")
    with torch.no_grad():
        derli(girdi)
    print("mode='reduce-overhead' çalıştı")
except Exception as e:                       # noqa: BLE001
    print("mode='reduce-overhead' hata:", type(e).__name__)
print("\nPNG:", "0004_zaman_cizelgesi.png", "0004_cuda_graph_gecikme.png")
print("tepe GPU belleği:", f"{torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")

# ---------------------------------------------------------------- 12
# En sona konur: yakalamadaki hata CUDA bağlamını bozar, sonraki CUDA çağrıları da hata verir.
print("\n=== 12. Yakalama sırasında yasak işlem (.item()) ===")
g3 = torch.cuda.CUDAGraph()
z = torch.ones(1, device=cihaz)
try:
    with torch.cuda.graph(g3):
        z.add_(1)
        if z.item() > 0:                     # CPU-GPU eşzamanlaması: yakalamada yasak
            z.mul_(2)
except Exception as e:                       # noqa: BLE001
    print("yakalamada .item():", type(e).__name__, "-", str(e).splitlines()[0][:90])
try:
    print("sonraki CUDA çağrısı:", torch.ones(2, device=cihaz).sum().item())
except Exception as e:                       # noqa: BLE001
    print("sonraki CUDA çağrısı da hata verdi:", type(e).__name__, "-", str(e).splitlines()[0][:70])
```

Gerçek çıktı (bu makinede çalıştırıldı; GPU aynı anda canlı bir video uygulamasıyla paylaşımlıydı, süreler bu yüzden birkaç yüzde oynar):

```
W1201 03:16:22.477000 47440 Lib\site-packages\torch\utils\flop_counter.py:113] triton not found; flop counting will not work for triton kernels
=== 1. Cihaz bilgisi ===
GPU: NVIDIA GeForce RTX 5070 Ti | hesap yeteneği 12.0 | SM: 70
asyncEngineCount (kopya motoru): 1 | concurrentKernels: 1 | L2: 48 MiB
torch 2.15.0+cu132 | CuPy 14.2.0

=== 2. Varsayılan akış eşzamanlar (CuPy, iki 20 ms'lik bekleme çekirdeği) ===
ölçülen saat: 2698 MHz
akışlar bloklu  | arada varsayılan akışta boş çekirdek: False ->  19.1 ms
akışlar bloklu  | arada varsayılan akışta boş çekirdek: True  ->  38.5 ms
akışlar bloksuz | arada varsayılan akışta boş çekirdek: True  ->  22.0 ms
torch.cuda.Stream ikilisi | arada varsayılan akışta boş çekirdek: True  ->  19.0 ms

=== 3. Olay ile bağımlılık (cudaStreamWaitEvent) ===
wait_event: False -> y =  0 (beklenen 42)
wait_event: True  -> y = 42 (beklenen 42)

=== 4. Elle örnek: hat süresi formülü ===
seri (tek akış): 28.0 ms
hat, 2 kopya motoru (formül): 16.0 ms
hat, 1 kopya motoru: alt sınır 16.0 ms | açgözlü çizelge 17.0 ms | genişlik önce 16.0 ms

=== 5. Kopya + hesap örtüşmesi (64 Mi float32 = 256 MiB) ===
tüm dizi : H2D 6.57 ms (40.9 GB/s) | hesap 21.74 ms | D2H 6.05 ms (44.4 GB/s)
tek parça: h = 0.994 ms | k = 0.664 ms | d = 0.847 ms  (8k = 5.31 ms < hesap 21.74 ms)
1 akış (seri)             :  25.53 ms
2 akış, derinlik önce     :  22.84 ms
2 akış, genişlik önce     :  17.65 ms
8 akış, derinlik önce     :  22.88 ms
8 akış, genişlik önce     :  32.30 ms
3 akış, derinlik önce     :  23.95 ms
3 akış, genişlik önce     :  18.18 ms
3 akış, genişlik, sayfalı :  93.84 ms
sonuç doğru mu (ilk 4096 eleman, en büyük fark): 0.0e+00
model (h, k, d ölçülen; bu GPU'da motor = 1): seri 8(h+k+d) = 20.03 ms | 1 motor alt sınır 14.72 ms | 2 motor formülü 9.46 ms
1 motor, genişlik önce formülü: 14.72 ms | 1 motor, derinlik önce (FIFO): n(h+k+d) = 20.03 ms
hızlanma seri / 3 akış genişlik önce: 1.40 | seri / 2 akış genişlik önce: 1.45
ölçülen / Önerme B formülü: 2 akış 1.20 | 3 akış 1.23
2 akış, derinlik önce / genişlik önce: 1.29  (eşik > 1.1: GEÇTİ)
3 akış, derinlik önce / genişlik önce: 1.32  (eşik > 1.1: GEÇTİ)

=== 6. PyTorch: wait_stream ve record_stream ===
yan akıştaki toplam: 406.7576 | varsayılan akıştaki: 406.7576

=== 7. Video hattı: çift tampon (16 kare, 2160x3840x3 uint8, model girişi 384x640) ===
iki hattın çıktısı arasındaki en büyük fark: 0.0e+00
kare başına GPU süresi: kopya c = 0.699 ms | ön işleme p = 0.487 ms | model m = 0.776 ms
formül: seri N(c+p+m) = 31.4 ms | hat (c+p)+m+(N-1)max(c+p, m) = 19.8 ms | yalnız kopya gizlenirse N(p+m)+c = 20.9 ms
seri: 40.1 ms (399 kare/s) | çift tampon: 33.4 ms (479 kare/s) | hızlanma 1.20
CPU'nun işleri verme süresi: seri 23.2 ms | çift tampon 24.9 ms

=== 8. Başlatma yükü: 2000 küçük çekirdek (x.add_(1), tek eleman) ===
eager: CPU'nun 2000 çağrıyı vermesi 26.90 ms (13.45 us/çekirdek) | GPU süresi 38.82 ms (19.41 us/çekirdek) | x = 2000
graf : CPU'nun replay çağrısı 0.134 ms | GPU süresi 1.56 ms (0.78 us/çekirdek) | x = 2000
hızlanma (GPU süresi, eager / graf): 24.9

=== 9. Küçük CNN, 224x224, eager ve CUDA Graph gecikmesi (200 ölçüm medyanı) ===
B= 1: eager 0.946 ms | graf 0.189 ms | hızlanma 5.00 | graf-eager çıktı farkı 0.0e+00
B= 8: eager 0.912 ms | graf 0.520 ms | hızlanma 1.75 | graf-eager çıktı farkı 0.0e+00
B=32: eager 2.423 ms | graf 2.361 ms | hızlanma 1.03 | graf-eager çıktı farkı 0.0e+00
batch 1 hızlanması: 5.00  (eşik > 1.5: GEÇTİ)

=== 10. Sabit adres koşulu ===
ad yeniden bağlanınca doğru mu: False
copy_ ile doğru mu:               True

=== 11. torch.compile ve CUDA Graphs ===
backend='cudagraphs' ilk çağrı 2843 ms
backend='cudagraphs' batch 1 gecikme 0.458 ms (eager 0.946, elle graf 0.189)
mode='reduce-overhead' hata: TritonMissing

PNG: 0004_zaman_cizelgesi.png 0004_cuda_graph_gecikme.png
tepe GPU belleği: 0.50 GiB

=== 12. Yakalama sırasında yasak işlem (.item()) ===
yakalamada .item(): AcceleratorError - CUDA error: operation failed due to a previous error during capture
sonraki CUDA çağrısı da hata verdi: AcceleratorError - CUDA error: operation failed due to a previous error during capture
```

Çıktının okunuşu:

- **1. bölüm:** `asyncEngineCount` = 1. Bu GPU bu sürücüyle tek kopya motoru bildirir: kopya hesapla örtüşür, H2D ile D2H birbiriyle örtüşmez. Bölüm 6'daki tek motor modeli bu makine için geçerli modeldir. L2 48 MiB'tır.
- **2. bölüm:** iki ~19 ms'lik çekirdek bloklu iki akışta 19,1 ms sürdü: örtüştüler. Araya eski varsayılan akışta boş bir çekirdek girince 38,5 ms sürdü: iki çekirdek sıraya girdi (§2.5.8). Bloksuz akışlarda aynı araya girme 22,0 ms sürdü: örtüşme korundu. `torch.cuda.Stream` ikilisi 19,0 ms verdi; yani bu PyTorch sürümünde `torch.cuda.Stream()` akışları eski varsayılan akışla örtük eşzamanlanmadı, bloksuz akış gibi davrandı.
- **3. bölüm:** bekleme yokken tüketici 0 okudu (yarış); `wait_event` ile 42 okudu. Bölüm 4'teki önerme ölçümle doğrulandı.
- **4. bölüm:** elle örnek 1'in bütün sayıları: seri 28, iki motor 16, tek motor alt sınır 16, "önce D2H" kuralı 17, genişlik önce 16 ms.
- **5. bölüm:** tüm dizide hesap 21,74 ms; tek parçada *k* = 0,664 ms, sekiz parça 5,31 ms. Fark L2'den gelir: 32 MiB'lik parça 48 MiB'lık L2'ye sığar, 24 tekrar L2'den okunur; 256 MiB'lık dizi sığmaz, her tekrar DRAM'e gider (Ders 0003). Bu yüzden model, tüm dizinin süreleriyle değil, tek parçanın *h*, *k*, *d* değerleriyle kurulur. Sonuçlar:  1 akış (seri) 25,53 ms; model 8(*h* + *k* + *d*) = 20,03 ms. 2 akış (kopya akışı ve hesap akışı), derinlik önce 22,84 ms; 3 akış, derinlik önce 23,95 ms: ikisi de seri düzeyinde. Önerme A'nın öngörüsü (örtüşme yok) tuttu. 2 akış, genişlik önce 17,65 ms; 3 akış, genişlik önce 18,18 ms. İki düzen aynı düzeydedir: tek kopya motorunda ayrı D2H akışı kazanç vermez (Bölüm 6, "İki akış da yeter"). Akışlar ve işler aynı; yalnız verme sırası değişti. Derinlik önce / genişlik önce oranı 1,29 (2 akış) ve 1,32 (3 akış); eşik 1,1 geçildi. Önerme B formülü 14,72 ms verir. Şekil 4'teki tek çalıştırmada 3 akış genişlik önce 14,6 ms ölçüldü; formülle tutar. Ama 7 tekrarın medyanı 17,65 ve 18,18 ms; formülün %20-23 üstünde. *h*, *k*, *d* tek başına ölçülür; hatta H2D'nin DMA yazması ile hesap aynı DRAM'i paylaşır. GPU da canlı bir uygulamayla paylaşımlıdır. Bu yüzden eşik formüle ya da hızlanmaya değil, verme sırasının etkisine bağlıdır. Hızlanma (seri / 3 akış genişlik önce) bu çalıştırmada 1,40; öteki çalıştırmalarda 1,16, 1,18 ve 1,35 ölçüldü. Tek sayıya değil, sıranın etkisine güven. 8 akış (parça başına bir akış), genişlik önce 32,30 ms: seriden yavaş. Bu düzende 8 parçanın hesap zincirleri (her biri 24 çekirdek) farklı akışlarda olduğu için SM'de iç içe geçer. İç içe geçen parçalar L2'yi paylaşır: çalışma kümesi 8×32 = 256 MiB olur ve 48 MiB'lık L2'ye sığmaz. Parça başına *k*, tüm dizideki *k*'ye (21,74/8 ≈ 2,7 ms) döner; hesap toplamı tüm dizi düzeyine (~22 ms) çıkar. Hiçbir parçanın hesabı erken bitmez; D2H'ler (~6 ms) sona yığılır. Kaba toplam 28 ms'nin üstü; ölçülen 32,30 ms. Önerme B'nin "hesaplar sırayla" varsayımı bozulur. Dört çalıştırmada bu deney 31-33 ms verdi. Ders: akış sayısını artırmak tek başına hız vermez; bağımlılık yapısını tasarla. Sayfalı bellekle 3 akış genişlik önce 93,84 ms: birinci koşul bozulunca örtüşme kalmaz; sayfalı kopya ayrıca yavaştır. İki motorlu bir GPU'da formül 9,46 ms verirdi; bu makinede ölçülemez.
- **6. bölüm:** yan akıştaki toplam varsayılan akıştakine eşit (406,7576).
- **7. bölüm:** çift tampon ile seri hat aynı çıktıyı verdi (fark 0). Kare başına GPU süreleri *c* = 0,699, *p* = 0,487, *m* = 0,776 ms. Bölüm 7'deki formül hattı 19,8 ms öngörür; ölçülen 33,4 ms, seri 40,1 ms, hızlanma 1,20. CPU'nun 16 karelik işi vermesi seri hatta 23,2 ms, çift tamponda 24,9 ms sürdü. Bu, sürenin alt sınırıdır; ama ölçülen GPU süresi (33,4 ms) bunun da üstündedir. Yani GPU, CPU'yu beklemez; darboğaz GPU tarafındadır. Ölçülen süre formülün de üstündedir. Farkın olası kaynakları: GPU tarafındaki çekirdek başına gönderim yükü (8. bölümde çekirdek başına 19,4 µs), canlı uygulamayla paylaşım ve ön işleme ile çıkarımın aynı SM'leri paylaşması. Bu çalıştırma bu kaynakları birbirinden ayırmaz. Hızlanma çalıştırmadan çalıştırmaya oynar: bu çalıştırmada 1,20; öteki çalıştırmalarda 1,03, 1,11 ve 1,22 ölçüldü. Çare: çekirdek sayısını düşürmek, model kısmını CUDA Graph ile yakalamak (Bölüm 9).
- **8. bölüm:** eager çalışmada CPU 2000 çekirdeği 26,90 ms'de verdi (`c_L = 13,45` µs/çekirdek). GPU süresi 38,82 ms (19,41 µs/çekirdek). GPU, CPU'dan sonra bitirdi; yani GPU CPU'yu beklemez, kendi tarafında çekirdek başına 19,41 µs harcar. Bu süre tek elemanlı çekirdeğin hesabı değildir; GPU ve sürücü tarafındaki gönderim yüküdür (Windows WDDM gönderim yolu olabilir; bu makinede doğrulanmadı). Bölüm 8'deki gösterimle *g*ₑₜₖᵢₙ = 19,41 µs `> c_L`. Grafta CPU'nun `replay` çağrısı 0,134 ms; GPU 2000 çekirdeği 1,56 ms'de bitirdi (0,78 µs/çekirdek). Hızlanma 24,9. Kazanç formülü: `max(c_L, g_(etkin))/(g + δ) = 19,41/0,78 ≈ 24,9`; ölçülenle tutar. İki değer aynı iki ölçümden geldiği için tutması beklenir. `c_L` ile hesap 13,45/0,78 ≈ 17 verirdi: darboğaz CPU değil, GPU tarafıdır.
- **9. bölüm:** batch 1'de eager 0,946 ms, graf 0,189 ms: hızlanma 5,00 (eşik 1,5 geçildi). Batch 8'de 1,75, batch 32'de 1,03. Batch büyüdükçe çekirdekler uzar (*g* büyür) ve CPU yükü gizlenir; Bölüm 8'deki kazanç formülü 1'e iner. Graf çıktısı yeni girdide eager çıktısıyla bit düzeyinde aynı (fark 0). Not: öteki çalıştırmalarda batch 1 hızlanması 3,83, 4,59 ve 4,73 ölçüldü; GPU paylaşımlı olduğu için tek sayıya değil, mertebeye güven.
- **10. bölüm:** adı yeniden bağlamak yanlış sonuç verdi (`False`); `copy_` doğru sonuç verdi (`True`). Sabit adres koşulu.
- **11. bölüm:** `backend="cudagraphs"` çalıştı: ilk çağrı 2843 ms (izleme ve yakalama), sonra batch 1 gecikmesi 0,458 ms. Eager'dan hızlı, elle yakalanan graftan yavaştır; derleyicinin koruma denetimleri ve girdi kopyası ek yük getirir. `mode="reduce-overhead"` bu makinede `TritonMissing` hatası verdi; Aşama 3, Ders 0028'deki bulguyla aynı (Windows tekerleğinde Triton yok). Çıktının ilk satırındaki uyarı (`triton not found`) da aynı nedenden gelir; standart hata akışı tamponsuz olduğu için dosyada en üste düşer.
- **12. bölüm:** yakalama içinde `.item()` hata verdi ve yakalama geçersiz oldu. Sonraki sıradan bir CUDA çağrısı da aynı hatayı verdi. Bu yüzden bu deney en sondadır. Pratik kural: yakalanacak kodu önce eager çalıştırıp CPU eşzamanlaması içermediğinden emin ol; yakalama hatasından sonra süreci yeniden başlat.
- Tepe GPU belleği 0,50 GiB; sınır (6 GB) içinde.

![Üç hattın olaylarla ölçülmüş zaman çizelgesi](gorsel/k4-sek-04.png)

*Şekil 4. Kodun 5. bölümünün olay zaman çizelgesi (tek çalıştırma; toplamlar 7 tekrarın medyanından farklı olabilir). Üstte seri hat: H2D, hesap, D2H art arda. Ortada 3 akış, derinlik önce: akışlar ayrı ama H2D *i* + 1, D2H *i* bitmeden başlamaz; kopya motorunun kuyruğu H1, D1, H2, D2, … sırasıdır (Önerme A). Altta 3 akış, genişlik önce: H2D'ler art arda, hesaplar onların arkasından, D2H'ler motor boşalınca art arda (Önerme B, Şekil 1'in alt satırı). Çubuk, aşamanın başlangıç ve bitiş olayı arasındaki süredir; bekleme de içindedir.*

![Küçük CNN için eager ve CUDA Graph gecikmesi, batch 1, 8, 32](gorsel/k4-sek-05.png)

*Şekil 5. Küçük CNN (224×224), istek başına gecikme medyanı. Batch 1'de çekirdekler kısa, CPU başlatması baskın: graf 5,00 kat hızlı. Batch 32'de çekirdekler uzun, GPU baskın: kazanç kalmaz (1,03).*

### Sık yapılan hatalar

**Hata 1: Sayfalı bellekle non\_blocking=True kullanıp örtüşme beklemek.** Belirti: iki akış tek akıştan hızlı değil. Neden: kaynak sayfa kilitli değilse eşzamansız kopya eşzamanlı davranışa döner (Programming Guide §2.5.2.3). Düzeltme: tamponu bir kez `pin_memory()` ile ayır ve yeniden kullan; her karede yeni sayfa kilitli tensör ayırma, ayırma pahalıdır.

**Hata 2: Akışlar arasında bağımlılığı unutmak.** Belirti: sonuç bazen doğru, bazen eski ya da sıfır; hata nadiren tekrarlanır. Neden: farklı akışlar arasında sıra yoktur (Bölüm 1). Kodun 3. bölümünde bekleme olmadan tüketici 42 yerine 0 okudu. Düzeltme: üreten akışta olay kaydet, tüketen akışta `wait_event` ya da `wait_stream` çağır. Çift tamponda iki olay da gerekir: doluyken oku ve boşken yaz.

**Hata 3: Yan akışta kullanılan tensörü record\_stream olmadan serbest bırakmak.** Belirti: seyrek, veriye bağlı yanlış sonuçlar. Neden: önbellekli ayırıcı belleği yaratıldığı akışta hemen yeniden verir; yan akış o bellekten hâlâ okuyabilir. Düzeltme: `t.record_stream(yan)` ya da serbest bırakmadan önce yan akışı yaratıldığı akışa eşzamanla.

**Hata 4: Grafın girdisini yeniden atamak.** Belirti: graf hep aynı çıktıyı verir. Neden: graf yakalamadaki adresi kullanır; `statik_giris = yeni` yalnız Python adını değiştirir. Düzeltme: `statik_giris.copy_(yeni)`. Çıktı da her oynatmada aynı tensöre yazılır; saklamak istersen `clone()` al, yoksa sonraki oynatma üzerine yazar.

**Hata 5: Isınmadan ya da varsayılan akışta yakalamak.** Belirti: yakalama hatası ya da ilk oynatmada yanlış sonuç. Neden: cuDNN algoritma seçimi ve ilk bellek ayırmaları yakalamaya girmemeli; PyTorch belgesi ısınmanın yan akışta yapılmasını ister. Düzeltme: yan akışta 2-3 eager çağrı, sonra `torch.cuda.graph`. Değişken batch boyutları için her boyuta ayrı graf yakala.

**Hata 6: Süreyi CPU saatiyle, eşzamanlamadan ölçmek.** Belirti: graf ya da akışlı sürüm "1000 kat hızlı" görünür. Neden: çağrılar eşzamansız döner; saat yalnız kuyruğa koymayı ölçer. Düzeltme: CUDA olayları ya da ölçümün iki ucunda `synchronize`.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Parça başına H2D 1 ms, hesap 4 ms, D2H 1 ms; 5 parça; iki kopya motoru. Hat süresi kaçtır?

a) 30 ms (seri toplam)

b) 22 ms

c) 20 ms (5 · 4)

d) 10 ms

**Soru 2.** Akış A ve B `cudaStreamCreate` ile yaratıldı. A'ya *X*, sonra varsayılan akışa *N*, sonra B'ye *Y* verildi. *X* ile *Y* örtüşür mü?

a) Evet; farklı akışlardaki işler hep örtüşür

b) Evet; ama yalnız *N* bir kopyaysa

c) Hayır; çünkü *Y* hep *X*'ten önce başlar

d) Hayır; eski varsayılan akış bloklu akışlarla eşzamanlanır, `X ≺ N ≺ Y`

**Soru 3.** Çift tamponlu video hattında `ev_bos` olayı (çıkarım okumayı bitirdi) kaldırılırsa ne olur?

a) Ön işleme, çıkarım henüz okurken aynı tamponun üzerine sonraki kareyi yazabilir

b) Çıkarım dolmamış tampondan okur

c) Hiçbir şey; tek olay yeter

d) Hat kilitlenir (deadlock)

**Soru 4.** Bir modeli batch 1 için CUDA Graph ile yakaladın. Sonra batch 4 ile çağırmak istiyorsun. Ne yapmalısın?

a) `statik_giris`'i batch 4'lük tensörle değiştirip `replay()` çağırmak

b) `statik_giris.copy_()` ile batch 4'lük veriyi kopyalamak

c) Batch 4 için ayrı bir statik girdiyle ayrı graf yakalamak

d) `replay()`'i dört kez çağırmak; sonuçlar birleşir

**Soru 5.** Çekirdek başına CPU başlatması 6 µs, GPU yürütmesi 30 µs. CUDA Graph'tan büyük kazanç bekler misin?

a) Evet; graf her durumda yaklaşık 6 kat hızlandırır

b) Hayır; `g > c_L`, GPU zaten sürekli doludur, kazanç küçüktür

c) Evet; çünkü GPU yürütmesi de grafta kısalır

d) Hayır; graf çekirdekleri yavaşlatır

### Kendin yap

1. **Parça sayısını tara.** Kodun 5. bölümünü *n* = 1, 2, 4, 8, 16, 32, 64 parça ve 3 akış genişlik önce sırayla çalıştır. Süreyi *n*'ye karşı çiz; tek motor alt sınırını aynı grafiğe koy. Neden çok büyük *n*'de süre yeniden artar? **Cevap:**  Küçük *n*'de ilk H2D ve son D2H gizlenemez; süre `≈ (t_H + t_K + t_D)/n + …` terimiyle büyüktür. *n* arttıkça süre darboğaza yaklaşır. Çok büyük *n*'de her parça 24 çekirdek, 2 kopya, 6 olay kaydı ve 2 bekleme verir; parça başına sabit yük (V4'ün bozulması) toplamı büyütür, küçük kopyalar da PCIe veriminden düşer. En iyi *n* bu iki etkinin dengesidir; ölçerek seçilir.
2. **Graf ve sabit çıktı tamponu.** 9. bölümdeki graf ile 10 farklı girdiyi sırayla işle ve çıktıları bir listeye ekle. Önce `liste.append(statik_cikis)`, sonra `liste.append(statik_cikis.clone())` yaz. Listedeki çıktıları eager sonuçlarla karşılaştır. **Cevap:**  İlk biçimde listedeki 10 öğe aynı tensörü gösterir; hepsi son girdinin çıktısıdır, ilk 9'u yanlıştır. Neden: graf her oynatmada aynı adrese yazar. `clone()` her çıktıyı yeni belleğe kopyalar; 10 sonuç da eager ile 10⁻⁵ içinde eşleşir. Kopya küçük bir bedel ekler; ölçmek için 8. bölümdeki yöntemi kullan.
3. **Üç aşamalı video hattı.** 7. bölümü üç akışa çıkar: kopya akışı (yalnız H2D), ön işleme akışı, çıkarım akışı. Kaç tampon ve kaç olay gerekir? Seri, iki akış ve üç akış sürelerini ölç. **Cevap:**  İki ara tampon türü vardır: ham kare tamponları (kopya → ön işleme) ve hazır tensör tamponları (ön işleme → çıkarım). Her tür için en az 2 tampon ve tampon başına iki olay (dolu, boş) gerekir: 4 tampon, 8 olay. Kazanç sınırlıdır: bu makinede kopya motoru tektir ve ön işleme ile çıkarım aynı SM'leri paylaşır. Bölüm 6'daki formül yalnız aşamalar ayrı birimdeyse kesindir; burada iki hesap aşaması aynı birimdedir. Ölçümde üç akışın iki akıştan anlamlı hızlı çıkmaması beklenen bir sonuçtur; çıkarsa nedeni ön işlemenin SM'leri doldurmamasıdır.

**Medium yazısı fikri.** Başlık: "GPU'm neden boşta? Akışlar, çift tampon ve CUDA Graphs ile video hattını hızlandırmak". Üç şekil: (1) Şekil 1 gibi seri ve hatlı zaman çizelgesi; (2) Şekil 4 gibi ölçülmüş olay zaman çizelgesi; (3) Şekil 5 gibi batch'e göre eager ve graf gecikmesi.

## Konu 5: Çıkarım profili: Nsight Systems ve PyTorch profiler

### Önce hatırla

Önceki derslerden üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 (Aşama 3, Ders 0028): GPU'daki bir işi `synchronize` çağırmadan `time.perf_counter()` ile ölçersen ne ölçersin?

**Soru 2 (Ders 0004).** Sayfalanabilir (pageable) CPU belleğinden `x.to("cuda")` CPU'yu bekletir mi? `non_blocking=True` hangi koşulda gerçekten eşzamansızdır?

**Soru 3 (Ders 0004).** Çok küçük çekirdeklerden oluşan bir işte neden CPU darboğaz olur? CUDA Graphs ne kazandırır?

### Neden gerekli

Bir video analitik hattında her kare beş işten geçer: kod çözme, ön işleme, GPU'ya kopya, çıkarım, son işleme. Model çoğu zaman en yavaş parça değildir. Model hızlandırma (nicemleme, TensorRT; Ders 0006-0019) yalnız çıkarım parçasını kısaltır. Darboğaz kod çözmedeyse o emek boşa gider.

İkinci sorun ölçümün kendisidir. "Ortalama 14 ms" demek bir hizmet sözü (SLA) için yetmez. Kullanıcı ortalamayı değil, kendi isteğini yaşar. Bir kamera saniyede 25 kare gönderiyorsa, 100 karenin birinin 45 ms sürmesi o kamerada her 4 saniyede bir takılma demektir.

Bu ders iki soruyu yanıtlar. (1) Gecikme nasıl ölçülür ve nasıl raporlanır? (2) Zaman nereye gidiyor? İkinci soru için iki araç vardır: NVIDIA Nsight Systems (`nsys`) bütün süreci zaman çizelgesi olarak kaydeder; PyTorch profiler (`torch.profiler`) işlem düzeyinde tablo ve iz verir.

**Bu makinede.** `nsys` kurulu değil (kaynak notu, "Bu makinede ne var, ne yok"). `nsys` adımları komutlarıyla tam yazılır ve **bu makinede çalıştırılmadı** diye işaretlenir. Aynı bilgiyi veren eşdeğer ölçüm PyTorch profiler'ın Chrome izinden çıkarılır: CPU bölgeleri, CUDA API çağrıları, çekirdekler ve kopyalar aynı zaman ekseninde çizilir (Şekil 5).

### Sezgi

Bir isteğin ömrünü dört şerit üzerinde düşün. Üstte CPU iş parçacığı çalışır: JPEG'i çözer, görüntüyü küçültür. Bu sırada GPU boştur. Sonra CPU kopyayı başlatır ve çekirdekleri kuyruğa koyar. GPU çekirdekleri sırayla yürütür. En sonda CPU sonucu ister (`.cpu()`) ve GPU bitene kadar bekler. Nsight Systems bu dört şeridi tam böyle çizer.

![Bir çıkarım isteğinin CPU, CUDA API, GPU çekirdek ve kopya şeritlerinde zaman çizelgesi](gorsel/k5-sek-01.png)

*Şekil 1. Tek bir isteğin Nsight Systems tarzı zaman çizelgesi (şematik). CPU kod çözme ve ön işleme yaparken GPU boştur (kesikli kutu). Çıkarım çekirdekleri sıkışık dizilir. Son işleme çok sayıda kısa çekirdek başlatır; GPU çekirdekleri başlatma hızına bağlanır. `Synchronize` CPU'yu GPU bitene kadar bekletir; sonra DtoH kopyası gelir.*

İkinci sezgi kuyruktan gelir. Bir sunucuya saniyede *λ* istek geliyor ve her istek sistemde ortalama *W* saniye kalıyorsa, içeride ortalama *λW* istek vardır. Bu cümle Little yasasıdır. Bir mağazaya dakikada 2 kişi giriyor ve her biri 10 dakika kalıyorsa, içeride ortalama 20 kişi vardır. GPU sunucusunda "içerideki istek" eşzamanlı istek (concurrency) demektir.

![Little yasası: sistemdeki istek sayısı N(t) basamak fonksiyonu ve altındaki alan](gorsel/k5-sek-02.png)

*Şekil 2. Little yasasının resmi. Mavi basamak çizgisi *N*(*t*)'dir: her gelişte bir artar, her çıkışta bir azalır. Alttaki yeşil çubuklar dört isteğin sistemde kaldığı aralıklardır. Mavi alanı iki yoldan sayabilirsin: dikey dilimlerle (∫ *N* *dt*) ya da yatay çubuklarla (Σ *W*ᵢ). İkisi aynı alanı verir: 10,5.*

### Matematik: adım adım

#### 1. Gecikme ve verim

*i*. istek *a*ᵢ anında gelir, *d*ᵢ anında yanıtlanır.

- **Gecikme (latency):** *W*ᵢ = *d*ᵢ − *a*ᵢ. Tek bir isteğin yaşadığı süredir. Birimi saniye ya da milisaniye.
- **Verim (throughput):** [0, *T*] penceresinde tamamlanan istek sayısı *n* ise *X* = *n*/*T*. Birimi istek/s ya da görüntü/s.

Batch ile çalışan bir modelde *B* görüntü tek çağrıda işlenir. Çağrı `t_B` sürüyorsa ve çağrılar arka arkaya geliyorsa `X = B/t_B` olur. Her görüntünün gecikmesi ise en az `t_B`'dir. *B* büyüdükçe `t_B` artar ama genelde *B*'den yavaş artar: verim artar, gecikme de artar. Bu ikisi aynı sayı değildir; birini iyileştirmek ötekini kötüleştirebilir (Şekil 4, sağ panel).

> **Sonuç: iki ayrı ölçü.** Gecikme tek isteğin süresidir (*W*ᵢ); verim birim zamanda biten iştir (*X* = *n*/*T*). Batch verimi artırır, gecikmeyi de artırır.

#### 2. Uçtan uca gecikmenin bileşenleri

Bir istek beş aşamadan geçer. Her aşamanın süresi *t*ₖ olsun:

![Türetme kartı: 2. Uçtan uca gecikmenin bileşenleri](gorsel/k5-tur-01.png)

*Türetme kartı: Uçtan uca gecikmenin bileşenleri (adımlar numaralı).*

Aşamalar sırayla ve örtüşmeden çalışırsa uçtan uca gecikme toplamdır:

![Formül: W = t_{kç} + t_{ön} + t_{kp} + t_{ç} + t_{son}](gorsel/k5-form-01.png)

**Boru hattı verimi (ispat).** Aşamalar farklı kaynaklarda çalışabilir: kod çözme bir CPU iş parçacığında, çıkarım GPU'da. *r* kaynağının bir istek için harcadığı meşgul süre *s*ᵣ olsun (o kaynaktaki aşama sürelerinin toplamı).

![Türetme kartı: 2. Uçtan uca gecikmenin bileşenleri](gorsel/k5-tur-02.png)

*Türetme kartı: Uçtan uca gecikmenin bileşenleri (adımlar numaralı).*

Örtüşme yoksa (her şey tek iş parçacığında, sırayla) *X* = 1/*W* olur. Örtüşme varsa verim en yavaş kaynağa bağlanır, gecikme ise yine aşamaların toplamından az olamaz. Sonuç: verimi artırmak için en yavaş kaynağı hızlandır; gecikmeyi azaltmak için toplamdaki en büyük terimi küçült. İkisi farklı aşamayı işaret edebilir.

> **Sonuç: bileşenler.** Sırayla: *W* = Σₖ *t*ₖ, *X* = 1/*W*. Örtüşmeyle: *X* ≤ 1/maxᵣ *s*ᵣ, *W* ≥ Σₖ *t*ₖ.

#### 3. Yüzdelik gecikme: p50, p95, p99

**Tanım.** *q* yüzdeliği (percentile), isteklerin *q* kesrinin altında kaldığı gecikmedir. p50 ortanca (median), p99 en yavaş %1'in eşiğidir. Elimizde *n* ölçüm var. Bunları küçükten büyüğe sırala: *x*₍₀₎ ≤ *x*₍₁₎ ≤ … ≤ *x*₍ₙ₋₁₎ (0 tabanlı, kodla aynı).

**Doğrusal aradeğerli tahmin (adım adım).**

![Türetme kartı: 3. Yüzdelik gecikme: p50, p95, p99](gorsel/k5-tur-03.png)

*Türetme kartı: Yüzdelik gecikme: p50, p95, p99 (adımlar numaralı).*

Bu, NumPy'nin `np.percentile` fonksiyonunun varsayılan (`method="linear"`) kuralıdır. Kodun 1. bölümü kendi `yuzdelik` fonksiyonunu 200 rastgele örnekte NumPy ile karşılaştırır.

**Ortalama neden yetmez (iki gerekçe).**

![Türetme kartı: 3. Yüzdelik gecikme: p50, p95, p99](gorsel/k5-tur-04.png)

*Türetme kartı: Yüzdelik gecikme: p50, p95, p99 (adımlar numaralı).*

**Kuyruk neden büyür.** Bir sonuç *k* bağımsız isteğin hepsini bekliyorsa (bir klipteki *k* kare ya da *k* alt hizmete dağılan bir istek), hiçbirinin p99'u aşmama olasılığı 0,99ᵏ'dır. *k* = 100 için `0,99^100 = e^(100ln0,99) = e^(−1,005) ≈ 0,366`. Yani 100 karelik kliplerin yaklaşık %63'ünde en az bir kare p99'dan yavaştır. Varsayım: karelerin gecikmeleri bağımsızdır. Gerçekte gecikmeler ilişkilidir (aynı anda gelen bir yük hepsini yavaşlatır); bu durumda oran farklı olur ama yön aynıdır: p99 kullanıcı deneyiminde nadir değildir.

**p99 için kaç ölçüm gerekir.** Gerçek *q* yüzdeliğinin üstüne düşen ölçüm sayısı *K* olsun. Her ölçüm bağımsız ve 1 − *q* olasılıkla üstte kalır (varsayım: ölçümler bağımsız ve aynı dağılımlı). O zaman *K* ∼ Binom(*n*, 1 − *q*):

![Formül: \mathbb{E}[K] = n(1-q), \qquad \mathrm{Var}[K] = n\,q\,(1-q)](gorsel/k5-form-02.png)

p99 için *q* = 0,99. *n* = 100: 𝔼[*K*] = 1, standart sapma √(100·0,99·0,01) ≈ 0,995. Tahmin bir ya da iki ölçüme dayanır ve çok oynaktır. *n* = 1000: 10 ± 3,15. Pratik kural: kuyrukta en az 10 ölçüm kalsın; *n*(1 − *q*) ≥ 10, yani p99 için *n* ≥ 1000, p99,9 için *n* ≥ 10 000. Kodun 1. bölümü bunu ölçer: p99 tahmininin standart sapması *n* on katına çıkınca yaklaşık √(10) ≈ 3,16 kat düşer.

> **Sonuç: yüzdelik.** `x̂_q = x_((j)) + f(x_((j+1)) − x_((j)))`, *h* = (*n* − 1)*q*. Gecikmeyi p50, p95, p99 ve en büyük değerle raporla. p99 için en az 1000 ölçüm al.

#### 4. Ölçüm yöntemi

Temel kurallar Aşama 3, Ders 0028'de: ısınma, tekrar, `synchronize`, ortanca. Burada çıkarıma özgü dört ek vardır.

![Türetme kartı: 4. Ölçüm yöntemi](gorsel/k5-tur-05.png)

*Türetme kartı: Ölçüm yöntemi (adımlar numaralı).*

#### 5. Little yasası: *L* = *λW*

**Önerme.** [0, *T*] penceresinin başında ve sonunda sistem boş olsun. *N*(*t*) *t* anında sistemdeki istek sayısı, *L* = (1/*T*) ∫₀ᵀ *N*(*t*) *dt* zaman ortalaması, *λ* = *n*/*T* geliş hızı, *W̄* = (1/*n*) Σᵢ *W*ᵢ ortalama gecikme olsun. O zaman *L* = *λW̄*.

**İspat.**

![Türetme kartı: 5. Little yasası: L = λW](gorsel/k5-tur-06.png)

*Türetme kartı: Little yasası: L = λW (adımlar numaralı).*

**Varsayımlar.** (a) Pencere başında ve sonunda sistem boş. Boş değilse 3. adımda yalnız pencere içindeki parça sayılır; fark, pencere sınırını kesen isteklerin pencere dışında kalan süreleriyle sınırlıdır. Bu süreler sınırlıysa fark, *T* büyüdükçe 1/*T* ile sıfıra gider. Little'ın (1961) ispatı durağan süreçler içindir; bu limit biçimindeki örnek yol (sample-path) sürümü Stidham'a (1974) aittir. (b) İstek kaybolmaz: giren her istek çıkar. Reddedilen istekler ya hiç sayılmaz ya da sistemde kaldıkları süreyle sayılır; iki tarafta da aynı kural kullanılır. (c) Dağılım, sıra kuralı (FIFO ya da başka), sunucu sayısı hakkında hiçbir varsayım yoktur. Yasanın gücü budur.

**Çıkarım sunucusunda kullanım.** *L* eşzamanlı istek sayısı, *λ* kararlı durumda verim *X*, *W* gecikmedir: *L* = *X* *W*.

- Hedef 400 görüntü/s ve gecikme 20 ms ise sistemde ortalama 400·0,020 = 8 istek vardır. İstemci en çok 4 isteği aynı anda gönderiyorsa (*L* ≤ 4) ve gecikme 20 ms ise verim en çok 4/0,020 = 200 görüntü/s olur. Daha fazla verim için ya eşzamanlılığı artır ya gecikmeyi düşür.
- Batch *B* ile tek çağrı aynı anda *B* istek taşır. Çağrılar arka arkaya ise `X = B/t_B`, `W = t_B`, *L* = *XW* = *B*. *X*'i `B/t_B` diye hesaplayıp `t_B` ile çarpmak tanım gereği *B* verir; bu bir denetim değildir. Kodun 4d bölümü bu yüzden *X*'i pencerede biten görüntü sayısından (çağrılar arası boşluk dahil), *W̄*'yi çağrı başına ayrı ölçer ve *XW̄*'yi *B* ile karşılaştırır. *XW̄*, *B*'nin pencerede GPU çağrısının sürdüğü payla çarpımıdır; çağrılar arası boşluk büyüdükçe *B*'nin altına düşer.
- Little yasası yalnız ortalamalar arasındadır. Yüzdelikleri bağlamaz. Doluluk *ρ* = *λ* 𝔼[*S*] 1'e yaklaştıkça (*S*: hizmet süresi) kuyrukta bekleme ve özellikle p99 hızla büyür. Kodun 2. bölümündeki benzetimde *ρ* ≈ 0,91'de ortalama hizmet 6 ms iken gecikmenin p99'u yaklaşık 125 ms çıkar. Ders 0020 bunu dinamik batch ile ölçer.

> **Sonuç: Little.** *L* = *λW̄* tam bir alan özdeşliğidir: ∫ *N* *dt* = Σ *W*ᵢ. Sunucuda: eşzamanlı istek = verim × gecikme.

#### 6. Nsight Systems zaman çizelgesi

Nsight Systems bir sürecin tamamını kaydeder ve tek bir zaman ekseninde gösterir. Kullanıcı kılavuzuna göre CUDA izi "Runtime ve Driver çağrılarını" ve GPU'daki iş yükünü, yani bellek işlemlerini ve çekirdek yürütmelerini içerir. Zaman çizelgesinin satır ağacında şunlar bulunur:

- **CPU iş parçacıkları:** her iş parçacığı bir satırdır. CUDA API kullanan iş parçacıklarının altında ek alt satırlar açılır: CUDA API çağrıları (`cudaLaunchKernel`, `cudaMemcpyAsync`, `cudaStreamSynchronize`) ve NVTX aralıkları.
- **GPU düğümü:** satır ağacının altına yakın bir CUDA düğümü vardır. Bunun altında her CUDA bağlamı ve o bağlamın akışları (streams) görünür. Kılavuza göre çekirdekler mavi, bellek aktarımları kırmızı çizilir.
- **Bellek kopyaları:** yönü (HtoD, DtoH, DtoD) ve kaynak türü (sayfalanabilir ya da sayfa kilitli) ile görünür.

**Komut (bu makinede çalıştırılmadı).**

```
nsys profile -t cuda,nvtx --capture-range=cudaProfilerApi --capture-range-end=stop \
    -o 0005_resnet50 --stats=true \
    python 0005_cikarim_profili.py --nsys
nsys stats -r cuda_api_sum,cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,nvtx_sum 0005_resnet50.nsys-rep
```

- `-t cuda,nvtx` (`--trace`): izlenecek API'ler. Kılavuzdaki varsayılan küme cuda, opengl, nvtx ve osrt'dir. Gürültüyü azaltmak için yalnız ikisini seçiyoruz. Kılavuz cuDNN izinin Windows hedefinde olmadığını belirtir.
- `--capture-range=cudaProfilerApi`: kayıt programın başında değil, `cudaProfilerStart` çağrılınca başlar. PyTorch'ta `torch.cuda.profiler.start()` ve `stop()` bu çağrılardır. Böylece ısınma ve model yükleme izin dışında kalır.
- `--capture-range-end=stop`: aralık bitince kaydı durdur ama süreci öldürme (varsayılan `stop-shutdown`).
- `-o`: rapor adı; çıktı `.nsys-rep` uzantılıdır. `--stats=true` kayıttan sonra özet istatistik üretir ve bir SQLite veritabanı da oluşturur.
- `nsys stats -r ...`: rapordan tablo çıkarır. `cuda_api_sum` API çağrılarını, `cuda_gpu_kern_sum` çekirdekleri, `cuda_gpu_mem_time_sum` kopyaları, `nvtx_sum` NVTX aralıklarını süreye göre özetler.
- Kılavuzdaki bir örnekte `--pytorch=functions-trace-shapes,autograd-nvtx` seçeneği de geçer: PyTorch işlemlerini kendiliğinden NVTX aralığı olarak işaretler. Bu derste aralıkları elle koyuyoruz.

**NVTX ile bölge işaretleme.** NVTX (NVIDIA Tools Extension) programın kendi koduna ad verilmiş aralıklar koymasını sağlar. PyTorch belgesine göre `torch.cuda.nvtx.range(msg, *args, **kwargs)` bir bağlam yöneticisi ve süsleyicidir: kapsamın başında bir NVTX aralığı iter (push), sonunda çıkarır (pop). Ek argümanlar `msg.format()`'a gider. Aralıklar yığın gibi iç içe geçer. Kod:

```
with torch.cuda.nvtx.range("on_isleme"):
    x = on_isle_cpu(img)
with torch.cuda.nvtx.range("istek_{}", i):     # ad: istek_0, istek_1, ...
    hat.adim()
```

NVTX aralığı CPU zamanını işaretler. Zaman çizelgesinde bir aralığın altındaki CUDA API çağrıları o bölgenin başlattığı GPU işini gösterir. GPU işi CPU aralığından sonra da sürebilir; eşzamansızlık bu demektir. Kılavuz NVTX aralıklarının GPU zaman çizelgesine yansıtılabildiğini de belirtir: hangi CPU aralığının hangi GPU işini başlattığı görülür.

#### 7. Zaman çizelgesinde üç örüntü

![Türetme kartı: 7. Zaman çizelgesinde üç örüntü](gorsel/k5-tur-07.png)

*Türetme kartı: Zaman çizelgesinde üç örüntü (adımlar numaralı).*

#### 8. PyTorch profiler

PyTorch profiler işlem (operator) düzeyinde ölçer. CUDA tarafında CUPTI kullanır ve çekirdekleri hangi PyTorch işleminin başlattığını bilir. Ana parçalar (PyTorch profiler tarifi ve `torch.profiler` belgesi, sürüm 2.15):

- `profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True, profile_memory=True, with_stack=False, schedule=..., on_trace_ready=...)`. `record_shapes` işlem girdilerinin şekillerini kaydeder; `profile_memory` tensör belleğinin ayrılmasını ve bırakılmasını izler; `with_stack` işlemlerin kaynak dosya ve satırını kaydeder. Tarif bunun ek yük getirdiğini uyarır.
- `record_function("ad")`: istediğin kod aralığına ad verir. Tabloda ve izde ayrı satır olur. NVTX aralığının profiler'daki karşılığıdır. Kodda ikisini birlikte açan bir `bolge(ad, "ikisi")` yardımcısı var.
- `prof.key_averages().table(sort_by="cuda_time_total", row_limit=12)`: işlem tablosu. Sütunlar: *Self CPU* (işlemin kendi CPU süresi, çağırdıkları hariç), *CPU total* (çağırdıklarıyla birlikte), *Self CUDA* ve *CUDA total* (GPU süresi), *# of Calls*. `group_by_input_shape=True` aynı işlemi girdi şekline göre ayırır; `record_shapes=True` ister.
- `prof.export_chrome_trace("iz.json")`: Chrome iz biçiminde JSON. `chrome://tracing` ya da Perfetto ile açılır. Belgeye göre zamanlama kullanılıyorsa yalnız son döngü dışa aktarılır.
- Bellek profili: `profile_memory=True` ile tablo `sort_by="self_cuda_memory_usage"` sıralanır. Bellek zaman çizgisi için `export_memory_timeline(path, device)` vardır; belge bu yöntemi kullanımdan kalkmış (deprecated) diye işaretler ve yerine `torch.cuda.memory._record_memory_history` ile `torch.cuda.memory._export_memory_snapshot` önerir.

**Zamanlama (schedule) aritmetiği.** `schedule(wait, warmup, active, repeat, skip_first)` her `prof.step()` çağrısını bir adım sayar. Önce `skip_first` adım atlanır. Sonra bir döngü başlar: `wait` adım hiçbir şey kaydedilmez; `warmup` adım profiler çalışır ama sonuç atılır (tarif: başlangıçtaki ölçümler ek yükle bozuktur); `active` adım kaydedilir. Döngünün son aktif adımında iz hazırdır ve `on_trace_ready` çağrılır. Döngü uzunluğu *c* = wait + warmup + active. `repeat` > 0 ise gereken toplam adım:

![Formül: N_{adım} = s + r\cdot c \qquad (s = \texttt{skip_first},\ r = \texttt{repeat})](gorsel/k5-form-03.png)

Not: torch 2.15'te `schedule` bir de `skip_first_wait` parametresi taşır (varsayılan 0). Sıfırdan farklıysa ilk döngünün `wait` adımları atlanır ve sayım kayar. Formül `skip_first_wait = 0` içindir.

`repeat = 0` ise belgeye göre döngüler profil bitene kadar sürer.

![PyTorch profiler schedule: wait, warmup ve active adımları](gorsel/k5-sek-03.png)

*Şekil 3. `schedule(wait=1, warmup=2, active=5, repeat=1)`. Beyaz (çerçeveli) adım kaydedilmez; turuncu adımlarda profiler çalışır ama sonuç atılır; mavi adımlar ize girer. Son aktif adımda (yeşil) iz hazırdır. Toplam 0 + 1·(1 + 2 + 5) = 8 adım gerekir.*

#### 9. Darboğaz sınıflandırma tablosu

Aşama sürelerini dört sınıfa topla. En büyük paylı sınıf baskın darboğazdır. İlk müdahale o sınıfa göre seçilir.

![Tablo](gorsel/k5-tab-01.png)

Kural: bir seferde tek müdahale yap ve yeniden ölç. Darboğaz yer değiştirir; düzelttiğin aşamadan sonra bir sonraki en yavaş aşama baskın olur (Bölüm 2'deki maxᵣ *s*ᵣ).

#### 10. Profilcinin ölçüme kattığı yük

Ölçmek sistemi değiştirir. Üç etki vardır:

![Türetme kartı: 10. Profilcinin ölçüme kattığı yük](gorsel/k5-tur-08.png)

*Türetme kartı: Profilcinin ölçüme kattığı yük (adımlar numaralı).*

**Kısa pencere seçimi.** Isınmadan sonra, kararlı durumdan 3-10 adım yeter. Tek bir adım yetmez (rastlantısal bir yavaş adımı görebilirsin); yüzlerce adım izi büyütür ve görüntüleyiciyi yavaşlatır. `nsys`'te pencereyi `--capture-range=cudaProfilerApi` ile, PyTorch profiler'da `schedule` ile seç.

### Elle örnek

#### Örnek 1: on isteğin yüzdelikleri

On isteğin gecikmesi (ms): 10, 11, 10, 12, 11, 10, 13, 11, 10, 48. Sonuncusu yavaş bir istektir.

![Türetme kartı: Örnek 1: on isteğin yüzdelikleri](gorsel/k5-tur-09.png)

*Türetme kartı: Örnek 1: on isteğin yüzdelikleri (adımlar numaralı).*

#### Örnek 2: Little yasası, Şekil 2

![Türetme kartı: Örnek 2: Little yasası, Şekil 2](gorsel/k5-tur-10.png)

*Türetme kartı: Örnek 2: Little yasası, Şekil 2 (adımlar numaralı).*

#### Örnek 3: aşamalardan verim ve eşzamanlılık

Varsayımsal süreler (ms): kod çözme 6, ön işleme 4 (ikisi aynı CPU iş parçacığında), kopya 0,3, çıkarım 5, son işleme 0,5 (üçü GPU akışında).

![Türetme kartı: Örnek 3: aşamalardan verim ve eşzamanlılık](gorsel/k5-tur-11.png)

*Türetme kartı: Örnek 3: aşamalardan verim ve eşzamanlılık (adımlar numaralı).*

#### Örnek 4: zamanlama adımları

`schedule(wait=1, warmup=2, active=5, repeat=1)`, `skip_first=0`. Döngü *c* = 1 + 2 + 5 = 8. Adım 0: kayıt yok. Adım 1-2: ısınma. Adım 3-7: kayıt; adım 7 kaydet ve iz hazır. Adım 8 ve sonrası: kayıt yok (repeat bitti). Toplam `N_(adım) = 0 + 1·8 = 8`.

#### Örnek 5: p99 için örnek sayısı

*n* = 100: kuyrukta beklenen ölçüm 100·0,01 = 1, standart sapma √(100·0,99·0,01) = √(0,99) = 0,995. *n* = 1000: 10 ± √(9,9) = 10 ± 3,15. *n* = 10 000: 100 ± 9,95. Kuyruktaki sayının göreli belirsizliği 1/√(*n*(1 − *q*)) gibi azalır: %99,5, %31,5, %9,95.

Kodun 1. ve 2. bölümü Örnek 1, 2 ve 5'i (kuyruktaki sayının beklenen değeri ve standart sapması: 1 ± 0,995; 10 ± 3,146; 100 ± 9,950), 6. bölümün ilk satırı Örnek 4'ü doğrular.

### Kod: ölçüm, NVTX, profiler ve doğrulama

Dosya: `asama-8/kod/0005_cikarim_profili.py`. Çalıştırma (GPU kuralı: tek GPU süreci ve bellek kapısı):

```
asama-8\.venv-gpu\Scripts\python.exe araclar\gpu_calistir.py asama-8\.venv-gpu\Scripts\python.exe asama-8\kod\0005_cikarim_profili.py
```

Ortam: Python 3.12, PyTorch 2.15.0+cu132, torchvision 0.29.2, NumPy, Matplotlib, psutil. Model: `torchvision.models.resnet50(weights=None)`. Ağırlıklar rastgele (tohum 0); indirme yok. Ağırlıkların değeri süreyi değiştirmez: aynı mimari aynı çekirdekleri aynı şekillerle çalıştırır. Girdi: 16 yapay JPEG (1280×720, kalite 90; yumuşak desen + gürültü), video karesine benzer. Süre: birkaç dakika. Tepe GPU belleği 2608 MiB, 6 GB'ın çok altında (çıktının son satırı; 7. bölüm tepe sayacını sıfırladığı için betik tepe değeri ondan önce saklar).

**Yardımcı fonksiyonlar.**

- `yuzdelik(x, q)`: Bölüm 3'teki formül. `h = (n-1)*q/100`, `i = floor(h)`, `f = h - i`; sonuç `s[i] + f*(s[i+1]-s[i])`. Son elemanda `s[-1]` döner.
- `ozet(ms)`: n, ortalama, örneklem standart sapması (`ddof=1`), p50, p95, p99, en büyük. `ozet_yaz` bunu tek satır basar.
- `olc(fn, isinma, tekrar)`: önce `isinma` kez çağırır, `synchronize` yapar, sonra her çağrının duvar saati süresini ms olarak toplar. `fn`'in GPU işini kendisi bitirmesi gerekir (hat `.cpu()` ile biter; yalnız çıkarım ölçümünde `synchronize` lambda'nın içindedir).
- `smi()`: `nvidia-smi --query-gpu=...` ile SM saati, bellek saati, sıcaklık, güç, kullanılan bellek ve kullanım yüzdesi.
- `bolge(ad, etiket)`: bölge işaretleyici. `"nvtx"`: yalnız `torch.cuda.nvtx.range`. `"ikisi"`: `contextlib.ExitStack` ile NVTX aralığı ve `record_function` birlikte açılır; böylece aynı ad hem `nsys`'te hem PyTorch profiler'da görünür. `"yok"`: hiçbir şey yapmayan bağlam.
- `on_isle_cpu` / `on_isle_gpu`: aynı işlem iki cihazda: `uint8`'den `float`'a, 255'e bölme, 224×224'e çift doğrusal küçültme (`antialias=True`), ImageNet ortalamasını çıkarma ve standart sapmaya bölme.
- `son_isle_iyi`: softmax ve en iyi 5; iki `.cpu()`. `son_isle_kotu`: aynı sonucu 200 dilimde hesaplar (her dilimde çıkarma ve üs alma: 400 küçük çekirdek). Küçük çekirdek yığınını bilerek üretir.
- `Hat.adim(etiket, ayrinti, gpu_on, kotu_son)`: bir isteği baştan sona işler. `ayrinti=True` ise her aşamadan sonra `synchronize` ve saat okuması yapar (aşama dökümü). `gpu_on=True` ise önce `uint8` kare kopyalanır, ön işleme GPU'da yapılır.
- `iz_profili`: `schedule(wait=1, warmup=2, active=aktif, repeat=1)` ile profil alır; `on_trace_ready` içinde Chrome izini geçici klasöre yazar; aktif adımların duvar saati süresini döndürür. `iz_oku` JSON'dan `"ph": "X"` (süreli) olayları alır. `birlesim` aralıkların birleşiminin uzunluğunu hesaplar (Bölüm 7'deki GPU doluluk oranı için): aralıkları başlangıca göre sıralar, önceki bitişin içinde kalanı atlar, taşan kısmı ekler.

**Bölümler.**

1. Yüzdelik: Örnek 1'in değerleri; 200 rastgele lognormal örnekte (boyut 2-500) kendi fonksiyon ile `np.percentile` farkı, eşik 10⁻⁹. Sonra *n* = 100, 1000, 10 000 için 300'er tekrar: p99 tahmininin ortalaması ve standart sapması. Lognormalin gerçek p99'u `e^(μ+σz_(0,99))`, `z_(0,99) = 2,3263`.
2. Little: Örnek 2 (sayısal integral, 900 001 nokta). Sonra tek sunuculu FIFO kuyruk: 20 000 Poisson geliş (150 istek/s), hizmet 5 ms + üstel 1 ms. *N*(*t*) alanı olay süpürmesiyle tam hesaplanır: gelişler +1, çıkışlar −1, zamana göre sıralı birikimli toplam *N*; alan Σ *N*ₖ Δ*t*ₖ. `np.lexsort` aynı andaki olaylarda çıkışı (−1) önce koyar. Eşik: göreli fark < 10⁻⁹.
3. Donanım ve sürüm raporu; başta `nvidia-smi`.
4. Hat. 4.0: CPU ön işlemenin iş parçacığı sayısına duyarlılığı ("Ölçüm ortamı notu" kutusuna bak). 4a: taze modelin ilk 30 çağrısı. 4b: 300 isteklik aşama dökümü (aşama başına `synchronize`). 4c: 1000 isteklik uçtan uca ölçüm (ara eşzamanlama yok). 4d: batch taraması *B* = 1, 4, 16, 32 ve Little denetimi: *X* pencerede biten görüntü sayısından, *W̄* çağrı başına ölçülür; *XW̄* ile *B* karşılaştırılır. 4e: 12 s sürekli yük, saniye saniye verim, saat, sıcaklık, güç.
5. NVTX yükü: etiketsiz ve NVTX'li istekler sırayla (ABAB), 400'er; tek push/pop çiftinin süresi. `--nsys` kipi: 30 ısınma, sonra `torch.cuda.profiler.start()`, 20 istek (her biri `istek_i` NVTX aralığında), `stop()`.
6. PyTorch profiler: `schedule` eylemleri (Örnek 4); kötü son işlemeli hatta 5 aktif adım; işlem tablosu (`cuda_time_total`) ve bellek tablosu (`self_cuda_memory_usage`); izden olay sayıları; son adımın zaman çizelgesi, GPU doluluk oranı, en uzun GPU boşluğu, eşzamanlama adayları; Şekil 5. Sonra iki son işlemenin eşdeğerliği (eşik 10⁻⁶) ve süresi.
7. Profilcinin yükü: beş yapılandırma (aktif adım, `with_stack`, `profile_memory`). Her birinin hemen öncesinde profilcisiz taban ölçülür (100 istek); yavaş kaymalar karşılaştırmayı bozmasın.
8. Darboğaz: iki hat (CPU ön işleme, GPU ön işleme) için aşama medyanları, sınıf payları (GPU'da çalışan ön işleme "GPU hesabı" sınıfına sayılır), baskın sınıf ve ilk müdahale; uçtan uca 500'er istek sırayla (ABAB); iki ön işlemenin sayısal eşdeğerliği (eşik 10⁻³).

```
"""Ders 0005 — Çıkarım profili: Nsight Systems ve PyTorch profiler.

Bölümler:
  1. Yüzdelik yardımcısı: elle örnek, np.percentile ile karşılaştırma, p99 için örnek sayısı
  2. Little yasası: kuyruk benzetimi, L = lambda * W denetimi
  3. Donanım ve sürüm raporu (nvidia-smi: saat, sıcaklık, güç)
  4. ResNet-50 uçtan uca hat: kod çözme, ön işleme, kopya, çıkarım, son işleme (NVTX ile)
     ısınma eğrisi, aşama dökümü, p50/p95/p99, batch ile gecikme ve verim, sürekli yükte saat
  5. NVTX yükü ve nsys penceresi (--nsys kipi: cudaProfilerStart/Stop arası 20 adım)
  6. PyTorch profiler: schedule, record_function, işlem tablosu, Chrome izi, bellek,
     izden zaman çizelgesi (boşluk, eşzamanlama, küçük çekirdek yığını)
  7. Profilcinin yükü: gecikme, süreç belleği, iz boyutu ve pencere uzunluğu
  8. Darboğaz sınıflandırma ve ilk müdahale (CPU ön işleme -> GPU ön işleme)

Çalıştırma (GPU kuralı):
  python araclar/gpu_calistir.py asama-8/.venv-gpu/Scripts/python.exe asama-8/kod/0005_cikarim_profili.py
nsys ile (bu makinede nsys yok; çalıştırılmadı):
  nsys profile -t cuda,nvtx --capture-range=cudaProfilerApi --capture-range-end=stop \
      -o 0005_resnet50 --stats=true python 0005_cikarim_profili.py --nsys
"""
import argparse
import contextlib
import json
import math
import os
import platform
import subprocess
import tempfile
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import psutil
import torch
import torch.nn.functional as F
import torchvision
from torch.profiler import ProfilerActivity, profile, record_function, schedule
from torchvision.io import decode_jpeg, encode_jpeg

CIKTI = Path(__file__).resolve().parent / "cikti"
CIHAZ = "cuda"
ORT = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)   # ImageNet ortalaması
SS = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)    # ImageNet standart sapması


# ---------------------------------------------------------------- ölçüm yardımcısı
def yuzdelik(x, q):
    """Doğrusal aradeğerli yüzdelik (NumPy 'linear' yöntemi). q: 0..100."""
    s = sorted(x)
    n = len(s)
    h = (n - 1) * q / 100.0          # 0 tabanlı sıra konumu
    i = math.floor(h)
    f = h - i                         # kesir kısmı: iki komşu arasında ağırlık
    if i + 1 >= n:
        return float(s[-1])
    return float(s[i] + f * (s[i + 1] - s[i]))


def ozet(ms):
    """Gecikme listesinden rapor satırı (ms)."""
    a = np.asarray(ms, dtype=float)
    return {"n": len(a), "ort": a.mean(), "std": a.std(ddof=1), "p50": yuzdelik(a, 50),
            "p95": yuzdelik(a, 95), "p99": yuzdelik(a, 99), "max": a.max()}


def ozet_yaz(ad, o):
    print(f"{ad:<26s} n={o['n']:4d} ort={o['ort']:7.3f} std={o['std']:6.3f} "
          f"p50={o['p50']:7.3f} p95={o['p95']:7.3f} p99={o['p99']:7.3f} max={o['max']:7.3f}")


def olc(fn, isinma, tekrar):
    """Her çağrının duvar saati süresi (ms). fn GPU işini kendisi bitirmeli (.cpu() ya da sync)."""
    for _ in range(isinma):
        fn()
    torch.cuda.synchronize()
    sureler = []
    for _ in range(tekrar):
        t0 = time.perf_counter()
        fn()
        sureler.append((time.perf_counter() - t0) * 1e3)
    return sureler


def smi():
    """nvidia-smi'den saat, sıcaklık, güç, bellek."""
    alan = "clocks.sm,clocks.mem,temperature.gpu,power.draw,memory.used,utilization.gpu"
    c = subprocess.run(["nvidia-smi", f"--query-gpu={alan}", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True).stdout.strip().split(", ")
    return dict(zip(["sm_mhz", "mem_mhz", "sic_c", "guc_w", "bellek_mib", "kullanim"], c))


# ---------------------------------------------------------------- hat aşamaları
def bolge(ad, etiket):
    """etiket: 'nvtx' (yalnız NVTX), 'ikisi' (NVTX + record_function), 'yok'."""
    if etiket == "yok":
        return contextlib.nullcontext()
    if etiket == "nvtx":
        return torch.cuda.nvtx.range(ad)
    yigin = contextlib.ExitStack()
    yigin.enter_context(torch.cuda.nvtx.range(ad))
    yigin.enter_context(record_function(ad))
    return yigin


def on_isle_cpu(img):
    """uint8 CHW -> float 1x3x224x224, CPU'da."""
    x = img.unsqueeze(0).float().div_(255)
    x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False, antialias=True)
    return (x - ORT) / SS


def on_isle_gpu(img_gpu, ort_g, ss_g):
    x = img_gpu.unsqueeze(0).float().div_(255)
    x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False, antialias=True)
    return (x - ort_g) / ss_g


def son_isle_iyi(logit):
    p = logit.softmax(1)
    deger, sinif = p.topk(5, dim=1)
    return deger.cpu(), sinif.cpu()            # .cpu(): eşzamanlama noktası


def son_isle_kotu(logit):
    """Aynı sonucu sınıf sınıf hesaplar: yüzlerce küçük çekirdek."""
    p = []
    m = logit.max(dim=1, keepdim=True).values
    for k in range(0, 1000, 5):                # 200 dilim; her dilimde 2 küçük çekirdek
        p.append((logit[:, k:k + 5] - m).exp())
    e = torch.cat(p, dim=1)
    e = e / e.sum(dim=1, keepdim=True)
    deger, sinif = e.topk(5, dim=1)
    return deger.cpu(), sinif.cpu()


class Hat:
    def __init__(self, model, jpegler):
        self.model = model
        self.jpegler = jpegler
        self.i = 0
        self.ort_g = ORT.to(CIHAZ)
        self.ss_g = SS.to(CIHAZ)

    def adim(self, etiket="nvtx", ayrinti=False, gpu_on=False, kotu_son=False):
        """Bir isteği baştan sona işler. ayrinti=True: her aşamadan sonra sync + saat (ms)."""
        z = {}
        jpeg = self.jpegler[self.i % len(self.jpegler)]
        self.i += 1

        def damga(ad, t0):
            if ayrinti:
                torch.cuda.synchronize()
                z[ad] = (time.perf_counter() - t0) * 1e3
            return time.perf_counter()

        t = time.perf_counter()
        with torch.inference_mode():
            with bolge("kod_cozme", etiket):
                img = decode_jpeg(jpeg)                       # CPU, uint8 3xHxW
            t = damga("kod_cozme", t)
            if gpu_on:
                with bolge("kopya", etiket):
                    g = img.to(CIHAZ)                         # uint8 tam kare
                t = damga("kopya", t)
                with bolge("on_isleme", etiket):
                    x = on_isle_gpu(g, self.ort_g, self.ss_g)
                t = damga("on_isleme", t)
            else:
                with bolge("on_isleme", etiket):
                    x = on_isle_cpu(img)
                t = damga("on_isleme", t)
                with bolge("kopya", etiket):
                    x = x.to(CIHAZ)                           # float 1x3x224x224
                t = damga("kopya", t)
            with bolge("cikarim", etiket):
                logit = self.model(x)
            t = damga("cikarim", t)
            with bolge("son_isleme", etiket):
                sonuc = son_isle_kotu(logit) if kotu_son else son_isle_iyi(logit)
            damga("son_isleme", t)
        return z, sonuc


def jpeg_uret(adet, h=720, w=1280, tohum=0):
    """Video karesine benzeyen yumuşak desen + gürültü; JPEG kalite 90."""
    g = torch.Generator().manual_seed(tohum)
    yy, xx = torch.meshgrid(torch.linspace(0, 1, h), torch.linspace(0, 1, w), indexing="ij")
    cikti = []
    for k in range(adet):
        faz = 6.28 * k / adet
        kanal = [torch.sin(8 * xx + faz + c) * torch.cos(5 * yy - c) for c in range(3)]
        img = (torch.stack(kanal) * 0.5 + 0.5) * 200 + torch.rand(3, h, w, generator=g) * 55
        cikti.append(encode_jpeg(img.clamp(0, 255).to(torch.uint8), quality=90))
    return cikti


# ---------------------------------------------------------------- 1. yüzdelik
def bolum1():
    print("=== 1. Yüzdelik yardımcısı ===")
    ornek = [10, 11, 10, 12, 11, 10, 13, 11, 10, 48]          # elle örnekteki 10 istek (ms)
    print("sıralı:", sorted(ornek))
    print(f"ortalama={np.mean(ornek):.2f}")
    for q in (50, 90, 95, 99):
        print(f"p{q}: kendi={yuzdelik(ornek, q):.4f}  np.percentile={np.percentile(ornek, q):.4f}")
    rng = np.random.default_rng(0)
    en_buyuk = 0.0
    for _ in range(200):
        x = rng.lognormal(2.0, 0.5, size=rng.integers(2, 500))
        for q in (1, 50, 95, 99, 99.9):
            en_buyuk = max(en_buyuk, abs(yuzdelik(x, q) - np.percentile(x, q)))
    print(f"200 rastgele örnekte en büyük |kendi - numpy| = {en_buyuk:.2e}  (eşik 1e-9) ->",
          "GEÇTİ" if en_buyuk < 1e-9 else "KALDI")
    # p99 tahmininin dağılımı: n küçükse kuyrukta çok az örnek var
    gercek = math.exp(2.0 + 0.5 * 2.3263479)                  # lognormal p99 = exp(mu + sigma*z_0.99)
    for n in (100, 1000, 10000):
        tah = [yuzdelik(rng.lognormal(2.0, 0.5, size=n), 99) for _ in range(300)]
        print(f"n={n:5d}: p99 tahmini ort={np.mean(tah):6.3f} std={np.std(tah):5.3f} "
              f"(gerçek {gercek:.3f}); kuyruktaki örnek = {n * 0.01:.0f} +- {math.sqrt(n * 0.99 * 0.01):.3f}")


# ---------------------------------------------------------------- 2. Little
def bolum2():
    print("\n=== 2. Little yasası ===")
    # elle örnek (Şekil 2): dört istek, gözlem penceresi [0, 9] s
    ag = np.array([0.5, 1.5, 2.0, 6.0])
    dg = np.array([3.0, 4.5, 5.0, 8.0])
    tt = np.linspace(0, 9, 900001)
    Nt = ((tt[:, None] >= ag) & (tt[:, None] < dg)).sum(1)
    print(f"elle örnek: W={dg - ag}, toplam W={np.sum(dg - ag):.2f}, alan (sayısal)={np.trapezoid(Nt, tt):.4f}, "
          f"L={np.trapezoid(Nt, tt) / 9:.4f}, lambda*W_ort={4 / 9 * np.mean(dg - ag):.4f}")
    print("tek sunuculu FIFO kuyruk benzetimi:")
    rng = np.random.default_rng(0)
    n = 20000
    lam_gelis = 150.0                                          # istek/s
    gelis = np.cumsum(rng.exponential(1 / lam_gelis, n))      # Poisson gelişler
    hizmet = 0.005 + rng.exponential(0.001, n)                # 5 ms sabit + üstel 1 ms (ort. 6 ms)
    bitis = np.empty(n)
    serbest = 0.0
    for i in range(n):                                         # FIFO: sunucu boşalınca başla
        bas = max(gelis[i], serbest)
        bitis[i] = bas + hizmet[i]
        serbest = bitis[i]
    W = bitis - gelis
    T = bitis[-1]                                              # [0, T]: başta ve sonda sistem boş
    # N(t) alanı: olayları sırala, her aralıkta N sabit
    olay = np.concatenate([np.stack([gelis, np.ones(n)], 1), np.stack([bitis, -np.ones(n)], 1)])
    olay = olay[np.lexsort((olay[:, 1], olay[:, 0]))]
    N = np.cumsum(olay[:, 1])
    alan = np.sum(N[:-1] * np.diff(olay[:, 0])) + N[-1] * (T - olay[-1, 0])
    L = alan / T
    lam = n / T
    print(f"T={T:.3f} s, lambda=n/T={lam:.3f} istek/s, W_ort={W.mean() * 1e3:.4f} ms")
    print(f"L (zaman ortalaması) = {L:.6f};  lambda*W = {lam * W.mean():.6f};  "
          f"göreli fark = {abs(L - lam * W.mean()) / L:.2e} (eşik 1e-9) ->",
          "GEÇTİ" if abs(L - lam * W.mean()) / L < 1e-9 else "KALDI")
    print(f"doluluk rho = lambda*E[S] = {lam * hizmet.mean():.3f}; W p50={yuzdelik(W, 50) * 1e3:.2f} "
          f"p99={yuzdelik(W, 99) * 1e3:.2f} ms (hizmet ort. {hizmet.mean() * 1e3:.2f} ms)")


# ---------------------------------------------------------------- 3. rapor
def bolum3():
    print("\n=== 3. Donanım ve sürüm ===")
    p = torch.cuda.get_device_properties(0)
    surucu = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                            capture_output=True, text=True).stdout.strip()
    print(f"GPU: {p.name}, {p.total_memory / 2**30:.1f} GiB, SM sayısı {p.multi_processor_count}, "
          f"hesap yeteneği {p.major}.{p.minor}, sürücü {surucu}")
    print(f"CPU: {platform.processor()}, mantıksal çekirdek {os.cpu_count()}, "
          f"torch iş parçacığı {torch.get_num_threads()}")
    print(f"İS: {platform.system()} {platform.release()}; Python {platform.python_version()}; "
          f"torch {torch.__version__}; torchvision {torchvision.__version__}; "
          f"CUDA (torch) {torch.version.cuda}; cuDNN {torch.backends.cudnn.version()}")
    print("nvidia-smi (başta):", smi())


# ---------------------------------------------------------------- 4. uçtan uca hat
def bolum4(model, hat):
    print("\n=== 4. ResNet-50 uçtan uca hat (batch 1, FP32, 1280x720 JPEG) ===")
    sonuc = {}
    # 4.0 CPU iş parçacığı sayısı: makine başka işlerle doluyken aşırı abonelik
    img = decode_jpeg(hat.jpegler[0])
    varsayilan = torch.get_num_threads()
    for n_is in (varsayilan, 1):
        torch.set_num_threads(n_is)
        s = olc(lambda: on_isle_cpu(img), isinma=5, tekrar=40)
        print(f"CPU ön işleme, {n_is} iş parçacığı: p50={yuzdelik(s, 50):.3f} ms p95={yuzdelik(s, 95):.3f} ms")
    print(f"makine yükü: CPU %{psutil.cpu_percent(interval=1.0):.0f}, süreç sayısı {len(psutil.pids())}; "
          "bundan sonra torch iş parçacığı = 1")
    # 4a. ısınma: taze modelin ilk 30 çağrısı (yalnız çıkarım, girdi GPU'da)
    x = torch.randn(1, 3, 224, 224, device=CIHAZ)
    ilk = []
    with torch.inference_mode():
        for _ in range(30):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            model(x)
            torch.cuda.synchronize()
            ilk.append((time.perf_counter() - t0) * 1e3)
    print("ilk 5 çağrı (ms):", " ".join(f"{v:.2f}" for v in ilk[:5]),
          f"| 21-30. çağrıların medyanı {np.median(ilk[20:]):.2f} ms")
    sonuc["ilk"] = ilk

    # 4b. aşama dökümü: her aşamadan sonra sync (ölçüm için; hattı yavaşlatır)
    for _ in range(20):
        hat.adim(ayrinti=True)
    asama = {k: [] for k in ("kod_cozme", "on_isleme", "kopya", "cikarim", "son_isleme")}
    for _ in range(300):
        z, _s = hat.adim(ayrinti=True)
        for k, v in z.items():
            asama[k].append(v)
    print("aşama dökümü (her aşamadan sonra synchronize; ms):")
    for k, v in asama.items():
        ozet_yaz("  " + k, ozet(v))
    toplam_medyan = sum(np.median(v) for v in asama.values())
    sonuc["asama"] = asama

    # 4c. uçtan uca: ara sync yok
    e2e = olc(lambda: hat.adim(), isinma=20, tekrar=1000)
    o = ozet(e2e)
    ozet_yaz("uçtan uca (ara sync yok)", o)
    print(f"aşama medyanları toplamı {toplam_medyan:.3f} ms; uçtan uca p50 {o['p50']:.3f} ms; "
          f"oran {toplam_medyan / o['p50']:.3f}")
    print(f"ortalama p50'den %{100 * (o['ort'] / o['p50'] - 1):.1f} büyük; p99/p50 = {o['p99'] / o['p50']:.2f}")
    sonuc["e2e"] = e2e

    # 4d. batch: gecikme ve verim (yalnız çıkarım)
    # X: pencerede biten görüntü / pencere süresi (çağrılar arası boşluk dahil); W: her çağrının kendi süresi.
    # X*W_ort = B * (GPU çağrısının pencere içindeki payı): B'ye eşitliği tanım değil, ölçüm sonucudur.
    print("batch taraması (yalnız çıkarım, girdi GPU'da; 20 ısınma, 100 tekrar):")
    batch = []
    with torch.inference_mode():
        for B in (1, 4, 16, 32):
            xb = torch.randn(B, 3, 224, 224, device=CIHAZ)
            for _ in range(20):
                model(xb)
            torch.cuda.synchronize()
            s = []
            p0 = time.perf_counter()
            for _ in range(100):
                t0 = time.perf_counter()
                model(xb)
                torch.cuda.synchronize()
                s.append((time.perf_counter() - t0) * 1e3)
            pencere = time.perf_counter() - p0
            ob = ozet(s)
            verim = B / (ob["p50"] / 1e3)
            X = 100 * B / pencere
            batch.append((B, ob["p50"], ob["p99"], verim))
            print(f"  B={B:2d}: p50={ob['p50']:7.3f} ms p99={ob['p99']:7.3f} ms verim B/p50={verim:7.1f} görüntü/s | "
                  f"pencere X={X:7.1f}/s W_ort={ob['ort']:6.3f} ms X*W_ort={X * ob['ort'] / 1e3:6.3f} (B={B})")
    print(f"tepe GPU belleği (şimdiye dek): {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")
    sonuc["batch"] = batch

    # 4e. sürekli yük: 12 s batch 32, her saniye saat ve sıcaklık
    print("sürekli yük (B=32, 12 s; her satır 1 s):")
    xb = torch.randn(32, 3, 224, 224, device=CIHAZ)
    with torch.inference_mode():
        for s in range(12):
            t0 = time.perf_counter()
            adet = 0
            while time.perf_counter() - t0 < 1.0:
                model(xb)
                adet += 1
                if adet % 8 == 0:
                    torch.cuda.synchronize()
            torch.cuda.synchronize()
            gecen = time.perf_counter() - t0
            d = smi()
            if s in (0, 1, 2, 5, 8, 11):
                print(f"  s={s:2d}: {adet * 32 / gecen:7.1f} görüntü/s | SM {d['sm_mhz']} MHz, "
                      f"{d['sic_c']} C, {d['guc_w']} W, kullanım %{d['kullanim']}")
    return sonuc


# ---------------------------------------------------------------- 5. NVTX ve nsys
def bolum5(hat):
    print("\n=== 5. NVTX yükü (GPU ön işlemeli hat; etiketsiz ve NVTX'li istekler sırayla) ===")
    tur = {"yok": [], "nvtx": []}
    for _ in range(10):
        hat.adim(etiket="nvtx", gpu_on=True)
    for _ in range(400):                                        # ABAB: yavaş kaymalar iki tarafa eşit düşer
        for et in ("yok", "nvtx"):
            t0 = time.perf_counter()
            hat.adim(etiket=et, gpu_on=True)
            tur[et].append((time.perf_counter() - t0) * 1e3)
    p_yok, p_nvtx = yuzdelik(tur["yok"], 50), yuzdelik(tur["nvtx"], 50)
    print(f"p50 etiketsiz {p_yok:.3f} ms, NVTX ile {p_nvtx:.3f} ms, fark %{100 * (p_nvtx / p_yok - 1):+.2f}")
    # tek bir NVTX push/pop çiftinin süresi
    t0 = time.perf_counter()
    for _ in range(100000):
        torch.cuda.nvtx.range_push("x")
        torch.cuda.nvtx.range_pop()
    print(f"bir range_push+range_pop (araç bağlı değil): {(time.perf_counter() - t0) * 1e6 / 100000:.3f} us")


def nsys_kipi(hat):
    """nsys --capture-range=cudaProfilerApi ile kullanılır: yalnız start/stop arası kaydedilir."""
    for _ in range(30):
        hat.adim()                                              # ısınma pencere dışında
    torch.cuda.synchronize()
    torch.cuda.profiler.start()                                 # cudaProfilerStart
    for i in range(20):
        with torch.cuda.nvtx.range(f"istek_{i}"):
            hat.adim()
    torch.cuda.synchronize()
    torch.cuda.profiler.stop()                                  # cudaProfilerStop
    print("nsys kipi: 20 istek cudaProfilerStart/Stop arasında işlendi.")


# ---------------------------------------------------------------- 6. PyTorch profiler
def iz_profili(hat, aktif, kotu_son=False, yigin=False, bellek=True, gpu_on=False):
    """schedule(wait=1, warmup=2, active=aktif). Döner: prof, iz yolu, aktif adım süreleri."""
    yol = Path(tempfile.gettempdir()) / f"0005_iz_{aktif}_{int(kotu_son)}_{int(yigin)}.json"
    sureler = []

    def hazir(p):
        p.export_chrome_trace(str(yol))

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                 schedule=schedule(wait=1, warmup=2, active=aktif, repeat=1),
                 on_trace_ready=hazir, record_shapes=True, profile_memory=bellek,
                 with_stack=yigin) as prof:
        for adim_no in range(1 + 2 + aktif):
            t0 = time.perf_counter()
            hat.adim(etiket="ikisi", kotu_son=kotu_son, gpu_on=gpu_on)
            if adim_no >= 3:
                sureler.append((time.perf_counter() - t0) * 1e3)
            prof.step()
    return prof, yol, sureler


def iz_oku(yol):
    with open(yol, encoding="utf-8") as f:
        ev = json.load(f)["traceEvents"]
    return [e for e in ev if e.get("ph") == "X"]


def birlesim(araliklar):
    """Aralıkların birleşiminin toplam uzunluğu."""
    toplam, son = 0.0, -1e30
    for a, b in sorted(araliklar):
        if b <= son:
            continue
        toplam += b - max(a, son)
        son = b
    return toplam


def bolum6(hat):
    print("\n=== 6. PyTorch profiler (wait=1, warmup=2, active=5; kötü son işleme ile) ===")
    sch = schedule(wait=1, warmup=2, active=5, repeat=1)
    print("schedule eylemleri:", [sch(i).name for i in range(9)])
    prof, yol, _ = iz_profili(hat, aktif=5, kotu_son=True)
    ka = prof.key_averages()
    print(ka.table(sort_by="cuda_time_total", row_limit=12, max_name_column_width=34))
    print("bellek tablosu (self_cuda_memory_usage, ilk 6):")
    print(ka.table(sort_by="self_cuda_memory_usage", row_limit=6, max_name_column_width=34))

    ev = iz_oku(yol)
    kat = {}
    for e in ev:
        kat[e.get("cat", "?")] = kat.get(e.get("cat", "?"), 0) + 1
    print("iz olay sayıları:", dict(sorted(kat.items())))
    print(f"iz dosyası: {os.path.getsize(yol) / 2**20:.2f} MiB")

    # son ProfilerStep penceresini al
    adimlar = sorted([e for e in ev if e["name"].startswith("ProfilerStep#")], key=lambda e: e["ts"])
    a = adimlar[-1]
    t0, t1 = a["ts"], a["ts"] + a["dur"]
    icinde = lambda e: e["ts"] >= t0 and e["ts"] < t1
    cekirdek = [e for e in ev if e.get("cat") == "kernel" and icinde(e)]
    kopya = [e for e in ev if e.get("cat") in ("gpu_memcpy", "gpu_memset") and icinde(e)]
    api = [e for e in ev if e.get("cat") in ("cuda_runtime", "cuda_driver") and icinde(e)]
    bolgeler = [e for e in ev if e.get("cat") == "user_annotation" and icinde(e)
                and not e["name"].startswith("ProfilerStep")]
    gpu_mesgul = birlesim([(e["ts"], e["ts"] + e["dur"]) for e in cekirdek + kopya])
    kucuk = [e for e in cekirdek if e["dur"] < 5.0]
    print(f"son adım: {a['dur'] / 1e3:.3f} ms; çekirdek {len(cekirdek)} (5 us altı {len(kucuk)}), "
          f"kopya {len(kopya)}, CUDA API çağrısı {len(api)}")
    print(f"GPU meşgul {gpu_mesgul / 1e3:.3f} ms -> GPU doluluk oranı %{100 * gpu_mesgul / a['dur']:.1f}")
    for b in sorted(bolgeler, key=lambda e: e["ts"]):
        print(f"  bölge {b['name']:<11s} CPU {b['dur'] / 1e3:7.3f} ms")
    senk = [e for e in api if "Synchronize" in e["name"] or e["name"].startswith("cudaMemcpy")]
    for e in sorted(senk, key=lambda e: -e["dur"])[:3]:
        print(f"  eşzamanlama adayı: {e['name']} {e['dur'] / 1e3:.3f} ms")
    # en uzun GPU boşluğu
    gpu = sorted([(e["ts"], e["ts"] + e["dur"]) for e in cekirdek + kopya])
    bosluk = [(gpu[0][0] - t0, t0, gpu[0][0])]
    son = gpu[0][1]
    for s, b in gpu[1:]:
        if s > son:
            bosluk.append((s - son, son, s))
        son = max(son, b)
    bosluk.sort(reverse=True)
    print(f"  en uzun GPU boşluğu {bosluk[0][0] / 1e3:.3f} ms (adım başından {(bosluk[0][1] - t0) / 1e3:.3f} ms sonra)")
    ciz_zaman(t0, t1, bolgeler, api, cekirdek, kopya, bosluk[0])

    # küçük çekirdek yığını: kötü ve iyi son işleme
    logit = torch.randn(1, 1000, device=CIHAZ)
    with torch.inference_mode():
        d1, s1 = son_isle_iyi(logit)
        d2, s2 = son_isle_kotu(logit)
        print(f"son işleme eşdeğerliği: sınıflar aynı={torch.equal(s1, s2)}, "
              f"en büyük olasılık farkı={(d1 - d2).abs().max().item():.2e} (eşik 1e-6) ->",
              "GEÇTİ" if torch.equal(s1, s2) and (d1 - d2).abs().max().item() < 1e-6 else "KALDI")
        i = ozet(olc(lambda: son_isle_iyi(logit), 20, 300))
        k = ozet(olc(lambda: son_isle_kotu(logit), 20, 300))
    print(f"son işleme p50: vektörel {i['p50']:.3f} ms, sınıf sınıf {k['p50']:.3f} ms "
          f"({k['p50'] / i['p50']:.1f} kat)")
    os.remove(yol)


def ciz_zaman(t0, t1, bolgeler, api, cekirdek, kopya, bosluk):
    fig, (ax, az) = plt.subplots(2, 1, figsize=(11, 6.4), gridspec_kw={"height_ratios": [3.6, 2.2]})
    satir = {"CPU: NVTX/record_function": 3, "CPU: CUDA API": 2, "GPU: çekirdek": 1, "GPU: kopya": 0}
    renk = {"kod_cozme": "#7a3fb5", "on_isleme": "#c2571a", "kopya": "#b3261e",
            "cikarim": "#1f5fbf", "son_isleme": "#1a7f37"}
    for b in bolgeler:
        ax.broken_barh([((b["ts"] - t0) / 1e3, b["dur"] / 1e3)], (3 - 0.35, 0.7),
                       color=renk.get(b["name"], "gray"), alpha=0.85)
        dar = b["dur"] / (t1 - t0) < 0.08
        ax.text((b["ts"] - t0 + b["dur"] / 2) / 1e3, 3.5 if dar else 3, b["name"], ha="center",
                va="center", fontsize=7, color="black" if dar else "white")
    for e in api:
        senk = "Synchronize" in e["name"] or e["name"].startswith("cudaMemcpy")
        ax.broken_barh([((e["ts"] - t0) / 1e3, max(e["dur"], 2) / 1e3)], (2 - 0.3, 0.6),
                       color="#b3261e" if senk else "#5c6570")
    for e in cekirdek:
        ax.broken_barh([((e["ts"] - t0) / 1e3, max(e["dur"], 2) / 1e3)], (1 - 0.3, 0.6), color="#1f5fbf")
    for e in kopya:
        ax.broken_barh([((e["ts"] - t0) / 1e3, max(e["dur"], 2) / 1e3)], (0 - 0.3, 0.6), color="#b3261e")
    ax.axvspan((bosluk[1] - t0) / 1e3, (bosluk[2] - t0) / 1e3, color="#8a5a00", alpha=0.12)
    ax.text((bosluk[1] + bosluk[2] - 2 * t0) / 2e3, 1.55, f"GPU boşluğu {bosluk[0] / 1e3:.1f} ms",
            ha="center", fontsize=8, color="#8a5a00")
    ax.set_yticks(list(satir.values()))
    ax.set_yticklabels(list(satir.keys()), fontsize=8)
    ax.set_xlim(0, (t1 - t0) / 1e3)
    ax.set_ylim(-0.6, 3.8)
    ax.set_xlabel("adım başından süre (ms)")
    ax.set_title("PyTorch profiler izinden zaman çizelgesi (tek istek, kötü son işleme; çubuklar en az 2 us)",
                 fontsize=10)
    ax.grid(axis="x", alpha=0.3)
    # alt panel: son_isleme ortasından 0,5 ms, gerçek süreyle (en az genişlik yok)
    son = [b for b in bolgeler if b["name"] == "son_isleme"][0]
    z0 = son["ts"] + son["dur"] / 3
    z1 = z0 + 500.0
    zk = [e for e in cekirdek if e["ts"] < z1 and e["ts"] + e["dur"] > z0]
    za = [e for e in api if e["ts"] < z1 and e["ts"] + e["dur"] > z0]
    for e in za:
        az.broken_barh([((e["ts"] - z0) / 1e3, e["dur"] / 1e3)], (1 - 0.3, 0.6), color="#5c6570")
    for e in zk:
        az.broken_barh([((e["ts"] - z0) / 1e3, e["dur"] / 1e3)], (0 - 0.3, 0.6), color="#1f5fbf")
    mesgul = birlesim([(max(e["ts"], z0), min(e["ts"] + e["dur"], z1)) for e in zk])
    ax.axvspan((z0 - t0) / 1e3, (z1 - t0) / 1e3, ymin=0, ymax=1, fill=False, ec="black", lw=1)
    az.set_yticks([1, 0])
    az.set_yticklabels(["CPU: CUDA API", "GPU: çekirdek"], fontsize=8)
    az.set_xlim(0, 0.5)
    az.set_ylim(-0.6, 1.6)
    az.set_xlabel(f"yakınlaştırma: son_isleme içinden 0,5 ms (adım başından {(z0 - t0) / 1e3:.2f} ms sonra), gerçek süre")
    az.set_title(f"Yakınlaştırma: bu dilimde {len(zk)} çekirdek, GPU meşgul %{100 * mesgul / (z1 - z0):.0f}",
                 fontsize=10)
    az.grid(axis="x", alpha=0.3)
    print(f"  Şekil 5 yakınlaştırma: {len(zk)} çekirdek, GPU meşgul %{100 * mesgul / (z1 - z0):.1f} (0,5 ms dilim)")
    fig.tight_layout()
    fig.savefig(CIKTI / "0005_zaman_cizelgesi.png", dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------- 7. profilci yükü
def bolum7(hat):
    print("\n=== 7. Profilcinin yükü (GPU ön işlemeli hat) ===")
    surec = psutil.Process()
    satirlar = []
    for aktif, yigin, bellek in ((5, False, True), (20, False, False), (20, False, True),
                                 (20, True, True), (80, False, True)):
        taban = yuzdelik(olc(lambda: hat.adim(gpu_on=True), 10, 100), 50)   # her yapılandırmanın hemen öncesi
        torch.cuda.reset_peak_memory_stats()
        rss0 = surec.memory_info().rss
        prof, yol, sure = iz_profili(hat, aktif, yigin=yigin, bellek=bellek, gpu_on=True)
        rss1 = surec.memory_info().rss
        boyut = os.path.getsize(yol) / 2**20
        olay = len(iz_oku(yol))
        satirlar.append((aktif, yigin, bellek, taban, yuzdelik(sure, 50), (rss1 - rss0) / 2**20, boyut,
                         olay, torch.cuda.max_memory_allocated() / 2**20))
        del prof
        os.remove(yol)
    print("aktif  yığın  bellek  taban p50  profilli p50  yük%   RSS artışı(MiB)  iz(MiB)    olay  tepe GPU(MiB)")
    for a, y, b, t, p, r, sz, o, g in satirlar:
        print(f"{a:5d}  {str(y):5s}  {str(b):6s}  {t:9.3f}  {p:12.3f}  {100 * (p / t - 1):+5.0f}  "
              f"{r:15.1f}  {sz:7.2f}  {o:6d}  {g:12.0f}")
    a5, a80 = satirlar[0], satirlar[4]
    print(f"iz boyutu adım başına: active=5 -> {a5[6] / 5:.3f} MiB, active=80 -> {a80[6] / 80:.3f} MiB")


# ---------------------------------------------------------------- 8. darboğaz
SINIF = {"kod_cozme": "veri yükleme", "on_isleme": "CPU ön işleme", "kopya": "aktarım",
         "cikarim": "GPU hesabı", "son_isleme": "GPU hesabı"}
MUDAHALE = {"veri yükleme": "kod çözmeyi GPU'ya (nvJPEG/NVDEC) ya da ayrı iş parçacığına al; önden oku",
            "CPU ön işleme": "ön işlemeyi GPU'ya taşı; uint8 kopyala, GPU'da yeniden boyutla",
            "aktarım": "pinned bellek + non_blocking; uint8 gönder; kopyayı hesapla örtüştür",
            "GPU hesabı": "FP16/INT8, batch, TensorRT, CUDA Graphs; küçük çekirdekleri kaynaştır"}


def siniflandir(asama_ms, gpu_on=False):
    pay = {}
    for k, v in asama_ms.items():
        sinif = "GPU hesabı" if (gpu_on and k == "on_isleme") else SINIF[k]   # GPU'da çalışan ön işleme
        pay[sinif] = pay.get(sinif, 0.0) + v
    toplam = sum(pay.values())
    bas = max(pay, key=pay.get)
    return {k: v / toplam for k, v in pay.items()}, bas


def bolum8(hat):
    print("\n=== 8. Darboğaz sınıflandırma ve ilk müdahale ===")
    for ad, gpu_on in (("CPU ön işleme", False), ("GPU ön işleme", True)):
        for _ in range(20):
            hat.adim(ayrinti=True, gpu_on=gpu_on)
        top = {}
        for _ in range(200):
            z, _s = hat.adim(ayrinti=True, gpu_on=gpu_on)
            for k, v in z.items():
                top.setdefault(k, []).append(v)
        med = {k: float(np.median(v)) for k, v in top.items()}
        pay, bas = siniflandir(med, gpu_on)
        print(f"[{ad}] aşama medyanları (ms): " + ", ".join(f"{k}={v:.3f}" for k, v in med.items()))
        print("   paylar: " + ", ".join(f"{k} %{100 * v:.1f}" for k, v in pay.items()))
        print(f"   baskın: {bas} -> ilk müdahale: {MUDAHALE[bas]}")
    ta, tb = [], []
    for _ in range(500):                                        # ABAB: iki yol sırayla
        for liste, g in ((ta, False), (tb, True)):
            t0 = time.perf_counter()
            hat.adim(gpu_on=g)
            liste.append((time.perf_counter() - t0) * 1e3)
    a, b = ozet(ta), ozet(tb)
    ozet_yaz("uçtan uca CPU ön işleme", a)
    ozet_yaz("uçtan uca GPU ön işleme", b)
    # iki yolun girdisi aynı mı? (aynı JPEG, iki ön işleme)
    img = decode_jpeg(hat.jpegler[0])
    with torch.inference_mode():
        xc = on_isle_cpu(img).to(CIHAZ)
        xg = on_isle_gpu(img.to(CIHAZ), hat.ort_g, hat.ss_g)
    fark = (xc - xg).abs().max().item()
    print(f"CPU ve GPU ön işleme en büyük fark = {fark:.2e} (eşik 1e-3) ->", "GEÇTİ" if fark < 1e-3 else "KALDI")
    print(f"p50 hızlanma {a['p50'] / b['p50']:.2f} kat; p99 {a['p99']:.3f} -> {b['p99']:.3f} ms")
    return a, b


def ciz_olcum(s4):
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    ax[0].plot(range(1, 31), s4["ilk"], "o-", ms=3, color="#1f5fbf")
    ax[0].set_yscale("log")
    ax[0].set_xlabel("çağrı sırası")
    ax[0].set_ylabel("gecikme (ms, log)")
    ax[0].set_title("Isınma: taze ResNet-50, B=1", fontsize=10)
    ax[0].grid(alpha=0.3)
    e = np.asarray(s4["e2e"])
    ax[1].hist(e, bins=80, color="#9aa4af")
    o = ozet(e)
    for ad, d, r in (("p50", o["p50"], "#1a7f37"), ("ort", o["ort"], "#7a3fb5"),
                     ("p95", o["p95"], "#c2571a"), ("p99", o["p99"], "#b3261e")):
        ax[1].axvline(d, color=r, lw=1.5, label=f"{ad} {d:.2f}")
    ax[1].set_yscale("log")
    ax[1].set_xlabel("uçtan uca gecikme (ms)")
    ax[1].set_title("1000 istek, uçtan uca", fontsize=10)
    ax[1].legend(fontsize=8)
    ax[2].plot([b[1] for b in s4["batch"]], [b[3] for b in s4["batch"]], "o-", color="#c2571a")
    for b in s4["batch"]:
        ax[2].annotate(f"B={b[0]}", (b[1], b[3]), textcoords="offset points", xytext=(5, -10), fontsize=8)
    ax[2].set_xlabel("p50 gecikme (ms)")
    ax[2].set_ylabel("verim (görüntü/s)")
    ax[2].set_title("Batch: gecikme ve verim", fontsize=10)
    ax[2].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(CIKTI / "0005_olcum.png", dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nsys", action="store_true", help="yalnız nsys penceresini çalıştır")
    arg = ap.parse_args()
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = True
    CIKTI.mkdir(exist_ok=True)
    model = torchvision.models.resnet50(weights=None).eval().to(CIHAZ)   # ağırlık değeri süreyi değiştirmez
    hat = Hat(model, jpeg_uret(16))
    if arg.nsys:
        nsys_kipi(hat)
        return
    bolum1()
    bolum2()
    bolum3()
    s4 = bolum4(model, hat)
    ciz_olcum(s4)
    bolum5(hat)
    bolum6(hat)
    tepe = torch.cuda.max_memory_allocated()            # bolum7 tepe sayacını sıfırlar; önce sakla
    bolum7(hat)
    bolum8(hat)
    tepe = max(tepe, torch.cuda.max_memory_allocated())
    print("\nnvidia-smi (sonda):", smi())
    print(f"tepe GPU belleği (bütün betik): {tepe / 2**20:.0f} MiB")


if __name__ == "__main__":
    main()
```

**Çıktı** (bu makinede; RTX 5070 Ti canlı bir uygulamayla paylaşımlı; CPU başka işlerle yüklü). Kineto'nun stderr'e bastığı `profiler_start`/`profiler_stop` satırları ayrı akışta olduğu için burada yok.

```
=== 1. Yüzdelik yardımcısı ===
sıralı: [10, 10, 10, 10, 11, 11, 11, 12, 13, 48]
ortalama=14.60
p50: kendi=11.0000  np.percentile=11.0000
p90: kendi=16.5000  np.percentile=16.5000
p95: kendi=32.2500  np.percentile=32.2500
p99: kendi=44.8500  np.percentile=44.8500
200 rastgele örnekte en büyük |kendi - numpy| = 1.48e-12  (eşik 1e-9) -> GEÇTİ
n=  100: p99 tahmini ort=22.131 std=3.626 (gerçek 23.646); kuyruktaki örnek = 1 +- 0.995
n= 1000: p99 tahmini ort=23.436 std=1.268 (gerçek 23.646); kuyruktaki örnek = 10 +- 3.146
n=10000: p99 tahmini ort=23.663 std=0.415 (gerçek 23.646); kuyruktaki örnek = 100 +- 9.950

=== 2. Little yasası ===
elle örnek: W=[2.5 3.  3.  2. ], toplam W=10.50, alan (sayısal)=10.5000, L=1.1667, lambda*W_ort=1.1667
tek sunuculu FIFO kuyruk benzetimi:
T=132.436 s, lambda=n/T=151.016 istek/s, W_ort=34.0005 ms
L (zaman ortalaması) = 5.134636;  lambda*W = 5.134636;  göreli fark = 0.00e+00 (eşik 1e-9) -> GEÇTİ
doluluk rho = lambda*E[S] = 0.907; W p50=25.27 p99=125.45 ms (hizmet ort. 6.01 ms)

=== 3. Donanım ve sürüm ===
GPU: NVIDIA GeForce RTX 5070 Ti, 15.9 GiB, SM sayısı 70, hesap yeteneği 12.0, sürücü 621.14
CPU: AMD64 Family 26 Model 68 Stepping 0, AuthenticAMD, mantıksal çekirdek 16, torch iş parçacığı 8
İS: Windows 11; Python 3.12.10; torch 2.15.0+cu132; torchvision 0.29.2+cu132; CUDA (torch) 13.2; cuDNN 92600
nvidia-smi (başta): {'sm_mhz': '2887', 'mem_mhz': '13801', 'sic_c': '47.90', 'guc_w': '83.21', 'bellek_mib': '6004', 'kullanim': '52'}

=== 4. ResNet-50 uçtan uca hat (batch 1, FP32, 1280x720 JPEG) ===
CPU ön işleme, 8 iş parçacığı: p50=2.338 ms p95=11.642 ms
CPU ön işleme, 1 iş parçacığı: p50=6.788 ms p95=9.089 ms
makine yükü: CPU %100, süreç sayısı 654; bundan sonra torch iş parçacığı = 1
ilk 5 çağrı (ms): 3137.64 6.94 8.82 6.70 7.65 | 21-30. çağrıların medyanı 7.33 ms
aşama dökümü (her aşamadan sonra synchronize; ms):
  kod_cozme                n= 300 ort=  4.436 std= 0.592 p50=  4.333 p95=  5.305 p99=  7.038 max=  9.503
  on_isleme                n= 300 ort=  8.244 std= 1.312 p50=  8.069 p95= 10.505 p99= 12.277 max= 13.007
  kopya                    n= 300 ort=  0.332 std= 0.121 p50=  0.302 p95=  0.500 p99=  0.778 max=  1.356
  cikarim                  n= 300 ort=  8.003 std= 1.742 p50=  7.797 p95= 11.539 p99= 12.780 max= 16.151
  son_isleme               n= 300 ort=  0.429 std= 0.249 p50=  0.361 p95=  0.826 p99=  1.503 max=  2.544
uçtan uca (ara sync yok)   n=1000 ort= 20.775 std= 2.356 p50= 20.578 p95= 24.757 p99= 27.253 max= 31.970
aşama medyanları toplamı 20.861 ms; uçtan uca p50 20.578 ms; oran 1.014
ortalama p50'den %1.0 büyük; p99/p50 = 1.32
batch taraması (yalnız çıkarım, girdi GPU'da; 20 ısınma, 100 tekrar):
  B= 1: p50=  6.579 ms p99= 14.472 ms verim B/p50=  152.0 görüntü/s | pencere X=  142.8/s W_ort= 7.000 ms X*W_ort= 1.000 (B=1)
  B= 4: p50=  8.247 ms p99= 15.186 ms verim B/p50=  485.0 görüntü/s | pencere X=  473.1/s W_ort= 8.454 ms X*W_ort= 3.999 (B=4)
  B=16: p50= 12.986 ms p99= 15.580 ms verim B/p50= 1232.1 görüntü/s | pencere X= 1270.2/s W_ort=12.595 ms X*W_ort=15.998 (B=16)
  B=32: p50= 22.966 ms p99= 27.326 ms verim B/p50= 1393.4 görüntü/s | pencere X= 1338.7/s W_ort=23.902 ms X*W_ort=31.998 (B=32)
tepe GPU belleği (şimdiye dek): 2608 MiB
sürekli yük (B=32, 12 s; her satır 1 s):
  s= 0:  1343.6 görüntü/s | SM 2857 MHz, 57.70 C, 225.69 W, kullanım %95
  s= 1:  1346.0 görüntü/s | SM 2857 MHz, 57.87 C, 217.90 W, kullanım %96
  s= 2:  1346.4 görüntü/s | SM 2857 MHz, 58.64 C, 212.85 W, kullanım %95
  s= 5:  1345.3 görüntü/s | SM 2857 MHz, 59.55 C, 220.06 W, kullanım %97
  s= 8:  1351.0 görüntü/s | SM 2857 MHz, 59.30 C, 221.43 W, kullanım %95
  s=11:  1350.6 görüntü/s | SM 2857 MHz, 59.81 C, 219.38 W, kullanım %95

=== 5. NVTX yükü (GPU ön işlemeli hat; etiketsiz ve NVTX'li istekler sırayla) ===
p50 etiketsiz 13.239 ms, NVTX ile 13.209 ms, fark %-0.23
bir range_push+range_pop (araç bağlı değil): 0.432 us

=== 6. PyTorch profiler (wait=1, warmup=2, active=5; kötü son işleme ile) ===
schedule eylemleri: ['NONE', 'WARMUP', 'WARMUP', 'RECORD', 'RECORD', 'RECORD', 'RECORD', 'RECORD_AND_SAVE', 'NONE']
----------------------------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  
                              Name    Self CPU %      Self CPU   CPU total %     CPU total  CPU time avg     Self CUDA   Self CUDA %    CUDA total  CUDA time avg       CPU Mem  Self CPU Mem      CUDA Mem  Self CUDA Mem    # of Calls  
----------------------------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  
                           cikarim         0.00%       0.000us         0.00%       0.000us       0.000us      91.836ms       718.74%      91.836ms      18.367ms           0 B           0 B           0 B           0 B             5  
                        son_isleme         0.00%       0.000us         0.00%       0.000us       0.000us      78.437ms       613.87%      78.437ms      15.687ms           0 B           0 B           0 B           0 B             5  
                     ProfilerStep*         2.79%       7.635ms       100.00%     273.788ms      54.758ms       0.000us         0.00%      12.777ms       2.555ms           0 B     -13.18 MB           0 B      -2.89 MB             5  
                           cikarim         7.37%      20.192ms        34.70%      95.005ms      19.001ms       0.000us         0.00%      10.526ms       2.105ms           0 B           0 B      20.00 KB    -458.30 MB             5  
                      aten::conv2d         0.84%       2.308ms        13.22%      36.207ms     136.629us       0.000us         0.00%       9.311ms      35.134us           0 B           0 B     227.92 MB           0 B           265  
                 aten::convolution         0.97%       2.664ms        12.38%      33.898ms     127.918us       0.000us         0.00%       9.311ms      35.134us           0 B           0 B     227.92 MB           0 B           265  
                aten::_convolution         1.15%       3.146ms        11.41%      31.234ms     117.866us       0.000us         0.00%       9.311ms      35.134us           0 B           0 B     227.92 MB           0 B           265  
           aten::cudnn_convolution         4.51%      12.342ms        10.26%      28.089ms     105.995us       9.311ms        72.87%       9.311ms      35.134us           0 B           0 B     227.92 MB     227.92 MB           265  
_ZN5cudnn19engines_precompiled1...         0.00%       0.000us         0.00%       0.000us       0.000us       3.782ms        29.60%       3.782ms      11.459us           0 B           0 B           0 B           0 B           330  
                        son_isleme         7.54%      20.654ms        29.79%      81.574ms      16.315ms       0.000us         0.00%       2.141ms     428.207us         300 B           0 B           0 B      -1.03 MB             5  
_ZN17cutlass__5x_cudnn6KernelI6...         0.00%       0.000us         0.00%       0.000us       0.000us       1.865ms        14.60%       1.865ms      23.316us           0 B           0 B           0 B           0 B            80  
_ZN17cutlass__5x_cudnn6KernelI6...         0.00%       0.000us         0.00%       0.000us       0.000us       1.138ms         8.91%       1.138ms      15.173us           0 B           0 B           0 B           0 B            75  
----------------------------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  
Self CPU time total: 273.800ms
Self CUDA time total: 12.777ms

bellek tablosu (self_cuda_memory_usage, ilk 6):
----------------------------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  
                              Name    Self CPU %      Self CPU   CPU total %     CPU total  CPU time avg     Self CUDA   Self CUDA %    CUDA total  CUDA time avg       CPU Mem  Self CPU Mem      CUDA Mem  Self CUDA Mem    # of Calls  
----------------------------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  
           aten::cudnn_convolution         4.51%      12.342ms        10.26%      28.089ms     105.995us       9.311ms        72.87%       9.311ms      35.134us           0 B           0 B     227.92 MB     227.92 MB           265  
                       aten::empty         1.58%       4.328ms         1.58%       4.328ms       3.864us       0.000us         0.00%       0.000us       0.000us      22.57 MB      22.57 MB     226.51 MB     226.51 MB          1120  
     aten::max_pool2d_with_indices         0.07%     200.600us         0.12%     319.900us      63.980us      23.328us         0.18%      23.328us       4.666us           0 B           0 B      14.14 MB      14.14 MB             5  
               aten::empty_strided         0.23%     621.700us         0.23%     621.700us      24.868us       0.000us         0.00%       0.000us       0.000us      52.73 MB      52.73 MB       2.87 MB       2.87 MB            25  
                         aten::sub         3.21%       8.798ms         9.89%      27.092ms      26.958us       1.011ms         7.91%       1.011ms       1.006us       2.87 MB       2.87 MB     500.00 KB     500.00 KB          1005  
                         aten::exp         3.07%       8.399ms         8.96%      24.525ms      24.525us       1.040ms         8.14%       1.040ms       1.040us           0 B           0 B     500.00 KB     500.00 KB          1000  
----------------------------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  
Self CPU time total: 273.800ms
Self CUDA time total: 12.777ms

iz olay sayıları: {'Trace': 1, 'cpu_op': 8325, 'cuda_runtime': 4856, 'gpu_memcpy': 15, 'gpu_user_annotation': 15, 'kernel': 3430, 'user_annotation': 30}
iz dosyası: 11.59 MiB
son adım: 49.566 ms; çekirdek 686 (5 us altı 611), kopya 3, CUDA API çağrısı 971
GPU meşgul 2.423 ms -> GPU doluluk oranı %4.9
  bölge kod_cozme   CPU   4.641 ms
  bölge on_isleme   CPU  11.921 ms
  bölge kopya       CPU   0.533 ms
  bölge cikarim     CPU  17.634 ms
  bölge son_isleme  CPU  13.649 ms
  eşzamanlama adayı: cudaMemcpyAsync 0.153 ms
  eşzamanlama adayı: cudaMemcpyAsync 0.066 ms
  eşzamanlama adayı: cudaStreamSynchronize 0.060 ms
  en uzun GPU boşluğu 17.266 ms (adım başından 0.000 ms sonra)
  Şekil 5 yakınlaştırma: 19 çekirdek, GPU meşgul %3.9 (0,5 ms dilim)
son işleme eşdeğerliği: sınıflar aynı=True, en büyük olasılık farkı=0.00e+00 (eşik 1e-6) -> GEÇTİ
son işleme p50: vektörel 0.279 ms, sınıf sınıf 8.992 ms (32.2 kat)

=== 7. Profilcinin yükü (GPU ön işlemeli hat) ===
aktif  yığın  bellek  taban p50  profilli p50  yük%   RSS artışı(MiB)  iz(MiB)    olay  tepe GPU(MiB)
    5  False  True       14.355        23.236    +62             36.0     5.50    8617           122
   20  False  False      14.875        23.842    +60            162.5    19.71   34462           122
   20  False  True       15.670        24.287    +55            120.6    22.01   34462           122
   20  True   True       14.561        26.079    +79            218.4    37.84   80797           122
   80  False  True       15.639        23.013    +47            744.7    88.14  137848           122
iz boyutu adım başına: active=5 -> 1.100 MiB, active=80 -> 1.102 MiB

=== 8. Darboğaz sınıflandırma ve ilk müdahale ===
[CPU ön işleme] aşama medyanları (ms): kod_cozme=4.474, on_isleme=8.325, kopya=0.334, cikarim=9.618, son_isleme=0.446
   paylar: veri yükleme %19.3, CPU ön işleme %35.9, aktarım %1.4, GPU hesabı %43.4
   baskın: GPU hesabı -> ilk müdahale: FP16/INT8, batch, TensorRT, CUDA Graphs; küçük çekirdekleri kaynaştır
[GPU ön işleme] aşama medyanları (ms): kod_cozme=4.524, kopya=0.622, on_isleme=0.531, cikarim=8.919, son_isleme=0.413
   paylar: veri yükleme %30.1, aktarım %4.1, GPU hesabı %65.7
   baskın: GPU hesabı -> ilk müdahale: FP16/INT8, batch, TensorRT, CUDA Graphs; küçük çekirdekleri kaynaştır
uçtan uca CPU ön işleme    n= 500 ort= 25.168 std= 3.024 p50= 25.126 p95= 30.320 p99= 32.759 max= 40.526
uçtan uca GPU ön işleme    n= 500 ort= 15.793 std= 2.219 p50= 15.664 p95= 19.633 p99= 21.236 max= 25.532
CPU ve GPU ön işleme en büyük fark = 3.46e-06 (eşik 1e-3) -> GEÇTİ
p50 hızlanma 1.60 kat; p99 32.759 -> 21.236 ms

nvidia-smi (sonda): {'sm_mhz': '2887', 'mem_mhz': '13801', 'sic_c': '48.10', 'guc_w': '99.14', 'bellek_mib': '6579', 'kullanim': '66'}
tepe GPU belleği (bütün betik): 2608 MiB
```

**Ölçüm ortamı notu.** Bu çalıştırma sırasında CPU %100 yüklüydü (654 süreç; başka betikler ve canlı bir uygulama). GPU da canlı bir uygulamayla ve öteki GPU işleriyle paylaşımlıydı. Bu yüzden sayılar gürültülüdür ve bir çalıştırmadan ötekine değişir. CPU ön işleme bu yüke en duyarlı aşamadır. Nedeni 4.0 satırındadır: PyTorch'un CPU işlemleri varsayılan 8 iş parçacığıyla çalışır; makine doluyken bu iş parçacıkları çekirdek bekler (aşırı abonelik, oversubscription). Bunun etkisi çalıştırmadan çalıştırmaya değişir; betik karşılaştırmalar kararlı olsun diye 4. bölümden sonra `torch.set_num_threads(1)` kullanır. Aşağıdaki yorumlar bu çalıştırmanın sayılarıdır; yöntemi öğren, sayıyı genelleme.

**Çıktının yorumu.**

- **1. bölüm:** Örnek 1'in dört yüzdeliği elle hesapla birebir aynı (11; 16,5; 32,25; 44,85). Kendi fonksiyon ile `np.percentile` arasındaki en büyük fark 1,48×10⁻¹² (eşik 10⁻⁹): GEÇTİ. Kuyruktaki örnek sayısı Örnek 5 ile aynı: 1 ± 0,995, 10 ± 3,146, 100 ± 9,950. p99 tahmininin standart sapması *n* = 100, 1000, 10 000 için 3,63; 1,27; 0,415. Oranlar 2,86 ve 3,06: √(10) ≈ 3,16'ya yakın. *n* = 100'de tahmin ortalaması 22,13 (gerçek 23,65): az örnekte p99 kuyruğu küçük gösterir.
- **2. bölüm:** Örnek 2: sayısal alan 10,5; *L* = 1,1667 = *λW̄*. Kuyruk benzetiminde *L* = 5,134636, *λW̄* = 5,134636; göreli fark 0 (eşik 10⁻⁹): GEÇTİ. Fark tam sıfır, çünkü ispat bir alan özdeşliğidir; yaklaşıklık yoktur. Doluluk 0,907'de hizmet ortalaması 6,01 ms iken gecikme p50 25,27 ms, p99 125,45 ms.
- **3. bölüm:** rapor satırları: RTX 5070 Ti (15,9 GiB, 70 SM, hesap yeteneği 12.0), sürücü 621.14, 16 mantıksal çekirdek, Windows 11, Python 3.12.10, torch 2.15.0+cu132, CUDA 13.2, cuDNN 9.26 (`92600`). Başta SM saati 2887 MHz, 47,9 °C, 83 W; GPU kullanımı %52 (başka bir süreç GPU'yu kullanıyor).
- **4.0:** CPU ön işleme 8 iş parçacığıyla p50 2,34 ms, p95 11,64 ms; 1 iş parçacığıyla p50 6,79 ms, p95 9,09 ms. Bu çalıştırmada 8 iş parçacığı ortancada 2,9 kat hızlı, ama kuyrukta (p95) daha yavaş. Aynı betiğin önceki bir çalıştırmasında sonuç tersti: 8 iş parçacığıyla p50 34,4 ms, 1 iş parçacığıyla 8,25 ms (4 kat yavaş). Dolu bir makinede çok iş parçacığı daha yavaş *olabilir*; sonuç o anki yüke bağlıdır. Kural: iş parçacığı sayısını açıkça koy ve kendi makinende iki değeri de ölç.
- **4a (ısınma):** ilk çağrı 3138 ms, sonrakiler 5-13 ms; 21-30. çağrıların medyanı 7,33 ms. İlk çağrı kararlı durumun yaklaşık 430 katı (Şekil 4, sol). Isınmasız bir p99 bu tek değerle bozulur.
- **4b-4c:** aşama medyanları: kod çözme 4,33; ön işleme 8,07; kopya 0,30; çıkarım 7,80; son işleme 0,36 ms. Toplam 20,86 ms; ara eşzamanlamasız uçtan uca p50 20,58 ms (oran 1,01). Bu hatta aşamalar zaten sırayla çalıştığı için toplam ile uçtan uca yakın. Uçtan uca: ortalama 20,77, p95 24,76, p99 27,25, en büyük 31,97 ms; p99/p50 = 1,32. Aşamaların p99'larını toplarsan (7,04 + 12,28 + 0,78 + 12,78 + 1,50 = 34,4 ms) uçtan uca p99'dan büyük çıkar: yüzdelikler toplanmaz, çünkü her aşamanın yavaş isteği aynı istek değildir. Hizmet sözü için uçtan uca sayıyı kullan.
- **4d (batch):** *B* = 1: p50 6,58 ms, 152 görüntü/s. *B* = 4: 8,25 ms, 485 görüntü/s; gecikme %25 artarken verim 3,2 kat arttı. *B* = 1'de GPU büyük ölçüde boştur. *B* = 16: 12,99 ms, 1232 görüntü/s. *B* = 32: 22,97 ms, 1393 görüntü/s; verim yalnız %13 arttı, gecikme 1,8 katına çıktı: verim doyuyor (Şekil 4, sağ). Little denetimi: pencerede ölçülen *X* ile çağrı başına ölçülen *W̄*'nin çarpımı 1,000; 3,999; 15,998; 31,998. *B*'ye eşitlik binde birden iyidir: arka arkaya çağrılarda çağrılar arası boşluk (Python döngüsü, saat okuması) çağrı süresinin yanında çok küçüktür. Bu bir ölçüm sonucudur; boşluk büyüseydi *XW̄* *B*'nin altında kalırdı. *B*/p50 ile pencere *X*'i biraz farklıdır (152 ve 142,8), çünkü *X* = *B*/*W̄* ortalamaya, *B*/p50 ortancaya bağlıdır.
- **4e (sürekli yük):** 12 s boyunca SM saati 2857 MHz'de sabit; sıcaklık 57,7-59,8 °C, güç 213-226 W, kullanım %95-97. Verim 1344-1351 görüntü/s: bu GPU bu sürede saat düşürmedi. `nvidia-smi`'nin kullanım yüzdesi anlık bir örnektir; tek başına darboğaz kanıtı değildir.
- **5. bölüm:** bir NVTX push+pop çifti 0,432 µs. Bir istekte 5 aralık var: 5·0,432 ≈ 2,2 µs, yani 13,2 ms'lik isteğin yaklaşık %0,016'sı. Ölçülen p50 farkı %−0,23: beklenenden bir mertebe büyük ve işareti ters (NVTX'li istek daha hızlı). Bu fark NVTX değil, yük altındaki ölçüm gürültüsüdür. Ders: farkın beklenen büyüklüğünü önce hesapla; ölçülen fark ondan çok büyükse ya da işareti tersse ölçüme güvenme. `--nsys` kipi bu makinede hatasız çalıştı ("nsys kipi: 20 istek cudaProfilerStart/Stop arasında işlendi."); `nsys` olmadan bu çağrılar bir şey kaydetmez.
- **6. bölüm, zamanlama:** eylemler `NONE, WARMUP, WARMUP, RECORD×4, RECORD_AND_SAVE, NONE`: Örnek 4 ile aynı.
- **6. bölüm, işlem tablosu:** en üstteki iki satır (`cikarim`, `son_isleme`; Self CUDA 91,84 ve 78,44 ms) `record_function`'ın GPU tarafındaki izdüşümüdür (izde `gpu_user_annotation`). Bu süre bölgenin ilk çekirdeğinden son çekirdeğine kadar geçen süredir; aradaki boşluklar da içindedir. Bu yüzden yüzde 100'ü aşar ve çekirdek süresi değildir. Gerçek GPU süresi alttadır: 5 adımda toplam Self CUDA 12,78 ms, adım başına 2,56 ms. Evrişim (`aten::cudnn_convolution`) GPU süresinin %72,9'u. `aten::sub` 1005 ve `aten::exp` 1000 çağrı: kötü son işlemenin adım başına 200'er çağrısı. Her biri ortalama yaklaşık 1,0 µs GPU süresi alır.
- **6. bölüm, bellek tablosu:** evrişimler 5 adımda 227,9 MB GPU belleği ayırıp bırakır (ara aktivasyonlar). `max_pool2d_with_indices` 14,1 MB. Bu sayılar anlık doluluk değil, ayırmaların toplamıdır. Tepe bellek için `torch.cuda.max_memory_allocated()` ya da bellek anlık görüntüsü (snapshot) kullan.
- **6. bölüm, zaman çizelgesi (Şekil 5):** son adım 49,6 ms. GPU yalnız 2,42 ms meşgul: doluluk %4,9. En uzun GPU boşluğu adımın başında, 17,3 ms: kod çözme (4,64 ms), ön işleme (11,92 ms) ve kopyanın başlatılması süresince GPU boş. `cikarim` bölgesi CPU'da 17,6 ms sürüyor ama çekirdekleri GPU'da adım başına yaklaşık 2,1 ms tutuyor (tablodaki `cikarim` CUDA total 10,53 ms / 5): çıkarım bu yük altında başlatma sınırlı. `son_isleme` 686 çekirdeğin çoğunu üretiyor; 611 çekirdek 5 µs'den kısa: küçük çekirdek yığını. Yakınlaştırmada (Şekil 5, alt) `son_isleme`'nin 0,5 ms'lik diliminde 19 çekirdek var ve GPU yalnız %3,9 meşgul. En uzun eşzamanlama adayı `cudaMemcpyAsync` 0,15 ms: bu hatta `.cpu()` beklemesi kısa, çünkü CPU GPU'nun gerisinde kalıyor; GPU işi CPU sonucu istediğinde zaten bitmiş oluyor.
- **6. bölüm, son işleme:** iki sürüm aynı sınıfları ve aynı olasılıkları verir (fark 0, eşik 10⁻⁶): GEÇTİ. Vektörel sürüm p50 0,279 ms, sınıf sınıf sürüm 8,99 ms: 32 kat.
- **7. bölüm:** iz boyutu aktif adım başına 1,100-1,102 MiB: Bölüm 10'daki *A* *e* *b* doğrusal büyümesi tam görülür (5 adım 5,50 MiB, 80 adım 88,1 MiB). Süreç belleği (RSS) artışı 20 adımda 121-163 MiB, `with_stack` ile 218 MiB, 80 adımda 745 MiB. `with_stack=True` olay sayısını 34 462'den 80 797'ye çıkarır (Python işlev olayları). Zaman yükü %+47 ile %+79 arasında; `with_stack` ile en büyük. Taban p50 yapılandırmadan yapılandırmaya 14,4 ile 15,7 ms arasında oynadı; bu yüzden yüzdeler kabadır. Tepe GPU belleği değişmedi (122 MiB): profiler olayları CPU belleğinde tutar.
- **8. bölüm:** CPU ön işlemeli hatta paylar: veri yükleme %19,3, CPU ön işleme %35,9, aktarım %1,4, GPU hesabı %43,4. Baskın sınıf GPU hesabı; CPU ön işleme 7,5 puan geride. Ön işleme GPU'ya taşınınca GPU'daki ön işleme (0,53 ms) "GPU hesabı" sınıfına sayılır ve "CPU ön işleme" sınıfı ortadan kalkar. Uçtan uca p50 25,13 ms'den 15,66 ms'ye (1,60 kat), p99 32,8 ms'den 21,2 ms'ye düşer. İki ön işleme sayısal olarak aynı (en büyük fark 3,46×10⁻⁶, eşik 10⁻³): GEÇTİ. Yeni baskın sınıf GPU hesabı (%65,7), ardından veri yükleme (%30,1).

**Sınıflandırmanın sınırı.** Aşama payı "GPU hesabı" diyor. Zaman çizelgesi ise GPU'nun adımın yalnız %4,9'unda meşgul olduğunu gösteriyor. İkisi çelişmez: *B* = 1'de ResNet-50'nin çıkarımı yaklaşık 270 çekirdek başlatır (adımdaki 686 çekirdekten son işlemenin yaklaşık 410 çekirdeği çıkınca) ve CPU yüklü olduğunda bu başlatmalar çekirdeklerin kendisinden uzun sürer. Yani bu "GPU hesabı" aslında başlatma sınırlıdır. İlk müdahale INT8 değil, başlatma sayısını azaltan bir yoldur: CUDA Graphs (Ders 0004), TensorRT motoru (Ders 0014) ya da batch. Kural: "GPU hesabı" sınıfında her zaman GPU doluluk oranına da bak. Doluluk yüksekse hesap sınırlısın; düşükse başlatma sınırlısın.

![Isınma eğrisi, uçtan uca gecikme histogramı ve batch ile gecikme-verim eğrisi](gorsel/k5-sek-04.png)

*Şekil 4. Sol: taze ResNet-50'nin ilk 30 çağrısı (log ölçek); ilk çağrı 3,1 s, sonra 5-13 ms. Orta: 1000 isteğin uçtan uca gecikmesi (log ölçekli sayım); p50 20,58, ortalama 20,77, p95 24,76, p99 27,25 ms. Ortalama ve p50 bu çalıştırmada yakın; sağdaki seyrek kuyruk (28-32 ms) yalnız p99'da ve en büyük değerde görünür. Sağ: batch boyutuna göre p50 gecikme ve verim; *B* = 16'dan sonra verim az artar, gecikme hızla artar.*

![PyTorch profiler izinden çizilen tek isteğin zaman çizelgesi ve son işlemeden 0,5 ms'lik gerçek süreli yakınlaştırma](gorsel/k5-sek-05.png)

*Şekil 5. Üst: PyTorch profiler'ın Chrome izinden çizilen tek adım (kötü son işlemeli hat). Bu, `nsys` zaman çizelgesinin bu makinedeki eşdeğeridir. Üst satır `record_function`/NVTX bölgeleri; ikinci satır CUDA API çağrıları (kırmızı: `cudaMemcpy`/`Synchronize`); üçüncü satır çekirdekler; alt satır kopyalar. Taralı alan 17,3 ms'lik GPU boşluğudur. Çok kısa çekirdekler görünsün diye üst panelde her çubuk en az 2 µs genişlikte çizildi. Eksende 1 piksel yaklaşık 40 µs olduğu için bu kural çekirdek satırını olduğundan çok daha dolu gösterir: gerçek doluluk %4,9'dur. Alt: üstteki siyah çerçeveli dilim, yani `son_isleme` içinden 0,5 ms, gerçek süreyle (en az genişlik yok). Bu dilimde 19 çekirdek var ve GPU %3,9 meşgul: çekirdekler 1 µs sürer, aralarında CPU'nun başlatmaları beklenir. CPU başlatma hızı belirleyicidir.*

### Sık yapılan hatalar

**Hata 1: Yalnız ortalamayı raporlamak.** Belirti: "ortalama 14 ms" denir; sahada kullanıcılar takılma bildirir. Neden: ortalama kuyruğu gizler (Örnek 1'de 14,6 ms ortalama, 48 ms'lik istek). Düzeltme: p50, p95, p99 ve en büyük değeri, ölçüm sayısıyla birlikte raporla. p99 için en az 1000 ölçüm al.

**Hata 2: Aşama dökümünü uçtan uca gecikme sanmak.** Belirti: aşama sürelerinin toplamı, hattın gerçek gecikmesinden büyük çıkar; ya da bir aşama "bedava" görünür. Neden: her aşamadan sonra `synchronize` çağırmak GPU kuyruğunu boşaltır ve CPU ile GPU'nun örtüşmesini öldürür. Eşzamanlama olmadan ise `perf_counter` yalnız başlatma süresini ölçer ve GPU işi bir sonraki eşzamanlamaya (genelde `.cpu()`) yazılır. Düzeltme: dökümü ayrı, uçtan uca gecikmeyi ayrı ölç (kodun 4b ve 4c bölümü). Aşama payını döküm verir; hizmet sözünü uçtan uca ölçüm verir.

**Hata 3: Isınmayı ve ilk izi ölçüme katmak.** Belirti: p99 ve en büyük değer bir ölçümden ötekine çok değişir; profiler tablosunda `cudaMalloc`, cuDNN algoritma araması ya da ilk modül yüklemesi başta görünür. Neden: ilk çağrı(lar) bağlam kurulumu, bellek ayırma ve `cudnn.benchmark` araması taşır. Profiler'ın ilk adımları da tarifin uyardığı ek yükü taşır. Düzeltme: her girdi şekli için ısınma yap; `schedule`'da `wait` ve `warmup` kullan; `nsys`'te `--capture-range=cudaProfilerApi` ile ısınmayı pencere dışında bırak.

**Hata 4: Profilci açıkken mutlak süre raporlamak.** Belirti: profilcili koşu yavaş çıkar; "model 2 kat yavaşlamış" sanılır; ya da `with_stack=True` ile süreç belleği şişer. Neden: profiler her işlem için olay kaydeder ve bunları bellekte tutar (Bölüm 10). Düzeltme: profilciyi neyin nerede olduğunu görmek için kullan; süreyi profilcisiz ölç. Pencereyi kısa tut (3-10 aktif adım); `with_stack`'i yalnız gerektiğinde aç.

**Hata 5: Hattın ortasında gizli eşzamanlama.** Belirti: zaman çizelgesinde CPU uzun bir `cudaStreamSynchronize` ya da `cudaMemcpy` içinde bekler; GPU kuyruğu boşalır. Neden: `.item()`, `.cpu()`, `print(cuda_tensor)`, GPU sonucuna bağlı `if`, sayfalanabilir bellekten kopya. Düzeltme: sonucu hattın en sonunda bir kez oku; eşikleme gibi kararları GPU'da tensör işlemiyle yap; girdiyi sayfa kilitli bellekten `non_blocking=True` ile gönder.

**Hata 6: Paylaşılan ya da ısınmış GPU'da ölçüp ortamı yazmamak.** Belirti: aynı betik iki gün farklı sonuç verir. Neden: saat hızı sıcaklık ve güç sınırıyla değişir; başka bir süreç GPU'yu kullanır. Düzeltme: ölçümden önce ve sonra `nvidia-smi` ile saat, sıcaklık, güç ve kullanımı kaydet; GPU adı, sürücü, PyTorch, CUDA, cuDNN sürümlerini rapora yaz (kodun 3. bölümü).

**Hata 7: CPU iş parçacığı sayısını varsayılanda bırakmak.** Belirti: CPU ön işleme bazen birkaç ms, bazen yüzlerce ms sürer; p99 patlar. Neden: PyTorch CPU işlemleri varsayılan olarak çok iş parçacıklı çalışır. Makinede başka işler (öteki akışlar, veri yükleyici süreçleri) çekirdekleri tutuyorsa iş parçacıkları birbirini bekleyebilir. Bu makinede CPU %100 yüklüyken bir çalıştırmada aynı ön işleme 8 iş parçacığıyla p50 34,4 ms, 1 iş parçacığıyla 8,25 ms sürdü (4 kat yavaş). Başka bir çalıştırmada ise 8 iş parçacığı ortancada 2,9 kat hızlıydı, ama p95'i daha kötüydü (11,6 ve 9,1 ms). Etki yüke bağlıdır; tek bir ölçümden genel kural çıkmaz. Düzeltme: hat başına iş parçacığı sayısını açıkça koy (`torch.set_num_threads`) ve kendi makinende iki değeri de ölç (p50 ve p99 ile); toplam iş parçacığı sayısını çekirdek sayısıyla sınırla; ağır ön işlemeyi GPU'ya taşı.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** 20 gecikme ölçümü sıralanmış (0 tabanlı): *x*₍₁₈₎ = 30 ms, *x*₍₁₉₎ = 50 ms. Doğrusal aradeğerli p99 nedir?

a) 30 ms

b) 40 ms

c) 46,2 ms

d) 50 ms

**Soru 2.** Bir çıkarım sunucusu kararlı durumda 250 istek/s işliyor; ortalama gecikme 32 ms. Sistemde ortalama kaç istek vardır?

a) 7,8

b) 8

c) 32

d) 250

**Soru 3.** Nsight Systems zaman çizelgesinde GPU satırı adımın ilk 9 ms'sinde boş; aynı sürede CPU'da `on_isleme` NVTX aralığı açık. İlk müdahale nedir?

a) Ön işlemeyi GPU'ya taşımak (uint8 kopyala, GPU'da boyutla ve normalle)

b) Modeli INT8'e nicemlemek

c) Batch boyutunu artırmak

d) Kopyayı `non_blocking=True` yapmak

**Soru 4.** `schedule(skip_first=10, wait=5, warmup=1, active=3, repeat=2)` ile iki izin de hazır olması için kaç kez `prof.step()` çağrılmalıdır?

a) 9

b) 13

c) 19

d) 28

**Soru 5.** Son işleme 200 küçük çekirdek başlatıyor; her çekirdek GPU'da 2 µs, her başlatma CPU'da 6 µs sürüyor. Son işlemenin yaklaşık süresi ve uygun müdahale nedir?

a) 0,4 ms; daha hızlı GPU

b) 1,2 ms; işlemleri vektörel yazmak ya da CUDA Graphs

c) 1,6 ms; pinned bellek

d) 0,4 ms; batch'i büyütmek

### Kendin yap

1. **Little yasasını benzetimde zorla.** Kodun 2. bölümünde geliş hızını 100, 150 ve 160 istek/s yap (hizmet ortalaması 6 ms kalsın). Her biri için *ρ*, *L*, *W̄* ve gecikmenin p99'unu tabloya koy. *L* = *λW̄* her satırda tutuyor mu? *ρ* → 1 iken p99'a ne olur? **Cevap:**  *ρ* = *λ*·0,006: yaklaşık 0,60; 0,90; 0,96. *L* = *λW̄* her satırda yuvarlama hatası düzeyinde tutar, çünkü ispat (Bölüm 5) dağılımdan bağımsız bir alan özdeşliğidir ve benzetim penceresi başta ve sonda boştur. Bu makinede aynı tohumla (0) ölçülen değerler: *ρ* = 0,605: *W̄* = 10,7 ms, p99 35,9 ms; *ρ* = 0,907: *W̄* = 34,0 ms, p99 125,5 ms; *ρ* = 0,967: *W̄* = 96,2 ms, p99 371,9 ms. Hizmet süresi hep 6 ms iken gecikme doğrusal değil, kabaca 1/(1 − *ρ*) gibi büyür. Sonuç: bir GPU sunucusunu %95 dolulukta çalıştırmak verimi az artırır, kuyruğu çok uzatır. Kod iskeleti: `for lam_gelis in (100.0, 150.0, 160.0):` döngüsüyle aynı hesabı tekrarla ve her turda `rng`'yi aynı tohumla yeniden kur.
2. **Aktarım darboğazı üret ve düzelt.** `Hat.adim`'de kopyayı `float32` tam kare (3×720×1280) olarak yap; ön işlemeyi GPU'da bırak. Aşama dökümünü al. Sonra kaynağı sayfa kilitli belleğe al (`img.pin_memory()`) ve `non_blocking=True` kullan; `uint8` gönder. Üç sürümün kopya süresini karşılaştır. **Cevap:**  3·720·1280 = 2 764 800 eleman. `float32` 11,06 MB, `uint8` 2,76 MB: veri 4 kat küçülür. Kopya süresi yaklaşık bayt / bant genişliği olduğundan `uint8` ile süre de yaklaşık 4 kat düşer. Sayfalanabilir kaynakta sürücü önce ara tampona kopyalar; sayfa kilitli kaynak hem bant genişliğini artırır hem `non_blocking` ile CPU'yu serbest bırakır (Aşama 3, Ders 0028'de bu makinede sayfalanabilir 8,4 GB/s, sayfa kilitli 32 GB/s ölçülmüştü). Dikkat: `pin_memory()` her çağrıda yeni sayfa kilitli bellek ayırır ve kendisi pahalıdır; gerçek hatta sayfa kilitli tamponları bir kez ayır ve yeniden kullan. Zaman çizelgesinde HtoD çubuğu kısalır ve CPU'daki bekleme kalkar.
3. **Küçük çekirdek yığınını CUDA Graphs ile gider.** `son_isle_kotu`'yu (çıktıyı `.cpu()`'ya taşıyan son satır hariç) `torch.cuda.CUDAGraph` ile yakala (Ders 0004). Sabit bir `logit` tamponu kullan. Yeniden oynatma süresini, vektörel `son_isle_iyi` ve yakalanmamış `son_isle_kotu` ile karşılaştır. Profiler tablosunda çekirdek sayısı değişir mi? **Cevap:**  Yakalama: sabit adresli `logit_buf` ve çıktı tamponları ayır; bir yan akışta birkaç ısınma çağrısı yap; sonra `with torch.cuda.graph(g): out = govde(logit_buf)`. Oynatırken `logit_buf.copy_(yeni)` ve `g.replay()`. GPU'daki çekirdek sayısı aynı kalır (yaklaşık 400): grafik çekirdekleri birleştirmez. Değişen, CPU'daki başlatma sayısıdır: 400 `cudaLaunchKernel` yerine bir grafik başlatması. Bu yüzden süre başlatma sınırından çıkıp GPU yürütme süresine iner. Vektörel sürüm ise çekirdek sayısını da azaltır (birkaç çekirdek); genelde en basit ve en hızlı çözüm odur. Grafik, kodu yeniden yazamadığın durumda işe yarar.

**Medium yazısı fikri.** Başlık: "Modelin hızlı, hattın yavaş: bir çıkarım isteğinin 20 milisaniyesi nereye gidiyor?" Üç şekil: (1) Şekil 5 gibi izden çizilmiş zaman çizelgesi, GPU boşluğu işaretli; (2) Şekil 4'teki gecikme histogramı, ortalama ve p99 çizgileriyle; (3) Şekil 2 gibi Little yasasının alan resmi.

## Cevaplar

### Konu 1: GPU mimarisi ve roofline modeli

#### Önce hatırla

**Soru 1.** CUDA çağrıları eşzamansızdır. `A @ B` çekirdek fonksiyonunu (kernel) kuyruğa koyar ve hemen döner. `t1`, GPU işi bitirmeden okunur. Doğru yol iki tanedir: saat okumadan önce ve sonra `torch.cuda.synchronize()` çağır, ya da `torch.cuda.Event(enable_timing=True)` ile olay kaydet. Bu derste her ölçüm olaylarla yapılır. Isınma ve medyan da aynı dersten gelir.

**Soru 2.** *C*'nin her elemanı *C*ᵢⱼ = Σₚ₌₁ᵏ *A*ᵢₚ*B*ₚⱼ'dir: *k* çarpma ve *k* − 1 toplama. *C*'de *mn* eleman vardır. Toplam *mn*(2*k* − 1) ≈ 2*mnk*. GPU'da çarpma ve toplama tek komutta yapılır: birleşik çarp-topla (fused multiply-add, FMA), *d* = *a*·*b* + *c*. Bir FMA iki FLOP sayılır. Bu derste *W* = 2*mnk* kullanıyoruz.

**Soru 3.** Üçü de işaret, üs ve mantis bitlerinden oluşur. float32: 1 + 8 + 23 bit. float16: 1 + 5 + 10 bit. bfloat16: 1 + 8 + 7 bit. bfloat16 float32'nin üs alanını korur; aralığı aynıdır, duyarlığı düşüktür. float16 üsten 3 bit vazgeçip mantise verir; aralığı dardır. Bu derste bu iki tipin tensör çekirdeğinde aynı hızda çalıştığını veri sayfasından okuyacağız.

#### Kendini sına

**Soru 1: c)** Doğru: min(87,9, 20×0,896) = min(87,9, 17,92) = 17,9 TFLOP/s. `20 < I^⋆ = 98,1`: bellek sınırlı. 87,9 tavanı yalnız *I* > 98,1'de geçerlidir. 4,4, 87,9/20 bölmesidir: anlamsız. 44,8, 896/20'dir: birimler karışmış.

**Soru 2: a)** Doğru: warp sınırı 48/8 = 6 blok; yazmaç sınırı 65 536/(64·256) = 4 blok. `n_b = 4`; etkin warp 32; 32/48 = 0,667. 1,0 yazmacı unutur. 0,5, 32 KB paylaşımlı bellekli durumdur. 0,333, 128 yazmaçlı 128'lik bloğun sonucudur.

**Soru 3: d)** Doğru: *W* = *n*, *Q* = 3·4*n* = 12*n* (iki okuma, bir yazma). *I* = 1/12, *n*'den bağımsız. 1/8 yazmayı unutur. 1/4 yalnız bir okuma sayar. Doğrusal artış matris çarpımının özelliğidir (2*n*/(3*s*)).

**Soru 4: b)** Doğru: Tablo 5'in dipnotu "Peak rates are based on GPU Boost Clock" der. Hesap tavanı saatle orantılıdır ((3)). Yük altında okunan saat çıktıda yazılıdır. Seyreklik özel veri düzeni ister; yoğun `A @ B` onu kullanmaz. L2 bellek tarafını hızlandırır, hesap tavanını yükseltmez; bu işlem zaten hesap sınırlıdır.

**Soru 5: c)** Doğru: 12.x satırında TF32, BF16, FP16, FP8, FP6, FP4 ve INT8 vardır; FP64 ve INT4 yoktur. FP64 tensör desteği 8.0, 9.0 ve 10.0 gibi veri merkezi hesap yeteneklerindedir. Ayrıca 12.x'te FP32:FP64 hız oranı 64:1'dir (Tablo 33).

### Konu 2: CUDA iş parçacığı hiyerarşisi

#### Önce hatırla

**Soru 1.** Her eleman için 1 FLOP yapılır. Bellek trafiği: *a*ᵢ ve *b*ᵢ okunur (8 bayt), *c*ᵢ yazılır (4 bayt); toplam 12 bayt. *I* = 1/12 ≈ 0,083 FLOP/bayt. Bu değer roofline kırılma noktasının çok altındadır. İşlem bellek sınırlıdır. Bu derste vektör toplamanın hızını bu yüzden GB/s ile raporlayacağız.

**Soru 2.** Warp, SM'in tek komutla birlikte yürüttüğü 32 iş parçacığıdır (SIMT: single instruction, multiple threads; tek komut, çok iş parçacığı). Doluluk, bir SM'de etkin warp sayısının SM'in destekleyebildiği en çok etkin warp sayısına oranıdır. Yazmaç ve paylaşımlı bellek (shared memory) kullanımı bu oranı sınırlar. Bu derste oranı elle hesaplayacağız.

**Soru 3.** GPU işlemleri ana makineye göre eşzamansızdır. Çağrı, iş kuyruğa girer girmez döner. Eşzamanlama olmadan saat yalnız kuyruğa koyma süresini ölçer. Bu derste bunun kökünü, çekirdek başlatmanın eşzamansızlığını, CUDA düzeyinde göreceğiz ([Aşama 3, Ders 0028](../../asama-3/lessons/0028-performans-torch-compile.html)).

#### Kendini sına

**Soru 1: c)** Doğru: 5000 = 39·128 + 8; *r* = 8, *G* = 40. İş parçacığı 40·128 = 5120; fazla 5120 − 5000 = 120 = *B* − *r*. 39 blok son 8 elemanı kaçırır. Fazla sayısı *r* değil, *B* − *r*'dir.

**Soru 2: b)** Doğru: `blockIdx.x = ⌊100/32⌋ = 3`, `threadIdx.x = 100 mod 32 = 4`; `blockIdx.y = ⌊20/8⌋ = 2`, `threadIdx.y = 20 mod 8 = 4`. Düz indis *i* = 20·640 + 100 = 12 900. Eksenleri karıştırmak ilk seçeneği verir; `threadIdx.y` en çok 7 olabilir.

**Soru 3: d)** Doğru: *w* = 24 warp; iş parçacığı sınırı ⌊1536/768⌋ = 2 blok; 2·24 = 48 warp; doluluk 48/48 = 1. 1024'te yalnız bir blok sığıyordu (0,67). Blok boyutunun SM sınırını tam bölmesi önemlidir.

**Soru 4: a)** Doğru: ilk koşulda her warp ikiye bölünür; A ve B sırayla yürür, süre `t_A + t_B`. İkinci koşul warp sınırına hizalıdır; her warp yalnız bir yolu yürütür. Kodun 8. bölümü bu farkı ölçer. Sonuç ikisinde de doğrudur; yalnız süre değişir.

**Soru 5: c)** Doğru: başlatma eşzamansızdır ve çoktan dönmüştür. Yürütme hatası çekirdek çalışırken oluşur ve sonraki eşzamanlama noktasında raporlanır. Başlatma anında yalnız yapılandırma hataları (ör. blok 2048) görünür. Hata ayıklarken `CUDA_LAUNCH_BLOCKING=1` kullan.

### Konu 3: CUDA bellek hiyerarşisi ve birleştirilmiş erişim

#### Önce hatırla

**Soru 1.** Her eleman için 1 FLOP yapılır. Okunan bayt 8 (iki float32), yazılan bayt 4: toplam 12 bayt. *I* = 1/12 ≈ 0,083 FLOP/bayt. Kırılma noktası onlarca FLOP/bayttır; *I* çok küçüktür. İşlem bellek sınırlıdır: hızı yalnız bant genişliği belirler. Bu dersin sorusu: aynı bayt sayısı, erişim desenine göre neden farklı sürede taşınır?

**Soru 2.** İndis *y*·*W* + *x*'tir. Aynı warp'taki iş parçacıklarının `threadIdx.x` değerleri ardışıktır (Ders 8.1, Konu 2: warp, ardışık iş parçacığı kimliklerinden oluşur). *x* bir artınca adres 4 bayt artar. Yani warp ardışık 128 bayta dokunur. Bu derste bu dizilişin adı "birleştirilmiş erişim" olacak.

**Soru 3.** Bloktaki bütün iş parçacıkları o noktaya gelene kadar her birini bekletir. Ayrıca önceki paylaşımlı bellek yazmalarının bloktaki herkese görünmesini sağlar. Koşullu dalda çağrılırsa bazı iş parçacıkları hiç gelmez: davranış tanımsızdır, çekirdek kilitlenebilir. Karo çekirdeklerinde iki `__syncthreads()` kullanacağız; ikisi de bütün iş parçacıklarının geçtiği yerdedir.

#### Kendini sına

**Soru 1: c)** Doğru: *k*(*s*) = 4 min(*s*, 8) = 16. Taşınan 16·32 = 512 B, kullanılan 128 B: verim 1/min(4, 8) = 0,25. 4 sektör *s* = 1, 8 sektör *s* = 2, 32 sektör *s* ≥ 8 içindir.

**Soru 2: b)** Doğru: derece `gcd(48, 32) = 16`. İş parçacığı *t* ile *t* + 2'nin kelimeleri 96 farklıdır ve `96 ≡ 0 (mod 32)`: aynı bankadır. 32 bankanın yalnız 2'si kullanılır, her birine 16 kelime düşer. Dolgu ile *d* = 49 (`gcd = 1`) çatışmayı kaldırır.

**Soru 3: a)** Doğru: (*n*/*T*)² blok × *n*/*T* aşama × 2*T*² okuma = 2*n*³/*T* = 2·2³⁰/16 = 2²⁷. 2*n*³ saf sürümdür. 2*n*² her elemanı bir kez okumak olurdu; bu, yazmaç karolamayla bile ulaşılmayan alt sınırdır. *T*² paydası, aşama başına okumanın 2*T*² olduğunu unutmaktır.

**Soru 4: d)** Doğru: warp aynı adresi okuyunca sabit önbellek yayın yapar. Piksele göre indislenen tablo warp'ta farklı adresler üretir ve sıraya girer (bu makinede 38,9 kat yavaş). Sabit bellek çekirdekten yazılamaz ve 64 KiB ile sınırlıdır; 1 MiB sığmaz.

**Soru 5: b)** Doğru: SM başına en çok 1536 iş parçacığı; 1024'lük ikinci blok sığmaz. Kod 1 blok ve doluluk 0,667 basar; *T* = 16'da 6 blok ve 1. Okuma sayısı *T* = 32'de yarıya iner (seçenek 1 ters). Paylaşımlı bellek yalnız 8 KiB'dir. `As[ty][k]`'yı warp'ın bütün iş parçacıkları aynı adresten okur: yayındır, çatışma değildir. Not: doluluk en olası açıklamadır, ölçümle kanıtlanmış neden değildir; fark çalıştırmaya göre 1,06 ile 1,22 kat arasında oynadı.

### Konu 4: Akışlar, eşzamansız kopya ve CUDA Graphs

#### Önce hatırla

**Soru 1.** Çekirdek başlatma eşzamansızdır. Çağrı, iş GPU kuyruğuna girince CPU'ya döner. Hemen okunan saat yalnız başlatma süresini ölçer; çekirdeğin çalışma süresini ölçmez. Doğru ölçüm için ya `cudaDeviceSynchronize` ile beklenir ya da GPU zaman çizgisine olay (event) konur. Bu ders bu eşzamansızlığı bilerek kullanır: CPU, GPU meşgulken yeni iş hazırlar.

**Soru 2.** Her eleman için 4 bayt okunur, 4 bayt yazılır: 8 bayt. Sinüs birkaç on FLOP tutar. Aritmetik yoğunluk *I* birkaç FLOP/bayttır; RTX 5070 Ti'nin kırılma noktasının çok altındadır. İşlem bellek sınırlıdır: süreyi bant genişliği belirler. Bu dersin hesap çekirdeği aynı işlemi 24 kez yineler; süresi böylece kopya süresiyle aynı mertebeye gelir.

**Soru 3.** Sayfa kilitli bellek takasa gitmez; fiziksel adresi sabittir. GPU'nun DMA birimi doğrudan okur. Sayfalı bellekte sürücü önce geçici sabit bir tampona kopyalar. Aşama 3, Ders 0028'de bu makinede 64 MiB için 3,8 kat fark ölçüldü. `non_blocking` ile D2H kopyada değer, kopyanın akışı eşzamanlanmadan okunmaz; okunursa eski değer görülür.

#### Kendini sına

**Soru 1: b)** Doğru: *T*₅ = 1 + 4 + 1 + (5 − 1)·max(1, 4, 1) = 6 + 16 = 22 ms. Seri 30 ms. 20 ms yalnız hesap toplamıdır; ilk H2D ve son D2H gizlenemez.

**Soru 2: d)** Doğru: `cudaStreamCreate` bloklu akış yaratır. Eski varsayılan akış bütün bloklu akışlarla eşzamanlanır (§2.5.6.1, §2.5.8). Geçişlilikle `X ≺ Y`. Akışlar `cudaStreamNonBlocking` ile yaratılsaydı örtüşürlerdi.

**Soru 3: a)** Doğru: `ev_bos`, "okuma `≺` yeni yazma" sırasını kurar (WAR). Kalkarsa kare *i* + 2 tampona yazılırken kare *i* hâlâ okunuyor olabilir. Dolmamış tampondan okumayı `ev_hazir` engeller. Kilitlenme olmaz; yalnız yarış olur.

**Soru 4: c)** Doğru: graf ızgara boyutlarını ve adresleri sabit kaydeder; şekil değişemez. Her şekle ayrı graf gerekir. Yeniden bağlamak grafın adresini değiştirmez; farklı şekilde `copy_` hata verir. Dört kez oynatmak, aynı tampona dört kez yazar; batch 4 vermez (girdiler her seferinde kopyalanmadıkça ve çıktı her seferinde saklanmadıkça).

**Soru 5: b)** Doğru: `max(c_L, g)/(g + δ) = 30/(30 + δ) ≈ 1`. GPU sınırlı durumda CPU kuyruğu önden götürür; başlatma süresi gizlenir. Graf yürütmeyi değil, başlatmayı kısaltır. Kodun 9. bölümünde batch büyüdükçe kazancın düşmesi bu yüzdendir.

### Konu 5: Çıkarım profili: Nsight Systems ve PyTorch profiler

#### Önce hatırla

**Soru 1.** Yalnız işi kuyruğa koyma (başlatma) süresini ölçersin. CUDA çağrıları eşzamansızdır (asynchronous): CPU çekirdeği kuyruğa bırakır ve hemen döner. Doğru ölçüm için saati okumadan önce ve sonra `torch.cuda.synchronize()` çağır ya da CUDA olayları kullan. Bu derste her ölçüm bu kurala uyar.

**Soru 2.** Bekletir. Sürücü veriyi önce sayfa kilitli bir ara tampona kopyalar; çağrı kopya bitince döner. `non_blocking=True` yalnız kaynak sayfa kilitli (pinned) bellekteyse CPU'yu serbest bırakır. Bu derste zaman çizelgesinde bu bekleme bir "eşzamanlama noktası" olarak görünecek.

**Soru 3.** Her çekirdek başlatması CPU'da birkaç mikrosaniye sürer. Çekirdeğin GPU'daki süresi bundan kısaysa GPU her çekirdekten sonra bir sonrakini bekler. İş, başlatma hızıyla sınırlanır. CUDA Graphs bütün diziyi bir kez yakalar ve tek bir başlatmayla yeniden oynatır; çekirdek başına CPU yükü kalkar. Bu derste bu örüntüye "küçük çekirdek yığını" diyeceğiz.

#### Kendini sına

**Soru 1: c)** Doğru: *h* = (*n* − 1)*q* = 19·0,99 = 18,81; *j* = 18, *f* = 0,81. 30 + 0,81·(50 − 30) = 30 + 16,2 = 46,2 ms. 40 ms iki komşunun ortasıdır (*f* = 0,5 olurdu). 50 ms en büyük değerdir. Not: *n* = 20 ile p99 tahmini çok oynaktır (Bölüm 3).

**Soru 2: b)** Doğru: Little yasası *L* = *λW* = 250·0,032 = 8. Bu, dağılım ve sıra kuralından bağımsızdır. 7,8: *λ*'yı *W* ile çarpmak yerine *W*'ye bölmek (250/32); 32 ve 250 tek başına gecikme ve verimdir.

**Soru 3: a)** Doğru: GPU boşluğunun üstündeki CPU aralığı darboğazı söyler: CPU ön işleme. Nicemleme yalnız GPU hesabını kısaltır; boşluk kalır. Batch verimi artırabilir ama tek isteğin gecikmesini düşürmez. `non_blocking` aktarım sınıfının müdahalesidir.

**Soru 4: d)** Doğru: döngü *c* = 5 + 1 + 3 = 9; *N* = 10 + 2·9 = 28. 9 tek döngüdür; 19 `skip_first` artı tek döngüdür; 13 `skip_first` artı yalnız aktif adımlardır.

**Soru 5: b)** Doğru: çekirdek süresi başlatma süresinden kısa; GPU her çekirdekten sonra bir sonrakini bekler. Süre yaklaşık `m τ_b = 200·6 μs = 1,2` ms (Bölüm 7). 0,4 ms yalnız GPU süresidir; daha hızlı GPU bunu değiştirmez. 1,6 ms iki süreyi toplar ama başlatma ile yürütme örtüşür. Çare çekirdek sayısını azaltmaktır.

## Ders özeti

- CPU gecikmeyi azaltır; GPU gecikmeyi çok sayıda hazır warp ile gizler. Aritmetik yoğunluk eşiğin altındaysa işlem bellek sınırlıdır; eleman bazlı işlemler ve normalizasyonlar her GPU'da bellek sınırlıdır.
- 1B indis i = blockIdx.x·blockDim.x + threadIdx.x. Blok sayısı G = ⌈n/B⌉; fazla iş parçacığı en çok B−1'dir ve hepsi son bloktadır. Başlangıç blok boyutu 128 ya da 256, 32'nin katı.
- Float32 ve hizalı başlangıçta verim 1/min(s,8)'dir. Transpozda dolgu d = 33 banka çatışmasını 32'den 1'e düşürür. Karo matris çarpımı küresel okumayı 2n³'ten 2n³/T'ye indirir; iki \_\_syncthreads() zorunludur.
- Aynı akış sıralıdır, farklı akış sırasızdır. Kopya-hesap örtüşmesi için sayfa kilitli bellek, varsayılan olmayan akışlar ve asyncEngineCount ≥ 1 gerekir. İki kopya motorunda T\_n = h + k + d + (n−1)·max(h,k,d).
- Gecikme tek isteğin süresidir, verim birim zamanda biten iştir. Yüzdeliği p50, p95, p99 ve en büyük değerle raporla; p99 için en az 1000 ölçüm al. Little yasası: eşzamanlı istek = verim × gecikme.

## Gezinme

- Önceki ders: yok
- Sonraki ders: Derin Öğrenme 8.2 — Model sıkıştırma (yakında)
- Aşama dizini: [Derin Öğrenme 8 — Üretim, hız ve ML sistemleri: dizin](https://rose-omer.github.io/ml-yol-haritasi/asama-8/index.html)
- Kod (depo): [https://github.com/rose-omer/ml-yol-haritasi](https://github.com/rose-omer/ml-yol-haritasi)

## Kaynaklar

Kaynak 1:  — Konu 1: Williams, Waterman, Patterson — "Roofline: An Insightful Visual Performance Model for Multicore Architectures", Communications of the ACM 52(4), 2009. Model ve formül (6). PDF'e erişilemedi; ad ve formül kaynak notundan.

Kaynak 2: [NVIDIA RTX Blackwell GPU Architecture (whitepaper)](https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf) — Konu 1: SM mimarisi (s. 10), Şekil 5 Blackwell SM (s. 11), FP32/INT32 birleşik çekirdekler (s. 12), Ek B Tablo 5: RTX 5070 Ti, 4070 Ti, 3070 Ti özellikleri (s. 51-53).

Kaynak 3: [NVIDIA GeForce RTX 5070 ailesi ürün sayfası](https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5070-family/) — Konu 1: 8960 CUDA çekirdeği, 2,45/2,3 GHz boost/taban saat, 16 GB GDDR7, 256 bit, 300 W, 1406 AI TOPS. Konu 3: RTX 5070 Ti: 16 GB GDDR7, 256 bit arayüz. Bant genişliği sayfada yok; derste sürücü değerinden §9.2.1 ile hesaplandı.

Kaynak 4: [CUDA Programming Guide — Programming Model](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html) — Konu 1: : §1.2.2 GPU donanım modeli, §1.2.2.1 blok ve ızgara, §1.2.2.2 warp ve SIMT, §1.2.3.3 çip üstü bellek (yazmaç koşulu). Konu 2: §1.2.1 ana makine ve cihaz, çekirdek tanımı; §1.2.2.1 blok ve ızgara, bloğun tek SM'de yürümesi, blokların herhangi bir sırada çalışması; §1.2.2.2 warp (32 iş parçacığı) ve warp ayrışması.

Kaynak 5: [CUDA Programming Guide — Writing CUDA Kernels](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html) — Konu 1: : §2.3.1 SIMT temelleri ve ayrışma. Konu 2: §2.3.1 ayrışmayı azaltma; §2.3.3.2 `__syncthreads()` anlamı; §2.3.3.8 ızgara adımlı döngülü histogram; §2.3.7 doluluk tanımı ve blokların SM'e atanması. Konu 3: §2.3.2.1 blok eşzamanlama; §2.3.3 Tablo 1 (bellek alanları: kapsam, ömür, konum); §2.3.3.4 yerel bellek; §2.3.3.5 sabit bellek (64 KiB, `cudaMemcpyToSymbol`); §2.3.4.1 ve §2.3.4.1.1 birleştirilmiş erişim ve saf transpoz; §2.3.4.2 ve §2.3.4.2.2 bankalar, çatışma ve +1 dolgu.

Kaynak 6: [CUDA Programming Guide — Compute Capabilities](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html) — Konu 1: : Tablo 33 (warp, iş parçacığı, blok sınırları), Tablo 34 (yazmaç, paylaşımlı bellek), Tablo 36 (tensör çekirdeği girdi tipleri). Konu 2: Tablo 33 (SM başına iş parçacığı, warp, blok) ve Tablo 34 (yazmaç ve paylaşımlı bellek), hesap yeteneği 12.x sütunu.

Kaynak 7: [CUDA Programming Guide — C++ Language Extensions](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html) — Konu 1: : §5.4.11 Warp Matrix Functions, §5.4.11.6 eleman tipleri ve matris boyutları, `ldm` hizalama koşulu. Konu 3: §5.4.1.4 `__restrict__` ve salt okunur önbellek yüklemesi (`ld.global.nc`, `__ldg()`).

Kaynak 8: [CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html) — Konu 1: : §11.1 Occupancy (tanım), §11.1.1 doluluk hesabı, §10.2.7.1 Register Pressure. Konu 2: §9.1.1 eşzamansız başlatma ve CPU saatiyle ölçüm; §11.1 ve §11.1.1 doluluk ve doluluk hesaplayıcısı; §11.3 blok boyutu sezgileri (32'nin katı, 128-256); §13.1 dallanma ve ayrışma. Konu 3: §9.2.1 kuramsal bant genişliği; §9.2.2 etkin bant genişliği; §10.2 bellek alanlarının gecikme sırası; §10.2.1 birleştirilmiş erişim (32 baytlık işlemler); §10.2.1.4 adımlı erişim; §10.2.3.1 bankalar; §10.2.3 paylaşımlı bellekle *AB* ve *AA*ᵀ örnekleri (dolgu); §10.2.4 yerel bellek; §10.2.6 sabit bellek (yayın ve sıraya girme). Konu 4: §10.1.1 sayfa kilitli bellek ve aşırı kullanım uyarısı; §10.1.2 eşzamansız ve örtüşen kopya-hesap, `asyncEngineCount`, kademeli eşzamanlı kopya ve yürütme, süre tahmini `t_E + t_T/n_(akış)`.

Kaynak 9: [Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html) — Konu 1: yalnız `ncu` komutundaki bölüm adları için (SpeedOfLight\_RooflineChart, Occupancy). Konu 3: bölümler: `SpeedOfLight`, `MemoryWorkloadAnalysis` (`_Chart`, `_Tables`), `Occupancy`; sektör (32 B) ve istek tanımları. [Nsight Compute CLI](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html) — `--section`, `--metrics`, `-k`, `-c`, `-o`, `--set full`.

Kaynak 10:  — Konu 1: `nvidia-smi --help-query-gpu` (sürücü 621.14) — sorgu alanları.

Kaynak 11: [CUDA Programming Guide v13.5, §2.1 Intro to CUDA C++](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/intro-to-cuda-cpp.html) — Konu 2: §2.1.2.1 `__global__`; §2.1.2.2.1 üçlü açılı ayraç, blok başına 1024 iş parçacığı, başlatmanın eşzamansızlığı, `dim3`; §2.1.2.3 indis değişkenleri; §2.1.2.3.1 sınır denetimi ve tavan bölme; §2.1.3.2 `cudaMalloc`/`cudaMemcpy`/`cudaFree`; §2.1.5 `__syncthreads()`; §2.1.7 hata denetimi (`cudaGetLastError`); §2.1.8 `__device__`.

Kaynak 12: [CuPy belgesi](https://docs.cupy.dev) — Konu 2: `RawKernel`, `RawModule` (NVRTC derlemesi, `options`), `cupy.cuda.Event`.

Kaynak 13: [CUDA Programming Guide v13.5, 3.2 Advanced Kernel Programming](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/advanced-kernel-programming.html) — Konu 3: §3.2.6 L1/paylaşımlı bellek dengesi (birleşik veri önbelleği, carveout, 48 KiB üstü izin).

Kaynak 14: [CuPy RawModule](https://docs.cupy.dev/en/stable/reference/generated/cupy.RawModule.html) — Konu 3: `get_function`, `get_global` (`__constant__` erişimi), `options`.

Kaynak 15: [CUDA Programming Guide (v13.5), §2.5 Asynchronous Execution](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html) — Konu 4: §2.5.2.3 akışta bellek kopyası ve sayfa kilitli bellek koşulu; §2.5.3.2 akışa olay koyma; §2.5.3.3 olayla zaman ölçümü; §2.5.6 bloklu ve bloksuz akışlar, §2.5.6.1 eski varsayılan akış, §2.5.6.2 iş parçacığı başına varsayılan akış; §2.5.7 açık eşzamanlama (`cudaStreamWaitEvent`); §2.5.8 örtük eşzamanlama; §2.5.9.2 akış yakalamayla CUDA Graphs'a giriş.

Kaynak 16: [CUDA Programming Guide (v13.5), §4.2 CUDA Graphs](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html) — Konu 4: tanım, örnekleme, yürütme; akış yakalama ve yasak işlemler; olaylarla akışlar arası bağımlılık; `cudaGraphExecUpdate` ve topoloji koşulu.

Kaynak 17: [PyTorch 2.15, CUDA semantics](https://docs.pytorch.org/docs/2.15/notes/cuda.html) — Konu 4: "Asynchronous execution / CUDA streams", "Stream semantics of backward passes", "CUDA Graphs" (Why CUDA Graphs?, PyTorch API, Constraints, Whole-network ve Partial-network capture, Graph memory management).

Kaynak 18: [PyTorch 2.15, `torch.Tensor.record_stream`](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.record_stream.html) — Konu 4: önbellekli ayırıcıyla etkileşim ve seçenekler.

Kaynak 19: [PyTorch 2.15, `torch.compile`](https://docs.pytorch.org/docs/2.15/generated/torch.compile.html) — Konu 4: `mode="reduce-overhead"` ve `"max-autotune"` açıklaması.

Kaynak 20: [CuPy 14.2, `cupy.cuda.Stream`](https://docs.cupy.dev/en/stable/reference/generated/cupy.cuda.Stream.html) — Konu 4: `non_blocking`, `Stream.null`, `wait_event`, `begin_capture`/`end_capture`.

Kaynak 21: [NVIDIA Nsight Systems User Guide](https://docs.nvidia.com/nsight-systems/UserGuide/index.html) — Konu 5: `nsys profile` seçenekleri: `-t/--trace` (izlenebilen API'ler ve varsayılanlar; cuDNN izinin Windows hedefinde olmaması), `-c/--capture-range` (`none`, `cudaProfilerApi`, `hotkey`, `nvtx`), `--capture-range-end`, `-o/--output` (`.nsys-rep`), `--stats`; `nsys stats` ve varsayılan rapor kümesi (`nvtx_sum`, `osrt_sum`, `cuda_api_sum`, `cuda_gpu_kern_sum`, `cuda_gpu_mem_time_sum`); CUDA izinin zaman çizelgesindeki satırları (iş parçacığı alt satırları, GPU düğümü altında bağlam ve akışlar, çekirdekler mavi, bellek aktarımları kırmızı); NVTX aralıklarının GPU'ya yansıtılması; `--pytorch` seçeneği örneği. Erişim: 2026-12-01.

Kaynak 22: [PyTorch Profiler tarifi](https://docs.pytorch.org/tutorials/recipes/recipes/profiler_recipe.html) — Konu 5: `profile` argümanları (`activities`, `record_shapes`, `profile_memory`), `record_function`, `key_averages().table(sort_by=...)`, `group_by_input_shape`, `export_chrome_trace`, `schedule` örneği (`skip_first`, `wait`, `warmup`, `active`, `repeat`) ve ısınmanın neden atıldığı, ilk CUDA profilinin ve yığın izinin ek yükü.

Kaynak 23: [`torch.profiler` API belgesi (2.15)](https://docs.pytorch.org/docs/2.15/profiler.html) — Konu 5: `schedule` imzası ve `repeat=0` anlamı; `export_chrome_trace` (yalnız son döngü); `export_memory_timeline` ve kullanımdan kalkma notu (`torch.cuda.memory._record_memory_history`, `_export_memory_snapshot`); `profile_memory`, `with_stack`, `record_shapes`; `step()`.

Kaynak 24: [`torch.cuda.nvtx.range` belgesi (2.15)](https://docs.pytorch.org/docs/2.15/generated/torch.cuda.nvtx.range.html) — Konu 5: NVTX aralığını kapsamın başında iten, sonunda çıkaran bağlam yöneticisi ve süsleyici; ek argümanların `msg.format()`'a gitmesi.

Kaynak 25:  — Konu 5: Aşama 3, Ders 0028 ([Performans ve torch.compile](../../asama-3/lessons/0028-performans-torch-compile.html)) — GPU zaman ölçümü, `synchronize`, ısınma, tekrar, ortanca; bu dersin ölçüm yönteminin temeli.

Takıldığın adımı yorumlara yaz; ders numarasını ve adımı belirt.
