# Derin Öğrenme 8.5 — Video hattı ve kenar cihazlar: RTSP, GStreamer, DeepStream ve Jetson

Derin Öğrenme Türkçe · Aşama 8 · Ders 8.5 · Okuma süresi: yaklaşık 257 dk

**Bu dersin sonunda:**

- H.264 ve H.265 akışında I, P, B karelerini ve GOP'u bit hızıyla bağlar, B karesinin gecikmeyi en az M·T artırdığını türetir, RTSP, RTP ve UDP ile TCP farkını açıklar, NVDEC ile yazılım kod çözmeyi FPS ve CPU yüzdesiyle karşılaştırırsın.
- GStreamer'ın öğe, ped, yetenek, kutu ve hat kavramlarını ve dört durumunu anlatır, rtspsrc'den appsink'e hattı yazar, queue sınırlarını hesaplar, leaky ve drop ayarlarının kayıp ile gecikmeyi nasıl belirlediğini türetirsin.
- DeepStream hattını (nvstreammux, nvinfer, nvtracker) ve nvinfer yapılandırmasını yazar, batch-size ile batched-push-timeout'un etkisini türetir, YOLO11 çıktısını kutuya çeviren çözümleyiciyi yazar, nvinfer aralığının verime etkisini modellersin.
- Dört akışlı bir hattın deneyini tasarlar, yük ρ = λT\_b/B ve kayıp 1 − 1/ρ modeliyle akış sınırını ölçmeden tahmin eder, uçtan uca gecikmeyi üç parçaya ayırır, darboğazın yerini okursun.
- Jetson'da güç modunu ve saatleri seçer, tegrastats satırını okur, ısıl modelden kısmanın başlangıcını ve kararlı FPS'yi hesaplar, birleşik bellekte akış sayısı sınırını bütçelersin.
- Her konunun kodunu çalıştırır, ölçtüğün değeri kuramsal hesapla karşılaştırırsın.

## Bu derste

- Konu 1: RTSP, FFmpeg ve donanım kod çözme
- Konu 2: GStreamer ile video hattı
- Konu 3: DeepStream ile çok akışlı analitik
- Konu 4: Proje: dört RTSP akışını DeepStream ile işlemek
- Konu 5: Jetson: güç modu, bellek ve sıcaklık

## Konu 1: RTSP, FFmpeg ve donanım kod çözme

### Önce hatırla

Önceki derslerden üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 (Aşama 4, Ders 0004): 1080p bir NV12 kare kaç bayttır? RGB24 ve float32 RGB için aynı sayıyı da yaz.

**Soru 2 (Ders 0003).** sabitlenmiş (pinned) bellek, sayfalanabilir belleğe göre CPU'dan GPU'ya kopyayı neden hızlandırır?

**Soru 3 (Ders 0022).** dinamik batch çıkarımı hangi iki niceliği birbiriyle değiştirir?

### Neden gerekli

Bir güvenlik kamerası ya da fabrika kamerası modele görüntü olarak gelmez. Önce kodlanmış bir bayt akışı olarak gelir. Modelden önce şu zincir çalışır: kamera sensörü, kodlayıcı, ağ, kod çözücü, renk dönüşümü. Çıkarım sürenin ancak bir bölümüdür. Üretimde şu üç sorunla karşılaşırsın:

- **Gecikme bilinmez.** Model 5 ms'de çalışır; ama ekrandaki kare sahnede 2 saniye önce olmuştur. Kaynağı yanlış yerde ararsın.
- **Kod çözme darboğaz olur.** 1080p H.264 yazılımla çözmek bu makinede bir çekirdeği doldurur (Ölçüm 6). 16 kameralı bir sistemde çekirdekler çıkarımdan önce biter. NVDEC, GPU'daki sabit işlevli kod çözücüdür; CPU'yu boşaltır.
- **Kare gizlice kaybolur.** UDP'de paket düşünce görüntü bozulur ya da donar. Kayıp kare sayısını saymazsan model eksik veriyle çalıştığını bilmez.

Bu ders sonraki üç dersin zeminidir. Ders 0024'te GStreamer, Ders 0025'te DeepStream aynı zinciri hazır parçalarla kurar. Parçaların ne yaptığını burada FFmpeg ile açıp tek tek ölçüyoruz.

**Bu makinede neyi çalıştırdık, neyi çalıştırmadık.** Çalıştı: FFmpeg 9.0.2 ikilisi (imageio-ffmpeg), PyAV 19.0.2 (FFmpeg kütüphaneleri), NVDEC (`h264_cuvid` ve `-hwaccel cuda`), RTSP'nin döngü içi (127.0.0.1) iki ucu: ffmpeg RTSP iticisi ve PyAV dinleyicisi, TCP ve UDP. Çalışmadı: `mediamtx` sunucusu ve `ffprobe` (bu makinede kurulu değil), gerçek IP kamera, ağ üzerinden RTSP, GStreamer, DeepStream, Jetson. Bunların komutları Ölçüm 10'da "bu makinede çalıştırılmadı" diye işaretli verilir. Yerel döngü içi bağlantıda paket kaybı ve ağ gecikmesi yoktur; bu etkileri ya modelle hesaplar ya da paketi koddan atarak benzetiriz. Hangi sayının nereden geldiği her yerde yazılıdır.

### Sezgi

**Video, kare kare resim değil; farklar zinciridir.** Ardışık iki kare birbirine çok benzer. Kodlayıcı bunu kullanır. Bir kareyi tek başına, resim gibi kodlar: bu **I karesidir** (intra). Sonraki kareleri öncekinden farkıyla kodlar: bu **P karesidir** (predicted). Hem önceki hem sonraki kareye bakan kareye **B karesi** denir (bi-directional). Bir I karesinden bir sonrakine kadar olan gruba **GOP** (group of pictures) denir; I karelerinin arası **anahtar kare aralığıdır**.

Bedeli iki yönlüdür. Fark kodlamak küçük dosya verir: aşağıdaki ölçümde bir I karesi 113,5 KB, bir P karesi 4,9 KB tutar. Ama P karesi öncekine bağlıdır. Zincirde bir halka kaybolursa sonraki karelerin hepsi yanlış referansa bakar. Zincir ancak sonraki I karesinde kopar.

B karesinde ikinci bir bedel vardır. B karesi sonraki bir kareye bakar. O kare henüz gösterilmeden önce kod çözülmüş olmalıdır. Bu yüzden akıştaki sıra ile ekrandaki sıra ayrılır. Şekil 1 bunu *M* = 2 B karesi için gösterir.

![Gösterim sırası ve kod çözme sırası: I0 B1 B2 P3 B4 B5 P6 ile I0 P3 B1 B2 P6 B4 B5](gorsel/k1-sek-01.png)

*Şekil 1. İki B karesi arası olan bir GOP'un iki sırası. İnce çizgiler aynı kareyi iki sırada birleştirir; çaprazlaşan çizgiler yeniden sıralamayı gösterir. B1 ve B2, P3 çözülmeden çözülemez; bu yüzden P3 akışta B'lerden önce gelir. Sıralama, Ölçüm 2'de *dts* = −2, −1, 0, 1, 2 ve *pts* = 0, 3, 1, 2, 6 olarak görülür.*

**Gecikme, birkaç yerde birikir.** Kareyi çeken sensör ile modelin gördüğü kare arasında dört kalem vardır. Şekil 2 bunu gösterir.

![IP kameradan modele gecikme zinciri](gorsel/k1-sek-02.png)

*Şekil 2. Sensörden modele gecikme zinciri. Kamera tarafı kameranın ayarına bağlıdır (B karesi kapalı, kısa GOP, düşük gecikme profili). Alıcı tarafında titreşim tamponu ve kuyruk senin elindedir.*

**Karenin yolu.** NVDEC kareyi GPU belleğinde NV12 olarak üretir. Model de GPU'da çalışır. Kareyi CPU'ya indirip yeniden yüklemek iki PCIe geçişi ve iki eşitleme demektir. Şekil 3 iki yolu karşılaştırır.

![Sıfır kopya yolu ile CPU'ya inen yol](gorsel/k1-sek-03.png)

*Şekil 3. Kodlanmış akıştan modele iki yol. Üstteki yolda NV12 karesi VRAM'de kalır; `-hwaccel_output_format cuda` bunu sağlar. Alttaki yolda kare indirilir, CPU'da dönüştürülür ve yeniden yüklenir. Ölçüm 6 iki yolun FPS farkını ölçer.*

### Matematik: adım adım

**Gösterim.** *W*×*H* çözünürlük, *f* kare hızı (FPS), *T* = 1/*f* kare süresi. *G* GOP uzunluğudur (iki I karesi arası kare sayısı). *M* iki anahtar (I ya da P) kare arasındaki B karesi sayısıdır. `S_I, S_P, S_B` türe göre ortalama kare boyutu (bayt). *ρ* paket kayıp olasılığıdır. Kaynak: FFmpeg belgesi (ffmpeg-protocols, RTSP; ffmpeg, video seçenekleri). RTP, RTSP, SDP ve H.264 yük biçimi belgelerinin adı metinde anılır; bu aşamanın kaynak notunda metinleri yoktur, adıyla anılır.

#### Matematik 1: Ham akış ve sıkıştırma oranı

NV12 karesi 1,5 *WH* bayttır (Ders 0004). Ham bit hızı:

![Formül: R_{ham} = 1{,}5\,W H\cdot 8\cdot f = 1{,}5\cdot1920\cdot1080\cdot 8\cdot 30 = 746{,}5\ \text{Mb/s}](gorsel/k1-form-01.png)

Kodlanmış bit hızı *R* ise sıkıştırma oranı *R*ₕₐₘ/*R*'dir. Bu dersin sentetik 1080p videosunda H.264 için 357 ile 491 arasında, H.265 için 1204 çıkar (Ölçüm 1). Bu oran içeriğe çok bağlıdır: video sentetiktir (kayan doku ve küçük gürültü). Gerçek kamera akışının oranı başka olur; kendi kameranın akışını ölç.

#### Matematik 2: I, P, B kareleri ve GOP: bit hızı modeli

![Türetme kartı: Matematik 2: I, P, B kareleri ve GOP: bit hızı modeli](gorsel/k1-tur-01.png)

*Türetme kartı: Matematik 2: I, P, B kareleri ve GOP: bit hızı modeli (adımlar numaralı).*

Model, *G* = 30'daki ölçülen `S_I` ve `S_P` ile kurulup *G* = 120 için denendi (Ölçüm 2). Sonuç elle örnekte.

#### Matematik 3: B karesi: kod çözme sırası, gösterim sırası ve gecikme

Sensör kareleri *t*ₙ = *nT* anında çeker. *M* B karesi olan bir yapıda kare *n* = (*M* + 1)*g* bir anahtar karedir (*g* = grup no). Aradaki *B*ₘ karelerinin gösterim sırası *n* = (*M* + 1)(*g* − 1) + *m*, *m* = 1, …, *M*.

![Türetme kartı: Matematik 3: B karesi: kod çözme sırası, gösterim sırası ve gecikme](gorsel/k1-tur-02.png)

*Türetme kartı: Matematik 3: B karesi: kod çözme sırası, gösterim sırası ve gecikme (adımlar numaralı, sonuç kutusu en altta).*

#### Matematik 4: RTSP, RTP ve SDP; UDP ile TCP; paket kaybı

![Türetme kartı: Matematik 4: RTSP, RTP ve SDP; UDP ile TCP; paket kaybı](gorsel/k1-tur-03.png)

*Türetme kartı: Matematik 4: RTSP, RTP ve SDP; UDP ile TCP; paket kaybı (adımlar numaralı, sonuç kutusu en altta).*

#### Matematik 5: Gecikme kaynakları

Gecikme zinciri toplamdır: `D_top = D_(kodlayıcı) + D_ağ + D_(jitter) + D_(çözücü) + D_(kuyruk) + D_(model)`.

![Türetme kartı: Matematik 5: Gecikme kaynakları](gorsel/k1-tur-04.png)

*Türetme kartı: Matematik 5: Gecikme kaynakları (adımlar numaralı).*

#### Matematik 6: Kare zaman damgası: PTS, DTS ve kare kaybı

![Türetme kartı: Matematik 6: Kare zaman damgası: PTS, DTS ve kare kaybı](gorsel/k1-tur-05.png)

*Türetme kartı: Matematik 6: Kare zaman damgası: PTS, DTS ve kare kaybı (adımlar numaralı).*

#### Matematik 7: Tampon birikmesi: FIFO ile en yeni kare

Üretici *λ* kare/s üretir (kamera, *λ* = 30); tüketici *μ* kare/s işler (*μ* = 1/iş süresi, burada *μ* = 20). *λ* > *μ* olsun.

![Türetme kartı: Matematik 7: Tampon birikmesi: FIFO ile en yeni kare](gorsel/k1-tur-06.png)

*Türetme kartı: Matematik 7: Tampon birikmesi: FIFO ile en yeni kare (adımlar numaralı).*

OpenCV `VideoCapture.read()` da bu kalıbı izler: FFmpeg arka ucu çağıran iş parçacığında paket okur ve kodu çözer. Çağıran yavaşsa kareler ağ ve işletim sistemi tamponlarında birikir. Çözüm: ayrı bir iş parçacığında sürekli oku, yalnız en yeni kareyi sakla (Ölçüm 10'daki `SonKareOkuyucu`). Kopma ve zaman aşımı için: okuma başarısız olursa (`ok == False`) bağlantıyı bırak, üstel bekleyişle (0,25 s; 0,5 s; 1 s; en çok 5 s) yeniden aç. RTSP zaman aşımı FFmpeg tarafında `timeout` seçeneğidir (mikrosaniye); OpenCV'de `OPENCV_FFMPEG_CAPTURE_OPTIONS` ortam değişkeniyle açılıştan önce verilir.

#### Matematik 8: NVDEC, sıfır kopya ve NV12'den RGB'ye

![Türetme kartı: Matematik 8: NVDEC, sıfır kopya ve NV12'den RGB'ye](gorsel/k1-tur-07.png)

*Türetme kartı: Matematik 8: NVDEC, sıfır kopya ve NV12'den RGB'ye (adımlar numaralı).*

#### Matematik 9: Kuyruk, batch ve Little yasası

![Türetme kartı: Matematik 9: Kuyruk, batch ve Little yasası](gorsel/k1-tur-08.png)

*Türetme kartı: Matematik 9: Kuyruk, batch ve Little yasası (adımlar numaralı).*

### Elle örnek: bit hızı, kayıp, B karesi gecikmesi, PTS

Sayılar Ölçüm 2'den gelir (`S_I = 113,5` KB, `S_P = 4,9` KB, *f* = 30; 1 KB = 1024 bayt, 1 Mb = 10⁶ bit).

#### Adım 1: bit hızı modeli

- *G* = 30: (113,5 + 29·4,9)/30 = (113,5 + 142,1)/30 = 255,6/30 = 8,52 KB/kare. 8,52·1024·8·30 = 2,094 Mb/s. Ölçülen 2,09 Mb/s (8,5 KB/kare).
- *G* = 120: (113,5 + 119·4,9)/120 = (113,5 + 583,1)/120 = 5,805 KB/kare. 5,805·1024·8·30 = 1,427 Mb/s. Ölçülen 1,52 Mb/s (6,2 KB/kare): model yaklaşık %7 düşük kaldı (1,42 ve 1,52). Model `S_P`'yi *G*'den bağımsız alır; *G* = 120 videosunda `S_P` kendisi ayrıca ölçülmedi. Farkın nedeni bu dersin ölçümünde incelenmedi.
- Ham oran: 746,5/2,09 = 357.

#### Adım 2: I karesinin iletim süresi

- 113,5·1024·8 = 929 792 bit. 10 Mb/s: 929 792/10⁷ = 93,0 ms. 100 Mb/s: 9,3 ms. P karesi: 4,9·1024·8 = 40 141 bit; 10 Mb/s'de 4,0 ms.
- Ortalama bit hızı 2,09 Mb/s olan bu akış 10 Mb/s bağlantıya rahat sığar; yine de her 30. karede 93 ms'lik bir yığılma olur. Ağ gecikmesini *R* ile değil `S_I` ile hesapla.

#### Adım 3: paket sayısı ve kayıp

- `n_I = ⌈113,5·1024/1400⌉ = ⌈83,0⌉ = 84` (kodda tamsayı bayt: 84). `n_P = ⌈4,9·1024/1400⌉ = 4`.
- *ρ* = 0,001. I karesinin tek başına bozulma olasılığı 1 − 0,999⁸⁴ = 1 − 0,9194 = 8,1%. P karesi için 1 − 0,999⁴ = 0,4%.
- *G* = 30: *j* = 0 için sağlam olasılığı 0,9194; *j* = 29 için 0,999⁸⁴⁺¹¹⁶ = 0,999²⁰⁰ = 0,8186. Seri: *q* = 0,999⁴ = 0,996006, *q*³⁰ = 0,999¹²⁰ = 0,88686. Ortalama sağlam = 0,9194·(1 − 0,88686)/30·0,003994 = 0,9194·0,94425 = 0,8681. Bozuk kare oranı 13,2%. Kod 13,2 basar.
- *ρ* = 0,01 ve *G* = 30: kod 74,5%; *G* = 120: 91,0%. Yani %1 kayıpta neredeyse her kare bozuktur. Bu yüzden kayıplı ağda UDP yerine TCP ya da hata düzeltme gerekir.

#### Adım 4: B karesi gecikmesi

- *M* = 2, *T* = 1/30 = 33,3 ms: *D* = 2·33,3 = 66,7 ms.
- Ölçülen sıra (Ölçüm 2): dts = −2, −1, 0, 1, 2, 3, 4, 5, pts = 0, 3, 1, 2, 6, 4, 5, 9. İlk paketin *pts* − *dts* = 0 − (−2) = 2 kare = *M*. İlk kare 3. paketten sonra çıkar: I0, P3 ve B1 geldikten sonra. Gösterim sırası: 0I 1B 2B 3P 4B 5B 6P 7B (Şekil 1).

#### Adım 5: PTS ve kayıp

- *f* = 30: adım 90 000/30 = 3000. Ardışık iki karenin PTS'i 237 000 ve 246 000 olsun: (246 000 − 237 000)/3000 − 1 = 3 − 1 = 2 kare kayıp.
- Ölçüm: 12 P paketi atıldı, PTS boşluklarından 12 kayıp bulundu; 10 boşluk (ardışık atılanlar tek boşlukta birleşir). Ardışık 3 kare atılınca tek boşluk, *k* = 3.

#### Adım 6: FIFO yaşı

- *a*(*t*) = *t*/3: *t* = 2 s için 667 ms, *t* = 4 s için 1333 ms, *t* = 5,5 s için 1833 ms. Ölçülen: 680, 1343, 1854 ms (Ölçüm 8). Fark 10–21 ms: üreticinin zamanlayıcı kayması ve tüketicinin uyku süresi.
- En yeni kare okuyunca yaş 4, 16, 16, 27 ms: en çok bir kare süresi (33 ms) düzeyinde kaldı.

#### Adım 7: gecikme bütçesi

- Kalemler: kodlayıcı bekleme *M* *T* = 66,7 ms (hesap); en kötü kare olan I karesinin 10 Mb/s'de iletimi 93,0 ms (hesap); RTT 20 ms (*varsayım*); titreşim tamponu 100 ms (*varsayım*); tek iş parçacıklı kod çözme 1/305 = 3,3 ms (ölçüm, Ölçüm 6).
- Toplam 66,7 + 93,0 + 20 + 100 + 3,3 = 283,0 ms. Kuyruk ve model yok sayıldı. Varsayımları kendi ağında ölç; bütçenin en büyük iki kalemi (I karesinin iletimi ve titreşim tamponu) kamera ve ağ ayarıyla küçülür, kod çözme küçülmez çünkü zaten küçüktür.

#### Adım 8: NVDEC kapasitesi

- Sıfır kopya yolunda ölçülen 2750 FPS (1080p H.264, 2 Mb/s sentetik akış): 2750/30 ≈ 91 akış. Bu üst sınırdır; gerçek kamera akışları daha yüksek bit hızlıdır ve NVDEC'in iş süresi bit hızıyla artar; yük altında bu makinede başka süreçler de GPU'yu kullanır. Plan için kendi akışınla ölç.

### Kod: ölçümler

Dosya: `asama-8/kod/0023_rtsp_ffmpeg.py` (PNG: `asama-8/kod/cikti/0023_kayip_ve_tampon.png`). Çalıştırma, tek GPU süreci ve bellek kapısıyla:

```
asama-8\.venv-gpu\Scripts\python.exe araclar\gpu_calistir.py asama-8\.venv-gpu\Scripts\python.exe -X utf8 -u asama-8\kod\0023_rtsp_ffmpeg.py > asama-8\kod\cikti\0023_cikti.txt
asama-8\.venv-gpu\Scripts\python.exe -X utf8 asama-8\kod\0023_rtsp_ffmpeg.py --opencv >> asama-8\kod\cikti\0023_cikti.txt
```

Ortam: PyAV 19.0.2 (libavcodec 63.1), FFmpeg 9.0.2 ikilisi (imageio-ffmpeg), OpenCV 5.1.0, PyTorch 2.15.0+cu132, GPU RTX 5070 Ti, 16 mantıksal çekirdek. Tohum sabit. Ana betik yaklaşık 210 saniye sürer; tepe torch GPU belleği 161 MB (NVDEC belleği bu sayıya girmez). GPU, canlı bir uygulamayla paylaşılır; bu yüzden saniye ve FPS ölçümleri gürültülüdür: aynı betiğin ikinci koşusunda Ölçüm 6'nın FPS değerleri %20–45 oynadı, sıralama değişmedi. Sayıyı tek koşu olarak oku, sıralamayı güvenilir say. Ölçüm 10 ayrı komutla çalıştırıldı ve çıktısı aynı dosyaya eklendi; Ölçüm 2'de yeni bir düzeltme (kod çözücünün son kareleri boşaltması) sonrası yalnız o bölüm yeniden üretildi (`--bolum2`).

#### Ölçüm 1: Sentetik video ve kare üretimi

Video bir test deseninden değil, kayan dokudan ve küçük gürültüden üretilir. Beyaz kare her karede hareket eder. Dört dosya aynı kareleri kodlar: H.264 B'siz GOP 30, H.264 B=2 GOP 30, H.264 B'siz GOP 120, H.265 B=2 GOP 30. Anahtar kare konumu sabittir (`scenecut=0`).

```
def taban_goruntu():
    rng = np.random.default_rng(23)
    dusuk = rng.integers(0, 256, (36, 64, 3), dtype=np.uint8)
    return cv2.resize(dusuk, (W, H), interpolation=cv2.INTER_CUBIC)


def kare_uret(taban, i):
    """i. kare: taban görüntü kayar, parlaklık gürültüsü ve hareketli kare eklenir."""
    img = np.roll(taban, (2 * i, 4 * i), axis=(0, 1)).astype(np.int16)
    gur = np.random.default_rng(1000 + i).integers(-3, 4, (H, W, 1), dtype=np.int16)
    img = np.clip(img + gur, 0, 255).astype(np.uint8)
    y0, x0 = 100 + (3 * i) % 800, 200 + (5 * i) % 1500
    img[y0:y0 + 120, x0:x0 + 160] = 255
    return img


def video_yaz():
    taban = taban_goruntu()
    kaplar, akimlar, sure = {}, {}, {}
    for ad, (codec, gop, b, crf) in VIDEOLAR.items():
        k = av.open(str(TMP / f"{ad}.mp4"), "w")
        s = k.add_stream(codec, rate=FPS)
        s.width, s.height, s.pix_fmt = W, H, "yuv420p"
        if codec == "libx264":
            p = f"keyint={gop}:min-keyint={gop}:scenecut=0:bframes={b}"
            s.options = {"crf": str(crf), "preset": "veryfast", "x264-params": p}
        else:
            p = f"keyint={gop}:min-keyint={gop}:scenecut=0:bframes={b}:log-level=error"
            s.options = {"crf": str(crf), "preset": "veryfast", "x265-params": p}
        kaplar[ad], akimlar[ad], sure[ad] = k, s, 0.0
    for i in range(N_KARE):
        fr = av.VideoFrame.from_ndarray(kare_uret(taban, i), format="rgb24")
        fr.pts, fr.time_base = i, Fraction(1, FPS)
        for ad in VIDEOLAR:
            t0 = time.perf_counter()
            for pk in akimlar[ad].encode(fr):
                kaplar[ad].mux(pk)
            sure[ad] += time.perf_counter() - t0
    for ad in VIDEOLAR:
        t0 = time.perf_counter()
        for pk in akimlar[ad].encode():
            kaplar[ad].mux(pk)
        sure[ad] += time.perf_counter() - t0
        kaplar[ad].close()
    return taban, sure


def psnr(a, b):
    mse = np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)
    return 99.0 if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def luma_yari_tam(fr):
    return fr.to_ndarray(format="gray")


def bolum1(taban, sure):
    print("=== 1. Sentetik 1080p video, 240 kare, 30 FPS ===")
    print(f"{'video':14s} {'boyut_KB':>9s} {'Mb/s':>6s} {'KB/kare':>8s} {'kodlama_ms/kare':>16s} {'PSNR_dB':>8s}")
    ornek = list(range(5, N_KARE, 24))
    orijinal = {i: cv2.cvtColor(kare_uret(taban, i), cv2.COLOR_RGB2GRAY) for i in ornek}
    for ad in VIDEOLAR:
        yol = TMP / f"{ad}.mp4"
        kb = yol.stat().st_size / 1024
        mbps = yol.stat().st_size * 8 / (N_KARE / FPS) / 1e6
        c = av.open(str(yol))
        ps = []
        for fr in c.decode(video=0):
            i = int(round(fr.pts * fr.time_base * FPS))
            if i in orijinal:
                ps.append(psnr(luma_yari_tam(fr), orijinal[i]))
        c.close()
        print(f"{ad:14s} {kb:9.0f} {mbps:6.2f} {kb / N_KARE:8.1f} {1000 * sure[ad] / N_KARE:16.1f} {st.mean(ps):8.2f}")
    print("PSNR: 10 örnek karede, tam çözünürlükte parlaklık (Y) düzleminde, özgün kareye göre.")
```

```
av 19.0.2, OpenCV 5.1.0, torch 2.15.0+cu132, torchvision 0.29.2+cu132, GPU NVIDIA GeForce RTX 5070 Ti
ffmpeg ikilisi: ffmpeg-win-x86_64-v9.0.2.exe; PyAV kütüphaneleri: libavcodec 63.1
=== 1. Sentetik 1080p video, 240 kare, 30 FPS ===
video           boyut_KB   Mb/s  KB/kare  kodlama_ms/kare  PSNR_dB
h264_b0_g30         2041   2.09      8.5              6.2    39.90
h264_b2_g30         1774   1.82      7.4              6.0    39.95
h264_b0_g120        1480   1.52      6.2              5.7    39.75
hevc_b2_g30          605   0.62      2.5              5.5    40.75
PSNR: 10 örnek karede, tam çözünürlükte parlaklık (Y) düzleminde, özgün kareye göre.
```

Okuma: aynı 240 kare için bit hızı H.264 B'siz GOP 30'da 2,09 Mb/s, B=2'de 1,82 Mb/s, GOP 120'de 1,52 Mb/s; H.265 (B=2, GOP 30, `crf 28`) 0,62 Mb/s ve PSNR 40,75 dB, H.264'ün 39,90–39,95 dB'sinden yüksek. İki kodlayıcının `crf` ölçekleri eşdeğer değildir ve video sentetiktir: H.265'in H.264'e göre yaklaşık üçte bir bit hızı bu içeriğe özgüdür, genelleme. Kodlama süresi sütunu gürültülüdür (paylaşılan makine); ilk koşuda H.265 kare başına 24 ms çıktı, ikincisinde 5,5 ms.

#### Ölçüm 2: Kare türleri, DTS/PTS, bit hızı ve kayıp modeli

Kod çözücü tek iş parçacığına alınır; yoksa gecikme iş parçacığı sayısı kadar kare artar. Bir paket verip kare çıkana kadar sayılır.

```
def bolum2():
    print("=== 2. Kare türleri, DTS/PTS ve kod çözücü gecikmesi (tek iş parçacığı) ===")
    for ad in ("h264_b0_g30", "h264_b2_g30"):
        c = av.open(str(TMP / f"{ad}.mp4"))
        s = c.streams.video[0]
        s.codec_context.thread_count = 1
        tb = float(s.time_base)
        paketler, kareler, ilk_cikis = [], [], None
        n_paket = 0
        for pk in c.demux(s):
            if pk.size:
                n_paket += 1
                paketler.append((pk.dts * tb * FPS, pk.pts * tb * FPS, pk.size, pk.is_keyframe))
            for fr in pk.decode():
                if ilk_cikis is None:
                    ilk_cikis = n_paket
                kareler.append((fr.pts * tb * FPS, TUR[int(fr.pict_type)], pk.pts))
        c.close()
        tur = {}
        pts_boyut = {round(p[1]): p[2] for p in paketler}
        for pi, t, _ in kareler:
            tur.setdefault(t, []).append(pts_boyut[round(pi)])
        print(f"-- {ad}: ilk kare {ilk_cikis}. paketten sonra çıktı; "
              f"ilk paketin pts-dts farkı {paketler[0][1] - paketler[0][0]:.1f} kare")
        print("   sıra  dts  pts  bayt  anahtar   (paket = kod çözme sırası)")
        for k, (d, p, b, an) in enumerate(paketler[:8]):
            print(f"   {k:4d} {d:4.0f} {p:4.0f} {b:6d}  {'I' if an else '-'}")
        print("   gösterim sırası, ilk 8 kare: " +
              " ".join(f"{round(pi)}{t}" for pi, t, _ in sorted(kareler[:8])))
        for t in sorted(tur):
            print(f"   {t}: {len(tur[t]):3d} kare, ortalama {st.mean(tur[t]) / 1024:7.1f} KB")


def paket_boyutlari(yol):
    c = av.open(str(yol))
    s = c.streams.video[0]
    I, P = [], []
    for pk in c.demux(s):
        if pk.size:
            (I if pk.is_keyframe else P).append(pk.size)
    c.close()
    return I, P


def bolum2b():
    print("=== 2b. GOP uzunluğu: bit hızı modeli ve RTP paket kaybı modeli (B kare yok) ===")
    I, P = paket_boyutlari(TMP / "h264_b0_g30.mp4")
    si, sp = st.mean(I), st.mean(P)
    print(f"g30: {len(I)} I kare ortalama {si / 1024:.1f} KB, {len(P)} P kare ortalama {sp / 1024:.1f} KB, oran {si / sp:.1f}")
    for g, ad in ((30, "h264_b0_g30"), (120, "h264_b0_g120")):
        tahmin = (si + (g - 1) * sp) / g * FPS * 8 / 1e6
        olculen = (TMP / f"{ad}.mp4").stat().st_size * 8 / (N_KARE / FPS) / 1e6
        print(f"G={g:3d}: model (S_I+(G-1)S_P)/G*fps = {tahmin:.2f} Mb/s, ölçülen {olculen:.2f} Mb/s")
    for mbps in (10, 100):
        print(f"I karenin iletim süresi {mbps} Mb/s bağlantıda: {si * 8 / (mbps * 1e6) * 1000:.1f} ms "
              f"(P kare: {sp * 8 / (mbps * 1e6) * 1000:.2f} ms)")
    ni, np_ = -(-int(si) // 1400), -(-int(sp) // 1400)
    print(f"RTP paketi 1400 bayt: I kare {ni} paket, P kare {np_} paket")
    print(f"{'G':>4s} {'kayıp oranı':>12s} {'bozuk kare %':>13s}")
    for g in (30, 120):
        for rho in (0.001, 0.01):
            temiz = [(1 - rho) ** (ni + j * np_) for j in range(g)]
            print(f"{g:4d} {rho:12.3f} {100 * (1 - np.mean(temiz)):13.1f}")
```

```
=== 2. Kare türleri, DTS/PTS ve kod çözücü gecikmesi (tek iş parçacığı) ===
-- h264_b0_g30: ilk kare 1. paketten sonra çıktı; ilk paketin pts-dts farkı 0.0 kare
   sıra  dts  pts  bayt  anahtar   (paket = kod çözme sırası)
      0    0    0  91657  I
      1    1    1   8698  -
      2    2    2   4572  -
      3    3    3   3439  -
      4    4    4   4200  -
      5    5    5   3490  -
      6    6    6   3886  -
      7    7    7   4458  -
   gösterim sırası, ilk 8 kare: 0I 1P 2P 3P 4P 5P 6P 7P
   I:   8 kare, ortalama   113.5 KB
   P: 232 kare, ortalama     4.9 KB
-- h264_b2_g30: ilk kare 3. paketten sonra çıktı; ilk paketin pts-dts farkı 2.0 kare
   sıra  dts  pts  bayt  anahtar   (paket = kod çözme sırası)
      0   -2    0 102699  I
      1   -1    3   9641  -
      2    0    1   1067  -
      3    1    2   1112  -
      4    2    6   5825  -
      5    3    4   1413  -
      6    4    5    943  -
      7    5    9   6631  -
   gösterim sırası, ilk 8 kare: 0I 1B 2B 3P 4B 5B 6P 7B
   B: 152 kare, ortalama     1.4 KB
   I:   8 kare, ortalama   130.0 KB
   P:  80 kare, ortalama     6.5 KB
=== 2b. GOP uzunluğu: bit hızı modeli ve RTP paket kaybı modeli (B kare yok) ===
g30: 8 I kare ortalama 113.5 KB, 232 P kare ortalama 4.9 KB, oran 23.3
G= 30: model (S_I+(G-1)S_P)/G*fps = 2.09 Mb/s, ölçülen 2.09 Mb/s
G=120: model (S_I+(G-1)S_P)/G*fps = 1.42 Mb/s, ölçülen 1.52 Mb/s
I karenin iletim süresi 10 Mb/s bağlantıda: 93.0 ms (P kare: 3.99 ms)
I karenin iletim süresi 100 Mb/s bağlantıda: 9.3 ms (P kare: 0.40 ms)
RTP paketi 1400 bayt: I kare 84 paket, P kare 4 paket
   G  kayıp oranı  bozuk kare %
  30        0.001          13.2
  30        0.010          74.5
 120        0.001          26.8
 120        0.010          91.0
```

#### Ölçüm 3: RTSP döngü içi

İtici `ffmpeg -re ... -c copy -f rtsp -rtsp_transport tcp rtsp://127.0.0.1:8101/canli` komutudur; dinleyici PyAV'dir (`rtsp_flags=listen`). Port 8100 üstündedir ve açmadan önce boşluğu denenir (`bind`). Ağ yok: paket kaybı ve gerçek gecikme ölçülmez.

```
def port_bos(port):
    s = socket.socket()
    try:
        s.bind(("127.0.0.1", port))
        return True
    except OSError:
        return False
    finally:
        s.close()


def rtsp_dene(video, aktarim, port, saniye=5):
    """ffmpeg iticisi (-re) -> loopback RTSP -> PyAV dinleyicisi. Paket ve kare varış zamanlarını döndürür."""
    assert port >= 8100 and port_bos(port), f"port {port} uygun değil"
    url = f"rtsp://127.0.0.1:{port}/canli"
    it = {}

    def iti():
        time.sleep(1.0)
        it["p"] = subprocess.Popen(
            [FFMPEG, "-hide_banner", "-loglevel", "error", "-re", "-t", str(saniye), "-i", str(TMP / f"{video}.mp4"),
             "-c", "copy", "-f", "rtsp", "-rtsp_transport", aktarim, url],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    th = threading.Thread(target=iti, daemon=True)
    th.start()
    c = av.open(url, options={"rtsp_flags": "listen", "rtsp_transport": aktarim, "listen_timeout": "15"}, timeout=20)
    s = c.streams.video[0]
    s.codec_context.thread_count = 1
    kay = []
    try:
        for pk in c.demux(s):
            t = time.perf_counter()
            if pk.size == 0:
                continue
            for fr in pk.decode():
                kay.append((time.perf_counter(), fr.pts))
            _ = t
    except Exception as e:  # akış kapanırken bağlantı kesilir
        kay.append(("son", type(e).__name__))
    info = (s.codec_context.name, float(s.average_rate), s.time_base)
    try:
        c.close()
    except Exception:
        pass
    th.join()
    if "p" in it:
        try:
            it["p"].wait(timeout=10)
        except Exception:
            it["p"].kill()
    return kay, info
```

```
=== 3. RTSP döngü içi (127.0.0.1, port 8101+), ffmpeg -re itici, PyAV dinleyici ===
tcp_b0: kodek h264, 150 kare alındı, PTS yok 1 kare, PTS adımı [3000] (90 kHz), varış aralığı ortalama 27.3 ms, std 13.8 ms, en büyük 52.3 ms; ideal 30 FPS çizelgesinden sapma ort -818.2 ms, en küçük -920.5 ms, en büyük 0.0 ms; akış sonu: ConnectionAbortedError
tcp_b2: kodek h264, 150 kare alındı, PTS yok 1 kare, PTS adımı [3000] (90 kHz), varış aralığı ortalama 28.6 ms, std 13.4 ms, en büyük 52.5 ms; ideal 30 FPS çizelgesinden sapma ort -657.0 ms, en küçük -725.3 ms, en büyük 0.0 ms; akış sonu: ConnectionAbortedError
udp_b2: kodek h264, 150 kare alındı, PTS yok 1 kare, PTS adımı [3000] (90 kHz), varış aralığı ortalama 28.6 ms, std 12.7 ms, en büyük 52.0 ms; ideal 30 FPS çizelgesinden sapma ort -656.5 ms, en küçük -724.9 ms, en büyük 0.0 ms
Beklenen: 5 s x 30 FPS = 150 kare. ffmpeg -re ilk 0,5 s kadar veriyi hızlı yollar (başlangıç patlaması): ortalama aralık 33,3 ms altında kalır.
```

Okuma: üç akışta da 150 kare alındı ve PTS adımı 3000 (90 kHz) olan tek bir değerdir. İlk kareye PTS atanmadı. TCP akışlarında oturum kapanırken `ConnectionAbortedError` geldi (akış sonu); UDP'de gelmedi. "İdeal çizelgeden sapma" negatiftir ve büyüktür: ffmpeg `-re` ilk saniyenin bir bölümünü hızlı yollar (başlangıç patlaması), bu yüzden kareler ideal 30 FPS çizelgesinin önünde gelir. Sapma bir gecikme ölçüsü değildir; gecikmeyi yalnız göndericinin ve alıcının saatleri ortaksa (RTCP ile) ölçebilirsin.

#### Ölçüm 4: Paket kaybı ve anahtar kareyle toparlanma

Kayıp, paketi koddan atarak benzetilir. Temiz kod çözmeyle karşılaştırma yarı çözünürlükte parlaklık düzleminde PSNR ile yapılır; 35 dB altı "bozuk" sayılır.

```
def coz_luma(yol, atla=()):
    c = av.open(str(yol))
    s = c.streams.video[0]
    s.codec_context.thread_count = 1
    tb = float(s.time_base)
    cikti = {}
    for k, pk in enumerate(c.demux(s)):
        if k in atla:
            continue
        for fr in pk.decode():
            cikti[int(round(fr.pts * tb * FPS))] = luma_yari(fr)
    c.close()
    return cikti


def kayip_say(temiz, bozuk, esik=35.0):
    """Kayıp paketten sonra gelen kareleri temiz kodla karşılaştırır: eksik kare, PSNR < eşik kare."""
    eksik = [i for i in temiz if i not in bozuk]
    kotu = [i for i in sorted(bozuk) if psnr(temiz[i], bozuk[i]) < esik]
    return eksik, kotu


def bolum4():
    print("=== 4. Paket kaybı: kayıp paket ve anahtar kareyle toparlanma ===")
    sonuclar = {}
    yol0 = TMP / "h264_b0_g30.mp4"
    temiz0 = coz_luma(yol0)
    # 40. paket P karesi (GOP 30-59), 60. paket I karesi
    for ad, yol, temiz, at in [("g30,  P kaybı (paket 40)", yol0, temiz0, 40),
                               ("g30,  I kaybı (paket 60)", yol0, temiz0, 60),
                               ("g120, P kaybı (paket 40)", TMP / "h264_b0_g120.mp4", None, 40)]:
        if temiz is None:
            temiz = coz_luma(yol)
        bozuk = coz_luma(yol, atla={at})
        eksik, kotu = kayip_say(temiz, bozuk)
        sonuclar[ad] = (temiz, bozuk, at)
        ilk, son = (kotu[0], kotu[-1]) if kotu else (-1, -1)
        print(f"{ad}: eksik kare {len(eksik)}, PSNR<35 dB kare {len(kotu)} (kare {ilk}..{son})")
    temiz, bozuk, at = sonuclar["g30,  P kaybı (paket 40)"]
    print("PSNR (dB), g30 P kaybı: " + " ".join(
        f"{i}:{psnr(temiz[i], bozuk[i]):.1f}" for i in (38, 39, 41, 42, 45, 50, 58, 59, 60, 61)))
    # B kaybı: B=2 videoda B türü bir paketi at
    yol2 = TMP / "h264_b2_g30.mp4"
    tur = tur_listesi(yol2)
    temiz2 = coz_luma(yol2)
    c = av.open(str(yol2))
    s = c.streams.video[0]
    tb = float(s.time_base)
    pk_b = None
    for k, pk in enumerate(c.demux(s)):
        if pk.size and k > 40 and tur.get(int(round(pk.pts * tb * FPS))) == "B":
            pk_b = k
            break
    c.close()
    bozuk2 = coz_luma(yol2, atla={pk_b})
    eksik2, kotu2 = kayip_say(temiz2, bozuk2)
    print(f"g30, B=2, B kaybı (paket {pk_b}): eksik kare {len(eksik2)}, PSNR<35 dB kare {len(kotu2)}")
    return sonuclar
```

```
=== 4. Paket kaybı: kayıp paket ve anahtar kareyle toparlanma ===
g30,  P kaybı (paket 40): eksik kare 1, PSNR<35 dB kare 19 (kare 41..59)
g30,  I kaybı (paket 60): eksik kare 13, PSNR<35 dB kare 17 (kare 73..89)
g120, P kaybı (paket 40): eksik kare 1, PSNR<35 dB kare 79 (kare 41..119)
PSNR (dB), g30 P kaybı: 38:99.0 39:99.0 41:26.6 42:26.5 45:26.6 50:26.5 58:26.4 59:26.4 60:99.0 61:99.0
g30, B=2, B kaybı (paket 41): eksik kare 1, PSNR<35 dB kare 1
```

Okuma: GOP 30'da 40. paketin (P) kaybı 41–59. kareleri 26,5 dB civarına düşürür (19 kare); 60. karedeki I karesi sağlam, PSNR 99 dB'e (özdeş) döner. GOP 120'de aynı kayıp 79 kareyi bozar. 60. paketteki I karesinin kaybında kod çözücü 13 kareyi hiç üretmedi ve 73–89. kareler bozuk çıktı: bu davranış kod çözücüye bağlıdır; ayrıntısı bu derste incelenmedi. B karesinin kaybı yalnız o kareyi etkiler.

![Sol: kayıp paketten sonra PSNR; sağ: FIFO ve en yeni kare okumada karenin yaşı](gorsel/k1-sek-04.png)

*Şekil 4. Solda kayıp paketten sonra PSNR (temiz kod çözmeye göre): GOP 30'da bozulma sonraki I karesinde biter, GOP 120'de 79 kare sürer. I kaybında eksik kareler eğride doğru parçasıyla birleşir. Sağda FIFO ile en yeni kare okumanın kare yaşı (Ölçüm 8).*

#### Ölçüm 5: PTS boşluğundan kare kaybı

```
def pts_bosluk(pts_idx, adim=1):
    """Kare indeks dizisinden (PTS / kare süresi) kayıp kare sayısı ve boşluk yerleri."""
    kayip, yerler = 0, []
    for a, b in zip(pts_idx[:-1], pts_idx[1:]):
        k = int(round((b - a) / adim)) - 1
        if k > 0:
            kayip += k
            yerler.append((a, k))
    return kayip, yerler
```

```
=== 5. PTS boşluğundan kare kaybı ===
atılan paket 12, PTS boşluğundan bulunan kayıp 12, boşluk sayısı 10
doğru: evet | atılanlar: [17, 34, 36, 37, 66, 99, 140, 145, 152, 154, 155, 197]
ardışık 3 kare atılırsa: kayıp 3, tek boşluk [(79, 3)]
```

#### Ölçüm 6: Kod çözme hızı ve CPU: NVDEC ile yazılım

Kod çözme `ffmpeg -benchmark -f null -` ile ölçülür (çıktı yazılmaz). Başlatma maliyetini (CUDA bağlamı) elemek için 1 tur ve 8 tur (`-stream_loop`) ölçülür, fark alınır. CPU% = (kullanıcı + sistem süresi) / gerçek süre; tek çekirdek %100'dür. Ham komutlar:

```
ffmpeg -benchmark -hwaccel cuda -hwaccel_output_format cuda -i video.mp4 -f null -
ffmpeg -benchmark -hwaccel cuda -i video.mp4 -f null -
ffmpeg -benchmark -c:v h264_cuvid -i video.mp4 -f null -
ffmpeg -benchmark -threads 1 -i video.mp4 -f null -
```

```
def ffmpeg_olc(girdi, onceki, tekrar):
    """ffmpeg -benchmark: (kare, rtime, utime+stime)."""
    kom = [FFMPEG, "-hide_banner", "-benchmark", "-stats", *onceki, "-stream_loop", str(tekrar - 1), "-i", str(girdi),
           "-f", "null", "-"]
    p = subprocess.run(kom, capture_output=True, text=True, encoding="utf-8", errors="replace")
    t = p.stderr
    import re
    kare = [int(m) for m in re.findall(r"frame=\s*(\d+)", t)]
    m = re.search(r"bench: utime=([\d.]+)s stime=([\d.]+)s rtime=([\d.]+)s", t)
    if not kare or not m:
        return None
    return kare[-1], float(m.group(3)), float(m.group(1)) + float(m.group(2))


def bolum6():
    print("=== 6. Kod çözme hızı ve CPU (ffmpeg -benchmark, 1080p, -f null) ===")
    print("Hız: 1 ve 8 tur kod çözmenin farkından (başlatma maliyeti elenir). CPU% = (utime+stime)/rtime, tek çekirdek = %100.")
    print(f"{'yöntem':44s} {'FPS':>7s} {'CPU%':>6s}")
    yollar = {"h264": TMP / "h264_b2_g30.mp4", "hevc": TMP / "hevc_b2_g30.mp4"}
    yontem = [
        ("h264 yazılım, 1 iş parçacığı", "h264", ["-threads", "1"]),
        ("h264 yazılım, otomatik iş parçacığı", "h264", []),
        ("h264 -hwaccel cuda (CPU'ya iner)", "h264", ["-hwaccel", "cuda"]),
        ("h264 -hwaccel cuda + çıktı cuda (sıfır kopya)", "h264", ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"]),
        ("h264 -c:v h264_cuvid", "h264", ["-c:v", "h264_cuvid"]),
        ("hevc yazılım, otomatik iş parçacığı", "hevc", []),
        ("hevc -hwaccel cuda + çıktı cuda (sıfır kopya)", "hevc", ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"]),
    ]
    sonuc = {}
    for ad, kodek, opt in yontem:
        a = ffmpeg_olc(yollar[kodek], opt, 1)
        b = ffmpeg_olc(yollar[kodek], opt, 8)
        if not a or not b:
            print(f"{ad:44s} çalışmadı")
            continue
        fps = (b[0] - a[0]) / (b[1] - a[1])
        cpu = 100 * (b[2] - a[2]) / (b[1] - a[1])
        sonuc[ad] = (fps, cpu)
        print(f"{ad:44s} {fps:7.0f} {cpu:6.0f}")
    print(f"Mantıksal çekirdek: {psutil.cpu_count()}; ffmpeg {Path(FFMPEG).name}")
    return sonuc
```

```
=== 6. Kod çözme hızı ve CPU (ffmpeg -benchmark, 1080p, -f null) ===
Hız: 1 ve 8 tur kod çözmenin farkından (başlatma maliyeti elenir). CPU% = (utime+stime)/rtime, tek çekirdek = %100.
yöntem                                           FPS   CPU%
h264 yazılım, 1 iş parçacığı                     305    103
h264 yazılım, otomatik iş parçacığı             1412    471
h264 -hwaccel cuda (CPU'ya iner)                 826     93
h264 -hwaccel cuda + çıktı cuda (sıfır kopya)    2750     90
h264 -c:v h264_cuvid                             894     70
hevc yazılım, otomatik iş parçacığı             1300    509
hevc -hwaccel cuda + çıktı cuda (sıfır kopya)    2431     56
Mantıksal çekirdek: 16; ffmpeg ffmpeg-win-x86_64-v9.0.2.exe
```

Okuma (tek koşu; gürültü %20–45):

- Yazılım kod çözme 1 iş parçacığında bir çekirdeği doldurur (%103) ve 305 FPS verir. Otomatik iş parçacığıyla 1412 FPS'e çıkar ama 4,7 çekirdek tutar.
- Sıfır kopya NVDEC yolu 2750 FPS verir; ffmpeg süreci CPU'da hâlâ %90 tutar (demux, sürücü, eşitleme). Bu sayı "CPU'ya sıfır yük" değildir; yazılım yoluna göre yaklaşık beş kat azdır (471 → 90).
- NVDEC, kareyi CPU'ya indirince (`-hwaccel cuda`) hız 826 FPS'e düşer: indirme ve eşitleme baskın olur. Bu ölçümde otomatik iş parçacıklı yazılım, indiren NVDEC yolundan hızlıdır. Sıfır kopya olmayan NVDEC her koşulda kazandırmaz.
- H.265'te de sıralama aynıdır: yazılım 1300 FPS (%509), sıfır kopya NVDEC 2431 FPS (%56).
- Bu video 2 Mb/s'lik düşük bit hızlı sentetik akıştır. NVDEC kapasitesi gerçek kamera akışlarında düşük çıkabilir; kapasiteyi kendi akışınla ölç. Birkaç dosyayı birlikte çözen bir ölçüm yapılmadı: NVDEC birim sayısı ve eşzamanlı oturum sınırı bu makinede sınanmadı.

#### Ölçüm 7: NV12 → RGB ve aktarım maliyeti

```
def nv12_rgb_gpu(t, h, w):
    """t: (h*3/2, w) uint8 NV12, cuda. BT.601 sınırlı aralık, kroma en yakın komşu. Döner: (3,h,w) float 0..255."""
    y = t[:h].float()
    uv = t[h:].reshape(h // 2, w // 2, 2).float()
    u = uv[..., 0].repeat_interleave(2, 0).repeat_interleave(2, 1) - 128.0
    v = uv[..., 1].repeat_interleave(2, 0).repeat_interleave(2, 1) - 128.0
    yy = (y - 16.0) * 1.164384
    r = yy + 1.596027 * v
    g = yy - 0.391762 * u - 0.812968 * v
    b = yy + 2.017232 * u
    return torch.stack((r, g, b)).clamp_(0, 255)


def cuda_sure(fn, n=100, isin=10):
    for _ in range(isin):
        fn()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(n):
        fn()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / n


def bolum7():
    print("=== 7. NV12 -> RGB: CPU swscale ile GPU, aktarım maliyeti ===")
    yol = TMP / "h264_b0_g30.mp4"
    c = av.open(str(yol))
    kareler = []
    for fr in c.decode(video=0):
        kareler.append(fr)
        if len(kareler) == 8:
            break
    fr = kareler[-1]
    nv = fr.to_ndarray(format="nv12")
    rgb_cpu = fr.to_ndarray(format="rgb24")
    print(f"NV12 dizisi {nv.shape} {nv.nbytes / 1e6:.2f} MB; RGB24 {rgb_cpu.nbytes / 1e6:.2f} MB; "
          f"float32 RGB {H * W * 12 / 1e6:.2f} MB")
    tn = torch.from_numpy(nv).cuda()
    rgb_gpu = nv12_rgb_gpu(tn, H, W).permute(1, 2, 0).round().byte().cpu().numpy()
    fark = np.abs(rgb_gpu.astype(np.int16) - rgb_cpu.astype(np.int16))
    print(f"GPU dönüşümü ile swscale farkı: ortalama {fark.mean():.3f}, en büyük {fark.max()}, "
          f"farkı >2 olan piksel oranı {100 * (fark > 2).mean():.2f} %")
    # süreler
    t0 = time.perf_counter()
    for k in range(64):
        kareler[k % len(kareler)].to_ndarray(format="rgb24")
    cpu_ms = (time.perf_counter() - t0) / 64 * 1000
    bellek = torch.empty(nv.shape, dtype=torch.uint8).pin_memory()
    bellek.copy_(torch.from_numpy(nv))
    sayfa = torch.from_numpy(nv)
    rgbp = torch.empty((H, W, 3), dtype=torch.uint8).pin_memory()
    h2d_pinned = cuda_sure(lambda: tn.copy_(bellek, non_blocking=True))
    h2d_page = cuda_sure(lambda: tn.copy_(sayfa))
    gpu_donusum = cuda_sure(lambda: nv12_rgb_gpu(tn, H, W))
    rgb_t = nv12_rgb_gpu(tn, H, W).permute(1, 2, 0).contiguous().byte()
    d2h_rgb = cuda_sure(lambda: rgbp.copy_(rgb_t, non_blocking=True))
    d2h_nv12 = cuda_sure(lambda: bellek.copy_(tn, non_blocking=True))
    print(f"CPU swscale NV12->RGB24 (PyAV to_ndarray, 8 kare döngüsü): {cpu_ms:.2f} ms")
    print(f"NV12 CPU->GPU, sabitlenmemiş bellek:  {h2d_page:.3f} ms ({nv.nbytes / h2d_page / 1e6:.1f} GB/s)")
    print(f"NV12 CPU->GPU, sabitlenmiş bellek:    {h2d_pinned:.3f} ms ({nv.nbytes / h2d_pinned / 1e6:.1f} GB/s)")
    print(f"NV12 GPU->CPU, sabitlenmiş bellek:    {d2h_nv12:.3f} ms")
    print(f"RGB24 GPU->CPU, sabitlenmiş bellek:   {d2h_rgb:.3f} ms ({rgb_cpu.nbytes / d2h_rgb / 1e6:.1f} GB/s)")
    print(f"GPU'da NV12->RGB (torch, float32):    {gpu_donusum:.3f} ms")
    bayt = H * W * 1.5
    print(f"Bant genişliği gereksinimi, 1080p NV12 x 30 FPS x 16 akış: {bayt * 30 * 16 / 1e9:.2f} GB/s")
    return None
```

```
=== 7. NV12 -> RGB: CPU swscale ile GPU, aktarım maliyeti ===
NV12 dizisi (1620, 1920) 3.11 MB; RGB24 6.22 MB; float32 RGB 24.88 MB
GPU dönüşümü ile swscale farkı: ortalama 1.131, en büyük 3, farkı >2 olan piksel oranı 0.60 %
CPU swscale NV12->RGB24 (PyAV to_ndarray, 8 kare döngüsü): 0.89 ms
NV12 CPU->GPU, sabitlenmemiş bellek:  0.247 ms (12.6 GB/s)
NV12 CPU->GPU, sabitlenmiş bellek:    0.079 ms (39.5 GB/s)
NV12 GPU->CPU, sabitlenmiş bellek:    0.063 ms
RGB24 GPU->CPU, sabitlenmiş bellek:   0.145 ms (43.0 GB/s)
GPU'da NV12->RGB (torch, float32):    0.352 ms
Bant genişliği gereksinimi, 1080p NV12 x 30 FPS x 16 akış: 1.49 GB/s
```

Okuma: GPU dönüşümü swscale ile en çok 3 seviye (0–255) ayrılır; ortalama fark 1,13. Fark, swscale'in sabit noktalı aritmetiği ve kroma yayma yönteminden gelir (burada en yakın komşu). Sabitlenmiş bellekle NV12 aktarımı 39,5 GB/s verirken sabitlenmemiş bellekte 12,6 GB/s; aynı kare için 0,079 ms ve 0,247 ms. Bu ölçümler tek karenin süresidir ve zincirde çok küçüktür: 1080p'de her bir kopya 0,3 ms'nin altında. CPU'da NV12→RGB (0,89 ms) ve GPU'da dönüşüm (0,35 ms) de bu ölçekte küçüktür. Sıfır kopyanın kazancı bu tek kopya maliyetinden gelmez; Ölçüm 6'daki farkın nedeni indirme sırasındaki eşitlemedir (nedeni profilleyici ile ayrıca doğrulanmadı).

#### Ölçüm 8: Tampon birikmesi

```
def tampon_benzetimi(uretici_fps=30, tuketici_ms=50, sure=6.0, mod="fifo"):
    """Üretici 30 FPS kare basar; tüketici her kareye tuketici_ms harcar. Tüketimdeki kare yaşı (ms) döner."""
    q = queue.Queue() if mod == "fifo" else queue.Queue(maxsize=1)
    dur = threading.Event()

    def uret():
        t0 = time.perf_counter()
        i = 0
        while not dur.is_set():
            hedef = t0 + i / uretici_fps
            time.sleep(max(0.0, hedef - time.perf_counter()))
            kare = (i, time.perf_counter())
            if mod == "fifo":
                q.put(kare)
            else:
                try:
                    q.put_nowait(kare)
                except queue.Full:
                    try:
                        q.get_nowait()
                    except queue.Empty:
                        pass
                    q.put_nowait(kare)
            i += 1

    th = threading.Thread(target=uret, daemon=True)
    th.start()
    t0 = time.perf_counter()
    yas, atlanan_son, islenen = [], 0, 0
    while time.perf_counter() - t0 < sure:
        try:
            i, t = q.get(timeout=1)
        except queue.Empty:
            continue
        yas.append((time.perf_counter() - t0, (time.perf_counter() - t) * 1000, i))
        time.sleep(tuketici_ms / 1000)
        islenen += 1
    dur.set()
    th.join()
    return yas


def bolum8():
    print("=== 8. Tampon birikmesi: üretici 30 FPS, tüketici 50 ms/kare (20 FPS) ===")
    sonuc = {}
    for mod in ("fifo", "son"):
        yas = tampon_benzetimi(mod=mod)
        sonuc[mod] = yas
        a = np.array([y[1] for y in yas])
        t = np.array([y[0] for y in yas])
        satir = " ".join(f"{t_:.1f}s:{a[np.argmin(np.abs(t - t_))]:.0f}" for t_ in (0.5, 2, 4, 5.5))
        atlanan = yas[-1][2] + 1 - len(yas)
        print(f"{'FIFO (sınırsız kuyruk)' if mod == 'fifo' else 'yalnız en yeni kare':24s} kare yaşı ms [{satir}] "
              f"işlenen {len(yas)}, ilk-son kare no farkı {yas[-1][2] - yas[0][2] + 1}")
    return sonuc
```

```
=== 8. Tampon birikmesi: üretici 30 FPS, tüketici 50 ms/kare (20 FPS) ===
FIFO (sınırsız kuyruk)   kare yaşı ms [0.5s:168 2.0s:680 4.0s:1343 5.5s:1854] işlenen 120, ilk-son kare no farkı 120
yalnız en yeni kare      kare yaşı ms [0.5s:4 2.0s:16 4.0s:16 5.5s:27] işlenen 120, ilk-son kare no farkı 180
```

Okuma: FIFO'da yaş *t*/3 çizgisini izler (Matematik 7); 5,5 saniyede 1,85 s'ye çıkar. En yeni kare okuyunca yaş 27 ms'nin altında kalır, ama 180 kareden 120'si işlenir; geri kalan 60 kare atılır. Hızlı üreticide kare atmak, gecikmeyi sınırlamanın bedelidir.

#### Ölçüm 9: Dört akış, kuyruk ve batch'li çıkarım

Dört iş parçacığı aynı dosyayı yazılımla ya da `h264_cuvid` ile çözer; kareler ortak bir kuyruğa girer (en çok 32). Ana iş parçacığı kuyruktan en çok *B* kare toplar (en çok 30 ms bekler), GPU'ya yükler, NV12'yi RGB'ye çevirip 640×640'a boyutlar ve YOLO11n'den geçirir (FP16, ağırlık `yolo11n.pt`, NMS yok). Kod çözme en hızlı hızda gider, yani akışlar gerçek zamanlı değil kapasite ölçüsüdür.

```
def yolo_modeli():
    from ultralytics import YOLO
    m = YOLO(str(YOLO_PT)).model.cuda().half().eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def akis_is(yol, kod, kuyruk, dur, no):
    c = av.open(str(yol))
    s = c.streams.video[0]
    if kod == "cuvid":
        cc = av.codec.CodecContext.create("h264_cuvid", "r")
        cc.extradata = s.codec_context.extradata
    else:
        cc = s.codec_context
        cc.thread_count = 2
    while not dur.is_set():
        c.seek(0)
        for pk in c.demux(s):
            if dur.is_set():
                break
            if pk.size == 0:
                continue
            for fr in cc.decode(pk):
                kuyruk.put((no, time.perf_counter(), fr.to_ndarray(format="nv12")))
    c.close()


def coklu_akis(model, kod, batch, n_akis=4, sure=8.0):
    yol = TMP / "h264_b0_g30.mp4"
    kuyruk = queue.Queue(maxsize=32)
    dur = threading.Event()
    ths = [threading.Thread(target=akis_is, args=(yol, kod, kuyruk, dur, i), daemon=True) for i in range(n_akis)]
    proc = psutil.Process()
    torch.cuda.reset_peak_memory_stats()
    # ısınma (kod çözme iş parçacıkları ısınmadan sonra başlar)
    x = torch.zeros(batch, 3, 640, 640, device="cuda", dtype=torch.half)
    with torch.no_grad():
        for _ in range(5):
            model(x)
    torch.cuda.synchronize()
    for t in ths:
        t.start()
    cpu0, t0 = sum(proc.cpu_times()[:2]), time.perf_counter()
    sayi = [0] * n_akis
    gecikme, kuyruk_en = [], 0
    while time.perf_counter() - t0 < sure:
        parti = []
        try:
            parti.append(kuyruk.get(timeout=1))
        except queue.Empty:
            continue
        while len(parti) < batch:
            try:
                parti.append(kuyruk.get(timeout=0.03))
            except queue.Empty:
                break
        kuyruk_en = max(kuyruk_en, kuyruk.qsize())
        nv = torch.from_numpy(np.stack([p[2] for p in parti])).cuda(non_blocking=True)
        imgs = []
        for k in range(nv.shape[0]):
            rgb = nv12_rgb_gpu(nv[k], H, W) / 255.0
            imgs.append(F.interpolate(rgb[None], size=(640, 640), mode="bilinear", align_corners=False))
        x = torch.cat(imgs).half()
        with torch.no_grad():
            model(x)
        torch.cuda.synchronize()
        tt = time.perf_counter()
        for p in parti:
            sayi[p[0]] += 1
            gecikme.append((tt - p[1]) * 1000)
    gecen = time.perf_counter() - t0
    cpu = 100 * (sum(proc.cpu_times()[:2]) - cpu0) / gecen
    dur.set()
    for t in ths:
        t.join(timeout=5)
    while not kuyruk.empty():
        kuyruk.get_nowait()
    toplam = sum(sayi)
    return toplam / gecen, [s / gecen for s in sayi], np.percentile(gecikme, 50), np.percentile(gecikme, 95), \
        cpu, torch.cuda.max_memory_allocated() / 2 ** 20, kuyruk_en


def bolum9():
    print("=== 9. Dört akış -> kuyruk -> batch'li YOLO11n (FP16, 640x640, NMS yok) ===")
    print("Akış kaynağı: yerel dosya, kod çözme en hızlı gidişle. Ağırlık: yolo11n.pt. Ön işlem: GPU'da NV12->RGB + yeniden boyutlama.")
    m = yolo_modeli()
    nv = torch.zeros(1620, 1920, dtype=torch.uint8, device="cuda")
    on = cuda_sure(lambda: F.interpolate(nv12_rgb_gpu(nv, H, W)[None] / 255.0, size=(640, 640), mode="bilinear"), n=50)
    for b in (1, 4):
        xb = torch.zeros(b, 3, 640, 640, device="cuda", dtype=torch.half)
        with torch.no_grad():
            ms = cuda_sure(lambda: m(xb), n=50)
        print(f"yalnız model, batch {b}: {ms:.2f} ms ({1000 * b / ms:.0f} kare/s); ön işlem (NV12->RGB + boyutlama) kare başına {on:.2f} ms")
    print(f"{'kod çözme':10s} {'batch':>5s} {'toplam FPS':>11s} {'akış başına FPS':>28s} {'gecikme p50/p95 ms':>20s} "
          f"{'CPU%':>6s} {'tepe GPU MB':>11s} {'kuyruk':>6s}")
    sonuc = {}
    for kod, batch in [("yazılım", 1), ("yazılım", 4), ("cuvid", 1), ("cuvid", 4)]:
        try:
            top, ak, p50, p95, cpu, mb, kq = coklu_akis(m, "cuvid" if kod == "cuvid" else "sw", batch)
        except Exception as e:
            print(f"{kod:10s} {batch:5d} çalışmadı ({type(e).__name__}: {e})")
            continue
        sonuc[(kod, batch)] = top
        print(f"{kod:10s} {batch:5d} {top:11.1f} {' '.join(f'{a:6.1f}' for a in ak):>28s} "
              f"{p50:9.0f}/{p95:<9.0f} {cpu:6.0f} {mb:11.0f} {kq:6d}")
    return sonuc
```

```
=== 9. Dört akış -> kuyruk -> batch'li YOLO11n (FP16, 640x640, NMS yok) ===
Akış kaynağı: yerel dosya, kod çözme en hızlı gidişle. Ağırlık: yolo11n.pt. Ön işlem: GPU'da NV12->RGB + yeniden boyutlama.
yalnız model, batch 1: 15.86 ms (63 kare/s); ön işlem (NV12->RGB + boyutlama) kare başına 0.40 ms
yalnız model, batch 4: 15.65 ms (256 kare/s); ön işlem (NV12->RGB + boyutlama) kare başına 0.40 ms
kod çözme  batch  toplam FPS              akış başına FPS   gecikme p50/p95 ms   CPU% tepe GPU MB kuyruk
yazılım        1        51.7    13.2   13.2   12.5   12.7       703/740          137         131     31
yazılım        4       144.8    36.7   36.1   35.6   36.4       269/291          200         161     28
cuvid          1        48.1    12.4   12.4   12.4   11.0       724/767          112         131     31
cuvid          4       148.7    38.1   37.2   37.2   36.3       257/289          132         161     28
tepe GPU belleği (torch): 161 MB
```

Okuma:

- Yalnız model: batch 1'de 15,86 ms, batch 4'te 15,65 ms. Dört kare, bir kare kadar sürer: süre kare sayısına değil sabit maliyete bağlı (*a* ≫ *bB*, Matematik 9). Neden: çekirdek başlatma ve Python yükü olduğu düşünülüyor; profil alınmadı.
- Toplam FPS batch 1'de 51,7'den (yazılım) batch 4'te 144,8'e çıkar: 2,8 kat. Beklenen üst sınır 4 kat değildir; model dışı iş (kod çözme, kopya, dönüşüm, Python) payı da var. NVDEC ile 48,1'den 148,7'ye; yazılım ve NVDEC toplam FPS'inde fark küçük (144,8 ve 148,7), CPU yüzdesi 200'den 132'ye düştü.
- Gecikme p50: batch 4'te yaklaşık 257–269 ms. Kuyruk dolu olduğu için gecikme kuyruğun uzunluğundan gelir: Little yasası *L* = *λW* = 144,8·0,269 = 39 kare; kuyruk (32) + işlenen batch (4) + kuyruğa girmeyi bekleyen üreticilerin kareleri (4) = 40. Tutarlı.
- Akış başına FPS dört akışta eşit (36,7; 36,1; 35,6; 36,4): kuyruk adil dağıtıyor.
- Bu ölçümde gerçek zamanlı 4×30 = 120 FPS'i batch 4 karşılar (144,8); batch 1 karşılamaz (51,7). Bu yargı yalnız bu kurulum içindir: YOLO11n küçük bir modeldir ve dosya akışı kameradan hızlıdır.

#### Ölçüm 10: OpenCV VideoCapture ve yeniden bağlanma; bu makinede çalıştırılmayanlar

OpenCV ile döngü içi RTSP bağlantısı bu makinede kurulamadı (dinleyici kipi 60 saniye yanıt vermedi); OpenCV'nin RTSP tamponunu ölçmedik. Aşağıdaki sınama aynı sınıfı yerel dosya kaynağıyla çalıştırır: arka plandaki okuyucu en hızlı çözer, tüketici 20 Hz yoklar, dosya sonu kopma sayılır ve yeniden bağlanır. RTSP için yolu ve seçenekleri sınıfın açıklaması verir; RTSP üstünde sınanmadı.

```
class SonKareOkuyucu:
    """Arka planda sürekli okur, yalnız en yeni kareyi tutar; kopunca üstel bekleyişle yeniden bağlanır.

    RTSP için yol örneği: rtsp://kamera/akis; seçenekler OPENCV_FFMPEG_CAPTURE_OPTIONS ortam değişkeniyle
    açılıştan önce verilir (örn. "rtsp_transport;tcp|timeout;5000000", zaman aşımı mikrosaniye).
    """

    def __init__(self, yol, secenek="rtsp_transport;tcp|timeout;5000000"):
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = secenek
        self.yol, self.son, self.dur = str(yol), None, threading.Event()
        self.baglanti, self.kopma, self.okunan = 0, 0, 0
        self.th = threading.Thread(target=self._calis, daemon=True)
        self.th.start()

    def _calis(self):
        bekle = 0.25
        while not self.dur.is_set():
            cap = cv2.VideoCapture(self.yol, cv2.CAP_FFMPEG)
            if not cap.isOpened():
                cap.release()
                time.sleep(bekle)
                bekle = min(bekle * 2, 5.0)
                continue
            self.baglanti += 1
            bekle = 0.25
            while not self.dur.is_set():
                ok, kare = cap.read()
                if not ok:
                    self.kopma += 1
                    break
                self.okunan += 1
                self.son = (self.okunan, time.perf_counter(), kare)
            cap.release()

    def kapat(self):
        self.dur.set()
        self.th.join(timeout=10)


def bolum10():
    print("=== 10. OpenCV VideoCapture ile en yeni kare okuyucusu ve yeniden bağlanma (yerel dosya) ===")
    print("Not: döngü içi RTSP ile OpenCV bağlantısı bu makinede kurulamadı (dinleyici kipi yanıt vermedi); "
          "OpenCV'nin RTSP tampon davranışı ölçülmedi. Aşağıdaki sınama dosya kaynağıyla yapılır.")
    yol = TMP / "h264_b0_g30.mp4"
    ok_ = SonKareOkuyucu(yol, "threads;1")
    t0, gor, yas = time.perf_counter(), [], []
    while time.perf_counter() - t0 < 4.0:
        time.sleep(0.05)
        if ok_.son is not None:
            no, t, _ = ok_.son
            gor.append(no)
            yas.append((time.perf_counter() - t) * 1000)
    ok_.kapat()
    gor = np.array(gor)
    print(f"4 s'de okuyucu {ok_.okunan} kare çözdü ({ok_.okunan / 4:.0f} kare/s), dosya sonunda {ok_.kopma} kopma, "
          f"{ok_.baglanti} bağlantı; tüketici 20 Hz yoklayınca {len(set(gor.tolist()))} ayrı kare gördü; "
          f"görülen karenin yaşı ortalama {np.mean(yas):.0f} ms, en büyük {np.max(yas):.0f} ms")
```

```
=== 10. OpenCV VideoCapture ile en yeni kare okuyucusu ve yeniden bağlanma (yerel dosya) ===
Not: döngü içi RTSP ile OpenCV bağlantısı bu makinede kurulamadı (dinleyici kipi yanıt vermedi); OpenCV'nin RTSP tampon davranışı ölçülmedi. Aşağıdaki sınama dosya kaynağıyla yapılır.
4 s'de okuyucu 961 kare çözdü (240 kare/s), dosya sonunda 4 kopma, 5 bağlantı; tüketici 20 Hz yoklayınca 72 ayrı kare gördü; görülen karenin yaşı ortalama 11 ms, en büyük 188 ms
```

Okuma: okuyucu saniyede yaklaşık 240 kare çözer; tüketici 20 Hz ile 72 ayrı kare görür; görülen karenin yaşı ortalama 11 ms. Kopma sayısı dosya sonudur (yeniden bağlanma mantığı çalışır: 5 bağlantı).

#### Bu makinede çalıştırılmadı: mediamtx, ffprobe, GStreamer, DeepStream, Jetson

Aşağıdaki komutlar ve ayar dosyası bu makinede çalıştırılmadı; `mediamtx` ve `ffprobe` kurulu değil. Kendi makinende denemek için hazır; sayı üretmez.

```
# mediamtx.yml (8554 bu makinede yasak; 8100 üstü kullan)
rtspAddress: :8100
rtspTransports: [tcp, udp]
paths:
  all_others:

# test akışını yayınla (video döngüde)
ffmpeg -re -stream_loop -1 -i test.mp4 -c copy -f rtsp -rtsp_transport tcp rtsp://127.0.0.1:8100/kamera1

# akışı incele: kodek, GOP, kare türü ve zaman damgası
ffprobe -rtsp_transport tcp -select_streams v -show_entries stream=codec_name,avg_frame_rate,width,height rtsp://127.0.0.1:8100/kamera1
ffprobe -rtsp_transport tcp -select_streams v -show_entries packet=pts,dts,size,flags -read_intervals %+5 -of csv rtsp://127.0.0.1:8100/kamera1

# NVDEC ile oku, kare GPU'da kalsın
ffmpeg -rtsp_transport tcp -fflags nobuffer -hwaccel cuda -hwaccel_output_format cuda -i rtsp://127.0.0.1:8100/kamera1 -f null -
```

`flags` sütununda `K` anahtar kareyi gösterir; iki `K` arasındaki paket sayısı *G*'dir. GStreamer eşdeğeri Ders 0024'te, DeepStream hattı Ders 0025'te verilir.

### Sık yapılan hatalar

**Hata 1: UDP'yi varsayılan bırakıp kayıpsız sanmak.** Belirti: görüntüde ara sıra renk lekesi, kare donması, model çıktısında sıçrama. Neden: UDP'de kayıp paket yeniden yollanmaz. Matematik 4'teki model, %0,1 kayıpta bile GOP 30'da karelerin %13,2'sinin bozuk olacağını söyler; ölçüm bir P kaybında 19 bozuk kare verdi. Düzeltme: kayıplı ağda `-rtsp_transport tcp`; ağı ölç, ardından kararı ver. TCP'nin bedeli gecikme sıçramasıdır.

**Hata 2: Canlı akışta B karelerini açık bırakmak.** Belirti: kamera ayarları ne olursa olsun gecikme en az iki kare. Neden: Matematik 3: *D* ≥ *M* *T*; *M* = 2, 30 FPS'te 66,7 ms. Düzeltme: gecikme önemliyse kamerada B karelerini kapat; bedeli bit hızıdır (B'siz akış B'liden %15 fazla kullanır: 2,09 ve 1,82 Mb/s). Kamera arayüzü yoksa `ffprobe` ile `pts` ile `dts` farkına bak.

**Hata 3: VideoCapture.read() ile tüketicinin yavaşlığını gizlemek.** Belirti: görüntü gerçeğin saniyeler gerisinde; zamanla artar. Neden: *λ* > *μ* iken FIFO yaşı *t*(1 − *μ*/*λ*) doğrusal büyür; ölçüm 5,5 saniyede 1,85 s verdi. Düzeltme: ayrı iş parçacığında okuyup yalnız en yeni kareyi tut (`SonKareOkuyucu`), ya da kuyruğu sınırla ve en eski kareyi at. Bedel: işlenmeyen kareler atılır; bu bilinçli seçim olsun.

**Hata 4: -hwaccel cuda yazıp kareyi CPU'ya indirmek.** Belirti: NVDEC açık ama FPS beklenenden düşük, CPU boşalmıyor. Neden: `-hwaccel_output_format cuda` verilmezse kare CPU belleğine iner. Bu derste indiren yol 826 FPS, sıfır kopya yol 2750 FPS verdi (tek koşu, gürültülü). Düzeltme: kareyi GPU'da tut; dönüşümü ve boyutlamayı GPU'da yap (`nv12_rgb_gpu` ya da `scale_cuda`).

**Hata 5: NV12'yi RGB sanıp ya da renk uzayını yanlış seçip dönüştürmek.** Belirti: renkler soluk ya da kaymış; model doğruluğu bilinmeyen bir nedenle düşük. Neden: BT.601 ile BT.709 ve sınırlı ile tam aralık katsayıları farklıdır (Ders 0004). Bu dersin GPU dönüşümü swscale ile en çok 3 seviye ayrıldı; yanlış matris bundan çok daha büyük fark verir. Düzeltme: kamera akışının renk bilgisini (`ffprobe`) oku; dönüşümü swscale ile bir kare üzerinde sayısal karşılaştır.

**Hata 6: Çok iş parçacıklı kod çözücüyü gecikme ölçümünde açık bırakmak.** Belirti: gecikme "kod çözme" kaleminde beklenenden büyük. Neden: kare iş parçacıkları kare kare çalıştığından çıktı birkaç kare gecikir. Bu derste Ölçüm 2'yi tek iş parçacığıyla ölçtük. Düzeltme: gecikme ölçerken `-threads 1` ya da düşük gecikme bayrağı (`-flags low_delay`); verim ölçerken otomatik.

**Hata 7: PTS'i ilk karede de var sanmak ve 32 bit sarmayı unutmak.** Belirti: ilk karede `None` ile çökme; 13 saatte bir PTS'in geriye gitmesiyle sahte kayıp ya da sonsuz bekleme. Neden: RTSP'de ilk karenin PTS'i boş gelebildi (Ölçüm 3'te her akışta 1 kare); RTP zaman damgası 32 bittir. Düzeltme: `None` kontrolü; farkı 32 bit işaretli aritmetikle al.

**Hata 8: Bağlantı kopunca yeniden bağlanmayı sınırsız ve beklemesiz yazmak.** Belirti: kamera kapalıyken CPU %100, kamera açılırken bağlantı seli. Neden: boş döngü ve her denemede yeni oturum. Düzeltme: zaman aşımı (`timeout`), üstel bekleyiş (0,25 s'den 5 s'ye) ve kopma sayacı. `SonKareOkuyucu` bunu yapar.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** 30 FPS bir akışta iki anahtar kare arasında *M* = 2 B karesi var. Kodlama süresi sıfır sayılırsa uçtan uca gecikmeye B yapısının eklediği en az süre nedir?

a) 33,3 ms: bir kare süresi

b) 66,7 ms: *M* *T*

c) 100 ms: (*M* + 1) *T*

d) 0 ms: B kareleri yalnız kod çözücüyü etkiler

**Soru 2.** Aynı akış GOP 30 yerine GOP 120 ile kodlanırsa ve paket kaybı bir P karesine düzgün dağılırsa, kayıp başına ortalama bozuk kare sayısı kabaca nasıl değişir?

a) Değişmez: kayıp paket sayısı aynıdır

b) 2 kat artar: *G* iki kat ve I karesi daha seyrek

c) Yaklaşık 14'ten 59'a çıkar: ortalama *G*/2 − 1

d) Yaklaşık 1'de kalır: yalnız kayıp kare bozulur

**Soru 3.** Kamera 30 FPS verir; tüketici bir kareyi 50 ms'de işler ve kuyruk sınırsız FIFO'dur. 6 saniye sonra işlenen karenin yaşı yaklaşık nedir?

a) 2 s: *t*(1 − *μ*/*λ*) = 6·(1 − 20/30)

b) 50 ms: tüketici süresi kadar

c) 6 s: tüm süre boyunca birikir

d) 33 ms: bir kare süresi

**Soru 4.** `ffmpeg -hwaccel cuda -i akis -f null -` komutu kod çözmeyi NVDEC'e verir. `-hwaccel_output_format cuda` eklenmezse çıkan kare ne olur?

a) VRAM'de kalır ama RGB'ye çevrilir

b) NVDEC devre dışı kalır, yazılım çözücüye düşer

c) Kare hiç üretilmez, yalnız PTS yazılır

d) CPU belleğine indirilir; sıfır kopya sağlanmaz

**Soru 5.** 30 FPS, 90 kHz RTP saati. Alıcı ardışık iki karenin PTS'ini 237 000 ve 246 000 olarak okudu. Aradaki kayıp kare sayısı nedir?

a) 0

b) 2

c) 3

d) 1

### Kendin yap

1. **Elle hesapla.** 25 FPS, GOP 60, B yok, `S_I = 100` KB, `S_P = 5` KB. Bit hızını, I karesinin 20 Mb/s bağlantıda iletim süresini ve kayıp sonrası ortalama bozuk kare sayısını bul. Sonra `bolum2b`'nin modelini bu sayılarla çağırıp doğrula. **Cevap:**  Kare başına (100 + 59·5)/60 = 395/60 = 6,583 KB. 6,583·1024·8·25 = 1,348 Mb/s. I karesi: 100·1024·8/(20·10⁶) = 40,96 ms. Ortalama bozuk kare *G*/2 − 1 = 29 (25 FPS'te 1,16 s). Yeni bağlanan alıcının ilk I karesini bekleme süresi ortalama *G*/(2*f*) = 1,2 s.
2. **Kuyruk uzunluğu.** Ölçüm 9'daki hatta kuyruğun en büyük uzunluğunu 32'den 8'e ve 2'ye düşür (`queue.Queue(maxsize=...)`). Batch 4 için gecikmenin p50 değerini önce tahmin et, sonra ölç. Verim değişir mi? **Cevap:**  Tahmin: gecikme ≈ *L*/*λ*; *K* = 8 için *L* ≈ 8 + 4 + 4 = 16, *λ* ≈ 145: yaklaşık 110 ms; *K* = 2 için *L* ≈ 10: yaklaşık 70 ms (batch toplama 30 ms zaman aşımı ve batch 4 işlem süresi 16 ms bunun içinde). Verim kuyruğa değil darboğaza bağlıdır: kuyruk darboğazı gizleyecek kadar kısalmazsa FPS aynı kalır; çok kısalırsa batch dolmaz ve FPS düşer. Sonucu ölç; bu cevap bir tahmindir, bu derste *K* taraması yapılmadı.
3. **Medium yazısı.** Başlık: "IP kameradan modele: gecikme nereden geliyor?". İçerik: B karesinin *M* *T* gecikmesi, I karesinin iletim süresi (10 Mb/s'de 93 ms), FIFO yaşının *t*(1 − *μ*/*λ*) çizgisi, NVDEC'te `-hwaccel_output_format cuda` farkı. **Cevap (şekil önerisi):**  Üç şekil: (1) Şekil 1 gibi iki sıra; (2) `0023_kayip_ve_tampon.png`'nin sağ paneli: FIFO ve en yeni kare; (3) Ölçüm 6 FPS ve CPU yüzdesi çubukları. Her şeklin altına ölçüm koşulunu (GPU, FFmpeg sürümü, sentetik video) ve "tek koşu, gürültülü" notunu yaz.

## Konu 2: GStreamer ile video hattı

### Önce hatırla

Önceki derslerden üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 0023).** kaynak 30 FPS, tüketici 20 FPS ve kuyruk sınırsız FIFO ise 6 saniye sonra tüketilen karenin yaşı ne olur?

**Soru 2 (Ders 0023).** 1080p bir NV12 kare kaç bayttır?

**Soru 3 (Ders 0023).** `pts` ile `dts` ne zaman farklıdır ve kare kaybı PTS'ten nasıl sayılır?

### Neden gerekli

Ders 0023'te RTSP akışını FFmpeg ve PyAV ile aldık. Üretimde iki şey o yaklaşımı zorlar. Birincisi: kod çözme, renk dönüşümü, kuyruk ve çıkarım ayrı iş parçacıklarında akmalı ve birbirini beklememeli. İkincisi: NVIDIA platformunda (masaüstü dGPU, Jetson, DeepStream) kod çözücüler GStreamer öğesi olarak gelir; sonraki ders DeepStream'in GStreamer üstüne kurulu olduğunu gösterecek. GStreamer'ı bilmeden DeepStream yapılandırması okunmaz.

Bir de ölçü sorusu var: *kare kaybı ve gecikme tek bir ayara, `queue` sınırlarına ve `appsink` kipine, bağlıdır.* Yanlış ayar hatayı sessizce gizler: görüntü saniyelerce geriden gelir ya da bellek dolar. Bu ders o ayarları sayıya bağlar.

GStreamer, DeepStream ve Jetson cihazı yok. `gst-launch-1.0` komutları ve Python `Gst` kodu metin olarak verilir ve **bu makinede çalıştırılmadı**. Yetenek kesişimi, durum makinesi, veri yolu, `queue` ve `appsink` davranışı belgedeki tanıma göre Python'da modellendi; model GStreamer'ın kendisi değildir. Gerçek olan kısım: PyAV ile H.264 kod çözme, GPU'da NV12→RGB ve YOLO11n FP16 çıkarımı. Ayar adları ve varsayılan değerler belgeden hatırlanarak yazıldı; kendi kurulumunda `gst-inspect-1.0 queue` ile doğrula.

### Sezgi

**GStreamer, boru hattı kuran bir kütüphanedir.** Her iş bir **öğedir** (element): bir kaynak (`rtspsrc`), bir ayrıştırıcı (`h264parse`), bir kod çözücü, bir dönüştürücü, bir alıcı (`appsink`). Bir öğenin veri giriş ve çıkış noktalarına **ped** (pad) denir: girişe *sink*, çıkışa *src* ped'i. İki öğe, bir *src* ped'i ile bir *sink* ped'i bağlanarak birleşir. Pedden akan veriye *tampon* (buffer) denir; her tamponda zaman damgası (PTS, DTS), süre ve bayt dizisi vardır.

Bağlantı yalnız iki ped aynı şeyi konuşuyorsa kurulur. Pedin ne taşıdığını **yetenek** (caps) söyler: `video/x-raw,format=NV12,width=1920,height=1080` gibi bir ortam türü ve alanlar. Bağlantıda iki pedin yetenekleri kesişir; kesişim boşsa bağlantı kurulmaz: ped şablonları baştan uyuşmuyorsa `gst-launch` hattı kurarken "could not link" der, şablonlar örtüşüp çalışırken yetenek pazarlığı çökerse veri yoluna *not-negotiated* hatası düşer (modelimiz ikisini tek sözcükle, not-negotiated olarak basar). Bu, `h264parse ! videoconvert` yazınca alınan hatadır: biri sıkıştırılmış H.264 verir, öteki ham video ister; arada kod çözücü yok.

Öğeleri içine alan kaba **kutu** (bin) denir; en üstteki kutu **hat**tır (pipeline) ve saati, veri yolunu ve durumu yönetir. Şekil 1 tipik bir RTSP hattını gösterir.

![rtspsrc, rtph264depay, h264parse, avdec_h264, videoconvert, queue, appsink öğeleri; aralarında yetenekler; queue iş parçacığı sınırı; hat ve veri yolu](gorsel/k2-sek-01.png)

*Şekil 1. RTSP'den uygulamaya hat. Oklar ped bağlantılarıdır; her okun altındaki etiket o bağlantının yeteneğidir (yetenek kesişimi boşsa bağlantı kurulmaz). `queue`, hatta bir iş parçacığı sınırı koyar: solundaki öğeler bir iş parçacığında, sağındakiler ötekinde koşar. Yeşil kutu NVIDIA makinesinde `nvh264dec`, Jetson'da `nvv4l2decoder` ile değişir. Bu bir şemadır; hat bu makinede çalıştırılmadı.*

**Durum.** Hat dört durumdan birindedir: NULL (kaynak ayrılmamış), READY (öğeler kaynak aldı), PAUSED (hat veriyi ön yükler, saat durmuş), PLAYING (saat işliyor, veri akıyor). Durum her seferinde *bir basamak* değişir: NULL'dan PLAYING'e istersen de önce READY ve PAUSED'dan geçilir. Her geçiş veri yoluna bir `STATE_CHANGED` iletisi bırakır. Uygulama hata ve akış sonunu (`ERROR`, `EOS`) veri yolundan okur. Canlı kaynak (kamera) PAUSED'da veri üretmez; bu yüzden `set_state(PLAYING)` `NO_PREROLL` döner ve bu hata değildir.

![NULL, READY, PAUSED, PLAYING durumları ve her geçişte STATE_CHANGED iletisi](gorsel/k2-sek-02.png)

*Şekil 2. Durum geçişleri. Kalın oklar yukarı, ince oklar aşağı yöndür; her ok bir basamaktır ve veri yoluna bir ileti bırakır. Bu ders Ölçüm 2'de aynı geçiş sırasını model üzerinde basar.*

**Neden `queue`?** GStreamer'da öğeler tampon iterek (push) çalışır: kaynak iş parçacığı tamponu bir sonraki öğenin fonksiyonuna sokar, o da sonrakine; zincir sonuna dek tek iş parçacığında akar. Zincirdeki bir öğe yavaşsa en başa dek herkes bekler. `queue` zinciri ikiye böler: soldaki iş parçacığı tamponu kuyruğa koyar ve geri döner; sağdaki ayrı bir iş parçacığı kuyruktan alır. Kuyruk sonlu olduğu için dolabilir; dolunca üç seçenek vardır: soldakini beklet (varsayılan), yeni tamponu at (`leaky=upstream`), en eski tamponu at (`leaky=downstream`). Canlı video için genelde sonuncusu seçilir: sonuç hep en yeni kare olur. Gerisi bu seçimin sayısal sonucudur.

### Matematik: adım adım

**Gösterim.** *f* kare hızı (FPS), *T* = 1/*f* kare aralığı, *λ* = 1/*T* geliş hızı. Tüketici bir kareyi *s* saniyede işler; *μ* = 1/*s* işleme hızı, *ρ* = *s*/*T* yük. *K* kuyruğun kare kapasitesi, *D* ölçüm süresi, *N* = *λD* teklif edilen kare sayısı. *b* bir tamponun bayt boyutu; *B*ₘₐₓ, *N*ₘₐₓ, *τ*ₘₐₓ `queue`'nun `max-size-bytes`, `max-size-buffers`, `max-size-time` değerleri. Yaş: yakalama anından işlemenin bittiği ana dek geçen süre. Kaynak: GStreamer belgesi (`queue`, `appsink`, `rtspsrc`, pad probe sayfaları; kaynak bölümünde adresleri). Bu bölümdeki türetmeler bu dersin kendi çıkarımıdır; belge yalnız ayarların tanımını verir.

#### Matematik 1: `queue` dolu ne zaman sayılır ve varsayılan sınırlar kaç kare eder

![Türetme kartı: Matematik 1: queue dolu ne zaman sayılır ve varsayılan sınırlar kaç kare eder](gorsel/k2-tur-01.png)

*Türetme kartı: Matematik 1: queue dolu ne zaman sayılır ve varsayılan sınırlar kaç kare eder (adımlar numaralı).*

1080p NV12 için *b* = 3 110 400: 10 485 760/3 110 400 = 3,371 → `K_(bayt) = 4`. BGR için *b* = 6 220 800: 1,686 → 2. Sıkıştırılmış H.264 için *b* ≈ 8704 (8,5 KB): `K_(bayt) = 1205`, *K*ₑₜₖᵢₙ = min(1205, 200, 30) = 30. Sonuç: ham 1080p karede varsayılan `queue` 200 değil 4 kareye iner; sıkıştırılmış akışta 30 kareye (1 s). *"Varsayılan 200 kare"* varsayımı yalnız küçük tamponda doğrudur.

> **Sonuç: kuyruk kapasitesi.** *K*ₑₜₖᵢₙ = min(⌈*B*ₘₐₓ/*b*⌉, *N*ₘₐₓ, *τ*ₘₐₓ*f*). Ham 1080p NV12'de 4, BGR'de 2, sıkıştırılmış H.264'te 30 kare. Ölçüm 3 bu tabloyu basar.

#### Matematik 2: aşırı yük, kayıp ve birikim

![Türetme kartı: Matematik 2: aşırı yük, kayıp ve birikim](gorsel/k2-tur-02.png)

*Türetme kartı: Matematik 2: aşırı yük, kayıp ve birikim (adımlar numaralı).*

Bu derste *T* = 33,3 ms, *s* = 50 ms, *D* = 6 s: *μ* = 20, *λ* = 30. İşlenen ≈ 120, kayıp oranı 1 − 33,3/50 = 33,3%, birikim 6 (30 − 20) = 60 kare.

#### Matematik 3: üç kuyruk türünde yaş

*s* > *T* ve kuyruk hep dolu olsun (kararlı durum). Tüketici bir kareyi bitirince kuyruğun başından yenisini alır. *u*, o anda kuyruğun en yeni karesinin yaşıdır; faz rastgele ise *u* ∼ *U*[0, *T*), 𝔼[*u*] = *T*/2.

![Türetme kartı: Matematik 3: üç kuyruk türünde yaş](gorsel/k2-tur-03.png)

*Türetme kartı: Matematik 3: üç kuyruk türünde yaş (adımlar numaralı, sonuç kutusu en altta).*

**Faz notu.** Formüller faz rastgele varsayar. *s* = 1,5 *T* iken geliş ve işleme fazı kilitlenir: kuyruk *K* = 1 için alınan karenin yaşı dönüşümlü 0 ve *T*/2 = 16,7 ms olur, ortalama *T*/4 = 8,3 ms. Ayrık-zaman modeli (aşağıda) bu kilitli durumu hesaplar; formülden *T*/4 ≈ 8 ms düşük çıkması bundandır. Gerçek hatta zamanlama titreşimi fazı karıştırır: ölçüm formüle daha yakın çıktı.

#### Matematik 4: PTS boşluğundan kare kaybı ve sayım denklemi

![Türetme kartı: Matematik 4: PTS boşluğundan kare kaybı ve sayım denklemi](gorsel/k2-tur-04.png)

*Türetme kartı: Matematik 4: PTS boşluğundan kare kaybı ve sayım denklemi (adımlar numaralı).*

**Prob'un görmediği kayıp.** Ped prob'u pede giren tamponu görür. `appsink` kendi içinde kare atarsa (`drop=true`), sink ped'indeki prob atılanı *de* görmüştür: PTS boşluğu 0 çıkar. Atılan sayısı appsink'in kendi sayacından ya da uygulamanın çektiği karelerin PTS'inden okunur. Ölçüm 4 satır 7 bunu gösterir.

#### Matematik 5: uçtan uca gecikme bütçesi

Ders 0023'teki zincire GStreamer'ın payları eklenir:

![Formül: L = L_{kamera} + L_{ağ} + L_{jitterbuffer} + L_{kod\ çözme} + L_{queue} + L_{dönüşüm} + L_{çıkarım}](gorsel/k2-form-01.png)

`L_(jitterbuffer)` `rtspsrc latency` ile belirlenir (belgede varsayılan 2000 ms). Titreşim tamponu paketleri sıraya sokmak için bekletir; sınırı küçültmek gecikmeyi düşürür, ama geç gelen paket atılır. Bu makinede RTSP kaynağı ve `rtspsrc` yok; bu terim ölçülmedi. `L_(queue)` Matematik 3'ten gelir. `L_(kodçözme)` bu derste ölçüldü: kare başına ortalama 2,8 ms (PyAV, 1080p H.264, yazılım, NV12 dizisine dahil). Bir `appsink` `sync=true` (varsayılan) ise kareyi saate göre tutabilir; en düşük gecikme için `sync=false` yazılır.

### Elle örnek: 30 FPS kaynak, 20 FPS tüketici

*T* = 33,33 ms, *s* = 50 ms, *D* = 6 s, *K* = 4. Her adım Ölçüm 4'ün satırlarıyla karşılaştırılır.

#### Adım 1: hızlar ve yük

- *λ* = 1/0,03333 = 30 kare/s; *μ* = 1/0,05 = 20 kare/s; *ρ* = 50/33,33 = 1,5 (aşırı yük).
- Teklif: *N* = 30·6 = 180. Ölçülen: 180 (yalnız bloke olmayan ayarlarda; bloke satırlarda kaynak daha az teklif edebildi, aşağıda).

#### Adım 2: işlenen ve atılan

- İşlenen ≈ *μD* = 20·6 = 120. Ölçülen: 119 (7 ayarda) ve 118 (satır 1); model 119.
- Atılan ≈ 180 − 120 = 60. Ölçülen: satır 4: 58 atılan + 3 kuyrukta; satır 5: 58 + 3; satır 6: 61 + 0; satır 7: 60 + 1.
- Kayıp oranı 1 − 33,3/50 = 33,3%. Ölçülen: 61/180 = 33,9% (satır 2 ve 4-8).

#### Adım 3: birikim

- Atmayan ayarda birikim *D*(*λ* − *μ*) = 6·10 = 60 kare. Ölçülen: satır 2'de kuyrukta 61, satır 8'de appsink'te 61. Aynı kare sayısı iki farklı yerde durdu.
- Bayt: 61·3 110 400 = 189,7 MB. Aynı yük 10 dakika sürerse 600·10 = 6000 kare = 6000·3 110 400 = 18,66 GB; sınırsız `appsink` belleği bu hızla yer.

#### Adım 4: yaş

- Downstream, *K* = 1: (1 − 0,5)·33,33 + 50 = 66,7 ms. Ölçülen p50: 67 (satır 6) ve 67 (satır 7, *K* = 1 eşdeğeri). Model (kilitli faz): 58.
- Downstream, *K* = 4: 3,5·33,33 + 50 = 166,7 ms. Ölçülen: 167; model: 157.
- Upstream, *K* = 4: 5·50 − 16,7 = 233,3 ms. Ölçülen: 235; model: 223.
- Bloke/sınırsız: *a*ₙ = *s* + *n*(*s* − *T*) = 50 + 16,67 *n*; medyan kare *n* ≈ 59,5: 50 + 991,7 = 1041,7 ms. Ölçülen: 1074, 1073, 1076, 1080 (satır 1, 2, 3, 8); model 1037. p95: *n* ≈ 113 için 1933 ms; ölçülen 1978-1989.

#### Adım 5: PTS ve sayım denklemi

- Satır 5: teklif 180, alınan 119 → fark 61. PTS boşlukları: 58 boşluk, her biri 1 kare (Σ *g*ⱼ = 58) ve sondaki boşluk 3: 58 + 3 = 61. Denklem tuttu.
- Sayım denklemi: 180 = 119 + 58 + 3 (işlenen + atılan + kalan). Çıktıdaki "denk" sütunu 8 satırda da *evet*.
- Satır 7'de PTS boşluğu 0 ve 0 + 0 çıktı, oysa 60 kare atıldı: prob appsink'in önünde duruyor (Matematik 4).

#### Adım 6: tüketici hızlıysa

- Gerçek hat (Ölçüm 5): kare başına iş 15,9 ms ve 14,5 ms. `ρ = 15,9/33,3 = 0,48 < 1`: kuyruk boş kalır, yaş ≈ iş süresi. Ölçülen p50 16 ve 14 ms. Varsayılan kuyrukta 0 kare, `leaky=downstream` 2 kuyrukta 1 kare atıldı (180'den 179 işlendi). Kayıp yalnız anlık yavaşlamada olur; GPU canlı bir uygulamayla paylaşıldığından bu tek koşuda gürültü olabilir.

### Kod: ölçümler

Dosya: `asama-8/kod/0024_gstreamer_hatti.py` (PNG: `asama-8/kod/cikti/0024_kuyruk_ayarlari.png`). Çalıştırma, tek GPU süreci ve bellek kapısıyla:

```
asama-8\.venv-gpu\Scripts\python.exe araclar\gpu_calistir.py asama-8\.venv-gpu\Scripts\python.exe -X utf8 -u asama-8\kod\0024_gstreamer_hatti.py > asama-8\kod\cikti\0024_cikti.txt
```

Ortam: PyAV 19.0.2, PyTorch 2.15.0+cu132, RTX 5070 Ti; yok: GStreamer, DeepStream, Jetson. Tohum sabit. Betik 8 koşu × 6 s ve 2 gerçek hat koşusu × 6 s içerir; ölçüm süreleri toplamı yaklaşık 1 dakikadır, içe aktarma ve hazırlık ayrıdır (GPU kilidi bekleme süresi dışında toplam süre ayrıca ölçülmedi). Ders 0023'ün `nv12_rgb_gpu` ve `yolo_modeli` fonksiyonları ve kare üretici `0023_rtsp_ffmpeg.py`'den içe aktarılır; yeniden yazılmadı. Video: aynı üretici ile 1080p, 200 kare, H.264, GOP 30, B yok. Ölçümler tek koşudur ve GPU/CPU canlı bir uygulamayla paylaşıldığı için ms değerleri birkaç ms oynar; sıralama güvenilir.

#### Ölçüm 1: yetenek kesişimi ve gst-launch bağlama modeli

Öğe şablonları öğreticidir (gerçeği `gst-inspect-1.0` söyler). Bağlama, iki pedin yeteneklerini alan alan kesiştirir; `video/x-raw,format=BGR` gibi bir parça kesişime süzgeç ekler.

```
class Caps:
    """Yetenek: ortam türü + alan -> değer kümesi. Boş alan = o alanda kısıt yok."""

    def __init__(self, tur, **alanlar):
        self.media = tur
        self.alan = {k: frozenset(v if isinstance(v, (set, frozenset, list, tuple)) else [v])
                     for k, v in alanlar.items()}

    def kesisim(self, o):
        if "ANY" in (self.media, o.media):
            return o if self.media == "ANY" else self
        if self.media != o.media:
            return None
        alan = {}
        for k in set(self.alan) | set(o.alan):
            if k in self.alan and k in o.alan:
                ortak = self.alan[k] & o.alan[k]
                if not ortak:
                    return None
                alan[k] = ortak
            else:
                alan[k] = self.alan.get(k) or o.alan[k]
        return Caps(self.media, **alan)

    def __str__(self):
        if self.media == "ANY":
            return "ANY"
        a = ",".join(f"{k}={'{' + ','.join(sorted(v)) + '}' if len(v) > 1 else next(iter(v))}"
                     for k, v in sorted(self.alan.items()))
        return self.media + ("," + a if a else "")
```

```
def launch_baglama(aciklama):
    """gst-launch tarzı dizgiyi böler, ardışık öğeleri yetenek kesişimiyle bağlar. (parse_launch modeli)"""
    parcalar = [p.strip() for p in aciklama.split("!")]
    onceki, onceki_ad, filtre, sonuc = None, None, None, []
    for p in parcalar:
        ilk = p.split()[0]
        if "/" in ilk.split(",")[0]:
            media, *alanlar = ilk.split(",")
            d = {a.split("=")[0]: a.split("=")[1] for a in alanlar}
            filtre = Caps(media, **d)
            continue
        if ilk not in KAYIT:
            return sonuc + [f"HATA: no element \"{ilk}\""]
        sink, src, _ = KAYIT[ilk]
        if onceki is not None:
            if sink is None:
                return sonuc + [f"HATA: {ilk} kaynak öğedir, girişi yok"]
            hat = onceki
            if filtre is not None:
                hat = hat.kesisim(filtre) if hat else None
            k = hat.kesisim(sink) if hat else None
            if k is None:
                sol = f"[{onceki}] ∩ filtre [{filtre}]" if filtre is not None and onceki.kesisim(filtre) is None                     else f"[{hat}] ∩ [{sink}]"
                return sonuc + [f"HATA: {onceki_ad} -> {ilk}: not-negotiated: {sol} = boş"]
            sonuc.append(f"{onceki_ad} -> {ilk}: {k}")
        onceki, onceki_ad, filtre = src, ilk, None
    return sonuc
```

#### Ölçüm 2: durum geçişi ve veri yolu

```
class Bus:
    def __init__(self):
        self.iletiler = collections.deque()

    def post(self, tur, kaynak, **veri):
        self.iletiler.append((tur, kaynak, veri))

    def pop_filtered(self, turler):
        while self.iletiler:
            m = self.iletiler.popleft()
            if m[0] in turler:
                return m
        return None

class Hat:
    """Pipeline: durum her seferinde BİR basamak ilerler; her basamakta STATE_CHANGED iletisi."""

    def __init__(self, ad, ogeler, canli=True, hatali=False):
        self.ad, self.ogeler, self.canli, self.hatali = ad, ogeler, canli, hatali
        self.durum, self.bus = "NULL", Bus()

    def set_state(self, hedef):
        i, j = DURUMLAR.index(self.durum), DURUMLAR.index(hedef)
        adim = 1 if j > i else -1
        sonuc = "SUCCESS"
        while i != j:
            yeni = DURUMLAR[i + adim]
            if adim == 1 and yeni == "PAUSED" and self.hatali:
                self.bus.post("ERROR", self.ogeler[-1], mesaj="not-negotiated (streaming stopped, reason not-negotiated)")
                return "FAILURE"
            if adim == 1 and yeni == "PAUSED" and self.canli:
                sonuc = "NO_PREROLL"  # canlı kaynak PAUSED'da veri üretmez: ön yükleme olmaz
            self.bus.post("STATE_CHANGED", self.ad, eski=self.durum, yeni=yeni,
                          bekleyen=DURUMLAR[j] if yeni != hedef else "VOID_PENDING")
            self.durum, i = yeni, i + adim
        return sonuc
```

#### Ölçüm 3: `queue` varsayılan sınırları

Matematik 1'in tablosu `bolum3` ile basılır. Hesap: `math.ceil(10485760 / bayt)`, adet sınırı ve 1 sn × FPS'in en küçüğü.

#### Ölçüm 4: ped, `queue` ve `appsink` modeli; 8 ayar

Ped, prob'u çağırır, sonra sahibine tamponu verir. `CanliKaynak` gerçek PyAV kod çözmesi yapar ve kareleri 30 FPS gerçek zaman hızıyla iter; yakalama anı zamanlama anıdır (kamera damgası modeli). `Queue` öğesi belgedeki üç sınır ve `leaky` kipleriyle yazılmıştır.

```
class Ped:
    def __init__(self, ad, sahip):
        self.ad, self.sahip, self.es, self.problar = ad, sahip, None, []

    def add_probe(self, fn):
        self.problar.append(fn)

    def push(self, buf):
        return self.es.alin(buf)

    def alin(self, buf):
        for p in self.problar:
            p(buf)
        return self.sahip.chain(buf)

class Queue:
    """queue öğesi: iş parçacığı sınırı. leaky: 0 yok, 1 upstream (yeni kare atılır), 2 downstream (en eski atılır)."""

    def __init__(self, dur, buffers=200, bayt=10485760, sure_ns=NS, leaky=0):
        self.sink, self.src = Ped("sink", self), Ped("src", self)
        self.dur, self.mb, self.mbyte, self.msure, self.leaky = dur, buffers, bayt, sure_ns, leaky
        self.dq, self.cv, self.bayt, self.atilan, self.en_cok = collections.deque(), threading.Condition(), 0, 0, 0
        self.th = threading.Thread(target=self.calis, daemon=True)

    def dolu(self):
        sure = len(self.dq) * NS // FPS
        return ((self.mb > 0 and len(self.dq) >= self.mb) or (self.mbyte > 0 and self.bayt >= self.mbyte)
                or (self.msure > 0 and sure >= self.msure))

    def chain(self, buf):
        with self.cv:
            while self.dolu():
                if self.leaky == 1:
                    self.atilan += 1
                    return
                if self.leaky == 2:
                    eski = self.dq.popleft()
                    self.bayt -= eski.nbayt
                    self.atilan += 1
                    continue
                if self.dur.ev.is_set():
                    self.dur.terket()
                    return
                self.cv.wait(0.05)
            self.dq.append(buf)
            self.bayt += buf.nbayt
            self.en_cok = max(self.en_cok, len(self.dq))
            self.cv.notify()

    def calis(self):
        while True:
            with self.cv:
                while not self.dq:
                    if self.dur.ev.is_set():
                        return
                    self.cv.wait(0.05)
                b = self.dq.popleft()
                self.bayt -= b.nbayt
                self.cv.notify_all()
            if self.dur.ev.is_set():
                self.dur.terket()
                continue
            self.src.push(b)

    def seviye(self):
        return len(self.dq)
```

`appsink` iki kipte modellendi: geri çağrı (`new-sample` sinyali, akış iş parçacığında koşar; satır 1-6) ve çekme (`pull-sample`, uygulama iş parçacığı; satır 7-8).

```
class AppSinkCek:
    """appsink, pull-sample biçimi: uygulama iş parçacığı kareyi çeker. max-buffers=0: sınırsız."""

    def __init__(self, dur, tuketici_s, yas, max_buffers=0, drop=False):
        self.sink, self.dur, self.s, self.yas = Ped("sink", self), dur, tuketici_s, yas
        self.mb, self.drop = max_buffers, drop
        self.dq, self.cv, self.atilan, self.islenen = collections.deque(), threading.Condition(), 0, 0
        self.th = threading.Thread(target=self.calis, daemon=True)

    def chain(self, buf):
        with self.cv:
            while self.mb > 0 and len(self.dq) >= self.mb:
                if self.drop:
                    self.dq.popleft()
                    self.atilan += 1
                    break
                if self.dur.ev.is_set():
                    self.dur.terket()
                    return
                self.cv.wait(0.05)
            self.dq.append(buf)
            self.cv.notify()

    def calis(self):
        while True:
            with self.cv:
                while not self.dq:
                    if self.dur.ev.is_set():
                        return
                    self.cv.wait(0.05)
                if self.dur.ev.is_set():
                    return
                b = self.dq.popleft()
                self.cv.notify_all()
            self.s(b)
            self.yas.append((b.cap, time.perf_counter() - b.cap, b.idx))
            self.islenen += 1

    def seviye(self):
        return len(self.dq)
```

PTS boşluğu ve ayrık-zaman modeli (Matematik 3'ün türetmesini kodla doğrular; zaman adımı 0,1 ms):

```
def pts_bosluk(idxler):
    """PTS'ten kare kaybı: ardışık alınan karelerin PTS farkı / kare süresi - 1."""
    bos, onceki = [], -1
    for i in idxler:
        g = i - onceki - 1
        if g > 0:
            bos.append(g)
        onceki = i
    return bos

def model(s, K, leaky, sure=6.0, dt=0.0001, cek=False):
    """T aralıkla gelen kareler; tek tüketici s saniyede bir kare işler.
    K: queue (cek=False) ya da appsink max-buffers (cek=True) kapasitesi. leaky 0/1/2.
    Dönen: işlenen, atılan, p50 yaş (s), p95 yaş (s)."""
    q = collections.deque()
    t, n_gelen, mesgul, bitis, yaslar, atilan = 0.0, 0, False, 0.0, [], 0
    sonraki = 0.0
    bekleyen = None
    while t < sure:
        if mesgul and t >= bitis:
            yaslar.append(t - cap)
            mesgul = False
        if not mesgul and q:
            cap = q.popleft()
            mesgul, bitis = True, t + s
        if bekleyen is None and t >= sonraki and n_gelen * T < sure:
            bekleyen = n_gelen * T
            n_gelen += 1
        if bekleyen is not None:
            if len(q) < K:
                q.append(bekleyen)
                bekleyen = None
                sonraki = n_gelen * T
            elif leaky == 1:
                atilan += 1
                bekleyen = None
                sonraki = n_gelen * T
            elif leaky == 2:
                q.popleft()
                atilan += 1
                q.append(bekleyen)
                bekleyen = None
                sonraki = n_gelen * T
        t += dt
    if not yaslar:
        return 0, atilan, float("nan"), float("nan")
    return len(yaslar), atilan, float(np.percentile(yaslar, 50)), float(np.percentile(yaslar, 95))
```

#### Ölçüm 5: gerçek hat

Aynı kaynak, `queue` ve geri çağrı; tüketici gerçek iştir: `nv12_rgb_gpu` (GPU'da NV12→RGB), 640×640 yeniden boyutlama, YOLO11n FP16 çıkarımı, GPU eşitleme. Ağırlık: `yolo11n.pt` (Ders 0023'teki gibi).

#### Çıktı

Aşağıdaki, `asama-8/kod/cikti/0024_cikti.txt` dosyasının birebir içeriğidir. Son bölüm (`--- Aşağıdakiler ... ---` sonrası) betiğin yalnız *yazdırdığı* komut ve kod metnidir; çalıştırılmadı.

```
av 19.0.2, torch 2.15.0+cu132, GPU NVIDIA GeForce RTX 5070 Ti; GStreamer: yok
=== 1. Yetenek (caps) kesişimi ve bağlama (model; gerçek GStreamer çalıştırılmadı) ===
$ gst-launch-1.0 rtspsrc ! rtph264depay ! h264parse ! avdec_h264 ! videoconvert ! video/x-raw,format=BGR ! appsink
   rtspsrc -> rtph264depay: application/x-rtp,encoding-name=H264,media=video
   rtph264depay -> h264parse: video/x-h264,alignment=au,stream-format={avc,byte-stream}
   h264parse -> avdec_h264: video/x-h264,alignment=au,stream-format={avc,byte-stream}
   avdec_h264 -> videoconvert: video/x-raw,format={I420,NV12}
   videoconvert -> appsink: video/x-raw,format=BGR
$ gst-launch-1.0 rtspsrc ! rtph264depay ! h264parse ! nvh264dec ! videoconvert ! appsink
   rtspsrc -> rtph264depay: application/x-rtp,encoding-name=H264,media=video
   rtph264depay -> h264parse: video/x-h264,alignment=au,stream-format={avc,byte-stream}
   h264parse -> nvh264dec: video/x-h264,alignment=au,stream-format={avc,byte-stream}
   nvh264dec -> videoconvert: video/x-raw,format=NV12
   videoconvert -> appsink: video/x-raw,format={BGR,BGRx,I420,NV12,RGB}
$ gst-launch-1.0 rtspsrc ! rtph264depay ! videoconvert ! appsink
   rtspsrc -> rtph264depay: application/x-rtp,encoding-name=H264,media=video
   HATA: rtph264depay -> videoconvert: not-negotiated: [video/x-h264,alignment=au,stream-format={avc,byte-stream}] ∩ [video/x-raw,format={BGR,BGRx,I420,NV12,RGB}] = boş
$ gst-launch-1.0 rtspsrc ! rtph264depay ! h264parse ! avdec_h264 ! video/x-raw,format=BGR ! appsink
   rtspsrc -> rtph264depay: application/x-rtp,encoding-name=H264,media=video
   rtph264depay -> h264parse: video/x-h264,alignment=au,stream-format={avc,byte-stream}
   h264parse -> avdec_h264: video/x-h264,alignment=au,stream-format={avc,byte-stream}
   HATA: avdec_h264 -> appsink: not-negotiated: [video/x-raw,format={I420,NV12}] ∩ filtre [video/x-raw,format=BGR] = boş
Not: rtspsrc ped'leri 'sometimes' ped'dir (oturum kurulunca doğar); gst-launch ve parse_launch bunu kendisi bağlar, elle kurulan hatta 'pad-added' sinyali gerekir.
=== 2. Durum geçişleri ve veri yolu iletileri (model) ===
set_state(PLAYING) -> NO_PREROLL
  STATE_CHANGED  pipeline0  NULL -> READY (bekleyen: PLAYING)
  STATE_CHANGED  pipeline0  READY -> PAUSED (bekleyen: PLAYING)
  STATE_CHANGED  pipeline0  PAUSED -> PLAYING (bekleyen: VOID_PENDING)
  EOS            rtspsrc0   
set_state(NULL) -> SUCCESS | son durum: NULL
hatalı hat: set_state(PLAYING) -> FAILURE | durum: READY
  veri yolu: ERROR videoconvert0 not-negotiated (streaming stopped, reason not-negotiated)
=== 3. queue varsayılan sınırları: hangisi önce dolar ===
akış                              kare bayt  bayt sınırı  adet  1 sn   önce dolan
1080p NV12 (kod çözücü çıkışı)      3110400            4   200    30       4 (bayt)
1080p BGR (videoconvert sonrası)    6220800            2   200    30       2 (bayt)
H.264 sıkıştırılmış (≈8,5 KB)          8704         1205   200    30      30 (süre)
Model kuralı: queue seviye >= sınır olunca dolu sayılır; bu kuralın gerçek kaynak kodla tam örtüştüğü bu makinede doğrulanmadı.
=== 4. Tüketici 50 ms/kare (20 FPS), kaynak 30 FPS, 6 sn; gerçek PyAV H.264 kod çözme (1080p, NV12) ===
Kaynak: PyAV; kamera damgası = zamanlama anı. Tüketici: time.sleep ile benzetilmiş ağır model.
Not: 1. ayarda queue'nun varsayılan bayt sınırı (10 MiB) 1080p NV12'de devreye girer (3. bölüm).
ayar                                     teklif işlenen atılan kalan  denk  kayıp%   PTS boşluk adet/en uzun/Σ+son  yaş p50/p95 ms  sink girişi p50 ms
1 queue varsayılan, geri çağrı              123     118      0     5  evet     4.1                         0/0/0+5    1074/1978                   1024
2 queue 200 adet (bayt/süre sınırı yok)     180     119      0    61  evet    33.9                        0/0/0+61    1073/1985                   1023
3 queue 4, leaky=no                         124     119      0     5  evet     4.0                         0/0/0+5    1076/1988                   1026
4 queue 4, leaky=upstream                   180     119     58     3  evet    33.9                       55/1/55+6     235/251                     185
5 queue 4, leaky=downstream                 180     119     58     3  evet    33.9                       58/1/58+3     167/182                     116
6 queue 1, leaky=downstream                 180     119     61     0  evet    33.9                       61/1/61+0      67/82                       17
7 queue yok, appsink max=1 drop=true        180     119     60     1  evet    33.9                         0/0/0+0      67/83                        0
8 queue yok, appsink max=0 (sınırsız)       180     119      0    61  evet    33.9                         0/0/0+0    1080/1989                      0
kod çözme (kare başına, kod çözme + NV12 dizi): ortalama 2.8 ms

Ayrık-zaman modeli (aynı T=33,3 ms, s=50 ms; dt=0,1 ms) ile ölçüm karşılaştırması: yaş p50 ms
ayar                                       ölçüm   model  fark ms   işlenen ölçüm/model
1 queue varsayılan, geri çağrı              1074    1037       37        118/119      
2 queue 200 adet (bayt/süre sınırı yok)     1073    1037       36        119/119      
3 queue 4, leaky=no                         1076    1037       39        119/119      
4 queue 4, leaky=upstream                    235     223       12        119/119      
5 queue 4, leaky=downstream                  167     157       10        119/119      
6 queue 1, leaky=downstream                   67      58       10        119/119      
7 queue yok, appsink max=1 drop=true          67      58       10        119/119      
8 queue yok, appsink max=0 (sınırsız)       1080    1037       43        119/119      
Kapalı formüller (T = 33,3 ms, s = 50 ms): leaky=downstream  (K - 1/2)T + s; leaky=upstream  (K + 1)s - T/2 (ortalama).
  K=1: downstream   66.7 ms; upstream   83.3 ms
  K=4: downstream  166.7 ms; upstream  233.3 ms
=== 5. Gerçek hat: PyAV kod çözme -> queue -> GPU'da NV12->RGB -> YOLO11n FP16 (batch 1, 640x640) ===
ayar                               teklif işlenen atılan PTS boşluk  yaş p50/p95 ms  iş ms/kare
queue varsayılan (leaky=no)           180     180      0          0      16/25             15.9
queue 2, leaky=downstream             180     179      1          1      14/21             14.5
tepe GPU belleği (torch): 94 MB

--- Aşağıdakiler bu makinede ÇALIŞTIRILMADI (GStreamer yok) ---
# 1) Öğe özelliklerini oku
gst-inspect-1.0 rtspsrc | findstr /i "latency drop-on-latency protocols"
gst-inspect-1.0 queue
gst-inspect-1.0 appsink
# 2) RTSP -> BGR kare, en yeni kareyi tut (masaüstü NVIDIA)
gst-launch-1.0 -v rtspsrc location=rtsp://KAMERA/akis latency=200 protocols=tcp ! rtph264depay ! h264parse ! nvh264dec ! queue max-size-buffers=2 leaky=downstream ! videoconvert ! video/x-raw,format=BGR ! appsink name=sink drop=true max-buffers=1 sync=false
# 3) Jetson
gst-launch-1.0 rtspsrc location=rtsp://KAMERA/akis latency=200 ! rtph264depay ! h264parse ! nvv4l2decoder ! nvvidconv ! video/x-raw,format=BGRx ! videoconvert ! video/x-raw,format=BGR ! appsink drop=true max-buffers=1 sync=false
# 4) Hata ayıklama (PowerShell)
$env:GST_DEBUG = "3,rtspsrc:5"; gst-launch-1.0 ...


import gi
gi.require_version("Gst", "1.0")
from gi.repository import Gst
import numpy as np
Gst.init(None)
hat = Gst.parse_launch("rtspsrc location=... latency=200 ! ... ! videoconvert ! video/x-raw,format=BGR ! appsink name=sink drop=true max-buffers=1 sync=false emit-signals=false")
sink = hat.get_by_name("sink")
sayac = {"gelen": 0, "son_pts": None, "bosluk": 0}
def prob(ped, bilgi):
    buf = bilgi.get_buffer()
    if sayac["son_pts"] is not None and buf.pts - sayac["son_pts"] > 1.5 * Gst.SECOND // 30:
        sayac["bosluk"] += round((buf.pts - sayac["son_pts"]) / (Gst.SECOND / 30)) - 1
    sayac["son_pts"] = buf.pts; sayac["gelen"] += 1
    return Gst.PadProbeReturn.OK
sink.get_static_pad("sink").add_probe(Gst.PadProbeType.BUFFER, prob)
hat.set_state(Gst.State.PLAYING)
while True:
    ornek = sink.emit("try-pull-sample", 1 * Gst.SECOND)
    if ornek is None: continue
    buf, caps = ornek.get_buffer(), ornek.get_caps().get_structure(0)
    ok, m = buf.map(Gst.MapFlags.READ)
    kare = np.frombuffer(m.data, np.uint8).reshape(caps.get_value("height"), caps.get_value("width"), 3).copy()
    buf.unmap(m)
```

#### Çıktıyı okumak

- **Bölüm 1.** İlk iki hat bağlanır (yetenek kesişimleri doludur). Üçüncüsü `rtph264depay ! videoconvert`: H.264 ile ham video kesişmez, *not-negotiated*. Dördüncüsü `avdec_h264 ! video/x-raw,format=BGR`: kod çözücü yalnız I420 ve NV12 verir (modelde); BGR için araya `videoconvert` girmeli. Gerçek GStreamer'da bu iki hat kurulurken "could not link" ya da çalışırken *not-negotiated* verir; mesaj sözcüklerinin eşleşmesi bu makinede doğrulanmadı.
- **Bölüm 2.** NULL → PLAYING üç ayrı iletiyle, birer basamak. Canlı kaynak olduğundan dönüş `NO_PREROLL`. Hatalı hatta `set_state` `FAILURE` döner, durum READY'de kalır ve veri yolunda `ERROR` bekler. Bu yüzden her `set_state` dönüşü okunmalı.
- **Bölüm 3.** 1080p NV12'de bayt sınırı 4 kare, BGR'de 2 kare; sıkıştırılmış akışta süre sınırı (30 kare) bağlar.
- **Bölüm 4, satır 1 ve 3.** Kuyruk 4 kare ve bloke: kaynak 123-124 kare teklif edebildi (180 değil), çünkü push bloke oldu; kuyrukta 4 ve kaynakta 1 kare takılı (kalan 5). Yaş 1,07 s. Satır 1 (varsayılan) ve 3 (`max-size-buffers=4`) aynı: varsayılan sınır zaten 4 kareye iniyor.
- **Satır 2 ve 8.** Geniş kuyruk (200) ve sınırsız appsink aynı yaşı (≈1,07 s) verir; birikim kuyrukta ya da appsink'te durur. Kaynak bloke olmadığından hata görünmez: kayıp yok, yalnız yaş büyüyor.
- **Satır 4-7.** Atan ayarlar yaşı 235, 167, 67, 67 ms'ye indirir; kayıp ≈ %33,9 hepsinde aynı (Matematik 2). Model ve ölçüm 10-12 ms içinde.
- **Ölçüm 5.** Tüketici hızlıysa ayar fark etmez: yaş 14-16 ms, kayıp 0-1 kare.

![Sekiz kuyruk ayarı için işlenen karenin medyan yaşı: 1074, 1073, 1076, 235, 167, 67, 67, 1080 ms](gorsel/k2-sek-03.png)

*Şekil 3. Ölçüm 4'ün yaş p50 değerleri (tek koşu). Turuncu: atmayan ayarlar, yaş büyür ve ölçüm süresiyle ölçeklenir. Mavi: upstream, yeşil: downstream ve `appsink drop`. Kayıp oranı yeşil ve mavi çubuklarda %33,9; turuncuda satır 2 ve 8'de %33,9 işlenmeyen (kuyrukta bekleyen), satır 1 ve 3'te %4 (kaynak daha az teklif etti).*

#### Hat metinleri: bu makinede çalıştırılmadı

Aşağıdaki komutlar GStreamer kurulu bir makinede (Windows için GStreamer MSVC çalışma zamanı ve geliştirme paketi, ya da Jetson) denenmeli. Ayar adları belgeden yazıldı.

**1) Öğe özelliklerini oku** (`gst-inspect-1.0`; bir öğenin ped şablonlarını, yeteneklerini ve özelliklerini varsayılanlarıyla yazar):

```
gst-inspect-1.0 queue
gst-inspect-1.0 appsink
gst-inspect-1.0 rtspsrc | findstr /i "latency drop-on-latency protocols"
```

**Çıktıyı okuma.** `gst-inspect-1.0 queue` çıktısında iki bölüm önemlidir: *Pad Templates* (SINK ve SRC ped'inin kabul ettiği yetenekler; `Availability: Always` sabit, `Sometimes` sonradan doğan ped), *Element Properties* (her özellik için tür ve `Default` değeri; `max-size-buffers`, `max-size-bytes`, `max-size-time`, `leaky` buradan okunur). Bu dersteki 200 / 10 485 760 / 1 000 000 000 ns varsayılanlarını kendi sürümünde buradan doğrula.

**2) Masaüstü NVIDIA, RTSP → BGR kare, en yeni kareyi tut.** `!` iki öğeyi bağlar; `video/x-raw,format=BGR` bir yetenek süzgecidir; `name=` öğeye ad verir. `gst-launch-1.0` bir uygulama olmadığından `appsink`'ten kare okuyamaz; bu dizgi `Gst.parse_launch`'a verilir (madde 5).

```
gst-launch-1.0 -v rtspsrc location=rtsp://KAMERA/akis latency=200 protocols=tcp ! rtph264depay ! h264parse ! nvh264dec ! queue max-size-buffers=2 leaky=downstream ! videoconvert ! video/x-raw,format=BGR ! appsink name=sink drop=true max-buffers=1 sync=false
```

**3) Jetson.** Kod çözücü `nvv4l2decoder` NVMM belleğinde (GPU/NVIDIA bellek) kare üretir; `nvvidconv` onu sistem belleğine ve CPU'nun anladığı biçime indirir:

```
gst-launch-1.0 rtspsrc location=rtsp://KAMERA/akis latency=200 ! rtph264depay ! h264parse ! nvv4l2decoder ! nvvidconv ! video/x-raw,format=BGRx ! videoconvert ! video/x-raw,format=BGR ! appsink drop=true max-buffers=1 sync=false
```

**4) Hata ayıklama.** `GST_DEBUG` ortam değişkeni günlük düzeyini verir: 1 ERROR, 2 WARNING, 3 FIXME, 4 INFO, 5 DEBUG, 6 LOG, 7 TRACE. Kategori ile birlikte yazılır: `GST_DEBUG=3,rtspsrc:5` (her şey düzey 3, `rtspsrc` düzey 5). PowerShell:

```
$env:GST_DEBUG = "3,rtspsrc:5"
gst-launch-1.0 ...
```

**5) Python `Gst`, `appsink` ve ped prob'u** (bu da çalıştırılmadı; `PyGObject` ve GStreamer gerekir). `buf.map` ile bayt dizisi alınır, `.copy()` ile kopyalanır; `unmap` sonrası eski görünümü kullanmak geçersiz belleği okur.

```
import gi
gi.require_version("Gst", "1.0")
from gi.repository import Gst
import numpy as np
Gst.init(None)
hat = Gst.parse_launch("rtspsrc location=... latency=200 ! ... ! videoconvert ! video/x-raw,format=BGR ! appsink name=sink drop=true max-buffers=1 sync=false emit-signals=false")
sink = hat.get_by_name("sink")
sayac = {"gelen": 0, "son_pts": None, "bosluk": 0}
def prob(ped, bilgi):
    buf = bilgi.get_buffer()
    if sayac["son_pts"] is not None and buf.pts - sayac["son_pts"] > 1.5 * Gst.SECOND // 30:
        sayac["bosluk"] += round((buf.pts - sayac["son_pts"]) / (Gst.SECOND / 30)) - 1
    sayac["son_pts"] = buf.pts; sayac["gelen"] += 1
    return Gst.PadProbeReturn.OK
sink.get_static_pad("sink").add_probe(Gst.PadProbeType.BUFFER, prob)
hat.set_state(Gst.State.PLAYING)
while True:
    ornek = sink.emit("try-pull-sample", 1 * Gst.SECOND)
    if ornek is None: continue
    buf, caps = ornek.get_buffer(), ornek.get_caps().get_structure(0)
    ok, m = buf.map(Gst.MapFlags.READ)
    kare = np.frombuffer(m.data, np.uint8).reshape(caps.get_value("height"), caps.get_value("width"), 3).copy()
    buf.unmap(m)
```

Aynı hat öğe öğe de kurulabilir: `Gst.Pipeline.new`, her öğe için `Gst.ElementFactory.make`, `hat.add` ve `link`. `rtspsrc`'nin ped'i sonradan doğduğu için onu `rtph264depay`'a `pad-added` sinyalinde bağla. Durum için `hat.set_state(Gst.State.PLAYING)`, ileti için `hat.get_bus().timed_pop_filtered(...)` kullanılır. Bu yol çalıştırılmadı.

Not: `buf.pts` nanosaniyedir (`Gst.SECOND` = 10

9

). Prob appsink'in sink ped'ine konduğu için appsink'in kendi attığı kareyi göremez (Matematik 4). Atılan sayısı için `appsink` çekme tarafında PTS boşluğu sayılır.

### Sık yapılan hatalar

**Hata 1: sınırsız tampon ya da büyük kuyruk, "kayıp yok" diye iyi sanılır.** Belirti: kare kaybı sıfır, ama görüntü saniyeler geriden gelir ve bellek zamanla büyür. Neden: *λ* > *μ* iken birikim *D*(*λ* − *μ*) karedir. Ölçüm 4: satır 2 ve 8'de 61 kare birikti, yaş 1,07-1,08 s. 10 dakikada 6000 kare = 18,66 GB. Düzeltme: `leaky=downstream` ya da `appsink drop=true max-buffers=1`. `max-buffers=0` (sınırsız) `appsink`'te varsayılandır; yazmazsan sınırsızdır.

**Hata 2: leaky kuyruğu kod çözücüden önce koymak.** Belirti: kuyruk atmaya başlayınca görüntüde lekeler, bozuk kareler. Neden: kod çözücüden önceki tamponlar sıkıştırılmıştır; atılan bir P karesi sonrakilerin referansını yok eder, bozulma sonraki I karesine dek sürer (Ders 0023: bir P kaybı 19 bozuk kare). Düzeltme: atan kuyruk kod çözücüden *sonra*; kod çözücünün önündeki kuyruk atmasın.

**Hata 3: probu appsink'in önüne koyup kaybı sıfır sanmak.** Belirti: PTS boşluğu 0, ama uygulama az kare alıyor. Neden: `appsink drop=true` kareyi sink ped'inden *sonra* atar; prob hepsini görür. Ölçüm 4 satır 7: PTS boşluğu 0+0, atılan 60. Düzeltme: sayacı uygulamanın çektiği karelerden kur ya da `appsink` sayacını kullan; sayım denklemini (`N = N_isl + N_(atılan) + N_(kalan)`) her koşuda doğrula.

**Hata 4: rtspsrc'yi doğrudan bağlamak ve set\_state dönüşüne bakmamak.** Belirti: elle kurulan hatta bağlantı sessizce düşer, görüntü gelmez. Neden: `rtspsrc`'nin ped'leri *sometimes* ped'dir; RTSP oturumu kurulunca doğar. `gst-launch` ve `parse_launch` bunu kendi bağlar; elle kuruyorsan `pad-added` sinyalinde bağla. Ayrıca `set_state(PLAYING)` `FAILURE` dönebilir (Ölçüm 2) ve neden yalnız veri yolunda `ERROR` iletisindedir. Düzeltme: dönüşü kontrol et, veri yolunu oku, `GST_DEBUG=3,rtspsrc:5` aç.

**Hata 5: buf.map sonrası belleği kopyalamadan tutmak.** Belirti: kareler karışık, bazen çökme. Neden: `map` tamponun belleğini sana ödünç verir; `unmap` sonrası bellek yeniden kullanılır. `np.frombuffer` kopya değil görünümdür. Düzeltme: `.copy()` ya da işlemeyi `map`/`unmap` arasında bitir. Kopya ek bellek bandı demektir: 1080p BGR için kare başına 6 220 800 bayt, 30 FPS'te 186,6 MB/s.

**Hata 6: bloke ayarın düşük kayıp oranına bakıp iyi sanmak.** Belirti: bloke satırlarda "kayıp %4" çıkar, iyi görünür. Neden: kaynak bloke olunca daha az kare teklif eder; payda küçülür, yaş büyür. Düzeltme: yalnız kayba değil yaşa ve sayım denklemine birlikte bak (Ölçüm 4 satır 1 ve 3: yaş 1,07 s).

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** `queue` öğesi varsayılan sınırlarla (200 tampon, 10 MiB, 1 s) 1080p NV12 kareleri (3 110 400 bayt) tutuyor. Modelde kuyruk en çok kaç kare tutar?

a) 200 kare: adet sınırı

b) 30 kare: 1 s süre sınırı

c) 4 kare: bayt sınırı

d) 1205 kare: sıkıştırılmış boyuta göre

**Soru 2.** Kaynak 30 FPS, tüketici kare başına 50 ms. `queue max-size-buffers=1 leaky=downstream` ile ortalama yaş ve işlenmeyen kare oranı kabaca nedir?

a) 33 ms ve %0

b) 67 ms ve %33

c) 1000 ms ve %0

d) 150 ms ve %50

**Soru 3.** `queue max-size-buffers=4` (leaky yok) kullanıldı ama `appsink` `max-buffers` yazılmadı. Tüketici yavaş. Birikim nerede olur ve yaş ne olur?

a) Kuyrukta 4 kare tutar, yaş ≈ 4 kare süresi

b) Kaynak durur, yaş sabit kalır

c) Kare atılır, yaş ≈ 67 ms

d) Birikim `appsink`'e kayar (sınırsız); yaş büyür, bellek şişer

**Soru 4.** `appsink drop=true max-buffers=1` ile 60 kare atıldı. Prob appsink'in sink ped'ine kondu. Prob'un hesapladığı PTS boşluğu toplamı nedir ve neden?

a) 0: appsink kareyi sink ped'inden sonra atar, prob hepsini görür

b) 60: prob atılan kareleri sayar

c) 30: yarısını görür

d) Tanımsız: prob appsink'e konamaz

**Soru 5.** Kuyrukta kare atmak istiyorsun. `leaky=downstream` kuyruğunu hatta nereye koymalısın?

a) `rtspsrc`'den hemen sonra, ağ tamponunu küçük tutmak için

b) `h264parse`'tan sonra, kod çözmeden önce

c) Kod çözücüden sonra: atılan şey bağımsız ham karedir

d) Hiç fark etmez

### Kendin yap

1. **Elle hesapla.** *T* = 33,3 ms, tüketici *s* = 65 ms, *K* = 3, *D* = 6 s. İşlenen kare sayısını, kayıp oranını, `leaky=downstream` ve `leaky=upstream` için ortalama yaşı bul. Sonra `model(0.065, 3, 2)` ve `model(0.065, 3, 1)` ile doğrula. **Cevap:**  *μ* = 1/0,065 = 15,4 kare/s; işlenen ≈ 6/0,065 = 92. Kayıp 1 − 33,3/65 = 48,7%. Downstream: (3 − 0,5)·33,3 + 65 = 148,3 ms. Upstream: 4·65 − 16,7 = 243,3 ms. Model (bu betikle koşturuldu): işlenen 92, atılan 85, yaş p50 downstream 149 ms, upstream 243 ms. Kalan 3 kare kuyrukta: 180 = 92 + 85 + 3.
2. **PTS boşluğu.** Bir probe şu PTS değerlerini (ns) gördü: 0; 33 333 333; 66 666 666; 166 666 666; 200 000 000; 300 000 000; 333 333 333; 366 666 666. Kaynak 30 FPS, toplam 14 kare teklif etti (0-13). Boşlukları ve sondaki boşluğu bul; sayım denklemini yaz. **Cevap:**  Kare numaraları round(pts·30/10⁹): 0, 1, 2, 5, 6, 9, 10, 11. Boşluklar: 2→5 arası 2 kare (3, 4); 6→9 arası 2 kare (7, 8). Sonda 12 ve 13 yok: *g*ₛₒₙ = 14 − 1 − 11 = 2. Toplam 2 + 2 + 2 = 6 = 14 − 8. Denklem: `N − N_(alınan) = Σ g_j + g_son`.
3. **Hat tasarımı.** Jetson Orin'de iki RTSP H.264 kamera var; model 40 ms/kare, kameralar 25 FPS. Her akış için hat metnini yaz (komutlar, `queue` ve `appsink` ayarlarıyla) ve neden bu ayarları seçtiğini bir cümleyle açıkla. Hangi sayıyı ölçersin? **Cevap:**  Her akış için: `gst-launch-1.0 rtspsrc location=rtsp://K1/akis latency=200 ! rtph264depay ! h264parse ! nvv4l2decoder ! nvvidconv ! video/x-raw,format=BGRx ! videoconvert ! video/x-raw,format=BGR ! queue max-size-buffers=1 leaky=downstream ! appsink drop=true max-buffers=1 sync=false` (ikinci kamera için K2; iki ayrı hat ya da iki dal). Seçim: *T* = 40 ms, tek model iki akışı sırayla işlerse bir akış için *s* ≈ 80 ms ⇒ aşırı yük; kayıp 1 − 40/80 = 50% beklenir ve en taze kareyi tutmak gerekir. Atılan karenin sıkıştırılmış değil ham olduğu için kod çözücüden sonraya koyduk. Ölçülecek: gönderen/alınan sayısı ve sayım denklemi, PTS boşlukları, yaş p50/p95, atılan oranı. Bu cevap bir tasarım önerisidir; Jetson bu makinede yok ve komutlar çalıştırılmadı. Ders 0027'de Jetson ölçümü gelecek.

## Konu 3: DeepStream ile çok akışlı analitik

### Önce hatırla

Önceki derslerden üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 0024).** 1080p NV12 kare kaç bayttır ve `queue`'nun varsayılan 10 MiB sınırı kaç kareye denk gelir?

**Soru 2 (Ders 0024).** `appsink` neden ve ne zaman kare atar, atılan kareyi bir ped prob'u görür mü?

**Soru 3 (Ders 0014).** TensorRT motorunda optimizasyon profili neden `batch-size`'ı sınırlar?

### Neden gerekli

Ders 0023-0024'te tek akışı elle kurduk: kod çöz, renk dönüştür, kuyruğa koy, modele ver. Dört, sekiz, on altı kamerada üç şey aynı anda zorlaşır. Birincisi: her kare ana belleğe inip geri GPU'ya çıkarsa bellek yolu darboğaz olur. İkincisi: bir akış için batch 1 ile çalışan model GPU'yu boş bırakır; akışlar batch'te birleşmeli, ama birleşmeyi beklemek gecikme ekler. Üçüncüsü: sonucu kare kare tutmak, sınıf sayımına ve ileti kuyruğuna bağlamak ayrı bir veri modeli ister.

DeepStream bu üç işi tek çatı altında toplar: kod çözücü çıktısı **NVMM** belleğinde (cihaz belleği) kalır, `nvstreammux` akışları batch'e birleştirir, `nvinfer` batch'i TensorRT motorundan geçirir, sonuç **meta veri** olarak karelere eklenir. Yapı GStreamer'dır: Ders 0024'teki öğe, ped, yetenek, kuyruk bilgisi aynen geçerlidir.

DeepStream, GStreamer ve Jetson cihazı yok. Hat metinleri (`gst-launch-1.0`, `pyservicemaker`, `nvinfer` yapılandırması, `deepstream-app` yapılandırması, C++ özel çözümleyici) **bu makinede çalıştırılmadı ve derlenmedi**. Ölçülen kısım: NVDEC ile kod çözme (PyAV `h264_cuvid`), TensorRT 11.5 FP16 motoru, batch oluşturma, çözümleyici, meta veri ve sayım; hepsi Python'da, DeepStream'in yapısını izleyen bir modelde. Bu model DeepStream değildir: NVMM yoktur (kareler ana belleğe iner), C++ yoktur, `nvstreammux` kodu yoktur. DeepStream'in kendi FPS'i bu derste ölçülmedi; Ders 0026'nın işi.

### Sezgi

**DeepStream, GStreamer öğelerinin NVIDIA'ya özel bir kümesidir.** Hat tanıdık: kaynak → birleştirici → çıkarım → takip → çizim → alıcı. Fark, öğeler arasında akan tamponun ne olduğudur. Normal GStreamer'da tampon ana bellektedir; DeepStream'de tampon NVMM'dir (kod çözücünün cihaz belleğine yazdığı kare), öğelerin yetenek dizgisinde `memory:NVMM` özelliği olarak görünür (hatırlanarak; kendi kurulumunda `gst-inspect-1.0 nvstreammux` ile doğrula). Kare GPU'da kalır, `nvinfer` aynı bellekten okur.

![Dört nvurisrcbin, nvstreammux, nvinfer, nvtracker, tee ile iki dal: nvmultistreamtiler, nvdsosd, sink ve nvmsgconv, nvmsgbroker](gorsel/k3-sek-01.png)

*Şekil 1. Dört kaynaklı DeepStream hattı. `nvstreammux` dört akışı bir batch'te toplar; `nvinfer` batch'i motordan geçirir ve meta veri ekler; `tee` hattı görüntü dalına (mozaik, çizim) ve ileti dalına (`nvmsgconv`, `nvmsgbroker`) böler. Öğe adları DeepStream belgesindeki adlardır; `tee` ve dalların bağlanışı tasarım örneğidir, çalıştırılmadı.*

**Neden batch?** Bir GPU, tek kareyi işlerken boşta kalır: bu makinede TensorRT FP16 YOLO11n batch 1 için 5,81 ms, batch 4 için 5,74 ms sürdü (Ölçüm E). Dört kare tek batch'te gelince kare başına süre 1,44 ms'ye düşer. `nvstreammux` bu birleştirmeyi yapar; bedeli, bir akışın karesinin diğer akışları *beklemesidir*.

**Neden meta veri?** `nvinfer` görüntüyü değiştirmez; sonucu tamponun yanına bir nesne ağacı olarak ekler. Bu ağaç şöyledir (Şekil 2): bir batch, her akıştan bir kare; her karenin içinde nesneler; her nesnenin sınıfı, güveni, kutusu (ve takip varsa kimliği). Sayım, ileti, çizim bu ağacı gezer.

![NvDsBatchMeta, NvDsFrameMeta ve NvDsObjectMeta hiyerarşisi](gorsel/k3-sek-02.png)

*Şekil 2. Meta veri hiyerarşisi: batch → kare → nesne. Ders kodundaki `BatchMeta`, `KareMeta`, `NesneMeta` sınıfları bu ağacın küçük karşılığıdır; alan adları DeepStream'inkilerle birebir değildir (yalnız `class_id`, `confidence` ve kutu fikri aynıdır). pyservicemaker'da kök sınıfın `BatchMetadata` olduğu ve karelerin `frame_items` ile gezildiği belgede yazar; nesne alanlarının adı sayfada doğrulanmadı.*

**Interval (aralık).** Her batch'i motordan geçirmek şart değildir. `nvinfer`'in `interval` özelliği "atlanacak ardışık batch sayısı"dır (belge): 0 her batch'te çıkarım, 1 bir atla bir çıkar, 3 dört batch'te bir çıkarım demektir. Atlanan batch'lerde nesne meta verisi yoktur; aradaki boşluğu takip öğesi doldurur (Aşama 5, Ders 0028-0033). Bu dersin Ölçüm E'si, aralığın hattı ne kadar hızlandırdığını sayıyla gösterir.

**Birincil ve ikincil çıkarım.** `nvinfer` iki rolde çalışır. Birincil çıkarım (`process-mode=1`) bütün kareyi işler ve nesneleri bulur; bu dersin hattı budur. İkincil çıkarım (`process-mode=2`) birincilin bulduğu nesne kırpıntılarını ayrı bir motordan geçirir, örneğin araç bulunduktan sonra renk ya da tür sınıflandırması. İkincil `nvinfer` kendi yapılandırma dosyasında `gie-unique-id` ile kendini, `operate-on-gie-id` ile hangi birincilin nesnelerini işleyeceğini, `operate-on-class-ids` ile hangi sınıfları alacağını söyler; sonucu aynı nesnenin meta verisine ekler. Bu anahtar adları hatırlanarak yazıldı, bu makinede doğrulanmadı ve çalıştırılmadı; kendi sürümünde `gst-inspect-1.0 nvinfer` ile teyit et.

![Aralık 0, 1 ve 3 için ölçülen toplam kare hızı çubukları](gorsel/k3-sek-03.png)

*Şekil 3. Ölçüm E'nin toplam kare/s değerleri (aşağıdaki çıktıdan). Çubuk yüksekliği değerle orantılıdır; her çubuk 8 saniyelik tek koşudur ve GPU başka süreçlerle paylaşıldığı için ±%10 oynayabilir.*

### Matematik: adım adım

**Gösterim.** *S* akış sayısı, *f* kare hızı (FPS), *T* = 1/*f* kare aralığı. *b* bir karenin bayt boyutu; `t_(kopya)` onun ana bellekten GPU'ya kopya süresi. *B* `batch-size`, *τ* `batched-push-timeout` (belgede mikrosaniye; burada ms), *N* batch'e giren akış sayısı (*N* = *S* = 4). *k* `interval` değeri. `c_on, c_TRT, c_coz` bir batch için ön işlem, motor ve çözümleyici süreleri. *r* ağ ölçeği, *W*, *H* kaynak boyutu, *W*ₙ = 640 ağ girdisi. Kaynak: DeepStream SDK belgesi (`Gst-nvstreammux`, `Gst-nvinfer` sayfaları; adresler "Birincil kaynak" bölümünde); türetmeler bu dersin.

#### Matematik 1: NVMM'nin sildiği kopyalar

![Türetme kartı: Matematik 1: NVMM'nin sildiği kopyalar](gorsel/k3-tur-01.png)

*Türetme kartı: Matematik 1: NVMM'nin sildiği kopyalar (adımlar numaralı, sonuç kutusu en altta).*

#### Matematik 2: `nvstreammux` batch oluşumu

Belge: `batched-push-timeout`, "ilk buffer geldikten sonra, batch dolmasa da itmek için beklenecek süredir"; `batch-size` batch'teki en çok kare sayısıdır. Model: *N* akış, hepsi *f* FPS, fazları bağımsız. Bir batch'in ilk buffer'ı *t* = 0'da gelir. Diğer *N* − 1 akışın sonraki karesi *u*ᵢ ∼ *U*(0, *T*) anında gelir, *p* = min(*τ*/*T*, 1).

![Türetme kartı: Matematik 2: nvstreammux batch oluşumu](gorsel/k3-tur-02.png)

*Türetme kartı: Matematik 2: nvstreammux batch oluşumu (adımlar numaralı).*

*N* = 4, *T* = 33,33 ms için *τ* = 5, 10, 20, 33,3, 40 ms: beklenen boyut 1,45; 1,90; 2,80; 4,00; 4,00, kare başına bekleme 4,21; 7,49; 12,03; 12,50; 12,50 ms. Ölçüm D, her biri için 400 000 döngülük Monte Carlo ile aynı sayıları verir (tablo çıktıda). *Sonuç:* `τ < T` iken `batch-size=4` yazsan da GPU ortalama 1,45-2,8 karelik batch görür; *τ*'yı *T* kadar yapmak batch'i doldurur ve bekleme 12,5 ms'de doyar (*τ* > *T* daha fazla beklemez, çünkü sonraki kare gelir).

**Sınır.** Model ardışık batch'leri bağımsız sayar. Gerçek canlı kameralar aynı hızda ve sabit fazdadır; ilk batch'ten sonra fazlar kilitlenir ve bekleme farklı olur. Model yalnız büyüklük mertebesini ve *τ* seçiminin yönünü verir. Gerçek `nvstreammux` bu makinede çalışmadı.

#### Matematik 3: YOLO11 çıktısı ve özel çözümleyici

![Türetme kartı: Matematik 3: YOLO11 çıktısı ve özel çözümleyici](gorsel/k3-tur-03.png)

*Türetme kartı: Matematik 3: YOLO11 çıktısı ve özel çözümleyici (adımlar numaralı, sonuç kutusu en altta).*

#### Matematik 4: `interval` ve verim

![Türetme kartı: Matematik 4: interval ve verim](gorsel/k3-tur-04.png)

*Türetme kartı: Matematik 4: interval ve verim (adımlar numaralı).*

Bu makinede (Ölçüm E, H): k=0 için *t̄* = 22,8 + 1,5 = 24,3 ms → 164,3 kare/s; k=1 için satırın kendi aşama toplamı 24,8/2 + 1,5 = 13,9 ms → 286,8 (ölçülen 296,3); k=3 için 28,5/4 + 1,5 ≈ 8,7 ms → 461,3 (ölçülen 499,0, sapma %-8). *f* = 30 için `S_(encok)`: k=0'da ⌊164,3/30⌋ = 5; k=1'de ⌊296,3/30⌋ = 9; k=3'te 16.

**Sınır.** Bu sayılar dosya kaynaklı, Python iş parçacıklı bir modelindir ve GPU başka süreçlerle paylaşıldı (aşama süreleri satırlar arasında 22,8-28,5 ms oynadı). Gerçek DeepStream'de ön işlem GPU'da NVMM üzerinde, kuyruk ve meta C++'tadır; *t*ₑₖ çok daha küçük olur. 16 akış sayısı bu modelin tahminidir; 16 akış bu derste çalıştırılmadı.

#### Matematik 5: darboğaz nerede?

![Türetme kartı: Matematik 5: darboğaz nerede?](gorsel/k3-tur-05.png)

*Türetme kartı: Matematik 5: darboğaz nerede? (adımlar numaralı).*

### Elle örnek: dört çapa, bir batch

Bölüm A'nın sentetik tensörüyle çözümleyiciyi elle yürüt. Tensörde dört çapa var (indeks 100-103).

#### Adım 1: çapalar

- Çapa 100: `(c_x, c_y, w, h) = (320, 200, 100, 80)`, sınıf 0 (person), puan 0,80.
- Çapa 101: (330, 205, 100, 80), sınıf 0, puan 0,60.
- Çapa 102: (320, 200, 100, 80), sınıf 2 (car), puan 0,55.
- Çapa 103: (50, 50, 20, 20), sınıf 5, puan 0,20.

#### Adım 2: eşik

Eşik 0,25. Çapa 103'ün puanı 0,20 < 0,25: atılır. Kalan üç çapa.

#### Adım 3: köşe kutuları

- Çapa 100: *x*₁ = 320 − 50 = 270, *y*₁ = 200 − 40 = 160, *x*₂ = 370, *y*₂ = 240. A = (270, 160, 370, 240), alan 100·80 = 8000.
- Çapa 101: *x*₁ = 330 − 50 = 280, *y*₁ = 205 − 40 = 165, *x*₂ = 380, *y*₂ = 245. B = (280, 165, 380, 245), alan 8000.
- Çapa 102: A ile aynı kutu, sınıf car.

#### Adım 4: NMS

- A ve B kesişimi: genişlik 370 − 280 = 90, yükseklik 240 − 165 = 75; *I* = 6750. Birleşim: 8000 + 8000 − 6750 = 9250. IoU = 6750/9250 = 0,7297.
- 0,7297 > 0,7 ve sınıflar aynı: B (puan 0,60 < 0,80) elenir.
- Çapa 102 sınıf car: sınıflar farklı, NMS aynı sınıfta çalıştığı için A ile karşılaştırılmaz; kalır.

#### Adım 5: kaynak koordinatı ve sayım

- *r* = 1/3, ofset yok: person kutusu *x*₁/*r* = 810, *y*₁/*r* = 480, *w*/*r* = 300, *h*/*r* = 240. Çıktıda: `left 810 top 480 width 300 height 240` (car için aynı).
- Meta ağacı: bir `KareMeta` altında iki `NesneMeta`. Sınıf başına sayım: `{person: 1, car: 1}`.

#### Adım 6: batch oluşumu, *τ* = 10 ms

- *p* = 10/33,33 = 0,3. Beklenen boyut 1 + 3·0,3 = 1,9.
- Bekleme: 10[1 + 0,9 − 0,027 − 0,45]/1,9 = 10·1,423/1,9 = 7,49 ms. Ölçüm D'de formül 7,49, Monte Carlo 7,49.

#### Adım 7: interval = 1

- Satırın aşama toplamı 9,9 + 6,8 + 8,1 = 24,8 ms; 24,8/2 = 12,4; +1,5 = 13,9 ms.
- 4/0,0139 ≈ 288 kare/s (çıktıda 286,8: ms değerleri yuvarlı); ölçülen 296,3.

### Kod: ölçümler

Dosyalar: `asama-8/kod/0025_deepstream_hatti.py` ve CPU'da çalışan `asama-8/kod/0025_aralik_modeli.py`. Çalıştırma (cwd = `ml-yol-haritasi`), tek GPU süreci ve bellek kapısıyla:

```
asama-8\.venv-gpu\Scripts\python.exe araclar\gpu_calistir.py asama-8\.venv-gpu\Scripts\python.exe -X utf8 -u asama-8\kod\0025_deepstream_hatti.py > asama-8\kod\cikti\0025_cikti.txt
asama-8\.venv-gpu\Scripts\python.exe -X utf8 asama-8\kod\0025_aralik_modeli.py >> asama-8\kod\cikti\0025_cikti.txt
```

Ortam: PyAV 19.0.2 (`h264_cuvid`, yani NVDEC), PyTorch 2.15.0+cu132, TensorRT 11.5.0.63, Ultralytics 8.4, RTX 5070 Ti. Yok: DeepStream, GStreamer, Jetson. Veri: coco128'in ilk 100 görüntüsü (her biri 3 kare) 1080p H.264 videosu (300 kare); dört akış aynı dosyadan 2,5 s farklı başlangıçla okunur. Motor: `yolo11n.pt` → ONNX (FP16, dinamik batch) → TensorRT planı (profil 1-4). Toplam çalışma süresi 108 s (GPU kilidi bekleme süresi hariç); tepe torch GPU belleği 186 MB (TensorRT'nin kendi bellek havuzu bu sayıya dahil değildir, ölçülmedi). Tohum sabit. Betik `0023_rtsp_ffmpeg.py`'den `nv12_rgb_gpu` ve `cuda_sure`'yi içe aktarır.

#### Ölçümler

- **A:** özel çözümleyicinin elle örneği (yukarıdaki dört çapa).
- **B:** aynı TensorRT çıktısı üzerinde çözümleyici ile Ultralytics NMS'i; ayrıca Ultralytics `predict` ile nesne sayısı.
- **C:** kopya bütçesi (NVMM'nin sildiği kopyalar).
- **D:** batch oluşumu formülü ve Monte Carlo.
- **E:** dört akış, batch 1 ve 4, interval 0, 1, 3.
- **F:** tek akışta sınıf sayımı, meta hiyerarşisi, ileti yükü.
- **G:** yapılandırma tutarlılık denetimi ve hat metinleri (çalıştırılmadı).
- **H:** aralık modelinin düzeltilmiş hâli (CPU, Ölçüm E tablosundan).

#### Betik: `0025_deepstream_hatti.py`

```
"""Ders 0025: DeepStream ile çok akışlı analitik.

DeepStream, GStreamer, Jetson bu makinede YOK. Bu betik DeepStream'i çalıştırmaz. Yaptığı:
  1. 4 test videosu (coco128 görüntülerinden, 1080p H.264), yolo11n ONNX (FP16, dinamik batch) ve TensorRT motoru.
  2. Özel çözümleyici (custom parser) mantığı Python'da: YOLO11 çıktısı (84 x 8400) -> kutu; elle örnek;
     Ultralytics NMS'i ile aynı tensör üzerinde karşılaştırma.
  3. NVMM'nin tasarruf ettiği kopyaların bayt ve süre bütçesi (ölçülen H2D hızı).
  4. nvstreammux batch oluşumu: kapalı formül ile Monte Carlo karşılaştırması.
  5. Gerçek ölçüm: 4 akış (NVDEC kod çözme, iş parçacıkları) -> batch oluşturucu -> GPU ön işlem ->
     TensorRT -> çözümleyici -> meta veri hiyerarşisi (batch/kare/nesne) -> sınıf sayımı;
     batch 1 ve 4, nvinfer aralığı 0/1/3.
  6. Meta veriden ileti yükü (nvmsgconv benzeri JSON; şema DeepStream'inki DEĞİL).
  7. Yapılandırma dosyaları (nvinfer, deepstream-app) üretilir ve tutarlılık denetimi yapılır;
     gst-launch / pyservicemaker metinleri yazdırılır: BU MAKİNEDE ÇALIŞTIRILMADI.

Çalıştırma (cwd = ml-yol-haritasi):
  asama-8\\.venv-gpu\\Scripts\\python.exe araclar\\gpu_calistir.py asama-8\\.venv-gpu\\Scripts\\python.exe -X utf8 -u asama-8\\kod\\0025_deepstream_hatti.py > asama-8\\kod\\cikti\\0025_cikti.txt
Geçici dosyalar yalnız asama-8/kod/cikti/tmp0025/ altında.
"""
import collections
import configparser
import contextlib
import importlib
import io
import json
import math
import os
import queue
import statistics as st
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from fractions import Fraction

import numpy as np

os.environ.setdefault("YOLO_VERBOSE", "False")
KOK = Path(__file__).resolve().parent
sys.path.insert(0, str(KOK))
CIKTI = KOK / "cikti"
TMP = CIKTI / "tmp0025"
TMP.mkdir(parents=True, exist_ok=True)
COCO = KOK.parent.parent / "asama-5" / "veri" / "coco128" / "images"
YOLO_PT = KOK.parent.parent / "asama-5" / "agirlik" / "ultralytics" / "yolo11n.pt"

import av
import cv2
import psutil
import torch
import torch.nn.functional as F
import torchvision

torch.manual_seed(25)
np.random.seed(25)
m23 = importlib.import_module("0023_rtsp_ffmpeg")  # nv12_rgb_gpu, cuda_sure
nv12_rgb_gpu, cuda_sure = m23.nv12_rgb_gpu, m23.cuda_sure

H, W, FPS = 1080, 1920, 30
NET = 640
R = NET / W                      # ölçek 1/3
NH = round(H * R)                # 360
NS_KAYNAK = 4
EN_YUKSEK_BATCH = 4
EZ, ESIK_PUAN, ESIK_IOU = 0.0, 0.25, 0.7
VIDEO = TMP / "akis.mp4"
ONNX = TMP / "yolo11n.onnx"
PLAN = TMP / "yolo11n_fp16_b1-4.plan"


def sessiz(f, *a, **k):
    t = io.StringIO()
    with contextlib.redirect_stdout(t), contextlib.redirect_stderr(t):
        return f(*a, **k)


# ------------------------------------------------------------------ 1. hazırlık
def video_yaz(n_goruntu=100, tut=3):
    """coco128'den ilk n_goruntu görüntü, yüksekliği 1080'e sığacak şekilde, ortalanır; her biri `tut` kare."""
    if VIDEO.exists():
        return
    yollar = sorted(COCO.rglob("*.jpg"))[:n_goruntu]
    k = av.open(str(VIDEO), "w")
    s = k.add_stream("libx264", rate=FPS)
    s.width, s.height, s.pix_fmt = W, H, "yuv420p"
    s.options = {"crf": "23", "preset": "veryfast", "x264-params": "keyint=30:min-keyint=30:scenecut=0:bframes=0"}
    i = 0
    for y in yollar:
        im = cv2.cvtColor(cv2.imread(str(y)), cv2.COLOR_BGR2RGB)
        h, w = im.shape[:2]
        r = min(W / w, H / h)
        im = cv2.resize(im, (round(w * r), round(h * r)), interpolation=cv2.INTER_AREA)
        tuval = np.zeros((H, W, 3), np.uint8)
        y0, x0 = (H - im.shape[0]) // 2, (W - im.shape[1]) // 2
        tuval[y0:y0 + im.shape[0], x0:x0 + im.shape[1]] = im
        for _ in range(tut):
            fr = av.VideoFrame.from_ndarray(tuval, format="rgb24")
            fr.pts, fr.time_base = i, Fraction(1, FPS)
            for pk in s.encode(fr):
                k.mux(pk)
            i += 1
    for pk in s.encode():
        k.mux(pk)
    k.close()


def onnx_uret():
    if ONNX.exists():
        return
    import shutil
    from ultralytics import YOLO
    pt = TMP / "yolo11n.pt"
    shutil.copy(YOLO_PT, pt)
    sessiz(lambda: YOLO(str(pt)).export(format="onnx", half=True, dynamic=True, device=0, simplify=False,
                                         imgsz=NET, opset=17))


def motor_derle():
    import tensorrt as trt
    if PLAN.exists():
        return trt, 0.0, None
    L = trt.Logger(trt.Logger.WARNING)
    b = trt.Builder(L)
    net = b.create_network(0)
    pr = trt.OnnxParser(net, L)
    if not pr.parse_from_file(str(ONNX)):
        raise RuntimeError([pr.get_error(i).desc() for i in range(pr.num_errors)])
    cfg = b.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    ad = net.get_input(0).name
    p = b.create_optimization_profile()
    p.set_shape(ad, (1, 3, NET, NET), (EN_YUKSEK_BATCH, 3, NET, NET), (EN_YUKSEK_BATCH, 3, NET, NET))
    cfg.add_optimization_profile(p)
    t = time.perf_counter()
    plan = b.build_serialized_network(net, cfg)
    sure = time.perf_counter() - t
    PLAN.write_bytes(bytes(plan))
    return trt, sure, net.num_layers


class Motor:
    def __init__(self, trt):
        self.trt = trt
        self.rt = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        self.eng = self.rt.deserialize_cuda_engine(PLAN.read_bytes())
        self.ctx = self.eng.create_execution_context()
        self.girdi, self.cikti = self.eng.get_tensor_name(0), self.eng.get_tensor_name(1)
        self.tip = {trt.float32: torch.float32, trt.float16: torch.float16}[self.eng.get_tensor_dtype(self.girdi)]
        self.akis = torch.cuda.Stream()
        self.tamp = {}

    def hazirla(self, b):
        if b not in self.tamp:
            self.ctx.set_input_shape(self.girdi, (b, 3, NET, NET))
            cs = tuple(self.ctx.get_tensor_shape(self.cikti))
            x = torch.empty((b, 3, NET, NET), device="cuda", dtype=self.tip)
            y = torch.empty(cs, device="cuda", dtype=self.tip)
            self.tamp[b] = (x, y)
        x, y = self.tamp[b]
        self.ctx.set_input_shape(self.girdi, (b, 3, NET, NET))
        self.ctx.set_tensor_address(self.girdi, x.data_ptr())
        self.ctx.set_tensor_address(self.cikti, y.data_ptr())
        return x, y

    def cikarim(self, x_gpu):
        b = x_gpu.shape[0]
        x, y = self.hazirla(b)
        x.copy_(x_gpu)
        self.akis.wait_stream(torch.cuda.current_stream())
        assert self.ctx.execute_async_v3(self.akis.cuda_stream)
        self.akis.synchronize()
        return y


# ------------------------------------------------------------------ 2. meta veri ve özel çözümleyici
@dataclass
class NesneMeta:                 # NvDsObjectMeta'nın küçük karşılığı
    class_id: int
    label: str
    conf: float
    left: float
    top: float
    width: float
    height: float


@dataclass
class KareMeta:                  # NvDsFrameMeta
    source_id: int
    frame_num: int
    cikarim_yapildi: bool = True
    nesneler: list = field(default_factory=list)


@dataclass
class BatchMeta:                 # NvDsBatchMeta
    kareler: list = field(default_factory=list)


def cozumle(cikti, puan_esigi=ESIK_PUAN, iou_esigi=ESIK_IOU):
    """Özel çözümleyici: (84, 8400) -> ağ girdisi piksellerinde (x1,y1,x2,y2,conf,cls).
    Gerçek DeepStream'de bu iş bir C++ `NvDsInferParseYolo11` fonksiyonudur; NMS'i (cluster-mode=2) nvinfer yapar."""
    o = cikti.float().cpu()                       # (84, 8400)
    kutu, skor = o[:4], o[4:]
    conf, cls = skor.max(0)
    m = conf > puan_esigi
    cx, cy, w, h = kutu[:, m]
    xyxy = torch.stack((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2), 1)
    conf, cls = conf[m], cls[m]
    keep = torchvision.ops.batched_nms(xyxy, conf, cls, iou_esigi)
    return torch.cat((xyxy[keep], conf[keep, None], cls[keep, None].float()), 1)


def meta_yap(src, no, ag_kutulari, etiket):
    """Ağ piksellerinden kaynak (1920x1080) piksellerine: asimetrik dolgu (sağ/alt), ölçek R; ofset yok."""
    km = KareMeta(src, no)
    for x1, y1, x2, y2, c, k in ag_kutulari.tolist():
        km.nesneler.append(NesneMeta(int(k), etiket[int(k)], c, x1 / R, y1 / R, (x2 - x1) / R, (y2 - y1) / R))
    return km


def sinif_sayim(batch_meta):
    """batch -> kare -> nesne gezintisi: (kaynak, sınıf adı) başına sayım."""
    s = collections.Counter()
    for km in batch_meta.kareler:
        for n in km.nesneler:
            s[(km.source_id, n.label)] += 1
    return s


def iou(a, b):
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = iw * ih
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


# ------------------------------------------------------------------ GPU ön işlem (nvinfer: ölçek + asimetrik dolgu + 1/255)
def onisle(nv12_batch):
    """nv12_batch: (B,1620,1920) uint8 cuda -> (B,3,640,640) half; kaynak ölçeklenir (640x360), alt dolgu 114/255."""
    cikis = torch.full((nv12_batch.shape[0], 3, NET, NET), 114 / 255.0, device="cuda")
    for k in range(nv12_batch.shape[0]):
        rgb = nv12_rgb_gpu(nv12_batch[k], H, W) / 255.0
        cikis[k, :, :NH, :] = F.interpolate(rgb[None], size=(NH, NET), mode="bilinear", align_corners=False)[0]
    return cikis.half()


# ------------------------------------------------------------------ bölüm A: elle örnek
def bolumA(etiket):
    print("=== A. Özel çözümleyici: elle örnek ve ölçek geri dönüşümü ===")
    print(f"Çapa sayısı: {80 * 80} + {40 * 40} + {20 * 20} = {80 * 80 + 40 * 40 + 20 * 20}; çıktı (4+80) x 8400")
    print(f"Ölçek r = min(640/1920, 640/1080) = {R:.6f}; ölçeklenmiş boyut {round(W * R)} x {NH}; alt dolgu {NET - NH} piksel (asimetrik)")
    o = torch.zeros(84, 8400)
    # çapa 100: sınıf 0 (person) 0,80; çapa 101: ona çok yakın kutu, sınıf 0, 0,60 (NMS elenir);
    # çapa 102: aynı kutu, sınıf 2 (car) 0,55 (sınıf farklı: elenmez); çapa 103: puan 0,20 (eşik altı)
    for i, (cx, cy, w, h, k, p) in enumerate([(320, 200, 100, 80, 0, 0.80), (330, 205, 100, 80, 0, 0.60),
                                               (320, 200, 100, 80, 2, 0.55), (50, 50, 20, 20, 5, 0.20)]):
        o[:4, 100 + i] = torch.tensor([cx, cy, w, h], dtype=torch.float32)
        o[4 + k, 100 + i] = p
    a, b = (270, 160, 370, 240), (280, 165, 380, 245)
    print(f"A kutusu {a}, B kutusu {b}: kesişim {(370 - 280) * (240 - 165)} alan toplamı 16000 birleşim {16000 - (370 - 280) * (240 - 165)}; IoU = {iou(a, b):.4f}")
    s = cozumle(o)
    print(f"Çözümleyici çıktısı: {len(s)} kutu (4 çapadan: eşik altı 1, NMS ile elenen 1)")
    km = meta_yap(0, 0, s, etiket)
    for n in km.nesneler:
        print(f"  {n.label:7s} conf {n.conf:.2f}  ağ kutusu -> kaynak: left {n.left:.0f} top {n.top:.0f} width {n.width:.0f} height {n.height:.0f}")
    bm = BatchMeta([km])
    print("sinif_sayim:", {f"{k[1]}": v for k, v in sinif_sayim(bm).items()})


# ------------------------------------------------------------------ bölüm B: çözümleyici doğrulama
def kareler_oku(n, atla=0):
    c = av.open(str(VIDEO))
    out = []
    for i, fr in enumerate(c.decode(video=0)):
        if i < atla:
            continue
        out.append(fr.to_ndarray(format="nv12"))
        if len(out) >= n:
            break
    c.close()
    return out


def bolumB(motor, etiket, model_adlari):
    print("=== B. Çözümleyici doğrulaması (aynı TensorRT çıktısı üzerinde) ===")
    from ultralytics.utils.nms import non_max_suppression
    kar = kareler_oku(8, atla=12)
    topl, eslesen, maxfark = 0, 0, 0.0
    for yarim in (kar[:4], kar[4:]):
        y = motor.cikarim(onisle(torch.from_numpy(np.stack(yarim)).cuda()))
        ref = non_max_suppression(y.float(), conf_thres=ESIK_PUAN, iou_thres=ESIK_IOU, max_det=300)
        for i in range(y.shape[0]):
            s_ = cozumle(y[i])
            r = ref[i].float().cpu()
            topl += len(r)
            if len(s_) == len(r):
                s_ = s_[s_[:, 4].argsort(descending=True)]
                r = r[r[:, 4].argsort(descending=True)]
                eslesen += len(r)
                maxfark = max(maxfark, float((s_ - r).abs().max())) if len(r) else maxfark
    print(f"8 kare: Ultralytics NMS {topl} kutu; çözümleyici ile kare başına sayısı aynı olan karelerde eşleşen kutu {eslesen}; "
          f"en büyük mutlak fark {maxfark:.4f} (piksel/puan)")
    # ayrıca: tam Ultralytics tahmini (simetrik dolgu, kendi ön işlemi) ile nesne sayısı
    from ultralytics import YOLO
    mdl = YOLO(str(YOLO_PT))
    sa, sb = 0, 0
    for fr in kareler_oku(30, atla=0)[::3]:
        rgb = cv2.cvtColor(fr, cv2.COLOR_YUV2BGR_NV12)
        sa += len(sessiz(lambda: mdl.predict(rgb, imgsz=640, conf=ESIK_PUAN, iou=ESIK_IOU, verbose=False, device=0))[0].boxes)
        nvx = torch.from_numpy(fr[None]).cuda()
        sb += len(cozumle(motor.cikarim(onisle(nvx))[0]))
    print(f"10 kare: Ultralytics predict (kendi ön işlemi, simetrik dolgu, FP16 PyTorch) {sa} nesne; TensorRT + çözümleyici (asimetrik dolgu) {sb} nesne")


# ------------------------------------------------------------------ bölüm C: kopya bütçesi (NVMM)
def bolumC():
    print("=== C. NVMM ve GPU'da kalan kare: kopya bütçesi ===")
    b_nv12 = H * W * 3 // 2
    b_rgb8 = H * W * 3
    b_rgbf = H * W * 3 * 4
    b_ag = NET * NET * 3 * 2
    print(f"1080p kare: NV12 {b_nv12:,} B; RGB uint8 {b_rgb8:,} B; RGB float32 {b_rgbf:,} B; ağ girdisi FP16 640x640x3 {b_ag:,} B".replace(",", " "))
    x = torch.empty(b_nv12, dtype=torch.uint8)
    xp = x.pin_memory()
    g = torch.empty(b_nv12, dtype=torch.uint8, device="cuda")
    ms_p = cuda_sure(lambda: g.copy_(x), n=200)
    ms_pin = cuda_sure(lambda: g.copy_(xp, non_blocking=True), n=200)
    ms_d = cuda_sure(lambda: xp.copy_(g, non_blocking=True), n=200)
    print(f"NV12 kare ana bellek -> GPU: sayfalanabilir {ms_p:.3f} ms ({b_nv12 / ms_p / 1e6:.1f} GB/s); sabitlenmiş {ms_pin:.3f} ms ({b_nv12 / ms_pin / 1e6:.1f} GB/s); GPU -> ana bellek {ms_d:.3f} ms")
    for n in (4, 16):
        top = n * FPS
        print(f"{n:2d} akış x {FPS} FPS = {top} kare/s: NV12 kopyası {top * b_nv12 / 1e9:.2f} GB/s (sabitlenmiş: yük %{100 * top * ms_pin / 1000:.1f} kopya süresi); "
              f"ana bellekte RGB float32 yolu {top * b_rgbf / 1e9:.2f} GB/s")
    print("NVMM'de (DeepStream) kod çözücü çıktısı zaten GPU/cihaz belleğindedir: yukarıdaki H2D kopyası yoktur. Bu makinede NVMM çalıştırılmadı; yalnız kopya maliyeti ölçüldü.")


# ------------------------------------------------------------------ bölüm D: nvstreammux batch oluşumu
def bolumD():
    print("=== D. nvstreammux batch oluşumu: kapalı formül ve Monte Carlo ===")
    N, T = NS_KAYNAK, 1000.0 / FPS
    rng = np.random.default_rng(25)
    M = 400000
    print(f"N = {N} akış, T = {T:.2f} ms; ilk buffer t=0, diğer N-1 akışın sonraki karesi U(0,T); batch dolunca ya da τ dolunca itilir")
    print(f"{'τ ms':>6s} {'beklenen boyut (formül/MC)':>28s} {'kare başı bekleme ms (formül/MC)':>34s}")
    for tau in (5, 10, 20, T, 40):
        u = rng.uniform(0, T, (M, N - 1))
        dahil = u <= tau
        boyut = 1 + dahil.sum(1)
        itme = np.where(dahil.all(1), u.max(1), tau)
        bekle = (itme[:, None] - u) * dahil
        bekle_top = itme + bekle.sum(1)
        mc_bekle = bekle_top.sum() / boyut.sum()
        p = min(tau / T, 1.0)
        f_boyut = 1 + (N - 1) * p
        te = min(tau, T)
        f_bekle = te * (1 + (N - 1) * p - p ** (N - 1) - (N - 1) * p / 2) / f_boyut
        print(f"{tau:6.1f} {f_boyut:12.3f} / {boyut.mean():<12.3f} {f_bekle:14.2f} / {mc_bekle:<12.2f}")


# ------------------------------------------------------------------ bölüm E: çok akışlı hat
def akis_is(no, kuyruk, dur, sayac):
    c = av.open(str(VIDEO))
    s = c.streams.video[0]
    cc = av.codec.CodecContext.create("h264_cuvid", "r")
    cc.extradata = s.codec_context.extradata
    ofset = int(no * 2.5 / s.time_base)
    c.seek(ofset, stream=s)
    k = 0
    while not dur.is_set():
        for pk in c.demux(s):
            if dur.is_set():
                break
            if pk.size == 0:
                continue
            for fr in cc.decode(pk):
                a = fr.to_ndarray(format="nv12")
                kuyruk.put((no, k, time.perf_counter(), a))
                k += 1
        c.seek(0, stream=s)
    c.close()


def kod_cozme_tavani(sure=4.0, n_akis=NS_KAYNAK):
    kuyruk = queue.Queue(maxsize=64)
    dur = threading.Event()
    ths = [threading.Thread(target=akis_is, args=(i, kuyruk, dur, None), daemon=True) for i in range(n_akis)]
    for t in ths:
        t.start()
    t0, n = time.perf_counter(), 0
    while time.perf_counter() - t0 < sure:
        try:
            kuyruk.get(timeout=1)
            n += 1
        except queue.Empty:
            pass
    gecen = time.perf_counter() - t0
    dur.set()
    for t in ths:
        t.join(timeout=5)
    return n / gecen


def hat_kos(motor, etiket, batch, aralik, timeout_ms, sure=8.0, n_akis=NS_KAYNAK):
    kuyruk = queue.Queue(maxsize=16)
    dur = threading.Event()
    ths = [threading.Thread(target=akis_is, args=(i, kuyruk, dur, None), daemon=True) for i in range(n_akis)]
    # ısınma
    xw = torch.zeros(batch, 3, NET, NET, device="cuda", dtype=motor.tip)
    for _ in range(5):
        motor.cikarim(xw)
    torch.cuda.reset_peak_memory_stats()
    for t in ths:
        t.start()
    t0 = time.perf_counter()
    sayi = [0] * n_akis
    gecik, boy, ms_on, ms_trt, ms_par = [], [], [], [], []
    nbatch, ninf, nesne = 0, 0, collections.Counter()
    ilk_meta = None
    while time.perf_counter() - t0 < sure:
        try:
            parti = [kuyruk.get(timeout=1)]
        except queue.Empty:
            continue
        son = time.perf_counter() + timeout_ms / 1000
        while len(parti) < batch:
            kalan = son - time.perf_counter()
            if kalan <= 0:
                break
            try:
                parti.append(kuyruk.get(timeout=kalan))
            except queue.Empty:
                break
        boy.append(len(parti))
        cikarim_var = (nbatch % (aralik + 1)) == 0
        nbatch += 1
        bm = BatchMeta()
        if cikarim_var:
            ninf += 1
            a = time.perf_counter()
            nv = torch.from_numpy(np.stack([p[3] for p in parti])).cuda(non_blocking=True)
            x = onisle(nv)
            torch.cuda.synchronize()
            b = time.perf_counter()
            y = motor.cikarim(x)
            c = time.perf_counter()
            for j, p in enumerate(parti):
                bm.kareler.append(meta_yap(p[0], p[1], cozumle(y[j]), etiket))
            d = time.perf_counter()
            ms_on.append((b - a) * 1000)
            ms_trt.append((c - b) * 1000)
            ms_par.append((d - c) * 1000)
            nesne.update(sinif_sayim(bm))
            if ilk_meta is None:
                ilk_meta = bm
        else:
            for p in parti:
                bm.kareler.append(KareMeta(p[0], p[1], cikarim_yapildi=False))
        tt = time.perf_counter()
        for p in parti:
            sayi[p[0]] += 1
            gecik.append((tt - p[2]) * 1000)
    gecen = time.perf_counter() - t0
    dur.set()
    for t in ths:
        t.join(timeout=5)
    while not kuyruk.empty():
        kuyruk.get_nowait()
    top = sum(sayi)
    return dict(toplam=top / gecen, akis=[s / gecen for s in sayi], p50=np.percentile(gecik, 50),
                p95=np.percentile(gecik, 95), boy=float(np.mean(boy)), inf_orani=ninf / nbatch,
                ms_on=st.mean(ms_on), ms_trt=st.mean(ms_trt), ms_par=st.mean(ms_par),
                mb=torch.cuda.max_memory_allocated() / 2 ** 20, ilk_meta=ilk_meta,
                nesne_kare=sum(nesne.values()) / max(1, (top * ninf / nbatch)))


def bolumE(motor, etiket):
    print("=== E. Dört akış -> batch oluşturucu -> ön işlem -> TensorRT -> çözümleyici -> meta veri ===")
    print("Kaynak: yerel dosya (canlı değil), 4 NVDEC (h264_cuvid) iş parçacığı, akış başına 2,5 s farklı başlangıç. DeepStream çalıştırılmadı.")
    # TensorRT tek başına
    for b in (1, 4):
        x = torch.zeros(b, 3, NET, NET, device="cuda", dtype=motor.tip)
        xx, yy = motor.hazirla(b)

        def kos():
            motor.ctx.execute_async_v3(motor.akis.cuda_stream)
        for _ in range(20):
            kos()
        motor.akis.synchronize()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record(motor.akis)
        for _ in range(200):
            kos()
        e1.record(motor.akis)
        motor.akis.synchronize()
        ms = e0.elapsed_time(e1) / 200
        print(f"yalnız TensorRT FP16 motoru, batch {b}: {ms:.3f} ms/batch ({1000 * b / ms:.0f} kare/s)")
    tavan = kod_cozme_tavani()
    print(f"yalnız kod çözme (4 NVDEC iş parçacığı, NV12 -> ana bellek): {tavan:.1f} kare/s toplam")
    print(f"{'batch':>5s} {'aralık':>6s} {'toplam FPS':>10s} {'akış başına FPS':>24s} {'gecikme p50/p95':>16s} {'ort.batch':>9s} {'çıkarım oranı':>13s} {'ön/TRT/çözüm ms':>17s} {'tepe MB':>8s}")
    sonuc = {}
    for batch, aralik in [(1, 0), (4, 0), (4, 1), (4, 3)]:
        r = hat_kos(motor, etiket, batch, aralik, timeout_ms=40)
        sonuc[(batch, aralik)] = r
        print(f"{batch:5d} {aralik:6d} {r['toplam']:10.1f} {' '.join(f'{a:5.1f}' for a in r['akis']):>24s} "
              f"{r['p50']:7.0f}/{r['p95']:<7.0f} {r['boy']:9.2f} {r['inf_orani']:13.2f} "
              f"{r['ms_on']:5.1f}/{r['ms_trt']:4.1f}/{r['ms_par']:4.1f} {r['mb']:8.0f}")
    print("Not: akış başına FPS dosya kaynağında kod çözme/ön işlem hızını gösterir, kamera hızını (30) değil.")
    # aralık modeli
    r0 = sonuc[(4, 0)]
    print("Aralık modeli: t_batch = t_ön + (t_TRT + t_çözüm)/(k+1); tahmin FPS = ort.batch / t_batch (kod çözme tavanı ve kuyruk beklemesi yok sayılır)")
    for k in (0, 1, 3):
        tb = r0["ms_on"] + (r0["ms_trt"] + r0["ms_par"]) / (k + 1)
        tah = 1000 * r0["boy"] / tb
        o = sonuc[(4, k)]["toplam"]
        print(f"  k = {k}: t_batch {tb:5.1f} ms -> tahmin {tah:6.1f} kare/s; ölçülen {o:6.1f} kare/s; kod çözme tavanı {tavan:.1f}")
    return sonuc


# ------------------------------------------------------------------ bölüm F: sınıf sayımı (tek akış)
def bolumF(motor, etiket):
    print("=== F. Tek akış: nesne meta verisinden sınıf başına sayım ===")
    c = av.open(str(VIDEO))
    sayim = collections.Counter()
    kare_nesne, parti, no, nk = [], [], 0, 0
    ilk = None
    for fr in c.decode(video=0):
        parti.append((no, fr.to_ndarray(format="nv12")))
        no += 1
        if len(parti) == 4:
            nv = torch.from_numpy(np.stack([p[1] for p in parti])).cuda()
            y = motor.cikarim(onisle(nv))
            bm = BatchMeta([meta_yap(0, p[0], cozumle(y[j]), etiket) for j, p in enumerate(parti)])
            sayim.update(sinif_sayim(bm))
            kare_nesne += [len(k.nesneler) for k in bm.kareler]
            if ilk is None:
                ilk = bm
            parti = []
    c.close()
    toplam = sum(sayim.values())
    print(f"{no} kare okundu, {len(kare_nesne)} kare işlendi (batch 4), toplam {toplam} nesne; kare başına ort. {np.mean(kare_nesne):.2f}, en çok {max(kare_nesne)}")
    print("en sık 6 sınıf: " + ", ".join(f"{k[1]} {v}" for k, v in sayim.most_common(6)))
    km = ilk.kareler[0]
    print(f"Meta hiyerarşisi (batch 0, kare 0): BatchMeta -> {len(ilk.kareler)} KareMeta -> kare 0: {len(km.nesneler)} NesneMeta")
    for n in km.nesneler[:3]:
        print(f"    {n.label} conf {n.conf:.2f} left {n.left:.0f} top {n.top:.0f} width {n.width:.0f} height {n.height:.0f}")
    # ileti yükü (nvmsgconv benzeri, şema DeepStream'in değil)
    yuk = json.dumps({"sensorId": "akis-0", "frame": km.frame_num,
                      "objects": [{"class": n.label, "conf": round(n.conf, 2),
                                   "bbox": [round(n.left), round(n.top), round(n.width), round(n.height)]} for n in km.nesneler]},
                     separators=(",", ":"))
    ozet = json.dumps({"sensorId": "akis-0", "frame": km.frame_num,
                       "counts": dict(collections.Counter(n.label for n in km.nesneler))}, separators=(",", ":"))
    print(f"İleti yükü, kare 0: tam nesne listesi {len(yuk.encode())} B; yalnız sınıf sayımı {len(ozet.encode())} B; örnek: {ozet[:110]}")
    print(f"4 akış x 30 FPS: tam liste {len(yuk.encode()) * 120 / 1e3:.1f} kB/s, yalnız sayım {len(ozet.encode()) * 120 / 1e3:.1f} kB/s (bu kareye göre)")
    return sayim


# ------------------------------------------------------------------ bölüm G: yapılandırma dosyaları
NVINFER_CFG = """[property]
gpu-id=0
net-scale-factor=0.0039215686274509803
model-color-format=0
onnx-file=yolo11n.onnx
model-engine-file=yolo11n.onnx_b4_gpu0_fp16.engine
labelfile-path=labels.txt
batch-size=4
network-mode=2
num-detected-classes=80
interval=0
gie-unique-id=1
process-mode=1
network-type=0
cluster-mode=2
maintain-aspect-ratio=1
symmetric-padding=0
parse-bbox-func-name=NvDsInferParseYolo11
custom-lib-path=./libnvdsinfer_yolo11.so

[class-attrs-all]
pre-cluster-threshold=0.25
nms-iou-threshold=0.7
topk=300
"""

APP_CFG = """[application]
enable-perf-measurement=1
perf-measurement-interval-sec=5

[source0]
enable=1
type=4
uri=rtsp://KAMERA/akis
num-sources=1
latency=200

[streammux]
gpu-id=0
batch-size=1
batched-push-timeout=40000
width=1920
height=1080
live-source=1

[primary-gie]
enable=1
gie-unique-id=1
config-file=config_infer_yolo11n.txt

[tracker]
enable=0

[osd]
enable=1
border-width=2
text-size=14

[tiled-display]
enable=0

[sink0]
enable=1
type=1
sync=0

[message-converter]
enable=1
msg-conv-payload-type=1
msg-conv-config=msgconv_config.txt

[message-consumer0]
enable=0
"""

GST_LAUNCH = ('gst-launch-1.0 nvstreammux name=mux batch-size=4 width=1920 height=1080 batched-push-timeout=40000 live-source=1 '
              '! nvinfer config-file-path=config_infer_yolo11n.txt batch-size=4 interval=0 '
              '! nvmultistreamtiler rows=2 columns=2 width=1280 height=720 ! nvvideoconvert ! nvdsosd ! nveglglessink sync=0 '
              'nvurisrcbin uri=rtsp://K1/akis ! mux.sink_0 nvurisrcbin uri=rtsp://K2/akis ! mux.sink_1 '
              'nvurisrcbin uri=rtsp://K3/akis ! mux.sink_2 nvurisrcbin uri=rtsp://K4/akis ! mux.sink_3')

PSM = '''from pyservicemaker import Pipeline, Probe, BufferOperator
import sys

class KareSayaci(BufferOperator):
    def __init__(self):
        super().__init__()
        self.kare = 0
    def handle_buffer(self, buffer):
        self.kare += 1
        return True            # batch'i geçir (yalnız doğrulanmış çağrı kalıbı: handle_buffer)

hat = Pipeline("dort-akis")
for i, uri in enumerate(sys.argv[1:5]):
    hat.add("nvurisrcbin", f"src{i}", {"uri": uri})
hat.add("nvstreammux", "mux", {"batch-size": 4, "width": 1920, "height": 1080, "batched-push-timeout": 40000})
hat.add("nvinferbin", "infer", {"config-file-path": "config_infer_yolo11n.txt"})
hat.add("nvosdbin", "osd").add("fakesink", "sink", {"sync": 0})
for i in range(4):
    hat.link((f"src{i}", "mux"), ("", "sink_%u"))
hat.link("mux", "infer", "osd", "sink")
hat.attach("infer", Probe("sayac", KareSayaci()))
hat.start().wait()'''

CPP = '''extern "C" bool NvDsInferParseYolo11(
    std::vector<NvDsInferLayerInfo> const &layers, NvDsInferNetworkInfo const &net,
    NvDsInferParseDetectionParams const &params, std::vector<NvDsInferParseObjectInfo> &objs)
{
    const float *o = (const float *)layers[0].buffer;      // (84, 8400), kanal öncelikli
    const int N = 8400, NC = 80;
    for (int i = 0; i < N; ++i) {
        int cls = 0; float p = o[4 * N + i];
        for (int c = 1; c < NC; ++c) { float q = o[(4 + c) * N + i]; if (q > p) { p = q; cls = c; } }
        if (p < 0.25f) continue;
        float cx = o[i], cy = o[N + i], w = o[2 * N + i], h = o[3 * N + i];
        NvDsInferParseObjectInfo b;
        b.classId = cls; b.detectionConfidence = p;
        b.left = cx - w / 2; b.top = cy - h / 2; b.width = w; b.height = h;
        objs.push_back(b);
    }
    return true;
}
CHECK_CUSTOM_PARSE_FUNC_PROTOTYPE(NvDsInferParseYolo11);'''


def bolumG(motor, etiket):
    print("=== G. Yapılandırma dosyaları: tutarlılık denetimi ve metinler (DeepStream bu makinede ÇALIŞTIRILMADI) ===")
    (TMP / "config_infer_yolo11n.txt").write_text(NVINFER_CFG)
    (TMP / "deepstream_app_config.txt").write_text(APP_CFG)
    ci = configparser.ConfigParser(strict=False)
    ci.read_string(NVINFER_CFG)
    ca = configparser.ConfigParser(strict=False)
    ca.read_string(APP_CFG)
    p = ci["property"]
    eng = motor.eng
    prof_max = tuple(eng.get_tensor_profile_shape(motor.girdi, 0)[2])
    ok = []
    ok.append(("nvinfer batch-size <= motor profil üst sınırı", int(p["batch-size"]) <= prof_max[0], f"{p['batch-size']} <= {prof_max[0]}"))
    ok.append(("sınıf sayısı = çıktı kanalı - 4", int(p["num-detected-classes"]) == len(etiket), f"{p['num-detected-classes']} = {len(etiket)}"))
    ok.append(("dolgu: maintain-aspect-ratio=1, symmetric-padding=0 (ön işlemle aynı)", p["maintain-aspect-ratio"] == "1" and p["symmetric-padding"] == "0", "asimetrik (sağ/alt)"))
    ok.append(("network-mode=2 (FP16) ve motor girdisi FP16", p["network-mode"] == "2" and motor.tip == torch.float16, str(motor.tip)))
    ok.append(("çözümleyici eşiği = pre-cluster-threshold", float(ci["class-attrs-all"]["pre-cluster-threshold"]) == ESIK_PUAN, "0,25"))
    ok.append(("NMS IoU eşiği = çözümleyici denetimindeki", float(ci["class-attrs-all"]["nms-iou-threshold"]) == ESIK_IOU, "0,7"))
    ok.append(("streammux timeout 40000 µs = 40 ms (ölçümdeki)", int(ca["streammux"]["batched-push-timeout"]) == 40000, "40000 µs"))
    for ad, d, ek in ok:
        print(f"  [{'TAMAM' if d else 'HATA '}] {ad}: {ek}")
    print("--- config_infer_yolo11n.txt (bu makinede çalıştırılmadı) ---")
    print(NVINFER_CFG.rstrip())
    print("--- deepstream_app_config.txt (bu makinede çalıştırılmadı; batch-size=1: tek akış. Dört akışta batch-size=4 ve [source0] num-sources) ---")
    print(APP_CFG.rstrip())
    print("--- gst-launch-1.0 (bu makinede çalıştırılmadı) ---")
    print(GST_LAUNCH)
    print("--- pyservicemaker (bu makinede çalıştırılmadı) ---")
    print(PSM)
    print("--- özel çözümleyici, C++ (derlenmedi, çalıştırılmadı) ---")
    print(CPP)


def main():
    t0 = time.perf_counter()
    print(f"torch {torch.__version__}, PyAV {av.__version__}, GPU {torch.cuda.get_device_name(0)}")
    video_yaz()
    onnx_uret()
    trt, derle_sn, kat = motor_derle()
    print(f"TensorRT {trt.__version__}; video {VIDEO.stat().st_size / 1e6:.1f} MB (300 kare, 1080p, H.264); ONNX {ONNX.stat().st_size / 1e6:.1f} MB; "
          f"plan {PLAN.stat().st_size / 1e6:.1f} MB" + (f"; derleme {derle_sn:.0f} s, {kat} katman" if kat else "; plan önbellekten"))
    from ultralytics import YOLO
    adlar = YOLO(str(YOLO_PT)).names
    etiket = [adlar[i] for i in range(len(adlar))]
    motor = Motor(trt)
    eng = motor.eng
    print(f"Motor: girdi {motor.girdi} {tuple(eng.get_tensor_shape(motor.girdi))}, çıktı {motor.cikti} {tuple(eng.get_tensor_shape(motor.cikti))}, "
          f"tür {motor.tip}, profil (min/opt/max) {[tuple(s) for s in eng.get_tensor_profile_shape(motor.girdi, 0)]}")
    import traceback
    for ad, f, a in [("A", bolumA, (etiket,)), ("B", bolumB, (motor, etiket, adlar)), ("C", bolumC, ()), ("D", bolumD, ()),
                     ("E", bolumE, (motor, etiket)), ("F", bolumF, (motor, etiket)), ("G", bolumG, (motor, etiket))]:
        try:
            f(*a)
        except Exception:
            print(f"!!! bölüm {ad} hata verdi:\n" + traceback.format_exc())
    print(f"[toplam {time.perf_counter() - t0:.0f} sn; tepe GPU belleği (torch) {torch.cuda.max_memory_allocated() / 2 ** 20:.0f} MB]")


if __name__ == "__main__":
    main()
```

#### Betik: `0025_aralik_modeli.py`

```
"""Ders 0025 (ek, yalnız CPU): nvinfer aralığı modelinin düzeltilmiş hâli.
0025_cikti.txt'teki Ölçüm E tablosunu okur; atlanan batch'te ön işlem de çalışmaz, bu yüzden
t_batch = (t_ön + t_TRT + t_çözüm)/(k+1) + t_ek. t_ek, k=0 satırından bulunur (ölçülen batch süresi - aşama toplamı).
Çalıştırma: python kod/0025_aralik_modeli.py >> kod/cikti/0025_cikti.txt
"""
import re
from pathlib import Path

metin = (Path(__file__).resolve().parent / "cikti" / "0025_cikti.txt").read_text(encoding="utf8")
satir = re.compile(r"^\s+(\d+)\s+(\d+)\s+([\d.]+)\s+.*?\s([\d.]+)\s+[\d.]+\s+([\d.]+)/\s*([\d.]+)/\s*([\d.]+)\s+\d+\s*$", re.M)
sat = {}
for m in satir.finditer(metin):
    b, k, fps, boy, on, trt, par = int(m[1]), int(m[2]), float(m[3]), float(m[4]), float(m[5]), float(m[6]), float(m[7])
    sat[(b, k)] = (fps, boy, on, trt, par)
fps0, boy, on, trt, par = sat[(4, 0)]
t_olc = 1000 * boy / fps0
t_ek = t_olc - (on + trt + par)
print("=== H. Aralık modeli, düzeltilmiş (yalnız CPU; Ölçüm E tablosundan) ===")
print(f"k=0: ölçülen batch süresi {t_olc:.1f} ms; aşamalar {on:.1f} + {trt:.1f} + {par:.1f} = {on + trt + par:.1f} ms; t_ek = {t_ek:.1f} ms (kuyruk, yığınlama, meta)")
print("Model: t_batch = (t_ön + t_TRT + t_çözüm)/(k+1) + t_ek; tahmin FPS = ort.batch / t_batch")
for k in (0, 1, 3):
    tb = (on + trt + par) / (k + 1) + t_ek
    tah = 1000 * boy / tb
    o = sat[(4, k)][0]
    print(f"  k = {k}: t_batch {tb:5.1f} ms -> tahmin {tah:6.1f} kare/s; ölçülen {o:6.1f} kare/s; sapma %{100 * (tah - o) / o:+.0f}")
print("Aynı model, her satırın kendi aşama ölçümleriyle (GPU başka süreçlerle paylaşıldığı için aşama süreleri satırlar arasında değişir):")
for k in (0, 1, 3):
    fps, boy_k, on_k, trt_k, par_k = sat[(4, k)]
    tb = (on_k + trt_k + par_k) / (k + 1) + t_ek
    tah = 1000 * boy_k / tb
    print(f"  k = {k}: aşama toplamı {on_k + trt_k + par_k:5.1f} ms -> t_batch {tb:5.1f} ms -> tahmin {tah:6.1f} kare/s; ölçülen {fps:6.1f} kare/s; sapma %{100 * (tah - fps) / fps:+.0f}")
```

#### Çıktı

```
torch 2.15.0+cu132, PyAV 19.0.2, GPU NVIDIA GeForce RTX 5070 Ti
TensorRT 11.5.0.63; video 10.3 MB (300 kare, 1080p, H.264); ONNX 5.3 MB; plan 7.4 MB; plan önbellekten
Motor: girdi images (-1, 3, 640, 640), çıktı output0 (-1, 84, 8400), tür torch.float16, profil (min/opt/max) [(1, 3, 640, 640), (4, 3, 640, 640), (4, 3, 640, 640)]
=== A. Özel çözümleyici: elle örnek ve ölçek geri dönüşümü ===
Çapa sayısı: 6400 + 1600 + 400 = 8400; çıktı (4+80) x 8400
Ölçek r = min(640/1920, 640/1080) = 0.333333; ölçeklenmiş boyut 640 x 360; alt dolgu 280 piksel (asimetrik)
A kutusu (270, 160, 370, 240), B kutusu (280, 165, 380, 245): kesişim 6750 alan toplamı 16000 birleşim 9250; IoU = 0.7297
Çözümleyici çıktısı: 2 kutu (4 çapadan: eşik altı 1, NMS ile elenen 1)
  person  conf 0.80  ağ kutusu -> kaynak: left 810 top 480 width 300 height 240
  car     conf 0.55  ağ kutusu -> kaynak: left 810 top 480 width 300 height 240
sinif_sayim: {'person': 1, 'car': 1}
=== B. Çözümleyici doğrulaması (aynı TensorRT çıktısı üzerinde) ===
8 kare: Ultralytics NMS 25 kutu; çözümleyici ile kare başına sayısı aynı olan karelerde eşleşen kutu 25; en büyük mutlak fark 0.0000 (piksel/puan)
10 kare: Ultralytics predict (kendi ön işlemi, simetrik dolgu, FP16 PyTorch) 27 nesne; TensorRT + çözümleyici (asimetrik dolgu) 30 nesne
=== C. NVMM ve GPU'da kalan kare: kopya bütçesi ===
1080p kare: NV12 3 110 400 B; RGB uint8 6 220 800 B; RGB float32 24 883 200 B; ağ girdisi FP16 640x640x3 2 457 600 B
NV12 kare ana bellek -> GPU: sayfalanabilir 0.290 ms (10.7 GB/s); sabitlenmiş 0.089 ms (35.1 GB/s); GPU -> ana bellek 0.070 ms
 4 akış x 30 FPS = 120 kare/s: NV12 kopyası 0.37 GB/s (sabitlenmiş: yük %1.1 kopya süresi); ana bellekte RGB float32 yolu 2.99 GB/s
16 akış x 30 FPS = 480 kare/s: NV12 kopyası 1.49 GB/s (sabitlenmiş: yük %4.2 kopya süresi); ana bellekte RGB float32 yolu 11.94 GB/s
NVMM'de (DeepStream) kod çözücü çıktısı zaten GPU/cihaz belleğindedir: yukarıdaki H2D kopyası yoktur. Bu makinede NVMM çalıştırılmadı; yalnız kopya maliyeti ölçüldü.
=== D. nvstreammux batch oluşumu: kapalı formül ve Monte Carlo ===
N = 4 akış, T = 33.33 ms; ilk buffer t=0, diğer N-1 akışın sonraki karesi U(0,T); batch dolunca ya da τ dolunca itilir
  τ ms   beklenen boyut (formül/MC)   kare başı bekleme ms (formül/MC)
   5.0        1.450 / 1.451                  4.21 / 4.21        
  10.0        1.900 / 1.900                  7.49 / 7.49        
  20.0        2.800 / 2.801                 12.03 / 12.03       
  33.3        4.000 / 4.000                 12.50 / 12.51       
  40.0        4.000 / 4.000                 12.50 / 12.51       
=== E. Dört akış -> batch oluşturucu -> ön işlem -> TensorRT -> çözümleyici -> meta veri ===
Kaynak: yerel dosya (canlı değil), 4 NVDEC (h264_cuvid) iş parçacığı, akış başına 2,5 s farklı başlangıç. DeepStream çalıştırılmadı.
yalnız TensorRT FP16 motoru, batch 1: 5.814 ms/batch (172 kare/s)
yalnız TensorRT FP16 motoru, batch 4: 5.742 ms/batch (697 kare/s)
yalnız kod çözme (4 NVDEC iş parçacığı, NV12 -> ana bellek): 1020.7 kare/s toplam
batch aralık toplam FPS          akış başına FPS  gecikme p50/p95 ort.batch çıkarım oranı   ön/TRT/çözüm ms  tepe MB
    1      0       84.7   21.4  20.6  21.4  21.4     233/285          1.00          1.00   2.6/ 6.3/ 2.2      135
    4      0      164.3   41.3  40.4  41.3  41.2     131/171          4.00          1.00   8.4/ 6.7/ 7.7      186
    4      1      296.3   74.3  73.4  74.2  74.3      69/96           4.00          0.50   9.9/ 6.8/ 8.1      186
    4      3      499.0  125.4 125.0 124.6 124.0      36/58           4.00          0.25  11.8/ 7.9/ 8.8      186
Not: akış başına FPS dosya kaynağında kod çözme/ön işlem hızını gösterir, kamera hızını (30) değil.
Aralık modeli: t_batch = t_ön + (t_TRT + t_çözüm)/(k+1); tahmin FPS = ort.batch / t_batch (kod çözme tavanı ve kuyruk beklemesi yok sayılır)
  k = 0: t_batch  22.7 ms -> tahmin  176.3 kare/s; ölçülen  164.3 kare/s; kod çözme tavanı 1020.7
  k = 1: t_batch  15.5 ms -> tahmin  257.6 kare/s; ölçülen  296.3 kare/s; kod çözme tavanı 1020.7
  k = 3: t_batch  11.9 ms -> tahmin  335.0 kare/s; ölçülen  499.0 kare/s; kod çözme tavanı 1020.7
=== F. Tek akış: nesne meta verisinden sınıf başına sayım ===
300 kare okundu, 300 kare işlendi (batch 4), toplam 1430 nesne; kare başına ort. 4.77, en çok 23
en sık 6 sınıf: person 482, bowl 75, donut 60, bird 56, knife 33, dining table 33
Meta hiyerarşisi (batch 0, kare 0): BatchMeta -> 4 KareMeta -> kare 0: 6 NesneMeta
    bowl conf 0.92 left 934 top 0 width 720 height 529
    bowl conf 0.85 left 243 top 424 width 1404 height 646
    broccoli conf 0.84 left 819 top 522 width 693 height 548
İleti yükü, kare 0: tam nesne listesi 373 B; yalnız sınıf sayımı 64 B; örnek: {"sensorId":"akis-0","frame":0,"counts":{"bowl":4,"broccoli":2}}
4 akış x 30 FPS: tam liste 44.8 kB/s, yalnız sayım 7.7 kB/s (bu kareye göre)
=== G. Yapılandırma dosyaları: tutarlılık denetimi ve metinler (DeepStream bu makinede ÇALIŞTIRILMADI) ===
  [TAMAM] nvinfer batch-size <= motor profil üst sınırı: 4 <= 4
  [TAMAM] sınıf sayısı = çıktı kanalı - 4: 80 = 80
  [TAMAM] dolgu: maintain-aspect-ratio=1, symmetric-padding=0 (ön işlemle aynı): asimetrik (sağ/alt)
  [TAMAM] network-mode=2 (FP16) ve motor girdisi FP16: torch.float16
  [TAMAM] çözümleyici eşiği = pre-cluster-threshold: 0,25
  [TAMAM] NMS IoU eşiği = çözümleyici denetimindeki: 0,7
  [TAMAM] streammux timeout 40000 µs = 40 ms (ölçümdeki): 40000 µs
--- config_infer_yolo11n.txt (bu makinede çalıştırılmadı) ---
[property]
gpu-id=0
net-scale-factor=0.0039215686274509803
model-color-format=0
onnx-file=yolo11n.onnx
model-engine-file=yolo11n.onnx_b4_gpu0_fp16.engine
labelfile-path=labels.txt
batch-size=4
network-mode=2
num-detected-classes=80
interval=0
gie-unique-id=1
process-mode=1
network-type=0
cluster-mode=2
maintain-aspect-ratio=1
symmetric-padding=0
parse-bbox-func-name=NvDsInferParseYolo11
custom-lib-path=./libnvdsinfer_yolo11.so

[class-attrs-all]
pre-cluster-threshold=0.25
nms-iou-threshold=0.7
topk=300
--- deepstream_app_config.txt (bu makinede çalıştırılmadı; batch-size=1: tek akış. Dört akışta batch-size=4 ve [source0] num-sources) ---
[application]
enable-perf-measurement=1
perf-measurement-interval-sec=5

[source0]
enable=1
type=4
uri=rtsp://KAMERA/akis
num-sources=1
latency=200

[streammux]
gpu-id=0
batch-size=1
batched-push-timeout=40000
width=1920
height=1080
live-source=1

[primary-gie]
enable=1
gie-unique-id=1
config-file=config_infer_yolo11n.txt

[tracker]
enable=0

[osd]
enable=1
border-width=2
text-size=14

[tiled-display]
enable=0

[sink0]
enable=1
type=1
sync=0

[message-converter]
enable=1
msg-conv-payload-type=1
msg-conv-config=msgconv_config.txt

[message-consumer0]
enable=0
--- gst-launch-1.0 (bu makinede çalıştırılmadı) ---
gst-launch-1.0 nvstreammux name=mux batch-size=4 width=1920 height=1080 batched-push-timeout=40000 live-source=1 ! nvinfer config-file-path=config_infer_yolo11n.txt batch-size=4 interval=0 ! nvmultistreamtiler rows=2 columns=2 width=1280 height=720 ! nvvideoconvert ! nvdsosd ! nveglglessink sync=0 nvurisrcbin uri=rtsp://K1/akis ! mux.sink_0 nvurisrcbin uri=rtsp://K2/akis ! mux.sink_1 nvurisrcbin uri=rtsp://K3/akis ! mux.sink_2 nvurisrcbin uri=rtsp://K4/akis ! mux.sink_3
--- pyservicemaker (bu makinede çalıştırılmadı) ---
from pyservicemaker import Pipeline, Probe, BufferOperator
import sys

class KareSayaci(BufferOperator):
    def __init__(self):
        super().__init__()
        self.kare = 0
    def handle_buffer(self, buffer):
        self.kare += 1
        return True            # batch'i geçir (yalnız doğrulanmış çağrı kalıbı: handle_buffer)

hat = Pipeline("dort-akis")
for i, uri in enumerate(sys.argv[1:5]):
    hat.add("nvurisrcbin", f"src{i}", {"uri": uri})
hat.add("nvstreammux", "mux", {"batch-size": 4, "width": 1920, "height": 1080, "batched-push-timeout": 40000})
hat.add("nvinferbin", "infer", {"config-file-path": "config_infer_yolo11n.txt"})
hat.add("nvosdbin", "osd").add("fakesink", "sink", {"sync": 0})
for i in range(4):
    hat.link((f"src{i}", "mux"), ("", "sink_%u"))
hat.link("mux", "infer", "osd", "sink")
hat.attach("infer", Probe("sayac", KareSayaci()))
hat.start().wait()
--- özel çözümleyici, C++ (derlenmedi, çalıştırılmadı) ---
extern "C" bool NvDsInferParseYolo11(
    std::vector<NvDsInferLayerInfo> const &layers, NvDsInferNetworkInfo const &net,
    NvDsInferParseDetectionParams const &params, std::vector<NvDsInferParseObjectInfo> &objs)
{
    const float *o = (const float *)layers[0].buffer;      // (84, 8400), kanal öncelikli
    const int N = 8400, NC = 80;
    for (int i = 0; i < N; ++i) {
        int cls = 0; float p = o[4 * N + i];
        for (int c = 1; c < NC; ++c) { float q = o[(4 + c) * N + i]; if (q > p) { p = q; cls = c; } }
        if (p < 0.25f) continue;
        float cx = o[i], cy = o[N + i], w = o[2 * N + i], h = o[3 * N + i];
        NvDsInferParseObjectInfo b;
        b.classId = cls; b.detectionConfidence = p;
        b.left = cx - w / 2; b.top = cy - h / 2; b.width = w; b.height = h;
        objs.push_back(b);
    }
    return true;
}
CHECK_CUSTOM_PARSE_FUNC_PROTOTYPE(NvDsInferParseYolo11);
[toplam 108 sn; tepe GPU belleği (torch) 186 MB]
=== H. Aralık modeli, düzeltilmiş (yalnız CPU; Ölçüm E tablosundan) ===
k=0: ölçülen batch süresi 24.3 ms; aşamalar 8.4 + 6.7 + 7.7 = 22.8 ms; t_ek = 1.5 ms (kuyruk, yığınlama, meta)
Model: t_batch = (t_ön + t_TRT + t_çözüm)/(k+1) + t_ek; tahmin FPS = ort.batch / t_batch
  k = 0: t_batch  24.3 ms -> tahmin  164.3 kare/s; ölçülen  164.3 kare/s; sapma %+0
  k = 1: t_batch  12.9 ms -> tahmin  309.0 kare/s; ölçülen  296.3 kare/s; sapma %+4
  k = 3: t_batch   7.2 ms -> tahmin  552.1 kare/s; ölçülen  499.0 kare/s; sapma %+11
Aynı model, her satırın kendi aşama ölçümleriyle (GPU başka süreçlerle paylaşıldığı için aşama süreleri satırlar arasında değişir):
  k = 0: aşama toplamı  22.8 ms -> t_batch  24.3 ms -> tahmin  164.3 kare/s; ölçülen  164.3 kare/s; sapma %+0
  k = 1: aşama toplamı  24.8 ms -> t_batch  13.9 ms -> tahmin  286.8 kare/s; ölçülen  296.3 kare/s; sapma %-3
  k = 3: aşama toplamı  28.5 ms -> t_batch   8.7 ms -> tahmin  461.3 kare/s; ölçülen  499.0 kare/s; sapma %-8
```

#### Çıktıyı okumak

- **B:** Ultralytics NMS'i 25 kutu verdi; çözümleyici 8 karenin hepsinde aynı kutu sayısını verdi ve en büyük fark 0,0000. Yani çözümleyici mantığı (argmax, eşik, köşe, sınıf başına NMS) Ultralytics'inkiyle aynı. Tam `predict` ile 10 karede 27'ye 30: fark, farklı ön işlemden (Ultralytics simetrik dolgu ve PyTorch FP16; burada asimetrik dolgu ve TensorRT) gelir; hangisinin doğru olduğu bu ölçümle söylenemez, etiketsiz veridir.
- **C:** sabitlenmiş bellekle NV12 kopyası 0,089 ms. NVMM bu kopyayı siler, ama dGPU'da kazanç küçüktür (16 akışta %4,2).
- **D:** formül ile Monte Carlo ikinci ondalığa dek uyuşuyor.
- **E:** motor tek başına batch 4'te 697 kare/s; hat 164,3. Kod çözme tavanı 1020,7: kod çözme darboğaz değil. Interval 3 ile hat 499 kare/s (akış başına 125). Gecikme sütunu (p50 131 ms) kamera gecikmesi *değildir*: dosya kaynağı kuyruğu doldurur ve karenin kuyrukta beklediği süreyi ölçer. Canlı kaynakta (kamera 30 FPS) kuyruk boş kalır. Ders 0026 gerçek gecikmeyi ölçer.
- Aynı tablodaki ilk "Aralık modeli" bloğu **yanlıştır**: k=3 için 335,0 tahmin, 499,0 ölçüldü. Neden: ilk model atlanan batch'te de ön işlem süresini saydı. Düzeltilmiş model H'dedir (Hata 4).
- **F:** 300 karede 1430 nesne, en sık sınıf person (482). Bunlar sayım örneğidir, doğruluk ölçümü değil (etiket karşılaştırması yapılmadı).
- **G:** yapılandırma değerleri birbirleriyle ve motorla tutarlı. Bu, DeepStream'in dosyayı kabul edeceği anlamına *gelmez*.

#### Hat metinleri: bu makinede çalıştırılmadı

Aşağıdaki metinler betiğin ürettiği ve çıktıda da görünen metinlerdir. Şu parçalar belgeden doğrulandı (DeepStream 9.2 belgesi): `nvstreammux`'un `batch-size`, `batched-push-timeout` (mikrosaniye), `width`, `height`, `live-source` özellikleri; `nvinfer`'in `interval`, `maintain-aspect-ratio`, `symmetric-padding`, `parse-bbox-func-name`, `custom-lib-path`, `network-type`, `cluster-mode` (2 = NMS), `onnx-file`, `model-engine-file`, `network-mode` (2 = FP16); pyservicemaker'ın `Pipeline`, `add`, `link`, `start().wait()` örneği ve `BufferOperator`/`Probe` kalıbı. **Doğrulanmayanlar** (hatırlanarak yazıldı): `net-scale-factor`, `model-color-format`, `process-mode`, `gie-unique-id`, `labelfile-path`, `[class-attrs-all]` anahtarları, `deepstream-app` grup ve anahtar adları, `nvtracker`, `nvmultistreamtiler`, `nvmsgconv`, `nvmsgbroker` özellikleri, `NvDsInferParseObjectInfo` alan adları ve C++ imzası. Kendi kurulumunda `gst-inspect-1.0 <öğe>` ve örnek yapılandırma dosyalarıyla doğrula.

Kaynağın `interval` tanımı kısa ("atlanacak ardışık batch sayısı"); bu derste 0 = her batch, 1 = bir atla bir çıkar olarak okundu. Kendi sürümünde `gst-inspect-1.0 nvinfer` ile teyit et.

```
# 1) config_infer_yolo11n.txt (nvinfer)
[property]
gpu-id=0
net-scale-factor=0.0039215686274509803
model-color-format=0
onnx-file=yolo11n.onnx
model-engine-file=yolo11n.onnx_b4_gpu0_fp16.engine
labelfile-path=labels.txt
batch-size=4
network-mode=2
num-detected-classes=80
interval=0
gie-unique-id=1
process-mode=1
network-type=0
cluster-mode=2
maintain-aspect-ratio=1
symmetric-padding=0
parse-bbox-func-name=NvDsInferParseYolo11
custom-lib-path=./libnvdsinfer_yolo11.so

[class-attrs-all]
pre-cluster-threshold=0.25
nms-iou-threshold=0.7
topk=300

# 2) deepstream-app yapılandırması
[application]
enable-perf-measurement=1
perf-measurement-interval-sec=5

[source0]
enable=1
type=4
uri=rtsp://KAMERA/akis
num-sources=1
latency=200

[streammux]
gpu-id=0
batch-size=1
batched-push-timeout=40000
width=1920
height=1080
live-source=1

[primary-gie]
enable=1
gie-unique-id=1
config-file=config_infer_yolo11n.txt

[tracker]
enable=0

[osd]
enable=1
border-width=2
text-size=14

[tiled-display]
enable=0

[sink0]
enable=1
type=1
sync=0

[message-converter]
enable=1
msg-conv-payload-type=1
msg-conv-config=msgconv_config.txt

[message-consumer0]
enable=0

# 3) gst-launch-1.0 (dört akış, mozaik)
gst-launch-1.0 nvstreammux name=mux batch-size=4 width=1920 height=1080 batched-push-timeout=40000 live-source=1 ! nvinfer config-file-path=config_infer_yolo11n.txt batch-size=4 interval=0 ! nvmultistreamtiler rows=2 columns=2 width=1280 height=720 ! nvvideoconvert ! nvdsosd ! nveglglessink sync=0 nvurisrcbin uri=rtsp://K1/akis ! mux.sink_0 nvurisrcbin uri=rtsp://K2/akis ! mux.sink_1 nvurisrcbin uri=rtsp://K3/akis ! mux.sink_2 nvurisrcbin uri=rtsp://K4/akis ! mux.sink_3

# 4) pyservicemaker (Python)
from pyservicemaker import Pipeline, Probe, BufferOperator
import sys

class KareSayaci(BufferOperator):
    def __init__(self):
        super().__init__()
        self.kare = 0
    def handle_buffer(self, buffer):
        self.kare += 1
        return True            # batch'i geçir (yalnız doğrulanmış çağrı kalıbı: handle_buffer)

hat = Pipeline("dort-akis")
for i, uri in enumerate(sys.argv[1:5]):
    hat.add("nvurisrcbin", f"src{i}", {"uri": uri})
hat.add("nvstreammux", "mux", {"batch-size": 4, "width": 1920, "height": 1080, "batched-push-timeout": 40000})
hat.add("nvinferbin", "infer", {"config-file-path": "config_infer_yolo11n.txt"})
hat.add("nvosdbin", "osd").add("fakesink", "sink", {"sync": 0})
for i in range(4):
    hat.link((f"src{i}", "mux"), ("", "sink_%u"))
hat.link("mux", "infer", "osd", "sink")
hat.attach("infer", Probe("sayac", KareSayaci()))
hat.start().wait()

# 5) özel çözümleyici (C++, derlenmedi)
extern "C" bool NvDsInferParseYolo11(
    std::vector<NvDsInferLayerInfo> const &layers, NvDsInferNetworkInfo const &net,
    NvDsInferParseDetectionParams const &params, std::vector<NvDsInferParseObjectInfo> &objs)
{
    const float *o = (const float *)layers[0].buffer;      // (84, 8400), kanal öncelikli
    const int N = 8400, NC = 80;
    for (int i = 0; i < N; ++i) {
        int cls = 0; float p = o[4 * N + i];
        for (int c = 1; c < NC; ++c) { float q = o[(4 + c) * N + i]; if (q > p) { p = q; cls = c; } }
        if (p < 0.25f) continue;
        float cx = o[i], cy = o[N + i], w = o[2 * N + i], h = o[3 * N + i];
        NvDsInferParseObjectInfo b;
        b.classId = cls; b.detectionConfidence = p;
        b.left = cx - w / 2; b.top = cy - h / 2; b.width = w; b.height = h;
        objs.push_back(b);
    }
    return true;
}
CHECK_CUSTOM_PARSE_FUNC_PROTOTYPE(NvDsInferParseYolo11);
```

DeepStream 9.x desteği (DeepStream 9.2 Quickstart sayfası): x86 dGPU (Ubuntu 24.04), Jetson Orin (Orin Nano ve Orin NX dahil), Jetson Thor, ARM SBSA (GH200, GB200, DGX Spark). JetPack, CUDA ve TensorRT sürüm eşleşmesi o sayfada yok; kurulum belgesinden bakılır (Ders 0027). Müfredat notu: DeepStream 9'da `pyds` bağlamaları kullanımdan kalktı ve yerine pyservicemaker geldi; bu iddia gezdiğim sayfalarda doğrulanmadı.

### Sık yapılan hatalar

**Hata 1: dolgu kuralı eğitimdekiyle aynı sanılır.** Belirti: kutular nesnenin üstüne oturmaz, dikeyde kayar. Neden: Ultralytics görüntüyü simetrik doldurur (üstte ve altta 140 piksel); `nvinfer` varsayılanı asimetriktir (belge). Çözümleyici bir ofset çıkarırsa ya da çıkarmazsa kutular 140/*r* = 420 kaynak piksel kayar. Düzeltme: `symmetric-padding` ile modelin eğitim kuralını eşle; B'deki gibi aynı tensörde çözümleyici ile bir referansı karşılaştır.

**Hata 2: batched-push-timeout kare süresinden küçük bırakılır.** Belirti: `batch-size=4` yazılı, ama motor 1-2 kare görür; FPS beklenenin altında. Neden: *τ* = 10 ms iken 𝔼[boyut] = 1,9 (Ölçüm D). Düzeltme: ölçümle ortalama batch'i yaz (tablodaki "ort.batch"); *τ*'yı *T* kadar yap, kamera başına gecikmeyi izle (*τ* = 40 ms bu derste kullanıldı).

**Hata 3: interval kullanılır, takip eklenmez.** Belirti: sınıf sayımı kareden kareye 0'a düşer ve geri çıkar. Neden: atlanan batch'te nesne meta verisi yoktur; bu derste modelde atlanan karelerin `cikarim_yapildi=False` ve nesne listesi boştur. Düzeltme: `interval`'i yalnız takipçiyle (Aşama 5) kullan ya da sayımı yalnız çıkarım yapılan karelerden al. Takipli sayım bu derste ölçülmedi.

**Hata 4: modelin kendi varsayımı unutulur (bu dersteki ilk model yanlıştı).** Belirti: tahmin 335,0, ölçüm 499,0 kare/s (k=3). Neden: ilk model atlanan batch'te de ön işlemi sayıyordu; kodda atlanan batch ön işlemi atlıyor. Düzeltme: modeli koda göre yaz: `(c_on + c_TRT + c_coz)/(k + 1) + t_ek` (Ölçüm H, sapma %-8 ile %+0). Model, ölçümle çelişince modelin hangi adımı yanlış sayıyor diye bak.

**Hata 5: batch-size motor profilinin üstüne çıkar.** Belirti: bu derste ilk deneme 8 karelik batch'te TensorRT şu hatayı verdi: `Set dimension [8,3,640,640] for tensor images does not satisfy any optimization profiles. Valid range for profile 0: [1,3,640,640]..[4,3,640,640]` (o koşunun günlüğünden; son çıktıda yok, çünkü düzeltildi). Düzeltme: motoru en büyük batch için derle ve Ölçüm G'deki gibi `batch-size` ≤ profil üst sınırını denetle.

**Hata 6: dosya kaynağındaki gecikme kamera gecikmesi sanılır.** Belirti: p50 131 ms, "gecikme yüksek". Neden: dosya kaynağı kuyruğu doldurur; ölçülen karenin kuyrukta bekleme süresidir. Düzeltme: canlı kaynakla ya da kare üstüne basılı zamanla ölç (Ders 0026).

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** 16 akış, 30 FPS, 1080p NV12 (3 110 400 bayt). Kareler ana bellekten GPU'ya kopyalanırsa kopya hızı nedir ve NVMM bu kopyayı ne yapar?

a) 0,37 GB/s; NVMM hızını dörde böler

b) 1,49 GB/s; NVMM kopyayı siler (kare cihaz belleğinde kalır)

c) 11,9 GB/s; NVMM kopyayı siler

d) 1,49 GB/s; NVMM kopyayı GPU'ya taşır ve süresini iki katına çıkarır

**Soru 2.** Dört akış, 30 FPS, `batch-size=4`, `batched-push-timeout=10000` (10 ms). Beklenen batch boyutu nedir?

a) 4: batch-size dolana dek bekler

b) 1: timeout çok kısadır

c) 2,5

d) 1,9

**Soru 3.** A kutusu (270, 160, 370, 240), B kutusu (280, 165, 380, 245), ikisi de person. NMS eşiği 0,7. Ne olur?

a) IoU 0,7297 > 0,7: düşük puanlı elenir

b) IoU 0,5: ikisi de kalır

c) IoU 0,7297, ama eşik "büyük eşit" gerektirir; ikisi de kalır

d) Kesişim 9000 olduğu için IoU 1'e yakındır; ikisi de elenir

**Soru 4.** `interval=3`, kamera 30 FPS, dört akış tek batch'te. Bir akış için çıkarım hızı ve iki çıkarım arasındaki çıkarımsız kalan en uzun süre nedir?

a) 30 çıkarım/s; boşluk 33 ms

b) 10 çıkarım/s; boşluk 67 ms

c) 7,5 çıkarım/s; boşluk 100 ms

d) 3 çıkarım/s; boşluk 1 s

**Soru 5.** YOLO11 çıktısı (84, 8400) kanal öncelikli bir C++ tamponunda. 100. çapanın 2. sınıfının puanı hangi indekste?

a) 100·84 + 2

b) (4 + 2)·8400 + 100 = 50 500

c) 2·8400 + 100 = 16 900

d) 100·8400 + 4 + 2

### Kendin yap

1. **Elle hesapla.** Sekiz akış, *T* = 33,3 ms, *τ* = 20 ms. Beklenen batch boyutunu ve kare başına beklemeyi Matematik 2'nin formülleriyle bul. **Cevap:**  *p* = 20/33,3 = 0,6, *N* = 8. Boyut 1 + 7·0,6 = 5,2. Bekleme *w̄* = 20[1 + 4,2 − 0,6⁷ − 2,1]/5,2 = 20 (5,2 − 0,028 − 2,1)/5,2 = 11,8 ms (Python ile hesaplandı: 5,2 ve 11,815). Batch yine tam dolmaz (5,2 / 8).
2. **Çıktı boyutu.** Aynı YOLO11n'i 1280 × 1280 girdiyle kullanırsan çapa sayısı, çıktı eleman sayısı ve FP16 bayt boyutu ne olur? **Cevap:**  Çapa: 160² + 80² + 40² = 25600 + 6400 + 1600 = 33 600. Çıktı 84·33 600 = 2 822 400 eleman; FP16'da 5 644 800 bayt (batch 1). Batch 4'te dört katı. Çözümleyicideki sabit 8400 bu motor için 33 600 olmalı ve ağ girdisi değişince *r* ve dolgu da değişir.
3. **Akış bütçesi.** Ölçüm E'nin toplam kare/s değerleriyle (164,3; 296,3; 499,0) akış başına 30 FPS sürdürülebilecek en çok akış sayısı k = 0, 1, 3 için kaçtır? Hangi iki varsayım bu sayıyı kırabilir? **Cevap:**  ⌊164,3/30⌋ = 5; ⌊296,3/30⌋ = 9; ⌊499,0/30⌋ = 16. Kırabilecek varsayımlar: (1) tablo dosya kaynaklı ve GPU paylaşımlıydı (aşama süreleri satırlar arasında 22,8-28,5 ms oynadı); canlı kaynakta kod çözme ve ağ ayrı yük getirir. (2) k=3'te çıkarım yalnız her 4. batch'te yapıldığından takipsiz sayım ve iz kalitesi düşer (Hata 3); yalnız FPS'e bakmak yetmez. Bu derste 5, 9 ve 16 akışlı koşu yapılmadı; sayılar bir tahmindir. Ders 0026 gerçek akış sayısını ölçer.

## Konu 4: Proje: dört RTSP akışını DeepStream ile işlemek

### Önce hatırla

Önceki derslerden üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 0025).** `nvinfer` `interval=k` iken bir batch'in süresi için model hangi formülü verdi?

**Soru 2 (Ders 0024).** kuyruk dolu ve kaynak canlı ise ne olur?

**Soru 3 (Ders 0015).** TensorRT 11'de INT8 motoru nasıl elde edilir?

### Neden gerekli

Ders 0023-0025 parçaları verdi: kod çözme, kuyruk, batch, motor, çözümleyici, izleme. Bir sahaya "dört kamera çalışıyor" demek için bu parçaların birlikte, kamera hızında ve uzun süre çalıştığını göstermek gerekir. Gösterim bir **deneydir**: hangi değişkenleri oynattın, neyi ölçtün, ölçüm ne kadar güvenilir, sonuç hangi karara götürür. Bu ders o deneyi kurar.

Üç soru ana sorudur. (1) Bu donanım kaç akışı *kare kaybetmeden* işler? (2) Gecikme nerede birikir? (3) Akış sayısı 4'ten 8'e ve 16'ya çıkınca hangi aşama önce tıkanır ve bunun için neye bakılır: GPU yüzdesi mi, NVDEC yüzdesi mi, aşama süresi mi?

DeepStream, GStreamer, `nsys`, `mediamtx` ve Jetson cihazı yok. Ölçülen: yerel H.264 dosyası 30 kare/s kamera saatiyle "canlı" yayınlanır (RTSP ve ağ yok), NVDEC ile çözülür, batch'lenir, TensorRT motorundan geçer, çözümlenir, izlenir. Bu bir DeepStream *ölçümü değildir*; hattın mantığının ve kuyruk davranışının Python karşılığıdır. **Çalıştırılmadı:** `deepstream-app`, `nvstreammux`, `nvtracker` (NvDCF), `nsys profile`, `nvidia-smi dmon`, Jetson. Onların yapılandırma ve komut metinleri yalnız yazıldı. GPU ayrıca başka süreçlerle paylaşılıyor (canlı uygulama), bu yüzden ölçümler ±%10-30 oynar; oynama ölçülüp raporlandı.

### Sezgi

**Hat bir boru gibidir; borunun hızını en dar yer belirler, kayıp ise taşan suyun gittiği yerdir.** Kamera her 1/30 saniyede bir kare "verir" ve beklemez. Hat kareyi o hızda tüketemezse kuyruk dolar ve yeni kareler atılır. Tüketebiliyorsa kuyruk boştur ve gecikme yalnız işlem süresidir. İki durum arasındaki eşik tek bir sayıdır: yük *ρ* (gelen iş / hattın yapabildiği iş). `ρ< 1` iken kayıp sıfır, *ρ* > 1 iken kayıp 1 − 1/*ρ*.

**Ölçüm noktaları.** Dört zaman damgası gecikmeyi üç parçaya böler: kameranın kareyi verdiği an *t*₀; kod çözmeden sonra kuyruğa girdiği an *t*₁; batch'in toplanıp işlem başladığı an *t*₂; çıktı (meta veri ve iz) hazır olduğu an *t*₃. Gecikme *t*₃ − *t*₀. Tek tek ölçülmeyen toplam, "model 6 ms" gibi bir sayıdan çok farklı çıkabilir.

![Dört akış, kuyruk, ön işlem, TensorRT, çözümleyici ve izleyici aşamaları; zaman damgaları t0, t1, t2, t3; nvidia-smi izleme kolu](gorsel/k4-sek-01.png)

*Şekil 1. Ders kodundaki hattın yapısı ve dört zaman damgası. Kaynaklar paketi `t_0 = t_bas + k/30` anında "alır" (kamera saati), NVDEC çözer; kuyruk dolunca yeni kare atılır. Parçalar: *t*₁ − *t*₀ kod çözme ve yayın, *t*₂ − *t*₁ kuyruk ve batch bekleme, *t*₃ − *t*₂ işlem. DeepStream'deki karşılıkları: `nvurisrcbin`, `nvstreammux`, `nvinfer`, `nvtracker`; bu şekil DeepStream'i değil Python hattını gösterir.*

### Matematik: adım adım

**Gösterim.** *N* akış sayısı, *f* = 30 kamera kare hızı (kare/s), *λ* = *Nf* giren kare hızı. *B* batch üst sınırı (4), *B̄* ölçülen ortalama batch boyutu. *k* `interval`. Aşama süreleri bir batch için ms: *t*ₒₙ ön işlem (NV12 → RGB, ölçek, dolgu), `t_TRT` motor, `t_coz` çözümleyici ve meta veri, *t*ₜᵣₖ izleyici. `T_b` bir batch'in ana hat süresi. *C* hattın kapasitesi (kare/s), *ρ* yük, ℓ kare kaybı oranı. *Q*ₘₐₓ kaynak kuyruğunun uzunluğu (16 kare). *u*ₛ aşama *s*'nin doluluğu (süre toplamı / pencere). *L* uçtan uca gecikme. Kaynak: Ders 0025 (batch süresi modeli, `nvstreammux` bekleme formülü); bu dersin kapasite ve Little yasası adımları temel kuyruk kuramıdır ve burada ölçümle doğrulanır, yeni bir yayına dayanmaz.

#### Matematik 1: deney tasarımı ve çıktı tanımları

![Türetme kartı: Matematik 1: deney tasarımı ve çıktı tanımları](gorsel/k4-tur-01.png)

*Türetme kartı: Matematik 1: deney tasarımı ve çıktı tanımları (adımlar numaralı).*

#### Matematik 2: kapasite, yük ve kayıp

![Türetme kartı: Matematik 2: kapasite, yük ve kayıp](gorsel/k4-tur-02.png)

*Türetme kartı: Matematik 2: kapasite, yük ve kayıp (adımlar numaralı, sonuç kutusu en altta).*

#### Matematik 3: gecikmenin üç parçası ve Little yasası

![Türetme kartı: Matematik 3: gecikmenin üç parçası ve Little yasası](gorsel/k4-tur-03.png)

*Türetme kartı: Matematik 3: gecikmenin üç parçası ve Little yasası (adımlar numaralı).*

#### Matematik 4: NVDEC yüzdesi, bellek ve GPU yüzdesi

![Türetme kartı: Matematik 4: NVDEC yüzdesi, bellek ve GPU yüzdesi](gorsel/k4-tur-04.png)

*Türetme kartı: Matematik 4: NVDEC yüzdesi, bellek ve GPU yüzdesi (adımlar numaralı).*

#### Matematik 5: FP16 → INT8 kazancı (Amdahl)

![Türetme kartı: Matematik 5: FP16 → INT8 kazancı (Amdahl)](gorsel/k4-tur-05.png)

*Türetme kartı: Matematik 5: FP16 → INT8 kazancı (Amdahl) (adımlar numaralı).*

#### Matematik 6: IoU izleyici

![Türetme kartı: Matematik 6: IoU izleyici](gorsel/k4-tur-06.png)

*Türetme kartı: Matematik 6: IoU izleyici (adımlar numaralı).*

### Elle örnek: sekiz akış, bir hat

Ders 0025'te ölçülen dört akışlı hat (batch 4, `interval=0`, FP16) için `T_b = 22,7` ms idi. Bu hatta akış sayısını 8'e çıkarırsan ne olur? Bölüm A aynı sayıları kodla da hesaplar.

#### Adım 1: talep ve kapasite

- Talep *λ* = *Nf* = 8·30 = 240 kare/s.
- Kapasite `C = B̄/T_b = 4/0,0227 = 176,2` kare/s (ölçülen ortalama batch 4 kabul edilir).

#### Adım 2: yük ve kayıp

- *ρ* = *λ*/*C* = 240/176,2 = 1,362. Birim denetimi: kare başına hizmet süresi 22,7/4 = 5,675 ms; 240·0,005675 = 1,362, aynı sayı.
- *ρ* > 1: kayıp ℓ = 1 − 1/1,362 = 1 − 0,734 = 0,266, yani %26,6. Çıkış *μ* = *C* = 176,2 kare/s; akış başına 176,2/8 = 22,03 kare/s (kare kaybı akışlara adil bölünürse).

#### Adım 3: gecikme

- Kuyruk dolu: *W* ≈ *Q*ₘₐₓ/*C* = 16/176,2 = 0,0908 s = 90,8 ms. Bu, işlem süresinin (22,7 ms) ve kod çözme parçasının *üstüne* binen bekleme.

#### Adım 4: akış sınırı ve INT8

- Kayıpsız en çok akış ⌊176,2/30⌋ = 5 (*ρ* = 150/176,2 = 0,85); *ρ* ≤ 0,8 payıyla 4 akış.
- Yalnız TensorRT aşaması %24 ise (*f* = 0,236) ve INT8 onu *s* = 1,46 kat hızlandırırsa Amdahl: 1/(1 − 0,236 + 0,236/1,46) = 1/(0,764 + 0,1616) = 1/0,9256 = 1,080. Hat yalnız %8 hızlanır; sınır 1/(1 − *f*) = 1,309.

#### Adım 5: izleyici, bir iz, dört kare

- Kare 0: kutu (100, 100, 200, 200) → yeni iz, hız 0. Kare 1: ölçüm (110, 100, 210, 200); tahmin (100, …), IoU = kesişim 90·100 = 9000 / birleşim 20000 − 9000 = 11000 = 0,8182 ≥ 0,3: eşleşir; hız = (110 − 100)/1 = 10 piksel/kare.
- Kare 2 (`interval`, çıkarım yok): tahmin (120, 100, 220, 200).
- Kare 3: tahmin (130, 100, 230, 200); ölçüm (131, 100, 231, 200). Kesişim genişliği min(230, 231) − max(130, 131) = 230 − 131 = 99, yüksekliği 100: kesişim 9900. Birleşim 10000 + 10000 − 9900 = 10100. IoU = 9900/10100 = 0,9802. Son ölçüm kare 1'dedir, *g* = 2: yeni hız (131 − 110)/2 = 10,5.

![Yük rho ve kare kaybı: 1 eksi 1 bölü rho eğrisi ve dört ölçüm noktası](gorsel/k4-sek-02.png)

*Şekil 2. Eğri: ℓ = max(0, 1 − 1/*ρ*). Noktalar: FP16 motor, tek iş parçacıklı hat; yatay değer 4 akışlı koşunun `T_b`'sinden önceden hesaplanan *ρ*, dikey değer sonradan ölçülen kayıptır (Ölçüm F: 0,3; 40,8; 50,5; 74,8). Noktaların eğrinin biraz üstünde kalması `T_b`'nin yük altında büyümesindendir (GPU ve CPU paylaşımı).*

*Kod doğrulaması.* Bölüm A: *C* = 176,2; *ρ* = 1,362; kayıp 0,266; 16/176,2 = 90,8 ms; izleyici IoU 0,9802 ve hız 10,50. Hepsi yukarıdaki elle sayılarla aynıdır.

### Kod: ölçümler

Dosya: `asama-8/kod/0026_dort_akis_proje.py` (tek dosyada dört akışlı hat, `nvidia-smi` izleme sınıfı `Izle`, gecikme ayrıştırması, model tahmini ve darboğaz tabloları). Ders 0025'in kodu *içe aktarılır*: `Motor`, `onisle`, `cozumle`, `meta_yap`, `KareMeta`, `BatchMeta`, `video_yaz` ve (onun üzerinden) Ders 0023'ün `nv12_rgb_gpu`'su; yeniden yazılmadı. Çalıştırma (cwd = `ml-yol-haritasi`), GPU'yu kullanan her aşama `gpu_calistir.py` ile:

```
asama-8\.venv-gpu\Scripts\python.exe araclar\gpu_calistir.py asama-8\.venv-gpu\Scripts\python.exe -X utf8 -u asama-8\kod\0026_dort_akis_proje.py --asama hazirla  > asama-8\kod\cikti\0026_cikti.txt
asama-8\.venv-gpu\Scripts\python.exe araclar\gpu_calistir.py asama-8\.venv-gpu\Scripts\python.exe -X utf8 -u asama-8\kod\0026_dort_akis_proje.py --asama olc     >> asama-8\kod\cikti\0026_cikti.txt
asama-8\.venv-gpu\Scripts\python.exe araclar\gpu_calistir.py asama-8\.venv-gpu\Scripts\python.exe -X utf8 -u asama-8\kod\0026_dort_akis_proje.py --asama profil  >> asama-8\kod\cikti\0026_cikti.txt
asama-8\.venv-gpu\Scripts\python.exe -X utf8 asama-8\kod\0026_dort_akis_proje.py --asama sekil >> asama-8\kod\cikti\0026_cikti.txt
```

**Donanım ve sürüm satırı (rapor satırı):** RTX 5070 Ti 16 GB (başka süreçlerle paylaşımlı; koşu başında taban GPU %53, bellek 7077 MB), sürücü 621.14, Windows 11, Python 3.12.10, PyTorch 2.15.0+cu132, TensorRT 11.5.0.63, PyAV 19.0.2 (`h264_cuvid`), Ultralytics 8.4, ModelOpt 0.48.0; model YOLO11n 640 × 640, batch 1..4; veri coco128'in ilk 100 görüntüsünden üretilmiş 1080p H.264, 300 kare. DeepStream, GStreamer, `nsys`, Jetson: yok.

#### Ölçümler

- **hazırla:** video, FP16 plan (Ders 0025'ten kopya), FP32 ONNX, ModelOpt ile INT8 Q/DQ ONNX (100 kare kalibrasyon), INT8 plan.
- **A:** kapasite, yük, kayıp ve izleyici elle örneği.
- **B, C:** INT8 ve FP16 çıktı uyumu; motorun tek başına hızı.
- **D:** 13 koşu: *N* ∈ {4, 8, 16}, FP16/INT8, *k* ∈ {0, 1}, 1a ve 3a; `nvidia-smi` izleme.
- **E:** gecikme ayrıştırması ve Little yasası denetimi. **F:** *ρ* ve kayıp tahmini; koşu içi tutarlılık; bellek doğrusu. **G:** darboğaz tablosu ve NVDEC kapasitesi. **H:** Amdahl ve gürültü. **I:** yapılandırma ve komut metinleri (çalıştırılmadı). **J:** `torch.profiler`.

#### Kod

```
"""Ders 0026: Proje, dört akışı DeepStream ile işlemek (bu makinede DeepStream, GStreamer, Jetson, nsys YOK).

Bu betik DeepStream'i çalıştırmaz. Yaptığı (hat mantığının Python karşılığı; kaynak: yerel dosya, kamera saati 30 kare/s):
  hazirla: video, FP16 ve INT8 (ModelOpt Q/DQ) TensorRT motoru (batch 1..4).             [GPU]
  olc    : A elle örnek (kapasite, yük, kayıp, izleyici)      [CPU]
           B INT8/FP16 uyumu; C motor tek başına hızı          [GPU]
           D canlı hız (30 kare/s) kaynaklı çok akışlı hat: akış sayısı 4/8/16, motor, aralık, tek/üç aşamalı
             -> toplam ve akış başına FPS, GPU/NVDEC %, bellek, gecikme, kare kaybı, aşama doluluğu
           E gecikme ayrıştırması; F model tahmini ve ölçüm; G darboğaz tablosu; H Amdahl denetimi
           nvidia-smi izleme kaydı: cikti/0026_izleme.csv
  profil : torch.profiler ile batch başına GPU çekirdek tablosu (nsys yerine).             [GPU]
  sekil  : PNG                                                                             [CPU]
  metinler: yapılandırma, nsys ve nvidia-smi dmon komutları yazdırılır: BU MAKİNEDE ÇALIŞTIRILMADI.

Önceki ders kodu içe aktarılır: 0025 (Motor, onisle, çözümleyici, meta sınıfları, video), 0023 (NV12 -> RGB).

Çalıştırma (cwd = ml-yol-haritasi):
  PY=asama-8/.venv-gpu/Scripts/python.exe ; GC="$PY araclar/gpu_calistir.py $PY -X utf8 -u asama-8/kod/0026_dort_akis_proje.py"
  $GC --asama hazirla  > asama-8/kod/cikti/0026_cikti.txt
  $GC --asama olc     >> asama-8/kod/cikti/0026_cikti.txt
  $GC --asama profil  >> asama-8/kod/cikti/0026_cikti.txt
  $PY -X utf8 asama-8/kod/0026_dort_akis_proje.py --asama sekil >> asama-8/kod/cikti/0026_cikti.txt
Geçici dosyalar yalnız asama-8/kod/cikti/tmp0026/ altında.
"""
import argparse
import collections
import importlib
import json
import math
import os
import queue
import shutil
import statistics as st
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("YOLO_VERBOSE", "False")
KOK = Path(__file__).resolve().parent
sys.path.insert(0, str(KOK))
sys.path.insert(0, str(KOK.parent / ".denetim" / "0015_paketler"))     # ModelOpt (0015'teki gibi)
CIKTI = KOK / "cikti"
TMP = CIKTI / "tmp0026"
TMP.mkdir(parents=True, exist_ok=True)
ESKI = CIKTI / "tmp0025"

import av
import torch

torch.manual_seed(26)
np.random.seed(26)
m25 = importlib.import_module("0025_deepstream_hatti")      # Motor, onisle, cozumle, meta_yap, KareMeta, BatchMeta...
VIDEO, ONNX16, ONNX32 = TMP / "akis.mp4", TMP / "yolo11n.onnx", TMP / "yolo11n_f32.onnx"
ONNXQ = TMP / "yolo11n_int8_qdq.onnx"
PLAN16, PLAN8 = TMP / "yolo11n_fp16_b1-4.plan", TMP / "yolo11n_int8_b1-4.plan"
m25.TMP, m25.VIDEO, m25.ONNX, m25.PLAN = TMP, VIDEO, ONNX16, PLAN16
SONUC = TMP / "sonuc.json"
H, W, FPS, NET, R = m25.H, m25.W, m25.FPS, m25.NET, m25.R
BATCH = 4
ISINMA, SURE, ARTIK = 2.0, 10.0, 1.0          # ısınma, ölçüm penceresi, pencere sonrası boşaltma (s)
QMAX = 16                                      # kaynak -> batch kuyruğu uzunluğu (kare)
TIMEOUT_MS = 40                                # batched-push-timeout karşılığı


def baslik(t):
    print(f"=== {t} ===")


# ------------------------------------------------------------------ hazırlık
def hazirla_dosyalar():
    for ad in ("akis.mp4", "yolo11n.onnx", "yolo11n_fp16_b1-4.plan"):
        if not (TMP / ad).exists() and (ESKI / ad).exists():
            shutil.copy(ESKI / ad, TMP / ad)
    m25.video_yaz()
    m25.onnx_uret()
    trt, sn, kat = m25.motor_derle()
    return trt, sn, kat


def onnx_f32():
    if ONNX32.exists():
        return
    from ultralytics import YOLO
    pt = TMP / "yolo11n_f32.pt"
    shutil.copy(m25.YOLO_PT, pt)
    m25.sessiz(lambda: YOLO(str(pt)).export(format="onnx", half=False, dynamic=True, device=0, simplify=False,
                                             imgsz=NET, opset=17))


def kalib_verisi():
    """Hattın gerçek ön işleminden (NV12 -> RGB -> ölçek -> asimetrik dolgu) 100 farklı kare."""
    kareler = m25.kareler_oku(300)[::3]
    cikis = []
    for i in range(0, len(kareler), 10):
        nv = torch.from_numpy(np.stack(kareler[i:i + 10])).cuda()
        cikis.append(m25.onisle(nv).float().cpu().numpy())
    return np.concatenate(cikis)


def int8_nicemle():
    if ONNXQ.exists():
        return 0.0
    import modelopt.onnx.quantization as q
    cal = kalib_verisi()
    t = time.perf_counter()
    m25.sessiz(q.quantize, str(ONNX32), quantize_mode="int8", calibration_data={"images": cal},
               calibration_method="max", calibration_eps=["cpu"], output_path=str(ONNXQ),
               high_precision_dtype="fp16", log_level="ERROR")
    return time.perf_counter() - t


def motor_derle_onnx(trt, onnx_yolu, plan_yolu):
    if plan_yolu.exists():
        return 0.0
    L = trt.Logger(trt.Logger.WARNING)
    b = trt.Builder(L)
    net = b.create_network(0)
    pr = trt.OnnxParser(net, L)
    if not pr.parse_from_file(str(onnx_yolu)):
        raise RuntimeError([pr.get_error(i).desc() for i in range(pr.num_errors)])
    cfg = b.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    p = b.create_optimization_profile()
    p.set_shape(net.get_input(0).name, (1, 3, NET, NET), (BATCH, 3, NET, NET), (BATCH, 3, NET, NET))
    cfg.add_optimization_profile(p)
    t = time.perf_counter()
    plan = b.build_serialized_network(net, cfg)
    if plan is None:
        raise RuntimeError("derleme başarısız")
    plan_yolu.write_bytes(bytes(plan))
    return time.perf_counter() - t


def motor_ac(trt, plan):
    m25.PLAN = plan
    return m25.Motor(trt)


def asama_hazirla():
    print(f"torch {torch.__version__}, PyAV {av.__version__}, GPU {torch.cuda.get_device_name(0)}")
    t0 = time.perf_counter()
    trt, sn16, kat = hazirla_dosyalar()
    print(f"TensorRT {trt.__version__}; video {VIDEO.stat().st_size / 1e6:.1f} MB (300 kare, 1080p, H.264, 30 kare/s)")
    print(f"FP16: ONNX {ONNX16.stat().st_size / 1e6:.1f} MB; plan {PLAN16.stat().st_size / 1e6:.1f} MB; "
          + (f"derleme {sn16:.0f} s, {kat} katman" if kat else "plan önbellekten (Ders 0025'ten kopya)"))
    onnx_f32()
    sq = int8_nicemle()
    import onnx
    m = onnx.load(str(ONNXQ))
    ops = collections.Counter(n.op_type for n in m.graph.node)
    print(f"INT8: ModelOpt Q/DQ (yöntem max, 100 kare kalibrasyon, kalan katmanlar FP16); ONNX {ONNXQ.stat().st_size / 1e6:.1f} MB; "
          f"QuantizeLinear {ops['QuantizeLinear']}, DequantizeLinear {ops['DequantizeLinear']}, Conv {ops['Conv']}"
          + (f"; nicemleme {sq:.0f} s" if sq else "; önbellekten"))
    sn8 = motor_derle_onnx(trt, ONNXQ, PLAN8)
    print(f"INT8 plan {PLAN8.stat().st_size / 1e6:.1f} MB; " + (f"derleme {sn8:.0f} s" if sn8 else "önbellekten"))
    print(f"[hazırlık {time.perf_counter() - t0:.0f} sn]")


# ------------------------------------------------------------------ izleme (nvidia-smi sorgusu; Linux'ta dmon)
class Izle:
    """nvidia-smi --query-gpu ... -lms 500: GPU %, NVDEC %, bellek MB, güç W. Ham örnekler CSV'ye yazılır.
    Linux eşdeğeri (burada çalıştırılmadı): nvidia-smi dmon -s um -d 1 -o T   (sütunlar: sm, mem, enc, dec, fb)."""
    SUTUN = "utilization.gpu,utilization.decoder,memory.used,power.draw"

    def __init__(self):
        self.ornek = []
        self.p = subprocess.Popen(["nvidia-smi", f"--query-gpu={self.SUTUN}", "--format=csv,noheader,nounits", "-lms", "500"],
                                  stdout=subprocess.PIPE, text=True)
        self.th = threading.Thread(target=self.oku, daemon=True)
        self.th.start()

    def oku(self):
        for satir in self.p.stdout:
            try:
                v = [float(x) for x in satir.split(",")]
            except ValueError:
                continue
            self.ornek.append((time.perf_counter(), *v))

    def pencere(self, a, b):
        s = [o for o in self.ornek if a <= o[0] <= b]
        if not s:
            return dict(n=0, gpu=float("nan"), dec=float("nan"), bellek=float("nan"), guc=float("nan"))
        return dict(n=len(s), gpu=st.mean(o[1] for o in s), dec=st.mean(o[2] for o in s),
                    bellek=max(o[3] for o in s), guc=st.mean(o[4] for o in s))

    def kapat(self):
        self.p.terminate()


# ------------------------------------------------------------------ basit IoU izleyici (nvtracker'ın YERİNE; NvDCF değil)
def iou_matris(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    iw = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    ic = iw * ih
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return ic / (aa[:, None] + ab[None, :] - ic)


class IzleyiciIoU:
    """Her kare: tahmin (kutu += hız). Çıkarım karesinde: açgözlü IoU eşleştirme (aynı sınıf, IoU >= esik)."""

    def __init__(self, esik=0.3, en_cok_kayip=5):
        self.esik, self.en_cok = esik, en_cok_kayip
        self.iz, self.sonraki = [], 0

    def guncelle(self, kutu=None, sinif=None):
        for t in self.iz:
            t["kutu"] = t["kutu"] + t["hiz"]
            t["gecen"] += 1
        if kutu is None:
            return len(self.iz)
        kutu = np.asarray(kutu, float).reshape(-1, 4)
        esles_t, esles_d = set(), set()
        if self.iz and len(kutu):
            m = iou_matris([t["kutu"] for t in self.iz], kutu)
            for idx in np.dstack(np.unravel_index(np.argsort(-m, axis=None), m.shape))[0]:
                i, j = int(idx[0]), int(idx[1])
                if m[i, j] < self.esik:
                    break
                if i in esles_t or j in esles_d or self.iz[i]["sinif"] != sinif[j]:
                    continue
                t = self.iz[i]
                t["hiz"] = (kutu[j] - t["son"]) / t["gecen"]
                t["kutu"], t["son"], t["gecen"], t["kayip"] = kutu[j].copy(), kutu[j].copy(), 0, 0
                esles_t.add(i)
                esles_d.add(j)
        for i, t in enumerate(self.iz):
            if i not in esles_t:
                t["kayip"] += 1
        self.iz = [t for t in self.iz if t["kayip"] <= self.en_cok]
        for j in range(len(kutu)):
            if j not in esles_d:
                self.iz.append(dict(id=self.sonraki, kutu=kutu[j].copy(), son=kutu[j].copy(), hiz=np.zeros(4),
                                    gecen=0, kayip=0, sinif=sinif[j]))
                self.sonraki += 1
        return len(self.iz)


# ------------------------------------------------------------------ canlı hızlı kaynak
def canli_kaynak(no, kuyruk, dur, acik, dec_busy, t_bas):
    """Kamera saati: paket k, t_bas + k/FPS anında 'gelir'. Kod çözme (NVDEC, h264_cuvid) o andan sonra başlar.
    Kuyruk doluysa kare atılır (canlı kaynak beklemez)."""
    c = av.open(str(VIDEO))
    s = c.streams.video[0]
    cc = av.codec.CodecContext.create("h264_cuvid", "r")
    cc.extradata = s.codec_context.extradata
    c.seek(int(((no * 2.5) % 10.0) / s.time_base), stream=s)
    bekleyen = collections.deque()
    k = n_pk = 0
    while not dur.is_set():
        for pk in c.demux(s):
            if dur.is_set():
                break
            if pk.size == 0:
                continue
            due = t_bas + n_pk / FPS
            n_pk += 1
            kalan = due - time.perf_counter()
            if kalan > 0:
                time.sleep(kalan)
            bekleyen.append(due)
            a = time.perf_counter()
            kareler = [fr.to_ndarray(format="nv12") for fr in cc.decode(pk)]
            if acik[0]:
                dec_busy[no] += time.perf_counter() - a
            for arr in kareler:
                d = bekleyen.popleft()
                try:
                    kuyruk.put_nowait((no, k, d, time.perf_counter(), arr))
                except queue.Full:
                    pass
                k += 1
        c.seek(0, stream=s)
    c.close()


class Hat:
    """kaynaklar -> kuyruk -> [toplama + ön işlem] -> [TensorRT] -> [çözümleyici + meta + izleyici] -> çıktı.
    asamali=False: üç iş tek iş parçacığında ardışık; True: üç iş parçacığı, aralarında kuyruk (GStreamer queue gibi)."""

    def __init__(self, motor, etiket, n, aralik, asamali):
        self.motor, self.etiket, self.n, self.k, self.asamali = motor, etiket, n, aralik, asamali

    # --- aşama işleri
    def topla(self, kuyruk):
        try:
            parti = [kuyruk.get(timeout=0.2)]
        except queue.Empty:
            return None
        son = time.perf_counter() + TIMEOUT_MS / 1000
        while len(parti) < BATCH:
            kalan = son - time.perf_counter()
            if kalan <= 0:
                break
            try:
                parti.append(kuyruk.get(timeout=kalan))
            except queue.Empty:
                break
        return parti

    def ekle(self, ad, t):
        if self.acik[0]:
            self.acc[ad] += t

    def is_on(self, parti, nb):
        t_hazir = time.perf_counter()
        inf = (nb % (self.k + 1)) == 0
        x = None
        if inf:
            nv = torch.from_numpy(np.stack([p[4] for p in parti])).cuda(non_blocking=True)
            x = m25.onisle(nv)
            torch.cuda.synchronize()
        self.ekle("on", time.perf_counter() - t_hazir)
        return parti, x, inf, t_hazir

    def is_trt(self, x):
        t = time.perf_counter()
        y = self.motor.cikarim(x) if x is not None else None
        self.ekle("trt", time.perf_counter() - t)
        return y

    def is_son(self, parti, y, inf, t_hazir):
        a = time.perf_counter()
        kms = []
        for j, p in enumerate(parti):
            if inf:
                kms.append(m25.meta_yap(p[0], p[1], m25.cozumle(y[j]), self.etiket))
            else:
                kms.append(m25.KareMeta(p[0], p[1], cikarim_yapildi=False))
        b = time.perf_counter()
        for p, km in zip(parti, kms):
            if inf:
                kutu = [[o.left, o.top, o.left + o.width, o.top + o.height] for o in km.nesneler]
                self.izleyici[p[0]].guncelle(kutu, [o.class_id for o in km.nesneler])
            else:
                self.izleyici[p[0]].guncelle()
        c = time.perf_counter()
        self.ekle("par", b - a)
        self.ekle("trk", c - b)
        for p in parti:
            self.kayit.append((p[0], p[2], p[3], t_hazir, c))
        if self.acik[0]:
            self.acc["nb"] += 1
            self.acc["b"] += len(parti)
            self.acc["inf"] += int(inf)

    # --- iş parçacığı gövdeleri
    def seri(self, kuyruk, dur):
        nb = 0
        while not dur.is_set():
            parti = self.topla(kuyruk)
            if parti is None:
                continue
            parti, x, inf, th = self.is_on(parti, nb)
            nb += 1
            y = self.is_trt(x)
            self.is_son(parti, y, inf, th)

    def al(self, q, dur):
        while not dur.is_set():
            try:
                return q.get(timeout=0.2)
            except queue.Empty:
                pass
        return None

    def ver(self, q, x, dur):
        while not dur.is_set():
            try:
                q.put(x, timeout=0.2)
                return
            except queue.Full:
                pass

    def a1(self, kuyruk, q1, dur):
        nb = 0
        while not dur.is_set():
            parti = self.topla(kuyruk)
            if parti is None:
                continue
            self.ver(q1, self.is_on(parti, nb), dur)
            nb += 1

    def a2(self, q1, q2, dur):
        while True:
            it = self.al(q1, dur)
            if it is None:
                return
            parti, x, inf, th = it
            self.ver(q2, (parti, self.is_trt(x), inf, th), dur)

    def a3(self, q2, dur):
        while True:
            it = self.al(q2, dur)
            if it is None:
                return
            self.is_son(*it)

    def kos(self, izle):
        n = self.n
        kuyruk, dur = queue.Queue(maxsize=QMAX), threading.Event()
        self.acik = [False]
        self.acc = collections.defaultdict(float)
        self.kayit = []
        self.izleyici = [IzleyiciIoU() for _ in range(n)]
        dec_busy = [0.0] * n
        faz = np.random.default_rng(26).random(n) / FPS            # kameralar eşzamanlı değil
        xw = torch.zeros(BATCH, 3, NET, NET, device="cuda", dtype=self.motor.tip)
        for _ in range(5):
            self.motor.cikarim(xw)
        torch.cuda.reset_peak_memory_stats()
        t_bas = time.perf_counter() + 0.5
        kaynaklar = [threading.Thread(target=canli_kaynak, args=(i, kuyruk, dur, self.acik, dec_busy, t_bas + faz[i]), daemon=True)
                     for i in range(n)]
        if self.asamali:
            q1, q2 = queue.Queue(maxsize=2), queue.Queue(maxsize=2)
            isler = [threading.Thread(target=self.a1, args=(kuyruk, q1, dur), daemon=True),
                     threading.Thread(target=self.a2, args=(q1, q2, dur), daemon=True),
                     threading.Thread(target=self.a3, args=(q2, dur), daemon=True)]
        else:
            isler = [threading.Thread(target=self.seri, args=(kuyruk, dur), daemon=True)]
        for t in kaynaklar + isler:
            t.start()
        w0, w1 = t_bas + ISINMA, t_bas + ISINMA + SURE
        time.sleep(max(0, w0 - time.perf_counter()))
        self.acik[0] = True
        time.sleep(max(0, w1 - time.perf_counter()))
        self.acik[0] = False
        iz = izle.pencere(w0, w1)
        time.sleep(ARTIK)
        dur.set()
        for t in kaynaklar + isler:
            t.join(timeout=8)
        kayit_son = list(self.kayit)
        return self.ozet(kayit_son, dec_busy, w0, w1, iz, t_bas, faz)

    def ozet(self, kayit, dec_busy, w0, w1, iz, t_bas, faz):
        n = self.n
        beklenen = []
        for i in range(n):
            t0 = t_bas + faz[i]
            beklenen.append(math.ceil((w1 - t0) * FPS - 1e-9) - math.ceil((w0 - t0) * FPS - 1e-9))
        ic = [r for r in kayit if w0 <= r[1] < w1]
        sayi = [sum(1 for r in ic if r[0] == i) for i in range(n)]
        lat = np.array([(r[4] - r[1]) * 1000 for r in ic])
        d_dec = np.array([(r[2] - r[1]) * 1000 for r in ic])
        d_bek = np.array([(r[3] - r[2]) * 1000 for r in ic])
        d_isl = np.array([(r[4] - r[3]) * 1000 for r in ic])
        a = self.acc
        nb = max(a["nb"], 1)
        return dict(
            n=n, motor=self.motor_adi,
            aralik=self.k, asamali=self.asamali,
            toplam=len(ic) / SURE, akis=[s / SURE for s in sayi], beklenen=sum(beklenen), islenen=len(ic),
            kayip=1 - len(ic) / sum(beklenen),
            p50=float(np.percentile(lat, 50)), p95=float(np.percentile(lat, 95)),
            p50_dec=float(np.percentile(d_dec, 50)), p50_bek=float(np.percentile(d_bek, 50)), p50_isl=float(np.percentile(d_isl, 50)),
            gpu=iz["gpu"], dec=iz["dec"], bellek=iz["bellek"], guc=iz["guc"], izle_n=iz["n"],
            torch_mb=torch.cuda.max_memory_allocated() / 2 ** 20,
            ana_dol={k: a[k] / SURE for k in ("on", "trt", "par", "trk")},
            batch_ms={k: 1000 * a[k] / nb for k in ("on", "trt", "par", "trk")},
            ort_batch=a["b"] / nb, inf_orani=a["inf"] / nb, nb=int(a["nb"]),
            dec_dol=[d / SURE for d in dec_busy],
        )


# ------------------------------------------------------------------ bölümler
def bolumA():
    baslik("A. Elle örnek: kapasite, yük ve kayıp; IoU izleyici")
    N, f, B, Tb = 8, 30, 4, 22.7e-3
    lam = N * f
    C = B / Tb
    rho = lam / C
    kayip = max(0.0, 1 - 1 / rho)
    print(f"Talep λ = N·f = {N}·{f} = {lam} kare/s; batch B = {B}; batch süresi T_b = {Tb * 1000:.1f} ms (Ders 0025, E: k = 0)")
    print(f"Kapasite C = B/T_b = {B}/{Tb:.4f} = {C:.1f} kare/s; yük ρ = λ/C = {rho:.3f}; kayıp = 1 - 1/ρ = {kayip:.3f}")
    print(f"Çıkış = min(λ, C) = {min(lam, C):.1f} kare/s; akış başına {min(lam, C) / N:.2f} kare/s; dolu kuyrukta bekleme = Q_max/C = {QMAX}/{C:.1f} = {1000 * QMAX / C:.1f} ms")
    print("Birim denetimi: T_b = 22,7 ms ve B = 4 -> kare başına hizmet süresi 5,675 ms; 240 kare/s · 5,675 ms = 1,362 (ρ ile aynı)")
    iz = IzleyiciIoU()
    a0, a1 = [100, 100, 200, 200], [110, 100, 210, 200]
    iz.guncelle([a0], [0])
    iz.guncelle([a1], [0])
    t = iz.iz[0]
    print(f"İzleyici, kare 0: kutu {a0}; kare 1: {a1} -> hız = (son - önceki)/aralık = {t['hiz'].tolist()}")
    iz.guncelle()
    print(f"  kare 2 (çıkarım yok, aralık = 1): tahmin kutusu {t['kutu'].tolist()}")
    yeni = [131, 100, 231, 200]
    tahmin = (t["kutu"] + t["hiz"]).tolist()
    m = iou_matris([tahmin], [yeni])[0, 0]
    iz.guncelle([yeni], [0])
    print(f"  kare 3 (çıkarım): tahmin {tahmin}; ölçüm {yeni}; kesişim genişliği 99 x 100 = 9900; birleşim 20000 - 9900 = 10100; "
          f"IoU = {m:.4f} (>= 0,3: eşleşir); yeni hız = (131 - 110)/2 = {t['hiz'][0]:.2f}; iz sayısı {len(iz.iz)}, kimlik {t['id']}")
    return rho


def int8_uyum(m16, m8, etiket):
    baslik("B. INT8 ve FP16 çıktı uyumu (FP16 başvuru); C. motor tek başına")
    kareler = m25.kareler_oku(300)[::5]                               # 60 kare
    esles = n16 = n8 = 0
    dc = []
    for i in range(0, len(kareler), 4):
        nv = torch.from_numpy(np.stack(kareler[i:i + 4])).cuda()
        x = m25.onisle(nv)
        y16, y8 = m16.cikarim(x).clone(), m8.cikarim(x).clone()
        for j in range(x.shape[0]):
            d16, d8 = m25.cozumle(y16[j]).tolist(), m25.cozumle(y8[j]).tolist()
            n16 += len(d16)
            n8 += len(d8)
            if d16 and d8:
                m = iou_matris([d[:4] for d in d16], [d[:4] for d in d8])
                kul16, kul8 = set(), set()
                for idx in np.dstack(np.unravel_index(np.argsort(-m, axis=None), m.shape))[0]:
                    a, b = int(idx[0]), int(idx[1])
                    if m[a, b] < 0.5:
                        break
                    if a in kul16 or b in kul8 or d16[a][5] != d8[b][5]:
                        continue
                    kul16.add(a)
                    kul8.add(b)
                    dc.append(abs(d16[a][4] - d8[b][4]))
                esles += len(kul16)
    print(f"{len(kareler)} kare (her 5. kare; 100 görüntünün tamamı kalibrasyonda da vardı: genelleme kanıtı DEĞİL)")
    print(f"FP16 {n16} nesne, INT8 {n8} nesne; eşleşen (aynı sınıf, IoU >= 0,5) {esles}; "
          f"eşleşen / FP16 = {esles / n16:.3f}; eşleşen / INT8 = {esles / n8:.3f}; eşleşenlerde ort. |Δ güven| = {np.mean(dc):.4f}")
    res = {}
    for ad, mo in (("FP16", m16), ("INT8", m8)):
        for b in (1, 4):
            xx, yy = mo.hazirla(b)

            def kos():
                mo.ctx.execute_async_v3(mo.akis.cuda_stream)
            for _ in range(20):
                kos()
            mo.akis.synchronize()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record(mo.akis)
            for _ in range(200):
                kos()
            e1.record(mo.akis)
            mo.akis.synchronize()
            ms = e0.elapsed_time(e1) / 200
            res[(ad, b)] = ms
            print(f"yalnız TensorRT {ad}, girdi {mo.tip}, batch {b}: {ms:.3f} ms/batch ({1000 * b / ms:.0f} kare/s)")
    return res


def yaz_satir(r):
    ak = r["akis"]
    ad = f"{r['n']:2d} {r['motor']:>4s} {r['aralik']} {'3a' if r['asamali'] else '1a'}"
    print(f"{ad}  {r['toplam']:6.1f}  {min(ak):5.1f}/{max(ak):5.1f}  {r['gpu']:4.0f} {r['dec']:4.0f}  {r['bellek'] - r['base_mem']:6.0f} {r['torch_mb']:5.0f}  "
          f"{r['p50']:6.0f}/{r['p95']:<6.0f} {100 * r['kayip']:5.1f}  {100 * sum(r['ana_dol'].values()):5.0f} {100 * st.mean(r['dec_dol']):4.1f}  "
          f"{r['ort_batch']:4.2f} {r['batch_ms']['on']:5.1f} {r['batch_ms']['trt']:5.1f} {r['batch_ms']['par']:5.1f} {r['batch_ms']['trk']:5.2f}")


def bolumD(motorlar, etiket, izle):
    baslik("D. Canlı hızlı (30 kare/s) kaynaklı çok akışlı hat")
    print(f"Kaynak: yerel dosya, kamera saati {FPS} kare/s, akış başına NVDEC (h264_cuvid) iş parçacığı, 16 akışta 4 video x 4 farklı faz; "
          f"batch {BATCH}, batched-push-timeout {TIMEOUT_MS} ms, kaynak kuyruğu {QMAX} kare (dolunca yeni kare atılır); izleyici: basit IoU.")
    print(f"Ölçüm: {ISINMA:.0f} s ısınma + {SURE:.0f} s pencere; 1a = tek iş parçacığı (ardışık), 3a = üç aşamalı (kuyruklu).")
    # taban çizgisi: bizim işimiz yokken GPU
    t0 = time.perf_counter()
    time.sleep(4.0)
    tb = izle.pencere(t0, time.perf_counter())
    print(f"Taban (hat çalışmıyor, başka süreçler açık): GPU %{tb['gpu']:.0f}, NVDEC %{tb['dec']:.0f}, bellek {tb['bellek']:.0f} MB, güç {tb['guc']:.0f} W ({tb['n']} örnek)")
    kos = [(4, "fp16", 0, False), (4, "fp16", 1, False), (4, "int8", 0, False), (4, "int8", 1, False),
           (8, "fp16", 0, False), (8, "fp16", 1, False), (8, "int8", 1, False),
           (16, "fp16", 0, False), (16, "fp16", 1, False), (16, "int8", 1, False),
           (8, "fp16", 0, True), (16, "fp16", 1, True), (16, "int8", 1, True)]
    print("n motor k mod  topFPS  akış min/maks  GPU% DEC%  bellekΔMB torchMB  gecikme p50/p95 ms  kayıp%  ana%  dec%  ort.B  ms/batch: ön  TRT  çöz  takip")
    sonuc = []
    for n, mo, k, asamali in kos:
        h = Hat(motorlar[mo], etiket, n, k, asamali)
        h.motor_adi = mo
        r = h.kos(izle)
        r["base_mem"], r["base_gpu"] = tb["bellek"], tb["gpu"]
        r["motor"] = mo
        sonuc.append(r)
        yaz_satir(r)
    SONUC.write_text(json.dumps(dict(taban=tb, kosular=sonuc)), encoding="utf-8")
    print("Not: 'ana%' ana (aşama) iş parçacıklarının toplam doluluğudur; 3a'da toplam 100'ü aşabilir. 'dec%' kod çözme iş parçacıklarının ortalama doluluğu.")
    print("Not: GPU% nvidia-smi'nin tüm GPU'yu gösteren değeridir; taban çizgisi başka süreçlerden gelir (yukarıda). Bellek Δ = tepe memory.used - taban (±1 GB oynar).")
    return sonuc, tb


def bul(sonuc, n, mo, k, asamali=False):
    for r in sonuc:
        if (r["n"], r["motor"], r["aralik"], r["asamali"]) == (n, mo, k, asamali):
            return r


def bolumE(sonuc):
    baslik("E. Gecikme ayrıştırması (medyan, ms): kod çözme + yayın | kuyruk + batch bekleme | işlem")
    for n, mo, k, a in [(4, "fp16", 0, False), (4, "fp16", 1, False), (4, "int8", 1, False), (8, "fp16", 0, False), (16, "fp16", 0, False), (16, "fp16", 1, True)]:
        r = bul(sonuc, n, mo, k, a)
        print(f"n={n:2d} {mo} k={k} {'3a' if a else '1a'}: {r['p50_dec']:5.1f} + {r['p50_bek']:5.1f} + {r['p50_isl']:5.1f} (medyan toplamı ~ {r['p50_dec'] + r['p50_bek'] + r['p50_isl']:5.1f}); "
              f"uçtan uca p50 {r['p50']:.0f}, p95 {r['p95']:.0f}")
    print("Dolu kuyruk: Little yasası ile bekleme ~ Q_max / çıkış hızı (Q_max = %d kare); ölçülen 'kuyruk + batch bekleme' medyanı ile karşılaştırma:" % QMAX)
    for r in sonuc:
        if not r["asamali"] and r["n"] >= 8 and r["kayip"] > 0.05:
            print(f"  n={r['n']:2d} {r['motor']} k={r['aralik']}: Q_max/çıkış = {QMAX}/{r['toplam']:.1f} = {1000 * QMAX / r['toplam']:6.1f} ms; ölçülen {r['p50_bek']:6.1f} ms")
    print("Gecikme tanımı: çıktı zamanı - kamera saatindeki kare zamanı (paketin 'geldiği' an). Ekrana basılı saat yöntemi bu makinede uygulanmadı (kaynak dosya).")


def bolumF(sonuc):
    baslik("F. Model: N = 4 aşama süreleri ile N = 8 ve 16 için yük ve kayıp tahmini (ölçümden bağımsız)")
    print("ρ = λ·T_b/B_ort; kayıp tahmini = max(0, 1 - 1/ρ); 3a kapasite tahmini = B/max(aşama süresi) (GIL ve GPU çekişmesi yok sayılır)")
    print("motor k   n   λ     T_b(N=4) ms   ρ     tahmin kayıp%  ölçülen kayıp%   | 3a tahmin kare/s  3a ölçülen kare/s")
    for mo, k in [("fp16", 0), ("fp16", 1), ("int8", 1)]:
        r4 = bul(sonuc, 4, mo, k)
        tb = sum(r4["batch_ms"].values())
        stage_max = max(r4["batch_ms"]["on"], r4["batch_ms"]["trt"], r4["batch_ms"]["par"] + r4["batch_ms"]["trk"])
        for n in (8, 16):
            r = bul(sonuc, n, mo, k)
            if r is None:
                continue
            lam = n * FPS
            rho = lam * tb / 1000 / r4["ort_batch"]
            tah = max(0.0, 1 - 1 / rho)
            ra = bul(sonuc, n, mo, k, True)
            s3 = ""
            if ra is not None:
                kap = 1000 * r4["ort_batch"] / stage_max
                s3 = f"| {min(lam, kap):9.1f} {ra['toplam']:19.1f}"
            print(f"{mo:>4s} {k}  {n:2d}  {lam:4d}  {tb:9.2f}   {rho:5.2f}  {100 * tah:9.1f}  {100 * r['kayip']:13.1f}   {s3}")
    r = bul(sonuc, 4, "fp16", 0)
    print(f"N = 4, FP16, k = 0: ana iş parçacığı doluluğu {100 * sum(r['ana_dol'].values()):.0f} % ; ρ = {4 * FPS * sum(r['batch_ms'].values()) / 1000 / r['ort_batch']:.3f} (tahmin) - doluluk ile aynı olmalı")
    print("Koşu içi tutarlılık (doymuş koşularda): C = B_ort/T_b aynı koşunun kendi aşama sürelerinden; ölçülen çıkışla karşılaştır")
    print("n  motor k   λ    T_b(koşu) ms   C=B/T_b   ölçülen çıkış   kayıp tahmini%  ölçülen kayıp%")
    for r in sonuc:
        if r["asamali"] or r["n"] < 8 or r["kayip"] < 0.01:
            continue
        tb = sum(r["batch_ms"].values())
        C = 1000 * r["ort_batch"] / tb
        lam = r["n"] * FPS
        print(f"{r['n']:2d} {r['motor']:>4s} {r['aralik']} {lam:5d}  {tb:9.2f}   {C:8.1f}   {r['toplam']:11.1f}     {100 * max(0, 1 - C / lam):9.1f}    {100 * r['kayip']:11.1f}")
    xs = np.array([r["n"] for r in sonuc if not r["asamali"]], float)
    ys = np.array([r["bellek"] - r["base_mem"] for r in sonuc if not r["asamali"]], float)
    egim, kesim = np.polyfit(xs, ys, 1)
    sapma = float(np.std(ys - (kesim + egim * xs)))
    print(f"GPU belleği (nvidia-smi, taban çıkarılmış) ~ a + b·N: a = {kesim:.0f} MB, b = {egim:.0f} MB/akış (10 tek iş parçacıklı koşu; artık std {sapma:.0f} MB); "
          f"torch ayırması (motor + tamponlar) tüm koşularda {min(r['torch_mb'] for r in sonuc):.0f}-{max(r['torch_mb'] for r in sonuc):.0f} MB")


def bolumG(sonuc):
    baslik("G. Darboğaz: aşama doluluğu (%) ve NVDEC; N = 4, 8, 16 (tek iş parçacığı, FP16)")
    print("n  k  λ     ön işlem  TensorRT  çözümleyici  izleyici | kod çözme (ort/maks iş parçacığı)  NVDEC%(nvidia-smi)  ima edilen NVDEC kapasitesi kare/s  darboğaz")
    for k in (0, 1):
        for n in (4, 8, 16):
            r = bul(sonuc, n, "fp16", k)
            d = r["ana_dol"]
            ad = {"on": "ön işlem", "trt": "TensorRT", "par": "çözümleyici", "trk": "izleyici"}
            en = max(d, key=d.get)
            ana = sum(d.values())
            dd = r["dec_dol"]
            nvdec_kap = n * FPS / (max(r["dec"], 0.5) / 100)
            kar = f"ana iş parçacığı doymuş ({ad[en]} en büyük pay)" if ana > 0.95 else "doymuş aşama yok"
            print(f"{n:2d} {k}  {n * FPS:3d}  {100 * d['on']:7.1f} {100 * d['trt']:9.1f} {100 * d['par']:11.1f} {100 * d['trk']:9.1f}   | {100 * st.mean(dd):5.1f}/{100 * max(dd):5.1f}"
                  f"                      {r['dec']:5.0f}                 {nvdec_kap:8.0f}      {kar}")
    print("İma edilen NVDEC kapasitesi = kod çözülen kare/s (30·N: atılan kareler de çözülür) / (NVDEC % / 100); doğrusal bir ilişki varsayar. Ders 0025'in 1020,7 kare/s tavanı ana belleğe kopya ve iş parçacığı sınırlıdır, NVDEC kapasitesi değildir.")


def bolumH(sonuc, ms):
    baslik("H. FP16 -> INT8 kazancı: Amdahl denetimi (N = 4, k = 0) ve ölçüm gürültüsü")
    a, b = bul(sonuc, 4, "fp16", 0), bul(sonuc, 4, "int8", 0)
    ta, tb = sum(a["batch_ms"].values()), sum(b["batch_ms"].values())
    f = a["batch_ms"]["trt"] / ta
    s = a["batch_ms"]["trt"] / b["batch_ms"]["trt"]
    print(f"Hat içinde TensorRT payı f = {a['batch_ms']['trt']:.2f}/{ta:.2f} = {f:.3f}; hat içi TensorRT hızlanması s = {a['batch_ms']['trt']:.2f}/{b['batch_ms']['trt']:.2f} = {s:.2f}")
    print(f"Amdahl: 1/((1 - f) + f/s) = {1 / ((1 - f) + f / s):.3f}; ölçülen T_b oranı = {ta:.2f}/{tb:.2f} = {ta / tb:.3f}; "
          f"yalnız motor (batch 4, ayrı ölçüm): {ms[('FP16', 4)]:.3f}/{ms[('INT8', 4)]:.3f} = {ms[('FP16', 4)] / ms[('INT8', 4)]:.2f}")
    print("Değişmeyen aşamaların çıkarım batch'i başına süresi (ms): her iki motorda aynı kod koşar, fark gürültüdür (ya da çıktıya bağlı çözümleyici yükü)")
    print("n motor k    ön işlem   çözümleyici   TensorRT")
    farklar = []
    for r in sonuc:
        if r["asamali"] or r["n"] != 4:
            continue
        o = r["inf_orani"]
        print(f"{r['n']:1d} {r['motor']:>4s} {r['aralik']}    {r['batch_ms']['on'] / o:7.2f}   {r['batch_ms']['par'] / o:10.2f}   {r['batch_ms']['trt'] / o:8.2f}")
    on = [r["batch_ms"]["on"] / r["inf_orani"] for r in sonuc if not r["asamali"] and r["n"] == 4]
    print(f"Ön işlem (aynı kod, aynı iş) 4 koşuda en küçük {min(on):.2f}, en büyük {max(on):.2f} ms: yayılım %{100 * (max(on) / min(on) - 1):.0f}")
    print(f"Toplam FPS (30 kare/s kaynakta tavan 120): FP16 {a['toplam']:.1f}, INT8 {b['toplam']:.1f} (doymamış hatta FPS motora bağlı değildir; kazanç boş zamandadır)")


def metinler():
    baslik("I. Yapılandırma ve komutlar (DeepStream, GStreamer, nsys, Jetson BU MAKİNEDE ÇALIŞTIRILMADI)")
    print("""--- config_infer_yolo11n_int8.txt (fark: FP16 dosyasından; çalıştırılmadı) ---
network-mode=1
int8-calib-file=yolo11n_calib.table
model-engine-file=yolo11n.onnx_b4_gpu0_int8.engine
interval=1
--- deepstream_app_config.txt (dört RTSP; çalıştırılmadı) ---
[source0]
enable=1
type=4
uri=rtsp://KAMERA1/akis
num-sources=1
latency=200
rtsp-reconnect-interval-sec=5
[streammux]
batch-size=4
batched-push-timeout=33333
width=1920
height=1080
live-source=1
nvbuf-memory-type=0
--- nsys (çalıştırılmadı; Linux/Jetson) ---
nsys profile -t cuda,nvtx,osrt -s none --cuda-memory-usage=true -d 30 -o dort_akis deepstream-app -c deepstream_app_config.txt
nsys stats --report cuda_gpu_kern_sum,nvtx_pushpop_sum dort_akis.nsys-rep
--- nvidia-smi dmon (çalıştırılmadı; Linux) ---
nvidia-smi dmon -s um -d 1 -o T -f dmon_dort_akis.log
--- Jetson (çalıştırılmadı) ---
sudo tegrastats --interval 1000 --logfile tegrastats.log""")


def asama_olc():
    t_basla = time.perf_counter()
    izle = Izle()
    time.sleep(1.0)
    print(f"torch {torch.__version__}, PyAV {av.__version__}, GPU {torch.cuda.get_device_name(0)}, sürücü "
          + subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
          + f", Python {sys.version.split()[0]}")
    import tensorrt as trt
    print(f"TensorRT {trt.__version__}; DeepStream/GStreamer/Jetson/nsys yok; kaynaklar yerel dosya (RTSP değil)")
    from ultralytics import YOLO
    adlar = YOLO(str(m25.YOLO_PT)).names
    etiket = [adlar[i] for i in range(len(adlar))]
    bolumA()
    m16, m8 = motor_ac(trt, PLAN16), motor_ac(trt, PLAN8)
    ms = int8_uyum(m16, m8, etiket)
    sonuc, tb = bolumD({"fp16": m16, "int8": m8}, etiket, izle)
    bolumE(sonuc)
    bolumF(sonuc)
    bolumG(sonuc)
    bolumH(sonuc, ms)
    metinler()
    izle.kapat()
    with open(CIKTI / "0026_izleme.csv", "w", encoding="utf-8") as f:
        f.write("zaman_s,gpu_yuzde,nvdec_yuzde,bellek_mb,guc_w\n")
        t0 = izle.ornek[0][0]
        for o in izle.ornek:
            f.write(f"{o[0] - t0:.2f},{o[1]:.0f},{o[2]:.0f},{o[3]:.0f},{o[4]:.1f}\n")
    print(f"İzleme kaydı: cikti/0026_izleme.csv ({len(izle.ornek)} örnek, 0,5 s aralık)")
    print(f"[toplam {time.perf_counter() - t_basla:.0f} sn; tepe GPU belleği (torch) {torch.cuda.max_memory_allocated() / 2 ** 20:.0f} MB]")


def asama_profil():
    from torch.profiler import ProfilerActivity, profile, record_function
    import tensorrt as trt
    baslik("J. torch.profiler: batch 4, FP16 motor (nsys yerine; nsys bu makinede yok)")
    m16 = motor_ac(trt, PLAN16)
    kareler = m25.kareler_oku(8)
    nv = torch.from_numpy(np.stack(kareler[:4])).cuda()
    from ultralytics import YOLO
    adlar = YOLO(str(m25.YOLO_PT)).names
    etiket = [adlar[i] for i in range(len(adlar))]

    def adim():
        with record_function("on_isleme"):
            x = m25.onisle(nv)
            torch.cuda.synchronize()
        with record_function("tensorrt"):
            y = m16.cikarim(x)
        with record_function("cozumleyici"):
            for j in range(4):
                m25.meta_yap(0, 0, m25.cozumle(y[j]), etiket)
    for _ in range(10):
        adim()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(20):
        adim()
    duvar = (time.perf_counter() - t) / 20 * 1000
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
        for _ in range(20):
            adim()
        torch.cuda.synchronize()
    ka = p.key_averages()
    print(f"Adım başına duvar süresi (profilsiz) {duvar:.2f} ms")
    etk = ("on_isleme", "tensorrt", "cozumleyici")
    for ad in etk:
        for a in ka:
            if a.key == ad and a.cpu_time_total > 0:
                print(f"  etiket {ad:12s}: CPU süresi {a.cpu_time_total / 20 / 1000:6.2f} ms/adım (iç içe çağrılar dahil)")
    gpu = [a for a in ka if a.key not in etk and not a.key.startswith(("aten::", "cuda", "cu")) and a.device_time_total > 0]
    gpu.sort(key=lambda a: -a.device_time_total)
    top = sum(a.device_time_total for a in gpu) / 20 / 1000
    print(f"GPU'da çalışan çekirdek ve kopya türü {len(gpu)} (aten:: işlemleri çift sayılmasın diye çıkarıldı); toplam GPU süresi {top:.2f} ms/adım (duvar süresinin %{100 * top / duvar:.0f}'i)")
    for a in gpu[:8]:
        print(f"  {a.device_time_total / 20 / 1000:6.3f} ms/adım  x{a.count // 20:<4d} {a.key[:70]}")


def asama_sekil():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = json.loads(SONUC.read_text(encoding="utf-8"))
    ks = d["kosular"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for mo, k, c in [("fp16", 0, "tab:blue"), ("fp16", 1, "tab:orange"), ("int8", 1, "tab:green")]:
        xs = [r for r in ks if r["motor"] == mo and r["aralik"] == k and not r["asamali"]]
        ax[0].plot([r["n"] for r in xs], [r["toplam"] for r in xs], "o-", color=c, label=f"{mo} k={k}")
        ax[1].plot([r["n"] for r in xs], [100 * r["kayip"] for r in xs], "o-", color=c, label=f"{mo} k={k}")
    ax[0].plot([4, 8, 16], [120, 240, 480], "k--", label="talep 30·N")
    ax[0].set_xlabel("akış sayısı N")
    ax[0].set_ylabel("toplam kare/s")
    ax[1].set_xlabel("akış sayısı N")
    ax[1].set_ylabel("kare kaybı %")
    ax[0].legend()
    fig.tight_layout()
    fig.savefig(CIKTI / "0026_olcekleme.png", dpi=110)
    print("PNG yazıldı: cikti/0026_olcekleme.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--asama", required=True, choices=["hazirla", "olc", "profil", "sekil"])
    a = ap.parse_args()
    {"hazirla": asama_hazirla, "olc": asama_olc, "profil": asama_profil, "sekil": asama_sekil}[a.asama]()
```

#### Çıktı

```
torch 2.15.0+cu132, PyAV 19.0.2, GPU NVIDIA GeForce RTX 5070 Ti
TensorRT 11.5.0.63; video 10.3 MB (300 kare, 1080p, H.264, 30 kare/s)
FP16: ONNX 5.3 MB; plan 7.4 MB; plan önbellekten (Ders 0025'ten kopya)
INT8: ModelOpt Q/DQ (yöntem max, 100 kare kalibrasyon, kalan katmanlar FP16); ONNX 5.7 MB; QuantizeLinear 189, DequantizeLinear 189, Conv 88; nicemleme 17 s
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv activation scales to fp32.
[12/03/2026-16:09:00] [TRT] [W]  (foreignNode) Converting conv weight scales to fp32.
INT8 plan 5.9 MB; derleme 72 s
[hazırlık 97 sn]
torch 2.15.0+cu132, PyAV 19.0.2, GPU NVIDIA GeForce RTX 5070 Ti, sürücü 621.14, Python 3.12.10
TensorRT 11.5.0.63; DeepStream/GStreamer/Jetson/nsys yok; kaynaklar yerel dosya (RTSP değil)
=== A. Elle örnek: kapasite, yük ve kayıp; IoU izleyici ===
Talep λ = N·f = 8·30 = 240 kare/s; batch B = 4; batch süresi T_b = 22.7 ms (Ders 0025, E: k = 0)
Kapasite C = B/T_b = 4/0.0227 = 176.2 kare/s; yük ρ = λ/C = 1.362; kayıp = 1 - 1/ρ = 0.266
Çıkış = min(λ, C) = 176.2 kare/s; akış başına 22.03 kare/s; dolu kuyrukta bekleme = Q_max/C = 16/176.2 = 90.8 ms
Birim denetimi: T_b = 22,7 ms ve B = 4 -> kare başına hizmet süresi 5,675 ms; 240 kare/s · 5,675 ms = 1,362 (ρ ile aynı)
İzleyici, kare 0: kutu [100, 100, 200, 200]; kare 1: [110, 100, 210, 200] -> hız = (son - önceki)/aralık = [10.0, 0.0, 10.0, 0.0]
  kare 2 (çıkarım yok, aralık = 1): tahmin kutusu [120.0, 100.0, 220.0, 200.0]
  kare 3 (çıkarım): tahmin [130.0, 100.0, 230.0, 200.0]; ölçüm [131, 100, 231, 200]; kesişim genişliği 99 x 100 = 9900; birleşim 20000 - 9900 = 10100; IoU = 0.9802 (>= 0,3: eşleşir); yeni hız = (131 - 110)/2 = 10.50; iz sayısı 1, kimlik 0
[12/03/2026-16:28:44] [TRT] [W] WARNING The logger passed into createInferRuntime differs from one already registered for an existing builder, runtime, or refitter. So the current new logger is ignored, and TensorRT will use the existing one which is returned by nvinfer1::getLogger() instead.
=== B. INT8 ve FP16 çıktı uyumu (FP16 başvuru); C. motor tek başına ===
60 kare (her 5. kare; 100 görüntünün tamamı kalibrasyonda da vardı: genelleme kanıtı DEĞİL)
FP16 278 nesne, INT8 276 nesne; eşleşen (aynı sınıf, IoU >= 0,5) 255; eşleşen / FP16 = 0.917; eşleşen / INT8 = 0.924; eşleşenlerde ort. |Δ güven| = 0.0526
yalnız TensorRT FP16, girdi torch.float16, batch 1: 6.078 ms/batch (165 kare/s)
yalnız TensorRT FP16, girdi torch.float16, batch 4: 5.982 ms/batch (669 kare/s)
yalnız TensorRT INT8, girdi torch.float32, batch 1: 5.768 ms/batch (173 kare/s)
yalnız TensorRT INT8, girdi torch.float32, batch 4: 5.699 ms/batch (702 kare/s)
=== D. Canlı hızlı (30 kare/s) kaynaklı çok akışlı hat ===
Kaynak: yerel dosya, kamera saati 30 kare/s, akış başına NVDEC (h264_cuvid) iş parçacığı, 16 akışta 4 video x 4 farklı faz; batch 4, batched-push-timeout 40 ms, kaynak kuyruğu 16 kare (dolunca yeni kare atılır); izleyici: basit IoU.
Ölçüm: 2 s ısınma + 10 s pencere; 1a = tek iş parçacığı (ardışık), 3a = üç aşamalı (kuyruklu).
Taban (hat çalışmıyor, başka süreçler açık): GPU %53, NVDEC %0, bellek 7077 MB, güç 101 W (8 örnek)
n motor k mod  topFPS  akış min/maks  GPU% DEC%  bellekΔMB torchMB  gecikme p50/p95 ms  kayıp%  ana%  dec%  ort.B  ms/batch: ön  TRT  çöz  takip
 4 fp16 0 1a   117.4   29.3/ 29.4    66    5    1120   214     184/315      2.2     81  6.2  4.00   9.9   7.5   9.4  0.76
 4 fp16 1 1a   120.0   30.0/ 30.0    62    5     920   204     163/196      0.0     42  5.9  4.00   5.2   3.9   4.6  0.48
 4 int8 0 1a   120.0   30.0/ 30.0    63    5     669   223     175/211      0.0     73  6.0  4.00   9.5   6.6   7.4  0.82
 4 int8 1 1a   120.0   30.0/ 30.0    63    5    1247   214     165/197      0.0     42  6.3  4.00   5.3   3.9   4.3  0.48
 8 fp16 0 1a   142.2   12.9/ 22.6    71   11    2017   214     266/302     40.8     98  7.6  4.00   9.1   7.8  10.1  0.66
 8 fp16 1 1a   239.3   29.9/ 30.0    72   11    2077   204     168/194      0.3     89  7.6  4.00   4.8   4.3   5.4  0.36
 8 int8 1 1a   240.0   30.0/ 30.0    71   11    1956   214     160/177      0.0     78  7.6  4.00   4.4   3.9   4.3  0.34
16 fp16 0 1a   120.8    2.2/ 12.6    71   21    3897   214     295/329     74.8     98  8.9  4.00  10.5   8.4  12.7  0.77
16 fp16 1 1a   237.6   10.0/ 20.1    72   21    3692   204     211/242     50.5     96  8.9  4.00   5.1   4.1   6.6  0.46
16 int8 1 1a   257.4   11.4/ 20.8    71   22    3939   214     205/232     46.4     96  8.8  4.00   5.2   3.9   5.4  0.44
 8 fp16 0 3a   186.7   20.0/ 26.6    77   10    2043   235     312/360     22.2    270  8.4  4.00  21.1  16.5  19.7  0.83
16 fp16 1 3a   287.2   12.2/ 23.1    72   23    4024   216     266/310     40.2    215 10.0  4.00  10.3   6.5  12.4  0.81
16 int8 1 3a   400.1   22.3/ 27.8    76   24    4177   223     203/236     16.6    230  9.8  4.00  10.0   5.7   6.9  0.46
Not: 'ana%' ana (aşama) iş parçacıklarının toplam doluluğudur; 3a'da toplam 100'ü aşabilir. 'dec%' kod çözme iş parçacıklarının ortalama doluluğu.
Not: GPU% nvidia-smi'nin tüm GPU'yu gösteren değeridir; taban çizgisi başka süreçlerden gelir (yukarıda). Bellek Δ = tepe memory.used - taban (±1 GB oynar).
=== E. Gecikme ayrıştırması (medyan, ms): kod çözme + yayın | kuyruk + batch bekleme | işlem ===
n= 4 fp16 k=0 1a: 135.7 +  21.9 +  26.1 (medyan toplamı ~ 183.8); uçtan uca p50 184, p95 315
n= 4 fp16 k=1 1a: 135.6 +  14.1 +   6.2 (medyan toplamı ~ 155.9); uçtan uca p50 163, p95 196
n= 4 int8 k=1 1a: 135.8 +  18.8 +   6.2 (medyan toplamı ~ 160.7); uçtan uca p50 165, p95 197
n= 8 fp16 k=0 1a: 136.2 + 102.2 +  26.7 (medyan toplamı ~ 265.2); uçtan uca p50 266, p95 302
n=16 fp16 k=0 1a: 136.8 + 125.5 +  31.4 (medyan toplamı ~ 293.7); uçtan uca p50 295, p95 329
n=16 fp16 k=1 3a: 137.0 +  46.2 +  82.3 (medyan toplamı ~ 265.5); uçtan uca p50 266, p95 310
Dolu kuyruk: Little yasası ile bekleme ~ Q_max / çıkış hızı (Q_max = 16 kare); ölçülen 'kuyruk + batch bekleme' medyanı ile karşılaştırma:
  n= 8 fp16 k=0: Q_max/çıkış = 16/142.2 =  112.5 ms; ölçülen  102.2 ms
  n=16 fp16 k=0: Q_max/çıkış = 16/120.8 =  132.5 ms; ölçülen  125.5 ms
  n=16 fp16 k=1: Q_max/çıkış = 16/237.6 =   67.3 ms; ölçülen   57.4 ms
  n=16 int8 k=1: Q_max/çıkış = 16/257.4 =   62.2 ms; ölçülen   53.1 ms
Gecikme tanımı: çıktı zamanı - kamera saatindeki kare zamanı (paketin 'geldiği' an). Ekrana basılı saat yöntemi bu makinede uygulanmadı (kaynak dosya).
=== F. Model: N = 4 aşama süreleri ile N = 8 ve 16 için yük ve kayıp tahmini (ölçümden bağımsız) ===
ρ = λ·T_b/B_ort; kayıp tahmini = max(0, 1 - 1/ρ); 3a kapasite tahmini = B/max(aşama süresi) (GIL ve GPU çekişmesi yok sayılır)
motor k   n   λ     T_b(N=4) ms   ρ     tahmin kayıp%  ölçülen kayıp%   | 3a tahmin kare/s  3a ölçülen kare/s
fp16 0   8   240      27.53    1.65       39.5           40.8   |     240.0               186.7
fp16 0  16   480      27.53    3.30       69.7           74.8   
fp16 1   8   240      14.13    0.85        0.0            0.3   
fp16 1  16   480      14.13    1.70       41.0           50.5   |     480.0               287.2
int8 1   8   240      13.89    0.83        0.0            0.0   
int8 1  16   480      13.89    1.67       40.0           46.4   |     480.0               400.1
N = 4, FP16, k = 0: ana iş parçacığı doluluğu 81 % ; ρ = 0.826 (tahmin) - doluluk ile aynı olmalı
Koşu içi tutarlılık (doymuş koşularda): C = B_ort/T_b aynı koşunun kendi aşama sürelerinden; ölçülen çıkışla karşılaştır
n  motor k   λ    T_b(koşu) ms   C=B/T_b   ölçülen çıkış   kayıp tahmini%  ölçülen kayıp%
 8 fp16 0   240      27.57      145.1         142.2          39.5           40.8
16 fp16 0   480      32.49      123.1         120.8          74.4           74.8
16 fp16 1   480      16.24      246.3         237.6          48.7           50.5
16 int8 1   480      14.94      267.7         257.4          44.2           46.4
GPU belleği (nvidia-smi, taban çıkarılmış) ~ a + b·N: a = 67 MB, b = 237 MB/akış (10 tek iş parçacıklı koşu; artık std 157 MB); torch ayırması (motor + tamponlar) tüm koşularda 204-235 MB
=== G. Darboğaz: aşama doluluğu (%) ve NVDEC; N = 4, 8, 16 (tek iş parçacığı, FP16) ===
n  k  λ     ön işlem  TensorRT  çözümleyici  izleyici | kod çözme (ort/maks iş parçacığı)  NVDEC%(nvidia-smi)  ima edilen NVDEC kapasitesi kare/s  darboğaz
 4 0  120     29.0      22.0        27.7       2.2   |   6.2/  6.4                          5                     2257      doymuş aşama yok
 8 0  240     32.1      27.5        35.8       2.3   |   7.6/ 10.1                         11                     2280      ana iş parçacığı doymuş (çözümleyici en büyük pay)
16 0  480     31.7      25.4        38.3       2.3   |   8.9/ 13.4                         21                     2302      ana iş parçacığı doymuş (çözümleyici en büyük pay)
 4 1  120     15.4      11.6        13.8       1.4   |   5.9/  6.0                          5                     2303      doymuş aşama yok
 8 1  240     28.7      25.9        32.2       2.2   |   7.6/ 10.2                         11                     2222      doymuş aşama yok
16 1  480     30.3      24.4        39.0       2.7   |   8.9/ 13.3                         21                     2291      ana iş parçacığı doymuş (çözümleyici en büyük pay)
İma edilen NVDEC kapasitesi = kod çözülen kare/s (30·N: atılan kareler de çözülür) / (NVDEC % / 100); doğrusal bir ilişki varsayar. Ders 0025'in 1020,7 kare/s tavanı ana belleğe kopya ve iş parçacığı sınırlıdır, NVDEC kapasitesi değildir.
=== H. FP16 -> INT8 kazancı: Amdahl denetimi (N = 4, k = 0) ve ölçüm gürültüsü ===
Hat içinde TensorRT payı f = 7.49/27.53 = 0.272; hat içi TensorRT hızlanması s = 7.49/6.58 = 1.14
Amdahl: 1/((1 - f) + f/s) = 1.034; ölçülen T_b oranı = 27.53/24.35 = 1.131; yalnız motor (batch 4, ayrı ölçüm): 5.982/5.699 = 1.05
Değişmeyen aşamaların çıkarım batch'i başına süresi (ms): her iki motorda aynı kod koşar, fark gürültüdür (ya da çıktıya bağlı çözümleyici yükü)
n motor k    ön işlem   çözümleyici   TensorRT
4 fp16 0       9.86         9.42       7.49
4 fp16 1      10.35         9.25       7.78
4 int8 0       9.52         7.43       6.58
4 int8 1      10.59         8.51       7.73
Ön işlem (aynı kod, aynı iş) 4 koşuda en küçük 9.52, en büyük 10.59 ms: yayılım %11
Toplam FPS (30 kare/s kaynakta tavan 120): FP16 117.4, INT8 120.0 (doymamış hatta FPS motora bağlı değildir; kazanç boş zamandadır)
=== I. Yapılandırma ve komutlar (DeepStream, GStreamer, nsys, Jetson BU MAKİNEDE ÇALIŞTIRILMADI) ===
--- config_infer_yolo11n_int8.txt (fark: FP16 dosyasından; çalıştırılmadı) ---
network-mode=1
int8-calib-file=yolo11n_calib.table
model-engine-file=yolo11n.onnx_b4_gpu0_int8.engine
interval=1
--- deepstream_app_config.txt (dört RTSP; çalıştırılmadı) ---
[source0]
enable=1
type=4
uri=rtsp://KAMERA1/akis
num-sources=1
latency=200
rtsp-reconnect-interval-sec=5
[streammux]
batch-size=4
batched-push-timeout=33333
width=1920
height=1080
live-source=1
nvbuf-memory-type=0
--- nsys (çalıştırılmadı; Linux/Jetson) ---
nsys profile -t cuda,nvtx,osrt -s none --cuda-memory-usage=true -d 30 -o dort_akis deepstream-app -c deepstream_app_config.txt
nsys stats --report cuda_gpu_kern_sum,nvtx_pushpop_sum dort_akis.nsys-rep
--- nvidia-smi dmon (çalıştırılmadı; Linux) ---
nvidia-smi dmon -s um -d 1 -o T -f dmon_dort_akis.log
--- Jetson (çalıştırılmadı) ---
sudo tegrastats --interval 1000 --logfile tegrastats.log
İzleme kaydı: cikti/0026_izleme.csv (385 örnek, 0,5 s aralık)
[toplam 196 sn; tepe GPU belleği (torch) 223 MB]
=== J. torch.profiler: batch 4, FP16 motor (nsys yerine; nsys bu makinede yok) ===
Adım başına duvar süresi (profilsiz) 17.84 ms
  etiket on_isleme   : CPU süresi   5.22 ms/adım (iç içe çağrılar dahil)
  etiket tensorrt    : CPU süresi   7.58 ms/adım (iç içe çağrılar dahil)
  etiket cozumleyici : CPU süresi  10.36 ms/adım (iç içe çağrılar dahil)
GPU'da çalışan çekirdek ve kopya türü 115 (aten:: işlemleri çift sayılmasın diye çıkarıldı); toplam GPU süresi 3.34 ms/adım (duvar süresinin %19'i)
   0.940 ms/adım  x4    Memcpy DtoH (Device -> Pageable)
   0.212 ms/adım  x16   _ZN2at6native29vectorized_elementwise_kernelILi4ENS0_15CUDAFunctor_add
   0.173 ms/adım  x20   _ZN2at6native29vectorized_elementwise_kernelILi4ENS0_13AUnaryFunctorIf
   0.153 ms/adım  x4    _ZN2at6native40_GLOBAL__N__27eda9f4_8_Shape_cu_85d9f36c30CatArrayBatch
   0.135 ms/adım  x4    _ZN2at6native54_GLOBAL__N__0d204121_21_UpSampleBilinear2d_cu_761054812
   0.122 ms/adım  x20   _ZN2at6native18elementwise_kernelILi128ELi2EZNS0_22gpu_kernel_impl_noc
   0.121 ms/adım  x12   _ZN2at6native29vectorized_elementwise_kernelILi4ENS0_21CUDAFunctorOnSe
   0.093 ms/adım  x8    _ZN2at6native27unrolled_elementwise_kernelIZZZNS0_23direct_copy_kernel
PNG yazıldı: cikti/0026_olcekleme.png
```

#### Sonuç tablosu

Çıktının D bölümünden (tek iş parçacıklı hat 1a, 3 aşamalı 3a; her satır tek 10 saniyelik pencere; aynı betiğin ilk koşusuyla farklar için Hata 6). Taban: GPU %53, NVDEC %0.

![Tablo](gorsel/k4-tab-01.png)

#### Çıktıyı okumak

- **Kayıp eşiği.** 4 akışta FP16, *k* = 0 hat %81 dolu (*ρ* = 0,826 tahmini ile 81 %): 120 kare/s'ye yetişemedi (117,4; %2,2 kayıp); *k* = 1 ve INT8 ile %42-73 doluluk, kayıp 0. 8 akışta FP16, *k* = 0: %98 doluluk, %40,8 kayıp; *k* = 1: %89 doluluk, %0,3 kayıp. 16 akış hiçbir tek iş parçacıklı koşuda kayıpsız çalışmadı (%46,4-74,8).
- **Model tahmini (F).** 4 akışlı `T_b` ile tahmin edilen kayıplar: 8 akış *k* = 0 %39,5 (ölçülen 40,8), 16 akış *k* = 0 %69,7 (74,8), 8 akış *k* = 1 %0,0 (0,3), 16 akış *k* = 1 %41,0 (50,5). Koşunun kendi `T_b`'siyle kapasite `B̄/T_b`: 145,1 / 123,1 / 246,3 / 267,7 kare/s; ölçülen çıkış 142,2 / 120,8 / 237,6 / 257,4 (%2-4 fark). Model, hizmet süresi bilindiğinde işliyor; zayıf nokta hizmet süresinin yük altında büyümesidir.
- **Gecikme (E).** Kod çözme ve yayın 4, 8, 16 akışta 135,6-137,0 ms; kuyruk ve batch bekleme 14-125 ms (doymuşta Little: *Q*ₘₐₓ/çıkış 112,5 / 132,5 / 67,3 / 62,2 ms, ölçülen 102,2 / 125,5 / 57,4 / 53,1: %5-15 küçük, çünkü toplanmakta olan batch kuyruktan çekilmiş karelerdir). İşlem 6-31 ms.
- **Darboğaz (G).** 4 → 8 → 16 akışta FP16, *k* = 0: ön işlem %29,0 → 32,1 → 31,7; TensorRT %22,0 → 27,5 → 25,4; çözümleyici %27,7 → 35,8 → 38,3; izleyici %2,2 → 2,3 → 2,3. Toplam ana iş parçacığı %81 → 98 → 98. Kod çözme iş parçacığı ortalama %6,2 → 7,6 → 8,9. NVDEC %5 → 11 → 21; ima edilen kapasite 2257, 2280, 2302 kare/s (doğrusal). Yani tıkanan yer kod çözme değil; *ana iş parçacığında* en büyük pay çözümleyicidedir (Python'da `cozumle` GPU'dan CPU'ya iner ve NMS yapar). Bu, DeepStream'de aynı sırada olacağı anlamına gelmez: orada çözümleyici C++'tır.
- **Bellek (F).** *M*(*N*) = 67 + 237*N* MB (artık std 157 MB): akış başına yaklaşık 0,24 GB, torch'un ayırdığı yalnız 204-235 MB. 16 akışta 3,7-3,9 GB (3a: 4,0-4,2 GB); Kendin yap 2'de varsayılan 6 GB bütçenin altında. Bellek yükü modelde değil, her akışın kod çözücüsündedir.
- **3a hat.** Üç aşamalı hat tek iş parçacıklıdan 8 akış *k* = 0'da %31 (186,7/142,2), 16 akış *k* = 1'de %21 (287,2/237,6), 16 akış INT8 *k* = 1'de %55 (400,1/257,4) daha fazla kare işledi; kayıp %16,6'ya indi ama gecikme yükseldi (p50 312 ms'ye kadar). Model üst sınırı (240 ve 480) tutmadı.
- **INT8 (B, C, H).** Yalnız motor, batch 4: 5,982 → 5,699 ms (1,05 kat). Hat içinde Amdahl *f* = 0,272, *s* = 1,14 ile 1,034; ölçülen `T_b` oranı 1,131 (değişmeyen aşamaların kendi yayılımı: çözümleyici 9,42 / 7,43 ms, ön işlem 9,86 / 9,52 ms). INT8 çıktısı FP16'nın nesnelerinin %91,7'sini eşledi, ortalama güven farkı 0,0526; kalibrasyon ve ölçüm kareleri örtüşüyor. Sonuç: bu küçük modelde INT8 bu hatta ölçülebilir bir kazanç getirmedi; getirdiği yer, hattın doluluğunun düşmesi ve doymuş 3a hatta kaybın azalmasıdır (16 akış *k* = 1, 3a: %40,2 → %16,6).

#### Profil (J): `nsys` yerine `torch.profiler`

Çıktının J bölümü bir batch (4 kare) için üç adımı ve GPU'da çalışan çekirdekleri verir. Profilsiz duvar süresi 17,84 ms/adım; GPU'da *PyTorch'un* çekirdek ve kopya süresi toplam 3,34 ms (%19): en büyüğü çözümleyicinin GPU'dan CPU'ya inişi (`Memcpy DtoH`, 4 çağrı, 0,94 ms). TensorRT'nin kendi çekirdekleri bu tabloda *görünmedi* (nedeni araştırılmadı; motoru ayrı akışta koşturduk); onun GPU süresi ayrı ölçümden bilinir: batch 4'te 5,98 ms (Ölçüm C). Yani adımın GPU'da geçirdiği süre en çok 3,34 + 5,98 ≈ 9,3 ms'dir ve duvar süresinin yarısından azdır: seri hat çoğu zaman GPU'yu boş bekletir, çünkü ön işleme, motor ve çözümleyici arka arkaya çalışır ve araya Python ve senkronizasyon girer. Üç aşamalı hattın (3a) kazancının kaynağı budur. CPU süreleri (ön işlem 5,22; motor çağrısı ve bekleme 7,58; çözümleyici 10,36 ms) profilleme yükü nedeniyle duvar süresinden büyüktür; yalnız oranlarına bak. `nsys` bu makinede yok; Linux ya da Jetson'da komut I bölümünde yazılı (`nsys profile -t cuda,nvtx,osrt ...`) ve **çalıştırılmadı**.

![Akış sayısı 4, 8 ve 16 için aşama doluluğu yığılmış çubukları ve NVDEC yüzdesi](gorsel/k4-sek-03.png)

*Şekil 3. Ölçüm G: ana iş parçacığı doluluğunun aşamalara bölünmesi ve NVDEC yüzdesi. 8 ve 16 akışta ana iş parçacığı %98 doludur (hat doymuş); NVDEC %11 ve %21'dedir. Doluluk kayıp başlayınca değil, *ρ* → 1 iken %100'e yaklaşır.*

#### DeepStream tarafı: yapılandırma ve komutlar (bu makinede ÇALIŞTIRILMADI)

Çıktının I bölümündeki metinler DeepStream'e taşınacak parçalardır. Dört RTSP kamera için `deepstream_app_config.txt`'de `[source0]`...`[source3]` (her biri `type=4`, `uri=rtsp://...`) ya da `num-sources=4`, `[streammux]` `batch-size=4`, `batched-push-timeout` kare aralığı kadar (33333 µs), `live-source=1`; `[primary-gie]` `batch-size=4`; INT8 için `network-mode=1` ve `int8-calib-file` (DeepStream, ModelOpt'un Q/DQ ONNX'ini değil kendi kalibrasyon tablosunu bekler: hangi yolun hangi sürümde çalıştığı bu derste doğrulanmadı); `interval=0` ve `1` deneyi yalnız bu satırı değiştirir. Aşağıdaki liste gerçek donanımda ölçülecekleri ve ölçüm yollarını verir:

- Toplam ve akış başına FPS: `enable-perf-measurement=1`, `perf-measurement-interval-sec=5` (Ders 0025 yapılandırması).
- GPU %, NVDEC %, bellek: `nvidia-smi dmon -s um -d 1 -o T` (çalıştırılmadı); bu makinedeki karşılığı `Izle` sınıfı (`--query-gpu=utilization.gpu,utilization.decoder,memory.used,power.draw -lms 500`).
- Gecikme: kamerada zaman damgası (ya da ekrana basılı saat) ile çıkış zamanı farkı; bu makinede kaynak dosya olduğu için "kamera saati" yazılımsal olarak verildi, ekrana basılı saat yöntemi uygulanmadı.
- Hat profili: `nsys profile -t cuda,nvtx,osrt -d 30 -o dort_akis deepstream-app -c deepstream_app_config.txt`, ardından `nsys stats` (çalıştırılmadı).

### Sık yapılan hatalar

**Hata 1: hızlı dosya kaynağıyla "FPS" ölçülür, canlı kaynak sanılır.** Belirti: Ders 0025'te dosyadan okunan dört akış toplam 164,3 kare/s verdi; bu "dört kamerayı rahat taşır" demek değildir. Canlı kamera 30 kare/s verir ve beklemez; ölçüt toplam FPS değil *kare kaybı* ve gecikmedir, toplam FPS tavanı 30*N*'dir. Bu derste kaynaklar kamera saatiyle yayınlandı: 4 akışta FP16, *k* = 0 hat 117,4 kare/s ile kayıp %2,2 verdi, yani 120'ye ulaşamadı. Çözüm: kaynağı gerçek hızla yayınla (ya da RTSP sunucusu aç) ve kayıp oranını ölç.

**Hata 2: GPU yüzdesi darboğaz göstergesi sanılır.** Belirti: 16 akışta hat %74,8 kare kaybederken `nvidia-smi` GPU'yu yalnız %71 gösterir ve hat çalışmadan taban %53'tür. GPU % tüm süreçlerin toplamıdır, örnekleme kaba bir yüzdedir ve ana iş parçacığı CPU'da %98 doludur. Çözüm: aşama doluluğunu (aşama süresi toplamı / pencere) ve NVDEC yüzdesini yan yana oku; GPU yüzdesini yalnız taban farkı ve eğilim olarak yorumla.

**Hata 3: uçtan uca gecikme model süresi sanılır.** Belirti: modelin batch süresi 6 ms, ama 4 akışta, `interval=1` iken p50 gecikme 163 ms çıkar. Ölçüm E: 135,6 ms kod çözme ve yayın, 14,1 ms kuyruk ve batch bekleme, 6,2 ms işlem. İlk parça 8, 16 akışta da 136-137 ms kaldı (yaklaşık 4 kare aralığı): kod çözücü kareleri içeride tutuyor. Neden tuttuğu ve ayarla azaltılıp azaltılamayacağı bu derste ölçülmedi. Çözüm: gecikmeyi parçala; modeli hızlandırarak 6 ms'yi 3'e indirmek 163'ü 160'a indirir.

**Hata 4: INT8'den büyük kazanç beklenir, tek koşu karşılaştırılır.** Belirti: INT8 motor batch 4'te 5,699 ms, FP16 5,982 ms: yalnız 1,05 kat. Hat içinde Amdahl 1,034 verir; ölçülen `T_b` oranı 1,131 çıktı, çünkü *değişmeyen* çözümleyici aşaması iki koşuda 9,42 ve 7,43 ms ölçüldü (%27 yayılım). Ayrıca INT8 çıktısı FP16'ya göre 255/278 nesneyi eşledi (%91,7) ve kalibrasyon kareleri ölçüm karelerini içeriyordu. Çözüm: kazancı aynı koşulda yinelenen koşularla (ve yayılımla) bildir; INT8'in doğruluk bedelini ayrı bir doğrulama kümesinde ölç.

**Hata 5: batch boyutu akış sayısı sanılır ya da tersi.** Belirti: motor profili 1..4 ile derlendi; 8 ve 16 akışta batch yine 4'tür ve hat *N*/4 kat daha sık batch işler. Batch 8 ya da 16 için motor derlenmedi ve denenmedi; 16 akış sonuçları bu seçimin sonucudur, "16 akış bu GPU'da %74,8 kayıp verir" cümlesi doğru değildir. Çözüm: sonuç cümlesine "batch 4 ile" ekle; batch seçimini ayrı bir deney değişkeni yap (Kendin yap 1).

**Hata 6: tek koşu sonuç diye yazılır.** Belirti: aynı betiğin ilk koşusunda 8 akış, FP16, *k* = 0 kaybı %23,3 (184,1 kare/s), ikinci koşusunda %40,8 (142,2 kare/s) çıktı; GPU başka süreçlerle paylaşılıyor ve arka planda başka işler vardı. Model, ikinci koşunun kendi `T_b`'siyle tutarlıdır (koşu içi *C* = 145,1, ölçülen çıkış 142,2 kare/s), ama `T_b`'nin kendisi iki koşu arasında 21,1 ms'den 27,6 ms'ye (%31) oynadı. Çözüm: sayı yerine aralık yaz, tekrar say, koşu koşullarını (taban GPU %) rapora ekle.

**Hata 7: Python'daki üç aşamalı hat DeepStream hızı sanılır.** Belirti: aşama modeli 3a için 480 kare/s tahmin ediyordu (16 akış, FP16, *k* = 1); ölçülen 287,2 kare/s. Python'da GIL ve tek GPU aşamaları birbirine bağlar; aşama süreleri tek iş parçacığına göre şişti (ön işlem 5,1 → 10,3 ms). DeepStream aşamaları ayrı yerel iş parçacıklarında koşar ve bu bağ daha zayıftır; ama ne kadar zayıf olduğu bu makinede ölçülemez. Çözüm: model üst sınırdır; 3a farkını "yönü gösterir" diye yaz, DeepStream hız vaadi olarak yazma.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Sekiz akış, 30 kare/s, batch 4, batch süresi 22,7 ms, kuyruk sınırlı. Beklenen kare kaybı nedir?

a) %0: sekiz akış her zaman sığar

b) %26,6

c) %40,8

d) %73,4

**Soru 2.** 16 akışta NVDEC %21, ana iş parçacığı %98 dolu, hat %74,8 kare kaybediyor. Darboğaz nerede?

a) Kod çözmede: NVDEC dolmak üzere

b) GPU belleğinde: 3,9 GB kullanılıyor

c) Ana iş parçacığında (ön işlem, motor, çözümleyici); NVDEC'in ima edilen kapasitesi 480/0,21 ≈ 2300 kare/s

d) İzleyicide: en pahalı aşama o

**Soru 3.** 4 akış, FP16, *k* = 1: p50 gecikme 163 ms, ama işlem süresi 6,2 ms. Gecikmenin büyük kısmı nerede?

a) Kod çözme ve yayın: yaklaşık 136 ms, akış sayısından bağımsız

b) Kuyruk ve batch bekleme: 14 ms ama 8 akışta 102 ms; asıl kısım odur

c) TensorRT'nin sıraya girmesi

d) İzleyici: *O*(*TD*) maliyet

**Soru 4.** Hat içinde TensorRT payı *f* = 0,272; INT8 hat içinde motoru *s* = 1,14 kat hızlandırdı. Hat hızlanması nedir?

a) 1,14

b) 1,37

c) 1,27

d) 1,034

**Soru 5.** 16 akış, FP16, *k* = 1, üç aşamalı (3a) hat için aşama modeli 480 kare/s tahmin etti; ölçülen 287,2 kare/s. En makul açıklama?

a) Model yanlıştır: aşamalar paralel çalışamaz

b) Model üst sınırdır; Python'da GIL ve tek GPU aşamaları birbirine bağlar, aşama süreleri şişer (ön işlem 5,1 → 10,3 ms)

c) NVDEC dolmuştur

d) Kuyruk uzunluğu 2 olduğu için kare kaybı doğal

### Kendin yap

1. **Elle hesapla.** FP16, *k* = 1, 4 akışta `T_b = 14,13` ms, *B̄* = 4 (Ölçüm F). 12 akışta *ρ* ve kayıp kaç olur? **Cevap:**  *λ* = 12·30 = 360; *ρ* = 360·0,01413/4 = 1,272; ℓ = 1 − 1/1,272 = 0,214, yani %21,4. 8 akış için *ρ* = 0,85, kayıp 0; 16 akış için *ρ* = 1,70, kayıp tahmini %41,0 (ölçülen %50,5). Eşiğin ötesinde tahmin, `T_b`'nin yük altında büyümesi yüzünden iyimser kalır.
2. **Bellek bütçesi.** Ölçüm F'nin doğrusu *M*(*N*) = 67 + 237*N* MB. 6 GB (6144 MB) sınırı için en çok kaç akış sığar ve bu sonuca ne kadar güvenebilirsin? **Cevap:**  *N* ≤ (6144 − 67)/237 = 25,6: 25 akış (67 + 237·25 = 5992 MB; 26 akışta 6229 MB). Güven sınırlı: doğru yalnız *N* = 4, 8, 16 noktalarından uyduruldu (artık std 157 MB), 16'nın ötesi ölçülmedi, nvidia-smi tabanı ±1 GB oynar ve 25 akışın ana iş parçacığı yükünü kaldırması gerekmez (kayıp çoktan başlamıştır).
3. **NVDEC okuması.** Ölçümlerde `C_dec ≈ 2300` kare/s. `nvidia-smi` NVDEC %50 gösteriyorsa kaç adet 30 kare/s 1080p akış çözülüyor? Hat aynı anda kaç akışı kayıpsız işler (FP16, *k* = 1, *C* ≈ 246)? **Cevap:**  0,5·2300/30 ≈ 38 akış çözülüyordur. Hat için *N*ₘₐₓ = ⌊246/30⌋ = 8 (koşu içi *C* = 246,3, *ρ* ≤ 0,8 payıyla 6-7). Yani NVDEC yüzdesi kodu çözülen akış sayısını söyler, kaç akışın işlenebildiğini değil; sınırı ana iş parçacığı koyar. Bu kapasite ve 38 akış bu makinede ölçülmedi; doğrusal ilişki varsayımıyla hesaplandı.

## Konu 5: Jetson: güç modu, bellek ve sıcaklık

### Önce hatırla

Önceki derslerden üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 0026).** "FPS yeterli" demek için hangi koşulda ölçüm yapılmalıdır?

**Soru 2 (Ders 0014).** TensorRT motoru (`.plan`) bu makinede derlenip Jetson'a kopyalanabilir mi?

**Soru 3 (Ders 0001).** bir işlem hesap sınırlı mı bellek sınırlı mı olduğunu hangi nicelik söyler?

### Neden gerekli

Dersler 0023-0026 hattı kurdu ve masaüstü GPU'da ölçtü. Uç cihaz (Jetson) üç şeyde farklıdır. (1) Güç bütçesi vardır: aynı model 7 W'ta da 25 W'ta da çalışır, ama FPS ve sıcaklık değişir. (2) CPU ve GPU aynı DRAM'i paylaşır: kopya yoktur, ama bellek bütçesi sistemin tamamıdır. (3) Soğutma çoğu zaman zayıftır: ilk dakika hızlı, sonra kısma.

Jetson cihazı, `tegrastats`, `nvpmodel`, `jetson_clocks`, DLA, GStreamer ve DeepStream YOK. Bu derste çalıştırılan: (a) Jetson'a benzer *sentetik* bir günlük (varsayımlı ısıl ve güç modeli, Jetson'dan alınmadı) ve ona uygulanan gerçek ayrıştırıcı; (b) bu makinedeki RTX 5070 Ti üzerinde gerçek FPS, güç, sıcaklık ve bellek ölçümü; (c) bu makinede gerçek kopya süresi. Jetson komutları metin olarak verilir ve "bu makinede çalıştırılmadı" diye işaretlidir. Sentetik günlükten çıkan hiçbir sayı Jetson ölçümü değildir.

### Sezgi

**Jetson, güç ve ısı bütçesi olan tek bir kutudur; hız bütçeden artan kadardır.** Güç modu bütçenin tavanını koyar (watt ve saat). Isı, tavanın altında bile bütçeyi aşağı çekebilir: soğutucu ısıyı yeterince hızlı atamazsa sıcaklık eşiğe dayanır ve saat düşer. Bu yüzden iki ayrı hız vardır: ilk saniyelerdeki hız ve *kararlı* hız. Saha kararı kararlı hızla verilir.

**Birleşik bellek.** Masaüstünde CPU belleği (ana bellek) ile GPU belleği (VRAM) ayrıdır; veri PCIe'den kopyalanır. Jetson'da ikisi aynı DRAM'dir. "Sıfır kopya": kod çözücünün yazdığı yüzeyi GPU aynı adresten okur. Karşılığı: model, işletim sistemi, tampon ve DeepStream aynı havuzdan yer alır; "GPU belleği doldu" ile "sistem belleği doldu" aynı olaydır.

![Solda masaüstü: CPU ve ana bellek ile GPU ve VRAM PCIe ile ayrı, kare kopyalanır. Sağda Jetson: CPU, GPU, DLA tek DRAM'i paylaşır, kopya yok.](gorsel/k5-sek-01.png)

*Şekil 1. Ayrık GPU'da kare PCIe'den kopyalanır (süre bu makinede ölçüldü: 8 x 1080p NV12 batch'i, sabitlenmiş bellekle 0,825 ms). Jetson'da kod çözücü, GPU, DLA ve CPU aynı DRAM'e yazar ve okur; kopya yoktur, ama bütün bellek tek bütçedir.*

**Güç modu ve saat.** `nvpmodel` bir *profil* seçer: açık CPU çekirdek sayısı, CPU/GPU/EMC saat tavanı, bazı kartlarda DLA/PVA saatleri ve watt sınırı. `jetson_clocks` ise saatleri profilin tavanına *sabitler*; böylece DVFS (saatin yüke göre değişmesi) ölçümü bozmaz. Sabit saat hızlıdır, ama ısıyı artırır ve boştaki tasarrufu kaldırır.

![Sıcaklığın zamanla üstel artışı, kısma eşiği, kısma anı t yıldız, kısmadan sonra saatin ve FPS'nin düşmesi](gorsel/k5-sek-02.png)

*Şekil 2. Isıl RC modeli: sıcaklık *T*₀'dan `T_(∞)`'a üstel yaklaşır; eşiği *t*\* anında geçerse denetleyici saati *s*ₛ çarpanına indirir ve sıcaklık eşikte tutulur. Kararlı FPS *t*\*'dan sonraki hızdır.*

### Matematik: adım adım

**Gösterim.** *s* ∈ (0, 1] saat çarpanı (geçerli GPU saati / en yüksek GPU saati). *P* kartın toplam gücü (W; `tegrastats` `VDD_IN`). *a* ∈ (0, 1] etkinlik (modelin devreyi ne kadar çalıştırdığı). *T* kavşak sıcaklığı (°C; `tj@`). *T*ₐ ortam, *R*ₜₕ kartın çevreye ısıl direnci (°C/W), *C*ₜₕ ısıl sığa (J/°C), *τ* = *R*ₜₕ*C*ₜₕ. *T*ₑₛ kısma eşiği. *f*₀ *s* = 1'de FPS. Bu derste sayısal değerler *varsayımdır* (Jetson'dan alınmadı): `P_dur = 3` W, `P_din = 22` W, *T*ₐ = 30, *R*ₜₕ = 3,0, *τ* = 60 s, *C*ₜₕ = 20 J/°C, *T*ₑₛ = 85 °C.

#### Matematik 1: güç saatle nasıl değişir

![Türetme kartı: Matematik 1: güç saatle nasıl değişir](gorsel/k5-tur-01.png)

*Türetme kartı: Matematik 1: güç saatle nasıl değişir (adımlar numaralı).*

*s*³ ve FPS ∝ *s* bu derste *modeldir*. Gerçek Jetson'da gerilim-saat eğrisi doğrusal değildir, düşük saatte gerilim tabana oturur ve model bellek sınırlıysa FPS saatle ölçeklenmez. Model, kendi kartında `tegrastats` ile doğrulanmalıdır.

#### Matematik 2: ısıl RC modeli

![Türetme kartı: Matematik 2: ısıl RC modeli](gorsel/k5-tur-02.png)

*Türetme kartı: Matematik 2: ısıl RC modeli (adımlar numaralı).*

#### Matematik 3: kısma ve kararlı FPS

![Türetme kartı: Matematik 3: kısma ve kararlı FPS](gorsel/k5-tur-03.png)

*Türetme kartı: Matematik 3: kısma ve kararlı FPS (adımlar numaralı).*

#### Matematik 4: model seçimi

![Türetme kartı: Matematik 4: model seçimi](gorsel/k5-tur-04.png)

*Türetme kartı: Matematik 4: model seçimi (adımlar numaralı).*

#### Matematik 5: bellek bütçesi (birleşik bellek)

![Türetme kartı: Matematik 5: bellek bütçesi (birleşik bellek)](gorsel/k5-tur-05.png)

*Türetme kartı: Matematik 5: bellek bütçesi (birleşik bellek) (adımlar numaralı).*

#### Matematik 6: DLA'ya atama ve geri düşme

![Türetme kartı: Matematik 6: DLA'ya atama ve geri düşme](gorsel/k5-tur-06.png)

*Türetme kartı: Matematik 6: DLA'ya atama ve geri düşme (adımlar numaralı).*

### Elle örnek: model m, MAXN, zayıf soğutucu

Varsayımlar yukarıdaki gösterimdedir. Her ara sayı kodun A bölümünde de yazdırılır.

#### Adım 1: güç ve kararlı sıcaklık

*a* = 1,0, *s* = 1: *P* = 3 + 1,0·22·1³ = 25,00 W. `T_(∞) = 30 + 25,00·3,0 = 105,00` °C. Boşta *T*₀ = 30 + 3·3 = 39,00 °C. 105 > 85: kısma olacak.

#### Adım 2: kısmaya kadar süre

*t*\* = 60 ln((105 − 39)/(105 − 85)) = 60 ln 3,3000 = 60·1,1939 = 71,64 s. Sentetik günlükte GPU saati ilk kez 72. saniyede ilk örneğin %3 altına indi (çözümsel 71,6; fark 1 örnek aralığı).

#### Adım 3: kararlı saat ve FPS

`P_(izin) = (85 − 30)/3,0 = 18,33` W. `s_s = ((18,33 − 3)/22)^(1/3) = 0,6970^(1/3) = 0,8866`. FPSₛ = 105·0,8866 = 93,10; düşüş %11,3. FPS/W = 93,10/18,33 = 5,078.

#### Adım 4: saat düşürünce verim

Aynı model: *s* = 1: *P* = 25,00, FPS 105,0, FPS/W 4,200. *s* = 0,8171 (15 W modu): *P* = 3 + 22·0,8171³ = 3 + 22·0,5455 = 15,00 W, FPS = 85,8, FPS/W 5,719. *s* = 0,6: *P* = 3 + 22·0,216 = 7,75 W, FPS 63,0, FPS/W 8,127. Saat %100 → %60: hız 0,6 kat, enerji kare başına 1/1,935 kat.

#### Adım 5: karar

İki mod, üç model; *F*ₘᵢₙ = 100, *A*ₘᵢₙ = 0,45 (mAP değerleri *örnektir*, ölçülmedi). Sentetik günlükten (Kod, Ölçüm C): MAXN/s kararlı 219,5 FPS, 18,36 W, FPS/W 11,95; 15W/s 188,2 FPS, 12,59 W, FPS/W 14,95. n modelleri mAP'ta, m modelleri FPS'te elenir. Seçim: **15W modu, model s**: hız yeterli ve MAXN'den %25 daha verimli (14,95/11,95 = 1,25); sıcaklık en çok 68,0 °C ve kısma yok.

#### Adım 6: DLA örneği (varsayımsal sayılar)

Tüm ağ GPU'da 9,0 ms. DLA'da %80 katman 14,0 ms, kalan %20 GPU'da 1,8 ms, iki geçiş 2·0,4 ms. *L* = 14,0 + 1,8 + 0,8 = 16,6 ms (GPU'nun 1,84 katı). Boru hattı hızı min(1000/14,0, 1000/2,6) = 71,4 kare/s (DLA sınırlı). GPU yükü 9,0 yerine 2,6 ms/kare: kare başına 6,4 ms başka işe kalır.

#### Adım 7: bellek

Orin Nano 8 GB örneği: *M*ₜₒₚ = 7620 MB (8 GB kart için varsayım; örnek satırdaki 15656 MB 16 GB kartındır), *M*ᵢₛ = 2500, `M_ctx = 300` (varsayım), model m batch 8 tepe 534 MB (bu makinede PyTorch ile ölçüldü). 1080p, *h* = 16: *m* = 16·2,966 + 2·2,344 + 10 = 62,1 MiB; *N*ₘₐₖₛ = ⌊(7620 − 2500 − 300 − 534)/62,1⌋ = ⌊69,0⌋. Koddaki çıktı 68 verir: `M_mod`=533,5 ve *m*'nin tam değeri ile pay 4286,5/62,15 = 68,96 çıkar, taban 68. 4K: *m* = 204,5; 4286,5/204,5 = 20,96 → 20 akış.

> **Sonuç.** Kısma `T_(∞) > T_es` ise vardır ve *t*\* formülüyle önceden hesaplanır. Kararlı FPS *f*₀ min(*s*ₘₐₖₛ, *s*ₛ)'dir. Model ve mod, kararlı FPS ve FPS/W ile seçilir; ilk 20 saniyelik ölçüm yanıltır.

### Jetson bilgisi: aile, sürüm, güç modu, tegrastats, DLA

Bu bölüm Jetson belgesine ve genel bilgiye dayanır; bu oturumda çevrimiçi kaynakla satır satır doğrulanmadı ve Jetson cihazında denenmedi. Kart ya da JetPack seçmeden önce kendi kartının veri sayfasına ve sürüm notuna bak. Ölçülmüş olan yalnız Kod bölümünün çıktısıdır.

#### Aileler ve birimler

![Tablo](gorsel/k5-tab-01.png)

Birimler: **GPU** (genel hesap, TensorRT'nin ana hedefi), **CPU** (Arm), **DLA** (derin öğrenme hızlandırıcı; yalnız sınırlı katman ve duyarlık kümesi, güç verimli), **PVA** (görüntü işleme için vektör işlemci; TensorRT hedefi değildir), **NVDEC/NVENC** (Ders 0023). Hepsi aynı DRAM'e erişir.

#### Sürüm eşlemesi

JetPack bir paket takımıdır: Jetson Linux (çekirdek, sürücü, `nvpmodel`, `tegrastats`), CUDA, cuDNN, TensorRT ve DeepStream birlikte gelir ve sürümleri birbirine bağlıdır. Satırlar hafızadandır ve doğrulanmamıştır; kuruluyken kesin sürümü `apt show nvidia-jetpack` ve `dpkg -l | grep tensorrt` söyler.

![Tablo](gorsel/k5-tab-02.png)

Bu makinedeki TensorRT 11.5.0.63 bir masaüstü sürümüdür; Jetson'daki sürüm farklıdır. Ders 0014'ün kuralı geçerlidir: motor hedefte derlenir ve aynı sürümle çalıştırılır. Ayrıca TensorRT 11 Python API'sinde bu makinede `BuilderFlag.FP16` yoktur (ağ güçlü tiplidir, Ders 0015); eski JetPack'te TensorRT 8.x'te bayrak vardır. DLA için komutlar sürüme göre değişir.

#### Güç modları

- `sudo nvpmodel -q`: geçerli mod adı ve numarası. `sudo nvpmodel -m N`: mod değiştirir. Modlar `/etc/nvpmodel.conf` içinde tanımlıdır (kart başına farklı: MAXN ve 7-50 W aralığında watt sınırlı modlar).
- Bazı modlar açık CPU çekirdek sayısını değiştirir ve değişiklik için yeniden başlatma isteyebilir; komutun çıktısını oku.
- `sudo jetson_clocks`: saatleri geçerli modun tavanına sabitler. `--store` ve `--restore` önceki durumu saklar. Isıl kısma yine çalışır (belgeye göre); sabit saat yalnız DVFS'in saati düşürmesini engeller.
- Ölçümü tekrarlanabilir yapmak için: önce mod, sonra `jetson_clocks`, sonra ısınma, sonra kararlı pencere.

#### `tegrastats` satırı

Örnek (sentetik, Orin tarzı; alan adları JetPack ve karta göre değişir):

```
12-03-2026 10:03:20 RAM 4211/15656MB (lfb 6x4MB) SWAP 0/7828MB (cached 0MB) CPU [39%@1344 ...] EMC_FREQ 31%@3199 GR3D_FREQ 95%@[814] ... gpu@83.3C tj@85.3C ... VDD_IN 18345mW/18345mW VDD_CPU_CV 1583mW/1583mW
```

- `RAM kullanılan/toplam MB`: birleşik bellek; `lfb` en büyük boş blok (parçalanma göstergesi).
- `CPU [yüzde@MHz ...]`: çekirdek başına yük ve saat.
- `EMC_FREQ yüzde@MHz`: bellek denetleyici kullanımı ve saati; bellek sınırlı işte yüzde yüksektir.
- `GR3D_FREQ yüzde@[MHz]`: GPU yükü ve saati. Yük yüksek iken saat tavanın altına inmişse kısma ya da mod tavanı vardır.
- `tj@` kavşak sıcaklığı, `gpu@`, `cpu@`, `soc@` bölge sıcaklıkları.
- `VDD_IN ani/ortalama mW`: kartın toplam girişi; diğer `VDD_*` alt raylardır. Güç karşılaştırması aynı rayla yapılır.

#### DLA

`trtexec --onnx=m.onnx --useDLACore=0 --fp16 --allowGPUFallback`: DLA çekirdek 0'a ata, desteklenmeyen katmanı GPU'ya bırak. DLA yalnız belirli katman türlerini (evrişim, havuzlama, birçok etkinleştirme, eleman bazlı işlemler) ve yalnız FP16/INT8'i destekler; dinamik şekil ve bazı işlemler desteklenmez. Desteklenmeyen her katman geri düşme ve geçiş maliyeti demektir (Matematik 6). Kod bölümünün E çıktısı: bu makinede `num_DLA_cores = 0` ve `can_run_on_DLA` 894 katmanın hepsi için False döndü; bu DLA desteği hakkında bilgi vermez, denetim Jetson'da yapılmalıdır. Bu ders DLA hızını *ölçmedi*.

### Kod: tegrastats ayrıştırıcı, tarama ve ölçümler

Dosya: `asama-8/kod/0027_jetson_tegrastats_tarama.py`. Tek çalıştırma 85 saniye. Betik şunları yapar: elle örnek sayıları (A); sentetik tegrastats günlüğü, `tegrastats_ayristir` ve CSV (B); 2 mod x 3 model tarama tablosu ve karar (C); bu makinede gerçek ölçüm (D); bellek bütçesi; DLA denetimi (E); Jetson komutları ve gerçek tarama işlevi `jetson_tarama()` (F). `jetson_tarama()` `tegrastats` yoksa `None` döner; Jetson'da `olc_fps` içine kendi ölçümünü (`trtexec` ya da hat) koy.

```
asama-8\.venv-gpu\Scripts\python.exe araclar\gpu_calistir.py asama-8\.venv-gpu\Scripts\python.exe -X utf8 -u asama-8\kod\0027_jetson_tegrastats_tarama.py > asama-8\kod\cikti\0027_cikti.txt
```

**Donanım ve sürüm satırı (rapor satırı):** RTX 5070 Ti 16 GB (canlı bir uygulamayla paylaşımlı; koşu başında GPU %40, 84,8 W), Windows 11, Python 3.12.10, PyTorch 2.15.0+cu132, TensorRT 11.5.0.63, Ultralytics 8.4, NumPy 2.4.6. Jetson cihazı yok. Tohum 27.

#### Kod

```
"""Ders 0027: Jetson: güç modu, bellek ve sıcaklık (Jetson cihazı bu makinede YOK).

Bu betik Jetson'da çalıştırılmadı. Yaptığı:
  A  elle örnek sayıları (termal RC modeli, FPS/W, bellek, DLA'ya geri düşme)           [CPU]
  B  tegrastats biçiminde SENTETİK örnek günlük üretir (termal RC + DVFS benzetimi; parametreler
     varsayımdır, Jetson'dan alınmadı), tegrastats ayrıştırıcısıyla CSV'ye çevirir, kısma başlangıcını
     günlükten bulur, çözümsel t* ile karşılaştırır                                       [CPU]
  C  iki güç modu x üç model boyutu tarama tablosu (örnek günlükten) ve FPS/W kararı     [CPU]
  D  BU makinedeki gerçek RTX 5070 Ti üzerinde ölçüm: YOLO11 n/s/m FP16 batch 8; FPS, nvidia-smi gücü,
     sıcaklığı, saati, tepe bellek; 1080p NV12 batch'inin ana bellekten GPU'ya kopya maliyeti    [GPU]
  E  TensorRT: num_DLA_cores ve can_run_on_DLA sonucu (bu makinede DLA yok)               [CPU]
  F  Jetson'da çalıştırılacak komutlar ve gerçek tarama işlevi (çalıştırılmadı); PNG

Çalıştırma (cwd = ml-yol-haritasi):
  PY=asama-8/.venv-gpu/Scripts/python.exe
  $PY araclar/gpu_calistir.py $PY -X utf8 -u asama-8/kod/0027_jetson_tegrastats_tarama.py > asama-8/kod/cikti/0027_cikti.txt
Geçici dosyalar yalnız asama-8/kod/cikti/tmp0027/ altında.
"""
import csv
import math
import os
import re
import shutil
import statistics as st
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("YOLO_VERBOSE", "False")
KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
TMP = CIKTI / "tmp0027"
TMP.mkdir(parents=True, exist_ok=True)
SEED = 27
rng = np.random.default_rng(SEED)

# ---------------------------------------------------------------- varsayım parametreleri (Jetson'dan ALINMADI)
PSTAT, PDYN = 3.0, 22.0        # W: durağan güç; tam saatte tam etkinlikte dinamik güç
TA, RTH, TAU = 30.0, 3.0, 60.0  # C ortam; C/W ısıl direnç (zayıf pasif soğutma); s zaman sabiti
CAP = TAU / RTH                 # J/C ısıl sığa
TTHR, TREL = 85.0, 83.0         # C kısma eşiği ve bırakma eşiği (örnek)
GPU_MHZ = 918                   # örnek en yüksek GPU saati
MODLAR = {"MAXN": 1.0, "15W": ((15.0 - PSTAT) / PDYN) ** (1 / 3)}   # saat çarpanı s_max; 15 W: en ağır modelde 15 W
MODELLER = {"n": dict(a=0.6, fps0=410.0, map=0.395),   # a: etkinlik; fps0: s=1'de FPS (varsayım);
            "s": dict(a=0.8, fps0=230.0, map=0.470),   # map: ÖRNEK doğruluk, ölçülmedi
            "m": dict(a=1.0, fps0=105.0, map=0.515)}
SURE = 300


def guc(s, a):
    return PSTAT + a * PDYN * s ** 3


def tsonsuz(P):
    return TA + P * RTH


def s_surdur(a):
    """T_sonsuz = TTHR olan saat çarpanı."""
    p_izin = (TTHR - TA) / RTH
    return ((p_izin - PSTAT) / (a * PDYN)) ** (1 / 3)


# ================================================================= A: elle örnek
def bolum_a():
    print("=== A: elle örnek (ara sayılar) ===")
    print(f"varsayım: P_stat={PSTAT} W, P_dyn={PDYN} W, T_a={TA} C, R_th={RTH} C/W, tau={TAU} s -> C={CAP:.1f} J/C, "
          f"T_esik={TTHR} C")
    a, f0 = MODELLER["m"]["a"], MODELLER["m"]["fps0"]
    print("-- 1) güç ve kararlı sıcaklık: model m, MAXN (s=1)")
    P = guc(1.0, a)
    Tinf = tsonsuz(P)
    T0 = tsonsuz(PSTAT)
    print(f"P = {PSTAT} + {a}*{PDYN}*1^3 = {P:.2f} W;  T_inf = {TA} + {P:.2f}*{RTH} = {Tinf:.2f} C;  "
          f"T_0 (boşta) = {TA} + {PSTAT}*{RTH} = {T0:.2f} C")
    print("-- 2) kısmaya kadar süre")
    tstar = TAU * math.log((Tinf - T0) / (Tinf - TTHR))
    print(f"t* = tau*ln((T_inf-T_0)/(T_inf-T_esik)) = {TAU}*ln(({Tinf:.2f}-{T0:.2f})/({Tinf:.2f}-{TTHR})) = "
          f"{TAU}*ln({(Tinf - T0) / (Tinf - TTHR):.4f}) = {tstar:.2f} s")
    print("-- 3) sürdürülebilir saat ve FPS")
    p_izin = (TTHR - TA) / RTH
    ss = s_surdur(a)
    print(f"P_izin = (T_esik-T_a)/R_th = ({TTHR}-{TA})/{RTH} = {p_izin:.2f} W;  "
          f"s_s = ((P_izin-P_stat)/(a*P_dyn))^(1/3) = (({p_izin:.2f}-{PSTAT})/{a * PDYN:.1f})^(1/3) = {ss:.4f}")
    print(f"FPS_s = {f0}*{ss:.4f} = {f0 * ss:.2f};  düşüş = {100 * (1 - ss):.1f}%;  FPS/W = {f0 * ss:.2f}/{p_izin:.2f} = "
          f"{f0 * ss / p_izin:.3f}")
    print("-- 4) FPS/W saatle: FPS ~ s, P - P_stat ~ s^3 (P_stat küçükse FPS/W ~ 1/s^2)")
    for s in (1.0, MODLAR["15W"], 0.6):
        P = guc(s, a)
        print(f"s={s:.4f}: P={P:.2f} W, FPS={f0 * s:.1f}, FPS/W={f0 * s / P:.3f}")
    print("-- 5) DLA geri düşme (varsayımsal sayılar): GPU'da tüm ağ 9,0 ms; DLA'da %80 katman 14,0 ms, kalan %20 GPU'da 1,8 ms, "
          "2 geçişte 0,4 ms")
    tg, td, tgk, tx = 9.0, 14.0, 1.8, 0.4
    gec = td + tgk + 2 * tx
    print(f"gecikme = {td}+{tgk}+2*{tx} = {gec:.1f} ms (GPU'ya göre {gec / tg:.2f} kat); işlem hızı (boru hattı) = "
          f"min(1/{td}, 1/({tgk}+{2 * tx})) = {1000 / max(td, tgk + 2 * tx):.1f} kare/s DLA, GPU yükü {tgk + 2 * tx:.1f} ms/kare "
          f"(tam ağ {tg} ms/kare)")
    print("   GPU serbest kalan zaman: " f"{tg - (tgk + 2 * tx):.1f} ms/kare -> başka işe verilir")
    print("-- 6) kareyi kopyalamak: 1080p NV12 = 1920*1080*1.5 =", 1920 * 1080 * 3 // 2, "bayt =",
          f"{1920 * 1080 * 1.5 / 2 ** 20:.3f} MiB; 4K NV12 = {3840 * 2160 * 1.5 / 2 ** 20:.3f} MiB")
    print(f"   16 akış x 30 kare/s x {1920 * 1080 * 1.5 / 2 ** 20:.3f} MiB = "
          f"{16 * 30 * 1920 * 1080 * 1.5 / 2 ** 30:.3f} GiB/s kopya (ayrık GPU'da PCIe'den geçer; Jetson'da sıfır kopya)")


# ================================================================= B: örnek günlük + ayrıştırıcı
def benzet(mod, model, sure=SURE):
    """Termal RC + kısma benzetimi. Döner: satırlar, fps listesi, kısma başlangıcı (benzetimden)."""
    smax, md = MODLAR[mod], MODELLER[model]
    T = tsonsuz(PSTAT)
    kisma, ilk = False, None
    satirlar, fps = [], []
    ram_taban = 3900 + {"n": 0, "s": 90, "m": 310}[model]
    for t in range(sure):
        if not kisma and T >= TTHR:
            kisma = True
            ilk = t
        elif kisma and T < TREL:
            kisma = False
        s = min(smax, s_surdur(md["a"])) if kisma else smax
        P = guc(s, md["a"])
        T = T + (P - (T - TA) / RTH) / CAP
        Pn = P * (1 + rng.normal(0, 0.01))
        Tn = T + rng.normal(0, 0.15)
        f = md["fps0"] * s * (1 + rng.normal(0, 0.01))
        mhz = int(round(GPU_MHZ * s))
        cpu = " ".join(f"{int(rng.integers(25, 45))}%@1344" for _ in range(8))
        gpuu = min(99, int(rng.normal(97, 1.0)))
        zaman = time.strftime("%m-%d-%Y %H:%M:%S", time.gmtime(1796292000 + t))
        pcpu = 1.2 + 0.4 * rng.random()
        satirlar.append(
            f"{zaman} RAM {ram_taban + int(rng.integers(0, 6))}/15656MB (lfb 6x4MB) SWAP 0/7828MB (cached 0MB) "
            f"CPU [{cpu}] EMC_FREQ 31%@3199 GR3D_FREQ {gpuu}%@[{mhz}] VIC_FREQ 115 APE 200 "
            f"CPU@{Tn - 4:.1f}C SOC2@{Tn - 8:.0f}C SOC0@{Tn - 7:.1f}C gpu@{Tn - 2:.1f}C tj@{Tn:.1f}C SOC1@{Tn - 8:.0f}C "
            f"VDD_IN {int(Pn * 1000)}mW/{int(Pn * 1000)}mW VDD_CPU_CV {int(pcpu * 1000)}mW/{int(pcpu * 1000)}mW "
            f"VDD_SOC {int(1100 + 80 * rng.random())}mW/1150mW")
        fps.append(f)
    return satirlar, fps, ilk


RE_ZAMAN = re.compile(r"^(\d\d-\d\d-\d{4} \d\d:\d\d:\d\d)")
RE_RAM = re.compile(r"RAM (\d+)/(\d+)MB")
RE_GR3D = re.compile(r"GR3D_FREQ (\d+)%(?:@\[?(\d+)\]?)?")
RE_TJ = re.compile(r"\btj@(-?[\d.]+)C")
RE_GPU = re.compile(r"\bgpu@(-?[\d.]+)C", re.I)
RE_VDDIN = re.compile(r"\bVDD_IN (\d+)mW/(\d+)mW")


def tegrastats_ayristir(satirlar):
    """tegrastats satırlarını sözlüklere çevirir. Eksik alan -> nan (JetPack sürümüne göre alanlar değişir)."""
    nan = float("nan")
    cikti = []
    for i, s in enumerate(satirlar):
        def al(rx, g=1, d=nan):
            m = rx.search(s)
            return float(m.group(g)) if m and m.group(g) is not None else d
        cikti.append(dict(t=i, ram_kul=al(RE_RAM, 1), ram_top=al(RE_RAM, 2), gr3d_yuzde=al(RE_GR3D, 1),
                          gr3d_mhz=al(RE_GR3D, 2), gpu_c=al(RE_GPU), tj_c=al(RE_TJ), vdd_in_w=al(RE_VDDIN, 1) / 1000))
    return cikti


def kisma_baslangici(satir_dict, esik=0.03):
    """Günlükten: GPU saati ilk örneğin esik oranı kadar altına inen ilk saniye (kısma ya da mod değişimi)."""
    f0 = st.median(r["gr3d_mhz"] for r in satir_dict[:5])
    for r in satir_dict:
        if r["gr3d_mhz"] < f0 * (1 - esik):
            return r["t"]
    return None


def bolum_b_c():
    print("\n=== B: SENTETİK örnek günlük (Jetson'dan alınmadı) ve tegrastats ayrıştırıcı ===")
    tum, sonuc = [], []
    for mod in MODLAR:
        for model in MODELLER:
            sat, fps, ilk_sim = benzet(mod, model)
            tum.append((mod, model, sat))
            d = tegrastats_ayristir(sat)
            ilk_gunluk = kisma_baslangici(d)
            md = MODELLER[model]
            Pk = guc(MODLAR[mod], md["a"])
            Tinf = tsonsuz(Pk)
            T0 = tsonsuz(PSTAT)
            t_coz = TAU * math.log((Tinf - T0) / (Tinf - TTHR)) if Tinf > TTHR else None
            son = slice(-60, None)
            sonuc.append(dict(mod=mod, model=model, fps_ilk=st.mean(fps[:20]), fps_son=st.mean(fps[son]),
                              w_son=st.mean(r["vdd_in_w"] for r in d[son]), tj_maks=max(r["tj_c"] for r in d),
                              mhz_son=st.mean(r["gr3d_mhz"] for r in d[son]), ilk_gunluk=ilk_gunluk,
                              ilk_sim=ilk_sim, t_coz=t_coz, map=md["map"], fps_seri=fps, tj_seri=[r["tj_c"] for r in d]))
    log = CIKTI / "0027_ornek_tegrastats.log"
    log.write_text("\n".join(s for _, _, sat in tum for s in sat) + "\n", encoding="utf-8")
    print(f"günlük: {log.name}, {sum(len(s) for _, _, s in tum)} satır (6 koşu x {SURE} s, 1 s aralık)")
    print("örnek satır (MAXN, m, 1. saniye):")
    print("  " + tum[2][2][0])
    print("örnek satır (MAXN, m, 200. saniye):")
    print("  " + tum[2][2][200])
    # CSV
    csvy = CIKTI / "0027_tegrastats.csv"
    alan = ["mod", "model", "t", "ram_kul", "ram_top", "gr3d_yuzde", "gr3d_mhz", "gpu_c", "tj_c", "vdd_in_w"]
    with open(csvy, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=alan)
        w.writeheader()
        n = 0
        for mod, model, sat in tum:
            for r in tegrastats_ayristir(sat):
                w.writerow(dict(mod=mod, model=model, **r))
                n += 1
    print(f"CSV: {csvy.name}, {n} satır; ilk satır ayrıştırma sonucu:")
    r0 = tegrastats_ayristir(tum[2][2][:1])[0]
    print("  " + ", ".join(f"{k}={v}" for k, v in r0.items()))
    # eksik alan sınaması
    r1 = tegrastats_ayristir(["RAM 100/200MB GR3D_FREQ 0%"])[0]
    print("eksik alanlı satır (GR3D_FREQ 0%, sıcaklık yok): gr3d_mhz=", r1["gr3d_mhz"], " tj_c=", r1["tj_c"], "(nan beklenir)")
    print("\nKısma başlangıcı: günlükten (GPU saati %3 düştüğü ilk saniye), benzetimden ve çözümsel t*")
    print("mod   model  T_inf(C)  t*_cozumsel(s)  ilk_gunluk(s)  ilk_benzetim(s)")
    for r in sonuc:
        Tinf = tsonsuz(guc(MODLAR[r["mod"]], MODELLER[r["model"]]["a"]))
        tc = f"{r['t_coz']:.1f}" if r["t_coz"] else "-"
        print(f"{r['mod']:<5} {r['model']:<5} {Tinf:8.1f}  {tc:>14}  {str(r['ilk_gunluk']):>13}  {str(r['ilk_sim']):>14}")
    print("\n=== C: tarama tablosu (sentetik günlükten; son 60 s ortalaması = kararlı durum) ===")
    print("mod   model  s_max   FPS_ilk  FPS_kararli  dusus%  W_kararli  FPS/W   tj_maks(C)  GPU_MHz_son  mAP(ornek)")
    for r in sonuc:
        dus = 100 * (1 - r["fps_son"] / r["fps_ilk"])
        print(f"{r['mod']:<5} {r['model']:<5}  {MODLAR[r['mod']]:.3f}  {r['fps_ilk']:7.1f}  {r['fps_son']:11.1f}  {dus:6.1f}  "
              f"{r['w_son']:9.2f}  {r['fps_son'] / r['w_son']:6.2f}  {r['tj_maks']:10.1f}  {r['mhz_son']:11.0f}  {r['map']:.3f}")
    # karar
    hedef_fps, harita = 100.0, 0.45
    print(f"\nKarar kuralı: kararlı FPS >= {hedef_fps:.0f} ve mAP >= {harita}; en büyük FPS/W kazanır")
    aday = [r for r in sonuc if r["fps_son"] >= hedef_fps and r["map"] >= harita]
    for r in sonuc:
        durum = "geçer" if r in aday else "elenir (" + ("FPS" if r["fps_son"] < hedef_fps else "mAP") + ")"
        print(f"  {r['mod']:<5} {r['model']:<2} FPS/W={r['fps_son'] / r['w_son']:6.2f}  {durum}")
    en = max(aday, key=lambda r: r["fps_son"] / r["w_son"])
    print(f"seçim: model {en['model']}, mod {en['mod']} (FPS/W {en['fps_son'] / en['w_son']:.2f}, kararlı FPS {en['fps_son']:.1f})")
    # ilk-FPS tuzağı: mAP tabanı 0,50 iken yalnız model m geçer
    print("Tuzak sınaması: mAP >= 0.50 ve FPS >= 100")
    for ad_, anahtar in (("ilk 20 s FPS", "fps_ilk"), ("kararlı FPS", "fps_son")):
        gecen = [f"{r['mod']}/{r['model']} ({r[anahtar]:.1f})" for r in sonuc if r["map"] >= 0.50 and r[anahtar] >= hedef_fps]
        print(f"  {ad_}: geçen = {gecen if gecen else 'hiçbiri'}")
    return sonuc


# ================================================================= D: bu makinedeki GPU ölçümü
class Izle:
    def __init__(self):
        self.satir, self.dur = [], False
        self.p = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=power.draw,temperature.gpu,clocks.sm,utilization.gpu,memory.used",
             "--format=csv,noheader,nounits", "-lms", "500"], stdout=subprocess.PIPE, text=True)
        self.th = threading.Thread(target=self._oku, daemon=True)
        self.th.start()

    def _oku(self):
        for s in self.p.stdout:
            try:
                v = [float(x) for x in s.strip().split(",")]
                self.satir.append((time.time(), *v))
            except ValueError:
                pass

    def pencere(self, t0, t1):
        return [r[1:] for r in self.satir if t0 <= r[0] <= t1]

    def kapat(self):
        self.p.terminate()


def bolum_d():
    import torch
    from ultralytics import YOLO
    torch.manual_seed(SEED)
    print("\n=== D: bu makinede GERÇEK ölçüm (RTX 5070 Ti; GPU canlı uygulamayla paylaşımlı) ===")
    print(f"torch {torch.__version__}, GPU {torch.cuda.get_device_name(0)}")
    izle = Izle()
    time.sleep(3)
    bos = izle.pencere(time.time() - 3, time.time())
    bos_w = st.mean(r[0] for r in bos)
    print(f"boşta (ölçüm başı, 3 s): {bos_w:.1f} W, {st.mean(r[1] for r in bos):.0f} C, SM {st.mean(r[2] for r in bos):.0f} MHz, "
          f"GPU %{st.mean(r[3] for r in bos):.0f}, bellek {st.mean(r[4] for r in bos):.0f} MiB (canlı uygulama dahil)")
    B, SZ, SURE_OLC, TEKRAR = 8, 640, 12.0, 2
    x = torch.randn(B, 3, SZ, SZ, device="cuda").half()
    sonuc = []
    for ad in ("n", "s", "m"):
        net = YOLO(f"yolo11{ad}.yaml").model.eval().half().cuda()
        npar = sum(p.numel() for p in net.parameters())
        agir_mib = sum(p.numel() * p.element_size() for p in net.parameters()) / 2 ** 20
        torch.cuda.reset_peak_memory_stats()
        satir = dict(model=ad, parametre_m=npar / 1e6, agirlik_mib=agir_mib, tekrar=[])
        with torch.inference_mode():
            for _ in range(15):
                net(x)
            torch.cuda.synchronize()
            satir["tepe_mib_b8"] = torch.cuda.max_memory_allocated() / 2 ** 20
            torch.cuda.reset_peak_memory_stats()
            net(x[:1])
            torch.cuda.synchronize()
            satir["tepe_mib_b1"] = torch.cuda.max_memory_allocated() / 2 ** 20
            for _ in range(TEKRAR):
                t0 = time.time()
                n = 0
                while time.time() - t0 < SURE_OLC:
                    for _ in range(10):
                        net(x)
                    torch.cuda.synchronize()
                    n += 10
                t1 = time.time()
                pen = izle.pencere(t0 + 1, t1)
                satir["tekrar"].append(dict(fps=n * B / (t1 - t0), w=st.mean(r[0] for r in pen), c=max(r[1] for r in pen),
                                            mhz=st.mean(r[2] for r in pen), util=st.mean(r[3] for r in pen)))
        del net
        torch.cuda.empty_cache()
        sonuc.append(satir)
    print(f"YOLO11 (rastgele ağırlık, hız ağırlıktan bağımsız) FP16, batch {B}, {SZ}x{SZ}, her biri {TEKRAR} x {SURE_OLC:.0f} s")
    print("model  param(M)  agirlik(MiB)  tepe_b1(MiB)  tepe_b8(MiB)  FPS(t1,t2)        W(t1,t2)      FPS/W (ham)  C_maks  SM(MHz)")
    for r in sonuc:
        a, b = r["tekrar"]
        fps = st.mean((a["fps"], b["fps"]))
        w = st.mean((a["w"], b["w"]))
        r["fps"], r["w"], r["c"] = fps, w, max(a["c"], b["c"])
        print(f"{r['model']:<5} {r['parametre_m']:8.2f}  {r['agirlik_mib']:11.1f}  {r['tepe_mib_b1']:12.1f}  {r['tepe_mib_b8']:12.1f}  "
              f"{a['fps']:7.1f},{b['fps']:7.1f}  {a['w']:6.1f},{b['w']:6.1f}  {fps / w:11.2f}  {r['c']:6.0f}  {a['mhz']:.0f}")
    print(f"not: ham W boşta tabanı ({bos_w:.1f} W) ve canlı uygulamanın yükünü içerir; net W = ham - boşta:")
    for r in sonuc:
        net_w = r["w"] - bos_w
        print(f"  model {r['model']}: net {net_w:.1f} W, net FPS/W {r['fps'] / net_w:.2f}" if net_w > 5 else
              f"  model {r['model']}: net {net_w:.1f} W (gürültü sınırında, FPS/W hesaplanmadı)")
    # kopya maliyeti
    print("\n-- Kopya maliyeti: 8 x 1080p NV12 kare (ana bellek -> GPU), 50 tekrar")
    nbayt = 8 * 1920 * 1080 * 3 // 2
    host = torch.empty(nbayt, dtype=torch.uint8)
    pin = torch.empty(nbayt, dtype=torch.uint8).pin_memory()
    dev = torch.empty(nbayt, dtype=torch.uint8, device="cuda")
    olc = {}
    for ad, h in (("sayfalanabilir", host), ("sabitlenmis (pinned)", pin)):
        for _ in range(5):
            dev.copy_(h)
        torch.cuda.synchronize()
        sure = []
        for _ in range(50):
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            dev.copy_(h)
            e1.record()
            torch.cuda.synchronize()
            sure.append(e0.elapsed_time(e1))
        med = st.median(sure)
        olc[ad] = med
        print(f"{ad}: medyan {med:.3f} ms ({nbayt / 2 ** 20:.1f} MiB), {nbayt / med / 1e6:.1f} GB/s")
    kare_ms = olc["sabitlenmis (pinned)"] / 8
    print(f"kare başına kopya (pinned) {kare_ms:.3f} ms; 16 akış x 30 kare/s = 480 kare/s -> {480 * kare_ms / 10:.1f}% kopya zamanı "
          f"(Jetson birleşik bellekte bu kopya yok)")
    izle.kapat()
    return sonuc, bos_w, olc


# ================================================================= bellek bütçesi (elle formül, ölçülen model belleğiyle)
def bolum_bellek(gpu):
    print("\n=== Bellek bütçesi: N_max = floor((M_top - M_os - M_ctx - M_model) / m_akis) ===")
    ref = {r["model"]: r for r in gpu}
    nv12 = lambda w, h: w * h * 3 // 2 / 2 ** 20
    tens = 3 * 640 * 640 * 2 / 2 ** 20
    print(f"1080p NV12 yüzeyi {nv12(1920, 1080):.3f} MiB, 4K NV12 yüzeyi {nv12(3840, 2160):.3f} MiB, FP16 giriş tensörü {tens:.3f} MiB")
    print("m_akis = havuz x NV12 + 2 x tensör + 10 (meta, izleyici; varsayım) MiB; havuz = 16 yüzey; M_ctx = 300 MiB (varsayım)")
    print("kart            M_top   M_os   model  m_akis(MiB)  N_max")
    for kart, top, os_ in (("Orin Nano 8 GB", 7620, 2500), ("Orin NX 16 GB", 15656, 1800)):
        for ad, w, h in (("1080p", 1920, 1080), ("4K", 3840, 2160)):
            m_akis = 16 * nv12(w, h) + 2 * tens + 10
            mm = ref["m"]["tepe_mib_b8"]
            nmax = math.floor((top - os_ - 300 - mm) / m_akis)
            print(f"{kart:<15} {top:5d}  {os_:5d}  m b8={mm:6.0f}  {m_akis:9.1f} ({ad})  {nmax}")


# ================================================================= E: DLA denetimi
def bolum_e():
    import tensorrt as trt
    print("\n=== E: TensorRT DLA denetimi (bu makinede) ===")
    L = trt.Logger(trt.Logger.ERROR)
    b = trt.Builder(L)
    print(f"TensorRT {trt.__version__}; builder.num_DLA_cores = {b.num_DLA_cores}")
    onnx = CIKTI / "tmp0026" / "yolo11n_f32.onnx"
    if not onnx.exists():
        print("yolo11n_f32.onnx yok: katman denetimi atlandı")
        return
    net = b.create_network(0)
    pr = trt.OnnxParser(net, L)
    ok = pr.parse_from_file(str(onnx))
    c = b.create_builder_config()
    kabul = sum(1 for i in range(net.num_layers) if c.can_run_on_DLA(net.get_layer(i)))
    print(f"yolo11n ONNX ayrıştırıldı: {ok}, {net.num_layers} katman; can_run_on_DLA True: {kabul}")
    print("yorum: DLA çekirdeği 0 olduğu için False sayısı DLA desteği hakkında bilgi VERMEZ; denetim Jetson'da yapılmalıdır")


# ================================================================= F: Jetson komutları ve gerçek tarama işlevi
JETSON_KOMUTLARI = """\
sudo nvpmodel -q                       # geçerli güç modu adı ve numarası
sudo nvpmodel -q --verbose             # tüm parametreler
sudo nvpmodel -m 0                     # mod 0 (çoğu kartta MAXN); bazı modlar yeniden başlatma ister
sudo jetson_clocks                     # saatleri azami değerde sabitler (DVFS kapanır; kısma yine çalışır)
sudo jetson_clocks --show              # geçerli saat ve sıcaklık durumu
sudo jetson_clocks --store ; sudo jetson_clocks --restore   # eski saatleri sakla / geri yükle
sudo tegrastats --interval 1000 --logfile tegra.log         # 1 s aralıkla günlük
trtexec --onnx=model.onnx --useDLACore=0 --fp16 --allowGPUFallback --saveEngine=model_dla.plan
trtexec --loadEngine=model_dla.plan --useDLACore=0 --duration=60   # DLA'da hız
# Python API: config.default_device_type = trt.DeviceType.DLA ; config.DLA_core = 0
#             config.set_flag(trt.BuilderFlag.GPU_FALLBACK)"""


def jetson_tarama(modlar=((0, "MAXN"), (1, "15W")), modeller=("n", "s", "m"), sure=300):
    """Jetson'da çalışır (çalıştırılmadı): her (mod, model) için nvpmodel, jetson_clocks, tegrastats ve ölçüm betiği."""
    if shutil.which("tegrastats") is None:
        return None
    sonuc = []
    for no, ad in modlar:
        subprocess.run(["sudo", "nvpmodel", "-m", str(no)], check=True)
        subprocess.run(["sudo", "jetson_clocks"], check=True)
        for m in modeller:
            log = TMP / f"tegra_{ad}_{m}.log"
            ts = subprocess.Popen(["tegrastats", "--interval", "1000", "--logfile", str(log)])
            try:
                fps = olc_fps(m, sure)          # kullanıcının ölçüm işlevi (örn. trtexec ya da hat)
            finally:
                ts.terminate()
            d = tegrastats_ayristir(log.read_text().splitlines())
            sonuc.append((ad, m, fps, st.mean(r["vdd_in_w"] for r in d[-60:]), max(r["tj_c"] for r in d)))
    return sonuc


def olc_fps(model, sure):
    raise NotImplementedError("Jetson'da trtexec ya da DeepStream hattı çağrılır")


# ================================================================= şekiller
def sekiller(sonuc, gpu):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    t = np.arange(SURE)
    for r in sonuc:
        if r["model"] != "m" and not (r["model"] == "s" and r["mod"] == "MAXN"):
            continue
        ax[0].plot(t, r["tj_seri"], label=f"{r['mod']} / model {r['model']}")
        ax[1].plot(t, r["fps_seri"], label=f"{r['mod']} / model {r['model']}")
    ax[0].axhline(TTHR, color="k", ls="--", lw=1)
    ax[0].text(5, TTHR + 1, "kısma eşiği (örnek)", fontsize=8)
    for a, y in zip(ax, ("tj (C)", "FPS")):
        a.set_xlabel("zaman (s)")
        a.set_ylabel(y)
        a.legend(fontsize=8)
        a.grid(alpha=.3)
    fig.suptitle("Sentetik günlük (benzetim, Jetson'dan alınmadı): sıcaklık ve FPS", fontsize=10)
    fig.tight_layout()
    fig.savefig(CIKTI / "0027_termal_kisma.png", dpi=110)
    plt.close(fig)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ad = [r["model"] for r in gpu]
    ax[0].bar(ad, [r["fps"] for r in gpu])
    ax[0].set_ylabel("FPS (RTX 5070 Ti, FP16, batch 8)")
    ax[1].bar(ad, [r["w"] for r in gpu], color="tab:orange")
    ax[1].set_ylabel("ham güç (W, nvidia-smi)")
    for a in ax:
        a.set_xlabel("YOLO11 boyutu")
        a.grid(alpha=.3, axis="y")
    fig.suptitle("Gerçek ölçüm: model boyutu, hız ve güç", fontsize=10)
    fig.tight_layout()
    fig.savefig(CIKTI / "0027_fps_guc.png", dpi=110)
    plt.close(fig)
    print("\nPNG: cikti/0027_termal_kisma.png, cikti/0027_fps_guc.png")


def main():
    t0 = time.time()
    print(f"Python {sys.version.split()[0]}, numpy {np.__version__}, tohum {SEED}")
    bolum_a()
    sonuc = bolum_b_c()
    gpu, bos_w, olc = bolum_d()
    bolum_bellek(gpu)
    bolum_e()
    print("\n=== F: Jetson komutları (bu makinede ÇALIŞTIRILMADI) ===")
    print(JETSON_KOMUTLARI)
    print("\njetson_tarama():", "tegrastats yok -> çalıştırılmadı; yukarıdaki örnek günlük kullanıldı"
          if jetson_tarama() is None else "çalıştı")
    sekiller(sonuc, gpu)
    print(f"toplam süre {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
```

#### Çıktı

```
Python 3.12.10, numpy 2.4.6, tohum 27
=== A: elle örnek (ara sayılar) ===
varsayım: P_stat=3.0 W, P_dyn=22.0 W, T_a=30.0 C, R_th=3.0 C/W, tau=60.0 s -> C=20.0 J/C, T_esik=85.0 C
-- 1) güç ve kararlı sıcaklık: model m, MAXN (s=1)
P = 3.0 + 1.0*22.0*1^3 = 25.00 W;  T_inf = 30.0 + 25.00*3.0 = 105.00 C;  T_0 (boşta) = 30.0 + 3.0*3.0 = 39.00 C
-- 2) kısmaya kadar süre
t* = tau*ln((T_inf-T_0)/(T_inf-T_esik)) = 60.0*ln((105.00-39.00)/(105.00-85.0)) = 60.0*ln(3.3000) = 71.64 s
-- 3) sürdürülebilir saat ve FPS
P_izin = (T_esik-T_a)/R_th = (85.0-30.0)/3.0 = 18.33 W;  s_s = ((P_izin-P_stat)/(a*P_dyn))^(1/3) = ((18.33-3.0)/22.0)^(1/3) = 0.8866
FPS_s = 105.0*0.8866 = 93.10;  düşüş = 11.3%;  FPS/W = 93.10/18.33 = 5.078
-- 4) FPS/W saatle: FPS ~ s, P - P_stat ~ s^3 (P_stat küçükse FPS/W ~ 1/s^2)
s=1.0000: P=25.00 W, FPS=105.0, FPS/W=4.200
s=0.8171: P=15.00 W, FPS=85.8, FPS/W=5.719
s=0.6000: P=7.75 W, FPS=63.0, FPS/W=8.127
-- 5) DLA geri düşme (varsayımsal sayılar): GPU'da tüm ağ 9,0 ms; DLA'da %80 katman 14,0 ms, kalan %20 GPU'da 1,8 ms, 2 geçişte 0,4 ms
gecikme = 14.0+1.8+2*0.4 = 16.6 ms (GPU'ya göre 1.84 kat); işlem hızı (boru hattı) = min(1/14.0, 1/(1.8+0.8)) = 71.4 kare/s DLA, GPU yükü 2.6 ms/kare (tam ağ 9.0 ms/kare)
   GPU serbest kalan zaman: 6.4 ms/kare -> başka işe verilir
-- 6) kareyi kopyalamak: 1080p NV12 = 1920*1080*1.5 = 3110400 bayt = 2.966 MiB; 4K NV12 = 11.865 MiB
   16 akış x 30 kare/s x 2.966 MiB = 1.390 GiB/s kopya (ayrık GPU'da PCIe'den geçer; Jetson'da sıfır kopya)

=== B: SENTETİK örnek günlük (Jetson'dan alınmadı) ve tegrastats ayrıştırıcı ===
günlük: 0027_ornek_tegrastats.log, 1800 satır (6 koşu x 300 s, 1 s aralık)
örnek satır (MAXN, m, 1. saniye):
  12-03-2026 10:00:00 RAM 4212/15656MB (lfb 6x4MB) SWAP 0/7828MB (cached 0MB) CPU [36%@1344 33%@1344 36%@1344 38%@1344 31%@1344 27%@1344 34%@1344 43%@1344] EMC_FREQ 31%@3199 GR3D_FREQ 95%@[918] VIC_FREQ 115 APE 200 CPU@36.0C SOC2@32C SOC0@33.0C gpu@38.0C tj@40.0C SOC1@32C VDD_IN 24981mW/24981mW VDD_CPU_CV 1546mW/1546mW VDD_SOC 1170mW/1150mW
örnek satır (MAXN, m, 200. saniye):
  12-03-2026 10:03:20 RAM 4211/15656MB (lfb 6x4MB) SWAP 0/7828MB (cached 0MB) CPU [39%@1344 35%@1344 36%@1344 31%@1344 30%@1344 39%@1344 33%@1344 37%@1344] EMC_FREQ 31%@3199 GR3D_FREQ 95%@[814] VIC_FREQ 115 APE 200 CPU@81.3C SOC2@77C SOC0@78.3C gpu@83.3C tj@85.3C SOC1@77C VDD_IN 18345mW/18345mW VDD_CPU_CV 1583mW/1583mW VDD_SOC 1119mW/1150mW
CSV: 0027_tegrastats.csv, 1800 satır; ilk satır ayrıştırma sonucu:
  t=0, ram_kul=4212.0, ram_top=15656.0, gr3d_yuzde=95.0, gr3d_mhz=918.0, gpu_c=38.0, tj_c=40.0, vdd_in_w=24.981
eksik alanlı satır (GR3D_FREQ 0%, sıcaklık yok): gr3d_mhz= nan  tj_c= nan (nan beklenir)

Kısma başlangıcı: günlükten (GPU saati %3 düştüğü ilk saniye), benzetimden ve çözümsel t*
mod   model  T_inf(C)  t*_cozumsel(s)  ilk_gunluk(s)  ilk_benzetim(s)
MAXN  n         78.6               -           None            None
MAXN  s         91.8           123.0            122             122
MAXN  m        105.0            71.6             72              72
15W   n         60.6               -           None            None
15W   s         67.8               -           None            None
15W   m         75.0               -           None            None

=== C: tarama tablosu (sentetik günlükten; son 60 s ortalaması = kararlı durum) ===
mod   model  s_max   FPS_ilk  FPS_kararli  dusus%  W_kararli  FPS/W   tj_maks(C)  GPU_MHz_son  mAP(ornek)
MAXN  n      1.000    409.7        409.8    -0.0      16.17   25.34        78.6          918  0.395
MAXN  s      1.000    229.6        219.5     4.4      18.36   11.95        85.5          877  0.470
MAXN  m      1.000    105.0         93.2    11.3      18.35    5.08        85.6          814  0.515
15W   n      0.817    334.7        334.9    -0.1      10.20   32.82        60.8          750  0.395
15W   s      0.817    187.2        188.2    -0.5      12.59   14.95        68.0          750  0.470
15W   m      0.817     85.8         85.7     0.2      15.01    5.71        75.0          750  0.515

Karar kuralı: kararlı FPS >= 100 ve mAP >= 0.45; en büyük FPS/W kazanır
  MAXN  n  FPS/W= 25.34  elenir (mAP)
  MAXN  s  FPS/W= 11.95  geçer
  MAXN  m  FPS/W=  5.08  elenir (FPS)
  15W   n  FPS/W= 32.82  elenir (mAP)
  15W   s  FPS/W= 14.95  geçer
  15W   m  FPS/W=  5.71  elenir (FPS)
seçim: model s, mod 15W (FPS/W 14.95, kararlı FPS 188.2)
Tuzak sınaması: mAP >= 0.50 ve FPS >= 100
  ilk 20 s FPS: geçen = ['MAXN/m (105.0)']
  kararlı FPS: geçen = hiçbiri

=== D: bu makinede GERÇEK ölçüm (RTX 5070 Ti; GPU canlı uygulamayla paylaşımlı) ===
torch 2.15.0+cu132, GPU NVIDIA GeForce RTX 5070 Ti
boşta (ölçüm başı, 3 s): 84.8 W, 48 C, SM 2895 MHz, GPU %40, bellek 5888 MiB (canlı uygulama dahil)
YOLO11 (rastgele ağırlık, hız ağırlıktan bağımsız) FP16, batch 8, 640x640, her biri 2 x 12 s
model  param(M)  agirlik(MiB)  tepe_b1(MiB)  tepe_b8(MiB)  FPS(t1,t2)        W(t1,t2)      FPS/W (ham)  C_maks  SM(MHz)
n         2.62          5.0          59.2         126.4    416.9,  394.6   131.2, 131.5         3.09      54  2887
s         9.46         18.0          75.6         237.1    358.2,  340.8   161.8, 160.7         2.17      56  2872
m        20.11         38.4         116.9         533.5    219.9,  218.3   193.4, 194.5         1.13      62  2872
not: ham W boşta tabanı (84.8 W) ve canlı uygulamanın yükünü içerir; net W = ham - boşta:
  model n: net 46.6 W, net FPS/W 8.71
  model s: net 76.4 W, net FPS/W 4.57
  model m: net 109.2 W, net FPS/W 2.01

-- Kopya maliyeti: 8 x 1080p NV12 kare (ana bellek -> GPU), 50 tekrar
sayfalanabilir: medyan 2.728 ms (23.7 MiB), 9.1 GB/s
sabitlenmis (pinned): medyan 0.825 ms (23.7 MiB), 30.2 GB/s
kare başına kopya (pinned) 0.103 ms; 16 akış x 30 kare/s = 480 kare/s -> 4.9% kopya zamanı (Jetson birleşik bellekte bu kopya yok)

=== Bellek bütçesi: N_max = floor((M_top - M_os - M_ctx - M_model) / m_akis) ===
1080p NV12 yüzeyi 2.966 MiB, 4K NV12 yüzeyi 11.865 MiB, FP16 giriş tensörü 2.344 MiB
m_akis = havuz x NV12 + 2 x tensör + 10 (meta, izleyici; varsayım) MiB; havuz = 16 yüzey; M_ctx = 300 MiB (varsayım)
kart            M_top   M_os   model  m_akis(MiB)  N_max
Orin Nano 8 GB   7620   2500  m b8=   534       62.1 (1080p)  68
Orin Nano 8 GB   7620   2500  m b8=   534      204.5 (4K)  20
Orin NX 16 GB   15656   1800  m b8=   534       62.1 (1080p)  209
Orin NX 16 GB   15656   1800  m b8=   534      204.5 (4K)  63

=== E: TensorRT DLA denetimi (bu makinede) ===
TensorRT 11.5.0.63; builder.num_DLA_cores = 0
yolo11n ONNX ayrıştırıldı: True, 894 katman; can_run_on_DLA True: 0
yorum: DLA çekirdeği 0 olduğu için False sayısı DLA desteği hakkında bilgi VERMEZ; denetim Jetson'da yapılmalıdır

=== F: Jetson komutları (bu makinede ÇALIŞTIRILMADI) ===
sudo nvpmodel -q                       # geçerli güç modu adı ve numarası
sudo nvpmodel -q --verbose             # tüm parametreler
sudo nvpmodel -m 0                     # mod 0 (çoğu kartta MAXN); bazı modlar yeniden başlatma ister
sudo jetson_clocks                     # saatleri azami değerde sabitler (DVFS kapanır; kısma yine çalışır)
sudo jetson_clocks --show              # geçerli saat ve sıcaklık durumu
sudo jetson_clocks --store ; sudo jetson_clocks --restore   # eski saatleri sakla / geri yükle
sudo tegrastats --interval 1000 --logfile tegra.log         # 1 s aralıkla günlük
trtexec --onnx=model.onnx --useDLACore=0 --fp16 --allowGPUFallback --saveEngine=model_dla.plan
trtexec --loadEngine=model_dla.plan --useDLACore=0 --duration=60   # DLA'da hız
# Python API: config.default_device_type = trt.DeviceType.DLA ; config.DLA_core = 0
#             config.set_flag(trt.BuilderFlag.GPU_FALLBACK)

jetson_tarama(): tegrastats yok -> çalıştırılmadı; yukarıdaki örnek günlük kullanıldı

PNG: cikti/0027_termal_kisma.png, cikti/0027_fps_guc.png
toplam süre 84 s
```

#### Çıktıyı okumak

- **A ve Elle örnek.** Bütün ara sayılar elle hesapla aynıdır (*t*\* = 71,64, *s*ₛ = 0,8866, FPS 93,10).
- **B.** Ayrıştırıcı 1800 satırı CSV'ye çevirdi. Kısma anı günlükten bulundu (72. ve 122. saniye) ve çözümsel *t*\* ile (71,6 ve 123,0) bir örnek aralığı içinde uyuştu; bu, formülün *kendi benzetimiyle* tutarlı olduğunu gösterir, gerçek Jetson'u doğrulamaz. Eksik alanlı satırda ayrıştırıcı `nan` verdi, çökmedi.
- **C.** MAXN'de s ve m modelleri kısıldı (FPS %4,4 ve %11,3 düştü, tj 85,5 ve 85,6 °C); 15 W'ta hiçbir model kısılmadı (tj en çok 75,0 °C). 15W/m ilk FPS 85,8, MAXN/m ilk FPS 105,0 ama kararlı 93,2. Tuzak sınaması (mAP ≥ 0,50, FPS ≥ 100): ilk 20 s FPS ile MAXN/m geçer; kararlı FPS ile hiçbiri geçmez. Bu sayılar benzetimden gelir.
- **D (gerçek).** YOLO11 n, s, m: FPS yaklaşık 406, 350, 219; ham güç 131,4, 161,3, 194,0 W. Ham FPS/W 3,09, 2,17, 1,13. Boşta taban 84,8 W canlı uygulamanın yüküdür; çıkarılınca net güç 46,6, 76,4, 109,2 W ve net FPS/W 8,71, 4,57, 2,01. Sıralama aynı: büyük model daha az verimli. Kopya: sabitlenmiş bellekle 0,825 ms, sayfalanabilirle 2,728 ms (8 kare); 480 kare/s için kopya zamanı %4,9 (pinned). Jetson'da bu kopya yoktur, ama bu makinedeki sayı Jetson'da kazanılacak şeyin ölçüsü değildir (Jetson bellek bant genişliği farklıdır).
- **Bellek.** Orin Nano 8 GB örneğinde 1080p 68 akış, 4K 20 akış; Orin NX 16 GB'ta 209 ve 63. Bu, bellekten gelen *üst* sınırdır; hesap sınırı (Ders 0026) çok daha önce gelir.
- **E.** DLA çekirdeği 0; denetim bilgi vermedi.

### Sık yapılan hatalar

**Hata 1: ilk saniyelerin FPS'si rapora yazılır.** Belirti: MAXN, model m, ilk 20 s FPS 105,0; kararlı 93,2 (sentetik günlük, 72. saniyede kısma). Kısıt "FPS ≥ 100" ilk değerle geçer, kararlı değerle geçmez. Çözüm: ölçüm penceresi *t*\*'dan sonra başlar ve en az birkaç *τ* sürer; *t*\* önceden hesaplanır, günlükte saat düşüşü aranır.

**Hata 2: güç modunu değiştirip saatleri sabitlemeden karşılaştırmak.** Belirti: aynı modelin iki ölçümü farklı çıkar, çünkü DVFS saati yükle birlikte oynatır. Çözüm: önce `nvpmodel -m`, sonra `jetson_clocks`, sonra ısın; ölçümle birlikte `nvpmodel -q` ve `jetson_clocks --show` çıktısını kaydet. Unutma: sabit saat kısmayı kaldırmaz (belgeye göre), yalnız saati tavanda tutar; ısıyı artırır.

**Hata 3: ham güç ve boşta tabanı karıştırmak.** Belirti: bu makinede boşta 84,8 W (canlı uygulama); model n ham FPS/W 3,09, net 8,71. Jetson'da `VDD_IN` kartın toplamıdır ve işletim sistemi dahil; bir alt rayı (`VDD_CPU_CV`) toplamla karşılaştırmak yanlıştır. Çözüm: aynı ray, aynı pencere, tabanı ayrı yaz. Net/ham ayrımı bir kez yazılır, sonra sabit kalır.

**Hata 4: tegrastats alan adlarını sabit sanmak.** Belirti: JetPack ya da kart değişince `tj@` yok olur, `GR3D_FREQ` `@[...]` olmadan gelir ya da `VDD_IN` adı değişir; sert bir ayrıştırıcı çöker ya da kayar. Çözüm: alan başına ayrı düzenli ifade, eksik alanda `nan`; ders kodu bunu sınadı (`GR3D_FREQ 0%` satırı, sıcaklık yok, `nan` verdi). Gerçek günlükle sına; bu derste gerçek Jetson günlüğü yoktu.

**Hata 5: DLA denetimi donanımsız yapılır.** Belirti: bu makinede `can_run_on_DLA` 894 katmanın 0'ı için True dedi. "YOLO11 DLA'da çalışmaz" sonucu çıkmaz: `num_DLA_cores=0` ve DLA'ya hedeflenmiş yapılandırma yok. Çözüm: denetim Jetson'da, doğru DLA çekirdeği ve duyarlıkla yapılır; geri düşen katman sayısı ve geçiş sayısı derleme günlüğünden okunur.

**Hata 6: model tablosundaki doğruluk başka veride alınır.** Belirti: örnek mAP sütunu ölçülmedi. Güç modu değişirse sayısal doğruluk değişmez (aynı ağırlık, aynı duyarlık), ama FP16'dan INT8'e geçmek ve DLA FP16 yürütmesi sayıyı değiştirebilir. Çözüm: karar tablosundaki mAP'ı hedef duyarlıkta, kendi doğrulama kümende, nihai motorla ölç (Ders 0015).

**Hata 7: bellek bütçesi yalnız modele göre yapılır.** Belirti: model 534 MB, kart 8 GB: "bol". Oysa işletim sistemi, bağlam ve kod çözücü yüzeyleri aynı havuzdan gider; 4K'da akış başına 204,5 MiB ve sınır 20 akıştır. Çözüm: *N*ₘₐₖₛ formülü ve ölçülmüş `tegrastats` `RAM` değeri; `lfb` küçülüyorsa parçalanma vardır.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Ders varsayımlarıyla (*T*ₐ = 30, *R*ₜₕ = 3,0, *τ* = 60 s, *T*₀ = 39, *T*ₑₛ = 85) bir model 22 W çekiyor. Kısma ne zaman başlar?

a) Hiç başlamaz: 22 W, 25 W'tan azdır

b) Yaklaşık 71,6 s

c) Yaklaşık 98,7 s

d) Yaklaşık 60 s: zaman sabitine eşit

**Soru 2.** Model m (*a* = 1, *f*₀ = 105) saatini *s* = 1'den *s* = 0,5'e indiriyor (`P_dur = 3`, `P_din = 22`). FPS/W kaç kat değişir?

a) 4 kat: 1/*s*²

b) Yaklaşık 2,17 kat

c) 2 kat: hız yarıya iner

d) Değişmez: FPS ve güç aynı oranda düşer

**Soru 3.** Aşağıdakilerden hangisi birleşik belleğin sonucudur?

a) GPU'nun belleği CPU'dan hızlıdır, çünkü ayrı yonga kullanır

b) TensorRT motoru bellek kullanmaz

c) Model belleği işletim sisteminden bağımsızdır

d) Kod çözücünün yazdığı yüzey GPU'ya kopyalanmaz, ama model, işletim sistemi ve yüzeyler aynı *M*ₜₒₚ'tan yer alır

**Soru 4.** `tegrastats` satırında `GR3D_FREQ 95%@[814]` ve `tj@85,3C`; modun tavan GPU saati 918 MHz. Bu satır neyi gösterir?

a) GPU yüklü (%95) ama saat tavanın %11 altında ve sıcaklık eşikte: ısıl kısma işareti

b) GPU %95 boş: kısma yok

c) Güç modu 814 MHz'e ayarlı: kısma değil mod tavanı

d) Bellek sınırlı: EMC yüzdesi yüksek

**Soru 5.** mAP ≥ 0,50 ve FPS ≥ 100 isteniyor. MAXN/m ilk FPS 105,0, kararlı 93,2; 15W/m kararlı 85,7. Doğru karar?

a) MAXN/m: ilk FPS yeterli

b) Hiçbiri geçmez: ya hızı ya da doğruluğu değiştir (daha iyi soğutma, *R*ₜₕ küçült; model ya da duyarlık değiştir)

c) 15W/m: FPS/W en yüksek olan

d) Ölçümü 20 saniye daha kısa tut

### Kendin yap

1. **Elle hesapla.** MAXN, model m (25 W). Soğutucu iyileşti: *R*ₜₕ = 2,0 °C/W, ısıl sığa aynı (*C*ₜₕ = 20). Kısma olur mu? Olursa *t*\* kaç s? Kısmanın hiç olmaması için *R*ₜₕ en çok kaç olmalı? **Cevap:**  `T_(∞)=30+25·2=80< 85`: kısma olmaz; *τ* = *R*ₜₕ*C*ₜₕ = 40 s, sıcaklık 80 °C'ye yaklaşır. Sınır: 30 + 25*R*ₜₕ ≤ 85 ⇒ *R*ₜₕ ≤ 2,2 °C/W. *R*ₜₕ = 2,2 ise `T_(∞) = 85` eşiğe eşittir (kısma sınırda; pratikte bir miktar pay bırak). Not: *R*ₜₕ ve *T*ₐ bu derste varsayımdır; kendi kartında *P* ve *T* çiftinden kararlı durumda *R*ₜₕ = (*T* − *T*ₐ)/*P* ile tahmin edilir.
2. **Bellek bütçesi.** Orin Nano 8 GB (*M*ₜₒₚ = 7620, *M*ᵢₛ = 2500, `M_ctx = 300`, model 533,5 MB). 4K akışlar (*m* = 204,5 MiB). 16 akış sığar mı? 21 akış? **Cevap:**  16 akış: 2500 + 300 + 533,5 + 16·204,5 = 6605,5 MB ≤ 7620: sığar (1014,5 MB pay). 20 akış: 7423,5 ≤ 7620: sığar. 21 akış: 7628 > 7620: sığmaz. *N*ₘₐₖₛ = 20 (koddaki 20). Pay 1 akıştan az olduğu için pratikte *lfb* ve çekirdek tamponları (varsayımda yok) 20'yi bile zorlar; sınırdan önce ≥ 10% pay bırak.
3. **Enerji kararı.** Sentetik günlükten model s: MAXN'de kararlı 219,5 FPS ve 18,36 W; 15W'ta 188,2 FPS ve 12,59 W. Kare başına enerji ve oran kaç? Hangi durumda MAXN'i seçersin? **Cevap:**  MAXN: 18,36/219,5 = 0,08364 J = 83,6 mJ/kare. 15W: 12,59/188,2 = 0,06690 J = 66,9 mJ/kare. Oran 1,250: MAXN %25 daha çok enerji harcar ve %16,6 daha hızlıdır (219,5/188,2 = 1,166). Kısıt FPS ≥ 200 ise 15W elenir ve MAXN seçilir; kısıt 100 ise 15W kazanır. Bu sayılar benzetimdendir; kendi kartında `tegrastats` `VDD_IN` ve hat FPS'i ile yeniden ölç.

## Cevaplar

### Konu 1: RTSP, FFmpeg ve donanım kod çözme

#### Önce hatırla

**Soru 1.** NV12'de *Y* düzlemi her piksel için 1 bayttır: 1920·1080 = 2 073 600. *U* ve *V* yarı çözünürlüktedir ve iç içe dizilir: 2 073 600/2 = 1 036 800 bayt. Toplam 3 110 400 bayt, yani piksel başına 1,5 bayt. RGB24 piksel başına 3 bayttır: 6 220 800. Float32 RGB piksel başına 12 bayttır: 24 883 200. Bu derste her bant genişliği hesabı bu üç sayıdan çıkar.

**Soru 2.** Sayfalanabilir bellekte sürücü veriyi önce kendi sabitlenmiş ara tamponuna kopyalar, sonra DMA ile GPU'ya yollar. Sabitlenmiş bellekte DMA doğrudan o sayfalardan okur; ara kopya yoktur ve kopya asenkron olabilir. Bu derste aynı 3,11 MB'lık NV12 karesi için ikisini ölçeceğiz (7. bölüm).

**Soru 3.** Toplam üretilen işi (FPS) artırır, ama batch dolana kadar bekleyen isteğin gecikmesini artırır. Triton'da bu bekleme üst sınırı `max_queue_delay_microseconds` ile verilir. Bu derste dört akıştan gelen kareleri kendimiz bir kuyrukta toplayıp batch'leyeceğiz (Ölçüm 9); takas aynıdır.

#### Kendini sına

**Soru 1: b)** Doğru: *B*₁ kendi çekiminden *M* *T* sonra elde edilen anahtar kareye bağlıdır. Gösterim sırasını korumak için alıcı da en az bu kadar bekler. 2·33,3 = 66,7 ms. Ölçüm: B'li akışta ilk paketin *pts* − *dts* farkı 2 kare ve ilk kare 3. paketten sonra çıktı.

**Soru 2: c)** Doğru: kayıp *j*. konumdaysa bozuk kare *G* − *j* − 1; *j* düzgün dağılırsa ortalama *G*/2 − 1: *G* = 30 için 14, *G* = 120 için 59. Ölçüm: *j* = 10 için 19, *j* = 40 (G = 120) için 79 kare.

**Soru 3: a)** Doğru: tüketici *μt*. kareyi işler, bu kare *μt*/*λ* anında üretildi; yaş *t* − *μt*/*λ* = 6·1/3 = 2 s. Ölçüm: 5,5 s'de 1854 ms (formül 1833 ms).

**Soru 4: d)** Doğru: `-hwaccel_output_format cuda` karenin VRAM'de kalmasını söyler; verilmezse kare CPU'ya indirilir. Bu derste indiren yol 826 FPS, sıfır kopya yol 2750 FPS verdi (tek koşu, gürültülü).

**Soru 5: b)** Doğru: adım 90 000/30 = 3000. (246 000 − 237 000)/3000 − 1 = 3 − 1 = 2 kare eksik. Kod: `k = round((b - a)/adim) - 1`.

### Konu 2: GStreamer ile video hattı

#### Önce hatırla

**Soru 1.** Yaş doğrusal büyür: *t* (1 − *μ*/*λ*) = 6 (1 − 20/30) = 2,0 s. Bu derste aynı formülün her kuyruk ayarında nasıl değiştiğini türetecek ve ölçeceğiz.

**Soru 2.** 1,5·1920·1080 = 3 110 400 bayt. `queue`'nun varsayılan bayt sınırı bu sayıya bölünecek (Matematik 1).

**Soru 3.** B karesi olunca kod çözme sırası (DTS) ile gösterim sırası (PTS) ayrılır. B'siz akışta PTS kare süresi kadar artar; iki ardışık PTS arası *k* kare süresi ise arada *k* − 1 kare kayıptır. Bu derste kaybı ped prob'uyla aynı yoldan sayacağız.

#### Kendini sına

**Soru 1: c)** Doğru: ⌈10 485 760/3 110 400⌉ = ⌈3,371⌉ = 4. Üç sınırın en küçüğü bağlar: bayt 4, süre 30, adet 200. 1205 sıkıştırılmış H.264 tamponu içindir (8704 bayt); orada süre sınırı (30) bağlar. Ölçüm 3 tabloyu basar.

**Soru 2: b)** Doğru: yaş (*K* − 1/2)*T* + *s* = 0,5·33,3 + 50 = 66,7 ms; kayıp 1 − *T*/*s* = 33,3%. Ölçüm: 67 ms ve %33,9 (satır 6). 1000 ms kayıpsız bloke kuyruğun yaşıdır (satır 1-3); kayıp sıfır, yaş büyüyor.

**Soru 3: d)** Doğru: `appsink`'te `max-buffers=0` sınırsızdır; kuyruk boşalır ve fazla kareyi appsink tutar. Ölçüm 4 satır 8: kuyruk yok, appsink sınırsız, 61 kare birikti, yaş 1080 ms. Sınırı kuyruğa koymak, sınırsız bir başka yer varken işe yaramaz.

**Soru 4: a)** Doğru: prob pede giren her tamponu görür; appsink atma kararını içeride verir. Ölçüm 4 satır 7: boşluk 0+0, atılan 60. Atılanı appsink sayacından ya da çekilen karelerin PTS'inden oku.

**Soru 5: c)** Doğru: kod çözücüden önceki tamponlar sıkıştırılmıştır ve birbirine bağlıdır; atılan P karesi sonraki karelerin referansını bozar. Kod çözücüden sonra her kare bağımsızdır; atmak yalnız o kareyi kaybettirir.

### Konu 3: DeepStream ile çok akışlı analitik

#### Önce hatırla

**Soru 1.** 1,5·1920·1080 = 3 110 400 bayt; ⌈10 485 760/3 110 400⌉ = 4 kare. Bu derste aynı sayı kopya bütçesinin birimi olacak (Matematik 1).

**Soru 2.** `drop=true` ve `max-buffers` dolu iken yeni gelen eskiyi iter. Prob appsink'in sink ped'inde atmadan önce çalıştığı için atılan kareyi de görür. Bu derste atma kararı `nvinfer`'in aralığında (interval) ve `nvstreammux`'un zaman aşımında verilir.

**Soru 3.** Dinamik şekilli motor yalnız profildeki en küçük ve en büyük şekil arasında çalışır; dışındaki şekil `setInputShape` hatası verir. `nvinfer`'in `batch-size` değeri motor profilinin üst sınırını aşamaz (Hata 5).

#### Kendini sına

**Soru 1: b)** Doğru: 480·3 110 400 = 1,49 GB/s. 0,37 GB/s 4 akışın değeridir; 11,9 GB/s kareyi RGB float32'ye çevirip ana bellekten kopyalamanın hızıdır. NVMM'de kod çözücü çıktısı zaten cihaz belleğindedir.

**Soru 2: d)** Doğru: *p* = 10/33,3 = 0,3; 1 + 3·0,3 = 1,9 (Ölçüm D: 1,900). Zaman aşımı ilk buffer'dan sonra başlar ve batch dolmadan itmeye izin verir; batch-size yalnız üst sınırdır.

**Soru 3: a)** Doğru: kesişim 90·75 = 6750, birleşim 16000 − 6750 = 9250, IoU 0,7297. Eşiği aşınca puanı düşük olan (B) elenir; yüksek puanlı kalır. İkisi birden elenmez.

**Soru 4: c)** Doğru: *f*/(*k* + 1) = 30/4 = 7,5 çıkarım/s; üç kare atlanır: *kT* = 3·33,3 = 100 ms çıkarımsız kalır (iki çıkarım arası (*k* + 1)*T* = 133 ms). Atlanan karelerde nesne meta verisi yoktur; takip öğesi aradaki konumu doldurur.

**Soru 5: b)** Doğru: ilk dört satır kutudur, sınıf puanları 4. satırdan başlar; satır 4 + 2 = 6, sütun 100: 6·8400 + 100 = 50 500. 100·84 + 2 çapa öncelikli (8400 × 84) düzene aittir; bu motorun çıktısı kanal önceliklidir.

### Konu 4: Proje: dört RTSP akışını DeepStream ile işlemek

#### Önce hatırla

**Soru 1.** `art_(batch) = (t_on + t_TRT + t_coz)/(k + 1) + t_ek`: atlanan batch'te ön işlem de, motor da, çözümleyici de çalışmaz; yalnız sabit *t*ₑₖ kalır. Bu derste izleyici süresi *t*ₜᵣₖ her batch'e eklenir ve model yük hesabının girdisi olur (Matematik 2).

**Soru 2.** Canlı kaynak beklemez; kuyruk dolunca kare atılır (ya da eskisi itilir). Bu derste atma kuralı "yeni gelen kare atılır"dır ve kare kaybı oranı bu atmanın ölçüsüdür.

**Soru 3.** Oluşturucu bayrağı ve `IInt8Calibrator` yoktur; ağ güçlü tiplidir ve nicemleme ONNX'teki QuantizeLinear / DequantizeLinear (Q/DQ) düğümleriyle açıktır. Bu derste Q/DQ'yu ModelOpt ekler; motor yine Python API ile derlenir.

#### Kendini sına

**Soru 1: b)** Doğru: *C* = 4/0,0227 = 176,2; *ρ* = 240/176,2 = 1,362; ℓ = 1 − 1/*ρ* = 0,266. %40,8 Ölçüm D'nin 8 akış, FP16, *k* = 0 kaybıdır (kendi `T_b`'si 27,6 ms); %73,4 çıkış payıdır (1/*ρ*), kayıp değil.

**Soru 2: c)** Doğru: NVDEC doğrusal ölçeklenir (`C_dec = Nf/u_dec ≈ 2257 − 2303` kare/s, dört, sekiz, on altı akışta aynı); 480 kare/s onun beşte birini kullanır. İzleyici yalnız %2,3'tür; en büyük pay çözümleyicidedir (%38,3).

**Soru 3: a)** Doğru: Ölçüm E: 135,6 + 14,1 + 6,2 ms. Kod çözme parçası 4, 8, 16 akışta 136-137 ms kaldı. Kuyruk bekleme gerçekten büyür (102 ms), ama 4 akışta 14 ms'dir; soru 4 akışı sorar.

**Soru 4: d)** Doğru: 1/(1 − 0,272 + 0,272/1,14) = 1/(0,728 + 0,2386) = 1/0,9666 = 1,034. 1,37 üst sınırdır (1/(1 − *f*) = 1/0,728 ve *s* → ∞); 1,14 yalnız motorun hızlanmasıdır. Ölçülen `T_b` oranı 1,131'di, ama farkın büyük kısmı değişmeyen aşamaların gürültüsüdür.

**Soru 5: b)** Doğru: 3a hat tek iş parçacıklıdan %21 hızlı çıktı (287,2 / 237,6), yani paralellik vardı, ama tam değildi. NVDEC %23'te. Kuyruk uzunluğu kaybın nedeni değil, yükü emen tampondur.

### Konu 5: Jetson: güç modu, bellek ve sıcaklık

#### Önce hatırla

**Soru 1.** Canlı hızda (kamera 30 kare/s) ve yeterince uzun pencerede; ölçüt kare kaybı ve gecikmedir. Dosyadan hızlı okuma "kapasite" verir, "sahada çalışır" demez. Bu ders aynı ilkeyi ısıya uygular: kısa ölçüm ısınmadan önceki hızı verir.

**Soru 2.** Hayır. Plan, derlendiği GPU mimarisine ve TensorRT sürümüne bağlıdır; zamanlama seçimi hedef donanımda ölçülerek yapılır. Motor Jetson'da derlenir. Bu dersin sonunda bunun bir sonucu daha çıkacak: motoru hangi güç modunda derlediğin de önemlidir.

**Soru 3.** İşlem yoğunluğu *I* (FLOP/bayt) ve roofline: *P* = min(*P*ₜₑₚₑ, *I*·*B*). Saat düşürmek yalnız hesap sınırlı işi yavaşlatır; bellek sınırlı iş EMC saatine bağlıdır. Bu derste "FPS ∝ saat" varsayımı hesap sınırlı model içindir.

#### Kendini sına

**Soru 1: c)** Doğru: `T_(∞) = 30 + 22·3 = 96`; *t*\* = 60 ln((96 − 39)/(96 − 85)) = 60 ln 5,182 = 98,7 s. 71,6 s 25 W (`T_(∞) = 105`) için çıkar. 96 > 85 olduğundan kısma vardır. *τ* kısma süresi değildir; *t*\* = *τ* yalnız ln'in 1 olduğu özel durumda çıkar.

**Soru 2: b)** Doğru: *P*(0,5) = 3 + 22/8 = 5,75 W; FPS = 52,5; FPS/W = 9,130; *s* = 1 için 4,200; oran 2,174. 1/*s*² = 4 yalnız `P_dur = 0` iken geçerlidir; durağan güç kazancı yarıdan fazla yer.

**Soru 3: d)** Doğru: CPU ve GPU aynı DRAM'i paylaşır; sıfır kopya mümkündür ve bütçe tektir. Ayrı bellek ve PCIe kopyası masaüstü ayrık GPU'nun özelliğidir (bu makinede 8 kare için 0,825 ms ölçüldü).

**Soru 4: a)** Doğru: yük yüksek, saat 814/918 = 0,887 (kodun Adım 3'teki *s*ₛ = 0,8866), sıcaklık eşikte. Yalnız mod tavanı olsaydı sıcaklık eşiğin çok altında olurdu (15W/m: 750 MHz, 75,0 °C). Bu satır sentetik günlüktendir; gerçek karta karar vermeden önce `nvpmodel -q` ile modu doğrula.

**Soru 5: b)** Doğru: kararlı FPS 93,2 ve 85,7 <100. *R*ₜₕ için `T_(∞) = 30 + 25R_th ≤ 85` ise *R*ₜₕ ≤ 2,2 °C/W; o zaman MAXN/m kısmadan 105 FPS verir. 15W/m'nin FPS/W'ı (5,71) kısıt sağlanmadan anlamsızdır.

## Ders özeti

- M tane B karesi, uçtan uca gecikmeye en az M·T ekler; f = 30 ve M = 2 için 66,7 ms. Uzun GOP bit hızını düşürür (G = 30: 2,09 Mb/s; G = 120: 1,52 Mb/s) ve kayıp sonrası bozuk görüntü süresini uzatır.
- Kuyruk kapasitesi: ham 1080p NV12'de 4, BGR'de 2, sıkıştırılmış H.264'te 30 kare. Aşırı yükte kayıp 1 − T/s her atan ayarda aynıdır; ayar yalnız gecikmeyi belirler. Canlı video için taze kareyi seç: leaky=downstream ya da appsink drop=true max-buffers=1.
- Bu makinede (PCIe, ayrık GPU) NV12 kopyası 16 akışta bile süre payının yaklaşık %4'üdür; asıl kayıp kareyi ana bellekte RGB float32'ye çevirip kopyalamaktır: 11,94 GB/s. Çözümleyici dört iş yapar: kanal öncelikli okuma, puan argmax'ı, eşik, merkez-boyut → köşe dönüşümü.
- T\_b bir kez ölçülür (4 akışta); N = 8 ve 16 için ρ = 30N·T\_b/B̄ hesaplanır ve kayıp ℓ = max(0, 1 − 1/ρ) önceden tahmin edilir. Ölçüm bu tahmini sınar.
- Kısma T∞ > T\_es ise vardır ve t\* formülüyle önceden hesaplanır. Kararlı FPS f₀·min(s\_maks, s\_s)'dir. Model ve mod, kararlı FPS ve FPS/W ile seçilir; ilk 20 saniyelik ölçüm yanıltır.

## Gezinme

- Önceki ders: Derin Öğrenme 8.4 — Toplu çıkarım ve model sunumu (yakında)
- Sonraki ders: Derin Öğrenme 8.6 — MLOps, izleme ve ML sistem tasarımı (yakında)
- Aşama dizini: [Derin Öğrenme 8 — Üretim, hız ve ML sistemleri: dizin](https://rose-omer.github.io/ml-yol-haritasi/asama-8/index.html)
- Kod (depo): [https://github.com/rose-omer/ml-yol-haritasi](https://github.com/rose-omer/ml-yol-haritasi)

## Kaynaklar

Kaynak 1: [FFmpeg belgesi — ffmpeg-protocols, RTSP bölümü](https://ffmpeg.org/ffmpeg-protocols.html#rtsp) — Konu 1: `rtsp_transport` (udp, tcp, udp\_multicast, http), `rtsp_flags` (`listen` dahil), `reorder_queue_size`, `timeout`, `listen_timeout`. Seçenek adları kurulu ikilinin `ffmpeg -h demuxer=rtsp` çıktısıyla da doğrulandı.

Kaynak 2: [FFmpeg belgesi — ffmpeg aracı](https://ffmpeg.org/ffmpeg.html) — Konu 1: `-hwaccel`, `-hwaccel_output_format`, `-benchmark`, `-stream_loop`, `-re`, `-threads`.

Kaynak 3: [FFmpeg belgesi — ffmpeg-formats](https://ffmpeg.org/ffmpeg-formats.html) — Konu 1: `nobuffer`, `probesize`, `analyzeduration`.

Kaynak 4:  — Konu 1: RTP, RTSP, SDP ve H.264 RTP yük biçimi, ilgili RFC'lerde tanımlıdır; bu aşamanın kaynak notunda metinleri yoktur, adıyla anıldı. NVDEC belge sayfası da bu aşamanın kaynak notunda yoktur; davranış kurulu ikiliyle ölçülerek gösterildi. GStreamer ve DeepStream belgeleri Ders 0024 ve 0025'in kaynağıdır.

Kaynak 5: [GStreamer belgesi — `queue`](https://gstreamer.freedesktop.org/documentation/coreelements/queue.html) — Konu 2: `max-size-buffers`, `max-size-bytes`, `max-size-time`, `leaky`. Sayfa bu makinede açılmadı; ayar adları ve varsayılanlar hatırlanarak yazıldı, `gst-inspect-1.0 queue` ile doğrulanmalı.

Kaynak 6: [GStreamer belgesi — `appsink`](https://gstreamer.freedesktop.org/documentation/app/appsink.html) — Konu 2: `drop`, `max-buffers`, `sync`, `emit-signals`, `try-pull-sample`.

Kaynak 7: [GStreamer belgesi — `rtspsrc`](https://gstreamer.freedesktop.org/documentation/rtsp/rtspsrc.html) — Konu 2: `latency`, `protocols`, `drop-on-latency`.

Kaynak 8: [GStreamer belgesi — `gst-launch-1.0`](https://gstreamer.freedesktop.org/documentation/tools/gst-launch.html) — Konu 2: ve [`gst-inspect-1.0`](https://gstreamer.freedesktop.org/documentation/tools/gst-inspect.html).

Kaynak 9: [GStreamer belgesi — GstPad (pad probe)](https://gstreamer.freedesktop.org/documentation/gstreamer/gstpad.html) — Konu 2: ve [hata ayıklama araçları (`GST_DEBUG`)](https://gstreamer.freedesktop.org/documentation/tutorials/basic/debugging-tools.html).

Kaynak 10:  — Konu 2: Jetson'da `nvv4l2decoder` ve `nvvidconv` NVIDIA belgesindedir (Jetson Linux ve DeepStream belgeleri, Ders 0025 ve 0027'nin kaynağı); bu makinede çalıştırılmadı.

Kaynak 11: [DeepStream SDK belgesi — Gst-nvstreammux](https://docs.nvidia.com/metropolis/deepstream/dev-guide/text/DS_plugin_gst-nvstreammux.html) — Konu 3: `batch-size`, `batched-push-timeout` (mikrosaniye), `width`, `height`, `live-source`. Konu 4: `batch-size`, `batched-push-timeout` (mikrosaniye), `live-source`.

Kaynak 12: [DeepStream SDK belgesi — Gst-nvinfer](https://docs.nvidia.com/metropolis/deepstream/dev-guide/text/DS_plugin_gst-nvinfer.html) — Konu 3: `interval`, `maintain-aspect-ratio`, `symmetric-padding`, `parse-bbox-func-name`, `custom-lib-path`, `network-type`, `cluster-mode`, `network-mode`, `onnx-file`, `model-engine-file`. Konu 4: `interval`, `network-mode`, `int8-calib-file`, `model-engine-file`, `batch-size`.

Kaynak 13: [DeepStream 9.2 — Service Maker for Python: Pipeline API](https://docs.nvidia.com/deepstream/9.2/text/DS_service_maker_python_intro_to_pipeline_api.md) — Konu 3: ve [Advanced Features](https://docs.nvidia.com/deepstream/9.2/text/DS_service_maker_python_advanced_features.md) — `Pipeline`, `add`, `link`, `start().wait()`, `BufferOperator`, `Probe`, `BatchMetadata`.

Kaynak 14: [DeepStream SDK belgesi — Quickstart](https://docs.nvidia.com/metropolis/deepstream/dev-guide/text/DS_Quickstart.html) — Konu 3: desteklenen platformlar (dGPU, Jetson Orin, Jetson Thor, ARM SBSA). Konu 4: desteklenen platformlar.

Kaynak 15:  — Konu 3: Sayfa dizini: [docs.nvidia.com/deepstream/9.2/llms.txt](https://docs.nvidia.com/deepstream/9.2/llms.txt) — `nvdsosd`, `nvmsgconv`, `nvmsgbroker` ve `deepstream-app` sayfaları orada listelenir; bu ders onların içeriğini okumadı, o parçalar hatırlanarak yazıldı.

Kaynak 16:  — Konu 3: GStreamer belgesi ve Ders 0024'ün kaynakları (öğe, ped, yetenek, `queue`, `appsink`).

Kaynak 17: [Nsight Systems kullanıcı kılavuzu](https://docs.nvidia.com/nsight-systems/UserGuide/index.html) — Konu 4: `nsys profile`, `nsys stats`; bu ders komutu yazdı, çalıştıramadı.

Kaynak 18: [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/) — Konu 4: güçlü tipli ağ, Q/DQ ile INT8, optimizasyon profili.

Kaynak 19:  — Konu 4: GStreamer belgesi (`queue` öğesi), Jetson Linux / `tegrastats` belgesi (Ders 0027'de kullanılacak) ve FFmpeg belgesi (`h264_cuvid`); resmî siteler.

Kaynak 20:  — Konu 4: Kapasite, yük ve Little yasası adımları temel kuyruk kuramıdır; kaynak notunda ayrı bir kaynağı yoktur ve bu derste ölçümle sınandı. `nvidia-smi` sorgu alanları (`utilization.gpu`, `utilization.decoder`, `memory.used`, `power.draw`) bu makinede çalıştırılarak denendi; `nvidia-smi dmon` bu makinede Windows'ta çalışmaz (yardım metni Linux der), komutu yalnız yazıldı.

Kaynak 21:  — Konu 5: Jetson Linux / `tegrastats` belgesi ve güç yönetimi (`nvpmodel`, `jetson_clocks`) bölümü: NVIDIA Jetson Linux Developer Guide (resmî site, kaynak notundaki "Jetson Linux / tegrastats belgesi"). Komutlar ve alan adları bu belgeye göre yazıldı, ama bu oturumda çevrimiçi satır satır doğrulanmadı ve cihazda çalıştırılmadı.

Kaynak 22:  — Konu 5: TensorRT Developer Guide ([docs.nvidia.com/deeplearning/tensorrt](https://docs.nvidia.com/deeplearning/tensorrt/)): DLA ile çalışma, `can_run_on_DLA`, `GPU_FALLBACK`, `trtexec` bayrakları. `num_DLA_cores` ve `can_run_on_DLA` bu makinede çalıştırıldı (sonuç: 0 çekirdek).

Kaynak 23:  — Konu 5: DeepStream SDK belgesi: JetPack ile gelen sürüm eşlemesi (tablo hafızadandır; sürüm notundan denetle).

Kaynak 24:  — Konu 5: Isıl RC modeli ve CMOS güç formülü temel devre bilgisidir; kaynak notunda ayrı bir kaynağı yoktur. Bu derste yalnız sentetik günlükle ve elle hesapla sınandı; gerçek Jetson'da ölçülmedi.

Kaynak 25:  — Konu 5: Gerçek ölçüm: `nvidia-smi --query-gpu=power.draw,temperature.gpu,clocks.sm,utilization.gpu,memory.used` (bu makinede çalıştırıldı); PyTorch `torch.cuda.max_memory_allocated`.

Takıldığın adımı yorumlara yaz; ders numarasını ve adımı belirt.
