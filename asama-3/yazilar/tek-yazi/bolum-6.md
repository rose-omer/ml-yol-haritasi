## 6. PyTorch ve eğitim pratiği

Kayıp yüzeyinin nasıl göründüğünü biliyoruz. Keskin vadiler, düz vadiler, grokking. Şimdi bu yüzeyde gerçekten yürüyen kodu yazmamız gerekiyor. Kod sessizce bozulursa yüzey bilgisi işe yaramaz. Bu bölüm PyTorch'u bir kara kutu olarak değil, kuralları olan bir makine olarak açıyor.

### Tensör bir dizi değil, bir bakış açısı

Bir tensörün verisi tek boyutlu, düz bir bellek dizisidir: depo (storage). Tensör nesnesi bu diziye bakan bir penceredir. Pencere üç sayıyla tarif edilir: şekil, adım (stride) ve ofset. Elemanın adresi şöyle bulunur:

adres(i₁,…,iₖ) = o + Σⱼ iⱼ·sⱼ

Transpoze veriyi kopyalamaz. Yalnız şekil ve adımı yer değiştirir. 3×4 bir `x` için adım (4, 1); `x.t()` için şekil (4, 3), adım (1, 4). `t[2, 1]` elemanının adresi 0 + 2·1 + 1·4 = 6. Aynı eleman `x[1, 2]`: 1·4 + 2·1 = 6.

Bu yüzden `view` her zaman mümkün değil. İki bitişik ekseni birleştirmek için sⱼ = nⱼ₊₁·sⱼ₊₁ gerekir. `x` için 4 = 4·1 sağlanır. `x.t()` için 1 ≠ 3·4 = 12: `x.t().view(12)` hata verir. `reshape` bu durumda sessizce kopya yapar. Yazdığın değerin orijinalde görünmemesi bu yüzden olur.

Autograd, ileri geçişte kaydedilen bir fiştir. Gradyan isteyen tensörle işlem yapınca PyTorch sonuca bir `grad_fn` iliştirir. `backward()` bu zinciri tersten yürür. Örnek: w = 3, x = 2, b = 1, z = wx + b, L = z². İleri geçişte z = 7, L = 49. Geri geçişte ∂L/∂z = 2z = 14. Sonuç: `dL/dw = 28`, `dL/db = 14`, girdi gradyan istemediği için `x.grad = None`.

`.grad` birikir. Aynı yaprakta `(w * 2).backward()` üç kez çağrılınca `w.grad` 2, 4, 6 olur. Bu bir tasarım kararı: bir değişken ifadede birden çok yerde geçebilir ve katkıların toplanması gerekir. Eğitim döngüsünde `zero_grad` bu yüzden şart.

İkinci tuzak sürüm sayacı. `exp` geri geçiş için çıktısını saklar. Sonra `add_(1)` ile çıktıyı yerinde değiştirirsen sayaç 0'dan 1'e çıkar. `backward` saklanan tensörü açarken iki sayı uyuşmaz ve hata atılır.

Son olarak PyTorch'un bilmediği bir işlem için kendi geri geçişini yazabilirsin. Yazdığın `backward`'ı `gradcheck` merkezi farkla denetler: (f(x+εeⱼ) − f(x−εeⱼ)) / 2ε. Girdi `double` olmalı. Doğru `y = x²` için sonuç `True`; `2x` yerine `3x` yazan hatalı sürüm için `False`.

### Module, DataLoader ve altı satırlık döngü

PyTorch eğitimi üç nesneye böler. `nn.Module` parametreleri kaydeder. `DataLoader` veriyi batch'ler. Eğitim döngüsü her şeyi sırayla çalıştırır.

`nn.Module` üç sözlük tutar: parametreler, buffer'lar ve alt modüller. Bir özniteliğe atadığında `__setattr__` türe bakar. Düz bir Python listesi kaydolmaz. Eniyileyiciye "boş parametre listesi" hatası bu yüzden gelir. Çözüm `nn.ModuleList` ya da `nn.Sequential`.

Dersteki küçük ağda parametre sayısı elle hesaplanır: 96 + 64 + 1056 + 99 = 1315. Kod da 1315 yazdırır. `state_dict` 13 anahtar taşır: 8 parametre ve 5 buffer. Buffer'lar eğitilmez ama durumun parçasıdır (BatchNorm'un hareketli ortalamaları da böyle). Ağırlık sönümü yalnız matrislere uygulanır: 1184 sönümlü, 131 sönümsüz parametre.

`DataLoader` veriyi değil indeksleri karıştırır. N = 1000 örnek, B = 64 ile `drop_last=True` olunca 15 batch çıkar ve 40 örnek o epoch'ta atılır. Epoch kaybı batch ortalamalarının ağırlıklı ortalamasıdır:

L̄ = Σ nᵦ·ℓᵦ / Σ nᵦ

Boyutlar (4, 4, 2), ortalama kayıplar (1,0; 2,0; 5,0) ise basit ortalama 2,667, doğru değer 2,2.

Döngünün kendisi beş işlem ve bir çizelge adımıdır. Sıra her satırın hangi duruma dokunduğundan gelir:

```python
opt.zero_grad(set_to_none=True)                                 # 1) eski gradyanı temizle
z = model(xb)                                                   # 2) ileri geçiş (graf kurulur)
kayip = kayip_fn(z, yb)                                         # 3) skaler kayıp
kayip.backward()                                                # 4) geri geçiş: .grad dolar
opt.step()                                                      # 5) parametreleri güncelle
```

`sched.step()` epoch sonunda, `opt.step()`'ten sonra gelir. Önce çağırırsan çizelgenin ilk oranı atlanır.

`eval()` ayrı bir konu. BatchNorm hareketli ortalamasını α = 0,1 ile günceller: μ̂ₜ = μ(1 − (1−α)ᵗ). t = 10 adımda ortalamanın yalnız 0,651 katı oturur. Eğitimin başında `eval()` doğruluğunun düşük çıkması hata değildir.

Kontrol noktasına yalnız model yetmez. Eniyileyicinin durumu (Adam'ın m ve v tahminleri), çizelge ve epoch da gerekir. Dersteki koşuda kontrol noktası epoch 5'te yazıldı. Devam eden eğitim 0,005000 öğrenme oranıyla epoch 7'den sürdü ve epoch 12'de doğrulama doğruluğu yine 0,910 oldu.

### Sessiz başarısızlık ve eğitim reçetesi

Sinir ağı eğitimi çoğu zaman sessizce bozulur. Kod hata vermez, kayıp düşer, ama model olması gerekenden kötüdür. Çözüm bir yöntemdir: basit kurulumla başla, her adımda tek şeyi doğrula, karmaşıklığı sırayla ekle. Her belirtiyi bir sayıya bağla.

Birinci sayı başlangıç kaybı. İlklendirmeden sonra softmax kabaca düzgün dağılır, pₖ ≈ 1/C. Beklenen ilk kayıp:

L₀ = −ln(1/C) = ln C

Dersteki 5 sınıflı denemede ln 5 = 1,6094. Son katmanı normal ölçekte ilklendirince ilk kayıp 1,7498 çıktı. Ölçeği 10 ile çarpınca 18,1007 oldu. Ölçeği 0,01 ile çarpınca 1,6082. Büyük çıkış ölçeği ilk kaybı şişirir. Bu yüzden son katman küçük ilklendirilir.

İkinci adım tek batch'e ezberletmek. 16 örnek, rastgele etiket, düzenlileştirme yok. Kayıp sıfıra inmiyorsa hat bozuktur: kayıp, etiketler, veri yükleyici, `zero_grad` ya da eniyileyiciye verilmeyen parametreler. NumPy koşusunda kayıp 300 adımda 1,9339'dan 0,0102'ye indi.

Üçüncü sayı güncelleme/ağırlık oranı:

r = ‖Δw‖ / ‖w‖

Kaba hedef yaklaşık 10⁻³, yani log₁₀ r ≈ −3. Bu bir kanun değil, başlangıç ölçüsü. Örnek: ‖w‖ = 12,0, ‖g‖ = 0,5, η = 0,1 için r = 0,05/12,0 = 0,00417 ve log₁₀ r = −2,38. η = 0,001 olsaydı oran 100 kat küçülür, katman neredeyse kıpırdamazdı. Tek batch koşusunda log₁₀ r başta −2,00 idi, adım 300'de −3,80'e düştü. Düz SGD'de r = η‖g‖/‖w‖ olduğundan gradyan küçülünce oranın düşmesi beklenir.

Klasik hata softmax'ı iki kez uygulamak. `nn.CrossEntropyLoss` logit bekler ve softmax'ı içinde uygular. Logit z = [2, 0, −1], doğru sınıf 0. Bir softmax p = [0,844; 0,114; 0,042] verir, kayıp 0,170. İkinci softmax p' = [0,518; 0,250; 0,232] verir, kayıp 0,658. Üç sınıfta kayıp 0,551'in altına inemez. Eğri bu tabanda takılır, ağ öğreniyor gibi görünür.

### Karışık duyarlık

16 bit iki şeyi bozar. Aralık daralır, duyarlık düşer. float16'nın en büyük sayısı 65504, en küçük normal sayısı 2⁻¹⁴ ≈ 6,1035×10⁻⁵. Duyarlıkta `1 + 10⁻⁴` float16'da 1 kalır. Bu yüzden ağırlıkların ana kopyası float32 tutulur.

Alt taşma gradyanları öldürür. 1000 küçük gradyanla yapılan denemede (10⁻⁹ ile 10⁻⁴ arası) ölçeksiz float16 dönüşümünde gradyanların yüzde 27,1'i sıfıra düştü.

Kayıp ölçekleme bunu çözer. Kaybı sabit bir S ile çarp. Zincir kuralı doğrusaldır, sabit dışarı çıkar:

∂(S·L)/∂θ = S · ∂L/∂θ

Bütün gradyanlar log₁₀ S basamak yukarı kayar. S = 2¹⁶ = 65536 için kayma 4,82 basamak. Sonra gradyan S'ye bölünür. Aynı denemede ölçekli yolda sıfıra düşen gradyan kalmadı. En büyük göreli hata 4,6×10⁻⁴ oldu; float16 yuvarlama sınırı 4,9×10⁻⁴.

Ölçek çok büyükse taşar. En büyük gerçek gradyan 3 ise 3 × 65536 = 196608 > 65504. `GradScaler` adımı atlar ve ölçeği yarıya indirir. Ardışık `growth_interval` adım sorunsuz geçerse ölçeği ikiye katlar. Ölçek böylece taşmanın eşiğinde gidip gelir.

Sıra önemli. Gradyanı kırpmadan önce ölçeği geri almak gerekir:

```python
olcekleyici.scale(kayip).backward()               # 1) kaybı ölçekle, 2) geri yay (gradyanlar ölçekli)
olcekleyici.unscale_(opt)                         # 3) gradyanları gerçek ölçeğe döndür (float32 parametreler üzerinde)
gn = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)   # kırpma, ölçek geri alındıktan sonra
olcekleyici.step(opt)                             # 4) inf/NaN varsa opt.step() atlanır
olcekleyici.update()                              # 5) ölçeği güncelle (inf: yarıya; uzun süre sorunsuz: ikiye)
```

`unscale_` olmadan kırpınca ölçekli norm 1117 idi, eşik 1,0'a kırpıldı ve S'ye bölününce etkin norm 1,526×10⁻⁵ = 1/65536 çıktı. Doğru sırada norm 0,017'ydi ve kırpma devreye girmedi. Eğitim ilk durumda fiilen durur.

bfloat16'da üs alanı float32 ile aynıdır, aralık aynıdır. Ölçekleme gerekmez. Bedeli duyarlık: bfloat16'nın eps değeri 2⁻⁷ = 7,8×10⁻³.

Ölçülen kazanç taban çizgisine bağlı. Altı evrişim bloklu bir modelde (RTX 5070 Ti) tepe bellek float32'de 659 MiB, 16 bitte 346 MiB oldu. Adım süresi: float32 TF32 kapalı 27,5 ms, TF32 açık 18,2 ms, float16 + `GradScaler` 12,4 ms, bfloat16 11,3 ms. "AMP kazancı" yazarken float32'nin TF32 durumunu da yaz.

### Önce ölç, sonra hızlandır

Tahminle hızlandırmak en yaygın hatadır. Amdahl yasası nedenini gösterir:

hızlanma = 1 / ((1 − f) + f/s)

Adımın yüzde 50'si veri, yüzde 10'u aktarım, yüzde 40'ı model olsun. Modeli 2 kat hızlandırırsan toplam 1/(0,6 + 0,2) = 1,25 kat. Veriyi 2 kat hızlandırsan 1/(0,5 + 0,25) = 1,33 kat. Önce en büyük payı bul.

GPU işleri eşzamansızdır. `time.perf_counter()` yalnız işi kuyruğa koyma süresini ölçer. 4096×4096 float32 matris çarpımı 5 kez çalıştırılınca `synchronize` olmadan 0,17 ms, `synchronize` ile 25,9 ms, CUDA olaylarıyla 24,7 ms çıktı. Fark yaklaşık 150 kat. Ölçüm kuralı: ısınma çağrılarını at, en az 10 tekrar yap, ortalama, standart sapma ve medyan yaz. Fark sapmanın altındaysa "hızlandı" deme.

Bellek düzeni de hızı etkiler. (2, 3, 4, 5) şekli için standart NCHW adımları (60, 20, 5, 1); `channels_last` adımları (60, 1, 15, 3). Bu makinedeki 6 evrişim bloklu modelde `channels_last` float32'de yaklaşık 4 kat yavaştı (17,5 ile 18,6 ms yerine 74 ile 84 ms). bfloat16'da yaklaşık 1,5 kat hızlıydı (10,3 ms yerine 6,9 ms). Kural: açmadan önce kendi modelinde ölç.

Veri aktarımında sabitlenmiş (pinned) bellek fark yaratır. 64 MiB'lık tensör sabitlenmemiş bellekten 7,5 ms, sabitlenmişten 1,9 ms'de GPU'ya kopyalandı: yaklaşık 3,8 kat.

`torch.compile` art arda gelen eleman bazlı işlemleri tek çekirdekte birleştirir. GELU yaklaşımında eager modda 11N eleman hareketi var, kaynaştırılmış çekirdekte 2N. Kuramsal trafik oranı 5,5. Bu bir üst sınırdır, ölçüm değil. Derleme bir yatırımdır ve başa baş sayısı şöyle bulunur:

n* = t_c / (t_e − t_d)

Derleme 40 s, eager çağrı 100 ms, derlenmiş çağrı 60 ms ise n* = 1000 çağrı. Kısa denemede derleme zarar eder.

Burada dürüst bir sınır var. Bu makinede (Windows) GPU'da `torch.compile` çalışmadı: PyTorch'un Windows tekerleğinde Triton yok ve ilk çağrı `TritonMissing` hatası verdi. CPU'da derleme çalıştı. İlk çağrı 55 s sürdü. Küçük modelde derlenmiş çağrı eager'dan hızlı değildi (medyan 0,48 ms ve 0,37 ms). 1 milyon elemanlı GELU fonksiyonunda ise yaklaşık 4,3 kat hızlıydı. GPU'da derlenmiş hız ölçülmedi.

### Çok GPU'da veri paralelliği

Veri paralelliğinde her GPU modelin tam kopyasını tutar. Batch parçalara bölünür, her GPU kendi gradyanını hesaplar, gradyanlar ortalanır. Ortalamanın tek GPU'daki gradyanla aynı olduğunu türetmek kolay. K süreç, her birinde b örnek, N = Kb. Kayıp ortalama ise:

g = (1/N) Σᵢ ∇ℓᵢ = (1/N) Σᵣ b·gᵣ = (1/K) Σᵣ gᵣ

Dersteki sayısal denemede tam batch gradyanı ile süreç gradyanlarının ortalaması arasındaki en büyük fark 5,55×10⁻¹⁷ çıktı. Parçalar eşit değilse düz ortalama yanlıştır. Aynı denemede eşitsiz parçalarda düz ortalama 0,368 sapma verdi.

Ortalamayı all-reduce yapar. Halka yönteminde vektör K parçaya bölünür ve parçalar halkada dolaşır. Süreç başına gönderim 2(K−1)/K · S eleman. K = 4 ve S = 8 için 12 eleman; kod da 12 yazdırır. K büyüdükçe yük 2S'ye yaklaşır, yani süreç sayısıyla neredeyse büyümez. DDP ayrıca gradyanları kovalar hâlinde ortalar ve iletişimi geri geçişle üst üste bindirir.

`DistributedSampler` her sürece ayrık bir alt küme verir. n = 10 örnek, K = 4 süreçte bölüşüm `[[0, 4, 8], [1, 5, 9], [2, 6, 0], [3, 7, 1]]` olur. 0 ve 1 numaralı örnek dolgudur ve o epoch'ta iki kez görülür. `set_epoch` her epoch başında çağrılmazsa sıra hep aynı kalır.

Etkin batch B = b · K · a. b = 32, K = 4, biriktirme a = 2 için 256. Doğrusal ölçekleme kuralıyla η₀ = 0,1 (B₀ = 64) için η = 0,4 çıkar. Bu bir başlangıç noktası, kanun değil.

Raporlamada da dikkat gerekir. Süreç kayıpları 0,50 (32 örnek) ve 0,70 (16 örnek) ise ortalamaların ortalaması 0,60, doğru ağırlıklı ortalama 0,5667. Ağırlıklı toplamı ve sayıyı `all_reduce` et, sonra böl. Kaydı ve kontrol noktasını yalnız rank 0 yapar. Toplu işlemleri ise bütün süreçler çağırmalıdır; yalnız rank 0 çağırırsa program takılır.

Burada ikinci dürüst sınır var. Bu makinede (Windows, PyTorch 2.15 + CUDA 13.2) NCCL yok. İskelet tek süreçte CPU'da ve GPU'da aynı kayıpları verdi: 0,6257, 0,4794, 0,3782. Çok süreçli yol Windows'ta `gloo` ile CPU'da denendi. GPU'da çok süreçli DDP doğrulanmadı; bunun için Linux ve NCCL gerekir.

### Deney takibi ve yeniden üretilebilirlik

Aynı kodu iki kez çalıştırırsın. Doğruluk yüzde 91,2 ve yüzde 90,7 çıkar. Yeni yöntem yüzde 91,4 verir. Bu fark işe mi yaradı, gürültü mü? Tohumu sabitlemeden ve birden çok koşu yapmadan cevap veremezsin.

"Aynı tohum" bazen yetmez, çünkü kayan noktalı toplama birleşmeli değildir. float32'de a = 10⁸, b = 1, c = −10⁸ için (a+b)+c = 0,0 ama (a+c)+b = 1,0. Bir milyon float32 sayının ileri sırayla toplamı 998,5642700195312, geri sırayla 998,5414428710938 çıktı. float64 referansı 998,5706627697155. GPU'da toplama sırası değişirse son bitler değişir.

Rastgelelik tek yerden gelmez: Python `random`, NumPy, PyTorch, CUDA çekirdekleri, cuDNN algoritma seçimi, `DataLoader` işçileri, veri bölmesi. Hepsini ayrı sabitlersin. İşçiler için `generator` ve `worker_init_fn` gerekir.

Deterministik mod iki küçük modelde ölçüldü. Düz modelde `cudnn.deterministic = True` yetti. Atomik toplama kullanan yukarı örnekleme modelinde tek başına yetmedi; `torch.use_deterministic_algorithms(True)` ile üç koşu da bit düzeyinde aynı çıktı. Bedel: yukarı örnekleme modelinde yaklaşık 2,3 ile 3,2 kat yavaşlama. Hata ayıklarken aç. Rapor için birden çok tohumla koş.

Bir koşunun sonucu rastgele bir örnektir. n tohumla üç sayı raporla:

x̄ = (1/n) Σ xᵢ,  s = √(Σ(xᵢ − x̄)² / (n−1)),  SE = s / √n

Dersteki oyuncak deneyde beş tohum için çıktı şöyleydi: `rapor: 91.58 ± 0.42 (n=5 tohum, ± standart sapma); standart hata = 0.19`. ± işaretinin neyi gösterdiğini ve n'i her zaman yaz.

İki yöntemi karşılaştırırken fark standart hatayla ölçülür. Varsayımsal örnekte ortalamalar 91,2 ve 91,5, fark 0,3. SE = √(0,125/5 + 0,100/5) = 0,212 (s² = 0,125 ve 0,100). Oran 0,3/0,212 = 1,41. Yüzde 5 düzeyinde eşik 2,311. Fark gürültüden ayrılmıyor. "B daha iyi" iddiası bu veriyle kanıtlanmış sayılmaz.

Otuz derste bir sinir ağını sıfırdan kurduk, kararlı eğittik, genellemesini inceledik ve bugün PyTorch'ta ölçülebilir, tekrarlanabilir bir koşuya çevirdik. Ama şimdiye kadar girdi hep bir sayı vektörüydü. Girdi bir görüntü olunca ne değişir? Piksel ızgarasının yapısını ağa nasıl söyleriz? Bir kamera, üç boyutlu dünyayı iki boyutlu bir ızgaraya nasıl düşürür ve bu geometriyi geri almak mümkün mü? Sonraki aşama bu sorularla başlıyor: görüntü işleme ve geometrik görü.

Bu bölümün tam dersleri: https://rose-omer.github.io/ml-yol-haritasi/asama-3/modul-6.html
