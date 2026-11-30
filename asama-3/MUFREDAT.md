# Aşama 3 müfredatı — Derin öğrenme çekirdeği

30 ders, 6 modül. Her ders `lessons/` altında tek HTML dosyasıdır. "Kapsam" satırındaki her madde derste yer alır; hiçbiri atlanmaz.

## Modül 1 — Yapı taşları

### 0001-noron-ve-dogrusal-katman.html — Nöron ve doğrusal katman
Kapsam: skaler, vektör, matris, tensör ve şekil (shape); tek nöron \(y = w^\top x + b\); doğrusal katman \(Y = XW^\top + b\) ve her tensörün şekli; batch boyutu; broadcast kuralı; parametre sayısı hesabı; doğrusal katmanların üst üste konması neden yine doğrusaldır (ispat); XOR örneği ile doğrusal modelin sınırı. Kod: NumPy ile doğrusal katman, şekil denetimi.

### 0002-aktivasyon-fonksiyonlari.html — Aktivasyon fonksiyonları
Kapsam: doğrusal olmama neden gerekir; sigmoid, tanh, ReLU, Leaky ReLU, GELU, SiLU: formül, türevinin türetilmesi, grafik, çıkış aralığı; doygunluk (saturation) ve türevin sıfıra gitmesi; ölü ReLU; sıfır merkezli çıkışın önemi; hangisi nerede kullanılır; evrensel yaklaşım teoreminin sezgisi (ReLU parçalarıyla eğri kurma). Kod: hepsini ve türevlerini NumPy ile yaz, sayısal türevle karşılaştır.

### 0003-kayip-fonksiyonlari.html — Kayıp fonksiyonları ve olabilirlik
Kapsam: kayıp nedir; MSE ve Gauss varsayımından en büyük olabilirlik (maximum likelihood) ile türetilmesi; ikili çapraz entropi ve Bernoulli'den türetilmesi; logit, softmax tanımı, softmax'ın özellikleri (toplam 1, kaydırmaya değişmezlik); çok sınıflı çapraz entropi ve kategorik dağılımdan türetilmesi; entropi, çapraz entropi, KL ilişkisi; negatif log-olabilirlik; sayısal kararlılık: log-sum-exp hilesi, neden `log(softmax)` ayrı hesaplanmaz. Kod: kararlı log-softmax ve çapraz entropi.

### 0004-turev-zincir-kurali-hesap-grafi.html — Türev, zincir kuralı ve hesap grafı
Kapsam: türev tanımı (limit), kısmi türev, gradyan vektörü, gradyanın en dik artış yönü olması; tek değişkenli ve çok değişkenli zincir kuralı; bir değişken iki yoldan etkilerse türevlerin toplanması; hesap grafı: düğüm, kenar, yerel türev; ileri mod ve geri mod otomatik türev, maliyet karşılaştırması (girdi sayısı ve çıktı sayısı); sayısal türev (ileri ve merkezi fark), hata mertebesi, adım büyüklüğü seçimi. Elle örnek: \(L = (wx + b - y)^2\) grafında her düğümün değeri ve gradyanı.

## Modül 2 — Geri yayılım

### 0005-otomatik-turev-sifirdan.html — Otomatik türev motorunu sıfırdan yazmak
Kapsam: skaler `Value` sınıfı (micrograd tarzı): veri, grad, çocuklar, `_backward` kapanışı; toplama, çarpma, üs, tanh, ReLU, exp, log için yerel türev ve kod; gradyanların `+=` ile biriktirilmesi ve nedeni; topolojik sıralama ve neden gerekli; `zero_grad`; küçük bir ifadede elle geri geçiş ile kod çıktısının karşılaştırması; sayısal gradyan denetimi. Kod: tek dosya, saf Python, tam çalışır motor ve tek nöron eğitimi.

### 0006-matris-biciminde-geri-yayilim.html — Matris biçiminde geri yayılım
Kapsam: Jacobian tanımı; vektör-Jacobian çarpımı (VJP) ve neden Jacobian'ın tamamı kurulmaz; doğrusal katman \(Y = XW^\top + b\) için \(\partial L/\partial W\), \(\partial L/\partial b\), \(\partial L/\partial X\) türetmesi: önce tek eleman indisleriyle, sonra matris biçimi; şekil eşleme yöntemi ile denetim; batch üzerinden toplama; eleman bazlı aktivasyonun geri geçişi; broadcast edilen sapmanın geri geçişi. Elle örnek: 2×2 sayısal örnek. Kod: NumPy ileri ve geri geçiş, sayısal denetim.

### 0007-softmax-capraz-entropi-gradyani.html — Softmax ve çapraz entropinin gradyanı
Kapsam: softmax'ın Jacobian'ı (\(i=j\) ve \(i\ne j\) durumları ayrı türetilir); çapraz entropi ile birleşince \(\partial L/\partial z = p - y\) sonucunun tam türetmesi; batch ortalamasında \(1/N\) çarpanı; sigmoid ile ikili çapraz entropide aynı sonuç; bu sadeliğin sayısal kararlılığa etkisi; etiket yumuşatma (label smoothing) ile gradyanın nasıl değiştiği. Elle örnek: 3 sınıflı sayısal örnek. Kod: NumPy, sayısal gradyan ile doğrulama.

### 0008-mlp-sifirdan-egitim.html — MLP'yi sıfırdan eğitmek
Kapsam: iki gizli katmanlı MLP'nin tam ileri geçişi ve tam geri geçişi, her satırın şekli ile; parametre güncelleme; eğitim döngüsünün dört adımı (ileri, kayıp, geri, güncelle); eğitim ve doğrulama ayrımı; doğruluk ölçümü; gradyan denetimi (gradient check) yöntemi ve göreli hata eşiği; kayıp eğrisini okuma. Kod: NumPy ile yapay iki sınıflı veri (spiral ya da iki ay; veri kodla üretilir), sıfırdan eğitim, beklenen kayıp düşüşü.

## Modül 3 — Optimizasyon

### 0009-gradyan-inisi-sgd-mini-batch.html — Gradyan inişi, SGD ve mini-batch
Kapsam: gradyan inişi güncellemesi ve birinci mertebe Taylor açılımından türetilmesi; öğrenme oranının etkisi: ikinci dereceden fonksiyonda yakınsama koşulu \(\eta < 2/\lambda_{max}\) türetmesi; tam batch, SGD, mini-batch farkı; mini-batch gradyanının yansız tahmin olması ve varyansın \(1/B\) ile düşmesi; epoch ve adım (iteration); batch boyutu ve öğrenme oranı ilişkisi; kötü koşullu (ill-conditioned) yüzeyde zikzak. Kod: 2B ikinci dereceden fonksiyonda yörünge, farklı öğrenme oranları.

### 0010-momentum-nesterov.html — Momentum ve Nesterov
Kapsam: zikzak sorunu; üstel hareketli ortalama (EMA) tanımı, açılımı ve etkin pencere \(1/(1-\beta)\); momentum güncellemesinin iki yaygın yazımı ve aralarındaki fark (PyTorch biçimi dahil); momentumun etkin öğrenme oranını \(1/(1-\beta)\) kat büyütmesi; Nesterov: ileri bakış fikri ve güncelleme; sönümleme (dampening). Elle örnek: 3 adım sayısal hesap. Kod: aynı yüzeyde SGD, momentum, Nesterov yörüngeleri.

### 0011-rmsprop-adam.html — AdaGrad, RMSProp ve Adam
Kapsam: parametre başına öğrenme oranı fikri; AdaGrad ve neden durur; RMSProp; Adam: birinci ve ikinci moment, güncelleme kuralı; bias düzeltmesinin tam türetmesi (\(E[m_t] = (1-\beta_1^t)E[g]\)); \(\epsilon\)'un rolü; ilk adımda Adam güncellemesinin büyüklüğü neden yaklaşık \(\eta\); varsayılan hiperparametreler; Adam'ın gradyan ölçeğine değişmezliği. Elle örnek: 3 adım sayısal Adam. Kod: Adam'ı sıfırdan yaz.

### 0012-adamw-agirlik-sonumu.html — Ağırlık sönümü ve AdamW
Kapsam: L2 düzenlileştirme ve gradyana etkisi; SGD'de L2 ile ağırlık sönümünün eşdeğerliği (ispat); Adam'da neden eşdeğer değil (ikinci momente bölme sönümü bozar); AdamW güncellemesi; hangi parametrelere sönüm uygulanmaz (sapma, normalizasyon parametreleri) ve neden; tipik değerler. Elle örnek: aynı adımda Adam+L2 ile AdamW farkı. Kod: AdamW sıfırdan, parametre grupları.

### 0013-ogrenme-orani-cizelgeleri.html — Öğrenme oranı çizelgeleri ve warmup
Kapsam: sabit oran neden yetmez; adım (step), üstel, kosinüs, doğrusal azalma, one-cycle: formül ve grafik; warmup: neden gerekir (Adam'ın ilk adımlardaki ikinci moment tahmini, normalizasyonsuz derin ağ); doğrusal warmup + kosinüs birleşimi formülü; öğrenme oranı aralık testi (LR range test) yöntemi ve eğrinin okunması; batch boyutu ile doğrusal ölçekleme kuralı. Kod: çizelge fonksiyonları, aralık testi.

## Modül 4 — Eğitimi kararlı kılmak

### 0014-kaybolan-patlayan-gradyan.html — Kaybolan ve patlayan gradyan
Kapsam: derin ağda gradyanın Jacobian çarpımı olması; çarpımın normunun katman sayısıyla üstel küçülmesi ya da büyümesi; sigmoid türevinin en çok 0,25 olması ve sonucu; ileri geçişte aktivasyon varyansının katmanlar boyunca değişimi; teşhis: katman başına aktivasyon ve gradyan istatistikleri, histogram; çözüm ailelerine genel bakış (ilklendirme, normalizasyon, artık bağlantı, kırpma). Kod: 50 katmanlı MLP'de aktivasyon ve gradyan normlarını ölç.

### 0015-ilklendirme-xavier-kaiming.html — İlklendirme: Xavier ve Kaiming
Kapsam: sıfır ilklendirme neden çalışmaz (simetri); çok büyük ve çok küçük ilklendirmenin sonucu; varyans korunumu türetmesi: \(\mathrm{Var}(y) = n_{in}\,\mathrm{Var}(w)\,E[x^2]\), her varsayım yazılır; Xavier/Glorot (ileri ve geri koşulun ortalaması); ReLU için Kaiming/He ve 2 çarpanının türetmesi; fan_in ve fan_out; düzgün ve normal dağılım sürümleri (sınır formülleri); kazanç (gain); çıkış katmanının ilklendirilmesi ve başlangıç kaybının \(\log C\) olması; sapmanın ilklendirilmesi. Kod: farklı ilklendirmelerle aktivasyon varyansı ölçümü.

### 0016-batchnorm.html — Batch Normalization
Kapsam: fikir; eğitimde ileri geçiş formülü (batch ortalaması, varyansı, \(\gamma\), \(\beta\), \(\epsilon\)); çıkarımda hareketli ortalamalar ve eğitim/çıkarım farkı; geri geçişin tam türetmesi (hesap grafı ile, \(\partial L/\partial x\) dahil); evrişim katmanında hangi eksenler üzerinden; BatchNorm öncesindeki sapma neden gereksiz; küçük batch'te bozulma; "iç kovaryans kayması" açıklamasına yöneltilen eleştiri ve kayıp yüzeyini düzleştirme görüşü; `model.eval()` unutma hatası. Kod: BatchNorm ileri ve geri, sayısal denetim.

### 0017-layernorm-groupnorm-rmsnorm.html — LayerNorm, GroupNorm ve RMSNorm
Kapsam: hangi eksenler üzerinden normalleştirilir: Batch, Layer, Instance, Group karşılaştırma şekli; LayerNorm formülü ve neden batch'ten bağımsız; GroupNorm; RMSNorm formülü ve ortalama çıkarmanın atılması; eğitim ve çıkarımda aynı davranış; pre-norm ve post-norm yerleşimi; hangi mimaride hangisi; ağırlık ölçeğine değişmezlik ve etkin öğrenme oranı. Kod: üçünü NumPy ile yaz, eksenleri doğrula.

### 0018-artik-baglantilar.html — Artık bağlantılar
Kapsam: derinleşince eğitim hatasının artması (degradation) gözlemi; \(y = x + F(x)\); geri geçişte kimlik yolu: gradyan \(1 + \partial F/\partial x\) ve çarpım yerine toplam yapısı; boyut uyuşmazlığında izdüşüm kısayolu; ResNet bloğu ve pre-activation sürümü; artık dalın son katmanını sıfır ilklendirme; stokastik derinlik (stochastic depth); artık ağın topluluk (ensemble) yorumu. Kod: artık bağlantılı ve bağlantısız derin MLP'de gradyan normu karşılaştırması.

### 0019-gradyan-kirpma.html — Gradyan kırpma
Kapsam: patlayan gradyanın belirtisi (kayıp NaN, sıçrama); değere göre kırpma ve norma göre kırpma: formül, fark, yönün korunması; küresel norm hesabı; eşik seçimi (gradyan normu dağılımına bakarak); kırpmanın Adam ile etkileşimi; gradyan normunu izleme; NaN ayıklama sırası. Elle örnek: norm kırpma sayısal hesap. Kod: kırpma fonksiyonu sıfırdan ve PyTorch karşılığı.

## Modül 5 — Genelleme

### 0020-asiri-ogrenme-bias-variance-double-descent.html — Aşırı öğrenme, bias-variance ve double descent
Kapsam: eğitim, doğrulama, test kümeleri ve veri sızıntısı; genelleme açığı; bias-variance ayrıştırmasının MSE için tam türetmesi; klasik U eğrisi; model kapasitesi; interpolasyon eşiği; double descent: model, epoch ve veri boyutuna göre; aşırı parametreli modelin neden genelleyebildiğine dair sezgi (örtük düzenlileştirme, en küçük normlu çözüm). Kod: polinom regresyonda derece taraması ile U eğrisi; rastgele özniteliklerle double descent.

### 0021-duzenlilestirme.html — Düzenlileştirme: L2, dropout, label smoothing, early stopping
Kapsam: L2'nin Gauss önsel (prior) ile MAP yorumu; L1 ve seyreklik; dropout: eğitimde maske, ters ölçekleme (inverted dropout) ve beklenen değerin korunması ispatı, çıkarımda davranış, topluluk yorumu, geri geçiş; dropout ile BatchNorm birlikte kullanımındaki sorun; label smoothing formülü; early stopping ve sabır; düzenlileştirme gücünü seçme. Kod: dropout katmanı ileri ve geri, beklenen değer ölçümü.

### 0022-veri-artirma.html — Veri artırma: mixup, CutMix, RandAugment
Kapsam: veri artırma neden düzenlileştirmedir (değişmezlik öğretme); geometrik ve renk dönüşümleri; etiketin korunması koşulu ve bozulduğu örnekler (ör. 6 ve 9, yatay çevirme ve metin); mixup formülü ve Beta dağılımı; CutMix formülü ve alan oranı; Cutout/Random Erasing; RandAugment'in iki parametresi; test zamanı artırma (TTA); tespit ve bölütlemede etiketin de dönüştürülmesi. Kod: NumPy ile mixup ve CutMix.

### 0023-kayip-yuzeyi-keskinlik-grokking.html — Kayıp yüzeyi: keskinlik, SAM, grokking, lottery ticket
Kapsam: kayıp yüzeyi, minimum, eyer noktası; Hessian ve özdeğerlerin eğrilik olarak yorumu; düz ve keskin minimum, genelleme ile ilişkisi ve bu görüşe yöneltilen eleştiri (yeniden ölçekleme); batch boyutu ve öğrenme oranının keskinliğe etkisi; SAM: min-max amaç, birinci mertebe yaklaşımın türetmesi, iki ileri-geri geçiş maliyeti; grokking gözlemi ve ağırlık sönümünün rolü; lottery ticket hipotezi ve yinelemeli budama deneyi. Kod: 1B ve 2B kayıp kesiti çizimi, SAM adımı.

## Modül 6 — PyTorch ve eğitim pratiği

### 0024-pytorch-tensor-ve-autograd.html — PyTorch tensörü ve autograd iç yapısı
Kapsam: tensör = depolama (storage) + şekil + adım (stride) + ofset; view ve kopya farkı, `contiguous`; dtype ve device; `requires_grad`, `grad_fn`, yaprak tensör, dinamik graf; `backward()` ne yapar, gradyan birikimi ve `zero_grad`; `torch.no_grad`, `detach`, `inference_mode`; yerinde (in-place) işlem ve sürüm sayacı hatası; `retain_graph`; özel `autograd.Function` yazma; dispatch mekanizmasına kısa bakış. Kod: stride örneği, özel Function, `gradcheck`.

### 0025-module-dataloader-egitim-dongusu.html — nn.Module, DataLoader ve eğitim döngüsü
Kapsam: `nn.Module`: parametre kaydı, `state_dict`, `train()`/`eval()` farkı, buffer; `Dataset` ve `DataLoader`: `batch_size`, `shuffle`, `num_workers`, `pin_memory`, `drop_last`, `collate_fn`; eniyileyici ve çizelge nesneleri, adım sırası; tam eğitim döngüsü ve doğrulama döngüsü; kontrol noktası (checkpoint) kaydetme ve yükleme: model, eniyileyici, çizelge, epoch; Windows'ta `num_workers` ve `if __name__ == "__main__"`. Kod: tam eğitim betiği (yapay veri, CPU'da çalışır).

### 0026-egitim-recetesi-hata-ayiklama.html — Eğitim reçetesi ve hata ayıklama
Kapsam: Karpathy reçetesinin sırası: veriyi tanı; uçtan uca iskelet ve basit temel çizgi; başlangıç kaybını doğrula (\(\log C\)); tek batch'e ezberletme testi; önce aşırı öğren, sonra düzenlileştir; ayarla; sık hatalar listesi (yanlış eksen, softmax'ı iki kez uygulama, `eval()` unutma, veri sızıntısı, etiket kayması); izlenecek istatistikler: gradyan normu, güncelleme/ağırlık oranı (~1e-3), aktivasyon histogramı, ölü birim oranı; kayıp eğrisi teşhis tablosu (belirti → olası neden). Kod: tek batch testi, güncelleme/ağırlık oranı kaydı için hook.

### 0027-amp-karisik-duyarlik.html — Karışık duyarlık (AMP)
Kapsam: kayan nokta gösterimi: float32, float16, bfloat16'nın bit düzeni, aralığı, duyarlığı; float16'da taşma ve alt taşma (underflow) örnekleri; AMP fikri: `autocast` hangi işlemi hangi duyarlıkta yapar; kayıp ölçekleme (loss scaling) neden gerekir ve `GradScaler` adımları (ölçekle, geri yay, ölçeği geri al, inf/NaN denetle, ölçeği güncelle); bfloat16'da ölçekleme neden gerekmez; kırpmadan önce `unscale_`; bellek ve hız kazancı; hangi işlemler float32'de kalmalı. Kod: NumPy ile float16 alt taşma gösterimi; PyTorch AMP eğitim döngüsü.

### 0028-performans-torch-compile.html — Performans: profil çıkarma, bellek biçimi, torch.compile
Kapsam: darboğaz bulma sırası (veri yükleme, CPU-GPU aktarımı, model); GPU zaman ölçümünde `torch.cuda.synchronize` gereği; `channels_last` bellek biçimi; `cudnn.benchmark`; `pin_memory` ve `non_blocking`; `torch.compile`: ne yapar (izleme, graf yakalama, arka uç), graf kırılması (graph break), yeniden derleme, modlar, ilk çağrının yavaşlığı; ölçüm yöntemi: ısınma, tekrar, ortalama ve sapma; bellek ölçümü (`max_memory_allocated`). Not: ölçümler küçük ölçekli tutulur; kod CPU'da ya da 16 GB'lık tek GPU'da çalışacak boyuttadır. Kod: zaman ölçüm yardımcı fonksiyonu, compile kullanımı.

### 0029-cok-gpu-ddp.html — Çok GPU'lu eğitim: DDP
Kapsam: veri paralelliği fikri; `DataParallel` neden önerilmez; DDP: süreç başına bir GPU, rank, world size, süreç grubu; gradyanların all-reduce ile ortalanması; `DistributedSampler` ve `set_epoch`; etkin batch boyutu ve öğrenme oranı ölçekleme; SyncBatchNorm; yalnız rank 0'da kayıt ve kaydetme; ölçümlerin süreçler arası toplanması; `torchrun` ile başlatma; gradyan biriktirme (accumulation) ile büyük batch taklidi. Kod: DDP eğitim iskeleti (açıklamalı; tek GPU'da da çalışacak biçimde).

### 0030-deney-takibi-yeniden-uretilebilirlik.html — Deney takibi ve yeniden üretilebilirlik
Kapsam: rastgelelik kaynakları (Python, NumPy, PyTorch, CUDA, DataLoader işçileri); tohum sabitleme fonksiyonu ve işçi tohumu; deterministik algoritmalar ve bedeli; yapılandırma kaydı (config dosyası, komut satırı, git commit, ortam sürümleri); deney günlüğü: neler kaydedilir; birden çok tohumla ortalama ve standart sapma raporlama; karşılaştırmada adil olma (aynı bütçe, aynı ayar çabası); ablation tablosu kurma; sonuçları Medium yazısına taşıma. Kod: `tohum_sabitle`, çalışma klasörü ve yapılandırma kaydı.
