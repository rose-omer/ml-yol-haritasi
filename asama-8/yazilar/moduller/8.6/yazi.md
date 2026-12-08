# Derin Öğrenme 8.6 — MLOps, izleme ve ML sistem tasarımı: DVC, MLflow, CI kapısı, izleme ve sistem tasarımı

Derin Öğrenme Türkçe · Aşama 8 · Ders 8.6 · Okuma süresi: yaklaşık 197 dk

**Bu dersin sonunda:**

- Verinin neden git'e konmadığını söyler, içerik adresli önbelleği kurar, dvc.yaml ile üç aşamalı bir hat yazar, hangi aşamanın neden yeniden koştuğunu öngörür, video veri kümesinde bölmeyi video düzeyinde dondurur, veri sürümünü model sürümüne git etiketiyle bağlarsın.
- MLflow ile denemeyi kaydeder, modeli imza ve girdi örneğiyle kayıt defterine yazar, champion ve challenger takma adlarını sürümden ayırır, AP ve mAP'i elle hesaplar, kalite kapısının eşiğini gürültü ölçümünden seçer, kapıyı GitHub Actions'ta çıkış koduyla çalıştırırsın.
- Dört izleme katmanını ve Prometheus'un üç ölçüm türünü ayırır, kovaryat, etiket ve kavram kaymasını tanımlar, PSI, KS ve MMD'yi türetip kodla doğrular, pencere ve eşik kararlarını yanlış alarm oranı ile alarm gecikmesiyle verirsin.
- Bir tasarım sorusunu iş hedefi, ML hedefi ve kısıtlara ayırır, SLO'yu ölçülebilir sayılara çevirir, gereken GPU ve NVDEC kapasitesini ve maliyeti hesaplar, geri alma, gölge ve kanarya dağıtımını sayıyla planlar, ML sistemlerinin teknik borcunu kendi hattınla eşlersin.
- Her konunun kodunu çalıştırır, ölçtüğün değeri kuramsal hesapla karşılaştırırsın.

## Bu derste

- Konu 1: DVC ile veri sürümleme ve yeniden üretilebilir hat
- Konu 2: MLflow model kaydı ve CI kalite kapısı
- Konu 3: Üretimde izleme, veri kayması ve veri merkezli YZ
- Konu 4: ML sistem tasarımı

## Konu 1: DVC ile veri sürümleme ve yeniden üretilebilir hat

### Önce hatırla

Aşama 3, Ders 0030'dan üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Tohumu sabitlemek bir deneyi yeniden üretmek için neden yetmez?

**Soru 2.** Bir deneyi sonradan tekrarlamak için günlükte hangi bilgiler bulunmalı?

**Soru 3.** İki yapılandırma arasındaki 0,5 puanlık farkı tek tohumla ölçtün. Neden kanıt değil?

### Neden gerekli

Kod her gün değişir ve git onu iyi saklar. Veri de değişir: yeni videolar gelir, etiketler düzeltilir, bir kamera çıkarılır. Eğitimden üç hafta sonra "bu model hangi veriyle eğitildi?" sorusuna cevap veremiyorsan model yeniden üretilemez. Sculley ve diğ. (2015) bunu iki başlıkta anlatır: veri bağımlılıkları kod bağımlılıklarından pahalıdır, çünkü zamanla değişen girdi sinyali ("unstable data dependency") tüketen modeli sessizce bozar; çare olarak sinyalin *sürümlü, dondurulmuş bir kopyası* önerilir, ama sürümlemenin kendi bedeli de vardır: eskime ve çok sürümü saklama maliyeti. Aynı makale "yeniden üretilebilirlik borcu" (reproducibility debt) der: rastgele algoritmalar, paralel öğrenmedeki belirlenimsizlik ve dış dünya ile etkileşim katı yeniden üretilebilirliği zorlaştırır.

Veriyi git'e koymanın dört sorunu vardır:

- **Boyut.** Klonlama bütün geçmişi indirir. Her eski veri sürümü her geliştiricinin diskine girer.
- **İkili dosya.** Git satır satır karşılaştırır. Video, `.npy` ya da `.pt` dosyasında "fark" ve "birleştirme" anlamlı değildir.
- **Seçicilik yok.** Git "yalnız v1 verisini getir" diyemez; commit geçmişi hepsini taşır.
- **Depolama yeri.** Büyük nesneler için ucuz nesne deposu (S3, ağ diski) vardır; git sunucusu bunun için tasarlanmamıştır.

Not: git de içerik adreslidir; değişmeyen dosya tek blob olarak durur. Fark, DVC'nin büyük nesneleri git geçmişinin *dışında* tutması ve hangi sürümün çekileceğini seçtirmesidir.

DVC (Data Version Control) şunu yapar: veriyi içeriğinin özetiyle adlandırıp bir önbelleğe koyar; git'e yalnız küçük bir "fiş" (`.dvc` dosyası) girer. Hattın aşamalarını (`dvc.yaml`) ve son koşunun özetlerini (`dvc.lock`) de aynı mantıkla izler. Bu derste DVC 3.67.1'i bu makinede çalıştırdık; her sayı gerçek çıktıdandır.

### Sezgi

Bir arşiv düşün. Her kutunun etiketi, kutunun içindekinin parmak izidir. İçerik değişirse etiket değişir; iki kutuda aynı şey varsa tek kutu yeter. Git'te duran şey kutuların kendisi değil, *"şu etiketli kutular"* listesidir. Bu liste küçüktür, sürümlenir, diff'lenir.

![Git ve DVC iş bölümü: git küçük fişleri, DVC önbelleği büyük içeriği tutar](gorsel/k1-sek-01.png)

*Şekil 1. İş bölümü. Git yalnız küçük metin dosyalarını (kod, parametre, fiş, kilit) sürümler. Veri nesneleri içeriklerinin özetiyle adlandırılmış önbellekte durur; uzak depo aynı düzenin bir kopyasıdır. Sürüm adı (v1, v2) git etiketidir.*

İkinci fikir hattır. Veri hazırlama, eğitim ve değerlendirme üç aşamadır. Her aşamanın girdisi, parametresi ve çıktısı bellidir. DVC her aşamanın girdi özetlerini kilit dosyasına yazar. Sonra bir şey değiştiğinde yalnız *etkilenen* aşamayı koşar. Çıktısı aynı çıkarsa arkasındakileri de koşmaz.

![Üç aşamalı DVC hattı ve egit.lr değişince hangi aşamaların koştuğu](gorsel/k1-sek-02.png)

*Şekil 2. Hat: `egit.lr` değişince. Parametre kutusu yalnız kendi aşamasına bağlıdır; `hazirla` etkilenmez. `egit` yeni çıktı üretir, bu yüzden `degerlendir` de koşar. Süreler varsayımdır (ölçülmedi); aşama koşma sırası ve atlama kararı gerçek çıktıdandır (Kod, Bölüm 2).*

### Matematik: adım adım

**Gösterim.** *h* özet fonksiyonu, *b* özet uzunluğu (bit), *n* nesne sayısı. Hatta *s* bir aşamadır: *c*ₛ komutu, *D*ₛ bağımlılık dosyaları, *P*ₛ izlenen parametre değerleri, *O*ₛ çıktı dosyaları. *λ*ₛ kilit kaydıdır. *a* kare adımı, *T*ᵥ video *v*'nin kare sayısıdır. Aşama 3 gösterimine uygun olarak sınıf sayısı *C*, kayıp *L*'dir.

#### 1. İçerik adresleme ve çarpışma sınırı

DVC bir dosyanın baytlarına *h* uygular ve sonucu ad olarak kullanır: nesne *x* için adres *h*(*x*). Ölçümde `hash: md5`, yani *b* = 128. Önbellek yolu özetin ilk iki onaltılık hanesini klasör yapar: `files/md5/ab/cdef…` (Kod, Bölüm 1; yol aşağıda elle örnekte). Bu 256 alt klasör tek klasörün şişmesini önler.

![Türetme kartı: 1. İçerik adresleme ve çarpışma sınırı](gorsel/k1-tur-01.png)

*Türetme kartı: İçerik adresleme ve çarpışma sınırı (adımlar numaralı).*

#### 2. Dizin özeti: tek katmanlı Merkle yapısı

Bir dizin için DVC her dosyanın özetini ve göreli yolunu bir *manifest* listesine yazar. Liste yola göre sıralıdır. Manifestin kendisi de bir nesnedir: özeti *h*(*M*), dizinin özetidir; sonuna `.dir` eklenir.

![Formül: M = \big[(h(f_1), p_1), \dots, (h(f_k), p_k)\big],\qquad H_{\text{dizin}} = h\big(\text{bayt}(M)\big)\ \text{(+ ".dir")}](gorsel/k1-form-01.png)

![Türetme kartı: 2. Dizin özeti: tek katmanlı Merkle yapısı](gorsel/k1-tur-02.png)

*Türetme kartı: Dizin özeti: tek katmanlı Merkle yapısı (adımlar numaralı).*

#### 3. Depolama: içerik adresli ve klasör kopyası

*m* sürümün dosya özet kümeleri *S*₁, …, *S*ₘ olsun. Her sürümü ayrı klasöre kopyalarsak Σᵢ |*S*ᵢ| dosya saklarız. İçerik adresli depolama `|⋃_i S_i|` nesne saklar (artı *m* küçük manifest). Sürümler çok örtüşüyorsa oran *m*'ye yaklaşır. Ölçüm: *S*₁ = 24, *S*₂ = 28, birleşim 28; 24 + 28 = 52 kayıt. Bayt olarak 5.331.456 karşı 2.870.784, oran 1,857.

![İki veri sürümünün klasör kopyası ve içerik adresli saklama karşılaştırması](gorsel/k1-sek-03.png)

*Şekil 3. İki sürümde dizin saklama. Ortak 24 video bir kez saklanır; v2 yalnız 4 yeni dosya ve yeni bir manifest ekler (ölçülen: önbellekte +5 nesne). Sayılar Kod, Bölüm 3'ten.*

#### 4. Hat: kilit kaydı ve kirlilik koşulu

Hat bir yönlü döngüsüz graftır. Aşama *s*'nin son başarılı koşusunda `dvc.lock`'a şunlar yazılır:

![Formül: \lambda_s = \big(\,c_s,\ \{(d, h(d), \text{boyut})\}_{d \in D_s},\ P_s,\ \{(o, h(o))\}_{o \in O_s}\,\big)](gorsel/k1-form-02.png)

Ölçülen `egit` kaydı (Kod, Bölüm 2): iki girdi dosyası ve iki kod dosyası md5 ile, `egit.lr: 0.5`, `egit.epoch: 200`, `egit.l2: 0.001` ve çıktı `model/agirlik.npy` md5 ile. `dvc repro` bugünkü durumu hesaplar ve karşılaştırır:

![Formül: s\ \text{kirli} \iff \big(c_s,\ \{h(d)\}_{d\in D_s},\ P_s\big) \ne \lambda_s\text{'nin girdi kısmı} \ \ \lor\ \ \text{bir } o\in O_s \text{ eksik ya da özeti farklı}](gorsel/k1-form-03.png)

Kirli değilse "didn't change, skipping" yazar; ölçüm: hiçbir şey değişmeden ikinci `dvc repro` üç aşamayı da atladı ve `dvc status` "Data and pipelines are up to date" dedi.

#### 5. Kirlilik yayılımı ve erken kesme

*s* koşunca yeni çıktı özeti *h*′(*o*) çıkar. *o* ∈ *D*ₜ olan alt aşama *t*, girdi özetlerini karşılaştırır.

![Türetme kartı: 5. Kirlilik yayılımı ve erken kesme](gorsel/k1-tur-03.png)

*Türetme kartı: Kirlilik yayılımı ve erken kesme (adımlar numaralı).*

#### 6. Run-cache

DVC her koşunun "girdi parmak izi → çıktı özetleri" eşlemesini de saklar. Aynı girdi parmak izi yeniden görülürse aşamayı koşmaz, çıktıları önbellekten çıkarır. Ölçüm: `egit.lr` 0,5 → 0,2 yapıldı, `repro` koştu; sonra 0,5'e dönüldü: iki aşama da "is cached - skipping run, checking out outputs" dedi. Yani parametreyi eski değerine döndürmek eğitimi yeniden koşturmaz.

#### 7. Parametre izleme

`params.yaml`'dan yalnız aşamada `params:` altında *adı yazılan* anahtarlar *P*ₛ'ye girer. Ölçüm: `egit.lr` değişince "Stage 'hazirla' didn't change, skipping"; `hazirla.kare_adim` 5 → 4 olunca üç aşama da koştu. Kilit dosyasında değerlerin kendisi görünür (özet değil), bu yüzden `git diff dvc.lock` parametre farkını doğrudan gösterir.

#### 8. Deney karşılaştırma: `dvc exp`, `dvc metrics diff`

Bir deney, bir taban commit'in üzerinde parametre değişikliği ve onun çıktılarıdır. `dvc exp run -S egit.lr=0.05` parametreyi geçici değiştirir, hattı koşar, sonucu git içinde ayrı bir referansa commit eder (`dvc exp show` tablosundaki kısa kodlar bu referanslardır) ve çalışma alanına uygular. `dvc exp show` tabanı ve deneyleri bir tabloda gösterir; `--only-changed` yalnız değişen sütunları bırakır. `dvc metrics diff v1 v2` iki etiket arasındaki metrik farkını verir. Grafik dosyası da aynı mantıktadır: `egit` aşaması `plots/kayip.csv`'yi `plots:` altında bildirir (`cache: false`, yani git izler); `dvc plots show` ya da `dvc plots diff v1 v2` bu CSV'den kayıp eğrisini çizer. Bu derste plots komutları koşturulmadı; yalnız CSV'nin hat çıktısı olarak izlendiği (dvc.lock'ta özeti) gözlendi.

**Farkı tart.** Ölçülen doğrulama doğruluğu: taban (*η* = 0,5) 0,7115; *η* = 0,05: 0,7346; *η* = 2: 0,6808. Doğrulama kümesi 260 kare. Kareler bağımsız olsaydı standart hata √(*p*(1 − *p*)/*n*) = √(0,7115·0,2885/260) = 0,0281 olurdu. En iyi deneyin farkı 0,0231 = 0,82 standart hata; üstelik 260 kare yalnız 13 videodan gelir, kareler bağımlıdır, gerçek belirsizlik bundan büyüktür. Sonuç: tablo "hangi çalıştırma hangi sayıyı verdi"yi kaydeder; "hangisi daha iyi"yi kanıtlamaz (Hata 6).

#### 9. Video veri kümesinde sürümleme

![Türetme kartı: 9. Video veri kümesinde sürümleme](gorsel/k1-tur-04.png)

*Türetme kartı: Video veri kümesinde sürümleme (adımlar numaralı).*

#### 10. Veri sürümünü model sürümüne bağlamak

Bir git commit'i şunları tek anahtarda toplar: kod, `params.yaml`, `.dvc` fişleri ve `dvc.lock` (ara çıktı ve model özetleri). Eğitim belirlenimciyse model özeti bunların fonksiyonudur:

![Formül: h(\text{model}) = F\big(\text{kod},\ \text{params},\ H_{\text{veri}}\big)](gorsel/k1-form-04.png)

Ölçüm: v1 etiketinde veri `8667e2facbcf.dir`, model `a6fd7e860901`; v2'de veri `165394d66719.dir`, model `c18d682010f0`. Demo iki ayrı tam koşuda aynı özetleri verdi (belirlenimci). `git checkout v1` + `dvc checkout` çalışma alanını v1'e döndürdü: 24 video ve `metrics.json` v1'in ilk koşusundaki değerlerle aynı (0,7167).

#### 11. Uzak depo, push ve pull

`dvc push` yalnız uzakta olmayan nesneleri gönderir. Ölçüm: v1'den sonra 32 nesne (25 ham + 6 ara çıktı + 1 model), v2'den sonra 12 nesne (4 yeni video + 1 dizin manifesti + 6 ara çıktı + 1 model); uzakta 44. Yerel önbellekte 68 nesne vardı: aradaki fark commit'lerin hiçbirinin göstermediği nesnelerdir (denenip bırakılan *η* ve *a* değerlerinin çıktıları). `dvc gc` bunları temizlemek içindir; bu derste çalıştırılmadı.

Önbellek ve çalışma alanı silindikten sonra `dvc pull` 36 nesne çekti (v2 için gereken). v1'e dönünce ilk `dvc checkout` hata verdi: v1'in ara çıktıları ve modeli yerel önbellekte yoktu. `dvc pull` v1'e özgü 8 nesneyi çekti: 1 + 6 + 1 = 8 (ham dizin manifesti, ara çıktılar, model). Toplam 36 + 8 = 44, uzaktaki sayıyla eşit.

#### 12. Önbellek bağlantı türleri

Çalışma alanındaki dosya önbellekten dört yolla gelebilir. Terimler: *kopya* (copy), *sabit bağ* (hardlink), *sembolik bağ* (symlink), *reflink* (yazarken kopyalayan dosya sistemi bağı). `dvc config cache.type` sıralı bir liste alır; DVC ilk çalışanı seçer.

![Tablo](gorsel/k1-tab-01.png)

Tablonun "ek disk" ve "yerinde düzenleme" sütunları türlerin tanımından gelir; bu makinede yalnız copy ve hardlink ölçüldü. Süreler her koşuda yaklaşık 2–3 s idi (128 MiB); koşular arasında sıra değişti. Tek koşuyla hız farkı iddia edilmez.

> **Sonuç: DVC.** Veri nesneleri içerik özetiyle adlanır; git yalnız özetleri sürümler. Hat, girdi özetleri ve parametre değerleri değişen aşamayı koşar; çıktı baytları aynıysa yayılma durur. Bir git etiketi veri, kod, parametre ve model sürümünü birlikte adlandırır.

### Elle örnek: küçük dizin, nesne sayısı ve kirli küme

İki küçük dosya: `a.txt` içeriği `merhaba` + satır sonu (8 bayt), `b.txt` içeriği `dunya` + satır sonu (6 bayt). Sayılar kodun 1. bölümünden.

#### Adım 1: dosya özetleri

- *h*(a.txt) = `ee71517ae5ffad6dfd4ddcc19af016a8`. Önbellek yolu: `files/md5/ee/71517ae5ffad6dfd4ddcc19af016a8`.
- *h*(b.txt) = `e422b5a97e010350bc6c4332b6dbb174`.

#### Adım 2: manifest ve dizin özeti

- Manifest baytları (yola göre sıralı, tek satır): `[{"md5": "ee71…16a8", "relpath": "a.txt"}, {"md5": "e422…b174", "relpath": "b.txt"}]`.
- *h*(*M*) = `5d6adecb0c3d4210c5bc102fa7a9e282`; `.dvc` dosyasındaki dizin özeti `5d6adecb…e282.dir`. Aynı: elle hesap ölçümle eşleşti.
- Önbellekte 3 nesne vardır: iki dosya + manifest. Yol: `files/md5/5d/6adecb0c3d4210c5bc102fa7a9e282.dir`.

#### Adım 3: sürüm 2 (bir dosya eklenir, biri değişir)

- `c.txt` eklenir ve `b.txt` değişirse yeni nesneler: yeni *c* içeriği, yeni *b*′ içeriği, yeni manifest. Bu *k*′ + 1 = 2 + 1 = 3 nesnedir. `a.txt` nesnesi aynı kalır.
- Sürüm 1'in nesneleri: a, b, manifest₁ (3). Sürüm 2'nin yeni nesneleri: *b*′, c, manifest₂ (3). Önbellekte toplam 3 + 3 = 6 nesne durur. Her sürümü ayrı klasöre kopyalasaydık dosya sayısı 2 + 3 = 5 olurdu; içerik adresli saklamada tekil dosya 4'tür (a, b, *b*′, c).

#### Adım 4: kirli küme ve süre (süreler varsayım)

`t_(hazirla) = 40`, `t_(egit) = 12`, `t_(degerlendir) = 2` dakika. Hep baştan: 54 dakika.

![Tablo](gorsel/k1-tab-02.png)

Hızlanma (`egit.lr` için): 54/14 = 3,86. Kodun 9. bölümü bu tabloyu aynı kuralla üretir ve eşleşir. Süreler ölçülmedi; hangi aşamanın koştuğu ise gerçek demoda gözlendi (Bölüm 2).

### Kod: veri sürümü, hat, deneyler, uzak depo, bağlantı türleri

Dosya: `asama-8/kod/0028_dvc_hat.py`. Betik `asama-8/kod/0028_dvc_demo/` altında kendi git + DVC deposunu kurar, bütün akışı koşar ve sonunda klasörü siler (`--sakla` ile kalır). GPU kullanmaz; bu yüzden GPU sarmalayıcısı gerekmedi. Bellek kapısı betiğin başında denenir (boş commit ≥ 8 GB). Tek çalıştırma yaklaşık iki dakikadır.

```
asama-8\.venv-gpu\Scripts\python.exe -X utf8 asama-8\kod\0028_dvc_hat.py > asama-8\kod\cikti\0028_cikti.txt
```

Ortam: Python 3.12.10, NumPy 2.4.6, DVC 3.67.1, git 2.56.0. Ana depoya `git init` ya da `dvc init` yapılmadı; demo kendi alt klasöründedir.

**Veri.** Sentetik "video": her video 100 kare, 16×16 gri. Sınıf (video numarası `mod 3`) lekenin yatay konumunu belirler; her videoya özgü kayma, arka plan eğimi ve kare gürültüsü eklenir. Video başına sabit tohum.

```
def ham_video(rng, no, T=100, H=16):
    """Sentetik 'video': sınıfa (no mod 3) göre yatay konumu değişen Gauss lekesi,
    videoya özgü kayma ve arka plan eğimi, kare gürültüsü."""
    sinif = no % 3
    cy, cx = np.mgrid[0:H, 0:H]
    ofs = rng.normal(0, 1.2, 2)
    egim = rng.normal(0, 0.25)
    bias = rng.normal(0, 0.3)
    kareler = np.empty((T, H, H), dtype=np.float32)
    for t in range(T):
        x0 = [4, 8, 12][sinif] + ofs[0] + 1.5 * np.sin(2 * np.pi * t / 50)
        y0 = 8 + ofs[1] + np.cos(2 * np.pi * t / 50)
        leke = np.exp(-((cx - x0) ** 2 + (cy - y0) ** 2) / (2 * 1.5 ** 2))
        kareler[t] = leke + bias + egim * (cx / H) + rng.normal(0, 0.5, (H, H))
    return kareler
```

**Hat tanımı.** Üç aşama; parametreler yalnız adı yazılan anahtarlarla izlenir. Önce `params.yaml`, sonra `dvc.yaml`.

```
hazirla:
  kare_adim: 5
  dogrulama_pay: 3
egit:
  lr: 0.5
  epoch: 200
  l2: 0.001
```

```
stages:
  hazirla:
    cmd: python src/hazirla.py
    deps:
      - src/hazirla.py
      - src/ortak.py
      - data/ham
    params:
      - hazirla.kare_adim
      - hazirla.dogrulama_pay
    outs:
      - data/hazir
  egit:
    cmd: python src/egit.py
    deps:
      - src/egit.py
      - src/ortak.py
      - data/hazir/egit_X.npy
      - data/hazir/egit_y.npy
    params:
      - egit.lr
      - egit.epoch
      - egit.l2
    outs:
      - model/agirlik.npy
    plots:
      - plots/kayip.csv:
          cache: false
  degerlendir:
    cmd: python src/degerlendir.py
    deps:
      - src/degerlendir.py
      - src/ortak.py
      - model/agirlik.npy
      - data/hazir/dogrulama_X.npy
      - data/hazir/dogrulama_y.npy
    metrics:
      - metrics.json:
          cache: false
```

**Aşama kodları** (betik bunları demo klasörüne `src/` altına yazar). Ortak yardımcılar: bölme kuralı ve softmax regresyonu (sıfır ilklendirme, tam batch gradyan inişi; tohum gerekmez, belirlenimci).

`src/ortak.py`

```
"""Üç aşamanın ortak yardımcıları (softmax regresyonu, bölme kuralı)."""
import hashlib
import numpy as np
import yaml


def param(bolum):
    with open("params.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)[bolum]


def doğrulamada_mi(video_adi, pay):
    """Bölme kuralı: adın md5'i mod 10 < pay ise doğrulama. Video eklenince eski atamalar değişmez."""
    return int(hashlib.md5(video_adi.encode()).hexdigest(), 16) % 10 < pay


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def egit_softmax(X, y, sinif, lr, epoch, l2):
    n, d = X.shape
    W, b = np.zeros((d, sinif)), np.zeros(sinif)
    kayip = []
    for _ in range(epoch):
        P = softmax(X @ W + b)
        kayip.append(-np.log(P[np.arange(n), y]).mean() + 0.5 * l2 * (W * W).sum())
        G = P.copy()
        G[np.arange(n), y] -= 1.0
        G /= n
        W -= lr * (X.T @ G + l2 * W)
        b -= lr * G.sum(axis=0)
    return W, b, kayip


def degerlendir(W, b, X, y):
    P = softmax(X @ W + b)
    kayip = float(-np.log(P[np.arange(len(y)), y]).mean())
    dogruluk = float((P.argmax(axis=1) == y).mean())
    return kayip, dogruluk
```

`src/hazirla.py`: kare çıkarma ve bölme.

```
"""Aşama 1: ham videolardan kare çıkar, videoya göre eğitim/doğrulama böl."""
import json
from pathlib import Path
import numpy as np
from ortak import param, doğrulamada_mi

p = param("hazirla")
cikti = Path("data/hazir")
cikti.mkdir(parents=True, exist_ok=True)
parcalar = {"egit": ([], []), "dogrulama": ([], [])}
videolar = {"egit": [], "dogrulama": []}
for yol in sorted(Path("data/ham").glob("video_*.npy")):
    kareler = np.load(yol)[:: p["kare_adim"]]            # her kare_adim karede bir kare
    sinif = int(yol.stem.split("_")[1]) % 3               # etiket: video numarası mod 3
    taraf = "dogrulama" if doğrulamada_mi(yol.stem, p["dogrulama_pay"]) else "egit"
    parcalar[taraf][0].append(kareler.reshape(len(kareler), -1))
    parcalar[taraf][1].append(np.full(len(kareler), sinif))
    videolar[taraf].append(yol.stem)
for taraf, (xs, ys) in parcalar.items():
    np.save(cikti / f"{taraf}_X.npy", np.concatenate(xs).astype(np.float32))
    np.save(cikti / f"{taraf}_y.npy", np.concatenate(ys).astype(np.int64))
(cikti / "bolme.json").write_text(json.dumps(videolar, indent=1, sort_keys=True), encoding="utf-8")
print(f"hazirla: egit {sum(map(len, parcalar['egit'][1]))} kare, dogrulama {sum(map(len, parcalar['dogrulama'][1]))} kare")
```

`src/egit.py`: eğitim.

```
"""Aşama 2: softmax regresyonunu eğit; ağırlık ve kayıp eğrisini yaz."""
from pathlib import Path
import numpy as np
from ortak import param, egit_softmax

p = param("egit")
X = np.load("data/hazir/egit_X.npy")
y = np.load("data/hazir/egit_y.npy")
W, b, kayip = egit_softmax(X, y, 3, p["lr"], p["epoch"], p["l2"])
Path("model").mkdir(exist_ok=True)
Path("plots").mkdir(exist_ok=True)
np.save("model/agirlik.npy", np.vstack([W, b[None, :]]).astype(np.float32))
with open("plots/kayip.csv", "w", encoding="utf-8", newline="\n") as f:
    f.write("epoch,kayip\n")
    f.writelines(f"{i},{k:.6f}\n" for i, k in enumerate(kayip))
print(f"egit: lr={p['lr']} epoch={p['epoch']} son kayip {kayip[-1]:.4f}")
```

`src/degerlendir.py`: değerlendirme.

```
"""Aşama 3: doğrulama kümesinde kayıp ve doğruluk; metrics.json."""
import json
import numpy as np
from ortak import degerlendir

A = np.load("model/agirlik.npy")
W, b = A[:-1], A[-1]
kayip, dogruluk = degerlendir(W, b, np.load("data/hazir/dogrulama_X.npy"), np.load("data/hazir/dogrulama_y.npy"))
tkayip, tdog = degerlendir(W, b, np.load("data/hazir/egit_X.npy"), np.load("data/hazir/egit_y.npy"))
with open("metrics.json", "w", encoding="utf-8", newline="\n") as f:
    json.dump({"dogrulama_dogruluk": round(dogruluk, 4), "dogrulama_kayip": round(kayip, 4),
               "egit_dogruluk": round(tdog, 4)}, f, indent=2)
print(f"degerlendir: dogrulama dogruluk {dogruluk:.4f}")
```

**Elle örneğin kirli küme doğrulaması** (Bölüm 9):

```
    sure = {"hazirla": 40, "egit": 12, "degerlendir": 2}                     # dakika, varsayım
    alt = {"hazirla": ["egit", "degerlendir"], "egit": ["degerlendir"], "degerlendir": []}
    # senaryo: (doğrudan kirlenen aşamalar, çıktısı değişen aşamalar)
    senaryolar = {
        "değişiklik yok": (set(), set()),
        "egit.lr değişti": ({"egit"}, {"egit", "degerlendir"}),
        "hazirla.kare_adim değişti": ({"hazirla"}, {"hazirla", "egit", "degerlendir"}),
        "hazirla.py'ye yorum (çıktı aynı)": ({"hazirla"}, set()),
    }
    for ad, (dogrudan, cikti_degisen) in senaryolar.items():
        kirli, kuyruk = set(), list(dogrudan)
        while kuyruk:
            a = kuyruk.pop()
            if a in kirli:
                continue
            kirli.add(a)
            if a in cikti_degisen:                                           # çıktı değiştiyse alt aşamalar kirlenir
                kuyruk.extend(alt[a])
        t = sum(sure[a] for a in kirli)
        yaz(f"{ad:34s}: koşan {sorted(kirli)!s:42s} {t:3d} dk  (hep baştan: {sum(sure.values())} dk)")
    yaz(f"hızlanma, egit.lr durumu: {sum(sure.values()) / (sure['egit'] + sure['degerlendir']):.2f}x")
```

**Çıktı** (`kod/cikti/0028_cikti.txt`, birebir; dosya on parçaya bölünüp sırayla gösterilir, hiçbir satır atlanmadı ya da değiştirilmedi). Her çalıştırmada değişenler: süreler, `dvc exp show`'daki kısa commit kodları, boş commit değeri.

*Bölüm 1 — dvc add.* `.dvc` dosyası, manifest ve md5 doğrulaması, elle örneğin küçük dizini.

```
python 3.12.10, numpy 2.4.6
boş commit: 22.0 GB (kapı: >= 8 GB)
dvc 3.67.1, git version 2.56.0.windows.4

=== 1. dvc add: ham video dizini ===
data/ham: 24 dosya, 2460672 bayt (2.46 MB)
$ dvc add data/ham

--- data/ham.dvc ---
outs:
- md5: 8667e2facbcf2139230d905e492f7eda.dir
  size: 2460672
  nfiles: 24
  hash: md5
  path: ham
önbellek nesneleri: toplam, .dir = (25, 1)
manifest: 24 kayıt, ilk kayıt {'md5': 'ef2debeec5a4efe6a7767af52aa30e67', 'relpath': 'video_000.npy'}
md5(manifest baytları) = 8667e2facbcf2139230d905e492f7eda ; .dvc'deki = 8667e2facbcf2139230d905e492f7eda
dosya md5'i = manifest md5'i ve önbellekte var: 24/24
manifest girişleri relpath'e göre sıralı mı: True

--- elle örnek için küçük dizin: data/mini (iki küçük dosya) ---
md5(a.txt) = ee71517ae5ffad6dfd4ddcc19af016a8
md5(b.txt) = e422b5a97e010350bc6c4332b6dbb174
manifest baytları: [{"md5": "ee71517ae5ffad6dfd4ddcc19af016a8", "relpath": "a.txt"}, {"md5": "e422b5a97e010350bc6c4332b6dbb174", "relpath": "b.txt"}]
md5(manifest) = 5d6adecb0c3d4210c5bc102fa7a9e282 ; .dvc'deki dizin özeti = 5d6adecb0c3d4210c5bc102fa7a9e282.dir
önbellek yolu: .dvc/cache/files/md5/5d/6adecb0c3d4210c5bc102fa7a9e282.dir
```

*Bölüm 2 — hat, ilk koşu.* İlk `repro` üç aşamayı koşar; ikincisi hiçbirini. `dvc dag` grafı gösterir. `dvc.lock`'tan `egit` kaydı okunur. Her sürümden sonra `dvc push` yapılır.

```
=== 2. Hat: dvc repro ===
$ dvc repro
'data\ham.dvc' didn't change, skipping
Running stage 'hazirla':
> python src/hazirla.py
hazirla: egit 240 kare, dogrulama 240 kare
Generating lock file 'dvc.lock'
Updating lock file 'dvc.lock'

Running stage 'egit':
> python src/egit.py
egit: lr=0.5 epoch=200 son kayip 0.0340
Updating lock file 'dvc.lock'

Running stage 'degerlendir':
> python src/degerlendir.py
degerlendir: dogrulama dogruluk 0.7167
Updating lock file 'dvc.lock'
Use `dvc push` to send your updates to remote storage.

--- ikinci repro (hiçbir şey değişmedi) ---
$ dvc repro
'data\ham.dvc' didn't change, skipping
Stage 'hazirla' didn't change, skipping
Stage 'egit' didn't change, skipping
Stage 'degerlendir' didn't change, skipping
Data and pipelines are up to date.
$ dvc status
Data and pipelines are up to date.

--- dvc dag ---
$ dvc dag
      +--------------+
      | data\ham.dvc |
      +--------------+
              *
              *
              *
        +---------+
        | hazirla |
        +---------+
         *        **
       **           **
      *               **
+------+                *
| egit |              **
+------+*           **
         *        **
          **    **
            *  *
      +-------------+
      | degerlendir |
      +-------------+

--- dvc.lock (egit aşaması) ---
  egit:
    cmd: python src/egit.py
    deps:
    - path: data/hazir/egit_X.npy
      hash: md5
      md5: 63bf4f6a2fc8d994b5b896ea00598686
      size: 245888
    - path: data/hazir/egit_y.npy
      hash: md5
      md5: 94fefd03bf224a6c9224b625b734c4c4
      size: 2048
    - path: src/egit.py
      hash: md5
      md5: d26cb8babfe2c0ecaf2f1bad3ca81056
      size: 706
    - path: src/ortak.py
      hash: md5
      md5: 69fab7800bbb9976ea8edd4f76b95e50
      size: 1217
    params:
      params.yaml:
        egit.epoch: 200
        egit.l2: 0.001
        egit.lr: 0.5
    outs:
    - path: model/agirlik.npy
      hash: md5
      md5: a6fd7e8609015c93aedb22cdd7e351c4
      size: 3212
    - path: plots/kayip.csv
      hash: md5
      md5: 5195f765f5c7b400cf74f50c1bcf6bef
      size: 2502
$ dvc metrics show
Path          dogrulama_dogruluk    dogrulama_kayip    egit_dogruluk
metrics.json  0.7167                0.8661             1.0
$ dvc push
32 files pushed
```

*Parametre değişimi ve run-cache.* `egit.lr` değişince yalnız iki aşama koşar. Eski değere dönünce run-cache devreye girer. `kare_adim` değişince üç aşama koşar.

```
--- egit.lr 0,5 -> 0,2: yalnız egit ve degerlendir koşmalı ---
$ dvc repro
'data\ham.dvc' didn't change, skipping
Stage 'hazirla' didn't change, skipping
Running stage 'egit':
> python src/egit.py
egit: lr=0.2 epoch=200 son kayip 0.0557
Updating lock file 'dvc.lock'

Running stage 'degerlendir':
> python src/degerlendir.py
degerlendir: dogrulama dogruluk 0.7333
Updating lock file 'dvc.lock'
Use `dvc push` to send your updates to remote storage.

--- egit.lr geri 0,5: run-cache durumu ---
$ dvc repro
'data\ham.dvc' didn't change, skipping
Stage 'hazirla' didn't change, skipping
Stage 'egit' is cached - skipping run, checking out outputs
Updating lock file 'dvc.lock'

Stage 'degerlendir' is cached - skipping run, checking out outputs
Updating lock file 'dvc.lock'
Use `dvc push` to send your updates to remote storage.

--- hazirla.kare_adim 5 -> 4: üç aşama da koşmalı ---
$ dvc repro
'data\ham.dvc' didn't change, skipping
Running stage 'hazirla':
> python src/hazirla.py
hazirla: egit 300 kare, dogrulama 300 kare
Updating lock file 'dvc.lock'

Running stage 'egit':
> python src/egit.py
egit: lr=0.5 epoch=200 son kayip 0.0358
Updating lock file 'dvc.lock'

Running stage 'degerlendir':
> python src/degerlendir.py
degerlendir: dogrulama dogruluk 0.6767
Updating lock file 'dvc.lock'
Use `dvc push` to send your updates to remote storage.
(kare_adim geri 5; repro çalıştırıldı)
```

*Erken kesme.* Yalnız yorum satırı değişti.

```
--- erken kesme: hazirla.py'ye yalnız yorum satırı eklendi ---
$ dvc repro
'data\ham.dvc' didn't change, skipping
Running stage 'hazirla':
> python src/hazirla.py
hazirla: egit 240 kare, dogrulama 240 kare
Updating lock file 'dvc.lock'

Stage 'egit' didn't change, skipping
Stage 'degerlendir' didn't change, skipping
Use `dvc push` to send your updates to remote storage.
```

*Bölüm 3 — veri sürümü 2.* Dört video eklendi: önbellekte +5 nesne; sonra `metrics diff` ve veri/model özetlerinin etiket başına okunması.

```
=== 3. Veri sürümü 2: dört video eklendi ===
$ dvc add data/ham
önbellek nesneleri önce (48, 4), sonra (53, 5); yeni nesne 5 (4 video + 1 manifest)
--- v1 ve v2 manifestlerinin birleşimi: kopya ile içerik adresli saklama ---
kayıt toplamı 52 (v1 + v2), tekil dosya 28; her sürümü ayrı kopyalasaydık 5331456 bayt, içerik adresli 2870784 bayt (oran 1.857); iki manifest ayrıca
$ dvc repro
'data\ham.dvc' didn't change, skipping
Running stage 'hazirla':
> python src/hazirla.py
hazirla: egit 300 kare, dogrulama 260 kare
Updating lock file 'dvc.lock'

Running stage 'egit':
> python src/egit.py
egit: lr=0.5 epoch=200 son kayip 0.0496
Updating lock file 'dvc.lock'

Running stage 'degerlendir':
> python src/degerlendir.py
degerlendir: dogrulama dogruluk 0.7115
Updating lock file 'dvc.lock'
Use `dvc push` to send your updates to remote storage.
$ dvc push
12 files pushed
$ dvc metrics diff v1 v2
Path          Metric              v1      v2      Change
metrics.json  dogrulama_dogruluk  0.7167  0.7115  -0.0052
metrics.json  dogrulama_kayip     0.8661  0.8901  0.024

--- veri sürümü ile model sürümünün bağı: etiket başına dvc.lock'tan okunan özetler ---
v1: veri 8667e2facbcf.dir  model a6fd7e860901
v2: veri 165394d66719.dir  model c18d682010f0
```

*Bölüm 4 — deneyler.* İki deney ve `dvc exp show` tablosu.

```
=== 4. Deneyler: dvc exp run, dvc exp show ===
$ dvc exp run -n lr_dusuk -S egit.lr=0.05
Reproducing experiment 'lr_dusuk'
'data\ham.dvc' didn't change, skipping
Stage 'hazirla' didn't change, skipping
Running stage 'egit':
> python src/egit.py
egit: lr=0.05 epoch=200 son kayip 0.2176
Updating lock file 'dvc.lock'

Running stage 'degerlendir':
> python src/degerlendir.py
degerlendir: dogrulama dogruluk 0.7346
Updating lock file 'dvc.lock'

Ran experiment(s): lr_dusuk
Experiment results have been applied to your workspace.
$ dvc exp run -n lr_yuksek -S egit.lr=2.0
Reproducing experiment 'lr_yuksek'
'data\ham.dvc' didn't change, skipping
Stage 'hazirla' didn't change, skipping
Running stage 'egit':
> python src/egit.py
egit: lr=2.0 epoch=200 son kayip 0.0416
Updating lock file 'dvc.lock'

Running stage 'degerlendir':
> python src/degerlendir.py
degerlendir: dogrulama dogruluk 0.6808
Updating lock file 'dvc.lock'

Ran experiment(s): lr_yuksek
Experiment results have been applied to your workspace.
$ dvc exp show --no-pager --only-changed --drop Created
 ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
  Experiment                dogrulama_dogruluk   dogrulama_kayip   egit_dogruluk   egit.lr   model\agirlik.npy
 ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
  workspace                             0.6808            1.1806               1   2         782a809cf44c2e793a9681bafd9dac7c
  main                                  0.7115            0.8901               1   0.5       c18d682010f09f44de3fa854eff1923a
  ├── d25524e [lr_yuksek]               0.6808            1.1806               1   2         782a809cf44c2e793a9681bafd9dac7c
  └── 75603cf [lr_dusuk]                0.7346            0.6338            0.96   0.05      b957545396d203ef94fadd93fab83285
 ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
$ git status --short
```

*Bölüm 5 ve 6 — uzak depo ve eski sürüme dönüş.* Önbellek ve çalışma alanı silinir, `pull` geri getirir; `git checkout v1` sonrası `dvc checkout` eksik nesneleri bildirir, `pull` tamamlar.

```
=== 5. Uzak depo: önbelleği sil, pull ===
$ dvc remote list
yerel   C:\iyex\githup\ml-yol-haritasi\asama-8\kod\0028_dvc_demo\_uzak  (default)
uzak depodaki nesne sayısı: 44; önbellekteki: 68
önbellek ve çalışma alanındaki veri/model silindi
$ dvc status
hazirla:
	changed deps:
		deleted:            data\ham
	changed outs:
		not in cache:       data\hazir
egit:
	changed deps:
		deleted:            data\hazir\egit_X.npy
		deleted:            data\hazir\egit_y.npy
	changed outs:
		not in cache:       model\agirlik.npy
degerlendir:
	changed deps:
		deleted:            model\agirlik.npy
		deleted:            data\hazir\dogrulama_X.npy
		deleted:            data\hazir\dogrulama_y.npy
data\ham.dvc:
	changed outs:
		not in cache:       data\ham
$ dvc pull
A       data\ham\
A       data\hazir\
A       model\agirlik.npy
36 files fetched and 34 files added
$ dvc status
Data and pipelines are up to date.
pull sonrası: data/ham'da 28 video; önbellek nesneleri (36, 2)

=== 6. Eski veri sürümüne dön: git checkout v1 + dvc checkout ===
$ dvc checkout
M       data\ham\
ERROR: Checkout failed for following targets:
model\agirlik.npy
data\hazir
Is your cache up to date?
<https://error.dvc.org/missing-files>
(yerel önbellekte v1 hat çıktıları yok; uzak depodan çekilir)
$ dvc pull
A       data\hazir\
A       model\agirlik.npy
8 files fetched and 6 files added
v1: data/ham'da 24 video; metrics.json = {'dogrulama_dogruluk': 0.7167, 'dogrulama_kayip': 0.8661, 'egit_dogruluk': 1.0}
v1 etiketindeki ilk çalıştırma metriği: {'dogrulama_dogruluk': 0.7167, 'dogrulama_kayip': 0.8661, 'egit_dogruluk': 1.0}
$ dvc checkout
M       data\ham\
M       data\hazir\
M       model\agirlik.npy
main: data/ham'da 28 video; metrics.json = {'dogrulama_dogruluk': 0.7115, 'dogrulama_kayip': 0.8901, 'egit_dogruluk': 1.0}
```

*Bölüm 7 — önbellek bağlantı türleri* (128 MiB tek dosya).

```
=== 7. Önbellek bağlantı türleri (128 MiB tek dosya) ===
dvc add (md5 hesabı + önbelleğe kopya): 3.50 s
cache.type=copy      çıkış=  0 süre= 2.93 s  dosya var=True   sembolik=False  bağ sayısı=1
cache.type=hardlink  çıkış=  0 süre= 2.57 s  dosya var=True   sembolik=False  bağ sayısı=2
cache.type=symlink   çıkış=255 süre= 2.73 s  dosya var=False  sembolik=False  bağ sayısı=-
   neden: OSError: [WinError 1314] Gereken ayrıcalık istemci tarafından sağlanmıyor:
cache.type=reflink   çıkış=255 süre= 2.41 s  dosya var=False  sembolik=False  bağ sayısı=-
   neden: OSError: [Errno 129] reflink is not supported
hardlink: çalışma alanı dosyasına bir bayt yazıldı
önbellek nesnesinin md5'i adıyla aynı mı: False
```

*Bölüm 8 — tuzaklar.* Çıktı belirlenimciliği, bölme kararlılığı, kare düzeyi sızıntı, çarpışma üst sınırı.

```
=== 8. Tuzaklar ===
--- aynı içerik, iki yazım, 2 s arayla: dosya özeti aynı mı ---
np.save            : 78cca9ef74 / 78cca9ef74  aynı mı: True
np.savez           : 081c671104 / 081c671104  aynı mı: True
gzip (mtime=şimdi) : 9397d39015 / a4b08100b1  aynı mı: False
gzip (mtime=0)     : a112c0645d / a112c0645d  aynı mı: True

--- bölme kararlılığı: 24 videoya 4 video eklenince eski videoların kaç tanesinin tarafı değişti ---
permütasyon (tohum 0) : doğrulamada 7 -> 8 video; eski 24'ten tarafı değişen: 5
md5(ad) mod 10        : doğrulamada 12 -> 13 video; eski 24'ten tarafı değişen: 0

--- kare düzeyinde sızıntı: aynı model, iki bölme (28 video, her kare) ---
video düzeyi (md5)          : eğitim 1500 kare, doğrulama 1300 kare, doğrulama doğruluğu 0.7085
kare düzeyi (rastgele %30)  : eğitim 1952 kare, doğrulama 848 kare, doğrulama doğruluğu 0.7866

--- çarpışma olasılığı üst sınırı (doğum günü sınırı): p <= n^2 / 2^(b+1), b = 128 ---
n = 1e+06: p <= 1.469e-27
n = 1e+09: p <= 1.469e-21
```

*Bölüm 9 — elle örnek doğrulaması.*

```
=== 9. Elle örnek doğrulaması: kirli küme ve süre (süreler varsayımdır, ölçülmedi) ===
değişiklik yok                    : koşan []                                           0 dk  (hep baştan: 54 dk)
egit.lr değişti                   : koşan ['degerlendir', 'egit']                     14 dk  (hep baştan: 54 dk)
hazirla.kare_adim değişti         : koşan ['degerlendir', 'egit', 'hazirla']          54 dk  (hep baştan: 54 dk)
hazirla.py'ye yorum (çıktı aynı)  : koşan ['hazirla']                                 40 dk  (hep baştan: 54 dk)
hızlanma, egit.lr durumu: 3.86x

--- deney farkı ne kadar büyük: kareler bağımsız olsaydı standart hata ---
SE = sqrt(p(1-p)/n) = 0.0281; lr=0.05 ile taban arasındaki fark 0.0231 = 0.82 SE
--- hash bölmesinin küçük n'de sapması: 24 video, hedef oran 0,3 ---
beklenen 7.2 video, sd 2.245; gözlenen 12 video = 2.14 sd

temizlik: 0028_dvc_demo silindi: True
```

#### Çıktıyı oku

![Tablo](gorsel/k1-tab-03.png)

Sınırlar. (1) Model çok küçüktür (256 girdili softmax regresyonu); eğitim doğruluğu 1,0'a varır, yani ezberler. Bu derste modelin kalitesi değil hattın davranışı ölçülür. (2) `dvc push -A` (bütün etiket ve commit'ler) bu makinede v1 nesnelerini göndermedi; nedeni araştırılmadı. Bu yüzden her sürümden sonra ayrı `dvc push` yapıldı. (3) Etiketler sentetiktir. (4) Gerçek bir uzak depo (S3, SSH) ve `dvc gc` denenmedi; uzak depo yerel bir klasördür.

### Sık yapılan hatalar

**Hata 1: git commit yapıp dvc push yapmamak.** Belirti: etiket ve `.dvc` dosyası başka makinede var; `dvc pull` "Some of the cache files do not exist neither locally nor on remote" der. Neden: git yalnız fişi taşır; nesneler ayrı yoldan, `dvc push` ile gider. Bu dersin geliştirilmesinde yaşandı: `push -A` v1 nesnelerini göndermedi, sonradan v1'e dönünce eksik nesne uyarısı çıktı. Düzeltme: her veri ya da hat commit'inden sonra `dvc push`; CI'da "commit varsa nesne uzakta var mı" denetimi.

**Hata 2: Belirlenimci olmayan çıktı.** Belirti: hiçbir şey değişmediği halde alt aşamalar her seferinde yeniden koşar; run-cache vurmaz. Neden: çıktı dosyasına zaman damgası ya da ad girer. Ölçüm: aynı içerik 2 s arayla `gzip` ile yazıldı; `mtime` varsayılanıyla iki özet farklı, `mtime=0` ile aynı. `np.save` ve `np.savez` bu NumPy sürümünde iki yazımda aynı özeti verdi (denendi). Düzeltme: çıktıyı belirlenimci yaz (`mtime=0`, sıralı anahtar, sabit biçim); aynı girdiyle iki kez koşup özetleri karşılaştır.

**Hata 3: Parametreyi params: altında bildirmemek.** Belirti: parametreyi değiştirdin, `dvc repro` "up to date" dedi. Neden: DVC yalnız adı yazılan anahtarları izler (ölçüm: kilitte yalnız `egit.lr`, `epoch`, `l2` yazılıydı). Kodun içine gömülü sabit ya da başka dosyadan okunan değer görünmez. Bu makinede bildirilmemiş anahtarla ayrıca denenmedi; kural kilit dosyasının içeriğinden çıkar. Düzeltme: aşamanın okuduğu her anahtarı `params:` altına yaz; sabitleri `params.yaml`'a taşı.

**Hata 4: Bölmeyi her koşuda rastgele yeniden üretmek ya da kare düzeyinde bölmek.** Belirti: veri eklenince doğrulama kümesi sessizce değişir; ya da doğrulama doğruluğu gerçekçi olmayacak kadar yüksektir. Ölçüm: 4 video eklenince permütasyon bölmesinde 24 eski videonun 5'i taraf değiştirdi; ad özetiyle 0. Kare düzeyinde bölme 0,7866, video düzeyinde 0,7085 verdi. Düzeltme: bölmeyi video düzeyinde, yalnız ada bağlı bir kuralla ya da dondurulmuş bir listeyle yap; listeyi sürümle.

**Hata 5: Sabit ya da sembolik bağlı dosyayı yerinde düzenlemek.** Belirti: `dvc status` temiz ya da tuhaf; başka bir sürüm bozuk veri görür. Neden: sabit bağda çalışma alanı dosyası ile önbellek nesnesi aynı veridir. Ölçüm: `hardlink` modunda dosyaya 1 bayt yazıldıktan sonra önbellek nesnesinin md5'i adıyla eşleşmedi. Düzeltme: veriyi yerinde değiştirme; yeni dosya yaz ve `dvc add` yap. Bağ kullanıyorsan `cache.protected` ayarına bak (bu makinede denenmedi).

**Hata 6: exp show tablosundaki farkı kanıt saymak.** Belirti: "lr 0,05 daha iyi" diye karar verilir; yeni veriyle sıralama değişir. Neden: ölçülen fark 0,82 standart hata, üstelik kareler bağımlı. Düzeltme: doğrulamayı video düzeyinde ve yeterince büyük tut; farkı bağımsız birim (video) sayısına göre tart; çok tohum ve çok bölme kullan (Aşama 3, Ders 0030).

**Hata 7: git checkout yapıp dvc checkout'u unutmak.** Belirti: kod ve fişler v1; çalışma alanındaki veri hâlâ v2. Eğitim "v1 kodu" ile v2 verisinde koşar ve sonuç yanlış sürüme yazılır. Neden: git dosyaları değiştirir; veriyi DVC getirir. Ölçülen: v1'e geçişte `dvc checkout` ham dizini 28'den 24 videoya indirdi. Unutulursa uyuşmazlık sessizdir. Bu makinede "unutma" durumu ayrıca denenmedi; `dvc status` farkı gösterir. Düzeltme: `git checkout` ardından hemen `dvc checkout`; ya da git hook ile otomatikleştir.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Bir veri sürümünü başkasına teslim etmek için hangi dosyaları git'e koyar, hangisini `dvc push` ile gönderirsin?

a) Veri dosyalarını git'e, `.dvc` dosyalarını `dvc push` ile

b) `.dvc`, `dvc.yaml` ve `dvc.lock` dosyalarını git'e; veri nesnelerini `dvc push` ile uzak depoya

c) Yalnız `dvc.lock`'u git'e; `.dvc` dosyaları gerekmez

d) Hiçbirini git'e; `dvc push` hepsini taşır

**Soru 2.** `hazirla.py`'ye yalnız yorum satırı eklenip `dvc repro` koşulunca `hazirla` koştu, `egit` ve `degerlendir` atlandı. Neden?

a) `egit` kendi kodunu değiştirmediği için; alt aşamalar kodlarına bakar, girdilerine bakmaz

b) DVC yorum satırını yok sayar; bu yüzden `hazirla` da koşmamalıydı

c) `hazirla`'nın kod özeti değişti, o yüzden koştu; çıktısının özeti değişmedi, o yüzden alt aşamaların girdi özeti aynı kaldı

d) Run-cache `hazirla`'yı atlamadı ama alt aşamaları atladı; bu tesadüftür

**Soru 3.** *b* = 128 bitlik özet, *n* = 10⁶ nesne. Çarpışma olasılığının *n*²/2ᵇ⁺¹ üst sınırı yaklaşık kaçtır?

a) 1,5×10⁻²⁷

b) 1,5×10⁻²¹

c) 2,9×10⁻²⁷

d) 1,5×10⁻³³

**Soru 4.** 24 videolu bir dizine 4 video eklenip `dvc add` yapıldı. Önbelleğe kaç yeni nesne girer?

a) 4

b) 28

c) 29

d) 5

**Soru 5.** `dvc exp show`'da *η* = 0,05 deneyi tabanın 0,0231 üstünde. Doğrulama 260 kare; kareler bağımsız olsaydı standart hata 0,0281. Hangisi doğrudur?

a) Fark 1 standart hatanın altında; öyleyse fark yoktur

b) Fark 1 standart hatanın altında; üstelik kareler bağımlı, bu yüzden sıralama kanıt değil, yalnız kayıt

c) Fark 2 standart hatadan büyük; *η* = 0,05 kesin daha iyidir

d) Standart hata yalnız tohum sayısına bağlıdır; bu demoda hesaplanamaz

### Kendin yap

1. **Elle türet ve doğrula.** Elle örneğin dizinine `c.txt` (içerik: `gunaydin` + satır sonu) ekle ve `b.txt`'yi `dunya!` + satır sonu yap. Yeni manifestin satırlarını, kaç yeni nesne girdiğini ve hangilerinin aynı kaldığını yaz. Sonra betikteki `data/mini` bölümünü bu iki değişikliği yapacak biçimde genişlet ve `dvc add` sonrası önbellek sayısını karşılaştır. **Cevap:**  Yeni manifest üç kayıt içerir (a, b', c), yola göre sıralı: `a.txt` (eski özet), `b.txt` (yeni özet), `c.txt`. Yeni nesneler: *c* içeriği, yeni *b* içeriği, yeni manifest = 3. `a.txt` nesnesi aynı kalır; eski *b* nesnesi ve eski manifest önbellekte kalır (sürüm 1 onları göstermeye devam eder). Beklenen sayı: önbellek 3 → 6. Özetlerin kendisini `hashlib.md5` ile hesapla; manifest baytlarını DVC'nin yazdığı biçimle (`json.dumps` varsayılan ayırıcılar, `md5` ve `relpath` anahtarları) kur. Bu makinede egzersiz ayrıca koşturulmadı; Bölüm 1'deki aynı yöntem iki dosyalı durumda doğrulandı.
2. **Kirli küme.** Hat: A → B → C ve A → D. Süreler (dk): `t_A = 30`, `t_B = 10`, `t_C = 5`, `t_D = 8`. (a) `B`'nin parametresi değişti ve çıktısı değişti. (b) Aynı değişiklik, ama `B` aynı baytları üretti. (c) `A`'nın kodu değişti, çıktısı aynı. Her durumda koşan kümeyi ve süreyi bul. Hep baştan süre kaç dakikadır? **Cevap:**  Hep baştan: 30 + 10 + 5 + 8 = 53 dk. (a) *R* = {*B*, *C*}, *D* etkilenmez (*B*'nin alt aşaması değil): 10 + 5 = 15 dk. (b) *B* koşar, çıktı aynı, *C* atlanır: *R* = {*B*}, 10 dk. (c) *A* koşar, çıktı aynı, *B* ve *D* atlanır: *R* = {*A*}, 30 dk. Kuralı Bölüm 9'daki kodla aynı yapıda yazıp denetle: `alt` sözlüğüne *A*: [*B*, *D*], *B*: [*C*] gir.
3. **Gerçek video için hat tasarla.** 500 GB ham video, 6 saatlik kare çıkarma, etiketler ayrı bir CSV, eğitim 40 dk. `dvc.yaml` iskeletini yaz: hangi aşamalar, hangi bağımlılıklar, hangi parametreler, hangi çıktılar? Bölmeyi nasıl dondurursun? Hangi değişiklik hangi aşamaları koşturur? **Cevap (şekil önerisi):**  Öneri; 500 GB bu makinede denenmedi. Ham video `dvc add data/video` ile izlenir (dizin manifesti). Etiket CSV'si ayrı `dvc add`. Aşamalar: `kareler` (deps: `data/video`, kod; params: `kare_adim`, çözünürlük; outs: `data/kareler`); `bolme` (deps: video adları listesi ya da ham dizin manifesti, kod; params: `pay`; outs: `bolme.json`, dondurulmuş liste); `egit` (deps: `data/kareler`, `bolme.json`, etiket CSV; params: `lr`, `epoch`; outs: model; metrics). Değişiklikler: `lr` → yalnız `egit` (40 dk). Etiket düzeltmesi → yalnız `egit` (kareler yeniden çıkmaz). `kare_adim` → `kareler` + `egit` (6 sa 40 dk). Yeni video → `kareler` yeniden koşar; çıkarma videoya göre ayrı çıktıya bölünürse (her video ayrı aşama ya da `foreach`) yalnız yeni video işlenir. `bolme` dondurulmuş listeye yeni videoları ad özetiyle ekler.

## Konu 2: MLflow model kaydı ve CI kalite kapısı

### Önce hatırla

Ders 0028'den üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** `dvc.lock` neyi kaydeder ve neden git'e girer?

**Soru 2.** İki deney arasındaki 0,0231'lik farkı neden kanıt saymadık?

**Soru 3.** Veri sürümünü model sürümüne bağlamak için hangi iki şeyi kaydedersin?

### Neden gerekli

Ders 0028 veriyi ve hattı sürümledi. Ortada hâlâ üç boşluk var.

- **Denemeler dağınık.** On deneme koştun; hangisinin hangi parametreyle hangi mAP'i verdiğini terminal geçmişinden çıkarırsın. Kayıt yoksa karşılaştırma yoktur.
- **"Üretimdeki model hangisi?" sorusu dosya adına bağlı.** `model_son_final2.pt` bir sürüm sistemi değildir. Hangi dosyanın hangi koşudan geldiği, hangi kapıdan geçtiği, kimin onayladığı kaydedilmelidir.
- **Gerileme sessiz girer.** Birisi veri hattını değiştirir, eğitim hâlâ çalışır, kayıp düşer, model bir sınıfta çöker. Ya da daha iyi mAP'li model üç kat yavaştır ve gecikme bütçesini aşar. İnsan gözüyle her değişiklikte bakılmaz; makine bakmalıdır.

Sculley ve diğ. (2015) "Monitoring and Testing" başlığında birim ve uçtan uca testlerin değerli ama yetersiz olduğunu söyler; canlı izleme gerekir. Bu ders çevrimdışı kapıyı kurar; canlı izleme Ders 0030'dur. Aynı makale, elle ayarlanmış eşiklerin model yeni veriyle güncellenince geçersiz kalabileceğini söyler (karar eşikleri üzerine bir uyarı); bu yüzden eşikleri bu derste ölçümden seçeceğiz, tahminle değil. "Reproducibility Debt" başlığı ise rastgelelik ve paralel öğrenmedeki belirlenimsizliği yeniden üretimin önündeki engel olarak sayar; kapının neden tek bir mAP değerine değil gürültü payına bakması gerektiğini bu cümle destekler.

Üç parça, üç iş bölümü: **MLflow** denemeyi ve modeli kaydeder; **DVC** veriyi ve hattı sürümler; **CI** her değişiklikte testleri ve kapıyı koşturur. Üçünü bir commit bağlar.

### Sezgi

Bir kütüphane düşün. Her kitabın bir *baskı numarası* vardır ve basılmış baskı değişmez. Rafın başındaki "güncel baskı" kartı ise bir işaretçidir; kütüphaneci kartı başka baskıya çevirir. MLflow'da sürüm baskıdır, takma ad karttır. Yeni baskı gelince kütüphaneci hemen kartı çevirmez: önce baskı kontrolünden (kapı) geçer. Kart yanlış çevrilirse geri çevirmek tek harekettir.

![CI akışı: değişiklik, test işi, kapı işi, model kayıt defteri sürümleri ve takma adlar](gorsel/k2-sek-01.png)

*Şekil 1. Akış. Test işi kırmızıysa kapı hiç koşmaz. Kapı sürümü karşılaştırır; geçen sürüm `champion` işaretçisini alır. Sürümler değişmez; yalnız işaretçi oynar. Burada işaretçiler, dersin kodundaki son durumu gösterir: champion = sürüm 2 (kapıdan geçti), challenger = sürüm 4.*

İkinci fikir *kapı*dır: yeni sürüm, mevcut champion'dan hem kalitede hem hızda "kabul edilemez ölçüde" kötü olmamalıdır. "Kabul edilemez ölçü" bir sezgi değil, ölçülmüş gürültüden seçilmiş bir eşiktir. Eşik gürültüden küçükse iyi modeller de engellenir (yanlış alarm); büyükse gerçek gerileme geçer. Şekil 2 kararın şeklini gösterir.

![Kapı karar bölgesi: yatay eksen gecikme artışı oranı, dikey eksen mAP farkı](gorsel/k2-sek-02.png)

*Şekil 2. Kapının karar bölgesi (*τ*ₘ = 0,01, *τ*ₗ = 0,25). Gölgeli dikdörtgen geçiş bölgesi; iki koşul birlikte sağlanmalıdır. aday-1…3 elle örneğin varsayım sayılarıdır; v2, v3, v4 dersin kodundaki ölçümlerdir (v2 ve v3, champion = v1 / v2 karşısında). Eksenin dışına taşan iki ölçüm okla gösterilir.*

### Matematik: adım adım

**Gösterim.** *P* bir sınıfın pozitif örnek sayısı, *N* toplam örnek, *C* sınıf sayısı. *s*ᵢ örnek *i* için sınıfa ait skor (softmax olasılığı). relₖ ∈ {0, 1} skora göre azalan sıralamada *k*. örneğin pozitif olup olmadığı. AP ortalama kesinlik (average precision), mAP sınıflar üzerinde ortalaması. Kapıda Δₘ = yeni mAP − champion mAP, *r* = yeni gecikme / champion gecikme − 1. *τ*ₘ, *τ*ₗ iki eşik. *σ* aynı yapılandırmanın tohumdan gelen mAP standart sapması. Φ standart normal dağılım fonksiyonu.

#### 1. İzleme verisinin yapısı

Bir MLflow run'ı bir kayıttır: (kimlik, *θ*, {*m*ⱼ(*t*)}, *E*, *A*). *θ* parametreler (tek değer, değişmez), *m*ⱼ(*t*) metrikler (adıma *t* göre bir dizi), *E* etiketler (serbest metin), *A* yapıtlar (dosyalar). Kod, Bölüm 3'te 10 epoch'luk bir eğitimi kaydeder: metrik geçmişi 10 nokta, adım 0…9 (çıktıya bak). Parametre ile metrik ayrımı pratik bir kuraldır: parametre "ne verdim", metrik "ne çıktı".

**İzleme sunucusu.** MLflow izleme sunucusu iki depoya yazar: *arka uç deposu* (run, parametre, metrik, etiket, model kaydı; SQLite ya da PostgreSQL gibi bir veri tabanı) ve *yapıt deposu* (dosyalar; yerel klasör ya da nesne deposu). İstemci sunucunun adresini `MLFLOW_TRACKING_URI` ile alır; CI koşucusu da kayıt defterine aynı adresle bağlanır (YAML'da sırdan okunur). Bu derste sunucu süreci açılmadı: betik SQLite dosyasını doğrudan arka uç olarak kullanır, yapıtlar yanındaki klasöre gider. Kayıt ve takma ad API'si iki durumda aynıdır; ekip kullanımında paylaşılan sunucu gerekir.

**Bölüm iş bölümü.** DVC içerik özetiyle veriyi ve hattı sürümler; MLflow denemenin *sonucunu* tutar. İkisini bağlayan şey run etiketine yazılan git commit'i ve veri özetidir. Bu bağ elle konmazsa, "v7 hangi veriyle eğitildi" sorusu sonradan cevaplanamaz (Ders 0028, Soru 3).

#### 2. AP ve mAP: tanım ve türetme

![Türetme kartı: 2. AP ve mAP: tanım ve türetme](gorsel/k2-tur-01.png)

*Türetme kartı: AP ve mAP: tanım ve türetme (adımlar numaralı).*

**Sınır.** Bu derste ölçülen "mAP" bir *sınıflandırma* mAP'idir: sınıf başına AP, kare başına tek etiket. Nesne tespitindeki mAP kutuların IoU ile eşleştirilmesini de ister; bu derste hesaplanmadı. Kapı mantığı iki durumda aynıdır: tek sayı üretilir, kapı o sayıyı karşılaştırır.

#### 3. Kapı kuralı

Yeni sürüm ancak ve ancak iki koşul birlikte sağlanırsa geçer:

![Formül: G = \mathbf{1}\big[\ \Delta_m \ge -\tau_m\ \big]\ \cdot\ \mathbf{1}\big[\ r \le \tau_l\ \big]](gorsel/k2-form-01.png)

Bu bir *gerileme yok* kapısıdır, bir *iyileşme şart* kapısı değildir: Δₘ ∈ [−*τ*ₘ, 0) olan, biraz kötü ama gürültü payı içindeki model de geçer. İyileşme şart koşulursa (Δₘ > 0) aynı kalitedeki bir modelin yaklaşık yarısı boşuna engellenir (Bölüm 4). İki koşulun mantıksal VE'si olması, birinde ödün verip öbüründe kazanmayı engeller: daha iyi ama üç kat yavaş model (Şekil 2'de sağ üst) geçmez.

#### 4. Tolerans seçimi: yanlış engel ve yakalama

![Türetme kartı: 4. Tolerans seçimi: yanlış engel ve yakalama](gorsel/k2-tur-02.png)

*Türetme kartı: Tolerans seçimi: yanlış engel ve yakalama (adımlar numaralı).*

#### 5. Gecikme ölçümü ve eşik

![Türetme kartı: 5. Gecikme ölçümü ve eşik](gorsel/k2-tur-03.png)

*Türetme kartı: Gecikme ölçümü ve eşik (adımlar numaralı).*

#### 6. Sürüm ve takma ad: değişmez ve değişken

Sürüm numarası kayıt defterinde bir kez yazılır; içeriği (model dosyaları, imza, kaynak run) değişmez. Takma ad *sürüme işaret eden bir işaretçidir*; bir takma ad bir anda tek sürümü gösterir. Çıktıda: `challenger` sırayla 2, 3, 4'e atandı ve sonunda 4'ü gösterdi. Sonuçları:

- **Terfi tek yazma.** `set_registered_model_alias(ad, "champion", "2")` tek bir işaretçiyi çevirir; yarım terfi yoktur. Geri alma da aynı çağrıdır (çıktıda "geri alma: champion → v1").
- **Tüketici takma adı okur.** Hizmet `models:/tesis-sinifla@champion` adresini yükler; sürüm numarasını bilmez. Sürüm sabitlemek istersen `models:/tesis-sinifla/2`. İkisi arasındaki seçim: tekrarlanabilirlik için sürüm, otomatik güncelleme için takma ad.
- **Etiket** sürüme bilgi iliştirir (`kapi=gecti`, `veri_surumu`); kimin neyi neden onayladığını denetim izi olarak tutar.

#### 7. İmza ve girdi örneği

İmza (signature), modelin girdi ve çıktı *şemasını* kaydeder: burada girdi `Tensor float32 (-1, 256)`, çıktı `Tensor float32 (-1, 4)` (-1: değişken batch). Girdi örneği gerçek bir örnek satırdır; dışa aktarma (iz sürme) ve sunum doğrulaması için kullanılır. İmzayı *modelin gerçek çıktısından* çıkarmak gerekir: bu derste model ham logit döndürür, bu yüzden imza logit'ten çıkarıldı (softmax'tan çıkarılsaydı biçim aynı, anlam yanlış olurdu; çıktıda pyfunc ham logit verir, satır toplamı 1 yalnız softmax sonrası). MLflow 3.18'de PyTorch modeli varsayılan olarak `pt2` biçiminde (`torch.export`, izlenmiş grafik) kaydedilir. Bu biçim pickle değildir, yüklerken keyfî kod çalıştırmaz; bedeli: girdi örneği zorunludur, yüklenen nesne `eval()` desteklemez ve ağırlıkların aygıtı ile yükleme aygıtı eşleşmelidir (üçüyle de geliştirme sırasında hata olarak karşılaşıldı).

#### 8. CI: iş akışının yapısı ve süre bütçesi

GitHub Actions'ta **iş akışı** (workflow) bir YAML dosyasıdır; **tetikleyici** (`on:`) onu başlatır; **iş** (job) ayrı bir koşucuda çalışır; **adım** (step) işin içinde sıralı komuttur. `needs:` işleri bir yönlü çizgeye (DAG) dizer. **Önbellek** anahtarı bağımlılık dosyasının özetidir: içerik değişmezse indirme atlanır (Ders 0028'deki içerik adresleme ile aynı fikir). `concurrency` aynı dalda eski koşuyu iptal eder; `permissions` yetkiyi en aza indirir.

**Süre.** Aşama süreleri *t*₁ ≤ *t*₂ ≤ *t*₃ ve aşamaların hata olasılıkları *p*₁, *p*₂ ise ilk hatada duran sıranın beklenen süresi

![Formül: E[T] = t_1 + (1-p_1)\,t_2 + (1-p_1)(1-p_2)\,t_3](gorsel/k2-form-02.png)

Varsayım sayıları: test 2 dk, duman 1 dk, kapı 20 dk; *p*₁ = 0,2, *p*₂ = 0,1. *E*[*T*] = 2 + 0,8·1 + 0,8·0,9·20 = 2 + 0,8 + 14,4 = 17,2 dk; hepsi koşarsa 23 dk; tasarruf 5,8 dk (%25). Kural: ucuz ve sık kırılan denetim önce.

#### 9. Motor derleme neden CI'da değil

TensorRT motoru (`.engine`) derleme sırasında hedef GPU için çekirdek seçer ve zamanlama ölçer; dosya GPU mimarisine ve TensorRT sürümüne bağlıdır (Ders 0014–0016). Bulut koşucusunun GPU'su ya da GPU'suzluğu hedef cihazla aynı değildir. Bu yüzden CI *taşınabilir* yapıtı (ONNX ya da pt2) doğrular ve kayda yazar; motor, champion değişince hedef cihazda derlenir. Gecikme eşiği de bu yüzden hedef donanımdaki bir koşucuda (`self-hosted, gpu`) ölçülmelidir. Bu derste motor derlenmedi; YAML'daki yorum bu kararı yazar.

### Elle örnek: AP, mAP ve kapı kararı

Altı örnek, iki sınıf (A, B). Etiketler: *y* = [*A*, *B*, *A*, *A*, *B*, *B*]. A olasılığı `p_A = [0,9; 0,8; 0,7; 0,6; 0,5; 0,4]`; B olasılığı `1 − p_A = [0,1; 0,2; 0,3; 0,4; 0,5; 0,6]`. Sayılar kodun 1. bölümünün çıktısıyla aynıdır.

#### Adım 1: sınıf A

- Azalan skor sırası: örnek 0, 1, 2, 3, 4, 5 (0,9 … 0,4). rel = [1, 0, 1, 1, 0, 0] (örnek 0, 2, 3 A'dır). *P* = 3.
- P@1 = 1/1 = 1; P@3 = 2/3 = 0,6667 (ilk üçte 2 pozitif); P@4 = 3/4 = 0,75.
- `AP_A = (1 + 0,6667 + 0,75)/3 = 2,41667/3 = 0,80556`. Kod: 0,80556.

#### Adım 2: sınıf B

- B skoru artan sırada: 0,1 (örnek 0) … 0,6 (örnek 5); azalan sıra: örnek 5, 4, 3, 2, 1, 0. rel = [1, 1, 0, 0, 1, 0] (örnek 5, 4, 1 B'dir). *P* = 3.
- P@1 = 1; P@2 = 2/2 = 1; P@5 = 3/5 = 0,6.
- `AP_B = (1 + 1 + 0,6)/3 = 0,86667`. Kod: 0,86667.

#### Adım 3: mAP

mAP = (0,80556 + 0,86667)/2 = 0,83611. Kod: 0,83611.

#### Adım 4: kapı (varsayım sayıları)

Champion: mAP 0,9210, gecikme 52,0 µs. *τ*ₘ = 0,01, *τ*ₗ = 0,25.

![Tablo](gorsel/k2-tab-01.png)

aday-3 daha iyi mAP'e rağmen kalır; aday-2 hız açısından aynı olsa da kalır. Kod aynı işlevi (`kapi`) çağırır ve aynı kararları verir.

### Kod: izleme, model kaydı, gürültü ölçümü, kapı, CI

Dosyalar: `asama-8/kod/0029_mlflow_kapi.py` (betik) ve `asama-8/kod/0029_github_actions.yml` (iş akışı). Betik `asama-8/kod/0029_mlflow_demo/` altında kendi MLflow deposunu (SQLite + yapıt klasörü) kurar, bütün akışı koşar ve sonunda klasörü siler. MLflow arayüzü açılmaz; ağ portu kullanılmaz. GPU kullanılmaz (CPU, tek iş parçacığı): model küçüktür ve gecikme farkı mimariden gelir. `kapi` alt komutu CI'da çağrılan adımdır; çıkış kodu 0 ya da 1'dir.

```
asama-8\.venv-gpu\Scripts\python.exe -X utf8 asama-8\kod\0029_mlflow_kapi.py > asama-8\kod\cikti\0029_cikti.txt
```

Ortam: Python 3.12.10, NumPy 2.4.6, torch 2.15.0+cu132, MLflow 3.18.0. Veri sentetiktir: 16×16 kare, 4 sınıf (leke konumu), eğitim 2000 (v2 için 6000), test 1000 örnek. Tek çalıştırma yaklaşık iki dakikadır.

Betiğin yapısı: veri üretici ve şema denetimi; küçük MLP ve eğitim; `ap`/`map_`; iki gecikme ölçer (`gecikme_us` tek çağrı, `gecikme_blok` blok kestirici) ve `gecikme_ikili`; saf `kapi` işlevi; `kapi_cli` (kayıt defterinden champion ve adayı yükler, aynı test kümesinde ve aynı makinede karşılaştırır); sekiz bölümlü `main`.

```
"""Ders 0029 — MLflow model kaydı ve CI kalite kapısı.

Bu betik kendi alt klasöründe (asama-8/kod/0029_mlflow_demo/) bir MLflow deposu (SQLite + yapıt
klasörü) kurur, dersin akışını sırayla koşar ve sonunda klasörü siler (--sakla ile kalır).
MLflow arayüzü açılmaz, ağ portu kullanılmaz. GPU kullanılmaz (CPU, tek iş parçacığı).

Bölümler (çıktıda numaralı):
  1  elle örnek: AP/mAP ve kapı kararı (kodla aynı işlev)
  2  veri şeması testi ve birim testleri, duman eğitimi (CI'ın ilk basamağı)
  3  MLflow izleme: run, parametre, metrik (adım adım), yapıt, etiket
  4  model kaydı: imza, girdi örneği, sürümler, takma adlar (champion/challenger), etiketler
  5  gürültü ölçümü: tohum değişimi (mAP) ve ölçüm tekrarı (gecikme); eşik seçimi, yanlış engel oranı
  6  kapı: 4 aday sürüm; geçenin champion olması; CLI ile çıkış kodu (CI kırmızı/yeşil)
  7  takma adla yükleme ve imza zorlaması
  8  GitHub Actions YAML'ının yapı denetimi (0029_github_actions.yml; GitHub'da çalıştırılmadı)

Kapı modu (CI'da çağrılan):
  python 0029_mlflow_kapi.py kapi --model ad --surum N [--promote]
  MLFLOW_TRACKING_URI ortam değişkeni depoyu gösterir. Çıkış kodu 0 = geçti, 1 = kaldı.

Çalıştırma:
  asama-8\\.venv-gpu\\Scripts\\python.exe -X utf8 asama-8\\kod\\0029_mlflow_kapi.py > asama-8\\kod\\cikti\\0029_cikti.txt
"""
import argparse
import math
import os
import shutil
import stat
import subprocess
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("MLFLOW_DEFAULT_PREDICTION_DEVICE", "cpu")  # pt2 modeli ağırlıkların aygıtında yüklenir
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import torch
import yaml
from mlflow import MlflowClient
from mlflow.models import infer_signature

torch.set_num_threads(1)
KOD = Path(__file__).resolve().parent
DEMO = KOD / "0029_mlflow_demo"
CIKTI = KOD / "cikti"
MODEL_ADI = "tesis-sinifla"
SINIF, H = 4, 16
GIRDI = H * H

# ------------------------------------------------------------------ veri
def veri_uret(n, tohum):
    """Sentetik 'kare': sınıfa göre konumu değişen Gauss lekesi + gürültü. (n, 256) float32."""
    rng = np.random.default_rng(tohum)
    y = rng.integers(0, SINIF, n)
    cy, cx = np.mgrid[0:H, 0:H]
    X = np.empty((n, H, H), np.float32)
    merkez = [(4, 4), (4, 11), (11, 4), (11, 11)]
    for i in range(n):
        my, mx = merkez[y[i]]
        my, mx = my + rng.normal(0, 2.0), mx + rng.normal(0, 2.0)
        X[i] = np.exp(-((cy - my) ** 2 + (cx - mx) ** 2) / (2 * 2.0 ** 2)) + rng.normal(0, 0.9, (H, H))
    return X.reshape(n, -1), y.astype(np.int64)


def sema_denetle(X, y):
    """Veri şeması testi: biçim, tür, sonlu değer, etiket aralığı, her sınıf var."""
    hatalar = []
    if X.ndim != 2 or X.shape[1] != GIRDI:
        hatalar.append(f"biçim {X.shape}, beklenen (n, {GIRDI})")
    if X.dtype != np.float32:
        hatalar.append(f"tür {X.dtype}, beklenen float32")
    if not np.isfinite(X).all():
        hatalar.append("NaN ya da sonsuz değer var")
    if y.min() < 0 or y.max() >= SINIF:
        hatalar.append(f"etiket aralığı [{y.min()}, {y.max()}] dışı")
    if len(np.unique(y)) != SINIF:
        hatalar.append("bazı sınıflar hiç yok")
    return hatalar


# ------------------------------------------------------------------ model, eğitim, ölçüt
def model_kur(gizli, katman):
    m, g = [], GIRDI
    for _ in range(katman):
        m += [torch.nn.Linear(g, gizli), torch.nn.ReLU()]
        g = gizli
    return torch.nn.Sequential(*m, torch.nn.Linear(g, SINIF))


def egit(Xe, ye, gizli, katman, epoch, lr, tohum, gunluk=None):
    torch.manual_seed(tohum)
    model = model_kur(gizli, katman)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    X, y = torch.from_numpy(Xe), torch.from_numpy(ye)
    g = torch.Generator().manual_seed(tohum)
    for ep in range(epoch):
        perm = torch.randperm(len(X), generator=g)
        top = 0.0
        for i in range(0, len(X), 128):
            idx = perm[i:i + 128]
            kayip = torch.nn.functional.cross_entropy(model(X[idx]), y[idx])
            opt.zero_grad(); kayip.backward(); opt.step()
            top += kayip.item() * len(idx)
        if gunluk:
            gunluk(ep, top / len(X))
    return model.eval()


def olasilik(model, X):
    with torch.no_grad():
        return torch.softmax(model(torch.from_numpy(X)), dim=1).numpy()


def logit(model, X):
    with torch.no_grad():
        return model(torch.from_numpy(X)).numpy()


def ap(skor, ilgili):
    """Enterpolasyonsuz AP = (1/P) sum_k P@k * rel_k; eşit skorda kararlı sıra."""
    sira = np.argsort(-skor, kind="stable")
    r = ilgili[sira].astype(float)
    p_k = np.cumsum(r) / np.arange(1, len(r) + 1)
    return float((p_k * r).sum() / r.sum())


def map_(P, y):
    return float(np.mean([ap(P[:, c], y == c) for c in range(P.shape[1])]))


def gecikme_us(model, tekrar=300, blok=1):
    """Batch=1 ileri geçiş süresi (mikrosaniye): ısınma, sonra medyan ve p95."""
    x = torch.randn(1, GIRDI)
    with torch.no_grad():
        for _ in range(50):
            model(x)
        t = []
        for _ in range(tekrar):
            a = time.perf_counter_ns()
            model(x)
            t.append((time.perf_counter_ns() - a) / 1e3)
    t = np.array(t)
    return float(np.median(t)), float(np.percentile(t, 95))


def gecikme_blok(model, blok=30, adet=100):
    """Gürültüye dayanıklı kestirici: 100 çağrının ortalaması (zamanlayıcı titremesi sönümlenir),
    30 blok, blok ortalamalarının medyanı (us/çağrı)."""
    x = torch.randn(1, GIRDI)
    with torch.no_grad():
        for _ in range(50):
            model(x)
        o = []
        for _ in range(blok):
            a = time.perf_counter_ns()
            for _ in range(adet):
                model(x)
            o.append((time.perf_counter_ns() - a) / 1e3 / adet)
    return float(np.median(o))


def gecikme_ikili(m_a, m_b, tur=5):
    """İki modeli A B B A düzeninde dönüşümlü ölç (sürüklenme ve ısınma iki tarafa eşit düşer);
    her model için tur*2 blok kestiriminin medyanı."""
    a, b = [], []
    for _ in range(tur):
        a.append(gecikme_blok(m_a)); b.append(gecikme_blok(m_b))
        b.append(gecikme_blok(m_b)); a.append(gecikme_blok(m_a))
    return float(np.median(a)), float(np.median(b))


# ------------------------------------------------------------------ kapı kuralı (saf işlev)
def kapi(map_champ, lat_champ, map_yeni, lat_yeni, tol_map, tol_lat):
    """Geçer ancak ve ancak mAP düşüşü <= tol_map VE gecikme artışı oranı <= tol_lat."""
    d_map = map_yeni - map_champ
    oran = lat_yeni / lat_champ - 1.0
    gecti = (d_map >= -tol_map) and (oran <= tol_lat)
    return gecti, d_map, oran


TOL_MAP, TOL_LAT = 0.01, 0.25  # Bölüm 5'te seçilir ve doğrulanır; CLI aynı değerleri kullanır.
TEST_TOHUM = 2024


def kapi_cli(model_adi, surum, promote):
    """CI'daki adım: aday sürümü champion ile aynı makinede, aynı test kümesinde karşılaştır."""
    c = MlflowClient()
    try:
        champ = c.get_model_version_by_alias(model_adi, "champion")
    except mlflow.exceptions.MlflowException:
        champ = None
    Xt, yt = veri_uret(1000, TEST_TOHUM)
    aday = mlflow.pytorch.load_model(f"models:/{model_adi}/{surum}")
    map_a = map_(olasilik(aday, Xt), yt)
    if champ is None:
        print(f"kapi: champion yok; ilk sürüm {surum} (mAP {map_a:.4f}) kabul edilir")
        gecti = True
    else:
        eski = mlflow.pytorch.load_model(f"models:/{model_adi}@champion")
        map_c = map_(olasilik(eski, Xt), yt)
        lat_c, lat_a = gecikme_ikili(eski, aday)
        gecti, d_map, oran = kapi(map_c, lat_c, map_a, lat_a, TOL_MAP, TOL_LAT)
        print(f"kapi: champion v{champ.version} mAP {map_c:.4f} gecikme {lat_c:.1f} us | aday v{surum} "
              f"mAP {map_a:.4f} gecikme {lat_a:.1f} us | dmAP {d_map:+.4f} dlat {oran:+.3f} -> "
              f"{'GECTI' if gecti else 'KALDI'}")
    c.set_model_version_tag(model_adi, str(surum), "kapi", "gecti" if gecti else "kaldi")
    if gecti and promote:
        c.set_registered_model_alias(model_adi, "champion", str(surum))
        print(f"kapi: champion -> v{surum}")
    return 0 if gecti else 1


if len(sys.argv) > 1 and sys.argv[1] == "kapi":
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("kapi")
    ap_.add_argument("--model", required=True)
    ap_.add_argument("--surum", required=True)
    ap_.add_argument("--promote", action="store_true")
    a = ap_.parse_args()
    sys.exit(kapi_cli(a.model, a.surum, a.promote))


def sil(yol):
    def hata(f, p, e):
        os.chmod(p, stat.S_IWRITE); f(p)
    shutil.rmtree(yol, onerror=hata) if yol.exists() else None


def baslik(s):
    print(f"\n=== {s} ===")


def phi(z):
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def main(sakla):
    sil(DEMO); DEMO.mkdir(parents=True)
    CIKTI.mkdir(exist_ok=True)
    uri = "sqlite:///" + (DEMO / "mlflow.db").as_posix()
    os.environ["MLFLOW_TRACKING_URI"] = uri
    mlflow.set_tracking_uri(uri)
    print(f"python {sys.version.split()[0]}, numpy {np.__version__}, torch {torch.__version__}, "
          f"mlflow {mlflow.__version__}; GPU kullanılmaz, torch iş parçacığı = {torch.get_num_threads()}")

    # ---- 1 elle örnek
    baslik("1  elle örnek: AP, mAP ve kapı kararı")
    pA = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4]); yE = np.array([0, 1, 0, 0, 1, 1])
    P = np.stack([pA, 1 - pA], axis=1)
    apA, apB = ap(P[:, 0], yE == 0), ap(P[:, 1], yE == 1)
    print(f"sınıf A: sıra [0 1 2 3 4 5], rel [1 0 1 1 0 0], P@k = 1, 1/2, 2/3, 3/4 -> AP = (1 + 2/3 + 3/4)/3 = {(1+2/3+3/4)/3:.5f}; kod {apA:.5f}")
    print(f"sınıf B: sıra [5 4 3 2 1 0], rel [1 1 0 0 1 0], P@k = 1, 1, 2/3, 1/2, 3/5 -> AP = (1 + 1 + 3/5)/3 = {(1+1+3/5)/3:.5f}; kod {apB:.5f}")
    print(f"mAP = ({apA:.5f} + {apB:.5f})/2 = {map_(P, yE):.5f}")
    print("kapı (varsayım sayıları): champion mAP 0,9210, gecikme 52,0 us; tol_map 0,01; tol_lat 0,25")
    for ad, mm, ll in [("aday-1", 0.9300, 55.0), ("aday-2", 0.9050, 52.0), ("aday-3", 0.9400, 70.0)]:
        g, d, o = kapi(0.9210, 52.0, mm, ll, 0.01, 0.25)
        print(f"  {ad}: mAP {mm:.4f} gecikme {ll:.1f} -> dmAP {d:+.4f} (eşik -0,0100), dlat {o:+.4f} (eşik +0,2500) -> {'GEÇTİ' if g else 'KALDI'}")

    # CI süre bütçesi (varsayım süreleri): ucuz denetim önce, ilk hatada dur
    t = [2.0, 1.0, 20.0]; pf_ = [0.2, 0.1]
    e = t[0] + (1 - pf_[0]) * t[1] + (1 - pf_[0]) * (1 - pf_[1]) * t[2]
    print(f"CI süresi (varsayım): test 2 dk, duman 1 dk, kapı 20 dk; test/duman hata olasılığı 0,2/0,1")
    print(f"  hepsi koşarsa {sum(t):.1f} dk; ilk hatada duran sıra: 2 + 0,8x1 + 0,8x0,9x20 = {e:.1f} dk; tasarruf {sum(t)-e:.1f} dk (%{100*(sum(t)-e)/sum(t):.0f})")

    # ---- 2 testler
    baslik("2  veri şeması testi, birim testi, duman eğitimi")
    Xe, ye = veri_uret(2000, 1)
    Xt, yt = veri_uret(1000, TEST_TOHUM)
    print("şema (iyi veri)  :", sema_denetle(Xe, ye) or "temiz")
    bozuk = Xe.copy(); bozuk[3, 5] = np.nan
    print("şema (NaN)       :", sema_denetle(bozuk, ye))
    print("şema (float64)   :", sema_denetle(Xe.astype(np.float64), ye))
    print("şema (etiket 7)  :", sema_denetle(Xe, np.where(np.arange(len(ye)) == 0, 7, ye)))
    assert abs(map_(P, yE) - (apA + apB) / 2) < 1e-12
    assert abs(ap(np.array([3., 2., 1.]), np.array([1, 1, 0])) - 1.0) < 1e-12      # mükemmel sıra
    rs = np.random.default_rng(0); sk = rs.random(20000)
    rl = rs.random(20000) < 0.25
    print(f"birim testleri: AP(mükemmel) = 1 geçti; rastgele skor AP = {ap(sk, rl):.4f} (beklenen ~ yaygınlık 0,25)")
    t0 = time.time()
    Xs, ys = veri_uret(256, 5)
    kay = []
    ms = egit(Xs, ys, 16, 2, 2, 1e-3, 0, lambda e, k: kay.append(k))
    print(f"duman eğitimi (256 örnek, 2 epoch): kayıp {kay[0]:.4f} -> {kay[1]:.4f}, sonlu: {all(map(math.isfinite, kay))}, "
          f"azaldı: {kay[1] < kay[0]}, çıktı biçimi {tuple(ms(torch.from_numpy(Xs[:3])).shape)}, {time.time()-t0:.2f} s")

    # ---- 3 izleme
    baslik("3  MLflow izleme: run, parametre, metrik, yapıt, etiket")
    mlflow.set_experiment("tesis-sinifla")
    cfg = dict(gizli=32, katman=2, epoch=10, lr=1e-3, tohum=0)
    with mlflow.start_run(run_name="izleme-ornegi") as run:
        mlflow.log_params(cfg)
        mlflow.set_tags({"veri": "sentetik-v1 (dvc md5 yerine tohum 1)", "aşama": "8"})
        model = egit(Xe, ye, cfg["gizli"], cfg["katman"], cfg["epoch"], cfg["lr"], cfg["tohum"],
                     lambda e, k: mlflow.log_metric("egitim_kaybi", k, step=e))
        mlflow.log_metric("test_mAP", map_(olasilik(model, Xt), yt))
        (DEMO / "cfg.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
        mlflow.log_artifact(str(DEMO / "cfg.yaml"))
        rid = run.info.run_id
    c = MlflowClient()
    r = c.get_run(rid)
    gec = c.get_metric_history(rid, "egitim_kaybi")
    print(f"run durumu: {r.info.status}; parametre sayısı {len(r.data.params)}; etiket (kullanıcı) {sorted(k for k in r.data.tags if not k.startswith('mlflow.'))}")
    print(f"metrik geçmişi: {len(gec)} nokta, adım {gec[0].step}..{gec[-1].step}, kayıp {gec[0].value:.4f} -> {gec[-1].value:.4f}; son metrik test_mAP = {r.data.metrics['test_mAP']:.4f}")
    print(f"yapıtlar: {[f.path for f in c.list_artifacts(rid)]}")
    bul = mlflow.search_runs(filter_string="params.gizli = '32' and metrics.test_mAP > 0.5", output_format="list")
    print(f"search_runs(gizli=32, mAP>0.5): {len(bul)} run")

    # ---- 4 kayıt
    baslik("4  model kaydı: sürümler, imza, takma ad, etiket")
    Xb, yb = veri_uret(6000, 11)     # "veri v2": daha çok örnek
    print("şema (veri v2)   :", sema_denetle(Xb, yb) or "temiz")
    adaylar = {  # ad: (gizli, katman, epoch, lr, tohum, büyük veri mi)
        "v1 temel": (32, 2, 10, 1e-3, 0, False),
        "v2 daha çok veri": (32, 2, 10, 1e-3, 0, True),
        "v3 büyük ve yavaş": (512, 6, 12, 1e-3, 0, True),
        "v4 eksik eğitim": (32, 2, 1, 1e-3, 0, False),
    }
    egitilen = {}
    for ad, (g, k, e, lr, ts, buyuk) in adaylar.items():
        Xa, ya = (Xb, yb) if buyuk else (Xe, ye)
        with mlflow.start_run(run_name=ad):
            mlflow.log_params(dict(gizli=g, katman=k, epoch=e, lr=lr, tohum=ts, n_egitim=len(Xa)))
            m = egit(Xa, ya, g, k, e, lr, ts, lambda ep, kk: mlflow.log_metric("egitim_kaybi", kk, step=ep))
            mA = map_(olasilik(m, Xt), yt); lm, lp = gecikme_us(m)
            mlflow.log_metrics({"test_mAP": mA, "gecikme_p50_us": lm, "gecikme_p95_us": lp})
            imza = infer_signature(Xt[:5], logit(m, Xt[:5]))
            bilgi = mlflow.pytorch.log_model(m, name="model", signature=imza, input_example=Xt[:2],
                                             registered_model_name=MODEL_ADI)
            egitilen[ad] = (m, mA, lm, lp)
        print(f"{ad:18s} mAP {mA:.4f}  gecikme p50 {lm:6.1f} us  p95 {lp:6.1f} us  -> kayıt sürümü {bilgi.registered_model_version}")
    vs = c.search_model_versions(f"name='{MODEL_ADI}'")
    print(f"kayıtlı model '{MODEL_ADI}': sürümler {sorted(int(v.version) for v in vs)}")
    mv = c.get_model_version(MODEL_ADI, "1")
    print(f"v1: kaynak run {mv.run_id[:8]}…, durum {mv.status}, takma adlar {mv.aliases}")
    md = mlflow.models.get_model_info(f"models:/{MODEL_ADI}/1")
    print(f"imza girdi : {md.signature.inputs}")
    print(f"imza çıktı : {md.signature.outputs}")
    c.set_registered_model_alias(MODEL_ADI, "champion", "1")
    for v in (2, 3, 4):
        c.set_registered_model_alias(MODEL_ADI, "challenger", str(v))
    c.set_model_version_tag(MODEL_ADI, "1", "veri_surumu", "sentetik-v1")
    print("takma adlar (champion=1; challenger sırayla 2,3,4 → son atama kalır):")
    print("  champion   ->", c.get_model_version_by_alias(MODEL_ADI, "champion").version)
    print("  challenger ->", c.get_model_version_by_alias(MODEL_ADI, "challenger").version,
          "(bir takma ad tek sürümü gösterir; sürüm başına birden çok takma ad olabilir)")
    # kapı CLI için challenger'ı sürümlerden çıkaralım: v2,v3,v4 değerlendirmesi 6'da

    # ---- 5 gürültü
    baslik("5  gürültü: tohum ve ölçüm tekrarı; eşik seçimi")
    TOH = 20
    maps = np.array([map_(olasilik(egit(Xe, ye, 32, 2, 10, 1e-3, s), Xt), yt) for s in range(100, 100 + TOH)])
    sd = maps.std(ddof=1)
    print(f"v1 yapılandırması, {TOH} tohum: mAP ortalama {maps.mean():.4f}, sd {sd:.4f}, min {maps.min():.4f}, maks {maps.max():.4f}")
    ref = egit(Xe, ye, 32, 2, 10, 1e-3, 0)
    ref_map = map_(olasilik(ref, Xt), yt)
    print(f"referans (tohum 0) mAP {ref_map:.4f}; kapının karşılaştırdığı fark Δ = mAP(tohum s) - mAP(tohum 0)")
    delta = maps - ref_map
    sd_delta = math.sqrt(2) * sd
    print("tol_map | ölçülen yanlış engel (Δ < -tol) | kuram Φ(-tol/(√2 sd))")
    for tol in (0.0, 0.002, 0.005, 0.01, 0.02):
        olc = float((delta < -tol).mean())
        print(f"{tol:7.3f} | {olc:6.2f} ({int((delta < -tol).sum())}/{TOH})              | {phi(-tol / sd_delta):.3f}")
    print(f"gerçek gerileme δ için yakalama olasılığı Φ((δ - tol)/(√2 sd)), tol = {TOL_MAP}:")
    for d_ in (0.005, 0.01, 0.02, 0.04):
        print(f"  δ = {d_:.3f}: {phi((d_ - TOL_MAP) / sd_delta):.3f}")
    # gecikme tekrarı: tek çağrı p95 ile blok kestirici karşılaştırması
    p95 = np.array([gecikme_us(ref, 200)[1] for _ in range(15)])
    blk = np.array([gecikme_blok(ref) for _ in range(15)])
    print(f"aynı model, 15 tekrar, tek çağrı p95: medyan {np.median(p95):.1f} us, aralık [{p95.min():.1f}, {p95.max():.1f}], maks/min - 1 = {p95.max()/p95.min()-1:+.3f}")
    print(f"aynı model, 15 tekrar, blok kestirici: medyan {np.median(blk):.1f} us, aralık [{blk.min():.1f}, {blk.max():.1f}], maks/min - 1 = {blk.max()/blk.min()-1:+.3f}")
    ikili = []
    for _ in range(12):
        a_, b_ = gecikme_ikili(ref, ref)
        ikili.append(b_ / a_ - 1)
    ikili = np.array(ikili)
    print(f"aynı model, ikili dönüşümlü ölçüm, 12 deneme: oran-1 aralığı [{ikili.min():+.3f}, {ikili.max():+.3f}]; tol_lat = {TOL_LAT} bunun üstünde mi: {TOL_LAT > np.abs(ikili).max()}")

    # ---- 6 kapı
    baslik("6  kapı: dört aday, champion güncelleme, CLI çıkış kodu")
    sonuc = []
    ortam = dict(os.environ, MLFLOW_TRACKING_URI=uri, MLFLOW_DISABLE_AGENT_HINT="1", PYTHONUTF8="1")
    for v in (2, 3, 4):
        p = subprocess.run([sys.executable, "-X", "utf8", str(Path(__file__).resolve()), "kapi",
                            "--model", MODEL_ADI, "--surum", str(v), "--promote"],
                           capture_output=True, text=True, env=ortam, encoding="utf-8")
        print(p.stdout.strip()); print(f"  çıkış kodu {p.returncode}")
        sonuc.append((v, p.returncode))
    champ = c.get_model_version_by_alias(MODEL_ADI, "champion").version
    print(f"son durum: champion = v{champ}; etiketler: " +
          ", ".join(f"v{v}: {c.get_model_version(MODEL_ADI, str(v)).tags.get('kapi', '-')}" for v in (1, 2, 3, 4)))
    # tek tuşla geri alma: takma adı eski sürüme
    c.set_registered_model_alias(MODEL_ADI, "champion", "1")
    print("geri alma: champion -> v1 (tek çağrı); şimdi", c.get_model_version_by_alias(MODEL_ADI, "champion").version)
    c.set_registered_model_alias(MODEL_ADI, "champion", str(champ))

    # ---- 7 yükleme
    baslik("7  takma adla yükleme ve imza zorlaması")
    yuk = mlflow.pytorch.load_model(f"models:/{MODEL_ADI}@champion")
    ozdes = np.allclose(olasilik(yuk, Xt[:50]), olasilik(egitilen[[k for k in adaylar if k.startswith(f'v{champ}')][0]][0], Xt[:50]), atol=1e-6)
    print(f"models:/{MODEL_ADI}@champion yüklendi; bellekteki v{champ} ile çıktı aynı: {ozdes}")
    pf = mlflow.pyfunc.load_model(f"models:/{MODEL_ADI}@champion")
    out = pf.predict(Xt[:3])
    sm = torch.softmax(torch.from_numpy(np.asarray(out)), 1).numpy()
    print(f"pyfunc.predict(3x256 float32) -> {np.asarray(out).shape} (ham logit; imza da logit); softmax satır toplamı {sm.sum(axis=1).round(4)}")
    for ad, girdi in [("yanlış sütun sayısı (3x100)", Xt[:3, :100]), ("float64 girdi (3x256)", Xt[:3].astype(np.float64))]:
        try:
            r_ = np.asarray(pf.predict(girdi)); print(f"{ad}: kabul edildi -> {r_.shape}")
        except Exception as e:
            print(f"{ad}: reddedildi -> {type(e).__name__}: {str(e).splitlines()[0][:110]}")

    # ---- 8 YAML
    baslik("8  GitHub Actions YAML yapı denetimi (GitHub'da çalıştırılmadı)")
    yml = yaml.safe_load((KOD / "0029_github_actions.yml").read_text(encoding="utf-8"))
    on = yml.get("on", yml.get(True))
    print(f"tetikleyiciler: {sorted(on)}; pull_request yolları: {on['pull_request'].get('paths')}")
    for ad, j in yml["jobs"].items():
        print(f"iş '{ad}': needs={j.get('needs')}, if={j.get('if')}, adım sayısı {len(j['steps'])}")
        for s in j["steps"]:
            print("   -", s.get("name") or s.get("uses"), "|", (s.get("uses") or s.get("run", "").splitlines()[0])[:70])
    print("izinler:", yml.get("permissions"), "| eşzamanlılık:", yml.get("concurrency"))

    # ---- şekiller
    sekil(ref_map, delta, sd_delta, adaylar, egitilen)
    # ---- temizlik
    if not sakla:
        from mlflow.tracking._model_registry.utils import _get_store as kayit_deposu
        from mlflow.tracking._tracking_service.utils import _get_store as izleme_deposu
        for dep in (izleme_deposu(), kayit_deposu()):
            if hasattr(dep, "engine"):
                dep.engine.dispose()
        sil(DEMO)
        print(f"\ntemizlik: {DEMO.name} silindi: {not DEMO.exists()}")


def sekil(ref_map, delta, sd_delta, adaylar, egitilen):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    tl = np.linspace(0, 0.03, 200)
    ax[0].plot(tl, [phi(-t / sd_delta) for t in tl], label="kuram")
    ax[0].plot(tl, [(delta < -t).mean() for t in tl], drawstyle="steps-post", label="ölçülen (20 tohum)")
    ax[0].set_xlabel("tol_map"); ax[0].set_ylabel("yanlış engel oranı"); ax[0].legend(); ax[0].grid(alpha=.3)
    for ad, (m, mA, lm, lp) in egitilen.items():
        ax[1].scatter(lp, mA); ax[1].annotate(ad.split()[0], (lp, mA), textcoords="offset points", xytext=(5, 4))
    ax[1].set_xscale("log"); ax[1].set_xlabel("p95 gecikme (us, log)"); ax[1].set_ylabel("test mAP"); ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(CIKTI / "0029_kapi.png", dpi=110); plt.close(fig)


if __name__ == "__main__":
    main("--sakla" in sys.argv)
```

İş akışı dosyası (depoda `.github/workflows/model-kapisi.yml` olarak durur):

```
# Ders 0029 — model kalite kapısı iş akışı. Dosya yolu depoda: .github/workflows/model-kapisi.yml
# GitHub'da çalıştırılmadı; yapı denetimi 0029_mlflow_kapi.py Bölüm 8'de (yaml.safe_load).
name: model-kapisi

on:
  pull_request:
    paths: ["egitim/**", "veri_sema/**", "params.yaml", "requirements.txt"]
  push:
    branches: [main]

permissions:
  contents: read        # en az yetki; kayıt sunucusuna erişim sırdan gelir

concurrency:            # aynı dalda eski koşu iptal: kuyruk birikmez
  group: model-kapisi-${{ github.ref }}
  cancel-in-progress: true

env:
  MLFLOW_TRACKING_URI: ${{ secrets.MLFLOW_TRACKING_URI }}
  MODEL_ADI: tesis-sinifla

jobs:
  test:
    runs-on: ubuntu-latest
    timeout-minutes: 15
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
          cache: pip                       # anahtar: requirements dosyalarının özeti
          cache-dependency-path: requirements.txt
      - name: Bağımlılıkları kur
        run: pip install -r requirements.txt
      - name: Birim testi ve veri şeması testi
        run: pytest -q tests/
      - name: Duman eğitimi (256 örnek, 2 epoch, CPU)
        run: python egitim/egit.py --duman

  kapi:
    needs: test                            # test kırmızıysa kapı hiç koşmaz
    runs-on: [self-hosted, gpu]            # gecikme hedef donanımda ölçülür; bulut koşucusunda değil
    timeout-minutes: 45
    steps:
      - uses: actions/checkout@v4
      - name: Aday modeli eğit ve kayda yaz
        run: python egitim/egit.py --kaydet "$MODEL_ADI"
      - name: Kalite kapısı (mAP ve gecikme gerilemesi)
        run: |
          python egitim/kapi.py kapi --model "$MODEL_ADI" --surum "$(cat son_surum.txt)" ${{ github.ref == 'refs/heads/main' && '--promote' || '' }}
      # Motor derleme (TensorRT) burada yok: .engine dosyası GPU mimarisine ve sürümüne bağlıdır;
      # hedef cihazda, champion değişince derlenir.

  yayin-bildirimi:
    needs: kapi
    if: github.ref == 'refs/heads/main'
    runs-on: ubuntu-latest
    steps:
      - name: Champion değişti
        run: echo "champion güncellendi; hedef cihazlar motoru yeniden derlesin"
```

Gerçek çıktı (`asama-8/kod/cikti/0029_cikti.txt`, birebir):

```
python 3.12.10, numpy 2.4.6, torch 2.15.0+cu132, mlflow 3.18.0; GPU kullanılmaz, torch iş parçacığı = 1

=== 1  elle örnek: AP, mAP ve kapı kararı ===
sınıf A: sıra [0 1 2 3 4 5], rel [1 0 1 1 0 0], P@k = 1, 1/2, 2/3, 3/4 -> AP = (1 + 2/3 + 3/4)/3 = 0.80556; kod 0.80556
sınıf B: sıra [5 4 3 2 1 0], rel [1 1 0 0 1 0], P@k = 1, 1, 2/3, 1/2, 3/5 -> AP = (1 + 1 + 3/5)/3 = 0.86667; kod 0.86667
mAP = (0.80556 + 0.86667)/2 = 0.83611
kapı (varsayım sayıları): champion mAP 0,9210, gecikme 52,0 us; tol_map 0,01; tol_lat 0,25
  aday-1: mAP 0.9300 gecikme 55.0 -> dmAP +0.0090 (eşik -0,0100), dlat +0.0577 (eşik +0,2500) -> GEÇTİ
  aday-2: mAP 0.9050 gecikme 52.0 -> dmAP -0.0160 (eşik -0,0100), dlat +0.0000 (eşik +0,2500) -> KALDI
  aday-3: mAP 0.9400 gecikme 70.0 -> dmAP +0.0190 (eşik -0,0100), dlat +0.3462 (eşik +0,2500) -> KALDI
CI süresi (varsayım): test 2 dk, duman 1 dk, kapı 20 dk; test/duman hata olasılığı 0,2/0,1
  hepsi koşarsa 23.0 dk; ilk hatada duran sıra: 2 + 0,8x1 + 0,8x0,9x20 = 17.2 dk; tasarruf 5.8 dk (%25)

=== 2  veri şeması testi, birim testi, duman eğitimi ===
şema (iyi veri)  : temiz
şema (NaN)       : ['NaN ya da sonsuz değer var']
şema (float64)   : ['tür float64, beklenen float32']
şema (etiket 7)  : ['etiket aralığı [0, 7] dışı', 'bazı sınıflar hiç yok']
birim testleri: AP(mükemmel) = 1 geçti; rastgele skor AP = 0.2499 (beklenen ~ yaygınlık 0,25)
duman eğitimi (256 örnek, 2 epoch): kayıp 1.3799 -> 1.3637, sonlu: True, azaldı: True, çıktı biçimi (3, 4), 2.23 s

=== 3  MLflow izleme: run, parametre, metrik, yapıt, etiket ===
run durumu: FINISHED; parametre sayısı 5; etiket (kullanıcı) ['aşama', 'veri']
metrik geçmişi: 10 nokta, adım 0..9, kayıp 1.3648 -> 0.2237; son metrik test_mAP = 0.8681
yapıtlar: ['cfg.yaml']
search_runs(gizli=32, mAP>0.5): 1 run

=== 4  model kaydı: sürümler, imza, takma ad, etiket ===
şema (veri v2)   : temiz
v1 temel           mAP 0.8681  gecikme p50   24.2 us  p95   27.5 us  -> kayıt sürümü 1
v2 daha çok veri   mAP 0.8862  gecikme p50   15.2 us  p95   15.6 us  -> kayıt sürümü 2
v3 büyük ve yavaş  mAP 0.8606  gecikme p50  134.9 us  p95  229.6 us  -> kayıt sürümü 3
v4 eksik eğitim    mAP 0.5339  gecikme p50   22.8 us  p95   28.0 us  -> kayıt sürümü 4
kayıtlı model 'tesis-sinifla': sürümler [1, 2, 3, 4]
v1: kaynak run 481f8324…, durum READY, takma adlar []
imza girdi : [Tensor('float32', (-1, 256))]
imza çıktı : [Tensor('float32', (-1, 4))]
takma adlar (champion=1; challenger sırayla 2,3,4 → son atama kalır):
  champion   -> 1
  challenger -> 4 (bir takma ad tek sürümü gösterir; sürüm başına birden çok takma ad olabilir)

=== 5  gürültü: tohum ve ölçüm tekrarı; eşik seçimi ===
v1 yapılandırması, 20 tohum: mAP ortalama 0.8640, sd 0.0040, min 0.8562, maks 0.8739
referans (tohum 0) mAP 0.8681; kapının karşılaştırdığı fark Δ = mAP(tohum s) - mAP(tohum 0)
tol_map | ölçülen yanlış engel (Δ < -tol) | kuram Φ(-tol/(√2 sd))
  0.000 |   0.95 (19/20)              | 0.500
  0.002 |   0.70 (14/20)              | 0.363
  0.005 |   0.35 (7/20)              | 0.191
  0.010 |   0.05 (1/20)              | 0.040
  0.020 |   0.00 (0/20)              | 0.000
gerçek gerileme δ için yakalama olasılığı Φ((δ - tol)/(√2 sd)), tol = 0.01:
  δ = 0.005: 0.191
  δ = 0.010: 0.500
  δ = 0.020: 0.960
  δ = 0.040: 1.000
aynı model, 15 tekrar, tek çağrı p95: medyan 25.1 us, aralık [23.6, 61.4], maks/min - 1 = +1.601
aynı model, 15 tekrar, blok kestirici: medyan 18.0 us, aralık [15.5, 23.9], maks/min - 1 = +0.543
aynı model, ikili dönüşümlü ölçüm, 12 deneme: oran-1 aralığı [-0.073, +0.043]; tol_lat = 0.25 bunun üstünde mi: True

=== 6  kapı: dört aday, champion güncelleme, CLI çıkış kodu ===
kapi: champion v1 mAP 0.8681 gecikme 57.5 us | aday v2 mAP 0.8862 gecikme 59.6 us | dmAP +0.0181 dlat +0.036 -> GECTI
kapi: champion -> v2
  çıkış kodu 0
kapi: champion v2 mAP 0.8862 gecikme 45.9 us | aday v3 mAP 0.8606 gecikme 172.1 us | dmAP -0.0257 dlat +2.751 -> KALDI
  çıkış kodu 1
kapi: champion v2 mAP 0.8862 gecikme 64.9 us | aday v4 mAP 0.5339 gecikme 66.8 us | dmAP -0.3523 dlat +0.029 -> KALDI
  çıkış kodu 1
son durum: champion = v2; etiketler: v1: -, v2: gecti, v3: kaldi, v4: kaldi
geri alma: champion -> v1 (tek çağrı); şimdi 1

=== 7  takma adla yükleme ve imza zorlaması ===
models:/tesis-sinifla@champion yüklendi; bellekteki v2 ile çıktı aynı: True
pyfunc.predict(3x256 float32) -> (3, 4) (ham logit; imza da logit); softmax satır toplamı [1. 1. 1.]
yanlış sütun sayısı (3x100): reddedildi -> MlflowException: Failed to enforce schema of data '[[ 7.57304728e-01  2.51814628e+00  1.37344730e+00 -5.65414310e-01
float64 girdi (3x256): reddedildi -> MlflowException: Failed to enforce schema of data '[[ 7.57304728e-01  2.51814628e+00  1.37344730e+00 -5.65414310e-01

=== 8  GitHub Actions YAML yapı denetimi (GitHub'da çalıştırılmadı) ===
tetikleyiciler: ['pull_request', 'push']; pull_request yolları: ['egitim/**', 'veri_sema/**', 'params.yaml', 'requirements.txt']
iş 'test': needs=None, if=None, adım sayısı 5
   - actions/checkout@v4 | actions/checkout@v4
   - actions/setup-python@v5 | actions/setup-python@v5
   - Bağımlılıkları kur | pip install -r requirements.txt
   - Birim testi ve veri şeması testi | pytest -q tests/
   - Duman eğitimi (256 örnek, 2 epoch, CPU) | python egitim/egit.py --duman
iş 'kapi': needs=test, if=None, adım sayısı 3
   - actions/checkout@v4 | actions/checkout@v4
   - Aday modeli eğit ve kayda yaz | python egitim/egit.py --kaydet "$MODEL_ADI"
   - Kalite kapısı (mAP ve gecikme gerilemesi) | python egitim/kapi.py kapi --model "$MODEL_ADI" --surum "$(cat son_sur
iş 'yayin-bildirimi': needs=kapi, if=github.ref == 'refs/heads/main', adım sayısı 1
   - Champion değişti | echo "champion güncellendi; hedef cihazlar motoru yeniden derlesin"
izinler: {'contents': 'read'} | eşzamanlılık: {'group': 'model-kapisi-${{ github.ref }}', 'cancel-in-progress': True}

temizlik: 0029_mlflow_demo silindi: True
```

Şekil (kuram ve ölçülen yanlış engel; sürüm başına mAP-gecikme): `asama-8/kod/cikti/0029_kapi.png`.

#### Çıktıyı oku

![Tablo](gorsel/k2-tab-02.png)

Sınırlar. (1) Model ve veri oyuncaktır; mAP değerleri gerçek bir tespit modelinin mAP'i değildir. (2) *σ* 20 tohumdan kestirildi; kestirimin kendisi de belirsizdir (20 örnekle *σ* için yaklaşık %16 bağıl hata). (3) Gecikme CPU'da, tek iş parçacığında ölçüldü; GPU ve hedef cihaz için eşik yeniden ölçülmelidir. Kapı betiği yüklenen pt2 grafiğini ölçer; bu grafik bellekteki eager modelden daha yavaş çıktı (kapı çıktısında yaklaşık 60 µs, süreç içi ölçümde yaklaşık 25 µs): iki sayı karşılaştırılmaz, yalnız aynı yöntemle ölçülen çiftler karşılaştırılır. (4) GitHub Actions dosyası GitHub'da çalıştırılmadı; eylem sürümleri (`checkout@v4`, `setup-python@v5`) belgeden doğrulanmadı. (5) `pytest` dosyaları yazılmadı; testler betikte işlev olarak koşturuldu. (6) Yakalama olasılığı yalnız kuramla hesaplandı. (7) Aday v2'nin geçmesi 20 tohumla değil tek tohumla ölçüldü; bu, kapının kendi sınırıdır.

### Sık yapılan hatalar

**Hata 1: Gecikmeyi tek süreçte, sırayla ve tek çağrıyla ölçmek.** Belirti: aynı mimarideki iki model arasında yüzde otuzlarda "hız farkı" çıkar. Ölçüm: v1 ve v2 aynı yapıdır; süreç içi p50 24,2 µs ve 15,2 µs bulundu. Aynı modelde tek çağrı p95 maks/min − 1 = +1,601. Düzeltme: iki modeli aynı süreçte, aynı makinede, A B B A düzeninde ve blok ortalamasıyla ölç; oranı gürültü tabanıyla karşılaştır.

**Hata 2: mAP eşiğini 0 seçmek.** Belirti: hiçbir değişiklik geçmez, ya da şansa bağlı geçer. Ölçüm: aynı yapılandırmanın 20 tohumu champion karşısında *τ*ₘ = 0 ile 19/20 engellendi. Neden: Δₘ sıfır merkezli gürültüdür. Düzeltme: *τ*ₘ için *σ*'yı ölç, yanlış engel hedefinden (örn. %5) *τ*ₘ ≈ 1,645√2*σ* seç. Bu derste 0,01 ve ölçülen yanlış engel 0,05.

**Hata 3: İmzayı modelin gerçek çıktısından çıkarmamak.** Belirti: sunucu logit bekleyen istemciye olasılık gibi davranır ya da tersi. Neden: bu derste model ham logit döndürür; imza softmax çıktısından çıkarılsaydı biçim (-1, 4) aynı, anlam farklı olurdu. Şema yalnız biçimi ve türü denetler, anlamı denetlemez. Düzeltme: imzayı `model(girdi)`'nın kendisinden çıkar; modele softmax'ı dahil et ya da adını sözleşmeye yaz. Ölçüm: pyfunc çıktısında softmax sonrası satır toplamı 1.

**Hata 4: Takma adı sürüm ya da kuyruk sanmak.** Belirti: "challenger 2, 3, 4'ü gösteriyor" beklenir. Ölçüm: aynı takma ad sırayla 2, 3, 4'e atandı ve sonunda yalnız 4'ü gösterdi. Neden: takma ad tek bir işaretçidir. Düzeltme: aynı anda birden çok adayı izleyeceksen sürüm etiketi kullan (`durum=aday`) ya da adayı ayrı takma adla (`challenger-yolo`) yaz; bu derste denenmedi, MLflow'un tek-değer-bir-takma-ad davranışından çıkarım.

**Hata 5: pt2 modelini aygıtı denetlemeden yüklemek.** Belirti: GPU'lu makinede yükleme "weights on 'cpu' device, it can't be loaded on 'cuda'" hatasıyla düşer; CI koşucusu GPU'suz olunca çalışan kod GPU'lu makinede bozulur. Ölçüm: bu makinede (RTX 5070 Ti) geliştirme sırasında görüldü; `MLFLOW_DEFAULT_PREDICTION_DEVICE=cpu` ile çözüldü. Aynı sırada girdi örneksiz `log_model` ve yüklenen nesnede `eval()` çağrısı da hata verdi. Düzeltme: modeli hedef aygıtta kaydet ya da yükleme aygıtını açıkça ver.

**Hata 6: Motoru CI'da derleyip hedefe taşımak.** Belirti: hedef cihazda motor yüklenmez ya da sessizce yavaştır. Neden: `.engine` GPU mimarisine ve TensorRT sürümüne bağlıdır (Matematik 9). Bu derste motor derlenmedi; gerekçe yapıdan gelir. Düzeltme: CI taşınabilir yapıtı kaydeder; hedef cihaz champion değişince kendi motorunu derler ve gecikmeyi orada ölçer.

**Hata 7: Aynı sabit test kümesine her kapıda bakmak.** Belirti: kapı zamanla test kümesine aşırı uyar; üretimde mAP kapının gösterdiğinden düşüktür. Neden: seçimi her seferinde aynı 1000 örnekte yapmak, *σ* kestirimini ve "birincinin laneti"ni (Matematik 4, madde 6) büyütür. Bu derste ölçülmedi. Düzeltme: kapı test kümesini DVC ile sürümle, belli aralıkla yenile; son karar için hiç dokunulmamış bir küme tut.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Bir sınıf için skora göre sıralı etiketler rel = [1, 0, 1, 0] (*P* = 2). AP kaçtır?

a) 0,5000

b) 0,7500

c) 0,8333

d) 1,0000

**Soru 2.** *σ* = 0,004 (tohumdan gelen mAP sapması) ve *τ*ₘ = 0,01. Gerçekte kötüleşmemiş bir modelin kapıda engellenme olasılığı yaklaşık kaçtır?

a) 0,006 (Φ(−0,01/0,004))

b) 0,04 (Φ(−0,01/(√2·0,004)))

c) 0,16

d) 0,50

**Soru 3.** Model kayıt defterinde sürüm ve takma ad hakkında hangisi doğrudur?

a) Takma ad sürümün kopyasıdır; terfi dosyaları yeniden yazar

b) Bir takma ad aynı anda birden çok sürümü gösterebilir

c) Sürüm içeriği terfiyle değişir; takma ad sabittir

d) Sürüm değişmez; takma ad tek sürüme işaret eden değişken işaretçidir, geri alma da işaretçiyi çevirmektir

**Soru 4.** Champion: mAP 0,900, gecikme 40 µs. Aday: mAP 0,915, gecikme 52 µs. *τ*ₘ = 0,01, *τ*ₗ = 0,25. Karar?

a) KALDI: *r* = 52/40 − 1 = 0,30 > 0,25

b) GEÇTİ: mAP arttı, bu yeter

c) KALDI: mAP farkı 0,015, eşik 0,01'i aşıyor

d) GEÇTİ: *r* = 0,23 ≤ 0,25

**Soru 5.** CI'da üç aşama: test (1 dk, hata olasılığı 0,5), duman (5 dk, 0,2), kapı (30 dk). İlk hatada duran sıranın beklenen süresi?

a) 14,5 dk

b) 15,5 dk

c) 36 dk

d) 6,5 dk

### Kendin yap

1. **Elle türet ve doğrula.** Tek sınıf, skorlar [0,8; 0,6; 0,4; 0,2], rel = [0, 1, 1, 0]. AP'yi elle hesapla; sonra betikteki `ap` işleviyle denetle. Mükemmel sıra için AP kaç olurdu? **Cevap:**  *P* = 2. Pozitifler 2. ve 3. sırada: P@2 = 1/2, P@3 = 2/3. AP = (0,5 + 0,6667)/2 = 0,5833. Mükemmel sırada pozitifler 1. ve 2.: P@1 = P@2 = 1, AP = 1. Kod: `ap(np.array([.8,.6,.4,.2]), np.array([0,1,1,0]))` → 0,58333 (elle hesapla aynı; bu alıştırma için ayrıca çalıştırıldı).
2. **Eşik seç.** Başka bir model için *σ* = 0,003 ölçtün. Yanlış engeli en çok %5 yapan *τ*ₘ kaçtır? Gerçek gerileme *δ* = 0,015 için yakalama olasılığı? **Cevap:**  Φ(−*z*) = 0,05 ⇒ *z* = 1,645. *τ*ₘ = 1,645√2·0,003 = 1,645·0,004243 = 0,00698 ≈ 0,007. Yakalama: Φ((0,015 − 0,00698)/0,004243) = Φ(1,890) = 0,971. Yani *σ* küçülünce hem eşik küçülür hem yakalama artar. (Hesap elle; değerler ayrıca Φ ile denetlendi.)
3. **Gerçek kamera hattı için kapı tasarla.** 200 kameralı tesiste YOLO modeli haftalık yeniden eğitiliyor; hedef cihaz Jetson, bulut koşucusu GPU'suz. İş akışının işlerini, kapıdaki ölçütleri ve motor derlemenin nerede yapılacağını yaz. **Cevap (öneri):**  Öneri; bu makinede denenmedi. `test` işi (bulutta): birim, şema, 256 örnekle duman eğitimi. `egit` işi (GPU'lu koşucuda): DVC'den veri çek, eğit, MLflow'a kaydet. `kapi` işi: tespit mAP'i (IoU eşleştirmesiyle) champion ile aynı sabit, sürümlü doğrulama kümesinde; ek olarak sınıf başına AP en kötü sınıfta gerileme sınırı (ortalama bir sınıfın çöküşünü saklar). Gecikme: Jetson'daki kendi koşucuda (`self-hosted`), motor orada derlenir ve p95 orada ölçülür; eşik, önce aynı modelin 12 tekrarıyla gürültü tabanından ve kare bütçesinden (SLO) seçilir. Terfi yalnız `main` dalında; PR'da kapı kuru koşu. Geri alma: takma adı eski sürüme çevir; cihazlar bir sonraki yoklamada motoru yeniden derler. Bu derste ölçülmeyen: gerçek mAP gürültüsü, Jetson gecikme tabanı.

## Konu 3: Üretimde izleme, veri kayması ve veri merkezli YZ

### Önce hatırla

Ders 0029'dan üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Kalite kapısının mAP eşiğini neden "sıfır" seçmedik?

**Soru 2.** `champion` takma adı sürümden nasıl ayrılır ve bu, gerileme anında neye yarar?

**Soru 3.** Sculley ve diğ. (2015), birim ve uçtan uca testlerin yeterli olmadığını neden söyler?

### Neden gerekli

Ders 0029'un kapısı *eğitimden önce* koşar: yeni sürüm, eski şampiyondan kötü mü? Sevkiyattan sonra üç şey kapının dışında kalır.

- **Dünya değişir, kod değişmez.** Bir kamera lensine toz konur; kış gelir, gece erken başlar; teknisyen kamerayı döndürür. Model dosyası aynıdır, testler yeşildir, doğruluk düşer. Hiçbir hata günlüğü düşmez: model her kareye bir cevap verir.
- **Etiket gelmez.** Üretimde her karenin doğru cevabını kimse yazmaz. "Doğruluk düştü mü?" sorusunun doğrudan cevabı yoktur. Etiketsiz sinyallere (güven, girdi istatistiği, sınıf sayıları) bakmak zorundasın; bu sinyallerin ne zaman yanıldığını da bilmen gerekir.
- **İzleme de ölçüm hatasıdır.** Her alarm bir karardır; her karar iki hata yapar: olmayan kaymayı haber vermek (yanlış alarm) ve olan kaymayı geç görmek (gecikme). Pencere ve eşik bu iki hatanın takasını belirler. Seçimi sezgiyle yaparsan ya nöbetçi her gün yalancı alarmla uyanır ya da kayma haftalarca sürer.

Sculley ve diğ. (2015) "Monitoring and Testing" başlığında ilk sorunun cevabını verir: canlı izleme ve otomatik tepki "uzun vadeli güvenilirlik için kritiktir". Aynı bölümde etiketsiz bir sinyal önerir: tahmin edilen etiketlerin dağılımı ile gözlenen etiketlerin dağılımı çoğu zaman eşit olmalıdır ("Prediction Bias"). Makale bunu kapsamlı bir test saymaz, ama "şaşırtıcı biçimde yararlı bir tanı" der. Bu dersin sınıf-sayısı izlemesi bu fikrin etiketsiz biçimidir.

İkinci yarı veri merkezli YZ'dir (data-centric AI). Kayma alarmı verdiğinde yapılacak iş çoğu zaman modeli değiştirmek değil, *veriyi* düzeltmektir: yeni bölgeden örnek seç, etiketle, hatalı etiketleri bul. Etiket hatasını otomatik bulan yöntem (güvenli öğrenme) ve üretimden etiketlenecek örnek seçen döngü bu dersin ikinci yarısıdır. Eğitim verisinde etiket denetiminin tam hâli Aşama 5, Ders 0039'dadır; burada yöntemi türetir ve ölçeriz. "Veri merkezli YZ" adı MIT'deki DCAI dersinin başlığıyla anılır; bu derste o dersin metni kullanılmadı, yöntem türetilip ölçüldü. Döngü şöyledir: alarm çalar, pencereden örnek seçilir (belirsiz ya da rastgele), insan etiketler, etiketler ince ayara ve doğruluk ölçümüne girer, izleme sürer. Bölüm 10 bu döngünün seçim ve ince ayar adımını ölçer.

### Sezgi

Hastane monitörünü düşün. Nabız, tansiyon, oksijen sürekli akar; ama monitör hastanın iyi olup olmadığını söylemez. Kayıt yalnız *vekil* ölçer. Hekim nabzın değiştiğini görür, sonra laboratuvara kan gönderir (etiket). Aynı sırayla çalışırız: ucuz ve etiketsiz sinyaller sürekli izlenir; pahalı etiket yalnız sinyal alarm verince, ve az sayıda örnek için istenir.

İzleme dört katmanda yapılır. Alttaki katmanlar ucuzdur ve etiket istemez; üstteki katmanlar işe yakındır ama gecikmeli ve etiketlidir.

![Dört izleme katmanı: sistem, veri, model, iş metriği; her katmanda ölçülen sinyaller ve etiket gereksinimi](gorsel/k3-sek-01.png)

*Şekil 1. İzleme katmanları. Katman 1 ve 2 hiç etiket istemez; katman 3 modelin kendi çıktısını okur (etiketsiz); katman 4 ancak etiketle ya da iş sonucuyla ölçülür. Alarm genellikle 2 ve 3'te çalar; 4 alarmın haklı çıkıp çıkmadığını söyler.*

Kayma dediğimiz şey, üretimdeki veri dağılımının eğitimdekinden farklı olmasıdır. Ortak dağılımı iki biçimde yazabiliriz: *p*(*x*, *y*) = *p*(*y* | *x*) *p*(*x*) = *p*(*x* | *y*) *p*(*y*). Hangi çarpanın değiştiğine göre üç tür ayrılır. Her türün izlemede farklı bir izi vardır.

![Üç kayma türü: kovaryat, etiket, kavram; hangi çarpanın değiştiği ve etiketsiz izlemede görünüp görünmediği](gorsel/k3-sek-02.png)

*Şekil 2. Kayma türleri ve izdeki görünürlükleri. Üçüncü sütun dersin Bölüm 5'inde ölçülür: iki sınıfın etiketi değiş tokuş edildiğinde girdi ve güven dağılımı hiç kımıldamaz, doğruluk çöker.*

İkinci fikir *istatistiksel karşılaştırmadır*. "Bugünün dağılımı eğitimdekinden farklı mı?" sorusu, iki örneklemin aynı dağılımdan gelip gelmediği sorusudur. Üç ölçüt kullanırız: tek boyutlu bir özellik için PSI (kutulu fark ölçüsü) ve KS (dağılım işlevleri arasındaki en büyük mesafe); çok boyutlu gömme için MMD (kernel ortalamaları arasındaki mesafe). Hepsi aynı hatayı yapabilir: *hiçbir şey olmayan* iki pencere de bir miktar farklı çıkar. Eşik, bu doğal ayrılığın üstünde kalmalıdır. Üçüncü fikir bu yüzden ölçülmüş bir *boş dağılımdır* (null): kayma olmayan pencerelerin ölçüt değerlerinin dağılımı.

Son fikir tepkidir. Alarm bir karar değil, bir soru açar: "gerçekten gerileme var mı?" Cevap ucuzdan pahalıya sıralanır: (1) etiketsiz uyarlama (BatchNorm istatistiği), (2) sözde etiketle öz-eğitim, (3) küçük bir etiket bütçesiyle yeniden ince ayar, (4) tam yeniden eğitim. Bölüm 10 dördünü aynı veride karşılaştırır.

### Matematik: adım adım

**Gösterim.** *x* girdi (görüntü), *y* etiket, *C* sınıf sayısı. `p_ref` referans (eğitimde görülmemiş, kayma yok) dağılımı, `p_ür` üretim dağılımı. Referans örneklem boyutu *n*, üretim penceresi boyutu *W*. *J* PSI kutu sayısı. *α* anlamlılık düzeyi. Doğal logaritma ln. `p̂_c (x)` modelin sınıf *c* için softmax olasılığı; güven `s(x) = max_c p̂_c (x)`.

#### 1. Kayma türleri: etiket kaymasında sonsöz düzeltmesi

Şekil 2'deki tanımlar tek satırda yazılır. Kovaryat kayması: `p_ür (x) ≠ p_ref (x)`, `p_ür (y | x) = p_ref (y | x)`. Etiket kayması: `p_ür (y) ≠ p_ref (y)`, `p_ür (x | y) = p_ref (x | y)`. Kavram kayması: `p_ür (y | x) ≠ p_ref (y | x)`.

Etiket kaymasında model *bozulmaz*; yalnız öncül (prior) değişir. Bayes ile görülür:

![Türetme kartı: 1. Kayma türleri: etiket kaymasında sonsöz düzeltmesi](gorsel/k3-tur-01.png)

*Türetme kartı: Kayma türleri: etiket kaymasında sonsöz düzeltmesi (adımlar numaralı).*

Sonuç: kalibre bir modelin sonsözü, `p_ür (y)/p_ref (y)` oranıyla çarpılıp yeniden normalize edilirse etiket kayması düzeltilir. Oran bilinmez; üretimde sınıf sayılarından kestirilir. Bu derste düzeltmeyi uygulamadık; yalnız kaymanın *görünür* olduğu yeri ölçtük (Bölüm 5).

#### 2. Vekil metrikler

Etiket yokken modelin kendi çıktısı sinyaldir. Üç tane:

- **Güven dağılımı.** `s(x) = max_c p̂_c (x)`. Alışılmadık girdilerde *s* genelde düşer. "Genelde": bu bir eğilimdir, kuram değil. Aşırı güvenli bir model alışılmadık girdide de yüksek güven verebilir; Bölüm 4 bu sinyalin kayma türüne göre ne kadar güvenilir olduğunu ölçer.
- **Sınıf başına tespit (ya da tahmin) sayısı.** `n̂_c = Σ_i 𝟙[ŷ_i = c]`. Sculley ve diğ.'nin "Prediction Bias" fikrinin etiketsiz biçimi: tahmin dağılımı referansınkinden ayrılıyorsa bir şey değişmiştir.
- **Kutu boyutu dağılımı** (tespit modelleri için). Kamera yakınlaşınca ya da yer değişince nesne boyutu dağılımı kayar. Bu derste sınıflandırma modeli kullandık; kutu boyutu izlemesi aynı ölçütlerle (PSI, KS) tek boyutlu bir özelliğe uygulanır, ölçülmedi. Görüş açısı kaymasının görüntü karşılığını Bölüm 4'te ölçtük.

#### 3. PSI: tanım, türetme ve boş dağılım

![Türetme kartı: 3. PSI: tanım, türetme ve boş dağılım](gorsel/k3-tur-02.png)

*Türetme kartı: PSI: tanım, türetme ve boş dağılım (adımlar numaralı).*

#### 4. Kolmogorov-Smirnov (KS)

![Türetme kartı: 4. Kolmogorov-Smirnov (KS)](gorsel/k3-tur-03.png)

*Türetme kartı: Kolmogorov-Smirnov (KS) (adımlar numaralı).*

#### 5. Gömme uzayında MMD

PSI ve KS tek boyutludur. Görüntünün özgün bilgisi gömme vektöründedir (modelin sondan bir önceki katmanı, burada 64 boyut). Çok boyutlu iki dağılımı karşılaştırmak için çekirdek ortalamalarını kullanırız.

![Türetme kartı: 5. Gömme uzayında MMD](gorsel/k3-tur-04.png)

*Türetme kartı: Gömme uzayında MMD (adımlar numaralı).*

#### 6. Çoklu test

Gömmenin 64 boyutuna ayrı ayrı KS uygulasak her birini *α* düzeyinde sınasak, boş durumda en az bir alarm olasılığı bağımsız boyutlar için 1 − (1 − *α*)ᵏ olur. *k* = 64, *α* = 0,05: 1 − 0,95⁶⁴ = 1 − 0,0375 = 0,9625. Her pencere neredeyse kesin alarm verir. İki düzeltme:

- **Bonferroni:** her teste *α*/*k*. Birleşim sınırı (Boole eşitsizliği) ile aile düzeyi yanlış alarm ≤ *α*. Dezavantaj: güç düşer.
- **Benjamini-Hochberg (BH):** *p* değerlerini sırala *p*₍₁₎ ≤ … ≤ *p*₍ₖ₎; *p*₍ᵢ₎ ≤ *q* *i*/*k* olan en büyük *i*'ye kadar hepsini reddet. Yanlış keşif oranını *q*'da tutar (bağımsız testlerde kanıtlı). Boyutlar korele olduğunda sonuçlar yaklaşıktır; Bölüm 8'de ölçülür.

#### 7. Pencere, eşik ve alarm gecikmesi

![Türetme kartı: 7. Pencere, eşik ve alarm gecikmesi](gorsel/k3-tur-05.png)

*Türetme kartı: Pencere, eşik ve alarm gecikmesi (adımlar numaralı).*

#### 8. Yeniden eğitim ya da uyarlama: ne zaman?

![Türetme kartı: 8. Yeniden eğitim ya da uyarlama: ne zaman?](gorsel/k3-tur-06.png)

*Türetme kartı: Yeniden eğitim ya da uyarlama: ne zaman? (adımlar numaralı).*

#### 9. Güvenli öğrenme (confident learning)

Amaç: eğitim etiketlerinden hangileri yanlış? Elimizde yalnız gürültülü etiket *ỹ* ve modelin *katlar dışı (out-of-fold)* sonsöz tahmini `p̂_c (x)` var; katlar dışı, modelin o örneği eğitimde görmediği anlamına gelir (aksi hâlde model yanlış etiketi ezberler).

![Türetme kartı: 9. Güvenli öğrenme (confident learning)](gorsel/k3-tur-07.png)

*Türetme kartı: Güvenli öğrenme (confident learning) (adımlar numaralı).*

Bölüm 2'de altı örneklik elle örnek, Bölüm 11'de gürültü enjekte edilmiş gerçek veri üzerinde ölçüm vardır. Aday listesi bir *öneridir*: etiketi insan doğrular; otomatik silme yapılmaz.

### Elle örnek: PSI, KS, MMD, güvenli öğrenme, histogram\_quantile

Beş küçük hesap. Her sayı kodun 2. bölümünün çıktısıyla aynıdır.

#### Adım 1: PSI, üç kutu

Referans oranları *e* = [0,5; 0,3; 0,2], üretim oranları *a* = [0,3; 0,3; 0,4].

- Kutu 1: (0,3 − 0,5) ln(0,3/0,5) = (−0,2)(−0,51083) = 0,10217.
- Kutu 2: (0,3 − 0,3) ln 1 = 0.
- Kutu 3: (0,4 − 0,2) ln(0,4/0,2) = 0,2×0,69315 = 0,13863.
- PSI = 0,10217 + 0 + 0,13863 = 0,24080 (yuvarlanmış terimlerle). Kod, yuvarlamasız terimlerle: 0,24079.
- Denetim (Matematik 3, adım 3): KL(*a*‖*e*) = 0,3 ln 0,6 + 0,4 ln 2 = −0,15325 + 0,27726 = 0,12401; KL(*e*‖*a*) = 0,5 ln(5/3) + 0,2 ln 0,5 = 0,25541 − 0,13863 = 0,11678; toplam 0,24079. Aynı.

0,2408 "0,1" ile "0,25" arasında: gelenek buna "dikkat" der. İki kutuda oran değişti (kutu 1 düştü, kutu 3 çıktı).

![Üç kutuda referans ve üretim oranları ve kutu başına PSI katkısı](gorsel/k3-sek-03.png)

*Şekil 3. Elle örnek: oran değişen iki kutu PSI'nin tamamını verir; değişmeyen kutu 0 katar. Terimler işaretçe her zaman ≥ 0'dır, çünkü (*a* − *e*) ile ln(*a*/*e*) aynı işaretlidir.*

#### Adım 2: KS, beşer örnek

*x* = [1,2; 2,1; 3,3; 4,0; 5,6], *y* = [2,5; 3,8; 4,5; 5,0; 6,1]. Birleşik sıra ve dağılım işlevleri:

![Tablo](gorsel/k3-tab-01.png)

- *D* = 0,4. *n*ₑ = 5·5/10 = 2,5, *λ* = √(2,5)×0,4 = 0,63246, *λ*² = 0,4.
- Seri: `2[e^(−0,8) − e^(−3,2) + e^(−7,2) − e^(−12,8)] = 2[0,44933 − 0,04076 + 0,00075 − 0,000003] = 0,81863`. Kod (kendi işlevim, aynı seri): *p* = 0,81862. scipy'nin `method="asymp"` değeri 0,82000'dir (küçük bir sayısal ayrıntı farkı).
- Kesin *p* (küçük örnek, scipy `method="exact"`): 0,87302. Asimptotik seri beş örnekte kesin değerden belirgin küçüktür (0,82 ile 0,87); küçük örneklemde asimptotik *p*'ye güvenilmez. Bu derste *W* ≥ 50 pencerelerde asimptotik formülü (scipy `kstwobign`) kullandık; Bölüm 9'da aynı *p* değerlerini Evidently ve scipy `ks_2samp` ile karşılaştırdık.

#### Adım 3: MMD, ikişer nokta

*u* = [0; 1], *v* = [2; 3], `k(a, b) = e^(−(a−b)^2/2)` (yani *h* = 2).

- İçeriden: `k(0, 1) = e^(−0,5) = 0,60653`; *k*(2, 3) = 0,60653. Her iki grupta *m*(*m* − 1) = 2 sıralı çift var, toplam 2×0,60653, bölü 2 = 0,60653.
- Çapraz: *k*(0, 2) = *e*⁻² = 0,13534; `k(0, 3) = e^(−4,5) = 0,01111`; *k*(1, 2) = 0,60653; *k*(1, 3) = 0,13534. Ortalama = 0,88832/4 = 0,22208.
- `MMD̂^2_u = 0,60653 + 0,60653 − 2×0,22208 = 0,76890` (yuvarlanmış terimlerle). Kod: 0,76891.

#### Adım 4: güvenli öğrenme, altı örnek

Etiket *ỹ* = [0, 0, 0, 1, 1, 1]; modelin katlar dışı *p̂*₁ = [0,1; 0,2; 0,8; 0,9; 0,7; 0,3], *p̂*₀ = 1 − *p̂*₁.

- Eşikler: *t*₀ = etiketi 0 olan örneklerde *p̂*₀ ortalaması = (0,9 + 0,8 + 0,2)/3 = 0,6333; *t*₁ = etiketi 1 olanlarda *p̂*₁: (0,9 + 0,7 + 0,3)/3 = 0,6333.
- Örnek 0 (*ỹ* = 0, *p̂*₀ = 0,9 ≥ *t*₀) → *C*[0][0]. Örnek 1 (0,8) → *C*[0][0]. Örnek 2: `p̂_0 = 0,2 < t_0`, *p̂*₁ = 0,8 ≥ *t*₁ → *C*[0][1]: *aday*.
- Örnek 3 (0,9) → *C*[1][1]. Örnek 4 (0,7 ≥ 0,6333) → *C*[1][1]. Örnek 5: `p̂_1 = 0,3 < t_1`, *p̂*₀ = 0,7 ≥ *t*₀ → *C*[1][0]: *aday*.
- `C = [[2; 1], [1; 2]]`; adaylar örnek 2 ve 5. Kod ve `cleanlab.count.compute_confident_joint` aynı *C*'yi verir.

#### Adım 5: histogram\_quantile

Prometheus histogramı birikimli kova sayılarını tutar: ≤ 1 ms: 40; ≤ 2 ms: 90; ≤ 5 ms: 99; ≤+Inf: 100. %95'lik dilim: rank = 0,95×100 = 95.

- 95'i ilk aşan kova: (2, 5] ms (birikimli 99 ≥ 95). Önceki birikimli 90; kovadaki sayı 99 − 90 = 9.
- Kova içinde sayılar eşit yayılmış varsayılır: *q* = 2 + (5 − 2)×(95 − 90)/9 = 2 + 3×0,5556 = 3,6667 ms. Kod: 3,6667 ms.
- Bu bir *kestirimdir*; gerçek dilim kovanın içinde herhangi bir yerde olabilir. Kova sınırları ne kadar sıksa kestirim o kadar iyi olur. Gerçek ve kestirilen p95 arasındaki fark Bölüm 3'te ölçüldü.

### Kod: kayma enjeksiyonu, ölçütler, alarm zamanı, müdahale, etiket hatası

Dosya: `asama-8/kod/0030_izleme_kayma.py`. Betik CIFAR-10 üzerinde BatchNorm'lu küçük bir CNN eğitir (45000 eğitim; eğitimde görülmeyen 5000 örnek *referans*; test kümesinin iki yarısı *üretim havuzu* A ve B). Kaymayı piksel uzayında enjekte eder (parlaklık, bulanıklık, gece, lens lekesi, görüş açısı) ve on iki bölümde ölçer. Ağ portu açılmaz; Prometheus ölçümleri süreç içinde üretilir, Grafana çalıştırılmaz. Tohum 30. GPU: RTX 5070 Ti (`gpu_calistir.py` ile).

```
python araclar\gpu_calistir.py asama-8\.venv-gpu\Scripts\python.exe -X utf8 asama-8\kod\0030_izleme_kayma.py > asama-8\kod\cikti\0030_cikti.txt
```

Ortam: Python 3.12.10, NumPy 2.4.6, torch 2.15.0+cu132, scipy 1.18.1, scikit-learn 1.9.1, cleanlab 2.9.0, evidently 0.7.23, prometheus-client 0.26.0. Son üçü bu ders için ortama kuruldu. Evidently 0.7.23 pandas 3.1.2 ile içe aktarılırken `infer_dtype_from_object` adını bulamayıp düşüyor; betik, yalnız bu ad yoksa, küçük bir uyum yaması ekler (kayma önayarı bu işlevi kullanmaz). Tek çalıştırma yaklaşık 3,5 dakikadır.

Betiğin yapısı: `Ag` modeli, `egit` ve `ince_ayar` (BatchNorm istatistiği dondurulmuş); kayma işlevleri (`parlaklik`, `bulaniklik`, `gece`, `leke`, `gorus`); ölçütler (`psi_kur`, `ks_kur`, `mmd_test`, `hist_kuantil`); güvenli öğrenme (`esikler`, `guvenli_ortak`); sonra on iki bölüm. Evidently, cleanlab ve Prometheus yalnız kendi bölümlerinde çağrılır; PSI, KS ve MMD kendi işlevlerimizdir (elle örnekle uyuşur).

```
"""Ders 0030 — Üretimde izleme, veri kayması ve veri merkezli YZ.

CIFAR-10 üzerinde BatchNorm'lu küçük bir CNN eğitilir; "üretim" akışı test kümesinden, kayma ise
piksel uzayında enjekte edilerek (parlaklık, bulanıklık, gece, lens lekesi, görüş açısı) üretilir.
Ağ portu açılmaz, MLflow/Grafana sunucusu çalışmaz. GPU: yalnız eğitim ve çıkarım (gpu_calistir.py).

Bölümler (çıktıda numaralı):
  1  referans model (CIFAR-10, BatchNorm'lu CNN)
  2  elle örnekler: PSI, KS, MMD, güvenli öğrenme (confident learning); kodla doğrulama
  3  Prometheus ölçüm türleri: sayaç, gösterge, histogram; histogram_quantile elle
  4  kayma tablosu: doğruluk ve vekil metrikler (PSI, KS, MMD) birlikte
  5  etiket kayması ve kavram kayması: girdi izlemenin kör noktası
  6  pencere boyutu ve eşik: boş (kayma yok) pencerelerde yanlış alarm
  7  alarm zamanı: kayma enjekte et, gecikmeyi ölç
  8  çoklu test: 64 gömme boyutunda yanlış alarm oranı
  9  Evidently ile kayma raporu
  10 müdahale: BatchNorm yeniden hesaplama, sözde etiket, etiketleme bütçesi
  11 cleanlab ile etiket hatası adayları
  12 yeniden eğitim tetiği: alarm ile gerçek gerileme

Çalıştırma:
  python araclar\\gpu_calistir.py asama-8\\.venv-gpu\\Scripts\\python.exe -X utf8 asama-8\\kod\\0030_izleme_kayma.py > asama-8\\kod\\cikti\\0030_cikti.txt
"""
import copy
import math
import os
import pickle
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats

KOD = Path(__file__).resolve().parent
CIKTI = KOD / "cikti"
CIFAR = KOD.parents[1] / "asama-5" / "veri" / "cifar-10-batches-py"
DEV = "cuda"
TOHUM = 30
SINIFLAR = ["ucak", "otomobil", "kus", "kedi", "geyik", "kopek", "kurbaga", "at", "gemi", "kamyon"]
T0 = time.time()
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


def bas(no, baslik):
    print(f"\n=== {no}  {baslik} ===")


# ------------------------------------------------------------------ veri ve model
def cifar_yukle():
    xs, ys = [], []
    for i in range(1, 6):
        with open(CIFAR / f"data_batch_{i}", "rb") as f:
            d = pickle.load(f, encoding="bytes")
        xs.append(d[b"data"])
        ys += d[b"labels"]
    with open(CIFAR / "test_batch", "rb") as f:
        d = pickle.load(f, encoding="bytes")
    x = np.concatenate(xs).reshape(-1, 3, 32, 32)
    xt = d[b"data"].reshape(-1, 3, 32, 32)
    return x, np.array(ys), xt, np.array(d[b"labels"])


def gpu(a):
    return torch.from_numpy(a).to(DEV)


class Ag(nn.Module):
    """BatchNorm'lu küçük CNN. Girdi [0,1] piksel; normalizasyon modelin içinde."""

    def __init__(self):
        super().__init__()

        def blok(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

        self.gov = nn.Sequential(blok(3, 48), blok(48, 48), nn.MaxPool2d(2), blok(48, 96), blok(96, 96),
                                 nn.MaxPool2d(2), blok(96, 192), blok(192, 192), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.gom = nn.Sequential(nn.Linear(192, 64), nn.ReLU())
        self.cik = nn.Linear(64, 10)
        self.register_buffer("ort", torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1))

    def forward(self, x, gom=False):
        z = self.gom(self.gov((x - self.ort) / self.std))
        l = self.cik(z)
        return (l, z) if gom else l


def artir(xb):
    """Ters çevirme (örnek başına) + tek rastgele kaydırma (parti başına)."""
    ters = torch.rand(len(xb), device=xb.device) < 0.5
    xb = torch.where(ters.view(-1, 1, 1, 1), xb.flip(3), xb)
    dy, dx = np.random.randint(-3, 4, 2)
    return torch.roll(xb, shifts=(int(dy), int(dx)), dims=(2, 3))


def egit(x, y, ep, tohum, lr=3e-3, bs=256):
    torch.manual_seed(tohum)
    np.random.seed(tohum)
    m = Ag().to(DEV)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=5e-4)
    n = len(x)
    adim = math.ceil(n / bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=ep * adim)
    for _ in range(ep):
        m.train()
        perm = torch.randperm(n, device=DEV)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                kayip = F.cross_entropy(m(artir(x[idx])), y[idx])
            opt.zero_grad(set_to_none=True)
            kayip.backward()
            opt.step()
            sch.step()
    return m.eval()


def ince_ayar(model, x, y, ep, tohum, lr=1e-4, bs=128):
    """Mevcut modeli, BatchNorm istatistikleri dondurulmuş (eval kipi), küçük adımlarla yeniden eğitir."""
    torch.manual_seed(tohum)
    np.random.seed(tohum)
    m = copy.deepcopy(model)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    for _ in range(ep):
        m.eval()  # BatchNorm çalışan istatistikleri dondurulur (küçük ve yanlı alt kümeyle bozulmasın)
        perm = torch.randperm(len(x), device=DEV)
        for i in range(0, len(x), bs):
            idx = perm[i:i + bs]
            if len(idx) < 2:
                continue
            kayip = F.cross_entropy(m(artir(x[idx])), y[idx])
            opt.zero_grad(set_to_none=True)
            kayip.backward()
            opt.step()
    return m.eval()


@torch.no_grad()
def cikar(model, x, bs=1000):
    model.eval()
    L, Z = [], []
    for i in range(0, len(x), bs):
        l, z = model(x[i:i + bs], True)
        L.append(l.double().cpu())
        Z.append(z.double().cpu())
    return torch.cat(L).numpy(), torch.cat(Z).numpy()


def softmax64(l):
    l = l - l.max(1, keepdims=True)
    e = np.exp(l)
    return e / e.sum(1, keepdims=True)


def dogruluk(model, x, y):
    l, _ = cikar(model, x)
    return float((l.argmax(1) == y.cpu().numpy()).mean())


def bn_yenile(model, x, bs=256):
    """BatchNorm çalışan istatistiklerini hedef veride (etiketsiz) yeniden hesaplar; ağırlıklara dokunmaz."""
    m = copy.deepcopy(model)
    for mod in m.modules():
        if isinstance(mod, nn.BatchNorm2d):
            mod.reset_running_stats()
            mod.momentum = None  # birikimli ortalama
    m.train()
    with torch.no_grad():
        for i in range(0, len(x), bs):
            m(x[i:i + bs])
    return m.eval()


# ------------------------------------------------------------------ kayma enjeksiyonu (piksel uzayı, [0,1])
def parlaklik(x, f):
    return (x * f).clamp(0, 1)


def gauss_cek(sigma):
    r = int(math.ceil(3 * sigma))
    t = torch.arange(-r, r + 1, dtype=torch.float32)
    k = torch.exp(-t ** 2 / (2 * sigma ** 2))
    return (k / k.sum()), r


def bulaniklik(x, sigma):
    if sigma <= 0:
        return x
    k, r = gauss_cek(sigma)
    k = k.to(x.device)
    yatay = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1).repeat(3, 1, 1, 1), groups=3)
    return F.conv2d(F.pad(yatay, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1).repeat(3, 1, 1, 1), groups=3)


def gece(x, tohum=7):
    g = torch.Generator(device=x.device)
    g.manual_seed(tohum)
    gurultu = torch.randn(x.shape, device=x.device, generator=g) * 0.03
    return ((x ** 1.5) * 0.5 + gurultu).clamp(0, 1)


def leke(x):
    """Lens kirlenmesi: (cy,cx) = (20,12) çevresinde Gauss maskeli sis ve bulanıklık."""
    yy, xx = torch.meshgrid(torch.arange(32, device=x.device), torch.arange(32, device=x.device), indexing="ij")
    a = torch.exp(-((yy - 20.0) ** 2 + (xx - 12.0) ** 2) / (2 * 6.0 ** 2)).view(1, 1, 32, 32)
    b = 0.5 * bulaniklik(x, 2.0) + 0.5 * 0.55
    return (1 - 0.8 * a) * x + 0.8 * a * b


def gorus(x, s):
    """Görüş açısı: ortadan s oranında kırp ve 32x32'ye büyüt (kamera yakınlaştı)."""
    c = int(round(32 * s))
    o = (32 - c) // 2
    return F.interpolate(x[:, :, o:o + c, o:o + c], size=32, mode="bilinear", align_corners=False)


KAYMALAR = [
    ("temiz", lambda x: x),
    ("parlaklik 0.8", lambda x: parlaklik(x, 0.8)),
    ("parlaklik 0.6", lambda x: parlaklik(x, 0.6)),
    ("parlaklik 0.4", lambda x: parlaklik(x, 0.4)),
    ("parlaklik 0.2", lambda x: parlaklik(x, 0.2)),
    ("bulaniklik s=0.5", lambda x: bulaniklik(x, 0.5)),
    ("bulaniklik s=1.0", lambda x: bulaniklik(x, 1.0)),
    ("bulaniklik s=1.5", lambda x: bulaniklik(x, 1.5)),
    ("bulaniklik s=2.0", lambda x: bulaniklik(x, 2.0)),
    ("gece", gece),
    ("leke", leke),
    ("gorus 0.85", lambda x: gorus(x, 0.85)),
    ("gorus 0.70", lambda x: gorus(x, 0.70)),
]


def keskinlik(x):
    """log10 Laplace varyansı (gri düzey): bulanıklığın görüntü düzeyi göstergesi."""
    g = x.mean(1, keepdim=True)
    k = torch.tensor([[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]], device=x.device).view(1, 1, 3, 3)
    v = F.conv2d(g, k).flatten(1).var(1)
    return torch.log10(v + 1e-8).double().cpu().numpy()


def ozellik(model, x):
    l, z = cikar(model, x)
    p = softmax64(l)
    return dict(z=z, p=p, conf=p.max(1), tah=p.argmax(1),
                ent=-(p * np.log(p + 1e-12)).sum(1),
                par=x.mean((1, 2, 3)).double().cpu().numpy(), kes=keskinlik(x))


# ------------------------------------------------------------------ ölçütler
def psi_oranlar(e, a, eps=1e-4):
    e = np.clip(np.asarray(e, float), eps, None)
    a = np.clip(np.asarray(a, float), eps, None)
    return float(np.sum((a - e) * np.log(a / e)))


def psi_kur(ref, J=10):
    """Referansın J-nicelik kutularıyla PSI hesaplayan işlev döndürür."""
    kenar = np.unique(np.quantile(ref, np.linspace(0, 1, J + 1)[1:-1]))
    nk = len(kenar) + 1
    e = np.bincount(np.searchsorted(kenar, ref, side="right"), minlength=nk) / len(ref)

    def f(prod):
        a = np.bincount(np.searchsorted(kenar, prod, side="right"), minlength=nk) / len(prod)
        return psi_oranlar(e, a)
    return f


def ks_kur(ref):
    r = np.sort(ref)
    n = len(r)

    def f(x):
        x = np.sort(x)
        m = len(x)
        z = np.concatenate([r, x])
        D = float(np.abs(np.searchsorted(r, z, "right") / n - np.searchsorted(x, z, "right") / m).max())
        ne = n * m / (n + m)
        return D, float(stats.kstwobign.sf(D * math.sqrt(ne)))
    return f


def rbf_K(A, B, h):
    d2 = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None] - 2 * A @ B.T
    return np.exp(-np.maximum(d2, 0) / h)


def mmd2_K(K, m):
    """Yansız MMD^2; K birleşik çekirdek matrisi, ilk m satır X, kalanı Y."""
    n = K.shape[0] - m
    Kxx, Kyy, Kxy = K[:m, :m], K[m:, m:], K[:m, m:]
    return ((Kxx.sum() - np.trace(Kxx)) / (m * (m - 1)) + (Kyy.sum() - np.trace(Kyy)) / (n * (n - 1))
            - 2 * Kxy.mean())


def mmd_test(X, Y, h, perm=200, tohum=0):
    Z = np.concatenate([X, Y])
    K = rbf_K(Z, Z, h)
    m = len(X)
    gozlenen = mmd2_K(K, m)
    rng = np.random.default_rng(tohum)
    say = 0
    for _ in range(perm):
        p = rng.permutation(len(Z))
        say += mmd2_K(K[np.ix_(p, p)], m) >= gozlenen
    return float(gozlenen), (say + 1) / (perm + 1)


def orta_h(Z, tohum=0):
    """Ortanca sezgisi: h = ortanca(||x-y||^2), referans örnek çiftlerinden."""
    d2 = (Z ** 2).sum(1)[:, None] + (Z ** 2).sum(1)[None] - 2 * Z @ Z.T
    iu = np.triu_indices(len(Z), 1)
    return float(np.median(np.maximum(d2[iu], 0)))


# ------------------------------------------------------------------ güvenli öğrenme (elle)
def esikler(y, p):
    return np.array([p[y == j, j].mean() for j in range(p.shape[1])])


def guvenli_ortak(y, p, t):
    """Güvenli ortak dağılım (calibrate=False) ve aday maskesi."""
    C = np.zeros((p.shape[1], p.shape[1]), int)
    aday = np.zeros(len(y), bool)
    for i in range(len(y)):
        uygun = np.where(p[i] >= t)[0]
        if len(uygun) == 0:
            continue
        j = uygun[np.argmax(p[i, uygun])]
        C[y[i], j] += 1
        aday[i] = j != y[i]
    return C, aday


def hist_kuantil(kume, q):
    """Prometheus histogram_quantile: kume = [(le, birikimli sayı), ...], son le = inf. Kova içinde doğrusal."""
    rank = q * kume[-1][1]
    onc_le, onc_c = 0.0, 0.0
    for le, c in kume:
        if c >= rank:
            if math.isinf(le):
                return onc_le
            return onc_le + (le - onc_le) * (rank - onc_c) / (c - onc_c)
        onc_le, onc_c = le, c
    return float("nan")


def kapat(fig, ad):
    fig.tight_layout()
    fig.savefig(CIKTI / ad, dpi=130)
    plt.close(fig)


# ================================================================== 1  model
x_tr_np, y_tr_np, x_te_np, y_te_np = cifar_yukle()
x_all = gpu(x_tr_np).float() / 255
y_all = gpu(y_tr_np).long()
x_te = gpu(x_te_np).float() / 255
y_te = gpu(y_te_np).long()
x_tr, y_tr = x_all[:45000], y_all[:45000]          # eğitim
x_ref, y_ref = x_all[45000:], y_all[45000:]        # referans penceresi: eğitimde görülmeyen 5000
x_A, y_A = x_te[:5000], y_te[:5000]                # üretim havuzu A (akış)
x_B, y_B = x_te[5000:], y_te[5000:]                # havuz B (kalibrasyon ve müdahale)
yA, yB, yR = y_A.cpu().numpy(), y_B.cpu().numpy(), y_ref.cpu().numpy()

bas(1, "referans model: CIFAR-10, BatchNorm'lu CNN (45000 eğitim, 5000 referans, 2x5000 üretim havuzu)")
print(f"python {sys.version.split()[0]}, numpy {np.__version__}, torch {torch.__version__}, "
      f"GPU {torch.cuda.get_device_name(0)}, tohum {TOHUM}")
t = time.time()
model = egit(x_tr, y_tr, ep=12, tohum=TOHUM)
print(f"eğitim 12 epoch, {time.time() - t:.0f} sn")
FR = ozellik(model, x_ref)
FA = {ad: ozellik(model, fn(x_A)) for ad, fn in KAYMALAR}
acc_ref = float((FR["tah"] == yR).mean())
acc_A = {ad: float((FA[ad]["tah"] == yA).mean()) for ad, _ in KAYMALAR}
print(f"doğruluk: referans (5000) {acc_ref:.4f}; havuz A temiz (5000) {acc_A['temiz']:.4f}")
print(f"referans güven: ortalama {FR['conf'].mean():.4f}, ortanca {np.median(FR['conf']):.4f}, "
      f"en küçük {FR['conf'].min():.4f}; tam 1.0 olan: {(FR['conf'] >= 1.0).sum()}")

psi_conf, ks_conf = psi_kur(FR["conf"]), ks_kur(FR["conf"])
psi_par, psi_kes = psi_kur(FR["par"]), psi_kur(FR["kes"])

# ================================================================== 2  elle örnekler
bas(2, "elle örnekler ve kodla doğrulama")
# PSI
e3, a3 = [0.5, 0.3, 0.2], [0.3, 0.3, 0.4]
terim = [(a - e) * math.log(a / e) for e, a in zip(e3, a3)]
kl = lambda p, q: sum(pi * math.log(pi / qi) for pi, qi in zip(p, q))
print("PSI: e = [0.5, 0.3, 0.2], a = [0.3, 0.3, 0.4]")
print("  terimler (a-e)ln(a/e): " + ", ".join(f"{t:.5f}" for t in terim) + f" -> toplam {sum(terim):.5f}; kod {psi_oranlar(e3, a3):.5f}")
print(f"  KL(a||e) + KL(e||a) = {kl(a3, e3):.5f} + {kl(e3, a3):.5f} = {kl(a3, e3) + kl(e3, a3):.5f}")
# KS
xs = np.array([1.2, 2.1, 3.3, 4.0, 5.6])
ys = np.array([2.5, 3.8, 4.5, 5.0, 6.1])
D, p = ks_kur(xs)(ys)
r = stats.ks_2samp(xs, ys, method="asymp")
ex = stats.ks_2samp(xs, ys, method="exact")
lam = math.sqrt(2.5) * D
seri = 2 * sum((-1) ** (k - 1) * math.exp(-2 * k * k * lam * lam) for k in range(1, 101))
print("KS: x = [1.2, 2.1, 3.3, 4.0, 5.6], y = [2.5, 3.8, 4.5, 5.0, 6.1]")
print(f"  D = {D:.4f}; ne = 2.5; lambda = {lam:.5f}; seri 2*sum = {seri:.5f}")
print(f"  kod (asimptotik) D = {r.statistic:.4f}, p = {r.pvalue:.5f}; benim işlev p = {p:.5f}; kesin p = {ex.pvalue:.5f}")
# MMD
X1, Y1 = np.array([[0.0], [1.0]]), np.array([[2.0], [3.0]])
K1 = rbf_K(np.concatenate([X1, Y1]), np.concatenate([X1, Y1]), h=2.0)
print("MMD: x = [0, 1], y = [2, 3], k(a,b) = exp(-(a-b)^2/2)  (h = 2)")
print(f"  k(0,1) = {K1[0, 1]:.5f}; k(2,3) = {K1[2, 3]:.5f}; çapraz: k(0,2) = {K1[0, 2]:.5f}, k(0,3) = {K1[0, 3]:.5f}, "
      f"k(1,2) = {K1[1, 2]:.5f}, k(1,3) = {K1[1, 3]:.5f}")
print(f"  MMD^2_u = {K1[0, 1]:.5f} + {K1[2, 3]:.5f} - 2*{K1[:2, 2:].mean():.5f} = "
      f"{K1[0, 1] + K1[2, 3] - 2 * K1[:2, 2:].mean():.5f}; kod {mmd2_K(K1, 2):.5f}")
# güvenli öğrenme
y6 = np.array([0, 0, 0, 1, 1, 1])
p1 = np.array([0.1, 0.2, 0.8, 0.9, 0.7, 0.3])
P6 = np.stack([1 - p1, p1], 1)
t6 = esikler(y6, P6)
C6, aday6 = guvenli_ortak(y6, P6, t6)
from cleanlab.count import compute_confident_joint  # noqa: E402
Ccl6 = compute_confident_joint(y6, P6, calibrate=False)
print("güvenli öğrenme: y = [0,0,0,1,1,1], p(sınıf 1) = [0.1,0.2,0.8,0.9,0.7,0.3]")
print(f"  eşikler t0 = {t6[0]:.4f}, t1 = {t6[1]:.4f}; güvenli ortak C = {C6.tolist()}; cleanlab = {Ccl6.tolist()}; "
      f"aday örnekler = {np.where(aday6)[0].tolist()}")

# histogram_quantile elle örneği
hk = [(0.001, 40.0), (0.002, 90.0), (0.005, 99.0), (float("inf"), 100.0)]
print("histogram_quantile: kovalar le = 1, 2, 5 ms, +Inf; birikimli sayılar 40, 90, 99, 100")
print(f"  q = 0.95: rank = 95; kova (2, 5] ms; önceki birikimli 90, kova sayısı 9 -> 2 + 3*(95-90)/9 = {2 + 3 * 5 / 9:.4f} ms; "
      f"kod {hist_kuantil(hk, 0.95) * 1000:.4f} ms")

# ================================================================== 3  Prometheus
bas(3, "Prometheus ölçüm türleri (süreç içi, port açılmaz; Grafana çalıştırılmadı)")
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest  # noqa: E402
reg = CollectorRegistry()
c_kare = Counter("kare", "Islenen kare sayisi", ["kamera"], registry=reg)
c_hata = Counter("hata", "Hata sayisi", ["kamera"], registry=reg)
g_bellek = Gauge("gpu_bellek_mb", "GPU bellek (MB)", registry=reg)
g_psi = Gauge("guven_psi", "Guven PSI (son pencere)", registry=reg)
SOVA = [0.0005, 0.001, 0.0015, 0.002, 0.003, 0.005, 0.01, 0.05]
h_gec = Histogram("cikarim_sure_sn", "Cikarim suresi (sn)", buckets=SOVA, registry=reg)
x1 = x_A[:1]
with torch.no_grad():
    for _ in range(50):
        model(x1)
    torch.cuda.synchronize()
    sureler = []
    for _ in range(500):
        t = time.perf_counter()
        model(x1)
        torch.cuda.synchronize()
        d = time.perf_counter() - t
        sureler.append(d)
        h_gec.observe(d)
        c_kare.labels("cam01").inc()
sureler = np.array(sureler)
g_bellek.set(torch.cuda.memory_allocated() / 2 ** 20)
g_psi.set(psi_conf(FA["parlaklik 0.6"]["conf"][:1000]))
met = generate_latest(reg).decode()
for s in met.splitlines():
    if s.startswith(("kare_total{", "gpu_bellek_mb ", "guven_psi ", "cikarim_sure_sn_bucket", "cikarim_sure_sn_count",
                     "cikarim_sure_sn_sum")):
        print("  " + s)
kume = [(float(s.split('le="')[1].split('"')[0].replace("+Inf", "inf")), float(s.split()[-1]))
        for s in met.splitlines() if s.startswith("cikarim_sure_sn_bucket")]
q = hist_kuantil(kume, 0.95)
print(f"  histogram_quantile(0.95) (kovalardan, doğrusal) = {q * 1000:.4f} ms")
print(f"  gerçek p95 (np.percentile, 500 ölçüm): {np.percentile(sureler, 95) * 1000:.4f} ms; "
      f"ortanca {np.median(sureler) * 1000:.4f} ms; en büyük {sureler.max() * 1000:.4f} ms")

# ================================================================== 4  kayma tablosu
bas(4, "kayma türü ve şiddeti: doğruluk (etiketli, yalnız deneyde) ve vekil metrikler (etiketsiz); pencere 1000")
W1 = 1000
h_med = orta_h(FR["z"][:1000])
print(f"MMD: gömme 64 boyut; referans 1000 örnek; h = ortanca ||x-y||^2 = {h_med:.3f}; permütasyon 200")
print(f"{'kayma':18s} {'doğ(5000)':>9s} {'güven':>7s} {'PSIgüv':>7s} {'KSD':>6s} {'PSIpar':>7s} {'PSIkes':>7s} "
      f"{'MMD2':>8s} {'p(MMD)':>7s}")
TAB = {}
for i, (ad, _) in enumerate(KAYMALAR):
    f = FA[ad]
    pg, (D, pk) = psi_conf(f["conf"][:W1]), ks_conf(f["conf"][:W1])
    mm, pm = mmd_test(FR["z"][:1000], f["z"][:W1], h_med, perm=200, tohum=i)
    TAB[ad] = dict(acc=acc_A[ad], psi=pg, D=D, mmd=mm, pm=pm, par=psi_par(f['par'][:W1]), kes=psi_kes(f['kes'][:W1]))
    print(f"{ad:18s} {acc_A[ad]:9.4f} {f['conf'][:W1].mean():7.4f} {pg:7.3f} {D:6.3f} "
          f"{psi_par(f['par'][:W1]):7.3f} {psi_kes(f['kes'][:W1]):7.3f} {mm:8.4f} {pm:7.4f}")
ad_liste = [a for a, _ in KAYMALAR if a != "temiz"]
dus = np.array([acc_A["temiz"] - TAB[a]["acc"] for a in ad_liste])
for ad_ol, anahtar in [("PSI(güven)", "psi"), ("KS D(güven)", "D"), ("MMD^2(gömme)", "mmd")]:
    v = np.array([TAB[a][anahtar] for a in ad_liste])
    rho = stats.spearmanr(v, dus)
    print(f"Spearman(doğruluk düşüşü, {ad_ol}) = {rho.statistic:.3f} (p = {rho.pvalue:.4f}, n = {len(v)} kayma)")

# şekil 1
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
for ad, renk in [("temiz", "#2a7"), ("parlaklik 0.4", "#d70"), ("bulaniklik s=2.0", "#36c")]:
    ax[0].hist(FA[ad]["conf"], bins=np.linspace(0.1, 1.0, 46), alpha=0.55, label=ad, color=renk, density=True)
ax[0].set_xlabel("güven (en büyük softmax)")
ax[0].set_ylabel("yoğunluk")
ax[0].legend(fontsize=8)
ax[0].set_title("Güven dağılımı", fontsize=10)
for a in ad_liste:
    ax[1].scatter(TAB[a]["psi"], acc_A["temiz"] - TAB[a]["acc"], color="#36c", s=18)
    ax[1].annotate(a, (TAB[a]["psi"], acc_A["temiz"] - TAB[a]["acc"]), fontsize=6, xytext=(3, 2), textcoords="offset points")
ax[1].axvline(0.1, color="gray", ls=":")
ax[1].axvline(0.25, color="gray", ls="--")
ax[1].set_xlabel("PSI (güven)")
ax[1].set_ylabel("doğruluk düşüşü")
ax[1].set_title("Vekil metrik ve gerçek düşüş", fontsize=10)
kapat(fig, "0030_kayma_olcutleri.png")

# ================================================================== 5  etiket ve kavram kayması
bas(5, "etiket kayması ve kavram kayması (pencere 1000, havuz A)")
rng = np.random.default_rng(TOHUM)
sinif_idx = [np.where(yA == c)[0] for c in range(10)]
oran = np.full(10, 0.6 / 9)
oran[3] = 0.4
sayi = rng.multinomial(W1, oran)
idx_ls = np.concatenate([rng.choice(sinif_idx[c], sayi[c], replace=True) for c in range(10)])
idx_t = np.random.default_rng(TOHUM + 1).choice(5000, W1, replace=False)
ref_oran = np.bincount(FR["tah"], minlength=10) / len(FR["tah"])


def satir(ad, idx, etiket):
    f = FA["temiz"]
    tah = f["tah"][idx]
    sayim = np.bincount(tah, minlength=10)
    tv = 0.5 * np.abs(sayim / len(idx) - ref_oran).sum()
    ki = stats.chisquare(sayim, ref_oran * len(idx))
    print(f"{ad:30s} doğ {float((tah == etiket).mean()):.4f}  PSIgüv {psi_conf(f['conf'][idx]):.3f}  "
          f"PSIpar {psi_par(f['par'][idx]):.3f}  TV(tahmin sınıfı) {tv:.3f}  ki-kare p {ki.pvalue:.2e}")


satir("temiz pencere", idx_t, yA[idx_t])
satir("etiket kayması (kedi %40)", idx_ls, yA[idx_ls])
yk = yA.copy()
yk[yA == 3], yk[yA == 5] = 5, 3
satir("kavram kayması (kedi<->köpek)", idx_t, yk[idx_t])
print("  kavram kayması aynı girdiler, değişen etiket kuralı: girdi ve çıktı dağılımı temiz pencereyle aynıdır")

# ================================================================== 6  boş pencere: pencere boyutu ve eşik
bas(6, "kayma yokken yanlış alarm: pencere boyutu W; referans n = 5000; 1000 deneme; güven özelliği")
J = 10
print(f"beklenen E[PSI] ~ (J-1)(1/n + 1/W), J = {J} kutu")
print(f"{'W':>5s} {'E[PSI] kuram':>12s} {'ölçülen ort':>11s} {'P(PSI>0.1)':>10s} {'P(PSI>0.25)':>11s} "
      f"{'P(KS p<0.05)':>12s} {'P(KS p<0.01)':>12s} {'q99(PSI)':>9s}")
rng = np.random.default_rng(TOHUM + 2)
NULL_Q99, NULL_ORT = {}, {}
for W in [50, 100, 200, 500, 1000, 2000]:
    pa, pk_ = [], []
    for _ in range(1000):
        w = FA["temiz"]["conf"][rng.choice(5000, W, replace=False)]
        pa.append(psi_conf(w))
        pk_.append(ks_conf(w)[1])
    pa, pk_ = np.array(pa), np.array(pk_)
    # kalibrasyon: havuz B'nin temiz pencereleri (sevkiyat öncesi temiz üretim)
    FB_conf = ozellik(model, x_B)["conf"] if W == 50 else FB_conf
    pb = np.array([psi_conf(FB_conf[rng.choice(5000, W, replace=False)]) for _ in range(1000)])
    NULL_Q99[W] = float(np.quantile(pb, 0.99))
    NULL_ORT[W] = float(pa.mean())
    print(f"{W:5d} {(J - 1) * (1 / 5000 + 1 / W):12.4f} {pa.mean():11.4f} {(pa > 0.1).mean():10.3f} {(pa > 0.25).mean():11.3f} "
          f"{(pk_ < 0.05).mean():12.3f} {(pk_ < 0.01).mean():12.3f} {NULL_Q99[W]:9.4f}")
print("q99(PSI) sütunu: havuz B temiz pencerelerinden (1000 pencere), referans kutuları aynı")

# ================================================================== 7  alarm zamanı
bas(7, "alarm zamanı: 20 temiz pencere, sonra kayma (adım); 200 deneme; kuralları karşılaştır")
SEC = ["parlaklik 0.6", "bulaniklik s=1.0"]
TUR = 20
DENEME = 200
KURAL = ["PSI>0.25", "PSI>q99(W)", "PSI>q99(W), 2 ardışık", "KS p<0.001"]
SONUC = {}
print("gecikme: kayan ilk pencere = 1; kare = pencere sayısı x W (kare/pencere)")
print(f"{'kayma':18s} {'W':>5s} {'kural':24s} {'yanlış alarm P':>14s} {'yakalama P':>10s} {'ort gecikme (pencere)':>21s} {'ort gecikme (kare)':>18s}")
for sec in SEC:
    for W in [50, 100, 200, 500]:
        rng = np.random.default_rng(TOHUM + 3 + W)
        al = {k: [] for k in KURAL}
        for _ in range(DENEME):
            psi_d, ks_d = [], []
            for t_ in range(2 * TUR):
                kaynak = FA["temiz"]["conf"] if t_ < TUR else FA[sec]["conf"]
                w = kaynak[rng.choice(5000, W, replace=False)]
                psi_d.append(psi_conf(w))
                ks_d.append(ks_conf(w)[1])
            psi_d, ks_d = np.array(psi_d), np.array(ks_d)
            a1 = psi_d > 0.25
            a2 = psi_d > NULL_Q99[W]
            a3 = a2 & np.concatenate([[False], a2[:-1]])
            a4 = ks_d < 0.001
            for k, a in zip(KURAL, [a1, a2, a3, a4]):
                fa = bool(a[:TUR].any())
                if a[TUR:].any():
                    gec = int(np.argmax(a[TUR:])) + 1
                else:
                    gec = None
                al[k].append((fa, gec))
        for k in KURAL:
            fa = np.mean([x[0] for x in al[k]])
            gl = [x[1] for x in al[k] if x[1] is not None]
            yak = len(gl) / DENEME
            og = np.mean(gl) if gl else float("nan")
            SONUC[(sec, W, k)] = (fa, yak, og)
            print(f"{sec:18s} {W:5d} {k:24s} {fa:14.3f} {yak:10.3f} {og:21.2f} {og * W:18.1f}")

fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
for a, sec in zip(ax, SEC):
    for k, renk in zip(KURAL, ["#d70", "#36c", "#2a7", "#a3a"]):
        a.plot([50, 100, 200, 500], [SONUC[(sec, W, k)][2] * W for W in [50, 100, 200, 500]], "o-", color=renk, label=k)
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlabel("pencere boyutu W (kare)")
    a.set_title(sec, fontsize=10)
ax[0].set_ylabel("ortalama alarm gecikmesi (kare)")
ax[0].legend(fontsize=7)
kapat(fig, "0030_alarm_gecikme.png")

# ================================================================== 8  çoklu test
bas(8, "çoklu test: 64 gömme boyutunda KS; pencere 500; 300 deneme")
ref_z = FR["z"]
ks_boyut = [ks_kur(ref_z[:, d]) for d in range(64)]


def tum_p(z):
    return np.array([ks_boyut[d](z[:, d])[1] for d in range(64)])


def bh_red(p, q=0.05):
    s = np.sort(p)
    k = np.arange(1, len(p) + 1)
    ok = np.where(s <= q * k / len(p))[0]
    return len(ok) > 0


rng = np.random.default_rng(TOHUM + 4)
print(f"kuram (bağımsız): 1-(1-0.05)^64 = {1 - 0.95 ** 64:.4f}; Bonferroni 0.05/64 = {0.05 / 64:.6f} -> 1-(1-0.05/64)^64 = {1 - (1 - 0.05 / 64) ** 64:.4f}")
print(f"{'durum':18s} {'en az 1 boyut p<0.05':>20s} {'Bonferroni':>10s} {'Benjamini-Hochberg':>18s} {'ort. alarm boyut sayısı (0.05)':>30s}")
for ad in ["temiz", "parlaklik 0.8", "parlaklik 0.6", "bulaniklik s=1.0"]:
    r1 = r2 = r3 = 0
    ort_b = []
    for _ in range(300):
        pz = tum_p(FA[ad]["z"][rng.choice(5000, 500, replace=False)])
        r1 += bool((pz < 0.05).any())
        r2 += bool((pz < 0.05 / 64).any())
        r3 += bh_red(pz)
        ort_b.append((pz < 0.05).sum())
    print(f"{ad:18s} {r1 / 300:20.3f} {r2 / 300:10.3f} {r3 / 300:18.3f} {np.mean(ort_b):30.1f}")

# ================================================================== 9  Evidently
bas(9, "Evidently ile kayma raporu (pencere 1000, referans 1000)")
import pandas.core.dtypes.common as _c  # noqa: E402
if not hasattr(_c, "infer_dtype_from_object"):
    # Uyum yaması: Evidently 0.7.23 import'u pandas 3.1.2'de bu adı arar; veri kayması önayarı kullanmaz.
    _c.infer_dtype_from_object = lambda d: np.dtype(d).type
import evidently  # noqa: E402
from evidently import Dataset, Report  # noqa: E402
from evidently.presets import DataDriftPreset  # noqa: E402
print(f"evidently {evidently.__version__}, pandas {pd.__version__} (uyum yaması: infer_dtype_from_object)")
SUT = ["par", "kes", "conf", "ent"]


def df(f, n=1000, bas_=0):
    return pd.DataFrame({k: f[k][bas_:bas_ + n] for k in SUT})


df_ref = df(FR)
for ad in ["temiz", "parlaklik 0.6", "bulaniklik s=1.0"]:
    prod = df(FA[ad])
    rap = Report([DataDriftPreset()]).run(Dataset.from_pandas(prod), Dataset.from_pandas(df_ref))
    d = rap.dict()
    sayim = [m for m in d["metrics"] if m["metric_name"].startswith("DriftedColumnsCount")][0]["value"]
    satirlar = []
    for m in d["metrics"]:
        if m["metric_name"].startswith("ValueDrift"):
            kol = m["config"]["column"]
            ben = stats.ks_2samp(df_ref[kol], prod[kol]).pvalue
            satirlar.append(f"{kol}: p {m['value']:.2e} (scipy {ben:.2e}, {m['config']['method']})")
    print(f"{ad:18s} kayan sütun {sayim['count']:.0f}/4 (pay {sayim['share']:.2f}); " + "; ".join(satirlar))

# ================================================================== 10  müdahale
bas(10, "müdahale: hedef = 'gece' kayması; havuz B: 2500 uyarlama (etiketsiz), 2500 sınama")
xt_ad, xt_te = gece(x_B[:2500]), gece(x_B[2500:])
yt_ad, yt_te = y_B[:2500], y_B[2500:]
temiz_te = x_B[2500:]
a_kaynak = dogruluk(model, xt_te, yt_te)
print(f"{'yöntem':46s} {'hedef doğruluk':>14s} {'temiz doğruluk':>14s}")
print(f"{'a) kaynak model (uyarlama yok)':46s} {a_kaynak:14.4f} {dogruluk(model, temiz_te, yt_te):14.4f}")
m_bn = bn_yenile(model, xt_ad)
a_bn = dogruluk(m_bn, xt_te, yt_te)
print(f"{'b) BatchNorm istatistiği hedefte yeniden':46s} {a_bn:14.4f} {dogruluk(m_bn, temiz_te, yt_te):14.4f}")
lg, _ = cikar(m_bn, xt_ad)
pb_ = softmax64(lg)
conf_b, tah_b = pb_.max(1), pb_.argmax(1)
sec_ = conf_b >= 0.9
sozde_dog = float((tah_b[sec_] == yt_ad.cpu().numpy()[sec_]).mean())
print(f"   sözde etiket: güven>=0.9 olan {sec_.sum()}/2500 örnek; bu örneklerde sözde etiket doğruluğu {sozde_dog:.4f} (ölçüm için gerçek etiket)")
idx_s = torch.from_numpy(np.where(sec_)[0]).to(DEV)
m_so = ince_ayar(m_bn, xt_ad[idx_s], torch.from_numpy(tah_b[sec_]).to(DEV), ep=3, tohum=TOHUM)
print(f"{'c) b + sözde etiketle öz-eğitim (3 epoch)':46s} {dogruluk(m_so, xt_te, yt_te):14.4f} {dogruluk(m_so, temiz_te, yt_te):14.4f}")
# etiketleme bütçesi: 250 örnek
lg_a, _ = cikar(model, xt_ad)
pa_ = softmax64(lg_a)
sirali = np.sort(pa_, 1)
marj = sirali[:, -1] - sirali[:, -2]
BUT = 250
sec_marj = np.argsort(marj)[:BUT]
sec_rast = np.random.default_rng(TOHUM + 5).choice(2500, BUT, replace=False)
for ad, ix in [("d) b + 250 etiket, en küçük marj (belirsiz)", sec_marj), ("e) b + 250 etiket, rastgele", sec_rast)]:
    ixt = torch.from_numpy(ix).to(DEV)
    m_e = ince_ayar(m_bn, xt_ad[ixt], yt_ad[ixt], ep=10, tohum=TOHUM)
    print(f"{ad:46s} {dogruluk(m_e, xt_te, yt_te):14.4f} {dogruluk(m_e, temiz_te, yt_te):14.4f}")
yt_np = yt_ad.cpu().numpy()
print(f"   seçilen 250 örnekte kaynak model doğruluğu: marj seçimi {float((pa_.argmax(1)[sec_marj] == yt_np[sec_marj]).mean()):.3f}, "
      f"rastgele {float((pa_.argmax(1)[sec_rast] == yt_np[sec_rast]).mean()):.3f}")
m_or = ince_ayar(m_bn, xt_ad, yt_ad, ep=5, tohum=TOHUM)
print(f"{'f) b + 2500 etiket (üst sınır)':46s} {dogruluk(m_or, xt_te, yt_te):14.4f} {dogruluk(m_or, temiz_te, yt_te):14.4f}")
print("   sınama kümesi 2500: standart hata ~ 0.008-0.010; 0.02'den küçük farklar tek çalıştırmada kanıt sayılmaz")

# ================================================================== 11  cleanlab
bas(11, "cleanlab: etiket hatası adayları (eğitim alt kümesi 20000, yüzde 8 etiket gürültüsü, 4 katlı çapraz doğrulama, katta 15 epoch)")
from cleanlab.filter import find_label_issues  # noqa: E402
from cleanlab.rank import get_label_quality_scores  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402
import cleanlab  # noqa: E402
NS = 20000
xs_, ys_clean = x_tr[:NS], y_tr[:NS].cpu().numpy()
rng = np.random.default_rng(TOHUM + 6)
bozuk = rng.choice(NS, int(0.08 * NS), replace=False)
ys_noisy = ys_clean.copy()
ys_noisy[bozuk] = (ys_clean[bozuk] + rng.integers(1, 10, len(bozuk))) % 10
gercek_bozuk = np.zeros(NS, bool)
gercek_bozuk[bozuk] = True
print(f"cleanlab {cleanlab.__version__}; bozulan etiket {gercek_bozuk.sum()} / {NS}")
oof = np.zeros((NS, 10))
for k, (tr_i, va_i) in enumerate(StratifiedKFold(4, shuffle=True, random_state=TOHUM).split(np.zeros(NS), ys_noisy)):
    mk = egit(xs_[torch.from_numpy(tr_i).to(DEV)], torch.from_numpy(ys_noisy[tr_i]).to(DEV), ep=15, tohum=TOHUM + k)
    lg, _ = cikar(mk, xs_[torch.from_numpy(va_i).to(DEV)])
    oof[va_i] = softmax64(lg)
print(f"katlar dışı (out-of-fold) doğruluk: gürültülü etikete göre {float((oof.argmax(1) == ys_noisy).mean()):.4f}; "
      f"temiz etikete göre {float((oof.argmax(1) == ys_clean).mean()):.4f}")
t_ = esikler(ys_noisy, oof)
C_ben, aday_ben = guvenli_ortak(ys_noisy, oof, t_)
C_cl = compute_confident_joint(ys_noisy, oof, calibrate=False)
aday_cl = find_label_issues(ys_noisy, oof, filter_by="confident_learning")
print(f"benim güvenli ortak == cleanlab (calibrate=False): {bool((C_ben == C_cl).all())}; köşegen dışı toplam {int(C_ben.sum() - np.trace(C_ben))}")
print(f"aday sayısı: benim {int(aday_ben.sum())}, cleanlab confident_learning {int(aday_cl.sum())}; kesişim {int((aday_ben & aday_cl).sum())}")


def kh(ad, aday):
    tp = int((aday & gercek_bozuk).sum())
    print(f"  {ad:34s} aday {int(aday.sum()):5d}  kesinlik {tp / max(aday.sum(), 1):.3f}  anma {tp / gercek_bozuk.sum():.3f}")


kh("benim güvenli öğrenme", aday_ben)
kh("cleanlab confident_learning", aday_cl)
kh("argmax != etiket (taban çizgisi)", oof.argmax(1) != ys_noisy)
skor = get_label_quality_scores(ys_noisy, oof)
K = int(gercek_bozuk.sum())
en_kotu = np.zeros(NS, bool)
en_kotu[np.argsort(skor)[:K]] = True
kh(f"cleanlab kalite skoru, en kötü {K}", en_kotu)
# temizleme etkisi
bir = lambda ix: (xs_[torch.from_numpy(ix).to(DEV)], torch.from_numpy(ys_noisy[ix]).to(DEV))
tum = np.arange(NS)
sonuc = {}
for ad, ix, yy in [("gürültülü 20000", tum, ys_noisy),
                   ("cleanlab adayları atıldı", np.where(~aday_cl)[0], ys_noisy),
                   (f"en kötü {K} skor atıldı", np.where(~en_kotu)[0], ys_noisy),
                   ("temiz etiket (üst sınır)", tum, ys_clean)]:
    mm = egit(xs_[torch.from_numpy(ix).to(DEV)], torch.from_numpy(yy[ix]).to(DEV), ep=12, tohum=TOHUM + 10)
    sonuc[ad] = dogruluk(mm, x_ref, y_ref)
    print(f"  eğitim: {ad:26s} ({len(ix):5d} örnek) -> referans doğruluğu {sonuc[ad]:.4f}")

# ================================================================== 12  yeniden eğitim tetiği
bas(12, "alarm ile gerçek gerileme (doğruluk düşüşü >= 0.03); 12 kayma, pencere 1000")
dusus = {a: acc_A["temiz"] - acc_A[a] for a in ad_liste}
gerile = {a: dusus[a] >= 0.03 for a in ad_liste}
KURALLAR = [("A: PSI(güven) > 0.25", lambda a: TAB[a]["psi"] > 0.25),
            ("B: PSI(parlaklık) > 0.25", lambda a: TAB[a]["par"] > 0.25),
            ("C: A veya B", lambda a: TAB[a]["psi"] > 0.25 or TAB[a]["par"] > 0.25),
            ("D: MMD permütasyon p < 0.01", lambda a: TAB[a]["pm"] < 0.01)]
print(f"gerçek gerileme (düşüş >= 0.03) olan kayma: {sum(gerile.values())}/{len(ad_liste)}")
print(f"{'kural':32s} {'alarm+gerileme':>14s} {'alarm, gerileme yok':>19s} {'alarm yok, gerileme':>19s} {'ikisi de yok':>12s}")
for ad_k, kf in KURALLAR:
    al = {a: bool(kf(a)) for a in ad_liste}
    tp = sum(al[a] and gerile[a] for a in ad_liste)
    fp = sum(al[a] and not gerile[a] for a in ad_liste)
    fn = sum((not al[a]) and gerile[a] for a in ad_liste)
    tn = sum((not al[a]) and (not gerile[a]) for a in ad_liste)
    print(f"{ad_k:32s} {tp:14d} {fp:19d} {fn:19d} {tn:12d}")
    for a in ad_liste:
        if al[a] != gerile[a]:
            print(f"    uyumsuz: {a:18s} PSIgüv {TAB[a]['psi']:.3f}  PSIpar {TAB[a]['par']:.3f}  MMD p {TAB[a]['pm']:.4f}  doğruluk düşüşü {dusus[a]:+.4f}")

print(f"\ntoplam süre {time.time() - T0:.0f} sn")
```

Gerçek çıktı (`asama-8/kod/cikti/0030_cikti.txt`, birebir):

```

=== 1  referans model: CIFAR-10, BatchNorm'lu CNN (45000 eğitim, 5000 referans, 2x5000 üretim havuzu) ===
python 3.12.10, numpy 2.4.6, torch 2.15.0+cu132, GPU NVIDIA GeForce RTX 5070 Ti, tohum 30
eğitim 12 epoch, 22 sn
doğruluk: referans (5000) 0.8844; havuz A temiz (5000) 0.8788
referans güven: ortalama 0.9039, ortanca 0.9907, en küçük 0.2433; tam 1.0 olan: 0

=== 2  elle örnekler ve kodla doğrulama ===
PSI: e = [0.5, 0.3, 0.2], a = [0.3, 0.3, 0.4]
  terimler (a-e)ln(a/e): 0.10217, 0.00000, 0.13863 -> toplam 0.24079; kod 0.24079
  KL(a||e) + KL(e||a) = 0.12401 + 0.11678 = 0.24079
KS: x = [1.2, 2.1, 3.3, 4.0, 5.6], y = [2.5, 3.8, 4.5, 5.0, 6.1]
  D = 0.4000; ne = 2.5; lambda = 0.63246; seri 2*sum = 0.81862
  kod (asimptotik) D = 0.4000, p = 0.82000; benim işlev p = 0.81862; kesin p = 0.87302
MMD: x = [0, 1], y = [2, 3], k(a,b) = exp(-(a-b)^2/2)  (h = 2)
  k(0,1) = 0.60653; k(2,3) = 0.60653; çapraz: k(0,2) = 0.13534, k(0,3) = 0.01111, k(1,2) = 0.60653, k(1,3) = 0.13534
  MMD^2_u = 0.60653 + 0.60653 - 2*0.22208 = 0.76891; kod 0.76891
güvenli öğrenme: y = [0,0,0,1,1,1], p(sınıf 1) = [0.1,0.2,0.8,0.9,0.7,0.3]
  eşikler t0 = 0.6333, t1 = 0.6333; güvenli ortak C = [[2, 1], [1, 2]]; cleanlab = [[2, 1], [1, 2]]; aday örnekler = [2, 5]
histogram_quantile: kovalar le = 1, 2, 5 ms, +Inf; birikimli sayılar 40, 90, 99, 100
  q = 0.95: rank = 95; kova (2, 5] ms; önceki birikimli 90, kova sayısı 9 -> 2 + 3*(95-90)/9 = 3.6667 ms; kod 3.6667 ms

=== 3  Prometheus ölçüm türleri (süreç içi, port açılmaz; Grafana çalıştırılmadı) ===
  kare_total{kamera="cam01"} 500.0
  gpu_bellek_mb 708.68896484375
  guven_psi 0.13658601065339987
  cikarim_sure_sn_bucket{le="0.0005"} 0.0
  cikarim_sure_sn_bucket{le="0.001"} 208.0
  cikarim_sure_sn_bucket{le="0.0015"} 400.0
  cikarim_sure_sn_bucket{le="0.002"} 468.0
  cikarim_sure_sn_bucket{le="0.003"} 498.0
  cikarim_sure_sn_bucket{le="0.005"} 499.0
  cikarim_sure_sn_bucket{le="0.01"} 500.0
  cikarim_sure_sn_bucket{le="0.05"} 500.0
  cikarim_sure_sn_bucket{le="+Inf"} 500.0
  cikarim_sure_sn_count 500.0
  cikarim_sure_sn_sum 0.6016755999735324
  histogram_quantile(0.95) (kovalardan, doğrusal) = 2.2333 ms
  gerçek p95 (np.percentile, 500 ölçüm): 2.0615 ms; ortanca 1.0679 ms; en büyük 5.0928 ms

=== 4  kayma türü ve şiddeti: doğruluk (etiketli, yalnız deneyde) ve vekil metrikler (etiketsiz); pencere 1000 ===
MMD: gömme 64 boyut; referans 1000 örnek; h = ortanca ||x-y||^2 = 277.382; permütasyon 200
kayma              doğ(5000)   güven  PSIgüv    KSD  PSIpar  PSIkes     MMD2  p(MMD)
temiz                 0.8788  0.8949   0.014  0.042   0.011   0.012   0.0000  0.4726
parlaklik 0.8         0.8748  0.8872   0.022  0.071   0.655   0.585   0.0009  0.0597
parlaklik 0.6         0.8540  0.8623   0.137  0.161   3.722   3.044   0.0087  0.0050
parlaklik 0.4         0.7500  0.7846   0.753  0.345   7.480   6.986   0.0541  0.0050
parlaklik 0.2         0.2330  0.6626   3.778  0.622   8.283   8.283   0.2540  0.0050
bulaniklik s=0.5      0.8482  0.8651   0.104  0.137   0.012   1.927   0.0065  0.0050
bulaniklik s=1.0      0.3606  0.6712   2.746  0.570   0.011   8.283   0.1817  0.0050
bulaniklik s=1.5      0.2286  0.5989   4.047  0.672   0.010   8.283   0.2558  0.0050
bulaniklik s=2.0      0.1956  0.5578   5.047  0.725   0.013   8.283   0.2819  0.0050
gece                  0.4982  0.6944   1.651  0.485   6.541   3.460   0.1633  0.0050
leke                  0.8466  0.8594   0.177  0.161   0.022   0.506   0.0115  0.0050
gorus 0.85            0.7552  0.7917   0.590  0.302   0.007   3.838   0.0381  0.0050
gorus 0.70            0.5568  0.7143   1.709  0.490   0.014   6.181   0.0961  0.0050
Spearman(doğruluk düşüşü, PSI(güven)) = 0.986 (p = 0.0000, n = 12 kayma)
Spearman(doğruluk düşüşü, KS D(güven)) = 0.972 (p = 0.0000, n = 12 kayma)
Spearman(doğruluk düşüşü, MMD^2(gömme)) = 0.993 (p = 0.0000, n = 12 kayma)

=== 5  etiket kayması ve kavram kayması (pencere 1000, havuz A) ===
temiz pencere                  doğ 0.8720  PSIgüv 0.007  PSIpar 0.013  TV(tahmin sınıfı) 0.040  ki-kare p 1.62e-01
etiket kayması (kedi %40)      doğ 0.8430  PSIgüv 0.078  PSIpar 0.019  TV(tahmin sınıfı) 0.204  ki-kare p 2.67e-100
kavram kayması (kedi<->köpek)  doğ 0.7410  PSIgüv 0.007  PSIpar 0.013  TV(tahmin sınıfı) 0.040  ki-kare p 1.62e-01
  kavram kayması aynı girdiler, değişen etiket kuralı: girdi ve çıktı dağılımı temiz pencereyle aynıdır

=== 6  kayma yokken yanlış alarm: pencere boyutu W; referans n = 5000; 1000 deneme; güven özelliği ===
beklenen E[PSI] ~ (J-1)(1/n + 1/W), J = 10 kutu
    W E[PSI] kuram ölçülen ort P(PSI>0.1) P(PSI>0.25) P(KS p<0.05) P(KS p<0.01)  q99(PSI)
   50       0.1818      0.2174      0.868       0.272        0.043        0.008    0.9150
  100       0.0918      0.0969      0.423       0.007        0.058        0.010    0.2711
  200       0.0468      0.0458      0.027       0.000        0.065        0.008    0.1405
  500       0.0198      0.0179      0.000       0.000        0.069        0.012    0.0533
 1000       0.0108      0.0089      0.000       0.000        0.068        0.013    0.0313
 2000       0.0063      0.0046      0.000       0.000        0.056        0.006    0.0175
q99(PSI) sütunu: havuz B temiz pencerelerinden (1000 pencere), referans kutuları aynı

=== 7  alarm zamanı: 20 temiz pencere, sonra kayma (adım); 200 deneme; kuralları karşılaştır ===
gecikme: kayan ilk pencere = 1; kare = pencere sayısı x W (kare/pencere)
kayma                  W kural                    yanlış alarm P yakalama P ort gecikme (pencere) ort gecikme (kare)
parlaklik 0.6         50 PSI>0.25                          1.000      1.000                  1.75               87.8
parlaklik 0.6         50 PSI>q99(W)                        0.210      0.780                  8.28              413.8
parlaklik 0.6         50 PSI>q99(W), 2 ardışık             0.005      0.105                 10.48              523.8
parlaklik 0.6         50 KS p<0.001                        0.015      0.605                  8.83              441.7
parlaklik 0.6        100 PSI>0.25                          0.140      0.995                  4.76              476.4
parlaklik 0.6        100 PSI>q99(W)                        0.075      0.975                  5.99              599.0
parlaklik 0.6        100 PSI>q99(W), 2 ardışık             0.000      0.340                  9.60              960.3
parlaklik 0.6        100 KS p<0.001                        0.020      0.985                  4.97              497.5
parlaklik 0.6        200 PSI>0.25                          0.000      0.330                  7.85             1569.7
parlaklik 0.6        200 PSI>q99(W)                        0.045      1.000                  2.35              471.0
parlaklik 0.6        200 PSI>q99(W), 2 ardışık             0.000      0.940                  7.11             1422.3
parlaklik 0.6        200 KS p<0.001                        0.015      1.000                  1.44              288.0
parlaklik 0.6        500 PSI>0.25                          0.000      0.005                  3.00             1500.0
parlaklik 0.6        500 PSI>q99(W)                        0.075      1.000                  1.01              505.0
parlaklik 0.6        500 PSI>q99(W), 2 ardışık             0.000      1.000                  2.04             1017.5
parlaklik 0.6        500 KS p<0.001                        0.035      1.000                  1.00              502.5
bulaniklik s=1.0      50 PSI>0.25                          1.000      1.000                  1.00               50.0
bulaniklik s=1.0      50 PSI>q99(W)                        0.210      1.000                  1.00               50.0
bulaniklik s=1.0      50 PSI>q99(W), 2 ardışık             0.005      1.000                  2.00              100.0
bulaniklik s=1.0      50 KS p<0.001                        0.015      1.000                  1.00               50.0
bulaniklik s=1.0     100 PSI>0.25                          0.140      1.000                  1.00              100.0
bulaniklik s=1.0     100 PSI>q99(W)                        0.075      1.000                  1.00              100.0
bulaniklik s=1.0     100 PSI>q99(W), 2 ardışık             0.000      1.000                  1.99              199.0
bulaniklik s=1.0     100 KS p<0.001                        0.020      1.000                  1.00              100.0
bulaniklik s=1.0     200 PSI>0.25                          0.000      1.000                  1.00              200.0
bulaniklik s=1.0     200 PSI>q99(W)                        0.045      1.000                  1.00              200.0
bulaniklik s=1.0     200 PSI>q99(W), 2 ardışık             0.000      1.000                  2.00              400.0
bulaniklik s=1.0     200 KS p<0.001                        0.015      1.000                  1.00              200.0
bulaniklik s=1.0     500 PSI>0.25                          0.000      1.000                  1.00              500.0
bulaniklik s=1.0     500 PSI>q99(W)                        0.075      1.000                  1.00              500.0
bulaniklik s=1.0     500 PSI>q99(W), 2 ardışık             0.000      1.000                  2.00              997.5
bulaniklik s=1.0     500 KS p<0.001                        0.035      1.000                  1.00              500.0

=== 8  çoklu test: 64 gömme boyutunda KS; pencere 500; 300 deneme ===
kuram (bağımsız): 1-(1-0.05)^64 = 0.9625; Bonferroni 0.05/64 = 0.000781 -> 1-(1-0.05/64)^64 = 0.0488
durum              en az 1 boyut p<0.05 Bonferroni Benjamini-Hochberg ort. alarm boyut sayısı (0.05)
temiz                             0.643      0.023              0.027                            2.3
parlaklik 0.8                     0.990      0.407              0.463                           11.0
parlaklik 0.6                     1.000      1.000              1.000                           42.6
bulaniklik s=1.0                  1.000      1.000              1.000                           62.0

=== 9  Evidently ile kayma raporu (pencere 1000, referans 1000) ===
evidently 0.7.23, pandas 3.1.2 (uyum yaması: infer_dtype_from_object)
temiz              kayan sütun 2/4 (pay 0.50); par: p 3.41e-01 (scipy 3.41e-01, K-S p_value); kes: p 4.01e-01 (scipy 4.01e-01, K-S p_value); conf: p 1.49e-02 (scipy 1.49e-02, K-S p_value); ent: p 1.71e-02 (scipy 1.71e-02, K-S p_value)
parlaklik 0.6      kayan sütun 4/4 (pay 1.00); par: p 5.06e-219 (scipy 5.06e-219, K-S p_value); kes: p 4.64e-187 (scipy 4.64e-187, K-S p_value); conf: p 7.37e-16 (scipy 7.37e-16, K-S p_value); ent: p 6.95e-15 (scipy 6.95e-15, K-S p_value)
bulaniklik s=1.0   kayan sütun 3/4 (pay 0.75); par: p 3.70e-01 (scipy 3.70e-01, K-S p_value); kes: p 0.00e+00 (scipy 0.00e+00, K-S p_value); conf: p 2.75e-145 (scipy 2.75e-145, K-S p_value); ent: p 5.50e-152 (scipy 5.50e-152, K-S p_value)

=== 10  müdahale: hedef = 'gece' kayması; havuz B: 2500 uyarlama (etiketsiz), 2500 sınama ===
yöntem                                         hedef doğruluk temiz doğruluk
a) kaynak model (uyarlama yok)                         0.4964         0.8788
b) BatchNorm istatistiği hedefte yeniden               0.7840         0.7220
   sözde etiket: güven>=0.9 olan 1340/2500 örnek; bu örneklerde sözde etiket doğruluğu 0.9455 (ölçüm için gerçek etiket)
c) b + sözde etiketle öz-eğitim (3 epoch)              0.7660         0.7348
d) b + 250 etiket, en küçük marj (belirsiz)            0.7532         0.7192
e) b + 250 etiket, rastgele                            0.7672         0.7292
   seçilen 250 örnekte kaynak model doğruluğu: marj seçimi 0.212, rastgele 0.472
f) b + 2500 etiket (üst sınır)                         0.7892         0.7388
   sınama kümesi 2500: standart hata ~ 0.008-0.010; 0.02'den küçük farklar tek çalıştırmada kanıt sayılmaz

=== 11  cleanlab: etiket hatası adayları (eğitim alt kümesi 20000, yüzde 8 etiket gürültüsü, 4 katlı çapraz doğrulama, katta 15 epoch) ===
cleanlab 2.9.0; bozulan etiket 1600 / 20000
katlar dışı (out-of-fold) doğruluk: gürültülü etikete göre 0.7314; temiz etikete göre 0.7935
benim güvenli ortak == cleanlab (calibrate=False): True; köşegen dışı toplam 2517
aday sayısı: benim 2517, cleanlab confident_learning 2506; kesişim 2506
  benim güvenli öğrenme              aday  2517  kesinlik 0.450  anma 0.708
  cleanlab confident_learning        aday  2506  kesinlik 0.452  anma 0.708
  argmax != etiket (taban çizgisi)   aday  5372  kesinlik 0.292  anma 0.979
  cleanlab kalite skoru, en kötü 1600 aday  1600  kesinlik 0.786  anma 0.786
  eğitim: gürültülü 20000            (20000 örnek) -> referans doğruluğu 0.8024
  eğitim: cleanlab adayları atıldı   (17494 örnek) -> referans doğruluğu 0.8054
  eğitim: en kötü 1600 skor atıldı   (18400 örnek) -> referans doğruluğu 0.8140
  eğitim: temiz etiket (üst sınır)   (20000 örnek) -> referans doğruluğu 0.8236

=== 12  alarm ile gerçek gerileme (doğruluk düşüşü >= 0.03); 12 kayma, pencere 1000 ===
gerçek gerileme (düşüş >= 0.03) olan kayma: 10/12
kural                            alarm+gerileme alarm, gerileme yok alarm yok, gerileme ikisi de yok
A: PSI(güven) > 0.25                          8                   0                   2            2
    uyumsuz: bulaniklik s=0.5   PSIgüv 0.104  PSIpar 0.012  MMD p 0.0050  doğruluk düşüşü +0.0306
    uyumsuz: leke               PSIgüv 0.177  PSIpar 0.022  MMD p 0.0050  doğruluk düşüşü +0.0322
B: PSI(parlaklık) > 0.25                      3                   2                   7            0
    uyumsuz: parlaklik 0.8      PSIgüv 0.022  PSIpar 0.655  MMD p 0.0597  doğruluk düşüşü +0.0040
    uyumsuz: parlaklik 0.6      PSIgüv 0.137  PSIpar 3.722  MMD p 0.0050  doğruluk düşüşü +0.0248
    uyumsuz: bulaniklik s=0.5   PSIgüv 0.104  PSIpar 0.012  MMD p 0.0050  doğruluk düşüşü +0.0306
    uyumsuz: bulaniklik s=1.0   PSIgüv 2.746  PSIpar 0.011  MMD p 0.0050  doğruluk düşüşü +0.5182
    uyumsuz: bulaniklik s=1.5   PSIgüv 4.047  PSIpar 0.010  MMD p 0.0050  doğruluk düşüşü +0.6502
    uyumsuz: bulaniklik s=2.0   PSIgüv 5.047  PSIpar 0.013  MMD p 0.0050  doğruluk düşüşü +0.6832
    uyumsuz: leke               PSIgüv 0.177  PSIpar 0.022  MMD p 0.0050  doğruluk düşüşü +0.0322
    uyumsuz: gorus 0.85         PSIgüv 0.590  PSIpar 0.007  MMD p 0.0050  doğruluk düşüşü +0.1236
    uyumsuz: gorus 0.70         PSIgüv 1.709  PSIpar 0.014  MMD p 0.0050  doğruluk düşüşü +0.3220
C: A veya B                                   8                   2                   2            0
    uyumsuz: parlaklik 0.8      PSIgüv 0.022  PSIpar 0.655  MMD p 0.0597  doğruluk düşüşü +0.0040
    uyumsuz: parlaklik 0.6      PSIgüv 0.137  PSIpar 3.722  MMD p 0.0050  doğruluk düşüşü +0.0248
    uyumsuz: bulaniklik s=0.5   PSIgüv 0.104  PSIpar 0.012  MMD p 0.0050  doğruluk düşüşü +0.0306
    uyumsuz: leke               PSIgüv 0.177  PSIpar 0.022  MMD p 0.0050  doğruluk düşüşü +0.0322
D: MMD permütasyon p < 0.01                  10                   1                   0            1
    uyumsuz: parlaklik 0.6      PSIgüv 0.137  PSIpar 3.722  MMD p 0.0050  doğruluk düşüşü +0.0248

toplam süre 209 sn
```

![Sol: temiz, parlaklık 0,4 ve bulanıklık 2,0 için güven dağılımı histogramı. Sağ: 12 kaymada PSI (güven) ile doğruluk düşüşü dağılım grafiği](gorsel/k3-sek-04.png)

*Şekil 4. Sol: güven dağılımı. Temiz veride kütle 1,0'a yığılır; bulanıklık 2,0'da dağılım 0,2–0,9'a yayılır. Sağ: her nokta bir kayma; yatay eksen etiketsiz ölçüt (PSI), dikey eksen etiketle ölçülen gerçek düşüş. Kesikli çizgiler 0,1 ve 0,25 eşikleri. Dersin Bölüm 4'ünden.*

![Pencere boyutuna göre ortalama alarm gecikmesi, dört alarm kuralı, parlaklık 0,6 ve bulanıklık 1,0 kaymaları için](gorsel/k3-sek-05.png)

*Şekil 5. Ortalama alarm gecikmesi (kare), pencere boyutu *W*'ya göre. Gecikme yalnız alarmın çaldığı denemelerin ortalamasıdır: sol panelde "PSI>0,25" için yakalama olasılığı W=200'de 0,330, W=500'de 0,005'tir; o noktalar çok az denemeye dayanır. Sağ panelde kayma büyüktür ve her kural ilk pencerede yakalar (gecikme = W; iki ardışık kuralında 2W).*

#### Çıktıyı okuma

**Bölüm 1 ve 2.** Model: referansta doğruluk 0,8844, havuz A'da 0,8788. Referans güvenin ortancası 0,9907, ortalaması 0,9039; tam 1,0 değeri yok (PSI kutuları için önemli: bağlı değerler olsaydı nicelik kenarları çakışırdı). Elle örneklerin hepsi kodla uyuşur: PSI 0,24079; KL toplamı 0,24079; MMD² 0,76891; güvenli ortak *C* cleanlab ile aynı; histogram\_quantile 3,6667 ms.

**Bölüm 3 (Prometheus).** 500 çıkarım çağrısı. Sayaç `kare_total{kamera="cam01"}` 500; gösterge `gpu_bellek_mb` 708,7; `guven_psi` son pencerenin PSI'ı. Histogramın kovaları birikimlidir (0,001 s ve altı: 208; 0,0015 s ve altı: 400; ...; +Inf: 500). Kovalardan kestirilen p95 2,2333 ms; gerçek p95 (500 ölçümden) 2,0615 ms. Kestirim gerçeğin %8,3 üstünde: p95'in düştüğü kova (2; 3] ms: rank 0,95×500 = 475, önceki birikimli 468, kovada 30 ölçüm; 2 + 1×(475 − 468)/30 = 2,2333. Doğrusal yayılma varsayımı kovanın içinde sayıların eşit dağıldığını söyler; gerçekte alt uca yığılıdır. Sınır: Prometheus sunucusu ve Grafana bu makinede çalıştırılmadı. Grafana panelinde bu ölçümler şu PromQL sorgularıyla çizilir (örnek, çalıştırılmadı):

- FPS: `sum(rate(kare_total[1m])) by (kamera)` (sayaç: yalnız artar, `rate` ile türetilir).
- Gecikme p95: `histogram_quantile(0.95, sum(rate(cikarim_sure_sn_bucket[5m])) by (le))` (histogram: kova birikimleri).
- GPU belleği ve kayma göstergesi: `gpu_bellek_mb`, `guven_psi` (gösterge: iner de çıkar da). Alarm kuralı: `guven_psi > 0.1` için `for: 3m` gibi süreklilik koşuluyla.

Sayaç, gösterge ve histogramı karıştırma: yalnız artan toplam bir sayaçtır; anlık değer gösterge; dağılım histogramdır. Dilimi (p95) sayaçtan ya da göstergeden sonradan türetemezsin.

**Bölüm 4 (kayma tablosu).** Temiz pencerede PSI(güven) 0,014, KS *D* 0,042, MMD² 0,0000, MMD *p* 0,4726. Kayma şiddeti büyüdükçe hepsi büyür. Doğruluk düşüşüyle Spearman sıra ilişkisi: PSI(güven) 0,986, KS 0,972, MMD² 0,993 (12 kayma; kayma türleri ve şiddetleri karışık olduğu için bu bir *genel* eğilimdir, kayma başına garanti değil). Özelliklerin kör noktaları ayrıdır: bulanıklık s=1,0'da doğruluk 0,3606'ya iner, ama piksel ortalamasının PSI'ı 0,011 (görmez); parlaklık 0,8'de piksel PSI'ı 0,655 (alarm) ve doğruluk düşüşü 0,0040. Keskinlik PSI'ı bulanıklıkta ve parlaklıkta büyür, "gorus 0,85"te de 3,838. 8,283 değeri kırpma tavanıdır: bütün üretim kütlesi referansın boş kalan kutularına düşünce *ε* = 10⁻⁴ kırpması PSI'ı bu sayıda doyurur. MMD permütasyon *p*'sinin 0,0050 olması tabandır: 200 permütasyonla en küçük değer 1/201.

**Bölüm 5 (etiket ve kavram kayması).** Etiket kayması (kedi payı %40): doğruluk 0,8430, PSI(güven) 0,078 (0,1 altında, alarm yok), ama tahmin edilen sınıf sayılarında toplam varyasyon uzaklığı 0,204 ve ki-kare *p* 2,67e-100. Yani etiket kayması güven izlemesinde değil, sınıf sayılarında görünür. Kavram kayması (kedi ile köpeğin etiketi değiş tokuş): girdi ve çıktı özellikleri temiz pencerenin aynısıdır (PSI 0,007; TV 0,040; *p* 0,162), doğruluk 0,8720'den 0,7410'a düşer. Etiketsiz izleme bu düşüşü hiç görmez.

**Bölüm 6 (pencere boyutu).** Kayma yokken PSI'ın ortalaması kuramla uyuşur: *W* = 100 için kuram 0,0918, ölçülen 0,0969; *W* = 200 için 0,0468 ve 0,0458. *W* = 50'de ölçülen 0,2174 (kuram 0,1818): küçük pencerede boş kutular (kırpma) ve ikinci derece terimler yaklaşımı bozar. Sonuç: kayma yokken *W* = 50 pencerelerinin %27,2'si PSI > 0,25 verir; *W* = 100 pencerelerinin %42,3'ü PSI > 0,1 verir. KS *p* < 0, 05 oranı pencereden bağımsız yaklaşık 0,04–0,07 (beklenen 0,05; referans 5000 örneklem tek ve sabit olduğundan oranlar 0,05'ten biraz sapar). Sütun `q99(PSI)`: havuz B'nin temiz pencerelerinin %99 niceliği; *W* = 50'de 0,9150, *W* = 500'de 0,0533. Aynı "0,25" eşiği *W* = 50'de fazla duyarlıdır (yanlış alarm), *W* = 500'de fazla katıdır (gerçek kaymayı kaçırır).

**Bölüm 7 (alarm zamanı).** Parlaklık 0,6 kayması (doğruluk 0,8788'den 0,8540'a, 2,5 puan). *W* = 500'de "PSI > 0,25" kuralı bu kaymayı hemen hiç yakalamaz (yakalama 0,005): kayma gerçek ama PSI(güven) 0,137 kalır. Eşiği boş dağılımdan kalibre eden "PSI > q99(W)" kuralı aynı pencerede 1,01 pencerede (505 kare) yakalar; yanlış alarm olasılığı 20 temiz pencerede 0,075. KS *p* < 0, 001 1,00 pencerede (502,5 kare) ve 0,035 yanlış alarmla yakalar. İki ardışık pencere kuralı yanlış alarmı sıfıra indirir (0,000) ve gecikmeyi ikiye katlar (2,04 pencere, 1017,5 kare). *W* = 50'de kural zayıf: q99 kuralı yalnız 0,780 olasılıkla ve 8,28 pencerede (413,8 kare) yakalar, yanlış alarm 0,210. Sabit 0,25 eşiği *W* = 50'de 20 temiz pencerede neredeyse kesin yanlış alarm verir (1,000). Bulanıklık s=1,0 kayması büyük olduğundan (doğruluk 0,3606) her kural ilk pencerede yakalar; gecikme tabanı *W* karedir. Yanlış alarm olasılıkları 200 denemeden gelir (standart hata 0,02 civarı).

**Bölüm 8 (çoklu test).** 64 boyutun her birine *α* = 0,05 uygulanınca temiz pencerelerin %64,3'ünde en az bir alarm çıkar (bağımsız kuram 0,9625; boyutlar korele olduğu için ölçülen daha düşük). Bonferroni 0,023, Benjamini-Hochberg 0,027: ikisi de yaklaşık 0,05'in altında kalır. Güç: parlaklık 0,8'de (doğruluk düşüşü 0,004) Bonferroni 0,407, BH 0,463 pencerede alarm verir; parlaklık 0,6 ve bulanıklık 1,0'da 1,000. Gömme boyutlarında çok sayıda kımıltı, zararsız bir kaymayı bile (0,8) alarm yapabilir.

**Bölüm 9 (Evidently).** Evidently'nin `ValueDrift` *p* değerleri her sütunda scipy `ks_2samp` ile aynıdır (ör. temiz pencerede güven sütunu 1,49e-02 ve 1,49e-02). Temiz pencerede dört sütunun ikisi (güven ve entropi) *p* < 0,05 verir: kayan sütun payı 0,50. Çoklu test düzeltmesi yoktur ve referans ile üretim farklı bölünmelerden geldiği için küçük gerçek fark da vardır (güven ortalaması 5000'lik referansta 0,9039; havuz A'nın ilk 1000 örneğinde 0,8949). Parlaklık 0,6'da 4/4, bulanıklık 1,0'da 3/4 (piksel ortalaması kaymaz: *p* 0,37). Rapor, Bölüm 8'in dersini tekrarlar: sütun payı ile alarm vermeden önce düzeltme ve pencere boyutu seçimi gerekir.

**Bölüm 10 (müdahale).** Hedef "gece" kayması: kaynak model hedefte 0,4964 (temiz 0,8788). Yalnız BatchNorm istatistiğini 2500 etiketsiz hedef görüntüyle yeniden hesaplamak hedef doğruluğunu 0,7840'a çıkarır (+0,2876); ağırlıkta ve etikette değişiklik yok. Bedeli: temiz veride doğruluk 0,7220'ye düşer; istatistik hedefe özeldir. Sözde etiket: 2500 örneğin 1340'ı güven ≥ 0,9; bu örneklerde sözde etiket doğruluğu 0,9455 (gerçek etiketle ölçüldü); yani %5,45'i yanlış etiketle eğitilir. Öz-eğitim hedefi 0,7660 yapar (b'den düşük). 250 etiketle ince ayar: marj seçimi 0,7532, rastgele 0,7672; ikisi de b'den (0,7840) düşük. 2500 etiketin tamamı: 0,7892. Yorum sınırı: sınama kümesi 2500 örnek, standart hata 0,008–0,010; b, c, d, e, f arasındaki fark çoğunlukla bir iki standart hata içindedir, tek tohumla sıralama iddiası kurulamaz. Güvenle söylenebilen: BatchNorm yeniden hesaplamanın kazancı (+0,2876, yani 28,8 puan); ince ayar adımları bu kuruluşta onun üstüne ek kazanç göstermedi. Seçilen 250 örnekte kaynak modelin doğruluğu marj seçiminde 0,212, rastgelede 0,472: marj seçimi gerçekten zor örnekleri bulur, ama bu derste bu seçimin ince ayar kazancı ölçülmedi (iddia yok).

**Bölüm 11 (cleanlab).** 20000 eğitim örneğinde 1600 etiket (%8) rastgele bozuldu. Katlar dışı model doğruluğu gürültülü etikete göre 0,7314, temiz etikete göre 0,7935. Elle yazdığımız güvenli ortak dağılım cleanlab'ınkiyle (calibrate=False) aynıdır (köşegen dışı 2517). `find_label_issues(filter_by="confident_learning")` 2506 aday verir; benim 2517 adayın 2506'sını kapsar (kalan 11 örnek cleanlab'ın ek ayrıntı adımında elenmiş olabilir; bu ayrıntı bu derste incelenmedi). Aday kümesinin kesinliği 0,452, anması 0,708 (bozulan 1600'ün yaklaşık 1133'ü). "Tahmin ≠ etiket" taban çizgisi 5372 aday, kesinlik 0,292, anma 0,979. Kalite skoru ile sıralayıp en kötü 1600'ü almak kesinlik 0,786 verir. Yeniden eğitim (12 epoch, referansta doğruluk): gürültülü 0,8024; cleanlab adayları atılınca 0,8054; en kötü 1600 atılınca 0,8140; temiz etiketle 0,8236. Referans 5000 örnek, standart hata yaklaşık 0,006: 0,8024 ile 0,8054 farkı gürültü içindedir; Gürültülü (0,8024) ile temiz etiket (0,8236) arasındaki fark 2,1 puandır; en kötü 1600'ü atmak bunun yaklaşık yarısını (1,2 puan) kapatır, tamamını değil. Bu fark da tek tohumda yaklaşık iki standart hata kadardır.

**Bölüm 12 (alarm ile gerileme).** 12 kaymanın 10'unda doğruluk düşüşü ≥ 0,03. A kuralı (PSI(güven) > 0,25) 8 gerilemeyi yakalar, yanlış alarmı yoktur, 2 gerilemeyi kaçırır (bulanıklık 0,5: PSI 0,104; leke: 0,177; ikisinde de düşüş 3 puandan biraz fazla). B kuralı (piksel ortalaması PSI > 0,25) yalnız 3 gerilemeyi yakalar ve 2 yanlış alarm verir (parlaklık 0,8 ve 0,6). C kuralı (A veya B) 8 yakalar, 2 yanlış alarm verir. D kuralı (MMD *p* < 0, 01) 10 gerilemeyi yakalar, 1 yanlış alarm verir (parlaklık 0,6, düşüş 0,0248). Örneklem 12 kaymadır ve kaymaları biz seçtik; oranlar genel doğruluk değil, kuralların nasıl farklı davrandığının göstergesidir.

**Sınırlar.** (1) Veri CIFAR-10'dur (32×32); kayma piksel uzayında yapay enjekte edildi, gerçek kamera kayması değildir. Bulanıklık s=1,0 bu çözünürlükte büyük bir etkidir; 1080p kamerada aynı sigma çok küçük etkidir. (2) Tek eğitim tohumu, tek çalıştırma; Bölüm 10 ve 11'deki küçük farklar gürültü içinde. (3) Sınıflandırma modeli kullanıldı; tespit modelinde kutu boyutu ve sınıf başına tespit sayısı izlemesi ölçülmedi. (4) Prometheus ve Grafana sunucuları çalıştırılmadı; yalnız ölçüm türleri ve metin çıktısı üretildi. (5) Bölüm 7'de yanlış alarm olasılıkları 20 pencere ve 200 deneme üzerinden; *W* büyüdükçe havuzdaki pencereler çakışır ve kalibrasyon niceliği gürültülüdür. (6) PSI eşikleri 0,1 ve 0,25 gelenektir; derste kuramsal bir kaynakla desteklenmedi, deneyle sınandı. (7) Etiket gürültüsü rastgele ve sınıftan bağımsızdır; gerçek etiket hatası genellikle benzer sınıflar arasındadır ve daha zor bulunur.

### Sık yapılan hatalar

**Hata 1: PSI eşiğini pencere boyutuna bakmadan sabitlemek.** Belirti: küçük pencerede nöbetçi sürekli yalancı alarm alır; büyük pencerede gerçek kayma hiç alarm vermez. Ölçüm: kayma yokken *W* = 50 pencerelerinin %27,2'si PSI > 0,25 verdi (20 pencerede en az bir alarm olasılığı 1,000). Aynı 0,25 eşiği *W* = 500'de parlaklık 0,6 kaymasını (doğruluk 0,8788 → 0,8540) yalnız 0,005 olasılıkla yakaladı. Neden: boş dağılımın ortalaması (*J* − 1)(1/*W* + 1/*n*) ile *W*'ye bağlıdır. Düzeltme: eşiği boş pencerelerin niceliğinden (q99) *W* başına kalibre et; *W* = 500'de q99 kuralı aynı kaymayı 1,01 pencerede yakaladı.

**Hata 2: Tek bir özelliği izleyip "veri sağlıklı" demek.** Belirti: panel yeşil, doğruluk düşük. Ölçüm: bulanıklık s=1,0'da doğruluk 0,3606'ya indi; piksel ortalamasının PSI'ı 0,011 kaldı. Tersi de olur: parlaklık 0,8'de piksel PSI'ı 0,655 (alarm), doğruluk düşüşü yalnız 0,0040. Neden: her özellik belirli kayma türlerini görür (Şekil 1'deki katmanlar). Düzeltme: veri, model ve gömme katmanını birlikte izle; alarmı kural birleşimiyle (Bölüm 12) ve etiketli örneklemeyle doğrula.

**Hata 3: Çoklu testi düzeltmemek.** Belirti: gömme ya da tablo sütunları başına ayrı test koşan izleyici her pencerede alarm verir. Ölçüm: 64 boyutun her birine *α* = 0,05 uygulanınca kayma olmayan pencerelerin %64,3'ünde en az bir alarm; Bonferroni ile 0,023, Benjamini-Hochberg ile 0,027. Evidently'nin temiz pencerede dört sütunun ikisini (p 0,0149 ve 0,0171) kayan sayması aynı etkidir. Düzeltme: boyut sayısı büyükse düzeltme uygula ya da tek çok boyutlu test kullan (MMD); alarm sayısını (pay) tek başına karar yapma.

**Hata 4: Kavram kaymasını girdi izlemesinden bekleyip etiketli örneklemeyi atlamak.** Belirti: izleme yeşil, kullanıcılar şikâyetçi. Ölçüm: kedi ve köpek etiketi değiş tokuş edilince doğruluk 0,8720'den 0,7410'a düştü; PSI(güven) 0,007, PSI(parlaklık) 0,013, sınıf sayıları ki-kare *p* = 0,162: hepsi temiz pencereyle aynı. Neden: girdi ve model çıktısı değişmedi, değişen etiket kuralı. Düzeltme: küçük bir etiketli örneklem (Matematik 8: 271 etiket, *δ* = 0,03) sürekli etiketlenir; doğruluk onunla ölçülür.

**Hata 5: BatchNorm yeniden hesaplamayı genel çözüm sanmak.** Belirti: gece kamerasında doğruluk düzelir, gündüz kamerasında bozulur. Ölçüm: hedef (gece) doğruluğu 0,4964 → 0,7840; temiz veride 0,8788 → 0,7220. Neden: çalışan istatistikler hedef dağılımı ezberler. Düzeltme: istatistiği kamera ve koşul başına ayrı tut ve model sürümüyle birlikte kaydet (Ders 0029 imza ve etiket mantığı); koşul değişince yeniden hesapla.

**Hata 6: Etiket hatası adaylarını doğrulamadan silmek.** Belirti: "veriyi temizledim" ama model düzelmedi. Ölçüm: cleanlab adayları 2506 örnek, kesinlik 0,452 (yani adayların yarıdan fazlası aslında doğru etiket). Adayları atmak referans doğruluğunu 0,8024'ten yalnız 0,8054'e çıkardı (standart hata ~0,006); kalite skoruyla sıralayıp en kötü 1600'ü atmak 0,8140 verdi; temiz etiket 0,8236. Düzeltme: aday listesi bir inceleme kuyruğudur; sıralama kullan, insan doğrulasın, ya da en azından bütçeye göre ilk *K*'yı al. Bu derste etiket gürültüsü rastgeledir; gerçek veride benzer sınıflar arası hata daha zordur.

**Hata 7: Küçük sınama kümesindeki farkı yöntem kanıtı saymak.** Belirti: "marj seçimi rastgeleden iyi" ya da tersi. Ölçüm: Bölüm 10'da 250 etiketli iki yöntem 0,7532 ve 0,7672; sınama kümesi 2500 örnek, standart hata 0,008–0,010, tek tohum. Fark bu gürültüdedir. Düzeltme: birden çok tohum ve güven aralığı; Ders 0029'un kapı mantığı (eşiği gürültüden seç) burada da geçerlidir.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Referans oranları *e* = [0,5; 0,5], üretim oranları *a* = [0,7; 0,3]. PSI kaçtır?

a) 0,0823

b) 0,1695

c) 0,2000

d) 0,4000

**Soru 2.** 10 kutu, referans *n* = 5000, pencere *W* = 200, kayma yok. Beklenen PSI yaklaşık kaçtır?

a) 0,0052

b) 0,0450

c) 0,0468

d) 0,4680

**Soru 3.** İki örneklem de 500 kareden oluşuyor. KS testinin *α* = 0,05 kritik mesafesi `D_α = 1,358√((n + W)/(nW))` kaçtır?

a) 0,0607

b) 0,0859

c) 0,1215

d) 0,0429

**Soru 4.** Üretimde iki sınıfın etiket kuralı sessizce değişti (girdi görüntüleri aynı). Aşağıdakilerden hangisi alarm verir?

a) PSI(güven): model daha az emin olur

b) Tahmin edilen sınıf sayıları üzerinde ki-kare testi

c) Gömme uzayında MMD

d) Hiçbiri; girdi ve çıktı dağılımı aynı kalır, ancak etiketli örneklem gerilemeyi gösterir

**Soru 5.** 20 bağımsız özelliğin her biri *α* = 0,05 ile sınanıyor, kayma yok. Pencerede en az bir alarm olasılığı yaklaşık kaçtır?

a) 0,05

b) 0,36

c) 0,64

d) 0,95

### Kendin yap

1. **Elle PSI.** Dört eşit-sayılı kutuda referans *e* = [0,25; 0,25; 0,25; 0,25], üretim *a* = [0,40; 0,30; 0,20; 0,10]. PSI'ı hesapla; hangi kutu en çok katar? **Cevap:**  Kutu 1: 0,15 ln 1,6 = 0,15×0,47000 = 0,07050. Kutu 2: 0,05 ln 1,2 = 0,00912. Kutu 3: (−0,05) ln 0,8 = 0,01116. Kutu 4: (−0,15) ln 0,4 = 0,13744. Toplam 0,22822 (gelenekte 0,1–0,25 "dikkat" bölgesi). En çok kutu 4 katar: oranı 0,25'ten 0,10'a düştü (logaritma *a*/*e* küçüldükçe hızlı büyür). Hesap elle yapıldı; değerler ayrıca Python ile denetlendi.
2. **Alarm planı.** 200 kamera, kamera başına saatte bir pencere. Hedef: tüm sistemde günde en çok 1 yanlış alarm. Pencere başına `α_w` kaç olmalı? "Üst üste 2 pencere" kuralı kullanırsan her pencerede eşik için `α_w` kaç olur? Bedeli nedir? **Cevap:**  Günde 200×24 = 4800 pencere; 1 yanlış alarm için `α_w = 1/4800 = 2,08×10^(−4)` (yanlış alarm aralığı 4800 pencere = bir gün). İki ardışık pencere için (pencereler bağımsız varsayımıyla) `α_w^2 ≤ 2,08×10^(−4)` ise `α_w ≤ 0,01443`: eşik %1,4'lük niceliğe gevşer, yani daha küçük kaymalar yakalanır. Bedel: gecikme bir pencere (burada bir saat) uzar. Ders Bölüm 7'de ölçülen iki ardışık kuralının gecikmesi *W* kadar daha uzundu (ör. *W* = 500'de 505 kareden 1017,5 kareye). Bağımsızlık varsayımı kayma başlamışken doğru değildir, ama yanlış alarm hesabı için boş durumda geçerlidir.
3. **Etiketleme bütçesi.** Modelin hedef kamerada doğruluğunun *p̂* = 0,85 olduğunu düşünüyorsun. 0,05'lik bir düşüşü tek yanlı %95 güvenle görmek için kaç etiketli örnek gerekir? 0,02'lik düşüş için? **Cevap (öneri):**  *n* ≥ *z*² *p̂*(1 − *p̂*)/*δ*² ile *z* = 1,645: *δ* = 0,05 için 2,706×0,1275/0,0025 = 138,0, yani 138 etiket. *δ* = 0,02 için 0,34502/0,0004 = 862,6, yani 863 etiket. Küçük düşüşü görmek dört kat pahalıdır (1/*δ*²). Bu, "etiketi ne zaman ve kaç tane istersin" sorusunun cevabıdır: Bölüm 12'deki alarm kuralı etiket isteme sinyalidir, karar değil. Hesap elle yapıldı; yaklaşık normal varsayımı (binom) kullanır, çok küçük *n* için kesin binom aralığı gerekir.

## Konu 4: ML sistem tasarımı

### Önce hatırla

Önceki derslerden üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 0023).** Ölçtüğümüz 2750 FPS NVDEC hızı neden "kapasite" değil, "üst sınır" sayılır?

**Soru 2 (Ders 0020).** Batch büyüdükçe verim ve gecikme nasıl değişir? Dinamik batch'te bekleme süresi neden vardır?

**Soru 3 (Ders 0030).** Alarm eşiğini nereden seçtik?

### Neden gerekli

Aşama 8'in otuz dersi parça üretti: nicemleme, TensorRT, dinamik batch, kod çözme, veri sürümleme, model kaydı, izleme. Her parça tek başına doğru çalışır. Sistem tasarımı sorusu başka bir sorudur: *hangi parça, kaç adet, hangi sırayla, ne zaman bozulur?*

- **Sayılar çarpılır.** Tek kamerada 25 FPS küçük bir iştir. 200 kamerada saniyede 5000 kare çözmek gerekir. Tek parçanın hızı iyi olsa da toplam yetmeyebilir; hangi parçanın yetmediğini ancak hesap söyler.
- **Darboğaz yer değiştirir.** Modeli hızlandırınca (Ders 0014 ve sonrası) darboğaz kod çözmeye ya da ağa geçer. Kaba hesap bu geçişi yatırımdan önce gösterir.
- **Bozulma beklenir.** Kamera kopar, GPU hata verir, kuyruk dolar, yeni model gerilemiş çıkar. İyi tasarım "ne olunca ne olur" sorusunun cevabını önceden yazar ve ölçer.
- **Borç sessizce birikir.** Sculley ve diğ. (2015) olgun bir sistemin kodunun en çok %5'inin ML kodu, en az %95'inin yapıştırıcı kod olabileceğini söyler ("at most 5% ... at least 95% glue code"). Küçük kutu modeldir; geri kalanı bu aşamanın otuz dersidir.

Bu ders yeni bir araç öğretmez. Önceki derslerin ölçümlerini bir kapasite hesabında, bir benzetimde ve bir tasarım belgesinde birleştirir. Üretilen her sayı ya *ölçüm* (kodda ölçüldü), ya *hesap* (ölçümden türetildi), ya *varsayım* (girdi; ölçülmedi) olarak etiketlenir. Tasarım belgesinin değeri bu üç etiketin ayrılmasındadır.

### Sezgi

Bir tesisin güvenlik odasını düşün. Mimar önce "kaç kişi, ne iş" diye sorar, sonra kaba maliyeti çıkarır, en son kapı kolunun rengini seçer. Kaba hesap yanılabilir (yüzde 20-30), ama büyüklük mertebesini ve darboğazı gösterir. Kapı kolunu seçmek ancak mertebe doğruysa anlamlıdır.

Aynı sırayı ML sisteminde izleriz. Her adımın çıktısı bir sonrakinin girdisidir.

![Tasarım sorusunun dokuz adımı: iş hedefi, ML hedefi, kısıtlar, SLO, kaba hesap, mimari, arıza modları, dağıtım, borç ve izleme](gorsel/k4-sek-01.png)

*Şekil 1. Tasarım sorusunun dokuz adımı. Mavi: ne istendiği. Turuncu: sayıya çevirme. Yeşil: nasıl kurulduğu ve nasıl bozulduğu. Adım 4 ile 5 arasındaki sayılar tasarımın omurgasıdır.*

Örnek tasarım sorusu: **200 IP kameralı bir tesis için analitik sistemi kur.** Kamera 1080p, 25 FPS, kişi ve araç tespiti. Sonuç nöbetçiye iki saniye içinde ulaşmalı. Şekil 2 çözümün mimarisidir; karar gerekçeleri Matematik bölümündedir.

![200 kameralı tesis analitiği mimarisi: kameralar, anahtar, NVDEC kod çözme, kare kuyruğu, dinamik batch ve model, olay deposu, izleme ve uzak ofis](gorsel/k4-sek-02.png)

*Şekil 2. 200 kameralı tesis analitiği mimarisi. Sayılar Bölüm "Kod" çıktısındaki kaba hesaptandır; 1,33 Mb/s olay hızı varsayımdır (kamera başına dakikada bir olay, 50 KB kesit). Kod çözmeden modele kadar kare GPU belleğinde kalır (Ders 0023, sıfır kopya).*

### Matematik: adım adım

**Gösterim.** *K* kamera sayısı, *f*ₖₐₘ kameranın akış hızı (FPS), *f*ₐₙ modele giren kare hızı (kamera başına), *W*×*H* çözünürlük, *r* kamera bit hızı (Mb/s). `R_çöz` kod çözme hızı, `R_çık` çıkarım hızı (kare/s). *t*(*b*) batch *b* için toplam gecikme (ms), *v*(*b*) verim (kare/s). *ρ* hedef kullanım tavanı, *w* en çok batch bekleme süresi (ms). *Y* yedek GPU sayısı, *u* bir GPU'nun herhangi bir anda kapalı olma olasılığı.

#### 1. Çerçeve: iş hedefi, ML hedefi, kısıtlar

Üç ayrı sorudur ve ayrı cevaplanır.

1. **İş hedefi** (ne için?): "Yetkisiz alana giren kişiyi nöbetçiye iki saniye içinde bildir; nöbetçi günde en çok birkaç yanlış alarm görsün." Bu bir iş cümlesidir; model adı içermez.
2. **ML hedefi** (hangi ölçüt?): kişi ve araç tespiti; ölçüt sabit yanlış alarm oranında yakalama (recall) ve alan kuralı. İş hedefi ile ML ölçütü eşit değildir: yüksek mAP, nöbetçinin yanlış alarm yükünü garanti etmez. Eşik, Ders 0030'daki gibi ölçülen dağılımdan seçilir.
3. **Kısıtlar** (ne yasak?): kamera sayısı ve akış hızı (verilir), ağ (yerel 1 Gb/s), yer (tesiste sunucu odası), bütçe (GPU adedi ve GPU-saat), mevzuat (görüntü tesisten çıkmaz).

Kısıt ile hedefi karıştırma. "Gecikme 200 ms olsun" bir hedeftir (SLO); "görüntü tesisten çıkmaz" bir kısıttır ve mimariyi (kenar/merkez) kendisi belirler.

#### 2. Hizmet düzeyi hedefi (SLO)

Üç terim: *SLI* ölçtüğün sayı; *SLO* o sayı için hedef; *SLA* hedefin sözleşmeye bağlanmış hâli. Bu derste üç SLO yazarız.

![Türetme kartı: 2. Hizmet düzeyi hedefi (SLO)](gorsel/k4-tur-01.png)

*Türetme kartı: Hizmet düzeyi hedefi (SLO) (adımlar numaralı).*

Bu derste kullandığımız hedefler (*varsayım*, iş sahibiyle konuşulacak girdilerdir): p95 ≤ 200 ms (kuyruk ve çıkarım), ℓ ≤ %1, *A* ≥ 0,999. Uçtan uca iki saniyelik iş hedefinin geri kalanı kamera kodlaması, ağ ve olay kuralıdır; bizim paymız 200 ms'dir.

#### 3. Kaba hesap (back-of-the-envelope)

Beş formül; her biri tek satır, her girdi etiketli.

![Türetme kartı: 3. Kaba hesap (back-of-the-envelope)](gorsel/k4-tur-02.png)

*Türetme kartı: Kaba hesap (back-of-the-envelope) (adımlar numaralı).*

Kaba hesap kasten basittir. Hata payı yüzde 20-30'dur; amaç doğru mertebeyi ve darboğazı bulmaktır.

#### 4. Batch seçimi ve kullanım tavanı

Ders 0020'de *t*(*B*) ölçüldü. Burada üç adım ekleriz.

![Türetme kartı: 4. Batch seçimi ve kullanım tavanı](gorsel/k4-tur-03.png)

*Türetme kartı: Batch seçimi ve kullanım tavanı (adımlar numaralı).*

#### 5. GPU sayısı: iki sınırın büyüğü, üstüne yedek

![Türetme kartı: 5. GPU sayısı: iki sınırın büyüğü, üstüne yedek](gorsel/k4-tur-04.png)

*Türetme kartı: GPU sayısı: iki sınırın büyüğü, üstüne yedek (adımlar numaralı).*

#### 6. Yedek ve kullanılabilirlik

*N* GPU gerekli, *Y* yedek var; her GPU bağımsız olarak olasılık *u* ile kapalı. Hat, en çok *Y* GPU kapalıysa ayaktadır. Kapalı GPU sayısı Binom(*N* + *Y*, *u*) dağılır:

![Formül: A_{\mathrm{hat}} = \sum_{k=0}^{Y} \binom{N+Y}{k}\, u^{k}\,(1-u)^{N+Y-k}.](gorsel/k4-form-01.png)

Bağımsızlık varsayımı iyimserdir: ortak güç, ortak sürücü ve ortak yazılım hatası GPU'ları birlikte düşürür. Bu yüzden sonuç üst sınırdır. *u* ölçülmedi; kodda 0,01 varsayıldı.

#### 7. Kenar ile merkez arasında iş bölümü

Üç ölçüt: bant genişliği, gecikme, işletme maliyeti. Şekil 2'deki kararın gerekçesi bant genişliğidir.

![Tablo](gorsel/k4-tab-01.png)

Uplink hesabı: olay hızı *K*×50 KB×8/(60 s) = 200×50×8/1000/60 = 1,33 Mb/s (varsayım: kamera başına dakikada bir olay, 50 KB kesit). Oran 800/1,33 ≈ 600.

#### 8. Arıza modları: algıla, tepki ver, etkiyi ölç

Her satır üç şey söyler: nasıl *algılanır*, ne *yapılır*, hangi SLO bozulur.

![Tablo](gorsel/k4-tab-02.png)

#### 9. Dağıtım: geri alma, gölge, kanarya

![Dağıtım hattı: çevrimdışı kapı, gölge, kanarya, tam dağıtım; altında geri alma oku](gorsel/k4-sek-03.png)

*Şekil 3. Dağıtım hattı. Gölge ve kanarya farklı şeyi satın alır: gölge sıfır risk için ek çıkarım yükü öder; kanarya az riski küçük bir kamera alt kümesine yükler.*

![Türetme kartı: 9. Dağıtım: geri alma, gölge, kanarya](gorsel/k4-tur-05.png)

*Türetme kartı: Dağıtım: geri alma, gölge, kanarya (adımlar numaralı).*

#### 10. Sculley ve diğ. (2015): borç kavramları ve bu aşamadaki karşılıkları

Makale (NeurIPS 2015) ML sistemlerinin sessiz bakım maliyetini altı kavramla anlatır. Aşağıdaki tablo her kavramın makaledeki yerini ve bu aşamada kurduğumuz karşılığını eşler.

![Tablo](gorsel/k4-tab-03.png)

Makale ayrıca borcu ölçmek için beş soru önerir (§9): yeni bir algoritmik yaklaşım tam ölçekte ne kadar kolay denenir; tüm veri bağımlılıklarının geçişli kapanışı nedir; yeni bir değişikliğin etkisi ne kadar kesin ölçülür; bir modeli ya da sinyali iyileştirmek diğerlerini bozar mı; yeni bir üye ne kadar hızlı hazır olur. Tasarım belgesi bu soruları cevaplamalıdır.

#### 11. Tasarım belgesi şablonu

```

# <sistem adı> tasarım belgesi
1. İş hedefi ve kapsam dışı        (iki cümle; kim, ne için, neyi yapmaz)
2. ML hedefi ve ölçüt              (ölçüt, eşik nasıl seçildi, hangi veriyle)
3. Kısıtlar                        (bütçe, ağ, donanım, mevzuat, ekip)
4. SLO                             (SLI nasıl ölçülür; p95, kare kaybı, kullanılabilirlik)
5. Kaba hesap tablosu              (girdi | formül | sonuç | etiket: ölçüm / hesap / varsayım)
6. Mimari şema ve gerekçeler       (seçilen, elenen alternatif, neden elendi)
7. Kapasite ve maliyet             (GPU, NVDEC, yedek, GPU-saat; hangi sınır belirleyici)
8. Arıza modları                   (algılama, tepki, SLO etkisi; en az dört)
9. Dağıtım                         (kapı ölçütleri, gölge, kanarya, geri alma adımı)
10. İzleme ve uyarı                (Ders 0030: hangi sinyal, hangi eşik, kim nöbetçi)
11. Borç kaydı                     (tüketici listesi, bağımlılık kapanışı, yapılandırma sahibi)
12. Açık sorular                   (ölçülmemiş varsayımlar ve onları kapatacak ölçüm)
```

12. madde belgenin en değerli maddesidir. Varsayımı gizlemez, adını koyar ve nasıl kapatılacağını yazar.

### Elle örnek: kaba hesap, kapasite, kullanılabilirlik, kuyruk, gölge ve kanarya

Küçük bir tesis: 100 kamera, 20 FPS, analiz 4 FPS, 1080p, 4 Mb/s. Varsayılan model tablosu: batch 16 için *t* = 8,0 ms (ölçüm değil; hesabı göstermek için). NVDEC hızı 2000 FPS, *c* = 0,5, *ρ* = 0,7. Her sayı kodun 1. bölümünün çıktısıyla aynıdır.

#### Adım 1: kaba hesap

- `R_çöz = 100×20 = 2000` FPS. `R_çık = 100×4 = 400` FPS.
- *S* = 1920×1080×1,5 = 3 110 400 bayt. VRAM yazımı 2000×3 110 400 = 6,2208×10⁹ bayt/s = 6,221 GB/s.
- Ağ = 100×4 = 400 Mb/s. Model girişi 400×640×640×3 = 400×1 228 800 = 0,4915 GB/s (kodda 0,492).

#### Adım 2: kapasite

- Verim *v*(16) = 1000×16/8,0 = 2000 kare/s. Kullanılabilir = 2000×0,7 = 1400 kare/s.
- `N_çık = ⌈400/1400⌉ = ⌈0,286⌉ = 1`.
- NVDEC: `cV_(nvdec) = 0,5×2000 = 1000` FPS. 2000/1000 = 2,000, `N_(NVDEC) = 2`.
- *N* = max(1, 2) = 2. Yedek *Y* = 1, toplam 3. Sınır: kod çözme. Çıkarım, tek GPU'nun kullanılabilir kapasitesinin (1400 kare/s) yüzde 29'unu kullanır; GPU'ları NVDEC doldurur.

#### Adım 3: kullanılabilirlik, *u* = 0,01

- Yedeksiz (*N* = 2, *Y* = 0): *A* = 0,99² = 0,9801.
- Bir yedekle (*N* + *Y* = 3): *k* = 0: 0,99³ = 0,970299. *k* = 1: 3×0,01×0,99² = 3×0,01×0,9801 = 0,029403. Toplam 0,999702.
- Hata bütçesi *A* = 0,999 için: 0,001×730×60 = 43,8 dakika/ay. Yedeksiz hat (0,9801) bütçeyi aşar; bir yedek hedefi aşar (0,999702).

#### Adım 4: kuyruk, M/M/1 p95

Hizmet süresi *t*ₕ = 8 ms. *t*₉₅ = ln 20·*t*ₕ/(1 − *ρ*).

- *ρ* = 0,5: 2,99573×8/0,5 = 47,9 ms.
- *ρ* = 0,7: 2,99573×8/0,3 = 79,9 ms.
- *ρ* = 0,9: 2,99573×8/0,1 = 239,7 ms.

Kod bunları bir Lindley benzetimiyle (*W*ₙ₊₁ = max(0, *W*ₙ + *S*ₙ − *A*ₙ₊₁), *T* = *W* + *S*) doğrular. Yük 0,7'den 0,9'a çıkınca p95 üç kat olur; tavanı 0,7 seçmenin nedeni budur.

#### Adım 5: gölge ve kanarya

- Gölge *f* = 0,25: çıkarım yükü ×1,25.
- Kanarya, *p̂* = 0,85, *δ* = 0,05: *z*² = 1,645² = 2,706; *p̂*(1 − *p̂*) = 0,85×0,15 = 0,1275; *δ*² = 0,0025. *n* = 2,706×0,1275/0,0025 = 0,34502/0,0025 = 138,0. Tam sayıya yukarı yuvarla: 139 etiket. Bu sayı güven sınırı genişliğidir. %80 güçle *δ* = 0,05 düşüşü yakalamak için: 6,185×0,1275/0,0025 = 315,4 → 316 etiket (kodda yok; elle hesap).

### Kod: kapasite hesabı, model ölçümü, benzetim, yapılandırma doğrulaması

Betik GPU'yu yalnız model gecikmesini ölçmek için kullanır; geri kalanı hesap ve benzetimdir. Ağ portu açılmaz. Ders 0020'nin `simule()` işlevi ve Ders 0023'ün çıktısındaki NVDEC hızı ile ön işlem maliyeti *içe aktarılır* (0020 dosyasında ana kod içe aktarmada koşar; bu yüzden işlev `ast` ile ayıklanıp yüklenir).

```
python araclar\gpu_calistir.py asama-8\.venv-gpu\Scripts\python.exe -X utf8 asama-8\kod\0031_ml_sistem_tasarimi.py > asama-8\kod\cikti\0031_cikti.txt
```

```
"""Ders 0031 — ML sistem tasarımı: 200 kameralı tesis analitiği için kapasite hesabı.

Girdi: kamera sayısı, kamera FPS, analiz FPS, çözünürlük, bit hızı, SLO, model gecikmesi (ölçülür),
batch verimi (ölçülür), kod çözme hızı (Ders 0023 çıktısından okunur), hedef kullanım.
Çıktı: gereken GPU ve NVDEC kapasitesi, yedek, GPU-saat/ay, benzetilmiş p95 ve geç kare oranı.

Önceki derslerden içe aktarılanlar:
  - 0020_dinamik_batch.py: simule() (dinamik batch olay güdümlü benzetimi). Dosyanın başında
    ana kod koştuğu için fonksiyon ast ile ayıklanıp yüklenir (dosyayı çalıştırmaz).
  - 0023_cikti.txt: NVDEC kod çözme hızı (2750 FPS) ve GPU ön işlem maliyeti (0,40 ms/kare).

Ölçülen: YOLO11n ve YOLO11m (FP16, 640x640) batch gecikmesi, NMS gecikmesi. Varsayım olanlar
(derste açıkça etiketlidir): SLO değerleri, bit hızı, kod çözme düşürme çarpanı, hedef kullanım,
GPU arıza olasılığı, GPU-saat fiyatı. Ağ portu açılmaz; MLflow, DVC kullanılmaz.

Bölümler (çıktıda numaralı):
  1  elle örnek (kaba hesap, kapasite, kullanılabilirlik, gölge ve kanarya) ve kodla doğrulama
  2  YOLO11n/m: batch başına model ve NMS gecikmesi (GPU)
  3  kapasite tablosu: analiz FPS ve kod çözme çarpanına göre GPU sayısı
  4  seçilen tasarım: kaba hesap, GPU, NVDEC, yedek, maliyet, ağ
  5  benzetim: normal, GPU kaybı, model gerilemesi (SLO ve geç kare oranı)
  6  gölge ve kanarya sayıları
  7  yapılandırma borcu: doğrulanan yapılandırma ve fark çıktısı
  8  tasarım özeti

Çalıştırma:
  python araclar\\gpu_calistir.py asama-8\\.venv-gpu\\Scripts\\python.exe -X utf8 asama-8\\kod\\0031_ml_sistem_tasarimi.py > asama-8\\kod\\cikti\\0031_cikti.txt
"""
import ast
import dataclasses
import math
import platform
import re
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

SEED = 31
rng = np.random.default_rng(SEED)
torch.manual_seed(SEED)

KOD = Path(__file__).resolve().parent
KOK = KOD.parent
CIKTI = KOD / "cikti"
CIKTI.mkdir(exist_ok=True)
YOLO_PT = KOK.parent / "asama-5/agirlik/ultralytics/yolo11n.pt"
RESIM = Path(sys.prefix) / "Lib/site-packages/ultralytics/assets/bus.jpg"


# ------------------------------------------------------------------ önceki derslerden içe aktarma
def fonksiyon_yukle(yol, ad):
    """Bir betikteki tek fonksiyonu çalıştırmadan yükler (betik ana kodu içe aktarmada koşar)."""
    agac = ast.parse(Path(yol).read_text(encoding="utf-8"))
    for d in agac.body:
        if isinstance(d, ast.FunctionDef) and d.name == ad:
            ad_alani = {"np": np}
            exec(compile(ast.Module([d], []), str(yol), "exec"), ad_alani)
            return ad_alani[ad]
    raise KeyError(ad)


simule = fonksiyon_yukle(KOD / "0020_dinamik_batch.py", "simule")


def ders23_olcumleri():
    """Ders 0023 çıktısından NVDEC hızı (FPS) ve GPU ön işlem maliyeti (ms/kare) okunur."""
    metin = (CIKTI / "0023_cikti.txt").read_text(encoding="utf-8", errors="replace")
    nvdec = int(re.search(r"sıfır kopya\)\s+(\d+)\s+\d+", metin).group(1))
    on_isl = float(re.search(r"kare başına ([\d.]+) ms", metin).group(1))
    return nvdec, on_isl


NVDEC_FPS_OLCUM, ON_ISLEM_MS = ders23_olcumleri()


# ------------------------------------------------------------------ yapılandırma (doğrulanan)
@dataclass(frozen=True)
class Yapilandirma:
    """Tasarım girdileri. Doğrulama kuralı Sculley ve diğ. (2015) §6 ilkesidir:
    'temel gerçekleri otomatik doğrula' ve 'iki yapılandırmanın farkı kolay görülsün'."""
    ad: str = "plan"
    kamera: int = 200
    kamera_fps: int = 25            # kamera akış hızı (kod çözme her kareyi çözer)
    analiz_fps: int = 5             # modele giren kare hızı (kamera başına)
    genislik: int = 1920
    yukseklik: int = 1080
    bit_hizi_mbps: float = 4.0      # varsayım: kamera başına H.264 bit hızı
    model: str = "yolo11n"
    nvdec_fps_gpu: int = NVDEC_FPS_OLCUM  # Ders 0023 ölçümü (1080p, 2 Mb/s sentetik, üst sınır)
    nvdec_carpan: float = 0.5       # varsayım: gerçek bit hızında hızın payı
    hedef_kullanim: float = 0.7     # varsayım: sürekli yükte GPU kullanım tavanı
    bekleme_ms: float = 20.0        # dinamik batch en çok bekleme
    slo_p95_ms: float = 200.0       # SLO: kuyruk + çıkarım gecikmesi p95
    gec_kare_ms: float = 500.0      # bu süreyi aşan kare "kayıp" sayılır
    slo_kayip: float = 0.01         # SLO: kayıp kare oranı
    slo_kullanilabilirlik: float = 0.999
    yedek_gpu: int = 1              # N+1
    gpu_ariza: float = 0.01         # varsayım: bir GPU'nun herhangi bir an kapalı olma olasılığı
    gpu_saat_fiyat: float = 1.0     # varsayım: 'birim fiyat' / GPU-saat (kendi fiyatını yaz)

    def __post_init__(self):
        assert self.kamera > 0 and self.kamera_fps >= self.analiz_fps > 0, "FPS sırası"
        assert 0 < self.hedef_kullanim <= 0.9, "hedef kullanım (0, 0,9]"
        assert 0 < self.nvdec_carpan <= 1.0, "NVDEC çarpanı (0, 1]"
        assert self.model in ("yolo11n", "yolo11m"), "bilinmeyen model"
        assert self.slo_p95_ms < self.gec_kare_ms, "SLO p95 geç-kare eşiğinden küçük olmalı"
        assert 0 <= self.gpu_ariza < 0.5 and self.yedek_gpu >= 0


def fark(a, b):
    """İki yapılandırmanın farkı (Sculley §6: farkı görmek kolay olmalı)."""
    return {f.name: (getattr(a, f.name), getattr(b, f.name))
            for f in dataclasses.fields(Yapilandirma) if getattr(a, f.name) != getattr(b, f.name)}


# ------------------------------------------------------------------ hesap çekirdeği
def kaba_hesap(g):
    """Kamera sayısı x FPS x çözünürlük ile kod çözme, çıkarım ve bant genişliği."""
    cozme_fps = g.kamera * g.kamera_fps
    cikarim_fps = g.kamera * g.analiz_fps
    nv12_bayt = g.genislik * g.yukseklik * 3 // 2
    return {
        "kod_cozme_fps": cozme_fps,
        # varsayım (ölçülmedi): NVDEC iş süresi piksel sayısıyla orantılı -> 1080p eşdeğeri FPS
        "kod_cozme_esdeger_fps": cozme_fps * g.genislik * g.yukseklik / (1920 * 1080),
        "cikarim_fps": cikarim_fps,
        "ag_mbps": g.kamera * g.bit_hizi_mbps,
        "ag_tb_gun": g.kamera * g.bit_hizi_mbps * 1e6 / 8 * 86400 / 1e12,
        "nv12_gb_s": cozme_fps * nv12_bayt / 1e9,
        "model_girisi_gb_s": cikarim_fps * 640 * 640 * 3 / 1e9,
    }


def batch_sec(tb, g):
    """SLO bütçesine sığan en büyük batch: p95(b) + bekleme <= SLO. Yoksa None."""
    uygun = [b for b in sorted(tb) if tb[b]["p95"] + g.bekleme_ms <= g.slo_p95_ms]
    return max(uygun) if uygun else None


def kapasite(g, tb):
    """Gereken GPU: çıkarım ve kod çözme sınırlarından büyüğü, üstüne yedek."""
    k = kaba_hesap(g)
    b = batch_sec(tb, g)
    verim = 1000.0 * b / tb[b]["med"]                     # kare/s, doyma
    kullanilabilir = verim * g.hedef_kullanim
    gpu_cikarim = math.ceil(k["cikarim_fps"] / kullanilabilir)
    nvdec_gpu_fps = g.nvdec_fps_gpu * g.nvdec_carpan
    nvdec_oran = k["kod_cozme_esdeger_fps"] / nvdec_gpu_fps       # NVDEC kapasitesi, GPU eşdeğeri
    gpu_nvdec = math.ceil(nvdec_oran)
    gerekli = max(gpu_cikarim, gpu_nvdec)
    toplam = gerekli + g.yedek_gpu
    return {"batch": b, "verim": verim, "kullanilabilir": kullanilabilir,
            "gpu_cikarim": gpu_cikarim, "nvdec_oran": nvdec_oran, "gpu_nvdec": gpu_nvdec,
            "gerekli": gerekli, "toplam": toplam,
            "sinir": "kod çözme" if gpu_nvdec >= gpu_cikarim else "çıkarım",
            "gpu_saat_ay": toplam * 730.0,
            "maliyet_ay": toplam * 730.0 * g.gpu_saat_fiyat}


def kullanilabilirlik(n_gerekli, yedek, u):
    """n+yedek GPU'dan en az n tanesi çalışıyorsa hat ayakta: P = sum_{k<=yedek} C(N,k) u^k (1-u)^(N-k)."""
    N = n_gerekli + yedek
    return sum(math.comb(N, k) * u ** k * (1 - u) ** (N - k) for k in range(yedek + 1))


# ------------------------------------------------------------------ ölçüm: model gecikmesi
def hazirla_resim(b):
    """bus.jpg 640x640'a letterbox ile yerleştirilir, b kez yinelenir (FP16, GPU)."""
    import cv2
    im = cv2.imread(str(RESIM))[:, :, ::-1]
    h, w = im.shape[:2]
    r = 640 / max(h, w)
    nh, nw = round(h * r), round(w * r)
    im = cv2.resize(im, (nw, nh))
    tuval = np.full((640, 640, 3), 114, np.uint8)
    y0 = (640 - nh) // 2
    tuval[y0:y0 + nh, :nw] = im
    x = torch.from_numpy(tuval).permute(2, 0, 1).float().div(255)
    return x.unsqueeze(0).repeat(b, 1, 1, 1).cuda().half()


def yukle(ad):
    from ultralytics import YOLO
    m = YOLO(str(YOLO_PT) if ad == "yolo11n" else f"{ad}.yaml").model
    m = m.cuda().half().eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def sure_ms(fn, tekrar=30, isin=6):
    for _ in range(isin):
        fn()
    torch.cuda.synchronize()
    olc = []
    for _ in range(tekrar):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        olc.append((time.perf_counter() - t0) * 1000)
    return np.array(olc)


def nms_toplu(y, guven=0.25, iou=0.45):
    """Tüm batch için tek batched_nms çağrısı. y: (b, 4+C, N) xywh + sınıf skorları. Kutu sayısı döner."""
    import torchvision
    y = y.float()
    b, _, _ = y.shape
    kutu = y[:, :4].transpose(1, 2)
    skor, sinif = y[:, 4:].max(1)
    m = skor > guven
    resim_no = torch.arange(b, device=y.device)[:, None].expand_as(skor)[m]
    kutu, skor, sinif = kutu[m], skor[m], sinif[m]
    xyxy = torch.cat([kutu[:, :2] - kutu[:, 2:] / 2, kutu[:, :2] + kutu[:, 2:] / 2], 1)
    tut = torchvision.ops.batched_nms(xyxy, skor, resim_no * 1000 + sinif, iou)
    return int(tut.numel())


def graf_calistirici(m, x):
    """Ders 0004: ileri geçişi CUDA Graph olarak yakalar; yeniden oynatma fırlatma yükünü kaldırır."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            m(x)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        cikti = m(x)
    cikti = cikti[0] if isinstance(cikti, (list, tuple)) else cikti
    return g.replay, cikti


def olc_model(ad, batchler):
    m = yukle(ad)
    sonuc = {}
    for b in batchler:
        try:
            x = hazirla_resim(b)
            with torch.inference_mode():
                eager = sure_ms(lambda: m(x), tekrar=40)
                oynat, y = graf_calistirici(m, x)
                graf = sure_ms(oynat, tekrar=40)
                nms = sure_ms(lambda: nms_toplu(y), tekrar=40) if ad == "yolo11n" else None
                kutu = nms_toplu(y) if ad == "yolo11n" else None
            sonuc[b] = {"eager": eager, "graf": graf, "nms": nms, "kutu": kutu}
        except torch.OutOfMemoryError:
            print(f"  batch {b}: bellek yetmedi, atlandı")
            break
    del m
    torch.cuda.empty_cache()
    return sonuc



def toplam_tablo(ham, nms_ms_b):
    """Toplam t(b) = CUDA Graph model + NMS + b x ön işlem. Her batch için örnek dizisi, medyan ve p95."""
    tb = {}
    for b, d in ham.items():
        nms = nms_ms_b[b]
        ornek = d["graf"] + nms + b * ON_ISLEM_MS
        tb[b] = {"med": float(np.median(ornek)), "p95": float(np.percentile(ornek, 95)),
                 "ornek": ornek, "graf_med": float(np.median(d["graf"])),
                 "eager_med": float(np.median(d["eager"])), "kutu": d["kutu"],
                 "nms_med": float(np.median(nms))}
    return tb


# ------------------------------------------------------------------ benzetim
def kamera_varis(g, sure_s, sahip):
    """Seçilen kameraların varış zamanları: periyot 1/analiz_fps, rastgele faz, 5 ms titreşim."""
    dizi = []
    for _ in sahip:
        faz = rng.uniform(0, 1 / g.analiz_fps)
        t = faz + np.arange(0, sure_s, 1 / g.analiz_fps)
        dizi.append(t + rng.normal(0, 0.005, len(t)))
    return np.sort(np.concatenate(dizi).clip(min=0))


def servis_fonksiyonu(tb, carpan=1.0):
    bs = sorted(tb)
    med = [tb[b]["med"] for b in bs]
    oran = np.concatenate([tb[b]["ornek"] / tb[b]["med"] for b in bs])

    def f(k):
        return np.interp(k, bs, med) / 1000.0 * carpan * rng.choice(oran)
    return f


def benzet(g, tb, gpu_sayisi, bmax, carpan=1.0, sure_s=60.0):
    """Kameralar GPU'lara bölünür (kamera i -> GPU i mod G). Her GPU tek sunucu: 0020'nin simule()'i."""
    gec = []
    for gi in range(gpu_sayisi):
        sahip = [i for i in range(g.kamera) if i % gpu_sayisi == gi]
        arr = kamera_varis(g, sure_s, sahip)
        l, boyut, _ = simule(arr, bmax, g.bekleme_ms / 1000.0, servis_fonksiyonu(tb, carpan))
        gec.append(l * 1000)
    gec = np.concatenate(gec)
    return {"p50": float(np.percentile(gec, 50)), "p95": float(np.percentile(gec, 95)),
            "p99": float(np.percentile(gec, 99)),
            "gec_oran": float(np.mean(gec > g.gec_kare_ms)), "kare": len(gec), "gec": gec}


# ================================================================== 1. elle örnek
print("=== 1. Elle örnek: kaba hesap, kapasite, kullanılabilirlik, gölge ve kanarya ===")
print(f"python {platform.python_version()}, numpy {np.__version__}, torch {torch.__version__}, "
      f"GPU {torch.cuda.get_device_name(0)}, tohum {SEED}")
print(f"içe aktarılan (Ders 0023 çıktısı): NVDEC {NVDEC_FPS_OLCUM} FPS (1080p H.264, 2 Mb/s, sıfır kopya), "
      f"GPU ön işlem {ON_ISLEM_MS:.2f} ms/kare")

el = Yapilandirma(ad="elle", kamera=100, kamera_fps=20, analiz_fps=4, nvdec_fps_gpu=2000,
                  nvdec_carpan=0.5, hedef_kullanim=0.7)
ek = kaba_hesap(el)
print(f"elle girdi: {el.kamera} kamera, {el.kamera_fps} FPS, analiz {el.analiz_fps} FPS, NVDEC {el.nvdec_fps_gpu} FPS x {el.nvdec_carpan}")
print(f"  kod çözme = {el.kamera} x {el.kamera_fps} = {ek['kod_cozme_fps']} FPS | çıkarım = {el.kamera} x {el.analiz_fps} = {ek['cikarim_fps']} FPS")
print(f"  NV12 kare = {el.genislik} x {el.yukseklik} x 3/2 = {el.genislik * el.yukseklik * 3 // 2} bayt | "
      f"VRAM'e yazılan = {ek['nv12_gb_s']:.3f} GB/s")
print(f"  ağ = {el.kamera} x {el.bit_hizi_mbps} = {ek['ag_mbps']:.0f} Mb/s | model girişi = {ek['model_girisi_gb_s']:.3f} GB/s")
tb_e = {16: {"med": 8.0, "p95": 10.0}}                      # elle örnek için varsayılan tablo (ölçüm değil)
ke = kapasite(el, tb_e)
print(f"  batch 16, t=8,0 ms -> verim = 1000 x 16 / 8,0 = {ke['verim']:.0f} kare/s; kullanılabilir = {ke['verim']:.0f} x {el.hedef_kullanim} = {ke['kullanilabilir']:.0f}")
print(f"  GPU(çıkarım) = ceil({ek['cikarim_fps']} / {ke['kullanilabilir']:.0f}) = {ke['gpu_cikarim']} | "
      f"NVDEC oranı = {ek['kod_cozme_fps']} / {el.nvdec_fps_gpu * el.nvdec_carpan:.0f} = {ke['nvdec_oran']:.3f} -> {ke['gpu_nvdec']}")
print(f"  gerekli = max({ke['gpu_cikarim']}, {ke['gpu_nvdec']}) = {ke['gerekli']} | yedek {el.yedek_gpu} | toplam = {ke['toplam']} | sınır: {ke['sinir']}")
for n_, r_, u_ in ((2, 0, 0.01), (2, 1, 0.01)):
    N_ = n_ + r_
    terimler = [math.comb(N_, k) * u_ ** k * (1 - u_) ** (N_ - k) for k in range(r_ + 1)]
    print(f"  kullanılabilirlik n={n_}, yedek={r_}, u={u_}: terimler {[round(t, 6) for t in terimler]} -> {sum(terimler):.6f} "
          f"| kod: {kullanilabilirlik(n_, r_, u_):.6f}")
print("  aylık kapalı süre: (1 - 0,999) x 730 x 60 = %.1f dk" % ((1 - 0.999) * 730 * 60))
hizmet_ms = 8.0
print(f"  M/M/1 p95 bekleme+hizmet = ln 20 / (mu - lambda) = {math.log(20):.5f} x t_h / (1 - rho); t_h = {hizmet_ms} ms")
for rho_ in (0.5, 0.7, 0.9):
    print(f"    rho {rho_}: {math.log(20):.5f} x {hizmet_ms} / {1 - rho_:.1f} = {math.log(20) * hizmet_ms / (1 - rho_):.1f} ms")
rng_l = np.random.default_rng(SEED)
print("  Lindley benzetimi (M/M/1, 400000 istek): p95 = beklemeyle birlikte hizmet süresi")
for rho_ in (0.5, 0.7, 0.9):
    hz = rng_l.exponential(hizmet_ms, 400000)
    ara = rng_l.exponential(hizmet_ms / rho_, 400000)
    w_ = np.zeros(400000)
    for i_ in range(1, 400000):
        w_[i_] = max(0.0, w_[i_ - 1] + hz[i_ - 1] - ara[i_])
    print(f"    rho {rho_}: benzetim p95 = {np.percentile(w_ + hz, 95):.1f} ms")
# gölge: ek yük oranı; kanarya: etiket sayısı ve süre
f_golge = 0.25
print(f"  gölge: kameraların %{f_golge * 100:.0f}'inin kareleri yeni modele de gider -> çıkarım yükü x{1 + f_golge:.2f}")
z, p_, d_ = 1.645, 0.85, 0.05
n_et = z * z * p_ * (1 - p_) / d_ ** 2
print(f"  kanarya: n = z^2 p(1-p)/d^2 = {z * z:.3f} x {p_ * (1 - p_):.4f} / {d_ ** 2:.4f} = {n_et:.1f} -> {math.ceil(n_et)} etiket")

# ================================================================== 2. model gecikmesi (GPU)
print("\n=== 2. YOLO11n ve YOLO11m: batch başına gecikme (FP16, 640x640, tek GPU akışı) ===")
BATCHLER = [1, 2, 4, 8, 16, 32]
serbest0 = torch.cuda.mem_get_info()[0] / 2 ** 30
print(f"GPU boş bellek (başlangıç): {serbest0:.1f} GiB; canlı uygulama GPU'yu aynı anda kullanır -> gürültü payı var")
t0 = time.time()
ham = {ad: olc_model(ad, BATCHLER) for ad in ("yolo11n", "yolo11m")}
nms_b = {b: ham["yolo11n"][b]["nms"] for b in ham["yolo11n"]}
TB = {}
for ad in ham:
    ham_ad = {b: d for b, d in ham[ad].items() if b in nms_b}
    TB[ad] = toplam_tablo(ham_ad, nms_b)
tepe = torch.cuda.max_memory_allocated() / 2 ** 20
print(f"ölçüm süresi {time.time() - t0:.0f} sn; tepe torch belleği {tepe:.0f} MiB; 40 tekrar, 6 ısınma")
print(f"yolo11n NMS sonrası kutu sayısı (bus.jpg, batch içinde b kez): {[(b, d['kutu']) for b, d in TB['yolo11n'].items()]}")
for ad in TB:
    print(f"{ad}: t(b) = CUDA Graph model + NMS + b x {ON_ISLEM_MS:.2f} ms ön işlem (ms)")
    print("  batch  eager_med  graf_med  nms_med  toplam_med  toplam_p95  kare/s(med)")
    for b, d in TB[ad].items():
        print(f"  {b:5d}  {d['eager_med']:9.2f}  {d['graf_med']:8.2f}  {d['nms_med']:7.2f}  {d['med']:10.2f}  {d['p95']:10.2f}  {1000 * b / d['med']:11.0f}")
print("Not: m modelinde NMS süresi n modelinden alındı (m ağırlıksız yapılandırmadan kuruldu; çıktısı anlamsız olduğundan NMS ölçülmedi). "
      "Gecikme ağırlık değerlerine bağlı değildir.")

# ================================================================== 3. kapasite tablosu
print("\n=== 3. Kapasite tablosu: 200 kamera, 25 FPS; SLO p95 <= 200 ms, bekleme 20 ms, kullanım tavanı 0,7 ===")
print("NVDEC hızı: 0023 ölçümü x çarpan; 720p satırında hız piksel sayısıyla ters orantılı varsayıldı (ölçülmedi).")
print("model     çözünürlük  NVDEC çarp.  analiz FPS  batch  verim kare/s  GPU çıkarım  NVDEC oranı  GPU kod çözme  gerekli  sınır")
satirlar = []
SECENEK = ((1920, 1080, 1.0), (1920, 1080, 0.5), (1280, 720, 0.5))
for ad in ("yolo11n", "yolo11m"):
    for afps in (1, 5, 10, 25):
        for (w_, h_, cp) in SECENEK:
            gg = Yapilandirma(model=ad, analiz_fps=afps, nvdec_carpan=cp, genislik=w_, yukseklik=h_)
            kk = kapasite(gg, TB[ad])
            satirlar.append((ad, afps, (w_, h_, cp), kk))
            print(f"{ad:8s}  {w_}x{h_:<5d}  {cp:11.2f}  {afps:10d}  {kk['batch']:5d}  {kk['verim']:12.0f}  {kk['gpu_cikarim']:11d}  "
                  f"{kk['nvdec_oran']:11.2f}  {kk['gpu_nvdec']:13d}  {kk['gerekli']:7d}  {kk['sinir']}")

# ================================================================== 4. seçilen tasarım
print("\n=== 4. Seçilen tasarım: yolo11n, analiz 5 FPS, NVDEC çarpanı 0,5, N+1 ===")
PLAN = Yapilandirma(ad="plan")
k = kaba_hesap(PLAN)
c = kapasite(PLAN, TB[PLAN.model])
print(f"kod çözme {k['kod_cozme_fps']} FPS | çıkarım {k['cikarim_fps']} FPS | ağ girişi {k['ag_mbps']:.0f} Mb/s ({k['ag_tb_gun']:.2f} TB/gün)")
print(f"NV12 VRAM yazımı {k['nv12_gb_s']:.2f} GB/s (CPU'ya inerse PCIe'den iki geçiş; Ders 0023 sıfır kopya) | model girişi {k['model_girisi_gb_s']:.2f} GB/s")
print(f"seçilen batch {c['batch']} (p95 {TB[PLAN.model][c['batch']]['p95']:.1f} ms + bekleme {PLAN.bekleme_ms:.0f} ms <= {PLAN.slo_p95_ms:.0f} ms); "
      f"doyma verimi {c['verim']:.0f} kare/s; kullanılabilir {c['kullanilabilir']:.0f} kare/s")
print(f"GPU çıkarım {c['gpu_cikarim']} | NVDEC oranı {c['nvdec_oran']:.2f} -> {c['gpu_nvdec']} | gerekli {c['gerekli']} | "
      f"yedek {PLAN.yedek_gpu} | toplam {c['toplam']} | sınır: {c['sinir']}")
print(f"GPU-saat/ay = {c['toplam']} x 730 = {c['gpu_saat_ay']:.0f}; maliyet = {c['maliyet_ay']:.0f} birim "
      f"(fiyat {PLAN.gpu_saat_fiyat} birim/GPU-saat, varsayım); kamera başına {c['maliyet_ay'] / PLAN.kamera:.2f} birim/ay")
for r in (0, 1, 2):
    print(f"kullanılabilirlik n={c['gerekli']}, yedek={r}, u={PLAN.gpu_ariza}: {kullanilabilirlik(c['gerekli'], r, PLAN.gpu_ariza):.6f}")
hedef_ok = [r for r in (0, 1, 2) if kullanilabilirlik(c['gerekli'], r, PLAN.gpu_ariza) >= PLAN.slo_kullanilabilirlik]
print(f"hedef {PLAN.slo_kullanilabilirlik}: ilk yeterli yedek sayısı = {hedef_ok[0] if hedef_ok else 'yok (yedek>2)'}")
# kenar ve merkez
olay_kb, olay_dk = 50.0, 1.0
kenar_mbps = PLAN.kamera * olay_kb * 8 / 1000 / (olay_dk * 60)
print(f"iş bölümü: tüm video merkeze: {k['ag_mbps']:.0f} Mb/s sürekli | yalnız olay (1 olay/kamera/dk, {olay_kb:.0f} KB kesit, varsayım): {kenar_mbps:.2f} Mb/s")
print(f"  oran = {k['ag_mbps'] / kenar_mbps:.0f}x")

# ================================================================== 5. benzetim
print("\n=== 5. Benzetim (60 sn, kameralar GPU'lara bölünür; dinamik batch: Ders 0020 simule()) ===")
print("senaryo                                    GPU  batch  kare     p50 ms   p95 ms   p99 ms   geç kare (>500 ms)  SLO")
bmax = c["batch"]
G = c["toplam"]
sen = [("plan (N+yedek)", G, 1.0, bmax), ("bir GPU arızalı (yedek devrede)", G - 1, 1.0, bmax),
       ("yedeksiz: yalnız gerekli GPU", c["gerekli"], 1.0, bmax)]
sonuc5 = {}
for ad, gs, cr, bm in sen:
    r5 = benzet(PLAN, TB[PLAN.model], gs, bm, cr)
    ok = r5["p95"] <= PLAN.slo_p95_ms and r5["gec_oran"] <= PLAN.slo_kayip
    sonuc5[ad] = r5
    print(f"{ad:42s}  {gs:3d}  {bm:5d}  {r5['kare']:5d}  {r5['p50']:7.1f}  {r5['p95']:7.1f}  {r5['p99']:7.1f}  "
          f"{100 * r5['gec_oran']:17.2f} %  {'geçti' if ok else 'KALDI'}")
print("model gerilemesi taraması: çıkarım gecikmesi x f; tek GPU, kamera payı = ceil(200 / toplam GPU)")
print("  f      p50 ms   p95 ms   p99 ms   geç kare   SLO     GPU yükü")
for cr in (1.0, 2.0, 4.0, 8.0, 16.0, 32.0):
    kam1 = math.ceil(PLAN.kamera / G)
    g1 = dataclasses.replace(PLAN, kamera=kam1)
    r5 = benzet(g1, TB[PLAN.model], 1, bmax, cr, sure_s=30.0)
    ok = r5["p95"] <= PLAN.slo_p95_ms and r5["gec_oran"] <= PLAN.slo_kayip
    bs_ = sorted(TB[PLAN.model])
    t_b = np.interp(bmax, bs_, [TB[PLAN.model][b_]["med"] for b_ in bs_])
    yuk = kam1 * PLAN.analiz_fps * t_b / bmax * cr / 1000
    print(f"  {cr:4.1f}  {r5['p50']:7.1f}  {r5['p95']:7.1f}  {r5['p99']:7.1f}  {100 * r5['gec_oran']:7.2f} %  {'geçti' if ok else 'KALDI':6s}  {yuk:.2f} ({kam1} kamera)")
# çıkarımı sınırlayan bir koşul: m modeli, her kareyi analiz (25 FPS), az GPU
print("çıkarımın sınır olduğu karşı örnek: yolo11m, analiz 25 FPS (her kare), NVDEC çarpanı 1,0")
gm = Yapilandirma(ad="m25", model="yolo11m", analiz_fps=25, nvdec_carpan=1.0)
cm = kapasite(gm, TB["yolo11m"])
print(f"  batch {cm['batch']}, verim {cm['verim']:.0f} kare/s, GPU çıkarım {cm['gpu_cikarim']}, GPU kod çözme {cm['gpu_nvdec']}, sınır: {cm['sinir']}")
for gs in (cm["gpu_cikarim"] - 1, cm["gpu_cikarim"]):
    if gs < 1:
        continue
    r5 = benzet(gm, TB["yolo11m"], gs, cm["batch"], 1.0, sure_s=20.0)
    print(f"  GPU {gs}: p95 {r5['p95']:.1f} ms, geç kare {100 * r5['gec_oran']:.2f} % ({r5['kare']} kare)")
print("Not: benzetim kuyruğu sınırsızdır; aşırı yükte geç kareler atılsaydı gecikme ve yük daha az büyürdü (geç kare oranı üst sınırdır).")

# ================================================================== 6. gölge ve kanarya
print("\n=== 6. Gölge ve kanarya sayıları (hesap) ===")
golge_cikarim = k["cikarim_fps"] * (1 + f_golge)
golge_gpu = math.ceil(golge_cikarim / c["kullanilabilir"])
print(f"gölge: kameraların %{f_golge * 100:.0f}'i -> çıkarım {k['cikarim_fps']} -> {golge_cikarim:.0f} kare/s; "
      f"GPU çıkarım {c['gpu_cikarim']} -> {golge_gpu}; kod çözme değişmez (aynı kare iki modele gider)")
kan_kamera = 10
kan_fps = kan_kamera * PLAN.analiz_fps
ornek_orani = 1 / 100
for delta in (0.05, 0.02):
    n_l = math.ceil(z * z * p_ * (1 - p_) / delta ** 2)
    sure_dk = n_l / ornek_orani / kan_fps / 60
    print(f"kanarya: {kan_kamera} kamera x {PLAN.analiz_fps} FPS = {kan_fps} kare/s; düşüş {delta}: {n_l} etiket; "
          f"1/{round(1 / ornek_orani)} örnekleme (varsayım) -> {sure_dk:.1f} dk")

# ================================================================== 7. yapılandırma borcu
print("\n=== 7. Yapılandırma borcu: doğrulama ve fark ===")
for ad_, kwargs in (("analiz_fps > kamera_fps", dict(analiz_fps=30)), ("hedef_kullanim = 0,95", dict(hedef_kullanim=0.95)),
                    ("slo_p95 >= geç kare", dict(slo_p95_ms=600.0)), ("bilinmeyen model", dict(model="yolo11x"))):
    try:
        Yapilandirma(**kwargs)
        print(f"  {ad_}: KABUL (beklenmedik)")
    except AssertionError as e:
        print(f"  {ad_}: reddedildi ({e})")
alt = dataclasses.replace(PLAN, ad="alt_akis", genislik=1280, yukseklik=720)
print("  fark(plan, alt_akis):", fark(PLAN, alt))
ca = kapasite(alt, TB[alt.model])
print(f"  alt_akis (720p; doğruluk etkisi ölçülmedi): batch {ca['batch']}, GPU çıkarım {ca['gpu_cikarim']}, GPU kod çözme {ca['gpu_nvdec']}, toplam {ca['toplam']}, "
      f"GPU-saat/ay {ca['gpu_saat_ay']:.0f}")

# ================================================================== grafikler
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
for ad, renk in (("yolo11n", "#1f5fbf"), ("yolo11m", "#c2571a")):
    bs = sorted(TB[ad])
    ax[0].plot(bs, [TB[ad][b]["med"] for b in bs], "o-", color=renk, label=f"{ad} medyan")
    ax[0].plot(bs, [TB[ad][b]["p95"] for b in bs], "--", color=renk, alpha=0.6, label=f"{ad} p95")
    ax[1].plot(bs, [1000 * b / TB[ad][b]["med"] for b in bs], "o-", color=renk, label=ad)
ax[0].axhline(PLAN.slo_p95_ms - PLAN.bekleme_ms, color="gray", ls=":", label="SLO - bekleme")
ax[0].set_xscale("log", base=2); ax[0].set_yscale("log"); ax[0].set_xlabel("batch b"); ax[0].set_ylabel("t(b) ms")
ax[0].set_title("Toplam gecikme: model + NMS + ön işlem"); ax[0].legend(fontsize=7)
ax[1].set_xscale("log", base=2); ax[1].set_xlabel("batch b"); ax[1].set_ylabel("kare/s (doyma)")
ax[1].set_title("Batch verimi"); ax[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig(CIKTI / "0031_batch_verim.png", dpi=130); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
afp = [1, 5, 10, 25]
for ad, ls in (("yolo11n", "-"), ("yolo11m", "--")):
    for sec, renk in zip(SECENEK, ("#1a7f37", "#c2571a", "#7a3fb5")):
        ys = [kk["gerekli"] for (a_, af_, s_, kk) in satirlar if a_ == ad and s_ == sec]
        ax[0].plot(afp, ys, ls, marker="o", color=renk, label=f"{ad}, {sec[0]}x{sec[1]}, NVDEC x{sec[2]}")
ax[0].set_xlabel("analiz FPS (kamera başına)"); ax[0].set_ylabel("gerekli GPU (yedeksiz)")
ax[0].set_xscale("log"); ax[0].set_title("Kapasite: kod çözme ya da çıkarım sınırı"); ax[0].legend(fontsize=6)
for ad, r5 in sonuc5.items():
    ax[1].hist(np.clip(r5["gec"], 0, 400), bins=60, histtype="step", label=ad.split(":")[0][:28], density=True)
ax[1].axvline(PLAN.slo_p95_ms, color="gray", ls=":")
ax[1].set_xlabel("kare gecikmesi ms (400'e kırpıldı)"); ax[1].set_ylabel("yoğunluk"); ax[1].set_title("Benzetim: gecikme dağılımı")
ax[1].legend(fontsize=6)
plt.tight_layout(); plt.savefig(CIKTI / "0031_kapasite_benzetim.png", dpi=130); plt.close()

# ================================================================== 8. tasarım özeti
print("\n=== 8. Tasarım özeti ===")
pl = sonuc5["plan (N+yedek)"]
print(f"tesis: {PLAN.kamera} IP kamera, {PLAN.kamera_fps} FPS, {PLAN.genislik}x{PLAN.yukseklik}; analiz {PLAN.analiz_fps} FPS; model {PLAN.model} FP16")
print(f"SLO (hedef, varsayım): p95 <= {PLAN.slo_p95_ms:.0f} ms; kare kaybı <= %{PLAN.slo_kayip * 100:.0f}; kullanılabilirlik >= {PLAN.slo_kullanilabilirlik}")
print(f"ölçülen (benzetim, plan): p95 {pl['p95']:.1f} ms; geç kare %{100 * pl['gec_oran']:.2f}")
print(f"donanım: {c['toplam']} GPU ({c['gerekli']} gerekli + {PLAN.yedek_gpu} yedek); sınır: {c['sinir']}; GPU-saat/ay {c['gpu_saat_ay']:.0f}")
print(f"ağ: merkeze yalnız olay {kenar_mbps:.2f} Mb/s (tüm video {k['ag_mbps']:.0f} Mb/s olurdu)")
print("grafikler: kod/cikti/0031_batch_verim.png, kod/cikti/0031_kapasite_benzetim.png")
```

Çıktı (`asama-8/kod/cikti/0031_cikti.txt`, tek çalıştırma; dosyadaki gerçek çıktıdır). Ultralytics'in ayar uyarısı da dosyada olduğu için burada durur.

```

=== 1. Elle örnek: kaba hesap, kapasite, kullanılabilirlik, gölge ve kanarya ===
python 3.12.10, numpy 2.4.6, torch 2.15.0+cu132, GPU NVIDIA GeForce RTX 5070 Ti, tohum 31
içe aktarılan (Ders 0023 çıktısı): NVDEC 2750 FPS (1080p H.264, 2 Mb/s, sıfır kopya), GPU ön işlem 0.40 ms/kare
elle girdi: 100 kamera, 20 FPS, analiz 4 FPS, NVDEC 2000 FPS x 0.5
  kod çözme = 100 x 20 = 2000 FPS | çıkarım = 100 x 4 = 400 FPS
  NV12 kare = 1920 x 1080 x 3/2 = 3110400 bayt | VRAM'e yazılan = 6.221 GB/s
  ağ = 100 x 4.0 = 400 Mb/s | model girişi = 0.492 GB/s
  batch 16, t=8,0 ms -> verim = 1000 x 16 / 8,0 = 2000 kare/s; kullanılabilir = 2000 x 0.7 = 1400
  GPU(çıkarım) = ceil(400 / 1400) = 1 | NVDEC oranı = 2000 / 1000 = 2.000 -> 2
  gerekli = max(1, 2) = 2 | yedek 1 | toplam = 3 | sınır: kod çözme
  kullanılabilirlik n=2, yedek=0, u=0.01: terimler [0.9801] -> 0.980100 | kod: 0.980100
  kullanılabilirlik n=2, yedek=1, u=0.01: terimler [0.970299, 0.029403] -> 0.999702 | kod: 0.999702
  aylık kapalı süre: (1 - 0,999) x 730 x 60 = 43.8 dk
  M/M/1 p95 bekleme+hizmet = ln 20 / (mu - lambda) = 2.99573 x t_h / (1 - rho); t_h = 8.0 ms
    rho 0.5: 2.99573 x 8.0 / 0.5 = 47.9 ms
    rho 0.7: 2.99573 x 8.0 / 0.3 = 79.9 ms
    rho 0.9: 2.99573 x 8.0 / 0.1 = 239.7 ms
  Lindley benzetimi (M/M/1, 400000 istek): p95 = beklemeyle birlikte hizmet süresi
    rho 0.5: benzetim p95 = 48.1 ms
    rho 0.7: benzetim p95 = 79.7 ms
    rho 0.9: benzetim p95 = 225.5 ms
  gölge: kameraların %25'inin kareleri yeni modele de gider -> çıkarım yükü x1.25
  kanarya: n = z^2 p(1-p)/d^2 = 2.706 x 0.1275 / 0.0025 = 138.0 -> 139 etiket

=== 2. YOLO11n ve YOLO11m: batch başına gecikme (FP16, 640x640, tek GPU akışı) ===
GPU boş bellek (başlangıç): 14.7 GiB; canlı uygulama GPU'yu aynı anda kullanır -> gürültü payı var
WARNING Ultralytics settings updated to the latest schema. Existing values were preserved where possible. 
View Ultralytics Settings with 'yolo settings' or at 'C:\Users\MSI\AppData\Roaming\Ultralytics\settings.json'
Update Settings with 'yolo settings key=value', i.e. 'yolo settings runs_dir=path/to/dir'. For help see https://docs.ultralytics.com/usage/settings
ölçüm süresi 45 sn; tepe torch belleği 2036 MiB; 40 tekrar, 6 ısınma
yolo11n NMS sonrası kutu sayısı (bus.jpg, batch içinde b kez): [(1, 5), (2, 10), (4, 20), (8, 40), (16, 80), (32, 160)]
yolo11n: t(b) = CUDA Graph model + NMS + b x 0.40 ms ön işlem (ms)
  batch  eager_med  graf_med  nms_med  toplam_med  toplam_p95  kare/s(med)
      1      18.06      1.41     1.08        2.89        6.60          346
      2      13.30      1.76     1.08        3.89        6.33          515
      4      16.51      2.52     1.22        5.48       10.06          730
      8      14.86      4.08     0.84        8.38       12.72          955
     16      17.62      9.53     1.14       17.38       20.41          921
     32      27.48     21.69     1.25       36.58       41.60          875
yolo11m: t(b) = CUDA Graph model + NMS + b x 0.40 ms ön işlem (ms)
  batch  eager_med  graf_med  nms_med  toplam_med  toplam_p95  kare/s(med)
      1      26.66      3.55     1.08        5.28        8.39          189
      2      26.12      5.65     1.08        8.12       13.42          246
      4      25.00     12.49     1.22       15.44       18.60          259
      8      33.98     24.72     0.84       29.54       34.44          271
     16      55.67     50.43     1.14       57.99       64.22          276
     32     111.19    113.33     1.25      128.03      137.54          250
Not: m modelinde NMS süresi n modelinden alındı (m ağırlıksız yapılandırmadan kuruldu; çıktısı anlamsız olduğundan NMS ölçülmedi). Gecikme ağırlık değerlerine bağlı değildir.

=== 3. Kapasite tablosu: 200 kamera, 25 FPS; SLO p95 <= 200 ms, bekleme 20 ms, kullanım tavanı 0,7 ===
NVDEC hızı: 0023 ölçümü x çarpan; 720p satırında hız piksel sayısıyla ters orantılı varsayıldı (ölçülmedi).
model     çözünürlük  NVDEC çarp.  analiz FPS  batch  verim kare/s  GPU çıkarım  NVDEC oranı  GPU kod çözme  gerekli  sınır
yolo11n   1920x1080          1.00           1     32           875            1         1.82              2        2  kod çözme
yolo11n   1920x1080          0.50           1     32           875            1         3.64              4        4  kod çözme
yolo11n   1280x720           0.50           1     32           875            1         1.62              2        2  kod çözme
yolo11n   1920x1080          1.00           5     32           875            2         1.82              2        2  kod çözme
yolo11n   1920x1080          0.50           5     32           875            2         3.64              4        4  kod çözme
yolo11n   1280x720           0.50           5     32           875            2         1.62              2        2  kod çözme
yolo11n   1920x1080          1.00          10     32           875            4         1.82              2        4  çıkarım
yolo11n   1920x1080          0.50          10     32           875            4         3.64              4        4  kod çözme
yolo11n   1280x720           0.50          10     32           875            4         1.62              2        4  çıkarım
yolo11n   1920x1080          1.00          25     32           875            9         1.82              2        9  çıkarım
yolo11n   1920x1080          0.50          25     32           875            9         3.64              4        9  çıkarım
yolo11n   1280x720           0.50          25     32           875            9         1.62              2        9  çıkarım
yolo11m   1920x1080          1.00           1     32           250            2         1.82              2        2  kod çözme
yolo11m   1920x1080          0.50           1     32           250            2         3.64              4        4  kod çözme
yolo11m   1280x720           0.50           1     32           250            2         1.62              2        2  kod çözme
yolo11m   1920x1080          1.00           5     32           250            6         1.82              2        6  çıkarım
yolo11m   1920x1080          0.50           5     32           250            6         3.64              4        6  çıkarım
yolo11m   1280x720           0.50           5     32           250            6         1.62              2        6  çıkarım
yolo11m   1920x1080          1.00          10     32           250           12         1.82              2       12  çıkarım
yolo11m   1920x1080          0.50          10     32           250           12         3.64              4       12  çıkarım
yolo11m   1280x720           0.50          10     32           250           12         1.62              2       12  çıkarım
yolo11m   1920x1080          1.00          25     32           250           29         1.82              2       29  çıkarım
yolo11m   1920x1080          0.50          25     32           250           29         3.64              4       29  çıkarım
yolo11m   1280x720           0.50          25     32           250           29         1.62              2       29  çıkarım

=== 4. Seçilen tasarım: yolo11n, analiz 5 FPS, NVDEC çarpanı 0,5, N+1 ===
kod çözme 5000 FPS | çıkarım 1000 FPS | ağ girişi 800 Mb/s (8.64 TB/gün)
NV12 VRAM yazımı 15.55 GB/s (CPU'ya inerse PCIe'den iki geçiş; Ders 0023 sıfır kopya) | model girişi 1.23 GB/s
seçilen batch 32 (p95 41.6 ms + bekleme 20 ms <= 200 ms); doyma verimi 875 kare/s; kullanılabilir 612 kare/s
GPU çıkarım 2 | NVDEC oranı 3.64 -> 4 | gerekli 4 | yedek 1 | toplam 5 | sınır: kod çözme
GPU-saat/ay = 5 x 730 = 3650; maliyet = 3650 birim (fiyat 1.0 birim/GPU-saat, varsayım); kamera başına 18.25 birim/ay
kullanılabilirlik n=4, yedek=0, u=0.01: 0.960596
kullanılabilirlik n=4, yedek=1, u=0.01: 0.999020
kullanılabilirlik n=4, yedek=2, u=0.01: 0.999980
hedef 0.999: ilk yeterli yedek sayısı = 1
iş bölümü: tüm video merkeze: 800 Mb/s sürekli | yalnız olay (1 olay/kamera/dk, 50 KB kesit, varsayım): 1.33 Mb/s
  oran = 600x

=== 5. Benzetim (60 sn, kameralar GPU'lara bölünür; dinamik batch: Ders 0020 simule()) ===
senaryo                                    GPU  batch  kare     p50 ms   p95 ms   p99 ms   geç kare (>500 ms)  SLO
plan (N+yedek)                                5     32  60000     20.1     29.0     32.8               0.00 %  geçti
bir GPU arızalı (yedek devrede)               4     32  60000     20.5     30.2     35.4               0.00 %  geçti
yedeksiz: yalnız gerekli GPU                  4     32  60000     20.7     30.3     35.2               0.00 %  geçti
model gerilemesi taraması: çıkarım gecikmesi x f; tek GPU, kamera payı = ceil(200 / toplam GPU)
  f      p50 ms   p95 ms   p99 ms   geç kare   SLO     GPU yükü
   1.0     20.0     28.4     32.6     0.00 %  geçti   0.23 (40 kamera)
   2.0     26.5     38.1     46.1     0.00 %  geçti   0.46 (40 kamera)
   4.0     63.2    228.6    311.6     0.00 %  KALDI   0.91 (40 kamera)
   8.0  14429.3  27903.4  29184.5    98.92 %  KALDI   1.83 (40 kamera)
  16.0  44141.9  86397.6  89600.8    99.65 %  KALDI   3.66 (40 kamera)
  32.0  109015.8  204425.8  212885.3    99.90 %  KALDI   7.32 (40 kamera)
çıkarımın sınır olduğu karşı örnek: yolo11m, analiz 25 FPS (her kare), NVDEC çarpanı 1,0
  batch 32, verim 250 kare/s, GPU çıkarım 29, GPU kod çözme 2, sınır: çıkarım
  GPU 28: p95 44.8 ms, geç kare 0.00 % (100000 kare)
  GPU 29: p95 44.9 ms, geç kare 0.00 % (100000 kare)
Not: benzetim kuyruğu sınırsızdır; aşırı yükte geç kareler atılsaydı gecikme ve yük daha az büyürdü (geç kare oranı üst sınırdır).

=== 6. Gölge ve kanarya sayıları (hesap) ===
gölge: kameraların %25'i -> çıkarım 1000 -> 1250 kare/s; GPU çıkarım 2 -> 3; kod çözme değişmez (aynı kare iki modele gider)
kanarya: 10 kamera x 5 FPS = 50 kare/s; düşüş 0.05: 139 etiket; 1/100 örnekleme (varsayım) -> 4.6 dk
kanarya: 10 kamera x 5 FPS = 50 kare/s; düşüş 0.02: 863 etiket; 1/100 örnekleme (varsayım) -> 28.8 dk

=== 7. Yapılandırma borcu: doğrulama ve fark ===
  analiz_fps > kamera_fps: reddedildi (FPS sırası)
  hedef_kullanim = 0,95: reddedildi (hedef kullanım (0, 0,9])
  slo_p95 >= geç kare: reddedildi (SLO p95 geç-kare eşiğinden küçük olmalı)
  bilinmeyen model: reddedildi (bilinmeyen model)
  fark(plan, alt_akis): {'ad': ('plan', 'alt_akis'), 'genislik': (1920, 1280), 'yukseklik': (1080, 720)}
  alt_akis (720p; doğruluk etkisi ölçülmedi): batch 32, GPU çıkarım 2, GPU kod çözme 2, toplam 3, GPU-saat/ay 2190

=== 8. Tasarım özeti ===
tesis: 200 IP kamera, 25 FPS, 1920x1080; analiz 5 FPS; model yolo11n FP16
SLO (hedef, varsayım): p95 <= 200 ms; kare kaybı <= %1; kullanılabilirlik >= 0.999
ölçülen (benzetim, plan): p95 29.0 ms; geç kare %0.00
donanım: 5 GPU (4 gerekli + 1 yedek); sınır: kod çözme; GPU-saat/ay 3650
ağ: merkeze yalnız olay 1.33 Mb/s (tüm video 800 Mb/s olurdu)
grafikler: kod/cikti/0031_batch_verim.png, kod/cikti/0031_kapasite_benzetim.png
```

![YOLO11n ve YOLO11m için batch başına toplam gecikme (medyan ve p95) ve batch verimi](gorsel/k4-sek-04.png)

*Şekil 4. Batch başına toplam gecikme (sol; log ekseni; kesikli çizgi p95) ve verim (sağ). YOLO11n verimi batch 8'de 955 kare/s ile doruğa çıkar; 16'da 921, 32'de 875'e düşer. Bu fark ölçüm gürültüsü sınırındadır (canlı uygulama aynı GPU'yu paylaşıyor).*

![Analiz FPS'e göre gerekli GPU sayısı ve benzetilmiş kare gecikmesi dağılımı](gorsel/k4-sek-05.png)

*Şekil 5. Sol: analiz FPS arttıkça gereken GPU sayısı. Düşük FPS'te kod çözme belirler (yatay kısım), yüksek FPS'te çıkarım belirler. Sağ: plan, bir GPU arızalı ve yedeksiz senaryoların gecikme dağılımı; üçü de 200 ms'lik SLO çizgisinin çok solundadır.*

#### Çıktıyı okuma

**Bölüm 1 (elle örnek).** Her satır Elle örnek bölümündeki hesapla aynıdır: kod çözme 2000, çıkarım 400, VRAM yazımı 6,221 GB/s, gerekli 2 GPU (kod çözme sınırı), toplam 3. Kullanılabilirlik 0,980100 (yedeksiz) ve 0,999702 (bir yedek); iki sütun (elle terimler ve kod) aynı. M/M/1 formülü 47,9; 79,9; 239,7 ms verir. Lindley benzetimi 48,1; 79,7; 225,5 ms verir. İlk ikisi uyuşur. *ρ* = 0,9'da benzetim formülden %6 düşüktür; bu uç yükte 400 000 isteklik tek koşunun varyansıdır, bunu ayrıca ölçmedik.

**Bölüm 2 (model gecikmesi).** Bu ölçüm tek koşu, 40 tekrardır; *GPU'yu canlı uygulama paylaşıyor*, bu yüzden p95 sütunu gürültülüdür ve dersteki sayılar bu makinenin bu andaki durumudur. Üç bulgu var. (1) Eager (Python) çalıştırma küçük modelde fırlatma yüküyle sınırlıdır: YOLO11n batch 1'de eager 18,06 ms, CUDA Graph 1,41 ms (12,8 kat); batch 32'de 27,48 ve 21,69 ms (1,27 kat). Batch büyüdükçe GPU hesabı baskın olur ve fark kapanır. Kapasite hesabı için dağıtımda gerçekten kullanılacak yolu ölçmek gerekir; burada CUDA Graph (Ders 0004). (2) NMS tek `batched_nms` çağrısıyla batch başına yaklaşık 1 ms'dir (0,84-1,25 ms); kutu sayısı *b* ile doğrusal artar (5, 10, 20, ... 160) çünkü aynı görüntü yinelenmiştir. (3) YOLO11m, n'den batch 16'da 5,3 kat yavaştır (50,43 ve 9,53 ms graf); verimi 276 kare/s'ye doyar, n ise 955'e. NMS'yi m için ölçmedik; n'in NMS süresi alındı.

**Bölüm 3 (kapasite tablosu).** Seçilen batch hep 32'dir: kural "bütçeye sığan en büyük batch"tir ve en büyük aday 32'dir (p95 41,6 ms + 20 ms bekleme, 200 ms'nin çok altı). Sınır sütunu önemli: analiz 1 ve 5 FPS'te kod çözme belirler (1080p, çarpan 0,5: 4 GPU); 10 FPS'te iki sınır eşitlenir (4); 25 FPS'te çıkarım belirler (9 GPU). Aynı 5 FPS satırında çarpan 1,0 iki GPU, çarpan 0,5 dört GPU verir: bu, ölçülmemiş çarpanın tasarımı iki kat oynattığını gösterir. 720p satırı 1,62 NVDEC oranı verir (piksel ters orantı *varsayımıyla*; ölçülmedi).

**Bölüm 4 (seçilen tasarım).** Kod çözme 5000 FPS, çıkarım 1000 FPS; ağ 800 Mb/s (8,64 TB/gün); VRAM'e 15,55 GB/s yazılır. Bu hız CPU'ya inseydi PCIe'den iki geçiş ve iki eşitleme demekti; sıfır kopya bu yüzden şarttır. Çıkarım için 2 GPU yeter (1000/612 = 1,63), NVDEC için 4 gerekir (5000/1375 = 3,64). Gerekli 4 + 1 yedek = 5 GPU; 3650 GPU-saat/ay. Kullanılabilirlik *u* = 0,01: yedeksiz 0,960596; bir yedek 0,999020; iki yedek 0,999980. Hedef 0,999 bir yedekle *çok az farkla* geçilir (Hata 5). Kenar kararı: 800 Mb/s yerine 1,33 Mb/s, oran 600.

**Bölüm 5 (benzetim).** Plan, bir GPU arızalı ve yedeksiz senaryoların üçü de geçer: p95 29,0; 30,2; 30,3 ms. p50 yaklaşık 20 ms'dir ve nedeni bekleme penceresidir: GPU başına 40 kamera × 5 FPS = 200 kare/s gelir; batch 32'nin dolması 160 ms sürer, bu yüzden her batch 20 ms dolunca gider (batch küçük kalır). Gecikmenin büyük kısmı kuyruk beklemesidir, model değil. Model gerilemesi taraması: tek GPU'da yük 0,23*f*; *f* = 2 için yük 0,46, p95 38,1 ms, geçer. *f* = 4 için yük 0,91: p95 228,6 ms, SLO *kalır*, ama 500 ms'yi aşan kare oranı hâlâ %0,00. *f* = 8 için yük 1,83 (birden büyük): kuyruk sınırsız büyür, p50 14 429 ms, geç kare %98,9. Yani p95 SLO'su, kayıp oranından önce alarm verir. Karşı örnek (YOLO11m, her kare analiz): çıkarım sınırı, 29 GPU; 28 ve 29 GPU'da p95 44,8 ve 44,9 ms. Not: benzetim kuyruğu sınırsızdır; aşırı yükte p50 ve geç kare oranı gerçek bir sınırlı kuyruktan kötüdür.

**Bölüm 6 (gölge ve kanarya).** Gölge yükü 1000 kare/s'den 1250'ye çıkarır; GPU çıkarım 2'den 3'e geçer (1250/612 = 2,04; tavan işlevi küçük bir artışı bir tam GPU'ya çevirir). Kod çözme değişmez. Kanarya: 139 etiket için 4,6 dakika, 863 etiket için 28,8 dakika (1/100 örnekleme varsayımıyla; 10 kamera × 5 FPS = 50 kare/s). Bu etiket sayıları güven sınırı genişliğine aittir; düşüşü %80 güçle yakalamak için 316 ve 1972 etiket gerekir (süre 10,5 ve 65,7 dakika; kodda yok, elle hesap). Karar için güçlü sayı esastır.

**Bölüm 7 (yapılandırma).** Dört geçersiz yapılandırma kurulurken reddedilir (analiz FPS kamera FPS'ten büyük; kullanım 0,95; SLO p95 geç-kare eşiğinden büyük; bilinmeyen model). Plan ile 720p alt akış arasındaki fark tek satırdır: `genislik` ve `yukseklik`. Alt akışla toplam 3 GPU (2190 GPU-saat/ay); ama 720p'nin doğruluğa etkisi ölçülmedi, bu sayı bir *hipotezdir*, karar değil.

**Sınırlar.** (1) Model gecikmesi tek GPU, tek koşu, canlı uygulamayla paylaşımlı; mutlak sayılar başka makinede değişir, oranlar (eager/graf, n/m) daha dayanıklıdır. (2) NVDEC hızı Ders 0023'ten (sentetik 2 Mb/s) alındı; çarpan ve piksel ters orantısı varsayımdır. GPU'daki NVDEC birim sayısını ölçmedik ve veri sayfasından doğrulamadık; "NVDEC oranı" GPU eşdeğeridir. (3) SLO, *u*, fiyat, olay hızı ve etiket örnekleme oranı varsayımdır. (4) Benzetim kameraları GPU'lara sabit böler, kuyruğu sınırsız tutar, kare varışını düzenli (5 ms titreşimli) üretir; gerçek ağ patlamaları (kamera yeniden bağlanması) yoktur. (5) Kamera kopması, GPU hatası ve kuyruk taşması arıza modları tablo olarak yazıldı; yalnız GPU kaybı ve gecikme gerilemesi benzetildi. (6) Tesis gerçek bir tesis değil, hesap örneğidir; hiçbir sayı bir canlı kurulumdan gelmez.

### Sık yapılan hatalar

**Hata 1: Kapasiteyi eager Python gecikmesiyle hesaplamak.** Belirti: "model 18 ms sürüyor, tek GPU 55 kare/s verir" diyerek GPU sayısını on kat fazla yazmak. Ölçüm: YOLO11n batch 1'de eager 18,06 ms, CUDA Graph 1,41 ms (12,8 kat); YOLO11m'de 26,66 ve 3,55 ms (7,5 kat). Neden: küçük modelde süre çekirdek fırlatma yüküdür; hesabı GPU'nun yaptığı iş değil Python belirler. Düzeltme: kapasiteyi, dağıtımda çalışacak yolla (TensorRT, CUDA Graph) ölçülen *t*(*b*) ile hesapla.

**Hata 2: Ölçülmüş NVDEC üst sınırını kapasite saymak.** Belirti: "NVDEC 2750 FPS" deyip 5000 FPS'lik yük için 2 GPU yazmak. Ölçüm: aynı tasarım çarpan 1,0'da 2 GPU, 0,5'te 4 GPU verir. Neden: 2750 FPS, 2 Mb/s sentetik akışta ölçüldü (Ders 0023); gerçek kamera bit hızı yüksektir. Düzeltme: kendi kameranın akışıyla ölç; ölçene kadar çarpanı açıkça "varsayım" diye yaz ve duyarlılık tablosu (Bölüm 3) ver.

**Hata 3: Yalnız çıkarımı hesaplayıp kod çözmeyi atlamak.** Belirti: analiz hızı 5 FPS'e inince "yük beşte bire düştü" demek. Ölçüm: çıkarım 2 GPU ister, kod çözme 4 GPU (1080p, çarpan 0,5); sınır kod çözmedir. Neden: kod çözme her kareyi çözer (P ve B kareleri önceki karelere dayanır); analiz FPS'ini düşürmek kod çözme yükünü azaltmaz. Düzeltme: iki sınırı ayrı hesapla ve büyüğünü al; yükü azaltmak için çözünürlüğü (alt akış) ya da donanımı sorgula.

**Hata 4: Kullanım tavanını bire yakın seçmek ya da yalnız kaybı izlemek.** Belirti: "GPU yüzde 90 dolu, harika" ya da "kayıp %0, her şey yolunda". Ölçüm: M/M/1'de p95, yük 0,7'de 79,7 ms, 0,9'da 225,5 ms (Lindley benzetimi). Benzetimde model 4 kat yavaşlayınca yük 0,91, p95 228,6 ms (SLO kalır) iken 500 ms'yi aşan kare oranı %0,00. Neden: kuyruk gecikmesi yükle 1/(1 − *ρ*) büyür ve önce p95'e yansır; kayıp ancak yük bire yaklaşınca ya da aşınca görünür. Düzeltme: tavanı *ρ* ≤ 0,7 gibi seç, p95'i alarm sinyali yap (Ders 0030'daki gibi eşiği ölçümden kalibre et), kaybı ikinci sinyal olarak izle.

**Hata 5: Yedek sayısını bağımsızlık varsayımıyla "yeterli" saymak.** Belirti: "N+1 var, kullanılabilirlik hedefi geçildi". Ölçüm: *N* = 4, *Y* = 1, *u* = 0,01 için 0,999020; hedef 0,999. *u* = 0,012 olursa 0,99859 ile hedef kaçar (elle hesapla: 0,988⁵ + 5×0,012×0,988⁴). Neden: *u* ölçülmedi, GPU'lar ortak güç ve sürücüyle birlikte düşer (bağımlı arıza), binom bunu görmez. Düzeltme: *u* için duyarlılık hesapla, hedefe ancak çok az farkla ulaşıyorsan ikinci yedeği ya da bağımsız arıza alanını (ikinci sunucu) tasarla.

**Hata 6: Varsayımı ölçüm gibi yazmak ve geri alma yolunu denememek.** Belirti: tasarım belgesinde "p95 29 ms" yazıp bunun benzetim olduğunu, "u = 0,01"in uydurma olduğunu söylememek; model gerilemesinde geri almanın hiç denenmemiş olması. Ölçüm: bu derste yalnız model gecikmesi ölçüldü; SLO, *u*, fiyat, NVDEC çarpanı, olay hızı, örnekleme oranı varsayımdır. Neden: belge, okuru bir varsayımın sonucunu gerçek sanmaya götürür; denenmemiş geri alma, ihtiyaç anında ilk kez çalışır. Düzeltme: belgenin 5. maddesinde her sayıya ölçüm, hesap ya da varsayım yaz; 12. maddede varsayımı kapatacak ölçümü listele; geri almayı (takma adı eski sürüme çevirme) kanaryadan önce bir kez dene.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** 150 kamera, her biri 30 FPS gönderiyor; analiz 6 FPS. Kod çözme hızı kaç kare/s'dir?

a) 900

b) 4500

c) 1350

d) 27000

**Soru 2.** Yük 4500 FPS (1080p), ölçülen NVDEC hızı 2750 FPS, gerçek akış çarpanı 0,5 (varsayım). Kod çözme için kaç GPU'nun NVDEC'i gerekir?

a) 2

b) 3

c) 4

d) 5

**Soru 3.** Üç GPU gerekli, bir yedek eklendi (toplam 4); her GPU bağımsız olarak olasılık 0,02 ile kapalı. Hat kullanılabilirliği kaçtır?

a) 0,9224

b) 0,9977

c) 0,9996

d) 0,9412

**Soru 4.** Plan 5 GPU'ya bölünmüş. Bir GPU'da model gecikmesi 4 kat artıyor (yük 0,91). Derste ölçülen benzetimde ne olur?

a) p95 228,6 ms olur ve 200 ms'lik SLO kalır; 500 ms'yi aşan kare oranı hâlâ %0,00

b) Geç kare oranı %98,9 olur

c) p95 değişmez, çünkü GPU yüzde 100 dolu değil

d) Kod çözme sınırı aşılır ve kareler düşer

**Soru 5.** Modelin çıktısı erişim denetimi olmadan başka bir sistemin girdisi oldu; model değişince o sistem sessizce bozuldu. Sculley ve diğ. (2015) buna ne der?

a) CACE (Changing Anything Changes Everything)

b) Yapıştırıcı kod (glue code)

c) Bildirilmemiş tüketici (undeclared consumer)

d) Hat ormanı (pipeline jungle)

### Kendin yap

1. **Kaba hesap.** 60 kamera, 15 FPS, analiz 3 FPS, 720p (1280×720), 2 Mb/s. Kod çözme ve çıkarım hızını, VRAM yazım hızını, ağ girişini ve günlük hacmi bul. NVDEC çarpanı 0,5, hız piksel sayısıyla ters orantılı, ölçülen hız 2750 FPS; YOLO11n kullanılabilir verim 612 kare/s. Kaç GPU gerekir (yedeksiz)? **Cevap:**  `R_çöz = 60×15 = 900` FPS; `R_çık = 60×3 = 180` FPS. *S* = 1280×720×1,5 = 1 382 400 bayt; VRAM yazımı 900×1 382 400 = 1,244 GB/s. Ağ 60×2 = 120 Mb/s; günlük 120×10⁶/8×86400 = 1,296 TB. Piksel oranı 921 600/2 073 600 = 0,4444; 1080p eşdeğeri 900×0,4444 = 400 FPS; NVDEC 400/(0,5×2750) = 400/1375 = 0,291 → 1. Çıkarım 180/612 = 0,294 → 1. Gerekli max(1, 1) = 1 GPU; yedekle 2. Piksel ters orantı varsayımdır, ölçülmedi; hesabı elle yaptım, ayrıca ders kodunun işlevleriyle aynı formüllerdir.
2. **Yedek sayısı.** 6 GPU gerekli, *u* = 0,02, hedef *A* ≥ 0,999. En az kaç yedek gerekir? **Cevap:**  *Y* = 0: 0,98⁶ = 0,88584. *Y* = 1 (7 GPU): 0,98⁷ + 7×0,02×0,98⁶ = 0,86813 + 0,12402 = 0,99214. *Y* = 2 (8 GPU): 0,98⁸ + 8×0,02×0,98⁷ + 28×0,02²×0,98⁶ = 0,85076 + 0,13890 + 0,00992 = 0,99958. 0,999'u ilk geçen *Y* = 2'dir. Bağımsız arıza varsayımıyla; ortak neden arızaları bu sayıyı düşürür. Terimler elle hesaplandı ve Python ile denetlendi.
3. **Kanarya.** Doğruluk *p̂* = 0,9, güven sınırı payı *δ* = 0,03, *z* = 1,645. 20 kamera 5 FPS ile kanaryaya alındı; her 50 kareden biri etiketlenir (varsayım). Kaç etiket ve kaç dakika gerekir? **Cevap (öneri):**  *n* = *z*² *p̂*(1 − *p̂*)/*δ*² = 2,706×0,09/0,0009 = 0,24354/0,0009 = 270,6 → 271 etiket. Kare sayısı 271×50 = 13 550. Kanarya kare hızı 20×5 = 100 kare/s; süre 13 550/100 = 135,5 s ≈ 2,26 dakika. Süre kısa; asıl maliyet etiketleyicinin 271 örneğe bakmasıdır, ve doğruluğu *p̂* = 0,9 varsaymak ölçülmüş bir sayı değildir: önce eski modelin kanarya kameralarındaki doğruluğunu etiketle ölç. Normal yaklaşım (binom) kullanıldı; küçük *n* için kesin aralık gerekir. Bu sayı güven sınırı genişliğidir; *δ* düşüşünü %80 güçle yakalamak için 6,185×0,09/0,0009 = 618,5 → 619 etiket, 619×50/100 = 309,5 s *pprox*5,16 dakika.

## Cevaplar

### Konu 1: DVC ile veri sürümleme ve yeniden üretilebilir hat

#### Önce hatırla

**Soru 1.** Tohum yalnız rastgelelik kaynağını sabitler. Aynı sonuç için aynı kod, aynı yapılandırma, aynı kütüphane sürümü ve *aynı veri* de gerekir. Bu dersin konusu son maddedir: verinin hangi sürümüyle eğitildiğini kayda geçirmek ve o sürümü geri getirebilmek.

**Soru 2.** En az: kod sürümü (git commit), yapılandırma (parametreler), veri sürümü, tohum ve ortam sürümü. Kod ve yapılandırma metin olduğu için git'te durur. Veri büyük ve ikilidir; onun için bir "sürüm numarası" gerekir. Bu ders o numarayı içerikten üretir.

**Soru 3.** Tohumdan gelen oynama aynı büyüklükte olabilir. En az üç tohum, ortalama ve standart sapma gerekir. Bu dersin demosunda eğitim belirlenimcidir (sıfır ilklendirme, tam batch gradyan inişi), yani tohum gürültüsü yoktur; ama doğrulama kümesi küçüktür ve kareler birbirine bağımlıdır. Farkın büyüklüğünü Matematik 8'de standart hata ile tartacağız.

#### Kendini sına

**Soru 1: b)** Doğru: git fişleri ve kilidi sürümler (küçük metin), nesneler uzak depoya gider. `dvc push` git commit'i göndermez. Biri eksikse "etiket var, veri yok" durumu oluşur (Hata 1).

**Soru 2: c)** Doğru: dosya özeti bayt düzeyindedir; yorum da baytı değiştirir. Çıktı baytları aynı çıkınca alt aşamaların girdi özeti değişmez (erken kesme). Alt aşamalar kod kadar girdilerine de bakar (Matematik 4–5).

**Soru 3: a)** Doğru: 10¹²/2¹²⁹ = 10¹²/6,8×10³⁸ = 1,469×10⁻²⁷. 10⁻²¹ *n* = 10⁹ içindir. 2,9×10⁻²⁷ çift sayısını *n*² alıp 1/2 çarpanını unutmaktır (*n*²/2ᵇ).

**Soru 4: d)** Doğru: 4 yeni video dosyası + yeni manifest = 5. Öteki 24 dosya aynı özetle önbellekte zaten var. Ölçüm: 48 → 53 nesne.

**Soru 5: b)** Doğru: 0,0231/0,0281 = 0,82. "Fark yoktur" sonucu da çıkmaz; yalnız kanıt eksiktir. Gerçek belirsizlik bundan büyüktür çünkü 260 kare yalnız 13 videodandır. Standart hata veri örneklemine de bağlıdır, yalnız tohuma değil.

### Konu 2: MLflow model kaydı ve CI kalite kapısı

#### Önce hatırla

**Soru 1.** Her aşamanın komutunu, girdi ve parametre özetlerini ve çıktı özetlerini. Küçük bir metin dosyasıdır; git onu sürümler. Böylece "bu model hangi veri ve hangi kodla çıktı" sorusu bir git commit'ine bağlanır. Bu derste aynı bilgiyi MLflow run'ına etiket olarak da yazacağız.

**Soru 2.** Fark 0,82 standart hataydı ve kareler birbirine bağımlıydı. Bir ölçüm farkı, ölçümün gürültüsüne bölünmeden karar vermez. Bu derste kapının eşiklerini aynı mantıkla gürültüden seçeceğiz.

**Soru 3.** Git commit'ini (kod, `params.yaml`, `.dvc` fişleri, `dvc.lock`) ve veri özetini. Commit'ten veri geri getirilir (`dvc checkout`). Model kaydındaki sürüm bu commit'e işaret etmezse, sürüm numarası yeniden üretime yetmez.

#### Kendini sına

**Soru 1: c)** Doğru: P@1 = 1, P@3 = 2/3; AP = (1 + 0,6667)/2 = 0,8333. 0,75 ikinci pozitifin kesinliğini P@2 sanmaktır. Toplam pozitiflerin sırasındaki kesinliktir; pozitif olmayan konumlar kendi başına terim eklemez.

**Soru 2: b)** Doğru: iki bağımsız çekimin farkının sapması √2*σ* = 0,00566; Φ(−1,768) ≈ 0,04. 0,006 √2 çarpanını unutmaktır (champion da gürültülü bir çekimdir). 0,50 *τ*ₘ = 0 içindir.

**Soru 3: d)** Doğru: terfi ve geri alma tek bir işaretçi yazmasıdır. Ölçüm: `challenger` 2, 3, 4'e atandı ve yalnız 4'ü gösterdi; champion v2 → v1 geri alma tek çağrıydı.

**Soru 4: a)** Doğru: Δₘ = +0,015 ≥ −0,01 tamam, ama *r* = 0,30 > 0,25. Kapı iki koşulun VE'sidir; daha iyi mAP yavaşlığı affetmez. mAP eşiği gerileme içindir; iyileşmeyi sınırlamaz. 0,23 yanlış bir oran hesabıdır (doğrusu 52/40 − 1 = 0,30).

**Soru 5: b)** Doğru: 1 + 0,5·5 + 0,5·0,8·30 = 1 + 2,5 + 12 = 15,5. 36 hepsi koşarsa. 14,5 ilk aşamanın süresini unutmaktır. 6,5 geçme olasılığı yerine hata olasılığını çarpmaktır.

### Konu 3: Üretimde izleme, veri kayması ve veri merkezli YZ

#### Önce hatırla

**Soru 1.** Aynı yapılandırmanın iki tohumu arasındaki mAP farkı sıfır merkezli gürültüdür. Eşik sıfır olunca gerçekte kötüleşmemiş modellerin çoğu engellenir (ölçüm: 20 tohumda 19 engel). Eşiği ölçülmüş gürültüden (*σ*) ve hedeflenen yanlış engel oranından seçtik. Bu derste aynı mantık alarm eşiğine uygulanır: eşik, "hiçbir şey olmayan" pencerelerin dağılımından gelir.

**Soru 2.** Sürüm değişmez; takma ad tek sürüme işaret eden değişken bir işaretçidir. Üretimde gerileme görünce geri alma tek bir işaretçi yazmasıdır. Bu ders, gerilemenin *ne zaman* görüleceğini ölçer.

**Soru 3.** Dünya değişir; eğitim verisi geçmişten gelir. Test, kodun beklenen davranışını sınar; canlı veri beklenmeyen biçimde kayınca testler yeşil kalır, model yanlış kalır. Makale canlı izlemeyi ve otomatik tepkiyi şart koşar. Bu dersin konusu o izlemedir.

#### Kendini sına

**Soru 1: b)** Doğru: 0,2 ln 1,4 + (−0,2) ln 0,6 = 0,06729 + 0,10217 = 0,1695. 0,0823 yalnız bir yönlü KL'dir (0,7 ln 1,4 + 0,3 ln 0,6); PSI iki yönlü KL'nin toplamıdır. 0,2 ve 0,4 oran farklarının toplamlarıdır (|*a* − *e*| toplamı 0,4), PSI'ın logaritmik ağırlığını unutmaktır.

**Soru 2: c)** Doğru: (*J* − 1)(1/*W* + 1/*n*) = 9×(0,005 + 0,0002) = 0,0468 (derste ölçülen: 0,0458). 0,0052 (*J* − 1) çarpanını unutmaktır. 0,0450 referansın örneklem gürültüsünü (1/*n*) atlar. 0,4680 *J* − 1 yerine 90 yazmaktır.

**Soru 3: b)** Doğru: √(1000/250000) = 0,06325; 1,358×0,06325 = 0,0859. 0,0607 iki örneklem 1000'er olduğunda çıkar. Büyük örneklemde kritik mesafe küçülür: KS küçük farkları da "anlamlı" bulur.

**Soru 4: d)** Doğru: kavram kayması *p*(*y* | *x*)'i değiştirir; *p*(*x*) ve modelin çıktısı aynıdır. Derste: doğruluk 0,8720 → 0,7410, PSI(güven) 0,007, ki-kare *p* 0,162, girdi özellikleri temiz pencerenin aynısı. Üç etiketsiz izleme de kördür.

**Soru 5: c)** Doğru: 1 − 0,95²⁰ = 1 − 0,3585 = 0,6415. 0,36 hiç alarm olmama olasılığıdır (0,95²⁰). 0,05 tek testin düzeyidir; testler çoğalınca aile düzeyi büyür. Bonferroni her teste 0,05/20 = 0,0025 verir.

### Konu 4: ML sistem tasarımı

#### Önce hatırla

**Soru 1.** Ölçüm 1080p H.264, 2 Mb/s sentetik akışla ve sıfır kopya yolunda yapıldı. Gerçek kamera akışları daha yüksek bit hızlıdır; NVDEC iş süresi bit hızıyla artar. Bu derste o sayıyı bir çarpanla (0,5) azaltıp kullanırız ve çarpanı açıkça "varsayım" diye yazarız.

**Soru 2.** *t*(*B*) = *t*₀ + *cB* modelinde verim 1/*c* değerine doyar; gecikme *B* ile artar. Batch dolana kadar en eski kare bekler; bekleme süresi bu gecikmeyi sınırlar. Bu derste aynı olay güdümlü benzetimi (`simule`) kullanırız.

**Soru 3.** Kayma yokken ölçülen pencerelerin dağılımından (q99). Eşik sıfır ya da sezgi değildir; "hiçbir şey olmayan" durumun ölçümüdür. Bu derste SLO sayıları aynı kuralla gelir: hedef ya iş gereksiniminden ya da ölçümden çıkar, tahminden çıkmaz.

#### Kendini sına

**Soru 1: b)** Doğru: kod çözme her kareyi çözer: 150×30 = 4500. 900, çıkarım hızıdır (150×6). 1350 ve 27000 hiçbir formülün sonucu değildir (ilki 150×9, ikincisi 150×30×6 hatalı çarpımıdır). Atlama kod çözmeden sonra olur; çözmeden önce atlanamaz.

**Soru 2: c)** Doğru: *cV* = 0,5×2750 = 1375 FPS; 4500/1375 = 3,27, tavan 4. 2, çarpanı unutmaktır (4500/2750 = 1,64 → 2). 3, tavan yerine yuvarlamaktır; 3 GPU 4125 FPS çözer, 4500 yetmez. 5, yedeği kod çözme sınırına katmaktır; yedek ayrıca eklenir ve hesapta ayrı satırdır.

**Soru 3: b)** Doğru: 0,98⁴ + 4×0,02×0,98³ = 0,92237 + 0,07530 = 0,99766. 0,9224 dördünün de çalışması gerektiği durumdur (yedeğin işe yaramadığı). 0,9412 yedeksiz üç GPU'dur (0,98³). 0,9996 bu sorudaki hiçbir terimin toplamı değildir.

**Soru 4: a)** Doğru: ilk seçenek. %98,9 geç kare, *f* = 8 (yük 1,83, kuyruk sınırsız büyür) sonucudur. Üçüncü seçenek yanlıştır: *ρ* = 0,91 iken 1/(1 − *ρ*) gecikmeyi büyütür. Dördüncüsü yanlıştır: model gecikmesi çıkarım tarafıdır; kod çözme NVDEC'te ayrı bir birimdir.

**Soru 5: c)** Doğru: bildirilmemiş tüketici (§2). CACE, bir girdi değişince hepsinin değişmesidir. Yapıştırıcı kod, genel paket etrafındaki sarmalayıcıdır. Hat ormanı, veri hazırlama adımlarının organik büyümesidir. Karşılığı: model kaydı imzayı zorlar ama kimin `champion`'ı okuduğunu kaydetmez; tüketici listesi tasarım belgesine yazılır.

## Ders özeti

- Veri nesneleri içerik özetiyle adlanır; git yalnız özetleri sürümler. Hat, girdi özetleri ve parametre değerleri değişen aşamayı koşar; çıktı baytları aynıysa yayılma durur. Bir git etiketi veri, kod, parametre ve model sürümünü birlikte adlandırır.
- Takma ad (champion, challenger) sürümden farklıdır. Kalite kapısı eşikleri gürültü ölçümünden seçilir; kapı CI'da çıkış koduyla çalışır. Motor derleme CI'da değil hedef donanımda yapılır.
- İzleme dört katmandır: sistem, veri, model, iş. Etiketsiz üretimde güven dağılımı, sınıf sayıları ve gömme uzayı vekil metrik olur. PSI, KS ve MMD kaymayı sayıya çevirir; pencere, eşik ve çoklu test yanlış alarm oranı ile alarm gecikmesi üzerinden seçilir.
- Tasarım iş hedefi, ML hedefi ve kısıtlarla başlar; SLO p95 gecikme, kullanılabilirlik ve kare kaybı oranı gibi ölçülebilir sayılardır. Kapasite, kamera sayısı, FPS ve ölçülmüş batch gecikmesinden hesaplanır; geri alma, gölge ve kanarya dağıtımı sayıyla planlanır.

## Gezinme

- Önceki ders: Derin Öğrenme 8.5 — Video hattı ve kenar cihazlar (yakında)
- Sonraki ders: yok
- Aşama dizini: [Derin Öğrenme 8 — Üretim, hız ve ML sistemleri: dizin](https://rose-omer.github.io/ml-yol-haritasi/asama-8/index.html)
- Kod (depo): [https://github.com/rose-omer/ml-yol-haritasi](https://github.com/rose-omer/ml-yol-haritasi)

## Kaynaklar

Kaynak 1: [DVC belgesi](https://dvc.org/doc) — Konu 1: `dvc add`, `dvc.yaml`/`dvc.lock`, `dvc repro`, `dvc remote`, `dvc push`/`dvc pull`, `dvc exp`, `dvc metrics` ve önbellek bağlantı türleri (`cache.type`) komut sayfaları. Bu derste belgeden iddia alınmadı: davranışlar kurulu DVC 3.67.1'de ölçüldü; çıktı kalıpları (`didn't change, skipping`, `is cached`) o sürümdendir. Konu 2: veri ve hat sürümleme; bu dersin MLflow ile iş bölümünün DVC tarafı (Ders 0028). Konu 3: veri sürümleme (Ders 0028); yeniden eğitim tetiklenince "hangi veriyle" sorusunun cevabı. Belgeden bu derste yeni iddia alınmadı. Konu 4: Ders 0028; borç tablosunda hat ormanı karşılığı olarak anıldı. Belgeden bu derste yeni iddia alınmadı.

Kaynak 2: [Sculley ve diğ. — Hidden Technical Debt in Machine Learning Systems (NeurIPS 2015)](https://papers.nips.cc/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html) — Konu 1: "Data Dependencies Cost More than Code Dependencies" ve alt başlığı "Unstable Data Dependencies" (sürümlü kopya çaresi ve bedeli); "Reproducibility Debt". Bu dizinin yerel kopyası `asama-8/kaynaklar/metin/techdebt2015.txt`. Konu 2: "Monitoring and Testing" (birim ve uçtan uca testler değerli ama yetersiz; canlı izleme gerekir), karar eşiklerinin model güncellenince geçersiz kalması, "Reproducibility Debt". Yerel kopya `asama-8/kaynaklar/metin/techdebt2015.txt`. Konu 3: "Monitoring and Testing" bölümü: canlı izleme ve otomatik tepki, "Prediction Bias", "Action Limits", "Up-Stream Producers"; "Data Testing Debt" başlığı altında girdi dağılımı değişimini izleme önerisi. Yerel kopya `asama-8/kaynaklar/metin/techdebt2015.txt`. Dersin Neden gerekli ve Matematik 2 bölümleri bu bölümü kullanır. Konu 4: §2 (CACE, bildirilmemiş tüketici), §4 (geri besleme döngüleri), §5 (yapıştırıcı kod, hat ormanı), §6 (yapılandırma borcu), §7 (canlı izleme ve otomatik tepki), §9 (borcu ölçmek için beş soru). Yerel kopya `asama-8/kaynaklar/metin/techdebt2015.txt`. Dersin Neden gerekli ve Matematik 8-10 bölümleri bu metni kullanır.

Kaynak 3: [MLflow belgesi](https://mlflow.org/docs) — Konu 2: izleme (run, parametre, metrik, yapıt), model kaydı (sürüm, takma ad, etiket), model imzası ve girdi örneği, `pytorch` türü. Bu derste belgeden iddia alınmadı: davranışlar kurulu MLflow 3.18.0 ile ölçüldü (pt2 biçimi, takma ad, imza zorlaması çıktıdadır). Konu 3: Ders 0029'un kayıt defteri ve takma ad mantığı; bu derste geri alma ve model sürümü ilişkisi için anıldı. Belgeden bu derste yeni iddia alınmadı. Konu 4: Ders 0029; model kaydı ve takma ad, geri alma ve tüketici kaydı için anıldı. Belgeden bu derste yeni iddia alınmadı.

Takıldığın adımı yorumlara yaz; ders numarasını ve adımı belirt.
