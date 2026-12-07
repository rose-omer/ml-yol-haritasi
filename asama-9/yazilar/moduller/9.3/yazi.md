# Derin Öğrenme 9.3 — Açık kaynak ve Kaggle: açık kaynağa katkı, Kaggle ve çözüm arşivleri

Derin Öğrenme Türkçe · Aşama 9 · Ders 9.3 · Okuma süresi: yaklaşık 104 dk

**Bu dersin sonunda:**

- Kullandığın kütüphanede katkı yeri seçer, CONTRIBUTING.md ve davranış kurallarını okur, depoyu çatallar, en küçük yeniden üretim örneğiyle sorun (issue) yazar, tek konulu ve şablona uygun çekme isteği (pull request) açarsın.
- Yöntemin matematiğinden birim testi türetir, projenin CI'ını yerelde çalıştırır, ruff ve pre-commit kurar, hakem yorumunu teste çevirir, bir makale sonucunu ayrı modül, ölçüm betiği ve belgeyle koda eklersin.
- Kaggle yarışma türlerini ve kural sayfasını ayırır, açık ve gizli sıralama tablosunun istatistiğini kurar, açık tabloda seçimin yanlılığını ve tepe tırmanmanın zararını ispatlar, yerel doğrulamayı testin ayrılış biçimine uydurursun.
- Kazanan çözüm yazısını altı başlıkla okur ve arşive işler, sözde etiket, TTA ve model topluluğunun ne zaman işe yaradığını bilir, kod yarışmasında çıkarım süresi bütçesi kurar, çözümü ablation ile makaleye ya da teknik yazıya çevirirsin.
- Her konunun Python kodunu çalıştırır, çıktısını elle hesapladığın sayılarla karşılaştırırsın.

## Bu derste

- Konu 1: Açık kaynağa katkı
- Konu 2: Kaggle ve çözüm arşivleri

## Konu 1: Açık kaynağa katkı

### Önce hatırla

Önceki derslerden üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 9.2, Konu 2).** Yazarlara açılan iyi bir sorunun (issue) parçaları nelerdir?

**Soru 2 (Ders 9.2, Konu 3).** Dodge ve ark. Denklem 8 neyi verir? *n* = 1 iken değeri nedir?

**Soru 3 (Ders 9.2, Konu 5).** Değerlendirme kodu nasıl doğrulanır?

### Neden gerekli

- **Hatayı ilk sen görürsün.** Tespit, takip ya da çıkarım hattında PyTorch, Ultralytics, ONNX Runtime ya da timm kullanırsın. Bir sürüm değişikliği sayını bozar. Sorunu doğru raporlarsan düzeltme hızlanır; yanlış raporlarsan sorun kapanır.
- **Makale sonucu kod olmadan kullanılmaz.** Ders 9.2'de bir makaleyi yeniden ürettin. Sonucun ekibe ya da topluluğa ulaşması için ayrı bir modül, test, ölçüm betiği ve belge gerekir.
- **Kalite araçları ekip işinin dilidir.** Test, CI, `ruff` ve `pre-commit` her ciddi projede vardır. Kendi deponda kurarsan başkasının projesinde de hızlı uyum sağlarsın.
- **Görünürlük.** Birleştirilmiş (merged) bir çekme isteği ve iyi belgelenmiş bir depo, özgeçmişteki bir cümleden güçlü bir kanıttır. Ders 9.4'teki Medium yazıları da depoya bağlanır.

Bu ders uygulamalı bir beceri dersidir. Matematik tek bir yerde gerekir: eklenen yöntemin doğru olduğunu gösteren testleri türetmek. Bu derste Ders 9.2, Konu 3'teki Dodge eğrisini sıralama tabanlı yeni bir uygulamayla yazıyoruz ve iki eşitliği ispatlıyoruz. Testler bu ispatlardan çıkar.

### Sezgi

İlk sezgi: **üç depo vardır.** Yukarı akış (upstream) projenin asıl deposudur; senin yazma iznin yoktur. Çatal (fork) GitHub'daki kopyandır; yazabilirsin. Yerel kopya (clone) bilgisayarındadır. Değişiklik yerelden çatala itilir (push); çatalın dalından yukarı akışa çekme isteği açılır. Yukarı akış ilerledikçe yerel `main` onunla eşitlenir. Şekil 1 bu akışı gösterir.

![Yukarı akış, çatal ve yerel kopya arasında katkı akışı](gorsel/k1-sek-01.png)

*Şekil 1. Katkı akışı. Numaralar sırayı gösterir. `origin` senin çatalındır; `upstream` asıl depodur. Eşitleme (3-4) yukarı akıştan yerele yapılır; itme (5) yalnız çatala yapılır; çekme isteği (6) çataldaki daldan yukarı akışın `main` dalına açılır.*

İkinci sezgi: **bir çekme isteği bir döngüdür, tek atış değildir.** Hakem yorum yazar; sen düzeltirsin; CI yeniden koşar. Döngüyü kısaltan iki şey vardır: isteğin küçük olması ve CI'ın senin makinende önceden geçmesi. Şekil 2 döngüyü ve her adımın ölçütünü gösterir.

![Sorundan birleştirmeye çekme isteği döngüsü ve ölçütleri](gorsel/k1-sek-02.png)

*Şekil 2. Çekme isteği döngüsü. Üst satır senin işin; alt satır hakemle ortak iş. 6 → 5 döngüsü (yerel denetim yeniden koşulur) her yorum için bir kez döner. Kutulardaki eşikler bu dersin kodundan gelir.*

Üçüncü sezgi: **test, matematiğin denetlenebilir hâlidir.** "Fonksiyon doğru mu?" sorusu tek bir örnekle yanıtlanmaz. Yöntemin ispatlanmış özellikleri vardır: *n* = 1 iken ortalama, *n* ile azalmama, en büyük değeri aşmama, sıraya bağlı olmama. Her özellik bir test olur. Hakem testi okuyunca yöntemin hangi özelliklerinin korunduğunu görür.

### Yöntemin adım adım yapısı ve ölçütleri

Bölüm 1-6 katkının adımlarıdır. Bölüm 7 eklenen yöntemin matematiğidir; testler oradan türetilir. Bölüm 8-11 araçlar, hakem süreci, makale sonucunu koda ekleme ve kendi deponu yayımlamadır.

#### 1. Katkı yerini seçmek

Kural: **her gün kullandığın kütüphaneden başla.** Kodu zaten çağırıyorsun; hatayı kendi hattında görürsün; düzeltmeyi kendi verinle sınarsın. Görüntü işleme mühendisi için adaylar: PyTorch, Ultralytics, ONNX Runtime, timm. Seçim ölçütleri:

1. **Sorunu kendi makinende üretebiliyor musun?** Üretemiyorsan düzeltmeyi sınayamazsın.
2. **Etiket.** GitHub her yeni depoda varsayılan etiketler açar. "good first issue" etiketi, ilk kez katkı verenler için iyi bir sorunu işaretler; "help wanted" bakımcının yardım istediğini gösterir. GitHub "good first issue" etiketli sorunları deponun `contribute` sayfasında listeler (GitHub Docs, "Managing labels"). Projeler etiketi kendi kurallarıyla kullanır. PyTorch'un `CONTRIBUTING.md` dosyası "good first issue"ı yeni katkıcı için özellikle basit, "actionable" (iyi bir PR yazmaya yetecek ayrıntısı olan) sorun diye tanımlar.
3. **Bakımcı etkin mi?** Son birleştirilen çekme isteklerinin tarihine bak. Aylardır birleştirme yoksa isteğin de bekler.
4. **Boyut.** İlk katkı küçük olsun: belge düzeltmesi, eksik test, girdi denetimi, küçük hata. Büyük özellik için önce sorun açılır ve tartışılır.

> **Sonuç: yer seçimi.** Kullandığın kütüphane + kendi makinende üretilen sorun + etkin bakımcı + küçük kapsam.

#### 2. `CONTRIBUTING.md`, davranış kuralları ve CLA

Kod yazmadan önce üç belge okunur:

- **`CONTRIBUTING.md` (katkı rehberi).** Kurulum, test komutu, stil aracı, dal ve commit kuralları buradadır. Dosya deponun kökünde, `docs/` ya da `.github/` klasöründe olabilir. Birden çok varsa GitHub sırayla `.github`, kök, `docs` dosyasını seçer. Biri sorun ya da çekme isteği açınca GitHub bu dosyaya bağlantı gösterir (GitHub Docs, "Setting guidelines for repository contributors"). Örnek: PyTorch bütün denetimleri (clang-tidy, flake8, biçim) `lintrunner` aracıyla yapar; bu bilgi onun `CONTRIBUTING.md` dosyasındadır. Rehberi okumadan açılan istek, ilk yorumda rehbere yönlendirilir.
- **`CODE_OF_CONDUCT.md` (davranış kuralları).** Topluluktaki iletişim kurallarıdır. GitHub yaygın davranış kuralları için şablonlar sunar; dosya kökte, `.github/` ya da `docs/` altında olabilir (GitHub Docs, "Adding a code of conduct").
- **CLA (Contributor License Agreement, katkı lisans sözleşmesi).** Katkıcının, katkısının proje lisansıyla kullanılmasına yazılı izin vermesidir. Örnek: Ultralytics birleştirmeden önce CLA imzası ister; çekme isteğinden sonra bir bot imza adımlarını gösterir; imza isteğe yorum yazarak atılır. Ultralytics depoları AGPL-3.0 lisanslıdır: Ultralytics YOLO kodunu kullanan türev çalışma da bütün kaynak koduyla AGPL-3.0 altında yayımlanmalıdır (Ultralytics, "Contributing" belgesi). İş yerinde katkı veriyorsan şirketinin açık kaynak politikasına bak: CLA'yı kişi olarak mı, şirket adına mı imzalayacağın oradan çıkar.

> **Sonuç: belgeler.** Önce `CONTRIBUTING.md` (komutlar), sonra davranış kuralları (iletişim), sonra lisans ve CLA (hukuk). Lisans, katkının nerede kullanılabileceğini belirler.

#### 3. Çatallama, dal ve yukarı akışla eşitleme

Adımlar Şekil 1'deki numaralarla:

```
# 1. GitHub'da "Fork" düğmesi: github.com/sen/kucukolcut oluşur
# 2. Çatalı yerele kopyala; origin = çatalın
git clone https://github.com/sen/kucukolcut.git
cd kucukolcut
git remote add upstream https://github.com/proje/kucukolcut.git
git remote -v                       # origin ve upstream görünür

# 3-4. Yukarı akışla eşitle (GitHub Docs, "Syncing a fork")
git fetch upstream
git checkout main
git merge upstream/main
git push origin main                # çatalın main'i de güncellenir

# Konu dalı: main'de çalışma
git checkout -b ayar-butcesi-egrisi
# ... kod, test, commit ...

# 5. İlk itme
git push -u origin ayar-butcesi-egrisi

# Sonra: istek açıkken main ilerlerse
git fetch upstream
git checkout main
git merge upstream/main
git push origin main
git checkout ayar-butcesi-egrisi
git rebase main                     # dalı güncel main'in üstüne taşı
git push --force-with-lease origin ayar-butcesi-egrisi   # rebase geçmişi değiştirdi
```

Satır satır: `remote add upstream` asıl depoyu ikinci uzak depo olarak ekler; GitHub belgesi eşitlemeden önce bunun kurulmasını ister. `fetch upstream` yalnız indirir, dosyalarına dokunmaz. `merge upstream/main` yerel `main`'i ileri taşır. Senin `main`'in hiç commit almadığı için birleştirme düz ilerlemedir (fast-forward). Eşitleme yalnız yerel kopyayı günceller; çatalın için `push` gerekir. GitHub web arayüzünde aynı işi "Sync fork" düğmesi yapar.

İstek açıkken yukarı akışın `main`'i ilerleyebilir. O zaman dal güncellenir. `rebase` dalının commit'lerini yeni `main`'in üstüne yeniden yazar. Geçmiş değiştiği için düz `push` reddedilir. `--force-with-lease` uzak dal senin son gördüğün hâldeyse üzerine yazar; biri araya commit eklediyse reddeder. Düz `--force` bu denetimi yapmaz.

> **Sonuç: dal düzeni.** `main` yalnız yukarı akışı izler. Her katkı ayrı dalda. Eşitleme: fetch → merge → push. Rebase sonrası `--force-with-lease`.

#### 4. İyi sorun raporu

Bir sorun (issue) raporunun dört zorunlu parçası vardır:

1. **En küçük yeniden üretim örneği (minimal reproducible example).** Üç ölçütü vardır. *Küçük:* hatayla ilgisiz her satır çıkarılmıştır. *Tam:* kopyalanıp çalıştırılınca hata görülür; senin dosyana, verine, ağırlığına ihtiyaç duymaz. *Yeniden üretilebilir:* her çalıştırmada aynı sonucu verir (tohum sabit).
2. **Sürüm bilgisi.** Python, kütüphane ve bağımlılık sürümleri, işletim sistemi, gerekiyorsa donanım (GPU, CUDA). Elle yazma; kodla topla. Bu dersin betiği `platform` ve `np.__version__` ile toplar.
3. **Beklenen davranış.** Belgeye ya da matematiğe dayanır: "n = 0 için hata beklenir, çünkü bütçe en az bir denemedir."
4. **Gözlenen davranış.** Gerçek çıktı, birebir. Hata varsa tam yığın izi (traceback).

Örneği küçültme yöntemi: hatalı programdan bir parça sil, yeniden çalıştır. Hata sürüyorsa silmeyi koru; kaybolduysa parçayı geri koy. Parça kalmayınca dur. Kalan satırlar hatanın nedenini taşır. Göndermeden önce iki denetim: aynı sorun açılmış mı (depoda ara), en son sürümde de var mı.

> **Sonuç: sorun.** Küçük + tam + yeniden üretilebilir örnek; kodla toplanmış sürüm; beklenen (kaynağıyla) ve gözlenen (birebir).

#### 5. Çekme isteği: tek konu, küçük boyut, şablon

- **Tek konu.** Bir istek bir sorunu çözer. Yanına "bir de şu adları düzelttim" eklenmez. Ders 9.2, Konu 3'teki tek değişken kuralının kod karşılığıdır: istek reddedilirse ya da hata getirirse neden tek bir değişikliktedir.
- **Küçük boyut.** Hakemin bir oturumda okuyabileceği boyut. Bu dersin kuralı: eklenen satır 400'ün altında. Bu dersteki istek 5 dosya, 233 satırdır (modül 63, test 68, ölçüm 83, belge 14, değişiklik günlüğü 5). Büyük iş, sırayla birleştirilen küçük isteklere bölünür.
- **Açıklama şablonu.** Proje `pull_request_template.md` dosyasını kökte, `docs/` ya da `.github/` altında tutabilir; birden çok şablon için `PULL_REQUEST_TEMPLATE/` alt klasörü kullanılır (GitHub Docs, "Creating a pull request template"). Şablon yoksa şu başlıkları yaz: ne değişiyor (bir cümle), neden (bağlı sorun), nasıl sınandı (komutlar), ölçüm (önce/sonra), belge.

> **Sonuç: istek.** Bir sorun, bir istek. Eklenen satır < 400. Şablonun her başlığı dolu; sorun numarası bağlı.

#### 6. Test yazmak ve CI'ı yerelde çalıştırmak

Her yeni davranış bir test ister. Üç tür test bu derste kullanılır:

![Türetme kartı: 6. Test yazmak ve CI'ı yerelde çalıştırmak](gorsel/k1-tur-01.png)

*Türetme kartı: Test yazmak ve CI'ı yerelde çalıştırmak (adımlar numaralı).*

CI (Continuous Integration, sürekli tümleştirme) her itmede testleri bir sunucuda koşar. Projenin CI tanımı çoğu zaman `.github/workflows/*.yml` dosyasındadır. Bu dosya bir komut listesidir. CI'ı yerelde çalıştırmak, bu listeyi kendi makinende aynı sırayla koşmaktır. Bu dersin betiği `ci.yml` dosyasını okur ve her `run:` satırını çalıştırır. Bunun iki yararı vardır: CI kırmızıya dönmeden hatayı görürsün; hakemin zamanını CI hatasına harcamazsın. Sınır: yerel ortam CI'daki işletim sistemiyle ve sürümlerle aynı değildir. Bu dersin CI tanımı Ubuntu ve Python 3.12 ister; yerel koşu Windows'ta Python 3.12.10'dur. Bu ders CI'ı GitHub'da koşmadı; yalnız komutlarını yerelde koştu.

> **Sonuç: test ve CI.** Bilinen değer + özellik + bağımsız uygulama. CI dosyasının komutlarını itmeden önce yerelde aynı sırayla koş; bütün çıkış kodları 0 olmalı.

#### 7. Eklenen yöntem: Denklem 8'in sıralı ağırlık biçimi

**Kurulum.** Dodge ve ark. (Bölüm 3.1) rastgele aramada *N* hiperparametre denemesinin doğrulama değerlerini `v_1, …, v_N` olarak alır. Her deneme bağımsız ve aynı dağılımlıdır (i.i.d.). *n* denemelik bütçenin en iyisi `V_n* = max_(i≤n) V_i`'dir (Denklem 3). Beklenen değeri (Denklem 4-6):

![Formül: \mathbb{E}[V^*_n \mid n] = \sum_v v \bigl( P(V \le v)^n - P(V < v)^n \bigr)](gorsel/k1-form-01.png)

Dağılım fonksiyonu ampirik dağılımla kestirilir (Denklem 7) ve Denklem 8 elde edilir. **Dikkat:** makalenin Denklem 7'sinde payda *n* yazılıdır. Ampirik dağılım *N* gözlemle kurulduğu için doğru payda *N*'dir: *P̂*(*V* ≤ *v*) = (1/*N*) Σᵢ₌₁ᴺ **1**[*v*ᵢ ≤ *v*]. Ders 9.2, Konu 3'teki uygulama da *N* kullanır.

**Eski uygulama.** Ders 9.2, Konu 3'teki fonksiyon her farklı değer *u* için iki sayım yapar: #{*v*ᵢ ≤ *u*} ve #{*v*ᵢ < *u*}. *U* farklı değer varsa bir *n* için iş 2*UN* karşılaştırmadır. *n* = 1, …, *n*ₘₐₓ eğrisi 2*n*ₘₐₓ*UN* karşılaştırma ister.

**Gösterim.** Değerleri küçükten büyüğe sırala: `v_((1)) ≤ v_((2)) ≤ … ≤ v_((N))`. *i* = 1, …, *N* için ağırlık:

![Formül: w_i(n) = \left(\frac{i}{N}\right)^{n} - \left(\frac{i-1}{N}\right)^{n}](gorsel/k1-form-02.png)

**Teorem 1 (eşitlik).** Her *n* ≥ 1 için Denklem 8 şuna eşittir:

![Formül: \hat{\mathbb{E}}[V^*_n \mid n] = \sum_{i=1}^{N} w_i(n)\, v_{(i)}](gorsel/k1-form-03.png)

**İspat.**

![Türetme kartı: 7. Eklenen yöntem: Denklem 8'in sıralı ağırlık biçimi](gorsel/k1-tur-02.png)

*Türetme kartı: Eklenen yöntem: Denklem 8'in sıralı ağırlık biçimi (adımlar numaralı).*

Sonuç: farklı değerleri bulmaya gerek yoktur. Bir sıralama (*N* log *N*) ve bir ağırlık vektörü yeter. Eğri için *n*ₘₐₓ×*N* ağırlık matrisi bir kez kurulur ve sıralı vektörle çarpılır: iş *N* log *N* + *n*ₘₐₓ*N* mertebesindedir.

**Teorem 2 (kaba kuvvet ve bootstrap).** *J*₁, …, *J*ₙ, {1, …, *N*} üzerinde bağımsız ve düzgün dağılımlı sıra numaraları olsun (yerine koyarak çekiliş). O zaman

![Formül: \mathbb{E}\Bigl[\max_{r \le n} v_{(J_r)}\Bigr] = \sum_{i=1}^{N} w_i(n)\, v_{(i)} = \frac{1}{N^n} \sum_{(j_1, \dots, j_n) \in \{1..N\}^n} \max_{r} v_{(j_r)}](gorsel/k1-form-04.png)

**İspat.**

![Türetme kartı: 7. Eklenen yöntem: Denklem 8'in sıralı ağırlık biçimi](gorsel/k1-tur-03.png)

*Türetme kartı: Eklenen yöntem: Denklem 8'in sıralı ağırlık biçimi (adımlar numaralı).*

Bu teorem Dodge ve ark.'nın Bölüm 3.2 gözlemini kesinleştirir: bootstrap, *N* gözlemden *n* tanesini yerine koyarak çeker, en büyüğü alır ve bunu *R* kez tekrarlayıp ortalar (makalede *K*); *R* → ∞ iken ortalama örnek beklenen değerine yakınsar. Denklem 8 bu limitin kapalı biçimidir ve yeniden örnekleme hatası taşımaz. Test için iki sonuç çıkar: küçük *N* ve *n*'de kaba kuvvetle *tam* eşitlik beklenir (fark yalnız yuvarlama, ≤ 10⁻¹²); büyük durumda Monte Carlo ortalaması formüle istatistiksel olarak yakındır.

**Özellikler ve her birinden çıkan test.**

![Türetme kartı: 7. Eklenen yöntem: Denklem 8'in sıralı ağırlık biçimi](gorsel/k1-tur-04.png)

*Türetme kartı: Eklenen yöntem: Denklem 8'in sıralı ağırlık biçimi (adımlar numaralı).*

**Monte Carlo testinin eşiği.** *R* bağımsız bootstrap çekilişinin en büyüklerinin ortalaması `m̄_R` olsun; örneklem standart sapması *s*. Merkezî limit teoremine göre `m̄_R` yaklaşık normaldir: beklenen değeri formül değeri *μ*, standart hatası SE = *s*/√*R*. Kural: `|m̄_R − μ| ≤ 4 SE`. Doğru bir uygulamada yanlış alarm olasılığı *P*(|*Z*| > 4) = 2(1 − Φ(4)) ≈ 6,3·10⁻⁵. 3 SE eşiğiyle bu olasılık 2,7·10⁻³ olurdu: binlerce CI koşusunda arada bir rastgele kırmızı. Tohum sabit olduğu için bu derste test her koşuda aynı sonucu verir. Eşik yine de gerekir: tohum ya da NumPy sürümü değişince test kırılgan olmamalıdır.

> **Sonuç: yöntem.** 𝔼̂[*V*ₙ\*] = Σᵢ *w*ᵢ(*n*)*v*₍ᵢ₎, *w*ᵢ(*n*) = (*i*/*N*)ⁿ − ((*i* − 1)/*N*)ⁿ. Denklem 8'e eşit (Teorem 1); kaba kuvvete eşit (Teorem 2). Testler: elle değer, kaba kuvvet (≤ 10⁻¹²), Monte Carlo (|*z*| ≤ 4), altı özellik.

#### 8. Kod stili araçları: `ruff` ve `pre-commit`

- **`ruff check` (denetleyici, linter).** Kullanılmayan içe aktarma, tanımsız ad, içe aktarma sırası gibi kuralları denetler. Kural kümesi `pyproject.toml` içindeki `[tool.ruff.lint] select` ile seçilir. Bu derste: E, F (pycodestyle, Pyflakes), I (içe aktarma sırası), B (bugbear), UP (yeni Python sözdizimi). `--fix` güvenli düzeltmeleri uygular.
- **`ruff format` (biçimlendirici).** Boşluk, satır kırma, tırnak gibi biçimi tek bir kurala getirir. `--check` dosyayı değiştirmez; yalnız biçimsiz dosyaları raporlar. CI'da `--check`, yerelde düz çalıştırma kullanılır.
- **`pre-commit`.** Yapılandırma `.pre-commit-config.yaml` dosyasıdır ve deponun kökünde durur. Üst düzeyde `repos` listesi vardır; her depo `repo` (git adresi ya da `local`), `rev` (etiket ya da revizyon) ve `hooks` listesi taşır; her kanca `id` ile seçilir (pre-commit belgesi).

Üç komut (pre-commit belgesi): `pre-commit install` betiği `.git/hooks` altına kurar; sonra her `git commit` kancaları çalıştırır. `pre-commit run --all-files` kancaları depodaki bütün dosyalarda çalıştırır; yeni kanca eklenince ve CI'da önerilir. `pre-commit autoupdate` her `rev`'i varsayılan daldaki en son etikete taşır.

Kanca sırası önemlidir. `ruff-pre-commit` belgesi: `--fix` kullanılıyorsa denetleyici kancası biçimlendiriciden *önce* gelir; çünkü düzeltme yeniden biçimlendirilmesi gereken kod üretebilir. Bu dersteki yerel `pytest` kancası `language: unsupported` kullanır. Bu ad pre-commit 4.4.0'da `system` adının yerine geldi; eski ad ileride kaldırılacak. Bu türde kanca sanal ortam almaz; bağımlılık elle kurulur.

Kanca dosyayı düzeltirse "Failed" ve "files were modified by this hook" yazar. Bu bir hata değil, bir uyarıdır: düzeltilmiş dosyayı gözden geçirirsin, `git add` ile eklersin ve yeniden commit edersin. İkinci koşu "Passed" vermelidir. Kod bölümündeki çıktı tam bu iki koşuyu gösterir.

> **Sonuç: araçlar.** `ruff check --fix` → `ruff format` → test. `pre-commit install` bir kez; `run --all-files` yeni kancada; ikinci koşu temiz olmalı.

#### 9. Hakem yorumuna yanıt ve isteği güncelleme

![Türetme kartı: 9. Hakem yorumuna yanıt ve isteği güncelleme](gorsel/k1-tur-05.png)

*Türetme kartı: Hakem yorumuna yanıt ve isteği güncelleme (adımlar numaralı).*

Bu sıra bu dersin önerisidir. Bazı projeler inceleme sırasında geçmişin yeniden yazılmasını (rebase, force push) istemez; bazıları birleştirmeden önce commit'leri tek commit'e sıkıştırır (squash). Kuralı projenin rehberinden al.

> **Sonuç: inceleme.** Yorum → kalan test → en küçük düzeltme → aynı dala commit → yanıt. Her yorum bir kez kapanır.

#### 10. Makale sonucunu açık kaynak koda eklemek

Üç parça gerekir:

- **Ayrı modül.** Yöntem kendi dosyasındadır (`ayar_butcesi.py`). Var olan koda dokunmaz; yalnız `__init__.py` dışa aktarır. Modül belgesi kaynağı tam verir: makale, bölüm, denklem numarası. Hakem kodu makaleyle satır satır karşılaştırabilir.
- **Ölçüm betiği.** `benchmarks/` altında, testten ayrıdır. Test "doğru mu?" sorusunu yanıtlar ve hızlıdır. Ölçüm "ne kadar doğru, ne kadar hızlı?" sorusunu yanıtlar, sayı ve şekil üretir ve CI'da koşmaz. Ölçüm çıktısı çekme isteği açıklamasının "Ölçüm" başlığına girer: komut, donanım, önce/sonra.
- **Belge.** Üç yerde: docstring (parametre, dönüş, sınırlar), `docs/` sayfası (örnek ve varsayımlar: "denemeler i.i.d.; ızgara aramasında varsayım bozulur"), `CHANGELOG.md` (sürüm notu).

> **Sonuç: makaleden koda.** Modül (kaynak ve denklem numarasıyla) + test + ölçüm betiği + belge. Varsayımlar belgede açık yazılır.

#### 11. Kendi deponu yayımlamak

- **README.** Sırayla: ne yapar (bir cümle), kurulum (tek komut), en kısa çalışan örnek, sonuç ya da ölçüm, lisans. Örnek kopyalanınca çalışmalıdır.
- **Lisans.** Lisans yoksa varsayılan telif hakkı geçerlidir: bütün haklar sende kalır ve kimse işi yeniden üretemez, dağıtamaz, türev çalışma yapamaz. GitHub kullanım koşulları herkese açık depoyu görüntüleme ve çatallama hakkı verir; kullanma hakkı vermez (GitHub Docs, "Licensing a repository"). Lisans dosyası kökte durur (`LICENSE`, `LICENSE.md` gibi); seçim için GitHub'ın choosealicense.com sitesi kullanılır. Bu dersteki küçük kütüphane MIT lisanslıdır: kısa ve serbesttir. Ultralytics örneğindeki AGPL-3.0 ise türev çalışmanın da aynı lisansla açılmasını ister.
- **Kurulum.** `pyproject.toml` ile `pip install -e .`; test bağımlılıkları ayrı grupta (`.[test]`).
- **Örnek.** README'deki örnek ve `docs/` sayfası. Örnekteki sayı testteki sayıyla aynıdır (0,898); fonksiyon değişirse test kalır. Testler belgeyi okumaz: belgedeki sayı yanlış yazılırsa test geçer. Belgenin kendisini sınamak için `pytest --doctest-glob='*.md'` gibi bir doctest adımı gerekir.
- **Ağırlık paylaşımı (Hugging Face Hub).** Ağırlık git deposuna konmaz; model deposuna yüklenir. Model deposunun `README.md` dosyası model kartıdır: üstte YAML üst verisi (`license`, `library_name`, `tags`, `datasets` gibi), altta metin. Kart modeli, amaçlanan kullanımı ve sınırlarını, eğitim ayarlarını, veri kümelerini ve değerlendirme sonuçlarını anlatır (Hugging Face, "Model Cards"). Giriş `hf auth login` ile yapılır; depo oluşturmak ve yüklemek için `write` izinli erişim jetonu gerekir. Bu dersin betiği kartı üretir, YAML başlığını denetler ve ağırlığın SHA-256 özetini karta yazar. Yükleme yapmaz.

```
# Yükleme (bu makinede çalıştırılmadı: hesap ve ağ gerekir)
# Önce terminalde: hf auth login
from huggingface_hub import HfApi, hf_hub_download

api = HfApi()
api.create_repo(repo_id="sen/digits-lojistik", exist_ok=True)
api.upload_folder(folder_path="hub_ornegi", repo_id="sen/digits-lojistik")

# Kullanıcı tarafı: dosya indirilir ve önbelleğe alınır
yol = hf_hub_download(repo_id="sen/digits-lojistik", filename="model.npz")
```

Satır satır: `create_repo` model deposunu açar; `exist_ok=True` varsa hata vermez. `upload_folder` klasörün içeriğini deponun köküne yükler; kökteki `.gitignore` dikkate alınır. `hf_hub_download` tek dosyayı indirir ve yerel önbelleğe yazar; sonraki çağrı önbellekten okur. Belirli bir sürüm için `revision` verilir; commit karması (hash) tam uzunlukta olmalıdır (Hugging Face Hub belgesi, "Quickstart" ve "Upload files"). Kullanıcı indirdiği dosyanın SHA-256 özetini model kartındakiyle karşılaştırarak doğru dosyayı aldığını denetler.

> **Sonuç: yayım.** README (ne, kurulum, örnek, sonuç, lisans) + `LICENSE` + `pyproject.toml` + model kartı (YAML üst veri, değerlendirme, sınırlar, SHA-256). Lisanssız depo kullanılamaz.

### Elle örnek

İki küçük hesap: yeni uygulamanın sayıları ve sorundaki hatalı çıktının nedeni. Bütün sayılar Kod bölümündeki çıktıyla aynıdır.

#### Örnek 1: sıralı ağırlıklar

*N* = 5 doğrulama değeri, sıralı: *v* = (0,80; 0,85; 0,85; 0,90; 0,95). Şekil 3 *n* = 2 için ağırlıkları gösterir.

![n eşit 2 için sıralı değerlerin ağırlıkları ve eşit değerlerin birleşmesi](gorsel/k1-sek-03.png)

*Şekil 3. *n* = 2 için *w*ᵢ = (2*i* − 1)/25. En büyük değer en büyük ağırlığı alır: iki çekilişin en büyüğü büyük değerlere kayar. İki 0,85'in ağırlıkları teleskop toplamla Denklem 8'in tek terimine birleşir (Teorem 1, 5. adım).*

![Türetme kartı: Örnek 1: sıralı ağırlıklar](gorsel/k1-tur-06.png)

*Türetme kartı: Örnek 1: sıralı ağırlıklar (adımlar numaralı).*

#### Örnek 2: sorundaki çıktının nedeni

Eski uygulama, *v* = (0,90; 0,92), *N* = 2.

![Türetme kartı: Örnek 2: sorundaki çıktının nedeni](gorsel/k1-tur-07.png)

*Türetme kartı: Örnek 2: sorundaki çıktının nedeni (adımlar numaralı).*

Üç durum da sessizdir: program çökmez, yanlış sayı tabloya girer. Sorun raporunun "beklenen davranış" satırı bu yüzden hata ister. Yeni modülün `test_gecersiz_girdi` testi bu üç durumu (ve NaN ile iki boyutlu girdiyi) sınar.

#### Örnek 3: çekme isteğinin boyutu ve Monte Carlo eşiği

![Türetme kartı: Örnek 3: çekme isteğinin boyutu ve Monte Carlo eşiği](gorsel/k1-tur-08.png)

*Türetme kartı: Örnek 3: çekme isteğinin boyutu ve Monte Carlo eşiği (adımlar numaralı).*

### Kod: modül, birim testi ve `pre-commit` yapılandırması

Dosya: `asama-9/kod/0010_katki_ornegi.py`. Betik küçük bir kütüphaneyi (`kucukolcut`) `kod/cikti/0010_kutuphane/` altına yazar ve katkının bütün adımlarını orada koşar. Müfredatın istediği üç parça betiğin içinde metin olarak durur ve depoya yazılır: modül (`MODUL_V1`, hakem sonrası `MODUL_V2`), birim testi (`TEST_V1` + `TEST_EK`) ve `pre-commit` yapılandırması (`PRE_COMMIT`). Ortam: Aşama 2 ortamı (Python 3.12.10, NumPy 2.5.5); bu ders için aynı ortama `pip install pytest ruff pre-commit` ile pytest 9.2.0, ruff 0.17.6 ve pre-commit 4.7.0 kuruldu. `pre-commit` kancaları ilk koşuda GitHub'dan indirilir; önbellek `asama-9/.denetim/0010_pre_commit_onbellek` altındadır. Kanca sürümleri (`pre-commit-hooks v6.0.0`, `ruff-pre-commit v0.17.6`) ve CI eylem sürümleri (`actions/checkout@v7`, `actions/setup-python@v7`) depoların etiket listesinden alındı. Son koşu bu makinede 26 saniye sürdü. İlk koşu kancaları indirdiği için yaklaşık 1,5 dakika sürdü.

```
"""Ders 0010 — Açık kaynağa katkı: küçük bir kütüphaneye yöntem eklemek.

Bu betik bir katkının bütün yaşamını bu makinede yürütür:
  1. Sorun (issue): eski uygulamadaki (Ders 07'deki beklenen_en_iyi) sessiz hatayı en küçük
     yeniden üretim örneğiyle gösterir; sürüm bilgisini toplar; sorun metnini yazar.
  2. Elle örnek: yeni (sıralama tabanlı) uygulamanın sayılarını, kaba kuvvetle ve eski
     uygulamayla karşılaştırır.
  3. Küçük kütüphane "kucukolcut": depo dosyalarını kod/cikti/0010_kutuphane/ altına yazar
     (modül, birim testi, ölçüm betiği, belge, pre-commit, CI, PR şablonu, lisans).
  4. CI'ı yerelde çalıştırır: .github/workflows/ci.yml içindeki run: adımlarını okur ve sırayla koşar.
  5. Hakem yorumu: yorumdaki durumu teste çevirir; test kalır; düzeltme sonrası geçer.
  6. pre-commit: git deposu kurar; ilk koşuda kancalar dosyaları düzeltir; ikinci koşuda geçer.
  7. Ölçüm betiğini çalıştırır: kaba kuvvet, eski uygulama, Monte Carlo, süre; iki PNG çizer.
  8. Kendi deposunu yayımlama: küçük bir ağırlık dosyası ve model kartı (Hugging Face Hub
     biçimi) üretir; YAML başlığını ve SHA-256 özetini denetler. Yükleme yapılmaz (ağ ve hesap ister).

Çalıştırma (depo kökünden):
  asama-2/.venv/Scripts/python.exe asama-9/kod/0010_katki_ornegi.py
Gerekenler: numpy, matplotlib, scikit-learn, pyyaml, pytest, ruff, pre-commit, git.
pre-commit kancaları ilk koşuda GitHub'dan indirilir (ağ gerekir); önbellek asama-9/.denetim/ altındadır.
"""

import hashlib
import itertools
import json
import os
import platform
import shlex
import shutil
import stat
import subprocess
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

BURASI = Path(__file__).resolve().parent
CIKTI = BURASI / "cikti"
DEPO = CIKTI / "0010_kutuphane"
ONBELLEK = BURASI.parent / ".denetim" / "0010_pre_commit_onbellek"
TOHUM = 0
ESIK_KESIN = 1e-12  # kaba kuvvet ve eski uygulama ile en büyük mutlak fark
ESIK_Z = 4.0  # Monte Carlo farkı en çok 4 standart hata


def baslik(metin):
    print(f"\n=== {metin} ===")


# ---------------------------------------------------------------- 1. Eski uygulama ve sorun
def beklenen_en_iyi_eski(degerler, n):
    """Ders 07'deki uygulama, değiştirilmeden kopyalandı (Dodge ve ark. Denklem 8)."""
    v = np.asarray(degerler, dtype=float)
    N = len(v)
    toplam = 0.0
    for u in np.unique(v):
        f_le = np.sum(v <= u) / N
        f_lt = np.sum(v < u) / N
        toplam += u * (f_le**n - f_lt**n)
    return toplam


def surum_bilgisi():
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "isletim_sistemi": f"{platform.system()} {platform.release()}",
    }


def sorun_metni(gozlenen, surum):
    satirlar = [
        "### Başlık: beklenen_en_iyi geçersiz n ve boş girdide hata vermeden sayı döndürüyor",
        "",
        "**En küçük yeniden üretim örneği**",
        "```python",
        "from ders07 import beklenen_en_iyi",
        "print(beklenen_en_iyi([0.90, 0.92], 0))    # n = 0",
        "print(beklenen_en_iyi([0.90, 0.92], 2.5))  # tamsayı olmayan n",
        "print(beklenen_en_iyi([], 3))              # boş girdi",
        "```",
        "**Beklenen davranış:** üç çağrı da hata verir (n >= 1 tamsayı; girdi boş değil).",
        f"**Gözlenen davranış:** {gozlenen[0]!r}, {gozlenen[1]!r}, {gozlenen[2]!r} döner; uyarı yok.",
        "**Sürümler:** "
        + ", ".join(f"{k} {v}" for k, v in surum.items()),
        "**Ek:** n >= 1 için sonuçlar doğru (kaba kuvvetle aynı). Sorun yalnız girdi denetiminde.",
    ]
    return "\n".join(satirlar)


# ---------------------------------------------------------------- 2. Yeni uygulama (elle örnek için)
def agirliklar(N, n):
    """w_i = (i/N)^n - ((i-1)/N)^n, i = 1..N (sıralı değerlerin ağırlıkları)."""
    p = np.arange(N + 1) / N
    return np.diff(p**n)


def kaba_kuvvet(v, n):
    """N^n sıralı n'liğin hepsini dolaşır; her n'liğin en büyüğünün ortalaması."""
    return float(np.mean([max(t) for t in itertools.product(v, repeat=n)]))


# ---------------------------------------------------------------- 3. Depo dosyaları
MODUL_V1 = '''\
"""Ayar bütçesine göre beklenen en iyi doğrulama değeri.

Kaynak: Dodge ve ark. (2019), "Show Your Work: Improved Reporting of Experimental
Results", Bölüm 3, Denklem 8. Değerler sıralanır; i. sıradaki değerin ağırlığı
(i/N)^n - ((i-1)/N)^n olur. Bu toplam Denklem 8 ile aynıdır (eşit değerlerin
ağırlıkları teleskop toplamla birleşir).
"""

from __future__ import annotations

import numbers

import numpy as np
from numpy.typing import ArrayLike

__all__ = ["beklenen_en_iyi", "beklenen_en_iyi_egrisi"]


def _degerleri_denetle(degerler: ArrayLike) -> np.ndarray:
    v = np.asarray(degerler, dtype=float)
    if v.ndim != 1:
        raise ValueError("degerler tek boyutlu olmalı")
    if v.size == 0:
        raise ValueError("degerler boş olamaz")
    if not np.all(np.isfinite(v)):
        raise ValueError("degerler NaN ya da sonsuz içeremez")
    return np.sort(v)


def _n_denetle(n: int) -> int:
    if not isinstance(n, numbers.Integral):
        raise TypeError("n tamsayı olmalı")
    if n < 1:
        raise ValueError("n en az 1 olmalı")
    return int(n)


def _agirliklar(N: int, n: np.ndarray) -> np.ndarray:
    p = np.arange(N + 1) / N
    return np.diff(p[None, :] ** n[:, None], axis=1)


def beklenen_en_iyi(degerler: ArrayLike, n: int) -> float:
    """N gözlemden, n denemelik bütçede beklenen en iyi değer (Denklem 8).

    Args:
        degerler: N doğrulama değeri (ör. rastgele aramanın N denemesi).
        n: Bütçe, deneme sayısı (n >= 1 tamsayı). n > N olabilir.

    Returns:
        Beklenen en iyi değer. n = 1 iken ortalamadır; her n için en büyük değeri aşmaz.
    """
    v = _degerleri_denetle(degerler)
    n = _n_denetle(n)
    return float(_agirliklar(v.size, np.array([n]))[0] @ v)


def beklenen_en_iyi_egrisi(degerler: ArrayLike, n_en_cok: int | None = None) -> np.ndarray:
    """n = 1, ..., n_en_cok için beklenen en iyi değerler (varsayılan n_en_cok = N)."""
    v = _degerleri_denetle(degerler)
    n_en_cok = v.size if n_en_cok is None else _n_denetle(n_en_cok)
    n = np.arange(1, n_en_cok + 1)
    return _agirliklar(v.size, n) @ v
'''

# Hakem yorumundan sonra: bool da Integral alt sınıfıdır; ayrıca reddedilir.
MODUL_V2 = MODUL_V1.replace(
    "    if not isinstance(n, numbers.Integral):\n",
    "    if isinstance(n, bool) or not isinstance(n, numbers.Integral):\n",
)

INIT = '''\
"""kucukolcut: deney sonuçları için küçük ölçüt yardımcıları."""

from kucukolcut.ayar_butcesi import beklenen_en_iyi, beklenen_en_iyi_egrisi
from kucukolcut.ozet import ortalama_std

__all__ = ["beklenen_en_iyi", "beklenen_en_iyi_egrisi", "ortalama_std"]
__version__ = "0.3.0"
'''

OZET = '''\
"""Kütüphanede önceden var olan modül: tohumlar üzerinde özet."""

import numpy as np


def ortalama_std(x):
    """Ortalama ve örneklem standart sapması (ddof=1)."""
    x = np.asarray(x, dtype=float)
    return float(x.mean()), float(x.std(ddof=1))
'''

TEST_V1 = '''\
import itertools

import numpy as np
import pytest

from kucukolcut import beklenen_en_iyi, beklenen_en_iyi_egrisi

ELLE = [0.80, 0.85, 0.85, 0.90, 0.95]


@pytest.mark.parametrize(("n", "beklenen"), [(1, 0.87), (2, 0.898), (3, 0.9132)])
def test_elle_ornek(n, beklenen):
    assert beklenen_en_iyi(ELLE, n) == pytest.approx(beklenen, abs=1e-12)


def test_kaba_kuvvetle_ayni():
    rng = np.random.default_rng(0)
    v = rng.integers(0, 4, size=5) / 4  # eşit değerler bilerek var
    for n in (1, 2, 3, 4):
        kaba = np.mean([max(t) for t in itertools.product(v, repeat=n)])
        assert beklenen_en_iyi(v, n) == pytest.approx(kaba, abs=1e-12)


def test_n1_ortalama_ve_ust_sinir():
    rng = np.random.default_rng(1)
    v = rng.normal(0.9, 0.02, size=40)
    egri = beklenen_en_iyi_egrisi(v, 200)
    assert egri[0] == pytest.approx(v.mean(), abs=1e-12)
    assert np.all(np.diff(egri) >= -1e-15)  # n ile azalmaz
    assert egri[-1] <= v.max() + 1e-15


def test_sira_kaydirma_olcekleme():
    rng = np.random.default_rng(2)
    v = rng.normal(size=30)
    a, b = 2.5, -1.0
    assert beklenen_en_iyi(v[::-1], 7) == pytest.approx(beklenen_en_iyi(v, 7), abs=1e-12)
    assert beklenen_en_iyi(a * v + b, 7) == pytest.approx(a * beklenen_en_iyi(v, 7) + b, abs=1e-12)


def test_egri_tek_degerle_ayni():
    egri = beklenen_en_iyi_egrisi(ELLE, 6)
    tek = [beklenen_en_iyi(ELLE, n) for n in range(1, 7)]
    assert np.allclose(egri, tek, rtol=0, atol=1e-12)


def test_monte_carlo():
    rng = np.random.default_rng(3)
    v = rng.normal(0.88, 0.02, size=30)
    R, n = 20_000, 5
    enbuyuk = rng.choice(v, size=(R, n), replace=True).max(axis=1)
    se = enbuyuk.std(ddof=1) / np.sqrt(R)
    assert abs(enbuyuk.mean() - beklenen_en_iyi(v, n)) <= 4 * se


@pytest.mark.parametrize(
    ("degerler", "n", "hata"),
    [
        ([0.9, 0.92], 0, ValueError),
        ([0.9, 0.92], 2.5, TypeError),
        ([], 3, ValueError),
        ([0.9, float("nan")], 2, ValueError),
        ([[0.9], [0.92]], 2, ValueError),
    ],
)
def test_gecersiz_girdi(degerler, n, hata):
    with pytest.raises(hata):
        beklenen_en_iyi(degerler, n)
'''

TEST_EK = '''

def test_bool_reddedilir():
    # Hakem yorumu: True, Integral alt sınıfıdır; sessizce n = 1 sayılmamalı.
    with pytest.raises(TypeError):
        beklenen_en_iyi(ELLE, True)
'''

OLCUM_TEMIZ = '''\
"""Ölçüm betiği: beklenen_en_iyi için doğruluk ve süre ölçümü.

Kullanım: python benchmarks/olcum_ayar_butcesi.py <cikti.json>
"""

import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kucukolcut import beklenen_en_iyi, beklenen_en_iyi_egrisi  # noqa: E402


def eski(degerler, n):
    """Önceki döngülü uygulama (karşılaştırma için)."""
    v = np.asarray(degerler, dtype=float)
    N = len(v)
    toplam = 0.0
    for u in np.unique(v):
        toplam += u * ((np.sum(v <= u) / N) ** n - (np.sum(v < u) / N) ** n)
    return toplam


def en_kisa_sure(f, tekrar=3):
    sureler = []
    for _ in range(tekrar):
        t0 = time.perf_counter()
        f()
        sureler.append(time.perf_counter() - t0)
    return min(sureler)


def main(yol):
    rng = np.random.default_rng(0)
    sonuc = {}

    # 1. Kaba kuvvet: N^n sıralı n'lik, eşit değerli küçük kümeler
    fark = 0.0
    for _ in range(20):
        v = rng.integers(0, 5, size=6) / 5
        for n in (1, 2, 3, 4):
            kaba = np.mean([max(t) for t in itertools.product(v, repeat=n)])
            fark = max(fark, abs(beklenen_en_iyi(v, n) - kaba))
    sonuc["kaba_kuvvet_en_buyuk_fark"] = fark

    # 2. Eski uygulamayla uyum: N = 200, üç ondalığa yuvarlanmış (eşitlik çok)
    v = np.round(rng.normal(0.9, 0.02, size=200), 3)
    egri = beklenen_en_iyi_egrisi(v, 50)
    sonuc["eski_en_buyuk_fark"] = max(abs(egri[n - 1] - eski(v, n)) for n in range(1, 51))
    sonuc["esit_deger_sayisi"] = int(v.size - np.unique(v).size)

    # 3. Monte Carlo: n çekilişin en büyüğünün ortalaması
    v = np.round(rng.normal(0.88, 0.02, size=30), 4)
    R = 20_000
    mc = []
    for n in (1, 2, 3, 5, 10, 20, 30):
        enbuyuk = rng.choice(v, size=(R, n), replace=True).max(axis=1)
        ort, se = enbuyuk.mean(), enbuyuk.std(ddof=1) / np.sqrt(R)
        formul = beklenen_en_iyi(v, n)
        mc.append({"n": n, "formul": formul, "mc": ort, "se": se, "z": (ort - formul) / se})
    sonuc["monte_carlo"] = mc
    sonuc["mc_degerler"] = v.tolist()
    sonuc["mc_egri"] = beklenen_en_iyi_egrisi(v, 30).tolist()

    # 4. Süre: n = 1..20 eğrisi, N büyürken
    sure = []
    for N in (100, 300, 1000, 3000):
        v = np.round(rng.normal(0.9, 0.02, size=N), 4)
        t_eski = en_kisa_sure(lambda v=v: [eski(v, n) for n in range(1, 21)])
        t_yeni = en_kisa_sure(lambda v=v: beklenen_en_iyi_egrisi(v, 20))
        sure.append({"N": N, "eski_s": t_eski, "yeni_s": t_yeni})
    sonuc["sure"] = sure

    Path(yol).write_text(json.dumps(sonuc, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1])
'''

# pre-commit gösterimi için kirli sürüm: kullanılmayan içe aktarma ve biçimsiz atama.
OLCUM_KIRLI = OLCUM_TEMIZ.replace("import json\n", "import json\nimport os\n", 1).replace(
    "    sonuc = {}\n", "    sonuc={}\n", 1
)

PYPROJECT = """\
[project]
name = "kucukolcut"
version = "0.3.0"
description = "Deney sonuçları için küçük ölçüt yardımcıları"
license = "MIT"
requires-python = ">=3.10"
dependencies = ["numpy>=1.24"]

[project.optional-dependencies]
test = ["pytest>=8", "ruff"]

[tool.ruff]
line-length = 100
target-version = "py310"

[tool.ruff.lint]
select = ["E", "F", "I", "B", "UP"]

[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = ["src"]
"""

PRE_COMMIT = """\
repos:
  - repo: https://github.com/pre-commit/pre-commit-hooks
    rev: v6.0.0
    hooks:
      - id: trailing-whitespace
      - id: end-of-file-fixer
      - id: check-yaml
  - repo: https://github.com/astral-sh/ruff-pre-commit
    rev: v0.17.6
    hooks:
      - id: ruff-check
        args: [--fix]
      - id: ruff-format
  - repo: local
    hooks:
      - id: pytest
        name: pytest
        entry: python -m pytest -q
        language: unsupported
        pass_filenames: false
        types: [python]
"""

CI = """\
name: ci
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
      - uses: actions/setup-python@v7
        with:
          python-version: "3.12"
      - run: python -m pip install -e .[test]
      - run: python -m ruff check --output-format=concise .
      - run: python -m ruff format --check .
      - run: python -m pytest -q
"""

PR_SABLON = """\
## Ne değişiyor
<!-- Tek konu. Bir cümle. -->

## Neden
<!-- Bağlı sorun: #... -->

## Nasıl sınandı
- [ ] `python -m pytest -q`
- [ ] `pre-commit run --all-files`

## Ölçüm (gerekiyorsa)
<!-- Önce / sonra; komut ve donanım -->

## Belge
- [ ] docstring
- [ ] docs/ ve CHANGELOG.md
"""

CONTRIBUTING = """\
# Katkı rehberi

1. Önce bir sorun (issue) aç ya da var olanı seç; büyük değişikliği önce tartış.
2. Depoyu çatalla (fork); `main`'den yeni bir dal aç.
3. `pip install -e .[test]` ve `pre-commit install` çalıştır.
4. Her yeni davranış için test yaz; `python -m pytest -q` geçmeli.
5. Çekme isteğini (pull request) şablona göre doldur. Bir istek, bir konu.

Davranış kuralları: CODE_OF_CONDUCT.md.
"""

CODE_OF_CONDUCT = """\
# Davranış kuralları

- Saygılı ve yapıcı yaz; kişiyi değil kodu eleştir.
- Taciz, aşağılama ve kişisel saldırı kabul edilmez.
- Sorunu bakımcılara sorun takipçisinden bildir.
"""

BELGE_KIRLI = """\
# Ayar bütçesi: beklenen en iyi değer

`beklenen_en_iyi(degerler, n)` N doğrulama değerinden, n denemelik bütçede beklenen
en iyi değeri verir (Dodge ve ark., 2019, Denklem 8).   \n
```python
from kucukolcut import beklenen_en_iyi_egrisi

egri = beklenen_en_iyi_egrisi([0.80, 0.85, 0.85, 0.90, 0.95])
# [0.87, 0.898, 0.9132, 0.92296, 0.929712]
```

Sınırlar: denemeler bağımsız ve aynı dağılımlı olmalıdır (rastgele arama).
Izgara aramasında varsayım bozulur.
"""

CHANGELOG_KIRLI = """\
# Değişiklik günlüğü

## Yayımlanmamış
- Eklendi: `beklenen_en_iyi`, `beklenen_en_iyi_egrisi` (Dodge ve ark., 2019, Denklem 8).
- Ölçüm: `benchmarks/olcum_ayar_butcesi.py`."""  # son satır sonu yok: end-of-file-fixer ekler

README = """\
# kucukolcut

Deney sonuçları için küçük ölçüt yardımcıları.

## Kurulum
    pip install -e .

## Örnek
    from kucukolcut import ortalama_std, beklenen_en_iyi
    print(ortalama_std([97.6, 97.8, 97.3]))
    print(beklenen_en_iyi([0.80, 0.85, 0.85, 0.90, 0.95], 2))  # 0.898

## Ölçüm
    python benchmarks/olcum_ayar_butcesi.py olcum.json
Eski kaba kuvvet ile kapalı formülü N = 100, 300, 1000, 3000 için karşılaştırır.

## Lisans
MIT. Ayrıntı: LICENSE.
"""

LISANS = """\
MIT License

Copyright (c) 2026 kucukolcut katkıcıları

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""


def yaz(yol, icerik):
    yol = DEPO / yol
    yol.parent.mkdir(parents=True, exist_ok=True)
    yol.write_text(icerik, encoding="utf-8", newline="\n")


def salt_okunur_sil(islev, yol, _):
    os.chmod(yol, stat.S_IWRITE)  # .git nesneleri Windows'ta salt okunur
    islev(yol)


def depoyu_kur():
    if DEPO.exists():
        shutil.rmtree(DEPO, onexc=salt_okunur_sil)
    dosyalar = {
        "pyproject.toml": PYPROJECT,
        "README.md": README,
        "LICENSE": LISANS,
        "CONTRIBUTING.md": CONTRIBUTING,
        "CODE_OF_CONDUCT.md": CODE_OF_CONDUCT,
        ".pre-commit-config.yaml": PRE_COMMIT,
        ".github/workflows/ci.yml": CI,
        ".github/pull_request_template.md": PR_SABLON,
        "src/kucukolcut/__init__.py": INIT,
        "src/kucukolcut/ozet.py": OZET,
        # --- çekme isteğinin ekledikleri ---
        "src/kucukolcut/ayar_butcesi.py": MODUL_V1,
        "tests/test_ayar_butcesi.py": TEST_V1,
        "benchmarks/olcum_ayar_butcesi.py": OLCUM_KIRLI,
        "docs/ayar_butcesi.md": BELGE_KIRLI,
        "CHANGELOG.md": CHANGELOG_KIRLI,
    }
    for yol, icerik in dosyalar.items():
        yaz(yol, icerik)
    return dosyalar


def ortam():
    env = dict(os.environ)
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
    env["PRE_COMMIT_HOME"] = str(ONBELLEK)
    env["PYTHONUTF8"] = "1"
    return env


def calistir(komut, goster=True, atla=()):
    """Komutu depo kökünde çalıştırır; çıkış kodunu ve çıktıyı döndürür."""
    s = subprocess.run(komut, cwd=DEPO, env=ortam(), capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    metin = (s.stdout + s.stderr).rstrip()
    satirlar = [x for x in metin.splitlines() if not any(x.startswith(a) for a in atla)]
    if goster and satirlar:
        print(textwrap.indent("\n".join(satirlar), "  | "))
    return s.returncode, metin


def python_komutu(satir):
    parca = shlex.split(satir)
    if parca[0] == "python":
        parca[0] = sys.executable
    return parca


def ci_yerel():
    """ci.yml'deki run: adımlarını sırayla koşar; pip kurulumu yerelde atlanır."""
    kodlar = []
    adimlar = [a["run"] for a in yaml.safe_load(CI)["jobs"]["test"]["steps"] if "run" in a]
    for satir in adimlar:
        if "pip install" in satir:
            print(f"$ {satir}   [yerelde atlandı: ortam hazır]")
            continue
        print(f"$ {satir}")
        kod, _ = calistir(python_komutu(satir))
        print(f"  çıkış kodu = {kod}")
        kodlar.append(kod)
    return kodlar


# ---------------------------------------------------------------- 8. Model kartı
def model_karti_uret():
    from sklearn.datasets import load_digits
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split

    X, y = load_digits(return_X_y=True)
    X = X / 16.0
    Xe, Xt, ye, yt = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)
    model = LogisticRegression(max_iter=2000).fit(Xe, ye)
    dogruluk = 100 * model.score(Xt, yt)
    klasor = DEPO / "hub_ornegi"
    klasor.mkdir(parents=True, exist_ok=True)
    agirlik = klasor / "model.npz"
    with open(agirlik, "wb") as f:  # sabit içerik: aynı veri, aynı ağırlık
        np.savez(f, W=model.coef_.astype(np.float32), b=model.intercept_.astype(np.float32))
    ozet = hashlib.sha256(agirlik.read_bytes()).hexdigest()
    kart = f"""---
license: mit
library_name: numpy
tags:
- image-classification
- digits
datasets:
- sklearn-digits
metrics:
- accuracy
---
# digits-lojistik (örnek)

8x8 rakam görüntüleri için lojistik regresyon. Ders 10 örneğidir; üretimde kullanma.

## Değerlendirme
- Test doğruluğu: {dogruluk:.2f} (450 örnek, stratify, random_state=0)

## Dosyalar
- `model.npz`: W (10x64), b (10); float32
- SHA-256: `{ozet}`

## Sınırlar
Yalnız sklearn digits dağılımında sınandı. Girdi 0-16 aralığından 16'ya bölünür.
"""
    (klasor / "README.md").write_text(kart, encoding="utf-8", newline="\n")
    bas = yaml.safe_load(kart.split("---")[1])
    return dogruluk, agirlik.stat().st_size, ozet, bas


# ---------------------------------------------------------------- ana akış
def main():
    np.set_printoptions(precision=6, suppress=True)
    CIKTI.mkdir(exist_ok=True)

    baslik("1. Sorun raporu: en küçük yeniden üretim örneği (eski uygulama)")
    gozlenen = [
        float(beklenen_en_iyi_eski([0.90, 0.92], 0)),
        float(beklenen_en_iyi_eski([0.90, 0.92], 2.5)),
        float(beklenen_en_iyi_eski([], 3)),
    ]
    print("n = 0      ->", gozlenen[0])
    print("n = 2.5    ->", round(gozlenen[1], 6))
    print("boş girdi  ->", gozlenen[2])
    print("neden n = 0 sıfır: 0.0**0 =", 0.0**0, "-> her terim u*(1 - 1) = 0")
    print()
    print(sorun_metni([gozlenen[0], round(gozlenen[1], 6), gozlenen[2]], surum_bilgisi()))

    baslik("2. Elle örnek: v = [0.80, 0.85, 0.85, 0.90, 0.95]")
    v = np.array([0.80, 0.85, 0.85, 0.90, 0.95])
    for n in (1, 2, 3):
        w = agirliklar(v.size, n)
        yeni = float(w @ v)
        print(f"n={n}: w*{v.size**n} = {np.round(w * v.size**n).astype(int)}, "
              f"toplam w = {w.sum():.6f}, E = {yeni:.6f}, kaba kuvvet = {kaba_kuvvet(v, n):.6f}, "
              f"eski = {beklenen_en_iyi_eski(v, n):.6f}")
    sayim = {}
    for t in itertools.product(v, repeat=2):
        sayim[max(t)] = sayim.get(max(t), 0) + 1
    print("n=2, 25 çiftin en büyüğü (değer: sayı):", {float(k): c for k, c in sorted(sayim.items())})

    baslik("3. Kütüphane deposu: kucukolcut (kod/cikti/0010_kutuphane)")
    dosyalar = depoyu_kur()
    pr = ["src/kucukolcut/ayar_butcesi.py", "tests/test_ayar_butcesi.py",
          "benchmarks/olcum_ayar_butcesi.py", "docs/ayar_butcesi.md", "CHANGELOG.md"]
    for yol, icerik in dosyalar.items():
        isaret = "+" if yol in pr else " "
        print(f" {isaret} {yol:40s} {icerik.count(chr(10)) + (not icerik.endswith(chr(10))):4d} satır")
    toplam = sum(dosyalar[y].count("\n") + (not dosyalar[y].endswith("\n")) for y in pr)
    print(f"Çekme isteğinin eklediği: {len(pr)} dosya, {toplam} satır (eşik: 400 satır altı)")

    baslik("4. CI'ı yerelde çalıştırma (.github/workflows/ci.yml içindeki run: adımları)")
    ci_yerel()

    baslik("5. Hakem yorumu: 'beklenen_en_iyi(v, True) sessizce n = 1 sayıyor'")
    yaz("tests/test_ayar_butcesi.py", TEST_V1 + TEST_EK)
    print("Önce test eklendi (düzeltmeden önce):")
    kod1, _ = calistir([sys.executable, "-m", "pytest", "-q", "--tb=line", "-p", "no:cacheprovider"])
    print(f"  çıkış kodu = {kod1} (beklenen: 1, test kalmalı)")
    yaz("src/kucukolcut/ayar_butcesi.py", MODUL_V2)
    print("Düzeltmeden sonra:")
    kod2, _ = calistir([sys.executable, "-m", "pytest", "-q", "--tb=line", "-p", "no:cacheprovider"])
    print(f"  çıkış kodu = {kod2} (beklenen: 0)")

    baslik("6. pre-commit: kancalar ([INFO] satırları atlandı)")
    calistir(["git", "init", "-q"], goster=False)
    calistir(["git", "config", "core.autocrlf", "false"], goster=False)
    calistir(["git", "add", "-A"], goster=False)
    print("1. koşu (kirli dosyalarla):")
    kod_a, _ = calistir([sys.executable, "-m", "pre_commit", "run", "--all-files"], atla=("[INFO]",))
    print(f"  çıkış kodu = {kod_a}")
    calistir(["git", "add", "-A"], goster=False)
    print("2. koşu (kancaların düzelttiği dosyalarla):")
    kod_b, _ = calistir([sys.executable, "-m", "pre_commit", "run", "--all-files"], atla=("[INFO]",))
    print(f"  çıkış kodu = {kod_b}")
    olcum_dosya = (DEPO / "benchmarks/olcum_ayar_butcesi.py").read_text(encoding="utf-8")
    print("ölçüm betiği temiz sürümle aynı:", olcum_dosya == OLCUM_TEMIZ)
    print("CHANGELOG.md satır sonuyla bitiyor:",
          (DEPO / "CHANGELOG.md").read_text(encoding="utf-8").endswith("\n"))
    print("CI yeniden (yerelde):")
    kodlar = ci_yerel()
    print("bütün CI adımları geçti:", all(k == 0 for k in kodlar))

    baslik("7. Ölçüm betiği: benchmarks/olcum_ayar_butcesi.py")
    json_yol = CIKTI / "0010_olcum.json"
    kod_o, _ = calistir([sys.executable, "benchmarks/olcum_ayar_butcesi.py", str(json_yol)])
    print("çıkış kodu =", kod_o)
    s = json.loads(json_yol.read_text(encoding="utf-8"))
    print(f"kaba kuvvet ile en büyük fark : {s['kaba_kuvvet_en_buyuk_fark']:.2e} "
          f"(eşik {ESIK_KESIN:.0e}) -> {s['kaba_kuvvet_en_buyuk_fark'] <= ESIK_KESIN}")
    print(f"eski uygulama ile en büyük fark: {s['eski_en_buyuk_fark']:.2e} "
          f"(N=200, {s['esit_deger_sayisi']} eşit değer, n=1..50) -> {s['eski_en_buyuk_fark'] <= ESIK_KESIN}")
    print("Monte Carlo (R = 20000):")
    print("   n   formül     MC         SE        z")
    for r in s["monte_carlo"]:
        print(f"  {r['n']:2d}  {r['formul']:.6f}  {r['mc']:.6f}  {r['se']:.2e}  {r['z']:+.2f}")
    zmax = max(abs(r["z"]) for r in s["monte_carlo"])
    print(f"en büyük |z| = {zmax:.2f} (eşik {ESIK_Z}) -> {zmax <= ESIK_Z}")
    print("Süre (n = 1..20 eğrisi, 3 tekrarın en kısası):")
    for r in s["sure"]:
        print(f"  N={r['N']:5d}  eski {r['eski_s'] * 1e3:9.2f} ms   yeni {r['yeni_s'] * 1e3:7.3f} ms"
              f"   hızlanma {r['eski_s'] / r['yeni_s']:7.1f}x")

    baslik("8. Kendi deposunu yayımlama: model kartı ve ağırlık (yükleme yapılmadı)")
    dogruluk, boyut, ozet, bas = model_karti_uret()
    print(f"test doğruluğu = {dogruluk:.2f}, model.npz = {boyut} bayt")
    print("SHA-256 =", ozet)
    print("YAML başlığı:", bas)
    eksik = [a for a in ("license", "library_name", "tags") if a not in bas]
    print("zorunlu alan eksik:", eksik or "yok")

    # ---------------------------------------------------------------- şekiller
    mc = s["monte_carlo"]
    egri = np.array(s["mc_egri"])
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(np.arange(1, 31), egri, color="tab:blue", label="formül (Denklem 8, sıralı ağırlık)")
    ax.errorbar([r["n"] for r in mc], [r["mc"] for r in mc], yerr=[2 * r["se"] for r in mc],
                fmt="o", color="tab:orange", capsize=3, label="Monte Carlo ± 2 SE (R = 20000)")
    ax.axhline(max(s["mc_degerler"]), ls=":", color="gray", label="gözlenen en büyük")
    ax.axhline(np.mean(s["mc_degerler"]), ls="--", color="gray", lw=0.8, label="ortalama (n = 1)")
    ax.set_xlabel("bütçe n (deneme sayısı)")
    ax.set_ylabel("beklenen en iyi doğrulama değeri")
    ax.set_title("Ölçüm betiği: formül ile simülasyon aynı (N = 30)")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(CIKTI / "0010_dogrulama.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    N = [r["N"] for r in s["sure"]]
    ax.loglog(N, [r["eski_s"] * 1e3 for r in s["sure"]], "o-", label="eski: benzersiz değer döngüsü")
    ax.loglog(N, [r["yeni_s"] * 1e3 for r in s["sure"]], "s-", label="yeni: sıralama + ağırlık")
    ax.set_xlabel("gözlem sayısı N")
    ax.set_ylabel("süre (ms), n = 1..20 eğrisi")
    ax.set_title("Ölçüm betiği: süre karşılaştırması")
    ax.legend(fontsize=8)
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(CIKTI / "0010_sure.png", dpi=130)
    plt.close(fig)
    print("\nPNG: cikti/0010_dogrulama.png, cikti/0010_sure.png")


if __name__ == "__main__":
    main()
```

#### Satır satır açıklama

- **Sabitler.** `DEPO` küçük kütüphanenin klasörüdür; her koşuda silinip yeniden yazılır. `ESIK_KESIN = 1e-12` kaba kuvvet ve eski uygulama karşılaştırmasının eşiğidir (Teorem 1-2: tam eşitlik, fark yalnız yuvarlama). `ESIK_Z = 4.0` Monte Carlo eşiğidir (Bölüm 7).
- **`beklenen_en_iyi_eski`.** Ders 9.2, Konu 3'teki fonksiyonun değiştirilmemiş kopyası. Sorunun en küçük örneği bu fonksiyonla üretilir.
- **`surum_bilgisi`, `sorun_metni`.** Sürümü kodla toplar; sorun raporunu dört zorunlu parçayla yazar (Bölüm 4).
- **`agirliklar`, `kaba_kuvvet`.** Elle örneğin doğrulaması: `np.diff(p**n)` ağırlıkları *w*ᵢ(*n*) verir; `itertools.product(v, repeat=n)` *N*ⁿ sıralı *n*'liğin hepsini dolaşır (Teorem 2).
- **`MODUL_V1`.** Eklenen modül. `_degerleri_denetle` tek boyut, boş olmama ve sonluluk denetler, sonra sıralar. `_n_denetle` tamsayı ve *n* ≥ 1 denetler. `_agirliklar` *p* = (0, 1/*N*, …, 1) vektörünü kurar; `p[None, :] ** n[:, None]` her *n* için bir satır üretir; `np.diff(..., axis=1)` ardışık farkları alır: satır *n*, sütun *i* için *w*ᵢ(*n*). `beklenen_en_iyi` tek satırı sıralı vektörle çarpar (Teorem 1). `beklenen_en_iyi_egrisi` bütün matrisi bir kez çarpar. Docstring Google biçimindedir ve kaynak denklemi verir.
- **`MODUL_V2`.** Hakem yorumundan sonraki tek satırlık değişiklik: `isinstance(n, bool) or`.
- **`TEST_V1`.** On üç test: elle örnek (3 parametre), kaba kuvvet (eşit değerli küme, *n* = 1..4), ortalama-azalmama-üst sınır, sıra ve doğrusal dönüşüm, eğri ile tek değer uyumu, Monte Carlo (4 SE), geçersiz girdi (5 parametre). Her test Bölüm 7'deki bir özelliğe karşılık gelir. `TEST_EK` hakem yorumunun testidir.
- **`OLCUM_TEMIZ` ve `OLCUM_KIRLI`.** Ölçüm betiği: kaba kuvvet (20 rastgele küme), eski uygulamayla uyum (*N* = 200, çok sayıda eşit değer), Monte Carlo (*R* = 20 000, yedi *n*), süre (*N* = 100..3000, 3 tekrarın en kısası). Kirli sürüm, pre-commit'in yakalaması için kullanılmayan bir içe aktarma ve biçimsiz bir atama taşır.
- **`PYPROJECT`, `PRE_COMMIT`, `CI`.** Proje üst verisi, ruff kuralları ve pytest ayarı (`pythonpath = ["src"]`: kurulum olmadan içe aktarma). pre-commit: genel kancalar, `ruff-check --fix` sonra `ruff-format`, sonra yerel `pytest`. CI: dört `run:` adımı.
- **`BELGE_KIRLI`, `CHANGELOG_KIRLI`.** Belge sayfasında satır sonu boşluğu, değişiklik günlüğünde eksik son satır sonu vardır; pre-commit bunları düzeltir.
- **`calistir`, `ortam`.** Komutu depo kökünde koşar. `PATH`'in başına ortamın `Scripts` klasörü eklenir: yerel kancadaki `python` bu ortamı bulur. `PRE_COMMIT_HOME` önbelleği ders klasörüne taşır. `atla` verilen önekli satırları gizler (yalnız `[INFO]` satırları için kullanıldı).
- **`ci_yerel`.** `ci.yml`'yi YAML olarak okur; her `run:` satırını sırayla koşar; `pip install` adımı yerelde atlanır (ortam hazır).
- **`model_karti_uret`.** Rakam verisinde lojistik regresyon eğitir (Ders 9.2, Konu 2'deki bölme ayarı), ağırlığı `model.npz` olarak yazar, SHA-256 özetini alır ve model kartını YAML başlığıyla yazar; başlığı `yaml.safe_load` ile geri okuyup zorunlu alanları denetler.
- **`main`.** Sekiz bölüm sırayla: sorun, elle örnek, depo, CI (kirli), hakem yorumu, pre-commit (iki koşu) ve CI (temiz), ölçüm, model kartı; sonra iki PNG.

#### Çıktı

```
=== 1. Sorun raporu: en küçük yeniden üretim örneği (eski uygulama) ===
n = 0      -> 0.0
n = 2.5    -> 0.916464
boş girdi  -> 0.0
neden n = 0 sıfır: 0.0**0 = 1.0 -> her terim u*(1 - 1) = 0

### Başlık: beklenen_en_iyi geçersiz n ve boş girdide hata vermeden sayı döndürüyor

**En küçük yeniden üretim örneği**
```python
from ders07 import beklenen_en_iyi
print(beklenen_en_iyi([0.90, 0.92], 0))    # n = 0
print(beklenen_en_iyi([0.90, 0.92], 2.5))  # tamsayı olmayan n
print(beklenen_en_iyi([], 3))              # boş girdi
```
**Beklenen davranış:** üç çağrı da hata verir (n >= 1 tamsayı; girdi boş değil).
**Gözlenen davranış:** 0.0, 0.916464, 0.0 döner; uyarı yok.
**Sürümler:** python 3.12.10, numpy 2.5.5, isletim_sistemi Windows 11
**Ek:** n >= 1 için sonuçlar doğru (kaba kuvvetle aynı). Sorun yalnız girdi denetiminde.

=== 2. Elle örnek: v = [0.80, 0.85, 0.85, 0.90, 0.95] ===
n=1: w*5 = [1 1 1 1 1], toplam w = 1.000000, E = 0.870000, kaba kuvvet = 0.870000, eski = 0.870000
n=2: w*25 = [1 3 5 7 9], toplam w = 1.000000, E = 0.898000, kaba kuvvet = 0.898000, eski = 0.898000
n=3: w*125 = [ 1  7 19 37 61], toplam w = 1.000000, E = 0.913200, kaba kuvvet = 0.913200, eski = 0.913200
n=2, 25 çiftin en büyüğü (değer: sayı): {0.8: 1, 0.85: 8, 0.9: 7, 0.95: 9}

=== 3. Kütüphane deposu: kucukolcut (kod/cikti/0010_kutuphane) ===
   pyproject.toml                             21 satır
   README.md                                  18 satır
   LICENSE                                    21 satır
   CONTRIBUTING.md                             9 satır
   CODE_OF_CONDUCT.md                          5 satır
   .pre-commit-config.yaml                    21 satır
   .github/workflows/ci.yml                   14 satır
   .github/pull_request_template.md           16 satır
   src/kucukolcut/__init__.py                  7 satır
   src/kucukolcut/ozet.py                      9 satır
 + src/kucukolcut/ayar_butcesi.py             63 satır
 + tests/test_ayar_butcesi.py                 68 satır
 + benchmarks/olcum_ayar_butcesi.py           83 satır
 + docs/ayar_butcesi.md                       14 satır
 + CHANGELOG.md                                5 satır
Çekme isteğinin eklediği: 5 dosya, 233 satır (eşik: 400 satır altı)

=== 4. CI'ı yerelde çalıştırma (.github/workflows/ci.yml içindeki run: adımları) ===
$ python -m pip install -e .[test]   [yerelde atlandı: ortam hazır]
$ python -m ruff check --output-format=concise .
  | benchmarks\olcum_ayar_butcesi.py:8:8: F401 [*] `os` imported but unused
  | Found 1 error.
  | [*] 1 fixable with `--fix`.
  çıkış kodu = 1
$ python -m ruff format --check .
  | unformatted: File would be reformatted
  |   --> benchmarks\olcum_ayar_butcesi.py:40:10
  |    |
  | 39 |     rng = np.random.default_rng(0)
  |    -     sonuc={}
  | 40 +     sonuc = {}
  | 41 |
  |    |

  | 1 file would be reformatted, 10 files already formatted
  çıkış kodu = 1
$ python -m pytest -q
  | .............                                                            [100%]
  | 13 passed in 0.61s
  çıkış kodu = 0

=== 5. Hakem yorumu: 'beklenen_en_iyi(v, True) sessizce n = 1 sayıyor' ===
Önce test eklendi (düzeltmeden önce):
  | .............F                                                           [100%]
  | ================================== FAILURES ===================================
  | E   Failed: DID NOT RAISE TypeError
  | C:\iyex\githup\ml-yol-haritasi\asama-9\kod\cikti\0010_kutuphane\tests\test_ayar_butcesi.py:73: Failed: DID NOT RAISE TypeError
  | =========================== short test summary info ===========================
  | FAILED tests/test_ayar_butcesi.py::test_bool_reddedilir - Failed: DID NOT RAI...
  | 1 failed, 13 passed in 0.56s
  çıkış kodu = 1 (beklenen: 1, test kalmalı)
Düzeltmeden sonra:
  | ..............                                                           [100%]
  | 14 passed in 0.42s
  çıkış kodu = 0 (beklenen: 0)

=== 6. pre-commit: kancalar ([INFO] satırları atlandı) ===
1. koşu (kirli dosyalarla):
  | trim trailing whitespace.................................................Failed
  | - hook id: trailing-whitespace
  | - exit code: 1
  | - files were modified by this hook

  | Fixing docs/ayar_butcesi.md

  | fix end of files.........................................................Failed
  | - hook id: end-of-file-fixer
  | - exit code: 1
  | - files were modified by this hook

  | Fixing CHANGELOG.md

  | check yaml...............................................................Passed
  | ruff check...............................................................Failed
  | - hook id: ruff-check
  | - files were modified by this hook

  | Found 1 error (1 fixed, 0 remaining).

  | ruff format..............................................................Failed
  | - hook id: ruff-format
  | - files were modified by this hook

  | 1 file reformatted, 10 files left unchanged

  | pytest...................................................................Passed
  çıkış kodu = 1
2. koşu (kancaların düzelttiği dosyalarla):
  | trim trailing whitespace.................................................Passed
  | fix end of files.........................................................Passed
  | check yaml...............................................................Passed
  | ruff check...............................................................Passed
  | ruff format..............................................................Passed
  | pytest...................................................................Passed
  çıkış kodu = 0
ölçüm betiği temiz sürümle aynı: True
CHANGELOG.md satır sonuyla bitiyor: True
CI yeniden (yerelde):
$ python -m pip install -e .[test]   [yerelde atlandı: ortam hazır]
$ python -m ruff check --output-format=concise .
  | All checks passed!
  çıkış kodu = 0
$ python -m ruff format --check .
  | 11 files already formatted
  çıkış kodu = 0
$ python -m pytest -q
  | ..............                                                           [100%]
  | 14 passed in 0.15s
  çıkış kodu = 0
bütün CI adımları geçti: True

=== 7. Ölçüm betiği: benchmarks/olcum_ayar_butcesi.py ===
çıkış kodu = 0
kaba kuvvet ile en büyük fark : 2.22e-16 (eşik 1e-12) -> True
eski uygulama ile en büyük fark: 4.44e-16 (N=200, 121 eşit değer, n=1..50) -> True
Monte Carlo (R = 20000):
   n   formül     MC         SE        z
   1  0.873193  0.873373  1.45e-04  +1.24
   2  0.883831  0.883985  1.37e-04  +1.13
   3  0.889828  0.889966  1.38e-04  +1.00
   5  0.897586  0.897751  1.39e-04  +1.19
  10  0.908323  0.908519  1.34e-04  +1.46
  20  0.918698  0.918631  1.19e-04  -0.57
  30  0.924212  0.924200  1.05e-04  -0.12
en büyük |z| = 1.46 (eşik 4.0) -> True
Süre (n = 1..20 eğrisi, 3 tekrarın en kısası):
  N=  100  eski     11.52 ms   yeni   0.044 ms   hızlanma   260.7x
  N=  300  eski     33.47 ms   yeni   0.094 ms   hızlanma   355.3x
  N= 1000  eski     92.61 ms   yeni   0.337 ms   hızlanma   274.5x
  N= 3000  eski    201.19 ms   yeni   1.034 ms   hızlanma   194.7x

=== 8. Kendi deposunu yayımlama: model kartı ve ağırlık (yükleme yapılmadı) ===
test doğruluğu = 96.89, model.npz = 3090 bayt
SHA-256 = c30a53d7bc8f0c1b742e4fa7f5bd832ee248470e3376cb51956943cdb938c317
YAML başlığı: {'license': 'mit', 'library_name': 'numpy', 'tags': ['image-classification', 'digits'], 'datasets': ['sklearn-digits'], 'metrics': ['accuracy']}
zorunlu alan eksik: yok

PNG: cikti/0010_dogrulama.png, cikti/0010_sure.png
```

**Doğrulama özeti.**

- **Sorun.** Eski uygulama *n* = 0, *n* = 2,5 ve boş girdide hata vermeden 0,0; 0,916464; 0,0 döndü. Elle örnek 2 ile aynı.
- **Elle örnek.** *n* = 1, 2, 3 için 0,87; 0,898; 0,9132. Yeni formül, kaba kuvvet ve eski uygulama aynı. Ağırlıklar (×*N*ⁿ) 1-3-5-7-9 ve 1-7-19-37-61; toplam her *n*'de 1. Çift sayımı 1, 8, 7, 9.
- **CI (kirli).** `ruff check` kullanılmayan `os` içe aktarmasını, `ruff format --check` biçimsiz atamayı yakaladı (çıkış kodu 1); testler geçti (13). CI kırmızıya dönmeden hata yerelde görüldü.
- **Hakem yorumu.** Yeni test düzeltmeden önce kaldı (1 kaldı, 13 geçti; çıkış 1). Tek satırlık düzeltmeden sonra 14 geçti (çıkış 0).
- **pre-commit.** 1. koşuda dört kanca dosya düzeltti (çıkış 1). 2. koşuda altı kanca geçti (çıkış 0). Düzeltilen ölçüm betiği temiz sürümle birebir aynı. Sonra CI yerelde yeniden koşuldu: üç adım da 0.
- **Ölçüm.** Kaba kuvvetle en büyük fark 2,2·10⁻¹⁶, eski uygulamayla 4,4·10⁻¹⁶ (eşik 10⁻¹²). Monte Carlo'da en büyük |*z*| = 1,46 (eşik 4). Süre: *n* = 1..20 eğrisinde yeni uygulama bu makinede 195-355 kat hızlı. Süreler makineye ve koşuya göre değişir; oran büyüklüğü kalır.
- **Yayım.** Model kartı YAML başlığı okundu; `license`, `library_name`, `tags` var. Test doğruluğu %96,89. Bölme Ders 9.2, Konu 2'deki resmî bölmeyle aynıdır; Ders 9.2, Konu 2'deki lojistik regresyon temel çizgisi de %96,89 vermişti.

![Beklenen en iyi doğrulama değeri eğrisi ve Monte Carlo noktaları, n = 1 ile 30 arası](gorsel/k1-sek-04.png)

*Şekil 4. Ölçüm betiğinin doğruluk sınaması (*N* = 30). Mavi eğri sıralı ağırlık formülüdür; turuncu noktalar 20 000 bootstrap çekilişinin ortalamasıdır (± 2 SE çubukları noktanın içinde kalır). Eğri *n* = 1'de ortalamadan başlar, *n* ile artar ve gözlenen en büyük değerin altında kalır.*

![Eski ve yeni uygulamanın süresi, gözlem sayısına göre log-log grafik](gorsel/k1-sek-05.png)

*Şekil 5. Süre karşılaştırması (log-log). Eski uygulama her farklı değer için tüm diziyi tarar; yeni uygulama bir kez sıralar ve bir matris çarpımı yapar. Fark iki mertebedir. Bu şekil çekme isteği açıklamasının "Ölçüm" başlığına girer.*

#### Çekme isteği açıklaması (bu dersin isteği için doldurulmuş şablon)

```
## Ne değişiyor
Ayar bütçesine göre beklenen en iyi doğrulama değeri eklenir:
beklenen_en_iyi ve beklenen_en_iyi_egrisi (Dodge ve ark. 2019, Denklem 8).

## Neden
Bağlı sorun: #12 (eski uygulama n = 0 ve boş girdide sessizce 0.0 döndürüyor).

## Nasıl sınandı
- [x] `python -m pytest -q`  -> 14 passed
- [x] `pre-commit run --all-files`  -> hepsi Passed

## Ölçüm (gerekiyorsa)
python benchmarks/olcum_ayar_butcesi.py olcum.json
Kaba kuvvetle fark 2.2e-16; eski uygulamayla 4.4e-16; Monte Carlo |z| <= 1.46.
n = 1..20 eğrisi, N = 3000: eski 201 ms, yeni 1.0 ms (Windows, Python 3.12, tek çekirdek).

## Belge
- [x] docstring
- [x] docs/ ve CHANGELOG.md
```

Sorun numarası (#12) örnektir. Ölçüm satırındaki süreler yukarıdaki çıktıdan alındı.

### Sık yapılan hatalar

**Hata 1: Bir isteğe birden çok konu koymak.** Belirti: hata düzeltmesi, ad değişikliği ve yeni özellik aynı istekte; hakem haftalarca bakmaz ya da parçalara bölmeni ister. Neden: değişikliğin etkisi ayrılamaz. Düzeltme: bir sorun, bir istek. Yeniden adlandırma ayrı istektir. Bu dersteki istek 5 dosya, 233 satırdır.

**Hata 2: Sürüm ve örnek içermeyen sorun.** Belirti: "çalışmıyor" başlıklı, ekran görüntülü sorun; ilk yanıt "sürümünüz ve örnek kodunuz nedir?" olur ya da sorun kapanır. Düzeltme: kopyalanıp çalışan en küçük örnek, kodla toplanan sürüm, beklenen ve gözlenen davranış. Bu dersin raporu dört satırlık bir örnekle üç hatayı gösterir.

**Hata 3: CI'ı ilk kez sunucuda görmek.** Belirti: istek açılır, CI kırmızı; düzeltme commit'leri ("lint", "lint again") geçmişi doldurur. Neden: stil ve test yerelde koşulmadı. Düzeltme: `pre-commit install` ve itmeden önce CI komutlarını yerelde koş. Bu derste kirli dosyalar yerel CI'da çıkış kodu 1 verdi; sunucuya gitmedi.

**Hata 4: Sessiz geçersiz girdi.** Belirti: fonksiyon anlamsız girdide makul görünen bir sayı döndürür (*n* = 2,5 için 0,916464). Neden: matematik *n* ≥ 1 tamsayı ister; kod bunu denetlemez. Python'da `bool` da `int`'tir. Düzeltme: koşulları açık denetle ve testini yaz; `isinstance(n, bool)` ayrıca reddedilir.

**Hata 5: Rastgele testte eşiksiz ya da çok dar eşik.** Belirti: Monte Carlo testi bazen kalır ("flaky"). Neden: eşik standart hataya bağlı değil ya da 2 SE gibi dar (yanlış alarm olasılığı yaklaşık %5). Düzeltme: tohum sabitle ve eşiği 4 SE yap (yanlış alarm 6,3·10⁻⁵); kesin sonuç gereken yerde kaba kuvvet kullan.

**Hata 6: Rebase sonrası düz --force.** Belirti: bakımcının dalına eklediği öneri commit'i kaybolur. Neden: `--force` uzak dalın durumunu denetlemez. Düzeltme: `--force-with-lease`; inceleme sürerken geçmişi yeniden yazmadan önce projenin kuralına bak.

**Hata 7: Lisanssız depo ve kartsız ağırlık.** Belirti: depo herkese açık ama kimse kullanamıyor; ağırlık dosyasının hangi veriyle, hangi ayarla eğitildiği bilinmiyor. Neden: lisans yoksa bütün haklar sendedir; model kartı yoksa sınır ve sonuç bilinmez. Düzeltme: `LICENSE` dosyası; model kartında YAML üst veri, değerlendirme, sınırlar ve SHA-256.

**Hata 8: Eski pre-commit örneğini kopyalamak.** Belirti: yerel kanca `language: system` ile yazılı; yeni sürümde uyarı ya da ileride hata. Neden: pre-commit 4.4.0'da ad `unsupported` oldu. Düzeltme: belgeyi kendi kurulu sürümünle oku; `pre-commit autoupdate` ile `rev`'leri güncelle.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Çatalladığın depoda yerel `main`'i yukarı akışla eşitlemenin doğru sırası hangisidir?

a) `git push upstream main` → `git pull origin main`

b) `git merge origin/main` → `git fetch upstream`

c) `git fetch upstream` → `git checkout main` → `git merge upstream/main` → `git push origin main`

d) `git rebase upstream/main` konu dalında, sonra `git push --force upstream`

**Soru 2.** *v* = (0,6; 0,7; 0,9) için sıralı ağırlık formülüyle *n* = 2 beklenen en iyi değer kaçtır?

a) 0,8

b) 0,73̄

c) 0,9

d) 0,75

**Soru 3.** Monte Carlo testinde eşiği 2 SE yerine 4 SE seçmenin gerekçesi nedir?

a) Monte Carlo yanlıdır; 4 SE bu yanlılığı kapatır

b) Doğru uygulamada yanlış alarm olasılığı yaklaşık %5'ten 6,3·10⁻⁵'e iner; test kırılgan olmaz

c) 4 SE ile test daha hızlı koşar

d) Merkezî limit teoremi yalnız 4 SE için geçerlidir

**Soru 4.** pre-commit ilk koşuda "ruff format ... Failed — files were modified by this hook" yazdı. Ne yapılır?

a) Kancayı `.pre-commit-config.yaml`'dan çıkarırsın

b) `git commit --no-verify` ile kancayı atlarsın

c) Hiçbir şey; dosyalar zaten commit edildi

d) Düzeltilen dosyayı gözden geçirir, `git add` ile ekler ve yeniden commit edersin; ikinci koşu geçer

**Soru 5.** GitHub'da herkese açık bir depoda `LICENSE` dosyası yok. Başkası ne yapabilir?

a) Kodu serbestçe kullanabilir; açık depo kamu malıdır

b) Depoyu görüntüleyip çatallayabilir; ama kodu yeniden üretemez, dağıtamaz, türev çalışma yapamaz

c) Yalnız ticari olmayan işte kullanabilir

d) MIT lisansı varsayılan olarak geçerlidir

### Kendin yap

1. **Kendi katkı adayını bul.** Kullandığın kütüphanelerden birinde (PyTorch, Ultralytics, ONNX Runtime ya da timm) "good first issue" etiketli üç açık sorun seç. Her biri için yaz: kendi makinende üretebiliyor musun, son birleştirilen istek ne zaman, `CONTRIBUTING.md` hangi test ve stil komutlarını istiyor, CLA gerekiyor mu, lisans ne. **Cevap ipucu:** Tabloyu Bölüm 1'in dört ölçütüyle kur. CLA ve lisansı tahmin etme; deponun `CONTRIBUTING.md` ve `LICENSE` dosyasından oku ve satırı alıntıla. Ultralytics için CLA gerekir ve lisans AGPL-3.0'dır; PyTorch stil denetimini `lintrunner` ile yapar. Üretemediğin sorunu ele. Kalan sorunlardan en küçüğünü seç ve sorunun altına "üzerinde çalışmak istiyorum" yazmadan önce projenin bu konudaki kuralına bak.
2. **Hakem yorumu: *n* > *N*.** Bir hakem şunu yazıyor: "*n* > *N* için sonuç anlamsız; hata verilmeli." Önce Teorem 2'ye bakarak yorumun doğru olup olmadığını karar ver. Sonra iki durumdan birini kodla: (a) yorum doğruysa kalan bir test ve düzeltme; (b) değilse yanıt metni ve davranışı belgeleyen bir test. Betiği yeniden çalıştır; CI ve pre-commit temiz kalmalı. **Cevap:** Yorum yanlıştır. Formül yerine koyarak çekilişin beklenen en büyüğüdür (Teorem 2); *n* > *N* iyi tanımlıdır ve sonuç `v_((N))`'e yaklaşır ama onu aşmaz. Dodge ve ark. eğrinin *n* > *N* için (makalede *B*: gerçekten denenen ayar sayısı) dışa değerleme (extrapolation) amacıyla kullanılmamasını söyler (Bölüm 3.1 "Discussion"); bu bir hata değil, yorum sınırıdır. Yanıt: "Teorem 2'ye göre *n* > *N* iyi tanımlı; değer gözlenen en büyükle sınırlı. Bunu belgeye ekledim ve test yazdım." Test: `egri = beklenen_en_iyi_egrisi(v, 3 * len(v))`; `np.all(np.diff(egri) >= -1e-15)` ve `egri[-1] <= v.max()`. Mevcut `test_n1_ortalama_ve_ust_sinir` zaten *n* = 200, *N* = 40 ile bu durumu sınar; yanıtta o teste bağlantı ver.
3. **Kendi deponu yayımla.** Ders 9.2, Konu 4'teki istatistik yardımcılarını (`t_araligi`, `esli_t`, `holm`) bu dersin iskeletiyle bir depo yap: `pyproject.toml`, `src/`, `tests/`, `.pre-commit-config.yaml`, `.github/workflows/ci.yml`, README, `LICENSE`. Her fonksiyon için en az bir bilinen değer testi ve bir özellik testi yaz. **Cevap ipucu:** Bilinen değer testleri Ders 9.2, Konu 4'ün elle örneklerinden gelir. Özellik testleri: güven aralığı veriye sabit eklenince aynı miktar kayar; Holm düzeltilmiş p-değerleri sırayı korur ve 1'i aşmaz; eşli t testinde iki diziyi yer değiştirince t işaret değiştirir, p aynı kalır. SciPy ile karşılaştırma bağımsız uygulama testidir (`scipy.stats.ttest_rel`). Betikteki `ci_yerel` fonksiyonunu kopyalayıp yeni deponun `ci.yml`'sini yerelde koş. İlk `pre-commit run --all-files` çıktısını Medium yazısına koy: "Ders notlarımdan bir kütüphaneye: test, CI ve pre-commit".

## Konu 2: Kaggle ve çözüm arşivleri

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 (Aşama 2, Ders 0011): bir veri kümesinde aynı hastanın birçok görüntüsü var. Rastgele k katlı bölme neden iyimser sonuç verir? Kural nedir?

**Soru 2.** Soru 2 (Aşama 2, Ders 0011, Bölüm 5): *M* ayarın CV hataları *R*ₘ + *ε*ₘ, *ε*ₘ ∼ *N*(0, *s*²). En iyi görüneni seçince iyimserlik en çok ne kadardır?

**Soru 3 (Ders 0007 ve 0008).** ablation tablosunun tek değişken kuralı nedir? Bir farkın gürültüden büyük olduğunu nasıl gösterirsin?

### Neden gerekli

Bir Kaggle yarışmasında yüzlerce ekip aynı veride, aynı metrikle, aynı gizli test kümesiyle yarışır. Yarışma bitince birçok ekip çözümünü yazar. Bu yazılar bir arşiv oluşturur. Arşivin üç değeri vardır:

- **Kör değerlendirme.** Gizli test kümesinin etiketleri yarışma boyunca görünmez. Makalede yazar kendi test kümesini çok kez görebilir; yarışmada bu imkânsızdır.
- **Eşit ayar çabası.** Her ekip kendi yöntemini sonuna kadar ayarlar. Makalelerde temel çizgi çoğu zaman az ayarlanır (Ders 0007).
- **Yinelenen teknikler.** Aynı teknik (ör. sözde etiket, TTA, model topluluğu) farklı yarışmalarda tekrar tekrar kazanır. Bu, tek bir makaleden daha güçlü bir kanıttır.

Arşivin tuzakları da vardır. Açık tabloya göre karar veren ekip gizli tabloda düşer. Yanlış bölünmüş doğrulama sızıntılı modeli seçtirir. Bu ders önce bu iki tuzağı sayıyla kurar. Sonra arşivi okuma ve kendi çözümünü yazıya çevirme yöntemini verir.

### Sezgi

Yarışmayı düzenleyen, test kümesini ikiye böler. Küçük parça **açık tablo**yu (public leaderboard) besler: her gönderimin skoru hemen görünür. Büyük parça **gizli tablo**yu (private leaderboard) besler: skor yarışma bitince açılır ve sıralamayı o belirler. Şekil 1 akışı gösterir.

![Kaggle değerlendirme akışı: eğitim verisi, yerel doğrulama, açık ve gizli tablo](gorsel/k2-sek-01.png)

*Şekil 1. Değerlendirme akışı. Açık skor her gönderimde görünür ve geri bildirim döngüsüne girer. Gizli skor yalnız sonda bir kez açılır. Yerel doğrulama senin kontrolündeki tek büyük ölçümdür.*

Ana fikir şudur. Açık skor, gizli skorun gürültülü bir tahminidir. Açık tablodaki satır sayısı azsa gürültü büyüktür. Birçok gönderimin en iyi açık skorunu seçersen gürültünün en büyük pozitif değerini de seçersin. Gizli tabloda bu şans geri gelmez; sıra düşer. Bu düşüşe **sarsıntı** (shake-up) denir.

İkinci fikir: yerel doğrulama testin ayrılış biçimini taklit etmelidir. Test yeni hastalardan geliyorsa doğrulama da yeni hastalardan gelmelidir. Test gelecekteki günlerden geliyorsa doğrulama da gelecekten gelmelidir. Bu kurulursa CV skoru gizli skoru izler; açık tabloya bakma ihtiyacı azalır.

### Yöntem ve ölçütler: adım adım

Bu aşama uygulamalı araştırma becerisi aşamasıdır. Bölüm, yöntemin adımlarını ve ölçütlerini verir. Sayısal iddiaların türetmesi tamdır; her adımın kuralı yazılır.

#### 1. Kaggle yarışma türleri ve kurallar

**Gönderim biçimine göre iki tür vardır.**

![Tablo](gorsel/k2-tab-01.png)

**Veri türüne göre:** tablo (tabular), görüntü, metin, ses, zaman serisi. Tabloda gradyan artırmalı ağaçlar (Aşama 2, Ders 0006-0008) ve özellik mühendisliği öne çıkar. Görüntüde önceden eğitilmiş omurga, artırma ve TTA öne çıkar.

**Amaca göre:** Kaggle'ın yarışma sayfası yarışmaları sınıflara ayırır: ödüllü ve sponsorlu yarışmalar (Featured), araştırma yarışmaları (Research), öğrenme amaçlı yarışmalar (Getting Started, Playground) ve kullanıcıların açtığı yarışmalar (Community). Ödül, puan ve madalya kuralları sınıfa göre değişir. Güncel liste ve kurallar [Kaggle yarışma belgesinden](https://www.kaggle.com/docs/competitions) okunur.

**Kural sayfası (Rules).** Katılmak için kural sayfası kabul edilir. Başlamadan önce şu maddeleri oku ve not et:

1. **Günlük gönderim sınırı.** Açık tabloya kaç sorgu yapabileceğini belirler (Bölüm 2.4).
2. **Son gönderim seçimi.** Gizli tabloda puanlanacak gönderim sayısı. Çoğu yarışmada iki tanedir; seçmezsen sistem kendi kuralıyla seçer. Sayıyı kural sayfasından doğrula.
3. **Ekip kuralları.** En büyük ekip boyu, ekip birleşmesinin son tarihi, birleşen ekiplerin toplam gönderim sayısı koşulu.
4. **Dış veri ve önceden eğitilmiş model.** İzinli mi, hangi koşulla (ör. herkese açık ve ücretsiz olma, forumda duyurma).
5. **Paylaşım.** Ekip dışına özel kod ya da veri paylaşımı yasaktır; paylaşım herkese açık not defteri ya da tartışma (discussion) ile yapılır. Tek kişi tek hesap kullanır.
6. **Kod yarışması kısıtları.** Süre sınırı, donanım, internet, çıktı dosyasının adı.
7. **Ödül koşulları.** Kazanan çözümün kodu ve belgesi düzenleyiciye teslim edilir; lisans koşulu kural sayfasındadır.

> **Sonuç: tür ve kural.** Gönderim biçimi (dosya ya da kod) bütçeyi, veri türü yöntem ailesini, kural sayfası oyunun sınırlarını belirler. Sayılar (gönderim sınırı, süre, ekip boyu) yarışmaya göre değişir; her zaman kural sayfasından okunur.

#### 2. Açık ve gizli tablo: istatistik

**Kurulum.** Test kümesi *N* satırdır. Düzenleyici satırları rastgele iki ayrık parçaya böler: açık parça *n*ₐ satır, gizli parça `n_g` satır. *K* gönderim var. *k*. gönderimin gerçek (sonsuz veride) skoru *μ*ₖ olsun. Ölçülen skorlar:

![Formül: A_k = \mu_k + \varepsilon_k \quad (\text{açık}), \qquad G_k = \mu_k + \eta_k \quad (\text{gizli})](gorsel/k2-form-01.png)

*ε*ₖ yalnız açık satırlara, *η*ₖ yalnız gizli satırlara bağlıdır.

**2.1 Açık skorun standart hatası.** Varsayım: sabit bir model; açık satırlar test dağılımından bağımsız çekilmiş.

![Türetme kartı: 2. Açık ve gizli tablo: istatistik](gorsel/k2-tur-01.png)

*Türetme kartı: Açık ve gizli tablo: istatistik (adımlar numaralı).*

Örnek: *p* = 0,85, *n*ₐ = 2000 için *σ*ₐ = √(0,1275/2000) = 0,00798. Tek bir açık skorun belirsizliği ±0,008'dir. İki gönderimin farkını Bölüm 2.5'teki eşli SE ile değerlendir.

**2.2 Önerme 1: açık tabloda seçilen gönderimin gizli skoru yansızdır.** Varsayımlar: (i) açık ve gizli satırlar ayrık ve bağımsız çekilmiştir, bu yüzden `(ε_1, …, ε_K)` vektörü `(η_1, …, η_K)` vektöründen bağımsızdır; (ii) E[*η**k*] = 0; (iii) gönderimler açık skorlara bakılmadan üretilmiştir (bu varsayım 2.4'te bozulacak). Seçim *k̂* = arg maxₖ *A*ₖ.

![Türetme kartı: 2. Açık ve gizli tablo: istatistik](gorsel/k2-tur-02.png)

*Türetme kartı: Açık ve gizli tablo: istatistik (adımlar numaralı).*

Not: *η*ₖ'ler birbiriyle bağımlı olabilir (hepsi aynı gizli satırlarda ölçülür). İspat buna ihtiyaç duymaz; yalnız *ε* ile *η* arasındaki bağımsızlığı kullanır.

**2.3 Sonuç: beklenen sarsıntı.** Seçilen gönderimin açık ile gizli skoru arasındaki beklenen fark:

![Türetme kartı: 2. Açık ve gizli tablo: istatistik](gorsel/k2-tur-03.png)

*Türetme kartı: Açık ve gizli tablo: istatistik (adımlar numaralı).*

Örnek: *σ*ₐ = 0,00798, *K* = 20: beklenen sarsıntı 1,868·0,00798 = 0,0149; üst sınır 0,0195. 20 eş değerli gönderimin en iyi açık skoru, gizli tabloda yaklaşık 1,5 puan düşer. Gerçekte gönderimlerin hataları korelasyonludur (aynı modelin küçük değişkenleri); iyimserlik daha küçük olur. Ders 0007'deki "beklenen en iyi doğrulama başarımı" (Dodge ve ark., Bölüm 3) aynı olgunun bütçeye bağlı biçimidir.

**2.4 Açık tabloya aşırı uyum: tepe tırmanma.** Gönderimler açık skora bakılarak üretilirse Önerme 1'in (iii) varsayımı bozulur. En açık örnek **tepe tırmanma**dır (hill climbing): tahminlerin küçük bir parçasını rastgele dürt, gönder; açık skor iyileşirse değişikliği tut, kötüleşirse at.

![Türetme kartı: 2. Açık ve gizli tablo: istatistik](gorsel/k2-tur-04.png)

*Türetme kartı: Açık ve gizli tablo: istatistik (adımlar numaralı).*

Kodun 6. bölümü: 300 gönderimlik tepe tırmanmada açık kayıp 0,5763 → 0,5018 iner; gizli kayıp 0,5900 → 0,6197 çıkar. Açık tabloda en tepeye çıkan ekip, gizli tabloda baştaki modelinden de kötü olur. Daha ince biçimleri de aynı mekanizmayla çalışır: topluluk ağırlıklarını, eşiği ya da son işlemeyi açık skora göre ayarlamak.

**2.5 İki gönderimin farkı gürültüden büyük mü? (eşli fark)** İki gönderim A ve B aynı açık satırlarda ölçülür. Ders 0008, Bölüm 5'teki eşli bakış burada da geçerlidir. Doğruluk için kapalı formül:

![Türetme kartı: 2. Açık ve gizli tablo: istatistik](gorsel/k2-tur-05.png)

*Türetme kartı: Açık ve gizli tablo: istatistik (adımlar numaralı).*

Yalnız anlaşmazlık satırları belirsizliğe katkı yapar. Bu, McNemar testinin (Aşama 2, Ders 0010) arkasındaki fikirdir. Kural: |*Δ*̂| < 2 SE ise açık tablodaki fark karar için yeterli değildir.

> **Sonuç: açık ve gizli tablo.** Açık skorun gürültüsü *σ*ₐ = √(*p*(1 − *p*)/*n*ₐ). Açık tabloda seçilen gönderimin gizli skoru yansızdır; açık skoru ise beklentide E[max*k* *ε**k*] ≤ *σ**a*√(2 ln *K*) kadar şişkindir. Açık skora göre adım adım ayar (tepe tırmanma) gizli skoru bozar. İki gönderimi eşli farkla karşılaştır.

#### 3. Yerel doğrulama stratejisi

Bölme yöntemlerinin teorisi ve veri sızıntısı Aşama 2, Ders 0011'de anlatıldı. Burada yarışmaya özgü kuralı kuruyoruz: **doğrulamayı, test kümesinin eğitimden ayrılış biçimine göre kur.**

1. **Testin nasıl ayrıldığını bul.** Veri açıklamasını (Data sekmesi) oku. Test eğitimle aynı grupları (hasta, kullanıcı, cihaz, video) paylaşıyor mu? Test daha sonraki bir zaman aralığından mı? Grup ve tarih sütunlarının eğitim ve testteki kesişimine bak.
2. **Bölmeyi seç.**  **k katlı (KFold, katmanlı için StratifiedKFold):** satırlar bağımsızsa ve test eğitimle aynı dağılımdan rastgele çekildiyse. **gruplu (GroupKFold, StratifiedGroupKFold):** test yeni gruplardan oluşuyorsa. Görüntü yarışmalarında grup çoğunlukla hasta, çekim oturumu, video ya da neredeyse aynı görüntü kümesidir. **zaman tabanlı (TimeSeriesSplit, boşluklu bölme):** test gelecekteki bir dönemse. Doğrulama dönemi eğitim döneminden sonra gelir; aradaki boşluk (gap) etiket örtüşmesini keser (Aşama 2, Ders 0011, Bölüm 8).
3. **Kat dosyasını bir kez üret ve dondur.** Her satıra bir kat numarası yaz; dosyayı (ör. `katlar.csv`) bütün deneylerde ve bütün ekipte kullan. Böylece her deneyin OOF (katlar dışı, out-of-fold) tahmini aynı bölmeye dayanır ve topluluk ya da stacking sızıntısız kurulur.
4. **Bölmeyi denetle.** Her grup tek bir katta mı? Kat boyları dengeli mi? Sınıf oranları benzer mi? Kodun 3. bölümü ilk iki denetimi yapar.
5. **Dağılım kayması şüphesi varsa** eğitim ile testi ayırmaya çalışan bir sınıflayıcı kur (düşmanca doğrulama, adversarial validation; Aşama 2, Ders 0011, Bölüm 12). AUC 0,5'ten belirgin büyükse test farklıdır; doğrulamayı teste benzeyen eğitim satırlarından kur.

Kodun 4. bölümü yanlış bölmenin bedelini gösterir. Grup imzası (`s0-s2`) gören model E4, rastgele KFold'da en iyi görünür (0,5586). GroupKFold'da en kötülerdendir (0,6200); gizli tablo 0,6097 der. KFold'a göre seçilen model gizli tabloda 0,6097, GroupKFold'a göre seçilen model 0,5880 alır.

> **Sonuç: yerel doğrulama.** Bölme birimi testin ayrılış birimidir. Kat dosyasını bir kez üret, dondur, paylaş. Doğru bölmede CV skoru gizli skoru izler; yanlış bölmede sızıntılı modeli seçtirir.

#### 4. Doğrulama skoru ile açık tablo skorunun ilişkisini izleme

**Skor kaydı.** Her gönderim için bir satır yaz: deney adı, kod sürümü (commit), CV ortalaması, katlar arası standart sapma, açık skor, tarih, not. Kodun ürettiği `0011_skor_kaydi.csv` bu biçimdedir. Kayıt iki soruyu cevaplar: CV ile açık skor aynı yönde mi hareket ediyor? Hareket gürültüden büyük mü?

**4.1 Korelasyonun zayıflaması.** Deneylerin gerçek skorları *R*ⱼ birbirinden farklıdır; yayılımları Var(*R*ⱼ) = *τ*². Ölçümler CVⱼ = *R*ⱼ + *a*ⱼ, LBⱼ = *R*ⱼ + *b*ⱼ. Varsayım: *a*ⱼ, *b*ⱼ, *R*ⱼ birbirinden bağımsız; `Var(a) = s_cv^2`, `Var(b) = s_lb^2`.

![Türetme kartı: 4. Doğrulama skoru ile açık tablo skorunun ilişkisini izleme](gorsel/k2-tur-06.png)

*Türetme kartı: Doğrulama skoru ile açık tablo skorunun ilişkisini izleme (adımlar numaralı).*

![Formül: \rho(\mathrm{CV}, \mathrm{LB}) = \frac{\tau^2}{\sqrt{(\tau^2 + s_{cv}^2)(\tau^2 + s_{lb}^2)}}](gorsel/k2-form-02.png)

Yorum: CV kusursuz olsa bile (`s_cv → 0`), `ρ = τ/√(τ^2 + s_lb^2)` olur. Yarışmanın sonuna doğru deneyler birbirine çok yakınlaşır; *τ* küçülür ve korelasyon düşer. Bu, CV'nin bozulduğunu göstermez. Örnek: *τ* = 0,010, `s_cv = 0,004`, `s_lb = 0,012` ise *ρ* = 0,0001/√(0,000116·0,000244) = 0,594; kod benzetimi 0,5935 ölçer.

**4.2 İki kestirimi birleştirmek.** Son gönderimi seçerken CV ile açık skoru birleştirmek isteyebilirsin. Varsayım: ikisi aynı büyüklüğü yansız ölçer (dağılım kayması yok), gürültüleri bağımsız, varyansları *v*₁, *v*₂.

![Türetme kartı: 4. Doğrulama skoru ile açık tablo skorunun ilişkisini izleme](gorsel/k2-tur-07.png)

*Türetme kartı: Doğrulama skoru ile açık tablo skorunun ilişkisini izleme (adımlar numaralı).*

Dikkat: açık skor birçok kez kullanıldıysa seçim yanlılığı taşır (2.3); bu durumda ağırlığı daha da azalt. CV ile açık skor sistemli olarak ayrışıyorsa (biri iyileşirken öteki kötüleşiyorsa ve fark 2 SE'den büyükse) birleştirme; önce dağılım kaymasını ya da bölme hatasını ara.

**4.3 Son gönderim seçme kuralı.**

![Türetme kartı: 4. Doğrulama skoru ile açık tablo skorunun ilişkisini izleme](gorsel/k2-tur-08.png)

*Türetme kartı: Doğrulama skoru ile açık tablo skorunun ilişkisini izleme (adımlar numaralı, sonuç kutusu en altta).*

#### 5. Kazanan çözüm yazılarını okuma yöntemi

Yarışma bitince ekipler çözümlerini yarışmanın tartışma sekmesinde yazar. Yazılar uzun ve düzensizdir. Ders 0001'deki üç geçişli okuma burada da işler; ama her yazıyı aynı altı başlıkla not almak arşivi karşılaştırılabilir yapar (Şekil 2).

![Çözüm yazısı okuma şablonu: altı başlık ve arşiv tablosu](gorsel/k2-sek-02.png)

*Şekil 2. Çözüm yazısı okuma şablonu. Her yazı altı başlıkta not alınır ve arşiv tablosuna bir satır olarak girer. "Kazanç" sütunu yazarın verdiği sayıdır; sayı yoksa "kanıt yok" yazılır.*

**Okuma adımları.**

1. **Bağlamı yaz.** Yarışma, metrik, veri türü, test ayrılış biçimi, gönderim biçimi (dosya / kod), ekibin sırası, açık ve gizli sırası (büyük sarsıntı var mı).
2. **Doğrulamayı önce oku.** Hangi bölme? CV ile açık ve gizli skor uyumlu muydu? Doğrulaması zayıf bir çözümün öteki iddiaları zayıftır.
3. **Her başlığı doldur.** Veri, doğrulama, model, artırma, topluluk, son işleme. Her biri için "ne", "kazanç" ve "kanıt" (ablation, CV farkı, sadece tablo farkı).
4. **"İşe yaramadı" listesini kopyala.** Birçok yazı denenip atılan fikirleri listeler. Bu liste arşivin en ucuz bilgisidir.
5. **Kazancın kaynağını sınıfla.** Kazanç yarışmaya özgü mü (veri hatası, sızıntı, son işleme hilesi) yoksa genel mi (doğrulama düzeni, önceden eğitilmiş omurga, topluluk)? Genel olanı arşivde "yinelenen teknik" olarak işaretle.
6. **Kodu varsa denetle.** Kod paylaşıldıysa yazıdaki sayılardan birini yeniden üret (Ders 0006'nın yöntemi).

> **Sonuç: okuma.** Altı başlık: veri, doğrulama, model, artırma, topluluk, son işleme. Önce doğrulamayı oku. Her iddiaya kazanç ve kanıt sütunu ekle. "İşe yaramadı" listesini kaydet.

#### 6. Çözüm arşivinden yinelenen teknikler

Aşağıdaki teknikler birçok yarışmanın çözüm yazısında tekrar eder. Her biri için ne yaptığı, ne zaman işe yaradığı ve tuzağı yazılıdır.

![Tablo](gorsel/k2-tab-02.png)

**6.1 Olasılık ortalaması log kaybını kötüleştirmez (üyelerin ortalamasına göre).** Varsayım: *M* model, ağırlıklar *w*ₘ ≥ 0, Σₘ *w*ₘ = 1.

![Türetme kartı: 6. Çözüm arşivinden yinelenen teknikler](gorsel/k2-tur-09.png)

*Türetme kartı: Çözüm arşivinden yinelenen teknikler (adımlar numaralı).*

Dikkat: eşitsizlik "üyelerin ağırlıklı ortalamasından kötü olmaz" der; "en iyi üyeden iyidir" demez. Topluluğun en iyi üyeyi geçmesi, hataların korelasyonuna bağlıdır. Ortalamanın varyansı *ρσ*² + (1 − *ρ*)*σ*²/*M*'dir (Aşama 2, Ders 0005; TTA için aynı formül Aşama 3, Ders 0022, Bölüm 8). *ρ* 1'e yaklaştıkça kazanç kaybolur. Kodun 7. bölümünde iki üyenin OOF korelasyonu 0,881; topluluk 0,5787 alır, üyeler 0,5857 ve 0,5846. Aynı akıl yürütme kare hata ve Brier skoru için de geçerlidir. AUC için geçmez: AUC sıralara bakar, dışbükey bir satır kaybı değildir.

**6.2 Sözde etiketin doğru kurulumu.**

![Türetme kartı: 6. Çözüm arşivinden yinelenen teknikler](gorsel/k2-tur-10.png)

*Türetme kartı: Çözüm arşivinden yinelenen teknikler (adımlar numaralı, sonuç kutusu en altta).*

#### 7. Kod yarışmalarında çıkarım süresi sınırı

Kod yarışmasında gizli test, Kaggle'ın sunucusunda senin not defterinle tahmin edilir. Sınır aşılırsa gönderim puan almaz. Bu yüzden çıkarımı önceden bütçele.

![Türetme kartı: 7. Kod yarışmalarında çıkarım süresi sınırı](gorsel/k2-tur-11.png)

*Türetme kartı: Kod yarışmalarında çıkarım süresi sınırı (adımlar numaralı).*

**Aşama 8'deki hızlandırma bilgisinin kullanımı.** Süre yetmiyorsa sırayla dene:

- Karışık duyarlık ve düşük duyarlıklı çıkarım: FP16 ya da INT8 (Aşama 8, Ders 0006-0009). Her değişiklikten sonra OOF skorunu yeniden ölç.
- ONNX'e dışa aktarma ve ONNX Runtime (Aşama 8, Ders 0012-0013); NVIDIA GPU'da TensorRT motoru (Aşama 8, Ders 0014). Kod yarışmasında internet kapalıysa gereken paketler önceden veri kümesi olarak eklenir; kural sayfası izin vermeli.
- Batch boyunu belleğin izin verdiği en büyük değere çıkar (Aşama 8, Ders 0020).
- Topluluğu tek bir öğrenciye damıt (Aşama 8, Ders 0011).

Örnek: *N* = 10 000 görüntü, 3 model, her birinde 2 TTA kopyası, kopya başına 0,012 s, sabit iş 120 s: 120 + 10 000·3·2·0,012 = 840 s. Örnek sınır 3600 s ve *g* = 0,2 ise kullanılabilir süre 2880 s; pay vardır.

> **Sonuç: süre.** `t_0 + N Σ_m T_m t_m ≤ (1 − g) t_(sınır)`. Gizli testin boyunu ve sunucudaki süreyi kullan. Hızlandırmadan sonra skoru yeniden ölç.

#### 8. Ekip kurma ve katkı paylaşımı

![Türetme kartı: 8. Ekip kurma ve katkı paylaşımı](gorsel/k2-tur-12.png)

*Türetme kartı: Ekip kurma ve katkı paylaşımı (adımlar numaralı).*

Kodun 7. bölümünde üç üyeli toplulukta katkılar: LR +0,0078, GBM-8 +0,0016, GBM-31 −0,0019. GBM-31 topluluğa zarar verir; çıkarılmalıdır.

#### 9. Kaggle çözümünü makaleye ya da teknik yazıya dönüştürme

Yarışma çözümü bir bileşen yığınıdır. Yazıya çevirirken her bileşenin katkısı ayrı ayrı ölçülür.

1. **Temel çizgiyi tanımla.** En basit güçlü model, aynı kat dosyası, aynı metrik.
2. **Ablation tablosu kur** (Ders 0007): her satırda tek bileşen eklenir ya da çıkarılır (doğrulama düzeni, artırma, sözde etiket, TTA, topluluk, son işleme). Her satırın CV farkını yaz.
3. **Belirsizliği raporla** (Ders 0008): birkaç tohum; fark için güven aralığı; çok satırda Holm düzeltmesi.
4. **Gizli skoru bir kez kullanılan test olarak ver.** Gizli tablo yarışma boyunca görünmedi; makaledeki test kümesi rolünü dürüstçe oynar. Açık skoru ayrıca ver ama seçim için kullanıldığını yaz.
5. **Genel olanı yarışmaya özgüden ayır.** Sızıntıdan ya da veri hatasından gelen kazanç makaleye yöntem olarak girmez; ayrı bir "veri gözlemi" olarak yazılır.
6. **"İşe yaramadı" bölümü ekle.** Okur için en ucuz ve en dürüst bilgidir.
7. **Kodu ve kat dosyasını yayımla** (Ders 0010): sonuçların yeniden üretilmesi kat dosyasına bağlıdır.

> **Sonuç: yazıya dönüştürme.** Çözüm = temel çizgi + bileşenler. Her bileşenin katkısı ablation ile, belirsizliği tohumlarla ölçülür. Gizli skor dürüst test skorudur. Yarışmaya özgü kazanç yöntemden ayrılır.

### Elle örnek: açık tablo, eşli fark, topluluk, süre

Bütün sayılar kodun 1. bölümünde yeniden hesaplanır.

#### Adım 1: açık skorun gürültüsü

Açık tablo *n*ₐ = 2000 satır; doğruluk *p* = 0,85.

![Türetme kartı: Adım 1: açık skorun gürültüsü](gorsel/k2-tur-13.png)

*Türetme kartı: Adım 1: açık skorun gürültüsü (adımlar numaralı).*

#### Adım 2: 20 eş değerli gönderimden en iyisini seçmek

![Türetme kartı: Adım 2: 20 eş değerli gönderimden en iyisini seçmek](gorsel/k2-tur-14.png)

*Türetme kartı: Adım 2: 20 eş değerli gönderimden en iyisini seçmek (adımlar numaralı).*

#### Adım 3: iki gönderimin eşli farkı

*n* = 1000 açık satır. A doğru, B yanlış: 40 satır. B doğru, A yanlış: 60 satır. Öteki 900 satırda ikisi aynı.

![Türetme kartı: Adım 3: iki gönderimin eşli farkı](gorsel/k2-tur-15.png)

*Türetme kartı: Adım 3: iki gönderimin eşli farkı (adımlar numaralı).*

Kod, formüldeki varyansı 1000 elemanlı *d* dizisinin doğrudan varyansıyla karşılaştırır; eşittir.

#### Adım 4: iki modelin olasılık ortalaması (Jensen)

![Tablo](gorsel/k2-tab-03.png)

Her iki satırda ℓ(*p̄*) ortalama kayıptan küçüktür: 0,2877 < 0,3081 ve 0,1924 < 0,2040. Ama 1. satırda topluluk, tek başına model 1'den (0,1054) kötüdür; 2. satırda model 2'den (0,0513) kötüdür. Jensen yalnız ortalamaya karşı garanti verir.

#### Adım 5: CV ile açık skoru birleştirmek

CV 8000 satırda 0,850; açık skor 2000 satırda 0,860. Satır başına varyans aynı: *p*(1 − *p*) = 0,1275.

![Türetme kartı: Adım 5: CV ile açık skoru birleştirmek](gorsel/k2-tur-16.png)

*Türetme kartı: Adım 5: CV ile açık skoru birleştirmek (adımlar numaralı).*

#### Adım 6: süre bütçesi

![Türetme kartı: Adım 6: süre bütçesi](gorsel/k2-tur-17.png)

*Türetme kartı: Adım 6: süre bütçesi (adımlar numaralı).*

### Kod: gruplu doğrulama iskeleti, skor kaydı ve basit topluluk

Dosya: `asama-9/kod/0011_kaggle_dogrulama.py`. Çalıştırma: `asama-2/.venv/Scripts/python.exe asama-9/kod/0011_kaggle_dogrulama.py` (Python 3.12, NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.2, scikit-learn 1.9.1, LightGBM 4.7.0, Matplotlib 3.11.2). Yalnız CPU; bu makinede yaklaşık 12 saniye. Her denetim `[GEÇTİ]` ya da `[KALDI]` basar; eşik denetimin adında yazılıdır. Çıktı dosyaları: `kod/cikti/0011_katlar.csv`, `0011_skor_kaydi.csv`, iki PNG.

```
"""Ders 0011: Kaggle ve çözüm arşivleri.

Bölümler:
1. Elle örnek: açık tablo SE'si, seçim yanlılığı sınırı, eşli fark SE'si, Jensen, süre bütçesi
2. Yapay "yarışma" verisi: gruplu örnekler, açık (public) ve gizli (private) test bölmesi
3. Gruplu k katlı doğrulama iskeleti: kat dosyası ve denetimi
4. Deneyler: KFold ve GroupKFold CV, açık ve gizli skor; skor kaydı (CSV)
5. CV ile tablo skorunun ilişkisi: korelasyon ve zayıflama formülü
6. Açık tabloya aşırı uyum: en iyi açık skoru seçmek ve tepe tırmanma
7. Basit topluluk: iki modelin olasılık ortalaması; Jensen denetimi; bırak-birini-dışarıda katkı
8. Çıkarım süresi bütçesi: ölçülen tahmin süresinden kestirim
Yalnız CPU; tohum sabit; birkaç saniyede biter.
"""
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
TOHUM = 11
virgul = lambda v, _: f"{v:g}".replace(".", ",").replace("-", "−")   # eksende ondalık virgül
sonuclar = []


def denetle(ad, kosul):
    print(f"  [{'GEÇTİ' if kosul else 'KALDI'}] {ad}")
    sonuclar.append(bool(kosul))


def ll(y, p):
    """İkili log kaybı (yarışmanın metriği; küçük iyidir)."""
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


# ================================================================ 1. elle örnek
print("== 1. Elle örnek ==")
p, n_pub = 0.85, 2000
se_pub = np.sqrt(p * (1 - p) / n_pub)
print(f"açık tablo SE (p={p}, n={n_pub}): {se_pub:.5f}")
K = 20
sinir = se_pub * np.sqrt(2 * np.log(K))
rng = np.random.default_rng(TOHUM)
emax = rng.normal(size=(400_000, K)).max(axis=1).mean()
print(f"K={K}: sqrt(2 ln K)={np.sqrt(2*np.log(K)):.4f}  E[max Z] (benzetim)={emax:.4f}")
print(f"beklenen açık-gizli farkı ~ {emax*se_pub:.5f}  üst sınır {sinir:.5f}")
denetle("E[max Z_20] sqrt(2 ln 20) sınırının altında", emax <= np.sqrt(2 * np.log(K)))

n, a_dogru_b_yanlis, b_dogru_a_yanlis = 1000, 40, 60
f10, f01 = a_dogru_b_yanlis / n, b_dogru_a_yanlis / n
delta = f01 - f10
var_d = (f01 + f10) - delta**2
se_d = np.sqrt(var_d / n)
d = np.r_[np.full(a_dogru_b_yanlis, -1.0), np.full(b_dogru_a_yanlis, 1.0), np.zeros(n - 100)]
print(f"eşli fark: delta={delta:.4f} Var(d)={var_d:.4f} SE={se_d:.5f} z={delta/se_d:.3f}")
denetle("formüldeki Var(d) doğrudan hesaba eşit (np.var, ddof=0)",
        abs(var_d - d.var()) < 1e-12)

p1, p2 = 0.9, 0.6
l1, l2, lo = -np.log(p1), -np.log(p2), -np.log((p1 + p2) / 2)
print(f"y=1: kayıp(0.9)={l1:.4f} kayıp(0.6)={l2:.4f} ortalama={0.5*(l1+l2):.4f} kayıp(0.75)={lo:.4f}")
m0, m1 = -np.log(1 - 0.3), -np.log(1 - 0.05)
print(f"y=0: kayıp(0.3)={m0:.4f} kayıp(0.05)={m1:.4f} ortalama={0.5*(m0+m1):.4f} "
      f"kayıp(0.175)={-np.log(1-0.175):.4f}")
denetle("Jensen: ortalamanın kaybı <= kayıpların ortalaması (iki örnek)",
        lo <= 0.5 * (l1 + l2) and -np.log(1 - 0.175) <= 0.5 * (m0 + m1))

n_cv, n_lb, cv_skor, lb_skor = 8000, 2000, 0.850, 0.860
w_cv = n_cv / (n_cv + n_lb)               # ters varyans ağırlığı; varyans 1/n ile orantılı
birlesik = w_cv * cv_skor + (1 - w_cv) * lb_skor
v1, v2 = p * (1 - p) / n_cv, p * (1 - p) / n_lb
v_bir = w_cv**2 * v1 + (1 - w_cv) ** 2 * v2
print(f"birleşik kestirim: w_cv={w_cv:.2f} skor={birlesik:.4f} sd={np.sqrt(v_bir):.5f} "
      f"(yalnız CV sd={np.sqrt(v1):.5f}, yalnız LB sd={np.sqrt(v2):.5f})")
denetle("birleşik varyans 1/(1/v1+1/v2)'ye eşit ve ikisinden küçük",
        abs(v_bir - 1 / (1 / v1 + 1 / v2)) < 1e-15 and v_bir < min(v1, v2))

N_test, M_model, T_tta, t_ileri, t_sabit, limit, g = 10_000, 3, 2, 0.012, 120, 3600, 0.2
sure = N_test * M_model * T_tta * t_ileri + t_sabit
butce = (1 - g) * limit
print(f"süre bütçesi: {N_test}*{M_model}*{T_tta}*{t_ileri}+{t_sabit} = {sure:.0f} s; "
      f"kullanılabilir (1-{g})*{limit} = {butce:.0f} s; kalan {butce - sure:.0f} s")
denetle("örnek bütçe güvenlik paylı sınırın içinde", sure <= butce)

# ================================================================ 2. veri
print("\n== 2. Yapay yarışma verisi ==")
rng = np.random.default_rng(TOHUM)
G = 550
boy = 3 + rng.poisson(9, G)
grup = np.repeat(np.arange(G), boy)
u = rng.normal(size=(G, 3))               # grubun imzası (ör. aynı hasta, aynı cihaz)
b = rng.normal(0, 2.0, G)                 # grubun gözlenmeyen etkisi
N = grup.size
z = rng.normal(size=(N, 5))
s = u[grup] + rng.normal(0, 0.05, (N, 3))
logit = 1.2 * z[:, 0] - 1.0 * z[:, 1] + 0.8 * z[:, 2] * z[:, 3] + 1.0 * np.sin(2 * z[:, 4]) + b[grup] - 0.3
y = (rng.random(N) < 1 / (1 + np.exp(-logit))).astype(int)
df = pd.DataFrame(np.c_[z, s], columns=[f"z{i}" for i in range(5)] + [f"s{i}" for i in range(3)])
df["etkilesim"] = df.z2 * df.z3
df["grup"], df["y"] = grup, y
egitim = df[df.grup < 400].reset_index(drop=True)
test = df[df.grup >= 400].reset_index(drop=True)
acik = rng.random(len(test)) < 0.30       # Kaggle test satırlarını rastgele böler
print(f"eğitim: {len(egitim)} satır, {egitim.grup.nunique()} grup; test: {len(test)} satır, "
      f"{test.grup.nunique()} grup; açık {acik.sum()} / gizli {(~acik).sum()}; pozitif oranı {y.mean():.3f}")
denetle("test grupları eğitimde yok", set(egitim.grup).isdisjoint(set(test.grup)))


# ================================================================ 3. gruplu k katlı iskelet
def katlari_uret(veri, grup_sutunu, k=5):
    """Her satıra bir kat numarası verir; aynı grup tek bir katta kalır."""
    kat = np.full(len(veri), -1)
    for i, (_, dogrulama) in enumerate(GroupKFold(n_splits=k).split(veri, groups=veri[grup_sutunu])):
        kat[dogrulama] = i
    return kat


print("\n== 3. Kat dosyası ==")
egitim["kat"] = katlari_uret(egitim, "grup")
egitim[["grup", "kat"]].to_csv(CIKTI / "0011_katlar.csv", index=False)
kat_sayisi = egitim.groupby("grup").kat.nunique()
print("kat başına satır:", egitim.kat.value_counts().sort_index().tolist())
print("kat başına grup:", egitim.groupby("kat").grup.nunique().tolist())
denetle("her grup tam bir katta", (kat_sayisi == 1).all())
denetle("kat boyları dengeli (en büyük/en küçük < 1.1)",
        egitim.kat.value_counts().max() / egitim.kat.value_counts().min() < 1.1)

# ================================================================ 4. deneyler
Z = [f"z{i}" for i in range(5)]
S = [f"s{i}" for i in range(3)]


def lr():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))


def gbm(yaprak, min_cocuk=20):
    return LGBMClassifier(n_estimators=100, learning_rate=0.07, num_leaves=yaprak,
                          min_child_samples=min_cocuk, subsample=0.8, subsample_freq=1,
                          random_state=TOHUM, n_jobs=1,
                          deterministic=True, force_col_wise=True, verbose=-1)


DENEYLER = [
    ("E1 LR z", lr, Z),
    ("E2 GBM 8 yaprak z", lambda: gbm(8), Z),
    ("E3 GBM 31 yaprak z", lambda: gbm(31), Z),
    ("E4 GBM 31 yaprak z+imza", lambda: gbm(31, 5), Z + S),
    ("E5 GBM 63 yaprak z+imza", lambda: gbm(63, 3), Z + S),
    ("E6 LR z+etkileşim", lr, Z + ["etkilesim"]),
]


def oof_tahmin(model_kur, ozellik, katlar):
    """Katlar dışı (OOF) olasılıklar ve kat başına log kaybı."""
    oof = np.zeros(len(egitim))
    kayiplar = []
    for k in np.unique(katlar):
        ogren, dog = katlar != k, katlar == k
        m = model_kur().fit(egitim.loc[ogren, ozellik], egitim.y[ogren])
        oof[dog] = m.predict_proba(egitim.loc[dog, ozellik])[:, 1]
        kayiplar.append(ll(egitim.y[dog], oof[dog]))
    return oof, np.array(kayiplar)


rastgele_kat = np.zeros(len(egitim), int)
for i, (_, d_) in enumerate(KFold(5, shuffle=True, random_state=TOHUM).split(egitim)):
    rastgele_kat[d_] = i

print("\n== 4. Deneyler (metrik: log kaybı, küçük iyi) ==")
kayit, oof_sakla, test_sakla = [], {}, {}
for ad, kur, oz in DENEYLER:
    _, kf = oof_tahmin(kur, oz, rastgele_kat)
    oof, gkf = oof_tahmin(kur, oz, egitim.kat.values)
    tam = kur().fit(egitim[oz], egitim.y)
    pt = tam.predict_proba(test[oz])[:, 1]
    oof_sakla[ad], test_sakla[ad] = oof, pt
    kayit.append(dict(deney=ad, kfold_cv=kf.mean(), grup_cv=gkf.mean(), grup_cv_sd=gkf.std(ddof=1),
                      acik=ll(test.y[acik], pt[acik]), gizli=ll(test.y[~acik], pt[~acik])))
kayit = pd.DataFrame(kayit)
kayit.to_csv(CIKTI / "0011_skor_kaydi.csv", index=False, float_format="%.4f")
with pd.option_context("display.width", 120, "display.float_format", "{:.4f}".format):
    print(kayit.to_string(index=False))

e4 = kayit.set_index("deney").loc["E4 GBM 31 yaprak z+imza"]
print(f"E4: KFold CV {e4.kfold_cv:.4f}  grup CV {e4.grup_cv:.4f}  gizli {e4.gizli:.4f}")
denetle("imzalı modelde KFold CV grup CV'den en az 0.02 iyimser", e4.grup_cv - e4.kfold_cv >= 0.02)
denetle("imzalı modelde grup CV gizli skora KFold'dan yakın",
        abs(e4.grup_cv - e4.gizli) < abs(e4.kfold_cv - e4.gizli))
sec_kf = kayit.loc[kayit.kfold_cv.idxmin()]
sec_g = kayit.loc[kayit.grup_cv.idxmin()]
print(f"KFold seçimi: {sec_kf.deney} (gizli {sec_kf.gizli:.4f}); grup CV seçimi: {sec_g.deney} (gizli {sec_g.gizli:.4f})")
denetle("grup CV'nin seçtiği modelin gizli skoru KFold'un seçtiğinden iyi",
        sec_g.gizli < sec_kf.gizli)

# ================================================================ 5. CV - tablo ilişkisi
print("\n== 5. CV ile tablo skorunun ilişkisi ==")
for sutun in ["kfold_cv", "grup_cv"]:
    r_p = stats.pearsonr(kayit[sutun], kayit.gizli)[0]
    r_s = stats.spearmanr(kayit[sutun], kayit.gizli)[0]
    print(f"{sutun:>8} ~ gizli: Pearson {r_p:.3f}  Spearman {r_s:.3f}")
r_ga = stats.pearsonr(kayit.grup_cv, kayit.acik)[0]
r_ag = stats.pearsonr(kayit.acik, kayit.gizli)[0]
print(f"grup_cv ~ açık: Pearson {r_ga:.3f};  açık ~ gizli: Pearson {r_ag:.3f}")
denetle("grup CV ile gizli skorun Spearman'ı KFold'unkinden büyük",
        stats.spearmanr(kayit.grup_cv, kayit.gizli)[0] > stats.spearmanr(kayit.kfold_cv, kayit.gizli)[0])

# zayıflama formülü: corr = tau^2 / sqrt((tau^2+s_cv^2)(tau^2+s_lb^2))
rng = np.random.default_rng(TOHUM)
tau, s_cv, s_lb, J = 0.010, 0.004, 0.012, 200_000
R = rng.normal(0, tau, J)
cv = R + rng.normal(0, s_cv, J)
lb = R + rng.normal(0, s_lb, J)
kuram = tau**2 / np.sqrt((tau**2 + s_cv**2) * (tau**2 + s_lb**2))
olcum = np.corrcoef(cv, lb)[0, 1]
print(f"zayıflama: tau={tau} s_cv={s_cv} s_lb={s_lb}: kuram {kuram:.4f}  benzetim {olcum:.4f}")
denetle("zayıflama formülü benzetimle 0.01 içinde", abs(kuram - olcum) < 0.01)

# ================================================================ 6. açık tabloya aşırı uyum
print("\n== 6. Açık tabloya aşırı uyum ==")
rng = np.random.default_rng(TOHUM)
p_dogru, na, ng, K, tekrar = 0.85, 360, 840, 20, 20_000
acik_skor = rng.binomial(na, p_dogru, (tekrar, K)) / na
gizli_skor = rng.binomial(ng, p_dogru, (tekrar, K)) / ng
sec = acik_skor.argmax(axis=1)
a_sec = acik_skor[np.arange(tekrar), sec]
g_sec = gizli_skor[np.arange(tekrar), sec]
sig = np.sqrt(p_dogru * (1 - p_dogru) / na)
fark = a_sec - g_sec
print(f"K={K} eş değerli gönderim, gerçek doğruluk {p_dogru}: seçilenin açık ort {a_sec.mean():.4f}, "
      f"gizli ort {g_sec.mean():.4f}")
print(f"açık-gizli farkı {fark.mean():.4f};  sigma*E[maxZ] {sig*emax:.4f};  sigma*sqrt(2 ln K) {sig*np.sqrt(2*np.log(K)):.4f}")
mc_se = g_sec.std(ddof=1) / np.sqrt(tekrar)
denetle("seçilenin gizli ortalaması gerçek değerden 3 MC SE içinde", abs(g_sec.mean() - p_dogru) < 3 * mc_se)
denetle("açık-gizli farkı sqrt(2 ln K) sınırının altında", fark.mean() <= sig * np.sqrt(2 * np.log(K)))

# tepe tırmanma: yalnız açık skora bakarak tahminleri dürt
p_baz = test_sakla["E6 LR z+etkileşim"].copy()
yt = test.y.values
lg = np.log(p_baz / (1 - p_baz))
basla_a, basla_g = ll(yt[acik], p_baz[acik]), ll(yt[~acik], p_baz[~acik])
en_iyi_a = basla_a
iz_a, iz_g = [basla_a], [basla_g]
kabul = 0
for adim in range(300):
    sec_satir = rng.choice(len(test), 20, replace=False)
    aday = lg.copy()
    aday[sec_satir] += rng.choice([-1.0, 1.0], 20) * 0.5
    pa = 1 / (1 + np.exp(-aday))
    skor = ll(yt[acik], pa[acik])          # tabloya gönderim: yalnız açık skor görünür
    if skor < en_iyi_a:
        lg, en_iyi_a, kabul = aday, skor, kabul + 1
    pg = 1 / (1 + np.exp(-lg))
    iz_a.append(en_iyi_a)
    iz_g.append(ll(yt[~acik], pg[~acik]))
print(f"tepe tırmanma 300 gönderim, {kabul} kabul: açık {basla_a:.4f} -> {iz_a[-1]:.4f}; "
      f"gizli {basla_g:.4f} -> {iz_g[-1]:.4f}")
denetle("açık skor en az 0.02 iyileşti", basla_a - iz_a[-1] >= 0.02)
denetle("gizli skor iyileşmedi (kötüleşti ya da aynı)", iz_g[-1] >= basla_g)

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
ax[0].plot(iz_a, label="açık tablo", color="#1f5fbf")
ax[0].plot(iz_g, label="gizli tablo", color="#c2571a")
ax[0].set_xlabel("gönderim sayısı")
ax[0].set_ylabel("log kaybı (küçük iyi)")
ax[0].set_title("Açık skora göre tepe tırmanma")
ax[0].legend()
ax[0].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(virgul))
ax[1].hist(fark, bins=60, color="#7a3fb5", alpha=0.8)
ax[1].axvline(fark.mean(), color="k", lw=1.2, label="ortalama")
ax[1].axvline(sig * np.sqrt(2 * np.log(K)), color="#1a7f37", ls="--", label="σ√(2 ln K)")
ax[1].set_xlabel("seçilenin açık − gizli doğruluğu")
ax[1].set_title(f"K={K} eş değerli gönderimden en iyi açık skor")
ax[1].legend()
ax[1].xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(virgul))
fig.tight_layout()
fig.savefig(CIKTI / "0011_acik_tablo_asiri_uyum.png", dpi=120)
plt.close(fig)

# ================================================================ 7. topluluk
print("\n== 7. Basit topluluk: olasılık ortalaması ==")
a_ad, b_ad = "E6 LR z+etkileşim", "E2 GBM 8 yaprak z"
oa, ob = oof_sakla[a_ad], oof_sakla[b_ad]
ort = (oa + ob) / 2
ye = egitim.y.values
la, lb_, lo = ll(ye, oa), ll(ye, ob), ll(ye, ort)
print(f"OOF log kaybı: {a_ad} {la:.4f}; {b_ad} {lb_:.4f}; ortalama {lo:.4f}; "
      f"kayıpların ortalaması {(la+lb_)/2:.4f}; korelasyon(OOF) {np.corrcoef(oa, ob)[0,1]:.3f}")
ornek_a = -(ye * np.log(oa) + (1 - ye) * np.log(1 - oa))
ornek_b = -(ye * np.log(ob) + (1 - ye) * np.log(1 - ob))
ornek_o = -(ye * np.log(ort) + (1 - ye) * np.log(1 - ort))
denetle("Jensen her örnekte: kayıp(ortalama) <= ortalama kayıp",
        np.all(ornek_o <= (ornek_a + ornek_b) / 2 + 1e-12))
denetle("topluluk OOF kaybı iki modelden de küçük (garanti değil, bu veride)", lo < min(la, lb_))
ta, tb = test_sakla[a_ad], test_sakla[b_ad]
to = (ta + tb) / 2
print(f"test: açık {ll(yt[acik], ta[acik]):.4f} / {ll(yt[acik], tb[acik]):.4f} / topluluk {ll(yt[acik], to[acik]):.4f}; "
      f"gizli {ll(yt[~acik], ta[~acik]):.4f} / {ll(yt[~acik], tb[~acik]):.4f} / topluluk {ll(yt[~acik], to[~acik]):.4f}")
w = np.linspace(0, 1, 21)
egri = [ll(ye, wi * oa + (1 - wi) * ob) for wi in w]
print(f"OOF'ta en iyi ağırlık w(LR)={w[int(np.argmin(egri))]:.2f}, kayıp {min(egri):.4f}")
kayit.loc[len(kayit)] = dict(deney="E7 topluluk E6+E2", kfold_cv=np.nan, grup_cv=lo, grup_cv_sd=np.nan,
                             acik=ll(yt[acik], to[acik]), gizli=ll(yt[~acik], to[~acik]))
kayit.to_csv(CIKTI / "0011_skor_kaydi.csv", index=False, float_format="%.4f")
print("skor kaydına eklendi:", kayit.iloc[-1].deney, f"grup CV {lo:.4f}")

# bırak-birini-dışarıda katkı (üç üyeli topluluk)
uyeler = [a_ad, b_ad, "E3 GBM 31 yaprak z"]
hepsi = ll(ye, np.mean([oof_sakla[u_] for u_ in uyeler], axis=0))
print(f"üç üyeli topluluk OOF {hepsi:.4f}")
katki = {}
for u_ in uyeler:
    kalan = [oof_sakla[v] for v in uyeler if v != u_]
    katki[u_] = ll(ye, np.mean(kalan, axis=0)) - hepsi
    print(f"  {u_:<22} çıkarılınca {katki[u_]:+.4f}")
print(f"  katkıların toplamı {sum(katki.values()):.4f}; tek en iyi üyeden kazanç {min(la, lb_) - hepsi:.4f}")

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
ax[0].scatter(kayit.kfold_cv, kayit.gizli, color="#c2571a", label="KFold CV")
ax[0].scatter(kayit.grup_cv, kayit.gizli, color="#1f5fbf", label="GroupKFold CV")
lo_, hi_ = 0.55, 0.65
ax[0].plot([lo_, hi_], [lo_, hi_], "k--", lw=0.8)
oteleme = {"E2": (6, -10), "E6": (6, 2), "E7": (-16, 4)}
for _, r in kayit.iterrows():
    ad = r.deney.split()[0]
    ax[0].annotate(ad, (r.grup_cv, r.gizli), fontsize=8, xytext=oteleme.get(ad, (4, 4)),
                   textcoords="offset points", color="#1f5fbf")
    if abs(r.kfold_cv - r.grup_cv) > 0.01:  # turuncu etiket yalnız mavi noktadan ayrılanlarda
        ax[0].annotate(ad, (r.kfold_cv, r.gizli), fontsize=8, xytext=(4, 4),
                       textcoords="offset points", color="#c2571a")
ax[0].set_xlabel("CV log kaybı")
ax[0].set_ylabel("gizli tablo log kaybı")
ax[0].set_title("Hangi CV gizli tabloyu izliyor?")
ax[0].legend()
for a_ in (ax[0].xaxis, ax[0].yaxis):
    a_.set_major_formatter(matplotlib.ticker.FuncFormatter(virgul))
ax[1].plot(w, egri, color="#1a7f37")
ax[1].axhline(la, color="#1f5fbf", ls=":", label="yalnız LR (E6)")
ax[1].axhline(lb_, color="#c2571a", ls=":", label="yalnız GBM (E2)")
ax[1].set_xlabel("LR ağırlığı w")
ax[1].set_ylabel("OOF log kaybı")
ax[1].set_title("w·LR + (1−w)·GBM")
ax[1].legend()
for a_ in (ax[1].xaxis, ax[1].yaxis):
    a_.set_major_formatter(matplotlib.ticker.FuncFormatter(virgul))
fig.tight_layout()
fig.savefig(CIKTI / "0011_cv_tablo_topluluk.png", dpi=120)
plt.close(fig)

# ================================================================ 8. süre bütçesi (ölçüm)
print("\n== 8. Çıkarım süresi bütçesi ==")
m_gbm = gbm(31).fit(egitim[Z], egitim.y)
X_buyuk = pd.DataFrame(np.random.default_rng(TOHUM).normal(size=(200_000, 5)), columns=Z)
m_gbm.predict_proba(X_buyuk[:1000])        # ısınma
t0 = time.perf_counter()
m_gbm.predict_proba(X_buyuk)
t_satir = (time.perf_counter() - t0) / len(X_buyuk)
gizli_test, sinir_s = 5_000_000, 600
kestirim = gizli_test * t_satir
print(f"GBM tahmini: satır başına {t_satir*1e6:.2f} mikrosaniye; {gizli_test} satır için {kestirim:.1f} s "
      f"(örnek sınır {sinir_s} s, pay {sinir_s/kestirim:.1f} kat)")
denetle("ölçülen kestirim örnek sınırın yarısının altında", kestirim < sinir_s / 2)

print(f"\nSONUÇ: {sum(sonuclar)} / {len(sonuclar)} denetim geçti")
```

Gerçek çıktı (son çalıştırma):

```
== 1. Elle örnek ==
açık tablo SE (p=0.85, n=2000): 0.00798
K=20: sqrt(2 ln K)=2.4477  E[max Z] (benzetim)=1.8684
beklenen açık-gizli farkı ~ 0.01492  üst sınır 0.01954
  [GEÇTİ] E[max Z_20] sqrt(2 ln 20) sınırının altında
eşli fark: delta=0.0200 Var(d)=0.0996 SE=0.00998 z=2.004
  [GEÇTİ] formüldeki Var(d) doğrudan hesaba eşit (np.var, ddof=0)
y=1: kayıp(0.9)=0.1054 kayıp(0.6)=0.5108 ortalama=0.3081 kayıp(0.75)=0.2877
y=0: kayıp(0.3)=0.3567 kayıp(0.05)=0.0513 ortalama=0.2040 kayıp(0.175)=0.1924
  [GEÇTİ] Jensen: ortalamanın kaybı <= kayıpların ortalaması (iki örnek)
birleşik kestirim: w_cv=0.80 skor=0.8520 sd=0.00357 (yalnız CV sd=0.00399, yalnız LB sd=0.00798)
  [GEÇTİ] birleşik varyans 1/(1/v1+1/v2)'ye eşit ve ikisinden küçük
süre bütçesi: 10000*3*2*0.012+120 = 840 s; kullanılabilir (1-0.2)*3600 = 2880 s; kalan 2040 s
  [GEÇTİ] örnek bütçe güvenlik paylı sınırın içinde

== 2. Yapay yarışma verisi ==
eğitim: 4751 satır, 400 grup; test: 1852 satır, 150 grup; açık 586 / gizli 1266; pozitif oranı 0.457
  [GEÇTİ] test grupları eğitimde yok

== 3. Kat dosyası ==
kat başına satır: [950, 951, 950, 950, 950]
kat başına grup: [80, 80, 80, 80, 80]
  [GEÇTİ] her grup tam bir katta
  [GEÇTİ] kat boyları dengeli (en büyük/en küçük < 1.1)

== 4. Deneyler (metrik: log kaybı, küçük iyi) ==
                  deney  kfold_cv  grup_cv  grup_cv_sd   acik  gizli
                E1 LR z    0.6066   0.6082      0.0189 0.6079 0.6106
      E2 GBM 8 yaprak z    0.5836   0.5846      0.0154 0.5844 0.5880
     E3 GBM 31 yaprak z    0.6033   0.6025      0.0144 0.5856 0.5903
E4 GBM 31 yaprak z+imza    0.5586   0.6200      0.0209 0.6222 0.6097
E5 GBM 63 yaprak z+imza    0.5688   0.6433      0.0288 0.6401 0.6250
      E6 LR z+etkileşim    0.5841   0.5857      0.0214 0.5763 0.5900
E4: KFold CV 0.5586  grup CV 0.6200  gizli 0.6097
  [GEÇTİ] imzalı modelde KFold CV grup CV'den en az 0.02 iyimser
  [GEÇTİ] imzalı modelde grup CV gizli skora KFold'dan yakın
KFold seçimi: E4 GBM 31 yaprak z+imza (gizli 0.6097); grup CV seçimi: E2 GBM 8 yaprak z (gizli 0.5880)
  [GEÇTİ] grup CV'nin seçtiği modelin gizli skoru KFold'un seçtiğinden iyi

== 5. CV ile tablo skorunun ilişkisi ==
kfold_cv ~ gizli: Pearson -0.402  Spearman -0.086
 grup_cv ~ gizli: Pearson 0.935  Spearman 0.943
grup_cv ~ açık: Pearson 0.961;  açık ~ gizli: Pearson 0.968
  [GEÇTİ] grup CV ile gizli skorun Spearman'ı KFold'unkinden büyük
zayıflama: tau=0.01 s_cv=0.004 s_lb=0.012: kuram 0.5944  benzetim 0.5935
  [GEÇTİ] zayıflama formülü benzetimle 0.01 içinde

== 6. Açık tabloya aşırı uyum ==
K=20 eş değerli gönderim, gerçek doğruluk 0.85: seçilenin açık ort 0.8842, gizli ort 0.8500
açık-gizli farkı 0.0343;  sigma*E[maxZ] 0.0352;  sigma*sqrt(2 ln K) 0.0461
  [GEÇTİ] seçilenin gizli ortalaması gerçek değerden 3 MC SE içinde
  [GEÇTİ] açık-gizli farkı sqrt(2 ln K) sınırının altında
tepe tırmanma 300 gönderim, 115 kabul: açık 0.5763 -> 0.5018; gizli 0.5900 -> 0.6197
  [GEÇTİ] açık skor en az 0.02 iyileşti
  [GEÇTİ] gizli skor iyileşmedi (kötüleşti ya da aynı)

== 7. Basit topluluk: olasılık ortalaması ==
OOF log kaybı: E6 LR z+etkileşim 0.5857; E2 GBM 8 yaprak z 0.5846; ortalama 0.5787; kayıpların ortalaması 0.5852; korelasyon(OOF) 0.881
  [GEÇTİ] Jensen her örnekte: kayıp(ortalama) <= ortalama kayıp
  [GEÇTİ] topluluk OOF kaybı iki modelden de küçük (garanti değil, bu veride)
test: açık 0.5763 / 0.5844 / topluluk 0.5745; gizli 0.5900 / 0.5880 / topluluk 0.5815
OOF'ta en iyi ağırlık w(LR)=0.50, kayıp 0.5787
skor kaydına eklendi: E7 topluluk E6+E2 grup CV 0.5787
üç üyeli topluluk OOF 0.5806
  E6 LR z+etkileşim      çıkarılınca +0.0078
  E2 GBM 8 yaprak z      çıkarılınca +0.0016
  E3 GBM 31 yaprak z     çıkarılınca -0.0019
  katkıların toplamı 0.0076; tek en iyi üyeden kazanç 0.0040

== 8. Çıkarım süresi bütçesi ==
GBM tahmini: satır başına 5.20 mikrosaniye; 5000000 satır için 26.0 s (örnek sınır 600 s, pay 23.1 kat)
  [GEÇTİ] ölçülen kestirim örnek sınırın yarısının altında

SONUÇ: 20 / 20 denetim geçti
```

#### Satır satır açıklama

**Yardımcılar.**

- `denetle(ad, kosul)`: sonucu basar ve `sonuclar` listesine ekler. Son satır geçenleri sayar.
- `ll(y, p)`: ikili log kaybı −(1/*n*) Σ[*y* ln *p* + (1 − *y*) ln(1 − *p*)]. `np.clip` ln 0'ı önler. Yarışmanın metriği budur; küçük iyidir.

**1. Elle örnek.** Açık skor SE'si `np.sqrt(p*(1-p)/n_pub)` (Bölüm 2.1). `rng.normal(size=(400_000, K)).max(axis=1).mean()`, 20 bağımsız standart normalin en büyüğünün beklentisini ölçer (Bölüm 2.3). Eşli farkta `d` dizisi 40 tane −1, 60 tane +1 ve 900 tane 0'dır; `d.var()` (*n* paydalı) formüldeki Var(*d*) ile karşılaştırılır (Bölüm 2.5). Jensen satırları Adım 4'ün tablosudur. Birleşik kestirimde `w_cv` ters varyans ağırlığıdır; `v_bir` *w*²*v*₁ + (1 − *w*)²*v*₂ ile hesaplanır ve 1/(1/*v*₁ + 1/*v*₂) ile karşılaştırılır (Bölüm 4.2). Süre bütçesi Bölüm 7'nin eşitsizliğidir.

**2. Yapay yarışma verisi.** 550 grup; grup boyu 3 + Poisson(9). Her grubun 3 boyutlu imzası `u` ve gözlenmeyen etkisi `b` (standart sapma 2) vardır. Satırın özellikleri: 5 bağımsız normal `z` ve imzanın gürültülü kopyası `s` (gürültü 0,05). Etiketin logiti `1,2z_0 − z_1 + 0,8z_2 z_3 + sin(2z_4) + b_g − 0,3`. İmza etiketi doğrudan belirlemez; ama aynı grubun satırlarını tanıtır. Model, eğitimde gördüğü bir grubun `b_g`'sini imza üzerinden ezberleyebilir. İlk 400 grup eğitim, son 150 grup testtir: test yeni gruplardan oluşur (ör. yeni hastalar). Test satırları rastgele %30 açık, %70 gizli bölünür.

**3. Kat dosyası.** `katlari_uret`: `GroupKFold(n_splits=k).split(..., groups=...)` her grubu tek bir doğrulama katına koyar. Döngü her satıra bir kat numarası yazar. `to_csv` dosyayı dondurur; ekip bu dosyayı paylaşır. Denetimler: `groupby("grup").kat.nunique() == 1` (her grup tek katta) ve kat boylarının oranı 1,1'in altında.

**4. Deneyler.** `lr()`: ölçekleme ve lojistik regresyon. `gbm(yaprak, min_cocuk)`: LightGBM; `n_jobs=1` ve `deterministic=True` sonucu sabitler. Altı deney: düz LR (E1), iki GBM (E2, E3), imzayı gören iki GBM (E4, E5; küçük `min_child_samples` ezberlemeyi kolaylaştırır), etkileşim özelliği *z*₂*z*₃ eklenmiş LR (E6). `oof_tahmin`: her kat için o katı dışarıda bırakıp eğitir, katı tahmin eder; OOF dizisini ve kat başına kaybı döndürür. Her deney iki kez ölçülür: rastgele `KFold` katlarıyla ve dondurulmuş grup katlarıyla. Sonra bütün eğitim verisiyle eğitilen model testi tahmin eder; açık ve gizli skor ayrı hesaplanır. Skor kaydı CSV'ye yazılır. Denetimler: E4'te KFold'un en az 0,02 iyimser olması, grup CV'nin gizli skora daha yakın olması, grup CV'nin seçtiği modelin gizli skorunun daha iyi olması.

**5. CV ile tablo ilişkisi.** `stats.pearsonr` ve `stats.spearmanr` altı deney üzerinden korelasyon verir. Altı nokta azdır; sayılar kaba göstergedir. Zayıflama formülü 200 000 yapay "deney" ile denetlenir: `R` gerçek skorlar, `cv` ve `lb` bağımsız gürültülü ölçümler.

**6. Açık tabloya aşırı uyum.** İlk parça: 20 000 tekrar; her tekrarda 20 eş değerli gönderim. `rng.binomial(na, p, ...)/na` açık doğruluğu, aynısı gizli doğruluğu üretir; ikisi bağımsızdır (ayrık satırlar). `argmax` açık tabloda en iyiyi seçer. Seçilenin gizli ortalaması 0,85'e 3 Monte Carlo SE içinde eşit çıkmalıdır (Önerme 1). İkinci parça tepe tırmanmadır: E6'nın test logitlerinden başla; her adımda 20 rastgele satırın logitini ±0,5 dürt; yalnız açık kayıp iyileşirse tut. `iz_a` ve `iz_g` her gönderimden sonraki açık ve gizli kaybı kaydeder (Şekil 3).

**7. Topluluk.** E6 ve E2'nin grup katlı OOF olasılıkları ortalanır. Satır başına kayıplar `ornek_a`, `ornek_b`, `ornek_o`; Jensen her satırda denetlenir (10⁻¹² kayan nokta payı). Topluluğun iki üyeden de iyi olması garanti değildir; bu veride denetlenir ve denetimin adında "garanti değil" yazar. `w` ızgarası *w*·LR + (1 − *w*)·GBM eğrisini OOF'ta çizer (Şekil 4 sağ). Ağırlık OOF'ta seçilir; açık tablo kullanılmaz. Topluluk skor kaydına E7 satırı olarak eklenir. Son parça üç üyeli toplulukta bırak-birini-dışarıda katkısını hesaplar.

**8. Süre bütçesi.** GBM bir kez eğitilir. `predict_proba(X_buyuk[:1000])` ısınma çağrısıdır. `time.perf_counter` 200 000 satırlık tahmini ölçer; satır başına süre 5 milyon satırlık varsayımsal gizli teste ölçeklenir ve örnek sınırla karşılaştırılır. Bu satırın sayıları makinenin o anki yüküne göre değişir; denetim yalnız payın 2 katın üstünde olmasını ister.

![Tepe tırmanmada açık ve gizli kayıp; en iyi açık skoru seçmenin sarsıntı dağılımı](gorsel/k2-sek-03.png)

*Şekil 3. Sol: açık skora göre tepe tırmanma. Açık kayıp (mavi) iner, gizli kayıp (turuncu) çıkar. Sağ: 20 eş değerli gönderimden en iyi açık skoru seçmenin açık − gizli farkı. Ortalama 0,0343; kesikli çizgi *σ*ₐ√(2 ln *K*) = 0,0461 sınırıdır.*

![KFold ve GroupKFold CV skorlarının gizli skora karşı dağılımı; topluluk ağırlık eğrisi](gorsel/k2-sek-04.png)

*Şekil 4. Sol: her deneyin CV skoru (yatay) ve gizli skoru (dikey). Mavi noktalar (GroupKFold) köşegenin yakınındadır; KFold noktalarından çok daha yakın. Turuncu noktalardan ikisi (E4, E5; KFold) köşegenden sola kaçar: KFold onları olduğundan iyi gösterir. Öteki turuncu noktalar mavi noktalarla neredeyse üst üste biner; onlara etiket konmadı. Sağ: OOF'ta topluluk ağırlığı. Eğri iki ucun da altına iner; en iyi ağırlık 0,5.*

**Çıktıyı okuma.**

- **Bölme.** KFold CV ile gizli skorun Spearman korelasyonu −0,086; GroupKFold ile 0,943. Yanlış bölme sıralamayı bozar. KFold, imzalı E4'ü seçtirir (gizli 0,6097); grup CV, E2'yi seçtirir (gizli 0,5880).
- **Açık tablo tuzağı.** Tek modeller içinde açık tablonun en iyisi E6'dır (0,5763); gizli tabloda E2 (0,5880) E6'yı (0,5900) geçer. Açık tablo 586 satırdır; farklar gürültünün içindedir. Grup CV'de E2 de öndedir (0,5846 ile 0,5857); fark yalnız 0,0011'dir. İki model pratikte eşittir.
- **Topluluk.** E7 (E6 + E2) üç ölçümün üçünde de tek modellerden iyidir: OOF 0,5787, açık 0,5745, gizli 0,5815.
- **Seçim yanlılığı.** 20 eş değerli gönderimden seçilenin açık doğruluğu 0,8842, gizli doğruluğu 0,8500. Fark 0,0343, *σ**a* E[max *Z*] = 0,0352'ye yakındır; küçük farkı binom dağılımının çarpıklığı açıklar (p = 0,85'te üst kuyruk normalden incedir); kesin binom değeri 0,0342.
- **Süre.** Bu çalıştırmada GBM satır başına 5,20 mikrosaniye ölçüldü. 5 milyon satırlık varsayımsal gizli test 26,0 s sürer; 600 s'lik örnek sınıra göre pay 23,1 kattır. Sayı makinenin yüküne göre değişir; kod yarışmasında aynı ölçümü Kaggle'ın donanımında yap.

### Sık yapılan hatalar

**Hata 1: son gönderimi açık tabloya göre seçmek.** Belirti: gizli tablo açılınca sıra düşer. Neden: en iyi açık skor, gürültünün en büyük pozitif değerini de taşır (E[max *ε*] ≤ *σ**a*√(2 ln *K*)). Düzeltme: birinci gönderim en iyi CV; ikinci gönderim farklı riskli bir aday; açık skoru yalnız 2 SE'den büyük farklarda dikkate al.

**Hata 2: gruplu veride satır bazlı KFold.** Belirti: CV çok iyi, açık ve gizli skor çok kötü; CV ile tablo arasında korelasyon yok. Neden: model grubu ezberler; doğrulama "eski grup, yeni satır" sorusunu ölçer. Kodda KFold E4'ü 0,5586 gösterir; gizli skor 0,6097. Düzeltme: testin ayrılış birimine göre `GroupKFold` ya da zaman bölmesi.

**Hata 3: ekipte farklı kat dosyalarıyla OOF birleştirmek.** Belirti: stacking ya da topluluk OOF'ta harika, gizli tabloda vasat. Neden: bir üyenin OOF tahmini, öteki üyenin eğitiminde gördüğü satırlardan gelir; ikinci düzey model sızıntı öğrenir. Düzeltme: yarışmanın başında tek kat dosyası üret, dondur, herkes kullansın.

**Hata 4: sözde etiketi bütün eğitim verisiyle eğitilmiş modelle üretip CV'de kullanmak.** Belirti: sözde etiket CV'yi beklenmedik ölçüde iyileştirir, tabloda kazanç küçüktür. Neden: sözde etiketler doğrulama katının bilgisini taşır. Düzeltme: her katta, o katı görmeyen modelle sözde etiket üret (Bölüm 6.2).

**Hata 5: süre bütçesini görünen test dosyasıyla ölçmek.** Belirti: not defteri yerelde dakikalar içinde biter; gönderim süre aşımıyla puan almaz. Neden: kod yarışmalarında görünen test çoğunlukla küçük bir örnektir; gizli test büyüktür ve sunucu donanımı farklıdır. Düzeltme: gizli test boyuyla *t*₀ + *N* Σₘ *T*ₘ*t*ₘ hesapla; güvenlik payı bırak.

**Hata 6: topluluk ağırlığını ya da eşiği açık tabloda ayarlamak.** Belirti: açık skor her denemede biraz iyileşir; gizli skor iyileşmez. Neden: bu, tepe tırmanmanın yavaş biçimidir (Bölüm 2.4). Düzeltme: ağırlık, eşik ve son işlemeyi OOF üzerinde seç.

**Hata 7: çözüm yazısını kazanç ve kanıt sütunu olmadan arşivlemek.** Belirti: arşivde "X işe yarar" notları birikir; uygulayınca çalışmaz. Neden: kazanç yarışmaya özgü olabilir (veri hatası, sızıntı) ya da yalnız açık tabloda ölçülmüş olabilir. Düzeltme: her teknik için kazanç sayısını, ölçüldüğü yeri (CV / açık / gizli) ve genel mi özgü mü olduğunu yaz.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Açık tablo 3000 satır; modelin doğruluğu yaklaşık 0,90. Açık skorun standart hatası yaklaşık kaçtır?

a) 0,0300

b) 0,0055

c) 0,0017

d) 0,0900

**Soru 2.** Hepsi gerçekte eşit iyi 30 gönderim yaptın ve açık tabloda en iyi görüneni seçtin. Bu gönderimin gizli skoru için ne beklenir?

a) Açık skoruna eşit, çünkü açık ve gizli satırlar aynı dağılımdan

b) Gerçek skorun altında, çünkü seçim gizli skoru da aşağı çeker

c) Gerçek skora eşit (yansız); açık skoru ise yukarı yanlıdır

d) Bilinemez; açık ve gizli skorlar ilişkisizdir

**Soru 3.** Bir göğüs röntgeni yarışmasında aynı hastanın birçok filmi var. Test kümesindeki hastalar eğitimde yok. Yerel doğrulama nasıl kurulur?

a) Hasta kimliğine göre `GroupKFold` (gerekiyorsa `StratifiedGroupKFold`)

b) Sınıf oranını korumak için satır bazlı `StratifiedKFold`

c) Filmlerin çekim tarihine göre `TimeSeriesSplit`

d) Açık tablo zaten yeni hastalardan geldiği için yerel doğrulama gereksiz

**Soru 4.** İki modelin log kayıpları 0,40 ve 0,50. Olasılıklarını eşit ağırlıkla ortalarsan topluluğun log kaybı için ne kesin olarak söylenebilir?

a) 0,40'ın altındadır

b) Tam 0,45'tir

c) 0,40 ile 0,50 arasındadır

d) En çok 0,45'tir

**Soru 5.** Kod yarışmasında süre sınırı 9 saat ama yerelde not defterin 10 dakikada bitiyor. İlk iş ne olmalı?

a) Sınır çok uzak; 20 model daha ekle

b) Gizli testin boyunu öğren, sunucu donanımında satır başına süreyi ölç ve *t*₀ + *N* Σₘ *T*ₘ*t*ₘ bütçesini güvenlik payıyla hesapla

c) Bütün modelleri INT8'e çevir

d) TTA'yı kapat

### Kendin yap

1. **Kâğıtta eşli fark.** Açık tablo 1500 satır. A doğru, B yanlış: 30 satır. B doğru, A yanlış: 45 satır. (a) Δ, Var(*d*), SE ve *z*'yi hesapla. (b) B'yi açık tabloya bakarak seçmek için kanıt yeterli mi? (c) Açık tablo 6000 satır olsaydı ve oranlar aynı kalsaydı *z* kaç olurdu? **Cevap:**  (a) *f*₁₀ = 30/1500 = 0,02, *f*₀₁ = 45/1500 = 0,03. Δ = 0,01. Var(*d*) = 0,05 − 0,0001 = 0,0499. SE = √(0,0499/1500) = √(0,00003327) = 0,00577. *z* = 0,01/0,00577 = 1,73. (b) Hayır: |*z*| < 2. Üstelik birçok gönderimden sonra seçim yanlılığı da eklenir. Karar için CV farkına ve onun tohum belirsizliğine bak. (c) SE √4 = 2 kat küçülür: 0,00288; *z* = 3,47.
2. **Kodla: gönderim sayısının etkisi.** Kodun 6. bölümünde `K`'yı 5, 20 ve 100 yap. Her biri için seçilenin açık − gizli farkını *σ**a* E[max *Z**K*] ve *σ*ₐ√(2 ln *K*) ile karşılaştır (*σ*ₐ = √(0,85·0,15/360) = 0,0188). **Cevap:**  E[max *Z**K*] yaklaşık: *K* = 5: 1,163; *K* = 20: 1,868; *K* = 100: 2,508. Beklenen fark: 0,0219; 0,0352; 0,0472. Sınırlar √(2 ln *K*): 1,794; 2,448; 3,035; yani 0,0338; 0,0461; 0,0571. Benzetim değerleri beklenen farka yakın çıkar; binom dağılımının çarpıklığı yüzünden (p = 0,85'te üst kuyruk normalden incedir) birkaç binde bir sapabilir (K = 20'de kesin binom değeri 0,0342; kod 0,0343 ölçer). Fark *K* ile yavaş (√(ln *K*)) büyür; ama hiç durmaz. Seçilenin gizli ortalaması her *K*'da 0,85 kalır.
3. **Arşive bir satır ve Medium yazısı.** Bitmiş bir Kaggle yarışması seç (görüntü ya da tablo). Birinci olan ekibin çözüm yazısını oku. Şekil 2'nin altı başlığıyla arşiv satırını doldur. Sonra bir Medium yazısı taslağı çıkar: "Açık tablo yalan söyler mi? Kaggle'da doğrulama, sarsıntı ve topluluk". Üç şekil fikri: Şekil 1 (akış), Şekil 3 (tepe tırmanma), Şekil 4 sol (KFold ile GroupKFold). **Cevap için denetim listesi:**  Arşiv satırında: yarışma, metrik, test ayrılış biçimi, gönderim biçimi; altı başlığın her biri için "ne", "kazanç" (sayı ve ölçüldüğü yer: CV / açık / gizli) ve "kanıt" (ablation var mı); açık ve gizli sıra; "işe yaramadı" listesi; genel mi yarışmaya özgü mü işareti. Yazıda: açık skorun SE'si için bir sayı örneği, Önerme 1'in sözel hâli, kodun KFold / GroupKFold karşılaştırması, son gönderim seçme kuralı. Sayıları kendi koşundan al; uydurma.

## Cevaplar

### Konu 1: Açık kaynağa katkı

#### Önce hatırla

**Soru 1.** Kısa başlık (soru biçiminde), ortam (Python, kütüphane sürümleri, donanım), adımlar (tam komut, config, commit), beklenen sayı, gözlenen sayı, tek soru ve ek kanıt (resmî ağırlıkla değerlendirme sonucu). Ton suçlayıcı olmaz. Bu ders aynı yapıyı her açık kaynak projeye genişletir ve "en küçük yeniden üretim örneği" ölçütünü ekler.

**Soru 2.** *N* doğrulama değerinden, *n* denemelik ayar bütçesinde beklenen en iyi doğrulama değerini verir: 𝔼̂[*V*ₙ\* | *n*] = Σᵥ *v*(*P̂*(*V* ≤ *v*)ⁿ − *P̂*(*V* < *v*)ⁿ). *n* = 1 iken değer gözlemlerin ortalamasıdır; her *n* için değer gözlenen en büyük değeri aşmaz. Bu derste Ders 9.2, Konu 3'teki `beklenen_en_iyi` fonksiyonunu küçük bir kütüphaneye katkı olarak ekliyoruz.

**Soru 3.** İki yolla: bağımsız ikinci bir uygulamayla karşılaştırma ve sonucu elle bilinen küçük durumlar. Bu dersin birim testleri aynı fikri kullanır: yeni uygulamayı kaba kuvvetle (bütün *N*ⁿ durumu sayarak), eski uygulamayla ve elle örnekle karşılaştırır.

#### Kendini sına

**Soru 1: c)** Doğru: önce indir, sonra yerel `main`'e birleştir, sonra çatalına it (GitHub Docs, "Syncing a fork"). Yukarı akışa yazma iznin yoktur; itme yalnız `origin`'e yapılır. Birleştirmeden önce indirme gerekir.

**Soru 2: a)** Doğru: *N* = 3, 9 *w*ᵢ = *i*² − (*i* − 1)² = 2*i* − 1: 1, 3, 5. (0,6·1 + 0,7·3 + 0,9·5)/9 = (0,6 + 2,1 + 4,5)/9 = 7,2/9 = 0,8. 0,73̄ ortalamadır (*n* = 1). 0,9 gözlenen en büyüktür; *n* = 2 için beklenen değer onun altında kalır. 0,75 en küçük ve en büyük değerin ortalamasıdır; formülle ilgisi yoktur.

**Soru 3: b)** Doğru: *P*(|*Z*| > 2) ≈ 0,046, *P*(|*Z*| > 4) = 6,3·10⁻⁵. Bootstrap ortalaması formülün yansız kestiricisidir (Teorem 2); eşik yalnız örnekleme gürültüsü içindir. Süre eşikten bağımsızdır.

**Soru 4: d)** Doğru: kanca dosyayı düzeltti ama düzeltme henüz hazırlık alanında (staging) değil. Bu dersin çıktısında ikinci koşuda bütün kancalar "Passed" verdi. Kancayı atlamak ya da çıkarmak hatayı CI'a taşır.

**Soru 5: b)** Doğru: lisans yoksa varsayılan telif hakkı geçerlidir ve bütün haklar sahibindedir. GitHub kullanım koşulları yalnız görüntüleme ve çatallama hakkı verir (GitHub Docs, "Licensing a repository"). Varsayılan lisans yoktur.

### Konu 2: Kaggle ve çözüm arşivleri

#### Önce hatırla

**Soru 1.** Aynı hastanın görüntüleri ortak bir imza ve ortak bir etiket taşır. Rastgele bölmede bir hastanın bazı görüntüleri eğitimde, bazıları doğrulamada kalır. Model hastayı "tanır"; yeni hastadaki başarımı ölçülmez. Kural: **bölme birimi, iddianın birimidir.** "Yeni hastada çalışır" diyorsan hastaya göre böl (`GroupKFold`).

**Soru 2.** E[max*m* *ε**m*] ≤ *s*√(2 ln *M*) (Önerme 3; Jensen eşitsizliği ve normalin moment üreten fonksiyonu). Sınır √(ln *M*) hızıyla yavaş büyür; gürültü *s* ile orantılıdır. Bu derste aynı sınırı açık sıralama tablosuna uygulayacağız.

**Soru 3.** Her satırda temel çizgiden yalnız bir öğe değişir. Farkı gürültüden ayırmak için birden çok tohum ve eşli karşılaştırma gerekir: aynı tohum, aynı test örnekleri; fark için güven aralığı ve eşli test (Ders 0008, Bölüm 5-6). Bu derste Kaggle çözümünü makaleye çevirirken bu iki araç geri gelir.

#### Kendini sına

**Soru 1: b)** Doğru: √(0,9·0,1/3000) = √(0,00003) = 0,00548. 0,0300 √(0,09)/10 gibi yanlış bir ölçeklemedir; 0,0017 satır sayısını on kat büyük (30 000) almaktır; 0,0900 *p*(1 − *p*)'nin kendisidir, karekök ve *n* unutulmuştur. Bu, tek bir açık skorun belirsizliğidir. İki gönderimin farkını Bölüm 2.5'teki eşli SE ile değerlendir.

**Soru 2: c)** Doğru: seçim yalnız açık gürültüye bağlıdır; gizli gürültü ondan bağımsızdır, beklentisi sıfırdır (Önerme 1). Açık skor ise E[max*k* *ε**k*] ≤ *σ**a*√(2 ln 30) kadar şişkindir. Fark sarsıntı olarak görünür.

**Soru 3: a)** Doğru: test yeni hastalardan oluşuyor; bölme birimi hastadır. Satır bazlı bölme hastayı ezberleyen modeli ödüllendirir. Zaman bölmesi testin ayrılış biçimine uymaz. Açık tablo küçük ve gürültülüdür; yerel doğrulamanın yerini tutmaz.

**Soru 4: d)** Doğru: log kaybı *p*'de dışbükeydir; Jensen ile topluluğun kaybı ≤ 0,5·0,40 + 0,5·0,50 = 0,45. 0,40'ın altına inmesi hataların korelasyonuna bağlıdır, garanti değildir. 0,40'ın altında da olabilir; bu yüzden "0,40 ile 0,50 arasında" da kesin değildir.

**Soru 5: b)** Doğru: görünen test çoğunlukla küçük bir örnektir; gizli test çok daha büyük olabilir ve sunucu donanımı farklıdır. Önce ölç ve bütçele. Model eklemek ya da hızlandırmak bu hesaba göre seçilir. Not: 9 saat bu soruda örnek bir sayıdır; gerçek sınır kural sayfasındadır.

## Ders özeti

- Sıralı ağırlıklı yeni uygulama *n* = 1, 2, 3 için 0,87; 0,898; 0,9132 verir; kaba kuvvet ve eski uygulama aynı sonucu verir. *n* = 2 için *w*ᵢ = (2*i* − 1)/25'tir. Eski uygulama geçersiz girdide çökmez, sessizce yanlış sayı üretir; bu yüzden sorun raporu beklenen davranış olarak hata ister.
- Açık tabloda *p* = 0,85 ve *n*ₐ = 2000 için *σ*ₐ = 0,00798'dir; tek açık skor ±0,008 belirsizdir. 20 eş değerli gönderimde beklenen sarsıntı 1,868·0,00798 = 0,0149, üst sınır 0,0195 olur. Eşli farkta 40 ve 60 satır, 900 satırda aynılık vardır.
- Jensen eşitsizliği iki satırda 0,2877 < 0,3081 ve 0,1924 < 0,2040 verir; topluluk ortalamaya karşı garanti alır, tek tek modele karşı almaz. CV 8000 satırda 0,850, açık skor 2000 satırda 0,860 çıkar.

## Gezinme

- Önceki ders: Derin Öğrenme 9.2 — Araştırma yönü, yeniden üretme ve deney tasarımı (yakında)
- Sonraki ders: Derin Öğrenme 9.4 — Teknik yazarlık ve yayın (yakında)
- Aşama dizini: [Derin Öğrenme 9 — Araştırma becerisi ve teknik yazarlık: dizin](https://rose-omer.github.io/ml-yol-haritasi/asama-9/index.html)
- Kod (depo): [https://github.com/rose-omer/ml-yol-haritasi](https://github.com/rose-omer/ml-yol-haritasi)

## Kaynaklar

Kaynak 1: [J. Dodge, S. Gururangan, D. Card, R. Schwartz, N. A. Smith. Show Your Work: Improved Reporting of Experimental Results. EMNLP 2019. arXiv:1909.03004](https://arxiv.org/abs/1909.03004) — Konu 1: Bölüm 3.1, Denklem 3-8 (beklenen en iyi doğrulama değeri; Denklem 7'de payda *N* olmalı), "Discussion" (*n* = 1 ortalama, üst sınır, dışa değerleme uyarısı), Bölüm 3.2 (bootstrap ile karşılaştırma: kapalı biçim yeniden örnekleme hatası taşımaz).

Kaynak 2:  — Konu 1: GitHub "Contributing" rehberleri (GitHub Docs): [Setting guidelines for repository contributors](https://docs.github.com/en/communities/setting-up-your-project-for-healthy-contributions/setting-guidelines-for-repository-contributors); [Adding a code of conduct](https://docs.github.com/en/communities/setting-up-your-project-for-healthy-contributions/adding-a-code-of-conduct-to-your-project); [Managing labels](https://docs.github.com/en/issues/using-labels-and-milestones-to-track-work/managing-labels); [Syncing a fork](https://docs.github.com/en/pull-requests/collaborating-with-pull-requests/working-with-forks/syncing-a-fork); [Creating a pull request template](https://docs.github.com/en/communities/using-templates-to-encourage-useful-issues-and-pull-requests/creating-a-pull-request-template-for-your-repository); [Licensing a repository](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/licensing-a-repository). Projelerin kendi rehberleri: [PyTorch CONTRIBUTING.md](https://github.com/pytorch/pytorch/blob/main/CONTRIBUTING.md) ("good first issue", "actionable", `lintrunner`); [Ultralytics Contributing](https://docs.ultralytics.com/help/contributing/) (CLA, AGPL-3.0, Google biçimli docstring).

Kaynak 3: [pre-commit belgesi](https://pre-commit.com) — Konu 1: `.pre-commit-config.yaml` anahtarları, `install`, `run --all-files`, `autoupdate`, `repo: local`, `language: unsupported` (4.4.0'da `system`'in yerine). Kanca deposu: [astral-sh/ruff-pre-commit](https://github.com/astral-sh/ruff-pre-commit) (`ruff-check`, `ruff-format`; `--fix` ile denetleyici biçimlendiriciden önce).

Kaynak 4:  — Konu 1: Hugging Face Hub belgeleri: [Model Cards](https://huggingface.co/docs/hub/model-cards) (YAML üst veri, kartın içeriği); [huggingface\_hub Quickstart](https://huggingface.co/docs/huggingface_hub/quick-start) (`hf auth login`, `create_repo`, `hf_hub_download`); [Upload files to the Hub](https://huggingface.co/docs/huggingface_hub/guides/upload) (`upload_file`, `upload_folder`).

Kaynak 5: [Kaggle belgeleri](https://www.kaggle.com/docs) — Konu 2: ve [yarışma belgesi](https://www.kaggle.com/docs/competitions) — yarışma sınıfları, dosya ve kod gönderimi, açık ve gizli sıralama tablosu, son gönderim seçimi, ekip kuralları. Sayısal sınırlar (gönderim sayısı, süre, ekip boyu) yarışmaya göre değişir; her yarışmanın kural (Rules), veri (Data) ve değerlendirme (Evaluation) sekmelerinden okunur. Çözüm yazıları yarışmanın tartışma (Discussion) sekmesindedir.

Kaynak 6:  — Konu 2: Dodge ve ark. Show Your Work: Improved Reporting of Experimental Results (EMNLP 2019), [arXiv:1909.03004](https://arxiv.org/abs/1909.03004) — Bölüm 3: *n* denemenin en iyisinin beklenen değeri; açık tabloda seçim yanlılığının bütçeye bağlı biçimi (ayrıntısı Ders 0007).

Takıldığın adımı yorumlara yaz; ders numarasını ve adımı belirt.
