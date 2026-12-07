# Derin Öğrenme 6.6 — Az adımlı üretim, kontrol ve video: damıtma, tutarlılık, controlnet, lora, video

Derin Öğrenme Türkçe · Aşama 6 · Ders 6.6 · Okuma süresi: yaklaşık 224 dk

**Bu dersin sonunda:**

- İlerlemeli damıtmanın hedefini iki DDIM adımını bir adıma eşitleyerek türetir, neden *v*-tahmini gerektiğini gösterir, DMD'nin KL gradyanını ve ADD'nin kayıplarını yazar, yönlendirme damıtmasını kurarsın.
- Tutarlılık fonksiyonunu ve öz-tutarlılık koşulunu tanımlar, sınır koşulunu sağlayan parametrelemeyi kurar, tutarlılık damıtmasını ve eğitimini türetir, LCM'yi, sürekli zamanlı tutarlılığı ve MeanFlow özdeşliğini açıklarsın.
- ControlNet bloğunu kurar, sıfır evrişimin başlangıçta çıktıyı değiştirmediğini ve gradyanın yine de aktığını türetir, koşul ölçeğini, CFG ile etkileşimi ve birden çok ControlNet'in toplanmasını hesaplarsın.
- Düşük ranklı güncellemeyi *W* = *W*0 + (α/*r*)*BA* olarak kurar, *B* = 0 ilklemesini ve gradyanın akışını türetir, DreamBooth ile metinsel ters çevirmeyi karşılaştırır, LoRA'yı ana ağırlığa katarsın.
- Videoyu tensör olarak kurar, tam 3B ve ayrıştırılmış uzay-zaman dikkatinin maliyetini türetir, zamansal konum gömmesini ve nedensel 3B kodlayıcıyı kurar, tutarsızlıkları ve FVD'yi ölçersin.
- Her konunun kodunu çalıştırır: 8 Gauss halkasında damıtma, tutarlılık ve MeanFlow eğitimi, sıfır evrişimli kontrol dalı, DiT'e elle yazılmış LoRA ve ayrıştırılmış dikkat blokları; çıktıları kâğıttaki sayılarla karşılaştırırsın.

## Bu derste

- Konu 1: Difüzyon damıtma: ilerlemeli, DMD ve ADD
- Konu 2: Tutarlılık modelleri ve tek adımlı üretim
- Konu 3: ControlNet ile koşullu kontrol
- Konu 4: LoRA ile üretken modelde ince ayar
- Konu 5: Video üretimi: zamansal dikkat ve video difüzyonu

## Konu 1: Difüzyon damıtma: ilerlemeli, DMD ve ADD

### Önce hatırla

Ön koşul: Ders 6.3, Ders 6.3 ve Ders 6.5. Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 ([Ders 6.3](0012-ddim-deterministik-ornekleme.html)): DDIM güncellemesi *η* = 0 iken deterministik midir? Hangi haritayı tanımlar?

**Soru 2.** Soru 2 ([Ders 6.3](0014-siniflandiricisiz-yonlendirme.html)): sınıflandırıcısız yönlendirmede (CFG) bir adım kaç ağ çağrısı ister? *w* büyürse ne olur?

**Soru 3.** Soru 3 ([Ders 6.5](0021-mmdit-sd3-flux.html)): SD3'ün rectified flow zamanında hangi uç gürültüdür? Bu derste hangi uç?

### Neden gerekli

Bir difüzyon modeli (Ders 6.2, 6.3, 6.5) bir görüntü için 20-50 ağ çağrısı (NFE) ister. Yönlendirme her adımı ikiye katlar. Sınıflandırıcısız yönlendirmeli SD 1.5 ile 50 adım, 100 ağ çağrısıdır. GAN ise tek çağrıyla üretir. Damıtma bu açığı kapatır: **yavaş modeli öğretmen, az adımlı modeli öğrenci** yapar.

Üç ayrı fikir var; hangisinin ne kazandırdığını bilmek gerekir:

- **İlerlemeli damıtma (PD, 2022).** Öğrenci, öğretmenin *iki* adımını bir adımda yapar. Adım sayısı her turda yarılanır. Harita korunur: aynı gürültü, aynı görüntü.
- **Dağılım eşleme (DMD, 2023; DMD2, 2024).** Öğrencinin haritası öğretmeninkine benzemek zorunda değildir; çıktı *dağılımı* aynı olmalıdır. Öğretmenin skoru öğrencinin dağılımına gradyan verir. Tek adım.
- **Çekişmeli difüzyon damıtma (ADD, 2023).** Skor damıtmaya bir ayırıcı eklenir. SDXL Turbo bu yolla 1-4 adıma indi. FLUX.1 [schnell] aynı fikrin gizil uzay sürümüyle anılır.

Bu ders damıtmanın bedelini de ölçer: çeşitlilik kaybı ve yönlendirme esnekliğinin gitmesi. Her yöntemi aynı deneyde (2B Gauss karışımı) yan yana çalıştırırsın; sayılar tek yerde karşılaşır.

### Sezgi

Öğretmen, gürültüden veriye doğru küçük adımlarla yürür. Her adım pahalıdır (bir ağ çağrısı). Öğrenciye şunu öğretiriz: "iki adımın vardığı yere tek adımda var". Öğretmenin iki adımının sonucu `z_(t′′)` bellidir. Öğrencinin tek adımı da `z_(t′′)`'ye varsın istersek, öğrencinin ağ çıktısının tek bir değere eşit olması gerekir: *x̃*. Bu değeri kapalı biçimde hesaplayıp ağı ona regresyonla eğitiriz. Bir tur bitince öğrenci öğretmen olur ve aynı iş tekrarlanır. 64 adım 32'ye, 32 adım 16'ya, … 2 adım 1'e iner.

![İlerlemeli damıtma: iki öğretmen adımı bir öğrenci adımına eşlenir](gorsel/k1-sek-01.png)

*Şekil 1. İlerlemeli damıtma (PD Algoritma 2). Üst: bir tur içinde öğretmenin iki DDIM adımı `z_t → z_(t′) → z_(t′′)` ve öğrencinin bunu tek adımda taklit eden eğrisi. Hedef *x̃*, öğrencinin tek DDIM adımını `z_(t′′)`'ye eşitleyen değerdir. Alt: adım sayısı her turda yarılanır; öğrenci bir sonraki turun öğretmenidir.*

İkinci sezgi: PD *haritayı* öğrenir. Öğretmenin *z*₁ ↦ *z*₀ eşlemesini aynen taklit eder; çeşitlilik öğretmenle aynı kalır ama öğrenci bir "taklitçi"dir ve öğretmenin hatasını da devralır. DMD ve ADD ise *dağılımı* öğrenir. Öğrencinin haritası öğretmeninkinden çok farklı olabilir; yalnız çıktı dağılımı doğru olmalıdır. Bu özgürlük tek adımlı üretimde daha keskin görüntü verir ama çeşitliliği tehlikeye atar.

![DMD ve ADD eğitim düzenleri](gorsel/k1-sek-02.png)

*Şekil 2. Sol: DMD. Üretici çıktısı bulanıklaştırılır; dondurulmuş öğretmen gerçek skoru, eğitilen ikinci denoiser sahte skoru verir; farkları üreticiye gradyan olur. Sağ: ADD. Öğrenci gerçek görüntünün gürültülü hâlinden *x*₀'ı tahmin eder; ayırıcı gerçek ile üretilen arasını, öğretmen bulanıklaştırılmış tahmini ayırt eder.*

### Matematik: adım adım

**Gösterim ve kaynaklar.** Kaynak kısaltmaları: PD = Salimans ve Ho, Progressive Distillation (2202.00512); DMD = Yin ve ark. (2311.18828); ADD = Sauer ve ark. (2311.17042). Denklem numaraları bu makalelerdendir. Bu derste zaman *t* = 1 gürültü, *t* = 0 veri ucudur (PD ve DMD ile aynı; Ders 6.4'teki Rectified Flow zamanının tersidir). Bozulmuş örnek *z*ₜ = *α*ₜ*x* + *σ*ₜ*ε*, ε ∼ 𝒩(0, *I*), varyansı koruyan süreçte *α*ₜ² + *σ*ₜ² = 1. Kosinüs takvimi PD §4: *α*ₜ = cos((*π*/2)*t*), *σ*ₜ = sin((*π*/2)*t*). *λ*ₜ = ln(*α*ₜ²/*σ*ₜ²) log-SNR'dir. DMD'de aynı süreç *x*ₜ = *α*ₜ*x* + *σ*ₜ*ε* (3) diye yazılır.

**Yönlendirme ölçeği.** Bu derste *w* Ders 6.3'teki biçimdedir: *ε̃* = (1 + *w*)*ε*(*x*, *c*) − *w* *ε*(*x*) (2207.12598). Diffusers'ın `guidance_scale` değeri *s* = 1 + *w*'dir. *w* = 0 yönlendirmesiz koşullu modeldir.

#### 1. DDIM güncellemesi ve olasılık akışı ODE'si (PD (6)-(8), Ek A, B)

Ders 6.3'te DDIM'i *ᾱ* ile yazdık. PD aynı güncellemeyi (*α*, *σ*) ile yazar. *x*-tahminli bir ağ `x̂_θ (z_t)` için ve \(s

![Formül: z_s=\alpha_s\hat x_\theta(z_t)+\sigma_s\,\frac{z_t-\alpha_t\hat x_\theta(z_t)}{\sigma_t} \qquad \text{(PD (7))}](gorsel/k1-form-01.png)

![Türetme kartı: ](gorsel/k1-tur-01.png)

*Türetme kartı:  (adımlar numaralı).*

#### 2. *ε*, *x* ve *v* tahmini; neden *v* (PD §4, Ek D)

Damıtmada ağın *t* → 1 (*α*ₜ → 0) bölgesinde de çalışması gerekir. *ε*-tahmininde *x̂* = (*z*ₜ − *σ*ₜ*ε̂*)/*α*ₜ payda *α*ₜ → 0 olduğundan patlar. PD bunu üç yolla çözer: doğrudan *x*, (*x*, *ε*) birleşimi ya da *v*.

![Türetme kartı: 2. ε, x ve v tahmini; neden v (PD §4, Ek D)](gorsel/k1-tur-02.png)

*Türetme kartı: ε, x ve v tahmini; neden v (PD §4, Ek D) (adımlar numaralı).*

#### 3. İlerlemeli damıtma hedefi (PD Algoritma 2, Ek G (39)-(43))

Öğrenci *N* adımla örnekler: *t* = *i*/*N* noktalarında değerlendirilir. Öğretmen aynı aralığı iki DDIM adımıyla geçer. Soru: öğrencinin tek DDIM adımı öğretmenin iki adımına tam eşit olsun diye *x̂* çıktısı ne olmalı?

Gösterim: *t*′ = *t* − 0,5/*N* ve *t*′′ = *t* − 1/*N*.

![Türetme kartı: 3. İlerlemeli damıtma hedefi (PD Algoritma 2, Ek G (39)-(43))](gorsel/k1-tur-03.png)

*Türetme kartı: İlerlemeli damıtma hedefi (PD Algoritma 2, Ek G (39)-(43)) (adımlar numaralı).*

#### 4. Yönlendirme damıtması

Yönlendirmeli örnekleme her adımda iki ağ çağrısı ister: koşullu ve koşulsuz (Ders 6.3). Kaynak: Meng ve ark., On Distillation of Guided Diffusion Models (2022). Bu makale indirilmedi; aşağıdaki kurulum Ders 6.3'ün CFG tanımından doğrudan çıkar ve toy kodda doğrulanır. Makalenin adım sayıları ve FID değerleri bu derste verilmez.

![Türetme kartı: 4. Yönlendirme damıtması](gorsel/k1-tur-04.png)

*Türetme kartı: Yönlendirme damıtması (adımlar numaralı).*

#### 5. Skor damıtma: öğrenci dağılımı için öğretmen skorundan gradyan (DMD (1)-(2))

Fikir: öğrencinin çıktı dağılımı `p_(fake)`, öğretmenin dağılımı *p*ᵣₑₐₗ'e yaklaşsın. Haritayı eşleştirmek yerine (PD) dağılımı eşleriz. Üretici `G_θ`, girdi *z* ∼ 𝒩(0, *I*), `x = G_θ (z)`, `p_(fake) = p_θ`.

![Türetme kartı: 5. Skor damıtma: öğrenci dağılımı için öğretmen skorundan gradyan (DMD (1)-(2))](gorsel/k1-tur-05.png)

*Türetme kartı: Skor damıtma: öğrenci dağılımı için öğretmen skorundan gradyan (DMD (1)-(2)) (adımlar numaralı).*

#### 6. DMD2 (2024)

DMD2 (Yin ve ark., Improved Distribution Matching Distillation for Fast Image Synthesis, 2024) bu ders için indirilmedi; denklem ve sayfa numarası verilmez. DMD2'nin değişiklikleri şunlardır (ilk üçü müfredattadır); hepsi bu derste toy ölçekte denenir (kod bölüm 5):

- **Regresyon kaybının kaldırılması.** Eşleştirilmiş veri çifti pahalıdır (öğretmenin binlerce ODE çözümü) ve öğrenciyi öğretmenin haritasına kilitler.
- **İki zaman ölçekli güncelleme (TTUR).** Sahte skor ağı üreticiden daha sık güncellenir (üretici adımı başına birkaç sahte skor adımı). Neden: `s_(fake)` yalnız güncel `p_(fake)`'i doğru izlerse (7) tutarlıdır. Üretici daha hızlı kayarsa `s_(fake)` bayatlar ve gradyan yanlış olur.
- **GAN kaybı eklenmesi.** Gerçek veriyle üretilen örnek arasında bir ayırıcı; regresyonun yerini alır ve öğrenciyi doğrudan gerçek veri dağılımına bağlar (öğretmenin hatası öğrenciye geçmez).
- Çok adımlı üretici ve eğitimle çıkarım arasındaki uyumsuzluğu gideren "geriye benzetim" de DMD2'nin parçasıdır; toy kodda yoktur.

#### 7. Çekişmeli difüzyon damıtması: ADD ve SDXL Turbo (ADD (1)-(4))

ADD üç ağ kullanır (ADD §3.1): öğrenci `x̂_θ` (önceden eğitilmiş UNet ile başlar), ayırıcı `D_ϕ` (eğitilebilir kafalar + dondurulmuş özellik ağı *F*, DINOv2 ViT) ve dondurulmuş öğretmen `x̂_ψ`. Toplam amaç:

![Formül: \mathcal L=\mathcal L^G_{adv}(\hat x_\theta(x_s,s),\phi)+\lambda\,\mathcal L_{distill}(\hat x_\theta(x_s,s),\psi) \qquad \text{(ADD (1))}](gorsel/k1-form-02.png)

![Türetme kartı: 7. Çekişmeli difüzyon damıtması: ADD ve SDXL Turbo (ADD (1)-(4))](gorsel/k1-tur-06.png)

*Türetme kartı: Çekişmeli difüzyon damıtması: ADD ve SDXL Turbo (ADD (1)-(4)) (adımlar numaralı).*

#### 8. Damıtmanın bedeli

- **Çeşitlilik.** Haritayı eşleyen PD, öğretmenin çeşitliliğini korur (PD Ek H: aynı gürültü, adım sayısı azalsa da aynı görüntüyü verir). Dağılımı eşleyen DMD ve ADD ters KL ve ayırıcı baskısı altında mod düşürebilir; DMD bunu regresyonla (ve DMD2 GAN ile) dengeler. Kod bölüm 5 ve 7'de "mod TV" ve "mod sayısı" bunu ölçer.
- **Yönlendirme esnekliği.** DMD sabit bir *w* ile eğitilir; ADD öğretmenin yönlendirmesini ya da yönlendirmesiz modunu damıtır. Çıkarımda *w*'yi değiştirme, negatif istem ve adımla kalite takası ya yoktur ya sınırlıdır. Yalnız yönlendirme damıtması *w*'yi girdi tutar.
- **Eğitim maliyeti.** PD: log₂ *N*₀ tur, her turda öğretmen iki çağrı. DMD: üç ağ (üretici, gerçek skor, sahte skor) bellekte. ADD: üç ağ + özellik ağı. Eğitim bir kerelik, çıkarım ucuz.
- **Öğretmene bağlılık.** Öğrenci öğretmenin özelliklerini devralır: ADD Tablo 1e (SDXL öğretmenin FID'i yüksek, CLIP yüksek).

### Elle örnek

Her ara sayı kodun 1. bölümünde yazdırılır (kod bölümündeki çıktı 1). Veri 1B Gauss: *x* ∼ 𝒩(1;  0,5²), yani *μ* = 1, *s*² = 0,25. Öğretmen çözümlüdür: *z*ₜ = *α*ₜ*x* + *σ*ₜ*ε* için *x̂*(*z*ₜ, *t*) = *μ* + (*α*ₜ*s*²/(*α*ₜ²*s*² + *σ*ₜ²))(*z*ₜ − *α*ₜ*μ*) (Gauss sonsal ortalaması). Öğrenci *N* = 2 adımlıdır; *t* = 1 satırını eğitiriz: *t*′ = 0,75, *t*′′ = 0,5. Gürültü *z*ₜ = *ε* = 1,0 olsun.

![Türetme kartı: ](gorsel/k1-tur-07.png)

*Türetme kartı:  (adımlar numaralı).*

**DMD gradyanı, 1B.** *p**real* = 𝒩(2, 1), üretici `G_θ (z) = θ + z`, *θ* = 0 (*p**fake* = 𝒩(0, 1)). Kapalı KL türevi: `∂_θ D_KL = (θ − μ_r)/σ_r^2 = −2`. Eşitlik (2): *s*ᵣₑₐₗ(*x*) = −(*x* − 2), `s_(fake) (x) = −x`, *dG*/*dθ* = 1; 𝔼[*s**real*] = −(0 − 2) = 2, 𝔼[*s**fake*] = 0; −(2 − 0) = −2. Eşit. Gradyan negatif: *θ* artar, yani üretici 2'ye doğru kayar. Bulanık (7), *t* = 0,5, *w*ₜ = 1: *α*² = 0,5, *v*ᵣₑₐₗ = *α*²·1 + *σ*² = 1; 𝔼[α(*s**fake* − *s**real*)] = α2(θ − μ*r*)/*v**real* = 0,5·(−2)/1 = −1. Kod 2·10⁶ örnekle −1,000000 bulur.

### Kod

Dosya: `asama-6/kod/0022_difuzyon_damitma.py`. Yalnız CPU, tohum sabit, bellek 1 GB altı; tek çalıştırma 582 saniye sürdü (bu makinede, başka işler çalışırken; GPU gerekmediği için `gpu_calistir.py` kullanılmadı). Ders 6.2-6.3'ün MNIST U-Net'i ve ᾱ tabanlı DDIM'i bu derste kullanılmadı: damıtma yöntemlerinin hepsi aynı 2B ortamda çalışsın diye yeni bir küçük ortam kuruldu (kosinüs (*α*, *σ*) takvimi, *v*-tahmini). Ders 6.3'teki DDIM güncellemesinin (*α*, *σ*) biçimi matematik bölümü, madde 1'de türetildi ve bölüm 1'de elle sayılarla denetlenir. Ders 6.3'ten yalnız CFG tanımı alındı.

```
asama-5/.venv-gpu/Scripts/python.exe -X utf8 asama-6/kod/0022_difuzyon_damitma.py > asama-6/kod/cikti/0022_cikti.txt
```

**Ortam.** Veri: yarıçapı 2 olan halka üzerinde 8 Gauss, bileşen std 0,15. Öğretmen: 3 gizli katmanlı, 128 genişlikli MLP (35 330 parametre), girdisi (*z*, *t*) ve *t*'nin Fourier öznitelikleri; *v* tahmin eder, *t* ∼ *U*(0, 1) ile 6000 adımda eğitilir. Her yöntemin ölçütü aynı 20 000 gürültü örneğinden hesaplanır.

- `SW1`: dilimli Wasserstein-1, 128 sabit yönde sıralı izdüşüm farkı. "Dağılım uzaklığı" budur. Taban: iki bağımsız veri örneği arasında 0,0111.
- `kaliteli`: en yakın mod merkezine uzaklığı ≤ 3 SD olan örneklerin oranı. Gerçek veride beklenen `1 − e^(−4,5) = 0,9889`.
- `mod TV` ve `mod sayısı`: en yakın merkeze göre histogramın düzgün dağılımdan toplam değişim uzaklığı (küçük iyi) ve %2'den fazla örnek alan mod sayısı. Çeşitlilik kaybını ölçer.
- `x0_cozumlu`: çözümlü 𝔼[*x*|*z**t*] (Gauss karışımı sonsal ortalaması). Öğretmen ağını denetler.

**Bölümler.**

1. Elle örnek: 1B Gauss ve çözümlü öğretmenle *x̃* hedefi; DMD Eşitlik (2) ve (7)'nin kapalı biçimle Monte Carlo karşılaştırması.
2. Öğretmen eğitimi ve çözümlü sonsal ortalamayla denetimi.
3. Öğretmen DDIM'i, damıtmasız: 64, 32, …, 1 adım.
4. İlerlemeli damıtma: 64 → 32 → 16 → 8 → 4 → 2 → 1; her tur 2000 adım, öğrenci öğretmenden başlar.
5. DMD: dört eğitim (dağılım eşleme; + regresyon; sahte skoru 5 kat sık güncelleme; + GAN kaybı).
6. Yönlendirme damıtması: *w* girdi alan öğrenci.
7. ADD: çekişmeli + skor damıtma, ablasyonlar ve *λ* taraması.
8. Özet tablo ve şekiller.

#### Elle örnek (bölüm 1)

```
def alf(t):
    return math.cos(0.5 * math.pi * t)


def sgf(t):
    return math.sin(0.5 * math.pi * t)


def x0_1b(z, t):
    a, s = alf(t), sgf(t)
    return MU1 + a * S1 ** 2 / (a ** 2 * S1 ** 2 + s ** 2) * (z - a * MU1)


def ddim1(z, x, t, s):
    return alf(s) * x + sgf(s) / sgf(t) * (z - alf(t) * x)


t_, t1_, t2_ = 1.0, 0.75, 0.5
for ad, tt in (("t", t_), ("t'", t1_), ("t''", t2_)):
    print(f"{ad} = {tt}: alpha = {alf(tt):.6f}  sigma = {sgf(tt):.6f}")
z_t = 1.0
x_a = x0_1b(z_t, t_)
z_a = ddim1(z_t, x_a, t_, t1_)
x_b = x0_1b(z_a, t1_)
z_b = ddim1(z_a, x_b, t1_, t2_)
oran = sgf(t2_) / sgf(t_)
pay = z_b - oran * z_t
payda = alf(t2_) - oran * alf(t_)
x_t = pay / payda
print(f"z_t = {z_t}  x^(z_t) = {x_a:.6f}  z_t' = {z_a:.6f}  x^(z_t') = {x_b:.6f}  z_t'' = {z_b:.6f}")
print(f"sigma''/sigma = {oran:.6f}  pay = {pay:.6f}  payda = {payda:.6f}  x~ = {x_t:.6f}")
print(f"payda kapalı biçim sin(pi/(2N))/sigma_t (N = 2) = {math.sin(math.pi / 4) / sgf(t_):.6f}")
z_ogr = ddim1(z_t, x_t, t_, t2_)
print(f"öğrenci tek adım z~_t'' = {z_ogr:.6f}  öğretmen iki adım z_t'' = {z_b:.6f}  fark = {abs(z_ogr - z_b):.2e}")
print(f"öğretmenin t = 1'deki tahmini x^(z_t) = {x_a:.6f}; hedef x~ = {x_t:.6f} (veri ortalaması {MU1})")
v_t = (alf(t_) * z_t - x_t) / sgf(t_)
print(f"v hedefi v~ = (alpha z - x~)/sigma = {v_t:.6f}")
```

#### Takvim, veri, ağ, DDIM adımı

```
def al(t):
    """alpha_t = cos(pi t / 2) (makale §4: kosinüs takvimi, sigma^2 = 1 - alpha^2)."""
    return torch.cos(0.5 * math.pi * t)


def sg(t):
    return torch.sin(0.5 * math.pi * t)


K, YARICAP, SD = 8, 2.0, 0.15           # halka üzerinde 8 Gauss, bileşen std = 0,15
ACI = 2 * math.pi * torch.arange(K) / K
MERKEZ = YARICAP * torch.stack([torch.cos(ACI), torch.sin(ACI)], 1)     # (K, 2)


def veri(n, g=None):
    k = torch.randint(0, K, (n,), generator=g)
    return MERKEZ[k] + SD * torch.randn(n, 2, generator=g), k


def x0_cozumlu(z, t):
    """Çözümlü E[x | z_t]: bileşen ağırlığı r_k ~ N(z; alpha mu_k, (alpha^2 s^2 + sigma^2) I)."""
    a, s = al(t), sg(t)
    v = a ** 2 * SD ** 2 + s ** 2
    d2 = ((z[:, None, :] - a * MERKEZ[None]) ** 2).sum(-1)               # (n, K)
    r = torch.softmax(-0.5 * d2 / v, dim=1)
    m = MERKEZ[None] + (a * SD ** 2 / v) * (z[:, None, :] - a * MERKEZ[None])
    return (r[..., None] * m).sum(1)


# ---------------------------------------------------------------- ağ: v-tahmini (makale §4)
class Ag(nn.Module):
    def __init__(self, ek=0, h=128, L=3):
        super().__init__()
        self.ek = ek
        girdi = 2 + 13 + ek
        kat = [nn.Linear(girdi, h), nn.SiLU()]
        for _ in range(L - 1):
            kat += [nn.Linear(h, h), nn.SiLU()]
        kat += [nn.Linear(h, 2)]
        self.f = nn.Sequential(*kat)

    def forward(self, z, t, ek=None):
        t = t.expand(z.shape[0]) if t.dim() == 0 else t
        fr = (2.0 ** torch.arange(6)) * math.pi
        te = torch.cat([t[:, None], torch.sin(t[:, None] * fr), torch.cos(t[:, None] * fr)], 1)
        girdi = [z, te] + ([ek] if ek is not None else [])
        return self.f(torch.cat(girdi, 1))


def x_of_v(z, t, v):
    """x^ = alpha z - sigma v (makale Ek D)."""
    t = t.expand(z.shape[0]) if t.dim() == 0 else t
    return al(t)[:, None] * z - sg(t)[:, None] * v


def v_of_x(z, t, x):
    t = t.expand(z.shape[0]) if t.dim() == 0 else t
    return (al(t)[:, None] * z - x) / sg(t)[:, None]


def xhat(model, z, t, ek=None):
    return x_of_v(z, t, model(z, t, ek))


def ddim_adim(z, x, t, s):
    """Makale (7): z_s = alpha_s x^ + sigma_s (z_t - alpha_t x^) / sigma_t."""
    t = t.expand(z.shape[0]) if t.dim() == 0 else t
    s = s.expand(z.shape[0]) if s.dim() == 0 else s
    return al(s)[:, None] * x + (sg(s) / sg(t))[:, None] * (z - al(t)[:, None] * x)


@torch.no_grad()
def ornekle(xf, z, N):
    """N adımlı DDIM; xf(z, t) -> x^. t = 1, (N-1)/N, ..., 1/N, sonra 0."""
    ts = torch.linspace(1, 0, N + 1)
    for i in range(N):
        z = ddim_adim(z, xf(z, ts[i]), ts[i], ts[i + 1])
    return z
```

#### Ölçütler

```
G_EV = torch.Generator().manual_seed(123)
Z_EV = torch.randn(20000, 2, generator=G_EV)
X_EV, _ = veri(20000, G_EV)
YON = torch.randn(128, 2, generator=G_EV)
YON = YON / YON.norm(dim=1, keepdim=True)


def sw1(a, b):
    """Dilimli Wasserstein-1: 128 sabit yönde izdüşümlerin sıralı farkı."""
    pa, pb = (a @ YON.T).sort(0).values, (b @ YON.T).sort(0).values
    return (pa - pb).abs().mean().item()


def mod_olcut(x):
    """(kaliteli oran: en yakın merkeze <= 3 SD, mod TV: en yakın merkez histogramı ile düzgün arasında)."""
    d = torch.cdist(x, MERKEZ)
    k = d.argmin(1)
    kal = (d.min(1).values <= 3 * SD).float().mean().item()
    p = torch.bincount(k, minlength=K).float() / len(x)
    return kal, 0.5 * (p - 1.0 / K).abs().sum().item(), int((p > 0.02).sum())


def rapor(ad, x):
    kal, tv, nm = mod_olcut(x)
    return f"{ad:<34} SW1 = {sw1(x, X_EV):.4f}  kaliteli = {kal:.4f}  mod TV = {tv:.4f}  mod sayısı = {nm}"
```

#### İlerlemeli damıtma (Algoritma 2)

`pd_tur`, matematik bölümü madde 3'ün kodudur: iki öğretmen DDIM adımı (`t1`, `t2`), hedef `xt` (adım 4), *v* hedefi `vt` ve *v*-kaybı. `t = i/N` ayrık seçilir. Özel durum *t*′′ = 0 için `clamp(min=0)` yeter: *σ*₀ = 0 olduğundan oran 0 olur.

```
def pd_tur(ogr, N, tohum):
    """Öğrenci = öğretmenin kopyası; 2 öğretmen DDIM adımı -> 1 öğrenci adımı hedefi (makale (43))."""
    torch.manual_seed(tohum)
    ogrenci = copy.deepcopy(ogr)
    for p in ogrenci.parameters():
        p.requires_grad_(True)
    o = torch.optim.Adam(ogrenci.parameters(), lr=1e-3)
    sc = torch.optim.lr_scheduler.CosineAnnealingLR(o, ADIM_PD, eta_min=1e-5)
    for it in range(ADIM_PD):
        x, _ = veri(1024)
        t = torch.randint(1, N + 1, (1024,)).float() / N              # t = i/N, i ~ Cat[1..N]
        e = torch.randn(1024, 2)
        z = al(t)[:, None] * x + sg(t)[:, None] * e
        with torch.no_grad():
            t1, t2 = t - 0.5 / N, (t - 1.0 / N).clamp(min=0)
            x1 = xhat(ogr, z, t)
            z1 = ddim_adim(z, x1, t, t1)
            x2 = xhat(ogr, z1, t1)
            z2 = ddim_adim(z1, x2, t1, t2)
            oran = (sg(t2) / sg(t))[:, None]
            xt = (z2 - oran * z) / (al(t2)[:, None] - oran * al(t)[:, None])
            vt = v_of_x(z, t, xt)
        kayip = F.mse_loss(ogrenci(z, t), vt)
        o.zero_grad()
        kayip.backward()
        o.step()
        sc.step()
    for p in ogrenci.parameters():
        p.requires_grad_(False)
    return ogrenci, kayip.item()
```

```
ogr = OGRT
PD_X, PD_SW = {}, {}
for N in (32, 16, 8, 4, 2, 1):
    t_bas = time.time()
    ogr, son_kayip = pd_tur(ogr, N, 100 + N)
    xf = (lambda m: (lambda z, t: xhat(m, z, t)))(ogr)
    PD_X[N] = ornekle(xf, Z_EV, N)
    PD_SW[N] = sw1(PD_X[N], X_EV)
    print(rapor(f"PD öğrenci, {N} adım", PD_X[N]) + f"  ||x_N - x_64|| = {(PD_X[N] - X_REF).norm(dim=1).mean().item():.4f}  son kayıp {son_kayip:.2e}  ({time.time() - t_bas:.0f} sn)")
PD_1 = ogr
```

#### DMD ve DMD2 benzeri eğitim

`g = w * al(t) * (s_sahte - s_gercek)` Eşitlik (7)-(8)'in yazımıdır; `kayip_g = (g * x).sum() / B` yapay bir kayıptır: *g*'nin sabit tutulduğu bu ifadenin *x*'e gradyanı tam *g*'dir, *θ*'ya zincirle *g* *dG*/*dθ* gelir. `fake_orani` sahte skor adımlarının üretici adımına oranıdır (iki zaman ölçekli güncelleme). `gan` ağırlığı sıfırdan büyükse üretici kaybına gerçek ve üretilen örnekleri ayıran küçük bir MLP'nin doymayan kaybı eklenir.

```
def dmd_egit(ad, adim=int(1500 * HIZ), reg=0.0, fake_orani=1, gan=0.0, tohum=0, init="ogretmen"):
    """Generator G(z) (zamansız: t = 1 sabit girdi); gerçek skor = dondurulmuş öğretmen, sahte skor = öğrenilen x^ ağı."""
    torch.manual_seed(tohum)
    G = copy.deepcopy(OGRT) if init == "ogretmen" else Ag()
    for p in G.parameters():
        p.requires_grad_(True)
    sahte = copy.deepcopy(OGRT)
    for p in sahte.parameters():
        p.requires_grad_(True)
    og = torch.optim.Adam(G.parameters(), lr=2e-4)
    os_ = torch.optim.Adam(sahte.parameters(), lr=1e-3)
    if gan > 0:
        D = nn.Sequential(nn.Linear(2, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 1))
        od = torch.optim.Adam(D.parameters(), lr=1e-3)
    g1 = lambda z: xhat(G, z, torch.tensor(1.0))
    if reg > 0:
        zr = torch.randn(4096, 2)
        yr = ornekle(OGRT_F, zr, 64)                                      # eşleştirilmiş veri (makale §3.3)
    for it in range(adim):
        # --- üretici güncellemesi (Eşitlik (7)-(8) + isteğe bağlı regresyon / GAN)
        z = torch.randn(512, 2)
        x = g1(z)
        t = 0.02 + 0.96 * torch.rand(512)                                # Tmin = 0,02 T, Tmax = 0,98 T
        xt = al(t)[:, None] * x + sg(t)[:, None] * torch.randn(512, 2)
        with torch.no_grad():
            mb = xhat(OGRT, xt, t)
            mf = xhat(sahte, xt, t)
            s_gercek = -(xt - al(t)[:, None] * mb) / sg(t)[:, None] ** 2             # (4)
            s_sahte = -(xt - al(t)[:, None] * mf) / sg(t)[:, None] ** 2              # (5)
            ort_hata = (mb - x).abs().mean(1, keepdim=True)                           # ||mu_base - x||_1 / (C S)
            w = sg(t)[:, None] ** 2 / al(t)[:, None] / ort_hata                       # (8)
            g = w * al(t)[:, None] * (s_sahte - s_gercek)                             # (7)
        kayip_g = (g * x).sum() / 512
        if reg > 0:
            j = torch.randint(0, 4096, (256,))
            kayip_g = kayip_g + reg * F.mse_loss(g1(zr[j]), yr[j])
        if gan > 0:
            kayip_g = kayip_g + gan * F.softplus(-D(x)).mean()
        og.zero_grad()
        kayip_g.backward()
        og.step()
        # --- sahte skor (ve ayırıcı) güncellemesi (Eşitlik (6))
        for _ in range(fake_orani):
            with torch.no_grad():
                x = g1(torch.randn(512, 2))
            t = torch.rand(512).clamp(1e-3, 1.0)
            e = torch.randn(512, 2)
            z_ = al(t)[:, None] * x + sg(t)[:, None] * e
            v_ = al(t)[:, None] * e - sg(t)[:, None] * x
            ks = F.mse_loss(sahte(z_, t), v_)
            os_.zero_grad()
            ks.backward()
            os_.step()
            if gan > 0:
                gercek, _ = veri(512)
                kd = F.softplus(-D(gercek)).mean() + F.softplus(D(x)).mean()
                od.zero_grad()
                kd.backward()
                od.step()
    with torch.no_grad():
        return g1(Z_EV)
```

```
DMD = {}
for ad, kw in (("DMD (yalnız dağılım eşleme)", {}),
               ("DMD + regresyon (lambda 0,25)", dict(reg=0.25)),
               ("DMD2-tarzı: 5 sahte güncelleme", dict(fake_orani=5)),
               ("DMD2-tarzı: 5 + GAN kaybı", dict(fake_orani=5, gan=0.05))):
    t_bas = time.time()
    DMD[ad] = dmd_egit(ad, **kw)
    print(rapor(ad, DMD[ad]) + f"  ||x - x_64|| = {(DMD[ad] - X_REF).norm(dim=1).mean().item():.4f}  ({time.time() - t_bas:.0f} sn)")
```

#### Yönlendirme damıtması

Koşullu öğretmen *p* = 0,4 olasılıkla rastgele etiketle, 0,15 olasılıkla boş etiketle eğitilir (Ders 6.3). Etiket gürültülü olduğundan *w* = 0 koşullu model sınıfı ancak kısmen izler; *w* büyüdükçe sınıf doğruluğu artar. Öğrenci öğretmenin ağırlıklarını alır, yeni *w* sütunu sıfırdır.

```
def v_yonlendirilmis(z, t, c, w):
    """v_w = v_c + w (v_c - v_u): Ders 0014'ün (1 + w) biçimi; v, x^'ın doğrusal işlevi olduğu için eşdeğer."""
    vc = KOS(z, t, bir_sicak(c))
    vu = KOS(z, t, bir_sicak(torch.full_like(c, SIF)))
    return vc + w[:, None] * (vc - vu)


def egit_yonlendirme():
    """Öğrenci: girdi (z, t, sınıf, w); hedef v_w. Ağırlıklar öğretmenden, yeni w sütunu sıfır."""
    torch.manual_seed(12)
    og = Ag(ek=NSN + 2)
    with torch.no_grad():
        for a_, b_ in zip(og.f, KOS.f):
            if isinstance(a_, nn.Linear):
                if a_ is og.f[0]:
                    a_.weight.zero_()
                    a_.weight[:, :b_.weight.shape[1]] = b_.weight
                else:
                    a_.weight.copy_(b_.weight)
                a_.bias.copy_(b_.bias)
    for p in og.parameters():
        p.requires_grad_(True)
    o = torch.optim.Adam(og.parameters(), lr=1e-3)
    n = int(4000 * HIZ)
    sc = torch.optim.lr_scheduler.CosineAnnealingLR(o, n, eta_min=1e-5)
    for it in range(n):
        x, k = veri(1024)
        c = torch.randint(0, NSN, (1024,))
        w = W_MAX * torch.rand(1024)
        t = torch.rand(1024).clamp(1e-3, 1.0)
        e = torch.randn(1024, 2)
        z = al(t)[:, None] * x + sg(t)[:, None] * e
        with torch.no_grad():
            hedef = v_yonlendirilmis(z, t, c, w)
        kayip = F.mse_loss(og(z, t, torch.cat([bir_sicak(c), (w / W_MAX)[:, None]], 1)), hedef)
        o.zero_grad()
        kayip.backward()
        o.step()
        sc.step()
    for p in og.parameters():
        p.requires_grad_(False)
    return og, kayip.item()
```

#### ADD benzeri eğitim

Ayırıcı yalnız 2B noktaya bakan küçük bir MLP'dir; makaledeki dondurulmuş DINOv2 özellik ağı *F* ve metin-görüntü koşullandırması yoktur. Öğrenci zaman kümesi {1; 0,75; 0,5; 0,25} (*N* = 4); çıkarımda her adımdan sonra tahmin bir sonraki zamana yeniden gürültülenir. Bu örnekleme kuralı bu dersin yazımıdır; makale metni çok adımlı örneklemeyi yalnız "öğrenci bir difüzyon modeli olduğundan mümkün" diye anlatır.

```
@torch.no_grad()
def add_ornekle(S, z, adim, tohum=77):
    g = torch.Generator().manual_seed(tohum)
    izgara = {1: [1.0], 2: [1.0, 0.5], 4: [1.0, 0.75, 0.5, 0.25]}[adim]
    x = z
    for j, tau in enumerate(izgara):
        xh = xhat(S, x, torch.tensor(tau))
        if j + 1 < len(izgara):
            s = torch.tensor(izgara[j + 1])
            x = al(s) * xh + sg(s) * torch.randn(x.shape, generator=g)         # yeniden gürültüleme
    return xh


def add_egit(adv=True, dist=True, init="ogretmen", tohum=0, adim=int(2000 * HIZ), lam=None):
    lam = LAM if lam is None else lam
    torch.manual_seed(tohum)
    S = copy.deepcopy(OGRT) if init == "ogretmen" else Ag()
    for p in S.parameters():
        p.requires_grad_(True)
    D = nn.Sequential(nn.Linear(2, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 1))
    og = torch.optim.Adam(S.parameters(), lr=2e-4)
    od = torch.optim.Adam(D.parameters(), lr=5e-4)
    for it in range(adim):
        x0, _ = veri(512)
        s = TAU[torch.randint(0, 4, (512,))]
        e = torch.randn(512, 2)
        xs = al(s)[:, None] * x0 + sg(s)[:, None] * e
        xh = xhat(S, xs, s)
        if adv:                                            # ayırıcı: menteşe kaybı (3) + R1
            x0r = x0.clone().requires_grad_(True)
            dr = D(x0r)
            r1 = torch.autograd.grad(dr.sum(), x0r, create_graph=True)[0].pow(2).sum(1).mean()
            kd = F.relu(1 - dr).mean() + F.relu(1 + D(xh.detach())).mean() + 1e-3 * r1
            od.zero_grad()
            kd.backward()
            od.step()
        kayip = xh.sum() * 0
        if adv:                                            # üretici: -D (2)
            kayip = kayip - D(xh).mean()
        if dist:                                           # skor damıtma (4): c(t) = alpha_t, d = kare öklid
            t = 0.02 + 0.96 * torch.rand(512)
            xht = al(t)[:, None] * xh.detach() + sg(t)[:, None] * torch.randn(512, 2)
            with torch.no_grad():
                hedef = xhat(OGRT, xht, t)
            kayip = kayip + lam * (al(t) * ((xh - hedef) ** 2).sum(1)).mean()
        og.zero_grad()
        kayip.backward()
        og.step()
    for p in S.parameters():
        p.requires_grad_(False)
    return S
```

```
ADD = {}
for ad, kw in (("ADD (çekişmeli + damıtma)", {}),
               ("yalnız çekişmeli", dict(dist=False)),
               ("yalnız skor damıtma", dict(adv=False)),
               ("ADD, öğrenci rastgele ilk değer", dict(init="rastgele"))):
    t_bas = time.time()
    S = add_egit(**kw)
    ADD[ad] = {n: add_ornekle(S, Z_EV, n) for n in (1, 2, 4)}
    for n in (1, 2, 4):
        print(rapor(f"{ad}, {n} adım", ADD[ad][n]))
    print(f"  ({time.time() - t_bas:.0f} sn)")
print("lambda taraması (çekişmeli + damıtma; makale lambda = 2,5):")
for lam in (0.25, 2.5):
    S = add_egit(lam=lam)
    for n in (1, 4):
        print(rapor(f"lambda = {lam}, {n} adım", add_ornekle(S, Z_EV, n)))
```

#### Çıktı 1: elle örnek ve DMD gradyan denetimi

```
t = 1.0: alpha = 0.000000  sigma = 1.000000
t' = 0.75: alpha = 0.382683  sigma = 0.923880
t'' = 0.5: alpha = 0.707107  sigma = 0.707107
z_t = 1.0  x^(z_t) = 1.000000  z_t' = 1.306563  x^(z_t') = 1.099294  z_t'' = 1.455343
sigma''/sigma = 0.707107  pay = 0.748236  payda = 0.707107  x~ = 1.058165
payda kapalı biçim sin(pi/(2N))/sigma_t (N = 2) = 0.707107
öğrenci tek adım z~_t'' = 1.455343  öğretmen iki adım z_t'' = 1.455343  fark = 2.22e-16
öğretmenin t = 1'deki tahmini x^(z_t) = 1.000000; hedef x~ = 1.058165 (veri ortalaması 1.0)
v hedefi v~ = (alpha z - x~)/sigma = -1.058165
Denklem (2): KL türevi kapalı = -2.000000  MC -E[(s_real - s_fake) dG/dtheta] = -2.000000
Denklem (7), t = 0,5, w = 1: kapalı = -1.000000  MC E[alpha (s_fake - s_real) dG/dtheta] = -1.000000
```

**Çıktıyı oku.** Tek adımlı öğrenci, *x̃* ile öğretmenin iki adımına 10⁻¹⁶ düzeyinde eşit. Payda kapalı biçimle aynı (0,707107). *x̃* = 1,058165, öğretmenin tek adımlı tahmininden (1,000000) ayrılır. DMD Eşitlik (2): kapalı −2, Monte Carlo −2,000000. Eşitlik (7): −1,000000 ikisinde de (elle örnekteki *α*²(*θ* − *μ*ᵣ)/*v*ᵣₑₐₗ değeri).

#### Çıktı 2: öğretmen

```
parametre sayısı: 35330
adım     0  v kaybı 1.4402
adım  3000  v kaybı 1.1930
adım  5999  v kaybı 1.2223
t = 0.2: ||x^_ağ - E[x|z]|| ortalama = 0.0176  ||E[x|z]|| ortalama = 1.9919
t = 0.5: ||x^_ağ - E[x|z]|| ortalama = 0.0236  ||E[x|z]|| ortalama = 1.6924
t = 0.8: ||x^_ağ - E[x|z]|| ortalama = 0.0147  ||E[x|z]|| ortalama = 0.7745
[öğretmen eğitimi 27 sn]
```

Öğretmenin *x̂*'i çözümlü sonsal ortalamaya 0,015-0,024 uzaklıkta (ortalama norm 0,77-1,99). *v* kaybı 1,2 civarında kalır: kayıp indirgenemez gürültü varyansını da içerir; kalite ölçütü bu sınama ve bölüm 3'tür.

#### Çıktı 3: öğretmen DDIM'i, damıtmasız

```
veri (ikinci örnek, taban)         SW1 = 0.0111  kaliteli = 0.9883  mod TV = 0.0082  mod sayısı = 8
öğretmen, 64 adım                  SW1 = 0.0199  kaliteli = 0.9639  mod TV = 0.0115  mod sayısı = 8
öğretmen, 32 adım                  SW1 = 0.0235  kaliteli = 0.9594  mod TV = 0.0117  mod sayısı = 8  ||x_N - x_64|| = 0.0106
öğretmen, 16 adım                  SW1 = 0.0312  kaliteli = 0.9499  mod TV = 0.0114  mod sayısı = 8  ||x_N - x_64|| = 0.0313
öğretmen, 8 adım                   SW1 = 0.0488  kaliteli = 0.9149  mod TV = 0.0129  mod sayısı = 8  ||x_N - x_64|| = 0.0731
öğretmen, 4 adım                   SW1 = 0.0955  kaliteli = 0.7735  mod TV = 0.0146  mod sayısı = 8  ||x_N - x_64|| = 0.1769
öğretmen, 2 adım                   SW1 = 0.4097  kaliteli = 0.1863  mod TV = 0.0145  mod sayısı = 8  ||x_N - x_64|| = 0.6757
öğretmen, 1 adım                   SW1 = 1.2431  kaliteli = 0.0000  mod TV = 0.1245  mod sayısı = 8  ||x_N - x_64|| = 1.9477
```

64 adımda öğretmen veriye SW1 = 0,0199 uzaklıkta (taban 0,0111). Adım sayısı düşünce bozulma hızlanır: 8 adım 0,0488; 4 adım 0,0955; 2 adım 0,4097; 1 adım 1,2431. Tek adımda hiçbir örnek bir moda yakın değildir (`kaliteli` = 0): *z*₁'den veriye tek bir doğrusal *x̂* adımı, ağ ortalamayı tahmin ettiğinden örnekleri merkeze yığar. Bu, PD'nin çözdüğü sorundur.

#### Çıktı 4: ilerlemeli damıtma

```
PD öğrenci, 32 adım                SW1 = 0.0200  kaliteli = 0.9627  mod TV = 0.0116  mod sayısı = 8  ||x_N - x_64|| = 0.0010  son kayıp 3.34e-06  (15 sn)
PD öğrenci, 16 adım                SW1 = 0.0201  kaliteli = 0.9612  mod TV = 0.0117  mod sayısı = 8  ||x_N - x_64|| = 0.0028  son kayıp 1.07e-05  (16 sn)
PD öğrenci, 8 adım                 SW1 = 0.0204  kaliteli = 0.9587  mod TV = 0.0119  mod sayısı = 8  ||x_N - x_64|| = 0.0059  son kayıp 5.06e-05  (13 sn)
PD öğrenci, 4 adım                 SW1 = 0.0205  kaliteli = 0.9471  mod TV = 0.0115  mod sayısı = 8  ||x_N - x_64|| = 0.0133  son kayıp 2.34e-04  (11 sn)
PD öğrenci, 2 adım                 SW1 = 0.0217  kaliteli = 0.9302  mod TV = 0.0114  mod sayısı = 8  ||x_N - x_64|| = 0.0279  son kayıp 5.57e-04  (11 sn)
PD öğrenci, 1 adım                 SW1 = 0.0227  kaliteli = 0.9147  mod TV = 0.0110  mod sayısı = 8  ||x_N - x_64|| = 0.0432  son kayıp 1.03e-03  (14 sn)
```

Her turdan sonra öğrenci kendi adım sayısında öğretmenin 64 adımına çok yakındır. 4 adımda SW1 = 0,0205 (damıtmasız öğretmen 0,0955); 2 adımda 0,0217 (0,4097); 1 adımda 0,0227 (1,2431). 1 adımlı öğrencinin SW1 değeri öğretmenin 64 adımından (0,0199) az yukarıdadır (taban 0,0111); 8 modun hepsini korur (`mod sayısı` 8, mod TV 0,0110). Haritanın korunması: `‖x_N − x_64‖` 1 adımda 0,0432, damıtmasız 1 adımda 1,9477. Kayıp her turda artar (3×10⁻⁶ → 1×10⁻³): hedef, adım sayısı azaldıkça öğrenmesi daha zor bir haritadır. `kaliteli` 0,9627'den 0,9147'ye iner: modların kenarına düşen örnek oranı artar. Olası neden, küçük ağın modlar arasındaki keskin ayrımı tek adımda tam sığdıramamasıdır; bu derste ayrıca sınanmadı.

#### Çıktı 5: DMD ve DMD2 benzeri eğitim

```
DMD (yalnız dağılım eşleme)        SW1 = 0.0893  kaliteli = 0.6593  mod TV = 0.0477  mod sayısı = 8  ||x - x_64|| = 0.3673  (24 sn)
DMD + regresyon (lambda 0,25)      SW1 = 0.1418  kaliteli = 0.6509  mod TV = 0.0223  mod sayısı = 8  ||x - x_64|| = 0.3028  (22 sn)
DMD2-tarzı: 5 sahte güncelleme     SW1 = 0.0455  kaliteli = 0.7829  mod TV = 0.0109  mod sayısı = 8  ||x - x_64|| = 0.2707  (49 sn)
DMD2-tarzı: 5 + GAN kaybı          SW1 = 0.0440  kaliteli = 0.8130  mod TV = 0.0097  mod sayısı = 8  ||x - x_64|| = 0.2528  (103 sn)
```

Hepsi tek adımlı örnekleyicidir (1 ağ çağrısı). Öğretmenin 64 adımlı örneğine kıyasla:

- **Dağılım eşleme tek başına:** SW1 = 0,0893, `kaliteli` 0,6593, mod TV 0,0477. 8 mod hâlâ var ama ağırlıkları dengesiz (TV büyük) ve örnekler dağınık.
- **+ regresyon (`λ_reg = 0,25`):** mod TV 0,0477 → 0,0223 düşer: regresyon modları dengeler (DMD Şekil 3 ve Tablo 2'nin yönü). SW1 ise 0,0893 → 0,1418 kötüleşir; Olası neden: 1500 adımda MSE regresyonu üreticiyi çiftlerin ortalamasına çeker; bu derste ayrıca sınanmadı. DMD'deki LPIPS yerine burada MSE kullanıldı; Ek I MSE'nin de çalıştığını bildirir.
- **Sahte skoru 5 kat sık güncelleme:** SW1 0,0893 → 0,0455, mod TV 0,0477 → 0,0109, `kaliteli` 0,6593 → 0,7829. Sahte skoru sık güncellemek (Hata 4) bu oyuncakta yüksek getirili tek değişikliktir.
- **+ GAN kaybı:** SW1 0,0440, mod TV 0,0097, `kaliteli` 0,8130. En iyi tek adımlı DMD türü. Yine de ilerlemeli damıtmanın 1 adımına (SW1 0,0227, `kaliteli` 0,9147) ulaşmaz: oyuncakta PD'nin elinde öğretmenin tam haritası var.

Dikkat: bu, DMD2'nin makale sonuçlarını doğrulamaz; DMD2 bu derste indirilmedi. Burada yalnız üç bileşenin (TTUR, GAN, regresyonsuzluk) oyuncakta etkisi görülür. Kaynaklar ve sayılar arasındaki fark: makale gerçek görüntüde, burası 2B nokta bulutu.

#### Çıktı 6: yönlendirme damıtması

```
koşullu öğretmen son v kaybı 1.0122
yönlendirme öğrencisi son kayıp 3.51e-03
öğretmen: iki çağrı/adım (koşullu + koşulsuz); öğrenci: bir çağrı/adım. 32 adım DDIM.
w = 0.0: öğretmen yarıçap 1.9912  öğrenci yarıçap 1.9904  ||x_ög - x_öğr|| = 0.0957  sınıf doğruluğu 0.6891 / 0.7209  NFE 64 / 32
w = 1.0: öğretmen yarıçap 2.0414  öğrenci yarıçap 2.0413  ||x_ög - x_öğr|| = 0.0265  sınıf doğruluğu 0.9264 / 0.9247  NFE 64 / 32
w = 3.0: öğretmen yarıçap 2.1603  öğrenci yarıçap 2.1570  ||x_ög - x_öğr|| = 0.0512  sınıf doğruluğu 0.9945 / 0.9944  NFE 64 / 32
```

*w* = 0: koşullu öğretmen etiketi yalnız %68,9 izler (etiket gürültüsü %40: 0,6 + 0,4/4 = 0,7 beklenir). *w* = 1: 0,9264; *w* = 3: 0,9945. Yönlendirme etiket belirsizliğini giderir (*p*(*x*|*c*) *p*(*c*|*x*)ʷ, Ders 6.3). Öğrencinin doğruluğu öğretmeninkiyle neredeyse aynı (0,9247 ve 0,9264; 0,9944 ve 0,9945) ve her adımda 1 çağrı yeter: öğretmen 64, öğrenci 32 çağrı. Yarıçap da aynı şekilde *w* ile artar (1,99 → 2,04 → 2,16): CFG örnekleri halkadan dışarı iter; öğrenci bunu da taklit eder. Eşleşmiş örnek uzaklığı `‖x_ög − x_öğr‖` 0,03-0,10 (bileşen std 0,15). *w* = 0'daki fark en büyük (0,0957): öğrenci tek *w* için değil bütün *w* ∈ [0, 4] için eğitildi.

#### Çıktı 7: ADD benzeri eğitim

```
ADD (çekişmeli + damıtma), 1 adım  SW1 = 0.1959  kaliteli = 0.5235  mod TV = 0.0799  mod sayısı = 8
ADD (çekişmeli + damıtma), 2 adım  SW1 = 0.2318  kaliteli = 0.5479  mod TV = 0.1176  mod sayısı = 8
ADD (çekişmeli + damıtma), 4 adım  SW1 = 0.2096  kaliteli = 0.6578  mod TV = 0.0806  mod sayısı = 8
  (38 sn)
yalnız çekişmeli, 1 adım           SW1 = 0.3571  kaliteli = 0.4543  mod TV = 0.2127  mod sayısı = 8
yalnız çekişmeli, 2 adım           SW1 = 0.2941  kaliteli = 0.4430  mod TV = 0.1331  mod sayısı = 8
yalnız çekişmeli, 4 adım           SW1 = 0.2216  kaliteli = 0.6768  mod TV = 0.0871  mod sayısı = 8
  (32 sn)
yalnız skor damıtma, 1 adım        SW1 = 1.3805  kaliteli = 0.0002  mod TV = 0.8727  mod sayısı = 1
yalnız skor damıtma, 2 adım        SW1 = 1.0636  kaliteli = 0.0000  mod TV = 0.5523  mod sayısı = 4
yalnız skor damıtma, 4 adım        SW1 = 0.9510  kaliteli = 0.0000  mod TV = 0.4852  mod sayısı = 6
  (13 sn)
ADD, öğrenci rastgele ilk değer, 1 adım SW1 = 0.9514  kaliteli = 0.4617  mod TV = 0.4538  mod sayısı = 5
ADD, öğrenci rastgele ilk değer, 2 adım SW1 = 0.6763  kaliteli = 0.5053  mod TV = 0.3270  mod sayısı = 6
ADD, öğrenci rastgele ilk değer, 4 adım SW1 = 0.6564  kaliteli = 0.5282  mod TV = 0.3300  mod sayısı = 6
  (37 sn)
lambda taraması (çekişmeli + damıtma; makale lambda = 2,5):
lambda = 0.25, 1 adım              SW1 = 0.2486  kaliteli = 0.4666  mod TV = 0.1106  mod sayısı = 8
lambda = 0.25, 4 adım              SW1 = 0.2928  kaliteli = 0.5800  mod TV = 0.1586  mod sayısı = 8
lambda = 2.5, 1 adım               SW1 = 1.0084  kaliteli = 0.7253  mod TV = 0.6249  mod sayısı = 3
lambda = 2.5, 4 adım               SW1 = 0.6669  kaliteli = 0.8897  mod TV = 0.3393  mod sayısı = 6
```

Dört eğitim ve bir *λ* taraması. Öğrenci öğretmenden başlar, 2000 adım, her adımda 512 örnek. Ana ADD eğitimi *λ* = 1 ile yapıldı (makalenin değeri 2,5; aşağıdaki tarama neden değiştirdiğimi gösterir).

- **ADD (çekişmeli + damıtma):** 1 adımda SW1 = 0,1959, 8 modun hepsi var, mod TV 0,0799. 4 adımda SW1 0,2096 ama `kaliteli` 0,5235 → 0,6578 yükselir: adım sayısı örnekleri modlara yaklaştırır. SW1 aynı kalır: yeniden gürültüleme her adımda küçük bir ağırlık dengesizliği taşır.
- **Yalnız çekişmeli:** 1 adımda SW1 0,3571, mod TV 0,2127: mod ağırlıkları çok dengesiz. Yalnız ayırıcıya yaslanmanın bedeli budur (ADD Tablo 1d yönünde: iki kayıp birlikte daha iyi).
- **Yalnız skor damıtma:** 1 adımda tek moda çöker (`mod sayısı` 1, SW1 1,3805). Her örnek öğretmenin denoiser'ına doğru kayar, örnekleri birbirinden uzaklaştıran bir terim yok: DMD Şekil 3(a)'daki "yalnız gerçek skor" çöküşünün aynısı. ADD Tablo 1d: FID 315,6.
- **Rastgele ilk değer:** 1 adımda SW1 0,9514, 5 mod. Ön eğitimsiz öğrenci aynı eğitim bütçesinde belirgin kötü (ADD Tablo 1c yönünde: FID 293,6).
- ***λ* taraması:** 0,25 → SW1 0,2486; 1 → 0,1959; 2,5 (makale) → 1,0084 ve yalnız 3 mod. Bu oyuncakta makalenin değeri modları düşürür: damıtma terimi çekişmeli terimi ezer. *λ*'nın uygun ölçeği ağa, ayırıcıya ve kayıp ölçeğine bağlıdır; makalenin değeri buraya taşınmaz. Tek tohum ve üç *λ* değeri: ince bir sonuç sayma.

Bu oyuncak ADD'nin makale kalitesini ölçmez: ayırıcı, DINOv2 özellik ağı olmayan 2B bir MLP'dir ve 2000 adımda yakınsamamıştır (`kaliteli` 0,52-0,66). Yalnız üç eğilimi gösterir: iki kayıp birlikte tek kayıptan iyidir, yalnız damıtma çöker, ön eğitim önemlidir.

#### Çıktı 8: özet tablo

```
yöntem                                NFE      SW1  kaliteli   mod TV  mod
öğretmen DDIM, 64 adım                 64   0.0199    0.9639   0.0115    8
öğretmen DDIM, 4 adım                   4   0.0955    0.7735   0.0146    8
öğretmen DDIM, 1 adım                   1   1.2431    0.0000   0.1245    8
ilerlemeli damıtma, 4 adım              4   0.0205    0.9471   0.0115    8
ilerlemeli damıtma, 1 adım              1   0.0227    0.9147   0.0110    8
DMD (yalnız dağılım eşleme)             1   0.0893    0.6593   0.0477    8
DMD + regresyon (lambda 0,25)           1   0.1418    0.6509   0.0223    8
DMD2-tarzı: 5 sahte güncelleme          1   0.0455    0.7829   0.0109    8
DMD2-tarzı: 5 + GAN kaybı               1   0.0440    0.8130   0.0097    8
ADD, 1 adım                             1   0.1959    0.5235   0.0799    8
ADD, 4 adım                             4   0.2096    0.6578   0.0806    8

PNG: 0022_ilerlemeli.png 0022_dmd_add.png 0022_yonlendirme.png
toplam süre: 582 sn
```

1 ağ çağrılı satırlarda SW1 sırası: ilerlemeli damıtma 0,0227 < DMD2 benzeri + GAN 0,0440 < DMD2 benzeri 0,0455 < DMD 0,0893 < DMD + regresyon 0,1418 < ADD 0,1959; damıtmasız öğretmenin 1 adımı 1,2431. 8 modu da koruyan yöntemler PD, DMD ve DMD2 benzerleri; çöküş yalnız ADD ablasyonlarında (yalnız skor damıtma: 1 mod; *λ* = 2,5: 3 mod) görüldü. Mod TV: PD 0,0110 ve DMD2 + GAN 0,0097, öğretmenin 64 adımına (0,0115) eşit düzeyde; DMD 0,0477 ve ADD 0,0799 daha dengesiz.

**Makaleyle karşılaştırma.** Gerçek görüntüde sıra farklıdır: DMD Tablo 1 (ImageNet 64×64, FID): PD 1 adım 15,39; DMD 1 adım 2,62; öğretmen EDM 512 çağrıyla 2,32. Burada tersine, PD en iyi. Neden: 2B halkada öğretmenin 64 adımlı haritası yumuşak bir fonksiyondur ve küçük bir MLP onu tek adımda neredeyse tam öğrenir. Görüntülerde bu harita çok daha karmaşıktır ve regresyonla öğrenilen tek adımlı öğrenci kapasite sınırına çarpar. Sıra bir ölçek ve boyut sonucudur; oyuncak bunu ispatlamaz, yalnız yöntemlerin mekaniğini ve her birinin neyi kaybettirdiğini gösterir.

**Makalelerdeki adım sayısı ve kalite.** Yalnız bu derste okunan kaynaklardaki sayılar; ölçütler ve veri kümeleri farklıdır, satırlar birbiriyle kıyaslanmaz.

![Tablo](gorsel/k1-tab-01.png)

![İlerlemeli damıtma: örnekler ve adım sayısına göre SW1](gorsel/k1-sek-03.png)

*Şekil 3. Üst sıra: veri, öğretmen 4 adım, öğretmen 1 adım, ilerlemeli damıtma 1 adım. Öğretmen 1 adımda merkeze yığılır; öğrenci 8 modu da bulur. Alt sıra: SW1 ve haritanın korunması (`‖x_N − x_64‖`) adım sayısına karşı (log ölçek); mavi öğrenci, turuncu damıtmasız öğretmen. Kesikli gri: veri-veri tabanı 0,0111. Sağdaki iki panel PD öğrencisinin 4 ve 2 adımlı örnekleri.*

![DMD ve ADD tek ve çok adımlı örnekler](gorsel/k1-sek-04.png)

*Şekil 4. Tek adımlı yöntemler. Üst sıra: DMD, DMD + regresyon, 5 sahte güncelleme, 5 + GAN. Alt sıra: ADD 1 adım, ADD 4 adım, yalnız çekişmeli, yalnız skor damıtma. Yalnız skor damıtma tek bir moda çöker (ADD Tablo 1d ile aynı yönde).*

![Yönlendirme ölçeğine göre örneklerin ortalama yarıçapı](gorsel/k1-sek-05.png)

*Şekil 5. Yönlendirme damıtması: öğretmenin (2 çağrı/adım) ve öğrencinin (1 çağrı/adım) ortalama yarıçapı *w*'ye karşı. İki eğri neredeyse üst üste.*

#### Yorum

- **Hedef doğru kurulursa PD çalışır.** Elle örnekteki *x̃* = 1,058165 kodda aynen çıkar; PD turlarında SW1 0,0200'den 0,0227'ye yavaş yükselir, öğretmenin damıtmasız 1 adımı 1,2431'dir.
- **Haritayı korumak çeşitliliği korur.** PD'de tüm turlarda 8 mod ve mod TV ≈ 0,011. Dağılım eşleyenlerde (DMD) mod TV 4 kat büyük (0,0477); regresyon (0,0223), 5 kat sahte güncelleme (0,0109) ve GAN (0,0097) onu küçültür.
- **Yönlendirme damıtması iki çağrıyı bire indirir** ve *w* etkisini (doğruluk 0,69 → 0,93 → 0,99) taklit eder; bedel: *w* yalnız eğitildiği aralıkta güvenilir.
- **ADD toy'u zayıf.** İki kayıp birlikte tek kayıptan iyi, ama 1 adımda PD ve DMD2 benzerinden çok geride. Sonuç yöntemin sıralaması değil, bu küçük kurulumun sonucudur.
- **Sınırlar.** Tek tohum; 2B veri; ölçüt SW1 gerçek kaliteyi (algı) ölçmez; DMD2, SDXL Turbo ve FLUX.1 [schnell] ifadeleri kaynak notunda olmadığı için kodla ya da makale sayfasıyla doğrulanmadı.

### Sık yapılan hatalar

**Hata 1: Damıtmada ε-tahminini ve ε-kaybını sürdürmek.** Belirti: tur ilerledikçe (özellikle 2 ve 1 adımda) örnekler bozulur, kayıp düşük görünür. Neden: *x̂* = (*z*ₜ − *σ*ₜ*ε̂*)/*α*ₜ *α*ₜ → 0'da patlar; *ε*-kaybının *x*-uzayı ağırlığı *α*ₜ²/*σ*ₜ² tam *t* = 1'de sıfırdır (PD (9)). Tek adımlı öğrencinin tek girdisi *t* = 1'dir. Düzeltme: *x*- ya da *v*-tahmini ve "SNR+1" ağırlığı (‖*v* − *v̂*‖²) kullan; kodda tüm ağlar *v* öğrenir.

**Hata 2: Öğrenci hedefini veri x ile karıştırmak.** Belirti: damıtma "çalışır" ama adım sayısı düşünce sonuç öğretmenin *N* adımlı DDIM'inden fazla iyileşmez, örnekler bulanık. Neden: hedef *x̃* iki öğretmen adımının sonucundan çözülür (PD (43)); *x* kullanılırsa bu normal difüzyon eğitimidir. Düzeltme: hedefi hesapla; tek denetim: tek DDIM adımı `z_t ↦ z̃_(t′′)` öğretmenin iki adımıyla eşit olmalı (kod 1. bölüm: fark 10⁻¹⁶).

**Hata 3: Stokastik örnekleyiciyi damıtmak.** Belirti: öğrenci öğretmenin DDPM zincirinden belirgin biçimde daha kötü ve her turda daha da kötüleşir. Neden: iki DDPM adımının bileşkesi Gauss değildir; tek DDPM adımı Gauss ailesindedir (PD Ek G). Eşleştirme tam yapılamaz. Düzeltme: öğretmeni deterministik DDIM (*η* = 0) ile çalıştır.

**Hata 4: DMD'de sahte skoru bayat bırakmak.** Belirti: üretici çıktısı kayar, sahte skor ağı eski dağılımı izlemeye devam eder; `s_(fake)` yanlıştır, gradyan yanlış yöne gider; eğitim dalgalanır. Neden: (7) yalnız `μ_(fake)` güncel `p_(fake)`'in denoiser'ı ise geçerlidir. Düzeltme: sahte skoru üreticiden daha sık güncelle (DMD2'nin iki zaman ölçekli güncellemesi). Kod 5. bölümde 5'e 1 oranı SW1'i yaklaşık yarıya indirir.

**Hata 5: DMD'yi "daha iyi çeşitlilik" sanmak.** Belirti: tek adımlı örnekler öğretmenden daha keskin ve temiz görünür; çeşitlilik ölçülmez. Neden: ters KL (`p_(fake)` altında beklenti) mod arayan bir amaçtır; skor yoğunluğun ölçeğine kördür, modların ağırlığı düzeltilmez (DMD §3.3). Düzeltme: yalnız görüntüye değil mod ağırlığına da bak (kodda "mod TV" ve "mod sayısı"); regresyon ya da GAN kaybı ekle; FID'in yanında kapsama (recall) ölçütü kullan (Ders 6.1).

**Hata 6: ADD'de tek kayba güvenmek ya da öğrenciyi rastgele başlatmak.** Belirti: yalnız skor damıtmayla örnekler tek moda çöker; yalnız çekişmeli kayıpla kararsız ve düşük kalite; rastgele ilk değerle ikisi de başarısız. Neden: ayırıcı yönlendirme olmadan kararsızdır; skor damıtma tek başına dağılımı kaplayacak baskıyı vermez; önceden eğitilmiş ağ iyi bir başlangıç noktasıdır (ADD Tablo 1c-1d: rastgele ilk değer FID 293,6; yalnız damıtma 315,6; ikisi birlikte 20,6). Düzeltme: iki kaybı birlikte kullan, öğrenciyi öğretmenden başlat.

**Hata 7: Yönlendirme ölçeğini damıtmada karıştırmak.** Belirti: öğrenci beklenen kuvvette yönlendirilmiş görünmez ya da aşırı doygun olur. Neden: bu derste `ε̃ = (1 + w)ε_c − wε_u` (*w* = 0 yönlendirmesiz); Diffusers'ın `guidance_scale`'i 1 + *w*'dir. Eğitim ve çıkarımda farklı kural kullanılırsa sapma olur. Düzeltme: kuralı bir kez seç ve öğrencinin *w* girdisine aynısını ver; öğrenci [0, *w*ₘₐₓ] dışında güvenilmez.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Kosinüs takviminde *N* = 4 adımlı öğrenci, *t* = 0,5 için hedef *x̃*'in paydası `α_(t′′) − (σ_(t′′)/σ_t)α_t` kaçtır? (*t*′′ = 0,25)

a) 0,382683

b) 0,541196

c) 0,707107

d) 0,923880

**Soru 2.** İlerlemeli damıtma neden öğretmenin DDPM (stokastik) örnekleyicisini değil DDIM'ini (*η* = 0) damıtır?

a) DDPM adımında ağ çıktısı *ε*-tahminidir; *x*-tahmini değildir

b) DDIM daha az bellek kullanır

c) İki DDPM adımının bileşkesi Gauss değildir; tek DDPM adımı Gauss ailesindedir, tam eşleşme olamaz

d) DDPM öğretmenin ağırlıklarına gradyan akıtmayı gerektirir

**Soru 3.** *t* = 1 (*α* = 0, *σ* = 1) noktasında *x*-uzayında kayıp ağırlığı *ε*-kaybı ve *v*-kaybı için sırasıyla nedir?

a) 0 ve 1

b) 1 ve 0

c) 1 ve 1

d) 0 ve 0

**Soru 4.** DMD'de *x*ₜ noktasında gerçek skor *s*ᵣₑₐₗ = +1,5 ve sahte skor `s_(fake) = −0,5` (1B, *w*ₜ = 1, *α*ₜ > 0). Üretici çıktısı *x* gradyan inişiyle hangi yöne kayar?

a) Azalır: `s_(fake)` negatif

b) Değişmez: skorlar birbirini götürür

c) Azalır: *s*ᵣₑₐₗ pozitif olduğu için *p*ᵣₑₐₗ'den uzaklaşır

d) Artar: `w_t α_t (s_(fake) − s_(real)) = −2α_t` gradyanın işareti, iniş ters yöne gider

**Soru 5.** ADD Tablo 1c ve 1d'ye göre (COCO FID5k) hangi ifade doğrudur?

a) Rastgele ilk değerli öğrenci en iyi FID'i verir; ön eğitim gerekmez

b) Yalnız skor damıtma yalnız çekişmeli kayıptan daha iyidir (FID 315,6 ve 20,8)

c) Rastgele ilk değer (293,6) ve yalnız skor damıtma (315,6) çöker; çekişmeli kayıp tek başına 20,8, ikisi birlikte 20,6 verir

d) İkisi birlikte 20,6 verir ama yalnız çekişmeli kayıp 315,6 verir

### Kendin yap

1. **Hedefin ayrıklaştırma yanlılığı.** Veri 𝒩(0, 1) olsun (*μ* = 0, *s* = 1). Çözümlü öğretmenle *N* = 1 öğrencinin hedefini *z*₁ = 1 için bul (*t* = 1, *t*′ = 0,5, *t*′′ = 0). Gerçek olasılık akışı haritası *z*₁ ↦ *z*₀ ne verir? İki sonucu karşılaştır. **Cevap:**  Bu veri için *z*ₜ = *αx* + *σε* her *t*'de 𝒩(0, 1)'dir (*α*² + *σ*² = 1); ODE akışı kimlik haritasıdır: *z*₀ = *z*₁ = 1. Öğretmen: *x̂*(*z*, *t*) = (*α*/(*α*² + *σ*²))*z* = *αz*. Adım 1: *t* = 1: *x̂* = 0; `z_(0,5) = 0,707107·0 + 0,707107·1 = 0,707107`. Adım 2: *t*′ = 0,5: *x̂* = 0,707107·0,707107 = 0,5; *t*′′ = 0: *α* = 1, *σ* = 0: *z*₀ = 1·0,5 + 0 = 0,5. *N* = 1 için *x̃* = *z*₀ = 0,5, *ṽ* = −0,5. Gerçek harita 1'dir. Fark 0,5: iki DDIM adımı bu hedefte büyük bir ayrıklaştırma yanlılığı taşır (64 adımlı DDIM 0,980906 verir). Ders: öğrenci öğretmenin *ayrık* haritasını öğrenir; tur başındaki öğretmen ne kadar iyi ise o kadar iyi. Bu yüzden PD 1024-8192 adımlı öğretmenle başlar (PD §5).
2. **DMD gradyanı kâğıtta.** *p**real* = 𝒩(3, 2²), `G_θ (z) = θ + z`, *θ* = 1. `∂_θ D_KL (p_(fake)‖p_(real))`'yi (a) KL'nin kapalı biçiminden, (b) Eşitlik (2) ile hesapla. **Cevap:**  (a) *p**fake* = 𝒩(θ, 1). `D_KL = ln(2/1) + (1 + (θ − 3)^2)/2·4 − 1/2`. `∂_θ = (θ − 3)/4 = −0,5`. (b) *s*ᵣₑₐₗ(*x*) = −(*x* − 3)/4, `s_(fake) (x) = −(x − θ)/1`. *x* ∼ 𝒩(1, 1): 𝔼[*s**real*] = −(1 − 3)/4 = 0,5, 𝔼[*s**fake*] = −(1 − 1) = 0. *dG*/*dθ* = 1: −(0,5 − 0) = −0,5. İki sonuç eşit. Gradyan negatif: *θ* artar ve *p*ᵣₑₐₗ'in ortalamasına doğru gider.
3. **Çağrı sayısı ve bedel.** Bir metinden görüntü modeli 50 adım DDIM ve CFG ile çalışıyor. (a) Kaç ağ çağrısı? (b) Yalnız yönlendirme damıtması uygulanırsa? (c) Üstüne ilerlemeli damıtmayla 4 adıma inilirse? (d) Hangi esneklik kaybolur? **Cevap:**  (a) 50×2 = 100. (b) 50×1 = 50: öğrenci *w*'yi girdi alır (kod 6. bölüm: öğretmen 64, öğrenci 32 çağrı). (c) 4×1 = 4: 25 kat hız. (d) *w* yalnız eğitimde görülen aralıkta (kodda [0, 4]) güvenilir; negatif istem (koşulsuz yerine başka bir koşul) ek çağrı ya da yeni damıtma ister; adım sayısını artırarak kalite kazanma sınırlıdır (PD: 4-8 adımın altında iyi, 1 adımda düşüş).

**Medium yazısı fikri.** Başlık: "Diffusion modelini kaç adıma kadar sıkıştırabilirsin? İlerlemeli damıtmadan DMD'ye". Üç şekil: (1) Şekil 1 gibi iki öğretmen adımı bir öğrenci adımı; (2) *N*'ye göre dağılım uzaklığı (öğretmen DDIM ile ilerlemeli öğrenci); (3) tek adımlı örneklerin yöntem karşılaştırması ve mod sayısı.

## Konu 2: Tutarlılık modelleri ve tek adımlı üretim

### Önce hatırla

Ön koşul: Ders 6.3 ve Ders 6.3. Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 ([Ders 6.3](0011-sde-bakisi-olasilik-akisi-ode.html)): olasılık akışı ODE'si neyi korur? EDM'nin *f* = 0, *g*(*t*) = √(2*t*) seçiminde hangi biçime iner?

**Soru 2.** Soru 2 ([Ders 6.3](0013-edm-yuksek-mertebe-cozuculer.html)): EDM'de `D_θ (x; σ)` skorla nasıl ilişkilidir? *c*ₛₖᵢₚ ve *c*ₒᵤₜ neyi sağlar?

**Soru 3.** Soru 3 ([Konu 1](0022-difuzyon-damitma.html)): ilerlemeli damıtma haritayı korur, DMD korumaz. Hangisi tek adımda gürültüden veriye gider ve öğretmen gerektirir?

### Neden gerekli

Difüzyon örneklemesi bir ODE'yi sayısal çözmektir (Ders 6.3). Doğru çözüm için 20-80 ağ çağrısı (NFE) gerekir. Euler ile 1 adım yörüngeyi bütünüyle bozar. Konu 1'deki ilerlemeli damıtma adım sayısını turlarla yarılar. Tutarlılık modelleri başka bir soru sorar: **yörüngenin üzerindeki her noktadan, yörüngenin veri ucunu doğrudan tahmin eden bir fonksiyon öğrenilebilir mi?** Öğrenilebilirse örnekleme tek çağrıdır: `x̂_ε = f_θ (x_T, T)`.

Bu fikrin üç sonucu var:

- **Tek adım, ama adım ekleyerek kalite.** Tek çağrı hızlıdır. Kalite yetmezse "gürültü ekle, tekrar tahmin et" döngüsüyle çağrı sayısı artırılır (çok adımlı örnekleme).
- **Öğretmen şart değil.** Kayıp yalnız komşu iki noktanın çıktılarını eşler. Komşu noktayı öğretmenin ODE adımı da (CD) gerçek veriden gelen gürültüyle de (CT) üretebilir.
- **Büyük modellere taşınır.** Gizil uzayda tutarlılık (LCM), Stable Diffusion'ı 2-4 adıma indirir; LCM-LoRA aynı kazancı küçük bir ek ağırlık kümesiyle sağlar. Sürekli zamanlı sürümler (sCM) ve MeanFlow ayrıklaştırma hatasını ortadan kaldırmayı hedefler.

Bu ders yöntemleri aynı 2B deneyde (8 Gauss halkası, Konu 1 ile aynı veri ve ölçüt) yan yana koşar. Öğretmen çözümlüdür; böylece öğretmen hatası ile yöntem hatası karışmaz.

### Sezgi

Bir ODE yörüngesi bir eğridir. Eğrinin her noktası, aynı veri noktasına varan aynı yolun üzerindedir. Tutarlılık fonksiyonu eğrinin hangi noktasında durursan dur "bu yol nereye varır?" sorusunu cevaplar. Cevap eğri boyunca değişmez. Bu özelliğe **öz-tutarlılık** denir.

![Üç PF-ODE yörüngesi; tutarlılık fonksiyonu yörünge üzerindeki her noktayı aynı veri ucuna götürür](gorsel/k2-sek-01.png)

*Şekil 1. Üç PF-ODE yörüngesi. Tutarlılık fonksiyonu *f*, yörünge üzerinde seçilen her (*x*ₜ, *t*) çiftini yörüngenin veri ucundaki `x_ε` noktasına götürür. *t* = *ε*'da *f* kimlik haritasıdır (sınır koşulu).*

**Eğitim fikri.** Gerçek *f* bilinmez. Ama aynı yörüngedeki iki komşu nokta bilinirse, ağın o iki noktadaki çıktılarının eşit olması istenir. Sınır koşulu *f*(*x*, *ε*) = *x* bu eşitlik zincirini bir uca bağlar. Zincir uçtan uca gerçek *f*'yi kurar. Komşu noktayı üretmenin iki yolu vardır:

- **CD.** Gürültülü örnek `x_(t_(n+1))` alınır. Öğretmenin ODE'sinde bir Euler adımı komşuyu `x̂_(t_n)` verir.
- **CT.** Aynı gürültü *z* iki ölçekle uygulanır: *x* + *t*ₙ₊₁*z* ve *x* + *t*ₙ*z*. Öğretmen yok.

![CD ve CT komşu nokta çiftleri; çevrim içi ağ, hedef ağ ve EMA](gorsel/k2-sek-02.png)

*Şekil 2. CD ve CT eğitim çifti. İkisi de çevrim içi ağın *t*ₙ₊₁'deki çıktısını hedef ağın *t*ₙ'deki çıktısına yaklaştırır. CD komşuyu öğretmenin Euler adımıyla, CT aynı *z* ile *x* + *t*ₙ*z* olarak kurar.*

**Neden hedef ağ ve EMA?** Kayıp iki yanı da *θ*'ya bağlı bir eşitleme olsa, ağ iki çıktıyı birbirine yaklaştırmanın kestirme yolunu bulabilir. Hedef tarafı yavaş hareket eden bir ortalamaya kilitlemek bu kestirme yolu kapatır. Sınır koşulu ise tek sabit çözümü (*f* ≡sabit) eler.

### Matematik: adım adım

**Gösterim ve kaynaklar.** CM = Song ve ark., Consistency Models (2303.01469). LCM = Luo ve ark., Latent Consistency Models (2310.04378). Denklem numaraları bu makalelerdendir. *Not:* ders kaynak notu parametrelemeyi CM (7) diye yazar; metinde parametreleme (5), (7) ise CD kaybıdır. Bu derste metindeki numara kullanılır.

**Zaman kuralları.** Dört kural karşılaşır; her kaynakla eşleme yazılır:

- **CM ve EDM (σ-zaman).** *x*ₜ = *x* + *t* *z*, *z* ∼ 𝒩(0, *I*); *t* doğrudan gürültü standart sapmasıdır. *t* = *ε* veri ucu, *t* = *T* gürültü ucu. CM ve CD, CT bölümleri bu kuralı kullanır (*T* = 80, *ε* = 0,002 görüntüde; kodda *T* = 8).
- **LCM (varyans korumalı).** *z*ₜ = *α*ₜ*x* + *σ*ₜ*ε*; *t* = *T* gürültü (Konu 1'deki PD ve DMD ile aynı).
- **TrigFlow (sCM).** `x_t = cos t x_0 + sin t σ_d z`; *t* = 0 veri, *t* = *π*/2 gürültü.
- **MeanFlow.** *z*ₜ = (1 − *t*)*x* + *tε*; *t* = 0 veri, *t* = 1 gürültü. SD3'ün (Ders 6.5) kuralıdır; Ders 6.4'teki Rectified Flow'un tersidir. MeanFlow bölümünde yalnız bu kural geçerlidir.

#### 1. PF-ODE ve tutarlılık fonksiyonu (CM §2, §3)

CM (1): *dx*ₜ = *μ*(*x*ₜ, *t*)*dt* + *σ*(*t*)*dw*ₜ. PF-ODE (2): *dx*ₜ = [*μ* − (1/2)*σ*²∇ln *p*ₜ]*dt*.

![Türetme kartı: 1. PF-ODE ve tutarlılık fonksiyonu (CM §2, §3)](gorsel/k2-tur-01.png)

*Türetme kartı: PF-ODE ve tutarlılık fonksiyonu (CM §2, §3) (adımlar numaralı).*

#### 2. Parametreleme ve sınır koşulu (CM (4), (5), Ek C)

Serbest bir ağ `F_θ (x, t)` için iki yol vardır. CM (4): `f_θ = x` (*t* = *ε*), `F_θ` (*t* > *ε*). CM (5): `f_θ (x, t) = c_(skip) (t) x + c_out (t) F_θ (x, t)`, *c*ₛₖᵢₚ(*ε*) = 1, *c*ₒᵤₜ(*ε*) = 0. (5) *t* = *ε*'da türevlenebilir kalır; sürekli zamanlı eğitim için şarttır (§3).

![Türetme kartı: 2. Parametreleme ve sınır koşulu (CM (4), (5), Ek C)](gorsel/k2-tur-02.png)

*Türetme kartı: Parametreleme ve sınır koşulu (CM (4), (5), Ek C) (adımlar numaralı).*

#### 3. Çok adımlı örnekleme (CM Algoritma 1)

![Türetme kartı: 3. Çok adımlı örnekleme (CM Algoritma 1)](gorsel/k2-tur-03.png)

*Türetme kartı: Çok adımlı örnekleme (CM Algoritma 1) (adımlar numaralı).*

#### 4. Tutarlılık damıtması (CM §4: (6), (7), (8), Algoritma 2, Teorem 1)

Zaman [*ε*, *T*] aralığı \(t\_1=\epsilon

![Türetme kartı: ](gorsel/k2-tur-04.png)

*Türetme kartı:  (adımlar numaralı).*

#### 5. Tutarlılık eğitimi: öğretmensiz (CM §5: Lemma 1, Teorem 2, Algoritma 3)

![Türetme kartı: 5. Tutarlılık eğitimi: öğretmensiz (CM §5: Lemma 1, Teorem 2, Algoritma 3)](gorsel/k2-tur-05.png)

*Türetme kartı: Tutarlılık eğitimi: öğretmensiz (CM §5: Lemma 1, Teorem 2, Algoritma 3) (adımlar numaralı).*

#### 6. Uzaklık fonksiyonu *d*

![Türetme kartı: 6. Uzaklık fonksiyonu d](gorsel/k2-tur-06.png)

*Türetme kartı: Uzaklık fonksiyonu d (adımlar numaralı).*

#### 7. Sürekli zaman: CD sınırı, sCM ve TrigFlow

CM Ek B.1: *N* → ∞ ve *θ*⁻ = stopgrad(*θ*) için CD gradyanı bir "sözde amaca" yakınsar (Teorem 5, (24)-(25)). Aşağıdaki türetme bu sonucun *d* = ℓ₂² durumunu ilk mertebe Taylor ile yeniden kurar.

![Türetme kartı: 7. Sürekli zaman: CD sınırı, sCM ve TrigFlow](gorsel/k2-tur-07.png)

*Türetme kartı: Sürekli zaman: CD sınırı, sCM ve TrigFlow (adımlar numaralı).*

#### 8. Gizil tutarlılık modelleri: LCM (LCM §4.1-§4.3)

![Türetme kartı: 8. Gizil tutarlılık modelleri: LCM (LCM §4.1-§4.3)](gorsel/k2-tur-08.png)

*Türetme kartı: Gizil tutarlılık modelleri: LCM (LCM §4.1-§4.3) (adımlar numaralı).*

**LCM-LoRA (Luo ve ark., 2023).** Bu makale kaynak notunda yok ve indirilmedi; bu yüzden denklem ve sayı verilmez. Fikir kısaca: tam ağırlıkları damıtmak yerine yalnız bir LoRA (Konu 4; *W*₀ + (*α*/*r*)*BA*, 2106.09685 §4.1) damıtılır. Bellek ve süre maliyeti küçülür. Elde edilen LoRA ağırlıkları, aynı tabanın başka ince ayarlı sürümlerine (stil LoRA'ları) eklenebilen bir "hızlandırma" parçasıdır. Bu birleştirmenin kalitesi bu derste ölçülmedi.

#### 9. MeanFlow: ortalama hız (Geng ve ark., 2025)

MeanFlow makalesi indirilmedi (kaynak notu: "formül derste türetilir, adla anılır"). Aşağıdaki her adım bu dersin türetmesidir ve kodla denetlenir; denklem numarası verilmez. Kural: *z*ₜ = (1 − *t*)*x* + *tε*, *t* = 1 gürültü.

![Türetme kartı: 9. MeanFlow: ortalama hız (Geng ve ark., 2025)](gorsel/k2-tur-09.png)

*Türetme kartı: MeanFlow: ortalama hız (Geng ve ark., 2025) (adımlar numaralı).*

![Yörünge, anlık hız teğeti ve ortalama hız kirişi](gorsel/k2-sek-03.png)

*Şekil 3. Mavi eğri `z_τ` yörüngesidir. Kiriş (*z*ₜ'den *z*ᵣ'ye) ortalama hızı *u* verir; teğet anlık hızı *v* verir. *z*ᵣ = *z*ₜ − (*t* − *r*)*u* kesindir. Teğetle yapılan Euler adımı eğri yörüngede sapar.*

#### 10. Yöntemlerin karşılaştırması

![Tablo](gorsel/k2-tab-01.png)

**Makale sayıları (FID, düşük iyi).** CM Tablo 1 (CIFAR-10), 1 / 2 adım: PD 8,34 / 5,58; CD 3,55 / 2,93. CM Tablo 2 (ImageNet 64×64), 1 / 2 adım: PD 15,39 / 8,95; CD 6,20 / 4,70; CT 13,0 / 11,1. Konu 1'de DMD Tablo 1'den aynı ImageNet 64 ölçütünde DMD 1 adım 2,62 verilmişti. Ölçekler farklı eğitim bütçeleriyle elde edilir; satırlar adil karşılaştırma değildir.

### Elle örnek

Her ara sayı kodun 1. ve 7a bölümünde yazdırılır (çıktı 1 ve çıktı 7a). Veri 1B Gauss: *x* ∼ 𝒩(1;  0,5²), yani *μ* = 1, *s* = 0,5. Öğretmen çözümlü: *D*(*x*ₜ, *t*) = *μ* + (*s*²/(*s*² + *t*²))(*x*ₜ − *μ*). Bu örnekte `σ_d = 0,5`, *ε* = 0,002. Bir CD örneği: *x* = 1,3, *z* = 0,8, *t*ₙ₊₁ = 1, *t*ₙ = 0,5.

![Türetme kartı: ](gorsel/k2-tur-10.png)

*Türetme kartı:  (adımlar numaralı).*

**MeanFlow, 1B.** Veri 𝒩(1; 0,5²), akış *z*ₜ = (1 − *t*)*x* + *tε*, *z*₁ = 0,9 (gürültü ucundaki nokta).

![Türetme kartı: ](gorsel/k2-tur-11.png)

*Türetme kartı:  (adımlar numaralı).*

### Kod

Dosya: `asama-6/kod/0023_tutarlilik_modelleri.py`. Yalnız CPU, tohum sabit; tek çalıştırma 386 saniye sürdü (bu makinede başka işler çalışırken). GPU gerekmediği için `gpu_calistir.py` kullanılmadı. Konu 1'in betiği içe aktarıldığında bütün eğitimi yeniden koşar (`main` koruması yok); bu yüzden veri, ölçüt ve çözümlü öğretmen aynı tanım ve tohumla bu dosyada yeniden yazıldı (aynı 20 000 noktalık değerlendirme kümesi, aynı 128 yön).

```
asama-5/.venv-gpu/Scripts/python.exe -X utf8 asama-6/kod/0023_tutarlilik_modelleri.py > asama-6/kod/cikti/0023_cikti.txt
```

**Ortam.** Veri: yarıçapı 2 olan halka üzerinde 8 Gauss, bileşen std 0,15. Zaman *T* = 8, *ε* = 0,002, *ρ* = 7, `σ_d = 1,5`. Öğretmen: çözümlü Gauss karışımı sonsal ortalaması (`D_ogretmen`); yani CD'de öğretmen hatası yalnız Euler adımıdır. Tutarlılık ağı: 3 gizli katmanlı, 128 genişlikli MLP (35 074 parametre). Ölçütler Konu 1 ile aynıdır:

- `SW1`: dilimli Wasserstein-1 (128 yön). Taban: ikinci bağımsız veri örneği 0,0157.
- `kaliteli`: en yakın mod merkezine uzaklığı ≤ 3 SD olan örneklerin oranı (veride 0,9879).
- `mod TV` ve `mod sayısı`: mod dengesi ve %2'den fazla örnek alan mod sayısı.

**Bölümler.**

1. Elle örnek: çarpanlar, CD ve CT çifti, Lemma 1 (Monte Carlo), *N*(*k*) takvimi.
2. Sınır koşulu: modifiye ve EDM *c*ₛₖᵢₚ; rastgele ağda *f*(*x*, *ε*) = *x*.
3. Damıtmasız PF-ODE: Heun ve Euler (taban).
4. TrigFlow ve `jvp`: tam *f*\*'nin toplam türevi (float64).
5. CD (ℓ₂, Pseudo-Huber), CT (takvimli ℓ₂, Pseudo-Huber, *N* = 150 sabit), öz-tutarlılık yayılımı. CD 6000, CT 9000 adım (CT daha yavaş yakınsar).
6. LCM adım atlama: *N* = 100, *k* = 1, 5, 20, 2500 adım.
7. MeanFlow özdeşliği (float64, çözümlü) ve 2B eğitimi (5000 adım).
8. Özet tablo ve şekiller.

#### Zaman ayarları, çarpanlar, çözümlü öğretmen

```
TMAX, EPS, RHO, SIGD = 8.0, 0.002, 7.0, 1.5   # T, epsilon, rho (Karras), sigma_data (halka std ~ 1,42)


def karras(N):
    """t_i = (eps^(1/rho) + (i-1)/(N-1) (T^(1/rho) - eps^(1/rho)))^rho, i = 1..N (makale §4)."""
    i = torch.arange(N, dtype=torch.float32)
    return (EPS ** (1 / RHO) + i / (N - 1) * (TMAX ** (1 / RHO) - EPS ** (1 / RHO))) ** RHO


def c_skip(t, eps=EPS):
    return SIGD ** 2 / ((t - eps) ** 2 + SIGD ** 2)


def c_out(t, eps=EPS):
    return SIGD * (t - eps) / torch.sqrt(SIGD ** 2 + t ** 2)


def c_skip_edm(t):
    return SIGD ** 2 / (t ** 2 + SIGD ** 2)
```

```
def D_ogretmen(x, t):
    """Çözümlü E[x_0 | x_t] (x_t = x_0 + t z, Karras gösterimi): Gauss karışımı sonsal ortalaması."""
    t = t.reshape(-1, 1) if t.dim() else t
    v = SD ** 2 + t ** 2
    d2 = ((x[:, None, :] - MERKEZ[None]) ** 2).sum(-1)
    tt = t.reshape(-1, 1) if t.dim() else t
    r = torch.softmax(-0.5 * d2 / (v if v.dim() == 0 else v.reshape(-1, 1)), dim=1)
    vv = v if v.dim() == 0 else v.reshape(-1, 1, 1)
    m = MERKEZ[None] + (SD ** 2 / vv) * (x[:, None, :] - MERKEZ[None])
    return (r[..., None] * m).sum(1)


def pf_hiz(x, t):
    """Deneysel PF-ODE (3): dx/dt = -t s(x, t) = (x - D(x, t)) / t."""
    t = t.expand(x.shape[0]) if t.dim() == 0 else t
    return (x - D_ogretmen(x, t)) / t[:, None]
```

#### Elle örnek ve sınır koşulu (bölüm 1-2)

```
c_skip(1) = 0.200641  c_out(1) = 0.446319  c_skip(0,5) = 0.502004  c_out(0,5) = 0.352139
c_skip(eps) = 1.000000  c_out(eps) = 0.000000
varsayımsal F = 0.4: f(2,1; t=1) = c_skip*2,1 + c_out*F = 0.599875
x_(t_n+1) = x + t_(n+1) z = 2.100000
öğretmen D(x_(n+1), t_(n+1)) = 1.220000   skor s = (D - x)/t^2 = -0.880000
Euler (6): x^_tn = x_(n+1) + (t_n - t_(n+1)) (x_(n+1) - D)/t_(n+1) = 1.660000
aynı yörüngenin t_n noktası (tam) = 1.695701   Euler hatası = -0.035701
f*(x_(n+1), t_(n+1)) = 1.491939   f*(x^_tn, t_n) = 1.466694   f*(tam nokta, t_n) = 1.491939
CD kaybı (L2, F = tam f*): ||f*(x_(n+1)) - f*(x^_tn)||^2 = 6.373e-04
CT çifti: x_(t_n+1) = 2.100000  x_(t_n) = x + t_n z = 1.700000  f*(x_(t_n)) = 1.494979
Lemma 1: skor(2,1; t=1) = -0.880000   -(x_t - E[x|x_t])/t^2 = -0.880000
Lemma 1, Monte Carlo (17618 örnek, |x_t - 2,1| < 0,01): E[-(x_t - x)/t^2 | x_t] = -0.8789
N(k) takvimi (s0 = 2, s1 = 150, K = 1000): k = 0: N = 2, k = 250: N = 76, k = 500: N = 107, k = 1000: N = 151
mu(k) (mu0 = 0,9): k = 0: 0.900000, k = 250: 0.997231, k = 500: 0.998033, k = 1000: 0.998605
```

```
t           :     0.0020     0.0100     0.1000     1.0000     8.0000
c_skip (mod):   1.000000   0.999972   0.995750   0.693160   0.033979
c_out  (mod):   0.000000   0.008000   0.097783   0.830386   1.473940
c_skip (EDM):   0.999998   0.999956   0.995575   0.692308   0.033962
EDM c_skip(eps) = 0.999998212 (1 değil: sınır koşulu bozulur); modifiye c_skip(eps) = 1.000000000
f_theta(x, eps) - x: en büyük mutlak fark = 0.0e+00 (rastgele ağırlıklı ağ, 5 nokta)
parametre sayısı: 35074
```

**Çıktıyı oku.** *c*ₛₖᵢₚ ve *c*ₒᵤₜ elle hesapla birebir aynı (0,200641, 0,446319, 0,502004, 0,352139). Euler 1,660000, gerçek yörünge 1,695701. *f*\* gerçek noktada 1,491939 (başlangıç noktasıyla aynı), Euler noktasında 1,466694; fark kaybı 6,373·10⁻⁴ yapar. CT çifti 1,7 ve *f*\* = 1,494979. Lemma 1: tam −0,880000, Monte Carlo −0,8789 (17 618 örnekle; standart hata ≈ 0,003). *N*(*k*): 2, 76, 107, 151. EDM *c*ₛₖᵢₚ(*ε*) = 0,999998212 ≠ 1; modifiyesi 1,000000000. Rastgele ağırlıklı ağ için `max |f_θ (x, ε) − x| = 0`: sınır koşulu ağırlıklardan bağımsız.

#### Damıtmasız taban (bölüm 3)

```
veri (ikinci örnek, taban)               SW1 = 0.0157  kaliteli = 0.9879  mod TV = 0.0102  mod sayısı = 8
Heun, N = 80 (158 NFE)                   SW1 = 0.0174  kaliteli = 0.9883  mod TV = 0.0099  mod sayısı = 8
Heun, N = 40 (78 NFE)                    SW1 = 0.0172  kaliteli = 0.9872  mod TV = 0.0099  mod sayısı = 8
Euler, 1 adım (1 NFE)                    SW1 = 1.0785  kaliteli = 0.0000  mod TV = 0.0099  mod sayısı = 8
Euler, 2 adım (2 NFE)                    SW1 = 0.2223  kaliteli = 0.5106  mod TV = 0.0099  mod sayısı = 8
Euler, 4 adım (4 NFE)                    SW1 = 0.1484  kaliteli = 0.6882  mod TV = 0.0099  mod sayısı = 8
Euler, 8 adım (8 NFE)                    SW1 = 0.0753  kaliteli = 0.8962  mod TV = 0.0099  mod sayısı = 8
Euler, 17 adım (17 NFE)                  SW1 = 0.0397  kaliteli = 0.9542  mod TV = 0.0099  mod sayısı = 8
Euler, 39 adım (39 NFE)                  SW1 = 0.0252  kaliteli = 0.9779  mod TV = 0.0099  mod sayısı = 8
```

Heun 78 çağrıda SW1 = 0,0172 (veri tabanı 0,0157). Euler 1 çağrıda 1,0785: hiçbir örnek bir moda yakın değil (`kaliteli` = 0). 2 çağrıda 0,2223; 4 çağrıda 0,1484; 8 çağrıda 0,0753; 39 çağrıda 0,0252. Çözümlü skorla bile birinci mertebe çözücü az adımda yörüngeyi bozar. Aşağıdaki tüm yöntemler bu tabanla karşılaştırılır.

#### Tutarlılık modeli, CD ve CT

```
def ozellik(t, kuvvet=5):
    c = 0.25 * torch.log(t)
    fr = (2.0 ** torch.arange(kuvvet)) * math.pi
    return torch.cat([c[:, None], torch.sin(c[:, None] * fr), torch.cos(c[:, None] * fr)], 1)


class CM(nn.Module):
    """f_theta(x, t) = c_skip(t) x + c_out(t) F_theta(c_in x, t)   (makale (5), Ek C)."""

    def __init__(self, h=128, L=3):
        super().__init__()
        kat, g = [], 2 + 11
        for _ in range(L):
            kat += [nn.Linear(g, h), nn.SiLU()]
            g = h
        kat += [nn.Linear(h, 2)]
        self.F = nn.Sequential(*kat)

    def forward(self, x, t):
        t = t.expand(x.shape[0]) if t.dim() == 0 else t
        cin = 1.0 / torch.sqrt(t ** 2 + SIGD ** 2)
        Fv = self.F(torch.cat([x * cin[:, None], ozellik(t)], 1))
        return c_skip(t)[:, None] * x + c_out(t)[:, None] * Fv
```

```
def mesafe(a, b, tur):
    """d(x, y): 'l2' = ||x - y||^2; 'ph' = Pseudo-Huber sqrt(||x - y||^2 + c^2) - c (c = 0,03)."""
    q = ((a - b) ** 2).sum(1)
    if tur == "l2":
        return q
    c = 0.03
    return torch.sqrt(q + c * c) - c


def N_of_k(k, Kt, s0=2, s1=150):
    return math.ceil(math.sqrt(k / Kt * ((s1 + 1) ** 2 - s0 ** 2) + s0 ** 2) - 1) + 1


def mu_of_k(k, Kt, mu0=0.9, s0=2):
    return math.exp(s0 * math.log(mu0) / N_of_k(k, Kt))


@torch.no_grad()
def cm_ornekle(f, z, taus, g):
    """Algoritma 1: x <- f(x_T, T); her tau için x <- f(x + sqrt(tau^2 - eps^2) z, tau)."""
    x = f(z * TMAX, torch.tensor(TMAX))
    for tau in taus:
        x = f(x + math.sqrt(tau ** 2 - EPS ** 2) * torch.randn(x.shape, generator=g), torch.tensor(float(tau)))
    return x


def egit(mod, adim, N=18, k_atla=1, mu=0.95, takvim=False, d="l2", lr=1e-3, tohum=0, kayit=None, bs=512):
    """mod: 'cd' (Euler öğretmenli, makale Alg. 2) ya da 'ct' (öğretmensiz, Alg. 3)."""
    torch.manual_seed(tohum)
    on = CM()
    hedef = copy.deepcopy(on)
    for p in hedef.parameters():
        p.requires_grad_(False)
    opt = torch.optim.Adam(on.parameters(), lr=lr)
    son = 0.0
    izlek = []
    for it in range(adim):
        for gp in opt.param_groups:
            gp["lr"] = lr * (1 - it / adim)
        Nk = N_of_k(it, adim) if takvim else N
        muk = mu_of_k(it, adim) if takvim else mu
        ts = karras(Nk)
        n = torch.randint(0, Nk - k_atla, (bs,))                  # 0-tabanlı: t_n = ts[n], t_{n+k} = ts[n+k]
        x, _ = veri(bs)
        z = torch.randn(bs, 2)
        t_hi, t_lo = ts[n + k_atla], ts[n]
        if mod == "cd":
            xhi = x + t_hi[:, None] * z
            with torch.no_grad():
                xhat = xhi + (t_lo - t_hi)[:, None] * pf_hiz(xhi, t_hi)          # Euler (6), k adım tek solver adımı
                tgt = hedef(xhat, t_lo)
        else:
            xhi = x + t_hi[:, None] * z
            with torch.no_grad():
                tgt = hedef(x + t_lo[:, None] * z, t_lo)
        kayip = mesafe(on(xhi, t_hi), tgt, d).mean()
        opt.zero_grad()
        kayip.backward()
        opt.step()
        with torch.no_grad():
            for pt, po in zip(hedef.parameters(), on.parameters()):
                pt.mul_(muk).add_(po, alpha=1 - muk)
        son = kayip.item()
        if kayit is not None and (it + 1) % kayit[0] == 0:
            xs = cm_ornekle(on, Z_VA, [], torch.Generator().manual_seed(1))
            izlek.append((it + 1, sw1(xs, X_VA)))
    return on, son, izlek
```

#### Sürekli zaman: TrigFlow ve jvp (bölüm 4)

```
MU4, S4, SD4 = 1.0, 0.5, 0.5       # veri N(1; 0,5^2); sigma_d = 0,5
d64 = torch.float64


def m_t(t):
    return torch.cos(t) * MU4


def V_t(t):
    return torch.cos(t) ** 2 * S4 ** 2 + torch.sin(t) ** 2 * SD4 ** 2


def v_trig(x, t):
    """Marjinal TrigFlow hızı dx/dt: standartlaşmış koordinat (x - m)/sqrt(V) sabit."""
    dm = -torch.sin(t) * MU4
    dV = 2 * torch.cos(t) * (-torch.sin(t)) * S4 ** 2 + 2 * torch.sin(t) * torch.cos(t) * SD4 ** 2
    return dm + dV / (2 * V_t(t)) * (x - m_t(t))


def f_trig(x, t):
    """Tam tutarlılık fonksiyonu: t'den 0'a (x_0 = m_0 + sqrt(V_0) c, V_0 = S4^2)."""
    return MU4 + (x - m_t(t)) * S4 / torch.sqrt(V_t(t))
```

```
t = 0.3: f*(x_t, t) = 2.144663510874   df*/dt (jvp, teğet (v, 1)) = 0.000e+00
t = 0.8: f*(x_t, t) = 2.403293290653   df*/dt (jvp, teğet (v, 1)) = 0.000e+00
t = 1.2: f*(x_t, t) = 2.737642245523   df*/dt (jvp, teğet (v, 1)) = 0.000e+00
kontrol: yanlış teğet (v + 0,1, 1) ile df*/dt = 0.100000 (sıfırdan farklı)
RK4 ile t = 1,2 -> 0: x_0 = 2.7376422455   f*(x_1,2, 1,2) = 2.7376422455   fark = 2.09e-14
TrigFlow t = 0.4: cos t x_t - sin t v = 0.700000000000  (x_0 = 0.7)
TrigFlow t = 1.0: cos t x_t - sin t v = 0.700000000000  (x_0 = 0.7)
```

Tam *f*\* için PF-ODE yönünde *df*\*/*dt* = 0: üç zaman noktasında `jvp` sıfır (0,000). Kontrol: yanlış teğet (*v* + 0,1, 1) ile 0,100000, yani test duyarlıdır. RK4 ile *t* = 1,2'den 0'a yürüten yörüngenin sonu 2,7376422455, `f*(x_(1,2), 1,2)` ile 2·10⁻¹⁴ içinde aynı (öz-tutarlılık). TrigFlow: cos *t* *x*ₜ − sin *t* *v* = 0,7 = *x*₀ iki *t* için de.

#### CD ve CT sonuçları (bölüm 5)

```
son kayıp 2.137e-04  (30 sn)
CD (L2), 1 adım                          SW1 = 0.0540  kaliteli = 0.8031  mod TV = 0.0110  mod sayısı = 8
CD (L2), 2 adım (tau_1 = 0.5)            SW1 = 0.0325  kaliteli = 0.8783  mod TV = 0.0094  mod sayısı = 8
```

```
son kayıp 2.746e-03  (26 sn)
CD (Pseudo-Huber), 1 adım                SW1 = 0.0578  kaliteli = 0.7818  mod TV = 0.0112  mod sayısı = 8
CD (Pseudo-Huber), 2 adım (tau_1 = 0.5)  SW1 = 0.0384  kaliteli = 0.8444  mod TV = 0.0132  mod sayısı = 8
```

```
son kayıp 5.841e-04  (63 sn)
CT (L2, takvimli), 1 adım                SW1 = 0.3639  kaliteli = 0.1534  mod TV = 0.0169  mod sayısı = 8
CT (L2, takvimli), 2 adım (tau_1 = 1.0)  SW1 = 0.2786  kaliteli = 0.1919  mod TV = 0.0089  mod sayısı = 8
son kayıp 7.412e-03  (39 sn)
CT (Pseudo-Huber, takvimli), 1 adım      SW1 = 0.3236  kaliteli = 0.1591  mod TV = 0.0183  mod sayısı = 8
CT (Pseudo-Huber, takvimli), 2 adım (tau_1 = 1.0) SW1 = 0.1911  kaliteli = 0.2713  mod TV = 0.0088  mod sayısı = 8
```

```
son kayıp 3.502e-04  (35 sn)
CT (L2, N = 150 sabit), 1 adım           SW1 = 0.9445  kaliteli = 0.0000  mod TV = 0.0825  mod sayısı = 8
CT (L2, N = 150 sabit), 2 adım (tau_1 = 2.0) SW1 = 0.5065  kaliteli = 0.1226  mod TV = 0.0410  mod sayısı = 8
```

```
CD (L2): yörünge boyunca f çıktısı ortalama yayılım = 0.0964   (ham x_t için 2.5160)   t = 8.000, 2.029, 0.368, 0.038, 0.006
CT (L2, takvimli): yörünge boyunca f çıktısı ortalama yayılım = 0.3199   (ham x_t için 2.5160)   t = 8.000, 2.029, 0.368, 0.038, 0.006
```

**CD.** Tek çağrıda SW1 = 0,0540 (öğretmen Euler 1 çağrı: 1,0785; 4 çağrı: 0,1484; 39 çağrı: 0,0252). `kaliteli` = 0,8031, 8 mod da korunur, mod TV 0,0110 (veri 0,0102). İki adımda (*τ*₁ = 0,5) SW1 = 0,0325. Pseudo-Huber ℓ₂'ye çok yakın (0,0578 / 0,0384); bu 2B ortamda uzaklık fonksiyonu seçimi belirleyici olmadı.

**CT.** Aynı çağrıda CT çok geride: takvimli ℓ₂ 0,3639 (2 adım 0,2786), Pseudo-Huber 0,3236 (2 adım 0,1911). Öğretmensiz yöntem aynı bütçede daha yavaş yakınsar; CM de benzer sıralamayı raporlar (ImageNet 64: CD 6,20, CT 13,0). Bu koşuda Pseudo-Huber ℓ₂'den iyi (tek tohum; fark küçük, güvenilir değil). *N* = 150 sabit olan eğitimde SW1 = 0,9445 ve `kaliteli` = 0: takvim aynı bütçede belirgin üstündür (0,3639). Bu, Şekil 3d'deki makale gözlemiyle aynı yönde; ters yönü (küçük sabit *N*) bu derste koşmadım.

**Öz-tutarlılık.** Aynı yörüngenin beş noktasında (*t* = 8,000; 2,029; 0,368; 0,038; 0,006) `f_θ` çıktısının ortalama yayılımı CD için 0,0964, CT için 0,3199; ham *x*ₜ için 2,5160. Ağ yörüngeyi neredeyse tek noktaya katlar; CD CT'den üç kat daha iyi.

#### LCM adım atlama (bölüm 6)

```
CD N = 100, k = 1, 1 adım                SW1 = 0.2022  kaliteli = 0.2000  mod TV = 0.0108  mod sayısı = 8  (13 sn)
  doğrulama SW1 (her 500 adım): 500: 0.5933, 1000: 0.3020, 1500: 0.2791, 2000: 0.2433, 2500: 0.2036
CD N = 100, k = 5, 1 adım                SW1 = 0.1107  kaliteli = 0.5203  mod TV = 0.0205  mod sayısı = 8  (13 sn)
  doğrulama SW1 (her 500 adım): 500: 0.3043, 1000: 0.2245, 1500: 0.1321, 2000: 0.1169, 2500: 0.1107
CD N = 100, k = 20, 1 adım               SW1 = 0.1986  kaliteli = 0.4306  mod TV = 0.0170  mod sayısı = 8  (17 sn)
  doğrulama SW1 (her 500 adım): 500: 0.4047, 1000: 0.2393, 1500: 0.2209, 2000: 0.2084, 2500: 0.2002
```

Aynı 2500 adım ve aynı Euler çözücü: *k* = 1 SW1 = 0,2022, *k* = 5 0,1107, *k* = 20 0,1986. *k* = 1'de komşular çok yakın; yakınsama yavaş (doğrulama SW1 500. adımda 0,5933, 2500'de 0,2036). *k* = 5 en hızlı iner. *k* = 20'de tek Euler adımı yüzde 20'lik bir aralığı atlar; öğretmen hatası tabanı yükseltir. Makale SD'de *k* = 20 (1000 adımlık çizelgede) kullanır ve DDIM çözücüsü Euler'den çok daha doğrudur; ideal *k* çözücüye ve çizelgeye bağlıdır.

#### MeanFlow (bölüm 7)

```
MU7, S7 = 1.0, 0.5


def m7(t):
    return (1 - t) * MU7


def V7(t):
    return (1 - t) ** 2 * S7 ** 2 + t ** 2


def v7(z, t):
    """Marjinal hız E[eps - x | z_t] (z_t = (1-t) x + t eps, t = 1 gürültü)."""
    return (t - (1 - t) * S7 ** 2) / V7(t) * (z - m7(t)) - MU7


def z_gec(z, t, r):
    """Tam akış: z_t -> z_r (standartlaşmış koordinat sabit)."""
    return m7(r) + (z - m7(t)) * torch.sqrt(V7(r) / V7(t))


def u7(z, r, t):
    """Tam ortalama hız: u = (z_t - z_r)/(t - r)."""
    return (z - z_gec(z, t, r)) / (t - r)
```

```
(r, t) = (0.0, 1.0): u* = -0.5500000000  integral/(t-r) = -0.5500000003  v - (t-r) jvp = -0.5500000000  özdeşlik kalanı = 0.00e+00
(r, t) = (0.2, 0.7): u* = -0.5496340571  integral/(t-r) = -0.5496340572  v - (t-r) jvp = -0.5496340571  özdeşlik kalanı = 1.11e-16
(r, t) = (0.5, 0.9): u* = -0.2403473459  integral/(t-r) = -0.2403473460  v - (t-r) jvp = -0.2403473459  özdeşlik kalanı = 1.11e-16
r = t sınırı: u(z, t, t) = v(z, t): u7 limit (r = 0,5, t = 0,5+1e-6) = -0.51999886  v = -0.52000000
tek adım z_0 = z_1 - 1 * u*(z_1, 0, 1) = 1.4500000000   tam akış z_0 = 1.4500000000
anlık hız v(z_1, 1) = -0.1000000000   akış eşleme tek Euler adımı z_0 = z_1 - v = 1.0000000000   (tam: 1.45)
```

```
def fr13(t):
    fr = (2.0 ** torch.arange(6)) * math.pi
    return torch.cat([t[:, None], torch.sin(t[:, None] * fr), torch.cos(t[:, None] * fr)], 1)


class MF(nn.Module):
    """u_theta(z, r, t): ortalama hız ağı."""

    def __init__(self, h=128, L=3):
        super().__init__()
        kat, g = [], 2 + 13 + 13
        for _ in range(L):
            kat += [nn.Linear(g, h), nn.SiLU()]
            g = h
        kat += [nn.Linear(h, 2)]
        self.f = nn.Sequential(*kat)

    def forward(self, z, r, t):
        return self.f(torch.cat([z, fr13(r), fr13(t)], 1))


baslik("7b. MeanFlow eğitimi (2B halka), hedef torch.func.jvp ile; adaptif ağırlıkla ve ağırlıksız")
MF_ADIM = int(5000 * HIZ)


def mf_egit(p_agirlik, tohum=5):
    """Kayıp: w ||u - sg(u_hedef)||^2; w = 1 / (||.||^2 + 0,01)^p (p = 0: ağırlıksız)."""
    torch.manual_seed(tohum)
    net = MF()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    for it in range(MF_ADIM):
        for gp in opt.param_groups:
            gp["lr"] = 1e-3 * (1 - it / MF_ADIM)
        bs = 1024
        x, _ = veri(bs)
        eps_ = torch.randn(bs, 2)
        a, b = torch.rand(bs), torch.rand(bs)
        t = torch.maximum(a, b)
        r = torch.minimum(a, b)
        esit = torch.rand(bs) < 0.25                  # %25 örnekte r = t (akış eşleme)
        r = torch.where(esit, t, r)
        zt = (1 - t)[:, None] * x + t[:, None] * eps_
        v = eps_ - x
        u, dudt = jvp(lambda z_, r_, t_in: net(z_, r_, t_in), (zt, r, t), (v, torch.zeros_like(r), torch.ones_like(t)))
        hedef_u = (v - (t - r)[:, None] * dudt).detach()
        d2 = ((u - hedef_u) ** 2).sum(1)
        w = 1.0 / (d2.detach() + 0.01) ** p_agirlik
        kayip = (w * d2).mean()
        opt.zero_grad()
        kayip.backward()
        opt.step()
        if it in (0, MF_ADIM // 2, MF_ADIM - 1):
            print(f"  p = {p_agirlik}: adım {it:5d}  ağırlıksız kayıp {d2.mean().item():.4f}  ağırlıklı kayıp {kayip.item():.4f}")
    return net


@torch.no_grad()
def mf_ornekle(net, z, N, ortalama=True):
    """z_1 = gürültü; N adımda t = 1 -> 0. ortalama=False: u(z, t, t) = v ile Euler (akış eşleme)."""
    ts = torch.linspace(1, 0, N + 1)
    for i in range(N):
        t, r = ts[i], ts[i + 1]
        tb, rb = t.expand(z.shape[0]), r.expand(z.shape[0])
        z = z - (t - r) * (net(z, rb, tb) if ortalama else net(z, tb, tb))
    return z
```

```
  p = 0.0: adım     0  ağırlıksız kayıp 5.9703  ağırlıklı kayıp 5.9703
  p = 0.0: adım  2500  ağırlıksız kayıp 36.4785  ağırlıklı kayıp 36.4785
  p = 0.0: adım  4999  ağırlıksız kayıp 23.6994  ağırlıklı kayıp 23.6994
[ağırlıksız 62 sn]
MeanFlow (p = 0), 1 adım                 SW1 = 0.5565  kaliteli = 0.0900  mod TV = 0.0287  mod sayısı = 8
MeanFlow (p = 0), 2 adım                 SW1 = 0.4687  kaliteli = 0.1237  mod TV = 0.0648  mod sayısı = 8
  p = 1.0: adım     0  ağırlıksız kayıp 5.9703  ağırlıklı kayıp 0.9933
  p = 1.0: adım  2500  ağırlıksız kayıp 41.3843  ağırlıklı kayıp 0.9849
  p = 1.0: adım  4999  ağırlıksız kayıp 21.7345  ağırlıklı kayıp 0.9794
[adaptif ağırlıklı 51 sn]
MeanFlow (p = 1), 1 adım (1 NFE)         SW1 = 0.0623  kaliteli = 0.8613  mod TV = 0.0204  mod sayısı = 8
MeanFlow (p = 1), 2 adım (2 NFE)         SW1 = 0.0908  kaliteli = 0.9625  mod TV = 0.0188  mod sayısı = 8
MeanFlow (p = 1), 4 adım (4 NFE)         SW1 = 0.0953  kaliteli = 0.9892  mod TV = 0.0298  mod sayısı = 8
aynı ağ, r = t (akış eşleme), 1 adım     SW1 = 0.1557  kaliteli = 0.8083  mod TV = 0.0406  mod sayısı = 8
aynı ağ, r = t (akış eşleme), 2 adım     SW1 = 0.0985  kaliteli = 0.9682  mod TV = 0.0388  mod sayısı = 8
aynı ağ, r = t (akış eşleme), 100 adım   SW1 = 0.1355  kaliteli = 0.9671  mod TV = 0.0354  mod sayısı = 8
```

**Özdeşlik.** Üç (*r*, *t*) için *v* − (*t* − *r*) jvp ile *u*\* arasındaki fark ≤ 1,1·10⁻¹⁶. Sayısal integral 10⁻⁹ içinde. *r* → *t* sınırında *u* → *v* (−0,51999886 ve −0,52000000). Elle örnek: *v*(0,9; 1) = −0,1, Euler 1,0 (yanlış), ortalama hızla 1,45 (doğru).

**Eğitim.** Ağırlıksız kayıp `‖u_θ − sg(u_tgt)‖^2` 2B halkada kararsız kalır: ağırlıksız kayıp 5 000 adımda 23,7'de (başta 5,97), 1 adımda SW1 = 0,5565. Adaptif ağırlık *w* = 1/(‖·‖² + 0,01)ᵖ, *p* = 1: 1 adımda SW1 = 0,0623, `kaliteli` = 0,8613. Adaptif ağırlık bu dersin kararlılık eklemesidir (kaynak notunda yok); olmadan sonuç dokuz kat kötü. Ağırlıklı kayıp ≈ 0,98 kalır, bu yüzden ağırlıksız kayıp sütunuyla birlikte yazdırıldı.

**Ortalama hız, anlık hız.** Aynı ağın *r* = *t* çıktısıyla (akış eşleme) Euler: 1 adım 0,1557; 2 adım 0,0985; 100 adım 0,1355. Ortalama hızla: 1 adım 0,0623; 2 adım 0,0908; 4 adım 0,0953. Tek adımda ortalama hız anlık hızdan 2,5 kat iyi. Çok adımda fark kapanır (ağ az eğitildi; 100 adımlı akış eşleme 2 adımdan kötü: ağın *r* = *t* kolu yalnız %25 örnekle eğitildi). 2 adımın 1 adımdan *kötü* SW1 vermesi, ama `kaliteli` oranının 0,8613'ten 0,9625'e çıkması: SW1 ve `kaliteli` aynı yönde değişmedi. Nedeni araştırılmadı; tek tohum olduğu için bu fark güvenilir sayılmaz.

#### Özet ve şekiller (bölüm 8)

```
yöntem                                NFE      SW1  kaliteli  mod TV  mod
öğretmen Euler, 1 adım                  1   1.0785    0.0000  0.0099    8
öğretmen Euler, 2 adım                  2   0.2223    0.5106  0.0099    8
öğretmen Euler, 4 adım                  4   0.1484    0.6882  0.0099    8
öğretmen Heun, 80 düğüm               158   0.0174    0.9883  0.0099    8
CD (L2), 1 adım                         1   0.0540    0.8031  0.0110    8
CD (L2), 2 adım                         2   0.0325    0.8783  0.0094    8
CD (Pseudo-Huber), 1 adım               1   0.0578    0.7818  0.0112    8
CD (Pseudo-Huber), 2 adım               2   0.0384    0.8444  0.0132    8
CT (L2, takvimli), 1 adım               1   0.3639    0.1534  0.0169    8
CT (L2, takvimli), 2 adım               2   0.2786    0.1919  0.0089    8
CT (Pseudo-Huber, takvimli), 1 adım     1   0.3236    0.1591  0.0183    8
CT (Pseudo-Huber, takvimli), 2 adım     2   0.1911    0.2713  0.0088    8
CT (L2, N = 150 sabit), 1 adım          1   0.9445    0.0000  0.0825    8
CT (L2, N = 150 sabit), 2 adım          2   0.5065    0.1226  0.0410    8
MeanFlow, 1 adım                        1   0.0623    0.8613  0.0204    8
MeanFlow, 2 adım                        2   0.0908    0.9625  0.0188    8
PNG: 0023_ornekler.png 0023_sw1_nfe.png
toplam süre: 386 sn
```

![Veri, öğretmen Euler, Heun, CD, CT ve MeanFlow örnekleri](gorsel/k2-sek-04.png)

*Şekil 4. Üst sıra: veri, öğretmen Euler 1 adım, öğretmen Heun (80 düğüm), CD 1 adım. Alt sıra: CT 1 adım, CT 2 adım, MeanFlow 1 adım, MeanFlow 2 adım. Öğretmen Euler 1 adımda merkeze yığılır; CD ve MeanFlow 8 modu da bulur; CT bulanık halkalar üretir.*

![SW1 ve ağ çağrısı; LCM adım atlama doğrulama eğrileri](gorsel/k2-sek-05.png)

*Şekil 5. Sol: SW1'in ağ çağrısı sayısına göre değişimi (log-log): öğretmen Euler, CD, CT, MeanFlow ve aynı ağın *r* = *t* çıktısı. Sağ: LCM adım atlama; *N* = 100 için *k* = 1, 5, 20 doğrulama SW1 eğrileri.*

#### Yorum

- **Çözümlü öğretmenle CD çalışır.** 1 çağrıda SW1 0,0540; aynı çağrı sayısında öğretmen Euler'den (1,0785) yaklaşık 20 kat iyi. 39 çağrılık Euler (0,0252) CD'nin 2 katı iyidir. Hata tabanı Euler adımıdır (elle örnek, madde 8).
- **CT öğretmensiz ama pahalı.** Aynı bütçede CD'den 6-7 kat kötü (0,3639 / 0,0540). Takvimin yeri büyüktür (N = 150 sabit: 0,9445).
- **MeanFlow tek adımda CD ile aynı düzeyde.** 0,0623 ve 0,0540; öğretmensiz, ama adaptif ağırlıkla. CD'nin hedefi çözümlü skor olduğu için bu yarış ayarsızdır: CD'ye öğretmen hatası ekleyen gerçek bir ağ verilseydi sıra değişebilirdi.
- **Sınırlar.** Tek tohum; 2B veri; ölçüt SW1 algıyı ölçmez; LPIPS yok. CT 9000 adımda tam yakınsamadı; daha uzun eğitimle fark kapanır (bu dersin ek bir ön denemesinde 12 000 adım CT'yi iyileştirdi; resmî çıktıda yoktur). sCM kodu yok: yalnız türetme ve `jvp` denetimi var. LCM-LoRA ve MeanFlow'un sayıları kaynak notunda olmadığı için verilmedi.

### Sık yapılan hatalar

**Hata 1: Sınır koşulunu sağlamayan çarpanlar.** Belirti: `f_θ (x, ε) ≠ x`; küçük *t*'de ağ kimliği öğrenmek zorunda kalır, sürekli zamanda türev bozulur. Neden: EDM'nin `c_(skip) = σ_d^2/(t^2 + σ_d^2)` çarpanı *t* = *ε*'da 1 değildir (kodda 0,999998212). Fark küçüktür ama ilkesel olarak yanlıştır; *f* ≡ sabit çözümünü eleyen şey bu koşuldur. Düzeltme: *t* → *t* − *ε* kaydırması (CM Ek C) ya da TrigFlow gibi doğal sağlayan bir gösterim. Test: `max |f_θ (x, ε) − x| = 0` rastgele ağırlıkta.

**Hata 2: Hedef ağı çevrim içi ağla paylaşmak (EMA ve stopgrad yok).** Belirti (makale §4): eğitim kararlılığı ve son kalite düşer. Neden: iki yanı da *θ*'ya bağlı eşitleme, kaymalı bir hedef kovalar. Makale (§4): sabit *θ*⁻ = *θ* yerine EMA ve stopgrad eğitimi belirgin biçimde kararlı kılar. Düzeltme: `hedef.parameters()`'ı `requires_grad_(False)` yap ve her adımdan sonra *θ*⁻ ← *μθ*⁻ + (1 − *μ*)*θ* uygula.

**Hata 3: CT'de sabit ve büyük N.** Belirti: kayıp çok küçüktür (3,5·10⁻⁴) ama örnekler yörüngeyi hiç öğrenmemiştir (SW1 0,9445, `kaliteli` 0). Neden: komşu noktalar *x* + *t*ₙ₊₁*z*, *x* + *t*ₙ*z* çok yakındır; hedef ağ aynı çıktıyı verdikçe kayıp zaten küçüktür, bilgi sızması yavaştır (ℒ*N**CT* *O*(Δ*t*) ile ölçeklenir). Düzeltme: *N*(*k*) ve *μ*(*k*) takvimi (*s*₀ = 2, *s*₁ = 150); aynı bütçede SW1 0,3639.

**Hata 4: Çok adımlı örneklemede gürültüyü τ ile eklemek ya da aynı z'yi yeniden kullanmak.** Belirti: ikinci adım kaliteyi düşürür ya da hiç etkisi yoktur. Neden: *x* zaten *ε* gürültüsü taşır; eklenmesi gereken standart sapma √(*τ*² − *ε*²)'dir (CM Alg. 1). Aynı *z* tekrar kullanılırsa "yeni bir yörünge" yoktur. *τ*₁ da ayrı bir doğrulama kümesinde seçilmelidir; test kümesinde seçmek ölçütü şişirir. Kodda *τ*₁ ∈ {0,5; 1; 2; 3} ayrı doğrulama kümesinde taranır.

**Hata 5: JVP teğetini yanlış kurmak ya da hedefi gradyandan korumamak.** Belirti: MeanFlow'da kayıp azalır ama örnekler bozulur; ya da eğitim ikinci mertebe maliyetle yavaşlar. Neden: `(d/dt)u = v∂_z u + ∂_t u` için teğet (*v*, 0, 1) olmalıdır; *r* için 0, *t* için 1. Hedef `detach()` edilmezse gradyan JVP'nin içinden de akar. Düzeltme: önce çözümlü Gauss üzerinde özdeşliği denetle (kalan 10⁻¹⁶); yanlış teğetle (v+0,1) bu sınama 0,1 verir. Eğitimde hedefi `.detach()` ile kes.

**Hata 6: Kararsız JVP hedefini ağırlıksız bırakmak.** Belirti: ağırlıksız MeanFlow kaybı 5 000 adım sonra 23,7'de kalır; 1 adımda SW1 0,5565, `kaliteli` 0,09. Neden: (*t* − *r*) jvp terimi büyük olabilir; ağırlıksız kare kayıp birkaç büyük hedefe hâkim olur. Düzeltme: örnek başına *w* = 1/(‖·‖² + *c*)ᵖ ağırlığı (kodda *c* = 0,01, *p* = 1: SW1 0,0623). Bu ayar kaynak notunda yok; dersin kararlılık eklemesidir.

**Hata 7: Zaman kurallarını karıştırmak.** Belirti: *t* = 1'i veri sanırsın; *z*ᵣ = *z*ₜ − (*t* − *r*)*u* yerine + yazarsın; EDM'nin *t*'sini *α*, *σ* zamanına yapıştırırsın. Neden: dört kural var (σ-zaman, *α*ₜ, *σ*ₜ, TrigFlow, MeanFlow). Düzeltme: bir bölümde tek kural kullan; her kaynakla eşlemeyi yaz (matematik bölümünün başı). MeanFlow bölümünde *t* = 1 gürültü; Ders 6.4'teki Rectified Flow'da tersidir.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** `σ_d = 0,5`, *ε* = 0,002 için *c*ₛₖᵢₚ(0,5) ve *c*ₒᵤₜ(0,5) (CM Ek C, sınır koşulunu sağlayan biçim) kaçtır?

a) 0,500000 ve 0,353553

b) 0,502004 ve 0,352139

c) 0,200641 ve 0,446319

d) 1,000000 ve 0,000000

**Soru 2.** CD'de `x_(t_(n+1)) = 3`, *t*ₙ₊₁ = 2, *t*ₙ = 1, öğretmen `D(x_(t_(n+1)), t_(n+1)) = 1,4`. Euler komşu noktası `x̂_(t_n)` kaçtır?

a) 1,4

b) 3,8

c) 2,2

d) 1,6

**Soru 3.** CT'de öğretmen yok. Lemma 1 ile Euler adımına skor tahmini konunca CD'nin komşu noktası `x̂_(t_n)` neye dönüşür? (`x_(t_(n+1)) = x + t_(n+1) z`)

a) *x* + *t*ₙ*z*

b) *x* + (*t*ₙ − *t*ₙ₊₁)*z*

c) `D(x_(t_(n+1)), t_(n+1))`

d) `x_(t_(n+1))` (hiç değişmez)

**Soru 4.** 1B Gauss örneğinde (*μ* = 1, *s* = 0,5) *z*₁ = 0,9, *u*\*(*z*₁, 0, 1) = −0,55 ve anlık hız *v*(*z*₁, 1) = −0,1. Tek adımla *z*₀ ve doğruluk?

a) Anlık hızla *z*₀ = 1,0 tam sonuçtur

b) Ortalama hızla *z*₀ = 0,35

c) Her iki hızla da *z*₀ = 1,45

d) Ortalama hızla *z*₀ = 1,45 (kesin); anlık hızla 1,0 (yanlış)

**Soru 5.** LCM adım atlama deneyinde (*N* = 100, Euler, 2500 adım) 1 adımlı SW1: *k* = 1 için 0,2022, *k* = 5 için 0,1107, *k* = 20 için 0,1986. En doğru yorum hangisidir?

a) *k* ne kadar büyükse o kadar iyi; *k* = 20 en iyi olmalıydı

b) *k* = 1'de komşular çok yakın ve yakınsama yavaş; *k* çok büyükse tek çözücü adımının hatası kaybı bozar; orta *k* en iyi

c) *k*'nin etkisi yok; fark yalnız tohumdandır

d) *k* = 1 CM'nin sınırıdır ve her zaman en iyidir

### Kendin yap

1. **Çarpanlar.** `σ_d = 0,5`, *ε* = 0,002, *t* = 2 için *c*ₛₖᵢₚ ve *c*ₒᵤₜ'u bul. EDM'nin özgün *c*ₛₖᵢₚ(*t*)'si ile farkı kaçtır? **Cevap:**  *c*ₛₖᵢₚ = 0,25/((1,998)² + 0,25) = 0,25/(3,992004 + 0,25) = 0,058934. *c*ₒᵤₜ = 0,5·1,998/(√(0,25 + 4)) = 0,999/2,061553 = 0,484586. EDM: 0,25/(4 + 0,25) = 0,058824. Fark 1,1·10⁻⁴; *t* büyükken ihmal edilir, *t* → *ε*'da 1 olması gerektiği için önemlidir.
2. **CD hedefi, çözümlü.** Veri 𝒩(0, 1), *ε* = 0,002. `x_(t_(n+1)) = 1`, *t*ₙ₊₁ = 1, *t*ₙ = 0,5. (a) *D*, (b) Euler komşusu, (c) gerçek yörünge noktası, (d) *f*\* ile CD kaybı. **Cevap:**  Veri 𝒩(0, 1): *D*(*x*, *t*) = *x*/(1 + *t*²); (a) *D*(1; 1) = 0,5. (b) *x̂* = 1 + (0,5 − 1)·(1 − 0,5)/1 = 0,75. (c) Yörünge: *x*(*t*) = *x*√(1 + *t*²)/√(1 + *t*ₙ₊₁²); *t* = 0,5: √(1,25)/√2 = 0,790569. Euler hatası 0,75 − 0,790569 = −0,040569. (d) *f*\*(*x*, *t*) = *x*√(1 + *ε*²)/√(1 + *t*²): *f*\*(1; 1) = 0,707108, *f*\*(0,75; 0,5) = 0,670822; kayıp (0,707108 − 0,670822)² = 1,317·10⁻³. Gerçek komşuda *f*\*(0,790569; 0,5) = 0,707108: sıfır kayıp. Euler hatası kayba doğrudan geçer.
3. **MeanFlow, tek adım neden çöker?** Veri 𝒩(0, 1), *z*ₜ = (1 − *t*)*x* + *tε*. (a) *V*ₜ ve *v*(*z*, 1). (b) *z*₁ = 0,9 için tek Euler adımı. (c) *u*\*(*z*₁, 0, 1) ve tek adımlı *z*₀. **Cevap:**  (a) *m*ₜ = 0, *V*ₜ = (1 − *t*)² + *t*²; *V*₀ = *V*₁ = 1. *v*(*z*, *t*) = ((*t* − (1 − *t*))/*V*ₜ)*z*; *t* = 1: *v*(*z*, 1) = *z*. (b) Euler: *z*₀ = *z*₁ − 1·*z*₁ = 0: her gürültü aynı noktaya (veri ortalaması) çöker. (c) Akış standartlaşmış koordinatı korur ve *V*₀ = *V*₁: *z*₀ = *z*₁ = 0,9. *u*\* = (*z*₁ − *z*₀)/1 = 0. Tek adım *z*₀ = *z*₁ − 0 = 0,9, tam sonuç. Anlık hız eğrilik bilgisini taşımaz; ortalama hız taşır. (Orta noktada `V_(0,5) = 0,5`: yörünge içeri sapar ve geri döner; kiriş bunu görmez, ama uç noktaları doğru bağlar.)

**Medium yazısı fikri.** Başlık: "Bir difüzyon modeli neden tek adımda örnek veremez? Tutarlılık modellerinden MeanFlow'a". Üç şekil: (1) Şekil 1 gibi yörünge ve *f*; (2) *N*(*k*) takvimiyle CT ve sabit *N* karşılaştırması; (3) ortalama hız kirişi ve anlık hız teğeti (Şekil 3).

## Konu 3: ControlNet ile koşullu kontrol

### Önce hatırla

Ön koşul: Ders 6.3, Ders 6.5 ve Ders 6.5. Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 ([Ders 6.3](0014-siniflandiricisiz-yonlendirme.html)): sınıflandırıcısız yönlendirmede (CFG) eğitimde koşul neden belli bir olasılıkla boşaltılır? Ölçek *w* ile Diffusers'ın `guidance_scale` değeri arasındaki ilişki nedir?

**Soru 2.** Soru 2 ([Ders 6.5](0020-dit-yama-tokenlari-kosullandirma.html)): adaLN-Zero bloğu başlangıçta neden kimliktir? Hangi parametrelerin gradyanı ilk adımda sıfırdır?

**Soru 3.** Soru 3 ([Ders 6.5](0021-mmdit-sd3-flux.html)): MMDiT'te koşul (metin) nasıl modele girer? Bir uzamsal koşul görüntüsü aynı yolla girebilir mi?

### Neden gerekli

Metin istemi "bir bina, yüksek kalite" der; ama pencerelerin yerini, çatının eğimini, kolun açısını söylemez. Uzamsal bilgi sözcüklerle anlatılamaz ya da çok uzun anlatılır. Çözüm, modele ikinci bir girdi vermektir: **koşul görüntüsü** *c* (Canny kenarı, derinlik haritası, iskelet, bölütleme). Sorun, bunu büyük bir önceden eğitilmiş modele nasıl eklemektir (2302.05543 §1):

- **Veri azdır.** Belirli bir koşul için en büyük veri kümeleri yaklaşık 100 bin örnektir; Stable Diffusion'ın eğitildiği LAION-5B'den 50 000 kat küçüktür (§1). Küçük veriyle büyük modeli doğrudan ince ayarlamak aşırı öğrenmeye ve **felaket unutmaya** yol açabilir.
- **Gürültü zararlıdır.** Modele yeni bir dal rastgele ağırlıkla eklenirse, ilk adımlarda derin öznitelikleri bozan gürültü verir ve önceden eğitilmiş yetenek zarar görür (§1).
- **Maliyet.** Kilitli kodlayıcıda parametre gradyanı hesaplanmaz. Makale, ControlNet'li SD eğitiminin ControlNet'siz SD eğitimine göre yalnız ≈ %23 fazla GPU belleği ve ≈ %34 fazla iterasyon süresi istediğini bildirir (A100 40 GB, §3.2).

ControlNet'in cevabı: büyük modeli **kilitle**, kodlayıcısının **eğitilebilir bir kopyasını** çıkar, kopyayı kilitli modele **sıfırla ilklenen** 1×1 evrişimlerle bağla. Başlangıçta çıktı değişmez; model kendi kalitesini korur; kontrol yeteneği eğitimle *büyür*.

Bu ders mekanizmayı iki ölçekte gösterir. Küçük ölçek: Ders 6.3'ün sınıf koşullu U-Net'i (3,8 M parametre) dondurulur, MNIST rakamının kenar haritası koşul olur; her sayı bu derste ölçülür. Büyük ölçek: Diffusers ile Stable Diffusion 1.5 + `lllyasviel/sd-controlnet-canny`.

### Sezgi

Bir mühendis, dikkatle ayarlanmış bir makineye yeni bir kontrol paneli eklemek istiyor. Makinenin içine el atmaz; yanına bir *kopya* kurar, kopyayı panele bağlar, kopyanın çıkışını makinenin giriş noktalarına bir *kısma vanası* üzerinden verir. Vana başta tamamen kapalıdır: makine eskisi gibi çalışır. Eğitim vanayı yavaş yavaş açar.

![Sol: tek blok y = F(x). Sağ: ControlNet bloğu; kilitli F, eğitilebilir kopya F_c, iki sıfır evrişim Z1 ve Z2](gorsel/k3-sek-01.png)

*Şekil 1. Bir ağ bloğu ve ControlNet bağlantısı (2302.05543 Şekil 2). Kilitli blok *F* aynen kalır; kopya `F_c` hem *x*'i hem *Z*₁(*c*)'yi alır. Kopyanın çıkışı *Z*₂ üzerinden toplama düğümüne gelir. Sıfır başlangıçta iki *Z* çıktıyı sıfırlar.*

**İki ayrıntı.** (i) Kopya *x*'i de görür. *Z*₁(*c*) = 0 iken `F_c (x + 0) = F(x)`: kopya tam işlevli bir gövdedir, "boş" değildir. Bu yüzden *Z*₂'nin girdisi sıfır değildir ve *Z*₂ gradyan alabilir. (ii) Katmanlar tek çıkışta çarpılır, toplanmaz: *Z*₂ sıfırsa kopyanın içi ilk adımda gradyan görmez, ama *Z*₂ bir adımda sıfırdan çıkar ve kopya sonraki adımda gradyan görür. Bölüm 3 bunu hesaplar.

![Gradyanın katman katman açılması: adım 0'da yalnız Z2; adım 1'de Z2, kopya ve Z1; adım 2'de E de](gorsel/k3-sek-02.png)

*Şekil 2. Sıfır ilklemeli ControlNet'te gradyanın açılması. İlk adımda yalnız çıktı tarafındaki *Z*₂ gradyan alır. Bir güncellemeden sonra *Z*₂ ≠ 0 olur; kopya ve *Z*₁ açılır. *Z*₁ güncellenince kenar kodlayıcı *E* de gradyan alır.*

**Ani yakınsama.** Sıfır evrişim sayesinde model eğitimin her adımında (önceki kalitesini koruyarak) yüksek kaliteli görüntü üretir. Koşulu izleme ise kademeli değil, bir noktada *birden* gelir: makale Şekil 4'te bunu "ani yakınsama" diye adlandırır ve 10 bin adımdan az sürdüğünü bildirir (§3.3). Bu derste küçük ağda aynı davranışı ölçeriz.

### Matematik: adım adım

**Gösterim ve kaynak.** Kaynak: Zhang, Rao, Agrawala, *Adding Conditional Control to Text-to-Image Diffusion Models* (2302.05543; ICCV 2023). Denklem numaraları makaledendir: (1)-(3) blok ve ControlNet, (4) koşul kodlayıcı, (5) eğitim kaybı. Makale gradyan hesabını "ek materyale" bırakır; metin dosyamızda ek materyal yoktur. Bölüm 2'deki türetme bu dersin kendi hesabıdır ve kodla denetlenmiştir. Difüzyon gösterimi Ders 6.2'dekidir: *z*ₜ = √(*ᾱ*ₜ) *z*₀ + √(1 − *ᾱ*ₜ) *ε*.

#### 1. Blok ve ControlNet bloğu (§3.1, (1)-(3))

![Türetme kartı: 1. Blok ve ControlNet bloğu (§3.1, (1)-(3))](gorsel/k3-tur-01.png)

*Türetme kartı: Blok ve ControlNet bloğu (§3.1, (1)-(3)) (adımlar numaralı).*

#### 2. Sıfır evrişimin gradyanı: neden ölmez

Makale yalnız "ilk adımlarda rastgele gürültüyü gradyan olarak elemek" der (§3.1); türetmeyi ek materyale bırakır. Türetme şöyle.

![Türetme kartı: 2. Sıfır evrişimin gradyanı: neden ölmez](gorsel/k3-tur-02.png)

*Türetme kartı: Sıfır evrişimin gradyanı: neden ölmez (adımlar numaralı).*

**Elle örnek (skaler) için hazırlık.** *F*(*x*) = *wx*, `F_c (u) = w_c u` (`w = w_c = 2`); *Z*₁(*c*) = *ac* + *β*₁, *Z*₂(*u*) = *bu* + *β*₂. `y_c = wx + b w_c (x + ac + β_1) + β_2`. `∂y_c/∂a = b w_cc`, `∂y_c/∂b = w_c (x + ac + β_1)`, `∂y_c/∂w_c = b (x + ac + β_1)`. *b* = 0 iken `∂y_c/∂a = ∂y_c/∂w_c = 0`: Zincir kuralındaki çarpan *b*'dir. Sayılar "Elle örnek" bölümündedir.

#### 3. Koşul kodlayıcı (§3.2, (4))

![Türetme kartı: 3. Koşul kodlayıcı (§3.2, (4))](gorsel/k3-tur-03.png)

*Türetme kartı: Koşul kodlayıcı (§3.2, (4)) (adımlar numaralı).*

#### 4. Stable Diffusion'a bağlama (§3.2)

![Türetme kartı: 4. Stable Diffusion'a bağlama (§3.2)](gorsel/k3-tur-04.png)

*Türetme kartı: Stable Diffusion'a bağlama (§3.2) (adımlar numaralı).*

#### 5. Eğitim (§3.3, (5))

![Türetme kartı: 5. Eğitim (§3.3, (5))](gorsel/k3-tur-05.png)

*Türetme kartı: Eğitim (§3.3, (5)) (adımlar numaralı).*

#### 6. Çıkarım: koşul ölçeği, CFG ve çoklu ControlNet (§3.4)

![Türetme kartı: 6. Çıkarım: koşul ölçeği, CFG ve çoklu ControlNet (§3.4)](gorsel/k3-tur-06.png)

*Türetme kartı: Çıkarım: koşul ölçeği, CFG ve çoklu ControlNet (§3.4) (adımlar numaralı).*

#### 7. Hafif seçenekler: T2I-Adapter ve IP-Adapter (kavramsal)

Bu iki yöntemin makaleleri kaynak notunda yoktur; bu bölüm kavramsal anlatımdır, denklem ve sayfa numarası verilmez.

- **T2I-Adapter** (Mou ve ark., 2023). Koşul görüntüsünden çok ölçekli öznitelikleri üreten küçük bir ağ; öznitelikler SD kodlayıcısının aynı çözünürlükteki özniteliklerine eklenir. Adaptör yalnız *c*'ye bağlıdır; *x*ₜ'yi ve *t*'yi görmez. Bu yüzden her örneklemede *bir kez* hesaplanıp bütün adımlarda kullanılabilir. ControlNet ise kopyayı *x*ₜ ve *t* ile her adımda çalıştırır; daha pahalı ama gürültülü duruma duyarlı.
- **IP-Adapter** (Ye ve ark., 2023). Koşul uzamsal harita değil, bir *görüntü istemi*dir (referans görüntünün CLIP özniteliği). Çapraz dikkat ayrıştırılır: metin için mevcut *K*, *V*; görüntü için ayrı eğitilen *K*′, *V*′. Çıktı iki dikkatin toplamıdır: Attn(*Q*, *K*, *V*) + *λ* Attn(*Q*, *K*′, *V*′). Taban dondurulur, yalnız *K*′, *V*′ projeksiyonları ve küçük bir özellik izdüşümü eğitilir; *λ* bir ölçektir.
- **Seçim.** Uzamsal hizalama gerekiyorsa (kenar, poz): ControlNet ya da T2I-Adapter. Anlamsal/stil benzerliği (kimlik, görünüm): IP-Adapter. Üçü birlikte kullanılabilir; ControlNet çıktıları toplanır, IP-Adapter dikkat içinde çalışır.

#### 8. DiT tabanlı modellerde kontrol (Ders 6.5)

Aşağıdaki iki yaklaşım *mimari düzeydeki fikirdir*; makaleleri kaynak notunda yoktur. Diffusers kaynak kodundaki (`controlnet_sd3.py`, `controlnet_flux.py`) yapıya dayanır.

- **ControlNet'in DiT'e uyarlaması.** Taban transformerin ilk *N* bloğu kopyalanır (SD3 için varsayılan `num_layers=12` ile `from_transformer`; FLUX için 4), her kopya bloğun çıkışı sıfır ilklenen bir doğrusal katmandan (`controlnet_blocks`, `zero_module`) geçip taban bloğunun çıktısına eklenir; koşul görüntüsü yama tokenlarına çevrilir ve gizil tokenlara sıfır ilklenen bir katmanla (`pos_embed_input` ya da `controlnet_x_embedder`) eklenir. Mantık (2) ile aynıdır: 1×1 evrişim yerine token başına doğrusal katman.
- **Bağlam tokenları.** Koşul görüntüsü yama tokenlarına çevrilip dizinin sonuna eklenir; ortak dikkat (Ders 6.5) koşulu doğrudan "okur". Taban ağın bu yeni girdiyi tanıması için ağırlıkları ince ayarlanır (tam ya da düşük ranklı; Konu 4). Ek dal yoktur; ama koşul tokenları görüntü tokenlarıyla aynı sayıdaysa dizi uzunluğu iki katına çıkar ve dikkat maliyeti *O*(*N*²)'den *O*((2*N*)²)'ye, yani dört kata çıkar.
- **Karşılaştırma.** ControlNet: taban korunur, ek parametre ve ek ileri geçiş (kopya her adımda çalışır). Bağlam tokenı: ek dal yok, ama taban değişir ve dizi uzar.

### Elle örnek

Her ara sayı kodun 1. bölümünde yazdırılır (çıktı 1). Skaler ControlNet bloğu: *F*(*x*) = *wx*, kopya `F_c (u) = w_c u`, `w = w_c = 2`; *Z*₁(*c*) = *ac* + *β*₁, *Z*₂(*u*) = *bu* + *β*₂. Girdi *x* = 1,5, koşul *c* = 0,8, hedef *y*\* = 4,0, kayıp `L = (y_c − y*)^2`, SGD *η* = 0,1. Başlangıç: *a* = *β*₁ = *b* = *β*₂ = 0.

![Türetme kartı: ](gorsel/k3-tur-07.png)

*Türetme kartı:  (adımlar numaralı).*

### Kod

Dosya: `asama-6/kod/0024_controlnet.py`. Tohum sabit. GPU kuralı: `gpu_calistir.py` ile; tek çalıştırma 323 saniye, tepe GPU belleği 3,78 GB. Çalıştırmadan önce `lllyasviel/sd-controlnet-canny` deposundan yalnız `config.json` ve `diffusion_pytorch_model.safetensors` (1,45 GB) indirildi (`stable-diffusion-v1-5` önbellekteydi); Ders 6.3'ün `0014_kosullu.pt` dosyası ve Ders 6.1'in sınıflandırıcısı yeniden kullanılır.

```
asama-5/.venv-gpu/Scripts/python.exe araclar/gpu_calistir.py asama-5/.venv-gpu/Scripts/python.exe -X utf8 asama-6/kod/0024_controlnet.py > asama-6/kod/cikti/0024_cikti.txt
```

**Ortam.** Taban: Ders 6.3'ün sınıf koşullu DDPM U-Net'i (Ders 6.2 gövdesi: kanallar 32-64-128, 3 829 185 parametre), dondurulmuş. Koşul: MNIST görüntüsünün Sobel kenar haritası ({0, 1}, 28×28). Eğitim: 1000 adım, *B* = 128, Adam 3·10⁻⁴, kayıp (5). Değerlendirme: 1000 test görüntüsünün kenarından DDIM (*η* = 0, 20 adım, Ders 6.3); ölçütler: `kenar F1` (üretilenin kenarı ile koşul), `şans` (aynı ölçüt, başka örneğin kenarıyla), `sınıf doğruluğu` (Ders 6.1'in MNIST sınıflandırıcısı, kenarın geldiği rakamın sınıfı), `tanınırlık` (sınıflandırıcının ortalama en büyük olasılığı; görüntü kalitesi için kaba vekil: FID değil). "Etiketsiz" üretimde etiket boş simgedir (`NULL` = 10, Ders 6.3); koşul görüntüsü tek bilgidir. Bu, makaledeki "istemsiz" durumun karşılığıdır.

**Bölümler.**

1. Elle örnek: skaler ControlNet bloğu ve 1×1 sıfır evrişim gradyanı (float64, CPU).
2. Yapı: parametre sayıları; başlangıç eşitliği (sıfır ve Gauss ilkleme).
3. Eğitim A: sıfır evrişim, etiketin %50'si boşaltılır; gradyan normları (adım 0, 1, 2); 18 kontrol noktasında koşulu izleme.
4. Ablasyonlar: etiket boşaltma yok (B), Gauss ilkleme (C).
5. Koşul ölçeği taraması; iki koşulun toplanması.
6. Diffusers: SD 1.5 + Canny ControlNet; `from_unet` ile başlangıç eşitliği; ölçek taraması.
7. Şekiller.

#### Elle örnek (bölüm 1)

```
def elle():
    baslik("1. Elle örnek (CPU, float64): y_c = F(x) + Z2(F_c(x + Z1(c))), skaler blok")
    f64 = torch.float64
    w, wc = 2.0, 2.0                          # kilitli blok F(x) = w x; kopya F_c(x) = wc x (kopya, aynı ağırlık)
    x, c, hedef, lr = 1.5, 0.8, 4.0, 0.1
    P = {k: torch.tensor(v, dtype=f64, requires_grad=True) for k, v in dict(a=0.0, b1=0.0, b=0.0, b2=0.0, wc=wc).items()}

    def ileri(P):
        z1 = P["a"] * c + P["b1"]                          # Z1(c): ağırlık a, sapma b1
        fc = P["wc"] * (x + z1)                            # F_c(x + Z1(c))
        return w * x + P["b"] * fc + P["b2"]               # F(x) + Z2(fc): ağırlık b, sapma b2

    for adim in range(3):
        y = ileri(P)
        L = (y - hedef) ** 2
        g = torch.autograd.grad(L, list(P.values()))
        print(f"adım {adim}: y_c = {y.item():.4f}  L = {L.item():.4f}  dL/dy = {2 * (y.item() - hedef):.4f}")
        print("  " + "  ".join(f"dL/d{k} = {gi.item():.4f}" for k, gi in zip(P, g)))
        with torch.no_grad():
            for (k, p), gi in zip(P.items(), g):
                p -= lr * gi
        print("  güncelleme sonrası: " + "  ".join(f"{k} = {p.item():.4f}" for k, p in P.items()))
    print("(y = F(x) = w x = %.4f: adım 0'da y_c = y; kopya ağırlığı wc ve girdi sıfır evrişimi a, b1 ilk adımda gradyan almaz)" % (w * x))

    print("\n1x1 sıfır evrişim: y = W x + b, W = 0 (C_çıkış x C_giriş), x (C_giriş,), g = dL/dy")
    torch.manual_seed(0)
    Cg, Cc = 3, 2
    W = torch.zeros(Cc, Cg, dtype=f64, requires_grad=True)
    b = torch.zeros(Cc, dtype=f64, requires_grad=True)
    xg = torch.randn(Cg, dtype=f64, requires_grad=True)
    gy = torch.randn(Cc, dtype=f64)
    y = W @ xg + b
    (gy @ y).backward()
    print(f"x = {np.round(xg.detach().numpy(), 4)}   g = {np.round(gy.numpy(), 4)}")
    print(f"dL/dW = g x^T  (autograd - elle) en büyük fark: {(W.grad - torch.outer(gy, xg.detach())).abs().max().item():.2e}")
    print(f"dL/db = g      (autograd - elle) en büyük fark: {(b.grad - gy).abs().max().item():.2e}")
    print(f"dL/dx = W^T g = 0: |dL/dx| en büyük = {xg.grad.abs().max().item():.2e}")
    with torch.no_grad():
        W -= 0.1 * W.grad
    xg.grad = None
    (gy @ (W @ xg + b)).backward()
    print(f"bir SGD adımından sonra (lr 0.1): W = -0.1 g x^T, dL/dx = W^T g = {np.round(xg.grad.numpy(), 4)}  (sıfır değil)")
    print(f"  elle: -0.1 (g.g) x = {np.round(-0.1 * float(gy @ gy) * xg.detach().numpy(), 4)}")
```

```
adım 0: y_c = 3.0000  L = 1.0000  dL/dy = -2.0000
  dL/da = -0.0000  dL/db1 = -0.0000  dL/db = -6.0000  dL/db2 = -2.0000  dL/dwc = -0.0000
  güncelleme sonrası: a = 0.0000  b1 = 0.0000  b = 0.6000  b2 = 0.2000  wc = 2.0000
adım 1: y_c = 5.0000  L = 1.0000  dL/dy = 2.0000
  dL/da = 1.9200  dL/db1 = 2.4000  dL/db = 6.0000  dL/db2 = 2.0000  dL/dwc = 1.8000
  güncelleme sonrası: a = -0.1920  b1 = -0.2400  b = -0.0000  b2 = -0.0000  wc = 1.8200
adım 2: y_c = 3.0000  L = 1.0000  dL/dy = -2.0000
  dL/da = 0.0000  dL/db1 = 0.0000  dL/db = -4.0273  dL/db2 = -2.0000  dL/dwc = 0.0000
  güncelleme sonrası: a = -0.1920  b1 = -0.2400  b = 0.4027  b2 = 0.2000  wc = 1.8200
(y = F(x) = w x = 3.0000: adım 0'da y_c = y; kopya ağırlığı wc ve girdi sıfır evrişimi a, b1 ilk adımda gradyan almaz)

1x1 sıfır evrişim: y = W x + b, W = 0 (C_çıkış x C_giriş), x (C_giriş,), g = dL/dy
x = [ 1.541  -0.2934 -2.1788]   g = [ 0.5684 -1.0845]
dL/dW = g x^T  (autograd - elle) en büyük fark: 0.00e+00
dL/db = g      (autograd - elle) en büyük fark: 0.00e+00
dL/dx = W^T g = 0: |dL/dx| en büyük = 0.00e+00
bir SGD adımından sonra (lr 0.1): W = -0.1 g x^T, dL/dx = W^T g = [-0.231   0.044   0.3267]  (sıfır değil)
  elle: -0.1 (g.g) x = [-0.231   0.044   0.3267]
```

#### Kenar haritası ve ölçüt

```
def kenar(x01, esik=0.25):
    """Sobel gradyan büyüklüğü > eşik. x01: (B,1,H,W) [0,1]. Çıktı {0,1} (B,1,H,W). Canny'nin (Gauss, Sobel, ince,
    histerezis) ilk iki adımı; 28x28'de ince-leştirme ve histerezis gereksiz."""
    kx = torch.tensor([[-1.0, 0, 1], [-2, 0, 2], [-1, 0, 1]], device=x01.device) / 8
    gx = F.conv2d(x01, kx[None, None], padding=1)
    gy = F.conv2d(x01, kx.t()[None, None], padding=1)
    return (torch.sqrt(gx ** 2 + gy ** 2) > esik).float()


def kenar_f1(a, b):
    """Örnek başına F1, 1 piksel hoşgörü (3x3 genişletme); ortalama. a, b: (B,1,H,W) {0,1}."""
    da, db = F.max_pool2d(a, 3, 1, 1), F.max_pool2d(b, 3, 1, 1)
    p = (a * db).sum((1, 2, 3)) / a.sum((1, 2, 3)).clamp(min=1)
    r = (b * da).sum((1, 2, 3)) / b.sum((1, 2, 3)).clamp(min=1)
    return (2 * p * r / (p + r).clamp(min=1e-8)).mean().item()
```

#### Kilitli taban, ControlNet bağlantısı

`ileri_taban` Ders 6.2 U-Net'inin ileri geçişini üç parçaya ayırır; ControlNet çıktıları *atlama listesine ve orta bloğa eklenir*. Ek yoksa işlev `UNet.forward` ile bit düzeyinde aynıdır (çıktı 2: fark 0).

```
def kodlayici(m, h, e):
    """UNet'in kodlayıcısı ve orta bloğu: (orta çıktı, atlama listesi). Ders 0009 forward'unun aynısı."""
    atl = []
    for blok in m.asagi:
        if isinstance(blok, nn.ModuleList):
            h = blok[1](blok[0](h, e))
            atl.append(h)
        else:
            h = blok(h)
    h = m.orta[2](m.orta[1](m.orta[0](h, e)), e)
    return h, atl


def cozucu(m, h, atl, e):
    atl = list(atl)
    for blok in m.yukari:
        if isinstance(blok, nn.ModuleList):
            h = blok[1](blok[0](torch.cat([h, atl.pop()], dim=1), e))
        else:
            h = blok(h)
    return m.cikis(h)


def ileri_taban(m, x, t, y, ek_atl=None, ek_orta=None):
    """Taban ağın ileri geçişi; ControlNet çıktıları atlama bağlantılarına ve orta bloğa EKLENİR (makale §3.2)."""
    e = gom(m, t, y)
    with torch.no_grad():
        h, atl = kodlayici(m, m.giris(x), e)
    if ek_atl is not None:
        atl = [a + r for a, r in zip(atl, ek_atl)]
        h = h + ek_orta
    return cozucu(m, h, atl, e)
```

```
def sifir_conv(c_gir, c_cik, sifir=True):
    z = nn.Conv2d(c_gir, c_cik, 1)
    if sifir:
        nn.init.zeros_(z.weight)
        nn.init.zeros_(z.bias)
    else:
        nn.init.normal_(z.weight, std=0.1)
        nn.init.zeros_(z.bias)
    return z


class Denetim(nn.Module):
    """ControlNet: taban kodlayıcısının eğitilebilir kopyası + kenar kodlayıcı E + sıfır evrişimler.
    Denklem (2): y_c = F(x) + Z2(F_c(x + Z1(E(c)))); her atlama çıktısı ve orta blok için ayrı Z2."""

    def __init__(self, taban, sifir=True):
        super().__init__()
        self.kopya = copy.deepcopy(taban)                  # kopya zaman ve etiket gömmesini de taşır; hepsi eğitilir
        for p in self.kopya.parameters():
            p.requires_grad_(True)
        self.kopya.yukari = nn.ModuleList()                # kod çözücü kopyalanmaz (makale: yalnız kodlayıcı + orta)
        self.kopya.cikis = nn.Identity()
        c0 = self.kopya.giris.out_channels
        self.E = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.SiLU(), nn.Conv2d(16, 32, 3, padding=1), nn.SiLU(),
                               nn.Conv2d(32, c0, 3, padding=1), nn.SiLU())          # Gauss (varsayılan) ilkleme
        self.z_giris = sifir_conv(c0, c0, sifir)           # Z1
        cih = self.kopya.giris.weight.device
        with torch.no_grad():
            h, atl = kodlayici(self.kopya, self.kopya.giris(torch.zeros(1, 1, 28, 28, device=cih)),
                               torch.zeros(1, self.kopya.zaman_mlp[-1].out_features, device=cih))
        self.z_atla = nn.ModuleList([sifir_conv(a.shape[1], a.shape[1], sifir) for a in atl])   # Z2, 6 atlama
        self.z_orta = sifir_conv(h.shape[1], h.shape[1], sifir)                                  # Z2, orta blok

    def forward(self, x, t, y, hint):
        e = gom(self.kopya, t, y)
        h = self.kopya.giris(x) + self.z_giris(self.E(hint))
        h, atl = kodlayici(self.kopya, h, e)
        return [z(a) for z, a in zip(self.z_atla, atl)], self.z_orta(h)

    def gruplar(self):
        return {"Z2 (atlama + orta)": list(self.z_atla.parameters()) + list(self.z_orta.parameters()),
                "Z1 (girdi)": list(self.z_giris.parameters()),
                "E (kenar kodlayıcı)": list(self.E.parameters()),
                "kopya (kodlayıcı)": [p for p in self.kopya.parameters() if p.requires_grad]}


def eps_denetimli(taban, dn, x, t, y, kosullar):
    """kosullar: [(hint, ağırlık), ...]; birden çok ControlNet çıktısı toplanır (makale §3.4)."""
    ek_atl, ek_orta = None, None
    if dn is not None:
        for hint, w in kosullar:
            if w == 0:
                continue
            a, o = dn(x, t, y, hint)
            a = [w * r for r in a]
            ek_atl = a if ek_atl is None else [p + q for p, q in zip(ek_atl, a)]
            ek_orta = w * o if ek_orta is None else ek_orta + w * o
    return ileri_taban(taban, x, t, y, ek_atl, ek_orta)
```

`sifir_conv(..., sifir=False)` Gauss ilklemeyi (std 0,1) kurar; ablasyon C budur. `Denetim.gruplar()` gradyan normlarını gruplar halinde okumak için.

```
def uret(taban, dn, xT, y, kosullar, S=20):
    """DDIM (eta = 0, Ders 0012, makale (12)), S adım. x_T: (n,1,28,28); y: etiketler (NULL = boş)."""
    x = xT.clone()
    n = len(x)
    ts = list(range(1000, 0, -1000 // S))
    for i, t in enumerate(ts):
        tp = ts[i + 1] if i + 1 < len(ts) else 0
        at, ap = ABAR_L[t - 1], (ABAR_L[tp - 1] if tp > 0 else 1.0)
        tt = torch.full((n,), t, device=x.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(CIHAZ == "cuda")):
            e = eps_denetimli(taban, dn, x, tt, y, kosullar).float()
        x0 = (x - math.sqrt(1 - at) * e) / math.sqrt(at)
        x = math.sqrt(ap) * x0 + math.sqrt(1 - ap) * e
    return x
```

#### Yapı ve başlangıç eşitliği (bölüm 2)

```
kenar haritası: Sobel büyüklüğü > 0.25; MNIST test ilk 2000'de kenar pikseli oranı 0.1745
taban (Ders 0014) parametresi 3,829,185 (dondurulmuş)
ControlNet parametresi: Z2 (atlama + orta) 59,968; Z1 (girdi) 1,056; E (kenar kodlayıcı) 14,048; kopya (kodlayıcı) 1,978,784; toplam eğitilebilir 2,053,856 (tabanın 0.536 katı)
sıfır evrişim sayısı: 8 (Z1: 1; Z2: 6 atlama + 1 orta)
taban(x) ile ileri_taban(x) (artıksız) en büyük fark: 0.00e+00
sıfır ilklemeli ControlNet, rastgele koşul c (16 örnek): en büyük |eps_c - eps| = 0.00e+00
Gauss ilklemeli (std 0.1)  ControlNet, aynı koşul:        en büyük |eps_c - eps| = 1.33e+00; ortalama |fark|/ortalama |eps| = 0.191
ControlNet yok, etiketsiz: kenar F1 = 0.7258 (şans 0.7231), sınıf doğruluğu 0.1050, tanınırlık 0.9448
ControlNet yok, etiketli : kenar F1 = 0.8166 (şans 0.7156), sınıf doğruluğu 0.9460, tanınırlık 0.9815
```

**Başlangıç eşitliği.** Sıfır ilklemeli ControlNet, rastgele koşulla (16 örnek, rastgele *t* ve etiket) taban çıktısını bit düzeyinde değiştirmez: en büyük fark 0. Gauss ilklemeli aynı ağ en büyük 1,33, ortalama göreli 0,191 fark üretir: çıktı en başta bozulur. Eğitilebilir parametre 2 053 856, tabanın 0,536 katı: kopya (1 978 784) hâkim; sıfır evrişimler 61 024 parametredir (1 056 + 59 968). ControlNet yok iken etiketsiz üretimin kenar F1'i 0,7258 ve şans 0,7231: taban koşulu izlemez, ölçüt tabanı ≈ 0,72.

#### Eğitim döngüsü ve ani yakınsama (bölüm 3)

```
def egit(taban, ad, X, Y, Xte, Yte, adim, p_dus, sifir=True, tohum=0, kontrol=(), izle_grad=False):
    torch.manual_seed(tohum)
    dn = Denetim(taban, sifir).to(CIHAZ)
    opt = torch.optim.Adam([p for p in dn.parameters() if p.requires_grad], lr=LR)
    g = torch.Generator(device=CIHAZ).manual_seed(tohum)
    gunluk = []
    t0 = time.time()
    for i in range(adim + 1):
        if i in kontrol:
            f1, f1e, dog, tan = degerlendir(taban, dn, Xte, Yte, 256, etiketli=False)
            gunluk.append((i, f1, f1e, dog, tan))
            print(f"  [{ad}] adım {i:5d}: etiketsiz kenar F1 = {f1:.4f} (şans {f1e:.4f})  sınıf doğruluğu = {dog:.4f}  tanınırlık = {tan:.4f}  [{time.time() - t0:.0f} s]")
        if i == adim:
            break
        j = torch.randint(0, len(X), (BATCH,), device=CIHAZ, generator=g)
        x0, y = X[j], Y[j]
        hint = kenar(x0)
        dus = torch.rand(BATCH, device=CIHAZ, generator=g) < p_dus
        y = torch.where(dus, torch.full_like(y, NULL), y)
        t = torch.randint(1, 1001, (BATCH,), device=CIHAZ, generator=g)
        eps = torch.randn(x0.shape, device=CIHAZ, generator=g)
        a = ABAR_F[t - 1][:, None, None, None]
        xt = a.sqrt() * (2 * x0 - 1) + (1 - a).sqrt() * eps
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(CIHAZ == "cuda")):
            tah = eps_denetimli(taban, dn, xt, t, y, [(hint, 1.0)])
        kayip = F.mse_loss(tah.float(), eps)                           # makale (5)
        opt.zero_grad(set_to_none=True)
        kayip.backward()
        if izle_grad and i < 3:
            print(f"  [{ad}] adım {i}: kayıp {kayip.item():.4f}; gradyan normu: " + "; ".join(
                f"{k} {math.sqrt(sum((p.grad.float() ** 2).sum().item() for p in ps if p.grad is not None)):.3e}" for k, ps in dn.gruplar().items()))
        opt.step()
    return dn, gunluk, time.time() - t0
```

```
  [A] adım     0: etiketsiz kenar F1 = 0.7294 (şans 0.7281)  sınıf doğruluğu = 0.0898  tanınırlık = 0.9374  [1 s]
  [A] adım 0: kayıp 0.0156; gradyan normu: Z2 (atlama + orta) 4.543e-03; Z1 (girdi) 0.000e+00; E (kenar kodlayıcı) 0.000e+00; kopya (kodlayıcı) 0.000e+00
  [A] adım 1: kayıp 0.0247; gradyan normu: Z2 (atlama + orta) 1.836e-02; Z1 (girdi) 4.998e-05; E (kenar kodlayıcı) 0.000e+00; kopya (kodlayıcı) 2.567e-04
  [A] adım 2: kayıp 0.0236; gradyan normu: Z2 (atlama + orta) 6.630e-03; Z1 (girdi) 1.397e-05; E (kenar kodlayıcı) 1.613e-08; kopya (kodlayıcı) 1.580e-04
  [A] adım    10: etiketsiz kenar F1 = 0.7262 (şans 0.7266)  sınıf doğruluğu = 0.0898  tanınırlık = 0.9359  [3 s]
  [A] adım    20: etiketsiz kenar F1 = 0.7265 (şans 0.7261)  sınıf doğruluğu = 0.0859  tanınırlık = 0.9400  [4 s]
  [A] adım    30: etiketsiz kenar F1 = 0.7271 (şans 0.7259)  sınıf doğruluğu = 0.0977  tanınırlık = 0.9339  [5 s]
  [A] adım    40: etiketsiz kenar F1 = 0.7261 (şans 0.7256)  sınıf doğruluğu = 0.0977  tanınırlık = 0.9356  [6 s]
  [A] adım    50: etiketsiz kenar F1 = 0.7273 (şans 0.7266)  sınıf doğruluğu = 0.0898  tanınırlık = 0.9415  [7 s]
  [A] adım    60: etiketsiz kenar F1 = 0.7274 (şans 0.7272)  sınıf doğruluğu = 0.1094  tanınırlık = 0.9376  [9 s]
  [A] adım    70: etiketsiz kenar F1 = 0.7311 (şans 0.7276)  sınıf doğruluğu = 0.1094  tanınırlık = 0.9408  [10 s]
  [A] adım    80: etiketsiz kenar F1 = 0.7599 (şans 0.7357)  sınıf doğruluğu = 0.1367  tanınırlık = 0.9436  [11 s]
  [A] adım    90: etiketsiz kenar F1 = 0.9050 (şans 0.7413)  sınıf doğruluğu = 0.4531  tanınırlık = 0.9279  [12 s]
  [A] adım   100: etiketsiz kenar F1 = 0.9746 (şans 0.7205)  sınıf doğruluğu = 0.7031  tanınırlık = 0.9295  [13 s]
  [A] adım   125: etiketsiz kenar F1 = 0.9925 (şans 0.7097)  sınıf doğruluğu = 0.8477  tanınırlık = 0.9551  [15 s]
  [A] adım   150: etiketsiz kenar F1 = 0.9958 (şans 0.7072)  sınıf doğruluğu = 0.8789  tanınırlık = 0.9598  [17 s]
  [A] adım   200: etiketsiz kenar F1 = 0.9978 (şans 0.7078)  sınıf doğruluğu = 0.9414  tanınırlık = 0.9703  [20 s]
  [A] adım   300: etiketsiz kenar F1 = 0.9989 (şans 0.7060)  sınıf doğruluğu = 0.9609  tanınırlık = 0.9865  [26 s]
  [A] adım   500: etiketsiz kenar F1 = 0.9992 (şans 0.7056)  sınıf doğruluğu = 0.9766  tanınırlık = 0.9891  [39 s]
  [A] adım   750: etiketsiz kenar F1 = 0.9995 (şans 0.7038)  sınıf doğruluğu = 0.9844  tanınırlık = 0.9916  [54 s]
  [A] adım  1000: etiketsiz kenar F1 = 0.9998 (şans 0.7032)  sınıf doğruluğu = 0.9844  tanınırlık = 0.9915  [69 s]
eğitim süresi 69 s (kontrol noktası değerlendirmeleri dahil)
```

**Gradyanın açılması.** Adım 0: yalnız *Z*₂ gradyan alır (norm 4,543·10⁻³); *Z*₁, *E* ve kopya tam 0. Adım 1: *Z*₁ (4,998·10⁻⁵) ve kopya (2,567·10⁻⁴) açılır; *E* hâlâ 0. Adım 2: *E* de gradyan alır (1,613·10⁻⁸). Şekil 2 ve türetme 2'nin sayısal doğrulamasıdır. *Z*₁ ve *E* normları küçüktür: ikisi de *Z*₂'nin küçük ağırlıkları üzerinden beslenir.

**Ani yakınsama.** İlk 70 adımda etiketsiz kenar F1 şans düzeyindedir (0,7262 ... 0,7311; şans ≈ 0,727); adım 80'de 0,7599, 90'da 0,9050, 100'de 0,9746, 125'te 0,9925. Sınıf doğruluğu 0,1094 → 0,1367 → 0,4531 → 0,7031 (adım 70, 80, 90, 100). Geçiş yaklaşık 30 adımda olur ve yalnız son kısım yavaşlar. Bu sırada tanınırlık 0,93-0,94 civarında kalır (taban 0,9448); geçiş penceresinde (adım 90 ve 100) 0,9279 ve 0,9295'e hafifçe iner, sonra 0,99'a çıkar. Yani üretim kalitesi bozulmadan koşul izleme birden gelir: makalenin gözlemiyle aynı biçim (Şekil 4: SD'de adım 6133; burada 80-100).

![Kenar F1, sınıf doğruluğu ve tanınırlığın eğitim adımına göre değişimi; A, B ve C modelleri](gorsel/k3-sek-03.png)

*Şekil 3. Etiketsiz üretimde koşulu izleme (sol: kenar F1; orta: sınıf doğruluğu; sağ: tanınırlık), eğitim adımı + 1 (log). A (mavi): sıfır evrişim, %50 boşaltma; B (turuncu): boşaltma yok; C (kırmızı): Gauss ilkleme. Sıçrama 80-100. adımlar arasındadır; C'de adım 0'da tanınırlık 0,65'e çöker.*

#### Ablasyonlar (bölüm 4)

Aşağıdaki çıktıda B ve C'nin yalnız seçilmiş kontrol noktaları var; tam liste `cikti/0024_cikti.txt` dosyasındadır.

```
  [B: boşaltma %0] adım     0: etiketsiz kenar F1 = 0.7294 (şans 0.7281)  sınıf doğruluğu = 0.0898  tanınırlık = 0.9374  [1 s]
  [B: boşaltma %0] adım    50: etiketsiz kenar F1 = 0.7273 (şans 0.7269)  sınıf doğruluğu = 0.0977  tanınırlık = 0.9396  [7 s]
  [B: boşaltma %0] adım    80: etiketsiz kenar F1 = 0.7358 (şans 0.7300)  sınıf doğruluğu = 0.1133  tanınırlık = 0.9330  [10 s]
  [B: boşaltma %0] adım   100: etiketsiz kenar F1 = 0.9479 (şans 0.7340)  sınıf doğruluğu = 0.6211  tanınırlık = 0.9158  [13 s]
  [B: boşaltma %0] adım   150: etiketsiz kenar F1 = 0.9962 (şans 0.7081)  sınıf doğruluğu = 0.8750  tanınırlık = 0.9552  [17 s]
  [B: boşaltma %0] adım  1000: etiketsiz kenar F1 = 0.9997 (şans 0.7033)  sınıf doğruluğu = 0.9844  tanınırlık = 0.9912  [66 s]
  [C: Gauss ilkleme] adım     0: etiketsiz kenar F1 = 0.2445 (şans 0.2416)  sınıf doğruluğu = 0.1094  tanınırlık = 0.6522  [1 s]
  [C: Gauss ilkleme] adım    50: etiketsiz kenar F1 = 0.7481 (şans 0.7256)  sınıf doğruluğu = 0.1484  tanınırlık = 0.9356  [6 s]
  [C: Gauss ilkleme] adım    80: etiketsiz kenar F1 = 0.8049 (şans 0.7290)  sınıf doğruluğu = 0.2422  tanınırlık = 0.9415  [9 s]
  [C: Gauss ilkleme] adım   100: etiketsiz kenar F1 = 0.8366 (şans 0.7299)  sınıf doğruluğu = 0.2969  tanınırlık = 0.9536  [12 s]
  [C: Gauss ilkleme] adım   150: etiketsiz kenar F1 = 0.9837 (şans 0.7093)  sınıf doğruluğu = 0.7969  tanınırlık = 0.9414  [15 s]
  [C: Gauss ilkleme] adım  1000: etiketsiz kenar F1 = 0.9992 (şans 0.7024)  sınıf doğruluğu = 0.9844  tanınırlık = 0.9896  [66 s]
```

```
süreler: B 66 s, C 66 s

model                             etiket  kenar F1  şans F1 sınıf doğr. tanınırlık   (1000 test görüntüsü, DDIM 20 adım)
A: sıfır, %50 boşaltma               yok    0.9997   0.7130      0.9760     0.9838
A: sıfır, %50 boşaltma               var    0.9997   0.7131      0.9810     0.9852
B: sıfır, %0 boşaltma                yok    0.9997   0.7131      0.9780     0.9832
B: sıfır, %0 boşaltma                var    0.9998   0.7131      0.9820     0.9856
C: Gauss ilkleme, %50                yok    0.9995   0.7123      0.9780     0.9821
C: Gauss ilkleme, %50                var    0.9995   0.7123      0.9790     0.9848
```

- **Gauss ilkleme (C).** Adım 0'da tanınırlık 0,6522 ve kenar F1 0,2445 (şansın altı): üretim bozuk. Taban korunmadı: Sezgi bölümündeki "her adımda iyi kalite" özelliği yok. Adım 10'da tanınırlık 0,9170'e toparlanır (kopya kendini düzeltir). Koşulu izleme sıçraması daha yumuşak ve daha geç: adım 100'de F1 0,8366 (A: 0,9746), adım 125'te sınıf doğruluğu 0,4805 (A: 0,8477). Sonuç aynıdır: 1000. adımda F1 0,9995 (A: 0,9997).
- **Etiket boşaltma yok (B).** Sıçrama biraz geç (adım 90'da 0,8104, A: 0,9050); son sonuç aynı: etiketsiz sınıf doğruluğu 0,9780 (A: 0,9760). Fark örnekleme hatası içindedir (*n* = 1000 için standart hata ≈ √(0,98·0,02/1000) = 0,0044). **Makalenin iki iddiası burada yeniden üretilmedi**: (i) %50 boşaltma anlamı doğrudan okumayı artırır; (ii) sıfır evrişim yerine Gauss ilkleme ControlNet'i ControlNet-lite düzeyine düşürür (Şekil 8b). Neden: 28×28 MNIST kenar haritası rakamı tam belirler; kopya 1000 adımda baştan öğrenmeyi bitirir; taban yine de donuk olduğu için "bozulan omurga" kopya içindedir ve yeniden kazanılır. SD ölçeğinde makalenin gözlemini bu derste ölçmedik.

#### Koşul ölçeği ve iki koşulun toplanması (bölüm 5)

```
 ölçek s  kenar F1 (etiketsiz)  sınıf doğr.  tanınırlık
    0.00                0.7258       0.1050      0.9448
    0.25                0.8809       0.3980      0.9275
    0.50                0.9923       0.9160      0.9697
    0.75                0.9992       0.9700      0.9825
    1.00                0.9997       0.9760      0.9838
    1.25                0.9998       0.9780      0.9846
    1.50                0.9997       0.9790      0.9846
    2.00                0.9997       0.9820      0.9846
s = 0: ControlNet'li ve ControlNet'siz örneklerin en büyük farkı 0.00e+00

iki koşulun toplanması (A'nın kenarı + farklı sınıftan B'nin kenarı; etiketsiz; 400 çift): sınıflandırıcı olasılığı
   ağırlıklar (a, b)  P(sınıf A)  P(sınıf B)   F1 (A)   F1 (B)
          (1.0, 0.0)      0.9768      0.0016   0.9994   0.6914
          (0.0, 1.0)      0.0000      0.9982   0.6929   1.0000
          (0.5, 0.5)      0.2730      0.5406   0.8609   0.8993
          (1.0, 1.0)      0.2925      0.5135   0.8725   0.9011
          (1.0, 0.5)      0.9605      0.0101   0.9959   0.7136
```

- **Ölçek.** *s* = 0: çıktı tabana bit düzeyinde eşit (fark 0,00); *s* = 0,25: kenar F1 0,8809 ama sınıf doğruluğu 0,3980; *s* = 0,5: 0,9923 ve 0,9160; *s* = 0,75: 0,9992 ve 0,9700; *s* ≥ 1 doyma. Piksel hizası (F1) ile anlam (sınıf) aynı hızda gelmez: anlam daha büyük ölçek ister. Tanınırlık *s* = 0,25'te dip yapar (0,9275), *s* ≥ 0,5'te yükselir.
- **Toplama.** Tek koşul: *P*(sınıf A) = 0,9768 (ağırlık 1,0; B için 0); yalnız B: 0,9982. İki farklı sınıftan iki kenar haritası, ağırlıklar (0,5; 0,5): *P*(*A*) = 0,2730, *P*(*B*) = 0,5406, her iki F1 ≈ 0,86-0,90. (1, 1): 0,2925 ve 0,5135. (1,0; 0,5): A baskın (0,9605), B 0,0101. Artıklar doğrusal toplanır; ağın çıktısı doğrusal değildir ve çelişen iki koşul "hayalet" rakamlar üretir (Şekil 4, son iki satır). Makale (§3.4) uyumlu koşulları (derinlik + poz) birleştirir; çelişkili koşulları değil.

![Koşul kenar haritası, taban, ölçek taraması, ablasyonlar ve iki koşulun toplanması örnekleri](gorsel/k3-sek-04.png)

*Şekil 4. Sıra sıra: görüntü, kenar koşulu, *s* = 0 (taban: rastgele rakamlar), *s* = 0,5, 1, 2, B ve C modelleri (*s* = 1), ikinci (farklı sınıftan) koşul, iki koşulun toplamı (0,5 A + 0,5 B ve 1 A + 1 B). Etiket yok; aynı `x_T` tohumu.*

#### Diffusers ile Canny ControlNet (bölüm 6)

```
def diffusers_bolumu():
    import cv2
    from PIL import Image
    from diffusers import ControlNetModel, DDIMScheduler, StableDiffusionControlNetPipeline
    baslik("6. Diffusers: Stable Diffusion 1.5 + lllyasviel/sd-controlnet-canny (512x512, fp16)")
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    cn = ControlNetModel.from_pretrained("lllyasviel/sd-controlnet-canny", torch_dtype=torch.float16)
    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        "stable-diffusion-v1-5/stable-diffusion-v1-5", controlnet=cn, torch_dtype=torch.float16, variant="fp16",
        safety_checker=None, requires_safety_checker=False).to(CIHAZ)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    print(f"yükleme süresi {time.time() - t0:.1f} s")
    nu, nc = parametre(pipe.unet.parameters()), parametre(cn.parameters())
    print(f"UNet parametresi {nu / 1e6:.1f} M; ControlNet parametresi {nc / 1e6:.1f} M (oran {nc / nu:.3f})")

    sifirlar = [(k, v) for k, v in cn.state_dict().items() if k.startswith(("controlnet_down_blocks", "controlnet_mid_block")) and k.endswith("weight")]
    print(f"eğitilmiş ControlNet'te {len(sifirlar)} sıfır evrişim (12 atlama + 1 orta): çekirdek {tuple(sifirlar[0][1].shape[2:])}; "
          f"|W| en küçük satır normu {min(v.float().abs().max().item() for _, v in sifirlar):.4f}, hepsi sıfırdan farklı: {all(v.abs().max() > 0 for _, v in sifirlar)}")
    print(f"  kondisyon kodlayıcının son evrişimi (Z1 görevi) en büyük |W| = {cn.controlnet_cond_embedding.conv_out.weight.abs().max().item():.4f}")

    # --- başlangıç eşitliği: from_unet (ControlNet'in tazelendiği hâl)
    torch.manual_seed(0)
    cn0 = ControlNetModel.from_unet(pipe.unet).to(CIHAZ, torch.float16)
    print(f"from_unet: kondisyon kodlayıcının son evrişimi en büyük |W| = {cn0.controlnet_cond_embedding.conv_out.weight.abs().max().item():.1f}; "
          f"13 sıfır evrişimin en büyük |W| = {max(v.abs().max().item() for k, v in cn0.state_dict().items() if k.startswith(('controlnet_down_blocks', 'controlnet_mid_block')) and k.endswith('weight')):.1f}")
    z = torch.randn(1, 4, 64, 64, device=CIHAZ, dtype=torch.float16)
    emb = pipe.encode_prompt("a building", CIHAZ, 1, False)[0]
    cond = torch.rand(1, 3, 512, 512, device=CIHAZ, dtype=torch.float16)
    tt = torch.tensor([500], device=CIHAZ)
    with torch.no_grad():
        dr, mr = cn0(z, tt, encoder_hidden_states=emb, controlnet_cond=cond, return_dict=False)
        e0 = pipe.unet(z, tt, encoder_hidden_states=emb).sample
        e1 = pipe.unet(z, tt, encoder_hidden_states=emb, down_block_additional_residuals=dr, mid_block_additional_residual=mr).sample
    print(f"from_unet ControlNet: 12 atlama + orta artığın en büyük |değeri| = {max([r.abs().max().item() for r in dr] + [mr.abs().max().item()]):.1f}; "
          f"UNet çıktısı artıklı ve artıksız en büyük fark = {(e1 - e0).abs().max().item():.1f}")
    del cn0, dr, mr, e0, e1
    torch.cuda.empty_cache()

    # --- çıkarım
    im = cv2.imread(str(OPENCV / "building.jpg"))
    h, w = im.shape[:2]
    s = min(h, w)
    im = im[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]
    im = cv2.resize(im, (512, 512), interpolation=cv2.INTER_AREA)
    canny = cv2.Canny(im, 100, 200)
    kanny_pil = Image.fromarray(np.stack([canny] * 3, 2))
    print(f"kaynak: asama-4/veri/opencv/building.jpg, orta kare kırpma, 512x512; Canny(100, 200): kenar oranı {(canny > 0).mean():.4f}")
    istem, neg = "a building, high quality, detailed", "low quality, blurry"
    sonuc = {}
    for ad, ist, olcek, gs in [("s = 0.0", istem, 0.0, 7.5), ("s = 0.5", istem, 0.5, 7.5), ("s = 1.0", istem, 1.0, 7.5),
                               ("s = 1.5", istem, 1.5, 7.5), ("istemsiz, s = 1.0", "", 1.0, 7.5), ("istemsiz, s = 1.0, w/o CFG", "", 1.0, 1.0)]:
        gen = torch.Generator(device=CIHAZ).manual_seed(0)
        tt0 = time.time()
        out = pipe(ist, image=kanny_pil, num_inference_steps=20, guidance_scale=gs, controlnet_conditioning_scale=olcek,
                   negative_prompt=neg if ist else None, generator=gen).images[0]
        torch.cuda.synchronize()
        sure = time.time() - tt0
        arr = np.array(out)
        f1 = canny_f1(cv2.Canny(cv2.cvtColor(arr, cv2.COLOR_RGB2BGR), 100, 200), canny)
        sonuc[ad] = (arr, f1)
        print(f"  {ad:28s} guidance {gs}: Canny F1 (2 piksel hoşgörü) = {f1:.4f}  süre {sure:.1f} s")
    print(f"tepe GPU belleği {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GB")
```

```
yükleme süresi 9.4 s
UNet parametresi 859.5 M; ControlNet parametresi 361.3 M (oran 0.420)
eğitilmiş ControlNet'te 13 sıfır evrişim (12 atlama + 1 orta): çekirdek (1, 1); |W| en küçük satır normu 0.0268, hepsi sıfırdan farklı: True
  kondisyon kodlayıcının son evrişimi (Z1 görevi) en büyük |W| = 0.0428
from_unet: kondisyon kodlayıcının son evrişimi en büyük |W| = 0.0; 13 sıfır evrişimin en büyük |W| = 0.0
from_unet ControlNet: 12 atlama + orta artığın en büyük |değeri| = 0.0; UNet çıktısı artıklı ve artıksız en büyük fark = 0.0
kaynak: asama-4/veri/opencv/building.jpg, orta kare kırpma, 512x512; Canny(100, 200): kenar oranı 0.0986
  s = 0.0                      guidance 7.5: Canny F1 (2 piksel hoşgörü) = 0.5740  süre 3.0 s
  s = 0.5                      guidance 7.5: Canny F1 (2 piksel hoşgörü) = 0.6708  süre 2.1 s
  s = 1.0                      guidance 7.5: Canny F1 (2 piksel hoşgörü) = 0.8335  süre 2.1 s
  s = 1.5                      guidance 7.5: Canny F1 (2 piksel hoşgörü) = 0.8917  süre 1.8 s
  istemsiz, s = 1.0            guidance 7.5: Canny F1 (2 piksel hoşgörü) = 0.8779  süre 1.8 s
  istemsiz, s = 1.0, w/o CFG   guidance 1.0: Canny F1 (2 piksel hoşgörü) = 0.8787  süre 1.3 s
tepe GPU belleği 3.78 GB
```

- **Boyut.** SD 1.5 U-Net'i 859,5 M, ControlNet 361,3 M parametre (oran 0,420): kopya yalnız kodlayıcı ve orta blok olduğu için U-Net'in yarısından azdır. 13 sıfır evrişim (12 atlama + orta) 1×1'dir; eğitilmiş ağda hiçbiri sıfır değildir (her birinde en büyük |*W*| değeri en az 0,0268; çıktıdaki "en küçük satır normu" etiketi bu en küçük en-büyük-|*W*| demektir). Parametre sayıları 13 evrişimde 11 479 680 (ağırlık + sapma, Alıştırma 2).
- **Başlangıç eşitliği, SD ölçeğinde.** `ControlNetModel.from_unet` ile yeni kurulan ControlNet'te kondisyon kodlayıcısının son evrişimi ve 13 sıfır evrişim tam 0; 12 atlama + orta artığın en büyük mutlak değeri 0; U-Net çıktısı artıklı ve artıksız aynı (fark 0). (2)-(3) denklemlerinin SD'de doğrulaması budur.
- **Ölçek.** Aynı tohum ve istemle Canny F1 (2 piksel hoşgörü): *s* = 0: 0,5740; 0,5: 0,6708; 1,0: 0,8335; 1,5: 0,8917. Tek tohum, tek görüntü; sıralama MNIST'tekiyle uyumlu (monoton). *s* = 0 değeri "koşula uyma" tabanıdır (Canny yoğun olduğu için sıfır değil).
- **İstemsiz.** Boş istem, *s* = 1: 0,8779 (CFG *β* = 7,5) ve 0,8787 (CFG yok, *β* = 1). Tek örnekte iki ayar ayırt edilemez. Neden: Diffusers'ın varsayılanında (`guess_mode=False`) ControlNet artıkları hem koşullu hem koşulsuz kola eklenir; boş istemde bu, makalenin "ikisine de ekle" durumudur (Şekil 5b) ve CFG farkı koşul bilgisini taşımaz. Makalenin Şekil 5'teki CFG sorunu niteldir (görsel) ve burada ölçülmedi. Burada ControlNet sadakatini belirleyen *s*'dir, `guidance_scale` değil.
- **CFG yazımı.** Diffusers `guidance_scale=7.5` makalenin `β_cfg`'idir; Ders 6.3'ün *w*'si 6,5'tir (*β* = 1 + *w*).
- **Maliyet.** 512×512, 20 DDIM adımı, fp16: görüntü başına yaklaşık 1,3-3,0 saniye (ilk çağrı ısınma); tepe bellek 3,78 GB.

![Canny koşulu, koşul ölçeği 0, 0,5, 1,0, 1,5 ve istemsiz üretimler](gorsel/k3-sek-05.png)

*Şekil 5. Soldan sağa: Canny koşulu (building.jpg, orta kare kırpma), *s* = 0 (koşulsuz SD), 0,5, 1,0, 1,5 (istemli), istemsiz *s* = 1 (CFG 7,5 ve CFG yok). Her panelin başlığında Canny F1.*

#### Yorum

- **Kanıtlananlar.** (2)-(3) iki ölçekte kesin: MNIST U-Net'inde fark 0, SD'de fark 0. Gradyan hesabı (türetme 2) ve katman katman açılma ölçüldü (adım 0, 1, 2). Ani yakınsama biçimi görüldü (80-100. adımlar). Ölçek tabana sürekli bir köprüdür (*s* = 0 bit eşit). Çoklu koşul toplaması çalışır ama çelişkide bozulur.
- **Kanıtlanmayanlar.** %50 boşaltmanın ve sıfır evrişimin faydası, bu küçük görevde ölçülmedi (A, B, C aynı noktaya varıyor). Ani yakınsamanın adım sayısı (80-100) bu görev ve bu *η* için; SD'deki 6133'le karşılaştırılamaz. Tek tohum.
- **Eksikler.** Gerçek Canny kenar çıkarıcı (ince-leştirme, histerezis) yerine Sobel eşiği; kenarın tek bir türü; FID ve CLIP skoru yok; CFG-RW uygulanmadı; T2I-Adapter, IP-Adapter ve DiT ControlNet çalıştırılmadı.

### Sık yapılan hatalar

**Hata 1: Sıfır yerine rastgele ilkleme.** Belirti: eğitimin başında çıktı bozulur ve "taban korunur" garantisi kalmaz. Neden: Gauss ilklemeli *Z* çıktıya `Z(F_c (…))` ekler. Kodda std 0,1 için en büyük `|ε_c − ε| = 1,33`, ortalama göreli fark 0,191; eğitimin 0. adımında tanınırlık 0,6522 (sıfır ilklemeli: 0,9374), kenar F1 0,2445. Düzeltme: ağırlık ve sapma sıfır; başlangıç eşitliği testini (çıktı 2) eğitimden önce çalıştır.

**Hata 2: Adım 0'daki sıfır gradyanı hata sanmak.** Belirti: ilk adımda *Z*₁, *E* ve kopyanın gradyan normu tam 0; "kopya öğrenmiyor" sonucuna varılır, ilkleme değiştirilir. Neden: `∂L/∂F_c = Z_2^T g = 0` (türetme 2). Kodda adım 0: *Z*₂ 4,543·10⁻³, diğerleri 0; adım 1: kopya 2,567·10⁻⁴; adım 2: *E* 1,613·10⁻⁸. Düzeltme: gradyanı en az üç adım izle; ilk adım hükmü verme. Gerçek hata, *Z*₂'nin *girdisinin* sıfır olduğu bir düzendir (*x*'in kopyaya verilmemesi, iki ardışık sıfır katman): o zaman hiçbir adımda açılmaz.

**Hata 3: Tabanı gerçekten dondurmamak.** Belirti: *s* = 0 çıktısı eğitim sonunda eğitimden önceki tabana eşit değildir; taban kaybolur (felaket unutma) ve bellek artar. Neden: optimizeri tüm parametrelerle kurmak ya da kilitli kodlayıcıda gradyan hesaplamak. Düzeltme: taban `requires_grad_(False)`, kilitli kodlayıcı `no_grad` içinde (`ileri_taban`). Test: *s* = 0 için ControlNet'li ve ControlNet'siz çıktı farkı (kodda 0,00). Test yalnızca taban gerçekten donuksa anlamlıdır.

**Hata 4: Şans düzeyini bilmemek.** Belirti: "kenar F1 0,73, ControlNet çalışıyor" yargısı. Neden: kenar haritaları yoğun ve ölçüt 1 piksel hoşgörülüdür; ControlNet'siz üretim bile 0,7258 alır (şans 0,7231, başka örneğin kenarıyla). Düzeltme: ölçütün tabanını (başka örnek, *s* = 0) yaz; yorum bu farkla yapılır. SD'de aynı: *s* = 0 0,5740.

**Hata 5: Çelişen koşulları toplamak.** Belirti: "iki ControlNet'i toplamak ek ağırlık gerektirmez" cümlesini her koşul çiftine uygulamak; çıktı iki koşuldan biri değil, hayalet bir karışımdır. Kodda iki farklı rakamın kenarı (0,5 + 0,5): *P*(*A*) = 0,2730, *P*(*B*) = 0,5406 (toplam 0,81); (1, 1) için 0,2925 ve 0,5135. Neden: artıklar doğrusal toplanır, ağ doğrusal değildir; çelişen koşul eğitimde görülmedi. Düzeltme: uyumlu koşullar (poz + derinlik) seç; ağırlıkları *s*ₖ ile ayarla; birinin baskın olmasını istiyorsan (1; 0,5) gibi.

**Hata 6: Koşul ölçeğini CFG ölçeğiyle karıştırmak.** Belirti: sadakat düşük, "guidance'ı artırayım" denir (ya da tersi). Neden: iki ayrı düğme. SD'de Canny F1: *s* = 0,5: 0,6708; 1,0: 0,8335; 1,5: 0,8917. CFG 7,5 ve 1,0 (boş istem, *s* = 1): 0,8779 ve 0,8787. Ayrıca Diffusers `guidance_scale=7.5` *β* = 1 + *w*'dir: Ders 6.3'ün *w*'si 6,5. Düzeltme: sadakat için *s*, istem uyumu için CFG; ikisini ayrı tara.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Skaler ControlNet bloğu: `w = w_c = 2`, *x* = 1,5, *c* = 0,8, *y*\* = 4, başlangıçta *a* = *β*₁ = *b* = *β*₂ = 0. Adım 0'da ∂*L*/∂*a* ve ∂*L*/∂*b* kaçtır?

a) ∂*L*/∂*a* = −6, ∂*L*/∂*b* = 0

b) ∂*L*/∂*a* = 0, ∂*L*/∂*b* = −6

c) İkisi de 0

d) İkisi de −6

**Soru 2.** Ders 6.3 U-Net'i kanalları (32, 64, 128), her çözünürlükte 2 blok. ControlNet'in 6 atlama ve orta blok için *Z*₂ 1×1 sıfır evrişimlerinin toplam parametre sayısı (ağırlık + sapma) kaçtır?

a) 59 968

b) 59 392

c) 43 456

d) 61 024

**Soru 3.** Diffusers `guidance_scale=7.5`. Makalenin yazımında `ε_prd = ε_uc + β_cfg (ε_c − ε_uc)`. Ders 6.3'ün ε̃ = (1 + *w*)ε*c* − *w* ε∅ yazımında *w* kaçtır?

a) 6,5

b) 7,5

c) 8,5

d) 0,133

**Soru 4.** Sıfır ilklemeli ControlNet'te ilk güncellemeden sonra (adım 1) hangi parçalar sıfırdan farklı gradyan alır? (Çıktı 3: *Z*₂ 1,836·10⁻², *Z*₁ 4,998·10⁻⁵, *E* 0, kopya 2,567·10⁻⁴.)

a) Yalnız *Z*₂

b) *Z*₂, *Z*₁ ve kopya; kenar kodlayıcı *E* henüz değil

c) Hepsi, *E* dahil

d) Yalnız *E* ve kopya

**Soru 5.** Koşul ölçeği taraması (A modeli, etiketsiz): *s* = 0,25 için kenar F1 0,8809, sınıf doğruluğu 0,3980; *s* = 0,5 için 0,9923 ve 0,9160. En doğru yorum hangisidir?

a) *s* etkisizdir; fark tohumdandır

b) *s* arttıkça tanınırlık her zaman artar

c) Piksel hizası (F1) küçük ölçekte yakalanır; anlamın (sınıfın) okunması daha büyük ölçek ister

d) *s* = 0,5 yeterlidir; *s* > 0,5 görüntüyü bozar

### Kendin yap

1. **Küçük adım boyu.** Elle örneği (`w = w_c = 2`, *x* = 1,5, *c* = 0,8, *y*\* = 4) *η* = 0,02 ile 2 adım hesapla. Adım 1'de ∂*L*/∂*a*, ∂*L*/∂*β*₁, `∂L/∂w_c` kaçtır? **Cevap:**  Adım 0: `y_c = 3`, *g* = −2, ∂*L*/∂*b* = −6, ∂*L*/∂*β*₂ = −2; *b* = 0,12, *β*₂ = 0,04. Adım 1: `y_c = 3 + 0,12·3 + 0,04 = 3,4`; *g* = 2(3,4 − 4) = −1,2. `∂L/∂a = g b w_cc = −1,2·0,12·2·0,8 = −0,2304`; ∂*L*/∂*β*₁ = −1,2·0,12·2 = −0,288; `∂L/∂w_c = −1,2·0,12·1,5 = −0,216`. Üçü de sıfırdan farklı ve küçük: *b* küçük olduğu için. *η* = 0,1'deki "b tam sıfıra döner" olayı burada yok (bu sayılar dersin kod çıktısında değil, ayrı bir CPU hesabıyla doğrulandı).
2. **SD'de sıfır evrişim parametreleri.** SD 1.5 Canny ControlNet'inin 13 sıfır evrişimi: 12 atlama için kanallar 4×320, 3×640, 5×1280; orta blok 1280. Toplam parametre sayısı (ağırlık + sapma)? Eğitilebilir 361,3 M'nin yüzde kaçı? **Cevap:**  1×1 evrişim *c*² + *c*: 320 → 102 720; 640 → 410 240; 1280 → 1 639 680. Toplam: 4·102 720 + 3·410 240 + 6·1 639 680 = 410 880 + 1 230 720 + 9 838 080 = 11 479 680 (orta blok dahil 6 tane 1280'lik). Yüzde: 11,48/361,3 = %3,18. Kontrol: eğitilmiş ağın safetensors başlığındaki 26 tensörün (13 ağırlık + 13 sapma) eleman sayıları toplamı 11 479 680. Yani ControlNet parametrelerinin yaklaşık %96,8'i sıfır evrişim dışındadır (kopya ve koşul kodlayıcı).
3. **Toplama ve CFG-RW.** Bir atlama bağlantısında kilitli özellik *F* = 1,0; iki ControlNet'in artıkları *r*₁ = 0,5, *r*₂ = −0,2; ağırlıklar *s*₁ = 1,0, *s*₂ = 0,6. (a) Toplam. (b) CFG-RW: bu bağlantının bloğu *h* = 32 ise çarpan *w*ᵢ kaçtır? (c) `β_cfg = 7,5` için Ders 6.3'ün *w*'si? **Cevap:**  (a) *F* + *s*₁*r*₁ + *s*₂*r*₂ = 1,0 + 0,5 − 0,12 = 1,38. (b) *w*ᵢ = 64/*h*ᵢ = 64/32 = 2 (*h* = 8: 8; *h* = 16: 4; *h* = 64: 1). (c) `w = β_cfg − 1 = 6,5`.

**Medium yazısı fikri.** Başlık: "Büyük bir difüzyon modeline kontrol eklemek: ControlNet neden sıfırla başlar?". Üç şekil: (1) Şekil 1 gibi blok ve iki sıfır evrişim; (2) gradyanın adım 0-1-2'de açılması (Şekil 2) ve elle skaler örnek; (3) Şekil 3'teki ani yakınsama eğrisi (80-100. adımlar) ile Gauss ilklemenin başlangıç çöküşü.

## Konu 4: LoRA ile üretken modelde ince ayar

### Önce hatırla

Ön koşul: Ders 6.5; ayrıca Ders 6.5, Konu 3 ve Aşama 1 Ders 6.1. Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 ([Konu 3](0024-controlnet.html)): 1×1 sıfır evrişimde *W* = 0 iken ∂*L*/∂*W*, ∂*L*/∂*b* ve ∂*L*/∂*x* hangileri sıfırdır? Bir SGD adımından sonra ne değişir?

**Soru 2.** Soru 2 ([Ders 6.5](0020-dit-yama-tokenlari-kosullandirma.html)): DiT bloğunda hangi doğrusal katmanlar vardır? adaLN-Zero bloğu başlangıçta neden kimliktir?

**Soru 3.** Soru 3 ([Aşama 1, Ders 6.1](../../asama-1/lessons/0002-ozayrisim-svd-dusuk-rutbe.html)): *B* ∈ ℝ*d*×*r* ve *A* ∈ ℝ*r*×*k* için rank(*BA*) en çok kaçtır? *BA*'nın tam matrise göre parametre oranı nedir?

### Neden gerekli

Önceden eğitilmiş bir difüzyon modelini yeni bir kavrama (bir kişi, bir ürün, bir stil, bu derste yeni bir rakam sınıfı) uyarlamak istiyorsun. Elinde birkaç görüntü var. Tam ince ayar üç şey ister (2106.09685 §1, §4.2):

- **Bellek.** Adam ile fp32 eğitimde her parametre için ağırlık, gradyan, *m* ve *v*: 16 bayt. DiT-XL/2 (673 694 240 parametre) için 10,04 GiB. Dikkat katmanlarına *r* = 16 LoRA ile (donuk ağırlık fp32) 2,56 GiB: oran 3,93. Makale GPT-3 175B'de eğitim belleğinin 1,2 TB'tan 350 GB'a indiğini bildirir (§4.2).
- **Depolama.** Her uyarlama ayrı bir tam model kopyasıdır. Stable Diffusion 1.5'in U-Net'i 859 520 964 parametredir; dikkat katmanlarına *r* = 4 LoRA yalnız 797 184 parametre (%0,093) ekler. fp16 dosyası 1,6 MB. Makale GPT-3'te *r* = 4 ve `W_q, W_v` ile kontrol noktasının 350 GB'tan 35 MB'a, yaklaşık 10 000 kat indiğini yazar.
- **Unutma ve aşırı öğrenme.** Birkaç görüntüyle tüm ağırlıkları oynatmak modelin eski yeteneklerini bozar (Konu 3'te gördüğün felaket unutma) ve eğitim görüntülerini ezberletir.

LoRA'nın cevabı: *W*₀'ı dondur, güncellemeyi Δ*W* = *BA* düşük ranklı çarpımı olarak öğren. Başlangıçta *B* = 0: çıktı değişmez, taban korunur. Bitince *W*₀ + Δ*W*'yi tek matrise katarsın: çıkarımda ek gecikme yoktur. Bu ders bunu üç katmanda gösterir: türetme (elle, otogradla), sıfırdan LoRA katmanı (başlangıç ve merge eşitliği testleri) ve Ders 6.5'in DiT'ine yeni bir sınıf öğretme deneyleri.

### Sezgi

Bir orkestra şefi hazır bir senfoni kaydını (*W*₀) bozmadan yeni bir çalış biçimi öğretmek istiyor. Tüm orkestranın notalarını yeniden yazmak yerine yalnız küçük bir "düzeltme defteri" tutar: her katman için iki ince matris. Defter başta boştur (*B* = 0); kayıt aynen çalar. Eğitim defteri doldurur. İstersen deftere bir katsayı çarparsın (*s*) ve düzeltmeyi hafif ya da güçlü uygularsın; ya da defteri kayda işleyip tek dosya yaparsın.

![LoRA katmanı: x girdisi donuk W0 ve eğitilebilir A, B dallarından geçer; B çıktısı alfa bölü r ile ölçeklenip W0 x ile toplanır; sağda birleştirme](gorsel/k4-sek-01.png)

*Şekil 1. LoRA katmanı (2106.09685 Şekil 1, (3)). Eğitimde *x* iki yoldan geçer: donuk *W*₀ ve düşük ranklı *B*(*Ax*). İkisinin çıktısı toplanır; ikinci yol *α*/*r* ile ölçeklenir. Çıkarımda iki yol tek *W* = *W*₀ + (*α*/*r*)*BA* matrisine katılır.*

**İki ayrıntı.** (i) *B* = 0 ve *A* rastgele: Δ*W* = 0, ama *A* bir *rastgele altuzay* seçmiş olur; *B* bu altuzaya hangi çıktı yönünün yazılacağını öğrenir. (ii) İkisini birden sıfırlarsan eğitim başlamaz (gradyan ikisinde de sıfır); bu yüzden biri rastgele, biri sıfırdır (makale §4.1).

![Elle örnekte gradyanın açılması: adım 0'da yalnız B gradyan alır; adım 1'de A da alır](gorsel/k4-sek-02.png)

*Şekil 2. *B* = 0 ilklemesinde gradyanın açılması. Adım 0'da yalnız *B* gradyan alır (∂*L*/∂*A* = *sB*ᵀ*g* *x*ᵀ = 0). *B* güncellenince *A*'nın gradyanı sıfırdan farklı olur. Konu 3'teki sıfır evrişimin iki çarpanlı biçimidir.*

### Matematik: adım adım

**Gösterim ve kaynak.** Kaynak: Hu ve ark., *LoRA: Low-Rank Adaptation of Large Language Models* (2106.09685; ICLR 2022). Denklem numaraları makaledendir: (1) tam ince ayar amacı, (2) parametrelenmiş amaç, (3) LoRA ileri geçişi. Makale dil modelleri içindir; ilkeler "her yoğun katmana" geçerlidir (§4). Gradyan türetmesi bu derste tam yazılır (makale vermez; dil modellerindeki kullanımı ve rank analizi [Aşama 7, Ders 6.5](../../asama-7/lessons/0019-lora-turetmesi.html)'dadır). Bu bölümde *W*0 ∈ ℝ*d*×*k* donuk ağırlık, *x* ∈ ℝ*k* girdi, *h* ∈ ℝ*d* çıktı, *B* ∈ ℝ*d*×*r*, *A* ∈ ℝ*r*×*k*, *s* = *α*/*r*, *g* = ∂*L*/∂*h*, *u* = *Ax* ∈ ℝ*r*.

#### 1. Tam ince ayar: neden pahalı (§1, (1)-(2))

![Türetme kartı: 1. Tam ince ayar: neden pahalı (§1, (1)-(2))](gorsel/k4-tur-01.png)

*Türetme kartı: Tam ince ayar: neden pahalı (§1, (1)-(2)) (adımlar numaralı).*

#### 2. Düşük ranklı güncelleme (§4.1, (3))

![Türetme kartı: 2. Düşük ranklı güncelleme (§4.1, (3))](gorsel/k4-tur-02.png)

*Türetme kartı: Düşük ranklı güncelleme (§4.1, (3)) (adımlar numaralı).*

#### 3. İlkleme: *B* = 0, *α*/*r* ölçeği (§4.1)

![Türetme kartı: 3. İlkleme: B = 0, α/r ölçeği (§4.1)](gorsel/k4-tur-03.png)

*Türetme kartı: İlkleme: B = 0, α/r ölçeği (§4.1) (adımlar numaralı).*

#### 4. Gradyan türetmesi: neden *B* = 0 iken eğitim başlar

Makale bunu tartışmaz; türetme bu dersindir. Tek örnek, skaler kayıp *L*(*h*), *h* = *W*₀*x* + *sB*(*Ax*).

![Türetme kartı: 4. Gradyan türetmesi: neden B = 0 iken eğitim başlar](gorsel/k4-tur-04.png)

*Türetme kartı: Gradyan türetmesi: neden B = 0 iken eğitim başlar (adımlar numaralı).*

#### 5. İlk adım: tam gradyanın rastgele altuzaya izdüşümü

![Türetme kartı: 5. İlk adım: tam gradyanın rastgele altuzaya izdüşümü](gorsel/k4-tur-05.png)

*Türetme kartı: İlk adım: tam gradyanın rastgele altuzaya izdüşümü (adımlar numaralı).*

#### 6. *α*, *r* ve öğrenme oranı (Adam)

![Türetme kartı: 6. α, r ve öğrenme oranı (Adam)](gorsel/k4-tur-06.png)

*Türetme kartı: α, r ve öğrenme oranı (Adam) (adımlar numaralı).*

#### 7. Hangi katmanlar? Parametre sayısı (§4.2, §7.1)

![Türetme kartı: 7. Hangi katmanlar? Parametre sayısı (§4.2, §7.1)](gorsel/k4-tur-07.png)

*Türetme kartı: Hangi katmanlar? Parametre sayısı (§4.2, §7.1) (adımlar numaralı).*

#### 8. Merge, ölçekle karıştırma, birden çok LoRA (§4.1 "ek gecikme yok")

![Türetme kartı: 8. Merge, ölçekle karıştırma, birden çok LoRA (§4.1 "ek gecikme yok")](gorsel/k4-tur-08.png)

*Türetme kartı: Merge, ölçekle karıştırma, birden çok LoRA (§4.1 "ek gecikme yok") (adımlar numaralı).*

#### 9. DreamBooth, metinsel ters çevirme ve öncül koruma

DreamBooth (Ruiz ve ark., 2022) ve metinsel ters çevirme (Gal ve ark., 2022) bu dersin kaynak notunda yoktur; denklem ve sayfa numarası verilmez. Aşağıdaki biçim, fikirlerin bu dersteki sınıf koşullu modele uyarlanmış, kendi hesabımızdır.

![Türetme kartı: 9. DreamBooth, metinsel ters çevirme ve öncül koruma](gorsel/k4-tur-09.png)

*Türetme kartı: DreamBooth, metinsel ters çevirme ve öncül koruma (adımlar numaralı).*

#### 10. Aşırı öğrenme ölçütleri

![Türetme kartı: 10. Aşırı öğrenme ölçütleri](gorsel/k4-tur-10.png)

*Türetme kartı: Aşırı öğrenme ölçütleri (adımlar numaralı).*

#### 11. Diffusers ve PEFT akışı

![Türetme kartı: 11. Diffusers ve PEFT akışı](gorsel/k4-tur-11.png)

*Türetme kartı: Diffusers ve PEFT akışı (adımlar numaralı).*

### Elle örnek

Her ara sayı kodun 1. ve 2. bölümünde yazdırılır (çıktı 1 ve 2). Tek katman: *W*0 = `[[1, 2, 0], [0, 1, −1]]`, *x* = (1; 0,5; 2), hedef *y*\* = (3; 0), *r* = 1, *α* = 2 (*s* = 2), *A* = (0,5; − 1; 0,25), *B* = (0; 0)ᵀ. Kayıp *L* = 1/2‖*h* − *y*\*‖², SGD *η* = 0,1.

![Türetme kartı: ](gorsel/k4-tur-12.png)

*Türetme kartı:  (adımlar numaralı).*

### Kod

Dosya: `asama-6/kod/0025_lora_dit.py`. Tohum sabit. GPU kuralı: `gpu_calistir.py` ile. Tam çalıştırma 716 saniye sürdü (aynı anda başka derslerin işleri koşuyordu; makine yüklüydü); tepe GPU belleği ön eğitim ve deneylerde 1,63 GB. Bölüm 11 (bellek ölçümü, tepe 4,83 GiB) ayrıca çalıştırıldı (`LORA_YALNIZ_BELLEK=1`) ve çıktısı `cikti/0025_cikti.txt` içinde 11. bölümün yerine konuldu. İlk bellek çalıştırması, önceki yapılandırmanın hesap grafı bellekte kaldığı için sonraki yapılandırmaları şişirdi (LoRA r=4: 3,29 GiB, r=16: 2,35 GiB: tutarsız); `bellek_olc` bu yüzden ayrı işleve alındı ve bölüm yeniden çalıştırıldı.

```
asama-5/.venv-gpu/Scripts/python.exe araclar/gpu_calistir.py asama-5/.venv-gpu/Scripts/python.exe -X utf8 asama-6/kod/0025_lora_dit.py > asama-6/kod/cikti/0025_cikti.txt
```

**Ortam.** Taban: Ders 6.5'in DiT'i (adaLN-Zero, *d* = 128, 4 blok, *p* = 1, 16 boyutlu gizil = 1×4×4, Ders 6.4'ün MNIST VAE'si), `d20.egit_dit` ile Ders 6.5'teki tarifle (1500 adım, batch 2048, flow matching) eğitilir; **yalnız 0-7 rakamlarıyla**. 8 ve 9 yeni sınıftır: gömme satırı hiç eğitilmemiş (‖*e*₉‖ = 0,219; eğitilmiş ‖*e*₃‖ = 1,083). Uyarlama: *n* = 32 gerçek 9 görüntüsü, 300 adım, batch 32, AdamW (LoRA lr 10⁻³, gömme lr 10⁻², tam ince ayar lr 10⁻⁴), *α* = *r*. Ölçütler (etiket 9, 1000 örnek, Euler 20 adım, yönlendirme yok): *FID(9)* (Ders 6.1'in sınıflandırıcı öznitelikleri; referans: eğitim kümesinin tüm 9'ları), *tutarlılık(9)* (sınıflandırıcı argmax = 9), *tutarlılık(0-7)* ve *sapma(0-7)* (aynı gürültüyle taban çıktısından göreli kare uzaklık). Taban: gerçek 1000 test 9'unun FID'i 3,55 (alt sınır); taban modelin etiket 9 çıktısının FID'i 861,51, tutarlılığı 0,069.

**Bölümler.**

1. Elle örnek: *r* = 1 LoRA, gradyan açılması, (6), *α* ve Adam.
2. Sayılar: parametre sayısı (GPT-3, DiT, SD 1.5), bellek formülü, küçük diffusers UNet'ine `add_adapter`.
3. Ön eğitim (yalnız 0-7).
4. Testler: başlangıç eşitliği, merge eşitliği, PEFT ile eşitlik.
5. E1 yöntem karşılaştırması; E2 rank; 6b Δ*W* spektrumu; E3 veri ve ezber; E4 öncül koruma; E5 ölçek; E6 iki LoRA.
6. Bellek ölçümü ve şekiller.

#### LoRA katmanı (sıfırdan)

```
class LoRALinear(nn.Module):
    """h = W0 x + b + s (alpha/r) B (A x); W0 donuk; A: (r, k) kaiming-uniform (a = sqrt 5), B: (d, r) sıfır."""

    def __init__(self, taban: nn.Linear, r: int, alpha: float):
        super().__init__()
        self.taban = taban
        for q in self.taban.parameters():
            q.requires_grad_(False)
        self.r, self.alpha = r, alpha
        self.A = nn.Parameter(torch.empty(r, taban.in_features, dtype=taban.weight.dtype, device=taban.weight.device))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.B = nn.Parameter(torch.zeros(taban.out_features, r, dtype=taban.weight.dtype, device=taban.weight.device))
        self.s = 1.0                                    # çıkarımda karıştırma ölçeği (eğitimde 1)

    @property
    def olcek(self):
        return self.alpha / self.r

    def delta(self):
        return self.olcek * (self.B @ self.A)

    def forward(self, x):
        return self.taban(x) + self.s * self.olcek * F.linear(F.linear(x, self.A), self.B)


def lora_ekle(model, hedefler, r, alpha=None):
    """Adı 'bloklar.' ile başlayan ve hedeflerden biriyle biten her nn.Linear'ı LoRALinear ile değiştirir."""
    alpha = float(r if alpha is None else alpha)
    for ad, mod in list(model.named_modules()):
        if isinstance(mod, nn.Linear) and ad.startswith("bloklar.") and any(ad.endswith(h) for h in hedefler):
            ana, _, son = ad.rpartition(".")
            setattr(model.get_submodule(ana), son, LoRALinear(mod, r, alpha))
    return model
```

*A* `kaiming_uniform_(a=√5)`, *B* sıfır. `s` yalnız çıkarımda karıştırma ölçeğidir (eğitimde 1). Taban doğrusal katman `self.taban` içinde donuk kalır.

```
def birlestir(model, olcek=1.0):
    """W = W0 + olcek (alpha/r) B A; LoRALinear'ları düz nn.Linear'a çevirip kopya döndürür."""
    k = copy.deepcopy(model)
    for ad, m in lora_modulleri(k):
        lin = nn.Linear(m.taban.in_features, m.taban.out_features).to(m.taban.weight.device, m.taban.weight.dtype)
        with torch.no_grad():
            lin.weight.copy_(m.taban.weight + olcek * m.delta())
            lin.bias.copy_(m.taban.bias)
        ana, _, son = ad.rpartition(".")
        setattr(k.get_submodule(ana), son, lin)
    return k


def coklu_birlestir(taban, lora_listesi):
    """lora_listesi: [(lora_model, sinif_indeksi, olcek)]; W = W0 + sum_i s_i dW_i; gömme satırı sınıfından alınır."""
    k = copy.deepcopy(taban)
    mod = dict(k.named_modules())
    for lm, sinif, olcek in lora_listesi:
        for ad, d in delta_sozluk(lm).items():
            with torch.no_grad():
                mod[ad].weight.add_(olcek * d)
        with torch.no_grad():
            k.y_gom.weight[sinif] = lm.y_gom.weight[sinif]
    return k
```

İki işlev aynı şeyi yapar: *W* = *W*₀ + *λ* (*α*/*r*)*BA* ve çoklu durumda *W* = *W*₀ + Σᵢ *λ*ᵢΔ*W*ᵢ (gömme satırı sınıfına göre alınır).

#### Elle örnek ve *α* (bölüm 1)

```
def elle():
    baslik("1. Elle örnek (CPU, float64)")
    f64 = torch.float64
    W0 = torch.tensor([[1.0, 2.0, 0.0], [0.0, 1.0, -1.0]], dtype=f64)
    x = torch.tensor([1.0, 0.5, 2.0], dtype=f64)
    ys = torch.tensor([3.0, 0.0], dtype=f64)
    A = torch.tensor([[0.5, -1.0, 0.25]], dtype=f64)
    B = torch.zeros(2, 1, dtype=f64)
    r, alpha, eta = 1, 2.0, 0.1
    s = alpha / r
    print("(a) W0 = [[1, 2, 0], [0, 1, -1]], x = [1, 0.5, 2], hedef y* = [3, 0]; r = 1, alpha = 2, s = alpha/r = 2")
    print("    A = [[0.5, -1, 0.25]] (verilen ilk değer), B = 0; L = 1/2 ||h - y*||^2; SGD eta = 0.1")
    print(f"    W0 x = {(W0 @ x).tolist()};  u = A x = {(A @ x).tolist()[0]:.4f}")
    for adim in range(3):
        A.requires_grad_(True)
        B.requires_grad_(True)
        h = W0 @ x + s * (B @ (A @ x))
        L = 0.5 * ((h - ys) ** 2).sum()
        L.backward()
        g = (h - ys).detach()
        u = (A @ x).detach()
        dB_el = s * g[:, None] * u[None, :]
        dA_el = s * (B.detach().T @ g)[:, None] * x[None, :]
        print(f"  adım {adim}: B = {[round(v, 4) for v in B.detach().flatten().tolist()]}  A = {[round(v, 4) for v in A.detach().flatten().tolist()]}")
        print(f"    h = {[round(v, 4) for v in h.detach().tolist()]}  g = h - y* = {[round(v, 4) for v in g.tolist()]}  L = {L.item():.4f}")
        print(f"    dL/dB = s g u^T = {[round(v, 4) for v in B.grad.flatten().tolist()]}  (elle: {[round(v, 4) for v in dB_el.flatten().tolist()]})")
        print(f"    dL/dA = s B^T g x^T = {[round(v, 4) for v in A.grad.flatten().tolist()]}  (elle: {[round(v, 4) for v in dA_el.flatten().tolist()]})")
        print(f"    otograd - elle en büyük fark: {max((B.grad - dB_el).abs().max().item(), (A.grad - dA_el).abs().max().item()):.2e}")
        with torch.no_grad():
            A_yeni, B_yeni = A - eta * A.grad, B - eta * B.grad
        A, B = A_yeni.detach(), B_yeni.detach()
        if adim == 0:
            G0 = g[:, None] * x[None, :]                       # tam ince ayarın gradyanı dL/dW = g x^T
            dW1 = s * (B @ A)
            dW1_f = -eta * s ** 2 * (G0 @ A.T @ A)
            print(f"    adım 0 sonrası Delta W = s B A = {[[round(v, 4) for v in sat] for sat in dW1.tolist()]}; "
                  f"-eta s^2 G A^T A = {[[round(v, 4) for v in sat] for sat in dW1_f.tolist()]}; fark {(dW1 - dW1_f).abs().max().item():.1e}")
    Wb = W0 + s * (B @ A)
    h_birlesik = Wb @ x
    h_ayri = W0 @ x + s * (B @ (A @ x))
    print(f"(b) 3 adım sonra birleştirme: W = W0 + s B A = {[[round(v, 4) for v in sat] for sat in Wb.tolist()]}")
    print(f"    W x = {[round(v, 6) for v in h_birlesik.tolist()]}; ayrı yol W0 x + s B (A x) = {[round(v, 6) for v in h_ayri.tolist()]}; fark {(h_birlesik - h_ayri).abs().max().item():.2e}")
    print(f"    Delta W = s B A, rank = {torch.linalg.matrix_rank(Wb - W0).item()} (r = 1)")

    print("(c) İkisi de sıfır olursa: A = 0, B = 0 -> dL/dA = 0 ve dL/dB = 0 (eğitim hiç başlamaz)")
    A0 = torch.zeros(1, 3, dtype=f64, requires_grad=True)
    B0 = torch.zeros(2, 1, dtype=f64, requires_grad=True)
    h = W0 @ x + s * (B0 @ (A0 @ x))
    (0.5 * ((h - ys) ** 2).sum()).backward()
    print(f"    |dL/dA| = {A0.grad.abs().max().item():.1f}, |dL/dB| = {B0.grad.abs().max().item():.1f}")

    Ao = torch.empty(8, 64, dtype=f64)
    toplam = torch.zeros(64, 64, dtype=f64)
    tohum_sabitle(0)
    for _ in range(4000):
        nn.init.kaiming_uniform_(Ao, a=math.sqrt(5))
        toplam += Ao.T @ Ao
    toplam /= 4000
    kose = toplam - torch.diag(torch.diag(toplam))
    print(f"(c2) SGD ilk adım: E[A^T A] = (r / (3k)) I: r = 8, k = 64: r/(3k) = {8 / (3 * 64):.5f}; 4000 örnekte köşegen ortalaması {torch.diag(toplam).mean().item():.5f}, köşegen dışı |ortalama| {kose.abs().mean().item():.5f}")
    print("(d) alpha ve öğrenme oranı: Adam'ın ilk adımı. Adam'da ilk adım güncellemesi = -lr g/(|g| + eps) ~ -lr işaret(g):")
    print("    g, s ile ölçeklendiği halde güncelleme s'ten bağımsız; Delta W = s Delta B A ~ (alpha/r) lr")
    d_in, d_out, r8 = 64, 96, 8
    tohum_sabitle(0)
    taban = nn.Linear(d_in, d_out).double()
    xb, yb = torch.randn(32, d_in, dtype=f64), torch.randn(32, d_out, dtype=f64)

    def ilk_adim(r, alpha, lr):
        tohum_sabitle(1)
        m = LoRALinear(copy.deepcopy(taban), r, alpha)
        opt = torch.optim.Adam([m.A, m.B], lr=lr)
        kayip = ((m(xb) - yb) ** 2).mean()
        kayip.backward()
        opt.step()
        return m.delta().detach()

    d1 = ilk_adim(r8, 8.0, 1e-3)
    for alpha, lr in ((4.0, 2e-3), (16.0, 5e-4), (8.0, 2e-3)):
        d2 = ilk_adim(r8, alpha, lr)
        print(f"    r = 8: (alpha = 8, lr = 1e-3) ile (alpha = {alpha:g}, lr = {lr:g}) Delta W farkı / ||Delta W|| = {((d1 - d2).norm() / d1.norm()).item():.2e}"
              f"  (alpha*lr {'eşit' if abs(alpha * lr - 8e-3) < 1e-12 else 'farklı'})")
    print("    ilk Adam adımından sonra ||Delta W||_F (alpha = r, yani s = 1; ve alpha = 16 sabit):")
    for r in (1, 2, 4, 8, 16, 32):
        n1 = ilk_adim(r, float(r), 1e-3).norm().item()
        n2 = ilk_adim(r, 16.0, 1e-3).norm().item()
        print(f"      r = {r:2d}: alpha = r: {n1:.5f}   alpha = 16: {n2:.5f}")
```

```
(a) W0 = [[1, 2, 0], [0, 1, -1]], x = [1, 0.5, 2], hedef y* = [3, 0]; r = 1, alpha = 2, s = alpha/r = 2
    A = [[0.5, -1, 0.25]] (verilen ilk değer), B = 0; L = 1/2 ||h - y*||^2; SGD eta = 0.1
    W0 x = [2.0, -1.5];  u = A x = 0.5000
  adım 0: B = [0.0, 0.0]  A = [0.5, -1.0, 0.25]
    h = [2.0, -1.5]  g = h - y* = [-1.0, -1.5]  L = 1.6250
    dL/dB = s g u^T = [-1.0, -1.5]  (elle: [-1.0, -1.5])
    dL/dA = s B^T g x^T = [0.0, 0.0, 0.0]  (elle: [0.0, 0.0, 0.0])
    otograd - elle en büyük fark: 0.00e+00
    adım 0 sonrası Delta W = s B A = [[0.1, -0.2, 0.05], [0.15, -0.3, 0.075]]; -eta s^2 G A^T A = [[0.1, -0.2, 0.05], [0.15, -0.3, 0.075]]; fark 0.0e+00
  adım 1: B = [0.1, 0.15]  A = [0.5, -1.0, 0.25]
    h = [2.1, -1.35]  g = h - y* = [-0.9, -1.35]  L = 1.3163
    dL/dB = s g u^T = [-0.9, -1.35]  (elle: [-0.9, -1.35])
    dL/dA = s B^T g x^T = [-0.585, -0.2925, -1.17]  (elle: [-0.585, -0.2925, -1.17])
    otograd - elle en büyük fark: 0.00e+00
  adım 2: B = [0.19, 0.285]  A = [0.5585, -0.9708, 0.367]
    h = [2.3067, -1.0399]  g = h - y* = [-0.6933, -1.0399]  L = 0.7811
    dL/dB = s g u^T = [-1.1191, -1.6787]  (elle: [-1.1191, -1.6787])
    dL/dA = s B^T g x^T = [-0.8562, -0.4281, -1.7124]  (elle: [-0.8562, -0.4281, -1.7124])
    otograd - elle en büyük fark: 0.00e+00
(b) 3 adım sonra birleştirme: W = W0 + s B A = [[1.3889, 1.4397, 0.325], [0.5834, 0.1595, -0.5125]]
    W x = [2.758795, -0.361807]; ayrı yol W0 x + s B (A x) = [2.758795, -0.361807]; fark 1.11e-16
    Delta W = s B A, rank = 1 (r = 1)
(c) İkisi de sıfır olursa: A = 0, B = 0 -> dL/dA = 0 ve dL/dB = 0 (eğitim hiç başlamaz)
    |dL/dA| = 0.0, |dL/dB| = 0.0
(c2) SGD ilk adım: E[A^T A] = (r / (3k)) I: r = 8, k = 64: r/(3k) = 0.04167; 4000 örnekte köşegen ortalaması 0.04169, köşegen dışı |ortalama| 0.00018
```

```
(d) alpha ve öğrenme oranı: Adam'ın ilk adımı. Adam'da ilk adım güncellemesi = -lr g/(|g| + eps) ~ -lr işaret(g):
    g, s ile ölçeklendiği halde güncelleme s'ten bağımsız; Delta W = s Delta B A ~ (alpha/r) lr
    r = 8: (alpha = 8, lr = 1e-3) ile (alpha = 4, lr = 0.002) Delta W farkı / ||Delta W|| = 8.67e-05  (alpha*lr eşit)
    r = 8: (alpha = 8, lr = 1e-3) ile (alpha = 16, lr = 0.0005) Delta W farkı / ||Delta W|| = 4.34e-05  (alpha*lr eşit)
    r = 8: (alpha = 8, lr = 1e-3) ile (alpha = 8, lr = 0.002) Delta W farkı / ||Delta W|| = 1.00e+00  (alpha*lr farklı)
    ilk Adam adımından sonra ||Delta W||_F (alpha = r, yani s = 1; ve alpha = 16 sabit):
      r =  1: alpha = r: 0.00552   alpha = 16: 0.08826
      r =  2: alpha = r: 0.00807   alpha = 16: 0.06457
      r =  4: alpha = r: 0.01114   alpha = 16: 0.04455
      r =  8: alpha = r: 0.01679   alpha = 16: 0.03357
      r = 16: alpha = r: 0.02461   alpha = 16: 0.02461
      r = 32: alpha = r: 0.03627   alpha = 16: 0.01813
```

**Okuma.** Adım 0'da ∂*L*/∂*A* = 0, adım 1'de −0,585 *x*ᵀ. İlk adımın Δ*W*'si (6) ile aynı matris (fark 0). 𝔼[*A*⊤*A*] köşegeni *r*/(3*k*)'ya 0,04169 ile yakın. *r* = 8 için *α*·lr eşit üç ayarda ilk Adam adımı aynı (fark `< 10^(−4)`); *α*·lr farklı olunca Δ*W* iki katı. *α* = 16 sabitken *r* = 1 → 32 için ‖Δ*W*‖ 0,0883 → 0,0181 küçülür; *α* = *r* için 0,00552 → 0,0363 büyür. Türetme 6'daki *α*/√*r* ölçeği buradan çıkar.

#### Parametre sayıları (bölüm 2)

```
(a) GPT-3 175B: 96 katman, d = 12288, r = 4, W_q ve W_v: 96 * 2 * 4 * (12288 + 12288) = 18,874,368 (makale: 18M); 4 B/parametre ile 75.5 MB, 2 B ile 37.7 MB (makale: 35 MB)
    r = 8, tek tür: 18,874,368; r = 4, iki tür: 18,874,368 (makale §7.1: ikisi de 18M bütçe)
(b) DiT modelleri (d, N): dikkat (qkv + çıkış) ve tüm doğrusal (dikkat + MLP + adaLN) LoRA parametresi
    ad    d     N   tam model   r   dikkat LoRA  % tam    tüm LoRA   % tam
    S     384   12   32,484,896   4      110,592   0.34%      423,936   1.31%
    S     384   12   32,484,896  16      442,368   1.36%    1,695,744   5.22%
    B     768   12  129,555,488   4      221,184   0.17%      847,872   0.65%
    B     768   12  129,555,488  16      884,736   0.68%    3,391,488   2.62%
    L    1024   24  456,826,912   4      589,824   0.13%    2,260,992   0.49%
    L    1024   24  456,826,912  16    2,359,296   0.52%    9,043,968   1.98%
    XL   1152   28  673,694,240   4      774,144   0.11%    2,967,552   0.44%
    XL   1152   28  673,694,240  16    3,096,576   0.46%   11,870,208   1.76%
    doğrulama (d = 128, N = 4, r = 4): dikkat formül 12288 = kodda 12288; tüm formül 47104 = kodda 47104
(c) Eğitim belleği (fp32, Adam): tam ince ayar 16 bayt/parametre (ağırlık 4 + gradyan 4 + m 4 + v 4); LoRA: tüm ağırlık 4 + (LoRA parametresi için 12 ek)
    DiT-XL/2: tam 10.04 GiB; LoRA (r = 16, dikkat) 2.56 GiB (donuk ağırlık fp32); oran 3.93
(d) SD 1.5 UNet (config'den, ağırlıksız): toplam 859,520,964 parametre; dikkat doğrusalları (to_q, to_k, to_v, to_out.0): 128 katman; 3x3 evrişim: 52; tüm Linear: 184
    r =  4: dikkat    797,184 (0.093%); + 3x3 evrişim   2,986,144 (0.347%); tüm Linear   1,705,984 (0.198%); fp16 dosya (dikkat) 1.6 MB
    r =  8: dikkat  1,594,368 (0.185%); + 3x3 evrişim   5,972,288 (0.695%); tüm Linear   3,411,968 (0.397%); fp16 dosya (dikkat) 3.2 MB
    r = 16: dikkat  3,188,736 (0.371%); + 3x3 evrişim  11,944,576 (1.390%); tüm Linear   6,823,936 (0.794%); fp16 dosya (dikkat) 6.4 MB
    r = 64: dikkat 12,754,944 (1.484%); + 3x3 evrişim  47,778,304 (5.559%); tüm Linear  27,295,744 (3.176%); fp16 dosya (dikkat) 25.5 MB
(e) küçük diffusers UNet2DConditionModel (rastgele ağırlık): 792,964 parametre; add_adapter (r = 4, to_q/to_k/to_v/to_out.0) sonrası eğitilebilir 9,984 (PEFT init_lora_weights=True: B = 0); çıktı farkı |y_LoRA - y| = 0.0e+00
    StableDiffusionPipeline LoRA işlevleri (load_lora_weights, save_lora_weights, fuse_lora, unfuse_lora, set_adapters, delete_adapters): eksik yok; peft.get_peft_model_state_dict: 64 tensör (A ve B)
```

**Okuma.** GPT-3: 18 874 368 parametre (makale: 18M). Formül ve kod, küçük DiT'te aynı (12 288 ve 47 104). SD 1.5'te *r* = 4 dikkat-LoRA 797 184 parametre (%0,093), fp16 dosyası 1,6 MB. Küçük `UNet2DConditionModel`'e `add_adapter` sonrası başlangıçta çıktı farkı 0. `load_lora_weights`, `fuse_lora`, `set_adapters` işlevleri `StableDiffusionPipeline`'da var. SD 1.5 ağırlığıyla LoRA *eğitimi* çalıştırılmadı.

#### Ön eğitim ve testler (bölüm 3-4)

```
def testler(o, taban):
    baslik("4. Testler: başlangıç eşitliği, merge eşitliği, PEFT")
    # (a) float64 tek katman
    tohum_sabitle(0)
    lin = nn.Linear(128, 384).double().to(CIHAZ)
    L = LoRALinear(copy.deepcopy(lin), 4, 4.0)
    x = torch.randn(64, 128, dtype=torch.float64, device=CIHAZ)
    print(f"(a) tek katman, float64 (128 -> 384, r = 4): B = 0 iken |LoRA(x) - W0 x| en büyük = {(L(x) - lin(x)).abs().max().item():.1e}")
    with torch.no_grad():
        L.B.normal_(0, 0.1)
    m_ = birlestir(nn.ModuleDict({"bloklar": nn.ModuleDict({"0": nn.ModuleDict({"dikkat": nn.ModuleDict({"qkv": L})})})}))
    birl = m_["bloklar"]["0"]["dikkat"]["qkv"]
    print(f"    B != 0: |merge(x) - LoRA(x)| en büyük = {(birl(x) - L(x)).abs().max().item():.1e} (float64); |LoRA(x) - W0 x| = {(L(x) - lin(x)).abs().max().item():.2e}")
    print(f"    rank(Delta W) = {torch.linalg.matrix_rank(L.delta()).item()} (r = 4); ||Delta W||_F = {L.delta().norm().item():.4f}")
    # (b) model düzeyi: başlangıç eşitliği (DiT, eğitilmiş taban)
    tohum_sabitle(5)
    z = torch.randn(256, 1, 4, 4, device=CIHAZ)
    t = torch.rand(256, device=CIHAZ)
    y = torch.randint(0, 8, (256,), device=CIHAZ)
    taban.eval()
    with torch.no_grad():
        y0 = taban(z, t, y)
        k = lora_ekle(copy.deepcopy(taban), TUM, 4)
        y1 = k(z, t, y)
    print(f"(b) DiT (eğitilmiş, float32), LoRA tüm doğrusal katmanlara r = 4, B = 0: |çıktı - taban çıktısı| en büyük = {(y1 - y0).abs().max().item():.1e}; LoRA parametresi {lora_sayisi(k)}")
    # (c) B != 0: merge eşitliği (model düzeyi, float32)
    with torch.no_grad():
        for _, mm in lora_modulleri(k):
            mm.B.normal_(0, 0.05)
        ya = k(z, t, y)
        km = birlestir(k)
        yb = km(z, t, y)
    print(f"(c) B ~ N(0, 0.05^2): LoRA'lı çıktı ile taban farkı {(ya - y0).abs().max().item():.3f}; merge sonrası düz DiT çıktısı - LoRA'lı çıktı en büyük fark {(ya - yb).abs().max().item():.1e}"
          f" (göreli {((ya - yb).norm() / ya.norm()).item():.1e}); merge modelinde LoRALinear sayısı {len(lora_modulleri(km))}")
    # (d) PEFT çapraz denetimi
    try:
        from peft import LoraConfig, inject_adapter_in_model
        pm = copy.deepcopy(taban)
        pm = inject_adapter_in_model(LoraConfig(r=4, lora_alpha=4, target_modules=["qkv", "cik"], init_lora_weights=True), pm)
        with torch.no_grad():
            yp0 = pm(z, t, y)
        print(f"(d) PEFT (inject_adapter_in_model, r = 4, alpha = 4, qkv ve cik): B = 0 iken |PEFT - taban| en büyük = {(yp0 - y0).abs().max().item():.1e}")
        ben = lora_ekle(copy.deepcopy(taban), DIKKAT, 4)
        sd = dict(pm.named_modules())
        with torch.no_grad():
            for ad, mm in lora_modulleri(ben):
                mm.A.normal_(0, 0.1)
                mm.B.normal_(0, 0.05)
                pl = sd[ad]
                pl.lora_A["default"].weight.copy_(mm.A)
                pl.lora_B["default"].weight.copy_(mm.B)
            yb_ = ben(z, t, y)
            yp = pm(z, t, y)
        print(f"    aynı A, B ile: |benim LoRALinear - PEFT| en büyük = {(yb_ - yp).abs().max().item():.1e}; PEFT katman sınıfı: {type(sd['bloklar.0.dikkat.qkv']).__name__}")
        for _, mm in sd.items():
            if hasattr(mm, "merge") and hasattr(mm, "lora_A"):
                mm.merge()
        with torch.no_grad():
            ypm = pm(z, t, y)
        km2 = birlestir(ben)
        with torch.no_grad():
            ykm = km2(z, t, y)
        print(f"    PEFT merge() sonrası - benim birlestir() sonrası en büyük fark {(ypm - ykm).abs().max().item():.1e}")
    except Exception as e:
        print(f"(d) PEFT denetimi atlandı: {type(e).__name__}: {str(e)[:100]}")
```

```
ön eğitim: 48200 görüntü (0-7), 1500 adım, son 500 adım ortalama kayıp 21.0050, 42 sn; taban 1,271,553 parametre
özellik boyutu 128; sınıf 8 ve 9 gömme satırı ön eğitimde eğitilmedi (N(0, 0.02^2) ilk değeri): ||e_8|| = 0.220, ||e_9|| = 0.219, ||e_3|| = 1.083
taban: tutarlılık(0-7) = 0.9525; etiket 9: tutarlılık = 0.0690, FID = 861.51; etiket 8: tutarlılık = 0.1050

======================================================================
4. Testler: başlangıç eşitliği, merge eşitliği, PEFT
======================================================================
(a) tek katman, float64 (128 -> 384, r = 4): B = 0 iken |LoRA(x) - W0 x| en büyük = 0.0e+00
    B != 0: |merge(x) - LoRA(x)| en büyük = 2.2e-15 (float64); |LoRA(x) - W0 x| = 6.01e-01
    rank(Delta W) = 4 (r = 4); ||Delta W||_F = 2.3062
(b) DiT (eğitilmiş, float32), LoRA tüm doğrusal katmanlara r = 4, B = 0: |çıktı - taban çıktısı| en büyük = 0.0e+00; LoRA parametresi 47104
(c) B ~ N(0, 0.05^2): LoRA'lı çıktı ile taban farkı 0.266; merge sonrası düz DiT çıktısı - LoRA'lı çıktı en büyük fark 2.4e-03 (göreli 2.8e-04); merge modelinde LoRALinear sayısı 0
(d) PEFT (inject_adapter_in_model, r = 4, alpha = 4, qkv ve cik): B = 0 iken |PEFT - taban| en büyük = 0.0e+00
    aynı A, B ile: |benim LoRALinear - PEFT| en büyük = 0.0e+00; PEFT katman sınıfı: Linear
    PEFT merge() sonrası - benim birlestir() sonrası en büyük fark 0.0e+00
```

**Okuma.** (a) *B* = 0 iken LoRA çıktısı *W*₀*x*'e *bit düzeyinde* eşit (fark 0); *B* ≠ 0 iken merge ile ayrı yol float64'te 2,2·10⁻¹⁵ farklıdır; rank(Δ*W*) = 4 = *r*. (b)-(c) Eğitilmiş DiT'e LoRA eklenince çıktı aynen kalır (fark 0); *B* rastgele doldurulunca çıktı 0,266 kayar ve merge edilmiş düz DiT'in çıktısı LoRA'lı çıktıdan göreli 2,8·10⁻⁴ farklıdır. Bu fark yuvarlama kaynaklıdır: betikte TF32 matris çarpımı açıktır (Ders 6.5 ayarı; 10 bit mantis, göreli hata ∼ 10⁻³). Cebirsel eşitliği float64 satırı gösterir. (d) PEFT'in `inject_adapter_in_model` çıktısı ve `merge()` sonucu, aynı *A*, *B* ile benimkiyle birebir aynıdır (fark 0).

#### Uyarlama işlevi

```
def ince_ayar(o, taban, yontem, sinif, seed, n=None, adim=None, r=4, hedefler=DIKKAT, gomme=True, onsel=None,
              onsel_agirlik=1.0, lr=None, batch=None, alpha=None, kayip_izle=False):
    """yontem: 'ti' (yalnız gömme satırı), 'lora', 'tam'. Döndürür (model, bilgi)."""
    n = n or IYILESTIR["n"]
    adim = adim or IYILESTIR["adim"]
    batch = batch or IYILESTIR["batch"]
    m = copy.deepcopy(taban)
    for q in m.parameters():
        q.requires_grad_(False)
    tohum_sabitle(1000 + seed)
    idx_tum = torch.nonzero(o.Y == sinif).flatten()
    sec = idx_tum[torch.randperm(len(idx_tum), device=idx_tum.device)[: 2 * n]]
    egitim_idx, disarida_idx = sec[:n], sec[n:2 * n]
    gruplar = []
    if yontem == "lora":
        lora_ekle(m, hedefler, r, alpha)
        lp = [q for _, mm in lora_modulleri(m) for q in (mm.A, mm.B)]
        gruplar.append(dict(params=lp, lr=lr or LR_LORA))
    elif yontem == "tam":
        for q in m.parameters():
            q.requires_grad_(True)
        gruplar.append(dict(params=[q for ad, q in m.named_parameters() if not ad.startswith("y_gom")], lr=lr or LR_TAM))
    if gomme or yontem == "ti":
        m.y_gom.weight.requires_grad_(True)
        gruplar.append(dict(params=[m.y_gom.weight], lr=LR_GOMME))
    egitilebilir = sum(q.numel() for g in gruplar for q in g["params"] if q is not m.y_gom.weight) + (m.y_gom.weight.shape[1] if (gomme or yontem == "ti") else 0)
    opt = torch.optim.AdamW(gruplar, weight_decay=0.0)
    for g in opt.param_groups:
        g["lr0"] = g["lr"]
    maske = torch.zeros_like(m.y_gom.weight)
    maske[sinif] = 1.0
    izle = []
    for i in range(1, adim + 1):
        for g in opt.param_groups:
            g["lr"] = g["lr0"] * min(1.0, i / 20)
        j = egitim_idx[torch.randint(0, n, (batch,), device=CIHAZ)]
        x1 = o.c * (o.mu[j] + o.sig[j] * torch.randn(batch, 16, device=CIHAZ))
        y = torch.full((batch,), sinif, device=CIHAZ)
        if onsel is not None:
            pj = torch.randint(0, len(onsel[0]), (batch,), device=CIHAZ)
            x1 = torch.cat([x1, onsel[0][pj]])
            y = torch.cat([y, onsel[1][pj]])
        B_ = len(x1)
        x0 = torch.randn_like(x1)
        t = torch.rand(B_, device=CIHAZ)
        xt = (1 - (1 - SMIN) * t[:, None]) * x0 + t[:, None] * x1
        hedef = x1 - (1 - SMIN) * x0
        v = m(xt.reshape(-1, 1, 4, 4), t, y).reshape(B_, 16)
        kayip_e = ((v - hedef) ** 2).sum(1)
        if onsel is not None:
            kayip = kayip_e[:batch].mean() + onsel_agirlik * kayip_e[batch:].mean()
        else:
            kayip = kayip_e.mean()
        opt.zero_grad(set_to_none=True)
        kayip.backward()
        if m.y_gom.weight.grad is not None:
            m.y_gom.weight.grad.mul_(maske)
        torch.nn.utils.clip_grad_norm_([q for g in gruplar for q in g["params"]], 1.0)
        opt.step()
        if kayip_izle and i % 50 == 0:
            izle.append(kayip.item())
    for q in m.parameters():
        q.requires_grad_(False)
    return m, dict(egitilebilir=egitilebilir, egitim_idx=egitim_idx, disarida_idx=disarida_idx, izle=izle, son_kayip=kayip.item())
```

Üç yöntem tek işlevde: `"ti"` yalnız gömme satırını eğitir (128 parametre); `"lora"` seçili doğrusal katmanları sarar; `"tam"` hepsini açar. Gömme satırı yalnız yeni sınıfın satırıdır (gradyan maskelenir). `onsel` verilirse her adımda yeni görüntülerin yanına eşit sayıda öncül örnek (donuk tabanın ürettiği 0-7 gizilleri) eklenir.

#### E1: yöntem karşılaştırması (bölüm 5)

```
ön eğitilmiş taban: 0-7 sınıfları tutarlılık ve gerçek-9 FID tabanı (1000 gerçek test 9'u, referans eğitim 9'ları): FID 3.55
yöntem                           eğitilebilir        FID(9)   tutarlılık(9)  tutarlılık(0-7)     sapma(0-7)
taban (uyarlama yok)                        0 861.507±0.000     0.069±0.000      0.952±0.000    0.000±0.000
gömme (TI benzeri)                        128 207.981±18.940     0.462±0.031      0.952±0.000    0.000±0.000
LoRA r=4 dikkat, gömme yok             12,288 97.580±11.333     0.702±0.042      0.405±0.063    0.269±0.012
LoRA r=4 dikkat + gömme                12,416  61.278±1.854     0.804±0.013      0.775±0.038    0.103±0.012
LoRA r=4 tüm doğrusal + gömme          47,232  62.520±6.902     0.822±0.019      0.759±0.024    0.115±0.005
tam ince ayar + gömme               1,270,273  52.179±6.403     0.857±0.012      0.689±0.047    0.147±0.011
```

![Etiket 9 ile üretilen on örnek; satırlar taban, gömme, LoRA varyantları ve tam ince ayar](gorsel/k4-sek-03.png)

*Şekil 3. Etiket 9 ile üretim, aynı gürültü, tohum 0 (satır = yöntem). Taban 9 üretmez (altı, sıfır, dört karışık). Yalnız gömme (128 parametre) 9'a yaklaşır ama sağlam değildir (altıncı, yedinci örnekler). LoRA ve tam ince ayar 9'ları kurar; bazı gürültüler (beşinci: 6'ya benzer; yedinci: 5'e benzer) hâlâ yanlış kalır.*

**Okuma.** (i) Taban etiket 9'u üretemez (tutarlılık 0,069); yalnız gömme eğitimi 0,462'ye çıkarır ve *diğer sınıfları hiç bozmaz* (sapma 0), çünkü ağ dondurulmuştur. (ii) LoRA r=4 (12 416 parametre, tam modelin %0,98'i) tutarlılığı 0,804'e çıkarır; tam ince ayar (1 270 273 parametre) 0,857, FID 52,18 ile hedefte daha iyidir, ama eski sınıflarda daha çok bozar (sapma 0,147 ve 0,103; tutarlılık(0-7) 0,689 ve 0,775). (iii) Gömme satırını eğitmeyen LoRA hedefte 0,702 alır ama eski sınıfları en çok bozar (sapma 0,269, tutarlılık(0-7) 0,405): yeni kavramı bağlayan "tanımlayıcı" yoktur, ağırlıklar eski sınıfları da yeni etikete kaydırır. (iv) Dikkat yerine tüm doğrusal katmanlar (47 232 parametre) FID ve tutarlılıkta ayırt edilemez (62,5 ± 6,9 ve 61,3 ± 1,9).

#### E2: rank taraması ve Δ*W* spektrumu

```
  r eğitilebilir        FID(9)   tutarlılık(9)     sapma(0-7)
  1        3,200  80.762±4.760     0.736±0.004    0.085±0.009
  2        6,272  69.633±7.682     0.769±0.011    0.094±0.009
  4       12,416  61.278±1.854     0.804±0.013    0.103±0.012
  8       24,704  58.459±2.633     0.820±0.018    0.119±0.004
 16       49,280  54.221±1.800     0.844±0.015    0.130±0.015
 32       98,432  54.623±4.291     0.850±0.027    0.143±0.022
```

```
katman                      boyut  rank90     r=1     r=4    r=16   (enerji: sum_i<=r s_i^2 / sum s_i^2)
bloklar.0.dikkat.qkv   (384, 128)       4   0.445   0.915   0.996
bloklar.3.dikkat.qkv   (384, 128)      24   0.115   0.387   0.820
bloklar.0.dikkat.cik   (128, 128)      11   0.237   0.576   0.982
bloklar.3.mlp.0        (512, 128)      24   0.111   0.390   0.822
bloklar.3.mlp.2        (128, 512)      11   0.557   0.784   0.942
```

**Okuma.** FID 80,8 → 54,2 (*r* = 1 → 16) ve *r* = 32'de 54,6: rank 16'dan sonra kazanç yok (tohum std 1,8-7,7). Tutarlılık 0,736 → 0,850; sapma 0,085 → 0,143: rank arttıkça hedef iyileşir, taban daha çok bozulur. Tam ince ayarın Δ*W*'si katmandan katmana farklı ranklıdır: ilk bloğun `qkv`'sinde *r* = 4 enerjinin %91,5'ini, *r* = 16 %99,6'sını yakalar (rank90 = 4); son bloğun `qkv` ve `mlp.0`'ında *r* = 16 yalnız %82 (rank90 = 24). "Güncelleme düşük ranklıdır" varsayımı bu görevde katmana bağlı doğrudur; tek tohum, 300 adım.

![Rank taraması, ölçek taraması, veri sayısı ve adım sayısı ile ezber](gorsel/k4-sek-04.png)

*Şekil 4. Soldan sağa: E2 rank taraması (FID ve tutarlılık(9)); E5 ölçekle karıştırma (tutarlılık(9) ve tutarlılık(0-7)); E3 görüntü sayısına göre FID(9); E3 adım sayısına göre kopya oranı (*n* = 8; 1 = kopya yok).*

#### E3: veri azlığı ve aşırı öğrenme

```
kopya oranı = (üretilenin n eğitim görüntüsüne en yakın L2 uzaklığı) / (aynı boyda başka gerçek 9'lara en yakın uzaklık); 1 = kopya yok, < 1 = ezber
çeşitlilik = üretilenlerin ikili ortalama uzaklığı / gerçek 9'ların
   n  yöntem        FID(9)   tutarlılık(9)   kopya oranı   çeşitlilik
   4    LoRA 229.781±91.950     0.895±0.055   0.616±0.047  0.679±0.022
   4     tam 255.058±110.845     0.907±0.081   0.496±0.020  0.660±0.002
   8    LoRA 117.176±19.193     0.791±0.049   0.799±0.016  0.815±0.020
   8     tam 145.598±4.395     0.822±0.016   0.702±0.017  0.813±0.010
  32    LoRA  62.527±0.688     0.796±0.007   0.960±0.005  0.848±0.012
  32     tam  48.090±3.367     0.851±0.008   0.945±0.005  0.870±0.022
 128    LoRA  43.901±1.500     0.850±0.023   0.988±0.005  0.832±0.012
 128     tam  38.576±0.904     0.880±0.009   0.982±0.003  0.847±0.012
```

```
Adım sayısı (n = 8): ezber ne zaman başlar?
  adım  yöntem        FID(9)   tutarlılık(9)   kopya oranı   son eğitim kaybı
    50    LoRA 200.410±25.403     0.496±0.086   0.960±0.059             20.886
    50     tam 139.086±45.447     0.666±0.129   0.891±0.056             18.471
   150    LoRA 113.027±34.619     0.710±0.085   0.862±0.033             18.112
   150     tam 110.705±38.541     0.822±0.077   0.759±0.020             16.062
   300    LoRA 117.176±19.193     0.791±0.049   0.799±0.016             16.922
   300     tam 145.598±4.395     0.822±0.016   0.702±0.017             16.815
  1000    LoRA 117.611±14.776     0.860±0.030   0.695±0.032             17.449
  1000     tam 123.786±15.404     0.886±0.015   0.592±0.045             13.544
  3000    LoRA 131.348±20.967     0.872±0.010   0.622±0.032             14.843
  3000     tam 134.134±21.051     0.887±0.028   0.524±0.040             14.198
```

**Okuma.** (i) Az görüntüyle FID büyür ve tohumlar arası dağılım patlar (*n* = 4: 229,8 ± 92,0 ve 255,1 ± 110,8); *n* = 128'de 43,9 ve 38,6. Kopya oranı *n* = 4'te LoRA 0,616, tam 0,496: üretim eğitim görüntülerine yapışır; *n* = 128'de ≈ 0,99. Aynı *n* için LoRA, tam ince ayardan biraz daha az kopya üretir (0,799 ve 0,702, *n* = 8). (ii) Adım sayısı: *n* = 8, LoRA'da tutarlılık 0,496 → 0,872 artar ama FID 113,0 (150 adım) → 117,2 (300) → 131,3 (3000) düzelmez; kopya oranı 0,862 → 0,622 düşer, eğitim kaybı 18,1 → 14,8. Yani sınıf okunurluğu yükselirken üretim dağılımı gerçek 9'lardan uzaklaşır ve eğitim görüntülerine yaklaşır: aşırı öğrenmenin ölçülebilir belirtisi budur.

#### E4: öncül koruma (DreamBooth fikri)

```
yöntem     öncül        FID(9)   tutarlılık(9)  tutarlılık(0-7)     sapma(0-7)
LoRA         yok 106.049±20.321     0.889±0.049      0.755±0.074    0.176±0.014
LoRA         λ=1 109.590±18.512     0.872±0.051      0.945±0.005    0.026±0.002
tam          yok 124.709±35.380     0.887±0.059      0.020±0.008    0.775±0.034
tam          λ=1 123.579±16.396     0.882±0.051      0.882±0.012    0.075±0.005
```

**Okuma.** Öncül kaybı hedef sınıfı etkilemez (tutarlılık(9) 0,889 ve 0,872, std 0,05; FID 106,0 ve 109,6), ama eski sınıfları korur. LoRA: tutarlılık(0-7) 0,755 → 0,945, sapma 0,176 → 0,026. Tam ince ayar (bu deneyde lr 10⁻³; E1'deki 10⁻⁴'ten yüksek): öncülsüz 0,020 ± 0,008 (sapma 0,775): eski sınıfların tümü çöker; *λ* = 1 ile 0,882 (sapma 0,075). Dil kayması budur: yeni kavram öğrenilirken eski etiketlerin anlamı kayar.

#### E5: ölçekle karıştırma

```
def deney_olcek(o, taban, taban_z):
    baslik("9. E5 çıkarımda ölçekle karıştırma: W = W0 + s (alpha/r) B A (LoRA r=4 dikkat + gömme; n = 32; tohum 0)")
    lm, _ = ince_ayar(o, taban, "lora", YENI, 0)
    print(f"{'s':>5s} {'FID(9)':>9s} {'tutarlılık(9)':>14s} {'tutarlılık(0-7)':>16s} {'sapma(0-7)':>11s}  merge farkı (|çıktı(LoRA, s) - çıktı(merge, s)|)")
    sat = []
    tohum_sabitle(5)
    z = torch.randn(256, 1, 4, 4, device=CIHAZ)
    t = torch.rand(256, device=CIHAZ)
    y = torch.randint(0, 8, (256,), device=CIHAZ)
    for s in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0):
        for _, mm in lora_modulleri(lm):
            mm.s = s
        fid, cons, _ = olc_yeni(o, lm)
        ck, sp = olc_koruma(o, lm, taban_z)
        with torch.no_grad():
            fark = (lm(z, t, y) - birlestir(lm, s)(z, t, y)).abs().max().item()
        sat.append((s, fid, cons, ck, sp))
        print(f"{s:5.2f} {fid:9.2f} {cons:14.4f} {ck:16.4f} {sp:11.4f}  {fark:.1e}", flush=True)
    for _, mm in lora_modulleri(lm):
        mm.s = 1.0
    return sat
```

```
    s    FID(9)  tutarlılık(9)  tutarlılık(0-7)  sapma(0-7)  merge farkı (|çıktı(LoRA, s) - çıktı(merge, s)|)
 0.00    461.20         0.2110           0.9525      0.0000  0.0e+00
 0.25    261.77         0.4400           0.9375      0.0079  1.7e-03
 0.50    133.99         0.6510           0.9038      0.0306  1.6e-03
 0.75     77.08         0.7640           0.8400      0.0647  1.3e-03
 1.00     63.22         0.7890           0.7600      0.1059  1.7e-03
 1.50     94.41         0.7340           0.6075      0.2018  1.5e-03
 2.00    168.94         0.6210           0.4537      0.3063  1.9e-03
```

**Okuma.** *s* = 0: LoRA kapalı; yine de gömme satırı eğitilmiş olduğundan tutarlılık(9) 0,211 (gömme ile LoRA birlikte öğrenildi; birini çıkarmak diğerini bozar). *s* arttıkça tutarlılık(9) 0,211 → 0,789 (*s* = 1) yükselir, tutarlılık(0-7) 0,9525 → 0,760 düşer: ödünleşim. *s* > 1 hedefi iyileştirmez: *s* = 1,5'te tutarlılık(9) 0,734, FID 94,4; *s* = 2'de 0,621 ve 168,9. En düşük FID *s* = 1'dedir (eğitim noktası). Son sütun: LoRA'lı çıktı ile merge edilmiş çıktı arasındaki fark ∼ 1,5·10⁻³ (TF32); *s*'den bağımsız yapıdadır.

#### E6: iki LoRA'nın birleşimi

```
Delta W_8 ve Delta W_9 (katman başına 8 matris): Frobenius kosinüsü ortalama +0.0550, en büyük |kosinüs| 0.1646; ||dW8 + dW9||^2 / (||dW8||^2 + ||dW9||^2) ortalama 1.0490 (1 = dik)
    ||dW8||_F ortalama 1.3966, ||dW9||_F ortalama 1.2678
model                                  tut(8)   tut(9)   FID(8)   FID(9)  tut(0-7)  sapma(0-7)
taban                                  0.1050   0.0690   612.02   861.51    0.9525      0.0000
yalnız LoRA-8                          0.8570   0.0620    78.70   909.78    0.8600      0.1189
yalnız LoRA-9                          0.1450   0.7890   632.21    63.20    0.7600      0.1059
LoRA-8 + LoRA-9 (1, 1)                 0.6090   0.7910   251.11    70.82    0.6100      0.2218
LoRA-8 + LoRA-9 (0,5; 0,5)             0.5440   0.7520   290.04    71.89    0.8637      0.0694
LoRA-8 + LoRA-9 (0,75; 0,75)           0.6190   0.8140   229.43    48.57    0.7287      0.1420
```

**Okuma.** İki LoRA ağırlık uzayında neredeyse diktir (Frobenius kosinüsü ortalama +0,055, en büyük 0,165; ‖Δ*W*₈ + Δ*W*₉‖²/(…) = 1,049). Yine de toplam girişimsizdir denemez: (1, 1) birleşiminde sınıf 9 korunur (0,789 → 0,791) ama sınıf 8 düşer (0,857 → 0,609, FID 78,7 → 251,1); eski sınıfların sapması neredeyse toplanır (0,119 + 0,106 → 0,222) ve tutarlılık(0-7) 0,61'e iner. (0,75; 0,75)'te sınıf 9 0,814 (FID 48,6, tek LoRA'dan iyi), sınıf 8 0,619; eski sınıflar 0,729. Asimetrinin nedeni (9'un 8'i ezmesi) bu derste çözümlenmedi; olası yorum: iki etiket benzer şekiller üretir ve Δ*W*₉, 8 etiketli girdide de etkindir. Tek tohum.

#### Bellek (bölüm 11)

```
tam ince ayar              eğitilebilir  129,543,184 / 129,543,184 (100.000%)  tepe bellek  4.83 GiB  adım  260.8 ms  (başlangıçta ayrılmış 0.00 GiB)
LoRA r=4 dikkat            eğitilebilir      221,184 / 129,543,184 ( 0.171%)  tepe bellek  2.14 GiB  adım   86.7 ms  (başlangıçta ayrılmış 0.00 GiB)
LoRA r=16 dikkat           eğitilebilir      884,736 / 129,543,184 ( 0.683%)  tepe bellek  2.15 GiB  adım   82.7 ms  (başlangıçta ayrılmış 0.00 GiB)
LoRA r=16 tüm doğrusal     eğitilebilir    3,391,488 / 129,543,184 ( 2.618%)  tepe bellek  3.44 GiB  adım  111.2 ms  (başlangıçta ayrılmış 0.00 GiB)
```

**Okuma.** DiT-B/2 boyutu (129,5 M parametre), batch 16, fp32, Adam. Tam ince ayar: tepe bellek 4,83 GiB (ağırlık, gradyan ve Adam durumu 16 bayt/parametre: 1,93 GiB, gerisi etkinleştirmeler). LoRA *r* = 4 dikkat: 2,14 GiB (donuk ağırlık 0,48 GiB); *r* = 16 dikkat: 2,15 GiB; *r* = 16 tüm doğrusal: 3,44 GiB (MLP ve adaLN dallarının etkinleştirmeleri de saklanır). Tam/LoRA(*r* = 4) bellek oranı 2,26; eğitilebilir parametre oranı %100 ve %0,171. LoRA bellekten çok *optimizer ve gradyan* payını kırpar: etkinleştirmeler yine gerekir (gradyan girdiye akar), bu yüzden DiT-XL/2 için bölüm 2'deki 3,93 oranına (yalnız durum belleği) ulaşılmaz. Adım süresi 260,8 ms (tam) ve ≈ 83-87 ms (LoRA dikkat); yük altında ölçüldü, sıralama anlamlıdır, mutlak değer kesin değil. Tepe bellek 6 GB sınırının altındadır.

#### Yorum

- **Kanıtlananlar.** *B* = 0 iken LoRA çıktısı tabana bit düzeyinde eşit; merge eşitliği float64'te 10⁻¹⁵ (float32'de TF32 sınırı 10⁻³); PEFT ile benim katmanım aynı sonucu verir. İlk adımın −*ηs*²*GA*ᵀ*A* olduğu ve ∂*L*/∂*A*'nın adım 1'de açıldığı elle ve otogradla doğrulandı. Parametre sayıları formülle ve kodla aynı. Yeni bir sınıf, 12 416 parametreyle (%0,98) tutarlılık 0,07 → 0,80 olarak öğretildi.
- **Kanıtlanmayanlar.** Gömme satırının LoRA'ya ek olarak eğitilmesinin "tanımlayıcı" etkisi doğrudan sınanmadı (LoRA'sız gömme ve gömmesiz LoRA ayrı ayrı ölçüldü; ikisi birlikte en iyi). E4'te tam ince ayar lr'si (10⁻³) LoRA'nınkiyle aynıdır ve E1'dekinden farklıdır; LoRA ile tam ince ayarın unutma karşılaştırması lr'ye bağlıdır. E6'daki asimetri ve tek tohum. *α*/√*r* çıkarımı (türetme 6) yalnız ilk Adam adımında denetlendi, eğitimin tamamı için değil.
- **Eksikler.** Gerçek metin kodlayıcılı DreamBooth ve metinsel ters çevirme (yalnız sınıf gömmesi analojisi), SD 1.5 ile LoRA eğitimi, evrişim LoRA eğitimi, farklı *α* ile uzun eğitim taraması ve LoRA+ gibi varyantlar çalıştırılmadı.

### Sık yapılan hatalar

**Hata 1: A ve B'nin ikisini de sıfırlamak.** Belirli: eğitim hiç ilerlemez; kayıp sabit kalır. Neden: ∂*L*/∂*B* = *s* *g* (*Ax*)ᵀ ve ∂*L*/∂*A* = *s* (*B*ᵀ*g*) *x*ᵀ; *A* = 0 ise (4) sıfır, *B* = 0 ise (5) sıfır. Kodda ikisi sıfırken |∂*L*/∂*A*| = |∂*L*/∂*B*| = 0. Düzeltme: biri rastgele (*A*), biri sıfır (*B*); sıfır olan çıktıyı korur, rastgele olan gradyanın akacağı altuzayı seçer.

**Hata 2: Yeni kavramı yalnız ağırlıklara yüklemek (tanımlayıcı yok).** Belirti: hedef sınıf biraz öğrenilir ama eski sınıflar bozulur. Neden: yeni etiketin gömmesi eğitilmemiş rastgele bir vektördür; LoRA'nın tüm etkisi o etiket dışındaki girdilere de yayılır. Kodda gömmesiz LoRA r=4: tutarlılık(9) 0,702, tutarlılık(0-7) 0,405 (sapma 0,269); gömmeli: 0,804, 0,775 (sapma 0,103). Düzeltme: yeni kavrama ayrı bir tanımlayıcı (gömme ya da token) ver ve onu LoRA ile birlikte eğit.

**Hata 3: Merge eşitliğini TF32 ile sınamak.** Belirti: merge edilmiş modelin çıktısı LoRA'lıdan 10⁻³ mertebesinde farklı; "merge yanlış" sanılır. Neden: TF32 matris çarpımı 10 bit mantis kullanır; iki yolun toplama sırası farklıdır. Kodda float64 tek katman: 2,2·10⁻¹⁵; TF32 açık float32 modelde göreli 2,8·10⁻⁴ (en büyük mutlak 2,4·10⁻³). Düzeltme: eşitlik testini float64'te ya da TF32 kapalıyken yap ve toleransı tipe göre seç.

**Hata 4: Öncül koruması olmadan tam ince ayar.** Belirti: yeni sınıf öğrenilir, eski sınıflar birden çöker. Neden: az görüntü ve yüksek öğrenme oranıyla tüm ağırlıklar yeni etikete çekilir; eski etiketlerin anlamı kayar (dil kayması). Kodda *n* = 8, 1000 adım, tam ince ayar (lr 10⁻³): tutarlılık(0-7) 0,020, sapma 0,775; öncül *λ* = 1 ile 0,882 ve 0,075. LoRA'da öncülsüz 0,755, öncüllü 0,945. Düzeltme: dondurulmuş modelin kendi örneklerini eşit oranda karıştır; ya da ölçeği küçült, adım sayısını sınırla.

**Hata 5: Ölçeği büyütürsen "daha güçlü" olur sanmak.** Belirti: *s* = 1,5 ya da 2 denenir; sonuç bozulur. Neden: *W*₀ + *λ*Δ*W* doğrusal bir yürüyüştür; eğitim *λ* = 1 noktasını en iyiye taşır, ötesi dağılımın dışıdır. Kodda tutarlılık(9): *s* = 1: 0,789; 1,5: 0,734; 2: 0,621; FID 63,2, 94,4, 168,9; tutarlılık(0-7) 0,760 → 0,454. Düzeltme: *s*'yi [0; 1] içinde, hedef ve eski sınıf ölçütlerini birlikte izleyerek seç.

**Hata 6: İki LoRA'yı toplamanın bedava olduğunu sanmak.** Belirti: sınıf 8 LoRA'sı ile sınıf 9 LoRA'sı toplanır; birinin kalitesi düşer. Neden: ağırlık uzayında dik olmak (kosinüs +0,055) işlev uzayında bağımsızlık demek değildir; ağ doğrusal değildir ve benzer etiketler aynı girdi altuzayını paylaşır. Kodda (1, 1): tutarlılık(8) 0,857 → 0,609 (FID 78,7 → 251,1); eski sınıfların sapması neredeyse toplanır (0,222). Düzeltme: birleşik ölçekleri azalt ((0,75; 0,75) sınıf 9'da 0,814, sınıf 8'de 0,619) ve birleşimi kendi ölçütlerinle sına.

**Hata 7: Eğitim kaybı düştükçe iyileşiyor sanmak (az veri, uzun adım).** Belirti: sınıf tutarlılığı artar, ama üretim eğitim görüntülerine benzemeye başlar. Neden: *n* = 8 görüntüde ezber. Kodda LoRA: 150 → 3000 adımda tutarlılık 0,710 → 0,872; FID 113,0 → 131,3; kopya oranı 0,862 → 0,622. Düzeltme: sınıf ölçütüne ek olarak ayrık bir gerçek kümeye göre kopya oranı ve FID'i izle; erken dur.

**Hata 8: α'yı öğrenme oranından bağımsız ayarlamak.** Belirti: *r* değiştirilince eğitim kararsızlaşır ya da durur. Neden: Adam'da ilk adımın Δ*W*'si yalnız *α*·lr/√*r* ile ölçeklenir (türetme 6). Kodda *r* = 8: (*α*, lr) = (8; 10⁻³) ile (4; 2·10⁻³) aynı Δ*W*; (8; 2·10⁻³) iki katı. *α* = 16 sabitken *r* = 1 → 32 için ‖Δ*W*‖ 0,0883 → 0,0181. Düzeltme: *r*'yi değiştirdiğinde *α*'yı ve lr'yi birlikte düşün.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Elle örnekte (*W*₀*x* = (2; − 1,5), *r* = 1, *α* = 2, *A* = (0,5; − 1; 0,25), *x* = (1; 0,5; 2), *y*\* = (3; 0), *η* = 0,1) adım 1'de ∂*L*/∂*A*'nın ilk elemanı kaçtır?

a) 0

b) −0,9

c) −0,585

d) −0,2925

**Soru 2.** DiT-XL/2'de (*d* = 1152, *N* = 28) her blokta qkv ve çıkış katmanlarına *r* = 16 LoRA eklenirse toplam LoRA parametre sayısı kaçtır?

a) 2 064 384

b) 3 096 576

c) 11 870 208

d) 774 144

**Soru 3.** *r* = 8 için Adam'ın ilk adımında (*α*, lr) = (8; 10⁻³) ayarının Δ*W*'sini hangisi yeniden üretir?

a) (*α*, lr) = (16; 5·10⁻⁴)

b) (16; 10⁻³)

c) (4; 10⁻³)

d) (8; 2·10⁻³)

**Soru 4.** *n* = 8 görüntüyle, 1000 adım, tam ince ayar (lr 10⁻³). Öncülsüz: tutarlılık(9) 0,887, tutarlılık(0-7) 0,020. Öncül *λ* = 1: 0,882 ve 0,882. En doğru yorum?

a) Öncül kaybı hedef sınıfı belirgin kötüleştirir

b) Eski sınıflar ince ayardan etkilenmez

c) Öncül koruma yalnız LoRA'da işe yarar

d) Öncül koruma hedefi bozmadan eski sınıfları büyük ölçüde korur

**Soru 5.** Ölçekle karıştırma: *s* = 0,5 için tutarlılık(9) 0,651, tutarlılık(0-7) 0,904; *s* = 1 için 0,789 ve 0,760; *s* = 2 için 0,621 ve 0,454. En doğru yorum?

a) *s* arttıkça hem hedef hem eski sınıflar iyileşir

b) *s* = 2 en iyi ayardır

c) *s* hedef ve eski sınıf arasında bir ödünleşim kurar; hedef *s* = 1 civarında zirve yapar, *s* > 1 ikisini de kötüleştirir

d) Merge, ölçeği değiştirmeyi imkânsız kılar

### Kendin yap

1. **Küçük adım.** Elle örneği (*W*₀, *x*, *y*\*, *A* aynı; *s* = 2) *η* = 0,05 ile 2 adım hesapla. Adım 1'de *B*, *h*, *L* ve ∂*L*/∂*A* kaçtır? **Cevap:**  Adım 0: *h* = (2; − 1,5), *g* = (−1; − 1,5), ∂*L*/∂*B* = (−1; − 1,5), ∂*L*/∂*A* = 0. *B*⁽¹⁾ = (0,05; 0,075). Adım 1: *h* = (2; − 1,5) + 2·0,5·(0,05; 0,075) = (2,05; − 1,425); *g* = (−0,95; − 1,425); *L* = (1/2)(0,9025 + 2,030625) = 1,4666. ∂*L*/∂*A* = *s* (*B*ᵀ*g*) *x*ᵀ = 2 (0,05·(−0,95) + 0,075·(−1,425)) *x*ᵀ = −0,30875 *x*ᵀ = (−0,3088; − 0,1544; − 0,6175). Adım 0'dan kayıp 1,625 → 1,4666; yarım adım boyuyla ∂*L*/∂*A* önceki örneğin (−0,585) yaklaşık yarısıdır: *B* yarı büyüklükte.
2. **Parametre ve bellek.** DiT-B/2 (*d* = 768, *N* = 12, 129 555 488 parametre) için *r* = 8, tüm doğrusal katmanlara LoRA: parametre sayısı ve tam modele oranı? Adam fp32 eğitiminde yalnız LoRA parametreleri için gradyan ve Adam durumu tutulursa bu 12 bayt/parametre ek, kaç MB'tır? **Cevap:**  Blok başına 23*rd* = 23·8·768 = 141 312; 12 blokta 1 695 744. Oran 1 695 744/129 555 488 = %1,31. (Kontrol: *r* = 16 için 3 391 488 çıktı 11'de; *r* = 8 bunun yarısıdır.) Gradyan ve Adam durumu (12 bayt/parametre) 12·1 695 744 ≈ 20,3 MB; LoRA ağırlıklarının kendisi (4 bayt) ≈ 6,8 MB; toplam LoRA eğitim durumu ≈ 27,1 MB. Donuk tabanın ağırlığı (≈ 518 MB) ayrıca yüklüdür ve gradyan ya da Adam durumu taşımaz.
3. ***r* değişince lr.** *α* = 16 sabit, *r* = 8 ve lr = 10⁻³ ile ilk Adam adımının ‖Δ*W*‖ değeri verilen (çıktı 1: 0,03357). *r* = 32'ye geçince aynı ‖Δ*W*‖'yi ilk adımda vermek için lr'yi yaklaşık kaça çıkarırsın? Hem türetme 6'dan hem çıktıdaki sayıdan bul. **Cevap:**  Türetme 6: ‖Δ*W*‖ ∝ *α* lr/√*r*. *r* dört katına çıkınca √*r* iki katına çıkar; lr iki katına çıkmalı: 2·10⁻³. Çıktıdaki sayı: *r* = 32, *α* = 16, lr 10⁻³ için 0,01813; 0,03357/0,01813 = 1,85 ⇒ lr ≈ 1,85·10⁻³. İkisi yakın (fark, sign(*u*)ᵀ*A*'nın işaretlerle ilişkili olmasından). Not: bu yalnız ilk adımdır; eğitimin tamamı için doğrulanmadı.

**Medium yazısı fikri.** Başlık: "LoRA neden sıfırla başlar: *B* = 0 ve rastgele *A*". Üç şekil: (1) Şekil 1 gibi iki yollu LoRA katmanı; (2) gradyanın adım 0 ve 1'de açılması (Şekil 2) ve elle *r* = 1 örneği; (3) ölçek taraması (Şekil 4, ikinci panel): hedef ve eski sınıf ödünleşimi.

## Konu 5: Video üretimi: zamansal dikkat ve video difüzyonu

### Önce hatırla

Ön koşul: Ders 6.5, Ders 6.5, Konu 4. Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 ([Ders 6.5](0019-latent-difuzyon-otokodlayici.html)): Stable Diffusion VAE'si 8× uzamsal sıkıştırır ve 4 kanal üretir. 512×512×3 görüntü kaç sayıya iner? Oran nedir?

**Soru 2.** Soru 2 ([Ders 6.5](0020-dit-yama-tokenlari-kosullandirma.html)): DiT'te *I*×*I* gizil, yama *p* ise kaç token vardır? Tek dikkat katmanının skor matrisi kaç girdi taşır?

**Soru 3.** Soru 3 ([Ders 6.5](0020-dit-yama-tokenlari-kosullandirma.html), [Konu 4](0025-lora-uretken-ince-ayar.html)): adaLN-Zero bloğunda kapı sıfırken blok neden kimliktir? Adım 0'da kapı ve dikkat ağırlığı gradyan alır mı?

### Neden gerekli

Görüntü modelin var. Video istiyorsun. Üç engel çıkar:

- **Boyut.** 5 saniyelik, 24 kare/sn, 576×1024 bir video 121 kare ve 214,1 milyon sayıdır (uint8 204,2 MiB). Tek görüntünün 121 katı. Gizil uzayda (8× uzamsal, 4 kanal) 4,46 milyon sayıya iner; yine de görüntü gizilinin 121 katıdır (çıktı 1).
- **Dikkat maliyeti.** Tüm uzay-zaman tokenlarına tek dikkat uygularsan *N* = *F*·*S* token için skor matrisi *N*² büyür. Çıktı 4: zamansal sıkıştırma sonrası *F*′ = 31, *S* = 2304 (yama 2) için *N* = 71 424; tam dikkat matrisi bir kafa için fp16 ile 9,50 GiB. Aynı iş için ayrıştırılmış dikkat 0,31 GiB.
- **Zamansal tutarlılık.** Her kareyi ayrı üreten bir görüntü modeli kareler arasında uyum kurmaz: nesne titrer, kaybolur, kimlik değiştirir. Kare tabanlı ölçütler (FID) bunu görmez; çünkü her kare tek başına gayet iyi olabilir. Bölüm 13'te bunu sayıyla göstereceksin: kareleri karıştırılmış gerçek videoda FID-kare 2,63 aynı kalır, FVD 53,38'den 6207,10'a fırlar.

Cevap iki parçadır: (i) mimaride zamanı ayrı bir eksen olarak ele al (zamansal dikkat), (ii) hazır bir görüntü modelinden başla ve zamansal katmanları ekleyerek şişir (inflation). Bu ders ikisini türetir, sonra sentetik hareketli rakam videolarında dört modeli eğitip karşılaştırır.

### Sezgi

Bir kareli kâğıdın üstüne yan yana dizilmiş *F* kareyi düşün. Tam dikkat, *F*·*S* hücrenin her birinin hepsiyle konuşmasıdır: herkes herkesle. Ayrıştırılmış dikkat konuşmayı iki tura böler. Birinci turda her kare kendi içinde konuşur (uzay: "bu karede neresi neye benziyor"). İkinci turda her piksel konumu kendi geçmişi ve geleceğiyle konuşur (zaman: "bu konumda sonraki karede ne olacak"). İki turdan sonra her hücre her hücreden haber almıştır; ama yalnız *F* *S*² + *S* *F*² çift konuşmuş olur, (*FS*)² değil.

![Video tensörünün iki görünümü: uzay görünümünde her kare ayrı bir dizi, zaman görünümünde her konum için kareler boyunca bir dizi](gorsel/k5-sek-01.png)

*Şekil 1. Ayrıştırılmış uzay-zaman dikkati (2204.03458 §3). Tensör *B*×*F*×*H*×*W*×*C* iki biçimde yeniden şekillenir. Uzay görünümünde kareler batch eksenine gider; zaman görünümünde piksel konumları batch eksenine gider. İki görünüm de `einops.rearrange` ile elde edilir (bölüm 5).*

İkinci fikir şişirmedir. Elinde güçlü bir görüntü modeli var; sıfırdan video modeli eğitmek yerine her uzay bloğunun ardına zamansal blok eklersin. Yeni bloğun kapısı sıfırdır: model başlangıçta eski görüntü modelidir ve her kareyi bağımsız üretir. Eğitim kapıyı açar, kareler birbirine bağlanır. Şekil 2 bu yapıyı gösterir.

![Şişirilmiş video bloğu: donuk ya da ince ayarlı uzay bloğu, ardından sıfır kapılı zamansal blok; kapı sıfırken çıktı görüntü modeliyle aynıdır](gorsel/k5-sek-02.png)

*Şekil 2. Görüntü modelini videoya şişirme. Zamansal blok uzay bloğunun ardına eklenir; adaLN-Zero kapısı sıfırdır (Ders 6.5), bu yüzden başlangıçta model her kareyi bağımsız üretir. Zamansal konum yalnız zamansal bloğun girdisine eklenir (bölüm 7 ve kodun hata gösterimi).*

### Matematik: adım adım

**Gösterim ve kaynak.** Ana kaynak: Ho ve ark., *Video Diffusion Models* (2204.03458; VDM): (1) ileri süreç, (2) kayıp, (6) sınıflandırıcısız yönlendirme, (7)-(8) yeniden kurma yönlendirmesi, §3 mimari. İkincil: Blattmann ve ark., *Stable Video Diffusion* (2311.15127; SVD) §2-§4 ve Ek D. Denklem numaraları bu iki makaledendir. Zaman kuralı: bu ders Ders 6.5'teki akış eşlemesini kullanır, *t* = 0 veri ve *t* = 1 gürültüdür: *x*ₜ = (1 − *t*)*x*₀ + *tε*, hedef *v* = *ε* − *x*₀. VDM (1)'deki *q*(*z**t*|*x*) = 𝒩(α*t**x*, σ*t*2*I*) ile eşleme *α*ₜ = 1 − *t*, *σ*ₜ = *t*. Simgeler: *F* kare sayısı, *H*, *W* yükseklik ve genişlik, *S* bir karedeki token sayısı, *N* = *F*·*S* toplam token, *d* genişlik. Sora, CogVideoX, HunyuanVideo ve Wan 2.1 kaynak notunda indirilmediği için yalnız adlarıyla ve kavramsal olarak anılır; onlar için sayı ya da denklem numarası verilmez.

#### 1. Video için difüzyon: yalnız ağ değişir (VDM §2-§3, (1)-(2))

![Türetme kartı: 1. Video için difüzyon: yalnız ağ değişir (VDM §2-§3, (1)-(2))](gorsel/k5-tur-01.png)

*Türetme kartı: Video için difüzyon: yalnız ağ değişir (VDM §2-§3, (1)-(2)) (adımlar numaralı).*

#### 2. Tam 3B dikkatin maliyeti

![Türetme kartı: 2. Tam 3B dikkatin maliyeti](gorsel/k5-tur-02.png)

*Türetme kartı: Tam 3B dikkatin maliyeti (adımlar numaralı).*

#### 3. Ayrıştırılmış uzay-zaman dikkati (VDM §3)

![Türetme kartı: 3. Ayrıştırılmış uzay-zaman dikkati (VDM §3)](gorsel/k5-tur-03.png)

*Türetme kartı: Ayrıştırılmış uzay-zaman dikkati (VDM §3) (adımlar numaralı).*

#### 4. Alıcı alan: iki adımda her token her tokene ulaşır

![Türetme kartı: 4. Alıcı alan: iki adımda her token her tokene ulaşır](gorsel/k5-tur-04.png)

*Türetme kartı: Alıcı alan: iki adımda her token her tokene ulaşır (adımlar numaralı).*

#### 5. `einops` yeniden şekillendirmeleri

![Türetme kartı: 5. einops yeniden şekillendirmeleri](gorsel/k5-tur-05.png)

*Türetme kartı: einops yeniden şekillendirmeleri (adımlar numaralı).*

#### 6. Zamansal konum kodlaması

![Türetme kartı: 6. Zamansal konum kodlaması](gorsel/k5-tur-06.png)

*Türetme kartı: Zamansal konum kodlaması (adımlar numaralı).*

#### 7. Görüntü modelini videoya şişirme (SVD §2; Align your Latents)

![Türetme kartı: 7. Görüntü modelini videoya şişirme (SVD §2; Align your Latents)](gorsel/k5-tur-07.png)

*Türetme kartı: Görüntü modelini videoya şişirme (SVD §2; Align your Latents) (adımlar numaralı).*

#### 8. Görüntü ve video ile ortak eğitim (VDM §3, §4.3.1)

![Türetme kartı: 8. Görüntü ve video ile ortak eğitim (VDM §3, §4.3.1)](gorsel/k5-tur-08.png)

*Türetme kartı: Görüntü ve video ile ortak eğitim (VDM §3, §4.3.1) (adımlar numaralı).*

#### 9. Zamansal sıkıştıran nedensel 3B VAE

![Türetme kartı: 9. Zamansal sıkıştıran nedensel 3B VAE](gorsel/k5-tur-09.png)

*Türetme kartı: Zamansal sıkıştıran nedensel 3B VAE (adımlar numaralı).*

#### 10. Uzay-zaman yamaları ve video DiT

![Türetme kartı: 10. Uzay-zaman yamaları ve video DiT](gorsel/k5-tur-10.png)

*Türetme kartı: Uzay-zaman yamaları ve video DiT (adımlar numaralı).*

#### 11. Açık ağırlıklı video modelleri

![Türetme kartı: 11. Açık ağırlıklı video modelleri](gorsel/k5-tur-11.png)

*Türetme kartı: Açık ağırlıklı video modelleri (adımlar numaralı).*

#### 12. Görüntüden videoya koşullandırma, yönlendirme, uzatma

![Türetme kartı: 12. Görüntüden videoya koşullandırma, yönlendirme, uzatma](gorsel/k5-tur-12.png)

*Türetme kartı: Görüntüden videoya koşullandırma, yönlendirme, uzatma (adımlar numaralı).*

#### 13. Zamansal tutarlılık ve FVD

![Türetme kartı: 13. Zamansal tutarlılık ve FVD](gorsel/k5-tur-13.png)

*Türetme kartı: Zamansal tutarlılık ve FVD (adımlar numaralı).*

### Elle örnek

Her ara sayı kodun 2. bölümünde yazdırılır (çıktı 2). *F* = 2 kare, *S* = 2 token, *d* = 1; *Q* = *K* = *V* = *x* (öğrenilmiş izdüşüm yok). Değerler: kare 0 = (1; 0), kare 1 = (0; 2). *d* = 1 olduğundan √*d* = 1.

![Türetme kartı: ](gorsel/k5-tur-14.png)

*Türetme kartı:  (adımlar numaralı).*

### Kod

Dosya: `asama-6/kod/0026_video_difuzyonu.py`. Tohum sabit. GPU kuralı: `gpu_calistir.py` ile. Tam çalıştırma 465 saniye sürdü (aşağıdaki çıktının son satırı). GPU belleği: bölüm 8'in ölçtüğü en büyük tepe 4281 MiB (4,18 GiB, tam dikkat, *F* = 32). Eğitim bölümlerinin tepe belleği ayrıca ölçülmedi (model 1,8 milyon parametre, batch 128 × 200 token; çıktıdaki "tepe GPU belleği (tüm betik)" satırı bölüm 8 her yapılandırmada sayacı sıfırladığı için yalnız son ölçümü, 0,31 GiB, gösterir).

```
asama-5/.venv-gpu/Scripts/python.exe araclar/gpu_calistir.py asama-5/.venv-gpu/Scripts/python.exe -X utf8 asama-6/kod/0026_video_difuzyonu.py > asama-6/kod/cikti/0026_cikti.txt
```

**Ortam.** Python: `asama-5/.venv-gpu` (torch 2.15.0+cu132, einops 0.8.2, Matplotlib; RTX 5070 Ti). Ders 0018'den `baslik`, `tohum_sabitle`; Ders 0020'den `DiTBlok` (adaLN-Zero), `yamala`, `yama_geri`, `sincos_1d`, `sincos_2d` içe aktarılır (yeniden yazılmadı). Ders 0001'in FID formülü kısa bir `frechet` işleviyle yeniden yazıldı, çünkü 0001 betiği içe aktarılınca bütün deneylerini koşturur. Çıktının ilk satırı: `torch 2.15.0+cu132, cihaz cuda, NVIDIA GeForce RTX 5070 Ti`. İndirilen ağırlık yoktur; bütün modeller bu dosyada sıfırdan eğitilir. SVD ve diğer açık ağırlıklı video modellerinin ağırlıkları indirilmedi ve çalıştırılmadı (ağırlık ve GPU gereksinimi): bu derste çalıştırılan her sayı küçük, kendi eğittiğimiz modelden ya da formülden gelir.

**Deney.** Veri: MNIST rakamları 12×12'ye alan örneklemesiyle küçültülür, 20×20 tuvalde sabit tamsayı hızla (`v_x, v_y ∈ {−1, 0, 1}` piksel/kare) 8 kare boyunca kayar ve tuvalin içinde kalır. Bu gerçek video değildir; zamansal tutarlılığı kesin ölçmek için seçilmiştir (doğru hareket bilinir: merkez izi doğrudur). Dört model, ortak tohum ve ortak hiper-parametre (d = 128, 4 kafa, yama 4, *S* = 25 token/kare, uzay bloğu *M* = 3, akış eşlemesi, Adam 10⁻³, batch 128, Euler 30 adım):

- **A kare-kare.** Zamansal blok yok: 3 uzay bloğu. Video, bağımsız kareler olarak eğitilir ve üretilir (görüntü modelinin videoya kareler arası bağ kurmadan uygulanması). 1500 adım.
- **B ve B' şişirilmiş.** A'nın ağırlıkları kopyalanır, her uzay bloğunun ardına sıfır kapılı zamansal blok eklenir (bölüm 7). B: yalnız zamansal bloklar eğitilir (uzay, giriş, çıkış donuk); B': tüm ağırlıklar ince ayar (SVD tarzı). 1500 adım.
- **C ayrıştırılmış, sıfırdan.** 3 uzay + 3 zamansal blok, ilk adımdan. 3000 adım.
- **D tam 3B, sıfırdan.** 6 blok, hepsi 200 tokenın tamamına dikkat eder; zamansal sin-cos konum girişe eklenir. 3000 adım. C ile aynı parametre sayısı (1 818 256).

Toplam adım B ve B' için 1500 + 1500 = 3000, yani C ve D ile eşit. Ölçütler (hepsi kendi küçük ağlarımızla; Inception ya da I3D değil): merkez izinin doğrusal uyum artığı, kaybolma oranı, hareket kuralına uyum (eğim tamsayıya `< 0,25` yakın, artık `< 0,3` piksel, kaybolma yok), 2B rakam sınıflandırıcısının kareler boyunca sabitliği, ardışık karelerin öznitelik kosinüsü, FID-kare (kare öznitelikleri ortalaması, Fréchet), mini-FVD (hız sınıflandırıcısının 3B öznitelikleri, Fréchet).

**Bölümler.**

1. Veri şekli ve maliyet sayıları.
2. Elle örnek (float64): *F* = 2, *S* = 2, *d* = 1; uzay, zaman, tam dikkat; alıcı alan Jacobian'ı.
3. `einops` testleri; ayrıştırılmış dikkat = maskeli tam dikkat; erişim matrisleri; `reshape` tuzağı.
4. FLOP: formül, `FlopCounterMode` doğrulaması, büyük yapılandırmalar.
5. Zamansal konum: permütasyon eşdeğerliği, sin-cos iç çarpımı, bağıl yanlılık.
6. Nedensel 3B kodlayıcı (yapı testi): şekil, ilk kare, bağımlılık matrisi, sıkıştırma oranı.
7. Deney: eğitim, şişirme kimliği, gradyan, ölçütler.
8. Blok düzeyinde süre ve bellek ölçümü.

#### Ham dikkat ve maliyet formülleri

```
def ham_dikkat(x, maske=None):
    """Q = K = V = x, tek kafa, öğrenilmiş izdüşüm yok: (..., n, d) -> (..., n, d). Maske: True = izin var."""
    s = x @ x.transpose(-1, -2) / math.sqrt(x.shape[-1])
    if maske is not None:
        s = s.masked_fill(~maske, float("-inf"))
    return torch.softmax(s, dim=-1) @ x


def mac_tam(f, s, d):
    n = f * s
    return 4 * n * d * d + 2 * n * n * d


def mac_ayrik(f, s, d):
    n = f * s
    return 8 * n * d * d + 2 * f * s * s * d + 2 * s * f * f * d
```

#### Ayrıştırılmış dikkat testleri (bölüm 3)

```
def bolum3():
    baslik("3. einops testleri ve ayrıştırılmış dikkat = maskeli tam dikkat (float64)")
    tohum_sabitle(0)
    B, Fk, Hh, Ww, C = 2, 4, 3, 5, 6
    x = torch.randn(B, Fk, Hh, Ww, C, dtype=torch.float64)
    S = Hh * Ww
    xs = rearrange(x, "b f h w c -> (b f) (h w) c")
    xt = rearrange(x, "b f h w c -> (b h w) f c")
    print(f"x şekli {tuple(x.shape)}; uzay görünümü {tuple(xs.shape)} = (B F, H W, C); zaman görünümü {tuple(xt.shape)} = (B H W, F, C)")
    geri_s = rearrange(xs, "(b f) (h w) c -> b f h w c", b=B, f=Fk, h=Hh)
    geri_t = rearrange(xt, "(b h w) f c -> b f h w c", b=B, h=Hh, w=Ww)
    print(f"gidiş-dönüş farkı: uzay {float((geri_s - x).abs().max()):.1e}; zaman {float((geri_t - x).abs().max()):.1e}")
    # elle indeksleme ile karşılaştırma
    b, f, h, w = 1, 2, 1, 3
    print(f"indeks kontrolü: xs[b F + f, h W + w] == x[b, f, h, w]: {bool(torch.equal(xs[b * Fk + f, h * Ww + w], x[b, f, h, w]))}; "
          f"xt[(b H + h) W + w, f] == x[b, f, h, w]: {bool(torch.equal(xt[(b * Hh + h) * Ww + w, f], x[b, f, h, w]))}")
    yanlis = x.reshape(B * S, Fk, C)                       # reshape ile 'zaman görünümü': (b f h w c) belleğinde f ekseni h w'den önce gelir
    print(f"hata gösterimi: x.reshape(B H W, F, C) şekli {tuple(yanlis.shape)} = doğru zaman görünümüyle aynı; "
          f"değerler farklı: en büyük fark {float((yanlis - xt).abs().max()):.2f}; yanlis[0, :, 0] = {np.round(yanlis[0, :, 0].numpy(), 2).tolist()} "
          f"(kare 0..3 değil, bellekte ardışık değerler)")
    # uzay dikkati = aynı kare maskesiyle tam dikkat
    xf = rearrange(x, "b f h w c -> b (f h w) c")
    kare = torch.arange(Fk).repeat_interleave(S)
    konum = torch.arange(S).repeat(Fk)
    m_uzay = kare[:, None] == kare[None, :]
    m_zaman = konum[:, None] == konum[None, :]
    yu = rearrange(ham_dikkat(xs), "(b f) (h w) c -> b (f h w) c", b=B, f=Fk, h=Hh)
    yz = rearrange(ham_dikkat(xt), "(b h w) f c -> b (f h w) c", b=B, h=Hh, w=Ww)
    print(f"uzay dikkati - maskeli tam dikkat (aynı kare): {float((yu - ham_dikkat(xf, m_uzay)).abs().max()):.1e}")
    print(f"zaman dikkati - maskeli tam dikkat (aynı konum): {float((yz - ham_dikkat(xf, m_zaman)).abs().max()):.1e}")
    print(f"tam dikkat maskesi: izinli çift sayısı (F S)^2 = {(Fk * S) ** 2}; uzay maskesi {int(m_uzay.sum())} = F S^2 = {Fk * S * S}; zaman maskesi {int(m_zaman.sum())} = S F^2 = {S * Fk * Fk}")
    # iki adımın erişimi: boolean matris çarpımı
    erisim = (m_zaman.double() @ m_uzay.double()) > 0
    print(f"iki adımlı erişim (zaman maskesi x uzay maskesi): doluluk {float(erisim.double().mean()):.3f} (1 = her token her tokene ulaşır)")
    sira_yok = (m_uzay.double() @ m_uzay.double()) > 0
    print(f"uzay-uzay iki adım: doluluk {float(sira_yok.double().mean()):.3f} (= 1/F = {1 / Fk:.3f}: kareler arası bilgi akmaz)")
    # tek adımlı çapraz kontrol: zaman -> uzay sırası da tam erişim
    print(f"zaman-uzay sırası: doluluk {float(((m_uzay.double() @ m_zaman.double()) > 0).double().mean()):.3f}")
```

#### Zamansal blok ve model (şişirmeye uygun)

```
class VideoModel(nn.Module):
    """kip: 'kare' (zamansal blok yok), 'ayrik' (uzay bloğu + zaman bloğu), 'tam' (tüm tokenlar üzerinde 2M blok)."""

    def __init__(self, kip, d=D, bas=BAS, m=M):
        super().__init__()
        self.kip, self.d = kip, d
        self.pos_girise = False                              # yalnız hata gösterimi için: konumu artık akışa ekle
        self.h = KENAR // YAMA
        self.S = self.h * self.h
        self.giris = nn.Linear(YAMA * YAMA, d)
        self.register_buffer("pos_s", torch.tensor(sincos_2d(d, self.h), dtype=torch.float32))
        self.register_buffer("pos_t", torch.tensor(sincos_1d(d, np.arange(NF)), dtype=torch.float32))
        self.zaman = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.uzay = nn.ModuleList([DiTBlok(d, bas, "adaln_sifir") for _ in range(m if kip != "tam" else 2 * m)])
        self.zblok = nn.ModuleList([DiTBlok(d, bas, "adaln_sifir") for _ in range(m)]) if kip == "ayrik" else nn.ModuleList()
        self.cik_n = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.cik = nn.Linear(d, YAMA * YAMA)
        self.register_buffer("omega", torch.tensor(1.0 / 10000 ** (np.arange(d // 2) / (d / 2.0)), dtype=torch.float32))
        self.baslat()

    def baslat(self):
        """Ders 0020'deki DiT ilklemesi: xavier, sapma 0, adaLN-Zero kapıları (satır 2 ve 5) 0, son katman 0."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
        nn.init.normal_(self.zaman[0].weight, std=0.02)
        nn.init.normal_(self.zaman[2].weight, std=0.02)
        for b in list(self.uzay) + list(self.zblok):
            d = b.mod[1].weight.shape[1]
            for a in (2, 5):
                nn.init.zeros_(b.mod[1].weight[a * d:(a + 1) * d])
                nn.init.zeros_(b.mod[1].bias[a * d:(a + 1) * d])
        nn.init.zeros_(self.cik.weight)
        nn.init.zeros_(self.cik.bias)

    def forward(self, x, t):                                # x: (B, F, H, W); t: (B,)
        B, Fk = x.shape[:2]
        z = yamala(x.reshape(B * Fk, 1, KENAR, KENAR), YAMA)          # (B F, S, p^2)
        z = self.giris(z) + self.pos_s
        z = rearrange(z, "(b f) s d -> b f s d", b=B)
        if self.kip == "tam" or self.pos_girise:
            z = z + self.pos_t[None, :, None, :]
        a = (1000.0 * t)[:, None] * self.omega[None]
        c = self.zaman(torch.cat([torch.sin(a), torch.cos(a)], dim=1))
        if self.kip == "tam":
            z = rearrange(z, "b f s d -> b (f s) d")
            for blok in self.uzay:
                z = blok(z, c)
            z = rearrange(z, "b (f s) d -> b f s d", f=Fk)
        else:
            cf, cs = c.repeat_interleave(Fk, 0), c.repeat_interleave(self.S, 0)
            for i, blok in enumerate(self.uzay):
                zf = blok(rearrange(z, "b f s d -> (b f) s d"), cf)
                z = rearrange(zf, "(b f) s d -> b f s d", b=B)
                if self.kip == "ayrik":
                    # zamansal konum yalnız bu bloğun girdisine eklenir, artık akışa girmez (şişirme kimliği bozulmasın)
                    pe = self.pos_t[None, :, None, :].expand(B, Fk, self.S, self.d)
                    zt = self.zblok[i](rearrange(z + pe, "b f s d -> (b s) f d"), cs)
                    z = rearrange(zt, "(b s) f d -> b f s d", b=B) - pe
        z = self.cik(self.cik_n(rearrange(z, "b f s d -> (b f) s d")))
        return yama_geri(z, YAMA, 1).reshape(B, Fk, KENAR, KENAR)
```

#### Nedensel 3B evrişim (bölüm 6)

```
class Nedensel3B(nn.Module):
    """Zamanda yalnız geçmişe bakan 3B evrişim: zamanda sola kt - 1 sıfır dolgu; uzayda 'same'."""

    def __init__(self, cin, cout, kt, st, sh, nedensel=True):
        super().__init__()
        self.kt, self.nedensel = kt, nedensel
        self.conv = nn.Conv3d(cin, cout, (kt, 3, 3), stride=(st, sh, sh), padding=(0, 1, 1))

    def forward(self, x):                                  # x: (B, C, F, H, W)
        if self.nedensel:
            x = F.pad(x, (0, 0, 0, 0, self.kt - 1, 0))
        else:
            sol = (self.kt - 1) // 2
            x = F.pad(x, (0, 0, 0, 0, sol, self.kt - 1 - sol))
        return self.conv(x)


def kodlayici(nedensel=True):
    return nn.Sequential(
        Nedensel3B(1, 8, 3, 2, 2, nedensel), nn.SiLU(),
        Nedensel3B(8, 16, 3, 2, 2, nedensel), nn.SiLU(),
        Nedensel3B(16, 4, 3, 1, 2, nedensel)).double()
```

#### Veri, eğitim, ölçütler (bölüm 7)

```
def video_uret(rakam, gen):
    """Sabit hızlı hareketli rakam: (B, 1, 12, 12) -> video (B, NF, 20, 20) [-1, 1], hız sınıfı (B,)."""
    B = rakam.shape[0]
    aralik = KENAR - RAKAM                                  # 0..8
    vx = torch.randint(-1, 2, (B,), generator=gen, device=rakam.device)
    vy = torch.randint(-1, 2, (B,), generator=gen, device=rakam.device)

    def baslangic(v):
        u = torch.rand(B, generator=gen, device=rakam.device)
        top = (aralik - (NF - 1)) + 1                       # v = 0 olmayan: iki başlangıç
        s_pos = torch.where(v > 0, (u * 2).long(), (aralik - (u * 2).long()))
        s_sifir = (u * (aralik + 1)).long().clamp(max=aralik)
        return torch.where(v == 0, s_sifir, s_pos)
    x0, y0 = baslangic(vx), baslangic(vy)
    kanvas = torch.zeros(B, NF, KENAR, KENAR, device=rakam.device)
    ar = torch.arange(RAKAM, device=rakam.device)
    bi = torch.arange(B, device=rakam.device)
    for t in range(NF):
        r = (y0 + vy * t)[:, None] + ar[None]
        c = (x0 + vx * t)[:, None] + ar[None]
        kanvas[bi[:, None, None], t, r[:, :, None], c[:, None, :]] = rakam[:, 0]
    return kanvas * 2 - 1, (vx + 1) * 3 + (vy + 1)


def egit(model, uretec, adim, ad, egitilen=None):
    """Akış eşleme: x_t = (1 - t) x_0 + t eps, hedef v = eps - x_0 (t = 0 veri, t = 1 gürültü)."""
    model.to(CIHAZ).train()
    ps = [p for p in model.parameters() if p.requires_grad] if egitilen is None else egitilen
    opt = torch.optim.Adam(ps, lr=LR)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    t0 = time.time()
    son = 0.0
    for i in range(1, adim + 1):
        for g in opt.param_groups:
            g["lr"] = LR * min(1.0, i / 100) * (1 - 0.9 * i / adim)     # ısınma + doğrusal azalma (son lr = 0,1 LR)
        x0 = uretec()
        t = torch.rand(x0.shape[0], device=CIHAZ)
        eps = torch.randn_like(x0)
        xt = (1 - t)[:, None, None, None] * x0 + t[:, None, None, None] * eps
        kayip = F.mse_loss(model(xt, t), eps - x0)
        opt.zero_grad(set_to_none=True)
        kayip.backward()
        torch.nn.utils.clip_grad_norm_(ps, 1.0)
        opt.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1 - EMA)
            for be, bm in zip(ema.buffers(), model.buffers()):
                be.copy_(bm)
        son = 0.98 * son + 0.02 * kayip.item() if i > 1 else kayip.item()
    gecen = time.time() - t0
    print(f"  [{ad}] {adim} adım, {gecen:.0f} sn ({1000 * gecen / max(adim, 1):.0f} ms/adım), son kayıp (üstel ort.) {son:.4f}, "
          f"eğitilen parametre {sum(p.numel() for p in ps)} / toplam {parametre(model)}", flush=True)
    return ema, 1000 * gecen / max(adim, 1)


def olcutler(v, a2, a3, referans):
    """v: (N, F, H, W) [-1, 1]. Döndürür: sözlük."""
    m = ((v + 1) / 2).clamp(0, 1)
    kutle = m.sum(dim=(2, 3))                              # (N, F)
    xs = torch.arange(KENAR, device=v.device).float()
    cx = (m.sum(2) * xs).sum(-1) / (kutle + 1e-6)
    cy = (m.sum(3) * xs).sum(-1) / (kutle + 1e-6)
    t = torch.arange(NF, device=v.device).float()
    A = torch.stack([t, torch.ones_like(t)], 1)            # (F, 2)
    P = torch.linalg.pinv(A)                               # (2, F)
    sonuc = {}
    res = []
    egim = []
    for c in (cx, cy):
        kat = c @ P.T                                      # (N, 2): eğim, kesim
        res.append(((c - kat @ A.T) ** 2).mean(1))
        egim.append(kat[:, 0])
    sonuc["merkez_izi_rms"] = float(torch.sqrt((res[0] + res[1]) / 2).mean())
    ey = torch.stack(egim, 1)
    kay = kutle.min(1).values < 0.5 * kutle.median(1).values
    rms_v = torch.sqrt((res[0] + res[1]) / 2)
    uyum = ((ey - ey.round()).abs().amax(1) < 0.25) & (ey.abs().amax(1) < 1.25) & (rms_v < 0.3) & ~kay
    sonuc["hiz_uyumu"] = float(uyum.float().mean())
    sonuc["kaybolma"] = float(kay.float().mean())
    tah = a2(v.reshape(-1, 1, KENAR, KENAR))[0].argmax(1).reshape(-1, NF)
    sonuc["kimlik_tutarliligi"] = float((tah == tah[:, :1]).all(1).float().mean())
    sonuc["kare_farki"] = float((v[:, 1:] - v[:, :-1]).abs().mean())
    pf = a2(v.reshape(-1, 1, KENAR, KENAR))[1].reshape(-1, NF, 32)
    sonuc["oz_benz"] = float(F.cosine_similarity(pf[:, 1:], pf[:, :-1], dim=-1).mean())
    f2, f3 = ozellik(a2, a3, v)
    mu2, S2 = istatistik(f2)
    mu3, S3 = istatistik(f3)
    sonuc["fid_kare"] = frechet(mu2, S2, referans["mu2"], referans["S2"])
    sonuc["fvd"] = frechet(mu3, S3, referans["mu3"], referans["S3"])
    return sonuc
```

#### Çıktı 1: veri şekli ve maliyet

```
======================================================================
1. Video verisinin şekli ve maliyeti
======================================================================
kısa klip          F= 25 H=576 W=1024: piksel     44.2 M sayı (uint8    42.2 MiB); kare-başına 8x gizil (4 kanal)   0.92 M sayı (fp16    1.8 MiB)
5 sn, 24 kare/sn   F=121 H=576 W=1024: piksel    214.1 M sayı (uint8   204.2 MiB); kare-başına 8x gizil (4 kanal)   4.46 M sayı (fp16    8.5 MiB)
5 sn, 720p         F=121 H=720 W=1280: piksel    334.5 M sayı (uint8   319.0 MiB); kare-başına 8x gizil (4 kanal)   6.97 M sayı (fp16   13.3 MiB)
B = 1, tek video. Bir görüntü F = 1 kareli videodur: aynı şekil, aynı kod yolu.
```

**Okuma.** 121 karelik 576×1024 video 214,1 milyon sayıdır; 8× uzamsal sıkıştırmayla bile 4,46 milyon (tek görüntünün 121 katı).

#### Çıktı 2: elle örnek

```
======================================================================
2. Elle örnek (float64): F = 2 kare, S = 2 token, d = 1, Q = K = V = x
======================================================================
x[f, s]: kare 0 = [1, 0]; kare 1 = [0, 2]
  uzay, kare 0: skorlar =
[[1. 0.]
 [0. 0.]]
    ağırlıklar =
[[0.7311 0.2689]
 [0.5    0.5   ]]
  uzay, kare 1: skorlar =
[[0. 0.]
 [0. 4.]]
    ağırlıklar =
[[0.5   0.5  ]
 [0.018 0.982]]
  uzay çıktısı y[f, s] = [[0.73106, 0.5], [1.0, 1.96403]]
  zaman, konum 0: skorlar =
[[0.53445 0.73106]
 [0.73106 1.     ]]
    ağırlıklar =
[[0.451   0.549  ]
 [0.43317 0.56683]]
  zaman, konum 1: skorlar =
[[0.25    0.98201]
 [0.98201 3.8574 ]]
    ağırlıklar =
[[0.32475 0.67525]
 [0.05338 0.94662]]
  zaman çıktısı z[f, s] = [[0.87871, 1.48858], [0.8835, 1.88587]]
  tam 3B dikkat (4 token birlikte) çıktısı = [[1.44511, 0.75], [0.75, 1.82201]]
  skor girdileri: tam (F S)^2 = 16; uzay F S^2 = 8; zaman S F^2 = 8; ayrıştırılmış toplam = 16
  F = 3, S = 4 için: tam 144; uzay 3*16 = 48; zaman 4*9 = 36; ayrıştırılmış 84; oran 84/144 = 0.5833; 1/F + 1/S = 0.5833
  Jacobian |dy[f,s] / dx[g,r]| (satır = (f,s), sütun = (g,r)), yalnız uzay adımı:
[[1.1243 0.0723 0.     0.    ]
 [0.5    0.75   0.     0.    ]
 [0.     0.     1.5    0.5   ]
 [0.     0.     0.0527 1.1233]]
  uzay + zaman: en küçük |girdi| = 0.026554535098065643 (0'dan büyük: her çıktı her girdiye bağlı)
  yalnız uzay: kare 0 çıktıları kare 1 girdilerinden bağımsız mı:  True
```

**Okuma.** Sayılar "Elle örnek" bölümündeki adımlarla aynıdır. Ayrıştırılmış ve tam dikkat çıktıları farklıdır; yalnız uzay adımının Jacobian'ı blok köşegendir; uzay + zaman sonrası en küçük girdi 0,0266'dır.

#### Çıktı 3: einops ve maske eşdeğerliği

```
======================================================================
3. einops testleri ve ayrıştırılmış dikkat = maskeli tam dikkat (float64)
======================================================================
x şekli (2, 4, 3, 5, 6); uzay görünümü (8, 15, 6) = (B F, H W, C); zaman görünümü (30, 4, 6) = (B H W, F, C)
gidiş-dönüş farkı: uzay 0.0e+00; zaman 0.0e+00
indeks kontrolü: xs[b F + f, h W + w] == x[b, f, h, w]: True; xt[(b H + h) W + w, f] == x[b, f, h, w]: True
hata gösterimi: x.reshape(B H W, F, C) şekli (30, 4, 6) = doğru zaman görünümüyle aynı; değerler farklı: en büyük fark 5.07; yanlis[0, :, 0] = [-2.31, -0.62, 1.14, -1.26] (kare 0..3 değil, bellekte ardışık değerler)
uzay dikkati - maskeli tam dikkat (aynı kare): 8.9e-16
zaman dikkati - maskeli tam dikkat (aynı konum): 6.7e-16
tam dikkat maskesi: izinli çift sayısı (F S)^2 = 3600; uzay maskesi 900 = F S^2 = 900; zaman maskesi 240 = S F^2 = 240
iki adımlı erişim (zaman maskesi x uzay maskesi): doluluk 1.000 (1 = her token her tokene ulaşır)
uzay-uzay iki adım: doluluk 0.250 (= 1/F = 0.250: kareler arası bilgi akmaz)
zaman-uzay sırası: doluluk 1.000
```

**Okuma.** Gidiş-dönüş farkı tam sıfır; indeks formülleri doğru. Uzay ve zaman dikkati, maskeli tam dikkatle 10⁻¹⁵ içinde aynı: ayrıştırılmış blok, tam dikkatin özel bir maskesidir. `reshape` doğru şekli verir ama yanlış görünümdür (fark 5,07).

#### Çıktı 4: FLOP

```
======================================================================
4. FLOP: formül, FlopCounterMode doğrulaması, büyük yapılandırmalar
======================================================================
Formül (MAC = çarpma-toplama; FLOP = 2 MAC): tam blok 4 N d^2 + 2 N^2 d, N = F S; ayrıştırılmış çift (uzay + zaman) 8 N d^2 + 2 F S^2 d + 2 S F^2 d.
(F, H, W, d)         formül FLOP  sayaç FLOP   tam: formül / sayaç   ayrıştırılmış: formül / sayaç
( 2,2,2, 8)  tam       6144 /       6144  ayrıştırılmış       9728 /       9728
( 4,4,4,16)  tam     393216 /     393216  ayrıştırılmış     344064 /     344064
( 8,6,6,32)  tam   12976128 /   12976128  ayrıştırılmış    6340608 /    6340608
(16,4,4,32)  tam   10485760 /   10485760  ayrıştırılmış    5242880 /    5242880
( 5,7,3,24)  tam    1542240 /    1542240  ayrıştırılmış    1229760 /    1229760
formül ve sayaç her yapılandırmada eşit mi: True

Büyük yapılandırmalar (YALNIZ FORMÜL; d = 1152 (DiT-XL genişliği), 8x gizil, yama 2, blok başına):
ad                             F    S     N      tam GFLOP  ayrıştırılmış GFLOP  oran(1 tam)  oran(2 tam)   dikkat matrisi (tam, fp16, kafa başı)   uzay+zaman matrisleri
görüntü 576x1024                     1  2304   2304        48.9            73.4   1.500       0.750          0.01 GiB        0.01 GiB
25 kare, zamansal sıkıştırma yok    25  2304  57600     15899.8          1841.2   0.116       0.058          6.18 GiB        0.25 GiB
25 kare, 4x sıkıştırma (F' = 7)      7  2304  16128      1369.8           514.2   0.375       0.188          0.48 GiB        0.07 GiB
121 kare, 4x sıkıştırma (F' = 31)   31  2304  71424     24265.5          2285.1   0.094       0.047          9.50 GiB        0.31 GiB
121 kare, 720p, 4x (F' = 31)        31  3600 111600     58575.5          4236.9   0.072       0.036         23.20 GiB        0.75 GiB
Yalnız dikkat matrisi terimi (N^2 d ve F S^2 d + S F^2 d) için oran = (F + S)/(F S) = 1/F + 1/S:
  25 kare, zamansal sıkıştırma yok  : 1/F + 1/S = 0.0404
  25 kare, 4x sıkıştırma (F' = 7)   : 1/F + 1/S = 0.1433
  121 kare, 4x sıkıştırma (F' = 31) : 1/F + 1/S = 0.0327
  121 kare, 720p, 4x (F' = 31)      : 1/F + 1/S = 0.0325
```

**Okuma.** Beş yapılandırmada formül ve `FlopCounterMode` birebir eşit. Tek görüntüde ayrıştırılmış çift 1,5 kat pahalıdır, 25 kareli videoda 0,116, 31 gizil karede 0,094. Tam dikkat matrisi 71 424 tokenda kafa başına 9,50 GiB; ayrıştırılmış matrisler toplam 0,31 GiB. Büyük yapılandırma satırları ölçüm değil formüldür.

#### Çıktı 5: zamansal konum

```
======================================================================
5. Zamansal konum kodlaması (float64)
======================================================================
konumsuz zamansal dikkat: ham_dikkat(x[perm]) - ham_dikkat(x)[perm] = 4.4e-16  (permütasyon eşdeğer: kare sırasını bilmez)
sin-cos konumla: aynı fark = 1.988  (artık eşdeğer değil: sıra bilgisi var)
PE(f).PE(g) = sum_k cos(w_k (f - g)): en büyük fark 1.4e-14; PE(f).PE(f) = 32.0 = d/2
PE(f).PE(g), f = 5, g = 0..11: [23.504, 23.934, 25.587, 28.304, 30.917, 32.0, 30.917, 28.304, 25.587, 23.934, 23.504, 23.559]
G'nin her köşegeninde (f - g sabit) en büyük salınım: 2.1e-14
aynı 4 kare, klip başlangıcı 0 ya da 10: girdiye eklenen sin-cos ile çıktı farkı 2.440 (çapraz terim x.PE farka bağlı değil); bağıl yanlılık b[f - g] ile 0.0e+00 (skor yalnız f - g'ye bağlı)
```

**Okuma.** Konumsuz dikkat permütasyon eşdeğer; sin-cos eklenince değil. İç çarpım Σₖ cos(*ω*ₖ(*f* − *g*)), yalnız farka bağlı (köşegen salınımı 10⁻¹⁴). Ama girdiye eklenen konumda çıktı yine mutlak başlangıca bağlı (2,440); bağıl yanlılıkta değil.

#### Çıktı 6: nedensel 3B kodlayıcı

```
======================================================================
6. Nedensel 3B evrişim kodlayıcı (yapı testi; ağırlıklar rastgele, eğitilmedi)
======================================================================
F =   1 -> gizil şekli (1, 4, 1, 4, 4); 1 + (F - 1)/4 = 1
F =   5 -> gizil şekli (1, 4, 2, 4, 4); 1 + (F - 1)/4 = 2
F =   9 -> gizil şekli (1, 4, 3, 4, 4); 1 + (F - 1)/4 = 3
F =  13 -> gizil şekli (1, 4, 4, 4, 4); 1 + (F - 1)/4 = 4
F =  25 -> gizil şekli (1, 4, 7, 4, 4); 1 + (F - 1)/4 = 7
F = 121 -> gizil şekli (1, 4, 31, 4, 4); 1 + (F - 1)/4 = 31
ilk kare ayrı kodlanır: enc(video)[0] - enc(yalnız ilk kare)[0] = 1.4e-17  (F = 1 ise T' = 1: görüntü de aynı kodlayıcıdan geçer)
bağımlılık: satır = çıktı kare j', sütun = girdi kare j (1 = girdideki bozulma çıktıyı değiştirir)
nedensel:
[[1 0 0 0 0 0 0 0 0]
 [1 1 1 1 1 0 0 0 0]
 [1 1 1 1 1 1 1 1 1]]
nedensel olmayan ('same' dolgu):
[[1 1 1 1 1 1 1 1 0]
 [1 1 1 1 1 1 1 1 1]
 [0 1 1 1 1 1 1 1 1]]
F = 25, 576x1024: kod çözülen gizil T' = 7, sayı oranı 171.4 (uzay 8x8, zaman 4x, kanal 3 -> 4)
F = 121, 576x1024: kod çözülen gizil T' = 31, sayı oranı 187.4 (uzay 8x8, zaman 4x, kanal 3 -> 4)
```

**Okuma.** *T*′ = 1 + (*F* − 1)/4 her *F* için. İlk gizil kare yalnız ilk kareden gelir (fark 10⁻¹⁷). Nedensel olanda bağımlılık matrisi alt üçgen ve çıktı *j*′ en çok girdi 4*j*′'ye kadar bakar; nedensel olmayanda çıktı 0 neredeyse bütün klibe bakar. Ağırlıklar eğitilmedi: bu bir yapı ve sıkıştırma testidir, yeniden kurma kalitesi hakkında bir şey söylemez.

#### Çıktı 7: deney

```
======================================================================
7. Deney: sentetik hareketli MNIST (8 kare, 20x20, sabit tamsayı hız)
======================================================================
Veri: rakam 12x12 (MNIST, alan örneklemesi), tuval 20x20, 8 kare, hız (vx, vy) in {-1, 0, 1}^2 piksel/kare, tuvalin içinde kalır.
Model: d = 128, 4 kafa, yama 4 (S = 25 token/kare, N = 200 token/video), uzay bloğu 3; kayıp akış eşleme (t = 0 veri, t = 1 gürültü), Euler 30 adım, batch 128, Adam 0.001 (100 adım ısınma, sonra doğrusal azalma).
Ölçüt ağları: 2B rakam sınıflandırıcısı test doğruluğu 0.947 (kare 3); 3B hız sınıflandırıcısı (9 sınıf) 1.000

Eğitim:
  [A kare-kare (zamansal blok yok)] 1500 adım, 35 sn (24 ms/adım), son kayıp (üstel ort.) 0.1460, eğitilen parametre 927760 / toplam 927760
  şişirme: A'nın 41 tensörü aktarıldı; yeni (zamansal) tensör sayısı 30; beklenmeyen 0
  kimlik testi (zamansal kapı = 0, zamansal konum zamansal bloğun girdisinde): |A(x) - şişirilmiş(x)| en büyük: TF32 kapalı 2.2e-05; TF32 açık 1.2e-02; çıktının en büyük mutlak değeri 5.23
  hata gösterimi: zamansal konum uzay akışının girişine eklenirse (kapı yine 0): |A(x) - şişirilmiş(x)| = 4.975 (A'nın gördüğü girdi değişti)
  adım 0 gradyan normları, zamansal blok 0: kapı üreten mod.1 ağırlığı 1.890e-02 (sıfır olmayan); dikkat qkv 0.000e+00, MLP 0.000e+00 (kapı sıfır -> sıfır)
  [B şişirilmiş, yalnız zamansal bloklar eğitilir] 1500 adım, 61 sn (41 ms/adım), son kayıp (üstel ort.) 0.1163, eğitilen parametre 890496 / toplam 1818256
  [B' şişirilmiş, tüm ağırlıklar ince ayar] 1500 adım, 70 sn (46 ms/adım), son kayıp (üstel ort.) 0.1093, eğitilen parametre 1818256 / toplam 1818256
  [C ayrıştırılmış, sıfırdan] 3000 adım, 138 sn (46 ms/adım), son kayıp (üstel ort.) 0.1014, eğitilen parametre 1818256 / toplam 1818256
  [D tam 3B dikkat, sıfırdan] 3000 adım, 132 sn (44 ms/adım), son kayıp (üstel ort.) 0.0809, eğitilen parametre 1818256 / toplam 1818256
  parametre sayıları: A 927760; ayrıştırılmış 1818256; tam 3B 1818256

Ölçütler (N_gerçek = 1000 referans; üretilen N = 512; FID-kare ve FVD: 32 boyutlu öznitelik, küçük örnekte yukarı yanlı)
satır                                merkez-izi-RMS  hız-uyumu  kaybolma  kimlik-tut.  ardışık-kos.  kare-farkı  FID-kare     FVD
gerçek (2. yarı)                            0.002      1.000     0.000       0.911        0.989      0.072      2.63     53.38
gerçek, kareler karıştırılmış               1.607      0.118     0.000       0.911        0.973      0.111      2.63   6207.10
gerçek, kareler tersine                     0.002      1.000     0.000       0.911        0.989      0.072      2.63    120.05
gerçek, her karede ayrı rakam               1.999      0.000     0.309       0.000        0.642      0.147    241.46   4118.90
A kare-kare                                 1.780      0.000     0.170       0.000        0.819      0.137    485.84   6407.29
B şişirilmiş (yalnız zamansal)              0.405      0.094     0.008       0.004        0.881      0.071    399.16   1624.97
B' şişirilmiş (hepsi)                       0.360      0.148     0.002       0.002        0.878      0.068    384.61   1671.83
C ayrıştırılmış (sıfırdan)                  0.286      0.207     0.000       0.004        0.893      0.065    354.36   1477.61
D tam 3B (sıfırdan)                         0.204      0.863     0.000       0.100        0.903      0.063    337.08   2198.14
süre/adım (ms, batch 128): A 24; B 41; B' 46; C 46; D 44
```

![Gerçek iki video ve beş modelin ürettiği ikişer video; satır başına sekiz kare](gorsel/k5-sek-03.png)

*Şekil 3. Gerçek iki hareketli rakam videosu (üstte) ve her modelin ürettiği ikişer video (aynı gürültü tohumu 7). A kare-kare: kareler arasında hiçbir bağ yok, her kare başka bir leke. B, B', C, D: kareler arasında bütünlük var (aynı leke biçimi kayarak ve değişerek sürer); ama rakamlar tanınır bir şekilde oturmamış: üretim kalitesi düşük (kısa eğitim, küçük model).*

![Dokuz satır için merkez izi RMS, kimlik tutarlılığı ve mini-FVD çubuk grafikleri](gorsel/k5-sek-04.png)

*Şekil 4. Ölçütler (çıktı 7). Merkez izi RMS ve mini-FVD zamansal modelleri kare-kare modelden net ayırır. Kimlik tutarlılığı panelinde üretilen satırlar sıfıra yakındır: üretilen rakamlar sınıflandırıcıya "rakam" gibi görünmediğinden bu ölçüt burada ayırt edici değildir (gerçek videoda 0,911).*

**Okuma.**

- **Şişirme kimliği.** Kapılar sıfırken şişirilmiş model kare-kare modelle TF32 kapalıyken 2,2·10⁻⁵ içinde aynıdır (çıktı en çok 5,23); TF32 açıkken fark 1,2·10⁻². Zamansal konum uzay akışının girişine eklenseydi fark 4,975 olurdu. Adım 0'da kapıyı üreten ağırlığın gradyan normu 1,890·10⁻², zamansal `qkv` ve MLP gradyanı tam 0.
- **Zamansal katman şart.** A (bağımsız kareler): merkez izi RMS 1,780 piksel, kaybolma oranı (bir karenin boşalması) 0,170, hız uyumu 0. Aynı ölçütlerle "her karede ayrı rakam"lı gerçek video RMS 1,999: A, bağımsız kareler kadar tutarsız. Zamansal modeller RMS'i 0,204-0,405'e indirir; kaybolma ≤ 0,008. Ardışık kosinüs 0,819 → 0,878-0,903 (gerçek 0,989). Bağımsız kareli videoda 0,642, A'da 0,819: A'nın kareleri benzer lekeler olduğu için kosinüs yüksek kalır; bu ölçüt tek başına yetmez.
- **Yalnız zamansal katmanları eğitmek yeter mi?** B (890 496 eğitilen parametre) ile B' (tüm 1 818 256): RMS 0,405 ve 0,360, FVD 1624,97 ve 1671,83, FID-kare 399,16 ve 384,61. Yakın. Uzayı donuk tutmak bu küçük kurulumda pek şey kaybettirmez; ince ayar RMS ve FID-kare'de biraz iyi.
- **Şişirme mi, sıfırdan mı?** Aynı toplam adımda (3000) C (sıfırdan) RMS 0,286, FVD 1477,61, FID-kare 354,36 ile B ve B'den biraz iyidir. Şişirmenin asıl avantajı bu deneyde sınanmadı: burada video verisi sınırsız ve sentetik; gerçekte görüntü verisi video verisinden çok boldur ve şişirme bu bolluğu devreye sokar (SVD §3, üç aşama).
- **Tam 3B ile ayrıştırılmış.** D en iyi hız uyumuna (0,863, C'de 0,207) ve en düşük RMS'e (0,204) sahip; ama mini-FVD'si C'den kötü (2198,14 ve 1477,61) ve FID-kare iyi (337,08). İki ölçüt çelişir. Olası bir neden: zamansal dikkat yalnız *aynı konuma* bakar; nesne kareler arasında kayınca aynı hücre başka bir şeyi görür ve uyumu iki adımda (uzay sonra zaman, birkaç katman boyunca) kurmak gerekir. Tam dikkat, kayan nesneyi doğrudan eşleyebilir. Bu açıklama ayrıca sınanmadı.
- **Süre.** Bu ölçekte (*N* = 200) adım süreleri A 24, B 41, B' 46, C 46, D 44 ms: tam dikkat ucuz, fark yok. Maliyet farkı büyük *N*'de ortaya çıkar (çıktı 8).
- **Güven.** Her model tek tohumla bir kez eğitildi, *N* = 512 örnekle ölçüldü; hata çubuğu yok. A ile geri kalanlar arasındaki büyük fark güvenilir; B, B', C arasındaki küçük farklar ve FVD ile hız uyumunun çelişkisi yorumlanmamalıdır. Ölçütlerin hepsi kendi küçük ağlarımızdan geldiği için ölçekleri makale FVD/FID değerleriyle karşılaştırılamaz.
- **Üretim kalitesi.** FID-kare gerçekte 2,63, üretilen modellerde 337-486: rakamlar iyi oturmamış (Şekil 3). Bu dersin iddiası kare kalitesi değil, *zamansal tutarlılık* farkıdır. Kimlik tutarlılığı ölçütü bu yüzden ayırt edici değil (≤ 0,100).
- **Ölçütlerin duyarlılığı.** Kareleri karıştırılmış gerçek video: FID-kare 2,63 (aynı), FVD 53,38 → 6207,10, RMS 1,607. Kareleri tersine çevrilmiş gerçek video: FVD 120,05, RMS 0,002, hız uyumu 1,000: hız kümesi simetrik olduğundan tersine çevrilmiş video da geçerli bir videodur; ölçütler yönü ayırt etmez ve etmemeli. Her karede ayrı rakam: FID-kare 241,46 (rakam kimliği tutarsız), RMS 1,999.

![Sol: ayrıştırılmış ve tam blok FLOP oranı kare sayısına göre; sağ: tek bloğun tepe belleği, tam ve ayrıştırılmış](gorsel/k5-sek-05.png)

*Şekil 5. Sol: iki ayrıştırılmış dikkat katmanının tek tam katmana oranı (formül, *d* = 1152); *F* arttıkça oran düşer; kesikli çizgi 2: oran bu sınırı aşamaz (iki katmanın projeksiyon maliyeti tek katmanın iki katıdır; bölüm 3, (G6): *S* + *F* ≤ 2*FS*). Sağ: tek blok ileri + geri, tepe bellek (ölçüm; *S* = 256, *d* = 256, ham matris çarpımı).*

#### Çıktı 8: blok düzeyinde ölçüm ve toplam

```
======================================================================
8. Blok düzeyinde süre ve tepe bellek (tek blok, d = 256, 4 kafa, S = 256, B = 1, ham matris çarpımlı dikkat)
======================================================================
F    N      tam ms   tam tepe MiB   ayrıştırılmış (uzay+zaman) ms   tepe MiB   süre oranı
 2    512      2.2          173                    2.9          171       0.74
 4   1024      3.1          201                    3.4          180       0.93
 8   2048      2.7          400                    3.4          200       0.80
16   4096      9.1         1181                    4.4          238       2.06
32   8192     33.5         4281                    3.3          317      10.17
tepe GPU belleği (tüm koşu, şimdiye dek): 0.31 GiB

tepe GPU belleği (tüm betik): 0.31 GiB
toplam süre: 465 sn
```

**Okuma.** *F* = 32 (*N* = 8192): tam dikkat 33,5 ms ve 4281 MiB; ayrıştırılmış çift 3,3 ms ve 317 MiB (süre oranı 10,17, bellek oranı 13,5). Küçük *F*'de (2-8) ayrıştırılmış çift yavaştır (0,74-0,93): iki blok, iki çekirdek çağrısı ve bellek hareketi, FLOP kazancını yutar. (G4) FLOP eşiğini verir, süre eşiğini değil. Ölçüm tek blok, *B* = 1, 5 yineleme ortalamasıdır.

#### Yorum

- **Kanıtlananlar.** Ayrıştırılmış dikkatin maskeli tam dikkat olduğu (10⁻¹⁵); iki adımda tam alıcı alan; FLOP formüllerinin sayaçla birebir uyumu (beş yapılandırma); (G4) eşiği iki örnekte; `einops` görünümlerinin indeks formülleri; sin-cos iç çarpımının yalnız farka bağlılığı; nedensel 3B kodlayıcıda *T*′ = 1 + (*F* − 1)/4 ve ilk karenin ayrı kodlanması; sıfır kapılı şişirmenin kimliği (TF32 kapalı) ve adım-0 gradyan deseni; kare-kare modelin tutarsızlığı ve zamansal blokların bunu düzeltmesi (büyük fark); FID-kare'nin kare sırasına kör, FVD'nin kör olmadığı; *F* = 32'de tam dikkatin 10 kat süre ve 13,5 kat bellek farkı.
- **Kanıtlanmayanlar.** Şişirmenin sıfırdan eğitimden üstünlüğü (burada tersi çıktı; veri sınırsız); tam 3B dikkatin ayrıştırılmış dikkate kalite üstünlüğü (hız uyumu evet, FVD hayır; tek tohum); zamansal dikkatin aynı konuma baktığı için kayan nesneyi zor eşlediği açıklaması; bağıl konum gömmesinin (VDM) sin-cos konumdan iyi olduğu (deneyde yalnız sin-cos kullanıldı). Gerçek FVD (I3D) hesaplanmadı.
- **Eksikler.** Gerçek video verisi, gerçek VAE ile gizil video difüzyonu, SVD'nin ya da başka açık video modellerinin ağırlıklarıyla çıkarım, görüntüden videoya koşullandırma ve doğrusal artan yönlendirmenin eğitimi ve çalıştırılması, yeniden kurma yönlendirmesi (7), 3B VAE'nin eğitimi, nedensel evrişimle birlikte uçtan uca gizil video modeli çalıştırılmadı. İlgili bölümler türetme ve sayım düzeyindedir.

### Sık yapılan hatalar

**Hata 1: Zamansal konumu uzay akışına eklemek ve şişirmenin kimliğini sanmak.** Belirti: kapılar sıfır, ama şişirilmiş model kare-kare modelden farklı çıktı verir; ince ayar baştan bozuk başlar. Neden: konum, uzay bloklarının girdisine karışır ve onlar bunu hiç görmemiştir. Kodda zamansal konum girişe eklenirse fark 4,975 (çıktı 7); yalnız zamansal bloğun girdisine eklenip çıktıdan çıkarılınca 2,2·10⁻⁵ (TF32 kapalı). Ek tuzak: TF32 açıkken aynı test 1,2·10⁻² verir; "kimlik yok" diye yanlış sonuç çıkar.

**Hata 2: Video kalitesini yalnız kare tabanlı FID ile ölçmek.** Belirti: FID iyi, ama video titrer ya da kareler birbirini tutmaz. Neden: FID kareleri ayrı ayrı değerlendirir; sıra bilgisi yoktur. Kodda kareleri karıştırılmış gerçek video: FID-kare 2,63 (aynı), FVD 53,38 → 6207,10. Kareleri bağımsız üretilmiş bir model (A) FVD 6407,29 alır. Çare: zaman öznitelikli ölçüt (FVD), merkez izi gibi göreve özgü ölçütler ve bakarak inceleme.

**Hata 3: Zaman görünümünü reshape ile kurmak.** Belirti: kod çalışır, şekil doğrudur, ama kareler karışmıştır; kayıp düşer ve çıktı garip. Neden: (*B*, *F*, *H*, *W*, *C*) bellek sırasında *F* ekseni *H* *W*'den önce gelir; `reshape` *F*'yi yan yana duran piksellere böler. Kodda en büyük fark 5,07; ilk satırın "kare ekseni" (−2,31; − 0,62; 1,14; − 1,26), yani aynı karedeki komşu pikseller. Çare: `rearrange(x, "b f h w c -> (b h w) f c")` ve gidiş-dönüş testi.

**Hata 4: Zamansal dikkate konum vermemek.** Belirti: model "yaklaşan" ile "uzaklaşan" nesneyi ayırt edemez; kareler karışık da olsa aynı çıktıyı verir. Neden: konumsuz dikkat permütasyon eşdeğerdir. Kodda 4,4·10⁻¹⁶ (çıktı 5). Ayrıca konum eklense de ölçütün yönü ayırt etmesi beklenmez (tersine çevrilmiş videoda FVD yalnız 120,05, simetrik hız kümesi). Çare: zamansal bloğa sin-cos ya da bağıl konum ver; yönün önemli olduğu bir görevde ayrıca yön ölçütü ekle.

**Hata 5: Ayrıştırılmış dikkatin her zaman ucuz olduğunu sanmak.** Belirti: küçük *N*'de ayrıştırılmış blok daha yavaş. Neden: iki dikkat katmanı iki katı doğrusal izdüşüm ister: 8*Nd*². Eşik *N* > 2*d* + *S* + *F* (G4). Tek görüntüde (*F* = 1) oran 1,500; *F* = 2-8 bloklarda ölçülen süre oranı 0,74-0,93; *F* = 32'de 10,17. Küçük videoda tam dikkat ya da tek blok yeterli olabilir.

**Hata 6: Tam 3B dikkatin belleğini hesaba katmamak.** Belirti: uzun videoda ya da yüksek çözünürlükte bellek taşar. Neden: skor matrisi *N*². *F*′ = 31, *S* = 2304 için kafa başı 9,50 GiB (fp16, formül); ölçüm: *N* = 8192 bloğu 4281 MiB, ayrıştırılmış 317 MiB. Flash dikkat bellek eğrisini doğrusallaştırır ama FLOP aynı kalır: (G1) ve (G2) hâlâ geçerlidir.

**Hata 7: İlk kareyi ayrı kodladığını sanıp nedensel olmayan kodlayıcı kullanmak.** Belirti: görüntü ve video aynı gizil uzayda değil; ortak eğitim bozulur. Neden: "same" dolgulu zamansal evrişimde çıktı 0 gelecekteki karelere de bakar. Kodda nedensel olmayan kodlayıcıda çıktı 0 kareler 0-7'ye bağımlı; nedensel olanda yalnız kare 0'a (çıktı 6). Çare: zamanda sola dolgu ve *T*′ = 1 + (*F* − 1)/4.

**Hata 8: Zamansal dikkatin kayan nesneyi doğrudan eşleyeceğini sanmak.** Belirti: nesne konum değiştirdikçe ayrıştırılmış model hareket kuralını yakalayamaz. Neden: zamansal dikkat *aynı* (*h*, *w*) hücresinin kareler boyunca dizisine bakar. Kodda hız uyumu: ayrıştırılmış C 0,207, tam 3B D 0,863 (olası neden; ayrıca sınanmadı). Gerçek modellerde bu, hareket ve kamera kaymasının dikkatli ele alınmasını ister; uzay-zaman yamaları ve tam 3B dikkat (bölüm 10) bir çözüm yönüdür.

**Hata 9: Görüntüden videoya yönlendirmede sabit ölçek.** Belirti: koşul karesiyle tutarsızlık (ölçek küçük) ya da aşırı doygunluk (ölçek büyük). Neden: SVD'ye göre tek bir ölçek her kare için uygun değildir; ölçeği kare ekseni boyunca küçükten büyüğe doğrusal artırmak yardımcı olur (Ek D.4.1). Bu derste eğitilmedi ve ölçülmedi; makalenin bildirimidir.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Elle örnekte (*F* = 2, *S* = 2, *d* = 1, *Q* = *K* = *V* = *x*, kare 1 = (0; 2)) uzay adımında kare 1'in ikinci tokenının çıktısı kaçtır?

a) 1,0

b) 1,96403

c) 0,98201

d) 2,0

**Soru 2.** *F* = 16, *S* = 1024, *d* = 1024 için ayrıştırılmış dikkat çifti (iki katman) tek tam 3B dikkat katmanına göre MAC cinsinden ne kadardır?

a) Yaklaşık 0,0635 kat: yalnız dikkat terimi oranı 1/*F* + 1/*S* tüm maliyete eşittir

b) Yaklaşık 1,44 kat: iki katman olduğu için pahalıdır

c) Yaklaşık 0,139 kat: iki tam katmanla kıyas

d) Yaklaşık 0,279 kat: *N* = 16 384 > 2*d* + *S* + *F* = 3088 olduğundan ucuzdur

**Soru 3.** Nedensel 4× zamansal sıkıştıran 3B kodlayıcı, ilk kare ayrı kodlanmak üzere *F* = 65 kareli videoya uygulanıyor. Kaç gizil kare üretir?

a) 17

b) 16

c) 16,25 (kesirli)

d) 13

**Soru 4.** Kareleri karıştırılmış gerçek videoda FID-kare 2,63 (karıştırılmamış gerçekle aynı), mini-FVD 53,38 → 6207,10. En doğru yorum?

a) Kareler bozulmuştur, bu yüzden her iki ölçüt de bozulmayı yakalamalıydı; FID-kare hatalıdır

b) FVD yalnız kare kalitesini ölçer, bu yüzden büyük değer çıkmıştır

c) FID-kare her kareye ayrı bakar ve karıştırma kare dağılımını değiştirmez; FVD zaman öznitelikleri içerir ve sırayı yakalar

d) İki ölçüt de aynı bilgiyi taşır; fark rastgele gürültüdür

**Soru 5.** Şişirilmiş modelde zamansal blok kapısı sıfırken adım 0 gradyanları için hangisi doğrudur (çıktı 7)?

a) Zamansal `qkv` ve kapı üreten ağırlık gradyan alır, çünkü zamansal blok çıktıya katılır

b) Kapı üreten ağırlığın gradyanı sıfırdan büyük (1,890·10⁻²); zamansal `qkv` ve MLP gradyanı tam sıfırdır

c) Hiçbir zamansal parametre gradyan almaz; model hiç öğrenemez

d) Yalnız uzay bloklarının ağırlıkları gradyan alır

### Kendin yap

1. **Eşik ve oran.** *d* = 768, *S* = 1024, *F* = 16 için tam 3B dikkat katmanı ile ayrıştırılmış çiftin MAC'ını, oranı ve (G4) eşiğini hesapla. Skor matrisi belleği (fp16, kafa başı) kaç GiB? **Cevap:**  *N* = 16 384. Tam: 4*Nd*² + 2*N*²*d* = 4·16 384·768² + 2·16 384²·768 = 3,866·10¹⁰ + 4,123·10¹¹ = 4,510·10¹¹ MAC, yani 901,9 GFLOP. Ayrıştırılmış: 8*Nd*² + 2*FS*²*d* + 2*SF*²*d* = 7,731·10¹⁰ + 2,577·10¹⁰ + 4,0·10⁸ = 1,035·10¹¹ MAC, yani 207,0 GFLOP. Oran 0,2295; iki tam katmanla oran 0,1147. Eşik 2*d* + *S* + *F* = 1536 + 1024 + 16 = 2576; *N* > 2576, ayrıştırılmış ucuz. Bellek: tam 2*N*²/2³⁰ = 0,5 GiB; ayrıştırılmış (*FS*² + *SF*²)·2/2³⁰ = 0,0317 GiB.
2. **Nedensel VAE ve token sayısı.** *F* = 33, 480×832 video; zamanda 4×, uzayda 8× sıkıştıran nedensel 3B kodlayıcı (kanal 3 → 4); sonra yama *p* = 2, *p*ₜ = 1. *T*′, gizil boyut, *S*, *N* ve sayı sıkıştırma oranı kaçtır? *d* = 1152 için ayrıştırılmış dikkat tek tam katmandan ucuz mu? **Cevap:**  *T*′ = 1 + (33 − 1)/4 = 9. Gizil kare 60×104×4. *S* = (60/2)(104/2) = 30·52 = 1560; *N* = 9·1560 = 14 040. Oran 33·3·480·832/(9·4·60·104) = 39 536 640/224 640 = 176,0. (G4): `2d+S+F'=2304+1560+9=3873< 14 040`: ayrıştırılmış çift tek tam katmandan ucuz.
3. **Kapı gradyanı.** Skaler zamansal "blok": *h* = *x* + *g* *a*, *a* = *wx*. *x* = 1, *w* = 0,5, *g* = 0, hedef *y* = 2, *L* = (1/2)(*h* − *y*)², SGD *η* = 0,1. Adım 0'da ∂*L*/∂*g* ve ∂*L*/∂*w* kaçtır? Bir adım sonra *g*, *h*, yeni ∂*L*/∂*w*? **Cevap:**  *a* = 0,5, *h* = 1, *h* − *y* = −1. ∂*L*/∂*g* = (*h* − *y*) *a* = −0,5; ∂*L*/∂*w* = (*h* − *y*) *g* *x* = 0. Güncelleme: *g* = 0 − 0,1·(−0,5) = 0,05; *w* aynı. *h* = 1 + 0,05·0,5 = 1,025; *h* − *y* = −0,975. Yeni ∂*L*/∂*w* = (−0,975)·0,05·1 = −0,04875: artık sıfırdan farklı. Konu 3 ve 4'teki aynı açılma, burada zamansal blok için.

Takıldığın adımı not al ve sor: "Konu 5, şu adımı anlamadım". Elle örnekte uzay ve zaman adımlarını kâğıtta kendin yap: hangi adımda kare 1'in bilgisi kare 0'ın çıktısına girer? Ders 6.7'de uzay üç boyutlu olur: NeRF, görüntülerden bir sahneyi hacimsel olarak kurar ve aynı "uzay + ışın boyunca birleştirme" ilkesini kullanır.

## Cevaplar

### Konu 1: Difüzyon damıtma: ilerlemeli, DMD ve ADD

#### Önce hatırla

**Soru 1.** Evet. *η* = 0 için güncelleme *σ*ₜ-gürültüsüz, *x*ₜ'nin işlevidir: `x_T ↦ x_0` haritası ağ sabitken tek bir kesin haritadır. Aynı gürültü her seferinde aynı görüntüyü verir. Bu harita olasılık akışı ODE'sinin ayrık integrasyonudur (Ders 6.3). Bu derste ilerlemeli damıtma yalnız bu deterministik haritayı kullanır: iki adımın bileşkesi de kesin bir sayıdır.

**Soru 2.** İki: *ε*(*x*, *c*) ve *ε*(*x*). *ε̃* = (1 + *w*)*ε*(*x*, *c*) − *w* *ε*(*x*). *w* büyüdükçe örnekler koşula daha sadık, daha az çeşitli olur (*p*(*x*|*c*) *p*(*c*|*x*)ʷ keskinleşmesi). Bu derste *w* bu biçimdedir (Diffusers'ın `guidance_scale` değeri 1 + *w*). Yönlendirme damıtması iki çağrıyı bire indirir.

**Soru 3.** SD3 (2403.03206): *z*ₜ = (1 − *t*)*x*₀ + *tε*, yani *t* = 0 veri, *t* = 1 gürültü. PD ve DMD de aynı yönü kullanır: *z*ₜ = *α*ₜ*x* + *σ*ₜ*ε*, *t* = 1 gürültü. Ders 6.4'teki Rectified Flow (2209.03003) ise *t* = 0 gürültüdür. Bu derste yalnız "*t* = 1 gürültü" kuralı geçerlidir. Damıtma mimariyi değil eğitim hedefini değiştirir; Ders 6.5'teki MMDiT de damıtılabilir (bölüm 7).

#### Kendini sına

**Soru 1: b)** Doğru: payda sin((*π*/2*N*))/*σ*ₜ = sin(*π*/8)/sin(*π*/4) = 0,382683/0,707107 = 0,541196. Doğrudan: `α_(t′′) = 0,923880`, `σ_(t′′)/σ_t = 0,541196`, *α*ₜ = 0,707107; 0,923880 − 0,541196·0,707107 = 0,541197. 0,382683 *σ*ₜ'ye bölmeyi unutmaktır. 0,707107 = *σ*ₜ; `0,923880 = α_(t′′)` tek başına.

**Soru 2: c)** Doğru: PD Ek G. İki stokastik adımın bileşkesi bir karışım/Gauss olmayan dağılımdır; tek bir DDPM adımı Gauss çekirdeğidir. Eşitleme yalnız iki adımı da deterministik harita olan DDIM'de tam yapılır. Birinci seçenek yanlış: *x̂* ve *ε̂* birbirine çevrilir. İkinci ve dördüncü seçeneğin yöntemle ilgisi yok.

**Soru 3: a)** Doğru: *ε*-kaybı *α*²/*σ*²‖*x* − *x̂*‖² (PD (9)): *t* = 1'de 0. *v*-kaybı *σ*⁻²‖*x* − *x̂*‖² = (1 + *α*²/*σ*²)‖*x* − *x̂*‖²: *t* = 1'de 1. Tek adımlı öğrencinin tek girdisi bu nokta olduğundan *ε*-kaybı öğretmen sinyali vermez.

**Soru 4: d)** Doğru: (7)'den *x*'e gelen gradyan `w_tα_t(s_(fake)−s_(real))=α_t(−0,5−1,5)=−2α_t< 0`. Gradyan inişi *x*'i gradyanın tersine, yani artış yönüne iter: *s*ᵣₑₐₗ > 0 pozitif yönde bir mod olduğunu söyler, üretici oraya kayar. Birinci ve üçüncü seçenek işareti ters okur; ikincisi farkı sıfır sanır.

**Soru 5: c)** Doğru: 1c: rastgele 293,6, önceden eğitilmiş 20,6. 1d: ℒ*adv* 20,8; ℒ*distill* 315,6; ikisi birlikte 20,6 (üstel ağırlık). Sayılar ters okununca birinci, ikinci ve dördüncü seçenek çıkar. Oyuncak kodda aynı sıra görünür: yalnız skor damıtma tek moda çöker (kod bölüm 7).

### Konu 2: Tutarlılık modelleri ve tek adımlı üretim

#### Önce hatırla

**Soru 1.** ODE *dx* = [*f* − (1/2)*g*²∇ln *p*ₜ] *dt* (2011.13456 (13)) SDE ile aynı marjinal dağılımları *p*ₜ verir; ama deterministiktir. Her başlangıç noktasının tek bir yörüngesi vardır. EDM seçiminde (1/2)*g*² = *t* olur: *dx*/*dt* = −*t*∇ln *p*ₜ(*x*). Bu derste "yörünge" bu eğridir. Tutarlılık modeli bu yörünge boyunca sabit kalan bir fonksiyonu öğrenir.

**Soru 2.** `x_σ = x_0 + σz` için `∇ln p_σ (x) = (D(x; σ) − x)/σ^2` (Tweedie, Ders 6.3). EDM ağı `D_θ = c_(skip) (σ)x + c_out (σ)F_θ (c_in x; c_(noise))` biçimindedir; çarpanlar girdi, çıktı ve hedef varyanslarını 1'e yakın tutar (`c_(skip) = σ_d^2/(σ^2 + σ_d^2)`). Bu derste aynı iskelet var, ama *c*ₛₖᵢₚ başka bir amaçla değişir: sınır koşulu.

**Soru 3.** İlerlemeli damıtma (PD) öğretmenin iki adımını öğrencinin bir adımına eşitler; harita korunur, ama her tur bir öğretmen ister ve adım sayısı yarılanır. DMD haritayı değil dağılımı eşler. Tutarlılık modeli PD gibi öğretmenin yörüngesine bağlıdır; ama tek turda, doğrudan "yörüngenin son noktasını" tahmin eder. Öğretmen bile gerekmeyebilir (CT, MeanFlow).

#### Kendini sına

**Soru 1: b)** Doğru: *c*ₛₖᵢₚ = 0,25/((0,498)² + 0,25) = 0,502004; *c*ₒᵤₜ = 0,5·0,498/√(0,5) = 0,352139. Birinci seçenek EDM'nin özgün çarpanlarıdır (*t* − *ε* kaydırması yok). Üçüncü seçenek *t* = 1 değerleri. Dördüncü yalnız *t* = *ε* için doğrudur.

**Soru 2: c)** Doğru: *dx*/*dt* = (*x* − *D*)/*t* = (3 − 1,4)/2 = 0,8; *x̂* = 3 + (1 − 2)·0,8 = 2,2. 1,4 iki hatadan çıkar: *D*'yi komşu sanmak ya da *t*ₙ₊₁ yerine *t*ₙ'e bölmek. 3,8 işareti ters alır (*t*ₙ − *t*ₙ₊₁ negatiftir). 1,6 yalnız *x* − *D* farkıdır.

**Soru 3: a)** Doğru: `s ≈ −(x_(t_(n+1)) − x)/t_(n+1)^2` ⇒ Φ = −*t*ₙ₊₁*s* = *z* ve `x̂ = x_(t_(n+1)) + (t_n − t_(n+1))z = x + t_n z`. İkinci seçenek yalnız adım artığıdır (*x* eksik). Üçüncü seçenek öğretmenin sonsal ortalamasıdır (skorun tamamı, tek örnek değil). Dördüncü seçenek adımı atlar.

**Soru 4: d)** Doğru: *z*₀ = *z*₁ − (*t* − *r*)*u* = 0,9 + 0,55 = 1,45, tam akışın sonucu. Anlık hızla Euler 0,9 + 0,1 = 1,0; fark 0,45, yörüngenin eğriliğidir. 0,35 işareti ters alır (0,9 − 0,55). Üçüncü seçenek Euler'in tam olduğunu varsayar.

**Soru 5: b)** Doğru: LCM §4.3 iki yönü de söyler: *k* = 1 yavaş yakınsar; çok büyük *k* çözücü hatası getirir. Burada *k* = 5 en iyi, *k* = 1 ve *k* = 20 ≈ 0,20. (Tek tohum; fark büyük ama kesin değil; makale SD'de *k* = 20 ve DDIM çözücüsüyle çalışır.) Birinci ve dördüncü seçenek *k*'yi tek yönde yorumlar. Üçüncü seçenek ölçülen farkı yok sayar.

### Konu 3: ControlNet ile koşullu kontrol

#### Önce hatırla

**Soru 1.** Aynı ağın hem koşullu *ε*(*x*ₜ, *c*) hem koşulsuz ε(*x**t*, ∅) çıktısını öğrenmesi için etiket ya da istem olasılık `p_(uncond)` ile boş simgeyle değiştirilir (Ders 6.3'te 0,1). Çıkarımda ε̃ = (1 + *w*)ε*c* − *w* ε∅ (2207.12598); Diffusers'ın `guidance_scale` değeri *s* = 1 + *w*'dur. Bu derste ControlNet'in kendi eğitim kuralı farklıdır: istem %50 olasılıkla boşaltılır. Bu iki sayıyı karıştırma.

**Soru 2.** Kapı *α* (ve son doğrusal katman) sıfır başlatılır; blok *x* + *α*·*f*(*x*) = *x* olur (2212.09748 §3.2). Kapının kendisi gradyan alır (∂*L*/∂*α* = *g*·*f*(*x*) ≠ 0); ama *f* içindeki ağırlıklar ilk adımda gradyan almaz, çünkü ∂*L*/∂*f* = *α* *g* = 0. Bu dersteki sıfır evrişim aynı kalıptır: sıfır katman çıktıyı korur, kendisi öğrenir, ardından önceki katmanlar açılır.

**Soru 3.** MMDiT'te metin tokenları ve görüntü tokenları iki ayrı ağırlık kümesiyle işlenir ve ortak dikkatte birleşir; koşul bağlam dizisinin parçasıdır. Uzamsal koşul görüntüsü de yama tokenlarına çevrilip diziye eklenebilir: bu "bağlam tokenı" yoludur ve ağın yeniden eğitilmesini gerektirir. ControlNet ise taban ağı hiç değiştirmeden yanına ekler. Bu derste ikisini karşılaştıracağız (bölüm 8).

#### Kendini sına

**Soru 1: b)** Doğru: `y_c = 3`, *g* = 2(3 − 4) = −2. `∂L/∂b = g w_c (x + ac + β_1) = −2·2·1,5 = −6`. `∂L/∂a = g b w_cc = 0` (çünkü *b* = 0). Birinci seçenek rolleri ters alır. Üçüncü seçenek "sıfır katman hiç gradyan almaz" yanılgısıdır: *Z*₂ kendi parametreleri için gradyan alır. Dördüncü seçenek *b* çarpanını unutur.

**Soru 2: a)** Doğru: 2(32² + 32) + 2(64² + 64) + 3(128² + 128) = 2 112 + 8 320 + 49 536 = 59 968. 59 392 sapmaları unutur. 43 456 orta bloğun *Z*₂'sini eksik sayar (üç yerine iki 128'lik). 61 024 girdi *Z*₁'i (1 056) de ekler; soru yalnız *Z*₂'yi sorar.

**Soru 3: a)** Doğru: `β_cfg = 1 + w` ⇒ `w = β_cfg − 1 = 6,5`. 7,5 iki yazımı aynı sanmaktır. 8,5 işareti ters alır. 0,133 = 1/7,5 alakasızdır.

**Soru 4: b)** Doğru: *W*₂ ≠ 0 olunca kopya ve *Z*₁ açılır; ama ∂*L*/∂*E* = *W*₁ᵀ(·) ve *W*₁ hâlâ 0'dır. *E* ancak adım 2'de açılır (1,613·10⁻⁸). Birinci seçenek adım 0'ın durumudur. Üçüncü seçenek adım 2'nin. Dördüncü seçenek zincir sırasını tersine çevirir.

**Soru 5: c)** Doğru: F1 *s* = 0,5'te doymuştur (0,9923); sınıf doğruluğu 0,9160 ve *s* = 1'de 0,9760'a çıkar. Birinci seçenek yanlış: *s* = 0'dan 0,25'e F1 0,7258 → 0,8809 olur, etki büyüktür. İkinci seçenek yanlış: tanınırlık *s* = 0,25'te 0,9448'den 0,9275'e düşer, her zaman artmaz. Dördüncü seçenek yanlış: *s* = 2 için tanınırlık 0,9846, bozulma yok.

### Konu 4: LoRA ile üretken modelde ince ayar

#### Önce hatırla

**Soru 1.** *y* = *Wx* + *b* için ∂*L*/∂*W* = *g* *x*ᵀ ≠ 0, ∂*L*/∂*b* = *g* ≠ 0, ∂*L*/∂*x* = *W*ᵀ*g* = 0. Sıfır katman *kendi* parametreleri için gradyan alır, kendinden *önceki* katmanlara geçirmez. Bir adımdan sonra *W* ≠ 0 olur ve öndeki katmanlar açılır. Bu derste aynı kalıp iki çarpanlı biçimde döner: Δ*W* = *BA*'da *B* = 0 iken *A*'nın gradyanı sıfırdır, *B*'ninki değildir.

**Soru 2.** Her blokta dikkatin `qkv` (*d* → 3*d*) ve çıkış (*d* → *d*) katmanları, MLP'nin iki katmanı (*d* → 4*d*, 4*d* → *d*) ve adaLN modülasyonunun *d* → 6*d* katmanı vardır. Kapı *α* sıfır başlatılır ve blok *x* + *αF*(*x*) = *x* olur (2212.09748 §3.2). LoRA'nın *B* = 0 ilklemesi aynı fikirdir: eklenen dal başlangıçta çıktıyı değiştirmez.

**Soru 3.** rank(*BA*) ≤ min(rank *B*, rank *A*) ≤ *r*. *BA* bir *d*×*k* matristir ama yalnız *r*(*d* + *k*) serbest sayı taşır; tam matris *dk* sayı. Oran *r*(*d* + *k*)/(*dk*). *d* = *k* = 1152, *r* = 8 için 16/1152 ≈ %1,39.

#### Kendini sına

**Soru 1: c)** Doğru: *B*⁽¹⁾ = (0,1; 0,15), *g*⁽¹⁾ = (−0,9; − 1,35). *s* *B*ᵀ*g* = 2 (−0,09 − 0,2025) = −0,585; ilk eleman −0,585·*x*₁ = −0,585. Birinci seçenek adım 0'ın değeridir (*B* = 0). İkinci seçenek ∂*L*/∂*B*'nin ilk elemanıdır (−0,9). Dördüncü seçenek ∂*L*/∂*A*'nın ikinci elemanıdır (−0,585·0,5).

**Soru 2: b)** Doğru: blok başına *r*(*d* + 3*d*) + *r*(*d* + *d*) = 6*rd* = 6·16·1152 = 110 592; 28 blokta 3 096 576. 2 064 384 yalnız qkv'dir (4*rd*). 11 870 208 MLP ve adaLN dahil tüm doğrusal katmanlardır (23*rd*). 774 144 *r* = 4'tür.

**Soru 3: a)** Doğru: Adam'ın ilk adımı gradyan büyüklüğünden bağımsızdır; Δ*W* = *s* Δ*B* *A* yalnız *α*·lr/*r*'ye bağlıdır. 16·5·10⁻⁴ = 8·10⁻³: aynı (kodda göreli fark 4,3·10⁻⁵). (16; 10⁻³) iki katıdır; (4; 10⁻³) yarısıdır; (8; 2·10⁻³) iki katıdır (kodda göreli fark 1,00).

**Soru 4: d)** Doğru: hedef sınıfta fark 0,005 (std ≈ 0,05 içinde); eski sınıflarda 0,020 → 0,882. Birinci seçenek yanlış: hedefteki fark gürültüdür. İkinci seçenek yanlış: öncülsüz 0,020'ye çöker. Üçüncü seçenek yanlış: LoRA'da da 0,755 → 0,945 olur.

**Soru 5: c)** Doğru: *s* = 0'dan 1'e hedef 0,211 → 0,789 artar, eski sınıflar 0,9525 → 0,760 düşer; *s* = 2'de hedef de 0,621'e düşer. Birinci seçenek eski sınıflar için yanlış. İkinci seçenek yanlış. Dördüncü seçenek yanlış: merge *W*₀ + *λ* (*α*/*r*)*BA* ile istenen *λ*'da yapılır; `birlestir(model, olcek)` bunu yapar.

### Konu 5: Video üretimi: zamansal dikkat ve video difüzyonu

#### Önce hatırla

**Soru 1.** 64×64×4 = 16 384 sayı. Girdi 512·512·3 = 786 432 sayı. Oran 786 432/16 384 = 48. Bu derste aynı fikir zamana da uzanır: video kodlayıcısı kare sayısını da sıkıştırır (bölüm 9).

**Soru 2.** *T* = (*I*/*p*)² token. Skor matrisi *T*² girdi. *I* = 64, *p* = 2: *T* = 1024, *T*² = 1 048 576. Dikkat maliyeti token sayısının karesiyle büyür: bu dersin bütün sorusu budur, çünkü video token sayısını *F* kat çoğaltır.

**Soru 3.** *x* ← *x* + *g* *F*(*x*) ve *g* = 0 ise çıktı *x*. ∂*L*/∂*g* = (∂*L*/∂*h*)ᵀ*F*(*x*) ≠ 0 (kapı gradyan alır), `∂L/∂W_F = g·(…) = 0` (dikkat ağırlıkları almaz). LoRA'daki *B* = 0 ile aynı kalıptır: sıfır çarpan eklenen dalı kapatır, ama kendi gradyanı akar. Bölüm 7'de zamansal blokları bu kalıpla ekleyeceksin.

#### Kendini sına

**Soru 1: b)** Doğru: skorlar (0·2, 2·2) = (0, 4); softmax (0,0180; 0,9820); çıktı 0,0180·0 + 0,9820·2 = 1,96403. Birinci seçenek aynı karenin birinci tokenının çıktısıdır (0,5·0 + 0,5·2). Üçüncü seçenek ağırlıktır, çıktı değil. Dördüncü seçenek karıştırmanın hiç olmadığı durumdur.

**Soru 2: d)** Doğru: *N* = 16 384. Tam: 4*Nd*² + 2*N*²*d*. Ayrıştırılmış: 8*Nd*² + 2*FS*²*d* + 2*SF*²*d*. Oran 0,2786. Birinci seçenek yalnız dikkat terimini (1/16 + 1/1024 = 0,0635) alır; projeksiyon terimi 8*Nd*²'yi unutur. İkinci seçenek (G4) eşiğini ters yorumlar. Üçüncü seçenek (0,139 = 0,2786/2) iki *tam* katmanla orandır, soru tek katmanı sorar.

**Soru 3: a)** Doğru: *T*′ = 1 + (*F* − 1)/4 = 1 + 64/4 = 17 (çıktı 6'da *F* = 25 → 7, *F* = 121 → 31 aynı kural). İkinci seçenek ilk karenin ayrı kodlandığını unutur: 64/4 = 16 yalnız sonraki kareleri sayar, ilk kare +1 ekler. Üçüncü seçenek kesirli kare olamaz. Dördüncü seçenek 5× sıkıştırma (65/5) varsayar.

**Soru 4: c)** Doğru: karıştırılan karelerin her biri hâlâ gerçek bir kare; kare tabanlı ölçüt aynı kalır. FVD'nin 3B öznitelikleri hareket tutarlılığına duyarlıdır. Birinci seçenek yanlış: kareler bozulmadı, sıraları bozuldu. İkinci seçenek ters. Dördüncü seçenek yanlış: gerçek-gerçek tabanı 53,38'dir; 6207,10 bunun yüz katından fazladır.

**Soru 5: b)** Doğru: ∂*L*/∂*g* = *r*ᵀ*F*ₜ(*z*) ≠ 0; ∂*L*/∂*W*ₜ = *g*·(…) = 0. Birinci seçenek `qkv` için yanlış. Üçüncü seçenek yanlış: kapı bir adım sonra açılır ve dikkat ağırlıkları gradyan almaya başlar. Dördüncü seçenek yanlış: uzay blokları da gradyan alır (tüm ağırlıkları eğiten B' modelinde; yalnız zamansal blokları eğiten B modelinde uzay donuktur), ama bu sorunun konusu zamansal blok.

## Ders özeti

- Gauss veride *t* = 1, *t*′ = 0,75, *t*″ = 0,5 için öğretmenin ilk DDIM adımı *z**t*′ = 1,306563, ikinci adımı *x̂* = 1,099294 ve *z**t*″ = 1,455343 verir. Hedef *x̃*'in payı 1,455343 − 0,707107 = 0,748236'dır.
- *t* = 1'de *c*skip = 0,200641 ve *c*out = 0,446319'dur; *F* = 0,4 için *f*(2,1; 1) = 0,599875 çıkar. Öğretmen *D*(2,1; 1) = 1,22 ve skor −0,88'dir. Euler adımı 1,66 verir; gerçek yörünge 1,695701'dir ve yerel hata −0,035701'dir.
- Skaler ControlNet bloğunda adım 0'da *yc* = 3,0 ve *L* = 1'dir; yalnız *b* ve β2 güncellenir (*b* = 0,6; β2 = 0,2). Adım 1'de *yc* = 5,0 olur ve gradyanlar 1,92; 2,4 ve 1,8 çıkar: sıfır evrişimden önceki katmanlar açılır.
- LoRA örneğinde *B* = 0 iken *h* = (2; −1,5) ve *L* = 1,625'tir. ∂*L*/∂*B* = (−1; −1,5) çıkar ve ∂*L*/∂*A* = 0'dır. Bir adımdan sonra *B* = (0,1; 0,15) olur, *L* = 1,3163'e iner ve ∂*L*/∂*A* = (−0,585; −0,2925; −1,17) ile *A* gradyan almaya başlar.
- *F* = 2 kare, *S* = 2 token ve *d* = 1 iken uzay adımının çıktısı kare 0 için (0,73106; 0,5) olur. Zaman adımından sonra *z* = [[0,87871; 1,48858], [0,8835; 1,88587]] çıkar.

## Gezinme

- Önceki ders: Derin Öğrenme 6.5 — Latent difüzyon ve difüzyon transformer (yakında)
- Sonraki ders: Derin Öğrenme 6.7 — 3B görü: NeRF, Gaussian Splatting ve ileri beslemeli yeniden kurma (yakında)
- Aşama dizini: [Derin Öğrenme 6 — Üretken modeller ve 3B görü: dizin](https://rose-omer.github.io/ml-yol-haritasi/asama-6/index.html)
- Kod (depo): [https://github.com/rose-omer/ml-yol-haritasi](https://github.com/rose-omer/ml-yol-haritasi)

## Kaynaklar

Kaynak 1: [Salimans, Ho — Progressive Distillation for Fast Sampling of Diffusion Models (ICLR 2022)](https://arxiv.org/abs/2202.00512) — Konu 1: §2 ((3)-(8), DDIM), §3 (Algoritma 2), §4 ((9), *v*-tahmini, SNR+1 ağırlığı), §5 (deney kurulumu, Tablo 1-2), Ek A ((10)-(19), olasılık akışı), Ek B, Ek D, Ek G ((39)-(43), hedef türetmesi), Ek H.

Kaynak 2: [Yin ve ark. — One-step Diffusion with Distribution Matching Distillation (2023)](https://arxiv.org/abs/2311.18828) — Konu 1: §3.2 ((1)-(8)), §3.3 ((9), regresyon kaybı), §3.4 (yönlendirme), Algoritma 1, Tablo 1-2, Ek F ((10)), Ek H ((11)).

Kaynak 3: [Sauer ve ark. — Adversarial Diffusion Distillation (2023)](https://arxiv.org/abs/2311.17042) — Konu 1: §3.1 ((1)), §3.2 ((2), (3)), §3.3 ((4)), §4 Tablo 1-2, Şekil 4-7, Ek A (SDS ile eşdeğerlik).

Kaynak 4: [Ho, Salimans — Classifier-Free Diffusion Guidance (2022)](https://arxiv.org/abs/2207.12598) — Konu 1: ve Ders 6.3: yönlendirilmiş öğretmenin tanımı. Konu 3: : CFG yazımı ve ölçek dönüşümü (*β* = 1 + *w*). [Ho ve ark. — DDPM](https://arxiv.org/abs/2006.11239): *ε*-tahmin kaybı (Ders 6.2) ve doğrusal takvim.

Kaynak 5: [Song ve ark. — Consistency Models (ICML 2023)](https://arxiv.org/abs/2303.01469) — Konu 2: §2 ((1)-(3), PF-ODE), §3 ((4), (5), Algoritma 1), §4 ((6), (7), (8), Algoritma 2, Teorem 1), §5 (Lemma 1, Teorem 2 (9), (10), Algoritma 3), §6 (Şekil 3-4, Tablo 1-2), Ek A (kanıtlar), Ek B.1 (Teorem 3, 5: (17)-(25)), Ek B.2 (Teorem 6: (29)), Ek C (çarpanlar, *N*(*k*) ve *μ*(*k*), Tablo 3).

Kaynak 6: [Luo ve ark. — Latent Consistency Models (2023)](https://arxiv.org/abs/2310.04378) — Konu 2: §4.1 ((8)-(11)), §4.2 ((12)-(15)), §4.3 ((16)-(18), adım atlama), Algoritma 1, Tablo 1-2.

Kaynak 7: [Song ve ark. — Score-Based Generative Modeling through SDEs (2021)](https://arxiv.org/abs/2011.13456) — Konu 2: , [Ho, Salimans — Classifier-Free Diffusion Guidance](https://arxiv.org/abs/2207.12598) ve [Salimans, Ho — Progressive Distillation](https://arxiv.org/abs/2202.00512): PF-ODE (13), CFG ölçeği ve PD karşılaştırması.

Kaynak 8: [Zhang, Rao, Agrawala — Adding Conditional Control to Text-to-Image Diffusion Models (ICCV 2023)](https://arxiv.org/abs/2302.05543) — Konu 3: §1 (veri boyutu, aşırı öğrenme, felaket unutma), §3.1 ((1)-(3), Şekil 2), §3.2 ((4), 25 blok, 12 atlama + orta, maliyet), §3.3 ((5), %50 istem boşaltma, ani yakınsama, Şekil 4), §3.4 (CFG-RW, çoklu ControlNet, Şekil 5-6), §4.2 (ablasyon, Şekil 8, Tablo 2-3), §4.5 (veri boyutu, topluluk modellerine aktarım).

Kaynak 9:  — Konu 3: Yazılım ve modeller: Diffusers 0.43.0 (`ControlNetModel`, `StableDiffusionControlNetPipeline`, `controlnet_sd3.py`, `controlnet_flux.py` kaynak kodu), `lllyasviel/sd-controlnet-canny`, `stable-diffusion-v1-5/stable-diffusion-v1-5`.

Kaynak 10: [Hu, Shen, Wallis, Allen-Zhu, Li, Wang, Wang, Chen — LoRA: Low-Rank Adaptation of Large Language Models (ICLR 2022)](https://arxiv.org/abs/2106.09685) — Konu 4: §1 (tam ince ayar maliyeti, (1)-(2)), §4.1 ((3), *B* = 0, *α*/*r*, "ek gecikme yok"), §4.2 (hangi matrisler, bellek ve depolama kazancı, sınırlamalar), §7.1-7.2 (hangi ağırlıklar, hangi rank, 18M bütçe).

Kaynak 11:  — Konu 4: Yazılım: PyTorch, PEFT 0.22.0 (`LoraConfig`, `inject_adapter_in_model`, `get_peft_model_state_dict`), Diffusers 0.43.0 (`UNet2DConditionModel.add_adapter`, `StableDiffusionPipeline` LoRA işlevleri), `stable-diffusion-v1-5/stable-diffusion-v1-5` U-Net config'i (yalnız yapı sayımı).

Kaynak 12: [Ho, Salimans, Gritsenko, Chan, Norouzi, Fleet — Video Diffusion Models (2022)](https://arxiv.org/abs/2204.03458) — Konu 5: §2 ((1) ileri süreç, (2) kayıp, (6) sınıflandırıcısız yönlendirme), §3 (3B U-Net, uzay-yalnız evrişim, zamansal dikkat, bağıl konum gömmesi), §3.1 (yeniden kurma yönlendirmesi, (7)-(8)), §4 (FVD ölçütü, Tablo 4: ortak görüntü-video eğitimi).

Kaynak 13: [Blattmann ve ark. — Stable Video Diffusion: Scaling Latent Video Diffusion Models to Large Datasets (2023)](https://arxiv.org/abs/2311.15127) — Konu 5: §2 (zamansal katmanlar, tüm modelin ince ayarı, mikro-koşullandırma), §3 (üç eğitim aşaması), §4.1 (EDM takvimi ve gürültü kaydırma), §4.3 ve Ek D.4 (görüntüden videoya koşullandırma, doğrusal artan yönlendirme, kamera LoRA'sı), Tablo 2 (UCF-101 FVD).

Kaynak 14:  — Konu 5: Yazılım: PyTorch 2.15 (`torch.utils.flop_counter.FlopCounterMode`), einops 0.8.2, Matplotlib; Ders 0018 ve 0020 kodu (`DiTBlok`, `sincos_1d`, `sincos_2d`, `yamala`).

Takıldığın adımı yorumlara yaz; ders numarasını ve adımı belirt.
