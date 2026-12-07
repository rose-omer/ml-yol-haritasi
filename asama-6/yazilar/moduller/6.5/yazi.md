# Derin Öğrenme 6.5 — Latent difüzyon ve difüzyon transformer: latent difüzyon, dit, mmdit, sd3

Derin Öğrenme Türkçe · Aşama 6 · Ders 6.5 · Okuma süresi: yaklaşık 126 dk

**Bu dersin sonunda:**

- Piksel uzayında difüzyonun neden pahalı olduğunu sayıyla gösterir, algısal ve anlamsal sıkıştırmayı ve iki aşamalı eğitimi açıklar, gizil ölçek çarpanını SNR ile türetir, çapraz dikkatin boyutlarını kurarsın.
- Gizil tensörü yamalara bölüp tokena çevirir, sin-cos konum gömmesini kurar, dört koşullandırma yöntemini karşılaştırır, adaLN-Zero bloğunun başta kimlik olduğunu ölçer, DiT'in parametre ve Gflops tablosunu yeniden üretirsin.
- SD3'ün rectified flow kaybını ε-ağırlığına çevirir, MMDiT bloğunu kurar, çözünürlüğe göre zaman kaydırmayı türetir, QK-normalizasyonunun logiti sınırladığını kanıtlar, SD3 ve FLUX.1 parametre sayılarını mimariden yeniden hesaplarsın.
- Her konunun kodunu çalıştırır: Stable Diffusion VAE'sinde ölçek ölçümü, Diffusers bileşenleriyle elle örnekleme döngüsü, küçük DiT eğitimi ve zaman kaydırma eşlemesi; çıktıları kâğıttaki sayılarla karşılaştırırsın.

## Bu derste

- Konu 1: Latent difüzyon ve otokodlayıcı sıkıştırması
- Konu 2: Difüzyon transformer: yama tokenları ve koşullandırma
- Konu 3: MMDiT: SD3 ve FLUX.1

## Konu 1: Latent difüzyon ve otokodlayıcı sıkıştırması

### Önce hatırla

Ön koşul: Ders 6.1, Ders 6.2, Ders 6.3, Ders 6.3. Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 ([Ders 6.2](0006-difuzyon-ileri-sureci.html)): İleri sürecin kapalı biçimi *q*(*x*ₜ | *x*₀) nedir? *x*₀ birim varyanslı değilse Var(*x*ₜ) ve SNR ne olur?

**Soru 2.** Soru 2 ([Ders 6.1](0003-vae-yeniden-parametreleme-egitim.html)): *q*(*z*|*x*) = 𝒩(μ, diag σ2) ile 𝒩(0, *I*) arasındaki KL kapalı biçimi nedir?

**Soru 3.** Soru 3 ([Ders 6.3](0014-siniflandiricisiz-yonlendirme.html)): Sınıflandırıcısız yönlendirmede *ε̃* nasıl birleşir? Diffusers'ın `guidance_scale` değeri bununla aynı mı?

### Neden gerekli

Ders 6.2-6.3 görüntüyü olduğu gibi, piksel uzayında gürültü giderdi (MNIST, 28×28). Gerçek görüntüde bu yol tıkanır. Rombach ve ark. (2022, §1) maliyeti şöyle verir: en güçlü piksel difüzyon modellerinin eğitimi 150-1000 V100 günü, 50 bin örnek üretmek tek A100'de yaklaşık 5 gün, örnekleme 25-1000 ardışık adım. Latent difüzyon bu yükü iki aşamaya bölerek azaltır. Stable Diffusion, SD3 (Konu 3) ve FLUX.1 bu iskeletin üstüne kuruludur.

- **Sıkıştırma ne kazandırır?** 512×512×3 = 786 432 piksel sayısı, 64×64×4 = 16 384 gizil sayıya iner: 48 kat. Konum sayısı 64 kat, öz-dikkat matrisi 4096 kat küçülür (bölüm 1).
- **Sıkıştırma neyi bozabilir?** Otokodlayıcının kod çözücüsü üretimin kalite tavanını belirler. Bu çalıştırmada 12 doğal görüntüde sd-vae-ft-mse'nin kodla-çöz PSNR'ı 27,795 dB; en kötü görüntüde (baboon) 20,10 dB. Difüzyon modeli ne kadar iyi olursa olsun, çıktı bu tavanın altında kalır.
- **Hangi sayı en çok hata yaptırır?** Gizil ölçek çarpanı. Gizil değerlerin std'si ölçülen 5,08 (SD'nin kullandığı 1/0,18215 = 5,49). Ölçek geri alınmadan kod çözülürse PSNR 22,91 dB'ye düşer ve görüntü sönük çıkar (Hata 1).

### Sezgi

Fikir şudur: görüntünün çoğu biti algısal olarak anlamsızdır (ince doku, sensör gürültüsü). Piksel uzayındaki difüzyon modeli bu bitleri modellemeye de ağ çağrısı ve gradyan harcar. Latent difüzyon işi ikiye ayırır.

- **Aşama 1, algısal sıkıştırma.** Bir otokodlayıcı (*E*, *D*) eğitilir ve dondurulur. Görüntüyü *f* kat küçük bir gizile sıkıştırır, kod çözücü ince ayrıntıyı geri verir. Hedef: algısal olarak eşdeğer ama çok ucuz bir uzay.
- **Aşama 2, anlamsal sıkıştırma.** Difüzyon modeli gizil *z* = *E*(*x*) üzerinde eğitilir. Model anlamı ve kompozisyonu öğrenir; ince ayrıntı *D*'nin işidir.

![Üç satır: aşama 1 otokodlayıcı eğitimi, aşama 2 gizilde difüzyon eğitimi, üretim yolu](gorsel/k1-sek-01.png)

*Şekil 1. Latent difüzyonun iki aşaması ve üretim yolu (Rombach ve ark. 2022, Şekil 3 ve Ek G). Kod çözücü *D* tek bir ileri geçişle gizil örneği görüntüye çevirir; difüzyon adımlarının hepsi 64×64×4 üzerinde yürür. Ölçek *c* iki yönde uygulanır: eğitimde *z*·*c*, üretimde *ẑ*/*c*.*

Üç tasarım kararı.

- **Neden iki aşama, uçtan uca değil?** Makale (§2): birlikte eğitimde yeniden kurma ile üretken kalite arasında zor bir ağırlıklandırma gerekir. Ayrık eğitimde otokodlayıcı bir kez eğitilir, aynı gizil uzay birçok üretken model için kullanılır.
- **Neden hafif sıkıştırma (*f* = 4-8)?** Gizil 2 boyutlu uzamsal yapıyı korur; U-Net'in evrişimi bu yapıdan yararlanır. Önceki yöntemler 1 boyutlu sıra üzerinde otoregresif model kurduğu için ağır sıkıştırmaya mecburdu (makale §2). Çok büyük *f* bilgi atar (bölüm 3, tablo).
- **Neden KL çok küçük?** Amaç gizili 𝒩(0, *I*)'a zorlamak değil, yalnız sınırsız ölçeklenmeyi önlemektir (makale §3.1). Zorlansaydı yeniden kurma kalitesi düşerdi. Bedeli: gizil std'si 1 olmaz; ölçek çarpanı gerekir (bölüm 5).

### Matematik: adım adım

**Gösterim.** *x* ∈ ℝ*H*×*W*×3: görüntü. *E*, *D*: kodlayıcı ve kod çözücü. *z* = *E*(*x*) ∈ ℝ*h*×*w*×*c*: gizil; *f* = *H*/*h* = *W*/*w*. *N* = *hw*: gizil konum sayısı. *ᾱ*ₜ: Ders 6.2'deki kümülatif çarpım. `ε_θ`: gürültü tahmin eden U-Net. *y*: koşul (metin); τθ(*y*) ∈ ℝ*M*×*d*τ: koşul kodlayıcının çıktısı. *c*: gizil ölçek çarpanı (SD'de 0,18215); *σ̂*: gizil std'si. Makale numaraları Rombach ve ark. (2112.10752) içindir.

#### 1. Piksel uzayının maliyeti (makale §1, Şekil 2)

**Tanım.** Piksel difüzyonunda ağ her adımda *H*×*W* konumun hepsinde çalışır. Evrişim maliyeti konum sayısıyla doğrusal artar. Öz-dikkat matrisi *N*×*N* olduğundan dikkat maliyeti ve belleği *N*² ile büyür.

**Adım 1.** 512×512 görüntü ve *f* = 8: piksel konumu 262 144, gizil konumu 4096. Oran 512²/64² = *f*² = 64.

**Adım 2.** Öz-dikkat matrisi: gizilde 4096² = 16 777 216 eleman; pikselde 262 144² = 68 719 476 736. Oran *f*⁴ = 4096. Bir dikkat kafası için fp16 (2 bayt): 32,0 MiB ve 128,0 GiB.

**Not.** Bu, en yüksek çözünürlükte öz-dikkat konulsaydı olacak sayıdır (analitik hesap; ölçülmedi). Evrişim maliyeti *f*² kat, ağ çağrısı sayısı (25-1000) ise aynı kalır.

#### 2. Algısal ve anlamsal sıkıştırma (makale §1, Şekil 2)

Makale, eğitilmiş bir piksel difüzyonunun hız-bozulma eğrisine bakar. Öğrenme kabaca iki evredir: (i) algısal sıkıştırma: yüksek frekanslı ayrıntıyı atar, anlamsal çeşitliliği az öğrenir; (ii) anlamsal sıkıştırma: asıl üretken model, verinin anlamsal ve kavramsal kompozisyonunu öğrenir. Bu ayrım, hangi uzayda hangi işin yapılacağını söyler: (i) kod çözücüye, (ii) difüzyona.

#### 3. Otokodlayıcı ve kaybı (makale §3.1, Ek G denklem (25))

**Tanım.** *z* = *E*(*x*), *x̃* = *D*(*z*) = *D*(*E*(*x*)), *z* ∈ ℝ*h*×*w*×*c*, *f* = *H*/*h* = *W*/*w* = 2ᵐ, *m* ∈ ℕ. Sıkıştırma oranı (sayı): *HW*·3/(*hwc*) = 3*f*²/*c*.

**Adım 1, oran.** *f* = 8, *c* = 4: 3·64/4 = 48. *f* = 4, *c* = 3: 16. *f* = 16, *c* = 8: 96. *f* = 32, *c* = 16: 192. (Kod çıktısı 1.)

**Adım 2, amaç.** Denklem (25):

![Formül: \mathcal L_{\mathrm{AE}}=\min_{E,D}\max_{\psi}\Big(\mathcal L_{\mathrm{rec}}\big(x,D(E(x))\big)-\mathcal L_{\mathrm{adv}}\big(D(E(x))\big)+\log D_\psi(x)+\mathcal L_{\mathrm{reg}}(x;E,D)\Big).](gorsel/k1-form-01.png)

Dört terim: ℒrec yeniden kurma (makale §3.1: algısal kayıp [106] ve yalnız L2/L1 ile oluşan bulanıklığı önleyen yama tabanlı çekişmeli amaç); ℒadv, `log D_ψ` yama ayırıcısı `D_ψ` ile oynanan oyun (Ders 6.1, min-maks biçimi); ℒreg düzenlileştirme: ya KL ya VQ. Makale ℒrec'in içindeki L1 terimini ayrıca yazmaz; derste L1 + algısal diye anılan toplam budur ve L1'in ağırlığı SD'nin eğitim kodundadır (burada doğrulanmadı).

**Adım 3, KL düzenlileştirmesi.** *q**E*(*z*|*x*) = 𝒩(*z*; *E*μ, *E*σ2) ile 𝒩(0, 1) arasındaki KL, Ders 6.1'den:

![Formül: \mathrm{KL}=\tfrac12\sum\big(E_\mu^2+E_\sigma^2-1-\ln E_\sigma^2\big),\quad \mathcal L_{\mathrm{reg}}\approx10^{-6}\cdot\mathrm{KL}.](gorsel/k1-form-02.png)

Makale: yüksek doğrulukta yeniden kurma için düzenlileştirme çok küçük tutulur: KL ağırlığı ∼ 10⁻⁶ ya da VQ'da yüksek kod kitabı boyutu. Ölçüm (çıktı 2): sd-vae-ft-mse için eleman başına ortalama KL 20,456 nat, görüntü başına 335 159 nat. 10⁻⁶ ile çarpınca görüntü başına ≈ 0,335: kayıp ifadesinde küçük bir terim. Bu yüzden *z* birim Gauss'a yaklaşmaz (bölüm 5).

**Adım 4, *f* ve *c* ödünleşimi.** Makale Tablo 8 (ImageNet-val, VQ düzenlileştirmeli LDM birinci aşamaları; |*Z*| kod kitabı boyutu):

![Tablo](gorsel/k1-tab-01.png)

Okuma: *f* büyüdükçe PSNR ve R-FID tek yönde bozulur. Makale §4.1: LDM-{1, 2} (az sıkıştırma) eğitimde yavaş ilerler, çünkü algısal sıkıştırmanın çoğu difüzyon modeline kalır; LDM-32 (çok sıkıştırma) birkaç adımdan sonra durur, çünkü birinci aşama bilgi atar; LDM-{4-16} iyi dengedir ve 2M adımda piksel tabanlı LDM-1 ile LDM-8 arasında FID farkı 38'dir. Genel sonuç: LDM-4 ve LDM-8 en iyi koşulları sunar; ImageNet gibi karmaşık veri daha az sıkıştırma ister.

#### 4. Gizilde difüzyon kaybı (makale §3.2, (1)-(2))

**Adım 1, piksel kaybı.** Ders 6.2'nin basit kaybı, makale (1):

![Formül: L_{\mathrm{DM}}=\mathbb E_{x,\ \epsilon\sim\mathcal N(0,1),\ t}\big[\|\epsilon-\epsilon_\theta(x_t,t)\|_2^2\big],\quad t\sim\mathcal U\{1,\dots,T\}.](gorsel/k1-form-03.png)

**Adım 2, gizile geçiş.** *x* yerine *E*(*x*) konur. Makale (2):

![Formül: L_{\mathrm{LDM}}:=\mathbb E_{E(x),\ \epsilon\sim\mathcal N(0,1),\ t}\big[\|\epsilon-\epsilon_\theta(z_t,t)\|_2^2\big],\quad z_t=\sqrt{\bar\alpha_t}\,z+\sqrt{1-\bar\alpha_t}\,\epsilon.](gorsel/k1-form-04.png)

*z*ₜ için kapalı biçim Ders 6.2'den geldiği için ileri süreç sabittir; *z*ₜ eğitimde doğrudan *E*'den üretilir. Örnekler *p*(*z*)'den çekilince tek bir *D* geçişiyle görüntüye dönüşür.

**Adım 3, ağ.** `ε_θ (∘, t)` zamana koşullu bir U-Net'tir; 2 boyutlu evrişimlerden kurulabilir, çünkü gizil uzamsal yapı taşır. Ölçülen: 859 520 964 parametre, giriş 4 kanal, blok kanalları (320, 640, 1280, 1280) (çıktı 3).

#### 5. Gizil ölçek çarpanı (makale Ek G)

**Tanım.** KL düzenlileştirmeli uzayda `z = E_μ (x) + E_σ (x)·ε = : E(x)`, ε ∼ 𝒩(0, 1). İlk gruptan bileşen bazında varyans: `σ̂^2 = (1/bchw) Σ_(b,c,h,w) (z_(b,c,h,w) − μ̂)^2`, `μ̂ = (1/bchw) Σ z_(b,c,h,w)`. Ölçekli gizil: *z* ← *z*/*σ̂* = *E*(*x*)/*σ̂*. Yani *c* = 1/*σ̂*. (Varyans 1/*N* ile; ortalama çıkarılır ama ölçekli gizilin ortalaması sıfırlanmaz.)

**Neden gerekir (adım adım).**

![Türetme kartı: 5. Gizil ölçek çarpanı (makale Ek G)](gorsel/k1-tur-01.png)

*Türetme kartı: Gizil ölçek çarpanı (makale Ek G) (adımlar numaralı).*

Makale çarpanın değerini vermez; 0,18215 Stable Diffusion'ın `vae.config.scaling_factor` değeridir (1/0,18215 = 5,4900). Bu derste aynı işlemi 12 görüntüde yaptık: *σ̂* = 5,0778, *c* = 0,19694 (kod bölümü, yorum).

#### 6. Koşullandırma: çapraz dikkat (makale §3.3, (3))

**Adım 1.** Koşul *y* (metin) bir alan kodlayıcıdan geçer: τθ(*y*) ∈ ℝ*M*×*d*τ. U-Net'in *i*-inci ara katmanında ϕ*i*(*z**t*) ∈ ℝ*N*×*d*ε*i* (düzleştirilmiş ara temsil).

**Adım 2.** Dikkat: Attention(*Q*, *K*, *V*) = softmax (*QK*ᵀ/√*d*)*V*, `Q = W_Q^((i)) ϕ_i (z_t)`, `K = W_K^((i)) τ_θ (y)`, `V = W_V^((i)) τ_θ (y)`. Sorgu görüntüden, anahtar ve değer metinden gelir. Boyutlar: *W**Q* ∈ ℝ*d*×*d*ε*i*, *W**K*, *W**V* ∈ ℝ*d*×*d*τ. (Makale metninde `W_V` ile `W_Q` boyutları yer değiştirmiş yazılı; boyut uyumu yukarıdakini ister ve Diffusers ağırlıkları bunu doğrular: `to_q` 320×320, `to_k` ve `to_v` 320×768; çıktı 5.)

**Adım 3, şekiller.** *QK*⊤ ∈ ℝ*N*×*M*: SD'de ilk çapraz dikkatte *N* = 4096, *M* = 77, 8 kafa, kafa boyutu 40. Öz-dikkat *N*×*N* idi; çapraz dikkat *N*×*M* olduğundan maliyeti *M*/*N* oranındadır: 4096·77 = 315 392 eleman, 4096²'nin 1/53,2'si.

**Adım 4, eğitim kaybı.** Makale (3):

![Formül: L_{\mathrm{LDM}}:=\mathbb E_{E(x),\,y,\,\epsilon\sim\mathcal N(0,1),\,t}\Big[\|\epsilon-\epsilon_\theta\big(z_t,t,\tau_\theta(y)\big)\|_2^2\Big].](gorsel/k1-form-05.png)

Makale (3) için `τ_θ` ve `ε_θ`'nın birlikte eniyilendiğini yazar (metin için BERT belirteçleyicisi ve dönüştürücü). Stable Diffusion v1'de `τ_θ` CLIP ViT-L/14'ün metin kulesidir (ölçülen: 123 060 480 parametre, 12 katman, `d_τ = 768`, bağlam *M* = 77) ve model kartına göre eğitimde dondurulur; bu iki ifade farklı modelleri anlatır, bu derste dondurma ayrıntısı doğrulanmadı. CLIP metin kodlayıcısı Aşama 5, Ders 6.6'dadır.

![Çapraz dikkat: görüntü gizilinden Q, metinden K ve V; dikkat matrisi 4096 çarpı 77](gorsel/k1-sek-02.png)

*Şekil 2. Çapraz dikkatin şekilleri (makale (3), SD 1.5 ilk katmanı). Sorgu görüntü gizilinden (*N* = 4096 konum), anahtar ve değer metinden (*M* = 77 belirteç) gelir. Dikkat matrisi *N*×*M*'dir, *N*×*N* değil.*

#### 7. Örnekleme: DDIM adımı, CFG ve ölçeği geri alma

**Adım 1, CFG.** Her adımda iki çağrı (koşulsuz boş istem ve koşullu), tek toplu geçiş (batch 2): `ε̃ = ε_u + g(ε_c − ε_u)`, *g* = 1 + *w* (Ders 6.3).

**Adım 2, DDIM, *η* = 0** (Song ve ark. 2021, (9) ve (12); Ders 6.3):

![Formül: \hat z_0=\frac{z_t-\sqrt{1-\bar\alpha_t}\,\tilde\epsilon}{\sqrt{\bar\alpha_t}},\qquad z_{t'}=\sqrt{\bar\alpha_{t'}}\,\hat z_0+\sqrt{1-\bar\alpha_{t'}}\,\tilde\epsilon.](gorsel/k1-form-06.png)

25 adım için Diffusers zamanlayıcısı *t* ∈ {961, 921, …, 1} verir (*t*′ = *t* − 40; `t'< 0` ise `ᾱ_(t′): = ᾱ_0`, çünkü `set_alpha_to_one=False`). Takvim *β*ₜ = (√(0,00085) + (*t*/999)(√(0,012) − √(0,00085)))² (scaled\_linear) ve `ᾱ_t = ∏_(s≤t) (1 − β_s)` ile elle kuruldu; `sch.alphas_cumprod` ile fark 4,77·10⁻⁷ (maks mutlak; float32 yuvarlaması).

**Adım 3, kod çözme.** Son *ẑ* ölçekli uzaydadır. Görüntü *D*(*ẑ*/*c*) ile gelir, *c* = 0,18215 (bölüm 5'teki *c* = 1/*σ̂* ile aynı adlandırma: eğitimde *z*·*c*, üretimde *ẑ*/*c*).

**Adım 4, hat.** Bileşenler: belirteçleyici, metin kodlayıcı `τ_θ`, U-Net `ε_θ`, zamanlayıcı, kod çözücü *D* (Şekil 1, alt satır). Diffusers'ta her biri ayrı yüklenir (`CLIPTokenizer`, `CLIPTextModel`, `UNet2DConditionModel`, `DDIMScheduler`, `AutoencoderKL`); `StableDiffusionPipeline` yalnız bunları sırayla çağırır.

### Elle örnek

Her ara sayı kodla doğrulanır (kod bölümü, çıktı 1; sınav ve alıştırma sayıları `0019_sinav_cikti.txt`).

![Türetme kartı: ](gorsel/k1-tur-02.png)

*Türetme kartı:  (adımlar numaralı).*

### Kod

Dosyalar: `asama-6/kod/0019_latent_difuzyon_vae.py` (ana betik) ve `0019_sinav_dogrula.py` (sınav ve alıştırma sayıları, CPU). Ders 6.3'teki DDIM güncellemesi ve Ders 6.3'teki CFG birleşimi MNIST modeli ve MNIST takvimi için yazılmıştı; burada aynı formüller SD takvimiyle yeniden yazıldı ve diffusers'ın zamanlayıcısına (`sch.step`) karşı adım adım doğrulandı. Altı bölüm: (1) elle örnekler; (2) otokodlayıcı: PSNR, KL, gizil istatistiği; (3) U-Net: parametre ve süre; (4) elle örnekleme döngüsü ve `StableDiffusionPipeline` karşılaştırması; (5) çapraz dikkat; (6) şekiller. Ağırlıklar (`stabilityai/sd-vae-ft-mse`, `stable-diffusion-v1-5/stable-diffusion-v1-5`; U-Net, metin kodlayıcı ve VAE fp16 sürümü) Hugging Face'ten bir kez indirildi. Tek GPU çalıştırması 30,9 sn; zirve GPU belleği 2,73 GiB.

```
python araclar/gpu_calistir.py asama-5/.venv-gpu/Scripts/python.exe -X utf8 asama-6/kod/0019_latent_difuzyon_vae.py > asama-6/kod/cikti/0019_cikti.txt
```

#### Kodla ve çöz; çift kübik taban

```
@torch.no_grad()
def kodla_coz(vae, u8, gen):
    """u8 (H, W, 3) -> (z_ort, z_ornek, geri_kurulan u8, kl_eleman_ort)."""
    x = torch.from_numpy(u8).permute(2, 0, 1)[None].float().div(127.5).sub(1).to(CIHAZ)
    d = vae.encode(x).latent_dist
    z = d.sample(generator=gen)
    y = vae.decode(z).sample.clamp(-1, 1)
    r = ((y[0].permute(1, 2, 0).cpu().float() + 1) * 127.5).round().clamp(0, 255).byte().numpy()
    kl = (0.5 * (d.mean ** 2 + d.var - 1 - d.logvar)).mean().item()
    return d.mean.cpu(), z.cpu(), r, kl
```

```
def bikubik(u8, f):
    x = torch.from_numpy(u8).permute(2, 0, 1)[None].float()
    k = F.interpolate(x, scale_factor=1 / f, mode="bicubic", antialias=True, align_corners=False)
    y = F.interpolate(k, size=x.shape[-2:], mode="bicubic", align_corners=False)
    return y[0].permute(1, 2, 0).round().clamp(0, 255).byte().numpy()
```

#### Elle örnekleme döngüsü (`pipeline` yok)

```
@torch.no_grad()
def dongu(tok, te, unet, vae, sch, lat0, adim=25, w=7.5, kanca=None):
    """pipeline çağırmadan: metin -> CFG'li U-Net -> DDIM (eta=0) -> /0,18215 -> kod çözücü."""
    cond, ids = metin_gom(tok, te, ISTEM)
    unc, _ = metin_gom(tok, te, "")
    gom = torch.cat([unc, cond])
    sch.set_timesteps(adim)
    abar = sch.alphas_cumprod
    z = lat0.clone()                                           # fp16, N(0, I) (DDIM'de init_noise_sigma = 1)
    adim_t = sch.config.num_train_timesteps // adim
    fark = []
    for t in sch.timesteps.tolist():
        e = unet(torch.cat([z, z]), torch.tensor([t, t], device=CIHAZ), encoder_hidden_states=gom).sample
        eu, ec = e.chunk(2)
        e = eu + w * (ec - eu)                                 # Ders 0014: CFG birleşimi
        a = float(abar[t])
        ap = float(abar[t - adim_t]) if t - adim_t >= 0 else float(abar[0])   # set_alpha_to_one = False
        x0 = (z - math.sqrt(1 - a) * e) / math.sqrt(a)         # Ders 0012 (9)
        z_yeni = math.sqrt(ap) * x0 + math.sqrt(1 - ap) * e    # Ders 0012 (12), eta = 0
        if kanca is not None:
            z_ref = sch.step(e, t, z).prev_sample
            fark.append((z_yeni - z_ref).abs().max().item())
        z = z_yeni
    img = vae.decode(z / OLCEK).sample
    return z, img, fark, ids
```

#### Çıktı 1: elle örnekler

```
piksel sayısı 512x512x3 = 786432; gizil 64x64x4 = 16384; oran = 48.0
uzamsal konum: piksel 262144, gizil 4096; evrişim maliyeti oranı (aynı kanal) = 64
öz-dikkat matrisi N^2: gizil N=4096 -> 16,777,216; piksel N=262144 -> 68,719,476,736; oran = 4096
öz-dikkat matrisi bir kafa, fp16 (2 bayt): gizil 32.0 MiB; piksel 128.0 GiB
  f= 2, c= 3: gizil sayı =   196608; sıkıştırma oranı =    4.0
  f= 4, c= 3: gizil sayı =    49152; sıkıştırma oranı =   16.0
  f= 8, c= 4: gizil sayı =    16384; sıkıştırma oranı =   48.0
  f=16, c= 8: gizil sayı =     8192; sıkıştırma oranı =   96.0
  f=32, c=16: gizil sayı =     4096; sıkıştırma oranı =  192.0

ölçek örneği z = [4.2, -6.1, 5.3, 8.8, -2.2]: ortalama = 2.0000; sapma kareleri = [4.84, 65.61, 10.89, 46.24, 17.64]; toplam = 145.2200; varyans (1/N) = 29.0440; std = 5.3892; c = 1/std = 0.18555
ölçeklenmiş z*c = [0.7793, -1.1319, 0.9834, 1.6329, -0.4082]; std = 1.0000; ortalama = 0.3711
SD çarpanı 0,18215 -> 1/0,18215 = 5.4900 (gizil std'si bu mertebede olmalı)
sigma = 1.0000: SNR(t=0) = 1175.5; SNR=1 geçişi t = 354 (abar = 0.49982); SNR(t=T-1) = 0.0047
sigma = 5.4900: SNR(t=0) = 35428.6; SNR=1 geçişi t = 816 (abar = 0.03197); SNR(t=T-1) = 0.1411
abar(T-1) = 0.00466; SNR=1 için abar* = 1/(1+sigma^2): sigma=1 -> 0.5000; sigma=5.4900 -> 0.03211

DDIM: abar_t = 0.302296, abar_prev = 0.360543; sqrt(1-abar_t) = 0.835287; sqrt(abar_t) = 0.549814
  z_t = 0.8, eps = 0.5: x0_hat = 0.695429; sqrt(abar_prev) = 0.600453; sqrt(1-abar_prev) = 0.799660; z_prev = 0.817402

CFG: eps_u = 0.2, eps_c = 0.5, w = 7.5: eps = eps_u + w (eps_c - eps_u) = 2.4500

çapraz dikkat: skorlar q.k/sqrt(2) = [0.70711, 0.35355, 1.06066]; exp = [2.0281, 1.4241, 2.8883]; toplam = 6.3405; ağırlıklar = [0.3199, 0.2246, 0.4555]; çıktı = [1.2309, 1.1357]
```

#### Çıktı 2: otokodlayıcı (sd-vae-ft-mse)

```
sd-vae-ft-mse: kodlayıcı 34,163,664 parametre; kod çözücü 49,490,199; toplam 83,653,863; latent_channels = 4; scaling_factor = 0.18215; blok kanalları = [128, 256, 512, 512]
  uzamsal küçültme f = 2^(blok sayısı - 1) = 8
  baboon      PSNR =  20.10 dB   KL/eleman =  15.417
  lena        PSNR =  29.66 dB   KL/eleman =  18.630
  fruits      PSNR =  28.97 dB   KL/eleman =  19.724
  building    PSNR =  28.99 dB   KL/eleman =  21.835
  astronaut   PSNR =  27.74 dB   KL/eleman =  21.287
  chelsea     PSNR =  31.74 dB   KL/eleman =  16.241
  coffee      PSNR =  30.89 dB   KL/eleman =  21.100
  rocket      PSNR =  31.37 dB   KL/eleman =  24.531
  china       PSNR =  21.58 dB   KL/eleman =  18.879
  flower      PSNR =  30.45 dB   KL/eleman =  28.585
  motorcycle  PSNR =  24.81 dB   KL/eleman =  15.624
  hubble      PSNR =  27.26 dB   KL/eleman =  23.626
  ortalama PSNR = 27.795 dB (min 20.10, maks 31.74); ortalama KL/eleman = 20.456 nat; görüntü başına KL = 335,159 nat
  zirve GPU belleği = 1.26 GiB
  gizil z (örnek): ortalama = -0.0781; std (1/N) = 5.0778; c = 1/std = 0.19694; SD çarpanı = 0.18215
  gizil ortalama mu: std = 5.0778 (örneklenen z'den 5.0778)
  kanal std'leri (z): [5.2785, 5.7071, 4.8648, 3.8905]  kanal ortalamaları: [0.7107, -1.5283, -0.439, 0.9443]
```

#### Çıktı 2b: SD 1.5 VAE'si ve çift kübik taban

```
SD 1.5 VAE (kl-f8): kodlayıcı 34,163,664 parametre; kod çözücü 49,490,199; toplam 83,653,863; latent_channels = 4; scaling_factor = 0.18215; blok kanalları = [128, 256, 512, 512]
  uzamsal küçültme f = 2^(blok sayısı - 1) = 8
  baboon      PSNR =  18.68 dB   KL/eleman =  15.415
  lena        PSNR =  28.49 dB   KL/eleman =  18.627
  fruits      PSNR =  28.15 dB   KL/eleman =  19.722
  building    PSNR =  27.85 dB   KL/eleman =  21.831
  astronaut   PSNR =  26.80 dB   KL/eleman =  21.283
  chelsea     PSNR =  30.92 dB   KL/eleman =  16.239
  coffee      PSNR =  29.71 dB   KL/eleman =  21.096
  rocket      PSNR =  30.21 dB   KL/eleman =  24.530
  china       PSNR =  20.18 dB   KL/eleman =  18.876
  flower      PSNR =  30.23 dB   KL/eleman =  28.579
  motorcycle  PSNR =  23.64 dB   KL/eleman =  15.622
  hubble      PSNR =  26.67 dB   KL/eleman =  23.622
  ortalama PSNR = 26.795 dB (min 18.68, maks 30.92); ortalama KL/eleman = 20.453 nat; görüntü başına KL = 335,109 nat
  zirve GPU belleği = 1.26 GiB
  gizil z (örnek): ortalama = -0.0780; std (1/N) = 5.0771; c = 1/std = 0.19696; SD çarpanı = 0.18215
  gizil ortalama mu: std = 5.0771 (örneklenen z'den 5.0771)
  kanal std'leri (z): [5.2772, 5.7069, 4.864, 3.8898]  kanal ortalamaları: [0.7111, -1.528, -0.4388, 0.9439]
```

```
çift kübik küçültme (antialias) ve büyütme; sayı oranı = f^2 (3 kanal korunur)
  f=2: sıkıştırma oranı =  4; ortalama PSNR = 31.884 dB
  f=4: sıkıştırma oranı = 16; ortalama PSNR = 26.511 dB
  f=8: sıkıştırma oranı = 64; ortalama PSNR = 23.502 dB
  VAE (f=8, 4 kanal): sıkıştırma oranı = 48; ortalama PSNR = 27.795 dB
```

![Dört görüntü için özgün, VAE ile kodla-çöz ve çift kübik f=8 sonuçları](gorsel/k1-sek-03.png)

*Şekil 3. Üst satır özgün, orta satır sd-vae-ft-mse ile kodla-çöz (*f* = 8, 4 kanal, 48 kat sıkıştırma), alt satır çift kübik küçültme-büyütme (*f* = 8, 64 kat). Başlıklarda görüntü başına PSNR. VAE ince dokuyu bulanıklaştırır (baboon, 20,10 dB) ama çift kübiğin kayıp ettiği kenar ve renk bilgisinin çoğunu korur.*

![Sıkıştırma oranına göre ortalama PSNR: çift kübik f=2,4,8 ve iki VAE](gorsel/k1-sek-04.png)

*Şekil 4. Sıkıştırma oranına göre ortalama PSNR (12 görüntü). 48 kat sıkıştıran VAE (27,795 dB), 16 kat sıkıştıran çift kübiği (26,511 dB) geçer.*

![Gizil değer dağılımı, SNR eğrileri ve kanal dağılımları](gorsel/k1-sek-05.png)

*Şekil 5. Sol: ölçeklenmemiş gizil değerlerin dağılımı (std 5,08) ve 𝒩(0; 1). Orta: SNR(*t*) = *ᾱσ*²/(1 − *ᾱ*); ölçeksiz eğri (mavi, *σ̂* = 5,08) *t* ≈ 799'da, ölçekli eğri (turuncu, *σ̂* = 1) *t* = 354'te 1'in altına iner. Sağ: dört kanalın ayrı dağılımları (std 5,28; 5,71; 4,86; 3,89).*

#### Çıktı 3: gizilde U-Net

```
U-Net: 859,520,964 parametre; in_channels = 4; cross_attention_dim = 768; blok kanalları = [320, 640, 1280, 1280]
metin kodlayıcı (CLIP ViT-L/14 metin kulesi): 123,060,480 parametre; hidden = 768; katman = 12; sözcük dağarcığı = 49408; bağlam uzunluğu = 77
metin gömmesi şekli = (77, 768) (M x d_tau)
  gizil 32x32 (görüntü 256x256): medyan    26.4 ms; zirve bellek 2.07 GiB
  gizil 64x64 (görüntü 512x512): medyan    46.2 ms; zirve bellek 2.14 GiB
  gizil 96x96 (görüntü 768x768): medyan    98.0 ms; zirve bellek 2.30 GiB
  gizil 128x128 (görüntü 1024x1024): medyan   199.9 ms; zirve bellek 2.52 GiB
  süre ~ (konum sayısı)^e: n=32 -> 128 (konum 16 kat), süre oranı = 7.56; e = 0.730
```

#### Çıktı 4: elle döngü ve pipeline

```
metin: 'a photograph of an astronaut riding a horse on mars'; adım = 25; w = 7,5; tohum = 19; zamanlayıcı = DDIM, eta = 0
elle kurulan abar ile sch.alphas_cumprod farkı (maks mutlak) = 4.77e-07
belirteç sayısı (BOS ve EOS dahil) = 12; ilk 8 kimlik = [49406, 320, 8853, 539, 550, 18376, 6765, 320]
her adımda elle DDIM güncellemesi ile sch.step farkı (maks mutlak): ilk = 0.00e+00; en büyük = 9.77e-04; son = 0.00e+00
pipeline gizil ile elle gizil: maks mutlak fark = 2.34e-02; ortalama mutlak = 1.15e-03; gizil std'si = 0.5727
görüntüler (uint8): PSNR(elle, pipeline) = 59.84801761609519 dB; farklı piksel sayısı = 39320 / 262144
ölçek geri alınmadan kod çözme: PSNR(doğru, yanlış) = 22.91 dB; yanlış görüntünün piksel std'si = 17.4, doğrunun = 28.9
CFG kapalı (w = 1): gizil farkı (w=7,5 ile) ortalama mutlak = 0.2568
   5 adım: gizil ortalama mutlak farkı (25 adıma göre) = 0.2996
  10 adım: gizil ortalama mutlak farkı (25 adıma göre) = 0.1585
  50 adım: gizil ortalama mutlak farkı (25 adıma göre) = 0.0394
```

![Aynı gizilden iki kod çözme: ölçek geri alınmış ve alınmamış](gorsel/k1-sek-06.png)

*Şekil 6. Sol: elle döngünün çıktısı (`z / 0,18215` sonra kod çözücü). Sağ: aynı son gizil, ölçek geri alınmadan `D(z)`: PSNR 22,91 dB, düşük kontrast (piksel std'si 17,4; doğrusunda 28,9).*

#### Çıktı 5: çapraz dikkat

```
ilk çapraz dikkat katmanı: to_q (320, 320) (d_i = 320 -> 320); to_k (320, 768); to_v (320, 768); kafa sayısı = 8; kafa boyutu = 40
yakalanan çağrı = 25; ilk çağrıda hidden_states = (2, 4096, 320) (N = 4096 konum, d_i), encoder_hidden_states = (2, 77, 768)
belirteç dağılımı: BOS = 1; sözcükler = 10; EOS ve dolgu = 66
  ilk adım (t = 961): dikkat matrisi (8, 4096, 77); satır toplamı min/maks = 1.0000/1.0000; kütle BOS = 0.8814, sözcükler = 0.0335, EOS ve dolgu = 0.0851
  son adım (t = 1): dikkat matrisi (8, 4096, 77); satır toplamı min/maks = 1.0000/1.0000; kütle BOS = 0.9518, sözcükler = 0.0180, EOS ve dolgu = 0.0302
```

#### Yorum

- **PSNR.** sd-vae-ft-mse 27,795 dB, SD 1.5'in kendi VAE'si 26,795 dB (12 görüntü, 512×512). İkisi aynı mimari ve aynı 83 653 863 parametre; ft-mse, adından anlaşıldığı kadarıyla ince ayarlı sürümdür (ayrıntı doğrulanmadı) ve bu görüntülerde +1,0 dB verir. Çift kübik taban: *f* = 2: 31,884; *f* = 4: 26,511; *f* = 8: 23,502 dB. VAE, *f* = 8 çift kübiğe göre 4,3 dB, 48 kat sıkıştırmayla *f* = 4 çift kübiği (16 kat) bile geçer. Sınır: görüntüler JPEG/PNG örnek dosyalarından (baboon, lena, astronaut vb.) merkezden kırpılıp 512×512'ye ölçeklendi; makalenin ImageNet-val sayılarıyla (Tablo 8) karşılaştırılamaz.
- **PSNR görüntüye çok bağlı.** En düşük baboon (20,10) ve china (21,58): yoğun doku. En yüksek chelsea (31,74) ve rocket (31,37): geniş düz alanlar. Tek bir "VAE PSNR'ı" yoktur; veri kümesi söylenmeden sayı anlamsızdır.
- **Gizil std'si ve ölçek.** Ölçülen *σ̂* = 5,0778 (*c* = 0,19694); SD'nin kullandığı *c* = 0,18215 (*σ̂* = 5,49). %7,5 fark: Fark nedeni (ayrı ölçmedim): bu örnek küme farklı ve küçük (12 görüntü, 196 608 değer); SD'nin çarpanının hangi veriden tahmin edildiği makalede yazmaz. Çarpan bir sabit seçimdir ve modelle birlikte saklanır. Kanal std'leri eşit değil (5,28; 5,71; 4,86; 3,89) ve ortalamalar sıfır değil (0,71; − 1,53; − 0,44; 0,94); tek skaler çarpan kanalları eşitlemez.
- **KL.** 20,456 nat/eleman. 10⁻⁶ ağırlıkla kayıpta ≈ 0,335/görüntü. *μ* std'si 5,0778 ve örneklenen *z*'nin std'si 5,0778: `E_σ` çok küçük (posterior neredeyse nokta kütlesi), örnekleme gürültüsü belirleyici değil.
- **U-Net süresi.** Gizil 32 → 128 (konum 16 kat): süre 26,4 → 199,9 ms (7,56 kat; üs *e* = 0,730). Doğrusal altı: küçük girdilerde GPU doymuyor ve dikkat yalnız bazı katmanlarda. 64×64'te grup 2 için 46,2 ms; 25 adımda ≈ 1,16 sn (alıştırma 2). Piksel uzayı 512×512 için aynı ağı çalıştırmadık (bellek yetmez); Bölüm 1'deki sayılar analitiktir.
- **Elle döngü ile pipeline.** Her adımda elle DDIM güncellemesi ile `sch.step` arasındaki fark en çok 9,77·10⁻⁴ (fp16'nın bu büyüklükteki en küçük adımı; ilk ve son adımda 0). 25 adım sonunda pipeline ile elle gizil arasında maks fark 2,34·10⁻², ortalama 1,15·10⁻³ (gizil std'si 0,5727). Görüntüde PSNR 59,85 dB; piksellerin 39 320/262 144'ünde (%15) en az bir kanal farklı. Olası neden (ayrı ölçmedim): fp16'da işlem sırası farkı yuvarlama farkı bırakır ve 25 adımda birikir. Görsel olarak aynı ama bit olarak aynı değil.
- **CFG ve adım sayısı.** *g* = 1 (yönlendirme yok) ile *g* = 7,5 son giziller arasında ortalama mutlak fark 0,2568: yönlendirme çıktıyı büyük ölçüde değiştirir. 25 adıma göre ortalama mutlak gizil farkı: 5 adım 0,2996; 10 adım 0,1585; 50 adım 0,0394. 25 adım 50 adıma yakın, 5 adım uzak.
- **Çapraz dikkat.** İlk adımda dikkat kütlesinin %88,14'ü BOS belirtecinde, %3,35'i 10 sözcükte, %8,51'i EOS ve dolguda; son adımda %95,18, %1,80, %3,02. Satır toplamları 1,0000: softmax doğru. Kütle sözcüklerde değil BOS'ta toplanır (Hata 4).
- **Sınır.** Tek tohumlu tek örnek ve tek istem; kalite değerlendirmesi (FID, Ders 6.1) yapılmadı. Bu ders mekanizmayı ölçer, üretim kalitesini değil.

### Sık yapılan hatalar

**Hata 1: Ölçeği geri almadan kod çözmek.** Belirti: görüntü sönük, düşük kontrast. Ölçülen: aynı son gizil *ẑ* için doğru *D*(*ẑ*/0,18215) ile yanlış *D*(*ẑ*) arasında PSNR 22,91 dB; piksel std'si 17,4 (doğrusunda 28,9). Neden: eğitimde *z*·*c* verildi, kod çözücü ölçeksiz gizil bekler. Çare: `vae.decode(z / vae.config.scaling_factor)`; kodlarken `z * scaling_factor`. Çarpan modelle birlikte gelir; başka VAE'nin çarpanı kullanılmaz.

**Hata 2: Yeni otokodlayıcı için çarpanı ölçmemek.** Belirti (olası): örnekleme ile eğitim dağılımı uyuşmaz. Neden: *σ̂* 1'den çok farklıysa SNR eğrisi kayar (*σ̂* = 5,49 için SNR = 1 geçişi *t* = 354 yerine 816) ve *t* = *T* − 1'de SNR 0,1411 kalır: `z_T` varyansının %12,4'ü sinyaldir (alıştırma 3). Üretim 𝒩(0, *I*)'dan başlar; eğitim ve örnekleme uyuşmaz. Çare: makale Ek G: ilk gruptan *σ̂* tahmin et, *c* = 1/*σ̂*. Bu çalıştırmada kendi tahminimiz 0,19694, SD'ninki 0,18215: ikisi aynı mertebede; eğitim ve örneklemede aynısı kullanılmalıdır.

**Hata 3: guidance\_scale'i Ders 6.3'teki w sanmak.** Belirti: "7,5 çok yüksek" ya da "*w* = 7,5'te ... diye makalede yazıyor" karışıklığı. Neden: Diffusers `ε̃ = ε_u + g(ε_c − ε_u)` kullanır, *g* = 1 + *w*. Ölçülen: *g* = 1 ile *g* = 7,5 gizilleri arasında ortalama mutlak fark 0,2568. Çare: formülü yaz, *g* = 1'in yönlendirmesiz olduğunu hatırla; makale değerlerini çevirirken *g* = 1 + *w*.

**Hata 4: Çapraz dikkat haritasını "sözcük ilgisi" okumak.** Belirti: ham dikkat haritasında her konum aynı belirteçte toplanır. Ölçülen (ilk çapraz dikkat, 8 kafa, konum ve kafa ortalaması): BOS 0,8814, 10 sözcük 0,0335, EOS ve dolgu 0,0851; son adımda BOS 0,9518. Neden: softmax toplamı 1'e zorlar; "boşta" kalan kütle ilk belirtece (dikkat çukuru) yığılır. Çare: harita çıkarırken BOS ve dolgu sütunlarını atıp sözcük sütunlarını yeniden normalle; katman ve adım seç. Bu derste harita çıkarılmadı; yalnız kütle dağılımı ölçüldü.

**Hata 5: PSNR'ı veri kümesinden bağımsız sayı sanmak.** Belirti: "VAE'nin PSNR'ı 27,8 dB" cümlesi başka veride 20 dB çıkar. Ölçülen: aynı model, 12 görüntüde 20,10 (baboon) ile 31,74 dB (chelsea) arası. Makalenin Tablo 8'i ImageNet-val; *f* = 8, *c* = 4 için 23,07 dB. Çare: PSNR'ı veri kümesi, boyut ve yöntemle birlikte yaz; modeller arası karşılaştırmayı aynı görüntülerde yap (SD 1.5 VAE'si 26,795, ft-mse 27,795 dB).

**Hata 6: fp16'da pipeline ile elle döngüden bit eşitliği beklemek.** Belirti: iki gizil arasında fark 2,34·10⁻² (maks), ortalama 1,15·10⁻³; 39 320 piksel farklı. Neden (ayrı ölçmedim): fp16 yuvarlama sırası; her adımda en çok 9,77·10⁻⁴. Çare: eşitliği PSNR ile ya da `L_(∞)` eşiğiyle denetle (59,85 dB yeterince yakın); bit eşitliği için float32 kullan.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Tek bileşenli gizil örnekler *z* = (2, −2, 6, 0, 4). Makale Ek G'ye göre ölçek çarpanı *c* = 1/*σ̂* kaçtır? (Varyans 1/*N* ile, ortalama çıkarılır.)

a) 0,1250

b) 0,3536

c) 2,8284

d) 0,2887

**Soru 2.** 256×256×3 görüntü, *f* = 4 ve *c* = 4 kanallı gizil. Sayı olarak sıkıştırma oranı kaçtır?

a) 12

b) 16

c) 48

d) 3

**Soru 3.** Diffusers'ta *ε*ᵤ = −0,10, `ε_c = 0,30`, `guidance_scale` *g* = 5. Birleşik *ε̃* kaçtır?

a) 1,5

b) 2,0

c) 1,9

d) 2,3

**Soru 4.** İlk çapraz dikkat katmanında görüntü gizili 32×32 konumlu (*N* = 1024), metin *M* = 77 belirteçli. Bir kafa için dikkat matrisinin eleman sayısı kaçtır?

a) 1 048 576

b) 5929

c) 630 784

d) 78 848

**Soru 5.** Gizil std'si *σ̂* = 4 ve ölçeksiz kullanılıyor. SNR = *ᾱσ̂*²/(1 − *ᾱ*) = 1 olduğu *ᾱ*\* kaçtır?

a) 0,5000

b) 0,0588

c) 0,0625

d) 0,2500

### Kendin yap

1. ***f* = 16, *c* = 8.** 512×512×3 görüntü için gizil sayısını ve sıkıştırma oranını bul. Tablo 8'deki R-FID ve PSNR ile bölüm 3'ün sonuç cümlesini birleştirerek yorumla. **Cevap:**  Gizil 32·32·8 = 8192; oran 786 432/8192 = 96 (= 3*f*²/*c* = 3·256/8). Makale Tablo 8: R-FID 5,15, PSNR 20,83. *f* = 8, *c* = 4 (oran 48) için 1,14 ve 23,07. Oran iki katına çıkınca PSNR 2,24 dB düşer, R-FID 4,5 kat artar. Makale §4.1: LDM-{4-16} dengeli, ama ImageNet gibi karmaşık veri daha az sıkıştırma ister; *f* = 16 bu aralığın üstünde.
2. **Örnekleme maliyeti.** Bu çalıştırmada 64×64 gizil için grup 2'de U-Net ileri geçişi 46,2 ms. 25 adım için toplam U-Net süresini ve toplam örnek-geçişi sayısını hesapla. 50 adım için aynısı? **Cevap:**  25 adım × 46,2 ms = 1155 ms = 1,155 sn; her adım grup 2 olduğundan örnek-geçişi 25·2 = 50. 50 adım: 2,310 sn, örnek-geçişi 100. CFG olmasa grup 1 olurdu ve toplam geçiş yarıya inerdi (süre tam yarı değil: küçük girdide GPU doymuyor, ölçmedim). Kod çözücü ve metin kodlayıcı bir kez çalışır, bu toplama girmedi.
3. **Ölçeksiz gizilde son adım.** *σ̂* = 5,49, `ᾱ_(T−1) = 0,00466`. `z_T`'nin varyansını ve bu varyansın ne kadarının sinyal olduğunu hesapla. Bunun örnekleme açısından anlamı nedir? **Cevap:**  *ᾱσ̂*² = 0,00466·30,1401 = 0,14045. `Var(z_T) = 0,14045 + 0,99534 = 1,13579`. Sinyal payı 0,14045/1,13579 = 0,1237 (%12,4); SNR = 0,14045/0,99534 = 0,1411. Eğitim son adımda hâlâ sinyal görür; üretim ise saf 𝒩(0, *I*)'dan başlar. *c* = 1/*σ̂* ile *σ̂* = 1 olur ve SNR = 0,0047'ye iner (Ders 6.2'nin sıfıra yakın uç SNR'ı ile uyumlu).

## Konu 2: Difüzyon transformer: yama tokenları ve koşullandırma

### Önce hatırla

Ön koşul: Aşama 5 Ders 6.2, Ders 6.3, Ders 6.4, Konu 1. Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 ([Aşama 5, Ders 6.2](../../asama-5/lessons/0008-oz-dikkat-ve-vit.html)): ViT'te yama gömmesi nedir? 16×16 yama ve adım 16 olan bir evrişimle ilişkisi nedir? Bir ön-normalizasyonlu kodlayıcı bloğu hangi iki artık toplamdan oluşur?

**Soru 2.** Soru 2 ([Ders 6.3](0014-siniflandiricisiz-yonlendirme.html)): Sınıflandırıcısız yönlendirmede *ε̃* nasıl birleşir? DiT makalesinin *s* değeri ile Ders 6.3'ün *w* değeri arasında ne bağ var?

**Soru 3.** Soru 3 ([Ders 6.4](0018-proje-flow-matching-rectified-flow.html)): Ders 6.4'te gizil kaç boyutluydu? Ölçek çarpanı *c* neydi ve eğitim hedefi neydi?

### Neden gerekli

Konu 1'e kadar gürültü giderici ağ hep evrişimli U-Net'ti (Ders 6.2). Peebles ve Xie (2022, §1) bunu şöyle koyar: görüntü düzeyindeki üretken modellerde transformer yaygınlaşırken difüzyon modelleri U-Net'e bağlı kalmıştı. DiT bu bağı koparır. Gizil *z* = *E*(*x*) (Konu 1) yamalara bölünür, ViT bloklarından geçer. Sonuç: ölçekleme kuralı okunabilir hâle gelir. Stable Diffusion 3 ve FLUX.1 (Konu 3) bu çizginin devamıdır.

- **Neyi ölçeklersin?** Makalenin ana bulgusu (§5): FID, parametre sayısına değil ileri geçişin Gflops'una bağlı. Makale Tablo 4'ten hesapladığım log₁₀Gflops ile FID korelasyonu −0,930 (12 model). Aynı parametreyle (XL: yaklaşık 675 M) yama 8 → 4 → 2 iken FID 106,41 → 43,01 → 19,47.
- **Koşullandırma neden bu kadar önemli?** Aynı XL/2 modeli, 400K adımda: bağlam içi 35,24, çapraz dikkat 26,14, adaLN 25,21, adaLN-Zero 19,47 FID (Tablo 4). Fark yalnız kondisyonun bloğa girişinden gelir.
- **Maliyet ne kadar?** DiT-XL/2 bir ileri geçişte 118,62 Gflops (formülümle; makale 118,64). Piksel U-Net ADM 1120, gizil U-Net LDM-4 103,6 (makale §5.1).

### Sezgi

Transformer bir *dizi* ister; gizil ise bir *ızgara*. Köprü yamalamadır. Gizili *p*×*p* karelere böl, her kareyi düzleştir, doğrusal katmanla *d* boyuta taşı. Elde edilen *T* token, ViT'in "kelimeleri" olur. Konum bilgisi token sırasından gelmez; sin-cos konum gömmesi eklenir.

![4x4 gizil, p=2 ile dört yamaya bölünür, dört token satırı, doğrusal gömme ve konum gömmesi](gorsel/k2-sek-01.png)

*Şekil 1. Yamalama. 4×4 gizilde *p* = 2 dört yama verir; her yama satır sırasıyla düzleşir (kod çıktısı 1, madde a). Makale Şekil 4: *p* yarıya inince *T* dört katına çıkar.*

Koşul (zaman *t* ve sınıf *y*) nasıl girer? Dört seçenek var; hepsi makale Şekil 3'te.

- **Bağlam içi.** *t* ve *y* gömmeleri iki ek token olur. Standart ViT bloğu değişmez. Ek yük küçük.
- **Çapraz dikkat.** Görüntü tokenları sorgu, `[e_t, e_y]` dizisi anahtar ve değer. Ek dikkat katmanı: yaklaşık %15 daha çok Gflops.
- **adaLN.** LayerNorm'un ölçek ve kaydırması koşuldan üretilir. Ek maliyet en az. Aynı fonksiyon bütün tokenlara uygulanır.
- **adaLN-Zero.** adaLN artı her artık kolun önünde, koşuldan üretilen bir kapı *α*. Kapı sıfır ilklenir: blok başta kimliktir.

![adaLN-Zero bloğunun veri akışı: iki artık kol, her birinde LayerNorm, modülasyon, alt katman, kapı ve toplama; koşuldan altı vektör](gorsel/k2-sek-02.png)

*Şekil 2. adaLN-Zero bloğu (makale Şekil 3 sağ, §3.2). Mavi: koşuldan gelen kaydırma ve ölçek; yeşil: kapı. *α*₁ = *α*₂ = 0 iken iki artık kol da sıfır katkı verir ve *x* aynen çıkar.*

Üç tasarım kararı.

- **Neden transformer?** Makale §3.2: standart transformerin ölçekleme özelliklerini korumak. DiT, ViT'i olabildiğince sadık izler.
- **Neden kapı sıfır?** Makale §3.2: artık bloğu kimlik ilklemek ResNet'lerde ve difüzyon U-Net'lerinde (bloğun son evrişimini sıfırlamak) işe yaradı; aynı fikir DiT'e taşındı. Ağ derinse, ilk adımlarda 28 rastgele bloğun gürültüsü yerine temiz bir kimlik zinciri vardır.
- **Neden Gflops ölçüt?** *p* küçülürse parametre değişmez, ama token ve hesap artar. Makale bu ayrımı kullanarak hesabın belirleyici olduğunu gösterir (matematik, madde 6).

### Matematik: adım adım

**Gösterim.** *z* ∈ ℝ*C*×*I*×*I*: gizil (makale: *I*×*I*×*C*). *p*: yama kenarı, *I* ona bölünür. *T* = (*I*/*p*)²: token sayısı. *d*: gizli boyut; *N*: blok sayısı; *h*: kafa sayısı. *e**t*, *e**y* ∈ ℝ*d*: zaman ve sınıf gömmesi; `c = e_t + e_y`. γ, β, α ∈ ℝ*d*: ölçek, kaydırma, kapı. ⊙: eleman çarpımı. Makale numaraları Peebles ve Xie (2212.09748) içindir; makalede numaralı denklem yoktur, bölüm ve şekil numarası verilir.

#### 1. Yamalama ve token sayısı (makale §3.2, Şekil 4)

**Tanım.** *z* için yama (*a*, *b*), *a*, *b* ∈ {0, …, *I*/*p* − 1}, şu bloktur: *z*:,  *ap*:(*a* + 1)*p*,  *bp*:(*b* + 1)*p*. Yamalar satır sırasıyla dizilir. Yama içi sıra (satır, sütun, kanal)'dir. Her yama *p*²*C* boyutlu vektöre düzleşir.

**Adım 1, sayım.** *T* = (*I*/*p*)²; token boyu *p*²*C*. *I* = 32, *C* = 4: *p* = 8: *T* = 16, boyu 256; *p* = 4: *T* = 64, boyu 64; *p* = 2: *T* = 256, boyu 16. Çarpım *T*·*p*²*C* = *I*²*C* = 4096 hep aynı: yamalama bilgi atmaz, yalnız yeniden dizer.

**Adım 2, yama gömmesi.** `x_i = W_Eyama_i + b_E`, *W**E* ∈ ℝ*d*×*p*2*C*. Bu, *C* giriş kanallı, *d* çıkış kanallı, çekirdek ve adım *p* olan evrişimdir (kod çıktısı 2'de ölçülür). Parametre: *p*²*Cd* + *d*. *p* küçüldükçe bu terim küçülür; makale: "*p* değişince parametre sayısı anlamlı değişmez".

**Adım 3, konum gömmesi.** Makale §3.2: ViT'in sabit sin-cos gömmesi tüm tokenlara eklenir. İki eksenli sürümde *d*/2 boyut satıra, *d*/2 boyut sütuna ayrılır. Tek eksende *m* konumu için `ω_k = 10000^(−k/(d′/2))`, *k* = 0, …, *d*′/2 − 1, gömme [sin(*mω*ₖ)]ₖ‖[cos(*mω*ₖ)]ₖ (*d*′: o eksenin boyu). *d* = 4, 2×2 ızgarada *d*′ = 2, tek frekans *ω*₀ = 1: token (satır 0, sütun 1) = [sin 0, cos 0, sin 1, cos 1] = [0; 1; 0,8415; 0,5403] (çıktı 1, madde e).

#### 2. Maliyet: *p* yarıya inince ne olur (makale §3.2, §5)

**Tanım.** Çarpma-toplama (MAC) sayısı. Makalenin "Gflops"u MAC'tir (kod çıktısı 4'te doğrulanır; FLOP = 2 MAC, Aşama 5 Ders 6.2).

**Adım 1, bir blok, *T* token, boyut *d*.** *Q*, *K*, *V*: 3*Td*². Dikkat çıkış izdüşümü: *Td*². MLP (*d* → 4*d* → *d*): 8*Td*². *QK*ᵀ ve *AV*: 2*T*²*d*. Toplam:

![Formül: \mathrm{MAC}_{\text{blok}}=12\,T\,d^2+2\,T^2d\;+\;6d^2\quad(\text{son terim: modülasyon, örnek başına}).](gorsel/k2-form-01.png)

**Adım 2, *p* yarıya.** *T* → 4*T*. 12*Td*² → 4×; 2*T*²*d* → 16×. Toplam en az 4 kat (makale: "en az dört katına çıkar"). *d* büyükse 12*Td*² baskındır, oran 4'e yakındır.

**Adım 3, tüm model.** `MAC = N·MAC_(blok) + MAC_ek`; ek: yama gömmesi *T* *p*²*C* *d*, son katman *T* *d* *p*²·2*C*, zaman MLP'si 256*d* + *d*², son modülasyon 2*d*². DiT-XL/2 (*T* = 256, *d* = 1152, *N* = 28): 12*Td*² = 4 076 863 488; 2*T*²*d* = 150 994 944; 6*d*² = 7 962 624; blok 4 235 821 056; 28 blok 118 602 989 568; ek 18 432 000; toplam 118,62 G (kod: çıktı 1, madde f). Makale 118,64.

**Adım 4, koşullandırma ek yükü.** Bağlam içi: *T* → *T* + 2 (258 token); blok başına fark 34 219 008; adaLN-Zero modülasyonu olmadığından toplamda net +%0,62 (çıktı 4). Çapraz dikkat: görüntü sorgusu *Td*², çıkış *Td*² (ek 2*Td*² = 679 477 248), iki tokenlık *K*, *V* ve dikkat 6 488 064; 28 blokta 19 207 028 736, yani %16,19; modülasyonsuz olduğu için net +%16,00 (çıktı 4). Makale "yaklaşık %15". adaLN: modülasyon 4*d*², net −%0,06.

#### 3. adaLN-Zero (makale §3.2, Şekil 3)

**Adım 1, koşul gömmesi.** Zaman: *t* için 256 boyutlu sinüs gömmesi, iki katmanlı MLP (SiLU) ile *d* boyuta. Sınıf: öğrenilen gömme tablosu; eğitimde koşul rastgele düşürülünce yerine konan "boş" indeksi (makale §3.1, Ek A). `c = e_t + e_y`.

**Adım 2, altı vektör.** Makale Ek A: her adaLN katmanı *c*'yi SiLU'ya ve çıkışı 6*d* olan (adaLN-Zero) ya da 4*d* olan (adaLN) doğrusal katmana verir:

![Formül: (\gamma_1,\beta_1,\alpha_1,\gamma_2,\beta_2,\alpha_2)=W_{\mathrm{mod}}\,\mathrm{SiLU}(c)+b_{\mathrm{mod}},\qquad W_{\mathrm{mod}}\in\mathbb R^{6d\times d}.](gorsel/k2-form-02.png)

**Adım 3, blok.** mod(*u*; *γ*, *β*) = *u*⊙(1 + *γ*) + *β* olsun. Bu derste (1 + *γ*) biçimini kullandım: *γ* = 0 kimlik ölçek verir. Makale metni yalnız "ölçek *γ*, kaydırma *β*" der; (1 + *γ*) biçimi makalede yazılı değil, kodumun seçimidir. Blok:

![Formül: x'=x+\alpha_1\odot\mathrm{Dikkat}\big(\mathrm{mod}(\mathrm{LN}(x);\gamma_1,\beta_1)\big),\qquad x''=x'+\alpha_2\odot\mathrm{MLP}\big(\mathrm{mod}(\mathrm{LN}(x');\gamma_2,\beta_2)\big).](gorsel/k2-form-03.png)

LN'nin kendi ölçek ve kaydırması yok (afinsiz); onları *γ*, *β* üstlenir. *γ*, *β*, *α* örnek başına *d* boyutlu vektördür, tokena bağlı değildir. Makale: adaLN, aynı fonksiyonu bütün tokenlara uygulayan tek mekanizma.

**Adım 4, sıfır ilkleme.** `W_mod`'un *α*₁, *α*₂ satırları ve yanlılığın o girdileri sıfır: *α*₁ = *α*₂ = 0 (her *c* için). O hâlde *x*′ = *x* + 0⊙(·) = *x* ve *x*′′ = *x*′. Blok kimliktir; alt katmanın çıktısı ne olursa olsun (ölçülen: maks fark 0, çıktı 3). Makale: "MLP'yi tüm *α* için sıfır vektör çıkaracak biçimde ilklendiriyoruz". Tam modelde son doğrusal katman da sıfırdır (makale §4), böylece ilk çıktı tamamen sıfırdır (ölçülen 0,0).

**Adım 5, ilk gradyan.** *F* bir alt katman (dikkat ya da MLP) olsun; *x*′′ = *x* + *α*⊙*F*(*h*), *h* = mod(LN(*x*); *γ*, *β*). Zincir kuralı: ∂ℒ/∂α = ∂ℒ/∂*x*′′⊙*F*(*h*), genelde sıfır değil. ∂ℒ/∂θ*F* = α⊙(·) = 0, ∂ℒ/∂(γ, β) = 0 (ikisi de *α* üzerinden geçer). Yani tek başına bir blokta ilk adımda yalnız kapı satırları öğrenir; *α* sıfırdan çıkınca bloğun geri kalanı da gradyan almaya başlar. Tam modelde son doğrusal katman da sıfırdır; bloklara dönen gradyan *W*ₛₒₙᵀ(·) = 0 olur. Bu yüzden tam modelde ilk adımda yalnız son katman öğrenir, kapılar ikinci adımdan itibaren gradyan alır (ayrıca denedim; çıktı dosyasında yok). Ölçüm (çıktı 3, tek blok): kapı satırlarında ‖∇‖ = 52,48; 50,59; kaydır, ölçek, qkv ve MLP'de 0,0000.

**Adım 6, parametre payı.** Modülasyon: 6*d*² + 6*d* parametre/blok. XL (*d* = 1152, *N* = 28): 223 147 008 (toplam ≈ 675 M'nin %33,1'i). adaLN (4*d*) ile fark *N*(2*d*² + 2*d*) = 74 382 336; makale Tablo 4'te 675 − 600 = 75 M (çıktı 4, alıştırma 2).

#### 4. Son katman, unpatchify ve öğrenilen varyans (makale §3.2, §3.1)

**Adım 1.** Son blokten sonra (uyarlanabilir) LayerNorm ve doğrusal çözücü: her token → *p*²·*c*ₒᵤₜ sayı. Makale: çıktı *p*×*p*×2*C* tensörü; 2*C* çünkü gürültü tahmini ve köşegen kovaryans tahmini.

**Adım 2, unpatchify.** (*B*, *T*, *p*²*c*) → (*B*, *h*, *w*, *p*, *p*, *c*) → (*B*, *c*, *hp*, *wp*): yamalamanın tam tersi permütasyon. Ölçülen: gidiş-dönüş maks fark 0; einops `rearrange` ile eşit.

**Adım 3, öğrenilen varyans.** Makale §3.1: Nichol ve Dhariwal yaklaşımı. `ε_θ` basit kayıpla, `Σ_θ` tam `D_KL` ile eğitilir: ℒsimple(θ) = ‖εθ(*x**t*) − ε*t*‖2². Bu derste kodda ağ 2*C* çıktıyı verebilir (`sigma_ogren=True`); eğitimde Ders 6.4'ün CFM hedefi kullanıldığı için yalnız *C* kanallı hız çıktısı (*c*ₒᵤₜ = *C*) var.

#### 5. Sınıf koşulu ve yönlendirme (makale §3.1)

Eğitimde *y* olasılıkla ∅ (boş sınıf) ile değiştirilir. Örneklemede: ε̂ = εθ(*x**t*, ∅) + *s* (εθ(*x**t*, *y*) − εθ(*x**t*, ∅)). *s* = 1 yönlendirmesiz. Elle: `ε_u = 0,2, ε_c = 0,5`: *s* = 1 → 0,50; *s* = 1,5 → 0,65; *s* = 4 → 1,40 (çıktı 1, madde h). Makale Ek A: yönlendirme yalnız ilk 3 gizil kanala uygulanır; 1 + *x* ölçeği 3 kanalda, 1 + (3/4)*x* ölçeğine 4 kanalda yaklaşık denktir (1,5 ile FID 2,27; 1,375 ile 2,20). Bu derste yönlendirme yok; yalnız koşullu örnekleme.

#### 6. Gflops ile FID (makale §5, Şekil 8)

**Veri.** Makale Tablo 4: 12 model, 400K adım, yönlendirmesiz FID-50K. Çıktı 4'te formülümle parametre ve Gflops'u yeniden ürettim. Korelasyon (kod çıktısı 5): *r*(log₁₀ Gflops, FID) = −0,930; Spearman −0,916. Log-log doğru: log₁₀ FID = −0,365 log₁₀ Gflops + 2,139: Gflops 10 kat artınca FID `10^(−0,365) = 0,43` katına iner.

**Okuma.** (i) Aynı hesap, farklı boyut: S/2 (6,06 G, 33 M parametre) FID 68,40; B/4 (5,56 G, 130 M) 68,38. (ii) Aynı parametre, farklı hesap: XL/8, XL/4, XL/2 için 106,41; 43,01; 19,47. (iii) Büyük model hesabı daha verimli kullanır (makale Şekil 9): XL/4, yaklaşık 10¹⁰ Gflops eğitim hesabından sonra XL/2'nin gerisinde kalır. Eğitim hesabı: Gflops × batch × adım ×3 (geri geçiş ≈ 2× ileri). XL/2, 400K adım, batch 256: 3,6446·10¹⁰ Gflops.

**Örnekleme hesabı model hesabının yerini tutmaz** (§5.2): L/2 ile 1000 adım 80,71 Tflops, XL/2 ile 128 adım 118,64·128 = 15,19 Tflops (5,31 kat az); yine de XL/2'nin FID-10K'sı 23,7 ve L/2'ninki 25,9.

**U-Net'e göre avantaj.** Makale §5.1: yönlendirmeli FID-50K, DiT-XL/2 (cfg 1,50) 2,27; önceki en iyi LDM 3,60. DiT-XL/2 118,6 Gflops; LDM-4 103,6; ADM-U 742; ADM 1120. Yani DiT, piksel U-Net'lerden 6,3 (ADM-U) ile 9,4 (ADM) kat az hesapla iyi sonuç verir ve gizil U-Net'e yakın hesapla geçer. Bu karşılaştırma tek noktadır (XL/2'ye karşı bildirilen U-Net'ler); aynı ölçekleme taramasının U-Net'e uygulanmış hâli makalede yok.

#### 7. REPA (2024): ara öznitelikleri hizalamak

**Uyarı.** REPA makalesi bu dersin kaynak metinlerinde yok; aşağıdakiler genel fikirdir, ayrıntı ve sayılar doğrulanmadı, çalıştırmadım.

Fikir: DiT'in bir ara bloğundaki token öznitelikleri, küçük bir izdüşüm başlığından geçirilip önceden eğitilmiş bir görü kodlayıcısının (öz-denetimli, DINO ailesi gibi) aynı yamalar için ürettiği özniteliklere benzetilir. Kayıp, difüzyon kaybına bir ağırlıkla eklenen eksi ortalama kosinüs benzerliğidir: ℒ = ℒdifüzyon − λ·1/*T*∑*n*cos(*h*ϕ(*x**n*),  *y**n*). Oyuncak: *h* = {(1, 0), (0, 1)}, *y* = {(1, 1), (1, 0)}: kosinüsler 0,70711 ve 0, kayıp terimi −0,35355 (çıktı 1, madde d). Makalenin iddiası: DiT/SiT eğitimi belirgin biçimde hızlanır, çünkü temsil öğrenmek difüzyon kaybıyla yavaş olur. Bu derste ölçülmedi.

### Elle örnek

Her ara sayı kodla doğrulanır (kod bölümü, çıktı 1-5 ve 8).

![Türetme kartı: ](gorsel/k2-tur-01.png)

*Türetme kartı:  (adımlar numaralı).*

### Kod

Dosya: `asama-6/kod/0020_dit_adaln_zero.py`. Ders 6.4'ten VAE (Ders 6.1'den), Euler örnekleyici ve Ders 6.2'den FID ile sınıflandırıcı içe aktarılır (yeniden yazılmadı). Sekiz bölüm: (1) elle örnekler; (2) şekil denetimi; (3) başlangıçta kimlik ve ilk gradyan; (4) makale tablosundaki parametre ve Gflops'un yeniden üretimi; (5) Gflops ile FID; (6) Ders 6.4 gizillerinde dört koşullandırma yöntemi; (7) model boyutu ve yama boyutu taraması; (8) sınav ve alıştırma sayıları. Gizil, 16 boyutlu vektörü 1×4×4 "görüntüye" katlayarak elde edilir (bölüm "Yorum"da sınırı). Bölüm 6-7 yaklaşık sekiz dakika sürer.

```
python araclar/gpu_calistir.py asama-5/.venv-gpu/Scripts/python.exe -X utf8 asama-6/kod/0020_dit_adaln_zero.py > asama-6/kod/cikti/0020_cikti.txt
```

#### Yamalama ve geri katlama

```
def yamala(z, p):
    """(B, C, I, I) -> (B, T, p*p*C), T = (I/p)^2. Yamalar satır sırasıyla; yama içinde (satır, sütun, kanal)."""
    B, C, I, _ = z.shape
    h = I // p
    x = z.reshape(B, C, h, p, h, p).permute(0, 2, 4, 3, 5, 1)    # B h w py px C
    return x.reshape(B, h * h, p * p * C)


def yama_geri(x, p, c):
    """(B, T, p*p*c) -> (B, c, I, I): yamalamanın tersi (unpatchify)."""
    B, T, _ = x.shape
    h = int(round(T ** 0.5))
    x = x.reshape(B, h, h, p, p, c).permute(0, 5, 1, 3, 2, 4)    # B c h py w px
    return x.reshape(B, c, h * p, h * p)
```

#### adaLN-Zero bloğu ve diğer üç tür

```
def modulate(x, kaydir, olcek):
    """adaLN: x (B, T, d); kaydir ve olcek (B, d): x (1 + olcek) + kaydir."""
    return x * (1 + olcek[:, None]) + kaydir[:, None]


class Dikkat(nn.Module):
    def __init__(self, d, bas):
        super().__init__()
        self.bas = bas
        self.qkv = nn.Linear(d, 3 * d)
        self.cik = nn.Linear(d, d)

    def forward(self, x):
        B, T, d = x.shape
        q, k, v = self.qkv(x).reshape(B, T, 3, self.bas, d // self.bas).permute(2, 0, 3, 1, 4)
        o = F.scaled_dot_product_attention(q, k, v)
        return self.cik(o.transpose(1, 2).reshape(B, T, d))


class CaprazDikkat(nn.Module):
    """Sorgu görüntü tokenlarından; anahtar ve değer koşul dizisinden (t ve sınıf gömmesi, M = 2)."""

    def __init__(self, d, bas):
        super().__init__()
        self.bas = bas
        self.q = nn.Linear(d, d)
        self.kv = nn.Linear(d, 2 * d)
        self.cik = nn.Linear(d, d)

    def forward(self, x, c):
        B, T, d = x.shape
        q = self.q(x).reshape(B, T, self.bas, d // self.bas).transpose(1, 2)
        k, v = self.kv(c).reshape(B, c.shape[1], 2, self.bas, d // self.bas).permute(2, 0, 3, 1, 4)
        o = F.scaled_dot_product_attention(q, k, v)
        return self.cik(o.transpose(1, 2).reshape(B, T, d))


class DiTBlok(nn.Module):
    """tur: 'adaln_sifir' (adaLN-Zero), 'adaln', 'baglam_ici' (standart ön-normalizasyonlu blok), 'capraz'."""

    def __init__(self, d, bas, tur):
        super().__init__()
        self.tur = tur
        afin = tur in ("baglam_ici", "capraz")
        self.n1 = nn.LayerNorm(d, elementwise_affine=afin, eps=1e-6)
        self.n2 = nn.LayerNorm(d, elementwise_affine=afin, eps=1e-6)
        self.dikkat = Dikkat(d, bas)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(approximate="tanh"), nn.Linear(4 * d, d))
        if tur == "adaln_sifir":
            self.mod = nn.Sequential(nn.SiLU(), nn.Linear(d, 6 * d))
        elif tur == "adaln":
            self.mod = nn.Sequential(nn.SiLU(), nn.Linear(d, 4 * d))
        elif tur == "capraz":
            self.n3 = nn.LayerNorm(d, eps=1e-6)
            self.capraz = CaprazDikkat(d, bas)

    def forward(self, x, c, cs=None):
        """x: (B, T, d) görüntü tokenları; c: (B, d) = t gömmesi + sınıf gömmesi; cs: (B, 2, d) [t, sınıf] dizisi."""
        if self.tur == "adaln_sifir":
            k1, s1, g1, k2, s2, g2 = self.mod(c).chunk(6, dim=1)       # kaydır, ölçek, kapı (dikkat; MLP)
            x = x + g1[:, None] * self.dikkat(modulate(self.n1(x), k1, s1))
            x = x + g2[:, None] * self.mlp(modulate(self.n2(x), k2, s2))
        elif self.tur == "adaln":
            k1, s1, k2, s2 = self.mod(c).chunk(4, dim=1)
            x = x + self.dikkat(modulate(self.n1(x), k1, s1))
            x = x + self.mlp(modulate(self.n2(x), k2, s2))
        else:
            x = x + self.dikkat(self.n1(x))
            if self.tur == "capraz":
                x = x + self.capraz(self.n3(x), cs)
            x = x + self.mlp(self.n2(x))
        return x
```

#### Model, son katman ve ilkleme

```
class SonKatman(nn.Module):
    """Son katman: (uyarlanır) LayerNorm, her tokenı p*p*c_out sayıya doğrusal çözer."""

    def __init__(self, d, p, c_out, uyarlanir):
        super().__init__()
        self.uyarlanir = uyarlanir
        self.norm = nn.LayerNorm(d, elementwise_affine=not uyarlanir, eps=1e-6)
        self.lin = nn.Linear(d, p * p * c_out)
        if uyarlanir:
            self.mod = nn.Sequential(nn.SiLU(), nn.Linear(d, 2 * d))

    def forward(self, x, c):
        if self.uyarlanir:
            k, s = self.mod(c).chunk(2, dim=1)
            x = modulate(self.norm(x), k, s)
        else:
            x = self.norm(x)
        return self.lin(x)


class DiT(nn.Module):
    def __init__(self, I=I_GIZIL, C=C_GIZIL, p=1, d=128, derinlik=4, bas=4, tur="adaln_sifir",
                 sigma_ogren=False, n_sinif=10):
        super().__init__()
        assert I % p == 0 and d % 4 == 0
        self.I, self.C, self.p, self.tur, self.n_sinif = I, C, p, tur, n_sinif
        self.c_out = 2 * C if sigma_ogren else C
        self.yama = nn.Linear(p * p * C, d)                                   # yama gömmesi = doğrusal katman
        self.register_buffer("pos", torch.tensor(sincos_2d(d, I // p), dtype=torch.float32)[None])
        self.t_gom = nn.Sequential(nn.Linear(256, d), nn.SiLU(), nn.Linear(d, d))
        self.y_gom = nn.Embedding(n_sinif + 1, d)                             # son indeks: boş sınıf
        self.bloklar = nn.ModuleList([DiTBlok(d, bas, tur) for _ in range(derinlik)])
        self.son = SonKatman(d, p, self.c_out, tur in ("adaln_sifir", "adaln"))
        self.baslat()

    def baslat(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
        nn.init.normal_(self.y_gom.weight, std=0.02)
        nn.init.normal_(self.t_gom[0].weight, std=0.02)
        nn.init.normal_(self.t_gom[2].weight, std=0.02)
        if self.tur == "adaln_sifir":                 # kapı (alfa) satırları sıfır: blok başta kimlik
            for b in self.bloklar:
                d = b.mod[1].weight.shape[1]
                for a in (2, 5):
                    nn.init.zeros_(b.mod[1].weight[a * d:(a + 1) * d])
                    nn.init.zeros_(b.mod[1].bias[a * d:(a + 1) * d])
        nn.init.zeros_(self.son.lin.weight)           # makale §4: son doğrusal katman sıfır
        nn.init.zeros_(self.son.lin.bias)

    def gomme(self, t, y):
        te = self.t_gom(d9.zaman_gommesi(1000.0 * t, 256))
        return te, self.y_gom(y)

    def forward(self, z, t, y):
        """z: (B, C, I, I); t in [0, 1]: (B,); y: (B,) sınıf (n_sinif = boş). Çıktı (B, c_out, I, I)."""
        x = self.yama(yamala(z, self.p)) + self.pos
        te, ye = self.gomme(t, y)
        c = te + ye
        T = x.shape[1]
        if self.tur == "baglam_ici":                  # t ve sınıf, dizinin sonuna iki ek token
            x = torch.cat([x, te[:, None], ye[:, None]], dim=1)
        cs = torch.stack([te, ye], dim=1) if self.tur == "capraz" else None
        for b in self.bloklar:
            x = b(x, c, cs)
        x = self.son(x[:, :T], c)
        return yama_geri(x, self.p, self.c_out)
```

#### Eğitim (Ders 6.4 hedefi, sınıf koşullu)

```
def egit_dit(V, tur, p, d, derinlik, tohum, adim=ADIM, ad=""):
    """Ders 0018 hedefi (CFM, sigma_min = 0,01): E || x1 - (1-smin) x0 - v(x_t, t, y) ||^2, sınıf koşullu.
    Gizil x1 = c (mu + sigma eps); sınıf %10 oranında boş sınıfla değiştirilir (DiT; yönlendirme için)."""
    vae, mu_e, sig_e, ye, c, sinif, mu_ref, S_ref = V
    tohum_sabitle(tohum)
    model = DiT(p=p, d=d, derinlik=derinlik, bas=4, tur=tur).to(CIHAZ)
    ema = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.0, fused=True)
    son, t0 = [], time.time()
    for i in range(1, adim + 1):
        for g in opt.param_groups:
            g["lr"] = LR * min(1.0, i / ISINMA) * 0.5 * (1 + math.cos(math.pi * i / adim))
        j = torch.randint(0, mu_e.shape[0], (BATCH,), device=CIHAZ)
        x1 = c * (mu_e[j] + sig_e[j] * torch.randn(BATCH, 16, device=CIHAZ))
        y = torch.where(torch.rand(BATCH, device=CIHAZ) < SINIF_DUSUR, torch.full_like(ye[j], 10), ye[j])
        x0 = torch.randn_like(x1)
        t = torch.rand(BATCH, device=CIHAZ)
        xt = (1 - (1 - SMIN) * t[:, None]) * x0 + t[:, None] * x1
        hedef = x1 - (1 - SMIN) * x0
        v = model(xt.reshape(-1, C_GIZIL, I_GIZIL, I_GIZIL), t, y).reshape(BATCH, 16)
        kayip = ((v - hedef) ** 2).sum(1).mean()
        opt.zero_grad(set_to_none=True)
        kayip.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        d9.ema_guncelle(ema, model, EMA)
        if i > adim - 500:
            son.append(kayip.item())
    for q in ema.parameters():
        q.requires_grad_(False)
    return ema, float(np.mean(son)), time.time() - t0
```

#### Çıktı 1: elle örnekler

```
(a) 4x4 gizil, değerler 1..16; yamalama:
    p = 2: T = (4/2)^2 = 4, token boyu p*p*C = 4
      token 0: [1, 2, 5, 6]
      token 1: [3, 4, 7, 8]
      token 2: [9, 10, 13, 14]
      token 3: [11, 12, 15, 16]
    p = 1: T = (4/1)^2 = 16, token boyu p*p*C = 1
    geri: yama_geri(yamala(z, 2)) == z: True
    I = 32: p = 2 -> T = 256, token boyu 16 (C = 4)
    I = 32: p = 4 -> T = 64, token boyu 64 (C = 4)
    I = 32: p = 8 -> T = 16, token boyu 256 (C = 4)
(b) adaLN-Zero tek token, d = 4 (Üç adım: LayerNorm, modülasyon, kapılı toplama):
    x = [2.0, -1.0, 0.0, 3.0]: ortalama 1.0000, varyans 2.5000, std 1.581139
    LN(x) = [0.6325, -1.2649, -0.6325, 1.2649]
    kaydır 0,5 ve ölçek 0,2: h = LN (1 + 0,2) + 0,5 = [1.2589, -1.0179, -0.2589, 2.0179]
    kapı alfa = 0.0: x + alfa F(h) = [2.0, -1.0, 0.0, 3.0]
    kapı alfa = 0.3: x + alfa F(h) = [2.3, -1.6, 0.15, 3.0]
    kapı alfa = 1.0: x + alfa F(h) = [3.0, -3.0, 0.5, 3.0]
(c) Blok başına modülasyon parametresi: Linear(d, 6d) = 6 d^2 + 6 d
    DiT-S: d = 384: 887,040 parametre/blok; 12 blokta 10,644,480
    DiT-B: d = 768: 3,543,552 parametre/blok; 12 blokta 42,522,624
    DiT-L: d = 1024: 6,297,600 parametre/blok; 24 blokta 151,142,400
    DiT-XL: d = 1152: 7,969,536 parametre/blok; 28 blokta 223,147,008
(d) REPA hizalama kaybı oyuncağı (makale bu derste doğrulanmadı; biçim: -ortalama kosinüs): 2 token, 2 boyut
    kosinüs = [0.70711, 0.0]; kayıp = -ortalama = -0.35355
(e) Sin-cos konum gömmesi, d = 4, 2x2 yama ızgarası (ilk iki sayı satırdan, son iki sayı sütundan: [sin y, cos y, sin x, cos x]):
    token 0 (satır 0, sütun 0): [0.0, 1.0, 0.0, 1.0]
    token 1 (satır 0, sütun 1): [0.0, 1.0, 0.8415, 0.5403]
    token 2 (satır 1, sütun 0): [0.8415, 0.5403, 0.0, 1.0]
    token 3 (satır 1, sütun 1): [0.8415, 0.5403, 0.8415, 0.5403]
(f) DiT-XL/2 (I = 32, C = 4, p = 2, d = 1152, N = 28) bir ileri geçiş, MAC dökümü:
    T d^2 = 339,738,624; 12 T d^2 = 4,076,863,488; 2 T^2 d = 150,994,944; 6 d^2 = 7,962,624
    blok = 4,235,821,056; 28 blok = 118,602,989,568; ek (yama gömme, son katman, t gömmesi, son modülasyon) = 18,432,000
    toplam = 118,621,421,568 MAC = 118.62 G; formül işlevi mac_dit: 118.62 G
    çapraz dikkat ek yükü: blok başına q + çıkış 2 T d^2 = 679,477,248, M = 2 için anahtar-değer ve dikkat 6,488,064; toplam ek 19,207,028,736 = 16.19 %
    bağlam içi: T = 258 token; blok başına fark 34,219,008
(g) Örnekleme bütçesi (makale §5.2): Gflops x adım
    DiT-L/2, 1000 adım: 80,71 x 1000 = 80.71 Tflops; DiT-XL/2, 128 adım: 118,64 x 128 = 15.19 Tflops; oran 5.31
    eğitim hesabı (makale Şekil 9): Gflops x batch x adım x 3; DiT-XL/2, 400K adım, batch 256: 3.6446e+10 Gflops
(h) Yönlendirme (makale §3.1): eps = eps_u + s (eps_c - eps_u); eps_u = 0,2, eps_c = 0,5
    s = 1.0: eps = 0.50
    s = 1.5: eps = 0.65
    s = 4.0: eps = 1.40
```

#### Çıktı 2: şekil denetimi

```
2. Şekil denetimi
======================================================================
I =  4, C = 1, p = 1: token (3, 16, 1); gidiş-dönüş maks fark 0.0e+00; einops ile eşit: True
I =  4, C = 1, p = 2: token (3, 4, 4); gidiş-dönüş maks fark 0.0e+00; einops ile eşit: True
I =  4, C = 1, p = 4: token (3, 1, 16); gidiş-dönüş maks fark 0.0e+00; einops ile eşit: True
I = 32, C = 4, p = 2: token (3, 256, 16); gidiş-dönüş maks fark 0.0e+00; einops ile eşit: True
I = 32, C = 4, p = 4: token (3, 64, 64); gidiş-dönüş maks fark 0.0e+00; einops ile eşit: True
I = 32, C = 4, p = 8: token (3, 16, 256); gidiş-dönüş maks fark 0.0e+00; einops ile eşit: True
yama gömmesi: Linear(p*p*C, d) ile Conv2d(C, d, p, adım p) arası maks fark 2.2e-15
DiT(I=32, C=4, p=2, sigma_ogren=True): çıktı (2, 8, 32, 32) = (B, 2C, I, I): ilk 4 kanal gürültü, son 4 kanal köşegen kovaryans
```

#### Çıktı 3: başlangıçta kimlik ve ilk gradyan

```
3. Başlangıçta kimlik ve ilk adım gradyanları
======================================================================
blok adaln_sifir : maks |blok(x) - x| = 0.000e+00; ortalama |blok(x) - x| = 0.000e+00
blok adaln       : maks |blok(x) - x| = 1.449e+00; ortalama |blok(x) - x| = 2.730e-01
blok baglam_ici  : maks |blok(x) - x| = 8.995e-01; ortalama |blok(x) - x| = 2.136e-01
blok capraz      : maks |blok(x) - x| = 1.226e+00; ortalama |blok(x) - x| = 2.794e-01
adaLN-Zero bloğu, ilk geri geçiş, ‖gradyan‖:
  modülasyon satırları: kaydır1 0.0000, ölçek1 0.0000, kapı1 52.4775, kaydır2 0.0000, ölçek2 0.0000, kapı2 50.5945
  dikkat qkv ağırlığı 0.0000; MLP ilk katman 0.0000
tam model (son doğrusal katman sıfır) çıktısı: maks |çıktı| = 0.0e+00
```

#### Çıktı 4: makale tablosunun yeniden üretimi

```
4. Makale Tablo 1 ve Tablo 4: parametre sayısı ve Gflops (I = 32, C = 4, öğrenilen varyans, 1000 sınıf)
======================================================================
model     parametre (M)  makale   Gflops  makale   MAC formülü / 1e9 = Gflops (makale)
DiT-S/8          33.14       33      0.36    0.36
DiT-S/4          32.92       33      1.41    1.41
DiT-S/2          32.87       33      6.06    6.06
DiT-B/8         130.87      131      1.42    1.42
DiT-B/4         130.43      130      5.57    5.56
DiT-B/2         130.32      130     23.01   23.01
DiT-L/8         458.58      459      5.01    5.01
DiT-L/4         457.99      458     19.70   19.70
DiT-L/2         457.84      458     80.70   80.71
DiT-XL/8        675.66      676      7.39    7.39
DiT-XL/4        675.00      675     29.04   29.05
DiT-XL/2        674.83      675    118.62  118.64
en büyük bağıl sapma: parametre 0.43 %, Gflops 0.56 %
FlopCounterMode DiT-S/2: 12.11 GFLOP (2 x MAC); MAC = 6.06; formül 6.06
FlopCounterMode DiT-B/4: 11.13 GFLOP (2 x MAC); MAC = 5.57; formül 5.57
XL/2 adaln     :   118.55 G; adaLN-Zero'ya göre  -0.06 %
XL/2 capraz    :   137.60 G; adaLN-Zero'ya göre +16.00 %
XL/2 baglam_ici:   119.35 G; adaLN-Zero'ya göre  +0.62 %
XL/2 blok türleri, makale Tablo 4 (400K adım): tür, parametre M (makale), Gflops (makale), FID-50K (makale)
  baglam_ici     449.2 (449);  119.35 (119.37); FID 35.24
  capraz         598.0 (598);  137.60 (137.62); FID 26.14
  adaln          600.5 (600);  118.55 (118.56); FID 25.21
  adaln_sifir    674.8 (675);  118.62 (118.64); FID 19.47
XL/2: modülasyon katmanları 223.1 M parametre = toplamın 33.1 %
XL (N = 28, d = 1152) için p taraması, I = 32:
  p = 8: T =   16;    7.39 Gflops
  p = 4: T =   64;   29.04 Gflops; önceki p'ye oran 3.93
  p = 2: T =  256;  118.62 Gflops; önceki p'ye oran 4.08
```

#### Çıktı 5: Gflops ile FID (makale verisi)

```
5. Gflops ile FID (makale Tablo 4, 400K adım, 12 model)
======================================================================
Pearson(log10 Gflops, FID) = -0.930; Spearman(Gflops, FID) = -0.916
log-log doğru: log10 FID = -0.365 log10 Gflops + 2.139 (eğim: Gflops 10 kat artınca FID x 0.43)
Aynı Gflops, farklı model: S/2 (6.06 G, 33 M param) FID 68.4; B/4 (5.56 G, 130 M param) FID 68.38
Aynı parametre, farklı yama: XL/8 106.41, XL/4 43.01, XL/2 19.47 (parametre 676 / 675 / 675 M)
U-Net karşılaştırması (makale §5.1): DiT-XL/2 118,6 Gflops; LDM-4 103,6; ADM-U 742; ADM 1120. Yönlendirmeli FID-50K: DiT-XL/2 2,27; önceki en iyi (LDM) 3,60.
```

#### Çıktı 6: Ders 6.4 gizillerinde dört koşullandırma yöntemi

```
6. Dört koşullandırma yöntemi (Ders 0018 gizilleri: 16 boyut = 1x4x4; p = 1, T = 16; d = 128, 4 blok, 1500 adım, batch 2048)
======================================================================
ölçek çarpanı c = 0.99200; sınıf düşürme 0.1; Euler 20 adım; N = 10000; FID: Ders 0001 sınıflandırıcı öznitelikleri
taban: gerçek z ~ q(z|x) örneği kod çözücüden: FID 18.192; sınıflandırıcı doğruluğu 0.9596 (gizil modeller için tavan)
yöntem        blok parametre  MFlops/örnek  eğitim kaybı   FID    sınıf tutarlılığı  süre
  [baglam_ici, tohum 0] kayıp 20.982, FID 21.14, tutarlılık 0.9298, 40 sn
  [baglam_ici, tohum 1] kayıp 20.869, FID 20.98, tutarlılık 0.9331, 41 sn
  [capraz, tohum 0] kayıp 20.947, FID 21.13, tutarlılık 0.9296, 57 sn
  [capraz, tohum 1] kayıp 20.850, FID 20.61, tutarlılık 0.9387, 57 sn
  [adaln, tohum 0] kayıp 20.911, FID 20.84, tutarlılık 0.9346, 39 sn
  [adaln, tohum 1] kayıp 20.853, FID 20.63, tutarlılık 0.9355, 39 sn
  [adaln_sifir, tohum 0] kayıp 20.913, FID 21.26, tutarlılık 0.9400, 41 sn
  [adaln_sifir, tohum 1] kayıp 20.865, FID 21.20, tutarlılık 0.9396, 41 sn
baglam_ici     844,545        29.082        20.926   21.06 ± 0.11   0.9314
capraz       1,109,761        30.581        20.899   20.87 ± 0.36   0.9341
adaln        1,139,457        26.386        20.882   20.73 ± 0.15   0.9350
adaln_sifir  1,271,553        26.649        20.889   21.23 ± 0.04   0.9398
adaLN-Zero, eğitim sonrası ortalama |kapı| (blok: dikkat kapısı, MLP kapısı); başlangıçta hepsi 0:
  blok 0: 0.0820, 0.0879
  blok 1: 0.0942, 0.0972
  blok 2: 0.1093, 0.1127
  blok 3: 0.1111, 0.1167
```

#### Çıktı 7: model boyutu ve yama boyutu taraması

```
7. Model boyutu x yama boyutu taraması (adaLN-Zero, 4 blok, 1500 adım, tohum 0; d = 128, p = 1 satırı bölüm 6'dan)
======================================================================
d     p   T  parametre   MFlops/örnek   kayıp    FID    tutarlılık
 64   4   1    330,512        0.652    20.793   20.47   0.9442
 64   2   4    328,964        1.847    20.926   22.35   0.9388
 64   1  16    328,577        6.812    21.103   23.93   0.9168
128   4   1  1,275,408        2.533    20.575   18.60   0.9545
128   2   4  1,272,324        7.283    20.702   19.38   0.9536
128   1  16  1,271,553       26.649    20.913   21.26   0.9400
Pearson(log10 MFlops, FID) = 0.166 (6 model); MFlops = 2 x MAC (FLOP sayımı)
```

#### Çıktı 8: sınav ve alıştırma sayıları

```
8. Sınav ve alıştırma sayıları
======================================================================
S1: I = 64, C = 4, p = 4: T = 256; token boyu 64
S2: DiT-B/2 I = 32: T = 256; p = 4: 64; oran 4.0
S3: adaLN-Zero d = 6: Linear(d, 6d) ağırlık 216, yanlılık 36, toplam 252; adaLN (4d): 168
S4: x = 3,0; alfa = 0,25; F(h) = -4,0 -> x + alfa F = 2.0
S5: p = 8 için XL: 7.39 G; p = 2 ile oran 16.05
A1: 512x512 görüntü -> 64x64x4 gizil; p = 2: T = 1024; dikkat matrisi T^2 = 1,048,576; p = 4: T = 256, T^2 = 65,536
    DiT-XL/2 maliyeti I = 64: 524.5 Gflops (I = 32: 118.6); oran 4.42
A2: DiT-S: adaLN-Zero ile adaLN modülasyon parametre farkı = 12 x (2 d^2 + 2 d) = 3,548,160
A2: DiT-XL: adaLN-Zero ile adaLN modülasyon parametre farkı = 28 x (2 d^2 + 2 d) = 74,382,336
A3: DiT-S/2 6.06 G ve DiT-B/4 5.57 G (makale 6,06 ve 5,56)
```

![Dört koşullandırma yönteminin FID ve sınıf tutarlılığı](gorsel/k2-sek-03.png)

*Şekil 3. Dört koşullandırma yöntemi, aynı bütçe (1500 adım, iki tohum). Sol: FID (düşük iyi); çubuk ortalama, çizgi iki tohumun std'si. Sağ: sınıflandırıcının istenen sınıfı bulma oranı. FID farkları 0,5 içinde; sınıf tutarlılığında adaLN-Zero en yüksek.*

![Sol makale Tablo 4 Gflops ve FID, sağ Ders 18 gizillerinde MFlops ve FID](gorsel/k2-sek-04.png)

*Şekil 4. Sol: makale Tablo 4, 12 DiT modeli, log-log; *r* = −0,930, eğim −0,365. Sağ: bu dersin küçük deneyi (*d* = 64, 128; *p* = 4, 2, 1). Eğilim makalenin tersi: hesap artınca FID bozuluyor. Neden: yorum bölümünde.*

#### Yorum

- **Makale tablosu yeniden üretildi.** Parametre sayısı 12 modelde makaleden en çok %0,43, Gflops en çok %0,56 sapar. XL/2'nin üç koşullandırma varyantı da tutar: bağlam içi 449,2 M ve 119,35 G (makale 449 ve 119,37); çapraz dikkat 598,0 M ve 137,60 G (598, 137,62); adaLN 600,5 M ve 118,55 G (600, 118,56). Yani mimariyi makaleye uygun kurdum. Kalan sapma küçük terimlerden gelir (olası neden: LayerNorm ve etkinleştirme sayımı; ayrı ölçmedim).
- **Gflops = MAC.** `FlopCounterMode` DiT-S/2 için 12,11 GFLOP verir, yarısı 6,06 = makalenin Gflops'u. DiT-B/4: 11,13/2 = 5,57.
- **Başlangıçta kimlik.** adaLN-Zero bloğu *x*'i bit bit aynen döndürür (fark 0); adaLN, bağlam içi ve çapraz dikkat bloklarının farkı 1,449; 0,8995; 1,226. Tek blokta ilk geri geçişte yalnız kapı satırları gradyan alır (52,48; 50,59); diğer her şey 0. Tam model çıktısı 0 (son katman sıfır).
- **Dört yöntem: fark yok, sıralama kesin değil.** FID: bağlam içi 21,06 ± 0,11, çapraz dikkat 20,87 ± 0,36, adaLN 20,73 ± 0,15, adaLN-Zero 21,23 ± 0,04 (iki tohum; ± std, ddof = 1). Taban (gerçek gizil, kod çözücüden): 18,192. Eğitim kaybı dört yöntemde 20,88-20,93. Makaledeki fark (FID 35,24 → 19,47, XL/2, 400K adım) burada yok: bu çalıştırmada adaLN-Zero FID'de en iyi değil. Sınıf tutarlılığında fark küçük ama iki tohumda da aynı yönde: adaLN-Zero 0,9398 (tohumlar 0,9400 ve 0,9396), bağlam içi 0,9314, çapraz 0,9341, adaLN 0,9350; tavan (gerçek gizil) 0,9596.
- **Makale sonucunu neden yeniden üretemedik?** (1) Ölçek: *d* = 128, 4 blok, 1500 adım; makale XL/2, 400K adım. (2) Gizil görüntü değil: Ders 6.1'in VAE'sinin 16 ekseni sıralı bir ızgara değil; 1×4×4'e katlamak keyfî. Token komşuluğunun anlamı yok. (3) Hedef tavana yakın: tavan 18,19, modeller 20,6-21,3; ayırt edilecek boşluk dar. (4) Koşul zayıf: 10 sınıf. Bu bir çürütme değil, ölçeğin dışında kalan bir ölçüm; hangisinin baskın olduğunu ayrı denemedim.
- **Kapılar öğrenildi.** adaLN-Zero'da ortalama |*α*| başta 0; 1500 adım sonra dikkat ve MLP kapıları blok 0'da 0,0820; 0,0879, blok 3'te 0,1111; 0,1167. Derindeki bloklar biraz daha büyük kapı alır (tohum 1 modelinde ölçüldü).
- **Gflops-FID taraması makalenin tersi.** *d* = 128, *p* = 4, 2, 1: MFlops 2,533; 7,283; 26,649, FID 18,60; 19,38; 21,26. *d* = 64: MFlops 0,652; 1,847; 6,812, FID 20,47; 22,35; 23,93. Genişlik 64 → 128 FID'i düşürür (*p* = 4: 20,47 → 18,60); yama küçültmek bozar. Altı noktada Pearson +0,166: iki değişkeni karıştırdığı için anlamsız (aynı *d* içinde eğim pozitif, *d* boyunca negatif). Neden: *p* = 4 tek token verir (*T* = 1), model bir MLP gibi bütün gizili görür; *p* = 1 16 tokenda ve her token tek sayıdır, dikkat gereken yerel yapı yok. Makaledeki kazanç, yamaları uzamsal komşuluk taşıyan gerçek gizillerde.
- **Sınır.** Tek veri kümesi (MNIST), FID Ders 6.1'in MNIST sınıflandırıcısı öznitelikleriyle, 10 000 örnek; Inception FID'iyle kıyaslanamaz. Koşullandırma deneyi iki tohum, tarama bir tohum. Yönlendirme yok. Kayıp, DiT makalesinin *ε*+öğrenilen varyans hedefi değil, Ders 6.4'ün CFM hedefi.

### Sık yapılan hatalar

**Hata 1: Kapısız adaLN'e "Zero" demek.** Belirti: blok ilk adımda *x*'i bozar, derin ağ kararsız başlar. Ölçülen: adaLN bloğunda maks |blok(*x*) − *x*| = 1,449; adaLN-Zero'da 0. Makale Tablo 4 (XL/2, 400K adım): adaLN FID 25,21, adaLN-Zero 19,47. Çare: yalnız *α*₁, *α*₂ satırlarını (ağırlık ve yanlılık) sıfırla, ardından max |blok(*x*) − *x*| = 0 testini yaz.

**Hata 2: İlk adımda sıfır gradyanı "ölü ağ" sanmak.** Belirti: ilk geri geçişte qkv ve MLP ağırlığının gradyan normu 0,0000. Neden: *α* = 0 ve ∂ℒ/∂θ*F* = α⊙(·). Ölçülen: kapı satırlarında 52,48 ve 50,59, kaydır ve ölçek satırlarında 0,0000. Çare: birkaç adım sonra bak (tam modelde ilk adımda yalnız son katman gradyan alır, kapılar ikinci adımda başlar); 1500 adım sonra ortalama kapı 0,08-0,12. Eğitim kaybı düşüyorsa ağ yaşıyordur.

**Hata 3: Yama küçültmeyi parametre artışı sanmak.** Belirti: *p* yarıya inince bellek ve süre patlar, parametre aynı. Ölçülen: XL, *p* = 4 → 2: parametre 675,00 → 674,83 M (azalır), Gflops 29,04 → 118,62 (×4,08). Çare: *T* = (*I*/*p*)², 12*Td*² ve 2*T*²*d* terimlerini yaz. *I* büyüdüğünde de aynı: *I* = 64 için XL/2 524,5 G.

**Hata 4: Gflops'u FLOP sanmak.** Belirti: kendi sayımın makalenin iki katı. Ölçülen: `FlopCounterMode` DiT-S/2 için 12,11 GFLOP, MAC 6,06 (makale 6,06). Çare: MAC mı FLOP mu yaz; modelleri aynı birimle kıyasla.

**Hata 5: Yamalama ve geri katlama sırasını farklı kurmak.** Belirti: örnekler karışık, yamalar kaymış çıkar; kayıp yine de düşer, çünkü ağ karışık düzeni de öğrenir (ölçmedim). Çare: iki yönlü test yaz: gidiş-dönüş maks fark 0 ve einops `rearrange` ile eşitlik (çıktı 2). Bağlam içi türünde koşul tokenlarını son katmandan önce çıkarmayı unutma: `x[:, :T]`.

**Hata 6: Küçük deneyle makale sonucunu çürütmek ya da doğrulamak.** Belirti: "adaLN-Zero burada en iyi değil, makale yanlış" ya da "yine en iyi, kanıtlandı". Ölçülen: dört yöntemde FID 20,73-21,23, fark std'nin birkaç katı ama iki tohumda; yama taraması makalenin tersi (Şekil 4 sağ). Çare: sonucu ölçeği ve veriyle birlikte yaz; ölçek, token yapısı ve adım sayısı makaleyle uyuşmuyorsa yorum "bu ayarda" ile sınırlı kalır.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Gizil 64×64×4 ve yama *p* = 4. Token sayısı ve token boyu kaçtır?

a) 1024 token, boyu 16

b) 256 token, boyu 16

c) 256 token, boyu 64

d) 4096 token, boyu 4

**Soru 2.** *d* = 6. adaLN-Zero modülasyon katmanı Linear(*d*, 6*d*) kaç parametredir (yanlılık dahil)?

a) 252

b) 216

c) 168

d) 36

**Soru 3.** adaLN-Zero artık kolunda *x* = 3,0, *α* = 0,25, alt katman çıktısı *F*(*h*) = −4,0. *x* + *αF*(*h*) kaçtır?

a) 3,0

b) −1,0

c) −4,0

d) 2,0

**Soru 4.** DiT-XL'de (*I* = 32) *p* = 4'ten *p* = 2'ye inilince ne olur?

a) Parametre 4 kat, Gflops 4 kat

b) Gflops yaklaşık 4,08 kat, parametre yaklaşık aynı

c) Gflops 16 kat, parametre aynı

d) Gflops yarıya iner, parametre iki katına çıkar

**Soru 5.** Makale Tablo 4: DiT-S/2 (6,06 G, 33 M parametre) FID 68,40; DiT-B/4 (5,56 G, 130 M) FID 68,38. Bundan çıkan sonuç hangisidir?

a) Parametre sayısı FID'i belirler.

b) Yama boyu FID'i etkilemez.

c) Benzer Gflops benzer FID verir; belirleyici olan ileri geçişin hesabıdır.

d) Daha büyük model her koşulda daha iyidir.

### Kendin yap

1. **512×512 görüntü.** *f* = 8 ile gizil 64×64×4 (Konu 1). DiT-XL/2 (*p* = 2) için *T* ve *T*² kaçtır? *p* = 4 için? Bir ileri geçişin Gflops'u *I* = 32'ye göre kaç kat artar? Makale Tablo 4'ün 512×512 satırıyla karşılaştır. **Cevap:**  *p* = 2: *T* = (64/2)² = 1024, *T*² = 1 048 576. *p* = 4: *T* = 256, *T*² = 65 536. Formülüm: *I* = 64 için 524,5 G; *I* = 32 için 118,6 G; oran 4,42 (*T* 4 kat, dikkat terimi 16 kat; çıktı 8, A1). Makale Tablo 4: 524,60 G. Yani 512×512 modeli, 256×256 modelinden yaklaşık 4,4 kat pahalı; bu yüzden XL/2 yerine *p* = 4 seçmek hesabı kabaca 4 kat düşürür.
2. **Modülasyon maliyeti.** adaLN-Zero ile adaLN arasındaki parametre farkını DiT-S (*d* = 384, *N* = 12) ve DiT-XL (*d* = 1152, *N* = 28) için hesapla. Makale Tablo 4'teki XL/2 satırlarıyla karşılaştır. **Cevap:**  Fark *N*(2*d*² + 2*d*) (yanlılık dahil): S için 12·(2·147 456 + 768) = 3 548 160; XL için 74 382 336 (çıktı 8, A2). Tablo 4: adaLN 600 M, adaLN-Zero 675 M; fark ≈ 75 M. adaLN-Zero'nun fazlası iki kapı vektörüdür: 2*d* ek çıkış, yani 2*d*² + 2*d* parametre/blok. Ek parametre, ek Gflops değildir: modülasyon örnek başına bir kez çalışır (6*d*²), tokena göre değil.
3. **Hesap ya da parametre?** S/2 ve B/4'ün Gflops'unu formülle hesapla. Makale FID'lerini (68,40 ve 68,38) birlikte yorumla. Parametre sayıları 33 M ve 130 M. **Cevap:**  S/2: 6,06 G; B/4: 5,57 G (makale 6,06 ve 5,56; çıktı 8, A3). Gflops %8 farklı, FID 0,02 farklı; parametre ∼ 4 kat farklı. Sonuç: bu model ailesinde FID'i ileri geçişin hesabı belirler; hesabı artırmanın iki yolu var: derinlik-genişlik (B/4) ya da token sayısı (S/2). İkisi aynı yere varır. Sınır: tek eğitim süresi (400K adım) ve tek veri (ImageNet 256×256).

## Konu 3: MMDiT: SD3 ve FLUX.1

### Önce hatırla

Ön koşul: Ders 6.4 ve Konu 2. Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 ([Ders 6.4](0017-rectified-flow-ve-reflow.html)): Rectified flow'da yol, hız hedefi ve zaman örneklemesi nedir? Ders 6.4'te gürültü hangi uçtaydı?

**Soru 2.** Soru 2 ([Konu 2](0020-dit-yama-tokenlari-kosullandirma.html)): DiT bloğu koşulu nasıl alır? adaLN-Zero'da kaç vektör çıkar, başlangıçta ne olur? Koşulun bir dizi token olduğu yöntem (bağlam içi, çapraz dikkat) neye benzer?

**Soru 3 (Konu 1).** SD VAE'nin uzamsal sıkıştırması ve kanal sayısı nedir? Ölçek çarpanı ne işe yarar?

### Neden gerekli

Konu 2'de DiT, koşulu tek bir vektörle (sınıf ve zaman gömmesi) aldı. Metinden görüntü üretmek için koşul bir *dizidir*: 77 token, her biri binlerce boyutlu. Esser ve ark. (2024, SD3) iki şeyi birlikte çözer: hangi akış ve hangi zaman dağılımı, hangi mimari.

- **Zaman dağılımı eğitimi değiştirir.** Makale 61 formülasyonu iki veri kümesinde karşılaştırır. Genel sıralamada (Tablo 1) logit-normal(0; 1) ile rectified flow ortalama sırası 1,54; düzgün zamanlı rectified flow 5,67. Aynı *ε*-ağırlığını kayıp ağırlığına çevirdiğin için, zamanı nasıl örneklediğin kaybın şekli demektir.
- **Mimari metni ve görüntüyü iki yönlü konuşturur.** Makale Şekil 4: DiT, CrossDiT, UViT ve MMDiT karşılaştırmasında MMDiT doğrulama kaybı, CLIP puanı ve FID'de önde. Ağırlıkları iki akışa ayırmak, bağlam içi tokenların tek ağırlıkla işlenmesinden iyidir.
- **Ölçekleme okunur.** Doğrulama kaybı model boyutu ve adımla düzgün düşer ve GenEval, insan tercihi ile güçlü ilişkilidir (makale §5.3.3, Şekil 8). En büyük model (*d* = 38, 8 milyar) GenEval genel puanında 0,68 (512²); DPO sonrası 0,71 (Tablo 5).
- **Çözünürlük zaman dağılımını kaydırır.** Aynı gürültü düzeyi büyük görüntüde daha az bozucu: 1024² için zaman kaydırma (*s* = 3) eğitimde de örneklemede de kullanılır (§5.3.2). FLUX.1 bunu görüntü token sayısına bağlı dinamik kaydırmaya çevirir.

Bu ders SD3'ü makaleden, FLUX.1'i diffusers kaynak kodundan işler. FLUX.1 için teknik rapor yoktur; dersteki her FLUX ifadesi bu makinedeki diffusers 0.43 sınıflarından doğrulanır. Model kartı bu makinede okunmadı.

### Sezgi

DiT bağlam içi yöntemde metin tokenlarını görüntü tokenlarıyla *aynı ağırlıklarla* işlerdi. Ama bir metin tokenı ile bir yama tokenı farklı şeylerdir: farklı dağılım, farklı ölçek. MMDiT şunu der: **ağırlıkları ayır, dikkati paylaş**. Her modalite kendi LayerNorm, modülasyon, *Q*, *K*, *V*, çıkış ve MLP ağırlıklarını kullanır. Dikkat anında iki dizi uç uca eklenir; softmax tek bir dizi üzerinden yapılır. Metin, görüntüye ve görüntü, metne bakar; sonra her biri kendi ağırlığına döner.

![MMDiT bloğu: iki akış, ayrı ağırlık, ortada ortak dikkat](gorsel/k3-sek-01.png)

*Şekil 1. MMDiT bloğu (makale Şekil 2b). Mavi: metin akışı; yeşil: görüntü akışı; turuncu: ortak dikkat. Ağırlıklar bağlansaydı bu blok Konu 2'nin DiT bloğunun birleşik dizideki hâli olurdu (matematik, madde 4).*

İkinci sezgi zamanla ilgili. Büyük bir görüntüde her yama gürültüyü komşusundan "bilir"; aynı *t* düzeyinde daha çok piksel, orijinal sinyal hakkında daha çok bilgi taşır. Yani yüksek çözünürlükte sinyali yok etmek için daha çok gürültü gerekir. Çare: zaman ızgarasını gürültü tarafına kaydır. Şekil 2 dört adımlı bir takvim için bunu gösterir.

![Dört adımlı zaman takvimi: s=1 düzgün; s=3 gürültü tarafına kayık](gorsel/k3-sek-02.png)

*Şekil 2. Dört adımlı Euler takvimi (kod çıktısı: bölüm 1, a2). *s* = 3 ile beş noktadan dördü *t* ≥ 0,5 bölgesine düşer; ızgara {1; 0,9; 0,75; 0,5; 0} olur.*

### Matematik: adım adım

**Gösterim.** *x*₀: temiz gizil (veri); ε ∼ 𝒩(0, *I*): gürültü; *z*ₜ: ara durum. *a*ₜ, *b*ₜ: ileri süreç katsayıları, *z*ₜ = *a*ₜ*x*₀ + *b*ₜ*ε*. *λ*ₜ = log(*a*ₜ²/*b*ₜ²): log-SNR. `v_Θ`: ağın hız çıktısı. *h*, *w*: gizil boyutları; *d*: gizli boyut; *d*ₕ: kafa boyu; *L*: metin token sayısı; *T*: görüntü token sayısı. *π*(*t*): eğitimde zaman yoğunluğu; *s* ya da *α*: kaydırma çarpanı. Denklem numaraları SD3 makalesine (Esser ve ark. 2024, 2403.03206) aittir.

**Zaman kuralı (bu ders).** SD3 (13): *t* = 0 veri, *t* = 1 gürültü. Diğer kaynaklarla eşleme:

![Tablo](gorsel/k3-tab-01.png)

#### 1. İleri süreç ve koşullu hız (makale §2, (2)-(10))

**Tanım.** (2): *z*ₜ = *a*ₜ*x*₀ + *b*ₜ*ε*, *a*₀ = 1, *b*₀ = 0, *a*₁ = 0, *b*₁ = 1. *ψ*ₜ(*x*₀|*ε*) = *a*ₜ*x*₀ + *b*ₜ*ε* (4). Koşullu hız (5): *u*ₜ(*z*|*ε*): = *ψ*ₜ′(*ψ*ₜ⁻¹(*z*|*ε*)| *ε*). Ağ, ODE'nin hızını öğrenir: `dy_t = v_Θ (y_t, t) dt` (1).

**Adım 1.** *ψ*ₜ′(*x*₀|*ε*) = *a*ₜ′*x*₀ + *b*ₜ′*ε* ve *ψ*ₜ⁻¹(*z*|*ε*) = (*z* − *b*ₜ*ε*)/*a*ₜ. (5)'e koy:

![Formül: u_t(z|\epsilon)=a_t'\,\frac{z-b_t\epsilon}{a_t}+b_t'\epsilon=\frac{a_t'}{a_t}z-\epsilon b_t\Big(\frac{a_t'}{a_t}-\frac{b_t'}{b_t}\Big)\quad(9)](gorsel/k3-form-01.png)

**Adım 2.** *λ*ₜ = log *a*ₜ² − log *b*ₜ² olduğundan *λ*ₜ′ = 2(*a*ₜ′/*a*ₜ − (*b*ₜ′/*b*ₜ)). Böylece (9)'daki parantez *λ*ₜ′/2 olur:

![Formül: u_t(z_t|\epsilon)=\frac{a_t'}{a_t}z_t-\frac{b_t}{2}\lambda_t'\,\epsilon\quad(10)](gorsel/k3-form-02.png)

**Adım 3 (rectified flow, (13)).** *a*ₜ = 1 − *t*, *b*ₜ = *t*, *a*ₜ′ = −1, *b*ₜ′ = 1. Bu durumda *λ*ₜ = 2 log((1 − *t*)/*t*) ve *λ*ₜ′ = 2((−1)/(1 − *t*) − (1/*t*)) = −2/(*t*(1 − *t*)). (10)'a yaz:

![Formül: u_t=-\frac{z_t}{1-t}+\frac{t}{2}\cdot\frac{2}{t(1-t)}\epsilon=\frac{\epsilon-z_t}{1-t}=\frac{\epsilon-(1-t)x_0-t\epsilon}{1-t}=\epsilon-x_0.](gorsel/k3-form-03.png)

Hedef hız sabittir: *ε* − *x*₀. Kod bölüm 2 (d): *u* ile *ε* − *x*₀ üç *t* değerinde de eşit.

#### 2. Kaybı *ε*-ağırlığına çevirmek (makale (11), (12))

**Adım 1.** `ε_Θ` şöyle tanımlanır: `ε_Θ: = ((−2)/λ_t′b_t)(v_Θ − (a_t′/a_t)z)`. Bu, `v_Θ − (a_t′/a_t)z = −(λ_t′b_t/2)ε_Θ` demektir.

**Adım 2.** (10)'dan *u*ₜ − (*a*ₜ′/*a*ₜ)*z* = −(*b*ₜ/2)*λ*ₜ′*ε*. İki satırı çıkar:

![Formül: v_\Theta-u_t=-\frac{\lambda_t'b_t}{2}(\epsilon_\Theta-\epsilon)\ \Rightarrow\ \mathcal L_{CFM}=\mathbb E\Big[\Big(\!-\frac{b_t}{2}\lambda_t'\Big)^2\|\epsilon_\Theta-\epsilon\|^2\Big]\quad(11)\to(12)](gorsel/k3-form-04.png)

**Adım 3.** Rectified flow'da katsayı: (*t*/2·(2/(*t*(1 − *t*))))² = 1/((1 − *t*)²). Makale genel biçimi ℒ*w* = −1/2𝔼[*w**t*λ*t*′‖εΘ − ε‖2] yazar; CFM için *w*ₜ = −(1/2)*λ*ₜ′*b*ₜ². Rectified flow'a uygularsak `w_t^RF = (1/(t(1 − t)))t^2 = t/(1 − t)`. Kod bölüm 2 (d): *t* = 0,2; 0,5; 0,8 için katsayı 1,5625; 4; 25 ve sol-sağ eşit.

Yorum: *t* → 1 (saf gürültü) yönünde 1/(1 − *t*)² büyür: aynı *ε* hatası hız kaybında çok daha pahalıdır. Bu yüzden zamanı nasıl dağıttığın, kaybı hangi ağırlıkla topladığın demektir (madde 3).

#### 3. Zaman örneklemesi kayıp ağırlığıdır (makale §3.1, (18)-(22))

**Adım 1.** Düzgün *t* ile eğitilen kayıp 𝔼*t* ∼ *U*[ℓ(*t*)]; *π* ile eğitilen kayıp ∫π(*t*)ℓ(*t*)*dt* = 𝔼*t* ∼ *U*[π(*t*)ℓ(*t*)]. Hız kaybı `ℓ_v = (1/((1 − t)^2))ℓ_ε` olduğundan *π* ile düzgün *t*, *ε*-kaybında *π*(*t*)/(1 − *t*)² katsayısıdır.

**Adım 2.** ℒ*w* biçiminde *w*/(*t*(1 − *t*)) katsayıya karşılık gelir. Eşitle: *w*/(*t*(1 − *t*)) = *π*/(1 − *t*)² ⇒

![Formül: w_t^{\pi}=\frac{t}{1-t}\,\pi(t)\quad(18)](gorsel/k3-form-05.png)

Düzgün *π* = 1 için *w* = *t*/(1 − *t*): *t* = 0,9 ve 0,1'de 9 ve 0,111; oran 81. Orta zamanlar zordur: *t* = 0'da en iyi tahmin *p*₁'in ortalaması, *t* = 1'de *p*₀'ın ortalaması; ortada sinyal ve gürültü karışıktır (makale §3.1). Çare: orta zamanları daha sık örnekle.

**Logit-normal (19).** *u* ∼ 𝒩(*m*, *s*2) çek, *t* = *σ*(*u*) = 1/(1 + *e*⁻ᵘ). Değişken dönüşümü: *u* = logit *t* = log(*t*/(1 − *t*)), *du*/*dt* = 1/(*t*(1 − *t*)). Yoğunluk:

![Formül: \pi_{ln}(t;m,s)=\frac{1}{s\sqrt{2\pi}}\cdot\frac{1}{t(1-t)}\exp\Big(-\frac{(\mathrm{logit}\,t-m)^2}{2s^2}\Big)\quad(19)](gorsel/k3-form-06.png)

*m* merkezi (negatif: veri tarafı, pozitif: gürültü tarafı), *s* genişliği ayarlar. Uçlarda *π* → 0: exp(−logit²/2*s*²), 1/(*t*(1 − *t*))'den hızlı söner.

**Mod örnekleme (20).** `f_(mode) (u; s) = 1 − u − s(cos^2 ((π/2)u) − 1 + u)`; −1 ≤ *s* ≤ 2/(*π* − 2) için monoton azalan (*f*(0) = 1, *f*(1) = 0). *u* ∼ *U* ise `t = f_(mode) (u)` yoğunluğu `π_(mode) (t) = |df_(mode)^(−1)/dt| = 1/|f_(mode)′(u)|`. Uçlarda yoğunluk pozitif kalır; *s* = 0 düzgün zamandır; *s* > 0 ortayı, `s< 0` uçları seçer. `f_(mode)′(u) = −1 − s(1 − (π/2) sin πu)`.

**CosMap (21), (22).** Kosinüs takviminin log-SNR'ını eşle: 2 log((cos(*πu*/2))/(sin(*πu*/2))) = 2 log((1 − *f*)/*f*). Buradan (1 − *f*)/*f* = cot π*u*/2 ⇒ *f* = 1/(1 + cot(π*u*/2)) = 1 − 1/(tan(π*u*/2) + 1) (21). Ters fonksiyon *u* = (2/*π*) arctan(*t*/(1 − *t*)); türev 2/*π*·1/((1 − *t*)² + *t*²):

![Formül: \pi_{CosMap}(t)=\frac{2}{\pi-2\pi t+2\pi t^2}\quad(22)](gorsel/k3-form-07.png)

**Makalenin sonucu.** Tablo 1 (genel sıra): rf/lognorm(0;1) 1,54, lognorm(1;0,6) 2,08, lognorm(0,5;0,6) 2,71, rf/mode(1,29) 2,75, eps/linear 2,88, rf/cosmap 4,13, düzgün rf 5,67. Tablo 2: CC12M, 25 adım, FID: rf 94,90; lognorm(0;1) 89,91; lognorm(1;0,6) 147,69 (ağırlığı çok gürültü tarafına çekmek zarar verir). Tablo 1'de lognorm(0;1) 5 adımda en iyi sıradadır (ortalama sıra 1,25); 50 adımda 1,50 ile ikincidir (lognorm(0,5;0,6) 1,00). lognorm(1;0,6) genel sırada ikinci (2,08) ama 5 adımda 3,50 ve Tablo 2'de FID'i en kötü: sıra ve FID ayrışabilir.

#### 4. MMDiT bloğu (makale §4, Şekil 2)

**Girdi dizileri.** Görüntü: gizil *x* ∈ ℝ*h*×*w*×*c*, 2×2 yamalar, *T* = *h*/2·*w*/2 token, konum kodlaması eklenir. Metin: *c**ctxt* ∈ ℝ*L*×4096 (bölüm 5), *d* boyuta doğrusal taşınır. Koşul vektörü: `c = MLP(zaman sinüs gömmesi) + MLP(c_vec)`, *c**vec* ∈ ℝ2048.

**Akış başına ağırlık.** *m* ∈ {*x*, *c*} akışı için: Linear(*d*, 6*d*) modülasyonu (*α*ₘ, *β*ₘ, *γ*ₘ, *δ*ₘ, *ε*ₘ, *ζ*ₘ); `W_Q^m, W_K^m, W_V^m, W_O^m`; MLP. Makale gösterimi *α*⊙·+*β*; bu derste kod, Konu 2'ye uyumlu olarak (1 + ölçek) kullanır; ilkleme farkı vardır, işlev sınıfı aynıdır.

**Adım 1 (projeksiyon).** *h*ₘ = LN(girdiₘ)⊙(1 + ölçekₘ) + kaydırₘ; `Q_m = h_m W_Q^m`, `K_m = h_m W_K^m`, `V_m = h_m W_V^m` (kafalara bölünür).

**Adım 2 (ortak dikkat).** Dizi ekseninde birleştir: *Q* = [*Q**c*; *Q**x*] ∈ ℝ(*L* + *T*)×*d*, aynı biçimde *K* ve *V*. Tek softmax:

![Formül: A=\mathrm{softmax}\!\Big(\frac{QK^\top}{\sqrt{d_h}}\Big)=\mathrm{softmax}\!\Big(\frac{1}{\sqrt{d_h}}\begin{bmatrix}Q_cK_c^\top&Q_cK_x^\top\\Q_xK_c^\top&Q_xK_x^\top\end{bmatrix}\Big),\qquad \begin{bmatrix}O_c\\O_x\end{bmatrix}=A\begin{bmatrix}V_c\\V_x\end{bmatrix}](gorsel/k3-form-08.png)

Satır başına softmax *bütün* *L* + *T* anahtarı kapsar: dört parçanın payları birlikte 1'e toplanır. Metin sorgusu metne ve görüntüye, görüntü sorgusu da ikisine bakar.

**Adım 3 (ayır, kapıla).** `x ← x + γ_x⊙(O_x W_O^x)`, `c ← c + γ_c⊙(O_c W_O^c)`; sonra her akış kendi (*δ*, *ε*) ile ayarlanmış LN'den, kendi MLP'sinden geçip *ζ* ile kapılanır. Kapı satırları Konu 2'deki gibi sıfır başlatılırsa blok başta kimliktir.

**Özel durumlar.** (a) İki akışın ağırlıkları bağlanırsa blok, birleşik dizide tek DiT bloğudur; makale §5.2.3: "DiT (birleştirmeli) tek ağırlık kümeli MM-DiT'in özel hâlidir". Kod bölüm 3 (a): fark 4,4·10⁻¹⁶; ayrı ağırlıkla 6,88. (b) CrossDiT: metin yalnız *K*, *V*; metin akışı güncellenmez. (c) Üç ağırlık kümesi (CLIP ve T5 ayrı): küçük kazanç, çok parametre ve bellek; makale iki kümeyi seçti.

**Maliyet.** Parametre: akış başına modülasyon 6*d*² + 6*d*, qkv 3*d*² + 3*d*, çıkış *d*² + *d*, MLP 8*d*² + 5*d* ve iki RMSNorm 2*d*ₕ: 18*d*² + 15*d* + 2*d*ₕ. Blok = 2×. Hesap: her token yalnız kendi akışının ağırlığıyla çarpılır; doğrusal kısım 12*d*²/token (qkv, çıkış, MLP; modülasyon örnek başına bir kez) DiT ile aynıdır. Fazla yük *L* ek token ve dikkatin 2(*L* + *T*)²*d* terimidir. SD3 *d* = 24, 1024²: *T* = 4096, *L* = 154, metin payı %3,62, blok hesabı yalnız görüntü DiT bloğunun 1,0496 katı; parametre 2 kat (bölüm 3, e).

**Boyutlandırma (§4).** Gizli boyut 64*d*, MLP 4·64*d*, kafa sayısı *d* (*d*ₕ = 64). *d* = 24 için 1536, *d* = 38 için 2432 gizli boyut.

#### 5. Üç metin kodlayıcısı, `c_vec` ve `c_(ctxt)` (makale Ek B.2, §4)

**Adım 1.** CLIP L/14 ve OpenCLIP bigG/14'ün *havuzlanmış* çıktıları (768 ve 1280) birleşir: *c**vec* ∈ ℝ2048. Zamanla birlikte modülasyon girdisidir (*c*).

**Adım 2.** İki CLIP'in sondan bir önceki gizli temsilleri kanal ekseninde birleşir: 77×2048. Kanal ekseninde sıfırla 4096'ya doldurulur.

**Adım 3.** T5-v1.1-XXL kodlayıcısının son gizli durumu: 77×4096. Dizi ekseninde birleştirme: *c**ctxt* ∈ ℝ154×4096.

**Dropout.** Eğitimde üç kodlayıcının çıktısı birbirinden bağımsız %46,4 olasılıkla sıfırlanır: üçünün birden sıfırlanma olasılığı 0,464³ = 0,0999: yaklaşık %10 adım koşulsuz (Ek B.3). Çıkarımda herhangi bir alt küme kullanılabilir. T5 olmadan (sıfır) çoğu istemde küçük kayıp; ayrıntılı sahne ve uzun yazı için belirgin düşüş (Şekil 9). T5-XXL'in 4,7 milyar parametresi bellek yükünü açıklar. CLIP'in yapısı Aşama 5 Ders 6.6'da, T5 kodlayıcısı Aşama 7 Ders 6.2'de.

#### 6. QK-normalizasyonu (makale §5.3.2, Şekil 5)

**Sorun.** Yüksek çözünürlükte karışık duyarlıkta eğitim kararsızlaşır; kayıp ıraksar. Tam duyarlık çözer ama yaklaşık 2× yavaşlatır. Neden: dikkat logiti *q*·*k*/√(*d*ₕ) kontrolsüz büyür, softmax tek tokena çöker (entropi çöküşü). Makale bunu son transformer bloklarında gözler.

**Çözüm.** *Q* ve *K*'ya iki akışta da, öğrenilen ölçekli RMSNorm: *q̂* = *q*/(√(ort(*q*²) + *ε*))⊙*w*. Sınır: *w* = 1 iken ‖*q̂*‖² = *d*ₕ (kafa boyunca ortalama kare = 1). Cauchy-Schwarz: |*q̂*·*k̂*| ≤ ‖*q̂*‖‖*k̂*‖ = *d*ₕ, yani logit ≤ *d*ₕ/√(*d*ₕ) = √(*d*ₕ). Aktivasyon ne kadar büyürse büyüsün logit sınırlıdır. *w* öğrenildiği için sınır `‖w‖_(∞)^2 √(d_h)` olur; ölçek yavaş büyür. Makale, bf16 karışık duyarlıkta AdamW *ε* = 10⁻¹⁵ ile birleşince verimli eğitimi bildirir; yöntemin evrensel olmadığını da yazar.

Kod bölüm 4: girdi ölçeği *g* = 1 → 100 iken QK-norm yokken maksimum logit 1,72 → 16 809,98, ortalama entropi 3,411 → 0,001; QK-norm ile 3,33 → 3,30, entropi ≈ 3,04; sınır √(16) = 4.

#### 7. Çözünürlüğe göre zaman kaydırma (makale §5.3.2, (23)-(25))

**Adım 1 (sabit görüntü).** Her pikseli *c* olan görüntü; *n* = *H*·*W* piksel. İleri süreç: *z*ₜ = (1 − *t*)*c***1** + *tε*. Her piksel *Y* = (1 − *t*)*c* + *tη*, η ∼ 𝒩(0, 1) örneğidir; 𝔼(*Y*) = (1 − *t*)*c*, *σ*(*Y*) = *t*.

**Adım 2.** *c*'nin tahmincisi `ĉ = (1/(1 − t)) Σ z_(t,i)/n` (ortalama). Standart hatası *σ*(*Y*)/(√*n*(1 − *t*)):

![Formül: \sigma(t,n)=\frac{t}{1-t}\cdot\frac{1}{\sqrt n}](gorsel/k3-form-09.png)

Kenar uzunluğu iki katına çıkarsa (*n* → 4*n*) belirsizlik yarıya düşer. Kod bölüm 2 (c): *n* = 64, 256, 1024, *t* = 0,5 için ölçülen 0,12565; 0,06223; 0,03128, formül 0,125; 0,0625; 0,03125.

**Adım 3 (eşitle).** *n* pikselde *t*ₙ ile aynı belirsizliği *m* pikselde veren *t*ₘ: *σ*(*t*ₙ, *n*) = *σ*(*t*ₘ, *m*). Oran *r* = *t*/(1 − *t*) (odds) ile: *r*ₘ = √(*m*/*n*) *r*ₙ. *α* = √(*m*/*n*) de ve *t* = *r*/(1 + *r*) ile:

![Formül: t_m=\frac{\alpha t_n}{1+(\alpha-1)t_n}\quad(23)](gorsel/k3-form-10.png)

Yani kaydırma, odds'u *α* ile çarpar. Ters: *t*ₙ = *t*ₘ/(*α* − (*α* − 1)*t*ₘ).

**Adım 4 (log-SNR).** *λ*ₜ = 2 log((1 − *t*)/*t*) = −2 log *r*. Odds *α* katına çıkınca *λ* azalır:

![Formül: \lambda_{t_m}=2\log\frac{1-t_n}{\alpha t_n}=\lambda_{t_n}-2\log\alpha=\lambda_{t_n}-\log\frac mn\quad(24),(25)](gorsel/k3-form-11.png)

**Sınırlar ve seçim.** Varsayım gerçekçi değil (sabit görüntü); bu yüzden makale *α*'yı insan tercihi çalışmasıyla seçti: *α* > 1,5 için güçlü tercih, daha büyük değerler arasında küçük fark. 1024² için *α* = 3,0 (256²'den √(16) = 4 değil) hem eğitimde hem örneklemede kullanılır.

**FLUX.1'de dinamik kaydırma (diffusers kaynak kodu).** `calculate_shift`: görüntü token sayısı 256'dan 4096'ya giderken *μ* doğrusal 0,5 → 1,15. Zamanlayıcının üstel kaydırması (*σ* = 1): `t′ = e^μ/(e^μ + (1/t − 1)) = e^μ t/(1 + (e^μ − 1)t)`, yani `s = e^μ`. 1024² için `s = e^(1,15) = 3,158` (SD3'ün 3,0'ına yakın). Sayısal eşleme: bölüm 2 (a), (b).

#### 8. Ölçekleme ve doğrulama kaybı (makale §5.3.3, Şekil 8)

Makale, 256²'de 500K adım ve 4096 batch ile *d* değişen modelleri eğitir; 2×2 yama. Doğrulama kaybı gürültüyü azaltmak için eşit aralıklı *t* düzeylerinde ayrı ayrı ölçülür ve *t* = 1 düzeyi dışında ortalaması alınır. Sonuç: kayıp, boyut ve adımla düzgün düşer; doygunluk yok; kayıp GenEval, T2I-CompBench ve insan tercihiyle yüksek ilişkili. Burada üstel yasa uydurmayacağız; kendi küçük modelimizde aynı protokolü (sekiz düzey) uygulayacağız.

#### 9. FLUX.1 (Black Forest Labs; diffusers 0.43 kaynak kodu)

Teknik rapor yok. Aşağıdaki her madde `FluxTransformer2DModel` ve `FluxPipeline` sınıflarından okunur ve bölüm 5'te sayılır.

- **Yama paketleme.** VAE gizili 16 kanal; 2×2 yama paketlenir: `in_channels` = 64 = 16·2·2, *p* = 1 (`patch_size` varsayılanı). 1024² görüntü: 4096 görüntü tokenı.
- **İki tür blok.** 19 çift akışlı blok (MMDiT'in ikizi: ayrı ağırlıklar, ortak dikkat; modül adları `norm1`, `norm1_context`, `ff`, `ff_context`) ve ardından 38 tek akışlı blok. Tek akışlı blokta metin ve görüntü tokenları birleşik dizide *aynı* ağırlıkla işlenir; dikkat ve MLP paralel çalışır (`proj_mlp` ve `attn` çıktısı `proj_out` ile birleşir).
- **Boyutlar.** Gizli boyut 3072 = 24·128. Metin: T5 (4096, `joint_attention_dim`) ve CLIP-L *havuzlanmış* 768 (`pooled_projection_dim`). SD3'ten fark: tek CLIP, tek T5.
- **Konum.** Döner konum gömmesi (RoPE), üç eksen (16, 56, 56): her token (0, *y*, *x*) kimliği taşır; 16 + 56 + 56 = 128 = *d*ₕ. Metin tokenlarının kimliği (0, 0, 0); metin uzunluğu en çok 512 (`max_sequence_length` varsayılanı).
- **Yönlendirme girişi.** `guidance_embeds=True` ise yönlendirme ölçeği, zaman gibi, bir gömme olarak girer (10,23 milyon ek parametre). Bu, yönlendirme damıtmasının ağ yüzüdür; damıtma Ders 6.6'da.
- **Parametre.** Sınıf varsayılanlarıyla toplam 11,901 milyar; çift akışlı 6,457, tek akışlı 5,380 milyar. Müfredattaki "12 milyar" ile uyumlu (model kartı bu makinede okunmadı; yalnız sınıf varsayılanları sayıldı).
- **Zaman.** Zamanlayıcının *σ* ∈ [0, 1] değeri ağa verilir; ağ onu içeride 1000 ile çarpıp gömer. *σ* = 1 gürültüdür: SD3 kuralıyla aynı. Dinamik kaydırma: madde 7.

[dev] sürümünün yönlendirme damıtması ve [schnell] sürümünün çekişmeli damıtması bu derste yalnız adlarıyla anılır; Ders 6.6'da işlenir.

#### 10. FLUX.1 Kontext (2025) ile düzenleme (diffusers `FluxKontextPipeline`)

Düzenlenecek görüntü VAE ile gizile kodlanır, paketlenir ve üretilen gizilin tokenlarının *sonuna* eklenir (`torch.cat([latents, image_latents], dim=1)`). Konum kimliğinin ilk sütunu bağlam tokenlarında 1, üretilenlerde 0 olur: RoPE iki görüntüyü ayırt eder. Ağ çıktısında yalnız ilk `latents.size(1)` token tutulur (bağlam tokenlarının çıktısı atılır). Ek ağırlık yok; maliyet dizi uzunluğundandır: *L* = 512, 1024² çıktı ve bağlam: 512 + 4096 + 4096 = 8704 token (yalnız üretim: 4608); dikkat puan sayısı (8704/4608)² = 3,568 kat. Bu kod yolu bu makinede çalıştırılmadı (ağırlık indirilmedi); yalnız yapı ve sayım doğrulandı.

### Elle örnek

Her ara sayı kodla doğrulanır (kod bölümü, çıktı 1-3 ve 8).

![Türetme kartı: ](gorsel/k3-tur-01.png)

*Türetme kartı:  (adımlar numaralı).*

### Kod

Dosya: `asama-6/kod/0021_mmdit_sd3_flux.py`. Konu 2'den `yamala`, `sincos_2d`, `modulate`, `SonKatman` ve `DiTBlok`; Ders 6.4'ten VAE ve FID düzeni (Ders 6.1 ve Ders 6.2 üzerinden) içe aktarılır; yeniden yazılmadı. Sekiz bölüm: (1) elle örnekler; (2) zaman kaydırma, örnekleyici ve ağırlık doğrulaması (diffusers zamanlayıcısıyla eşleme dahil); (3) MMDiT bloğu doğrulaması; (4) QK-normalizasyonu; (5) SD3 ve FLUX.1 boyutları (meta aygıtı: ağırlık indirmeden parametre sayımı); (6) Ders 6.4 gizillerinde, metin-koşullu küçük MMDiT eğitimi; (7) şekiller; (8) sınav ve alıştırma sayıları. GPU kullanır; kilit ve bellek kapısıyla çalıştırılır. Toplam süre ve tepe bellek çıktının sonundadır.

```
python araclar/gpu_calistir.py asama-5/.venv-gpu/Scripts/python.exe -X utf8 asama-6/kod/0021_mmdit_sd3_flux.py > asama-6/kod/cikti/0021_cikti.txt
```

#### Zaman kaydırma, yoğunluklar, örnekleyiciler

```
def kaydir(t, s):
    """SD3 (23): t' = s t / (1 + (s-1) t); s = sqrt(m/n)."""
    return s * t / (1.0 + (s - 1.0) * t)


def log_snr(t):
    """lambda_t = log(a^2/b^2) = 2 log((1-t)/t) (rectified flow: a = 1-t, b = t)."""
    return 2.0 * np.log((1.0 - t) / t)


def takvim(n, s):
    """Euler takvimi: t_0 = 1 (gürültü) -> t_n = 0 (veri); kaydırmadan sonra (n + 1 değer)."""
    t = np.linspace(1.0, 0.0, n + 1)
    return kaydir(t, s)


def pi_ln(t, m=0.0, s=1.0):
    """SD3 (19): logit-normal yoğunluğu."""
    lg = np.log(t / (1.0 - t))
    return np.exp(-(lg - m) ** 2 / (2 * s * s)) / (s * math.sqrt(2 * math.pi) * t * (1.0 - t))


def f_mode(u, s):
    """SD3 (20)."""
    return 1.0 - u - s * (np.cos(np.pi / 2 * u) ** 2 - 1.0 + u)


def f_mode_ters(t, s):
    """u = f_mode^{-1}(t), ikiye bölme (f azalan: f(0) = 1, f(1) = 0)."""
    t = np.atleast_1d(np.asarray(t, dtype=np.float64))
    lo, hi = np.zeros_like(t), np.ones_like(t)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        art = f_mode(mid, s) < t
        hi = np.where(art, mid, hi)
        lo = np.where(art, lo, mid)
    return 0.5 * (lo + hi)


def pi_mode(t, s):
    """SD3: pi_mode(t; s) = |d f_mode^{-1}(t) / dt| = 1 / |f_mode'(u)|, u = f_mode^{-1}(t)."""
    u = f_mode_ters(t, s)
    df = -1.0 - s * (1.0 - np.pi / 2 * np.sin(np.pi * u))
    return 1.0 / np.abs(df)


def pi_cosmap(t):
    """SD3 (22)."""
    return 2.0 / (math.pi - 2 * math.pi * t + 2 * math.pi * t * t)


def pi_agirlik(t, pi):
    """SD3 (18): w^pi_t = t/(1-t) pi(t)."""
    return t / (1.0 - t) * pi


def t_uniform(B, g):
    return torch.rand(B, device=CIHAZ, generator=g, dtype=torch.float64)


def t_lognorm(B, g, m=0.0, s=1.0):
    return torch.sigmoid(m + s * torch.randn(B, device=CIHAZ, generator=g, dtype=torch.float64))


def t_mode(B, g, s=1.29):
    u = torch.rand(B, device=CIHAZ, generator=g, dtype=torch.float64)
    return 1.0 - u - s * (torch.cos(math.pi / 2 * u) ** 2 - 1.0 + u)


def t_cosmap(B, g):
    u = torch.rand(B, device=CIHAZ, generator=g, dtype=torch.float64)
    return 1.0 - 1.0 / (torch.tan(math.pi / 2 * u) + 1.0)
```

#### MMDiT: RMSNorm, akış, blok, model

```
class RMSNorm(nn.Module):
    """RMSNorm (Zhang ve Sennrich 2019), öğrenilen ölçek: x / sqrt(mean(x^2) + eps) * w; son eksende."""

    def __init__(self, dh, eps=1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(dh))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.w


class Akim(nn.Module):
    """Bir modalitenin (görüntü ya da metin) kendi ağırlıkları: LN, modülasyon (6 d), qkv, çıkış, MLP, isteğe bağlı QK-RMSNorm."""

    def __init__(self, d, bas, qk_norm):
        super().__init__()
        self.bas = bas
        self.n1 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.n2 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.mod = nn.Sequential(nn.SiLU(), nn.Linear(d, 6 * d))
        self.qkv = nn.Linear(d, 3 * d)
        self.cik = nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(approximate="tanh"), nn.Linear(4 * d, d))
        self.qn = RMSNorm(d // bas) if qk_norm else nn.Identity()
        self.kn = RMSNorm(d // bas) if qk_norm else nn.Identity()

    def qkv_ayir(self, h):
        B, T, d = h.shape
        q, k, v = self.qkv(h).reshape(B, T, 3, self.bas, d // self.bas).permute(2, 0, 3, 1, 4)    # (B, bas, T, dh)
        return self.qn(q), self.kn(k), v


class MMBlok(nn.Module):
    """SD3 Şekil 2b: iki akış, ayrı ağırlık; q, k, v dizi ekseninde birleştirilir, tek dikkat; çıktı ayrılır."""

    def __init__(self, d, bas, qk_norm=True):
        super().__init__()
        self.bas = bas
        self.x = Akim(d, bas, qk_norm)          # görüntü akışı
        self.m = Akim(d, bas, qk_norm)          # metin akışı
        self.kaydet = False
        self.son_agirlik = None

    def forward(self, x, m, c):
        """x: (B, T, d) görüntü; m: (B, L, d) metin; c: (B, d) = t gömmesi + havuzlanmış metin. Sıra: [metin, görüntü]."""
        B, T, d = x.shape
        L = m.shape[1]
        kx1, sx1, gx1, kx2, sx2, gx2 = self.x.mod(c).chunk(6, dim=1)
        km1, sm1, gm1, km2, sm2, gm2 = self.m.mod(c).chunk(6, dim=1)
        qx, kx, vx = self.x.qkv_ayir(modulate(self.x.n1(x), kx1, sx1))
        qm, km, vm = self.m.qkv_ayir(modulate(self.m.n1(m), km1, sm1))
        q, k, v = (torch.cat([a, b], dim=2) for a, b in ((qm, qx), (km, kx), (vm, vx)))      # (B, bas, L+T, dh)
        if self.kaydet:
            self.son_agirlik = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1]), dim=-1).detach()
        o = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, L + T, d)
        om, ox = o[:, :L], o[:, L:]
        x = x + gx1[:, None] * self.x.cik(ox)
        m = m + gm1[:, None] * self.m.cik(om)
        x = x + gx2[:, None] * self.x.mlp(modulate(self.x.n2(x), kx2, sx2))
        m = m + gm2[:, None] * self.m.mlp(modulate(self.m.n2(m), km2, sm2))
        return x, m


class MMDiT(nn.Module):
    """Küçük MMDiT: görüntü akışı = yama gömmesi + sin-cos konum; metin akışı = sözcük gömmesi + öğrenilen konum;
    c = t gömmesi + havuzlanmış metin (SD3 Şekil 2a'daki c_vec rolü). Son katman yalnız görüntü tokenlarını çözer."""

    def __init__(self, d=64, derinlik=4, bas=4, qk_norm=True, I=I_GIZIL, C=C_GIZIL, p=1):
        super().__init__()
        assert d % 4 == 0 and d % bas == 0
        self.I, self.C, self.p = I, C, p
        self.yama = nn.Linear(p * p * C, d)
        self.register_buffer("pos", torch.tensor(sincos_2d(d, I // p), dtype=torch.float32)[None])
        self.kelime = nn.Embedding(KELIME, d)
        self.mpos = nn.Parameter(torch.zeros(1, L_METIN, d))
        self.t_gom = nn.Sequential(nn.Linear(256, d), nn.SiLU(), nn.Linear(d, d))
        self.havuz = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.bloklar = nn.ModuleList([MMBlok(d, bas, qk_norm) for _ in range(derinlik)])
        self.son = SonKatman(d, p, C, True)
        self.baslat()

    def baslat(self):
        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                nn.init.xavier_uniform_(mod.weight)
                nn.init.zeros_(mod.bias)
        nn.init.normal_(self.kelime.weight, std=0.02)
        nn.init.normal_(self.mpos, std=0.02)
        for b in self.bloklar:                         # adaLN-Zero: iki akışta da kapılar (2. ve 5. dilim) sıfır
            for ak in (b.x, b.m):
                d = ak.mod[1].weight.shape[1]
                for a in (2, 5):
                    nn.init.zeros_(ak.mod[1].weight[a * d:(a + 1) * d])
                    nn.init.zeros_(ak.mod[1].bias[a * d:(a + 1) * d])
        nn.init.zeros_(self.son.lin.weight)
        nn.init.zeros_(self.son.lin.bias)

    def forward(self, z, t, yazi):
        """z: (B, C, I, I); t in [0, 1] (t = 1 gürültü); yazi: (B, L) tamsayı tokenlar (BOS = boş)."""
        x = self.yama(yamala(z, self.p)) + self.pos
        m = self.kelime(yazi) + self.mpos
        c = self.t_gom(d9.zaman_gommesi(1000.0 * t, 256)) + self.havuz(m.mean(1))
        T = x.shape[1]
        for b in self.bloklar:
            x, m = b(x, m, c)
        return yama_geri(self.son(x[:, :T], c), self.p, self.C)
```

#### Yazı, parametre ve MAC sayımı

```
def yazi_ver(y):
    """Oyuncak yazı: [rakam, çift/tek, küçük/büyük] = [y, 10 + y%2, 12 + (y >= 5)]."""
    return torch.stack([y, 10 + y % 2, 12 + (y >= 5).long()], dim=1)


def parametre(m):
    return sum(q.numel() for q in m.parameters())


def blok_parametre(d, dh):
    """İki akışlı bloğun parametre sayısı (QK-norm dahil): akış başına 18 d^2 + 15 d + 2 dh."""
    return 2 * (18 * d * d + 15 * d + 2 * dh)


def mac_blok(T, L, d, ortak=True):
    """Bir bloğun örnek başına çarpma-toplama sayısı. Doğrusal: her token için qkv + çıkış + MLP = 12 d^2; modülasyon 2 x 6 d^2;
    dikkat: QK^T ve AV = 2 (L+T)^2 d."""
    n = T + L
    return 12 * n * d * d + (12 * d * d if ortak else 6 * d * d) + 2 * n * n * d
```

#### Eğitim ve örnekleme (SD3 hedefi)

```
def egit(V, ornekleyici, d, derinlik, tohum, qk_norm=True, adim=None, ad=""):
    """SD3 hedefi: z_t = (1-t) x0 + t eps, hedef eps - x0; t ~ ornekleyici; yazı %10 oranında boş tokenlarla değiştirilir."""
    adim = adim or ADIM
    vae, mu_e, sig_e, ye, c, sinif, mu_ref, S_ref = V
    tohum_sabitle(tohum)
    g = torch.Generator(device=CIHAZ).manual_seed(tohum)
    model = MMDiT(d, derinlik, bas=max(1, d // 16), qk_norm=qk_norm).to(CIHAZ)
    ema = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.0, fused=True)
    son, t0 = [], time.time()
    for i in range(1, adim + 1):
        for gr in opt.param_groups:
            gr["lr"] = LR * min(1.0, i / ISINMA) * 0.5 * (1 + math.cos(math.pi * i / adim))
        j = torch.randint(0, mu_e.shape[0], (BATCH,), device=CIHAZ)
        x0 = c * (mu_e[j] + sig_e[j] * torch.randn(BATCH, 16, device=CIHAZ))
        yz = yazi_ver(ye[j])
        yz = torch.where((torch.rand(BATCH, device=CIHAZ) < SINIF_DUSUR)[:, None], torch.full_like(yz, BOS), yz)
        eps = torch.randn_like(x0)
        t = ornekleyici(BATCH, g).clamp(1e-4, 1 - 1e-4).float()    # örnekleyiciler float64 üretir
        zt = (1 - t[:, None]) * x0 + t[:, None] * eps
        v = model(zt.reshape(-1, 1, 4, 4), t, yz).reshape(BATCH, 16)
        kayip = ((v - (eps - x0)) ** 2).sum(1).mean()
        opt.zero_grad(set_to_none=True)
        kayip.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        d9.ema_guncelle(ema, model, EMA)
        if i > adim - 300:
            son.append(kayip.item())
    for q_ in ema.parameters():
        q_.requires_grad_(False)
    return ema, float(np.mean(son)), time.time() - t0


@torch.no_grad()
def ornekle(model, y, n_adim, s, tohum=123):
    """Euler, t = 1 -> 0 kaydırılmış takvimle; ağ çağrısı sayısı n_adim."""
    tohum_sabitle(tohum)
    tk = takvim(n_adim, s)
    x = torch.randn(len(y), 16, device=CIHAZ)
    yz = yazi_ver(y)
    for k in range(n_adim):
        t = torch.full((len(y),), float(tk[k]), device=CIHAZ)
        v = model(x.reshape(-1, 1, 4, 4), t, yz).reshape(-1, 16)
        x = x + float(tk[k + 1] - tk[k]) * v
    return x


@torch.no_grad()
def dogrulama_kaybi(model, zt, yt):
    """SD3 §5.3.3: eşit aralıklı t düzeylerinde ayrı ayrı doğrulama kaybı (hız kaybı); düzey ortalaması ve düzey vektörü."""
    g = torch.Generator(device=CIHAZ).manual_seed(11)
    eps = torch.randn(zt.shape, device=CIHAZ, generator=g)
    yz = yazi_ver(yt)
    kay = []
    for tk in SEVIYE.tolist():
        t = torch.full((zt.shape[0],), tk, device=CIHAZ)
        zz = (1 - tk) * zt + tk * eps
        v = torch.cat([model(zz[i:i + 5000].reshape(-1, 1, 4, 4), t[i:i + 5000], yz[i:i + 5000]).reshape(-1, 16) for i in range(0, zt.shape[0], 5000)])
        kay.append(((v - (eps - zt)) ** 2).sum(1).mean().item())
    return float(np.mean(kay)), kay
```

#### Çıktı 1: elle örnekler

Zaman kaydırma, çözünürlük eşlemesi, yön hatası, yoğunluklar, QK-RMSNorm ve üç tokenlık ortak dikkat.

```
(a) Zaman kaydırma t' = s t / (1 + (s-1) t) ve log-SNR (SD3 (23), (24), (25)):
    s = 3.0, t = 0.5: pay 1.5000, payda 2.0000, t' = 0.750000; lambda_t = +0.00000, lambda_t' = -2.19722, lambda_t - 2 ln s = -2.19722
    s = 3.0, t = 0.25: pay 0.7500, payda 1.5000, t' = 0.500000; lambda_t = +2.19722, lambda_t' = +0.00000, lambda_t - 2 ln s = +0.00000
    s = 3.0, t = 0.9: pay 2.7000, payda 2.8000, t' = 0.964286; lambda_t = -4.39445, lambda_t' = -6.59167, lambda_t - 2 ln s = -6.59167
    s = 2.0, t = 0.5: pay 1.0000, payda 1.5000, t' = 0.666667; lambda_t = +0.00000, lambda_t' = -1.38629, lambda_t - 2 ln s = -1.38629
(b) Çözünürlük eşlemesi: sabit görüntü c, n piksel; sigma(t, n) = t/(1-t) 1/sqrt(n) (SD3 §5.3.2):
    n = 65536 (256x256), m = 1048576 (1024x1024): m/n = 16, s = sqrt(m/n) = 4.0; t_n = 0.5
    sigma(t_n, n) = 0.5/0.5 / 256 = 0.00390625
    t_m = 4.0 x 0.5 / (1 + 3.0 x 0.5) = 2.0000 / 2.5000 = 0.800000
    sigma(t_m, m) = 0.8000/0.2000 / 1024 = 0.00390625  (eşit mi: True)
    SD3'ün seçtiği s = 3 (4 değil): t_n = 0.5 -> t_m = 0.7500
(a2) Yön hatası: formül t = 1 gürültü kuralı içindir. Lipman kuralında (tau = 1 - t, tau = 1 veri) formülü tau'ya doğrudan uygulamak ters yöne kaydırır:
    t (düzgün, 4 adım)      = [1.0, 0.75, 0.5, 0.25, 0.0]
    doğru (s = 3)           = [1.0, 0.9, 0.75, 0.5, 0.0]; t >= 0,5 olan nokta sayısı 4
    yanlış (tau'ya uygula)  = [1.0, 0.5, 0.25, 0.1, 0.0]; t >= 0,5 olan nokta sayısı 2
(c) Zaman yoğunlukları ve ağırlıklar (t = 0,5 ve t = 0,9):
    logit-normal(0, 1), t = 0.5: logit = 0.00000; exp(-logit^2/2) = 1.000000; 1/(sqrt(2 pi) t (1-t)) = 1.595769; pi = 1.595769; w = t/(1-t) pi = 1.595769
    logit-normal(0, 1), t = 0.9: logit = 2.19722; exp(-logit^2/2) = 0.089466; 1/(sqrt(2 pi) t (1-t)) = 4.432692; pi = 0.396575; w = t/(1-t) pi = 3.569172
    cosmap, t = 0,5: pi = 2 / (pi - pi + pi/2) = 1.273240; f(u = 0,5) = 1 - 1/(tan(pi/4) + 1) = 0.5000
    mode(s = 1,29), t = 0,5 (u = 0,5): f'(u) = -1 - s (1 - pi/2 sin(pi u)) = -0.263673; pi_mode = 1/|f'| = 3.792580; kod: 3.792580
    uniform: pi = 1; w(0,9) = 9, w(0,5) = 1, w(0,1) = 0.1111
(d) QK-RMSNorm, d_h = 2, ölçek w = 1: q = (3, 4):
    ortalama kare = (9 + 16)/2 = 12.5000; rms = 3.53553; q_norm = [0.84853, 1.13137]; ||q_norm||^2 = 2.00000 (= d_h = 2)
    iki normlanmış vektör için |q.k|/sqrt(d_h) <= d_h/sqrt(d_h) = sqrt(d_h) = 1.41421
(e) Üç tokenlık ortak dikkat: 1 metin (m), 2 görüntü (a, b); d = d_h = 2, tek kafa:
    metin ağırlıkları: W_q = W_k = W_v = I; görüntü: W_q = W_k = [[0,1],[1,0]], W_v = diag(1, 2)
    q = k = [[1.0, 2.0], [1.0, 2.0], [1.0, 1.0]]; v = [[1.0, 2.0], [2.0, 2.0], [1.0, 2.0]]
    puan q k^T / sqrt(2) =
      [3.5355, 3.5355, 2.1213]
      [3.5355, 3.5355, 2.1213]
      [2.1213, 2.1213, 1.4142]
    softmax satırları (sıra: m, a, b):
      [0.4458, 0.4458, 0.1084]  (toplam 1.0000)
      [0.4458, 0.4458, 0.1084]  (toplam 1.0000)
      [0.4011, 0.4011, 0.1978]  (toplam 1.0000)
    çıktı A v = [[1.4458, 2.0], [1.4458, 2.0], [1.4011, 2.0]]
    dört parça: metin->metin 0.4458, metin->görüntü 0.5542; görüntü->metin 0.4235 (a: 0.4458, b: 0.4011), görüntü->görüntü 0.5765
    metin yok (yalnız görüntü dikkati): a satırı [0.8044, 0.1956]; metinle: a satırında görüntü payı 0.5542
```

#### Çıktı 2: zaman kaydırma ve örnekleyici doğrulaması

(a) diffusers zamanlayıcısıyla eşitlik; (b) FLUX dinamik kaydırma; (c) sabit görüntü tahmincisi; (d) kayıp ağırlığı özdeşliği; (e) yoğunlukların normalizasyonu; (f) ağırlıklar.

```
(a) diffusers FlowMatchEulerDiscreteScheduler(shift = s).sigmas ile kaydir(): sınıf ham sigmaları linspace(1, sigma_min) alır (sigma_min kaydırılmış değerdir), sonra kaydırır:
    n =  4, s = 1.0: sigma_min = 0.001000; en büyük |fark| = 8.61e-09
    n =  4, s = 3.0: sigma_min = 0.002994; en büyük |fark| = 2.17e-08
    n =  4, s = 5.0: sigma_min = 0.004980; en büyük |fark| = 2.94e-08
    n = 10, s = 1.0: sigma_min = 0.001000; en büyük |fark| = 8.61e-09
    n = 10, s = 3.0: sigma_min = 0.002994; en büyük |fark| = 2.67e-08
    n = 10, s = 5.0: sigma_min = 0.004980; en büyük |fark| = 2.94e-08
    n = 28, s = 1.0: sigma_min = 0.001000; en büyük |fark| = 9.57e-09
    n = 28, s = 3.0: sigma_min = 0.002994; en büyük |fark| = 2.95e-08
    n = 28, s = 5.0: sigma_min = 0.004980; en büyük |fark| = 2.94e-08
    n = 4, s = 3: sigmalar = [1.0, 0.8577, 0.6022, 0.0089, 0.0]; kaydirma = [1.0, 0.9, 0.75, 0.5, 0.0] (bu derste linspace(1, 0) kullanılır)
(b) FLUX dinamik kaydırma: mu = calculate_shift(görüntü token sayısı); üstel kaydırma sigma = 1 ise t' = e^mu t / (1 + (e^mu - 1) t):
    256x256: 256 token, mu = 0.50000, s = e^mu = 1.64872; sigmalar ile en büyük |fark| = 2.87e-08
    512x512: 1024 token, mu = 0.63000, s = e^mu = 1.87761; sigmalar ile en büyük |fark| = 2.45e-08
    1024x1024: 4096 token, mu = 1.15000, s = e^mu = 3.15819; sigmalar ile en büyük |fark| = 2.13e-08
(c) Sabit görüntü tahmincisi (Monte Carlo, 40000 deneme): std(c_hat) = t/(1-t)/sqrt(n):
    n =   64, t = 0.5: ölçülen 0.12565, formül 0.12500, ortalama c_hat 1.0006
    n =  256, t = 0.5: ölçülen 0.06223, formül 0.06250, ortalama c_hat 1.0000
    n = 1024, t = 0.5: ölçülen 0.03128, formül 0.03125, ortalama c_hat 1.0002
    n =   64, t = 0.8: ölçülen 0.49913, formül 0.50000, ortalama c_hat 0.9958
    eşleme n = 64 -> m = 256, s = 2: t_n = 0.5 -> t_m = 0.66667; std(c_hat): 0.12468 ve 0.12507
(d) Kayıp ağırlığı özdeşliği (SD3 (11) -> (12)): ||v - u||^2 = (b_t lambda'_t / 2)^2 ||eps_theta - eps||^2, a = 1-t, b = t:
    t = 0.2: u == eps - x0: True; sol 16.030657 sağ 16.030657; lambda' = -12.5000 = -2/(t(1-t)) = -12.5000; katsayı 1.5625 = 1/(1-t)^2 = 1.5625
    t = 0.5: u == eps - x0: True; sol 20.559683 sağ 20.559683; lambda' = -8.0000 = -2/(t(1-t)) = -8.0000; katsayı 4.0000 = 1/(1-t)^2 = 4.0000
    t = 0.8: u == eps - x0: True; sol 18.837368 sağ 18.837368; lambda' = -12.5000 = -2/(t(1-t)) = -12.5000; katsayı 25.0000 = 1/(1-t)^2 = 25.0000
(e) Yoğunluk normalizasyonu (kuadratür, 400000 nokta) ve örnekleyici histogramı (200000 örnek, KS uzaklığı):
    logit-normal(0,1)     : integral = 1.00000; maksimum 1.5958; pi(0,02) = 0.0105, pi(0,5) = 1.5958
    logit-normal(1,0.6)   : integral = 1.00000; maksimum 3.5359; pi(0,02) = 0.0000, pi(0,5) = 0.6632
    logit-normal(0.5,0.6) : integral = 1.00000; maksimum 2.8663; pi(0,02) = 0.0000, pi(0,5) = 1.8794
    mode(1.29)            : integral = 1.00000; maksimum 3.7926; pi(0,02) = 0.4477, pi(0,5) = 3.7926
    cosmap                : integral = 1.00000; maksimum 1.2732; pi(0,02) = 0.6626, pi(0,5) = 1.2732
    logit-normal(0,1)     : KS uzaklığı, 5 tohum: [0.00325, 0.00108, 0.00254, 0.00124, 0.0022]; %5 kritik değer 1,36/sqrt(N) = 0.00304
    cosmap                : KS uzaklığı, 5 tohum: [0.00313, 0.00133, 0.00402, 0.00125, 0.00163]; %5 kritik değer 1,36/sqrt(N) = 0.00304
    mode(1.29)            : KS uzaklığı = 0.00314 (CDF(t) = 1 - f^-1(t); %5 kritik değer 0.00304); f_mode monoton azalan: True
(f) Ağırlıklar w^pi_t = t/(1-t) pi(t) (SD3 (18)):
    t                0.05    0.10    0.30    0.50    0.70    0.90    0.95
    uniform         0.053   0.111   0.429   1.000   2.333   9.000  19.000
    lognorm(0,1)    0.006   0.044   0.569   1.596   3.096   3.569   2.091
    lognorm(1,0.6)  0.000   0.000   0.012   0.663   7.152   9.082   1.394
    mode(1.29)      0.025   0.056   0.341   3.793   1.857   4.514   8.851
    cosmap          0.037   0.086   0.470   1.273   2.561   6.987  13.365
```

#### Çıktı 3: MMDiT bloğu doğrulaması

```
(a) Ağırlıklar bağlanınca MMDiT bloğu = Ders 0020'nin adaLN-Zero DiT bloğu, birleşik dizide (d = 32, T = 16, L = 5, float64):
    en büyük |fark| görüntü: 4.44e-16; metin: 4.44e-16
    ağırlıklar ayrıyken (rastgele) aynı karşılaştırma: görüntü fark 6.881
(b) Dört parçalı dikkat elle: puan bloklarını ayrı ayrı yaz, tek softmax al; SDPA ile karşılaştır:
    puan matrisi şekli: (21, 21) = [[5x5, 5x16], [16x5, 16x16]]; en büyük |elle - SDPA| = 8.88e-16
    her satırın toplamı 1: True
(c) Başlangıçta kimlik ve ilk gradyan (tam model, d = 64, derinlik 4):
    çıktı şekli (8, 1, 4, 4); başlangıçta |çıktı| en büyük = 0.0e+00 (son doğrusal katman sıfır)
    blok 0 görüntü modülasyonu: kapı (alfa) satır gradyan normu 0.0324 (sıfır değil: kapı öğrenebilir); metin kapısı 0.0000
    dikkat kapısı gradyan normu, blok 0..3: görüntü [0.0324, 0.0396, 0.0396, 0.0362]; metin [0.0, 0.0, 0.0, 0.0]
    qkv gradyan normu blok 0 (kapı sıfırken dikkat çıkışı etkisiz, gradyan 0): görüntü 0.00e+00, metin 0.00e+00
(d) Çift yönlü bilgi akışı (kapıları aç, rastgele ağırlık, d = 32, 2 blok): metin değişince görüntü, görüntü değişince metin değişir:
    metni değiştir: görüntü çıktısı değişimi 0.0261 (metin çıktısı 0.2391)
    görüntüyü değiştir: metin çıktısı değişimi 0.0753 (görüntü 0.4988)
(d2) Son bloğun metin akışı çıktısı hiçbir yerde kullanılmaz (son katman yalnız görüntü tokenlarını okur); rastgele ağırlık, 2 blok, bir geri geçiş:
    blok 0: metin çıkış katmanı grad 0.0475; metin MLP grad 0.0576; metin qkv grad 0.1629; görüntü çıkış grad 1.0704
    blok 1: metin çıkış katmanı grad 0.0000; metin MLP grad 0.0000; metin qkv grad 0.0963; görüntü çıkış grad 0.4744
(e) Parametre ve MAC formülü:
    d = 32, kafa 4: sayılan 37,856; formül 2 (18 d^2 + 15 d + 2 d_h) = 37,856; DiT bloğunun (adaLN-Zero) iki katı: 37,824 (QK-norm ağırlığı hariç)
    d = 64, kafa 4: sayılan 149,440; formül 2 (18 d^2 + 15 d + 2 d_h) = 149,440; DiT bloğunun (adaLN-Zero) iki katı: 149,376 (QK-norm ağırlığı hariç)
    d = 96, kafa 6: sayılan 334,720; formül 2 (18 d^2 + 15 d + 2 d_h) = 334,720; DiT bloğunun (adaLN-Zero) iki katı: 334,656 (QK-norm ağırlığı hariç)
    SD3 d = 24 ölçeği (d = 1536, 1024x1024: T = 4096, L = 154): MMDiT blok 175.83 GMAC; yalnız görüntü DiT bloğu 167.52 GMAC; oran 1.0496 (metin tokenı payı 3.62 %); parametre oranı 2,00
```

#### Çıktı 4: QK-normalizasyonu

```
d = 64, kafa 4 (d_h = 16), 32 token; girdi h ölçeği g ile büyütülür (aktivasyon büyümesi benzetimi); logit = q.k/sqrt(d_h):
g        QK-norm yok: maks logit   ort. entropi | QK-norm var: maks logit   ort. entropi   (düzgün dikkat entropisi ln 32 = 3.466; sınır sqrt(d_h) = 4.000)
1               1.72         3.411   |            3.33         3.046   |
3              15.23         1.568   |            3.32         3.041   |
10            168.41         0.107   |            3.31         3.040   |
30           1513.63         0.012   |            3.30         3.039   |
100         16809.98         0.001   |            3.30         3.039   |
    sınır kanıtı: RMSNorm sonrası ||q||^2 = d_h (ölçek 1) -> |q.k| <= d_h (Cauchy-Schwarz) -> logit <= sqrt(d_h)
```

#### Çıktı 5: SD3 ve FLUX.1 boyutları

```
SD3 d = 24: gizli boyut 64 d = 1536, 24 kafa; blok 24; parametre 2,028,334,144 = 2.028 milyar (makale: d = 24 için 2B, en büyük model 8B)
SD3 d = 38: gizli boyut 64 d = 2432, 38 kafa; blok 38; parametre 8,056,627,520 = 8.057 milyar (makale: d = 24 için 2B, en büyük model 8B)
FLUX.1 (sınıf varsayılanları, guidance_embeds = True): çift akışlı blok 19, tek akışlı blok 38, gizli boyut 3072 = 24 x 128, in_channels 64 = 16 x 2 x 2
    parametre toplam 11,901,408,320 = 11.901 milyar; çift akışlı bloklar 6.457 milyar; tek akışlı 5.380 milyar; geri kalan 64.1 milyon
    guidance_embeds = False: 11,891,178,560; fark (yönlendirme gömmesi) 10,229,760
    tek akışlı blok: ['norm', 'proj_mlp', 'act_mlp', 'proj_out', 'attn']
    çift akışlı blok: ['norm1', 'norm1_context', 'attn', 'norm2', 'ff', 'norm2_context', 'ff_context']
FLUX.1 Kontext dizi uzunluğu (diffusers FluxKontextPipeline: bağlam gizili dizi ekseninde eklenir; kimlik sütunu 0 -> 1):
    512x512 çıktı, 512x512 bağlam: görüntü tokenı 1024; yalnız üretim 1536; Kontext 2560; dikkat puan sayısı oranı 2.778
    1024x1024 çıktı, 1024x1024 bağlam: görüntü tokenı 4096; yalnız üretim 4608; Kontext 8704; dikkat puan sayısı oranı 3.568
Dinamik kaydırma (FLUX): mu = calculate_shift: 256 -> 4096 görüntü tokenı arasında doğrusal 0,5 -> 1,15; s = e^mu:
    256 token: mu = 0.50000, s = 1.64872
    1024 token: mu = 0.63000, s = 1.87761
    4096 token: mu = 1.15000, s = 3.15819
```

#### Çıktı 6: küçük MMDiT, zaman örnekleyicileri, ölçekleme ve kaydırmalı örnekleme

Ders 6.4'ün 16 boyutlu MNIST gizili 1×4×4'e katlanır; *p* = 1, *T* = 16 görüntü tokenı, *L* = 3 metin tokenı (rakam, çift/tek, küçük/büyük). Aynı model aynı adımla eğitilir; yalnız zaman örnekleyicisi değişir.

```
ölçek çarpanı c = 0.99200; yazı: [rakam, çift/tek, küçük/büyük]; boş yazı %10; sözlük 15; Euler 20 adım; N = 10000; doğrulama: test kümesi 10000 gizil, t = k/9, k = 1..8
model: d = 64, derinlik 4, kafa 4; parametre 636,353 (blok başına 149,440)

(A) Zaman örnekleyicileri (aynı model, aynı adım; 2 tohum): eğitim kaybı yalnız bir örnekleyicinin kendi dağılımında ölçülür, karşılaştırma doğrulama kaybı (t düzeyi ortalaması) ve FID ile
örnekleyici      tohum  eğitim kaybı  doğrulama     FID tutarlılık   süre
uniform              0        21.152     21.420   22.98     0.9210    36s
uniform              1        21.139     21.389   22.15     0.9254    35s
lognorm(0,1)         0        22.883     21.286   20.97     0.9328    35s
lognorm(0,1)         1        22.859     21.267   20.81     0.9348    35s
lognorm(1,0.6)       0        20.875     22.653   29.28     0.9484    35s
lognorm(1,0.6)       1        20.901     22.975   31.43     0.9516    35s
mode(1.29)           0        22.840     21.287   21.50     0.9358    36s
mode(1.29)           1        22.885     21.318   22.18     0.9320    35s
özet (2 tohum ortalaması):
  uniform          doğrulama 21.405; FID 22.57 ± 0.41; tutarlılık 0.9232
  lognorm(0,1)     doğrulama 21.276; FID 20.89 ± 0.08; tutarlılık 0.9338
  lognorm(1,0.6)   doğrulama 22.814; FID 30.35 ± 1.07; tutarlılık 0.9500
  mode(1.29)       doğrulama 21.302; FID 21.84 ± 0.34; tutarlılık 0.9339
doğrulama kaybı düzey düzey (t = 1/9 .. 8/9; tohum 0):
  t                 0.111   0.222   0.333   0.444   0.556   0.667   0.778   0.889
  uniform          19.582  22.425  24.326  25.070  24.259  21.910  18.611  15.180
  lognorm(0,1)     19.565  22.259  24.068  24.791  24.047  21.795  18.570  15.190
  lognorm(1,0.6)   27.645  23.642  24.914  25.257  24.222  21.819  18.555  15.170
  mode(1.29)       19.601  22.311  24.068  24.735  24.007  21.799  18.589  15.189
```

```
(B) Boyut ölçekleme (SD3 §5.3.3'ün küçük modeli): gizli boyut 16 d, d kafa, derinlik d; zaman örnekleyicisi lognorm(0,1); tohum 0
  d  gizli   parametre  eğitim kaybı  doğrulama     FID   süre
  1     16      15,569        24.944     23.182   63.68    11s
  2     32      89,953        24.023     22.301   37.72    16s
  3     48     278,449        23.248     21.617   24.92    24s
  4     64     636,353        22.883     21.286   20.97   (A'daki çalışma)
  6     96   2,081,569        22.601     21.061   19.37    71s
doğrulama kaybı log-log eğimi (ardışık boyutlar): d 1->2: -0.0221, d 2->3: -0.0276, d 3->4: -0.0187, d 4->6: -0.0089
tüm noktalara log L = a + b log P uydurma: b = -0.0205
```

```
(C) Kaydırmalı örnekleme (lognorm(0,1) modeli, tohum 0; yalnız örnekleme takvimi değişir; 16 boyutlu gizilde çözünürlük farkı yok, mekanik gösterilir):
 adım     s      FID tutarlılık
    4   1.0    21.97     0.9830
    4   2.0    25.33     0.9912
    4   3.0    31.41     0.9958
    8   1.0    19.86     0.9598
    8   2.0    19.99     0.9706
    8   3.0    20.32     0.9768
  (n = 4, s = 1: takvim [1.0, 0.75, 0.5, 0.25, 0.0]; s = 3: [1.0, 0.9, 0.75, 0.5, 0.0])

(D) QK-normalizasyonu açık / kapalı (lognorm(0,1), d = 64, derinlik 4, tohum 0):
  QK-norm açık : eğitim 22.883, doğrulama 21.286, FID 20.97, tutarlılık 0.9328
  QK-norm kapalı: eğitim 22.919, doğrulama 21.329, FID 21.47, tutarlılık 0.9290
  (küçük modelde ve tek duyarlıkta kararsızlık görülmez: makalenin sorunu büyük modelde bf16 karışık duyarlıkta çıkar)
```

```
(E) Dikkat kütlesi (eğitilmiş d = 64 modeli, lognorm(0,1)): blok başına [görüntü sorgusu -> metin anahtarı payı | metin sorgusu -> görüntü anahtarı payı]
  (düzgün dikkatte beklenen: görüntü->metin 0.1579; metin->görüntü 0.8421)
  t = 0.2: b0: 0.285|0.641  b1: 0.356|0.771  b2: 0.271|0.784  b3: 0.145|0.823
  t = 0.5: b0: 0.287|0.635  b1: 0.378|0.773  b2: 0.275|0.785  b3: 0.145|0.823
  t = 0.8: b0: 0.341|0.590  b1: 0.451|0.761  b2: 0.285|0.776  b3: 0.145|0.815

(F) Yazı kontrolü: aynı gürültü, farklı yazı; üretilen rakamın sınıflandırıcıdaki doğruluğu (yazı = istenen rakam) ve boş yazıyla:
  dolu yazı: istenen rakamla eşleşme 0.9328; tahmin dağılımı (rakam 0..9) [1048, 1056, 928, 980, 964, 992, 1028, 1076, 976, 952]
  boş yazı: istenen rakamla eşleşme 0.0978; tahmin dağılımı (rakam 0..9) [1116, 1150, 772, 982, 692, 784, 1112, 1140, 1084, 1168]
```

#### Çıktı 7: şekiller

![Zaman kaydırma eğrileri, kaydırmadan sonraki yoğunluk ve log-SNR](gorsel/k3-sek-03.png)

*Şekil 3. Sol: *t*′ = *st*/(1 + (*s* − 1)*t*). Orta: *t* ∼ *U*(0, 1) iken *t*′ yoğunluğu *s*/(*s* − (*s* − 1)*t*′)². Sağ: *λ*(*t*′) = *λ*(*t*) − 2 ln *s*; eğriler aşağı kayar.*

![Zaman yoğunlukları ve eşdeğer kayıp ağırlıkları](gorsel/k3-sek-04.png)

*Şekil 4. Sol: *π*(*t*) (SD3 (19), (20), (22)). Sağ: `w_t^π = (t/(1 − t))π(t)` (log ölçek). Düzgün zaman gürültü ucunda ağırlığı patlatır; logit-normal(0;1) ortada tepe yapar ve uçlarda söner.*

![Doğrulama kaybı ve FID model boyutuna karşı; metne dikkat payı](gorsel/k3-sek-05.png)

*Şekil 5. Sol ve orta: küçük MMDiT'te parametre sayısına karşı doğrulama kaybı (log-log) ve FID. Sağ: eğitilmiş modelde görüntü sorgularının metin anahtarlarına verdiği dikkat payı (noktalı çizgi: düzgün dikkat 3/19).*

```
7. Şekiller
```

#### Çıktı 8: sınav ve alıştırma sayıları

```
S1: t = 0,25, s = 3 -> t' = 0.5000; t = 0,5, s = 3 -> 0.7500
S2: lambda(0,5) = +0.0000; lambda(t' = 0,75) = -2.1972 = -2 ln 3 = -2.1972
S3: 1024x1024, 8x VAE, 2x2 yama: görüntü tokenı (1024/16)^2 = 4096; metin 77 + 77 = 154; toplam 4250
S4: uniform t için w(0,9)/w(0,1) = 81.0; lognorm(0,1): 81.0
S5: MMDiT blok parametresi d = 1536, kafa 24 (d_h = 64): 84,980,992; bir akış 42,490,496
A1: s = 3, t' = 0,5 olan t: t = t'/(s - (s-1) t') = 0,5/(3 - 1) = 0.2500
A2: m/n = 4 (iki kat kenar uzunluğu): s = 2.0; t_n = 0,5 -> t_m = 0.6667
A3: Kontext, 512 metin + 4096 üretim + 4096 bağlam = 8704 token; yalnız üretim 4608; puan sayısı oranı 3.568
```

#### Yorum

- **Matematik özdeşlikleri tutuyor.** *u* = *ε* − *x*₀ ve `‖v − u‖^2 = (bλ′/2)^2‖ε_Θ − ε‖^2` üç *t* değerinde eşit; *λ*′ = −2/(*t*(1 − *t*)) ve katsayı 1/(1 − *t*)². Beş yoğunluğun integrali 1,00000. Örnekleyici-yoğunluk eşleşmesi (KS uzaklığı) temiz geçmedi: logit-normal için beş tohumda 0,00325; 0,00108; 0,00254; 0,00124; 0,0022, cosmap için 0,00313; 0,00133; 0,00402; 0,00125; 0,00163, mod için 0,00314. On bir değerin dördü %5 kritik değerin (0,00304) biraz üstünde; en büyük sapma CDF'de %0,4. Pratikte ihmal edilir, ama "tam uyum" demiyorum. Bu CUDA üreteciyle ölçüldü; nedeni (üreteç ya da kuyruk duyarlığı) ayırmadım. Ayrı bir CPU ön denemesinde (çıktıya yazılmadı) logit-normal ve cosmap için beş tohumun hepsi 0,0028'in altındaydı.
- **Kaydırma formülü zamanlayıcıyla birebir.** diffusers `FlowMatchEulerDiscreteScheduler(shift=s)` sigmaları 3·10⁻⁸ içinde formülümüzle aynı (*n* = 4, 10, 28; *s* = 1, 3, 5). Dikkat: sınıf, ham sigmaları [1, *σ*ₘᵢₙ] aralığında kurar ve *σ*ₘᵢₙ kaydırılmış değerdir (*s* = 3: 0,002994); *n* = 4 için son sıfır olmayan sigma 0,0089, bizim linspace(1, 0) takvimimizde 0,5. FLUX'un dinamik kaydırması `s = e^μ` ile 3·10⁻⁸ içinde eşleşir (*μ* = 0,5; 0,63; 1,15).
- **Sabit görüntü argümanı ölçülür.** 40 000 denemede *ĉ*'nin std'si formülden %1 içinde sapar; *n* = 64 → 256, *s* = 2 eşlemesi aynı belirsizliği verir (0,12468 ve 0,12507).
- **MMDiT, DiT'in genellemesi.** Ağırlıklar bağlanınca fark 4,4·10⁻¹⁶ (float64); ayrıyken 6,88. Dört parçalı dikkat elle yazılınca SDPA ile 9·10⁻¹⁶ içinde. Başlangıçta çıktı 0 (son katman sıfır); ilk geri geçişte yalnız görüntü akışının kapıları gradyan alır (0,0324; 0,0396; 0,0396; 0,0362); metin kapıları ve bütün qkv gradyanı 0. Metin akışı, görüntü kapıları açılana dek öğrenmez; sonra çift yönlü akış kurulur (bölüm 3 d: metin değişince görüntü, görüntü değişince metin değişir).
- **Son bloğun metin akışı boşa gider.** Son katman yalnız görüntü tokenlarını okur. Rastgele ağırlıklı 2 bloklu ağda son bloğun metin çıkış katmanı ve MLP'sinin gradyanı 0 (parametreler grafiğe girmez); blok 0'da 0,0475 ve 0,0576. Metin qkv'si son blokta 0,0963: anahtar ve değer olarak görüntüyü etkiler. diffusers bu yüzden son bloğu "yalnız ön" (`context_pre_only`) kurar.
- **QK-norm sınırı tutuyor.** Normsuz logit girdi ölçeğinin karesiyle büyür (*g* = 10: 168,4; *g* = 100: 16 810) ve entropi 0,001'e çöker. QK-norm ile logit 3,3 sabit, sınırın (4) altında.
- **Zaman örnekleyicisi: makalenin yönü yeniden üretildi, farkın bir kısmı gürültü.** İki tohum ortalamasıyla doğrulama kaybı (sekiz düzey): düzgün 21,405, lognorm(0;1) 21,276, mod(1,29) 21,302, lognorm(1;0,6) 22,814. FID: 22,57 ± 0,41; 20,89 ± 0,08; 21,84 ± 0,34; 30,35 ± 1,07. Makalenin yönüyle uyumlu: lognorm(0;1) en iyi (Tablo 1 genel sırada birinci; Tablo 2'de CC12M FID'i 89,91, düzgünden 94,90 iyi); lognorm(1;0,6) (gürültü ucuna yığılmış) açık farkla en kötü (Tablo 2'de CC12M FID'i 147,69; Tablo 1 genel sırasında ise ikinci, yani tek ölçüte bakma). Düzgün ile lognorm(0;1) arası 1,7 FID ve iki tohumda aynı yönde (22,98; 22,15 karşı 20,97; 20,81). Mod ile düzgün arası tutarsız: tohum 1'de 22,18 ve 22,15. Eğitim kaybı yanıltıcıdır: lognorm(1;0,6) kendi dağılımında en düşük eğitim kaybını (20,89) verir; düzey tablosunda *t* = 1/9'da 27,645 (düzgünde 19,582): görmediği ucu öğrenmemiş. Aynı betiğin iki GPU çalıştırması arasında FID 0,2-0,8 oynadı (ilk çalıştırmada lognorm(0;1) tohum 0: 21,19, mod tohum 1: 21,40; kaydedilen çıktı ikincisidir): 1 FID'den küçük farkları yorumlama.
- **Ölçekleme.** *d* = 1, 2, 3, 4, 6 (15,6K → 2,08M parametre): doğrulama kaybı 23,182; 22,301; 21,617; 21,286; 21,061; FID 63,68; 37,72; 24,92; 20,97; 19,37. Beş noktada da tek yönlü düşüş. Log-log eğimi −0,009 ile −0,028 arasında, küçük: kayıp indirgenemez bir taban içerir (sekiz düzeyin ortalaması ∼ 15-25); üstel yasa uydurmuyorum. Tek tohum.
- **Kaydırmalı örnekleme: bu oyuncak modelde fayda yok.** Model kaydırmasız eğitildi; 4 adımda *s* = 1: FID 21,97, *s* = 2: 25,33, *s* = 3: 31,41; 8 adımda 19,86; 19,99; 20,32. Çözünürlük etkisi yok (16 boyutlu gizil); eğitim ve örnekleme kaydırması uyuşmuyor. SD3 kaydırmayı eğitimde ve örneklemede birlikte kullanır (hata 2).
- **QK-norm ve küçük model.** QK-norm açık: doğrulama 21,286, FID 20,97; kapalı: 21,329, 21,47. Fark 0,5 FID: çalıştırmalar arası oynamanın düzeyinde. Küçük model ve tek duyarlıkta kararsızlık yok; sonuç makalenin iddiasını ne doğrular ne çürütür.
- **Metin kullanılıyor.** Dolu yazıyla istenen rakamla eşleşme 0,9328; boş yazıyla 0,0978 (şans düzeyi 0,1). Dikkat kütlesi: görüntü sorgularının metin anahtarlarına verdiği pay blok 1'de 0,356-0,451 (düzgün dikkatte 0,158), son blokta 0,145; metin sorguları görüntüye 0,59-0,82 kütle verir (düzgünde 0,842). Gürültü arttıkça (*t* = 0,2 → 0,8) metne bakış artar (blok 0: 0,285 → 0,341; blok 1: 0,356 → 0,451): görüntü belirsizleştikçe koşul daha çok kullanılır.
- **SD3 ve FLUX.1 boyutları mimariden çıkar.** SD3 *d* = 24: 2,028 milyar; *d* = 38: 8,057 milyar (makale: 2B ve 8B). FLUX.1: 19 + 38 blok, 11,901 milyar. Parametre sayımı `meta` aygıtında, ağırlık indirmeden.
- **Sınırlar.** Oyuncak ölçek: 16 görüntü tokenı, 3 metin tokenı, MNIST, 1200 adım, 2 tohum (ölçekleme ve kaydırma için 1). FID Ders 6.1'in MNIST sınıflandırıcısı özniteliğiyle; Inception FID'iyle kıyaslanamaz. SD3, FLUX.1 ve FLUX.1 Kontext ağırlığı çalıştırılmadı (erişim ya da boyut); yalnız yapı sayıldı.

### Sık yapılan hatalar

**Hata 1: Zaman kaydırmayı yanlış zaman kuralına uygulamak.** Belirti: kaydırma gürültü yerine veri tarafına yığar; düşük gürültülü ince ayrıntılar fazla örneklenir, yapı bozulur. Ölçülen: SD3 kuralında dört adımlı ızgara {1; 0,75; 0,5; 0,25; 0} → {1; 0,9; 0,75; 0,5; 0} (*t* ≥ 0,5 olan 4 nokta). Formülü Ders 6.4'ün *τ* zamanına olduğu gibi uygularsan {1; 0,5; 0,25; 0,1; 0}: 2 nokta. Çare: formülün hangi uçta gürültü olduğunu yaz; *τ* kuralında *τ*′ = 1 − (*s*(1 − *τ*))/(1 + (*s* − 1)(1 − *τ*)) kullan.

**Hata 2: Eğitimde kaydırma yok, örneklemede var (ya da tersi).** Belirti: örneklemede kaydırmayı artırınca kalite düşer. Ölçülen (kaydırmasız eğitilmiş model, 4 adım): *s* = 1 FID 21,97, *s* = 2 25,33, *s* = 3 31,41. Makale *α* = 3'ü hem eğitimde hem örneklemede kullanır (§5.3.2). Çare: kaydırmayı bir hiperparametre olarak her iki yola da aynı değerle ver; kaydırmayı zamanlayıcıdan okuyan ve eğitimde sabit bırakan kod yazma.

**Hata 3: Yüksek çözünürlükte QK-normsuz karışık duyarlıkla eğitmek.** Belirti: kayıp birden ıraksar; dikkat entropisi çöker. Ölçülen (aktivasyon ölçeği benzetimi): *g* = 100 iken maksimum logit 16 809,98, entropi 0,001; QK-norm ile 3,30 ve 3,04. Çare: *Q* ve *K*'ya iki akışta RMSNorm ekle, AdamW *ε*'unu küçült (makale 10⁻¹⁵), bf16'da logitleri izle. Küçük modelde sorun görünmez (bölüm 6 D): görünmemesi güvence değildir.

**Hata 4: Ortak dikkati ağırlık paylaşımı sanmak.** Belirti: metin ve görüntü aynı `W_Q, W_K, W_V` ile çarpılır; MMDiT yerine "bağlam içi DiT" kurulur. Ölçülen: bağlıyken fark 4,4·10⁻¹⁶, ayrıyken 6,88. Ortak olan yalnız dikkat (tek softmax); ağırlıklar ayrı. Parametre blok başına 2 kat (149 440 ve 2×74 720); hesap neredeyse aynı (1,0496 kat). Çare: iki Akim kur, *Q*, *K*, *V*'yu dizi ekseninde birleştir, çıktıyı ayır.

**Hata 5: Son bloğun metin akışını hesaplamak ve ona gradyan beklemek.** Belirti: son bloğun metin çıkış katmanı ve MLP'si hiç öğrenmez. Ölçülen: rastgele ağırlıklı 2 blokta son blokta metin çıkış ve MLP gradyanı 0,0000 (blok 0'da 0,0475 ve 0,0576); metin qkv gradyanı 0,0963 (anahtar ve değer rolü). Çare: son blokta metin çıkışını hiç kurma (diffusers: `context_pre_only`); ağırlık sayısı ve optimizatör durumundan tasarruf et.

**Hata 6: Eğitim kaybıyla zaman örnekleyicisini kıyaslamak.** Belirti: lognorm(1;0,6) "en iyi" görünür. Ölçülen: eğitim kaybı 20,89 (düzgün 21,15, lognorm(0;1) 22,87); ama sekiz eşit aralıklı düzeyde doğrulama 22,81 (düzgün 21,41), FID 30,35 (düzgün 22,57). Eğitim kaybı örnekleyicinin kendi dağılımındadır; kolay zamanları sık örnekleyen model düşük kayıp gösterir. Çare: sabit, eşit aralıklı *t* düzeylerinde doğrulama kaybı ve örneklemeyle ölçülen FID kullan (makale protokolü).

**Hata 7: FLUX.1'i yalnız çift akışlı MMDiT sanmak ya da Kontext'in bedelini unutmak.** Belirti: parametre ve bellek tahmini yarı yarıya şaşar; düzenleme gecikmesi beklenenin üç katı. Ölçülen: 19 çift akışlı blok 6,457, 38 tek akışlı blok 5,380 milyar parametre; Kontext 1024²'de 4608 → 8704 token, dikkat puanı 3,568 kat. Çare: tek akışlı blokları ayrı say; bağlam görüntüsü sayısı arttıkça dizi uzunluğunu hesapla.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** SD3 zaman kaydırmasında *s* = 3 ve *t* = 0,25. *t*′ kaçtır?

a) 0,75

b) 0,5

c) 0,25

d) 0,9

**Soru 2.** SD3 ile 1024×1024 görüntü; 8× VAE, 2×2 yama, 77 + 77 metin tokenı. MMDiT dikkatinin dizi uzunluğu kaçtır?

a) 1024

b) 4096

c) 16 384 + 154

d) 4096 + 154 = 4250

**Soru 3.** Düzgün zamanla eğitirken kayıp ağırlığı *w*ₜ = *t*/(1 − *t*) olur. *w*(0,9)/*w*(0,1) kaçtır ve logit-normal(0;1) için aynı oran kaç çıkar?

a) 9 ve 9

b) 81 ve 1

c) 81 ve 81

d) 1 ve 81

**Soru 4.** QK-RMSNorm (öğrenilen ölçek *w* = 1) sonrası *d*ₕ = 64. Bir dikkat logitinin üst sınırı kaçtır?

a) 8

b) 64

c) 1

d) Sınır yok

**Soru 5.** FLUX.1 Kontext, 1024² çıktı ve 1024² bağlam, 512 metin tokenı: dikkat puan sayısı yalnız üretime göre kaç kat artar? (4096 görüntü tokenı)

a) 2 kat

b) 1,889 kat

c) yaklaşık 3,57 kat

d) 4 kat

### Kendin yap

1. **Ters kaydırma.** SD3 kaydırmasında *s* = 3 iken *t*′ = 0,5 elde eden *t* kaçtır? 256² → 512² için (*m*/*n* = 4) *α* ve *t*ₙ = 0,5'in *t*ₘ karşılığını hesapla. Sonra *σ*(*t*, *n*) = (*t*/(1 − *t*))1/√*n* eşitliğini *n* = 65 536, *m* = 262 144 için doğrula. **Cevap:**  *t* = *t*′/(*s* − (*s* − 1)*t*′) = 0,5/(3 − 1) = 0,25 (çıktı 8, A1). *m*/*n* = 4 ⇒ *α* = 2: *t*ₘ = 2·0,5/(1 + 0,5) = 0,6667 (A2). Doğrulama: *σ*(0,5, 65 536) = 1/256 = 0,003906; *σ*(0,6667, 262 144) = 2/512 = 0,003906: eşit. Aynı eşleme *n* = 64 → 256 için Monte Carlo ile 0,12468 ve 0,12507 çıktı (çıktı 2, c).
2. **Logit-normal ağırlığı.** *m* = 0, *s* = 1, *t* = 0,9 için *π*ₗₙ ve `w^π` değerlerini hesapla. Düzgün zamanın *w*(0,9) değeriyle kıyasla ve sonucu bir cümleyle yorumla. **Cevap:**  logit(0,9) = ln 9 = 2,19722; exp(−2,19722²/2) = 0,089466; 1/√(2*π*)·0,9·0,1 = 4,432692; *π* = 0,396575; *w* = 9·0,396575 = 3,569 (çıktı 1, c). Düzgün zamanda *w* = 9: logit-normal, gürültü ucundaki ağırlığı 9/3,57 = 2,5 kat azaltır; *t* = 0,5'te ise 1,596 ile düzgünün (1) üstündedir. Yani kütle orta zamanlara kayar.
3. **Kontext maliyeti.** 512×512 çıktı ve bağlam, *L* = 512 metin tokenı için (*f* = 8, 2×2 yama) yalnız üretim ve Kontext dizi uzunluklarını ve dikkat puan sayısı oranını hesapla; 1024² ile karşılaştır. **Cevap:**  512²: görüntü tokenı (512/16)² = 1024; yalnız üretim 512 + 1024 = 1536; Kontext 512 + 2048 = 2560; oran (2560/1536)² = 2,778 (çıktı 5). 1024²: 4608 → 8704, oran 3,568 (çıktı 5 ve 8, A3). Çözünürlük büyüdükçe metin payı küçülür ve oran 4'e yaklaşır (iki görüntü, kare); bağlam görüntüsünün bedeli daha çok dikkat terimindedir.

## Cevaplar

### Konu 1: Latent difüzyon ve otokodlayıcı sıkıştırması

#### Önce hatırla

**Soru 1.** Ho ve ark. 2020, (4): *q*(*x**t*|*x*0) = 𝒩(√(ᾱ*t*) *x*0, (1 − ᾱ*t*)*I*); yani *x*ₜ = √(*ᾱ*ₜ) *x*₀ + √(1 − *ᾱ*ₜ) *ε*. SNR = *ᾱ*ₜ/(1 − *ᾱ*ₜ) birim varyanslı veri içindir. Veri varyansı *σ*² ise Var(*x*ₜ) = *ᾱ*ₜ*σ*² + (1 − *ᾱ*ₜ) ve SNR = *ᾱ*ₜ*σ*²/(1 − *ᾱ*ₜ). Bölüm 5'te bu kaymayı gizil uzayda ölçeceğiz.

**Soru 2.** Kingma ve Welling 2014, Ek B: KL = (1/2) Σⱼ(*μ*ⱼ² + *σ*ⱼ² − 1 − ln *σ*ⱼ²). *μ* büyükse KL büyür; bu derste ölçülen otokodlayıcının KL'si eleman başına yirmi nat mertebesindedir ve buna rağmen kayba küçücük ağırlıkla girer (bölüm 3).

**Soru 3.** Ders 6.3'te (Ho ve Salimans 2022): `ε̃ = ε_c + w(ε_c − ε_u)`. Diffusers'ta `ε̃ = ε_u + g(ε_c − ε_u)`. İkisi *g* = 1 + *w* ile aynıdır: `guidance_scale` 7,5 demek *w* = 6,5 demektir. *g* = 1 yönlendirmesiz koşullu modeldir. Bölüm 6'da bunu ölçeceğiz.

#### Kendini sına

**Soru 1: b)** Doğru: ortalama 2, sapma kareleri 0, 16, 16, 4, 4, toplam 40, varyans 8, std 2,8284, *c* = 0,3536. 0,125 varyansın tersidir (1/*σ̂*²). 2,8284 std'nin kendisidir (çarpan tersidir). 0,2887 ortalama çıkarılmadan 1/√𝔼*z*2 = 1/√12 alınmasıdır.

**Soru 2: a)** Doğru: piksel 196 608, gizil 64·64·4 = 16 384, oran 3*f*²/*c* = 3·16/4 = 12. 16 = *f*² kanal sayılarını (3 girdi, 4 gizil) hesaba katmamaktır. 48 SD'nin *f* = 8, *c* = 4 değeridir. 3 yalnız girdi kanalıdır.

**Soru 3: c)** Doğru: `ε_u + g(ε_c − ε_u) = −0,10 + 5·0,40 = 1,9`. `1,5 = gε_c` yönlendirmeyi hiç kurmamaktır. `2,0 = g(ε_c − ε_u)` taban terimi atmaktır. `2,3 = ε_c + g(ε_c − ε_u)` Ders 6.3'teki formülde *w* yerine Diffusers'ın *g*'sini koymaktır (*g* = 1 + *w*).

**Soru 4: d)** Doğru: *QK*⊤ ∈ ℝ*N*×*M*, 1024·77 = 78 848. 1 048 576 = *N*² öz-dikkat matrisidir. 5929 = *M*² metin öz-dikkatidir. 630 784 = 78 848·8 kafa sayısıyla çarpıp "kafa başına" ifadesini unutmaktır.

**Soru 5: b)** Doğru: *ᾱ*\* = 1/(1 + *σ̂*²) = 1/17 = 0,0588. 0,5 *σ̂* = 1 içindir. 0,0625 = 1/*σ̂*² paydadaki 1'i unutmaktır. 0,25 = 1/*σ̂* varyans yerine std kullanmaktır.

### Konu 2: Difüzyon transformer: yama tokenları ve koşullandırma

#### Önce hatırla

**Soru 1.** Yama gömmesi: yamayı düzleştirip doğrusal katmandan geçirmek. Bu, çekirdek boyu ve adımı yama boyuna eşit bir evrişimle aynı işlemdir (çıktı 2'de yine ölçeceğiz). Blok: *x* ← *x* + Dikkat(LN(*x*)), sonra *x* ← *x* + MLP(LN(*x*)). DiT bu iskeleti korur; yalnız LN'yi koşula bağlı yapar.

**Soru 2.** Ders 6.3: `ε̃ = ε_c + w(ε_c − ε_u)`. DiT makalesi (§3.1): `ε̂ = ε_u + s(ε_c − ε_u)`, *s* = 1 yönlendirmesiz. İkisi *s* = 1 + *w* ile aynıdır. Eğitimde koşul rastgele düşürülüp öğrenilen "boş" gömmeyle değiştirilir (*ε*ᵤ buradan gelir).

**Soru 3.** MNIST için Ders 6.1'in VAE'si, 16 boyutlu gizil. *c* = 1/std(*z*) (Konu 1, bölüm 5; ölçülen *c* = 0,99200). Hedef: CFM, *σ*ₘᵢₙ = 0,01: *x*ₜ = (1 − (1 − *σ*ₘᵢₙ)*t*)*x*₀ + *t* *x*₁, hedef hız *x*₁ − (1 − *σ*ₘᵢₙ)*x*₀. Bu derste aynı hedefle, ağı MLP yerine DiT yapıyoruz.

#### Kendini sına

**Soru 1: c)** Doğru: *T* = (64/4)² = 256; boyu *p*²*C* = 4·4·4 = 64; 256·64 = 16 384 = 64·64·4. 1024 ve 16 *p* = 2 içindir. 256 ve 16 boyu *p*²'yi *C*'siz sayar. 4096 ve 4 *p* = 1 içindir.

**Soru 2: a)** Doğru: ağırlık 6*d*·*d* = 216, yanlılık 6*d* = 36, toplam 252. 216 yanlılığı unutur. 168 adaLN'in (4*d*) sayısıdır: 4·36 + 24. 36 yalnız yanlılıktır.

**Soru 3: d)** Doğru: 3 + 0,25·(−4) = 2. 3,0 *α* = 0 içindir (ilk adım). −1,0 kapıyı unutup *x* + *F* alır. −4,0 yalnız *F*'dir.

**Soru 4: b)** Doğru: *T* dört katına çıkar; Gflops 29,04 → 118,62 (×4,08); parametre 675,00 → 674,83 M. 16 kat yalnız 2*T*²*d* terimi içindir; 12*Td*² baskın olduğundan toplam 4'e yakındır. Parametre artmaz, hatta biraz azalır.

**Soru 5: c)** Doğru: parametre 4 kat farklı, Gflops yakın, FID neredeyse eşit. XL/8, XL/4, XL/2'de parametre aynı ama FID 106,41; 43,01; 19,47: yama boyu etkiler. "Her koşulda" aşırıdır: bu derste *d* = 64 → 128 iyileştirir ama *p* küçültmek bu küçük gizilde bozar (çıktı 7).

### Konu 3: MMDiT: SD3 ve FLUX.1

#### Önce hatırla

**Soru 1.** Ders 6.4'te *X*ₜ = *tX*₁ + (1 − *t*)*X*₀: *t* = 0 gürültü *X*₀, *t* = 1 veri *X*₁; hedef hız *X*₁ − *X*₀. Zaman *t* düzgün ya da logit-normal örneklenir; ikisinin eğitimini Ders 6.4 karşılaştırmıştı. Bu derste SD3'ün kuralı geçerli: *z*ₜ = (1 − *t*)*x*₀ + *tε*, *t* = 0 veri, *t* = 1 gürültü. Eşleme `t_SD3 = 1 − τ` (*τ*: Ders 6.4'ün zamanı); hedef işaret değiştirir: *ε* − *x*₀ = −(*X*₁ − *X*₀).

**Soru 2.** adaLN-Zero: *c* tek doğrusal katmandan altı vektör üretir: iki kaydırma, iki ölçek, iki kapı. Kapı satırları sıfır başlatılır; blok başlangıçta kimliktir. Bağlam içi yöntem koşul tokenlarını görüntü tokenlarına ekler; çapraz dikkat koşulu yalnız anahtar ve değer olarak okur. MMDiT bu iki fikri birleştirir: metin tokenları diziye girer, ama kendi ağırlıkları vardır.

**Soru 3.** 8× uzamsal sıkıştırma, 4 kanal; ölçek çarpanı 0,18215 gizilin birim std'ye yakın olmasını sağlar (Konu 1). SD3 aynı 8× oranını korur, ama gizil kanalını 16 yapar (makale §5.2.1, Ek B.2). Bu derste her token, 2×2 yama ile 8×8 pikselin dört katı alan kaplar: 16 piksel kenar.

#### Kendini sına

**Soru 1: b)** Doğru: *t*′ = 3·0,25/(1 + 2·0,25) = 0,75/1,5 = 0,5. 0,75, *t* = 0,5 için sonuçtur. 0,25 kaydırmasızdır (*s* = 1). 0,9 *t* = 0,75 içindir.

**Soru 2: d)** Doğru: gizil 128×128; yama 2×2: 64×64 = 4096 görüntü tokenı; metin 77 + 77 = 154; dizi 4250. 4096 metni unutur. 16 384 yamasız gizil tokenıdır. 1024 yalnız piksel kenarıdır.

**Soru 3: c)** Doğru: düzgün: 9/(1/9) = 81. Logit-normal(0;1) yoğunluğu *t* ↔ 1 − *t* altında simetriktir (logit işaret değiştirir, *t*(1 − *t*) aynı): *π*(0,9) = *π*(0,1); oran yine 81. Çıktı 8: 81,0 ve 81,0. Yoğunluk simetrik olduğu için ağırlıktaki asimetriyi *t*/(1 − *t*) taşır.

**Soru 4: a)** Doğru: ‖*q̂*‖² = *d*ₕ, Cauchy-Schwarz |*q̂*·*k̂*| ≤ *d*ₕ; √(*d*ₕ) ile bölünce √(64) = 8. 64 bölmeyi unutur. 1 *d*ₕ = 1 içindir. Sınır vardır; ölçek *w* öğrenilirse `‖w‖_(∞)^2` ile çarpılır.

**Soru 5: c)** Doğru: yalnız üretim 512 + 4096 = 4608 token; Kontext 512 + 8192 = 8704. Puan sayısı dizi uzunluğunun karesidir: (8704/4608)² = 1,889² = 3,568. 1,889 yalnız dizi uzunluğu oranıdır. 4 metin olmasaydı çıkardı (8192²/4096²); 2 doğrusal doğru sayar.

## Ders özeti

- 512×512×3 görüntü 786 432 sayıdır; 64×64×4 gizil 16 384 sayıdır ve oran 48'dir. Dikkat matrisi 4096 kat küçülür; bir kafa fp16'da 32,0 MiB tutar. Ölçek çarpanı örnekte *c* = 0,18555'tir; SD'nin 0,18215 değeri σ̂ = 5,49'a karşılık gelir ve ᾱ\* = 0,03211 olur.
- 4×4 gizilde *p* = 2 ile *T* = 4 token çıkar; *I* = 32 ve *C* = 4 için *p* = 2, 4, 8 iken *T* = 256, 64, 16'dır. adaLN-Zero'da kapı α = 0 iken blok kimliktir. Modülasyon parametresi *d* = 6 için 252, DiT-XL'de blok başına 7 969 536 ve 28 blokta 223 147 008'dir. DiT-XL/2 118,62 G, *p* = 4 ile 29,04 G, *p* = 8 ile 7,39 G tutar.
- *s* = 3 ile *t* = 0,5 zamanı *t*′ = 0,75 olur ve λ farkı −2 ln 3 = −2,19722'dir. 256²'den 1024²'ye *m*/*n* = 16 ve α = 4 olur; iki çözünürlükte de σ = 0,00390625 çıkar. Dört adımlı takvim {1; 0,75; 0,5; 0,25; 0}, kaydırılınca {1; 0,9; 0,75; 0,5; 0} olur. Logit-normal ağırlık *t* = 0,9'da 3,569172'dir; düzgün zamanda 9'dur.

## Gezinme

- Önceki ders: Derin Öğrenme 6.4 — Flow matching ve rectified flow (yakında)
- Sonraki ders: Derin Öğrenme 6.6 — Az adımlı üretim, kontrol ve video (yakında)
- Aşama dizini: [Derin Öğrenme 6 — Üretken modeller ve 3B görü: dizin](https://rose-omer.github.io/ml-yol-haritasi/asama-6/index.html)
- Kod (depo): [https://github.com/rose-omer/ml-yol-haritasi](https://github.com/rose-omer/ml-yol-haritasi)

## Kaynaklar

Kaynak 1: [Rombach ve ark. — High-Resolution Image Synthesis with Latent Diffusion Models (2022)](https://arxiv.org/abs/2112.10752) — Konu 1: §1 (maliyet ve Şekil 2), §3.1 (algısal sıkıştırma), §3.2 denklem (1)-(2), §3.3 denklem (3) ve çapraz dikkat, §4.1 ve Tablo 8 (*f* taraması), Ek G: denklem (25) ve gizil ölçekleme. Konu 2: gizil uzay ve otokodlayıcı (Konu 1). Konu 3: gizil uzay ve otokodlayıcı (Konu 1).

Kaynak 2: [Ho ve ark. — Denoising Diffusion Probabilistic Models (2020)](https://arxiv.org/abs/2006.11239) — Konu 1: (4) kapalı biçim; basit kayıp.

Kaynak 3: [Song, Meng, Ermon — Denoising Diffusion Implicit Models (2021)](https://arxiv.org/abs/2010.02502) — Konu 1: (9) ve (12): *η* = 0 güncellemesi; bölüm 7.

Kaynak 4: [Ho, Salimans — Classifier-Free Diffusion Guidance (2022)](https://arxiv.org/abs/2207.12598) — Konu 1: yönlendirmeli birleşim; *g* = 1 + *w* çevirisi. Konu 2: *s* = 1 + *w* çevirisi.

Kaynak 5: [Kingma, Welling — Auto-Encoding Variational Bayes (2014)](https://arxiv.org/abs/1312.6114) — Konu 1: Gauss KL kapalı biçimi (Ek B), yeniden parametreleme.

Kaynak 6: [Peebles, Xie — Scalable Diffusion Models with Transformers (2023)](https://arxiv.org/abs/2212.09748) — Konu 2: §3.1 (formülasyon, yönlendirme), §3.2 (yamalama, dört blok, model boyutu, son katman), §4 (ilkleme ve eğitim), §5 ve Şekil 8-10 (Gflops ve FID, örnekleme hesabı), §5.1 ve Tablo 2, Tablo 1 ve Tablo 4, Ek A (modülasyon katmanı, 3 kanalda yönlendirme). Konu 3: adaLN-Zero ve DiT bloğu (Konu 2).

Kaynak 7: [Lipman ve ark. — Flow Matching for Generative Modeling (2023)](https://arxiv.org/abs/2210.02747) — Konu 2: bu dersin eğitim hedefi (Ders 6.4).

Kaynak 8: [Esser ve ark. — Scaling Rectified Flow Transformers for High-Resolution Image Synthesis (2024)](https://arxiv.org/abs/2403.03206) — Konu 3: §2 ((1)-(12)), §3 ((13), (17)), §3.1 ((18)-(22)), §4 ve Şekil 2 (MMDiT, metin gösterimleri), §5.1 ve Tablo 1-2 (zaman örnekleyicileri), §5.2.3 ve Şekil 4 (mimari karşılaştırma), §5.3.2 ve Şekil 5-6 ((23)-(25), QK-normalizasyonu, kaydırma), §5.3.3 ve Şekil 8 (ölçekleme), Ek B.2-B.3 (metin kodlayıcıları, dropout).

Kaynak 9: [Liu ve ark. — Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow (2022)](https://arxiv.org/abs/2209.03003) — Konu 3: ve [Lipman ve ark. — Flow Matching for Generative Modeling (2023)](https://arxiv.org/abs/2210.02747) — zaman kurallarının eşlemesi.

Takıldığın adımı yorumlara yaz; ders numarasını ve adımı belirt.
