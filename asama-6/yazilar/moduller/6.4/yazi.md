# Derin Öğrenme 6.4 — Flow matching ve rectified flow: flow matching, rectified flow, gizil proje

Derin Öğrenme Türkçe · Aşama 6 · Ders 6.4 · Okuma süresi: yaklaşık 124 dk

**Bu dersin sonunda:**

- Hız alanından akışa ve olasılık yoluna giden zinciri kurar, süreklilik denklemini kütle korunumundan türetir, CFM ve FM kayıplarının gradyanlarının eşit olduğunu ispatlar, Gauss koşullu hızı ve OT yolunu türetirsin.
- Rectified flow çözümünü *v*(*x*, *t*) = 𝔼[*X*1 − *X*0 | *Xt* = *x*] olarak yazar, nedensel ODE'nin zaman marjinallerini koruduğunu ispatlar, reflow'u, düzlüğü ve DDIM ile eşdeğerliği açıklar, SD3'ün logit-normal zaman örneklemesini türetirsin.
- Projede Ders 3'teki MNIST VAE'sini dondurur, 16 boyutlu gizil uzayda hız ağını eğitir, gizil ölçek çarpanını ölçer, CFM ve rectified flow kayıplarını karşılaştırır, 1, 2, 4, 20 adımla örnekleyip FID ölçersin.
- Her konunun kodunu çalıştırır: 2B veride CFM ve Euler örnekleme, 1-, 2-, 3-rectified flow ile düzlük ölçümü ve gizil uzayda proje betiği; çıktıları kâğıttaki sayılarla karşılaştırırsın.

## Bu derste

- Konu 1: Flow matching türetmesi
- Konu 2: Rectified flow ve düz yollar
- Konu 3: Proje: Gizil uzayda flow matching ve rectified flow

## Konu 1: Flow matching türetmesi

### Önce hatırla

Önkoşul: Ders 6.1, Konu 5 ve Ders 6.3. Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 ([Ders 6.1, Konu 5](0005-normalizing-flow-degisken-degisimi.html)): Tersinir *f* ile *z* = *f*(*x*) olsun. `ln p_X (x)` nedir ve tam determinantın maliyeti nedir?

**Soru 2.** Soru 2 ([Ders 6.3](0011-sde-bakisi-olasilik-akisi-ode.html)): Olasılık akışı ODE'si nedir ve neyi korur?

**Soru 3 (Ders 6.3, bölüm 9).** *z* ∼ 𝒩(0, *I*) ve *A* ∈ ℝ*d*×*d* için 𝔼[*z*⊤*Az*] nedir?

### Neden gerekli

Ders 6.2-6.3'te difüzyonu bir gürültü ekleme süreci olarak kurduk. Üretim, bu sürecin tersiydi. Flow matching (Lipman ve ark. 2022) başka bir yoldan gelir: gürültüden veriye giden bir **hız alanı** öğrenir ve örneklemeyi bir ODE çözümü yapar. Üç sebeple önemlidir:

- **Eğitim benzetim gerektirmez (simulation-free).** Sürekli normalizing flow'u (CNF) olabilirlikle eğitmek her adımda ODE çözmeyi gerektirir (bölüm 3). Flow matching her adımda tek bir ağ çağrısı ve bir regresyon kaybıdır.
- **Yol serbesttir.** Gauss olasılık yollarının geniş bir ailesi kullanılabilir. Difüzyon yolları bu ailenin özel durumudur (bölüm 9). Yeni bir yol, yeni bir SDE kurmak demek değildir.
- **Düz yol seçilebilir.** Optimal taşıma (OT) yolu doğrudur ve hızı sabittir (bölüm 8). Bu, daha az adımla örnekleme için zemin hazırlar. Konu 2 (rectified flow) ve Konu 3 (proje) bunun üstüne kurulur; SD3 (Ders 6.5) aynı kayıpla eğitilir.

Bu dersin zor kısmı ispattır: neden *koşullu* hızlara regresyon, bilinmeyen *marjinal* hızı öğretir? Her adımı yazacağız ve 1B bir örnekte sayıyla doğrulayacağız.

### Sezgi

Her veri noktasını bir parçacık, bütün veri kümesini bir parçacık kalabalığı olarak düşün. Gürültü örneği *x*₀ ile veri örneği *x*₁ arasında bir yol çizeriz. Bir **hız alanı** *u*ₜ(*x*), uzayın her (*t*, *x*) noktasında parçacığın hangi hızla gideceğini söyler. Parçacıklar bu alanı izlerse kalabalığın yoğunluğu *p*ₜ zamanla değişir. Yoğunluk, bir akışkandaki kütle gibi davranır: kütle yok olmaz, yalnız yer değiştirir. Bu, **süreklilik denklemidir**.

Zorluk: istediğimiz *p*ₜ ve ona uyan *u*ₜ tüm veri kümesine bağlıdır; kapalı biçimde bilmiyoruz. Çözüm tek bir veri noktası *x*₁ için yolu kurmaktır. Bu **koşullu** yol basittir: gürültüden *x*₁'e küçülen bir Gauss. Koşullu hızı kapalı biçimde yazarız. Sonra bir ağı bu koşullu hızlara regresyonla eğitiriz. Aynı (*t*, *x*) noktasına farklı *x*₁'lerden gelen farklı hedefler düşer. En küçük kareler bu hedeflerin *ortalamasını* öğrenir. Ortalama, o noktaya hangi *x*₁'in ne olasılıkla ait olduğuyla (sonsal) ağırlıklıdır. Bu ortalama tam da marjinal hızdır. Şekil 1 bunu iki veri noktası ile gösterir.

![Koşullu yollar ve marjinal hız: iki veri noktası, bir ara nokta](gorsel/k1-sek-01.png)

*Şekil 1. Veri {+1, −1}, OT yolu, *σ*ₘᵢₙ = 0. Çizgi: koşullu ortalama *μ*ₜ = *tx*₁. Bant: *μ*ₜ ± *σ*ₜ, *σ*ₜ = 1 − *t*. Bantlar kesişir: *P* noktası iki veriden de gelebilir. Oklar *P*'de koşullu hızları (mavi, turuncu) ve marjinal hızı (siyah) gösterir; ok uzunluğu hızla orantılıdır (zaman ekseni ölçeği 0,12 birim). Marjinal hız, koşullu hızların sonsal ağırlıklı ortalamasıdır: 0,731·1,5 + 0,269·(−2,5) = 0,424.*

İkinci sezgi: zaman kuralı. Bu derste ***t* = 0 gürültü, *t* = 1 veridir** (Lipman ve ark. 2022; Liu ve ark. 2022; Flow Matching Guide). Şekil 2 kaynaklar arasındaki eşlemeyi gösterir. Dersler arası karışıklığın çoğu buradan gelir.

![Zaman yönü: dört kaynağın karşılaştırması](gorsel/k1-sek-02.png)

*Şekil 2. Üç yazımın zaman kuralı. Rectified Flow (2209.03003, denklem (1)) bu dersle aynıdır: *X*₀ gürültü, *X*₁ veri. SD3 (2403.03206, denklem (13)) *t*'yi ters çevirir: `t_SD3 = 1 − t`. Difüzyon zamanı *s* için Lipman'ın (18) denklemi *α*₁₋ₜ yazar: *s* = 1 − *t*. Dersin geri kalanında yalnız *t* kullanılır.*

### Matematik: adım adım

**Gösterim.** *x* ∈ ℝ*d*; *t* ∈ [0, 1]. Kaynak (gürültü) dağılımı *p* = 𝒩(0, *I*), veri dağılımı *q*. Marjinal olasılık yolu *p*ₜ (*p*₀ = *p*, *p*₁ ≈ *q*). **Akış** *ψ*ₜ, **hedef hız alanı** *u*ₜ, **model** `v_θ (x, t)`. Koşullu nesneler *p*ₜ(*x*|*x*₁), *u*ₜ(*x*|*x*₁), *ψ*ₜ(*x*|*x*₁). Kaynaklarla eşleme:

- Flow Matching Guide (FMG, 2412.06264): akış *ψ*ₜ, hedef *u*ₜ, model `u_t^θ`. Bu derste `u_t^θ` yerine `v_θ` yazıyoruz.
- Lipman ve ark. (2210.02747): model *v*ₜ, hedef *u*ₜ, marjinal akış *ϕ*ₜ, *koşullu* akış *ψ*ₜ. Biz marjinal akışa *ψ*ₜ diyoruz (FMG gibi); makalenin *ϕ*ₜ'si bizim *ψ*ₜ'dir.
- MIT 6.S184 notları aynı zaman kuralını kullanır (*t* = 0 gürültü). Veriye *z*, yola *p**t*(*x*|*z*) = 𝒩(α*t**z*, β*t*2*I*) der; *α*ₜ bizim *μ*ₜ'nin *x*₁ katsayısı, *β*ₜ = *σ*ₜ. Koşullu hız (*α̇*ₜ − (*β̇*ₜ/*β*ₜ)*α*ₜ)*z* + (*β̇*ₜ/*β*ₜ)*x* olur; Teorem 3 (15) ile aynıdır.

Vektör alanının diverjansı div(*w*) = Σᵢ₌₁ᵈ ∂*w*ᵢ/∂*x*ᵢ = tr∂ₓ*w* (iz). Skaler için div(*p* *w*) = ∇*p*·*w* + *p* div(*w*) (çarpım kuralı).

#### 1. Hız alanı, akış ve olasılık yolu

Bir hız alanı *u*:[0, 1]×ℝ*d* → ℝ*d* verilsin. **Akış** *ψ*ₜ(*x*), başlangıcı *x* olan ODE'nin *t* anındaki çözümüdür:

![Formül: \frac{d}{dt}\psi_t(x) = u_t(\psi_t(x)), \qquad \psi_0(x) = x \qquad \text{(FMG (3.19); Lipman (1)-(2))}](gorsel/k1-form-01.png)

*u* sürekli türevlenebilir ve yerel Lipschitz ise çözüm vardır ve tektir (FMG Teorem 1; Picard-Lindelöf). Her *t* için *ψ*ₜ tersinir ve türevlenebilirdir (diffeomorfizm). Zaman *t* anındaki *ψ*ₜ, noktaları taşıyan bir harita; *t* arttıkça nokta yörüngesini çizer.

**Akıştan hıza dönüş.** *ψ*ₜ bilinsin; *u* bulmak istiyoruz. ODE'yi *x*′ = *ψ*ₜ⁻¹(*x*) noktasında yaz: *ψ̇*ₜ(*x*′) = *u*ₜ(*ψ*ₜ(*x*′)). *ψ*ₜ(*x*′) = *x* olduğundan

![Formül: u_t(x) = \dot\psi_t\big(\psi_t^{-1}(x)\big) \qquad \text{(FMG (3.20))}](gorsel/k1-form-02.png)

Bu bağıntı bölüm 7'de Gauss yolunun hızını bulmanın anahtarıdır. Kısacası: hız ile akış aynı nesnenin iki yazımıdır.

**Olasılık yolu.** *X*₀ ∼ *p* ise *X*ₜ = *ψ*ₜ(*X*₀) bir rastgele değişkendir ve yoğunluğu *p*ₜ'dir. Bu, itme (push-forward) işlemidir:

![Formül: p_t = [\psi_t]_* p, \qquad [\psi_t]_*p(x) = p\big(\psi_t^{-1}(x)\big)\,\Big|\det \frac{\partial \psi_t^{-1}}{\partial x}(x)\Big| \qquad \text{(Lipman (3)-(4); FMG (3.23))}](gorsel/k1-form-03.png)

Bu, Ders 6.1, Konu 5'in değişken değişimi formülüdür. *u*ₜ için *X*ₜ ∼ *p*ₜ (tüm *t*) ise **u*ₜ, *p*ₜ'yi üretir (generates)* denir (FMG (3.24)). Örnekleme: *X*₀ ∼ *p* çek, ODE'yi *t* = 1'e kadar çöz; *X*₁ ∼ *p*₁ ≈ *q*. En basit çözücü Euler adımıdır: *X*ₜ₊ₕ = *X*ₜ + *h* *u*ₜ(*X*ₜ) (FMG (3.21)).

#### 2. Süreklilik denklemi: kütle korunumu

**Teorem.** *u*ₜ, *p*ₜ'yi üretiyorsa (ve düzgünlük koşulları sağlanıyorsa) şu denklem geçerlidir:

![Formül: \frac{\partial}{\partial t}p_t(x) + \mathrm{div}\big(p_t(x)\,u_t(x)\big) = 0 \qquad \text{(Lipman (26); FMG (3.25))}](gorsel/k1-form-04.png)

**Fiziksel anlam.** Küçük bir bölge *D* ⊂ ℝ*d* al. İçindeki olasılık kütlesi `∫_D p_tdx`'tir. Bölgeye giren ya da çıkan kütle yalnız sınırdan geçer. Birim zamanda sınırdan geçen kütle akısı (flux) *j*ₜ = *p*ₜ*u*ₜ'dir. Sapma teoremine (divergence theorem) göre

![Formül: \frac{d}{dt}\int_D p_t\,dx = -\int_{\partial D}\langle p_t u_t, n\rangle\,ds = -\int_D \mathrm{div}(p_tu_t)\,dx \qquad \text{(FMG (3.29))}](gorsel/k1-form-05.png)

burada *n* dışa bakan birim normaldir. Her *D* için geçerli olduğundan, integrand eşit olmak zorundadır; denklem çıkar.

**İspat (akıştan, adım adım).** Bu yol, kütle korunumunun hız alanından nasıl çıktığını gösterir. φ:ℝ*d* → ℝ sonsuz türevlenebilir ve kompakt taşıyıcılı (dışarıda sıfır) bir sınama (test) fonksiyonu olsun.

![Türetme kartı: 2. Süreklilik denklemi: kütle korunumu](gorsel/k1-tur-01.png)

*Türetme kartı: Süreklilik denklemi: kütle korunumu (adımlar numaralı).*

**Karşıt yön.** (*u*ₜ, *p*ₜ) süreklilik denklemini sağlıyorsa *u*ₜ, *p*ₜ'yi üretir. Bu, yerel Lipschitz ve integrallenebilirlik `\int_0^1\int‖u_t‖p_t dx dt< ∞` altında FMG Teorem 2'dir (kütle korunumu formülü; Villani 2009). Biz kanıtını yeniden yazmıyoruz; denklem "gerek ve yeter" koşuldur (Lipman Ek B). Bu dersin ispatlarında yalnız şu kullanılır: süreklilik denklemi sağlanıyorsa üretim vardır.

#### 3. Anlık değişken değişimi, Hutchinson ve olabilirlik maliyeti

Akış boyunca log-yoğunluk nasıl değişir? *x*ₜ = *ψ*ₜ(*x*₀) yörüngesi üzerinde ln *p*ₜ(*x*ₜ)'yi zamana göre türet.

![Türetme kartı: 3. Anlık değişken değişimi, Hutchinson ve olabilirlik maliyeti](gorsel/k1-tur-02.png)

*Türetme kartı: Anlık değişken değişimi, Hutchinson ve olabilirlik maliyeti (adımlar numaralı).*

*t* = 0'dan 1'e integre et:

![Formül: \frac{d}{dt}\ln p_t(\psi_t(x)) = -\mathrm{div}(u_t)(\psi_t(x)), \qquad \ln p_1(\psi_1(x)) = \ln p_0(x) - \int_0^1 \mathrm{div}(u_t)(\psi_t(x))\,dt \quad \text{(FMG (3.30)-(3.31); Lipman (27))}](gorsel/k1-form-06.png)

Sezgi: div *u* < 0 ise akış noktaları sıkıştırır, yoğunluk artar; div *u* > 0 ise açar, yoğunluk azalır. div *u* hacmin göreli değişim hızıdır.

**Verilen bir *x*₁'in olabilirliği.** Bir veri noktası *x*₁ için *p*₁(*x*₁) isteniyor. Akışı *geriye* çöz: *τ* = 1 − *t* alarak `ẋ = −u_(1−τ) (x)`, başlangıç *x*(0) = *x*₁; ilerlerken *c* = ∫ div *u* *dt*'yi biriktir (Lipman (28)-(33)). Sonunda *x*(1) = *x*₀ ve

![Formül: \ln p_1(x_1) = \ln p_0(x_0) - \int_0^1\mathrm{div}(u_t)(x_t)\,dt](gorsel/k1-form-07.png)

**Hutchinson iz kestiricisi.** div(*u*ₜ) = tr *J*, *J* = ∂*x**u**t* ∈ ℝ*d*×*d*. Tam iz için *d* geri geçiş gerekir (her köşegen elemanı için bir vektör-Jacobian çarpımı, VJP). Hutchinson'a göre *z* rastgele ve 𝔼[*zz*⊤] = *I* ise

![Formül: \mathbb E\big[z^\top J z\big] = \mathbb E\big[\mathrm{tr}(Jzz^\top)\big] = \mathrm{tr}\big(J\,\mathbb E[zz^\top]\big) = \mathrm{tr}\,J \qquad \text{(Lipman (34); FMG (3.32))}](gorsel/k1-form-08.png)

Bir VJP *z*ᵀ*J* satırını bir geri geçişle verir; sonra ·*z* ile iz kestirimi çıkar. Maliyet: tam iz *d* geri geçiş, Hutchinson probu başına 1 geri geçiş. ln *p*₁ integralden doğrusal girdiği için (iz integralin içinde) ve *z* yörünge boyunca sabit tutulduğundan ln *p*₁ tahmini yansızdır (Lipman Ek C): *z* yörüngeyi değiştirmez, yalnız *c*'yi etkiler.

**Varyans.** Kestirici *t̂* = *z*ᵀ*Jz*. *S* = (*J* + *J*ᵀ)/2 simetrik kısımdır; *z*ᵀ*Jz* = *z*ᵀ*Sz* (antisimetrik kısım sıfır verir). *S* = *Q*Λ*Q*ᵀ (spektral teorem, Ders 6.1, Konu 2).

![Türetme kartı: 3. Anlık değişken değişimi, Hutchinson ve olabilirlik maliyeti](gorsel/k1-tur-03.png)

*Türetme kartı: Anlık değişken değişimi, Hutchinson ve olabilirlik maliyeti (adımlar numaralı).*

**Maliyet özeti.** CNF'i olabilirlikle eğitmek: her adım için ODE'yi ileri ve geri çöz (yüzlerce ağ çağrısı, her çağrıda iz); bu, Lipman'ın girişinde "pahalı sayısal ODE benzetimleri" dediği yüktür. Flow matching ise tek ağ çağrısı ve bir regresyon kaybıdır. Sayılar kod bölüm 11'de (RK4, 100 adım: örnek başına 400 ağ çağrısı, CFM adımı: 1).

#### 4. Koşullu yol, marjinal yol ve marjinal hız

Her *x*₁ için bir **koşullu olasılık yolu** *p*ₜ(*x*|*x*₁) seç: *p*0(*x*|*x*1) = *p*(*x*) = 𝒩(*x*|0, *I*) ve *p*₁(*x*|*x*₁), *x*₁ çevresinde yoğunlaşmış bir dağılım (Lipman §3.1). Veri üzerinden ortalamak **marjinal yolu** verir:

![Formül: p_t(x) = \int p_t(x|x_1)\,q(x_1)\,dx_1 \qquad \text{(Lipman (6))}, \qquad p_1(x) = \int p_1(x|x_1)q(x_1)\,dx_1 \approx q(x) \quad \text{(7)}](gorsel/k1-form-09.png)

*u*ₜ(·|*x*₁), *p*ₜ(·|*x*₁)'yi üreten bir **koşullu hız** olsun. **Marjinal hız** onların sonsal ağırlıklı ortalamasıdır:

![Formül: u_t(x) = \int u_t(x|x_1)\,\frac{p_t(x|x_1)\,q(x_1)}{p_t(x)}\,dx_1 = \int u_t(x|x_1)\,p_{1|t}(x_1|x)\,dx_1 = \mathbb E\big[u_t(X_t|X_1)\,\big|\,X_t=x\big] \quad \text{(Lipman (8); FMG (4.8)-(4.10))}](gorsel/k1-form-10.png)

Burada Bayes kuralı `p_(1|t) (x_1|x) = p_t (x|x_1)q(x_1)/p_t (x)` (FMG (4.9)): *x*'i *t* anında gören biri için *x*₁'in sonsal olasılığı. Dolayısıyla *u*ₜ(*x*), *u*ₜ(*X*ₜ|*X*₁)'in *X*ₜ = *x* verildiğinde *en küçük kareler yaklaşımıdır*.

**Teorem 1** (Lipman Teorem 1; FMG Teorem 3, marjinalleştirme hilesi). Marjinal hız *u*ₜ, marjinal yol *p*ₜ'yi üretir. **İspat.** Süreklilik denklemini doğrularız (bölüm 2'ye göre yeter koşuldur):

![Türetme kartı: 4. Koşullu yol, marjinal yol ve marjinal hız](gorsel/k1-tur-04.png)

*Türetme kartı: Koşullu yol, marjinal yol ve marjinal hız (adımlar numaralı).*

Sayısal doğrulama (kod bölüm 2 ve 3): 1B iki noktalı veride kalıntı 3,6·10⁻¹⁵; hız alanını örnekleyen RK4 akışı *p*ₜ'yi KS ölçüsüyle 0,0015'e (eşik 0,0030) tutturur. Koşullu hızları *önsel* ağırlıkla ortalarsak kalıntı 6,65 ve *t* = 0,9'da KS 0,5 çıkar: sonsal ağırlık şarttır.

**Kapalı biçimli bir bakış (OT, *σ*ₘᵢₙ = 0).** Koşullu hız *u*ₜ(*x*|*x*₁) = (*x*₁ − *x*)/(1 − *t*), *x*₁'de doğrusaldır. Ortalama alınca *u**t*(*x*) = (𝔼[*X*1|*X**t* = *x*] − *x*)/(1 − *t*). Yani hız ile "veriyi tahmin et" (denoiser, Ders 6.2, Konu 3) aynı bilgiyi taşır. İki noktalı {±1} veride sonsal ağırlıklar *σ*(*L*), *σ*(−*L*) ve *L* = 2*xt*/(1 − *t*)² olduğundan 𝔼[*X*1|*x*] = σ(*L*) − σ(−*L*) = tanh(*L*/2) = tanh(*xt*/(1 − *t*)2). Böylece *u*ₜ(*x*) = (tanh(*xt*/(1 − *t*)²) − *x*)/(1 − *t*) (kodda `u_marj`).

#### 5. FM kaybı ve neden hesaplanamaz

Hedef: `v_θ`'yı *u*ₜ'ye yaklaştırmak. **FM kaybı**:

![Formül: \mathcal L_{FM}(\theta) = \mathbb E_{t\sim U[0,1],\,x\sim p_t}\,\|v_\theta(x,t) - u_t(x)\|^2 \qquad \text{(Lipman (5); FMG (4.22))}](gorsel/k1-form-11.png)

Kayıp sıfır olursa `v_θ = u_t` olur ve CNF *p*ₜ'yi üretir (Teorem 1). Ama *u*ₜ(*x*) bir integraldir (bölüm 4): her *x* için bütün veri kümesi üzerinde ∫ *u*ₜ(*x*|*x*₁)*p*ₜ(*x*|*x*₁)*q*(*x*₁)*dx*₁/*p*ₜ(*x*) gerekir. Hem *p*ₜ'yi hem *u*ₜ'yi kapalı biçimde bilmiyoruz. Bu yüzden ℒ*FM* pratikte hesaplanamaz.

#### 6. Teorem 2: koşullu FM'nin gradyanı FM'ninkine eşittir

**CFM kaybı** yalnız koşullu hıza bakar:

![Formül: \mathcal L_{CFM}(\theta) = \mathbb E_{t,\,q(x_1),\,p_t(x|x_1)}\,\|v_\theta(x,t) - u_t(x|x_1)\|^2 \qquad \text{(Lipman (9); FMG (4.23))}](gorsel/k1-form-12.png)

Örnekleme kolay: *t*, *x*₁ çek; *x* ∼ *p*ₜ(*x*|*x*₁) çek; hedef kapalı biçimdedir. **Teorem 2** (Lipman Teorem 2; FMG Teorem 4): *p*ₜ(*x*) > 0 olmak üzere ℒ*CFM* ve ℒ*FM* yalnız *θ*'dan bağımsız bir sabitle ayrılır; bu yüzden ∇θℒ*FM* = ∇θℒ*CFM*.

**İspat.** İki kaybın karesini aç: ‖*v* − *u*‖² = ‖*v*‖² − 2⟨*v*, *u*⟩ + ‖*u*‖².

![Türetme kartı: 6. Teorem 2: koşullu FM'nin gradyanı FM'ninkine eşittir](gorsel/k1-tur-05.png)

*Türetme kartı: Teorem 2: koşullu FM'nin gradyanı FM'ninkine eşittir (adımlar numaralı).*

**Sabit pozitiftir.** Jensen eşitsizliği (ya da Pisagor): ‖*u**t*(*x*)‖2 = ‖𝔼[*u**t*(*X**t*|*X*1)|*X**t* = *x*]‖2 ≤ 𝔼[‖*u**t*(*X**t*|*X*1)‖2|*X**t* = *x*]. Ortalaması alınınca *C* ≥ 0. Eşitlik yalnız *u*ₜ(*x*|*x*₁), verilen *x* için *x*₁'den bağımsızsa olur. Sonuç: ℒ*FM*'in en küçük değeri 0'dır; ℒ*CFM*'in en küçük değeri *C* > 0'dır ve eğitim kaybı *C*'nin altına *inmez* (hata 2).

**Aynı sonuç, ikinci yol.** *Y* = *u*ₜ(*X*ₜ|*X*₁), *X* = *X*ₜ olsun. Her *g* için 𝔼‖*Y* − *g*(*X*)‖2 = 𝔼‖*Y* − 𝔼[*Y*|*X*]‖2 + 𝔼‖𝔼[*Y*|*X*] − *g*(*X*)‖2; çapraz terim 𝔼[⟨*Y* − 𝔼[*Y*|*X*],  𝔼[*Y*|*X*] − *g*(*X*)⟩] kule özelliğiyle (tower property) sıfırdır. İlk terim *g*'ye bağlı değil, ikincisi ℒ*FM*'dir. Demek ki ℒ*CFM*'in minimize edicisi *g*⋆(*x*) = 𝔼[*Y*|*X* = *x*] = *u**t*(*x*) (FMG (4.34), Önerme 1). Ağ, gürültülü hedeflerin koşullu ortalamasını öğrenir.

#### 7. Gauss koşullu yol ve koşullu hız (Teorem 3)

Koşullu yol olarak Gauss ailesini seç:

![Formül: p_t(x|x_1)=\mathcal N\big(x\,\big|\,\mu_t(x_1),\,\sigma_t(x_1)^2I\big) \qquad \text{(Lipman (10))}](gorsel/k1-form-13.png)

Sınır koşulları: *μ*₀ = 0, *σ*₀ = 1 (her yol aynı 𝒩(0, *I*)'den başlar), *μ*₁ = *x*₁, *σ*₁ = *σ*ₘᵢₙ (küçük). Bu yolu üreten sonsuz çok hız alanı vardır (sürekliliğe bir diverjanssız alan eklenebilir). En basit olanı seç: **afin akış**

![Formül: \psi_t(x) = \sigma_t(x_1)\,x + \mu_t(x_1) \qquad \text{(Lipman (11))}](gorsel/k1-form-14.png)

*x* ∼ 𝒩(0, *I*) ise *ψ*ₜ(*x*), ortalaması *μ*ₜ ve kovaryansı *σ*ₜ²*I* olan Gauss'tur (afin dönüşüm). Yani `[ψ_t]*p = p_t (·|x_1)` (Lipman (12)).

**Teorem 3.** *ψ*ₜ'yi üreten tek hız alanı

![Formül: u_t(x|x_1) = \frac{\dot\sigma_t(x_1)}{\sigma_t(x_1)}\big(x-\mu_t(x_1)\big) + \dot\mu_t(x_1) \qquad \text{(Lipman (15))}](gorsel/k1-form-15.png)

*ḟ* = *df*/*dt*. **İspat** (Lipman Ek A).

![Türetme kartı: 7. Gauss koşullu yol ve koşullu hız (Teorem 3)](gorsel/k1-tur-06.png)

*Türetme kartı: Gauss koşullu yol ve koşullu hız (Teorem 3) (adımlar numaralı).*

Ters yönde, bu hız alanı akış *ψ*ₜ'yi üretir ve süreklilik denklemi gerekir: bölüm 2. Koşullu kayıp *x* = *ψ*ₜ(*x*₀), *x*0 ∼ 𝒩(0, *I*) ile yeniden parametrelenir. Hız hedefi *u*ₜ(*ψ*ₜ(*x*₀)|*x*₁) = *ψ̇*ₜ(*x*₀) olur (adım 3):

![Formül: \mathcal L_{CFM}(\theta) = \mathbb E_{t,\,q(x_1),\,p(x_0)}\,\big\|v_\theta(\psi_t(x_0),t) - \dot\psi_t(x_0)\big\|^2 \qquad \text{(Lipman (14))}](gorsel/k1-form-16.png)

Bu biçimde *σ*ₜ'ye bölme yoktur; sayısal olarak kararlıdır (hata 5).

#### 8. Optimal taşıma (OT) yolu

Ortalama ve standart sapma zamanda doğrusal değişsin:

![Formül: \mu_t(x_1) = t\,x_1, \qquad \sigma_t = 1-(1-\sigma_{\min})\,t \qquad \text{(Lipman (20))}](gorsel/k1-form-17.png)

Sınırlar: *t* = 0'da *μ* = 0, *σ* = 1; *t* = 1'de *μ* = *x*₁, *σ* = *σ*ₘᵢₙ. Teorem 3'e koy: *σ̇*ₜ = −(1 − *σ*ₘᵢₙ), *μ̇*ₜ = *x*₁.

![Türetme kartı: 8. Optimal taşıma (OT) yolu](gorsel/k1-tur-07.png)

*Türetme kartı: Optimal taşıma (OT) yolu (adımlar numaralı).*

![Formül: u_t(x|x_1) = \frac{x_1 - (1-\sigma_{\min})\,x}{1-(1-\sigma_{\min})\,t} \qquad \text{(Lipman (21))}, \qquad \psi_t(x) = \big(1-(1-\sigma_{\min})t\big)x + t\,x_1 \quad \text{(22)}](gorsel/k1-form-18.png)

**Kayıp biçimi.** *x* = *ψ*ₜ(*x*₀) için pay: *x*₁ − (1 − *σ*ₘᵢₙ)*σ*ₜ*x*₀ − (1 − *σ*ₘᵢₙ)*t* *x*₁ = *σ*ₜ *x*₁ − (1 − *σ*ₘᵢₙ)*σ*ₜ *x*₀. *σ*ₜ sadeleşir:

![Formül: u_t(\psi_t(x_0)|x_1) = x_1 - (1-\sigma_{\min})\,x_0, \qquad \mathcal L_{CFM}(\theta) = \mathbb E\,\big\|v_\theta(\psi_t(x_0),t) - \big(x_1-(1-\sigma_{\min})x_0\big)\big\|^2 \quad \text{(Lipman (23))}](gorsel/k1-form-19.png)

Hedef *t*'den bağımsızdır: koşullu yörünge düz bir doğrudur ve sabit hızla gidilir (*ψ*ₜ(*x*₀), *t*'de doğrusal). *σ*ₘᵢₙ → 0 için *x*ₜ = (1 − *t*)*x*₀ + *tx*₁ ve hedef *x*₁ − *x*₀; bu, Rectified Flow'un kaybıdır (Konu 2). **OT optimalliği:** *ψ*ₜ, iki Gauss *p*₀(*x*|*x*₁) ve *p*₁(*x*|*x*₁) arasındaki Wasserstein-2 OT haritasının yer değiştirme enterpolasyonudur (McCann 1997, Örnek 1.7; Lipman §4.1). Biz bunu kanıtlamıyoruz; yalnız yukarıdaki doğrulukla kullanıyoruz.

**Uyarı.** Koşullu yörüngeler doğrudur. *Marjinal* yörüngeler genelde doğru değildir: farklı *x*₁'lerin yolları kesişir ve marjinal hız ortalamadır. Şekil 3 (sol) bunu 1B'de gösterir. Eğrilik ve düzeltme Konu 2'nin konusudur.

#### 9. Difüzyon yollarının özel durum olarak elde edilişi

Difüzyon modelleri bir *s* zamanında, *s* = 0 veri ve *s* = 1 gürültü olacak biçimde yazılır. Flow matching zamanı ters: *t* = 1 − *s*. Aynı Gauss ailesinde *μ*ₜ, *σ*ₜ'nin özel seçimleri difüzyon yollarını verir.

**VE (varyansı patlatan) yol.** *μ*ₜ = *x*₁, *σ*ₜ = *σ*₁₋ₜ; *σ*ₛ artan, *σ*₀ = 0 (Lipman (16)). *μ̇*ₜ = 0; *σ̇*ₜ = −*σ*′₁₋ₜ (zincir kuralı). Teorem 3:

![Formül: u_t(x|x_1) = -\frac{\sigma'_{1-t}}{\sigma_{1-t}}\,(x-x_1) \qquad \text{(Lipman (17))}](gorsel/k1-form-20.png)

**VP (varyansı koruyan) yol.** *T*(*s*) = ∫₀ˢ *β*(*r*) *dr*, `α_s = e^(−T(s)/2)`, *μ*ₜ = *α*₁₋ₜ*x*₁, *σ*ₜ = √(1 − *α*₁₋ₜ²) (Lipman (18)). Bu, Ders 6.2, Konu 1'deki *q*(*x**s*|*x*0) = 𝒩(α*s**x*0, (1 − α*s*2)*I*) çekirdeğidir (DDPM (4), *α*ₛ = √(*ᾱ*)). Türevler (*α*′ = *dα*ₛ/*ds*, *s* = 1 − *t*, *ds*/*dt* = −1):

![Türetme kartı: 9. Difüzyon yollarının özel durum olarak elde edilişi](gorsel/k1-tur-08.png)

*Türetme kartı: Difüzyon yollarının özel durum olarak elde edilişi (adımlar numaralı).*

**Olasılık akışı ile eşitlik.** *α*ₛ′ = −(1/2)*β*(*s*)*α*ₛ yerine koy: *u*ₜ(*x*|*x*₁) = (1/2)*β*(*s*) *α*ₛ (*x*₁ − *α*ₛ*x*)/(1 − *α*ₛ²). Öte yandan Song ve ark.'nın VP-SDE (*f* = −(1/2)*βx*, *g*² = *β*) için olasılık akışı (Ders 6.3, (13)): *dx*/*ds* = −(1/2)*β*[*x* + ∇ln *p*ₛ]. Koşullu yoğunluk *p**s*(*x*|*x*1) = 𝒩(α*s**x*1, (1 − α*s*2)*I*) için skor −(*x* − *α*ₛ*x*₁)/(1 − *α*ₛ²). Akış zamanı *t* = 1 − *s* işareti çevirir:

![Formül: \frac{dx}{dt} = \tfrac12\beta(s)\Big[x - \frac{x-\alpha_sx_1}{1-\alpha_s^2}\Big] = \tfrac12\beta(s)\,\frac{\alpha_sx_1-\alpha_s^2x}{1-\alpha_s^2} = \tfrac12\beta(s)\,\frac{\alpha_s(x_1-\alpha_sx)}{1-\alpha_s^2}](gorsel/k1-form-21.png)

İki ifade aynıdır. Flow matching, difüzyonun olasılık akışı koşullu hızını Gauss yollarının bir üyesi olarak içerir. Fark: eğitim hedefi skor ya da *ε* değildir; hız alanıdır ve yol serbesttir. İki not: (a) VP yolu sonlu zamanda tam 𝒩(0, *I*)'ye ulaşmaz (*β* ∈ [0,1; 20] için *α*₁ = 0,0066, *σ*₀ = 0,99998); (b) VP ve VE hızları *t* → 1'de 1/*σ*ₜ gibi büyür. OT yolunda hız sınırlıdır (*x*₁ − (1 − *σ*ₘᵢₙ)*x*₀).

#### 10. Örnekleme ve bir adımlı Euler neden başarısız olur

Euler: `x_(k+1) = x_k + h v_θ (x_k, t_k)`, *h* = 1/*N*, *t*ₖ = *kh*. *N* = 1 ise `x_1 = x_0 + v_θ (x_0, 0)`. *t* = 0'da *X*0 ∼ 𝒩(0, *I*) ile *X*₁ bağımsızdır (bağımsız eşleşme). Marjinal hız *u*0(*x*) = 𝔼[*X*1 − (1 − σmin)*X*0 | *X*0 = *x*] = 𝔼[*X*1] − (1 − σmin)*x*. Demek ki *x*1 = *x*0 + 𝔼[*X*1] − (1 − σmin)*x*0 = 𝔼[*X*1] + σmin*x*0. **Tek adım, bütün örnekleri verinin ortalamasına yığar.** Kod bölüm 9 bunu sayar. Çok adım, hız alanının yönünü zamanla düzeltir.

### Elle örnek: iki noktalı veri

Veri *q* = (1/2)*δ*₊₁ + (1/2)*δ*₋₁ (*d* = 1), OT yolu, *σ*ₘᵢₙ = 0. Koşullu yol *p**t*(*x*|*x*1) = 𝒩(*tx*1, (1 − *t*)2), koşullu hız *u*ₜ(*x*|*x*₁) = (*x*₁ − *x*)/(1 − *t*). *t* = 0,5 ve *x* = 0,25 noktasını her ara sayıyla hesaplayalım. On iki adımın hepsi kodla doğrulanır: adım 1-8 kod bölüm 1; adım 9 bölüm 2; adım 10 bölüm 4; adım 11 bölüm 5; adım 12 bölüm 6.

![Türetme kartı: ](gorsel/k1-tur-09.png)

*Türetme kartı:  (adımlar numaralı).*

![Veri {+1,-1} için marjinal alanın yörüngeleri ve marjinal hız eğrileri](gorsel/k1-sek-03.png)

*Şekil 3. Veri {+1, −1}. Sol: marjinal alanın yörüngeleri (21 başlangıç, *t* = 0,99'a kadar RK4). Yörüngeler birbirini kesmez (tek ODE) ama eğridir: ortada *x* ≈ 0 çizgisi dışında hepsi bir yana kıvrılır. Sağ: *u*ₜ(*x*) = (tanh(*xt*/(1 − *t*)²) − *x*)/(1 − *t*). *t* büyüdükçe sıfır noktasında dikleşir: oraya gelen yörünge hangi tarafa gideceğine karar verir. *x* = 0 yörüngesi (ölçüsü sıfır) ortada kalır.*

### Kod

Dosya: `asama-6/kod/0016_flow_matching.py`. Yalnız CPU; GPU kilidi gerekmez. Ders 6.1, Konu 5'teki `iki_ay` ve `aylara_uzaklik` içe aktarılır (yeniden yazılmadı). On iki bölüm: (1) elle örnek; (2) süreklilik denklemi kalıntısı; (3) hız alanı akışı ve KS ölçüsü; (4) anlık değişken değişimi; (5) Hutchinson; (6) Gauss koşullu hız (OT, VE, VP); (7) CFM ve FM gradyanı kuadratürle; (8) iki ayda CFM eğitimi; (9) Euler adım taraması; (10) ara *t*'lerde marjinal yol; (11) olabilirlik; (12) tam iz ve Hutchinson maliyeti. Tohum sabit; toplam süre yaklaşık 1 dakika. Çıktıdaki ondalık ayracı noktadır (Python); metinde virgül kullanıyoruz.

Çalıştırma:

```
asama-5/.venv-gpu/Scripts/python.exe -X utf8 asama-6/kod/0016_flow_matching.py > asama-6/kod/cikti/0016_cikti.txt
```

#### Başlangıç: RK4 ve 1B veri tanımları

```
def rk4(f, x, t0, t1, n):
    """Sabit adımlı dördüncü mertebe Runge-Kutta; f(t, x) -> dx/dt."""
    h = (t1 - t0) / n
    t = t0
    for _ in range(n):
        k1 = f(t, x)
        k2 = f(t + h / 2, x + h / 2 * k1)
        k3 = f(t + h / 2, x + h / 2 * k2)
        k4 = f(t + h, x + h * k3)
        x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        t += h
    return x
```

```
A = torch.tensor([1.0, -1.0], dtype=D)


def npdf(x, m, s):
    return torch.exp(-0.5 * ((x - m) / s) ** 2) / (s * SQ2PI)


def p_marj(t, x):
    """p_t(x) = 1/2 sum_i N(x; t a_i, (1-t)^2)  (OT yolu, sigma_min = 0)."""
    s = 1 - t
    return 0.5 * (npdf(x, t * A[0], s) + npdf(x, t * A[1], s))


def u_kos(t, x, a):
    """Koşullu hız u_t(x|a) = (a - x)/(1 - t)  (Lipman (21), sigma_min = 0)."""
    return (a - x) / (1 - t)


def u_marj(t, x):
    """Marjinal hız: koşullu hızların sonsal ortalaması = (tanh(x t/(1-t)^2) - x)/(1-t)."""
    return (torch.tanh(x * t / (1 - t) ** 2) - x) / (1 - t)
```

#### 1. Elle örnek

Kod, *t* = 0,5, *x* = 0,25 noktasında yukarıdaki sekiz adımı hesaplar.

```
1. Elle örnek: veri {+1, -1}, OT yolu (sigma_min = 0), t = 0,5, x = 0,25
======================================================================
sigma_t = 0.5; bileşen ortalamaları = +0.5 ve -0.5
N(x; +0,5; 0,5^2) = 0.704131   N(x; -0,5; 0,5^2) = 0.259035
p_t(x) = 0.481583   (p_marj ile: 0.481583)
sonsal ağırlıklar p(x1=+1|x) = 0.731059   p(x1=-1|x) = 0.268941   toplam = 1.000000
log oran = 1.000000  (2 x t a / sigma^2 = 1.000000)
koşullu hızlar u(x|+1) = 1.500000   u(x|-1) = -2.500000
marjinal hız u_t(x) = 0.731059 * 1.500000 + 0.268941 * -2.500000 = 0.424234
kapalı biçim (tanh(0,5) - 0,25)/0,5 = 0.424234   tanh(0,5) = 0.462117
önsel ağırlıklı (yanlış) ortalama 0,5 c1 + 0,5 c2 = -0.500000
```

#### 2-3. Süreklilik denklemi ve akışın *p*ₜ'yi üretmesi

Kalıntı ∂ₜ*p* + ∂ₓ(*pu*) otomatik türevle alınır. Sonra 200000 gürültü örneği hız alanıyla akıtılır (RK4, *t* = 0,25; 0,5; 0,9) ve Kolmogorov-Smirnov uzaklığı (KS) *p*ₜ'nin kapalı dağılım fonksiyonuyla ölçülür. Karşılaştırma alanı: koşullu hızların önsel ağırlıklı ortalaması −*x*/(1 − *t*).

```
def kalinti(uf):
    ts, xs = torch.meshgrid(torch.tensor([0.1, 0.3, 0.5, 0.7, 0.9], dtype=D),
                            torch.tensor([-1.2, -0.4, 0.25, 0.9, 1.5], dtype=D), indexing="ij")
    ts, xs = ts.reshape(-1).requires_grad_(True), xs.reshape(-1).requires_grad_(True)
    p = p_marj(ts, xs)
    dp_dt = torch.autograd.grad(p.sum(), ts, retain_graph=True)[0]
    akis = p * uf(ts, xs)
    dj_dx = torch.autograd.grad(akis.sum(), xs)[0]
    return (dp_dt + dj_dx).detach(), dp_dt.detach(), ts.detach(), xs.detach()


k, dpdt, ts, xs = kalinti(u_marj)
print(f"marjinal hız (sonsal ağırlıklı): en büyük |kalıntı| = {k.abs().max():.2e}   en büyük |dp/dt| = {dpdt.abs().max():.4f}")
for i in (7, 12, 17):
    print(f"  t = {ts[i]:.1f}  x = {xs[i]:+.2f}  dp/dt = {dpdt[i]:+.6f}  d(pu)/dx = {k[i] - dpdt[i]:+.6f}  toplam = {k[i]:+.1e}")
```

```
2. Süreklilik denklemi: dp/dt + d(p u)/dx = 0 (otomatik türev)
======================================================================
marjinal hız (sonsal ağırlıklı): en büyük |kalıntı| = 3.55e-15   en büyük |dp/dt| = 19.9471
  t = 0.3  x = +0.25  dp/dt = +0.254468  d(pu)/dx = -0.254468  toplam = -5.6e-17
  t = 0.5  x = +0.25  dp/dt = -0.536314  d(pu)/dx = +0.536314  toplam = -1.1e-16
  t = 0.7  x = +0.25  dp/dt = -2.158336  d(pu)/dx = +2.158336  toplam = -4.4e-16
önsel ağırlıklı alan -x/(1-t): en büyük |kalıntı| = 6.6478

======================================================================
3. Marjinal hızın akışı p_t'yi üretir (RK4, 200000 örnek, KS ölçüsü)
======================================================================
KS 5% eşiği 1,36/sqrt(n) = 0.0030
t = 0.25: KS(marjinal alan akışı, p_t) = 0.0015   KS(önsel ağırlıklı alan akışı, p_t) = 0.0136
t = 0.5: KS(marjinal alan akışı, p_t) = 0.0015   KS(önsel ağırlıklı alan akışı, p_t) = 0.1035
t = 0.9: KS(marjinal alan akışı, p_t) = 0.0015   KS(önsel ağırlıklı alan akışı, p_t) = 0.5000
```

Sonsal ağırlıklı alanda kalıntı 3,55·10⁻¹⁵ (makine hatası); önsel ağırlıklıda 6,65. KS 0,0015, 5% eşiğinin (0,0030) yarısı: hız alanı akışı *p*ₜ'yi tutturuyor. Yanlış alanda *t* = 0,9'da KS 0,5: bütün kütle sıfıra yığılıyor (*x*ₜ = *x*₀(1 − *t*)).

#### 4-6. Anlık değişken değişimi, Hutchinson, Gauss koşullu hız

Bölüm 4: artırılmış ODE (*x*, ln *p*) RK4 ile akıtılır; sonuç ln *p*ₜ(*x*ₜ) kapalı biçimiyle karşılaştırılır (fark 2·10⁻¹⁰). Bölüm 5: Gauss ve Rademacher probların ortalama ve varyansı kuramla karşılaştırılır; ayrıca elle örnekteki 2×2 matris. Bölüm 6: Teorem 3'ün *u*ₜ alanı OT, VE, VP yolları için başlangıç *ψ*₀(*x*₀)'dan RK4 ile akıtılır ve *ψ*ₜ(*x*₀) = *σ*ₜ*x*₀ + *μ*ₜ ile kıyaslanır. Türevler *σ̇*, *μ̇* otomatik alınır.

```
def yol_ot(t, x1):
    return t * x1, 1 - (1 - SMIN_OT) * t


def yol_ve(t, x1):
    s = 1 - t
    return x1 + 0 * t, VMIN * (VMAX / VMIN) ** s


def yol_vp(t, x1):
    a = alfa_vp(1 - t)
    return a * x1, torch.sqrt(1 - a ** 2)


def u_gauss(yol, t, x, x1):
    """Denklem (15): u = sigma'/sigma (x - mu) + mu'; türevler otomatik."""
    t = torch.as_tensor(t, dtype=D)
    mu, sg = yol(t, x1)
    dsg = torch.autograd.functional.jacobian(lambda tt: yol(tt, x1)[1], t)
    dmu = torch.autograd.functional.jacobian(lambda tt: yol(tt, x1)[0], t)
    return dsg / sg * (x - mu) + dmu
```

```
4. Anlık değişken değişimi: d/dt ln p_t(psi_t(x0)) = -div u_t (1B)
======================================================================
t = 0.5: x_t = [-1.0569 -0.322   0.5433  0.8741]
   ln p_0 - integral div = [-1.524688 -0.738718 -0.814919 -1.169053]
   ln p_t(x_t) (kapalı)  = [-1.524688 -0.738718 -0.814919 -1.169053]   en büyük fark = 1.32e-12
t = 0.9: x_t = [-1.0109 -0.8507  0.904   0.9738]
   ln p_0 - integral div = [0.075041 0.568748 0.689687 0.417891]
   ln p_t(x_t) (kapalı)  = [0.075041 0.568748 0.689687 0.417891]   en büyük fark = 2.17e-10
div u_t(x) at t=0,5, x=0,25: 1.145791   (kapalı: (t/(1-t)^2 sech^2(0,5) - 1)/(1-t) = 1.145791)

======================================================================
5. Hutchinson iz kestiricisi: E[z^T M z] = tr M
======================================================================
tr M = 3.802008   ||S||_F^2 = 18.722613   sum S_ii^2 = 6.495021   (S = (M + M^T)/2)
Gauss z:      ortalama 3.8030   varyans 37.5360   kuram 2||S||_F^2 = 37.4452
Rademacher z: ortalama 3.8027   varyans 24.4485   kuram 2(||S||_F^2 - sum S_ii^2) = 24.4552
elle örnek A = [[1,2],[3,4]], tr A = 5: z^T A z (4 Rademacher z) = [10.0, 0.0, 0.0, 10.0]   ortalama 5.0   varyans 25.0
  ||S||_F^2 = 29.50   sum S_ii^2 = 17.0   2(||S||_F^2 - sum S_ii^2) = 25.0   Gauss kuramı 2||S||_F^2 = 59.0

======================================================================
6. Gauss koşullu hız (Teorem 3, denklem (15)): OT, VE, VP
======================================================================
 yol  t_son   en büyük |ODE(u) - psi_t|
  OT    0.9                    1.91e-14
  VE    0.9                    2.72e-10
  VP    0.9                    3.83e-10
VP: alpha(s=1) = 0.006572, sigma_0 = 0.999978  (t = 0'da tam N(0,I) değil)
VP: en büyük |u (15) - 1/2 beta (x + skor)| = 1.78e-15
OT t = 0.1: en büyük |u(psi_t(x0)|x1) - (x1 - 0.9 x0)| = 2.22e-16
OT t = 0.5: en büyük |u(psi_t(x0)|x1) - (x1 - 0.9 x0)| = 4.44e-16
OT t = 0.9: en büyük |u(psi_t(x0)|x1) - (x1 - 0.9 x0)| = 4.44e-16
```

Hutchinson varyansı kuramla örtüşüyor (Gauss 37,54 ile 37,45; Rademacher 24,45 ile 24,46). 2×2 örnekte dört *z*'nin *z*ᵀ*Az* değerleri 10, 0, 0, 10: ortalama 5, varyans 25. Üç yolda da koşullu hızın akışı *ψ*ₜ'ye 4·10⁻¹⁰ içinde uyar. VP için olasılık akışı koşullu hızıyla fark 1,8·10⁻¹⁵: bölüm 9'daki eşitlik sayısal olarak doğrulandı. OT hedefi *x*₁ − 0,9*x*₀ üç farklı *t*'de aynı (fark ≤ 4,4·10⁻¹⁶): hedef *t*'den bağımsız.

#### 7. CFM ve FM gradyanı: kesin kuadratür

Teorem 2'yi sayıyla görmek için 1B iki noktalı veride beklentiler Monte Carlo ile değil kuadratürle alınır: *t* için 200 Gauss-Legendre, *ε* için 120 Gauss-Hermite düğümü; *x* = *ta* + (1 − *t*)*ε*, *a* = ±1. FM hedefi marjinal hız `u_marj`, CFM hedefi *a* − *ε* (= *u*ₜ(*x*|*a*)). Model: 16 gizli birimli küçük tanh ağı, iki farklı başlangıç.

```
def mlp_basla(tohum, h=16):
    g = torch.Generator().manual_seed(tohum)
    return [(torch.randn(h, 2, generator=g, dtype=D) * 0.7).requires_grad_(),
            (torch.randn(h, generator=g, dtype=D) * 0.3).requires_grad_(),
            (torch.randn(h, generator=g, dtype=D) * 0.5).requires_grad_(),
            torch.zeros((), dtype=D).requires_grad_()]


def v_kucuk(p, x, t):
    z = torch.stack([x, t], -1) @ p[0].T + p[1]
    return torch.tanh(z) @ p[2] + p[3]


def kayiplar(p):
    v = v_kucuk(p, XX, TT)
    l_cfm = (WW * (v - (AA - EE)) ** 2).sum()                 # hedef u(x|a) = a - eps
    l_fm = (WW * (v - u_marj(TT, XX)) ** 2).sum()             # hedef marjinal hız
    return l_cfm, l_fm


for tohum in (0, 1):
    p = mlp_basla(tohum)
    l_cfm, l_fm = kayiplar(p)
    g_cfm = torch.autograd.grad(l_cfm, p, retain_graph=True)
    g_fm = torch.autograd.grad(l_fm, p)
    gerek = max(float((a - b).norm() / b.norm()) for a, b in zip(g_cfm, g_fm))
    gn = torch.cat([g.reshape(-1) for g in g_fm]).norm()
    print(f"tohum {tohum}: L_CFM = {l_cfm:.10f}  L_FM = {l_fm:.10f}  L_CFM - L_FM = {l_cfm - l_fm:.10f}")
    print(f"         ||grad L_FM|| = {gn:.6f}   en büyük göreli gradyan farkı = {gerek:.2e}")
```

```
7. CFM ve FM gradyanları kuadratürle (veri {+1, -1}, OT, float64)
======================================================================
tohum 0: L_CFM = 4.7834016172  L_FM = 3.7657999601  L_CFM - L_FM = 1.0176016572
         ||grad L_FM|| = 7.019152   en büyük göreli gradyan farkı = 9.00e-10
tohum 1: L_CFM = 2.6687798407  L_FM = 1.6511781837  L_CFM - L_FM = 1.0176016570
         ||grad L_FM|| = 2.789924   en büyük göreli gradyan farkı = 1.36e-10
E||u(x|x1)||^2 = 2.000000 (kuram: a^2 + 1 = 2)   E||u_t(x)||^2 = 0.982398
```

İki kayıp birbirinden çok farklı (4,7834 ile 3,7658) ama farkları *C* = 1,01760 iki ayrı başlangıçta da aynı (10⁻¹⁰ hassasiyetle). Gradyanlar göreli 9·10⁻¹⁰ içinde eşit; kalan fark kuadratür hatasıdır. Kuramdaki 𝔼‖*u**t*(*x*|*x*1)‖2 = *a*2 + 1 = 2 çıktı 2,000000; demek ki 𝔼‖*u**t*(*x*)‖2 = 2 − 1,0176 = 0,9824.

#### 8. İki ayda CFM eğitimi

Ağ: girdi (*x*₁, *x*₂, *t*), üç gizli katman (128, SiLU), çıktı 2; 33794 parametre. Kayıp ((23), *σ*ₘᵢₙ = 0,01): `‖v_θ (ψ_t (x_0), t) − (x_1 − 0,99x_0)‖^2`. Her adım taze veri ve taze gürültü; 8000 adım, batch 1024, AdamW 2·10⁻³, kosinüs öğrenme hızı.

```
class HizAgi(nn.Module):
    def __init__(self, d=2, h=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d + 1, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(),
                                 nn.Linear(h, h), nn.SiLU(), nn.Linear(h, d))

    def forward(self, x, t):
        if not torch.is_tensor(t):
            t = torch.full((x.shape[0], 1), float(t))
        return self.net(torch.cat([x, t.reshape(-1, 1)], 1))


torch.manual_seed(0)
gen = torch.Generator().manual_seed(0)
model = HizAgi()
ADIM, B = 8000, 1024
opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.0)
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, ADIM)
print(f"parametre sayısı = {sum(p.numel() for p in model.parameters())}   adım = {ADIM}   batch = {B}")
ort = 0.0
for adim in range(1, ADIM + 1):
    x1 = d5.iki_ay(B, gen=gen)
    x0 = torch.randn(B, 2, generator=gen)
    t = torch.rand(B, 1, generator=gen)
    xt = (1 - (1 - SMIN) * t) * x0 + t * x1                 # psi_t(x0), denklem (22)
    hedef = x1 - (1 - SMIN) * x0                            # denklem (23)
    kayip = ((model(xt, t) - hedef) ** 2).sum(1).mean()
    opt.zero_grad()
    kayip.backward()
    opt.step()
    sch.step()
    ort = 0.98 * ort + 0.02 * kayip.item() if adim > 1 else kayip.item()
    if adim % 1000 == 0:
        print(f"adım {adim:5d}  CFM kaybı (üstel ort.) {ort:.4f}")
```

#### 9. Euler örnekleme

5000 aynı gürültü örneği *N* ∈ {1, 2, 4, 8, 20, 100} Euler adımı ve 100 adım RK4 ile (400 ağ çağrısı) akıtılır. Ölçüt: kesilmiş Wasserstein-1 (SW1; 128 yön) ve örneklerin iki ay eğrilerine ortalama uzaklığı. Taban: iki bağımsız veri örneği arası SW1.

```
def kesit_w1(a, b):
    """Kesilmiş Wasserstein-1: 128 yönde izdüşüm, sıralı örneklerin ortalama mutlak farkı."""
    return float((torch.sort(a @ yon.T, 0).values - torch.sort(b @ yon.T, 0).values).abs().mean())


@torch.no_grad()
def euler(m, x, n):
    h = 1.0 / n
    for k in range(n):
        x = x + h * m(x, k * h)
    return x


@torch.no_grad()
def rk4_model(m, x, t1, n):
    return rk4(lambda t, z: m(z, t), x, 0.0, t1, n)


print(f"gürültü tabanı: iki bağımsız veri örneği arasında SW1 = {kesit_w1(ref, ref2):.4f}; "
      f"verinin aylara uzaklığı ortalaması = {d5.aylara_uzaklik(ref).mean():.4f}")
print(f"{'yöntem':>10}{'NFE':>6}{'SW1':>9}{'aylara uzaklık':>16}")
sonuc9 = {}
for n in (1, 2, 4, 8, 20, 100):
    xg = euler(model, x0s, n)
    sonuc9[n] = xg
    print(f"{'Euler':>10}{n:6d}{kesit_w1(xg, ref):9.4f}{d5.aylara_uzaklik(xg).mean():16.4f}")
```

```
8. İki ay verisinde CFM eğitimi (OT yolu, sigma_min = 0,01)
======================================================================
parametre sayısı = 33794   adım = 8000   batch = 1024
adım  1000  CFM kaybı (üstel ort.) 1.9502
adım  2000  CFM kaybı (üstel ort.) 1.9029
adım  3000  CFM kaybı (üstel ort.) 1.8762
adım  4000  CFM kaybı (üstel ort.) 1.8761
adım  5000  CFM kaybı (üstel ort.) 1.8760
adım  6000  CFM kaybı (üstel ort.) 1.8539
adım  7000  CFM kaybı (üstel ort.) 1.8559
adım  8000  CFM kaybı (üstel ort.) 1.8705
eğitim süresi 26 sn (bölüm 1-8)

======================================================================
9. Euler örnekleme: adım sayısı taraması (5000 örnek, aynı başlangıç gürültüsü)
======================================================================
gürültü tabanı: iki bağımsız veri örneği arasında SW1 = 0.0210; verinin aylara uzaklığı ortalaması = 0.0407
    yöntem   NFE      SW1  aylara uzaklık
     Euler     1   0.5755          0.4214
     Euler     2   0.3055          0.2170
     Euler     4   0.1479          0.1345
     Euler     8   0.0685          0.0563
     Euler    20   0.0384          0.0468
     Euler   100   0.0305          0.0451
       RK4   400   0.0303          0.0446
Euler 1 adım ile 100 adım örnekleri arasında ortalama uzaklık = 0.9323
Euler 1 adım: örnek ortalaması [0.495 0.256]  std [0.027 0.026]
veri:          ortalama        [0.475 0.252]  std [0.862 0.498]
t = 0: v(x,0) + 0,99 x  ortalama [0.495 0.256]  std [0.035 0.031]  (kuram: E[x1] sabiti)
```

Kayıp 1,87'de duruyor: bölüm 7'deki *C* sabitinin 2B karşılığı. Sıfıra inmesi beklenmez. Örnek kalitesi adım sayısıyla düzgün artar: SW1 0,5755 → 0,3055 → 0,1479 → 0,0685 → 0,0384 → 0,0305 (1, 2, 4, 8, 20, 100 adım); veri-veri tabanı 0,0210. RK4 (400 çağrı) 0,0303: 100 Euler adımı çözümü zaten yakınsamış. **Bir adımda örnekler çöker:** ortalama (0,495; 0,256), std 0,027 (veri ortalaması (0,475; 0,252), std 0,86 ve 0,50). Bu, bölüm 10'daki kuramdır: *v*(*x*, 0) + 0,99*x* sabittir ve veri ortalamasına yakındır (0,495; 0,256, std 0,035 ve 0,031). Sabit tam 𝔼[*X*1] değil çünkü model yaklaşıktır.

#### 10. Ara *t*'lerde marjinal yol

Eğitimde kullanılan yoldan çekilen *ψ*ₜ(*x*₀) = *σ*ₜ*x*₀ + *tx*₁ (üst sıra, *p*ₜ örnekleri) ile modelin gürültüden *t*'ye kadar akıttığı noktalar (alt sıra) karşılaştırılır. 20000 örnek, SW1 ve tabanı (iki bağımsız *p*ₜ örneği).

![Veriden kurulan p_t ile model akışının t=0, 0,25, 0,5, 0,75, 1 anlarında karşılaştırması](gorsel/k1-sek-04.png)

*Şekil 4. Üst: eğitim yolunun marjinali *p*ₜ (veri ve gürültüden doğrudan kurulur). Alt: aynı *t*'ye kadar akıtılmış model örnekleri. Gürültü (*t* = 0), daralan bulut, sonunda iki ay. Üç ara *t*'de iki sıra görsel olarak aynıdır; fark SW1 ile aşağıdaki çıktıdadır.*

![Euler 1, 2, 4 ve 20 adım örnekleri](gorsel/k1-sek-05.png)

*Şekil 5. Aynı 5000 gürültüden Euler ile 1, 2, 4 ve 20 adımda üretilen noktalar. 1 adım: tek bir küçük küme (veri ortalaması). 2-4 adım: iki ayı birleştiren bulanık bir şerit. 20 adım: iki ay seçilir.*

![Model yörüngeleri ve t=0,5 hız alanı](gorsel/k1-sek-06.png)

*Şekil 6. Sol: 40 gürültü noktasının model yörüngeleri (RK4); gri: veri. Yörüngeler eğridir: marjinal hız koşullu hızların ortalamasıdır, yol kesişmelerinde yön değişir. Sağ: *t* = 0,5'te `v_θ (x, 0,5)`. Oklar verinin ortalaması çevresindeki iki aya doğru yönelir.*

#### 11. Olabilirlik

Eğitilmiş `v_θ` ile ln *p*₁(*x*), bölüm 3'ün algoritmasıyla hesaplanır: *x*₁'den geriye RK4 (100 adım, *τ* = 1 − *t*), artırılmış durum (*x*, *c* = ∫ div). İki iz seçeneği: tam iz (2 geri geçiş) ve Hutchinson (Rademacher, yörünge boyunca sabit *z*, 1 geri geçiş). Normalizasyon denetimi: 121×101 ızgarada Σ *p*₁ Δ*x* Δ*y*.

```
def u_div(m, x, t, z=None):
    """Hız ve diverjans. z None ise tam iz (d geri geçiş); değilse Hutchinson (1 geri geçiş)."""
    with torch.enable_grad():
        x = x.detach().requires_grad_(True)
        u = m(x, t)
        if z is None:
            div = sum(torch.autograd.grad(u[:, i].sum(), x, retain_graph=True)[0][:, i] for i in range(x.shape[1]))
        else:
            div = (torch.autograd.grad((u * z).sum(), x)[0] * z).sum(1)
    return u.detach(), div.detach()


def ln_p1(m, x1, n=100, z=None):
    """ln p_1(x1) = ln p_0(x_0) - integral_0^1 div u_t dt; ODE geriye (tau = 1 - t) çözülür."""
    state = (x1, torch.zeros(x1.shape[0]))

    def f(tau, s):
        u, dv = u_div(m, s[0], 1.0 - tau, z)
        return (-u, dv)

    h = 1.0 / n
    tau = 0.0
    x, c = state
    for _ in range(n):
        k1 = f(tau, (x, c))
        k2 = f(tau + h / 2, (x + h / 2 * k1[0], c + h / 2 * k1[1]))
        k3 = f(tau + h / 2, (x + h / 2 * k2[0], c + h / 2 * k2[1]))
        k4 = f(tau + h, (x + h * k3[0], c + h * k3[1]))
        x = x + h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        c = c + h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        tau += h
    return -0.5 * (x ** 2).sum(1) - math.log(2 * math.pi) - c
```

#### 12. Maliyet: tam iz ve Hutchinson

Rastgele bir MLP (*d* + 1 → 256 → *d*, batch 128) için `u_div` tam iz ve tek Hutchinson probu ile zamanlanır. Tek prob std'si 50 bağımsız probun örnek başına standart sapmasıdır.

```
for d in (2, 64, 256):
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(d + 1, 256), nn.Tanh(), nn.Linear(256, d))
    net.requires_grad_(False)

    def mm(x, t):
        return net(torch.cat([x, torch.full((x.shape[0], 1), float(t))], 1))

    xb = torch.randn(128, d)
    u_div(mm, xb, 0.5)                      # ısınma (ilk çağrı yavaş)
    t_a = time.perf_counter()
    _, dv_tam = u_div(mm, xb, 0.5)
    t_b = time.perf_counter()
    zb = torch.randint(0, 2, xb.shape).float() * 2 - 1
    _, dv_h = u_div(mm, xb, 0.5, zb)
    t_c = time.perf_counter()
    hata = []
    for _ in range(50):
        zz2 = torch.randint(0, 2, xb.shape).float() * 2 - 1
        hata.append(u_div(mm, xb, 0.5, zz2)[1])
    hata = torch.stack(hata)
    gos = float(hata.std(0).mean())
    print(f"{d:5d}{d:20d}{1:24d}{(t_b - t_a) * 1000:12.1f}{(t_c - t_b) * 1000:12.1f}{dv_tam.abs().mean():11.3f}{gos:14.3f}")
```

```
10. Ara t'lerde marjinal yol: veriden kurulan p_t ve model akışı (20000 örnek)
======================================================================
     t  SW1(model, p_t)  SW1(p_t, p_t) taban
  0.00           0.0128               0.0139
  0.25           0.0105               0.0111
  0.50           0.0087               0.0084
  0.75           0.0073               0.0057
  1.00           0.0075               0.0044

======================================================================
11. Sürekli normalizing flow ile olabilirlik (RK4 100 adım, t = 1 -> 0)
======================================================================
test NLL (tam iz, 2000 nokta)         = 0.3689 nat
test NLL (Hutchinson, 1 prob)         = 0.4176 nat   (8 bağımsız koşunun ortalaması: 0.3685)
nokta başına |tek prob - tam iz|: ortalama 1.3756   8 prob ortalaması: 0.3713
NFE: olabilirlik hesabı = 400 ağ çağrısı / örnek (RK4, 100 adım); CFM eğitim adımı = 1 ağ çağrısı / örnek
ızgara [-3,3] x [-2,5; 2,5] üzerinde  integral p_1 dx = 1.0000  (beklenen yakın 1)
Gauss N(0, I) tabanı NLL (test) = 2.4849 nat

======================================================================
12. Tam iz ve Hutchinson maliyeti (rastgele MLP, batch 128)
======================================================================
    d   tam iz geri geçiş   Hutchinson geri geçiş   tam iz ms   Hutch. ms  |iz| ort.  tek prob std
    2                   2                       1         0.6         0.4      0.228         0.160
   64                  64                       1        12.7         0.7      0.058         2.115
  256                 256                       1        69.9         0.9      0.235         4.352
toplam süre 52 sn
```

Sonuçlar:

- **Marjinal yol.** SW1(model, *p*ₜ) 0,0128; 0,0105; 0,0087; 0,0073; 0,0075; örnekleme tabanı 0,0139; 0,0111; 0,0084; 0,0057; 0,0044. *t* = 0'da model hatası sıfırdır (nokta aynı gürültüdür): iki değer yalnız örnekleme dalgalanmasıdır. *t* = 1'de model, tabandan 0,0031 fazla uzakta: kalan fark model hatasıdır, küçüktür.
- **Olabilirlik.** Test NLL 0,3689 nat (tam iz), N(0, I) tabanı 2,4849. Hutchinson: 8 bağımsız koşunun ortalaması 0,3685 (yansız); tek probun nokta başına ortalama sapması 1,3756 nat. İntegral 1,0000: yoğunluk normalize.
- **Maliyet.** Olabilirlik hesabı örnek başına 400 ağ çağrısı (RK4, 100 adım) ve her çağrıda iz. CFM eğitim adımı örnek başına 1 çağrı. Tam iz *d* geri geçiş ister; *d* = 256'da 69,9 ms'ye karşı Hutchinson'ın 0,9 ms'si (süreler her çalıştırmada değişir). Bedeli varyanstır: tek probun std'si *d* = 2 için 0,160, *d* = 256 için 4,352 (iz ortalaması 0,235).

### Sık yapılan hatalar

**Hata 1: Zaman yönünü karıştırmak.** Belirti: örnekleme gürültü üretir ya da veri yerine gürültüye gider. Neden: bu ders, Lipman ve Rectified Flow *t* = 0 gürültü, *t* = 1 veridir; SD3'te *z*ₜ = (1 − *t*)*x*₀ + *tε* (denklem (13)) *t* = 0 veridir. SD3'ün *t*'sini olduğu gibi alıp *t* = 0'dan 1'e çözersen yönü ters kurarsın. Düzeltme: kaynağın formülünü kopyalamadan önce hangi ucun gürültü olduğunu yaz; *t* ↦ 1 − *t* eşlemesini ve hız işaretini (*u* ↦ −*u*) birlikte çevir. Şekil 2 eşlemeyi verir.

**Hata 2: CFM kaybı sıfıra inmiyor diye eğitimi hatalı sanmak.** Belirti: kayıp 1,87'de takılır (bölüm 8). Neden: ℒ*CFM* = ℒ*FM* + *C* ve *C* > 0 (bölüm 6). En iyi `v_θ = u_t` için bile ℒ*CFM* = *C*. 1B örnekte *C* = 1,0176. Düzeltme: kayıp tek başına kaliteyi göstermez; örnekleri, SW1'i ya da bu derste olduğu gibi akışın *p*ₜ'ye uymasını (KS) ölç.

**Hata 3: Marjinal hızı koşullu hızların düz ortalaması sanmak.** Belirti: elle kurulan "ortalama alan" yoğunluğu tutturmaz. Neden: doğru ortalama sonsal ağırlıklıdır, `p_(1|t) (x_1|x)` ile. Düz ortalama −0,5 verir; doğrusu +0,424. Süreklilik kalıntısı 6,65 ve *t* = 0,9'da KS 0,5 çıkar. Düzeltme: kendin ortalama alma; ağı koşullu hedeflerle eğit, en küçük kareler sonsal ortalamayı kendiliğinden öğrenir (bölüm 6).

**Hata 4: Tek adımlı Euler'den keskin örnek beklemek.** Belirti: bütün örnekler tek bir noktada toplanır (bölüm 9: ortalama (0,495; 0,256), std 0,027). Neden: *t* = 0'da *X*₀ ve *X*₁ bağımsızdır; *u*0(*x*) = 𝔼[*X*1] − (1 − σmin)*x*, Euler tek adımda 𝔼[*X*1] + σmin*x*0 verir (bölüm 10). Düzeltme: adım sayısını artır (20 adımda SW1 0,0384); tek adım gerekiyorsa yolu düzleştir ya da damıt (Konu 2, Ders 6.6).

**Hata 5: Koşullu hızı σₜ'ye bölerek yazmak ve t = 1'de NaN almak.** Belirti: *σ*ₘᵢₙ = 0 ile eğitimde *t* → 1'de sonsuz ya da NaN kayıp. Neden: (21) hızı paydada 1 − (1 − *σ*ₘᵢₙ)*t* taşır. *σ*ₘᵢₙ = 0 iken *t* → 1'de payda sıfıra gider; *x* ayrı örneklenirse pay da sıfıra yaklaşır ve oran kararsız olur. Düzeltme: hedefi (23)'teki gibi *x*₀, *x*₁ cinsinden yaz: *x*₁ − (1 − *σ*ₘᵢₙ)*x*₀. Bölme yoktur. Aynı sorun marjinal hızı tanh biçiminde hesaplarken *t* → 1'de de görülür; kodda *t* ∈ (0, 1) düğümleri ve float64 kullanıldı.

**Hata 6: Hutchinson ile tek prob sonucuna güvenmek ya da yoğunluğun kendisini yansız sanmak.** Belirti: nokta başına NLL tek probla ortalama 1,3756 nat sapar (bölüm 11); 2000 noktanın ortalaması bile tek probla 0,4176, tam izle 0,3689 çıkar. 8 prob ortalaması 0,3685 verir. Neden: tahmin edilen şey ln *p*₁'dir ve yansızdır; integral içinde iz doğrusal girer. `e^(lnp̂)` ortalaması ise Jensen'e göre *p*'yi yukarı yanlı tahmin eder. Düzeltme: log-olabilirliği ortala, olasılığı değil; çok prob ya da tam iz kullan (*d* küçükse). Probu yörünge boyunca sabit tut.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Veri {+1, −1}, *t* = 0,5, *x* = 0,25, OT yolu (*σ*ₘᵢₙ = 0). Koşullu hızlar +1,5 ve −2,5. Marjinal hız *u*ₜ(*x*) nedir?

a) −0,5 (iki koşullu hızın düz ortalaması)

b) ≈ 0,424 (sonsal ağırlıklı ortalama)

c) +1,5 (en yakın veri noktasının hızı)

d) 0,731 (sonsal ağırlık)

**Soru 2.** SD3 makalesi *z*ₜ = (1 − *t*)*x*₀ + *tε* yazar (*t* = 0 veri). SD3'te *t* = 0,3 bu dersin zaman kuralında hangi *t*'ye denk gelir ve orada örnek neye benzer?

a) 0,3; veriye yakın

b) 0,7; gürültüye yakın

c) 0,7; veriye yakın

d) 0,3; gürültüye yakın

**Soru 3.** İki ay eğitiminde CFM kaybı 8000 adımda 1,87 civarında duruyor, sıfıra inmiyor. En doğru yorum hangisi?

a) Normal: ℒ*CFM* = ℒ*FM* + *C*, *C* > 0; en iyi `v_θ = u_t` için bile ℒ*CFM* = *C*. Kaliteyi başka ölçütle bak.

b) Eğitim hatalı: kayıp sıfıra inmeliydi; öğrenme hızını düşür.

c) Ağ çok küçük: daha çok parametre kaybı sıfırlar.

d) Bağımsız eşleşme yanlış: *x*₀ ve *x*₁ ilişkili olmalı.

**Soru 4.** *A* = `[[1, 2], [3, 4]]`, *z* Rademacher (*z*ᵢ = ±1). *z*ᵀ*Az*'nin ortalaması ve varyansı nedir?

a) Ortalama 5, varyans 59

b) Ortalama 10, varyans 25

c) Ortalama 5, varyans 25

d) Ortalama 5, varyans 0

**Soru 5.** OT yolu, *σ*ₘᵢₙ = 0,1, *x*₁ = 2, *x*₀ = −0,5. *x* = *ψ*ₜ(*x*₀) noktasında koşullu hız hedefi *u*ₜ(*x*|*x*₁) nedir?

a) 1,55

b) 2,5

c) 2,0

d) 2,45, *t*'den bağımsız

### Kendin yap

1. **Başka bir nokta.** Aynı iki noktalı veride *t* = 0,25, *x* = 0,5 için sonsal ağırlıkları, iki koşullu hızı ve marjinal hızı elle hesapla. Kapalı biçimle (tanh) denetle. **Cevap:**  *σ*ₜ = 0,75. Log oran *L* = 2*xt*/*σ*ₜ² = 2·0,5·0,25/0,5625 = 0,4444. Ağırlıklar `σ(L) = 1/(1 + e^(−0,4444)) = 0,6093` ve 0,3907. Koşullu hızlar (1 − 0,5)/0,75 = 0,6667 ve (−1 − 0,5)/0,75 = −2,0. Marjinal: 0,6093·0,6667 + 0,3907·(−2) = 0,4062 − 0,7814 = −0,3752. Kapalı biçim: tanh(*xt*/*σ*ₜ²) = tanh(0,2222) = 0,2186; (0,2186 − 0,5)/0,75 = −0,3752. İkisi aynı. Not: *x* = 0,5 bu *t*'de +1 yolunun ortalamasının (*μ* = 0,25) üstündedir ama marjinal hız eksiye gider: *x* veriye doğru değil, merkeze doğru çekilir; sonsal +1'i yalnız 0,61 ile seçer.
2. **Kosinüs yolu.** *μ*ₜ = sin(*πt*/2) *x*₁, *σ*ₜ = cos(*πt*/2) yolu için sınır koşullarını denetle ve Teorem 3'le koşullu hızı bul. *x* = *ψ*ₜ(*x*₀) noktasında sadeleştir. **Cevap:**  Sınırlar: *t* = 0: *μ* = 0, *σ* = 1; *t* = 1: *μ* = *x*₁, *σ* = 0 (*σ*ₘᵢₙ = 0). Türevler: *μ̇*ₜ = (*π*/2) cos(*πt*/2)*x*₁, *σ̇*ₜ = −(*π*/2) sin(*πt*/2). Teorem 3: *u*ₜ(*x*|*x*₁) = −(*π*/2) tan(*πt*/2) (*x* − sin(*πt*/2)*x*₁) + (*π*/2) cos(*πt*/2)*x*₁. *x* = *ψ*ₜ(*x*₀) = cos(*πt*/2)*x*₀ + sin(*πt*/2)*x*₁ ise *x* − *μ*ₜ = *σ*ₜ*x*₀; *σ̇*ₜ/*σ*ₜ·*σ*ₜ*x*₀ = *σ̇*ₜ*x*₀. Hedef *u*ₜ(*ψ*ₜ(*x*₀)|*x*₁) = *σ̇*ₜ*x*₀ + *μ̇*ₜ = (*π*/2)[cos(*πt*/2)*x*₁ − sin(*πt*/2)*x*₀]. Bu, *ψ*ₜ'nin zamana göre türevidir; yol bir çeyrek çemberdir. Hızın büyüklüğü *π*/2‖(cos·*x*₁ − sin·*x*₀)‖: OT'nin sabit ‖*x*₁ − *x*₀‖ hızından farklıdır. Hız payı *σ*'ya bölünmez: *t* = 1'de sorun yoktur (hata 5).
3. **Doğrusal alanın diverjansı.** *u*ₜ(*x*) = −*a* *x* (*a* > 0), *x* ∈ ℝ*d*, *p*0 = 𝒩(0, *I*). div *u*, akış *ψ*ₜ ve ln *p*ₜ(*ψ*ₜ(*x*)) nedir? *a* = 1, *d* = 2, *t* = 0,5 için ln *p*ₜ(*ψ*ₜ(*x*)) − ln *p*₀(*x*) kaç olur? İşareti yorumla. **Cevap:**  div *u* = Σᵢ ∂ᵢ(−*ax*ᵢ) = −*ad*. Akış: *ψ̇* = −*aψ*, *ψ*ₜ(*x*) = *e*⁻ᵃᵗ*x*. Anlık değişken değişimi: ln *p*ₜ(*ψ*ₜ(*x*)) = ln *p*₀(*x*) − ∫₀ᵗ(−*ad*) *dr* = ln *p*₀(*x*) + *adt*. Denetim: *p**t* = 𝒩(0, *e*−2*at**I*); *y* = *e*⁻ᵃᵗ*x* noktasında `p_t (y) = (2π)^(−d/2) e^adt e^(−‖x‖^2/2)` (det payı *e*ᵃᵈᵗ). *a* = 1, *d* = 2, *t* = 0,5: fark *adt* = 1,0 nat. İşaret pozitif: div *u* < 0 akışı sıkıştırır, kütle aynı kalırken hacim küçülür, yoğunluk artar.

## Konu 2: Rectified flow ve düz yollar

### Önce hatırla

Önkoşul: Ders 6.3 ve Konu 1. Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 ([Konu 1](0016-flow-matching-turetmesi.html)): OT yolu (*σ*ₘᵢₙ = 0) ile CFM kaybını en aza indiren *v*(*x*, *t*) nedir? Veri {+1, −1}, *t* = 0,5, *x* = 0,25 için değeri kaçtır?

**Soru 2.** Soru 2 (Aşama 1, olasılık): *c* dışbükey, *Y* rastgele vektör ve *W* başka bir rastgele değişken olsun. *c*(𝔼[*Y*|*W*]) ile 𝔼[*c*(*Y*)|*W*] arasında hangi eşitsizlik var? Toplam beklenti yasası ne söyler?

**Soru 3.** Soru 3 ([Ders 6.3](0012-ddim-deterministik-ornekleme.html)): DDIM'in *η* = 0 güncellemesi nedir?

### Neden gerekli

Konu 1'de CFM ile bir hız alanı öğrendik ve Euler ile örnekledik. İki ay verisinde 1 adımda örnekler tek bir noktaya yığıldı, 20 adımda düzeldi (Konu 1, bölüm 9). Nedeni basit: öğrenilen yollar **eğri**. Eğri yolu az adımla izleyemezsin. Bu ders iki soruyu yanıtlar.

- **Eğrilik nereden geliyor ve ölçülebilir mi?** Bağımsız eşleşmede (*X*₀, *X*₁) doğruları birbirini keser. ODE yörüngeleri kesişemez; bu yüzden kesişme noktasında yol bükülür. Düzlük ölçüsü *S* bu eğriliği tek sayıya çevirir (bölüm 4). Bu çalıştırmada 1-rectified flow için *S* = 0,6026.
- **Eğriliği ortadan kaldırabilir miyiz?** Evet: *reflow*. Eğitilmiş akışın ürettiği (*Z*₀, *Z*₁) çiftleriyle aynı amacı yeniden çözersin. Bir turdan sonra *S* = 0,0004; tek Euler adımıyla SW1 0,5686'dan 0,0315'e iner (kod bölüm 6; veri taban değeri 0,0210).

Teori arka planı: rectified flow (Liu, Gong, Liu 2022) aynı marjinalleri korur, dışbükey maliyeti artırmaz ve *S* için *O*(1/*K*) üst sınır verir. SD3 (Ders 6.5) ve FLUX ailesi bu çerçeveyi ölçekte kullanır. Gauss gürültüyle kurulan rectified flow'un bir difüzyon takvimi olduğunu (bölüm 6) ve SD3'ün neden logit-normal zaman örneklediğini (bölüm 7) de bu derste çıkarırız. Konu 3 (proje) bu dersin yöntemini MNIST VAE gizil uzayında uygular.

### Sezgi

Gürültüden veriye giden her (*x*₀, *x*₁) çifti için düz bir doğru çizelim: *X*ₜ = *tX*₁ + (1 − *t*)*X*₀. Bu doğrular bir "yol ağı" kurar. Ama doğrunun hızı *X*₁ − *X*₀, *X*₁'i bilmeden bilinemez: yol **nedensel değil**. Örneklemede *X*₁'i bilmeyiz; yalnız bulunduğumuz noktayı *x* ve zamanı *t* biliriz. En iyi yapabileceğimiz, o noktadan geçen bütün doğruların hızlarının ortalamasını almaktır. İşte rectified flow budur.

İki doğru aynı (*t*, *x*) noktasından geçiyorsa ortalama bir hız alırız ve ikisini de izlemeyiz. Şekil 1'de iki doğru *t* = 0,5, *x* = 0,25 noktasında kesişir (hızlar +1,5 ve −2,5). Ortalama hız +0,424'tür. Parçacık bu noktadan geçerken iki yolun da bitişine gitmez: yolu "yeniden bağlanır".

![İki doğru t=0,5 ve x=0,25 noktasında kesişir; akış yörüngeleri yeniden bağlanır](gorsel/k2-sek-01.png)

*Şekil 1. Veri {+1, −1}, *X*0 ∼ 𝒩(0, 1). Kesikli çizgiler: iki doğru, A (*x*₀ = −0,5 → +1) ve B (1,5 → −1); *t* = 0,5, *x* = 0,25 noktasında kesişirler. Düz çizgiler: aynı başlangıçlardan rectified flow akışı. Akış kesişemez; yolların uçları yer değiştirir: A'nın başlangıcı −1'e, B'nin başlangıcı +1'e gider. Eğriler şematiktir; *t* = 0,5 ve *t* = 1 noktaları kod çıktısındaki sayılardır (−0,398, +1,057; −0,999, +1,000).*

Yeniden bağlama sonucu eşleşme değişir. Başta *X*₀ ve *X*₁ bağımsızdı. Akışın uçları (*Z*₀, *Z*₁) ise deterministik bir çifttir: *Z*₁ = *T*(*Z*₀). Şekil 2 tek boyutlu örneği gösterir. Bağımsız eşleşmede her *x*₀ iki hedefe de bağlanır ve doğrular birbirini keser. Akışın eşleşmesinde `x_0< 0` olanlar −1'e, *x*₀ > 0 olanlar +1'e gider. Doğrular kesişmez.

![Bağımsız eşleşmede doğrular kesişir; akışın eşleşmesinde kesişmez](gorsel/k2-sek-02.png)

*Şekil 2. Tek boyutlu örnek. Sol: her *x*₀ iki hedefe de bağlanır (*x*₁ bağımsız); sekiz doğru birbirini keser. Sağ: Rectify sonrası *Z*₁ = sign(*Z*₀): dört doğru, kesişme yok (*V* = 0). Bu eşleşme Rectify'ın sabit noktasıdır; maliyet 2 → 0,4042.*

Kesişmeyen doğrular tek bir ODE'nin yörüngesi olabilir: ikinci tur (reflow) bu yeni çiftlere uygulanır ve yol *düz* kalır. Düz yolu tek adımla izlersin. Bu dersin bütün teorisi şu zincirdir: kesişme ⇒ eğrilik ⇒ çok adım; reflow ⇒ kesişmeyen çiftler ⇒ düz yol ⇒ tek adım.

Zaman kuralı: bu derste ***t* = 0 gürültü *X*₀, *t* = 1 veri *X*₁** (Rectified Flow denklem (1); Lipman; Konu 1). Kaynaklar arasında şu eşleme var:

![Tablo](gorsel/k2-tab-01.png)

### Matematik: adım adım

**Gösterim.** *X*₀ ∼ *π*₀ (gürültü), *X*₁ ∼ *π*₁ (veri), (*X*₀, *X*₁) bir *eşleşme* (coupling): marjinalleri *π*₀, *π*₁. Veriden ilk eşleşme bağımsızdır: *π*₀×*π*₁. *X*ₜ = *tX*₁ + (1 − *t*)*X*₀, *Ẋ*ₜ = *X*₁ − *X*₀ = : *Y*. Hız *v**X*(*x*, *t*) = 𝔼[*Y*|*X**t* = *x*] (RF Tanım 3.1). Akış: `dZ_t = v^X (Z_t, t) dt`, *Z*₀ = *X*₀. *k*-rectified flow: *Z*⁰ = (*X*₀, *X*₁), *Z*ᵏ⁺¹ = RectFlow((*Z*₀ᵏ, *Z*₁ᵏ)) (RF Algoritma 1). Yani *Z*¹ bağımsız eşleşmeden, *Z*² bir reflow turundan gelir. Kısaltma: RF = Rectified Flow makalesi (2209.03003).

#### 1. Amaç ve çözümü

Rectified flow, hız ağı *v* için şu en küçük kareler problemini çözer (RF (1)):

![Formül: \min_v \int_0^1 \mathbb E\big\|(X_1-X_0)-v(X_t,t)\big\|^2\,dt](gorsel/k2-form-01.png)

Bu, Konu 1'deki CFM kaybıdır (OT yolu, *σ*ₘᵢₙ = 0). *t* ∼ *U*[0, 1] örneklemek integrali beklentiye çevirir. Çözüm, *t* sabitken şöyle bulunur. *m*(*x*): = 𝔼[*Y*|*X**t* = *x*] olsun. Herhangi bir *v* için

![Formül: \mathbb E\|Y-v(X_t)\|^2=\mathbb E\|Y-m(X_t)\|^2+\mathbb E\|m(X_t)-v(X_t)\|^2+2\,\mathbb E\langle Y-m(X_t),\,m(X_t)-v(X_t)\rangle .](gorsel/k2-form-02.png)

Son terim sıfırdır: *m*(*X*ₜ) − *v*(*X*ₜ), *X*ₜ'nin fonksiyonudur ve 𝔼[*Y* − *m*(*X**t*)|*X**t*] = 0. İlk terim *v*'ye bağlı değildir. Demek ki en küçük değer *v* = *m* ile gelir (RF (2)):

![Formül: v^X(x,t)=\mathbb E[X_1-X_0\mid X_t=x].](gorsel/k2-form-03.png)

Asgari kayıp sıfır değildir: *V*(*X*0, *X*1): = ∫0¹𝔼‖*Y* − *v**X*(*X**t*, *t*)‖2*dt* (RF (12)). Bu, bir *x* noktasından birden çok doğru geçtiği sürece pozitiftir. Konu 1'deki "kayıp sıfıra inmiyor" gözlemi budur; bu çalıştırmada 1-rectified flow kaybı 1,8921 (kod bölüm 6).

**Sonsal biçim.** *X*0 ∼ 𝒩(0, *I*) ve *X*₁'den bağımsız olsun. *X*ₜ = *x* ve *X*₁ = *x*₁ verilince *X*₀ = (*x* − *tx*₁)/(1 − *t*) ve *X*₁ − *X*₀ = (*x*₁ − *x*)/(1 − *t*). Dolayısıyla

![Formül: v^X(x,t)=\frac{\hat x_1(x,t)-x}{1-t},\qquad \hat x_1(x,t)=\mathbb E[X_1\mid X_t=x],\qquad p(x_1\mid X_t=x)\propto\pi_1(x_1)\exp\!\Big(-\frac{\|x-tx_1\|^2}{2(1-t)^2}\Big).](gorsel/k2-form-04.png)

Bu, RF (4)'ün Gauss durumudur. Üstel terim, *X*ₜ'nin *x*₁ verilince 𝒩(*tx*1, (1 − *t*)2*I*) olmasından gelir (Konu 1'de Gauss koşullu yol). İki noktalı veri {+1, −1} için sonsal ağırlıkların logaritmik oranı ln(*w*₊/*w*₋) = ((*x* + *t*)² − (*x* − *t*)²)/(2(1 − *t*)²) = 2*xt*/((1 − *t*)²) olur; *w*₊ − *w*₋ = tanh((1/2) ln(*w*₊/*w*₋)). Sonuç:

![Formül: \hat x_1(x,t)=\tanh\!\Big(\frac{xt}{(1-t)^2}\Big),\qquad v^X(x,t)=\frac{\tanh\big(xt/(1-t)^2\big)-x}{1-t}.](gorsel/k2-form-05.png)

İki uç durum önemlidir. *t* = 0'da *X*₀ ve *X*₁ bağımsız olduğundan *x̂*1 = 𝔼[*X*1] ve *v**X*(*x*, 0) = 𝔼[*X*1] − *x*. Bu hızla **tek Euler adımı** *x* + *v**X*(*x*, 0) = 𝔼[*X*1] verir: bütün gürültü örnekleri veri ortalamasına gider (RF Şekil 5). Hata 2'de ölçeceğiz. *t* → 1'de payda 1 − *t* → 0 olur; `v^X` yalnız [0, 1) üzerinde tanımlıdır ve ODE'nin tek çözümü için [0, *a*], `a< 1`, üzerinde Lipschitz yeter (RF §2.2).

#### 2. Nedensel ODE aynı marjinalleri korur (Teorem 3.3)

**İddia.** *X* "rectifiable" ise (hız yerel sınırlı, `Z_t = Z_0 + ∫_0^t v^X (Z_s, s)ds` integral denkleminin çözümü var ve tek: RF Tanım 3.2), her *t* için Law(*Z*ₜ) = Law(*X*ₜ).

![Türetme kartı: 2. Nedensel ODE aynı marjinalleri korur (Teorem 3.3)](gorsel/k2-tur-01.png)

*Türetme kartı: Nedensel ODE aynı marjinalleri korur (Teorem 3.3) (adımlar numaralı).*

**Sonuçlar.** (i) *t* = 0 ve *t* = 1: (*Z*₀, *Z*₁), *π*₀ ve *π*₁ marjinalleriyle geçerli bir eşleşmedir. (ii) Yalnız *zaman marjinalleri* eşit; bütün yolun dağılımı farklıdır. *X* nedensel olmayan, Markov olmayan, rastgele bir süreçtir; *Z* onu nedenselleştirir, Markov yapar ve rastgeleliği kaldırır (RF §2.2). (iii) Teklik, yörüngelerin `t< 1` için kesişmemesi demektir; doğrular kesişir, akış kesişmez. Bu yüzden akış kesişme noktalarında doğruları "yeniden bağlar" (RF Şekil 2). (iv) *X*₀|*X*₁ = *x*₁'in yoğunluğu yoksa `v^X` iyi tanımlı olmayabilir; çare *X*₀'a bağımsız küçük Gauss gürültü eklemektir (RF §2.2). *X*0 ∼ 𝒩(0, *I*) için sorun yoktur.

#### 3. Dışbükey taşıma maliyeti artmaz (Teorem 3.5)

**İddia.** (*X*₀, *X*₁) rectifiable ve (*Z*₀, *Z*₁) = Rectify((*X*₀, *X*₁)) ise her dışbükey *c*:ℝ*d* → ℝ için 𝔼[*c*(*Z*1 − *Z*0)] ≤ 𝔼[*c*(*X*1 − *X*0)].

![Türetme kartı: 3. Dışbükey taşıma maliyeti artmaz (Teorem 3.5)](gorsel/k2-tur-02.png)

*Türetme kartı: Dışbükey taşıma maliyeti artmaz (Teorem 3.5) (adımlar numaralı).*

İki Jensen eşitsizliğinin ilki, doğruların *yeniden bağlanmasından* (üçgen eşitsizliği, *c* = ‖·‖ için: ‖*Z*₁ − *Z*₀‖ ≤ yol uzunluğu); ikincisi ortalama almaktan gelir. *c* her dışbükey için tutar: Rectify, *her* dışbükey maliyette aynı anda azalmama sağlar (Pareto), belirli bir *c*'yi hedeflemez. İkinci dereceden maliyet *c* = ‖·‖² için eşitlik farkı bölüm 4'te tam olarak hesaplanır.

#### 4. Düzlük, kesişme ölçüsü ve özdeşlik

**Düz akış.** *dZ*ₜ = *v*(*Z*ₜ, *t*)*dt* akışı *düz*tür (sabit hızla) eğer hemen her yerde *Z*ₜ = *tZ*₁ + (1 − *t*)*Z*₀ ise; denk olarak *v*(*Z*ₜ, *t*) = *Z*₁ − *Z*₀ her yol boyunca sabit. Düz akışta tek Euler adımı *Z*₁ = *Z*₀ + *v*(*Z*₀, 0) tamdır; Euler *N* adımda da tam olur, çünkü hız yol boyunca sabit (RF §2.2). Düz olmak ODE için kolay bir koşul değildir: *v* sabit kalmalıdır, yani zincir kuralıyla

![Formül: 0=\frac{d}{dt}v(Z_t,t)=\partial_tv(Z_t,t)+\partial_zv(Z_t,t)\,\dot Z_t=\partial_tv+(\partial_zv)\,v,](gorsel/k2-form-06.png)

yani *v* sönümsüz Burgers denklemini sağlar (RF §2.2). Bölüm 5'te bunu iki noktalı örnekte doğrulayacağız.

**Düzlük ölçüsü** (RF (3)): sürekli türevlenebilir her *Z* için

![Formül: S(Z)=\int_0^1\mathbb E\big\|(Z_1-Z_0)-\dot Z_t\big\|^2dt.](gorsel/k2-form-07.png)

*S*(*Z*) = 0 tam düzlük demektir. *S* küçükse yol "yaklaşık düz" ve az adımla izlenebilir. *Ż*ₜ'yi *v*(*Z*ₜ, *t*) ile yazabilirsin. Kodda yolu RK4 ile 40 adımda izler, *Ż*ₜ'yi ağın çıkışından alır ve integrali yamuk kuralıyla hesaplarız.

**Kesişme ölçüsü** (RF (12)): *V*((*X*0, *X*1)) = ∫0¹𝔼‖*X*1 − *X*0 − 𝔼[*X*1 − *X*0|*X**t*]‖2*dt*. *V* = 0 demek, her *X*ₜ noktasından tek bir doğrunun geçmesi, yani doğruların kesişmemesidir.

**Teorem 3.6 (düz eşleşme).** (*X*₀, *X*₁) için şunlar denktir: (1) bir kesin dışbükey *c* için 𝔼[*c*(*Z*1 − *Z*0)] = 𝔼[*c*(*X*1 − *X*0)]; (2) (*X*₀, *X*₁) = (*Z*₀, *Z*₁), yani Rectify'ın sabit noktası; (3) *Z* = *X*; (4) *V* = 0. Bu durumda eşleşme *düz* (straight) ya da tam düzeltilmiş denir. İspat zinciri RF'te: 3⇒2⇒1 açık; 1⇒4: bölüm 3'ün Jensen'leri eşitlik olur ve *c* kesin dışbükey olduğundan *X*1 − *X*0 = 𝔼[*X*1 − *X*0|*X**t*]; 4⇒3: *V* = 0 ise `∫_0^s (X_1 − X_0)dt = ∫_0^s v^X (X_t, t)dt`, yani `X_t = X_0 + ∫_0^t v^X (X_s, s)ds`; *Z* aynı denklemi sağlar ve çözüm tek olduğundan *X* = *Z*.

**Özdeşlik (RF (13), *c* = ‖·‖²).**

![Formül: \mathbb E\|X_1-X_0\|^2-\mathbb E\|Z_1-Z_0\|^2=S(Z)+V((X_0,X_1)).](gorsel/k2-form-08.png)

**Dikkat.** Makale metni (13)'ü karesiz yazar (𝔼[‖*X*1 − *X*0‖]); ispatın dayandığı *c*(*x*) = ‖*x*‖² olduğundan doğru ifade karelidir. Aşağıdaki türetme karelidir ve sayıyla doğrulanır.

![Türetme kartı: 4. Düzlük, kesişme ölçüsü ve özdeşlik](gorsel/k2-tur-03.png)

*Türetme kartı: Düzlük, kesişme ölçüsü ve özdeşlik (adımlar numaralı).*

**Teorem 3.7 (*O*(1/*K*) düzleşme).** Özdeşliği her reflow adımına uygula: 𝔼‖*Z**k*1 − *Z**k*0‖2 − 𝔼‖*Z**k* + 1₁ − *Z**k* + 1₀‖2 = *S*(*Z**k* + 1) + *V*((*Z**k*0, *Z**k*1)). *k* = 0, …, *K* − 1 için topla (teleskop) ve son terimin ≥ 0 olduğunu kullan:

![Formül: \sum_{k=1}^{K}S(Z^k)+\sum_{k=0}^{K-1}V((Z^k_0,Z^k_1))\le\mathbb E\|X_1-X_0\|^2\ \Longrightarrow\ \min_{1\le k\le K}\big(S(Z^k)+V((Z^{k-1}_0,Z^{k-1}_1))\big)\le\frac{\mathbb E\|X_1-X_0\|^2}{K}.](gorsel/k2-form-09.png)

Terimler negatif olmadığından toplam sınırlıdır; en küçük terim ortalamadan büyük olamaz. (RF §2.2'deki özet ifade *k* = 0'ı da kapsar; *Z*⁰ = *X* doğrusal olduğu için *S*(*Z*⁰) = 0 ve orada bilgi taşımaz. Bilgi taşıyan ifade §3.3'tedir.) Uyarı: bu sınır *tam* `v^X` için geçerlidir. Gerçek ağla her turda yaklaşım hatası birikir; makale çok tur önermez (RF §2.2).

**Düz ile optimal aynı şey değil.** Her *c*-optimal eşleşme (*c* kesin dışbükey) düzdür (Teorem 3.8). Ters yön yalnız bir boyutta doğrudur: Lemma 3.9: ℝ'de eşleşme düzdür ⇔ deterministik ve monotondur; Teorem 3.10: düz eşleşme varsa tektir. *d* ≥ 2'de düz bir eşleşme optimal olmayabilir; hız alanındaki dönel bileşen maliyeti artırır. Hız alanını *v* = ∇*f* gradyanıyla sınırlarsan sabit nokta kuadratik optimal eşleşme olur (RF §3.4, ayrı bir çalışmaya atıfla).

#### 5. Reflow, tek adım ve damıtma

**Algoritma (RF Algoritma 1).** (1) (*X*₀, *X*₁) ∼ *π*₀×*π*₁ çiz, *v*¹'i (1)'le eğit; *Z*¹ bu akıştır. (2) *Z*₀¹ = *X*₀'dan başla, ODE'yi çöz, (*Z*₀¹, *Z*₁¹) çiftlerini üret. (3) *v*²'yi aynı kayıpla, ama bu çiftlerle eğit (makale ağırlıkları önceki akıştan başlatır); *Z*² bu akıştır. (4) İstenirse tekrarla. (5) İsteğe bağlı: *T̂* ağını *Z*₁ᵏ ≈ *T̂*(*Z*₀ᵏ) için *damıt*. Damıtma kaybı 𝔼‖(*Z**k*1 − *Z**k*0) − *v*(*Z**k*0, 0)‖2, yani (1)'in *t* = 0 terimidir (*T̂*(*z*₀) = *z*₀ + *v*(*z*₀, 0)).

**Reflow ile damıtma aynı şey değil.** Damıtma eşleşmeyi *aynen* öğrenir: *Z*ᵏ'nin maliyeti ve eğriliği yerinde kalır. Reflow *yeni, daha düşük maliyetli ve daha düz* bir eşleşme üretir. Damıtma yalnız son aşamada, tek adım isteyince kullanılır (RF §2.2).

**Bir boyutlu kapalı çözüm.** *X*0 ∼ 𝒩(0, 1), *X*₁ ∈ {+1, −1} eşit olasılıkla ve bağımsız. Hız alanı bölüm 1'deki gibi. Simetriden `v^X (0, t) = 0`: *x* = 0 bir yörüngedir; teklik gereği hiçbir yörünge onu kesemez; işaret(*Z*ₜ) = işaret(*z*₀) sabit. *x* > 0 için *t* → 1'de tanh'ın argümanı → ∞ olur ve *v* → (1 − *x*)/(1 − *t*); *d*(*x* − 1)/*dt* = −(*x* − 1)/(1 − *t*) çözümü *x* − 1 ∝ (1 − *t*) → 0. Yani

![Formül: Z_1=\mathrm{sign}(Z_0).](gorsel/k2-form-10.png)

Akışın eşleşmesi deterministik ve monotondur (Lemma 3.9: düz). Maliyet: 𝔼(*Z*1 − *Z*0)2 = 𝔼*Z*1² + 𝔼*Z*0² − 2 𝔼[*Z*0 sign(*Z*0)] = 1 + 1 − 2 𝔼|*Z*0| = 2 − 2√(2/π) = 0,4042 (𝔼|*Z*0| = √(2/π)). Bağımsız eşleşmede 𝔼(*X*1 − *X*0)2 = 1 + 1 − 0 = 2. Düz yolda *Z*ₜ = (1 − *t*)*z*₀ + *t* sign(*z*₀); *z*₀ = (*x* − *ts*)/(1 − *t*), *s* = sign(*x*) yerine konunca

![Formül: v^{(2)}(x,t)=s-z_0=\frac{\mathrm{sign}(x)-x}{1-t}.](gorsel/k2-form-11.png)

Burgers denklemi: ∂ₜ*v* = (*s* − *x*)/((1 − *t*)²), ∂ₓ*v* = −1/(1 − *t*); *v*∂ₓ*v* = −(*s* − *x*)/((1 − *t*)²); toplam sıfır. Düzdür ve *Z*² için (*Z*₀, sign*Z*₀) çiftlerinin doğruları kesişmez: *V* = 0, eşleşme Rectify'ın sabit noktasıdır (Teorem 3.6). İkinci reflow bu eşleşmeyi değiştirmez.

#### 6. Gauss gürültülü rectified flow bir difüzyon takvimidir

*X*0 = ε ∼ 𝒩(0, *I*), *X*₁'den bağımsız olsun: *x*ₜ = *tx*₁ + (1 − *t*)*ε*. Difüzyon dilinde *α*ₜ = *t*, *σ*ₜ = 1 − *t*. Üç sonuç:

**(a) *v*, *ε* ve *x*₁ tahminleri.** *v* = *x*₁ − *ε* ve *x*ₜ = *tx*₁ + (1 − *t*)*ε* iki doğrusal denklemdir. *x*₁ = *ε* + *v* yerine yaz: *x*ₜ = *ε* + *tv*. Dönüşümler:

![Formül: \epsilon=x_t-t\,v,\qquad x_1=x_t+(1-t)\,v,\qquad v=x_1-\epsilon.](gorsel/k2-form-12.png)

Tahminler için aynıdır (doğrusal): *ε̂* = *x*ₜ − *tv̂*, *x̂*₁ = *x*ₜ + (1 − *t*)*v̂*, ve *tx̂*₁ + (1 − *t*)*ε̂* = *x*ₜ. Hatalar: *ε̂* − *ε* = −*t*(*v̂* − *v*) ve *x̂*₁ − *x*₁ = (1 − *t*)(*v̂* − *v*). Buradan kayıpların denkliği:

![Formül: \|\hat v-v\|^2=\frac{\|\hat\epsilon-\epsilon\|^2}{t^2}=\frac{\|\hat x_1-x_1\|^2}{(1-t)^2}.](gorsel/k2-form-13.png)

Yani *v*-kaybı, *ε*-kaybının 1/*t*² ile ağırlıklanmışıdır: gürültü ucunda (*t* → 0) *ε*'a göre çok ağır, veri ucunda (*t* → 1) *x*₁'e göre çok ağırdır. Progressive Distillation'ın *v*'si (VP için *αε* − *σx*) başka bir nesnedir; dönüşümleri karıştırma.

**(b) SNR.** SNRₜ = *α*ₜ²/*σ*ₜ² = *t*²/(1 − *t*)², *λ*ₜ = ln SNRₜ = 2 ln(*t*/(1 − *t*)) = 2 logit(*t*), *λ*′ₜ = 2/(*t*(1 − *t*)). Doğrusal yolda SNR *t* = 0,5'te 1, *t* = 0,25'te 1/9, *t* = 0,9'da 81'dir (kodda tablo). SD3 gösterimiyle (`a_t = 1 − t_SD3`, `b_t = t_SD3`) log-SNR zamanla azalır: `λ'< 0` ve `λ′ = −2/(t_SD3 (1 − t_SD3))`. Buradan `w_t = −(1/2)λ′_t b_t^2 = t_SD3/(1 − t_SD3)` çıkar; bu, SD3 (13) altındaki `w_t^RF = t/(1 − t)`'dir. Bizim zamanımızda (1 − *t*)/*t* olur. Bu ağırlık 1/2|*λ*′|*dt* ölçüsüne göredir: 1/2|*λ*′ₜ|·(1 − *t*)/*t* = 1/*t*², yani (a)'daki 1/*t*² ile tutarlı.

**(c) DDIM ile tam eşdeğerlik.** *s*ₜ² = *t*² + (1 − *t*)² ve *ᾱ*ₜ = *t*²/*s*ₜ² alalım. *y*ₜ: = *x*ₜ/*s*ₜ = √(*ᾱ*ₜ) *x*₁ + √(1 − *ᾱ*ₜ) *ε* (VP biçimi; 1 − *ᾱ*ₜ = (1 − *t*)²/*s*ₜ²). DDIM *η* = 0 adımı (DDIM (12)): `y_(t′) = √(ᾱ_(t′)) x̂_1 + √(1 − ᾱ_(t′)) ε̂`. `s_(t′)` ile çarp:

![Formül: x_{t'}=t'\hat x_1+(1-t')\hat\epsilon=t'\big(x_t+(1-t)\hat v\big)+(1-t')\big(x_t-t\hat v\big)=x_t+(t'-t)\,\hat v.](gorsel/k2-form-14.png)

Bu, rectified flow'un Euler adımıdır (`x_(t′) = x_t + (t′ − t)v̂`). Yani *x* = *s* *y* değişkeninde DDIM adımı **her adım uzunluğu için** Euler adımıyla aynıdır; yalnızca ölçek *s*ₜ farkı var. Fark yazım ve zaman kuralındadır, algoritmada değil. Kodda tam sonsal ortalamalarla 10000 örnekte fark makine yuvarlama düzeyindedir (kod bölüm 4 çıktısı).

Peki neden rectified flow "difüzyondan farklı" sayılıyor? Üç neden: (1) takvim *α*ₜ = *t*, *σ*ₜ = 1 − *t* *doğrusal* (*α*² + *σ*² ≠ 1); standart VP takvimi (*β*ₜ = √(1 − *α*ₜ²)) yolları eğri yapar ve reflow ile düzleşmez (RF §2.3.1; Şekil 4); RF'in *α*ₜ = *t*'yi VP ODE'ye koyması hızı düzgün yapar ve aynı yörüngeleri korur (Şekil 5, son sütun). (2) Hedef *v* ve ağırlık 1/*t*² (a). (3) **Reflow, difüzyonun dışındadır**: difüzyonda *X*₀ ve *X*₁ hep bağımsızdır; reflow eşleşmeyi değiştirir. RF Önerme 3.11: bütün olasılık akışı ODE'leri *X*ₜ = *α*ₜ*X*₁ + *β*ₜ*ξ* ile doğrusal olmayan rectified flow'un özel durumudur.

#### 7. SD3'ün logit-normal zaman örneklemesi

Eğitimde *t* ∼ *U*[0, 1] yerine yoğunluğu *π*(*t*) olan bir dağılımdan örneklersen, beklenen kayıp ∫₀¹ *π*(*t*) ℓ(*t*) *dt* olur: düzgün örneklemede ağırlığı *π*(*t*) olan kayıp. SD3 §3.1, (18): `w_t^π = (t/(1 − t))π(t)` (SD3 zamanında; bizde ((1 − *t*)/*t*)*π*(*t*)). Bu ağırlık, kaybın 1/2|*λ*′|-ölçülü *ε*-biçiminde yazılmış hâlidir (bölüm 6(b)); *v*-kaybında etkin ağırlık yalnız *π*(*t*)'dir. Mantık: ağ *v*'yi *t*'nin her yerinde eşit zorlukta öğrenmez. *t* = 0'da en iyi tahmin 𝔼[*X*1]'dir, *t* = 1'de 𝔼[*X*0]'dir (SD3 §3.1); uçlarda öğrenilecek şey azdır, ortada çoktur. Ölçüm (kod bölüm 6): 1-rectified flow kaybı *t* ∈ [0,0; 0,1) diliminde 1,1126 (taban Var(*X*₁) = 1,0006), [0,5; 0,6)'da 2,4680'dir.

**Yoğunluk.** *u* ∼ 𝒩(*m*, *s*2) ve *t* = *σ*(*u*) = 1/(1 + *e*⁻ᵘ) olsun. *dt*/*du* = *t*(1 − *t*), *u* = logit(*t*). Değişken değişimi: π(*t*) = 𝒩(logit *t*; *m*, *s*2)·|*du*/*dt*|:

![Formül: \pi_{\ln}(t;m,s)=\frac1{s\sqrt{2\pi}}\,\frac1{t(1-t)}\exp\!\Big(-\frac{(\mathrm{logit}(t)-m)^2}{2s^2}\Big)\qquad\text{(SD3 (19))}.](gorsel/k2-form-15.png)

Uçlarda yoğunluk sıfıra gider (*π*(0,01) = 0,0010); orta kısım ağırlık kazanır: *m* = 0, *s* = 1 için *P*(0,25 < *t* < 0,75) = 2Φ(ln 3) − 1 = 0,7281 (düzgünde 0,5), `P(t< 0,1 veya t>0,9)=0,0280` (düzgünde 0,2). *m* konumu belirler: `m< 0` SD3 zamanında veriye, *m* > 0 gürültüye doğru. Zaman kuralı farkına dikkat: `t_SD3 = 1 − t` ve logit(1 − *t*) = −logit(*t*); bu yüzden bizim kuralımızda *m*'nin işareti ters döner. *m* = 0 simetriktir ve etkilenmez.

**SNR yorumu.** *λ* = 2 logit(*t*) olduğundan logit-normal *t*, *normal dağılımlı log-SNR* demektir: λ ∼ 𝒩(2*m*, (2*s*)2). Bu, EDM'nin log-normal *σ* örneklemesine benzer bir yapıdır (SD3 (15): λ*t* ∼ 𝒩(−2*P**m*, (2*P**s*)2)).

![Düzgün ve logit-normal zaman yoğunluğu](gorsel/k2-sek-03.png)

*Şekil 3. Zaman örnekleme yoğunluğu *π*(*t*). Düz çizgi: logit-normal (*m* = 0, *s* = 1); kesikli: düzgün. Logit-normal'de *P*(0,25 < *t* < 0,75) = 0,728 (düzgünde 0,5); uçlarda yoğunluk sıfıra gider. *m* = 0 için *t* ↦ 1 − *t* altında simetrik: SD3 ve bu dersin zaman kuralı arasındaki fark etki etmez.*

**SD3 sonuçları.** SD3 §5.1.1, Tablo 1: ortalama sırada `rf/lognorm(0.00, 1.00)` 1,54 ile birinci, düzgün zamanlı `rf` 5,67. Tablo 2 (25 adım, FID): ImageNet 45,78 (düzgün: 49,70), CC12M 89,91 (düzgün: 94,90). Bizim 2B oyuncakta (kod bölüm 8) fark yok: bu, SD3 sonucunu çürütmez; yüksek boyutlu görüntü verisi başka bir rejimdir.

#### 8. Flow Straight and Fast: deneyler

RF §5: oyuncak örneklerde `v^X` parametrik olmayan Nadaraya-Watson tahmincisiyle (5) hesaplanır (*h* = 1, *m* = 100). CIFAR-10'da DDPM++ U-Net, koşulsuz üretim, Tablo 1. Tam çözülen ODE'de (RK45): 1-rectified flow FID 2,58, recall 0,57, 127 NFE; 2-rectified 3,36, 110 NFE; 3-rectified 3,96, 104 NFE; VP ODE 3,93, 140 NFE. Tek Euler adımı (*N* = 1):

![Tablo](gorsel/k2-tab-02.png)

Okuma: (i) 1-rectified flow'dan tek adım bozuktur (FID 378); bir reflow 12,21'e indirir; damıtma 4,85'e. (ii) Reflow az adımda yardım eder, çok adımda (RK45) FID 2,58 → 3,36 → 3,96 kötüleşir: `v^X` tahmin hatası birikir. (iii) Damıtılmış 2-rectified flow FID 4,85 ile aynı U-Net mimarisindeki en iyi tek adımlı üreteci (TDPM, 8,91) geçer (RF §5.2). Şekil 10: 2-rectified flow'da *ẑ*₁ᵗ = *z*ₜ + (1 − *t*)*v*(*z*ₜ, *t*) tahmini *t*'den neredeyse bağımsızdır (yol düz); 1-rectified flow'da değildir ama *t* ≈ 0,1'de anlaşılır görüntü verir. Bu ders bu eğilimleri 2B veride kendi ağımızla yeniden üretiyor (kod bölümü).

### Elle örnek: iki doğru bir noktada kesişir

Veri *X*₁ ∈ {+1, −1}, *X*0 ∼ 𝒩(0, 1), bağımsız. Her ara sayı kodla doğrulanır (kod bölümü, çıktı 1-4).

![Türetme kartı: ](gorsel/k2-tur-04.png)

*Türetme kartı:  (adımlar numaralı).*

### Kod

Dosya: `asama-6/kod/0017_rectified_flow.py`. Yalnız CPU (2B veri, küçük MLP); GPU kilidi gerekmez. Ders 6.1, Konu 5'ten `iki_ay` ve `aylara_uzaklik` içe aktarılır. `HizAgi`, Konu 1'deki hız ağının aynısıdır; `kesit_w1` Konu 1'deki ölçüttür (aynı tohum ve yönler; veri taban değeri aynı 0,0210 çıkar). Dokuz bölüm: (1) elle örnek; (2) *Z*₁ = sign(*Z*₀) ve maliyet; (3) *S*, *V* ve özdeşlik; (4) *v*/*ε*/*x*₁, SNR ve DDIM = Euler; (5) logit-normal yoğunluğu; (6) iki ay: 1-, 2-, 3-rectified flow, maliyet, düzlük, Euler taraması; (7) tek adım damıtma; (8) zaman örneklemesi karşılaştırması; (9) şekiller. Toplam süre bu makinede 245 sn.

Çalıştırma:

```
asama-5/.venv-gpu/Scripts/python.exe -X utf8 asama-6/kod/0017_rectified_flow.py > asama-6/kod/cikti/0017_cikti.txt
```

#### Başlangıç: RK4 ve 1B hız alanları

```
def rk4(f, x, t0, t1, n):
    """Sabit adımlı dördüncü mertebe Runge-Kutta; f(t, x) -> dx/dt."""
    h = (t1 - t0) / n
    t = t0
    for _ in range(n):
        k1 = f(t, x)
        k2 = f(t + h / 2, x + h / 2 * k1)
        k3 = f(t + h / 2, x + h / 2 * k2)
        k4 = f(t + h, x + h * k3)
        x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        t += h
    return x
```

```
def u_marj(t, x):
    """1B, X0 ~ N(0,1), X1 in {+1,-1}: v(x,t) = E[X1 - X0 | X_t = x] = (tanh(x t/(1-t)^2) - x)/(1-t)."""
    return (torch.tanh(x * t / (1 - t) ** 2) - x) / (1 - t)


def v_iki(t, x):
    """Bir düzeltmeden sonraki alan (Z1 = işaret(Z0)): v(x,t) = (işaret(x) - x)/(1-t)."""
    return (torch.sign(x) - x) / (1 - t)


def npdf(x):
    return math.exp(-0.5 * x * x) / SQ2PI
```

#### 1. Elle örnek

```
1. Elle örnek: iki doğru t = 0,5'te x = 0,25 noktasında kesişir
doğru A: x0 = -0.5, x1 = +1.0;  doğru B: x0 = +1.5, x1 = -1.0
t = 0,5 konumları: A 0.2500   B 0.2500
hızlar X1 - X0: A +1.5000   B -2.5000
gürültü yoğunlukları N(x0) A: 0.352065   B: 0.129518   oran = 2.718282  (e = 2.718282)
sonsal ağırlıklar A: 0.731059   B: 0.268941
marjinal hız v(0,25; 0,5) = 0.731059 * 1.5000 + 0.268941 * -2.5000 = 0.424234
kapalı biçim (tanh(0,5) - 0,25)/0,5 = 0.424234
akış, z0 = -0.5 (doğru A): Z_0,5 = -0.3980 (doğru üzerinde +0.2500);  Z_0,999 = -0.9987
akış, z0 = +1.5 (doğru B): Z_0,5 = +1.0569 (doğru üzerinde +0.2500);  Z_0,999 = +1.0001
```

Her sayı bölüm "Elle örnek"teki adımlarla aynıdır. Akış A'nın başlangıcından −1'e gider; doğrunun hedefi +1 idi.

#### 2. Bir düzeltme sonrası eşleşme

```
2. Bir düzeltme sonrası eşleşme: Z1 = işaret(Z0), maliyet ve tek adım
RK4 (4000 adım) ile t = 0,999'a kadar akıtıldı, 400000 örnek
işaret(Z_0,999) = işaret(z0) oranı = 1.000000
en büyük | |Z_0,999| - 1 | = 0.006039
E(Z1 - Z0)^2 = 0.4043   kuram 2 - 2 sqrt(2/pi) = 0.4042
bağımsız eşleşme: E(X1 - X0)^2 = 1 + 1 = 2   (benzetim: 2.0006)
2-rectified alan, tek Euler adımı z0 + v(z0, 0): en büyük |sonuç - işaret(z0)| = 0.00e+00
örnek z0 = 0,7: Z_t = 0,7 + 0,3 t;  v_iki(0,5; Z_0,5 = 0,85) = 0.3000  (Z1 - Z0 = 0,3000)
```

*Z*₁ = sign(*Z*₀) tüm örneklerde tutar. *t* = 0,999'da ||*Z*| − 1| en çok 0,006'dır: *x* − 1 ∝ (1 − *t*) çözümünün kalıntısıdır.

#### 3. Düzlük, kesişme ve özdeşlik

```
3. Düzlük S, kesişme ölçüsü V ve özdeşlik: E|X1-X0|^2 - E|Z1-Z0|^2 = S(Z) + V
V(X0,X1) = integral E|X1 - X0 - v(X_t,t)|^2 dt = 1.017602   (kuadratür: Gauss-Hermite 200 x Gauss-Legendre 400)
integral E v(X_t,t)^2 dt = 0.982398   S(Z) = M - E|Z1-Z0|^2 = 0.578167
benzetim: E|Z1-Z0|^2 = 0.403418   S(Z) = 0.578928
sol taraf  E|X1-X0|^2 - E|Z1-Z0|^2 = 1.595769
sağ taraf  S(Z) + V               = 1.595769   (benzetimli S ile: 1.596529)
2-rectified akış (Z1 = işaret(Z0)): her yörüngede v = işaret(z0) - z0 sabit => S = 0;
  V = E|X1-X0|^2 - integral E v^2 dt = 0.404231 - 0.404231 = 0 (çiftin doğruları kesişmez)
```

Özdeşlik (13) sayıyla tutuyor: kuadratürde iki taraf 1,595769'da eşleşir. Benzetimle ölçülen *S* ile fark 7,6·10⁻⁴.

#### 4. Difüzyon takvimi: dönüşümler, SNR, DDIM = Euler

```
4. Gauss gürültülü rectified flow = difüzyon takvimi (alpha_t = t, sigma_t = 1 - t)
     t   SNR=t^2/(1-t)^2  lambda=ln SNR  abar (VP eşleşen)  (1-t)/t ağırlık
  0.10            0.0123        -4.3944             0.0122           9.0000
  0.25            0.1111        -2.1972             0.1000           3.0000
  0.50            1.0000         0.0000             0.5000           1.0000
  0.75            9.0000         2.1972             0.9000           0.3333
  0.90           81.0000         4.3944             0.9878           0.1111
```

```
dönüşüm denetimi (t = 0,3): en büyük |eps - (x_t - t v)| = 1.11e-16, en büyük |x1 - (x_t + (1-t) v)| = 1.11e-16
t = 0,5, x = 0,25: x1_hat = tanh(0,5) = 0.462117   eps_hat = (x - t x1_hat)/(1-t) = 0.037883   v_hat = x1_hat - eps_hat = 0.424234   (bölüm 1: 0.424234)
eps_hat = x - t v_hat = 0.037883   x1_hat = x + (1-t) v_hat = 0.462117
DDIM (eta = 0, abar_t = t^2/(t^2+(1-t)^2)) ve rectified flow Euler: aynı zaman ızgarası, aynı gürültü, 10000 örnek
   N   en büyük |fark|  ortalama |son nokta|
   1          0.00e+00              0.000000
   2          2.22e-16              0.558077
   4          3.33e-16              0.952043
   8          1.22e-15              0.999105
  20          0.00e+00              1.000000
```

Dönüşümler yuvarlama düzeyinde (10⁻¹⁶). DDIM adımı ile Euler adımı arasındaki fark tüm *N* için ≤ 1,2·10⁻¹⁵: bölüm 6(c)'deki cebirin sayısal kanıtıdır. *N* = 1 için her ikisi de 𝔼[*X*1] = 0'a gider (|*x*| ortalaması 0).

#### 5. Logit-normal zaman yoğunluğu

```
5. Zaman örneklemesi: logit-normal yoğunluğu (m = 0, s = 1) ve ağırlık
      t   düzgün  logit-normal   w=(1-t)/t     w*pi
   0.01   1.0000        0.0010     99.0000   0.1037
   0.05   1.0000        0.1101     19.0000   2.0910
   0.10   1.0000        0.3966      9.0000   3.5692
   0.25   1.0000        1.1637      3.0000   3.4910
   0.50   1.0000        1.5958      1.0000   1.5958
   0.75   1.0000        1.1637      0.3333   0.3879
   0.90   1.0000        0.3966      0.1111   0.0441
   0.99   1.0000        0.0010      0.0101   0.0000
P(0,25 < t < 0,75): düzgün 0,5000   logit-normal 0.7278  (kuram 2 Phi(ln 3) - 1 = 0.7281)
P(t < 0,1 veya t > 0,9): düzgün 0,2000   logit-normal 0.0280  (kuram 2 (1 - Phi(ln 9)) = 0.0280)
```

#### Hız ağı, eğitim ve örnekleyiciler (iki ay)

```
class HizAgi(nn.Module):
    """Ders 0016'daki hız ağının aynısı: (x, t) -> v."""

    def __init__(self, d=2, h=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d + 1, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(),
                                 nn.Linear(h, h), nn.SiLU(), nn.Linear(h, d))

    def forward(self, x, t):
        if not torch.is_tensor(t):
            t = torch.full((x.shape[0], 1), float(t))
        return self.net(torch.cat([x, t.reshape(-1, 1)], 1))
```

```
def egit(model, ornekle, tornekle, gen, adim=8000, B=1024, lr=2e-3):
    """Rectified flow kaybı (1): E | (x1 - x0) - v(t x1 + (1-t) x0, t) |^2. Son 500 adımın kayıp ortalamasını verir."""
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, adim)
    son = []
    for i in range(1, adim + 1):
        x0, x1 = ornekle(B, gen)
        t = tornekle(B, gen)
        xt = t * x1 + (1 - t) * x0
        kayip = ((model(xt, t) - (x1 - x0)) ** 2).sum(1).mean()
        opt.zero_grad()
        kayip.backward()
        opt.step()
        sch.step()
        if i > adim - 500:
            son.append(kayip.item())
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return float(np.mean(son))


def bagimsiz(B, gen):
    return torch.randn(B, 2, generator=gen), d5.iki_ay(B, gen=gen)


def cift_havuzu(z0, z1):
    def ornekle(B, gen):
        i = torch.randint(0, z0.shape[0], (B,), generator=gen)
        return z0[i], z1[i]
    return ornekle


def duzgun_t(B, gen):
    return torch.rand(B, 1, generator=gen)


def logit_normal_t(B, gen):
    return torch.sigmoid(torch.randn(B, 1, generator=gen))
```

```
@torch.no_grad()
def akit(m, x, n=50, bitis=1.0):
    """RK4 ile dx/dt = v(x,t), t = 0'dan `bitis`e (n adım, 4n ağ çağrısı)."""
    return rk4(lambda t, z: m(z, t), x, 0.0, bitis, n)


@torch.no_grad()
def euler(m, x, n):
    h = 1.0 / n
    for k in range(n):
        x = x + h * m(x, k * h)
    return x


@torch.no_grad()
def yorunge(m, x, n=40):
    """Euler değil RK4 ile n adımda yörünge: t_k düğümlerinde (z_k, v(z_k, t_k))."""
    h = 1.0 / n
    zs, vs = [x], [m(x, 0.0)]
    for k in range(n):
        x = rk4(lambda t, z: m(z, t), x, k * h, (k + 1) * h, 1)
        zs.append(x)
        vs.append(m(x, (k + 1) * h))
    return torch.stack(zs), torch.stack(vs)


def duzluk(m, x0, n=40):
    """S(Z) = integral_0^1 E | (Z1 - Z0) - v(Z_t, t) |^2 dt, denklem (3); yamuk kuralı."""
    zs, vs = yorunge(m, x0, n)
    d = zs[-1] - zs[0]
    ik = ((vs - d) ** 2).sum(2).mean(1)
    return float(torch.trapezoid(ik, dx=1.0 / n))
```

#### 6. İki ay: 1-, 2-, 3-rectified flow

Her tur 8000 adım, batch 1024, AdamW, kosinüs öğrenme hızı. Tur 1 bağımsız eşleşmeden (lr = 2·10⁻³); tur 2 ve 3 bir önceki akışın 200000 çiftiyle, önceki ağırlıklardan başlatılarak (lr = 10⁻³). Çiftler RK4 ile 50 adımda (200 ağ çağrısı) üretilir; 200 adımla farkı 2,8·10⁻⁵.

```
gürültü tabanı: iki bağımsız veri örneği arasında SW1 = 0.0210; verinin aylara uzaklığı ortalaması = 0.0407
bağımsız eşleşme (X0, X1): E|X1 - X0|^2 = 3.3111  (200000 çift)
en iyi atama (Macar yöntemi, 3000 + 3000 nokta): ortalama |x1 - x0|^2 = 0.7775  (alt sınır için yaklaşık W2^2; küçük n yukarı yanlı)
1-rectified flow: eğitim kaybı (son 500 adım ort.) = 1.8921;  yeni çiftler Z^1: E|Z1-Z0|^2 = 0.8114  (48 sn)
2-rectified flow: eğitim kaybı (son 500 adım ort.) = 0.0005;  yeni çiftler Z^2: E|Z1-Z0|^2 = 0.8135  (43 sn)
3-rectified flow: eğitim kaybı (son 500 adım ort.) = 0.0001;  yeni çiftler Z^3: E|Z1-Z0|^2 = 0.8175  (42 sn)
ODE çözücü tutarlılığı (1-rectified, 2000 nokta): RK4 50 adım ile 200 adım arası en büyük fark = 2.82e-05
```

```
  k   E|Z1-Z0|^2  X maliyetine oran    S(Z^k)  eğitim kaybı  S + kayıp  maliyet düşüşü
  1       0.8114             0.2451    0.6026        1.8921     2.4947          2.4997
  2       0.8135             0.2457    0.0004        0.0005     0.0009         -0.0021
  3       0.8175             0.2469    0.0001        0.0001     0.0003         -0.0039
(0. satır) bağımsız eşleşme: E|X1-X0|^2 = 3.3111; en iyi atama 0.7775
Özdeşlik (13): maliyet düşüşü = S(Z^k) + V(Z^(k-1) çifti); eğitim kaybı V'nin üst sınırıdır (V + yaklaşım hatası).
Teorem 3.7 toplamı (k = 1..3): sum (S + kayıp) = 2.4959  <=  E|X1-X0|^2 = 3.3111?  True
```

Okuma: (i) Maliyet 3,3111 → 0,8114 (%24,5). Ağın sonlu kapasitesiyle özdeşlik (13) yaklaşık tutar: maliyet düşüşü 2,4997, *S*+kayıp = 2,4947 (fark %0,2; kayıp, son 500 küçük batch'in ortalaması ve *S* 20000 noktadan RK4 40 adımla). (ii) *S*: 0,6026 → 0,0004 → 0,0001. İkinci turda düzlük pratikte sıfır. (iii) Maliyet 2. ve 3. turda *artıyor* (0,8114 → 0,8135 → 0,8175): teorem tam `v^X` için azalmama der; yaklaşım hatası birikir ve ağ eşitsizliğin yönünü ihlal edebilir. Fark küçük ama gerçektir. (iv) Atama kestirimi 0,7775; düz eşleşme 0,81 civarında: düz, optimal ile aynı değil (Teorem 3.8'in tersi yok); bu kestirimin kendi hatasını ayırmadım. (v) Teorem 3.7 toplamı 2,4959 ≤ 3,3111 tutar.

```
Euler örnekleme: adım sayısı taraması (5000 örnek, aynı başlangıç gürültüsü)
    akış   NFE      SW1  aylara uzaklık
    1-RF     1   0.5686          0.4118
    1-RF     2   0.3077          0.2163
    1-RF     4   0.1516          0.1293
    1-RF     8   0.0691          0.0540
    1-RF    20   0.0381          0.0466
    1-RF   100   0.0297          0.0451
    2-RF     1   0.0315          0.0524
    2-RF     2   0.0304          0.0503
    2-RF     4   0.0301          0.0486
    2-RF     8   0.0298          0.0480
    2-RF    20   0.0298          0.0472
    2-RF   100   0.0297          0.0474
    3-RF     1   0.0307          0.0511
    3-RF     2   0.0301          0.0508
    3-RF     4   0.0299          0.0495
    3-RF     8   0.0297          0.0491
    3-RF    20   0.0297          0.0485
    3-RF   100   0.0297          0.0485
1-RF, 1 Euler adımı: örnek ortalaması [0.486 0.254]  std [0.036 0.031]
2-RF, 1 Euler adımı: örnek ortalaması [0.517 0.238]  std [0.868 0.494]
veri:                ortalama        [0.475 0.252]  std [0.862 0.498]
1 adım ile 100 adım örnekleri arasında ortalama uzaklık: 1-RF 0.9443  2-RF 0.0229  3-RF 0.0145
```

1-rectified flow: 1 → 20 adımda SW1 0,5686 → 0,0381; taban 0,0210, 100 adımda 0,0297. 2-rectified flow: 1 adımda 0,0315, 100 adımda 0,0297. Tek adımlı 1-rectified örnek ortalaması (0,486; 0,254) ve std ≈ 0,03'tür: 𝔼[*X*1] = (0,475; 0,252)'ye yığılma (bölüm 1'in *t* = 0 sonucu). Aylara uzaklık 2-rectified için 0,0474 (100 adım), 1-rectified için 0,0451: reflow küçük bir yaklaşım hatası ekler (RF Şekil 8'deki çok adımlı bozulmanın küçük karşılığı).

```
1-rectified flow: kayıp E|v_theta - (x1 - x0)|^2, t dilimlerine göre (200000 bağımsız çift)
       dilim    kayıp
  [0.0, 0.1)   1.1126
  [0.1, 0.2)   1.3665
  [0.2, 0.3)   1.6473
  [0.3, 0.4)   1.9668
  [0.4, 0.5)   2.2631
  [0.5, 0.6)   2.4680
  [0.6, 0.7)   2.4581
  [0.7, 0.8)   2.2098
  [0.8, 0.9)   1.7224
  [0.9, 1.0)   1.7359
kayıp tabanı t = 0 için Var(X1) = 1.0006; t = 1 için E|X0|^2 = 2.0088
```

Kayıp *t*'nin ortasında en büyük (2,47); *t* = 0'da tabana yakın (1,11 ve taban 1,0006). SD3'ün "ortası zor" gerekçesiyle uyumlu. *t* ∈ [0,9; 1)'da kayıp 1,74 ve *t* = 1 tabanından (2,0088) küçük: veri ince bir eğri üzerinde olduğundan *x*ₜ bu dilimde *x*₀ hakkında da bilgi taşır.

![1-, 2- ve 3-rectified flow yörüngeleri (aynı 25 gürültü örneği)](gorsel/k2-sek-04.png)

*Şekil 4. İki ay verisi; aynı 25 gürültü örneğinden RK4 ile 40 adımda yörüngeler. Kırmızı: *t* = 0; yeşil: *t* = 1. Sol: 1-rectified flow, *S* = 0,603; yörüngeler eğri ve birbirinden kaçınır. Orta ve sağ: 2- ve 3-rectified flow, *S* = 0,000; yollar düz doğrudur. 2- ve 3. akışın uç eşleşmeleri aynı görünür (sabit nokta).*

![Euler adım sayısına göre örnekler: 1-RF, 2-RF, damıtılmış 2-RF](gorsel/k2-sek-05.png)

*Şekil 5. Aynı gürültüden Euler ile 1, 2, 4, 20 adım. Üst: 1-rectified flow; 1 adımda tek noktada yığılma (SW1 0,569), 20 adımda iki ay (0,038). Orta: 2-rectified flow; 1 adımda 0,031. Alt: damıtılmış 2-rectified flow, 1 adım, 0,030.*

![SW1 ve düzlük](gorsel/k2-sek-06.png)

*Şekil 6. Sol: Euler adım sayısına göre SW1 (log-log). 2- ve 3-rectified flow eğrileri neredeyse yatay; 1-rectified flow adım sayısıyla düşer. Sağ: düzlük *S*(*Z*ᵏ): 0,603, 0,0004, 0,0001 (çubuklar ikinci ve üçüncüde görünmez).*

#### 7. Tek adım damıtma

```
class Damit(nn.Module):
    """Yalnız z0 alan ağ: tek adımlı model T(z0) = z0 + f(z0)."""

    def __init__(self, d=2, h=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(),
                                 nn.Linear(h, h), nn.SiLU(), nn.Linear(h, d))

    def forward(self, z):
        return z + self.net(z)


def damit_egit(z0, z1, gen, adim=8000, B=1024, lr=2e-3):
    f = Damit()
    opt = torch.optim.AdamW(f.parameters(), lr=lr, weight_decay=0.0)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, adim)
    for i in range(adim):
        j = torch.randint(0, z0.shape[0], (B,), generator=gen)
        kayip = ((f(z0[j]) - z1[j]) ** 2).sum(1).mean()
        opt.zero_grad()
        kayip.backward()
        opt.step()
        sch.step()
    f.eval()
    return f, kayip.item()
```

```
7. Tek adım damıtma: z1 ~ z0 + f(z0), kayıp E|(z1 - z0) - f(z0)|^2 (denklem (1)'in t = 0 terimi)
                            yöntem  NFE      SW1  aylara uzaklık
        damıtılmış 1-RF (z0 -> z1)    1   0.0296          0.0461
  1-RF, 1 Euler adımı (damıtmasız)    1   0.5686          0.4118
             1-RF, 100 Euler adımı  100   0.0297          0.0451
        damıtılmış 2-RF (z0 -> z1)    1   0.0298          0.0490
  2-RF, 1 Euler adımı (damıtmasız)    1   0.0315          0.0524
             2-RF, 100 Euler adımı  100   0.0297          0.0474
```

Damıtılmış 1-rectified flow tek adımda SW1 0,0296 verir: bu oyuncakta *z*₀ ↦ *z*₁ eşlemesi küçük bir MLP için kolay. CIFAR-10'da durum farklı: damıtılmış 1-rectified FID 6,18, damıtılmış 2-rectified 4,85 (RF Tablo 1). Damıtma tek başına eşleşmeyi öğrenir; reflow ise damıtılacak eşleşmeyi kolaylaştırır. 2B sonuç bunu göstermez; göstermediğini yazıyorum.

#### 8. Zaman örneklemesi: düzgün ve logit-normal

```
8. Zaman örneklemesi: düzgün ve logit-normal (m = 0, s = 1), 1-RF, aynı adım sayısı
logit-normal eğitim kaybı (son 500 adım) = 2.0844   düzgün: 1.8921  (kayıplar farklı t dağılımında; karşılaştırılamaz)
   t örnekleme   NFE      SW1  aylara uzaklık
        düzgün     1   0.5686          0.4118
        düzgün     2   0.3077          0.2163
        düzgün     4   0.1516          0.1293
        düzgün     8   0.0691          0.0540
        düzgün    20   0.0381          0.0466
  logit-normal     1   0.5423          0.3775
  logit-normal     2   0.3104          0.2163
  logit-normal     4   0.1492          0.1328
  logit-normal     8   0.0698          0.0646
  logit-normal    20   0.0401          0.0544
```

Aynı adım sayısı ve tohum yapısı, 1-rectified flow. Fark yok ya da hafif ters: 1 adımda 0,5423 (düzgün 0,5686); 20 adımda 0,0401 (düzgün 0,0381); aylara uzaklık logit-normal için daha kötü. Tek tohum; fark tohum gürültüsünden ayırt edilemez. Bu, SD3'ün görüntü sonucunu (bölüm 7) çürütmez.

### Sık yapılan hatalar

**Hata 1: Reflow'un maliyeti hep düşürdüğünü sanmak.** Belirti: 2. ve 3. turda 𝔼‖*Z*1 − *Z*0‖2 artıyor (0,8114 → 0,8135 → 0,8175, kod bölüm 6). Neden: Teorem 3.5 *tam* `v^X` içindir. Ağ yaklaşık `v^X`'i öğrenir ve her tur yaklaşım hatası ekler. İkinci turdan sonra *S* zaten 0,0004; daha çok tur kazanç getirmez, hata biriktirir (RF §2.2). Çare: bir tur, sonra damıtma.

**Hata 2: 1-rectified flow'dan tek adımda örnek beklemek.** Belirti: bütün örnekler (0,486; 0,254) çevresinde yığılır, std ≈ 0,03 (veri std'si 0,862 ve 0,498). Neden: *t* = 0'da *X*₀ ⊥ *X*₁ olduğundan *v**X*(*x*, 0) = 𝔼[*X*1] − *x* ve Euler adımı 𝔼[*X*1]'i verir (bölüm 1). Çare: reflow'lu akış ya da damıtılmış tek adımlı ağ (2-rectified 1 adım SW1 0,0315).

**Hata 3: Düşük kaybı iyi örnek sanmak.** Belirti: 2-rectified eğitim kaybı 0,0005, 1-rectified'da 1,8921; "2. ağ yaklaşık 3800 kat iyi" denir. Neden: kayıp farklı eşleşmelerde ölçülür. Deterministik çiftlerde *V* ≈ 0 olduğundan kayıp küçüktür; bu, örnek kalitesini değil, hedefin kolaylığını söyler. Kalite SW1 ile ölçülür: 0,0297 ve 0,0297 (100 adım; aynı).

**Hata 4: Zaman kuralı ve ağırlığı karıştırmak.** Belirti: SD3'ten alınan *w* = *t*/(1 − *t*) bu dersin zamanında ters çalışır; *v* işareti ters çıkar. Neden: `t_SD3 = 1 − t`, `v_SD3 = ε − x_0 = −v` (Sezgi tablosu; bölüm 6(a)). Bizim zamanımızda ağırlık (1 − *t*)/*t*. Ayrıca Progressive Distillation'ın *v* = *αε* − *σx*'i başka bir nesnedir. Çare: her kaynakta önce *t* = 0'ın ne olduğuna bak. Örnek: SD3'te *z* = 0,5, `t_SD3 = 0,3`, `v_SD3 = 1,2` ⇒ bu derste *t* = 0,7, *v* = −1,2, *x̂*₁ = 0,14 (alıştırma 3).

**Hata 5: Logit-normal örneklemenin her ortamda kazandıracağını sanmak.** Belirti: 2B oyuncakta logit-normal *m* = 0, *s* = 1 ile 20 adımda SW1 0,0401 (düzgün 0,0381). Neden: SD3'ün kazancı çok yüksek boyutlu görüntülerde, büyük ağlarla ölçüldü (Tablo 1-2). 2B veride orta *t*'lerin zorluğu kayıp profilinde var (2,47); ağırlıklandırmanın fark yaratmamasının nedenini ölçmedim. Çare: iddiayı kendi veride ölç.

**Hata 6: Düz yolu optimal taşıma sanmak.** Belirti: 2-rectified maliyeti 0,8135, Macar yöntemi kestirimi 0,7775; düz ama (muhtemelen) optimal değil. Neden: Teorem 3.8 yalnız optimal ⇒ düz der. *d* ≥ 2'de hız alanının dönel bileşeni maliyeti artırabilir (RF §3.4). Düzlük tek adım için yeter; optimal olmak gerekmez.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** *X*0 ∼ 𝒩(0, 1), *X*₁ ∈ {+1, −1} bağımsız. Rectified flow'un eşleşmesi *Z*₁ = sign(*Z*₀)'dır. 𝔼(*Z*1 − *Z*0)2 nedir? (𝔼|*Z*0| = √(2/π) = 0,7979)

a) 0,404

b) 2,000

c) 0,798

d) 1,596

**Soru 2.** *x*ₜ = *tx*₁ + (1 − *t*)*ε*, *t* = 0,25. SNR ve VP eşleniğinin *ᾱ*ₜ = *t*²/(*t*² + (1 − *t*)²) değeri nedir?

a) SNR 0,333; *ᾱ* = 0,25

b) SNR 0,111; *ᾱ* = 0,100

c) SNR 0,111; *ᾱ* = 0,0625

d) SNR 9; *ᾱ* = 0,9

**Soru 3.** 1-rectified flow ile tek Euler adımı atıyoruz (iki ay verisi). Örnekler nasıl görünür?

a) Veriye yakın, biraz bulanık iki ay.

b) Hepsi veri ortalaması 𝔼[*X*1] çevresinde yığılır (bu çalıştırmada ortalama (0,486; 0,254), std ≈ 0,03).

c) Örnekler gürültüde kalır: *x*₀ hiç değişmez.

d) 2-rectified flow ile aynı kalite.

**Soru 4.** 1B örnekte 𝔼(*X*1 − *X*0)2 = 2, 𝔼(*Z*1 − *Z*0)2 = 0,4042, *V* = 1,0176. Özdeşlik (13) ile *S*(*Z*) kaçtır?

a) 1,0176

b) 1,5958

c) 0,4042

d) 0,5782

**Soru 5.** *t* = *σ*(*u*), *u* ∼ 𝒩(0, 1) (logit-normal, *m* = 0, *s* = 1). *P*(0,25 < *t* < 0,75) nedir? (ln 3 = 1,0986; Φ(1,0986) = 0,8641)

a) 0,500

b) 0,972

c) 0,728

d) 0,272

### Kendin yap

1. **Başka bir nokta.** İki noktalı veride *t* = 0,4, *x* = 0,3 için *x̂*₁, *ε̂*, *v̂* hesapla; *ε̂* = *x* − *tv̂* ve *x̂*₁ = *x* + (1 − *t*)*v̂* ile denetle. Bu *t*'de SNR ve *ᾱ* nedir? **Cevap:**  *xt*/(1 − *t*)² = 0,3·0,4/0,36 = 0,3333; *x̂*₁ = tanh 0,3333 = 0,3215. *ε̂* = (0,3 − 0,4·0,3215)/0,6 = 0,2857. *v̂* = 0,3215 − 0,2857 = 0,0359 (kapalı: (0,3215 − 0,3)/0,6 = 0,0359). Denetim: 0,3 − 0,4·0,0359 = 0,2857; 0,3 + 0,6·0,0359 = 0,3215. SNR = 0,16/0,36 = 0,4444; *ᾱ* = 0,16/(0,16 + 0,36) = 0,3077 (ve 0,3077/0,6923 = 0,4444).
2. **Burgers.** *v*⁽²⁾(*x*, *t*) = (sign(*x*) − *x*)/(1 − *t*) alanının *x* ≠ 0 için ∂ₜ*v* + *v*∂ₓ*v* = 0 denklemini sağladığını göster. Neden düz bir akış için bu denklem gerekir? **Cevap:**  *s* = sign(*x*) yerel sabit. ∂ₜ*v* = (*s* − *x*)/(1 − *t*)². ∂ₓ*v* = −1/(1 − *t*). *v*∂ₓ*v* = (*s* − *x*)/(1 − *t*)·(−1)/(1 − *t*) = −(*s* − *x*)/((1 − *t*)²). Toplam 0. Gerekçe: düz akışta *v*(*Z*ₜ, *t*) yol boyunca sabittir; zincir kuralı (*d*/*dt*)*v*(*Z*ₜ, *t*) = ∂ₜ*v* + (∂ₓ*v*)*Ż*ₜ ve *Ż*ₜ = *v* olduğundan sabitlik tam bu denklemdir.
3. **SD3'ten bu derse.** SD3 zamanında *z* = 0,5, `t_SD3 = 0,3` ve model `v_SD3 = 1,2` (= *ε* − *x*₀ tahmini) veriyor. *x̂*₀ ve *ε̂* nedir? Aynı noktayı bu dersin zamanında ve hızıyla yaz ve *x̂*₁, *ε̂*'u yeniden hesapla. **Cevap:**  SD3: `z_t = (1 − t)x_0 + tε = x_0 + t(ε − x_0) ⇒ x̂_0 = z − t_SD3 v_SD3 = 0,5 − 0,3·1,2 = 0,14`; `ε̂ = z + (1 − t_SD3)v_SD3 = 0,5 + 0,7·1,2 = 1,34`. Bu ders: *t* = 1 − 0,3 = 0,7, `v = −v_SD3 = −1,2`. *x̂*₁ = *x* + (1 − *t*)*v* = 0,5 + 0,3·(−1,2) = 0,14; *ε̂* = *x* − *tv* = 0,5 − 0,7·(−1,2) = 1,34. İkisi aynı: *x̂*₁ SD3'ün *x̂*₀'ıdır (veri); isimler değişir, sayılar değişmez.

## Konu 3: Proje: Gizil uzayda flow matching ve rectified flow

### Önce hatırla

Ön koşul: Ders 6.1, Konu 1, Konu 2. Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 ([Konu 1](0016-flow-matching-turetmesi.html)): Koşullu OT yolu *ψ*ₜ(*x*₀) nedir (*σ*ₘᵢₙ ile)? CFM kaybının hedefi nedir? *σ*ₘᵢₙ = 0 olunca ne olur?

**Soru 2.** Soru 2 ([Ders 6.1](0003-vae-yeniden-parametreleme-egitim.html)): VAE kodlayıcısı bir *x* için hangi dağılımı verir? *z* nasıl örneklenir? Toplam varyans yasası Var(*z*ⱼ) için ne der?

**Soru 3.** Soru 3 ([Konu 2](0017-rectified-flow-ve-reflow.html)): 1-rectified flow ile tek Euler adımı atınca neden bütün örnekler tek bir noktaya gider? Reflow bunu nasıl değiştirir?

### Neden gerekli

Konu 1 ve 2 iki ay verisinde (2 boyut) çalıştı. Gerçek bir üretken model hat kurar: görüntüyü sıkıştır, sıkıştırılmış uzayda akışı eğit, çözerek görüntüye dön. Bu hat Ders 6.5'teki latent difüzyonun (Stable Diffusion) ve Ders 6.5'teki SD3'ün iskeletidir. Bu derste iskeleti küçük ölçekte baştan sona kurarsın ve her halkayı ölçersin.

- **Ölçek nasıl seçilir?** Kaynak dağılımı 𝒩(0, *I*) sabittir. Veri bileşenlerinin varyansı 1'den çok farklıysa yol, SNR'nin hangi *t*'de 1'e eşitlendiğini değiştirir. Bu çalıştırmada ölçülen çarpan *c* = 0,99200; yani VAE'nin gizil uzayı zaten birime yakın (bölüm 1).
- **Kayıp neden sıfıra inmez, nasıl okunur?** 16 boyutlu Gauss veride en küçük kayıp 16·*π*/2 = 25,1327'dir (bölüm 3). Ölçülen 1-RF kaybı 23,4869. Kaybı kaliteyle karıştırmak bu projedeki en pahalı hatadır.
- **Reflow ne kazandırır, ne öder?** 1-RF ile 1 adımda FID 1245,975; bir reflow turundan sonra 21,429. Ödeme: 200 000 çift × 100 adım = 20 000 000 ağ çağrısı (5,7 sn) ve ikinci bir eğitim (94,4 sn). Ama 100 adımda 2-RF (20,281) 1-RF'i (19,734) geçemez: reflow adım kazandırır, kalite kazandırmaz.

### Sezgi

Hat iki yoldan oluşur. *Eğitim* yolunda görüntüler dondurulmuş kodlayıcıdan geçer, gizil örnek ölçeklenir ve (*x*₀, *x*₁, *t*) üçlüsüyle hız ağı eğitilir. *Üretim* yolunda gürültü Euler ile akıtılır, ölçek geri alınır, dondurulmuş kod çözücü görüntüyü verir. VAE hiç değişmez: akış yalnız gizil dağılımı öğrenir.

![Eğitim ve üretim yolları: görüntü, kodlayıcı, ölçek, hız ağı kaybı; gürültü, Euler, ölçek geri alma, kod çözücü, FID](gorsel/k3-sek-01.png)

*Şekil 1. Proje hattı. Yalnız hız ağı `v_θ` eğitilir (2.450.960 parametre). VAE (1.688.289 parametre) dondurulur. Ölçek *c* iki yönde de uygulanır: eğitimde *x*₁ = *cz*, üretimde *ẑ* = *x̂*₁/*c*.*

Üç tasarım kararı, her biri bir soruya cevap verir.

- **Neden VAE'yi dondururuz?** Hız ağının tek işi gizil dağılımı öğrenmektir. Kodlayıcı ve kod çözücü değişirse hedef dağılım kayar; karşılaştırma bozulur. Dondurma, FID tabanını da sabitler (bölüm 6): kod çözücünün kendi hata payını ölçebiliriz.
- **Neden *c*?** Akış 𝒩(0, *I*)'dan veriye gider. Veri ölçeği 1'den uzaksa *t* ekseni "dengesiz" olur (bölüm 1'de SNR ile).
- **Neden MLP?** Gizil 16 sayıdır; uzamsal yapı yoktur. U-Net'in evrişimi boşa gider. Ders 6.5'te bu hat DiT ile yeniden kurulacak.

**Zaman kuralı.** Bu derste de Konu 1-2'deki kural: *t* = 0 gürültü, *t* = 1 veri, *X*ₜ = *tX*₁ + (1 − *t*)*X*₀. Üç kaynak farklı yazar; karşılaştırma tablosu:

![Tablo](gorsel/k3-tab-01.png)

Reflow döngüsü, bu dersin ikinci şekli:

![Reflow döngüsü: bağımsız çiftlerle 1-RF eğit, 200000 çift üret, 2-RF eğit, tek adımda örnekle](gorsel/k3-sek-02.png)

*Şekil 2. Bir reflow turu (RF Algoritma 1). Çiftlerin bağımsızlığı bozulur: *Z*₁ = *T*(*Z*₀) deterministiktir ve çift maliyeti 32,01'den 1,52'ye düşer. Süreler bu çalıştırmanın ölçümüdür.*

### Matematik: adım adım

**Gösterim.** *z* ∈ ℝ16: VAE gizili. *x*₁ = *cz*: ölçekli gizil (hedef veri). *x*0 ∼ 𝒩(0, *I*16): gürültü. `v_θ (x, t)`: hız ağı. *d* = 16. Kayıp toplamı boyutlar üzerindendir (ortalama değil); bu yüzden değerler 0-32 aralığındadır. *N* örnek sayısı, *B* batch.

#### 1. Gizil ölçekleme

**Tanım.** Latent Diffusion Ek G (kodlayıcının KL düzenlileştirmeli durumu): `z = E_μ (x) + E_σ (x)·ε`, ardından

![Formül: \hat\mu=\frac1{N}\sum z,\qquad \hat\sigma^2=\frac1{N}\sum(z-\hat\mu)^2,\qquad z\leftarrow z/\hat\sigma .](gorsel/k3-form-01.png)

Toplam *b*, *c*, *h*, *w* üzerindendir; yani *tek bir skaler* *σ̂* bütün bileşenler için. Makale bunu ilk batch'ten tahmin eder. Biz bütün 60 000 eğitim görüntüsünden tahmin ederiz (tek çekim, tohum 0). Çarpan *c* = 1/*σ̂*.

***μ* değil *z*.** Toplam varyans yasası (Aşama 1, koşullu beklenti): *z* = *μ*(*x*) + *σ*(*x*)*ε*, *ε* ⊥ *x*, 𝔼ε = 0, Var *ε* = 1 olduğundan

![Formül: \mathrm{Var}(z_j)=\mathbb E_x\big[\mathrm{Var}(z_j\mid x)\big]+\mathrm{Var}_x\big(\mathbb E[z_j\mid x]\big)=\mathbb E_x[\sigma_j^2(x)]+\mathrm{Var}_x(\mu_j(x)).](gorsel/k3-form-02.png)

Sayılarla (bütün bileşenlerde birleştirilmiş): std(*z*) = 1,00806 ⇒ Var = 1,01618; std(*μ*) = 0,90624 ⇒ Var = 0,82127; fark 0,19491 sonsal belirsizlik payıdır. *μ*'dan ölçülen 1/0,90624 = 1,10347 çarpanı fazla büyük olur: ölçekli *z*'nin std'si 1,00806·1,10347 = 1,1124 çıkar (hata 11%). Eğitimde veri olarak *μ* değil *z* örneklendiği için doğru ölçüt *z*'nin kendisidir.

**Neden birim varyans?** Yolda *x*ₜ = *tx*₁ + (1 − *t*)*x*₀; *x*₁ bileşeni Var = *s*² taşırsa sinyal ve gürültü gücü *t*²*s*² ve (1 − *t*)² olur. SNR(*t*) = *t*²*s*²/(1 − *t*)². SNR'nin 1 olduğu *t*\*: *ts* = 1 − *t* ⇒ *t*\* = 1/(1 + *s*). *s* = 1 için *t*\* = 0,5, *s* = 3 için 0,25. Zaman ızgarası ve ağın zaman gömmesi (düzgün *t* örnekleme) *t*\* = 0,5 varsayımıyla "dengeli" olur. LDM Ek D.1, aynı etkiyi başka bir yoldan gösterir: gizil varyansı büyükse SNR çok yüksek olur ve model anlamsal ayrıntıyı ters sürecin erken aşamasında ayırır; yeniden ölçeklemek SNR'yi düşürür.

**Kontrol.** Ölçülen: boyut başına std(*z*) 0,9748 ile 1,0535 arasında; ortanca 1,0035. Yani tek skaler *c* yeter (boyut başına çarpan şart değil). Basıklık (ölçekli) 2,839 (Gauss için 3). Varₓ(*μ*ⱼ) iki boyutta küçük (0,039 ve 0,027): bu boyutların *z*'si neredeyse yalnız sonsal gürültüdür, bu yüzden std'leri yine de ≈ 1 kalır. Bu, *β* = 1 VAE'nin "çöken boyutu önsele iter" olgusudur (Ders 6.1).

**Geri alma.** Kod çözücüye *z* = *x̂*₁/*c* verilir. Stable Diffusion'ın 0,18215 çarpanı (Ders 6.5) kendi VAE'sinin ölçümüdür; bu VAE için 0,992 ölçüldü.

#### 2. Eğitim hedefi: CFM ve rectified flow aynı ailedir

Koşullu yol (Lipman (22)): *ψ*ₜ(*x*₀) = (1 − (1 − *σ*ₘᵢₙ)*t*) *x*₀ + *t* *x*₁. *t*'ye göre türev:

![Formül: \frac{d}{dt}\psi_t(x_0)=x_1-(1-\sigma_{\min})\,x_0 .](gorsel/k3-form-03.png)

CFM kaybı (23): ℒCFM = 𝔼*t*, *x*1, *x*0‖*v*θ(ψ*t*(*x*0), *t*) − (*x*1 − (1 − σmin)*x*0)‖2, *t* ∼ *U*[0, 1]. *σ*ₘᵢₙ = 0 için *ψ*ₜ = *tx*₁ + (1 − *t*)*x*₀ ve hedef *x*₁ − *x*₀; bu, RF (1) ve Algoritma 1'in eğitim satırıdır. **Yani "CFM" ile "rectified flow" aynı ağı aynı veriyle *σ*ₘᵢₙ dışında aynı biçimde eğitir.** Fark, ikisinin tarihsel çerçevesinde: CFM olasılık yollarından, RF taşımadan gelir; ve RF'nin *reflow* adımı vardır.

*σ*ₘᵢₙ > 0'ın bedeli: *t* = 1'de *ψ*₁ = *x*₁ + *σ*ₘᵢₙ*x*₀. Akış, veriyi 𝒩(0, σmin2) gürültüsüyle bulanık üretir. *σ*ₘᵢₙ = 0,01 için ölçekli gizilde standart sapma 0,01 kadar sapma; kod çözücü için ihmal edilebilir (bölüm 6'da CFM ve 1-RF FID'leri birbirine 0,1 içinde). Bu yüzden projede "CFM" satırı *σ*ₘᵢₙ = 0,01, "rectified flow" satırı *σ*ₘᵢₙ = 0 kullanır; ikisi aynı tohum ve aynı gürültü akışıyla eğitilir. Tablodaki farkın tek nedeni *σ*ₘᵢₙ olur (eğitim tohumu başına varyansı ayrıca ölçmedim, aşağıya bak).

**Eğitim adımı.** (1) *i* ∼ *U*{1..60000}ᴮ, *z* = *μ*ᵢ + *σ*ᵢ*ε*, *x*₁ = *cz* (her adımda taze *ε*). (2) *x*0 ∼ 𝒩(0, *I*), *t* ∼ *U*[0, 1]. (3) *x*ₜ, *u* hesapla. (4) `‖v_θ (x_t, t) − u‖^2` boyut toplamı, batch ortalaması. (5) AdamW, kosinüs, EMA 0,999. Örnekleme EMA ağıyla yapılır.

#### 3. Kayıp tabanı: Gauss veride *π*/2

CFM kaybının en küçük değeri 𝔼 Var(*u*|*x**t*) olur, *u* = *x*₁ − *x*₀ (Konu 2, bölüm 1: en iyi *v* koşullu beklentidir; kalan, koşullu varyanstır). Tek boyutta *x*1, *x*0 ∼ 𝒩(0, 1) bağımsız olsun. (*u*, *x*ₜ) ortak Gauss'tur; Gauss koşullu varyansı Var(*u*) − Cov(*u*, *x*ₜ)²/Var(*x*ₜ).

![Türetme kartı: 3. Kayıp tabanı: Gauss veride π/2](gorsel/k3-tur-01.png)

*Türetme kartı: Kayıp tabanı: Gauss veride π/2 (adımlar numaralı).*

**Yorum.** Veri Gauss değilse taban daha düşüktür: *x*₁'in kovaryansı ≈ *I* ise doğrusal en küçük kareler hatası Gauss değerine eşittir ve en iyi (doğrusal olmayan) tahmin ondan büyük olamaz. VAE gizili küme yapısı taşır (basıklık `2,839< 3`, çok modlu); ölçülen kayıp `23,4869< 25,1327` bununla tutarlıdır. Ayrıca *t* = 0'da ℓ = tr\,Cov(*x*₁) = 16, *t* = 1'de 𝔼‖*x*0‖2 = 16. Kayıp bu yüzden sıfıra yaklaşmaz; kayıp eğrisi "bitti" demez. Sinyal FID'dir (bölüm 6).

#### 4. Euler örnekleme ve tek adım çöküşü

Euler (RF Algoritma 1, örnekleme): *h* = 1/*N*, `x_(k+1) = x_k + h v_θ (x_k, kh)`, *x*0 ∼ 𝒩(0, *I*). *N* ağ çağrısı. İlk adım *t* = 0'da *x*ₜ = *x*₀, *x*₀ ⊥ *x*₁ olduğundan en iyi hız (Konu 2, bölüm 1)

![Formül: v^*(x,0)=\mathbb E[x_1-x_0\mid x_0=x]=\mathbb E[x_1]-x\ \Rightarrow\ x+1\cdot v^*(x,0)=\mathbb E[x_1].](gorsel/k3-form-04.png)

*N* = 1 için bütün örnekler 𝔼[*x*1] noktasına gider; ölçekli gizilin ortalama normu ≈ 0 (bileşen ortalamasının mutlak değeri ort. 0,0320). Ölçülen: 1 adımda CFM ve 1-RF örneklerinin gizil std'si 0,0232 ve 0,0207 (veri 0,9991); piksel başına std 0,0046 ve 0,0039 (gerçek 0,1924). Kod çözücü bu "ortalama gizil"i ortalama bir rakama (8'e benzeyen bulanık bir şekil) çevirir (Şekil 4, satır 1 ve 3). Bu bir görüntü değil, bir noktadır; FID'i ∼ 1240.

*N* = 2: ilk adım (*h* = 1/2) *x*₀'ı 1/2(*x*0 + 𝔼[*x*1]) noktasına getirir; ikinci adım *t* = 1/2'de başlar. 1B örnekte (bölüm "Elle örnek") −0,5 → −0,25 → −0,4621; kesin akış −1'e gider. Küçük *N* hataya yenik düşer; *N* büyüdükçe hata azalır (FID: 8 adım 29,2, 20 adım 22,3, 100 adım 19,7).

#### 5. Reflow turu, maliyet ve düzlük

**Algoritma.** RF Algoritma 1: *Z*ᵏ⁺¹ = RectFlow((*Z*₀ᵏ, *Z*₁ᵏ)), (*Z*₀⁰, *Z*₁⁰) = (*X*₀, *X*₁). Pratikte: (i) eğitilmiş *v*¹ ile `N_(çift)` gürültüden Euler-*K* akıt; çift (*z*₀, *ẑ*₁) olur. (ii) Aynı kaybı bu çiftlerle (*x*₀ = *z*₀, *x*₁ = *ẑ*₁) *v*¹'den başlayarak yeniden eniyile.

**Maliyet.** (i) `N_(çift)·K` ileri geçiş. (ii) Eğitim, adım ×*B*×3 ileri-eşdeğer (geri geçiş yaklaşık 2 ileri). Bu çalıştırmada: 200 000·100 = 20 000 000 çağrı; eğitim 20 000·1024·3 = 61 440 000; oran 0,326. Süre: çift üretimi 5,7 sn (0,28 *μ*s/çağrı; batch 20 000), eğitim 94,4 sn. Üretim ucuz, eğitim pahalı. Bellek: çift havuzu 200 000·2·16·4 bayt = 25,6 MB; görüntü uzayında olsaydı 200 000·2·784·4 = 1,25 GB olurdu. Gizil uzay reflow'u ucuz yapar.

**Çift kalitesi.** Euler-100 uç noktası, RK4-50 uç noktasından ortalama 0,0423 uzaktır (norm 3,9519; bağıl 0,0107). Yani çiftler %1 düzeyinde ayrıştırma hatası taşır; reflow bu hatayı öğrenir. Üretilen *z*₁ normu 3,9106 (gerçek 3,9598); üretilen ortalama std 0,9874: 1-RF örnekleri verinin ölçeğinden hafif küçüktür. 2-RF bu sapmayı miras almış olabilir (olası neden; ayrı ölçmedim).

**Özdeşlik.** RF (13): 𝔼‖*X*1 − *X*0‖2 − 𝔼‖*Z*1 − *Z*0‖2 = *S*(*Z*) + *V*(*X*0, *X*1), düzlük (3): *S*(*Z*) = ∫0¹𝔼‖(*Z*1 − *Z*0) − *Ż**t*‖2*dt*. Ağın eğitim kaybı *V*'nin üst sınırıdır (*V* + yaklaşım hatası, Konu 2). Bu çalıştırmada sol taraf 32,0616 − 1,5249 = 30,5368; sağ taraf *S* + kayıp = 6,9472 + 23,4869 = 30,4341. Fark 0,10: maliyet kestirimi 100 000 çiftle, *S* kestirimi 5000 gürültüyle yapıldı; iki bağımsız maliyet kestirimi (32,0126 ve 32,0616) birbirinden 0,05 ayrılıyor. Özdeşlik bu gürültü içinde tutar.

**Düzlük neden tek adıma yeter?** *S* = 0 ise (hemen her *t* için) *Ż*ₜ = *Z*₁ − *Z*₀; özellikle *t* = 0'da *v*(*Z*₀, 0) = *Z*₁ − *Z*₀ ve tek Euler adımı *Z*₀ + *v*(*Z*₀, 0) = *Z*₁ tam olur. *S* küçükse bu yaklaşık olur; nicel sınır (Teorem 3.7, minₖ *S*(*Z*ᵏ) = *O*(1/*K*)) Konu 2'dedir ve burada yeniden ispatlanmaz. Ölçüm: *S* = 1-RF'de 6,9472, 2-RF'de 0,0046 (bağıl *S*/𝔼‖*Z*1 − *Z*0‖2: 4,5560 ve 0,0031). Bağıl düzlük 1-RF'de 1'den büyüktür: yolun hızı, uç noktalar arası ortalama hızdan çok farklıdır, yani yol eğridir.

**Çift sayısının etkisi.** 20 000 adım × 1024 batch = 20,48 milyon örnek bakar. 200 000 çift havuzunda her çift ortalama 102,4 kez, 20 000 çiftte 1024 kez görülür. Küçük havuz, çiftleri ezberlemeye ve havuz hatasını (ayrıştırma hatası dahil) sabitlemeye yatkındır. Ölçüm: eğitim kaybı 0,0019 (büyük havuzda 0,0069), düzlük 0,0065 (0,0046), FID (1 adım) 22,670 (21,429).

#### 6. FID, kod çözücü tavanı ve ölçüt

FID (Heusel ve ark. 2017): `‖μ_1 − μ_2‖^2 + Tr(Σ_1 + Σ_2 − 2(Σ_1 Σ_2)^(1/2))`. Burada Ders 6.1'in MNIST sınıflandırıcısının 128 boyutlu özniteliği kullanılır (Inception yerine; Inception FID'iyle karşılaştırılamaz). Referans: 60 000 eğitim görüntüsü. Örnekler kod çözücüden geçer: *σ*(logit), [0, 1] aralığında olasılık görüntüsü.

Kod çözücünün kendi hatası tabandır. Dört taban ölçüldü: gerçek test görüntüleri 1,339; VAE yeniden kurma (test, *z* = *μ*) 15,530; gerçek eğitim görüntülerinin *z* ∼ *q*(*z* | *x*) örnekleri kod çözücüden geçince 18,315 (**gizil modellerin pratik alt sınırı**: ideal bir akış birleşik sonsalı öğrenir, *z* bu dağılımdan gelir); *z* ∼ 𝒩(0, *I*) (VAE öncülü) 109,058. Yani öncüle göre 18,3'e inmek akışın işi: sonsalı öncülden ayıran şeyi öğrenmek (Ders 6.1: birleşik sonsal öncüle eşit değildir).

Hata payı. Tablo 3 örnekleme tohumunun (aynı *x*₀ tüm yöntemlerde) ortalama ± std'sidir. Std yalnız örnekleme tohumunun etkisini gösterir; *eğitim* tohumundan gelen varyansı ölçmedim (her yöntem tek eğitim). CFM ile 1-RF arasındaki fark 8, 20 ve 100 adımda ≤ 0,11, 4 ve 2 adımda 0,20 ve 0,56'dır (CFM hep biraz düşük); bu fark tek eğitimle yorumlanmaz.

### Elle örnek

Her ara sayı kodla doğrulanır (kod bölümü, çıktı 1; sınav ve alıştırma sayıları `0018_sinav_cikti.txt`).

![Türetme kartı: ](gorsel/k3-tur-02.png)

*Türetme kartı:  (adımlar numaralı).*

### Kod

Dosyalar: `asama-6/kod/0018_gizil_flow_matching.py` (proje betiği), `0018_sinav_dogrula.py` (sınav ve alıştırma sayıları, CPU). Ders 6.1'den `vae_yukle` ve `mnist`; Ders 6.2'den `Siniflandirici`, `fid_hesapla`, `zaman_gommesi`, `ema_guncelle` ve Ders 6.1'in kaydedilmiş sınıflandırıcı ağırlığı içe aktarılır; yeniden yazılan yoktur. Yedi bölüm: (1) elle örnekler; (2) VAE ve gizil istatistikleri, FID tabanları; (3) eğitim (CFM, 1-RF); reflow çiftleri ve 2-RF (200 000 ve 20 000 çift); (4) düzlük; (5) FID tablosu; (6) tek adım davranışı; (7) şekiller. Tek GPU çalıştırması 404 sn (tepe bellek 1,00 GB); GPU kilidiyle:

```
python araclar/gpu_calistir.py asama-5/.venv-gpu/Scripts/python.exe -X utf8 asama-6/kod/0018_gizil_flow_matching.py > asama-6/kod/cikti/0018_cikti.txt
```

#### Hız ağı: artık MLP ve zaman gömmesi

```
class HizAgi(nn.Module):
    """v(x, t): 16 boyutlu gizil için artık MLP. t in [0, 1]; gömme 1000 t ile (Ders 0009 sinüs gömmesi)."""

    def __init__(self, d=GIZIL, h=512, derinlik=4, d_zaman=128):
        super().__init__()
        self.d_zaman = d_zaman
        self.zaman = nn.Sequential(nn.Linear(d_zaman, h), nn.SiLU(), nn.Linear(h, h))
        self.giris = nn.Linear(d, h)
        self.bloklar = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(h), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, h)) for _ in range(derinlik)])
        self.cikis = nn.Linear(h, d)
        nn.init.zeros_(self.cikis.weight)
        nn.init.zeros_(self.cikis.bias)

    def forward(self, x, t):
        if not torch.is_tensor(t):
            t = torch.full((x.shape[0],), float(t), device=x.device)
        te = self.zaman(d9.zaman_gommesi(1000.0 * t.reshape(-1), self.d_zaman))
        h = self.giris(x)
        for b in self.bloklar:
            h = h + b(h + te)
        return self.cikis(h)
```

Zaman *t* ∈ [0, 1] 1000 ile çarpılıp Ders 6.2'deki sinüs gömmesine verilir (Ders 6.2 tamsayı adım kullanıyordu; ölçek aynı frekans aralığını verir). Çıkış katmanı sıfırlanır: başlangıçta *v* ≡ 0.

#### Eğitim: CFM ve rectified flow tek fonksiyon

```
def egit(x1_ornekle, smin, tohum, adim=ADIM, ciftler=None, baslangic=None, lr=LR, ad=""):
    """Kayıp: E || (x1 - (1-smin) x0) - v(psi_t(x0), t) ||^2, psi_t = (1-(1-smin) t) x0 + t x1  (Lipman (22)-(23)).
    smin = 0 ise rectified flow (RF (1)). `ciftler` = (Z0, Z1) verilirse (x0, x1) bu havuzdan (reflow).
    Döndürür: (EMA ağı, son 1000 adım kayıp ortalaması, süre sn)."""
    tohum_sabitle(tohum)
    model = HizAgi().to(CIHAZ)
    if baslangic is not None:
        model.load_state_dict(baslangic.state_dict())
    ema = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    son, t0 = [], time.time()
    for i in range(1, adim + 1):
        for g in opt.param_groups:
            g["lr"] = lr * min(1.0, i / ISINMA) * 0.5 * (1 + math.cos(math.pi * i / adim))
        if ciftler is None:
            x1 = x1_ornekle(BATCH)
            x0 = torch.randn_like(x1)
        else:
            j = torch.randint(0, ciftler[0].shape[0], (BATCH,), device=CIHAZ)
            x0, x1 = ciftler[0][j], ciftler[1][j]
        t = torch.rand(BATCH, 1, device=CIHAZ)
        xt = (1 - (1 - smin) * t) * x0 + t * x1
        hedef = x1 - (1 - smin) * x0
        kayip = ((model(xt, t) - hedef) ** 2).sum(1).mean()
        opt.zero_grad(set_to_none=True)
        kayip.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        d9.ema_guncelle(ema, model, EMA)
        if i > adim - 1000:
            son.append(kayip.item())
        if i % 5000 == 0:
            print(f"  [{ad}] adım {i:5d}: kayıp {kayip.item():.4f}  ({time.time() - t0:.0f} sn)", flush=True)
    for p in ema.parameters():
        p.requires_grad_(False)
    return ema, float(np.mean(son)), time.time() - t0
```

`smin=0,01` CFM, `smin=0` rectified flow; `ciftler` verilince reflow.

#### Euler, RK4 ve düzlük

```
@torch.no_grad()
def euler(m, x, n):
    """Euler, t = 0'dan 1'e n adım; n ağ çağrısı."""
    h = 1.0 / n
    for k in range(n):
        x = x + h * m(x, k * h)
    return x


@torch.no_grad()
def rk4(m, x, n):
    h = 1.0 / n
    for k in range(n):
        t = k * h
        k1 = m(x, t)
        k2 = m(x + h / 2 * k1, t + h / 2)
        k3 = m(x + h / 2 * k2, t + h / 2)
        k4 = m(x + h * k3, t + h)
        x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return x


@torch.no_grad()
def duzluk(m, x0, n=40):
    """S(Z) = integral_0^1 E || (Z1 - Z0) - v(Z_t, t) ||^2 dt, RF (3); RK4 yörüngesi, yamuk kuralı."""
    h = 1.0 / n
    zs, vs = [x0], [m(x0, 0.0)]
    x = x0
    for k in range(n):
        t = k * h
        with torch.no_grad():
            k1 = m(x, t)
            k2 = m(x + h / 2 * k1, t + h / 2)
            k3 = m(x + h / 2 * k2, t + h / 2)
            k4 = m(x + h * k3, t + h)
            x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            zs.append(x)
            vs.append(m(x, (k + 1) * h))
    d = zs[-1] - zs[0]
    ik = torch.stack([((v - d) ** 2).sum(1).mean() for v in vs]).double().cpu()
    maliyet = float((d ** 2).sum(1).mean())
    return float(torch.trapezoid(ik, dx=h)), maliyet
```

#### 1. Elle örnekler

```
1. Elle örnekler (CPU, float64)
(a) z = [0.8, -1.5, 0.3, 1.9, -0.4]: ortalama 0.2200, sapma kareleri [0.3364, 2.9584, 0.0064, 2.8224, 0.3844], varyans 1.3016, std 1.1409, c = 1/std = 0.8765
    c z = [0.7012, -1.3148, 0.263, 1.6654, -0.3506]; ölçekli std = 1.0000
(b) x0 = [0.5, -1.0], x1 = [1.2, 0.4], t = 0.3
    sigma_min = 0: x_t = t x1 + (1-t) x0 = [0.71, -0.58]; hedef x1 - x0 = [0.7, 1.4]
    v = [0.5, 1.0]: fark [-0.19999999999999996, -0.3999999999999999], kayıp = 0.2000
    sigma_min = 0.01: x_t = (1 - (1-sigma_min) t) x0 + t x1 = [0.7115, -0.583]; hedef x1 - (1-sigma_min) x0 = [0.705, 1.39]
    t = 1'de psi_1 = x1 + sigma_min x0 = [1.205, 0.39] (veriden 0.01 x0 kadar sapar)
(c) 1B alan v(x,t) = (tanh(x t/(1-t)^2) - x)/(1-t), x0 = -0,5; Euler adımları (Ders 0017):
    n = 1: t=0.00: v=+0.5000, x=-0.5000->+0.0000
    n = 2: t=0.00: v=+0.5000, x=-0.5000->-0.2500; t=0.50: v=-0.4242, x=-0.2500->-0.4621
    n = 4: t=0.00: v=+0.5000, x=-0.5000->-0.3750; t=0.25: v=+0.2798, x=-0.3750->-0.3050; t=0.50: v=-0.4783, x=-0.3050->-0.4246; t=0.75: v=-2.3012, x=-0.4246->-0.9999
    kesin akış (RK4, t = 0,999): x = -0.9987 (veri noktası -1)
(d) reflow maliyeti: çift üretimi = 200000 çift x 100 adım = 20,000,000 ağ çağrısı (yalnız ileri geçiş)
    eğitim = 20000 adım x batch 1024 x 3 (ileri + geri ~ 3 ileri) = 61,440,000 ileri-eşdeğer çağrı
    oran (üretim / eğitim) = 0.326;  her çift 2 x 16 sayı = 128 bayt (float32): 25.6 MB
    eğitim başına bakılan çift: 20,480,000; 200,000 çift havuzunda her çift ortalama 102.4 kez görülür; 20,000 çiftte 1024.0 kez
(e) Gauss veri x1 ~ N(0, I), x0 ~ N(0, I): E[(x1-x0) | x_t] doğrusal; boyut başına en küçük kayıp 2 - (2t-1)^2/(t^2+(1-t)^2); t = 0: 1.0000, t = 0,5: 2.0000, t = 1: 1.0000
    integral = 1.570796  (kapalı biçim pi/2 = 1.570796);  16 boyut: 25.1327
```

#### 2. VAE ve gizil istatistikleri

```
2. VAE (Ders 0003, gizil 16) ve gizil istatistikleri
torch 2.15.0+cu132, cihaz cuda, NVIDIA GeForce RTX 5070 Ti
VAE parametre sayısı 1,688,289 (dondurulmuş); eğitim (60000, 1, 28, 28), test (10000, 1, 28, 28)
z = mu + sigma eps (60000 x 16): ortalama -0.01342, std 1.00806  (LDM Ek G: z <- z / std)
mu tek başına: std 0.90624  -> 1/std = 1.10347  (yanlış seçim: sonsal belirsizliği saymaz)
ölçek çarpanı c = 1/std(z) = 0.99200; ölçekli std = 1.00000
boyut başına std(z): en küçük 0.9748, ortanca 1.0035, en büyük 1.0535
boyut başına Var_x(mu_j): 0.039 1.016 0.728 0.947 1.101 0.851 1.095 0.975 0.930 0.688 0.841 1.014 0.990 1.061 0.027 0.816
etkin boyut (Var_x(mu_j) > 0,01): 16 / 16
ortalama sonsal std (sigma_j(x) ortalaması): 0.3358; ortalama |z| ekseninde basıklık (ölçekli): 2.839 (Gauss için 3)
```

```
FID tabanları (N = 10000; referans = 60000 eğitim görüntüsü; sınıflandırıcı öznitelikleri, Ders 0001)
gerçek test görüntüleri                          : FID 1.339
VAE yeniden kurma (test, z = mu)                 : FID 15.530
VAE: gerçek eğitim görüntüsünün z ~ q(z|x) örneği, kod çözücü: FID 18.315  (gizil modeller için alt sınır)
VAE: z ~ N(0, I) (öncül), kod çözücü             : FID 109.058  (Ders 0003'ün öncülden üretimi)
```

#### 3. Eğitim ve reflow çiftleri

```
3. Eğitim (aynı tohum, aynı mimari: artık MLP 4 blok x 512, EMA 0,999, 20000 adım, batch 1024)
hız ağı parametre sayısı 2,450,960; AdamW lr 0.001, kosinüs, ısınma 200, düzgün t
  [CFM sigma_min=0,01] adım  5000: kayıp 23.3701  (26 sn)
  [CFM sigma_min=0,01] adım 10000: kayıp 23.3897  (50 sn)
  [CFM sigma_min=0,01] adım 15000: kayıp 22.7281  (74 sn)
  [CFM sigma_min=0,01] adım 20000: kayıp 22.8817  (98 sn)
  [1-RF] adım  5000: kayıp 23.5291  (24 sn)
  [1-RF] adım 10000: kayıp 23.5599  (47 sn)
  [1-RF] adım 15000: kayıp 22.8977  (71 sn)
  [1-RF] adım 20000: kayıp 23.0363  (96 sn)
cfm: eğitim süresi 98.1 sn (4.9 ms/adım), son 1000 adım kaybı 23.3249
rf1: eğitim süresi 95.5 sn (4.8 ms/adım), son 1000 adım kaybı 23.4869
```

```
Reflow: 1-RF ile (Z0, Z1) çiftleri üret
200000 çift, her biri 100 Euler adımı: 20,000,000 ağ çağrısı, 5.7 sn (0.28 mikrosn/çağrı)
Euler-100 ile RK4-50 uç noktaları arası ortalama uzaklık 0.0423 (ortalama |z1| = 3.9519); bağıl 0.0107
gerçek ölçekli gizillerin ortalama normu 3.9598; üretilen z1 normu 3.9106; üretilen z1 ortalama std 0.9874
E|X1 - X0|^2 (bağımsız eşleşme) = 32.0126   E|Z1 - Z0|^2 (1-RF çiftleri) = 1.5239
Gauss tabanı (bölüm 1e): 16 pi/2 = 25.1327; ölçülen 1-RF kaybı 23.4869 (gerçek gizil Gauss'tan yapılı olduğundan tabanın altında)
  [2-RF (200000 çift)] adım  5000: kayıp 0.0127  (24 sn)
  [2-RF (200000 çift)] adım 10000: kayıp 0.0097  (47 sn)
  [2-RF (200000 çift)] adım 15000: kayıp 0.0077  (70 sn)
  [2-RF (200000 çift)] adım 20000: kayıp 0.0068  (94 sn)
  [2-RF (20000 çift)] adım  5000: kayıp 0.0068  (24 sn)
  [2-RF (20000 çift)] adım 10000: kayıp 0.0035  (48 sn)
  [2-RF (20000 çift)] adım 15000: kayıp 0.0022  (72 sn)
  [2-RF (20000 çift)] adım 20000: kayıp 0.0020  (96 sn)
rf2: eğitim süresi 94.4 sn, son 1000 adım kaybı 0.0069
rf2_az: eğitim süresi 96.4 sn, son 1000 adım kaybı 0.0019
```

#### 4. Düzlük

```
4. Düzlük S(Z) (RF (3)), maliyet ve bağıl düzlük (5000 gürültü, RK4 40 adım)
model                      E|Z1-Z0|^2      S(Z)  S / maliyet
CFM (sigma_min 0,01)           1.5265    6.7902       4.4483
1-RF                           1.5249    6.9472       4.5560
2-RF (200000 çift)             1.4896    0.0046       0.0031
2-RF (20000 çift)              1.4598    0.0065       0.0044
Özdeşlik (RF (13)), 1-RF: E|X1-X0|^2 - E|Z1-Z0|^2 = 32.0616 - 1.5249 = 30.5368;  S + V <= S + eğitim kaybı = 6.9472 + 23.4869 = 30.4341  (kayıp V'nin üst sınırıdır)
```

#### 5. FID tablosu: yöntem × adım sayısı

```
5. FID tablosu: Euler, aynı başlangıç gürültüsü, N = 10000, 3 örnekleme tohumu (ortalama ± std, ddof = 1)
FID: kod çözücüden geçen örnekler, Ders 0001 MNIST sınıflandırıcı öznitelikleri, referans 60000 eğitim görüntüsü.
Ders 0009'daki piksel uzayı DDIM/DDPM değerleriyle aynı ölçekte; Inception FID'iyle karşılaştırılamaz.
yöntem                           NFE=1           NFE=2           NFE=4           NFE=8          NFE=20         NFE=100
CFM (sigma_min 0,01)   1241.631 ± 0.146  158.452 ± 0.465   48.897 ± 0.643   29.194 ± 0.748   22.304 ± 0.760   19.713 ± 0.760
1-RF                   1245.975 ± 0.065  159.007 ± 0.462   49.099 ± 0.665   29.296 ± 0.771   22.329 ± 0.789   19.734 ± 0.790
2-RF (200000 çift)       21.429 ± 0.818   21.178 ± 0.788   20.857 ± 0.773   20.603 ± 0.766   20.399 ± 0.763   20.281 ± 0.761
2-RF (20000 çift)        22.670 ± 0.843   22.216 ± 0.827   21.818 ± 0.818   21.537 ± 0.814   21.326 ± 0.810   21.202 ± 0.809
taban: gerçek test 1.339; VAE sonsal örnek (alt sınır) 18.315; VAE öncül N(0,I) 109.058
```

![Sol: Euler adım sayısına göre FID, dört yöntem ve iki taban. Sağ: ölçekli gizil bileşenlerinin histogramı ve N(0,1) yoğunluğu](gorsel/k3-sek-03.png)

*Şekil 3. Sol: FID (log-log). 1-RF ve CFM eğrileri üst üste; 2-RF eğrisi neredeyse yatay. Kesikli çizgi: kod çözücü tabanı (18,3); noktalı: VAE öncülü (109,1). Sağ: ölçekli gizil bileşenleri (960 000 değer) ve 𝒩(0, 1) yoğunluğu: tek skaler *c* ile dağılım Gauss'a yakın, hafif düz tepeli (basıklık 2,839).*

#### 6. Tek adım davranışı

```
6. Tek adım davranışı ve gizil moment denetimi
gerçek ölçekli gizil: boyut ortalamasının mutlak değeri ort. 0.0320, std ort. 0.9991
model                     NFE   |ort - veri ort| ort.  std ort.  örnekler arası pikseller std
CFM (sigma_min 0,01)        1                  0.0027    0.0232                        0.0046
CFM (sigma_min 0,01)       20                  0.0148    0.9485                        0.1691
1-RF                        1                  0.0029    0.0207                        0.0039
1-RF                       20                  0.0148    0.9478                        0.1691
2-RF (200000 çift)          1                  0.0113    0.9835                        0.1715
2-RF (200000 çift)         20                  0.0114    0.9842                        0.1718
gerçek test görüntüleri: piksel başına std ort. 0.1924
aynı gürültüden 1 ve 20 adımlı örnekler arasında ortalama piksel L2 uzaklığı (28 x 28, [0, 1]):
  CFM (sigma_min 0,01)    7.4037   gizilde: 3.7123
  1-RF                    7.4378   gizilde: 3.7493
  2-RF (200000 çift)      0.3723   gizilde: 0.1219
```

![Aynı 12 gürültüden CFM, 1-RF ve 2-RF örnekleri, 1 ve 20 adım](gorsel/k3-sek-04.png)

*Şekil 4. Aynı 12 başlangıç gürültüsünden, her satır bir yöntem ve adım sayısı. Satır 1 ve 3 (CFM ve 1-RF, 1 adım): hepsi aynı bulanık "8"; 𝔼[*x*1] noktasının kod çözülmüş hâli. Satır 2 ve 4 (20 adım): çeşitli rakamlar. Satır 5 ve 6 (2-RF, 1 ve 20 adım): 1 adım ile 20 adım neredeyse aynı rakamlar (piksel L2 uzaklığı 0,3723; CFM ve 1-RF'de 7,40 ve 7,44).*

#### Yorum

- **1 adım.** CFM ve 1-RF: FID 1241,6 ve 1246,0 (tek nokta). 2-RF: 21,4. Tablonun ana sonucu: bir reflow turu 1 adımı kullanılır kılar.
- **20 adım.** CFM 22,3, 1-RF 22,3, 2-RF 20,4. Reflow 20 adımda da kazandırır (≈ 2,0 puan), ama 1 adımdaki sıçrama yok.
- **100 adım (referans).** CFM 19,7, 1-RF 19,7, 2-RF 20,3. 2-RF burada kaybeder. Olası neden (ayrı ölçmedim): reflow çiftlerdeki ayrıştırma hatasını (0,0107 bağıl) ve üretilen ölçeğin 0,9874'e küçülmesini miras alır. Alt sınır 18,3 (VAE sonsalı) ile 1-RF'in 100 adımlı farkı 1,4 puan: akışın kendi hatası.
- **Maliyet-kalite.** 1-RF 20 adımda 22,3'e 20 çağrıyla; 2-RF 1 çağrıyla 21,4. Aynı FID için 20 kat az çağrı. Ama 2-RF eğitimi için ek 100,1 sn ve 20,0 milyon çağrılık çift üretimi gerekti.
- **Düzlük.** *S*: 1-RF 6,9472 → 2-RF 0,0046; 1500 kat düşüş. FID'deki 1-adım sıçraması bununla uyumlu.
- **Sınır.** Bu, MNIST ve 16 boyutlu gizil için tek eğitim tohumuyla bir ölçümdür. Daha yüksek boyutlu gizilde (SD VAE: 4 kanal, 8× sıkıştırma) *S* ve FID ilişkisi ayrıca ölçülmelidir.

### Sık yapılan hatalar

**Hata 1: Ölçeği μ'dan ölçmek ya da başka VAE'nin çarpanını kullanmak.** Belirti: ölçekli veri std'si 1 yerine 1,1124 çıkar. Neden: std(*μ*) = 0,90624 sonsal belirsizliği saymaz; eğitimde *z* örneklendiği için varyans Var(μ) + 𝔼σ2'dir (0,82127 + 0,19491). Başka VAE'nin çarpanı (SD'nin 0,18215'i) bu VAE için 1,0'dan çok uzaktır. Çare: eğitim kümesinden *z*'yi örnekle, *c* = 1/std(*z*) ölç, kod çözücüye *x̂*₁/*c* ver.

**Hata 2: Kaybı kalite sanmak.** Belirti: 1-RF kaybı 23,49, 2-RF kaybı 0,007; "2-RF 3400 kat iyi". Neden: kayıp farklı eşleşmelerde ölçülür. Bağımsız eşleşmede Gauss tabanı 16*π*/2 = 25,13; deterministik çiftlerde *V* ≈ 0. Çare: kaliteyi FID ile, çiftlerin kendisini *S* ile ölç.

**Hata 3: Reflow'suz modelden 1 adımda örnek beklemek.** Belirti: 12 gürültünün hepsi aynı bulanık rakama gider; FID 1241,6 (CFM) ve 1246,0 (1-RF). Neden: *v*\*(*x*, 0) = 𝔼[*x*1] − *x* ve Euler adımı 𝔼[*x*1]'e varır (bölüm 4); gizil std'si 0,02. Çare: 8-20 adım ya da reflow; bu ikinci seçenek ek eğitim ister.

**Hata 4: Reflow'u her durumda kazanç sanmak.** Belirti: 100 adımda 2-RF FID'i 20,281, 1-RF'inki 19,734. Olası neden (ayrı ölçmedim): çiftler ayrıştırma hatası (0,0107 bağıl) ve ölçek küçülmesi (0,9874) taşır; ikinci ağ bunları kopyalar. Çare: az adım hedefleniyorsa reflow; çok adımda 1-RF yeter. Çift havuzunu küçültmek de zarar verir: 20 000 çiftte 1 adım FID 22,670 (21,429).

**Hata 5: FID tabanını gerçek veriyle kıyaslamak.** Belirti: "FID 19,7, gerçek test 1,34; model kötü". Neden: kod çözücü pratikte 18,3'ün altına inmez (gerçek sonsal örnekleri bile 18,3); 1,34 gizil modelin ulaşabileceği sayı değildir. Çare: kod çözücü tabanını (18,315) ve öncül tabanını (109,058) birlikte yaz.

**Hata 6: CFM ile 1-RF arasındaki küçük farkı yorumlamak.** Belirti: "CFM 22,304, 1-RF 22,329; CFM daha iyi". Neden: iki yöntem aynı kodla, yalnız *σ*ₘᵢₙ farkıyla eğitildi; fark örnekleme std'si (≈ 0,8) ve eğitim tohumu varyansı içindedir (ikincisini ölçmedim). Çare: birden çok eğitim tohumu, ya da farkı raporlamamak.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Tek bileşenli gizil örnekler *z* = (2, −1, 0, 1, 3). LDM Ek G'ye göre ölçek çarpanı *c* = 1/*σ̂* kaçtır? (Varyans 1/*N* ile.)

a) 0,7071

b) 0,5000

c) 1,4142

d) 0,5774

**Soru 2.** CFM, *σ*ₘᵢₙ = 0,1, *t* = 0,5, *x*₀ = 2, *x*₁ = 1 (tek boyut). *ψ*ₜ ve hedef nedir?

a) 1,5; −1,0

b) 1,6; −1,0

c) 1,6; −0,8

d) 1,5; −0,8

**Soru 3.** Reflow için 50 000 çift, her biri 50 Euler adımıyla üretiliyor. Çift üretiminin ağ çağrısı sayısı nedir?

a) 50 000

b) 2 500 000

c) 7 500 000

d) 15 360 000

**Soru 4.** *d* = 8 boyutlu Gauss veri (*x*1, *x*0 ∼ 𝒩(0, *I*)), düzgün *t*, OT yolu. CFM kaybının en küçük değeri nedir?

a) 16,00

b) 8,00

c) 6,28

d) 12,57

**Soru 5.** 1-RF için 𝔼‖*X*1 − *X*0‖2 = 32,0126, 𝔼‖*Z*1 − *Z*0‖2 = 1,5239, *V* ≤ 23,4869 (kayıp). RF (13) ile *V* yaklaşık 23,4869 alınırsa *S*(*Z*) kaçtır?

a) 8,5257

b) 23,4869

c) 7,0018

d) 30,4887

### Kendin yap

1. **Başka bir *t*.** Bölüm 3'ün formülüyle *t* = 0,25 için boyut başına koşullu varyansı ve *d* = 16 için kaybı hesapla. Bu değer 16 boyutlu tabandan (25,13) büyük mü, küçük mü? Neden? **Cevap:**  Var(*x*ₜ) = 0,0625 + 0,5625 = 0,625; Cov = 2·0,25 − 1 = −0,5; ℓ = 2 − 0,25/0,625 = 2 − 0,4 = 1,6. *d* = 16: 25,6. Tabandan (25,1327) büyük: tabanın ∫ ℓ *dt* ortalamasıdır; ℓ *t* = 0,5'te en büyük (2), uçlarda en küçük (1); *t* = 0,25 ortalamanın (*π*/2 = 1,5708) hafif üstünde.
2. **İki adım Euler, ölçeği geri al.** *x*₀ = (1,0; − 2,0), *v*(*x*₀, 0) = (−0,8; 1,2), `v(x_(0,5), 0,5) = (0,2; − 0,6)`, *c* = 0,992. *x̂*₁ ve kod çözücüye verilecek *ẑ* nedir? **Cevap:**  `x_(0,5) = x_0 + 0,5v = (1,0 − 0,4; − 2,0 + 0,6) = (0,6; − 1,4)`. `x̂_1 = x_(0,5) + 0,5v = (0,6 + 0,1; − 1,4 − 0,3) = (0,7; − 1,7)`. *ẑ* = *x̂*₁/*c* = (0,7056; − 1,7137). Çarpmak (*x̂*₁·*c*) ters yöndür: eğitimdeki *x*₁ = *cz*'nin tersi *ẑ* = *x̂*₁/*c*.
3. **Reflow maliyeti ve süre.** `N_(çift) = 500 000`, *K* = 50, eğitim 30 000 adım, *B* = 512. Üretim ve eğitim maliyetini ve oranı bul; 0,28 *μ*s/çağrı ile çift üretim süresini tahmin et; bir çift ortalama kaç kez görülür? **Cevap:**  Üretim 500 000·50 = 25 000 000 çağrı. Eğitim 30 000·512·3 = 46 080 000. Oran 0,5425. Süre 25·10⁶·0,28·10⁻⁶ = 7,0 sn (bu makinede, batch 20 000, MLP; ölçekleme doğrusal varsayımıyla). Bir çift 30 000·512/500 000 = 30,72 kez görülür. Havuz büyüdükçe çift başına bakış azalır; ezberleme riski düşer, çift üretim maliyeti artar.

## Cevaplar

### Konu 1: Flow matching türetmesi

#### Önce hatırla

**Soru 1.** `ln p_X (x) = ln p_Z (f(x)) + ln |det ∂f/∂x|` (RealNVP §3.3). *d*×*d* bir Jacobian'ın determinantı *O*(*d*³) işlemdir. Bu derste zamanı sürekliye taşıyacağız: determinant yerine iz (trace) çıkar. İz *O*(*d*) ile okunabilir.

**Soru 2.** *dx* = [*f* − (1/2)*g*²∇ₓ ln *p*ₜ(*x*)] *dt* (Song ve ark. 2021, denklem (13)). Deterministiktir ve SDE ile aynı marjinal yoğunlukları *p*ₜ üretir. Orada hız alanı skordan çıkıyordu. Bu derste hız alanını doğrudan regresyonla öğreneceğiz; skor ya da SDE gerekmez.

**Soru 3.** tr(*A*). Neden: *z*ᵀ*Az* = tr(*Azz*ᵀ) ve 𝔼[*zz*⊤] = *I*, dolayısıyla 𝔼[*z*⊤*Az*] = tr(*A* 𝔼[*zz*⊤]) = tr(*A*). Bu dersin 3. bölümünde aynı kestiriciyi hız alanının Jacobian'ına uygulayacağız ve varyansını hesaplayacağız.

#### Kendini sına

**Soru 1: b)** Doğru: ağırlıklar 0,731 ve 0,269; 0,731·1,5 + 0,269·(−2,5) = 0,424 (kapalı: (tanh 0,5 − 0,25)/0,5). Düz ortalama −0,5 sonsalı yok sayar. +1,5, *x* en yakın veriye "kesin" ait olsaydı doğru olurdu; burada iki veri de olasıdır. 0,731 bir ağırlıktır, hız değil.

**Soru 2: c)** Doğru: `t = 1 − t_SD3 = 0,7`. *z* = 0,7*x*₀ + 0,3*ε*: veri payı 0,7, yani veriye yakın. Bu derste `X_(0,7) = 0,7X_1 + 0,3X_0` aynı noktadır. "0,3; veriye yakın" yalnız kaynağın kendi *t*'sidir. İki gürültüye yakın seçenek, *t* = 1 ucunu karıştırır.

**Soru 3: a)** Doğru: Teorem 2'ye göre iki kayıp bir sabitle ayrılır ve sabit 𝔼‖*u**t*(*x*|*x*1)‖2 − 𝔼‖*u**t*(*x*)‖2 ≥ 0'dır. Bir *x* noktasına birden fazla *x*₁ uyduğu sürece *C* > 0. 1B örnekte *C* = 1,0176. Daha çok parametre *C*'yi küçültmez. Bağımsız eşleşme yanlış değildir; kayıp yapısı gereği *C*'yi içerir.

**Soru 4: c)** Doğru: *z*ᵀ*Az* = 5 + 5*z*₁*z*₂ ∈ {10, 0} eşit olasılıkla: ortalama 5 = tr*A*, varyans 25. Varyans formülü `2(‖S‖_F^2 − Σ S_ii^2) = 2(29,5 − 17) = 25`. 59, Gauss probun varyansıdır (`2‖S‖_F^2`). 10 değerlerden biridir, ortalama değil. Varyans 0 olsaydı kestirim tam olurdu; köşegen dışı terim varken olmaz.

**Soru 5: d)** Doğru: *x*₁ − (1 − *σ*ₘᵢₙ)*x*₀ = 2 − 0,9·(−0,5) = 2,45 (Lipman (23)). 1,55, *x*₀'ın işaretini yanlış almaktır (2 − 0,45). 2,5 = *x*₁ − *x*₀ yalnız *σ*ₘᵢₙ = 0 için doğrudur. 2,0 yalnız *x*₁'dir.

### Konu 2: Rectified flow ve düz yollar

#### Önce hatırla

**Soru 1.** *v*\*(*x*, *t*) = 𝔼[*X*1 − *X*0|*X**t* = *x*]: koşullu hızların sonsal ağırlıklı ortalaması (Lipman ve ark. 2022, Teorem 2). Sayı: ağırlıklar 0,731059 ve 0,268941, koşullu hızlar +1,5 ve −2,5; *v*\* = 0,424234. Bu derste aynı nesneye *rectified flow hızı* diyeceğiz ve onunla neler yapılabileceğini inceleyeceğiz.

**Soru 2.** Koşullu Jensen: *c*(𝔼[*Y*|*W*]) ≤ 𝔼[*c*(*Y*)|*W*]. Toplam beklenti: 𝔼[𝔼[*Y*|*W*]] = 𝔼[*Y*]. Bu derste Teorem 3.5'in ispatında Jensen iki kez, toplam beklenti bir kez kullanılır (bölüm 3).

**Soru 3.** Song ve ark. 2021, denklem (12), *σ* = 0: *x*ₜ₋₁ = √(*ᾱ*ₜ₋₁) *x̂*₀ + √(1 − *ᾱ*ₜ₋₁) *ε̂*, *x̂*₀ = (*x*ₜ − √(1 − *ᾱ*ₜ) *ε̂*)/√(*ᾱ*ₜ). Önceki adımdaki "temiz tahmin" ile "gürültü tahmini" yeniden karıştırılır. Bölüm 6(c)'de bu güncellemenin rectified flow'un Euler adımıyla birebir aynı olduğunu göstereceğiz.

#### Kendini sına

**Soru 1: a)** Doğru: 1 + 1 − 2 𝔼|*Z*0| = 2 − 1,5958 = 0,4042. 2,000 bağımsız eşleşmenin maliyetidir (𝔼[*Z*0*Z*1] = 0). 0,798 yalnız 𝔼|*Z*0|'dır. 1,596 düşüştür (2 − 0,404), maliyet değil.

**Soru 2: b)** Doğru: SNR = 0,0625/0,5625 = 0,1111; *ᾱ* = 0,0625/(0,0625 + 0,5625) = 0,1; *ᾱ*/(1 − *ᾱ*) = 0,1/0,9 = SNR. 0,0625 = *t*² payı olarak tek başına *ᾱ* değildir (*s*ₜ²'ye bölünmeli). 0,333 ve 0,25 *t*'nin doğrusal karşılıklarıdır. 9 ve 0,9, *t* = 0,75'in değerleridir.

**Soru 3: b)** Doğru: *t* = 0'da *X*₀ ⊥ *X*₁, *v**X*(*x*, 0) = 𝔼[*X*1] − *x*, adım sonucu 𝔼[*X*1]. Model sonlu olduğundan hafif dağılma var (std 0,036; 0,031). "Bulanık iki ay" ancak çok adımda belirir (SW1: 4 adımda 0,152, 20 adımda 0,038). Gürültüde kalmaz: Euler adımı −*x*₀ bileşenini siler. 2-rectified tek adımda SW1 0,0315, 1-rectified 0,5686.

**Soru 4: d)** Doğru: *S* = 2 − 0,4042 − 1,0176 = 0,5782. 1,5958 toplam düşüştür (*S* + *V*). 1,0176 *V*'nin kendisi. 0,4042 maliyettir. Kodda kuadratür 0,578167, benzetim 0,578928 verdi.

**Soru 5: c)** Doğru: `0,25< σ(u)< 0,75\iff|u|< ln3`; olasılık 2Φ(ln 3) − 1 = 0,7281 (örneklemle 0,7278). 0,500 düzgün dağılımın değeri. 0,272 uç kuyrukların toplamı. 0,972 `P(t< 0,1 veya t>0,9)=0,028`'in tümleyenidir (aralık 0,1-0,9).

### Konu 3: Proje: Gizil uzayda flow matching ve rectified flow

#### Önce hatırla

**Soru 1.** Lipman ve ark. 2022, (22)-(23): *ψ*ₜ(*x*₀) = (1 − (1 − *σ*ₘᵢₙ)*t*) *x*₀ + *t* *x*₁ ve ℒCFM = 𝔼‖*v**t*(ψ*t*(*x*0)) − (*x*1 − (1 − σmin)*x*0)‖2. *σ*ₘᵢₙ = 0 için yol *tx*₁ + (1 − *t*)*x*₀ ve hedef *x*₁ − *x*₀: Rectified Flow'un (1) amacıdır. Bu derste iki kayıp aynı kodla, tek bir sayı farkıyla eğitilir.

**Soru 2.** *q*(*z*|*x*) = 𝒩(μ(*x*), diag σ2(*x*)); *z* = *μ* + *σ*⊙*ε*, ε ∼ 𝒩(0, *I*) (Kingma ve Welling 2014, yeniden parametreleme). Toplam varyans yasası: Var(*z**j*) = 𝔼*x*[σ*j*2(*x*)] + Var*x*(μ*j*(*x*)). Birinci terim sonsal belirsizliktir, ikincisi ortalamaların yayılımıdır. Bölüm 1'de bu iki terimi sayıya dökeceğiz.

**Soru 3.** *t* = 0'da *X*₀ ile *X*₁ bağımsız olduğundan *v**X*(*x*, 0) = 𝔼[*X*1] − *x* ve *x* + *v**X*(*x*, 0) = 𝔼[*X*1]. Reflow (RF Algoritma 1): (*Z*₀, *Z*₁) çiftleriyle aynı amacı yeniden çözer; çift deterministiktir, doğrular kesişmez, *S* sıfıra iner ve tek adım yeter. Bu derste aynı olguyu 16 boyutlu gizil uzayda ve FID ile ölçeceksin.

#### Kendini sına

**Soru 1: a)** Doğru: ortalama 1, sapma kareleri 1, 4, 1, 0, 4, varyans 2, std √2 = 1,4142, *c* = 0,7071. 0,5 varyansın tersidir (1/*σ̂*²). 1,4142 std'nin kendisidir (çarpan tersidir). 0,5774 ortalama çıkarılmadan 1/√𝔼*z*2 = 1/√3 alınmasıdır.

**Soru 2: c)** Doğru: 1 − (1 − 0,1)·0,5 = 0,55; *ψ* = 0,55·2 + 0,5·1 = 1,6; hedef *x*₁ − 0,9*x*₀ = 1 − 1,8 = −0,8. (1,5; −1,0) *σ*ₘᵢₙ = 0'ın değeridir. (1,6; −1,0) yolda *σ*ₘᵢₙ'i, hedefte unutur. (1,5; −0,8) tersidir.

**Soru 3: b)** Doğru: çift × adım = 50 000·50 = 2 500 000 (yalnız ileri geçiş). 50 000 adım sayısını unutmaktır. 7 500 000 üretimde geri geçiş saymaktır (üretimde yoktur). 15 360 000 örnek eğitim maliyetidir (10 000·512·3).

**Soru 4: d)** Doğru: boyut başına ∫₀¹ ℓ(*t*)*dt* = *π*/2; 8·*π*/2 = 4*π* = 12,5664. 16 yalnız *t* = 1/2'deki değerdir (2*d*). 8 uçlardaki değerdir (*d*). 6,28 = 4·*π*/2 boyut sayısını yarıya almaktır.

**Soru 5: c)** Doğru: düşüş 32,0126 − 1,5239 = 30,4887; *S* = 30,4887 − 23,4869 = 7,0018 (kodda doğrudan ölçülen 6,9472). 8,5257 = 32,0126 − 23,4869 maliyeti çıkarmayı unutmaktır. 23,4869 *V*'nin kendisidir. 30,4887 toplam düşüştür (*S* + *V*).

## Ders özeti

- OT yolunda *t* = 0,5 ve *x* = 0,25 için marjinal yoğunluk 0,481583'tür; sonsal ağırlıklar 0,731059 ve 0,268941'dir. Marjinal hız 0,731059·1,5 + 0,268941·(−2,5) = 0,4242 olur ve kapalı biçim (tanh 0,5 − 0,25)/0,5 = 0,424234 ile aynıdır.
- Aynı noktada *x̂*1 = 0,462117, ε̂ = 0,037883 ve *v̂* = 0,424234'tür. Akış doğruları izlemez: A doğrusunun başlangıcı *z*0 = −0,5'ten akınca *Z*0,5 = −0,3980 olur (doğru değer +0,25 olurdu) ve akış −1'e gider.
- Gizil ölçek çarpanı *c* = 1/1,1409 = 0,8765'tir ve ölçekli standart sapma 1,0000 olur. OT yolunda σmin = 0 iken hedef (0,7; 1,4), σmin = 0,01 iken (0,705; 1,39) çıkar. 1B alanda Euler *N* = 1 adımda 0'a (veri ortalaması), *N* = 2 adımda −0,4621'e, *N* = 4 adımda −0,9999'a ulaşır.

## Gezinme

- Önceki ders: Derin Öğrenme 6.3 — Skor, SDE, hızlı örnekleme ve yönlendirme (yakında)
- Sonraki ders: Derin Öğrenme 6.5 — Latent difüzyon ve difüzyon transformer (yakında)
- Aşama dizini: [Derin Öğrenme 6 — Üretken modeller ve 3B görü: dizin](https://rose-omer.github.io/ml-yol-haritasi/asama-6/index.html)
- Kod (depo): [https://github.com/rose-omer/ml-yol-haritasi](https://github.com/rose-omer/ml-yol-haritasi)

## Kaynaklar

Kaynak 1: [Lipman, Chen, Ben-Hamu, Nickel, Le — Flow Matching for Generative Modeling (2022)](https://arxiv.org/abs/2210.02747) — Konu 1: §2: akış (1)-(2), itme (3)-(4); §3: FM kaybı (5), marjinal yol (6)-(7), marjinal hız (8), Teorem 1; §3.2: CFM (9), Teorem 2; §4: Gauss yol (10), akış (11)-(12), (13)-(14), Teorem 3 (15); §4.1: VE (16)-(17), VP (18)-(19), OT (20)-(23); Ek A: Teorem 1-3 ispatları, (25); Ek B: süreklilik denklemi (26); Ek C: olabilirlik (27)-(34). Konu 2: OT yolu (22)-(23), CFM; bu dersin hız alanı ile bağ (bölüm 1). Konu 3: koşullu OT yolu (22) ve CFM kaybı (23), *σ*ₘᵢₙ; bölüm 2.

Kaynak 2: [Lipman ve ark. — Flow Matching Guide and Code (2024)](https://arxiv.org/abs/2412.06264) — Konu 1: §3.4: akış ve hız (3.19)-(3.21); §3.5: olasılık yolu ve süreklilik denklemi (3.22)-(3.29), Teorem 1-2; §3.6: anlık değişken değişimi ve Hutchinson (3.30)-(3.33); §4.2-4.4: marjinal yol ve hız (4.4)-(4.12), Teorem 3 (marjinalleştirme), (4.14)-(4.18); §4.5: FM ve CFM kayıpları (4.22)-(4.24), Teorem 4, Önerme 1; §4.6: koşullu akışlar (4.28)-(4.34); §4.7: OT ve doğrusal koşullu akış. Konu 2: Konu 1'deki gösterim için.

Kaynak 3: [Liu, Gong, Liu — Flow Straight and Fast: Rectified Flow (2022)](https://arxiv.org/abs/2209.03003) — Konu 1: denklem (1): *X*ₜ = *tX*₁ + (1 − *t*)*X*₀ (zaman kuralı karşılaştırması). Konu 2 ayrıntılı işler. Konu 2: §2.1: amaç (1), çözüm (2), Algoritma 1; §2.2: marjinal koruma, taşıma maliyeti, düzlük (3), Burgers, damıtma, `v^X` kapalı biçimi (4), tahminci (5); §2.3.1: olasılık akışı ODE'leri ve DDIM, (7)-(8); §3.1: Tanım 3.1-3.2, Teorem 3.3, (9)-(11); §3.2: Teorem 3.5; §3.3: Teorem 3.6, *V* (12), Teorem 3.7, (13); §3.4: Teorem 3.8, Lemma 3.9, Teorem 3.10; §3.5: Önerme 3.11, (14)-(18); §5: Tablo 1, Şekil 8-10. Konu 3: amaç (1), Algoritma 1 (eğitim, örnekleme, reflow), düzlük (3), özdeşlik (13); bölüm 2 ve 5.

Kaynak 4: [Esser ve ark. — Scaling Rectified Flow Transformers (SD3, 2024)](https://arxiv.org/abs/2403.03206) — Konu 1: denklem (13): *z*ₜ = (1 − *t*)*x*₀ + *tε* (zaman kuralı karşılaştırması). Konu 2: denklem (13): *z*ₜ = (1 − *t*)*x*₀ + *tε*, `w_t^RF = t/(1 − t)`; §3.1: ağırlık (18), logit-normal (19); §5.1.1: Tablo 1-2. Konu 3: denklem (13): zaman kuralının tersi (Sezgi tablosu).

Kaynak 5: [Song, Sohl-Dickstein, Kingma, Kumar, Ermon, Poole — Score-Based Generative Modeling through SDEs (2021)](https://arxiv.org/abs/2011.13456) — Konu 1: denklem (13): olasılık akışı ODE'si (bölüm 9'daki VP eşitliği).

Kaynak 6: [Dinh, Sohl-Dickstein, Bengio — Density Estimation using Real NVP (2016)](https://arxiv.org/abs/1605.08803) — Konu 1: §3.3 değişken değişimi (hatırla sorusu 1).

Kaynak 7: [Song, Meng, Ermon — Denoising Diffusion Implicit Models (2021)](https://arxiv.org/abs/2010.02502) — Konu 2: denklem (12): DDIM güncellemesi (bölüm 6(c)).

Kaynak 8: [Salimans, Ho — Progressive Distillation for Fast Sampling of Diffusion Models (2022)](https://arxiv.org/abs/2202.00512) — Konu 2: Ek D: *v*-parametrelemesi; bizim *v*'den farkı (bölüm 6(a)).

Kaynak 9: [Rombach ve ark. — High-Resolution Image Synthesis with Latent Diffusion Models (2022)](https://arxiv.org/abs/2112.10752) — Konu 3: Ek G: gizili bileşen std'sine bölerek ölçekleme; Ek D.1: gizil varyansı ve SNR; bölüm 1.

Kaynak 10: [Kingma, Welling — Auto-Encoding Variational Bayes (2014)](https://arxiv.org/abs/1312.6114) — Konu 3: yeniden parametreleme *z* = *μ* + *σ*⊙*ε*; Ders 6.1'deki VAE.

Kaynak 11: [Heusel ve ark. — GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium (2017)](https://arxiv.org/abs/1706.08500) — Konu 3: FID tanımı; bölüm 6.

Takıldığın adımı yorumlara yaz; ders numarasını ve adımı belirt.
