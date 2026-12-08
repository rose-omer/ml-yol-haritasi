# Derin Öğrenme 6.3 — Skor, SDE, hızlı örnekleme ve yönlendirme: skor, sde, ddim, edm, yönlendirme

Derin Öğrenme Türkçe · Aşama 6 · Ders 6.3 · Okuma süresi: yaklaşık 411 dk

**Bu dersin sonunda:**

- Skoru ve normalleştirme sabitinden bağımsızlığını türetir, Langevin güncellemesinin durağan dağılımını Fokker-Planck ile gösterir, Hyvärinen'in örtük skor eşlemesini ve gürültü giderici skor eşlemesini kurar, Tweedie formülünü DDPM kaybına bağlarsın.
- Brown hareketini ve Itô formülünü kurar, VE ve VP SDE'yi ve DDPM'in VP-SDE limitini türetir, Anderson'ın ters-zaman SDE'sini ve olasılık akışı ODE'sini çıkarır, tahmin-düzelt örnekleyicisini yazarsın.
- DDPM kaybının yalnız marjinallere bağlı olduğunu görür, Markov olmayan *q*σ ailesini kurar, DDIM güncellemesini üç parçaya ayırır, η = 0 ve η = 1 uçlarını cebirle gösterir, eğitilmiş ağı 10-50 adımda yeniden eğitmeden kullanırsın.
- EDM gösterimini kurar, ön koşullandırma katsayılarını birim varyans koşulundan türetir, Euler ve Heun adımlarını ve yerel hata mertebelerini uygular, DPM-Solver'ı log-SNR değişkeninde türetirsin.
- Koşullu skoru Bayes kuralıyla ayırır, sınıflandırıcı yönlendirmesini ve sınıflandırıcısız yönlendirme formülünü türetir, ölçeğin dağılımı keskinleştirdiğini ve *w*'nin ödünleşimini ölçersin.
- Projede MNIST'te etiket koşullu U-Net'i sıfırdan eğitir, DDPM ve DDIM ile örnekler, FID'i üç tohumla ve süreyle raporlar, ezberleme denetimini yaparsın.
- Her konunun kodunu çalıştırır: tavlanmış Langevin, ters VP-SDE ve olasılık akışı ODE'si, DDIM ve DPM-Solver örnekleyicileri, *w* taraması ve proje betiği; çıktıları kâğıttaki sayılarla karşılaştırırsın.

## Bu derste

- Konu 1: Skor eşleme ve Langevin dinamiği
- Konu 2: SDE bakışı ve olasılık akışı ODE'si
- Konu 3: DDIM: deterministik ve hızlı örnekleme
- Konu 4: EDM ve yüksek mertebe ODE çözücüleri
- Konu 5: Sınıflandırıcılı ve sınıflandırıcısız yönlendirme
- Konu 6: Proje: Sıfırdan DDPM ve DDIM

## Konu 1: Skor eşleme ve Langevin dinamiği

### Önce hatırla

Önceki derslerden üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 ([Ders 6.2, Konu 1](0006-difuzyon-ileri-sureci.html)): *q*(*x*ₜ|*x*₀)'ın kapalı biçimini yaz. *ᾱ*ₜ = 0,64 için √(*ᾱ*ₜ) ve √(1 − *ᾱ*ₜ) kaçtır?

**Soru 2.** Soru 2 ([Ders 6.2, Konu 3](0008-ddpm-kaybi-elbodan-basit-kayba.html)): *L*simple = 𝔼‖ε − εθ(*x**t*, *t*)‖2 kaybını en aza indiren `ε_θ` hangi büyüklüktür?

**Soru 3.** Soru 3 ([Ders 6.2, Konu 4](0009-ddpm-unet-egitim-ornekleme.html)): DDPM Algoritma 2'nin bir adımını `ε_θ` cinsinden yaz. Adımda hangi iki parça var?

### Neden gerekli

Üretken modelin işi, veri dağılımı `p_(data) (x)`'den örnek çekmektir. Dağılımı yoğunluk olarak yazmak için normalleştirme sabiti gerekir. `p_θ (x) = e^(−E_θ(x))/Z_θ` biçiminde bir model `Z_θ = ∫ e^(−E_θ) dx` integralini ister. Bu integral yüksek boyutta hesaplanamaz. VAE (Ders 6.1) alt sınır koydu, GAN (Ders 6.1, Konu 4) yoğunluğu hiç yazmadı, flow (Ders 6.1, Konu 5) ise mimariyi tersinir olmaya zorladı. Skor tabanlı modelleme dördüncü bir yol açar: yoğunluğun kendisi yerine logaritmasının gradyanını öğren. Gradyanda *Z* kaybolur.

Bu ders dört soruyu cevaplar:

- **Skordan örnek nasıl çekilir?** Langevin dinamiği: skor yönünde küçük adım ve gürültü. Durağan dağılımı *p*'dir.
- **Skor veriden nasıl öğrenilir?** Doğrudan hedef `∇ln p_(data)` bilinmez. Hyvärinen'in kısmi integrasyonu hedefi örnekten hesaplanır yapar ama Jacobian izi ister. İzi atmanın iki yolu var: dilimli skor eşleme ve gürültü giderici skor eşleme.
- **Neden gürültü düzeyi gerekir?** Skor düşük yoğunluklu bölgede kestirilemez ve Langevin karışım ağırlığını göremez. Çok düzeyli gürültü ve tavlama ikisini de çözer.
- **DDPM ile ne ilgisi var?** *ε*-tahmini, ölçeklenmiş bir skor tahminidir. Konu 2'de aynı nesneyi sürekli zamanda göreceğiz.

Yang Song'un skor tabanlı üretim yazısı aynı sıralamayı izler: skor, Langevin, skor eşleme, gürültü ekleme, çok düzey, tavlama, SDE. Yazı bu derste indirilmiş kaynak değildir; sıralamayı yalnız yol haritası olarak anıyoruz ve sayfa ya da denklem numarası vermiyoruz. Denklem numaraları aşağıdaki makalelerdendir.

### Sezgi

- **Skor, yoğunluğun tırmanma yönüdür.** Her noktada bir ok: "yoğunluk buradan itibaren en hızlı bu yönde artıyor". Okun uzunluğu ln *p*'nin eğimidir. Tepede ok sıfırdır.
- **Normalleştirme sabiti ok yönünü değiştirmez.** *p*'yi *c* ile çarpmak ln *p*'yi sabit kadar kaydırır. Kaydırmanın gradyanı sıfırdır.
- **Langevin = tırmanma + sarsıntı.** Yalnız tırmanırsan en yakın tepeye çökersin (en olası nokta). Yalnız gürültü eklersen her yere yayılırsın. İkisinin belirli oranı, *p*'yi örnekler: sürükleme *η*/2, gürültü varyansı *η*.
- **Karışım ağırlığı okta görünmez.** İki tepe arasında ok hangi tepeye yakınsan ona bakar. Tepelerin ağırlık oranı yalnız sınırın yerini biraz kaydırır. Zincir hangi havzada başladıysa orada kalır. Şekil 1 bunu bir boyutta gösterir.
- **Gürültü havzaları birleştirir.** Veriye büyük *σ* gürültüsü ekle: iki tepe birbirine karışır, aradaki boş bölge dolar, ok orada da anlamlı olur ve ağırlık bilgisi okta görünür. Sonra *σ*'yı yavaş yavaş küçült, her düzeyde bir önceki düzeyin örneğinden devam et. Bu tavlamadır (Şekil 2).
- **Gürültü gidermek skor öğretir.** Gürültülü *x̃* görünce temiz *x*'in yönünü tahmin etmeye çalışan ağ, *x̃*'ten *x*'e giden vektörü öğrenir. Bu vektör ortalamada skordur. Hyvärinen'in izli hedefi yerine bu basit regresyon çalışır (Şekil 3).

![Bir boyutlu iki modlu yoğunluk ve skor okları](gorsel/k1-sek-01.png)

*Şekil 1. İki modlu yoğunlukta skor okları. Ok yönü her yerde en yakın moda bakar; ortadaki sınır ağırlık oranından yalnız ln 4/10 ≈ 0,14 birim kayar. Bu yüzden skoru bilen Langevin zinciri tepelerin ağırlık oranını geri veremez (bölüm "Matematik", adım 8).*

![Tavlanmış Langevin: beş gürültü düzeyi, yoğunluk keskinleşir, adım küçülür](gorsel/k1-sek-02.png)

*Şekil 2. Tavlanmış Langevin: *σ*ᵢ geometrik azalır (*σ*₁ = 10, *σ*₁₀ = 0,1); yoğunluk büyük *σ*'da tek geniş tepe, küçük *σ*'da veriye yakın iki dar tepedir. Her çerçeve kendi tepe yüksekliğine göre çizilmiştir (yükseklikler karşılaştırılamaz). Beş çerçeve 10 düzeyin 5'idir (1, 3, 5, 7, 10). Adım *α*ᵢ düzeyle birlikte küçülür.*

![Skor eşleme hedeflerinin birbirine bağlanması](gorsel/k1-sek-03.png)

*Şekil 3. Skor eşleme hedeflerinin akrabalığı. Sol kol gürültüsüz veriyle çalışır ve Jacobian izi ister; dilimli yöntem izi tek ileri kip geçişine indirir. Sağ kol veriye gürültü ekler ve izi hiç içermez; DDPM'in *ε*-kaybı bu kolun bir özel durumudur.*

### Matematik: adım adım

**Gösterim.** *x* ∈ ℝ*D* veri noktası, *p* ya da `p_(data)` veri yoğunluğu. Skor ∇*x*ln *p*(*x*) ∈ ℝ*D*. Skor ağı `s_θ (x)` ya da gürültü düzeyine bağlı `s_θ (x, σ)`. Gürültülü örnek *x̃* = *x* + *σz*, *z* ∼ 𝒩(0, *I*); bunun yoğunluğu `q_σ (x̃) = ∫ q_σ (x̃|x)p(x)dx`. Langevin adım büyüklüğü *η*. **Dikkat:** iki kaynak bu simgeleri farklı kullanır.

![Tablo](gorsel/k1-tab-01.png)

Bu derste difüzyondaki gürültüye *ε* dememiz sürer (Ders 6.2). Langevin adım büyüklüğüne *η* deriz; NCSN'in tavlamadaki taban adımına *η*₀ (NCSN'de *ε*). Denklem numaraları kaynağa göredir; her türetmenin yanında yazılıdır.

#### 1. Skor ve normalleştirme sabiti

Enerji tabanlı model: `p_θ (x) = e^(−E_θ(x))/Z_θ`, `Z_θ = ∫ e^(−E_θ(x)) dx` (EBM bölüm 2). Logaritma al ve *x* üzerinden türet:

![Formül: \nabla_x \ln p_\theta(x) = -\nabla_x E_\theta(x) - \underbrace{\nabla_x \ln Z_\theta}_{=\,0} = -\nabla_x E_\theta(x)](gorsel/k1-form-01.png)

(EBM denklem (5)). `Z_θ` *x*'e bağlı değildir; bir sabittir ve türevi sıfırdır. Üç sonuç:

![Türetme kartı: 1. Skor ve normalleştirme sabiti](gorsel/k1-tur-01.png)

*Türetme kartı: Skor ve normalleştirme sabiti (adımlar numaralı).*

#### 2. Langevin dinamiği ve durağan dağılımı

**Güncelleme.** Sabit *η* > 0, ilk nokta *x*₀ ∼ *π* (basit bir önsel):

![Formül: x_k = x_{k-1} + \frac{\eta}{2}\,\nabla_x \ln p(x_{k-1}) + \sqrt{\eta}\,z_k, \qquad z_k \sim \mathcal N(0, I)](gorsel/k1-form-02.png)

(NCSN denklem (4); EBM denklem (6)). *η* → 0 ve *k* → ∞ iken *x*ₖ'nın dağılımı *p*'dir; *η* > 0 ve *k* sonluyken hata kalır, Metropolis-Hastings düzeltmesi gerekir ama pratikte atlanır (NCSN §2.2). Aşağıda sonucun nedenini ve hatanın büyüklüğünü türetiyoruz.

**Sürekli zaman.** *dx* = (1/2)∇ln *p*(*x*) *dt* + *dw* SDE'sini düşün (*w* Brown hareketi; *dw* ∼ 𝒩(0, *dt* *I*)). Euler-Maruyama ile *dt* = *η* alınırsa yukarıdaki güncelleme çıkar: sürükleme terimi (1/2)∇ln *p*·*η*, gürültü terimi √*ηz*. Konu 2 bu ayrıklaştırmayı ve Itô hesabını ayrıntılı kurar; burada gereken tek araç Itô formülünün sonucudur: *b* sürüklemeli *dx* = *b* *dt* + *dw* için düzgün *φ* fonksiyonunda

![Formül: \frac{d}{dt}\mathbb E[\varphi(x_t)] = \mathbb E\big[b(x_t)\cdot\nabla\varphi(x_t) + \tfrac12\Delta\varphi(x_t)\big].](gorsel/k1-form-03.png)

![Türetme kartı: 2. Langevin dinamiği ve durağan dağılımı](gorsel/k1-tur-02.png)

*Türetme kartı: Langevin dinamiği ve durağan dağılımı (adımlar numaralı).*

**Ayrık adımın yanlılığı (1B Gauss).** *p* = 𝒩(0, 1), skor −*x*. Güncelleme: *x*ₖ = (1 − *η*/2) *x*ₖ₋₁ + √*η* *z*ₖ. *a* = 1 − *η*/2 de. *x*ₖ₋₁ ile *z*ₖ bağımsızdır, dolayısıyla

![Formül: \mathbb E[x_k] = a\,\mathbb E[x_{k-1}], \qquad v_k = a^2 v_{k-1} + \eta.](gorsel/k1-form-04.png)

![Türetme kartı: 2. Langevin dinamiği ve durağan dağılımı](gorsel/k1-tur-03.png)

*Türetme kartı: Langevin dinamiği ve durağan dağılımı (adımlar numaralı).*

Yani ayrık Langevin, hedef varyansı *η*/4 oranında şişirir. *η* → 0'da hata sıfıra gider; kesin sıfır olması için Metropolis-Hastings kabul/ret adımı gerekir. Genel 𝒩(0, *s*2) için sonuç Alıştırma 1'dedir.

#### 3. Açık skor eşleme hedefi ve neden hesaplanamaz

En doğal eğitim hedefi, Fisher uzaklığının yarısıdır (EBM denklem (7)):

![Formül: J_{\text{ESM}}(\theta) = \tfrac12\,\mathbb E_{p}\big\|s_\theta(x) - \nabla_x\ln p(x)\big\|^2.](gorsel/k1-form-05.png)

Karesini aç:

![Formül: J_{\text{ESM}} = \tfrac12\mathbb E\|s_\theta\|^2 - \mathbb E\big[s_\theta\cdot\nabla\ln p\big] + \underbrace{\tfrac12\mathbb E\|\nabla\ln p\|^2}_{C_p,\ \theta\text{'dan bağımsız}}.](gorsel/k1-form-06.png)

Ortadaki terim `∇ln p_(data)`'yı içerir. Elimizde yalnız `p_(data)`'dan örnekler var, yoğunluk ve gradyanı yok. Bu terimi örneklerden hesaplamak gerekir.

#### 4. Hyvärinen: kısmi integrasyonla örtük hedef

![Türetme kartı: 4. Hyvärinen: kısmi integrasyonla örtük hedef](gorsel/k1-tur-04.png)

*Türetme kartı: Hyvärinen: kısmi integrasyonla örtük hedef (adımlar numaralı).*

Bu NCSN denklem (1)'dir. *C*ₚ *θ*'ya bağlı değildir, atılır. Beklenti veri örnekleriyle tahmin edilir: bilinmeyen yoğunluk gitti. Enerji gösteriminde `s_θ = −∇E_θ` alınırsa `tr ∇s_θ = −ΔE_θ` olur ve hedef 𝔼[1/2‖∇*E*θ‖2 − Δ*E*θ]'dır.

**Dikkat (kaynakta işaret).** EBM yazısı denklem (8)'de ikinci türev terimini `+∂^2 E_θ/(∂x_i)^2` olarak yazar. Yukarıdaki türetme − işaretini verir (Hyvärinen'in orijinali *ψ* = ln *p* için +∂ᵢ²*ψ* yazar; *ψ* = −*E* koyunca işaret döner). Bu derste 1B Gauss'la denetledik: *E* = *ax*²/2 ve *p* = 𝒩(0, 1) için 𝔼[−*E*′′ + 1/2*E*′2] = −*a* + *a*2/2 açık hedefe tam uyar; +*E*′′ ile *a* + *a*²/2 çıkar ve en iyi *a* negatif olurdu. Makaledeki işaretin yazım hatası olduğunu düşünüyoruz; kaynak metnin bu satırı bu derste doğrulanamadı.

**Maliyet.** tr ∇*s* = Σᵢ ∂*s*ᵢ/∂*x*ᵢ toplamında her terim ayrı bir çıktı bileşeninin gradyanıdır. Geri yayılım bir geçişte yalnız bir skaler çıktının tüm gradyanını verir. *D* terim için *D* geri geçiş gerekir. MNIST'te *D* = 784, yani bir eğitim adımında 784 geri geçiş (NCSN §2.1: yöntem derin ağlara ve yüksek boyuta ölçeklenmez; EBM §4: tam ikinci türev maliyeti *D* ile büyür). Bölüm "Kod"da ölçülen: *D* = 784, *B* = 64 için tam iz 366,8 ms, tek dilimli geçiş 4,08 ms.

#### 5. Dilimli (sliced) skor eşleme

Fikir: iz, rastgele bir yöne izdüşümle tahmin edilir. *v* rastgele vektör, 𝔼[*vv*⊤] = *I* (standart Gauss ya da ±1 Rademacher). *A* ∈ ℝ*D*×*D* için

![Formül: \mathbb E_v[v^\top A v] = \mathbb E\operatorname{tr}(A vv^\top) = \operatorname{tr}\big(A\,\mathbb E[vv^\top]\big) = \operatorname{tr}A.](gorsel/k1-form-07.png)

(Hutchinson tahmincisi.) `A = ∇_x s_θ` koy. `v^T (∇_x s_θ)v` hesabı için Jacobian'ı kurmak gerekmez: `(∇_x s_θ)v` bir Jacobian-vektör çarpımıdır (JVP) ve ileri kip otomatik türevle tek geçişte çıkar; sonra *v* ile iç çarpım alınır. Hedef:

![Formül: J_{\text{SSM}}(\theta) = \mathbb E_{v}\,\mathbb E_{p}\Big[v^\top\nabla_x s_\theta(x)\,v + \tfrac12\|s_\theta(x)\|^2\Big]](gorsel/k1-form-08.png)

(NCSN denklem (3)). Üç not:

![Türetme kartı: 5. Dilimli (sliced) skor eşleme](gorsel/k1-tur-05.png)

*Türetme kartı: Dilimli (sliced) skor eşleme (adımlar numaralı).*

#### 6. Gürültü giderici skor eşleme (DSM) ve açık hedefle eşitliği

İzi tamamen atmanın yolu: veriye bilinen bir gürültü ekle (Vincent 2011; EBM §4.1 denklem (9)-(10), NCSN denklem (2)). *q*σ(*x̃*|*x*) = 𝒩(*x̃*;  *x*,  σ2*I*) ve `q_σ (x̃) = ∫ q_σ (x̃|x) p(x) dx`. Hedef, bozulmuş dağılımın skorudur; onun açık hedefi:

![Formül: J_{\text{ESM}}^{q}(\theta) = \tfrac12\,\mathbb E_{q_\sigma(\tilde x)}\big\|s_\theta(\tilde x) - \nabla\ln q_\sigma(\tilde x)\big\|^2.](gorsel/k1-form-09.png)

İddia: bu hedef, aşağıdaki tamamen hesaplanabilir hedefe *θ*'dan bağımsız bir sabit kadar eşittir:

![Formül: J_{\text{DSM}}(\theta) = \tfrac12\,\mathbb E_{p(x)\,q_\sigma(\tilde x|x)}\big\|s_\theta(\tilde x) - \nabla_{\tilde x}\ln q_\sigma(\tilde x|x)\big\|^2.](gorsel/k1-form-10.png)

![Türetme kartı: 6. Gürültü giderici skor eşleme (DSM) ve açık hedefle eşitliği](gorsel/k1-tur-06.png)

*Türetme kartı: Gürültü giderici skor eşleme (DSM) ve açık hedefle eşitliği (adımlar numaralı).*

NCSN bunu *σ*'ya bağlı biçimde yazar: ℓ(θ; σ) = 1/2𝔼*p*(*x*)𝔼*x̃* ∼ 𝒩(*x*, σ2*I*)‖*s*θ(*x̃*, σ) + (*x̃* − *x*)/σ2‖2 (denklem (5)). **Bedel:** `s* = ∇ln q_σ`, `∇ln p_(data)` değil. İkisi ancak *σ* küçükken yaklaşık eşittir (NCSN §2.1). Küçük *σ*'da hedef −*z*/*σ* büyür ve eğitim varyansı artar (EBM denklem (11)). Bu gerilim, çok düzeyli gürültüye götürür.

#### 7. Tweedie formülü ve gürültü-skor eşitliği

DSM'nin 5. adımı, bir şey daha söylüyor: ∇ln *q*σ(*x̃*) = 𝔼[−(*x̃* − *x*)/σ2 | *x̃*] = −(*x̃* − 𝔼[*x*|*x̃*])/σ2. Düzenle:

![Formül: \mathbb E[x\,|\,\tilde x] = \tilde x + \sigma^2\,\nabla\ln q_\sigma(\tilde x).](gorsel/k1-form-11.png)

Bu Tweedie formülünün Gauss durumudur. Anlamı: gürültülü noktadan en iyi (karesel anlamda) temiz nokta tahmini, noktanın skor yönünde *σ*² kadar itilmesiyle bulunur. DDPM'de ileri süreç *q*(*x**t*|*x*0) = 𝒩(√(ᾱ*t*)*x*0,  (1 − ᾱ*t*)*I*) olduğundan aynı hesap ortalama √(*ᾱ*ₜ)*x*₀, varyans 1 − *ᾱ*ₜ ile yapılır:

![Türetme kartı: 7. Tweedie formülü ve gürültü-skor eşitliği](gorsel/k1-tur-07.png)

*Türetme kartı: Tweedie formülü ve gürültü-skor eşitliği (adımlar numaralı).*

DDPM örnekleme adımı da skor cinsinden okunur: `ε_θ = −√(1 − ᾱ_t) s_θ` koy; `x_(t−1) = (1/√(α_t))(x_t + β_ts_θ (x_t, t)) + σ_t z`. Bu bir Langevin adımı değildir: sürükleme `β_t s_θ` ((*η*/2)*s* değil) ve *x*ₜ önce 1/√(*α*ₜ) ile büyütülür; çünkü adım, gürültü düzeyini *t*'den *t* − 1'e de değiştirir. Langevin gürültü düzeyini sabit tutar. Konu 2 ikisini tek SDE'de birleştirir.

#### 8. Düşük yoğunluklu bölgeler ve karışım ağırlığı körlüğü

![Türetme kartı: 8. Düşük yoğunluklu bölgeler ve karışım ağırlığı körlüğü](gorsel/k1-tur-08.png)

*Türetme kartı: Düşük yoğunluklu bölgeler ve karışım ağırlığı körlüğü (adımlar numaralı).*

#### 9. Çok gürültü düzeyli skor ağı (NCSN) ve tavlanmış Langevin

**Düzeyler.** {*σ*ᵢ}ᵢ₌₁ᴸ pozitif geometrik dizi: `σ_1/σ_2 = … = σ_(L−1)/σ_L > 1` (NCSN §4.1). *σ*₁ yeterince büyük (modları birleştirir), `σ_L` yeterince küçük (veriye yakın). Tek ağ bütün düzeyleri öğrenir: `s_θ (x, σ) ≈ ∇ln q_σ (x)` her *σ* ∈ {*σ*ᵢ} için.

**Kayıp.** ℒ(θ) = 1/*L*∑*i* = 1*L*λ(σ*i*) ℓ(θ; σ*i*) (NCSN denklem (6)), ℓ denklem (5)'tir. Sonuç: *λ* pozitifse kayıp *L* tane DSM'nin konik birleşimidir; en iyisi her *σ*ᵢ için `∇ln q_(σ_i)`. *λ* seçimi: eğitilmiş ağda `‖s_θ‖ ∝ 1/σ` görülür; bu yüzden *λ*(*σ*) = *σ*² seçilir ve

![Formül: \lambda(\sigma)\,\ell(\theta;\sigma) = \tfrac12\,\mathbb E\Big\|\sigma\,s_\theta(\tilde x,\sigma) + \tfrac{\tilde x - x}{\sigma}\Big\|^2 = \tfrac12\,\mathbb E\|\sigma\,s_\theta + z\|^2.](gorsel/k1-form-12.png)

Burada *z* birim varyanslıdır ve `‖σs_θ‖ ∝ 1`'dir; böylece her düzeyin kaybı aynı mertebededir. Bizim kodumuz bunu açıkça uygular: ağ *f* üretir, `s_θ = f/σ`; hedef *f* ≈ −*z*. Ağırlık seçmezsek kayıp *σ* ile 1/*σ*² büyür: kodda *σ*₁₀ = 0,1 için DSM değeri 99,3, *σ*₁ = 10 için 0,0012 (bölüm "Kod").

**Tavlanmış Langevin (NCSN Algoritma 1).** *x̃*₀ başlat. *i* = 1, …, *L* için: `α_i = η_0σ_i^2/σ_L^2`; *t* = 1, …, *T* için *z**t* ∼ 𝒩(0, *I*), `x̃_t ← x̃_(t−1) + (α_i/2)s_θ (x̃_(t−1), σ_i) + √(α_i) z_t`; sonra `x̃_0 ← x̃_T`. Çıktı `x̃_T`.

![Türetme kartı: 9. Çok gürültü düzeyli skor ağı (NCSN) ve tavlanmış Langevin](gorsel/k1-tur-09.png)

*Türetme kartı: Çok gürültü düzeyli skor ağı (NCSN) ve tavlanmış Langevin (adımlar numaralı).*

#### 10. Yol haritası: ders sonrası

Konu 2: *σ* sürekli olur; NCSN'in (varyans patlayan) ve DDPM'in (varyans koruyan) zincirleri iki SDE'dir. Skorun yerine konan ağla ters zaman SDE'si örnekler. Konu 3-4: aynı ağı ayrık olarak daha az adımda çözmek (DDIM, EDM). Bu derste kurulan üç araç hep geri döner: (i) `ε_θ = −√(1 − ᾱ_t) s_θ`, (ii) Tweedie, (iii) *σ*ₜ² = 1 − *ᾱ*ₜ ağırlığı.

### Elle örnek

Bütün sayılar bölüm "Kod"daki çalıştırmayla doğrulandı (Çıktı bölümünde bölüm numaraları var).

#### A. Skor, normalleştirme sabitinden bağımsızdır

`p̃(x) = c e^(−(x−1)^2/8)` (*μ* = 1, *s*² = 4), *x* = 3.

- *c* = 1: ln *p̃* = −(3 − 1)²/8 = −0,5. *c* = 7: ln 7 − 0,5 = 1,945910 − 0,5 = 1,445910. *c* = 0,001: −6,907755 − 0,5 = −7,407755. Üç değer çok farklıdır.
- Skor: −(*x* − *μ*)/*s*² = −(3 − 1)/4 = −0,5. Sonlu fark da üç *c* için −0,500000 verir. Skor *c*'ye bağlı değildir.

#### B. Langevin, 1B standart Gauss, *η* = 0,5, *x*₀ = 3

*a* = 1 − *η*/2 = 0,75. Güncelleme *x* ← 0,75 *x* + √(0,5) *z* (√(0,5) = 0,707107).

- Adım 1: ortalama 0,75·3 = 2,25; varyans 0,75²·0 + 0,5 = 0,5.
- Adım 2: ortalama 0,75·2,25 = 1,6875; varyans 0,5625·0,5 + 0,5 = 0,78125.
- Adım 3: ortalama 0,75·1,6875 = 1,265625; varyans 0,5625·0,78125 + 0,5 = 0,939453.
- Sınır: `v_(∞) = 1/(1 − 0,5/4) = 1/0,875 = 1,142857`. Aynı formül *η* = 0,1 için 1/0,975 = 1,025641, *η* = 0,01 için 1,002506.
- Monte Carlo (400 000 zincir, 80 adım): varyans 1,1443 (kuram 1,1429); *η* = 0,1, 400 adım: 1,0278 (kuram 1,0256). Ortalamalar sıfıra yakın (−0,0008 ve −0,0013). Fark Monte Carlo hatası düzeyindedir.

#### C. Hyvärinen: açık = örtük + sabit

1B, *p* = 𝒩(0, 1), *s*(*x*) = −*ax*, *a* = 0,5.

- Açık: ∇ln *p* = −*x*. 1/2𝔼(*s* + *x*)2 = 1/2(1 − *a*)2𝔼*x*2 = 1/2·0,25 = 0,125 (kod: 0,124954).
- Örtük: tr ∇*s* = −*a* = −0,5; 1/2𝔼*s*2 = 1/2*a*2 = 0,125. Toplam −0,375 (kod: −0,375046).
- Fark: *C**p* = 1/2𝔼(∇ln *p*)2 = 1/2·1 = 0,5; 0,125 − (−0,375) = 0,5. (Kod: 0,499815.)

2B, *p* = 𝒩(0, *I*), *s*(*x*) = −*Ax*, *A* = `[[2, 1], [0, 3]]`.

- tr ∇*s* = −tr *A* = −5. 𝔼‖*s*‖2 = ‖*A*‖*F*2 = 4 + 1 + 0 + 9 = 14 (kod: 13,9916).
- Örtük: −5 + 14/2 = 2 (kod: 1,9958).
- Açık: `1/2‖A − I‖_F^2 = (1/2)(1 + 1 + 0 + 4) = 3` (kod: 2,9978). Fark 3 − 2 = 1 = 1/2𝔼‖∇ln *p*‖2 = 1/2·2 (kod: 1,0020).

#### D. Dilimli: Hutchinson izi

Aynı *A*. *v* = (1, −1): *v*ᵀ*Av* = 2·1 + 1·(1)(−1) + 0 + 3·1 = 4. *v* = (1, 1): 2 + 1 + 0 + 3 = 6. Rademacher *v*'nin dört işareti (1, 1), (−1, −1), (1, −1), (−1, 1): 6, 6, 4, 4; ortalama 20/4 = 5 = tr *A*. Her *v* tek başına iki yanlış değer (4 ya da 6) verir; ortalaması doğrudur. Gerçek ağda: *D* = 784 için tam iz 784 geri geçiştir, dilimli tahmin 1 JVP'dir; 50 *v* ortalamasıyla tam izden mutlak sapma 0,0501'dir; bu ağda izlerin kendisi 0,009 mertebesindedir. Yani *D* = 784'te *K* = 50 yetmez: tek *v* tahmini çok gürültülüdür ve *K* artırılmalıdır (*D* = 2'de *K* = 200 ile sapma 0,0006).

#### E. DSM: koşullu ortalama ve sabit

1B, *p* = 𝒩(0, 1), *σ* = 0,5. Bozulmuş dağılım *q* = 𝒩(0,  1 + σ2) = 𝒩(0;  1,25). Hedef skor: ∇ln *q*(*x̃*) = −*x̃*/1,25 = −0,8*x̃*.

- *x̃* = 1 noktasında: *x*|*x̃* ∼ 𝒩(*x̃*/(1 + σ2),  σ2/(1 + σ2)) = 𝒩(0,8; 0,2).
- DSM hedefi −(*x̃* − *x*)/*σ*² ortalaması: −(1 − 0,8)/0,25 = −0,8. ∇ln *q*(1) = −0,8. Eşit. Monte Carlo (`|x̃ − 1| < 0,01`, *n* = 14 393): −0,8090.
- Sabit: 1/2*σ*² − 1/(2(1 + *σ*²)) = 2 − 0,4 = 1,6.
- *s* = −*ax̃* için: DSM = (1/2)[*a*² + (1/*σ* − *aσ*)²], açık = (1/2)(*a* − 0,8)²·1,25. *a* = 0: DSM = 1/2·4 = 2,0, açık = 1/2·0,64·1,25 = 0,4; fark 1,6. *a* = 0,8: DSM = (1/2)[0,64 + 2,56] = 1,6, açık 0; fark 1,6. Kod: dört *a* değerinde fark 1,6025-1,6031 (Monte Carlo).

#### F. Tweedie: Rademacher verisi

*x*₀ ∈ {−1, +1} olasılık 1/2 ve 1/2. *ᾱ*ₜ = 0,64: √(*ᾱ*ₜ) = 0,8, 1 − *ᾱ*ₜ = 0,36. *q*(*x**t*) = 1/2𝒩(−0,8;  0,36) + 1/2𝒩(0,8;  0,36). *x*ₜ = 0,5 gözlendi.

- Ham ağırlıklar exp(−(*x*ₜ − *m*ₖ)²/(2·0,36)): *m* = −0,8: *e*−(1,3)2/0,72 = *e*−2,347222 = 0,095634. *m* = +0,8: *e*−(0,3)2/0,72 = *e*−0,125 = 0,882497. Toplam 0,978131.
- Sonsal: *P*(*x*₀ = −1|*x*ₜ) = 0,097773, *P*(*x*₀ = +1|*x*ₜ) = 0,902227. 𝔼[*x*0|*x**t*] = 0,902227 − 0,097773 = 0,804455. Kapalı biçim: tanh(√(*ᾱ*ₜ) *x*ₜ/(1 − *ᾱ*ₜ)) = tanh(1,111111) = 0,804455.
- Skor: Σₖ *w*ₖ(−(*x*ₜ − *m*ₖ)/0,36) = 0,097773·(−3,611111) + 0,902227·0,833333 = −0,353069 + 0,751856 = 0,398787 (yuvarlama; kod 0,398788); burada −(0,5 + 0,8)/0,36 = −3,611111 ve −(0,5 − 0,8)/0,36 = 0,833333. Sonlu fark (*d*/*dx*) ln *q*: 0,398788.
- Tweedie: (0,5 + 0,36·0,398788)/0,8 = (0,5 + 0,143564)/0,8 = 0,804455. Eşleşir.
- Gürültü: 𝔼[ε|*x**t*] = (*x**t* − 0,8·0,804455)/0,6 = (0,5 − 0,643564)/0,6 = −0,239273. −𝔼[ε|*x**t*]/0,6 = 0,398788 = ∇ln *q*. Monte Carlo (*n* = 12 793): 𝔼[*x*0|*x**t*] = 0,8047, 𝔼[ε|*x**t*] = −0,2397.
- Ek: *N*(0, 1) verisi, *x*ₜ = 1: *q* = 𝒩(0, 1), skor −1, (1 + 0,36·(−1))/0,8 = 0,8 = √(*ᾱ*ₜ) *x*ₜ.

#### G. 2B karışım: skor ve tavlama sayıları

*p* = 0,2 𝒩((−5, −5), *I*) + 0,8 𝒩((5, 5), *I*). Orijinde iki moda uzaklık aynıdır (‖*x* − *μ*ₖ‖² = 50); sorumluluklar ağırlıkla orantılıdır: *r* = (0,2; 0,8).

- Skor = −[0,2 (5, 5) + 0,8 (−5, −5)] = −[(1, 1) + (−4, −4)] = (3, 3) (kod: (3, 3)). Ok, ağır moda bakar. Modların merkezinde skor (0, 0)'dır.
- *σ* dizisi (*σ*₁₀/*σ*₁ oranından): `σ_i = 10·(0,1/10)^((i−1)/9)`; ardışık oran `100^(1/9) = 1,6681`. Değerler: 10; 5,9948; 3,5938; 2,1544; 1,2915; 0,7743; 0,4642; 0,2783; 0,1668; 0,1.
- Adımlar *α*ᵢ = 0,005·*σ*ᵢ²/0,01 = 0,5 *σ*ᵢ²: *α*₁ = 0,5·100 = 50; *α*₁₀ = 0,5·0,01 = 0,005. Kodun yazdırdığı: 50; 17,9691; 6,4577; 2,3208; 0,8341; 0,2997; 0,1077; 0,0387; 0,0139; 0,005.
- Kararlılık: *σ*₁'de skor büyüklüğü ≈ 1/(1 + *σ*₁²) = 1/101; *α*₁/(1 + *σ*₁²) = 50/101 ≈ 0,5 (1B örnekteki *η* = 0,5 gibi, kararlı). *σ*₁₀'da 0,005/1,01 ≈ 0,005.
- `q_σ` mod payı: *c* = 10/√(2·101) = 0,7036; Φ(0,7036) = 0,7592; pay 0,8·0,7592 + 0,2·(1 − 0,7592) = 0,6555 (kod: 0,6555).

### Kod

Dosya: `asama-6/kod/0010_skor_langevin.py`. Dokuz bölüm: (1) skor ve *Z*, (2) 1B Langevin, (3) Hyvärinen, (4) dilimli iz ve maliyet, (5) DSM, (6) Tweedie, (7) 2B karışımda Langevin ve tavlanmış Langevin (analitik skorla), (8) DSM ile çok düzeyli skor ağı eğitimi ve öğrenilen/analitik skor karşılaştırması, (9) öğrenilen skorla tavlanmış Langevin ve şekiller. Betik yalnız CPU kullanır (küçük MLP, 2B veri; GPU gerekmedi). Tohum 0 (NumPy, PyTorch); referans tam örnekleme için ayrı tohum 123. Çalışma süresi toplam yaklaşık 3,7 dakikadır; eğitim 20 000 adım, batch 1024, *L* = 10 düzey. Ders 6.2'nin takvim ve U-Net kodu bu dersin 2B problemine gerekmez, çünkü veri 2B'dir; DDPM ile bağlantı (bölüm 7 matematik) cebirseldir.

#### Başlangıç ve bölüm 1: skor ve normalleştirme sabiti

```
"""Ders 0010 — Skor eşleme ve Langevin dinamiği.

Bölümler:
  1. Skor ve normalleştirme sabiti: ln p'nin gradyanı Z'den bağımsızdır.
  2. Langevin dinamiği: 1B Gauss'ta ayrık adımın durağan varyansı ve Monte Carlo.
  3. Hyvärinen skor eşlemesi: açık hedef = örtük hedef + sabit (1B ve 2B doğrusal skor).
  4. Dilimli skor eşlemesi: Hutchinson izi; Jacobian izinin maliyeti (d geri geçiş / 1 ileri geçiş).
  5. Gürültü giderici skor eşleme: DSM - ESM farkı sabit; en iyi s* = grad ln q.
  6. Tweedie formülü ve gürültü-skor eşitliği (Rademacher verisinde elle, karışımda kodla).
  7. 2B Gauss karışımı (1/5 ve 4/5): Langevin ve tavlanmış Langevin, analitik skorla.
  8. Çok gürültü düzeyli skor ağı (NCSN) DSM ile eğitimi; öğrenilen skor / analitik skor.
  9. Tavlanmış Langevin ile örnekleme (öğrenilen skorla) ve şekiller.
Yalnız CPU kullanır (GPU gerekmez); tohum sabittir. Çalıştırma:
  asama-5/.venv-gpu/Scripts/python.exe -X utf8 asama-6/kod/0010_skor_langevin.py > asama-6/kod/cikti/0010_cikti.txt
"""
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm, wasserstein_distance

CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
TOHUM = 0
rng = np.random.default_rng(TOHUM)
torch.manual_seed(TOHUM)
torch.set_num_threads(4)
np.set_printoptions(precision=6, suppress=True)


def baslik(s):
    print("\n" + "=" * 70 + "\n" + s + "\n" + "=" * 70)


# ====================================================================== 1. skor ve Z
baslik("1. Skor ve normalleştirme sabiti")
mu, s2 = 1.0, 4.0                      # p(x) ~ exp(-(x-1)^2 / 8)


def ln_p_normsuz(x, c=1.0):
    """c * exp(-(x-mu)^2/(2 s2)) : normalleştirilmemiş yoğunluğun logaritması."""
    return math.log(c) - (x - mu) ** 2 / (2 * s2)


x0, h = 3.0, 1e-5
for c in (1.0, 7.0, 1e-3):
    sayisal = (ln_p_normsuz(x0 + h, c) - ln_p_normsuz(x0 - h, c)) / (2 * h)
    print(f"c = {c:>6}: ln p~ = {ln_p_normsuz(x0, c): .6f}   skor (sayısal) = {sayisal: .6f}")
print(f"analitik skor -(x - mu)/s2 = {-(x0 - mu) / s2: .6f}")
```

#### Bölüm 2-3: 1B Langevin ve Hyvärinen özdeşliği

```
# ====================================================================== 2. Langevin 1B
baslik("2. Langevin: 1B standart Gauss, x <- (1 - eta/2) x + sqrt(eta) z")
for eta in (0.5, 0.1, 0.01):
    a = 1 - eta / 2
    v_dur = eta / (1 - a * a)
    print(f"eta = {eta:<5}: a = {a:.4f}  durağan varyans = eta/(1-a^2) = 1/(1-eta/4) = {v_dur:.6f}")
eta = 0.5
a = 1 - eta / 2
print("elle iz (eta = 0.5, x0 = 3 sabit):")
m, v = 3.0, 0.0
for n in range(1, 4):
    m, v = a * m, a * a * v + eta
    print(f"  adım {n}: ortalama = {m:.6f}  varyans = {v:.6f}")
N = 400000
for eta in (0.5, 0.1):
    x = np.full(N, 3.0)
    for _ in range(int(40 / eta)):
        x = (1 - eta / 2) * x + math.sqrt(eta) * rng.standard_normal(N)
    print(f"Monte Carlo (eta = {eta}, {int(40 / eta)} adım, N = {N}): ortalama = {x.mean(): .4f}, "
          f"varyans = {x.var():.4f}  (kuram {1 / (1 - eta / 4):.4f})")

# ====================================================================== 3. Hyvärinen
baslik("3. Hyvärinen: açık hedef = örtük hedef + sabit")
# 1B: p = N(0,1), s(x) = -a x
a_ = 0.5
x = rng.standard_normal(2_000_000)
s = -a_ * x
ds = -a_ * np.ones_like(x)
esm = 0.5 * np.mean((s - (-x)) ** 2)
ort = np.mean(ds + 0.5 * s ** 2)
sabit = 0.5 * np.mean(x ** 2)
print(f"1B, a = {a_}: ESM (açık) = {esm:.6f}  örtük = {ort:.6f}  sabit 0.5 E[(grad ln p)^2] = {sabit:.6f}")
print(f"  kuram: ESM = (1-a)^2/2 = {(1 - a_) ** 2 / 2:.6f}; örtük = -a + a^2/2 = {-a_ + a_ ** 2 / 2:.6f}")
# 2B: s(x) = -A x, p = N(0, I)
A = np.array([[2.0, 1.0], [0.0, 3.0]])
x = rng.standard_normal((2_000_000, 2))
s = -x @ A.T
iz = -np.trace(A)
ort = iz + 0.5 * np.mean(np.sum(s ** 2, axis=1))
esm = 0.5 * np.mean(np.sum((s + x) ** 2, axis=1))
print(f"2B, A = [[2,1],[0,3]]: tr(grad s) = {iz:.1f}; E||s||^2 = {np.mean(np.sum(s ** 2, axis=1)):.4f} (kuram ||A||_F^2 = 14)")
print(f"  örtük = {ort:.4f} (kuram 2)   ESM = {esm:.4f} (kuram 3)   fark = {esm - ort:.4f} (kuram 0.5 E||x||^2 = 1)")
```

#### Bölüm 4-5: dilimli iz ve gürültü giderici skor eşleme

```
# ====================================================================== 4. dilimli
baslik("4. Dilimli skor eşlemesi: Hutchinson izi")
print("v = (1,-1): v^T A v =", float(np.array([1, -1]) @ A @ np.array([1, -1])),
      "; v = (1,1):", float(np.array([1, 1]) @ A @ np.array([1, 1])))
tum = [np.array(v, dtype=float) for v in [(1, 1), (-1, -1), (1, -1), (-1, 1)]]
print("Rademacher v'nin dört işaretinde v^T A v:", [float(v @ A @ v) for v in tum],
      " ortalama =", float(np.mean([v @ A @ v for v in tum])), " tr A =", float(np.trace(A)))


class MLP(nn.Module):
    def __init__(self, d, gizli=256, derinlik=3):
        super().__init__()
        kat, g = [], d
        for _ in range(derinlik):
            kat += [nn.Linear(g, gizli), nn.SiLU()]
            g = gizli
        kat.append(nn.Linear(g, d))
        self.net = nn.Sequential(*kat)

    def forward(self, x):
        return self.net(x)


def tam_iz(f, x):
    """tr(grad s) tam: d geri geçiş. x: (B, d)."""
    x = x.clone().requires_grad_(True)
    y = f(x)
    iz = torch.zeros(x.shape[0])
    for i in range(x.shape[1]):
        g, = torch.autograd.grad(y[:, i].sum(), x, retain_graph=True)
        iz = iz + g[:, i]
    return iz


def dilimli_iz(f, x, v):
    """v^T (grad s) v: tek ileri kip geçişi (JVP). Rademacher v."""
    _, jv = torch.func.jvp(f, (x,), (v,))
    return (v * jv).sum(dim=1)


print("Jacobian izi: tam (d geri geçiş) ve dilimli (1 JVP); B = 64, 3 gizli katman (256)")
for d in (2, 16, 64, 256, 784):
    torch.manual_seed(1)
    f = MLP(d)
    xb = torch.randn(64, d)
    t0 = time.perf_counter()
    iz_tam = tam_iz(f, xb)
    t_tam = (time.perf_counter() - t0) * 1000
    K = 200 if d <= 64 else 50
    t0 = time.perf_counter()
    topl = torch.zeros(64)
    for _ in range(K):
        v = torch.randint(0, 2, (64, d)).float() * 2 - 1
        topl += dilimli_iz(f, xb, v)
    t_dil = (time.perf_counter() - t0) * 1000 / K
    ort_iz = topl / K
    hata = (ort_iz - iz_tam).abs().mean().item()
    print(f"  d = {d:>3}: geri geçiş sayısı {d:>3} / 1;  tam {t_tam:8.1f} ms, dilimli (tek v) {t_dil:7.2f} ms;"
          f"  |K={K} ortalama - tam| = {hata:.4f}  (|iz| ort. {iz_tam.abs().mean().item():.3f})")

# ====================================================================== 5. DSM
baslik("5. Gürültü giderici skor eşleme (DSM) ve açık skor eşleme farkı")
sg = 0.5
xt_ = 1.0
post_m = xt_ / (1 + sg ** 2)
post_v = sg ** 2 / (1 + sg ** 2)
print(f"x~ = {xt_}, sigma = {sg}: x|x~ ~ N({post_m:.4f}, {post_v:.4f});  "
      f"E[-(x~-x)/sigma^2 | x~] = {-(xt_ - post_m) / sg ** 2:.4f};  grad ln q = {-xt_ / (1 + sg ** 2):.4f}")
x = rng.standard_normal(3_000_000)
z = rng.standard_normal(3_000_000)
xt = x + sg * z
# koşullu ortalamayı x~ aralığında bin içi ortalamayla doğrula
dar = np.abs(xt - xt_) < 0.01
print(f"  Monte Carlo: x~ ≈ 1 (|x~-1|<0.01) bin içi E[-(x~-x)/sigma^2] = {np.mean(-(xt[dar] - x[dar]) / sg ** 2):.4f}  (n = {dar.sum()})")
const = 0.5 / sg ** 2 - 0.5 / (1 + sg ** 2)
print(f"sabit C = 1/(2 sigma^2) - 1/(2(1+sigma^2)) = {const:.4f}")
print("  a      DSM        ESM(q)     DSM - ESM   (s = -a x~)")
for a_ in (0.0, 0.4, 0.8, 1.2):
    s = -a_ * xt
    dsm = 0.5 * np.mean((s + (xt - x) / sg ** 2) ** 2)
    esm = 0.5 * np.mean((s + xt / (1 + sg ** 2)) ** 2)
    print(f"  {a_:<4} {dsm:10.4f} {esm:10.4f} {dsm - esm:10.4f}")
print("  kuram: DSM(a) = (a^2 + (1/sigma - a sigma)^2)/2; ESM(a) = (a - 0.8)^2 * 1.25/2")
```

#### Bölüm 6: Tweedie formülü

```
# ====================================================================== 6. Tweedie
baslik("6. Tweedie formülü ve gürültü-skor eşitliği")
ab = 0.64
sab, s1ab = math.sqrt(ab), math.sqrt(1 - ab)
print(f"abar = {ab}: sqrt(abar) = {sab}, sqrt(1-abar) = {s1ab}")
print("Rademacher verisi x0 = ±1 (olasılık 1/2), x_t = 0.5:")
xt_ = 0.5
mk = np.array([-sab, sab])
lw = -(xt_ - mk) ** 2 / (2 * (1 - ab))
w = np.exp(lw)
print(f"  ham ağırlıklar exp(-(x_t-m_k)^2/(2(1-abar))) = {w}  toplam = {w.sum():.6f}")
w = w / w.sum()
print(f"  sonsal ağırlıklar P(x0=-1|x_t), P(x0=+1|x_t) = {w}")
ex0 = w[1] - w[0]
print(f"  E[x0|x_t] = {ex0:.6f}   tanh(sqrt(abar) x_t/(1-abar)) = {math.tanh(sab * xt_ / (1 - ab)):.6f}")
skor = float(np.sum(w * (-(xt_ - mk) / (1 - ab))))
print(f"  skor grad ln q(x_t) = sum_k w_k (-(x_t-m_k)/(1-abar)) = {skor:.6f}")
print(f"  Tweedie (x_t + (1-abar) skor)/sqrt(abar) = {(xt_ + (1 - ab) * skor) / sab:.6f}")
e_eps = (xt_ - sab * ex0) / s1ab
print(f"  E[eps|x_t] = (x_t - sqrt(abar) E[x0|x_t])/sqrt(1-abar) = {e_eps:.6f};  -E[eps|x_t]/sqrt(1-abar) = {-e_eps / s1ab:.6f}")
# sayısal skor: q(x_t) logaritmasının sonlu farkı
def ln_q(x):
    return float(np.log(np.sum(0.5 * np.exp(-(x - mk) ** 2 / (2 * (1 - ab))) / math.sqrt(2 * math.pi * (1 - ab)))))
hh = 1e-5
print(f"  sonlu fark d/dx ln q(x_t) = {(ln_q(xt_ + hh) - ln_q(xt_ - hh)) / (2 * hh):.6f}")
# Monte Carlo
N = 4_000_000
x0s = rng.choice([-1.0, 1.0], N)
ep = rng.standard_normal(N)
xts = sab * x0s + s1ab * ep
dar = np.abs(xts - xt_) < 0.005
print(f"  Monte Carlo (|x_t-0.5|<0.005, n={dar.sum()}): E[x0|x_t] = {x0s[dar].mean():.4f}, E[eps|x_t] = {ep[dar].mean():.4f}")
print("Elle örnek: N(0,1) verisi, x_t = 1: E[x0|x_t] = sqrt(abar) x_t =", sab, "; formül (1 + 0.36*(-1))/0.8 =", (1 - 0.36) / 0.8)
```

#### Bölüm 7: 2B karışım, Langevin ve tavlanmış Langevin (analitik skor)

```
# ====================================================================== 7. 2B karışım
baslik("7. 2B Gauss karışımı: 1/5 N((-5,-5), I) + 4/5 N((5,5), I)")
MERKEZ = np.array([[-5.0, -5.0], [5.0, 5.0]])
AGIRLIK = np.array([0.2, 0.8])


def karisim_ornek(n, r):
    k = r.choice(2, size=n, p=AGIRLIK)
    return MERKEZ[k] + r.standard_normal((n, 2))


def analitik_skor(x, sigma):
    """q_sigma = sum_k w_k N(mu_k, (1+sigma^2) I) için grad ln q_sigma. x: (n,2)."""
    v = 1.0 + sigma ** 2
    d2 = ((x[:, None, :] - MERKEZ[None]) ** 2).sum(-1)               # (n, 2)
    lg = np.log(AGIRLIK)[None] - d2 / (2 * v)
    lg -= lg.max(1, keepdims=True)
    r = np.exp(lg)
    r /= r.sum(1, keepdims=True)
    return -(r[:, :, None] * (x[:, None, :] - MERKEZ[None])).sum(1) / v


def ln_q_2b(x, sigma):
    v = 1.0 + sigma ** 2
    d2 = ((x[:, None, :] - MERKEZ[None]) ** 2).sum(-1)
    lg = np.log(AGIRLIK)[None] - d2 / (2 * v) - np.log(2 * math.pi * v)
    m = lg.max(1)
    return m + np.log(np.exp(lg - m[:, None]).sum(1))


# analitik skoru sonlu farkla doğrula
xs_ = np.array([[0.3, -1.2], [4.0, 6.0], [-2.0, 2.5]])
sf = np.zeros_like(xs_)
for j in range(2):
    e = np.zeros(2); e[j] = 1e-5
    sf[:, j] = (ln_q_2b(xs_ + e, 1.0) - ln_q_2b(xs_ - e, 1.0)) / 2e-5
print("analitik skor - sonlu fark (sigma = 1), en büyük |fark| =", np.abs(analitik_skor(xs_, 1.0) - sf).max())
# karışım ağırlığı skordan görünmez: tepe civarında ve uçta
for p_ in ([-5.0, -5.0], [5.0, 5.0], [0.0, 0.0]):
    print(f"  skor(sigma=0) @ {p_} = {analitik_skor(np.array([p_]), 0.0)[0]}")
print("  Ağırlık değişince (0.2/0.8 -> 0.5/0.5) mod merkezindeki skor aynı kalır; yalnız ortadaki bölgede değişir.")


def langevin_np(skor_fn, x, adim, T, r):
    for _ in range(T):
        x = x + adim / 2 * skor_fn(x) + math.sqrt(adim) * r.standard_normal(x.shape)
    return x


def tavlanmis_np(skor_fn, x, sigmalar, eps, T, r, ara=False):
    kayit = []
    for sg_ in sigmalar:
        al = eps * sg_ ** 2 / sigmalar[-1] ** 2
        for _ in range(T):
            x = x + al / 2 * skor_fn(x, sg_) + math.sqrt(al) * r.standard_normal(x.shape)
        if ara:
            kayit.append(x.copy())
    return (x, kayit) if ara else x


def olcut(x, ref, r):
    """mod payı (x1+x2>0), baskın mod içi std, merkeze en yakın mesafe medyanı, dilimli W1."""
    pay = float(np.mean(x.sum(1) > 0))
    ust = x[x.sum(1) > 0]
    std = float(np.sqrt(((ust - MERKEZ[1]) ** 2).mean())) if len(ust) else float("nan")
    dmin = np.min(np.linalg.norm(x[:, None] - MERKEZ[None], axis=-1), axis=1)
    w1 = 0.0
    for _ in range(64):
        u = r.standard_normal(2); u /= np.linalg.norm(u)
        w1 += wasserstein_distance(x @ u, ref @ u)
    return pay, std, float(np.median(dmin)), w1 / 64


NS = 2000
ref = karisim_ornek(20000, np.random.default_rng(123))
print(f"referans (tam örnekleme): mod payı = {olcut(ref, ref, np.random.default_rng(5))[0]:.4f} (kuram 0.8)")

r1 = np.random.default_rng(10)
bas = r1.uniform(-8, 8, (NS, 2))
SONUC = {}
# (a) Langevin, makale ayarı: eps = 0.1, T = 1000, 1B... (2B) düzgün başlangıç
xL = langevin_np(lambda x: analitik_skor(x, 0.0), bas.copy(), 0.1, 1000, np.random.default_rng(11))
SONUC["Langevin (analitik, T=1000)"] = (xL, olcut(xL, ref, np.random.default_rng(5)))
# (b) Langevin uzun
xL2 = langevin_np(lambda x: analitik_skor(x, 0.0), bas.copy(), 0.1, 10000, np.random.default_rng(12))
SONUC["Langevin (analitik, T=10000)"] = (xL2, olcut(xL2, ref, np.random.default_rng(5)))
# (c) tavlanmış, analitik skor
L, S1, SL = 10, 10.0, 0.1
sigmalar = S1 * (SL / S1) ** (np.arange(L) / (L - 1))
EPS, T = 0.005, 100
print("\nsigma_i (geometrik, L=10):", np.round(sigmalar, 4))
print("alpha_i = eps sigma_i^2/sigma_L^2 (eps = 0.005):", np.round(EPS * sigmalar ** 2 / SL ** 2, 4))
print("oran sigma_i/sigma_{i+1} =", round(float(sigmalar[0] / sigmalar[1]), 4))
xA, ara = tavlanmis_np(analitik_skor, bas.copy(), sigmalar, EPS, T, np.random.default_rng(13), ara=True)
SONUC["Tavlanmış (analitik, 10x100)"] = (xA, olcut(xA, ref, np.random.default_rng(5)))
print("tavlanmış Langevin, analitik skor: düzey başına mod payı (kuram 0.8):")
for i, xi in enumerate(ara):
    c_ = 10.0 / math.sqrt(2 * (1 + sigmalar[i] ** 2))
    kuram_pay = AGIRLIK[1] * norm.cdf(c_) + AGIRLIK[0] * norm.cdf(-c_)
    print(f"   i = {i + 1:>2}  sigma = {sigmalar[i]:7.4f}  pay = {np.mean(xi.sum(1) > 0):.4f}  (q_sigma kuramı {kuram_pay:.4f})")
# (c2) adım sayısı ve düzey sayısı duyarlılığı (analitik skor)
print("duyarlılık (analitik skor, N = 2000): düzey sayısı L, düzey başına adım T -> mod payı")
for L2, T2 in ((10, 100), (10, 400), (20, 100), (20, 400)):
    sg2 = S1 * (SL / S1) ** (np.arange(L2) / (L2 - 1))
    x2 = tavlanmis_np(analitik_skor, bas.copy(), sg2, EPS, T2, np.random.default_rng(20 + L2 + T2))
    print(f"   L = {L2:>2}, T = {T2:>3}: mod payı = {np.mean(x2.sum(1) > 0):.4f}")
# (d) tek düzey, küçük gürültü: sigma_L ile (T=1000)
xK = langevin_np(lambda x: analitik_skor(x, SL), bas.copy(), 0.1, 1000, np.random.default_rng(14))
```

#### Bölüm 8: skor ağı, DSM eğitimi ve değerlendirme

```
SONUC["Langevin, sigma=0.1 skoru"] = (xK, olcut(xK, ref, np.random.default_rng(5)))

# ====================================================================== 8. NCSN eğitimi
baslik("8. Skor ağı: gürültü giderici skor eşleme ile eğitim")


class SkorAgi(nn.Module):
    """s_theta(x, sigma) = f([x/5, ln sigma]) / sigma  (NCSN: çıktı sigma'ya bölünür)."""
    def __init__(self, gizli=256, derinlik=4):
        super().__init__()
        kat, g = [], 3
        for _ in range(derinlik):
            kat += [nn.Linear(g, gizli), nn.SiLU()]
            g = gizli
        kat.append(nn.Linear(g, 2))
        self.net = nn.Sequential(*kat)

    def forward(self, x, sigma):
        """x: (B,2), sigma: (B,) ya da skaler."""
        sigma = sigma.expand(x.shape[0]) if sigma.ndim == 0 else sigma
        girdi = torch.cat([x / 5.0, torch.log(sigma)[:, None]], dim=1)
        return self.net(girdi) / sigma[:, None]


SIG_T = torch.tensor(sigmalar, dtype=torch.float32)
ag = SkorAgi()
print(f"parametre sayısı: {sum(p.numel() for p in ag.parameters())}")
ADIM, B = 20000, 1024
opt = torch.optim.Adam(ag.parameters(), lr=1e-3)
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, ADIM)
gt = torch.Generator().manual_seed(7)
kayip_dizi = np.zeros(ADIM)
t0 = time.perf_counter()
for it in range(ADIM):
    # karışım ağırlığı: P(k=1) = 0.8
    k = (torch.rand(B, generator=gt) < 0.8).long()
    x0 = torch.tensor(MERKEZ, dtype=torch.float32)[k] + torch.randn(B, 2, generator=gt)
    i = torch.randint(0, L, (B,), generator=gt)
    sg_b = SIG_T[i]
    z = torch.randn(B, 2, generator=gt)
    xt = x0 + sg_b[:, None] * z
    s = ag(xt, sg_b)
    # lambda(sigma) = sigma^2:  0.5 || sigma s + z ||^2   (NCSN (5)-(6))
    kayip = 0.5 * ((sg_b[:, None] * s + z) ** 2).sum(1).mean()
    opt.zero_grad(set_to_none=True)
    kayip.backward()
    opt.step()
    sch.step()
    kayip_dizi[it] = kayip.item()
    if (it + 1) % 4000 == 0:
        print(f"  adım {it + 1:>5}  son 500 adımın ortalama kaybı = {kayip_dizi[it - 499:it + 1].mean():.4f}")
sure = time.perf_counter() - t0
print(f"eğitim süresi: {sure:.1f} sn ({sure / ADIM * 1000:.2f} ms/adım)")
ag.eval()

# --- değerlendirme: öğrenilen skor / analitik skor
print("\nÖğrenilen skor ve analitik skor (sigma_i başına, taze örneklerle):")
print("  i   sigma   DSM(theta)  ESM(theta)  DSM-ESM  sabit    ESM(rastgele)  DSM-ESM(rastgele)  NMSE yüksek  NMSE düşük")
ag0 = SkorAgi()      # eğitilmemiş, rastgele ağ
tr = np.random.default_rng(99)
grid = tr.uniform(-8, 8, (20000, 2))
GRID_SONUC = []
for i, sg_ in enumerate(sigmalar):
    n = 200000
    x0 = karisim_ornek(n, tr)
    z = tr.standard_normal((n, 2))
    xt = x0 + sg_ * z
    xt_t = torch.tensor(xt, dtype=torch.float32)
    with torch.no_grad():
        s_th = ag(xt_t, torch.tensor(float(sg_))).numpy().astype(np.float64)
        s_0 = ag0(xt_t, torch.tensor(float(sg_))).numpy().astype(np.float64)
    s_dog = analitik_skor(xt, sg_)
    dsm = 0.5 * np.mean(np.sum((s_th + z / sg_) ** 2, axis=1))
    esm = 0.5 * np.mean(np.sum((s_th - s_dog) ** 2, axis=1))
    dsm0 = 0.5 * np.mean(np.sum((s_0 + z / sg_) ** 2, axis=1))
    esm0 = 0.5 * np.mean(np.sum((s_0 - s_dog) ** 2, axis=1))
    sabit_ = 0.5 * 2 / sg_ ** 2 - 0.5 * np.mean(np.sum(s_dog ** 2, axis=1))
    # yüksek / düşük yoğunluk bölgesi: uniform ızgara noktalarında normalleştirilmiş MSE
    lq = ln_q_2b(grid, sg_)
    dusuk = lq < np.log(1e-4 * np.exp(ln_q_2b(MERKEZ[1:2], sg_)[0]))
    yuksek = lq > np.log(0.1 * np.exp(ln_q_2b(MERKEZ[1:2], sg_)[0]))
    with torch.no_grad():
        s_gr = ag(torch.tensor(grid, dtype=torch.float32), torch.tensor(float(sg_))).numpy().astype(np.float64)
    sg_gr = analitik_skor(grid, sg_)

    def nmse(m):
        return float(np.sum((s_gr[m] - sg_gr[m]) ** 2) / np.sum(sg_gr[m] ** 2)) if m.sum() > 20 else float("nan")
    GRID_SONUC.append((nmse(yuksek), nmse(dusuk), int(yuksek.sum()), int(dusuk.sum())))
    print(f"  {i + 1:>2} {sg_:7.4f} {dsm:10.4f} {esm:10.5f} {dsm - esm:8.4f} {sabit_:8.4f} "
          f"{esm0:12.4f} {dsm0 - esm0:12.4f}   {GRID_SONUC[-1][0]:9.4f} {GRID_SONUC[-1][1]:10.4f}")
print("  (DSM - ESM sütunu sabit sütununa eşittir: ağdan bağımsız; rastgele ağda da aynı sabit.)")
print("  NMSE = sum||s_theta - s||^2 / sum||s||^2 ızgara [-8,8]^2; yüksek: q >= 0.1 tepe, düşük: q < 1e-4 tepe.")
```

#### Bölüm 9: öğrenilen skorla örnekleme

```
print("  Izgara noktası sayıları (yüksek, düşük):", [(g[2], g[3]) for g in GRID_SONUC])

# ====================================================================== 9. örnekleme (öğrenilen)
baslik("9. Tavlanmış Langevin (öğrenilen skor) ve tüm yöntemlerin karşılaştırması")


def skor_agi_np(x, sigma):
    with torch.no_grad():
        return ag(torch.tensor(x, dtype=torch.float32), torch.tensor(float(sigma))).numpy().astype(np.float64)


xN, araN = tavlanmis_np(skor_agi_np, bas.copy(), sigmalar, EPS, T, np.random.default_rng(15), ara=True)
SONUC["Tavlanmış (öğrenilen, 10x100)"] = (xN, olcut(xN, ref, np.random.default_rng(5)))
print("tavlanmış Langevin, öğrenilen skor: düzey başına mod payı:")
for i, xi in enumerate(araN):
    print(f"   i = {i + 1:>2}  sigma = {sigmalar[i]:7.4f}  pay = {np.mean(xi.sum(1) > 0):.4f}")
# tek düzeyli Langevin, öğrenilen skorla sigma_L = 0.1
xNK = langevin_np(lambda x: skor_agi_np(x, SL), bas.copy(), 0.1, 1000, np.random.default_rng(16))
SONUC["Langevin (öğrenilen, sigma=0.1, T=1000)"] = (xNK, olcut(xNK, ref, np.random.default_rng(5)))
print(f"\nN = {NS} zincir, düzgün başlangıç [-8,8]^2. Mod payı kuramı 0.8, standart hata ≈ {math.sqrt(0.16 / NS):.4f}")
print(f"{'yöntem':<44}{'mod payı':>9}{'mod içi std':>12}{'medyan dmin':>12}{'dilimli W1':>11}")
print(f"{'tam örnekleme (referans, 20000)':<44}{olcut(ref, ref, np.random.default_rng(5))[0]:9.4f}"
      f"{olcut(ref, ref, np.random.default_rng(5))[1]:12.4f}{olcut(ref, ref, np.random.default_rng(5))[2]:12.4f}{0.0:11.4f}")
for ad, (xx, (pay, std, dm, w1)) in SONUC.items():
```

#### Şekiller

```
    print(f"{ad:<44}{pay:9.4f}{std:12.4f}{dm:12.4f}{w1:11.4f}")

# ====================================================================== şekiller
# Şekil 1: skor alanı, analitik ve öğrenilen
fig, eks = plt.subplots(1, 3, figsize=(15, 4.8))
gx = np.linspace(-9, 9, 19)
GX, GY = np.meshgrid(gx, gx)
P = np.stack([GX.ravel(), GY.ravel()], 1)
for ax, idx in zip(eks, (3, 6, 9)):
    sg_ = sigmalar[idx]
    dog = analitik_skor(P, sg_)
    og = skor_agi_np(P, sg_)
    lim = 12
    xx, yy = np.meshgrid(np.linspace(-lim, lim, 120), np.linspace(-lim, lim, 120))
    q = np.exp(ln_q_2b(np.stack([xx.ravel(), yy.ravel()], 1), sg_)).reshape(xx.shape)
    ax.contourf(xx, yy, q, levels=12, cmap="Oranges", alpha=0.6)
    # okları normalleştir (yön), uzunluk log ölçekli
    for v, ren, ad in ((dog, "tab:blue", "analitik"), (og, "tab:red", "öğrenilen")):
        n = np.linalg.norm(v, axis=1, keepdims=True) + 1e-12
        L_ = np.log1p(n * max(sg_, 0.3))
        ax.quiver(P[:, 0], P[:, 1], (v / n * L_)[:, 0], (v / n * L_)[:, 1], color=ren, angles="xy",
                  scale_units="xy", scale=1.6, width=0.003, alpha=0.8, label=ad)
    ax.set_title(f"sigma_{idx + 1} = {sg_:.3f}")
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
eks[0].legend(loc="upper left")
fig.suptitle("Skor alanı: analitik (mavi) ve öğrenilen (kırmızı); turuncu = q_sigma yoğunluğu; ok yönü gerçek, uzunluk log ölçekli")
fig.tight_layout()
fig.savefig(CIKTI / "0010_skor_alani.png", dpi=110)
plt.close(fig)

# Şekil 2: örnekler
fig, eks = plt.subplots(1, 4, figsize=(17, 4.4))
paneller = [("Tam örnekleme", ref[:NS]),
            ("Langevin (analitik skor, T=1000)", SONUC["Langevin (analitik, T=1000)"][0]),
            ("Tavlanmış Langevin (analitik skor)", SONUC["Tavlanmış (analitik, 10x100)"][0]),
            ("Tavlanmış Langevin (öğrenilen skor)", SONUC["Tavlanmış (öğrenilen, 10x100)"][0])]
for ax, (ad, xx) in zip(eks, paneller):
    ax.scatter(xx[:, 0], xx[:, 1], s=3, alpha=0.5)
    ax.set_xlim(-10, 10); ax.set_ylim(-10, 10); ax.set_aspect("equal")
    ax.set_title(f"{ad}\nmod payı = {np.mean(xx.sum(1) > 0):.3f} (kuram 0.8)", fontsize=9)
fig.tight_layout()
fig.savefig(CIKTI / "0010_ornekler.png", dpi=110)
plt.close(fig)

# Şekil 3: eğitim kaybı ve hata
fig, eks = plt.subplots(1, 2, figsize=(11, 4.2))
yum = np.convolve(kayip_dizi, np.ones(200) / 200, mode="valid")
eks[0].plot(yum)
eks[0].set_xlabel("adım"); eks[0].set_ylabel("DSM kaybı (lambda = sigma^2), 200 adım ortalaması")
eks[0].set_title("Eğitim kaybı: yatay taban sıfır değildir")
sy = [g[0] for g in GRID_SONUC]; sd = [g[1] for g in GRID_SONUC]
eks[1].semilogy(sigmalar, sy, "o-", label="yüksek yoğunluk")
eks[1].semilogy(sigmalar, sd, "s-", label="düşük yoğunluk")
eks[1].set_xscale("log"); eks[1].set_xlabel("sigma"); eks[1].set_ylabel("NMSE (skor hatası)")
eks[1].legend(); eks[1].set_title("Skor hatası: düşük yoğunlukta büyük")
fig.tight_layout()
fig.savefig(CIKTI / "0010_hata_sigma.png", dpi=110)
plt.close(fig)
print("\nşekiller: 0010_skor_alani.png, 0010_ornekler.png, 0010_hata_sigma.png")
```

#### Çıktı

Bu makinede (CPU; PyTorch 2.15) alınan çıktı, olduğu gibi. Süre satırları çalıştırmadan çalıştırmaya değişir; diğer satırlar tohum sabit olduğu için yeniden üretilir (ardışık çalıştırmalarda aynı sayılar çıktı).

```
======================================================================
1. Skor ve normalleştirme sabiti
======================================================================
c =    1.0: ln p~ = -0.500000   skor (sayısal) = -0.500000
c =    7.0: ln p~ =  1.445910   skor (sayısal) = -0.500000
c =  0.001: ln p~ = -7.407755   skor (sayısal) = -0.500000
analitik skor -(x - mu)/s2 = -0.500000

======================================================================
2. Langevin: 1B standart Gauss, x <- (1 - eta/2) x + sqrt(eta) z
======================================================================
eta = 0.5  : a = 0.7500  durağan varyans = eta/(1-a^2) = 1/(1-eta/4) = 1.142857
eta = 0.1  : a = 0.9500  durağan varyans = eta/(1-a^2) = 1/(1-eta/4) = 1.025641
eta = 0.01 : a = 0.9950  durağan varyans = eta/(1-a^2) = 1/(1-eta/4) = 1.002506
elle iz (eta = 0.5, x0 = 3 sabit):
  adım 1: ortalama = 2.250000  varyans = 0.500000
  adım 2: ortalama = 1.687500  varyans = 0.781250
  adım 3: ortalama = 1.265625  varyans = 0.939453
Monte Carlo (eta = 0.5, 80 adım, N = 400000): ortalama = -0.0008, varyans = 1.1443  (kuram 1.1429)
Monte Carlo (eta = 0.1, 400 adım, N = 400000): ortalama = -0.0013, varyans = 1.0278  (kuram 1.0256)

======================================================================
3. Hyvärinen: açık hedef = örtük hedef + sabit
======================================================================
1B, a = 0.5: ESM (açık) = 0.124954  örtük = -0.375046  sabit 0.5 E[(grad ln p)^2] = 0.499815
  kuram: ESM = (1-a)^2/2 = 0.125000; örtük = -a + a^2/2 = -0.375000
2B, A = [[2,1],[0,3]]: tr(grad s) = -5.0; E||s||^2 = 13.9916 (kuram ||A||_F^2 = 14)
  örtük = 1.9958 (kuram 2)   ESM = 2.9978 (kuram 3)   fark = 1.0020 (kuram 0.5 E||x||^2 = 1)

======================================================================
4. Dilimli skor eşlemesi: Hutchinson izi
======================================================================
v = (1,-1): v^T A v = 4.0 ; v = (1,1): 6.0
Rademacher v'nin dört işaretinde v^T A v: [6.0, 6.0, 4.0, 4.0]  ortalama = 5.0  tr A = 5.0
Jacobian izi: tam (d geri geçiş) ve dilimli (1 JVP); B = 64, 3 gizli katman (256)
  d =   2: geri geçiş sayısı   2 / 1;  tam     31.7 ms, dilimli (tek v)    9.70 ms;  |K=200 ortalama - tam| = 0.0006  (|iz| ort. 0.019)
  d =  16: geri geçiş sayısı  16 / 1;  tam      3.4 ms, dilimli (tek v)    1.68 ms;  |K=200 ortalama - tam| = 0.0028  (|iz| ort. 0.007)
  d =  64: geri geçiş sayısı  64 / 1;  tam     17.1 ms, dilimli (tek v)    1.58 ms;  |K=200 ortalama - tam| = 0.0071  (|iz| ort. 0.012)
  d = 256: geri geçiş sayısı 256 / 1;  tam     80.8 ms, dilimli (tek v)    1.65 ms;  |K=50 ortalama - tam| = 0.0327  (|iz| ort. 0.011)
  d = 784: geri geçiş sayısı 784 / 1;  tam    366.8 ms, dilimli (tek v)    4.08 ms;  |K=50 ortalama - tam| = 0.0501  (|iz| ort. 0.009)

======================================================================
5. Gürültü giderici skor eşleme (DSM) ve açık skor eşleme farkı
======================================================================
x~ = 1.0, sigma = 0.5: x|x~ ~ N(0.8000, 0.2000);  E[-(x~-x)/sigma^2 | x~] = -0.8000;  grad ln q = -0.8000
  Monte Carlo: x~ ≈ 1 (|x~-1|<0.01) bin içi E[-(x~-x)/sigma^2] = -0.8090  (n = 14393)
sabit C = 1/(2 sigma^2) - 1/(2(1+sigma^2)) = 1.6000
  a      DSM        ESM(q)     DSM - ESM   (s = -a x~)
  0.0      2.0030     0.4005     1.6025
  0.4      1.7028     0.1001     1.6027
  0.8      1.6029     0.0000     1.6029
  1.2      1.7032     0.1001     1.6031
  kuram: DSM(a) = (a^2 + (1/sigma - a sigma)^2)/2; ESM(a) = (a - 0.8)^2 * 1.25/2

======================================================================
6. Tweedie formülü ve gürültü-skor eşitliği
======================================================================
abar = 0.64: sqrt(abar) = 0.8, sqrt(1-abar) = 0.6
Rademacher verisi x0 = ±1 (olasılık 1/2), x_t = 0.5:
  ham ağırlıklar exp(-(x_t-m_k)^2/(2(1-abar))) = [0.095634 0.882497]  toplam = 0.978131
  sonsal ağırlıklar P(x0=-1|x_t), P(x0=+1|x_t) = [0.097773 0.902227]
  E[x0|x_t] = 0.804455   tanh(sqrt(abar) x_t/(1-abar)) = 0.804455
  skor grad ln q(x_t) = sum_k w_k (-(x_t-m_k)/(1-abar)) = 0.398788
  Tweedie (x_t + (1-abar) skor)/sqrt(abar) = 0.804455
  E[eps|x_t] = (x_t - sqrt(abar) E[x0|x_t])/sqrt(1-abar) = -0.239273;  -E[eps|x_t]/sqrt(1-abar) = 0.398788
  sonlu fark d/dx ln q(x_t) = 0.398788
  Monte Carlo (|x_t-0.5|<0.005, n=12793): E[x0|x_t] = 0.8047, E[eps|x_t] = -0.2397
Elle örnek: N(0,1) verisi, x_t = 1: E[x0|x_t] = sqrt(abar) x_t = 0.8 ; formül (1 + 0.36*(-1))/0.8 = 0.7999999999999999

======================================================================
7. 2B Gauss karışımı: 1/5 N((-5,-5), I) + 4/5 N((5,5), I)
======================================================================
analitik skor - sonlu fark (sigma = 1), en büyük |fark| = 1.567777019317873e-10
  skor(sigma=0) @ [-5.0, -5.0] = [0. 0.]
  skor(sigma=0) @ [5.0, 5.0] = [-0. -0.]
  skor(sigma=0) @ [0.0, 0.0] = [3. 3.]
  Ağırlık değişince (0.2/0.8 -> 0.5/0.5) mod merkezindeki skor aynı kalır; yalnız ortadaki bölgede değişir.
referans (tam örnekleme): mod payı = 0.7993 (kuram 0.8)

sigma_i (geometrik, L=10): [10.      5.9948  3.5938  2.1544  1.2915  0.7743  0.4642  0.2783  0.1668
  0.1   ]
alpha_i = eps sigma_i^2/sigma_L^2 (eps = 0.005): [50.     17.9691  6.4577  2.3208  0.8341  0.2997  0.1077  0.0387  0.0139
  0.005 ]
oran sigma_i/sigma_{i+1} = 1.6681
tavlanmış Langevin, analitik skor: düzey başına mod payı (kuram 0.8):
   i =  1  sigma = 10.0000  pay = 0.6380  (q_sigma kuramı 0.6555)
   i =  2  sigma =  5.9948  pay = 0.7275  (q_sigma kuramı 0.7266)
   i =  3  sigma =  3.5938  pay = 0.7625  (q_sigma kuramı 0.7826)
   i =  4  sigma =  2.1544  pay = 0.7755  (q_sigma kuramı 0.7991)
   i =  5  sigma =  1.2915  pay = 0.7760  (q_sigma kuramı 0.8000)
   i =  6  sigma =  0.7743  pay = 0.7760  (q_sigma kuramı 0.8000)
   i =  7  sigma =  0.4642  pay = 0.7760  (q_sigma kuramı 0.8000)
   i =  8  sigma =  0.2783  pay = 0.7760  (q_sigma kuramı 0.8000)
   i =  9  sigma =  0.1668  pay = 0.7760  (q_sigma kuramı 0.8000)
   i = 10  sigma =  0.1000  pay = 0.7760  (q_sigma kuramı 0.8000)
duyarlılık (analitik skor, N = 2000): düzey sayısı L, düzey başına adım T -> mod payı
   L = 10, T = 100: mod payı = 0.7900
   L = 10, T = 400: mod payı = 0.7855
   L = 20, T = 100: mod payı = 0.7880
   L = 20, T = 400: mod payı = 0.7925

======================================================================
8. Skor ağı: gürültü giderici skor eşleme ile eğitim
======================================================================
parametre sayısı: 198914
  adım  4000  son 500 adımın ortalama kaybı = 0.5429
  adım  8000  son 500 adımın ortalama kaybı = 0.5414
  adım 12000  son 500 adımın ortalama kaybı = 0.5421
  adım 16000  son 500 adımın ortalama kaybı = 0.5423
  adım 20000  son 500 adımın ortalama kaybı = 0.5404
eğitim süresi: 182.3 sn (9.11 ms/adım)

Öğrenilen skor ve analitik skor (sigma_i başına, taze örneklerle):
  i   sigma   DSM(theta)  ESM(theta)  DSM-ESM  sabit    ESM(rastgele)  DSM-ESM(rastgele)  NMSE yüksek  NMSE düşük
   1 10.0000     0.0012    0.00000   0.0012   0.0012       0.0088       0.0012      0.0001        nan
   2  5.9948     0.0055    0.00000   0.0055   0.0056       0.0223       0.0055      0.0001        nan
   3  3.5938     0.0144    0.00001   0.0144   0.0141       0.0634       0.0142      0.0002        nan
   4  2.1544     0.0410    0.00003   0.0410   0.0411       0.1744       0.0408      0.0001     0.0112
   5  1.2915     0.2257    0.00008   0.2256   0.2260       0.3735       0.2243      0.0000     0.0564
   6  0.7743     1.0404    0.00006   1.0403   1.0429       0.6253       1.0389      0.0001     0.0921
   7  0.4642     3.8194    0.00011   3.8193   3.8180       0.8237       3.8114      0.0001     0.1034
   8  0.2783    11.9369    0.00038  11.9366  11.9901       0.9260      11.9391      0.0004     0.1364
   9  0.1668    34.9033    0.00109  34.9022  34.9657       0.9745      34.9376      0.0011     0.2120
  10  0.1000    99.3043    0.00254  99.3017  99.0103       0.9973      99.3066      0.0022     0.2821
  (DSM - ESM sütunu sabit sütununa eşittir: ağdan bağımsız; rastgele ağda da aynı sabit.)
  NMSE = sum||s_theta - s||^2 / sum||s||^2 ızgara [-8,8]^2; yüksek: q >= 0.1 tepe, düşük: q < 1e-4 tepe.
  Izgara noktası sayıları (yüksek, düşük): [(20000, 0), (20000, 0), (13980, 0), (6942, 1606), (4022, 6903), (2525, 10748), (1935, 12168), (1709, 12703), (1630, 12918), (1597, 13010)]

======================================================================
9. Tavlanmış Langevin (öğrenilen skor) ve tüm yöntemlerin karşılaştırması
======================================================================
tavlanmış Langevin, öğrenilen skor: düzey başına mod payı:
   i =  1  sigma = 10.0000  pay = 0.6560
   i =  2  sigma =  5.9948  pay = 0.7090
   i =  3  sigma =  3.5938  pay = 0.7810
   i =  4  sigma =  2.1544  pay = 0.7810
   i =  5  sigma =  1.2915  pay = 0.7805
   i =  6  sigma =  0.7743  pay = 0.7805
   i =  7  sigma =  0.4642  pay = 0.7805
   i =  8  sigma =  0.2783  pay = 0.7805
   i =  9  sigma =  0.1668  pay = 0.7805
   i = 10  sigma =  0.1000  pay = 0.7805

N = 2000 zincir, düzgün başlangıç [-8,8]^2. Mod payı kuramı 0.8, standart hata ≈ 0.0089
yöntem                                       mod payı mod içi std medyan dmin dilimli W1
tam örnekleme (referans, 20000)                0.7993      0.9981      1.1769     0.0000
Langevin (analitik, T=1000)                    0.5120      0.9963      1.2071     2.6208
Langevin (analitik, T=10000)                   0.5080      1.0128      1.1752     2.6805
Tavlanmış (analitik, 10x100)                   0.7760      1.0065      1.1871     0.2457
Langevin, sigma=0.1 skoru                      0.5075      0.9920      1.1842     2.6852
Tavlanmış (öğrenilen, 10x100)                  0.7805      1.0346      1.1835     0.1804
Langevin (öğrenilen, sigma=0.1, T=1000)        0.5080      1.0151      1.1705     2.6710

şekiller: 0010_skor_alani.png, 0010_ornekler.png, 0010_hata_sigma.png
```

![Üç gürültü düzeyinde analitik ve öğrenilen skor okları, q_sigma yoğunluğu üzerinde](gorsel/k1-sek-04.png)

*Şekil 4. Analitik (mavi) ve öğrenilen (kırmızı) skor, *σ*₄ = 2,15, *σ*₇ = 0,46, *σ*₁₀ = 0,1. Yüksek yoğunluklu bölgede (turuncu) oklar üst üste biner. *σ*₁₀'da ortadaki sınırda (modlar arası) kırmızı oklar mavi oklardan ayrılır: ağ keskin sınırı yumuşatır. Oklar yön için normalleştirilmiş, uzunluk log ölçeklidir.*

![Tam örnekleme, Langevin, tavlanmış Langevin (analitik) ve tavlanmış Langevin (öğrenilen) örnekleri](gorsel/k1-sek-05.png)

*Şekil 5. 2000 örnek. Soldan sağa: tam örnekleme; Langevin (analitik skor, 1000 adım); tavlanmış Langevin (analitik skor); tavlanmış Langevin (öğrenilen skor). Düz Langevin iki modu yaklaşık eşit doldurur (mod payı 0,512); tavlanmış Langevin 0,776 ve 0,780 verir (kuram 0,8; standart hata 0,009).*

![Solda DSM eğitim kaybı, sağda sigma'ya göre skor hatası, yüksek ve düşük yoğunluk](gorsel/k1-sek-06.png)

*Şekil 6. Sol: DSM kaybı (*λ* = *σ*²) 4000. adımdan sonra 0,54'te yataydır; kayıp sıfıra gitmez, çünkü DSM'nin hedefi gürültülü regresyondur (bölüm "Matematik", adım 6). Sağ: skor hatası düşük yoğunluklu bölgede yüksek yoğunluklu bölgeden çok büyüktür (*σ*₁₀'da 0,2821 ve 0,0022; 128 kat) ve *σ* küçüldükçe açılır; *σ*₁-*σ*₃'te düşük yoğunluklu nokta yoktur (grafikte yalnız ilk eğri).*

#### Çıktıyı oku

- **Bölüm 1-3.** Skor üç *c* için −0,5. Langevin 1B: Monte Carlo varyansı kuramla uyuşur. Hyvärinen: açık ve örtük hedefin farkı *C*ₚ'dir (1B: 0,5000; 2B: 1,0020).
- **Bölüm 4: maliyet.** Tam iz geri geçiş sayısı *D* ile büyür (*D* = 784: 366,8 ms); dilimli tek geçiş 4,08 ms. *K* ortalaması tam ize yakındır; *D* büyüdükçe *K* = 50 ile sapma büyür (0,0501), yani *K* artmalıdır. Süre ve sayılar bu makineye ve ağa özgüdür; *D*'ye oranlı büyüme ve tek geçiş sabitliği genel sonuçtur.
- **Bölüm 5: DSM.** Dört *a* değerinde DSM − ESM ≈ 1,603, kuram 1,6. Bölüm 8 tablosunda eğitilmiş ağ ve rastgele ağ aynı sabiti verir (DSM − ESM ve DSM − ESM(rastgele) sütunları): sabit ağdan bağımsızdır.
- **Bölüm 6: Tweedie.** 𝔼[*x*0|*x**t*] = 0,804455 üç yoldan; ∇ln *q* = 0,398788 üç yoldan.
- **Bölüm 7: Langevin.** Analitik skorla, aynı başlangıç, 1000 ya da 10 000 adım: mod payı 0,512 ve 0,508. Adım sayısını on kat artırmak hiçbir şeyi düzeltmez: sorun yakınsamama değil, skorun ağırlığı bilmemesidir. Tek düzeyli *σ* = 0,1 skoruyla da 0,5075.
- **Tavlama.** Düzey başına mod payı `q_σ` kuramını izler: 0,638 (kuram 0,6555), 0,7275 (0,7266), 0,7625 (0,7826), 0,7755 (0,7991), sonra 0,776 (0,8000). Son değer kuramın yaklaşık 2,7 standart hata altındadır. *L* ve *T* taramasında (analitik skor) payın 0,7855-0,7925 çıkması, farkın tamamen gürültü olmayabileceğini gösterir; küçük bir sistematik sapma olabilir ve bu derste sebebi ayrıştırılmadı.
- **Bölüm 8: eğitim.** 198 914 parametre, 20 000 adım, 182,3 sn. DSM − ESM sütunu sabit sütununa uyar (örneğin *σ*₅: 0,2256 / 0,2260). *σ*₁₀'da DSM değeri 99,3'tür; bu "kötü" değil, sabittir (99,0). Ağırlıklı kayıp *λσ*² ise 0,54 civarındadır.
- **Skor hatası (NMSE).** Yüksek yoğunluk: 0,0000 ile 0,0022 arası; düşük yoğunluk: 0,0112'den 0,2821'e. Hata *σ* küçüldükçe artar ve düşük yoğunlukta yüksek yoğunluktan çok büyüktür (*σ*₁₀: 0,2821 / 0,0022 = 128 kat).
- **Bölüm 9.** Öğrenilen skorla tavlama: mod payı 0,7805, dilimli Wasserstein-1 uzaklığı 0,1804 (analitik skorla 0,2457; fark gürültü düzeyindedir). Düz Langevin: 0,508 ve W1 2,67. Mod içi standart sapma 1,03 (kuram 1,0).

### Sık yapılan hatalar

**Hata 1: Gürültü düzeylerini ağırlıksız toplamak.** Belirti: eğitim yalnız küçük *σ*'yı öğrenir; büyük *σ*'da skor kabadır ve tavlamanın ilk düzeyleri çöker. Neden: DSM hedefi −*z*/*σ* olduğu için kayıp 1/*σ*² ile büyür. Bu derste *σ*₁₀ = 0,1'de DSM değeri 99,3, *σ*₁ = 10'da 0,0012'dir: yaklaşık 8×10⁴ kat. Düzeltme: *λ*(*σ*) = *σ*² ve ağ çıktısını *σ*'ya böl (`s_θ = f/σ`); hedef *f* ≈ −*z* birim varyanslı olur (NCSN §4.2).

**Hata 2: Skorun işaretini ters yazmak.** Belirti: Langevin zinciri moda gitmez, uzaklaşıp patlar. Neden: güncelleme +(*η*/2)∇ln *p*'dir; enerji cinsinden −(*η*/2)∇*E*. DSM hedefi de −(*x̃* − *x*)/*σ*²'dir; + koyarsan ağ "gürültüyü büyüt" yönünü öğrenir. Kontrol: tek bir *x̃* için ağın çıktısı *x̃*'ten *x*'e (ya da en yakın moda) bakmalıdır. Şekil 4'teki oklar moda bakar.

**Hata 3: Tek gürültü düzeyiyle Langevin'e güvenmek.** Belirti: örnekler güzel görünür, ama modların oranı yanlıştır. Neden: skor ağırlıktan bağımsızdır (bölüm 8, adım 2). Ölçüm: *π* = 0,8 için mod payı 0,512 (1000 adım) ve 0,508 (10 000 adım); örnek noktaları iki tepeyi güzel doldurur ve görsel bir denetim hatayı yakalamaz. Düzeltme: oranı sayısal olarak ölç (mod payı, dilimli Wasserstein), ya da tavlama kullan.

**Hata 4: Adım büyüklüğünü düzeyler arasında sabit tutmak ya da çok büyük almak.** Belirti: büyük *σ*'da zincir sapıtır; küçük *σ*'da yeterince ilerlemez. Neden: skor ölçeği ≈ 1/(1 + *σ*²)'dir. Sabit *α* ya küçük düzeyde çok büyük (kararsız), ya da büyük düzeyde çok küçük kalır. 1B Gauss'ta *η* küçük bile olsa durağan varyans 1/(1 − *η*/4)'e şişer; *η* ≥ 4 olursa |1 − *η*/2| ≥ 1 ve zincir patlar. Düzeltme: `α_i = η_0 σ_i^2/σ_L^2` (NCSN Algoritma 1) ve *η*₀'ı en küçük düzeyin kararlılığına göre seç. Bu dersin değerleri: *α* 50'den 0,005'e iner; hep *α*/(1 + *σ*²) ≤ 0,5.

**Hata 5: DSM kaybını mutlak ölçü saymak.** Belirti: "kaybım 99, ağ kötü" ya da "kayıp 0,54'te düz, eğitim bitti mi bilmiyorum". Neden: *J*DSM = *J**q*ESM + *D*/(2σ2) − 1/2𝔼‖∇ln *q*σ‖2; sabit sıfır değildir. Çıktıda *σ*₁₀'da DSM 99,3'tür ve sabit 99,0'dır; asıl hata 0,0025'tir. Kaybın yatay olması da, taban sabittir. Düzeltme: gerçek skor biliniyorsa ESM'yi ayrıca ölç; bilinmiyorsa örnek kalitesine ve ε/skor hatasının *t*'ye göre eğrisine bak (Ders 6.2, Konu 4'teki gibi).

**Hata 6: Tweedie'yi p\_(data)'ya uygulamak ya da tek örnek için yazmak.** Belirti: 𝔼[*x*0|*x**t*] = (*x**t* + (1 − ᾱ*t*)∇ln *p*data(*x**t*))/√(ᾱ*t*) yazmak. Neden: formüldeki skor ∇ln *q*(*x*ₜ)'dir, *q* = *q*ₜ gürültülü marjinal; `p_(data)`'nın skoru değil. Ayrıca ∇ln *q* = −*ε*/√(1 − *ᾱ*ₜ) tek bir çift için doğru değildir; yalnız 𝔼[ε|*x**t*] için. Rademacher örneğinde 𝔼[ε|*x**t* = 0,5] = −0,2393 iken tek örneklerde *ε* 𝒩(0, 1) boyunca dağılır.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** *p̃*(*x*) = *c* *e*⁻ᴱ⁽ˣ⁾ normalleştirilmemiş bir yoğunluktur. ∇ₓ ln *p̃*(*x*) nedir?

a) −∇*E*(*x*) + ln *c*

b) −∇*E*(*x*); *c* ve normalleştirme sabiti türevde kaybolur

c) −∇*E*(*x*)/*c*

d) −∇*E*(*x*) *e*⁻ᴱ⁽ˣ⁾

**Soru 2.** *p* = 𝒩(0, 1) hedefi için *η* = 0,5 ile Langevin: *x* ← (1 − *η*/2)*x* + √*ηz*. Durağan varyans kaçtır?

a) 1

b) 2

c) ≈ 1,1429

d) 0,875

**Soru 3.** *p* = 𝒩(0, 1), *σ* = 0,5 ve *s*(*x̃*) = −*ax̃*. DSM ile açık skor eşleme (bozulmuş `q_σ` için) arasındaki fark `J_DSM − J_ESM^q` kaçtır?

a) 0,4; *a*'ya bağlı

b) 1,6; *a*'dan bağımsız

c) 2,0; yalnız *a* = 0 için

d) 0; DSM ile ESM eşittir

**Soru 4.** *p*data = 𝒩(0, 1), *ᾱ*ₜ = 0,36 (√(*ᾱ*ₜ) = 0,6), *x*ₜ = 2. Tweedie ile 𝔼[*x*0|*x**t*] kaçtır?

a) 0,72

b) 1,2

c) 3,33

d) 2,0

**Soru 5.** 2B iki modlu karışımda (*π* = 0,8) analitik skorla, düzgün başlangıçtan Langevin 1000 ya da 10 000 adım koşturulur; mod payı 0,51 çıkar. En iyi açıklama hangisidir?

a) Adım sayısı yetersiz; daha uzun zincir 0,8'e yakınsar

b) Skor ağı hatalıdır; analitik skor kullanılmamıştır

c) Skor *π*'den bağımsızdır; zincir başladığı havzada kalır ve başlangıç yarı yarıya dağılmıştır

d) *η* = 0,1 kararsızdır; zincir moda yakınsayamaz

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

### Kendin yap

1. **Genel Gauss'ta Langevin yanlılığı.** Hedef *p* = 𝒩(0, *s*2). Ayrık Langevin güncellemesinin durağan varyansını *η* ve *s*² cinsinden türet. *s*² = 4, *η* = 1 için sayısal değerini ver. *s*² = 1 sonucuyla karşılaştır. **Cevap:**  Skor −*x*/*s*². Güncelleme *x* ← (1 − *η*/(2*s*²))*x* + √*ηz*; *a* = 1 − *η*/(2*s*²). *v* = *η*/(1 − *a*²); 1 − *a*² = *η*/*s*² − *η*²/(4*s*⁴) = (*η*/*s*²)(1 − *η*/(4*s*²)). Sonuç `v_(∞) = s^2/(1 − η/(4s^2))`. Göreli şişme *η*/(4*s*²)'dir: dağılım genişse (*s*² büyük) adım göreli olarak küçüktür ve yanlılık azalır. *s*² = 4, *η* = 1: 4/(1 − 1/16) = 4·16/15 = 4,2667; göreli şişme 1/16 = 6,25%. *s*² = 1, *η* = 1: 1/(1 − 0,25) = 1,333, yani %33. Kararlılık koşulu `η < 4s^2`'dir.
2. **Hyvärinen ile en iyi *a*.** *p* = 𝒩(0, *s*2), `s_θ (x) = −ax`. Örtük hedefi *a*'ya göre yaz, en küçük yapan *a*'yı bul, doğru skorla karşılaştır. *s*² = 4 için *J*(*a*)'nın en küçük değerini ver. **Cevap:**  tr ∇*s* = −*a*, 𝔼*s*2 = *a*2*s*2. *J*(*a*) = −*a* + (1/2)*a*²*s*² (sabit *C*ₚ hariç). *dJ*/*da* = −1 + *as*² = 0 ⇒ *a*\* = 1/*s*². Doğru skor −*x*/*s*²'dir, yani *a*\* = 1/*s*² ile birebir uyar: örtük hedef yoğunluğu bilmeden doğru çözüme gider. *s*² = 4: *a*\* = 0,25, *J*(*a*\*) = −0,25 + 1/2·0,0625·4 = −0,125. (Genel: *J*ₘᵢₙ = −1/(2*s*²); *s*² = 1'de −0,5 olur ve bu, bölüm C'deki −0,375'in (*a* = 0,5) altındadır.)
3. **Rademacher Tweedie, başka bir *x*ₜ.** Elle örnek F'deki kurulum (*ᾱ*ₜ = 0,64, *x*₀ = ±1). *x*ₜ = 0,9 için 𝔼[*x*0|*x**t*], skor ∇ln *q*(*x*ₜ) ve 𝔼[ε|*x**t*] değerlerini bul. **Cevap:**  𝔼[*x*0|*x**t*] = tanh(√(ᾱ*t*) *x**t*/(1 − ᾱ*t*)) = tanh(0,8·0,9/0,36) = tanh 2 = 0,964028. Skor: ∇ln *q* = −(*x**t* − √(ᾱ*t*) 𝔼[*x*0|*x**t*])/(1 − ᾱ*t*) = −(0,9 − 0,771222)/0,36 = −0,357716. (Not: *x*ₜ artık +0,8 moduna yakın olduğundan skor *x*ₜ'yi merkeze (0,8) çeker, yani negatiftir; *x*ₜ = 0,5'te 0,8'in solunda olduğu için pozitifti.) 𝔼[ε|*x**t*] = −√(1 − ᾱ*t*) ∇ln *q* = 0,6·0,357716 = 0,214630; doğrudan: (0,9 − 0,8·0,964028)/0,6 = 0,128778/0,6 = 0,214630. Aynı. Denemek için bölüm 6'daki kodda `xt_ = 0.9` yaz.

## Konu 2: SDE bakışı ve olasılık akışı ODE'si

### Önce hatırla

Önceki derslerden üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 ([Ders 6.2, Konu 1](0006-difuzyon-ileri-sureci.html)): *q*(*x*ₜ|*x*₀)'ın kapalı biçimini yaz. *ᾱ*ₜ = 0,64 için ortalama çarpanı ve standart sapma kaçtır?

**Soru 2.** Soru 2 ([Ders 6.2, Konu 4](0009-ddpm-unet-egitim-ornekleme.html)): DDPM Algoritma 2'nin bir adımını `ε_θ` cinsinden yaz. Hangi iki parçadan oluşur?

**Soru 3.** Soru 3 ([Konu 1](0010-skor-eslestirme-langevin.html)): ∇ₓ ln *q*(*x*ₜ) ile 𝔼[ε|*x**t*] arasındaki bağıntı nedir? Langevin güncellemesi hangi SDE'nin Euler adımıdır?

### Neden gerekli

DDPM (Ders 6.2) ayrık bir zincirdir: *T* = 1000 adım, her adımda küçük gürültü. Skor eşleme (Konu 1) ise ayrı bir gürültü düzeyi ailesidir. Song ve ark. (2021) ikisini aynı çatıda toplar: gürültü ekleme süreci sürekli zamanlı bir **SDE**'dir, DDPM ve NCSN bu SDE'nin iki farklı ayrıklaştırmasıdır. Bu bakışın dört somut kazancı var:

- **Tek çerçeve.** VE ve VP SDE'leri aynı dille yazılır. DDPM'in "*ε*-tahmini" ile NCSN'in "skor" tahmini aynı nesnedir.
- **Ters süreç kapalı biçimde.** Ters-zaman SDE'sinde yalnız skor bilinmez. Skor ağı koyulunca üretim, bir SDE'yi sayısal çözmeye iner. Çözücüyü (Euler-Maruyama, tahmin-düzelt, ...) eğitimden bağımsız seçebilirsin.
- **Aynı marjinalleri veren belirleyici süreç.** Her SDE'ye karşılık gelen bir ODE (olasılık akışı) var. ODE'de gürültü yok: aynı `x_T` hep aynı *x*₀'ı verir. Bu, Konu 3'teki DDIM'in, Konu 4'teki yüksek mertebe çözücülerin ve Ders 6.4'teki akış eşlemesinin temelidir.
- **Tam olabilirlik.** ODE tersinirdir. Ders 6.1, Konu 5'teki değişken değişimi formülünün sürekli zamanlı hâli, difüzyon modelinden tam ln *p*(*x*) hesaplamayı sağlar. ELBO yalnız alt sınırdı.

Kaynak makale: Song ve ark., *Score-Based Generative Modeling through SDEs* (arXiv 2011.13456). Denklem numaraları bu makaledendir; ek olarak DDPM (2006.11239) ve NCSN (1907.05600) numaraları belirtilir.

### Sezgi

- **SDE, "sürükleme + gürültü"dür.** *dx* = *f* *dt* + *g* *dw*: *f* her noktada bir ortalama hız verir, *g* *dw* ise √(*dt*) büyüklüğünde rastgele itme ekler. DDPM'in tek adımı *x*ₜ = √(1 − *β*ₜ) *x*ₜ₋₁ + √(*β*ₜ) *z* tam olarak bunun bir Euler adımıdır: ilk terim *x*'i hafifçe küçültür (sürükleme −(1/2)*βx*), ikincisi gürültü ekler.
- **İki ayrıklaştırma, iki SDE.** NCSN gürültü düzeylerini *σ*ᵢ ile büyütür ve varyansı patlatır (VE). DDPM her adımda sinyali küçültüp gürültü ekler ve varyansı sabit tutar (VP). Şekil 1 ikisini yan yana koyar.
- **Zamanı geri sarmak için skor gerekir.** İleri süreç yoğunluğu yayar. Geri gitmek için yoğunluğun yüksek olduğu yöne doğru itmek gerekir: itme yönü ∇ln *p*ₜ'dir. Ters-zaman SDE'si, ileri SDE'nin sürüklemesine −*g*²∇ln *p*ₜ ekler.
- **Gürültüsüz bir yol da aynı yoğunluğu taşır.** Yoğunluk bir akışkan gibi akar. Aynı yoğunluk evrimini, parçacıkları gürültüsüz ve düzgün yollarla taşıyarak da elde edebilirsin. Skor katsayısı yarıya iner ((1/2)*g*²). Şekil 2'de aynı `x_T`'den çıkan SDE yolları kırık, ODE yolları düzgündür; ama ikisi de aynı dağılıma varır.
- **ODE tersinirdir, SDE değildir.** Düzgün yol geri de sürülebilir: veriyi gürültüye ve tekrar veriye götüren birebir bir harita. Haritanın Jacobian'ının izi birikerek olabilirliği verir.

![Soldaki panelde VP varyansı dört farklı veri varyansı için bire yakınsar; sağdaki panelde VE varyansı logaritmik ölçekte patlar](gorsel/k2-sek-01.png)

*Şekil 1. Varyans koruyan (VP, *β*(*t*) = 0,1 + 19,9*t*) ve varyans patlayan (VE, *σ*(*t*) = 0,01 (5000)ᵗ) SDE'lerde *x*(*t*) varyansı. Sol: VP için (26), Σ(*t*) = 1 + *e*⁻ᴮ⁽ᵗ⁾(Σ(0) − 1); veri varyansı 0, 0,25, 1 ve 4 için eğriler. Sağ: VE'de *σ*²(*t*) logaritmik ölçekte 10⁻⁴'ten 2500'e çıkar (bölüm "Matematik", adım 3).*

![Aynı başlangıç gürültüsünden çıkan altı yol: solda ters SDE yolları kırık, sağda olasılık akışı ODE yolları düzgün; ikisi de x1 = ±2 çevresindeki iki moda varır](gorsel/k2-sek-02.png)

*Şekil 2. Aynı altı `x_T`'den çıkan yollar (kodun kaydettiği `0011_yollar.npz`; *x*₁ koordinatı). Sol: ters SDE yolları gürültüyle kırıktır. Sağ: olasılık akışı yolları düzgündür ve birbirini kesmez. İkisi de iki moda (*x*₁ ≈ ±2) varır; aynı *t*'de yolların dağılımı aynıdır (çıktı bölüm 7), tek tek yollar aynı değildir.*

### Matematik: adım adım

**Gösterim.** *x* ∈ ℝ*d*; sürekli zaman *t* ∈ [0, *T*], *T* = 1. Zaman yönü DDPM'deki gibidir: *t* = 0 veri, *t* = 1 gürültü (akış eşleme derslerindeki *t* yönünden farklı olabilir; Ders 6.4'te eşleme yazılacak). *p*ₜ *x*(*t*)'nin yoğunluğu, *p*ₛₜ(*x*(*t*)|*x*(*s*)) geçiş çekirdeği (\(s

![Tablo](gorsel/k2-tab-01.png)

Bu derste ağ yoktur: skor, 2B Gauss karışımında analitik bilinir (Konu 1'deki karışım yapısı; burada VP çekirdeğiyle). Böylece örnekleme hatası ile ağ hatası karışmaz.

#### 1. Brown hareketi ve Itô formülü

**Tanım.** Standart Wiener süreci *w*(*t*): (i) *w*(0) = 0; (ii) artışlar bağımsızdır; (iii) *w*(*t*) − *w*(*s*) ∼ 𝒩(0, (*t* − *s*)*I*); (iv) yollar süreklidir. Sonuç: Δ*w* = *w*(*t* + Δ) − *w*(*t*) = √Δ *z*, *z* ∼ 𝒩(0, *I*). Yollar hiçbir yerde türevlenemez, çünkü `Δw/Δ ∼ Δ^(−1/2) → ∞`. Bu yüzden *dw*/*dt* yazamayız; "*dx* = *f* *dt* + *g* *dw*" diferansiyel değil, integral denklemin kısaltmasıdır: *x*(*t*) = *x*(0) + ∫₀ᵗ *f* *ds* + ∫₀ᵗ *g* *dw* (Itô yorumu; makale Ek A: "We follow the Itô interpretation").

**Kuadratik değişim.** Skaler bir Δ*w* için 𝔼[(Δ*w*)2] = Δ ve Var[(Δ*w*)²] = 2Δ². Yani (Δ*w*)² ortalaması Δ, standart sapması √2 Δ olan bir sayıdır: tek başına ortalaması kadar dalgalanır. [0, *t*]'yi *n* parçaya bölüp topla: toplamın ortalaması *t*, varyansı 2*t*²/*n* → 0. Sonuç: (*dw*)² = *dt* ("sıradan hesapta ikinci mertebe terimler düşer; burada düşmez").

**Itô formülü.** *x* SDE'yi sağlasın, *φ* düzgün bir skaler fonksiyon olsun. *δ* = *x*(*t* + Δ) − *x*(*t*) = *f*Δ + *g* Δ*w* için Taylor:

![Formül: \varphi(x+\delta) - \varphi(x) = \nabla\varphi\cdot\delta + \tfrac12\,\delta^\top\nabla^2\varphi\,\delta + \dots](gorsel/k2-form-01.png)

![Türetme kartı: 1. Brown hareketi ve Itô formülü](gorsel/k2-tur-01.png)

*Türetme kartı: Brown hareketi ve Itô formülü (adımlar numaralı).*

![Formül: \frac{d}{dt}\mathbb E[\varphi(x_t)] = \mathbb E\big[f(x_t,t)\cdot\nabla\varphi(x_t) + \tfrac12 g(t)^2\,\Delta\varphi(x_t)\big]. \tag{I}](gorsel/k2-form-02.png)

Konu 1'de bu sonucu Langevin için kullanmıştık; şimdi genel *f* ve *g* ile.

#### 2. SDE ve Euler-Maruyama

Itô SDE'si (makale (5)):

![Formül: dx = f(x,t)\,dt + g(t)\,dw.](gorsel/k2-form-03.png)

*f*(·, *t*):ℝ*d* → ℝ*d* sürükleme (drift) katsayısı, *g*:ℝ → ℝ difüzyon katsayısıdır. Makale basitlik için *g*'yi skaler ve *x*'ten bağımsız alır (genel hâl Ek A, denklem (15)-(18)). Katsayılar küresel Lipschitz ise tek ve güçlü bir çözüm vardır (Øksendal, makale §3.1'de anılır).

**Euler-Maruyama.** Zamanı Δ*t* adımlarına böl ve artışı yukarıdaki Δ*w* = √(Δ*t*) *z* ile değiştir:

![Formül: x_{k+1} = x_k + f(x_k, t_k)\,\Delta t + g(t_k)\sqrt{\Delta t}\;z_k, \qquad z_k\sim\mathcal N(0,I). \tag{EM}](gorsel/k2-form-04.png)

Makale §4.1 bunu "genel amaçlı SDE çözücüsü" olarak anar. Bu, ODE'lerdeki Euler yönteminin aynısıdır; tek fark gürültü terimidir. Zayıf mertebesi 1'dir: dağılım momentlerindeki hata Δ*t* ile doğru orantılıdır. Aşağıdaki "Elle örnek" ve çıktıdaki tablo bunu sayıyla gösterir (*N* on kat artınca hata on kat azalır).

#### 3. VE ve VP SDE'ler: ayrık zincirlerin sınırı

**VE (SMLD/NCSN).** NCSN zinciri *x*ᵢ = *x*ᵢ₋₁ + √(*σ*ᵢ² − *σ*ᵢ₋₁²) *z*ᵢ₋₁ (makale (8), Ek B (20)), *σ*₀ = 0. *N* → ∞ ve Δ*t* = 1/*N*: *x*(*t* + Δ*t*) = *x*(*t*) + √(*σ*²(*t* + Δ*t*) − *σ*²(*t*)) *z*(*t*) ≈ *x*(*t*) + √((*d*[*σ*²(*t*)]/*dt*)Δ*t*) *z*(*t*). Bu, (EM)'de *f* = 0 ve *g* = √(*d*[*σ*²]/*dt*) demektir:

![Formül: dx = \sqrt{\tfrac{d[\sigma^2(t)]}{dt}}\;dw \tag{9, 21}](gorsel/k2-form-05.png)

Varyans her yerde artar ve *t* → ∞ için patlar (variance exploding). Geometrik *σ*(*t*) = *σ*ₘᵢₙ(*σ*ₘₐₓ/*σ*ₘᵢₙ)ᵗ için *g*² = 2 ln(*σ*ₘₐₓ/*σ*ₘᵢₙ) *σ*²(*t*) (makale (30)).

**VP (DDPM).** DDPM zinciri *x*ᵢ = √(1 − *β*ᵢ) *x*ᵢ₋₁ + √(*β*ᵢ) *z*ᵢ₋₁ (makale (10), (22)). Yardımcı ölçekler *β̄*ᵢ = *Nβ*ᵢ tanımla; *N* → ∞ iken *β̄*ᵢ bir fonksiyon *β*(*t*)'ye yakınsar (*t* = *i*/*N*). Δ*t* = 1/*N*:

![Formül: x(t+\Delta t) = \sqrt{1 - \beta(t+\Delta t)\Delta t}\;x(t) + \sqrt{\beta(t+\Delta t)\Delta t}\;z(t) \approx x(t) - \tfrac12\beta(t)\Delta t\,x(t) + \sqrt{\beta(t)\Delta t}\;z(t).](gorsel/k2-form-06.png)

İlk eşitlikteki √(1 − *u*) = 1 − *u*/2 − *u*²/8 − … açılımında *u* = *β*Δ*t*; *u*² = *O*(Δ*t*²) atılır (makale (24)). Bu (EM)'dir, *f* = −(1/2)*β*(*t*)*x*, *g* = √(*β*(*t*)):

![Formül: dx = -\tfrac12\beta(t)\,x\,dt + \sqrt{\beta(t)}\,dw \tag{11, 25}](gorsel/k2-form-07.png)

Makale deneylerinde (Ek C, (32)) DDPM'in doğrusal takvimini *β*(*t*) = *β̄*ₘᵢₙ + *t*(*β̄*ₘₐₓ − *β̄*ₘᵢₙ) ve *β̄*ₘᵢₙ = 0,1, *β̄*ₘₐₓ = 20 ile eşler. Ders 6.2, Konu 4'teki *β*ᵢ, 10⁻⁴'ten 0,02'ye giden doğrusal dizidir; *Nβ*ᵢ tam olarak 0,1'den 20'ye gider. Bu derste her yerde bu takvim kullanılır, *ε* = 10⁻³ örnekleme son zamanıdır (Ek C).

**VP neden "varyans koruyan"?** Varyans denklemi (Särkkä ve Solin denklem (5.51)'den, makale Ek B): *d*Σ/*dt* = *β*(*t*)(*I* − Σ) (makale, (25)'in hemen altı). Doğrusal bir ODE'dir. *e*ᴮ⁽ᵗ⁾ ile çarp: (*d*/*dt*)[*e*ᴮ(Σ − *I*)] = *e*ᴮ(Σ′ + *β*(Σ − *I*)) = 0. Demek ki

![Formül: \Sigma_{\text{VP}}(t) = I + e^{-B(t)}\big(\Sigma_{\text{VP}}(0) - I\big), \qquad B(t) = \int_0^t\beta(s)\,ds \tag{26}](gorsel/k2-form-08.png)

Σ(0) = *I* ise Σ(*t*) ≡ *I* (varyans korunur); aksi hâlde *t* → ∞ iken *B* → ∞ ve Σ → *I* (sınırlı). VE'de ise Σ(*t*) = Σ(0) + (*σ*²(*t*) − *σ*²(0))*I*, sınırsız. Makale ayrıca sub-VP SDE'yi (12) önerir: gürültü katsayısı √(*β*(1 − *e*⁻²ᴮ)), varyans (28); her *t*'de VP'den küçüktür ve likelihood'da daha iyi sonuç verir (Tablo 2). Bu derste VP ve VE yeterlidir.

#### 4. Geçiş çekirdekleri (perturbation kernels)

Eğitim hedefi (7) ∇ln *p*₀ₜ(*x*(*t*)|*x*(0)) ister. Sürükleme *x*'te afin olduğundan çekirdek Gauss'tur. VP için kapalı biçimi integral çarpanı ile türet.

![Türetme kartı: 4. Geçiş çekirdekleri (perturbation kernels)](gorsel/k2-tur-02.png)

*Türetme kartı: Geçiş çekirdekleri (perturbation kernels) (adımlar numaralı).*

![Formül: p_{0t}(x(t)|x(0)) = \mathcal N\big(x(t);\; e^{-B(t)/2}\,x(0),\;(1 - e^{-B(t)})\,I\big) \tag{29, 33}](gorsel/k2-form-09.png)

Bu, DDPM'in *q*(*x**t*|*x*0) = 𝒩(√(ᾱ*t*) *x*0, (1 − ᾱ*t*)*I*) çekirdeğinin (DDPM (4)) *ᾱ*ₜ = *e*⁻ᴮ⁽ᵗ⁾ ile aynısıdır. VE için sürükleme sıfırdır; *x*(*t*) = *x*(0) + ∫₀ᵗ *g* *dw*, varyans ∫₀ᵗ *g*² = *σ*²(*t*) − *σ*²(0) (makale (29), (31)).

**DDPM zincirinin *N* → ∞ limiti.** Ayrık zincirin çekirdeği `ᾱ_i = ∏_(j≤i) (1 − β_j) = exp Σ_j ln(1 − β_j)`. ln(1 − *β*) = −*β* − *β*²/2 − … olduğundan

![Formül: \ln\bar\alpha_i = -\sum_{j\le i}\beta_j - \tfrac12\sum_{j\le i}\beta_j^2 - \dots](gorsel/k2-form-10.png)

*β*ⱼ = *β̄*ⱼ/*N* ve *β̄*ⱼ = *β*(*j*/*N*) için birinci toplam bir Riemann toplamıdır: `Σ_(j≤i) β(t_j)1/N → B(t_i)`. İkinci toplam (1/*N*²) Σ *β̄*ⱼ² = *O*(1/*N*)'dir ve sıfıra gider. Yani `ᾱ_i → e^(−B(t_i))` ve `1 − ᾱ_i → 1 − e^(−B(t_i))`: ayrık çekirdek, sürekli çekirdeğe yakınsar. Hata *O*(1/*N*)'dir; çıktının bölüm 1'indeki tablo bunu ölçer (*N* on kat artınca en büyük fark on kat azalır).

#### 5. Fokker-Planck denklemi: ifade ve yorum

(I) formülünden yoğunluğun denklemini çıkar. *x*ₜ'nin yoğunluğu *p*ₜ olsun.

![Türetme kartı: 5. Fokker-Planck denklemi: ifade ve yorum](gorsel/k2-tur-03.png)

*Türetme kartı: Fokker-Planck denklemi: ifade ve yorum (adımlar numaralı).*

![Formül: \frac{\partial p_t(x)}{\partial t} = -\nabla\!\cdot\big(f(x,t)\,p_t(x)\big) + \tfrac12 g(t)^2\,\Delta p_t(x) \tag{35}](gorsel/k2-form-11.png)

Makale bunu Kolmogorov'un ileri denklemi (Fokker-Planck) olarak verir; genel *G* için (35)'in çift toplamlı biçimidir.

**Yorum.** (35) bir süreklilik denklemidir: ∂ₜ*p* = −∇·*J*, akı *J* = *f* *p* − (1/2)*g*²∇*p*. İlk parça *taşınma*: yoğunluk *f* hızıyla taşınır. İkinci parça *yayılma* (Fick yasası): yoğunluk yüksek yerden düşük yere, gradyanla orantılı ve katsayısı *g*²/2 olarak akar. Toplam kütle korunur (∫ *p*ₜ = 1, çünkü akı sonsuzda sıfırdır). Gauss örneği: *f* = 0, *g* = 1 ve *p*0 = 𝒩(0, *s*2) için *p**t* = 𝒩(0, *s*2 + *t*) ısı denklemini sağlar.

Bu derste (35)'i sayısal olarak da doğruladık: 2B karışımda bir (*x*, *t*) noktasında ∂ₜ*p*ₜ sonlu farkla ve (35)'in sağ tarafı ayrı ayrı hesaplandı (çıktı, bölüm 3: üçünde 6 basamak aynı).

#### 6. Ters-zaman SDE'si (Anderson, 1982)

Makale (6)'yı Anderson'ın sonucu olarak verir:

![Formül: dx = \big[f(x,t) - g(t)^2\,\nabla_x\ln p_t(x)\big]\,dt + g(t)\,d\bar w \tag{6}](gorsel/k2-form-12.png)

*dt* burada negatif bir zaman adımıdır (zaman *T*'den 0'a akar). Bu derste iki bağımsız yoldan kuruyoruz.

**(a) Bayes ile (türetme, sezgisel).** İleri adım: `x_(t+Δ) = x_t + f(x_t)Δ + g√Δ z`, yani `p(x_(t+Δ)|x_t) ∝ exp(−‖x_(t+Δ) − x_t − f(x_t)Δ‖^2/(2g^2 Δ))`. Bayes: `p(x_t|x_(t+Δ)) ∝ p(x_(t+Δ)|x_t) p_t (x_t)`.

![Türetme kartı: 6. Ters-zaman SDE'si (Anderson, 1982)](gorsel/k2-tur-04.png)

*Türetme kartı: Ters-zaman SDE'si (Anderson, 1982) (adımlar numaralı).*

Bu bir ispat değil, Δ → 0 sezgisidir (kalan terimlerin düzenini atladık). Sıkı ispat Anderson'ındır.

**(b) Fokker-Planck ile tutarlılık (kesin).** Ters-zaman SDE'nin gerçekten *p*ₜ'yi geri taşıdığını (35) ile denetle. *τ* = *T* − *t* ters zaman olsun (*τ* ilerlerken *t* azalır).

![Türetme kartı: 6. Ters-zaman SDE'si (Anderson, 1982)](gorsel/k2-tur-05.png)

*Türetme kartı: Ters-zaman SDE'si (Anderson, 1982) (adımlar numaralı).*

İki taraf eşit: `ρ_τ = p_(T−τ)` ters sürecin denklemini sağlar; ters SDE, ileri sürecin marjinallerini geri oynatır. Kod bölüm 3 bunu sayıyla da denetler: dördüncü satır −∂ₜ*q*'ya eşittir.

#### 7. Skorun yerine ağ; DDPM ile bağ

Bilinmeyen ∇ln *p*ₜ'yi `s_θ (x, t)` ile değiştir. VP için ters SDE:

![Formül: dx = \big[-\tfrac12\beta(t)\,x - \beta(t)\,s_\theta(x,t)\big]dt + \sqrt{\beta(t)}\,d\bar w](gorsel/k2-form-13.png)

Konu 1'deki ilişki `s_θ = −ε_θ/√(1 − ᾱ_t)` ile DDPM denklem (11)'in skor biçimi çıkar. Euler-Maruyama'yı geri zamanda uygula (*dt* = −Δ*t*): `x_(i−1) = x_i + [(1/2)βx_i + βs_θ]Δt + √(βΔt) z`. *β*ᵢ = *β*(*t*ᵢ)Δ*t* yaz: `x_(i−1) = x_i + (1/2)β_i x_i + β_i s_θ + √(β_i) z`. DDPM'in ancestral örneklemesi (makale (4)) `x_(i−1) = (1/(√(1 − β_i)))(x_i + β_i s_θ) + √(β_i)z`'dir. 1/(√(1 − *β*)) = 1 + *β*/2 + *O*(*β*²) açılımıyla ikisi *O*(*β*²) farkla aynıdır (Alıştırma 3 sayıyla gösterir). Makale Ek E'de (46) ile "reverse diffusion" örnekleyicisini (ileri ayrıklaştırmayla aynı biçimde) önerir; ancestral örnekleme *β*ᵢ → 0 iken ona yakınsar.

#### 8. Olasılık akışı ODE'si

Fokker-Planck (35)'i süreklilik biçiminde yaz. Δ*p* = ∇·∇*p* = ∇·(*p*∇ln *p*) özdeşliğiyle (makale Ek D.1, denklem (36)-(37)):

![Formül: \partial_t p_t = -\nabla\!\cdot(f p_t) + \tfrac12g^2\nabla\!\cdot(p_t\nabla\ln p_t) = -\nabla\!\cdot\Big(\underbrace{\big[f - \tfrac12g^2\nabla\ln p_t\big]}_{=:\,\tilde f(x,t)}\,p_t\Big). \tag{37}](gorsel/k2-form-14.png)

Bu, gürültüsüz bir sürecin Liouville (süreklilik) denklemidir: ∂ₜ*p* = −∇·(*f̃p*). Hızı *f̃* olan ODE'nin yoğunluğu aynı denklemi sağlar. Aynı başlangıç *p*₀ ile aynı çözüm: **aynı marjinaller**.

![Formül: dx = \big[f(x,t) - \tfrac12 g(t)^2\nabla_x\ln p_t(x)\big]dt \tag{13}](gorsel/k2-form-15.png)

Genel matris *G* için (17). Notlar:

![Türetme kartı: 8. Olasılık akışı ODE'si](gorsel/k2-tur-06.png)

*Türetme kartı: Olasılık akışı ODE'si (adımlar numaralı).*

#### 9. ODE ile deterministik kodlama ve tam olabilirlik

ODE tersinirdir: *x*(0) → *x*(*T*) (kodlama) ve *x*(*T*) → *x*(0) (kod çözme). Makale (§4.3) bu kodlamanın *tek biçimde belirlendiğini* vurgular: ileri SDE'nin eğitilebilir parametresi yoktur, dolayısıyla *x*(*T*) yalnız veri dağılımına bağlıdır (makale Ek D.5, Şekil 7: iki ayrı mimarinin kodları karşılaştırılır).

**Anlık değişken değişimi.** Hızı *f̃* olan ODE boyunca *ρ*(*t*) = *p*ₜ(*x*(*t*)):

![Türetme kartı: 9. ODE ile deterministik kodlama ve tam olabilirlik](gorsel/k2-tur-07.png)

*Türetme kartı: ODE ile deterministik kodlama ve tam olabilirlik (adımlar numaralı).*

![Formül: \ln p_0(x(0)) = \ln p_T(x(T)) + \int_0^T \nabla\!\cdot\tilde f_\theta\big(x(t),t\big)\,dt \tag{39}](gorsel/k2-form-16.png)

Burada `f̃_θ`, skorun `s_θ` ile değiştirildiği hızdır (38). **Ders 6.1, Konu 5 ile bağ.** Flow'da `ln p_X (x) = ln p_Z (f(x)) + ln |det ∂f/∂x|` idi (RealNVP §3.3). ODE akışı Φ: *x*(0) ↦ *x*(*T*) bir tersinir haritadır ve Jacobi formülünden ln |det ∂Φ/∂*x*(0)| = ∫₀ᵀ ∇·*f̃* *dt*. Aynı formül; log-det yerine diverjans integrali.

**Hutchinson iz kestirimi.** ∇·*f̃* = tr *J* yüksek boyutta pahalıdır (*d* geri geçiş). 𝔼[εε⊤] = *I* olan *ε* için 𝔼[ε⊤*J*ε] = tr *J* (makale (40)); *ε*ᵀ*Jε* tek bir vektör-Jacobian çarpımıdır. Konu 1'deki dilimli skor eşlemesinin aynı hilesi. Kestirim yansızdır; *K* sondanın ortalamasıyla std ∝ 1/√*K* azalır (çıktı bölüm 9).

#### 10. Tahmin-düzelt (predictor-corrector) örnekleyici

Elimizde yalnız çözücü değil, skor da var. Konu 1: Langevin dinamiği durağan dağılımı *p*ₜ olan bir Markov zinciridir. Makale §4.2 ikisini birleştirir (Algoritma 1):

![Türetme kartı: 10. Tahmin-düzelt (predictor-corrector) örnekleyici](gorsel/k2-tur-08.png)

*Türetme kartı: Tahmin-düzelt (predictor-corrector) örnekleyici (adımlar numaralı).*

Adım büyüklüğü (Algoritma 5, VP): *ε* = 2*α*ᵢ(*r*‖*z*‖₂/‖*g*‖₂)², `g = s_θ (x, t)`, *α*ᵢ makalenin kümülatif çarpımı (bizde *e*⁻ᴮ⁽ᵗ⁾). Yorum: Langevin adımında sinyal ‖*εg*‖ ile gürültü ‖√(2*ε*) *z*‖ oranı √(*ε*/2)‖*g*‖/‖*z*‖ = *r*√(*α*ᵢ)'dir; yani *r* "sinyal-gürültü oranı" olur (makale: "signal-to-noise ratio"). Büyük küme için normlar küme ortalamasıdır; küçük kümede ‖*z*‖ yerine √*d* önerilir (Ek G). Makale Tablo 1: aynı hesapla (PC1000 ve P2000) PC çoğunlukla daha iyidir; ama VP modellerinde düzeltici yalnız küçük kazanç getirir ve hesabı iki katına çıkarır, bu yüzden deneylerinde VP'de kullanılmaz (Ek H). Bölüm 8 bunu kendi oyuncak problemimizde ölçer.

#### 11. Sürekli zamanlı eğitim amacı ve *λ*(*t*)

Makale (7):

![Formül: \theta^* = \arg\min_\theta\;\mathbb E_t\Big\{\lambda(t)\,\mathbb E_{x(0)}\mathbb E_{x(t)|x(0)}\big[\|s_\theta(x(t),t) - \nabla_{x(t)}\ln p_{0t}(x(t)|x(0))\|_2^2\big]\Big\},](gorsel/k2-form-17.png)

*t* ∼ 𝒰[0, *T*], λ:[0, *T*] → ℝ>0. Konu 1'de kanıtlanan DSM sonucu: yeterli kapasite ve veriyle en iyi `s_θ*(x, t) = ∇_x ln p_t (x)` (hemen her yerde). *λ* hangi *t*'nin ne kadar önemseneceğini belirler.

![Türetme kartı: 11. Sürekli zamanlı eğitim amacı ve λ(t)](gorsel/k2-tur-09.png)

*Türetme kartı: Sürekli zamanlı eğitim amacı ve λ(t) (adımlar numaralı).*

*λ* = 1 seçmek, küçük *t*'deki büyük hedefleri öne çıkarır ve eğitimi yönlendirir (Hata 4).

#### 12. Makalenin çerçevesi (Şekil 2 özeti)

![Türetme kartı: 12. Makalenin çerçevesi (Şekil 2 özeti)](gorsel/k2-tur-10.png)

*Türetme kartı: Makalenin çerçevesi (Şekil 2 özeti) (adımlar numaralı).*

### Elle örnek

Bütün sayılar bölüm "Kod"daki çalıştırmayla doğrulandı (Çıktı bölümünde bölüm numaraları var). Veri 1B Gauss 𝒩(1;  0,5²), VP-SDE *β*(*t*) = 0,1 + 19,9 *t*.

#### A. Geçiş çekirdeği, *t* = 0,5

- *β*(0,5) = 0,1 + 19,9·0,5 = 10,05.
- *B*(0,5) = 0,1·0,5 + 1/2·19,9·0,5² = 0,05 + 2,4875 = 2,5375.
- `m = e^(−B/2) = e^(−1,26875) = 0,281183`; *e*⁻ᴮ = 0,079064; *v* = 1 − 0,079064 = 0,920936.
- *q*ₜ = *p*ₜ: ortalama *mμ*₀ = 0,281183; varyans *m*²*s*₀² + *v* = 0,079064·0,25 + 0,920936 = 0,019766 + 0,920936 = 0,940702. Varyans bire yaklaştı (VP (26): 1 + 0,079064(0,25 − 1) = 0,940702).

#### B. DDPM takvimi ile karşılaştırma, *i* = 500, *N* = 1000

- Ders 6.2, Konu 4 takvimi: √(*ᾱ*₅₀₀) = 0,280334; VP-SDE: *m*(0,5) = 0,281183. Fark 0,00085.
- 1 − *ᾱ*₅₀₀ = 0,921413; *v*(0,5) = 0,920936. Fark 0,00048.
- `Σ_(j≤500) β_j = 2,53501`; *B*(0,5) = 2,53750.
- Tüm *i* için en büyük fark 0,000993 (*N* = 1000); *N* = 100: 0,010245; *N* = 10 000: 0,000099; *N* = 100 000: 0,000010. Her on kat artışta fark on kat düşer: *O*(1/*N*).

#### C. Euler-Maruyama, ileri yönde bir adım

*t* = 0,5, Δ*t* = 0,1, *x* = 1, *z* = 0,5.

- Sürükleme: −1/2·10,05·1·0,1 = −0,5025.
- Gürültü: √(10,05·0,1) = √(1,005) = 1,002497; ×0,5 = 0,501248.
- `x_(yeni) = 1 − 0,5025 + 0,501248 = 0,998748`.
- *β*Δ*t* = 1,005 küçük değildir: bu adım kaba. Tek veri noktasından (*x*₀ = 2) *t* = 0,5'e *N* adımla gidince EM varyansı: *N* = 10: 1,016490; *N* = 100: 0,930093; *N* = 1000: 0,921847; kapalı biçim 0,920936. Hata 0,095553, 0,009157, 0,000911: her on kat adımda on kat küçülür.

#### D. Ters adım ve olasılık akışı adımı, *t* = 0,5, *x* = 0,8, Δ*t* = 0,1

- Skor (Gauss): −(*x* − *mμ*₀)/*σ*ₜ² = −(0,8 − 0,281183)/0,940702 = −0,551521.
- **Ters SDE (*z* = −0,4):** (1/2)*βx* = 4,02; *β* *s* = 10,05·(−0,551521) = −5,542787. Sürükleme (4,02 − 5,542787)·0,1 = −0,152279. Gürültü 1,002497·(−0,4) = −0,400999. `x_(yeni) = 0,8 − 0,152279 − 0,400999 = 0,246722`.
- **ODE (Euler):** hız = (1/2)*β*(*x* + *s*) = 5,025·(0,8 − 0,551521) = 5,025·0,248479 = 1,248606. `x_(yeni) = 0,8 + 0,124861 = 0,924861`.
- Fark: SDE'de skor katsayısı *βs* = −5,5428, ODE'de (1/2)*βs* = −2,7714 (yarısı) ve gürültü yok. İki adımın sonu farklıdır (0,2467 ve 0,9249); eşit olması beklenen şey tek adım değil, dağılımdır.

#### E. Fokker-Planck sayısal denetimi

2B karışım (0,3 𝒩((−2, −2), 0,25*I*) + 0,7 𝒩((2, 2), 0,25*I*), *d* = 2), *x* = (0,5; −0,3), *t* = 0,4: *q*ₜ(*x*) = 0,067531.

- ∂ₜ*q* (merkezî fark, *h* = 10⁻⁶) = 0,467371.
- (35)'in sağı: −∇·(*fq*) + (1/2)*β*Δ*q* = 0,467371.
- Olasılık akışı −∇·(*f̃q*) = 0,467371.
- Ters SDE'nin ters yönlü Fokker-Planck'u: ∇·((*f* − *g*²*s*)*q*) + (1/2)*g*²Δ*q* = −0,467371 = −∂ₜ*q*. Dört ifade aynı sayıyı verir (sonuncusu işaretle).
- Diğer iki nokta da aynı: (2,0; 1,5), *t* = 0,1: −0,387249; (−1,5; −2,5), *t* = 0,7: −0,001128.

#### F. Sürekli kayıp ağırlığı

![Tablo](gorsel/k2-tab-02.png)

*λ* = 1 seçilseydi en büyük ve en küçük hedef enerjisi oranı (*t* = 0,001 ve *t* = 1) yaklaşık 9095 olurdu.

### Kod

Dosya: `asama-6/kod/0011_sde_olasilik_akisi.py`. Yalnız CPU, NumPy ve SciPy; skor analitik olduğundan ağ yoktur. Ders 6.2, Konu 4'teki doğrusal takvim `takvim()` ile içe aktarılır (yeniden yazılmadı). Dokuz bölüm: (1) DDPM zincirinden VP-SDE'ye; (2) ileri SDE momentleri; (3) Fokker-Planck, ters SDE ve ODE denetimi; (4) skor ve *λ*(*t*); (5) elle örnek sayıları; (6) örnekleme: ters SDE (EM), ODE (Euler, Heun, RK45); (7) ara zamanlarda marjinaller; (8) tahmin-düzelt; (9) ODE ile tam olabilirlik ve Hutchinson. Tohum sabit; toplam süre yaklaşık 2 dakika (CPU).

Veri: 0,3 𝒩((−2, −2), 0,5²*I*) + 0,7 𝒩((2, 2), 0,5²*I*). VP çekirdeğiyle *q**t* = ∑*k**w**k* 𝒩(*m*μ*k*, (*m*2*s*0² + *v*)*I*); skoru karışım sorumluluklarıyla kapalı biçimde yazılır (Konu 1 bölüm 7'deki yapı). Skor sonlu farkla doğrulanır (çıktı bölüm 4: 10⁻¹⁰).

#### Başlangıç: içe aktarma, Ders 6.2, Konu 4 takvimi, VP-SDE ve karışım tanımları

```
"""Ders 0011 — SDE bakışı ve olasılık akışı ODE'si.

Bölümler:
  1. DDPM zincirinin N -> sonsuz limiti: karşılık gelen VP-SDE geçiş çekirdeği (Ders 0009 takvimi).
  2. İleri SDE'ler: Euler-Maruyama momentleri (özyineleme + Monte Carlo); VE ve VP varyansı.
  3. Fokker-Planck denklemi, ters-zaman SDE'sinin ve olasılık akışı ODE'sinin sayısal denetimi.
  4. Analitik skorlu 2B Gauss karışımı; sürekli zamanlı kayıp ve ağırlık lambda(t).
  5. Elle örnek sayıları (1B Gauss verisi).
  6. Örnekleme: ters VP-SDE (Euler-Maruyama), olasılık akışı ODE'si (Euler, Heun, RK45); adım sayısı taraması.
  7. Ara zamanlarda marjinal histogramların q_t ile karşılaştırılması.
  8. Tahmin-düzelt (predictor-corrector) örnekleyici.
  9. ODE ile tam olabilirlik (anlık değişken değişimi) ve Hutchinson iz kestirimi.
Yalnız CPU (NumPy/SciPy); skor analitiktir, ağ yoktur. Tohum sabit. Çalıştırma:
  asama-5/.venv-gpu/Scripts/python.exe -X utf8 asama-6/kod/0011_sde_olasilik_akisi.py > asama-6/kod/cikti/0011_cikti.txt
"""
import importlib.util
import math
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.stats import norm, wasserstein_distance

KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
CIKTI.mkdir(exist_ok=True)
T0 = time.time()
np.set_printoptions(precision=6, suppress=True)

# Ders 0009'daki doğrusal DDPM takvimi (beta_1 = 1e-4, beta_T = 0,02, T = 1000)
spec = importlib.util.spec_from_file_location("d9", KOK / "0009_ddpm_unet.py")
d9 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(d9)


def baslik(s):
    print("\n" + "=" * 70 + "\n" + s + "\n" + "=" * 70)


# ---------------------------------------------------------------- VP-SDE (makale (11), (32), (33))
BMIN, BMAX = 0.1, 20.0          # beta(t) = BMIN + t (BMAX - BMIN); makale Ek C
EPS = 1e-3                      # örnekleme son zamanı (makale Ek C)


def beta(t):
    return BMIN + t * (BMAX - BMIN)


def Bint(t):
    """B(t) = integral_0^t beta(s) ds."""
    return BMIN * t + 0.5 * (BMAX - BMIN) * t ** 2


def m_(t):
    """Ortalama çarpanı exp(-B/2) = sqrt(abar)."""
    return np.exp(-0.5 * Bint(t))


def v_(t):
    """Çekirdek varyansı 1 - exp(-B)."""
    return -np.expm1(-Bint(t))


# ---------------------------------------------------------------- 2B Gauss karışımı verisi
MU = np.array([[-2.0, -2.0], [2.0, 2.0]])
W = np.array([0.3, 0.7])
S0 = 0.5                                  # bileşen standart sapması (veri)


def veri_ornek(n, r):
    k = r.choice(2, size=n, p=W)
    return MU[k] + S0 * r.standard_normal((n, 2))


def q_ornek(n, t, r):
    """Tam q_t örneği: x_t = m(t) x_0 + sqrt(v(t)) z (makale (29), VP)."""
    return m_(t) * veri_ornek(n, r) + math.sqrt(v_(t)) * r.standard_normal((n, 2))


def _bilesen(x, t):
    """Bileşen ağırlıkları (n, 2) ve q_t bileşen varyansı s2: m^2 S0^2 + v."""
    mt = m_(t)
    s2 = mt ** 2 * S0 ** 2 + v_(t)
    d2 = ((x[:, None, :] - mt * MU[None]) ** 2).sum(-1)
    lg = np.log(W)[None] - d2 / (2 * s2)
    lg -= lg.max(1, keepdims=True)
    r_ = np.exp(lg)
    r_ /= r_.sum(1, keepdims=True)
    return r_, s2, mt


def skor(x, t):
    """Analitik skor grad ln q_t(x), q_t = sum_k w_k N(m mu_k, (m^2 S0^2 + v) I)."""
    r_, s2, mt = _bilesen(x, t)
    return -(r_[:, :, None] * (x[:, None, :] - mt * MU[None])).sum(1) / s2


def ln_q(x, t):
    mt = m_(t)
    s2 = mt ** 2 * S0 ** 2 + v_(t)
    d2 = ((x[:, None, :] - mt * MU[None]) ** 2).sum(-1)
    lg = np.log(W)[None] - d2 / (2 * s2) - math.log(2 * math.pi * s2)
    mx = lg.max(1)
    return mx + np.log(np.exp(lg - mx[:, None]).sum(1))


def q_pdf(x, t):
    return np.exp(ln_q(x, t))


def marj_pdf(a, t):
    """q_t'nin birinci koordinat marjinali (1B Gauss karışımı)."""
    mt = m_(t)
    sd = math.sqrt(mt ** 2 * S0 ** 2 + v_(t))
    return sum(W[k] * norm.pdf(a, mt * MU[k, 0], sd) for k in range(2))


def ln_p_T_normal(x):
    return -0.5 * (x ** 2).sum(1) - math.log(2 * math.pi)


def olcut(x, ref, r):
    """Mod payı (x1 + x2 > 0), baskın mod içi std (merkeze göre), dilimli W1 (64 yön)."""
    pay = float(np.mean(x.sum(1) > 0))
    ust = x[x.sum(1) > 0]
    std = float(np.sqrt(((ust - ust.mean(0)) ** 2).mean())) if len(ust) > 1 else float("nan")
    w1 = 0.0
    for _ in range(64):
        u = r.standard_normal(2)
        u /= np.linalg.norm(u)
        w1 += wasserstein_distance(x @ u, ref @ u)
    return pay, std, w1 / 64
```

#### Bölüm 1: DDPM zinciri ve VP-SDE çekirdeği

```
# ====================================================================== 1. DDPM -> VP-SDE
baslik("1. DDPM zinciri ve VP-SDE geçiş çekirdeği (makale (22)-(25), (33))")
beta_d, alfa_d, abar_d = d9.takvim(1000)
beta_d, abar_d = beta_d.numpy(), abar_d.numpy()
ti = np.arange(1, 1001) / 1000
print("Ders 0009 takvimi (T = 1000) ile VP-SDE (beta_min = 0,1; beta_max = 20) karşılaştırması")
print(f"{'i':>5}{'t=i/N':>8}{'sqrt(abar_i)':>14}{'m(t)':>12}{'1-abar_i':>12}{'v(t)':>12}{'sum beta_j':>12}{'B(t)':>10}")
for i in (1, 100, 250, 500, 750, 1000):
    t = i / 1000
    print(f"{i:5d}{t:8.3f}{math.sqrt(abar_d[i-1]):14.6f}{m_(t):12.6f}{1-abar_d[i-1]:12.6f}{v_(t):12.6f}"
          f"{beta_d[:i].sum():12.5f}{Bint(t):10.5f}")
print(f"en büyük |sqrt(abar_i) - m(t_i)| = {np.abs(np.sqrt(abar_d) - m_(ti)).max():.6f}")
print(f"en büyük |(1-abar_i) - v(t_i)|   = {np.abs((1 - abar_d) - v_(ti)).max():.6f}")
print("N -> sonsuz: beta_i = barbeta_i / N, barbeta_i = 0,1 + (i-1)/(N-1) (20 - 0,1)  (makale (23))")
print(f"{'N':>8}{'maks|sqrt(abar_i)-m(t_i)|':>28}{'maks|(1-abar_i)-v(t_i)|':>26}")
for N in (100, 1000, 10000, 100000):
    bb = (BMIN + (np.arange(N)) / (N - 1) * (BMAX - BMIN)) / N
    ab = np.cumprod(1 - bb)
    tt = np.arange(1, N + 1) / N
    print(f"{N:8d}{np.abs(np.sqrt(ab) - m_(tt)).max():28.6f}{np.abs((1 - ab) - v_(tt)).max():26.6f}")
```

#### Bölüm 2: ileri SDE momentleri, VP ve VE varyansı

```
# ====================================================================== 2. ileri SDE momentleri
baslik("2. İleri SDE: Euler-Maruyama momentleri; VP varyansı korur, VE patlatır")
rng = np.random.default_rng(0)


def em_momentler(x0m, x0v, N, t_son):
    """VP-SDE'nin Euler-Maruyama özyinelemesi: ortalama ve varyans (tam, Monte Carlo yok)."""
    dt = t_son / N
    mu_, va_ = x0m, x0v
    for k in range(N):
        b = beta(k * dt)
        a = 1 - 0.5 * b * dt
        mu_, va_ = a * mu_, a * a * va_ + b * dt
    return mu_, va_


print("Veri tek nokta x0 = 2 (varyans 0). t = 0,5 için kapalı biçim: ortalama m(t) x0, varyans v(t)")
print(f"  kapalı biçim: ortalama = {m_(0.5) * 2:.6f}, varyans = {v_(0.5):.6f}")
print(f"{'N':>6}{'EM ortalama':>14}{'EM varyans':>13}{'|ort hata|':>13}{'|var hata|':>13}")
for N in (10, 20, 50, 100, 1000, 10000):
    mu_, va_ = em_momentler(2.0, 0.0, N, 0.5)
    print(f"{N:6d}{mu_:14.6f}{va_:13.6f}{abs(mu_ - m_(0.5) * 2):13.6f}{abs(va_ - v_(0.5)):13.6f}")
# Monte Carlo ile özyinelemenin kendisini doğrula (N = 1000, 400000 yol)
n = 400000
x = np.full(n, 2.0)
dt = 0.5 / 1000
for k in range(1000):
    b = beta(k * dt)
    x = x - 0.5 * b * x * dt + math.sqrt(b * dt) * rng.standard_normal(n)
mu_, va_ = em_momentler(2.0, 0.0, 1000, 0.5)
print(f"Monte Carlo (N = 1000, 400000 yol): ortalama = {x.mean():.4f} (özyineleme {mu_:.4f}); "
      f"varyans = {x.var():.4f} (özyineleme {va_:.4f})")

print("\nVP varyansı (makale (26)): Sigma(t) = 1 + exp(-B(t)) (Sigma(0) - 1)")
print(f"{'veri varyansı':>14}{'t=0,1':>10}{'t=0,5':>10}{'t=1':>10}")
for s0v in (0.0, 0.25, 1.0, 4.0):
    print(f"{s0v:14.2f}" + "".join(f"{1 + np.exp(-Bint(t)) * (s0v - 1):10.4f}" for t in (0.1, 0.5, 1.0)))
print("  Euler-Maruyama özyinelemesi (N = 1000), veri varyansı 0,25, t = 0,5: ",
      f"{em_momentler(0.0, 0.25, 1000, 0.5)[1]:.4f}")

SMIN, SMAX = 0.01, 50.0
lr = math.log(SMAX / SMIN)


def sig(t):
    return SMIN * (SMAX / SMIN) ** t


print(f"\nVE-SDE (makale (30)): sigma(t) = {SMIN} ({SMAX}/{SMIN})^t; g^2 = 2 ln({SMAX/SMIN:.0f}) sigma^2(t)")
print(f"{'t':>6}{'sigma^2(t) - sigma_min^2':>26}{'EM varyans (N=1000)':>22}{'EM varyans (N=100)':>20}")
for tt in (0.25, 0.5, 0.75, 1.0):
    out = []
    for N in (1000, 100):
        dt = tt / N
        va_ = 0.0
        for k in range(N):
            va_ += 2 * lr * sig(k * dt) ** 2 * dt
        out.append(va_)
    print(f"{tt:6.2f}{sig(tt) ** 2 - SMIN ** 2:26.4f}{out[0]:22.4f}{out[1]:20.4f}")
```

#### Bölüm 3: Fokker-Planck, ters SDE ve olasılık akışı denetimi

```
# ====================================================================== 3. Fokker-Planck
baslik("3. Fokker-Planck, ters-zaman SDE'si ve olasılık akışı ODE'si (2B karışımda sayısal denetim)")


def turev_alani(fn, x, h):
    """Merkezî farklarla grad ve Laplace; fn: (n,2) -> (n,). x: (n,2)."""
    g = np.zeros_like(x)
    lap = np.zeros(len(x))
    f0 = fn(x)
    for j in range(2):
        e = np.zeros(2)
        e[j] = h
        fp, fm = fn(x + e), fn(x - e)
        g[:, j] = (fp - fm) / (2 * h)
        lap += (fp - 2 * f0 + fm) / h ** 2
    return f0, g, lap


for (nokta, t) in (([0.5, -0.3], 0.4), ([2.0, 1.5], 0.1), ([-1.5, -2.5], 0.7)):
    x = np.array([nokta])
    h = 1e-3
    dtq = 1e-6
    sol = (q_pdf(x, t + dtq)[0] - q_pdf(x, t - dtq)[0]) / (2 * dtq)             # d q / d t
    q0, gq, lapq = turev_alani(lambda y: q_pdf(y, t), x, h)
    q0, gq, lapq = q0[0], gq[0], lapq[0]
    b = beta(t)
    # Fokker-Planck (makale (35)): -div(f q) + 0,5 g^2 Laplace q ; f = -0,5 b x, g^2 = b, d = 2
    div_fq = -0.5 * b * (2 * q0 + x[0] @ gq)
    fp_sag = -div_fq + 0.5 * b * lapq
    # Olasılık akışı: -div(f~ q), f~ = f - 0,5 g^2 skor  (makale (13), (37))
    def ft_q(y):
        return (-0.5 * b * y - 0.5 * b * skor(y, t)) * q_pdf(y, t)[:, None]
    div = 0.0
    for j in range(2):
        e = np.zeros(2)
        e[j] = h
        div += (ft_q(x + e)[0, j] - ft_q(x - e)[0, j]) / (2 * h)
    pf_sag = -div
    # Ters SDE'nin ileri-s yönlü FP'si (s = T - t): div((f - g^2 skor) q) + 0,5 g^2 Laplace q = - d q / d t
    def ft_rev(y):
        return (-0.5 * b * y - b * skor(y, t)) * q_pdf(y, t)[:, None]
    div_r = 0.0
    for j in range(2):
        e = np.zeros(2)
        e[j] = h
        div_r += (ft_rev(x + e)[0, j] - ft_rev(x - e)[0, j]) / (2 * h)
    ters_sag = div_r + 0.5 * b * lapq
    print(f"x = {nokta}, t = {t}: q = {q0:.6f}")
    print(f"  d q/dt (sonlu fark)                    = {sol:.6f}")
    print(f"  Fokker-Planck sağ taraf                = {fp_sag:.6f}")
    print(f"  olasılık akışı  -div(f~ q)             = {pf_sag:.6f}")
    print(f"  ters SDE: div((f - g^2 s) q) + g^2/2 Lap q = {ters_sag:.6f}   (= - d q/dt = {-sol:.6f})")
```

#### Bölüm 4: analitik skor ve *λ*(*t*)

```
# ====================================================================== 4. skor, lambda(t)
baslik("4. Analitik skor ve sürekli zamanlı kayıp ağırlığı lambda(t)")
xs_ = np.array([[0.3, -1.2], [1.8, 2.4], [-2.0, 0.5]])
for t in (0.05, 0.5):
    sf = np.zeros_like(xs_)
    for j in range(2):
        e = np.zeros(2)
        e[j] = 1e-5
        sf[:, j] = (ln_q(xs_ + e, t) - ln_q(xs_ - e, t)) / 2e-5
    print(f"t = {t}: en büyük |analitik skor - sonlu fark| = {np.abs(skor(xs_, t) - sf).max():.2e}")
print("DSM hedefi grad ln p_0t(x_t|x_0) = -(x_t - m x_0)/v = -eps/sqrt(v);  E||hedef||^2 = d/v  (d = 2)")
print(f"{'t':>8}{'v(t)':>12}{'d/v':>12}{'MC E||hedef||^2':>18}{'lambda=v: lambda E||.||^2':>28}")
for t in (0.001, 0.01, 0.1, 0.5, 1.0):
    z = rng.standard_normal((200000, 2))
    hedef = -z / math.sqrt(v_(t))
    mc = (hedef ** 2).sum(1).mean()
    print(f"{t:8.3f}{v_(t):12.6f}{2 / v_(t):12.4f}{mc:18.4f}{v_(t) * mc:28.4f}")
print(f"lambda = 1 ile en büyük/en küçük hedef enerjisi oranı (t = 0,001 ve t = 1): {v_(1.0) / v_(0.001):.1f}")
```

#### Bölüm 5: elle örnek sayıları

```
# ====================================================================== 5. elle örnek (1B)
baslik("5. Elle örnek sayıları: 1B Gauss verisi N(1; 0,5^2), VP-SDE")
mu0, sd0 = 1.0, 0.5
t = 0.5
print(f"beta(0,5) = {beta(t):.4f};  B(0,5) = {Bint(t):.6f}")
print(f"m(0,5) = exp(-B/2) = {m_(t):.6f};  exp(-B) = {np.exp(-Bint(t)):.6f};  v(0,5) = {v_(t):.6f}")
print(f"q_t: ortalama = m mu0 = {m_(t) * mu0:.6f}; varyans = m^2 sd0^2 + v = "
      f"{m_(t) ** 2 * sd0 ** 2:.6f} + {v_(t):.6f} = {m_(t) ** 2 * sd0 ** 2 + v_(t):.6f}")
# ileri EM adımı
x, dt, z = 1.0, 0.1, 0.5
b = beta(0.5)
print(f"ileri EM adımı (t = 0,5, dt = 0,1, x = 1, z = 0,5): sürükleme = -b x/2 dt = {-0.5 * b * x * dt:.6f}; "
      f"gürültü = sqrt(b dt) z = {math.sqrt(b * dt):.6f} * 0,5 = {math.sqrt(b * dt) * z:.6f}; "
      f"x yeni = {x - 0.5 * b * x * dt + math.sqrt(b * dt) * z:.6f}")
# ters adımlar
x = 0.8
s2 = m_(t) ** 2 * sd0 ** 2 + v_(t)
sk = -(x - m_(t) * mu0) / s2
print(f"ters adım (t = 0,5, x = 0,8): q_t varyansı = {s2:.6f}; skor = -(x - m mu0)/s2 = "
      f"-({x} - {m_(t) * mu0:.6f})/{s2:.6f} = {sk:.6f}")
dt, z = 0.1, -0.4
dr = 0.5 * b * x + b * sk
print(f"  ters SDE: sürükleme = (b x/2 + b skor) dt = ({0.5 * b * x:.6f} + {b * sk:.6f}) * 0,1 = {dr * dt:.6f}; "
      f"gürültü = {math.sqrt(b * dt):.6f} * (-0,4) = {math.sqrt(b * dt) * z:.6f}; x yeni = {x + dr * dt + math.sqrt(b * dt) * z:.6f}")
drp = 0.5 * b * (x + sk)
print(f"  ODE (Euler): hız = b (x + skor)/2 = {drp:.6f}; x yeni = {x + drp * dt:.6f}")
print(f"  ODE ile SDE sürüklemesi farkı: b skor / 2 = {0.5 * b * sk:.6f} (SDE sürüklemesinin yarısı kadar fazladan skor)")
```

#### Bölüm 6: ters SDE (EM), ODE (Euler, Heun, RK45) ile örnekleme

```
# ====================================================================== 6. örnekleme
baslik("6. Örnekleme: ters VP-SDE (Euler-Maruyama) ve olasılık akışı ODE'si")
NS = 20000
ref_r = np.random.default_rng(123)
REF = q_ornek(NS, EPS, ref_r)                      # t = EPS'te tam q örneği
print(f"v(EPS = {EPS}) = {v_(EPS):.6f} (standart sapma {math.sqrt(v_(EPS)):.4f}); karşılaştırma: q_EPS'ten tam {NS} örnek")
pay0, std0, _ = olcut(REF, REF, np.random.default_rng(1))
REF2 = q_ornek(NS, EPS, np.random.default_rng(124))
_, _, w1_taban = olcut(REF2, REF, np.random.default_rng(1))
print(f"tam örnek: mod payı = {pay0:.4f} (kuram 0,7; std. hata {math.sqrt(0.21 / NS):.4f}); baskın mod std = {std0:.4f};"
      f" iki bağımsız tam örnek arası W1 (gürültü tabanı) = {w1_taban:.4f}")


def zaman_agi(N):
    return np.linspace(1.0, EPS, N + 1)


def ters_sde(x, N, r):
    ts = zaman_agi(N)
    for k in range(N):
        t, dt = ts[k], ts[k] - ts[k + 1]
        b = beta(t)
        x = x + (0.5 * b * x + b * skor(x, t)) * dt + math.sqrt(b * dt) * r.standard_normal(x.shape)
    return x


def pf_hiz(x, t):
    """Geri zamanda ilerleyen olasılık akışı: x(t - dt) = x + hiz dt; hiz = b (x + skor)/2."""
    return 0.5 * beta(t) * (x + skor(x, t))


def pf_euler(x, N):
    ts = zaman_agi(N)
    for k in range(N):
        x = x + pf_hiz(x, ts[k]) * (ts[k] - ts[k + 1])
    return x


def pf_heun(x, N):
    ts = zaman_agi(N)
    for k in range(N):
        dt = ts[k] - ts[k + 1]
        k1 = pf_hiz(x, ts[k])
        k2 = pf_hiz(x + k1 * dt, ts[k + 1])
        x = x + 0.5 * (k1 + k2) * dt
    return x


def pf_rk45(x, t_bas, t_son, rtol=1e-6, atol=1e-8):
    n = x.shape[0]
    sayac = [0]

    def f(tau, y):                       # tau = ters zaman: t = t_bas - tau
        sayac[0] += 1
        return pf_hiz(y.reshape(n, 2), t_bas - tau).ravel()

    s = solve_ivp(f, (0.0, t_bas - t_son), x.ravel(), method="RK45", rtol=rtol, atol=atol)
    return s.y[:, -1].reshape(n, 2), sayac[0]


XT = np.random.default_rng(7).standard_normal((NS, 2))            # hepsinde aynı x_T
olc_r = np.random.default_rng(1)
SONUC = {}
print(f"\n{'yöntem':<22}{'N':>6}{'ağ çağrısı':>11}{'mod payı':>10}{'mod std':>9}{'W1':>9}")
for N in (10, 25, 50, 100, 250, 1000):
    for ad, fn, cagri in (("ters SDE (EM)", lambda x, N: ters_sde(x, N, np.random.default_rng(11)), 1),
                          ("ODE Euler", pf_euler, 1), ("ODE Heun", pf_heun, 2)):
        x = fn(XT.copy(), N)
        pay, std, w1 = olcut(x, REF, np.random.default_rng(1))
        SONUC[(ad, N)] = (pay, std, w1)
        print(f"{ad:<22}{N:6d}{cagri * N:11d}{pay:10.4f}{std:9.4f}{w1:9.4f}")
x_rk, nfe = pf_rk45(XT.copy(), 1.0, EPS)
pay, std, w1 = olcut(x_rk, REF, np.random.default_rng(1))
print(f"{'ODE RK45 (rtol 1e-6)':<22}{'-':>6}{nfe:11d}{pay:10.4f}{std:9.4f}{w1:9.4f}")
x_sde = ters_sde(XT.copy(), 1000, np.random.default_rng(11))

print("\nTohum dayanıklılığı (5 tohum; her biri 20000 örnek): ortalama ± std")
tab = {"tam örnek (taban)": [], "ODE RK45": [], "ters SDE (EM, N=1000)": []}
pays = {k: [] for k in tab}
for sd in range(5):
    xt = np.random.default_rng(500 + sd).standard_normal((NS, 2))
    cand = {"tam örnek (taban)": q_ornek(NS, EPS, np.random.default_rng(600 + sd)),
            "ODE RK45": pf_rk45(xt.copy(), 1.0, EPS)[0],
            "ters SDE (EM, N=1000)": ters_sde(xt.copy(), 1000, np.random.default_rng(700 + sd))}
    for ad, xx in cand.items():
        pay_, _, w1_ = olcut(xx, REF, np.random.default_rng(1))
        tab[ad].append(w1_)
        pays[ad].append(pay_)
for ad in tab:
    print(f"  {ad:<24} W1 = {np.mean(tab[ad]):.4f} ± {np.std(tab[ad]):.4f}   mod payı = {np.mean(pays[ad]):.4f} ± {np.std(pays[ad]):.4f}")

# aynı x_T'den ODE: aynı sonuç mu? (belirleyicilik)
a1 = pf_euler(XT[:5].copy(), 100)
a2 = pf_euler(XT[:5].copy(), 100)
print(f"belirleyicilik: aynı x_T, iki ODE çalıştırması arası en büyük fark = {np.abs(a1 - a2).max():.1e}")
b1 = ters_sde(XT[:5].copy(), 100, np.random.default_rng(1))
b2 = ters_sde(XT[:5].copy(), 100, np.random.default_rng(2))
print(f"aynı x_T, iki SDE çalıştırması (farklı gürültü) arası ortalama uzaklık = {np.linalg.norm(b1 - b2, axis=1).mean():.4f}")

# yollar (şekil için)
YOL_N = 12
ts = zaman_agi(400)
x_s = XT[:YOL_N].copy()
x_o = XT[:YOL_N].copy()
rr = np.random.default_rng(5)
yol_s, yol_o = [x_s[:, 0].copy()], [x_o[:, 0].copy()]
for k in range(400):
    t, dt = ts[k], ts[k] - ts[k + 1]
    b = beta(t)
    x_s = x_s + (0.5 * b * x_s + b * skor(x_s, t)) * dt + math.sqrt(b * dt) * rr.standard_normal(x_s.shape)
    x_o = x_o + pf_hiz(x_o, t) * dt
    yol_s.append(x_s[:, 0].copy())
    yol_o.append(x_o[:, 0].copy())
np.savez(CIKTI / "0011_yollar.npz", t=ts, sde=np.array(yol_s), ode=np.array(yol_o))
```

#### Bölüm 7: ara zamanlarda marjinaller

```
# ====================================================================== 7. ara marjinaller
baslik("7. Ara zamanlarda marjinaller: SDE ve ODE aynı q_t'yi verir (birinci koordinat histogramı)")
kutu = np.linspace(-4.5, 4.5, 37)
orta = 0.5 * (kutu[1:] + kutu[:-1])
gen = kutu[1] - kutu[0]


def tv_hist(a, t):
    """Histogram ile q_t marjinali arasında toplam değişinti uzaklığı (kutu başına olasılık)."""
    h, _ = np.histogram(a, bins=kutu)
    p_emp = h / len(a)
    mt = m_(t)
    sd = math.sqrt(mt ** 2 * S0 ** 2 + v_(t))
    p_kur = sum(W[k] * np.diff(norm.cdf(kutu, mt * MU[k, 0], sd)) for k in range(2))
    return 0.5 * np.abs(p_emp - p_kur).sum()


print(f"{'t_dur':>7}{'yöntem':>16}{'ort x1':>9}{'kuram':>8}{'std x1':>9}{'kuram':>8}{'W1':>9}{'TV(x1)':>9}")
for t_dur in (0.8, 0.5, 0.2, 0.05, EPS):
    ref_t = q_ornek(NS, t_dur, np.random.default_rng(200))
    tk = m_(t_dur) * (W @ MU[:, 0])
    vk = (m_(t_dur) ** 2) * (S0 ** 2 + (W * MU[:, 0] ** 2).sum() - (W @ MU[:, 0]) ** 2) + v_(t_dur)
    # SDE: N = 1000 adım, ızgara 1 -> t_dur
    ts_ = np.linspace(1.0, t_dur, 1001)
    x = XT.copy()
    r = np.random.default_rng(31)
    for k in range(1000):
        t, dt = ts_[k], ts_[k] - ts_[k + 1]
        b = beta(t)
        x = x + (0.5 * b * x + b * skor(x, t)) * dt + math.sqrt(b * dt) * r.standard_normal(x.shape)
    xo, _ = pf_rk45(XT.copy(), 1.0, t_dur)
    for ad, xx in (("ters SDE (EM)", x), ("ODE RK45", xo)):
        _, _, w1 = olcut(xx, ref_t, np.random.default_rng(1))
        print(f"{t_dur:7.3f}{ad:>16}{xx[:, 0].mean():9.4f}{tk:8.4f}{xx[:, 0].std():9.4f}{math.sqrt(vk):8.4f}"
              f"{w1:9.4f}{tv_hist(xx[:, 0], t_dur):9.4f}")
    print(f"{t_dur:7.3f}{'tam q_t örneği':>16}{ref_t[:, 0].mean():9.4f}{tk:8.4f}{ref_t[:, 0].std():9.4f}{math.sqrt(vk):8.4f}"
          f"{'-':>9}{tv_hist(ref_t[:, 0], t_dur):9.4f}")
```

#### Bölüm 8: tahmin-düzelt örnekleyici

```
# ====================================================================== 8. tahmin-düzelt
baslik("8. Tahmin-düzelt (predictor-corrector): tahmin = ters SDE (EM), düzelt = Langevin (makale Algoritma 3 ve 5)")


def pc(x, N, r, snr, M=1):
    ts = zaman_agi(N)
    for k in range(N):
        t, dt = ts[k], ts[k] - ts[k + 1]
        b = beta(t)
        x = x + (0.5 * b * x + b * skor(x, t)) * dt + math.sqrt(b * dt) * r.standard_normal(x.shape)
        tn = ts[k + 1]
        for _ in range(M):
            g = skor(x, tn)
            z = r.standard_normal(x.shape)
            eps_ = 2 * m_(tn) ** 2 * (snr * np.linalg.norm(z, axis=1).mean() / np.linalg.norm(g, axis=1).mean()) ** 2
            x = x + eps_ * g + math.sqrt(2 * eps_) * z
    return x


print("Her satır 3 bağımsız çalıştırmanın ortalaması ± std (W1: q_EPS tam örneğine; mod payı kuramı 0,7).")
print("Ağ çağrısı sayısı (NFE): tahmin 1, düzelt 1. SNR = r (makale Algoritma 5).")
print(f"{'örnekleyici':<26}{'NFE':>6}{'mod payı':>16}{'W1':>18}")


def uc_tohum(fn):
    pays, w1s = [], []
    for sd in (0, 1, 2):
        xt = np.random.default_rng(900 + sd).standard_normal((NS, 2))
        x = fn(xt, np.random.default_rng(1000 + sd))
        pay, _, w1 = olcut(x, REF, np.random.default_rng(1))
        pays.append(pay)
        w1s.append(w1)
    return np.mean(pays), np.std(pays), np.mean(w1s), np.std(w1s)


def satir(ad, nfe, fn):
    a, b_, c, d = uc_tohum(fn)
    print(f"{ad:<26}{nfe:6d}{a:9.4f} ± {b_:.4f}{c:10.4f} ± {d:.4f}")


satir("P25 (yalnız tahmin)", 25, lambda xt, r: ters_sde(xt, 25, r))
for N in (25, 50, 100):
    satir(f"P{2 * N} (yalnız tahmin)", 2 * N, lambda xt, r, N=N: ters_sde(xt, 2 * N, r))
    for snr in (0.05, 0.10, 0.16):
        satir(f"PC{N} (r = {snr:.2f})", 2 * N, lambda xt, r, N=N, snr=snr: pc(xt, N, r, snr))
```

#### Bölüm 9: ODE ile tam olabilirlik, Hutchinson ve şekiller

```
# ====================================================================== 9. tam olabilirlik
baslik("9. ODE ile tam olabilirlik: ln p_eps(x) = ln p_T(x(T)) + integral div f~ dt  (makale (38)-(40))")


def f_tilde(x, t):
    return -0.5 * beta(t) * x - 0.5 * beta(t) * skor(x, t)


def div_ft(x, t, h=1e-5):
    d = np.zeros(len(x))
    for j in range(2):
        e = np.zeros(2)
        e[j] = h
        d += (f_tilde(x + e, t)[:, j] - f_tilde(x - e, t)[:, j]) / (2 * h)
    return d


TEST = np.array([[-2.0, -2.0], [2.0, 2.0], [0.0, 0.0], [3.0, 0.0], [-1.0, 1.0], [2.5, 2.2]])
n_t = len(TEST)


def sag(t, y):
    x = y[:2 * n_t].reshape(n_t, 2)
    return np.concatenate([f_tilde(x, t).ravel(), div_ft(x, t)])


s = solve_ivp(sag, (EPS, 1.0), np.concatenate([TEST.ravel(), np.zeros(n_t)]), method="RK45", rtol=1e-9, atol=1e-11)
xT = s.y[:2 * n_t, -1].reshape(n_t, 2)
ell = s.y[2 * n_t:, -1]
tam = ln_q(TEST, EPS)
ode_n = ln_p_T_normal(xT) + ell
ode_q = ln_q(xT, 1.0) + ell
print(f"RK45 değerlendirme sayısı = {s.nfev}")
print(f"{'x':>16}{'tam ln q_eps':>14}{'ODE (önsel N(0,I))':>20}{'fark':>10}{'ODE (önsel q_T)':>18}{'fark':>11}")
for i in range(n_t):
    print(f"{str(TEST[i].tolist()):>16}{tam[i]:14.6f}{ode_n[i]:20.6f}{ode_n[i] - tam[i]:10.6f}{ode_q[i]:18.6f}"
          f"{ode_q[i] - tam[i]:11.2e}")
print(f"en büyük |fark|: önsel N(0,I) = {np.abs(ode_n - tam).max():.6f}; önsel q_T = {np.abs(ode_q - tam).max():.2e}")

# Hutchinson (makale (40)): epsilon^T J epsilon, J tek bir ileri-fark JVP ile
x = np.array([[0.5, -0.3]])
t = 0.4
tam_div = div_ft(x, t)[0]
print(f"\nHutchinson iz kestirimi, x = [0,5; -0,3], t = 0,4: tam diverjans = {tam_div:.6f}")
print(f"{'K (sonda sayısı)':>18}{'ortalama':>12}{'std (2000 tekrar)':>20}")
rh = np.random.default_rng(3)
hh = 1e-5
for K in (1, 10, 100, 1000):
    est = []
    for _ in range(2000):
        e = rh.choice([-1.0, 1.0], size=(K, 2))
        jvp = (f_tilde(x + hh * e, t) - f_tilde(x - hh * e, t)) / (2 * hh)           # (K, 2): J e
        est.append(np.mean((e * jvp).sum(1)))
    print(f"{K:18d}{np.mean(est):12.6f}{np.std(est):20.6f}")

# ====================================================================== şekiller
baslik("Şekiller")
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
a_ = np.linspace(-4.5, 4.5, 400)
for i, (ad, xx) in enumerate((("tam veri q_EPS", REF), ("ters SDE (EM, N=1000)", x_sde), ("ODE (RK45)", x_rk))):
    ax[i].hist(xx[:, 0], bins=kutu, density=True, color="#8fb4d9", edgecolor="white")
    ax[i].plot(a_, marj_pdf(a_, EPS), "k-", lw=1.2, label="kuram q_EPS")
    ax[i].set_title(ad)
    ax[i].set_xlabel("x1")
    ax[i].legend()
fig.tight_layout()
fig.savefig(CIKTI / "0011_marjinal.png", dpi=130)
plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.8))
Ns = [10, 25, 50, 100, 250, 1000]
for ad in ("ters SDE (EM)", "ODE Euler", "ODE Heun"):
    ax[0].loglog(Ns, [SONUC[(ad, N)][2] for N in Ns], "o-", label=ad)
ax[0].axhline(w1_taban, color="gray", ls=":", label="gürültü tabanı")
ax[0].set_xlabel("adım sayısı N")
ax[0].set_ylabel("dilimli W1")
ax[0].legend()
for ad in ("ters SDE (EM)", "ODE Euler", "ODE Heun"):
    ax[1].plot(Ns, [SONUC[(ad, N)][0] for N in Ns], "o-", label=ad)
ax[1].axhline(0.7, color="k", ls=":")
ax[1].set_xscale("log")
ax[1].set_xlabel("adım sayısı N")
ax[1].set_ylabel("mod payı (kuram 0,7)")
fig.tight_layout()
fig.savefig(CIKTI / "0011_adim_hatasi.png", dpi=130)
plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.8), sharey=True)
y = np.load(CIKTI / "0011_yollar.npz")
for i, (ad, key) in enumerate((("ters SDE: yollar kırık", "sde"), ("olasılık akışı ODE: yollar düzgün", "ode"))):
    ax[i].plot(y["t"], y[key], lw=0.8)
    ax[i].set_title(ad)
    ax[i].set_xlabel("t (soldan sağa: 1 -> EPS)")
    ax[i].invert_xaxis()
ax[0].set_ylabel("x1")
fig.tight_layout()
fig.savefig(CIKTI / "0011_yollar.png", dpi=130)
plt.close(fig)

print("şekiller: 0011_marjinal.png, 0011_adim_hatasi.png, 0011_yollar.png")
print(f"toplam süre: {time.time() - T0:.1f} sn")
```

#### Çalıştırma çıktısı

Aşağıdaki blok `asama-6/kod/cikti/0011_cikti.txt` dosyasının tamamıdır (süre satırı dahil). Komut: `asama-5/.venv-gpu/Scripts/python.exe -X utf8 asama-6/kod/0011_sde_olasilik_akisi.py > asama-6/kod/cikti/0011_cikti.txt`. Kodun çıktısı ondalık nokta kullanır; metinde virgül yazılır.

```
======================================================================
1. DDPM zinciri ve VP-SDE geçiş çekirdeği (makale (22)-(25), (33))
======================================================================
Ders 0009 takvimi (T = 1000) ile VP-SDE (beta_min = 0,1; beta_max = 20) karşılaştırması
    i   t=i/N  sqrt(abar_i)        m(t)    1-abar_i        v(t)  sum beta_j      B(t)
    1   0.001      0.999950    0.999945    0.000100    0.000110     0.00010   0.00011
  100   0.100      0.947110    0.946722    0.102982    0.103718     0.10860   0.10950
  250   0.250      0.723937    0.723657    0.475915    0.476320     0.64501   0.64687
  500   0.500      0.280334    0.281183    0.921413    0.920936     2.53501   2.53750
  750   0.750      0.057884    0.058664    0.996649    0.996559     5.67001   5.67188
 1000   1.000      0.006353    0.006572    0.999960    0.999957    10.05000  10.05000
en büyük |sqrt(abar_i) - m(t_i)| = 0.000993
en büyük |(1-abar_i) - v(t_i)|   = 0.000811
N -> sonsuz: beta_i = barbeta_i / N, barbeta_i = 0,1 + (i-1)/(N-1) (20 - 0,1)  (makale (23))
       N   maks|sqrt(abar_i)-m(t_i)|   maks|(1-abar_i)-v(t_i)|
     100                    0.010245                  0.008343
    1000                    0.000993                  0.000811
   10000                    0.000099                  0.000081
  100000                    0.000010                  0.000008

======================================================================
2. İleri SDE: Euler-Maruyama momentleri; VP varyansı korur, VE patlatır
======================================================================
Veri tek nokta x0 = 2 (varyans 0). t = 0,5 için kapalı biçim: ortalama m(t) x0, varyans v(t)
  kapalı biçim: ortalama = 0.562366, varyans = 0.920936
     N   EM ortalama   EM varyans   |ort hata|   |var hata|
    10      0.574123     1.016490     0.011757     0.095553
    20      0.567834     0.967675     0.005469     0.046738
    50      0.564461     0.939348     0.002096     0.018412
   100      0.563399     0.930093     0.001033     0.009157
  1000      0.562468     0.921847     0.000102     0.000911
 10000      0.562376     0.921027     0.000010     0.000091
Monte Carlo (N = 1000, 400000 yol): ortalama = 0.5640 (özyineleme 0.5625); varyans = 0.9256 (özyineleme 0.9218)

VP varyansı (makale (26)): Sigma(t) = 1 + exp(-B(t)) (Sigma(0) - 1)
 veri varyansı     t=0,1     t=0,5       t=1
          0.00    0.1037    0.9209    1.0000
          0.25    0.3278    0.9407    1.0000
          1.00    1.0000    1.0000    1.0000
          4.00    3.6888    1.2372    1.0001
  Euler-Maruyama özyinelemesi (N = 1000), veri varyansı 0,25, t = 0,5:  0.9416

VE-SDE (makale (30)): sigma(t) = 0.01 (50.0/0.01)^t; g^2 = 2 ln(5000) sigma^2(t)
     t  sigma^2(t) - sigma_min^2   EM varyans (N=1000)  EM varyans (N=100)
  0.25                    0.0070                0.0070              0.0068
  0.50                    0.4999                0.4978              0.4789
  0.75                   35.3552               35.1299             33.1449
  1.00                 2499.9999             2478.7674           2293.1124

======================================================================
3. Fokker-Planck, ters-zaman SDE'si ve olasılık akışı ODE'si (2B karışımda sayısal denetim)
======================================================================
x = [0.5, -0.3], t = 0.4: q = 0.067531
  d q/dt (sonlu fark)                    = 0.467371
  Fokker-Planck sağ taraf                = 0.467371
  olasılık akışı  -div(f~ q)             = 0.467371
  ters SDE: div((f - g^2 s) q) + g^2/2 Lap q = -0.467371   (= - d q/dt = -0.467371)
x = [2.0, 1.5], t = 0.1: q = 0.263788
  d q/dt (sonlu fark)                    = -0.387249
  Fokker-Planck sağ taraf                = -0.387249
  olasılık akışı  -div(f~ q)             = -0.387249
  ters SDE: div((f - g^2 s) q) + g^2/2 Lap q = 0.387248   (= - d q/dt = 0.387249)
x = [-1.5, -2.5], t = 0.7: q = 0.002052
  d q/dt (sonlu fark)                    = -0.001128
  Fokker-Planck sağ taraf                = -0.001128
  olasılık akışı  -div(f~ q)             = -0.001128
  ters SDE: div((f - g^2 s) q) + g^2/2 Lap q = 0.001128   (= - d q/dt = 0.001128)

======================================================================
4. Analitik skor ve sürekli zamanlı kayıp ağırlığı lambda(t)
======================================================================
t = 0.05: en büyük |analitik skor - sonlu fark| = 1.69e-10
t = 0.5: en büyük |analitik skor - sonlu fark| = 6.36e-11
DSM hedefi grad ln p_0t(x_t|x_0) = -(x_t - m x_0)/v = -eps/sqrt(v);  E||hedef||^2 = d/v  (d = 2)
       t        v(t)         d/v   MC E||hedef||^2   lambda=v: lambda E||.||^2
   0.001    0.000110  18191.0864        18166.9462                      1.9973
   0.010    0.001993   1003.5066         1003.7603                      2.0005
   0.100    0.103718     19.2831           19.3124                      2.0030
   0.500    0.920936      2.1717            2.1724                      2.0006
   1.000    0.999957      2.0001            1.9924                      1.9923
lambda = 1 ile en büyük/en küçük hedef enerjisi oranı (t = 0,001 ve t = 1): 9095.2

======================================================================
5. Elle örnek sayıları: 1B Gauss verisi N(1; 0,5^2), VP-SDE
======================================================================
beta(0,5) = 10.0500;  B(0,5) = 2.537500
m(0,5) = exp(-B/2) = 0.281183;  exp(-B) = 0.079064;  v(0,5) = 0.920936
q_t: ortalama = m mu0 = 0.281183; varyans = m^2 sd0^2 + v = 0.019766 + 0.920936 = 0.940702
ileri EM adımı (t = 0,5, dt = 0,1, x = 1, z = 0,5): sürükleme = -b x/2 dt = -0.502500; gürültü = sqrt(b dt) z = 1.002497 * 0,5 = 0.501248; x yeni = 0.998748
ters adım (t = 0,5, x = 0,8): q_t varyansı = 0.940702; skor = -(x - m mu0)/s2 = -(0.8 - 0.281183)/0.940702 = -0.551521
  ters SDE: sürükleme = (b x/2 + b skor) dt = (4.020000 + -5.542787) * 0,1 = -0.152279; gürültü = 1.002497 * (-0,4) = -0.400999; x yeni = 0.246722
  ODE (Euler): hız = b (x + skor)/2 = 1.248606; x yeni = 0.924861
  ODE ile SDE sürüklemesi farkı: b skor / 2 = -2.771394 (SDE sürüklemesinin yarısı kadar fazladan skor)

======================================================================
6. Örnekleme: ters VP-SDE (Euler-Maruyama) ve olasılık akışı ODE'si
======================================================================
v(EPS = 0.001) = 0.000110 (standart sapma 0.0105); karşılaştırma: q_EPS'ten tam 20000 örnek
tam örnek: mod payı = 0.6988 (kuram 0,7; std. hata 0.0032); baskın mod std = 0.4990; iki bağımsız tam örnek arası W1 (gürültü tabanı) = 0.0102

yöntem                     N ağ çağrısı  mod payı  mod std       W1
ters SDE (EM)             10         10    0.6788   0.5754   0.1527
ODE Euler                 10         10    0.6832   0.5200   0.0624
ODE Heun                  10         20    0.6947   0.5152   0.0374
ters SDE (EM)             25         25    0.6969   0.5234   0.0424
ODE Euler                 25         25    0.6905   0.5031   0.0329
ODE Heun                  25         50    0.6949   0.5015   0.0224
ters SDE (EM)             50         50    0.7044   0.5083   0.0371
ODE Euler                 50         50    0.6927   0.5000   0.0247
ODE Heun                  50        100    0.6949   0.4991   0.0209
ters SDE (EM)            100        100    0.6979   0.5036   0.0126
ODE Euler                100        100    0.6938   0.4988   0.0221
ODE Heun                 100        200    0.6949   0.4984   0.0206
ters SDE (EM)            250        250    0.7025   0.5056   0.0194
ODE Euler                250        250    0.6945   0.4984   0.0211
ODE Heun                 250        500    0.6949   0.4982   0.0205
ters SDE (EM)           1000       1000    0.7031   0.5016   0.0162
ODE Euler               1000       1000    0.6949   0.4985   0.0205
ODE Heun                1000       2000    0.6949   0.4981   0.0204
ODE RK45 (rtol 1e-6)       -        200    0.6949   0.4981   0.0204

Tohum dayanıklılığı (5 tohum; her biri 20000 örnek): ortalama ± std
  tam örnek (taban)        W1 = 0.0127 ± 0.0046   mod payı = 0.7000 ± 0.0023
  ODE RK45                 W1 = 0.0138 ± 0.0037   mod payı = 0.6976 ± 0.0018
  ters SDE (EM, N=1000)    W1 = 0.0157 ± 0.0047   mod payı = 0.7005 ± 0.0026
belirleyicilik: aynı x_T, iki ODE çalıştırması arası en büyük fark = 0.0e+00
aynı x_T, iki SDE çalıştırması (farklı gürültü) arası ortalama uzaklık = 3.5098

======================================================================
7. Ara zamanlarda marjinaller: SDE ve ODE aynı q_t'yi verir (birinci koordinat histogramı)
======================================================================
  t_dur          yöntem   ort x1   kuram   std x1   kuram       W1   TV(x1)
  0.800   ters SDE (EM)   0.0296  0.0318   1.0058  1.0021   0.0112   0.0127
  0.800        ODE RK45   0.0159  0.0318   0.9996  1.0021   0.0134   0.0157
  0.800  tam q_t örneği   0.0328  0.0318   1.0002  1.0021        -   0.0154
  0.500   ters SDE (EM)   0.2297  0.2249   1.1000  1.0983   0.0112   0.0107
  0.500        ODE RK45   0.2065  0.2249   1.0971  1.0983   0.0150   0.0137
  0.500  tam q_t örneği   0.2263  0.2249   1.1013  1.0983        -   0.0115
  0.200   ters SDE (EM)   0.6559  0.6491   1.6496  1.6487   0.0129   0.0125
  0.200        ODE RK45   0.6228  0.6491   1.6532  1.6487   0.0215   0.0140
  0.200  tam q_t örneği   0.6511  0.6491   1.6563  1.6487        -   0.0125
  0.050   ters SDE (EM)   0.7938  0.7881   1.8808  1.8797   0.0117   0.0115
  0.050        ODE RK45   0.7609  0.7881   1.8864  1.8797   0.0221   0.0139
  0.050  tam q_t örneği   0.7900  0.7881   1.8848  1.8797        -   0.0140
  0.001   ters SDE (EM)   0.8016  0.8000   1.9024  1.8999   0.0100   0.0133
  0.001        ODE RK45   0.7728  0.8000   1.9069  1.8999   0.0224   0.0133
  0.001  tam q_t örneği   0.8017  0.8000   1.9035  1.8999        -   0.0143

======================================================================
8. Tahmin-düzelt (predictor-corrector): tahmin = ters SDE (EM), düzelt = Langevin (makale Algoritma 3 ve 5)
======================================================================
Her satır 3 bağımsız çalıştırmanın ortalaması ± std (W1: q_EPS tam örneğine; mod payı kuramı 0,7).
Ağ çağrısı sayısı (NFE): tahmin 1, düzelt 1. SNR = r (makale Algoritma 5).
örnekleyici                  NFE        mod payı                W1
P25 (yalnız tahmin)           25   0.6958 ± 0.0016    0.0435 ± 0.0040
P50 (yalnız tahmin)           50   0.6990 ± 0.0046    0.0293 ± 0.0050
PC25 (r = 0.05)               50   0.6984 ± 0.0047    0.0464 ± 0.0052
PC25 (r = 0.10)               50   0.6978 ± 0.0051    0.0468 ± 0.0049
PC25 (r = 0.16)               50   0.6974 ± 0.0055    0.0470 ± 0.0048
P100 (yalnız tahmin)         100   0.7010 ± 0.0015    0.0164 ± 0.0035
PC50 (r = 0.05)              100   0.7018 ± 0.0021    0.0275 ± 0.0044
PC50 (r = 0.10)              100   0.7012 ± 0.0019    0.0259 ± 0.0027
PC50 (r = 0.16)              100   0.7004 ± 0.0019    0.0230 ± 0.0017
P200 (yalnız tahmin)         200   0.6977 ± 0.0019    0.0130 ± 0.0040
PC100 (r = 0.05)             200   0.6996 ± 0.0012    0.0159 ± 0.0035
PC100 (r = 0.10)             200   0.6992 ± 0.0016    0.0146 ± 0.0010
PC100 (r = 0.16)             200   0.6998 ± 0.0019    0.0154 ± 0.0005

======================================================================
9. ODE ile tam olabilirlik: ln p_eps(x) = ln p_T(x(T)) + integral div f~ dt  (makale (38)-(40))
======================================================================
RK45 değerlendirme sayısı = 770
               x  tam ln q_eps  ODE (önsel N(0,I))      fark   ODE (önsel q_T)       fark
    [-2.0, -2.0]     -1.655885           -1.648229  0.007656         -1.655885  -1.78e-10
      [2.0, 2.0]     -0.808587           -0.811389 -0.002802         -0.808587   1.07e-10
      [0.0, 0.0]    -16.444878          -16.440928  0.003950        -16.444878   1.18e-08
      [3.0, 0.0]    -10.804851          -10.801728  0.003122        -10.804851  -1.12e-10
     [-1.0, 1.0]    -20.443559          -20.439480  0.004080        -20.443559   1.17e-08
      [2.5, 2.2]     -1.388704           -1.397819 -0.009115         -1.388704  -2.01e-10
en büyük |fark|: önsel N(0,I) = 0.009115; önsel q_T = 1.18e-08

Hutchinson iz kestirimi, x = [0,5; -0,3], t = 0,4: tam diverjans = -4.569805
  K (sonda sayısı)    ortalama   std (2000 tekrar)
                 1   -4.617445            5.954782
                10   -4.590648            1.919384
               100   -4.568316            0.595989
              1000   -4.569102            0.190993

======================================================================
Şekiller
======================================================================
şekiller: 0011_marjinal.png, 0011_adim_hatasi.png, 0011_yollar.png
toplam süre: 124.6 sn
```

![Birinci koordinatın histogramı: tam q_eps örneği, ters SDE örneği ve ODE örneği; kuramsal yoğunluk çizgisiyle](gorsel/k2-sek-03.png)

*Şekil 3. *t* = *ε* = 10⁻³'te *x*₁ marjinali, 20 000 örnek. Soldan sağa: tam örnek, ters SDE (EM, *N* = 1000), olasılık akışı ODE'si (RK45). Siyah çizgi kuramsal marjinal `q_ε` (iki Gauss karışımı). Üç histogram da çizgiyi izler; kutu başına toplam değişinti uzaklığı 0,01 mertebesindedir (çıktı bölüm 7).*

![Adım sayısına göre dilimli Wasserstein-1 uzaklığı ve mod payı: ters SDE, ODE Euler, ODE Heun](gorsel/k2-sek-04.png)

*Şekil 4. Adım sayısı *N*'e göre dilimli W1 (sol, log-log) ve mod payı (sağ; kuram 0,7). Ters SDE (EM) *N* = 10'da 0,1527 ile açık fark yapar; ODE Euler 0,0624, Heun 0,0374. *N* ≥ 50 için ODE eğrileri yataydır (yaklaşık 0,02): bu, tek bir `x_T` kümesinin örnekleme gürültüsüdür, çözücü hatası değil (5 tohumla ortalama 0,0138 ± 0,0037; çıktı bölüm 6).*

#### Çıktıyı oku

- **Bölüm 1: DDPM → VP-SDE.** Ders 6.2, Konu 4 takvimi ile VP-SDE arasındaki en büyük fark 0,000993 (*N* = 1000). *N*'i on kat artırınca fark on kat azalır (0,010245; 0,000993; 0,000099; 0,000010). *O*(1/*N*) beklentisi tutar.
- **Bölüm 2: EM momentleri ve VP/VE.** *x*₀ = 2 için *t* = 0,5 varyansı kapalı biçimde 0,920936; EM: *N* = 10: 1,016490; *N* = 100: 0,930093; *N* = 1000: 0,921847. Hata *N* ile doğru orantılı küçülür (birinci mertebe). Monte Carlo (400 000 yol) özyinelemeyi doğrular (0,9256 ve 0,9218; fark Monte Carlo hatası düzeyinde). VP varyansı: veri varyansı 0,25 için *t* = 0,5'te 0,9407; 4 için 1,2372; 1 için 1,0000 (korunur). VE: *t* = 1'de *σ*² − *σ*ₘᵢₙ² = 2499,9999; EM *N* = 1000: 2478,77; *N* = 100: 2293,11. VE varyansı patlar ve EM adımları ince olmalıdır.
- **Bölüm 3: Fokker-Planck.** Üç noktada ∂ₜ*q*, (35)'in sağ tarafı ve −∇·(*f̃q*) 6 basamak aynıdır. Ters SDE'nin ters yönlü Fokker-Planck'u −∂ₜ*q*'ya eşittir (0,387248 ile 0,387249: yuvarlama).
- **Bölüm 4: skor ve *λ*.** Analitik skor sonlu fark ile 10⁻¹⁰ içinde uyuşur. *λ* = *v* ile λ 𝔼‖·‖2 ≈ *d* = 2 her *t*'de.
- **Bölüm 5: elle sayılar.** Çıktının bölüm 5'i, "Elle örnek" bölümündeki A, C, D adımlarının satır satır doğrulamasıdır.
- **Bölüm 6: örnekleme.** Tam örnekte mod payı 0,6988 (kuram 0,7; std. hata 0,0032); iki bağımsız tam örnek arasındaki W1 0,0102 (gürültü tabanı). *N* = 10'da ters SDE W1 = 0,1527, ODE Euler 0,0624, ODE Heun 0,0374. *N* = 100'de SDE 0,0126, ODE Euler 0,0221. Büyük *N*'de ODE W1'i yaklaşık 0,02 düzeyinde yataylaşır ve SDE'den yüksek görünür; 5 tohumla bakınca (tam örnek 0,0127 ± 0,0046, ODE 0,0138 ± 0,0037, SDE 0,0157 ± 0,0047) fark gürültü içindedir. Tek tohumlu bir tabloya dayanarak "SDE daha iyi" ya da "ODE daha iyi" denmez. RK45 (rtol 10⁻⁶) 200 fonksiyon çağrısı kullandı ve sabit adımlı *N* = 1000 ile aynı sonuca vardı (mod payı 0,6949, W1 0,0204). Belirleyicilik: aynı `x_T` ile iki ODE çalıştırması arasındaki fark 0,0; iki SDE çalıştırmasında ortalama uzaklık 3,51.
- **Bölüm 7: marjinaller.** *t* = 0,8, 0,5, 0,2, 0,05, 0,001'de standart sapmalar üç yöntemde de kuramla 0,01 içinde uyuşur (örneğin *t* = 0,5: ters SDE 1,1000; ODE 1,0971; tam örnek 1,1013; kuram 1,0983). W1 0,010-0,022; kutu başına TV 0,011-0,016. Ters SDE ortalamaları kuramdan en çok 0,0068 sapar (standart hata 0,007-0,013). ODE ortalamaları kuramdan 0,016-0,027 aşağıdadır: bu, standart hatanın (0,007-0,013) yaklaşık iki katıdır ve beş zamanda aynı yöndedir. Beş zaman aynı `x_T` kümesinden geldiği için tek bir ortak kayma olması olasıdır; bunu doğrudan sınamadım. 5 tohumlu ölçümde ODE mod payı 0,6976 ± 0,0018 ve W1 tam örnekle aynı düzeydedir (bölüm 6).
- **Bölüm 8: tahmin-düzelt.** *P*₂₅ W1 = 0,0435; *P*₅₀ 0,0293; *P*₁₀₀ 0,0164; *P*₂₀₀ 0,0130. Aynı ağ çağrısı sayısında (NFE) PC düzeltici ile: NFE = 50'de PC25 0,046-0,047 (*P*₅₀ 0,0293'ten kötü); NFE = 100'de PC50 0,023-0,028 (*P*₁₀₀ 0,0164'ten kötü); NFE = 200'de PC100 0,0146-0,0159 (*P*₂₀₀ 0,0130'dan biraz kötü, std ≈ 0,004 içinde). Bu oyuncak problemde düzeltici adım, adım sayısını ikiye katlamaktan iyi değil. Makale VP'de düzeltici kazancının küçük olduğunu söyler (§4.2 sonu ve Ek H); sonuç bununla uyumludur, ama başka SNR ve *M* için ölçülmedi.
- **Bölüm 9: olabilirlik.** Önsel 𝒩(0, *I*) alınınca ODE'den `ln p_ε` tam değerden en çok 0,009115 sapar (önsel uyumsuzluğu: *p*₁ tam 𝒩(0, *I*) değil). Önsel olarak analitik *q*₁ verilince fark 10⁻⁸ ve altına iner: ODE integrali tam ln *p*'yi verir. Hutchinson: tam diverjans −4,569805; *K* = 1 için kestirimin std'si 5,95; *K* = 10: 1,92; *K* = 100: 0,596; *K* = 1000: 0,191; hepsi yansız (ortalamalar −4,62 ile −4,57).

### Sık yapılan hatalar

**Hata 1: VP'nin her veri için varyansı koruduğunu sanmak.** Belirti: veri varyansı 1 değilken "*x*ₜ'nin varyansı hep 1" varsaymak ve önseli yanlış seçmek. Neden: (26) Σ(*t*) = *I* + *e*⁻ᴮ(Σ(0) − *I*) der; korunma yalnız Σ(0) = *I* için geçerlidir. Çıktıda *t* = 0,5 için veri varyansı 0,25 ise 0,9407; 4 ise 1,2372; 1 ise 1,0000. Düzeltme: veriyi birim varyansa ölçekle (Ders 6.2, Konu 4'teki [−1, 1] ölçeklemesi) ya da önselin *t* = *T*'deki gerçek varyansına bak; *B*(*T*) büyükse sapma *e*⁻ᴮ⁽ᵀ⁾'dir (burada *B*(1) = 10,05, *e*⁻ᴮ = 4,3×10⁻⁵).

**Hata 2: ODE'de skor katsayısını SDE ile karıştırmak.** Belirti: ters SDE'den gürültüyü silip "ODE" yapmak. Neden: ODE'nin skor katsayısı (1/2)*g*², SDE'ninki *g*²'dir; gürültüyü atmak aynı marjinalleri vermez. Elle örnek D'de: doğru ODE adımı 0,8 → 0,924861; gürültüsü sıfır SDE adımı (*z* = 0) 0,8 − 0,152279 = 0,647721 verir. Düzeltme: (13)'ü kullan: *f* − (1/2)*g*²∇ln *p*ₜ. Zaman yönü de sık hatadır: *t* azalırken *x* için *x* + hız·Δ*t*, yani işaret ters (hız *f* − (1/2)*g*²*s*'in −1 katı).

**Hata 3: Tek tohumla yöntem karşılaştırmak.** Belirti: "ODE W1'i 0,0204, SDE 0,0126, SDE daha iyi". Neden: ODE hep aynı `x_T` kümesini dönüştürür; o kümenin örnekleme gürültüsü (mod payı 0,6949 yerine 0,7) bütün *N* için sabit bir taban oluşturur. 5 tohumda ODE 0,0138 ± 0,0037, SDE 0,0157 ± 0,0047, tam örnek 0,0127 ± 0,0046: üçü gürültü içinde. Düzeltme: birkaç tohum ve bağımsız tam örnekler arasındaki W1'i taban olarak ver. Gürültü tabanı altındaki farkı yorumlama.

**Hata 4: t = 0'a kadar gitmek ya da λ = 1 kullanmak.** Belirti: *t* → 0'da skor ve hedef patlar, eğitim küçük *t*'ye tutulur, örnekleme sonunda kararsızlık. Neden: *v*(*t*) → 0 ve hedef enerjisi *d*/*v*. Çıktıda *t* = 0,001'de 18 191, *t* = 1'de 2; oran yaklaşık 9095. Düzeltme: örneklemeyi *ε* = 10⁻³'te bitir (makale Ek C); eğitimde *λ* = *v*(*t*) kullan; ağ çıktısını *ε* olarak parametrele (`s = −ε_θ/√v`). *ε*'ta kalan gürültü √(*v*(*ε*)) = 0,0105'tir; makale son adımda Tweedie ile gürültü gidermeyi önerir (Ek G, "Denoising"). Bu derste karşılaştırma hedefi bu yüzden `q_ε`'dir, *p*₀ değil.

**Hata 5: Düzelticinin her zaman iyileştirdiğini sanmak.** Belirti: "PC daha iyi, her zaman kullan". Neden: düzeltici adım bir ağ çağrısıdır (NFE iki katı). Çıktı bölüm 8: PC50, NFE = 100'de W1 0,023-0,028, *P*₁₀₀ ise 0,0164. Düzeltme: PC'yi aynı NFE'li yalnız tahmin ile karşılaştır; SNR *r* taraması yap. Makale VP'de düzeltici kazancını küçük bulur (Ek H) ve deneylerinde kullanmaz.

**Hata 6: Olabilirlikte önsel uyumsuzluğunu ve izi gözden kaçırmak.** Belirti: ODE ile hesaplanan ln *p* tam değerden 0,01 sapıyor ve "ODE yanlış" deniyor. Neden: (39) `ln p_T (x(T))` için gerçek `p_T`'yi ister; 𝒩(0, *I*) koymak küçük de olsa bir yaklaşıktır (çıktı: 0,009115). Ayrıca tek sondalı Hutchinson'un std'si 5,95'tir (ortalama −4,57); *K* küçük tutulursa log-olabilirlik gürültülü çıkar. Düzeltme: önseli `p_T` ile uyumlu seç; *K* arttır (std ∝ 1/√*K*); mümkünse tam diverjansı (düşük *d*) karşılaştırma için hesapla.

**Hata 7: Büyük βΔt ile Euler-Maruyama.** Belirti: az adımda örnekler yayılır, modlar şişer. Neden: EM birinci mertebedir ve *β* Δ*t* küçük olmalıdır. *N* = 10'da *β*Δ*t* 2'ye çıkar; ileri varyans 1,0165 (doğrusu 0,9209); örneklemede W1 0,1527 ve mod std 0,5754 (kuram 0,5). Düzeltme: *β*(*t*)Δ*t* ≪ 1 olacak kadar adım, ya da ODE ve yüksek mertebe çözücüler (Konu 3-4). *N* = 25'te ODE Euler W1 0,0329, SDE 0,0424.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** VP-SDE (*β*(*t*) = 0,1 + 19,9*t*) ile veri varyansı 4 olan bir dağılım gürültülenir. *t* = 0,5 için *x*ₜ'nin varyansı (`e^(−B(0,5)) = 0,079064`) nedir?

a) 1,0000 (VP varyansı hep korur)

b) 0,9209 (yalnız 1 − *e*⁻ᴮ)

c) 1,2372

d) 0,3163 (4 *e*⁻ᴮ)

**Soru 2.** *t* = 0,5, *x* = 0,8, skor −0,551521, *β* = 10,05, Δ*t* = 0,1. Olasılık akışı ODE'sinin geri zamanda bir Euler adımından sonra *x* kaçtır?

a) 0,9249

b) 0,6477

c) 0,6751

d) 0,2467

**Soru 3.** Aynı `x_T` ile ters SDE ve olasılık akışı ODE'si çalıştırılır. Hangisi doğrudur?

a) Her `x_T` için ikisi aynı *x*₀'ı verir

b) ODE aynı `x_T`'den hep aynı *x*₀'ı verir; her *t*'de ikisinin marjinali de *p*ₜ'dir; tek tek yollar farklıdır

c) ODE, SDE'den farklı bir marjinal dağılımı örnekler; yalnız *t* = 0'da eşleşir

d) ODE yalnız VE SDE'ye karşılık gelir; VP için tanımlı değildir

**Soru 4.** VP-SDE'nin ileri Euler-Maruyama ile *t* = 0,5 varyans hatası *N* = 100 adımda 0,009157, *N* = 1000 adımda 0,000911'dir. Hatanın *N*'e bağımlılığı nedir?

a) ∝ 1/√*N*

b) ∝ 1/*N*²

c) *N*'den bağımsız; tabanda gürültü var

d) ∝ 1/*N*: birinci mertebe

**Soru 5.** Hutchinson iz kestiriminde *K* = 1 için standart sapma 5,95 ölçüldü (tam iz −4,57). *K* = 1000 için yaklaşık standart sapma ne olur?

a) 0,060

b) 0,19

c) 0,60

d) 5,95 (*K*'den bağımsız)

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

### Kendin yap

1. **Sabit *β* ile VP çekirdeği.** *β*(*t*) = 2 (sabit). *B*(*t*), *m*(*t*), *v*(*t*) ifadelerini yaz. *t* = 1 için tek nokta *x*₀ = 3 verisinin ortalama ve varyansını; veri varyansı 0,25 için *x*₁'in varyansını hesapla. **Cevap:**  *B* = 2*t*; *m* = *e*⁻ᵗ; *v* = 1 − *e*⁻²ᵗ. *t* = 1: *m* = 0,367879, ortalama 3*m* = 1,103638, varyans *v* = 1 − *e*⁻² = 0,864665. Veri varyansı 0,25: (26) ile 1 + *e*⁻²(0,25 − 1) = 1 − 0,75·0,135335 = 0,898499. Aynı sonuç *m*²*s*₀² + *v* = 0,135335·0,25 + 0,864665 = 0,898499'dır. Bu *β* için *t* → ∞'da varyans 1'e iner; *t* = 1'de hâlâ *e*⁻² = 0,135 kadar sapma vardır: gerçek takvimde *B*(1) = 10,05 bu sapmayı 4,3×10⁻⁵'e indirir.
2. **Gauss verisinde ODE haritası.** Veri 𝒩(0, 0,25), VP (*β* = 0,1 + 19,9*t*). *x*(0) = 0,4 başlangıcının olasılık akışı ODE'siyle *t* = 0,5'te nereye gittiğini kapalı biçimde bul. (İpucu: (13)'ten *f̃* = −(1/2)*βx*(1 − 1/*σ*ₜ²).) **Cevap:**  *σ*ₜ² = 1 + *e*⁻ᴮ(*s*₀² − 1) ve (*d*/*dt*)*e*⁻ᴮ = −*βe*⁻ᴮ olduğundan *dσ*ₜ²/*dt* = *β*(1 − *σ*ₜ²). Buradan *d* ln *σ*ₜ/*dt* = (*β*(1 − *σ*ₜ²))/2*σ*ₜ². Öte yandan *f̃*/*x* = −(1/2)*β*(1 − 1/*σ*ₜ²) = (*β*(1 − *σ*ₜ²))/2*σ*ₜ². İkisi eşit: *d* ln *x*/*dt* = *d* ln *σ*ₜ/*dt*, yani *x*(*t*) = *x*(0) *σ*ₜ/*σ*₀. *σ*₀² = 0,25, `σ_(0,5)^2 = 0,940702`, `σ_(0,5) = 0,969898`. *x*(0,5) = 0,4·0,969898/0,5 = 0,775918. Sayısal integral (200 000 Euler adımı) 0,775917 verir. Veri varyansı 0,25'ten 0,94'e genişler; ODE haritası noktaları aynı oranda dışarı iter.
3. **Ancestral ve EM farkı.** *β*ᵢ = 0,02, *x*ᵢ = 1, skor *s* = −0,5, *z* = 0 için DDPM ancestral güncellemesini (1/(√(1 − *β*ᵢ)))(*x*ᵢ + *β*ᵢ*s*) ve ters EM sürüklemesini *x*ᵢ + (1/2)*β*ᵢ*x*ᵢ + *β*ᵢ*s* hesapla; farkı *β*ᵢ² ile karşılaştır. *β*ᵢ = 0,2 için tekrarla. **Cevap:**  *β* = 0,02: 1/√(0,98) = 1,010153; (1 + 0,02·(−0,5)) = 0,99; ancestral = 1,010153·0,99 = 1,000051. EM: 1 + 0,01 − 0,01 = 1,000000. Fark 5,1×10⁻⁵; *β*² = 4×10⁻⁴ (fark yaklaşık *β*²/8). *β* = 0,2: ancestral 1,006231; EM 1,000000; fark 6,2×10⁻³. *β* on kat büyüdü, fark 122 kat büyüdü: *β*² ölçeğine (yüz kat) yakın. İki örnekleyici *β*ᵢ → 0 iken (*N* → ∞) aynı olur (makale Ek E).

## Konu 3: DDIM: deterministik ve hızlı örnekleme

### Önce hatırla

Önceki derslerden üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 ([Ders 6.2, Konu 1](0006-difuzyon-ileri-sureci.html)): *ᾱ*ₜ = 0,64, *x*₀ = 1, *ε* = 0,5 için *x*ₜ kaçtır? *ε* bilinince *x*₀ nasıl geri bulunur?

**Soru 2.** Soru 2 ([Ders 6.2, Konu 2](0007-difuzyon-ters-sureci.html)): *ᾱ*ₜ = 0,5, *ᾱ*ₜ₋₁ = 0,8 için *α*ₜ, *β*ₜ ve sonsal varyans *β̃*ₜ kaçtır?

**Soru 3.** Soru 3 ([Konu 2](0011-sde-bakisi-olasilik-akisi-ode.html)): Olasılık akışı ODE'sini yaz. Ters SDE'den farkı nedir ve neden aynı marjinalleri verir?

### Neden gerekli

DDPM örneklemesi (Ders 6.2, Konu 4) 1000 ardışık ağ çağrısıdır: *x*ₜ₋₁ ancak *x*ₜ bilinince hesaplanır, çağrılar paralel yapılamaz. Bu makinede, Ders 6.2, Konu 4'ün 3,83 milyon parametreli MNIST U-Net'iyle 1000 örnek için 1000 adım **71 saniye** sürer (örnek başına 71 ms; çıktı bölüm 4). Aynı süre 28×28 gri bir görüntü için bile uzundur. Stable Diffusion boyutunda bir ağda, 1000 çağrı dakikalar demektir.

Akla gelen ilk çare adım atlamaktır: "her 20. adımı al, *S* = 50 olsun". Bu, DDPM'in tersini bozar. DDPM tersi, adım küçük olduğu için Gauss sayılır (Ders 6.2, Konu 2). Adım büyüyünce o varsayım kalmaz. Ölçüm: Ders 6.2, Konu 4 örnekleyicisini (*σ̂*, aşağıda) *S* = 10'a düşürünce FID 43,71 olur; *S* = 1000'de 4,90'dır.

Song, Meng ve Ermon (*Denoising Diffusion Implicit Models*, arXiv 2010.02502) tersini sorar: eğitim kaybı gerçekten ileri Markov zincirinin *tamamına* mı bağlı? Cevap hayır; yalnız tek zaman adımındaki marjinale bağlı. Bunun üç sonucu var:

- **Yeniden eğitim yok.** DDPM ile eğitilmiş aynı ağ, çok sayıda farklı örnekleyicinin çözümüdür. Ders 6.2, Konu 4'ün ağırlıkları bu derste olduğu gibi kullanılır.
- **Hız.** Zaman adımlarının bir alt dizisi seçilir: 1000 yerine 10, 20, 50 çağrı.
- **Belirlenimcilik.** Gürültü katsayısı sıfıra çekilince `x_T` ile *x*₀ arasında birebir bir harita kalır: ara değerleme, tersine çevirme, "aynı gürültüden aynı görüntü". Bu harita Konu 2'nin olasılık akışı ODE'sidir; DDIM bu ODE'nin Euler adımıdır.

Kaynaklar: Song ve ark., DDIM (2010.02502; denklem numaraları buradandır), Ho ve ark., DDPM (2006.11239), Song ve ark., SDE (2011.13456).

### Sezgi

- **Kayıp tek adımlık bir resimdir.** DDPM kaybı her *t* için "*x*₀'a *t* adım gürültü eklenmiş *x*ₜ'den gürültüyü tahmin et" der. Bu işte *x*ₜ₋₁'in ne olduğunun hiçbir rolü yoktur. Yani aradaki zincir serbesttir; yeter ki her *t*'de *x*ₜ'nin dağılımı 𝒩(√(ᾱ*t*)*x*0, (1 − ᾱ*t*)*I*) kalsın (Şekil 1).
- **Üç parçalı adım.** Gürültülü *x*ₜ'ye bakıp önce temiz görüntüyü tahmin edersin (*x̂*₀). Sonra "*x*ₜ'yi bu *x̂*₀'dan üreten gürültü hangisiydi?" sorusunun cevabı *ε̂*'dur. Bir önceki adımı bu ikisinin yeni bir karışımı olarak kurarsın: daha çok *x̂*₀, daha az *ε̂*. İstersen karışıma yeni gürültü de katarsın (*σ*).
- **Açı gösterimi.** *ᾱ* = cos² *θ* yazarsan *x*ₜ = cos *θ* *x*₀ + sin *θ* *ε* olur. Zamanda geri gitmek, aynı *x̂*₀ ve *ε̂* ile *θ*'yı küçültmektir: çember üzerinde dönmek (Şekil 2). Adım büyüklüğü, çember yayının uzunluğudur.
- ***η* bir kadrandır.** Katsayıların kareleri toplamı hep 1'dir (varyans korunur). *η* artınca yönün payı küçülür, yeni gürültünün payı büyür. *η* = 1'de DDPM'in gürültü miktarına ulaşılır, *η* = 0'da hiç gürültü yoktur (Şekil 2, sağ).
- **Gürültüsüz yol, ODE yoludur.** *σ* = 0 iken her adım "*ε̂* sabit kalsın" varsayımıyla bir doğru parçası atar. *x*/√(*ᾱ*) ve *ρ* değişkenlerinde bu, ODE'nin Euler adımıdır. Adım sayısı *ρ* eksenindeki noktaların sayısıdır (Şekil 3).

![Üstte DDPM ileri süreci x0, x1, x2, x3 zinciri; altta q sigma ailesinde x3, x2, x1, x0 ters oklarla bağlıdır ve x0 her düğüme kesikli yayla bağlanır](gorsel/k3-sek-01.png)

*Şekil 1. *T* = 3 için iki ileri süreç. Üst: DDPM, *x*ₜ₋₁ → *x*ₜ Markov zinciri. Alt: `q_σ` ailesi, makale Şekil 1 (sağ): üretim yönünde `q_σ (x_(t−1)|x_t, x_0)`; *x*₀ her düğüme doğrudan bağlıdır (kesikli yaylar), bu yüzden süreç Markov değildir. İkisinde de her *t* için *x*ₜ|*x*₀ aynı Gauss'tur; kayıp yalnız buna bağlı olduğundan aynı ağ ikisine de uyar.*

![Solda birim çeyrek çember: x_t ve x_(t-1) için karekök abar ve karekök 1 eksi abar noktaları ve aralarındaki açı; sağda üç katsayının karelerinin toplamı eta 0, 0,5 ve 1 için bire eşit yığılmış çubuklar](gorsel/k3-sek-02.png)

*Şekil 2. Sol: *ᾱ*ₜ = 0,5 ve *ᾱ*ₜ₋₁ = 0,8 (elle örnek) için (√(*ᾱ*), √(1 − *ᾱ*)) noktaları; *η* = 0 adımı, aynı *x̂*₀ ve *ε̂* ile çember yayı boyunca 45° → 26,57° dönmektir. Sağ: *η* = 0, 0,5, 1 için *ᾱ*ₜ₋₁, (1 − *ᾱ*ₜ₋₁ − *σ*²) ve *σ*² payları; toplam her satırda 1'dir. Sayılar bölüm "Elle örnek"te (çıktı bölüm 1).*

![Solda abar_t eğrisi ve S = 10 için doğrusal ve kare alt dizi noktaları; sağda rho_t logaritmik ölçekte, doğrusal alt dizinin son adımları rho için çok büyük sıçrar](gorsel/k3-sek-03.png)

*Şekil 3. Sol: Ders 6.2, Konu 4 takviminde *ᾱ*ₜ ve *S* = 10 için iki alt dizi: doğrusal (*τ*ᵢ = 100 *i*, mavi) ve kare (*τ*ᵢ = ⌈10 *i*²⌉, turuncu). Sağ: *ρ*ₜ = √((1 − *ᾱ*ₜ)/*ᾱ*ₜ) logaritmik ölçekte. *ρ*, *t* ile üstel büyür: son 100 adım *ρ*'yu 60,27'den 157,4'e taşır. Euler adımı *ρ* üzerinden atıldığı için doğrusal alt dizinin son adımları *ρ* cinsinden çok uzundur.*

### Matematik: adım adım

**Gösterim.** *x* ∈ ℝ*d*, *d* = 784. *t* = 0 veri, *t* = *T* = 1000 gürültü (Konu 2'deki yön). Bu derste DDPM'in gösterimi kullanılır; DDIM makalesi aynı büyüklüğe başka ad verir.

![Tablo](gorsel/k3-tab-01.png)

Dikkat: makalede *α*ₜ kümülatif çarpımdır, DDPM'de tek adım katsayısıdır. Makale formüllerini kopyalarken *α* ↔ *ᾱ* çevirisi hata kaynağıdır (Hata 1). Ağın çıktısı `ε̂ = ε_θ (x_t, t)`. Tahmin edilen *x*₀: *x̂*₀ = (*x*ₜ − √(1 − *ᾱ*ₜ) *ε̂*)/√(*ᾱ*ₜ) (makale (9)).

#### 1. Kayıp yalnız marjinallere bağlıdır

DDPM'in basitleştirilmiş kaybı (DDPM (14); makalede (5), *γ*ₜ ≡ 1):

![Formül: L_\gamma(\epsilon_\theta) = \sum_{t=1}^T \gamma_t\,\mathbb E_{x_0,\epsilon}\Big[\big\|\epsilon_\theta^{(t)}(\sqrt{\bar\alpha_t}x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon) - \epsilon\big\|^2\Big]. \tag{5}](gorsel/k3-form-01.png)

![Türetme kartı: 1. Kayıp yalnız marjinallere bağlıdır](gorsel/k3-tur-01.png)

*Türetme kartı: Kayıp yalnız marjinallere bağlıdır (adımlar numaralı).*

#### 2. Markov olmayan ailenin türetmesi

**Hedef.** Öyle bir `q_σ (x_(t−1)|x_t, x_0)` bul ki her *t*'de *q*σ(*x**t*|*x*0) = 𝒩(√(ᾱ*t*)*x*0, (1 − ᾱ*t*)*I*) olsun. *q*σ(*x**T*|*x*0) = 𝒩(√(ᾱ*T*)*x*0, (1 − ᾱ*T*)*I*) verilir. Ortak dağılım geriye doğru kurulur:

![Formül: q_\sigma(x_{1:T}|x_0) = q_\sigma(x_T|x_0)\prod_{t=2}^{T}q_\sigma(x_{t-1}|x_t,x_0). \tag{6}](gorsel/k3-form-02.png)

![Türetme kartı: 2. Markov olmayan ailenin türetmesi](gorsel/k3-tur-02.png)

*Türetme kartı: Markov olmayan ailenin türetmesi (adımlar numaralı).*

![Formül: q_\sigma(x_{t-1}|x_t,x_0) = \mathcal N\!\Big(\sqrt{\bar\alpha_{t-1}}\,x_0 + \sqrt{1-\bar\alpha_{t-1}-\sigma_t^2}\;\frac{x_t - \sqrt{\bar\alpha_t}\,x_0}{\sqrt{1-\bar\alpha_t}},\ \sigma_t^2 I\Big). \tag{7}](gorsel/k3-form-03.png)

Bu, makale (7)'dir. σ = (σ2, …, σ*T*) ∈ ℝ*T* − 1 ≥ 0 ailenin indeksidir.

**Tümevarımla doğrulama (Ek B, Lemma 1, (22)-(28)).** Tezi *t* = *T*'den aşağı doğru ispatla. Taban: `q_σ (x_T|x_0)` verilmişti. Adım: *q*σ(*x**t*|*x*0) = 𝒩(√(ᾱ*t*)*x*0, (1 − ᾱ*t*)*I*) varsay. *x*ₜ₋₁|*x*₀, *x*ₜ|*x*₀ ile (7)'nin çarpımının *x*ₜ üzerinden integralidir. *x*ₜ'nin Gauss'u ile *x*ₜ'de afin bir Gauss'un çarpımının marjinali Gauss'tur (Bishop (2.115), makale (24)-(25)):

- Ortalama: √(*ᾱ*ₜ₋₁)*x*₀ + √(1 − *ᾱ*ₜ₋₁ − *σ*ₜ²)·(√(*ᾱ*ₜ)*x*₀ − √(*ᾱ*ₜ)*x*₀)/(√(1 − *ᾱ*ₜ)) = √(*ᾱ*ₜ₋₁)*x*₀ ((26)-(27)).
- Kovaryans: *σ*ₜ²*I* + ((1 − *ᾱ*ₜ₋₁ − *σ*ₜ²)/(1 − *ᾱ*ₜ))(1 − *ᾱ*ₜ)*I* = (1 − *ᾱ*ₜ₋₁)*I* ((28)).

Dolayısıyla *q*σ(*x**t* − 1|*x*0) = 𝒩(√(ᾱ*t* − 1)*x*0, (1 − ᾱ*t* − 1)*I*); adım *t* − 1'e geçer ve *t* = 1'e kadar sürer. Sayısal denetim: üç *η* değeri için 999 adımlık momentlerin teoriden sapması en çok 2,55×10⁻¹⁵; 200 000 yolluk Monte Carlo da uyar (çıktı bölüm 2a).

**Neden Markov değil.** Bayes ile ileri çekirdek (makale (8)): `q_σ (x_t|x_(t−1), x_0) = q_σ (x_(t−1)|x_t, x_0) q_σ (x_t|x_0)/q_σ (x_(t−1)|x_0)`. Bu çekirdek *x*₀'a açıkça bağlıdır: her *x*ₜ, hem *x*ₜ₋₁'e hem *x*₀'a dayanır (Şekil 1). *σ*ₜ → 0 uç durumunda *x*₀ ve *x*ₜ gözlenince *x*ₜ₋₁ belirlidir.

#### 3. Üretici süreç ve Teorem 1: aynı ağ, her *σ* için

Üretici süreç, (7)'de bilinmeyen *x*₀'ın yerine ağın tahminini koyar (makale (9)-(10)): `p_θ^((t)) (x_(t−1)|x_t) = q_σ (x_(t−1)|x_t, f_θ^((t)) (x_t))`, *t* > 1; *t* = 1 için 𝒩(*f*θ(1)(*x*1), σ1²*I*) (dayanak her yerde olsun diye). Burada `f_θ^((t)) (x_t) = x̂_0`. Hedef (11): *J*σ(εθ) = 𝔼*q*σ[ln *q*σ(*x*1:*T*|*x*0) − ln *p*θ(*x*0:*T*)].

**Teorem 1:** her *σ* > 0 için γ ∈ ℝ*T*>0 ve *C* vardır, öyle ki `J_σ = L_γ + C`. Makale ispatını Ek B'de verir ((29)-(35)). Aşağıdaki türetme, ağırlığı kendim yeniden kurduğum biçimdir; makalenin yazdığı katsayıdan farkı kutuda.

![Türetme kartı: 3. Üretici süreç ve Teorem 1: aynı ağ, her σ için](gorsel/k3-tur-03.png)

*Türetme kartı: Üretici süreç ve Teorem 1: aynı ağ, her σ için (adımlar numaralı).*

![Formül: D_{KL} = \gamma_t\,\|\epsilon - \hat\epsilon\|^2,\qquad \gamma_t = \frac{\big(c_t - \sqrt{\bar\alpha'(1-\bar\alpha_t)/\bar\alpha_t}\big)^2}{2\sigma_t^2}.](gorsel/k3-form-04.png)

![Türetme kartı: 3. Üretici süreç ve Teorem 1: aynı ağ, her σ için](gorsel/k3-tur-04.png)

*Türetme kartı: Üretici süreç ve Teorem 1: aynı ağ, her σ için (adımlar numaralı).*

Denetim: *η* = 1 için *γ*ₜ = *β*ₜ²/(2*σ*ₜ²*α*ₜ(1 − *ᾱ*ₜ)) çıkar. Bu, Ders 6.2, Konu 3'teki DDPM varyasyonel sınır ağırlığıdır. Çıktı bölüm 2c: *η* = 1, *t* = 500 için *γ*ₜ = 0,0055082 iki biçimde de aynıdır ve KL ile *γ*ₜ‖*ε* − *ε̂*‖² altı basamak eşleşir (0,003389).

**Makaledeki ağırlık katsayısı hakkında not.** Makale (30)'da `D_KL ≡ ‖x_0 − f‖^2/(2σ_t^2)` yazar ve (32), (35)'te *γ*ₜ = 1/(2*dσ*ₜ²*α*ₜ) (makalenin *α*ₜ'si = *ᾱ*ₜ) verir. Metni çıkarıp okuduğum biçimiyle bu katsayı, *x*₀ − *f* farkının ortalamaya giriş çarpanını ve (1 − *ᾱ*ₜ) çarpanını içermez; yukarıdaki türetmeyle uyuşmaz. Sayısal sonuç (çıktı bölüm 2c): *η* = 1, *t* = 500, *d* = 5 için gerçek KL 0,003389; benim *γ*ₜ'm aynısını verir; makalenin katsayısıyla aynı büyüklük 78,05 çıkar. Teoremin iddiası (*γ*'nın var olması) bundan etkilenmez; yalnız *γ*ₜ'nin değeri etkilenir. PDF metin çıkarımından okunduğu için orijinal dizgiyi ayrıca denetlemek gerekir.

#### 4. DDIM güncellemesi ve *η*

(7)'de *x*₀ yerine *x̂*₀ koy. (9)'a göre (*x*ₜ − √(*ᾱ*ₜ)*x̂*₀)/√(1 − *ᾱ*ₜ) = *ε̂*. Ortalama böylece √(*ᾱ*′)*x̂*₀ + *c*ₜ*ε̂* olur ve örnek *x*ₜ₋₁ = ortalama + *σ*ₜ*z* (makale (12)):

![Formül: x_{t-1} = \underbrace{\sqrt{\bar\alpha_{t-1}}\,\frac{x_t - \sqrt{1-\bar\alpha_t}\,\hat\epsilon}{\sqrt{\bar\alpha_t}}}_{\text{tahmin edilen } x_0} + \underbrace{\sqrt{1-\bar\alpha_{t-1}-\sigma_t^2}\;\hat\epsilon}_{x_t\text{'ye işaret eden yön}} + \underbrace{\sigma_t\,z}_{\text{rastgele gürültü}},\quad z\sim\mathcal N(0,I). \tag{12}](gorsel/k3-form-05.png)

Üç katsayının karesinin toplamı *ᾱ*′ + (1 − *ᾱ*′ − *σ*ₜ²) + *σ*ₜ² = 1 (Şekil 2, sağ). Karşılaştırma için *σ*ₜ tek parametreyle yazılır (makale (16)):

![Formül: \sigma_t(\eta) = \eta\,\sqrt{\frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}}\,\sqrt{1-\frac{\bar\alpha_t}{\bar\alpha_{t-1}}}. \tag{16}](gorsel/k3-form-06.png)

***η* = 1 DDPM'i verir.** *σ*ₜ² = ((1 − *ᾱ*′)/(1 − *ᾱ*ₜ))*β*ₜ = *β̃*ₜ (DDPM (7)). Yön katsayısının karesi: 1 − *ᾱ*′ − *σ*ₜ² = (1 − *ᾱ*′)((1 − *ᾱ*ₜ) − *β*ₜ)/(1 − *ᾱ*ₜ), ve (1 − *ᾱ*ₜ) − *β*ₜ = *ᾱ*ₜ/*ᾱ*′ − *ᾱ*ₜ = *ᾱ*ₜ(1 − *ᾱ*′)/*ᾱ*′. Bu yüzden *c*ₜ = ((1 − *ᾱ*′)√(*ᾱ*ₜ))/(√(*ᾱ*′)√(1 − *ᾱ*ₜ)) (çıktı 2b: *c*ₜ² = 0,91058438 iki biçimde). Ortalamayı *x*₀ ve *x*ₜ cinsinden yaz (*x̂*₀ yerine *x*₀ düşün):

- *x*ₜ katsayısı: *c*ₜ/√(1 − *ᾱ*ₜ) = ((1 − *ᾱ*′)√(*ᾱ*ₜ))/(√(*ᾱ*′)(1 − *ᾱ*ₜ)) = (√(*α*ₜ)(1 − *ᾱ*′))/(1 − *ᾱ*ₜ).
- *x*₀ katsayısı: √(*ᾱ*′) − ((1 − *ᾱ*′)*ᾱ*ₜ)/(√(*ᾱ*′)(1 − *ᾱ*ₜ)) = (*ᾱ*′(1 − *ᾱ*ₜ) − (1 − *ᾱ*′)*ᾱ*ₜ)/(√(*ᾱ*′)(1 − *ᾱ*ₜ)) = (*ᾱ*′ − *ᾱ*ₜ)/(√(*ᾱ*′)(1 − *ᾱ*ₜ)) = √(*ᾱ*′) *β*ₜ/(1 − *ᾱ*ₜ).

İkisi de DDPM sonsalının katsayılarıdır ((6)-(7), Ders 6.2, Konu 2). Ağ çıktısında: DDPM Algoritma 2'nin ortalaması ile *η* = 1 DDIM ortalaması 7 zaman adımında 4,66×10⁻¹⁵ içinde aynıdır (çıktı bölüm 3).

***η* = 0 belirleyicidir.** *σ*ₜ = 0: *x*ₜ₋₁ = √(*ᾱ*′)*x̂*₀ + √(1 − *ᾱ*′)*ε̂*. Bu, ileri marjinalin (4) aynı *ε̂* ile bir önceki *ᾱ*′ düzeyinde yeniden kurulmasıdır. `x_T` verilince çıktı *x*₀ belirlidir; makale "örtük olasılıksal model" (implicit probabilistic model) diye adlandırır, ağ DDPM kaybıyla eğitilmiş olduğundan DDIM denir (§4.1).

***σ̂* (sigma-şapka).** Ho ve ark.'nın kodunda CIFAR-10 için kullanılan gürültü: *σ̂*ₜ = √(1 − *ᾱ*ₜ/*ᾱ*ₜ₋₁) = √(*β*ₜ). Bu, Ders 6.2, Konu 4'teki *σ*ₜ² = *β*ₜ seçimidir. Ek D.3: ortalamadaki katsayılar *η* = 1 ile aynı kalır, yalnız *ε*'a daha büyük gürültü eklenir. *σ̂*ₜ ≥ *σ*ₜ(1) (çünkü *β*ₜ ≥ *β̃*ₜ). (12)'ye doğrudan konamaz: 1 − *ᾱ*′ − *σ̂*ₜ² negatif olabilir (Hata 3).

#### 5. Adım alt dizisiyle hızlandırma

Makale §4.2 ve Ek C.1 ((52)-(56)). `τ = (τ_1 < … < τ_S)`, `τ_S = T`, *τ*₀: = 0, *ᾱ*₀ = 1.

![Türetme kartı: 5. Adım alt dizisiyle hızlandırma](gorsel/k3-tur-05.png)

*Türetme kartı: Adım alt dizisiyle hızlandırma (adımlar numaralı).*

Seçim (Ek D.2): doğrusal *τ*ᵢ = ⌊*ci*⌋ ya da kare *τ*ᵢ = ⌊*ci*²⌋, *c* öyle ki `τ_S ≈ T`. Makale CIFAR-10'da kareyi, diğer veri kümelerinde doğruyu kullandı. Kodda ⌈·⌉ kullanılır (kare dizi *τ*₁ ≥ 1 olsun diye). Maliyet *S* ile doğrusaldır: ağ çağrısı sayısıdır (makale Şekil 4; bizim ölçümümüz çıktı bölüm 4).

#### 6. DDIM, olasılık akışı ODE'sinin Euler adımıdır

![Türetme kartı: 6. DDIM, olasılık akışı ODE'sinin Euler adımıdır](gorsel/k3-tur-06.png)

*Türetme kartı: DDIM, olasılık akışı ODE'sinin Euler adımıdır (adımlar numaralı).*

![Formül: \frac{x_{t-1}}{\sqrt{\bar\alpha_{t-1}}} = \frac{x_t}{\sqrt{\bar\alpha_t}} + \big(\rho_{t-1} - \rho_t\big)\,\epsilon_\theta(x_t,t). \tag{13}](gorsel/k3-form-07.png)

![Türetme kartı: 6. DDIM, olasılık akışı ODE'sinin Euler adımıdır](gorsel/k3-tur-07.png)

*Türetme kartı: DDIM, olasılık akışı ODE'sinin Euler adımıdır (adımlar numaralı).*

![Formül: d\bar x(\rho) = \epsilon_\theta\!\Big(\frac{\bar x(\rho)}{\sqrt{\rho^2+1}},\,\rho\Big)\,d\rho. \tag{14}](gorsel/k3-form-08.png)

**Bu ODE Konu 2'nin olasılık akışıdır (Önerme 1, Ek B, (36)-(51)).** İki yoldan göster.

*Yol A: VE-SDE (makale Ek B).*

![Türetme kartı: 6. DDIM, olasılık akışı ODE'sinin Euler adımıdır](gorsel/k3-tur-08.png)

*Türetme kartı: DDIM, olasılık akışı ODE'sinin Euler adımıdır (adımlar numaralı).*

*Yol B: Konu 2'nin VP olasılık akışından.* VP için *f* = −(1/2)*βx*, *g*² = *β*, skor = −*ε*/√(1 − *ᾱ*). Konu 2 (13): *ẋ* = −(1/2)*βx* + (1/2)*β* *ε*/√(1 − *ᾱ*).

![Türetme kartı: 6. DDIM, olasılık akışı ODE'sinin Euler adımıdır](gorsel/k3-tur-09.png)

*Türetme kartı: DDIM, olasılık akışı ODE'sinin Euler adımıdır (adımlar numaralı).*

Yani DDIM, VP olasılık akışının (14)'te yazılışının Euler çözümüdür. Marjinaller ODE ile korunur; ayrık adım yalnız çözücü hatasıdır.

**İki Euler seçeneği.** Makale (15): Song ve ark., Euler adımını *dt* ölçeğinde atar. (*x̄*)˙ = 1/2 · (ρ2)˙ · ε/ρ olduğundan bu, *ρ*² üzerinden bir Euler adımıdır (*ε*/*ρ* adımın başında sabit):

![Formül: \bar x_{t-1} = \bar x_t + \tfrac12\big(\rho_{t-1}^2 - \rho_t^2\big)\,\frac{\epsilon_\theta(x_t,t)}{\rho_t}. \tag{15}](gorsel/k3-form-09.png)

(13) ile oranı (*ρ*ₜ₋₁ + *ρ*ₜ)/(2*ρ*ₜ) → 1 (adım küçüldükçe). Büyük adımda fark vardır: *ρ*'da Euler, *ε*'u sabit tutar; *ρ*²'de Euler *ε*/*ρ*'yu sabit tutar. Elle örnekte 0,959535 ile 1,004256; Gauss verisinde *S* = 10 için hata 0,130 ile 2,385 (çıktı bölüm 2d). Makale bu yüzden (13)'ü seçer (*σ*(*t*)'ye göre Euler, "*t*'nin ölçeğine daha az bağlı").

**Hatanın davranışı.** Euler birinci mertebedir: yerel hata *O*(Δ*ρ*²), toplam *O*(1/*S*). Ölçüm (Gauss verisi 𝒩(0; 0,25), tam *ε*\*, çıktı 2d): *S* iki katına çıkınca (13)'ün hatası 1,83-1,97 kat küçülür (*S* = 10: 0,1301; 20: 0,0686; 100: 0,0146). İki özel durumda hata sıfırdır: tek noktalı veri *x*₀ = *c* için *ε*\*(*x*ₜ) = (*x*ₜ − √(*ᾱ*ₜ)*c*)/√(1 − *ᾱ*ₜ) ve *x̂*₀ = *c* her *x*ₜ'de tam; *S* = 1 bile *c*'yi 3×10⁻¹⁵ içinde bulur. Çünkü yol *x̄*(*ρ*) = *c* + *ρ* *ε* doğrusudur ve *ε* sabittir. Gerçek veride *ε* yol boyunca değişir; bu değişim Konu 4'ün konusudur (yüksek mertebe çözücüler).

#### 7. Tersine çevirme ve ara değerleme

![Türetme kartı: 7. Tersine çevirme ve ara değerleme](gorsel/k3-tur-10.png)

*Türetme kartı: Tersine çevirme ve ara değerleme (adımlar numaralı).*

Bu ara değerlemenin anlamlı olması için kod `x_T` bir şey taşımalıdır: DDPM'de aynı `x_T` farklı gürültü tohumlarıyla bambaşka örnekler verir; DDIM'de `x_T` örneği belirler. Ölçüm bölüm "Kod"dadır.

### Elle örnek

Bütün sayılar bölüm "Kod"daki çalıştırmayla doğrulandı (çıktı bölüm 1). Skaler (*d* = 1) bir adım: *ᾱ*ₜ = 0,5, *ᾱ*ₜ₋₁ = 0,8, *x*ₜ = 0,9, ağ çıktısı *ε̂* = 0,4.

#### A. Katsayılar ve tahmin edilen *x*₀

- *α*ₜ = 0,5/0,8 = 0,625; *β*ₜ = 0,375.
- √(*ᾱ*ₜ) = 0,707107; √(1 − *ᾱ*ₜ) = 0,707107; √(*ᾱ*ₜ₋₁) = 0,894427; √(1 − *ᾱ*ₜ₋₁) = 0,447214.
- *x̂*₀ = (0,9 − 0,707107·0,4)/0,707107 = 1,272792 − 0,4 = 0,872792.
- Birinci parça: √(*ᾱ*ₜ₋₁)*x̂*₀ = 0,894427·0,872792 = 0,780649.

#### B. Üç *η* için ikinci ve üçüncü parça

- *η* = 0: *σ* = 0; *c* = √(0,2) = 0,447214; yön = 0,447214·0,4 = 0,178885; *x*ₜ₋₁ = 0,780649 + 0,178885 = 0,959535 (gürültü yok).
- *η* = 0,5: *σ*ₜ(1) = √(0,4)√(0,375) = 0,632456·0,612372 = 0,387298; *σ*ₜ(0,5) = 0,193649, *σ*² = 0,0375. *c* = √(0,2 − 0,0375) = √(0,1625) = 0,403113; yön = 0,161245; belirleyici kısım 0,780649 + 0,161245 = 0,941894. *x*ₜ₋₁ = 0,941894 + 0,193649 *z*.
- *η* = 1: *σ* = 0,387298, *σ*² = 0,15. *c* = √(0,05) = 0,223607; yön = 0,089443; belirleyici kısım 0,870092.
- Kare toplamı: 0,8 + 0,05 + 0,15 = 1 (Şekil 2, sağ).

#### C. *η* = 1 DDPM sonsalıyla aynı

- DDPM (7): *x*₀ katsayısı √(*ᾱ*ₜ₋₁)*β*ₜ/(1 − *ᾱ*ₜ) = 0,894427·0,375/0,5 = 0,670820; *x*ₜ katsayısı √(*α*ₜ)(1 − *ᾱ*ₜ₋₁)/(1 − *ᾱ*ₜ) = 0,790569·0,2/0,5 = 0,316228.
- *μ̃*ₜ = 0,670820·0,872792 + 0,316228·0,9 ≈ 0,870092; *β̃*ₜ = 0,4·0,375 = 0,15. Çıktı: *μ̃*ₜ = 0,870092, *β̃*ₜ = 0,150000; DDIM *η* = 1: 0,870092 ve 0,150000. Altı basamakta aynı.

#### D. ODE biçimi ve tersine çevirme

- *ρ*ₜ = √(0,5/0,5) = 1; *ρ*ₜ₋₁ = √(0,2/0,8) = 0,5; *x̄*ₜ = 0,9/0,707107 = 1,272792.
- (13): *x̄*ₜ₋₁ = 1,272792 + (0,5 − 1)·0,4 = 1,072792; *x*ₜ₋₁ = 1,072792·0,894427 = 0,959535: *η* = 0 ile aynı.
- (15) (*ρ*² üzerinden): *x̄*ₜ₋₁ = 1,272792 + (1/2)(0,25 − 1)·0,4/1 = 1,122792; *x*ₜ₋₁ = 1,004256. Fark 0,0447: tek adımda bile görünür.
- Tersine çevirme, *ε̂* iki noktada 0,4 ise: *x̂*₀′ = (0,959535 − 0,447214·0,4)/0,894427 = 0,872792, *x*ₜ′ = 0,9: tam geri döner. Ağ *x*ₜ₋₁'de *ε̂* = 0,45 verirse: *x*ₜ′ = 0,917678, hata 0,017678.
- Açılar: *θ*ₜ = arccos √(0,5) = 45°, *θ*ₜ₋₁ = arccos √(0,8) = 26,5651° (Şekil 2).

#### E. Alt dizi, *S* = 10

- Doğrusal: *τ* = 100, 200, …, 1000. Kare: 10, 40, 90, 160, 250, 360, 490, 640, 810, 1000. *S* = 50 doğrusal: 20, 40, 60, 80, 100, ….
- İlk adım 1000 → 900: *ᾱ*₁₀₀₀ = 4,0358×10⁻⁵, *ᾱ*₉₀₀ = 0,000275. *η* = 0 katsayıları: *x̂*₀ için 0,016589, *ε̂* için 0,999862. Yani ilk adımda *x* neredeyse tamamen *ε̂* yönüne taşınır.
- Son adım 100 → 0: *ᾱ*₁₀₀ = 0,897018, *ᾱ*₀ = 1. *η* = 1 bile olsa katsayılar (1, 0, 0): çıktı *x̂*₀'dır (*σ*₁(*η*) = 0 çünkü 1 − *ᾱ*₀ = 0).

#### F. Tek nokta ve Gauss verisi

- Tek nokta *x*₀ = 1,2: *S* = 1, 2, 10, 100 için DDIM çıktısı 1,200000000000, hata ≤ 3×10⁻¹⁵.
- Gauss 𝒩(0; 0,25), `x_T = 1`: tam ODE haritası *x*₀ = 0,50000757 (`x_T s_0/σ_T`). DDIM (13): *S* = 10: hata 0,1301; *S* = 100: 0,01456; *S* = 1000: 0,001512. Her on kat adımda yaklaşık on kat küçülür (birinci mertebe).

### Kod

Dosya: `asama-6/kod/0012_ddim.py`. Ders 6.2, Konu 4'teki U-Net, takvim, sınıflandırıcı ve FID `0009_ddpm_unet.py`'den içe aktarılır (yeniden yazılmadı); ağ eğitilmez, EMA 0,999 ağırlıkları yüklenir. DDIM örnekleyicisi ve kodlayıcı bu dosyadadır. GPU kuralıyla (`araclar/gpu_calistir.py`) çalışır; toplam süre 462,5 saniye (7,7 dakika; bunun yaklaşık 2,4 dakikası 1000 adımlı iki başvuru çalıştırmasıdır). Tohum sabittir. Bölümler: (1) elle örnek; (2) makale denetimleri: Lemma 1 momentleri ve Monte Carlo, *η* = 1 ile DDPM katsayıları, Teorem 1 ağırlıkları, tek nokta ve Gauss verisinde ODE hatası; (3) ağ çıktısında DDPM ile DDIM cebiri; (4) FID: *η* ∈ {0; 0,5; 1}, *σ̂*, *S* ∈ {10; 20; 50; 100}, 3 tohum, 1000 örnek; (5) belirlenimcilik ve içerik tutarlılığı; (6) alt dizi türü; (7) tersine çevirme; (8) ara değerleme; (9) şekiller.

FID, Ders 6.1, Konu 1'in MNIST sınıflandırıcısı öznitelikleriyle (Ders 6.2, Konu 4'teki `degerlendir`) hesaplanır; Inception FID'iyle karşılaştırılamaz. 1000 örnekte FID yukarı yanlıdır: 1000 gerçek test görüntüsünün FID'i 5 rastgele alt kümede 4,28-6,87'dir (ortalama 5,434). Bu yüzden 1000 örnekli FID'lerde 1-2 birimlik farklar tohum gürültüsü içindedir.

#### Başlangıç: içe aktarma, Ders 6.2, Konu 4 modülü ve takvim

```
"""Ders 0012 — DDIM: deterministik ve hızlı örnekleme.

Ders 0009'un eğitilmiş DDPM U-Net'i (EMA 0,999) yeniden eğitilmeden kullanılır; yalnız örnekleyici değişir.

Bölümler:
  1. Elle örnek: tek bir DDIM adımı (eta = 0; 0,5; 1), DDPM sonsalıyla ve ODE biçimiyle karşılaştırma.
  2. Makale denetimleri (CPU, float64): Lemma 1 (marjinaller), eta = 1 -> DDPM sonsalı,
     Lemma 1 momentleri + Monte Carlo, Teorem 1 ağırlıkları, ODE/Euler denklikleri,
     tek nokta ve Gauss verisinde DDIM hatası (adım sayısına göre).
  3. Ders 0009 modeli: DDIM örnekleyicisi, DDPM ile tek adım cebiri (ağ çıktısında).
  4. FID: eta ve sigma-şapka, S = 10/20/50/100, 3 tohum; S = 1000 başvurular; gerçek veri tabanı.
  5. Aynı x_T'den belirlenimcilik, adım sayısından bağımsız yüksek düzey içerik, süre.
  6. Doğrusal ve kare adım alt dizisi.
  7. DDIM tersine çevirme (kodlama) ve geri kurma hatası.
  8. Gizil gürültüde ara değerleme (doğrusal ve küresel).
  9. Şekiller.

Çalıştırma (GPU kuralı, asama-6/kaynaklar/ortak.md):
  python araclar/gpu_calistir.py asama-5/.venv-gpu/Scripts/python.exe -X utf8 asama-6/kod/0012_ddim.py > asama-6/kod/cikti/0012_cikti.txt
"""
import importlib.util
import math
import time
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
CIKTI.mkdir(exist_ok=True)
T0 = time.time()
np.set_printoptions(precision=6, suppress=True)

# Ders 0009: model, takvim, sınıflandırıcı ve FID (yeniden yazılmadı)
spec = importlib.util.spec_from_file_location("d9", KOK / "0009_ddpm_unet.py")
d9 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(d9)

T = 1000
_beta, _alfa, _abar = d9.takvim(T)            # float64; indis 0 <-> t = 1
AB = np.concatenate([[1.0], _abar.numpy()])   # AB[t], t = 0..T; AB[0] = 1 (makale: alpha_0 := 1)


def baslik(s):
    print("\n" + "=" * 70 + f"\n{s}\n" + "=" * 70)
```

#### Zaman alt dizisi ve adım katsayıları (denklem (12), (16))

```
# ---------------------------------------------------------------- takvim ve katsayılar
def zaman_dizisi(S, tur="dogrusal"):
    """tau_0 = 0 < tau_1 < ... < tau_S = T. Doğrusal: ceil(T i / S); kare: ceil(T i^2 / S^2) (Ek D.2)."""
    i = np.arange(1, S + 1)
    tau = np.ceil(T * i / S) if tur == "dogrusal" else np.ceil(T * i ** 2 / S ** 2)
    tau = tau.astype(int)
    assert tau[-1] == T and np.all(np.diff(tau) > 0)
    return np.concatenate([[0], tau])


def sigma_eta(ab, ap, eta):
    """Makale (16): sigma = eta sqrt((1 - ap)/(1 - ab)) sqrt(1 - ab/ap)."""
    return eta * math.sqrt((1 - ap) / (1 - ab)) * math.sqrt(1 - ab / ap)


def adim_katsayilari(t, tp, kip):
    """x_tp = a0 x0_hat + ce eps_hat + sg z. kip: sayı (eta) ya da 'sapka' (DDPM ortalaması, sigma-şapka gürültüsü)."""
    ab, ap = AB[t], AB[tp]
    if kip == "sapka":
        s1 = sigma_eta(ab, ap, 1.0)                    # ortalama eta = 1'deki gibi
        sg = math.sqrt(1 - ab / ap) if tp > 0 else 0.0    # Ders 0009: t = 1'de gürültü yok
    else:
        s1 = sg = sigma_eta(ab, ap, kip)
    ce = math.sqrt(max(1 - ap - s1 ** 2, 0.0))
    return math.sqrt(ap), ce, sg
```

#### Örnekleyici ve kodlayıcı (denklem (9), (12), (13))

```
# ---------------------------------------------------------------- örnekleyici ve kodlayıcı
@torch.no_grad()
def eps_tahmin(model, x, t):
    tt = torch.full((len(x),), int(t), device=x.device)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(x.device.type == "cuda")):
        return model(x, tt).float()


@torch.no_grad()
def ornekle(model, xT, S, kip, gen=None, tur="dogrusal"):
    """DDIM güncellemesi (makale (12)) ve alt dizi (Ek C.1). Son adımda tp = 0: çıktı x0_hat."""
    tau = zaman_dizisi(S, tur)
    x = xT.clone()
    for i in range(S, 0, -1):
        t, tp = int(tau[i]), int(tau[i - 1])
        a0, ce, sg = adim_katsayilari(t, tp, kip)
        eps = eps_tahmin(model, x, t)
        x0h = (x - math.sqrt(1 - AB[t]) * eps) / math.sqrt(AB[t])            # (9)
        x = a0 * x0h + ce * eps
        if sg > 0:
            x = x + sg * torch.randn(x.shape, device=x.device, generator=gen)
    return x


@torch.no_grad()
def kodla(model, x0, S, tur="dogrusal"):
    """DDIM tersine çevirme: (13)'ün zamanda ileri Euler adımı; eps, adımın BAŞLANGIÇ noktasında (t_prev; t_prev = 0 ise t = 1)."""
    tau = zaman_dizisi(S, tur)
    x = x0.clone()
    for i in range(1, S + 1):
        tp, t = int(tau[i - 1]), int(tau[i])
        eps = eps_tahmin(model, x, max(tp, 1))
        x0h = (x - math.sqrt(1 - AB[tp]) * eps) / math.sqrt(AB[tp])
        x = math.sqrt(AB[t]) * x0h + math.sqrt(1 - AB[t]) * eps
    return x


def senk():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
```

#### Bölüm 1: elle örnek

```
# ============================================================ 1. elle örnek
baslik("1. Elle örnek: tek bir DDIM adımı (skaler)")
ab, ap = 0.5, 0.8                      # abar_t, abar_(t-1)
xt, eh = 0.9, 0.4                      # x_t, eps_hat
al = ab / ap
print(f"abar_t = {ab}, abar_(t-1) = {ap}, alpha_t = abar_t/abar_(t-1) = {al}, beta_t = {1 - al}")
print(f"sqrt(abar_t) = {math.sqrt(ab):.6f}, sqrt(1 - abar_t) = {math.sqrt(1 - ab):.6f}, "
      f"sqrt(abar_(t-1)) = {math.sqrt(ap):.6f}, sqrt(1 - abar_(t-1)) = {math.sqrt(1 - ap):.6f}")
x0h = (xt - math.sqrt(1 - ab) * eh) / math.sqrt(ab)
print(f"x_t = {xt}, eps_hat = {eh} -> x0_hat = (x_t - sqrt(1-abar_t) eps_hat)/sqrt(abar_t) = {x0h:.6f}")
print(f"tahmin edilen x0 terimi: sqrt(abar_(t-1)) x0_hat = {math.sqrt(ap) * x0h:.6f}")
for eta in (0.0, 0.5, 1.0):
    sg = sigma_eta(ab, ap, eta)
    c = math.sqrt(1 - ap - sg ** 2)
    print(f"eta = {eta}: sigma^2 = {sg ** 2:.6f}, sigma = {sg:.6f}, yön katsayısı sqrt(1 - abar_(t-1) - sigma^2) = {c:.6f}, "
          f"yön terimi = {c * eh:.6f}, belirleyici kısım = {math.sqrt(ap) * x0h + c * eh:.6f}")
mu_ddpm = math.sqrt(ap) * (1 - al) / (1 - ab) * x0h + math.sqrt(al) * (1 - ap) / (1 - ab) * xt
beta_s = (1 - ap) / (1 - ab) * (1 - al)
c1 = math.sqrt(1 - ap - sigma_eta(ab, ap, 1.0) ** 2)
print(f"DDPM sonsalı (DDPM (7)): mu_tilde = {mu_ddpm:.6f}, beta_tilde = {beta_s:.6f}; "
      f"eta = 1 DDIM ortalaması {math.sqrt(ap) * x0h + c1 * eh:.6f}, sigma^2 = {sigma_eta(ab, ap, 1.0) ** 2:.6f}")
# ODE (13): xbar = x / sqrt(abar), rho = sqrt((1 - abar)/abar)
rho, rho_p = math.sqrt((1 - ab) / ab), math.sqrt((1 - ap) / ap)
xb = xt / math.sqrt(ab)
xb_yeni = xb + (rho_p - rho) * eh
print(f"ODE biçimi (13): xbar_t = {xb:.6f}, rho_t = {rho:.6f}, rho_(t-1) = {rho_p:.6f}, "
      f"xbar_(t-1) = xbar_t + (rho_(t-1) - rho_t) eps_hat = {xb_yeni:.6f}, x_(t-1) = {xb_yeni * math.sqrt(ap):.6f} (eta = 0 ile aynı)")
xb15 = xb + 0.5 * (rho_p ** 2 - rho ** 2) / rho * eh
print(f"makale (15) (rho^2 üzerinden Euler): xbar_(t-1) = {xb15:.6f}, x_(t-1) = {xb15 * math.sqrt(ap):.6f}")
# tersine çevirme: aynı eps ile geri
x_prev = xb_yeni * math.sqrt(ap)
x0h2 = (x_prev - math.sqrt(1 - ap) * eh) / math.sqrt(ap)
print(f"tersine çevirme, eps sabit: x0_hat' = {x0h2:.6f}, x_t' = {math.sqrt(ab) * x0h2 + math.sqrt(1 - ab) * eh:.6f} (başlangıç {xt})")
x0h3 = (x_prev - math.sqrt(1 - ap) * 0.45) / math.sqrt(ap)
print(f"tersine çevirme, eps = 0,45 (ağ x_(t-1)'de başka eps verir): x_t' = {math.sqrt(ab) * x0h3 + math.sqrt(1 - ab) * 0.45:.6f}, "
      f"hata {abs(math.sqrt(ab) * x0h3 + math.sqrt(1 - ab) * 0.45 - xt):.6f}")
theta, theta_p = math.degrees(math.acos(math.sqrt(ab))), math.degrees(math.acos(math.sqrt(ap)))
print(f"açı gösterimi abar = cos^2(theta): theta_t = {theta:.4f} derece, theta_(t-1) = {theta_p:.4f} derece")
tau10, tau50 = zaman_dizisi(10), zaman_dizisi(50)
tauk = zaman_dizisi(10, "kare")
print(f"alt dizi S = 10 (doğrusal): {tau10[1:].tolist()}")
print(f"alt dizi S = 10 (kare): {tauk[1:].tolist()}")
print(f"alt dizi S = 50 (doğrusal): ilk 5 = {tau50[1:6].tolist()}, son = {tau50[-1]}")
print(f"S = 10 ilk adım 1000 -> 900: abar_1000 = {AB[1000]:.4e}, abar_900 = {AB[900]:.6f}; "
      f"katsayılar a0, ce, sg (eta = 0) = {tuple(round(v, 6) for v in adim_katsayilari(1000, 900, 0.0))}")
print(f"S = 10 son adım 100 -> 0: abar_100 = {AB[100]:.6f}; "
      f"eta = 1: a0, ce, sg = {tuple(round(v, 6) for v in adim_katsayilari(100, 0, 1.0))}")
```

#### Bölüm 2: makale denetimleri (CPU, float64)

```
# ============================================================ 2. makale denetimleri
baslik("2. Makale denetimleri (CPU, float64)")
rng = np.random.default_rng(0)

# 2a. Lemma 1: momentler (tam özyineleme) ve Monte Carlo
print("--- 2a. Lemma 1 (Ek B, (22)-(28)): q_sigma marjinalleri ---")
x0v = 1.5
for kip in (0.0, 0.5, 1.0):
    m = math.sqrt(AB[T]) * x0v
    v = 1 - AB[T]
    enb = 0.0
    kayit = {}
    for t in range(T, 0, -1):
        a0, ce, sg = math.sqrt(AB[t - 1]), None, sigma_eta(AB[t], AB[t - 1], kip)
        ce = math.sqrt(1 - AB[t - 1] - sg ** 2)
        k = ce / math.sqrt(1 - AB[t])
        m = a0 * x0v + k * (m - math.sqrt(AB[t]) * x0v)
        v = k ** 2 * v + sg ** 2
        enb = max(enb, abs(m - math.sqrt(AB[t - 1]) * x0v), abs(v - (1 - AB[t - 1])))
        if t - 1 in (500, 100, 10, 1):
            kayit[t - 1] = (m, v)
    print(f"eta = {kip}: tam özyineleme, t = 999..0 üzerinde teoriden en büyük sapma {enb:.2e}")
n_mc = 200_000
for kip in (0.0, 1.0):
    x = math.sqrt(AB[T]) * x0v + math.sqrt(1 - AB[T]) * rng.standard_normal(n_mc)
    sat = []
    for t in range(T, 0, -1):
        sg = sigma_eta(AB[t], AB[t - 1], kip)
        ce = math.sqrt(1 - AB[t - 1] - sg ** 2)
        x = math.sqrt(AB[t - 1]) * x0v + ce * (x - math.sqrt(AB[t]) * x0v) / math.sqrt(1 - AB[t]) + sg * rng.standard_normal(n_mc)
        if t - 1 == 500:
            sat.append(f"t=500: ort {x.mean():.4f} (kuram {math.sqrt(AB[500]) * x0v:.4f}), var {x.var():.4f} (kuram {1 - AB[500]:.4f}); std. hata: ort {math.sqrt((1 - AB[500]) / n_mc):.4f}, var {(1 - AB[500]) * math.sqrt(2 / n_mc):.4f}")
    print(f"eta = {kip}: Monte Carlo ({n_mc} yol) {sat[0]}; t = 0: ort {x.mean():.4f} (kuram {x0v}), std {x.std():.4f} (kuram 0)")

# 2b. eta = 1 -> DDPM sonsalı (katsayı karşılaştırması, 100 rastgele (t, t') çifti)
print("--- 2b. eta = 1 ve DDPM sonsalı (DDPM (7)) ---")
fark = 0.0
for t in rng.integers(2, T + 1, 100):
    ab_, ap_ = AB[t], AB[t - 1]
    al_, be_ = ab_ / ap_, 1 - ab_ / ap_
    s1 = sigma_eta(ab_, ap_, 1.0)
    c_ = math.sqrt(1 - ap_ - s1 ** 2)
    kx0 = math.sqrt(ap_) - c_ * math.sqrt(ab_) / math.sqrt(1 - ab_)       # x0 katsayısı
    kxt = c_ / math.sqrt(1 - ab_)                                          # x_t katsayısı
    fark = max(fark, abs(kx0 - math.sqrt(ap_) * be_ / (1 - ab_)), abs(kxt - math.sqrt(al_) * (1 - ap_) / (1 - ab_)),
               abs(s1 ** 2 - (1 - ap_) / (1 - ab_) * be_))
print(f"x0 katsayısı, x_t katsayısı ve varyans: DDPM (6)-(7) ile en büyük fark {fark:.2e}")
print(f"1 - abar' - sigma^2 (eta = 1) = abar (1 - abar')^2 / (abar' (1 - abar)) kapalı biçimi, t = 500: "
      f"{1 - AB[499] - sigma_eta(AB[500], AB[499], 1.0) ** 2:.8f} / {AB[500] * (1 - AB[499]) ** 2 / (AB[499] * (1 - AB[500])):.8f}")

# 2c. Teorem 1: KL ağırlığı (Ek B (30)-(35)) — kendi türetmem ile makalenin yazdığı katsayı
print("--- 2c. Teorem 1: KL = gamma ||eps - eps_hat||^2 ---")
d = 5
for kip in (0.5, 1.0):
    for t in (2, 100, 500, 1000):
        ab_, ap_ = AB[t], AB[t - 1]
        sg = sigma_eta(ab_, ap_, kip)
        c_ = math.sqrt(1 - ap_ - sg ** 2)
        x0 = rng.standard_normal(d); ep = rng.standard_normal(d); eph = ep + 0.3 * rng.standard_normal(d)
        xt_ = math.sqrt(ab_) * x0 + math.sqrt(1 - ab_) * ep
        f = (xt_ - math.sqrt(1 - ab_) * eph) / math.sqrt(ab_)
        mu_q = math.sqrt(ap_) * x0 + c_ * (xt_ - math.sqrt(ab_) * x0) / math.sqrt(1 - ab_)
        mu_p = math.sqrt(ap_) * f + c_ * (xt_ - math.sqrt(ab_) * f) / math.sqrt(1 - ab_)
        kl = float(((mu_q - mu_p) ** 2).sum() / (2 * sg ** 2))
        gam = (c_ - math.sqrt(ap_ * (1 - ab_) / ab_)) ** 2 / (2 * sg ** 2)
        gam_mak = 1 / (2 * d * sg ** 2 * ab_)
        e2 = float(((ep - eph) ** 2).sum())
        w_ddpm = (1 - ab_ / ap_) ** 2 / (2 * sg ** 2 * (ab_ / ap_) * (1 - ab_)) if kip == 1.0 else float("nan")
        print(f"eta = {kip}, t = {t:4d}: KL = {kl:.6f}; gamma_t ||.||^2 = {gam * e2:.6f} (gamma_t = {gam:.6g}); "
              f"makalenin (32) katsayısı 1/(2 d sigma^2 abar) = {gam_mak:.6g} ile {gam_mak * e2:.6f}"
              + (f"; DDPM ağırlığı beta^2/(2 sigma^2 alpha (1-abar)) = {w_ddpm:.6g}" if kip == 1.0 else ""))
t = 500
x0 = rng.standard_normal(d); ep = rng.standard_normal(d); eph = ep + 0.3 * rng.standard_normal(d)
xt_ = math.sqrt(AB[t]) * x0 + math.sqrt(1 - AB[t]) * ep
f = (xt_ - math.sqrt(1 - AB[t]) * eph) / math.sqrt(AB[t])
print(f"||x0 - f||^2 = (1 - abar)/abar ||eps - eps_hat||^2 kimliği (t = 500): "
      f"{float(((x0 - f) ** 2).sum()):.6f} / {(1 - AB[t]) / AB[t] * float(((ep - eph) ** 2).sum()):.6f}")

# 2d. ODE denklikleri, tek nokta ve Gauss verisi
print("--- 2d. Euler denklikleri, tek nokta ve Gauss verisinde hata ---")
c0 = 1.2                                            # tek nokta veri
s0 = 0.5                                            # Gauss verisi N(0, s0^2)
xT = 1.0
rho_t = np.sqrt((1 - AB) / AB)
sig2 = lambda t: AB[t] * s0 ** 2 + 1 - AB[t]


def ddim_skaler(eps_fonk, xT, S, sapka15=False):
    tau = zaman_dizisi(S)
    x = xT
    for i in range(S, 0, -1):
        t, tp = int(tau[i]), int(tau[i - 1])
        e = eps_fonk(x, t)
        xb = x / math.sqrt(AB[t])
        if sapka15:
            xb = xb + 0.5 * (rho_t[tp] ** 2 - rho_t[t] ** 2) / rho_t[t] * e
        else:
            xb = xb + (rho_t[tp] - rho_t[t]) * e
        x = xb * math.sqrt(AB[tp])
    return x


eps_dirac = lambda x, t: (x - math.sqrt(AB[t]) * c0) / math.sqrt(1 - AB[t])
eps_gauss = lambda x, t: math.sqrt(1 - AB[t]) * x / sig2(t)
xT_dirac = math.sqrt(AB[T]) * c0 + math.sqrt(1 - AB[T]) * 0.7
print("tek nokta verisi x0 = 1,2, x_T = sqrt(abar_T) 1,2 + sqrt(1 - abar_T) 0,7:")
for S in (1, 2, 10, 100):
    print(f"  S = {S:4d}: DDIM x0 = {ddim_skaler(eps_dirac, xT_dirac, S):.12f}, hata {abs(ddim_skaler(eps_dirac, xT_dirac, S) - c0):.2e}")
print("Gauss verisi N(0; 0,25), x_T = 1, tam eps*; tam ODE haritası x0 = x_T s0 / sigma_T (Ders 0011 alıştırma 2):")
x0_tam = xT * s0 / math.sqrt(sig2(T))
print(f"  x0_tam = {x0_tam:.8f}")
onceki = None
for S in (2, 5, 10, 20, 50, 100, 200, 1000):
    h13 = abs(ddim_skaler(eps_gauss, xT, S) - x0_tam)
    h15 = abs(ddim_skaler(eps_gauss, xT, S, True) - x0_tam)
    print(f"  S = {S:4d}: DDIM (13) hata {h13:.3e}, (15) hata {h15:.3e}"
          + (f", (13) oranı önceki/şimdi {onceki / h13:.2f}" if onceki else ""))
    onceki = h13
```

#### Bölüm 3: Ders 6.2, Konu 4 modeli ve DDPM ile DDIM cebiri

```
# ============================================================ 3. model, örnekleyici, DDPM ile cebir
baslik("3. Ders 0009 modeli ve DDIM örnekleyicisi")
cihaz = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
print(f"torch {torch.__version__}, cihaz {cihaz}, {torch.cuda.get_device_name(0) if cihaz == 'cuda' else ''}")
model, kayit = d9.ddpm_yukle(cihaz)
P = sum(p.numel() for p in model.parameters())
print(f"model: Ders 0009 U-Net, {P / 1e6:.2f} M parametre, kayıttan seçilen {kayit['secilen']}; eğitim yok, ağ aynı")
sk = torch.load(d9.SINIFLANDIRICI, map_location=cihaz, weights_only=False)
sinif = d9.Siniflandirici().to(cihaz)
sinif.load_state_dict(sk["durum"])
sinif.eval()
mu_ref, S_ref = sk["mu_egitim"], sk["sigma_egitim"]

import torchvision
tv_test = torchvision.datasets.MNIST(root=str(d9.VERI), train=False, download=True)
Xtest = (tv_test.data.float() / 255.0 * 2 - 1).unsqueeze(1).to(cihaz)

# DDPM Algoritma 2 (Ders 0009, denklem (11)) ortalaması = eta = 1 DDIM ortalaması (ağ çıktısında, float64)
with torch.no_grad():
    xb64 = Xtest[:64]
    en = 0.0
    for t in (1000, 800, 500, 200, 50, 10, 2):
        e0 = torch.randn(64, 1, 28, 28, device=cihaz, generator=torch.Generator(device=cihaz).manual_seed(t))
        xt_ = math.sqrt(AB[t]) * xb64 + math.sqrt(1 - AB[t]) * e0
        eh_ = eps_tahmin(model, xt_, t).double()
        xt64 = xt_.double()
        be = 1 - AB[t] / AB[t - 1]
        ddpm_ort = (1 / math.sqrt(AB[t] / AB[t - 1])) * (xt64 - be / math.sqrt(1 - AB[t]) * eh_)
        x0h_ = (xt64 - math.sqrt(1 - AB[t]) * eh_) / math.sqrt(AB[t])
        a0, ce, _ = adim_katsayilari(t, t - 1, 1.0)
        ddim_ort = a0 * x0h_ + ce * eh_
        en = max(en, float((ddpm_ort - ddim_ort).abs().max()))
    print(f"ağ çıktısıyla: DDPM Alg. 2 ortalaması ile eta = 1 DDIM ortalaması, 7 zaman adımında en büyük |fark| = {en:.2e}")
```

#### Bölüm 4: FID, eta ve adım sayısı

```
# ============================================================ 4. FID
baslik("4. FID: eta, sigma-şapka ve adım sayısı (1000 örnek, 3 tohum)")
N = 1000
taban = []
for tohum in range(5):
    sec = torch.randperm(len(Xtest), generator=torch.Generator().manual_seed(tohum))[:N]
    taban.append(d9.degerlendir(sinif, Xtest[sec.to(cihaz)], mu_ref, S_ref)[0])
print(f"taban: rastgele {N} gerçek test görüntüsü (5 alt küme) FID = {', '.join(f'{f:.2f}' for f in taban)}; "
      f"ortalama {np.mean(taban):.3f}, std {np.std(taban, ddof=1):.3f}")
print("(Ders 0009 FID'i; Inception FID'iyle karşılaştırılamaz. 1000 örnekte FID yukarı yanlıdır.)")


def xt_uret(tohum):
    g = torch.Generator(device=cihaz).manual_seed(100 + tohum)
    return torch.randn(N, 1, 28, 28, device=cihaz, generator=g)


def gurultu(tohum):
    return torch.Generator(device=cihaz).manual_seed(500 + tohum)


KIPLER = [(0.0, "eta=0 (DDIM)"), (0.5, "eta=0,5"), (1.0, "eta=1"), ("sapka", "sigma-şapka")]
SAYILAR = [10, 20, 50, 100]
TOHUMLAR = [0, 1, 2]
fid_t, sure_t, cikti0 = {}, {}, {}
for kip, ad in KIPLER:
    for S in SAYILAR:
        fl = []
        for k in TOHUMLAR:
            senk(); t1 = time.time()
            xs = ornekle(model, xt_uret(k), S, kip, gurultu(k))
            senk(); dt = time.time() - t1
            fl.append(d9.degerlendir(sinif, xs, mu_ref, S_ref)[0])
            if k == 0:
                sure_t[(kip, S)] = dt
                cikti0[(kip, S)] = xs
        fid_t[(kip, S)] = fl
    print(f"{ad:13s}: " + " | ".join(f"S={S}: {np.mean(fid_t[(kip, S)]):7.2f} ± {np.std(fid_t[(kip, S)], ddof=1):5.2f}" for S in SAYILAR))
print(f"zaman: tohum 0, {N} örnek; eta=0 S=10/20/50/100: "
      + ", ".join(f"{sure_t[(0.0, S)]:.2f} s" for S in SAYILAR))

# S = 1000 başvurular (tek tohum)
senk(); t1 = time.time()
x_ddim1000 = ornekle(model, xt_uret(0), 1000, 0.0)
senk(); sure_ddim1000 = time.time() - t1
fid_ddim1000 = d9.degerlendir(sinif, x_ddim1000, mu_ref, S_ref)[0]
senk(); t1 = time.time()
x_ddpm1000 = ornekle(model, xt_uret(0), 1000, "sapka", gurultu(0))
senk(); sure_ddpm1000 = time.time() - t1
fid_ddpm1000 = d9.degerlendir(sinif, x_ddpm1000, mu_ref, S_ref)[0]
print(f"S = 1000, tohum 0: DDIM (eta=0) FID {fid_ddim1000:.2f}, {sure_ddim1000:.1f} s ({1000 * sure_ddim1000 / N:.1f} ms/örnek); "
      f"DDPM (sigma-şapka, Ders 0009 örnekleyicisi) FID {fid_ddpm1000:.2f}, {sure_ddpm1000:.1f} s ({1000 * sure_ddpm1000 / N:.1f} ms/örnek)")
print("ms/örnek (tohum 0): " + ", ".join(f"S={S}: {1000 * sure_t[(0.0, S)] / N:.2f}" for S in SAYILAR)
      + f", S=1000: {1000 * sure_ddim1000 / N:.2f}")
print(f"hız: S = 1000 / S = 10 süre oranı {sure_ddim1000 / sure_t[(0.0, 10)]:.1f}; 1000 / 50: {sure_ddim1000 / sure_t[(0.0, 50)]:.1f}")
```

#### Bölüm 5: belirlenimcilik ve içerik tutarlılığı

```
# ============================================================ 5. belirlenimcilik ve içerik tutarlılığı
baslik("5. Belirlenimcilik ve x_T'nin taşıdığı içerik (tohum 0, 1000 örnek)")
xa = ornekle(model, xt_uret(0), 50, 0.0)
xb_ = ornekle(model, xt_uret(0), 50, 0.0)
print(f"eta = 0, S = 50, aynı x_T, iki çalıştırma: en büyük |fark| = {float((xa - xb_).abs().max()):.3e}, "
      f"bit düzeyinde eşit: {bool(torch.equal(xa, xb_))}")
xc = ornekle(model, xt_uret(0), 50, 1.0, gurultu(0))
xd = ornekle(model, xt_uret(0), 50, 1.0, torch.Generator(device=cihaz).manual_seed(900))
xe = ornekle(model, xt_uret(0), 50, 1.0, gurultu(0))
print(f"eta = 1, S = 50, aynı x_T, aynı gürültü tohumu: en büyük |fark| = {float((xc - xe).abs().max()):.3e}; "
      f"farklı gürültü tohumu: ortalama |fark| = {float((xc - xd).abs().mean()):.4f}")


@torch.no_grad()
def sinif_tahmin(x):
    return torch.cat([sinif(((x[i:i + 500].clamp(-1, 1) + 1) / 2)).argmax(1) for i in range(0, len(x), 500)])


def rmse01(a, b):
    return float((((a - b).clamp(-2, 2) / 2) ** 2).mean().sqrt())


ref_sinif = sinif_tahmin(x_ddim1000)
print("DDIM (eta=0) çıktısı ile S = 1000 DDIM çıktısı (aynı x_T): [0,1] ölçeğinde RMSE, sınıf uyumu")
uyum_s = {}
for S in SAYILAR:
    x = cikti0[(0.0, S)]
    uyum_s[S] = (rmse01(x, x_ddim1000), float((sinif_tahmin(x) == ref_sinif).float().mean()))
    print(f"  S = {S:4d}: RMSE {uyum_s[S][0]:.4f}, sınıf uyumu {uyum_s[S][1]:.3f}")
print(f"eta = 1, S = 50 iki farklı gürültü tohumu: RMSE {rmse01(xc, xd):.4f}, sınıf uyumu "
      f"{float((sinif_tahmin(xc) == sinif_tahmin(xd)).float().mean()):.3f}; eta = 1 ile S=1000 DDIM: "
      f"RMSE {rmse01(xc, x_ddim1000):.4f}, sınıf uyumu {float((sinif_tahmin(xc) == ref_sinif).float().mean()):.3f}")
print(f"sınıf uyumu rastgele eşleşme beklentisi ~ 0,10 (10 sınıf); farklı x_T ile S = 50 DDIM: "
      f"{float((sinif_tahmin(cikti0[(0.0, 50)]) == sinif_tahmin(ornekle(model, xt_uret(1), 50, 0.0))).float().mean()):.3f}")
```

#### Bölüm 6: alt dizi türü

```
# ============================================================ 6. alt dizi türü
baslik("6. Alt dizi: doğrusal ve kare (eta = 0, tohum 0)")
fid_kare = {}
for S in (10, 20, 50):
    xs = ornekle(model, xt_uret(0), S, 0.0, tur="kare")
    fid_kare[S] = d9.degerlendir(sinif, xs, mu_ref, S_ref)[0]
    print(f"S = {S:3d}: doğrusal FID {fid_t[(0.0, S)][0]:.2f}, kare FID {fid_kare[S]:.2f}; kare dizinin ilk üç adımı {zaman_dizisi(S, 'kare')[1:4].tolist()}")
```

#### Bölüm 7: DDIM tersine çevirme

```
# ============================================================ 7. tersine çevirme
baslik("7. DDIM tersine çevirme (500 test görüntüsü)")
x_gercek = Xtest[:500]
rec = {}
for S in (10, 20, 50, 100, 200, 500):
    zz = kodla(model, x_gercek, S)
    yk = ornekle(model, zz, S, 0.0)
    rec[S] = float((((yk - x_gercek) / 2) ** 2).mean())
    print(f"S = {S:3d}: kodlama + çözme, piksel başına MSE ([0,1] ölçeği) = {rec[S]:.6f}, kodlanan x_T: ort {float(zz.mean()):+.4f}, std {float(zz.std()):.4f}, "
          f"|x_T|/28 = {float(zz.flatten(1).norm(dim=1).mean()) / 28:.4f}")
zz = kodla(model, x_gercek[:200], 1000)
yk = ornekle(model, zz, 1000, 0.0)
rec[1000] = float((((yk - x_gercek[:200]) / 2) ** 2).mean())
print(f"S = 1000 (yalnız ilk 200 görüntü): MSE = {rec[1000]:.6f}, kodlanan x_T: ort {float(zz.mean()):+.4f}, std {float(zz.std()):.4f}, "
      f"|x_T|/28 = {float(zz.flatten(1).norm(dim=1).mean()) / 28:.4f}")
z50 = kodla(model, x_gercek, 50)
yk_ddpm = ornekle(model, z50, 50, 1.0, gurultu(0))
print(f"S = 50: kodlama DDIM, çözme eta = 1: MSE = {float((((yk_ddpm - x_gercek) / 2) ** 2).mean()):.6f} (DDIM çözme: {rec[50]:.6f})")
print(f"yeniden kurulan görüntünün sınıfı gerçekle aynı: S = 50: {float((sinif_tahmin(ornekle(model, z50, 50, 0.0)) == sinif_tahmin(x_gercek)).float().mean()):.3f}")
print(f"karşılaştırma: makale Tablo 2 (CIFAR-10): S = 10 -> 0,014; 50 -> 0,0023; 1000 -> 0,0001 (farklı veri ve model)")
yk50 = ornekle(model, z50, 50, 0.0)
```

#### Bölüm 8: gizil gürültüde ara değerleme

```
# ============================================================ 8. ara değerleme
baslik("8. Gizil gürültüde ara değerleme (S = 50, eta = 0)")


def slerp(a, b, lam):
    om = torch.acos((a.flatten() @ b.flatten()) / (a.norm() * b.norm()))
    return (torch.sin((1 - lam) * om) * a + torch.sin(lam * om) * b) / torch.sin(om)


lams = [i / 8 for i in range(9)]
g = torch.Generator(device=cihaz).manual_seed(77)
cift = [torch.randn(2, 1, 28, 28, device=cihaz, generator=g) for _ in range(8)]
lin_n, sl_n, lin_g, sl_g = [], [], [], []
ara = {}
for j, (a, b) in enumerate(cift):
    zl = torch.stack([(1 - l) * a + l * b for l in lams])
    zs = torch.stack([slerp(a, b, l) for l in lams])
    xl = ornekle(model, zl, 50, 0.0)
    xs_ = ornekle(model, zs, 50, 0.0)
    lin_n.append(float(zl[4].norm())); sl_n.append(float(zs[4].norm()))
    pl = torch.softmax(sinif((xl[4:5].clamp(-1, 1) + 1) / 2), 1).max().item()
    ps = torch.softmax(sinif((xs_[4:5].clamp(-1, 1) + 1) / 2), 1).max().item()
    lin_g.append(pl); sl_g.append(ps)
    ara[j] = (xl, xs_)
print(f"|x_T|: uçlar ort. {np.mean([float(a.norm()) for a, b in cift]):.2f} (beklenen sqrt(784) = 28); λ=0,5'te doğrusal {np.mean(lin_n):.2f}, küresel {np.mean(sl_n):.2f}")
print(f"λ = 0,5 örneğinde sınıflandırıcının en büyük olasılığı (8 çift ort.): doğrusal {np.mean(lin_g):.3f}, küresel {np.mean(sl_g):.3f}")
print(f"λ = 0,5 örneklerinin piksel std'si (8 çift ort.): doğrusal {np.mean([float(ara[j][0][4].std()) for j in ara]):.3f}, "
      f"küresel {np.mean([float(ara[j][1][4].std()) for j in ara]):.3f}; uç örnekler {np.mean([float(ara[j][1][0].std()) for j in ara]):.3f}")
```

#### Bölüm 9: şekiller

```
# ============================================================ 9. şekiller
baslik("9. Şekiller")
# ornekler: satırlar (S, eta) ; sütun: aynı 10 x_T
satirlar, etiket = [], []
for S in (10, 20, 50):
    for kip, ad in KIPLER[:3]:
        satirlar.append(d9.izgara(cikti0[(kip, S)][:10], 1)); etiket.append(f"S={S}, {ad}")
satirlar.append(d9.izgara(x_ddim1000[:10], 1)); etiket.append("S=1000, eta=0")
big = np.concatenate(satirlar, axis=0)
fig, ax = plt.subplots(figsize=(6.2, 7.2))
ax.imshow(big, cmap="gray", vmin=0, vmax=1)
ax.set_yticks([14 + 28 * i for i in range(len(etiket))]); ax.set_yticklabels(etiket, fontsize=8)
ax.set_xticks([]); ax.set_title("Aynı 10 başlangıç gürültüsü x_T, farklı (S, eta)", fontsize=10)
fig.tight_layout(); fig.savefig(CIKTI / "0012_ornekler.png", dpi=130); plt.close(fig)

fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4))
for (kip, ad), r in zip(KIPLER, ("C0", "C2", "C3", "C1")):
    mu = [np.mean(fid_t[(kip, S)]) for S in SAYILAR]; sd = [np.std(fid_t[(kip, S)], ddof=1) for S in SAYILAR]
    a1.errorbar(SAYILAR, mu, yerr=sd, marker="o", color=r, label=ad, capsize=3)
a1.axhline(fid_ddpm1000, color="k", ls="--", lw=1, label=f"DDPM S=1000 ({fid_ddpm1000:.1f})")
a1.axhline(float(np.mean(taban)), color="gray", ls=":", lw=1, label=f"gerçek veri tabanı ({np.mean(taban):.1f})")
a1.set_xscale("log"); a1.set_yscale("log"); a1.set_xlabel("örnekleme adımı S (ağ çağrısı)"); a1.set_ylabel("FID (1000 örnek)")
a1.set_title("FID ve adım sayısı (3 tohum, ±1 std)"); a1.legend(fontsize=8)
Sk = sorted(rec)  # S = 1000: 200 görüntü
a2.plot(Sk, [rec[S] for S in Sk], "o-", color="C0")
a2.set_xscale("log"); a2.set_yscale("log"); a2.set_xlabel("S (kodlama ve çözme adımı)"); a2.set_ylabel("piksel başına MSE ([0,1] ölçeği)")
a2.set_title("DDIM tersine çevirme: geri kurma hatası")
fig.tight_layout(); fig.savefig(CIKTI / "0012_fid_geri_kurma.png", dpi=130); plt.close(fig)

satirlar = []
for j in (0, 1):
    satirlar.append(d9.izgara(ara[j][0], 1)); satirlar.append(d9.izgara(ara[j][1], 1))
fig, ax = plt.subplots(figsize=(7.5, 3.4))
ax.imshow(np.concatenate(satirlar, axis=0), cmap="gray", vmin=0, vmax=1)
ax.set_yticks([14 + 28 * i for i in range(4)]); ax.set_yticklabels(["doğrusal 1", "küresel 1", "doğrusal 2", "küresel 2"], fontsize=8)
ax.set_xticks([14 + 28 * i for i in range(9)]); ax.set_xticklabels([f"{l:.3g}".replace(".", ",") for l in lams], fontsize=8)
ax.set_xlabel("λ"); ax.set_title("x_T ara değerlemesi, DDIM S=50", fontsize=10)
fig.tight_layout(); fig.savefig(CIKTI / "0012_interpolasyon.png", dpi=130); plt.close(fig)

fig, ax = plt.subplots(1, 3, figsize=(10, 2.6))
ax[0].imshow(d9.izgara(x_gercek[:8], 1), cmap="gray", vmin=0, vmax=1); ax[0].set_title("gerçek", fontsize=9)
ax[1].imshow(d9.izgara(z50[:8], 1), cmap="gray"); ax[1].set_title("kodlanan x_T (S=50)", fontsize=9)
ax[2].imshow(d9.izgara(yk50[:8], 1), cmap="gray", vmin=0, vmax=1); ax[2].set_title("yeniden kurulan", fontsize=9)
for a in ax:
    a.axis("off")
fig.tight_layout(); fig.savefig(CIKTI / "0012_kodlama.png", dpi=130); plt.close(fig)
print("şekiller: 0012_ornekler.png, 0012_fid_geri_kurma.png, 0012_interpolasyon.png, 0012_kodlama.png")
print(f"tepe GPU belleği {torch.cuda.max_memory_allocated() / 2**30:.2f} GB" if cihaz == "cuda" else "")
print(f"toplam süre: {time.time() - T0:.1f} sn")
```

#### Çıktı

Aşağıdaki çıktı `asama-6/kod/cikti/0012_cikti.txt` dosyasından birebir alınmıştır.

```
======================================================================
1. Elle örnek: tek bir DDIM adımı (skaler)
======================================================================
abar_t = 0.5, abar_(t-1) = 0.8, alpha_t = abar_t/abar_(t-1) = 0.625, beta_t = 0.375
sqrt(abar_t) = 0.707107, sqrt(1 - abar_t) = 0.707107, sqrt(abar_(t-1)) = 0.894427, sqrt(1 - abar_(t-1)) = 0.447214
x_t = 0.9, eps_hat = 0.4 -> x0_hat = (x_t - sqrt(1-abar_t) eps_hat)/sqrt(abar_t) = 0.872792
tahmin edilen x0 terimi: sqrt(abar_(t-1)) x0_hat = 0.780649
eta = 0.0: sigma^2 = 0.000000, sigma = 0.000000, yön katsayısı sqrt(1 - abar_(t-1) - sigma^2) = 0.447214, yön terimi = 0.178885, belirleyici kısım = 0.959535
eta = 0.5: sigma^2 = 0.037500, sigma = 0.193649, yön katsayısı sqrt(1 - abar_(t-1) - sigma^2) = 0.403113, yön terimi = 0.161245, belirleyici kısım = 0.941894
eta = 1.0: sigma^2 = 0.150000, sigma = 0.387298, yön katsayısı sqrt(1 - abar_(t-1) - sigma^2) = 0.223607, yön terimi = 0.089443, belirleyici kısım = 0.870092
DDPM sonsalı (DDPM (7)): mu_tilde = 0.870092, beta_tilde = 0.150000; eta = 1 DDIM ortalaması 0.870092, sigma^2 = 0.150000
ODE biçimi (13): xbar_t = 1.272792, rho_t = 1.000000, rho_(t-1) = 0.500000, xbar_(t-1) = xbar_t + (rho_(t-1) - rho_t) eps_hat = 1.072792, x_(t-1) = 0.959535 (eta = 0 ile aynı)
makale (15) (rho^2 üzerinden Euler): xbar_(t-1) = 1.122792, x_(t-1) = 1.004256
tersine çevirme, eps sabit: x0_hat' = 0.872792, x_t' = 0.900000 (başlangıç 0.9)
tersine çevirme, eps = 0,45 (ağ x_(t-1)'de başka eps verir): x_t' = 0.917678, hata 0.017678
açı gösterimi abar = cos^2(theta): theta_t = 45.0000 derece, theta_(t-1) = 26.5651 derece
alt dizi S = 10 (doğrusal): [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]
alt dizi S = 10 (kare): [10, 40, 90, 160, 250, 360, 490, 640, 810, 1000]
alt dizi S = 50 (doğrusal): ilk 5 = [20, 40, 60, 80, 100], son = 1000
S = 10 ilk adım 1000 -> 900: abar_1000 = 4.0358e-05, abar_900 = 0.000275; katsayılar a0, ce, sg (eta = 0) = (0.016589, 0.999862, 0.0)
S = 10 son adım 100 -> 0: abar_100 = 0.897018; eta = 1: a0, ce, sg = (1.0, 0.0, 0.0)

======================================================================
2. Makale denetimleri (CPU, float64)
======================================================================
--- 2a. Lemma 1 (Ek B, (22)-(28)): q_sigma marjinalleri ---
eta = 0.0: tam özyineleme, t = 999..0 üzerinde teoriden en büyük sapma 2.33e-15
eta = 0.5: tam özyineleme, t = 999..0 üzerinde teoriden en büyük sapma 2.55e-15
eta = 1.0: tam özyineleme, t = 999..0 üzerinde teoriden en büyük sapma 1.55e-15
eta = 0.0: Monte Carlo (200000 yol) t=500: ort 0.4206 (kuram 0.4205), var 0.9236 (kuram 0.9214); std. hata: ort 0.0021, var 0.0029; t = 0: ort 1.5000 (kuram 1.5), std 0.0000 (kuram 0)
eta = 1.0: Monte Carlo (200000 yol) t=500: ort 0.4247 (kuram 0.4205), var 0.9161 (kuram 0.9214); std. hata: ort 0.0021, var 0.0029; t = 0: ort 1.5000 (kuram 1.5), std 0.0000 (kuram 0)
--- 2b. eta = 1 ve DDPM sonsalı (DDPM (7)) ---
x0 katsayısı, x_t katsayısı ve varyans: DDPM (6)-(7) ile en büyük fark 6.33e-15
1 - abar' - sigma^2 (eta = 1) = abar (1 - abar')^2 / (abar' (1 - abar)) kapalı biçimi, t = 500: 0.91058438 / 0.91058438
--- 2c. Teorem 1: KL = gamma ||eps - eps_hat||^2 ---
eta = 0.5, t =    2: KL = 0.496264; gamma_t ||.||^2 = 0.496264 (gamma_t = 1.12434); makalenin (32) katsayısı 1/(2 d sigma^2 abar) = 7336.77 ile 3238.331308
eta = 0.5, t =  100: KL = 0.004985; gamma_t ||.||^2 = 0.004985 (gamma_t = 0.0161158); makalenin (32) katsayısı 1/(2 d sigma^2 abar) = 219.17 ile 67.788946
eta = 0.5, t =  500: KL = 0.009053; gamma_t ||.||^2 = 0.009053 (gamma_t = 0.00862782); makalenin (32) katsayısı 1/(2 d sigma^2 abar) = 507.397 ile 532.380190
eta = 0.5, t = 1000: KL = 0.004951; gamma_t ||.||^2 = 0.004951 (gamma_t = 0.0160173); makalenin (32) katsayısı 1/(2 d sigma^2 abar) = 495561 ile 153177.153557
eta = 1.0, t =    2: KL = 0.222253; gamma_t ||.||^2 = 0.222253 (gamma_t = 0.599672); makalenin (32) katsayısı 1/(2 d sigma^2 abar) = 1834.19 ile 679.797860; DDPM ağırlığı beta^2/(2 sigma^2 alpha (1-abar)) = 0.599672
eta = 1.0, t =  100: KL = 0.004409; gamma_t ||.||^2 = 0.004409 (gamma_t = 0.010267); makalenin (32) katsayısı 1/(2 d sigma^2 abar) = 54.7924 ile 23.528461; DDPM ağırlığı beta^2/(2 sigma^2 alpha (1-abar)) = 0.010267
eta = 1.0, t =  500: KL = 0.003389; gamma_t ||.||^2 = 0.003389 (gamma_t = 0.0055082); makalenin (32) katsayısı 1/(2 d sigma^2 abar) = 126.849 ile 78.053580; DDPM ağırlığı beta^2/(2 sigma^2 alpha (1-abar)) = 0.0055082
eta = 1.0, t = 1000: KL = 0.006245; gamma_t ||.||^2 = 0.006245 (gamma_t = 0.0102045); makalenin (32) katsayısı 1/(2 d sigma^2 abar) = 123890 ile 75819.916900; DDPM ağırlığı beta^2/(2 sigma^2 alpha (1-abar)) = 0.0102045
||x0 - f||^2 = (1 - abar)/abar ||eps - eps_hat||^2 kimliği (t = 500): 1.667106 / 1.667106
--- 2d. Euler denklikleri, tek nokta ve Gauss verisinde hata ---
tek nokta verisi x0 = 1,2, x_T = sqrt(abar_T) 1,2 + sqrt(1 - abar_T) 0,7:
  S =    1: DDIM x0 = 1.200000000000, hata 2.89e-15
  S =    2: DDIM x0 = 1.200000000000, hata 2.22e-16
  S =   10: DDIM x0 = 1.200000000000, hata 2.22e-16
  S =  100: DDIM x0 = 1.200000000000, hata 0.00e+00
Gauss verisi N(0; 0,25), x_T = 1, tam eps*; tam ODE haritası x0 = x_T s0 / sigma_T (Ders 0011 alıştırma 2):
  x0_tam = 0.50000757
  S =    2: DDIM (13) hata 4.285e-01, (15) hata 3.969e+01
  S =    5: DDIM (13) hata 2.375e-01, (15) hata 8.786e+00, (13) oranı önceki/şimdi 1.80
  S =   10: DDIM (13) hata 1.301e-01, (15) hata 2.385e+00, (13) oranı önceki/şimdi 1.83
  S =   20: DDIM (13) hata 6.864e-02, (15) hata 7.724e-01, (13) oranı önceki/şimdi 1.89
  S =   50: DDIM (13) hata 2.860e-02, (15) hata 2.320e-01, (13) oranı önceki/şimdi 2.40
  S =  100: DDIM (13) hata 1.456e-02, (15) hata 1.053e-01, (13) oranı önceki/şimdi 1.96
  S =  200: DDIM (13) hata 7.375e-03, (15) hata 5.019e-02, (13) oranı önceki/şimdi 1.97
  S = 1000: DDIM (13) hata 1.512e-03, (15) hata 9.659e-03, (13) oranı önceki/şimdi 4.88

======================================================================
3. Ders 0009 modeli ve DDIM örnekleyicisi
======================================================================
torch 2.15.0+cu132, cihaz cuda, NVIDIA GeForce RTX 5070 Ti
model: Ders 0009 U-Net, 3.83 M parametre, kayıttan seçilen EMA 0,999; eğitim yok, ağ aynı
ağ çıktısıyla: DDPM Alg. 2 ortalaması ile eta = 1 DDIM ortalaması, 7 zaman adımında en büyük |fark| = 4.66e-15

======================================================================
4. FID: eta, sigma-şapka ve adım sayısı (1000 örnek, 3 tohum)
======================================================================
taban: rastgele 1000 gerçek test görüntüsü (5 alt küme) FID = 4.28, 6.43, 6.87, 4.73, 4.87; ortalama 5.434, std 1.141
(Ders 0009 FID'i; Inception FID'iyle karşılaştırılamaz. 1000 örnekte FID yukarı yanlıdır.)
eta=0 (DDIM) : S=10:   16.69 ±  1.61 | S=20:    8.90 ±  0.74 | S=50:    6.40 ±  0.49 | S=100:    5.94 ±  0.38
eta=0,5      : S=10:   19.02 ±  0.31 | S=20:   10.97 ±  1.35 | S=50:    7.69 ±  1.25 | S=100:    6.56 ±  1.50
eta=1        : S=10:   21.91 ±  1.05 | S=20:    9.29 ±  1.22 | S=50:    7.46 ±  0.66 | S=100:    5.92 ±  0.50
sigma-şapka  : S=10:   43.71 ±  2.22 | S=20:   16.32 ±  2.11 | S=50:    8.44 ±  1.07 | S=100:    6.08 ±  0.33
zaman: tohum 0, 1000 örnek; eta=0 S=10/20/50/100: 0.77 s, 1.46 s, 3.52 s, 7.07 s
S = 1000, tohum 0: DDIM (eta=0) FID 5.93, 71.1 s (71.1 ms/örnek); DDPM (sigma-şapka, Ders 0009 örnekleyicisi) FID 4.90, 71.4 s (71.4 ms/örnek)
ms/örnek (tohum 0): S=10: 0.77, S=20: 1.46, S=50: 3.52, S=100: 7.07, S=1000: 71.08
hız: S = 1000 / S = 10 süre oranı 92.0; 1000 / 50: 20.2

======================================================================
5. Belirlenimcilik ve x_T'nin taşıdığı içerik (tohum 0, 1000 örnek)
======================================================================
eta = 0, S = 50, aynı x_T, iki çalıştırma: en büyük |fark| = 0.000e+00, bit düzeyinde eşit: True
eta = 1, S = 50, aynı x_T, aynı gürültü tohumu: en büyük |fark| = 0.000e+00; farklı gürültü tohumu: ortalama |fark| = 0.3286
DDIM (eta=0) çıktısı ile S = 1000 DDIM çıktısı (aynı x_T): [0,1] ölçeğinde RMSE, sınıf uyumu
  S =   10: RMSE 0.0711, sınıf uyumu 0.897
  S =   20: RMSE 0.0469, sınıf uyumu 0.946
  S =   50: RMSE 0.0263, sınıf uyumu 0.982
  S =  100: RMSE 0.0158, sınıf uyumu 0.993
eta = 1, S = 50 iki farklı gürültü tohumu: RMSE 0.3591, sınıf uyumu 0.094; eta = 1 ile S=1000 DDIM: RMSE 0.3587, sınıf uyumu 0.096
sınıf uyumu rastgele eşleşme beklentisi ~ 0,10 (10 sınıf); farklı x_T ile S = 50 DDIM: 0.096

======================================================================
6. Alt dizi: doğrusal ve kare (eta = 0, tohum 0)
======================================================================
S =  10: doğrusal FID 18.47, kare FID 27.95; kare dizinin ilk üç adımı [10, 40, 90]
S =  20: doğrusal FID 9.75, kare FID 12.80; kare dizinin ilk üç adımı [3, 10, 23]
S =  50: doğrusal FID 6.97, kare FID 7.74; kare dizinin ilk üç adımı [1, 2, 4]

======================================================================
7. DDIM tersine çevirme (500 test görüntüsü)
======================================================================
S =  10: kodlama + çözme, piksel başına MSE ([0,1] ölçeği) = 0.016017, kodlanan x_T: ort +0.0617, std 0.2745, |x_T|/28 = 0.2782
S =  20: kodlama + çözme, piksel başına MSE ([0,1] ölçeği) = 0.005052, kodlanan x_T: ort +0.0695, std 0.3318, |x_T|/28 = 0.3346
S =  50: kodlama + çözme, piksel başına MSE ([0,1] ölçeği) = 0.001184, kodlanan x_T: ort +0.0696, std 0.4085, |x_T|/28 = 0.4088
S = 100: kodlama + çözme, piksel başına MSE ([0,1] ölçeği) = 0.000521, kodlanan x_T: ort +0.0648, std 0.4651, |x_T|/28 = 0.4639
S = 200: kodlama + çözme, piksel başına MSE ([0,1] ölçeği) = 0.000115, kodlanan x_T: ort +0.0578, std 0.5221, |x_T|/28 = 0.5199
S = 500: kodlama + çözme, piksel başına MSE ([0,1] ölçeği) = 0.000015, kodlanan x_T: ort +0.0466, std 0.5922, |x_T|/28 = 0.5894
S = 1000 (yalnız ilk 200 görüntü): MSE = 0.000008, kodlanan x_T: ort +0.0389, std 0.6294, |x_T|/28 = 0.6264
S = 50: kodlama DDIM, çözme eta = 1: MSE = 0.128790 (DDIM çözme: 0.001184)
yeniden kurulan görüntünün sınıfı gerçekle aynı: S = 50: 0.976
karşılaştırma: makale Tablo 2 (CIFAR-10): S = 10 -> 0,014; 50 -> 0,0023; 1000 -> 0,0001 (farklı veri ve model)

======================================================================
8. Gizil gürültüde ara değerleme (S = 50, eta = 0)
======================================================================
|x_T|: uçlar ort. 28.06 (beklenen sqrt(784) = 28); λ=0,5'te doğrusal 19.92, küresel 28.14
λ = 0,5 örneğinde sınıflandırıcının en büyük olasılığı (8 çift ort.): doğrusal 0.979, küresel 0.991
λ = 0,5 örneklerinin piksel std'si (8 çift ort.): doğrusal 0.515, küresel 0.590; uç örnekler 0.538

======================================================================
9. Şekiller
======================================================================
şekiller: 0012_ornekler.png, 0012_fid_geri_kurma.png, 0012_interpolasyon.png, 0012_kodlama.png
tepe GPU belleği 1.09 GB
toplam süre: 462.5 sn
```

![Aynı on başlangıç gürültüsünden S eşittir 10, 20, 50 ve eta 0, 0,5, 1 için üretilen MNIST rakamları; eta sıfır satırları S ne olursa olsun aynı rakamlara benzer](gorsel/k3-sek-04.png)

*Şekil 4. Aynı 10 başlangıç gürültüsü `x_T`; satırlar (*S*, *η*) çiftleri, son satır *S* = 1000, *η* = 0. *η* = 0 satırları (*S* = 10, 20, 50, 1000) aynı rakamları verir; *S* arttıkça yalnız ayrıntı keskinleşir. *η* = 0,5 ve *η* = 1 satırları başka rakamlara gider: `x_T` örneği artık belirlemez.*

![Sol: adım sayısına göre FID, dört örnekleyici; sağ: tersine çevirme geri kurma hatası adım sayısına göre log-log](gorsel/k3-sek-05.png)

*Şekil 5. Sol: FID (1000 örnek, 3 tohum, ±1 standart sapma). *S* = 10'da *σ̂* çöker (43,71), *η* = 0 en iyidir (16,69). *S* ≥ 50'de dört eğri gerçek veri tabanına (5,4) yaklaşır. Sağ: kodlama + çözme hatası; *S* on kat artınca hata yaklaşık 30 kat düşer (*S* = 10: 0,0160, *S* = 100: 0,00052).*

![İki x_T çifti için doğrusal ve küresel ara değerleme satırları, her biri lambda sıfırdan bire dokuz örnek](gorsel/k3-sek-06.png)

*Şekil 6. `x_T` ara değerlemesi, DDIM *S* = 50. İki çift, her çift için doğrusal ve küresel. Rakam şekli *λ* ile akıcı değişir. İki yöntem arasındaki görsel fark küçüktür; sayısal fark norm ve sınıflandırıcı güvenindedir (çıktı bölüm 8).*

![Üç panel: sekiz gerçek test görüntüsü, DDIM ile kodlanan x_T gürültü desenleri ve yeniden kurulan görüntüler](gorsel/k3-sek-07.png)

*Şekil 7. Sekiz test görüntüsünün DDIM kodlaması (*S* = 50) ve yeniden kurulması. Orta panelde kodlanan `x_T` gürültüye benzer ama gerçek gürültüden soluktur (çıktı bölüm 7: std 0,41). Sağda yeniden kurulan görüntüler gerçekle aynıdır (MSE 0,001184).*

#### Çıktıyı oku

- **Bölüm 1: elle örnek.** A-F bölümlerindeki bütün sayılar buradadır. *η* = 1 ortalaması 0,870092, DDPM sonsalı 0,870092; varyans 0,15. *η* = 0 adımı ve ODE biçimi 0,959535 verir; (15) 1,004256 verir.
- **Bölüm 2: makale denetimleri.** Lemma 1: üç *η* için 999 adımlık moment özyinelemesi teoriden en çok 2,55×10⁻¹⁵ sapar; Monte Carlo (200 000 yol) *t* = 500'de *η* = 0 için ortalama 0,4206 (kuram 0,4205), varyans 0,9236 (0,9214); *η* = 1 için 0,4247 ve 0,9161 (standart hata 0,0021 ve 0,0029): iki standart hata içinde, kuramla tutarlı. *η* = 1 katsayıları DDPM (6)-(7)'den en çok 6,33×10⁻¹⁵ farklı. Teorem 1: KL ile *γ*ₜ‖*ε* − *ε̂*‖² her satırda 6 basamak aynı; makalenin yazdığı katsayı (1/(2*dσ*²*ᾱ*)) farklı sayılar verir. ODE: tek noktada hata ≤ 3×10⁻¹⁵; Gauss verisinde (13) birinci mertebe, (15) *S* = 2'de 39,7, *S* = 1000'de 0,00966 hata verir.
- **Bölüm 3: ağ çıktısında DDPM = DDIM(*η* = 1).** Ders 6.2, Konu 4 algoritmasının ortalaması ile (12)'nin *η* = 1 hâlinin ortalaması yedi zaman adımında 4,66×10⁻¹⁵ içinde aynı. Yani *η* = 1 ve Ders 6.2, Konu 4 örnekleyicisi aynı ortalamayı kullanır; fark gürültüde (*β̃* ve *β*).
- **Bölüm 4: FID ve süre.** *S* = 10'da *η* = 0: 16,69 ± 1,61; *η* = 0,5: 19,02 ± 0,31; *η* = 1: 21,91 ± 1,05; *σ̂*: 43,71 ± 2,22. *S* = 20'de *η* = 0 ve *η* = 1 birbirinden ayırt edilemez (8,90 ± 0,74 ve 9,29 ± 1,22); *σ̂* hâlâ kötü (16,32). *S* = 100'de dördü de 5,9-6,6 aralığında, gerçek tabana (5,43) yakın. S = 1000: DDIM 5,93, DDPM (*σ̂*) 4,90 (tek tohum; fark 1,03, gerçek veri alt kümelerinin standart sapması 1,14 düzeyinde: ayırt edilemez). Süre: *S* = 10, 20, 50, 100, 1000 için örnek başına 0,77; 1,46; 3,52; 7,07; 71,08 ms: ağ çağrısı sayısıyla doğrusal (*S* = 1000 ile *S* = 10 süre oranı 92). Hız kazancı *S* = 50'de 20 kat, FID bedeli: *S* = 50'de 6,40 (3 tohum ortalaması), *S* = 1000 DDIM'de 5,93 (tek tohum). Makale Tablo 1 (CIFAR-10, Inception FID) aynı sırayı verir: *S* = 10'da *η* = 0 13,36, *η* = 1 41,07, *σ̂* 367,43; *S* = 50'de 4,67, 8,01, 32,72; *S* = 1000'de 4,04, 4,73, 3,17. Yani az adımda *η* = 0 en iyi, *σ̂* en kötü; *S* = 1000'de *σ̂* hafif öndedir. Makale 10×-50× hızlanma ve süre-adım doğrusallığı (Şekil 4) bildirir; bizim ölçümümüz aynı doğrusallığı verir.
- **Bölüm 5: belirlenimcilik.** *η* = 0: aynı `x_T` ile iki çalıştırma bit düzeyinde aynı. *η* = 1 aynı gürültü tohumuyla aynı; farklı tohumla ortalama |fark| = 0,3286 ve sınıf uyumu 0,094 (rastgele eşleşme ≈ 0,10): *η* = 1'de `x_T` sınıfı belirlemez. DDIM çıktısı *S* = 1000 ile karşılaştırılınca: *S* = 10: RMSE 0,0711, sınıf uyumu 0,897; *S* = 20: 0,0469, 0,946; *S* = 50: 0,0263, 0,982; *S* = 100: 0,0158, 0,993. Farklı `x_T` ile *S* = 50: 0,096 (şans düzeyi). Yani `x_T` rakamı belirler; *S* yalnız ayrıntıyı.
- **Bölüm 6: alt dizi.** Bu modelde kare dizi doğrusaldan kötü: *S* = 10'da FID 27,95 ve 18,47; *S* = 20'de 12,80 ve 9,75; *S* = 50'de 7,74 ve 6,97 (tek tohum). Kare dizi küçük *t*'lere yığılır (ilk üç adım 10, 40, 90); makale CIFAR-10'da kareyi seçmişti, MNIST'te doğrusal iyidir. Tek tohum olduğu için *S* = 50 farkı (0,77) yorumlanmaz.
- **Bölüm 7: tersine çevirme.** Kodlama + çözme MSE'si ([0,1] ölçeği): *S* = 10: 0,016017; 20: 0,005052; 50: 0,001184; 100: 0,000521; 200: 0,000115; 500: 0,000015; 1000 (ilk 200 görüntü): 0,000008. Makale Tablo 2 (CIFAR-10): 0,014'ten 0,0001'e; aynı eğilim, farklı veri ve model. Kodlama DDIM, çözme *η* = 1 olunca MSE 0,128790: gürültü yeniden eklenince görüntü geri gelmez. **Uyarı:** kodlanan `x_T`'nin std'si 1 değil: *S* = 10'da 0,27, *S* = 50'de 0,41, *S* = 500'de 0,59, *S* = 1000'de 0,63. Kodlanan `x_T`, 𝒩(0, *I*) örneği değildir. Olası neden: Euler adımları *ρ* ekseninin son bölgesinde (60'tan 157'ye, Şekil 3) çok uzundur; bu varsayımı ayrıca sınamadım. Kod, geri kurma için yeterlidir; `x_T` üzerinde istatistiksel işlem (gürültü uzayında düzenleme, örnekleme) için dikkat gerekir.
- **Bölüm 8: ara değerleme.** Uç noktaların normu 28,06 (√(784) = 28). *λ* = 0,5'te doğrusal ara değerlemenin normu 19,92 (kuram 19,80); küresel 28,14. Sınıflandırıcının en büyük olasılığı *λ* = 0,5'te doğrusalda 0,979, küreselde 0,991; piksel std'si 0,515 ile 0,590 (uç örnekler 0,538). Doğrusal ara değerleme normu küçültür, orta örnekler daha soluk ve belirsiz çıkar; fark MNIST'te küçük ama yönü teoriyle uyumlu (8 çift).

### Sık yapılan hatalar

**Hata 1: Makalenin αₜ'sini DDPM'in αₜ'siyle karıştırmak.** Belirti: (12)'de *α*ₜ yerine tek adım katsayısı konur ve örnekler bozulur. Neden: DDIM makalesinde *α*ₜ kümülatif çarpımdır (DDPM'in *ᾱ*ₜ'si). Elle örnekte *ᾱ*ₜ = 0,5 yerine *α*ₜ = 0,625 koyarsan *x̂*₀ = (0,9 − √(0,375)·0,4)/√(0,625) = 0,828581 çıkar; doğrusu 0,872792. Düzeltme: koda *ᾱ* dizisini (`cumprod`) ver; *ᾱ*₀ = 1 ekle (kodda `AB[0] = 1`).

**Hata 2: "DDPM" ile "η = 1"i aynı sanmak.** Belirti: Ders 6.2, Konu 4 örnekleyicisiyle DDIM *η* = 1 sonuçları tutmaz. Neden: iki örnekleyici aynı ortalamayı kullanır (çıktı bölüm 3: fark 4,66×10⁻¹⁵) ama gürültüleri farklıdır: Ders 6.2, Konu 4 *σ̂*ₜ² = *β*ₜ, *η* = 1 ise *β̃*ₜ ≤ *β*ₜ kullanır. Elle örnekte *β*ₜ = 0,375, *β̃*ₜ = 0,15. Etkisi az adımda büyüktür: *S* = 10'da FID 43,71 (*σ̂*) ve 21,91 (*η* = 1); *S* = 1000'de ikisi de tabanın içinde. Düzeltme: "DDPM" derken hangi gürültüyü kullandığını yaz; *σ̂* ve *η* = 1 ayrı satırlardır (Tablo 1, makale).

**Hata 3: σ̂'yı (12)'ye doğrudan koymak.** Belirti: `NaN` ya da kök hatası. Neden: (12)'nin yön katsayısı √(1 − *ᾱ*′ − *σ*²)'dir ve *σ*² ≤ 1 − *ᾱ*′ şarttır. Son adımda *ᾱ*′ = 1 olduğundan 1 − *ᾱ*′ = 0 ve *σ̂*² = 1 − *ᾱ*₁₀₀/1 = 1 − 0,897018 = 0,102982 (*S* = 10, son adım) kökü negatif yapar. Düzeltme: *σ̂* için ortalamayı *η* = 1 katsayılarıyla kur, yalnız eklenen gürültünün std'sini *σ̂*ₜ yap (makale Ek D.3); kodda `"sapka"` kipi böyledir ve son adımda gürültü eklemez (Ders 6.2, Konu 4'teki *t* = 1 kuralı).

**Hata 4: 1000 örnekli FID'den "DDPM DDIM'den iyi" sonucu çıkarmak.** Belirti: "S = 1000'de DDPM 4,90, DDIM 5,93; DDPM daha iyi." Neden: 1000 gerçek test görüntüsünün FID'i 4,28-6,87 arasında oynar (ortalama 5,43, std 1,14); DDPM'in 4,90'ı bu taban aralığındadır, yani ayırt edilebilir fark yoktur. Tek tohum ve 1000 örnekle ≤ 1-2 birimlik fark yorumlanmaz. Düzeltme: birkaç tohum, daha çok örnek, gerçek veri tabanını raporla; fark taban gürültüsünün altındaysa "ayırt edilemez" yaz. Makale de *S* = 1000'de *σ̂*'nın biraz önde olduğunu söyler (Tablo 1).

**Hata 5: Kodlanan x\_T'yi 𝒩(0, I) sanmak.** Belirti: kodlanmış `x_T`'yi bir başka gürültü ile karıştırmak ya da "gürültü uzayında Gauss varsayımı" altında işlem yapmak. Neden: çıktı bölüm 7'de kodlanan `x_T`'nin std'si 0,27 (*S* = 10) ile 0,63 (*S* = 1000) arasındadır, 1 değildir. Ayrıca kodlama + çözme geri kurmayı mükemmele yakın yapar (MSE 8e-6) ama bu, `x_T`'nin dağılımı hakkında bir şey söylemez. Düzeltme: `x_T`'nin istatistiğini ölç (ortalama, std, norm); 𝒩(0, *I*)'den çekilmiş `x_T` ile kodlanmış `x_T`'yi aynı dağılımdan sayma.

**Hata 6: Gizil gürültüde doğrusal ara değerleme.** Belirti: ara örnekler soluk, bulanık ya da sınıf belirsiz. Neden: iki bağımsız 𝒩(0, *I*784) örneğinin ortası ‖(*a* + *b*)/2‖² ≈ 392 normuna sahiptir: 19,80 (ölçülen 19,92); ağın gördüğü norm 28'dir. Küresel ara değerleme 28,14 verir. Düzeltme: slerp kullan (makale Ek D.5, (67)). MNIST'te etkisi küçük: *λ* = 0,5'te sınıflandırıcı güveni 0,979 ve 0,991.

**Hata 7: Kare alt diziyi her veride seçmek.** Belirti: *S* = 10'da FID bozulur. Neden: kare dizi *t*'nin küçük değerlerine yığılır (10, 40, 90, …); büyük *ρ* bölgesinde adımlar uzar. MNIST'te *S* = 10: kare 27,95, doğrusal 18,47 (tek tohum). Makale CIFAR-10'da kareyi seçmişti. Düzeltme: alt dizi türü bir hiper-parametredir; veri kümesi ve *S* için ölç.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** *ᾱ*ₜ = 0,5, *ᾱ*ₜ₋₁ = 0,8, *x*ₜ = 0,9, *ε̂* = 0,4, *η* = 0. *x*ₜ₋₁ kaçtır?

a) 0,8701

b) 0,9595

c) 1,0043

d) 0,7806

**Soru 2.** Aynı *ᾱ* değerleriyle *η* = 0,5 için yön katsayısı √(1 − *ᾱ*ₜ₋₁ − *σ*ₜ²) kaçtır?

a) 0,4472

b) 0,2236

c) 0,1936

d) 0,4031

**Soru 3.** DDIM, DDPM ile eğitilmiş ağı neden yeniden eğitmeden kullanır?

a) DDIM'in ağı daha küçüktür; DDPM ağırlıkları kırpılarak kullanılır

b) *η* = 0 için kayıp farklıdır ama ağ yeterince genel olduğu için yine de çalışır

c) Her *σ* için `J_σ = L_γ + C`; yalnız *γ*ₜ ağırlıkları değişir, zaman adımları ayrı en küçüklenince ε\*(*x**t*) = 𝔼[ε|*x**t*] aynı kalır

d) `q_σ` ileri süreci DDPM'inkiyle aynı Markov zinciridir; yalnız örnekleme tarafı değişir

**Soru 4.** Bu makinede *S* = 1000 adımda örnek başına 71,08 ms ölçüldü. Maliyet ağ çağrısıyla doğrusal ise *S* = 50 için örnek başına süre yaklaşık kaçtır?

a) 3,5 ms

b) 0,7 ms

c) 14,2 ms

d) 71 ms

**Soru 5.** *d* = 784 boyutlu iki bağımsız 𝒩(0, *I*) gürültüsü *a*, *b* için (*a* + *b*)/2'nin normu yaklaşık kaçtır? (Bu, *λ* = 0,5 doğrusal ara değerlemedir.)

a) 28

b) 19,8

c) 14,0

d) 39,6

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

### Kendin yap

1. **Bir adım, iki *η*.** *ᾱ*ₜ = 0,36, *ᾱ*ₜ₋₁ = 0,64, *x*ₜ = 1,2, *ε̂* = 0,5. *x̂*₀, *η* = 0 için *x*ₜ₋₁, ve *η* = 1 için *σ*² ile belirleyici kısmı hesapla. *η* = 1 için *σ*²'yi DDPM'in *β̃*ₜ'siyle karşılaştır. **Cevap:**  √(*ᾱ*ₜ) = 0,6, √(1 − *ᾱ*ₜ) = 0,8, √(*ᾱ*ₜ₋₁) = 0,8, √(1 − *ᾱ*ₜ₋₁) = 0,6. *x̂*₀ = (1,2 − 0,8·0,5)/0,6 = 1,3333; birinci parça 0,8·1,3333 = 1,0667. *η* = 0: yön 0,6·0,5 = 0,3; *x*ₜ₋₁ = 1,3667. *η* = 1: *σ*² = ((1 − *ᾱ*′)/(1 − *ᾱ*ₜ))(1 − (*ᾱ*ₜ/*ᾱ*′)) = 0,5625·0,4375 = 0,246094. DDPM: *β*ₜ = 0,4375, *β̃*ₜ = 0,36/0,64·0,4375 = 0,246094: aynı. Yön katsayısı √(0,36 − 0,246094) = 0,3375; yön 0,16875; belirleyici kısım 1,0667 + 0,16875 = 1,2354. ODE kontrolü (*η* = 0): *ρ*ₜ = 0,8/0,6 = 1,3333, *ρ*ₜ₋₁ = 0,6/0,8 = 0,75, *x̄*ₜ = 1,2/0,6 = 2; *x̄*ₜ₋₁ = 2 + (0,75 − 1,3333)·0,5 = 1,7083; *x*ₜ₋₁ = 1,7083·0,8 = 1,3667. Aynı.
2. **Tek nokta verisinde tek adım.** Veri tek nokta *x*₀ = *c* = 1. *ᾱ*ₜ = 0,25, *x*ₜ = 0,9. Optimal ağ *ε*\*(*x*ₜ) = (*x*ₜ − √(*ᾱ*ₜ)*c*)/√(1 − *ᾱ*ₜ). *ε̂*, *x̂*₀ ve *ᾱ*ₜ₋₁ = 0,64 için *η* = 0 adımını hesapla. *x̂*₀'ın *x*ₜ'den bağımsız olarak *c* çıktığını göster. **Cevap:**  *ε̂* = (0,9 − 0,5)/0,866025 = 0,461880. *x̂*₀ = (0,9 − 0,866025·0,461880)/0,5 = (0,9 − 0,4)/0,5 = 1. Genel: *x̂*₀ = (*x*ₜ − √(1 − *ᾱ*ₜ) ((*x*ₜ − √(*ᾱ*ₜ)*c*)/(√(1 − *ᾱ*ₜ))))/√(*ᾱ*ₜ) = √(*ᾱ*ₜ)*c*/√(*ᾱ*ₜ) = *c*: *x*ₜ sadeleşir. Adım: *x*ₜ₋₁ = 0,8·1 + 0,6·0,461880 = 1,077128; bu, ileri marjinalin (4) aynı *ε* ile *ᾱ*ₜ₋₁ düzeyinde yeniden kurulmasıdır, ve yeniden bulunan *ε* = (1,077128 − 0,8)/0,6 = 0,461880 değişmedi. Bu yüzden *S* = 1 bile tam sonuç verir (çıktı 2d: hata ≤ 3×10⁻¹⁵).
3. **Adım sayısı ve süre.** Ders 6.2, Konu 4 modeli, bu makinede *S* = 1000 için örnek başına 71,08 ms, *S* = 20 için 1,46 ms ölçüldü. 10 000 örnek (ör. proje FID'i) için toplam süre kaç saniyedir? Bu iki ölçümden "ağ çağrısı başına süre" nedir? Neden doğrusal gitmesi beklenir? **Cevap:**  *S* = 1000: 71,08·10 000 = 710 800 ms = 710,8 s ≈ 11,8 dk. *S* = 20: 1,46·10 000 = 14 600 ms = 14,6 s. Oran 48,7, adım oranı 50'ye yakın. Ağ çağrısı başına süre (1000 örnek için, batch 1000): 71,08/1000 = 0,0711 ms/örnek/adım; 1,46/20 = 0,0730. İki değer %3 içinde aynı. Doğrusal beklenir, çünkü adımlar ardışıktır ve her adım aynı ağ ileri geçişidir; *η* ve *τ* maliyeti değiştirmez, yalnız adım sayısı *S* değiştirir. FID bedeli bölüm 4'te: *S* = 20'de *η* = 0 için 8,90, *S* = 1000 için 5,93 (*σ̂*: 4,90); 10 000 örneklik projede bu fark FID'in yanlılığıyla birlikte tartılır.

## Konu 4: EDM ve yüksek mertebe ODE çözücüleri

### Önce hatırla

Önceki derslerden üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 ([Konu 2](0011-sde-bakisi-olasilik-akisi-ode.html)): Olasılık akışı ODE'sini yaz. Ters SDE'den iki farkı nedir?

**Soru 2.** Soru 2 ([Konu 3](0012-ddim-deterministik-ornekleme.html)): *ᾱ*ₜ = 0,5, *ᾱ*ₜ₋₁ = 0,8, *x*ₜ = 0,9, *ε̂* = 0,4. *ρ* = √((1 − *ᾱ*)/*ᾱ*) ve *x̄* = *x*/√(*ᾱ*) değişkenlerinde DDIM adımını Euler adımı olarak yaz. *x*ₜ₋₁ kaç çıkar?

**Soru 3.** Soru 3 ([Ders 6.2, Konu 1](0006-difuzyon-ileri-sureci.html)): *ᾱ*ₜ = 0,64 için *x*ₜ = √(*ᾱ*ₜ) *x*₀ + √(1 − *ᾱ*ₜ) *ε* ifadesini *x̄* = *x*ₜ/√(*ᾱ*ₜ) cinsinden yaz. Gürültü ölçeği *σ* kaçtır?

### Neden gerekli

Örnekleme maliyeti ağ çağrısı sayısıdır (NFE, number of function evaluations). Konu 3'te bir şey öğrendin: 1000 adımlık DDPM yerine 10-50 adımlık DDIM yeter. Aynı soru şimdi daha genel sorulur: olasılık akışı ODE'sini hangi sayısal yöntemle ve hangi zaman ızgarasıyla çözersen, en az NFE ile en küçük hataya ulaşırsın?

Karşılaştırma 2022'ye kadar zordu. Her makale kendi gösterimini kullanıyordu: VP için *t* ∈ [0, 1] ve *β*(*t*), VE için *σ*(*t*) ve *σ*ₘᵢₙ, *σ*ₘₐₓ, iDDPM için ayrık *ᾱ*ⱼ. Tasarım seçimleri (ızgara, çözücü, ağ ön koşullandırması, kayıp ağırlığı) birbirine karışıyordu. Karras, Aittala, Aila ve Laine (*Elucidating the Design Space of Diffusion-Based Generative Models*, arXiv 2206.00364; "EDM") bunları ayırır. Her seçimi ayrı ayrı değiştirir ve ölçer. Üç sonuç bu derste var:

- **Ortak gösterim.** *x* = *y* + *σn* ve *σ*(*t*) = *t* seçilirse ODE *dx*/*dt* = (*x* − *D*(*x*; *t*))/*t* olur. DDPM, VE ve DDIM aynı ODE'nin zamanı yeniden adlandırılmış biçimleridir.
- **Ağ ön koşullandırması.** Ağın girdisi ve hedefi her *σ*'da birim varyanslı olmalıdır. Bu koşuldan *c*ₛₖᵢₚ, *c*ₒᵤₜ, *c*ᵢₙ çıkar; kayıp ağırlığı ve gürültü dağılımı da bu fikirle seçilir.
- **Çözücü ve ızgara.** Heun (ikinci mertebe) ve *ρ* = 7 ızgarası, aynı eğitilmiş ağla çok daha az NFE ile aynı kaliteyi verir. Lu ve ark. (*DPM-Solver*, arXiv 2206.00927) aynı ODE'nin yarı doğrusal yapısını kullanıp 10-20 NFE'de yüksek kalite elde eder.

Bu ders, bu seçimlerin ölçüsünü verir. Ağ yerine analitik skor kullanılır; böylece ağ hatası yoktur ve ölçülen her fark yalnız çözücüden ve ızgaradan gelir. Kaynaklar: EDM (2206.00364; denklem numaraları buradandır), DPM-Solver (2206.00927), Song ve ark., SDE (2011.13456), DDIM (2010.02502).

### Sezgi

- **Tek eksen: gürültü düzeyi.** Veriye *σ* std'li gürültü eklenmiş görüntüye *x* denir. Üretim, *σ*'yı 80'den 0'a indirmektir. Zaman *t* yalnız bir etikettir; EDM etiketi *t* = *σ* seçer.
- **Teğet, gürültü gidericisini gösterir.** *dx*/*dσ* = (*x* − *D*(*x*; *σ*))/*σ*. Sağ taraf, "*x*'den *D*'ye giden yönün birim *σ* başına payı"dır. Bu yüzden tek Euler adımı *σ* = 0'a atılırsa sonuç tam *D*(*x*; *σ*) olur (Şekil 2'de kesikli çizgiler bu teğetten çıkar). *D* yavaş değiştiği için yörünge çoğu yerde doğrusala yakındır; eğrilik dar bir *σ* aralığındadır.
- **Euler sol uç kuralı, Heun yamuk kuralıdır.** Euler yalnız adımın başındaki eğimi kullanır. Heun, Euler ile varılan uçtaki eğimi de hesaplar ve ikisinin ortalamasını alır. Bedel: adım başına iki ağ çağrısı.
- **Izgara adımları kısa *σ* bölgesine yığar.** *ρ* = 1 doğrusal *σ*, *ρ* → ∞ logaritmik *σ* verir; *ρ* = 7 ikisinin arasındadır (Şekil 1). Küçük *σ*'da yapılan hata görüntüde doğrudan görünür; bu bölgede adım küçük olmalıdır.
- **Yarı doğrusal yapı.** ODE'nin bir kısmı *x*'te doğrusaldır. Doğrusal kısmı tam çözüp yalnız ağ terimini yaklaşıklarsan hata azalır. DPM-Solver bunu *λ* = ln(*α*/*ς*) = −ln *σ* değişkeninde yapar. Bu değişkende doğrusal kısım "üstel ağırlık" olarak çıkar.
- **Neyi sabit varsayarsın?** Adım içinde ya gürültü tahminini *ε* = (*x* − *D*)/*σ* (DPM-Solver, DDIM) ya da veri tahminini *D* (DPM-Solver++) sabit tutarsın. Birinci mertebede ikisi aynı adımı verir; ikinci mertebede farklıdır.

![On noktalı dört sigma ızgarası logaritmik eksende: düzgün sigma, rho eşittir 3, rho eşittir 7 ve lambda düzgün](gorsel/k4-sek-01.png)

*Şekil 1. *N* = 10 nokta için *σ*ₘₐₓ = 80, *σ*ₘᵢₙ = 0,002 ızgaraları (EDM denklem (5)). Düzgün *σ* (*ρ* = 1) noktaları büyük *σ*'ya, *λ*-düzgün (*ρ* → ∞) küçük *σ*'ya yığar. *ρ* = 3 ve *ρ* = 7 ikisinin arasında kalır. Konu 3'teki "kare alt dizi" ve "doğrusal alt dizi" bu eksende birer ızgaradır.*

![Tam çözüm eğrisi x(sigma) ve sigma eşittir 2 noktasından sigma eşittir 1 noktasına Euler ve Heun adımları](gorsel/k4-sek-02.png)

*Şekil 2. Tek boyutlu Gauss verisi *y* ∼ 𝒩(0, 0,5²) için tam çözüm *x*(*σ*) ∝ √(0,25 + *σ*²) (siyah eğri). *x*ₐ = 1,5 noktasından *σ* = 2 → 1 adımı. Euler (turuncu) başlangıç eğimini *d* = 0,7059 izler ve 0,7941'de biter. Heun (yeşil kesikli), *σ* = 1'deki eğimi *d*′ = 0,6353 ile birlikte ortalar (ortalama eğim 0,6706) ve 0,8294'te biter. Tam değer 0,8135. Sayıların hesabı "Elle örnek" bölümündedir. Bu büyüklükte bir adımda iki yöntemin hatası aynı mertebededir; fark küçük adımda açılır (çıktı bölüm 5).*

### Matematik: adım adım

**Gösterim.** Bu ders üç makalenin gösterimini birleştirir. Aynı şeye aynı ad verilir; makale adı yanda verilir.

![Tablo](gorsel/k4-tab-01.png)

Dikkat: DPM-Solver makalesinde *σ*ₜ çekirdek std'sidir (√(1 − *ᾱ*ₜ)); EDM'de *σ* onun *α*'ya oranıdır. Karışmasın diye bu derste çekirdek std'sine *ς*ₜ denir. İlişki: *ς*ₜ = *α*ₜ *σ*, yani *σ* = *ς*ₜ/*α*ₜ. Zaman nokta ile türetilir: *σ̇* = *dσ*/*dt*.

#### 1. Gürültü giderici ve skor (EDM (1)-(3), (15)-(19))

`y ∼ p_(data)`, *n* ∼ 𝒩(0, σ2*I*), *x* = *y* + *n*. *x*'in yoğunluğu, verinin 𝒩(0, σ2*I*) ile evrişimidir:

![Formül: p(x;\sigma) = \int p_{\text{data}}(y)\,\mathcal N(x; y, \sigma^2 I)\,dy.](gorsel/k4-form-01.png)

![Türetme kartı: 1. Gürültü giderici ve skor (EDM (1)-(3), (15)-(19))](gorsel/k4-tur-01.png)

*Türetme kartı: Gürültü giderici ve skor (EDM (1)-(3), (15)-(19)) (adımlar numaralı).*

**Bu dersin verileri.** (a) Tek boyut, *y* ∼ 𝒩(0, σ*d*2): *x*|*y* ve *y* ortak Gauss; `D(x; σ) = (σ_d^2/(σ_d^2 + σ^2))x`. (b) 2B karışım ∑*k**w**k*𝒩(μ*k*, *S*0²*I*) (Konu 2'deki veri): *p*(*x*; *σ*) bileşen varyansı *S*₀² + *σ*² olan karışımdır. Her bileşen için sonsal ortalama *μ*ₖ + (*S*₀²/(*S*₀² + *σ*²))(*x* − *μ*ₖ) olduğundan *D*(*x*; *σ*) = Σₖ *r*ₖ(*x*)[*μ*ₖ + (*S*₀²/(*S*₀² + *σ*²))(*x* − *μ*ₖ)], *r*ₖ ∝ *w*ₖ exp(−‖*x* − *μ*ₖ‖²/(2(*S*₀² + *σ*²))). Kodda bu kapalı biçim vardır; ağ yoktur.

#### 2. Olasılık akışı ODE'si, *σ*(*t*) ve *s*(*t*) ile (EDM (1), (4); Ek B.1-B.2, (9)-(14), (28)-(38))

İleri süreç, *f* ve *g*'li doğrusal SDE'dir: *dx* = *f*(*t*) *x* *dt* + *g*(*t*) *dω*ₜ (EDM (10)). Çekirdeği *p*0*t*(*x*(*t*)|*x*(0)) = 𝒩(*s*(*t*) *x*(0), *s*(*t*)2σ(*t*)2*I*) olsun (EDM (11)-(12)). Amaç: ODE'yi *f*, *g* yerine *s*, *σ* ile yazmak.

![Türetme kartı: 2. Olasılık akışı ODE'si, σ(t) ve s(t) ile (EDM (1), (4); Ek B.1-B.2, (9)-(14), (28)-(38))](gorsel/k4-tur-02.png)

*Türetme kartı: Olasılık akışı ODE'si, σ(t) ve s(t) ile (EDM (1), (4); Ek B.1-B.2, (9)-(14), (28)-(38)) (adımlar numaralı).*

**Sayısal denetim (çıktı bölüm 2).** VP ODE'sinin sağ tarafı (Song (13)) ile Algoritma 1 satır 4 aynı noktada 6,2×10⁻¹⁵ farkla eşit çıkar. *g*²/2 = *s*²*σσ̇* eşitliği 3,731500 sayısını verir (iki yanda). 300 örnek için VP ODE'si *t*'de ve EDM ODE'si *σ*'da 10⁻¹⁰ toleransla çözülür; uç noktaların farkı 2,6×10⁻¹⁰ olur. Aynı denetim VE için 1,3×10⁻⁹ verir.

#### 3. DDPM ve VE, aynı ODE (EDM Tablo 1, Ek C)

Tablo 1'den üç seçim:

![Tablo](gorsel/k4-tab-02.png)

![Türetme kartı: 3. DDPM ve VE, aynı ODE (EDM Tablo 1, Ek C)](gorsel/k4-tur-03.png)

*Türetme kartı: DDPM ve VE, aynı ODE (EDM Tablo 1, Ek C) (adımlar numaralı).*

Sonuç: üç ailede de yörünge aynıdır; farklı olan *t*'nin tanımı ve dolayısıyla ızgaranın yeridir. VP için *x*ᵛᵖ ile *x̂* arasında *x*ᵛᵖ = *sx̂* vardır. Bu yüzden "VP mi VE mi" tartışması, çözücü açısından "ızgarayı nereye koyarım" sorusudur (Şekil 1).

#### 4. Ön koşullandırma (EDM §5, (7)-(8), Ek B.6 (105)-(136))

Ağ `F_θ` doğrudan *D*'yi öğrenmez. Gürültü gidericisi şu biçimde yazılır:

![Formül: D_\theta(x;\sigma) = c_{\text{skip}}(\sigma)\,x + c_{\text{out}}(\sigma)\,F_\theta\big(c_{\text{in}}(\sigma)\,x;\ c_{\text{noise}}(\sigma)\big) \quad\text{(7).}](gorsel/k4-form-02.png)

Neden? DDPM *ε*-parametrelemesi *c*ₛₖᵢₚ = 1, *c*ₒᵤₜ = −*σ* seçer: *D* = *x* − *σF*. Ağın hatası *σ* ile çarpılır; *σ* = 80'de ağ, *x*'teki gürültüyü neredeyse tam silecek kadar hassas olmalıdır. EDM, her *σ*'da girdi ve hedefi birim varyansa getirir ve ağın hatasını mümkün olduğunca küçük çarpar.

![Türetme kartı: 4. Ön koşullandırma (EDM §5, (7)-(8), Ek B.6 (105)-(136))](gorsel/k4-tur-04.png)

*Türetme kartı: Ön koşullandırma (EDM §5, (7)-(8), Ek B.6 (105)-(136)) (adımlar numaralı).*

![c_skip, c_out ve c_in katsayılarının sigma ile değişimi, sigma_data eşittir 1,9](gorsel/k4-sek-03.png)

*Şekil 3. Ön koşullandırma katsayıları, `σ_(data) = 1,9` (bu dersin 2B karışımının bileşen başına std'si). Küçük *σ*'da *c*ₛₖᵢₚ → 1: *D* ≈ *x*, ağ yalnız küçük bir düzeltme yapar. Büyük *σ*'da *c*ₛₖᵢₚ → 0, `c_out → σ_(data)`: ağ doğrudan veri ölçeğinde çıktı verir. `σ = σ_(data)`'da *c*ₛₖᵢₚ = 0,5. *c*ᵢₙ girdiyi `1/√(σ^2 + σ_d^2)` ile küçültür.*

#### 5. Euler, Heun ve yerel hata (EDM §3, Algoritma 1)

ODE *dx*/*dσ* = *f*(*x*, *σ*), *f* = *ε*(*x*; *σ*). *σ*ᵢ → *σ*ᵢ₊₁ adımı için `h = σ_(i+1) − σ_i < 0`.

![Türetme kartı: 5. Euler, Heun ve yerel hata (EDM §3, Algoritma 1)](gorsel/k4-tur-05.png)

*Türetme kartı: Euler, Heun ve yerel hata (EDM §3, Algoritma 1) (adımlar numaralı).*

***ρ* ızgarası (EDM (5)).** `σ_i = (σ_max^(1/ρ) + (i/(N − 1))(σ_min^(1/ρ) − σ_max^(1/ρ)))^ρ`, *i* = 0, …, *N* − 1, `σ_N = 0`. `σ^(1/ρ)` doğrusal indistir. *ρ* = 1: doğrusal *σ*. *ρ* → ∞: `σ^(1/ρ) ≈ 1 + ln σ/ρ` doğrusal olur, yani ln *σ* doğrusal. Makale: *ρ* = 3 adım başına kesme hatasını neredeyse eşitler; görüntülerde *ρ* = 5-10 daha iyidir; *ρ* = 7 seçilir.

**Stokastik adım, Algoritma 2.** Ek bir "churn" alt adımı vardır. *γ*ᵢ ≥ 0 için *σ̂*ᵢ = (1 + *γ*ᵢ)*σ*ᵢ ve *x̂*ᵢ = *x*ᵢ + √(*σ̂*ᵢ² − *σ*ᵢ²) *ε*ᵢ, ε*i* ∼ 𝒩(0, *S*noise2*I*). Gürültü ekleme doğrudur: *x*ᵢ = *y* + *σ*ᵢ*n* ise *S*ₙₒᵢₛₑ = 1 için *x̂*ᵢ = *y* + *σ̂*ᵢ*n*′ olur, çünkü varyanslar *σ*ᵢ² + (*σ̂*ᵢ² − *σ*ᵢ²) = *σ̂*ᵢ² toplanır. Sonra *σ̂*ᵢ → *σ*ᵢ₊₁ bir Heun adımıdır; ağ *x̂*ᵢ, *σ̂*ᵢ noktasında çağrılır. `γ_i = min(S_(churn)/N, √2 − 1)` ve yalnız *σ*ᵢ ∈ [*S*ₜₘᵢₙ, *S*ₜₘₐₓ] için. Üst sınır şundan gelir: *σ̂*² − *σ*² = (2*γ* + *γ*²)*σ*² ≤ *σ*² olması için *γ* ≤ √2 − 1; yani eklenen gürültü mevcut gürültüden fazla olamaz. Makale, Langevin benzeri bu adımın ağın önceki adımlardaki hatalarını düzelttiğini savunur; fakat gerçek ağlarda aşırı churn ayrıntı kaybı ve aşırı doygunluk getirir (EDM §4).

#### 6. Yarı doğrusal ODE, üstel entegratör ve DPM-Solver (2206.00927 §3, §4.1, Ek B)

Kernel 𝒩(α*t**x*0, ς*t*2*I*) (makale (2.1); *ς*ₜ makalede *σ*ₜ). Makale *λ*ₜ = ln(*α*ₜ/*ς*ₜ) tanımlar; *λ* zamanla kesin azalır. EDM'in `σ = ς_t/α_t = e^(−λ)` olduğundan *λ* = −ln *σ*.

![Türetme kartı: 6. Yarı doğrusal ODE, üstel entegratör ve DPM-Solver (2206.00927 §3, §4.1, Ek B)](gorsel/k4-tur-06.png)

*Türetme kartı: Yarı doğrusal ODE, üstel entegratör ve DPM-Solver (2206.00927 §3, §4.1, Ek B) (adımlar numaralı).*

**DPM-Solver++ (veri tahmini).** Lu ve ark. 2022'nin ikinci makalesidir (bu ders kaynak listesinde yoktur; formül burada türetilir ve adıyla anılır, sayfa ya da denklem numarası verilmez). *σ* ölçeğinde ODE *dx*/*dσ* = (*x* − *D*)/*σ*. `σ = e^(−λ)`, *dσ* = −*σ* *dλ* ile

![Formül: \frac{dx}{d\lambda} = D(x;\sigma) - x.](gorsel/k4-form-03.png)

Bu da yarı doğrusaldır: doğrusal kısım −*x*, doğrusal olmayan kısım *D*. Sabitlerin değişimi:

![Formül: x(\lambda_t) = e^{-h}\,x(\lambda_s) + \int_{\lambda_s}^{\lambda_t}e^{-(\lambda_t-\lambda)}\,D(\lambda)\,d\lambda,\qquad e^{-h} = \frac{\sigma_t}{\sigma_s}.](gorsel/k4-form-04.png)

Ağırlık `e^(−(λ_t−λ)) ≤ 1` ve integrand *D* sınırlıdır. *D*'yi adımda sabitlersen `∫_(λ_s)^(λ_t) e^(−(λ_t−λ)) dλ = 1 − e^(−h)`:

![Formül: x_t = \frac{\sigma_t}{\sigma_s}x_s + \Big(1 - \frac{\sigma_t}{\sigma_s}\Big)D(x_s;\sigma_s) = D + \frac{\sigma_t}{\sigma_s}\,(x_s - D) = x_s + (\sigma_t - \sigma_s)\,\epsilon(x_s;\sigma_s).](gorsel/k4-form-05.png)

Son eşitlik *ε* = (*x* − *D*)/*σ*'dan gelir: birinci mertebede DPM-Solver++ da DDIM'dir. İkinci mertebe (tek adımlı, *r* = 1/2): ara nokta *σ*ₘ = √(*σ*ₛ*σ*ₜ); *u* = (*σ*ₘ/*σ*ₛ)*x*ₛ + (1 − *σ*ₘ/*σ*ₛ)*D*(*x*ₛ; *σ*ₛ), sonra *x*ₜ = (*σ*ₜ/*σ*ₛ)*x*ₛ + (1 − *σ*ₜ/*σ*ₛ)*D*(*u*; *σ*ₘ). Fark: DPM-Solver, adım içinde *ε*'yı; DPM-Solver++ *D*'yi sabit varsayar. İlk aşama (*u*) iki yöntemde aynıdır, ikinci aşama farklıdır; aşağıdaki elle örnekte 0,817090 ve 0,810361 çıkar. İkisi aynı ODE'nin iki ayrıştırmasıdır: DPM-Solver `dx/dλ = −e^(−λ) ε` biçiminde *ε*'yı, DPM-Solver++ *dx*/*dλ* = *D* − *x* biçiminde *D*'yi sabitler ve −*x* doğrusal kısmını tam çözer. Hangisinin daha iyi olduğu veriye ve ızgaraya bağlıdır; ölçüm aşağıdadır.

#### 7. Bütçe: NFE

Karşılaştırma ölçüsü ağ çağrısıdır. Euler: *N*; Heun: 2*N* − 1; DPM-Solver-2 ve DPM-Solver++(2S): 2*N* − 1 (ara nokta için bir ek çağrı, son adım birinci mertebe). Çok adımlı (multistep) yöntemler, ara noktayı önceki adımların çıktılarıyla yaklaşıklar ve adım başına bir çağrıda kalır; bu derste türetilmez (Diffusers'ta `DPMSolverMultistepScheduler`).

### Elle örnek

Veri tek boyutta *y* ∼ 𝒩(0, 0,5²), `σ_d = 0,5`. Her sayı kodun bölüm 1'inde yeniden hesaplanır (çıktı bölüm 1).

#### Ön koşullandırma, *σ* = 2

![Türetme kartı: Ön koşullandırma, σ = 2](gorsel/k4-tur-07.png)

*Türetme kartı: Ön koşullandırma, σ = 2 (adımlar numaralı).*

#### Bir adım, *σ* = 2 → 1, *x*ₐ = 1,5

Bu veri için *D*(*x*; *σ*) = (0,25/(0,25 + *σ*²)) *x*. Tam çözüm *x*(*σ*) = *x*ₐ√(0,25 + *σ*²)/√(4,25) (Matematik, bölüm 1).

![Türetme kartı: Bir adım, σ = 2 → 1, xₐ = 1,5](gorsel/k4-tur-08.png)

*Türetme kartı: Bir adım, σ = 2 → 1, xₐ = 1,5 (adımlar numaralı).*

Sonuç: bu adım büyüklüğünde (*σ* yarıya iniyor) Euler ve Heun benzer büyüklükte hatayla zıt yönlerde sapar (Euler aşağı, Heun yukarı). Ara nokta kullanan iki ikinci mertebe yöntem (*σ*'da geometrik orta) Euler ve Heun hatasının yaklaşık beşte biri kadar hata verir. Heun'un üstünlüğü adım küçüldükçe açılır: yerel hata oranı (adım yarılanınca) Euler için 4,17, Heun için 8,62 (çıktı bölüm 5).

#### *ρ* = 7 ızgarası, *N* = 6

`80^(1/7) = 1,8701`, `0,002^(1/7) = 0,4116`. *σ*ᵢ = (1,8701 − *i*/5·1,4586)⁷:

![Tablo](gorsel/k4-tab-03.png)

Adım uzunlukları *σ*ᵢ − *σ*ᵢ₊₁: 55,59, 18,57, 4,87, 0,88, 0,083. Aynı *N* = 6 için *λ*-düzgün ızgara 80, 9,61, 1,154, 0,1386, 0,01665, 0,002; *t*-düzgün (VP) ızgara 80, 16,61, 4,795, 1,777, 0,6644, 0,002.

### Kod

Dosya: `asama-6/kod/0013_edm_cozuculer.py`. Ders 6.2, Konu 4'teki doğrusal DDPM takvimi `0009_ddpm_unet.py`'den içe aktarılır (`takvim`); ağ ve GPU kullanılmaz, skor analitiktir. Veri, Konu 2'deki 2B Gauss karışımıdır (*w* = (0,3; 0,7), *μ* = (∓2, ∓2), *S*₀ = 0,5). CPU'da çalışır; toplam süre 70,3 saniye. Tohum sabittir. Bölümler: (1) elle örnek; (2) EDM ODE'si ile Song (13) denetimi ve VP/VE akışlarının EDM akışına dönüşümü; (3) ön koşullandırma ve kayıp ağırlığı; (4) DDIM = Euler = DPM-Solver-1; (5) yerel ve genel hata mertebesi; (6) ana deney: NFE'ye göre örnek hatası; (7) *ρ* taraması ve churn; (8) Diffusers zamanlayıcıları; (9) şekiller.

**Ölçüler.** Başvuru çözüm: Heun, *ρ* = 7, *N* = 1500 (NFE 2999); *N* = 3000 ile farkı 1,26×10⁻⁵. Başlangıç *x*₀ = 80 *z* + *y*₀ (*y*₀ veriden bir örnek), yani *x*₀ tam olarak *p*(*x*; 80)'den gelir. Aynı *x*₀ bütün örnekleyicilere verilir; böylece fark yalnız çözücüden gelir. (a) *Yörünge hatası*: `‖x − x_(başvuru)‖`, 20 000 örneğin RMS'i ve medyanı. (b) *Dağılım uzaklığı*: gerçek veriden 20 000 örneğe kesilmiş Wasserstein-1 (128 rastgele yön, her yönde sıralı örneklerin ortalama mutlak farkı). İki bağımsız gerçek örnek arasında bu uzaklık 0,0284 (taban); başvuru çözümünki 0,0278.

#### Başlangıç: içe aktarma, veri, ideal gürültü giderici, ızgaralar ve örnekleyiciler

```
"""Ders 0013 — EDM ve yüksek mertebe ODE çözücüleri.

Bölümler:
  1. Elle örnek: tek boyutlu Gauss verisi; ön koşullandırma, bir Euler ve bir Heun adımı, rho ızgarası.
  2. EDM ODE'si (makale (4)) ile Song ve ark. (13) ODE'sinin sayısal eşdeğerliği; VP ve VE akışlarının
     EDM akışına dönüşümü.
  3. Ön koşullandırma türetmesinin denetimi: c_skip, c_out, c_in, birim varyans, kayıp ağırlığı, log-normal sigma.
  4. DDIM = Euler (sigma uzayında) = DPM-Solver-1 özdeşliği.
  5. Yerel ve genel hata mertebesi (kapalı çözümlü Gauss ODE'si): Euler, Heun, DPM-Solver-2, DPM-Solver++(2S).
  6. Ana deney: analitik skorlu 2B Gauss karışımında NFE'ye göre örnek hatası (on örnekleyici/ızgara).
  7. rho taraması, stokastik "churn" (Algoritma 2).
  8. Diffusers zamanlayıcıları ile karşılaştırma (CPU; ağ yok).
  9. Şekiller ve sonuç dosyası.
Yalnız CPU (NumPy/SciPy); skor analitiktir, ağ yoktur, GPU kullanılmaz. Tohum sabit. Çalıştırma:
  asama-5/.venv-gpu/Scripts/python.exe -X utf8 asama-6/kod/0013_edm_cozuculer.py > asama-6/kod/cikti/0013_cikti.txt
Ders 0009'un doğrusal DDPM takvimi `0009_ddpm_unet.py`'den içe aktarılır.
"""
import importlib.util
import json
import math
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
CIKTI.mkdir(exist_ok=True)
T0 = time.time()
np.set_printoptions(precision=6, suppress=True)

spec = importlib.util.spec_from_file_location("d9", KOK / "0009_ddpm_unet.py")
d9 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(d9)


def baslik(s):
    print("\n" + "=" * 70 + "\n" + s + "\n" + "=" * 70)

# ---------------------------------------------------------------- 2B Gauss karışımı (Ders 0011 ile aynı veri)
MU = np.array([[-2.0, -2.0], [2.0, 2.0]])
W = np.array([0.3, 0.7])
S0 = 0.5
SIGMA_VERI = math.sqrt(float((W * (MU[:, 0] ** 2 + S0 ** 2)).sum() - (W * MU[:, 0]).sum() ** 2))  # 1,9
SMIN, SMAX, RHO = 0.002, 80.0, 7.0                      # EDM Tablo 1


def veri_ornek(n, r):
    k = r.choice(2, size=n, p=W)
    return MU[k] + S0 * r.standard_normal((n, 2))


def D(x, s):
    """İdeal gürültü giderici D(x; sigma) = E[y | y + sigma n = x] (makale (2)-(3)); p(x; sigma) karışımı."""
    v = S0 ** 2 + s ** 2
    lg = np.log(W)[None] - ((x[:, None, :] - MU[None]) ** 2).sum(-1) / (2 * v)
    lg -= lg.max(1, keepdims=True)
    r_ = np.exp(lg)
    r_ /= r_.sum(1, keepdims=True)
    c = S0 ** 2 / v
    return (r_[:, :, None] * (MU[None] + c * (x[:, None, :] - MU[None]))).sum(1)


def skor(x, s):
    """grad_x ln p(x; sigma) = (D - x) / sigma^2 (makale (3))."""
    return (D(x, s) - x) / s ** 2


def eps(x, s):
    """Gürültü tahmini: (x - D) / sigma; dx/dsigma = eps (EDM ODE'si, sigma(t) = t)."""
    return (x - D(x, s)) / s

# ---------------------------------------------------------------- ızgaralar
def karras(N, smin=SMIN, smax=SMAX, rho=RHO):
    """Makale (5): sigma_i = (smax^(1/rho) + i/(N-1) (smin^(1/rho) - smax^(1/rho)))^rho, i = 0..N-1."""
    i = np.arange(N)
    return (smax ** (1 / rho) + i / (N - 1) * (smin ** (1 / rho) - smax ** (1 / rho))) ** rho


def lam_duzgun(N, smin=SMIN, smax=SMAX):
    """lambda = -ln sigma ekseninde düzgün (log-SNR düzgün)."""
    return np.exp(np.linspace(math.log(smax), math.log(smin), N))


BMIN, BMAX = 0.1, 20.0          # Song ve ark. VP-SDE (Ders 0011): beta(t) = 0,1 + 19,9 t


def Bint(t):
    return BMIN * t + 0.5 * (BMAX - BMIN) * t ** 2


def sig_vp(t):
    """EDM Tablo 1, VP: sigma(t) = sqrt(exp(B(t)) - 1)."""
    return np.sqrt(np.expm1(Bint(t)))


def t_vp(s):
    """sig_vp'nin tersi: B = ln(1 + s^2), 0,5 (BMAX-BMIN) t^2 + BMIN t - B = 0."""
    B = np.log1p(np.asarray(s, dtype=float) ** 2)
    a = 0.5 * (BMAX - BMIN)
    return (-BMIN + np.sqrt(BMIN ** 2 + 4 * a * B)) / (2 * a)


def t_duzgun(N, smin=SMIN, smax=SMAX):
    """VP zamanında düzgün: t_i doğrusal; sigma_i = sigma_vp(t_i)."""
    return sig_vp(np.linspace(float(t_vp(smax)), float(t_vp(smin)), N))

# ---------------------------------------------------------------- örnekleyiciler (sigma uzayı, x_hat = y + sigma n)
def son_adim(x, s_son):
    """sigma_N = 0'a tek adım: x = D(x; sigma_{N-1}) (Euler, makale Algoritma 1 satır 6)."""
    return D(x, s_son)


def euler(x, sg):
    """Euler: x_{i+1} = x_i + (s_{i+1} - s_i) eps_i. NFE = N. DDIM (eta = 0) ile aynıdır (bölüm 4)."""
    for i in range(len(sg) - 1):
        x = x + (sg[i + 1] - sg[i]) * eps(x, sg[i])
    return son_adim(x, sg[-1])


def heun(x, sg):
    """Heun (makale Algoritma 1, s(t) = 1, sigma(t) = t). NFE = 2N - 1."""
    for i in range(len(sg) - 1):
        h = sg[i + 1] - sg[i]
        d = eps(x, sg[i])
        xe = x + h * d
        x = x + h * 0.5 * (d + eps(xe, sg[i + 1]))
    return son_adim(x, sg[-1])


def dpm2(x, sg):
    """DPM-Solver-2 (makale Algoritma 1, r1 = 1/2) x_hat = x / alfa değişkeninde: ara nokta lambda'da ortada
    (sigma geometrik ortalama), güncelleme ara noktadaki eps ile. NFE = 2N - 1."""
    for i in range(len(sg) - 1):
        s_, t_ = sg[i], sg[i + 1]
        m = math.sqrt(s_ * t_)
        u = x + (m - s_) * eps(x, s_)
        x = x + (t_ - s_) * eps(u, m)
    return son_adim(x, sg[-1])


def dpmpp2s(x, sg):
    """DPM-Solver++(2S) (veri tahmini, r = 1/2): dx_hat/dlambda = D - x_hat, D ara noktada sabit. NFE = 2N - 1."""
    for i in range(len(sg) - 1):
        s_, t_ = sg[i], sg[i + 1]
        m = math.sqrt(s_ * t_)
        u = (m / s_) * x + (1 - m / s_) * D(x, s_)
        x = (t_ / s_) * x + (1 - t_ / s_) * D(u, m)
    return son_adim(x, sg[-1])


def euler_vp(x, sg):
    """Saf Euler: Song ve ark. (13) ODE'si VP koordinatında (x_vp = s(t) x_hat), t-düzgün ızgara. NFE = N.
    dx/dt = -beta/2 x - beta/2 grad ln p_t(x), grad ln p_t(x) = (1/s) skor(x/s; sigma)."""
    t = t_vp(sg)
    sc = np.exp(-0.5 * Bint(t))
    xv = sc[0] * x
    for i in range(len(sg) - 1):
        be = BMIN + t[i] * (BMAX - BMIN)
        g = skor(xv / sc[i], sg[i]) / sc[i]
        xv = xv + (t[i + 1] - t[i]) * (-0.5 * be * xv - 0.5 * be * g)
    return son_adim(xv / sc[-1], sg[-1])


def ornekle(ad, N, z, y0=0.0):
    """Yöntem adı ve ızgara adıyla örnekle. Başlangıç x_0 = sigma_0 z + y0 (y0: veriden örnek;
    böylece x_0 tam olarak p(x; sigma_0)'dan gelir)."""
    yon, izg = ad
    sg = {"karras": karras, "lam": lam_duzgun, "t": t_duzgun}[izg](N)
    x = sg[0] * z + y0
    f = {"euler": euler, "heun": heun, "dpm2": dpm2, "dpmpp2s": dpmpp2s, "euler_vp": euler_vp}[yon]
    return f(x, sg)


def nfe(yon, N):
    return N if yon in ("euler", "euler_vp") else 2 * N - 1


def N_den(yon, NFE):
    return NFE if yon in ("euler", "euler_vp") else (NFE + 1) // 2

# ---------------------------------------------------------------- uzaklık ölçüleri
def kesit_w1(a, b, yon):
    """Kesilmiş (sliced) Wasserstein-1: yönlere izdüşüm, sıralı örneklerin ortalama mutlak farkı."""
    pa = np.sort(a @ yon.T, axis=0)
    pb = np.sort(b @ yon.T, axis=0)
    return float(np.abs(pa - pb).mean())
```

#### 1. Elle örnek: tek boyutlu Gauss verisi y ~ N(0, 0,5^2), sigma\_data = 0,5

```
# ======================================================================
baslik("1. Elle örnek: tek boyutlu Gauss verisi y ~ N(0, 0,5^2), sigma_data = 0,5")
sd = 0.5
sg_ = 2.0
cskip = sd ** 2 / (sg_ ** 2 + sd ** 2)
cout = sg_ * sd / math.sqrt(sg_ ** 2 + sd ** 2)
cin = 1 / math.sqrt(sg_ ** 2 + sd ** 2)
cnoise = 0.25 * math.log(sg_)
lam = (sg_ ** 2 + sd ** 2) / (sg_ * sd) ** 2
print(f"sigma = {sg_}: c_skip = {cskip:.6f}, c_out = {cout:.6f}, c_in = {cin:.6f}, c_noise = {cnoise:.6f}")
print(f"lambda(sigma) = {lam:.6f}; lambda * c_out^2 = {lam * cout ** 2:.6f}")
print(f"c_skip^2 sigma^2 + (1 - c_skip)^2 sigma_data^2 = {cskip ** 2 * sg_ ** 2 + (1 - cskip) ** 2 * sd ** 2:.6f}; c_out^2 = {cout ** 2:.6f}")
r = np.random.default_rng(0)
yv = sd * r.standard_normal(2_000_000)
nv = sg_ * r.standard_normal(2_000_000)
xin = cin * (yv + nv)
ftg = (yv - cskip * (yv + nv)) / cout
print(f"Monte Carlo (2e6): Var[c_in (y+n)] = {xin.var():.4f}; Var[F_hedef] = {ftg.var():.4f}")


def D1(x, s):                       # 1B ideal gürültü giderici: N(0, sd^2) verisi için
    return sd ** 2 / (sd ** 2 + s ** 2) * x


def x_tam(x_a, s_a, s_b):           # kapalı çözüm: x ~ sqrt(sd^2 + sigma^2)
    return x_a * math.sqrt(sd ** 2 + s_b ** 2) / math.sqrt(sd ** 2 + s_a ** 2)


xa, sa, sb = 1.5, 2.0, 1.0
Da = D1(xa, sa)
da = (xa - Da) / sa
x_eu = xa + (sb - sa) * da
x_e = x_tam(xa, sa, sb)
Db = D1(x_eu, sb)
db = (x_eu - Db) / sb
x_he = xa + (sb - sa) * 0.5 * (da + db)
print(f"x_a = {xa}, sigma: {sa} -> {sb}")
print(f"D(x_a; {sa}) = {Da:.6f}; d_a = (x_a - D)/sigma = {da:.6f}")
print(f"Euler: x = {x_eu:.6f}")
print(f"D(x_euler; {sb}) = {Db:.6f}; d' = {db:.6f}")
print(f"Heun:  x = {x_he:.6f}")
print(f"tam:   x = {x_e:.6f}; Euler hatası {x_eu - x_e:+.6f}; Heun hatası {x_he - x_e:+.6f}")
ms = math.sqrt(sa * sb)
u_ = xa + (ms - sa) * (xa - D1(xa, sa)) / sa
x_d2 = xa + (sb - sa) * (u_ - D1(u_, ms)) / ms
print(f"DPM-Solver-2: sigma_ara = {ms:.6f}, u = {u_:.6f}, D(u; sigma_ara) = {D1(u_, ms):.6f}, eps(u) = {(u_ - D1(u_, ms)) / ms:.6f}")
print(f"              x = {x_d2:.6f}, hata {x_d2 - x_e:+.6f}")
u2 = (ms / sa) * xa + (1 - ms / sa) * D1(xa, sa)
x_pp = (sb / sa) * xa + (1 - sb / sa) * D1(u2, ms)
print(f"DPM-Solver++(2S): u = {u2:.6f}, D(u; sigma_ara) = {D1(u2, ms):.6f}, oran sigma_son/sigma = {sb / sa:.4f}")
print(f"              x = {x_pp:.6f}, hata {x_pp - x_e:+.6f}")
sgr = karras(6)
print("rho = 7 ızgarası, N = 6 (sigma_max = 80, sigma_min = 0,002):", np.array2string(sgr, precision=6, suppress_small=True))
print("   (son nokta sigma_N = 0 eklenir) adım oranları sigma_{i+1}/sigma_i:", np.round(sgr[1:] / sgr[:-1], 4))
print("   adım uzunlukları sigma_i - sigma_{i+1}:", np.round(sgr[:-1] - sgr[1:], 4))
lg = lam_duzgun(6)
print("lambda-düzgün ızgara N = 6:", np.array2string(lg, precision=6, suppress_small=True))
tg = t_duzgun(6)
print("t-düzgün (VP) ızgara N = 6:", np.array2string(tg, precision=6, suppress_small=True))
```

#### 2. EDM ODE'si ile Song ve ark. (13): sayısal eşdeğerlik

```
# ======================================================================
baslik("2. EDM ODE'si ile Song ve ark. (13): sayısal eşdeğerlik")
r = np.random.default_rng(1)
xs = 3.0 * r.standard_normal((2000, 2))
tt = 0.37
sc_ = math.exp(-0.5 * Bint(tt))
sg_t = float(sig_vp(tt))
be = BMIN + tt * (BMAX - BMIN)
xvp = sc_ * xs
song = -0.5 * be * xvp - 0.5 * be * (skor(xvp / sc_, sg_t) / sc_)          # f x - (1/2) g^2 grad ln p_t
# Algoritma 1 satır 4: d = (sigma'/sigma + s'/s) x - (sigma' s / sigma) D(x/s; sigma)
sdot_s = -0.5 * be                                    # s'/s
sigdot = 0.5 * math.exp(Bint(tt)) * be / sg_t           # sigma'(t) = d/dt sqrt(e^B - 1)
edm4 = (sigdot / sg_t + sdot_s) * xvp - (sigdot * sc_ / sg_t) * D(xvp / sc_, sg_t)
print(f"t = {tt}: s = {sc_:.6f}, sigma = {sg_t:.6f}, beta = {be:.4f}")
print(f"max |Song (13) - EDM Algoritma 1 satır 4| = {np.abs(song - edm4).max():.3e} (bileşen ölçeği {np.abs(song).max():.2f})")
print(f"g^2/2 = s^2 sigma' sigma kontrolü: {0.5 * be:.6f} vs {sc_ ** 2 * sigdot * sg_t:.6f}")

# akış eşdeğerliği: VP akışı (t'de) ile EDM akışı (sigma'da), ince çözüm
r = np.random.default_rng(2)
n_ak = 300
z = r.standard_normal((n_ak, 2))
t_a, t_b = float(t_vp(SMAX)), float(t_vp(SMIN))
x0h = SMAX * z


def f_edm(s, y):
    x = y.reshape(-1, 2)
    return eps(x, s).ravel()


sol_e = solve_ivp(f_edm, (SMAX, SMIN), x0h.ravel(), method="DOP853", rtol=1e-10, atol=1e-10)
x_edm_son = sol_e.y[:, -1].reshape(-1, 2)


def f_vp(t, y):
    x = y.reshape(-1, 2)
    s_t = math.exp(-0.5 * Bint(t))
    sg_ = float(sig_vp(t))
    b = BMIN + t * (BMAX - BMIN)
    return (-0.5 * b * x - 0.5 * b * skor(x / s_t, sg_) / s_t).ravel()


sol_v = solve_ivp(f_vp, (t_a, t_b), (math.exp(-0.5 * Bint(t_a)) * x0h).ravel(), method="DOP853", rtol=1e-10, atol=1e-10)
x_vp_son = sol_v.y[:, -1].reshape(-1, 2) / math.exp(-0.5 * Bint(t_b))
print(f"VP akışı t: {t_a:.4f} -> {t_b:.6f}; EDM akışı sigma: {SMAX} -> {SMIN}")
print(f"max |x_VP(t_min)/s - x_EDM(sigma_min)| = {np.abs(x_vp_son - x_edm_son).max():.3e}  (NFE: {sol_v.nfev} ve {sol_e.nfev})")


def f_ve(t, y):                     # VE: sigma(t) = sqrt(t), s = 1; dx/dt = -(1/2) grad ln p(x; sqrt t)
    x = y.reshape(-1, 2)
    return (-0.5 * skor(x, math.sqrt(t))).ravel()


sol_ve = solve_ivp(f_ve, (SMAX ** 2, SMIN ** 2), x0h.ravel(), method="DOP853", rtol=1e-10, atol=1e-10)
x_ve_son = sol_ve.y[:, -1].reshape(-1, 2)
print(f"VE akışı t = sigma^2: {SMAX ** 2:.0f} -> {SMIN ** 2:.6f}; max |x_VE - x_EDM| = {np.abs(x_ve_son - x_edm_son).max():.3e}")
print(f"çözüm D(x_EDM; sigma_min) ile veri ortalaması: |D - x| max = {np.abs(D(x_edm_son, SMIN) - x_edm_son).max():.3e}")
# DDPM ile bağ: abar_t -> sigma
beta_d, alfa_d, abar_d = d9.takvim(1000)
sig_ddpm = np.sqrt((1 - abar_d.numpy()) / abar_d.numpy())
print(f"DDPM (Ders 0009) takvimi: sigma_j = sqrt((1 - abar_j)/abar_j): j = 1: {sig_ddpm[0]:.6f}, j = 500: {sig_ddpm[499]:.6f}, j = 1000: {sig_ddpm[999]:.4f}")
print(f"   s_j = sqrt(abar_j) = 1/sqrt(1 + sigma_j^2): j = 1000: {math.sqrt(abar_d[999].item()):.6f} vs {1 / math.sqrt(1 + sig_ddpm[999] ** 2):.6f}")
```

#### 3. Ön koşullandırma ve eğitim kaybı (bölüm 5)

```
# ======================================================================
baslik("3. Ön koşullandırma ve eğitim kaybı (bölüm 5)")
print(f"karışımın sigma_data'sı (bileşen başına std): {SIGMA_VERI:.4f}")
sig_liste = np.array([0.002, 0.02, 0.2, 1.0, 1.9, 5.0, 20.0, 80.0])
cs = SIGMA_VERI ** 2 / (sig_liste ** 2 + SIGMA_VERI ** 2)
co = sig_liste * SIGMA_VERI / np.sqrt(sig_liste ** 2 + SIGMA_VERI ** 2)
ci = 1 / np.sqrt(sig_liste ** 2 + SIGMA_VERI ** 2)
lam_s = (sig_liste ** 2 + SIGMA_VERI ** 2) / (sig_liste * SIGMA_VERI) ** 2
print("sigma        c_skip     c_out      c_in       c_noise    lambda     lambda*c_out^2")
for k, s in enumerate(sig_liste):
    print(f"{s:<12g} {cs[k]:<10.6f} {co[k]:<10.6f} {ci[k]:<10.6f} {0.25 * math.log(s):<10.6f} {lam_s[k]:<10.4g} {lam_s[k] * co[k] ** 2:.6f}")
# c_skip'in cout^2'yi en küçüklediği (makale (124)-(131)): ızgara taraması
cgrid = np.linspace(0, 1, 100001)
for s in (0.2, 1.9, 20.0):
    c2 = (1 - cgrid) ** 2 * SIGMA_VERI ** 2 + cgrid ** 2 * s ** 2
    print(f"sigma = {s}: argmin c_out^2 üzerinde c_skip = {cgrid[c2.argmin()]:.5f}; formül {SIGMA_VERI ** 2 / (s ** 2 + SIGMA_VERI ** 2):.5f}")
r = np.random.default_rng(3)
y = veri_ornek(400_000, r)
y = y - y.mean(0)                    # Var tanımı: ortalama çıkarılır
for s in (0.2, 1.9, 20.0):
    n_ = s * r.standard_normal(y.shape)
    c_s = SIGMA_VERI ** 2 / (s ** 2 + SIGMA_VERI ** 2)
    c_o = s * SIGMA_VERI / math.sqrt(s ** 2 + SIGMA_VERI ** 2)
    c_i = 1 / math.sqrt(s ** 2 + SIGMA_VERI ** 2)
    ft = (y[:, 0] - c_s * (y[:, 0] + n_[:, 0])) / c_o
    print(f"sigma = {s}: Var[c_in x] = {(c_i * (y[:, 0] + n_[:, 0])).var():.4f}; Var[F_hedef] = {ft.var():.4f}")
# log-normal p_train (Pmean = -1,2; Pstd = 1,2)
r = np.random.default_rng(4)
ln_s = -1.2 + 1.2 * r.standard_normal(1_000_000)
sg_tr = np.exp(ln_s)
print(f"p_train: medyan sigma = {np.median(sg_tr):.4f} (exp(-1,2) = {math.exp(-1.2):.4f}); P(0,05 < sigma < 5) = {((sg_tr > 0.05) & (sg_tr < 5)).mean():.4f}")
print(f"         P(sigma < 0,002) = {(sg_tr < 0.002).mean():.5f}; P(sigma > 80) = {(sg_tr > 80).mean():.6f}")
# ideal gürültü gidericinin normalleştirilmiş kaybı lambda(sigma) E||D(y+n) - y||^2 / d
print("ideal D için lambda(sigma) E||D(y+n;sigma) - y||^2 / 2 (sigma_data ile):")
r = np.random.default_rng(5)
y = veri_ornek(40_000, r)
kayip_ideal = []
for s in sig_liste:
    n_ = s * r.standard_normal(y.shape)
    e2 = ((D(y + n_, s) - y) ** 2).sum(1).mean() / 2
    l_ = (s ** 2 + SIGMA_VERI ** 2) / (s * SIGMA_VERI) ** 2
    kayip_ideal.append((float(s), float(e2), float(l_ * e2)))
    print(f"  sigma = {s:<8g} E||D - y||^2/2 = {e2:.6f}   lambda * (...) = {l_ * e2:.6f}")
```

#### 4. DDIM = Euler (sigma uzayı) = DPM-Solver-1

```
# ======================================================================
baslik("4. DDIM = Euler (sigma uzayı) = DPM-Solver-1")
r = np.random.default_rng(6)
zz = r.standard_normal((5000, 2))
N4 = 12
sg4 = karras(N4)
x_e = sg4[0] * zz
x_ddim = sg4[0] * zz
x_dpm1 = sg4[0] * zz
for i in range(N4 - 1):
    s_, t_ = sg4[i], sg4[i + 1]
    x_e = x_e + (t_ - s_) * eps(x_e, s_)
    # DDIM (eta = 0), Ders 0012 (12): x_vp = alfa x_hat, alfa^2 = 1/(1+sigma^2) = abar
    a_s, a_t = 1 / math.sqrt(1 + s_ ** 2), 1 / math.sqrt(1 + t_ ** 2)
    xv = a_s * x_ddim
    x0t = D(xv / a_s, s_)                                  # tahmin edilen x_0
    ep = (xv - a_s * x0t) / math.sqrt(1 - a_s ** 2)
    x_ddim = (a_t * x0t + math.sqrt(1 - a_t ** 2) * ep) / a_t
    # DPM-Solver-1 (3.7), VP koordinatı: lambda = ln(alfa/sigma_vp) = -ln sigma
    xv = a_s * x_dpm1
    h = math.log(s_ / t_)
    sig_t_vp = t_ * a_t                                    # sigma_vp = alfa * sigma_edm
    e_hat = (xv / a_s - D(xv / a_s, s_)) / s_
    xv = (a_t / a_s) * xv - sig_t_vp * math.expm1(h) * e_hat
    x_dpm1 = xv / a_t
print(f"N = {N4}, rho = 7: max |Euler(sigma) - DDIM (12)| = {np.abs(x_e - x_ddim).max():.3e}; max |Euler - DPM-Solver-1 (3.7)| = {np.abs(x_e - x_dpm1).max():.3e}")
```

#### 5. Hata mertebesi (kapalı çözümlü Gauss ODE'si, sigma\_data = 0,5)

```
# ======================================================================
baslik("5. Hata mertebesi (kapalı çözümlü Gauss ODE'si, sigma_data = 0,5)")
yontem1 = {
    "Euler(=DDIM)": lambda x, s, t: x + (t - s) * (x - D1(x, s)) / s,
    "Heun": lambda x, s, t: x + (t - s) * 0.5 * ((x - D1(x, s)) / s + ((x + (t - s) * (x - D1(x, s)) / s) - D1(x + (t - s) * (x - D1(x, s)) / s, t)) / t),
}


def dpm2_1b(x, s, t):
    m = math.sqrt(s * t)
    u = x + (m - s) * (x - D1(x, s)) / s
    return x + (t - s) * (u - D1(u, m)) / m


def dpmpp_1b(x, s, t):
    m = math.sqrt(s * t)
    u = (m / s) * x + (1 - m / s) * D1(x, s)
    return (t / s) * x + (1 - t / s) * D1(u, m)


yontem1["DPM-Solver-2"] = dpm2_1b
yontem1["DPM-Solver++(2S)"] = dpmpp_1b
print("Yerel hata: sigma_a = 1, x_a = 1 (kapalı çözümde), adım h = sigma_a - sigma_b; h yarılanınca oran 2^p")
yerel = {}
for ad, f in yontem1.items():
    hs = [0.4, 0.2, 0.1, 0.05]
    er = [abs(f(1.0, 1.0, 1.0 - h) - x_tam(1.0, 1.0, 1.0 - h)) for h in hs]
    oran = [er[i] / er[i + 1] for i in range(len(er) - 1)]
    yerel[ad] = (hs, er)
    print(f"  {ad:<17} hatalar {', '.join(f'{e:.3e}' for e in er)}; oranlar {', '.join(f'{o:.3f}' for o in oran)}; p = {np.log2(oran[-1]):.3f}")
print("Genel hata: sigma_a = 4 -> 0,5 (düzgün sigma), N adım; hata tam çözüme göre")
genel = {}
Ns = [4, 8, 16, 32, 64, 128]
for ad, f in yontem1.items():
    er = []
    for N in Ns:
        sgn = np.linspace(4.0, 0.5, N + 1)
        x = 1.0
        for i in range(N):
            x = f(x, sgn[i], sgn[i + 1])
        er.append(abs(x - x_tam(1.0, 4.0, 0.5)))
    egim = np.polyfit(np.log(Ns[2:]), np.log(er[2:]), 1)[0]
    genel[ad] = er
    print(f"  {ad:<17} hatalar {', '.join(f'{e:.2e}' for e in er)}; log-log eğim {egim:.3f}")
```

#### 6. Ana deney: 2B Gauss karışımı, NFE'ye göre örnek hatası

```
# ======================================================================
baslik("6. Ana deney: 2B Gauss karışımı, NFE'ye göre örnek hatası")
n_ana = 20000
r = np.random.default_rng(7)
z_ana = r.standard_normal((n_ana, 2))
y0_ana = veri_ornek(n_ana, np.random.default_rng(11))      # x_0 = sigma_max z + y0 ~ p(x; sigma_max) tam olarak
ref_N = 1500
x_ref = ornekle(("heun", "karras"), ref_N, z_ana, y0_ana)
x_ref2 = ornekle(("heun", "karras"), 2 * ref_N, z_ana, y0_ana)
print(f"başvuru çözüm: Heun, rho = 7, N = {ref_N} (NFE = {2 * ref_N - 1}); N = {2 * ref_N} ile RMS farkı {np.sqrt(((x_ref - x_ref2) ** 2).sum(1).mean()):.2e}")
x_dogru = veri_ornek(n_ana, np.random.default_rng(8))
x_dogru2 = veri_ornek(n_ana, np.random.default_rng(9))
yonler = np.random.default_rng(10).standard_normal((128, 2))
yonler /= np.linalg.norm(yonler, axis=1, keepdims=True)
taban = kesit_w1(x_dogru, x_dogru2, yonler)
print(f"kesilmiş W1 tabanı (iki bağımsız gerçek örnek, n = {n_ana}): {taban:.5f}; başvuru çözüm - gerçek örnek: {kesit_w1(x_ref, x_dogru, yonler):.5f}")
print(f"veri karışımı: ortalama {np.round(x_dogru.mean(0), 3)}, bileşen std'si {np.round(x_dogru.std(0), 3)}")
yontemler = {
    "Euler VP-ODE, t-düzgün": ("euler_vp", "t"),
    "DDIM=DPM-1, t-düzgün": ("euler", "t"),
    "DDIM=DPM-1, lambda-düzgün": ("euler", "lam"),
    "Euler (EDM), rho=7": ("euler", "karras"),
    "Heun, t-düzgün": ("heun", "t"),
    "Heun, lambda-düzgün": ("heun", "lam"),
    "Heun (EDM), rho=7": ("heun", "karras"),
    "DPM-Solver-2, lambda-düzgün": ("dpm2", "lam"),
    "DPM-Solver-2, rho=7": ("dpm2", "karras"),
    "DPM-Solver++(2S), lambda-düzgün": ("dpmpp2s", "lam"),
}
NFE_LISTE = [5, 9, 13, 21, 33, 51, 101]
sonuc = {"nfe": NFE_LISTE, "rms": {}, "w1": {}, "medyan": {}}
print(f"{'yöntem':<34}" + "".join(f"NFE={k:<9}" for k in NFE_LISTE))
print("-- RMS örnek hatası: sqrt(mean ||x - x_baş||^2), aynı x_T ile")
for ad, yg in yontemler.items():
    satir, w1s, meds = [], [], []
    for k in NFE_LISTE:
        N = N_den(yg[0], k)
        x = ornekle(yg, N, z_ana, y0_ana)
        satir.append(float(np.sqrt(((x - x_ref) ** 2).sum(1).mean())))
        meds.append(float(np.median(np.sqrt(((x - x_ref) ** 2).sum(1)))))
        w1s.append(kesit_w1(x, x_dogru, yonler))
    sonuc["rms"][ad] = satir
    sonuc["w1"][ad] = w1s
    sonuc["medyan"][ad] = meds
    print(f"{ad:<34}" + "".join(f"{v:<13.4g}" for v in satir))
print("-- Medyan örnek hatası: median ||x - x_baş||")
for ad in yontemler:
    print(f"{ad:<34}" + "".join(f"{v:<13.4g}" for v in sonuc['medyan'][ad]))
print(f"-- Kesilmiş W1 (gerçek veri örneğine; taban {taban:.4f})")
for ad in yontemler:
    print(f"{ad:<34}" + "".join(f"{v:<13.4f}" for v in sonuc['w1'][ad]))
```

#### 7. rho taraması ve stokastik churn

```
# ======================================================================
baslik("7. rho taraması ve stokastik churn")
print("Heun, sigma_min = 0,002, sigma_max = 80: RMS hata, N = 8 ve N = 18")
rho_liste = [1.0, 2.0, 3.0, 5.0, 7.0, 10.0]
rho_sonuc = {}
for N in (8, 18):
    satir = []
    for rho in rho_liste:
        sg = karras(N, rho=rho)
        x = heun(sg[0] * z_ana + y0_ana, sg)
        satir.append(float(np.sqrt(((x - x_ref) ** 2).sum(1).mean())))
    rho_sonuc[N] = satir
    print(f"  N = {N:<3}(NFE {2 * N - 1}): " + "  ".join(f"rho={rho:g}: {v:.4g}" for rho, v in zip(rho_liste, satir)))


def heun_churn(x, sg, S_churn, S_tmin, S_tmax, S_noise, r_):
    """Makale Algoritma 2 (sigma(t) = t, s(t) = 1). Son adım sigma = 0'a Euler."""
    N = len(sg)
    sg = np.append(sg, 0.0)
    for i in range(N):
        gam = min(S_churn / N, math.sqrt(2) - 1) if S_tmin <= sg[i] <= S_tmax else 0.0
        e = S_noise * r_.standard_normal(x.shape)
        sh = sg[i] + gam * sg[i]
        xh = x + math.sqrt(sh ** 2 - sg[i] ** 2) * e
        d = (xh - D(xh, sh)) / sh
        xn = xh + (sg[i + 1] - sh) * d
        if sg[i + 1] != 0:
            d2 = (xn - D(xn, sg[i + 1])) / sg[i + 1]
            xn = xh + (sg[i + 1] - sh) * 0.5 * (d + d2)
        x = xn
    return x


churn_sonuc = {}
print("Churn: Heun rho=7, S_tmin = 0,05, S_tmax = 50, S_noise = 1, S_churn = gamma N (gamma <= sqrt(2) - 1);")
print(f"  kesilmiş W1 (3 tohum ortalaması), taban {taban:.4f}")
GAM = (0.0, 0.1, 0.2, 0.3, math.sqrt(2) - 1)
for N in (6, 10, 18):
    satir = []
    for gam in GAM:
        S = gam * N
        sg = karras(N)
        v = []
        for tohum in range(3):
            r_ = np.random.default_rng(100 + tohum)
            x = heun_churn(sg[0] * r_.standard_normal((n_ana, 2)) + y0_ana, sg, S, 0.05, 50.0, 1.0, r_)
            v.append(kesit_w1(x, x_dogru, yonler))
        satir.append(float(np.mean(v)))
    churn_sonuc[N] = satir
    print(f"  N = {N:<3}(NFE {2 * N - 1}): " + "  ".join(f"gamma={g:.3f}: {v:.4f}" for g, v in zip(GAM, satir)))
```

#### 8. Diffusers zamanlayıcıları (CPU, ağ yok)

```
# ======================================================================
baslik("8. Diffusers zamanlayıcıları (CPU, ağ yok)")
try:
    import diffusers
    print("diffusers", diffusers.__version__)
    from diffusers import (EulerDiscreteScheduler, HeunDiscreteScheduler, DPMSolverMultistepScheduler,
                           DPMSolverSinglestepScheduler, DDIMScheduler, EDMEulerScheduler, EDMDPMSolverMultistepScheduler)
    cfg = dict(num_train_timesteps=1000, beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear")
    sch = EulerDiscreteScheduler(**cfg, use_karras_sigmas=True)
    sch.set_timesteps(10)
    sg_d = sch.sigmas.numpy().astype(np.float64)
    tum = np.sqrt((1 - sch.alphas_cumprod.numpy()) / sch.alphas_cumprod.numpy())
    sg_k = karras(10, smin=float(tum[0]), smax=float(tum[-1]), rho=7.0)
    print(f"EulerDiscrete(use_karras_sigmas=True), 10 adım: sigma_min = {tum[0]:.6f}, sigma_max = {tum[-1]:.4f}")
    print("  zamanlayıcı sigma:", np.array2string(sg_d, precision=5, suppress_small=True))
    print("  makale (5)       :", np.array2string(sg_k, precision=5, suppress_small=True))
    print(f"  max bağıl fark (son 0 hariç) = {np.abs(sg_d[:-1] / sg_k - 1).max():.2e}")
    sch2 = EulerDiscreteScheduler(**cfg)
    sch2.set_timesteps(10)
    print("  Karras'sız (aralıklı) sigma:", np.array2string(sch2.sigmas.numpy().astype(np.float64), precision=4, suppress_small=True))
    e = EDMEulerScheduler(sigma_min=0.002, sigma_max=80.0, sigma_data=0.5, rho=7.0)
    e.set_timesteps(10)
    sg_e = e.sigmas.numpy().astype(np.float64)
    print(f"EDMEulerScheduler (sigma_data = 0,5, rho = 7), 10 adım: makale (5) ile max bağıl fark = {np.abs(sg_e[:-1] / karras(10) - 1).max():.2e}")
    import torch
    sig_t = torch.tensor(2.0)
    smp = torch.ones(1, 1, 1, 1)
    print(f"  c_in(2) = {e.precondition_inputs(smp, sig_t).item():.6f} (elle {1 / math.sqrt(2 ** 2 + 0.5 ** 2):.6f}); c_noise(2) = {float(e.precondition_noise(sig_t)):.6f} (elle {0.25 * math.log(2):.6f})")
    for sinif, kw in ((EulerDiscreteScheduler, {}), (HeunDiscreteScheduler, {}),
                      (DPMSolverMultistepScheduler, {"algorithm_type": "dpmsolver++", "solver_order": 2}),
                      (DPMSolverSinglestepScheduler, {"solver_order": 2}), (DDIMScheduler, {})):
        s_ = sinif(**cfg, **kw)
        s_.set_timesteps(10)
        print(f"  {sinif.__name__:<30} {str(kw):<55} zaman adımı sayısı {len(s_.timesteps)}")
except Exception as ex:
    print("diffusers denetimi çalışmadı:", type(ex).__name__, str(ex)[:200])
```

#### 9. Şekiller ve sonuç dosyası

```
# ======================================================================
baslik("9. Şekiller ve sonuç dosyası")
renk = {"Euler VP-ODE, t-düzgün": "#999999", "DDIM=DPM-1, t-düzgün": "#d95f02", "DDIM=DPM-1, lambda-düzgün": "#e6ab02",
        "Euler (EDM), rho=7": "#7570b3", "Heun, t-düzgün": "#66a61e", "Heun, lambda-düzgün": "#1b9e77",
        "Heun (EDM), rho=7": "#0b6e4f", "DPM-Solver-2, lambda-düzgün": "#1f78b4", "DPM-Solver-2, rho=7": "#a6cee3",
        "DPM-Solver++(2S), lambda-düzgün": "#e7298a"}
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
for ad in yontemler:
    ax[0].loglog(NFE_LISTE, sonuc["rms"][ad], "o-", color=renk[ad], label=ad, ms=4)
    ax[1].loglog(NFE_LISTE, sonuc["w1"][ad], "o-", color=renk[ad], ms=4)
ax[0].set_xlabel("NFE")
ax[0].set_ylabel("RMS örnek hatası (başvuru çözüme göre)")
ax[0].set_title("Aynı x_T, yörünge hatası")
ax[1].axhline(taban, color="k", lw=0.8, ls="--")
ax[1].set_xlabel("NFE")
ax[1].set_ylabel("kesilmiş W1 (kesikli çizgi: örnekleme tabanı)")
ax[1].set_title("Gerçek veriye dağılım uzaklığı")
ax[0].legend(fontsize=7)
for a in ax:
    a.grid(alpha=0.3, which="both")
plt.tight_layout()
plt.savefig(CIKTI / "0013_nfe_hata.png", dpi=130)
plt.close()

fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
for ad, (hs, er) in yerel.items():
    ax[0].loglog(hs, er, "o-", label=ad)
ax[0].set_xlabel("adım h")
ax[0].set_ylabel("yerel hata")
ax[0].legend(fontsize=8)
ax[0].grid(alpha=0.3, which="both")
for ad, er in genel.items():
    ax[1].loglog(Ns, er, "o-", label=ad)
ax[1].set_xlabel("adım sayısı N")
ax[1].set_ylabel("genel hata")
ax[1].grid(alpha=0.3, which="both")
plt.tight_layout()
plt.savefig(CIKTI / "0013_mertebe.png", dpi=130)
plt.close()

fig, ax = plt.subplots(1, 5, figsize=(17, 3.6))
secim = [("Gerçek veri", None), ("Euler VP-ODE, t-düzgün", 9), ("DDIM=DPM-1, lambda-düzgün", 9), ("Heun (EDM), rho=7", 9), ("DPM-Solver-2, lambda-düzgün", 9)]
for a, (ad, k) in zip(ax, secim):
    if k is None:
        x = x_dogru[:3000]
    else:
        x = ornekle(yontemler[ad], N_den(yontemler[ad][0], k), z_ana[:3000], y0_ana[:3000])
    a.scatter(x[:, 0], x[:, 1], s=2, alpha=0.5)
    a.set_title(ad if k is None else f"{ad}\nNFE = {k}", fontsize=8)
    a.set_xlim(-5, 5)
    a.set_ylim(-5, 5)
    a.set_aspect("equal")
plt.tight_layout()
plt.savefig(CIKTI / "0013_ornekler.png", dpi=130)
plt.close()

sg_cizim = np.logspace(-3, 2, 300)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].semilogx(sg_cizim, SIGMA_VERI ** 2 / (sg_cizim ** 2 + SIGMA_VERI ** 2), label="c_skip")
ax[0].semilogx(sg_cizim, sg_cizim * SIGMA_VERI / np.sqrt(sg_cizim ** 2 + SIGMA_VERI ** 2), label="c_out")
ax[0].semilogx(sg_cizim, 1 / np.sqrt(sg_cizim ** 2 + SIGMA_VERI ** 2), label="c_in")
ax[0].set_ylim(0, 2.2)
ax[0].legend()
ax[0].set_xlabel("sigma")
ax[0].grid(alpha=0.3)
ln = np.log(sg_cizim)
ax[1].semilogx(sg_cizim, np.exp(-0.5 * ((ln + 1.2) / 1.2) ** 2) / (sg_cizim * 1.2 * math.sqrt(2 * math.pi)), label="p_train (log-normal)")
ax[1].set_xlabel("sigma")
ax[1].legend()
ax[1].grid(alpha=0.3)
plt.tight_layout()
plt.savefig(CIKTI / "0013_onkosul.png", dpi=130)
plt.close()

sonuc["taban"] = taban
sonuc["yerel"] = {k: v for k, v in yerel.items()}
sonuc["genel"] = {"N": Ns, **genel}
sonuc["rho"] = {"liste": rho_liste, **{str(k): v for k, v in rho_sonuc.items()}}
sonuc["churn"] = {str(k): v for k, v in churn_sonuc.items()}
sonuc["karras6"] = [float(v) for v in karras(6)]
sonuc["kayip_ideal"] = kayip_ideal
sonuc["sigma_veri"] = SIGMA_VERI
(CIKTI / "0013_sonuc.json").write_text(json.dumps(sonuc, ensure_ascii=False), encoding="utf-8")
print("yazıldı: 0013_nfe_hata.png, 0013_mertebe.png, 0013_ornekler.png, 0013_onkosul.png, 0013_sonuc.json")
print(f"toplam süre: {time.time() - T0:.1f} sn")
```

#### Çıktı

Aşağıdaki çıktı `asama-6/kod/cikti/0013_cikti.txt` dosyasından birebir alınmıştır.

```

======================================================================
1. Elle örnek: tek boyutlu Gauss verisi y ~ N(0, 0,5^2), sigma_data = 0,5
======================================================================
sigma = 2.0: c_skip = 0.058824, c_out = 0.485071, c_in = 0.485071, c_noise = 0.173287
lambda(sigma) = 4.250000; lambda * c_out^2 = 1.000000
c_skip^2 sigma^2 + (1 - c_skip)^2 sigma_data^2 = 0.235294; c_out^2 = 0.235294
Monte Carlo (2e6): Var[c_in (y+n)] = 0.9996; Var[F_hedef] = 0.9999
x_a = 1.5, sigma: 2.0 -> 1.0
D(x_a; 2.0) = 0.088235; d_a = (x_a - D)/sigma = 0.705882
Euler: x = 0.794118
D(x_euler; 1.0) = 0.158824; d' = 0.635294
Heun:  x = 0.829412
tam:   x = 0.813489; Euler hatası -0.019372; Heun hatası +0.015923
DPM-Solver-2: sigma_ara = 1.414214, u = 1.086504, D(u; sigma_ara) = 0.120723, eps(u) = 0.682910
              x = 0.817090, hata +0.003600
DPM-Solver++(2S): u = 1.086504, D(u; sigma_ara) = 0.120723, oran sigma_son/sigma = 0.5000
              x = 0.810361, hata -0.003128
rho = 7 ızgarası, N = 6 (sigma_max = 80, sigma_min = 0,002): [80.       24.408342  5.838948  0.965417  0.085087  0.002   ]
   (son nokta sigma_N = 0 eklenir) adım oranları sigma_{i+1}/sigma_i: [0.3051 0.2392 0.1653 0.0881 0.0235]
   adım uzunlukları sigma_i - sigma_{i+1}: [55.5917 18.5694  4.8735  0.8803  0.0831]
lambda-düzgün ızgara N = 6: [80.        9.608995  1.15416   0.138629  0.016651  0.002   ]
t-düzgün (VP) ızgara N = 6: [80.       16.614348  4.794944  1.77687   0.664392  0.002   ]

======================================================================
2. EDM ODE'si ile Song ve ark. (13): sayısal eşdeğerlik
======================================================================
t = 0.37: s = 0.496795, sigma = 1.746933, beta = 7.4630
max |Song (13) - EDM Algoritma 1 satır 4| = 6.217e-15 (bileşen ölçeği 7.29)
g^2/2 = s^2 sigma' sigma kontrolü: 3.731500 vs 3.731500
VP akışı t: 0.9335 -> 0.000040; EDM akışı sigma: 80.0 -> 0.002
max |x_VP(t_min)/s - x_EDM(sigma_min)| = 2.581e-10  (NFE: 434 ve 866)
VE akışı t = sigma^2: 6400 -> 0.000004; max |x_VE - x_EDM| = 1.289e-09
çözüm D(x_EDM; sigma_min) ile veri ortalaması: |D - x| max = 2.387e-05
DDPM (Ders 0009) takvimi: sigma_j = sqrt((1 - abar_j)/abar_j): j = 1: 0.010001, j = 500: 3.424137, j = 1000: 157.4073
   s_j = sqrt(abar_j) = 1/sqrt(1 + sigma_j^2): j = 1000: 0.006353 vs 0.006353

======================================================================
3. Ön koşullandırma ve eğitim kaybı (bölüm 5)
======================================================================
karışımın sigma_data'sı (bileşen başına std): 1.9000
sigma        c_skip     c_out      c_in       c_noise    lambda     lambda*c_out^2
0.002        0.999999   0.002000   0.526315   -1.553652  2.5e+05    1.000000
0.02         0.999889   0.019999   0.526287   -0.978006  2500       1.000000
0.2          0.989041   0.198901   0.523424   -0.402359  25.28      1.000000
1            0.783080   0.884918   0.465746   0.000000   1.277      1.000000
1.9          0.500000   1.343503   0.372161   0.160463   0.554      1.000000
5            0.126180   1.776089   0.186957   0.402359   0.317      1.000000
20           0.008944   1.891484   0.049776   0.748933   0.2795     1.000000
80           0.000564   1.899464   0.012496   1.095507   0.2772     1.000000
sigma = 0.2: argmin c_out^2 üzerinde c_skip = 0.98904; formül 0.98904
sigma = 1.9: argmin c_out^2 üzerinde c_skip = 0.50000; formül 0.50000
sigma = 20.0: argmin c_out^2 üzerinde c_skip = 0.00894; formül 0.00894
sigma = 0.2: Var[c_in x] = 0.9976; Var[F_hedef] = 0.9999
sigma = 1.9: Var[c_in x] = 0.9994; Var[F_hedef] = 0.9998
sigma = 20.0: Var[c_in x] = 0.9981; Var[F_hedef] = 0.9977
p_train: medyan sigma = 0.3013 (exp(-1,2) = 0.3012); P(0,05 < sigma < 5) = 0.9232
         P(sigma < 0,002) = 0.00001; P(sigma > 80) = 0.000000
ideal D için lambda(sigma) E||D(y+n;sigma) - y||^2 / 2 (sigma_data ile):
  sigma = 0.002    E||D - y||^2/2 = 0.000004   lambda * (...) = 1.006821
  sigma = 0.02     E||D - y||^2/2 = 0.000398   lambda * (...) = 0.995816
  sigma = 0.2      E||D - y||^2/2 = 0.034380   lambda * (...) = 0.869019
  sigma = 1        E||D - y||^2/2 = 0.238873   lambda * (...) = 0.305043
  sigma = 1.9      E||D - y||^2/2 = 0.923521   lambda * (...) = 0.511646
  sigma = 5        E||D - y||^2/2 = 2.812279   lambda * (...) = 0.891516
  sigma = 20       E||D - y||^2/2 = 3.567124   lambda * (...) = 0.997041
  sigma = 80       E||D - y||^2/2 = 3.624158   lambda * (...) = 1.004488

======================================================================
4. DDIM = Euler (sigma uzayı) = DPM-Solver-1
======================================================================
N = 12, rho = 7: max |Euler(sigma) - DDIM (12)| = 7.655e-14; max |Euler - DPM-Solver-1 (3.7)| = 2.737e-14

======================================================================
5. Hata mertebesi (kapalı çözümlü Gauss ODE'si, sigma_data = 0,5)
======================================================================
Yerel hata: sigma_a = 1, x_a = 1 (kapalı çözümde), adım h = sigma_a - sigma_b; h yarılanınca oran 2^p
  Euler(=DDIM)      hatalar 1.857e-02, 3.801e-03, 8.692e-04, 2.083e-04; oranlar 4.886, 4.373, 4.172; p = 2.061
  Heun              hatalar 7.660e-03, 6.935e-04, 7.424e-05, 8.609e-06; oranlar 11.045, 9.341, 8.624; p = 3.108
  DPM-Solver-2      hatalar 2.644e-03, 2.209e-04, 2.331e-05, 2.694e-06; oranlar 11.971, 9.477, 8.653; p = 3.113
  DPM-Solver++(2S)  hatalar 2.137e-03, 2.037e-04, 2.249e-05, 2.649e-06; oranlar 10.493, 9.058, 8.490; p = 3.086
Genel hata: sigma_a = 4 -> 0,5 (düzgün sigma), N adım; hata tam çözüme göre
  Euler(=DDIM)      hatalar 1.82e-02, 1.02e-02, 5.32e-03, 2.70e-03, 1.36e-03, 6.80e-04; log-log eğim -0.990
  Heun              hatalar 1.71e-02, 4.48e-03, 1.10e-03, 2.70e-04, 6.66e-05, 1.65e-05; log-log eğim -2.021
  DPM-Solver-2      hatalar 5.37e-03, 1.62e-03, 4.20e-04, 1.04e-04, 2.57e-05, 6.38e-06; log-log eğim -2.013
  DPM-Solver++(2S)  hatalar 3.64e-03, 1.25e-03, 3.64e-04, 9.67e-05, 2.48e-05, 6.27e-06; log-log eğim -1.954

======================================================================
6. Ana deney: 2B Gauss karışımı, NFE'ye göre örnek hatası
======================================================================
başvuru çözüm: Heun, rho = 7, N = 1500 (NFE = 2999); N = 3000 ile RMS farkı 1.26e-05
kesilmiş W1 tabanı (iki bağımsız gerçek örnek, n = 20000): 0.02841; başvuru çözüm - gerçek örnek: 0.02784
veri karışımı: ortalama [0.81  0.819], bileşen std'si [1.895 1.899]
yöntem                            NFE=5        NFE=9        NFE=13       NFE=21       NFE=33       NFE=51       NFE=101      
-- RMS örnek hatası: sqrt(mean ||x - x_baş||^2), aynı x_T ile
Euler VP-ODE, t-düzgün            0.4784       0.3368       0.2748       0.2112       0.1553       0.12         0.08551      
DDIM=DPM-1, t-düzgün              0.7817       0.4888       0.3683       0.2629       0.1953       0.1473       0.08447      
DDIM=DPM-1, lambda-düzgün         1.394        0.7603       0.5594       0.3906       0.2835       0.2163       0.1427       
Euler (EDM), rho=7                1.101        0.6552       0.4861       0.3393       0.2503       0.1901       0.122        
Heun, t-düzgün                    10.46        0.7864       0.3668       0.175        0.09857      0.05886      0.03006      
Heun, lambda-düzgün               59.73        3.794        1.167        0.3457       0.1607       0.09773      0.04802      
Heun (EDM), rho=7                 12.34        2.047        0.6618       0.197        0.09204      0.05705      0.03037      
DPM-Solver-2, lambda-düzgün       11.53        2.607        0.6624       0.1942       0.09866      0.05534      0.02634      
DPM-Solver-2, rho=7               3.221        1.523        0.5806       0.143        0.0642       0.03816      0.01725      
DPM-Solver++(2S), lambda-düzgün   1.335        0.6632       0.4146       0.2519       0.1583       0.08676      0.03609      
-- Medyan örnek hatası: median ||x - x_baş||
Euler VP-ODE, t-düzgün            0.1088       0.05927      0.04106      0.02578      0.0166       0.01082      0.005507     
DDIM=DPM-1, t-düzgün              0.3765       0.2091       0.144        0.08892      0.05658      0.03663      0.01855      
DDIM=DPM-1, lambda-düzgün         0.6698       0.2792       0.179        0.1116       0.07027      0.04542      0.02289      
Euler (EDM), rho=7                0.6395       0.2522       0.1751       0.1066       0.06784      0.04387      0.02217      
Heun, t-düzgün                    8.602        0.5362       0.1773       0.05569      0.02004      0.007923     0.001932     
Heun, lambda-düzgün               55.86        3.075        0.9366       0.2128       0.0655       0.02388      0.005412     
Heun (EDM), rho=7                 10.5         1.692        0.5774       0.1521       0.04894      0.01863      0.004388     
DPM-Solver-2, lambda-düzgün       7.885        2.159        0.3619       0.1056       0.0312       0.01187      0.00276      
DPM-Solver-2, rho=7               2.345        0.9146       0.3566       0.0957       0.02806      0.01089      0.002605     
DPM-Solver++(2S), lambda-düzgün   0.663        0.1814       0.1062       0.04735      0.01997      0.00901      0.002404     
-- Kesilmiş W1 (gerçek veri örneğine; taban 0.0284)
Euler VP-ODE, t-düzgün            0.1299       0.0683       0.0521       0.0401       0.0334       0.0307       0.0293       
DDIM=DPM-1, t-düzgün              0.2941       0.1468       0.0962       0.0564       0.0397       0.0326       0.0289       
DDIM=DPM-1, lambda-düzgün         0.6705       0.2858       0.1864       0.1078       0.0651       0.0427       0.0301       
Euler (EDM), rho=7                0.5356       0.2428       0.1580       0.0916       0.0558       0.0393       0.0294       
Heun, t-düzgün                    5.6078       0.3919       0.1428       0.0559       0.0346       0.0297       0.0283       
Heun, lambda-düzgün               35.7247      2.2150       0.6446       0.1732       0.0625       0.0353       0.0289       
Heun (EDM), rho=7                 6.6518       1.1197       0.3812       0.1117       0.0468       0.0316       0.0283       
DPM-Solver-2, lambda-düzgün       5.7841       1.4165       0.3195       0.0878       0.0384       0.0297       0.0281       
DPM-Solver-2, rho=7               1.6606       0.7683       0.2928       0.0737       0.0351       0.0290       0.0279       
DPM-Solver++(2S), lambda-düzgün   0.6410       0.1921       0.1027       0.0455       0.0275       0.0254       0.0270       

======================================================================
7. rho taraması ve stokastik churn
======================================================================
Heun, sigma_min = 0,002, sigma_max = 80: RMS hata, N = 8 ve N = 18
  N = 8  (NFE 15): rho=1: 6.63  rho=2: 0.9798  rho=3: 0.5601  rho=5: 0.4297  rho=7: 0.5064  rho=10: 0.5102
  N = 18 (NFE 35): rho=1: 2.473  rho=2: 0.1762  rho=3: 0.07404  rho=5: 0.07063  rho=7: 0.08505  rho=10: 0.09941
Churn: Heun rho=7, S_tmin = 0,05, S_tmax = 50, S_noise = 1, S_churn = gamma N (gamma <= sqrt(2) - 1);
  kesilmiş W1 (3 tohum ortalaması), taban 0.0284
  N = 6  (NFE 11): gamma=0.000: 0.8095  gamma=0.100: 0.9434  gamma=0.200: 1.0807  gamma=0.300: 1.2207  gamma=0.414: 1.3755
  N = 10 (NFE 19): gamma=0.000: 0.1352  gamma=0.100: 0.1633  gamma=0.200: 0.1863  gamma=0.300: 0.2108  gamma=0.414: 0.2415
  N = 18 (NFE 35): gamma=0.000: 0.0364  gamma=0.100: 0.0460  gamma=0.200: 0.0565  gamma=0.300: 0.0617  gamma=0.414: 0.0668

======================================================================
8. Diffusers zamanlayıcıları (CPU, ağ yok)
======================================================================
diffusers 0.43.0
EulerDiscrete(use_karras_sigmas=True), 10 adım: sigma_min = 0.029168, sigma_max = 14.6146
  zamanlayıcı sigma: [14.61465  9.10294  5.4784   3.16861  1.74942  0.91408  0.44692  0.2014
  0.08191  0.02917  0.     ]
  makale (5)       : [14.61465  9.10294  5.4784   3.16861  1.74942  0.91408  0.44692  0.2014
  0.08191  0.02917]
  max bağıl fark (son 0 hariç) = 6.39e-08
  Karras'sız (aralıklı) sigma: [14.6146  7.8399  4.6092  2.9183  1.9502  1.3449  0.9324  0.625   0.3687
  0.0292  0.    ]
EDMEulerScheduler (sigma_data = 0,5, rho = 7), 10 adım: makale (5) ile max bağıl fark = 4.75e-08
  c_in(2) = 0.485071 (elle 0.485071); c_noise(2) = 0.173287 (elle 0.173287)
  EulerDiscreteScheduler         {}                                                      zaman adımı sayısı 10
  HeunDiscreteScheduler          {}                                                      zaman adımı sayısı 19
  DPMSolverMultistepScheduler    {'algorithm_type': 'dpmsolver++', 'solver_order': 2}    zaman adımı sayısı 10
  DPMSolverSinglestepScheduler   {'solver_order': 2}                                     zaman adımı sayısı 10
  DDIMScheduler                  {}                                                      zaman adımı sayısı 10

======================================================================
9. Şekiller ve sonuç dosyası
======================================================================
yazıldı: 0013_nfe_hata.png, 0013_mertebe.png, 0013_ornekler.png, 0013_onkosul.png, 0013_sonuc.json
toplam süre: 70.3 sn
```

#### Çıktıyı oku

- **Bölüm 1:** elle örnekteki bütün sayılar kodla aynıdır. Monte Carlo birim varyans denetimi 0,9996 ve 0,9999.
- **Bölüm 2:** EDM Algoritma 1 satır 4 ile Song (13) aynı noktada 6,2×10⁻¹⁵ farkla eşit. VP akışı *t*'de (0,9335 → 0,00004, 434 işlev çağrısı) ve EDM akışı *σ*'da (80 → 0,002) uç noktada 2,6×10⁻¹⁰ farklıdır; VE için 1,3×10⁻⁹. Üç akış aynı ODE'dir; fark yalnız zaman parametresidir. Son noktada |*D* − *x*| en çok 2,4×10⁻⁵: *σ*ₘᵢₙ = 0,002'de Euler ile sıfıra atlamak ihmal edilebilir.
- **Bölüm 3:** `σ_(data) = 1,9` (hesaplanan: √(4,25 − 0,64)). *λc*ₒᵤₜ² = 1 her *σ*'da. Izgara taraması *c*ₛₖᵢₚ'in en küçükleyicisini formülle beş hane eşleştirir (örn. *σ* = 1,9: 0,50000). *p*ₜᵣₐᵢₙ: medyan *σ* = 0,3013; `P(0,05< σ< 5) = 0,9232`. İdeal *D* için normalleştirilmiş kayıp λ(σ) 𝔼‖*D* − *y*‖2/2: uçlarda ≈ 1,00 (*σ* = 0,002: 1,0068; *σ* = 80: 1,0045), *σ* = 1'de 0,3050. İdeal gürültü gidericisi bile yalnız orta *σ* bölgesinde "önemsiz tahminden" belirgin iyidir; makalenin eğitimi bu bölgeye odaklama gerekçesi budur.
- **Bölüm 4:** DDIM, Euler ve DPM-Solver-1 aynı sayılardır (10⁻¹⁴ mertebesi).
- **Bölüm 5:** yerel hata oranları: Euler 4,17 (*p* = 2,06), Heun 8,62 (*p* = 3,11), DPM-Solver-2 8,65, DPM-Solver++(2S) 8,49. Genel hata log-log eğimleri: Euler −0,99, Heun −2,02, DPM-Solver-2 −2,01, DPM-Solver++(2S) −1,95. Teori (birinci ve ikinci mertebe) ölçümle örtüşür.
- **Bölüm 6:** ana sonuçlar aşağıda tablolarda.
- **Bölüm 7:** *ρ* taramasında *N* = 18 için Heun RMS hatası *ρ* = 1: 2,473; *ρ* = 3: 0,0740; *ρ* = 5: 0,0706; *ρ* = 7: 0,0851; *ρ* = 10: 0,0994. Churn her durumda W1'i büyütür (*N* = 18: 0,0364 → 0,0668, *γ* sıfırdan √2 − 1'e).
- **Bölüm 8:** Diffusers `use_karras_sigmas=True` ızgarası makale (5) ile bağıl 6,4×10⁻⁸ farklıdır. `EDMEulerScheduler` ızgarası 4,8×10⁻⁸; *c*ᵢₙ(2) = 0,485071 ve *c*ₙₒᵢₛₑ(2) = 0,173287 elle değerlerle aynıdır. `HeunDiscreteScheduler`, 10 adım için 19 zaman adımı üretir: 2*N* − 1.

#### Ana deney: NFE'ye göre hata

Tablolar `0013_sonuc.json`'dan (çıktı bölüm 6 ile aynı sayılar, 4 anlamlı hane). Birinci mertebe yöntemlerde NFE = adım sayısı; ikinci mertebede *N* = (NFE + 1)/2.

**Medyan yörünge hatası** `median‖x − x_(başvuru)‖`:

![Tablo](gorsel/k4-tab-04.png)

**Kesilmiş W1** (gerçek veriye; taban 0,0284):

![Tablo](gorsel/k4-tab-05.png)

![NFE değerine göre medyan örnek hatası, logaritmik eksenlerde altı örnekleyici](gorsel/k4-sek-04.png)

*Şekil 4. NFE'ye göre medyan yörünge hatası (log-log, aynı *x*₀). Euler ve DDIM eğrileri *N*⁻¹ eğimine, Heun ve DPM-Solver-2 *N*⁻² eğimine yaklaşır. Düşük NFE'de (5-9) Heun ve DPM-Solver-2 (ikisi de *ε*'yı sabit tutar) Euler'den kötüdür; *N* = 3'te büyük adımlar yörüngeyi dağıtır. DPM-Solver++(2S) bu bölgede DPM-Solver-2'ye göre çok daha kararlıdır. NFE 101'de ikinci mertebe yöntemler birinci mertebeden daha iyidir (en az 1,3 kat; çoğunda 2 kat ve üstü). Bütün on eğri 0013\_*nfe*\_*hata*.*png* dosyasındadır.*

![Sol: NFE'ye göre RMS yörünge hatası, on örnekleyici ve ızgara; sağ: NFE'ye göre kesilmiş Wasserstein-1, kesikli çizgi örnekleme tabanı](gorsel/k4-sek-05.png)

*Şekil 5. Bütün on örnekleyici/ızgara çifti. Sol: RMS yörünge hatası, aynı *x*₀ ile. Sağ: gerçek veri örneğine kesilmiş W1; kesikli çizgi iki bağımsız gerçek örneğin uzaklığıdır (0,0284). NFE 51'de ikinci mertebe yöntemlerin W1'i 0,0254-0,0353 aralığındadır, yani tabana yakındır; bundan sonra farkı yalnız sol panel (yörünge hatası) gösterir.*

![Gerçek veri ve NFE 9 ile dört örnekleyicinin ürettiği 3000 nokta, iki bileşenli Gauss karışımı](gorsel/k4-sek-06.png)

*Şekil 6. NFE = 9 ile aynı *x*₀'dan üretilen 3000 nokta. Soldan sağa: gerçek veri, Euler (VP ODE), DDIM (*λ*-düzgün), Heun (*ρ* = 7), DPM-Solver-2 (*λ*-düzgün). Euler (VP ODE) iki modu doğru yerde verir; modlar arasında az sayıda köprü nokta kalır. DDIM modları doğru yere koyar ama büzüşmüş ve köprülüdür. Heun (*ρ* = 7, *N* = 5 nokta) iki modu eksenlerin dışına kadar dağıtır. DPM-Solver-2 noktaları köşegen boyunca bir şerit üzerine toplar ve modlardan uzaklaştırır.*

![Sol: yerel hata adıma göre log-log; sağ: genel hata adım sayısına göre log-log; dört çözücü](gorsel/k4-sek-07.png)

*Şekil 7. Kapalı çözümlü Gauss ODE'sinde hata mertebesi. Sol: yerel hata (Euler eğimi 2, ikinci mertebe yöntemler eğimi 3). Sağ: genel hata (eğim −1 ve −2). Sayılar çıktı bölüm 5'tedir.*

![Sol: c_skip, c_out ve c_in katsayıları sigma ile; sağ: log-normal p_train yoğunluğu](gorsel/k4-sek-08.png)

*Şekil 8. Sol: ön koşullandırma katsayıları (Şekil 3 ile aynı). Sağ: *σ* üzerinde log-normal eğitim yoğunluğu (*P*ₘₑₐₙ = −1,2, `P_std = 1,2`); kütle *σ* ≈ 0,3 civarındadır.*

#### Ana deneyden okunanlar

- **Birinci mertebe, NFE 101:** medyan hata Euler (VP ODE) 0,005507, DDIM (*t*-düzgün) 0,01855, Euler *ρ* = 7 0,02217. DDIM'in Euler'den üstün olduğu iddiası (DPM-Solver §4.1, görüntü modelleri) bu oyuncak problemde tekrarlanmadı: aynı ızgarada VP koordinatında Euler daha küçük hata verir. Nedenini ayrıştırmadım; iki yöntem de birinci mertebedir ve sabitleri veriye bağlıdır.
- **İkinci mertebe, NFE 101:** medyan Heun (*t*-düzgün) 0,001932, DPM-Solver++(2S) 0,002404, DPM-Solver-2 (*ρ* = 7) 0,002605, Heun (*ρ* = 7) 0,004388. Heun (*ρ* = 7) dışındakiler birinci mertebenin en iyisinden (0,005507) en az iki kat küçük; Heun (*ρ* = 7) 1,3 kat küçük. Heun için NFE 51'den 101'e medyan 0,01863 → 0,004388: oran 4,2, yani ikinci mertebe.
- **Düşük NFE:** NFE 5'te Heun *ρ* = 7 medyan hatası 10,5, RMS 12,34; Euler *ρ* = 7 için 0,64 ve 1,10. Heun'un düzeltme adımı büyük adımda hatayı büyütür; tek NFE 5 çalıştırması *N* = 3 noktadır. DPM-Solver++(2S) *λ*-düzgün ızgarada NFE 5'te W1 0,641, NFE 9'da 0,192 verir; aynı ızgarada DPM-Solver-2 5,78 ve 1,42. Veri tahmini, *ε* tahminine göre bu bölgede kararlıdır.
- **RMS ve medyan.** Heun *ρ* = 7 için RMS NFE 51'den 101'e 0,05705 → 0,03037 (oran 1,9); medyan 0,01863 → 0,004388 (oran 4,2). RMS, iki mod arasındaki sınıra yakın az sayıda örneğin yanlış moda düşmesinden (hata ≈ 4-5) şişer. Mertebeyi medyanla ölç.
- **Izgara.** *N* = 18 Heun için *ρ* = 5 en iyi (0,0706); *ρ* = 7 0,0851. Makalenin *ρ* = 7 seçimi görüntü ağlarına göre ayarlıdır; bu veri için *ρ* = 3-5 daha iyidir. *ρ* = 1 (doğrusal *σ*) bu bütçede çok kötü (2,47): küçük *σ* bölgesinde adım çok büyük.
- **Churn.** Analitik (kusursuz) gürültü gidericiyle *γ* arttıkça W1 monoton büyür: *N* = 10 için 0,1352, 0,1633, 0,1863, 0,2108, 0,2415. Gürültü ekleyip geri almak, çözücü hatasını büyütür ve düzeltilecek bir ağ hatası yoktur. Makalenin faydası gerçek ağlarda (ağ hatasını düzeltme) görülür; bu deney onu ölçmez.

### Sık yapılan hatalar

**Hata 1: EDM (4)'te 1/s çarpanını unutmak.** Belirti: VP koordinatında yazılan ODE'nin sağ tarafı, Song ve ark. (13) ile tutmaz (skor terimi yanlış ölçeklenir). Neden: (4)'teki ∇ₓ ln *p*(*x*/*s*; *σ*) bileşke fonksiyonun gradyanıdır; *p*ₜ(*x*) = *s*⁻ᵈ*p*(*x*/*s*; *σ*) olduğundan ∇ₓ ln *p*ₜ = (1/*s*)(∇ln *p*)(*x*/*s*; *σ*). Skoru "*x*/*s* noktasındaki skor" diye alırsan bir *s* çarpanı eksik kalır. Doğrulama: Algoritma 1 satır 4 (*σ̇*/*σ* + (*ṡ*/*s*))*x* − (*σ̇s*/*σ*)*D*(*x*/*s*; *σ*) biçimini kullan; kod bunu Song (13) ile 6,2×10⁻¹⁵ farkla eşler.

**Hata 2: Heun'u her NFE bütçesinde Euler'den iyi sanmak.** Belirti: "ikinci mertebe her zaman daha iyi" deyip NFE 5-9'da Heun seçmek. Neden: Heun, adım başına iki çağrı yapar ve yalnız adım yeterince küçükse Euler'i geçer. NFE 5'te (*N* = 3) Heun *ρ* = 7 medyan hatası 10,5, Euler *ρ* = 7 0,64. Heun *ρ* = 7 NFE 21'de 0,1521, Euler 0,1066; NFE 33'te Heun 0,04894, Euler 0,06784. Makale de ikinci mertebeyi NFE 35 ve üzerinde (*N* = 18) kullanır. Düzeltme: bütçe 20 çağrının altındaysa kararlı bir çözücü (DPM-Solver++, birinci mertebe) ya da daha sık adım seç.

**Hata 3: NFE'yi adım sayısıyla karıştırmak.** Belirti: "Heun 10 adım = Euler 10 adım" karşılaştırması. Neden: Heun *N* noktalı ızgarada 2*N* − 1 çağrı yapar (son adım Euler). Aynı bütçede (NFE 19) Heun 10 nokta, Euler 19 nokta kullanır. Diffusers `HeunDiscreteScheduler` 10 adım için 19 zaman adımı üretir (çıktı bölüm 8). Düzeltme: eğrileri her zaman NFE ekseninde çiz.

**Hata 4: Churn'ü "hata düzeltir" diye açmak.** Belirti: `S_(churn)` büyütülür, kalite düşer. Neden: churn, çözücü hatasını büyütür (*σ̂* > *σ* noktasından daha uzun bir adım atılır) ve yalnız ağ hatasını düzeltmeyi hedefler. Kusursuz gürültü gidericiyle ölçüm: *N* = 18, *γ* = 0 → √2 − 1 için W1 0,0364 → 0,0668. Gerçek ağda da makale (EDM §4) fazla churn'ün ayrıntı kaybına ve aşırı doygunluğa yol açtığını bildirir; *S*ₜₘᵢₙ, *S*ₜₘₐₓ, *S*ₙₒᵢₛₑ her model için aranır. Düzeltme: önce `S_(churn) = 0` ile ölç.

**Hata 5: Mertebeyi RMS ile ölçmek.** Belirti: "Heun ikinci mertebe değil, eğim yaklaşık −0,9". Neden: RMS, birkaç yanlış moda düşen örneğin karesiyle şişer. Heun *ρ* = 7, NFE 51 → 101: RMS 0,05705 → 0,03037 (oran 1,9), medyan 0,01863 → 0,004388 (oran 4,2). Düzeltme: mertebe için kapalı çözümlü bir problem (çıktı bölüm 5) ya da medyan kullan.

**Hata 6: ρ = 7'yi her veri için en iyi saymak.** Belirti: farklı veri ya da ağda *ρ* = 7 beklenenden kötü. Neden: *ρ* hiper-parametredir. Makale görüntü ağları için *ρ* = 7 bulmuştur. Bu derste (*N* = 18, Heun) *ρ* = 5 en iyidir: 0,0706 ve *ρ* = 7: 0,0851. Aralık geniştir (*ρ* = 3: 0,0740, *ρ* = 10: 0,0994). Düzeltme: *ρ* ∈ {3, 5, 7, 10} tara.

**Hata 7: use\_karras\_sigmas'ı EDM'in tamamı sanmak.** Belirti: "Karras ızgarası açık, yani EDM". Neden: Diffusers'ta `use_karras_sigmas=True` yalnız *σ* ızgarasını (5) ile değiştirir (çıktı bölüm 8: bağıl fark 6,4×10⁻⁸). Ön koşullandırma (*c*ᵢₙ, *c*ₒᵤₜ, *c*ₙₒᵢₛₑ), kayıp ağırlığı ve *p*ₜᵣₐᵢₙ eğitimle ilgilidir; yalnız EDM ile eğitilmiş ağda anlamlıdır. SD 1.5 gibi *ε*-parametreli ağlara *c*ₛₖᵢₚ, *c*ₒᵤₜ uygulamak yanlıştır. Düzeltme: *ε*-ağlarda yalnız ızgarayı değiştir; EDM zamanlayıcılarını EDM ağlarıyla kullan.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** `σ_(data) = 0,5` ve *σ* = 2 için EDM ön koşullandırmasında *c*ₒᵤₜ(*σ*) kaçtır?

a) 0,0588

b) 0,2425

c) 0,4851

d) 0,9701

**Soru 2.** Aynı veri (*y* ∼ 𝒩(0, 0,5²)), *x* = 0,8, *σ* = 1 → 0,5. Bir Heun adımı *x*'i kaça götürür?

a) 0,4800

b) 0,5200

c) 0,5060

d) 0,5600

**Soru 3.** EDM Algoritma 1 ile *σ*₀, …, *σ*₉ (10 nokta) ve *σ*₁₀ = 0 ızgarasında Heun sürücüsü kaç ağ çağrısı yapar?

a) 10

b) 19

c) 20

d) 18

**Soru 4.** DDIM (*η* = 0), DPM-Solver-1 ve EDM'in Euler adımı için hangisi doğrudur?

a) DDIM ikinci mertebedir, çünkü yarı doğrusal yapının doğrusal kısmını tam çözer

b) DPM-Solver-1 ve DDIM aynı ızgarada bile farklı *x*ᵢ₊₁ verir

c) Euler adımı yalnız VP koordinatında DDIM ile aynıdır

d) *x*/*α* ölçeğinde (*σ* = *ς*/*α*) üçü de *x* + (*σ*ᵢ₊₁ − *σ*ᵢ) *ε*'dur; sayısal fark 10⁻¹⁴ mertebesindedir

**Soru 5.** DPM-Solver-2 ile DPM-Solver++(2S) arasındaki yapısal fark nedir?

a) DPM-Solver adım içinde gürültü tahminini *ε*, DPM-Solver++ veri tahminini *D* sabit varsayar; birinci mertebede ikisi de DDIM'dir

b) DPM-Solver++ ağa iki kat fazla çağrı yapar

c) DPM-Solver++ yalnız stokastik ODE'lere uygulanır

d) DPM-Solver++ *λ* yerine *t* ekseninde ara nokta alır

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

### Kendin yap

1. **Ön koşullandırma, *σ* = 0,5.** `σ_d = 0,5`. *c*ₛₖᵢₚ, *c*ₒᵤₜ, *c*ᵢₙ, *c*ₙₒᵢₛₑ, *λ*(*σ*) ve *λc*ₒᵤₜ² değerlerini hesapla. `σ = σ_d` olduğunda *c*ₛₖᵢₚ neden 0,5'tir? **Cevap:**  `σ^2 + σ_d^2 = 0,5`; √(0,5) = 0,707107. *c*ₛₖᵢₚ = 0,25/0,5 = 0,5. *c*ₒᵤₜ = 0,25/0,707107 = 0,353553. *c*ᵢₙ = 1/0,707107 = 1,414214. *c*ₙₒᵢₛₑ = (1/4) ln 0,5 = −0,173287. *λ* = 0,5/0,0625 = 8. *λc*ₒᵤₜ² = 8·0,125 = 1. `σ = σ_d` için `c_(skip) = σ_d^2/(2σ_d^2) = 1/2`: sinyal ve gürültü varyansı eşit, optimal doğrusal tahmin *x*/2'dir. Ağ, bu tahminin üzerine düzeltme ekler.
2. **Bir adım, üç çözücü.** Aynı veri, *x* = 0,8, *σ* = 1 → 0,5. Euler, Heun ve DPM-Solver-2 sonuçlarını ve tam çözüme göre hatalarını yaz. DPM-Solver-2 için ara nokta ve *ε*(*u*) değerlerini ver. **Cevap:**  *D*(0,8; 1) = 0,16, *d* = 0,64. Euler: 0,8 − 0,5·0,64 = 0,48. *D*(0,48; 0,5) = 0,24, *d*′ = 0,48. Heun: 0,8 − 0,5·0,56 = 0,52. Tam: 0,8√(0,5)/√(1,25) = 0,505964. Euler hatası −0,025964, Heun hatası +0,014036. DPM-Solver-2: *σ*ₘ = √(1·0,5) = 0,707107; *u* = 0,8 + (0,707107 − 1)·0,64 = 0,612548; *D*(*u*; *σ*ₘ) = 0,25/(0,25 + 0,5)·0,612548 = 0,333333·0,612548 = 0,204183 (*σ*ₘ² = 0,5). *ε*(*u*) = (0,612548 − 0,204183)/0,707107 = 0,577516. *x* = 0,8 + (0,5 − 1)·0,577516 = 0,511242. Hata +0,005278. DPM-Solver-2'nin hatası Heun'unkinin yaklaşık 1/2,7'si, Euler'inkinin yaklaşık 1/4,9'u (bu büyük adımda).
3. **Bütçe ve mertebe.** Bölüm 5'in genel hata tablosunda (*σ*: 4 → 0,5, düzgün; *N* adım): Euler *N* = 4, 8, 16, 32, 64, 128 için 1,82×10⁻², 1,02×10⁻², 5,32×10⁻³, 2,70×10⁻³, 1,36×10⁻³, 6,80×10⁻⁴; Heun için 1,71×10⁻², 4,48×10⁻³, 1,10×10⁻³, 2,70×10⁻⁴, 6,66×10⁻⁵, 1,65×10⁻⁵. Bu tabloda Heun *N* adımda 2*N* çağrı yapar (son adımsız). NFE = 8, 32 ve 128 için Euler ve Heun hatalarını karşılaştır. Hangi bütçede Heun üstündür? **Cevap:**  NFE 8: Euler *N* = 8: 1,02×10⁻²; Heun *N* = 4: 1,71×10⁻². Heun 1,7 kat kötü. NFE 32: Euler *N* = 32: 2,70×10⁻³; Heun *N* = 16: 1,10×10⁻³. Heun 2,5 kat iyi. NFE 128: Euler *N* = 128: 6,80×10⁻⁴; Heun *N* = 64: 6,66×10⁻⁵. Heun 10,2 kat iyi. Kural: ikinci mertebenin üstünlüğü NFE ile büyür; çok küçük bütçede adım büyük olduğu için asimptotik oran geçerli olmaz ve Euler yenebilir. Aynı sonuç ana deneyde de çıkar (NFE 5-9'da Heun kötü).

## Konu 5: Sınıflandırıcılı ve sınıflandırıcısız yönlendirme

### Önce hatırla

Önceki derslerden üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 ([Konu 1](0010-skor-eslestirme-langevin.html)): *ᾱ*ₜ = 0,5 ve ağ çıktısı `ε_θ = 0,4` ise `∇_(x_t) ln p_t (x_t)` kaçtır?

**Soru 2.** Soru 2 ([Konu 3](0012-ddim-deterministik-ornekleme.html)): DDIM (*η* = 0) bir adımı *ε̂* verildiğinde nasıl işler? Hangi iki katsayı gerekir?

**Soru 3.** Soru 3 ([Ders 6.1, Konu 1](0001-uretken-model-degerlendirme-olcutleri.html)): Inception Score'u (IS) tanımla. *p*(*y*|*x*) = (0,9; 0,1) ve *p*(*y*) = (0,5; 0,5) için tek örneğin IS'i kaçtır?

### Neden gerekli

Koşullu bir difüzyon modeli *p*(*x*|*c*)'yi öğrenir. Örnekleyince çoğu örnek sınıfın "tipik" ama zayıf bir örneği olur: şekil bozuk, sınıf belirsiz. GAN'larda ve akış modellerinde bunun ilacı kesmedir (truncation): gürültüyü küçült, çeşitlilik azalsın, tek tek örnek kalitesi artsın. Difüzyonda bu hile çalışmaz. Skoru ölçeklemek ya da örnekleme gürültüsünü azaltmak bulanık, kalitesiz örnek verir (Ho ve Salimans 2022, §3).

İki yöntem bu boşluğu doldurur:

- **Sınıflandırıcı yönlendirmesi.** Gürültülü veride ayrı bir sınıflandırıcı `p_ϕ (c|x_t)` eğit. Her adımda onun gradyanını skora ekle (Dhariwal ve Nichol 2021).
- **Sınıflandırıcısız yönlendirme.** Koşullu ve koşulsuz modeli tek ağda birlikte eğit. Örneklemede iki tahmini doğrusal birleştir (Ho ve Salimans 2022).

İkincisi bugün metin-görüntü modellerinin ortak aracıdır: istem koşulu, "boş istem" koşulsuz terimdir ve `guidance_scale` ölçektir. Bu dersin gerekçesi üç sorudur. Birincisi: formül neden çalışır? İkincisi: ölçek neyi değiştirir ve neye mal olur? Üçüncüsü: iki yöntem aynı şey midir? Üçünü de ölçersin: kayıp tablosu, FID ve IS eğrisi, aynı `x_T`'den çıkan örnek ızgarası.

### Sezgi

- **İki ok.** Koşulsuz tahmin *ε*(*x*) "veriye doğru"; koşullu tahmin *ε*(*x*, *c*) "sınıf *c*'ye doğru" gider. Aradaki fark *ε*(*x*, *c*) − *ε*(*x*), "sınıfı özel kılan" yönü gösterir. Yönlendirme bu farkı *w* kat büyütür (Şekil 1, Şekil 2).
- **Enterpolasyon değil, dışa çıkarma.** γ = 1 + *w* > 1 iken `ε̃ = γε_c + (1 − γ)ε_u` iki tahminin arasında kalmaz; koşullu tahminin ötesine geçer. *γ* = 0 koşulsuz, *γ* = 1 koşullu, γ > 1 yönlendirilmiş modeldir (Şekil 2).
- **Sınıflandırıcı olmadan sınıflandırıcı.** Bayes kuralı *p*(*c*|*x*) ∝ *p*(*x*|*c*)/*p*(*x*) der. İki skorun farkı, bir sınıflandırıcının gradyanıdır. Ağın kendisi bu sınıflandırıcıyı "örtük" taşır.
- **Keskinleşme.** ∇ln *p*(*x*|*c*) + *w*∇ln *p*(*c*|*x*), *p*(*x*|*c*) *p*(*c*|*x*)ʷ dağılımının skorudur. Sınıfı iyi ayıran bölgeler ağırlık kazanır; diğer sınıflara yakın ve belirsiz bölgeler söner. Çeşitlilik azalır, güven artar (Şekil 3).
- **Bedel iki yönlüdür.** Büyük *w*'de örnekler kendinden emin ama birbirine benzer olur. Piksel değerleri veri aralığının dışına taşar (aşırı doygunluk). FID kötüleşir, IS iyileşir. En iyi FID küçük *w*'dedir.
- **Maliyet.** Sınıflandırıcısız yönlendirme adım başına iki ağ çağrısıdır (*c* ile ve ∅ ile). Çağrılar bir batch'te birleştirilir; hesap yarılanmaz, yalnız çağrı sayısı azalır.

![Sınıflandırıcısız yönlendirme: eğitimde etiket olasılıkla null ile değiştirilir; örneklemede aynı ağ iki kez çağrılır ve çıktılar birleştirilir](gorsel/k5-sek-01.png)

*Şekil 1. Sınıflandırıcısız yönlendirmenin akışı. Üstte eğitim: etiket olasılıkla ∅'ye çevrilir, tek ağ hem `ε_θ (x, c)` hem εθ(*x*, ∅) öğrenir. Altta örnekleme: aynı *x*ₜ iki etiketle ağa girer, çıktılar *ε̃* olarak birleşir.*

![Gürültü tahmini ekseninde koşulsuz ve koşullu tahmin ile yönlendirilmiş tahminlerin dizilişi](gorsel/k5-sek-02.png)

*Şekil 2. Elle örneğin (*ᾱ*ₜ = 0,5, *x*ₜ = 1) gürültü tahminleri. *γ* = 0 koşulsuz, *γ* = 1 koşullu tahmindir. γ > 1 ikisinin arasında kalmaz; `ε_u → ε_c` yönünde ilerlemeye devam eder. Her nokta kodun bölüm 1 çıktısıdır.*

![Yönlendirme ağırlığına göre p(x|c) p(c|x)^w yoğunlukları, tek boyutlu iki sınıflı örnek](gorsel/k5-sek-03.png)

*Şekil 3. *p*(*x*|*c* = +) *p*(*c*|*x*)ʷ yoğunluğu, *p*(*x*|*c* = ±) = 𝒩(±1, 1) için (kodun bölüm 1b sayısal integrali ile aynı formül). *w* büyüdükçe tepe sağa kayar, genişlik daralır, sınıf sınırından (*x* = 0) uzaklaşan kütle artar. *w* = 7: ortalama 1,770103, std 0,699208.*

### Matematik: adım adım

**Gösterim.** Önceki derslerin gösterimi korunur: *ᾱ*ₜ (Ders 6.2, Konu 1), `ε_θ` (Ders 6.2, Konu 3), *q*(*x**t*|*x*0) = 𝒩(√(ᾱ*t*) *x*0, (1 − ᾱ*t*)*I*) (DDPM (4)). Gürültü std'sine *σ*ₜ = √(1 − *ᾱ*ₜ) denir. Etiket *c*; "etiket yok" belirteci ∅ (kodda sınıf 10).

![Tablo](gorsel/k5-tab-01.png)

**Dikkat: üç farklı "ölçek".** CFG makalesinde *ε̃* = (1 + *w*)*ε*(*x*, *c*) − *wε*(*x*) (denklem (6)); *w* = 0 yönlendirme yok demektir. Diffusers `guidance_scale` bunun *γ* = 1 + *w*'sidir; `guidance_scale = 1` yönlendirme yok demektir. Müfredattaki *w* ∈ {0, 1, 3, 7} CFG makalesinin *w*'sidir; Diffusers karşılığı {1, 2, 4, 8}. Sınıflandırıcı yönlendirmesinde *s* bir koşullu ağa uygulanırsa *s* = *w*, koşulsuz ağa uygulanırsa *s* = 1 + *w* olur (bölüm 5). Bu derste her yerde CFG'nin *w*'si kullanılır ve her tabloda karşılığı yazılır.

#### 1. Bayes ayrışımı (Dhariwal ve Nichol (12); CFG §3.1)

Bayes kuralı:

![Formül: p(c|x) = \frac{p(x|c)\,p(c)}{p(x)} \quad\Longrightarrow\quad \ln p(x|c) = \ln p(x) + \ln p(c|x) - \ln p(c).](gorsel/k5-form-01.png)

ln *p*(*c*) terimi *x*'e bağlı değildir. *x*'e göre gradyan alınca düşer:

![Formül: \nabla_x \ln p(x|c) = \nabla_x \ln p(x) + \nabla_x \ln p(c|x). \tag{14.1}](gorsel/k5-form-02.png)

Aynı ayrışım her gürültü düzeyinde geçerlidir. *p*ₜ(*x*ₜ) ve *p*ₜ(*x*ₜ|*c*), veri çiftlerinin ileri süreçten geçirilmiş dağılımlarıdır. *p*ₜ(*c*|*x*ₜ) ise gürültülü *x*ₜ verildiğinde etiketin sonsal olasılığıdır; temiz veride değil, *gürültülü* veride tanımlanır. Bu nedenle "hazır bir sınıflandırıcıyı bağlamak" olmaz (CFG §5): sınıflandırıcı *x*ₜ üzerinde eğitilmelidir. Kodun bölüm 3'ü bunu ölçer.

#### 2. Gürültü tahmini ve skor (Dhariwal ve Nichol (11); CFG §2)

İleri süreçte *x*ₜ = √(*ᾱ*ₜ) *x*₀ + *σ*ₜ *ε*. Çekirdeğin log-yoğunluğunun gradyanı:

![Formül: \nabla_{x_t}\ln q(x_t|x_0) = -\frac{x_t - \sqrt{\bar\alpha_t}\,x_0}{\sigma_t^2} = -\frac{\epsilon}{\sigma_t}.](gorsel/k5-form-03.png)

Marjinal skor, çekirdek skorunun koşullu beklentisidir. *p*ₜ(*x*ₜ) = ∫ *p*(*x*₀) *q*(*x*ₜ|*x*₀) *dx*₀ ve ∇*q* = *q*∇ln *q* olduğundan:

![Formül: \nabla\ln p_t(x_t) = \frac{\int p(x_0)\,q(x_t|x_0)\,\nabla\ln q(x_t|x_0)\,dx_0}{p_t(x_t)} = \mathbb E\big[\nabla\ln q(x_t|x_0)\,\big|\,x_t\big] = -\frac{\mathbb E[\epsilon\,|\,x_t]}{\sigma_t}.](gorsel/k5-form-04.png)

Ders 6.2, Konu 3'ün kaybının minimumu ε\*(*x**t*) = 𝔼[ε|*x**t*]'dir. Böylece `ε_θ (x_t) ≈ −σ_t∇ln p_t (x_t)` (Dhariwal ve Nichol (11); CFG §2'de `ε_θ (z_λ) ≈ −σ_λ∇ln p(z_λ)`). Koşullu model için aynı hesap 𝔼[ε|*x**t*, *c*] ile yapılır: `ε_θ (x_t, c) ≈ −σ_t∇ln p_t (x_t|c)`.

Bu çeviriyle (14.1) bir gürültü tahmini eşitliğine dönüşür:

![Formül: \sigma_t\nabla\ln p_t(c|x_t) = -\big(\epsilon^*(x_t,c) - \epsilon^*(x_t)\big). \tag{14.2}](gorsel/k5-form-05.png)

Sol taraf bir sınıflandırıcı gradyanıdır; sağ taraf iki gürültü tahmininin farkıdır. Sınıflandırıcısız yönlendirme tam bu eşitlikten çıkar (bölüm 6).

#### 3. Sınıflandırıcı yönlendirmesi: koşullu ters adım (Dhariwal ve Nichol §4.1, (2)-(10); Ek H)

Ters süreç `p_θ (x_t|x_(t+1))` etiketsizdir. Etiketle koşullamak için `p_θ (x_t|x_(t+1), y)` gerekir. Dhariwal ve Nichol (2) şunu verir:

![Formül: p_{\theta,\phi}(x_t|x_{t+1},y) = Z\,p_\theta(x_t|x_{t+1})\,p_\phi(y|x_t). \tag{DN (2)}](gorsel/k5-form-06.png)

*Neden.* İleri süreç etikete bağlı değildir; *x*ₜ₊₁, *x*ₜ'den üretilir. Bu yüzden *y* ile *x*ₜ₊₁ arasında *x*ₜ verildiğinde bağımsızlık vardır: *q*(*y*|*x*ₜ, *x*ₜ₊₁) = *q*(*y*|*x*ₜ). Bayes:

![Formül: q(x_t|x_{t+1},y) = \frac{q(x_t|x_{t+1})\,q(y|x_t,x_{t+1})}{q(y|x_{t+1})} = \underbrace{\frac{1}{q(y|x_{t+1})}}_{Z\ (x_t\text{'ye bağlı değil)}}\,q(x_t|x_{t+1})\,q(y|x_t).](gorsel/k5-form-07.png)

Tam örnekleme zordur; Σ küçükken Gauss yaklaşımı çalışır. *p*θ(*x**t*|*x**t* + 1) = 𝒩(μ, Σ) olsun ((3)-(4)). Varsayım: `ln p_ϕ (y|x_t)`, Σ⁻¹'e göre düşük eğrilikli; *x*ₜ = *μ* çevresinde birinci mertebe Taylor ((5)-(6)), `g = ∇_(x_t) ln p_ϕ (y|x_t)|_(x_t=μ)`:

![Formül: \ln p_\phi(y|x_t) \approx \ln p_\phi(y|\mu) + (x_t-\mu)^\top g.](gorsel/k5-form-08.png)

İki log-yoğunluğu topla ve kareyi tamamla ((7)-(10)):

![Formül: -\tfrac12(x_t-\mu)^\top\Sigma^{-1}(x_t-\mu) + (x_t-\mu)^\top g = -\tfrac12\,(x_t-\mu-\Sigma g)^\top\Sigma^{-1}(x_t-\mu-\Sigma g) + \tfrac12 g^\top\Sigma g.](gorsel/k5-form-09.png)

Son terim *x*ₜ'den bağımsızdır (*Z*'ye girer). Sonuç: *x**t* ∼ 𝒩(μ + Σ*g*, Σ). Ortalama Σ*g* kadar sınıflandırıcı gradyanı yönünde kayar (Algoritma 1; ölçek *s* ile *μ* + *s*Σ*g*).

**Deterministik (DDIM) biçim.** Yukarıdaki türetme rastgele ters adıma özgüdür; DDIM'e uygulanmaz (§4.2). Skor yolu kullanılır. (11) ve (14.1):

![Formül: \nabla\ln\big(p_\theta(x_t)\,p_\phi(y|x_t)\big) = -\frac{\epsilon_\theta(x_t)}{\sqrt{1-\bar\alpha_t}} + \nabla\ln p_\phi(y|x_t) \quad\text{(DN (12)-(13))}.](gorsel/k5-form-10.png)

Bu skora karşılık gelen gürültü tahmini ((11)'in tersi):

![Formül: \hat\epsilon(x_t) = \epsilon_\theta(x_t) - \sqrt{1-\bar\alpha_t}\;\nabla_{x_t}\ln p_\phi(y|x_t). \tag{DN (14)}](gorsel/k5-form-11.png)

*ε̂* normal DDIM adımına verilir (Algoritma 2). Başka bir şey değişmez.

#### 4. Ölçek *s* ve keskinleşme (Dhariwal ve Nichol §4.3; CFG §3.1)

Gradyanı *s* ile çarpmak, sınıflandırıcıyı üstel olarak yeniden ölçeklemektir:

![Formül: s\,\nabla_x\ln p(y|x) = \nabla_x\ln\frac{p(y|x)^s}{Z}.](gorsel/k5-form-12.png)

*s* > 1 iken *p*(*y*|*x*)ˢ (yeniden normalize edilmiş) sınıflandırıcıdan daha keskindir; "büyük değerler üsle yükselir". Sayı: *p* = (0,8; 0,2) için *s* = 1, 2, 3 normalize *p*ˢ: (0,800000; 0,200000), (0,941176; 0,058824), (0,984615; 0,015385) (kod, bölüm 1e).

Hedef dağılım. Koşullu bir modele *w* ağırlıklı sınıflandırıcı gradyanı eklenirse (CFG §3.1):

![Formül: \tilde\epsilon_\theta(x_t,c) = \epsilon_\theta(x_t,c) - w\,\sigma_t\nabla\ln p_\phi(c|x_t) \approx -\sigma_t\nabla\big[\ln p(x_t|c) + w\ln p_\phi(c|x_t)\big],](gorsel/k5-form-13.png)

yani örnekler yaklaşık olarak

![Formül: \tilde p(x|c) \propto p(x|c)\,p(c|x)^{w} \propto p(x)\,p(c|x)^{1+w} \tag{14.3}](gorsel/k5-form-14.png)

dağılımından gelir (ikinci eşitlik (14.1)'den). İki sonuç çıkar. Birincisi: koşullu ağa *w*, koşulsuz ağa *w* + 1 ağırlığı vermek aynı hedefe gider (CFG §3.1). İkincisi: *w* büyüdükçe kütle, sınıflandırıcının emin olduğu bölgelere ve diğer sınıflardan uzağa kayar.

**Tek boyutlu çözüm.** *p*(*x*|*c* = ±) = 𝒩(±1, 1), *p*(*c*) = 1/2. Bu durumda *p*(*c* = +|*x*) = *σ*(2*x*) (lojistik). (14.3) elle hesaplanır: *p̃*(*x*| +) ∝ 𝒩(*x*; 1, 1) σ(2*x*)*w*. Sayısal integral (kod, bölüm 1b): *w* = 0: ortalama 1,000000, std 1,000000, *P*(*x* < 0) = 0,158643 (kuram Φ(−1) = 0,158655); *w* = 1: 1,289989, 0,862717, 0,059661; *w* = 3: 1,539476, 0,767342, 0,010843; *w* = 7: 1,770103, 0,699208, 0,000493. Ortalama sağa kayar, std küçülür, yanlış tarafa düşen kütle çöker (Şekil 3).

**Dikkat: (14.3) bir hedeftir, garanti değil.** Her *t*'de skorlara *w*∇ln *p*ₜ(*c*|*x*ₜ) eklemek, *p̃*₀ dağılımının difüzyonlu hâlinin skorunu üretmez: ∇ln[*p*ₜ(*x*|*c*) *p*ₜ(*c*|*x*)ʷ] ile ∇ln[difüzyon(*p̃*₀)] farklıdır. Bölüm 1c bunu ölçer: tam skorlarla yönlendirilmiş DDIM, (14.3)'ün öngördüğünden daha çok kayar. Yönlendirme kuramı yönü doğru söyler; büyüklüğü söylemez.

#### 5. Sınıflandırıcısız yönlendirme (CFG §3.2, Algoritma 1-2, denklem (6))

**Örtük sınıflandırıcı.** Bayes kuralından *p*ᵢ(*c*|*x*ₜ) ∝ *p*(*x*ₜ|*c*)/*p*(*x*ₜ) (*p*(*c*) çarpanı *x*'ten bağımsızdır, gradyanı etkilemez). (14.2) ile:

![Formül: \nabla_{x_t}\ln p_i(c|x_t) = -\frac{1}{\sigma_t}\big[\epsilon^*(x_t,c) - \epsilon^*(x_t)\big].](gorsel/k5-form-15.png)

**Formül.** Bu gradyanı sınıflandırıcı yönlendirmesinin koşullu-ağ biçimine koy (bölüm 4):

![Formül: \tilde\epsilon = \epsilon(x_t,c) - w\,\sigma_t\nabla\ln p_i(c|x_t) = \epsilon(x_t,c) + w\,[\epsilon(x_t,c) - \epsilon(x_t)] = (1+w)\,\epsilon(x_t,c) - w\,\epsilon(x_t). \tag{CFG (6)}](gorsel/k5-form-16.png)

Aynı şey *γ* = 1 + *w* ile: `ε̃ = γ ε_c + (1 − γ) ε_u`, yani `ε_u + γ(ε_c − ε_u)`. Üç eşit yazım, kodda 4 farklı *w* için 10⁻⁶ içinde tutar (bölüm 1).

**Eğitim.** Tek ağ hem `ε_θ (x_t, c)` hem εθ(*x**t*, ∅) öğrenir. Algoritma 1: her örnekte *c* ← ∅ olasılık `p_(uncond)` ile; sonra Ders 6.2, Konu 3'ün kaybı. CFG makalesi `p_(uncond) ∈ {0,1; 0,2; 0,5}` dener: 0,5 hep daha kötüdür, 0,1 ve 0,2 benzerdir (§4.2). Sonuç: ağ kapasitesinin küçük bir payı koşulsuz işe yeter. Bu derste `p_(uncond) = 0,1`.

**Neden "yaklaşık".** Ağ sınırsız bir sinir ağıdır; `ε_θ (x, c) − ε_θ (x)` bir skor alanı farkı olmak zorunda değildir ve bir sınıflandırıcının gradyanı olması gerekmez (CFG §3.2). Bayes kuralıyla türetilen sınıflandırıcılar yanlış tanımlı modelde tutarsız olabilir. Makale (14.2)'nin yerini deneyle tutar: sınıflandırıcıyla aynı FID-IS ödünleşimini verir (§4). Kodun bölüm 6a'sı bunu bizim ağda ölçer: örtük sınıflandırıcının gradyanı ile gürültülü sınıflandırıcının gradyanı arasındaki kosinüs.

#### 6. Ödünleşim: *w*, FID, IS (CFG §4.1, Tablo 1; Şekil 6)

CFG makalesi ImageNet 64×64'te (`p_(uncond) = 0,1`): *w* = 0: FID 1,8, IS 53,71; *w* = 0,1: FID 1,55, IS 66,11 (en iyi FID); *w* = 1: FID 12,6, IS 170,1; *w* = 3: FID 24,83, IS 250,4; *w* = 4: FID 26,22, IS 260,2. Yazarlar: en iyi FID küçük *w*'de, en iyi IS *w* ≥ 4'te; arada FID tekdüze artar, IS tekdüze artar (§4.1). Örnek sayısı 50 bin. Bu derste aynı eğilimi MNIST'te 2000 örnekle ölçersin; değerler Inception FID'iyle karşılaştırılamaz.

**Aşırı doygunluk.** Büyük *w*'de örneklerin renkleri doygunlaşır (CFG Şekil 3'ün altyazısı: "strongly guided samples ... display saturated colors"). Nedeni: *ε̃*, `ε_c`'nin ötesine geçer; *x̂*₀ = (*x*ₜ − *σ*ₜ*ε̃*)/√(*ᾱ*ₜ) veri aralığının dışına çıkabilir. Ölçüm: |*x*| > 1,1 piksel oranı ve ortalama taşma 𝔼[max(|*x*|−1, 0)] (kod, bölüm 4).

#### 7. Negatif istem

Koşulsuz terimin yerine başka bir koşul `c_neg` koyarsan:

![Formül: \tilde\epsilon = \epsilon(x_t,c_{\text{neg}}) + \gamma\,[\epsilon(x_t,c) - \epsilon(x_t,c_{\text{neg}})].](gorsel/k5-form-17.png)

Skor düzeyinde: `∇ln p̃ = ∇ln p(x|c_neg) + γ[∇ln p(x|c) − ∇ln p(x|c_neg)]`. Hedef `p̃ ∝ p(x|c)^γ/ p(x|c_neg)^(γ−1)`. Örtük sınıflandırıcı artık "*c* mi, `c_neg` mi?" sorusunu yanıtlar: yönlendirme *c*'ye yaklaştırır ve `c_neg`'den uzaklaştırır. *c*neg = ∅ olunca sıradan CFG gelir. Metin-görüntü boru hatlarında "negatif istem" boş istem gömmesinin yerine geçen gömmedir (Diffusers uygulaması). Bu dersin kaynaklarında yoktur; bu bölümün türetmesi yukarıdaki cebirdir ve MNIST'te sınıf etiketiyle ölçülür (kod, bölüm 6b).

#### 8. Maliyet

*S* adımlı örneklemede CFG (*w* > 0) 2*S* ağ çağrısı yapar (NFE = 2*S*). Sınıflandırıcı yönlendirmesi *S* ağ çağrısı artı *S* sınıflandırıcı ileri ve geri geçişidir; sınıflandırıcı ağdan küçük ve hızlıdır (CFG §5). İki çağrıyı tek geçişte yapmak için girdiler yığılır: [*x*ₜ; *x*ₜ], [*c*; ∅]. Hesap 2*B* görüntü işler, yani süre yaklaşık iki katı kalır; kazanç çağrı yükünün ve küçük batch'te GPU boşluğunun azalmasıdır. Yığma, yalnız örneklerin birbirinden bağımsız işlendiği katmanlarda doğrudur: GroupNorm ve LayerNorm uyar; batch istatistiği kullanan BatchNorm iki yarıyı karıştırır. Bu derste ağ GroupNorm kullanır (Ders 6.2, Konu 4). CFG makalesi, koşullamayı ağa geç enjekte ederek ikinci geçişin ucuzlatılabileceğini "gelecek iş" olarak yazar (§5).

#### 9. Aynı formül, hız alanında

Akış modeli (Ders 6.4'te türetilir) bir hız alanı `v_τ (x)` öğrenir. Bu derste zaman kuralı: *τ* = 0 gürültü, *τ* = 1 veri; yol `x_τ = τx_1 + (1 − τ)ε` (Lipman ve ark. ile aynı; SD3'te *t* = 0 veridir, Ders 6.4'te eşleme yapılır). Hedef hız *x*₁ − *ε*, öğrenilen *v*τ(*x*) = 𝔼[*x*1 − ε | *x*τ = *x*].

**Hız ile skor.** *p*(*x*τ|*x*1) = 𝒩(τ*x*1, (1 − τ)2*I*). Bölüm 2'nin hesabı (log-türev ve koşullu beklenti):

![Formül: s_\tau(x) \equiv \nabla\ln p_\tau(x) = -\,\mathbb E\Big[\frac{x - \tau x_1}{(1-\tau)^2}\,\Big|\,x\Big] \ \Longrightarrow\ \mathbb E[x_1|x] = \frac{x + (1-\tau)^2 s_\tau(x)}{\tau},\qquad \mathbb E[\epsilon|x] = -(1-\tau)\,s_\tau(x).](gorsel/k5-form-18.png)

(*ε* = (*x* − *τx*₁)/(1 − *τ*) kullanıldı.) Hız:

![Formül: v_\tau(x) = \mathbb E[x_1|x] - \mathbb E[\epsilon|x] = \frac{x + (1-\tau)^2 s_\tau}{\tau} + (1-\tau)s_\tau = \frac{x + (1-\tau)\,s_\tau(x)}{\tau}. \tag{14.4}](gorsel/k5-form-19.png)

*v*, *s*'in *afin* bir fonksiyonudur: *v* = *x*/*τ* + *k* *s*, *k* = (1 − *τ*)/*τ*, aynı *x*/*τ* kesiminde. Yönlendirilmiş skor `s̃ = s_u + γ(s_c − s_u)` ve kesimler sadeleşir (*γ* ve 1 − *γ* toplamı 1):

![Formül: \tilde v = \frac{x}{\tau} + k\,\tilde s = v_u + \gamma\,(v_c - v_u) = (1+w)\,v_c - w\,v_u.](gorsel/k5-form-20.png)

Yani formül hıza aynen geçer: koşullu ve koşulsuz hızı *ε* yerine koy. Hız farkı, skor farkının *k* = (1 − *τ*)/*τ* katıdır. Kod (bölüm 1d) bunu kapalı çözümlü Gauss örneğiyle doğrular: iki yol (skordan, hızdan) aynı sayıyı verir.

### Elle örnek

Her sayı kodun bölüm 1'inde yeniden hesaplanır (çıktı bölüm 1, 1b, 1d, 1e). Ara değerler yuvarlanmıştır; son hane farkı yuvarlamadandır.

#### 1. İki sınıflı tek boyutlu veri, *ᾱ*ₜ = 0,5, *x*ₜ = 1

Veri: *p*(*x*|*c* = ±) = 𝒩(±1, 1), *p*(*c*) = 1/2. Bu veride *p**t*(*x*|*c*) = 𝒩(±√(ᾱ*t*), ᾱ*t*·1 + (1 − ᾱ*t*)) = 𝒩(±√(ᾱ*t*), 1): varyans her *t*'de 1'dir. Bu yüzden bütün skorlar kapalı biçimde yazılır. Hedef: sınıf *c* = + için *ε̃*.

![Türetme kartı: 1. İki sınıflı tek boyutlu veri, ᾱₜ = 0,5, xₜ = 1](gorsel/k5-tur-01.png)

*Türetme kartı: İki sınıflı tek boyutlu veri, ᾱₜ = 0,5, xₜ = 1 (adımlar numaralı).*

Yorum: `ε_c` ve *ε*ᵤ ikisi de pozitif, ama ε*c* < ε*u*. Fark −0,195570 (örtük sınıflandırıcının gradyanı ×(−*σ*ₜ)). *w* büyüdükçe *ε̃* işaret değiştirir ve aşağı iner: *γ*'nın her artışı −0,195570'lik bir adım ekler (Şekil 2).

#### 2. Bir DDIM adımı, *ᾱ*ₜ₋₁ = 0,8

Aynı *x*ₜ = 1. √(*ᾱ*ₜ₋₁) = 0,894427, √(1 − *ᾱ*ₜ₋₁) = 0,447214 (Konu 3'ün elle örneğiyle aynı *ᾱ* çifti).

![Türetme kartı: 2. Bir DDIM adımı, ᾱₜ₋₁ = 0,8](gorsel/k5-tur-02.png)

*Türetme kartı: Bir DDIM adımı, ᾱₜ₋₁ = 0,8 (adımlar numaralı).*

Yönlendirme *x̂*₀'ı + sınıfına doğru 1,207107'den 1,793818'e iter; *x*ₜ₋₁ da 1,172290'dan 1,434675'e kayar. Örnekleyici aynı, tek fark *ε̃*'dır.

#### 3. Keskinleşme, ayrık sınıflar

Bir sınıflandırıcı *p* = (0,8; 0,2) verir. *p*ˢ yeniden normalize edilir: *s* = 1: (0,8; 0,2); *s* = 2: 0,64/0,68 = 0,941176 ve 0,058824; *s* = 3: 0,512/0,520 = 0,984615 ve 0,015385. Sınıflandırıcı zaten emin olduğu için ilk büyütmeler kütleyi hızla tek sınıfa toplar. Yönlendirmede aynı mekanizma, sınıflandırıcının emin olduğu örnekleri öne çıkarır ve belirsiz örnekleri söndürür.

#### 4. Hız alanı, *τ* = 0,6, *x* = 0,5, *w* = 3

Aynı veri (𝒩(±1, 1)), yol `x_τ = τx_1 + (1 − τ)ε`. `x_τ|c` varyansı *V* = *τ*² + (1 − *τ*)² = 0,36 + 0,16 = 0,52.

![Türetme kartı: 4. Hız alanı, τ = 0,6, x = 0,5, w = 3](gorsel/k5-tur-03.png)

*Türetme kartı: Hız alanı, τ = 0,6, x = 0,5, w = 3 (adımlar numaralı).*

İki yol aynı sayıyı verir. Hız yönlendirmesi, skor yönlendirmesinin aynısıdır; farkı yalnız *k* katsayısı taşır.

### Kod

Dosya: `asama-6/kod/0014_yonlendirme.py`. Ders 6.2, Konu 4'teki U-Net, takvim, EMA, FID ve sınıflandırıcı `0009_ddpm_unet.py`'den içe aktarılır (`d9.UNet`, `d9.takvim`, `d9.fid_hesapla`, `d9.Siniflandirici`); Ders 6.1, Konu 1'in MNIST sınıflandırıcısı ve eğitim kümesi öznitelik istatistiği `0001_mnist_siniflandirici.pt`'den gelir. Hiçbir şey yeniden yazılmadı: U-Net'te Ders 6.2, Konu 4'ten beri duran `sinif_sayisi` seçeneği etiket gömmesini zaman gömmesine ekler; etiket 10 "etiket yok" (∅) demektir.

**Düzen.** Bölüm 1: tek boyutlu tam skorlarla kuram denetimi (CPU, float64; bayes ayrışımı, örtük sınıflandırıcı, *w* üç yazım, keskinleşme, tam yönlendirilmiş DDIM, hız alanı). Bölüm 2: Ders 6.2, Konu 4'ün EMA ağırlığından etiket koşullu ince ayar. Bölüm 3: gürültülü sınıflandırıcı. Bölüm 4: *w* taraması. Bölüm 5: sınıflandırıcı yönlendirmesi. Bölüm 6: örtük sınıflandırıcı, negatif etiket, maliyet. Bölüm 7: şekiller.

**Seçimler.**

- **İnce ayar, sıfırdan eğitim değil.** Ders 6.2, Konu 4 ağı (3,83 M parametre) 10 bin adımda koşulsuz eğitilmişti. Etiket gömmesi sıfır başlatılır; başlangıçta koşullu ağ Ders 6.2, Konu 4 ağıyla birebir aynıdır (en büyük fark 0). Gömme için öğrenme oranı 2×10⁻³, geri kalan ağ için 2×10⁻⁴; 4000 adım, *B* = 128, `p_(uncond) = 0,1`, EMA 0,998. Süre 175,5 s. Bu bir sınırlama: etiket koşullamayı sıfırdan 10 bin adım eğitmek yerine 4000 adımlık ince ayarla kurdum (10 dk sınırı).
- **Örnekleyici.** DDIM, *η* = 0, *S* = 50 (Konu 3). Yönlendirme yalnız *ε*'yu değiştirir. Tüm yöntemler aynı `x_T` (tohum 7) ve her sınıftan 200 etiketle çalışır; farklar yalnız yönlendirmedendir.
- **Ölçüler.** FID: Ders 6.1, Konu 1'in öznitelikleri; referans eğitim kümesi (60 bin). N = 2000 örnekle FID yukarı yanlıdır: gerçek test görüntülerinin üç rastgele 2000'lik alt kümesi 2,877, 3,114, 3,591 verir. Doğruluk: Ders 6.1, Konu 1 sınıflandırıcısı etiketle uyuşuyor mu. IS: aynı sınıflandırıcıyla (exp 𝔼 KL); gerçek veride 9,603, tavan 10. Çeşitlilik: sınıf içi 128 boyutlu öznitelik kovaryansının izi, sınıflar üzerinden ortalama (gerçek veri 290,463). Doygunluk: |*x*| > 1,1 piksel oranı ve ortalama taşma 𝔼max(|*x*|−1, 0), *x* kırpılmadan. Bu değerler Inception FID/IS ile karşılaştırılamaz.
- **Birleşik geçiş.** CFG'de [*x*; *x*], [*t*; *t*], [*c*; ∅] tek çağrıda yığılır, çıktı `chunk(2)` ile bölünür. U-Net GroupNorm kullandığı için yarılar birbirini etkilemez.
- **Sınıflandırıcı gradyanı.** Gürültülü sınıflandırıcı (Ders 6.1, Konu 1'in gövdesi, zaman gömmesi kanal sapması) 2500 adım, *B* = 256, *t* rastgele; her örnekleme adımında `∇_x ln p_ϕ (c|x_t, t)` otomatik türevle alınır.

Çalıştırma: `python araclar/gpu_calistir.py asama-5/.venv-gpu/Scripts/python.exe asama-6/kod/0014_yonlendirme.py` (toplam 423,5 s; tepe bellek tek çağrıda 2,24 GB, birleşik çağrıda 4,12 GB).

#### Tam betik

```
"""Ders 0014 — Sınıflandırıcılı ve sınıflandırıcısız yönlendirme.

Bölümler:
  1. Tek boyutlu tam skorlar (CPU, float64): Bayes ayrışımı, örtük sınıflandırıcı, CFG birleşimi,
     p(x|c) p(c|x)^w keskinleşmesi, tam yönlendirilmiş DDIM, hız alanında aynı formül.
  2. Etiket koşullu DDPM: Ders 0009 ağırlıklarından başlayıp etiket düşürme (p_uncond = 0,1) ile ince ayar.
  3. Gürültülü sınıflandırıcı p_phi(c | x_t, t) (sınıflandırıcı yönlendirmesi için).
  4. w taraması (sınıflandırıcısız yönlendirme): FID, doğruluk, IS, çeşitlilik, doygunluk.
  5. Sınıflandırıcı yönlendirmesi ile karşılaştırma.
  6. Örtük sınıflandırıcı denetimi, negatif istem, maliyet (iki geçiş ve tek birleşik geçiş).
  7. Şekiller.

Çalıştırma (GPU kuralı, asama-6/kaynaklar/ortak.md):
  python araclar/gpu_calistir.py asama-5/.venv-gpu/Scripts/python.exe asama-6/kod/0014_yonlendirme.py
"""
import copy
import importlib.util
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
VERI = KOK.parent / "veri"
T0 = time.time()

spec = importlib.util.spec_from_file_location("d9", KOK / "0009_ddpm_unet.py")
d9 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(d9)                                  # Ders 0009: takvim, UNet, FID, sınıflandırıcı


def baslik(s):
    print("\n" + "=" * 70 + f"\n{s}\n" + "=" * 70)


# ============================================================ 1. tek boyutlu tam skorlar
baslik("1. Tek boyutlu tam skorlar: iki sınıf, p(x|c) = N(c M, 1), M = 1, p(c) = 1/2")
M = 1.0
f64 = torch.float64
beta, alfa, abar = d9.takvim()                               # float64, indis 0 <-> t = 1


def skor_c(x, a, c):
    """p_t(x|c) = N(c sqrt(a) M, 1): veri varyansı 1 olduğundan a + (1 - a) = 1."""
    return -(x - c * math.sqrt(a) * M)


def skor_k(x, a):
    """Karışımın skoru: -x + m tanh(m x), m = sqrt(a) M."""
    m = math.sqrt(a) * M
    return -x + m * torch.tanh(m * x)


def eps_c(x, a, c):
    return -math.sqrt(1 - a) * skor_c(x, a, c)


def eps_k(x, a):
    return -math.sqrt(1 - a) * skor_k(x, a)


a, x1 = 0.5, torch.tensor(1.0, dtype=f64)
m = math.sqrt(a) * M
print(f"abar = {a}, sqrt(abar) = {math.sqrt(a):.6f}, sqrt(1 - abar) = {math.sqrt(1 - a):.6f}, m = sqrt(abar) M = {m:.6f}, x_t = {x1.item()}")
sc, sk_ = skor_c(x1, a, +1).item(), skor_k(x1, a).item()
print(f"skor p(x|c=+): {sc:.6f}; skor p(x): {sk_:.6f}")
post = 1 / (1 + math.exp(-2 * m * x1.item()))
print(f"p(c=+|x) = sigmoid(2 m x) = {post:.6f}; p(c=-|x) = {1 - post:.6f}")
sinif_grad_kapali = 2 * m * (1 - post)
print(f"grad ln p(c=+|x) kapalı biçim 2 m (1 - p) = {sinif_grad_kapali:.6f}; skor farkı {sc - sk_:.6f}")
xg = x1.clone().requires_grad_(True)
lnp_c = -0.5 * (xg - m) ** 2 - 0.5 * math.log(2 * math.pi)
lnp_m = torch.logsumexp(torch.stack([-0.5 * (xg - m) ** 2, -0.5 * (xg + m) ** 2]), 0) - math.log(2) - 0.5 * math.log(2 * math.pi)
ln_post = lnp_c + math.log(0.5) - lnp_m                      # Bayes: ln p(c|x) = ln p(x|c) + ln p(c) - ln p(x)
g_post = torch.autograd.grad(ln_post, xg)[0].item()
print(f"otomatik türev: grad ln p(c=+|x) = {g_post:.6f}; Bayes ayrışımı farkı |{g_post:.6f} - {sc - sk_:.6f}| = {abs(g_post - (sc - sk_)):.2e}")
ec, ek = eps_c(x1, a, +1).item(), eps_k(x1, a).item()
print(f"eps(x,c=+) = -sqrt(1-abar) skor = {ec:.6f}; eps(x) = {ek:.6f}")
ort = -(ec - ek) / math.sqrt(1 - a)
print(f"örtük sınıflandırıcı gradyanı -(eps_c - eps_u)/sqrt(1-abar) = {ort:.6f} (kapalı biçim {sinif_grad_kapali:.6f})")
for w in (0, 1, 3, 7):
    cfg = (1 + w) * ec - w * ek
    cg = -math.sqrt(1 - a) * (sk_ + (1 + w) * (sc - sk_))
    gam = ec + w * (ec - ek)
    print(f"w = {w}: (1+w) eps_c - w eps_u = {cfg:.6f}; -sqrt(1-abar)[skor + (1+w) grad ln p(c|x)] = {cg:.6f}; "
          f"eps_c + w (eps_c - eps_u) = {gam:.6f}; gamma = {1 + w}")

baslik("1b. Keskinleşme: p(x|c) p(c|x)^w, temiz veri (abar = 1), c = +")
xs = torch.linspace(-9, 11, 200001, dtype=f64)
dx = (xs[1] - xs[0]).item()
pxc = torch.exp(-0.5 * (xs - M) ** 2) / math.sqrt(2 * math.pi)
ppost = torch.sigmoid(2 * M * xs)
tilt = {}
for w in (0, 1, 3, 7):
    q = pxc * ppost ** w
    Z = q.sum().item() * dx
    q = q / Z
    mu = (xs * q).sum().item() * dx
    sd = math.sqrt(((xs - mu) ** 2 * q).sum().item() * dx)
    neg = q[xs < 0].sum().item() * dx
    tilt[w] = (mu, sd, neg)
    print(f"w = {w}: Z = {Z:.6f}, ortalama {mu:.6f}, std {sd:.6f}, P(x < 0) = {neg:.6f}")
print(f"w = 0 denetimi: Phi(-1) = {0.5 * math.erfc(1 / math.sqrt(2)):.6f}")

baslik("1c. Tam yönlendirilmiş DDIM (eta = 0, S = 1000), 100000 parçacık, c = +")
S1 = 1000
ts = list(range(1000, 0, -1000 // S1))
g1 = torch.Generator().manual_seed(0)
xT = torch.randn(100000, dtype=f64, generator=g1) + math.sqrt(abar[-1].item()) * M      # p_T(x|c=+) = N(sqrt(abar_T) M, 1)
dagilim = {}
for w in (0, 1, 3, 7):
    x = xT.clone()
    for i, t in enumerate(ts):
        tp = ts[i + 1] if i + 1 < len(ts) else 0
        at = abar[t - 1].item()
        ap = abar[tp - 1].item() if tp > 0 else 1.0
        e_c, e_u = eps_c(x, at, +1), eps_k(x, at)
        e = e_c + w * (e_c - e_u)                                       # (1+w) eps_c - w eps_u
        x0 = (x - math.sqrt(1 - at) * e) / math.sqrt(at)
        x = math.sqrt(ap) * x0 + math.sqrt(1 - ap) * e
    dagilim[w] = x.clone()
    mu, sd, neg = x.mean().item(), x.std().item(), (x < 0).double().mean().item()
    print(f"w = {w}: ortalama {mu:.4f}, std {sd:.4f}, P(x < 0) = {neg:.4f} | p(x|c) p(c|x)^w kuramı: "
          f"{tilt[w][0]:.4f}, {tilt[w][1]:.4f}, {tilt[w][2]:.4f}")

baslik("1d. Hız alanında aynı formül (tau = 0 gürültü, tau = 1 veri; x_tau = tau x1 + (1 - tau) eps)")
tau, xx, w = 0.6, 0.5, 3
V = tau ** 2 + (1 - tau) ** 2                                           # x_tau | c varyansı (veri std'si 1)


def hiz_c(c):
    mu = c * M
    e_x1 = mu + tau * (xx - tau * mu) / V                              # E[x1 | x_tau, c]
    e_ep = (1 - tau) * (xx - tau * mu) / V                             # E[eps | x_tau, c]
    return e_x1 - e_ep, -(xx - tau * mu) / V                           # hız ve skor


vc, sc_ = hiz_c(+1)
vm, sm_ = hiz_c(-1)
lw = np.array([-0.5 * (xx - tau * M) ** 2 / V, -0.5 * (xx + tau * M) ** 2 / V])
pw = np.exp(lw) / np.exp(lw).sum()                                     # p(c | x_tau)
vu, su = pw[0] * vc + pw[1] * vm, pw[0] * sc_ + pw[1] * sm_
print(f"tau = {tau}, x = {xx}, V = {V:.4f}, p(c=+|x_tau) = {pw[0]:.6f}")
print(f"hız v_c = {vc:.6f}, v_u = {vu:.6f}; skor s_c = {sc_:.6f}, s_u = {su:.6f}")
print(f"formül v = (x + (1 - tau) s)/tau: koşullu {(xx + (1 - tau) * sc_) / tau:.6f}, karışım {(xx + (1 - tau) * su) / tau:.6f}")
s_yon = su + (1 + w) * (sc_ - su)
print(f"w = {w}: skordan: (x + (1 - tau) s~)/tau = {(xx + (1 - tau) * s_yon) / tau:.6f}; hızdan: v_u + (1+w)(v_c - v_u) = {vu + (1 + w) * (vc - vu):.6f}")
print(f"katsayı (1 - tau)/tau = {(1 - tau) / tau:.6f}: skor farkı {sc_ - su:.6f} -> hız farkı {vc - vu:.6f} (çarpım {(1 - tau) / tau * (sc_ - su):.6f})")
baslik("1e. Elle örneğin devamı: yönlendirilmiş DDIM adımı; ön bilgi, alıştırma ve sınav sayıları")
ap_ = 0.8
for w in (0, 3):
    e = ec + w * (ec - ek)
    x0h = (x1.item() - math.sqrt(1 - a) * e) / math.sqrt(a)
    xn = math.sqrt(ap_) * x0h + math.sqrt(1 - ap_) * e
    print(f"w = {w}: eps~ = {e:.6f}, x0 kestirimi = {x0h:.6f}, x_(t-1) = {xn:.6f} (abar_t = {a}, abar_(t-1) = {ap_}, x_t = 1)")
print(f"ön bilgi 1: skor = -eps/sqrt(1-abar) = {-0.4 / math.sqrt(0.5):.6f} (eps = 0,4, abar = 0,5)")
pk = np.array([0.9, 0.1])
pb_ = np.array([0.5, 0.5])
print(f"ön bilgi 3: KL(p(y|x)||p(y)) = {(pk * np.log(pk / pb_)).sum():.6f}, exp = {math.exp((pk * np.log(pk / pb_)).sum()):.6f}")
xa, aa, wa = 0.5, 0.5, 2
ma = math.sqrt(aa) * M
pa = 1 / (1 + math.exp(-2 * ma * xa))
sca = -(xa - ma)
ska = -xa + ma * math.tanh(ma * xa)
eca, eka = -math.sqrt(1 - aa) * sca, -math.sqrt(1 - aa) * ska
print(f"alıştırma 1: x = {xa}, abar = {aa}, w = {wa}: m = {ma:.6f}, p(c=+|x) = {pa:.6f}, grad ln p(c|x) = {2 * ma * (1 - pa):.6f} "
      f"(skor farkı {sca - ska:.6f}); eps_c = {eca:.6f}, eps_u = {eka:.6f}, eps~ = {(1 + wa) * eca - wa * eka:.6f}")
pq = np.array([0.6, 0.3, 0.1])
for ss in (1, 2):
    qq = pq ** ss / (pq ** ss).sum()
    print(f"alıştırma 2: s = {ss}: p^s normalize = {np.round(qq, 6)}, entropi = {-(qq * np.log(qq)).sum():.6f}")
print(f"alıştırma 3: eps_c = 0.5, eps_neg = 0.2, gamma = 4: eps~ = {0.2 + 4 * (0.5 - 0.2):.6f}; eps_u = 0.1 ile CFG: {0.5 + 3 * (0.5 - 0.1):.6f}")
for ss in (1, 2, 3):
    qq = np.array([0.8, 0.2]) ** ss / (np.array([0.8, 0.2]) ** ss).sum()
    print(f"keskinleşme örneği: p = (0.8, 0.2), s = {ss}: p^s normalize = {np.round(qq, 6)}")
print(f"sınav 1: eps_c = 0.30, eps_u = 0.10, w = 2: {3 * 0.30 - 2 * 0.10:.6f}; yer değiştirmiş {3 * 0.10 - 2 * 0.30:.6f}")
print(f"sınav 2: guidance_scale = 7.5 -> w = {7.5 - 1}")
print(f"sınav 3: p = (0.5, 0.3, 0.2), s = 2: p^s normalize = {np.round(np.array([0.5, 0.3, 0.2]) ** 2 / (np.array([0.5, 0.3, 0.2]) ** 2).sum(), 6)}")
print(f"sınav 4: sigma = 0.6, eps_c = 0.50, eps_u = 0.20: grad ln p_i = {-(0.50 - 0.20) / 0.6:.6f}")
print(f"sınav 5: tau = 0.8, skor farkı 0.6: hız farkı = (1 - tau)/tau x fark = {(1 - 0.8) / 0.8 * 0.6:.6f}")
print(f"[süre {time.time() - T0:.1f} s]")

# ============================================================ 2. etiket koşullu DDPM
baslik("2. Etiket koşullu DDPM: Ders 0009 ağırlıklarından ince ayar, p_uncond = 0,1")
import torchvision

CIHAZ = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True
print(f"torch {torch.__version__}, cihaz {CIHAZ}, {torch.cuda.get_device_name(0) if CIHAZ == 'cuda' else ''}")
torch.manual_seed(0)
NULL = 10                                                              # koşulsuz etiket
tv = torchvision.datasets.MNIST(root=str(VERI), train=True, download=True)
tt_ = torchvision.datasets.MNIST(root=str(VERI), train=False, download=True)
X = (tv.data.float() / 255 * 2 - 1).unsqueeze(1).to(CIHAZ)
Y = tv.targets.to(CIHAZ)
Xte = (tt_.data.float() / 255 * 2 - 1).unsqueeze(1).to(CIHAZ)
Yte = tt_.targets.to(CIHAZ)
abar_f = abar.float().to(CIHAZ)
abar_l = abar.tolist()

taban_model, kayit = d9.ddpm_yukle(CIHAZ)                              # EMA ağırlıkları, koşulsuz
ayar = dict(kayit["ayar"])
model = d9.UNet(**ayar, sinif_sayisi=10).to(CIHAZ)
eksik, fazla = model.load_state_dict(kayit["durum"], strict=False)
nn.init.zeros_(model.etiket.weight)                                    # başlangıçta etiketin etkisi yok
print(f"yüklenmeyen anahtarlar: {list(eksik)}; fazla anahtar: {list(fazla)}")
with torch.no_grad():
    xd = torch.randn(8, 1, 28, 28, device=CIHAZ)
    td = torch.randint(1, 1001, (8,), device=CIHAZ)
    fark = (model(xd, td, torch.full((8,), 3, device=CIHAZ)) - taban_model(xd, td)).abs().max().item()
print(f"başlangıçta koşullu ağ = Ders 0009 ağı: en büyük |fark| = {fark:.2e}")
print(f"parametre sayısı {sum(p.numel() for p in model.parameters()):,} (Ders 0009: {sum(p.numel() for p in taban_model.parameters()):,}; fark = etiket gömmesi 11 x 256 = {11 * 256})")

ADIM, B, P_UNCOND = 4000, 128, 0.1
ema = copy.deepcopy(model).requires_grad_(False)
diger = [p for n_, p in model.named_parameters() if not n_.startswith("etiket")]
opt = torch.optim.Adam([dict(params=diger, lr=2e-4), dict(params=[model.etiket.weight], lr=2e-3)])   # yeni gömme 10 kat büyük adım
g = torch.Generator(device=CIHAZ).manual_seed(0)
kayip_c, kayip_u = [], []
tt0 = time.time()
for adim in range(1, ADIM + 1):                                        # CFG Algoritma 1
    model.train()
    j = torch.randint(0, len(X), (B,), device=CIHAZ, generator=g)
    x0, y = X[j], Y[j]
    dus = torch.rand(B, device=CIHAZ, generator=g) < P_UNCOND          # satır 3: c <- null, olasılık p_uncond
    y = torch.where(dus, torch.full_like(y, NULL), y)
    t = torch.randint(1, 1001, (B,), device=CIHAZ, generator=g)
    eps = torch.randn(x0.shape, device=CIHAZ, generator=g)
    a = abar_f[t - 1][:, None, None, None]
    xt = a.sqrt() * x0 + (1 - a).sqrt() * eps
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(CIHAZ == "cuda")):
        tah = model(xt, t, y)
    kayip_b = ((tah.float() - eps) ** 2).mean((1, 2, 3))
    kayip = kayip_b.mean()
    opt.zero_grad(set_to_none=True)
    kayip.backward()
    opt.step()
    d9.ema_guncelle(ema, model, 0.998)
    kayip_c.append(kayip_b.detach()[~dus].mean())
    kayip_u.append(kayip_b.detach()[dus].mean() if dus.any() else torch.tensor(float("nan"), device=CIHAZ))
    if adim % 1000 == 0 and adim <= ADIM:
        kc = torch.stack(kayip_c[-500:]).mean().item()
        ku = torch.nanmean(torch.stack(kayip_u[-500:])).item()
        print(f"adım {adim:5d}: koşullu kayıp {kc:.4f}, koşulsuz kayıp {ku:.4f} (son 500 adım), düşürülen etiket oranı {dus.float().mean().item():.3f} (bu batch)")
torch.cuda.synchronize()
egitim_sure = time.time() - tt0
print(f"ince ayar süresi {egitim_sure:.1f} s ({1000 * egitim_sure / ADIM:.1f} ms/adım), adım {ADIM}, B = {B}")
model = ema.eval()
torch.save({"durum": model.state_dict(), "ayar": dict(ayar, sinif_sayisi=10), "adim": ADIM, "p_uncond": P_UNCOND},
           CIKTI / "0014_kosullu.pt")

sk = torch.load(d9.SINIFLANDIRICI, map_location=CIHAZ, weights_only=False)
sinif = d9.Siniflandirici().to(CIHAZ)
sinif.load_state_dict(sk["durum"])
sinif.eval()
mu_ref, S_ref = sk["mu_egitim"], sk["sigma_egitim"]


@torch.no_grad()
def t_kaybi(m, tler, y_tur, n=2000):
    """Sabit test görüntüleri ve gürültüyle t'ye göre MSE. y_tur: 'gercek', 'null' ya da None (etiketsiz ağ)."""
    gt = torch.Generator(device=CIHAZ).manual_seed(123)
    sonuc = []
    for t in tler:
        e = torch.randn(Xte[:n].shape, device=CIHAZ, generator=gt)
        at = abar_f[t - 1]
        xt, tv_ = at.sqrt() * Xte[:n] + (1 - at).sqrt() * e, torch.full((n,), t, device=CIHAZ)
        y = Yte[:n] if y_tur == "gercek" else torch.full((n,), NULL, device=CIHAZ)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(CIHAZ == "cuda")):
            tah = (m(xt, tv_) if y_tur is None else m(xt, tv_, y)).float()
        sonuc.append(F.mse_loss(tah, e).item())
    return sonuc


TL = [10, 100, 300, 500, 800]
print("t:                         ", "  ".join(f"{t:7d}" for t in TL))
print("koşullu ağ, gerçek etiket: ", "  ".join(f"{v:7.4f}" for v in t_kaybi(model, TL, "gercek")))
print("koşullu ağ, null etiket:   ", "  ".join(f"{v:7.4f}" for v in t_kaybi(model, TL, "null")))
print("Ders 0009 ağı (koşulsuz):  ", "  ".join(f"{v:7.4f}" for v in t_kaybi(taban_model, TL, None)))
print(f"[süre {time.time() - T0:.1f} s]")

# ============================================================ 3. gürültülü sınıflandırıcı
baslik("3. Gürültülü sınıflandırıcı p_phi(c | x_t, t)")


class GurultuluSnf(nn.Module):
    """Ders 0001'deki sınıflandırıcıyla aynı gövde; zaman gömmesi her evrişimden sonra kanal sapması olarak eklenir."""
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(1, 32, 3, padding=1)
        self.c2 = nn.Conv2d(32, 64, 3, padding=1)
        self.t1 = nn.Linear(64, 32)
        self.t2 = nn.Linear(64, 64)
        self.f1 = nn.Linear(64 * 7 * 7, 128)
        self.f2 = nn.Linear(128, 10)

    def forward(self, x, t):
        e = d9.zaman_gommesi(t, 64)
        h = F.max_pool2d(F.silu(self.c1(x) + self.t1(e)[:, :, None, None]), 2)
        h = F.max_pool2d(F.silu(self.c2(h) + self.t2(e)[:, :, None, None]), 2)
        return self.f2(F.silu(self.f1(h.flatten(1))))


snf = GurultuluSnf().to(CIHAZ)
opt_s = torch.optim.Adam(snf.parameters(), lr=1e-3)
gs = torch.Generator(device=CIHAZ).manual_seed(1)
ts0 = time.time()
for adim in range(1, 2501):
    j = torch.randint(0, len(X), (256,), device=CIHAZ, generator=gs)
    t = torch.randint(1, 1001, (256,), device=CIHAZ, generator=gs)
    e = torch.randn(X[j].shape, device=CIHAZ, generator=gs)
    at = abar_f[t - 1][:, None, None, None]
    kayip = F.cross_entropy(snf(at.sqrt() * X[j] + (1 - at).sqrt() * e, t), Y[j])
    opt_s.zero_grad(set_to_none=True)
    kayip.backward()
    opt_s.step()
snf.eval()
for p in snf.parameters():
    p.requires_grad_(False)
print(f"eğitim süresi {time.time() - ts0:.1f} s, 2500 adım, B = 256, son kayıp {kayip.item():.4f}")
with torch.no_grad():
    gt = torch.Generator(device=CIHAZ).manual_seed(5)
    for t in (10, 100, 300, 500, 800):
        e = torch.randn(Xte.shape, device=CIHAZ, generator=gt)
        at = abar_f[t - 1]
        dog = (snf(at.sqrt() * Xte + (1 - at).sqrt() * e, torch.full((len(Xte),), t, device=CIHAZ)).argmax(1) == Yte).float().mean().item()
        temiz = (sinif((at.sqrt() * Xte + (1 - at).sqrt() * e + 1) / 2).argmax(1) == Yte).float().mean().item()
        print(f"t = {t:4d}: abar = {at.item():.4f}, gürültülü sınıflandırıcı test doğruluğu {dog:.4f}; "
              f"temiz veride eğitilmiş (Ders 0001) aynı x_t'de {temiz:.4f}")
print(f"[süre {time.time() - T0:.1f} s]")


# ============================================================ örnekleyici ve ölçüler
@torch.no_grad()
def eps_model(x, t, y):
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(CIHAZ == "cuda")):
        return model(x, t, y).float()


def sinif_gradyani(x, t, y):
    """grad_x ln p_phi(y | x_t, t)."""
    with torch.enable_grad():
        x = x.detach().requires_grad_(True)
        lp = F.log_softmax(snf(x, t), 1).gather(1, y[:, None]).sum()
        return torch.autograd.grad(lp, x)[0]


def ornekle(y, xT, S=50, w=0.0, y_neg=None, cg_s=None, cg_taban="kosullu"):
    """DDIM (eta = 0, Ders 0012) ile yönlendirmeli örnekleme.
    w: sınıflandırıcısız yönlendirme, eps = eps_c + w (eps_c - eps_neg); y_neg None ise null etiket.
    cg_s verilirse sınıflandırıcı yönlendirmesi: eps = eps_taban - s sqrt(1 - abar) grad ln p_phi(y|x_t)."""
    n = len(y)
    x = xT.clone()
    ts = list(range(1000, 0, -1000 // S))
    yn = torch.full((n,), NULL, device=CIHAZ) if y_neg is None else y_neg
    for i, t in enumerate(ts):
        tp = ts[i + 1] if i + 1 < len(ts) else 0
        at, ap = abar_l[t - 1], (abar_l[tp - 1] if tp > 0 else 1.0)
        tt = torch.full((n,), t, device=CIHAZ)
        if cg_s is not None:
            yb = y if cg_taban == "kosullu" else torch.full((n,), NULL, device=CIHAZ)
            e = eps_model(x, tt, yb) - cg_s * math.sqrt(1 - at) * sinif_gradyani(x, tt, y)
        elif w == 0:
            e = eps_model(x, tt, y)
        else:
            ec, eu = eps_model(torch.cat([x, x]), torch.cat([tt, tt]), torch.cat([y, yn])).chunk(2)   # tek birleşik geçiş
            e = ec + w * (ec - eu)                                                                  # (1+w) eps_c - w eps_u
        x0 = (x - math.sqrt(1 - at) * e) / math.sqrt(at)
        x = math.sqrt(ap) * x0 + math.sqrt(1 - ap) * e
    return x


@torch.no_grad()
def olcut(x, y):
    """FID (Ders 0001 öznitelikleri), doğruluk, IS, ortalama sınıf içi öznitelik izi, doygunluk."""
    x01 = ((x.clamp(-1, 1) + 1) / 2).float()
    oz = torch.cat([sinif.oznitelik(x01[i:i + 1000]).double().cpu() for i in range(0, len(x01), 1000)]).numpy()
    pr = torch.cat([F.softmax(sinif(x01[i:i + 1000]), 1).double().cpu() for i in range(0, len(x01), 1000)])
    fid = d9.fid_hesapla(oz.mean(0), np.cov(oz, rowvar=False), mu_ref, S_ref)
    yc = y.cpu()
    dogru = (pr.argmax(1) == yc).double().mean().item()
    pb = pr.mean(0)
    isk = math.exp((pr * (pr.clamp_min(1e-12).log() - pb.log())).sum(1).mean().item())
    cesit = float(np.mean([np.trace(np.cov(oz[(yc == c).numpy()], rowvar=False)) for c in range(10)]))
    return dict(fid=fid, dogru=dogru, IS=isk, cesit=cesit, disari=(x.abs() > 1.1).float().mean().item(), tasma=F.relu(x.abs() - 1).mean().item(),
                piksel_std=x.std().item(), guven=pr.max(1).values.mean().item())


N = 2000
yN = torch.arange(N, device=CIHAZ) % 10                                # her sınıftan 200
gx = torch.Generator(device=CIHAZ).manual_seed(7)
xT_N = torch.randn(N, 1, 28, 28, device=CIHAZ, generator=gx)

baslik("4. Sınıflandırıcısız yönlendirme: w taraması (DDIM, S = 50, N = 2000, aynı x_T)")
gercek = []
for tohum in range(3):
    sec = torch.randperm(len(Xte), generator=torch.Generator().manual_seed(tohum))[:N].to(CIHAZ)
    gercek.append(olcut(Xte[sec], Yte[sec]))
print("gerçek test görüntüleri (N = 2000, 3 rastgele alt küme): FID " + ", ".join(f"{r['fid']:.3f}" for r in gercek)
      + f"; IS ort. {np.mean([r['IS'] for r in gercek]):.3f}; doğruluk ort. {np.mean([r['dogru'] for r in gercek]):.4f}; "
      f"çeşitlilik ort. {np.mean([r['cesit'] for r in gercek]):.3f}; |x|>1,1 oranı {np.mean([r['disari'] for r in gercek]):.4f}")
BASLIK = f"{'yöntem':<24}{'FID':>8}{'doğruluk':>10}{'IS':>8}{'çeşitlilik':>12}{'|x|>1,1':>9}{'taşma':>8}{'güven':>8}{'süre s':>8}"
print(BASLIK)
SONUC = {}


def calistir(ad, **kw):
    torch.cuda.synchronize()
    t1 = time.time()
    x = ornekle(yN, xT_N, **kw)
    torch.cuda.synchronize()
    r = olcut(x, yN)
    r["sure"] = time.time() - t1
    SONUC[ad] = r
    print(f"{ad:<24}{r['fid']:8.2f}{r['dogru']:10.4f}{r['IS']:8.3f}{r['cesit']:12.3f}{r['disari']:9.4f}{r['tasma']:8.4f}{r['guven']:8.4f}{r['sure']:8.1f}")
    return x


WLER = [0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0]
for w in WLER:
    calistir(f"CFG w = {w:g}", w=w)
x_ku = ornekle(torch.full((N,), NULL, device=CIHAZ), xT_N, w=0.0)                                # eps(x, null): w = -1
r_ku = olcut(x_ku, yN)
print(f"{'koşulsuz (w = -1)':<24}{r_ku['fid']:8.2f}{r_ku['dogru']:10.4f}{r_ku['IS']:8.3f}{r_ku['cesit']:12.3f}{r_ku['disari']:9.4f}{r_ku['tasma']:8.4f}{r_ku['guven']:8.4f}")
print(f"[süre {time.time() - T0:.1f} s]")

baslik("5. Sınıflandırıcı yönlendirmesi ile karşılaştırma (aynı x_T, S = 50)")
print(BASLIK)
for s in (1.0, 3.0, 7.0):
    calistir(f"SY koşullu ağ, s = {s:g}", cg_s=s, cg_taban="kosullu")
for s in (1.0, 2.0, 4.0, 8.0):
    calistir(f"SY koşulsuz ağ, s = {s:g}", cg_s=s, cg_taban="kosulsuz")
print("eşleme: CFG w = SY (koşullu ağ) s = w = SY (koşulsuz ağ) s = 1 + w")
print(f"[süre {time.time() - T0:.1f} s]")

baslik("6. Örtük sınıflandırıcı denetimi, negatif istem, maliyet")
print("6a. Örtük sınıflandırıcı: en küçük ||eps - eps_theta(x_t, c)||^2 ile sınıf seçimi (test, 1000 görüntü, 4 gürültü çekimi)")
gi = torch.Generator(device=CIHAZ).manual_seed(11)
with torch.no_grad():
    for t in (100, 300, 500):
        at = abar_f[t - 1]
        hata = torch.zeros(1000, 10, device=CIHAZ)
        tt = torch.full((1000,), t, device=CIHAZ)
        for _ in range(4):
            e = torch.randn(Xte[:1000].shape, device=CIHAZ, generator=gi)
            xt = at.sqrt() * Xte[:1000] + (1 - at).sqrt() * e
            for c in range(10):
                hata[:, c] += ((eps_model(xt, tt, torch.full((1000,), c, device=CIHAZ)) - e) ** 2).mean((1, 2, 3))
        dog = (hata.argmin(1) == Yte[:1000]).float().mean().item()
        e = torch.randn(Xte[:1000].shape, device=CIHAZ, generator=gi)                       # tek çekimle gradyan karşılaştırması
        xt = at.sqrt() * Xte[:1000] + (1 - at).sqrt() * e
        ec_ = eps_model(xt, tt, Yte[:1000])
        eu_ = eps_model(xt, tt, torch.full((1000,), NULL, device=CIHAZ))
        g_ort = -(ec_ - eu_).flatten(1) / (1 - at).sqrt()                                   # ln p_i(c|x) gradyanı
        g_snf = sinif_gradyani(xt, tt, Yte[:1000]).flatten(1)                               # ln p_phi(c|x) gradyanı
        cos = F.cosine_similarity(g_ort, g_snf, dim=1).mean().item()
        dog_snf = (snf(xt, tt).argmax(1) == Yte[:1000]).float().mean().item()
        print(f"t = {t:3d} (abar = {at.item():.4f}): örtük sınıflandırıcı doğruluğu {dog:.4f}; ||g_örtük|| ort. {g_ort.norm(dim=1).mean().item():.3f}, "
              f"||g_phi|| ort. {g_snf.norm(dim=1).mean().item():.3f}, kosinüs benzerliği {cos:.4f}; gürültülü sınıflandırıcı (tek çekim) {dog_snf:.4f}")

print("6b. Negatif etiket: artı terim null, eksi terim c_neg: eps = eps(x, c_neg) + gamma (eps(x, null) - eps(x, c_neg)), gamma = 1 + w")
print(f"{'c_neg':<8}" + "".join(f"{'w = ' + str(w) + ' (gamma = ' + str(1 + w) + ')':>20}" for w in (0, 1, 3, 7)) + "   (satır: P(tahmin = c_neg); 1000 örnek)")
for cn in (4, 7):
    n = 1000
    yy = torch.full((n,), NULL, device=CIHAZ)
    xt0 = torch.randn(n, 1, 28, 28, device=CIHAZ, generator=torch.Generator(device=CIHAZ).manual_seed(20 + cn))
    satir = []
    for w in (0.0, 1.0, 3.0, 7.0):
        xs_ = ornekle(yy, xt0, w=w, y_neg=torch.full((n,), cn, device=CIHAZ))
        pred = sinif((xs_.clamp(-1, 1) + 1) / 2).argmax(1)
        satir.append((pred == cn).float().mean().item())
    print(f"{cn:<8}" + "".join(f"{v:20.4f}" for v in satir))

print("6c. Maliyet: B = 2000, bir ağ çağrısı (ms, 10 tekrar)")
with torch.no_grad():
    xb = torch.randn(2000, 1, 28, 28, device=CIHAZ)
    tb = torch.full((2000,), 500, device=CIHAZ)
    yb = yN
    yu = torch.full((2000,), NULL, device=CIHAZ)

    def olc(f, tekrar=10):
        for _ in range(3):
            f()
        torch.cuda.synchronize()
        t1 = time.time()
        for _ in range(tekrar):
            f()
        torch.cuda.synchronize()
        return 1000 * (time.time() - t1) / tekrar
    t_tek = olc(lambda: eps_model(xb, tb, yb))
    t_iki = olc(lambda: (eps_model(xb, tb, yb), eps_model(xb, tb, yu)))
    torch.cuda.reset_peak_memory_stats()
    t_bir = olc(lambda: eps_model(torch.cat([xb, xb]), torch.cat([tb, tb]), torch.cat([yb, yu])))
    bellek_bir = torch.cuda.max_memory_allocated() / 2**30
    torch.cuda.reset_peak_memory_stats()
    olc(lambda: eps_model(xb, tb, yb), 3)
    bellek_tek = torch.cuda.max_memory_allocated() / 2**30
print(f"tek çağrı (yalnız koşullu, w = 0) {t_tek:.1f} ms; iki ayrı çağrı {t_iki:.1f} ms (oran {t_iki / t_tek:.2f}); "
      f"tek birleşik çağrı (2B) {t_bir:.1f} ms (oran {t_bir / t_tek:.2f})")
print(f"tepe bellek: tek çağrı {bellek_tek:.2f} GB, birleşik çağrı {bellek_bir:.2f} GB (oran {bellek_bir / bellek_tek:.2f})")
print(f"örnekleme maliyeti (S = 50): CFG w > 0 için NFE = 2 x 50 = 100 görüntü-başına-ileri-geçiş; w = 0 için 50. Sınıflandırıcı yönlendirmesi: 50 ağ + 50 sınıflandırıcı (ileri + geri)")
print(f"[süre {time.time() - T0:.1f} s]")

# ============================================================ 7. şekiller
baslik("7. Şekiller")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# (a) örnek ızgarası: satır = sınıf, sütun = 8 örnek, aynı x_T, w in {0,1,3,7}
yG = torch.arange(80, device=CIHAZ) // 8
xG = torch.randn(80, 1, 28, 28, device=CIHAZ, generator=torch.Generator(device=CIHAZ).manual_seed(3))
fig, ax = plt.subplots(1, 4, figsize=(14, 4.6))
doyg = {}
for k, w in enumerate((0.0, 1.0, 3.0, 7.0)):
    xs_ = ornekle(yG, xG, w=w)
    doyg[w] = (xs_.abs() > 1.1).float().mean().item()
    ax[k].imshow(d9.izgara(xs_, 10), cmap="gray", vmin=0, vmax=1)
    ax[k].set_title(f"w = {w:g}  (gamma = {1 + w:g})")
    ax[k].axis("off")
fig.tight_layout()
fig.savefig(CIKTI / "0014_ornek_izgarasi.png", dpi=110)
plt.close(fig)
print("ızgara 80 görüntü/panel, |x| > 1,1 oranı: " + ", ".join(f"w = {w:g}: {v:.4f}" for w, v in doyg.items()))

# (b) w eğrileri
cf = [SONUC[f"CFG w = {w:g}"] for w in WLER]
fig, ax = plt.subplots(1, 4, figsize=(14, 3.4))
for a_, anah, bas in zip(ax, ("fid", "dogru", "IS", "cesit"), ("FID (düşük iyi)", "sınıf doğruluğu", "IS (MNIST sınıflandırıcısı)", "sınıf içi çeşitlilik")):
    a_.plot(WLER, [r[anah] for r in cf], "o-", label="CFG")
    a_.set_title(bas)
    a_.set_xlabel("w")
    a_.grid(alpha=.3)
for a_, anah in zip(ax, ("fid", "dogru", "IS", "cesit")):
    a_.plot([1, 3, 7], [SONUC[f"SY koşullu ağ, s = {s:g}"][anah] for s in (1, 3, 7)], "s--", label="SY, koşullu ağ (s = w)")
    a_.plot([1, 3, 7], [SONUC[f"SY koşulsuz ağ, s = {s:g}"][anah] for s in (2, 4, 8)], "^:", label="SY, koşulsuz ağ (s = 1 + w)")
ax[3].axhline(np.mean([r["cesit"] for r in gercek]), color="gray", ls="--", lw=1, label="gerçek veri")
ax[0].legend(fontsize=7)
ax[3].legend(fontsize=7)
fig.tight_layout()
fig.savefig(CIKTI / "0014_w_olcut.png", dpi=110)
plt.close(fig)

# (b2) FID - IS
fig, ax = plt.subplots(figsize=(5.2, 3.8))
ax.plot([r["IS"] for r in cf], [r["fid"] for r in cf], "o-", label="CFG (w = 0 ... 7)")
for r, w in zip(cf, WLER):
    ax.annotate(f"{w:g}", (r["IS"], r["fid"]), fontsize=7, xytext=(3, 3), textcoords="offset points")
ks = [SONUC[f"SY koşullu ağ, s = {s:g}"] for s in (1, 3, 7)]
ku = [SONUC[f"SY koşulsuz ağ, s = {s:g}"] for s in (1, 2, 4, 8)]
ax.plot([r["IS"] for r in ks], [r["fid"] for r in ks], "s--", label="SY, koşullu ağ (s = 1, 3, 7)")
ax.plot([r["IS"] for r in ku], [r["fid"] for r in ku], "^:", label="SY, koşulsuz ağ (s = 1, 2, 4, 8)")
ax.set_xlabel("IS (MNIST sınıflandırıcısı)")
ax.set_ylabel("FID")
ax.grid(alpha=.3)
ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(CIKTI / "0014_fid_is.png", dpi=110)
plt.close(fig)

# (c) tek boyutlu: keskinleşme ve tam DDIM
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
for w in (0, 1, 3, 7):
    q = pxc * ppost ** w
    q = q / (q.sum() * dx)
    ax[0].plot(xs.numpy(), q.numpy(), label=f"w = {w}")
    ax[1].hist(dagilim[w].numpy(), bins=120, range=(-4, 8), density=True, histtype="step", label=f"w = {w}")
ax[0].set_xlim(-4, 8)
ax[0].set_title("p(x|c) p(c|x)^w (kuram)")
ax[1].set_title("tam yönlendirilmiş DDIM (100000 parçacık)")
for a_ in ax:
    a_.set_xlabel("x")
    a_.grid(alpha=.3)
    a_.legend(fontsize=8)
fig.tight_layout()
fig.savefig(CIKTI / "0014_tek_boyut.png", dpi=110)
plt.close(fig)
print("yazıldı: 0014_ornek_izgarasi.png, 0014_w_olcut.png, 0014_fid_is.png, 0014_tek_boyut.png, 0014_kosullu.pt")
print(f"toplam süre: {time.time() - T0:.1f} sn")
```

#### Çıktı

Aşağıdaki çıktı `asama-6/kod/cikti/0014_cikti.txt` dosyasından birebir alınmıştır.

```

======================================================================
1. Tek boyutlu tam skorlar: iki sınıf, p(x|c) = N(c M, 1), M = 1, p(c) = 1/2
======================================================================
abar = 0.5, sqrt(abar) = 0.707107, sqrt(1 - abar) = 0.707107, m = sqrt(abar) M = 0.707107, x_t = 1.0
skor p(x|c=+): -0.292893; skor p(x): -0.569471
p(c=+|x) = sigmoid(2 m x) = 0.804430; p(c=-|x) = 0.195570
grad ln p(c=+|x) kapalı biçim 2 m (1 - p) = 0.276578; skor farkı 0.276578
otomatik türev: grad ln p(c=+|x) = 0.276578; Bayes ayrışımı farkı |0.276578 - 0.276578| = 0.00e+00
eps(x,c=+) = -sqrt(1-abar) skor = 0.207107; eps(x) = 0.402677
örtük sınıflandırıcı gradyanı -(eps_c - eps_u)/sqrt(1-abar) = 0.276578 (kapalı biçim 0.276578)
w = 0: (1+w) eps_c - w eps_u = 0.207107; -sqrt(1-abar)[skor + (1+w) grad ln p(c|x)] = 0.207107; eps_c + w (eps_c - eps_u) = 0.207107; gamma = 1
w = 1: (1+w) eps_c - w eps_u = 0.011536; -sqrt(1-abar)[skor + (1+w) grad ln p(c|x)] = 0.011536; eps_c + w (eps_c - eps_u) = 0.011536; gamma = 2
w = 3: (1+w) eps_c - w eps_u = -0.379604; -sqrt(1-abar)[skor + (1+w) grad ln p(c|x)] = -0.379604; eps_c + w (eps_c - eps_u) = -0.379604; gamma = 4
w = 7: (1+w) eps_c - w eps_u = -1.161885; -sqrt(1-abar)[skor + (1+w) grad ln p(c|x)] = -1.161885; eps_c + w (eps_c - eps_u) = -1.161885; gamma = 8

======================================================================
1b. Keskinleşme: p(x|c) p(c|x)^w, temiz veri (abar = 1), c = +
======================================================================
w = 0: Z = 1.000000, ortalama 1.000000, std 1.000000, P(x < 0) = 0.158643
w = 1: Z = 0.775200, ortalama 1.289989, std 0.862717, P(x < 0) = 0.059661
w = 3: Z = 0.589970, ortalama 1.539476, std 0.767342, P(x < 0) = 0.010843
w = 7: Z = 0.434215, ortalama 1.770103, std 0.699208, P(x < 0) = 0.000493
w = 0 denetimi: Phi(-1) = 0.158655

======================================================================
1c. Tam yönlendirilmiş DDIM (eta = 0, S = 1000), 100000 parçacık, c = +
======================================================================
w = 0: ortalama 0.9995, std 1.0024, P(x < 0) = 0.1598 | p(x|c) p(c|x)^w kuramı: 1.0000, 1.0000, 0.1586
w = 1: ortalama 1.6077, std 0.7626, P(x < 0) = 0.0096 | p(x|c) p(c|x)^w kuramı: 1.2900, 0.8627, 0.0597
w = 3: ortalama 2.3374, std 0.5945, P(x < 0) = 0.0000 | p(x|c) p(c|x)^w kuramı: 1.5395, 0.7673, 0.0108
w = 7: ortalama 3.2387, std 0.4986, P(x < 0) = 0.0000 | p(x|c) p(c|x)^w kuramı: 1.7701, 0.6992, 0.0005

======================================================================
1d. Hız alanında aynı formül (tau = 0 gürültü, tau = 1 veri; x_tau = tau x1 + (1 - tau) eps)
======================================================================
tau = 0.6, x = 0.5, V = 0.5200, p(c=+|x_tau) = 0.760213
hız v_c = 0.961538, v_u = 0.592635; skor s_c = 0.192308, s_u = -0.361048
formül v = (x + (1 - tau) s)/tau: koşullu 0.961538, karışım 0.592635
w = 3: skordan: (x + (1 - tau) s~)/tau = 2.068249; hızdan: v_u + (1+w)(v_c - v_u) = 2.068249
katsayı (1 - tau)/tau = 0.666667: skor farkı 0.553355 -> hız farkı 0.368903 (çarpım 0.368903)

======================================================================
1e. Elle örneğin devamı: yönlendirilmiş DDIM adımı; ön bilgi, alıştırma ve sınav sayıları
======================================================================
w = 0: eps~ = 0.207107, x0 kestirimi = 1.207107, x_(t-1) = 1.172290 (abar_t = 0.5, abar_(t-1) = 0.8, x_t = 1)
w = 3: eps~ = -0.379604, x0 kestirimi = 1.793818, x_(t-1) = 1.434675 (abar_t = 0.5, abar_(t-1) = 0.8, x_t = 1)
ön bilgi 1: skor = -eps/sqrt(1-abar) = -0.565685 (eps = 0,4, abar = 0,5)
ön bilgi 3: KL(p(y|x)||p(y)) = 0.368064, exp = 1.444935
alıştırma 1: x = 0.5, abar = 0.5, w = 2: m = 0.707107, p(c=+|x) = 0.669762, grad ln p(c|x) = 0.467028 (skor farkı 0.467028); eps_c = -0.146447, eps_u = 0.183792, eps~ = -0.806924
alıştırma 2: s = 1: p^s normalize = [0.6 0.3 0.1], entropi = 0.897946
alıştırma 2: s = 2: p^s normalize = [0.782609 0.195652 0.021739], entropi = 0.594257
alıştırma 3: eps_c = 0.5, eps_neg = 0.2, gamma = 4: eps~ = 1.400000; eps_u = 0.1 ile CFG: 1.700000
keskinleşme örneği: p = (0.8, 0.2), s = 1: p^s normalize = [0.8 0.2]
keskinleşme örneği: p = (0.8, 0.2), s = 2: p^s normalize = [0.941176 0.058824]
keskinleşme örneği: p = (0.8, 0.2), s = 3: p^s normalize = [0.984615 0.015385]
sınav 1: eps_c = 0.30, eps_u = 0.10, w = 2: 0.700000; yer değiştirmiş -0.300000
sınav 2: guidance_scale = 7.5 -> w = 6.5
sınav 3: p = (0.5, 0.3, 0.2), s = 2: p^s normalize = [0.657895 0.236842 0.105263]
sınav 4: sigma = 0.6, eps_c = 0.50, eps_u = 0.20: grad ln p_i = -0.500000
sınav 5: tau = 0.8, skor farkı 0.6: hız farkı = (1 - tau)/tau x fark = 0.150000
[süre 1.4 s]

======================================================================
2. Etiket koşullu DDPM: Ders 0009 ağırlıklarından ince ayar, p_uncond = 0,1
======================================================================
torch 2.15.0+cu132, cihaz cuda, NVIDIA GeForce RTX 5070 Ti
yüklenmeyen anahtarlar: ['etiket.weight']; fazla anahtar: []
başlangıçta koşullu ağ = Ders 0009 ağı: en büyük |fark| = 0.00e+00
parametre sayısı 3,829,185 (Ders 0009: 3,826,369; fark = etiket gömmesi 11 x 256 = 2816)
adım  1000: koşullu kayıp 0.0221, koşulsuz kayıp 0.0221 (son 500 adım), düşürülen etiket oranı 0.070 (bu batch)
adım  2000: koşullu kayıp 0.0214, koşulsuz kayıp 0.0220 (son 500 adım), düşürülen etiket oranı 0.062 (bu batch)
adım  3000: koşullu kayıp 0.0215, koşulsuz kayıp 0.0225 (son 500 adım), düşürülen etiket oranı 0.109 (bu batch)
adım  4000: koşullu kayıp 0.0211, koşulsuz kayıp 0.0221 (son 500 adım), düşürülen etiket oranı 0.109 (bu batch)
ince ayar süresi 175.5 s (43.9 ms/adım), adım 4000, B = 128
t:                               10      100      300      500      800
koşullu ağ, gerçek etiket:   0.1268   0.0556   0.0241   0.0108   0.0004
koşullu ağ, null etiket:     0.1268   0.0557   0.0245   0.0130   0.0004
Ders 0009 ağı (koşulsuz):    0.1285   0.0564   0.0248   0.0129   0.0005
[süre 185.0 s]

======================================================================
3. Gürültülü sınıflandırıcı p_phi(c | x_t, t)
======================================================================
eğitim süresi 6.2 s, 2500 adım, B = 256, son kayıp 1.1084
t =   10: abar = 0.9981, gürültülü sınıflandırıcı test doğruluğu 0.9866; temiz veride eğitilmiş (Ders 0001) aynı x_t'de 0.9866
t =  100: abar = 0.8970, gürültülü sınıflandırıcı test doğruluğu 0.9848; temiz veride eğitilmiş (Ders 0001) aynı x_t'de 0.9824
t =  300: abar = 0.3964, gürültülü sınıflandırıcı test doğruluğu 0.9524; temiz veride eğitilmiş (Ders 0001) aynı x_t'de 0.5071
t =  500: abar = 0.0786, gürültülü sınıflandırıcı test doğruluğu 0.6089; temiz veride eğitilmiş (Ders 0001) aynı x_t'de 0.1513
t =  800: abar = 0.0015, gürültülü sınıflandırıcı test doğruluğu 0.1393; temiz veride eğitilmiş (Ders 0001) aynı x_t'de 0.0999
[süre 192.1 s]

======================================================================
4. Sınıflandırıcısız yönlendirme: w taraması (DDIM, S = 50, N = 2000, aynı x_T)
======================================================================
gerçek test görüntüleri (N = 2000, 3 rastgele alt küme): FID 2.877, 3.114, 3.591; IS ort. 9.603; doğruluk ort. 0.9858; çeşitlilik ort. 290.463; |x|>1,1 oranı 0.0000
yöntem                       FID  doğruluk      IS  çeşitlilik  |x|>1,1   taşma   güven  süre s
CFG w = 0                   2.85    0.9540   9.505     294.145   0.0000  0.0014  0.9825     7.0
CFG w = 0.5                 8.95    0.9975   9.905     227.645   0.0000  0.0018  0.9974    17.0
CFG w = 1                  18.97    0.9995   9.961     204.503   0.0000  0.0022  0.9990    14.3
CFG w = 2                  38.05    1.0000   9.983     180.511   0.0000  0.0031  0.9996    14.3
CFG w = 3                  53.49    1.0000   9.991     166.570   0.0000  0.0042  0.9999    14.3
CFG w = 5                  78.36    1.0000   9.995     148.067   0.0007  0.0070  0.9999    14.3
CFG w = 7                  97.53    1.0000   9.996     135.526   0.0067  0.0103  1.0000    14.3
koşulsuz (w = -1)          11.55    0.0940   8.529     866.888   0.0000  0.0013  0.9439
[süre 295.1 s]

======================================================================
5. Sınıflandırıcı yönlendirmesi ile karşılaştırma (aynı x_T, S = 50)
======================================================================
yöntem                       FID  doğruluk      IS  çeşitlilik  |x|>1,1   taşma   güven  süre s
SY koşullu ağ, s = 1        8.13    0.9970   9.862     234.774   0.0000  0.0018  0.9958     7.9
SY koşullu ağ, s = 3       21.40    0.9980   9.942     210.085   0.0000  0.0024  0.9983     7.5
SY koşullu ağ, s = 7       40.18    0.9990   9.962     194.251   0.0000  0.0037  0.9989     7.5
SY koşulsuz ağ, s = 1      26.19    0.5020   7.734     557.327   0.0000  0.0012  0.9126     7.5
SY koşulsuz ağ, s = 2       9.16    0.7875   8.406     408.901   0.0000  0.0015  0.9364     7.5
SY koşulsuz ağ, s = 4       8.27    0.9450   9.432     296.848   0.0000  0.0021  0.9797     7.5
SY koşulsuz ağ, s = 8      24.97    0.9805   9.761     243.733   0.0000  0.0033  0.9911     7.5
eşleme: CFG w = SY (koşullu ağ) s = w = SY (koşulsuz ağ) s = 1 + w
[süre 348.3 s]

======================================================================
6. Örtük sınıflandırıcı denetimi, negatif istem, maliyet
======================================================================
6a. Örtük sınıflandırıcı: en küçük ||eps - eps_theta(x_t, c)||^2 ile sınıf seçimi (test, 1000 görüntü, 4 gürültü çekimi)
t = 100 (abar = 0.8970): örtük sınıflandırıcı doğruluğu 0.2070; ||g_örtük|| ort. 0.756, ||g_phi|| ort. 0.062, kosinüs benzerliği 0.1180; gürültülü sınıflandırıcı (tek çekim) 0.9860
t = 300 (abar = 0.3964): örtük sınıflandırıcı doğruluğu 0.3450; ||g_örtük|| ort. 0.613, ||g_phi|| ort. 0.272, kosinüs benzerliği 0.2423; gürültülü sınıflandırıcı (tek çekim) 0.9470
t = 500 (abar = 0.0786): örtük sınıflandırıcı doğruluğu 0.9290; ||g_örtük|| ort. 1.262, ||g_phi|| ort. 1.130, kosinüs benzerliği 0.6489; gürültülü sınıflandırıcı (tek çekim) 0.5780
6b. Negatif etiket: artı terim null, eksi terim c_neg: eps = eps(x, c_neg) + gamma (eps(x, null) - eps(x, c_neg)), gamma = 1 + w
c_neg      w = 0 (gamma = 1)   w = 1 (gamma = 2)   w = 3 (gamma = 4)   w = 7 (gamma = 8)   (satır: P(tahmin = c_neg); 1000 örnek)
4                     0.1010              0.0020              0.0000              0.0000
7                     0.1040              0.0040              0.0000              0.0000
6c. Maliyet: B = 2000, bir ağ çağrısı (ms, 10 tekrar)
tek çağrı (yalnız koşullu, w = 0) 139.5 ms; iki ayrı çağrı 278.5 ms (oran 2.00); tek birleşik çağrı (2B) 286.4 ms (oran 2.05)
tepe bellek: tek çağrı 2.24 GB, birleşik çağrı 4.12 GB (oran 1.84)
örnekleme maliyeti (S = 50): CFG w > 0 için NFE = 2 x 50 = 100 görüntü-başına-ileri-geçiş; w = 0 için 50. Sınıflandırıcı yönlendirmesi: 50 ağ + 50 sınıflandırıcı (ileri + geri)
[süre 416.7 s]

======================================================================
7. Şekiller
======================================================================
ızgara 80 görüntü/panel, |x| > 1,1 oranı: w = 0: 0.0000, w = 1: 0.0000, w = 3: 0.0000, w = 7: 0.0057
yazıldı: 0014_ornek_izgarasi.png, 0014_w_olcut.png, 0014_fid_is.png, 0014_tek_boyut.png, 0014_kosullu.pt
toplam süre: 423.5 sn
```

#### Çıktıyı oku

**Bölüm 1: kuram kodda tutuyor.** Bayes ayrışımı: otomatik türev 0,276578, skor farkı 0,276578, fark 0. Örtük sınıflandırıcı `−(ε_c − ε_u)/σ_t = 0,276578`. *w* = 0, 1, 3, 7 için üç yazım altı hane aynı (0,207107; 0,011536; −0,379604; −1,161885). Hız alanı: skordan ve hızdan yönlendirme aynı sayı (2,068249).

**Bölüm 1c: yönlendirilmiş DDIM, (14.3)'ün öngördüğünden fazla kayar.** *S* = 1000, *w* = 0 için DDIM tam dağılımı verir (ortalama 0,9995, std 1,0024, *P*(*x* < 0) = 0,1598; kuram 1, 1, 0,1586). *w* = 3 için ortalama 2,3374, std 0,5945; (14.3) 1,5395 ve 0,7673 der. *w* = 7: 3,2387 ve 0,4986 (kuram 1,7701, 0,6992). Her adımda eklenen *w*∇ln *p*ₜ(*c*|*x*ₜ), bütün *t*'lerde birikir; sonuç hedef dağılımdan daha uca gider. Yönlendirme "*p*(*x*|*c*) *p*(*c*|*x*)ʷ'den örnekleme" değildir; "*p*(*c*|*x*)'in yükseldiği yöne itmedir".

**Bölüm 2: etiket yalnız yüksek gürültüde işe yarar.** Etiketli ve etiketsiz kayıp *t* = 10'da eşit (0,1268), *t* = 100'de eşit (0,0556; 0,0557); *t* = 500'de etiketli 0,0108, etiketsiz 0,0130 (≈ 17% daha düşük); *t* = 800'de ikisi 0,0004. Düşük gürültüde *x*ₜ sınıfı zaten gösterir; etiket yüksek gürültüde bilgi katar. Null etiketli ağ, Ders 6.2, Konu 4'ün koşulsuz ağıyla aynı seviyede kalır (*t* = 500: 0,0130 ve 0,0129): tek ağ iki işi de yapıyor.

**Bölüm 3: sınıflandırıcı gürültülü veride eğitilmeli.** Gürültülü sınıflandırıcının doğruluğu *t* = 300'de 0,9524, *t* = 500'de 0,6089. Ders 6.1, Konu 1'in temiz veride eğitilmiş sınıflandırıcısı aynı *x*ₜ'de 0,5071 ve 0,1513 verir (*t* = 10'da ikisi 0,9866). Hazır sınıflandırıcıyı bağlamak çalışmaz (hata 2).

#### *w* taraması: kuramın öngördüğü ödünleşim

![Tablo](gorsel/k5-tab-02.png)

- **Doğruluk ve IS hızla tavana çıkar.** *w* = 0,5'te doğruluk 0,9540 → 0,9975; *w* = 2'de 1,0000. IS 9,505 → 9,905 (*w* = 0,5) ve 9,996 (*w* = 7, tavan 10). Gerçek veri bile 9,603 alır, çünkü sınıflandırıcı yüzde 98,58 doğrudur; yönlendirilmiş örnekler gerçek veriden "daha kolay" sınıflanır.
- **FID tekdüze kötüleşir.** *w* = 0'da FID (2,85) gerçek alt kümelerin aralığında (2,88-3,59), yani N = 2000'in ölçüm tabanındadır; en iyi FID'i bu ölçekte *w* = 0 alır. *w* = 0,5'te 8,95, *w* = 3'te 53,49, *w* = 7'de 97,53. CFG makalesinde en iyi FID *w* = 0,1 civarındadır (Tablo 1, ImageNet 64); *w* = 0,1'i bu derste ölçmedim. Yön aynı: küçük *w*'de FID en iyi, büyük *w*'de IS en iyi.
- **Çeşitlilik çöker.** 294,1 → 227,6 (*w* = 0,5) → 166,6 (*w* = 3) → 135,5 (*w* = 7); gerçek veri 290,5. Koşullu model *w* = 0'da veri çeşitliliğine eşittir; *w* = 7'de yarısından azına iner (Şekil 4, satırlar sınıf, sütunlar örnek: *w* büyüdükçe aynı sınıfın örnekleri birbirine benzer, kalın ve düzgün olur).
- **Aşırı doygunluk başlar.** Ortalama taşma 0,0014 → 0,0103 (7,4 kat). |*x*| > 1,1 oranı *w* = 3'e kadar 0,0000; *w* = 5'te 0,0007, *w* = 7'de 0,0067. *x*₀ tahmini veri aralığının dışına çıkıyor; MNIST'te arka plan −1'de, vuruş +1'de olduğu için taşma küçük ama ölçülebilir (hata 6).
- **Koşulsuz ağ.** *w* = −1 (yalnız ε(*x*, ∅)): doğruluk 0,0940 (şans 0,1), FID 11,55 (*w* = 0'dan kötü), çeşitlilik 866,9 (sınıflar karışık, sınıf içi değil tüm veri). Etiket olmadan da makul rakamlar üretir; "iki iş tek ağda" çalışır.

![Dört panel: w eşittir 0, 1, 3 ve 7 için etiket koşullu MNIST örnekleri; her panelde on satır (sınıf 0-9) ve sekiz sütun](gorsel/k5-sek-04.png)

*Şekil 4. Aynı `x_T` ve aynı etiketlerle (satır = sınıf 0-9, sütun = 8 örnek) *w* = 0, 1, 3, 7 (*γ* = 1, 2, 4, 8). *w* = 0'da vuruşlar ince ve kırık; 5 satırında 0'a, 8 satırında 3'e benzeyen örnekler var (doğruluk 0,9540). *w* arttıkça vuruşlar kalınlaşır, sütunlar birbirine benzer. *w* = 7'de 80 görüntünün |*x*| > 1,1 pikseli 0,0057'dir.*

![Dört grafik: w'ye göre FID, sınıf doğruluğu, IS ve sınıf içi çeşitlilik; CFG ve iki sınıflandırıcı yönlendirmesi](gorsel/k5-sek-05.png)

*Şekil 5. *w*'ye göre FID, doğruluk, IS ve çeşitlilik. Mavi: CFG. Turuncu: sınıflandırıcı yönlendirmesi, koşullu ağ (*s* = *w*). Yeşil: koşulsuz ağ (*s* = 1 + *w*). Kesikli yatay çizgi: gerçek veride çeşitlilik. CFG eğrileri aynı *w*'de daha güçlü yönlendirir.*

![IS'e karşı FID: CFG, koşullu ağ üzerinde sınıflandırıcı yönlendirmesi ve koşulsuz ağ üzerinde sınıflandırıcı yönlendirmesi](gorsel/k5-sek-06.png)

*Şekil 6. FID-IS düzlemi. CFG ve koşullu-ağ sınıflandırıcı yönlendirmesi aynı bölgeden geçer; *w* ya da *s* yalnız eğri üzerinde nereye gidildiğini belirler.*

![Sol: p(x|c) p(c|x)^w kuramsal yoğunluklar; sağ: tam skorlu yönlendirilmiş DDIM'in histogramları, w eşittir 0, 1, 3, 7](gorsel/k5-sek-07.png)

*Şekil 7. Tek boyutlu örnek. Sol: (14.3) hedefi (Şekil 3 ile aynı). Sağ: tam skorlarla yönlendirilmiş DDIM'in 100 000 parçacığı. Sağdaki yoğunluklar daha dar ve daha sağdadır: yönlendirilmiş örnekleyici hedefe oturmaz, ötesine geçer.*

#### Sınıflandırıcı yönlendirmesi ile karşılaştırma

![Tablo](gorsel/k5-tab-03.png)

- **Aynı *s* = *w*'de CFG daha güçlü.** *w* = 3: CFG çeşitliliği 166,6'ya, FID'i 53,49'a iter; *s* = 3 ile sınıflandırıcı yönlendirmesi 210,1 ve 21,40. Nedeni: gradyanın büyüklüğü. Bölüm 6a'da *t* = 100'de örtük gradyan normu 0,756, gürültülü sınıflandırıcının 0,062'sidir (yorum: küçük sınıflandırıcı gradyanı düşük gürültüde zayıf kalır).
- **FID-IS düzleminde eğriler üst üste biner.** CFG *w* = 0,5 (FID 8,95, IS 9,905) ile SY *s* = 1 (8,13, 9,862); CFG *w* = 2 (38,05, 9,983) ile SY *s* = 7 (40,18, 9,962). Makalenin iddiası da budur: aynı ödünleşim, sınıflandırıcı olmadan (CFG §4.1).
- **Koşulsuz ağda *s* = 1 yetmez.** *s* = 1'de doğruluk 0,5020; *s* = 4'te 0,9450 ve FID 8,27 (bu satırların en iyisi). Dhariwal ve Nichol §4.3'ün gözlemiyle aynı: *s* = 1'de sınıflandırıcı doğru sınıfa makul olasılık verir, ama örnekler sınıfa uymaz; ölçek büyütülür.
- **Kuramsal denklik, pratik eşitlik değildir.** Kuram: CFG *w* ≡ SY (koşullu ağ) *s* = *w* ≡ SY (koşulsuz ağ) *s* = 1 + *w* (bölüm 5). Bu eşitlik tam skor ve tam sınıflandırıcıyla geçerlidir. Burada iki yaklaşık sınıflandırıcı (ağın örtük olanı ve ayrı eğitilen) farklı yerlerde güçlü; *w* = 0 ile *s* = 1 (koşulsuz ağ) doğrulukları 0,9540 ve 0,5020'dir.
- **Süre.** *S* = 50, *N* = 2000: CFG (*w* ≥ 1) 14,3 s, *w* = 0 7,0 s (2,04 kat). Sınıflandırıcı yönlendirmesi 7,5-7,9 s: ağ bir kez çalışır, küçük sınıflandırıcının ileri ve geri geçişi toplamı az artırır.

#### Örtük sınıflandırıcı, negatif etiket, maliyet

- **Bölüm 6a: örtük sınıflandırıcı yalnız yüksek gürültüde iyi.** `arg min_c‖ε − ε_θ (x_t, c)‖^2` kuralı *t* = 100'de 0,2070, *t* = 300'de 0,3450, *t* = 500'de 0,9290 doğru (dört gürültü çekimi ortalaması). Gürültülü sınıflandırıcı (tek çekim): 0,9860, 0,9470, 0,5780. Gradyan yönlerinin kosinüs benzerliği 0,1180, 0,2423, 0,6489. Yorum: düşük gürültüde sınıflar arası *ε*-hatası farkı, hata tahmininin Monte Carlo gürültüsünden küçük kalır; örtük sınıflandırıcı gradyanı büyük normlu ama sınıflandırıcı gradyanıyla az hizalıdır (norm 0,756 ve 0,062). Makalenin uyarısı (CFG §3.2: `ε_θ (x, c) − ε_θ (x)` bir sınıflandırıcı gradyanı olmak zorunda değildir) burada sayıya dökülür.
- **Bölüm 6b: negatif etiket.** Artı terim ∅, eksi terim `c_neg` (yani ε̃ = ε(*x*, *c*neg) + γ[ε(*x*, ∅) − ε(*x*, *c*neg)]): koşulsuz örneklerde `c_neg` çıkma oranı *γ* = 1'de 0,1010 (`c_neg = 4`) ve 0,1040 (`c_neg = 7`); *γ* = 2'de 0,0020 ve 0,0040; *γ* ≥ 4'te 0,0000. Eksi terim, sınıfı dağılımdan çıkarır. Bu yalnız cebirin ölçümüdür; metin-görüntü modellerinde negatif istemin kaliteyi nasıl etkilediği ayrı bir sorudur.
- **Bölüm 6c: maliyet.** *B* = 2000: tek çağrı 139,5 ms; iki ayrı çağrı 278,5 ms (2,00 kat); tek birleşik çağrı (2*B*) 286,4 ms (2,05 kat). Tepe bellek 2,24 → 4,12 GB (1,84 kat). Birleşik çağrı süreyi kısaltmadı; bu boyutta GPU zaten dolu. Kazanç, küçük batch'te ve ağ çağrısı yükünün önemli olduğu durumlarda ortaya çıkar; ölçüm bunu bu GPU'da ve *B* = 2000'de göstermiyor.

### Sık yapılan hatalar

**Hata 1: w ile γ'yı karıştırmak.** Belirti: "ölçek 3" dedin, sonuç beklediğinden zayıf. Neden: CFG makalesinde `ε̃ = (1 + w)ε_c − wε_u`; Diffusers `guidance_scale` *γ* = 1 + *w*'dır. `guidance_scale = 3` aslında *w* = 2'dir. Ölçümde *w* = 2: FID 38,05, çeşitlilik 180,5; *w* = 3: 53,49 ve 166,6. Müfredattaki *w* = 3 için `guidance_scale = 4` yazılır. Düzeltme: her tabloda hangi ölçeği kullandığını yaz; *γ* = 1 (ya da *w* = 0) "yönlendirme yok"tur.

**Hata 2: Temiz veride eğitilmiş sınıflandırıcıyı yönlendirmeye bağlamak.** Belirti: sınıflandırıcı yönlendirmesi etki etmez ya da gürültü ekler. Neden: `p_ϕ (c|x_t)` gürültülü *x*ₜ üzerinde tanımlıdır (CFG §5: sınıflandırıcı gürültülü veride eğitilmelidir). Ölçüm: Ders 6.1, Konu 1 sınıflandırıcısı *t* = 300'de 0,5071, *t* = 500'de 0,1513 doğru; gürültülü veride eğitilen sınıflandırıcı 0,9524 ve 0,6089. *t* = 10'da ikisi aynı (0,9866): düşük gürültüde fark görünmez, hata yüksek gürültüde saklanır. Düzeltme: sınıflandırıcıyı *x*ₜ ile ve *t* girdisiyle eğit; hazır ağırlık kullanma.

**Hata 3: w'yi tek ölçütle seçmek.** Belirti: "FID en iyi *w*'yi seç" ya da "IS en yüksek *w*'yi seç". Neden: iki ölçüt zıt yöne gider. Ölçümde FID *w* = 0'da en iyi (2,85), ama doğruluk 0,9540; *w* = 0,5'te doğruluk 0,9975, FID 8,95. *w* = 7'de IS 9,996, FID 97,53, çeşitlilik yarıdan az (135,5, gerçek 290,5). N = 2000 FID'inin tabanı 2,88-3,59 olduğundan *w* < 0,5 arası ayırt edilemez. Düzeltme: FID-IS eğrisini çiz (Şekil 6), çeşitliliği ve sınıf doğruluğunu ayrıca raporla; hedefe göre seç (üretim kalitesi: orta *w*; çeşitlilik: *w* küçük).

**Hata 4: Sınıflandırıcı yönlendirmesinde s'yi her ağ için aynı saymak.** Belirti: koşulsuz ağa *s* = 1 uygulayınca örnekler sınıfa uymaz. Neden: koşullu ağ üzerinde hedef *p*(*x*|*c*) *p*(*c*|*x*)ˢ, koşulsuz ağ üzerinde *p*(*x*) *p*(*c*|*x*)ˢ'dir; ikincisi *w* = *s* − 1'e denktir (CFG §3.1). Ölçüm: koşulsuz ağ, *s* = 1: doğruluk 0,5020; *s* = 4: 0,9450. Dhariwal ve Nichol §4.3 de *s* = 1'de sınıflandırıcının doğru sınıfa makul olasılık verdiğini ama örneklerin sınıfa uymadığını yazar. Düzeltme: koşulsuz ağda *s* > 1 kullan; *s* = 1 + *w* karşılığını yaz.

**Hata 5: Örtük sınıflandırıcıyı gerçek sınıflandırıcı sanmak.** Belirti: `ε_θ (x, c) − ε_θ (x)` farkını "*p*(*c*|*x*)'in gradyanı" diye yorumlayıp sınıflandırma için kullanmak. Neden: ağ sınırsızdır; fark bir skor alanı farkı olmak zorunda değildir (CFG §3.2). Ölçüm: en küçük *ε*-hatası kuralı *t* = 100'de yalnız 0,2070 doğru (gürültülü sınıflandırıcı 0,9860); gradyanların kosinüs benzerliği 0,1180; örtük gradyan normu 0,756, sınıflandırıcının 0,062'si. *t* = 500'de ise örtük kural 0,9290 ile sınıflandırıcıyı (0,5780) geçer. Düzeltme: örtük sınıflandırıcıyı yalnız yönlendirme terimi olarak kullan; ayrı bir sınıflandırma işi için eğit.

**Hata 6: Büyük w'de veri aralığını denetlememek.** Belirti: renkler doygun, *x̂*₀ [−1, 1]'in dışında. Neden: *ε̃*, `ε_c`'nin ötesine geçer; *x̂*₀ = (*x*ₜ − *σ*ₜ*ε̃*)/√(*ᾱ*ₜ) taşar (CFG Şekil 3'ün altyazısı doygun renkleri bildirir). Ölçüm: ortalama taşma *w* = 0'da 0,0014, *w* = 7'de 0,0103; |*x*| > 1,1 oranı *w* ≤ 3'te 0,0000, *w* = 7'de 0,0067. Bu derste örnekleyici her adımda *x̂*₀'ı kırpmaz; ölçüm kırpmadan yapılır. Düzeltme: *w* büyürken *x̂*₀ aralığını ölç; gerekirse kırp ve etkisini ayrıca raporla.

**Hata 7: İki çağrıyı yığarken batch istatistiği kullanan katman bırakmak.** Belirti: birleşik geçişin çıktısı iki ayrı geçişten farklı. Neden: BatchNorm gibi katmanlar [*x*; *x*] yığınının istatistiğini hesaplar; yarılar birbirine karışır. GroupNorm ve LayerNorm örnek başına çalışır ve uyar. Bu dersin U-Net'i GroupNorm kullanır. Düzeltme: yığmadan önce `model.eval()` ve normalizasyon türünü denetle; iki ayrı çağrıyla çıktıyı karşılaştır.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Bir adımda `ε_θ (x, c) = 0,30` ve εθ(*x*, ∅) = 0,10. CFG makalesinin formülüyle *w* = 2 için *ε̃* kaçtır?

a) 0,5000

b) −0,3000

c) 0,7000

d) 0,9000

**Soru 2.** Bir Diffusers boru hattında `guidance_scale = 7,5`. CFG makalesindeki *w* kaçtır?

a) 7,5

b) 6,5

c) 8,5

d) 0,75

**Soru 3.** Bir sınıflandırıcı *p*(*c*|*x*) = (0,5; 0,3; 0,2) verir. Ölçek *s* = 2 ile yeniden normalize edilmiş *p*(*c*|*x*)ˢ içinde ilk sınıfın olasılığı kaçtır?

a) 0,8333

b) 0,2500

c) 0,5000

d) 0,6579

**Soru 4.** *σ*ₜ = 0,6, *ε*\*(*x*ₜ, *c*) = 0,50, *ε*\*(*x*ₜ) = 0,20. Örtük sınıflandırıcının gradyanı `∇_(x_t) ln p_i (c|x_t)` kaçtır?

a) −0,5000

b) 0,5000

c) −0,3000

d) −0,1800

**Soru 5.** Hız alanında (*τ* = 0 gürültü, *τ* = 1 veri) *τ* = 0,8 ve skor farkı `s_c − s_u = 0,6`. Hız farkı `v_c − v_u` kaçtır?

a) 2,4000

b) 0,1200

c) 0,1500

d) 0,6000

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

### Kendin yap

1. **Elle bir yönlendirme adımı.** Ders örneğindeki veri (*p*(*x*|*c* = ±) = 𝒩(±1, 1), *p*(*c*) = 1/2), *ᾱ*ₜ = 0,5, *x*ₜ = 0,5, *w* = 2. *p*(*c* = +|*x*), ∇ln *p*(*c* = +|*x*), `ε_c`, *ε*ᵤ ve *ε̃* değerlerini hesapla. Gradyanı iki yoldan bul. **Cevap:**  *m* = √(0,5) = 0,707107. Sonsal: *σ*(2*mx*) = *σ*(0,707107) = 0,669762. Gradyan, kapalı biçim: 2*m*(1 − *p*) = 1,414214·0,330238 = 0,467028. Skor farkı: koşullu skor −(0,5 − 0,707107) = 0,207107; koşulsuz skor −0,5 + 0,707107 tanh(0,353553) = −0,5 + 0,707107·0,339523 = −0,259921; fark 0,467028. İkisi aynı. `ε_c = −0,707107·0,207107 = −0,146447`; *ε*ᵤ = −0,707107·(−0,259921) = 0,183792. *ε̃* = 3·(−0,146447) − 2·0,183792 = −0,806924. Örtük sınıflandırıcı: `−(ε_c − ε_u)/σ_t = 0,330239/0,707107 = 0,467028` (kod, bölüm 1e).
2. **Keskinleşme ve entropi.** *p*(*c*|*x*) = (0,6; 0,3; 0,1). *s* = 2 için yeniden normalize edilmiş *p*ˢ'yi ve iki dağılımın entropisini (nat) hesapla. IS neden *s* ile artar? **Cevap:**  *p*² = (0,36; 0,09; 0,01), toplam 0,46; *q* = (0,782609; 0,195652; 0,021739). Entropi: *H*(*p*) = 0,897946; *H*(*q*) = 0,594257 nat. Yönlendirme, *p*(*c*|*x*)'i keskinleştirir. IS = exp 𝔼 KL(*p*(*y*|*x*)‖*p*(*y*)); *p*(*y*) sabitken *p*(*y*|*x*) keskinleştikçe KL artar, KL = ln *C* − *H*(*y*|*x*) (dengeli sınıflarda *H*(*y*) = ln *C*). Bu yüzden ölçümde IS 9,505 → 9,996 (tavan 10) artar. Aynı mekanizma çeşitliliği düşürür: örnekler sınıflandırıcının emin olduğu bölgeye toplanır.
3. **Negatif etiket cebiri ve maliyet.** `ε_c = 0,5`, `ε_neg = 0,2`, *ε*ᵤ = 0,1, *γ* = 4. (a) Negatif etiketli `ε̃ = ε_neg + γ(ε_c − ε_neg)` kaçtır? (b) Sıradan CFG (*ε*ᵤ ile) kaçtır? (c) Hangi dağılımı hedefler? (d) *S* = 50 adımda CFG ve sınıflandırıcı yönlendirmesi için NFE ve ölçülen süre oranı nedir? **Cevap:**  (a) 0,2 + 4·0,3 = 1,4. (b) 0,5 + 3·(0,5 − 0,1) = 1,7 (`γε_c + (1 − γ)ε_u = 2,0 − 0,3 = 1,7`). Negatif etiketli sürüm daha küçük adım atar, çünkü `c_neg` ile *c* tahminleri birbirine daha yakındır; sıradan CFG koşulsuz tahminden uzaklaşır. (c) `p̃ ∝ p(x|c)^γ/p(x|c_neg)^(γ−1)`: *c* ile `c_neg` arasındaki olabilirlik oranını *γ* ile yükseltir. *c*neg = ∅ ise sıradan CFG gelir. (d) CFG *w* > 0: 2·50 = 100 ağ çağrısı; sınıflandırıcı yönlendirmesi: 50 ağ çağrısı artı 50 sınıflandırıcı ileri ve geri geçişi. Ölçülen süre (*N* = 2000): CFG 14,3 s, *w* = 0 7,0 s (2,04 kat); sınıflandırıcı yönlendirmesi 7,5-7,9 s.

## Konu 6: Proje: Sıfırdan DDPM ve DDIM

### Önce hatırla

Önceki derslerden dört soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 ([Ders 6.2, Konu 4](0009-ddpm-unet-egitim-ornekleme.html)): DDPM Algoritma 2'nin bir adımını yaz. *σ*ₜ² neye eşittir?

**Soru 2.** Soru 2 ([Konu 3](0012-ddim-deterministik-ornekleme.html)): *η* = 0 ne demektir? Aynı ağ neden hem DDPM hem DDIM için yeniden eğitilmeden çalışır?

**Soru 3.** Soru 3 ([Konu 5](0014-siniflandiricisiz-yonlendirme.html)): Diffusers'ta `guidance_scale = 4` iken CFG makalesindeki *w* kaçtır? *ε̃*'yı yaz.

**Soru 4.** Soru 4 ([Ders 6.1, Konu 1](0001-uretken-model-degerlendirme-olcutleri.html)): FID formülünü yaz. Örnek sayısı küçükse FID hangi yöne yanlıdır?

### Neden gerekli

Altı dersin parçaları tek tek doğrudur: ileri süreç (Ders 6.2, Konu 1), ters süreç (07), kayıp (08), U-Net (09), DDIM (12), yönlendirme (14). Bir proje bunları *birlikte* sınar. Birlikte kullanınca yeni hata türleri çıkar: iki yöntem farklı `x_T` ile karşılaştırılır, FID farklı *N* ile hesaplanır, tek koşudan "ortalama" çıkarılır, süre ölçümü paylaşılan GPU'da yapılır.

Projenin dört sorusu var:

- **Kalite.** Küçük bir U-Net, MNIST'te kısa eğitimle gerçek veriden ayırt edilemez örnekler üretir mi? Ölçüt: FID (Ders 6.1, Konu 1'in MNIST öznitelikleri) ve sınıf doğruluğu.
- **Hız.** DDIM kaç adımda DDPM-1000'e yaklaşır? Ölçüt: adım sayısına göre FID ve örnek başına süre.
- **Stokastiklik.** *η* = 1 (gürültülü) ile *η* = 0 (deterministik) hangi adım sayısında farklılaşır?
- **Yönlendirme.** *w* büyüdükçe FID ve doğruluk nasıl değişir? Örnekler eğitim görüntülerinin kopyası mı?

Çıktı bir raporun üç parçasıdır: örnek ızgarası, adım sayısına göre FID tablosu (süre sütunuyla) ve *w*'ye göre FID eğrisi. Ders sonunda bunlardan bir Medium yazısı taslağı çıkar.

### Sezgi

- **Bir ağ, çok örnekleyici.** Eğitim bir kez yapılır. Sonra örnekleyici seçilir: DDPM (1000 adım, gürültülü), DDIM (*S* adım, *η* ile gürültü payı). Ağırlık sabit olduğu için farklar yalnız örnekleyiciden gelir (Şekil 1).
- **Maliyet eğitimden örneklemeye kayar.** Eğitim 10 bin adımdır. DDPM ile 10 bin örnek ise 10 000×1000 ağ çağrısıdır. Ağ çağrısı sayısı (NFE) süreyi belirler; bu derste ölçülür ve tabloya yazılır.
- **Üç ayrı gürültü kaynağı.** (i) Eğitim tohumu: ağırlıklar. (ii) Örnekleme tohumu: `x_T` ve *η* > 0 gürültüsü. (iii) Örnek sayısı *N*: FID kestirim gürültüsü. Burada yalnız (ii) üç tohumla değişir. Standart sapma (i)'i *içermez*; rapor bunu açık yazar.
- ***η* az adımda zarar verir.** Her adımda eklenen gürültüyü sonraki adımlar temizlemelidir. Az adımda temizleme payı yoktur. DDIM makalesinin Tablo 1'inde (CIFAR-10, *S* = 10) *η* = 0 FID 13,36; *η* = 1 FID 41,07'dir. Adım arttıkça fark kapanır (*S* = 1000: 4,04 ve 4,73).
- ***w* kalite ile çeşitlilik arasında seçim yaptırır.** *w* büyüdükçe doğruluk artar, FID bir noktadan sonra bozulur (Konu 5). Projede *w* eğrisi tek bir adım sayısında (*S* = 50) ölçülür.
- **Düşük FID kopya olmadığını kanıtlamaz.** Bir model eğitim görüntülerini ezberlerse FID düşük çıkar. Denetim: her üretilen örnek için en yakın eğitim görüntüsünü bul; uzaklığı gerçek test görüntülerinin uzaklığıyla karşılaştır.

![Proje akışı: eğitim, iki örnekleyici, FID ve ezberleme denetimi](gorsel/k6-sek-01.png)

*Şekil 1. Proje akışı. Eğitim bir kez yapılır (mavi). Üç örnekleyici ailesi aynı ağırlığı ve aynı `x_T`'yi kullanır; üç ölçüm (FID, süre, ezberleme) her aileye uygulanır.*

### Matematik: adım adım

**Gösterim.** Önceki derslerle aynı: *α*ₜ = 1 − *β*ₜ, `ᾱ_t = ∏_(s≤t) α_s`, *ᾱ*₀: = 1; *x*ₜ = √(*ᾱ*ₜ) *x*₀ + √(1 − *ᾱ*ₜ) *ε* (DDPM (4)); *T* = 1000, *β*ₜ doğrusal 10⁻⁴ → 0,02 (DDPM §4). Etiket *c*, "etiket yok" belirteci ∅ (kodda sınıf 10).

![Tablo](gorsel/k6-tab-01.png)

**Dikkat: DDIM makalesinde αₜ başka şeydir.** DDIM makalesi DDPM'in *ᾱ*ₜ'sini *α*ₜ diye yazar (*α*₀ = 1). Bu derste her yerde DDPM gösterimi (*ᾱ*ₜ) kullanılır. DDIM'den alınan denklemler bu çeviriyle yazılmıştır.

#### 1. Eğitim: bir ağ, iki model (DDPM Algoritma 1 + CFG Algoritma 1)

DDPM'in basit kaybı (DDPM (14)):

![Formül: L_{\text{simple}}(\theta) = \mathbb E_{t,x_0,\epsilon}\big[\|\epsilon - \epsilon_\theta(\sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon,\ t)\|^2\big]. \tag{15.1}](gorsel/k6-form-01.png)

CFG Algoritma 1 (satır 3) tek ek adım koyar: her örnekte etiket olasılık `p_(uncond)` ile ∅'ye çevrilir. Kayıp:

![Formül: L(\theta) = \mathbb E_{(x_0,c),\,u,\,t,\,\epsilon}\big[\|\epsilon - \epsilon_\theta(x_t,\,t,\,\tilde c)\|^2\big],\qquad \tilde c = \begin{cases}\varnothing & u \lt p_{\text{uncond}}\\ c & \text{aksi halde}\end{cases},\quad u \sim U(0,1). \tag{15.2}](gorsel/k6-form-02.png)

*u* < *p*uncond örneklerinde ağ εθ(*x**t*, *t*, ∅)'yi, diğerlerinde `ε_θ (x_t, t, c)`'yi öğrenir. Beklenti iki parçaya ayrılır: (1 − *p*) 𝔼‖·‖2*c* + *p* 𝔼‖·‖2∅. Tek ağ iki modeli birlikte öğrenir. Projede `p_(uncond) = 0,1` (CFG §4.2: 0,1 ve 0,2, 0,5'ten tutarlı biçimde iyidir). Bu sayede aynı ağırlık hem DDPM/DDIM'in koşullu örneklemesinde (*w* = 0) hem de yönlendirmede (*w* > 0) kullanılır.

**Eğitim bütçesi.** Adım başına maliyet ≈ 3*F* (*F*: ileri geçiş; geri geçiş ≈ 2*F*, Ders 6.2, Konu 4). *K* adım, batch *B*: 3*KBF*. Bu derste *K* = 10 000, *B* = 128; ölçülen süre çıktıdadır. Kontrol noktaları (adım 500, 1000, 2000, 5000, 10000) EMA ağıyla küçük bir örnekle FID ölçer. Amaç eğitimi durdurmak değil, FID'in düştüğünü ve düzleştiğini görmektir (Ders 6.2, Konu 4: kayıp düz, FID düşer).

#### 2. DDPM örnekleme (Algoritma 2; (11))

Ders 6.2, Konu 2'nin sonsalı *q*(*x**t* − 1|*x**t*, *x*0) = 𝒩(μ̃*t*, β̃*t**I*) (DDPM (6)-(7)) gerçek *x*₀'ı gerektirir. *x*₀'ı `ε_θ` ile kestirip yerine koyarsak (11) çıkar:

![Formül: x_{t-1} = \frac{1}{\sqrt{\alpha_t}}\Big(x_t - \frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\,\epsilon_\theta(x_t,t)\Big) + \sigma_t z,\qquad \sigma_t^2 = \beta_t\ \text{(Algoritma 2, bu derste)}. \tag{15.3}](gorsel/k6-form-03.png)

DDPM *σ*ₜ² = *β*ₜ ve *σ*ₜ² = *β̃*ₜ seçimlerinin ikisinin de benzer sonuç verdiğini söyler (§3.2). Kod *β*ₜ'yi kullanır, çünkü Algoritma 2 böyle yazılmıştır. *t* = 500'de *σ*ₜ = 0,100200 (*β*ₜ) ve √(*β̃*ₜ) = 0,100157 (elle örnek, bölüm 5). Adım sayısı 1000 iken fark küçüktür; adım azalınca büyür (bölüm 3).

#### 3. DDIM: *σ* ailesi ve *η* (DDIM (7), (12), (16); Lemma 1)

DDIM makalesi ters koşullu dağılımı, *q*σ(*x**t*|*x*0) = 𝒩(√(ᾱ*t*)*x*0, (1 − ᾱ*t*)*I*) marjinalini koruyacak biçimde tanımlar (DDIM (7)):

![Formül: q_\sigma(x_{t-1}|x_t,x_0) = \mathcal N\Big(\sqrt{\bar\alpha_{t-1}}\,x_0 + \sqrt{1-\bar\alpha_{t-1}-\sigma_t^2}\ \frac{x_t - \sqrt{\bar\alpha_t}\,x_0}{\sqrt{1-\bar\alpha_t}},\ \sigma_t^2 I\Big). \tag{15.4}](gorsel/k6-form-04.png)

**Marjinal korunur (Lemma 1, elle kanıt).** *x**t*|*x*0 ∼ 𝒩(√(ᾱ*t*)*x*0, (1 − ᾱ*t*)*I*) olsun. (15.4)'te (*x**t* − √(ᾱ*t*)*x*0)/(√(1 − ᾱ*t*)) = ε ∼ 𝒩(0, *I*). Böylece *x*ₜ₋₁ = √(*ᾱ*ₜ₋₁)*x*₀ + √(1 − *ᾱ*ₜ₋₁ − *σ*ₜ²) *ε* + *σ*ₜ*z*, *ε*, *z* bağımsız. Ortalama √(*ᾱ*ₜ₋₁)*x*₀; kovaryans (1 − *ᾱ*ₜ₋₁ − *σ*ₜ²) + *σ*ₜ² = 1 − *ᾱ*ₜ₋₁. Bu, *q*(*x*ₜ₋₁|*x*₀)'ın tam kendisidir. *σ*ₜ serbesttir (*σ*ₜ² ≤ 1 − *ᾱ*ₜ₋₁ olmak koşuluyla).

**Örnekleyici (DDIM (12)).** *x*₀'ı `x̂_0 = (x_t − √(1 − ᾱ_t) ε_θ)/√(ᾱ_t)` ile kestir. Bu durumda `(x_t − √(ᾱ_t)x̂_0)/(√(1 − ᾱ_t)) = ε_θ (x_t)` olur ve (15.4)'ün ortalaması:

![Formül: x_{t-1} = \sqrt{\bar\alpha_{t-1}}\ \underbrace{\frac{x_t - \sqrt{1-\bar\alpha_t}\,\epsilon_\theta(x_t)}{\sqrt{\bar\alpha_t}}}_{\hat x_0} + \sqrt{1-\bar\alpha_{t-1}-\sigma_t^2}\ \epsilon_\theta(x_t) + \sigma_t z. \tag{15.5}](gorsel/k6-form-05.png)

*σ*ₜ'yi tek sayıyla (*η*) ayarlamak için DDIM (16):

![Formül: \sigma_t(\eta) = \eta\,\sqrt{\frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}}\ \sqrt{1-\frac{\bar\alpha_t}{\bar\alpha_{t-1}}}. \tag{15.6}](gorsel/k6-form-06.png)

*η* = 0: *σ*ₜ = 0, güncelleme deterministik. *η* = 1: *σ*ₜ² = ((1 − *ᾱ*ₜ₋₁)/(1 − *ᾱ*ₜ)) *β*ₜ = *β̃*ₜ (*β*ₜ = 1 − *ᾱ*ₜ/*ᾱ*ₜ₋₁). Bu, DDPM sonsalının varyansıdır (DDPM (7)).

***η* = 1 DDPM sonsalının ta kendisidir (elle kanıt).** *σ*ₜ² = *β̃*ₜ için kök içi:

![Formül: 1-\bar\alpha_{t-1}-\tilde\beta_t = (1-\bar\alpha_{t-1})\Big(1 - \frac{\beta_t}{1-\bar\alpha_t}\Big) = (1-\bar\alpha_{t-1})\,\frac{1-\bar\alpha_t-\beta_t}{1-\bar\alpha_t}.](gorsel/k6-form-07.png)

1 − *ᾱ*ₜ − *β*ₜ = 1 − *ᾱ*ₜ₋₁*α*ₜ − 1 + *α*ₜ = *α*ₜ(1 − *ᾱ*ₜ₋₁). Dolayısıyla 1 − *ᾱ*ₜ₋₁ − *β̃*ₜ = *α*ₜ(1 − *ᾱ*ₜ₋₁)²/(1 − *ᾱ*ₜ) ve √· = √(*α*ₜ)(1 − *ᾱ*ₜ₋₁)/√(1 − *ᾱ*ₜ). (15.4)'te *x*ₜ'nin katsayısı √(1 − *ᾱ*ₜ₋₁ − *σ*ₜ²)/√(1 − *ᾱ*ₜ) = √(*α*ₜ)(1 − *ᾱ*ₜ₋₁)/(1 − *ᾱ*ₜ) olur; bu DDPM (6)'daki *x*ₜ katsayısıdır. *x*₀ katsayısı √(*ᾱ*ₜ₋₁) − √(*α*ₜ)(1 − *ᾱ*ₜ₋₁)√(*ᾱ*ₜ)/(1 − *ᾱ*ₜ); √(*ᾱ*ₜ) = √(*α*ₜ)√(*ᾱ*ₜ₋₁) ile √(*ᾱ*ₜ₋₁)[1 − *α*ₜ(1 − *ᾱ*ₜ₋₁)/(1 − *ᾱ*ₜ)] = √(*ᾱ*ₜ₋₁) *β*ₜ/(1 − *ᾱ*ₜ) (çünkü 1 − *ᾱ*ₜ − *α*ₜ + *α*ₜ*ᾱ*ₜ₋₁ = 1 − *α*ₜ = *β*ₜ). Bu da DDPM (6)'nın *x*₀ katsayısıdır. Kod bu eşitliği *t* = 2, …, 1000 için sayısal denetler (elle örnek 2).

**DDPM-1000 ile *η* = 1, *S* = 1000 aynı değildir.** Algoritma 2'de *σ*ₜ² = *β*ₜ (> *β̃*ₜ); *η* = 1 iken *β̃*ₜ. DDIM makalesi *β*ₜ seçimini *σ̂* ile gösterir: `σ̂_(τ_i) = √(1 − ᾱ_(τ_i)/ᾱ_(τ_(i−1)))`. Makalenin Tablo 1'inde (CIFAR-10) *S* = 10: *η* = 1 için 41,07; *σ̂* için 367,43. *S* = 1000: 4,73 ve 3,17. Yani *σ̂* uzun dizide iyi, kısa dizide çok kötüdür. Bu projede DDPM satırı *σ̂* (*β*ₜ) ile *S* = 1000'dir.

#### 4. Alt dizi ve son adım (DDIM §4.2, Ek C.1)

*S* adımlı örnekleme için `τ_1 < … < τ_S` alt dizisi seçilir: *τ*ᵢ = *i* *T*/*S* (doğrusal). Güncelleme (15.5) *t* = *τ*ᵢ, *t* − 1 → *τ*ᵢ₋₁ olarak yazılır; *ᾱ*ₜ₋₁ yerine `ᾱ_(τ_(i−1))`, (15.6)'da da aynısı. İlk adım `τ_S = T = 1000` (saf gürültü), son adım *τ*₀ = 0 ile *ᾱ*₀ = 1. Son adımda 1 − *ᾱ*₀ = 0 olduğundan (15.6) *σ* = 0 verir: son adım her *η* için gürültüsüzdür ve *x*₀ = *x̂*₀ olur. Kodda *S* = 10 için *t* ∈ {1000, 900, …, 100} ve son adım *t*′ = 0.

#### 5. Yönlendirmeli adım (CFG (6)) ve ağ çağrısı sayısı

DDIM (15.5) yalnız `ε_θ`'yı kullanır. Yönlendirme `ε_θ` yerine ε̃ = (1 + *w*)εθ(*x**t*, *c*) − *w* εθ(*x**t*, ∅) koyar (CFG Algoritma 2 satır 3-4; "örnekleme adımı DDIM ile değiştirilebilir"). *x̂*₀ ve yön terimi *ε̃*'dan hesaplanır. İki çağrı tek birleşik geçişte yapılır (Konu 5). Ağ çağrısı sayısı (NFE) örnek başına:

![Formül: \mathrm{NFE} = S \times (1 + [w \gt 0]). \tag{15.7}](gorsel/k6-form-08.png)

DDPM-1000: 1000. DDIM *S* = 50, *w* = 0: 50. *w* > 0: 100. Süre: `t_(örnek) = NFE×t_NFE`; `t_NFE` bir ağ çağrısının örnek başına süresidir ve bu makinede ölçülür (U-Net, bf16, batch 2000).

#### 6. FID, örnek sayısı ve üç tohum (Heusel ve ark. (6))

FID, iki Gauss'un Fréchet uzaklığıdır: `‖μ_1 − μ_2‖^2 + Tr(Σ_1 + Σ_2 − 2(Σ_1 Σ_2)^(1/2))`. Burada öznitelikler Ders 6.1, Konu 1'in MNIST sınıflandırıcısının 128 boyutlu gizli katmanıdır; bu yüzden değerler Inception FID'iyle karşılaştırılamaz. Referans (*μ*₂, Σ₂): 60 bin eğitim görüntüsü. (*μ*₁, Σ₁): üretilen 10 bin örnek (Σ̂, *N* − 1 paydalı).

Her *η* ve *S* için üç tohum (*s* = 0, 1, 2) çalıştırılır. Tohum *s*, `x_T`'yi ve *η* > 0 gürültüsünü belirler. Raporlanan: *f̄* = (1/3) Σₛ *f*ₛ ve örneklem std'si `s_f = √((1/(3 − 1)) Σ_s (f_s − f̄)^2)` (*N* − 1 paydası). Standart hata `s_f/√3` ortalamanın belirsizliğidir; std tek koşunun yayılımıdır. Üç tohumla std'nin kendisi de kabadır (iki serbestlik derecesi).

**Adil karşılaştırma kuralı.** Aynı `x_T` (tohum *s* için sabit), aynı etiketler (*i* mod 10, sınıf dengeli), aynı *N*, aynı sınıflandırıcı, aynı referans. Farklı *N*'deki FID'ler (10 bin ve 5 bin) birbiriyle karşılaştırılmaz; her biri kendi gerçek-veri tabanıyla okunur.

#### 7. Ezberleme denetimi: en yakın eğitim örneği

Üretilen *x̂* için `d(x̂) = min_i‖x̂ − x_(eğitim)^((i))‖_2` (piksel uzayı, [−1, 1] ölçeği, 784 boyut). Tek başına anlamsızdır; iki referans gerekir. (a) *Yeni ama gerçek*: test görüntülerinin eğitime uzaklığı. Model genelliyorsa *d*(*x̂*) bu dağılıma benzer. (b) *Kopya*: eğitim görüntülerine küçük gürültü (𝒩(0, 0,05²)) eklenmiş hâli; uzaklığı beklenti olarak 0,05√(784) = 1,4 civarındadır. Ezberleyen model (b)'ye benzer, genelleyen model (a)'ya. Piksel uzaklığı yapısal benzerliği kaçırabilir (kaydırılmış bir rakam uzak görünür); bu bir alt sınırdır, kanıt değildir.

#### 8. Yapılandırma kaydı ve tohum (Aşama 3, Ders 6.7)

Her koşu için: bütün hiperparametreler, model tohumu, veri akışı tohumu, örnekleme tohumları, kütüphane sürümleri, cihaz adı ve betiğin özeti tek bir JSON dosyasına yazılır (`0015_yapi.json`). `tohum_sabitle` Python, NumPy ve PyTorch üreteçlerini sabitler. Eğitim akışı ve örnekleme gürültüsü ayrı `torch.Generator` nesneleriyle yürütülür: bir işin sonucu başka işlerin sırasına bağlı değildir ve değerlendirme işi yarıda kesilse bile aynı sayıları verir. GPU'da toplamanın sırası değişebileceğinden bit düzeyinde tekrar garanti edilmez (Ders 6.7); bu derste istatistiksel tekrar hedeflenir.

### Elle örnek

Her sayı kodun bölüm 1'inde yeniden hesaplanır (çıktıda "1. Elle örnekler"). Ara değerler yuvarlanmıştır; son hane farkı yuvarlamadandır.

#### 1. Bir DDIM adımı, *η* = 0, 0,5, 1

*ᾱ*ₜ = 0,5, *ᾱ*ₜ₋₁ = 0,8, *x*ₜ = 1, `ε_θ = 0,4`, *z* = 0,5 (Konu 3 ile aynı ikili).

![Türetme kartı: 1. Bir DDIM adımı, η = 0, 0,5, 1](gorsel/k6-tur-01.png)

*Türetme kartı: Bir DDIM adımı, η = 0, 0,5, 1 (adımlar numaralı).*

Yorum: *η* büyüdükçe yön terimi (ağın tahmini) 0,178885 → 0,161245 → 0,089443 küçülür, rastgele terim 0 → 0,096825 → 0,193649 büyür. İki terimin kareler toplamı sabittir: *σ*² + (1 − *ᾱ*ₜ₋₁ − *σ*²) = 0,2 (Lemma 1: *q*(*x*ₜ₋₁|*x*₀) varyansı korunur).

#### 2. *η* = 1 ile DDPM sonsalı; *β*ₜ ile *β̃*ₜ

Sayısal denetim: *t* = 2, …, 1000 için DDIM (15.5)'in *x*₀ ve *x*ₜ katsayıları *η* = 1'de DDPM (6)'nın katsayılarıyla karşılaştırıldı. En büyük mutlak fark 1,50×10⁻¹³ (float64 yuvarlama). Matematik bölüm 3'ün cebiri sayıyla doğrulandı.

*t* = 500: *β*ₜ = 0,010040; √(*β*ₜ) = 0,100200; √(*β̃*ₜ) = 0,100157 (oran 1,000433). *t* = 2: √(*β*₂) = 0,010951; √(*β̃*₂) = 0,007385 (oran 1,48). Ortada fark yok denecek kadar küçük; takvimin başında oran 1,5'e çıkar. 1000 adımda ikisi benzer sonuç verir; 10 adımda *τ* aralıkları büyük olduğundan fark büyür (DDIM Tablo 1: *η* = 1 için 41,07, *σ̂* için 367,43; *S* = 10).

#### 3. Alt dizi, NFE ve süre

![Türetme kartı: 3. Alt dizi, NFE ve süre](gorsel/k6-tur-02.png)

*Türetme kartı: Alt dizi, NFE ve süre (adımlar numaralı).*

#### 4. CFG birleşimi

`ε_c = 0,25`, *ε*ᵤ = 0,05, *w* = 3: `(1 + w)ε_c − wε_u = 4·0,25 − 3·0,05 = 0,85`. Eşdeğer yazım `ε_c + w(ε_c − ε_u) = 0,25 + 3·0,20 = 0,85`. Diffusers `guidance_scale` = 4.

#### 5. FID, tek boyutlu

𝒩(0, 1) ve 𝒩(1, 4): ‖*μ*₁ − *μ*₂‖² = 1. İz terimi: 1 + 4 − 2√(1·4) = 1. FID = 2. Kod aynı formülü 1×1 matrisle çalıştırır ve 2,000000 verir.

#### 6. Üç tohum: ortalama ve standart sapma

Üç FID: 3,0; 3,4; 3,2. Ortalama 3,2. Sapmalar −0,2; 0,2; 0; kareler toplamı 0,08. *N* − 1 paydalı: *s* = √(0,08/2) = 0,2. *N* paydalı: √(0,08/3) = 0,163299. Raporda *N* − 1 kullanılır.

#### 7. En yakın komşu

Üretilen nokta (2, 3); eğitim noktaları (0, 0), (3, 4), (6, 0). Uzaklıklar: √(13) = 3,605551; √2 = 1,414214; √(25) = 5. En yakın komşu 2. nokta, uzaklık 1,414214. Gerçekte 784 boyutlu piksel vektörleri ve 60 bin eğitim noktası vardır; hesap aynıdır (`torch.cdist`).

### Kod

Dosya: `asama-6/kod/0015_ddpm_ddim_proje.py`. Ders 6.2, Konu 4'teki U-Net, takvim, EMA, sınıflandırıcı ve FID, `0009_ddpm_unet.py`'den içe aktarılır (`d9.UNet`, `d9.takvim`, `d9.ema_guncelle`, `d9.Siniflandirici`, `d9.fid_hesapla`); yeniden yazılmadı. Ders 6.1, Konu 1'in MNIST sınıflandırıcısının ağırlığı ve eğitim kümesi istatistikleri `0001_mnist_siniflandirici.pt`'den gelir. Yeni olan: eğitim döngüsü, tek bir DDIM/DDPM örnekleyici, iş listesi, rapor ve ezberleme denetimi.

**Düzen.** Betik üç aşamadır; her aşama tek GPU çalıştırmasıdır ve 10 dakikayı geçmez.

- `egit`: elle örnekler (CPU, float64), sıfırdan eğitim, kontrol noktalarında FID, yapılandırma kaydı.
- `degerlendir`: iş listesi (DDIM *η* ∈ {0, 1}, *S* ∈ {10, 20, 50, 100}, 3 tohum; *w* taraması; DDPM-1000). Biten iş atlanır. Bütçe (420 s) dolunca durur ve `KALAN: k` yazar; `KALAN: 0` olana kadar yeniden çalıştırılır. DDPM işi 2000'lik parçalarla ilerler ve parça arasında diske yazar.
- `rapor`: tablolar, ezberleme denetimi, dört şekil (`0015_ornek_izgarasi.png`, `0015_fid_adim_w.png`, `0015_ezber.png`, `0015_egitim.png`).

**Seçimler.**

- **Sıfırdan, ince ayar değil.** Konu 5 koşullu ağı Ders 6.2, Konu 4 ağırlıklarından başlatmıştı. Burada `UNet(sinif_sayisi=10)` rastgele ilklenir (tohum 0). 3 829 185 parametre; Ders 6.2, Konu 4 ağından fark yalnız etiket gömmesidir (11×256). Çıkış katmanı sıfır başlatılır (Ders 6.2, Konu 4), bu yüzden eğitimin başında `ε_θ = 0`.
- **Eğitim.** Adam, *B* = 128, 10 000 adım, öğrenme oranı 3×10⁻⁴ (200 adımda doğrusal ısınma), gradyan normu 1,0'a kırpılır, bf16 autocast. EMA *γ* = min(0,999, (1 + *n*)/(10 + *n*)): ilk adımlarda ısınır, sonra 0,999 olur. Örnekleme EMA ağırlığıyla yapılır (Ders 6.2, Konu 4: ham ağırlık daha kötüdür). `p_(uncond) = 0,1`.
- **Tek örnekleyici fonksiyonu.** `ddim_ornekle(model, y, xT, S, eta, w, ...)` bütün DDIM satırlarını ve *w* taramasını üretir; (15.5), (15.6) ve (15.7)'nin kodudur. `ddpm_ornekle` Algoritma 2'dir (*σ*ₜ² = *β*ₜ). *w* > 0 iken iki çağrı tek birleşik geçişte yapılır.
- **Adil karşılaştırma.** Tohum *s* için `x_T` bir kez üretilir (`xT_uret`) ve bütün *S*, *η*, *w* için aynıdır. *η* > 0 gürültüsü ayrı üretecekten gelir (`gurultu_ureteci`; tohum ve parça numarasına bağlı). Etiketler *i* mod 10: her sınıftan eşit sayıda.
- **Ölçüler.** FID: Ders 6.1, Konu 1 öznitelikleri, referans 60 bin eğitim görüntüsü; *N* = 10 000 (*w* taramasında *N* = 5000). Doğruluk: Ders 6.1, Konu 1 sınıflandırıcısının argmax'ı istenen etiketle aynı mı. "Güven": ortalama en büyük olasılık. |*x*| > 1,1 oranı: veri aralığı dışına taşan piksel payı. `fid_hesapla` `scipy.linalg.sqrtm` kullanır; kovaryans tekil olabildiği için `LinAlgWarning` verir (çıktının başında görünür). Gerçek kısım alınır (Ders 6.1, Konu 1). Sanal kısmın büyüklüğü bu betikte ayrıca raporlanmaz.
- **Süre.** Her parça `torch.cuda.synchronize()` ile sarılır; örnek başına süre yalnız örnekleme süresidir (FID hariç). Tabloda üç tohumun *ortancası* verilir: ilk iş cuDNN ayarını içerir ve ortalamayı şişirir. GPU, başka işlerle paylaşılır; mutlak değerler gürültülüdür, oranlar daha güvenilirdir.
- **Ezberleme.** `torch.cdist` ile 1000 üretilen örnekten 60 bin eğitim görüntüsüne uzaklık; test (1000) ve gürültülü kopya (1000) referansları.

Çalıştırma: `python araclar/gpu_calistir.py asama-5/.venv-gpu/Scripts/python.exe -X utf8 asama-6/kod/0015_ddpm_ddim_proje.py egit`, sonra `... degerlendir` (`KALAN: 0` olana kadar), sonra `... rapor`. Çıktı tek dosyada birikir (`cikti/0015_cikti.txt`); aşağıdaki çıktı bu dosyanın birebir kopyasıdır.

#### Tam betik

```
"""Ders 0015 — Proje: sıfırdan DDPM ve DDIM (MNIST).

Tek betik, üç aşama. Her aşama tek GPU çalıştırmasıdır (en çok 10 dk); sonuçlar
cikti/0015_sonuc.json içinde birikir, ağırlıklar cikti/0015_model.pt içindedir.

  egit           Elle örnekler (CPU) + etiket koşullu U-Net'i sıfırdan eğit (CFG Algoritma 1,
                 p_uncond = 0,1) + kontrol noktalarında FID + yapılandırma kaydı.
  degerlendir    İş listesi: DDIM (eta = 0 ve 1; S = 10, 20, 50, 100; 3 tohum), w taraması,
                 DDPM 1000 adım. Biten işi atlar, bütçe (varsayılan 420 s) dolunca durur;
                 "KALAN: 0" olana kadar yeniden çalıştırılır. DDPM işi 2000'lik parçalarla sürer.
  rapor          Özet tablolar, ezberleme denetimi, şekiller (CPU/GPU, kısa).

Çalıştırma (GPU kuralı, asama-6/kaynaklar/ortak.md):
  python araclar/gpu_calistir.py asama-5/.venv-gpu/Scripts/python.exe -X utf8 asama-6/kod/0015_ddpm_ddim_proje.py egit
  python araclar/gpu_calistir.py asama-5/.venv-gpu/Scripts/python.exe -X utf8 asama-6/kod/0015_ddpm_ddim_proje.py degerlendir
  (KALAN: 0 olana kadar yinele)
  python araclar/gpu_calistir.py asama-5/.venv-gpu/Scripts/python.exe -X utf8 asama-6/kod/0015_ddpm_ddim_proje.py rapor

Ders 0009'daki U-Net, takvim, EMA, sınıflandırıcı ve FID içe aktarılır (yeniden yazılmadı).
"""
import copy
import hashlib
import importlib.util
import json
import math
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
VERI = KOK.parent / "veri"
CIKTI.mkdir(exist_ok=True)
MODEL = CIKTI / "0015_model.pt"
SONUC = CIKTI / "0015_sonuc.json"
YAPI_DOSYA = CIKTI / "0015_yapi.json"
ORNEK_NPZ = CIKTI / "0015_ornekler.npz"
DDPM_KISMI = CIKTI / "0015_ddpm_kismi.npy"
DDPM_SURE = CIKTI / "0015_ddpm_kismi_sure.json"
T0 = time.time()

spec = importlib.util.spec_from_file_location("d9", KOK / "0009_ddpm_unet.py")
d9 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(d9)                                  # Ders 0009: takvim, UNet, EMA, FID, sınıflandırıcı

# ---------------------------------------------------------------- yapılandırma (tek yerde)
NULL = 10                                                    # "etiket yok" belirteci (CFG's null)
YAPI = dict(
    T=1000, beta_1=1e-4, beta_T=0.02,                        # DDPM §4 doğrusal takvim
    ayar=dict(kanallar=(32, 64, 128), d_sin=64, d_zaman=256, blok=2, dikkat_seviye=(2,), dropout=0.0,
              sinif_sayisi=10),
    adim=10000, batch=128, lr=3e-4, isinma=200, klip=1.0, ema=0.999, p_uncond=0.1,
    kontrol=[500, 1000, 2000, 5000, 10000],
    tohum_model=0, tohum_veri=0,                             # model ilkleme ve eğitim akışı
    tohum_ornek=[0, 1, 2],                                   # örnekleme tohumları (x_T ve gürültü)
    N_FID=10000, N_TARAMA=5000, B_ORNEK=2000, B_DDPM=2000,
    S_LISTE=[10, 20, 50, 100], W_LISTE=[0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0],
)
T = YAPI["T"]


def baslik(s):
    print("\n" + "=" * 70 + f"\n{s}\n" + "=" * 70, flush=True)


def tohum_sabitle(s):
    """Aşama 3, Ders 0030: bütün rastgelelik kaynakları."""
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def sonuc_oku():
    return json.loads(SONUC.read_text(encoding="utf-8")) if SONUC.exists() else {}


def sonuc_yaz(s):
    SONUC.write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")


def cihaz_kur():
    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    print(f"torch {torch.__version__}, cihaz {cihaz}, {torch.cuda.get_device_name(0) if cihaz == 'cuda' else ''}")
    return cihaz


def takvim_listeleri():
    beta, alfa, abar = d9.takvim(T, YAPI["beta_1"], YAPI["beta_T"])      # float64, indis 0 <-> t = 1
    return beta, alfa, abar


# ================================================================ 1. elle örnekler (CPU, float64)
def elle():
    baslik("1. Elle örnekler (CPU, float64)")
    beta, alfa, abar = takvim_listeleri()
    ab = abar.tolist()
    # --- DDIM adımı: abar_t = 0,5, abar_(t-1) = 0,8, x_t = 1, eps = 0,4 (Ders 0012'nin ikilisi)
    at, ap, xt, e, z = 0.5, 0.8, 1.0, 0.4, 0.5
    x0 = (xt - math.sqrt(1 - at) * e) / math.sqrt(at)
    print(f"DDIM adımı: abar_t = {at}, abar_(t-1) = {ap}, x_t = {xt}, eps = {e}, z = {z}")
    print(f"x0 kestirimi = (x_t - sqrt(1 - abar_t) eps) / sqrt(abar_t) = {x0:.6f}")
    for eta in (0.0, 0.5, 1.0):
        sig = eta * math.sqrt((1 - ap) / (1 - at)) * math.sqrt(1 - at / ap)
        yon = math.sqrt(1 - ap - sig ** 2)
        xs = math.sqrt(ap) * x0 + yon * e + sig * z
        print(f"eta = {eta}: sigma = {sig:.6f}, sigma^2 = {sig ** 2:.6f}, sqrt(1 - abar_(t-1) - sigma^2) = {yon:.6f}; "
              f"terimler: {math.sqrt(ap) * x0:.6f} + {yon * e:.6f} + {sig * z:.6f} = x_(t-1) = {xs:.6f}")
    # --- eta = 1 -> DDPM sonsalı (DDPM (6)-(7)); bütün t için katsayı denetimi
    fark = 0.0
    for t in range(2, T + 1):
        a_t, a_p, b = ab[t - 1], ab[t - 2], beta[t - 1].item()
        al = 1 - b
        sig2 = (1 - a_p) / (1 - a_t) * b                      # eta = 1: sigma^2 = beta~_t  ((16) ve (7))
        c_x0 = math.sqrt(a_p) - math.sqrt(1 - a_p - sig2) * math.sqrt(a_t) / math.sqrt(1 - a_t)   # DDIM (12), x0 payı
        c_xt = math.sqrt(1 - a_p - sig2) / math.sqrt(1 - a_t)                                      # DDIM (12), x_t payı
        d_x0 = math.sqrt(a_p) * b / (1 - a_t)                 # DDPM (6)
        d_xt = math.sqrt(al) * (1 - a_p) / (1 - a_t)
        fark = max(fark, abs(c_x0 - d_x0), abs(c_xt - d_xt))
    print(f"eta = 1: DDIM (12) ortalama katsayıları = DDPM sonsalı (6); t = 2..{T} için en büyük |fark| = {fark:.2e}")
    b = beta[T // 2 - 1].item()
    print(f"t = {T // 2}: beta_t = {b:.6f}; DDPM Alg. 2 gürültü std sqrt(beta_t) = {math.sqrt(b):.6f}; "
          f"sonsal std sqrt(beta~_t) = {math.sqrt((1 - ab[T // 2 - 2]) / (1 - ab[T // 2 - 1]) * b):.6f}")
    # --- zaman alt dizisi
    for S in (10, 50):
        ts = list(range(T, 0, -T // S))
        print(f"S = {S}: adım boyu {T // S}, t dizisi {ts[:3]} ... {ts[-2:]}, uzunluk {len(ts)}, son adım t' = 0 (abar_0 = 1)")
    print(f"abar_1000 = {ab[999]:.4e}, abar_900 = {ab[899]:.4e}, abar_100 = {ab[99]:.6f}, abar_1 = {ab[0]:.6f}")
    # --- CFG birleşimi
    ec, eu, w = 0.25, 0.05, 3.0
    print(f"CFG: eps_c = {ec}, eps_u = {eu}, w = {w:g}: (1 + w) eps_c - w eps_u = {(1 + w) * ec - w * eu:.6f}; "
          f"eps_c + w (eps_c - eps_u) = {ec + w * (ec - eu):.6f}; Diffusers guidance_scale = {1 + w:g}")
    # --- NFE ve süre
    for ad, S, kat in (("DDIM S=10", 10, 1), ("DDIM S=50", 50, 1), ("DDIM S=50 + CFG", 50, 2), ("DDPM", 1000, 1)):
        print(f"NFE {ad:<18}: {S} adım x {kat} ağ çağrısı = {S * kat} çağrı/örnek; 10 000 örnek = {S * kat * 10000 / 1e6:.2f} M ağ çağrısı")
    # --- FID, tek boyutlu elle: N(0, 1) ve N(1, 4)
    fid1 = d9.fid_hesapla(np.array([0.0]), np.array([[1.0]]), np.array([1.0]), np.array([[4.0]]))
    print(f"FID (1 boyut) N(0, 1) ve N(1, 4): |mu1 - mu2|^2 = 1, Tr(S1 + S2 - 2 (S1 S2)^(1/2)) = 1 + 4 - 2 sqrt(4) = 1; FID = {fid1:.6f}")
    # --- üç tohum ortalaması ve standart sapması
    f3 = np.array([3.0, 3.4, 3.2])
    print(f"üç tohum FID {f3.tolist()}: ortalama {f3.mean():.6f}, std (ddof = 1) {f3.std(ddof=1):.6f}, std (ddof = 0) {f3.std():.6f}")
    # --- en yakın komşu (ezberleme denetimi)
    tr = np.array([[0.0, 0.0], [3.0, 4.0], [6.0, 0.0]])
    g = np.array([2.0, 3.0])
    d = np.sqrt(((tr - g) ** 2).sum(1))
    print(f"en yakın komşu: örnek {g.tolist()}, eğitim noktaları {tr.tolist()}: uzaklıklar {np.round(d, 6).tolist()}, "
          f"en yakın indis {int(d.argmin())}, uzaklık {d.min():.6f}")
    # --- adım başına süre ve toplam süre
    print(f"süre modeli: örnek başına süre = adım sayısı x NFE x t_NFE; t_NFE = 62 mikrosaniye ise S=50, w=0: "
          f"{50 * 62e-3:.2f} ms, DDPM 1000: {1000 * 62e-3:.1f} ms")
    # --- alıştırma ve sınav sayıları
    def ddim_adim(at, ap, xt, e, eta, z):
        x0h = (xt - math.sqrt(1 - at) * e) / math.sqrt(at)
        sg = eta * math.sqrt((1 - ap) / (1 - at)) * math.sqrt(1 - at / ap)
        yn = math.sqrt(max(1 - ap - sg ** 2, 0.0))
        return x0h, sg, yn, math.sqrt(ap) * x0h + yn * e + sg * z
    for eta in (0.0, 1.0):
        x0h, sg, yn, xs = ddim_adim(0.36, 0.64, 0.5, -0.2, eta, -1.0)
        print(f"alıştırma 1: abar_t = 0,36, abar_(t-1) = 0,64, x_t = 0,5, eps = -0,2, z = -1, eta = {eta:g}: x0 kestirimi {x0h:.6f}, "
              f"sigma {sg:.6f}, sigma^2 {sg ** 2:.6f}, yön katsayısı {yn:.6f}, x_(t-1) = {xs:.6f}")
    print(f"alıştırma 2: t_NFE = 62 us, 10000 örnek: DDIM S=20 w=3 -> {20 * 2 * 10000} çağrı, {20 * 2 * 10000 * 62e-6:.2f} s; "
          f"DDPM 1000 w=0 -> {1000 * 10000} çağrı, {1000 * 10000 * 62e-6:.1f} s; oran {1000 * 10000 / (20 * 2 * 10000):.1f}")
    f2 = d9.fid_hesapla(np.array([1.0]), np.array([[1.0]]), np.array([3.0]), np.array([[9.0]]))
    print(f"alıştırma 3: FID (1 boyut) N(1, 1) ve N(3, 9): |mu1 - mu2|^2 = 4, 1 + 9 - 2 sqrt(9) = 4; FID = {f2:.6f}")
    print(f"sınav 1: abar_t = 0,36, abar_(t-1) = 0,64, eta = 1: ilk çarpan (1 - abar_(t-1))/(1 - abar_t) = {0.36 / 0.64:.6f}, "
          f"ikinci çarpan 1 - abar_t/abar_(t-1) = {1 - 0.36 / 0.64:.6f}, sigma^2 = {0.36 / 0.64 * (1 - 0.36 / 0.64):.6f}, "
          f"sigma = {math.sqrt(0.36 / 0.64 * (1 - 0.36 / 0.64)):.6f}")
    print(f"sınav 2: S = 20, w = 2, 10000 örnek: {20 * 2 * 10000} ağ çağrısı (CFG'siz {20 * 10000})")
    print(f"sınav 3: eps_c = 0,6, eps_u = 0,2, w = 1,5: (1 + w) eps_c - w eps_u = {2.5 * 0.6 - 1.5 * 0.2:.6f}; "
          f"yanlışlar: {2.5 * 0.6:.6f} (eps_u terimi yok), {1.5 * 0.6:.6f}, {2.5 * 0.6 + 1.5 * 0.2:.6f} (işaret hatası)")
    f5 = np.array([5.0, 5.4, 5.8])
    print(f"sınav 4: FID {f5.tolist()}: ortalama {f5.mean():.6f}, std (ddof = 1) {f5.std(ddof=1):.6f}, std (ddof = 0) {f5.std():.6f}, "
          f"varyans {f5.var(ddof=1):.6f}, standart hata {f5.std(ddof=1) / math.sqrt(3):.6f}")
    print(f"sınav 5: DDPM sigma_t (t = 500) = {math.sqrt(beta[499].item()):.6f}; DDIM eta = 1 sigma = "
          f"{math.sqrt((1 - ab[498]) / (1 - ab[499]) * beta[499].item()):.6f}; oran {math.sqrt(beta[499].item()) / math.sqrt((1 - ab[498]) / (1 - ab[499]) * beta[499].item()):.6f}; "
          f"t = 2: {math.sqrt(beta[1].item()):.6f} ve {math.sqrt((1 - ab[0]) / (1 - ab[1]) * beta[1].item()):.6f}")


# ================================================================ ortak: veri, ölçü, örnekleyici
def veri_yukle(cihaz):
    import torchvision
    tv = torchvision.datasets.MNIST(root=str(VERI), train=True, download=True)
    tt = torchvision.datasets.MNIST(root=str(VERI), train=False, download=True)
    X = (tv.data.float() / 255 * 2 - 1).unsqueeze(1).to(cihaz)
    Y = tv.targets.to(cihaz)
    Xte = (tt.data.float() / 255 * 2 - 1).unsqueeze(1).to(cihaz)
    Yte = tt.targets.to(cihaz)
    return X, Y, Xte, Yte


def siniflandirici_yukle(cihaz):
    sk = torch.load(d9.SINIFLANDIRICI, map_location=cihaz, weights_only=False)
    sinif = d9.Siniflandirici().to(cihaz)
    sinif.load_state_dict(sk["durum"])
    sinif.eval()
    return sinif, sk["mu_egitim"], sk["sigma_egitim"]


@torch.no_grad()
def olc(x, y, sinif, mu_ref, S_ref):
    """FID (Ders 0001 öznitelikleri, eğitim kümesi referansı), sınıf doğruluğu, ortalama güven."""
    x01 = ((x.clamp(-1, 1) + 1) / 2).float()
    oz, lg = [], []
    for i in range(0, len(x01), 2000):
        p = x01[i:i + 2000]
        oz.append(sinif.oznitelik(p).double().cpu())
        lg.append(sinif(p).double().cpu())
    oz = torch.cat(oz).numpy()
    lg = torch.cat(lg)
    fid = d9.fid_hesapla(oz.mean(0), np.cov(oz, rowvar=False), mu_ref, S_ref)
    pr = F.softmax(lg, 1)
    return dict(fid=fid, dogru=(pr.argmax(1) == y.cpu()).double().mean().item(), guven=pr.max(1).values.mean().item())


@torch.no_grad()
def eps_ag(model, x, t, y, cihaz):
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(cihaz == "cuda")):
        return model(x, t, y).float()


@torch.no_grad()
def eps_yonlendirilmis(model, x, tt, y, w, cihaz):
    """CFG (2207.12598 (6)): (1 + w) eps_c - w eps_u; iki çağrı tek birleşik geçişte. w = 0: yalnız koşullu."""
    if w == 0:
        return eps_ag(model, x, tt, y, cihaz)
    yn = torch.full_like(y, NULL)
    ec, eu = eps_ag(model, torch.cat([x, x]), torch.cat([tt, tt]), torch.cat([y, yn]), cihaz).chunk(2)
    return ec + w * (ec - eu)


@torch.no_grad()
def ddim_ornekle(model, y, xT, S, eta, w, gen, cihaz, ab):
    """DDIM (2010.02502 (12), (16)). t = T, T - T/S, ..., T/S; son adımda t' = 0 (abar_0 = 1)."""
    x = xT.clone()
    n = len(y)
    ts = list(range(T, 0, -T // S))
    for i, t in enumerate(ts):
        tp = ts[i + 1] if i + 1 < len(ts) else 0
        at, ap = ab[t - 1], (ab[tp - 1] if tp > 0 else 1.0)
        tt = torch.full((n,), t, device=cihaz)
        e = eps_yonlendirilmis(model, x, tt, y, w, cihaz)
        x0 = (x - math.sqrt(1 - at) * e) / math.sqrt(at)
        sig = eta * math.sqrt((1 - ap) / (1 - at)) * math.sqrt(1 - at / ap)
        x = math.sqrt(ap) * x0 + math.sqrt(max(1 - ap - sig ** 2, 0.0)) * e
        if sig > 0:
            x = x + sig * torch.randn(x.shape, device=cihaz, generator=gen)
    return x


@torch.no_grad()
def ddpm_ornekle(model, y, xT, w, gen, cihaz, beta, alfa, abar):
    """DDPM Algoritma 2 (2006.11239), sigma_t^2 = beta_t; etiket koşullu, istenirse CFG."""
    x = xT.clone()
    n = len(y)
    k1 = (beta / (1 - abar).sqrt()).tolist()
    k2 = (1 / alfa.sqrt()).tolist()
    sg = beta.sqrt().tolist()
    for t in range(T, 0, -1):
        tt = torch.full((n,), t, device=cihaz)
        e = eps_yonlendirilmis(model, x, tt, y, w, cihaz)
        x = k2[t - 1] * (x - k1[t - 1] * e)
        if t > 1:
            x = x + sg[t - 1] * torch.randn(x.shape, device=cihaz, generator=gen)
    return x


def xT_uret(n, tohum, cihaz):
    g = torch.Generator(device=cihaz).manual_seed(1000 + tohum)
    return torch.randn(n, 1, 28, 28, device=cihaz, generator=g)


def gurultu_ureteci(tohum, parca, cihaz):
    return torch.Generator(device=cihaz).manual_seed(500000 + 100 * tohum + parca)


def model_yukle(cihaz):
    kayit = torch.load(MODEL, map_location=cihaz, weights_only=False)
    m = d9.UNet(**kayit["ayar"]).to(cihaz)
    m.load_state_dict(kayit["durum"])
    m.eval()
    return m, kayit


# ================================================================ 2. eğitim
def egit():
    cihaz = cihaz_kur()
    elle()
    baslik("2. Etiket koşullu U-Net'i sıfırdan eğit (CFG Algoritma 1)")
    tohum_sabitle(YAPI["tohum_model"])
    X, Y, Xte, Yte = veri_yukle(cihaz)
    sinif, mu_ref, S_ref = siniflandirici_yukle(cihaz)
    beta, alfa, abar = takvim_listeleri()
    abar_f = abar.float().to(cihaz)
    ab = abar.tolist()
    ayar = YAPI["ayar"]
    model = d9.UNet(**ayar).to(cihaz)
    P = sum(p.numel() for p in model.parameters())
    ema = copy.deepcopy(model).requires_grad_(False)
    opt = torch.optim.Adam(model.parameters(), lr=YAPI["lr"], fused=(cihaz == "cuda"))
    print(f"eğitim {tuple(X.shape)}, aralık [{X.min().item():.1f}, {X.max().item():.1f}]; model {P:,} parametre "
          f"(Ders 0009 ağı 3,826,369 + etiket gömmesi 11 x 256 = {11 * 256})")
    print(f"ayar: adım {YAPI['adim']}, batch {YAPI['batch']}, lr {YAPI['lr']}, ısınma {YAPI['isinma']}, klip {YAPI['klip']}, "
          f"EMA {YAPI['ema']}, p_uncond {YAPI['p_uncond']}, tohum {YAPI['tohum_model']}")
    g = torch.Generator(device=cihaz).manual_seed(YAPI["tohum_veri"])
    B = YAPI["batch"]
    kayiplar, kontrol = [], []
    sonuc = sonuc_oku()
    egitim_s, kontrol_s = 0.0, 0.0
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for adim in range(1, YAPI["adim"] + 1):
        model.train()
        j = torch.randint(0, len(X), (B,), device=cihaz, generator=g)
        x0, y = X[j], Y[j]
        dus = torch.rand(B, device=cihaz, generator=g) < YAPI["p_uncond"]          # CFG Alg. 1 satır 3
        y = torch.where(dus, torch.full_like(y, NULL), y)
        t = torch.randint(1, T + 1, (B,), device=cihaz, generator=g)
        eps = torch.randn(x0.shape, device=cihaz, generator=g)
        a = abar_f[t - 1][:, None, None, None]
        xt = a.sqrt() * x0 + (1 - a).sqrt() * eps
        for pg in opt.param_groups:
            pg["lr"] = YAPI["lr"] * min(1.0, adim / YAPI["isinma"])
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(cihaz == "cuda")):
            tah = model(xt, t, y)
        kayip = F.mse_loss(tah.float(), eps)
        opt.zero_grad(set_to_none=True)
        kayip.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), YAPI["klip"])
        opt.step()
        d9.ema_guncelle(ema, model, min(YAPI["ema"], (1 + adim) / (10 + adim)))
        kayiplar.append(kayip.detach())
        if adim in YAPI["kontrol"]:
            torch.cuda.synchronize()
            egitim_s += time.time() - t0
            t1 = time.time()
            ema.eval()
            n = 2000
            yk = torch.arange(n, device=cihaz) % 10
            xs = ddim_ornekle(ema, yk, xT_uret(n, 99, cihaz), 50, 0.0, 0.0, None, cihaz, ab)
            r = olc(xs, yk, sinif, mu_ref, S_ref)
            torch.cuda.synchronize()
            kontrol_s += time.time() - t1
            ort = torch.stack(kayiplar[-500:]).mean().item()
            kontrol.append(dict(adim=adim, kayip=ort, fid=r["fid"], dogru=r["dogru"]))
            print(f"adım {adim:5d}: son {min(500, adim)} adım kaybı {ort:.4f} | EMA, DDIM S=50, w=0, N=2000: FID {r['fid']:7.2f}, "
                  f"doğruluk {r['dogru']:.4f} | eğitim {egitim_s:.0f} s", flush=True)
            t0 = time.time()
    bellek = torch.cuda.max_memory_allocated() / 2 ** 30
    kay = torch.stack(kayiplar).cpu().numpy()
    print(f"eğitim süresi (kontrol hariç) {egitim_s:.1f} s = {egitim_s / 60:.2f} dk, adım başına {1000 * egitim_s / YAPI['adim']:.1f} ms; "
          f"kontrol noktaları toplamı {kontrol_s:.1f} s; tepe bellek {bellek:.2f} GB")
    print(f"kayıp: ilk 500 adım {kay[:500].mean():.4f}, 2001-2500 {kay[2000:2500].mean():.4f}, son 500 {kay[-500:].mean():.4f}")
    torch.save(dict(durum=ema.state_dict(), ayar=ayar, adim=YAPI["adim"], p_uncond=YAPI["p_uncond"]), MODEL)
    np.save(CIKTI / "0015_kayip.npy", kay)
    betik = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    yapi = dict(YAPI, surumler=dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                                    cihaz=torch.cuda.get_device_name(0)),
                betik_sha256_ilk16=betik, parametre=P, egitim_s=egitim_s, kontrol=kontrol)
    YAPI_DOSYA.write_text(json.dumps(yapi, ensure_ascii=False, indent=1), encoding="utf-8")
    sonuc["egitim"] = dict(egitim_s=egitim_s, kontrol_s=kontrol_s, bellek_gb=bellek, kontrol=kontrol, parametre=P,
                           kayip_ilk500=float(kay[:500].mean()), kayip_son500=float(kay[-500:].mean()))
    sonuc_yaz(sonuc)
    print(f"kayıt: {MODEL.name} ({MODEL.stat().st_size / 2 ** 20:.1f} MB), {YAPI_DOSYA.name} (tohumlar, ayar, sürümler, betik özeti {betik})")
    m2, _ = model_yukle(cihaz)
    with torch.no_grad():
        xd = torch.randn(8, 1, 28, 28, device=cihaz, generator=torch.Generator(device=cihaz).manual_seed(4))
        td = torch.tensor([1, 2, 10, 100, 300, 600, 900, 1000], device=cihaz)
        yd = torch.arange(8, device=cihaz)
        print(f"yeniden yükleme farkı {(m2(xd, td, yd) - ema.eval()(xd, td, yd)).abs().max().item():.2e}")
    print(f"[toplam {time.time() - T0:.1f} s]")


# ================================================================ 3. değerlendirme işleri
def is_listesi():
    isler = []
    N, NT = YAPI["N_FID"], YAPI["N_TARAMA"]
    for eta in (0.0, 1.0):
        for S in YAPI["S_LISTE"]:
            for ts in YAPI["tohum_ornek"]:
                isler.append(dict(tur="ddim", eta=eta, S=S, w=0.0, tohum=ts, N=N))
    for w in YAPI["W_LISTE"]:
        isler.append(dict(tur="ddim", eta=0.0, S=50, w=w, tohum=0, N=NT))
    for ts in YAPI["tohum_ornek"]:
        isler.append(dict(tur="ddpm", eta=1.0, S=T, w=0.0, tohum=ts, N=N))
    return isler


def anahtar(j):
    return f"{j['tur']}_e{j['eta']:g}_S{j['S']}_w{j['w']:g}_s{j['tohum']}_N{j['N']}"


def sakla_sayisi(j):
    """Şekil ve ezberleme denetimi için saklanan örnek sayısı."""
    if j["tur"] == "ddpm" or (j["eta"] == 0 and j["S"] == 50 and j["w"] == 0 and j["tohum"] == 0 and j["N"] == YAPI["N_FID"]):
        return 1000
    return 100


def ornek_sakla(ad, x, n):
    d = dict(np.load(ORNEK_NPZ)) if ORNEK_NPZ.exists() else {}
    d[ad] = x[:n].cpu().numpy().astype(np.float16)
    np.savez(ORNEK_NPZ, **d)


def is_calistir(j, model, cihaz, sinif, mu_ref, S_ref, beta, alfa, abar, ab, bitis):
    """Bir iş. DDPM işi parça parça sürer; bütçe (bitis) dolarsa (None, None) döner, kısmi sonuç diskte kalır."""
    N, ts = j["N"], j["tohum"]
    y_hepsi = torch.arange(N, device=cihaz) % 10
    xT_hepsi = xT_uret(N, ts, cihaz)
    B = YAPI["B_DDPM"] if j["tur"] == "ddpm" else YAPI["B_ORNEK"]
    sure = 0.0
    parcalar = []
    if j["tur"] == "ddpm" and DDPM_KISMI.exists():
        on = torch.from_numpy(np.load(DDPM_KISMI)).to(cihaz)
        parcalar.append(on)
        sure = json.loads(DDPM_SURE.read_text())["sure"]
        print(f"  DDPM işi kaldığı yerden: {len(on)} örnek hazır, şimdiye dek {sure:.1f} s", flush=True)
    basla = sum(len(p) for p in parcalar)
    for i in range(basla, N, B):
        yb, xb = y_hepsi[i:i + B], xT_hepsi[i:i + B]
        gen = gurultu_ureteci(ts, i // B, cihaz)
        torch.cuda.synchronize()
        t1 = time.time()
        if j["tur"] == "ddpm":
            x = ddpm_ornekle(model, yb, xb, j["w"], gen, cihaz, beta, alfa, abar)
        else:
            x = ddim_ornekle(model, yb, xb, j["S"], j["eta"], j["w"], gen, cihaz, ab)
        torch.cuda.synchronize()
        sure += time.time() - t1
        parcalar.append(x)
        if j["tur"] == "ddpm":
            np.save(DDPM_KISMI, torch.cat(parcalar).cpu().numpy())
            DDPM_SURE.write_text(json.dumps({"sure": sure}))
            print(f"  DDPM parça {i // B + 1}/{math.ceil(N / B)}: {time.time() - t1:.1f} s", flush=True)
            if time.time() > bitis and i + B < N:
                return None, None
    x = torch.cat(parcalar)
    r = olc(x, y_hepsi, sinif, mu_ref, S_ref)
    r.update(j, sure_ms=1000 * sure / N, sure_s=sure,
             tasma=(x.abs() > 1.1).float().mean().item(), min=x.min().item(), max=x.max().item())
    return r, x


def degerlendir(butce):
    cihaz = cihaz_kur()
    baslik(f"3. Değerlendirme işleri (bütçe {butce:.0f} s; biten iş atlanır)")
    model, kayit = model_yukle(cihaz)
    print(f"model: {MODEL.name}, adım {kayit['adim']}, p_uncond {kayit['p_uncond']}")
    X, Y, Xte, Yte = veri_yukle(cihaz)
    sinif, mu_ref, S_ref = siniflandirici_yukle(cihaz)
    beta, alfa, abar = takvim_listeleri()
    ab = abar.tolist()
    beta_c, alfa_c, abar_c = beta.float().to(cihaz), alfa.float().to(cihaz), abar.float().to(cihaz)
    sonuc = sonuc_oku()
    sonuc.setdefault("isler", {})
    if "taban" not in sonuc:
        yt = Yte
        tb = dict(tum10000=olc(Xte, yt, sinif, mu_ref, S_ref))
        for n in (5000,):
            tb[f"alt{n}"] = []
            for ts in range(3):
                sec = torch.randperm(len(Xte), generator=torch.Generator().manual_seed(ts))[:n].to(cihaz)
                tb[f"alt{n}"].append(olc(Xte[sec], yt[sec], sinif, mu_ref, S_ref))
        sonuc["taban"] = tb
        sonuc_yaz(sonuc)
    tb = sonuc["taban"]
    print(f"taban (gerçek test görüntüleri, referans: 60 bin eğitim): 10000 test FID {tb['tum10000']['fid']:.3f}, doğruluk {tb['tum10000']['dogru']:.4f}; "
          f"5000'lik 3 alt küme FID " + ", ".join(f"{r['fid']:.3f}" for r in tb["alt5000"]), flush=True)
    isler = is_listesi()
    bas = time.time()
    for j in isler:
        k = anahtar(j)
        if k in sonuc["isler"]:
            continue
        if time.time() - bas > butce:
            break
        r, x = is_calistir(j, model, cihaz, sinif, mu_ref, S_ref, beta_c, alfa_c, abar_c, ab, bas + butce)
        if r is None:
            print("  bütçe doldu; DDPM işi sonraki çalıştırmada sürer", flush=True)
            break
        sonuc["isler"][k] = r
        ornek_sakla(k, x, sakla_sayisi(j))
        if j["tur"] == "ddpm":
            DDPM_KISMI.unlink(missing_ok=True)
            DDPM_SURE.unlink(missing_ok=True)
        sonuc_yaz(sonuc)
        ms = f"{r['sure_ms']:.2f}"
        print(f"{j['tur']:<5} eta={j['eta']:g} S={j['S']:<4} w={j['w']:<4g} tohum={j['tohum']} N={j['N']:<6}: FID {r['fid']:8.3f}, "
              f"doğruluk {r['dogru']:.4f}, güven {r['guven']:.4f}, |x|>1,1 oranı {r['tasma']:.4f}, ms/örnek {ms} "
              f"[iş {time.time() - bas:.0f} s]", flush=True)
    kalan = sum(1 for j in isler if anahtar(j) not in sonuc["isler"])
    print(f"KALAN: {kalan}")
    print(f"[toplam {time.time() - T0:.1f} s]")


# ================================================================ 4. rapor
def ortstd(v):
    v = np.array(v, dtype=float)
    return v.mean(), (v.std(ddof=1) if len(v) > 1 else float("nan"))


def rapor():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cihaz = cihaz_kur()
    sonuc = sonuc_oku()
    R = sonuc["isler"]
    N = YAPI["N_FID"]
    tb = sonuc["taban"]
    yp = json.loads(YAPI_DOSYA.read_text(encoding="utf-8"))
    yp["betik_sha256_ilk16_degerlendirme"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    YAPI_DOSYA.write_text(json.dumps(yp, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"yapılandırma kaydı: eğitim betiği özeti {yp['betik_sha256_ilk16']}, değerlendirme betiği özeti {yp['betik_sha256_ilk16_degerlendirme']}")
    baslik("4. Adım sayısına göre FID tablosu (N = 10000, sınıf dengeli, 3 tohum; ortalama ± std, ddof = 1)")
    print(f"gerçek test görüntüleri (10000): FID {tb['tum10000']['fid']:.3f}; 10000'lik alt küme yok: test kümesi tam 10000 görüntüdür")
    print(f"{'yöntem':<22}{'S':>6}{'NFE':>6}{'FID ort':>10}{'std':>8}{'doğruluk':>10}{'ms/örnek (ortanca)':>20}")
    tablo = {}
    for eta in (0.0, 1.0):
        for S in YAPI["S_LISTE"]:
            rs = [R[anahtar(dict(tur="ddim", eta=eta, S=S, w=0.0, tohum=ts, N=N))] for ts in YAPI["tohum_ornek"]]
            f_o, f_s = ortstd([r["fid"] for r in rs])
            d_o, _ = ortstd([r["dogru"] for r in rs])
            ms_o = float(np.median([r["sure_ms"] for r in rs]))
            tablo[f"{eta:g}_{S}"] = dict(fid=f_o, std=f_s, dogru=d_o, ms=ms_o, fidler=[r["fid"] for r in rs])
            print(f"{'DDIM eta = ' + format(eta, 'g'):<22}{S:>6}{S:>6}{f_o:>10.3f}{f_s:>8.3f}{d_o:>10.4f}{ms_o:>20.2f}")
    rds = [R[anahtar(dict(tur="ddpm", eta=1.0, S=T, w=0.0, tohum=ts, N=N))] for ts in YAPI["tohum_ornek"]]
    df_o, df_s = ortstd([r["fid"] for r in rds])
    dd_o, _ = ortstd([r["dogru"] for r in rds])
    dms = float(np.median([r["sure_ms"] for r in rds]))
    rd = dict(fid=df_o, std=df_s, dogru=dd_o, sure_ms=dms, fidler=[r["fid"] for r in rds])
    print(f"{'DDPM (sigma^2 = beta)':<22}{T:>6}{T:>6}{df_o:>10.3f}{df_s:>8.3f}{dd_o:>10.4f}"
          f"{dms:>20.2f}  [parça sürelerinin toplamı; FID'ler {', '.join(f'{f:.3f}' for f in rd['fidler'])}]")
    sonuc["tablo"] = tablo
    sonuc["ddpm"] = dict(fid=rd["fid"], std=rd["std"], dogru=rd["dogru"], fidler=rd["fidler"])
    print("\nSüre/kalite: en az adımla DDPM-1000'in FID'ini (3 tohum ortalaması) ya da 'kabul edilebilir' bir bantı yakalayan ilk S:")
    for eta in (0.0, 1.0):
        for S in YAPI["S_LISTE"]:
            t = tablo[f"{eta:g}_{S}"]
            print(f"  eta = {eta:g}, S = {S:>3}: FID {t['fid']:.3f} (DDPM-1000'e oran {t['fid'] / rd['fid']:.2f}); hız kazancı 1000/S = {1000 // S}x; "
                  f"ölçülen ms oranı DDPM/S: {rd['sure_ms'] / t['ms']:.1f}x")

    baslik("5. Sınıflandırıcısız yönlendirme ölçeği taraması (DDIM, eta = 0, S = 50, N = 5000, tohum 0)")
    print("CFG makalesinin w'si: eps~ = (1 + w) eps_c - w eps_u; Diffusers guidance_scale = 1 + w")
    print(f"gerçek test 5000'lik 3 alt küme FID: " + ", ".join(f"{r['fid']:.3f}" for r in tb["alt5000"]))
    print(f"{'w':>5}{'guidance_scale':>16}{'FID':>9}{'doğruluk':>10}{'güven':>8}{'|x|>1,1':>9}{'ms/örnek':>10}")
    wt = []
    for w in YAPI["W_LISTE"]:
        r = R[anahtar(dict(tur="ddim", eta=0.0, S=50, w=w, tohum=0, N=YAPI["N_TARAMA"]))]
        wt.append(r)
        print(f"{w:>5g}{1 + w:>16g}{r['fid']:>9.3f}{r['dogru']:>10.4f}{r['guven']:>8.4f}{r['tasma']:>9.4f}{r['sure_ms']:>10.2f}")
    sonuc["w_tablo"] = [dict(w=r["w"], fid=r["fid"], dogru=r["dogru"], guven=r["guven"], tasma=r["tasma"], ms=r["sure_ms"]) for r in wt]
    en_iyi = min(wt, key=lambda r: r["fid"])
    print(f"en düşük FID: w = {en_iyi['w']:g} (FID {en_iyi['fid']:.3f}); N = 5000'de taban {np.mean([r['fid'] for r in tb['alt5000']]):.3f}")

    baslik("6. Ezberleme denetimi: en yakın eğitim örneği (piksel L2, [-1, 1] ölçeği)")
    X, Y, Xte, Yte = veri_yukle(cihaz)
    ornek = np.load(ORNEK_NPZ)
    Xf = X.flatten(1)
    nn_sonuc = {}
    def en_yakin(a):
        d = torch.cdist(a, Xf)
        m, i = d.min(1)
        return m.cpu().numpy(), i.cpu().numpy()
    kontrol_test, _ = en_yakin(Xte[:1000].flatten(1))
    g_ = torch.Generator(device=cihaz).manual_seed(5)
    kopya = Xf[:1000] + 0.05 * torch.randn(Xf[:1000].shape, device=cihaz, generator=g_)
    kontrol_kopya, _ = en_yakin(kopya)
    p5 = np.percentile(kontrol_test, 5)
    print(f"gerçek test (1000) -> eğitim: ortalama {kontrol_test.mean():.3f}, ortanca {np.median(kontrol_test):.3f}, "
          f"en küçük {kontrol_test.min():.3f}, %5 yüzdeliği {p5:.3f}")
    print(f"kopya kontrolü (1000 eğitim görüntüsü + N(0, 0,05^2) gürültü) -> eğitim: ortalama {kontrol_kopya.mean():.3f}, en büyük {kontrol_kopya.max():.3f} "
          f"(0,05 x sqrt(784) = {0.05 * math.sqrt(784):.3f})")
    ad_ddpm = anahtar(dict(tur="ddpm", eta=1.0, S=T, w=0.0, tohum=0, N=N))
    ad_ddim = anahtar(dict(tur="ddim", eta=0.0, S=50, w=0.0, tohum=0, N=N))
    pares = {}
    for ad, k in (("DDPM-1000", ad_ddpm), ("DDIM S=50", ad_ddim)):
        gx = torch.from_numpy(ornek[k][:1000].astype(np.float32)).to(cihaz).clamp(-1, 1)
        m, ind = en_yakin(gx.flatten(1))
        y_gen = torch.arange(1000, device=cihaz) % 10
        ayni = (Y[torch.from_numpy(ind).to(cihaz)] == y_gen).float().mean().item()
        kopya_say = int((m < kontrol_test.min()).sum())
        nn_sonuc[ad] = dict(ort=float(m.mean()), ortanca=float(np.median(m)), en_kucuk=float(m.min()), p5_alti=int((m < p5).sum()),
                            test_min_alti=kopya_say, sinif_ayni=ayni)
        pares[ad] = (gx.cpu().numpy(), ind, m)
        print(f"{ad:<10} (1000 örnek): ortalama {m.mean():.3f}, ortanca {np.median(m):.3f}, en küçük {m.min():.3f}; "
              f"test->eğitim %5 eşiğinin altında {int((m < p5).sum())}; gerçek testin en küçüğünün ({kontrol_test.min():.3f}) altında {kopya_say}; "
              f"en yakın komşunun sınıfı örnekle aynı: {ayni:.3f}")
    sonuc["ezber"] = dict(test_ort=float(kontrol_test.mean()), test_ortanca=float(np.median(kontrol_test)), test_min=float(kontrol_test.min()),
                          test_p5=float(p5), kopya_ort=float(kontrol_kopya.mean()), kopya_max=float(kontrol_kopya.max()), **{k: v for k, v in nn_sonuc.items()})
    sonuc_yaz(sonuc)

    baslik("7. Şekiller")
    def izg(a, satir, sut):
        a = (np.clip(a, -1, 1) + 1) / 2
        return a.reshape(satir, sut, 28, 28).transpose(0, 2, 1, 3).reshape(satir * 28, sut * 28)
    sec = [("DDPM, 1000 adım", ad_ddpm), ("DDIM eta=0, S=50", ad_ddim),
           ("DDIM eta=0, S=10", anahtar(dict(tur="ddim", eta=0.0, S=10, w=0.0, tohum=0, N=N))),
           ("DDIM eta=1, S=10", anahtar(dict(tur="ddim", eta=1.0, S=10, w=0.0, tohum=0, N=N))),
           ("DDIM S=50, w=3", anahtar(dict(tur="ddim", eta=0.0, S=50, w=3.0, tohum=0, N=YAPI["N_TARAMA"]))),
           ("DDIM S=50, w=7", anahtar(dict(tur="ddim", eta=0.0, S=50, w=7.0, tohum=0, N=YAPI["N_TARAMA"])))]
    fig, ax = plt.subplots(2, 3, figsize=(12, 8.3))
    for a_, (ad, k) in zip(ax.flat, sec):
        a_.imshow(izg(ornek[k][:100].astype(np.float32), 10, 10), cmap="gray", vmin=0, vmax=1)
        a_.set_title(ad.replace(".", ","), fontsize=10)
        a_.axis("off")
    fig.suptitle("Her sütun bir rakam (0-9); aynı x_T (tohum 0)", fontsize=10)
    fig.tight_layout()
    fig.savefig(CIKTI / "0015_ornek_izgarasi.png", dpi=110)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.2))
    for eta, renk, ad in ((0.0, "C0", "DDIM eta = 0"), (1.0, "C3", "DDIM eta = 1")):
        ss = YAPI["S_LISTE"]
        m_ = [tablo[f"{eta:g}_{S}"]["fid"] for S in ss]
        s_ = [tablo[f"{eta:g}_{S}"]["std"] for S in ss]
        ax[0].errorbar(ss, m_, yerr=s_, fmt="o-", color=renk, capsize=3, label=ad)
    ax[0].errorbar([T], [rd["fid"]], yerr=[rd["std"]], fmt="s", color="k", capsize=3, label="DDPM (1000 adım, 3 tohum)")
    ax[0].axhline(tb["tum10000"]["fid"], color="0.5", ls="--", lw=1, label="gerçek test (10000)")
    ax[0].set_xscale("log")
    ax[0].set_yscale("log")
    ax[0].set_xlabel("örnekleme adımı S")
    ax[0].set_ylabel("FID (Ders 0001 öznitelikleri, log)")
    ax[0].set_title("Adım sayısına göre FID (3 tohum, ±1 std)")
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3)
    ws = [r["w"] for r in wt]
    ax[1].plot(ws, [r["fid"] for r in wt], "o-", color="C0")
    ax[1].set_xlabel("w  (guidance_scale = 1 + w)")
    ax[1].set_ylabel("FID (N = 5000)", color="C0")
    a2 = ax[1].twinx()
    a2.plot(ws, [r["dogru"] for r in wt], "s--", color="C2")
    a2.set_ylabel("sınıf doğruluğu", color="C2")
    ax[1].set_title("w'ye göre FID ve doğruluk (DDIM S = 50)")
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(CIKTI / "0015_fid_adim_w.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(4, 10, figsize=(12, 5.4))
    for sat, ad in enumerate(("DDPM-1000", "DDIM S=50")):
        gx, ind, m = pares[ad]
        for c in range(10):
            ax[2 * sat, c].imshow((np.clip(gx[c], -1, 1)[0] + 1) / 2, cmap="gray", vmin=0, vmax=1)
            ax[2 * sat + 1, c].imshow((X[int(ind[c])].cpu().numpy()[0] + 1) / 2, cmap="gray", vmin=0, vmax=1)
            ax[2 * sat, c].set_title(f"d = {m[c]:.1f}".replace(".", ","), fontsize=7)
        ax[2 * sat, 0].set_ylabel(f"{ad}\nüretilen", fontsize=7)
        ax[2 * sat + 1, 0].set_ylabel("en yakın\neğitim", fontsize=7)
    for a_ in ax.flat:
        a_.set_xticks([])
        a_.set_yticks([])
    fig.tight_layout()
    fig.savefig(CIKTI / "0015_ezber.png", dpi=110)
    plt.close(fig)

    kay = np.load(CIKTI / "0015_kayip.npy")
    kc = sonuc["egitim"]["kontrol"]
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    ax.plot(np.arange(1, len(kay) + 1), kay, color="0.8", lw=0.5)
    ax.plot(np.arange(200, len(kay) + 1), np.convolve(kay, np.ones(200) / 200, mode="valid"), color="C0", lw=1.5)
    ax.set_ylim(0, 0.12)
    ax.set_xlabel("adım")
    ax.set_ylabel("MSE kaybı", color="C0")
    a2 = ax.twinx()
    a2.plot([k["adim"] for k in kc], [k["fid"] for k in kc], "o-", color="C3")
    a2.set_yscale("log")
    a2.set_ylabel("FID (N = 2000, log)", color="C3")
    fig.tight_layout()
    fig.savefig(CIKTI / "0015_egitim.png", dpi=120)
    plt.close(fig)
    print("şekiller: 0015_ornek_izgarasi.png, 0015_fid_adim_w.png, 0015_ezber.png, 0015_egitim.png")
    print(f"[toplam {time.time() - T0:.1f} s]")


def main():
    asama = sys.argv[1] if len(sys.argv) > 1 else "yok"
    if asama == "egit":
        egit()
    elif asama == "degerlendir":
        degerlendir(float(sys.argv[2]) if len(sys.argv) > 2 else 420.0)
    elif asama == "rapor":
        rapor()
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
```

#### Çıktı

```
torch 2.15.0+cu132, cihaz cuda, NVIDIA GeForce RTX 5070 Ti

======================================================================
1. Elle örnekler (CPU, float64)
======================================================================
DDIM adımı: abar_t = 0.5, abar_(t-1) = 0.8, x_t = 1.0, eps = 0.4, z = 0.5
x0 kestirimi = (x_t - sqrt(1 - abar_t) eps) / sqrt(abar_t) = 1.014214
eta = 0.0: sigma = 0.000000, sigma^2 = 0.000000, sqrt(1 - abar_(t-1) - sigma^2) = 0.447214; terimler: 0.907140 + 0.178885 + 0.000000 = x_(t-1) = 1.086026
eta = 0.5: sigma = 0.193649, sigma^2 = 0.037500, sqrt(1 - abar_(t-1) - sigma^2) = 0.403113; terimler: 0.907140 + 0.161245 + 0.096825 = x_(t-1) = 1.165210
eta = 1.0: sigma = 0.387298, sigma^2 = 0.150000, sqrt(1 - abar_(t-1) - sigma^2) = 0.223607; terimler: 0.907140 + 0.089443 + 0.193649 = x_(t-1) = 1.190232
eta = 1: DDIM (12) ortalama katsayıları = DDPM sonsalı (6); t = 2..1000 için en büyük |fark| = 1.50e-13
t = 500: beta_t = 0.010040; DDPM Alg. 2 gürültü std sqrt(beta_t) = 0.100200; sonsal std sqrt(beta~_t) = 0.100157
S = 10: adım boyu 100, t dizisi [1000, 900, 800] ... [200, 100], uzunluk 10, son adım t' = 0 (abar_0 = 1)
S = 50: adım boyu 20, t dizisi [1000, 980, 960] ... [40, 20], uzunluk 50, son adım t' = 0 (abar_0 = 1)
abar_1000 = 4.0358e-05, abar_900 = 2.7521e-04, abar_100 = 0.897018, abar_1 = 0.999900
CFG: eps_c = 0.25, eps_u = 0.05, w = 3: (1 + w) eps_c - w eps_u = 0.850000; eps_c + w (eps_c - eps_u) = 0.850000; Diffusers guidance_scale = 4
NFE DDIM S=10         : 10 adım x 1 ağ çağrısı = 10 çağrı/örnek; 10 000 örnek = 0.10 M ağ çağrısı
NFE DDIM S=50         : 50 adım x 1 ağ çağrısı = 50 çağrı/örnek; 10 000 örnek = 0.50 M ağ çağrısı
NFE DDIM S=50 + CFG   : 50 adım x 2 ağ çağrısı = 100 çağrı/örnek; 10 000 örnek = 1.00 M ağ çağrısı
NFE DDPM              : 1000 adım x 1 ağ çağrısı = 1000 çağrı/örnek; 10 000 örnek = 10.00 M ağ çağrısı
FID (1 boyut) N(0, 1) ve N(1, 4): |mu1 - mu2|^2 = 1, Tr(S1 + S2 - 2 (S1 S2)^(1/2)) = 1 + 4 - 2 sqrt(4) = 1; FID = 2.000000
üç tohum FID [3.0, 3.4, 3.2]: ortalama 3.200000, std (ddof = 1) 0.200000, std (ddof = 0) 0.163299
en yakın komşu: örnek [2.0, 3.0], eğitim noktaları [[0.0, 0.0], [3.0, 4.0], [6.0, 0.0]]: uzaklıklar [3.605551, 1.414214, 5.0], en yakın indis 1, uzaklık 1.414214
süre modeli: örnek başına süre = adım sayısı x NFE x t_NFE; t_NFE = 62 mikrosaniye ise S=50, w=0: 3.10 ms, DDPM 1000: 62.0 ms
alıştırma 1: abar_t = 0,36, abar_(t-1) = 0,64, x_t = 0,5, eps = -0,2, z = -1, eta = 0: x0 kestirimi 1.100000, sigma 0.000000, sigma^2 0.000000, yön katsayısı 0.600000, x_(t-1) = 0.760000
alıştırma 1: abar_t = 0,36, abar_(t-1) = 0,64, x_t = 0,5, eps = -0,2, z = -1, eta = 1: x0 kestirimi 1.100000, sigma 0.496078, sigma^2 0.246094, yön katsayısı 0.337500, x_(t-1) = 0.316422
alıştırma 2: t_NFE = 62 us, 10000 örnek: DDIM S=20 w=3 -> 400000 çağrı, 24.80 s; DDPM 1000 w=0 -> 10000000 çağrı, 620.0 s; oran 25.0
alıştırma 3: FID (1 boyut) N(1, 1) ve N(3, 9): |mu1 - mu2|^2 = 4, 1 + 9 - 2 sqrt(9) = 4; FID = 8.000000
sınav 1: abar_t = 0,36, abar_(t-1) = 0,64, eta = 1: ilk çarpan (1 - abar_(t-1))/(1 - abar_t) = 0.562500, ikinci çarpan 1 - abar_t/abar_(t-1) = 0.437500, sigma^2 = 0.246094, sigma = 0.496078
sınav 2: S = 20, w = 2, 10000 örnek: 400000 ağ çağrısı (CFG'siz 200000)
sınav 3: eps_c = 0,6, eps_u = 0,2, w = 1,5: (1 + w) eps_c - w eps_u = 1.200000; yanlışlar: 1.500000 (eps_u terimi yok), 0.900000, 1.800000 (işaret hatası)
sınav 4: FID [5.0, 5.4, 5.8]: ortalama 5.400000, std (ddof = 1) 0.400000, std (ddof = 0) 0.326599, varyans 0.160000, standart hata 0.230940
sınav 5: DDPM sigma_t (t = 500) = 0.100200; DDIM eta = 1 sigma = 0.100157; oran 1.000433; t = 2: 0.010951 ve 0.007385

======================================================================
2. Etiket koşullu U-Net'i sıfırdan eğit (CFG Algoritma 1)
======================================================================
C:\iyex\githup\ml-yol-haritasi\asama-6\kod\0009_ddpm_unet.py:222: LinAlgWarning: Matrix is singular. The result might be inaccurate or the array might not have a square root.
  kok = sqrtm(S1 @ S2)
eğitim (60000, 1, 28, 28), aralık [-1.0, 1.0]; model 3,829,185 parametre (Ders 0009 ağı 3,826,369 + etiket gömmesi 11 x 256 = 2816)
ayar: adım 10000, batch 128, lr 0.0003, ısınma 200, klip 1.0, EMA 0.999, p_uncond 0.1, tohum 0
adım   500: son 500 adım kaybı 0.2028 | EMA, DDIM S=50, w=0, N=2000: FID  279.83, doğruluk 0.5075 | eğitim 25 s
adım  1000: son 500 adım kaybı 0.0274 | EMA, DDIM S=50, w=0, N=2000: FID   88.57, doğruluk 0.7380 | eğitim 46 s
adım  2000: son 500 adım kaybı 0.0243 | EMA, DDIM S=50, w=0, N=2000: FID   13.74, doğruluk 0.8980 | eğitim 88 s
adım  5000: son 500 adım kaybı 0.0222 | EMA, DDIM S=50, w=0, N=2000: FID    2.85, doğruluk 0.9655 | eğitim 217 s
adım 10000: son 500 adım kaybı 0.0215 | EMA, DDIM S=50, w=0, N=2000: FID    2.07, doğruluk 0.9735 | eğitim 437 s
eğitim süresi (kontrol hariç) 436.7 s = 7.28 dk, adım başına 43.7 ms; kontrol noktaları toplamı 37.0 s; tepe bellek 5.92 GB
kayıp: ilk 500 adım 0.2028, 2001-2500 0.0237, son 500 0.0215
kayıt: 0015_model.pt (14.7 MB), 0015_yapi.json (tohumlar, ayar, sürümler, betik özeti 2bfa28733ef792f5)
yeniden yükleme farkı 0.00e+00
[toplam 477.6 s]
torch 2.15.0+cu132, cihaz cuda, NVIDIA GeForce RTX 5070 Ti

======================================================================
3. Değerlendirme işleri (bütçe 420 s; biten iş atlanır)
======================================================================
C:\iyex\githup\ml-yol-haritasi\asama-6\kod\0009_ddpm_unet.py:222: LinAlgWarning: Matrix is singular. The result might be inaccurate or the array might not have a square root.
  kok = sqrtm(S1 @ S2)
model: 0015_model.pt, adım 10000, p_uncond 0.1
taban (gerçek test görüntüleri, referans: 60 bin eğitim): 10000 test FID 1.339, doğruluk 0.9866; 5000'lik 3 alt küme FID 1.659, 1.643, 1.839
ddim  eta=0 S=10   w=0    tohum=0 N=10000 : FID    3.335, doğruluk 0.9809, güven 0.9865, |x|>1,1 oranı 0.0000, ms/örnek 0.92 [iş 9 s]
ddim  eta=0 S=10   w=0    tohum=1 N=10000 : FID    3.126, doğruluk 0.9816, güven 0.9864, |x|>1,1 oranı 0.0000, ms/örnek 0.69 [iş 16 s]
ddim  eta=0 S=10   w=0    tohum=2 N=10000 : FID    3.402, doğruluk 0.9818, güven 0.9869, |x|>1,1 oranı 0.0000, ms/örnek 0.69 [iş 23 s]
ddim  eta=0 S=20   w=0    tohum=0 N=10000 : FID    1.616, doğruluk 0.9762, güven 0.9852, |x|>1,1 oranı 0.0000, ms/örnek 1.39 [iş 37 s]
ddim  eta=0 S=20   w=0    tohum=1 N=10000 : FID    1.573, doğruluk 0.9769, güven 0.9845, |x|>1,1 oranı 0.0000, ms/örnek 1.39 [iş 51 s]
ddim  eta=0 S=20   w=0    tohum=2 N=10000 : FID    1.709, doğruluk 0.9769, güven 0.9853, |x|>1,1 oranı 0.0000, ms/örnek 1.39 [iş 65 s]
ddim  eta=0 S=50   w=0    tohum=0 N=10000 : FID    1.243, doğruluk 0.9731, güven 0.9840, |x|>1,1 oranı 0.0000, ms/örnek 3.47 [iş 100 s]
ddim  eta=0 S=50   w=0    tohum=1 N=10000 : FID    1.236, doğruluk 0.9721, güven 0.9827, |x|>1,1 oranı 0.0000, ms/örnek 3.48 [iş 135 s]
ddim  eta=0 S=50   w=0    tohum=2 N=10000 : FID    1.279, doğruluk 0.9724, güven 0.9835, |x|>1,1 oranı 0.0000, ms/örnek 3.47 [iş 170 s]
ddim  eta=0 S=100  w=0    tohum=0 N=10000 : FID    1.208, doğruluk 0.9722, güven 0.9836, |x|>1,1 oranı 0.0000, ms/örnek 6.95 [iş 239 s]
ddim  eta=0 S=100  w=0    tohum=1 N=10000 : FID    1.215, doğruluk 0.9703, güven 0.9825, |x|>1,1 oranı 0.0000, ms/örnek 6.95 [iş 309 s]
ddim  eta=0 S=100  w=0    tohum=2 N=10000 : FID    1.228, doğruluk 0.9716, güven 0.9834, |x|>1,1 oranı 0.0000, ms/örnek 6.95 [iş 379 s]
ddim  eta=1 S=10   w=0    tohum=0 N=10000 : FID    5.893, doğruluk 0.9915, güven 0.9927, |x|>1,1 oranı 0.0000, ms/örnek 0.70 [iş 386 s]
ddim  eta=1 S=10   w=0    tohum=1 N=10000 : FID    5.795, doğruluk 0.9904, güven 0.9932, |x|>1,1 oranı 0.0000, ms/örnek 0.70 [iş 393 s]
ddim  eta=1 S=10   w=0    tohum=2 N=10000 : FID    5.532, doğruluk 0.9902, güven 0.9930, |x|>1,1 oranı 0.0000, ms/örnek 0.70 [iş 400 s]
ddim  eta=1 S=20   w=0    tohum=0 N=10000 : FID    3.527, doğruluk 0.9865, güven 0.9907, |x|>1,1 oranı 0.0000, ms/örnek 1.39 [iş 414 s]
ddim  eta=1 S=20   w=0    tohum=1 N=10000 : FID    3.369, doğruluk 0.9882, güven 0.9915, |x|>1,1 oranı 0.0000, ms/örnek 1.39 [iş 428 s]
KALAN: 15
[toplam 431.1 s]
torch 2.15.0+cu132, cihaz cuda, NVIDIA GeForce RTX 5070 Ti

======================================================================
3. Değerlendirme işleri (bütçe 420 s; biten iş atlanır)
======================================================================
model: 0015_model.pt, adım 10000, p_uncond 0.1
taban (gerçek test görüntüleri, referans: 60 bin eğitim): 10000 test FID 1.339, doğruluk 0.9866; 5000'lik 3 alt küme FID 1.659, 1.643, 1.839
C:\iyex\githup\ml-yol-haritasi\asama-6\kod\0009_ddpm_unet.py:222: LinAlgWarning: Matrix is singular. The result might be inaccurate or the array might not have a square root.
  kok = sqrtm(S1 @ S2)
ddim  eta=1 S=20   w=0    tohum=2 N=10000 : FID    2.711, doğruluk 0.9881, güven 0.9915, |x|>1,1 oranı 0.0000, ms/örnek 1.70 [iş 18 s]
ddim  eta=1 S=50   w=0    tohum=0 N=10000 : FID    2.093, doğruluk 0.9834, güven 0.9894, |x|>1,1 oranı 0.0000, ms/örnek 3.49 [iş 53 s]
ddim  eta=1 S=50   w=0    tohum=1 N=10000 : FID    1.805, doğruluk 0.9825, güven 0.9894, |x|>1,1 oranı 0.0000, ms/örnek 3.49 [iş 88 s]
ddim  eta=1 S=50   w=0    tohum=2 N=10000 : FID    2.117, doğruluk 0.9820, güven 0.9895, |x|>1,1 oranı 0.0000, ms/örnek 3.49 [iş 123 s]
ddim  eta=1 S=100  w=0    tohum=0 N=10000 : FID    1.766, doğruluk 0.9797, güven 0.9878, |x|>1,1 oranı 0.0000, ms/örnek 6.97 [iş 193 s]
ddim  eta=1 S=100  w=0    tohum=1 N=10000 : FID    1.967, doğruluk 0.9808, güven 0.9887, |x|>1,1 oranı 0.0000, ms/örnek 6.97 [iş 263 s]
ddim  eta=1 S=100  w=0    tohum=2 N=10000 : FID    1.748, doğruluk 0.9809, güven 0.9883, |x|>1,1 oranı 0.0000, ms/örnek 6.97 [iş 332 s]
ddim  eta=0 S=50   w=0    tohum=0 N=5000  : FID    1.457, doğruluk 0.9738, güven 0.9844, |x|>1,1 oranı 0.0000, ms/örnek 3.77 [iş 351 s]
ddim  eta=0 S=50   w=0.5  tohum=0 N=5000  : FID    8.211, doğruluk 0.9988, güven 0.9976, |x|>1,1 oranı 0.0000, ms/örnek 7.73 [iş 390 s]
ddim  eta=0 S=50   w=1    tohum=0 N=5000  : FID   18.875, doğruluk 1.0000, güven 0.9994, |x|>1,1 oranı 0.0000, ms/örnek 7.12 [iş 426 s]
KALAN: 5
[toplam 428.4 s]
torch 2.15.0+cu132, cihaz cuda, NVIDIA GeForce RTX 5070 Ti

======================================================================
3. Değerlendirme işleri (bütçe 420 s; biten iş atlanır)
======================================================================
model: 0015_model.pt, adım 10000, p_uncond 0.1
taban (gerçek test görüntüleri, referans: 60 bin eğitim): 10000 test FID 1.339, doğruluk 0.9866; 5000'lik 3 alt küme FID 1.659, 1.643, 1.839
C:\iyex\githup\ml-yol-haritasi\asama-6\kod\0009_ddpm_unet.py:222: LinAlgWarning: Matrix is singular. The result might be inaccurate or the array might not have a square root.
  kok = sqrtm(S1 @ S2)
ddim  eta=0 S=50   w=2    tohum=0 N=5000  : FID   39.816, doğruluk 1.0000, güven 0.9999, |x|>1,1 oranı 0.0000, ms/örnek 8.48 [iş 43 s]
ddim  eta=0 S=50   w=3    tohum=0 N=5000  : FID   57.497, doğruluk 1.0000, güven 0.9999, |x|>1,1 oranı 0.0001, ms/örnek 7.12 [iş 79 s]
ddim  eta=0 S=50   w=5    tohum=0 N=5000  : FID   84.241, doğruluk 1.0000, güven 1.0000, |x|>1,1 oranı 0.0026, ms/örnek 7.12 [iş 115 s]
ddim  eta=0 S=50   w=7    tohum=0 N=5000  : FID  104.747, doğruluk 1.0000, güven 1.0000, |x|>1,1 oranı 0.0159, ms/örnek 7.12 [iş 150 s]
  DDPM parça 1/5: 139.6 s
  DDPM parça 2/5: 139.9 s
  bütçe doldu; DDPM işi sonraki çalıştırmada sürer
KALAN: 1
[toplam 432.0 s]
torch 2.15.0+cu132, cihaz cuda, NVIDIA GeForce RTX 5070 Ti

======================================================================
3. Değerlendirme işleri (bütçe 420 s; biten iş atlanır)
======================================================================
model: 0015_model.pt, adım 10000, p_uncond 0.1
taban (gerçek test görüntüleri, referans: 60 bin eğitim): 10000 test FID 1.339, doğruluk 0.9866; 5000'lik 3 alt küme FID 1.659, 1.643, 1.839
  DDPM işi kaldığı yerden: 4000 örnek hazır, şimdiye dek 279.5 s
  DDPM parça 3/5: 143.6 s
  DDPM parça 4/5: 140.0 s
  DDPM parça 5/5: 139.7 s
C:\iyex\githup\ml-yol-haritasi\asama-6\kod\0009_ddpm_unet.py:222: LinAlgWarning: Matrix is singular. The result might be inaccurate or the array might not have a square root.
  kok = sqrtm(S1 @ S2)
ddpm  eta=1 S=1000 w=0    tohum=0 N=10000 : FID    1.551, doğruluk 0.9769, güven 0.9865, |x|>1,1 oranı 0.0000, ms/örnek 70.28 [iş 424 s]
KALAN: 0
[toplam 428.2 s]
torch 2.15.0+cu132, cihaz cuda, NVIDIA GeForce RTX 5070 Ti

======================================================================
3. Değerlendirme işleri (bütçe 420 s; biten iş atlanır)
======================================================================
model: 0015_model.pt, adım 10000, p_uncond 0.1
taban (gerçek test görüntüleri, referans: 60 bin eğitim): 10000 test FID 1.339, doğruluk 0.9866; 5000'lik 3 alt küme FID 1.659, 1.643, 1.839
  DDPM parça 1/5: 141.5 s
  DDPM parça 2/5: 139.0 s
  DDPM parça 3/5: 139.1 s
  DDPM parça 4/5: 139.1 s
  bütçe doldu; DDPM işi sonraki çalıştırmada sürer
KALAN: 2
[toplam 560.9 s]
torch 2.15.0+cu132, cihaz cuda, NVIDIA GeForce RTX 5070 Ti

======================================================================
3. Değerlendirme işleri (bütçe 420 s; biten iş atlanır)
======================================================================
model: 0015_model.pt, adım 10000, p_uncond 0.1
taban (gerçek test görüntüleri, referans: 60 bin eğitim): 10000 test FID 1.339, doğruluk 0.9866; 5000'lik 3 alt küme FID 1.659, 1.643, 1.839
  DDPM işi kaldığı yerden: 8000 örnek hazır, şimdiye dek 558.7 s
  DDPM parça 5/5: 141.4 s
C:\iyex\githup\ml-yol-haritasi\asama-6\kod\0009_ddpm_unet.py:222: LinAlgWarning: Matrix is singular. The result might be inaccurate or the array might not have a square root.
  kok = sqrtm(S1 @ S2)
ddpm  eta=1 S=1000 w=0    tohum=1 N=10000 : FID    1.471, doğruluk 0.9783, güven 0.9866, |x|>1,1 oranı 0.0000, ms/örnek 70.00 [iş 142 s]
  DDPM parça 1/5: 139.1 s
  DDPM parça 2/5: 139.1 s
  bütçe doldu; DDPM işi sonraki çalıştırmada sürer
KALAN: 1
[toplam 422.6 s]
torch 2.15.0+cu132, cihaz cuda, NVIDIA GeForce RTX 5070 Ti

======================================================================
3. Değerlendirme işleri (bütçe 420 s; biten iş atlanır)
======================================================================
model: 0015_model.pt, adım 10000, p_uncond 0.1
taban (gerçek test görüntüleri, referans: 60 bin eğitim): 10000 test FID 1.339, doğruluk 0.9866; 5000'lik 3 alt küme FID 1.659, 1.643, 1.839
  DDPM işi kaldığı yerden: 4000 örnek hazır, şimdiye dek 278.1 s
  DDPM parça 3/5: 141.7 s
  DDPM parça 4/5: 139.2 s
  DDPM parça 5/5: 139.3 s
C:\iyex\githup\ml-yol-haritasi\asama-6\kod\0009_ddpm_unet.py:222: LinAlgWarning: Matrix is singular. The result might be inaccurate or the array might not have a square root.
  kok = sqrtm(S1 @ S2)
ddpm  eta=1 S=1000 w=0    tohum=2 N=10000 : FID    1.378, doğruluk 0.9797, güven 0.9878, |x|>1,1 oranı 0.0000, ms/örnek 69.82 [iş 421 s]
KALAN: 0
[toplam 423.0 s]
torch 2.15.0+cu132, cihaz cuda, NVIDIA GeForce RTX 5070 Ti
yapılandırma kaydı: eğitim betiği özeti 2bfa28733ef792f5, değerlendirme betiği özeti 0e55cdd70b7bbb62

======================================================================
4. Adım sayısına göre FID tablosu (N = 10000, sınıf dengeli, 3 tohum; ortalama ± std, ddof = 1)
======================================================================
gerçek test görüntüleri (10000): FID 1.339; 10000'lik alt küme yok: test kümesi tam 10000 görüntüdür
yöntem                     S   NFE   FID ort     std  doğruluk  ms/örnek (ortanca)
DDIM eta = 0              10    10     3.288   0.144    0.9814                0.69
DDIM eta = 0              20    20     1.632   0.069    0.9767                1.39
DDIM eta = 0              50    50     1.253   0.023    0.9725                3.47
DDIM eta = 0             100   100     1.217   0.010    0.9714                6.95
DDIM eta = 1              10    10     5.740   0.186    0.9907                0.70
DDIM eta = 1              20    20     3.202   0.433    0.9876                1.39
DDIM eta = 1              50    50     2.005   0.173    0.9826                3.49
DDIM eta = 1             100   100     1.827   0.122    0.9805                6.97
DDPM (sigma^2 = beta)   1000  1000     1.467   0.087    0.9783               70.00  [parça sürelerinin toplamı; FID'ler 1.551, 1.471, 1.378]

Süre/kalite: en az adımla DDPM-1000'in FID'ini (3 tohum ortalaması) ya da 'kabul edilebilir' bir bantı yakalayan ilk S:
  eta = 0, S =  10: FID 3.288 (DDPM-1000'e oran 2.24); hız kazancı 1000/S = 100x; ölçülen ms oranı DDPM/S: 100.9x
  eta = 0, S =  20: FID 1.632 (DDPM-1000'e oran 1.11); hız kazancı 1000/S = 50x; ölçülen ms oranı DDPM/S: 50.4x
  eta = 0, S =  50: FID 1.253 (DDPM-1000'e oran 0.85); hız kazancı 1000/S = 20x; ölçülen ms oranı DDPM/S: 20.1x
  eta = 0, S = 100: FID 1.217 (DDPM-1000'e oran 0.83); hız kazancı 1000/S = 10x; ölçülen ms oranı DDPM/S: 10.1x
  eta = 1, S =  10: FID 5.740 (DDPM-1000'e oran 3.91); hız kazancı 1000/S = 100x; ölçülen ms oranı DDPM/S: 100.6x
  eta = 1, S =  20: FID 3.202 (DDPM-1000'e oran 2.18); hız kazancı 1000/S = 50x; ölçülen ms oranı DDPM/S: 50.3x
  eta = 1, S =  50: FID 2.005 (DDPM-1000'e oran 1.37); hız kazancı 1000/S = 20x; ölçülen ms oranı DDPM/S: 20.1x
  eta = 1, S = 100: FID 1.827 (DDPM-1000'e oran 1.25); hız kazancı 1000/S = 10x; ölçülen ms oranı DDPM/S: 10.0x

======================================================================
5. Sınıflandırıcısız yönlendirme ölçeği taraması (DDIM, eta = 0, S = 50, N = 5000, tohum 0)
======================================================================
CFG makalesinin w'si: eps~ = (1 + w) eps_c - w eps_u; Diffusers guidance_scale = 1 + w
gerçek test 5000'lik 3 alt küme FID: 1.659, 1.643, 1.839
    w  guidance_scale      FID  doğruluk   güven  |x|>1,1  ms/örnek
    0               1    1.457    0.9738  0.9844   0.0000      3.77
  0.5             1.5    8.211    0.9988  0.9976   0.0000      7.73
    1               2   18.875    1.0000  0.9994   0.0000      7.12
    2               3   39.816    1.0000  0.9999   0.0000      8.48
    3               4   57.497    1.0000  0.9999   0.0001      7.12
    5               6   84.241    1.0000  1.0000   0.0026      7.12
    7               8  104.747    1.0000  1.0000   0.0159      7.12
en düşük FID: w = 0 (FID 1.457); N = 5000'de taban 1.714

======================================================================
6. Ezberleme denetimi: en yakın eğitim örneği (piksel L2, [-1, 1] ölçeği)
======================================================================
gerçek test (1000) -> eğitim: ortalama 8.476, ortanca 8.814, en küçük 2.132, %5 yüzdeliği 3.104
kopya kontrolü (1000 eğitim görüntüsü + N(0, 0,05^2) gürültü) -> eğitim: ortalama 1.395, en büyük 1.617 (0,05 x sqrt(784) = 1.400)
DDPM-1000  (1000 örnek): ortalama 8.571, ortanca 8.797, en küçük 2.224; test->eğitim %5 eşiğinin altında 24; gerçek testin en küçüğünün (2.132) altında 0; en yakın komşunun sınıfı örnekle aynı: 0.970
DDIM S=50  (1000 örnek): ortalama 8.965, ortanca 9.137, en küçük 2.423; test->eğitim %5 eşiğinin altında 20; gerçek testin en küçüğünün (2.132) altında 0; en yakın komşunun sınıfı örnekle aynı: 0.953

======================================================================
7. Şekiller
======================================================================
şekiller: 0015_ornek_izgarasi.png, 0015_fid_adim_w.png, 0015_ezber.png, 0015_egitim.png
[toplam 4.2 s]
```

#### Çıktıyı oku

Aşağıdaki her sayı çıktı dosyasındandır. Yorumlar ölçümle ayrı yazılır; ölçülmemiş her şey "ölçülmedi" denerek belirtilir.

#### Eğitim ve kontrol noktaları

- **Bütçe.** 10 000 adım 436,7 s sürdü (43,7 ms/adım, kontrol noktaları hariç; kontrol noktaları toplamı 37,0 s). Tepe bellek 5,92 GB (eşik: 6 GB altı). Model 3 829 185 parametre, kayıtlı dosya 14,7 MB. Yeniden yükleme farkı 0.
- **Kayıp.** İlk 500 adım ortalaması 0,2028; 2001-2500: 0,0237; son 500: 0,0215. Kayıp erken düşer ve sonra düzleşir (Şekil 4).
- **FID düşmeye devam eder.** Kontrol noktaları (EMA, DDIM *S* = 50, *w* = 0, *N* = 2000): adım 500: 279,83; 1000: 88,57; 2000: 13,74; 5000: 2,85; 10000: 2,07. Kayıp 0,0222 → 0,0215 neredeyse değişmezken FID 2,85 → 2,07 düştü (Ders 6.2, Konu 4'teki gözlem). Eğitim doymamıştır; daha uzun eğitim FID'i düşürebilir (ölçülmedi). *N* = 2000 FID'i yukarı yanlıdır: Konu 5'te gerçek test görüntülerinin 2000'lik alt kümeleri 2,88 ile 3,59 vermişti.

![Eğitim kaybı (sol eksen) ve kontrol noktalarında FID (sağ eksen, log ölçek)](gorsel/k6-sek-02.png)

*Şekil 4. Eğitim kaybı (mavi, tek batch gri) ve kontrol noktalarında FID (kırmızı, *N* = 2000, log ölçek). Kayıp düzleşir, FID düşer.*

#### Taban: gerçek test görüntüleri

Referans 60 bin eğitim görüntüsüdür. 10 000 test görüntüsü: FID 1,339, sınıflandırıcı doğruluğu 0,9866. Test kümesinden üç rastgele 5000'lik alt küme: 1,659; 1,643; 1,839 (ortalama 1,714). Aynı veri, *N* yarılanınca FID 1,339 → 1,714 ortalamaya çıktı: *N* yanlılığının ölçümü budur.

#### Adım sayısına göre FID, süre ve *η*

*N* = 10 000; etiketler sınıf dengeli; üç örnekleme tohumu; FID: ortalama ± std (*N* − 1 paydalı); süre: üç tohumun ortancası. Hepsi aynı ağırlık ve *w* = 0.

![Tablo](gorsel/k6-tab-02.png)

DDPM satırı: üç tohum (0, 1, 2), *σ*ₜ² = *β*ₜ; FID'ler 1,551; 1,471; 1,378. Süre, her tohumda 2000'lik beş parçanın toplamıdır (70,28; 70,00; 69,82 ms/örnek); tabloda ortanca. DDPM tohumları DDIM satırlarındakiyle aynı `x_T`'leri kullanır.

![Adım sayısına göre FID: DDIM eta 0 ve eta 1, DDPM 1000 adım, gerçek test tabanı](gorsel/k6-sek-03.png)

*Şekil 2. Adım sayısına göre FID (log-log). Mavi: *η* = 0; turuncu: *η* = 1; noktalar üç tohumun ortalaması, çubuklar ±1 std. Kare: DDPM-1000 (üç tohum, ±1 std). Kesikli çizgi: gerçek test görüntülerinin FID'i (*N* = 10 000, aynı referans).*

- ***η* = 0: düzleşme.** *S* = 10 → 20: 3,288 → 1,632 (yarıya iner). *S* = 20 → 50: 1,632 → 1,253. *S* = 50 → 100: 1,253 → 1,217; fark 0,036, std'ler 0,023 ve 0,010. Kazanç *S* = 50 sonrası küçüktür. *S* = 20 (1,39 ms/örnek) zaten DDPM-1000'in 1,11 katıdır.
- **DDPM-1000 ile karşılaştırma.** DDPM-1000: FID 1,467 ± 0,087 (tohumlar 1,551; 1,471; 1,378), 70,00 ms/örnek. DDIM *η* = 0, *S* = 50: 1,253 ± 0,023, 3,47 ms: 20,2 kat hızlı ve bu ölçümde daha düşük FID. Fark 0,214; DDPM'in en iyi tohumu (1,378) DDIM'in en kötü tohumundan (1,279) yüksektir. Bu, tek eğitilmiş modelde ve örnekleme tohumları üzerinde tutarlı bir farktır; üç tohumla std kabadır, farkın boyutunu kesin saymak için yetmez. DDIM makalesinin CIFAR-10 Tablo 1'inde *S* = 1000 için *σ̂* (*β*ₜ) 3,17, *η* = 0 4,04'tür: yön ters. Sonuç veri ve modele bağlıdır; bu projeden genelleme yapma.
- ***η* = 1 her *S*'de *η* = 0'dan kötüdür.** Oran 1,75; 1,96; 1,60; 1,50 (*S* = 10, 20, 50, 100); fark 2,45; 1,57; 0,75; 0,61. Fark adım arttıkça küçülür, kapanmaz. DDIM Tablo 1'de oranlar 3,07; 2,68; 1,72; 1,39 (CIFAR-10): aynı yön, orada daha güçlü. Gürültü eklemek süreyi değiştirmez (0,70; 1,39; 3,49; 6,97 ms; *η* = 0 ile aynı).
- **Std.** *η* = 0: 0,144; 0,069; 0,023; 0,010: yalnız `x_T` değişir, sonuç deterministik. *η* = 1: 0,186; 0,433; 0,173; 0,122: ek gürültü yayılımı büyütür. *S* = 20, *η* = 1 üç FID'i 3,53; 3,37; 2,71: üç tohumla bile bu satırın std'si kabadır.
- **Süre ∝ NFE.** 6,95/0,69 = 10,1 (*S* oranı 10). Bir ağ çağrısı ≈ 69,5 *μ*s (6,95 ms / 100) ve DDPM'de 70,0 *μ*s: elle örnekteki 62 *μ*s ön tahmin biraz düşüktü; ayrı hız ölçümü batch 1000'deydi, bu çıktı batch 2000 ve gerçek örnekleme yüküdür.
- **Doğruluk.** *η* = 0: 0,9814 → 0,9714 (*S* arttıkça azalır); *η* = 1: 0,9907 → 0,9805. Gerçek test: 0,9866. Az adımda örnekler daha "tipik" ve sınıflandırıcı için daha kolaydır; doğruluk kalite ölçütü olarak tek başına yetmez (FID *S* = 10'da en kötü).
- **FID gerçek testten düşük çıkıyor.** *S* ≥ 50 (1,253; 1,217) test görüntülerinin FID'inden (1,339) düşüktür. Bu "model gerçek veriden iyi" demek değildir. Referans eğitim kümesinin istatistiğidir ve model eğitim dağılımına uydurulmuştur; test görüntüleri eğitim kümesinin kendisi değil, ayrı bir örneklemdir. Taban bu yüzden sıfır değildir. Kopya olup olmadığı bölüm "Ezberleme"de ayrıca denetlenir.

![Altı örnekleyiciyle aynı x_T'den üretilen 100'er MNIST örneği; her sütun bir rakam](gorsel/k6-sek-04.png)

*Şekil 5. Örnek ızgarası (tohum 0, her sütun bir rakam). Üst: DDPM-1000, DDIM *S* = 50, DDIM *S* = 10. Alt: *η* = 1 ile *S* = 10, *w* = 3 ve *w* = 7 ile *S* = 50. *S* = 10 örneklerinde ince çizgiler ve hafif bozukluk görünür; *w* büyüdükçe çizgiler kalınlaşır ve stiller birbirine benzer.*

#### *w* taraması

DDIM, *η* = 0, *S* = 50, tohum 0, *N* = 5000 (aynı `x_T`). CFG makalesinin *w*'si: `ε̃ = (1 + w)ε_c − wε_u`; Diffusers `guidance_scale` = 1 + *w*. Müfredattaki *w* ∈ {0, 1, 3, 7} için `guidance_scale` {1, 2, 4, 8}. *N* = 5000 tabanı: gerçek test 5000'lik alt kümelerinde 1,659; 1,643; 1,839.

![Tablo](gorsel/k6-tab-03.png)

![w değerine göre FID ve sınıf doğruluğu, DDIM S 50](gorsel/k6-sek-05.png)

*Şekil 3. *w*'ye göre FID (mavi, sol eksen) ve sınıf doğruluğu (yeşil kesikli, sağ eksen); DDIM *S* = 50, *N* = 5000. FID *w* = 0'da en düşüktür; doğruluk *w* ≥ 1'de 1,0000'a oturur.*

- **Tek yönlü ödünleşim.** FID *w* = 0: 1,457; *w* = 0,5: 8,211 (5,6 kat); *w* = 1: 18,875; *w* = 3: 57,497; *w* = 7: 104,747. Doğruluk 0,9738 → 0,9988 → 1,0000. Güven 0,9844 → 1,0000. En düşük FID *w* = 0'dadır. Nedeni (yorum): MNIST sınıfları kolaydır; koşullu model zaten tipik örnek üretir ve yönlendirme yalnız çeşitliliği keser (Konu 5; FID'in ikinci terimi kovaryans uyumsuzluğunu ölçer). *w* ∈ (0, 0,5) aralığı taranmadı; orada FID'i düşüren bir değer olup olmadığı bilinmiyor.
- **Veri aralığı.** |*x*| > 1,1 oranı *w* ≤ 2'de 0,0000; *w* = 5: 0,0026; *w* = 7: 0,0159. Büyük *w* pikselleri aralığın dışına iter (Konu 5, hata 6). Bu derste örnekleyici *x̂*₀'ı kırpmaz.
- **Maliyet.** CFG satırları 7,12 ms/örnek (*w* = 1, 3, 5, 7); *w* = 0 için 3,47-3,77 ms: ≈ 2 kat (NFE iki katı). *w* = 0,5 (7,73) ve *w* = 2 (8,48) satırları paylaşılan GPU'nun gürültüsünü gösterir.

#### Ezberleme denetimi

Piksel L2 uzaklığı, [−1, 1] ölçeği, 784 boyut. Her referans ve örnek kümesi 1000 görüntüdür.

![Tablo](gorsel/k6-tab-04.png)

- Kopya kontrolünün ortalaması 1,395, beklenen 0,05√(784) = 1,400'e uyar: denetim bir kopyayı yakalayabiliyor. Üretilen örneklerin hiçbiri bu bölgeye yaklaşmaz (en küçük 2,224 ve 2,423).
- Üretilenlerin eğitime uzaklığı gerçek test görüntüleriyle aynı mertebededir (8,571 ve 8,965 ile 8,476). Hiçbirinin uzaklığı gerçek testin en küçüğünden (2,132) küçük değildir. Test eşiğinin altında kalan pay 24/1000 ve 20/1000: testte tanım gereği yaklaşık 50/1000.
- **Yorum.** Piksel uzayında kopya işareti yok. Sınırlar: (i) piksel uzaklığı bir kaydırma ya da ince çizgi değişikliğiyle kopyayı gizleyebilir; (ii) yalnız 1000 örnek denetlendi; (iii) eşik seçimi (test %5) keyfidir. Bu bir alt sınır testidir, ezberlemenin yokluğunun kanıtı değildir. En yakın komşunun sınıfı örnekle 0,970 ve 0,953 oranında aynıdır (etiket koşulu işe yarıyor). Şekil 6 ilk on örneği ve en yakın komşusunu gösterir.

![Üretilen on örnek ve eğitim kümesindeki en yakın komşuları, DDPM-1000 ve DDIM S=50](gorsel/k6-sek-06.png)

*Şekil 6. Her sütun bir rakam: üretilen örnek (üst satır) ve eğitimdeki en yakın komşusu (alt satır); başlıkta L2 uzaklığı *d*. Üretilenler komşularına benzer ama aynı değildir (*d* = 3,9-12,6).*

#### Sonuçların yorumu

- **Öneri (bu model, bu ölçüm).** Koşullu örnekleme için DDIM *η* = 0, *S* = 20-50, *w* = 0. *S* = 20: FID 1,632, 1,39 ms. *S* = 50: 1,253, 3,47 ms. *S* = 100'ün ek kazancı 0,036; maliyeti iki kat.
- **Yönlendirme bu veri için gerekmez.** Sınıf uyumunu artırır (doğruluk 0,9738 → 1,0000); ama FID'i bozar (1,457 → 18,875 *w* = 1'de). Sınıf garantisi gereken bir uygulama için *w* küçük (0,5 civarı) seçilir; FID için *w* = 0.
- **Geçerlilik sınırları.** (i) Tek eğitim tohumu: model tohumuna bağlı değişim ölçülmedi; std yalnız örnekleme tohumlarını yansıtır. (ii) FID, MNIST sınıflandırıcısının özniteliklerindedir; Inception FID'iyle karşılaştırılamaz. (iii) DDPM satırının üç tohumu da aynı modeldendir; std yalnız örnekleme tohumlarını yansıtır. (iv) Süreler paylaşılan GPU'da ölçüldü. (v) MNIST kolay bir veridir: *S* ve *η* kararları CIFAR-10 ya da ImageNet'e taşınamaz. (vi) *η* = 1, *S* = 1000 ve *η* ∈ (0, 1) ara değerleri koşulmadı.

#### Medium yazısı taslağı

Çalışma başlığı: "MNIST'te sıfırdan difüzyon: 1000 adım yerine 20 adımla aynı kalite." Her iddianın sayısı yukarıdaki çıktıdan alınır; taslak yalnız iskelettir.

1. **Giriş (3 cümle).** Soru: DDPM'i 1000 yerine 20 adımla çalıştırırsak ne kaybederiz? Kurulum: 3,8 M parametreli U-Net, 7,3 dakikalık eğitim, tek GPU.
2. **Bir ağ, iki örnekleyici.** Şekil 1; DDPM (15.3), DDIM (15.5) ve *η* (15.6). Bir paragraf: *η* = 1 DDPM sonsalıdır, *η* = 0 deterministiktir.
3. **Sonuç 1.** Şekil 2 ve tablo: *S* = 20 DDPM-1000'in 1,11 katı FID ile 50,4 kat hızlı; *S* = 50 1,253 ile 20 kat hızlı.
4. **Sonuç 2.** *η*: gürültü az adımda zarar verir (oran 1,75'ten 1,50'ye).
5. **Sonuç 3.** Yönlendirme: Şekil 3; FID tek yönlü yükselir, doğruluk 1,0'a oturur. Müfredat *w* ile Diffusers 1 + *w* karışıklığı tek cümleyle.
6. **Kopya mı?** Şekil 6; üç sayı: kopya 1,395, test 8,476, üretilen 8,571.
7. **Sınırlar.** Yukarıdaki altı madde, dürüstçe. FID'in gerçek testten düşük çıkmasının açıklaması.
8. **Kod.** Betiğe ve `0015_yapi.json`'a bağlantı: tohumlar, sürümler, ayar.

### Sık yapılan hatalar

**Hata 1: DDPM-1000'i "η = 1, S = 1000" saymak.** Belirti: iki satır aynı olmalı sanılır. Neden: Algoritma 2 *σ*ₜ² = *β*ₜ kullanır; *η* = 1 *β̃*ₜ verir (matematik, bölüm 3). Ölçüm: *t* = 500'de *σ*ₜ = 0,100200 ve 0,100157 (oran 1,000433); *t* = 2'de 0,010951 ve 0,007385 (oran 1,48). DDIM Tablo 1'inde *S* = 10 için *η* = 1: 41,07; *σ̂* (*β*ₜ): 367,43. Düzeltme: tabloda hangi *σ*'nın kullanıldığını yaz. Bu projede *η* = 1, *S* = 1000 koşulmadı.

**Hata 2: FID'leri farklı N ile karşılaştırmak.** Belirti: "*w* taramasında *w* = 0 FID'i 1,457, tabloda 1,243; model mi değişti?" Neden: FID *N*'ye bağlıdır (yukarı yanlı). Ölçüm: aynı model, DDIM *S* = 50, *w* = 0, tohum 0: *N* = 10 000 için 1,243; *N* = 5000 için 1,457. Gerçek test: *N* = 10 000 1,339; *N* = 5000 ortalama 1,714. Düzeltme: her *N*'yi kendi gerçek-veri tabanıyla oku; tablolar arası kıyas yapma.

**Hata 3: Gerçek testten düşük FID'i "model gerçekten iyi" diye okumak.** Belirti: DDIM *S* = 100 FID 1,217 < gerçek test 1,339. Neden: referans eğitim kümesidir; model eğitim dağılımına uydurulur, test ayrı bir örneklemdir. Düşük FID kopya da demek olabilir. Ölçüm: ezberleme denetimi: üretilenlerin eğitime uzaklığı 8,571 (DDPM) ve 8,965 (DDIM), gerçek test 8,476; kopya kontrolü 1,395. Düzeltme: FID'i tek başına raporlama; en yakın komşu denetimini ekle.

**Hata 4: Std'yi her belirsizliğin ölçüsü sanmak.** Belirti: "std 0,010, fark kesin." Neden: üç tohum yalnız `x_T`'yi (ve *η* > 0 gürültüsünü) değiştirir; eğitim tohumu tek. Üç değerin std'si iki serbestlik derecelidir. Ölçüm: *η* = 0 std 0,010-0,144; *η* = 1 std 0,122-0,433. DDPM-1000 1,467 ile DDIM *S* = 50 1,253 arasındaki fark 0,214; std'ler 0,087 ve 0,023. Fark tohum yayılımından büyüktür; eğitim tohumu değişimi bunun dışındadır. Düzeltme: ne ölçtüğünü yaz ("örnekleme tohumları, tek model"); ayrı eğitim tohumlarıyla tekrar için bütçe ayır.

**Hata 5: Süreyi tek ölçümle ve ısınmasız yorumlamak.** Belirti: "*S* = 10 0,92 ms, *S* = 20 1,39 ms: ölçekleme doğrusal değil." Neden: ilk iş cuDNN ayarını ve bellek ayırmayı içerir; GPU başka işlerle paylaşılır. Ölçüm: *S* = 10, *η* = 0 üç tohumda 0,92; 0,69; 0,69 ms; *S* = 20, *η* = 1 tohum 2: 1,70 ms (diğerleri 1,39); CFG satırları 7,12 ama iki satır 7,73 ve 8,48. Düzeltme: `torch.cuda.synchronize()`, ısınma çağrısı, üç tohumun ortancası; ortamı (paylaşılan GPU) yaz.

**Hata 6: Büyük w'yi "daha iyi" saymak.** Belirti: doğruluk 1,0000, güven 1,0000; "mükemmel" denir. Neden: *ε̃* örnekleri sınıf prototipine iter; çeşitlilik ölçülmezse görünmez. Ölçüm: *w* = 1: doğruluk 1,0000, FID 18,875; *w* = 7: FID 104,747 ve |*x*| > 1,1 oranı 0,0159. Düzeltme: FID ve doğruluğu birlikte ver; *w* ile `guidance_scale` karışıklığına karşı iki sütun yaz.

**Hata 7: Ezberleme denetimini referanssız yapmak.** Belirti: "ortalama uzaklık 8,6; büyük mü küçük mü?" Neden: ham uzaklığın anlamı yoktur. Gerekli: (a) test → eğitim (8,476), (b) kopya kontrolü (1,395). Ölçüm: üretilenler (a)'ya benzer, (b)'den altı kat uzak. Piksel uzaklığı kaydırılmış kopyayı kaçırır; bu bir alt sınırdır. Düzeltme: iki referansı birlikte ver; yapısal bir uzaklık (öznitelik uzayı) da ekle (ölçülmedi).

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** *ᾱ*ₜ = 0,36, *ᾱ*ₜ₋₁ = 0,64, *η* = 1. DDIM (16)'ya göre *σ*ₜ² kaçtır?

a) 0,5625

b) 0,4375

c) 0,2461

d) 0,3600

**Soru 2.** DDIM, *S* = 20, CFG *w* = 2, 10 000 örnek. Toplam ağ çağrısı sayısı kaçtır?

a) 400 000

b) 200 000

c) 20 000 000

d) 40

**Soru 3.** `ε_c = 0,6`, *ε*ᵤ = 0,2, *w* = 1,5. CFG makalesinin formülüyle *ε̃* kaçtır?

a) 1,5

b) 1,2

c) 0,9

d) 1,8

**Soru 4.** Üç tohumla FID: 5,0; 5,4; 5,8. Raporlanacak örneklem standart sapması (*N* − 1 paydalı) kaçtır?

a) 0,1600

b) 0,2309

c) 0,3266

d) 0,4000

**Soru 5.** 1000 üretilen örneğin eğitime en yakın uzaklığının ortalaması 8,57; gerçek test görüntüleri için 8,48; eğitime küçük gürültü eklenmiş kopyalar için 1,40. Hangi çıkarım doğrudur?

a) Model eğitim görüntülerini ezberlemiş.

b) Üretilenler gerçek veriden daha iyidir, çünkü uzaklık daha büyük.

c) Piksel uzayında kopya işareti yok; ama bu yapısal kopyayı dışlamaz.

d) FID düşük olduğundan ezberleme olasılığı sıfırdır.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

### Kendin yap

1. **Elle bir DDIM adımı.** *ᾱ*ₜ = 0,36, *ᾱ*ₜ₋₁ = 0,64, *x*ₜ = 0,5, `ε_θ = −0,2`, *z* = −1. *x̂*₀'ı, *η* = 0 için *x*ₜ₋₁'i ve *η* = 1 için *σ*, yön katsayısı ve *x*ₜ₋₁'i hesapla. **Cevap:**  √(*ᾱ*ₜ) = 0,6, √(1 − *ᾱ*ₜ) = 0,8, √(*ᾱ*ₜ₋₁) = 0,8, √(1 − *ᾱ*ₜ₋₁) = 0,6. *x̂*₀ = (0,5 − 0,8·(−0,2))/0,6 = 0,66/0,6 = 1,1. *η* = 0: *x*ₜ₋₁ = 0,8·1,1 + 0,6·(−0,2) = 0,88 − 0,12 = 0,76. *η* = 1: *σ*² = 0,5625·0,4375 = 0,246094, *σ* = 0,496078. Yön katsayısı √(0,36 − 0,246094) = √(0,113906) = 0,3375. *x*ₜ₋₁ = 0,88 + 0,3375·(−0,2) + 0,496078·(−1) = 0,88 − 0,0675 − 0,496078 = 0,316422. Kod bu üç sayıyı 1,100000, 0,496078 ve 0,316422 olarak verir (çıktı, "alıştırma 1"). Kontrol: *σ*² + 0,3375² = 0,246094 + 0,113906 = 0,36 = 1 − *ᾱ*ₜ₋₁.
2. **Hesap bütçesi.** `t_NFE = 62 μs`. On bin örnek için (a) DDIM, *S* = 20, *w* = 3; (b) DDPM, 1000 adım, *w* = 0. Ağ çağrısı sayısı ve süre nedir? Hangisi kaç kat ucuzdur? Neden yalnız süreye bakıp seçim yapmak yetmez? **Cevap:**  (a) NFE = 20·2 = 40 çağrı/örnek; 40·10 000 = 400 000 çağrı; 400 000·62 *μ*s = 24,80 s. (b) 1000·10 000 = 10⁷ çağrı; 620,0 s. Oran 25,0: DDIM (a) 25 kat ucuzdur, CFG'nin iki katı bile sonucu değiştirmez. Süre tek başına yetmez, çünkü hız kalite pahasına olabilir: (a) yönlendirilmiştir (*w* = 3), FID'i DDPM-1000 (*w* = 0) ile aynı dağılımı hedeflemez (Konu 5: *w* çeşitliliği azaltır). Adil karşılaştırma aynı *w* ile yapılır; ayrıca süre ölçümü paylaşılan GPU'da gürültülüdür, oran tahmini bir mertebedir.
3. **FID'i elle hesapla.** 𝒩(1, 1) ve 𝒩(3, 9) (tek boyut). (a) FID kaçtır? (b) İki varyans da 1 olsaydı? (c) Bu sayılar üretilen örneklerin hangi kusurunu gösterir? **Cevap:**  (a) Ortalama terimi (3 − 1)² = 4. İz terimi 1 + 9 − 2√(1·9) = 4. FID = 8 (kod: 8,000000). (b) İz terimi 1 + 1 − 2 = 0; FID = 4, yalnız ortalama kayması. (c) İlk terim ortalamanın kaymasını (renk/kalınlık düzeyi gibi), ikinci terim yayılımın uyumsuzluğunu (çeşitlilik fazlası ya da azlığı) ölçer. Yönlendirme (*w* büyük) çeşitliliği azaltır: ikinci terim büyür, FID ortalama aynı kalsa bile bozulur. Bu yüzden *w* eğrisinde FID, doğruluğun artmasına rağmen yükselir.

## Cevaplar

### Konu 1: Skor eşleme ve Langevin dinamiği

#### Önce hatırla

**Soru 1.** *q*(*x**t*|*x*0) = 𝒩(√(ᾱ*t*) *x*0, (1 − ᾱ*t*)*I*), yani *x*ₜ = √(*ᾱ*ₜ) *x*₀ + √(1 − *ᾱ*ₜ) *ε* (DDPM denklem (4)). *ᾱ*ₜ = 0,64 için √(*ᾱ*ₜ) = 0,8 ve √(1 − *ᾱ*ₜ) = 0,6. Bu iki sayıyı bu derste de kullanacağız.

**Soru 2.** Karesel kaybı en aza indiren fonksiyon koşullu ortalamadır: εθ\*(*x**t*, *t*) = 𝔼[ε | *x**t*]. Kanıt: *m* = 𝔼[ε|*x**t*] olsun. 𝔼‖ε − *f*‖2 = 𝔼‖ε − *m*‖2 + 𝔼‖*m* − *f*‖2; çapraz terim sıfırdır, çünkü *m* − *f* yalnız *x*ₜ'ye bağlıdır ve 𝔼[ε − *m* | *x**t*] = 0. İkinci terim yalnız *f* = *m*'de sıfırdır. Bu dersin ana sonucu: bu koşullu ortalama, skorun −√(1 − *ᾱ*ₜ) katıdır.

**Soru 3.** `x_(t−1) = (1/√(α_t))(x_t − (β_t/(√(1 − ᾱ_t)))ε_θ (x_t, t)) + σ_t z`, *z* ∼ 𝒩(0, *I*) (DDPM denklem (11) ve Algoritma 2). Bir parça ağın gösterdiği yönde ilerleme (belirleyici), bir parça gürültüdür (rastgele). Bu ders aynı iki parçalı yapının, yani "gradyan yönünde adım + gürültü" kalıbının, difüzyondan önce de var olduğunu gösterir.

#### Kendini sına

**Soru 1: b)** Doğru: ln *p̃* = ln *c* − *E*; ln *c* sabittir, gradyanı sıfırdır. Birinci seçenek, sabitin kendisini (ln *c*) gradyana eklemiştir; oysa sabitin gradyanı sıfırdır ve skalar bir sayı vektöre eklenemez. Üçüncü ve dördüncü seçenek ∇*p̃*'ye benzer: ∇*p̃* = −∇*E* *p̃*. Skor ise ∇ln *p̃* = ∇*p̃*/*p̃*'dir.

**Soru 2: c)** Doğru: *a* = 0,75, *v* = *a*²*v* + *η* ⇒ *v* = 0,5/(1 − 0,5625) = 1,142857 = 1/(1 − *η*/4). "1" *η* → 0 sınırıdır. "2" yanlış formülün (*η*/(1 − *a*)) sonucudur. "0,875" 1 − *η*/4'tür, tersini almak gerekir.

**Soru 3: b)** Doğru: sabit = *D*/2σ2 − 1/2𝔼‖∇ln *q*σ‖2 = 2 − 0,4 = 1,6 (*D* = 1; 𝔼(*x̃*/1,25)2 = 1,25/1,5625 = 0,8). 0,4 ve 2,0, tek tek ESM ve DSM değerleridir (*a* = 0'da). Fark *θ*'dan bağımsızdır; eşit olsalardı DSM'nin en küçük değeri sıfır olurdu, oysa 1,6'dır.

**Soru 4: b)** Doğru: *q*(*x**t*) = 𝒩(0, 1) (varyans *ᾱ*ₜ + 1 − *ᾱ*ₜ = 1), skor −2. 𝔼[*x*0|*x**t*] = (2 + 0,64·(−2))/0,6 = 0,72/0,6 = 1,2 = √(ᾱ*t*) *x**t*. 0,72 pay (*x*ₜ + (1 − *ᾱ*) skor) √(*ᾱ*ₜ)'ye bölünmeden kalır. 3,33 *x*ₜ/√(*ᾱ*ₜ)'dir; Tweedie'siz "ölçeği geri al" kestirimidir ve gürültüyü hesaba katmaz. 2,0 *x*ₜ'nin kendisidir.

**Soru 5: c)** Doğru: modlar arası yoğunluk çok küçüktür; skor her yerde en yakın moda bakar ve ağırlık oranı yalnız sınırı ln 4/10 ≈ 0,14 kaydırır. 10 000 adımda pay 0,508'dir, yani 10 kat daha uzun zincir bir şey değiştirmedi. Analitik skor kullanıldığı için ağ hatası yoktur. *η* = 0,1 bu problemde kararlıdır (*η* ≪ 4); zincirler iki moda iyi yerleşir.

### Konu 2: SDE bakışı ve olasılık akışı ODE'si

#### Önce hatırla

**Soru 1.** *q*(*x**t*|*x*0) = 𝒩(√(ᾱ*t*) *x*0, (1 − ᾱ*t*)*I*) (DDPM denklem (4)). *ᾱ*ₜ = 0,64 için √(*ᾱ*ₜ) = 0,8 ve √(1 − *ᾱ*ₜ) = 0,6. Bu derste aynı çekirdeği sürekli zamanda `√(ᾱ_t) = e^(−B(t)/2)` olarak yeniden bulacağız.

**Soru 2.** `x_(t−1) = (1/√(α_t))(x_t − (β_t/(√(1 − ᾱ_t)))ε_θ (x_t, t)) + σ_t z` (DDPM denklem (11)). Bir parça ağın gösterdiği yönde belirleyici adım, bir parça gürültüdür. Bu derste ilk parçanın skor yönü, ikincisinin Brown hareketi olduğunu ve ikisinin ters-zaman SDE'nin Euler adımı olduğunu göreceğiz.

**Soru 3.** ∇*x*ln *q*(*x**t*) = −𝔼[ε|*x**t*]/√(1 − ᾱ*t*) (Tweedie; Luo denklem (149)-(150)). Langevin güncellemesi *x*ₖ = *x*ₖ₋₁ + (*η*/2)∇ln *p*(*x*ₖ₋₁) + √*ηz*ₖ, *dx* = (1/2)∇ln *p* *dt* + *dw* SDE'sinin Euler adımıdır (*dt* = *η*). Konu 1 bu SDE'nin Fokker-Planck denklemini yalnız Langevin için yazdı; bu derste genel *f* ve *g* ile kuruyoruz.

#### Kendini sına

**Soru 1: c)** Doğru: (26) Σ = 1 + *e*⁻ᴮ(Σ₀ − 1) = 1 + 0,079064·3 = 1,2372. Birinci seçenek yalnız Σ₀ = 1 için doğrudur. İkinci seçenek veri varyansını (*m*²*s*₀² terimini) atar: o, tek nokta veri (*s*₀ = 0) içindir. Dördüncü seçenek yalnız sinyal terimini (*m*²*s*₀² = 0,3163) alır ve gürültü varyansı 1 − *e*⁻ᴮ'yi ekleyemez.

**Soru 2: a)** Doğru: hız = (1/2)*β*(*x* + *s*) = 5,025·0,248479 = 1,2486; *x* + 1,2486·0,1 = 0,9249. 0,6477 skor katsayısını *β* alıp gürültüyü atmaktır (ters SDE sürüklemesi). 0,6751 işareti ters çevirir (*x* − hız Δ*t*). 0,2467 gürültülü ters SDE adımıdır (*z* = −0,4); ODE'de gürültü yoktur.

**Soru 3: b)** Doğru: (37) ile (35) aynı *p*ₜ'yi üretir; ODE belirleyicidir (çıktı: iki çalıştırma arası fark 0,0), SDE'de aynı `x_T` iki çalıştırmada ortalama 3,51 uzaklaşır. Birinci seçenek yollar için yanlıştır. Üçüncü seçenek yanlış: her *t*'de marjinal aynıdır (çıktı bölüm 7). Dördüncü seçenek yanlış: (13) her SDE için geçerlidir.

**Soru 4: d)** Doğru: on kat adım, on kat küçük hata: 0,009157/0,000911 ≈ 10. 1/√*N* üçte bir kadar düşüş verirdi (≈ 3,2 kat). 1/*N*² yüz kat düşüş verirdi. Bu hesap Monte Carlo değil, momentlerin tam özyinelemesidir; gürültü yoktur.

**Soru 5: b)** Doğru: bağımsız *K* sondanın ortalamasının std'si 5,95/√(1000) = 0,188 (ölçülen 0,191). 0,060 1/*K* ölçeğidir (yüz kat düşüş), 0,60 *K* = 100 değeridir. Kestirim yansızdır; ortalama *K* ile değişmez, yalnız dağılım daralır.

### Konu 3: DDIM: deterministik ve hızlı örnekleme

#### Önce hatırla

**Soru 1.** *x*ₜ = √(*ᾱ*ₜ) *x*₀ + √(1 − *ᾱ*ₜ) *ε* = 0,8·1 + 0,6·0,5 = 1,1 (DDPM denklem (4)). Geri bulma: *x*₀ = (*x*ₜ − √(1 − *ᾱ*ₜ) *ε*)/√(*ᾱ*ₜ) = (1,1 − 0,3)/0,8 = 1. Bu derste *ε* yerine ağın `ε_θ` çıktısı konur ve sonuca "tahmin edilen *x*₀" denir.

**Soru 2.** *α*ₜ = *ᾱ*ₜ/*ᾱ*ₜ₋₁ = 0,625; *β*ₜ = 0,375; *β̃*ₜ = ((1 − *ᾱ*ₜ₋₁)/(1 − *ᾱ*ₜ))*β*ₜ = 0,2/0,5·0,375 = 0,15 (DDPM denklem (7)). Bu derste aynı sayılar yeniden çıkacak: *η* = 1 seçilince DDIM'in gürültü varyansı tam 0,15 olur.

**Soru 3.** *dx* = [*f*(*x*, *t*) − (1/2)*g*(*t*)²∇ₓ ln *p*ₜ(*x*)] *dt* (Song ve ark., denklem (13)). Skor katsayısı (1/2)*g*²'dir (ters SDE'de *g*²) ve gürültü terimi yoktur. Fokker-Planck denklemi iki süreçte de aynı *p*ₜ'yi üretir; ODE belirleyicidir: aynı `x_T` hep aynı *x*₀'ı verir. Bu derste bu ODE'yi bir de "ayrık, makale-içi" yoldan, DDIM güncellemesinden yeniden bulacağız.

#### Kendini sına

**Soru 1: b)** Doğru: *x̂*₀ = 0,872792; √(0,8)*x̂*₀ = 0,780649; yön √(0,2)·0,4 = 0,178885; toplam 0,959535. 0,8701, *η* = 1'in belirleyici kısmıdır (yön katsayısı √(0,05)). 1,0043 (15)'in sonucudur (*ρ*² üzerinden Euler). 0,7806 yalnız ilk parçadır: yön terimi unutulmuş.

**Soru 2: d)** Doğru: *σ*ₜ(1)² = 0,15 ve *σ*ₜ(0,5)² = 0,25·0,15 = 0,0375; √(0,2 − 0,0375) = √(0,1625) = 0,4031. 0,4472 *η* = 0'ın katsayısıdır (√(0,2)). 0,2236 *η* = 1'in katsayısıdır (√(0,05)). 0,1936 gürültü std'sidir (*σ*ₜ(0,5)), yön katsayısı değil.

**Soru 3: c)** Doğru: Teorem 1 (Ek B (29)-(35)): her *σ* > 0 için hedef, *L*₁ ile ağırlık dışında aynıdır; *θ* *t*'ler arasında paylaşılmıyorsa optimumun *γ*'dan bağımsızlığı ağın tüm *σ* için çözüm olmasını verir. Birinci seçenek uydurmadır: aynı U-Net kullanılır. İkinci seçenek hedefin farklı olduğunu söyler; teorem tam tersini gösterir. Dördüncü seçenek yanlıştır: `q_σ` Markov değildir (Şekil 1, Bayes (8)).

**Soru 4: a)** Doğru: 71,08·50/1000 = 3,55 ms; ölçülen 3,52 ms. 0,7 ms *S* = 10'a aittir (0,77). 14,2 ms *S* = 200 olurdu. 71 ms, adım sayısına bağlı olmadığını varsayar; DDIM'in bütün kazancı bağlı olmasıdır.

**Soru 5: b)** Doğru: 𝔼‖(*a* + *b*)/2‖2 = (1/4 + 1/4)·784 = 392; √(392) = 19,80 (ölçülen 19,92). 28 küresel ara değerlemenin (ve tek bir 𝒩(0, *I*) örneğinin) normudur. 14,0, yalnız bir terimin 1/4·784 = 196'sının kökü. 39,6 = 28√2, *a* + *b* toplamının normudur (ortalama alınmamış).

### Konu 4: EDM ve yüksek mertebe ODE çözücüleri

#### Önce hatırla

**Soru 1.** *dx* = [*f*(*x*, *t*) − (1/2)*g*(*t*)²∇ₓ ln *p*ₜ(*x*)] *dt* (Song ve ark., denklem (13)). İki fark: skor katsayısı (1/2)*g*²'dir (ters SDE'de *g*²) ve gürültü terimi yoktur. İkisi de aynı *p*ₜ marjinallerini üretir. Bu derste aynı ODE'yi *f* ve *g* yerine doğrudan *σ*(*t*) ve *s*(*t*) ile yazacaksın.

**Soru 2.** *ρ*ₜ = 1, *ρ*ₜ₋₁ = √(0,2/0,8) = 0,5; *x̄*ₜ = 0,9/√(0,5) = 1,272792. Euler: *x̄*ₜ₋₁ = *x̄*ₜ + (*ρ*ₜ₋₁ − *ρ*ₜ)*ε̂* = 1,272792 − 0,5·0,4 = 1,072792. Geri ölçekleme: *x*ₜ₋₁ = √(0,8)·1,072792 = 0,959535. Bu, Konu 3'ün elle örneğiyle aynı sayıdır. Bu derste *ρ*'nun adı *σ* olur.

**Soru 3.** *x̄* = *x*₀ + √((1 − *ᾱ*ₜ)/*ᾱ*ₜ) *ε* = *x*₀ + 0,75 *ε*, yani *σ* = √(0,36/0,64) = 0,75. Veriye *σ* std'li Gauss gürültüsü eklenmiştir. EDM bütün difüzyon ailesini bu tek yazımla anlatır.

#### Kendini sına

**Soru 1: c)** Doğru: `c_out = σσ_d/√(σ^2 + σ_d^2) = 1/√(4,25) = 0,4851`. 0,0588 `c_(skip) = σ_d^2/(σ^2 + σ_d^2)`'dir. `0,2425 = σ_d/√(σ^2 + σ_d^2)`, yani *c*ₒᵤₜ/*σ*'dır. 0,9701 = *σc*ᵢₙ'dir (girdideki gürültünün ölçeklenmiş std'si), *c*ₒᵤₜ değil.

**Soru 2: b)** Doğru: *D*(0,8; 1) = 0,16, *d* = 0,64; Euler *x̃* = 0,8 − 0,5·0,64 = 0,48; *D*(0,48; 0,5) = 0,24, *d*′ = 0,48; Heun *x* = 0,8 − 0,5·(1/2)(0,64 + 0,48) = 0,52. 0,4800 yalnız Euler'dir. 0,5060 tam çözümdür (0,8√(0,5)/√(1,25)). 0,5600 = 0,8 − 0,5·0,48 yalnız ikinci eğimi kullanmaktır; iki eğimin ortalaması alınmamıştır.

**Soru 3: b)** Doğru: Her *σ*ᵢ₊₁ ≠ 0 adımı 2 çağrıdır; *i* = 0, …, 8 için 9·2 = 18. Son adım (*σ*₁₀ = 0) Euler'dir: 1 çağrı. Toplam 2*N* − 1 = 19. 10 Euler'in değeridir. 20 son adımı da Heun sanmaktır (*σ* = 0'da *ε* tanımsız). 18 son Euler çağrısını unutmaktır.

**Soru 4: d)** Doğru: DPM-Solver (4.1) ve (3.7) ile DDIM aynıdır; *e*ʰ = *σ*ₛ/*σ*ₜ kullanılınca Euler adımı çıkar (çıktı bölüm 4: 7,7×10⁻¹⁴ ve 2,7×10⁻¹⁴). Birinci seçenek yanlış: doğrusal kısım tam çözülür ama *ε* adım içinde sabit kalır; Teorem 3.2'ye göre *k* = 1 birinci mertebedir (Bölüm 5'te eğim −0,99). İkinci seçenek (4.1)'e aykırı. Üçüncü seçenek yanlış: Euler'in *σ* uzayı biçimi tam DDIM'dir; VP koordinatındaki saf Euler farklı bir yöntemdir (Bölüm 6'da ayrı eğri).

**Soru 5: a)** Doğru: Adım içinde sabit tutulan nicelik farklıdır; *ε*'yı sabitlersen üstel ağırlık `e^(−λ)`, *D*'yi sabitlersen `e^(−(λ_t−λ))` ile integral alınır. Birinci mertebede iki form da *x* + (*σ*ₜ − *σ*ₛ)*ε*'a iner. İkinci seçenek yanlış: ikisi de 2*N* − 1 çağrıdır. Üçüncü yanlış: ikisi de ODE çözücüdür. Dördüncü yanlış: ikisinde de ara nokta *λ*'da ortadadır (*σ*'da geometrik orta).

### Konu 5: Sınıflandırıcılı ve sınıflandırıcısız yönlendirme

#### Önce hatırla

**Soru 1.** `∇ln p_t (x_t) ≈ −ε_θ/√(1 − ᾱ_t) = −0,4/0,707107 = −0,565685` (Dhariwal ve Nichol, denklem (11)). Gürültü tahmini, skorun −√(1 − *ᾱ*ₜ) katıdır. Bu derste bu çeviriyi her adımda kullanırsın.

**Soru 2.** *x̂*₀ = (*x*ₜ − √(1 − *ᾱ*ₜ) *ε̂*)/√(*ᾱ*ₜ); *x*ₜ₋₁ = √(*ᾱ*ₜ₋₁) *x̂*₀ + √(1 − *ᾱ*ₜ₋₁) *ε̂* (DDIM (12), *σ* = 0). Adım yalnız *ε̂*'ya bağlıdır. Bu derste *ε̂* yerine yönlendirilmiş *ε̃* koyarsın; örnekleyici değişmez.

**Soru 3.** IS = exp(𝔼*x* KL(*p*(*y*|*x*) ‖ *p*(*y*))). KL = 0,9 ln 1,8 + 0,1 ln 0,2 = 0,368064; exp = 1,444935. Her örnek kendinden emin (düşük entropi) ve sınıflar dengeli ise IS büyür. Yönlendirme tam bunu yapar: bu yüzden IS artar.

#### Kendini sına

**Soru 1: c)** Doğru: `ε̃ = (1 + w)ε_c − wε_u = 3·0,30 − 2·0,10 = 0,70`. 0,50 *w* = 1 kullanmaktır (2·0,30 − 0,10). −0,30 iki tahmini yer değiştirmektir (3·0,10 − 2·0,30). 0,90 koşulsuz terimi çıkarmayı unutmaktır (3·0,30).

**Soru 2: b)** Doğru: `guidance_scale` *γ* = 1 + *w*'dır, *w* = 7,5 − 1 = 6,5. 7,5 *γ*'yı *w* sanmaktır. 8,5 ilişkiyi ters kurmaktır (*γ* = *w* + 1 yerine *w* = *γ* + 1). 0,75 birim karışıklığıdır; ölçeğin birimi yoktur, ilişki toplamsaldır.

**Soru 3: d)** Doğru: *p*² = (0,25; 0,09; 0,04), toplam 0,38; 0,25/0,38 = 0,657895. 0,8333 yalnız birinci ve üçüncü sınıfı normalize etmektir (0,25/0,30). 0,2500 normalize etmeyi unutmaktır. 0,5000 *s* = 1'dir. Büyük *s* en olası sınıfın payını büyütür (Dhariwal ve Nichol §4.3).

**Soru 4: a)** Doğru: `−(ε_c − ε_u)/σ_t = −0,30/0,6 = −0,50` (CFG §3.2). +0,50 işareti unutmaktır: skor, gürültü tahmininin eksi işaretlisidir. −0,30 *σ*ₜ'ye bölmeyi unutmaktır. −0,18 *σ*ₜ ile çarpmaktır (0,30·0,6).

**Soru 5: c)** Doğru: *v* = (*x* + (1 − *τ*)*s*)/*τ* olduğundan `v_c − v_u = ((1 − τ)/τ)(s_c − s_u) = 0,25·0,6 = 0,15`. 2,4 oranı ters almaktır (*τ*/(1 − *τ*) = 4). 0,12 *τ*'ya bölmeyi unutmaktır (0,2·0,6). 0,60 hız ve skoru aynı ölçekte saymaktır.

### Konu 6: Proje: Sıfırdan DDPM ve DDIM

#### Önce hatırla

**Soru 1.** `x_(t−1) = (1/√(α_t))(x_t − (β_t/(√(1 − ᾱ_t))) ε_θ (x_t, t)) + σ_t z`, *z* ∼ 𝒩(0, *I*) (DDPM (11) ve Algoritma 2). Ders 6.2, Konu 4'te *σ*ₜ² = *β*ₜ. Bu derste de öyle; *β̃*ₜ seçimi *η* = 1 DDIM'dir ve farklı bir örnekleyicidir (matematik, bölüm 3).

**Soru 2.** *η* = 0 iken *σ*ₜ = 0: güncelleme deterministiktir (DDIM (12), (16)). Eğitim hedefi ∑*t*γ*t* 𝔼‖εθ(*x**t*) − ε‖2 biçimindedir; *σ*'ya bağlı değildir. Ağ yalnız *q*(*x*ₜ|*x*₀) marjinallerine bağlıdır ve her *σ* aynı marjinalleri korur (DDIM §3.2, Lemma 1). Bu yüzden tek bir ağ, bütün örnekleyiciler için yeter.

**Soru 3.** *w* = 3. ε̃ = (1 + *w*) εθ(*x**t*, *c*) − *w* εθ(*x**t*, ∅) (CFG (6)). Bu derste her tabloda *w* ve 1 + *w* birlikte yazılır.

**Soru 4.** `FID = ‖μ_1 − μ_2‖^2 + Tr(Σ_1 + Σ_2 − 2(Σ_1 Σ_2)^(1/2))` (Heusel ve ark., (6)). Küçük *N*'de kovaryans kestirimi gürültülüdür; FID yukarı yanlıdır. Bu yüzden FID yalnız aynı *N* ile ve aynı öznitelik çıkarıcıyla karşılaştırılır.

#### Kendini sına

**Soru 1: c)** Doğru: *σ*² = ((1 − *ᾱ*ₜ₋₁)/(1 − *ᾱ*ₜ))(1 − (*ᾱ*ₜ/*ᾱ*ₜ₋₁)) = 0,36/0,64·0,4375 = 0,5625·0,4375 = 0,246094 (*σ* = 0,496078). 0,5625 ikinci çarpanı unutmaktır. 0,4375 birinci çarpanı unutmaktır. 0,3600 1 − *ᾱ*ₜ₋₁'dir; *σ*² bunun yalnız bir parçasıdır (yön katsayısının karesi 0,113906'dır, toplam 0,36).

**Soru 2: a)** Doğru: NFE = *S*×2 = 40 çağrı/örnek (*w* > 0 iken iki çağrı); 40×10 000 = 400 000. 200 000 CFG'nin ikinci çağrısını unutmaktır. 20 000 000 DDPM-1000'in iki katını hesaplamaktır. 40 örnek başına NFE'dir; toplam örnek sayısıyla çarpılmamıştır.

**Soru 3: b)** Doğru: `(1 + w)ε_c − wε_u = 2,5·0,6 − 1,5·0,2 = 1,5 − 0,3 = 1,2`. 1,5 koşulsuz terimi çıkarmayı unutmaktır. 0,9 yalnız `wε_c`'dir. 1,8 işaret hatasıdır (+*wε*ᵤ).

**Soru 4: d)** Doğru: ortalama 5,4; kareler toplamı 0,16 + 0 + 0,16 = 0,32; *s* = √(0,32/2) = 0,4. 0,1600 varyanstır. 0,2309 standart hatadır (0,4/√3). 0,3266 *N* paydalı std'dir (√(0,32/3)); üç örnekte küçük kalır.

**Soru 5: c)** Doğru: üretilenler test ile aynı mertebede (8,57 ve 8,48) ve kopya bölgesinden (1,40) çok uzak. Ezberleyen model kopya bölgesine yaklaşırdı. Sınır: piksel uzaklığı kaydırılmış kopyayı kaçırır. İlk seçenek ters okumadır. İkinci seçenek uzaklığı kalite sanmaktır. Dördüncü seçenek FID'in ezberlemeyi ölçmediğini unutur: ezberleyen model de düşük FID verir.

## Ders özeti

- Skor normalleştirme sabitinden bağımsızdır: *x* = 3'te ln *p̃* üç sabit için −7,407755, −0,5 ve 1,445910 verir, skor üçünde de −0,5'tir. Langevin'de η = 0,5 için varyans 1/(1 − 0,5/4) = 1,142857'ye gider; 400 000 zincirde ölçülen 1,1443'tür. Açık skor eşlemesi 0,125 verir (kod 0,124954).
- VP-SDE'de β(*t*) = 0,1 + 19,9*t* için *t* = 0,5'te β = 10,05, *B* = 2,5375, ortalama çarpanı 0,281183 ve varyans 0,920936'dır. DDPM ile fark *N* = 1000'de en çok 0,000993'tür; her on kat artışta on kat düşer (*O*(1/*N*)).
- *x̂*0 = 0,872792 olduğunda tek DDIM adımı η = 0'da *x**t*−1 = 0,959535 verir; η = 1'de belirleyici kısım 0,870092'dir. Üç parçanın kare toplamı 0,8 + 0,05 + 0,15 = 1'dir. η = 1, DDPM sonsalıyla aynıdır.
- σ = 2 ve σd = 0,5 için *c*skip = 0,058824, *c*out = *c*in = 0,485071 ve λ*c*out² = 1'dir. σ = 2'den 1'e bir adımda tam değer 0,813489'dur; Euler 0,794118 (hata −0,019372), Heun 0,829412 (hata +0,015923) verir.
- İki sınıflı örnekte *p*(+|*x*) = 0,804430 ve sınıflandırıcı gradyanı 0,276578'dir; Bayes ayrışımı ve örtük sınıflandırıcı aynı sayıyı verir. ε̃ değeri *w* = 0, 1, 3, 7 için 0,207107; 0,011536; −0,379604; −1,161885'tir.
- Proje örneğinde (ᾱ*t* = 0,5, ᾱ*t*−1 = 0,8, *xt* = 1) η = 0, 0,5, 1 için *x**t*−1 = 1,086026; 1,165210; 1,190232 olur. Ağın tahmin terimi 0,178885'ten 0,089443'e küçülür, rastgele terim 0'dan 0,193649'a büyür.

## Gezinme

- Önceki ders: Derin Öğrenme 6.2 — Difüzyon: DDPM (yakında)
- Sonraki ders: Derin Öğrenme 6.4 — Flow matching ve rectified flow (yakında)
- Aşama dizini: [Derin Öğrenme 6 — Üretken modeller ve 3B görü: dizin](https://rose-omer.github.io/ml-yol-haritasi/asama-6/index.html)
- Kod (depo): [https://github.com/rose-omer/ml-yol-haritasi](https://github.com/rose-omer/ml-yol-haritasi)

## Kaynaklar

Kaynak 1: [Song ve Ermon, Generative Modeling by Estimating Gradients of the Data Distribution (NCSN, 2019)](https://arxiv.org/abs/1907.05600) — Konu 1: §2.1: denklem (1) örtük skor eşleme, (2) DSM, (3) dilimli skor eşleme; §2.2: denklem (4) Langevin güncellemesi; §3.1: manifold varsayımı; §3.2.1: düşük yoğunlukta skor kestirimi; §3.2.2: Langevin'in yavaş karışması ve ağırlık körlüğü; §4.1: gürültü düzeyleri ve NCSN; §4.2: denklem (5)-(6), *λ*(*σ*) = *σ*²; §4.3: Algoritma 1 (tavlanmış Langevin) ve *α*ᵢ seçimi; Ek B: toy deneyin ayarları (*T* = 1000, *ε* = 0,1; *T* = 100, *L* = 10). Konu 2: denklem (1) DSM, (4) Langevin, (5)-(6) çok düzeyli kayıp ve *λ*(*σ*) = *σ*².

Kaynak 2: [Song ve Kingma, How to Train Your Energy-Based Models (2021)](https://arxiv.org/abs/2101.03288) — Konu 1: denklem (4): olabilirlik gradyanı; denklem (5): `∇ln p_θ = −∇E_θ`; denklem (6): Langevin MCMC; §4: denklem (7) Fisher uzaklığı ve (8) örtük skor eşleme (işaret notu için bölüm 4); §4.1: DSM, denklem (9)-(11); §4.2: dilimli skor eşleme.

Kaynak 3: [Luo, Understanding Diffusion Models: A Unified Perspective (2022)](https://arxiv.org/abs/2208.11970) — Konu 1: Tweedie formülü: denklem (131)-(133); gürültü ile skor eşitliği: denklem (149)-(150). Konu 2: Tweedie ve skor-gürültü eşitliği: denklem (131)-(133) ve (149)-(150).

Kaynak 4: [Ho, Jain ve Abbeel, Denoising Diffusion Probabilistic Models (2020)](https://arxiv.org/abs/2006.11239) — Konu 1: denklem (4) *q*(*x*ₜ|*x*₀); denklem (11) ve Algoritma 2 (bölüm 7'deki skor biçiminin dayanağı); denklem (14) *L*ₛᵢₘₚₗₑ. Konu 2: denklem (4) *q*(*x*ₜ|*x*₀); denklem (11) ve Algoritma 2; denklem (14) *L*ₛᵢₘₚₗₑ. Konu 3: denklem (4) *q*(*x*ₜ|*x*₀); (6)-(7) sonsal ortalaması ve varyansı; (11) ve Algoritma 2; (14) *L*ₛᵢₘₚₗₑ. Konu 4: (4) *q*(*x*ₜ|*x*₀); doğrusal *β* takvimi (§4). Konu 5: (4) *q*(*x*ₜ|*x*₀). Konu 6: §2: (4) *q*(*x*ₜ|*x*₀), (6)-(7) sonsal; §3.2: *σ*ₜ² seçimleri ve (11); §3.4: (14) *L*ₛᵢₘₚₗₑ, Algoritma 1 (eğitim), Algoritma 2 (örnekleme); §4: *T* = 1000, doğrusal *β*ₜ.

Kaynak 5: [Song, Sohl-Dickstein, Kingma, Kumar, Ermon ve Poole, Score-Based Generative Modeling through Stochastic Differential Equations (ICLR 2021)](https://arxiv.org/abs/2011.13456) — Konu 2: §2.1: NCSN, denklem (1)-(2); §2.2: DDPM, (3)-(4); §3.1: SDE (5); §3.2: ters-zaman SDE (6); §3.3: skor tahmini (7); §3.4: VE (8)-(9), VP (10)-(11), sub-VP (12); §4.1-4.2: çözücüler ve tahmin-düzelt; §4.3: olasılık akışı (13), olabilirlik, kodlama; §5: koşullu üretim (14). Ek A: genel SDE (15)-(18); Ek B: VE/VP türetmesi (20)-(26) ve çekirdekler (29); Ek C: *β* takvimi (32)-(33), *ε*; Ek D.1: olasılık akışı türetmesi (35)-(37); D.2: olabilirlik (38)-(40); Ek E: reverse diffusion (45)-(46); Ek G: PC Algoritma 1-5. Konu 3: olasılık akışı ODE'si (13); Ek D.1: türetme (35)-(37); VE ve VP SDE (8)-(11). Konu 4: olasılık akışı ODE'si (13); Ek D.1: türetme.

Kaynak 6: [Dinh, Sohl-Dickstein ve Bengio, Density Estimation using Real NVP (2016)](https://arxiv.org/abs/1605.08803) — Konu 2: §3.3: değişken değişimi ve log-det; bu dersin "anlık değişken değişimi" bölümünün Ders 6.1, Konu 5 bağlantısı.

Kaynak 7: [Song, Meng ve Ermon, Denoising Diffusion Implicit Models (ICLR 2021)](https://arxiv.org/abs/2010.02502) — Konu 3: §2: DDPM, (1)-(5); §3.1: `q_σ`, (6)-(8); §3.2: üretici süreç ve Teorem 1, (9)-(11); §4.1: DDIM güncellemesi (12); §4.2: hızlandırılmış süreç; §4.3: nöral ODE ile ilişki, (13)-(15), Önerme 1; §5: deneyler, (16), Tablo 1-2, Şekil 3-6. Ek B: Lemma 1 (22)-(28), Teorem 1 ispatı (29)-(35), Önerme 1 ispatı (36)-(51); Ek C.1: hızlandırılmış örnekleme (52)-(56); Ek D.2: alt dizi seçimi; Ek D.3: *σ̂* ve *η* güncellemeleri; Ek D.5: küresel ara değerleme (67). Konu 4: (12) DDIM güncellemesi; §4.3: ODE ile ilişki. Konu 5: (12) DDIM güncellemesi. Konu 6: §3.1: (7); §4.1: (12); §5: (16) (*η*); §4.2: alt dizi *τ*; §5.1: Tablo 1 (CIFAR-10 ve CelebA FID, *η* ve *σ̂*); Ek B: Lemma 1; Ek C.1.

Kaynak 8: [Heusel ve ark., GANs Trained by a Two Time-Scale Update Rule (2017)](https://arxiv.org/abs/1706.08500) — Konu 3: FID (Ders 6.1, Konu 1); bu derste MNIST öznitelikleriyle. Konu 5: ve [Salimans ve ark., Improved Techniques for Training GANs (Inception Score)](https://arxiv.org/abs/1606.03498) — ölçütler (Ders 6.1, Konu 1). Konu 6: FID tanımı, (6).

Kaynak 9: [Karras, Aittala, Aila ve Laine, Elucidating the Design Space of Diffusion-Based Generative Models (NeurIPS 2022)](https://arxiv.org/abs/2206.00364) — Konu 4: §2: ODE ve skor, (1)-(4), Şekil 1; §3: Heun, Algoritma 1, ızgara (5); §4: stokastik örnekleyici, (6), Algoritma 2; §5: ön koşullandırma (7), (8), Tablo 1-2; Ek B.1-B.2: (9)-(39); Ek B.6: (105)-(136).

Kaynak 10: [Lu, Zhou, Bao, Chen, Li ve Zhu, DPM-Solver: A Fast ODE Solver for Diffusion Probabilistic Model Sampling in Around 10 Steps (NeurIPS 2022)](https://arxiv.org/abs/2206.00927) — Konu 4: §2: (2.1)-(2.7); §3.1: Önerme 3.1, (3.1)-(3.4); §3.2: (3.5)-(3.7), Algoritma 1 (DPM-Solver-2), Teorem 3.2; §4.1: DDIM = DPM-Solver-1, (4.1); Ek A-B: kanıtlar.

Kaynak 11: [Ho ve Salimans, Classifier-Free Diffusion Guidance (2022)](https://arxiv.org/abs/2207.12598) — Konu 5: §2: *ε*-parametreleme ve kayıp (5); §3.1: sınıflandırıcı yönlendirmesi, *p̃* ∝ *p*(*x*|*c*) *p*(*c*|*x*)ʷ; §3.2: Algoritma 1 (eğitim), Algoritma 2 (örnekleme), (6), örtük sınıflandırıcı; §4.1: Tablo 1, Şekil 3 ve 6 (aşırı doygunluk); §4.2: `p_(uncond)`; §5: tartışma (iki geçiş maliyeti). Konu 6: §3.2: Algoritma 1 (eğitim), Algoritma 2 (örnekleme), (6); §4.2: `p_(uncond)`.

Kaynak 12: [Dhariwal ve Nichol, Diffusion Models Beat GANs on Image Synthesis (NeurIPS 2021)](https://arxiv.org/abs/2105.05233) — Konu 5: §4.1: (2)-(10), Algoritma 1; §4.2: (11)-(14), Algoritma 2 (DDIM için sınıflandırıcı yönlendirmesi); §4.3: ölçek *s*, *p*(*y*|*x*)ˢ; Ek H: (2)'nin kanıtı.

Kaynak 13: [Lipman ve ark., Flow Matching for Generative Modeling (2022)](https://arxiv.org/abs/2210.02747) — Konu 5: zaman kuralı *t* = 0 gürültü, *t* = 1 veri; hız alanı Ders 6.4'te türetilir.

Takıldığın adımı yorumlara yaz; ders numarasını ve adımı belirt.
