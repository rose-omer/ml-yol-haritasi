# Derin Öğrenme 7.9 — Mekanistik yorumlanabilirlik: artık akış, indüksiyon başlığı ve SAE

Derin Öğrenme Türkçe · Aşama 7 · Ders 7.9 · Okuma süresi: yaklaşık 78 dk

**Bu dersin sonunda:**

- Artık akışı bileşenlerin toplamı olarak ayrıştırır, logit merceğini ve doğrudan logit katkısını (DLA) hesaplarsın.
- Dikkat başlığının QK ve OV devrelerini, indüksiyon başlığını ve indüksiyon puanını elle çıkarırsın.
- Aktivasyon yamamayı (temiz ve bozuk girdi, logit farkı ölçütü) ve sıfır ile ortalama ablation farkını nedensel yorumla açıklarsın.
- Süperpozisyon hipotezini ve çok anlamlı nöronları üç öznitelik, iki boyutlu örnekte gösterir, seyrek otokodlayıcının (SAE) kaybını hesaplarsın.
- TransformerLens ile indüksiyon başlıklarını puanlar, aktivasyon yamar ve küçük bir SAE eğitirsin.

## Bu derste

- Konu 1: Mekanistik yorumlanabilirliğe giriş

## Konu 1: Mekanistik yorumlanabilirliğe giriş

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 0007).** Pre-norm bir bloğun artık akışa yazdığı iki terim nedir? *L* blok sonunda `x_L` nasıl yazılır?

**Soru 2 (Ders 0003-0004).** Tek bir dikkat başlığı çıktısını yaz. Başlıklar nasıl birleşir?

**Soru 3 (Ders 0008).** Dil modeli kaybı hangi birimde? Düzgün tahminin kaybı nedir (*V* = 50257)?

### Neden gerekli

Ölçüt skoru bir modelin *ne* yaptığını söyler. *Nasıl* yaptığını söylemez. Üç sorun çıkar:

- **Aynı doğruluk, farklı mekanizma.** İki model aynı skoru verir; biri ezber yapar, biri algoritma öğrenmiştir. Dağılım kayınca ayrışırlar. İçerideki hesabı okumadan hangisinin hangisi olduğunu bilemezsin.
- **Korelasyon nedensellik değildir.** "Bu nöron şu kavramda ateşleniyor" bir gözlemdir. "Bu bileşeni çıkarınca davranış bozuluyor" bir müdahaledir. Mekanistik yorumlanabilirlik (kısaca MI) ikincisini ister: iddia, bileşene yapılan müdahaleyle sınanır.
- **Birim sorunu.** Nöron, başlık, katman ya da vektör yönü: analiz birimi belli değildir. Nöronlar çoğu zaman tek kavram taşımaz. SAE bu yüzden gerekir: birimi öğrenilmiş bir tabana taşır.

Görüntü işleme tarafından bağ: Aşama 5, Ders 0010'da gradyan tabanlı yorumlama (girdiden çıktıya atıf) var. Bu ders ters yönde çalışır: girdiyi sabit tutar, modelin *içindeki* yolu keser ve yeniden bağlar. Sınırı baştan söyleyelim: bu ders GPT-2 small (12 katman) ve 11 milyon parametreli bir GPT üzerinde çalışır; küçük modelde bulunan devre, büyük modelin devresi olmak zorunda değildir.

### Sezgi

Ön koşul: Ders 0007 (artık akış, pre-norm blok). Fikir: transformer, bir **artık akış** etrafında dönen bir hatta benzer. Her başlık ve her MLP bu hattan okur, hatta toplar. Hat ortak olduğu için her bileşenin katkısı ayrı ayrı yazılıp okunabilir. Üç araç ailesi çıkar:

- **Oku.** Akışın bir noktasını son LayerNorm ve açma matrisinden geçir (logit merceği). Bir bileşenin çıktısını doğrudan logit'e yansıt (DLA).
- **Müdahale et.** Bir bileşenin çıktısını başka çalıştırmanın değeriyle değiştir (aktivasyon yamama), sıfırla ya da ortalamaya çek (ablation). Sonuç değişirse bileşen nedensel olarak önemlidir.
- **Taban bul.** Akışta tek anlamlı yönleri ara. Nöron tabanı çoğu zaman çok anlamlıdır (polysemantic). SAE, akışı seyrek ve aşırı tam bir sözlükle yeniden yazar.

![Artık akış: gömme ve konum, her blokta dikkat ve MLP çıkışlarının toplanması, son LayerNorm ve açma matrisi; logit merceği, DLA ve yamama noktaları](gorsel/k1-sek-01.png)

*Şekil 1. Artık akış ve üç okuma noktası. Bileşenler hatta yalnız toplandığı için toplam, terimlere ayrılır; her terim ayrı ayrı okunur ya da değiştirilir. Model: GPT-2 small, *L* = 12 blok, her blokta 12 başlık.*

**İndüksiyon başlığı.** Dizide `[A][B] … [A]` görünce `[B]`'yi tahmin eden devre. İki başlık gerekir. Birinci başlık (önceki-token başlığı) her konuma "benden önceki token buydu" bilgisini yazar. İkinci başlık (indüksiyon başlığı) bu bilgiyi anahtar olarak okur: şimdiki token `A` ise, önceki token'ı `A` olan konuma, yani `B`'ye bakar ve `B`'yi kopyalar (2209.11895, "Induction Heads" bölümü).

![İndüksiyon devresi: önceki-token başlığı B konumuna A bilgisini yazar; indüksiyon başlığı ikinci A'dan B'ye bakar ve B'yi kopyalar](gorsel/k1-sek-02.png)

*Şekil 2. İndüksiyon devresi (2209.11895, "Induction Heads"). İki başlık, farklı katmanlarda: ilki bilgiyi taşır, ikincisi o bilgiyle arar ve kopyalar. Başlık adları GPT-2 small ölçümümüzden gelir (Bölüm 4-5).*

**Süperpozisyon.** Model, boyutundan çok sayıda özniteliği temsil etmek isterse, öznitelikleri tam dik olmayan yönlere koyar. Öznitelikler seyrek ise (aynı anda azı etkin), girişim nadiren olur ve ReLU negatif girişimi keser. Sonuç: bir nöron birden çok kavrama tepki verir (çok anlamlı). SAE bu yönleri geri bulmaya çalışır.

![Seyrek otokodlayıcı: x, M ile çarpılıp ReLU'dan geçer, seyrek c çıkar, M'nin devriği ile x şapka yeniden kurulur; kayıp iki terim](gorsel/k1-sek-03.png)

*Şekil 3. Seyrek otokodlayıcı (2309.08600 §2). Girdi bir artık akış vektörüdür; hedef onu az sayıda sözlük yönünün toplamı olarak yazmaktır.*

### Matematik: adım adım

#### 1. Artık akışın ayrışması (kod: bölüm 1)

GPT-2 bloğu: `x_mid^ℓ = x^(ℓ−1) + a^ℓ`, `a^ℓ = Attn_ℓ (LN_1 (x^(ℓ−1)))`; `x^ℓ = x_mid^ℓ + m^ℓ`, `m^ℓ = MLP_ℓ (LN_2 (x_mid^ℓ))`. ℓ üzerinde toplayınca ara terimler birbirini götürür (telescope):

![Formül: x^{L} = x^{0} + \sum_{\ell=1}^{L}\bigl(a^{\ell} + m^{\ell}\bigr),\qquad x^{0} = e(t) + p(i).](gorsel/k1-form-01.png)

*e* token gömmesi, *p* konum gömmesidir. GPT-2 small'da *L* = 12: 2 + 12 + 12 = 26 terim. Dikkat çıktısı başlıklara da ayrılır. `z^(ℓ,h)` başlık *h*'nin değer ortalaması, `W_O^(ℓ,h)` çıktı matrisinin o başlığa ait *d*ₕ satırıdır:

![Formül: a^{\ell} = \sum_{h=1}^{H} z^{\ell,h} W_O^{\ell,h} + b_O^{\ell}.](gorsel/k1-form-02.png)

Kanıt: `concat(z^1, …, z^H) W_O` çarpımında `W_O`'yu *H* satır bloğuna böl; blok çarpımı toplama döner. Bu durumda başlık düzeyinde terim sayısı 2 + 144 + 12 + 12 = 170 (gömme, konum, 144 başlık, 12 MLP, 12 `b_O` vektörü). Kodda 26 terimlik toplam `resid_post[11]` ile karşılaştırılır.

**Logit.** LayerNorm LN(*x*) = *γ*⊙(*x* − *μ*)/*σ* + *β*, σ = √(ort((x−μ)²) + ε). Logit `z = W_U^T LN(x^L) + b_U`. *γ* ve *β* sabit olduğundan açma matrisine katlanır: `W̃_U = diag(γ)W_U`, `b̃_U = b_U + W_U^T β`. TransformerLens uyumluluk kipi bunu yapar (GPT-2'de `b_U` yoktur; çıktıdaki sıfır olmayan `b̃_U` katlanmış *β*'dır). Ayrıca yazan matrisleri ortalar: her bileşen *C*(*v*) = *v* − *v̄***1** biçiminde yazılır; LN zaten ortalamayı çıkardığı için logit değişmez. Sonuç:

![Formül: z = \frac{1}{\sigma}\,\tilde W_U^\top\, C(x^{L}) + \tilde b_U = \frac{1}{\sigma}\sum_i \tilde W_U^\top C(v_i) + \tilde b_U,](gorsel/k1-form-03.png)

*v*ᵢ 26 (ya da 170) terimden biridir. *σ* tüm terimlerin toplamından gelen tek sayıdır; bileşen başına değil. Bu yüzden toplama *σ* *sabit tutularak* doğrusaldır.

#### 2. Logit merceği ve doğrudan logit katkısı (kod: bölüm 2-3)

**Logit merceği.** Akışın ℓ. durumunu son LN ve açma ile oku: `z^ℓ = W̃_U^T C(x^ℓ)/σ(x^ℓ) + b̃_U`, `p^ℓ = softmax(z^ℓ)`. Hedef token'ın sırası `r_ℓ = 1 + #{k: p_k^ℓ > p_(hedef)^ℓ}`. Son durumda *z*¹² modelin kendi logit'idir (kodda fark 2·10⁻⁶ düzeyinde). Ara durumlar için açma matrisi o katmanın tabanına ayarlanmadığından lens bir *okumadır*, nedensel iddia değildir (hatalar bölümü).

**DLA.** IOI görevinde ölçüt: logit farkı `LD = z_IO − z_S` (IO: ad verilen kişi, S: özne). Yön vektörü `w = W̃_U[: , IO] − W̃_U[: , S]`. Bölüm 1'deki toplamdan:

![Formül: \text{LD} = \sum_i d_i + \Delta b,\qquad d_i = \frac{w^\top C(v_i)}{\sigma},\qquad \Delta b = \tilde b_{U,\text{IO}} - \tilde b_{U,\text{S}}.](gorsel/k1-form-04.png)

Bileşen *i* için *d*ᵢ > 0 ise o bileşen IO'yu S'ye göre yükseltir. Bu *doğrudan* etkidir: bileşenin akışa yazdığı vektörün logit'e dolaysız yansıması. Bileşenin sonraki katmanları değiştirerek yaptığı dolaylı etki toplamda yoktur; onu yamama ölçer.

#### 3. QK ve OV devreleri; K-bileşimi (kod: bölüm 5)

Başlık *h*, LN sonrası girdi *n*ᵢ. Skor ve desen:

![Formül: s_{ij} = \frac{(n_iW_Q + b_Q)(n_jW_K + b_K)^\top}{\sqrt{d_h}},\qquad A = \text{softmax}\bigl(s + \text{maske}\bigr).](gorsel/k1-form-05.png)

Çıktı: `z_i = Σ_j A_ij(n_j W_V + b_V)`, akışa yazılan `r_i = z_i W_O`. Doğrusal cebirle:

![Formül: r_i = \sum_{j\le i} A_{ij}\; n_j\,\underbrace{W_VW_O}_{W_{OV}} + b_VW_O.](gorsel/k1-form-06.png)

`n_i W_Q W_K^T n_j^T = n_i W_QKn_j^T` ve `W_QK = W_Q W_K^T` (bias terimleri hariç). İki matris de 768×768 görünür ama rütbesi ≤ *d*ₕ = 64 (kodda ölçülen rütbe 64). Yorum: `W_QK` *nereye bakılacağını* (hangi *i*, *j* çifti), `W_OV` *bakılan konumdan ne taşınacağını* belirler. İkisi birbirinden bağımsız okunabilir; kodda üç özdeşlik sayıyla doğrulanır: *z* = *Av*, `v = nW_V + b_V`, *A* = softmax(maske(*qk*ᵀ/√(*d*ₕ))).

**K-bileşimi.** Daha erken bir başlık *h*₁ akışa `r_j^((1)) = n_j W_OV^((1))` yazar. Sonraki başlık *h*₂ bu akışı LN ile okur (LN ölçeğini yok sayıyoruz). Anahtarında ek terim: `(r_j^((1)))W_K^((2))`. Skora girişi:

![Formül: n_i\,W_{QK}^{(2)}\,\bigl(n_jW_{OV}^{(1)}\bigr)^{\top} = n_i\,\bigl[W_{QK}^{(2)}\,W_{OV}^{(1)\top}\bigr]\,n_j^\top.](gorsel/k1-form-07.png)

Bileşim skoru: `κ = ‖W_QK^((2)) W_OV^((1)T)‖_F/‖W_QK^((2))‖_F‖W_OV^((1))‖_F ∈ [0, 1]`. *κ* büyükse *h*₁'in yazdığı yön, *h*₂'nin sorgu-anahtar eşleşmesine güçlü girer. Bu ölçü ağırlıklardan hesaplanır, veri gerektirmez. (Skor tanımı "A Mathematical Framework for Transformer Circuits" makalesinin fikridir; makale bu derse indirilmedi, tanımı yukarıda türettik ve kendi ölçümümüzü yazdık.)

#### 4. İndüksiyon başlığı ve bağlam içi öğrenme (kod: bölüm 4, 7)

Tanım (2209.11895): `[A][B] … [A] → [B]` örüntüsünde iki özellik. *Prefix matching*: başlık, şimdiki token'dan önce *aynı token'ın geldiği yerin ardındaki* konuma bakar. *Copying*: başlığın çıktısı, baktığı token'ın logit'ini yükseltir. Test dizisi: [BOS] *X* *X* (*X*, *L* rastgele token). *X*ⱼ'nin ilk kopyası konum *j*, ikinci kopyası konum *L* + *j* (*j* = 1..*L*). İkinci kopyada sorgu *q* = *L* + *j*; indüksiyonun gösterdiği anahtar, ilk kopyada *X*ⱼ₊₁'in konumu *j* + 1 = *q* − (*L* − 1). Puan:

![Formül: S_{\text{ind}}(h) = \frac{1}{L-1}\sum_{q=L+1}^{2L-1} A_h[\,q,\; q-(L-1)\,],\qquad S_{\text{önc}}(h) = \overline{A_h[\,q,\,q-1\,]}.](gorsel/k1-form-08.png)

Ders 0007'nin dikkat çıktısı *A* ile aynı (sorgu satırı, anahtar sütunu). *q* = 2*L* toplamda yoktur: ilk kopyada `X_L`'den sonra token olmadığından o sorgunun hedefi tanımsızdır.

Kopyalama için başlığın *doğrudan* logit katkısı (Bölüm 2'nin yöntemi): hedef *t* = *X*ⱼ₊₁ için `w = W̃_U[:,t] − ort(W̃_U)` (sütun ortalaması çıkarılır: "tüm logit'lerin ortalamasına göre yükselme"), `d = w^T C(r_q)/σ`, ikinci yarının ortalaması.

Kayıp: konum *q*'da `ℓ_q = −ln p(t_(q+1) | t_(≤q))`. İlk yarı *q* = 1..*L* − 1 (rastgele; tahmin edilemez), ikinci yarı *q* = *L* + 1..2*L* − 1 (tahmin edilebilir). Fark, modelin bağlamdan öğrendiğinin ölçüsüdür. Doğal metinde 2209.11895 şu sayıyı kullanır: *bağlam içi öğrenme puanı* = 500. token'ın kaybı − 50. token'ın ortalama kaybı (bağlam uzunluğu 512). Negatif ve büyük mutlak değer = bağlamdan çok yararlanma. Makale, indüksiyon başlıklarının oluştuğu anın bu puanın düştüğü ana denk geldiğini gösterir (Argument 1) ve ablation ile destekler (Argument 3). Makale bunu *dolaylı* kanıt olarak sunar; bu derste yalnız GPT-2 small'da başlık ablation'ının puana etkisini ölçeriz, eğitim sürecini incelemeyiz.

#### 5. Aktivasyon yamama ve ablation (kod: bölüm 6-7)

İki çalıştırma: *temiz* [BOS] *X* *X* ve *bozuk* [BOS] *X* *Y* (*Y* bağımsız rastgele). İkinci yarıda *q* = *L* + 1..2*L* − 1 için ölçüt: doğru token *X*ⱼ₊₁ ile bozuk çalıştırmadaki karşılığı *Y*ⱼ₊₁ arasında logit farkı

![Formül: m = \frac{1}{L-1}\sum_{q}\Bigl(z_q[X_{j+1}] - z_q[Y_{j+1}]\Bigr).](gorsel/k1-form-09.png)

Temiz çalıştırmada indüksiyon *X*ⱼ₊₁'i yükseltir: `m_(temiz)` büyük. Bozuk çalıştırmada ikinci yarının token'ları ilk yarıda yok: `m_(bozuk) ≈ 0`. Bileşen *c* için *yamama*: bozuk çalıştırmada *c*'nin çıktısını temiz çalıştırmadan al, `m_c` hesapla. Normalleşmiş etki

![Formül: E(c) = \frac{m_{c} - m_{\text{bozuk}}}{m_{\text{temiz}} - m_{\text{bozuk}}}.](gorsel/k1-form-10.png)

*E* = 0: *c*'nin temiz değeri bozuk çalıştırmayı hiç düzeltmiyor; *E* = 1: tek başına tam düzeltiyor. Bu *yeterlilik* (denoising) testidir. Ters yön (temiz çalıştırmaya bozuk değeri yamamak, noising) *gereklilik* testidir. İkisi aynı sonucu vermek zorunda değildir: yedek bileşenler varsa tek bir bileşen yeterli olmayabilir ve çıkarıldığında da başkası devralabilir. Nedensel yorum, yalnız bu müdahalenin tanımladığı soruya cevaptır: "bu istem çiftinde, bu ölçütte".

**Ablation.** Başlığın çıktısı *z* şu değerlerden biriyle değiştirilir: *sıfır* *z* ← 0; *ortalama* *z* ← *z̄* (aynı konumda, partideki ortalama). Sıfır, akışa hiç görülmemiş bir vektör sokar (başlık çıktısının ortalaması çoğu zaman sıfır değildir). Ortalama, başlığın girdiye bağımlı kısmını siler, ortalama katkısını bırakır. Bu ders aynı kümeyi ikisiyle ablate edip kaybı karşılaştırır.

#### 6. IOI görevi (kod: bölüm 3)

Örnek istem: "When Mary and John went to the store, John gave a drink to" → " Mary". IO = Mary, S = John. Dolaylı nesne tanıma devresi (Wang ve ark., "Interpretability in the Wild", 2022; bu derste okunmadı, adla anılır) GPT-2 small'da ad taşıyıcı (name mover) başlıkları, bunları bastıran negatif ad taşıyıcıları ve daha erken kümeler tanımlar. Biz yalnız DLA'yı çalıştırıp bu başlıkların *doğrudan* katkı sıralamasında çıkıp çıkmadığına bakarız. Devrenin tamamını kurmak (tekrar eden ad, S-inhibition, indüksiyon başlıkları) bu dersin dışındadır.

#### 7. Süperpozisyon (kod: bölüm 8)

*n* öznitelik `x∈ℝ_(≥0)ⁿ`, m < n boyut. Sıkıştırma *h* = *Wx* (`W∈ℝ^(m× n)`), açma *x̂* = ReLU(*W*ᵀ*h* + *b*). Gram matrisi *G* = *W*ᵀ*W*: *G*ᵢᵢ = ‖*w*ᵢ‖², *G*ᵢⱼ = *w*ᵢ·*w*ⱼ girişimdir. Yalnız öznitelik *i* etkinse (*x* = *e*ᵢ): *x̂*ₖ = ReLU(*G*ₖᵢ + *b*ₖ). `G_(ki) < 0` ise ReLU keser; *G*ₖᵢ > 0 ise *k*'ya hayalet bir etkinlik sızar. İki öznitelik birlikte etkinse girişim toplanır. Beklenen hata, "birlikte etkin" olasılığıyla (seyreklik *S*, etkin olasılığı 1 − *S*) artar; bu yüzden seyrek öznitelikler süperpozisyona uygundur. Elle örnek 3 öznitelik, 2 boyut, 120° aralık: aşağıda.

#### 8. Seyrek otokodlayıcı (kod: bölüm 9)

2309.08600 §2, (1)-(4): *c* = ReLU(*Mx* + *b*), *x̂* = *M*ᵀ*c*, kayıp

![Formül: \mathcal L(x) = \lVert x - \hat x\rVert_2^2 + \alpha\,\lVert c\rVert_1,](gorsel/k1-form-11.png)

`M∈ℝ^(d_(hid)× d)`, satırları birim norm (makale: "M is normalised row-wise"), ağırlıklar bağlı (kodlayıcı = açıcının devriği). Bizde *d* = 384, `d_hid = 4d = 1536` (*R* = 4).

*Neden satır normu 1?* Norm serbest olsaydı *M* → *sM*, *c* → *c*/*s* yeniden kurmayı değiştirmez ve ‖*c*‖₁ *s* kat küçülür: kayıp, sözlük normunu büyüterek sonsuza kadar düşer. Birim norm bu açığı kapatır. *Neden ℓ₁?* ℓ₀ türevsizdir; ℓ₁ en yakın dışbükey vekildir ve makale bunun sağlam öznitelikleri geri getirdiğini belirtir. Bedeli: ℓ₁ katsayıları sıfıra doğru küçültür, yeniden kurma eksik kalır; sağlam sonuç *α* taramasıyla görülür.

**Ölçüt dörtlüsü** (kod: `degerlendir`): (1) yeniden kurma hatası ort(‖ x − x̂‖²) (veri *E*‖*x*‖² = 1 olacak biçimde ölçeklenir, böylece MSE oransaldır); (2) `L₀ = ort(#{i: cᵢ > 0})`; (3) ölü öznitelik sayısı (eğitim kümesinde hiç etkin olmayan); (4) kurtarılan CE: SAE'yi GPT'nin ortasına yerleştirip (*x* → *x̂*) dil modelleme kaybı `CE_SAE` ölç; artık akışı ortalama vektörle değiştirmenin kaybı `CE_abl`, bozulmamış model `CE_(temiz)`:

![Formül: R = \frac{\text{CE}_{\text{abl}} - \text{CE}_{\text{SAE}}}{\text{CE}_{\text{abl}} - \text{CE}_{\text{temiz}}}.](gorsel/k1-form-12.png)

*R* = 1: SAE akışın dil modeli için gereken her şeyini korur. *R* ve *L*₀ birlikte okunur (hatalar bölümü).

**Öznitelik yorumu.** Her öznitelik için en büyük etkinlikli örnekleri (token ve bağlam) listeleriz. *Token saflığı* (bu dersin kendi kaba ölçüsü): en büyük 20 etkinlikte en sık token'ın payı. Nöron tabanı (akışın 384 koordinatı) ve rastgele döndürülmüş taban aynı ölçüyle karşılaştırılır; böylece "SAE daha tek anlamlı" iddiası bir taban çizgisine karşı sınanır.

#### 9. Araçlar (kod: bölüm 0)

**TransformerLens 4.** Kurulu sürüm 4.4.1. `HookedTransformer` 4.0'da kaldırıldı; çalıştırınca `ImportError` verir. Yerine `TransformerBridge.boot_transformers("gpt2")` ve `enable_compatibility_mode()` (LN katlama, yazma ağırlıklarını ortalama; TL 3 ile eşdeğer sayılar). Kullandığımız arayüz: `run_with_cache(tok, names_filter=...)` etkinleştirmeleri sözlüğe alır (adlar `blocks.5.attn.hook_z`, `blocks.5.attn.hook_pattern`, `blocks.5.hook_resid_post`, `hook_embed`, `hook_pos_embed`); `run_with_hooks(tok, fwd_hooks=[(ad, kanca)])` bir etkinleştirmeyi değiştirir; ağırlıklar `model.W_Q`, `W_K`, `W_V`, `W_O` (katman, başlık, ...), `W_U`, `b_U`.

**SAELens ve Gemma Scope.** Bu makinede *çalıştırılmadı*: SAELens kurulu değil, Gemma 2 ve hazır SAE ağırlıkları indirilmedi, Gemma Scope makalesi okunmadı. Dolayısıyla bu dersin hiçbir sayısı onlardan değildir. Hazır SAE kullanmanın mantığı bu dersteki SAE ile aynıdır: dil modelini bir katmanda kes, akışı SAE'den geçir, etkin öznitelikleri ve CE kurtarmayı ölç. Kendi eğittiğin SAE ile hazır SAE arasındaki fark ölçektir (model boyu, sözlük boyu, eğitim token'ı).

**Çalışma sırası önerisi** (bu dersin önerisi; Neel Nanda'nın yol haritası bu derste okunmadı, ayrıntı için onun kendi yazısına bak): (1) TransformerLens'le GPT-2'de indüksiyon başlığı bul ve ablate et (bölüm 4-7); (2) IOI'yi yamamayla yeniden kur; (3) küçük bir modelde kendi eğittiğin görevin algoritmasını bul; (4) SAE ile öznitelik ara, her yorumu bir müdahaleyle sına.

### Elle örnek

#### A. Artık akışın terimleri (IOI istemi, 15 token, son konum)

26 terim: gömme, konum, 12 dikkat, 12 MLP. Normlar (kod çıktısı): gömme 2,5; konum 3,7; dikkat 0: 29,7; MLP 0: 26,3; dikkat 9: 57,8; MLP 11: 54,6; toplam ‖*x*¹²‖ = 477,8. Terimler toplamı *x*¹² ile 3,05·10⁻⁵ içinde eşit (en büyük eleman 187,7). Gömme ve konum kendi başına küçük; akışın büyüklüğü blok çıkışlarından gelir. `resid_mid[5] = resid_pre[5] + attn_out[5]` fark 0. Açma: LN sonrası `W̃_U` ile logit'e ayrışma, modelin logit'inden en çok 1,9·10⁻⁶ sapıyor.

#### B. Logit merceği: Mary ne zaman çıkıyor?

Hedef " Mary". Sıra: gömme 43 263; blok 0: 5565; blok 3: 1811; blok 7: 277; blok 8: 23; blok 9: 1 (*p* = 0,9984); blok 10: 1 (0,9685); blok 11: 1 (0,6770). En olası token blok 4-5'te " drink" (istemin içinden), blok 7'de " the", blok 8'de " them". Karar blok 9'da oluşuyor; son katmanlar güveni 0,998'den 0,677'ye *düşürüyor*. Bölüm 3'te negatif başlıklar (10.7, 11.10) bunu açıklayan adaylardır; bu derste bu bağı yamamayla sınamadık.

#### C. DLA toplamı

48 istemde ortalama LD = 1,576. Katkılar: gömme −0,002, konum −0,002, `b_O` −0,013, dikkat başlıkları toplamı +1,130, MLP toplamı +0,198, Δ*b* = +0,266. Toplam: −0,002 − 0,002 − 0,013 + 1,130 + 0,198 + 0,266 = 1,577 (yuvarlama; kod 1,5761 = 1,5761). En büyük başlık: 9.9 (+0,69, toplam dikkat katkısının %61'i), sonra 10.10, 10.6, 10.0, 9.6. En negatif: 10.7 (−0,34), 11.10 (−0,30). Δ*b*'nin payı 0,266/1,576 = %17: sapmayı unutmak LD'yi yüzde 17 eksik gösterir.

#### D. İndüksiyon puanı, *L* = 3

*X* = [7, 3, 9]. Dizi: `[BOS 7 3 9 7 3 9]` (konumlar 0..6). İkinci yarı sorguları *q* = 4, 5 (*L* + 1..2*L* − 1). *q* = 4: token 7 (*X*₁); anahtar *q* − (*L* − 1) = 4 − 2 = 2: token 3 (*X*₂), yani 7'nin ilk kopyada ardından gelen token. *q* = 5: token 3; anahtar 3: token 9. Hedefler *t*₅ = 3 ve *t*₆ = 9, yani anahtardaki token. İndüksiyon başlığı, *A*[4, 2] ve *A*[5, 3]'e ağırlık verir; puan bu iki ağırlığın ortalaması.

#### E. Süperpozisyon: 3 öznitelik, 2 boyut

*W*'nin sütunları 0°, 120°, 240° yönünde birim vektör. *G* = *W*ᵀ*W*: köşegen 1, dışı cos 120° = −0,5 (çıktı: `[[1, -0.5, -0.5], ...]`). *x* = (1, 0, 0): *h* = (1; 0), *x̂* = ReLU(*Ge*₁) = ReLU(1; −0,5; −0,5) = (1, 0, 0); hata 0. *x* = (1, 1, 0): *h* = *w*₁ + *w*₂ = (0,5; 0,866), *x̂* = ReLU(0,5; 0,5; −1) = (0,5; 0,5; 0); hata 0,5² + 0,5² = 0,5. Tek öznitelik etkinken 3 öznitelik 2 boyuta kayıpsız sığar; iki öznitelik birlikte etkinse hata çıkar.

#### F. SAE: 3 sözlük öğesi, 2 boyut

*M* satırları 0°, 120°, 240° (birim), *b* = 0, *α* = 0,1. *x* = (0,6; 0): *Mx* = (0,6; −0,3; −0,3), ReLU *c* = (0,6; 0; 0), *x̂* = (0,6; 0), yeniden kurma 0, ‖*c*‖₁ = 0,6, kayıp 0 + 0,1·0,6 = 0,06. *x* = (0,1; 0,9): *Mx* = (0,1; −0,05 + 0,7794 = 0,7294; −0,05 − 0,7794 = −0,8294); *c* = (0,1; 0,7294; 0), *x̂* = 0,1(1, 0) + 0,7294(−0,5; 0,866) = (−0,2647; 0,6317); yeniden kurma 0,3647² + 0,2683² = 0,1330 + 0,0720 = 0,2050; ‖*c*‖₁ = 0,8294; kayıp 0,2050 + 0,08294 = 0,2879. Sözlük *x*'in yönüne uymayınca hem yeniden kurma hem seyreklik cezası artar.

#### G. Yamama etkisinin hesabı ve logit merceği, ikinci istem

Temiz `m_(temiz) = 21,486`, bozuk `m_(bozuk) = 0,392`; payda 21,486 − 0,392 = 21,094. Başlık 5.1'i yamayınca *E* = 0,104: yamalı fark 0,392 + 0,104·21,094 = 2,586. Beş indüksiyon başlığı birlikte: *E* = 0,829: 0,392 + 0,829·21,094 = 17,88. Tek tek etkilerin toplamı 0,104 + 0,082 + 0,080 + 0,062 + 0,055 = 0,383 (5.1, 7.2, 6.9, 5.5, 7.10), birlikte etki bunun iki katından fazla: etkiler toplanmaz. Ters yön: temiz çalıştırmada aynı beş başlığa bozuk *z* yamanınca fark 21,486 → 3,192; düşen pay (21,486 − 3,192)/21,094 = 0,867.

İkinci lens istemi: "Paris is the capital of France. Berlin is the capital of" → " Germany". Blok 7'de en olası token " France" (0,3264), " Germany" sırası 13 (*p* = 0,0109); blok 8'de " Germany" birinci (0,9909); blok 9: 0,9997; blok 11: 0,7266. Önceki istemde olduğu gibi son katmanlar güveni düşürür. "The capital of France is" istemini denedik ve GPT-2 small'ın " Paris"i bu istemde 93. sıraya koyduğunu gördük (kodda yok; ön deneme), bu yüzden lens örneği olarak kullanmadık.

### Kod

Dosya: `asama-7/kod/0033_mekanistik_yorumlanabilirlik.py`. İki model: GPT-2 small (TransformerLens 4, bölüm 1-7) ve Ders 0008'in 11 milyon parametreli GPT'si (bölüm 9; `0008_gpt.pt` içe aktarılır, yeniden yazılmadı). Müfredat SAE için Ders 0017 GPT'sini söyler; bu yazım anında `0017_*.py` yok, bu yüzden aynı mimari ailesinden Ders 0008 modeli kullanıldı. Tohum 33; tek çalıştırma 327 s (GPU kilidi bekleme hariç); tepe ayrılan bellek 4,13 GB. Çıktı `0033_cikti.txt` dosyasına yazılır; aşağıdaki çıktı blokları bu dosyanın birebir parçalarıdır.

- Bölüm 1: 26 terimli ayrışma, `resid_mid` ve logit doğrulaması.
- Bölüm 2-3: logit merceği (iki istem), 48 istemlik IOI veri kümesinde DLA (`ioi_veri`, `bolum_dla`).
- Bölüm 4: tekrar eden rastgele dizi, indüksiyon ve önceki-token puanları, kopyalama DLA'sı, kayıp.
- Bölüm 5: QK/OV özdeşlikleri, rütbe, K-bileşimi.
- Bölüm 6-7: aktivasyon yamama (144 başlık, 12 MLP), sıfır/ortalama ablation; doğal metinde bağlam içi öğrenme puanı.
- Bölüm 8: elle örneklerin kod doğrulaması; süperpozisyon oyuncağı.
- Bölüm 9: SAE (`SAE`, `sae_egit`, `bolum_sae`); α taraması; öznitelik yorumu.
- Her doğrulama `kontrol(...)` ile yapılır; koşul tutmazsa betik durur.

#### Başlık, içe aktarma, yardımcılar

```
"""Ders 0033 — Mekanistik yorumlanabilirliğe giriş.

Çalıştırma (depo kökünden, GPU kilidi ve bellek kapısıyla):
    python araclar/gpu_calistir.py asama-7/.venv-gpu/Scripts/python.exe -X utf8 asama-7/kod/0033_mekanistik_yorumlanabilirlik.py > asama-7/kod/cikti/0033_cikti.txt
Model 1: GPT-2 small (124 M), TransformerLens 4 (TransformerBridge + uyumluluk kipi). Bölüm 1-7.
Model 2: Ders 0008'in GPT'si (asama-7/kod/cikti/0008_gpt.pt, 11 M), artık akışında SAE. Bölüm 9.
Bölüm 8: Süperpozisyon oyuncağı. Tohum sabit (33). Tepe GPU belleği 6 GB altında.
"""
import platform
import sys
import time
from importlib import import_module
from pathlib import Path

import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

KOD = Path(__file__).resolve().parent
CIKTI = KOD / "cikti"
VERI = KOD.parent / "veri" / "tinyshakespeare.txt"
sys.path.insert(0, str(KOD))
SEED = 33
DEV = "cuda" if torch.cuda.is_available() else "cpu"
T0 = time.time()


def kontrol(ad, kosul, ayrinti=""):
    """Doğrulama satırı yazar; koşul tutmazsa betiği durdurur."""
    print(f"  [{'TAMAM' if kosul else 'HATA'}] {ad}{(' — ' + ayrinti) if ayrinti else ''}")
    if not kosul:
        sys.exit(1)


def baslik(metin):
    print(f"\n=== {metin} ===")


def uretec(tohum):
    return torch.Generator().manual_seed(tohum)
```

#### GPT-2 small ve ortak yardımcılar

```
# ---------------------------------------------------------------------------
# GPT-2 small, TransformerLens 4
# ---------------------------------------------------------------------------
def gpt2_yukle():
    from transformer_lens import TransformerBridge
    m = TransformerBridge.boot_transformers("gpt2", device=DEV)
    m.enable_compatibility_mode()      # LN ağırlıklarını katlar, yazan ağırlıkları ortalar (TL3 sayıları)
    m.eval()
    return m


def ln_norm(x):
    """LayerNorm'un yalnız normalleştirme kısmı (ağırlık ve sapma W_U'ya katlı): (x - ort) / sqrt(var + eps)."""
    x = x - x.mean(-1, keepdim=True)
    return x / (x.pow(2).mean(-1, keepdim=True) + 1e-5).sqrt()


def logit_hesapla(model, x):
    return ln_norm(x) @ model.W_U + model.b_U


def son_konum(t):
    """(B, T, d) ya da (T, d) etkinleştirmenin son konumu -> (B, d)."""
    return t[:, -1] if t.ndim == 3 else t[-1][None]
```

```
Python 3.12.10 | torch 2.15.0+cu132 | transformers 5.23.0 | transformer_lens ? | aygıt NVIDIA GeForce RTX 5070 Ti
GPT-2 small: 12 katman, 12 başlık, d = 768, d_baş = 64, normalleştirme LN
```

#### Bölüm 1: artık akışın ayrışması

```
# ---------------------------------------------------------------------------
# Bölüm 1: Artık akışın ayrışması
# ---------------------------------------------------------------------------
IOI_ISTEM = "When Mary and John went to the store, John gave a drink to"


def bolum_ayrisma(model):
    baslik("1. Artık akışın blok çıkışlarının toplamı olarak ayrışması")
    L = model.cfg.n_layers
    toks = model.to_tokens(IOI_ISTEM)
    logit, cache = model.run_with_cache(toks)
    print(f"istem: {IOI_ISTEM!r}; token sayısı (BOS dahil): {toks.shape[1]}")
    print("token'lar:", [model.to_string(t) for t in toks[0]])
    emb, pos = son_konum(cache["hook_embed"]), son_konum(cache["hook_pos_embed"])
    attn = [son_konum(cache[f"blocks.{l}.hook_attn_out"]) for l in range(L)]
    mlp = [son_konum(cache[f"blocks.{l}.hook_mlp_out"]) for l in range(L)]
    toplam = emb + pos + sum(attn) + sum(mlp)
    son = son_konum(cache[f"blocks.{L - 1}.hook_resid_post"])
    fark = (toplam - son).abs().max().item()
    boy = son.abs().max().item()
    print(f"terim sayısı: 1 (gömme) + 1 (konum) + {L} (dikkat) + {L} (MLP) = {2 + 2 * L}")
    kontrol("embed + pos + Σ attn_out + Σ mlp_out = resid_post[11]", fark < 1e-3 * boy,
            f"en büyük mutlak fark {fark:.2e}, en büyük eleman {boy:.1f}")
    # ara nokta: resid_mid = resid_pre + attn_out
    ara = son_konum(cache["blocks.5.hook_resid_pre"]) + attn[5]
    fark2 = (ara - son_konum(cache["blocks.5.hook_resid_mid"])).abs().max().item()
    kontrol("resid_mid[5] = resid_pre[5] + attn_out[5]", fark2 < 1e-3, f"fark {fark2:.2e}")
    # son LN + açma: ayrışmadan logit
    lg = logit_hesapla(model, toplam)[0]
    fark3 = (lg - logit[0, -1]).abs().max().item()
    kontrol("açma(LN(toplam)) = modelin logit'i", fark3 < 1e-2, f"en büyük logit farkı {fark3:.2e}")
    ort = max(c.mean().abs().item() for c in [emb, pos] + attn + mlp)
    print(f"bileşen vektörlerinin en büyük |ortalaması| (merkezlenmiş yazma ağırlıkları): {ort:.2e}")
    print("normlar ||bileşen|| son konumda: gömme {:.1f}, konum {:.1f}, dikkat 0: {:.1f}, MLP 0: {:.1f}, "
          "dikkat 9: {:.1f}, MLP 11: {:.1f}; resid_post[11]: {:.1f}".format(
              emb.norm(), pos.norm(), attn[0].norm(), mlp[0].norm(), attn[9].norm(), mlp[11].norm(), son.norm()))
```

```
=== 1. Artık akışın blok çıkışlarının toplamı olarak ayrışması ===
istem: 'When Mary and John went to the store, John gave a drink to'; token sayısı (BOS dahil): 15
token'lar: ['<|endoftext|>', 'When', ' Mary', ' and', ' John', ' went', ' to', ' the', ' store', ',', ' John', ' gave', ' a', ' drink', ' to']
terim sayısı: 1 (gömme) + 1 (konum) + 12 (dikkat) + 12 (MLP) = 26
  [TAMAM] embed + pos + Σ attn_out + Σ mlp_out = resid_post[11] — en büyük mutlak fark 3.05e-05, en büyük eleman 187.7
  [TAMAM] resid_mid[5] = resid_pre[5] + attn_out[5] — fark 0.00e+00
  [TAMAM] açma(LN(toplam)) = modelin logit'i — en büyük logit farkı 1.91e-06
bileşen vektörlerinin en büyük |ortalaması| (merkezlenmiş yazma ağırlıkları): 2.09e-07
normlar ||bileşen|| son konumda: gömme 2.5, konum 3.7, dikkat 0: 29.7, MLP 0: 26.3, dikkat 9: 57.8, MLP 11: 54.6; resid_post[11]: 477.8
```

#### Bölüm 2: logit merceği

```
# ---------------------------------------------------------------------------
# Bölüm 2: Logit merceği
# ---------------------------------------------------------------------------
LENS_ISTEMLER = [(IOI_ISTEM, " Mary"), ("Paris is the capital of France. Berlin is the capital of", " Germany")]


def bolum_logit_mercegi(model):
    baslik("2. Logit merceği (logit lens)")
    L = model.cfg.n_layers
    sonuclar = []
    for istem, hedef in LENS_ISTEMLER:
        toks = model.to_tokens(istem)
        logit, cache = model.run_with_cache(toks)
        h_id = model.to_tokens(hedef, prepend_bos=False)[0, 0].item()
        durumlar = [("gömme+konum", son_konum(cache["blocks.0.hook_resid_pre"]))]
        durumlar += [(f"blok {l}", son_konum(cache[f"blocks.{l}.hook_resid_post"])) for l in range(L)]
        print(f"\nistem: {istem!r}; hedef {hedef!r} (id {h_id})")
        print(f"{'durum':<12}{'en olası':<12}{'p(en olası)':>12}{'p(hedef)':>12}{'hedef sırası':>14}")
        p_hedef, sira = [], []
        for ad, x in durumlar:
            p = logit_hesapla(model, x)[0].softmax(-1)
            en = p.argmax().item()
            s = (p > p[h_id]).sum().item() + 1
            p_hedef.append(p[h_id].item())
            sira.append(s)
            print(f"{ad:<12}{model.to_string(en)!r:<12}{p[en].item():>12.4f}{p[h_id].item():>12.4f}{s:>14d}")
        fark = (logit_hesapla(model, durumlar[-1][1])[0] - logit[0, -1]).abs().max().item()
        kontrol("son durum (blok 11) merceği = modelin logit'i", fark < 1e-2, f"fark {fark:.2e}")
        sonuclar.append((istem, hedef, p_hedef, sira))
    return sonuclar
```

```
=== 2. Logit merceği (logit lens) ===

istem: 'When Mary and John went to the store, John gave a drink to'; hedef ' Mary' (id 5335)
durum       en olası     p(en olası)    p(hedef)  hedef sırası
gömme+konum ' destro'         0.7370      0.0000         43263
blok 0      ' get'            0.1510      0.0000          5565
blok 1      ' get'            0.1318      0.0000          4515
blok 2      ' get'            0.0795      0.0000          2247
blok 3      ' fill'           0.1990      0.0000          1811
blok 4      ' drink'          0.1765      0.0000          2540
blok 5      ' drink'          0.2425      0.0000          1537
blok 6      ' accompany'      0.3439      0.0000          1566
blok 7      ' the'            0.5294      0.0000           277
blok 8      ' them'           0.7285      0.0001            23
blok 9      ' Mary'           0.9984      0.9984             1
blok 10     ' Mary'           0.9685      0.9685             1
blok 11     ' Mary'           0.6770      0.6770             1
  [TAMAM] son durum (blok 11) merceği = modelin logit'i — fark 1.91e-06

istem: 'Paris is the capital of France. Berlin is the capital of'; hedef ' Germany' (id 4486)
durum       en olası     p(en olası)    p(hedef)  hedef sırası
gömme+konum ' destro'         0.5133      0.0000         28145
blok 0      ' the'            0.6524      0.0000          5019
blok 1      ' the'            0.7753      0.0000          2414
blok 2      ' the'            0.6582      0.0000          2080
blok 3      ' the'            0.8254      0.0000           716
blok 4      ' the'            0.8420      0.0000          2021
blok 5      ' the'            0.5230      0.0000           667
blok 6      ' the'            0.4867      0.0006           106
blok 7      ' France'         0.3264      0.0109            13
blok 8      ' Germany'        0.9909      0.9909             1
blok 9      ' Germany'        0.9997      0.9997             1
blok 10     ' Germany'        0.9894      0.9894             1
blok 11     ' Germany'        0.7266      0.7266             1
  [TAMAM] son durum (blok 11) merceği = modelin logit'i — fark 1.91e-06
```

#### Bölüm 3: doğrudan logit katkısı (IOI)

```
# ---------------------------------------------------------------------------
# Bölüm 3: Doğrudan logit katkısı, IOI
# ---------------------------------------------------------------------------
ISIMLER = [" Mary", " John", " Tom", " Anna", " James", " Sarah", " David", " Emma", " Mark", " Laura"]
SABLONLAR = ["When {a} and {b} went to the store, {b} gave a drink to",
             "Then, {a} and {b} had a lot of fun at the school. {b} gave a bone to"]


def ioi_veri(model, n=48, tohum=SEED):
    g = np.random.default_rng(tohum)
    for i in ISIMLER:
        assert model.to_tokens(i, prepend_bos=False).shape[1] == 1, i
    metinler, io_id, s_id, tur = [], [], [], []
    for k in range(n):
        io, s = g.choice(len(ISIMLER), 2, replace=False)
        io_ad, s_ad = ISIMLER[io].strip(), ISIMLER[s].strip()
        sab = SABLONLAR[k % 2]
        abba = (k // 2) % 2 == 0       # ABBA: "A ve B ... B verdi"; BABA: "B ve A ... B verdi"
        sab2 = sab if abba else sab.replace("{a} and {b}", "{b} and {a}")
        metinler.append(sab2.format(a=io_ad, b=s_ad))
        tur.append("ABBA" if abba else "BABA")
        io_id.append(model.to_tokens(ISIMLER[io], prepend_bos=False)[0, 0].item())
        s_id.append(model.to_tokens(ISIMLER[s], prepend_bos=False)[0, 0].item())
    toks = model.to_tokens(metinler)
    return metinler, toks, torch.tensor(io_id, device=toks.device), torch.tensor(s_id, device=toks.device), tur


def bolum_dla(model):
    baslik("3. Doğrudan logit katkısı (DLA) ve dolaylı nesne tanıma (IOI)")
    L, H = model.cfg.n_layers, model.cfg.n_heads
    metinler, toks, io, s, tur = ioi_veri(model)
    B = toks.shape[0]
    print(f"{B} istem, {toks.shape[1]} token (BOS dahil), iki şablon, ABBA ve BABA düzeni; ilk iki istem:")
    for m in metinler[:2]:
        print("  ", m)
    logit, cache = model.run_with_cache(toks)
    ld = logit[:, -1].gather(1, io[:, None])[:, 0] - logit[:, -1].gather(1, s[:, None])[:, 0]
    dogru = (logit[:, -1].argmax(-1) == io).float().mean().item()
    print(f"ortalama logit farkı (IO - S) = {ld.mean().item():.3f}; en olası token = IO oranı {dogru:.3f}")
    w = (model.W_U.T[io] - model.W_U.T[s])                       # (B, d)
    son = son_konum(cache[f"blocks.{L - 1}.hook_resid_post"])
    ol = (son - son.mean(-1, keepdim=True)).pow(2).mean(-1, keepdim=True).add(1e-5).sqrt()   # LN ölçeği (B, 1)

    def katki(v):                                                 # v: (B, d) bileşen -> (B,)
        return ((v - v.mean(-1, keepdim=True)) / ol * w).sum(-1)

    emb, pos = katki(son_konum(cache["hook_embed"])), katki(son_konum(cache["hook_pos_embed"]))
    bo = katki(model.b_O.sum(0)[None].expand(B, -1))
    kafa = torch.zeros(L, H, device=toks.device)
    mlp = torch.zeros(L, device=toks.device)
    for l in range(L):
        z = cache[f"blocks.{l}.attn.hook_z"][:, -1]               # (B, H, dh)
        sonuc = torch.einsum("bhd,hdm->bhm", z, model.W_O[l])     # (B, H, d)
        for h in range(H):
            kafa[l, h] = katki(sonuc[:, h]).mean()
        mlp[l] = katki(son_konum(cache[f"blocks.{l}.hook_mlp_out"])).mean()
    sapma = (model.b_U[io] - model.b_U[s]).mean()
    toplam = emb.mean() + pos.mean() + bo.mean() + kafa.sum() + mlp.sum() + sapma
    kontrol("Σ katkılar + b_U farkı = logit farkı", abs(toplam.item() - ld.mean().item()) < 1e-2,
            f"toplam {toplam.item():.4f}, logit farkı {ld.mean().item():.4f}")
    print(f"gömme {emb.mean().item():+.3f}, konum {pos.mean().item():+.3f}, b_O {bo.mean().item():+.3f}, "
          f"b_U farkı {sapma.item():+.3f}, Σ dikkat başlıkları {kafa.sum().item():+.3f}, Σ MLP {mlp.sum().item():+.3f}")
    duz = [(kafa[l, h].item(), l, h) for l in range(L) for h in range(H)]
    duz.sort(reverse=True)
    print("en büyük pozitif başlıklar (L.H: katkı):", ", ".join(f"{l}.{h}: {v:+.2f}" for v, l, h in duz[:6]))
    print("en büyük negatif başlıklar:", ", ".join(f"{l}.{h}: {v:+.2f}" for v, l, h in duz[::-1][:4]))
    print("MLP katkıları (katman: katkı):", ", ".join(f"{l}: {mlp[l].item():+.2f}" for l in range(L)))
    return kafa.cpu().numpy()
```

```
=== 3. Doğrudan logit katkısı (DLA) ve dolaylı nesne tanıma (IOI) ===
48 istem, 20 token (BOS dahil), iki şablon, ABBA ve BABA düzeni; ilk iki istem:
   When James and Emma went to the store, Emma gave a drink to
   Then, Sarah and Mark had a lot of fun at the school. Mark gave a bone to
ortalama logit farkı (IO - S) = 1.576; en olası token = IO oranı 0.396
  [TAMAM] Σ katkılar + b_U farkı = logit farkı — toplam 1.5761, logit farkı 1.5761
gömme -0.002, konum -0.002, b_O -0.013, b_U farkı +0.266, Σ dikkat başlıkları +1.130, Σ MLP +0.198
en büyük pozitif başlıklar (L.H: katkı): 9.9: +0.69, 10.10: +0.22, 10.6: +0.21, 10.0: +0.18, 9.6: +0.14, 8.10: +0.11
en büyük negatif başlıklar: 10.7: -0.34, 11.10: -0.30, 11.2: -0.09, 9.8: -0.05
MLP katkıları (katman: katkı): 0: +0.01, 1: +0.02, 2: +0.00, 3: -0.00, 4: +0.02, 5: -0.02, 6: +0.01, 7: +0.01, 8: -0.03, 9: +0.03, 10: +0.09, 11: +0.07
```

#### Bölüm 4: indüksiyon başlıkları

```
# ---------------------------------------------------------------------------
# Bölüm 4: İndüksiyon başlıkları
# ---------------------------------------------------------------------------
def tekrar_dizisi(model, B=32, L=50, tohum=SEED):
    """[BOS] X X: X, [1000, 50000) aralığında düzgün rastgele L token. Ayrıca bozuk ikinci yarı için Y."""
    g = uretec(tohum)
    bos = model.tokenizer.bos_token_id
    X = torch.randint(1000, 50000, (B, L), generator=g)
    Y = torch.randint(1000, 50000, (B, L), generator=g)
    b = torch.full((B, 1), bos)
    return torch.cat([b, X, X], 1).to(DEV), torch.cat([b, X, Y], 1).to(DEV), X.to(DEV), Y.to(DEV)


def kayip_konumlar(logit, toks):
    """Her konumda bir sonraki token'ın kaybı: (B, T-1); konum q, toks[q+1]'i tahmin eder."""
    lp = logit[:, :-1].float().log_softmax(-1)
    return -lp.gather(2, toks[:, 1:, None])[..., 0]


def bolum_induksiyon(model, L=50):
    baslik("4. İndüksiyon başlıkları: tekrar eden rastgele dizi")
    nL, H = model.cfg.n_layers, model.cfg.n_heads
    temiz, _, X, _ = tekrar_dizisi(model, L=L)
    B, T = temiz.shape
    isim = lambda n: n.endswith("hook_pattern")                   # noqa: E731
    isim2 = lambda n: n.endswith("hook_pattern") or n.endswith("attn.hook_z") or n.endswith("blocks.11.hook_resid_post")  # noqa: E731
    logit, cache = model.run_with_cache(temiz, names_filter=isim2)
    kay = kayip_konumlar(logit, temiz)
    ilk = kay[:, 1:L].mean().item()                               # q=1..L-1: X_2..X_L (BOS -> X_1 hariç)
    ikinci = kay[:, L + 1:2 * L].mean().item()                    # q=L+1..2L-1: ikinci kopya, X_2..X_L
    print(f"dizi: [BOS] X X, |X| = {L}, toplam {T} token, B = {B}")
    print(f"ortalama kayıp, ilk yarı: {ilk:.3f} nat; ikinci yarı: {ikinci:.3f} nat; fark {ikinci - ilk:+.3f}; "
          f"düzgün kayıp ln(50257) = {np.log(50257):.3f}")
    kontrol("ikinci yarı kaybı ilk yarıdan en az 5 nat düşük", ikinci < ilk - 5)
    ind = torch.zeros(nL, H)
    onc = torch.zeros(nL, H)
    for l in range(nL):
        p = cache[f"blocks.{l}.attn.hook_pattern"]                # (B, H, T, T)
        d = torch.diagonal(p, offset=-(L - 1), dim1=-2, dim2=-1)  # (B, H, T-L+1): sorgu q, anahtar q-(L-1)
        ind[l] = d[..., 2:L + 1].mean((0, -1)).cpu()              # q = L+1 .. 2L-1
        onc[l] = torch.diagonal(p, offset=-1, dim1=-2, dim2=-1).mean((0, -1)).cpu()
    duz = sorted(((ind[l, h].item(), l, h) for l in range(nL) for h in range(H)), reverse=True)
    print("indüksiyon puanı (ikinci yarıda q -> q-(L-1) dikkati), en yüksek 8 başlık:")
    for v, l, h in duz[:8]:
        print(f"  başlık {l}.{h}: puan {v:.3f}; önceki-token puanı {onc[l, h].item():.3f}")
    ayri = [(l, h) for _, l, h in duz if ind[l, h] > 0.4]
    print(f"puanı > 0,4 olan başlık sayısı: {len(ayri)} / {nL * H}; medyan puan {ind.median().item():.4f}")
    # kopyalama: başlığın çıktısı, dikkat ettiği (sonraki) token'ın logit'ini yükseltiyor mu? (2209.11895: "Copying")
    son = cache["blocks.11.hook_resid_post"][:, L + 1:2 * L]
    sig = (son - son.mean(-1, keepdim=True)).pow(2).mean(-1, keepdim=True).add(1e-5).sqrt()     # LN ölçeği (B, L-1, 1)
    hedef = temiz[:, L + 2:2 * L + 1]                                                        # sonraki token = X_{j+1}
    w = model.W_U.T[hedef] - model.W_U.T.mean(0)                                             # (B, L-1, d)
    dla = torch.zeros(nL, H)
    for l in range(nL):
        o = torch.einsum("bqhd,hdm->bqhm", cache[f"blocks.{l}.attn.hook_z"][:, L + 1:2 * L], model.W_O[l])
        o = o - o.mean(-1, keepdim=True)
        dla[l] = torch.einsum("bqhm,bqm->bqh", o / sig[:, :, None, :], w).mean((0, 1)).cpu()
    dd = sorted(((dla[l, h].item(), l, h) for l in range(nL) for h in range(H)), reverse=True)
    print("kopyalama: başlığın doğrudan logit katkısı (doğru sonraki token logit'i - ortalama logit), ikinci yarı, en yüksek 8:")
    print("  " + ", ".join(f"{l}.{h}: {v:+.2f}" for v, l, h in dd[:8]))
    print("  indüksiyon puanı yüksek 5 başlığın katkısı:", ", ".join(f"{l}.{h}: {dla[l, h].item():+.2f}" for _, l, h in duz[:5]))
    onc_duz = sorted(((onc[l, h].item(), l, h) for l in range(nL) for h in range(H)), reverse=True)
    print("önceki-token puanı en yüksek 4 başlık:", ", ".join(f"{l}.{h}: {v:.3f}" for v, l, h in onc_duz[:4]))
    return ind.numpy(), onc.numpy(), duz, onc_duz
```

```
=== 4. İndüksiyon başlıkları: tekrar eden rastgele dizi ===
dizi: [BOS] X X, |X| = 50, toplam 101 token, B = 32
ortalama kayıp, ilk yarı: 13.198 nat; ikinci yarı: 0.223 nat; fark -12.975; düzgün kayıp ln(50257) = 10.825
  [TAMAM] ikinci yarı kaybı ilk yarıdan en az 5 nat düşük
indüksiyon puanı (ikinci yarıda q -> q-(L-1) dikkati), en yüksek 8 başlık:
  başlık 5.5: puan 0.937; önceki-token puanı 0.014
  başlık 6.9: puan 0.922; önceki-token puanı 0.012
  başlık 5.1: puan 0.911; önceki-token puanı 0.011
  başlık 7.10: puan 0.909; önceki-token puanı 0.013
  başlık 7.2: puan 0.828; önceki-token puanı 0.012
  başlık 9.6: puan 0.525; önceki-token puanı 0.019
  başlık 10.1: puan 0.522; önceki-token puanı 0.024
  başlık 9.9: puan 0.501; önceki-token puanı 0.016
puanı > 0,4 olan başlık sayısı: 12 / 144; medyan puan 0.0048
kopyalama: başlığın doğrudan logit katkısı (doğru sonraki token logit'i - ortalama logit), ikinci yarı, en yüksek 8:
  7.2: +1.50, 9.9: +1.46, 9.6: +1.43, 10.0: +1.19, 7.10: +1.18, 6.9: +1.10, 10.1: +0.90, 11.9: +0.89
  indüksiyon puanı yüksek 5 başlığın katkısı: 5.5: +0.31, 6.9: +1.10, 5.1: +0.69, 7.10: +1.18, 7.2: +1.50
önceki-token puanı en yüksek 4 başlık: 4.11: 0.988, 3.7: 0.542, 6.8: 0.504, 2.2: 0.491
```

#### Bölüm 5: QK ve OV devreleri, K-bileşimi

```
# ---------------------------------------------------------------------------
# Bölüm 5: QK ve OV devreleri, K-bileşimi
# ---------------------------------------------------------------------------
def bolum_devre(model, ind, onc, duz, onc_duz, L=50):
    baslik("5. QK ve OV devreleri; önceki-token başlığı ile K-bileşimi")
    nL, H = model.cfg.n_layers, model.cfg.n_heads
    _, ih, hh = duz[0]
    ihead = (ih, hh)
    temiz, _, _, _ = tekrar_dizisi(model, B=8, L=L)
    isim = lambda n: any(n.endswith(s) for s in ("hook_pattern", "hook_v", "hook_z", "ln1.hook_normalized"))  # noqa: E731
    _, cache = model.run_with_cache(temiz, names_filter=isim)
    l, h = ihead
    pat = cache[f"blocks.{l}.attn.hook_pattern"][:, h]            # (B, T, T)
    v = cache[f"blocks.{l}.attn.hook_v"][:, :, h]                 # (B, T, dh)
    z = cache[f"blocks.{l}.attn.hook_z"][:, :, h]                 # (B, T, dh)
    n = cache[f"blocks.{l}.ln1.hook_normalized"]                  # (B, T, d)
    f1 = (torch.einsum("bqk,bkd->bqd", pat, v) - z).abs().max().item()
    kontrol(f"başlık {l}.{h}: z = A v", f1 < 1e-4, f"fark {f1:.2e}")
    v2 = n @ model.W_V[l, h] + model.b_V[l, h]
    f2 = (v2 - v).abs().max().item()
    kontrol(f"başlık {l}.{h}: v = n W_V + b_V", f2 < 1e-3, f"fark {f2:.2e}")
    # QK: puan = (n_q W_Q + b_Q)(n_k W_K + b_K)^T / sqrt(d_h), nedensel maske, softmax
    q = n @ model.W_Q[l, h] + model.b_Q[l, h]
    k = n @ model.W_K[l, h] + model.b_K[l, h]
    sk = q @ k.transpose(1, 2) / np.sqrt(model.cfg.d_head)
    T = sk.shape[1]
    maske = torch.triu(torch.ones(T, T, device=sk.device), 1).bool()
    pat2 = sk.masked_fill(maske, float("-inf")).softmax(-1)
    f3 = (pat2 - pat).abs().max().item()
    kontrol(f"başlık {l}.{h}: A = softmax(maske(q k^T / √d_h))", f3 < 1e-4, f"fark {f3:.2e}")
    print("QK devresi W_QK = W_Q W_K^T, OV devresi W_OV = W_V W_O; boyutlar:",
          tuple((model.W_Q[l, h] @ model.W_K[l, h].T).shape), tuple((model.W_V[l, h] @ model.W_O[l, h]).shape),
          "; rütbeler:", torch.linalg.matrix_rank(model.W_Q[l, h] @ model.W_K[l, h].T).item(),
          torch.linalg.matrix_rank(model.W_V[l, h] @ model.W_O[l, h]).item())

    # K-bileşimi: W_QK(h2) W_OV(h1)^T, h2 = en iyi dört indüksiyon başlığı, h1 = önceki katmanların her başlığı
    for _, l2, h2 in duz[:4]:
        WQK = model.W_Q[l2, h2] @ model.W_K[l2, h2].T                 # (d, d)
        skor, adlar = [], []
        for a in range(l2):
            for b in range(H):
                OV = model.W_V[a, b] @ model.W_O[a, b]                # (d, d)
                skor.append((WQK @ OV.T).norm() / (WQK.norm() * OV.norm()))
                adlar.append((a, b))
        skor = torch.stack(skor).cpu().numpy()
        sira = np.argsort(-skor)
        i411 = adlar.index((4, 11))
        print(f"K-bileşim skoru, h2 = {l2}.{h2} ({len(adlar)} önceki başlık): medyan {np.median(skor):.4f}; "
              f"en yüksek 3: " + ", ".join(f"{adlar[i][0]}.{adlar[i][1]}: {skor[i]:.4f}" for i in sira[:3])
              + f"; 4.11: {skor[i411]:.4f}, sıra {int((skor > skor[i411]).sum()) + 1}")
```

```
=== 5. QK ve OV devreleri; önceki-token başlığı ile K-bileşimi ===
  [TAMAM] başlık 5.5: z = A v — fark 0.00e+00
  [TAMAM] başlık 5.5: v = n W_V + b_V — fark 5.25e-06
  [TAMAM] başlık 5.5: A = softmax(maske(q k^T / √d_h)) — fark 1.25e-06
QK devresi W_QK = W_Q W_K^T, OV devresi W_OV = W_V W_O; boyutlar: (768, 768) (768, 768) ; rütbeler: 64 64
K-bileşim skoru, h2 = 5.5 (60 önceki başlık): medyan 0.0354; en yüksek 3: 4.11: 0.0972, 4.7: 0.0902, 1.0: 0.0796; 4.11: 0.0972, sıra 1
K-bileşim skoru, h2 = 6.9 (72 önceki başlık): medyan 0.0324; en yüksek 3: 4.11: 0.1035, 4.7: 0.0935, 5.6: 0.0894; 4.11: 0.1035, sıra 1
K-bileşim skoru, h2 = 5.1 (60 önceki başlık): medyan 0.0375; en yüksek 3: 4.11: 0.1023, 4.7: 0.0976, 1.0: 0.0702; 4.11: 0.1023, sıra 1
K-bileşim skoru, h2 = 7.10 (84 önceki başlık): medyan 0.0390; en yüksek 3: 4.11: 0.0896, 4.7: 0.0849, 5.6: 0.0809; 4.11: 0.0896, sıra 1
```

#### Bölüm 6: aktivasyon yamama

```
# ---------------------------------------------------------------------------
# Bölüm 6: Aktivasyon yamama
# ---------------------------------------------------------------------------
def metrik(logit, hedef_dogru, hedef_yanlis, L):
    """İkinci yarıda q = L+1..2L-1 için logit(doğru) - logit(yanlış) ortalaması."""
    lg = logit[:, L + 1:2 * L].float()                            # (B, L-1, V)
    a = lg.gather(2, hedef_dogru[:, :, None])[..., 0]
    b = lg.gather(2, hedef_yanlis[:, :, None])[..., 0]
    return (a - b).mean().item()


def bolum_yamama(model, duz, L=50):
    baslik("6. Aktivasyon yamama: [A A] temiz, [A B] bozuk")
    nL, H = model.cfg.n_layers, model.cfg.n_heads
    temiz, bozuk, X, Y = tekrar_dizisi(model, L=L)
    # q konumunda token toks[q]; temiz sonraki = X_{q-L+1} = toks[q+1], bozuk sonraki = Y_{q-L+1} = bozuk[q+1]
    dogru = temiz[:, L + 2:2 * L + 1]                              # q+1, q=L+1..2L-1
    yanlis = bozuk[:, L + 2:2 * L + 1]
    z_isim = lambda n: n.endswith("attn.hook_z") or n.endswith("hook_mlp_out")   # noqa: E731
    lg_t, cache_t = model.run_with_cache(temiz, names_filter=z_isim)
    lg_b = model(bozuk)
    m_t, m_b = metrik(lg_t, dogru, yanlis, L), metrik(lg_b, dogru, yanlis, L)
    print(f"logit farkı (doğru - yanlış): temiz {m_t:.3f}, bozuk {m_b:.3f}")
    kontrol("temiz farkı bozuk farktan büyük", m_t > m_b + 5)

    def norm(m):
        return (m - m_b) / (m_t - m_b)

    harita = np.zeros((nL, H))
    for l in range(nL):
        z_t = cache_t[f"blocks.{l}.attn.hook_z"]
        for h in range(H):
            def kanca(act, hook=None, h=h, z_t=z_t):
                act = act.clone()
                act[:, :, h] = z_t[:, :, h]
                return act
            lg = model.run_with_hooks(bozuk, fwd_hooks=[(f"blocks.{l}.attn.hook_z", kanca)])
            harita[l, h] = norm(metrik(lg, dogru, yanlis, L))
    mlp_etki = np.zeros(nL)
    for l in range(nL):
        def kanca_m(act, hook=None, l=l):
            return cache_t[f"blocks.{l}.hook_mlp_out"].clone()
        lg = model.run_with_hooks(bozuk, fwd_hooks=[(f"blocks.{l}.hook_mlp_out", kanca_m)])
        mlp_etki[l] = norm(metrik(lg, dogru, yanlis, L))
    srt = sorted(((harita[l, h], l, h) for l in range(nL) for h in range(H)), reverse=True)
    print("yamanan başlık başına normalleşmiş etki (0 = bozuk, 1 = temiz), en yüksek 8:")
    print("  " + ", ".join(f"{l}.{h}: {v:.3f}" for v, l, h in srt[:8]))
    print("en düşük 3:", ", ".join(f"{l}.{h}: {v:.3f}" for v, l, h in srt[::-1][:3]))
    print("MLP çıkışı yamama (katman: etki):", ", ".join(f"{l}: {mlp_etki[l]:.3f}" for l in range(nL)))
    _, ih, hh = duz[0]
    print(f"en yüksek indüksiyon puanlı başlık {ih}.{hh}: tek başına yamama etkisi {harita[ih, hh]:.3f}")
    ilk5 = [(l, h) for _, l, h in duz[:5]]

    kancalar = []
    for l in sorted(set(a for a, _ in ilk5)):
        hs = [h for a, h in ilk5 if a == l]
        z_t = cache_t[f"blocks.{l}.attn.hook_z"]

        def kk(act, hook=None, hs=hs, z_t=z_t):
            act = act.clone()
            for h in hs:
                act[:, :, h] = z_t[:, :, h]
            return act
        kancalar.append((f"blocks.{l}.attn.hook_z", kk))
    lg = model.run_with_hooks(bozuk, fwd_hooks=kancalar)
    print(f"en yüksek 5 indüksiyon başlığı birlikte ({', '.join(f'{a}.{b}' for a, b in ilk5)}): etki {norm(metrik(lg, dogru, yanlis, L)):.3f}")
    # nedensel çapraz kontrol: temiz çalışmada aynı başlıkları bozuk z ile değiştir (gürültü verme)
    lg_b_cache = model.run_with_cache(bozuk, names_filter=lambda n: n.endswith("attn.hook_z"))[1]
    kancalar2 = []
    for l in sorted(set(a for a, _ in ilk5)):
        hs = [h for a, h in ilk5 if a == l]
        z_b = lg_b_cache[f"blocks.{l}.attn.hook_z"]

        def kk2(act, hook=None, hs=hs, z_b=z_b):
            act = act.clone()
            for h in hs:
                act[:, :, h] = z_b[:, :, h]
            return act
        kancalar2.append((f"blocks.{l}.attn.hook_z", kk2))
    lg2 = model.run_with_hooks(temiz, fwd_hooks=kancalar2)
    print(f"ters yön (gürültü verme): temiz çalışmaya bozuk z yamandı; kalan fark {metrik(lg2, dogru, yanlis, L):.3f} "
          f"(temiz {m_t:.3f}; düşen pay {(m_t - metrik(lg2, dogru, yanlis, L)) / (m_t - m_b):.3f})")
    return harita
```

```
=== 6. Aktivasyon yamama: [A A] temiz, [A B] bozuk ===
logit farkı (doğru - yanlış): temiz 21.486, bozuk 0.392
  [TAMAM] temiz farkı bozuk farktan büyük
yamanan başlık başına normalleşmiş etki (0 = bozuk, 1 = temiz), en yüksek 8:
  5.1: 0.104, 7.2: 0.082, 6.9: 0.080, 9.9: 0.063, 5.5: 0.062, 9.6: 0.060, 7.10: 0.055, 10.0: 0.049
en düşük 3: 10.7: -0.058, 11.10: -0.036, 8.10: -0.013
MLP çıkışı yamama (katman: etki): 0: 0.850, 1: 0.006, 2: 0.001, 3: -0.000, 4: 0.002, 5: -0.003, 6: -0.000, 7: 0.053, 8: 0.051, 9: 0.064, 10: 0.114, 11: 0.118
en yüksek indüksiyon puanlı başlık 5.5: tek başına yamama etkisi 0.062
en yüksek 5 indüksiyon başlığı birlikte (5.5, 6.9, 5.1, 7.10, 7.2): etki 0.829
ters yön (gürültü verme): temiz çalışmaya bozuk z yamandı; kalan fark 3.192 (temiz 21.486; düşen pay 0.867)
```

#### Bölüm 7: sıfır ve ortalama ablation

```
# ---------------------------------------------------------------------------
# Bölüm 7: Ablation: sıfır ve ortalama
# ---------------------------------------------------------------------------
def bolum_ablation(model, ind, duz, onc_duz, L=50):
    baslik("7. Sıfır ve ortalama ablation")
    nL, H = model.cfg.n_layers, model.cfg.n_heads
    temiz, _, _, _ = tekrar_dizisi(model, L=L)
    z_isim = lambda n: n.endswith("attn.hook_z")                  # noqa: E731
    lg0, cache = model.run_with_cache(temiz, names_filter=z_isim)
    k0 = kayip_konumlar(lg0, temiz)[:, L + 1:2 * L].mean().item()
    ilk5 = [(l, h) for _, l, h in duz[:5]]
    g = np.random.default_rng(SEED)
    zayif = [(l, h) for l in range(nL) for h in range(H) if ind[l, h] < 0.05]
    kontrol_baslik = [zayif[i] for i in g.choice(len(zayif), 5, replace=False)]

    def ablate(kume, tip):
        by = {}
        for l, h in kume:
            by.setdefault(l, []).append(h)
        kancalar = []
        for l, hs in by.items():
            ort = cache[f"blocks.{l}.attn.hook_z"].mean(0, keepdim=True)

            def kk(act, hook=None, hs=hs, ort=ort):
                act = act.clone()
                for h in hs:
                    act[:, :, h] = 0.0 if tip == "sıfır" else ort[:, :, h]
                return act
            kancalar.append((f"blocks.{l}.attn.hook_z", kk))
        lg = model.run_with_hooks(temiz, fwd_hooks=kancalar)
        return kayip_konumlar(lg, temiz)[:, L + 1:2 * L].mean().item()

    print(f"ikinci yarı kaybı (temiz): {k0:.3f} nat")
    print(f"{'küme':<34}{'sıfır':>8}{'ortalama':>10}")
    sonuc = {}
    for ad, kume in [(f"en iyi indüksiyon başlığı {duz[0][1]}.{duz[0][2]}", [ilk5[0]]),
                     ("en iyi 5 indüksiyon başlığı", ilk5),
                     (f"önceki-token başlığı {onc_duz[0][1]}.{onc_duz[0][2]}", [(onc_duz[0][1], onc_duz[0][2])]),
                     ("5 rastgele zayıf başlık (puan<0,05)", kontrol_baslik),
                     ("L0'ın 12 başlığı", [(0, h) for h in range(H)])]:
        s, o = ablate(kume, "sıfır"), ablate(kume, "ortalama")
        sonuc[ad] = (s, o)
        print(f"{ad:<34}{s:>8.3f}{o:>10.3f}")
    print("kontrol başlıkları:", ", ".join(f"{a}.{b}" for a, b in kontrol_baslik))

    # doğal metinde bağlam içi öğrenme puanı (paper: 500. token kaybı - 50. token kaybı)
    metin = VERI.read_text(encoding="utf-8")
    ids = torch.tensor(model.tokenizer.encode(metin))
    pen = 511
    n_pencere = min(96, len(ids) // pen)
    bos = model.tokenizer.bos_token_id
    pencereler = torch.stack([torch.cat([torch.tensor([bos]), ids[i * pen:(i + 1) * pen]]) for i in range(n_pencere)]).to(DEV)
    print(f"\nTinyShakespeare GPT-2 token'ı: {len(ids)}; {n_pencere} pencere × 512 token (BOS + 511)")
    idx500, idx50 = torch.arange(495, 506, device=DEV), torch.arange(45, 56, device=DEV)

    def icl(kancalar):
        topla = {500: 0.0, 50: 0.0, "500m": 0.0, "50m": 0.0}
        for i in range(0, n_pencere, 6):
            x = pencereler[i:i + 6]
            lg = model.run_with_hooks(x, fwd_hooks=kancalar) if kancalar else model(x)
            for ad, ix in (("500", idx500), ("50", idx50)):
                lp = lg[:, ix - 1].float().log_softmax(-1)
                ce = -lp.gather(2, x[:, ix][:, :, None])[..., 0]     # (b, 11)
                topla["500m" if ad == "500" else "50m"] += ce.mean(1).sum().item()
                topla[int(ad)] += ce[:, 5].sum().item()
        return {k: v / n_pencere for k, v in topla.items()}

    # ortalama ablation için başlık başına pozisyon-başına ortalama z
    yakala = {}
    ilgili = sorted(set(ilk5 + kontrol_baslik))

    def kancaci(l, h):
        def k(act, hook=None):
            yakala.setdefault((l, h), []).append(act[:, :, h].detach().clone())
            return act
        return k
    kan = [(f"blocks.{l}.attn.hook_z", kancaci(l, h)) for l, h in ilgili]
    for i in range(0, n_pencere, 6):
        model.run_with_hooks(pencereler[i:i + 6], fwd_hooks=kan)
    ort_z = {k: torch.cat(v).mean(0) for k, v in yakala.items()}   # (512, dh)

    def kanc(kume, tip):
        out = []
        for l, h in kume:
            def k(act, hook=None, h=h, l=l):
                act = act.clone()
                act[:, :, h] = 0.0 if tip == "sıfır" else ort_z[(l, h)]
                return act
            out.append((f"blocks.{l}.attn.hook_z", k))
        return out

    t = icl(None)
    print(f"{'koşul':<36}{'L500':>8}{'L50':>8}{'puan(tek)':>11}{'puan(±5)':>10}")
    print(f"{'ablation yok':<36}{t[500]:>8.3f}{t[50]:>8.3f}{t[500] - t[50]:>11.3f}{t['500m'] - t['50m']:>10.3f}")
    icl_s = {"yok": t[500] - t[50], "yok_m": t["500m"] - t["50m"]}
    for ad, kume in [("en iyi 5 indüksiyon, ortalama", ilk5), ("5 rastgele zayıf başlık, ortalama", kontrol_baslik)]:
        t = icl(kanc(kume, "ortalama"))
        print(f"{ad:<36}{t[500]:>8.3f}{t[50]:>8.3f}{t[500] - t[50]:>11.3f}{t['500m'] - t['50m']:>10.3f}")
        icl_s[ad] = t["500m"] - t["50m"]
    t = icl(kanc(ilk5, "sıfır"))
    print(f"{'en iyi 5 indüksiyon, sıfır':<36}{t[500]:>8.3f}{t[50]:>8.3f}{t[500] - t[50]:>11.3f}{t['500m'] - t['50m']:>10.3f}")
    return sonuc
```

```
=== 7. Sıfır ve ortalama ablation ===
ikinci yarı kaybı (temiz): 0.223 nat
küme                                 sıfır  ortalama
en iyi indüksiyon başlığı 5.5        0.266     0.217
en iyi 5 indüksiyon başlığı          4.877     3.680
önceki-token başlığı 4.11            0.455     0.412
5 rastgele zayıf başlık (puan<0,05)   0.223     0.226
L0'ın 12 başlığı                    13.350     0.183
kontrol başlıkları: 3.7, 5.8, 9.3, 4.2, 8.10

TinyShakespeare GPT-2 token'ı: 338026; 96 pencere × 512 token (BOS + 511)
koşul                                   L500     L50  puan(tek)  puan(±5)
ablation yok                           4.155   5.185     -1.030    -0.686
en iyi 5 indüksiyon, ortalama          4.464   5.254     -0.790    -0.429
5 rastgele zayıf başlık, ortalama      4.179   5.193     -1.014    -0.662
en iyi 5 indüksiyon, sıfır             5.306   6.848     -1.542    -1.231
```

#### Bölüm 8: süperpozisyon oyuncağı ve elle örnekler

```
# ---------------------------------------------------------------------------
# Bölüm 8: Süperpozisyon oyuncağı
# ---------------------------------------------------------------------------
def oyuncak(S, n=5, m=2, adim=3000, tohum=0):
    """x ∈ [0,1]^n; her öznitelik 1-S olasılıkla etkin. x̂ = ReLU(W^T W x + b); önem 0,7^i."""
    g = uretec(tohum)
    W = nn.Parameter((torch.randn(m, n, generator=g) * 0.5).to(DEV))
    b = nn.Parameter(torch.zeros(n, device=DEV))
    imp = 0.7 ** torch.arange(n, device=DEV).float()
    opt = torch.optim.AdamW([W, b], lr=5e-3, weight_decay=0.0)
    gen = torch.Generator(device=DEV).manual_seed(tohum + 1)
    for a in range(adim):
        x = torch.rand(2048, n, device=DEV, generator=gen) * (torch.rand(2048, n, device=DEV, generator=gen) > S)
        xh = F.relu((x @ W.T) @ W + b)
        kayip = (imp * (x - xh).pow(2)).sum(-1).mean()
        opt.zero_grad()
        kayip.backward()
        opt.step()
    return W.detach(), b.detach(), kayip.item()


def elle_ornekler():
    """Süperpozisyon (3 öznitelik, 2 boyut) ve SAE (3 sözlük öğesi, 2 boyut) için elle hesaplanan örneklerin kodla doğrulaması."""
    a = torch.tensor([0.0, 2.0, 4.0]) * np.pi / 3                 # 0, 120, 240 derece
    W = torch.stack([a.cos(), a.sin()])                           # (2, 3): sütunlar birim vektör
    G = W.T @ W
    print("W^T W (3 öznitelik, 120 derece aralıklı):")
    print(np.array2string(G.numpy(), precision=3, suppress_small=True))
    for ad, x in [("x = (1, 0, 0)", [1.0, 0, 0]), ("x = (1, 1, 0)", [1.0, 1.0, 0])]:
        x = torch.tensor(x)
        h = W @ x
        xh = F.relu(W.T @ h)
        print(f"{ad}: h = Wx = {np.round(h.double().numpy(), 3).tolist()}; x̂ = ReLU(W^T h) = {np.round(xh.double().numpy(), 3).tolist()}; "
              f"hata² = {((x - xh) ** 2).sum().item():.4f}")
    M = torch.stack([a.cos(), a.sin()], 1)                        # (3, 2): satırlar birim vektör
    for ad, x in [("x = (0,6; 0)", [0.6, 0.0]), ("x = (0,1; 0,9)", [0.1, 0.9])]:
        x = torch.tensor(x)
        c = F.relu(M @ x)
        xh = c @ M
        rec = ((x - xh) ** 2).sum().item()
        l1 = c.abs().sum().item()
        print(f"SAE {ad}: c = {np.round(c.double().numpy(), 4).tolist()}; x̂ = {np.round(xh.double().numpy(), 4).tolist()}; "
              f"yeniden kurma = {rec:.4f}; ||c||_1 = {l1:.4f}; α = 0,1 ile kayıp = {rec + 0.1 * l1:.4f}")


def bolum_superpozisyon():
    baslik("8. Süperpozisyon oyuncağı: 5 öznitelik, 2 boyut")
    elle_ornekler()
    print()
    sonuc = []
    print(f"{'seyreklik S':>12}{'kayıp':>9}{'temsil edilen':>15}{'norm ||W_i||':>40}")
    for S in [0.0, 0.5, 0.8, 0.9, 0.95, 0.99]:
        en_iyi = min((oyuncak(S, tohum=s) for s in range(6)), key=lambda r: r[2])
        W, b, kayip = en_iyi
        norm = W.norm(dim=0).cpu().numpy()
        say = int((norm > 0.5).sum())
        sonuc.append((S, say, norm))
        print(f"{S:>12.2f}{kayip:>9.4f}{say:>15d}   " + "  ".join(f"{x:.2f}" for x in norm))
    W, _, _ = min((oyuncak(0.95, tohum=s) for s in range(6)), key=lambda r: r[2])
    var = (W.norm(dim=0) > 0.5).nonzero()[:, 0]
    Wn = W[:, var] / W[:, var].norm(dim=0, keepdim=True)
    ac = np.degrees(np.arctan2(Wn[1].cpu().numpy(), Wn[0].cpu().numpy())) % 360
    print(f"S = 0,95: temsil edilen {len(var)} özniteliğin yön açıları (derece): {np.sort(np.round(ac, 1)).tolist()}")
    return sonuc
```

```
=== 8. Süperpozisyon oyuncağı: 5 öznitelik, 2 boyut ===
W^T W (3 öznitelik, 120 derece aralıklı):
[[ 1.  -0.5 -0.5]
 [-0.5  1.  -0.5]
 [-0.5 -0.5  1. ]]
x = (1, 0, 0): h = Wx = [1.0, 0.0]; x̂ = ReLU(W^T h) = [1.0, 0.0, 0.0]; hata² = 0.0000
x = (1, 1, 0): h = Wx = [0.5, 0.866]; x̂ = ReLU(W^T h) = [0.5, 0.5, 0.0]; hata² = 0.5000
SAE x = (0,6; 0): c = [0.6, 0.0, 0.0]; x̂ = [0.6, 0.0]; yeniden kurma = 0.0000; ||c||_1 = 0.6000; α = 0,1 ile kayıp = 0.0600
SAE x = (0,1; 0,9): c = [0.1, 0.7294, 0.0]; x̂ = [-0.2647, 0.6317]; yeniden kurma = 0.2050; ||c||_1 = 0.8294; α = 0,1 ile kayıp = 0.2879

 seyreklik S    kayıp  temsil edilen                            norm ||W_i||
        0.00   0.0872              2   1.00  1.00  0.00  0.01  0.00
        0.50   0.1043              3   1.00  1.01  0.90  0.00  0.01
        0.80   0.0282              4   1.02  1.00  1.02  1.00  0.01
        0.90   0.0097              4   1.01  1.01  1.00  1.00  0.00
        0.95   0.0039              4   1.00  1.00  1.01  1.00  0.01
        0.99   0.0004              5   1.15  1.17  1.16  1.13  1.11
S = 0,95: temsil edilen 4 özniteliğin yön açıları (derece): [49.099998474121094, 139.10000610351562, 229.10000610351562, 319.1000061035156]
```

#### Bölüm 9: seyrek otokodlayıcı

```
# ---------------------------------------------------------------------------
# Bölüm 9: Seyrek otokodlayıcı (SAE) — Ders 0008'in GPT'si
# ---------------------------------------------------------------------------
class SAE(nn.Module):
    """2309.08600 (1)-(4): c = ReLU(M x + b), x̂ = M^T c; M satırları birim norm; bağlı ağırlık."""

    def __init__(self, d, n, tohum=SEED):
        super().__init__()
        g = uretec(tohum)
        self.W = nn.Parameter(torch.randn(n, d, generator=g))
        self.b = nn.Parameter(torch.zeros(n))

    def M(self):
        return self.W / self.W.norm(dim=1, keepdim=True)

    def kodla(self, x):
        return F.relu(x @ self.M().T + self.b)

    def coz(self, c):
        return c @ self.M()


def sae_egit(x, d_hid, alfa, adim=6000, B=4096, lr=1e-3, tohum=SEED):
    sae = SAE(x.shape[1], d_hid, tohum).to(DEV)
    opt = torch.optim.Adam(sae.parameters(), lr=lr)
    g = torch.Generator(device=DEV).manual_seed(tohum)
    kayit = []
    for a in range(adim):
        i = torch.randint(0, x.shape[0], (B,), device=DEV, generator=g)
        xb = x[i]
        c = sae.kodla(xb)
        xh = sae.coz(c)
        rec = (xb - xh).pow(2).sum(-1).mean()
        sp = c.abs().sum(-1).mean()
        kayip = rec + alfa * sp
        opt.zero_grad()
        kayip.backward()
        opt.step()
        if a % 500 == 0 or a == adim - 1:
            kayit.append((a, rec.item(), sp.item(), (c > 0).float().sum(-1).mean().item()))
    return sae, kayit


def bolum_sae():
    baslik("9. Seyrek otokodlayıcı (SAE): Ders 0008'in GPT'sinin artık akışında")
    g8 = import_module("0008_gpt")
    gpt = g8.yukle(aygit=DEV)
    gpt.eval()
    tok = g8.tokenizer_yukle()
    egit = np.fromfile(CIKTI / "0008_egitim.bin", dtype=np.uint16).astype(np.int64)
    dogr = np.fromfile(CIKTI / "0008_dogrulama.bin", dtype=np.uint16).astype(np.int64)
    T = 256
    KAT = 3                                                       # kayit[3] = 3. bloktan sonraki artık akış (6 bloktan ortası)
    d = gpt.cfg["d"]

    def pencere(ids):
        n = len(ids) // T
        return torch.from_numpy(ids[:n * T]).view(n, T)

    pe, pd = pencere(egit), pencere(dogr)

    @torch.no_grad()
    def akis(pen):
        cikti = []
        for i in range(0, len(pen), 64):
            kayit = []
            gpt(pen[i:i + 64].to(DEV), akis_kaydi=kayit)
            cikti.append(kayit[KAT].reshape(-1, d))
        return torch.cat(cikti)

    xe, xd = akis(pe), akis(pd)
    ort = xe.mean(0, keepdim=True)
    olcek = (xe - ort).pow(2).sum(-1).mean().sqrt()
    xe_n, xd_n = (xe - ort) / olcek, (xd - ort) / olcek
    print(f"GPT: {gpt.cfg}; artık akış kayit[{KAT}] (blok {KAT} çıkışı), d = {d}")
    print(f"eğitim vektörü {tuple(xe.shape)}, doğrulama {tuple(xd.shape)}; ortalama çıkarıldı, E||x||² = 1 olacak biçimde ölçeklendi (ölçek {olcek.item():.3f})")

    pd_dev = pd.to(DEV)

    @torch.no_grad()
    def ce(kanca=None):
        h = gpt.bloklar[KAT - 1].register_forward_hook(kanca) if kanca else None
        top, say = 0.0, 0
        for i in range(0, len(pd_dev), 64):
            x = pd_dev[i:i + 64]
            lg = gpt(x)
            top += F.cross_entropy(lg[:, :-1].reshape(-1, lg.shape[-1]).float(), x[:, 1:].reshape(-1), reduction="sum").item()
            say += x[:, 1:].numel()
        if h:
            h.remove()
        return top / say

    ce_temiz = ce()
    ce_ort = ce(lambda m, gi, ci: ort.view(1, 1, -1).expand_as(ci))
    print(f"doğrulama CE: temiz {ce_temiz:.4f} nat; artık akış ortalama vektörle değişince {ce_ort:.4f}")

    def degerlendir(sae, ad):
        with torch.no_grad():
            c = torch.cat([sae.kodla(xd_n[i:i + 8192]) for i in range(0, len(xd_n), 8192)])
            xh = sae.coz(c)
            mse = (xd_n - xh).pow(2).sum(-1).mean().item()
            l0 = (c > 0).float().sum(-1).mean().item()
            canli = torch.zeros(sae.W.shape[0], dtype=torch.bool, device=DEV)
            for i in range(0, len(xe_n), 16384):
                canli |= (sae.kodla(xe_n[i:i + 16384]) > 0).any(0)
        kanca = lambda m, gi, ci: (sae.coz(sae.kodla(((ci - ort) / olcek))) * olcek + ort)   # noqa: E731
        ce_s = ce(kanca)
        kurtarilan = (ce_ort - ce_s) / (ce_ort - ce_temiz)
        return dict(mse=mse, l0=l0, canli=int(canli.sum()), ce=ce_s, kurt=kurtarilan, c=c)

    n_hid = 4 * d
    print(f"SAE: d_hid = {n_hid} (R = 4), bağlı ağırlık, ReLU, satırları birim norm; 6000 adım, B = 4096, Adam 1e-3")
    print(f"{'α':>8}{'MSE':>9}{'L0':>8}{'canlı':>8}{'CE (SAE)':>10}{'kurtarılan':>12}{'süre':>8}")
    sweep = []
    for alfa in [3e-3, 1e-2, 3e-2, 1e-1]:
        t = time.time()
        sae, kayit = sae_egit(xe_n, n_hid, alfa)
        r = degerlendir(sae, alfa)
        sweep.append((alfa, sae, r, kayit))
        print(f"{alfa:>8.0e}{r['mse']:>9.4f}{r['l0']:>8.1f}{r['canli']:>8d}{r['ce']:>10.4f}{r['kurt']:>12.3f}{time.time() - t:>7.1f}s")
    # seçim kuralı: L0 <= 40 olan, kurtarılan en yüksek
    aday = [s for s in sweep if s[2]["l0"] <= 40] or sweep
    alfa, sae, r, kayit = max(aday, key=lambda s: s[2]["kurt"])
    print(f"seçilen α = {alfa:g} (kural: L0 ≤ 40 olanlar arasında en çok kayıp kurtaran)")
    kontrol("seçilen SAE: kurtarılan CE oranı > 0,5", r["kurt"] > 0.5, f"{r['kurt']:.3f}")
    print("seçilen SAE eğitim izi (adım, MSE, ||c||_1, L0):")
    for a, m, s_, l0 in kayit[::3] + [kayit[-1]]:
        print(f"  {a:>5d}  {m:.4f}  {s_:.3f}  {l0:.1f}")
    kontrol("satır normları 1", abs(sae.M().norm(dim=1) - 1).max().item() < 1e-5)

    # öznitelik yorumu
    c = r["c"]                                                    # (N, n_hid)
    ids = dogr[:len(c)]
    sikl = (c > 0).float().mean(0)
    maks = c.max(0).values
    canli = (sikl * len(c) >= 20).nonzero()[:, 0]
    print(f"doğrulamada ≥ 20 kez etkin öznitelik sayısı: {len(canli)} / {n_hid}")

    def saflik(a, k=20):
        """En büyük k etkinliğin en sık token'ının payı (token saflığı)."""
        v, i = a.topk(k, dim=0)
        out = []
        for j in range(a.shape[1]):
            t = np.bincount(ids[i[:, j].cpu().numpy()])
            out.append(t.max() / k)
        return np.array(out)

    sf = saflik(c[:, canli])
    nor = xd_n                                                    # standart taban: 384 nöron (pozitif uç)
    sn = saflik(nor)
    Q, _ = torch.linalg.qr(torch.randn(d, d, generator=uretec(SEED)).to(DEV))
    sr = saflik(nor @ Q)
    print(f"token saflığı (en büyük 20 etkinlikte en sık token payı), ortalama: SAE öznitelikleri {sf.mean():.3f}; "
          f"standart taban (nöron) {sn.mean():.3f}; rastgele dönmüş taban {sr.mean():.3f}")
    print(f"saflığı ≥ 0,5 olan birim payı: SAE {np.mean(sf >= 0.5):.3f}; nöron {np.mean(sn >= 0.5):.3f}; rastgele {np.mean(sr >= 0.5):.3f}")

    # en güçlü öznitelikler: etkin sayısı ≥ 20 olanlar arasında en büyük maksimum etkinlik
    sira = canli[torch.argsort(-maks[canli])][:8]
    print("\nen güçlü 8 öznitelik (doğrulamadaki en büyük etkinliğe göre; ≥ 20 kez etkin):")
    for j in sira.tolist():
        v, i = c[:, j].topk(5)
        sayac = np.bincount(ids[c[:, j].topk(20).indices.cpu().numpy()])
        en = int(sayac.argmax())
        print(f"öznitelik {j}: maks {maks[j].item():.3f}, etkin payı {sikl[j].item():.4f}, "
              f"top-20'de en sık token {tok.decode([en])!r} ({sayac.max()}/20)")
        for val, p in zip(v.tolist(), i.tolist()):
            on = tok.decode(ids[max(0, p - 5):p].tolist())
            tk = tok.decode([int(ids[p])])
            son = tok.decode(ids[p + 1:p + 3].tolist())
            print(f"    {val:.3f}  {on!r} [{tk!r}] {son!r}")
    # bağlama duyarlı öznitelikler: token saflığı düşük, ama güçlü
    sfull = np.zeros(n_hid)
    sfull[canli.cpu().numpy()] = sf
    dusuk = [j for j in torch.argsort(-maks).tolist() if sfull[j] > 0 and sfull[j] <= 0.35 and sikl[j] * len(c) >= 20][:4]
    print(f"\ntoken saflığı ≤ 0,35 olan öznitelikler: {int(((sf <= 0.35)).sum())} / {len(sf)}; en güçlü 4'ü:")
    for j in dusuk:
        v, i = c[:, j].topk(5)
        print(f"öznitelik {j}: maks {maks[j].item():.3f}, etkin payı {sikl[j].item():.4f}, token saflığı {sfull[j]:.2f}")
        for val, p in zip(v.tolist(), i.tolist()):
            on = tok.decode(ids[max(0, p - 5):p].tolist())
            tk = tok.decode([int(ids[p])])
            son = tok.decode(ids[p + 1:p + 3].tolist())
            print(f"    {val:.3f}  {on!r} [{tk!r}] {son!r}")
    return sweep, (alfa, sae, r), (sf, sn, sr)
```

```
=== 9. Seyrek otokodlayıcı (SAE): Ders 0008'in GPT'sinin artık akışında ===
GPT: {'V': 1024, 'd': 384, 'h': 6, 'M': 6, 'bagla': True}; artık akış kayit[3] (blok 3 çıkışı), d = 384
eğitim vektörü (411136, 384), doğrulama (49408, 384); ortalama çıkarıldı, E||x||² = 1 olacak biçimde ölçeklendi (ölçek 8.105)
doğrulama CE: temiz 3.2823 nat; artık akış ortalama vektörle değişince 6.5127
SAE: d_hid = 1536 (R = 4), bağlı ağırlık, ReLU, satırları birim norm; 6000 adım, B = 4096, Adam 1e-3
       α      MSE      L0   canlı  CE (SAE)  kurtarılan    süre
   3e-03   0.0491   329.0    1536    3.2816       1.000   18.2s
   1e-02   0.0727   205.2    1536    3.2972       0.995   19.3s
   3e-02   0.1088    80.3    1536    3.3481       0.980   18.4s
   1e-01   0.1706    13.8    1536    3.4958       0.934   18.8s
seçilen α = 0.1 (kural: L0 ≤ 40 olanlar arasında en çok kayıp kurtaran)
  [TAMAM] seçilen SAE: kurtarılan CE oranı > 0,5 — 0.934
seçilen SAE eğitim izi (adım, MSE, ||c||_1, L0):
      0  2.9125  30.570  768.7
   1500  0.3191  2.445  55.9
   3000  0.2323  1.893  29.9
   4500  0.1915  1.621  19.3
   5999  0.1627  1.450  14.5
   5999  0.1627  1.450  14.5
  [TAMAM] satır normları 1
doğrulamada ≥ 20 kez etkin öznitelik sayısı: 1448 / 1536
token saflığı (en büyük 20 etkinlikte en sık token payı), ortalama: SAE öznitelikleri 0.781; standart taban (nöron) 0.643; rastgele dönmüş taban 0.647
saflığı ≥ 0,5 olan birim payı: SAE 0.859; nöron 0.656; rastgele 0.682

en güçlü 8 öznitelik (doğrulamadaki en büyük etkinliğe göre; ≥ 20 kez etkin):
öznitelik 532: maks 1.648, etkin payı 0.0771, top-20'de en sık token '.' (20/20)
    1.648  'ch and strange' ['.'] '\nS'
    1.634  'ather or our office' ['.'] '\nY'
    1.618  'ucking off the other' ['.'] '\nBe'
    1.617  ' to the gaol' ['.'] '\n\n'
    1.616  ' your safety' ['.'] '\n\n'
öznitelik 765: maks 1.468, etkin payı 0.0919, top-20'de en sık token '\n' (20/20)
    1.468  'VING-MEN:' ['\n'] 'Here'
    1.451  ' openly:' ['\n'] "'Tis"
    1.450  'llected:' ['\n'] 'No more'
    1.448  'TRANIO:' ['\n'] 'Mist'
    1.439  'TRANIO:' ['\n'] 'Of P'
öznitelik 744: maks 1.350, etkin payı 0.0784, top-20'de en sık token '\n' (20/20)
    1.350  'lse her son.' ['\n'] '\nP'
    1.309  "ward our father's." ['\n'] 'Good'
    1.308  ' that jars.' ['\n'] 'How f'
    1.281  ' honour of my child.' ['\n'] '\nCA'
    1.268  ' and not fearful.' ['\n'] '\nP'
öznitelik 61: maks 1.233, etkin payı 0.0474, top-20'de en sık token ':' (20/20)
    1.233  'ears by speech' [':'] ' this is'
    1.221  'ain terms' [':'] ' your father'
    1.219  ' have no bigger' [':'] ' this doth'
    1.213  'Tis passing good' [':'] ' I pr'
    1.210  ' so disquiet' [':'] '\nThe'
öznitelik 197: maks 1.157, etkin payı 0.0282, top-20'de en sık token ' the' (20/20)
    1.157  ' To express' [' the'] ' like k'
    1.145  "\nI'll slit" [' the'] ' vill'
    1.118  '\nFeast with' [' the'] ' best'
    1.107  'uckily against' [' the'] ' bi'
    1.101  'eguile' [' the'] ' old p'
öznitelik 1401: maks 1.121, etkin payı 0.0810, top-20'de en sık token ',' (20/20)
    1.121  ';\nBeside' [','] ' so qu'
    1.071  ':\nMistress' [','] ' your father'
    1.056  'of your daughter' [','] ' who is'
    1.051  'orders grey' [','] '\nAs'
    1.034  'redit his own lie' [','] ' he did'
öznitelik 530: maks 1.118, etkin payı 0.0323, top-20'de en sık token 'And' (20/20)
    1.118  'ndertake,\n' ['And'] ' in my'
    1.079  ' look into,\n' ['And'] ' watch'
    1.077  ' should run,\n' ['And'] ' not un'
    1.070  'inisters\n' ['And'] ' in her'
    1.057  'end thy hand,\n' ['And'] ' pluck'
öznitelik 104: maks 1.114, etkin payı 0.0200, top-20'de en sık token ' m' (20/20)
    1.114  ', few in' [' m'] 'illion'
    1.105  'landers and like to' [' m'] 'ose\n'
    1.079  ' her more potent' [' m'] 'inis'
    1.063  'erchant and the' [' m'] 'erchan'
    1.024  'in music and' [' m'] 'athe'

token saflığı ≤ 0,35 olan öznitelikler: 90 / 1448; en güçlü 4'ü:
öznitelik 1055: maks 0.516, etkin payı 0.0300, token saflığı 0.35
    0.516  ' our external' [' part'] 's?'
    0.493  'imself with his good' [' arm'] 's in'
    0.489  '\nA mark so' [' blood'] 'y on'
    0.483  'ittle finger be' [' arm'] 'ed in'
    0.468  'reacherous' [' arm'] 'y le'
öznitelik 429: maks 0.505, etkin payı 0.0239, token saflığı 0.20
    0.505  's himself and c' ['at'] 'ches'
    0.465  'p. Here c' ['ea'] 'se more'
    0.464  'ringed cur' ['t'] 'ains'
    0.455  ': let them cur' ['t'] 'sy'
    0.447  ' our soft c' ['ond'] 'ition'
öznitelik 687: maks 0.502, etkin payı 0.0535, token saflığı 0.35
    0.502  'er how it should be' [' done'] '.\n'
    0.468  ' made, and all is' [' done'] ':\n'
    0.467  ' both; I must be' [' gone'] '.\n'
    0.448  ". But 'tis" [' gone'] '.\n'
    0.443  'Sir, he may' [' live'] ':\n'
öznitelik 1223: maks 0.478, etkin payı 0.0312, token saflığı 0.30
    0.478  ' wombs have b' ['orn'] 'e b'
    0.468  'O, my heart b' ['le'] 'eds'
    0.463  'ide,\nAnd b' ['urn'] ' in many'
    0.456  ' supposes b' ['le'] 'ared'
    0.455  ":\nI'll b" ['uck'] 'ler'
```

#### Çizim ve ana akış

```
# ---------------------------------------------------------------------------
# Çizim
# ---------------------------------------------------------------------------
def ciz(lens, ind, harita, dla, sweep, oyun, saf):
    plt.rcParams.update({"font.size": 9})
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.6))
    stil = ["tab:blue", "tab:orange"]
    for (istem, hedef, p, s), c in zip(lens, stil):
        ax[0].plot(range(len(p)), p, "o-", color=c, label=f"{istem[:22]}… → {hedef.strip()}")
        ax[1].plot(range(len(s)), s, "o-", color=c)
    ax[0].set_xlabel("artık akış durumu (0 = gömme+konum, k = blok k-1 çıkışı)")
    ax[0].set_ylabel("p(hedef)")
    ax[0].legend(fontsize=7)
    ax[1].set_yscale("log")
    ax[1].set_xlabel("artık akış durumu")
    ax[1].set_ylabel("hedefin sırası (1 = en olası)")
    fig.tight_layout()
    fig.savefig(CIKTI / "0033_logit_mercegi.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(11, 3.6))
    for a, m, bas, cm in [(ax[0], ind, "indüksiyon puanı", "viridis"), (ax[1], harita, "yamama etkisi (0-1)", "viridis"),
                          (ax[2], dla, "IOI: DLA (logit farkı)", "RdBu_r")]:
        vm = np.abs(m).max() if cm == "RdBu_r" else None
        im = a.imshow(m, cmap=cm, vmin=-vm if vm else None, vmax=vm, origin="lower", aspect="auto")
        a.set_xlabel("başlık")
        a.set_ylabel("katman")
        a.set_title(bas)
        fig.colorbar(im, ax=a, fraction=0.046)
    fig.tight_layout()
    fig.savefig(CIKTI / "0033_devre_haritasi.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
    ax[0].plot([o[0] for o in oyun], [o[1] for o in oyun], "o-")
    ax[0].set_xlabel("seyreklik S")
    ax[0].set_ylabel("temsil edilen öznitelik (2 boyutta, 5 öznitelikten)")
    ax[0].set_title("oyuncak süperpozisyon")
    ax[1].plot([s[2]["l0"] for s in sweep], [s[2]["kurt"] for s in sweep], "o-")
    for s in sweep:
        ax[1].annotate(f"α={s[0]:g}", (s[2]["l0"], s[2]["kurt"]), fontsize=7)
    ax[1].set_xlabel("L0 (etkin öznitelik sayısı)")
    ax[1].set_ylabel("kurtarılan CE oranı")
    ax[1].set_title("SAE: seyreklik ve sadakat")
    sf, sn, sr = saf
    ax[2].hist([sf, sn, sr], bins=np.linspace(0, 1, 11), label=["SAE özniteliği", "nöron", "rastgele taban"])
    ax[2].set_xlabel("token saflığı")
    ax[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(CIKTI / "0033_sae.png", dpi=130)
    plt.close(fig)


def main():
    import transformers
    import transformer_lens
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    print(f"Python {platform.python_version()} | torch {torch.__version__} | transformers {transformers.__version__} | "
          f"transformer_lens {getattr(transformer_lens, '__version__', '?')} | aygıt {torch.cuda.get_device_name(0) if DEV == 'cuda' else 'cpu'}")
    model = gpt2_yukle()
    c = model.cfg
    print(f"GPT-2 small: {c.n_layers} katman, {c.n_heads} başlık, d = {c.d_model}, d_baş = {c.d_head}, "
          f"normalleştirme {c.normalization_type}")
    with torch.no_grad():
        bolum_ayrisma(model)
        lens = bolum_logit_mercegi(model)
        dla = bolum_dla(model)
        ind, onc, duz, onc_duz = bolum_induksiyon(model)
        bolum_devre(model, ind, onc, duz, onc_duz)
        harita = bolum_yamama(model, duz)
        bolum_ablation(model, ind, duz, onc_duz)
    del model
    torch.cuda.empty_cache()
    oyun = bolum_superpozisyon()
    sweep, secim, saf = bolum_sae()
    ciz(lens, ind, harita, dla, sweep, oyun, saf)
    zirve = torch.cuda.max_memory_allocated() / 1e9 if DEV == "cuda" else 0
    baslik("Özet")
    print(f"tepe GPU belleği {zirve:.2f} GB; toplam süre {time.time() - T0:.0f} s")
    kontrol("tepe GPU belleği < 6 GB", zirve < 6.0, f"{zirve:.2f} GB")


if __name__ == "__main__":
    main()
```

```
=== Özet ===
tepe GPU belleği 4.13 GB; toplam süre 327 s
  [TAMAM] tepe GPU belleği < 6 GB — 4.13 GB
```

#### Şekiller

![Logit merceği: iki istem için hedef token olasılığı ve sırası, artık akış durumuna göre](gorsel/k1-sek-04.png)

*Şekil 4. Logit merceği (bölüm 2). Sol: hedefin olasılığı. Sağ: hedefin sırası (log ölçek). Karar IOI isteminde blok 9'da netleşir.*

![Üç ısı haritası: indüksiyon puanı, yamama etkisi ve IOI doğrudan logit katkısı, katman ve başlığa göre](gorsel/k1-sek-05.png)

*Şekil 5. GPT-2 small'ın 144 başlığı. Sol: indüksiyon puanı (bölüm 4). Orta: yamama etkisi (bölüm 6; tek başlık). Sağ: IOI DLA (bölüm 3). Üç harita aynı başlıkları göstermez: indüksiyon başlıkları 5-7. katmanlarda, IOI katkısı 9-11. katmanlarda.*

![Oyuncak süperpozisyon: temsil edilen öznitelik sayısı; SAE: L0 ve kurtarılan CE; token saflığı histogramı](gorsel/k1-sek-06.png)

*Şekil 6. Sol: oyuncak modelde temsil edilen öznitelik sayısı, seyreklikle (bölüm 8). Orta: SAE'de seyreklik (L0) ve sadakat (kurtarılan CE) ödünleşimi (bölüm 9). Sağ: token saflığı; SAE öznitelikleri, nöron ve rastgele tabana karşı.*

#### Çıktıyı okumak

- **Ayrışma (bölüm 1).** 26 terimin toplamı `resid_post[11]` ile 3,05·10⁻⁵ içinde eşit; açma ile logit farkı 1,91·10⁻⁶. Bileşenlerin ortalaması 2·10⁻⁷: uyumluluk kipinin ortalama merkezlemesi çalışıyor.
- **Logit merceği (bölüm 2).** Mary hedefi blok 9'da birinci olur (*p* = 0,9984); Germany blok 8'de (0,9909). İlk 7 blokta hedefin olasılığı 0'a yuvarlanır ve sırası yüzlerle binler arasındadır. Her iki istemde son katmanlar olasılığı düşürür (0,9984 → 0,6770; 0,9997 → 0,7266).
- **DLA (bölüm 3).** 48 istemde ortalama IO−S logit farkı 1,576; modelin ilk seçimi IO olan istem oranı 0,396. En büyük pozitif başlıklar 9.9 (+0,69), 10.10, 10.6, 10.0, 9.6; negatifler 10.7 ve 11.10. Bu liste Wang ve ark.'nın ad taşıyıcı (9.9, 9.6, 10.0) ve negatif ad taşıyıcı (10.7, 11.10) başlıklarıyla örtüşür; biz o makaleyi okumadık, adları bilgi olarak anıyoruz. Veri kümemiz (iki şablon, 10 ad) ve sayılarımız o makalenin sayılarıyla karşılaştırılmadı.
- **İndüksiyon (bölüm 4).** Tekrar eden rastgele dizide kayıp ilk yarıda 13,198 nat (düzgün tahmin 10,825'ten yüksek: model rastgele token'ı ayrıca "şaşırtıcı" bulur), ikinci yarıda 0,223 nat. 144 başlıktan 12'sinin indüksiyon puanı 0,4'ün üstünde; en yüksek 5.5 (0,937), 6.9, 5.1, 7.10, 7.2. Önceki-token başlığı 4.11 (0,988). **Puan ile kopyalama aynı şey değildir:** doğrudan kopyalama katkısı 7.2'de +1,50, 7.10'da +1,18, 6.9'da +1,10, ama en yüksek puanlı 5.5'te yalnız +0,31. Ad taşıyıcı 9.9 ve 9.6'nın katkısı da yüksek (+1,46, +1,43; puanları 0,50 ve 0,53): kopyalama ölçüsü indüksiyonu başka kopyalayıcılardan ayırmaz.
- **K-bileşimi (bölüm 5).** Önceki-token başlığı 4.11, dört indüksiyon başlığının (5.5, 6.9, 5.1, 7.10) hepsi için ağırlıklardan hesaplanan bileşim skorunda birinci (0,0896–0,1035; medyan 0,032–0,039, yani yaklaşık 2,3-3,2 kat). 4.7 yakın ikinci (0,085–0,098); neden bilmiyoruz. Skor ağırlık tabanlıdır, nedensellik kanıtı değildir.
- **Yamama (bölüm 6).** Tek başlık etkisi en çok 0,104 (5.1); 5.5 için 0,062. Beş indüksiyon başlığı birlikte 0,829. MLP 0'ın yamaması 0,850: bozuk çalıştırmada ikinci yarıdaki token'lar *Y*, MLP 0 token kimliğini akışa yazar; yama o kimliği değiştirir. Bu etki indüksiyon mekanizması hakkında bilgi vermez, ölçütün ve bozuk çalıştırmanın bir sonucudur.
- **Ablation (bölüm 7).** 5.5'i ablate etmek kaybı neredeyse değiştirmez (0,223 → 0,217 ortalama, 0,266 sıfır): başka başlıklar yedek. Beş başlık: 3,680 (ortalama), 4,877 (sıfır); yine de ilk yarının 13,198'inin çok altında, yani kalan başlıklar (puanı 0,4 üstü başka yedi) devam eder. 4.11 tek başına: 0,412 (ortalama), 0,455 (sıfır). Beş rastgele zayıf başlık: 0,226 ve 0,223 (temiz 0,223). Katman 0'ın 12 başlığı: sıfır 13,350, ortalama 0,183. Sıfır ablation burada modeli bozar.
- **Bağlam içi öğrenme puanı (bölüm 7).** TinyShakespeare, GPT-2 belirteci, 96 pencere × 512: 500. token kaybı 4,155; 50. token kaybı 5,185; puan −1,030 (tek token) ve −0,686 (her iki ucu ±5 token ortalamasıyla). En iyi 5 indüksiyon başlığını ortalamayla ablate edince −0,790 ve −0,429 (±5 puanında büyüklüğün %37'si silinir); 5 rastgele zayıf başlıkta −1,014 ve −0,662 (%3,5). Sıfır ablation: −1,542 ve −1,231 (her iki kayıp da yükselir; puan anlamsızlaşır). 96 pencere ve standart hata hesaplanmadı: farkın yönü görünür, büyüklüğü kesin değil.
- **Süperpozisyon (bölüm 8).** Elle örnek (3 öznitelik, 2 boyut) kodla çıktı: *x* = (1, 0, 0) hata 0; *x* = (1, 1, 0) hata 0,5. Oyuncakta 5 öznitelik, 2 boyut, her seyreklikte 6 tohumun en düşük kayıplısı: temsil edilen öznitelik *S* = 0 için 2, *S* = 0,5 için 3, *S* = 0,8-0,95 için 4, *S* = 0,99 için 5. *S* = 0,95'te dört yön 49,1°, 139,1°, 229,1°, 319,1° (90° aralıklı: iki dik eksen, karşıt uçlar): beşinci öznitelik temsil edilmedi. Bu 5 öznitelikli küçük bir oyuncaktır; gerçek modelde süperpozisyonu kanıtlamaz.
- **SAE (bölüm 9).** Doğrulama CE: temiz 3,2823; artık akış ortalama vektörle değişirse 6,5127. α taraması: 0,003 → L0 329, kurtarılan CE 1,000; 0,01 → 205, 0,995; 0,03 → 80, 0,980; 0,1 → 13,8, 0,934. L0 ≤ 40 kuralıyla α = 0,1 seçildi: MSE 0,1706 (*E*‖*x*‖² = 1 ölçeğinde; açıklanamayan varyans yaklaşık %17). Eğitim kümesinde ölü öznitelik yok (1536 canlı); doğrulamada ≥ 20 kez etkin 1448. Token saflığı ortalaması: SAE 0,781, nöron 0,643, rastgele döndürülmüş taban 0,647; saflığı ≥ 0,5 olan pay 0,859, 0,656, 0,682. Nöron tabanı rastgele tabandan ayrılmıyor: bu modelde akış koordinatlarının özel bir anlamı yok.
- **Öznitelikler.** En güçlü sekiz öznitelik tek token dedektörüdür: "." (532), satır sonu (765, 744), ":" (61), " the" (197), "," (1401), "And" (530), " m" (104). Bunlar en büyük etkinliğe göre seçildiği için en basit olanlardır. Token saflığı ≤ 0,35 olan 90 öznitelik var (1448'in %6,2'si). Örnekler (yalnız 5 örneğe bakarak okuduk, müdahaleyle sınamadık): 429, "c" ile başlayan bir sözcüğün ortasındaki parçalar (`cur|t|ains`, `c|at|ches`), saflık 0,20; 1223, "b" ile başlayan sözcük parçaları (`b|orn`, `b|le|eds`); 687, dize sonunda noktalama öncesi ' done', ' gone', ' live'.

> **Sınırlar: bu sonuçları abartma.** (1) GPT-2 small tek bir model; ölçek büyüyünce devreler değişir. (2) İndüksiyon ve yamama testi rastgele token dizisindedir; doğal metinde indüksiyon başlıklarının işlevi daha geniştir ve bu derste yalnız ICL puanıyla (96 pencere, hata çubuğu yok) dolaylı olarak ölçüldü. (3) Yamama sonuçları ölçüte ve bozuk çalıştırmanın seçimine bağlıdır (MLP 0 örneği). (4) Sıfır ve ortalama ablation aynı bileşeni farklı sorulara sokar; "gerekli" demek için ikisini ve yedek bileşenleri düşün. (5) IOI için yalnız doğrudan etki (DLA) ölçüldü; devrenin dolaylı kısmı kurulmadı; Wang ve ark. okunmadı. (6) SAE küçük bir GPT'de (11 M, d = 384), tek tohum, tek katman, 6000 adım; öznitelik yorumları elle okuma, sayısal doğrulama yok. Token saflığı kaba bir ölçüttür: tek token'a tepki veren özniteliği "tek anlamlı" saymaz, tam tersini de ispatlamaz. (7) SAELens ve Gemma Scope çalıştırılmadı; bu dersin hiçbir sayısı onlardan değil. (8) Süre ölçümleri paylaşılan GPU'da alındı.

### Sık yapılan hatalar

**Hata 1: Logit merceğini nedensel kanıt saymak.** Belirti: "model kararı blok 9'da veriyor, çünkü p(Mary) orada 0,9984." Neden: lens okumadır. Açma matrisi son katmanın tabanına göre eğitildi; erken blokta hedefin sırası binlerce çıkar (blok 0: 5565). Blok 11'de olasılık 0,6770'e *düşer*: sonraki katmanlar bu "kararı" geri alıyor ya da yumuşatıyor. Çözüm: "hangi bileşen gerekli?" sorusunu yamama ya da ablation ile sına; lensi hipotez üretmek için kullan.

**Hata 2: Sıfır ablation ile "bu başlık gerekli" demek.** Belirti: katman 0'ın 12 başlığı sıfırlanınca kayıp 0,223'ten 13,350'ye çıkar; "katman 0 indüksiyon için vazgeçilmez". Neden: aynı başlıklar ortalamayla değiştirilince kayıp 0,183. Sıfır, akışa dağılım dışı bir vektör soktu. Çözüm: ortalama ablation (ya da yeniden örnekleme) ile karşılaştır; ikisini birlikte raporla. Tersi de var: kontrol olarak rastgele zayıf başlıkları ablate et (0,223 → 0,226).

**Hata 3: Tek bileşen yamamasını devre sanmak.** Belirti: en yüksek indüksiyon puanlı 5.5'i yamadın, etki 0,062; "bu başlık önemsiz". Neden: devre dağıtık. Beş indüksiyon başlığı birlikte yamanınca etki 0,829; tek tek toplamları 0,383. Ablation'da da 5.5 tek başına kaybı değiştirmez (0,217), beşi birlikte 3,680 yapar. Çözüm: bileşen kümelerini birlikte yama; hem temizi bozuğa (yeterlilik) hem bozuğu temize (gereklilik) dene.

**Hata 4: Yamama sonucunu bozuk çalıştırmanın seçiminden bağımsız saymak.** Belirti: MLP 0'ın yamaması 0,850; "indüksiyonun anahtarı MLP 0". Neden: bozuk çalıştırmada ikinci yarının token'ları farklı (*Y*); MLP 0 token kimliğini akışa yazar. Yama, girdiyi bozuktan temize çevirmiş olur. Çözüm: bozuk çalıştırmayı hangi bilgiyi koparacak biçimde seçtiğini yaz; farklı bozuk çalıştırma (ör. ilk yarıyı değiştir) ile tekrarla.

**Hata 5: DLA'da sapmayı ve LN ölçeğini atlamak.** Belirti: bileşen katkılarının toplamı logit farkına eşit çıkmaz. Neden: logit `= W̃_U^T C(x)/σ + b̃_U`. *σ* son akıştan gelen tek sayıdır, bileşen başına hesaplanmaz; Δ*b* toplamın payıdır (burada +0,266 / 1,576 = %17). Çözüm: *C*(*v*ᵢ)/*σ*ₛₒₙ kullan, Δ*b*'yi ekle ve toplamı kodda doğrula (1,5761 = 1,5761). Unutma: DLA yalnız doğrudan etkiyi sayar.

**Hata 6: SAE'de seyrekliği ya da sadakati tek başına raporlamak.** Belirti: "SAE CE'nin %100'ünü kurtarıyor." Neden: α = 0,003'te kurtarılan CE 1,000 ama L0 329 (1536 özniteliğin %21'i her token'da etkin): seyrek değil, yorumlanması zor. α = 0,1: L0 13,8, kurtarılan CE 0,934, MSE 0,1706. Çözüm: α'yı tara, L0, MSE, kurtarılan CE ve ölü öznitelik sayısını birlikte yaz; yorum için seçtiğin noktayı gerekçelendir.

**Hata 7: Özniteliğe ilk beş örnekten ad vermek.** Belirti: "öznitelik 1223 = b harfi". Neden: en çok etkinleşen beş örnek 1223'te `b|orn`, `b|le|eds`, `b|urn`, `b|le|ared`, `b|uck`: sözcük başındaki "b" ve ardından gelen parça. Aynı özniteliğin orta etkinlikli örneklerine ve müdahaleye (özniteliği çıkar, CE ve sonraki token değişimine bak) bakmadan ad vermek, yanlış yorum üretir. En güçlü sekiz öznitelik tek token dedektörüydü; 90 öznitelik ise token saflığı ≤ 0,35 ile bağlama duyarlıydı. Çözüm: etkinlik dağılımının üst, orta ve alt kesitlerinden örnek oku; yorumu bir müdahaleyle sına.

**Hata 8: Eski TransformerLens arayüzünü kullanmak.** Belirti: `from transformer_lens import HookedTransformer` kurulu 4.4.1'de `ImportError` verir ("removed in TransformerLens 4.0"). Neden: 4.0'da `HookedTransformer` kaldırıldı. Çözüm: `TransformerBridge.boot_transformers("gpt2")` ve `enable_compatibility_mode()`; bu kipte LN ağırlıkları açma matrisine katlanır ve yazma ağırlıkları merkezlenir. Sonuç sayılarını (`b_U` sıfır olmaz) eski eğitim notlarındaki sayılarla karşılaştırırken bunu hesaba kat.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** 4 katmanlı, katman başına 2 başlıklı bir transformer'da artık akışı başlık düzeyinde yazıyoruz: gömme, konum, her başlık, her MLP. (`b_O` vektörleri sayılmıyor.) Kaç terim?

a) 10

b) 12

c) 14

d) 18

**Soru 2.** [BOS] *X* *X*, |*X*| = 20. İkinci kopyada *q* = 25 konumundaki token *X*₅. İndüksiyon başlığı hangi anahtar konuma bakmalı?

a) 5

b) 6

c) 24

d) 26

**Soru 3.** Temiz logit farkı `m_(temiz) = 21,486`, bozuk `m_(bozuk) = 0,392`. Bir başlığı yamayınca fark 8,6 oluyor. Normalleşmiş etki nedir?

a) 0,389

b) 0,400

c) 0,018

d) 2,5

**Soru 4.** Elle örnek F'de *x* = (0,1; 0,9), *c* = (0,1; 0,7294; 0), *x̂* = (−0,2647; 0,6317), *α* = 0,1. SAE kaybı nedir?

a) 0,2050

b) 0,0829

c) 0,4100

d) 0,2879

**Soru 5.** Katman 0'ın 12 başlığı sıfırlanınca ikinci yarı kaybı 13,350 nat; aynı başlıklar ortalamayla değiştirilince 0,183 nat (temiz 0,223). Doğru çıkarım hangisi?

a) Katman 0'ın başlıkları indüksiyon için vazgeçilmezdir; sıfırlayınca model çöker.

b) Sıfır ablation bu başlıklarda dağılım dışı bir girdi üretti; ortalama ablation başlıkların girdiye bağımlı kısmının bu görevde gerekli olmadığını gösteriyor.

c) Ortalama ablation her zaman sıfır ablation'dan daha doğrudur; sıfır kullanma.

d) İki sonuç çelişir; bu deneyden bir şey çıkarılamaz.

### Kendin yap

1. **Süperpozisyon ve sapma.** Elle örnek E'deki 3 özniteliği 120° aralıklı alın, *b* = (−0,1; −0,1; −0,1). (a) *x* = (1, 0, 0) için *x̂* ve hata. (b) *x* = (1, 1, 0) için *x̂* ve hata. (c) Sapmasız (*b* = 0) durumla karşılaştır; hangisi seyrek girdide iyidir? **Cevap:** (a) *Ge*₁ + *b* = (1 − 0,1; −0,5 − 0,1; −0,5 − 0,1) = (0,9; −0,6; −0,6); ReLU → (0,9; 0; 0); hata (1 − 0,9)² = 0,01. (b) *G*(*e*₁ + *e*₂) = (0,5; 0,5; −1); +*b* = (0,4; 0,4; −1,1); ReLU → (0,4; 0,4; 0); hata 2·0,6² = 0,72. (c) *b* = 0: (a) hata 0, (b) hata 0,5. Sapma negatif girişimi daha çok keser ama doğru öznitelikten de pay alır. Seyrek girdide (çoğu zaman tek öznitelik) sapmasız çözüm daha iyidir; sıkça iki öznitelik etkinse hataları karşılaştırmak gerekir. Bu hesabı kodla doğrula.
2. **İndüksiyon puanı.** *X* = [4, 8, 2, 6] (*L* = 4), dizi `[BOS 4 8 2 6 4 8 2 6]` (konum 0..8). Bir başlığın dikkat ağırlıkları: *A*[5, 2] = 0,9, *A*[6, 3] = 0,8, *A*[7, 4] = 0,7; her sorgu için önceki konuma ağırlık *A*[*q*, *q* − 1] = 0,05. (a) Sorgu aralığı ve anahtar ofseti. (b) `S_ind` ve `S_önc`. (c) Başlık hangi türdür? (d) *q* = 5 için hedef token ve anahtardaki token. **Cevap:** (a) *q* = *L* + 1..2*L* − 1 = 5..7; ofset *L* − 1 = 3: anahtarlar 5 − 3 = 2, 6 − 3 = 3, 7 − 3 = 4. (b) `S_ind = (0,9 + 0,8 + 0,7)/3 = 0,8`; `S_önc = 0,05`. (c) İndüksiyon başlığı (puan yüksek, önceki-token puanı düşük). (d) *q* = 5: token 4 (*X*₁); hedef *t*₆ = 8; anahtar 2'deki token 8. Hedef ile anahtardaki token aynıdır: başlık *X*₂'ye bakar ve kopyalar.
3. **SAE boyutu ve belleği.** *d* = 384, *R* = 4, bağlı ağırlık. Eğitim kümesi 411 136 vektör, float32. (a) Parametre sayısı. (b) Eğitim vektörlerinin belleği. (c) Kodlayıcı ve açıcı ayrı olsaydı parametre sayısı. (d) *α* artınca *L*₀ ve CE kurtarma nasıl değişir (çıktıya bak)? **Cevap:** (a) *M*: 1536·384 = 589 824; *b*: 1536; toplam 591 360. (b) 411 136·384 = 157 876 224 eleman; ×4 = 631 504 896 bayt = 0,588 GiB. (c) Ayrı kodlayıcı ve açıcı: 2·589 824 + 1536 + 0 = 1 181 184 (açıcıda sapma yok varsayımıyla). (d) Çıktı: *α* 0,003'ten 0,1'e çıkınca *L*₀ 329'dan 13,8'e, kurtarılan CE 1,000'den 0,934'e düşer: seyreklik arttıkça sadakat azalır.

## Cevaplar

### Konu 1: Mekanistik yorumlanabilirliğe giriş

#### Önce hatırla

**Soru 1.** *x* ← *x* + Attn(Norm(*x*)), sonra *x* ← *x* + FFN(Norm(*x*)). Her blok akışa yalnız *toplar*. Toplamlar telescope eder: `x_L = x_0 + Σ_ℓ (a_ℓ + m_ℓ)`. Bu ders bu toplamı terim terim okur.

**Soru 2.** *A* = softmax(*QK*ᵀ/√(*d*ₕ) + maske), *z* = *AV*, çıktı `zW_O`. Başlıkları birleştirmek (concat) ve `W_O` ile çarpmak, her başlığın `z_h W_O^h` çıktısını toplamaya eşittir. Başlıklar akışa bağımsız yazar.

**Soru 3.** Çapraz entropi, nat (doğal logaritma). Düzgün tahmin ln *V* = ln 50257 = 10,825 nat. Bu derste "kayıp düştü" demek, bu nat sayısının düşmesidir.

#### Kendini sına

**Soru 1: c)** Doğru: 1 + 1 + 4·2 + 4 = 14. 10, başlıkları katman başına tek terim sayar (2 + 4 + 4). 12, gömme ve konum terimlerini unutur (8 + 4). 18, her katman için dikkat çıktısını başlıkların yanında ayrıca (+4) sayar; bu çift sayımdır, çünkü katman dikkat çıktısı başlıkların toplamıdır. GPT-2 small'da aynı hesap 2 + 144 + 12 = 158 (b\_O hariç).

**Soru 2: b)** Doğru: *q* − (*L* − 1) = 25 − 19 = 6. Konum 6, ilk kopyada *X*₆'dır, yani *X*₅'in ardından gelen token. 5, *X*₅'in kendi ilk konumudur (token eşleşmesi, ardından değil). 24, önceki token'dır. 26, ikinci kopyada ileriye bakar; nedensel maske buna izin vermez.

**Soru 3: a)** Doğru: (8,6 − 0,392)/(21,486 − 0,392) = 8,208/21,094 = 0,389. 0,400, bozuk değeri çıkarmadan 8,6/21,486 hesaplar. 0,018, 0,392/21,486'dır. 2,5 anlamsızdır: etki 0 ile 1 arasında beklenir.

**Soru 4: d)** Doğru: yeniden kurma 0,3647² + 0,2683² = 0,2050; *α*‖*c*‖₁ = 0,1·0,8294 = 0,0829; toplam 0,2879. 0,2050 yalnız yeniden kurma terimidir. 0,0829 yalnız seyreklik terimidir. 0,4100, yeniden kurma terimini iki katına çıkarır.

**Soru 5: b)** Doğru: sıfır, başlık çıktısının ortalaması sıfır olmadığı için akışa görülmemiş bir vektör sokar ve model bozulur; bu başlığın *işlevinin* gerekli olduğunu göstermez. Ortalama ablation girdiye bağımlı kısmı siler, ortalama katkıyı korur: kayıp temiz değerin altında kalır (0,183 < 0,223, fark 0,04 nat; hata çubuğu hesaplanmadı, bu yüzden "gürültüden ayrılır" demiyoruz). Üçüncü seçenek fazla kesin: ortalama da dağılım seçimine bağlıdır (burada aynı partinin ortalaması). Dördüncüsü çelişkiyi yanlış okur; iki sayı farklı sorulara cevap verir.

## Ders özeti

- Artık akış gömme, konum, 12 dikkat ve 12 MLP çıktısının toplamıdır: 26 terim, toplam ‖*x*¹²‖ = 477,8. Logit merceğinde " Mary" sırası gömmede 43 263, blok 8'de 23, blok 9'da 1'dir (*p* = 0,9984). 48 istemde ortalama logit farkı 1,576'dır; dikkat başlıkları toplamı +1,130, MLP toplamı +0,198 katkı verir.
- Yamamada temiz fark 21,486, bozuk fark 0,392'dir. Başlık 5.1 tek başına *E* = 0,104, beş indüksiyon başlığı birlikte *E* = 0,829 verir. SAE örneğinde *α* = 0,1 ile *x* = (0,6; 0) için yeniden kurma hatası 0, kayıp 0,06'dır.

## Gezinme

- Önceki ders: Derin Öğrenme 7.8 — Görü-dil modelleri (yakında)
- Sonraki ders: yok
- Aşama dizini: [Derin Öğrenme 7 — Transformer, LLM ve görü-dil modelleri: dizin](https://rose-omer.github.io/ml-yol-haritasi/asama-7/index.html)
- Kod (depo): [https://github.com/rose-omer/ml-yol-haritasi](https://github.com/rose-omer/ml-yol-haritasi)

## Kaynaklar

Kaynak 1: [Olsson ve ark. — In-context Learning and Induction Heads (2022)](https://arxiv.org/abs/2209.11895) — Konu 1: . "Induction Heads" bölümü: [A][B] … [A] → [B] devresi, tekrar eden rastgele dizide tanım (prefix matching ve copying); "In-context learning score" (500. ve 50. token kaybı farkı); Argument 1 (faz değişimi, kayıp eğrisindeki sıçrama), Argument 3 (doğrudan ablation). Makale ilişkiyi dolaylı kanıt olarak sunar.

Kaynak 2: [Cunningham ve ark. — Sparse Autoencoders Find Highly Interpretable Features in Language Models (2023)](https://arxiv.org/abs/2309.08600) — Konu 1: . §2: bağlı ağırlıklı ReLU otokodlayıcı, (1)-(4) ve kayıp (4); satır normu; §3 yorumlama (otomatik yorumlanabilirlik, ablation ile çıktı etkisi); Ek C.3: ölü öznitelikler.

Takıldığın adımı yorumlara yaz; ders numarasını ve adımı belirt.
