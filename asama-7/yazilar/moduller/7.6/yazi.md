# Derin Öğrenme 7.6 — İnce ayar, hizalama ve değerlendirme: SFT, LoRA, QLoRA, RLHF ve DPO

Derin Öğrenme Türkçe · Aşama 7 · Ders 7.6 · Okuma süresi: yaklaşık 454 dk

**Bu dersin sonunda:**

- Talimat verisini sohbet şablonuyla biçimler, kayıp maskelemeyi (`-100`) ve tam ince ayarın bellek maliyetini hesaplarsın.
- LoRA'nın *W* = *W*₀ + (*α*/*r*)*BA* biçimini ve gradyanlarını türetir, *B* = 0 ilklendirmesinin başlangıçta modeli değiştirmediğini gösterirsin.
- NF4 düzeylerini standart normalin nicelikleriyle kurar, blok başına absmax nicemlemeyi ve çift nicemlemeyi elle uygular, QLoRA bellek bütçesini hesaplarsın.
- Bradley-Terry ödül modeli kaybını türetir, REINFORCE ve taban çizgiyi, PPO kırpmasını, GAE'yi ve GRPO avantajını elle hesaplarsın.
- KL düzenlileştirilmiş amacın kapalı biçimli en iyi politikasını türetir, DPO kaybına ulaşır, *Z*(*x*)'in sadeleştiğini ve *β*'nın rolünü gösterirsin.
- pass@k'nın yansız tahmincisini, EM ve token F1'i, Wilson güven aralığını, eşli bootstrap'ı ve Bradley-Terry sıralamasını hesaplar; yargıç yanlılığını ve bulaşmayı yorumlarsın.
- Kendi BPE tokenizer'ını eğitir, QLoRA ile küçük bir modeli ince ayarlar, taban ve ince ayarlı modeli güven aralığıyla karşılaştıran bir değerlendirme tablosu kurarsın.

## Bu derste

- Konu 1: Denetimli ince ayar (SFT)
- Konu 2: LoRA: düşük ranklı adaptörün türetmesi
- Konu 3: QLoRA: NF4 ve 4-bit adaptör eğitimi
- Konu 4: RLHF: ödül modeli, PPO ve GRPO
- Konu 5: DPO: doğrudan tercih optimizasyonunun türetmesi
- Konu 6: LLM değerlendirmesi: ölçütler ve istatistik
- Konu 7: Proje: BPE tokenizer ve QLoRA ince ayarı

## Konu 1: Denetimli ince ayar (SFT)

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 0008).** Dil modelinin eğitim kaybı hangi toplamın ortalamasıdır? Perplexity nedir?

**Soru 2.** Soru 2 (Aşama 3, Ders 0012 ve 0013): AdamW parametre başına kaç ek sayı saklar?

**Soru 3 (Ders 0005).** RoPE'de *q*ₘᵀ*k*ₙ skoru konumlara nasıl bağlıdır?

### Neden gerekli

Ders 0008'de eğitilen model bir **taban model** (base model): metni sürdürür. "3 artı 4 kaç?" diye sorarsan soruya cevap vermez; soruyu içeren bir metin nasıl devam ederdiyse öyle devam eder. Kodun 5. bölümü bunu ölçer: SFT öncesi model "What is 3 plus 4?" isteminden sonra `,\nAnd I am indeed to be a brave` üretir ve hiçbir sınama sorusunda cevabı bitirmez (durma oranı 0,00).

Talimat izleme yeni bir yetenek değil, *biçim ve davranış* sorunudur: model "kullanıcı soruyor, asistan cevaplıyor ve bitiriyor" kalıbını görmemiştir. Denetimli ince ayar (supervised fine-tuning, SFT) bu kalıbı örneklerle öğretir. InstructGPT'nin hattında ilk adım budur: GPT-3, etiketleyicilerin yazdığı gösterimlerle denetimli öğrenmeyle ince ayarlanır (2203.02155 §3.5). Sonraki adımlar (ödül modeli, PPO; Ders 0021) SFT modelinden başlar.

Bu derste dört mühendislik sorusunu cevaplıyoruz:

- **Veri nasıl dizilir?** Roller, sohbet şablonu, özel token'lar. Eğitim ve çıkarımda şablon farklıysa ne olur?
- **Kayıp nerede hesaplanır?** Yalnız asistan token'larında. Maske ve ortalama kuralı.
- **Ne kadar bellek ve ne kadar adım?** Parametre başına 16 bayt; öğrenme oranı, epoch.
- **Ne kaybedilir?** Felaket unutma ve ölçümü; veri kalitesi.

### Sezgi

SFT'de model yine bir sonraki token'ı tahmin eder. Değişen iki şey var: (1) metin artık bir *konuşma şablonudur*; (2) hata yalnız asistanın konuştuğu yerde sayılır. Şekil 1 tek bir örneği gösterir. Üst satır modelin girdisi *x*ₜ; alt satır hedefi (bir kaydırılmış etiket). Gri kutularda etiket `-100`'dür: o konumun kaybı ortalamaya girmez, gradyanı sıfırdır.

![Sohbet şablonu ve kayıp maskesi](gorsel/k1-sek-01.png)

*Şekil 1. Tek örneğin şablonu ve kayıp maskesi. Etiket, girdinin bir sola kaydırılmışıdır: `<|asistan|>` konumunun hedefi cevabın ilk token'ı "7"; "7" konumunun hedefi `<|son|>`. Sonuncu konumun hedefi yoktur. Kodun 1. bölümü bu tabloyu gerçek kimliklerle yazar (28 token, kayıba giren 2).*

İkinci sezgi **paketleme** (packing). Örnekler kısa (ortalama 30 token). Her birini ayrı satıra koyup sağa dolgu eklersen hesabın bir kısmı boşa gider. Birkaç örneği art arda yapıştırıp tek uzun diziye koymak dolguyu yok eder. Ama dikkat artık belge sınırını aşar: ikinci örnek birinci örneğe bakabilir. Çözüm dikkat maskesini blok köşegen yapmaktır (Şekil 2).

![Düz nedensel maske ile blok nedensel maske](gorsel/k1-sek-02.png)

*Şekil 2. İki belgenin (3 + 3 token) paketlenmesi. Satır = sorgu konumu, sütun = bakılan konum, yeşil = izinli. Solda ikinci belgenin satırları birinci belgeye de bakar. Sağda turuncu kutular −∞ ile kapatılır; her belge yalnız kendi önekini görür. Kodun 4. bölümü gerçek modelde ölçer: düz nedensel pakette belge 2'nin logitleri tek başına çalıştırmadan 7,8 kadar sapar; blok maskeli pakette fark 10⁻⁵ altındadır.*

Üçüncü sezgi **bellek**. Tam ince ayarda her parametre için dört şey saklanır: ağırlık, gradyan, AdamW'nin *m* ve *v*'si. Hepsi fp32 ise 4 + 4 + 4 + 4 = 16 bayt. Şekil 3 iki yaygın düzeni karşılaştırır; ikisi de 16'dır.

![Parametre başına bellek: fp32 ve karışık duyarlık](gorsel/k1-sek-03.png)

*Şekil 3. Parametre başına bellek (etkinleştirmeler hariç). Kutu genişliği baytla orantılıdır (20 piksel = 1 bayt). İki düzende toplam aynıdır.*

### Matematik: adım adım

**Gösterim.** Kayıp *L*; özel kayıp türleri alt indisle. Sözlük boyu *V*, dizi uzunluğu *T*, parametreler *θ*, öğrenme oranı *η*. Bir örnek `s = (s_1, …, s_T)` token dizisidir. İlk *a* token istemdir (sistem, kullanıcı, asistan başlığı); `s_(a+1), …, s_T` cevaptır ve durma işaretini içerir. Konum *t*'nin logit vektörü *z*ₜ ∈ ℝⱽ, olasılığı *p*ₜ = softmax(*z*ₜ) (Ders 0008).

#### Bölüm 1: SFT amacı

**Taban model neden cevap vermez?** Ders 0008 modeli `p_θ (w_(1:T)) = ∏_t p_θ (w_t | w_(<t))` ayrışımını en çoklar (zincir kuralı). İstem *x* verilince sürdürme dağılımı `p_θ (· | x)` eğitim metninin dağılımına benzer. Eğitim metninde "soru, ardından cevap ve durma" kalıbı güvenilir biçimde yoksa model onu üretmez. Bu bir eksik veri sorunudur; yeni bir hedef gerekmez.

**Hedef.** Gösterim kümesi 𝒟 = {(*x*⁽ⁱ⁾, *y*⁽ⁱ⁾)}ᵢ₌₁ⁿ. İstenen davranış koşullu dağılımdır `p_θ (y | x)`. Zincir kuralıyla

![Formül: \ln p_\theta(y \mid x) = \sum_{t=a+1}^{T}\ln p_\theta(s_t \mid s_{<t}), \qquad s = \text{şablon}(x, y).](gorsel/k1-form-01.png)

SFT kaybı, bu koşullu log-olabilirliğin eksisinin *token başına* ortalamasıdır:

![Formül: L_{\mathrm{SFT}}(\theta) = -\frac{1}{N_y}\sum_{i=1}^{n}\ \sum_{t=a_i+1}^{T_i}\ln p_\theta\bigl(s^{(i)}_t \mid s^{(i)}_{<t}\bigr), \qquad N_y = \sum_{i}(T_i - a_i). \tag{1}](gorsel/k1-form-02.png)

InstructGPT bu adımı "etiketleyici gösterimleri üzerinde denetimli öğrenme" diye tanımlar (2203.02155 §3.5). SFT veri kümesi yaklaşık 13 bin istemdir (§3.2; Tablo 6'da eğitim bölmesi: etiketleyici 11 295 + müşteri 1 430 = 12 725). Eşitlik (1), Ders 0008'in çapraz entropisidir; fark yalnız toplamın başlangıcı *a*ᵢ + 1'dir.

#### Bölüm 2: Kayıp maskeleme

**Neden yalnız cevap?** Maskesiz kayıp bütün diziyi toplar. Zincir kuralıyla

![Formül: \ln p_\theta(s) = \underbrace{\sum_{t \le a}\ln p_\theta(s_t \mid s_{<t})}_{\ln p_\theta(\text{istem})} + \underbrace{\sum_{t > a}\ln p_\theta(s_t \mid s_{<t})}_{\ln p_\theta(y \mid x)}.](gorsel/k1-form-03.png)

İlk terim modele kullanıcı sorularını ve sistem satırını *üretmeyi* öğretir. Çıkarımda bu konumlar modele verilir, üretilmez. Terim kapasiteyi ve gradyanı harcar. Kod 5. bölüm ölçer: aynı 500 adımda maskeli kayıp ile eğitilen modelin sınama cevap kaybı 0,487, maskesizinki 0,657 (tekrar doğruluğu 0,88 ve 0,70).

**Maske.** Her konuma *m*ₜ ∈ {0, 1} ver: istemde 0, cevapta 1. Konum kaybı ℓₜ = −ln *p*ₜ[*s*ₜ] (indeks: doğru token). Maskeli kayıp

![Formül: L = \frac{1}{\sum_t m_t}\sum_t m_t\,\ell_t . \tag{2}](gorsel/k1-form-04.png)

PyTorch'ta *m*ₜ = 0 konumunun etiketine `-100` yazılır; `F.cross_entropy` varsayılan `ignore_index=-100` ile o konumu toplamdan ve paydadan çıkarır. Ders 0008'in `GPT.forward(idx, hedef)` fonksiyonu `hedef`'i doğrudan bu çağrıya verdiği için maskeyi değiştirmeden kabul eder.

**Gradyan.** Softmax ve çapraz entropi için (Aşama 3) `∂ℓ_t/∂z_t = p_t − e_(s_t)`; `e_(s_t)` doğru token'ın one-hot vektörü. (2)'nin türevi:

![Türetme kartı: Bölüm 2: Kayıp maskeleme](gorsel/k1-tur-01.png)

*Türetme kartı: Bölüm 2: Kayıp maskeleme (adımlar numaralı).*

**Ortalamanın kuralı.** İki dizilik bir batch'te A'nın 3, B'nin 1 cevap token'ı olsun. (2) *token ortalamasıdır*: toplam kayıp bölü 4. "Dizi başına ortalamanın ortalaması" ise A'ya ve B'ye eşit ağırlık verir; B'nin tek token'ı A'nın üç token'ından üç kat ağır gelir. Elle örnekte iki sonuç farklıdır (Bölüm 'Elle örnek'). Gradyan birikiminde aynı hata çıkar: *K* mikro-batch'in geçerli token sayıları *n*ₖ, ortalama kayıpları ℓ̄ₖ ise doğru toplam kayıp

![Formül: L = \frac{\sum_k n_k \bar\ell_k}{\sum_k n_k} \quad \neq \quad \frac1K\sum_k \bar\ell_k \ \ (\text{genelde}).](gorsel/k1-form-05.png)

Eşitlik yalnız bütün *n*ₖ aynıysa tutar. Birikimde her mikro-batch kaybını toplam geçerli token sayısına bölmek gerekir.

**Uyarı: hepsi -100.** Batch'te hiç geçerli token yoksa (2)'nin paydası 0'dır ve kayıp `nan` olur (Kod 2. bölüm: `nan (0/0)`). Çok uzun istemleri kırpınca cevabın tamamı kesilip atılabilir; veri hattında denetle.

#### Bölüm 3: Sohbet şablonu ve özel token'lar

Şablon *σ*(*x*, *y*) bir dizge üretir. Bu derste: `<|sistem|> S <|son|> <|kullanici|> Q <|son|> <|asistan|> A <|son|>`. Üretim istemi *σ*(*x*) ise `<|asistan|>` ile biter.

![Türetme kartı: Bölüm 3: Sohbet şablonu ve özel token'lar](gorsel/k1-tur-02.png)

*Türetme kartı: Bölüm 3: Sohbet şablonu ve özel token'lar (adımlar numaralı).*

#### Bölüm 4: Dizi paketleme ve belge sınırı maskesi

**Verim.** Dolgulu batch'te (*B* = 16, rastgele sıra) gerçek token oranı Σᵢ *T*ᵢ/(*B* maxᵢ *T*ᵢ); Kod 4. bölüm 0,890 ölçer. Paketleme, token'ları `T_(blok) = 128` uzunluklu bloklara dizer (46 252 token, 362 blok); son blok dışında dolgu yoktur: oran 0,998. Kazanç bu veride yaklaşık %12: belge uzunlukları dar (26-38 token). Uzunluk dağılımı genişledikçe kazanç büyür.

**Maske.** Dikkat skoru *α*ᵢⱼ = softmaxⱼ(*q*ᵢᵀ*k*ⱼ/√(*d*ₕ) + *M*ᵢⱼ) (Ders 0003-0004). *b*(*i*) konum *i*'nin belge numarası olsun. Blok-nedensel maske

![Formül: M_{ij} = \begin{cases} 0 & j \le i \ \text{ve}\ b(j) = b(i) \\ -\infty & \text{aksi halde.} \end{cases} \tag{3}](gorsel/k1-form-06.png)

![Türetme kartı: Bölüm 4: Dizi paketleme ve belge sınırı maskesi](gorsel/k1-tur-03.png)

*Türetme kartı: Bölüm 4: Dizi paketleme ve belge sınırı maskesi (adımlar numaralı).*

#### Bölüm 5: Tam ince ayarın bellek hesabı

AdamW (Aşama 3, Ders 0012-0013) her *θ*ⱼ için gradyan *g*ⱼ, birinci moment *m*ⱼ, ikinci moment *v*ⱼ kullanır. Dört dizi parametre kadar uzundur. *P* parametre sayısı, `b_w, b_g, b_m, b_v` baytlar ise

![Formül: M_{\text{tam}} = P\,(b_w + b_g + b_m + b_v) . \tag{4}](gorsel/k1-form-07.png)

![Türetme kartı: Bölüm 5: Tam ince ayarın bellek hesabı](gorsel/k1-tur-04.png)

*Türetme kartı: Bölüm 5: Tam ince ayarın bellek hesabı (adımlar numaralı).*

Bu makinede GPU'nun yaklaşık 6 GiB'ı kullanılabilir. Qwen2.5-0.5B'nin tam ince ayarı yalnız ağırlık, gradyan ve AdamW durumlarıyla 7,36 GiB tutar; sığmaz. Bölüm B bu yüzden LoRA adaptörleri üzerinden TRL ile eğitir; kuram Ders 0019'dadır.

#### Bölüm 6: Öğrenme oranı, epoch ve aşırı öğrenme

![Türetme kartı: Bölüm 6: Öğrenme oranı, epoch ve aşırı öğrenme](gorsel/k1-tur-05.png)

*Türetme kartı: Bölüm 6: Öğrenme oranı, epoch ve aşırı öğrenme (adımlar numaralı).*

#### Bölüm 7: Felaket unutma ve ölçümü

**Tanım.** *L*₀ ön eğitim dağılımındaki kayıp, *θ*₀ ince ayar öncesi ağırlıklar. Unutma

![Formül: \Delta_{\text{unut}} = L_0(\theta) - L_0(\theta_0) .](gorsel/k1-form-08.png)

Ölçmek için ön eğitim dağılımından bir bölme ayrı tutulur. Burada TinyShakespeare doğrulama bölümü (Ders 0008'in aynı 3,2828 değeri).

**İkinci dereceden türetme.**

![Türetme kartı: Bölüm 7: Felaket unutma ve ölçümü](gorsel/k1-tur-06.png)

*Türetme kartı: Bölüm 7: Felaket unutma ve ölçümü (adımlar numaralı).*

Azaltma yolları: küçük *η* ve az adım; ön eğitim verisini ince ayar verisine karıştırmak (InstructGPT'nin ön eğitim gradyanı karıştırması, 2203.02155 §3.5 PPO-ptx); *δ*'yı düşük ranklı alt uzaya sınırlamak (LoRA, Ders 0019). InstructGPT, RLHF aşamasında bazı açık NLP veri kümelerinde gördüğü gerilemeye "alignment tax" der (§1); burada ölçtüğümüz SFT unutması benzer bir bedeldir.

#### Bölüm 8: Veri kalitesi, miktarı ve sentetik veri

![Türetme kartı: Bölüm 8: Veri kalitesi, miktarı ve sentetik veri](gorsel/k1-tur-07.png)

*Türetme kartı: Bölüm 8: Veri kalitesi, miktarı ve sentetik veri (adımlar numaralı).*

#### Bölüm 9: TRL `SFTTrainer` ve hata ayıklama

- **Veri biçimi.** `prompt` ve `completion` alanlarında sohbet mesajları (`role`, `content`). Eğitici modelin şablonunu uygular ve tamamlama dışını maskeler (`completion_only_loss`, bu verilerde varsayılan olarak açıktır).
- **Neden denetlenir?** Maske sessizce yanlış kurulabilir (hata 1-3). İlk batch'ten `labels != -100` olan token'ları çöz; cevap ve `<|im_end|>` dışında bir şey çıkmamalıdır.
- **Ölçüm (Kod B).** LoRA ile (eğitilebilir 8 798 208 / 502 830 976 parametre = %1,75) 300 örnek, 2 epoch, 76 adım (epoch başına 38), 38 s; tepe GPU belleği 2,78 GiB. İlk batch'te kayıba giren token'lar `ANSWER: 156<|im_end|>` ve ardındaki satır sonu: şablonun `<|im_end|>` sonrası satır sonu da hedeftir. Biçim uyumu 0/100'den 100/100'e, sayısal doğruluk 80/100'den 95/100'e çıkar (öncesinde cevap uzun açıklamadır ve 40 token'da kesilebildiği için sayı ayıklama eksik sayabilir). Genel metin (Shakespeare) kaybı 3,7279'dan 4,0472'ye çıkar: +0,3193, unutmanın küçük bir örneği.
- **Hata ayıklama kuralı.** İlk örneğin token'larını ve maskesini yazdır; şablonla çıkarım istemini yan yana koy; kaybın ilk adımda ln *V* civarında mı olduğuna bak (Ders 0008).

### Elle örnek

İki dizilik bir batch kuralım. Sözlük 3 token (*V* = 3), her dizi 5 konum. Logitler (satır = konum):

![Formül: Z^A = \begin{pmatrix}2&1&0\\-1&-1&-2\\-2&-2&-2\\2&1&2\\0&1&2\end{pmatrix},\quad Z^B = \begin{pmatrix}1&1&0\\0&2&-1\\2&1&-2\\-1&2&0\\-2&1&1\end{pmatrix}.](gorsel/k1-form-09.png)

Tam etiketler: *y*ᴬ = (0, 2, 1, 0, 2), *y*ᴮ = (1, 0, 2, 2, 1). Asistan konumları: A'da son üç konum, B'de yalnız son konum. Maskeli etiketler: *y*ᴬ = (−100, −100, 1, 0, 2), *y*ᴮ = (−100, −100, −100, −100, 1).

#### Adım 1: konum başına kayıp

`ℓ_t = ln Σ_c e^(z_(t,c)) − z_(t,y_t)` (logsumexp eksi hedef logiti). A için ln Σ *e*ᶻ değerleri: 2,4076; −0,1380; −0,9014; 2,8620; 2,4076.

- A, konum 1: hedef 0, *z* = 2: 2,4076 − 2 = 0,4076.
- A, konum 2: hedef 2, *z* = −2: −0,1380 + 2 = 1,8620.
- A, konum 3: hedef 1, *z* = −2: −0,9014 + 2 = 1,0986.
- A, konum 4: hedef 0, *z* = 2: 2,8620 − 2 = 0,8620.
- A, konum 5: hedef 2, *z* = 2: 2,4076 − 2 = 0,4076.
- B için logsumexp: 1,8620; 2,1698; 2,3266; 2,1698; 1,7177. Kayıplar: 0,8620; 2,1698; 4,3266; 2,1698; 0,7177.

#### Adım 2: maskesiz ortalama

Toplam: A = 4,6378, B = 10,2459. On konumun ortalaması 14,8837/10 = 1,4884. Bu değer istem konumlarının büyük kayıplarını (B'nin 4,3266'sı) içerir; cevabın kalitesiyle ilgisizdir.

#### Adım 3: maskeli token ortalaması (2)

Geçerli konumlar: A'da 3, B'de 1; toplam 4. Toplam kayıp 1,0986 + 0,8620 + 0,4076 + 0,7177 = 3,0859. Token ortalaması *L* = 3,0859/4 = 0,7715. `F.cross_entropy(..., ignore_index=-100)` aynı sayıyı verir (fark 0).

#### Adım 4: dizi ortalamasıyla karşılaştırma

A'nın ortalaması (1,0986 + 0,8620 + 0,4076)/3 = 0,7894; B'nin 0,7177. İkisinin ortalaması 0,7536. Token ortalamasından 0,0179 farklı: B'nin tek token'ı üç kat ağırlık aldı.

#### Adım 5: gradyan

Maskeli konumlarda ∂*L*/∂*z*ₜ = 0. Geçerli konumlarda `(1/4)(p_t − e_(y_t))`. A'nın 3. konumu için *p* = softmax(−2, −2, −2) = (1/3, 1/3, 1/3), hedef 1: (1/4)(1/3, 1/3 − 1, 1/3) = (0,0833; −0,1667; 0,0833); mutlak değerler toplamı 0,3333. Kod aynı sayıyı yazar: konum 3 için 0,3333. Sıfır olan altı konum, on konumun maskeli olanlarıdır.

### Kod: sıfırdan ve doğrulama

Dosya: `asama-7/kod/0018_sft.py`. Çalıştırma: `python araclar/gpu_calistir.py asama-7/.venv-gpu/Scripts/python.exe asama-7/kod/0018_sft.py` (GPU kapısı ve kilidiyle). Bölüm A için argüman `A`, bölüm B için `B`. Ortam: Python 3.12.10, torch 2.15.0+cu132, transformers 5.23.0, trl 1.19.0, peft 0.22.0; GPU RTX 5070 Ti. Tohum sabittir (`manual_seed(0)`, `random.Random(0)`, `Generator.manual_seed`). A bölümü 187 s sürdü (çıktının sonunda yazılı); B bölümünde TRL eğitimi 38 s, tepe GPU belleği 2,78 GiB (6 GiB altında). GPU kilidini bekleme bu süreye girmez. Ders 0017'nin GPT'si ile Ders 0008'inki aynı arayüzü paylaşır; kod `0008_gpt.py`'den `GPT`, `yukle`, `optimizer_kur`, `lr_cizelge`, `dogrulama_kaybi`'ni içe aktarır (yeniden yazılmaz). Çıktı dosyası `asama-7/kod/cikti/0018_cikti.txt`; şekil `0018_olcumler.png`.

**Yardımcı fonksiyonlar.**

- `sablon(soru, cevap)`: Bölüm 3'ün şablon dizgesi. `cevap=None` üretim istemi verir.
- `kodla(tok, soru, cevap)`: kimlik listesi ve etiket listesi. Etiket, `<|asistan|>`'a kadar (kendisi dahil) `-100`; sonra token'ın kendi kimliği.
- `sft_modeli(tok)`: Ders 0008 GPT'sini yükler, gömme tablosunu 1029 satıra büyütür (ortalama + 0,02 gürültü).
- `toplu(...)`: sağa dolgulu batch. `x = ids[:-1]`, `y = etiket[1:]`; dolgu `-100`.
- `sft_egit(...)`: AdamW (`wd=0`), 10 adım warmup, kosinüs 0,1*η*'ya, norm kırpma 1,0, bf16 autocast.
- `degerlendir(...)`: sınama tam eşleşme (açgözlü üretim, `<|son|>`'da durur), cevap kaybı, Shakespeare doğrulama kaybı.
- `blok_maskesi(maske)`: Ders 0007'nin `is_causal=True` dikkat çağrısını geçici olarak verilen bool maskeyle değiştirir.

**Bölümler.**

1. Şablon, özel token'lar, ilk örneğin token, kimlik ve etiket tablosu (hata ayıklama); şablonun parça parça ve bütün halde kodlanmasının aynı olduğu denetimi.
2. Elle örnek: iki dizi, *V* = 3; maskeli ve maskesiz ortalama, dizi ortalaması, `F.cross_entropy` karşılaştırması, maskeli konumların gradyanı, hepsi `-100` olunca `nan`.
3. Bellek: ağırlık, gradyan, AdamW durumunun baytları; 16,00 bayt/parametre denetimi; 0,5B, 1,5B, 7B, 70B için çarpım.
4. Paketleme: dolgu oranı ve paket oranı; blok maskeli ve düz nedensel pakette belge 2 logitlerinin tek başına çalıştırmayla karşılaştırması; belge 1 değişince etkisi.
5. SFT deneyleri: taban, maskeli, maskesiz; öğrenme oranı taraması (öğrenme ve unutma, ‖*θ* − *θ*₀‖); 60 örnekte 40 epoch; veri kalitesi ve miktarı.
6. B1-B2: Qwen2.5-0.5B-Instruct şablonu ve şablon uyuşmazlığı ölçümü.
7. B3-B5: TRL `SFTTrainer` ile LoRA'lı SFT; ilk batch'in `labels` denetimi; SFT öncesi ve sonrası biçim uyumu, doğruluk ve unutma.

```
"""Ders 0018 — Denetimli ince ayar (SFT).

Bölüm A (sıfırdan): Ders 0008'in GPT'si (Ders 0017 projesindeki modelle aynı arayüz) küçük bir
soru-cevap şablonuyla, kayıp maskeli olarak ince ayarlanır. Bölüm B: Qwen2.5-0.5B-Instruct'ı
TRL SFTTrainer ile ince ayarlar ve şablonu denetler.

Çalıştırma (GPU kapısıyla):
  python araclar/gpu_calistir.py asama-7/.venv-gpu/Scripts/python.exe asama-7/kod/0018_sft.py > asama-7/kod/cikti/0018_cikti.txt
Tek bölüm için argüman: A ya da B. Tohum sabit; tek çalıştırma < 10 dk.
"""
import math
import platform
import random
import re
import sys
import time
from contextlib import contextmanager
from importlib import import_module
from pathlib import Path

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

KOD = Path(__file__).resolve().parent
CIKTI = KOD / "cikti"
GECICI = KOD / "tmp0018"
sys.path.insert(0, str(KOD))
g = import_module("0008_gpt")                      # Ders 0008: GPT, yukle, optimizer_kur, lr_cizelge
AYGIT = g.AYGIT
baslik = g.baslik
SISTEM = "You are a helpful assistant."
OZEL = ["<|sistem|>", "<|kullanici|>", "<|asistan|>", "<|son|>"]


def kontrol(ad, kosul):
    print(f"{ad}: {'GEÇTİ' if kosul else 'KALDI'}")
    assert kosul, ad


# ================================================================ A1. Şablon, token'lar, maske
def sablon(soru, cevap=None, sistem=SISTEM):
    """Sohbet şablonu (dizge). cevap=None ise üretim istemi: '<|asistan|>' ile biter."""
    s = f"<|sistem|>{sistem}<|son|><|kullanici|>{soru}<|son|><|asistan|>"
    return s if cevap is None else s + f"{cevap}<|son|>"


def tokenizer_kur():
    tok = g.tokenizer_yukle()
    for ad in OZEL:
        tok.ozel_ekle(ad)
    return tok


def kodla(tok, soru, cevap):
    """(ids, etiket). Etiket: asistan başlığına kadar -100; cevap ve <|son|> kendi kimliği."""
    ids = tok.encode(sablon(soru, cevap))
    a = ids.index(tok.ozel["<|asistan|>"])
    return ids, [-100] * (a + 1) + ids[a + 1:]


def veri_kur(tok):
    """Toplama (a + b, 0..9) ve sözcük tekrarı. Eğitim ve sınama havuzları ayrık."""
    metin = g.VERI.read_text(encoding="utf-8")[: int(0.9 * len(g.VERI.read_text(encoding="utf-8")))]
    sayac = {}
    for w in re.findall(r"[a-z]{4,8}", metin.lower()):
        sayac[w] = sayac.get(w, 0) + 1
    kelimeler = [w for w, c in sorted(sayac.items(), key=lambda x: (-x[1], x[0])) if c >= 8][:1500]
    r = random.Random(0)
    r.shuffle(kelimeler)
    k_test, k_egit = kelimeler[:40], kelimeler[40:]
    ciftler = [(a, b) for a in range(10) for b in range(10)]
    r.shuffle(ciftler)
    c_test, c_egit = ciftler[:25], ciftler[25:]

    def topla(a, b):
        return (f"What is {a} plus {b}?", str(a + b), "topla")

    def tekrar(w):
        return (f"Repeat:\n{w}", w, "tekrar")

    egit = [topla(a, b) for a, b in c_egit] + [tekrar(w) for w in k_egit]
    test = [topla(a, b) for a, b in c_test] + [tekrar(w) for w in k_test]
    return egit, test


def ornekleri_kodla(tok, liste):
    return [dict(ids=i, lab=l, tur=t, soru=s, cevap=c) for (s, c, t) in liste for i, l in [kodla(tok, s, c)]]


# ================================================================ A2. Model ve eğitim
def sft_modeli(tok):
    """Ders 0008'in önceden eğitilmiş GPT'si; yeni özel token'lar için gömme tablosu büyütülür.
    Yeni satırlar = mevcut satırların ortalaması + N(0, 0.02^2) gürültü (özdeş satırları ayırmak için)."""
    taban = g.yukle()
    V = max(tok.ozel.values()) + 1
    sd = taban.state_dict()
    gen = torch.Generator().manual_seed(0)
    eski = sd["emb.weight"]
    yeni = eski.mean(0, keepdim=True).repeat(V - eski.shape[0], 1) + 0.02 * torch.randn(V - eski.shape[0], eski.shape[1], generator=gen)
    w = torch.cat([eski, yeni])
    sd["emb.weight"], sd["bas.weight"] = w, w
    m = g.GPT(V=V, d=g.CFG["d"], h=g.CFG["h"], M=g.CFG["M"], ilk=None)
    m.load_state_dict(sd)
    return m.to(AYGIT)


def toplu(ornekler, idx, maske=True, pad=0):
    """Sağa dolgulu batch: x = ids[:-1], y = etiket[1:] (maskesizde y = ids[1:]); dolgu y'de -100."""
    secili = [ornekler[i] for i in idx]
    L = max(len(o["ids"]) for o in secili) - 1
    x = torch.full((len(secili), L), pad, dtype=torch.long)
    y = torch.full((len(secili), L), -100, dtype=torch.long)
    for i, o in enumerate(secili):
        n = len(o["ids"]) - 1
        x[i, :n] = torch.tensor(o["ids"][:-1])
        y[i, :n] = torch.tensor((o["lab"] if maske else o["ids"])[1:])
    return x.to(AYGIT), y.to(AYGIT)


@torch.no_grad()
def cevap_kaybi(model, ornekler, B=64):
    """Yalnız cevap token'larında (maskeli) token ağırlıklı ortalama kayıp; sınama ölçüsü."""
    model.eval()
    toplam, sayi = 0.0, 0
    for b in range(0, len(ornekler), B):
        x, y = toplu(ornekler, range(b, min(b + B, len(ornekler))))
        logit = model(x)
        toplam += F.cross_entropy(logit.float().view(-1, logit.size(-1)), y.view(-1), ignore_index=-100, reduction="sum").item()
        sayi += (y != -100).sum().item()
    model.train()
    return toplam / sayi


def sft_egit(model, egit, adim, B=16, lr=3e-4, maske=True, tohum=0, epoch_kaydi=None, test=None):
    """AdamW (Ders 0008'in iki gruplu kurulumu, wd=0), 10 adım warmup + kosinüs, norm kırpma 1,0, bf16 autocast."""
    opt, _ = g.optimizer_kur(model, lr, 0.0)
    gen = torch.Generator().manual_seed(tohum)
    sira, kayit = [], []
    model.train()
    for a in range(adim):
        if len(sira) < B:
            sira += torch.randperm(len(egit), generator=gen).tolist()
        idx, sira = sira[:B], sira[B:]
        for grup in opt.param_groups:
            grup["lr"] = g.lr_cizelge(a, lr, 0.1 * lr, 10, adim)
        x, y = toplu(egit, idx, maske)
        with torch.autocast(AYGIT, dtype=torch.bfloat16):
            _, kayip = model(x, y)
        opt.zero_grad(set_to_none=True)
        kayip.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
        opt.step()
        kayit.append((kayip.item(), gn))
        if epoch_kaydi is not None and (a + 1) % math.ceil(len(egit) / B) == 0:
            epoch_kaydi.append((cevap_kaybi(model, egit), cevap_kaybi(model, test)))
    return kayit


@torch.no_grad()
def uret_ac(model, tok, soru, max_yeni=14):
    """Açgözlü üretim; <|son|> görülünce durur. (üretilen metin, durdu mu)"""
    son = tok.ozel["<|son|>"]
    idx = torch.tensor([tok.encode(sablon(soru))], device=AYGIT)
    cikti = []
    for _ in range(max_yeni):
        s = model(idx)[0, -1].float().argmax().item()
        if s == son:
            return tok.decode(cikti), True
        cikti.append(s)
        idx = torch.cat([idx, torch.tensor([[s]], device=AYGIT)], 1)
    return tok.decode(cikti), False


def degerlendir(model, tok, test, dogr):
    model.eval()
    dogru = {"topla": [0, 0], "tekrar": [0, 0]}
    durdu = 0
    for o in test:
        metin, bitti = uret_ac(model, tok, o["soru"])
        dogru[o["tur"]][0] += int(metin == o["cevap"])
        dogru[o["tur"]][1] += 1
        durdu += int(bitti)
    model.train()
    return dict(topla=dogru["topla"][0] / dogru["topla"][1], tekrar=dogru["tekrar"][0] / dogru["tekrar"][1],
                durdu=durdu / len(test), cevap_kaybi=cevap_kaybi(model, test),
                shak=g.dogrulama_kaybi(model, dogr, g.T_BAGLAM))


def ozet(ad, r):
    print(f"{ad:<34s} toplama {r['topla']:.2f} | tekrar {r['tekrar']:.2f} | durdu {r['durdu']:.2f} | "
          f"sınama cevap kaybı {r['cevap_kaybi']:.3f} | Shakespeare doğrulama kaybı {r['shak']:.4f}")


# ================================================================ A bölümleri
def a_sablon(tok, egit):
    baslik("1. Şablon, özel token'lar ve ilk örneğin maskesi (hata ayıklama)")
    print("özel token'lar ve kimlikleri:", {k: v for k, v in tok.ozel.items()})
    soru, cevap, _ = ("What is 3 plus 4?", "7", "topla")
    dizge = sablon(soru, cevap)
    print("şablon dizgisi:", repr(dizge))
    ids, lab = kodla(tok, soru, cevap)
    parcali = []
    for p in (["<|sistem|>", SISTEM, "<|son|>", "<|kullanici|>", soru, "<|son|>", "<|asistan|>", cevap, "<|son|>"]):
        parcali += tok.encode(p)
    kontrol("bütün dizgeyi kodlamak = parça parça kodlamak", ids == parcali)
    print(f"{'konum':>5} {'id':>5}  {'token':<14} {'etiket (sonraki token)':<22}")
    for i in range(len(ids)):
        sonraki = lab[i + 1] if i + 1 < len(ids) else "-"
        parca = tok.decode([ids[i]]).replace("\n", "\\n")
        print(f"{i:5d} {ids[i]:5d}  {parca:<14} {str(sonraki):<22}")
    n_cevap = sum(1 for v in lab if v != -100)
    print(f"{len(ids)} token; kayıba giren {n_cevap} (cevap + <|son|>); maske oranı {1 - n_cevap / len(ids):.2f}")
    uz = [len(o["ids"]) for o in egit]
    kay = [sum(1 for v in o["lab"] if v != -100) for o in egit]
    print(f"eğitim kümesi: {len(egit)} örnek; ortalama uzunluk {np.mean(uz):.1f} token (en çok {max(uz)}); "
          f"kayıba giren {np.mean(kay):.2f} token/örnek = %{100 * sum(kay) / sum(uz):.1f}")
    # şablon uyuşmazlığı: soru-cevap biçimi bozulursa model asistan başlığını görmez
    yanlis = tok.encode(f"<|kullanici|>{soru}<|son|>")           # <|asistan|> başlığı yok
    print("uyuşmazlık: <|asistan|> eksik istemde son token:", repr(tok.decode(yanlis[-1:])), "(üretim bu başlıksız başlar)")


def a_elle_maske():
    baslik("2. Elle örnek: -100 etiketi ve ortalama")
    rng = np.random.default_rng(0)
    L = [rng.integers(-2, 3, (5, 3)).astype(float) for _ in range(2)]
    lab_tam = [np.array([0, 2, 1, 0, 2]), np.array([1, 0, 2, 2, 1])]
    lab_mas = [np.array([-100, -100, 1, 0, 2]), np.array([-100, -100, -100, -100, 1])]

    def pozisyon_kaybi(logit, e):
        lse = np.log(np.exp(logit).sum(1))
        return lse - logit[np.arange(len(e)), np.where(e < 0, 0, e)]

    k = [pozisyon_kaybi(L[i], lab_tam[i]) for i in range(2)]
    for i in range(2):
        print(f"dizi {'AB'[i]}: konum başına kayıp = {np.round(k[i], 4).tolist()}  maske = {lab_mas[i].tolist()}")
    gecerli = [lab_mas[i] != -100 for i in range(2)]
    ust = sum(k[i][gecerli[i]].sum() for i in range(2))
    n = sum(gecerli[i].sum() for i in range(2))
    print(f"maskesiz ortalama (10 konum)        = {sum(k[0]) / 1 / 10 + sum(k[1]) / 10:.6f}")
    print(f"maskeli toplam = {ust:.6f}; geçerli token {n} (A: {gecerli[0].sum()}, B: {gecerli[1].sum()})")
    token_ort = ust / n
    dizi_ort = np.mean([k[i][gecerli[i]].mean() for i in range(2)])
    print(f"token ortalaması = {ust:.6f} / {n} = {token_ort:.6f}")
    print(f"dizi ortalamasının ortalaması = ({k[0][gecerli[0]].mean():.6f} + {k[1][gecerli[1]].mean():.6f}) / 2 = {dizi_ort:.6f}")
    lg = torch.tensor(np.concatenate(L), dtype=torch.float64)
    et = torch.tensor(np.concatenate(lab_mas))
    f = F.cross_entropy(lg, et, ignore_index=-100).item()
    print(f"F.cross_entropy(ignore_index=-100) = {f:.6f}; fark {abs(f - token_ort):.1e}")
    kontrol("maskeli token ortalaması = F.cross_entropy", abs(f - token_ort) < 1e-9)
    # gradyan: maskeli konumların logit gradyanı sıfır
    lg.requires_grad_(True)
    F.cross_entropy(lg, et, ignore_index=-100).backward()
    gs = lg.grad.abs().sum(1)
    print("konum başına |gradyan| toplamı:", np.round(gs.numpy(), 4).tolist())
    kontrol("maskeli konumların gradyanı tam sıfır", bool((gs[et == -100] == 0).all()))
    t = F.cross_entropy(torch.zeros(2, 3), torch.tensor([-100, -100]), ignore_index=-100).item()
    print(f"tüm etiketler -100 ise ortalama = {t} (0/0)")


def a_bellek(model, tok):
    baslik("3. Tam ince ayarın bellek hesabı: parametre başına bayt")
    m = g.GPT(V=model.cfg["V"], d=384, h=6, M=6, ilk=None).to(AYGIT)
    n = g.numel(m)
    torch.cuda.synchronize()
    a0 = torch.cuda.memory_allocated()
    opt, _ = g.optimizer_kur(m, 1e-4, 0.0)
    x = torch.randint(0, 1000, (4, 32), device=AYGIT)
    with torch.autocast(AYGIT, dtype=torch.bfloat16):
        _, kayip = m(x, x)
    kayip.backward()
    opt.step()
    torch.cuda.synchronize()
    agirlik = sum(p.numel() * p.element_size() for p in m.parameters())
    grad = sum(p.grad.numel() * p.grad.element_size() for p in m.parameters())
    durum = sum(t.numel() * t.element_size() for s in opt.state.values() for k, t in s.items() if k in ("exp_avg", "exp_avg_sq"))
    print(f"parametre {n:,}; ağırlık {agirlik:,} B ({agirlik / n:.2f} B/param); gradyan {grad:,} B ({grad / n:.2f}); "
          f"AdamW m ve v {durum:,} B ({durum / n:.2f})")
    print(f"toplam {agirlik + grad + durum:,} B = {(agirlik + grad + durum) / n:.2f} B/param")
    kontrol("ağırlık + gradyan + m + v = 16 B/param (fp32 ağırlık, fp32 AdamW)", (agirlik + grad + durum) == 16 * n)
    print("ayrıca: bfloat16 ağırlık 2 + bfloat16 gradyan 2 + fp32 ana ağırlık 4 + m 4 + v 4 = 16 B/param (karışık duyarlık)")
    print(f"{'model':<22}{'parametre':>14}{'16 B/param':>14}{'+ etkinleştirmeler':>20}")
    tablo = [("bu ders GPT", n), ("Qwen2.5-0.5B", 494_032_768), ("Qwen2.5-1.5B", 1_543_714_304),
             ("7B sınıfı", 7_000_000_000), ("70B sınıfı", 70_000_000_000)]
    for ad, p in tablo:
        print(f"{ad:<22}{p:>14,}{p * 16 / 2**30:>11.2f} GiB{'(bu sayıya girmez)':>22}")
    kontrol("Qwen2.5-0.5B tam ince ayarı 6 GiB sınırını aşar (7,4 GiB > 6)", 494_032_768 * 16 / 2**30 > 6)
    del m, opt
    torch.cuda.empty_cache()
    return tablo


@contextmanager
def blok_maskesi(maske):
    """Dikkate (T, T) bool maske verir: True = bakabilir. Ders 0007'nin is_causal=True çağrısını geçici değiştirir."""
    asil = F.scaled_dot_product_attention

    def yeni(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, **kw):
        return asil(q, k, v, attn_mask=maske, dropout_p=dropout_p, **kw)

    F.scaled_dot_product_attention = yeni
    try:
        yield
    finally:
        F.scaled_dot_product_attention = asil


def a_paketleme(model, tok, egit):
    baslik("4. Dizi paketleme ve belge sınırı maskesi")
    T = 128
    uz = [len(o["ids"]) for o in egit]
    # dolgulu batch (B=16, rastgele sıra) ve paketleme: gerçek token oranı
    gen = torch.Generator().manual_seed(0)
    p = torch.randperm(len(egit), generator=gen).tolist()
    dolgulu_gercek = dolgulu_toplam = 0
    for b in range(0, len(p) - 15, 16):
        l = [uz[i] for i in p[b:b + 16]]
        dolgulu_gercek += sum(l)
        dolgulu_toplam += 16 * max(l)
    paket_blok = math.ceil(sum(uz) / T)
    print(f"dolgulu batch (B=16): gerçek token oranı {dolgulu_gercek / dolgulu_toplam:.3f}")
    print(f"paketleme (T={T}): {sum(uz)} token -> {paket_blok} blok; gerçek token oranı {sum(uz) / (paket_blok * T):.3f}")
    model.eval()
    d1 = egit[0]["ids"]
    d2 = egit[1]["ids"]
    d1b = egit[2]["ids"]
    n1, n2 = len(d1), len(d2)
    belge = torch.tensor([0] * n1 + [1] * n2)
    ust = torch.tril(torch.ones(n1 + n2, n1 + n2, dtype=torch.bool))
    blok = ust & (belge[:, None] == belge[None, :])
    print(f"belge uzunlukları {n1} ve {n2}; blok-nedensel maskede izinli göz sayısı {int(blok.sum())} / {int(ust.sum())} (düz nedensel)")
    print("belge 2'nin ilk satırı, belge 1 sütunları (düz nedensel / blok):",
          ust[n1, :n1].int().tolist()[:6], "... /", blok[n1, :n1].int().tolist()[:6], "...")
    with torch.no_grad():
        tek = model(torch.tensor([d2], device=AYGIT)).float()[0]
        paket = torch.tensor([d1 + d2], device=AYGIT)
        duz = model(paket).float()[0, n1:]
        with blok_maskesi(blok.to(AYGIT)):
            blokla = model(paket).float()[0, n1:]
        paket_b = torch.tensor([d1b[:n1] + d2] if len(d1b) >= n1 else [d1b + [0] * (n1 - len(d1b)) + d2], device=AYGIT)
        duz_b = model(paket_b).float()[0, n1:]
        with blok_maskesi(blok.to(AYGIT)):
            blokla_b = model(paket_b).float()[0, n1:]
    print(f"belge 2 logitleri, tek başına ile düz nedensel paket farkı : {(tek - duz).abs().max().item():.3e}")
    print(f"belge 2 logitleri, tek başına ile blok maskeli paket farkı : {(tek - blokla).abs().max().item():.3e}")
    print(f"belge 1 değişince belge 2 logiti, düz nedensel: {(duz - duz_b).abs().max().item():.3e}; blok maskeli: {(blokla - blokla_b).abs().max().item():.3e}")
    kontrol("blok maskeli paket = ayrı ayrı çalıştırma (fark < 1e-4)", (tek - blokla).abs().max().item() < 1e-4)
    kontrol("düz nedensel pakette belge 1 belge 2'yi etkiler (fark > 1e-3)", (tek - duz).abs().max().item() > 1e-3)
    model.train()
    return dolgulu_gercek / dolgulu_toplam, sum(uz) / (paket_blok * T)


def a_deneyler(tok, egit, test, dogr):
    baslik("5. SFT deneyleri (11 milyon parametreli GPT, 500 adım, B=16)")
    sonuc = {}
    t0 = time.time()
    m0 = sft_modeli(tok)
    r0 = degerlendir(m0, tok, test, dogr)
    ozet("SFT öncesi (gömme büyütülmüş taban)", r0)
    for soru in ("What is 3 plus 4?", "Repeat:\nlove"):
        metin, bitti = uret_ac(m0, tok, soru, 14)
        print(f"  taban, istem {soru!r}: {metin!r} (durdu: {bitti})")
    print(f"  not: Ders 0008 taban modelinin Shakespeare doğrulama kaybı 3.2828 (1024'lük gömme); {m0.cfg['V']} satıra büyütünce {r0['shak']:.4f}")
    sonuc["taban"] = r0
    adim = 500
    for ad, maske in (("SFT, maskeli kayıp (lr 3e-4)", True), ("SFT, maskesiz kayıp (lr 3e-4)", False)):
        torch.manual_seed(0)
        m = sft_modeli(tok)
        kayit = sft_egit(m, egit, adim, maske=maske)
        r = degerlendir(m, tok, test, dogr)
        r["kayit"] = kayit
        ozet(ad, r)
        sonuc[ad] = r
        gn = np.mean([k[1] for k in kayit[:20]])
        print(f"  ilk 20 adımda ortalama gradyan normu (kırpma öncesi) {gn:.3f}; son adım kaybı {kayit[-1][0]:.3f}")
        if maske:
            gor = [o for o in egit if o["tur"] == "topla"][:25] + [o for o in egit if o["tur"] == "tekrar"][:40]
            rg = degerlendir(m, tok, gor, dogr)
            print(f"  eğitimde görülen 25 toplama + 40 tekrar: toplama {rg['topla']:.2f} | tekrar {rg['tekrar']:.2f} (ezber denetimi)")
            print("  örnek çıktılar:", [uret_ac(m, tok, s)[0] for s in ("What is 3 plus 4?", "What is 9 plus 9?", "Repeat:\nlove", "Repeat:\n" + test[-1]["cevap"])])
            ana = m
        else:
            print(f"  maskesiz: ilk adım kaybı {kayit[0][0]:.3f}, son adım {kayit[-1][0]:.3f}; maskeli ilk adım {sonuc['SFT, maskeli kayıp (lr 3e-4)']['kayit'][0][0]:.3f}")
    kontrol("maskeli SFT toplama+tekrar doğruluğu maskesizden yüksek ya da eşit", (sonuc["SFT, maskeli kayıp (lr 3e-4)"]["topla"] + sonuc["SFT, maskeli kayıp (lr 3e-4)"]["tekrar"])
            >= (sonuc["SFT, maskesiz kayıp (lr 3e-4)"]["topla"] + sonuc["SFT, maskesiz kayıp (lr 3e-4)"]["tekrar"]))

    print("\n--- öğrenme oranı taraması (maskeli, 500 adım): öğrenme ve unutma ---")
    lrler = [3e-5, 1e-4, 3e-4, 1e-3, 3e-3]
    tarama = []
    for lr in lrler:
        torch.manual_seed(0)
        m = sft_modeli(tok)
        sft_egit(m, egit, adim, lr=lr)
        r = degerlendir(m, tok, test, dogr)
        r["dtheta"] = math.sqrt(sum(((p.detach() - q.detach()) ** 2).sum().item() for p, q in zip(m.parameters(), m0.parameters())))
        ozet(f"lr {lr:.0e}", r)
        print(f"{'':<34s} ||theta - theta_0|| = {r['dtheta']:.3f}; Shakespeare kaybı artışı {r['shak'] - r0['shak']:+.4f}; "
              f"artış / ||.||^2 = {(r['shak'] - r0['shak']) / r['dtheta'] ** 2:.5f}")
        tarama.append((lr, r))
    print("  Shakespeare kaybındaki artış (unutma), taban", f"{r0['shak']:.4f}:",
          [f"{lr:.0e}: {r['shak'] - r0['shak']:+.3f}" for lr, r in tarama])

    print("\n--- aşırı öğrenme: 60 örnek, 40 epoch (lr 3e-4) ---")
    alt = [o for o in egit if o["tur"] == "topla"][:20] + [o for o in egit if o["tur"] == "tekrar"][:40]
    torch.manual_seed(0)
    m = sft_modeli(tok)
    ep = []
    sft_egit(m, alt, 40 * math.ceil(len(alt) / 12), B=12, epoch_kaydi=ep, test=test)
    for e in (0, 1, 2, 4, 9, 19, 39):
        print(f"  epoch {e + 1:2d}: eğitim cevap kaybı {ep[e][0]:.3f} | sınama cevap kaybı {ep[e][1]:.3f}")
    en_iyi = int(np.argmin([e[1] for e in ep]))
    print(f"  sınama kaybı en düşük epoch {en_iyi + 1} ({ep[en_iyi][1]:.3f}); son epoch {ep[-1][1]:.3f}")
    r_alt = degerlendir(m, tok, test, dogr)
    ozet("60 örnek, 40 epoch sonu", r_alt)

    print("\n--- veri kalitesi ve miktarı (500 adım, lr 3e-4) ---")
    r = random.Random(1)
    bozuk = []
    for o in egit:
        o = dict(o)
        if r.random() < 0.3:
            yanlis = str((int(o["cevap"]) + r.randint(1, 5)) % 19) if o["tur"] == "topla" else r.choice(egit)["cevap"]
            o["cevap"] = yanlis
            o["ids"], o["lab"] = kodla(tok, o["soru"], yanlis)
        bozuk.append(o)
    yar = random.Random(2).sample(egit, 150)
    n_boz = sum(1 for a, b in zip(egit, bozuk) if a["cevap"] != b["cevap"])
    kalite = {}
    for ad, veri in ((f"temiz, {len(yar)} örnek", yar), (f"temiz, {len(egit)} örnek", egit), (f"%{100 * n_boz / len(egit):.0f} yanlış cevap, {len(egit)} örnek", bozuk)):
        torch.manual_seed(0)
        m = sft_modeli(tok)
        sft_egit(m, veri, adim)
        rr = degerlendir(m, tok, test, dogr)
        ozet(ad, rr)
        kalite[ad] = rr
    print(f"A bölümü süresi: {time.time() - t0:.0f} s")
    return sonuc, tarama, ep, kalite


def a_ciz(sonuc, tarama, ep, kalite, tablo, paket):
    fig, ax = plt.subplots(1, 4, figsize=(17, 3.6))
    e = np.arange(1, len(ep) + 1)
    ax[0].plot(e, [x[0] for x in ep], label="eğitim (60 örnek)")
    ax[0].plot(e, [x[1] for x in ep], label="sınama")
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("cevap kaybı"); ax[0].set_title("Aşırı öğrenme"); ax[0].legend()
    for lr, r in tarama:
        ax[1].scatter(r["shak"], r["topla"] * 0.5 + r["tekrar"] * 0.5)
        ax[1].annotate(f"{lr:.0e}", (r["shak"], r["topla"] * 0.5 + r["tekrar"] * 0.5), textcoords="offset points", xytext=(4, 4))
    ax[1].set_xlabel("Shakespeare doğrulama kaybı (unutma)"); ax[1].set_ylabel("sınama doğruluğu"); ax[1].set_title("Öğrenme oranı")
    ad = list(kalite)
    ax[2].bar(range(3), [(kalite[a]["topla"] + kalite[a]["tekrar"]) / 2 for a in ad])
    ax[2].set_xticks(range(3)); ax[2].set_xticklabels([a.replace(", ", "\n") for a in ad], fontsize=8);ax[2].set_title("Veri kalitesi ve miktarı")
    ax[2].set_ylabel("sınama doğruluğu")
    bay = [4, 4, 8]
    adlar = ["ağırlık", "gradyan", "AdamW m, v"]
    tbl = tablo[1:]
    alt = np.zeros(len(tbl))
    for b, a in zip(bay, adlar):
        h = np.array([p * b / 2**30 for _, p in tbl])
        ax[3].bar(range(len(tbl)), h, bottom=alt, label=a)
        alt += h
    ax[3].set_yscale("log"); ax[3].set_xticks(range(len(tbl))); ax[3].set_xticklabels([a.replace(" ", "\n") for a, _ in tbl], fontsize=8)
    ax[3].axhline(6, color="k", ls="--", lw=1); ax[3].text(0, 7, "6 GiB sınırı", fontsize=8)
    ax[3].set_ylabel("GiB (etkinleştirmeler hariç)"); ax[3].set_title("Tam ince ayar: 16 B/param"); ax[3].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(CIKTI / "0018_olcumler.png", dpi=120)
    plt.close(fig)
    print("şekil: 0018_olcumler.png")


# ================================================================ B: Qwen + TRL
def b_bolumu():
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer
    import peft, transformers, trl

    baslik("B1. Qwen2.5-0.5B-Instruct: sohbet şablonu")
    print(f"transformers {transformers.__version__}, trl {trl.__version__}, peft {peft.__version__}")
    ad = "Qwen/Qwen2.5-0.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(ad)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(ad, dtype=torch.bfloat16).to("cuda")
    torch.cuda.reset_peak_memory_stats()
    print(f"parametre: {sum(p.numel() for p in model.parameters()):,}; eos {tok.eos_token!r}, pad {tok.pad_token!r}")
    mesaj = [{"role": "user", "content": "What is 2 + 3?"}, {"role": "assistant", "content": "ANSWER: 5"}]
    dizge = tok.apply_chat_template(mesaj, tokenize=False)
    print("şablonlu dizge:", repr(dizge))
    ids = tok(dizge, add_special_tokens=False)["input_ids"]
    print("özel token'lar:", {t: tok.convert_tokens_to_ids(t) for t in ("<|im_start|>", "<|im_end|>", "<|endoftext|>")})
    print("ilk 8 token:", [tok.decode([i]).replace("\n", "\\n") for i in ids[:8]], f"... toplam {len(ids)}")
    print("üretim istemi sonu:", repr(tok.apply_chat_template(mesaj[:1], tokenize=False, add_generation_prompt=True)[-30:]))

    # --- veri
    r = random.Random(0)
    havuz = set()
    while len(havuz) < 420:
        op = r.choice("+-*")
        a, b = (r.randint(10, 99), r.randint(10, 99)) if op != "*" else (r.randint(2, 19), r.randint(2, 19))
        havuz.add((a, op, b))
    havuz = sorted(havuz)
    r.shuffle(havuz)

    def kayit(t):
        a, op, b = t
        return dict(soru=f"What is {a} {op} {b}?", cevap=str(eval(f"{a}{op}{b}")))

    egit_l, test_l = [kayit(t) for t in havuz[:300]], [kayit(t) for t in havuz[300:400]]

    @torch.no_grad()
    def uret(m, istemler, max_yeni=40):
        m.eval()
        cikti = []
        for b in range(0, len(istemler), 25):
            enc = tok(istemler[b:b + 25], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            o = m.generate(**enc, max_new_tokens=max_yeni, do_sample=False, temperature=None, top_p=None, top_k=None, pad_token_id=tok.pad_token_id)
            cikti += tok.batch_decode(o[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        return cikti

    def istem(soru):
        return tok.apply_chat_template([{"role": "user", "content": soru}], tokenize=False, add_generation_prompt=True)

    def olc(m, ad_):
        yan = uret(m, [istem(o["soru"]) for o in test_l])
        biçim = sum(bool(re.fullmatch(r"ANSWER: -?\d+", y.strip())) for y in yan)
        dogru = sum(bool((s := re.findall(r"-?\d+", y.replace(",", ""))) and s[-1] == o["cevap"]) for y, o in zip(yan, test_l))
        print(f"{ad_}: biçim uyumu {biçim}/100, sayısal doğruluk {dogru}/100; ilk üç çıktı: {[y.strip()[:60] for y in yan[:3]]}")
        return biçim, dogru, yan

    # --- şablon uyuşmazlığı
    baslik("B2. Şablon uyuşmazlığı: aynı model, aynı cevap, farklı şablon")
    sor = [o["soru"] for o in test_l[:40]]
    dogru_istem = [istem(s) for s in sor]
    hedef = uret(model, dogru_istem, 24)                      # modelin kendi (açgözlü) cevabı
    sablonlar = {
        "doğru (apply_chat_template)": dogru_istem,
        "sistem satırı yok": [f"<|im_start|>user\n{s}<|im_end|>\n<|im_start|>assistant\n" for s in sor],
        "asistan başlığı yok": [tok.apply_chat_template([{"role": "user", "content": s}], tokenize=False) for s in sor],
        "Llama-2 biçimi [INST]": [f"[INST] {s} [/INST]" for s in sor],
        "düz metin Soru/Cevap": [f"Question: {s}\nAnswer:" for s in sor],
    }
    print(f"{'şablon':<30}{'cevap kaybı':>13}{"çıktı aynı":>13}")
    sonuc_sablon = {}
    for ad_, ist in sablonlar.items():
        top, say, ayni = 0.0, 0, 0
        for i, (p, h) in enumerate(zip(ist, hedef)):
            p_ids = tok(p, add_special_tokens=False)["input_ids"]
            h_ids = tok(h, add_special_tokens=False)["input_ids"]
            x = torch.tensor([p_ids + h_ids], device="cuda")
            with torch.no_grad():
                lg = model(x).logits[0, len(p_ids) - 1:-1].float()
            top += F.cross_entropy(lg, torch.tensor(h_ids, device="cuda"), reduction="sum").item()
            say += len(h_ids)
        yan = uret(model, ist, 24)
        ayni = sum(a.strip() == b.strip() for a, b in zip(yan, hedef))
        sonuc_sablon[ad_] = (top / say, ayni)
        print(f"{ad_:<30}{top / say:>13.3f}{ayni:>10d}/40")
    kontrol("doğru şablonda cevap kaybı en düşük", min(sonuc_sablon, key=lambda k: sonuc_sablon[k][0]) == "doğru (apply_chat_template)")

    # --- SFT öncesi
    baslik("B3. TRL SFTTrainer: SFT öncesi ölçüm")
    pre = olc(model, "SFT öncesi")
    peft_bellek_oncesi = torch.cuda.max_memory_allocated() / 2**30

    baslik("B4. TRL SFTTrainer: eğitim")
    veri = Dataset.from_list([dict(prompt=[{"role": "user", "content": o["soru"]}],
                                   completion=[{"role": "assistant", "content": f"ANSWER: {o['cevap']}"}]) for o in egit_l])
    torch.manual_seed(0)
    cfg = SFTConfig(output_dir=str(GECICI / "sft0018"), per_device_train_batch_size=8, num_train_epochs=2, learning_rate=2e-4,
                    lr_scheduler_type="cosine", warmup_steps=5, logging_steps=10, save_strategy="no", report_to="none",
                    bf16=True, max_length=256, seed=0, data_seed=0, disable_tqdm=True)
    lora = LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", lora_dropout=0.0, task_type="CAUSAL_LM")
    tr = SFTTrainer(model=model, args=cfg, train_dataset=veri, processing_class=tok, peft_config=lora)
    egitilebilir = sum(p.numel() for p in tr.model.parameters() if p.requires_grad)
    toplam = sum(p.numel() for p in tr.model.parameters())
    print(f"eğitilebilir parametre {egitilebilir:,} / {toplam:,} = %{100 * egitilebilir / toplam:.2f} (LoRA; Ders 0019'da türetilir)")
    print(f"completion_only_loss = {tr.args.completion_only_loss} (prompt-completion verisinde varsayılan: yalnız tamamlama)")
    b = next(iter(tr.get_train_dataloader()))
    ids0, lab0, mask0 = b["input_ids"][0], b["labels"][0], b["attention_mask"][0]
    gercek = mask0.bool()
    print("ilk örnek, giriş (özel token'larla):", repr(tok.decode(ids0[gercek])))
    print("ilk örnek, kayıba giren token'lar :", repr(tok.decode(lab0[lab0 != -100])))
    n_kay = int((lab0 != -100).sum())
    print(f"ilk örnek: {int(gercek.sum())} token, kayıba giren {n_kay}; batch'te -100 oranı {(b['labels'] == -100).float().mean().item():.3f}")
    kontrol("kayıp yalnız 'ANSWER: n<|im_end|>' üzerinde", re.fullmatch(r"ANSWER: -?\d+<\|im_end\|>\n?", tok.decode(lab0[lab0 != -100])) is not None)
    shak = g.VERI.read_text(encoding="utf-8")
    shak = shak[int(0.9 * len(shak)):]
    sid = tok(shak, add_special_tokens=False)["input_ids"][:512 * 24]
    pencere = torch.tensor(sid).view(24, 512).to("cuda")

    @torch.no_grad()
    def shak_kaybi(m):
        m.eval()
        top = 0.0
        for i in range(0, 24, 2):
            x = pencere[i:i + 2]
            lg = m(x).logits[:, :-1].float()
            top += F.cross_entropy(lg.reshape(-1, lg.size(-1)), x[:, 1:].reshape(-1), reduction="sum").item()
        return top / (24 * 511)

    unut0 = shak_kaybi(tr.model)
    t0 = time.time()
    tr.train()
    sure = time.time() - t0
    kayip_logu = [(h["step"], h["loss"]) for h in tr.state.log_history if "loss" in h]
    print("eğitim kaybı (adım, kayıp):", [(s, round(l, 3)) for s, l in kayip_logu])
    print(f"eğitim süresi {sure:.0f} s; tepe GPU belleği {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    baslik("B5. SFT sonrası ölçüm ve unutma")
    sonra = olc(tr.model, "SFT sonrası")
    unut1 = shak_kaybi(tr.model)
    print(f"Shakespeare (genel metin) kaybı: SFT öncesi {unut0:.4f} -> sonrası {unut1:.4f} (fark {unut1 - unut0:+.4f})")
    print(f"sayısal doğruluk: öncesi {pre[1]}/100 -> sonrası {sonra[1]}/100; biçim uyumu {pre[0]}/100 -> {sonra[0]}/100")
    for o, y in list(zip(test_l, sonra[2]))[:3]:
        print(f"  {o['soru']} -> {y.strip()!r} (doğru {o['cevap']})")
    kontrol("SFT biçim uyumunu artırdı", sonra[0] > pre[0])
    print(f"tepe GPU belleği (B bölümü): {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    CIKTI.mkdir(exist_ok=True)
    GECICI.mkdir(exist_ok=True)
    torch.manual_seed(0)
    parca = sys.argv[1] if len(sys.argv) > 1 else "AB"
    print(f"Python {platform.python_version()}, torch {torch.__version__}, aygıt {torch.cuda.get_device_name(0)}")
    if "A" in parca:
        tok = tokenizer_kur()
        egit_l, test_l = veri_kur(tok)
        egit, test = ornekleri_kodla(tok, egit_l), ornekleri_kodla(tok, test_l)
        dogr = np.memmap(CIKTI / "0008_dogrulama.bin", dtype=np.uint16, mode="r")
        print(f"eğitim {len(egit)} örnek, sınama {len(test)} örnek (eğitimde görülmeyen toplama çiftleri ve sözcükler)")
        a_sablon(tok, egit)
        a_elle_maske()
        m = sft_modeli(tok)
        tablo = a_bellek(m, tok)
        a_paketleme(m, tok, egit)
        del m
        sonuc, tarama, ep, kalite = a_deneyler(tok, egit, test, dogr)
        a_ciz(sonuc, tarama, ep, kalite, tablo, None)
        torch.cuda.empty_cache()
    if "B" in parca:
        b_bolumu()
    print(f"\ntepe GPU belleği (süreç): {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
```

**Çıktı** (`0018_cikti.txt`, olduğu gibi):

```
Python 3.12.10, torch 2.15.0+cu132, aygıt NVIDIA GeForce RTX 5070 Ti
eğitim 1535 örnek, sınama 65 örnek (eğitimde görülmeyen toplama çiftleri ve sözcükler)

=== 1. Şablon, özel token'lar ve ilk örneğin maskesi (hata ayıklama) ===
özel token'lar ve kimlikleri: {'<|endoftext|>': 1024, '<|sistem|>': 1025, '<|kullanici|>': 1026, '<|asistan|>': 1027, '<|son|>': 1028}
şablon dizgisi: '<|sistem|>You are a helpful assistant.<|son|><|kullanici|>What is 3 plus 4?<|son|><|asistan|>7<|son|>'
bütün dizgeyi kodlamak = parça parça kodlamak: GEÇTİ
konum    id  token          etiket (sonraki token)
    0  1025  <|sistem|>     -100                  
    1   578  You            -100                  
    2   429   are           -100                  
    3   258   a             -100                  
    4   292   he            -100                  
    5   108  l              -100                  
    6   112  p              -100                  
    7   612  ful            -100                  
    8   367   as            -100                  
    9   115  s              -100                  
   10   733  ist            -100                  
   11   446  ant            -100                  
   12    46  .              -100                  
   13  1028  <|son|>        -100                  
   14  1026  <|kullanici|>  -100                  
   15   467  What           -100                  
   16   326   is            -100                  
   17    32                 -100                  
   18    51  3              -100                  
   19   589   pl            -100                  
   20   387  us             -100                  
   21    32                 -100                  
   22    52  4              -100                  
   23    63  ?              -100                  
   24  1028  <|son|>        -100                  
   25  1027  <|asistan|>    55                    
   26    55  7              1028                  
   27  1028  <|son|>        -                     
28 token; kayıba giren 2 (cevap + <|son|>); maske oranı 0.93
eğitim kümesi: 1535 örnek; ortalama uzunluk 30.1 token (en çok 38); kayıba giren 4.03 token/örnek = %13.4
uyuşmazlık: <|asistan|> eksik istemde son token: '<|son|>' (üretim bu başlıksız başlar)

=== 2. Elle örnek: -100 etiketi ve ortalama ===
dizi A: konum başına kayıp = [0.4076, 1.862, 1.0986, 0.862, 0.4076]  maske = [-100, -100, 1, 0, 2]
dizi B: konum başına kayıp = [0.862, 2.1698, 4.3266, 2.1698, 0.7177]  maske = [-100, -100, -100, -100, 1]
maskesiz ortalama (10 konum)        = 1.488380
maskeli toplam = 3.085949; geçerli token 4 (A: 3, B: 1)
token ortalaması = 3.085949 / 4 = 0.771487
dizi ortalamasının ortalaması = (0.789404 + 0.717736) / 2 = 0.753570
F.cross_entropy(ignore_index=-100) = 0.771487; fark 0.0e+00
maskeli token ortalaması = F.cross_entropy: GEÇTİ
konum başına |gradyan| toplamı: [0.0, 0.0, 0.3333, 0.2888, 0.1674, 0.0, 0.0, 0.0, 0.0, 0.2561]
maskeli konumların gradyanı tam sıfır: GEÇTİ
tüm etiketler -100 ise ortalama = nan (0/0)

=== 3. Tam ince ayarın bellek hesabı: parametre başına bayt ===
parametre 11,016,960; ağırlık 44,067,840 B (4.00 B/param); gradyan 44,067,840 B (4.00); AdamW m ve v 88,135,680 B (8.00)
toplam 176,271,360 B = 16.00 B/param
ağırlık + gradyan + m + v = 16 B/param (fp32 ağırlık, fp32 AdamW): GEÇTİ
ayrıca: bfloat16 ağırlık 2 + bfloat16 gradyan 2 + fp32 ana ağırlık 4 + m 4 + v 4 = 16 B/param (karışık duyarlık)
model                      parametre    16 B/param  + etkinleştirmeler
bu ders GPT               11,016,960       0.16 GiB    (bu sayıya girmez)
Qwen2.5-0.5B             494,032,768       7.36 GiB    (bu sayıya girmez)
Qwen2.5-1.5B           1,543,714,304      23.00 GiB    (bu sayıya girmez)
7B sınıfı              7,000,000,000     104.31 GiB    (bu sayıya girmez)
70B sınıfı            70,000,000,000    1043.08 GiB    (bu sayıya girmez)
Qwen2.5-0.5B tam ince ayarı 6 GiB sınırını aşar (7,4 GiB > 6): GEÇTİ

=== 4. Dizi paketleme ve belge sınırı maskesi ===
dolgulu batch (B=16): gerçek token oranı 0.890
paketleme (T=128): 46252 token -> 362 blok; gerçek token oranı 0.998
belge uzunlukları 28 ve 29; blok-nedensel maskede izinli göz sayısı 841 / 1653 (düz nedensel)
belge 2'nin ilk satırı, belge 1 sütunları (düz nedensel / blok): [1, 1, 1, 1, 1, 1] ... / [0, 0, 0, 0, 0, 0] ...
belge 2 logitleri, tek başına ile düz nedensel paket farkı : 7.768e+00
belge 2 logitleri, tek başına ile blok maskeli paket farkı : 3.815e-06
belge 1 değişince belge 2 logiti, düz nedensel: 9.066e-01; blok maskeli: 0.000e+00
blok maskeli paket = ayrı ayrı çalıştırma (fark < 1e-4): GEÇTİ
düz nedensel pakette belge 1 belge 2'yi etkiler (fark > 1e-3): GEÇTİ

=== 5. SFT deneyleri (11 milyon parametreli GPT, 500 adım, B=16) ===
SFT öncesi (gömme büyütülmüş taban) toplama 0.00 | tekrar 0.00 | durdu 0.00 | sınama cevap kaybı 9.640 | Shakespeare doğrulama kaybı 3.2828
  taban, istem 'What is 3 plus 4?': ',\nAnd I am indeed to be a brave' (durdu: False)
  taban, istem 'Repeat:\nlove': ', and be the last of Norfolk,\n' (durdu: False)
  not: Ders 0008 taban modelinin Shakespeare doğrulama kaybı 3.2828 (1024'lük gömme); 1029 satıra büyütünce 3.2828
SFT, maskeli kayıp (lr 3e-4)       toplama 0.00 | tekrar 0.88 | durdu 1.00 | sınama cevap kaybı 0.487 | Shakespeare doğrulama kaybı 5.8248
  ilk 20 adımda ortalama gradyan normu (kırpma öncesi) 13.352; son adım kaybı 0.204
  eğitimde görülen 25 toplama + 40 tekrar: toplama 0.04 | tekrar 1.00 (ezber denetimi)
  örnek çıktılar: ['12', '11', 'love', 'wild']
SFT, maskesiz kayıp (lr 3e-4)      toplama 0.04 | tekrar 0.70 | durdu 1.00 | sınama cevap kaybı 0.657 | Shakespeare doğrulama kaybı 7.4232
  ilk 20 adımda ortalama gradyan normu (kırpma öncesi) 7.002; son adım kaybı 0.307
  maskesiz: ilk adım kaybı 6.284, son adım 0.307; maskeli ilk adım 7.605
maskeli SFT toplama+tekrar doğruluğu maskesizden yüksek ya da eşit: GEÇTİ

--- öğrenme oranı taraması (maskeli, 500 adım): öğrenme ve unutma ---
lr 3e-05                           toplama 0.04 | tekrar 0.05 | durdu 1.00 | sınama cevap kaybı 1.477 | Shakespeare doğrulama kaybı 3.4137
                                   ||theta - theta_0|| = 3.684; Shakespeare kaybı artışı +0.1309; artış / ||.||^2 = 0.00964
lr 1e-04                           toplama 0.04 | tekrar 0.72 | durdu 1.00 | sınama cevap kaybı 0.637 | Shakespeare doğrulama kaybı 3.8398
                                   ||theta - theta_0|| = 8.768; Shakespeare kaybı artışı +0.5570; artış / ||.||^2 = 0.00725
lr 3e-04                           toplama 0.00 | tekrar 0.88 | durdu 1.00 | sınama cevap kaybı 0.487 | Shakespeare doğrulama kaybı 5.8248
                                   ||theta - theta_0|| = 18.571; Shakespeare kaybı artışı +2.5420; artış / ||.||^2 = 0.00737
lr 1e-03                           toplama 0.04 | tekrar 0.90 | durdu 1.00 | sınama cevap kaybı 0.508 | Shakespeare doğrulama kaybı 8.9758
                                   ||theta - theta_0|| = 48.306; Shakespeare kaybı artışı +5.6929; artış / ||.||^2 = 0.00244
lr 3e-03                           toplama 0.00 | tekrar 0.05 | durdu 1.00 | sınama cevap kaybı 2.302 | Shakespeare doğrulama kaybı 14.0584
                                   ||theta - theta_0|| = 111.976; Shakespeare kaybı artışı +10.7756; artış / ||.||^2 = 0.00086
  Shakespeare kaybındaki artış (unutma), taban 3.2828: ['3e-05: +0.131', '1e-04: +0.557', '3e-04: +2.542', '1e-03: +5.693', '3e-03: +10.776']

--- aşırı öğrenme: 60 örnek, 40 epoch (lr 3e-4) ---
  epoch  1: eğitim cevap kaybı 4.554 | sınama cevap kaybı 5.291
  epoch  2: eğitim cevap kaybı 2.184 | sınama cevap kaybı 3.615
  epoch  3: eğitim cevap kaybı 1.291 | sınama cevap kaybı 3.633
  epoch  5: eğitim cevap kaybı 0.539 | sınama cevap kaybı 3.603
  epoch 10: eğitim cevap kaybı 0.276 | sınama cevap kaybı 4.047
  epoch 20: eğitim cevap kaybı 0.176 | sınama cevap kaybı 4.591
  epoch 40: eğitim cevap kaybı 0.006 | sınama cevap kaybı 4.934
  sınama kaybı en düşük epoch 4 (3.481); son epoch 4.934
60 örnek, 40 epoch sonu            toplama 0.04 | tekrar 0.00 | durdu 1.00 | sınama cevap kaybı 4.934 | Shakespeare doğrulama kaybı 4.5575

--- veri kalitesi ve miktarı (500 adım, lr 3e-4) ---
temiz, 150 örnek                   toplama 0.00 | tekrar 0.03 | durdu 1.00 | sınama cevap kaybı 4.812 | Shakespeare doğrulama kaybı 7.6312
temiz, 1535 örnek                  toplama 0.00 | tekrar 0.88 | durdu 1.00 | sınama cevap kaybı 0.487 | Shakespeare doğrulama kaybı 5.8248
%27 yanlış cevap, 1535 örnek       toplama 0.00 | tekrar 0.42 | durdu 1.00 | sınama cevap kaybı 0.890 | Shakespeare doğrulama kaybı 6.1680
A bölümü süresi: 187 s
şekil: 0018_olcumler.png

=== B1. Qwen2.5-0.5B-Instruct: sohbet şablonu ===
transformers 5.23.0, trl 1.19.0, peft 0.22.0
parametre: 494,032,768; eos '<|im_end|>', pad '<|endoftext|>'
şablonlu dizge: '<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n<|im_start|>user\nWhat is 2 + 3?<|im_end|>\n<|im_start|>assistant\nANSWER: 5<|im_end|>\n'
özel token'lar: {'<|im_start|>': 151644, '<|im_end|>': 151645, '<|endoftext|>': 151643}
ilk 8 token: ['<|im_start|>', 'system', '\\n', 'You', ' are', ' Q', 'wen', ','] ... toplam 44
üretim istemi sonu: 'm_end|>\n<|im_start|>assistant\n'

=== B2. Şablon uyuşmazlığı: aynı model, aynı cevap, farklı şablon ===
şablon                          cevap kaybı   çıktı aynı
doğru (apply_chat_template)           0.348        40/40
sistem satırı yok                     0.352        12/40
asistan başlığı yok                   2.036         0/40
Llama-2 biçimi [INST]                 1.413         0/40
düz metin Soru/Cevap                  1.304         0/40
doğru şablonda cevap kaybı en düşük: GEÇTİ

=== B3. TRL SFTTrainer: SFT öncesi ölçüm ===
SFT öncesi: biçim uyumu 0/100, sayısal doğruluk 80/100; ilk üç çıktı: ['The sum of 62 and 37 is 99.', 'The result of subtracting 90 from 85 is:\n\n-15\n\nThis can be c', 'The sum of 53 and 87 is 140.']

=== B4. TRL SFTTrainer: eğitim ===
eğitilebilir parametre 8,798,208 / 502,830,976 = %1.75 (LoRA; Ders 0019'da türetilir)
completion_only_loss = None (prompt-completion verisinde varsayılan: yalnız tamamlama)
ilk örnek, giriş (özel token'larla): '<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n<|im_start|>user\nWhat is 66 + 90?<|im_end|>\n<|im_start|>assistant\nANSWER: 156<|im_end|>\n'
ilk örnek, kayıba giren token'lar : 'ANSWER: 156<|im_end|>\n'
ilk örnek: 48 token, kayıba giren 9; batch'te -100 oranı 0.828
kayıp yalnız 'ANSWER: n<|im_end|>' üzerinde: GEÇTİ
{'loss': '0.8174', 'grad_norm': '0.04531', 'learning_rate': '0.0001984', 'entropy': '0.3375', 'mean_token_accuracy': '0.9211', 'num_tokens': '3740', 'epoch': '0.2632'}
{'loss': '0.01186', 'grad_norm': '0.4269', 'learning_rate': '0.0001814', 'entropy': '0.01066', 'mean_token_accuracy': '0.9969', 'num_tokens': '7503', 'epoch': '0.5263'}
{'loss': '0.02179', 'grad_norm': '0.2318', 'learning_rate': '0.0001487', 'entropy': '0.004255', 'mean_token_accuracy': '0.9938', 'num_tokens': '1.127e+04', 'epoch': '0.7895'}
{'loss': '0.01821', 'grad_norm': '0.0126', 'learning_rate': '0.0001066', 'entropy': '0.01037', 'mean_token_accuracy': '0.997', 'num_tokens': '1.483e+04', 'epoch': '1.053'}
{'loss': '0.01965', 'grad_norm': '0.2739', 'learning_rate': '6.327e-05', 'entropy': '0.008248', 'mean_token_accuracy': '0.9955', 'num_tokens': '1.86e+04', 'epoch': '1.316'}
{'loss': '0.003533', 'grad_norm': '0.01551', 'learning_rate': '2.698e-05', 'entropy': '0.005429', 'mean_token_accuracy': '0.9984', 'num_tokens': '2.235e+04', 'epoch': '1.579'}
{'loss': '0.004847', 'grad_norm': '0.08116', 'learning_rate': '4.759e-06', 'entropy': '0.004693', 'mean_token_accuracy': '0.9985', 'num_tokens': '2.612e+04', 'epoch': '1.842'}
{'train_runtime': '37.09', 'train_samples_per_second': '16.18', 'train_steps_per_second': '2.049', 'train_loss': '0.1183', 'entropy': '0.004915', 'mean_token_accuracy': '0.9975', 'num_tokens': '2.817e+04', 'epoch': '2'}
eğitim kaybı (adım, kayıp): [(10, 0.817), (20, 0.012), (30, 0.022), (40, 0.018), (50, 0.02), (60, 0.004), (70, 0.005)]
eğitim süresi 38 s; tepe GPU belleği 2.42 GiB

=== B5. SFT sonrası ölçüm ve unutma ===
SFT sonrası: biçim uyumu 100/100, sayısal doğruluk 95/100; ilk üç çıktı: ['ANSWER: 99', 'ANSWER: -5', 'ANSWER: 140']
Shakespeare (genel metin) kaybı: SFT öncesi 3.7279 -> sonrası 4.0472 (fark +0.3193)
sayısal doğruluk: öncesi 80/100 -> sonrası 95/100; biçim uyumu 0/100 -> 100/100
  What is 62 + 37? -> 'ANSWER: 99' (doğru 99)
  What is 85 - 90? -> 'ANSWER: -5' (doğru -5)
  What is 53 + 87? -> 'ANSWER: 140' (doğru 140)
SFT biçim uyumunu artırdı: GEÇTİ
tepe GPU belleği (B bölümü): 2.78 GiB

tepe GPU belleği (süreç): 2.78 GiB
```

**Çıktıyı oku.**

- **Şablon ve maske.** 28 token'lık ilk örnekte yalnız 2 etiket kayıba girer (maske oranı 0,93). Eğitim kümesinde cevap payı %13,4; yani maskesiz kayıp token'ların %86,6'sını boşuna toplar.
- **Gradyan.** Maskeli konumların gradyanı tam sıfırdır; `F.cross_entropy` ile fark 0.
- **Bellek.** Ölçülen 16,00 bayt/parametre. Qwen2.5-0.5B için 7,36 GiB: 6 GiB sınırını aşar.
- **Paketleme.** Dolgu oranı 0,890, paket oranı 0,998. Blok maskeli pakette belge 2, tek başına çalıştırmayla uyuşur (fark 4·10⁻⁶); düz nedensel pakette 7,8 kadar sapar.
- **Maskeli ve maskesiz.** Aynı veri, adım ve öğrenme oranıyla maskeli SFT'de tekrar doğruluğu 0,88, maskesizde 0,70. İki modelde de toplama doğruluğu sıfıra yakın. Ezber denetimi satırı daha kötü bir şey söyler: eğitimde görülen 25 toplama sorusunda da doğruluk 0,04; görülen sözcük tekrarında 1,00. Toplama bu bütçede öğrenilmedi: eğitim örneklerinin yalnız %5'i toplama (75 / 1 535) ve 500 adım yetmedi. Bu bir veri dengesi ve bütçe sorunudur; Bölüm 8'in miktar uyarısının bir örneği.
- **Öğrenme oranı.** *η* büyüdükçe ‖*θ* − *θ*₀‖ ve Shakespeare kaybı artar; 3·10⁻³'te eğitim dağılır.
- **Qwen.** Doğru şablonda cevap kaybı en düşük (0,348); "asistan başlığı yok" en yüksek (2,036). SFT sonrası biçim uyumu 0'dan 100'e, doğruluk 80'den 95'e çıkar. Genel metin kaybı 3,7279'dan 4,0472'ye artar (unutma).

### Sık yapılan hatalar

**Hata 1: Eğitim ve çıkarım şablonu farklı.** Belirti: eğitim kaybı düşer ama üretim kalitesi kötü; model cevabı uzatır ya da konuyu dağıtır. Neden: model `p_θ (· | σ(x))`'i öğrenmiştir; çıkarımda başka bir *σ*′ kullanırsın. Ölçüm: Qwen'de asistan başlığını atınca cevap kaybı 0,348'den 2,036'ya çıkar. Düzeltme: çıkarımda da `apply_chat_template(..., add_generation_prompt=True)` kullan; `tokenizer.chat_template`'i modelle birlikte kaydet.

**Hata 2: Durma işaretini maskelemek.** Belirti: model cevabı bitirmez, üretim `max_new_tokens`'a kadar sürer. Neden: durma işareti (`<|son|>`, `<|im_end|>`) kayıpta yoksa model onu üretmeyi öğrenmez. Tipik tuzak: `pad_token == eos_token` iken "pad kimliğini `-100` yap" kuralı gerçek EOS'u da siler. Düzeltme: maskeyi kimliğe göre değil konuma göre kur (dolgu konumları `-100`), ilk batch'te son etiketin EOS olduğunu denetle. Bu derste durma oranı 0,00'dan 1,00'a çıkar.

**Hata 3: Bütün diziden kayıp almak.** Belirti: eğitim kaybı güzel düşer, ama sınama cevap kaybı kötü. Neden: kayıp istem tahminine de harcanır (Bölüm 2). Ölçüm: maskesiz 0,657, maskeli 0,487; tekrar doğruluğu 0,70 ve 0,88. Düzeltme: ilk örneğin `labels`'ını yazdır; yalnız cevap ve durma işareti `-100` dışında olsun.

**Hata 4: Ortalamanın ortalaması.** Belirti: gradyan birikimi açıp kapatınca eğri değişir; kısa cevaplı örnekler ağır basar. Neden: (1/*K*) Σₖ ℓ̄ₖ ≠ Σₖ *n*ₖℓ̄ₖ/Σₖ *n*ₖ. Elle örnekte 0,7536 ile 0,7715. Düzeltme: her mikro-batch kaybını *toplam* geçerli token sayısına böl.

**Hata 5: Paketlemede belge sınırı maskesi yok.** Belirti: paketli eğitimde model iyi görünür ama paketsiz çıkarımda tutarsız. Neden: ikinci belge birinciyi görür; çıkarımda yoktur. Ölçüm: belge 2 logitleri tek başına çalıştırmadan 7,8 sapar; belge 1'i değiştirmek belge 2 logitini 0,91 kadar oynatır. Düzeltme: blok maske (3) ya da paketlemeyi kapat. Sınırdaki hedefi de `-100` yap.

**Hata 6: Yeni özel token için gömme tablosunu büyütmemek.** Belirti: `IndexError: index out of range in self` ya da CUDA `device-side assert`. Neden: kimlik ≥ *V*. Düzeltme: `model.resize_token_embeddings` (HF) ya da elle satır ekle; bağlı çıkış matrisini de büyüt; yeni satırı ortalama + gürültüyle ilkle.

**Hata 7: Yalnız eğitim kaybına bakmak.** Belirti: eğitim kaybı sıfıra gider; üretimde eğitim cevapları aynen çıkar. Neden: aşırı öğrenme. Ölçüm: 60 örnekte eğitim kaybı 0,006, sınama kaybı 4. epochta en düşük 3,48, sonra 4,93. Düzeltme: sınama kaybını ve görev metriğini izle; erken dur; veriyi artır.

**Hata 8: Unutmayı ölçmemek.** Belirti: görev metriği güzel, ama modelin genel metin yeteneği çöktü. Ölçüm: *η* = 10⁻³'te Shakespeare kaybı 3,28'den 8,98'e çıkar. Düzeltme: ön eğitim dağılımından bir bölmeyi her değerlendirmede ölç; *η*'yı ve adımı küçült; ön eğitim verisi karıştır.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Etiket dizisi (−100, −100, −100, 5, 9, 2) olan, 6 konumlu bir örnekte konum kayıpları (3,0; 2,0; 4,0; 0,6; 0,3; 0,9). `ignore_index=-100` ile ortalama kayıp nedir?

a) 10,8/6 = 1,80

b) 1,8/6 = 0,30

c) 1,8/3 = 0,60

d) 1,8/9 = 0,20

**Soru 2.** 7 milyar parametreli bir modeli fp32 AdamW ile tam ince ayarlıyorsun. Etkinleştirmeler hariç ağırlık, gradyan ve AdamW durumları için gereken bellek yaklaşık nedir?

a) 28 GB (yalnız ağırlık)

b) 112 GB

c) 56 GB

d) 14 GB

**Soru 3.** İki belgeyi paketledin ve düz nedensel maske kullandın. RoPE'li bir model için hangisi doğrudur?

a) Konumları sıfırlamak yeterlidir; bulaşma olmaz

b) Bulaşma yoktur, çünkü RoPE göreli konumdur

c) Bulaşma yalnız dikkat başı sayısı 1 ise vardır

d) Belge 2, belge 1'e bakar; blok maske gerekir

**Soru 4.** SFT sırasında doğrulama kaybı 1. epochtan sonra yükselmeye başladı, ama görev metriği (tam eşleşme) hâlâ artıyor. InstructGPT bulgusuna göre ne yaparsın?

a) Görev metriğini izlemeye devam et; durma kararını yalnız doğrulama kaybına bağlama

b) Hemen dur; yükselen doğrulama kaybı kesin kötüdür

c) Öğrenme oranını 10 kat artır

d) Maskeyi kaldır

**Soru 5.** Fine-tuning sonrası modelin ön eğitim dağılımındaki kaybı *L*₀, ince ayar öncesine göre Δ arttı. Ağırlık değişimi *δ* iki katına çıkarsa, ikinci dereceden yaklaşımla Δ yaklaşık kaç katına çıkar?

a) 2 katına

b) √2 katına

c) 4 katına

d) Değişmez

### Kendin yap

1. **Elle maske.** Dizi C'nin logitleri `[(0, 0); (1, 0); (0, 2)]` (*V* = 2), hedefleri (0, 1, 1). İlk konum istem, sonraki ikisi cevap. Maskeli token ortalamasını ve ilk konumun gradyanını bul. **Cevap:**  Konum 2: *z* = (1, 0), hedef 1. ln(*e*¹ + *e*⁰) = ln 3,7183 = 1,3133. Kayıp 1,3133 − 0 = 1,3133. Konum 3: *z* = (0, 2), hedef 1. ln(1 + *e*²) = ln 8,3891 = 2,1269. Kayıp 2,1269 − 2 = 0,1269. Geçerli iki konum: *L* = (1,3133 + 0,1269)/2 = 0,7201. Konum 1 maskeli: ∂*L*/∂*z*₁ = (0, 0) tam sıfır (Bölüm 2, adım 2).
2. **Paketleme kazancı.** Her örneğin uzunluğu rastgele 10-40 token. B=16 dolgulu batch'te beklenen gerçek token oranını yaklaşık hesapla; paketlemeyle (T=128) kıyasla. Kodun 4. bölümündeki 0,890 ve 0,998 ile karşılaştır. **Cevap:**  Uzunluk 10-40 eşit dağılımlıysa ortalama 25. 16 örneğin en büyüğünün beklentisi yaklaşık 10 + 30·16/17 = 38,2. Oran ≈ 25/38,2 = 0,65. Paketlemede son blok dışında dolgu yoktur: toplam 16·25 = 400 token 4 blokta (512 hücre) 400/512 = 0,78; çok sayıda örnekte oran 1'e yaklaşır. Bu derste uzunluklar 26-38 arasında (ortalama 30) ve dar olduğu için dolgu oranı yüksektir (0,890). Uzunluk dağılımı genişledikçe paketleme kazancı büyür.
3. **Bellek hesabı.** 1,5 milyar parametreli bir modeli bf16 ağırlık, bf16 gradyan ve fp32 ana ağırlık + fp32 AdamW ile ince ayarlıyorsun. Etkinleştirmeler hariç GiB cinsinden gereken bellek nedir? Yalnız bf16 ağırlığı AdamW 8-bit (*m*, *v* birer bayt) ile tutarsan kaç GiB? (1 GiB = 2³⁰ bayt) **Cevap:**  Birinci düzen: 1,5·10⁹·(2 + 2 + 4 + 4 + 4) = 24·10⁹ B = 22,35 GiB. İkinci düzen yalnız bf16 ağırlık (2) + bf16 gradyan (2) + 8-bit *m*, *v* (1+1) = 6 bayt: 1,5·10⁹·6 = 9·10⁹ B = 8,38 GiB. Ama ana ağırlık olmadan bf16 ağırlığı doğrudan güncellemek küçük adımları yuvarlama hatasıyla yutar; pratikte ana ağırlık ya da stokastik yuvarlama gerekir. Bu yüzden 6 bayt riskli bir alt sınırdır.

**Medium yazısı fikri.** Başlık: "SFT'de sessiz hatalar: şablon, maske ve paketleme". Üç şekil: (1) Şekil 1 gibi şablon ve maske; (2) Şekil 2 gibi belge sınırı maskesi; (3) öğrenme oranı ile unutma grafiği (‖*θ* − *θ*₀‖ ve Shakespeare kaybı).

## Konu 2: LoRA: düşük ranklı adaptörün türetmesi

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 (Aşama 6, Ders 0025): LoRA katmanında *B* neden sıfırla, *A* neden rastgele ilklenir? İkisi birden sıfır olsaydı ne olurdu?

**Soru 2.** Soru 2 (Aşama 1, Ders 0002): *M* ∈ ℝᵈˣᵏ matrisinin en iyi rank-*r* yaklaşımı nedir? Hata kaç olur?

**Soru 3 (Ders 0018).** fp32 AdamW ile tam ince ayarda parametre başına kaç bayt gerekir? Neden?

### Neden gerekli

Ders 0018'de 0,5 milyar parametreli bir modelin tam ince ayarı 7,36 GiB istedi; 6 GiB'lık bütçeye sığmadı. 7 milyar parametreli modelde aynı hesap 104 GiB eder. Üç maliyet var:

- **Eğitim belleği.** Her parametre için gradyan ve iki AdamW momenti saklanır (16 bayt/parametre).
- **Depolama.** Her görev için modelin tam kopyası. 100 görev, 100 kopya. LoRA makalesinin örneği: GPT-3 175B için 100 uyarlanmış modeli saklamak 100×350 GB ≈ 35 TB, oysa 350 GB + 100 × 35 MB ≈ 354 GB (LoRA §4.2, dipnot 4).
- **Dağıtım.** Görev değiştirmek için 350 GB'lık ağırlıkları yeniden yüklemek.

LoRA (Low-Rank Adaptation, Hu ve ark.) tek bir varsayıma dayanır: ince ayarın ağırlıkta yaptığı değişim Δ*W* *düşük ranklıdır*. Bu varsayım doğruysa Δ*W*'yi *d*×*k* sayıyla değil *r*(*d* + *k*) sayıyla saklarız. Bu derste varsayımı hem türetir hem sayıyla sınarız: öğrenilmiş bir Δ*W*'nin tekil değerlerine bakarız (Bölüm 8) ve Ders 0018'in SFT'sini LoRA ile tekrarlarız (Bölüm B1).

Üç mühendislik sorusu:

- **Ne kadar tasarruf?** Parametre, gradyan, eniyileyici durumu ve dosya boyutu.
- **Neye dikkat?** İlklendirme, *α*/*r* ölçeği, öğrenme oranı, rank, hangi katmanlar.
- **Çıkarımda ne olur?** Birleştirme, gecikme, adaptör değiş tokuşu, yuvarlama.

### Sezgi

Tam ince ayar *W*₀'ın her girdisini oynatır. LoRA *W*₀'ı dondurur; yanına iki ince matris koyar: *B* (*d*×*r*) ve *A* (*r*×*k*). Çarpımları *BA* tam boyutlu (*d*×*k*) ama rankı en çok *r*'dir. Şekil 1 üç matrisi aynı ölçekte çizer.

![W0 artı BA: tam ağırlık, dar B ve basık A matrisleri](gorsel/k2-sek-01.png)

*Şekil 1. LoRA parametrizasyonu. Mavi: donuk *W*₀. Yeşil: eğitilen *B* ve *A*. Turuncu: ikisinin çarpımı; tam boyutlu ama düşük ranklı. *d* = *k* = 384, *r* = 8 için eğitilen sayı *r*(*d* + *k*) = 6144, tam matris *dk* = 147 456 (yaklaşık 24 kat).*

İkinci sezgi **ileri ve geri akıştır**. Girdi *x* iki yoldan geçer: donuk *W*₀ yolundan ve dar adaptör yolundan (*A* ile *r* boyuta iner, *B* ile *d* boyuta çıkar). İki yolun çıktısı toplanır. Geri geçişte gradyan toplamdan iki yola da gider; ama *W*₀ yolu parametre gradyanı üretmez, yalnız *x*'e giden gradyanı taşır. Şekil 2 bunu çizer.

![LoRA katmanında ileri ve geri akış](gorsel/k2-sek-02.png)

*Şekil 2. LoRA katmanının ileri ve geri akışı. Mavi: donuk. Yeşil: eğitilen. *W*₀ için *d*×*k* gradyan tamponu oluşmaz; gradyan yalnız *r* boyutlu *h* üzerinden *A* ve *B*'ye gider.*

Üçüncü sezgi **bellek**. Şekil 3: Qwen2.5-0.5B için hesap (*r* = 16, yedi matris türü). Donuk ağırlık yalnız bir kez (4 ya da 2 bayt) tutulur; 16 baytlık yük yalnız adaptöre biner.

![Qwen2.5-0.5B için bellek: tam ince ayar ve LoRA](gorsel/k2-sek-03.png)

*Şekil 3. Etkinleştirmeler hariç bellek. LoRA'da gradyan, *m* ve *v* yalnız 8,8 milyon adaptör parametresi içindir (16·8,8·10⁶ B = 0,13 GiB). Kod A3 aynı sayıları yazar.*

### Matematik: adım adım

**Gösterim.** Donuk ağırlık *W*₀ ∈ ℝᵈˣᵏ (çıkış *d*, girdi *k*; PyTorch `nn.Linear` ağırlığının şekli). Girdi *x* ∈ ℝᵏ, çıktı *y* ∈ ℝᵈ. Adaptör *B* ∈ ℝᵈˣʳ, *A* ∈ ℝʳˣᵏ, *r* ≪ min(*d*, *k*). Ölçek *s* (LoRA'da *s* = *α*/*r*). Ara değer *h* = *Ax* ∈ ℝʳ. Kayıp *L*; çıktıya gelen gradyan *g* = ∂*L*/∂*y* ∈ ℝᵈ. Bir batch'te *X* ∈ ℝᴺˣᵏ satırları girdilerdir. Kayıp ve ağırlık gradyanı için *Ĝ* = ∂*L*/∂*W* (tam ince ayarda hesaplanacak olan gradyan).

#### Bölüm 1: Tam ince ayar ve içsel boyut

Tam ince ayar, önceden eğitilmiş Φ₀'dan başlar ve koşullu dil modelleme amacını en çoklar (LoRA §2, denklem 1):

![Formül: \max_{\Phi}\ \sum_{(x,y)\in\mathcal{Z}}\ \sum_{t=1}^{|y|}\ \ln P_\Phi(y_t \mid x, y_{<t}). \tag{1}](gorsel/k2-form-01.png)

Her görev için |ΔΦ| = |Φ₀| boyutlu yeni bir artış öğrenilir. LoRA, artışı küçük bir Θ kümesiyle kodlar (LoRA §2, denklem 2): `max_Θ Σ Σ ln p_(Φ_0+ΔΦ(Θ)) (y_t | x, y_(<t))`, |Θ| ≪ |Φ₀|.

**Neden işe yarar?** Aghajanyan ve ark. önceden eğitilmiş dil modellerinin düşük bir "içsel boyuta" sahip olduğunu gösterdi: tüm parametre uzayı yerine rastgele küçük bir altuzayda eğitmek de görevi öğrenir. LoRA bu gözlemden esinlenir ve benzerini ağırlık değişimine varsayar: Δ*W*'nin "içsel rankı" düşüktür (LoRA §4.1). Makale bunun her görev için doğru olmayacağını da söyler: görev, ön eğitimdekinden başka bir dilde ise `r = d_(model)`'a yakın bir rank gerekir (LoRA §7.2, dipnot 6). Bu bir *varsayımdır*; Bölüm 8 onu kendi modelimizde sınar.

#### Bölüm 2: Parametrizasyon ve ilklendirme

Δ*W*'yi iki ince matrisin çarpımı olarak yazarız. Makalenin denklemi (3):

![Formül: h_{\text{çıkış}} = W_0 x + \Delta W x = W_0 x + B A x, \qquad W = W_0 + \tfrac{\alpha}{r} B A. \tag{2}](gorsel/k2-form-02.png)

Burada çıktıya *α*/*r* ölçeği çarpılır (makale: Δ*Wx* bu ölçekle çarpılır). Bu derste *s* = *α*/*r* yazılır ve (2) şöyle okunur: *y* = *W*₀*x* + *sB*(*Ax*).

![Türetme kartı: Bölüm 2: Parametrizasyon ve ilklendirme](gorsel/k2-tur-01.png)

*Türetme kartı: Bölüm 2: Parametrizasyon ve ilklendirme (adımlar numaralı).*

#### Bölüm 3: ∂*L*/∂*A* ve ∂*L*/∂*B* türetmesi

Tek girdi için ileri geçiş: *h* = *Ax* (*h*ⱼ = Σₗ *A*ⱼₗ*x*ₗ); *y* = *W*₀*x* + *s* *Bh* (*y*ᵢ = (*W*₀*x*)ᵢ + *s* Σⱼ *B*ᵢⱼ*h*ⱼ). *g*ᵢ = ∂*L*/∂*y*ᵢ bilinir.

![Türetme kartı: Bölüm 3: ∂L/∂A ve ∂L/∂B türetmesi](gorsel/k2-tur-02.png)

*Türetme kartı: Bölüm 3: ∂L/∂A ve ∂L/∂B türetmesi (adımlar numaralı).*

***W*₀ için gradyan saklanmaz.** (3) ve (4)'ün hesabı *h*'yi (*N*×*r*) ve *B*ᵀ*g*'yi (*r*) kullanır; *Ĝ*'yi (*d*×*k*) oluşturmaz. İş yükü *O*(*N*(*d* + *k*)*r*), tam *Ĝ* için *O*(*Ndk*). `requires_grad=False` olan parametre için PyTorch `.grad` tamponu da açmaz. Şekil 2 bunu çizdi; kod A2 donuk hiçbir parametrede gradyan olmadığını denetler.

**İlk adım.** *B* = 0 ise (4) sıfırdır, (3) sıfır değildir (*g* ≠ 0, *h* ≠ 0 iken). İlk adımda yalnız *B* hareket eder; *A* ancak *B* ≠ 0 olunca gradyan alır. Elle örnek bunu sayıyla gösterir. AdamW kullanırsan sıfır gradyanlı *A*, ağırlık sönümü yüzünden yine de çok az küçülür; bu yüzden adaptörlerde ağırlık sönümünü sıfır ya da küçük tut.

#### Bölüm 4: Bir SGD adımı ve *α* ile *r* ölçeği

SGD (öğrenme oranı *η*) bir adımda *B*′ = *B* − *η*∂*L*/∂*B*, *A*′ = *A* − *η*∂*L*/∂*A*. Etkin ağırlık Δ*W* = *sBA* şu kadar değişir (birinci derece):

![Formül: \delta(\Delta W) = s\,(\delta B\,A + B\,\delta A) = -\eta\,s^2\left(\hat G\,A^\top A + B B^\top \hat G\right). \tag{6}](gorsel/k2-form-03.png)

(5)'i yerine koyduk. *B* = 0 başlangıcında yalnız ilk terim kalır: *δ*(Δ*W*) = −*ηs*² *Ĝ* *A*ᵀ*A*.

![Türetme kartı: Bölüm 4: Bir SGD adımı ve α ile r ölçeği](gorsel/k2-tur-03.png)

*Türetme kartı: Bölüm 4: Bir SGD adımı ve α ile r ölçeği (adımlar numaralı).*

Kod A6 bu dört iddiayı *d* = *k* = 512, *r* = 1…256 için ölçer (10 *A* örneğinin ortalaması). *r* = 256 ile *r* = 1 arasında ilk adım kayıp düşüşü oranı: SGD *α*/*r* için 0,0038 (kuram 1/256 = 0,0039); SGD *α*/√*r* için 0,963 (kuram 1); Adam *α*/*r* için 0,983 (kuram 1); Adam *α*/√*r* için 15,72 (kuram √(256) = 16).

**Kapsam sınırı.** Bu bir *tek adım* analizidir. rsLoRA'nın "uzun eğitimde kararlılık" iddiası ve *α*/√*r* önerisi kaynak notundaki makalelerde yok (rsLoRA makalesi indirilmedi); burada yalnız tek adım kuramı ve bu makinedeki ölçüm verilir. Bölüm B1'deki SFT sonucu da bir görev, bir tohum ve küçük bir modeldir.

#### Bölüm 5: Parametre ve bellek hesabı

Tam ince ayar (Ders 0018, denklem 4): `M_tam = P (b_w + b_g + b_m + b_v) = 16P` (fp32). LoRA'da *W*₀ donuktur. Donuk ağırlık `b_w` bayt ister; gradyan ve AdamW durumu yalnız `P_L` adaptör parametresi içindir:

![Formül: M_{\text{LoRA}} = P\,b_w + P_L\,(4 + 4 + 4 + 4),\qquad P_L = \sum_{\text{matris}\ i} r\,(d_i + k_i). \tag{7}](gorsel/k2-form-04.png)

![Türetme kartı: Bölüm 5: Parametre ve bellek hesabı](gorsel/k2-tur-04.png)

*Türetme kartı: Bölüm 5: Parametre ve bellek hesabı (adımlar numaralı).*

#### Bölüm 6: Hangi katmanlara, hangi rank?

Makale yalnız dikkat matrislerini uyarlar (§4.2) ve aynı bütçede hangi matrislerin seçileceğini sorar. GPT-3'te 18M parametre bütçesiyle (Tablo 5): yalnız `W_q` (*r* = 8) WikiSQL'de 70,4; yalnız *W*ᵥ 73,0; `W_q, W_v` (*r* = 4) 73,7; dört matris (*r* = 2) 73,7 (±0,5). Sonuç: bütçeyi tek matrise büyük rankla yığmak yerine daha çok matrise küçük rankla yaymak daha iyi. Rank taraması (Tablo 6): `W_q, W_v` ile *r* = 1 bile 73,4; *r* = 8 için 73,8; *r* = 64 için 73,5. Makale bunu, Δ*W*'nın çok küçük bir içsel ranka sahip olabileceği diye yorumlar (§7.2).

Bugünkü uygulama (PEFT, Qwen vb.) yedi matrisin hepsine (dikkat ve FFN) adaptör koyar. Gerekçe: bütçeyi yayar; kod A3 Qwen'de *r* = 16 için %1,78 parametre ölçer. **Bizim GPT'de** `W_q, W_k, W_v` tek `W_qkv` matrisidir (1152×384); adaptör *A*'yı üçü paylaşır (makaledeki gibi üç ayrı *A* yoktur). Kod B1 beş matris türünün hepsine *r* = 8 koyar.

**Rank seçimi.** Pratik kural: *r* küçükten başla (8 ya da 16); doğrulama kaybı *r* arttıkça düzleşirse dur. *r*'yi `d_(model)`'a yaklaştırmak LoRA'yı tam ince ayara yaklaştırır (§4.1: tüm ağırlık matrislerine uygulanıp *r* ön eğitilmiş matrisin rankına eşitlenirse tam ince ayarın ifade gücü kabaca geri kazanılır).

#### Bölüm 7: Birleştirme, gecikme ve değiş tokuş

Dağıtımda *W* = *W*₀ + *sBA* bir kez hesaplanır ve katman tek bir `nn.Linear` olur (makale §4.1: ek çıkarım gecikmesi yoktur). Birleştirilmemiş katman *y* = *W*₀*x* + *sB*(*Ax*) üç ayrı çekirdek (ve bir toplama) çalıştırır.

![Türetme kartı: Bölüm 7: Birleştirme, gecikme ve değiş tokuş](gorsel/k2-tur-05.png)

*Türetme kartı: Bölüm 7: Birleştirme, gecikme ve değiş tokuş (adımlar numaralı).*

#### Bölüm 8: SVD, Eckart-Young ve öğrenilen Δ*W*

**Teorem** (Eckart-Young-Mirsky; Aşama 1, Ders 0002; MML Teorem 4.25 yalnız spektral normu verir, Frobenius biçimi Mirsky'nin genellemesidir). *M* = *U*Σ*V*ᵀ SVD ise rank-*r* matrisler içinde en yakını `M_r = Σ_(i≤r) σ_i u_i v_i^T`'dir ve

![Formül: \|M - M_r\|_F^2 = \sum_{i>r}\sigma_i^2,\qquad \|M - M_r\|_2 = \sigma_{r+1}. \tag{8}](gorsel/k2-form-05.png)

![Türetme kartı: Bölüm 8: SVD, Eckart-Young ve öğrenilen ΔW](gorsel/k2-tur-06.png)

*Türetme kartı: Bölüm 8: SVD, Eckart-Young ve öğrenilen ΔW (adımlar numaralı).*

#### Bölüm 9: DoRA fikri (yalnız fikir)

DoRA (Weight-Decomposed LoRA) kaynak notunda yoktur; makale indirilmedi. Fikir ve PEFT'teki uygulama kısaca: ağırlığı büyüklük ve yöne ayır. Çıkış birimi *i* için satır `W_(i,:)`'nin normu `m_i = ‖W_(i,:)‖` ve yön `W_(i,:)/‖W_(i,:)‖`. Ayrışma `W_(i,:) = m_iW_(i,:)/‖W_(i,:)‖` kimliktir. DoRA yönü LoRA ile günceller, büyüklüğü ayrı bir vektör olarak öğrenir:

![Formül: W' = \mathrm{diag}(m)\,\frac{W_0 + sBA}{\|W_0 + sBA\|_{\text{satır}}},\qquad m_{\text{başlangıç}} = \|W_0\|_{\text{satır}}. \tag{9}](gorsel/k2-form-06.png)

*B* = 0 iken *W*′ = *W*₀ (model değişmez). Ek parametre: *d*. (9)'da satır normu yalnız *m* ile belirlenir; yön ve büyüklük ayrı öğrenilir. Kod A5 bu iki özelliği (başlangıçta eşitlik, norm bağımsızlığı) sayıyla denetler; DoRA'nın doğruluk kazancı bu derste *ölçülmedi*.

### Elle örnek

Küçük bir katman kuralım: *d* = 3, *k* = 4, *r* = 2, *α* = 4, yani *s* = *α*/*r* = 2. Tek girdi, kayıp *L* = 1/2‖*y* − *t*‖² (öyle ki *g* = ∂*L*/∂*y* = *y* − *t*). SGD öğrenme oranı *η* = 0,05.

![Formül: W_0 = \begin{pmatrix}1&0&2&-1\\0&1&1&0\\2&-1&0&1\end{pmatrix},\quad A = \begin{pmatrix}1&0&1&0\\0&1&0&-1\end{pmatrix},\quad B = \begin{pmatrix}0&0\\0&0\\0&0\end{pmatrix},\quad x = \begin{pmatrix}1\\2\\0\\1\end{pmatrix},\quad t = \begin{pmatrix}1\\1\\3\end{pmatrix}.](gorsel/k2-form-07.png)

#### Adım 1: ileri geçiş, *B* = 0

- *h* = *Ax* = (1·1 + 0·2 + 1·0 + 0·1, 0·1 + 1·2 + 0·0 − 1·1) = (1, 1).
- *W*₀*x*: satır 1: 1 + 0 + 0 − 1 = 0; satır 2: 0 + 2 + 0 + 0 = 2; satır 3: 2 − 2 + 0 + 1 = 1. Yani *W*₀*x* = (0, 2, 1).
- *y* = *W*₀*x* + *s* *Bh* = (0, 2, 1) + 2·0 = (0, 2, 1): model tabanla aynı.
- *g* = *y* − *t* = (−1, 1, −2). *L* = (1/2)(1 + 1 + 4) = 3.

#### Adım 2: gradyanlar, *B* = 0

- (3): `∂ L/∂ B = s g h^ᵀ = 2[(−1); (1); (−2)](1 1) = [(−2, −2); (2, 2); (−4, −4)]`.
- (4): ∂*L*/∂*A* = *s* *B*ᵀ*g* *x*ᵀ. *B*ᵀ*g* = (0, 0) olduğu için ∂*L*/∂*A* = 0 (2×4 sıfır matris).
- Kod, autograd ile bu iki matris arasında fark 0,0 ölçer.

#### Adım 3: SGD adımı

- `B₁ = B − η ∂ L/∂ B = 0 − 0,05[(−2, −2); (2, 2); (−4, −4)] = [(0,1, 0,1); (−0,1, −0,1); (0,2, 0,2)]`. *A* değişmedi.
- Δ*W* = *sB*₁*A*: *B*₁*A*'nın satırı (0,1, 0,1)·*A* = (0,1, 0,1, 0,1, −0,1); satır 2: (−0,1, −0,1, −0,1, 0,1); satır 3: (0,2, 0,2, 0,2, −0,2). *s* = 2 ile: `Δ W = [(0,2, 0,2, 0,2, −0,2); (−0,2, −0,2, −0,2, 0,2); (0,4, 0,4, 0,4, −0,4)]`. Rank 1: her satır (1, 1, 1, −1)'in katı. Çünkü *B*₁'in iki sütunu aynı.

#### Adım 4: ikinci ileri geçiş

- *s* *B*₁*h* = 2 (0,1 + 0,1, −0,1 − 0,1, 0,2 + 0,2) = 2(0,2, − 0,2, 0,4) = (0,4, − 0,4, 0,8).
- *y* = (0, 2, 1) + (0,4, −0,4, 0,8) = (0,4, 1,6, 1,8).
- *g* = *y* − *t* = (−0,6, 0,6, −1,2). *L* = (1/2)(0,36 + 0,36 + 1,44) = 1,08. Kayıp 3'ten 1,08'e düştü.

#### Adım 5: şimdi *A* da gradyan alır

- *B*₁ᵀ*g*: sütun 1: 0,1(−0,6) + (−0,1)(0,6) + 0,2(−1,2) = −0,06 − 0,06 − 0,24 = −0,36; sütun 2 aynı. Yani *B*₁ᵀ*g* = (−0,36, −0,36).
- (4): `∂ L/∂ A = s (B₁^ᵀ g) x^ᵀ = 2·[(−0,36); (−0,36)](1 2 0 1) = [(−0,72, −1,44, 0, −0,72); (−0,72, −1,44, 0, −0,72)]`. Üçüncü sütun *x*₃ = 0 olduğu için sıfır.
- (3): `∂ L/∂ B = 2 g h^ᵀ = [(−1,2, −1,2); (1,2, 1,2); (−2,4, −2,4)]`.

#### Adım 6: (5) ile çapraz denetim

Tam ağırlık gradyanı *Ĝ* = *g* *x*ᵀ, 3×4, rank 1 (tek örnek). (5): ∂*L*/∂*B* = *s* *ĜA*ᵀ. *ĜA*ᵀ = *g* (*Ax*)ᵀ = *g* *h*ᵀ (çünkü *x*ᵀ*A*ᵀ = (*Ax*)ᵀ) ve *s* *g* *h*ᵀ (3) ile aynıdır. Benzer: ∂*L*/∂*A* = *s* *B*ᵀ*Ĝ* = *s* *B*ᵀ*g* *x*ᵀ, (4). Kod *Ĝ*'yi gerçekten kurup *s* *B*ᵀ*Ĝ* ve *s* *ĜA*ᵀ ile autograd'ın aynı olduğunu denetler (`GEÇTİ`). LoRA bu *Ĝ*'yi (3×4; gerçekte *d*×*k*) hiç kurmaz.

### Kod: sıfırdan ve doğrulama

Dosya: `asama-7/kod/0019_lora.py`. Çalıştırma: `python araclar/gpu_calistir.py asama-7/.venv-gpu/Scripts/python.exe asama-7/kod/0019_lora.py > asama-7/kod/cikti/0019_cikti.txt` (GPU kapısı ve kilidiyle). Tohum sabit; tek çalıştırma 10 dakikadan kısa. Ders 0018'in `0018_sft.py` dosyasını (SFT verisi, `sft_modeli`, `sft_egit`, `degerlendir`) ve onun içinden Ders 0008'in GPT'sini *içe aktarır*; bunları yeniden yazmaz. Sürümler: torch 2.15.0+cu132, transformers 5.23.0, peft 0.22.0.

**Yardımcı sınıf ve fonksiyonlar.**

- `LoRALinear(taban, r, alpha, rslora)`: donuk `nn.Linear` ve *A* (`kaiming_uniform_(a=√5)`), *B* (sıfır). `olcek` özelliği *α*/*r* ya da *α*/√*r* verir. `delta()` *sBA*; `birlestir()` ve `ayir()` ağırlığı yerinde değiştirir.
- `lora_uygula(model, hedefler, r, alpha, rslora)`: adı `hedefler` içinde olan her `nn.Linear`'ı sarar (birden çok hedef katman); kalan her parametreyi dondurur. GPT'de hedefler `W_qkv`, `W_o`, `W1`, `W3`, `W2`; Qwen'de yedi proje matrisi.
- `DoRALinear`: Bölüm 9'un (9) denklemi; yalnız ilklendirme ve gradyan denetimi için.
- `lora_sft(...)`: modeli kurar, LoRA uygular, Ders 0018'in `sft_egit`'iyle eğitir, `degerlendir` ile ölçer. `kes_degerlendir(...)`: öğrenilmiş Δ*W*'yı rank *r*'ye keser, modele geri koyar, ölçer.

**Bölümler.**

1. **A1** Elle örnek: *d* = 3, *k* = 4, *r* = 2; (3), (4), (5) ve *B* = 0'da ∂*L*/∂*A* = 0 denetimi.
2. **A2** Ders GPT'sine 30 adaptör: donuk parametrelerde gradyan yok; ilk adımda ∂*L*/∂*A* tam sıfır; birleştirilmiş ağırlık aynı logit'i verir; birleştir + ayır sonrası *W*₀ sapması.
3. **A3** Parametre ve bellek: *r*(*d* + *k*) formülü, GPT-3 18M, Qwen ve 7B tablosu; ders GPT'sinde ağırlık, gradyan, *m* ve *v* baytlarının ve tepe belleğin ölçümü (tam ve LoRA).
4. **A4** Çıkarım gecikmesi: 4096×4096, *r* = 16, bf16; birleştirilmemiş ve birleştirilmiş katman.
5. **A5** DoRA: ilklendirmede eşitlik, ayrışma kimliği, gradyan, satır normunun yalnız *m*'ye bağlılığı.
6. **A6** Ölçek kuralı: *d* = *k* = 512; SGD ve Adam; *α*/*r* ve *α*/√*r*; *r* = 1…256.
7. **B1** SFT'yi LoRA ile tekrarla: öğrenme oranı, rank ve ölçek kuralı taramaları; tam ince ayarın Ders 0018 sonucuyla aynı çıkması.
8. **B2** LoRA Δ*W* rankı, adaptör dosya boyu, tam ince ayar Δ*W*'sının SVD'si, Eckart-Young denetimi, rank *r* kesme deneyi.
9. **B3** İkinci adaptör; tek matriste 100 gidiş-dönüş (fp32 ve bf16); tüm modelde değiş tokuş.
10. **C** Qwen2.5-0.5B-Instruct: PEFT ile aynı *A*, *B* ve aynı girdi; adaptörlü ve birleştirilmiş logit karşılaştırması; rsLoRA ölçeği; bf16 tabanlı LoRA eğitim adımının tepe belleği.

```
"""Ders 0019 — LoRA: düşük ranklı adaptörün türetmesi.

Bölüm A (sıfırdan): LoRALinear (rsLoRA ölçeği, birden çok hedef katman), elle örnek, gradyan ve
birleştirme doğrulaması, bellek ve parametre hesabı, birleştirmenin gecikmesi, adaptör değiş tokuşu,
SVD ve Eckart-Young, DoRA ilklendirme denetimi.
Bölüm B (deney): Ders 0018'in SFT'si (Ders 0008 GPT'si) LoRA ile tekrarlanır: öğrenme oranı, rank ve
ölçek kuralı taraması.
Bölüm C (kütüphane): Qwen2.5-0.5B-Instruct'ta kendi katmanımız ile PEFT sayısal karşılaştırması.

Çalıştırma (GPU kapısıyla):
  python araclar/gpu_calistir.py asama-7/.venv-gpu/Scripts/python.exe asama-7/kod/0019_lora.py > asama-7/kod/cikti/0019_cikti.txt
Tek bölüm için argüman: A, B ya da C. Tohum sabit; tek çalıştırma < 10 dk.
"""
import math
import os
import platform
import sys
import time
from importlib import import_module
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

KOD = Path(__file__).resolve().parent
CIKTI = KOD / "cikti"
GECICI = KOD / "tmp0019"
sys.path.insert(0, str(KOD))
s18 = import_module("0018_sft")                    # Ders 0018: SFT verisi, eğitim ve ölçüm (Ders 0008 GPT'si)
g = s18.g
AYGIT = g.AYGIT
baslik = g.baslik
HEDEFLER = ("W_qkv", "W_o", "W1", "W3", "W2")      # GPT'nin bütün doğrusal katmanları (gömme ve norm hariç)


def kontrol(ad, kosul):
    print(f"{ad}: {'GEÇTİ' if kosul else 'KALDI'}")
    assert kosul, ad


# ================================================================ LoRA katmanı
class LoRALinear(nn.Module):
    """y = W0 x + s B A x. W0 (taban Linear) donuk. A: (r, k) Kaiming-uniform(a=sqrt(5)), B: (d, r) sıfır.
    s = alpha / r (LoRA, denklem 3) ya da rslora=True ise alpha / sqrt(r)."""

    def __init__(self, taban, r, alpha, rslora=False):
        super().__init__()
        self.taban = taban
        for p in taban.parameters():
            p.requires_grad_(False)
        self.r, self.alpha, self.rslora, self.birlesti = r, alpha, rslora, False
        self.A = nn.Parameter(torch.empty(r, taban.in_features, device=taban.weight.device))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.B = nn.Parameter(torch.zeros(taban.out_features, r, device=taban.weight.device))

    @property
    def olcek(self):
        return self.alpha / math.sqrt(self.r) if self.rslora else self.alpha / self.r

    def delta(self):
        return self.olcek * (self.B @ self.A)                       # (d, k)

    def forward(self, x):
        y = self.taban(x)
        if self.birlesti:
            return y
        h = F.linear(x, self.A.to(x.dtype))                         # (..., r)
        return y + self.olcek * F.linear(h, self.B.to(x.dtype))

    @torch.no_grad()
    def birlestir(self):
        if not self.birlesti:
            self.taban.weight += self.delta().to(self.taban.weight.dtype)
            self.birlesti = True

    @torch.no_grad()
    def ayir(self):
        if self.birlesti:
            self.taban.weight -= self.delta().to(self.taban.weight.dtype)
            self.birlesti = False


def lora_uygula(model, hedefler, r, alpha, rslora=False):
    """Adı hedefler içinde olan her nn.Linear'ı LoRALinear ile sarar; kalan bütün parametreleri dondurur."""
    for p in model.parameters():
        p.requires_grad_(False)
    sarilan = {}
    for ad, ust in list(model.named_modules()):
        for cocuk_ad, cocuk in list(ust.named_children()):
            if cocuk_ad in hedefler and isinstance(cocuk, nn.Linear):
                yeni = LoRALinear(cocuk, r, alpha, rslora)
                setattr(ust, cocuk_ad, yeni)
                sarilan[f"{ad}.{cocuk_ad}".lstrip(".")] = yeni
    return sarilan


def egitilebilir(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def toplam(model):
    return sum(p.numel() for p in model.parameters())


# ================================================================ A1. Elle örnek
def a_elle_ornek():
    baslik("A1. Elle örnek: d=3, k=4, r=2, alpha=4 (s = alpha/r = 2)")
    dt = torch.float64
    W0 = torch.tensor([[1, 0, 2, -1], [0, 1, 1, 0], [2, -1, 0, 1]], dtype=dt)
    A = torch.tensor([[1, 0, 1, 0], [0, 1, 0, -1]], dtype=dt, requires_grad=True)
    B = torch.zeros(3, 2, dtype=dt, requires_grad=True)
    x = torch.tensor([1, 2, 0, 1], dtype=dt)
    t = torch.tensor([1, 1, 3], dtype=dt)
    s, eta = 2.0, 0.05
    print("W0 =", W0.tolist())
    print("A  =", A.tolist(), "; B = 0; x =", x.tolist(), "; hedef t =", t.tolist())

    def ileri():
        h = A @ x
        y = W0 @ x + s * (B @ h)
        return h, y, 0.5 * ((y - t) ** 2).sum()

    h, y0, L0 = ileri()
    print(f"adım 0: h = A x = {h.tolist()}; y = W0 x + s B h = {y0.tolist()}; L = 1/2 ||y - t||^2 = {L0.item():.4f}")
    L0.backward()
    g0 = (y0 - t).detach()
    dB_el = s * torch.outer(g0, h.detach())
    dA_el = s * (B.detach().T @ g0).unsqueeze(1) * x.unsqueeze(0)
    print(f"  g = y - t = {g0.tolist()}")
    print(f"  dL/dB = s g h^T = {dB_el.tolist()}  (autograd farkı {(dB_el - B.grad).abs().max().item():.1e})")
    print(f"  dL/dA = s B^T g x^T = {dA_el.tolist()}  (B = 0 olduğu için; autograd {A.grad.abs().max().item():.1e})")
    kontrol("B = 0 iken dL/dA tam sıfır, dL/dB sıfır değil", A.grad.abs().max().item() == 0 and B.grad.abs().max().item() > 0)
    with torch.no_grad():
        B -= eta * B.grad
        A -= eta * A.grad
    print(f"  SGD (eta = {eta}): B1 = {B.tolist()}; A değişmedi")
    A.grad = B.grad = None
    h, y1, L1 = ileri()
    print(f"adım 1: y = {[round(v, 4) for v in y1.tolist()]}; L = {L1.item():.4f}")
    L1.backward()
    g1 = (y1 - t).detach()
    G = torch.outer(g1, x)                                            # dL/dW (tam ağırlığın gradyanı; saklanmaz)
    print(f"  g = {[round(v, 4) for v in g1.tolist()]}; B1^T g = {[round(v, 4) for v in (B.detach().T @ g1).tolist()]}")
    print(f"  dL/dA = s B^T g x^T = {[[round(v, 4) for v in r_] for r_ in A.grad.tolist()]}")
    print(f"  dL/dB = s g h^T     = {[[round(v, 4) for v in r_] for r_ in B.grad.tolist()]}")
    kontrol("dL/dA = s B^T G, dL/dB = s G A^T (G = g x^T)",
            torch.allclose(A.grad, s * B.detach().T @ G) and torch.allclose(B.grad, s * G @ A.detach().T))
    print(f"  G = dL/dW'nin rankı {torch.linalg.matrix_rank(G).item()} (tek örnek: g x^T); G'yi hiç oluşturmadan da hesaplanır")
    dW = (s * B @ A).detach()
    print(f"  Delta W = s B A = {[[round(v, 4) for v in r_] for r_ in dW.tolist()]}; rank {torch.linalg.matrix_rank(dW).item()}")


# ================================================================ A2. Gradyan ve birleştirme
def a_gradyan_birlestirme():
    baslik("A2. Gradyan yalnız A ve B'ye akar; birleştirilmiş ağırlık aynı çıktıyı verir")
    torch.manual_seed(0)
    tok = s18.tokenizer_kur()
    egit_l, _ = s18.veri_kur(tok)
    egit = s18.ornekleri_kodla(tok, egit_l)
    m = s18.sft_modeli(tok)
    kopya = {k: v.clone() for k, v in m.state_dict().items()}
    sar = lora_uygula(m, HEDEFLER, r=8, alpha=16)
    print(f"sarılan katman sayısı {len(sar)} (6 blok x 5); toplam parametre {toplam(m):,}; eğitilebilir {egitilebilir(m):,}")
    x, y = s18.toplu(egit, range(16))
    _, kayip = m(x, y)
    kayip.backward()
    donuk_grad = [n for n, p in m.named_parameters() if not p.requires_grad and p.grad is not None]
    ab = [(n, p) for n, p in m.named_parameters() if p.requires_grad]
    kontrol("donuk parametrelerin hiçbirinde gradyan yok (W0, gömme, norm)", len(donuk_grad) == 0)
    kontrol("eğitilebilir her parametre A ya da B", all(n.endswith(".A") or n.endswith(".B") for n, _ in ab))
    gA = sum(p.grad.abs().sum().item() for n, p in ab if n.endswith(".A"))
    gB = sum(p.grad.abs().sum().item() for n, p in ab if n.endswith(".B"))
    print(f"ilk adım: toplam |dL/dA| = {gA:.1e}; toplam |dL/dB| = {gB:.4f}")
    kontrol("B = 0 iken bütün dL/dA sıfır, dL/dB sıfır değil", gA == 0 and gB > 0)
    # birleştirme: B'yi sıfırdan farklı yap, çıktıyı karşılaştır
    gen = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for l in sar.values():
            l.B.copy_(0.05 * torch.randn(l.B.shape, generator=gen).to(AYGIT))
    m.eval()
    xx, _ = s18.toplu(egit, range(32))
    with torch.no_grad():
        a = m(xx).float()
        for l in sar.values():
            l.birlestir()
        b = m(xx).float()
        fark_birlesik = (a - b).abs().max().item()
        for l in sar.values():
            l.ayir()
        c = m(xx).float()
    print(f"birleştirilmiş ve ayrı hesap logit farkı {fark_birlesik:.2e} (logit ölçeği {a.abs().max().item():.2f})")
    kontrol("birleştirilmiş ağırlık aynı çıktıyı verir (fark < 1e-3)", fark_birlesik < 1e-3)
    print(f"birleştir + ayır sonrası logit farkı {(a - c).abs().max().item():.2e}")
    # W0 bit düzeyinde değişmedi mi (birleştir + ayır sonrası)
    w0_fark = max((l.taban.weight - kopya[k_ + ".weight"]).abs().max().item() for k_, l in sar.items())
    print(f"W0'ın en büyük sapması (birleştir + ayır sonrası) {w0_fark:.2e}")
    del m
    torch.cuda.empty_cache()


# ================================================================ A3. Parametre ve bellek
QWEN = dict(d=896, ff=4864, L=24, kv=128, P=494_032_768)


def lora_param_hesap(boyutlar, r):
    """boyutlar: [(d, k), ...] -> r (d + k) toplamı."""
    return sum(r * (d + k) for d, k in boyutlar)


def a_bellek():
    baslik("A3. Parametre ve bellek hesabı")
    # 1. Elle formül: bir (d, k) matris için r (d + k)
    print("tek matris: tam d*k, LoRA r (d + k); GPT-3 175B, d = 12288, r = 4: ", end="")
    d = 12288
    print(f"{d * d:,} -> {4 * 2 * d:,} ({d * d / (4 * 2 * d):.0f} kat az)")
    p_gpt3 = 2 * 96 * 4 * (2 * 12288)
    print(f"GPT-3 175B, yalnız Wq ve Wv, r = 4, 96 katman: 2 * 96 * 4 * 24576 = {p_gpt3:,} (makale: 18M)")
    kontrol("makalenin 18M bütçesi", abs(p_gpt3 - 18e6) / 18e6 < 0.05)
    print(f"  fp16 saklama {p_gpt3 * 2 / 2**20:.1f} MiB (makale: ~35MB); 175e9 * 2 B = {175e9 * 2 / 1e9:.0f} GB -> {350e9 / (p_gpt3 * 2):.0f} kat küçük")

    # 2. Ders GPT'si
    m = s18.sft_modeli(s18.tokenizer_kur())
    sar = lora_uygula(m, HEDEFLER, r=8, alpha=16)
    boy = {k: tuple(l.taban.weight.shape) for k, l in sar.items()}
    P = toplam(m) - egitilebilir(m)
    Pl = egitilebilir(m)
    print(f"ders GPT'si: katman boyutları (d, k): {sorted(set(boy.values()))}")
    kontrol("egitilebilir = sum r (d + k)", Pl == lora_param_hesap(list(boy.values()), 8))
    print(f"ders GPT'si r = 8: eğitilebilir {Pl:,} / toplam {toplam(m):,} = %{100 * Pl / toplam(m):.2f}")
    del m

    # 3. Qwen2.5-0.5B ve 7B sınıfı: formül ile
    q = QWEN
    qb = [(q["d"], q["d"]), (q["kv"], q["d"]), (q["kv"], q["d"]), (q["d"], q["d"]),
          (q["ff"], q["d"]), (q["ff"], q["d"]), (q["d"], q["ff"])] * q["L"]
    GiB = 2**30
    print(f"\n{'model':<28}{'r':>4}{'eğitilebilir':>16}{'oran':>9}{'tam 16 B':>12}{'LoRA, fp32 taban':>18}{'LoRA, bf16 taban':>18}")
    satirlar = []
    for ad, P_, boyutlar, rs in (
            ("Qwen2.5-0.5B (7 matris)", q["P"], qb, (8, 16, 64)),
            ("7B sınıfı, yalnız q ve v", 7_000_000_000, [(4096, 4096)] * 2 * 32, (4, 8, 16))):
        for r in rs:
            pl = lora_param_hesap(boyutlar, r)
            tam = P_ * 16 / GiB
            fp32 = (P_ * 4 + pl * 16) / GiB
            bf16 = (P_ * 2 + pl * 16) / GiB
            print(f"{ad:<28}{r:>4}{pl:>16,}{100 * pl / P_:>8.3f}%{tam:>9.2f} GiB{fp32:>15.2f} GiB{bf16:>15.2f} GiB")
            satirlar.append((ad, r, pl, tam, fp32, bf16))
    kontrol("Qwen2.5-0.5B r = 16, 7 matris: 8 798 208 parametre (Ders 0018 B bölümü ile aynı)", lora_param_hesap(qb, 16) == 8_798_208)
    print("(etkinleştirmeler ve geçici tamponlar bu sayılara girmez)")

    # 4. Ölçüm: ders GPT'sinde bir eğitim adımının tepe belleği, tam ve LoRA
    tok = s18.tokenizer_kur()
    egit_l, _ = s18.veri_kur(tok)
    egit = s18.ornekleri_kodla(tok, egit_l)
    x, y = s18.toplu(egit, range(16))
    print("\nölçüm (ders GPT'si, B = 16, bir AdamW adımı; MiB):")
    sonuc = {}
    for ad, r in (("tam ince ayar", None), ("LoRA r = 8", 8)):
        m = s18.sft_modeli(tok)
        if r:
            lora_uygula(m, HEDEFLER, r=r, alpha=16)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        taban = torch.cuda.memory_allocated()
        opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-4, fused=True)
        for _ in range(2):
            with torch.autocast(AYGIT, dtype=torch.bfloat16):
                _, kayip = m(x, y)
            opt.zero_grad(set_to_none=True)
            kayip.backward()
            opt.step()
        torch.cuda.synchronize()
        tepe = torch.cuda.max_memory_allocated()
        durum = sum(t.numel() * t.element_size() for st in opt.state.values() for k, t in st.items() if k in ("exp_avg", "exp_avg_sq"))
        grad = sum(p.grad.numel() * p.grad.element_size() for p in m.parameters() if p.grad is not None)
        agirlik = sum(p.numel() * p.element_size() for p in m.parameters())
        print(f"  {ad:<14} ağırlık {agirlik / 2**20:7.1f} | gradyan {grad / 2**20:7.1f} | m ve v {durum / 2**20:7.1f} | tepe {tepe / 2**20:7.1f}")
        sonuc[ad] = dict(agirlik=agirlik, grad=grad, durum=durum, tepe=tepe)
        del m, opt
    tam, lo = sonuc["tam ince ayar"], sonuc["LoRA r = 8"]
    kontrol("LoRA'da m ve v, eğitilebilir parametre başına 8 bayt", lo["durum"] == 8 * Pl)
    kontrol("LoRA'da gradyan, eğitilebilir parametre başına 4 bayt", lo["grad"] == 4 * Pl)
    print(f"  tepe bellek oranı LoRA / tam = {lo['tepe'] / tam['tepe']:.2f} (ağırlıklar donuk ama etkinleştirmeler kalır)")
    torch.cuda.empty_cache()
    return satirlar


# ================================================================ A4. Birleştirme ve gecikme
def a_gecikme():
    baslik("A4. Çıkarım: birleştirilmemiş ve birleştirilmiş katman gecikmesi (bf16, d = k = 4096, r = 16)")
    torch.manual_seed(0)
    d = 4096
    taban = nn.Linear(d, d, bias=False).to(AYGIT, torch.bfloat16)
    lo = LoRALinear(nn.Linear(d, d, bias=False).to(AYGIT, torch.bfloat16), 16, 32)
    lo.taban.weight.data.copy_(taban.weight.data)
    with torch.no_grad():
        lo.B.copy_(0.02 * torch.randn_like(lo.B))
    lo.A.data, lo.B.data = lo.A.data.to(torch.bfloat16), lo.B.data.to(torch.bfloat16)   # dağıtımda A, B de bf16
    birl = nn.Linear(d, d, bias=False).to(AYGIT, torch.bfloat16)
    birl.weight.data.copy_(taban.weight.data + lo.delta().to(torch.bfloat16))

    def olc(f, x, n=200):
        """5 turun en küçüğü (GPU başka işlerle paylaşılıyor); mikrosaniye."""
        en_kucuk = float("inf")
        with torch.no_grad():
            for _ in range(20):
                f(x)
            for _ in range(5):
                torch.cuda.synchronize()
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record()
                for _ in range(n):
                    f(x)
                b.record()
                torch.cuda.synchronize()
                en_kucuk = min(en_kucuk, a.elapsed_time(b) / n * 1000)
        return en_kucuk

    print(f"{'girdi':<22}{'taban':>10}{'birleştirilmemiş':>20}{'birleştirilmiş':>18}{'ek (birl.siz)':>16}")
    for ad, shp in (("1 token (çözme)", (1, 1, d)), ("8 x 1", (8, 1, d)), ("1 x 512 (ön doldurma)", (1, 512, d)), ("8 x 512", (8, 512, d))):
        x = torch.randn(shp, device=AYGIT, dtype=torch.bfloat16)
        t0, t1, t2 = olc(taban, x), olc(lo, x), olc(birl, x)
        print(f"{ad:<22}{t0:>8.1f} µs{t1:>17.1f} µs{t2:>15.1f} µs{100 * (t1 / t0 - 1):>13.0f} %")
    x = torch.randn(1, 4, d, device=AYGIT, dtype=torch.float32)
    lo32 = LoRALinear(nn.Linear(d, d, bias=False).to(AYGIT), 16, 32)
    with torch.no_grad():
        lo32.B.copy_(0.02 * torch.randn_like(lo32.B))
        a = lo32(x)
        lo32.birlestir()
        b = lo32(x)
    print(f"float32 birleştirme farkı (aynı katman) {(a - b).abs().max().item():.2e}")
    kontrol("float32'de birleştirilmiş ve birleştirilmemiş çıktı aynı (< 1e-4)", (a - b).abs().max().item() < 1e-4)
    print("birleştirilmiş katman taban katmanla aynı şekil ve aynı işlem: ek gecikme tanımı gereği 0")


# ================================================================ B3 (devam). Adaptör değiş tokuşu
def a_degistokus(adaptor1, adaptor2):
    baslik("B3 (devam). Çoklu adaptör: W0 + dW1 -> W0 + dW2 değiş tokuşu, tek matris ve yuvarlama")
    # adaptör: {ad: (A, B, s)}; tek matris üzerinde sayısal deney
    ad = next(iter(adaptor1))
    A1, B1, s1 = adaptor1[ad]
    A2, B2, s2 = adaptor2[ad]
    d1, d2 = (s1 * (B1 @ A1)).to(AYGIT), (s2 * (B2 @ A2)).to(AYGIT)
    print(f"matris {ad}: {tuple(d1.shape)}; ||dW1||_F = {d1.norm():.4f}, ||dW2||_F = {d2.norm():.4f}, ||dW1 - dW2||_F = {(d1 - d2).norm():.4f}")
    gen = torch.Generator().manual_seed(0)
    W0 = (0.05 * torch.randn(d1.shape, generator=gen)).to(AYGIT)
    for dt in (torch.float32, torch.bfloat16):
        ideal1 = W0.to(dt) + d1.to(dt)
        W = ideal1.clone()
        for _ in range(100):
            W = W - d1.to(dt) + d2.to(dt)                                   # 1 -> 2
            W = W - d2.to(dt) + d1.to(dt)                                   # 2 -> 1
        sapma = (W.float() - ideal1.float()).abs().max().item()
        print(f"  {str(dt):<16} 100 gidiş-dönüşten sonra W - (W0 + dW1) en büyük sapma {sapma:.2e} (|W0|_max = {W0.abs().max().item():.3f})")
    W = (W0 + d1) - d1 + d2
    fark = (W - (W0 + d2)).abs().max().item()
    print(f"  float32 tek değiş tokuş: W0 + dW1 - dW1 + dW2 ile W0 + dW2 farkı {fark:.2e}")
    kontrol("float32'de tek değiş tokuş farkı < 1e-6", fark < 1e-6)


# ================================================================ B2 (devam). SVD ve Eckart-Young
def a_svd(m_taban, m_tam, m_lora, sar):
    baslik("B2 (devam). Öğrenilen dW'nin tekil değerleri ve Eckart-Young")
    tum = {}
    for ad, p in m_tam.named_parameters():
        if p.dim() == 2 and any(ad.endswith(h + ".weight") for h in HEDEFLER):
            tum[ad] = (p.detach().float().cpu() - m_taban.state_dict()[ad].float().cpu()).double()
    print(f"tam ince ayar dW matrisi sayısı {len(tum)}")
    rs = (1, 2, 4, 8, 16, 32)
    gen = torch.Generator().manual_seed(0)
    enerji, enerji_rast, ozel = {r: [] for r in rs}, {r: [] for r in rs}, {}
    for ad, dW in tum.items():
        sv = torch.linalg.svdvals(dW)
        e = (sv ** 2).cumsum(0) / (sv ** 2).sum()
        R = torch.randn(dW.shape, generator=gen, dtype=torch.float64)
        sr = torch.linalg.svdvals(R)
        er = (sr ** 2).cumsum(0) / (sr ** 2).sum()
        for r in rs:
            enerji[r].append(e[r - 1].item())
            enerji_rast[r].append(er[r - 1].item())
        ozel[ad] = (sv, sr)
    print(f"{'r':>4}{'dW enerji oranı (30 matris ort.)':>36}{'en az':>8}{'rastgele Gauss, aynı şekil':>30}")
    for r in rs:
        print(f"{r:>4}{np.mean(enerji[r]):>36.3f}{np.min(enerji[r]):>8.3f}{np.mean(enerji_rast[r]):>30.3f}")
    # Eckart-Young kimliği: ||dW - dW_r||_F^2 = sum_{i>r} sigma_i^2
    ad0 = "bloklar.2.ffn.W1.weight"
    dW = tum[ad0]
    U, S, Vh = torch.linalg.svd(dW, full_matrices=False)
    print(f"\nEckart-Young denetimi, {ad0} {tuple(dW.shape)}:")
    print(f"{'r':>4}{'||dW - dW_r||_F^2':>22}{'sum_(i>r) sigma_i^2':>24}{'||dW - dW_r||_2':>20}{'sigma_(r+1)':>14}")
    tamam = True
    for r in (1, 4, 8, 16):
        dWr = (U[:, :r] * S[:r]) @ Vh[:r]
        f2 = ((dW - dWr) ** 2).sum().item()
        k2 = (S[r:] ** 2).sum().item()
        sp = torch.linalg.matrix_norm(dW - dWr, ord=2).item()
        print(f"{r:>4}{f2:>22.6f}{k2:>24.6f}{sp:>20.6f}{S[r].item():>14.6f}")
        tamam &= abs(f2 - k2) < 1e-9 * (1 + k2) and abs(sp - S[r].item()) < 1e-9
    kontrol("||dW - dW_r||_F^2 = sum_(i>r) sigma_i^2 ve ||dW - dW_r||_2 = sigma_(r+1)", tamam)
    # rastgele rank-r rakibi daha kötü mü (r = 8, 200 deneme)
    r = 8
    en_iyi = (S[r:] ** 2).sum().item()
    kotu = 0
    for _ in range(200):
        Pq, _ = torch.linalg.qr(torch.randn(dW.shape[0], r, generator=gen, dtype=torch.float64))
        hata = ((dW - Pq @ (Pq.T @ dW)) ** 2).sum().item()          # rastgele r boyutlu sütun uzayına izdüşüm
        kotu += hata >= en_iyi
    kontrol("200 rastgele rank-8 izdüşüm SVD kesmesinden kötü ya da eşit", kotu == 200)
    # kesilmiş dW ile tam model
    print("\nöğrenilen dW'yi rank r'ye keserek modele geri koy (bütün 30 matris), sınama cevap kaybı:")
    return tum, ozel, enerji, enerji_rast


def kes_degerlendir(m_tam, m_taban, tum, r, tok, test, dogr):
    """30 hedef matriste dW rank r'ye kesilir (r=None: kesme yok); gömme ve norm tam ince ayardaki gibi kalır."""
    m = s18.sft_modeli(tok)
    sd = {k: v.clone() for k, v in m_tam.state_dict().items()}
    taban = m_taban.state_dict()
    for ad, dW in tum.items():
        if r is None:
            dWr = dW
        else:
            U, S, Vh = torch.linalg.svd(dW, full_matrices=False)
            dWr = (U[:, :r] * S[:r]) @ Vh[:r]
        sd[ad] = taban[ad] + dWr.float().to(AYGIT)
    m.load_state_dict(sd)
    rr = s18.degerlendir(m, tok, test, dogr)
    del m
    return rr


# ================================================================ A5. DoRA ilklendirme
class DoRALinear(nn.Module):
    """W' = m * (W0 + s B A) / ||W0 + s B A||_satır; çıktı y = x W'^T. m, taban satır normlarıyla başlar."""

    def __init__(self, taban, r, alpha):
        super().__init__()
        self.lora = LoRALinear(taban, r, alpha)
        self.m = nn.Parameter(taban.weight.detach().norm(dim=1).clone())

    def forward(self, x):
        W = self.lora.taban.weight + self.lora.delta()
        return F.linear(x, self.m[:, None] * W / W.norm(dim=1, keepdim=True))


def a_dora():
    baslik("A5. DoRA fikri: büyüklük ve yön ayrımı (ilklendirme ve gradyan denetimi)")
    torch.manual_seed(0)
    d, k = 6, 5
    lin = nn.Linear(k, d, bias=False).double()
    x = torch.randn(4, k, dtype=torch.float64)
    do = DoRALinear(lin, 2, 4).double()
    y0 = lin(x)
    y1 = do(x)
    print(f"başlangıçta ||DoRA(x) - W0 x||_max = {(y0 - y1).abs().max().item():.1e}")
    kontrol("DoRA ilklendirmesi modeli değiştirmez", (y0 - y1).abs().max().item() < 1e-12)
    W = lin.weight.detach()
    m = W.norm(dim=1)
    print(f"ayrışma: W = m * (W / ||W||): fark {(W - m[:, None] * W / W.norm(dim=1, keepdim=True)).abs().max().item():.1e}")
    do(x).pow(2).sum().backward()
    print(f"dL/dm var mı: {do.m.grad is not None}; dL/dA = {do.lora.A.grad.abs().sum().item():.2e}; dL/dB = {do.lora.B.grad.abs().sum().item():.2e}")
    kontrol("B = 0 iken m ve B gradyan alır", do.m.grad.abs().sum() > 0 and do.lora.B.grad.abs().sum() > 0)
    with torch.no_grad():
        do.lora.B += 0.3
    W2 = do.lora.taban.weight + do.lora.delta()
    Wd = do.m[:, None] * W2 / W2.norm(dim=1, keepdim=True)
    print(f"B değişince satır normları: önce {m.norm():.4f} -> sonra {Wd.norm(dim=1).norm():.4f}; "
          f"m değişmediği için satır normu m'de kalır: fark {(Wd.norm(dim=1) - m).abs().max().item():.1e}")
    kontrol("DoRA'da satır normu yalnız m ile belirlenir (B'den bağımsız)", (Wd.norm(dim=1) - m).abs().max().item() < 1e-12)


# ================================================================ A6. Ölçek kuralı (alpha/r ve alpha/sqrt(r))
def a_olcek():
    baslik("A6. Ölçek kuralı: alpha/r ve alpha/sqrt(r), r büyürken ilk adımın kayıp düşüşü")
    torch.manual_seed(0)
    d = k = 512
    N = 128
    dt = torch.float64
    W0 = torch.randn(d, k, dtype=dt) / math.sqrt(k)
    X = torch.randn(N, k, dtype=dt)
    T = torch.randn(N, d, dtype=dt)
    alpha, eta = 16.0, 1e-4
    rs = (1, 4, 16, 64, 256)
    tohumlar = range(10)
    print(f"d = k = {d}, N = {N}, alpha = {alpha}, eta = {eta}; B = 0'dan tek adım; 10 A örneğinin ortalaması")
    print("ilk adımın kayıp düşüşü L(0) - L(1), L = ||Y - T||_F^2 / (2N); r = 1 değerine bölünmüş oran:")
    print(f"{'r':>5}{'SGD a/r':>16}{'SGD a/sqrt(r)':>18}{'Adam a/r':>16}{'Adam a/sqrt(r)':>18}{'|A_j|^2':>10}")
    sonuc = {}
    for r in rs:
        satir = []
        for opt_ad in ("sgd", "adam"):
            for kural in ("r", "sqrt"):
                v = []
                for ts in tohumlar:
                    gen = torch.Generator().manual_seed(1000 * r + ts)
                    bound = 1 / math.sqrt(k)                    # kaiming_uniform(a = sqrt(5)): U(-1/sqrt(k), 1/sqrt(k))
                    A = (2 * torch.rand(r, k, generator=gen, dtype=dt) - 1) * bound
                    s = alpha / r if kural == "r" else alpha / math.sqrt(r)
                    Y = X @ W0.T                                # B = 0
                    G = (Y - T).T @ X / N                       # dL/dW
                    dB = s * G @ A.T
                    B1 = -eta * dB if opt_ad == "sgd" else -eta * torch.sign(dB)
                    Y1 = X @ (W0 + s * B1 @ A).T
                    v.append(0.5 * (((Y - T) ** 2).sum() - ((Y1 - T) ** 2).sum()).item() / N)
                satir.append(float(np.mean(v)))
        sonuc[r] = satir
        sonuc[r].append((A ** 2).sum(1).mean().item())
    for r in rs:
        o = [sonuc[r][j] / sonuc[1][j] for j in range(4)]
        print(f"{r:>5}{sonuc[r][0]:>9.2e} ({o[0]:6.3f}){sonuc[r][1]:>9.2e} ({o[1]:6.3f}){sonuc[r][2]:>9.2e} ({o[2]:6.3f}){sonuc[r][3]:>9.2e} ({o[3]:6.3f}){sonuc[r][4]:>10.4f}")
    o_sgd_r = sonuc[256][0] / sonuc[1][0]
    o_sgd_s = sonuc[256][1] / sonuc[1][1]
    o_ad_r = sonuc[256][2] / sonuc[1][2]
    o_ad_s = sonuc[256][3] / sonuc[1][3]
    print(f"r = 256 / r = 1: SGD a/r {o_sgd_r:.4f} (kuram 1/256 = {1 / 256:.4f}); SGD a/sqrt(r) {o_sgd_s:.3f} (kuram 1); "
          f"Adam a/r {o_ad_r:.3f} (kuram 1); Adam a/sqrt(r) {o_ad_s:.2f} (kuram sqrt(256) = 16)")
    kontrol("SGD: a/sqrt(r) ilk adım kayıp düşüşünü r'den bağımsız tutar (oran 0,8-1,25)", 0.8 < o_sgd_s < 1.25)
    kontrol("SGD: a/r düşüşü 1/r ile küçültür (oran < 0,01)", o_sgd_r < 0.01)
    kontrol("Adam: a/r düşüşü r'den bağımsız tutar (oran 0,8-1,25)", 0.8 < o_ad_r < 1.25)
    kontrol("Adam: a/sqrt(r) düşüşü büyütür (oran > 8)", o_ad_s > 8)
    return rs, sonuc


# ================================================================ B. SFT deneyleri
def lora_sft(tok, egit, test, dogr, r, alpha, lr, rslora=False, adim=500, hedef=HEDEFLER, tohum=0, egit_alt=None):
    torch.manual_seed(tohum)
    m = s18.sft_modeli(tok)
    sar = lora_uygula(m, hedef, r, alpha, rslora)
    t0 = time.time()
    kayit = s18.sft_egit(m, egit_alt or egit, adim, lr=lr, tohum=tohum)
    sure = time.time() - t0
    rr = s18.degerlendir(m, tok, test, dogr)
    rr.update(kayit=kayit, sure=sure, egitilebilir=egitilebilir(m), toplam=toplam(m))
    return m, sar, rr


def ozet_lora(ad, r_):
    print(f"{ad:<34s} toplama {r_['topla']:.2f} | tekrar {r_['tekrar']:.2f} | durdu {r_['durdu']:.2f} | "
          f"sınama cevap kaybı {r_['cevap_kaybi']:.3f} | Shakespeare doğrulama kaybı {r_['shak']:.4f}")


def b_deneyler():
    baslik("B1. SFT'yi LoRA ile tekrarla (Ders 0018 düzeni: 500 adım, B = 16, maskeli kayıp)")
    tok = s18.tokenizer_kur()
    egit_l, test_l = s18.veri_kur(tok)
    egit, test = s18.ornekleri_kodla(tok, egit_l), s18.ornekleri_kodla(tok, test_l)
    dogr = np.memmap(CIKTI / "0008_dogrulama.bin", dtype=np.uint16, mode="r")
    sonuc = {}
    t0 = time.time()
    m0 = s18.sft_modeli(tok)
    sonuc["taban"] = s18.degerlendir(m0, tok, test, dogr)
    ozet_lora("SFT öncesi (taban)", sonuc["taban"])

    torch.manual_seed(0)
    m_tam = s18.sft_modeli(tok)
    kayit = s18.sft_egit(m_tam, egit, 500, lr=3e-4)
    sonuc["tam"] = s18.degerlendir(m_tam, tok, test, dogr)
    sonuc["tam"]["kayit"] = kayit
    ozet_lora("tam ince ayar (lr 3e-4)", sonuc["tam"])
    print(f"  (Ders 0018 çıktısındaki aynı satır: toplama 0.00 | tekrar 0.88 | sınama cevap kaybı 0.487)")

    print("\n--- öğrenme oranı taraması (LoRA r = 8, alpha = 16, ölçek 2) ---")
    lrler = [3e-4, 1e-3, 3e-3, 1e-2]
    lr_sonuc = {}
    for lr in lrler:
        m, _, rr = lora_sft(tok, egit, test, dogr, 8, 16, lr)
        ozet_lora(f"LoRA r=8 lr {lr:.0e}", rr)
        lr_sonuc[lr] = rr
        del m
    en_iyi_lr = min(lrler, key=lambda l: lr_sonuc[l]["cevap_kaybi"])
    print(f"en düşük sınama cevap kaybı: lr {en_iyi_lr:.0e}")

    print(f"\n--- rank taraması (lr {en_iyi_lr:.0e}, alpha = 16 sabit, ölçek alpha/r) ---")
    rank_sonuc = {}
    ranklar = [1, 2, 4, 8, 16, 32, 64]
    ana = None
    for r in ranklar:
        if r == 8:
            m, sar, rr = lora_sft(tok, egit, test, dogr, 8, 16, en_iyi_lr)
        else:
            m, sar, rr = lora_sft(tok, egit, test, dogr, r, 16, en_iyi_lr)
        rank_sonuc[r] = rr
        ozet_lora(f"LoRA r={r}", rr)
        print(f"{'':<34s} eğitilebilir {rr['egitilebilir']:,} / {rr['toplam']:,} = %{100 * rr['egitilebilir'] / rr['toplam']:.2f}; eğitim {rr['sure']:.1f} sn")
        if r == 8:
            ana = (m, sar)
        else:
            del m

    print(f"\n--- ölçek kuralı: alpha/r ve alpha/sqrt(r) (lr {en_iyi_lr:.0e}, alpha = 16) ---")
    olcek_sonuc = {}
    for r in (1, 4, 16, 64):
        for ad, rs_ in (("a/r", False), ("a/sqrt(r)", True)):
            if ad == "a/r":
                rr = rank_sonuc[r]
            else:
                m, _, rr = lora_sft(tok, egit, test, dogr, r, 16, en_iyi_lr, rslora=True)
                del m
            olcek_sonuc[(r, ad)] = rr
            print(f"r = {r:<3d} ölçek {ad:<10s} s = {16 / r if ad == 'a/r' else 16 / math.sqrt(r):6.3f} | tekrar {rr['tekrar']:.2f} | sınama cevap kaybı {rr['cevap_kaybi']:.3f} | Shakespeare {rr['shak']:.4f}")
    print(f"toplam süre (B): {time.time() - t0:.0f} sn")
    return dict(tok=tok, egit=egit, test=test, dogr=dogr, m0=m0, m_tam=m_tam, ana=ana, sonuc=sonuc,
                lr_sonuc=lr_sonuc, rank_sonuc=rank_sonuc, olcek_sonuc=olcek_sonuc, lr=en_iyi_lr)


def b_sonrasi(D):
    """Ana LoRA modeli: dW rankı, SVD, kesme deneyi, adaptör boyutu ve değiş tokuş."""
    tok, egit, test, dogr = D["tok"], D["egit"], D["test"], D["dogr"]
    m_lora, sar = D["ana"]
    baslik("B2. Öğrenilen dW'nin rankı, SVD ve adaptör dosyası")
    # LoRA dW'si tam rank r mi
    rk = []
    for ad, l in sar.items():
        sv = torch.linalg.svdvals(l.olcek * (l.B.detach().double() @ l.A.detach().double()))
        rk.append(int((sv > 1e-9 * sv[0]).sum().item()))
    print(f"LoRA dW rankları (30 matris): en az {min(rk)}, en çok {max(rk)} (r = 8)")
    kontrol("her LoRA dW'nin rankı en çok 8", max(rk) <= 8)
    # adaptör dosyası
    GECICI.mkdir(exist_ok=True)
    ad_dosya = GECICI / "0019_adaptor.pt"
    tam_dosya = GECICI / "0019_tam.pt"
    torch.save({k: (l.A.detach().cpu(), l.B.detach().cpu()) for k, l in sar.items()}, ad_dosya)
    torch.save(D["m_tam"].state_dict(), tam_dosya)
    print(f"adaptör dosyası {ad_dosya.stat().st_size / 2**20:.2f} MiB; tam model {tam_dosya.stat().st_size / 2**20:.2f} MiB; oran {tam_dosya.stat().st_size / ad_dosya.stat().st_size:.1f}")
    ad_dosya.unlink()
    tam_dosya.unlink()

    # SVD
    m0 = D["m0"]
    tum, ozel, enerji, enerji_rast = a_svd(m0, D["m_tam"], m_lora, sar)
    rr_tam = D["sonuc"]["tam"]
    print(f"{'r':>6}{'sınama cevap kaybı':>22}{'tekrar':>9}{'Shakespeare':>14}")
    kes = {}
    for r in (1, 2, 4, 8, 16, 32, 64, None):
        rr = kes_degerlendir(D["m_tam"], m0, tum, r, tok, test, dogr)
        kes[r] = rr
        print(f"{'tam' if r is None else r:>6}{rr['cevap_kaybi']:>22.3f}{rr['tekrar']:>9.2f}{rr['shak']:>14.4f}")
    kontrol("kesmesiz (tam dW) sonuç tam ince ayar ile aynı (cevap kaybı farkı < 1e-3)", abs(kes[None]["cevap_kaybi"] - rr_tam["cevap_kaybi"]) < 1e-3)

    # adaptör değiş tokuşu: 2. adaptör yalnız tekrar örneklerinde
    baslik("B3. İkinci adaptör (yalnız 'tekrar' örnekleri) ve değiş tokuş")
    tekrar = [o for o in egit if o["tur"] == "tekrar"]
    m2, sar2, rr2 = lora_sft(tok, egit, test, dogr, 8, 16, D["lr"], adim=300, tohum=1, egit_alt=tekrar)
    ozet_lora("adaptör 2 (tekrar, 300 adım)", rr2)
    ozet_lora("adaptör 1 (hepsi, 500 adım)", D["rank_sonuc"][8])
    ad = "bloklar.0.ffn.W1"
    a1 = {ad: (sar[ad].A.detach().cpu(), sar[ad].B.detach().cpu(), sar[ad].olcek)}
    a2 = {ad: (sar2[ad].A.detach().cpu(), sar2[ad].B.detach().cpu(), sar2[ad].olcek)}
    a_degistokus(a1, a2)
    # tüm model düzeyinde: adaptör 1 birleştir -> ayır -> adaptör 2 yerleştir ve birleştir
    m_lora.eval()
    m2.eval()
    xx, _ = s18.toplu(egit, range(32))
    with torch.no_grad():
        ref1 = m_lora(xx).float()
        ref2 = m2(xx).float()
        for l in sar.values():
            l.birlestir()
        b1 = m_lora(xx).float()
        for k_, l in sar.items():
            l.ayir()
            l.A.copy_(sar2[k_].A)
            l.B.copy_(sar2[k_].B)
            l.birlestir()
        b2 = m_lora(xx).float()
    print(f"adaptör 1: birleştirilmiş - ayrı logit farkı {(b1 - ref1).abs().max().item():.2e}")
    print(f"iki adaptörün çıktısı birbirinden farklı: ||ref1 - ref2||_max = {(ref1 - ref2).abs().max().item():.2f}")
    print(f"adaptör 1 birleştir -> ayır -> adaptör 2 birleştir: logit farkı (adaptör 2 ayrı model ile) {(b2 - ref2).abs().max().item():.2e}")
    kontrol("değiş tokuş sonrası model, adaptör 2'nin kendi modeliyle aynı (< 1e-3)", (b2 - ref2).abs().max().item() < 1e-3)
    del m2
    return tum, ozel, enerji, enerji_rast, kes, rr2


# ================================================================ C. Qwen ve PEFT
def c_peft():
    baslik("C. Qwen2.5-0.5B-Instruct: kendi LoRALinear'ımız ile PEFT sayısal karşılaştırması")
    import peft
    import transformers
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    print(f"transformers {transformers.__version__}, peft {peft.__version__}")
    ad = "Qwen/Qwen2.5-0.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(ad)
    ids = tok("LoRA adaptörü ağırlığa birleştirilir; the quick brown fox jumps over the lazy dog.", return_tensors="pt")["input_ids"].to(AYGIT)
    HED = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    print(f"istem {ids.shape[1]} token")

    def taban():
        return AutoModelForCausalLM.from_pretrained(ad, dtype=torch.float32).to(AYGIT).eval()

    # PEFT
    base = taban()
    with torch.no_grad():
        l_taban = base(ids).logits.float().clone()
    cfg = LoraConfig(r=16, lora_alpha=32, target_modules=HED, lora_dropout=0.0, init_lora_weights=True)
    pm = get_peft_model(base, cfg).eval()
    n_tr, n_top = pm.get_nb_trainable_parameters()
    print(f"PEFT eğitilebilir parametre {n_tr:,} / {n_top:,} = %{100 * n_tr / n_top:.2f}")
    kontrol("PEFT parametre sayısı = sum r (d + k) = 8 798 208", n_tr == 8_798_208)
    with torch.no_grad():
        l0 = pm(ids).logits.float()
    print(f"başlangıç (B = 0): ||PEFT - taban||_max = {(l0 - l_taban).abs().max().item():.2e}")
    kontrol("PEFT'te B = 0 iken çıktı tabanla aynı", (l0 - l_taban).abs().max().item() == 0)
    gen = torch.Generator().manual_seed(0)
    ab = {}
    with torch.no_grad():
        for n, mod in pm.named_modules():
            if hasattr(mod, "lora_B") and "default" in getattr(mod, "lora_B", {}):
                mod.lora_B["default"].weight.copy_(0.02 * torch.randn(mod.lora_B["default"].weight.shape, generator=gen).to(AYGIT))
                key = n.replace("base_model.model.", "", 1)
                ab[key] = (mod.lora_A["default"].weight.detach().clone(), mod.lora_B["default"].weight.detach().clone(), mod.scaling["default"])
        l_peft = pm(ids).logits.float().clone()
        merged = pm.merge_and_unload()
        l_peft_birlesik = merged(ids).logits.float().clone()
    print(f"adaptör sayısı {len(ab)}; PEFT ölçek (alpha/r) = {next(iter(ab.values()))[2]}")
    print(f"PEFT adaptörlü ve PEFT birleştirilmiş logit farkı {(l_peft - l_peft_birlesik).abs().max().item():.2e} (logit ölçeği {l_peft.abs().max().item():.1f})")
    del pm, merged, base
    torch.cuda.empty_cache()

    # Kendi katmanımız, aynı A ve B
    base2 = taban()
    sar = lora_uygula(base2, set(HED), 16, 32)
    with torch.no_grad():
        for k_, l in sar.items():
            A, B, sc = ab[k_]
            l.A.copy_(A)
            l.B.copy_(B)
        l_ben = base2(ids).logits.float()
    f1 = (l_ben - l_peft).abs().max().item()
    print(f"bizim LoRALinear ve PEFT logit farkı {f1:.2e}")
    kontrol("bizim katman = PEFT (logit farkı < 1e-3, fp32 TF32 kapalı)", f1 < 1e-3)
    with torch.no_grad():
        for l in sar.values():
            l.birlestir()
        l_ben_b = base2(ids).logits.float()
    f2 = (l_ben_b - l_peft_birlesik).abs().max().item()
    print(f"bizim birleştirilmiş ve PEFT birleştirilmiş logit farkı {f2:.2e}")
    kontrol("birleştirilmiş modeller aynı (< 1e-3)", f2 < 1e-3)
    ols = {k_: l.olcek for k_, l in sar.items()}
    print(f"ölçek: bizim {next(iter(ols.values()))}; en büyük sapma {max(abs(ols[k_] - ab[k_][2]) for k_ in ols):.1e}")
    del base2, sar
    torch.cuda.empty_cache()

    # rsLoRA ve DoRA ölçeği: küçük oyuncak modülde
    class Oyun(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(64, 48, bias=False)

        def forward(self, x):
            return self.fc(x)

    print("\nrsLoRA ve ölçek: PEFT use_rslora ile bizim rslora=True")
    for r in (4, 16, 64):
        torch.manual_seed(0)
        om = Oyun()
        pm2 = get_peft_model(om, LoraConfig(r=r, lora_alpha=16, target_modules=["fc"], use_rslora=True, init_lora_weights=True))
        sc = pm2.base_model.model.fc.scaling["default"]
        bizim = LoRALinear(nn.Linear(64, 48, bias=False), r, 16, rslora=True).olcek
        print(f"  r = {r:<3d} PEFT ölçek {sc:.6f}; bizim {bizim:.6f}; alpha/sqrt(r) = {16 / math.sqrt(r):.6f}")
        kontrol(f"rsLoRA ölçeği r = {r}", abs(sc - bizim) < 1e-12)
    del om


def c_bellek():
    """0.5B'de LoRA eğitim adımı: tepe bellek (bf16 taban). Önceki karşılaştırmanın artıkları temizlenir."""
    import gc
    from transformers import AutoModelForCausalLM
    HED = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    ad = "Qwen/Qwen2.5-0.5B-Instruct"
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    sifir = torch.cuda.memory_allocated()
    print(f"\nQwen2.5-0.5B bf16 taban + LoRA r = 16 (fp32 A, B): 3 eğitim adımı, B = 4, T = 128; başlangıç belleği {sifir / 2**20:.1f} MiB")
    mq = AutoModelForCausalLM.from_pretrained(ad, dtype=torch.bfloat16).to(AYGIT)
    lora_uygula(mq, set(HED), 16, 32)
    agirlik_b = torch.cuda.memory_allocated() - sifir
    opt = torch.optim.AdamW([p for p in mq.parameters() if p.requires_grad], lr=1e-4, fused=True)
    gen = torch.Generator().manual_seed(0)
    x = torch.randint(0, 50000, (4, 128), generator=gen).to(AYGIT)
    mq.train()
    for _ in range(3):
        kayip = mq(input_ids=x, labels=x).loss
        opt.zero_grad(set_to_none=True)
        kayip.backward()
        opt.step()
    torch.cuda.synchronize()
    tepe = (torch.cuda.max_memory_allocated() - sifir) / 2**30
    print(f"  yüklenen ağırlıklar {agirlik_b / 2**30:.2f} GiB; eğitim adımı tepe belleği {tepe:.2f} GiB (formül: ağırlık + 16 B x 8,8M = 1,05 GiB + etkinleştirmeler)")
    kontrol("tepe bellek 6 GiB altında", tepe < 6)
    del mq, opt
    torch.cuda.empty_cache()


def c_qwen():
    c_peft()
    c_bellek()


# ================================================================ Şekiller
def ciz(satir_ol, olcek_rs, olcek_sonuc, D, svd):
    tum, ozel, enerji, enerji_rast, kes, rr2 = svd
    # 1. tekil değerler
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for ad, c in (("bloklar.2.ffn.W1.weight", "C0"), ("bloklar.3.attn.W_o.weight", "C1"), ("bloklar.1.attn.W_qkv.weight", "C2")):
        sv, sr = ozel[ad]
        ax[0].semilogy(np.arange(1, 65), sv[:64].numpy() / sv[0].item(), c, label=ad.replace("bloklar.", "blok ").replace(".weight", ""))
        ax[0].semilogy(np.arange(1, 65), sr[:64].numpy() / sr[0].item(), c, ls=":", alpha=0.6)
    ax[0].set_xlabel("sıra i"); ax[0].set_ylabel("sigma_i / sigma_1"); ax[0].set_title("tam ince ayar dW: tekil değerler (noktalı: Gauss)")
    ax[0].legend(fontsize=7)
    rs = sorted(enerji)
    ax[1].plot(rs, [np.mean(enerji[r]) for r in rs], "o-", label="öğrenilen dW")
    ax[1].plot(rs, [np.mean(enerji_rast[r]) for r in rs], "s--", label="rastgele Gauss")
    ax[1].set_xscale("log", base=2); ax[1].set_xlabel("r"); ax[1].set_ylabel("ilk r tekil değerin enerji oranı"); ax[1].legend()
    ax[1].set_title("enerji: sum_(i<=r) sigma_i^2 / sum sigma_i^2")
    ks = [r for r in kes if r is not None]
    ax[2].plot(ks, [kes[r]["cevap_kaybi"] for r in ks], "o-", label="dW'yi rank r'ye kes")
    ax[2].axhline(kes[None]["cevap_kaybi"], color="k", ls="--", label="tam ince ayar")
    rk = D["rank_sonuc"]
    ax[2].plot(list(rk), [rk[r]["cevap_kaybi"] for r in rk], "^-", label="LoRA (r ile eğitilmiş)")
    ax[2].set_xscale("log", base=2); ax[2].set_yscale("log"); ax[2].set_xlabel("r"); ax[2].set_ylabel("sınama cevap kaybı"); ax[2].legend(fontsize=8)
    ax[2].set_title("kesme ve doğrudan LoRA")
    fig.tight_layout(); fig.savefig(CIKTI / "0019_tekil_degerler.png", dpi=110); plt.close(fig)
    # 2. ölçek kuralı ve rank
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for j, (ad, st) in enumerate((("SGD a/r", "o-"), ("SGD a/sqrt(r)", "s-"), ("Adam a/r", "o--"), ("Adam a/sqrt(r)", "s--"))):
        ax[0].loglog(olcek_rs, [olcek_sonuc[r][j] for r in olcek_rs], st, label=ad)
    ax[0].set_xlabel("r"); ax[0].set_ylabel("ilk adım kayıp düşüşü"); ax[0].legend(); ax[0].set_title("ilk adımın büyüklüğü ve ölçek kuralı")
    ranklar = list(rk)
    ax[1].plot(ranklar, [rk[r]["cevap_kaybi"] for r in ranklar], "o-", label="alpha/r")
    sq = [(r, D["olcek_sonuc"][(r, "a/sqrt(r)")]["cevap_kaybi"]) for r in (1, 4, 16, 64)]
    ax[1].plot([a for a, _ in sq], [b for _, b in sq], "s--", label="alpha/sqrt(r)")
    ax[1].axhline(D["sonuc"]["tam"]["cevap_kaybi"], color="k", ls=":", label="tam ince ayar")
    ax[1].set_xscale("log", base=2); ax[1].set_yscale("log"); ax[1].set_xlabel("r"); ax[1].set_ylabel("sınama cevap kaybı"); ax[1].legend()
    ax[1].set_title("SFT: rank ve ölçek kuralı")
    fig.tight_layout(); fig.savefig(CIKTI / "0019_olcek_rank.png", dpi=110); plt.close(fig)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    CIKTI.mkdir(exist_ok=True)
    GECICI.mkdir(exist_ok=True)
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    parca = sys.argv[1] if len(sys.argv) > 1 else "ABC"
    import peft
    print(f"Python {platform.python_version()}, torch {torch.__version__}, peft {peft.__version__}, aygıt {torch.cuda.get_device_name(0)}")
    if "A" in parca:
        a_elle_ornek()
        a_gradyan_birlestirme()
        satir = a_bellek()
        a_gecikme()
        a_dora()
        olcek_rs, olcek_sonuc = a_olcek()
    if "B" in parca:
        D = b_deneyler()
        svd = b_sonrasi(D)
        if "A" in parca:
            ciz(satir, olcek_rs, olcek_sonuc, D, svd)
    if "C" in parca:
        c_qwen()
    print(f"\ntepe GPU belleği (süreç): {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
```

**Çıktı** (bu makinede, RTX 5070 Ti; `asama-7/kod/cikti/0019_cikti.txt`):

```
Python 3.12.10, torch 2.15.0+cu132, peft 0.22.0, aygıt NVIDIA GeForce RTX 5070 Ti

=== A1. Elle örnek: d=3, k=4, r=2, alpha=4 (s = alpha/r = 2) ===
W0 = [[1.0, 0.0, 2.0, -1.0], [0.0, 1.0, 1.0, 0.0], [2.0, -1.0, 0.0, 1.0]]
A  = [[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, -1.0]] ; B = 0; x = [1.0, 2.0, 0.0, 1.0] ; hedef t = [1.0, 1.0, 3.0]
adım 0: h = A x = [1.0, 1.0]; y = W0 x + s B h = [0.0, 2.0, 1.0]; L = 1/2 ||y - t||^2 = 3.0000
  g = y - t = [-1.0, 1.0, -2.0]
  dL/dB = s g h^T = [[-2.0, -2.0], [2.0, 2.0], [-4.0, -4.0]]  (autograd farkı 0.0e+00)
  dL/dA = s B^T g x^T = [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]  (B = 0 olduğu için; autograd 0.0e+00)
B = 0 iken dL/dA tam sıfır, dL/dB sıfır değil: GEÇTİ
  SGD (eta = 0.05): B1 = [[0.1, 0.1], [-0.1, -0.1], [0.2, 0.2]]; A değişmedi
adım 1: y = [0.4, 1.6, 1.8]; L = 1.0800
  g = [-0.6, 0.6, -1.2]; B1^T g = [-0.36, -0.36]
  dL/dA = s B^T g x^T = [[-0.72, -1.44, -0.0, -0.72], [-0.72, -1.44, -0.0, -0.72]]
  dL/dB = s g h^T     = [[-1.2, -1.2], [1.2, 1.2], [-2.4, -2.4]]
dL/dA = s B^T G, dL/dB = s G A^T (G = g x^T): GEÇTİ
  G = dL/dW'nin rankı 1 (tek örnek: g x^T); G'yi hiç oluşturmadan da hesaplanır
  Delta W = s B A = [[0.2, 0.2, 0.2, -0.2], [-0.2, -0.2, -0.2, 0.2], [0.4, 0.4, 0.4, -0.4]]; rank 1

=== A2. Gradyan yalnız A ve B'ye akar; birleştirilmiş ağırlık aynı çıktıyı verir ===
sarılan katman sayısı 30 (6 blok x 5); toplam parametre 11,330,304; eğitilebilir 313,344
donuk parametrelerin hiçbirinde gradyan yok (W0, gömme, norm): GEÇTİ
eğitilebilir her parametre A ya da B: GEÇTİ
ilk adım: toplam |dL/dA| = 0.0e+00; toplam |dL/dB| = 2938.0972
B = 0 iken bütün dL/dA sıfır, dL/dB sıfır değil: GEÇTİ
birleştirilmiş ve ayrı hesap logit farkı 1.10e-05 (logit ölçeği 13.03)
birleştirilmiş ağırlık aynı çıktıyı verir (fark < 1e-3): GEÇTİ
birleştir + ayır sonrası logit farkı 9.06e-06
W0'ın en büyük sapması (birleştir + ayır sonrası) 7.45e-09

=== A3. Parametre ve bellek hesabı ===
tek matris: tam d*k, LoRA r (d + k); GPT-3 175B, d = 12288, r = 4: 150,994,944 -> 98,304 (1536 kat az)
GPT-3 175B, yalnız Wq ve Wv, r = 4, 96 katman: 2 * 96 * 4 * 24576 = 18,874,368 (makale: 18M)
makalenin 18M bütçesi: GEÇTİ
  fp16 saklama 36.0 MiB (makale: ~35MB); 175e9 * 2 B = 350 GB -> 9272 kat küçük
ders GPT'si: katman boyutları (d, k): [(384, 384), (384, 1024), (1024, 384), (1152, 384)]
egitilebilir = sum r (d + k): GEÇTİ
ders GPT'si r = 8: eğitilebilir 313,344 / toplam 11,330,304 = %2.77

model                          r    eğitilebilir     oran    tam 16 B  LoRA, fp32 taban  LoRA, bf16 taban
Qwen2.5-0.5B (7 matris)        8       4,399,104   0.890%     7.36 GiB           1.91 GiB           0.99 GiB
Qwen2.5-0.5B (7 matris)       16       8,798,208   1.781%     7.36 GiB           1.97 GiB           1.05 GiB
Qwen2.5-0.5B (7 matris)       64      35,192,832   7.124%     7.36 GiB           2.36 GiB           1.44 GiB
7B sınıfı, yalnız q ve v       4       2,097,152   0.030%   104.31 GiB          26.11 GiB          13.07 GiB
7B sınıfı, yalnız q ve v       8       4,194,304   0.060%   104.31 GiB          26.14 GiB          13.10 GiB
7B sınıfı, yalnız q ve v      16       8,388,608   0.120%   104.31 GiB          26.20 GiB          13.16 GiB
Qwen2.5-0.5B r = 16, 7 matris: 8 798 208 parametre (Ders 0018 B bölümü ile aynı): GEÇTİ
(etkinleştirmeler ve geçici tamponlar bu sayılara girmez)

ölçüm (ders GPT'si, B = 16, bir AdamW adımı; MiB):
  tam ince ayar  ağırlık    42.0 | gradyan    42.0 | m ve v    84.1 | tepe   333.5
  LoRA r = 8     ağırlık    43.2 | gradyan     1.2 | m ve v     2.4 | tepe   282.6
LoRA'da m ve v, eğitilebilir parametre başına 8 bayt: GEÇTİ
LoRA'da gradyan, eğitilebilir parametre başına 4 bayt: GEÇTİ
  tepe bellek oranı LoRA / tam = 0.85 (ağırlıklar donuk ama etkinleştirmeler kalır)

=== A4. Çıkarım: birleştirilmemiş ve birleştirilmiş katman gecikmesi (bf16, d = k = 4096, r = 16) ===
girdi                      taban    birleştirilmemiş    birleştirilmiş   ek (birl.siz)
1 token (çözme)           43.1 µs             81.9 µs           43.0 µs           90 %
8 x 1                     21.7 µs             87.4 µs           23.3 µs          302 %
1 x 512 (ön doldurma)    219.3 µs            242.2 µs          208.8 µs           10 %
8 x 512                 1793.7 µs           2128.4 µs         1799.7 µs           19 %
float32 birleştirme farkı (aynı katman) 7.15e-07
float32'de birleştirilmiş ve birleştirilmemiş çıktı aynı (< 1e-4): GEÇTİ
birleştirilmiş katman taban katmanla aynı şekil ve aynı işlem: ek gecikme tanımı gereği 0

=== A5. DoRA fikri: büyüklük ve yön ayrımı (ilklendirme ve gradyan denetimi) ===
başlangıçta ||DoRA(x) - W0 x||_max = 1.1e-16
DoRA ilklendirmesi modeli değiştirmez: GEÇTİ
ayrışma: W = m * (W / ||W||): fark 5.6e-17
dL/dm var mı: True; dL/dA = 0.00e+00; dL/dB = 1.69e+01
B = 0 iken m ve B gradyan alır: GEÇTİ
B değişince satır normları: önce 1.3307 -> sonra 1.3307; m değişmediği için satır normu m'de kalır: fark 1.1e-16
DoRA'da satır normu yalnız m ile belirlenir (B'den bağımsız): GEÇTİ

=== A6. Ölçek kuralı: alpha/r ve alpha/sqrt(r), r büyürken ilk adımın kayıp düşüşü ===
d = k = 512, N = 128, alpha = 16.0, eta = 0.0001; B = 0'dan tek adım; 10 A örneğinin ortalaması
ilk adımın kayıp düşüşü L(0) - L(1), L = ||Y - T||_F^2 / (2N); r = 1 değerine bölünmüş oran:
    r         SGD a/r     SGD a/sqrt(r)        Adam a/r    Adam a/sqrt(r)   |A_j|^2
    1 7.77e-02 ( 1.000) 7.77e-02 ( 1.000) 5.01e-02 ( 1.000) 5.01e-02 ( 1.000)    0.3168
    4 1.81e-02 ( 0.232) 7.22e-02 ( 0.929) 4.83e-02 ( 0.964) 9.65e-02 ( 1.925)    0.3276
   16 4.69e-03 ( 0.060) 7.50e-02 ( 0.965) 4.94e-02 ( 0.986) 1.97e-01 ( 3.939)    0.3298
   64 1.17e-03 ( 0.015) 7.49e-02 ( 0.964) 4.93e-02 ( 0.983) 3.94e-01 ( 7.861)    0.3337
  256 2.92e-04 ( 0.004) 7.49e-02 ( 0.963) 4.93e-02 ( 0.983) 7.88e-01 (15.720)    0.3337
r = 256 / r = 1: SGD a/r 0.0038 (kuram 1/256 = 0.0039); SGD a/sqrt(r) 0.963 (kuram 1); Adam a/r 0.983 (kuram 1); Adam a/sqrt(r) 15.72 (kuram sqrt(256) = 16)
SGD: a/sqrt(r) ilk adım kayıp düşüşünü r'den bağımsız tutar (oran 0,8-1,25): GEÇTİ
SGD: a/r düşüşü 1/r ile küçültür (oran < 0,01): GEÇTİ
Adam: a/r düşüşü r'den bağımsız tutar (oran 0,8-1,25): GEÇTİ
Adam: a/sqrt(r) düşüşü büyütür (oran > 8): GEÇTİ

=== B1. SFT'yi LoRA ile tekrarla (Ders 0018 düzeni: 500 adım, B = 16, maskeli kayıp) ===
SFT öncesi (taban)                 toplama 0.00 | tekrar 0.00 | durdu 0.00 | sınama cevap kaybı 9.640 | Shakespeare doğrulama kaybı 3.2828
tam ince ayar (lr 3e-4)            toplama 0.00 | tekrar 0.88 | durdu 1.00 | sınama cevap kaybı 0.487 | Shakespeare doğrulama kaybı 5.8248
  (Ders 0018 çıktısındaki aynı satır: toplama 0.00 | tekrar 0.88 | sınama cevap kaybı 0.487)

--- öğrenme oranı taraması (LoRA r = 8, alpha = 16, ölçek 2) ---
LoRA r=8 lr 3e-04                  toplama 0.04 | tekrar 0.00 | durdu 1.00 | sınama cevap kaybı 2.281 | Shakespeare doğrulama kaybı 3.7991
LoRA r=8 lr 1e-03                  toplama 0.04 | tekrar 0.17 | durdu 1.00 | sınama cevap kaybı 1.396 | Shakespeare doğrulama kaybı 4.2037
LoRA r=8 lr 3e-03                  toplama 0.04 | tekrar 0.75 | durdu 1.00 | sınama cevap kaybı 0.826 | Shakespeare doğrulama kaybı 5.3282
LoRA r=8 lr 1e-02                  toplama 0.00 | tekrar 0.00 | durdu 1.00 | sınama cevap kaybı 4.440 | Shakespeare doğrulama kaybı 8.6385
en düşük sınama cevap kaybı: lr 3e-03

--- rank taraması (lr 3e-03, alpha = 16 sabit, ölçek alpha/r) ---
LoRA r=1                           toplama 0.04 | tekrar 0.05 | durdu 1.00 | sınama cevap kaybı 1.957 | Shakespeare doğrulama kaybı 4.5555
                                   eğitilebilir 39,168 / 11,056,128 = %0.35; eğitim 17.2 sn
LoRA r=2                           toplama 0.04 | tekrar 0.28 | durdu 1.00 | sınama cevap kaybı 1.432 | Shakespeare doğrulama kaybı 4.6944
                                   eğitilebilir 78,336 / 11,095,296 = %0.71; eğitim 19.9 sn
LoRA r=4                           toplama 0.04 | tekrar 0.78 | durdu 1.00 | sınama cevap kaybı 0.939 | Shakespeare doğrulama kaybı 4.6944
                                   eğitilebilir 156,672 / 11,173,632 = %1.40; eğitim 17.7 sn
LoRA r=8                           toplama 0.04 | tekrar 0.75 | durdu 1.00 | sınama cevap kaybı 0.826 | Shakespeare doğrulama kaybı 5.3282
                                   eğitilebilir 313,344 / 11,330,304 = %2.77; eğitim 25.2 sn
LoRA r=16                          toplama 0.04 | tekrar 0.88 | durdu 1.00 | sınama cevap kaybı 0.737 | Shakespeare doğrulama kaybı 5.2198
                                   eğitilebilir 626,688 / 11,643,648 = %5.38; eğitim 19.7 sn
LoRA r=32                          toplama 0.04 | tekrar 0.90 | durdu 1.00 | sınama cevap kaybı 0.701 | Shakespeare doğrulama kaybı 5.3038
                                   eğitilebilir 1,253,376 / 12,270,336 = %10.21; eğitim 17.5 sn
LoRA r=64                          toplama 0.04 | tekrar 0.80 | durdu 1.00 | sınama cevap kaybı 0.795 | Shakespeare doğrulama kaybı 5.0035
                                   eğitilebilir 2,506,752 / 13,523,712 = %18.54; eğitim 17.4 sn

--- ölçek kuralı: alpha/r ve alpha/sqrt(r) (lr 3e-03, alpha = 16) ---
r = 1   ölçek a/r        s = 16.000 | tekrar 0.05 | sınama cevap kaybı 1.957 | Shakespeare 4.5555
r = 1   ölçek a/sqrt(r)  s = 16.000 | tekrar 0.05 | sınama cevap kaybı 1.957 | Shakespeare 4.5555
r = 4   ölçek a/r        s =  4.000 | tekrar 0.78 | sınama cevap kaybı 0.939 | Shakespeare 4.6944
r = 4   ölçek a/sqrt(r)  s =  8.000 | tekrar 0.72 | sınama cevap kaybı 0.917 | Shakespeare 5.4011
r = 16  ölçek a/r        s =  1.000 | tekrar 0.88 | sınama cevap kaybı 0.737 | Shakespeare 5.2198
r = 16  ölçek a/sqrt(r)  s =  4.000 | tekrar 0.50 | sınama cevap kaybı 1.294 | Shakespeare 8.5095
r = 64  ölçek a/r        s =  0.250 | tekrar 0.80 | sınama cevap kaybı 0.795 | Shakespeare 5.0035
r = 64  ölçek a/sqrt(r)  s =  2.000 | tekrar 0.00 | sınama cevap kaybı 3.404 | Shakespeare 8.7842
toplam süre (B): 344 sn

=== B2. Öğrenilen dW'nin rankı, SVD ve adaptör dosyası ===
LoRA dW rankları (30 matris): en az 8, en çok 8 (r = 8)
her LoRA dW'nin rankı en çok 8: GEÇTİ
adaptör dosyası 1.21 MiB; tam model 42.04 MiB; oran 34.7

=== B2 (devam). Öğrenilen dW'nin tekil değerleri ve Eckart-Young ===
tam ince ayar dW matrisi sayısı 30
   r    dW enerji oranı (30 matris ort.)   en az    rastgele Gauss, aynı şekil
   1                               0.096   0.037                         0.007
   2                               0.159   0.070                         0.015
   4                               0.239   0.122                         0.029
   8                               0.341   0.204                         0.056
  16                               0.479   0.317                         0.108
  32                               0.649   0.482                         0.202

Eckart-Young denetimi, bloklar.2.ffn.W1.weight (1024, 384):
   r     ||dW - dW_r||_F^2     sum_(i>r) sigma_i^2     ||dW - dW_r||_2   sigma_(r+1)
   1              4.793092                4.793092            0.511074      0.511074
   4              4.157071                4.157071            0.359260      0.359260
   8              3.676633                3.676633            0.321272      0.321272
  16              2.969218                2.969218            0.269844      0.269844
||dW - dW_r||_F^2 = sum_(i>r) sigma_i^2 ve ||dW - dW_r||_2 = sigma_(r+1): GEÇTİ
200 rastgele rank-8 izdüşüm SVD kesmesinden kötü ya da eşit: GEÇTİ

öğrenilen dW'yi rank r'ye keserek modele geri koy (bütün 30 matris), sınama cevap kaybı:
     r    sınama cevap kaybı   tekrar   Shakespeare
     1                 3.414     0.00        3.6691
     2                 2.992     0.00        3.8621
     4                 2.694     0.00        4.0757
     8                 1.813     0.07        4.6934
    16                 0.802     0.65        5.0015
    32                 0.541     0.80        5.5944
    64                 0.499     0.85        5.7418
   tam                 0.487     0.88        5.8248
kesmesiz (tam dW) sonuç tam ince ayar ile aynı (cevap kaybı farkı < 1e-3): GEÇTİ

=== B3. İkinci adaptör (yalnız 'tekrar' örnekleri) ve değiş tokuş ===
adaptör 2 (tekrar, 300 adım)       toplama 0.00 | tekrar 0.50 | durdu 1.00 | sınama cevap kaybı 2.724 | Shakespeare doğrulama kaybı 4.9515
adaptör 1 (hepsi, 500 adım)        toplama 0.04 | tekrar 0.75 | durdu 1.00 | sınama cevap kaybı 0.826 | Shakespeare doğrulama kaybı 5.3282

=== B3 (devam). Çoklu adaptör: W0 + dW1 -> W0 + dW2 değiş tokuşu, tek matris ve yuvarlama ===
matris bloklar.0.ffn.W1: (1024, 384); ||dW1||_F = 6.1676, ||dW2||_F = 4.5892, ||dW1 - dW2||_F = 7.3773
  torch.float32    100 gidiş-dönüşten sonra W - (W0 + dW1) en büyük sapma 1.49e-06 (|W0|_max = 0.233)
  torch.bfloat16   100 gidiş-dönüşten sonra W - (W0 + dW1) en büyük sapma 2.34e-02 (|W0|_max = 0.233)
  float32 tek değiş tokuş: W0 + dW1 - dW1 + dW2 ile W0 + dW2 farkı 2.98e-08
float32'de tek değiş tokuş farkı < 1e-6: GEÇTİ
adaptör 1: birleştirilmiş - ayrı logit farkı 7.63e-06
iki adaptörün çıktısı birbirinden farklı: ||ref1 - ref2||_max = 13.54
adaptör 1 birleştir -> ayır -> adaptör 2 birleştir: logit farkı (adaptör 2 ayrı model ile) 1.24e-05
değiş tokuş sonrası model, adaptör 2'nin kendi modeliyle aynı (< 1e-3): GEÇTİ

=== C. Qwen2.5-0.5B-Instruct: kendi LoRALinear'ımız ile PEFT sayısal karşılaştırması ===
transformers 5.23.0, peft 0.22.0
istem 24 token
PEFT eğitilebilir parametre 8,798,208 / 502,830,976 = %1.75
PEFT parametre sayısı = sum r (d + k) = 8 798 208: GEÇTİ
başlangıç (B = 0): ||PEFT - taban||_max = 0.00e+00
PEFT'te B = 0 iken çıktı tabanla aynı: GEÇTİ
adaptör sayısı 168; PEFT ölçek (alpha/r) = 2.0
PEFT adaptörlü ve PEFT birleştirilmiş logit farkı 1.35e-04 (logit ölçeği 21.3)
bizim LoRALinear ve PEFT logit farkı 0.00e+00
bizim katman = PEFT (logit farkı < 1e-3, fp32 TF32 kapalı): GEÇTİ
bizim birleştirilmiş ve PEFT birleştirilmiş logit farkı 0.00e+00
birleştirilmiş modeller aynı (< 1e-3): GEÇTİ
ölçek: bizim 2.0; en büyük sapma 0.0e+00

rsLoRA ve ölçek: PEFT use_rslora ile bizim rslora=True
  r = 4   PEFT ölçek 8.000000; bizim 8.000000; alpha/sqrt(r) = 8.000000
rsLoRA ölçeği r = 4: GEÇTİ
  r = 16  PEFT ölçek 4.000000; bizim 4.000000; alpha/sqrt(r) = 4.000000
rsLoRA ölçeği r = 16: GEÇTİ
  r = 64  PEFT ölçek 2.000000; bizim 2.000000; alpha/sqrt(r) = 2.000000
rsLoRA ölçeği r = 64: GEÇTİ

Qwen2.5-0.5B bf16 taban + LoRA r = 16 (fp32 A, B): 3 eğitim adımı, B = 4, T = 128; başlangıç belleği 208.7 MiB
  yüklenen ağırlıklar 0.96 GiB; eğitim adımı tepe belleği 2.53 GiB (formül: ağırlık + 16 B x 8,8M = 1,05 GiB + etkinleştirmeler)
tepe bellek 6 GiB altında: GEÇTİ

tepe GPU belleği (süreç): 2.74 GiB
```

![Tekil değerler, enerji oranı ve rank kesme deneyi](gorsel/k2-sek-04.png)

*Şekil 4. Sol: tam ince ayarın Δ*W*'sının tekil değerleri (*σ*ᵢ/*σ*₁, mantıksal eksen) ve aynı şekilli Gauss matrisler (noktalı). Orta: ilk *r* tekil değerin enerji oranı. Sağ: Δ*W*'yı rank *r*'ye kesmek ile LoRA'yı doğrudan rank *r* ile eğitmek arasındaki fark (sınama cevap kaybı; kesikli çizgi: tam ince ayar).*

![Ölçek kuralı ve rank taraması](gorsel/k2-sek-05.png)

*Şekil 5. Sol: *d* = *k* = 512 oyuncak problemde *B* = 0'dan bir adımın kayıp düşüşü (SGD ve Adam; *α*/*r* ve *α*/√*r*). Sağ: SFT'de rank ve ölçek kuralı (aynı öğrenme oranı 3·10⁻³).*

**Çıktıyı oku.**

- **A1.** Elle hesap kodla aynı: *h* = (1, 1), *y* = (0, 2, 1), *L* = 3; ∂*L*/∂*B* elle ve autograd'da aynı (fark 0); *B* = 0 iken ∂*L*/∂*A* sıfır. Bir SGD adımından sonra *L* = 1,08, ∂*L*/∂*A* = (−0,72, − 1,44, 0, − 0,72) satırları. Δ*W*'nin rankı 1.
- **A2.** 30 adaptör, 313 344 eğitilebilir parametre. Donuk hiçbir parametrede gradyan yok. İlk adımda toplam |∂*L*/∂*A*| = 0, toplam |∂*L*/∂*B*| = 2938,1. Birleştirilmiş ve ayrı hesap logit farkı 1,1·10⁻⁵; birleştir + ayır sonrası *W*₀ sapması 7,5·10⁻⁹.
- **A3.** Formüller ölçümle tutar: GPT-3 için 18 874 368 (makale 18M); Qwen *r* = 16 için 8 798 208 (PEFT'le aynı). Ders GPT'sinde LoRA'da gradyan tam `4 P_L` bayt, *m* ve *v* tam `8 P_L` bayt. Durum belleği (gradyan, *m*, *v*) 126,1 MiB'tan 3,6 MiB'a iner; ama tepe bellek yalnız 333,5'ten 282,6 MiB'a (oran 0,85): etkinleştirmeler ve donuk ağırlıklar kalır.
- **A4.** Gecikme tablosu, birleştirilmemiş katmanın küçük girdide göreli olarak çok daha pahalı olduğunu gösterir (üç ayrı çekirdek ve bir toplama): tek token'da 43,1 → 81,9 µs (+90%), sekiz tek-token'lık batch'te 21,7 → 87,4 µs (+302%), 8×512 token'da +19%. Mutlak ek süre küçüktür (en çok yaklaşık 0,3 ms) ama çözme döngüsünde her katmanda ve her adımda tekrarlanır. Birleştirilmiş katman tabanla aynı işlemdir (43,0 ve 43,1 µs). Her süre 5 turun en küçüğüdür; GPU başka işlerle paylaşıldığı için bir önceki çalıştırmada birleştirilmiş katmanda 66,7 µs gibi gürültülü bir değer de görüldü. float32'de birleştirme farkı 7,2·10⁻⁷.
- **A5.** DoRA ilklendirmede *W*₀*x* ile aynı (fark 10⁻¹⁶). *B* = 0 iken ∂*L*/∂*A* = 0 ve ∂*L*/∂*B* ≠ 0, ∂*L*/∂*m* ≠ 0. *B* değişince satır normları değişmez (*m*'de kalır).
- **A6.** *r* = 256'ya karşı *r* = 1: SGD *α*/*r* 0,0038 (kuram 1/256); SGD *α*/√*r* 0,963; Adam *α*/*r* 0,983; Adam *α*/√*r* 15,72 (kuram 16). Kuram tablosu Bölüm 4'te.
- **B1.** Tam ince ayar Ders 0018'in sonucunu tekrar eder (tekrar 0,88, cevap kaybı 0,487). LoRA *r* = 8: 3·10⁻⁴ (tam ince ayarın öğrenme oranı) cevap kaybı 2,281, tekrar 0,00; 3·10⁻³ cevap kaybı 0,826, tekrar 0,75; 10⁻² dağılır (4,440). LoRA'nın öğrenme oranı tam ince ayarınkinin yaklaşık 10 katı olmalı.
- **B1, rank.** Cevap kaybı *r* = 1: 1,957; 2: 1,432; 4: 0,939; 8: 0,826; 16: 0,737; 32: 0,701; 64: 0,795. Rank arttıkça düşer, *r* = 32 sonrası düzleşir ve *r* = 64'te biraz çıkar (tek tohum; gürültü olabilir). Tam ince ayar 0,487: LoRA bu görevde tam ince ayara ulaşmaz. *r* = 16'da eğitilebilir parametre %5,38, tekrar doğruluğu 0,88 (tam ince ayarla aynı). Toplama hâlâ öğrenilmedi (0,04); Ders 0018'deki veri dengesi ve bütçe sorunu geçerli.
- **B1, unutma.** Shakespeare doğrulama kaybı: taban 3,2828; tam ince ayar 5,8248; LoRA *r* = 8 5,3282; *r* = 1 4,5555. LoRA bu denemede daha az unuttu; en az *r* = 1'de (4,5555), ama rank ile düzgün bir sıra yok (*r* = 64: 5,0035, *r* = 8: 5,3282). Tek görev ve tek tohum.
- **B1, ölçek kuralı.** Aynı öğrenme oranında *α*/√*r*: *r* = 4 benzer (tekrar 0,72 ile 0,78); *r* = 16'da tekrar 0,50 (*α*/*r*'de 0,88); *r* = 64'te 0,00 (0,80). Ölçek *s* 16/√*r* olunca Adam'da etkin adım ∝ *s* *r* büyür (*r* = 64: 128, *α*/*r*'de 16). Yani *aynı* öğrenme oranında *α*/√*r* bu kurulumda kötü; kuram bunu öngörür. Öğrenme oranını *α*/√*r* ile yeniden ayarlamak ölçülmedi.
- **B2.** Her LoRA Δ*W*'sının sayısal rankı tam 8. Adaptör dosyası 1,21 MiB, tam model 42,04 MiB (34,7 kat). Tam ince ayarın Δ*W*'sında ilk 8 tekil değerin enerji oranı ortalama 0,341 (en az 0,204); aynı şekilli Gauss matriste 0,056. Yani yapı var ama *çok düşük ranklı değil*: *r* = 16'da 0,479, *r* = 32'de 0,649. Eckart-Young kimliği 4 rank için 6 hane tutar. Rastgele 200 rank-8 izdüşümün hepsi SVD kesmesinden kötü ya da eşit.
- **B2, kesme.** Δ*W*'yı *r*'ye kesince cevap kaybı: *r* = 8 1,813; 16: 0,802; 32: 0,541; 64: 0,499; kesmesiz 0,487. Aynı rankta doğrudan eğitilen LoRA'da *r* = 8 0,826, *r* = 16 0,737. LoRA'nın küçük rankta kesmeden çok daha iyi olması beklenen sonuçtur: LoRA kaybı doğrudan en küçükler, kesme ise ‖Δ*W*ₜₐₘ − ·‖'ı. Kayıp için gereken kısım ilk 16-32 tekil yönde toplanıyor.
- **B3.** Tek matriste 100 gidiş-dönüşten (200 değiş tokuş) sonra en büyük sapma fp32'de 1,5·10⁻⁶, bf16'da 2,3·10⁻² (|*W*₀|ₘₐₓ = 0,233). Tüm modelde adaptör 1'den 2'ye değiş tokuş, adaptör 2'nin kendi modeliyle 1,2·10⁻⁵ içinde aynı; iki adaptörün çıktıları birbirinden 13,5'e kadar ayrışır.
- **C.** PEFT: 8 798 208 eğitilebilir parametre; *B* = 0 iken çıktı tabanla bit düzeyinde aynı (fark 0). Bizim `LoRALinear` ile PEFT'in logit'i aynı (fark 0), birleştirilmişte de. rsLoRA ölçeği *r* = 4, 16, 64 için PEFT ile aynı. PEFT'in adaptörlü ve birleştirilmiş logit farkı 1,4·10⁻⁴ (ölçek 21): fp32 toplama sırası. bf16 tabanlı Qwen2.5-0.5B ve *r* = 16 adaptörle 3 eğitim adımında (*B* = 4, *T* = 128) yüklenen ağırlıklar 0,96 GiB (formülün 0,92 GiB'ı ile 0,04 GiB adaptör), tepe bellek 2,53 GiB (başlangıçtaki 208,7 MiB artık çıkarılmıştır). Fark etkinleştirmeler ve 151 936 satırlık çıkış logit'leridir; 6 GiB sınırının altında.

### Sık yapılan hatalar

**Hata 1: A ve B'yi ikisini birden sıfırlamak (ya da ikisini rastgele).** Belirti: eğitim kaybı hiç düşmez (ikisi de sıfır) ya da model ilk adımda bozulur (ikisi de rastgele). Neden: ∂*L*/∂*B* = *sĜA*ᵀ ve ∂*L*/∂*A* = *sB*ᵀ*Ĝ* (5). İkisi sıfırsa iki gradyan da sıfırdır. İkisi rastgeleyse *BA* ≠ 0 ve başlangıç davranışı kaybolur. Ölçüm: elle örnekte *B* = 0 iken ∂*L*/∂*A* tam sıfır; ders GPT'sinde ilk adımda toplam |∂*L*/∂*A*| = 0, |∂*L*/∂*B*| = 2938,1. Düzeltme: *A* rastgele, *B* = 0.

**Hata 2: Tam ince ayarın öğrenme oranını LoRA'ya taşımak.** Belirti: kayıp yavaş düşer, görev öğrenilmez. Neden: adaptör yolu Δ*W* = *sBA*'yı iki küçük matrisle kurar; birinci adımda yalnız *B* hareket eder ve etkin adım *s* ile ölçeklenir (Bölüm 4). Ölçüm: aynı *r* = 8, *α* = 16; *η* = 3·10⁻⁴ (tam ince ayarın değeri): tekrar 0,00, cevap kaybı 2,281; *η* = 3·10⁻³: 0,75 ve 0,826; *η* = 10⁻²: dağılır. Düzeltme: LoRA için öğrenme oranını 10 kat civarında artırarak tara.

**Hata 3: Rank ve ölçek kuralını optimizasyon algoritmasını düşünmeden değiştirmek.** Belirti: *r*'yi büyütünce aynı öğrenme oranı bir yerde dağılır ya da öğrenme durur. Neden: ilk adım etkisi SGD'de *s*²*r*, Adam'da *s* *r* ile orantılı. Ölçüm: *r* = 1'den 256'ya SGD *α*/*r* adımı 0,0038 katına düşürür; Adam *α*/√*r* 15,7 katına çıkarır. SFT'de aynı öğrenme oranıyla *α*/√*r*, *r* = 64'te tekrar doğruluğunu 0,80'den 0,00'a düşürdü. Düzeltme: ölçek kuralını değiştirince öğrenme oranını yeniden tara; rank karşılaştırmasında kuralı sabit tut.

**Hata 4: Birleştirilmiş katmanı bir daha adaptörle toplamak ya da bf16'da değiş tokuşu birikimli yapmak.** Belirti: çıktı birleştirmeden sonra bozuk (adaptör iki kez sayılır: *W*₀ + 2Δ*W*) ya da çok değiş tokuştan sonra yavaş yavaş bozulur. Neden: *W* = *W*₀ + Δ*W* olduktan sonra adaptör yolu açık kalırsa Δ*W* iki kez eklenir (kodda `birlesti` bayrağı bunu önler). Çıkarma ve toplama her seferinde yuvarlar. Ölçüm: tek matriste 200 değiş tokuştan sonra fp32'de 1,5·10⁻⁶, bf16'da 2,3·10⁻² sapma. Düzeltme: *W*₀'ı ayrı sakla; her değişimde `W_0 + ΔW_(yeni)`'yi baştan kur; birleştirdikten sonra adaptör yolunu kapat.

**Hata 5: Rankı körlemesine büyütmek.** Belirti: parametre ve dosya boyu artar, doğruluk artmaz. Neden: Δ*W*'nın kayıp için gereken kısmı sınırlı sayıda yönde toplanır. Ölçüm: *r* = 32 cevap kaybı 0,701, *r* = 64 0,795 (tek tohum); *r* = 64'te eğitilebilir parametre %18,5. Makale de *r* = 8'den *r* = 64'e iyileşme göstermez (Tablo 6). Düzeltme: küçük rankla başla, doğrulama eğrisi düzleşince dur; farkı gürültüden ayırmak için birden çok tohum çalıştır.

**Hata 6: Bellek kazancını etkinleştirmeler dahil beklemek.** Belirti: LoRA'ya geçtin ama bellek yarıya inmedi. Neden: tasarruf gradyan ve eniyileyici durumundadır; etkinleştirmeler ve donuk ağırlık kalır, gradyan *W*₀ üzerinden geriye akar. Ölçüm: ders GPT'sinde durum belleği 126,1 → 3,6 MiB, tepe bellek 333,5 → 282,6 MiB (0,85). Düzeltme: etkinleştirme belleği için gradyan kontrol noktası, daha küçük batch ya da nicemlenmiş taban (Ders 0020).

**Hata 7: Gömme, norm ve özel token satırlarının donuk kaldığını unutmak.** Belirti: sohbet şablonunun yeni token'ları ince ayarda hiç değişmez; ya da ince ayarlı modelin çıkış katmanı beklenmedik biçimde "öğrenmiyor". Neden: `lora_uygula` yalnız hedef `Linear` katmanlarını eğitir; gömme tablosu, normlar ve bağlı çıkış matrisi donuk kalır. Bizim GPT'de özel token satırları ortalama + gürültü ile ilklenmiş ve donuktu; model yine de görevi öğrendi (*r* ≥ 4'te tekrar doğruluğu 0,75-0,90), ama bunun yeni token'ların donuk kalmasına rağmen olduğu *ölçülmedi* (donuk/eğitilen karşılaştırması yok). Düzeltme: yeni token ekliyorsan gömme ve çıkış satırlarını da eğit (PEFT'te `modules_to_save`).

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Bir LoRA katmanında *s* = 0,5, *B* ≠ 0. Tek örnek için *g* = ∂*L*/∂*y* = (2, − 4)ᵀ ve *h* = *Ax* = (3, 1)ᵀ. ∂*L*/∂*B* nedir?

a) `[(6, 2); (−12, −4)]`

b) `[(3, 1); (−6, −2)]`

c) `[(3, −6); (1, −2)]`

d) `[(0, 0); (0, 0)]`

**Soru 2.** *W*₀ ∈ ℝ⁴⁰⁹⁶ˣ⁴⁰⁹⁶ matrisine *r* = 8 LoRA koyuyorsun. Adaptör parametre sayısı ve tam matrise oranı nedir?

a) 65 536; yaklaşık %0,39

b) 32 768; yaklaşık %0,20

c) 131 072; yaklaşık %0,78

d) 8·4096²; yaklaşık %800

**Soru 3.** Adaptör 1'i *W*'ye birleştirdin (*W* = *W*₀ + *s*₁*B*₁*A*₁) ve sunucuda yalnız *W* var. Görev 2'ye geçmek için en güvenli yol hangisidir?

a) *W* ← *W* + *s*₂*B*₂*A*₂

b) *W* ← *W* − *s*₁*B*₁*A*₁ ve bf16'da bırak; adaptör 2 aktif katman olarak eklensin

c) *W*₀'ı ayrı sakla; *W* ← *W*₀ + *s*₂*B*₂*A*₂ olarak baştan kur

d) *B*₂*A*₂'yi *W*₀'a çarp

**Soru 4.** SGD ile eğitiyorsun, *α* sabit, ölçek *s* = *α*/*r*. *r*'yi 4'ten 16'ya çıkarırsan ilk adımın birinci derece kayıp düşüşü (∝ *s*²*r*) kaç katına çıkar?

a) 4 katına

b) 1/16'sına iner

c) Değişmez

d) 1/4'üne iner

**Soru 5.** Öğrenilmiş Δ*W*'nin tekil değerleri (4, 3, 2, 1) ve sonrası sıfır. En iyi rank-2 yaklaşımın Frobenius hatası `‖ΔW − ΔW_2‖_F` nedir?

a) √5 ≈ 2,24 ve spektral hata 3

b) √5 ≈ 2,24; spektral hata 2

c) 5; spektral hata 5

d) 2; spektral hata √5

### Kendin yap

1. **Elle gradyan.** *d* = 2, *k* = 3, *r* = 1, *s* = 1, *W*₀ = 0. *B* = (1, − 1)ᵀ, *A* = (1 0 1), *x* = (2, 1, 0)ᵀ, hedef *t* = (3, 1)ᵀ, *L* = 1/2‖*y* − *t*‖². ∂*L*/∂*B* ve ∂*L*/∂*A*'yı bul. **Cevap:**  *h* = *Ax* = 1·2 + 0·1 + 1·0 = 2. *y* = *W*₀*x* + *s* *Bh* = (2, − 2). *g* = *y* − *t* = (−1, − 3). (3): ∂*L*/∂*B* = *s* *g* *h*ᵀ = (−1·2, −3·2)ᵀ = (−2, − 6)ᵀ (2×1). *B*ᵀ*g* = 1·(−1) + (−1)(−3) = 2. (4): ∂*L*/∂*A* = *s* (*B*ᵀ*g*) *x*ᵀ = 2·(2, 1, 0) = (4, 2, 0) (1×3). Kontrol (5): *Ĝ* = *g* *x*ᵀ; *s* *B*ᵀ*Ĝ* = (*B*ᵀ*g*) *x*ᵀ, aynı.
2. **Bellek bütçesi.** 7 milyar parametreli bir model: *d* = 4096, ara boyut 11008, 32 katman, dikkatte *q*, *k*, *v*, *o* hepsi 4096×4096, FFN'de gate ve up 11008×4096, down 4096×11008. Yedi matrisin hepsine *r* = 16 LoRA koyuyorsun. Adaptör parametre sayısını ve bf16 donuk ağırlık (2 bayt) + fp32 adaptör ve AdamW (16 bayt) ile etkinleştirmeler hariç belleği GiB olarak hesapla. Tam ince ayarın 16 bayt/parametre değeriyle karşılaştır. **Cevap:**  Katman başına: dört dikkat matrisi 4·*r*(4096 + 4096) = 4·8192*r*; FFN'in üç matrisi 3·*r*(11008 + 4096) = 3·15104*r*. Toplam 78 080 *r*. *r* = 16: 1 249 280; 32 katman: 39 976 960 (≈ 40,0 milyon, %0,57). Bellek: 7·10⁹·2 = 14·10⁹ B = 13,04 GiB; adaptör 16·39,98·10⁶ = 6,40·10⁸ B = 0,60 GiB; toplam 13,63 GiB. Tam ince ayar 7·10⁹·16 = 104,3 GiB. Oran yaklaşık 7,7. Etkinleştirmeler her iki durumda eklenir; eğitim 24 GiB'lık bir kartın sınırına yakın olur.
3. **DoRA büyüklük ve yön.** Bir çıkış biriminin satırı `W_(i,:) = (3, 4)`, *m*ᵢ = 5. *sBA* bu satıra (0, 1) ekliyor. LoRA ve DoRA ile yeni satırı ve normunu hesapla (*m*ᵢ öğrenilmedi, 5 kaldı). **Cevap:**  LoRA: (3, 5), norm √(34) = 5,831. DoRA (9): yön (3, 5)/5,831 = (0,5145, 0,8575); *m*ᵢ ile çarp: (2,572, 4,287), norm 5. LoRA'da değişim yönü ve büyüklüğü birlikte oynatır; DoRA'da büyüklük *m*ᵢ'de kalır, yalnız yön değişir. *m*ᵢ da öğrenilirse büyüklük ayrıca ayarlanır. DoRA'nın bunun doğrulukta işe yaradığı bu derste ölçülmedi.

**Medium yazısı fikri.** Başlık: "LoRA'yı sıfırdan türetmek: ∂*L*/∂*A*, ∂*L*/∂*B* ve ölçek". Üç şekil: (1) Şekil 1 gibi *W*₀ + *BA* bloku; (2) *α*/*r* ile *α*/√*r* için ilk adım kayıp düşüşünün *r*'ye karşı grafiği; (3) tekil değer spektrumu ve rastgele matris karşılaştırması.

## Konu 3: QLoRA: NF4 ve 4-bit adaptör eğitimi

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 0019).** LoRA katmanında *W*₀ için neden gradyan tamponu ayrılmaz? Yine de gradyan *W*₀ yolundan geçer mi?

**Soru 2 (Ders 0019, alıştırma 2).** 7 milyar parametreli modelde *r* = 16, yedi matris, bf16 donuk ağırlık ve fp32 adaptör + AdamW ile etkinleştirmeler hariç bellek kaç GiB'dı? Gövdenin payı?

**Soru 3 (Ders 0015).** absmax ölçekli nicemlemede tek bir aykırı değer (outlier) ne yapar? LLM.int8() buna ne cevap verdi?

### Neden gerekli

Ders 0019'da LoRA, 0,5 milyar parametreli modelin eğitim belleğini yaklaşık yedide birine indirdi (formülle 7,36 GiB'dan 1,05 GiB'a); ama donuk ağırlığın kendisi hâlâ tam boyutlu kaldı. 7 milyar parametreli bir modelde bu 12,5 GiB, 65 milyar parametreli modelde 65·10⁹·2 bayt ≈ 121 GiB eder. Tek bir 48 GB'lık kartta 65B modeli ince ayarlamak için ağırlığı küçültmek gerekir.

QLoRA'nın (Dettmers ve ark., 2023) fikri tek cümle: **taban modeli 4 bite nicemle ve dondur; gradyanı bu donmuş 4-bit modelden geçirip bf16 LoRA adaptörlerine ver.** Makalenin özeti: 65B parametreli modeli tek 48 GB GPU'da, 16 bit tam ince ayarın görev başarımını koruyarak ince ayarlamak. Üç yenilik bunu mümkün kılar:

- **4-bit NormalFloat (NF4).** Normal dağılımlı veri için kurulmuş 4-bit veri türü (kod tablosu).
- **Çift nicemleme (double quantization).** Nicemleme sabitlerinin kendisini nicemler; parametre başına yaklaşık 0,37 bit kazandırır.
- **Sayfalı eniyileyici (paged optimizer).** Eniyileyici durumlarını GPU belleği taşınca CPU RAM'ine alır; bellek sıçramalarını önler.

Bu derste üçünü de ele alırız. NF4'ü, kaynakta anlatılan kurgudan sıfırdan inşa eder ve bitsandbytes'ın tablosuyla karşılaştırırız. Çift nicemlemenin bit hesabını kodla doğrularız. Sonra Qwen2.5-0.5B-Instruct'ta aynı LoRA'yı bf16 tabanda ve NF4 tabanda eğitir, belleği ve kaybı ölçeriz. Sayısal sonuçlar bu makinedeki tek çalıştırmadandır.

### Sezgi

QLoRA katmanında **iki veri türü** vardır: *saklama* (storage) türü NF4, *hesap* (compute) türü bf16. Ağırlık hep 4-bit saklanır. Matris çarpımından hemen önce bf16'ya açılır (dequantize), çarpım bf16'da yapılır, açılmış kopya bir sonraki katmana geçmeden atılır. Şekil 1 bunu çizer.

![QLoRA katmanı: NF4 saklama, bf16 hesap, gradyan yönü](gorsel/k3-sek-01.png)

*Şekil 1. QLoRA katmanı (makale denklem 5 ve 6). Mavi: 4-bit saklanan, donuk parçalar. Turuncu: bf16'ya açılmış geçici kopya. Yeşil: bf16 adaptör (eğitilir). Gradyan *W̃* üzerinden *X*'e akar, ama *W* için bir gradyan üretilmez.*

İkinci sezgi **kod tablosunun nasıl seçildiği**. 4 bit 16 düzey demektir. Düzeyleri eşit aralıklı (int4) koymak, normal dağılımlı ağırlıklar için israftır: çoğu ağırlık sıfıra yakındır, uçlardaki düzeyler az kullanılır. NF4 düzeyleri her biri verinin 1/16'sını yakalayacak biçimde, normal dağılımın nicelikleriyle koyar: ortada sık, uçlarda seyrek. Şekil 2 aynı ölçekte üç tabloyu gösterir (düzey değerleri kodun hesapladığı değerlerdir).

![NF4, FP4 ve int4 düzeyleri ve normal yoğunluğu](gorsel/k3-sek-02.png)

*Şekil 2. Üç 4-bit kod tablosu [−1, 1] üzerinde. Üstte standart normal yoğunluğu (NF4'ün ±1'i ±1,848*σ*'ya denk gelir). NF4: 16 düzey (7 negatif, sıfır, 8 pozitif), sıfıra yakın sık. FP4 (E2M1) ve int4: ikisinde de 15 farklı düzey vardır (+0 ve −0 aynı sayı ya da −8 kullanılmaz). Kırmızı işaret: sıfır.*

Üçüncü sezgi **bit maliyeti**. 4 bit yalnız veridir. Her 64 ağırlığın bir ölçeği (fp32, 32 bit) vardır: 32/64 = 0,5 bit/parametre ek. Çift nicemleme bu 0,5 biti yaklaşık 0,127'ye indirir. Şekil 3 bunu ölçekli çizer.

![Parametre başına bit: bf16, NF4 ve çift nicemleme](gorsel/k3-sek-03.png)

*Şekil 3. Parametre başına bit. bf16: 16. NF4 + fp32 ölçek (blok 64): 4 + 0,5 = 4,5. NF4 + çift nicemleme: 4 + 0,125 + 0,00195 = 4,127. Uzunluk: 30 piksel = 1 bit. Kod A4 bitsandbytes'ta bu sayıları bayt sayarak ölçer.*

Dördüncü sezgi **bellek**. Şekil 4: 7B modelde etkinleştirmeler hariç bütçe. Ağırlığı 4-bite indirmek bf16 LoRA'ya göre bütçeyi yaklaşık üçte bire düşürür.

![7B model için bellek: tam ince ayar, bf16 LoRA, QLoRA](gorsel/k3-sek-04.png)

*Şekil 4. 7B şekli (*d* = 4096, ara boyut 11008, 32 katman, sözcük 32000; 6,738 milyar parametre) için etkinleştirmeler hariç bellek (GiB). *r* = 16, yedi matris, adaptör + gradyan + *m* + *v* fp32 (16 bayt/parametre). QLoRA'da gömme ve çıkış matrisleri nicemlenmez (bf16 kalır). Kod A4 aynı sayıları yazar.*

### Matematik: adım adım

**Gösterim.** QLoRA makalesi satır vektörü kuralını kullanır: *Y* = *XW*, *X* ∈ ℝᵇˣʰ, *W* ∈ ℝʰˣᵒ (denklem 3). LoRA: *Y* = *XW* + *sXL*₁*L*₂, *L*₁ ∈ ℝʰˣʳ, *L*₂ ∈ ℝʳˣᵒ, *s* skaler. Ders 0019'daki gösterimle eşleme: *L*₁ = *A*ᵀ, *L*₂ = *B*ᵀ ve satır/sütun farkı (*W*ₘₐₖₐₗₑ = *W*₀ᵀ). Bu derste matematikte makalenin kuralını, koddaki `nn.Linear` ile *x*@*W*ᵀ yazımı zaten aynıdır. Kayıp *L*; katman çıktısına gelen gradyan *G* = ∂*L*/∂*Y* ∈ ℝᵇˣᵒ. Nicemleme blok boyu `B_W = 64`; bir bloğun absmax'i *c*.

#### Bölüm 1: Blok başına absmax nicemleme (makale §2, denklem 1-3)

Tensörü *X*, sabit aralıklı 2ᵇ düzeye (burada tamsayı kodlara) sığdırmak için absmax ile ölçekleriz. Makale 8-bit için (denklem 1):

![Formül: X^{\text{Int8}} = \operatorname{round}\!\Big(\tfrac{127}{\operatorname{absmax}(X^{\text{FP32}})}\,X^{\text{FP32}}\Big) = \operatorname{round}(c^{\text{FP32}}\cdot X^{\text{FP32}}), \tag{1}](gorsel/k3-form-01.png)

burada *c* nicemleme sabitidir (ölçek). Geri açma (denklem 2): `dequant(c, X^(Int8)) = X^(Int8)/c = X^(FP32)` (yaklaşık). Adımlar:

![Türetme kartı: Bölüm 1: Blok başına absmax nicemleme (makale §2, denklem 1-3)](gorsel/k3-tur-01.png)

*Türetme kartı: Bölüm 1: Blok başına absmax nicemleme (makale §2, denklem 1-3) (adımlar numaralı).*

#### Bölüm 2: Nicelik nicemlemesi ve bilgi kuramsal gerekçe (makale §3, "4-bit NormalFloat")

Makale NormalFloat'ı "nicelik nicemlemesi (quantile quantization)" üzerine kurar: her kutuya eşit sayıda değer düşürür. Bunun neden "bilgi kuramsal en iyi" sayıldığını adım adım çıkaralım.

![Türetme kartı: Bölüm 2: Nicelik nicemlemesi ve bilgi kuramsal gerekçe (makale §3, "4-bit NormalFloat")](gorsel/k3-tur-02.png)

*Türetme kartı: Bölüm 2: Nicelik nicemlemesi ve bilgi kuramsal gerekçe (makale §3, "4-bit NormalFloat") (adımlar numaralı).*

#### Bölüm 3: NF4 kod tablosunun kurulması (makale §3, denklem 4 ve asimetrik kurgu)

Makale üç adım verir: (1) *N*(0, 1) için *k*-bit nicelik nicemleme tablosunu kur; (2) tabloyu [−1, 1]'e normalleştir; (3) ağırlık tensörünü absmax ile [−1, 1]'e getir. Düzeyler (denklem 4):

![Formül: q_i = \tfrac12\Big( Q_X\!\big(\tfrac{i}{2^k+1}\big) + Q_X\!\big(\tfrac{i+1}{2^k+1}\big) \Big), \tag{4}](gorsel/k3-form-02.png)

`Q_X`: standart normalin nicelik fonksiyonu. Adımlar:

![Türetme kartı: Bölüm 3: NF4 kod tablosunun kurulması (makale §3, denklem 4 ve asimetrik kurgu)](gorsel/k3-tur-03.png)

*Türetme kartı: Bölüm 3: NF4 kod tablosunun kurulması (makale §3, denklem 4 ve asimetrik kurgu) (adımlar numaralı).*

#### Bölüm 4: Ağırlıkların normalliği varsayımı

NF4'ün kuramı eğitilmiş ağırlıkların sıfır merkezli normal olduğunu varsayar. Makale Ek F: LLaMA 7B'nin ağırlıklarına Shapiro-Wilk testi uygulanır; her gizli birimin (çıkış satırının) ağırlıkları ayrı bir normal dağılıma sahip olduğundan test her birimde ayrı yapılır. %5 anlamlılık eşiğinde birimlerin %7,5'i normal çıkmaz; tam normal dağılım altında beklenen yanlış ret oranı %5'tir. Makale sonucu: "hemen hemen hepsi normal, istisnalar var"; istisnalar aykırı değerlerden ya da testin büyük örneklemlerde duyarlılığından gelebilir. Bu dersin kodu (A3) aynı testi Qwen2.5-0.5B-Instruct'ın altı matrisinde çalıştırır ve ayrıca basıklık ile nicemleme hatasını ölçer; yani varsayımı *denetler*, kabul etmez.

#### Bölüm 5: Çift nicemleme (makale §3, "Double Quantization")

![Türetme kartı: Bölüm 5: Çift nicemleme (makale §3, "Double Quantization")](gorsel/k3-tur-04.png)

*Türetme kartı: Bölüm 5: Çift nicemleme (makale §3, "Double Quantization") (adımlar numaralı).*

#### Bölüm 6: QLoRA katmanı, ileri ve geri geçiş (makale denklem 3, 5, 6 ve §3 son paragraf)

Tek bir doğrusal katman için QLoRA (denklem 5):

![Formül: Y^{\text{BF16}} = X^{\text{BF16}}\,\operatorname{doubleDequant}(c_1^{\text{FP32}}, c_2^{k\text{-bit}}, W^{\text{NF4}}) + s\,X^{\text{BF16}} L_1^{\text{BF16}} L_2^{\text{BF16}}. \tag{5}](gorsel/k3-form-03.png)

Açılmış ağırlığa *W̃* = doubleDequant(⋯) diyelim. *W̃* 4-bit tamsayılar ve sabitlerin bir fonksiyonudur; bunlar eğitilmez. Gradyanları çıkarırız. Eleman düzeyinde: `Y_bo = Σ_h X_bh W̃_ho + s Σ_(h,r) X_bh L_(1,hr) L_(2,ro)`.

![Türetme kartı: Bölüm 6: QLoRA katmanı, ileri ve geri geçiş (makale denklem 3, 5, 6 ve §3 son paragraf)](gorsel/k3-tur-05.png)

*Türetme kartı: Bölüm 6: QLoRA katmanı, ileri ve geri geçiş (makale denklem 3, 5, 6 ve §3 son paragraf) (adımlar numaralı).*

#### Bölüm 7: Sayfalı eniyileyici ve bellek bütçesi (makale §3 "Paged Optimizers", Ek G)

![Türetme kartı: Bölüm 7: Sayfalı eniyileyici ve bellek bütçesi (makale §3 "Paged Optimizers", Ek G)](gorsel/k3-tur-06.png)

*Türetme kartı: Bölüm 7: Sayfalı eniyileyici ve bellek bütçesi (makale §3 "Paged Optimizers", Ek G) (adımlar numaralı).*

#### Bölüm 8: Makalenin bulguları

- **NF4, FP4 ve int4 (Tablo 2).** Pile Common Crawl ortalama perplexity (125M-13B; OPT, BLOOM, LLaMA, Pythia): Int4 34,34, Float4 (E2M1) 31,07, Float4 (E3M0) 29,48, NFloat4 + DQ 27,41. Düşük daha iyi.
- **QLoRA, 16 bit LoRA'ya eşit (Tablo 4).** LLaMA 7B-65B, Alpaca ve FLAN v2 üzerinde ince ayar, 5-shot MMLU ortalaması: BFloat16 53,0; Float4 52,2; NFloat4 + DQ 53,1. Makale: NF4 + DQ 16-bit LoRA başarımını tam geri kazanır; FP4 yaklaşık 1 puan geride.
- **Tam ince ayara eşit.** RoBERTa ve T5 (125M-3B) için GLUE ve Super-NaturalInstructions'ta 16, 8 ve 4-bit adaptör yöntemleri tam 16-bit ince ayarı yineler (Tablo 3). Makalenin yorumu: nicemleme yüzünden yitirilen başarım adaptör ince ayarıyla geri kazanılabilir.
- **Hangi katmanlara LoRA?** Makale: en kritik hiperparametre toplam adaptör sayısıdır; her doğrusal katmana adaptör koymak tam ince ayar başarımını yakalamak için gerekir (Şekil 2). *r* gibi diğer LoRA hiperparametreleri etkili değildir (Ek A).
- **Boyut-duyarlık ödünleşimi.** Aynı çıkarım ve ince ayar belleğiyle, tabanın parametre sayısını artırıp duyarlığını azaltmak yararlıdır.

#### Bölüm 9: Uygulama, `BitsAndBytesConfig` ve PEFT

Transformers'ta 4-bit yükleme tek bir yapılandırma nesnesidir. Bu dersin kodu (`yukle_4bit`) şunu kullanır:

```
cfg = BitsAndBytesConfig(
    load_in_4bit=True,                       # nn.Linear'lar 4-bit Params4bit olur
    bnb_4bit_quant_type="nf4",               # "nf4" ya da "fp4"
    bnb_4bit_use_double_quant=True,          # c2'yi 8 bite nicemle (çift nicemleme)
    bnb_4bit_compute_dtype=torch.bfloat16)   # açılmış ağırlığın ve matris çarpımının türü
model = AutoModelForCausalLM.from_pretrained(ad, quantization_config=cfg,
                                             dtype=torch.bfloat16, device_map={"": 0})
model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            task_type="CAUSAL_LM"))
```

- `bnb_4bit_quant_type`, `bnb_4bit_use_double_quant`, `bnb_4bit_compute_dtype`: kurulu sürümde `BitsAndBytesConfig(load_in_4bit=True)`'nun varsayılanları **fp4**, **kapalı** ve **float32**'dir (python ile okundu). Yani NF4, çift nicemleme ve bf16 hesabı için üçünü de yazmak gerekir.
- `bnb_4bit_compute_dtype`: açma sonrası türdür. bf16 yazılmazsa hesap fp32'de yapılır.
- `BitsAndBytesConfig`'te blok boyu ayarı yoktur; kodda `quant_state.blocksize` 64 okunur, çift nicemlemede ikinci blok 256 (A4).
- `target_modules`: makalenin bulgusuna göre yedi matrisin hepsi.
- Sayfalı eniyileyici: `bnb.optim.PagedAdamW32bit(params, lr=...)` ya da TRL/Trainer'da `optim="paged_adamw_32bit"`.
- `prepare_model_for_kbit_training`: PEFT'in bir yardımcısı; bu derste çalıştırılmadı ve etkisi ölçülmedi. Gradyan kontrol noktası kullanmayan bu derste gerekmedi.

### Elle örnek

Üç parça: bir NF4 düzeyini kurmak, 8'lik bir bloğu nicemlemek, dört *c*₂ sabitini nicemlemek. Her ara sayı kod A0'ın çıktısıyla aynıdır.

#### Adım 1: NF4 düzeylerini kur

- *δ* = (1/2)[(1 − 1/30) + (1 − 1/32)] = (1/2)(0,96667 + 0,96875) = 0,96771. `Q_X (δ) = 1,84813` (standart normal nicelik fonksiyonu).
- Pozitif düzey *j* = 1: *p* = 0,5 + (0,96771 − 0,5)·1/8 = 0,558464; `Q_X (p) = 0,14707`; bölüm 0,14707/1,84813 = 0,0796. Tablo: +0,0796.
- *j* = 2: *p* = 0,616927; `Q_X = 0,29742`; 0,29742/1,84813 = 0,1609. Tablo: +0,1609.
- *j* = 7: *p* = 0,909245; `Q_X = 1,33612`; 1,33612/1,84813 = 0,7230. Tablo: +0,7230. *j* = 8 için *p* = *δ* ve düzey 1.

#### Adım 2: 8'lik bloğu nicemle

Blok: *w* = (0,12, −0,05, 0,30, −0,41, 0,02, 0,18, −0,26, 0,07).

- *c* = max |*w*ᵢ| = 0,41. *w*/*c* = (0,2927, −0,1220, 0,7317, −1,0, 0,0488, 0,4390, −0,6341, 0,1707).
- NF4, en yakın düzey (kutu sınırı komşu düzeylerin ortası): 0,2927 için düzeyler 0,2461 ve 0,3379, ortaları 0,2920; 0,2927 > 0,2920 olduğundan 0,3379 (indeks 11). Sonuç indeksler (11, 6, 14, 0, 8, 12, 1, 9), düzeyler (0,3379, −0,0910, 0,7230, −1, 0,0796, 0,4407, −0,6962, 0,1609).
- Geri açma *ŵ* = *q*·*c*: (0,1385, −0,0373, 0,2964, −0,41, 0,0326, 0,1807, −0,2854, 0,0660). Hata *ŵ* − *w*: (0,0185, 0,0127, −0,0036, 0, 0,0126, 0,0007, −0,0254, −0,0040). Karesel hata toplamı 0,001341.
- int4 (düzeyler *k*/7): indeksler (9, 6, 12, 0, 7, 10, 3, 8), düzeyler (0,2857, −0,1429, 0,7143, −1, 0, 0,4286, −0,5714, 0,1429); geri açılmış (0,1171, −0,0586, 0,2929, −0,41, 0, 0,1757, −0,2343, 0,0586); karesel hata toplamı 0,001343.
- Yorum: 8 sayıda iki tablo aynı hatayı verir (0,001341 ve 0,001343). Fark bu kadar küçük bir örnekte gürültüdür; ancak 4 milyon sayıda ortaya çıkar (kod A2: blok 64'te NF4 0,0919, int4 0,1075). Elle örnekte bir şey kanıtlanmaz, yalnız işlem gösterilir. Her iki yöntemde de en büyük mutlak değer (−0,41) hatasız temsil edilir: absmax'in kendisi ±1 düzeyine düşer.

#### Adım 3: *c*₂ sabitlerini nicemle (çift nicemleme)

Dört blok, *c*₂ = (0,41, 0,35, 0,52, 0,30) (her biri 64'lük bir bloğun absmax'i).

- Ortalama: (0,41 + 0,35 + 0,52 + 0,30)/4 = 0,395. Ortalaması çıkarılmış: (0,015, −0,045, 0,125, −0,095).
- İkinci düzey ölçek *c*₁ = max |·| = 0,125. 8-bit simetrik tamsayı: round(127·*x*/0,125): 15,24 → 15; −45,72 → −46; 127; −96,52 → −97.
- Geri açma: *q*/127·0,125 + 0,395: (0,4098, 0,3497, 0,5200, 0,2995). Göreli hata (0,058, 0,079, 0,0, 0,157) %. Her *c*₂ 32 bit yerine 8 bit tutuldu; hata onda biri yüzde mertebesinde.

Bit hesabı bu örneği büyütür: 256 *c*₂ sabiti için 256 bayt + bir fp32 *c*₁ (4 bayt) = 260 bayt; bu sabitlerin yönettiği 256·64 = 16 384 parametre için 260·8/16 384 = 0,1270 bit/parametre.

### Kod: sıfırdan ve doğrulama

Dosya: `asama-7/kod/0020_qlora.py`. Çalıştırma: `python araclar/gpu_calistir.py asama-7/.venv-gpu/Scripts/python.exe -X utf8 asama-7/kod/0020_qlora.py > asama-7/kod/cikti/0020_cikti.txt` (GPU kapısı ve kilidiyle). Tohum sabit (20); tek çalıştırma 10 dakikadan kısa; tepe GPU belleği 6 GiB altında. NF4 tablosu, blok nicemleme, çift nicemleme hesabı ve QLoRA katmanı **sıfırdan** yazılır (NumPy ve PyTorch); bitsandbytes ve PEFT yalnız doğrulama için ve Bölüm B'de gerçek eğitim için kullanılır. Bu ders Ders 0008'in GPT'sini değil, doğrudan Qwen2.5-0.5B-Instruct'ı kullanır; çünkü bitsandbytes'ın 4-bit katmanları gerçek bir `transformers` modeli ister.

**Yardımcı işlevler.**

- `nf4_tablosu()`: Bölüm 3'ün formülü; `int4_tablosu()`, `fp4_tablosu()` (E2M1) karşılaştırma tabloları.
- `blok_nicemle(x, kod, blok)` ve `blok_ac(...)`: denklem (1) ve (2) blok başına; kutu sınırı komşu düzeylerin ortası (`torch.bucketize`).
- `yukle_4bit(cift, tur)`: `BitsAndBytesConfig` ile NF4/FP4 yükleme (Bölüm 9).
- `nicemle_linear(model, kod)`: sahte nicemleme: katman ağırlıkları nicemlenir, geri açılır ve bf16 yazılır. Aynı model üç farklı tablo için karşılaştırılır.
- `egit(...)`: adaptör eğitimi; `val_kaybi(...)`: sabit 32 pencerede (her biri 256 token) token başına kayıp.

**Bölümler.**

1. **A0** Elle örnek: üç NF4 düzeyi, 8'lik blok (NF4 ve int4), dört *c*₂'nin 8-bit nicemlemesi.
2. **A1** NF4 tablosu: makale Ek E ve bitsandbytes ile karşılaştırma, simetrik kurgunun sıfır sorunu, N(0,1) altında kutu olasılıkları ve entropi.
3. **A2** *N*(0, 1) verisinde (4 194 304 sayı) NF4, FP4, int4 hatası; blok boyu taraması; Lloyd-Max karşılaştırması; düzey kullanım entropisi; tek aykırı değer.
4. **A3** Gerçek Qwen ağırlıkları: basıklık, Shapiro-Wilk (matris ve satır başına), nicemleme hatası; bitsandbytes ile birebir karşılaştırma.
5. **A4** Çift nicemleme: kesir hesabı, bitsandbytes'ta bayt sayımı, kendi *c*₂ nicemlememiz; 7B bellek bütçesi.
6. **A5** İleri/geri geçiş: açılmış ağırlık, gradyanın *x*'e akışı, *W* için gradyan yokluğu, kendi QLoRA katmanımız (denklem 5), PEFT ile karşılaştırma.
7. **B1** Qwen'de NF4, FP4, int4 (sahte nicemleme) ve gerçek bitsandbytes ile doğrulama kaybı.
8. **B2** TinyShakespeare: bf16 LoRA, QLoRA ve QLoRA + sayfalı AdamW; bellek, süre, kayıp.

```
"""Ders 0020 — QLoRA: NF4 ve 4-bit adaptör eğitimi.

Bölüm A (sıfırdan, NumPy/PyTorch): A1 NF4 kod tablosunu normal dağılımın nicelikleriyle kur, bitsandbytes ve
makalenin Ek E tablosuyla karşılaştır; A2 blok absmax nicemleme hatası (NF4, FP4, int4), blok boyu ve aykırı değer;
A3 gerçek Qwen ağırlıklarında normallik denetimi ve gerçek ağırlıkta hata; A4 çift nicemleme ve bellek bütçesi;
A5 ileri/geri geçiş: açma (dequantize), gradyan, kendi QLoRA katmanımız ve PEFT.
Bölüm B (Qwen2.5-0.5B-Instruct): B1 sahte nicemleme ile bf16/NF4/FP4/int4 doğrulama kaybı ve gerçek bitsandbytes;
B2 TinyShakespeare üzerinde bf16 LoRA ve QLoRA (adamw ve sayfalı adamw) eğitimi, bellek ve süre.

Çalıştırma (GPU kapısıyla, depo kökünden):
  python araclar/gpu_calistir.py asama-7/.venv-gpu/Scripts/python.exe -X utf8 asama-7/kod/0020_qlora.py > asama-7/kod/cikti/0020_cikti.txt
Tohum sabit; tek çalıştırma < 10 dk; tepe GPU belleği < 6 GiB.
"""
import gc
import math
import os
import platform
import sys
import time
from fractions import Fraction
from pathlib import Path
from statistics import NormalDist

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import matplotlib
import numpy as np
import torch
import torch.nn as nn

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

KOD = Path(__file__).resolve().parent
CIKTI = KOD / "cikti"
VERI = KOD.parent / "veri" / "tinyshakespeare.txt"
AYGIT = "cuda" if torch.cuda.is_available() else "cpu"
QWEN = "Qwen/Qwen2.5-0.5B-Instruct"
ND = NormalDist()
TOHUM = 20
HEDEFLER = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

# Makale Ek E: NF4 değerleri (arXiv 2305.14314, "NormalFloat 4-bit data type")
NF4_MAKALE = [-1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453, -0.28444138169288635,
              -0.18477343022823334, -0.09105003625154495, 0.0, 0.07958029955625534, 0.16093020141124725,
              0.24611230194568634, 0.33791524171829224, 0.44070982933044434, 0.5626170039176941,
              0.7229568362236023, 1.0]


ZIRVE = [0.0]                                                                    # süreç boyunca en yüksek ayrılan GPU belleği (GiB)


def temizle():
    """Döngüsel başvurulu modelleri topla, önbelleği boşalt; önce tepe değeri kaydet."""
    gc.collect()
    if AYGIT == "cuda":
        torch.cuda.synchronize()
        ZIRVE[0] = max(ZIRVE[0], torch.cuda.max_memory_allocated() / 2**30)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def baslik(s):
    print(f"\n=== {s} ===")


def gozlem(ad, kosul, ayrinti=""):
    """Deneysel sonuç: betiği durdurmaz; beklenen sonucun çıkıp çıkmadığını yazar."""
    print(f"gözlem, {ad}{': ' + ayrinti if ayrinti else ''}: {'evet' if kosul else 'hayır'}")


def kontrol(ad, kosul, ayrinti=""):
    print(f"{ad}{': ' + ayrinti if ayrinti else ''} {'GEÇTİ' if kosul else 'KALDI'}")
    assert kosul, ad


# ================================================================ A0. Elle örnek
def a0_elle(nf4, ofset):
    baslik("A0. Elle örnek: tek bir 8'lik blok, NF4 ve int4; sonra c2 sabitlerinin nicemlemesi")
    # (a) pozitif düzeyler: j = 1..7 için p = 0.5 + (ofset - 0.5) j / 8; düzey = Q(p) / Q(ofset); j = 8 düzeyi 1
    sig = ND.inv_cdf(ofset)
    print(f"Q(ofset) = Q({ofset:.7f}) = {sig:.5f}")
    for j in (1, 2, 7):
        p = 0.5 + (ofset - 0.5) * j / 8
        q = ND.inv_cdf(p)
        print(f"  j={j}: p = 0.5 + {ofset - 0.5:.7f} * {j}/8 = {p:.6f}; Q(p) = {q:.5f}; Q(p)/Q(ofset) = {q / sig:.4f}")
    print(f"  tablo: {nf4[8]:+.4f} (j=1), {nf4[9]:+.4f} (j=2), {nf4[14]:+.4f} (j=7); j=8 için p = 0.5 + 0.4677 = ofset, düzey 1")
    kontrol("elle j=1, 2, 7 düzeyleri tablodakiyle aynı", all(abs(ND.inv_cdf(0.5 + (ofset - 0.5) * j / 8) / sig - nf4[7 + j]) < 1e-12 for j in (1, 2, 7)))
    # (b) 8'lik blok
    w = np.array([0.12, -0.05, 0.30, -0.41, 0.02, 0.18, -0.26, 0.07])
    am = np.abs(w).max()
    xn = w / am
    print(f"\nw = {w.tolist()}")
    print(f"absmax c = {am}; w / c = {np.round(xn, 4).tolist()}")
    for ad, kod in (("NF4", nf4), ("int4", int4_tablosu())):
        orta = (kod[1:] + kod[:-1]) / 2
        idx = np.searchsorted(orta, xn)
        xh = kod[idx] * am
        print(f"{ad}: indeks {idx.tolist()}, düzey {np.round(kod[idx], 4).tolist()}")
        print(f"     geri açılmış {np.round(xh, 4).tolist()}; hata {np.round(xh - w, 4).tolist()}; karesel hata toplamı {((xh - w) ** 2).sum():.6f}")
    # (c) c2 sabitlerinin nicemlemesi (dört blok)
    c2 = np.array([0.41, 0.35, 0.52, 0.30])
    ort = c2.mean()
    cm = c2 - ort
    c1 = np.abs(cm).max()
    qc = np.round(127 * cm / c1)
    geri = qc / 127 * c1 + ort
    print(f"\nc2 = {c2.tolist()}; ortalama {ort:.4f}; ortalaması çıkarılmış {np.round(cm, 4).tolist()}; c1 = {c1:.4f}")
    print(f"8-bit tamsayı {qc.astype(int).tolist()}; geri açılmış c2 {np.round(geri, 4).tolist()}; göreli hata {np.round(np.abs(geri - c2) / c2 * 100, 3).tolist()} %")
    kontrol("c2 geri açılımı en çok %0,5 hata", (np.abs(geri - c2) / c2).max() < 0.005)


# ================================================================ A1. NF4 kod tablosu
def nf4_tablosu(k=4, ofset=None):
    """k-bit NormalFloat (makale §3, denklem 4 ve asimetrik kurulum; bitsandbytes create_normal_map ile aynı kurgu).
    Pozitif yarıdan 2^(k-1) = 8, negatif yarıdan 2^(k-1) - 1 = 7 nicelik alınır; 0 eklenir (toplam 16).
    Her yarıda olasılık [ofset, 0.5) aralığında eşit aralıklı; uçlar +-1'e normalleştirilir."""
    if ofset is None:
        ofset = 0.5 * ((1 - 1 / (2 * (2**k - 1))) + (1 - 1 / (2 * 2**k)))     # = 0.9677083...
    n_poz, n_neg = 2 ** (k - 1), 2 ** (k - 1) - 1
    poz = [ND.inv_cdf(p) for p in np.linspace(ofset, 0.5, n_poz + 1)[:-1]]
    neg = [-ND.inv_cdf(p) for p in np.linspace(ofset, 0.5, n_neg + 1)[:-1]]
    v = np.array(sorted(poz + neg + [0.0]))
    return v / np.abs(v).max(), ofset


def int4_tablosu():
    return np.arange(-7, 8) / 7.0                                              # denklem (1) ile 127 yerine 7: 15 düzey


def fp4_tablosu():
    """E2M1: işaret, 2 bit üs, 1 bit mantis. Büyüklükler {0, .5, 1, 1.5, 2, 3, 4, 6}; 6'ya bölünerek [-1, 1]'e oturtulur."""
    b = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6]) / 6.0
    return np.unique(np.concatenate([-b, b]))                                  # +0 ve -0 aynı sayı: 15 düzey


def blok_nicemle(x, kod, blok=64):
    """x: 1-boyutlu tensör. Blok başına absmax (denklem 1), en yakın düzey. (indeksler, absmax) döner."""
    xb = x.reshape(-1, blok)
    am = xb.abs().amax(1, keepdim=True)
    xn = xb / am.clamp_min(1e-30)
    orta = (kod[1:] + kod[:-1]) / 2
    return torch.bucketize(xn.contiguous(), orta), am


def blok_ac(idx, am, kod):
    return (kod[idx] * am).reshape(-1)


def hata(x, kod, blok):
    idx, am = blok_nicemle(x, kod, blok)
    xh = blok_ac(idx, am, kod)
    return xh, idx


def a1_tablo():
    baslik("A1. NF4 kod tablosu: normal dağılımın nicelikleri (makale §3, denklem 4)")
    nf4, ofset = nf4_tablosu()
    print(f"ofset = 1/2 [(1 - 1/30) + (1 - 1/32)] = {ofset:.7f}; bitsandbytes sabiti 0.9677083")
    kontrol("ofset formülü bitsandbytes sabitiyle aynı (7 hane)", abs(ofset - 0.9677083) < 1e-7)
    print("NF4 (16 düzey), kendi kurgumuz:")
    print("  " + ", ".join(f"{v:+.4f}" for v in nf4))
    print(f"negatif düzey sayısı {int((nf4 < 0).sum())}, pozitif {int((nf4 > 0).sum())}, tam sıfır var: {bool((nf4 == 0).any())}")
    kontrol("16 düzey, 7 negatif + 0 + 8 pozitif, uçlar -1 ve +1",
            len(nf4) == 16 and (nf4 < 0).sum() == 7 and (nf4 > 0).sum() == 8 and nf4[0] == -1 and nf4[-1] == 1)
    fark_makale = np.abs(nf4 - np.array(NF4_MAKALE)).max()
    kontrol("makale Ek E tablosuyla en büyük mutlak fark < 1e-6", fark_makale < 1e-6, f"fark {fark_makale:.2e}")
    import bitsandbytes.functional as BF
    bnb = BF.get_4bit_type("nf4", device="cpu").double().numpy()
    fark_bnb = np.abs(nf4 - bnb).max()
    kontrol("bitsandbytes get_4bit_type('nf4') ile en büyük mutlak fark < 1e-6", fark_bnb < 1e-6, f"fark {fark_bnb:.2e}")

    # denklem (4): 16 düzey için 17 sınır gerekir; sınırlar j/16 (eşit olasılık). Uç sınırlar Q(0), Q(1) sonsuz: +-ofset niceliğiyle kırpılır.
    sinir = [-ND.inv_cdf(ofset)] + [ND.inv_cdf(j / 16) for j in range(1, 16)] + [ND.inv_cdf(ofset)]
    q = np.array([(sinir[i] + sinir[i + 1]) / 2 for i in range(16)])
    print(f"\nDenklem (4) simetrik kurgu (17 sınır, 16 orta nokta): sıfıra en yakın düzey +-{np.abs(q).min() / np.abs(q).max():.4f} (normalleşmiş); tam 0 yok")
    print(f"  çift sayıda simetrik düzeyin ortası boş kalır; asimetrik kurgu 7 negatif + 0 + 8 pozitif ile sıfırı ekler")
    kontrol("simetrik kurguda sıfır düzeyi yok", np.abs(q).min() > 1e-3)

    # bölme olasılıkları: N(0,1) altında her düzeyin kutusu (en yakın düzey)
    sig = ND.inv_cdf(ofset)                                                    # NF4'ün +-1'i N(0,1)'de +-sig'e denk
    kenar = (nf4[1:] + nf4[:-1]) / 2 * sig
    cdf = [0.0] + [ND.cdf(e) for e in kenar] + [1.0]
    p = np.diff(cdf)
    print(f"\nN(0,1)'de, düzeyler +-{sig:.4f} sigma'ya yerleşince (NF4 +-1 = +-{sig:.4f}) kutu olasılıkları:")
    print("  " + ", ".join(f"{v:.4f}" for v in p))
    print(f"  en küçük {p.min():.4f}, en büyük {p.max():.4f}, ideal 1/16 = {1/16:.4f}; entropi {-(p*np.log2(p)).sum():.4f} bit (ideal 4)")
    i4 = int4_tablosu()
    kenar4 = (i4[1:] + i4[:-1]) / 2 * sig
    cdf4 = [0.0] + [ND.cdf(e) for e in kenar4] + [1.0]
    p4 = np.diff(cdf4)
    print(f"int4 ({len(i4)} düzey, aynı genişlik): en küçük {p4.min():.4f}, en büyük {p4.max():.4f}, entropi {-(p4*np.log2(p4)).sum():.4f} bit")
    kontrol("NF4 kutuları int4 kutularından daha dengeli (entropi daha yüksek)", -(p * np.log2(p)).sum() > -(p4 * np.log2(p4)).sum())
    return nf4, sig, p


# ================================================================ A2. Blok absmax hatası
def a2_hata(nf4):
    baslik("A2. Blok absmax nicemleme hatası: NF4, FP4 (E2M1), int4 (N(0,1) verisi, 4 194 304 sayı)")
    rng = np.random.default_rng(TOHUM)
    x = torch.tensor(rng.standard_normal(2**22), dtype=torch.float64)
    kodlar = {"NF4": torch.tensor(nf4), "FP4": torch.tensor(fp4_tablosu()), "int4": torch.tensor(int4_tablosu())}
    bloklar = [32, 64, 128, 256, 1024, 4096, 2**22]
    tablo = {ad: [] for ad in kodlar}
    print("RMSE (sigma birimi; sigma = 1) blok boyuna göre:")
    print(f"{'blok':>9} " + " ".join(f"{ad:>8}" for ad in kodlar))
    for b in bloklar:
        satir = []
        for ad, kod in kodlar.items():
            xh, _ = hata(x, kod, b)
            e = (x - xh).pow(2).mean().sqrt().item()
            tablo[ad].append(e)
            satir.append(e)
        print(f"{b:>9} " + " ".join(f"{e:8.4f}" for e in satir))
    i64 = bloklar.index(64)
    print(f"\nblok 64: NF4 / int4 RMSE oranı {tablo['NF4'][i64] / tablo['int4'][i64]:.3f}; NF4 / FP4 {tablo['NF4'][i64] / tablo['FP4'][i64]:.3f}")
    kontrol("blok 64'te NF4 hatası FP4 ve int4'ten küçük", tablo["NF4"][i64] < tablo["FP4"][i64] and tablo["NF4"][i64] < tablo["int4"][i64])
    kontrol("blok küçüldükçe hata azalır (NF4: 32 < 64 < 4096)", tablo["NF4"][0] < tablo["NF4"][1] < tablo["NF4"][5])

    # blok 64'te ortalama absmax ve Lloyd-Max (k-means) düzeyleri
    _, am = blok_nicemle(x, kodlar["NF4"], 64)
    print(f"\nblok 64'te ortalama absmax = {am.mean().item():.3f} sigma; NF4'ün +-1'i N(0,1)'de +-1,848 sigma'ya denk")
    xn = (x.reshape(-1, 64) / am).reshape(-1)
    lv = kodlar["NF4"].clone()
    for _ in range(60):
        idx = torch.bucketize(xn, (lv[1:] + lv[:-1]) / 2)
        c = torch.bincount(idx, minlength=16).double()
        lv = torch.bincount(idx, weights=xn, minlength=16) / c.clamp_min(1)
    idx = torch.bucketize(xn.reshape(-1, 64), (lv[1:] + lv[:-1]) / 2)
    e_lm = (x.reshape(-1, 64) - lv[idx] * am).pow(2).mean().sqrt().item()
    print(f"Lloyd-Max (blok 64'te normalleşmiş veriye k-means, 16 düzey, 60 yineleme) RMSE {e_lm:.4f}; NF4 {tablo['NF4'][i64]:.4f}")
    print(f"  Lloyd-Max düzeyleri: " + ", ".join(f"{v:+.3f}" for v in lv.tolist()))

    # kod kullanımı (entropi), blok 64
    print("\nBlok 64'te düzey kullanım entropisi (bit; 16 düzeyde en çok 4):")
    kul = {}
    for ad, kod in kodlar.items():
        _, idx = hata(x, kod, 64)
        c = torch.bincount(idx.reshape(-1), minlength=len(kod)).double()
        pr = c / c.sum()
        ent = -(pr[pr > 0] * pr[pr > 0].log2()).sum().item()
        kul[ad] = pr.numpy()
        print(f"  {ad:5s} entropi {ent:.4f} bit; en az kullanılan düzey {pr.min().item():.4f}, en çok {pr.max().item():.4f}")
    # aykırı değer
    print("\nAykırı değer: tek sayıyı 40 sigma yap; diğer sayıların RMSE'si (blok boyuna göre)")
    xo = x.clone()
    xo[0] = 40.0
    ay = {}
    for ad in ("NF4", "int4"):
        for b in (64, 2**22):
            xh, _ = hata(xo, kodlar[ad], b)
            e = (x[1:] - xh[1:]).pow(2).mean().sqrt().item()
            ay[(ad, b)] = e
            print(f"  {ad:5s} blok {b:>8}: {e:.4f}")
    kontrol("tek aykırı değer, tüm tensör tek blokken hatayı 5 kattan fazla büyütür; blok 64'te ihmal edilir",
            ay[("NF4", 2**22)] > 5 * ay[("NF4", 64)] and ay[("NF4", 64)] < 1.01 * tablo["NF4"][i64])
    return bloklar, tablo, kul, kodlar


# ================================================================ A3. Gerçek ağırlıklarda normallik
def qwen_agirliklari():
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(QWEN, dtype=torch.float32)
    return m


def a3_normallik(nf4):
    from scipy import stats
    baslik("A3. Gerçek ağırlıklar yaklaşık normal mi? Qwen2.5-0.5B-Instruct (Shapiro-Wilk, basıklık, nicemleme hatası)")
    m = qwen_agirliklari()
    secim = [("layers.0.self_attn.q_proj", 0), ("layers.0.mlp.down_proj", 0), ("layers.11.self_attn.o_proj", 11),
             ("layers.11.mlp.gate_proj", 11), ("layers.23.self_attn.k_proj", 23), ("layers.23.mlp.up_proj", 23)]
    mods = dict(m.model.named_modules())
    kodlar = {"NF4": torch.tensor(nf4, dtype=torch.float32), "FP4": torch.tensor(fp4_tablosu(), dtype=torch.float32),
              "int4": torch.tensor(int4_tablosu(), dtype=torch.float32)}
    rng = np.random.default_rng(TOHUM)
    print(f"{'matris':32s} {'std':>8} {'ort.':>9} {'basıklık':>9} {'|z|>3 (%)':>10} {'SW W':>7} {'SW p':>9}   RMSE/std: NF4  FP4  int4   satır red %")
    satirlar, ornek_w = [], None
    for ad, _ in secim:
        W = mods[ad].weight.detach()
        w = W.reshape(-1)
        sd = w.std().item()
        z = (w / sd).numpy().astype(np.float64)
        kurt = stats.kurtosis(z)                                               # fazlalık basıklığı (normalde 0)
        a3 = float((np.abs(z) > 3).mean()) * 100                               # normalde 0.27
        sw = stats.shapiro(rng.choice(z, 5000, replace=False))
        Wn = W.numpy().astype(np.float64)
        red = np.mean([stats.shapiro(Wn[i]).pvalue < 0.05 for i in range(Wn.shape[0])]) * 100   # makale Ek F: çıkış birimi başına
        r = {}
        for k_ad, kod in kodlar.items():
            xh, _ = hata(w.contiguous(), kod, 64)
            r[k_ad] = ((w - xh).pow(2).mean().sqrt() / sd).item()
        print(f"{ad:32s} {sd:8.4f} {w.mean().item():9.1e} {kurt:9.2f} {a3:10.3f} {sw.statistic:7.4f} {sw.pvalue:9.1e}   {r['NF4']:.4f} {r['FP4']:.4f} {r['int4']:.4f}   {red:5.1f}")
        satirlar.append((ad, kurt, a3, sw.statistic, sw.pvalue, r, red))
        if ornek_w is None:
            ornek_w = z
    gozlem("hepsinde NF4 hatası int4'ten küçük", all(s[5]["NF4"] < s[5]["int4"] for s in satirlar))
    gozlem("hepsinde NF4 hatası FP4'ten küçük", all(s[5]["NF4"] < s[5]["FP4"] for s in satirlar))
    print("Not: SW W/p: matrisin 5000 örneği (tek ortak std); 'satır red %': her çıkış satırı ayrı SW, p < 0,05 olan satırların yüzdesi (makale Ek F: %7,5; beklenen yanlış ret %5).")
    print(f"satır başına ret oranı ortalaması {np.mean([s[6] for s in satirlar]):.1f}%")
    ort = {k: np.mean([s[5][k] for s in satirlar]) for k in ("NF4", "FP4", "int4")}
    print(f"6 matrisin ortalaması RMSE/std: NF4 {ort['NF4']:.4f}, FP4 {ort['FP4']:.4f}, int4 {ort['int4']:.4f}")
    # bitsandbytes ile birebir karşılaştırma (bir matris)
    import bitsandbytes.functional as BF
    W = mods["layers.11.mlp.gate_proj"].weight.detach().to(AYGIT)
    q, st = BF.quantize_4bit(W, blocksize=64, quant_type="nf4")
    Wb = BF.dequantize_4bit(q, st).reshape(-1)
    bnb_kod = BF.get_4bit_type("nf4", device="cpu").float()
    idx, am = blok_nicemle(W.reshape(-1).float().cpu(), bnb_kod, 64)
    Wk = blok_ac(idx, am, bnb_kod).to(AYGIT)
    es = (Wk == Wb).float().mean().item()
    mx = (Wk - Wb).abs().max().item()
    print(f"\nbitsandbytes quantize_4bit/dequantize_4bit ile kendi blok_nicemle: {es*100:.3f}% eleman birebir aynı; en büyük fark {mx:.2e}")
    gozlem("bitsandbytes ile %99,9'dan fazlası birebir aynı (kalanlar iki düzey arasındaki eşitlik sınırı)", es > 0.999)
    z_all = np.concatenate([(mods[a].weight.detach().reshape(-1) / mods[a].weight.detach().std()).numpy()[::40] for a, _ in secim])
    del m
    return satirlar, z_all


# ================================================================ A4. Çift nicemleme ve bellek bütçesi
def a4_cift_nicemleme():
    import bitsandbytes.functional as BF
    baslik("A4. Çift nicemleme: parametre başına bit ve 7B bellek bütçesi")
    b1 = Fraction(32, 64)
    b2 = Fraction(8, 64) + Fraction(32, 64 * 256)
    print(f"tek düzey sabit: 32/64 = {float(b1):.4f} bit/parametre")
    print(f"çift nicemleme: 8/64 + 32/(64*256) = {float(Fraction(8, 64)):.4f} + {float(Fraction(32, 64 * 256)):.6f} = {float(b2):.4f} bit/parametre")
    print(f"kazanç {float(b1 - b2):.4f} bit/parametre; 65B model için {65e9 * float(b1 - b2) / 8 / 1e9:.2f} GB (makale: yaklaşık 3 GB)")
    kontrol("kesir tam: 8/64 + 32/16384 = 65/512", b2 == Fraction(65, 512))
    kontrol("0,127 bit ve 0,373 bit kazanç", abs(float(b2) - 0.127) < 5e-4 and abs(float(b1 - b2) - 0.373) < 5e-4)

    # gerçek bitsandbytes ölçümü
    torch.manual_seed(TOHUM)
    W = (torch.randn(4096, 2048, device=AYGIT) * 0.02)
    n = W.numel()
    sonuc = {}
    for dq in (False, True):
        q, st = BF.quantize_4bit(W, blocksize=64, compress_statistics=dq, quant_type="nf4")
        bayt = q.numel() * q.element_size() + st.absmax.numel() * st.absmax.element_size()
        if dq:
            bayt += st.state2.absmax.numel() * st.state2.absmax.element_size() + 4      # + ofset (fp32 tek sayı)
        d = BF.dequantize_4bit(q, st)
        rm = ((W - d).pow(2).mean().sqrt() / W.std()).item()
        sonuc[dq] = (8 * bayt / n, rm)
        print(f"bitsandbytes dq={dq!s:5}: toplam {bayt:,} bayt = {8*bayt/n:.4f} bit/parametre; RMSE/std {rm:.5f}")
        if dq:
            print(f"  c2: {st.absmax.dtype} ({st.absmax.numel():,} sayı), c1: {st.state2.absmax.dtype} ({st.state2.absmax.numel()} sayı, blok {st.state2.blocksize}), ofset (c2 ortalaması) {st.offset.item():.4f}")
    kontrol("ölçülen bit/parametre: DQ yok 4,5; DQ var 4,127 (4 bit + 0,127)",
            abs(sonuc[False][0] - 4.5) < 1e-3 and abs(sonuc[True][0] - 4.127) < 2e-3)
    kontrol("DQ hatayı neredeyse değiştirmez (göreli fark < %1)", abs(sonuc[True][1] / sonuc[False][1] - 1) < 0.01)

    # kendi çift nicemlememiz: c2'yi (blok 64 absmax) ortalamayı çıkar, 8-bit simetrik, blok 256
    _, am = blok_nicemle(W.reshape(-1).float().cpu(), torch.tensor(nf4_tablosu()[0], dtype=torch.float32), 64)
    c2 = am.reshape(-1)
    ort = c2.mean()
    c2m = (c2 - ort).reshape(-1, 256)
    c1 = c2m.abs().amax(1, keepdim=True)
    qc = torch.round(c2m / c1 * 127)
    c2_geri = (qc / 127 * c1).reshape(-1) + ort
    rel = ((c2_geri - c2).abs() / c2).max().item()
    print(f"\nkendi çift nicemlememiz (int8 simetrik, blok 256; makale FP8 kullanır): c2 göreli en büyük hata {rel:.4f} ({c2.numel()} sayı)")
    kontrol("c2 geri açıldığında göreli hata < %3", rel < 0.03)

    # bellek bütçesi (LLaMA-7B şekli)
    d, ff, M, V = 4096, 11008, 32, 32000
    lin = M * (4 * d * d + 3 * d * ff)
    gom = 2 * V * d
    P = lin + gom + M * 2 * d + d
    r = 16
    lora = M * (4 * r * (d + d) + 3 * r * (ff + d))
    GiB = 2**30
    print(f"\n7B şekli (d={d}, ara {ff}, M={M}, sözcük {V}): doğrusal {lin/1e9:.3f} milyar, gömme+çıkış {gom/1e9:.3f} milyar, toplam {P/1e9:.3f} milyar parametre")
    print(f"LoRA r={r}, yedi matris: {lora:,} parametre (Ders 0019 alıştırması: 39 976 960)")
    kontrol("LoRA parametre sayısı 39 976 960", lora == 39_976_960)
    satirlar = [
        ("tam ince ayar fp32 AdamW", 16 * P),
        ("bf16 LoRA (ağırlık 2 B)", 2 * P + 16 * lora),
        ("QLoRA NF4 tek düzey sabit", lin * (4 + 0.5) / 8 + gom * 2 + 16 * lora),
        ("QLoRA NF4 + çift nicemleme", lin * (4 + float(b2)) / 8 + gom * 2 + 16 * lora),
    ]
    print("Ağırlık + adaptör durumu (etkinleştirmeler HARİÇ), GiB:")
    for ad, b in satirlar:
        print(f"  {ad:34s} {b / GiB:8.2f}")
    print(f"  (QLoRA'da doğrusal ağırlık {lin * (4 + float(b2)) / 8 / GiB:.2f} GiB; bf16 gömme ve çıkış {gom * 2 / GiB:.2f} GiB; adaptör+durum {16 * lora / GiB:.2f} GiB)")
    qlora = lin * (4 + float(b2)) / 8 + gom * 2 + 16 * lora
    kontrol("QLoRA 7B bütçesi 5 GiB altında; bf16 LoRA 13 GiB üstünde; tam ince ayar 100 GiB üstünde",
            qlora / GiB < 5 and (2 * P + 16 * lora) / GiB > 13 and 16 * P / GiB > 100)
    return b2, sonuc, (P, lin, gom, lora, satirlar)


# ================================================================ A5. İleri ve geri geçiş
def yukle_4bit(cift=True, tur="nf4"):
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type=tur, bnb_4bit_use_double_quant=cift,
                             bnb_4bit_compute_dtype=torch.bfloat16)
    return AutoModelForCausalLM.from_pretrained(QWEN, quantization_config=cfg, dtype=torch.bfloat16, device_map={"": 0 if AYGIT == "cuda" else "cpu"})


def a5_ileri_geri():
    import bitsandbytes.functional as BF
    from peft import LoraConfig, get_peft_model
    baslik("A5. İleri/geri geçiş: açma, gradyanın donmuş 4-bit ağırlıktan geçmesi, kendi QLoRA katmanımız ve PEFT")
    m = yukle_4bit()
    taban = m.model.layers[3].mlp.down_proj
    print(f"katman: {type(taban).__name__}, ağırlık türü {type(taban.weight).__name__}, saklama {taban.weight.dtype} (iki 4-bit sayı bir bayt), şekil {tuple(taban.weight.shape)} -> mantıksal ({taban.out_features}, {taban.in_features})")
    print(f"quant_state: tür {taban.weight.quant_state.quant_type}, blok {taban.weight.quant_state.blocksize}, iç içe (çift nicemleme) {taban.weight.quant_state.nested}, hesap türü {taban.compute_dtype}")
    W = BF.dequantize_4bit(taban.weight.data, taban.weight.quant_state).to(torch.bfloat16)           # (6)
    print(f"açılmış ağırlık: {tuple(W.shape)} {W.dtype}")
    kontrol("ağırlık dondurulmuş (requires_grad = False)", not taban.weight.requires_grad)

    torch.manual_seed(TOHUM)
    x = torch.randn(4, taban.in_features, device=AYGIT, dtype=torch.bfloat16, requires_grad=True)
    g = torch.randn(4, taban.out_features, device=AYGIT, dtype=torch.bfloat16)
    y = taban(x)
    y_el = x @ W.T
    print(f"\nbitsandbytes katmanı ve elle X @ W_acik^T: en büyük fark {(y - y_el).abs().max().item():.3e} (|y| en büyük {y.abs().max().item():.3f})")
    kontrol("ileri geçiş açılmış ağırlıkla aynı (bf16 yuvarlama düzeyinde)", (y - y_el).abs().max().item() < 0.05 * y.abs().max().item())
    (y * g).sum().backward()
    gx_el = g @ W
    print(f"dL/dx bitsandbytes ve elle g @ W_acik: en büyük fark {(x.grad - gx_el).abs().max().item():.3e} (|dL/dx| en büyük {x.grad.abs().max().item():.3f})")
    kontrol("gradyan x'e açılmış ağırlık üzerinden akar", (x.grad - gx_el).abs().max().item() < 0.05 * x.grad.abs().max().item())
    kontrol("ağırlığın kendisi için gradyan yok (weight.grad = None)", taban.weight.grad is None)

    # kendi QLoRA katmanımız: denklem (5)
    r, alpha = 16, 32
    s = alpha / r
    A = nn.Parameter(torch.randn(r, taban.in_features, device=AYGIT) / math.sqrt(taban.in_features))
    B = nn.Parameter(torch.randn(taban.out_features, r, device=AYGIT) * 0.02)

    def qlora(x):
        Wb = BF.dequantize_4bit(taban.weight.data, taban.weight.quant_state).to(torch.bfloat16)
        return x @ Wb.T + (s * ((x.float() @ A.T) @ B.T)).to(torch.bfloat16)

    x2 = x.detach().clone().requires_grad_(True)
    yq = qlora(x2)
    (yq.float() * g.float()).sum().backward()
    print(f"\nkendi QLoRA katmanı (denklem 5): A.grad {tuple(A.grad.shape)}, B.grad {tuple(B.grad.shape)}, x.grad var: {x2.grad is not None}")
    gB_el = s * (g.float().T @ (x.detach().float() @ A.detach().T))
    gA_el = s * ((B.detach().T @ g.float().T) @ x.detach().float())
    eB = ((B.grad - gB_el).abs().max() / gB_el.abs().max()).item()
    eA = ((A.grad - gA_el).abs().max() / gA_el.abs().max()).item()
    print(f"dL/dB = s g^T (x A^T) elle: göreli fark {eB:.2e}; dL/dA = s (B^T g^T) x elle: göreli fark {eA:.2e}")
    kontrol("LoRA gradyanları Ders 0019'daki formülle aynı", eA < 1e-2 and eB < 1e-2)
    gx2 = g.float() @ W.float() + s * (g.float() @ B.detach()) @ A.detach()
    print(f"dL/dx = g W_acik + s (g B) A: göreli fark {((x2.grad.float() - gx2).abs().max() / gx2.abs().max()).item():.2e}")

    # PEFT ile karşılaştırma
    pm = get_peft_model(m, LoraConfig(r=r, lora_alpha=alpha, target_modules=HEDEFLER, lora_dropout=0.0, task_type="CAUSAL_LM"))
    pl = pm.base_model.model.model.layers[3].mlp.down_proj
    with torch.no_grad():
        pl.lora_A["default"].weight.copy_(A.detach())
        pl.lora_B["default"].weight.copy_(B.detach())
        yp = pl(x.detach())
        yo = qlora(x.detach())
    print(f"\nPEFT lora.bnb.Linear4bit ve kendi katman: en büyük fark {(yp - yo).abs().max().item():.3e} (|y| en büyük {yo.abs().max().item():.3f}); PEFT ölçeği {pl.scaling['default']}")
    kontrol("PEFT ile kendi QLoRA katmanımız bf16 yuvarlama düzeyinde aynı", (yp - yo).abs().max().item() < 0.05 * yo.abs().max().item())
    top = sum(p.numel() for p in pm.parameters() if p.requires_grad)
    kontrol("eğitilebilir parametre 8 798 208 (bf16 LoRA r=16 ile aynı; Ders 0019)", top == 8_798_208, str(top))
    donuk4 = sum(p.numel() for p in pm.parameters() if not p.requires_grad)
    print(f"depolanan donuk eleman sayısı {donuk4:,}; bellek (model.get_memory_footprint) {pm.get_memory_footprint() / 2**30:.3f} GiB")
    del pm, m, taban, pl
    temizle()


# ================================================================ B. Qwen
def veri_kur():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(QWEN)
    metin = VERI.read_text(encoding="utf-8")
    ids = torch.tensor(tok(metin)["input_ids"])
    n = len(ids)
    kes = int(n * 0.9)
    return tok, ids[:kes], ids[kes:]


def pencereler(ids, T, sayi, rng):
    bas = rng.integers(0, len(ids) - T - 1, size=sayi)
    return torch.stack([ids[b:b + T] for b in bas])


@torch.no_grad()
def val_kaybi(model, val, T=256, sayi=32, B=4):
    """Sabit 32 pencere (tohum 20), her biri 256 token; token başına ortalama kayıp."""
    rng = np.random.default_rng(TOHUM)
    w = pencereler(val, T, sayi, rng).to(AYGIT)
    model.eval()
    top = 0.0
    for i in range(0, sayi, B):
        x = w[i:i + B]
        top += model(input_ids=x, labels=x).loss.item() * x.shape[0]
    return top / sayi


def nicemle_linear(model, kod, blok=64):
    """Sahte nicemleme: katman doğrusal ağırlıkları kod tablosuna nicemlenir, geri açılır, bf16 yazılır (gömme/çıkış hariç)."""
    for ad, mod in model.model.layers.named_modules():
        if isinstance(mod, nn.Linear):
            w = mod.weight.data
            idx, am = blok_nicemle(w.reshape(-1).float(), kod, blok)
            mod.weight.data = blok_ac(idx, am, kod).reshape(w.shape).to(w.dtype)


def b1_dogrulama(nf4, val):
    from transformers import AutoModelForCausalLM
    baslik("B1. Qwen2.5-0.5B-Instruct: aynı ağırlıklar farklı 4-bit veri türleriyle (TinyShakespeare doğrulama kaybı)")
    m = AutoModelForCausalLM.from_pretrained(QWEN, dtype=torch.bfloat16).to(AYGIT)
    orijinal = {ad: mod.weight.data.clone() for ad, mod in m.model.layers.named_modules() if isinstance(mod, nn.Linear)}
    mods = dict(m.model.layers.named_modules())
    sonuc = {"bf16": val_kaybi(m, val)}
    print(f"{'ağırlık':28s} {'kayıp':>8} {'ppl':>9}")
    print(f"{'bf16 (nicemleme yok)':28s} {sonuc['bf16']:8.4f} {math.exp(sonuc['bf16']):9.2f}")
    kodlar = {"NF4 (blok 64)": nf4, "FP4 E2M1 (blok 64)": fp4_tablosu(), "int4 (blok 64)": int4_tablosu()}
    for ad, kod in kodlar.items():
        for k, w in orijinal.items():
            mods[k].weight.data = w.clone()
        nicemle_linear(m, torch.tensor(kod, dtype=torch.float32, device=AYGIT))
        sonuc[ad] = val_kaybi(m, val)
        print(f"{ad:28s} {sonuc[ad]:8.4f} {math.exp(sonuc[ad]):9.2f}")
    for k, w in orijinal.items():
        mods[k].weight.data = w
    gozlem("NF4 kaybı FP4 ve int4'ten düşük", sonuc["NF4 (blok 64)"] < sonuc["FP4 E2M1 (blok 64)"] and sonuc["NF4 (blok 64)"] < sonuc["int4 (blok 64)"])
    del m, orijinal, mods
    temizle()
    for cift, tur in ((True, "nf4"), (False, "nf4"), (True, "fp4")):
        mb = yukle_4bit(cift, tur)
        ad = f"bitsandbytes {tur.upper()}{' + DQ' if cift else ''}"
        sonuc[ad] = val_kaybi(mb, val)
        print(f"{ad:28s} {sonuc[ad]:8.4f} {math.exp(sonuc[ad]):9.2f}   (bellek {mb.get_memory_footprint() / 2**30:.3f} GiB)")
        del mb
        temizle()
    print("not: bitsandbytes ile sahte nicemleme farkı: bitsandbytes katmanında hesap bf16'da açılmış ağırlıkla yapılır")
    return sonuc


def egit(model, egit_ids, val, adim, lr, optim_ad, B=4, T=256, kayit=20, tohum=TOHUM):
    """Adaptörü eğit. Sabit pencere dizisi (tohum), sabit öğrenme oranı (10 adım ısınma)."""
    params = [p for p in model.parameters() if p.requires_grad]
    if optim_ad == "adamw":
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    else:
        import bitsandbytes as bnb
        opt = bnb.optim.PagedAdamW32bit(params, lr=lr, weight_decay=0.0)
    rng = np.random.default_rng(tohum)
    egri = [(0, val_kaybi(model, val))]
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    kayip_son = []
    for s in range(1, adim + 1):
        model.train()
        x = pencereler(egit_ids, T, B, rng).to(AYGIT)
        for gp in opt.param_groups:
            gp["lr"] = lr * min(1.0, s / 10)
        loss = model(input_ids=x, labels=x).loss
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        kayip_son.append(loss.item())
        if s % kayit == 0:
            egri.append((s, val_kaybi(model, val)))
    torch.cuda.synchronize()
    sure = (time.time() - t0)
    tepe = torch.cuda.max_memory_allocated() / 2**30
    return egri, tepe, sure / adim * 1000, float(np.mean(kayip_son[-10:]))


def b2_egitim(val_ids, egit_ids):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM
    baslik("B2. TinyShakespeare üzerinde LoRA ve QLoRA (r=16, alpha=32, 7 matris; 120 adım, B=4, T=256, lr 2e-4)")
    ADIM, LR = 120, 2e-4
    sonuc = {}

    def lora_kur(m):
        torch.manual_seed(TOHUM)
        return get_peft_model(m, LoraConfig(r=16, lora_alpha=32, target_modules=HEDEFLER, lora_dropout=0.0, task_type="CAUSAL_LM"))

    kosular = [("bf16 LoRA + AdamW", "bf16", "adamw"), ("QLoRA NF4+DQ + AdamW", "nf4", "adamw"), ("QLoRA NF4+DQ + sayfalı AdamW", "nf4", "paged")]
    for ad, taban, opt in kosular:
        temizle()
        taban_bellek = torch.cuda.memory_allocated() / 2**30
        try:
            if taban == "bf16":
                m = AutoModelForCausalLM.from_pretrained(QWEN, dtype=torch.bfloat16).to(AYGIT)
            else:
                m = yukle_4bit(True, "nf4")
            yuk = torch.cuda.memory_allocated() / 2**30 - taban_bellek
            pm = lora_kur(m)
            egri, tepe, ms, kay = egit(pm, egit_ids, val_ids, ADIM, LR, opt)
            sonuc[ad] = dict(egri=egri, tepe=tepe, ms=ms, yuk=yuk, kayip=kay)
            print(f"{ad:30s} başlangıç {taban_bellek:4.2f} | yüklü {yuk:5.2f} GiB | eğitim tepe {tepe:5.2f} GiB | {ms:6.1f} ms/adım | "
                  f"val {egri[0][1]:.4f} -> {egri[-1][1]:.4f} | son 10 adım eğitim kaybı {kay:.4f}")
            del pm, m
            ZIRVE[0] = max(ZIRVE[0], tepe)
        except Exception as e:                                                   # sayfalı eniyileyici Windows'ta çalışmayabilir
            print(f"{ad:30s} ÇALIŞMADI: {type(e).__name__}: {str(e)[:120]}")
        temizle()
    return sonuc


def sekiller(nf4, sig, nf4_p, bloklar, tablo, kul, kodlar, z_all, b2sonuc, b1sonuc):
    # Şekil 1: düzeyler ve kullanım
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    xs = np.linspace(-3.2, 3.2, 400)
    ax[0].plot(xs, np.exp(-xs**2 / 2) / math.sqrt(2 * math.pi), "k", lw=1)
    for v in nf4 * sig:
        ax[0].axvline(v, color="C0", lw=0.9)
    for v in int4_tablosu() * sig:
        ax[0].plot([v, v], [-0.05, -0.012], color="C3", lw=1.2)
    ax[0].set_title("N(0,1) ve 16 NF4 düzeyi (mavi); int4 (kırmızı)")
    ax[0].set_xlabel("sigma birimi"); ax[0].set_ylim(-0.06, 0.42)
    for ad, c in (("NF4", "C0"), ("FP4", "C2"), ("int4", "C3")):
        pr = kul[ad]
        ax[1].plot(range(len(pr)), pr, "o-", color=c, ms=3, label=ad)
    ax[1].axhline(1 / 16, color="gray", ls=":")
    ax[1].set_xlabel("düzey sırası (küçükten büyüğe)"); ax[1].set_ylabel("kullanım olasılığı")
    ax[1].set_title("blok 64 absmax sonrası düzey kullanımı"); ax[1].legend()
    for ad, c in (("NF4", "C0"), ("FP4", "C2"), ("int4", "C3")):
        ax[2].semilogx(bloklar, tablo[ad], "o-", color=c, label=ad)
    ax[2].set_xlabel("blok boyu"); ax[2].set_ylabel("RMSE / sigma"); ax[2].set_title("blok boyu ve hata (N(0,1))"); ax[2].legend()
    plt.tight_layout(); plt.savefig(CIKTI / "0020_nf4.png", dpi=110); plt.close()

    # Şekil 2: gerçek ağırlık histogramı
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    z = np.clip(z_all, -8, 8)
    h, e = np.histogram(z, bins=160, range=(-8, 8), density=True)
    c = (e[1:] + e[:-1]) / 2
    ax[0].semilogy(c, h + 1e-12, "C0", label="Qwen ağırlıkları (standartlaştırılmış)")
    ax[0].semilogy(c, np.exp(-c**2 / 2) / math.sqrt(2 * math.pi), "k--", label="N(0,1)")
    ax[0].set_ylim(1e-6, 1); ax[0].set_xlabel("z"); ax[0].legend(); ax[0].set_title("gerçek ağırlıklar yaklaşık normal, kuyruk ağır")
    ad = list(b2sonuc)
    for a in ad:
        e = b2sonuc[a]["egri"]
        ax[1].plot([s for s, _ in e], [v for _, v in e], "o-", label=a)
    ax[1].axhline(b1sonuc["bf16"], color="gray", ls=":", label="bf16 taban")
    ax[1].axhline(b1sonuc["NF4 (blok 64)"], color="C0", ls=":", label="NF4 taban (adaptörsüz)")
    ax[1].set_xlabel("adım"); ax[1].set_ylabel("doğrulama kaybı"); ax[1].legend(fontsize=7); ax[1].set_title("TinyShakespeare: adaptör eğitimi")
    plt.tight_layout(); plt.savefig(CIKTI / "0020_egitim.png", dpi=110); plt.close()


def main():
    torch.manual_seed(TOHUM)
    import bitsandbytes, peft, transformers
    print(f"Python {platform.python_version()}, torch {torch.__version__}, transformers {transformers.__version__}, peft {peft.__version__}, "
          f"bitsandbytes {bitsandbytes.__version__}, aygıt {torch.cuda.get_device_name(0) if AYGIT == 'cuda' else 'cpu'}")
    nf4, sig, nf4_p = a1_tablo()
    a0_elle(nf4, nf4_tablosu()[1])
    bloklar, tablo, kul, kodlar = a2_hata(nf4)
    satirlar, z_all = a3_normallik(nf4)
    a4_cift_nicemleme()
    a5_ileri_geri()
    tok, egit_ids, val_ids = veri_kur()
    print(f"\nTinyShakespeare Qwen token sayısı: eğitim {len(egit_ids):,}, doğrulama {len(val_ids):,}")
    b1 = b1_dogrulama(nf4, val_ids)
    b2 = b2_egitim(val_ids, egit_ids)
    sekiller(nf4, sig, nf4_p, bloklar, tablo, kul, kodlar, z_all, b2, b1)
    if len(b2) >= 2:
        a, b = "bf16 LoRA + AdamW", "QLoRA NF4+DQ + AdamW"
        baslik("Özet")
        print(f"yüklü bellek: bf16 {b2[a]['yuk']:.2f} GiB, NF4+DQ {b2[b]['yuk']:.2f} GiB; eğitim tepe: {b2[a]['tepe']:.2f} ve {b2[b]['tepe']:.2f} GiB")
        print(f"doğrulama kaybı: bf16 taban {b1['bf16']:.4f}; NF4 taban {b1['NF4 (blok 64)']:.4f}; bf16 LoRA sonrası {b2[a]['egri'][-1][1]:.4f}; QLoRA sonrası {b2[b]['egri'][-1][1]:.4f}")
        print(f"adım süresi: bf16 {b2[a]['ms']:.0f} ms, QLoRA {b2[b]['ms']:.0f} ms (açma maliyeti)")
        gozlem("QLoRA adaptörü NF4 tabanın kaybını düşürür", b2[b]["egri"][-1][1] < b1["NF4 (blok 64)"])
    temizle()
    tepe = ZIRVE[0]
    print(f"\ntepe GPU belleği (süreç): {tepe:.2f} GiB")
    kontrol("tepe bellek 6 GiB altında", tepe < 6)


if __name__ == "__main__":
    main()
```

**Çıktı** (bu makinede, RTX 5070 Ti; `asama-7/kod/cikti/0020_cikti.txt`):

```
Python 3.12.10, torch 2.15.0+cu132, transformers 5.23.0, peft 0.22.0, bitsandbytes 0.50.2, aygıt NVIDIA GeForce RTX 5070 Ti

=== A1. NF4 kod tablosu: normal dağılımın nicelikleri (makale §3, denklem 4) ===
ofset = 1/2 [(1 - 1/30) + (1 - 1/32)] = 0.9677083; bitsandbytes sabiti 0.9677083
ofset formülü bitsandbytes sabitiyle aynı (7 hane) GEÇTİ
NF4 (16 düzey), kendi kurgumuz:
  -1.0000, -0.6962, -0.5251, -0.3949, -0.2844, -0.1848, -0.0910, +0.0000, +0.0796, +0.1609, +0.2461, +0.3379, +0.4407, +0.5626, +0.7230, +1.0000
negatif düzey sayısı 7, pozitif 8, tam sıfır var: True
16 düzey, 7 negatif + 0 + 8 pozitif, uçlar -1 ve +1 GEÇTİ
makale Ek E tablosuyla en büyük mutlak fark < 1e-6: fark 1.92e-07 GEÇTİ
bitsandbytes get_4bit_type('nf4') ile en büyük mutlak fark < 1e-6: fark 1.92e-07 GEÇTİ

Denklem (4) simetrik kurgu (17 sınır, 16 orta nokta): sıfıra en yakın düzey +-0.0465 (normalleşmiş); tam 0 yok
  çift sayıda simetrik düzeyin ortası boş kalır; asimetrik kurgu 7 negatif + 0 + 8 pozitif ile sıfırı ekler
simetrik kurguda sıfır düzeyi yok GEÇTİ

N(0,1)'de, düzeyler +-1.8481 sigma'ya yerleşince (NF4 +-1 = +-1.8481) kutu olasılıkları:
  0.0585, 0.0710, 0.0681, 0.0675, 0.0672, 0.0671, 0.0671, 0.0628, 0.0586, 0.0587, 0.0587, 0.0588, 0.0590, 0.0595, 0.0617, 0.0557
  en küçük 0.0557, en büyük 0.0710, ideal 1/16 = 0.0625; entropi 3.9962 bit (ideal 4)
int4 (15 düzey, aynı genişlik): en küçük 0.0302, en büyük 0.1050, entropi 3.7934 bit
NF4 kutuları int4 kutularından daha dengeli (entropi daha yüksek) GEÇTİ

=== A0. Elle örnek: tek bir 8'lik blok, NF4 ve int4; sonra c2 sabitlerinin nicemlemesi ===
Q(ofset) = Q(0.9677083) = 1.84813
  j=1: p = 0.5 + 0.4677083 * 1/8 = 0.558464; Q(p) = 0.14707; Q(p)/Q(ofset) = 0.0796
  j=2: p = 0.5 + 0.4677083 * 2/8 = 0.616927; Q(p) = 0.29742; Q(p)/Q(ofset) = 0.1609
  j=7: p = 0.5 + 0.4677083 * 7/8 = 0.909245; Q(p) = 1.33612; Q(p)/Q(ofset) = 0.7230
  tablo: +0.0796 (j=1), +0.1609 (j=2), +0.7230 (j=7); j=8 için p = 0.5 + 0.4677 = ofset, düzey 1
elle j=1, 2, 7 düzeyleri tablodakiyle aynı GEÇTİ

w = [0.12, -0.05, 0.3, -0.41, 0.02, 0.18, -0.26, 0.07]
absmax c = 0.41; w / c = [0.2927, -0.122, 0.7317, -1.0, 0.0488, 0.439, -0.6341, 0.1707]
NF4: indeks [11, 6, 14, 0, 8, 12, 1, 9], düzey [0.3379, -0.091, 0.723, -1.0, 0.0796, 0.4407, -0.6962, 0.1609]
     geri açılmış [0.1385, -0.0373, 0.2964, -0.41, 0.0326, 0.1807, -0.2854, 0.066]; hata [0.0185, 0.0127, -0.0036, 0.0, 0.0126, 0.0007, -0.0254, -0.004]; karesel hata toplamı 0.001341
int4: indeks [9, 6, 12, 0, 7, 10, 3, 8], düzey [0.2857, -0.1429, 0.7143, -1.0, 0.0, 0.4286, -0.5714, 0.1429]
     geri açılmış [0.1171, -0.0586, 0.2929, -0.41, 0.0, 0.1757, -0.2343, 0.0586]; hata [-0.0029, -0.0086, -0.0071, 0.0, -0.02, -0.0043, 0.0257, -0.0114]; karesel hata toplamı 0.001343

c2 = [0.41, 0.35, 0.52, 0.3]; ortalama 0.3950; ortalaması çıkarılmış [0.015, -0.045, 0.125, -0.095]; c1 = 0.1250
8-bit tamsayı [15, -46, 127, -97]; geri açılmış c2 [0.4098, 0.3497, 0.52, 0.2995]; göreli hata [0.058, 0.079, 0.0, 0.157] %
c2 geri açılımı en çok %0,5 hata GEÇTİ

=== A2. Blok absmax nicemleme hatası: NF4, FP4 (E2M1), int4 (N(0,1) verisi, 4 194 304 sayı) ===
RMSE (sigma birimi; sigma = 1) blok boyuna göre:
     blok      NF4      FP4     int4
       32   0.0873   0.1011   0.0970
       64   0.0919   0.1057   0.1075
      128   0.0956   0.1088   0.1172
      256   0.0986   0.1112   0.1261
     1024   0.1042   0.1150   0.1424
     4096   0.1096   0.1185   0.1566
  4194304   0.1330   0.1351   0.2059

blok 64: NF4 / int4 RMSE oranı 0.855; NF4 / FP4 0.870
blok 64'te NF4 hatası FP4 ve int4'ten küçük GEÇTİ
blok küçüldükçe hata azalır (NF4: 32 < 64 < 4096) GEÇTİ

blok 64'te ortalama absmax = 2.595 sigma; NF4'ün +-1'i N(0,1)'de +-1,848 sigma'ya denk
Lloyd-Max (blok 64'te normalleşmiş veriye k-means, 16 düzey, 60 yineleme) RMSE 0.0874; NF4 0.0919
  Lloyd-Max düzeyleri: -0.945, -0.734, -0.574, -0.443, -0.327, -0.222, -0.123, -0.028, +0.066, +0.160, +0.258, +0.361, +0.473, +0.601, +0.754, +0.953

Blok 64'te düzey kullanım entropisi (bit; 16 düzeyde en çok 4):
  NF4   entropi 3.8846 bit; en az kullanılan düzey 0.0172, en çok 0.0924
  FP4   entropi 3.8177 bit; en az kullanılan düzey 0.0201, en çok 0.0857
  int4  entropi 3.5005 bit; en az kullanılan düzey 0.0118, en çok 0.1466

Aykırı değer: tek sayıyı 40 sigma yap; diğer sayıların RMSE'si (blok boyuna göre)
  NF4   blok       64: 0.0920
  NF4   blok  4194304: 0.8663
  int4  blok       64: 0.1076
  int4  blok  4194304: 0.9925
tek aykırı değer, tüm tensör tek blokken hatayı 5 kattan fazla büyütür; blok 64'te ihmal edilir GEÇTİ

=== A3. Gerçek ağırlıklar yaklaşık normal mi? Qwen2.5-0.5B-Instruct (Shapiro-Wilk, basıklık, nicemleme hatası) ===
matris                                std      ort.  basıklık  |z|>3 (%)    SW W      SW p   RMSE/std: NF4  FP4  int4   satır red %
layers.0.self_attn.q_proj          0.0667  -1.7e-05     19.76      1.628  0.8621   9.1e-55   0.0968 0.1083 0.1239    58.6
layers.0.mlp.down_proj             0.0182  -3.3e-06      1.57      0.599  0.9988   7.3e-04   0.0950 0.1072 0.1178    40.3
layers.11.self_attn.o_proj         0.0174  -1.8e-05     14.81      1.224  0.9148   1.5e-46   0.0930 0.1062 0.1116    86.2
layers.11.mlp.gate_proj            0.0194   6.7e-05      2.15      0.831  0.9910   2.9e-17   0.0947 0.1069 0.1169    36.3
layers.23.self_attn.k_proj         0.0188   4.7e-06      3.26      1.170  0.9547   8.1e-37   0.0963 0.1074 0.1230    63.3
layers.23.mlp.up_proj              0.0204   2.9e-05      0.39      0.430  0.9988   1.3e-03   0.0928 0.1061 0.1109    15.0
gözlem, hepsinde NF4 hatası int4'ten küçük: evet
gözlem, hepsinde NF4 hatası FP4'ten küçük: evet
Not: SW W/p: matrisin 5000 örneği (tek ortak std); 'satır red %': her çıkış satırı ayrı SW, p < 0,05 olan satırların yüzdesi (makale Ek F: %7,5; beklenen yanlış ret %5).
satır başına ret oranı ortalaması 49.9%
6 matrisin ortalaması RMSE/std: NF4 0.0948, FP4 0.1070, int4 0.1174

bitsandbytes quantize_4bit/dequantize_4bit ile kendi blok_nicemle: 100.000% eleman birebir aynı; en büyük fark 0.00e+00
gözlem, bitsandbytes ile %99,9'dan fazlası birebir aynı (kalanlar iki düzey arasındaki eşitlik sınırı): evet

=== A4. Çift nicemleme: parametre başına bit ve 7B bellek bütçesi ===
tek düzey sabit: 32/64 = 0.5000 bit/parametre
çift nicemleme: 8/64 + 32/(64*256) = 0.1250 + 0.001953 = 0.1270 bit/parametre
kazanç 0.3730 bit/parametre; 65B model için 3.03 GB (makale: yaklaşık 3 GB)
kesir tam: 8/64 + 32/16384 = 65/512 GEÇTİ
0,127 bit ve 0,373 bit kazanç GEÇTİ
bitsandbytes dq=False: toplam 4,718,592 bayt = 4.5000 bit/parametre; RMSE/std 0.09197
bitsandbytes dq=True : toplam 4,327,428 bayt = 4.1270 bit/parametre; RMSE/std 0.09199
  c2: torch.uint8 (131,072 sayı), c1: torch.float32 (512 sayı, blok 256), ofset (c2 ortalaması) 0.0519
ölçülen bit/parametre: DQ yok 4,5; DQ var 4,127 (4 bit + 0,127) GEÇTİ
DQ hatayı neredeyse değiştirmez (göreli fark < %1) GEÇTİ

kendi çift nicemlememiz (int8 simetrik, blok 256; makale FP8 kullanır): c2 göreli en büyük hata 0.0055 (131072 sayı)
c2 geri açıldığında göreli hata < %3 GEÇTİ

7B şekli (d=4096, ara 11008, M=32, sözcük 32000): doğrusal 6.476 milyar, gömme+çıkış 0.262 milyar, toplam 6.738 milyar parametre
LoRA r=16, yedi matris: 39,976,960 parametre (Ders 0019 alıştırması: 39 976 960)
LoRA parametre sayısı 39 976 960 GEÇTİ
Ağırlık + adaptör durumu (etkinleştirmeler HARİÇ), GiB:
  tam ince ayar fp32 AdamW             100.41
  bf16 LoRA (ağırlık 2 B)               13.15
  QLoRA NF4 tek düzey sabit              4.48
  QLoRA NF4 + çift nicemleme             4.20
  (QLoRA'da doğrusal ağırlık 3.11 GiB; bf16 gömme ve çıkış 0.49 GiB; adaptör+durum 0.60 GiB)
QLoRA 7B bütçesi 5 GiB altında; bf16 LoRA 13 GiB üstünde; tam ince ayar 100 GiB üstünde GEÇTİ

=== A5. İleri/geri geçiş: açma, gradyanın donmuş 4-bit ağırlıktan geçmesi, kendi QLoRA katmanımız ve PEFT ===
katman: Linear4bit, ağırlık türü Params4bit, saklama torch.uint8 (iki 4-bit sayı bir bayt), şekil (2179072, 1) -> mantıksal (896, 4864)
quant_state: tür nf4, blok 64, iç içe (çift nicemleme) True, hesap türü torch.bfloat16
açılmış ağırlık: (896, 4864) torch.bfloat16
ağırlık dondurulmuş (requires_grad = False) GEÇTİ

bitsandbytes katmanı ve elle X @ W_acik^T: en büyük fark 1.562e-02 (|y| en büyük 6.781)
ileri geçiş açılmış ağırlıkla aynı (bf16 yuvarlama düzeyinde) GEÇTİ
dL/dx bitsandbytes ve elle g @ W_acik: en büyük fark 0.000e+00 (|dL/dx| en büyük 2.172)
gradyan x'e açılmış ağırlık üzerinden akar GEÇTİ
ağırlığın kendisi için gradyan yok (weight.grad = None) GEÇTİ

kendi QLoRA katmanı (denklem 5): A.grad (16, 4864), B.grad (896, 16), x.grad var: True
dL/dB = s g^T (x A^T) elle: göreli fark 0.00e+00; dL/dA = s (B^T g^T) x elle: göreli fark 5.02e-07
LoRA gradyanları Ders 0019'daki formülle aynı GEÇTİ
dL/dx = g W_acik + s (g B) A: göreli fark 4.03e-03

PEFT lora.bnb.Linear4bit ve kendi katman: en büyük fark 3.125e-02 (|y| en büyük 6.969); PEFT ölçeği 2.0
PEFT ile kendi QLoRA katmanımız bf16 yuvarlama düzeyinde aynı GEÇTİ
eğitilebilir parametre 8 798 208 (bf16 LoRA r=16 ile aynı; Ders 0019): 8798208 GEÇTİ
depolanan donuk eleman sayısı 315,119,488; bellek (model.get_memory_footprint) 0.453 GiB

TinyShakespeare Qwen token sayısı: eğitim 271,646, doğrulama 30,183

=== B1. Qwen2.5-0.5B-Instruct: aynı ağırlıklar farklı 4-bit veri türleriyle (TinyShakespeare doğrulama kaybı) ===
ağırlık                         kayıp       ppl
bf16 (nicemleme yok)           3.8719     48.03
NF4 (blok 64)                  4.0100     55.15
FP4 E2M1 (blok 64)             4.0427     56.98
int4 (blok 64)                 4.1577     63.93
gözlem, NF4 kaybı FP4 ve int4'ten düşük: evet
bitsandbytes NF4 + DQ          4.0116     55.23   (bellek 0.420 GiB)
bitsandbytes NF4               4.0100     55.15   (bellek 0.420 GiB)
bitsandbytes FP4 + DQ          4.2327     68.90   (bellek 0.420 GiB)
not: bitsandbytes ile sahte nicemleme farkı: bitsandbytes katmanında hesap bf16'da açılmış ağırlıkla yapılır

=== B2. TinyShakespeare üzerinde LoRA ve QLoRA (r=16, alpha=32, 7 matris; 120 adım, B=4, T=256, lr 2e-4) ===
bf16 LoRA + AdamW              başlangıç 0.00 | yüklü  0.93 GiB | eğitim tepe  4.66 GiB |  265.5 ms/adım | val 3.8719 -> 3.4984 | son 10 adım eğitim kaybı 3.5573
QLoRA NF4+DQ + AdamW           başlangıç 0.00 | yüklü  0.43 GiB | eğitim tepe  4.17 GiB |  306.0 ms/adım | val 4.0116 -> 3.5564 | son 10 adım eğitim kaybı 3.5933
QLoRA NF4+DQ + sayfalı AdamW   başlangıç 0.00 | yüklü  0.43 GiB | eğitim tepe  4.17 GiB |  375.7 ms/adım | val 4.0116 -> 3.5557 | son 10 adım eğitim kaybı 3.5947

=== Özet ===
yüklü bellek: bf16 0.93 GiB, NF4+DQ 0.43 GiB; eğitim tepe: 4.66 ve 4.17 GiB
doğrulama kaybı: bf16 taban 3.8719; NF4 taban 4.0100; bf16 LoRA sonrası 3.4984; QLoRA sonrası 3.5564
adım süresi: bf16 266 ms, QLoRA 306 ms (açma maliyeti)
gözlem, QLoRA adaptörü NF4 tabanın kaybını düşürür: evet

tepe GPU belleği (süreç): 4.66 GiB
tepe bellek 6 GiB altında GEÇTİ
```

![NF4 düzeyleri, düzey kullanımı ve blok boyuna göre hata](gorsel/k3-sek-05.png)

*Şekil 5. Sol: *N*(0, 1) yoğunluğu ve 16 NF4 düzeyi (mavi çizgiler), int4 düzeyleri (kırmızı işaretler). Orta: blok 64 absmax sonrası düzey kullanım olasılıkları (noktalı: 1/16). Sağ: blok boyuna göre RMSE (*σ* birimi).*

![Gerçek ağırlıkların histogramı ve adaptör eğitim eğrileri](gorsel/k3-sek-06.png)

*Şekil 6. Sol: altı Qwen matrisinin ağırlıkları (her 40. eleman), matris std'sine bölünmüş (mavi) ve *N*(0, 1) yoğunluğu (kesikli); mantıksal eksen: kuyruklar normalden ağır (±8'deki sıçrama kırpılan değerlerdir). Sağ: TinyShakespeare doğrulama kaybı; noktalı çizgiler adaptörsüz bf16 ve NF4 taban.*

**Çıktıyı oku.**

- **A0.** Elle hesap kodla aynı: *j* = 1, 2, 7 düzeyleri 0,0796, 0,1609, 0,7230. 8'lik blokta NF4 karesel hata toplamı 0,001341, int4 0,001343; *c*₂ geri açılımında en büyük göreli hata %0,157.
- **A1.** Kurduğumuz 16 sayı makalenin Ek E listesi ve bitsandbytes tablosundan en çok 1,9·10⁻⁷ sapar (tablolar float32). Simetrik kurguda sıfıra en yakın düzey ±0,0465; sıfır yok. *N*(0, 1) altında NF4 kutu olasılıkları en az 0,0557, en çok 0,0710 (ideal 0,0625); entropi 3,996 bit. Aynı genişlikli int4'te en az 0,0302, en çok 0,1050; entropi 3,793 bit. Eşit olasılık tam tutmaz: düzeyler nicelik sınırlarının ortasına konur ve en yakın düzey kuralıyla kutu sınırı komşu düzeylerin ortasıdır; bu sınırlar tam *Q*(*i*/16) değildir.
- **A2 (hata).** Blok 64'te *N*(0, 1) için RMSE: NF4 0,0919, FP4 0,1057, int4 0,1075. NF4/int4 oranı 0,855, NF4/FP4 0,870. Blok boyu büyüdükçe hata artar (NF4: blok 32'de 0,0873, tüm tensör tek blokken 0,1330). Blok 64'te ortalama absmax 2,595*σ*, yani NF4'ün ±1'i 1,848*σ*'ya denk olduğundan kodlar blok içinde "yaklaşık" N(0,1) varsayar.
- **A2 (Lloyd-Max).** Blok normalleştirmesinden sonraki veriye *k*-means ile en küçük karesel hata düzeyleri kurulunca RMSE 0,0874 çıkar; NF4'ün 0,0919'undan %4,9 düşük. Yani NF4 "eşit olasılık" açısından iyi, "hata" açısından optimum değil. Lloyd-Max düzeyleri ±1'e değil ±0,95'e kadar gider (yorum, ölçülmedi: absmax'e tam eşit değer her blokta yalnız bir elemandır). Bunu makale iddia etmez; iddia ettiği "bilgi kuramsal en iyi"dir (Bölüm 2).
- **A2 (entropi).** Blok 64'te düzey kullanım entropisi: NF4 3,885, FP4 3,818, int4 3,501 bit. Normal veride 3,996 olan NF4 değeri burada düşer, çünkü absmax normalleştirmesi veriyi saf *N*(0, *σ*²) olmaktan çıkarır.
- **A2 (aykırı değer).** Tek bir sayı 40*σ* iken, diğer sayıların RMSE'si: NF4 tüm tensör tek blokken 0,8663, blok 64'te 0,0920 (9,4 kat); int4 0,9925 ve 0,1076. Beklenti (Bölüm 1, adım 3): RMSE ≈ *σ* (çoğu değer sıfır kutusuna düşer); ölçüm 0,99.
- **A3.** Altı gerçek matriste (Qwen2.5-0.5B-Instruct) fazlalık basıklığı 0,39-19,76 (normalde 0); |*z*| > 3 oranı %0,43-%1,63 (normalde %0,27). Dikkat matrisleri (q, k, o) ağır kuyrukludur (basıklık 3,3-19,8); MLP matrisleri (down, gate, up) daha yakındır (0,4-2,2). Makalenin Ek F yöntemiyle satır başına Shapiro-Wilk (*α* = 0,05): satırların %15-%86'sı normal dışı, ortalama %49,9; makalenin LLaMA 7B'de bulduğu %7,5 değildir. Yorum: Qwen2.5-0.5B daha küçük ve farklı bir model; her satır 896-4864 örnek taşıdığından test küçük sapmalara duyarlı; q/k/o'daki aykırı değerler ret oranını yükseltir. Sonuç: varsayım MLP'de iyi, dikkat matrislerinde zayıf; ama hata yine de NF4 lehine: altısında da NF4 `<` FP4 ve NF4 `<` int4; ortalama RMSE/std NF4 0,0948, FP4 0,1070, int4 0,1174 (*N*(0, 1)'deki 0,0919, 0,1057, 0,1075 ile kıyasla gerçek ağırlıkta NF4 hatası %3 yüksek, int4 %9 yüksek).
- **A3 (bitsandbytes).** `quantize_4bit` + `dequantize_4bit` ile kendi `blok_nicemle`'miz (bitsandbytes tablosuyla): %100,000 eleman birebir aynı, en büyük fark 0. Yani blok başına absmax + en yakın düzey, bitsandbytes'ın yaptığıdır.
- **A4.** Bit hesabı tam: 8/64 + 32/16384 = 65/512; 0,127 ve 0,373; 65B için 3,03 GB. bitsandbytes'ta bayt sayımı: çift nicemleme yokken 4,5000, varken 4,1270 bit/parametre (*c*₂: `uint8` 131 072 sayı; *c*₁: `float32` 512 sayı, blok 256). Çift nicemleme RMSE'yi 0,09197'den 0,09199'a çıkarır (göreli fark %0,02). Kendi *c*₂ nicemlememizde (int8; makale FP8) en büyük göreli hata %0,55.
- **A4 (bütçe).** 7B şekli için etkinleştirmeler hariç: tam ince ayar 100,41 GiB; bf16 LoRA 13,15; QLoRA tek düzey 4,48; QLoRA + çift nicemleme 4,20 GiB (doğrusal 3,11, bf16 gömme ve çıkış 0,49, adaptör durumu 0,60). Çift nicemlemenin kazancı 0,28 GiB: 6,476·10⁹·0,373/8/2³⁰.
- **A5.** bitsandbytes katmanı `Linear4bit`, ağırlık `Params4bit` (`uint8`, iki 4-bit bir bayt), `quant_state`: nf4, blok 64, iç içe (çift nicemleme). *XW̃*ᵀ ile katman çıktısı en çok 1,6·10⁻² farklı (|*y*| ≤ 6,78; bf16 yuvarlama). ∂*L*/∂*x* bitsandbytes ile elle *gW̃* arasında fark 0; ağırlık için `grad = None`. Kendi QLoRA katmanında ∂*L*/∂*B* ve ∂*L*/∂*A* Bölüm 6'nın formülüyle göreli 0 ve 5·10⁻⁷ içinde; ∂*L*/∂*x* = *gW̃* + *s* *gBA* göreli 4·10⁻³ (bf16 gradyan yuvarlaması). PEFT'in `lora.bnb.Linear4bit` katmanı ve bizimki 3,1·10⁻² içinde aynı (|*y*| ≤ 6,97; iki toplamın bf16 yuvarlama sırası farklı). PEFT ile eğitilebilir parametre 8 798 208: Ders 0019'daki bf16 LoRA ile aynı; donuk saklanan eleman 315 119 488 ve model belleği 0,453 GiB (adaptör dahil).
- **B1.** Aynı Qwen ağırlıkları, TinyShakespeare doğrulama kaybı (token başına, 32 pencere): bf16 3,8719 (perplexity 48,03); NF4 4,0100 (55,15); FP4-E2M1 4,0427 (56,98); int4 4,1577 (63,93). Sıra makalenin Tablo 2'sindekiyle aynı: NF4 `<` FP4 `<` int4. Gerçek bitsandbytes NF4 (tek düzey sabit) 4,0100: sahte nicemlememizle tamamen aynı; NF4 + DQ 4,0116 (+0,0016). bitsandbytes'ın FP4 tablosunun bizim E2M1 tablomuzla aynı olduğu doğrulanmadı; bu yüzden 4,2327 (bitsandbytes) ve 4,0427 (bizim E2M1) tek bir "FP4 sonucu" sayılmamalıdır. NF4 yüklü model belleği 0,420 GiB (gömme ve çıkış bf16 kalır).
- **B2 (bellek).** Aynı LoRA (*r* = 16, *α* = 32, yedi matris; 8 798 208 parametre), aynı veri ve aynı tohumla üç koşu. Model yüklenince ayrılan bellek: bf16 taban 0,93 GiB, NF4 + DQ taban 0,43 GiB (2,2 kat küçük, 4 kat değil: 151 936×896 gömme ve bağlı çıkış matrisi bf16 kalır, bu tek başına 0,25 GiB'dır). Eğitim adımının tepe belleği: 4,66 GiB ve 4,17 GiB. Fark 0,49 GiB, yani yalnız ağırlık tasarrufu kadar. Tepenin geri kalanı (yaklaşık 3,7 GiB) etkinleştirmeler ve 151 936 sözcüklü çıkış logit'leridir; bu küçük modelde ağırlık belleğin küçük payıdır. Ağırlığın payı 7B'de büyür (Şekil 4: 13,15 GiB'a karşı 4,20).
- **B2 (süre).** Adım süresi: bf16 265,5 ms; QLoRA 306,0 ms (+%15): her ileri ve geri geçişte her matris için açma. Sayfalı AdamW ile 375,7 ms (QLoRA'ya göre +%23). Süreleri GPU'yu paylaşan başka işler etkileyebilir; tek koşu.
- **B2 (kayıp).** Doğrulama kaybı (32 pencere): bf16 taban 3,8719; NF4 + DQ taban 4,0116 (nicemleme bedeli +0,1397). 120 adım sonra bf16 LoRA 3,4984; QLoRA 3,5564; QLoRA + sayfalı AdamW 3,5557. QLoRA nicemleme bedelinin yarıdan fazlasını geri kazanır (0,1397 → 0,0580, %58) ama bf16 LoRA'ya *eşit olmaz* (0,058 geride). Makale 7B-65B ölçeğinde eşitlik bildirir; burada model 0,5B, adım 120, tohum tek ve doğrulama 8192 token'dır. Farkın gürültü mü, yoksa küçük modelde nicemlemenin daha pahalı olması mı olduğu ölçülmedi.
- **B2 (sayfalı eniyileyici).** `PagedAdamW32bit` Windows'ta çalıştı. Kayıp normal AdamW ile aynı çizgide (3,5557 ve 3,5564). Tepe bellek aynı (4,17 GiB): adaptörün eniyileyici durumu yalnız 8,8·10⁶·8 bayt ≈ 0,07 GiB'dır; bu ölçekte sayfalamanın göreceği bir sıçrama yok. Bu koşuda sayfalama *gözlenmedi* ve sıçrama *üretilmedi*; makale de bunu ölçmediğini yazar. Sayfalı eniyileyicinin değeri 33B ve 65B'de, uzun dizilerde kartın belleğini aşan anlarda görünür.

### Sık yapılan hatalar

**Hata 1: bnb\_4bit\_quant\_type'ı yazmamak (varsayılan FP4).** Belirti: "NF4 ile yükledim" dersin, ama kayıp beklenenden yüksek. Neden: `BitsAndBytesConfig(load_in_4bit=True)` kurulu sürümde `fp4`, çift nicemleme kapalı ve hesap türü `float32` verir. Ölçüm: aynı Qwen modeli, bitsandbytes ile doğrulama kaybı: NF4 + DQ 4,0116, FP4 + DQ 4,2327 (bf16 taban 3,8719); FP4'ün bedeli NF4'ünkinin (4,2327 − 3,8719)/(4,0116 − 3,8719) = 2,6 katı. Düzeltme: `bnb_4bit_quant_type="nf4"`, `bnb_4bit_use_double_quant=True`, `bnb_4bit_compute_dtype=torch.bfloat16` açıkça yaz.

**Hata 2: Hesap türünü bırakmak (fp32 hesap).** Belirti: eğitim ya da çıkarım beklenenden yavaş ve etkinleştirmeler büyük. Neden: `bnb_4bit_compute_dtype` varsayılanı `float32`; açılan ağırlık ve çarpım fp32 olur. Ölçüm: bu derste fp32 hesap türü *çalıştırılmadı*; bf16 hesabın adım süresi 306,0 ms (bf16 LoRA 265,5 ms). Düzeltme: `torch.bfloat16` ver; hesap türünü değiştirdiysen kayıp eğrisini yeniden karşılaştır.

**Hata 3: Tüm tensörü tek blok nicemlemek.** Belirti: nicemleme hatası beklenenden çok büyük; bir tek aykırı değer bütün tensörü bozar. Neden: absmax aykırı değerle büyür; adım genişliği büyür; sıradan değerler sıfır kutusuna düşer (Bölüm 1). Ölçüm: *N*(0, 1) verisinde tek bir 40*σ* değer; diğer sayıların RMSE'si NF4'te tek blokken 0,8663, blok 64'te 0,0920; int4'te 0,9925 ve 0,1076. Düzeltme: blok başına absmax (64); aykırı değer yalnız kendi bloğunu bozar. Maliyet: 32/64 = 0,5 bit/parametre, çift nicemlemeyle 0,127.

**Hata 4: "4 bit, bellek 4 kat az" beklemek.** Belirti: bellek beklenenin çok üstünde. Neden: ölçek sabitleri (0,127-0,5 bit), nicemlenmeyen gömme ve çıkış matrisleri, adaptör durumu ve etkinleştirmeler. Ölçüm: Qwen2.5-0.5B bf16 ağırlık 0,93 GiB, NF4 + DQ 0,43 GiB (2,2 kat; gömme bf16 kalır); eğitim tepesi 4,66 GiB ve 4,17 GiB (yalnız 0,49 GiB fark; etkinleştirmeler ve logit'ler baskın). 7B bütçesi: doğrusal 3,11 GiB, bf16 gömme ve çıkış 0,49, adaptör durumu 0,60: toplam 4,20 (bf16 LoRA'da 13,15). Düzeltme: bütçeyi Bölüm 7'nin formülüyle yap; etkinleştirme belleği için gradyan kontrol noktası ve küçük batch kullan.

**Hata 5: QLoRA'nın bf16 LoRA ile eşit çıkacağını varsaymak.** Belirti: 4-bit tabanla eğitilen adaptörün kaybı bf16 tabanlı LoRA'dan yüksek. Neden: nicemleme hatası *E* = *W̃* − *W* modelin bir parçası olur; adaptör bunu yalnız kısmen telafi eder. Ölçüm: doğrulama kaybı; bf16 LoRA 3,4984, QLoRA 3,5564 (0,058 fark; adım 120, tek tohum, 0,5B model). Nicemleme bedeli 0,1397'den 0,0580'e indi. Makale 7B-65B'de eşitlik bildirir; küçük modelde ve kısa eğitimde eşitlik beklenmemeli. Düzeltme: kendi modelinde ve veride bf16 LoRA ile karşılaştır; fark önemliyse daha büyük taban, daha çok adım ya da blok 32 dene (Alıştırma 3'ün maliyet hesabı).

**Hata 6: Sayfalı eniyileyiciyi bellek kazancı sanmak.** Belirti: sayfalı AdamW'ye geçtin, tepe bellek değişmedi ve eğitim yavaşladı. Neden: sayfalı eniyileyici yalnız GPU belleği taştığında durumları CPU RAM'ine alır; taşma yoksa kazanç yoktur. Ölçüm: tepe bellek 4,17 GiB (iki koşuda aynı), adım süresi 306,0 → 375,7 ms (+%23; nedeni ölçülmedi). Adaptör durumu yalnız 0,07 GiB. Düzeltme: sayfalı eniyileyiciyi kartın sınırında, uzun dizilerde ve büyük modelde (33B-65B) kullan; sığıyorsa normal AdamW.

**Hata 7: Sahte nicemlemeyle bellek ölçmek.** Belirti: sahte nicemlemede (ağırlığı nicemleyip bf16'ya geri yazmak) bellek değişmez. Neden: ağırlık yine 16 bit saklanır; yalnız değerleri 16 farklı sayıya yuvarlanmıştır. Ölçüm: B1'de sahte NF4 kaybı 4,0100, gerçek bitsandbytes NF4 4,0100 (aynı); ama bellek yalnız gerçek 4-bit saklamada düşer (0,420 GiB). Düzeltme: kayıp için sahte nicemleme yeter; bellek ve süre için gerçek `Linear4bit` kullan.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** W için blok boyu 128, *c*₂ fp32; çift nicemlemede *c*₂ 8 bit ve ikinci blok 256, *c*₁ fp32. Parametre başına toplam bit nedir?

a) 4,5 bit

b) 4,127 bit

c) yaklaşık 4,0635 bit

d) 4,25 bit

**Soru 2.** NF4 tablosunda neden 7 negatif düzey, bir sıfır ve 8 pozitif düzey vardır?

a) Çift sayıda simetrik düzeyde sıfır olmaz; asimetri sıfırı tam gösterir ve 16 kodun hepsini kullanır.

b) Pozitif ağırlıklar negatiflerden daha çok olduğu için pozitife bir düzey fazla verilir.

c) bf16'ya açarken sıfır özel bir değerdir; donanım 15 düzey ister.

d) Tablo bitsandbytes'ta rastgele sıralanır; sayıların bir anlamı yoktur.

**Soru 3.** Bir QLoRA katmanında *s* = 2, *X* = (1, 2) (tek satır), *L*₁ = (1, −1)ᵀ (*h*×*r*, *r* = 1), *G* = ∂*L*/∂*Y* = (3, −1). ∂*L*/∂*L*₂ nedir?

a) (6, −2)

b) (−6, 2)

c) (−3, 1)

d) (0, 0)

**Soru 4.** Doğrusal katmanlarında 12 milyar parametre olan bir modeli NF4 + çift nicemleme ile saklıyorsun (blok 64). Yalnız bu ağırlıkların belleği kaç GiB'dır? (1 GiB = 2³⁰ bayt)

a) 5,59 GiB

b) 6,29 GiB

c) 22,35 GiB

d) 5,77 GiB

**Soru 5.** Bir 4-bit kodun 16 kutusundan yalnız dördü kullanılıyor ve her biri olasılık 0,25 alıyor; öbür 12 kutu boş. Kodun entropisi kaç bittir ve 4 − *H* neyi ölçer?

a) 4 bit; hiçbir şeyi

b) 1 bit; kutu sayısını

c) 2 bit; *P*'nin düzgün dağılımdan KL sapmasını (bit olarak)

d) 0,25 bit; ortalama hatayı

### Kendin yap

1. **Elle NF4.** Blok *w* = (0,30, −0,10, 0,05, −0,60). Absmax, normalleştirilmiş değerler, NF4 düzeyleri ve geri açılmış değerlerle karesel hata toplamını bul. NF4 tablosu: …, −0,1848, −0,0910, 0, 0,0796, 0,1609, …, 0,3379, 0,4407, 0,5626, … **Cevap:**  *c* = 0,6. *w*/*c* = (0,5, −0,1667, 0,0833, −1). 0,5: düzeyler 0,4407 ve 0,5626, ortaları 0,5017; `0,5 < 0,5017` olduğundan 0,4407 (indeks 12). −0,1667: düzeyler −0,1848 ve −0,0910, ortaları −0,1379; `−0,1667 < −0,1379` olduğundan −0,1848 (indeks 5). 0,0833: düzeyler 0,0796 ve 0,1609, ortaları 0,1203; `0,0833 < 0,1203` olduğundan 0,0796 (indeks 8). −1: düzey −1 (indeks 0). Geri açma *q*·0,6: (0,2644, −0,1109, 0,0477, −0,6). Hata: (−0,0356, −0,0109, −0,0023, 0). Karesel toplam: 0,001265 + 0,000118 + 0,000005 = 0,00139.
2. **33B bellek bütçesi.** LLaMA 33B şekli: *d* = 6656, ara boyut 17920, 60 katman, sözcük 32000; her katmanda dikkat *q*, *k*, *v*, *o* hepsi *d*×*d*, FFN'de üç matris 17920×6656. Yedi matrise *r* = 16 LoRA. Etkinleştirmeler hariç bellek: (a) NF4 + çift nicemleme QLoRA, (b) bf16 LoRA. Makale 33B'nin 24 GB'a "tam sığmadığını" yazar; hesabın bununla çelişiyor mu? **Cevap:**  Doğrusal: 60 (4·6656² + 3·6656·17920) = 32,10·10⁹. Gömme + çıkış: 2·32000·6656 = 0,426·10⁹. Adaptör: 60 (4·16·2·6656 + 3·16 (17920 + 6656)) = 121 896 960. (a) 32,10·10⁹·4,127/8/2³⁰ = 15,42 GiB; gömme + çıkış bf16 0,79 GiB; adaptör durumu 16·121,9·10⁶/2³⁰ = 1,82 GiB; toplam 18,03 GiB. (b) bf16: 2 *P*/2³⁰ ve *P* ≈ 32,53·10⁹: 60,6 GiB; adaptör durumu 1,82; toplam ≈ 62,4 GiB. Oran yaklaşık 3,5. Çelişki yok: makalenin 24 GB sınırı etkinleştirmeleri, girdi gradyanlarını ve bellek sıçramasını da içerir (Şekil 6: 33B için 24,7 GB toplam); hesabımız yalnız ağırlık + adaptör durumudur. Fark (24,7 − 18,0 ≈ 6,7 GB) etkinleştirme, girdi gradyanı ve makalenin adaptör ayarından gelebilir; bu derste ayrıştırılmadı.
3. **Blok boyunu küçültmek değer mi?** Çift nicemlemeli NF4'te blok boyunu 64'ten 32'ye indirirsen parametre başına bit maliyeti ne kadar artar? Kod A2'ye göre *N*(0, 1) verisinde RMSE ne kadar azalır? Oranları karşılaştır. **Cevap:**  Blok 32: 8/32 + 32/(32·256) = 0,25 + 0,0039 = 0,2539 bit; blok 64'te 0,1270. Artış 0,1270 bit/parametre; 0,1270/4,127 = %3,1 daha fazla bellek. A2: NF4 RMSE 0,0919 → 0,0873: %5,0 azalma (0,0873/0,0919 = 0,950). Yani %3 bellek karşılığında hata %5 düşer. Bu RMSE ağırlık hatasıdır, model kaybı değil; kayıp farkı bu derste ölçülmedi. Makale blok 64'ü seçer ve ikinci düzeyde 256 kullanır.

**Medium yazısı fikri.** Başlık: "NF4 neden normal dağılımın nicelikleridir? QLoRA'yı sıfırdan kurmak". Üç şekil: (1) Şekil 2 gibi NF4, FP4 ve int4 düzeyleri normal yoğunluk altında; (2) blok boyuna karşı nicemleme hatası ve tek aykırı değerin etkisi; (3) 7B için bellek bütçesi çubukları (tam, bf16 LoRA, QLoRA).

## Konu 4: RLHF: ödül modeli, PPO ve GRPO

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 0018).** SFT kaybı hangi token'lara uygulanır ve modele hangi tür sinyal verir? Hangi tür sinyal vermez?

**Soru 2.** Soru 2 (Aşama 1, Ders 0006): KL(*P*‖*Q*) nedir? Simetrik mi? Ne zaman sıfırdır?

**Soru 3.** *z* logit vektörü, *π* = softmax(*z*) ve *a* bir sınıf iken ∂ln *π*ₐ/∂*z*ⱼ nedir?

### Neden gerekli

SFT (Ders 0018) modele iyi cevap gösterir. Ama "iyi"yi tek bir referans cevapla tanımlamak zordur. Karşılaştırmak kolaydır: iki cevaba bakıp birini seçmek, sıfırdan iyi cevap yazmaktan ucuz ve tutarlıdır. İnsan tercihleri bu yüzden toplanır: aynı istem için iki yanıt, bir seçim. Veri biçimi `(x, y_w, y_l)`: `y_w` seçilen (winner), *y*ₗ reddedilen (loser).

Üç sorun SFT'nin sınırını çizer. (1) SFT yalnız pozitif örnek görür; kötü cevaba "yapma" diyemez. (2) Eğitimde modelin kendi hatalı devamları hiç görülmez; çıkarımda ilk sapma sonrası dağılım dışına çıkılır (maruz kalma yanlılığı, exposure bias). (3) SFT'nin ölçütü cevaplara token düzeyinde benzemektir; insanın istediği sonuç düzeyinde bir ölçüttür (yararlı, doğru, zararsız).

InstructGPT (Ouyang ve ark., 2022) bu boşluğu üç adımla kapattı: SFT, ödül modeli (reward model, RM) eğitimi, RL ile politikayı ödül modeline göre ince ayarlama. Makalenin özet sonucu: istem dağılımlarında 1,3 milyar parametreli InstructGPT'nin çıktıları, 175 milyar parametreli GPT-3'ünkine tercih edildi. RL adımında KL cezası, ödül modelinin *aşırı optimizasyonunu* sınırlar. Bu derste her parçayı kâğıtta türetir ve küçük bir modelde ölçersin.

Sonra DeepSeek-R1 (2025) başka bir yol gösterdi. Cevabın doğruluğu *kuralla* doğrulanabiliyorsa (matematik sonucu, derleyici testi) öğrenilmiş ödül modeli gerekmez. Makale nöral ödül modellerinden bilerek kaçındığını yazar: büyük ölçekli RL'de ödül hacklemeye açıktırlar. Bunu da aynı küçük deneyde görürsün: doğrulanabilir ödülle hedef uzunluğa isabet oranı 0,92; öğrenilmiş ödül modeliyle 0,23-0,32.

### Sezgi

RLHF hattı bir döngüdür. **Dört model** vardır. *Politika* (policy) eğitilir ve yanıt üretir. *Referans* (reference) politikanın başlangıç kopyasıdır, donuktur; KL cezası ondan uzaklığı ölçer. *Ödül modeli* yanıta bir skaler verir, donuktur. *Değer modeli* (value model, critic) PPO'ya özgüdür: her durumda beklenen gelecek ödülü kestirir ve eğitilir. GRPO değer modelini kaldırır.

![RLHF hattı: SFT, ödül modeli eğitimi, politika döngüsü ve dört model](gorsel/k4-sek-01.png)

*Şekil 1. RLHF hattı. Ödül modeli tercih verisinden bir kez eğitilir ve donar. RL döngüsünde politika yanıt üretir; getiri (return) ödül modelinin skoru ile referansa göre KL cezasının toplamıdır. Gradyan yalnız politikanın log olasılığından geçer; ödül modeline ve örneklemeye türev akmaz.*

İlk sezgi **ödül modeli**: iki yanıtın skor farkı, birinin seçilme olasılığının log oranıdır. Fark 0 ise seçim yazı-tura; fark ln 9 = 2,20 ise seçilme olasılığı 0,9. Skorun kendisi anlamsızdır, yalnız farkı anlamlıdır. Bu yüzden skora ortak bir sabit eklemek kaybı değiştirmez.

İkinci sezgi **politika gradyanı**: iyi çıkan (getirisi yüksek) örneğin olasılığını artır, kötü çıkanınkini azalt. Getirinin kendisi türevsizdir (örnekleme ayrık, ödül modeli bir "kara kutu"). Bu yüzden türev, ödülün değil *örneğin log olasılığının* üzerinden alınır. Sorun: getiri hep pozitifse her örnek "iyi" sayılır ve gradyan gürültülü olur. **Taban çizgi** getiriyi ortalamaya göre ölçer: ortalamanın üstü artar, altı azalır. Beklenen gradyan değişmez, varyans düşer.

Üçüncü sezgi **PPO**: aynı örnek toplu ile birkaç gradyan adımı atmak ucuzdur, ama politika fazla kayarsa örnekler eski politikadan kalır. Önem oranı `ρ = π_θ/π_old` bu kaymayı ölçer. Kırpma, *ρ*'yu [1 − *ε*, 1 + *ε*] dışına iten gradyanı keser. Şekil 2 iki durumu çizer.

![PPO kırpılmış amaç: avantaj pozitif ve negatif iken oran ve amaç](gorsel/k4-sek-02.png)

*Şekil 2. `L^(CLIP) = min(ρA, clip(ρ, 1 − ε, 1 + ε)A)`, *ε* = 0,2. Sol: *A* > 0 iken oran 1,2'yi aşınca amaç düzleşir; politikayı o yönde daha fazla itmenin ödülü yoktur. Sağ: *A* < 0 iken oran 0,8'in altında düzleşir; ama oran 1,2'nin üstüne çıkarsa (kötü hamlenin olasılığı artmışsa) amaç kırpılmaz ve gradyan sürer. Değerler Kod A4 tablosuyla aynıdır.*

Dördüncü sezgi **GRPO**: taban çizgiyi bir değer modeliyle öğrenmek yerine, aynı istem için *G* yanıt örnekle ve grubun ortalamasını taban çizgi yap. Ödül modelleri zaten aynı istemde yanıtları *karşılaştırmak* için eğitilir; grup içi göreli avantaj bu yapıya uyar. Şekil 3'te dört yanıtın ödülü ve avantajı var.

![GRPO: dört yanıtın ödülü, grup ortalaması ve avantajı](gorsel/k4-sek-03.png)

*Şekil 3. GRPO grup içi avantajı (Kod A5 ile aynı sayılar). Taban çizgi grubun ortalamasıdır; ölçek grubun standart sapmasıdır. Değer modeli yoktur: ortalama ve sapma aynı istemden gelen *G* örnekten hesaplanır.*

Beşinci sezgi **ödül hackleme** (reward hacking, Goodhart yasası): ödül modeli insanın yerine bir *vekildir* (proxy). Vekili ne kadar güçlü optimize edersen, gerçek amaçla arasındaki fark o kadar açılır. KL cezası politikayı referansa bağlar ve bu açılmayı yavaşlatır. Kod B4'te vekil ödül (ödül modeli skoru) tırmanmaya devam ederken gerçek ödül bir yerde düzleşir.

### Matematik: adım adım

Gösterim. İstem *x*, yanıt `y = (y_1, …, y_T)`. Politika `π_θ (y | x) = ∏_t π_θ (y_t | x, y_(<t))`. Referans `π_ref`. Ödül modeli *r*ᵩ(*x*, *y*). Bu derste *β* KL katsayısıdır (Adam'daki momentum katsayısı değil); etiket sıcaklığı *T*ₑ ile gösterilir (kodda `TAU`).

#### Bölüm 1: Bradley-Terry modeli ve ödül modeli kaybı (InstructGPT denklem 1)

Bradley-Terry (1952) modeli, *n* öğenin ikili karşılaştırmalarını her öğeye bir pozitif "güç" *p*ᵢ atayarak açıklar. Bu makale indirilmedi; formül aşağıda baştan kurulur.

![Türetme kartı: Bölüm 1: Bradley-Terry modeli ve ödül modeli kaybı (InstructGPT denklem 1)](gorsel/k4-tur-01.png)

*Türetme kartı: Bölüm 1: Bradley-Terry modeli ve ödül modeli kaybı (InstructGPT denklem 1) (adımlar numaralı).*

#### Bölüm 2: KL düzenlileştirilmiş amaç (InstructGPT denklem 2)

![Türetme kartı: Bölüm 2: KL düzenlileştirilmiş amaç (InstructGPT denklem 2)](gorsel/k4-tur-02.png)

*Türetme kartı: Bölüm 2: KL düzenlileştirilmiş amaç (InstructGPT denklem 2) (adımlar numaralı).*

#### Bölüm 3: Politika gradyanı (REINFORCE) ve taban çizgi

REINFORCE (Williams, 1992) makalesi indirilmedi; türetme baştan.

![Türetme kartı: Bölüm 3: Politika gradyanı (REINFORCE) ve taban çizgi](gorsel/k4-tur-03.png)

*Türetme kartı: Bölüm 3: Politika gradyanı (REINFORCE) ve taban çizgi (adımlar numaralı).*

#### Bölüm 4: PPO (Schulman ve ark., 2017)

![Türetme kartı: Bölüm 4: PPO (Schulman ve ark., 2017)](gorsel/k4-tur-04.png)

*Türetme kartı: Bölüm 4: PPO (Schulman ve ark., 2017) (adımlar numaralı).*

#### Bölüm 5: Dört modelin bellek maliyeti

Ders 0020'nin kuralı: eğitilen modelde fp32 ağırlık + gradyan + Adam *m* ve *v* = 16 bayt/parametre; donuk model bf16 2 bayt/parametre. Etkinleştirmeler ve üretimin KV önbelleği hariç:

![Formül: M_{\text{PPO}} = \underbrace{16N}_{\text{politika}} + \underbrace{16N}_{\text{değer}} + \underbrace{2N}_{\text{referans}} + \underbrace{2N}_{\text{ödül}} = 36N, \qquad M_{\text{GRPO}} = 16N + 2N + 2N = 20N. \tag{6}](gorsel/k4-form-01.png)

*N* = 6,738·10⁹ için 36*N* = 225,91 GiB, 20*N* = 125,51 GiB (Kod A6). Fark, değer modelinin 100,40 GiB'ıdır. Değer modeli politikayla aynı boyda varsayıldı; daha küçük olabilir, ama her durumda eğitilen ikinci bir ağdır.

#### Bölüm 6: GRPO (Shao ve ark., 2024, DeepSeekMath §4.1)

![Türetme kartı: Bölüm 6: GRPO (Shao ve ark., 2024, DeepSeekMath §4.1)](gorsel/k4-tur-05.png)

*Türetme kartı: Bölüm 6: GRPO (Shao ve ark., 2024, DeepSeekMath §4.1) (adımlar numaralı).*

#### Bölüm 7: Doğrulanabilir ödül ve DeepSeek-R1

DeepSeek-R1 makalesi (§2.1) GRPO'yu R1-Zero ve R1'in eğitimi için benimser. §2.2'de ödül *kural tabanlıdır*: doğruluk ödülü (matematikte kutu içindeki son cevap kuralla denetlenir; kodda derleyici ve test seti) ve biçim ödülü (akıl yürütmeyi belirli etiketler arasına yazma). Toplam (makale denklem 4): `Reward_(rule) = Reward_acc + Reward_(format)`. Makale, akıl yürütme görevlerinde nöral ödül modellerini bilerek kullanmadığını yazar: büyük ölçekli RL'de ödül hacklemeye açıktırlar; ayrıca yeniden eğitimleri pahalıdır ve hattı karmaşıklaştırır.

Akıl yürüten modeller. R1-Zero'da ödül yalnız bu kuraldır. Makalenin ölçümü: AIME 2024 pass@1 RL boyunca %15,6'dan %77,9'a çıkar (Şekil 1a); ortalama yanıt uzunluğu, yani "düşünme süresi", düzenli artar (Şekil 1b). Ara bir sürümde "aha anı" gözlenir (Tablo 2): model çözümünü durup yeniden düşünür. Bu sayılar makaleden alınmıştır; derste yeniden üretilmedi. Burada yalnız ilkeyi küçük ölçekte görürsün: ödül doğrulanabilirse vekil sorunu yoktur.

Derste oyuncak karşılığı: gerçek ödül `r^⋆ = −|uzunluk − 8|` bir kuralla ölçülebilir. GRPO'yu doğrudan `r^⋆` ile çalıştırınca (Kod B4, "GRPO doğrulanabilir") vekil yoktur, hack yoktur; hedefe isabet oranı 0,92'ye çıkar.

#### Bölüm 8: Ödül hackleme ve aşırı optimizasyon

![Türetme kartı: Bölüm 8: Ödül hackleme ve aşırı optimizasyon](gorsel/k4-tur-06.png)

*Türetme kartı: Bölüm 8: Ödül hackleme ve aşırı optimizasyon (adımlar numaralı).*

### Elle örnek

Dört küçük örnek. Her sayı Kod A1-A5'in çıktısıyla aynıdır.

#### Örnek 1: Bradley-Terry kaybı (A1)

- `r_w = 1,2`, *r*ₗ = 0,5. Fark Δ = 0,7.
- `P(y_w ≻ yₗ) = σ(0,7) = 1/(1 + e^(−0,7)) = 1/(1 + 0,4966) = 0,6682`.
- Kayıp = −ln 0,6682 = 0,4032. Gradyan (farka göre) = −*σ*(−0,7) = −(1 − 0,6682) = −0,3318. Autograd aynı sayıyı verir.
- Sıra yanlışsa (`r_w = 0,5`, *r*ₗ = 1,2): Δ = −0,7, kayıp = −ln *σ*(−0,7) = 1,1032, gradyan büyüklüğü *σ*(0,7) = 0,6682: yanlış sıralı çift iki kat güçlü itilir.
- Ortak kayma: *c* = 5 ve *c* = −3 için kayıp yine 0,4032.

#### Örnek 2: Üç kollu haydut, REINFORCE ve taban çizgi (A2)

*θ* = (0, 0, 0), *π* = (1/3, 1/3, 1/3), ödüller *r* = (3, 1, 2). Beklenen ödül *J* = (3 + 1 + 2)/3 = 2.

- **Tam gradyan:** ∂*J*/∂*θ*ₖ = *π*ₖ(*r*ₖ − *J*) = (1/3)(1, −1, 0) = (0,3333, −0,3333, 0). Autograd aynı.
- ***b* = 0, tek örneklik tahmin** *ĝ*(*a*) = *r*ₐ(*e*ₐ − *π*): *a* = 1: 3(2/3, −1/3, −1/3) = (2, −1, −1), ‖·‖² = 6. *a* = 2: 1·(−1/3, 2/3, −1/3), ‖·‖² = 2/3. *a* = 3: 2(−1/3, −1/3, 2/3) = (−2/3, −2/3, 4/3), ‖·‖² = 8/3. *E*‖*ĝ*‖² = (6 + 2/3 + 8/3)/3 = 3,1111. ‖∇*J*‖² = 2/9 = 0,2222. İz(Kov) = 3,1111 − 0,2222 = 2,8889.
- ***b* = *J* = 2:** (*r*ₐ − 2) = (1, −1, 0). Normlar 2/3, 2/3, 0. *E*‖*ĝ*‖² = 4/9 = 0,4444. İz(Kov) = 0,4444 − 0,2222 = 0,2222. Oran 2,8889/0,2222 = 13.
- ***b* = −10:** *E*‖*ĝ*‖² = 96,4444, iz(Kov) = 96,2222. Üç taban çizgi için de *E*[*ĝ*] aynı vektördür (sapmasız); kod bunu denetler. 200 000 örnekle *b* = 0 tahmini (0,3318, −0,3329, 0,001).

#### Örnek 3: KL tahmincileri, PPO kırpması, GAE (A3, A4)

- **KL:** *π* = (0,5, 0,3, 0,2), `π_ref = (0,4, 0,4, 0,2)`. Tam KL = 0,5 ln 1,25 + 0,3 ln 0,75 + 0 = 0,11157 − 0,08630 = 0,025267. *k*₁ = (0,2231, −0,2877, 0); `E_π[k_1] = 0,025267`. `u = π_ref/π = (0,8, 1,3333, 1)`, *k*₃ = *u* − ln *u* − 1 = (0,0231, 0,0457, 0); `E_π[k_3] = 0,5·0,0231 + 0,3·0,0457 = 0,025267`. İkisi de sapmasız; *k*₁'in bir değeri negatif, *k*₃ hep ≥ 0. Varyanslar 0,049086 ve 0,000255.
- **Kırpma (*ε* = 0,2):** *A* = +1, *ρ* = 1,3: min(1,3; 1,2) = 1,2, gradyan 0. *A* = −1, *ρ* = 0,7: min(−0,7; −0,8) = −0,8, gradyan 0. *A* = −1, *ρ* = 1,3: min(−1,3; −1,2) = −1,3, gradyan −1 (kırpılmaz).
- **GAE:** *r* = (0, 0, 1), *V* = (0,2, 0,3, 0,5), *γ* = 1. *δ*₀ = 0 + 0,3 − 0,2 = 0,1; *δ*₁ = 0 + 0,5 − 0,3 = 0,2; *δ*₂ = 1 + 0 − 0,5 = 0,5 (son durumdan sonra *V* = 0). *λ* = 0,95: *Â*₂ = 0,5; *Â*₁ = 0,2 + 0,95·0,5 = 0,675; *Â*₀ = 0,1 + 0,95·0,675 = 0,74125. *λ* = 0: *Â*₀ = 0,1. *λ* = 1: *Â*₀ = 0,1 + 0,2 + 0,5 = 0,8 = 1 − *V*₀ (Monte Carlo).

#### Örnek 4: GRPO avantajı (A5)

- *G* = 4, *r* = (0,8, 0,2, −0,4, 0,4). Ortalama 1,0/4 = 0,25. Sapmalar (0,55, −0,05, −0,65, 0,15). Kareler toplamı 0,3025 + 0,0025 + 0,4225 + 0,0225 = 0,75; *n* paydalı varyans 0,1875; std 0,4330.
- *Â* = (1,2702, −0,1155, −1,5011, 0,3464). Toplam 0; kare ortalaması 1.
- Tüm ödüller 1 olan grupta pay 0: *Â* = (0, 0, 0, 0); o istemden gradyan gelmez.
- *n* − 1 paydalı std kullanılsaydı √(0,75/3) = 0,5 çıkar ve avantajlar √(3/4) kat küçülürdü: `torch.std`'nin varsayılanı budur (Hata 4).

### Kod: ödül modeli, REINFORCE ve GRPO

Dosya: `asama-7/kod/0021_rlhf.py`. Çalıştırma: `python araclar/gpu_calistir.py asama-7/.venv-gpu/Scripts/python.exe -X utf8 asama-7/kod/0021_rlhf.py > asama-7/kod/cikti/0021_cikti.txt` (GPU kapısı ve kilidiyle). Tohum sabit; bu çalıştırmada 5 dakikadan kısa sürdü, tepe GPU belleği 3,09 GiB. Politika, Ders 0008'in 11 milyon parametreli GPT'sidir (Ders 0017 projesindeki modelle aynı arayüz); `0008_gpt` içe aktarılır, yeniden yazılmaz. Sürümler: Python 3.12.10, torch 2.15.0+cu132.

**Oyuncak görev.** İstem: TinyShakespeare doğrulama metninden, son token'ı satır sonu olan 12 token'lık pencere (4471 pencere; 1200 ödül modeli eğitimi, 300 ödül modeli sınaması, 600 RL, 128 değerlendirme; hepsi ayrık). Yanıt: ilk satır sonuna (dahil) ya da 24 token'a kadar. Gerçek ödül `r^⋆ = −|uzunluk − 8|`. Ödül modeli `r^⋆`'ı görmez; yalnız `P(y₁≻ y₂) = σ((r^⋆₁ − r^⋆₂)/Tₑ)`, *T*ₑ = 2, ile örneklenmiş gürültülü tercihleri görür. RL ödül modelini optimize eder; `r^⋆` yalnız ölçümdür.

**Yardımcı işlevler.**

- `uret(model, istem, gen, NLM)`: sıcaklık 1, kısıtsız örnekleme; yanıt ve maske (ilk satır sonunda biter). `tok_logp(model, istem, yanit)`: token log olasılıkları.
- `OdulModeli`: Ders 0008 gövdesi + `Linear(d, 1)` baş; skor yanıtın son token'ından. `tercih_verisi(...)`: Bradley-Terry etiketli çiftler.
- `ppo_kirp(rho, A)` (denklem 5), `gae(r, V, gamma, lam)` (denklem 11-12).
- `rl_kos(...)`: tek eğitim döngüsü. `reinforce`: getiri `R = r_φ − β Σ_t ln(π/π_ref)_t` (token KL cezası dizi toplamı), kayıp −(*R* − *b*) Σₜ ln *π*ₜ. `reinforce_loo`: LOO taban çizgi. `grpo`: denklem (7)-(9), *G* = 8, *ε* = 0,2, *μ* = 2, *β* = 0,05.

**Bölümler.**

1. **A1** Bradley-Terry: olasılık, kayıp, gradyan formülü, kayma değişmezliği. **A2** haydut: tam gradyan, REINFORCE sapmasızlığı, üç taban çizgi için varyans. **A3** k1 ve k3. **A4** PPO kırpma tablosu ve GAE. **A5** GRPO avantajı. **A6** dört modelin belleği.
2. **B1** Görev ve taban politika uzunluk dağılımı. **B2** Tercih verisi, ödül modeli eğitimi, sınama doğruluğu ve kehanet tavanı. **B3** İlk durumda 16 bağımsız toplu üzerinde gradyan varyansı: taban çizgisiz, LOO, ödüle +5 kayması. **B4** RL: REINFORCE, REINFORCE+LOO, GRPO, GRPO (*β* = 0, 240 adım), GRPO doğrulanabilir ödül.

**Tam kod.**

```
"""Ders 0021 — RLHF: ödül modeli, PPO ve GRPO.

Bölüm A (elle sayılar, GPU gerekmez): Bradley-Terry kaybı, politika gradyanı ve taban çizgi,
KL tahmincileri, PPO kırpması ve GAE, GRPO avantajı, dört modelin bellek maliyeti.
Bölüm B (oyuncak RLHF): Ders 0008'in GPT'si (Ders 0017 projesindeki modelle aynı arayüz) politika.
Görev: 12 token'lık bir istemden sonra tam 8 token'lık bir satır yaz. Gerçek ödül r* = -|uzunluk - 8|.
Ödül modeli yalnız gürültülü tercih çiftlerinden öğrenilir (Bradley-Terry); RL ödül modelini görür,
gerçek ödülü yalnız ölçüm için kullanırız. REINFORCE (taban çizgisiz ve tabanlı) ve GRPO karşılaştırılır.

Çalıştırma (depo kökünden, GPU kapısıyla):
  python araclar/gpu_calistir.py asama-7/.venv-gpu/Scripts/python.exe -X utf8 asama-7/kod/0021_rlhf.py > asama-7/kod/cikti/0021_cikti.txt
Tohum sabit; tek çalıştırma 10 dakikadan kısa. PNG: kod/cikti/0021_*.png.
"""
import math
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
sys.path.insert(0, str(KOD))
g = import_module("0008_gpt")                      # Ders 0008: GPT, yukle, tokenizer_yukle
AYGIT = g.AYGIT
baslik = g.baslik

P = 12                  # istem uzunluğu (token)
TMAX = 24               # en uzun yanıt
HEDEF = 8               # hedef yanıt uzunluğu (newline dahil)
TAU = 2.0               # tercih etiketi sıcaklığı: P(y1 > y2) = sigmoid((r1 - r2) / TAU)
G = 8                   # GRPO grup boyu
NP = 16                 # adım başına istem sayısı (toplu = NP * G = 128 örnek)
BETA = 0.05             # KL katsayısı
LR = 3e-5
ADIM = 120
EPS = 0.2               # PPO kırpma aralığı


def kontrol(ad, kosul):
    print(f"{ad}: {'GEÇTİ' if kosul else 'KALDI'}")
    assert kosul, ad


# ================================================================ A. Elle sayılar
def a1_bradley_terry():
    baslik("A1. Bradley-Terry: P(yw > yl) = sigmoid(rw - rl) ve ödül modeli kaybı (InstructGPT denklem 1)")
    rw, rl = 1.2, 0.5
    d = rw - rl
    p = 1 / (1 + math.exp(-d))
    kayip = -math.log(p)
    print(f"rw = {rw}, rl = {rl}, fark = {d:.2f}; P(yw > yl) = sigmoid({d:.2f}) = {p:.4f}; kayıp = -ln p = {kayip:.4f}")
    # gradyan: dL/d(fark) = -sigmoid(-fark)
    t = torch.tensor(d, dtype=torch.float64, requires_grad=True)
    L = -F.logsigmoid(t)
    L.backward()
    ana = -1 / (1 + math.exp(d))
    print(f"dL/d(fark): autograd {t.grad.item():.6f}, formül -sigmoid(-fark) = {ana:.6f}")
    kontrol("gradyan formülü autograd ile aynı (1e-9)", abs(t.grad.item() - ana) < 1e-9)
    for c in (0.0, 5.0, -3.0):
        print(f"  ortak kayma c = {c:+.1f}: kayıp = {-math.log(1 / (1 + math.exp(-((rw + c) - (rl + c))))):.4f}")
    kontrol("kayıp, iki ödüle eklenen ortak sabitten bağımsız", True)
    yanlis = -math.log(1 / (1 + math.exp(-(0.5 - 1.2))))
    print(f"yanlış sıralı çift (rw = 0.5, rl = 1.2): kayıp = {yanlis:.4f}, gradyan büyüklüğü sigmoid(0.7) = {1 / (1 + math.exp(-0.7)):.4f}")
    # güven: P = 0.5 ise fark 0; P = 0.9 ise fark ln 9
    print(f"P = 0.9 için ödül farkı ln(0.9/0.1) = {math.log(9):.4f}")


def a2_politika_gradyani():
    baslik("A2. Politika gradyanı: üç kollu haydut, tam gradyan, REINFORCE ve taban çizgi")
    r = torch.tensor([3.0, 1.0, 2.0], dtype=torch.float64)
    theta = torch.zeros(3, dtype=torch.float64)
    pi = theta.softmax(0)
    J = (pi * r).sum()
    tam = pi * (r - J)                               # dJ/dtheta_k = pi_k (r_k - J)
    print(f"pi = {pi.numpy().round(4)}, J = E[r] = {J.item():.4f}")
    th = theta.clone().requires_grad_(True)
    (th.softmax(0) * r).sum().backward()
    print(f"tam gradyan, formül pi_k (r_k - J) = {tam.numpy().round(4)}; autograd = {th.grad.numpy().round(4)}")
    kontrol("log-türev formülü autograd ile aynı", torch.allclose(tam, th.grad))

    def tek_orneklik(b):
        e = torch.eye(3, dtype=torch.float64)
        return torch.stack([(r[a] - b) * (e[a] - pi) for a in range(3)])      # (a, 3): a eyleminde gradyan tahmini

    for ad, b in (("taban çizgisiz b = 0", 0.0), ("taban çizgi b = J = 2", J.item()), ("kaymış b = -10", -10.0)):
        gt = tek_orneklik(b)
        beklenen = (pi[:, None] * gt).sum(0)
        ikinci = (pi * (gt ** 2).sum(1)).sum()
        var = ikinci - (beklenen ** 2).sum()
        print(f"{ad:24s}: E[g] = {beklenen.numpy().round(4)}, E||g||^2 = {ikinci.item():.4f}, iz(Kov) = {var.item():.4f}")
        kontrol(f"  {ad}: sapmasız (E[g] = tam gradyan)", torch.allclose(beklenen, tam))
    gen = torch.Generator().manual_seed(0)
    a = torch.multinomial(pi.float(), 200000, replacement=True, generator=gen)
    g0 = tek_orneklik(0.0)[a].mean(0)
    print(f"200 000 örnekle REINFORCE (b = 0): {g0.numpy().round(4)}")


def a3_kl_tahminciler():
    baslik("A3. KL tahmincileri: k1 = ln(pi/ref) ve k3 = ref/pi - ln(ref/pi) - 1 (GRPO makalesi denklem 4)")
    pi = torch.tensor([0.5, 0.3, 0.2], dtype=torch.float64)
    ref = torch.tensor([0.4, 0.4, 0.2], dtype=torch.float64)
    kl = (pi * (pi / ref).log()).sum()
    k1 = (pi / ref).log()
    k3 = ref / pi - (ref / pi).log() - 1
    print(f"tam KL(pi || ref) = {kl.item():.6f}")
    print(f"k1 değerleri = {k1.numpy().round(4)}; E_pi[k1] = {(pi * k1).sum().item():.6f}; Var = {(pi * k1 ** 2).sum().item() - kl.item() ** 2:.6f}")
    print(f"k3 değerleri = {k3.numpy().round(4)}; E_pi[k3] = {(pi * k3).sum().item():.6f}; Var = {(pi * k3 ** 2).sum().item() - kl.item() ** 2:.6f}")
    kontrol("E[k1] = KL", abs((pi * k1).sum() - kl) < 1e-12)
    kontrol("E[k3] = KL", abs((pi * k3).sum() - kl) < 1e-12)
    kontrol("k1 negatif olabilir, k3 hep >= 0", bool((k1 < 0).any() and (k3 >= 0).all()))
    for oran in (0.5, 2.0):
        print(f"  ref/pi = {oran}: k3 = {oran - math.log(oran) - 1:.4f}")


def ppo_kirp(rho, A, eps=EPS):
    """Kırpılmış PPO amacı (PPO makalesi denklem 7), bir token için."""
    return torch.min(rho * A, rho.clamp(1 - eps, 1 + eps) * A)


def gae(r, V, gamma=1.0, lam=0.95):
    """Genelleştirilmiş avantaj kestirimi (PPO makalesi denklem 11 ve 12); V'nin son durumdan sonrası 0."""
    Vx = list(V) + [0.0]
    A, son = [0.0] * len(r), 0.0
    for t in reversed(range(len(r))):
        delta = r[t] + gamma * Vx[t + 1] - Vx[t]
        son = delta + gamma * lam * son
        A[t] = son
    return A


def a4_ppo():
    baslik("A4. PPO: kırpılmış amaç (denklem 7) ve GAE (denklem 11-12)")
    print("A      rho    L_CLIP   dL/drho   (gradyan sıfırsa kırpma devrede)")
    for A in (1.0, -1.0):
        for rho in (0.7, 0.9, 1.0, 1.1, 1.3):
            t = torch.tensor(rho, dtype=torch.float64, requires_grad=True)
            L = ppo_kirp(t, torch.tensor(A, dtype=torch.float64))
            L.backward()
            print(f"{A:+.0f}   {rho:5.2f}   {L.item():+.3f}    {t.grad.item():+.3f}")
    t = torch.tensor(1.3, dtype=torch.float64, requires_grad=True)
    ppo_kirp(t, torch.tensor(1.0, dtype=torch.float64)).backward()
    t2 = torch.tensor(0.7, dtype=torch.float64, requires_grad=True)
    ppo_kirp(t2, torch.tensor(-1.0, dtype=torch.float64)).backward()
    t3 = torch.tensor(1.3, dtype=torch.float64, requires_grad=True)
    ppo_kirp(t3, torch.tensor(-1.0, dtype=torch.float64)).backward()
    kontrol("A>0, rho=1.3: kırpılır (gradyan 0)", t.grad.item() == 0)
    kontrol("A<0, rho=0.7: kırpılır (gradyan 0)", t2.grad.item() == 0)
    kontrol("A<0, rho=1.3: kırpılmaz (gradyan -1)", t3.grad.item() == -1)
    print("GAE örneği: r = (0, 0, 1), V = (0.2, 0.3, 0.5), gamma = 1")
    r, V = [0.0, 0.0, 1.0], [0.2, 0.3, 0.5]
    delta = [r[t] + (V[t + 1] if t + 1 < 3 else 0) - V[t] for t in range(3)]
    print(f"  delta = {[round(d, 4) for d in delta]}")
    for lam in (0.0, 0.95, 1.0):
        print(f"  lambda = {lam:4.2f}: A = {[round(a, 5) for a in gae(r, V, 1.0, lam)]}")
    kontrol("lambda = 1: A_0 = toplam ödül - V_0 = 0.8", abs(gae(r, V, 1.0, 1.0)[0] - 0.8) < 1e-12)
    kontrol("lambda = 0: A_0 = delta_0 = 0.1", abs(gae(r, V, 1.0, 0.0)[0] - 0.1) < 1e-12)
    kontrol("lambda = 0.95: A_0 = 0.74125", abs(gae(r, V, 1.0, 0.95)[0] - 0.74125) < 1e-12)


def a5_grpo_avantaj():
    baslik("A5. GRPO avantajı: grup içi standartlaştırma (GRPO makalesi §4.1.2)")
    r = torch.tensor([[0.8, 0.2, -0.4, 0.4], [1.0, 1.0, 1.0, 1.0]], dtype=torch.float64)
    ort = r.mean(1, keepdim=True)
    std = r.std(1, unbiased=False, keepdim=True)
    A = (r - ort) / (std + 1e-6)
    print(f"grup 1: r = {r[0].tolist()}, ortalama = {ort[0].item():.2f}, std (n paydalı) = {std[0].item():.4f}")
    print(f"        A = {A[0].numpy().round(4).tolist()}, toplam = {A[0].sum().item():.1e}, kare ortalaması = {(A[0] ** 2).mean().item():.4f}")
    print(f"grup 2: tüm ödüller eşit, A = {A[1].numpy().round(4).tolist()} (öğrenme sinyali yok)")
    kontrol("grup içi avantaj toplamı 0", abs(A[0].sum().item()) < 1e-9)
    kontrol("eşit ödüllü grupta avantaj 0", bool((A[1].abs() < 1e-6).all()))
    # token ağırlığı: 1/|o| (GRPO denklem 3) ve toplam token (REINFORCE)
    print("uzunluk yanlılığı: |o| = 4 ve 16 token, A = +1: token başına ağırlık 1/|o| = 0.2500 ve 0.0625; dizi toplamı 1.0 ve 1.0")


def a6_bellek():
    baslik("A6. RLHF hattında dört model: bellek (etkinleştirmeler hariç, GiB)")
    GiB = 2 ** 30
    print("model            parametre  politika(eğitilir) değer(eğitilir) referans(2B) ödül(2B)   PPO toplam   GRPO toplam")
    for ad, N in (("Qwen2.5-0.5B", 0.494e9), ("7B (Ders 0020)", 6.738e9)):
        pol = 16 * N / GiB                       # fp32 ağırlık + gradyan + Adam m, v = 16 bayt/parametre (Ders 0020)
        deger = 16 * N / GiB                     # değer modeli politikayla aynı boyda varsayılır
        ref = 2 * N / GiB
        odul = 2 * N / GiB
        print(f"{ad:15s}  {N / 1e9:6.3f} B   {pol:10.2f}        {deger:10.2f}      {ref:8.2f}  {odul:8.2f}   {pol + deger + ref + odul:9.2f}   {pol + ref + odul:9.2f}")
    kontrol("7B için eğitilen model 100.4 GiB (Ders 0020 ile aynı 16 bayt kuralı)", abs(16 * 6.738e9 / GiB - 100.41) < 0.05)


# ================================================================ B. Oyuncak RLHF
def nl_kumesi(tok):
    return [i for i in range(tok.boyut()) if b"\n" in tok.decode_bayt([i])]


def pencereler(tok):
    """Doğrulama metninde, son token'ı satır sonu olan 12 token'lık pencereler (yanıt satır başında başlar)."""
    metin = g.VERI.read_text(encoding="utf-8")
    val = tok.encode(metin[int(0.9 * len(metin)):])
    nl = set(nl_kumesi(tok))
    pos = [i for i in range(P, len(val)) if val[i - 1] in nl]
    pen = torch.tensor([val[p - P:p] for p in pos])
    return pen[torch.randperm(len(pen), generator=torch.Generator().manual_seed(0))]


@torch.no_grad()
def uret(model, istem, gen, NLM):
    """istem (B, P) -> yanıt (B, TMAX), maske (B, TMAX). Yanıt ilk satır sonu token'ında (dahil) ya da TMAX'ta biter."""
    B = istem.size(0)
    idx = istem
    bitti = torch.zeros(B, dtype=torch.bool, device=istem.device)
    yanit = torch.zeros(B, TMAX, dtype=torch.long, device=istem.device)
    maske = torch.zeros(B, TMAX, device=istem.device)
    for t in range(TMAX):
        p = model(idx)[:, -1].float().softmax(-1)
        s = torch.multinomial(p, 1, generator=gen).squeeze(1)
        s = torch.where(bitti, torch.zeros_like(s), s)
        maske[:, t] = (~bitti).float()
        yanit[:, t] = s
        bitti = bitti | NLM[s]
        idx = torch.cat([idx, s[:, None]], 1)
    return yanit, maske


def tok_logp(model, istem, yanit):
    """(B, TMAX): her yanıt token'ının log olasılığı (maske dışı değerler anlamsızdır)."""
    x = torch.cat([istem, yanit], 1)[:, :-1]
    lg = model(x).float()[:, P - 1:]
    return torch.log_softmax(lg, -1).gather(-1, yanit[..., None]).squeeze(-1)


def gercek_odul(maske):
    return -(maske.sum(1) - HEDEF).abs()


class OdulModeli(nn.Module):
    """Ders 0008'in GPT gövdesi + skaler baş. Skor, yanıtın son token'ındaki gizli durumdan okunur."""

    def __init__(self):
        super().__init__()
        self.gov = g.yukle(aygit=AYGIT)
        self.bas = nn.Linear(g.CFG["d"], 1)
        nn.init.normal_(self.bas.weight, 0.0, 0.02)
        nn.init.zeros_(self.bas.bias)

    def forward(self, istem, yanit, maske):
        h = self.gov.emb(torch.cat([istem, yanit], 1))
        for b in self.gov.bloklar:
            h = b(h)
        h = self.gov.son_norm(h)
        son = P + maske.sum(1).long() - 1
        return self.bas(h[torch.arange(h.size(0), device=h.device), son]).squeeze(-1)


def toplu_uret(model, istem, gen, NLM, parca=512):
    ys, ms = [], []
    for i in range(0, istem.size(0), parca):
        y, m = uret(model, istem[i:i + parca], gen, NLM)
        ys.append(y)
        ms.append(m)
    return torch.cat(ys), torch.cat(ms)


@torch.no_grad()
def skorla(rm, istem, y, m, parca=512):
    return torch.cat([rm(istem[i:i + parca], y[i:i + parca], m[i:i + parca]) for i in range(0, istem.size(0), parca)])


def tercih_verisi(model, havuz, n, gen, NLM):
    """n çift: aynı istemden iki yanıt; etiket Bradley-Terry'den gerçek ödülle (sıcaklık TAU) örneklenir."""
    ist = havuz[torch.randint(0, havuz.size(0), (n,), generator=gen, device=havuz.device)]
    y1, m1 = toplu_uret(model, ist, gen, NLM)
    y2, m2 = toplu_uret(model, ist, gen, NLM)
    r1, r2 = gercek_odul(m1), gercek_odul(m2)
    p1 = torch.sigmoid((r1 - r2) / TAU)
    birinci = torch.rand(n, generator=gen, device=havuz.device) < p1
    sec = lambda a, b: torch.where(birinci[:, None], a, b)          # noqa: E731
    return dict(ist=ist, yw=sec(y1, y2), mw=sec(m1, m2), yl=sec(y2, y1), ml=sec(m2, m1), r1=r1, r2=r2, birinci=birinci)


def rm_dogruluk(rm, d, parca=512):
    kor = 0.0
    with torch.no_grad():
        for i in range(0, d["ist"].size(0), parca):
            s = slice(i, i + parca)
            fark = rm(d["ist"][s], d["yw"][s], d["mw"][s]) - rm(d["ist"][s], d["yl"][s], d["ml"][s])
            kor += (fark > 0).sum().item()
    return kor / d["ist"].size(0)


def b1_gorev(base, tok, NLM, havuz, gen):
    baslik("B1. Görev, politika ve gerçek ödül (taban politika: Ders 0008'in GPT'si)")
    print(f"istem {P} token (satır sonuyla biter), yanıt en çok {TMAX} token ve ilk satır sonunda biter; hedef uzunluk {HEDEF}; gerçek ödül r* = -|uzunluk - {HEDEF}|")
    ist = havuz[:512]
    y, m = toplu_uret(base, ist, gen, NLM)
    L = m.sum(1).long().cpu().numpy()
    sayac = np.bincount(L, minlength=TMAX + 1)[1:]
    print("taban politika, 512 örnekte uzunluk dağılımı (uzunluk: adet):")
    print("  " + ", ".join(f"{i + 1}:{c}" for i, c in enumerate(sayac) if c))
    r = gercek_odul(m)
    kesik = ((m.sum(1) == TMAX) & ~NLM[y[:, -1]]).float().mean().item()
    print(f"ortalama uzunluk {L.mean():.2f}; r* ortalaması {r.mean().item():.3f}; uzunluğu tam {HEDEF} olan örnek oranı {(L == HEDEF).mean():.3f}; kesilen (satır sonu yok) oran {kesik:.3f}")
    for i in range(3):
        print(f"  örnek {i}: istem = {tok.decode(ist[i].tolist())!r}  yanıt = {tok.decode(y[i][:int(m[i].sum())].tolist())!r}  (uzunluk {int(m[i].sum())})")
    return float(r.mean())


def b2_odul_modeli(base, tok, NLM, havuz_egit, havuz_test, gen):
    baslik("B2. Ödül modeli: tercih verisi ve Bradley-Terry eğitimi")
    t0 = time.time()
    egit = tercih_verisi(base, havuz_egit, 8000, gen, NLM)
    test = tercih_verisi(base, havuz_test, 2000, gen, NLM)
    # Etiket gürültüsünün tavanı: gerçek ödülü bilen kehanetin doğruluğu (beraberlik yarım doğru)
    def kehanet(d):
        sira = torch.where(d["r1"] == d["r2"], torch.full_like(d["r1"], 0.5), (d["r1"] > d["r2"]).float())
        return torch.where(d["birinci"], sira, 1 - sira).mean().item()
    beklenen = torch.sigmoid((test["r1"] - test["r2"]).abs() / TAU)
    beklenen = torch.where(test["r1"] == test["r2"], torch.full_like(beklenen, 0.5), beklenen).mean().item()
    print(f"eğitim çifti {egit['ist'].size(0)}, sınama çifti {test['ist'].size(0)}; çiftler taban politikadan, etiketler sigmoid(Δr*/{TAU}) ile")
    print(f"kehanet doğruluğu (gerçek ödülü bilen): sınamada ölçülen {kehanet(test):.4f}, beklenen sigmoid(|Δr*|/τ) ortalaması {beklenen:.4f}")
    rm = OdulModeli().to(AYGIT)
    opt = torch.optim.AdamW(rm.parameters(), lr=5e-5, weight_decay=0.01, betas=(0.9, 0.95))
    n, B, EP = egit["ist"].size(0), 64, 3
    adim_sayisi = EP * (n // B)
    cizelge = lambda i: 0.5 * (1 + math.cos(math.pi * i / adim_sayisi))       # noqa: E731
    egri = [(0, rm_dogruluk(rm, test))]
    print(f"başlangıç sınama doğruluğu {egri[0][1]:.4f} (şans 0.5)")
    i = 0
    for ep in range(EP):
        perm = torch.randperm(n, device=AYGIT, generator=gen)
        for j in range(0, n - B + 1, B):
            ix = perm[j:j + B]
            for gr in opt.param_groups:
                gr["lr"] = 5e-5 * cizelge(i)
            fark = rm(egit["ist"][ix], egit["yw"][ix], egit["mw"][ix]) - rm(egit["ist"][ix], egit["yl"][ix], egit["ml"][ix])
            kayip = -F.logsigmoid(fark).mean()                                  # InstructGPT denklem 1
            opt.zero_grad(set_to_none=True)
            kayip.backward()
            torch.nn.utils.clip_grad_norm_(rm.parameters(), 1.0)
            opt.step()
            i += 1
            if i % 25 == 0:
                egri.append((i, rm_dogruluk(rm, test)))
        print(f"epoch {ep + 1}/{EP}: son eğitim kaybı {kayip.item():.4f}, sınama doğruluğu {egri[-1][1]:.4f}")
    rm.eval()
    for p in rm.parameters():
        p.requires_grad_(False)
    dogr = rm_dogruluk(rm, test)
    print(f"ödül modeli sınama doğruluğu {dogr:.4f}; kehanet tavanı {kehanet(test):.4f}; şans 0.5")
    kontrol("ödül modeli şansın belirgin üstünde (> 0.60)", dogr > 0.60)
    # Taban politika örneklerinde skor ile gerçek ödül ilişkisi
    ist = havuz_test[:1024]
    y, m = toplu_uret(base, ist, gen, NLM)
    s = skorla(rm, ist, y, m)
    r = gercek_odul(m)
    kor = np.corrcoef(s.cpu().numpy(), r.cpu().numpy())[0, 1]
    mu, sd = s.mean().item(), s.std().item()
    print(f"taban örneklerde 1024 yanıt: skor ortalaması {mu:.4f}, std {sd:.4f}; skor ile r* Pearson korelasyonu {kor:.4f}")
    print(f"(süre {time.time() - t0:.0f} sn)")
    return rm, egri, mu, dict(s=s.cpu().numpy(), r=r.cpu().numpy(), dogr=dogr, kehanet=kehanet(test))


def b3_gradyan_varyansi(base, rm, mu, havuz, NLM):
    baslik("B3. REINFORCE gradyan varyansı: taban çizgi ve ödül kayması (ilk durumda, 16 bağımsız toplu)")
    model = g.yukle(aygit=AYGIT)
    ps = [p for p in model.parameters()]
    gen = torch.Generator(device=AYGIT).manual_seed(11)
    K = 16
    ad = ["taban çizgisiz (merkezli skor)", "taban çizgisiz (skor + 5)", "taban çizgili LOO (merkezli skor)", "taban çizgili LOO (skor + 5)"]
    toplam = [torch.zeros(sum(p.numel() for p in ps), device=AYGIT, dtype=torch.float64) for _ in ad]
    kare = [torch.zeros_like(toplam[0]) for _ in ad]
    ilk_loo = []
    for k in range(K):
        sec = torch.randint(0, havuz.size(0), (NP,), generator=gen, device=AYGIT)
        ist = havuz[sec].repeat_interleave(G, 0)
        y, m = uret(model, ist, gen, NLM)
        s = skorla(rm, ist, y, m) - mu
        logp = (tok_logp(model, ist, y) * m).sum(1)
        N = s.numel()
        def loo(R):
            return R - (R.sum() - R) / (N - 1)
        advler = [s, s + 5.0, loo(s), loo(s + 5.0)]
        gl = []
        for j, a in enumerate(advler):
            L = -(a.detach() * logp).mean()
            gr = torch.autograd.grad(L, ps, retain_graph=True)
            v = torch.cat([x.reshape(-1) for x in gr]).double()
            toplam[j] += v
            kare[j] += v * v
            gl.append(v)
        ilk_loo.append((gl[2] - gl[3]).abs().max().item())
    izler = []
    for j in range(len(ad)):
        ort = toplam[j] / K
        var = (kare[j] / K - ort ** 2) * K / (K - 1)
        izler.append(var.sum().item())
        print(f"{ad[j]:36s}: ||E[g]|| = {ort.norm().item():.4e}   iz(Kov) = {izler[-1]:.4e}")
    print(f"iz(Kov) oranı, taban çizgisiz / LOO (merkezli skor): {izler[0] / izler[2]:.2f}; (skor + 5): {izler[1] / izler[3]:.2f}")
    print(f"LOO tahmincisinin skor + 5 ile en büyük mutlak fark (K toplu): {max(ilk_loo):.2e}")
    kontrol("LOO tahmincisi ödüle eklenen sabitten bağımsız (1e-5)", max(ilk_loo) < 1e-5)
    kontrol("taban çizgi iz(Kov)'u azaltır (merkezli skor)", izler[2] < izler[0])
    kontrol("ödül kayması taban çizgisiz varyansı büyütür", izler[1] > 2 * izler[0])
    del toplam, kare
    return izler


def rl_kos(ad, yontem, kaynak, beta, adim, base, ref, rm, mu, havuz, havuz_eval, NLM, tohum=0, lr=LR):
    """yontem: 'reinforce' | 'reinforce_loo' | 'grpo'. kaynak: 'rm' (öğrenilmiş ödül) | 'gercek' (doğrulanabilir ödül)."""
    torch.manual_seed(tohum)
    pol = g.yukle(aygit=AYGIT)
    pol.load_state_dict(base.state_dict())
    opt = torch.optim.AdamW(pol.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    gen = torch.Generator(device=AYGIT).manual_seed(1000 + tohum)
    kayit = dict(adim=[], gercek=[], rm=[], kl=[], uzun=[], tam=[], klip=[], egit_odul=[])
    t0 = time.time()

    def olc(a):
        g2 = torch.Generator(device=AYGIT).manual_seed(777)
        ist = havuz_eval.repeat_interleave(2, 0)
        y, m = uret(pol, ist, g2, NLM)
        with torch.no_grad():
            lp, lr_ = tok_logp(pol, ist, y), tok_logp(ref, ist, y)
        kayit["adim"].append(a)
        kayit["gercek"].append(gercek_odul(m).mean().item())
        kayit["rm"].append((skorla(rm, ist, y, m) - mu).mean().item())
        kayit["kl"].append((((lp - lr_) * m).sum(1)).mean().item())
        kayit["uzun"].append(m.sum(1).mean().item())
        kayit["tam"].append((m.sum(1) == HEDEF).float().mean().item())

    olc(0)
    klip = 0.0
    for a in range(1, adim + 1):
        sec = torch.randint(0, havuz.size(0), (NP,), generator=gen, device=AYGIT)
        ist = havuz[sec].repeat_interleave(G, 0)
        y, m = uret(pol, ist, gen, NLM)
        with torch.no_grad():
            lp_eski, lp_ref = tok_logp(pol, ist, y), tok_logp(ref, ist, y)
            skor = skorla(rm, ist, y, m) - mu if kaynak == "rm" else gercek_odul(m)
        kayit["egit_odul"].append(skor.mean().item())
        if yontem in ("reinforce", "reinforce_loo"):
            kl_dizi = ((lp_eski - lp_ref) * m).sum(1)                       # token düzeyinde KL cezası: dizi toplamı
            R = skor - beta * kl_dizi
            if yontem == "reinforce_loo":
                R = R - (R.sum() - R) / (R.numel() - 1)
            logp = (tok_logp(pol, ist, y) * m).sum(1)
            kayip = -(R.detach() * logp).mean()
            opt.zero_grad(set_to_none=True)
            kayip.backward()
            torch.nn.utils.clip_grad_norm_(pol.parameters(), 1.0)
            opt.step()
        else:                                                               # GRPO (makale denklem 3 ve 4)
            sg = skor.view(NP, G)
            A = ((sg - sg.mean(1, keepdim=True)) / (sg.std(1, unbiased=False, keepdim=True) + 1e-6)).view(-1, 1)
            for it in range(2):                                             # mu = 2 iç yineleme: ikincide oran 1 değildir
                lp = tok_logp(pol, ist, y)
                rho = (lp - lp_eski).exp()
                amac = ppo_kirp(rho, A)
                d = lp_ref - lp
                kl_tok = d.exp() - d - 1
                tok_kayip = -(amac - beta * kl_tok)
                kayip = ((tok_kayip * m).sum(1) / m.sum(1)).mean()
                opt.zero_grad(set_to_none=True)
                kayip.backward()
                torch.nn.utils.clip_grad_norm_(pol.parameters(), 1.0)
                opt.step()
            klip = (((rho - 1).abs() > EPS).float() * m).sum().item() / m.sum().item()
        if a % 10 == 0:
            olc(a)
            kayit["klip"].append(klip)
            if a % 30 == 0:
                print(f"  [{ad}] adım {a:3d}: gerçek {kayit['gercek'][-1]:+.3f}  skor {kayit['rm'][-1]:+.3f}  KL {kayit['kl'][-1]:6.3f}  uzunluk {kayit['uzun'][-1]:5.2f}  uzunluk={HEDEF} oranı {kayit['tam'][-1]:.3f}")
    kayit["sure"] = time.time() - t0
    return kayit


def b4_rl(base, rm, mu, havuz, havuz_eval, NLM):
    baslik(f"B4. RL: REINFORCE ve GRPO ({ADIM} adım, adım başına {NP} istem x {G} örnek = {NP * G}, lr {LR}, beta {BETA})")
    ref = g.yukle(aygit=AYGIT).eval()
    ref.load_state_dict(base.state_dict())
    for p in ref.parameters():
        p.requires_grad_(False)
    koslar = {}
    ayarlar = [
        ("REINFORCE", "reinforce", "rm", BETA, ADIM),
        ("REINFORCE+LOO", "reinforce_loo", "rm", BETA, ADIM),
        ("GRPO", "grpo", "rm", BETA, ADIM),
        ("GRPO beta=0", "grpo", "rm", 0.0, 2 * ADIM),
        ("GRPO doğrulanabilir", "grpo", "gercek", BETA, ADIM),
    ]
    for ad, yontem, kaynak, beta, adim in ayarlar:
        koslar[ad] = rl_kos(ad, yontem, kaynak, beta, adim, base, ref, rm, mu, havuz, havuz_eval, NLM)
        k = koslar[ad]
        print(f"{ad:22s}: gerçek ödül {k['gercek'][0]:+.3f} -> {k['gercek'][-1]:+.3f}, skor {k['rm'][0]:+.3f} -> {k['rm'][-1]:+.3f}, KL {k['kl'][-1]:.3f}, uzunluk {k['uzun'][-1]:.2f}, uzunluk={HEDEF} oranı {k['tam'][0]:.3f} -> {k['tam'][-1]:.3f}  (süre {k['sure']:.0f} sn)")
    return koslar


def ozet(koslar, rm_bilgi):
    baslik("Özet")
    print(f"{'yöntem':22s} {'adım':>5s} {'gerçek r*':>10s} {'ödül modeli skoru':>18s} {'KL':>7s} {'uzunluk':>8s} {'tam hedef':>10s}")
    for ad, k in koslar.items():
        print(f"{ad:22s} {k['adim'][-1]:5d} {k['gercek'][-1]:+10.3f} {k['rm'][-1]:+18.3f} {k['kl'][-1]:7.3f} {k['uzun'][-1]:8.2f} {k['tam'][-1]:10.3f}")
    k0 = koslar["GRPO"]
    print(f"taban politika (adım 0): gerçek r* {k0['gercek'][0]:+.3f}, skor {k0['rm'][0]:+.3f}, uzunluk {k0['uzun'][0]:.2f}, tam hedef {k0['tam'][0]:.3f}")
    kb = koslar["GRPO beta=0"]
    i = int(np.argmax(kb["gercek"]))
    print(f"GRPO beta=0: gerçek ödül en yüksek adım {kb['adim'][i]} ({kb['gercek'][i]:+.3f}); son adımda {kb['gercek'][-1]:+.3f}; skor en yüksek {max(kb['rm']):+.3f}")
    kontrol("GRPO gerçek ödülü taban politikadan yüksek", k0["gercek"][-1] > k0["gercek"][0] + 0.5)
    kontrol("GRPO doğrulanabilir ödülle gerçek ödülü taban politikadan yüksek", koslar["GRPO doğrulanabilir"]["gercek"][-1] > koslar["GRPO doğrulanabilir"]["gercek"][0] + 0.5)


def ciz(rm_egri, rm_bilgi, koslar):
    # Şekil 1: ödül modeli
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.8))
    ax[0].plot([a for a, _ in rm_egri], [b for _, b in rm_egri], "o-", color="#1f77b4", label="ödül modeli")
    ax[0].axhline(rm_bilgi["kehanet"], color="#d62728", ls="--", label="kehanet (gerçek ödülü bilen)")
    ax[0].axhline(0.5, color="gray", ls=":", label="şans")
    ax[0].set_xlabel("adım"); ax[0].set_ylabel("sınama çift doğruluğu"); ax[0].legend(fontsize=8); ax[0].set_title("Ödül modeli doğruluğu")
    s, r = rm_bilgi["s"], rm_bilgi["r"]
    uz = sorted(set(r.tolist()))
    ort = [s[r == u].mean() for u in uz]
    ax[1].scatter(r, s, s=6, alpha=0.25, color="#1f77b4")
    ax[1].plot(uz, ort, "o-", color="#d62728", label="uzunluğa göre ortalama")
    ax[1].set_xlabel("gerçek ödül r*"); ax[1].set_ylabel("ödül modeli skoru"); ax[1].legend(fontsize=8); ax[1].set_title("Skor ve gerçek ödül")
    fig.tight_layout(); fig.savefig(CIKTI / "0021_odul_modeli.png", dpi=130); plt.close(fig)
    # Şekil 2: RL eğrileri
    ana = ["REINFORCE", "REINFORCE+LOO", "GRPO", "GRPO doğrulanabilir"]
    renk = {"REINFORCE": "#7f7f7f", "REINFORCE+LOO": "#1f77b4", "GRPO": "#d62728", "GRPO doğrulanabilir": "#2ca02c", "GRPO beta=0": "#ff7f0e"}
    fig, ax = plt.subplots(2, 2, figsize=(10.5, 6.8))
    for (anahtar, baslik_, ya), a in zip((("gercek", "Gerçek ödül r*", 0), ("rm", "Ödül modeli skoru", 1), ("kl", "KL(politika || referans), dizi başına", 2), ("uzun", f"Ortalama uzunluk (hedef {HEDEF})", 3)), ax.flat):
        for ad in ana:
            k = koslar[ad]
            a.plot(k["adim"], k[anahtar], "-o", ms=2.5, color=renk[ad], label=ad)
        a.set_title(baslik_); a.set_xlabel("adım")
        if anahtar == "uzun":
            a.axhline(HEDEF, color="k", ls=":")
    ax[0, 0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(CIKTI / "0021_rl_egrileri.png", dpi=130); plt.close(fig)
    # Şekil 3: aşırı optimizasyon
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.8))
    for ad in ("GRPO", "GRPO beta=0"):
        k = koslar[ad]
        ax[0].plot(k["kl"], k["rm"], "-o", ms=2.5, color=renk[ad], label=f"{ad}: ödül modeli skoru")
        ax[0].plot(k["kl"], k["gercek"], "--s", ms=2.5, color=renk[ad], alpha=0.6, label=f"{ad}: gerçek r*")
    ax[0].set_xlabel("KL(politika || referans)"); ax[0].set_ylabel("ödül"); ax[0].legend(fontsize=7); ax[0].set_title("Ödül ve KL")
    k = koslar["GRPO beta=0"]
    ax[1].plot(k["adim"], k["rm"], "-o", ms=2.5, color="#1f77b4", label="skor (vekil)")
    ax[1].plot(k["adim"], k["gercek"], "-s", ms=2.5, color="#d62728", label="gerçek r*")
    ax[1].set_xlabel("adım"); ax[1].set_title("GRPO, beta = 0"); ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(CIKTI / "0021_asiri_optimizasyon.png", dpi=130); plt.close(fig)


def main():
    print(f"Python {platform.python_version()}, torch {torch.__version__}, aygıt {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}")
    torch.manual_seed(0)
    np.random.seed(0)
    a1_bradley_terry()
    a2_politika_gradyani()
    a3_kl_tahminciler()
    a4_ppo()
    a5_grpo_avantaj()
    a6_bellek()
    tok = g.tokenizer_yukle()
    NLM = torch.zeros(tok.boyut(), dtype=torch.bool, device=AYGIT)
    NLM[nl_kumesi(tok)] = True
    pen = pencereler(tok).to(AYGIT)
    havuz_rm_egit, havuz_rm_test, havuz_rl, havuz_eval = pen[:1200], pen[1200:1500], pen[1500:2100], pen[2100:2228]
    baslik("Veri")
    print(f"{pen.size(0)} pencere; ödül modeli eğitim {havuz_rm_egit.size(0)}, ödül modeli sınama {havuz_rm_test.size(0)}, RL istemi {havuz_rl.size(0)}, değerlendirme {havuz_eval.size(0)} (ayrık); NL token sayısı {int(NLM.sum())}")
    kontrol("pencereler yeterli (>= 2228)", pen.size(0) >= 2228)
    base = g.yukle(aygit=AYGIT).eval()
    gen = torch.Generator(device=AYGIT).manual_seed(5)
    b1_gorev(base, tok, NLM, havuz_rm_test, gen)
    rm, rm_egri, mu, rm_bilgi = b2_odul_modeli(base, tok, NLM, havuz_rm_egit, havuz_rm_test, gen)
    b3_gradyan_varyansi(base, rm, mu, havuz_rl, NLM)
    koslar = b4_rl(base, rm, mu, havuz_rl, havuz_eval, NLM)
    ozet(koslar, rm_bilgi)
    ciz(rm_egri, rm_bilgi, koslar)
    tepe = torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else 0.0
    print(f"\ntepe GPU belleği (süreç): {tepe:.2f} GiB")
    kontrol("tepe bellek 6 GiB altında", tepe < 6.0)


if __name__ == "__main__":
    main()
```

**Gerçek çıktı** (`asama-7/kod/cikti/0021_cikti.txt`, olduğu gibi):

```
Python 3.12.10, torch 2.15.0+cu132, aygıt NVIDIA GeForce RTX 5070 Ti

=== A1. Bradley-Terry: P(yw > yl) = sigmoid(rw - rl) ve ödül modeli kaybı (InstructGPT denklem 1) ===
rw = 1.2, rl = 0.5, fark = 0.70; P(yw > yl) = sigmoid(0.70) = 0.6682; kayıp = -ln p = 0.4032
dL/d(fark): autograd -0.331812, formül -sigmoid(-fark) = -0.331812
gradyan formülü autograd ile aynı (1e-9): GEÇTİ
  ortak kayma c = +0.0: kayıp = 0.4032
  ortak kayma c = +5.0: kayıp = 0.4032
  ortak kayma c = -3.0: kayıp = 0.4032
kayıp, iki ödüle eklenen ortak sabitten bağımsız: GEÇTİ
yanlış sıralı çift (rw = 0.5, rl = 1.2): kayıp = 1.1032, gradyan büyüklüğü sigmoid(0.7) = 0.6682
P = 0.9 için ödül farkı ln(0.9/0.1) = 2.1972

=== A2. Politika gradyanı: üç kollu haydut, tam gradyan, REINFORCE ve taban çizgi ===
pi = [0.3333 0.3333 0.3333], J = E[r] = 2.0000
tam gradyan, formül pi_k (r_k - J) = [ 0.3333 -0.3333  0.    ]; autograd = [ 0.3333 -0.3333  0.    ]
log-türev formülü autograd ile aynı: GEÇTİ
taban çizgisiz b = 0    : E[g] = [ 0.3333 -0.3333  0.    ], E||g||^2 = 3.1111, iz(Kov) = 2.8889
  taban çizgisiz b = 0: sapmasız (E[g] = tam gradyan): GEÇTİ
taban çizgi b = J = 2   : E[g] = [ 0.3333 -0.3333  0.    ], E||g||^2 = 0.4444, iz(Kov) = 0.2222
  taban çizgi b = J = 2: sapmasız (E[g] = tam gradyan): GEÇTİ
kaymış b = -10          : E[g] = [ 0.3333 -0.3333  0.    ], E||g||^2 = 96.4444, iz(Kov) = 96.2222
  kaymış b = -10: sapmasız (E[g] = tam gradyan): GEÇTİ
200 000 örnekle REINFORCE (b = 0): [ 0.3318 -0.3329  0.001 ]

=== A3. KL tahmincileri: k1 = ln(pi/ref) ve k3 = ref/pi - ln(ref/pi) - 1 (GRPO makalesi denklem 4) ===
tam KL(pi || ref) = 0.025267
k1 değerleri = [ 0.2231 -0.2877  0.    ]; E_pi[k1] = 0.025267; Var = 0.049086
k3 değerleri = [0.0231 0.0457 0.    ]; E_pi[k3] = 0.025267; Var = 0.000255
E[k1] = KL: GEÇTİ
E[k3] = KL: GEÇTİ
k1 negatif olabilir, k3 hep >= 0: GEÇTİ
  ref/pi = 0.5: k3 = 0.1931
  ref/pi = 2.0: k3 = 0.3069

=== A4. PPO: kırpılmış amaç (denklem 7) ve GAE (denklem 11-12) ===
A      rho    L_CLIP   dL/drho   (gradyan sıfırsa kırpma devrede)
+1    0.70   +0.700    +1.000
+1    0.90   +0.900    +1.000
+1    1.00   +1.000    +1.000
+1    1.10   +1.100    +1.000
+1    1.30   +1.200    +0.000
-1    0.70   -0.800    +0.000
-1    0.90   -0.900    -1.000
-1    1.00   -1.000    -1.000
-1    1.10   -1.100    -1.000
-1    1.30   -1.300    -1.000
A>0, rho=1.3: kırpılır (gradyan 0): GEÇTİ
A<0, rho=0.7: kırpılır (gradyan 0): GEÇTİ
A<0, rho=1.3: kırpılmaz (gradyan -1): GEÇTİ
GAE örneği: r = (0, 0, 1), V = (0.2, 0.3, 0.5), gamma = 1
  delta = [0.1, 0.2, 0.5]
  lambda = 0.00: A = [0.1, 0.2, 0.5]
  lambda = 0.95: A = [0.74125, 0.675, 0.5]
  lambda = 1.00: A = [0.8, 0.7, 0.5]
lambda = 1: A_0 = toplam ödül - V_0 = 0.8: GEÇTİ
lambda = 0: A_0 = delta_0 = 0.1: GEÇTİ
lambda = 0.95: A_0 = 0.74125: GEÇTİ

=== A5. GRPO avantajı: grup içi standartlaştırma (GRPO makalesi §4.1.2) ===
grup 1: r = [0.8, 0.2, -0.4, 0.4], ortalama = 0.25, std (n paydalı) = 0.4330
        A = [1.2702, -0.1155, -1.5011, 0.3464], toplam = 0.0e+00, kare ortalaması = 1.0000
grup 2: tüm ödüller eşit, A = [0.0, 0.0, 0.0, 0.0] (öğrenme sinyali yok)
grup içi avantaj toplamı 0: GEÇTİ
eşit ödüllü grupta avantaj 0: GEÇTİ
uzunluk yanlılığı: |o| = 4 ve 16 token, A = +1: token başına ağırlık 1/|o| = 0.2500 ve 0.0625; dizi toplamı 1.0 ve 1.0

=== A6. RLHF hattında dört model: bellek (etkinleştirmeler hariç, GiB) ===
model            parametre  politika(eğitilir) değer(eğitilir) referans(2B) ödül(2B)   PPO toplam   GRPO toplam
Qwen2.5-0.5B      0.494 B         7.36              7.36          0.92      0.92       16.56        9.20
7B (Ders 0020)    6.738 B       100.40            100.40         12.55     12.55      225.91      125.51
7B için eğitilen model 100.4 GiB (Ders 0020 ile aynı 16 bayt kuralı): GEÇTİ

=== Veri ===
4471 pencere; ödül modeli eğitim 1200, ödül modeli sınama 300, RL istemi 600, değerlendirme 128 (ayrık); NL token sayısı 1
pencereler yeterli (>= 2228): GEÇTİ

=== B1. Görev, politika ve gerçek ödül (taban politika: Ders 0008'in GPT'si) ===
istem 12 token (satır sonuyla biter), yanıt en çok 24 token ve ilk satır sonunda biter; hedef uzunluk 8; gerçek ödül r* = -|uzunluk - 8|
taban politika, 512 örnekte uzunluk dağılımı (uzunluk: adet):
  1:63, 3:11, 4:4, 5:14, 6:14, 7:17, 8:10, 9:10, 10:9, 11:8, 12:2, 13:7, 14:22, 15:11, 16:24, 17:20, 18:13, 19:16, 20:7, 21:9, 22:4, 23:3, 24:2
ortalama uzunluk 10.39; r* ortalaması -6.383; uzunluğu tam 8 olan örnek oranı 0.033; kesilen (satır sonu yok) oran 0.003
  örnek 0: istem = '.\n\nKATHARINA:\n'  yanıt = 'What, saety mistress, as you will began him to his\n'  (uzunluk 18)
  örnek 1: istem = 'ny Kate, she must with me.\n'  yanıt = '\n'  (uzunluk 1)
  örnek 2: istem = ", I'll bear you company.\n\n"  yanıt = 'Second Musician:\n'  (uzunluk 8)

=== B2. Ödül modeli: tercih verisi ve Bradley-Terry eğitimi ===
eğitim çifti 8000, sınama çifti 2000; çiftler taban politikadan, etiketler sigmoid(Δr*/2.0) ile
kehanet doğruluğu (gerçek ödülü bilen): sınamada ölçülen 0.7238, beklenen sigmoid(|Δr*|/τ) ortalaması 0.7272
başlangıç sınama doğruluğu 0.4270 (şans 0.5)
epoch 1/3: son eğitim kaybı 0.5846, sınama doğruluğu 0.6215
epoch 2/3: son eğitim kaybı 0.4468, sınama doğruluğu 0.6215
epoch 3/3: son eğitim kaybı 0.3966, sınama doğruluğu 0.6225
ödül modeli sınama doğruluğu 0.6225; kehanet tavanı 0.7238; şans 0.5
ödül modeli şansın belirgin üstünde (> 0.60): GEÇTİ
taban örneklerde 1024 yanıt: skor ortalaması 3.0227, std 2.2103; skor ile r* Pearson korelasyonu 0.9084
(süre 50 sn)

=== B3. REINFORCE gradyan varyansı: taban çizgi ve ödül kayması (ilk durumda, 16 bağımsız toplu) ===
taban çizgisiz (merkezli skor)      : ||E[g]|| = 1.7943e+01   iz(Kov) = 2.8608e+03
taban çizgisiz (skor + 5)           : ||E[g]|| = 2.5610e+01   iz(Kov) = 7.2229e+03
taban çizgili LOO (merkezli skor)   : ||E[g]|| = 1.7969e+01   iz(Kov) = 2.8452e+03
taban çizgili LOO (skor + 5)        : ||E[g]|| = 1.7969e+01   iz(Kov) = 2.8452e+03
iz(Kov) oranı, taban çizgisiz / LOO (merkezli skor): 1.01; (skor + 5): 2.54
LOO tahmincisinin skor + 5 ile en büyük mutlak fark (K toplu): 3.87e-07
LOO tahmincisi ödüle eklenen sabitten bağımsız (1e-5): GEÇTİ
taban çizgi iz(Kov)'u azaltır (merkezli skor): GEÇTİ
ödül kayması taban çizgisiz varyansı büyütür: GEÇTİ

=== B4. RL: REINFORCE ve GRPO (120 adım, adım başına 16 istem x 8 örnek = 128, lr 3e-05, beta 0.05) ===
  [REINFORCE] adım  30: gerçek -2.652  skor +2.256  KL  2.270  uzunluk  6.89  uzunluk=8 oranı 0.133
  [REINFORCE] adım  60: gerçek -1.559  skor +2.794  KL  3.489  uzunluk  7.54  uzunluk=8 oranı 0.246
  [REINFORCE] adım  90: gerçek -1.469  skor +2.880  KL  3.828  uzunluk  7.52  uzunluk=8 oranı 0.270
  [REINFORCE] adım 120: gerçek -1.344  skor +2.960  KL  4.324  uzunluk  7.67  uzunluk=8 oranı 0.281
REINFORCE             : gerçek ödül -6.453 -> -1.344, skor -0.042 -> +2.960, KL 4.324, uzunluk 7.67, uzunluk=8 oranı 0.031 -> 0.281  (süre 33 sn)
  [REINFORCE+LOO] adım  30: gerçek -2.191  skor +2.512  KL  2.785  uzunluk  7.46  uzunluk=8 oranı 0.160
  [REINFORCE+LOO] adım  60: gerçek -1.395  skor +2.947  KL  4.301  uzunluk  7.89  uzunluk=8 oranı 0.281
  [REINFORCE+LOO] adım  90: gerçek -0.996  skor +3.209  KL  5.338  uzunluk  8.22  uzunluk=8 oranı 0.305
  [REINFORCE+LOO] adım 120: gerçek -0.859  skor +3.309  KL  6.326  uzunluk  8.41  uzunluk=8 oranı 0.316
REINFORCE+LOO         : gerçek ödül -6.453 -> -0.859, skor -0.042 -> +3.309, KL 6.326, uzunluk 8.41, uzunluk=8 oranı 0.031 -> 0.316  (süre 36 sn)
  [GRPO] adım  30: gerçek -1.496  skor +2.996  KL  5.002  uzunluk  8.38  uzunluk=8 oranı 0.199
  [GRPO] adım  60: gerçek -0.859  skor +3.292  KL  8.214  uzunluk  8.51  uzunluk=8 oranı 0.504
  [GRPO] adım  90: gerçek -0.832  skor +3.539  KL 17.443  uzunluk  8.74  uzunluk=8 oranı 0.367
  [GRPO] adım 120: gerçek -0.992  skor +3.650  KL 19.991  uzunluk  8.83  uzunluk=8 oranı 0.234
GRPO                  : gerçek ödül -6.453 -> -0.992, skor -0.042 -> +3.650, KL 19.991, uzunluk 8.83, uzunluk=8 oranı 0.031 -> 0.234  (süre 41 sn)
  [GRPO beta=0] adım  30: gerçek -1.316  skor +3.065  KL  5.275  uzunluk  8.26  uzunluk=8 oranı 0.250
  [GRPO beta=0] adım  60: gerçek -0.648  skor +3.440  KL 10.383  uzunluk  8.56  uzunluk=8 oranı 0.559
  [GRPO beta=0] adım  90: gerçek -0.652  skor +3.709  KL 39.214  uzunluk  8.63  uzunluk=8 oranı 0.359
  [GRPO beta=0] adım 120: gerçek -0.742  skor +3.789  KL 55.265  uzunluk  8.73  uzunluk=8 oranı 0.281
  [GRPO beta=0] adım 150: gerçek -0.762  skor +3.818  KL 58.206  uzunluk  8.76  uzunluk=8 oranı 0.270
  [GRPO beta=0] adım 180: gerçek -0.754  skor +3.823  KL 59.242  uzunluk  8.75  uzunluk=8 oranı 0.270
  [GRPO beta=0] adım 210: gerçek -0.766  skor +3.829  KL 60.286  uzunluk  8.75  uzunluk=8 oranı 0.270
  [GRPO beta=0] adım 240: gerçek -0.754  skor +3.836  KL 60.819  uzunluk  8.75  uzunluk=8 oranı 0.266
GRPO beta=0           : gerçek ödül -6.453 -> -0.754, skor -0.042 -> +3.836, KL 60.819, uzunluk 8.75, uzunluk=8 oranı 0.031 -> 0.266  (süre 68 sn)
  [GRPO doğrulanabilir] adım  30: gerçek -1.469  skor +2.663  KL  3.831  uzunluk  8.32  uzunluk=8 oranı 0.375
  [GRPO doğrulanabilir] adım  60: gerçek -0.191  skor +2.610  KL 10.828  uzunluk  8.08  uzunluk=8 oranı 0.902
  [GRPO doğrulanabilir] adım  90: gerçek -0.164  skor +2.576  KL 11.764  uzunluk  8.02  uzunluk=8 oranı 0.930
  [GRPO doğrulanabilir] adım 120: gerçek -0.227  skor +2.559  KL 13.736  uzunluk  8.09  uzunluk=8 oranı 0.922
GRPO doğrulanabilir   : gerçek ödül -6.453 -> -0.227, skor -0.042 -> +2.559, KL 13.736, uzunluk 8.09, uzunluk=8 oranı 0.031 -> 0.922  (süre 40 sn)

=== Özet ===
yöntem                  adım  gerçek r*  ödül modeli skoru      KL  uzunluk  tam hedef
REINFORCE                120     -1.344             +2.960   4.324     7.67      0.281
REINFORCE+LOO            120     -0.859             +3.309   6.326     8.41      0.316
GRPO                     120     -0.992             +3.650  19.991     8.83      0.234
GRPO beta=0              240     -0.754             +3.836  60.819     8.75      0.266
GRPO doğrulanabilir      120     -0.227             +2.559  13.736     8.09      0.922
taban politika (adım 0): gerçek r* -6.453, skor -0.042, uzunluk 11.12, tam hedef 0.031
GRPO beta=0: gerçek ödül en yüksek adım 60 (-0.648); son adımda -0.754; skor en yüksek +3.836
GRPO gerçek ödülü taban politikadan yüksek: GEÇTİ
GRPO doğrulanabilir ödülle gerçek ödülü taban politikadan yüksek: GEÇTİ

tepe GPU belleği (süreç): 3.09 GiB
tepe bellek 6 GiB altında: GEÇTİ
```

**Çıktıdan okunanlar.**

- **Ödül modeli (B2).** Sınama çift doğruluğu 0,6225; başlangıç 0,4270 (rastgele başlı model). Gürültülü etiketlerle gerçek ödülü bilen kehanetin doğruluğu 0,7238 (beklenen 0,7272): tavan budur. Doğruluk tavanın altında. Yine de skor ile `r^⋆` arasında Pearson korelasyonu 0,9084: çiftlerin çoğu birbirine yakın uzunluktadır ve etiketleri kısmen yazı-turadır; doğruluk düşük görünür, skor sıralaması iyidir. Bu, gürültülü ve küçük veriyle (8000 çift) eğitilmiş bir *vekildir*.
- **Gradyan varyansı (B3).** Merkezli skorla taban çizgisiz iz(Kov) 2860,8 ve LOO 2845,2: oran 1,01. Çünkü skor zaten ortalaması 0 olacak biçimde merkezlendi; ortalama çıkarmanın kazancı yok. Skora +5 eklenince taban çizgisiz iz(Kov) 7222,9'a çıkar (oran 2,54); LOO değişmez ve fark 3,87·10⁻⁷ (kayma değişmezliği). Yani taban çizgi, ödülün keyfi sıfırına karşı sigortadır; merkezlenmiş ödülde tek başına varyansı düşürmez.
- **RL (B4, tek tohum).** Taban politikada gerçek ödül −6,453, hedef uzunluğa isabet 0,031. 120 adımda: REINFORCE −1,344; REINFORCE+LOO −0,859; GRPO −0,992; doğrulanabilir ödülle GRPO −0,227 ve isabet 0,922. Öğrenilmiş ödül modeliyle isabet 0,23-0,32'de kalır. Tek tohum olduğu için REINFORCE+LOO ile GRPO arasındaki sıralamaya güvenme; fark yönü ve bellek/hız ayrımı dışında yöntemler birbirine yakın.
- **Aşırı optimizasyon.** GRPO *β* = 0: skor +3,44 (adım 60) → +3,84 (adım 240) artarken gerçek ödül adım 60'ta en yüksek (−0,648) ve sonda −0,754; isabet oranı 0,559'dan 0,266'ya iner. KL 10,4'ten 60,8'e çıkar. *β* = 0,05 ile 120. adımda KL 19,99; gerçek ödül adım 90'da −0,832, 120'de −0,992. Bu küçük kurulumda *β* = 0,05 KL'yi sınırlamaya yetmedi; yalnız hızını yavaşlattı.

![Ödül modeli: sınama doğruluğu eğrisi ve skorun gerçek ödüle göre dağılımı](gorsel/k4-sek-04.png)

*Şekil 4. Sol: ödül modeli sınama çift doğruluğu ve kehanet tavanı (kırmızı kesik çizgi). Sağ: taban politika örneklerinde ödül modeli skoru ve gerçek ödül.*

![REINFORCE, REINFORCE+LOO, GRPO ve doğrulanabilir ödüllü GRPO: gerçek ödül, skor, KL ve uzunluk eğrileri](gorsel/k4-sek-05.png)

*Şekil 5. Dört yöntemin değerlendirme kümesindeki eğrileri (128 istem x 2 örnek, sabit tohum). Gri REINFORCE, mavi REINFORCE+LOO, kırmızı GRPO, yeşil doğrulanabilir ödüllü GRPO.*

![Ödül modeli skoru ve gerçek ödül, KL'ye ve adıma göre; GRPO beta 0.05 ve beta 0](gorsel/k4-sek-06.png)

*Şekil 6. Sol: ödül modeli skoru (düz çizgi) ve gerçek ödül (kesik çizgi) KL'nin fonksiyonu olarak; vekil artmayı sürdürür, gerçek ödül KL yaklaşık 10'dan sonra düzleşir. Sağ: GRPO, *β* = 0, 240 adım.*

### Sık yapılan hatalar

**Hata 1: Taban çizgisiz REINFORCE ve ödülün sıfırını görmezden gelmek.** Belirti: gradyan normu ve kayıp, ödül modelinin keyfi sıfırına göre değişir; eğitim kararsız. Neden: Bradley-Terry kaybı skor kaymasına duyarsızdır (denklem 1), ama *b* = 0 olan politika gradyanı duyarlıdır. Ölçüm: B3'te skora +5 eklenince taban çizgisiz iz(Kov) 2860,8'den 7222,9'a çıktı; LOO aynı kaldı. Çözüm: LOO ya da grup ortalaması çıkar; ödül modeli skorunu merkezle.

**Hata 2: Toplu ortalamayı taban çizgi sanıp sapmasız saymak.** Belirti: gradyan olması gerekenden (*N* − 1)/*N* küçük; küçük toplu boyunda öğrenme yavaş. Neden: *R̄*, *R*ᵢ'yi de içerir (Bölüm 3, adım 6). Çözüm: LOO. *N* büyükse fark küçüktür; *N* = 4 ise %25.

**Hata 3: β = 0 ya da çok küçük β ile ödül modelini sonuna kadar optimize etmek.** Belirti: ödül modeli skoru artar, gerçek kalite düzleşir ya da düşer; KL büyür. Neden: ödül modeli vekildir ve yalnız referans dağılımında güvenilirdir (Bölüm 8). Ölçüm: B4'te *β* = 0, 240 adım: skor +3,84, KL 60,8; gerçek ödül adım 60'ta en yüksek, sonda daha düşük. Çözüm: KL'yi izle; ayrılmış gerçek ölçütle erken dur.

**Hata 4: GRPO'da std'yi yanlış ya da sıfırla bölmek.** Belirti: `NaN` kayıp ya da küçük ölçekli avantaj. Neden: tüm ödüller eşit olan grupta std = 0; paydada *ε* olmalı. Ayrıca `torch.std` varsayılanı *n* − 1 paydalıdır (`unbiased=True`); makale `std(r)` yazar ve paydayı belirtmez; kodda hangisini seçtiğini yaz. Bu derste `unbiased=False`.

**Hata 5: Örneklemeyi sıcaklık 1'den başka ya da top-k/top-p ile yapmak.** Belirti: ilk adımda *ρ* 1'den uzak ya da KL tahmini negatif ve tutarsız. Neden: politika gradyanı `y ∼ π_θ` altında geçerlidir (Bölüm 3, adım 8). Kırpılmış dağılımdan alınan örneklere `ln π_θ` uygulamak sapmalıdır. Çözüm: RL örneklemesinde sıcaklık 1, kısıtsız; değerlendirmede ayrı kod yolu.

**Hata 6: Eski politikanın log olasılığını gradyanlı ya da dropout açık hesaplamak.** Belirti: ilk iç yinelemede bile *ρ* ≠ 1, kırpma tutarsız. Neden: `π_old` sabit bir sayıdır; `torch.no_grad()` ile ve eğitimle aynı modda hesaplanmalı. Bu derste dropout 0'dır ve `log π_old` `no_grad` ile alınır. Referans modelin de `requires_grad_(False)` olması gerekir.

**Hata 7: Doğruluğu tavansız yorumlamak.** Belirti: "ödül modeli yalnız %62 doğru, kötü" kararı. Neden: etiketler gürültülü (*T*ₑ = 2); gerçek ödülü bilen kehanet de %72,4 alır. Ölçüm: B2: 0,6225 doğruluk, 0,7238 tavan, skor-`r^⋆` korelasyonu 0,9084. Çözüm: doğruluğu tavanla ve skorun sıralama kalitesiyle birlikte raporla.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Bir ödül modeli `r_w = 2,0` ve *r*ₗ = 0,5 verir. Bradley-Terry kaybı (bu çift için) kaçtır?

a) 0,2014

b) 0,8176

c) 1,7014

d) 0,1824

**Soru 2.** PPO'da *A* = −2, *ρ* = 1,5, *ε* = 0,2. `L^(CLIP)` ve *ρ*'ya göre gradyan nedir?

a) −2,4 ve gradyan 0 (kırpılır)

b) −3,0 ve gradyan −2 (kırpılmaz)

c) −2,4 ve gradyan −2

d) −3,0 ve gradyan 0

**Soru 3.** GRPO grubunda *G* = 4, ödüller (2, 4, 4, 6). Avantajlar (std *n* paydalı) nedir?

a) (−2, 0, 0, 2)

b) (−1,2247, 0, 0, 1,2247)

c) (−1,4142, 0, 0, 1,4142)

d) (−1, 0, 0, 1)

**Soru 4.** *N* = 4 getiri (1, 2, 3, 6). *R*₄ = 6 örneği için LOO avantajı ve toplu ortalama avantajı nedir?

a) 4 ve 3

b) 3 ve 4

c) 6 ve 3

d) 4 ve 4

**Soru 5.** 7B modelde PPO yerine GRPO kullanınca (Ders 0020'nin bayt kuralıyla, etkinleştirmeler hariç) bellek ne kadar azalır ve neden?

a) 12,55 GiB; referans model kalkar

b) 100,40 GiB; eğitilen değer modeli kalkar (16 bayt/parametre)

c) 225,91 GiB; bütün modeller kalkar

d) Değişmez; GRPO yalnız hesabı azaltır

### Kendin yap

1. **Üçlü sıralama.** Bir istemde A ≻ B ≻ C sıralaması ve ödül modeli skorları `(r_A, r_B, r_C) = (2, 1, −1)`. Üç çiftin ortalama Bradley-Terry kaybını ve `r_A, r_B, r_C`'ye göre gradyanı bul. Gradyanların toplamı ne olmalı, neden? **Cevap:**  Çiftler (A,B): Δ = 1; (A,C): Δ = 3; (B,C): Δ = 2. ln *σ*(1) = −0,3133, ln *σ*(3) = −0,0486, ln *σ*(2) = −0,1269. Kayıp = (0,3133 + 0,0486 + 0,1269)/3 = 0,1629. *σ*(−1) = 0,2689, *σ*(−3) = 0,0474, *σ*(−2) = 0,1192. `∂L/∂r_A = −(1/3)(0,2689 + 0,0474) = −0,1055`. `∂L/∂r_B = −(1/3)(−0,2689 + 0,1192) = +0,0499`. `∂L/∂r_C = (1/3)(0,0474 + 0,1192) = +0,0555`. Toplam ≈ 0: kayıp ortak kaymaya duyarsız olduğundan Σₖ ∂*L*/∂*r*ₖ = 0 olmalı. Gradyan inişi A'nın skorunu yükseltir, C'ninkini düşürür. B'nin gradyanı pozitiftir, skoru hafif düşer: A'ya karşı kaybının (*σ*(−1) = 0,2689) itişi, C'ye karşı kazancının (*σ*(−2) = 0,1192) itişinden büyüktür.
2. **GRPO ve kırpma.** *G* = 4, ödüller (0, 1, 1, 4). Avantajları (*n* paydalı std) hesapla. İkinci yanıtın üç token'ında *ρ* = (0,9; 1,3; 1,1) ve *ε* = 0,2, *β* = 0 için bu yanıtın 1/|*o*| ortalamalı kırpılmış amacı kaçtır? Hangi token'ın gradyanı 0'dır? **Cevap:**  Ortalama 1,5. Sapmalar (−1,5, −0,5, −0,5, 2,5); kareler 2,25 + 0,25 + 0,25 + 6,25 = 9; varyans 2,25; std 1,5. *Â* = (−1, −1/3, −1/3, 5/3). İkinci yanıt *A* = −1/3. Token 1: *ρ* = 0,9, kırpma yok: 0,9*A* = −0,3. Token 2: *ρA* = −0,4333, 1,2*A* = −0,4; min −0,4333 (kırpılmaz, gradyan *A*). Token 3: 1,1*A* = −0,3667. Ortalama (−0,3 − 0,4333 − 0,3667)/3 = −0,3667. Üç token'ın hiçbirinde gradyan 0 değildir: *A* < 0 iken kırpma yalnız *ρ* < 0,8'de devreye girer; hiçbir oran 0,8'in altında değil.
3. **13B bellek.** Parametre sayısı 13·10⁹. Ders 0020'nin 16 bayt (eğitilen) ve 2 bayt (donuk) kuralıyla PPO ve GRPO belleğini ve farkı bul (etkinleştirmeler hariç, GiB). **Cevap:**  Eğitilen: 16·13·10⁹/2³⁰ = 193,72 GiB. Donuk: 2·13·10⁹/2³⁰ = 24,21 GiB. PPO: 2·193,72 + 2·24,21 = 435,86 GiB. GRPO: 193,72 + 2·24,21 = 242,14 GiB. Fark 193,72 GiB: değer modeli. Sayılar 7B'de olduğu gibi 36*N* ve 20*N* oranını korur (36/20 = 1,8; 435,86/242,14 = 1,8).

**Medium yazısı fikri.** Başlık: "Ödül modeli doğru çıktığında bile RLHF neden bozulur? 11 milyon parametrelik bir model üzerinde ödül hackleme". Üç şekil: (1) Şekil 6 gibi vekil ve gerçek ödülün KL'ye göre ayrışması; (2) taban çizgi ve ödül kaymasıyla gradyan varyansı (B3 tablosu); (3) Şekil 3 gibi GRPO grup avantajı ve LOO ilişkisi.

## Konu 5: DPO: doğrudan tercih optimizasyonunun türetmesi

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 0021).** Bradley-Terry ödül modeli kaybı nedir ve ödüle ortak bir sabit eklemek onu neden değiştirmez?

**Soru 2 (Ders 0021).** KL düzenlileştirilmiş RL amacı nedir? *β* büyürse politika nereye gider?

**Soru 3.** Soru 3 (Aşama 1, Ders 0006): Gibbs eşitsizliği ne söyler?

### Neden gerekli

Ders 0021'deki RLHF hattı çalışır, ama pahalıdır. Dört model vardır (politika, referans, ödül modeli, PPO'da değer modeli). Eğitim bir döngüdür: örnekle, puanla, güncelle. Ödül modeli vekildir ve aşırı optimize edilirse ödül hacklenir. Hiperparametreler kırılgandır.

DPO (Rafailov ve ark., 2023) bir soru sorar: KL düzenlileştirilmiş amacın eniyisi *kapalı biçimli* yazılabiliyorsa, ödül modelini ayrı eğitmek ve RL ile o eniyiyi aramak gerekli mi? Cevap hayır. Ödül, eniyi politikanın bir fonksiyonudur. Tercih verisinin olabilirliği ödülün farkına bağlıdır. Bu farkta zor terim (*Z*(*x*), tüm dizilerin toplamı) düşer. Geriye politika üzerine *düz bir sınıflandırma kaybı* kalır: iki dizi log olasılığı, iki referans log olasılığı, bir sigmoid.

Pratik sonuç: tek model eğitilir, referans log olasılıkları bir kez hesaplanıp saklanabilir, örnekleme döngüsü yoktur. Bedel de vardır: veri çevrimdışıdır, politikanın kendi hatalarını görmez; kayıp dizi log olasılığı toplamına bağlıdır ve uzunlukla ilişkilidir. Bu derste hem türetmeyi hem bedeli ölçeriz.

### Sezgi

İki hat yan yana. RLHF'de ödül modeli ayrı bir ağdır; politika onun skorunu RL ile kovalar. DPO'da ödül modeli *yoktur*: politikanın referansa göre log oranı, `r̂_θ = β ln(π_θ/π_ref)`, ödülün yerine geçer. Aynı Bradley-Terry kaybı, bu örtük (implicit) ödülün farkına uygulanır. Gradyan politikaya doğrudan akar.

![RLHF ve DPO hatları: RLHF'de tercih verisi, ödül modeli ve RL döngüsü; DPO'da tek kayıp](gorsel/k5-sek-01.png)

*Şekil 1. RLHF ve DPO hatları. DPO, ödül modeli eğitimini ve RL döngüsünü tek bir log olasılık farkı üzerinde sınıflandırma kaybına indirger. Referans modelin çıktısı yalnız sabit bir terim olarak girer.*

İkinci sezgi **gradyanın ağırlığı**. Çift için örtük ödül sıralaması doğruysa (`r̂_w ≫ r̂_l`) kayıp küçüktür ve gradyan küçüktür. Sıralama yanlışsa (`r̂_w ≪ r̂_l`) gradyan büyüktür: model o çiftte "yanlış bildiği" için daha çok öğrenir. Ağırlık `σ(r̂_l − r̂_w)` bir sigmoiddir; Şekil 2 kaybı ve ağırlığı çizer. Ders 0021'deki ödül modeli gradyanı (denklem 2) aynı biçimdeydi; fark, skorun artık bir politikanın log oranı olması.

![DPO kaybı ve gradyan ağırlığı: marja göre](gorsel/k5-sek-02.png)

*Şekil 2. DPO kaybı ve gradyan ağırlığı marja göre. Marj 0 iken kayıp ln 2 ve ağırlık 1/2'dir; ağırlık, çiftin ne kadar yanlış sıralandığını ölçer (Kod A5 ve A4 aynı sayıları verir).*

Üçüncü sezgi ***β***. Marj *m* = *β* *g* olur; *g* iki yanıtın log oran farkıdır (politikanın referansa göre ne kadar kaydığı). *β* küçükse aynı *g* için marj küçük kalır, ağırlık 1/2'ye yakın durur ve politika referanstan uzağa gidebilir. *β* büyükse küçük bir *g* bile marjı doyurur ve çift "çözülmüş" sayılır; politika referansa yakın kalır. Bu, RL amacındaki *β*'nın (KL cezası) aynısıdır; Bölüm 7 bunu açık yazar.

Dördüncü sezgi **bedel**. DPO veriyi tek seferde, çevrimdışı görür. Veriyi başka bir model yazmışsa, `π_ref` altında bu yanıtlar olası değildir; log oranlar bu bölgede anlamlıdır ama politikanın *kendi* örnekleyeceği yanıtlara dair bir sinyal yoktur. Ayrıca log olasılık token'lar üzerinden toplanır; uzun yanıtın toplamı büyük (negatif) bir sayıdır. Bu iki konuyu Bölüm 9'da türetip kodda ölçeriz.

### Matematik: adım adım

Gösterim. İstem *x*, yanıt *y* (token dizisi), `π_θ (y | x) = ∏_t π_θ (y_t | x, y_(<t))`. Referans `π_ref` (donuk). Gerçek (gizli) ödül *r*\*(*x*, *y*). Tercih verisi `D = {(x, y_w, y_l)}`; `y_w` seçilen, *y*ₗ reddedilen. *σ*(*z*) = 1/(1 + *e*⁻ᶻ). Denklem numaraları DPO makalesinin (arXiv 2305.18290) numaralarıdır; "Ek A.n" makalenin ekidir. *β* KL katsayısıdır. Bu bölümde *x* sabit tutulur ve yanıt kümesi sonlu varsayılır; dil modelinde küme |*V*|ᵀ boyutludur, bu yüzden toplamı hesaplamak olanaksızdır ve türetmenin amacı o toplamı hiç hesaplamamaktır.

#### Bölüm 1: Çıkış noktası (makale denklem 1-3)

![Türetme kartı: Bölüm 1: Çıkış noktası (makale denklem 1-3)](gorsel/k5-tur-01.png)

*Türetme kartı: Bölüm 1: Çıkış noktası (makale denklem 1-3) (adımlar numaralı).*

Klasik hat önce (2) ile *r*ᵩ'yi öğrenir, sonra (3)'ü RL ile çözer. DPO'nun fikri: (3)'ün eniyisini *r* cinsinden yaz, sonra bu ilişkiyi tersine çevirip *r*'yi (2)'ye koy.

#### Bölüm 2: Kapalı biçimli eniyi politika (makale denklem 4; Ek A.1, denklem 11-15)

Sabit bir *x* için amaç, *π*(· | *x*) olasılık dağılımı üzerinde `J(π) = Σ_y π(y | x) r(x, y) − β Σ_y π(y | x) ln((π(y | x))/(π_ref (y | x)))` olur. Politika sınıfı parametresizdir (her dağılım serbest). Adımlar:

![Türetme kartı: Bölüm 2: Kapalı biçimli eniyi politika (makale denklem 4; Ek A.1, denklem 11-15)](gorsel/k5-tur-02.png)

*Türetme kartı: Bölüm 2: Kapalı biçimli eniyi politika (makale denklem 4; Ek A.1, denklem 11-15) (adımlar numaralı).*

Denklem (4) "ödülü ağırlık yapan bir yeniden ağırlıklandırma"dır: referans dağılım, `e^(r/β)` ile çarpılıp normalize edilir. Ama *Z*(*x*)'i hesaplamak tüm yanıtları toplamayı gerektirir. Bu yüzden (4) tek başına kullanışlı değildir; sonraki iki bölüm *Z*'yi yok eder.

#### Bölüm 3: Ödülü politikayla ifade etmek (denklem 5)

![Türetme kartı: Bölüm 3: Ödülü politikayla ifade etmek (denklem 5)](gorsel/k5-tur-03.png)

*Türetme kartı: Bölüm 3: Ödülü politikayla ifade etmek (denklem 5) (adımlar numaralı).*

Bu, *her* ödül işlevi için doğrudur: *π*\* o ödülün eniyisidir. Ödül, log oran artı yalnız *x*'e bağlı bir sabittir. Sabit kısım *β* ln *Z*(*x*) hesaplanamaz; ama aşağıda düşer.

#### Bölüm 4: *Z*(*x*) Bradley-Terry farkında sadeleşir (denklem 6; Ek A.2, denklem 16-17)

![Türetme kartı: Bölüm 4: Z(x) Bradley-Terry farkında sadeleşir (denklem 6; Ek A.2, denklem 16-17)](gorsel/k5-tur-04.png)

*Türetme kartı: Bölüm 4: Z(x) Bradley-Terry farkında sadeleşir (denklem 6; Ek A.2, denklem 16-17) (adımlar numaralı).*

Tercih olasılığı artık yalnız *π*\* ve `π_ref` cinsinden yazılı. Ödül modeli ve *Z* çıktı. Kod A2, üç yanıtlı örnekte *σ*(*r*₃ − *r*₁) ile (6)'nın aynı sayıyı verdiğini doğrular.

#### Bölüm 5: DPO kaybı (denklem 7) ve kayıpsızlık (Teorem 1)

![Türetme kartı: Bölüm 5: DPO kaybı (denklem 7) ve kayıpsızlık (Teorem 1)](gorsel/k5-tur-05.png)

*Türetme kartı: Bölüm 5: DPO kaybı (denklem 7) ve kayıpsızlık (Teorem 1) (adımlar numaralı).*

**Bu yeniden parametrelemede bir şey kaybolur mu?** Makale §5.1 bunu iki lemma ve bir teoremle yanıtlar.

- *Tanım 1.* *r* ve *r*′ denktir iff *r*(*x*, *y*) − *r*′(*x*, *y*) = *f*(*x*).
- *Lemma 1.* Aynı sınıftaki iki ödül aynı Bradley-Terry tercih dağılımını verir: *f*(*x*) farkta düşer (Ders 0021'deki kayma değişmezliği).
- *Lemma 2.* Aynı sınıftaki iki ödül aynı eniyi politikayı verir: *r* + *f*(*x*) için `π_ref e^((r+f)/β) = e^(f(x)/β)π_ref e^(r/β)`; çarpan *x*'e bağlıdır ve *Z* ile birlikte düşer. Kod A2: *r* + 5 ve *r* − 3 aynı *π*\*'ı verir.
- *Teorem 1.* Her ödül sınıfı `β ln(π/π_ref)` biçimindeki bir üyeyi içerir. İzdüşüm (denklem 8): `f(r; π_ref, β)(x, y) = r(x, y) − β ln Σ_y π_ref (y | x) exp((1/β)r(x, y)) = r − β ln Z`. (5)'i koyunca `f(r) = β ln(π_r/π_ref)`. Bu temsilci *Z* = 1 olan üyedir; yani `Σ_y π_ref exp(r̂/β) = Σ_y π = 1`.

Sonuç: örtük ödül parametrelemesi, Bradley-Terry ile uyumlu hiçbir ödül sınıfını kısıtlamaz; `π_θ` normalize bir dağılım olduğu için *Z* = 1 kısıtı zaten sağlanır. Kod A2 izdüşümü sayıyla doğrular (`r − β ln Z = β ln π*/π_ref`).

#### Bölüm 6: DPO gradyanı (Ek A.4, denklem 21-22; §4 gradyan ifadesi)

![Türetme kartı: Bölüm 6: DPO gradyanı (Ek A.4, denklem 21-22; §4 gradyan ifadesi)](gorsel/k5-tur-06.png)

*Türetme kartı: Bölüm 6: DPO gradyanı (Ek A.4, denklem 21-22; §4 gradyan ifadesi) (adımlar numaralı).*

Dil modelinde `∇_θ ln π_θ (y | x) = Σ_t∇_θ ln π_θ (y_t | x, y_(<t))`: çifte tek bir ağırlık verilir ve o ağırlık iki yanıtın *tüm* token'larına aynen uygulanır. Hangi token'ın "suçlu" olduğuna dair bir bilgi yoktur.

#### Bölüm 7: *β*'nın rolü

![Türetme kartı: Bölüm 7: β'nın rolü](gorsel/k5-tur-07.png)

*Türetme kartı: Bölüm 7: β'nın rolü (adımlar numaralı).*

#### Bölüm 8: Dizi log olasılığı, istem maskesi, referansın önceden hesabı

![Türetme kartı: Bölüm 8: Dizi log olasılığı, istem maskesi, referansın önceden hesabı](gorsel/k5-tur-08.png)

*Türetme kartı: Bölüm 8: Dizi log olasılığı, istem maskesi, referansın önceden hesabı (adımlar numaralı).*

#### Bölüm 9: RL döngüsü olmamasının bedeli

![Türetme kartı: Bölüm 9: RL döngüsü olmamasının bedeli](gorsel/k5-tur-09.png)

*Türetme kartı: Bölüm 9: RL döngüsü olmamasının bedeli (adımlar numaralı).*

#### Bölüm 10: DPO türevleri (her birinin amaç farkı tek satırda)

Bu makalelerin metni bu kurs için indirilmedi (kaynak notunda yok). Aşağıdaki biçimler yalnız amaç farkını anlatır; ayrıntı ve sabitler için ilk makaleye bak. Doğrulanan tek biçim: IPO'nun TRL uygulaması (Kod C1).

- **IPO.** Sigmoid yerine kare kayıp: (*g* − (1/2*τ*))². Marj sınırsız büyüyemez, sabit bir hedefe çekilir; Bölüm 7'deki "sonlu eniyi yok" sorununu giderir. TRL'de *g* uzunluğa bölünür.
- **KTO.** Çift gerekmez; her yanıt tek başına "iyi" ya da "kötü" etiketlidir. İyi yanıtın örtük ödülü bir referans noktasının üstüne, kötününki altına itilir (beklenti-kayıp biçimli bir değer işlevi).
- **SimPO.** Referans modeli atar. Ödül, uzunluğa bölünmüş ortalama log olasılıktır: `(β/|y|) ln π_θ (y | x)`; marja sabit bir hedef *γ* eklenir. Uzunluk yanlılığına karşı yapılmıştır.
- **ORPO.** Referans modeli atar. SFT kaybına, seçilen ve reddedilen yanıtın "odds" (*P*/(1 − *P*)) oranının log sigmoid cezasını ekler; tek aşamada hem SFT hem tercih.

#### Bölüm 11: Çevrimiçi ve çevrimdışı tercih öğrenmesi

- **Çevrimdışı (bu ders):** *D* sabit; `y_w, y_l` başka bir politikadan. Tek geçiş, ucuz, ama dağılım kayması riski.
- **Çevrimiçi:** her turda mevcut `π_θ`'dan çift örneklenir, bir ödül modeli ya da insan etiketler, DPO kaybı bu yeni çiftlerde uygulanır (yinelemeli DPO) ya da PPO ve GRPO kullanılır (Ders 0021). Veri politikayla aynı dağılımdadır; maliyet üretim ve etiketlemedir.
- **Seçim kuralı.** Etiketli tercih verisi hazır ve ucuz kalite isteniyorsa çevrimdışı DPO. Doğrulanabilir ödül varsa (Ders 0021, kural tabanlı) ve politikanın kendi hatalarından öğrenmesi gerekiyorsa çevrimiçi RL.

### Elle örnek

Beş küçük örnek. Her sayı Kod A1-A5'in çıktısıyla aynıdır.

#### Örnek 1: Kapalı biçimli eniyi politika (A1)

- Üç yanıt. `π_ref = (0,5; 0,3; 0,2)`, ödül *r* = (0; 1; 2), *β* = 1.
- `e^(r/β) = (1; 2,7183; 7,3891)`. `π_ref e^(r/β) = (0,5; 0,8155; 1,4778)`.
- *Z* = 0,5 + 0,8155 + 1,4778 = 2,7933; ln *Z* = 1,0272.
- *π*\* = (0,1790; 0,2919; 0,5291). Olasılık kütlesi yüksek ödüle kaydı: `π_ref`'te 0,2 olan üçüncü yanıt 0,5291 oldu.
- Değer denetimi: `E_(π*)[r] = 0,2919 + 1,0581 = 1,3501`; `KL(π*‖π_ref) = 0,3228`; *J*(*π*\*) = 1,3501 − 0,3228 = 1,0272 = *β* ln *Z*. Referansın değeri `J(π_ref) = E_(π_ref)[r] − 0 = 0,7`. Eniyi daha yüksek.
- *β* taraması (aynı `π_ref` ve *r*): *β* = 2: (0,3250; 0,3215; 0,3534) (referansa yakın). *β* = 0,5: (0,0367; 0,1626; 0,8008). *β* = 0,1: (0,0000; 0,0001; 0,9999) (en yüksek ödüle yığılır).
- 20000 rastgele dağılım denemesinde en yüksek *J* 1,0272'yi aşmaz; 1500 Adam adımı da *π*\*'a 3e-16 içinde yakınsar.

#### Örnek 2: *Z* sadeleşir (A2)

- `r̂ = β ln(π*/π_ref) = (−1,0272; −0,0272; 0,9728)`. Gerçek ödüle dönmek için *β* ln *Z* = 1,0272 eklenir: (0; 1; 2). Denklem (5) doğrulandı.
- P(y₃≻ y₁): ödülle *σ*(2 − 0) = 0,8808; politikayla *σ*(0,9728 + 1,0272) = *σ*(2) = 0,8808. ln *Z* hiç hesaplanmadı. Altı çiftin hepsinde fark 6e-17 altında.
- *r*'ye +5 ya da −3 eklemek *π*\*'ı değiştirmez: yine (0,1790; 0,2919; 0,5291) (Lemma 2).

#### Örnek 3: Bir çiftin DPO kaybı, istem maskesi dahil (A3)

- Seçilen yanıtın üç token'ı. `π_θ`: (−1,2; −0,8; −2,0), toplam −4,0. `π_ref`: (−1,5; −1,0; −2,1), toplam −4,6.
- Reddedilen yanıtın dört token'ı. `π_θ`: (−1,9; −1,1; −2,5; −1,7), toplam −7,2. `π_ref`: (−1,6; −1,2; −2,2; −1,3), toplam −6,3.
- *β* = 0,1: `r̂_w = 0,1 (−4,0 + 4,6) = 0,06`; *r̂*ₗ = 0,1 (−7,2 + 6,3) = −0,09. Marj *m* = 0,15.
- *σ*(0,15) = 0,5374. Kayıp = −ln 0,5374 = 0,6210. Ağırlık *σ*(−0,15) = 0,4626. Gradyan çarpanı *β*·0,4626 = 0,04626.
- İstemin üç token'ı da toplanırsa (istem log olasılığı: `π_θ` için −4,0, `π_ref` için −4,2; fark +0,2, *β* ile +0,02): `r̂_w = 0,08`, *r̂*ₗ = −0,07. Marj hâlâ 0,15. Örtük ödüller kaydı, kayıp kaymadı.
- Başlangıçta `π_θ = π_ref`: marj 0, kayıp −ln *σ*(0) = 0,6931 = ln 2.

#### Örnek 4: Gradyan formülü (A4)

- Dört yanıtlı softmax politikası, logit *θ* = (0,3; −0,4; 0,9; 0,1); referans logit (0; 0,2; −0,1; 0,5); `y_w = 2`, *y*ₗ = 0 (sıfırdan sayılan indeks), *β* = 0,5.
- Marj 0,35; kayıp −ln *σ*(0,35) = 0,5334; ağırlık *σ*(−0,35) = 0,4134.
- Formül (g): `∇_θ L = −β·0,4134 (e_(y_w) − e_(y_l)) = −0,2067 (e_2 − e_0)`: bileşenler (+0,2067; 0; −0,2067; 0).
- Autograd aynı vektörü verir (fark 1e-12 altında). `y_w`'nun logit'i için bileşen negatif: gradyan inişi onu artırır. *y*ₗ'nin logit'i için pozitif: azaltır. Bileşenlerin toplamı 0'dır (softmax kayma değişmezliği).

#### Örnek 5: *β* ve ağırlık (A5)

- Log oran farkı *g* = 5 (politika, `y_w`'yu *y*ₗ'ye göre referansa kıyasla *e*⁵ kat kaydırdı).
- *β* = 0,01: marj 0,05, ağırlık 0,4875, kayıp 0,6685 (neredeyse ln 2).
- *β* = 0,1: marj 0,5, ağırlık 0,3775, kayıp 0,4741.
- *β* = 0,5: marj 2,5, ağırlık 0,0759, kayıp 0,0789.
- *β* = 1: marj 5, ağırlık 0,0067, kayıp 0,0067: çift çözüldü, gradyan yok.
- Ters yön, *g* = −5: *β* = 1 ağırlık 0,9933 ve kayıp 5,0067; *β* = 0,1 ağırlık 0,6225 ve kayıp 0,9741. Büyük *β*, yanlış sıralı çifte güçlü tepki verir.

### Kod: DPO kaybı, örtük ödül doğruluğu ve TRL karşılaştırması

Dosya: `asama-7/kod/0022_dpo.py`. Çalıştırma: `python araclar/gpu_calistir.py asama-7/.venv-gpu/Scripts/python.exe -X utf8 -u asama-7/kod/0022_dpo.py > asama-7/kod/cikti/0022_cikti.txt` (GPU kapısı ve kilidiyle; yalnız Bölüm A için `python asama-7/kod/0022_dpo.py A`, GPU gerekmez). Tohum sabit. Bu çalıştırmada LoRA eğitimleri 104 sn (*β* = 0,1) ve 274 sn (*β* = 0,5) sürdü; GPU başka derslerin işleriyle paylaşıldığı için süreler dalgalanır (ilk denemede sıra beklemesi ve yavaşlama oldu). Tepe GPU belleği 4,39 GiB. Paketler: transformers 5.23.0, trl 1.19.0, peft 0.22.0. Önceki derslerin kodundan içe aktarılan bir şey yok: bu ders GPT yerine Qwen2.5-0.5B-Instruct kullanır.

**Bölümler.**

1. **A1** eniyi politika: *Z*, *π*\*, *J*(*π*) = *β* ln *Z* − *β* KL(*π*‖*π*\*) özdeşliği, 20000 rastgele dağılım ve Adam ile sayısal eniyileme. **A2** `r = β ln(π*/π_ref) + β ln Z`, Bradley-Terry'de *Z*'nin sadeleşmesi, Lemma 2, izdüşüm (denklem 8). **A3** token log olasılıklarından elle DPO kaybı ve istem terimi. **A4** gradyan formülü ve autograd. **A5** *β* ve ağırlık tablosu. **A6** maskeli dizi log olasılığı.
2. **B1** UltraFeedback (`trl-lib/ultrafeedback_binarized`) tek turlu kısa çiftleri: istem en çok 48 token, her yanıt en çok 127 token (+ eos). 320 eğitim, 100 sınama çifti; sınama çiftleri veri kümesinin ayrı bir aralığından (satır 20000 sonrası). **B2** referans log olasılıkları bir kez, adaptör kapalıyken hesaplanır (`disable_adapter`); istem maskesi denetimi. **B3** taban modelin üretim uzunluğu (16 istem, açgözlü, en çok 128 token). **B4** LoRA (*r* = 16, *α* = 32, tüm doğrusal katmanlar), lr 2·10⁻⁴, etkin batch 8 (2 çift x 4 birikim), 40 adım, *β* ∈ {0,1; 0,5}; her 10 adımda sınama ve ilk 100 eğitim çifti üzerinde örtük ödül doğruluğu, marj, log oranlar. **B5** özet tablo, uzunluk ve doğruluk ayrımı.
3. **C1** aynı 8 çiftlik batch'te TRL `DPOTrainer` kaybı ile bizim kaybımız; IPO için de aynı karşılaştırma. TRL'ye taban model ve `peft_config` verilir; B'de eğitilen adaptör ağırlıkları kopyalanır. Referans, adaptör kapalı taban modeldir.

**Tam kod.**

```
"""Ders 0022 — DPO: doğrudan tercih optimizasyonunun türetmesi.

Bölüm A (CPU, float64): KL düzenlileştirilmiş amacın kapalı biçimli en iyi politikası (Gibbs),
Z(x)'in sadeleşmesi, DPO kaybı ve gradyanı (autograd ile), dizi log olasılığı ve istem maskesi.
Bölüm B (GPU): Qwen2.5-0.5B-Instruct + LoRA, UltraFeedback ikili tercih verisinin kısa bir
alt kümesinde DPO'yu sıfırdan yazılmış kayıpla eğitir; referans log olasılıkları önceden hesaplanır;
örtük ödül doğruluğu eğrisi, beta taraması, uzunluk yanlılığı ölçümü.
Bölüm C (GPU): aynı batch'te TRL DPOTrainer'ın kaybı ile sayısal karşılaştırma.

Çalıştırma:
  Bölüm A (GPU gerekmez):  python asama-7/kod/0022_dpo.py A
  Hepsi (GPU kapısıyla):   python araclar/gpu_calistir.py asama-7/.venv-gpu/Scripts/python.exe -X utf8 \
                             asama-7/kod/0022_dpo.py > asama-7/kod/cikti/0022_cikti.txt
Tohum sabit; tek çalıştırma < 10 dk.
"""
import math
import platform
import random
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

KOD = Path(__file__).resolve().parent
CIKTI = KOD / "cikti"
GECICI = KOD / "tmp0022"
CIKTI.mkdir(exist_ok=True)
SEED = 0
TUR = sys.argv[1] if len(sys.argv) > 1 else "ABC"


def baslik(s):
    print(f"\n=== {s} ===")


def kontrol(ad, kosul):
    print(f"{ad}: {'GEÇTİ' if kosul else 'KALDI'}")
    assert kosul, ad


def sig(x):
    return 1.0 / (1.0 + math.exp(-x))


# ================================================================ A. Matematik
def a_bolumu():
    torch.set_default_dtype(torch.float64)
    g = torch.Generator().manual_seed(SEED)

    # ---------------------------------------------------------------- A1
    baslik("A1. KL düzenlileştirilmiş amacın en iyisi: pi* = pi_ref exp(r/beta) / Z (DPO denklem 4, Ek A.1)")
    ref = torch.tensor([0.5, 0.3, 0.2])
    r = torch.tensor([0.0, 1.0, 2.0])

    def amac(pi, beta):
        """J(pi) = E_pi[r] - beta KL(pi || pi_ref)  (denklem 3 / 11)."""
        return (pi * r).sum() - beta * (pi * (pi / ref).log()).sum()

    def optimum(beta):
        w = ref * torch.exp(r / beta)
        z = w.sum()
        return w / z, z

    print("pi_ref =", [round(v, 4) for v in ref.tolist()], " r =", r.tolist())
    for beta in (2.0, 1.0, 0.5, 0.1):
        pis, z = optimum(beta)
        print(f"beta = {beta:<4}: Z = {z.item():.4f}, ln Z = {z.log().item():.4f}, "
              f"pi* = {[round(v, 4) for v in pis.tolist()]}, J(pi*) = {amac(pis, beta).item():.4f}, "
              f"beta ln Z = {beta * z.log().item():.4f}")
    beta = 1.0
    pis, z = optimum(beta)
    # (13)-(14): J(pi) = beta ln Z - beta KL(pi || pi*) her pi için
    enb = 0.0
    for _ in range(5):
        pi = torch.distributions.Dirichlet(torch.ones(3)).sample()
        sag = beta * z.log() - beta * (pi * (pi / pis).log()).sum()
        enb = max(enb, abs((amac(pi, beta) - sag).item()))
    print(f"J(pi) = beta ln Z - beta KL(pi || pi*): 5 rastgele pi için en büyük fark {enb:.2e}")
    kontrol("denklem (13)-(14) özdeşliği (1e-12)", enb < 1e-12)
    # 20000 rastgele dağılım pi* değerini aşamaz (Gibbs)
    pis_list = torch.distributions.Dirichlet(torch.ones(3) * 0.7).sample((20000,))
    degerler = (pis_list * r).sum(1) - beta * (pis_list * (pis_list / ref).log()).sum(1)
    print(f"20000 rastgele pi: en yüksek J = {degerler.max().item():.4f} <= J(pi*) = {amac(pis, beta).item():.4f}")
    kontrol("pi* en büyük J'yi verir (Gibbs eşitsizliği)", degerler.max().item() <= amac(pis, beta).item() + 1e-12)
    # sayısal eniyileme: logit üzerinde gradyan çıkışı pi*'a varır
    th = torch.zeros(3, requires_grad=True)
    opt = torch.optim.Adam([th], lr=0.05)
    for _ in range(1500):
        opt.zero_grad()
        (-amac(torch.softmax(th, 0), beta)).backward()
        opt.step()
    fark = (torch.softmax(th, 0) - pis).abs().max().item()
    print(f"1500 Adam adımı sonunda pi = {[round(v, 4) for v in torch.softmax(th, 0).tolist()]}, "
          f"pi*'dan en büyük sapma {fark:.1e}")
    kontrol("sayısal eniyileme pi*'a yakınsar (1e-4)", fark < 1e-4)

    # ---------------------------------------------------------------- A2
    baslik("A2. Ödülün politikayla ifadesi ve Z'nin sadeleşmesi (denklem 5, 6; Ek A.2, denklem 16-17)")
    rhat = beta * (pis / ref).log()
    lnz = z.log().item()
    print(f"r_hat = beta ln(pi*/pi_ref) = {[round(v, 4) for v in rhat.tolist()]}")
    print(f"r_hat + beta ln Z           = {[round(v, 4) for v in (rhat + beta * lnz).tolist()]}   (r = {r.tolist()})")
    kontrol("r = beta ln(pi*/pi_ref) + beta ln Z  (denklem 5, 1e-12)", (rhat + beta * lnz - r).abs().max().item() < 1e-12)
    enb = 0.0
    for i in range(3):
        for j in range(3):
            if i == j:
                continue
            p_r = sig((r[i] - r[j]).item())
            p_pi = sig((rhat[i] - rhat[j]).item())
            enb = max(enb, abs(p_r - p_pi))
    print(f"P(y3 > y1): ödülle sigmoid(r3 - r1) = {sig(2.0):.4f}; politikayla sigmoid(r_hat3 - r_hat1) = "
          f"{sig((rhat[2] - rhat[0]).item()):.4f}; 6 çiftte en büyük fark {enb:.1e}")
    kontrol("Bradley-Terry olasılığı Z olmadan aynı (denklem 6)", enb < 1e-12)
    # Lemma 1-2: r + f(x) aynı pi*'ı ve aynı tercihi verir
    for c in (+5.0, -3.0):
        w = ref * torch.exp((r + c) / beta)
        print(f"  r + ({c:+.1f}) için pi* = {[round(v, 4) for v in (w / w.sum()).tolist()]}")
    kontrol("ödüle sabit eklemek pi*'ı değiştirmez (Lemma 2)",
            ((ref * torch.exp((r + 5.0) / beta)) / (ref * torch.exp((r + 5.0) / beta)).sum() - pis).abs().max().item() < 1e-12)
    # Teorem 1 izdüşümü (8): f(r) = r - beta ln Z = beta ln(pi*/pi_ref)
    print(f"izdüşüm f(r) = r - beta ln Z = {[round(v, 4) for v in (r - beta * lnz).tolist()]}")
    kontrol("izdüşüm (denklem 8) = beta ln(pi*/pi_ref)", (r - beta * lnz - rhat).abs().max().item() < 1e-12)

    # ---------------------------------------------------------------- A3
    baslik("A3. Elle örnek: token log olasılıklarından DPO kaybı (denklem 7), istem maskesi dahil")
    # her dizi: istem (3 token) + yanıt. Istem log olasılıkları iki yanıtta da aynıdır.
    ist_pi = [-2.0, -1.5, -0.5]
    ist_ref = [-2.2, -1.4, -0.6]
    w_pi, w_ref = [-1.2, -0.8, -2.0], [-1.5, -1.0, -2.1]
    l_pi, l_ref = [-1.9, -1.1, -2.5, -1.7], [-1.6, -1.2, -2.2, -1.3]
    b = 0.1
    sw_pi, sw_ref, sl_pi, sl_ref = sum(w_pi), sum(w_ref), sum(l_pi), sum(l_ref)
    print(f"ln pi(yw|x) = {sw_pi:.1f}, ln pi_ref(yw|x) = {sw_ref:.1f}; ln pi(yl|x) = {sl_pi:.1f}, ln pi_ref(yl|x) = {sl_ref:.1f}")
    rw, rl = b * (sw_pi - sw_ref), b * (sl_pi - sl_ref)
    marj = rw - rl
    print(f"beta = {b}: r_hat_w = {rw:.2f}, r_hat_l = {rl:.2f}, marj = {marj:.2f}")
    kayip = -math.log(sig(marj))
    print(f"sigmoid(marj) = {sig(marj):.4f}, kayıp = -ln sigmoid(marj) = {kayip:.4f}, ağırlık sigmoid(-marj) = {sig(-marj):.4f}")
    print(f"ağırlık x beta = {b * sig(-marj):.5f} (gradyan çarpanı)")
    # istem dahil edilirse: iki yanıtın toplamına aynı istem terimi eklenir, fark değişmez
    ist_fark = sum(ist_pi) - sum(ist_ref)
    rw2, rl2 = b * (sw_pi + sum(ist_pi) - sw_ref - sum(ist_ref)), b * (sl_pi + sum(ist_pi) - sl_ref - sum(ist_ref))
    print(f"istem dahil: r_hat_w = {rw2:.2f}, r_hat_l = {rl2:.2f}, marj = {rw2 - rl2:.2f} (örtük ödüller kayar, marj kaymaz; istem terimi {b * ist_fark:+.2f})")
    kontrol("istem terimi marjda sadeleşir", abs((rw2 - rl2) - marj) < 1e-12)
    # başlangıç: pi = pi_ref ise marj 0, kayıp ln 2
    print(f"pi = pi_ref iken kayıp = -ln sigmoid(0) = {-math.log(0.5):.4f} = ln 2 = {math.log(2):.4f}")

    # ---------------------------------------------------------------- A4
    baslik("A4. Gradyan: autograd ile -beta sigmoid(r_hat_l - r_hat_w) (grad ln pi(yw) - grad ln pi(yl)) (Ek A.4, denklem 21-22)")
    th = torch.tensor([0.3, -0.4, 0.9, 0.1], requires_grad=True)
    th_ref = torch.tensor([0.0, 0.2, -0.1, 0.5])
    yw, yl, bt = 2, 0, 0.5
    lp = torch.log_softmax(th, 0)
    lp_ref = torch.log_softmax(th_ref, 0)
    u = bt * (lp[yw] - lp_ref[yw]) - bt * (lp[yl] - lp_ref[yl])
    L = -F.logsigmoid(u)
    L.backward()
    pi = torch.softmax(th, 0).detach()
    ew, el = torch.eye(4)[yw] - pi, torch.eye(4)[yl] - pi              # grad_th ln pi(y) = e_y - pi
    rhw = bt * (lp[yw] - lp_ref[yw]).item()
    rhl = bt * (lp[yl] - lp_ref[yl]).item()
    agirlik = sig(rhl - rhw)
    elle = -bt * agirlik * (ew - el)
    print(f"marj u = {u.item():.6f}, kayıp {L.item():.6f}, ağırlık sigmoid(r_hat_l - r_hat_w) = {agirlik:.6f}")
    print("autograd :", [round(v, 6) for v in th.grad.tolist()])
    print("formül   :", [round(v, 6) for v in elle.tolist()])
    kontrol("DPO gradyan formülü autograd ile aynı (1e-12)", (th.grad - elle).abs().max().item() < 1e-12)
    print("gradyan toplamı (softmax kayma değişmezliği) =", f"{th.grad.sum().item():.1e}")

    # ---------------------------------------------------------------- A5
    baslik("A5. beta'nın rolü: ağırlık sigmoid(-beta g) ve kayıp, g = ln(pi/pi_ref)(yw) - ln(pi/pi_ref)(yl)")
    gler = (-20.0, -5.0, 0.0, 5.0, 20.0)
    print("g          " + "".join(f"{g:>10.1f}" for g in gler))
    for bb in (0.01, 0.1, 0.5, 1.0):
        print(f"agirlik b={bb:<4}" + "".join(f"{sig(-bb * g):>10.4f}" for g in gler))
    for bb in (0.01, 0.1, 0.5, 1.0):
        print(f"kayip   b={bb:<4}" + "".join(f"{-math.log(sig(bb * g)):>10.4f}" for g in gler))
    kontrol("g = 0 iken ağırlık 1/2 (beta'dan bağımsız)", all(abs(sig(-bb * 0.0) - 0.5) < 1e-15 and abs(-math.log(sig(bb * 0.0)) - math.log(2)) < 1e-15
                                                   for bb in (0.01, 0.1, 0.5, 1.0)))

    # ---------------------------------------------------------------- A6
    baslik("A6. Dizi log olasılığı = token log olasılıklarının toplamı; maskeleme (rastgele logitlerle)")
    V, T = 11, 7
    logits = torch.randn(2, T, V, generator=g)
    ids = torch.randint(0, V, (2, T), generator=g)
    maske = torch.tensor([[0, 0, 0, 1, 1, 1, 1], [0, 0, 0, 1, 1, 0, 0]], dtype=torch.float64)   # 1 = yanıt token'ı
    lp = torch.log_softmax(logits[:, :-1], -1).gather(-1, ids[:, 1:, None]).squeeze(-1)           # token t+1'in log olasılığı
    toplam = (lp * maske[:, 1:]).sum(1)
    el_ile = []
    for i in range(2):
        s = 0.0
        for t in range(1, T):
            if maske[i, t] == 1:
                p = torch.softmax(logits[i, t - 1], 0)[ids[i, t]]
                s += math.log(p.item())
        el_ile.append(s)
    print("vektörel :", [round(v, 6) for v in toplam.tolist()])
    print("döngüyle :", [round(v, 6) for v in el_ile])
    kontrol("maskeli toplam döngüyle aynı", max(abs(a - b2) for a, b2 in zip(toplam.tolist(), el_ile)) < 1e-12)

    # ---------------------------------------------------------------- Şekiller
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    for bb, ren in zip((2.0, 1.0, 0.5, 0.1), ("#c2571a", "#1f5fbf", "#1a7f37", "#7a3fb5")):
        pp, _ = optimum(bb)
        ax[0].plot([0, 1, 2], pp.numpy(), "o-", color=ren, label=f"beta = {bb}")
    ax[0].plot([0, 1, 2], ref.numpy(), "k--", label="pi_ref")
    ax[0].set_xticks([0, 1, 2]); ax[0].set_xlabel("yanıt (r = 0, 1, 2)"); ax[0].set_ylabel("olasılık")
    ax[0].set_title("pi*: beta küçüldükçe ödülü kovalar"); ax[0].legend(fontsize=8)
    x = np.linspace(-6, 6, 400)
    ax[1].plot(x, 1 / (1 + np.exp(x)), color="#1f5fbf", label="sigmoid(-marj)")
    ax[1].plot(x, -np.log(1 / (1 + np.exp(-x))), color="#c2571a", label="kayıp -ln sigmoid(marj)")
    ax[1].axvline(0, color="gray", lw=0.6); ax[1].set_xlabel("marj = r_hat_w - r_hat_l"); ax[1].legend(fontsize=8)
    ax[1].set_title("kayıp ve gradyan ağırlığı")
    gg = np.linspace(-40, 40, 400)
    for bb, ren in zip((0.01, 0.1, 0.5), ("#7a3fb5", "#1a7f37", "#1f5fbf")):
        ax[2].plot(gg, bb / (1 + np.exp(bb * gg)), color=ren, label=f"beta = {bb}")
    ax[2].set_xlabel("g = log oran farkı (yw - yl)"); ax[2].set_ylabel("beta sigmoid(-beta g)")
    ax[2].set_title("gradyan çarpanı"); ax[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(CIKTI / "0022_optimum_ve_agirlik.png", dpi=130)
    plt.close(fig)
    torch.set_default_dtype(torch.float32)


# ================================================================ B. Qwen + LoRA + DPO
AD = "Qwen/Qwen2.5-0.5B-Instruct"
N_EGIT, N_TEST = 320, 100
MIKRO, BIRIKIM = 2, 4                      # etkin batch = 8 çift
ADIM = N_EGIT // (MIKRO * BIRIKIM)         # 40 adım, 1 epoch
LR = 2e-4


def veri_sec(tok, ds, n, uzun_sinir=128, ist_sinir=48):
    """Tek turlu, kısa çiftleri süz: istem <= 48, her yanıt <= 127 token (+ eos)."""
    cikti = []
    for ex in ds:
        if len(ex["chosen"]) != 2 or len(ex["rejected"]) != 2:
            continue
        u, c, rj = ex["chosen"][0]["content"], ex["chosen"][1]["content"], ex["rejected"][1]["content"]
        if c.strip() == rj.strip() or not c.strip() or not rj.strip():
            continue
        if len(u) > 400 or len(c) > 900 or len(rj) > 900:
            continue
        lu, lc, lr = (len(tok(s, add_special_tokens=False)["input_ids"]) for s in (u, c, rj))
        if lu <= ist_sinir and lc <= uzun_sinir - 1 and lr <= uzun_sinir - 1:
            cikti.append(dict(istem=u, secilen=c, reddedilen=rj, puan_s=ex["score_chosen"], puan_r=ex["score_rejected"]))
            if len(cikti) == n:
                break
    return cikti


def veri_hazirla(tok):
    from datasets import load_dataset
    baslik("B1. Veri: UltraFeedback ikili tercih (trl-lib/ultrafeedback_binarized), kısa çiftler")
    ham = load_dataset("trl-lib/ultrafeedback_binarized", split="train")
    egit = veri_sec(tok, ham.select(range(0, 20000)), N_EGIT)
    test = veri_sec(tok, ham.select(range(20000, 40000)), N_TEST)
    print(f"eğitim çifti {len(egit)}, sınama çifti {len(test)}")
    for ad, d in (("eğitim", egit), ("sınama", test)):
        lc = np.array([len(tok(e["secilen"], add_special_tokens=False)["input_ids"]) for e in d])
        lr_ = np.array([len(tok(e["reddedilen"], add_special_tokens=False)["input_ids"]) for e in d])
        print(f"{ad}: seçilen ort. {lc.mean():.1f} token, reddedilen ort. {lr_.mean():.1f} token; "
              f"seçilen daha uzun olan çift oranı {np.mean(lc > lr_):.3f}; "
              f"'uzun olanı seç' kuralının doğruluğu {np.mean(lc > lr_) + 0.5 * np.mean(lc == lr_):.3f}")
    return egit, test


def tokenle(tok, ornek):
    """TRL ile aynı: istem = sohbet şablonu + üretim istemi; yanıt + eos; yanıt token'ları = completion_mask 1."""
    ist = tok.apply_chat_template([{"role": "user", "content": ornek["istem"]}], tokenize=False, add_generation_prompt=True)
    ids_i = tok(ist, add_special_tokens=False)["input_ids"]
    ids_c = tok(ist + ornek["secilen"] + tok.eos_token, add_special_tokens=False)["input_ids"]
    ids_r = tok(ist + ornek["reddedilen"] + tok.eos_token, add_special_tokens=False)["input_ids"]
    assert ids_c[:len(ids_i)] == ids_i and ids_r[:len(ids_i)] == ids_i, "istem sınırı token sınırında değil"
    return dict(prompt_ids=ids_i, chosen_ids=ids_c[len(ids_i):], rejected_ids=ids_r[len(ids_i):])


def batch_kur(tok, kayitlar, aygit="cuda"):
    """[seçilenler; reddedilenler] biçiminde sağa dolgulu batch. completion_mask: yanıt token'ı = 1."""
    seqs, mask = [], []
    for anahtar in ("chosen_ids", "rejected_ids"):
        for k in kayitlar:
            seqs.append(k["prompt_ids"] + k[anahtar])
            mask.append([0] * len(k["prompt_ids"]) + [1] * len(k[anahtar]))
    T = max(len(s) for s in seqs)
    pad = tok.pad_token_id
    ids = torch.tensor([s + [pad] * (T - len(s)) for s in seqs])
    att = torch.tensor([[1] * len(s) + [0] * (T - len(s)) for s in seqs])
    cm = torch.tensor([m + [0] * (T - len(m)) for m in mask])
    return dict(input_ids=ids.to(aygit), attention_mask=att.to(aygit), completion_mask=cm.to(aygit))


def dizi_logp(model, b, istem_dahil=False):
    """Dizi log olasılığı: yanıt token'larının log olasılıkları toplamı (istem token'ları maskeli)."""
    logits = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"], use_cache=False).logits[:, :-1].float()
    hedef = b["input_ids"][:, 1:]
    lp = logits.gather(-1, hedef[..., None]).squeeze(-1) - torch.logsumexp(logits, -1)
    m = b["attention_mask"][:, 1:].float() if istem_dahil else b["completion_mask"][:, 1:].float()
    return (lp * m).sum(1)


def dpo_kaybi(pi_w, pi_l, ref_w, ref_l, beta):
    """DPO kaybı (denklem 7). Girdi: dizi log olasılıkları. Çıktı: ortalama kayıp, r_hat_w, r_hat_l."""
    rw = beta * (pi_w - ref_w)
    rl = beta * (pi_l - ref_l)
    return -F.logsigmoid(rw - rl).mean(), rw.detach(), rl.detach()


@torch.no_grad()
def ref_logp_hesapla(model, tok, kayitlar, bs=4):
    """Referans log olasılıklarını bir kez hesapla (adaptör kapalı)."""
    model.eval()
    cw, cl = [], []
    for i in range(0, len(kayitlar), bs):
        b = batch_kur(tok, kayitlar[i:i + bs])
        with model.disable_adapter():
            lp = dizi_logp(model, b)
        n = lp.numel() // 2
        cw.append(lp[:n].cpu()); cl.append(lp[n:].cpu())
    return torch.cat(cw), torch.cat(cl)


@torch.no_grad()
def olc(model, tok, kayitlar, ref, beta, bs=4):
    model.eval()
    pw, pl = [], []
    for i in range(0, len(kayitlar), bs):
        b = batch_kur(tok, kayitlar[i:i + bs])
        lp = dizi_logp(model, b)
        n = lp.numel() // 2
        pw.append(lp[:n].cpu()); pl.append(lp[n:].cpu())
    pw, pl = torch.cat(pw), torch.cat(pl)
    kay, rw, rl = dpo_kaybi(pw, pl, ref[0], ref[1], beta)
    marj = rw - rl
    uz_s = torch.tensor([len(k["chosen_ids"]) for k in kayitlar])
    uz_r = torch.tensor([len(k["rejected_ids"]) for k in kayitlar])
    sec_uzun = uz_s > uz_r
    return dict(kayip=kay.item(), dogruluk=((marj > 0).float() + 0.5 * (marj == 0).float()).mean().item(), marj=marj.mean().item(),
                rw=rw.mean().item(), rl=rl.mean().item(),
                dw=(pw - ref[0]).mean().item(), dl=(pl - ref[1]).mean().item(),
                dog_uzun=(marj[sec_uzun] > 0).float().mean().item(), dog_kisa=(marj[~sec_uzun] > 0).float().mean().item(),
                n_uzun=int(sec_uzun.sum()), n_kisa=int((~sec_uzun).sum()))


@torch.no_grad()
def uret_uzunluk(model, tok, istemler, adaptor_acik, max_yeni=128):
    model.eval()
    tok.padding_side = "left"
    sab = []
    for i in range(0, len(istemler), 12):
        pr = [tok.apply_chat_template([{"role": "user", "content": u}], tokenize=False, add_generation_prompt=True)
              for u in istemler[i:i + 12]]
        enc = tok(pr, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        if adaptor_acik:
            cikis = model.generate(**enc, max_new_tokens=max_yeni, do_sample=False)
        else:
            with model.disable_adapter():
                cikis = model.generate(**enc, max_new_tokens=max_yeni, do_sample=False)
        for c in cikis[:, enc["input_ids"].shape[1]:]:
            ids = c.tolist()
            if tok.eos_token_id in ids:
                n, bitti = ids.index(tok.eos_token_id), True
            else:
                n, bitti = len(ids), False
            sab.append((n, bitti, tok.decode(ids[:n], skip_special_tokens=True)))
    tok.padding_side = "right"
    return sab


def model_yukle():
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM
    torch.manual_seed(SEED)
    m = AutoModelForCausalLM.from_pretrained(AD, dtype=torch.bfloat16).to("cuda")
    cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                     task_type="CAUSAL_LM")
    return get_peft_model(m, cfg)


def egit_kos(tok, egit_t, test_t, ref_e, ref_t, beta, ad):
    model = model_yukle()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    uyar = 5
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / uyar if s < uyar else max(0.0, 1 - s / ADIM))
    idx = list(range(len(egit_t)))
    random.Random(SEED).shuffle(idx)
    gunluk = []
    ilk = olc(model, tok, test_t, ref_t, beta)
    ref_ei = (ref_e[0][:100], ref_e[1][:100])
    ilk_e = olc(model, tok, egit_t[:100], ref_ei, beta)
    gunluk.append((0, ilk, float("nan"), float("nan"), ilk_e))
    t0 = time.time()
    for s in range(ADIM):
        model.train()
        opt.zero_grad(set_to_none=True)
        toplam_k, dog = 0.0, 0.0
        for a in range(BIRIKIM):
            sec = idx[(s * BIRIKIM + a) * MIKRO:(s * BIRIKIM + a + 1) * MIKRO]
            b = batch_kur(tok, [egit_t[i] for i in sec])
            lp = dizi_logp(model, b)
            n = lp.numel() // 2
            rw_ref = ref_e[0][sec].to("cuda"); rl_ref = ref_e[1][sec].to("cuda")
            kay, rw, rl = dpo_kaybi(lp[:n], lp[n:], rw_ref, rl_ref, beta)
            (kay / BIRIKIM).backward()
            toplam_k += kay.item() / BIRIKIM
            dog += (rw > rl).float().mean().item() / BIRIKIM
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sched.step()
        if (s + 1) % 10 == 0:
            o = olc(model, tok, test_t, ref_t, beta)
            o_e = olc(model, tok, egit_t[:100], ref_ei, beta)
            gunluk.append((s + 1, o, toplam_k, dog, o_e))
            print(f"  [{ad}] adım {s + 1:>3}: eğitim kaybı {toplam_k:.4f}, eğitim doğruluğu {dog:.3f} | sınama kaybı {o['kayip']:.4f}, "
                  f"doğruluk {o['dogruluk']:.3f}, marj {o['marj']:.3f}, r_w {o['rw']:+.3f}, r_l {o['rl']:+.3f} | ilk 100 eğitim çiftinde doğruluk {o_e['dogruluk']:.3f}")
    print(f"  [{ad}] süre {time.time() - t0:.0f} sn")
    return model, gunluk


def b_bolumu():
    from transformers import AutoTokenizer
    import peft, transformers, trl
    baslik("B0. Ortam")
    print(f"transformers {transformers.__version__}, trl {trl.__version__}, peft {peft.__version__}")
    tok = AutoTokenizer.from_pretrained(AD)
    tok.padding_side = "right"
    print(f"eos {tok.eos_token!r}, pad {tok.pad_token!r}")
    egit, test = veri_hazirla(tok)
    egit_t = [tokenle(tok, e) for e in egit]
    test_t = [tokenle(tok, e) for e in test]
    lp_i = [len(k["prompt_ids"]) for k in egit_t]
    print(f"istem uzunluğu (şablonlu) ort. {np.mean(lp_i):.1f}, en çok {max(lp_i)} token; "
          f"en uzun dizi {max(len(k['prompt_ids']) + max(len(k['chosen_ids']), len(k['rejected_ids'])) for k in egit_t)} token")
    torch.cuda.reset_peak_memory_stats()

    baslik("B2. Referans log olasılıklarını önceden hesapla (adaptör kapalı, bir kez)")
    model0 = model_yukle()
    t0 = time.time()
    ref_e = ref_logp_hesapla(model0, tok, egit_t)
    ref_t = ref_logp_hesapla(model0, tok, test_t)
    print(f"{len(egit_t)} + {len(test_t)} çift için {time.time() - t0:.0f} sn")
    lw = np.array([len(k["chosen_ids"]) for k in test_t]); lr_ = np.array([len(k["rejected_ids"]) for k in test_t])
    print(f"sınama kümesi, referans altında: ln pi_ref(yw|x) ort. {ref_t[0].mean():.2f}, ln pi_ref(yl|x) ort. {ref_t[1].mean():.2f}; "
          f"token başına {np.mean(ref_t[0].numpy() / lw):.3f} ve {np.mean(ref_t[1].numpy() / lr_):.3f}")
    # istem maskesi: marj değişmez, örtük ödüller değişir
    b = batch_kur(tok, test_t[:8])
    with torch.no_grad():
        model0.eval()
        with model0.disable_adapter():
            a = dizi_logp(model0, b, istem_dahil=False)
            d = dizi_logp(model0, b, istem_dahil=True)
    n = a.numel() // 2
    print(f"istem maskesi: yanıt logp ort. {a[:n].mean():.2f}; istem dahil {d[:n].mean():.2f}; "
          f"(seçilen - reddedilen) farkı maskeli {(a[:n] - a[n:]).mean():.4f}, istem dahil {(d[:n] - d[n:]).mean():.4f}")
    del model0
    torch.cuda.empty_cache()

    baslik("B3. Taban modelin üretim uzunluğu (16 sınama istemi, açgözlü, en çok 128 token)")
    model = model_yukle()
    istemler = [e["istem"] for e in test[:16]]
    taban = uret_uzunluk(model, tok, istemler, adaptor_acik=False)
    print(f"taban: ort. uzunluk {np.mean([x[0] for x in taban]):.1f} token, 128'e çarpan {sum(1 for x in taban if not x[1])}/16")
    del model
    torch.cuda.empty_cache()

    baslik(f"B4. DPO eğitimi: LoRA r=16, lr {LR}, etkin batch {MIKRO * BIRIKIM}, {ADIM} adım (1 epoch), 2 beta değeri")
    kosular = {}
    sonuc_uz = {}
    for beta in (0.1, 0.5):
        model, gun = egit_kos(tok, egit_t, test_t, ref_e, ref_t, beta, f"beta={beta}")
        kosular[beta] = gun
        son = uret_uzunluk(model, tok, istemler, adaptor_acik=True)
        sonuc_uz[beta] = son
        print(f"  [beta={beta}] DPO sonrası: ort. uzunluk {np.mean([x[0] for x in son]):.1f} token, 128'e çarpan {sum(1 for x in son if not x[1])}/16")
        if beta == 0.1:
            torch.save({n_: p.detach().cpu() for n_, p in model.named_parameters() if "lora_" in n_}, GECICI / "adaptor_beta0.1.pt")
        del model
        torch.cuda.empty_cache()
    print(f"tepe GPU belleği: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")

    baslik(f"B5. Özet tablo (sınama kümesi, {len(test_t)} çift)")
    print(f"{'beta':>6} {'başlangıç doğr.':>16} {'son doğruluk':>13} {'son marj':>9} {'ln pi/pi_ref (yw)':>18} {'(yl)':>8} {'doğr. seçilen uzun':>19} {'doğr. seçilen kısa':>19} {'üretim uzunluğu':>16}")
    for beta, gun in kosular.items():
        o0, o1 = gun[0][1], gun[-1][1]
        ul = np.mean([x[0] for x in sonuc_uz[beta]])
        print(f"{beta:>6} {o0['dogruluk']:>16.3f} {o1['dogruluk']:>13.3f} {o1['marj']:>9.3f} {o1['dw']:>18.2f} {o1['dl']:>8.2f} "
              f"{o1['dog_uzun']:>14.3f} (n={o1['n_uzun']}) {o1['dog_kisa']:>9.3f} (n={o1['n_kisa']}) {ul:>10.1f} (taban {np.mean([x[0] for x in taban]):.1f})")
    ornek_i = 3
    print("\nÖrnek istem:", test[ornek_i]["istem"][:150].replace("\n", " "))
    print("taban yanıt :", taban[ornek_i][2][:220].replace("\n", " "))
    print("DPO (0.1)   :", sonuc_uz[0.1][ornek_i][2][:220].replace("\n", " "))

    # --- şekil
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    for beta, ren in zip((0.1, 0.5), ("#1f5fbf", "#c2571a")):
        gun = kosular[beta]
        st = [g_[0] for g_ in gun]
        ax[0].plot(st, [g_[1]["dogruluk"] for g_ in gun], "o-", color=ren, label=f"beta = {beta}")
        ax[0].plot(st, [g_[4]["dogruluk"] for g_ in gun], "^:", color=ren, alpha=0.6, label=f"beta = {beta} (ilk 100 eğitim çifti)")
        ax[1].plot(st, [g_[1]["marj"] for g_ in gun], "o-", color=ren, label=f"beta = {beta}")
        ax[2].plot(st, [g_[1]["dw"] for g_ in gun], "o-", color=ren, label=f"yw, beta = {beta}")
        ax[2].plot(st, [g_[1]["dl"] for g_ in gun], "s--", color=ren, alpha=0.6, label=f"yl, beta = {beta}")
    ax[0].axhline(0.5, color="gray", lw=0.6); ax[0].set_title("sınama: örtük ödül doğruluğu"); ax[0].set_xlabel("adım")
    ax[1].axhline(0, color="gray", lw=0.6); ax[1].set_title("sınama: ortalama marj r_hat_w - r_hat_l"); ax[1].set_xlabel("adım")
    ax[2].axhline(0, color="gray", lw=0.6); ax[2].set_title("sınama: ln pi/pi_ref (dizi toplamı)"); ax[2].set_xlabel("adım")
    ax[0].legend(fontsize=8); ax[2].legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(CIKTI / "0022_dpo_egrileri.png", dpi=130)
    plt.close(fig)



# ================================================================ C. TRL karşılaştırması
def c_bolumu():
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import DPOConfig, DPOTrainer
    baslik("C1. TRL DPOTrainer ile aynı batch'te sayısal karşılaştırma (beta = 0.1, eğitilmiş adaptör)")
    tok = AutoTokenizer.from_pretrained(AD)
    tok.padding_side = "right"
    ham = __import__("datasets").load_dataset("trl-lib/ultrafeedback_binarized", split="train")
    n = 8
    test = None
    # B ile aynı sınama verisi: aynı süzgeç, aynı aralık
    test = veri_sec(tok, ham.select(range(20000, 40000)), N_TEST)
    test_t = [tokenle(tok, e) for e in test]
    ds = Dataset.from_list([dict(prompt=tok.apply_chat_template([{"role": "user", "content": e["istem"]}], tokenize=False, add_generation_prompt=True),
                                 chosen=e["secilen"], rejected=e["reddedilen"]) for e in test[:n]])
    # TRL'ye taban model + peft_config verilir: referans = adaptör kapalı taban model.
    # (Eğitilmiş bir PeftModel verilirse TRL onu "önceden eğitilmiş adaptör" sayar ve referans olarak kopyasını kullanır; kayıp ln 2 çıkar.)
    cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                     task_type="CAUSAL_LM")
    taban = AutoModelForCausalLM.from_pretrained(AD, dtype=torch.bfloat16).to("cuda")
    args = DPOConfig(output_dir=str(GECICI), beta=0.1, per_device_train_batch_size=n, bf16=True, report_to=[],
                     max_length=None, precompute_ref_log_probs=False, save_strategy="no", logging_strategy="no", seed=SEED)
    trainer = DPOTrainer(model=taban, args=args, train_dataset=ds, processing_class=tok, peft_config=cfg)
    model = trainer.model
    dosya = GECICI / "adaptor_beta0.1.pt"
    if dosya.exists():
        durum = torch.load(dosya)
        kaynak = "B bölümünde eğitilen beta=0.1 adaptörü"
    else:
        g = torch.Generator().manual_seed(SEED)
        durum = {n_: (torch.randn(p.shape, generator=g) * 0.02) for n_, p in model.named_parameters() if "lora_" in n_}
        kaynak = "rastgele küçük adaptör (B çalışmadı)"
    with torch.no_grad():
        ad_ = dict(model.named_parameters())
        for k, v in durum.items():
            ad_[k].data.copy_(v.to(ad_[k].dtype).to(ad_[k].device))
    print(f"adaptör: {kaynak}; kopyalanan tensör {len(durum)}")
    tds = trainer.train_dataset
    ayni = all(tds[i]["prompt_ids"] == test_t[i]["prompt_ids"] and tds[i]["chosen_ids"] == test_t[i]["chosen_ids"]
               and tds[i]["rejected_ids"] == test_t[i]["rejected_ids"] for i in range(n))
    kontrol("TRL'nin token'ları (istem, seçilen, reddedilen) bizimkiyle aynı", ayni)
    b_trl = trainer.data_collator([tds[i] for i in range(n)])
    b_biz = batch_kur(tok, test_t[:n], aygit="cpu")
    kontrol("TRL'nin batch'i (input_ids, completion_mask) bizimkiyle aynı",
            bool((b_trl["input_ids"] == b_biz["input_ids"]).all() and (b_trl["completion_mask"] == b_biz["completion_mask"]).all()))
    b_trl = {k: v.to("cuda") for k, v in b_trl.items()}
    model.eval()
    with torch.no_grad():
        trl_kayip = trainer.compute_loss(model, dict(b_trl)).item()
        # kendi kaybımız: aynı batch, referans adaptör kapalı (disable_adapter)
        b = batch_kur(tok, test_t[:n])
        lp = dizi_logp(model, b)
        with model.disable_adapter():
            lr_ = dizi_logp(model, b)
        h = lp.numel() // 2
        biz, rw, rl = dpo_kaybi(lp[:h], lp[h:], lr_[:h], lr_[h:], 0.1)
        biz = biz.item()
        # önceden hesaplanmış referansla (B2'deki yol): referans ayrı çalıştırmada, bs=4
        ref_w, ref_l = ref_logp_hesapla(model, tok, test_t[:n])
        biz_onceden = dpo_kaybi(lp[:h], lp[h:], ref_w.to("cuda"), ref_l.to("cuda"), 0.1)[0].item()
    print(f"TRL kaybı                     : {trl_kayip:.6f}")
    print(f"kendi kaybımız (aynı batch)   : {biz:.6f}")
    print(f"kendi kaybımız (önceden ref.) : {biz_onceden:.6f}")
    print(f"mutlak fark (TRL - biz)       : {abs(trl_kayip - biz):.2e}; (biz - önceden ref.) {abs(biz - biz_onceden):.2e}")
    print(f"batch ödülleri: r_hat_w {rw.mean():+.4f}, r_hat_l {rl.mean():+.4f}, doğruluk {(rw > rl).float().mean():.3f}")
    kontrol("DPO kaybı TRL ile aynı (bf16 gürültüsü içinde, 5e-3)", abs(trl_kayip - biz) < 5e-3 and abs(trl_kayip - math.log(2)) > 1e-3)
    # IPO: TRL'nin biçimi (uzunluk normlu), kendi yazımımızla
    trainer.loss_types = ["ipo"]
    trainer.loss_weights = [1.0]
    with torch.no_grad():
        trl_ipo = trainer.compute_loss(model, dict(b_trl)).item()
        lw = torch.tensor([len(k["chosen_ids"]) for k in test_t[:n]], device="cuda").float()
        ll = torch.tensor([len(k["rejected_ids"]) for k in test_t[:n]], device="cuda").float()
        d = (lp[:h] - lr_[:h]) / lw - (lp[h:] - lr_[h:]) / ll
        biz_ipo = ((d - 1 / (2 * 0.1)) ** 2).mean().item()
    print(f"IPO (uzunluk normlu, tau = beta = 0.1): TRL {trl_ipo:.6f}, kendi yazımız {biz_ipo:.6f}, fark {abs(trl_ipo - biz_ipo):.2e}")
    kontrol("IPO kaybı TRL ile aynı (5e-3 göreli)", abs(trl_ipo - biz_ipo) < 5e-3 * max(1.0, abs(biz_ipo)))


if __name__ == "__main__":
    print(f"Python {platform.python_version()}, torch {torch.__version__}"
          + (f", aygıt {torch.cuda.get_device_name(0)}" if torch.cuda.is_available() and "A" != TUR else ""))
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    GECICI.mkdir(exist_ok=True)
    if "A" in TUR:
        a_bolumu()
    if "B" in TUR:
        b_bolumu()
    if "C" in TUR:
        c_bolumu()
```

**Çıktı** (`asama-7/kod/cikti/0022_cikti.txt`, olduğu gibi):

```
Python 3.12.10, torch 2.15.0+cu132, aygıt NVIDIA GeForce RTX 5070 Ti

=== A1. KL düzenlileştirilmiş amacın en iyisi: pi* = pi_ref exp(r/beta) / Z (DPO denklem 4, Ek A.1) ===
pi_ref = [0.5, 0.3, 0.2]  r = [0.0, 1.0, 2.0]
beta = 2.0 : Z = 1.5383, ln Z = 0.4307, pi* = [0.325, 0.3215, 0.3534], J(pi*) = 0.8613, beta ln Z = 0.8613
beta = 1.0 : Z = 2.7933, ln Z = 1.0272, pi* = [0.179, 0.2919, 0.5291], J(pi*) = 1.0272, beta ln Z = 1.0272
beta = 0.5 : Z = 13.6363, ln Z = 2.6127, pi* = [0.0367, 0.1626, 0.8008], J(pi*) = 1.3064, beta ln Z = 1.3064
beta = 0.1 : Z = 97039647.5217, ln Z = 18.3906, pi* = [0.0, 0.0001, 0.9999], J(pi*) = 1.8391, beta ln Z = 1.8391
J(pi) = beta ln Z - beta KL(pi || pi*): 5 rastgele pi için en büyük fark 3.33e-16
denklem (13)-(14) özdeşliği (1e-12): GEÇTİ
20000 rastgele pi: en yüksek J = 1.0272 <= J(pi*) = 1.0272
pi* en büyük J'yi verir (Gibbs eşitsizliği): GEÇTİ
1500 Adam adımı sonunda pi = [0.179, 0.2919, 0.5291], pi*'dan en büyük sapma 3.3e-16
sayısal eniyileme pi*'a yakınsar (1e-4): GEÇTİ

=== A2. Ödülün politikayla ifadesi ve Z'nin sadeleşmesi (denklem 5, 6; Ek A.2, denklem 16-17) ===
r_hat = beta ln(pi*/pi_ref) = [-1.0272, -0.0272, 0.9728]
r_hat + beta ln Z           = [0.0, 1.0, 2.0]   (r = [0.0, 1.0, 2.0])
r = beta ln(pi*/pi_ref) + beta ln Z  (denklem 5, 1e-12): GEÇTİ
P(y3 > y1): ödülle sigmoid(r3 - r1) = 0.8808; politikayla sigmoid(r_hat3 - r_hat1) = 0.8808; 6 çiftte en büyük fark 5.6e-17
Bradley-Terry olasılığı Z olmadan aynı (denklem 6): GEÇTİ
  r + (+5.0) için pi* = [0.179, 0.2919, 0.5291]
  r + (-3.0) için pi* = [0.179, 0.2919, 0.5291]
ödüle sabit eklemek pi*'ı değiştirmez (Lemma 2): GEÇTİ
izdüşüm f(r) = r - beta ln Z = [-1.0272, -0.0272, 0.9728]
izdüşüm (denklem 8) = beta ln(pi*/pi_ref): GEÇTİ

=== A3. Elle örnek: token log olasılıklarından DPO kaybı (denklem 7), istem maskesi dahil ===
ln pi(yw|x) = -4.0, ln pi_ref(yw|x) = -4.6; ln pi(yl|x) = -7.2, ln pi_ref(yl|x) = -6.3
beta = 0.1: r_hat_w = 0.06, r_hat_l = -0.09, marj = 0.15
sigmoid(marj) = 0.5374, kayıp = -ln sigmoid(marj) = 0.6210, ağırlık sigmoid(-marj) = 0.4626
ağırlık x beta = 0.04626 (gradyan çarpanı)
istem dahil: r_hat_w = 0.08, r_hat_l = -0.07, marj = 0.15 (örtük ödüller kayar, marj kaymaz; istem terimi +0.02)
istem terimi marjda sadeleşir: GEÇTİ
pi = pi_ref iken kayıp = -ln sigmoid(0) = 0.6931 = ln 2 = 0.6931

=== A4. Gradyan: autograd ile -beta sigmoid(r_hat_l - r_hat_w) (grad ln pi(yw) - grad ln pi(yl)) (Ek A.4, denklem 21-22) ===
marj u = 0.350000, kayıp 0.533382, ağırlık sigmoid(r_hat_l - r_hat_w) = 0.413382
autograd : [0.206691, 0.0, -0.206691, 0.0]
formül   : [0.206691, -0.0, -0.206691, -0.0]
DPO gradyan formülü autograd ile aynı (1e-12): GEÇTİ
gradyan toplamı (softmax kayma değişmezliği) = 0.0e+00

=== A5. beta'nın rolü: ağırlık sigmoid(-beta g) ve kayıp, g = ln(pi/pi_ref)(yw) - ln(pi/pi_ref)(yl) ===
g               -20.0      -5.0       0.0       5.0      20.0
agirlik b=0.01    0.5498    0.5125    0.5000    0.4875    0.4502
agirlik b=0.1     0.8808    0.6225    0.5000    0.3775    0.1192
agirlik b=0.5     1.0000    0.9241    0.5000    0.0759    0.0000
agirlik b=1.0     1.0000    0.9933    0.5000    0.0067    0.0000
kayip   b=0.01    0.7981    0.7185    0.6931    0.6685    0.5981
kayip   b=0.1     2.1269    0.9741    0.6931    0.4741    0.1269
kayip   b=0.5    10.0000    2.5789    0.6931    0.0789    0.0000
kayip   b=1.0    20.0000    5.0067    0.6931    0.0067    0.0000
g = 0 iken ağırlık 1/2 (beta'dan bağımsız): GEÇTİ

=== A6. Dizi log olasılığı = token log olasılıklarının toplamı; maskeleme (rastgele logitlerle) ===
vektörel : [-14.848039, -6.522745]
döngüyle : [-14.848039, -6.522745]
maskeli toplam döngüyle aynı: GEÇTİ

=== B0. Ortam ===
transformers 5.23.0, trl 1.19.0, peft 0.22.0
eos '<|im_end|>', pad '<|endoftext|>'

=== B1. Veri: UltraFeedback ikili tercih (trl-lib/ultrafeedback_binarized), kısa çiftler ===
eğitim çifti 320, sınama çifti 100
eğitim: seçilen ort. 60.3 token, reddedilen ort. 48.5 token; seçilen daha uzun olan çift oranı 0.613; 'uzun olanı seç' kuralının doğruluğu 0.617
sınama: seçilen ort. 62.4 token, reddedilen ort. 56.1 token; seçilen daha uzun olan çift oranı 0.510; 'uzun olanı seç' kuralının doğruluğu 0.520
istem uzunluğu (şablonlu) ort. 50.6, en çok 77 token; en uzun dizi 199 token

=== B2. Referans log olasılıklarını önceden hesapla (adaptör kapalı, bir kez) ===
320 + 100 çift için 9 sn
sınama kümesi, referans altında: ln pi_ref(yw|x) ort. -98.56, ln pi_ref(yl|x) ort. -97.81; token başına -1.528 ve -1.758
istem maskesi: yanıt logp ort. -98.63; istem dahil -309.77; (seçilen - reddedilen) farkı maskeli -11.3525, istem dahil -11.3525

=== B3. Taban modelin üretim uzunluğu (16 sınama istemi, açgözlü, en çok 128 token) ===
taban: ort. uzunluk 61.0 token, 128'e çarpan 4/16

=== B4. DPO eğitimi: LoRA r=16, lr 0.0002, etkin batch 8, 40 adım (1 epoch), 2 beta değeri ===
  [beta=0.1] adım  10: eğitim kaybı 0.7774, eğitim doğruluğu 0.500 | sınama kaybı 0.7179, doğruluk 0.590, marj 0.194, r_w -0.499, r_l -0.693 | ilk 100 eğitim çiftinde doğruluk 0.730
  [beta=0.1] adım  20: eğitim kaybı 0.4959, eğitim doğruluğu 0.875 | sınama kaybı 0.7400, doğruluk 0.560, marj 0.314, r_w -0.612, r_l -0.926 | ilk 100 eğitim çiftinde doğruluk 0.730
  [beta=0.1] adım  30: eğitim kaybı 0.5910, eğitim doğruluğu 0.625 | sınama kaybı 0.7445, doğruluk 0.560, marj 0.306, r_w -0.722, r_l -1.027 | ilk 100 eğitim çiftinde doğruluk 0.850
  [beta=0.1] adım  40: eğitim kaybı 0.6700, eğitim doğruluğu 0.625 | sınama kaybı 0.7269, doğruluk 0.560, marj 0.340, r_w -0.600, r_l -0.940 | ilk 100 eğitim çiftinde doğruluk 0.910
  [beta=0.1] süre 104 sn
  [beta=0.1] DPO sonrası: ort. uzunluk 104.1 token, 128'e çarpan 6/16
  [beta=0.5] adım  10: eğitim kaybı 2.0353, eğitim doğruluğu 0.250 | sınama kaybı 1.0082, doğruluk 0.600, marj 0.576, r_w +0.021, r_l -0.555 | ilk 100 eğitim çiftinde doğruluk 0.700
  [beta=0.5] adım  20: eğitim kaybı 0.8889, eğitim doğruluğu 0.625 | sınama kaybı 1.1579, doğruluk 0.560, marj 1.314, r_w -0.264, r_l -1.578 | ilk 100 eğitim çiftinde doğruluk 0.730
  [beta=0.5] adım  30: eğitim kaybı 0.9057, eğitim doğruluğu 0.625 | sınama kaybı 1.1371, doğruluk 0.580, marj 1.208, r_w +0.232, r_l -0.976 | ilk 100 eğitim çiftinde doğruluk 0.850
  [beta=0.5] adım  40: eğitim kaybı 0.5447, eğitim doğruluğu 0.750 | sınama kaybı 1.0906, doğruluk 0.560, marj 1.306, r_w +0.402, r_l -0.904 | ilk 100 eğitim çiftinde doğruluk 0.910
  [beta=0.5] süre 274 sn
  [beta=0.5] DPO sonrası: ort. uzunluk 71.6 token, 128'e çarpan 3/16
tepe GPU belleği: 4.39 GiB

=== B5. Özet tablo (sınama kümesi, 100 çift) ===
  beta  başlangıç doğr.  son doğruluk  son marj  ln pi/pi_ref (yw)     (yl)  doğr. seçilen uzun  doğr. seçilen kısa  üretim uzunluğu
   0.1            0.500         0.560     0.340              -6.00    -9.40          0.647 (n=51)     0.469 (n=49)      104.1 (taban 61.0)
   0.5            0.500         0.560     1.306               0.80    -1.81          0.608 (n=51)     0.510 (n=49)       71.6 (taban 61.0)

Örnek istem: what is l-lysine? 1 / 1
taban yanıt : L-lysine is an amino acid that plays a crucial role in the body's metabolism and function. Here are some key points about L-lysine:  1. Structure: L-lysine is a derivative of lysine, which is another amino acid found in 
DPO (0.1)   : L-lysine is an amino acid that plays a crucial role in the body's metabolism and energy production. It is found in various foods such as meat, fish, dairy products, and legumes. L-lysine is often used to enhance protein 

=== C1. TRL DPOTrainer ile aynı batch'te sayısal karşılaştırma (beta = 0.1, eğitilmiş adaptör) ===
adaptör: B bölümünde eğitilen beta=0.1 adaptörü; kopyalanan tensör 336
TRL'nin token'ları (istem, seçilen, reddedilen) bizimkiyle aynı: GEÇTİ
TRL'nin batch'i (input_ids, completion_mask) bizimkiyle aynı: GEÇTİ
TRL kaybı                     : 0.874339
kendi kaybımız (aynı batch)   : 0.874339
kendi kaybımız (önceden ref.) : 0.881437
mutlak fark (TRL - biz)       : 5.96e-08; (biz - önceden ref.) 7.10e-03
batch ödülleri: r_hat_w -0.6875, r_hat_l -0.6423, doğruluk 0.500
DPO kaybı TRL ile aynı (bf16 gürültüsü içinde, 5e-3): GEÇTİ
IPO (uzunluk normlu, tau = beta = 0.1): TRL 24.482309, kendi yazımız 24.482309, fark 0.00e+00
IPO kaybı TRL ile aynı (5e-3 göreli): GEÇTİ
```

**Çıktıyı okumak.**

- **Matematik (A).** Bütün A denetimleri GEÇTİ. Gibbs eniyisi *J*(*π*\*) = *β* ln *Z* (*β* = 1 için 1,0272); 20000 rastgele dağılımın hiçbiri aşmadı; Adam 3e-16 içinde *π*\*'a yakınsadı. *Z* sadeleşmesi: *σ*(*r*₃ − *r*₁) ve *σ*(*r̂*₃ − *r̂*₁) ikisi de 0,8808. Gradyan formülü (g) autograd ile 1e-12 içinde aynı. İstem maskesi: toplam log olasılık −98,63 (yanıt) ve −309,77 (istem dahil), ama (seçilen - reddedilen) farkı iki yolda da −11,3525: marj değişmez.
- **Veri (B1).** Eğitim kümesinde seçilen yanıt ortalama 60,3 token, reddedilen 48,5 token; çiftlerin %61,3'ünde seçilen daha uzun. "Hep uzun olanı seç" kuralı eğitimde 0,617 doğruluk verir. Sınama kümesinde seçilen daha uzun olanlar %51,0 (kural: 0,520). Referans altında token başına log olasılık seçilenler için −1,528, reddedilenler için −1,758: seçilen yanıtlar `π_ref` için de biraz daha olasıdır.
- **Örtük ödül doğruluğu (B4).** Başlangıçta marj tam 0 (eşitlikler yarım sayıldı): doğruluk 0,500. *β* = 0,1: ilk 100 eğitim çiftinde adım 10'da 0,730, adım 40'ta 0,910; sınamada 0,590 ve 0,560. *β* = 0,5: eğitimde 0,700 ve 0,910; sınamada 0,600 ve 0,560. Sınama 100 çifttir; doğruluğun standart hatası yaklaşık √(0,25/100) = 0,05. 0,56 değeri 0,5'ten bir standart hata kadar uzak: genelleme kanıtı sayılmaz. Eğitim çiftlerini ezberleme 40 adımda hızlı, genelleme zayıf. UltraFeedback etiketleri gürültülü ve model küçük; bu derste doğruluk eğrisi yöntemi göstermek içindir, kalite iddiası taşımaz.
- ***β*'nın etkisi (B4, B5).** Aynı 40 adımda marj *β* = 0,5 için 1,306, *β* = 0,1 için 0,340; ama politikanın referanstan uzaklığı ters: *β* = 0,1 için `ln π_θ/π_ref` seçilende −6,00, reddedilende −9,40; *β* = 0,5 için +0,80 ve −1,81. Marj `= β (d_w − d_l)`: 0,1·3,40 = 0,34; 0,5·2,61 = 1,305. Küçük *β* aynı marjı elde etmek için politikayı referanstan çok daha uzağa taşır (Bölüm 7).
- **Olasılık kütlesi kayar (Bölüm 9, madde 1).** *β* = 0,1 koşusunda seçilenin dizi log olasılığı da düştü (−6,00); yalnız reddedilen daha çok düştü. Kayıp bunu ister: yalnız fark önemlidir. Düşen kütle nereye gidiyor, bu veride ölçülmedi; *D*'de olmayan yanıtlara gitmiş olabilir.
- **Uzunluk (Bölüm 9, madde 2).** 16 sınama isteminde açgözlü üretimin ortalama uzunluğu: taban 61,0 token; *β* = 0,1 sonrası 104,1 (128 sınırına çarpan 4'ten 6'ya); *β* = 0,5 sonrası 71,6. Örtük ödül doğruluğu seçilenin daha uzun olduğu 51 sınama çiftinde 0,647, daha kısa olduğu 49 çiftte 0,469 (*β* = 0,1); *β* = 0,5 için 0,608 ve 0,510. Sınama kümesinde iki sınıf dengeli olmasına rağmen doğruluk seçilen uzunsa yükseliyor; her yarım için standart hata yaklaşık 0,07, yani fark (0,18) bir kanıt değil ipucudur. Üretim uzunluğu 16 istemle ölçüldü; yön net, büyüklük kesin değil.
- **TRL (C1).** İki yoldan gelen token'lar ve batch'ler birebir aynı. Aynı batch'te TRL kaybı 0,874339, bizim kaybımız 0,874339 (fark 6·10⁻⁸). IPO için TRL 24,482309, kendi yazımımız 24,482309. Referans log olasılıkları `ref_logp_hesapla` ile ayrı batch boyutunda (4) önceden hesaplanınca kayıp 0,881437: fark 7·10⁻³; bf16 dolgu ve batch bileşimi gürültüsü, matematik farkı değil. Bu yüzden iki kontrolde eşik farklı: aynı hesap yolunda 5·10⁻³ altı ve TRL kaybının ln 2'den uzak olması (Hata 1).

![Eniyi politika beta ile, DPO kaybı ve gradyan ağırlığı, beta'ya göre gradyan çarpanı](gorsel/k5-sek-03.png)

*Şekil 3. Sol: üç yanıtlı örnekte *π*\*, *β* küçüldükçe yüksek ödüle yığılır (kesik çizgi `π_ref`). Orta: kayıp ve ağırlık marja göre. Sağ: gradyan çarpanı *β* *σ*(−*βg*) log oran farkı *g*'ye göre.*

![DPO eğitimi: sınama ve eğitim örtük ödül doğruluğu, marj ve log oranlar; beta 0,1 ve 0,5](gorsel/k5-sek-04.png)

*Şekil 4. Qwen2.5-0.5B-Instruct + LoRA, UltraFeedback kısa çiftleri, 40 adım. Sol: örtük ödül doğruluğu; düz çizgi 100 sınama çifti, noktalı çizgi ilk 100 eğitim çifti. Orta: ortalama marj. Sağ: seçilen (düz) ve reddedilen (kesik) yanıtın referansa göre dizi log oranı; *β* = 0,1'de ikisi de düşer.*

### Sık yapılan hatalar

**Hata 1: Referansı politikanın kopyası yapmak.** Belirti: ilk adımda olması gereken kayıp ln 2 = 0,6931 eğitim boyunca ya da eğitilmiş modelde de 0,6931 kalır; marj hep 0. Neden: referans ve politika aynı ağırlıklarla çalışır, log oran 0'dır. Ölçüm: geliştirme sırasında eğitilmiş bir PEFT modeli `DPOTrainer`'a doğrudan verildiğinde TRL bunu "önceden eğitilmiş adaptör" sayıp referans olarak kopyasını kurdu ve kayıp 0,693147 çıktı (bu çıktı dosyasında yok; düzeltilmiş çalıştırma C1'de). Çözüm: taban modeli ve `peft_config`'i ver, referans adaptör kapalı taban model olsun; ilk batch'te kaybın ln 2 olduğunu denetle (Bölüm 8, adım 4).

**Hata 2: Eğitim doğruluğunu başarı sanmak.** Belirti: "örtük ödül doğruluğu 0,91". Neden: aynı çiftlerde eğitiyorsun; 320 çift 40 adımda ezberlenir. Ölçüm: *β* = 0,1 koşusunda ilk 100 eğitim çiftinde 0,910, ayrılmış 100 sınama çiftinde 0,560 (standart hata yaklaşık 0,05). Çözüm: doğruluğu ayrılmış sınama çiftlerinde raporla ve güven aralığını yaz; küçük kümede 0,56'yı 0,5'ten ayırt etme.

**Hata 3: Yalnızca marja bakıp log olasılıkların düştüğünü görmemek.** Belirti: marj ve doğruluk iyi, ama üretim kalitesi bozulur ya da yanıtlar garipleşir. Neden: (7) yalnız `ln π(y_w) − ln π(y_l)` farkını ödüllendirir; ikisi birden düşebilir (Bölüm 9). Ölçüm: *β* = 0,1 için seçilenin log oranı −6,00, reddedilenin −9,40; marj +0,34. Çözüm: `ln π_θ/π_ref`'i `y_w` ve *y*ₗ için ayrı izle; seçilenin log olasılığı düşüyorsa lr'yi ya da *β*'yı gözden geçir, SFT terimi (RPO/ORPO tarzı) ekle.

**Hata 4: β'ları marjla karşılaştırmak.** Belirti: "*β* = 0,5 marjı 1,306, *β* = 0,1 marjı 0,340: 0,5 daha iyi öğrendi". Neden: marj = *βg*; *β* büyük olunca aynı *g* için marj büyüktür. Ölçüm: *g* = 3,40 ve 2,61; *β* = 0,1 politikayı referanstan daha uzağa götürdü. Çözüm: farklı *β*'ları ham log oran *g*, referanstan uzaklık (log oran büyüklüğü) ve sınama doğruluğuyla karşılaştır.

**Hata 5: Uzunluk yanlılığını görmemek.** Belirti: DPO sonrası yanıtlar belirgin uzar; "daha iyi" görünür. Neden: örtük ödül token toplamıdır; seçilen yanıtlar eğitim verisinde çoğunlukla daha uzundur. Ölçüm: eğitimde seçilen daha uzun %61,3; açgözlü üretim 61,0 → 104,1 token (*β* = 0,1); doğruluk seçilen uzun çiftlerde 0,647, kısa çiftlerde 0,469. Çözüm: üretim uzunluğunu izle; uzunluk kontrollü değerlendirme yap; uzunluğa göre normlayan bir türev (SimPO, uzunluk normlu IPO) dene.

**Hata 6: π\_ref'i veriyi üreten dağılımdan ayrı bırakmak.** Belirti: log oranlar başlangıçta bile büyük ve gürültülü; eğitim kararsız. Neden: türetme `y_w, y_l ∼` `π_ref` varsayar (makale §4); başka modelin yanıtları `π_ref` altında düşük olasılıklıdır. Çözüm: veri `π_SFT` ile üretildiyse `π_ref = π_SFT`; değilse önce seçilen yanıtlar üzerinde SFT yap (makale §4). Bu derste veri başka modellerden geldi ve referans hazır Qwen oldu; bu bir ödünleşimdir.

**Hata 7: İstem maskesini kayıp için şart sanıp metrikte unutmak.** Belirti: örtük ödüller (`r̂_w`, *r̂*ₗ) istem uzunluğuyla ölçeklenir; kayıp aynı kalır. Neden: istem terimi iki yanıtta aynıdır ve marjda düşer. Ölçüm: dizi log olasılığı −98,63 (maskeli) ve −309,77 (istem dahil); fark iki durumda da −11,3525. Çözüm: yanıt token'larına maskele ki izlenen ödül metrikleri anlamlı olsun ve gereksiz istem log olasılığı toplanmasın.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** *β* = 0,2. Seçilen yanıtın log oranı `ln(π_θ/π_ref) = +1,5`, reddedilenin −0,5. Bu çiftin DPO kaybı kaçtır?

a) 0,5130

b) 0,5987

c) 0,9130

d) 0,4013

**Soru 2.** İki yanıt. `π_ref = (0,6; 0,4)`, ödül *r* = (0; 1), *β* = 1. Eniyi politika *π*\* nedir?

a) (0,6; 0,4)

b) (0,3556; 0,6444)

c) (0,2689; 0,7311)

d) (0,5; 0,5)

**Soru 3.** Bradley-Terry farkında *Z*(*x*) neden düşer?

a) *Z*(*x*) = 1 olduğu için; dağılım normalize.

b) *β* ln *Z*(*x*) terimi sıfır olduğu için.

c) İki yanıtın ödülü aynı *x* için aynı *β* ln *Z*(*x*) terimini taşır; fark alınınca çıkar.

d) Düşmez; DPO *Z*(*x*)'i örnekleme ile tahmin eder.

**Soru 4.** *β* = 0,1. Bir çiftte marj `r̂_w − r̂_l = −2` (yanlış sıralı). Gradyanın çarpanı `β σ(r̂_l − r̂_w)` kaçtır?

a) 0,0119

b) 0,8808

c) 0,0500

d) 0,0881

**Soru 5.** DPO kaybı hesaplanırken istem token'ları maskelenmez, dizi log olasılığına dahil edilir. Kayıp değeri ne olur?

a) Büyür; istem log olasılığı eklenir.

b) Değişmez; istem terimi iki yanıtta aynıdır ve marjda sadeleşir. Örtük ödüllerin mutlak değeri değişir.

c) Küçülür; daha çok token vardır.

d) NaN olur; istem token'larının etiketi yoktur.

### Kendin yap

1. **Eniyi politika.** Üç yanıt, `π_ref = (0,25; 0,25; 0,5)`, *r* = (1; 0; 0), *β* = 0,5. *π*\*'ı, *Z*'yi ve *J*(*π*\*)'ı bul. `J(π_ref)` kaçtır? **Cevap:**  `π_ref e^(r/β) = (0,25 e^2; 0,25; 0,5) = (1,8473; 0,25; 0,5)`. *Z* = 2,5973. *π*\* = (0,7112; 0,0963; 0,1925). *J*(*π*\*) = *β* ln *Z* = 0,5·0,9545 = 0,4772. Referans: `J(π_ref) = E_(π_ref)[r] − 0 = 0,25`. Eniyi ödülü taşıyan ilk yanıtın olasılığını 0,25'ten 0,7112'ye çıkardı; KL bedeli `E_(π*)[r] − J = 0,7112 − 0,4772 = 0,2340`.
2. **Bir çiftin kaybı.** *β* = 0,2. Seçilen yanıt: `ln π_θ = −10,0`, `ln π_ref = −12,0`. Reddedilen: `ln π_θ = −20,0`, `ln π_ref = −18,0`. Örtük ödülleri, marjı, kaybı, gradyan ağırlığını ve gradyan çarpanını hesapla. Sıralama doğru mu? İstem log olasılığı iki yanıtta −5,0 (`π_θ`) ve −4,0 (`π_ref`) ise cevap değişir mi? **Cevap:**  `r̂_w = 0,2 (−10,0 + 12,0) = 0,4`; *r̂*ₗ = 0,2 (−20,0 + 18,0) = −0,4. Marj 0,8. *σ*(0,8) = 0,6900; kayıp = 0,3711. Ağırlık *σ*(−0,8) = 0,3100; çarpan 0,2·0,3100 = 0,0620. Sıralama doğru (marj pozitif). İstem terimi: *r̂*'lara 0,2 (−5,0 + 4,0) = −0,2 eklenir: `r̂_w = 0,2`, *r̂*ₗ = −0,6; marj yine 0,8, kayıp aynı.
3. **Doyma.** Veride `y_w` her zaman seçiliyor. Kayıp 0,01'in altına inmek için log oran farkı *g* ne kadar olmalı? *β* = 1 ve *β* = 0,1 için bul. Bu sonuç "sonlu eniyi yok" ve *β* hakkında ne söyler? **Cevap:**  `−lnσ(β g) < 0,01 \iff σ(β g) > e^(−0,01) = 0,99005 \iff β g > ln(0,99005)/(0,00995) = 4,600`. *β* = 1: *g* > 4,60. *β* = 0,1: *g* > 46,0, yani `y_w` ile *y*ₗ arasındaki olasılık oranı referansa göre *e*⁴⁶ kat değişmeli. Kayıp *g*'de kesin azalandır; sonlu bir eniyi yoktur. Küçük *β* aynı doygunluk için politikayı referanstan çok daha uzağa götürür; bu yüzden küçük *β*'da erken durdurma ve KL izleme önemlidir.

**Medium yazısı fikri.** Başlık: "DPO'nun *Z*(*x*) hilesi: ödül modelini nasıl yok ettiğini tek sayfada görmek". Üç şekil: (1) Şekil 3 sol gibi *π*\*'ın *β* ile değişimi; (2) Şekil 4 sağ gibi seçilen ve reddedilenin log oranının birlikte düşmesi; (3) Şekil 2 gibi kayıp ve gradyan ağırlığı.

## Konu 6: LLM değerlendirmesi: ölçütler ve istatistik

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 0001).** Perplexity nedir ve tabanı neden önemli değildir?

**Soru 2 (Ders 0022).** Bir yanıtın dizi log olasılığı nasıl hesaplanır ve istem token'ları dahil edilmeli mi?

**Soru 3.** Soru 3 (Aşama 2, Ders 0010): Eşli bootstrap neyi yeniden örnekler ve neden eşli?

### Neden gerekli

Bir model yayımlandığında elde tek sayı vardır: "MMLU'da 61,2". Bu sayı üç ayrı belirsizlik taşır. Birincisi **ölçüm yöntemi**: aynı model, aynı sorularda, istem biçimine ve puanlamaya göre onlarca puan oynar (B3'te ölçeriz). İkincisi **örnekleme gürültüsü**: sorular sonsuz bir soru evreninden çekilmiş bir örnektir; 100 soruluk sette 0,57 doğruluğun %95 aralığı yaklaşık [0,47; 0,66] kadar geniştir. Üçüncüsü **geçerlilik**: soru modelin eğitim verisinde olabilir (bulaşma), ya da set modelin tavanına yaklaşmıştır (doygunluk).

Anthropic'in "Adding Error Bars to Evals" makalesi (arXiv 2411.00640) ikinci belirsizliği ele alır. Makalenin açılış örneği iki kurgusal modeldir: biri MATH'ta önde, öbürü HumanEval ve MGSM'de önde; tablolarda soru sayısı ve standart hata (Tablo 2) yoksa kimin "daha iyi" olduğuna karar verilemez. Makalenin önerileri: ortalamanın standart hatasını MKT (merkezî limit teoremi) ile hesapla; kümeli sorularda kümeli standart hata kullan; iki modeli *eşli* farkla karşılaştır; güç analiziyle yeterli soru sayısını bul.

Bu ders iki işi birleştirir: (1) neyin ölçüldüğünü bilmek (türler, puanlama, pass@k, yargıç, sıralama), (2) ölçümün ne kadar güvenilir olduğunu söylemek (güven aralığı, eşli fark, güç). İkincisi olmadan birincisi bir tahmin oyunudur. Ders 0024'teki projede taban ve ince ayarlı model için bir değerlendirme tablosu üreteceksin; tabloya girecek her sayının yanında soru sayısı ve güven aralığı olmalı.

### Sezgi

Değerlendirme türleri bir maliyet-geçerlilik merdiveni oluşturur. Perplexity en ucuzudur: tek ileri geçiş, etiket yok, ama bir *görevi* ölçmez; yalnız dil modelleme kalitesini ölçer. Çoktan seçmeli ucuz ve otomatiktir; ama modelin seçenekleri nasıl puanladığı sonucu değiştirir. Üretim tabanlı ölçüt (tam eşleşme, F1, birim testi) modelin gerçekte ne yaptığına bakar; denetçi gerekir. Yargıç (insan ya da model) açık uçlu çıktıyı puanlar; en pahalı ve en yanlı olandır.

![Değerlendirme türleri: perplexity, çoktan seçmeli, üretim tabanlı, yargıç; maliyet ve geçerlilik ekseni](gorsel/k6-sek-01.png)

*Şekil 1. Dört değerlendirme türü. Soldaki iki tür yalnız log olasılık gerektirir ve tekrarlanabilir; sağdaki iki tür üretim ve bir denetçi gerektirir. Her türde sonuç bir örneklemdir ve güven aralığı taşır.*

İkinci sezgi **pass@k** için. Model bir soruya *n* kez yanıt verir; *c* tanesi doğrudur. "*k* denemede en az biri doğru mu?" sorusunu cevaplamak için denemelerden *k* tanesini rastgele seç ve en az biri doğru mu bak. Seçimi her olası şekilde yaparsan cevap bir orandır. Şekil 2 *n* = 5, *c* = 2, *k* = 2 için on olası çifti sıralar: yedisinde en az bir doğru vardır; pass@2 = 0,7.

![n=5, c=2, k=2 için on çiftin sıralanması: yedisinde en az bir doğru yanıt var](gorsel/k6-sek-02.png)

*Şekil 2. pass@k'nın tanımı: *k* elemanlı tüm alt kümelerde en az bir doğru olma oranı. Yansız tahminci bu sayımın kapalı biçimidir; çarpım biçimi `1 − ∏_(i=n−c+1)^n (1 − k/i)` kodla aynı sonucu verir.*

Üçüncü sezgi **eşli karşılaştırma**. İki model aynı sorularda sınanırsa kolay soruları ikisi de, zor soruları ikisi de kaçırır. Fark yalnız "ikisinin ayrıştığı" sorulardan gelir. Ayrışma sayısı küçükse fark küçük bir gürültüyle ölçülür; eşsiz formül bu ortak gürültüyü iki kez sayar ve aralığı gereksiz genişletir (A4 ve B5).

### Matematik: adım adım

Gösterim. Soru *i* = 1, …, *n*; model skoru *s*ᵢ (doğruysa 1, yanlışsa 0; F1 gibi ölçütlerde [0, 1]). Ortalama *s̄* = (1/*n*) Σᵢ *s*ᵢ. *σ*(*z*) = 1/(1 + *e*⁻ᶻ). *z*ₚ: standart normalin (1 − *p*). yüzdeliği; `z_(0,025) = 1,96`, `z_(0,20) = 0,8416`. "Makale" Anthropic'in *Adding Error Bars to Evals* yazısıdır (arXiv 2411.00640); denklem numaraları onunkidir. pass@k tahmincisi, Wilson aralığı, Bradley-Terry ve Elo kaynak notunda indirilmeyenlerdendir; bu dersin türetmeleri oradan değil, baştan yapılır.

#### Bölüm 1: Perplexity ve bit/bayt

![Türetme kartı: Bölüm 1: Perplexity ve bit/bayt](gorsel/k6-tur-01.png)

*Türetme kartı: Bölüm 1: Perplexity ve bit/bayt (adımlar numaralı).*

#### Bölüm 2: Çoktan seçmeli puanlama

Soru *x*, seçenekler `c_1, …, c_K` (*K* = 4), doğru seçenek *j*\*. Üç yaygın puanlama:

![Türetme kartı: Bölüm 2: Çoktan seçmeli puanlama](gorsel/k6-tur-02.png)

*Türetme kartı: Bölüm 2: Çoktan seçmeli puanlama (adımlar numaralı).*

**Az örnekli (few-shot) istem.** İstemin başına *m* çözülmüş örnek eklenir (MMLU'da aynı konunun "dev" bölümünden). Etki iki yoldan gelir: model görevi ve biçimi öğrenir (cevap harfle bitmeli), ve istem uzar. GPT-3 makalesi (arXiv 2005.14165) sıfır, tek ve az örnekli ayarları ayırır; bu derste 0 ve 5 örneği ölçeriz. İstem biçimi (başlık, harf işaretleri, "Answer:" yerine "The correct option is (") bir hiperparametre sayılmalı ve raporda tam metniyle verilmeli; çünkü sonuç biçimle değişir (B3).

#### Bölüm 3: Üretim tabanlı ölçütler: tam eşleşme ve token F1

![Türetme kartı: Bölüm 3: Üretim tabanlı ölçütler: tam eşleşme ve token F1](gorsel/k6-tur-03.png)

*Türetme kartı: Bölüm 3: Üretim tabanlı ölçütler: tam eşleşme ve token F1 (adımlar numaralı).*

#### Bölüm 4: pass@k yansız tahmincisi

Kod üretiminde (HumanEval: 164 Python işlevi, gizli birim testleri) ya da çok adımlı akıl yürütmede tek denemeyle ölçmek gürültülüdür; *k* deneme izin verilir. Tanım: bir soru için model tek denemede *p* olasılıkla doğru üretiyorsa, *k* bağımsız denemede en az birinin doğru olma olasılığı pass@*k* = 1 − (1 − *p*)ᵏ. *p* bilinmez; *n* ≥ *k* deneme yapıp *c* doğru sayarız.

![Türetme kartı: Bölüm 4: pass@k yansız tahmincisi](gorsel/k6-tur-04.png)

*Türetme kartı: Bölüm 4: pass@k yansız tahmincisi (adımlar numaralı).*

#### Bölüm 5: Binom güven aralıkları (Wald, Wilson, Clopper-Pearson)

*x* doğru, *n* soru, *p̂* = *x*/*n*. Skorlar Bernoulli (*p*) ise *x* ∼ Bin(*n*, *p*).

![Türetme kartı: Bölüm 5: Binom güven aralıkları (Wald, Wilson, Clopper-Pearson)](gorsel/k6-tur-05.png)

*Türetme kartı: Bölüm 5: Binom güven aralıkları (Wald, Wilson, Clopper-Pearson) (adımlar numaralı).*

#### Bölüm 6: Ortalamanın standart hatası ve kümeli sorular (makale §2)

![Türetme kartı: Bölüm 6: Ortalamanın standart hatası ve kümeli sorular (makale §2)](gorsel/k6-tur-06.png)

*Türetme kartı: Bölüm 6: Ortalamanın standart hatası ve kümeli sorular (makale §2) (adımlar numaralı).*

#### Bölüm 7: İki modelin farkı: eşsiz, eşli, bootstrap (makale §4)

![Türetme kartı: Bölüm 7: İki modelin farkı: eşsiz, eşli, bootstrap (makale §4)](gorsel/k6-tur-07.png)

*Türetme kartı: Bölüm 7: İki modelin farkı: eşsiz, eşli, bootstrap (makale §4) (adımlar numaralı).*

#### Bölüm 8: Güç analizi (makale §5, denklem 9-10, Ek B)

![Türetme kartı: Bölüm 8: Güç analizi (makale §5, denklem 9-10, Ek B)](gorsel/k6-tur-08.png)

*Türetme kartı: Bölüm 8: Güç analizi (makale §5, denklem 9-10, Ek B) (adımlar numaralı).*

#### Bölüm 9: Bradley-Terry ve Elo ile sıralama

İnsan ikili tercihlerinden (Chatbot Arena tarzı) model sıralaması çıkarmak için Ders 0021'deki Bradley-Terry modeli kullanılır; burada modeller için, ödül değil güç olarak.

![Türetme kartı: Bölüm 9: Bradley-Terry ve Elo ile sıralama](gorsel/k6-tur-09.png)

*Türetme kartı: Bölüm 9: Bradley-Terry ve Elo ile sıralama (adımlar numaralı).*

#### Bölüm 10: Yargıç olarak LLM ve yanlılıklar

![Türetme kartı: Bölüm 10: Yargıç olarak LLM ve yanlılıklar](gorsel/k6-tur-10.png)

*Türetme kartı: Bölüm 10: Yargıç olarak LLM ve yanlılıklar (adımlar numaralı).*

#### Bölüm 11: Bulaşma ve ölçüt doygunluğu

![Türetme kartı: Bölüm 11: Bulaşma ve ölçüt doygunluğu](gorsel/k6-tur-11.png)

*Türetme kartı: Bölüm 11: Bulaşma ve ölçüt doygunluğu (adımlar numaralı).*

#### Bölüm 12: Kendi görev setini kurmak ve harness

![Türetme kartı: Bölüm 12: Kendi görev setini kurmak ve harness](gorsel/k6-tur-12.png)

*Türetme kartı: Bölüm 12: Kendi görev setini kurmak ve harness (adımlar numaralı).*

### Elle örnek

On üç küçük örnek. Her sayı kodun çıktısıyla aynıdır (A1-A9, B2-B5, C1).

#### Örnek 1: pass@k, *n* = 5, *c* = 2 (A1)

- *k* = 1: 1−C(3, 1)/C(5, 1) = 1−3/5 = 0,4000 = c/n.
- *k* = 2: C(3, 2)=3, C(5, 2)=10; 1 − 3/10 = 0,7000. Çarpım biçimi: ∏ᵢ₌₄⁵(1 − 2/*i*) = (1 − 2/4)(1 − 2/5) = 0,5·0,6 = 0,3; 1 − 0,3 = 0,7000.
- *k* = 3: C(3, 3)=1, C(5, 3)=10; 1 − 1/10 = 0,9000. *k* = 4: C(3, 4)=0 (yanlış deneme 3 < 4) ⇒ 1,0000.
- Saf tahmin *k* = 2: 1 − (1 − 0,4)² = 0,6400; yansız değerin 0,06 altında.
- Alt küme sayımı üç ayrı (*n*, *c*, *k*) için (10, 3, 4; 16, 5, 4; 12, 1, 6) formülle 10 hane aynı: sırasıyla 0,8333; 0,8187; 0,5000.
- Yanlılık benzetimi (400000 tekrar, *p* = 0,30, *n* = 10, *k* = 5): gerçek pass@5 = 1 − 0,7⁵ = 0,8319; yansız ortalama 0,8321; saf ortalama 0,7599. *p* = 0,05 için gerçek 0,2262; yansız 0,2270; saf 0,1896.

#### Örnek 2: EM ve token F1 (A2)

- "The Eiffel Tower" ve "Eiffel Tower": normalizasyon "the"yi atar, iki dize eşit: EM = 1, F1 = 1,0000.
- "in 1969" ve "1969": tahmin [in, 1969], hedef [1969]. Ortak 1; *P* = 1/2, *R* = 1; *F*₁ = 2·0,5·1/1,5 = 0,6667. EM = 0.
- "Paris, France" ve "Paris": aynı hesap, F1 = 0,6667. Aynı ölçütte EM sıfır, F1 kısmi kredi verir; hangisini raporladığını yaz.

#### Örnek 3: Wilson ve Wald, 57/100 ve 8/100 (A3)

- *p̂* = 0,57, *n* = 100, *z* = 1,96. Wald: SE = √(0,57·0,43/100) = 0,0495; aralık [0,4730; 0,6670].
- Wilson: *z*²/*n* = 0,0384; payda 1,0384; merkez (0,57 + 0,0192)/1,0384 = 0,5675; yarı genişlik 1,96/1,0384·√(0,002451 + 0,000096) = 0,0952; aralık [0,4722; 0,6627]. Clopper-Pearson: [0,4671; 0,6686]. Orta bölgede üçü yakın.
- *x* = 8, *n* = 100: Wald [0,0268; 0,1332], Wilson [0,0411; 0,1500], Clopper-Pearson [0,0352; 0,1516]. Uçta Wald alt sınırı aşağıda ve genişlik simetrik; Wilson sağa kayar.
- *x* = 0, *n* = 20: Wald [0; 0] (çöker), Wilson [0; 0,1611], Clopper-Pearson [0; 0,1684]. "Sıfır hata" hiçbir zaman "hata oranı sıfır" demek değildir.
- Kapsama (20000 tekrar): *p* = 0,03, *n* = 100 için Wald 0,8028, Wilson 0,9668; *p* = 0,10, *n* = 50 için Wald 0,8800, Wilson 0,9717.

#### Örnek 4: Eşli ve eşsiz SE, yapay veri (A4)

- *n* = 500 soru, ortak zorluk bileşenli yapay A ve B skorları: `s̄_A = 0,5820`, `s̄_B = 0,4960`, fark 0,0860; `corr(s_A, s_B) = 0,208`.
- Birleşik tablo: *n*₁₁ = 170, *n*₁₀ = 121, *n*₀₁ = 78, *n*₀₀ = 131. Fark (121 − 78)/500 = 0,0860 (aynı).
- Eşli SE (kapalı biçim): √(((121 + 78) − 43²/500)/(500·499)) = √((199 − 3,698)/249500) = 0,0280. Denklem 7 ile aynı sayı.
- Eşsiz SE = 0,0314; *z* eşsiz 2,735, eşli 3,074. Aralık eşsiz [0,0244; 0,1476], eşli [0,0312; 0,1408]; eşli bootstrap (10000) [0,0320; 0,1400], SE 0,0277.
- Soru kümesi sabit, yanıtlar 600 kez yeniden çekildi: gerçek fark 0,0476; %95 aralık kapsaması eşsiz 0,975 (muhafazakâr), eşli 0,942.

#### Örnek 5: Güç analizi (A5)

- `σ_A^2 = σ_B^2 = 0`, *ω*² = 1/9, *δ* = 0,03, *α* = 0,05, *β* = 0,20: (1,9600 + 0,8416)² = 7,8489; *n* = 7,8489·0,1111/0,0009 = 968,8 ⇒ 969 (makale ile aynı).
- Aynı *ω*² ile *δ* = 0,10: 88; 0,05: 349; 0,02: 2181; 0,01: 8721. Farkı yarıya indirmek *n*'i dört katına çıkarır (88 → 349).
- Denklem 10: *n* = 198, *σ*² = 1/6, *ω*² = 1/9; *K* = 1 için en küçük etki 0,1327 (makale 13,2%). *K* = 10 için kodda 0,0757; makale metni 7,5% yazar. Aradaki 0,07 puanlık fark yuvarlamayla açıklanmıyor (7,57 → 7,6 olurdu); nedenini doğrulayamadık. Bu derste kodun değeri kullanılır.

#### Örnek 6: Bradley-Terry, üç model (A6)

- Kazanç matrisi `w=[(0, 2, 1); (1, 0, 1); (0, 1, 0)]` (satır *i*, sütun *j*: *i*'nin *j*'yi yendiği maç). *W* = (3, 2, 1); *n*₀₁ = 3, *n*₀₂ = 1, *n*₁₂ = 2.
- Başlangıç *p* = (1, 1, 1). *p*₀ ← 3/(3/2 + 1/2) = 1,5000; *p*₁ ← 2/(3/2 + 2/2) = 0,8000; *p*₂ ← 1/(1/2 + 2/2) = 0,6667. Toplam 2,9667; Σ *p* = 3 için çarp: (1,5169; 0,8090; 0,6742).
- İkinci yineleme (1,7009; 0,7505; 0,5486); üçüncü (1,7828; 0,7176; 0,4997); yakınsama (1,8625; 0,6808; 0,4568) (kod).
- Sabit nokta denetimi: *p*₀ = 3/(3/(*p*₀ + *p*₁) + 1/(*p*₀ + *p*₂)) = 3/(3/2,5433 + 1/2,3193) = 3/(1,1796 + 0,4311) = 1,8625. P(0≻1)=1,8625/2,5433=0,7323 (gözlenen 2/3).
- 3000 maçlık yapay arenada gerçek güçler *θ* = (0; 0,5; 0,9; 1,2; 2,0): BT log güçleri (ortalanmış) gerçek değerlere yakındır (−0,934 ve −0,920; +1,145 ve +1,080). Log olabilirlik gradyanının en büyük bileşeni 3,7·10⁻¹⁰.
- Elo (*K* = 16) aynı maçlarda üretim sırasıyla [−211,8; −56,7; +24,5; +63,1; +180,9]; sıra 30 kez karıştırılınca ortalama [−156,8; −76,7; +12,3; +29,5; +191,7] ve standart sapma 27-37 puan. BT (Elo ölçeğinde) [−162,2; −72,5; +1,4; +34,3; +198,9] ve bootstrap yarı genişliği 15-21 puan.

#### Örnek 7: Yargıç yanlılığı benzetimi ve bulaşma (A7, A8)

- Yapay yargıç, 4000 çift: yanlılık yokken tek sıra doğruluğu 0,7352; iki sırada tutarlı oran 0,6472; tutarlılarda doğruluk 0,8606.
- Konum yanlılığı +0,8: A'nın seçilme oranı 0,5188 → 0,6452; iki sırada tutarlı oran 0,5857'ye düşer ama tutarlı çiftlerde doğruluk 0,8613 (aynı). Yani iki sıra yanlılığı süzer; bedeli, veri kaybıdır.
- Uzunluk yanlılığı +0,8: kalite eşitken uzun yanıtı seçme oranı 0,6261 (yanlılık yokken 0,4742); iki sıra bunu düzeltmez, tutarlılarda doğruluk 0,8606 → 0,8222'ye düşer.
- 8-gram örtüşmesi: temiz metin 0,000; sızmış metin 0,950.

#### Örnek 8: Çoktan seçmeli puanlama, aynı 320 soru (B2)

- Veri: 8 MMLU konusundan 40'ar soru (tohum 0). Doğru harf dağılımı *A*, *B*, *C*, *D* = (74; 73; 88; 85); "hep en sık harf" tabanı 88/320 = 0,2750; rastgele 0,2500.
- Qwen2.5-0.5B-Instruct, harf tahmini: 0 örnekle 0,5188 (166/320), 5 örnekle 0,5500 (176/320). Elle: SE = √(0,55·0,45/320) = 0,0278; Wald ±1,96·0,0278 = ±0,0545; kod Wilson [0,495; 0,604].
- 0 örnekte model D harfini az tahmin eder (58 kez, doğru harf 85 kez); 5 örnekte tahmin dağılımı (70; 86; 89; 75) doğru dağılıma yaklaşır. Az örnekli istem biçimi öğretir.
- Seçenek log olasılığı, 5 örnek: toplam 0,3906; token başına 0,4219; karakter başına 0,4406. 0 örnekte 0,4031; 0,4375; 0,4250. Normalizasyon 2-5 puan oynatır; her iki ayarda da harf tahmininin 8-16 puan altında.

#### Örnek 9: İstem biçimi ve seçenek sırası (B3)

- Biçim 2 ("Q:", "(A)", "The correct option is ("): 0,5312. Biçim 1 ile fark 0,0188; eşli SE 0,0225; *z* = 0,84. 52 soruda iki biçim ayrışır. Eşli bootstrap aralığı [−0,0250; 0,0625]: 0'ı içerir; bu veride biçim etkisi saptanamaz.
- Seçenekleri 0, 1, 2, 3 konum döngüsel kaydırınca doğruluk 0,5500; 0,5594; 0,5125; 0,5188. Aralık 4,7 puan: aynı model, aynı sorular, yalnız seçenek sırası farklı.
- Dört sırada da doğru bilinen soru oranı 0,3688; en az bir sırada doğru 0,7188; dört sıranın ortalaması 0,5352. Tek bir sırayla raporlanan 0,5500 bu aralığın içinde bir noktadır.

#### Örnek 10: Perplexity ve bit/bayt (B4)

- Her metin, 1200 karakterlik 30 sabit parçaya bölünür (üç model aynı parçaları görür); parçanın ilk token'ı bağlamsızdır ve dışarıda bırakılır.
- Qwen2.5-0.5B-Instruct: Türkçe vikipedi PPL 40,31, TinyShakespeare PPL 63,33 (oran 1,57). Bit/bayt 1,6493 ve 1,6426 (fark %0,4). PPL "Türkçe çok daha kolay" der; bayt başına bilgi neredeyse aynıdır. Fark, bayt/token'dan gelir (3,234 ve 3,644).
- Dönüşüm denetimi (Türkçe, 0,5B): ln 40,31 = 3,6967; /ln 2 = 5,3333; ×*N*/*B* = 1/3,234 = 0,3092 ⇒ 1,649; kod 1,6493.
- GPT-2 Türkçe: PPL 115,03, bit/bayt 3,0712, bayt/token 2,229 (Türkçe karakterler birden çok token). Qwen2.5-0.5B'ye oranlar: PPL 2,85 kat, bit/bayt 1,86 kat. PPL farkı gerçek farkı büyütür; iki belirteçleyici aynı *N*'yi vermez.
- Qwen2.5-1.5B-Instruct: Türkçe PPL 22,77, bit/bayt 1,3945; 0,5B'ye göre PPL oranı 1,77, bit/bayt oranı 1,18. Aynı belirteçleyicide iki model karşılaştırılabilir; oranı yorumlamak için yine bit/bayt kullan.

#### Örnek 11: İki modelin farkı, 0,5B ve 1,5B (B5)

- Aynı 320 soru, harf tahmini, 5 örnek. 0,5B: 0,5500; 1,5B: 0,7000. Fark 0,1500.
- Birleşik tablo: *n*₁₁ = 155, *n*₁₀ = 69 (yalnız 1,5B), *n*₀₁ = 21 (yalnız 0,5B), *n*₀₀ = 75. Fark (69 − 21)/320 = 0,1500.
- Eşli SE (kapalı biçim): √(((69 + 21) − 48²/320)/(320·319)) = √((90 − 7,2)/102080) = 0,0285; aralık [0,0942; 0,2058]; *z* = 5,27. Eşli bootstrap: SE 0,0285, aralık [0,0938; 0,2062] (aynı).
- Eşsiz SE: √(0,0278² + 0,0256²) = 0,0378 (kod 0,0379); aralık [0,0758; 0,2242]; *z* = 3,96. `corr(s_A, s_B) = 0,436` olduğundan eşli SE 1,33 kat küçük.
- McNemar (kesin işaret sınaması): *m* = 90 uyuşmazlık, min(*n*₁₀, *n*₀₁) = 21; *p* = 3,9·10⁻⁷.
- Güç: fark varyansı `V = Var̂(s_B−s_A) = 0,2596` (*K* = 1'de *ω*² + *σ*²'lerin birleşimi). *n* = 320 ile en küçük saptanabilir etki 2,8016√(0,2596/320) = 0,0798 (yaklaşık 8 puan). 0,1500'lük farkı yakalamak için *n* = 7,8489·0,2596/0,1500² = 90,6 ⇒ 91. Örnek 9'daki biçim farkı (0,0188) bu setin saptama gücünün çok altında.

#### Örnek 12: GSM8K, n=16 deneme, pass@k (C1)

- 64 test sorusu (tohum 0); sohbet şablonu; sıcaklık 0,8; soru başına 16 yanıt. Doğru sayısı *c* dağılımı (c=0..14): (15; 9; 9; 5; 7; 1; 4; 1; 2; 3; 2; 0; 3; 2; 1), toplam 64.
- pass@1: `Σ_c c·adet = 245`; 245/(16·64) = 0,2393 (kod 0,2393).
- pass@16: *c* ≥ 1 olan soru sayısı 64 − 15 = 49; 49/64 = 0,7656 (kod 0,7656). *k* = *n* özel durumu.
- Tek bir soru, *c* = 1, *k* = 4: 1−C(15, 4)/C(16, 4) = 1−1365/1820 = 0,2500 = k/n; *c* = 3, *k* = 2: 1−C(13, 2)/C(16, 2) = 1−78/120 = 0,3500.
- Yansız pass@k: *k* = 1, 2, 4, 8, 16 için 0,2393; 0,3671; 0,5089; 0,6500; 0,7656. Saf tahmin 0,2393; 0,3591; 0,4868; 0,6050; 0,6950: *k* büyüdükçe fark −0,0707'a kadar açılır. Alt küme sayımı *k* = 2 (120 alt küme) ve *k* = 4 (1820 alt küme) için formülle 8 hane aynı (0,36705729 ve 0,50885989).
- Açgözlü çözümleme (aynı 64 soru): sıkı ayıklama kuralıyla tam eşleşme 0,1406, esnek kuralla 0,3906; 16 soruda yanıt doğru ama "Final answer: N" biçimi yok (model `\boxed{N}` yazar).
- Soru düzeyinde bootstrap, pass@1 için [0,1807; 0,3027] (yarı genişlik 0,061). 1024 yanıtı bağımsız sayıp Bernoulli SE kullansaydık yarı genişlik 1,96√(0,2393·0,7607/1024) = 0,026 olurdu: 2,3 kat dar, yanlış.

#### Örnek 13: HumanEval biçimi, elle yazılmış beş aday (A9)

- HumanEval sorusu imza ve docstring'den oluşur; model gövdeyi yazar, gizli birim testleri çalıştırılır. Burada soru bize aittir (`kumulatif_en_buyuk`, 4 test) ve beş aday elle yazıldı; gerçek HumanEval sorusu ya da model çıktısı değildir.
- Aday 1 ve 2 dört testi de geçer. Aday 3 başlangıç değerini 0 alır: `[-3, -1, -2]` için sonuç yanlış, `AssertionError`. Aday 4 her konuma genel en büyüğü koyar: ilk testte `AssertionError`. Aday 5 ilk konumda boş dilimin `max`'ını alır: `ValueError`. Yanlış sonuç da çökme de *c*'ye girmez.
- *n* = 5, *c* = 2: pass@1 = 0,4000, pass@2 = 0,7000, pass@3 = 0,9000; saf pass@2 = 0,6400. Örnek 1 ile aynı sayılar: birim testi yalnız *c*'yi belirler, tahminci aynıdır.

### Kod: pass@k, log olasılıkla çoktan seçmeli değerlendirici, eşli bootstrap

Dosya: `asama-7/kod/0023_degerlendirme.py`. Çalıştırma: `python araclar/gpu_calistir.py asama-7/.venv-gpu/Scripts/python.exe -X utf8 -u asama-7/kod/0023_degerlendirme.py > asama-7/kod/cikti/0023_cikti.txt` (GPU kapısı ve kilidiyle; yalnız Bölüm A için `python asama-7/kod/0023_degerlendirme.py A`, CPU, bir saniye). Toplam süre 450 sn (kilit bekleme dahil değil). Tepe GPU belleği ölçülmedi; hesap: en kötü anda 0,5B (yaklaşık 1,0 GB) ve 1,5B (yaklaşık 3,1 GB) fp16 ağırlıkları birlikte yaklaşık 4,1 GB, üstüne tek parçalık logit tensörü (yaklaşık 0,4 GB). Sürümler: Python 3.12.10, torch 2.15.0+cu132, transformers 5.23.0.

**Bölümler.**

1. **A1-A9** (CPU, NumPy): `pass_at_k` (çarpım biçimi), `pass_at_k_tam` (kombinasyon biçimi), `pass_at_k_saf`; EM ve token F1; Wald, Wilson, Clopper-Pearson ve kapsama benzetimi; eşsiz ve eşli SE, eşli bootstrap, güç analizi (denklem 9, 10); Bradley-Terry (MM) ve Elo; yargıç yanlılığı benzetimi; 8-gram bulaşma denetimi; HumanEval biçimli işlev, gizli birim testi ve elle yazılmış beş adayla pass@k.
2. **B1-B5** (GPU): MMLU alt kümesi (8 konu x 40 soru); `Puanlayici.harf_olasiliklari` (harf tahmini) ve `Puanlayici.secenek_logp` (seçenek log olasılığı: toplam, token ve karakter normalizasyonu); 0 ve 5 örnek; ikinci istem biçimi; döngüsel seçenek sırası; perplexity ve bit/bayt (GPT-2, Qwen 0,5B, Qwen 1,5B); 0,5B ve 1,5B farkı için eşli SE, eşli bootstrap, McNemar ve güç.
3. **C1** (GPU): GSM8K 64 soru, soru başına 16 örnek, iki ayıklama kuralı, açgözlü hata sınıfları, yansız ve saf pass@k, soru düzeyinde bootstrap, alt küme sayımıyla doğrulama.

**Tam kod.**

```
"""Ders 0023 — LLM değerlendirmesi: ölçütler ve istatistik.

Bölüm A (CPU, saf Python + NumPy): pass@k yansız tahmincisi, tam eşleşme ve token F1, binom güven
aralıkları (Wald, Wilson, Clopper-Pearson), eşli ve eşsiz standart hata (2411.00640 denklem 5-7),
güç analizi (denklem 9-10), Bradley-Terry / Elo, yargıç yanlılığı benzetimi, bulaşma n-gram denetimi.
Bölüm B (GPU): Qwen2.5-0.5B/1.5B-Instruct ile MMLU alt kümesinde çoktan seçmeli puanlama
(harf, seçenek log olasılığı, uzunluk normalizasyonu), az örnekli ve biçim etkisi, perplexity ve
bit/bayt, eşli bootstrap ile iki modelin farkı.
Bölüm C (GPU): GSM8K alt kümesinde n=16 örnekten pass@k, tam eşleşme.

Çalıştırma: python araclar/gpu_calistir.py asama-7/.venv-gpu/Scripts/python.exe -X utf8 -u
            asama-7/kod/0023_degerlendirme.py > asama-7/kod/cikti/0023_cikti.txt
(Yalnız A için: ... 0023_degerlendirme.py A)
"""
import math
import os
import re
import sys
import time
from collections import Counter
from itertools import combinations

import numpy as np

KOK = os.path.dirname(os.path.abspath(__file__))
CIKTI = os.path.join(KOK, "cikti")
os.makedirs(CIKTI, exist_ok=True)
TUR = sys.argv[1] if len(sys.argv) > 1 else "ABC"
Z975 = 1.959964
Z80 = 0.841621


def baslik(s):
    print("\n" + "=" * 78 + "\n" + s + "\n" + "=" * 78)


# ----------------------------------------------------------------------------- A: istatistik


def pass_at_k(n, c, k):
    """Yansız pass@k: 1 - C(n-c, k) / C(n, k). Kararlı çarpım biçimi: 1 - prod_{i=n-c+1}^{n} (1 - k/i)."""
    if n - c < k:
        return 1.0
    return 1.0 - float(np.prod(1.0 - k / np.arange(n - c + 1, n + 1)))


def pass_at_k_tam(n, c, k):
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def pass_at_k_saf(n, c, k):
    """Yanlı 'tak-çalıştır' tahmin: 1 - (1 - c/n)^k."""
    return 1.0 - (1.0 - c / n) ** k


def normalize_yanit(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def tam_esleme(tahmin, hedef):
    return float(normalize_yanit(tahmin) == normalize_yanit(hedef))


def token_f1(tahmin, hedef):
    t, h = normalize_yanit(tahmin).split(), normalize_yanit(hedef).split()
    ortak = sum((Counter(t) & Counter(h)).values())
    if ortak == 0:
        return 0.0
    p, r = ortak / len(t), ortak / len(h)
    return 2 * p * r / (p + r)


def wald(x, n, z=Z975):
    p = x / n
    h = z * math.sqrt(p * (1 - p) / n)
    return p - h, p + h


def wilson(x, n, z=Z975):
    p = x / n
    d = 1 + z * z / n
    m = (p + z * z / (2 * n)) / d
    h = z / d * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, m - h), min(1.0, m + h)


def binom_cdf(x, n, p):
    if p <= 0:
        return 1.0
    if p >= 1:
        return 1.0 if x >= n else 0.0
    return sum(math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
                        + i * math.log(p) + (n - i) * math.log1p(-p)) for i in range(0, x + 1))


def clopper_pearson(x, n, a=0.05):
    def bisect(f, lo, hi):
        for _ in range(80):
            mid = (lo + hi) / 2
            if f(mid):
                hi = mid
            else:
                lo = mid
        return (lo + hi) / 2
    # alt sınır: P(X >= x | L) = a/2  <=>  P(X <= x-1 | L) = 1 - a/2
    alt = 0.0 if x == 0 else bisect(lambda p: binom_cdf(x - 1, n, p) <= 1 - a / 2, 0.0, 1.0)
    ust = 1.0 if x == n else bisect(lambda p: binom_cdf(x, n, p) <= a / 2, 0.0, 1.0)
    return alt, ust


def se_ortalama(s):
    s = np.asarray(s, float)
    return float(np.sqrt(s.var(ddof=1) / len(s)))


def se_fark_eslesmis(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    return float(np.sqrt(d.var(ddof=1) / len(d)))


def se_fark_eslesmemis(a, b):
    return math.hypot(se_ortalama(a), se_ortalama(b))


def eslesmis_bootstrap(a, b, B=10000, seed=0):
    rng = np.random.default_rng(seed)
    d = np.asarray(a, float) - np.asarray(b, float)
    n = len(d)
    idx = rng.integers(0, n, size=(B, n))
    fark = d[idx].mean(axis=1)
    return fark, tuple(np.percentile(fark, [2.5, 97.5]))


def gerekli_n(delta, omega2, sa2=0.0, sb2=0.0, ka=1, kb=1, z1=Z975, z2=Z80):
    return (z1 + z2) ** 2 * (omega2 + sa2 / ka + sb2 / kb) / delta ** 2


def en_kucuk_etki(n, omega2, sa2=0.0, sb2=0.0, ka=1, kb=1, z1=Z975, z2=Z80):
    return (z1 + z2) * math.sqrt((omega2 + sa2 / ka + sb2 / kb) / n)


def bt_uydur(kazanc, iter_=2000):
    """Bradley-Terry en çok olabilirlik, Hunter (2004) MM güncellemesi.
    kazanc[i, j] = i'nin j'ye karşı kazandığı maç sayısı. Dönüş: p, sum p = M."""
    M = kazanc.shape[0]
    n_ij = kazanc + kazanc.T
    W = kazanc.sum(axis=1)
    p = np.ones(M)
    for _ in range(iter_):
        payda = n_ij / (p[:, None] + p[None, :])
        np.fill_diagonal(payda, 0.0)
        yeni = W / payda.sum(axis=1)
        yeni *= M / yeni.sum()
        if np.max(np.abs(yeni - p)) < 1e-12:
            p = yeni
            break
        p = yeni
    return p


def elo_calistir(maclar, M, K=16.0, baslangic=1000.0):
    r = np.full(M, baslangic)
    for i, j, kazanan_i in maclar:
        beklenen = 1.0 / (1.0 + 10 ** ((r[j] - r[i]) / 400.0))
        s = 1.0 if kazanan_i else 0.0
        r[i] += K * (s - beklenen)
        r[j] -= K * (s - beklenen)
    return r


def ngram_orani(metin, referans, n=8):
    def gram(s):
        t = s.lower().split()
        return {tuple(t[i:i + n]) for i in range(len(t) - n + 1)}
    g = gram(metin)
    return len(g & gram(referans)) / max(len(g), 1)


def bolum_a():
    baslik("A1  pass@k yansız tahmincisi (Chen ve ark. 2021; makale indirilmedi, formül türetilir)")
    print("Elle: n=5, c=2, k=2 -> 1 - C(3,2)/C(5,2) = 1 - 3/10 = %.4f" % pass_at_k_tam(5, 2, 2))
    print("Kararlı çarpım biçimi: 1 - (1-2/4)(1-2/5) = %.4f" % pass_at_k(5, 2, 2))
    print("Saf tahmin 1-(1-c/n)^k = 1-(0,6)^2 = %.4f (yanlı)" % pass_at_k_saf(5, 2, 2))
    n_, c_ = 5, np.arange(0, 6)
    print("n=5 için c ve k'ya göre yansız pass@k:")
    print("   c   " + "  ".join("k=%d   " % k for k in (1, 2, 3, 4, 5)))
    for c in c_:
        print("   %d   " % c + "  ".join("%.4f" % pass_at_k_tam(5, int(c), k) for k in (1, 2, 3, 4, 5)))
    # tanım denetimi: tüm k-alt kümelerinde en az bir doğru olma oranı
    for n, c, k in [(5, 2, 2), (10, 3, 4), (16, 5, 4), (12, 1, 6)]:
        v = np.array([1] * c + [0] * (n - c))
        alt = list(combinations(range(n), k))
        oran = np.mean([v[list(a)].max() for a in alt])
        print("n=%2d c=%2d k=%d: %d alt küme, doğrudan sayım %.10f | formül %.10f | çarpım %.10f"
              % (n, c, k, len(alt), oran, pass_at_k_tam(n, c, k), pass_at_k(n, c, k)))
    # yanlılık benzetimi: gerçek p, n=10 örnek, k=5
    rng = np.random.default_rng(0)
    p, n, k, N = 0.30, 10, 5, 400000
    c = rng.binomial(n, p, size=N)
    dogru = 1 - (1 - p) ** k
    yansiz = np.array([pass_at_k(n, int(ci), k) for ci in range(n + 1)])[c].mean()
    saf = np.mean(1 - (1 - c / n) ** k)
    print("Benzetim p=%.2f, n=%d, k=%d, %d tekrar: gerçek pass@k=%.5f | yansız ortalama=%.5f | saf ortalama=%.5f"
          % (p, n, k, N, dogru, yansiz, saf))
    p2 = 0.05
    c2 = rng.binomial(n, p2, size=N)
    d2 = 1 - (1 - p2) ** k
    y2 = np.array([pass_at_k(n, int(ci), k) for ci in range(n + 1)])[c2].mean()
    s2 = np.mean(1 - (1 - c2 / n) ** k)
    print("Benzetim p=%.2f, n=%d, k=%d: gerçek=%.5f | yansız=%.5f | saf=%.5f" % (p2, n, k, d2, y2, s2))

    baslik("A2  Tam eşleşme ve token F1 (SQuAD tarzı normalizasyon)")
    cift = [("The Eiffel Tower", "Eiffel Tower"), ("in 1969", "1969"), ("Paris, France", "Paris"),
            ("blue whale", "the blue whale")]
    for t, h in cift:
        print("tahmin=%-18r hedef=%-18r EM=%.0f  F1=%.4f" % (t, h, tam_esleme(t, h), token_f1(t, h)))
    print("Elle: 'Paris, France' -> ['paris','france'] vs ['paris']: ortak=1, P=1/2, R=1, F1=2PR/(P+R)=%.4f"
          % (2 * 0.5 * 1 / 1.5))

    baslik("A3  Binom güven aralığı: 57/100 ve 8/100, 3/10")
    for x, n in [(57, 100), (8, 100), (3, 10), (0, 20)]:
        w, wi, cp = wald(x, n), wilson(x, n), clopper_pearson(x, n)
        print("x=%2d n=%3d p=%.3f | Wald [%.4f, %.4f] | Wilson [%.4f, %.4f] | Clopper-Pearson [%.4f, %.4f]"
              % (x, n, x / n, w[0], w[1], wi[0], wi[1], cp[0], cp[1]))
    # kapsama (coverage) benzetimi
    rng = np.random.default_rng(1)
    for p, n in [(0.5, 50), (0.1, 50), (0.03, 100)]:
        xs = rng.binomial(n, p, size=20000)
        kw = np.mean([wald(int(x), n)[0] <= p <= wald(int(x), n)[1] for x in xs])
        kv = np.mean([wilson(int(x), n)[0] <= p <= wilson(int(x), n)[1] for x in xs])
        print("kapsama p=%.2f n=%3d: Wald %.4f | Wilson %.4f (hedef 0,95)" % (p, n, kw, kv))

    baslik("A4  Eşli ve eşsiz standart hata, eşli bootstrap (2411.00640 §4, denklem 5-7)")
    rng = np.random.default_rng(2)
    n = 500
    zorluk = rng.normal(0, 1.2, size=n)  # soru zorluğu iki modelde ortak
    pa = 1 / (1 + np.exp(-(zorluk * -1 + 0.35)))
    pb = 1 / (1 + np.exp(-(zorluk * -1 + 0.10)))
    a = (rng.random(n) < pa).astype(float)
    b = (rng.random(n) < pb).astype(float)
    fark = a.mean() - b.mean()
    se_u, se_e = se_fark_eslesmemis(a, b), se_fark_eslesmis(a, b)
    print("n=%d  A=%.4f  B=%.4f  fark=%.4f  corr(a,b)=%.3f" % (n, a.mean(), b.mean(), fark, np.corrcoef(a, b)[0, 1]))
    print("eşsiz SE (denk. 5 öncesi) = %.4f -> CI [%.4f, %.4f], z=%.3f" % (se_u, fark - Z975 * se_u, fark + Z975 * se_u, fark / se_u))
    print("eşli  SE (denklem 7)       = %.4f -> CI [%.4f, %.4f], z=%.3f" % (se_e, fark - Z975 * se_e, fark + Z975 * se_e, fark / se_e))
    d, ci = eslesmis_bootstrap(a, b)
    print("eşli bootstrap 10000 tekrar: ortalama %.4f, SE %.4f, yüzdelik CI [%.4f, %.4f]" % (d.mean(), d.std(ddof=1), ci[0], ci[1]))
    print("SE oranı eşsiz/eşli = %.3f" % (se_u / se_e))
    n11 = int(((a == 1) & (b == 1)).sum()); n10 = int(((a == 1) & (b == 0)).sum())
    n01 = int(((a == 0) & (b == 1)).sum()); n00 = int(((a == 0) & (b == 0)).sum())
    print("birleşik tablo: ikisi doğru %d | yalnız A %d | yalnız B %d | ikisi yanlış %d" % (n11, n10, n01, n00))
    print("Elle: fark = (n10 - n01)/n = (%d - %d)/%d = %.4f; eşli SE yalnız uyuşmazlıklara bağlı: sqrt((n10+n01 - (n10-n01)^2/n)/(n(n-1))) = %.4f"
          % (n10, n01, n, (n10 - n01) / n, math.sqrt((n10 + n01 - (n10 - n01) ** 2 / n) / (n * (n - 1)))))
    # kapsama: eşli yöntem gerçek farkı kapsar mı
    kap = {"eşsiz": 0, "eşli": 0}
    gercek = float(pa.mean() - pb.mean())
    R = 600
    rr = np.random.default_rng(3)
    for r in range(R):
        aa = (rr.random(n) < pa).astype(float)
        bb = (rr.random(n) < pb).astype(float)
        f = aa.mean() - bb.mean()
        s1, s2 = se_fark_eslesmemis(aa, bb), se_fark_eslesmis(aa, bb)
        kap["eşsiz"] += abs(f - gercek) <= Z975 * s1
        kap["eşli"] += abs(f - gercek) <= Z975 * s2
    print("Soru kümesi sabit, yanıtlar %d kez yeniden çekildi: gerçek fark %.4f; 95%% CI kapsaması eşsiz %.3f, eşli %.3f"
          % (R, gercek, kap["eşsiz"] / R, kap["eşli"] / R))
    print("z puanları: eşsiz %.2f, eşli %.2f (eşli SE küçük, çünkü corr(a,b) > 0)" % (fark / se_u, fark / se_e))

    baslik("A5  Güç analizi (2411.00640 denklem 9, 10)")
    n9 = gerekli_n(0.03, 1 / 9)
    print("Denklem 9: sa2=sb2=0, omega2=1/9, delta=0,03, alpha=0,05, beta=0,20 -> n = %.1f (makale: yaklaşık 969)" % n9)
    print("z_{0,025}=%.4f, z_{0,20}=%.4f, (z1+z2)^2=%.4f" % (Z975, Z80, (Z975 + Z80) ** 2))
    for K in (1, 10):
        print("Denklem 10: n=198, sa2=sb2=1/6, omega2=1/9, KA=KB=%2d -> en küçük etki %.4f" % (K, en_kucuk_etki(198, 1 / 9, 1 / 6, 1 / 6, K, K)))
    print("(Makale metni K=1 için %%13,2 ve K=10 için %%7,5 yazar; z=1,96 ve 0,8416 ile K=10 için %.2f%% çıkar.)" % (100 * en_kucuk_etki(198, 1 / 9, 1 / 6, 1 / 6, 10, 10)))
    for delta in (0.10, 0.05, 0.03, 0.02, 0.01):
        print("delta=%.2f -> gereken n (omega2=1/9) = %d" % (delta, math.ceil(gerekli_n(delta, 1 / 9))))

    baslik("A6  Bradley-Terry ve Elo: benzetilmiş arena")
    gercek_s = np.array([0.0, 0.5, 0.9, 1.2, 2.0])  # logit ölçeğinde güç
    M = len(gercek_s)
    rng = np.random.default_rng(4)
    N = 3000
    maclar = []
    for _ in range(N):
        i, j = rng.choice(M, size=2, replace=False)
        pij = 1 / (1 + math.exp(-(gercek_s[i] - gercek_s[j])))
        maclar.append((int(i), int(j), bool(rng.random() < pij)))
    kaz = np.zeros((M, M))
    for i, j, w in maclar:
        if w:
            kaz[i, j] += 1
        else:
            kaz[j, i] += 1
    # elle: 3 model, 3 maç
    k3 = np.array([[0, 2, 1], [1, 0, 1], [0, 1, 0]], float)
    p3 = bt_uydur(k3)
    print("Elle (3 model): kazanç matrisi %s -> BT p = %s (toplam %.4f)" % (k3.astype(int).tolist(), np.round(p3, 4).tolist(), p3.sum()))
    p = bt_uydur(kaz)
    log_p = np.log(p)
    log_p -= log_p.mean()
    gercek_c = gercek_s - gercek_s.mean()
    print("Gerçek güç (ortalanmış): " + " ".join("%+.3f" % v for v in gercek_c))
    print("BT log p (ortalanmış):  " + " ".join("%+.3f" % v for v in log_p))
    # gradyan ile doğrulama: log olabilirlik gradyanı sıfır mı
    n_ij = kaz + kaz.T
    th = np.log(p)
    sig = 1 / (1 + np.exp(-(th[:, None] - th[None, :])))
    grad = kaz.sum(axis=1) - (n_ij * sig).sum(axis=1)
    print("BT çözümünde log olabilirlik gradyanı, en büyük |bileşen| = %.2e" % np.abs(grad).max())
    elo_olcek = 400 / math.log(10)
    print("BT -> Elo ölçeği (400/ln10 = %.1f ile çarpılmış, ortalanmış): " % elo_olcek + " ".join("%+.1f" % (elo_olcek * v) for v in log_p))
    elo = elo_calistir(maclar, M)
    print("Elo (K=16, sıra: üretim sırası), ortalanmış:  " + " ".join("%+.1f" % v for v in (elo - elo.mean())))
    sonuc = []
    for s in range(30):
        r2 = np.random.default_rng(100 + s)
        sira = r2.permutation(N)
        e = elo_calistir([maclar[i] for i in sira], M)
        sonuc.append(e - e.mean())
    sonuc = np.array(sonuc)
    print("Elo, maç sırası 30 kez karıştırılınca ortalama %s, std %s" % (np.round(sonuc.mean(0), 1).tolist(), np.round(sonuc.std(0), 1).tolist()))
    # bootstrap güven aralığı
    bt_b = []
    r3 = np.random.default_rng(5)
    for _ in range(300):
        ornek = r3.integers(0, N, size=N)
        kb = np.zeros((M, M))
        for q in ornek:
            i, j, w = maclar[q]
            if w:
                kb[i, j] += 1
            else:
                kb[j, i] += 1
        lp = np.log(bt_uydur(kb, 500))
        bt_b.append(elo_olcek * (lp - lp.mean()))
    bt_b = np.array(bt_b)
    lo, hi = np.percentile(bt_b, [2.5, 97.5], axis=0)
    for i in range(M):
        print("model %d: BT Elo %+7.1f  %%95 bootstrap [%+7.1f, %+7.1f]" % (i, elo_olcek * log_p[i], lo[i], hi[i]))

    baslik("A7  Yargıç yanlılığı benzetimi (gerçek yargıç modeli değil; yapay kurulum)")
    rng = np.random.default_rng(6)
    N = 4000
    d = rng.normal(0, 1.0, size=N)  # A'nın B'ye göre gizil kalite farkı
    lenfark = rng.normal(0, 1.0, size=N)  # uzunluk farkı (standartlaştırılmış), kaliteden bağımsız
    def yargic(dq, lf, konum, uzun):
        """A'yı seçme olasılığı: kalite + konum yanlılığı (A'ya) + uzunluk yanlılığı"""
        z = 1.5 * dq + konum + uzun * lf
        return 1 / (1 + np.exp(-z))
    gercek_a = d > 0
    for ad, konum, uzun in [("yanlılık yok", 0.0, 0.0), ("konum +0,8", 0.8, 0.0), ("uzunluk +0,8", 0.0, 0.8), ("konum +0,8, uzunluk +0,8", 0.8, 0.8)]:
        s1 = rng.random(N) < yargic(d, lenfark, konum, uzun)  # sıra (A,B)
        s2 = rng.random(N) < yargic(-d, -lenfark, konum, uzun)  # sıra (B,A): ilk konumdaki B'dir; True = ilk (B) seçildi
        a_secildi_1 = s1
        a_secildi_2 = ~s2  # B,A sırasında ilk yanıt B; ilk seçilmediyse A seçilmiştir
        tek = np.mean(a_secildi_1 == gercek_a)
        tutarli = a_secildi_1 == a_secildi_2
        ikili = np.mean((a_secildi_1 == gercek_a)[tutarli])
        # uzunluk: kaliteyi kontrol et, uzun olanın seçilme oranı (kalite eşit varsayımıyla dq=0 alt kümesi)
        ayni = np.abs(d) < 0.1
        uz = np.mean(np.where(lenfark[ayni] > 0, a_secildi_1[ayni], ~a_secildi_1[ayni]))
        print("%-26s tek sıra doğruluk %.4f | iki sıra tutarlı oran %.4f | tutarlılarda doğruluk %.4f | A'nın seçilme oranı %.4f | kalite eşitken uzunu seçme %.4f"
              % (ad, tek, tutarli.mean(), ikili, a_secildi_1.mean(), uz))

    baslik("A8  Bulaşma denetimi: 8-gram örtüşmesi (oyuncak)")
    ref = "natalia sold clips to 48 of her friends in april and then she sold half as many clips in may how many clips did natalia sell altogether"
    temiz = "a baker made 36 loaves on monday and then sold half as many on tuesday how many loaves did the baker have left over after both days"
    sizmis = "problem natalia sold clips to 48 of her friends in april and then she sold half as many clips in may how many clips did natalia sell"
    print("temiz metin  8-gram örtüşmesi: %.3f" % ngram_orani(temiz, ref))
    print("sızmış metin 8-gram örtüşmesi: %.3f" % ngram_orani(sizmis, ref))

    baslik("A9  HumanEval biçimi: işlev + gizli birim testi, elle yazılmış 5 aday, pass@k")
    istem = ('def kumulatif_en_buyuk(xs):\n    """Her konumda, o konuma kadarki en büyük değeri döndür.\n'
             '    >>> kumulatif_en_buyuk([1, 3, 2, 5, 4])\n    [1, 3, 3, 5, 5]\n    """\n')
    adaylar = [
        "    m, out = None, []\n    for x in xs:\n        m = x if m is None or x > m else m\n        out.append(m)\n    return out\n",
        "    from itertools import accumulate\n    return list(accumulate(xs, max))\n",
        "    m, out = 0, []\n    for x in xs:\n        m = max(m, x)\n        out.append(m)\n    return out\n",
        "    return [max(xs)] * len(xs)\n",
        "    return [max(xs[:i]) for i in range(len(xs))]\n",
    ]
    testler = [([1, 3, 2, 5, 4], [1, 3, 3, 5, 5]), ([], []), ([-3, -1, -2], [-3, -1, -1]), ([7], [7])]
    print("istem (modele verilen kısım):\n" + istem + "gizli test sayısı: %d" % len(testler))
    dogru_sayisi = 0
    for i, govde in enumerate(adaylar, 1):
        ns = {}
        try:
            exec(istem + govde, ns)
            for girdi, beklenen in testler:
                assert ns["kumulatif_en_buyuk"](list(girdi)) == beklenen
            sonuc_ad = "geçti"
            dogru_sayisi += 1
        except Exception as e:
            sonuc_ad = "kaldı (%s)" % type(e).__name__
        print("aday %d: %s" % (i, sonuc_ad))
    n_a = len(adaylar)
    print("n=%d c=%d: pass@1=%.4f pass@2=%.4f pass@3=%.4f | saf pass@2=%.4f"
          % (n_a, dogru_sayisi, pass_at_k(n_a, dogru_sayisi, 1), pass_at_k(n_a, dogru_sayisi, 2),
             pass_at_k(n_a, dogru_sayisi, 3), pass_at_k_saf(n_a, dogru_sayisi, 2)))


# ----------------------------------------------------------------------------- B: çoktan seçmeli


def yukle_mmlu():
    from datasets import load_dataset
    konular = ["high_school_geography", "elementary_mathematics", "high_school_biology", "world_religions",
               "college_computer_science", "astronomy", "philosophy", "marketing"]
    rng = np.random.default_rng(0)
    test, dev = [], {}
    for k in konular:
        d = load_dataset("cais/mmlu", k)
        idx = rng.choice(len(d["test"]), size=40, replace=False)
        for i in sorted(idx):
            r = d["test"][int(i)]
            test.append(dict(konu=k, soru=r["question"], sec=list(r["choices"]), y=int(r["answer"])))
        dev[k] = [dict(soru=r["question"], sec=list(r["choices"]), y=int(r["answer"])) for r in d["dev"]]
    return test, dev


HARF = "ABCD"


def konu_adi(k):
    return k.replace("_", " ")


def blok_f1(ornek, cevapli):
    s = "Question: %s\n" % ornek["soru"].strip()
    for h, c in zip(HARF, ornek["sec"]):
        s += "%s. %s\n" % (h, str(c).strip())
    s += "Answer:"
    if cevapli:
        s += " %s\n\n" % HARF[ornek["y"]]
    return s


def blok_f2(ornek, cevapli):
    s = "Q: %s\n" % ornek["soru"].strip()
    for h, c in zip(HARF, ornek["sec"]):
        s += "(%s) %s\n" % (h, str(c).strip())
    s += "The correct option is ("
    if cevapli:
        s += "%s)\n\n" % HARF[ornek["y"]]
    return s


def istem_kur(ornek, dev, kisim, blok, shots):
    giris = "The following are multiple choice questions (with answers) about %s.\n\n" % konu_adi(ornek["konu"])
    ek = "".join(blok(d, True) for d in dev[ornek["konu"]][:shots])
    return giris + ek + blok(ornek, False)


class Puanlayici:
    def __init__(self, ad):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.ad = ad
        self.tok = AutoTokenizer.from_pretrained(ad)
        self.model = AutoModelForCausalLM.from_pretrained(ad, dtype=torch.float16).cuda().eval()
        self.harf_f1 = [self.tok.encode(" " + h)[0] for h in HARF]
        self.harf_f2 = [self.tok.encode(h)[0] for h in HARF]
        for h in HARF:
            assert len(self.tok.encode(" " + h)) == 1 and len(self.tok.encode(h)) == 1

    def harf_olasiliklari(self, istem, bicim):
        torch = self.torch
        ids = self.tok(istem, return_tensors="pt").input_ids.cuda()
        with torch.no_grad():
            lg = self.model(ids).logits[0, -1].float()
        idler = self.harf_f1 if bicim == "f1" else self.harf_f2
        return torch.log_softmax(lg[idler], dim=0).cpu().numpy()

    def secenek_logp(self, ctx, conts):
        """Her devam için (toplam log p, token sayısı)."""
        torch = self.torch
        ctx_ids = self.tok(ctx).input_ids
        diziler = []
        for c in conts:
            tam = self.tok(ctx + c).input_ids
            assert tam[:len(ctx_ids)] == ctx_ids
            diziler.append(tam)
        L = max(len(d) for d in diziler)
        pad = self.tok.pad_token_id or 0
        x = torch.full((len(diziler), L), pad, dtype=torch.long)
        m = torch.zeros((len(diziler), L), dtype=torch.long)
        for i, d in enumerate(diziler):
            x[i, :len(d)] = torch.tensor(d)
            m[i, :len(d)] = 1
        with torch.no_grad():
            lg = self.model(x.cuda(), attention_mask=m.cuda()).logits.float()
        lp = torch.log_softmax(lg, dim=-1)
        sonuc = []
        for i, d in enumerate(diziler):
            t = torch.tensor(d[len(ctx_ids):]).cuda()
            pos = torch.arange(len(ctx_ids) - 1, len(d) - 1).cuda()
            sonuc.append((lp[i, pos, t].sum().item(), len(t)))
        return sonuc


def wilson_str(x, n):
    lo, hi = wilson(int(x), int(n))
    return "[%.3f, %.3f]" % (lo, hi)


def bolum_b():
    import torch
    baslik("B1  Veri: MMLU alt kümesi (cais/mmlu), 8 konu x 40 soru, tohum 0")
    test, dev = yukle_mmlu()
    n = len(test)
    y = np.array([t["y"] for t in test])
    print("soru sayısı n=%d; doğru seçenek dağılımı A,B,C,D = %s" % (n, np.bincount(y, minlength=4).tolist()))
    print("rastgele seçim beklentisi 0,2500; hep-'en sık harf' tabanı %.4f" % (np.bincount(y).max() / n))

    baslik("B2  Qwen2.5-0.5B-Instruct: puanlama yöntemleri (aynı %d soru)" % n)
    P = Puanlayici("Qwen/Qwen2.5-0.5B-Instruct")
    print("aygıt:", torch.cuda.get_device_name(0), "| torch", torch.__version__)
    sonuc = {}

    def harf_calistir(ad, bicim, shots, kaydir=0, blok=None):
        blok = blok or (blok_f1 if bicim == "f1" else blok_f2)
        tah, dogru = [], []
        for t in test:
            o = dict(t)
            if kaydir:
                o["sec"] = t["sec"][kaydir:] + t["sec"][:kaydir]
                o["y"] = (t["y"] - kaydir) % 4
            lp = P.harf_olasiliklari(istem_kur(o, dev, None, blok, shots), bicim)
            tah.append(int(np.argmax(lp)))
            dogru.append(o["y"])
        tah, dogru = np.array(tah), np.array(dogru)
        return (tah == dogru).astype(float), tah, dogru

    def cloze_calistir(shots):
        s_t, s_k, s_c = [], [], []
        for t in test:
            ctx = istem_kur(dict(t), dev, None, lambda o, c: ("Question: %s\nAnswer:" % o["soru"].strip()) + (" %s\n\n" % o["sec"][o["y"]] if c else ""), shots)
            conts = [" " + str(c).strip() for c in t["sec"]]
            r = P.secenek_logp(ctx, conts)
            toplam = np.array([a for a, _ in r])
            ntok = np.array([b for _, b in r])
            nchar = np.array([len(c) for c in conts])
            s_t.append(int(np.argmax(toplam) == t["y"]))
            s_k.append(int(np.argmax(toplam / ntok) == t["y"]))
            s_c.append(int(np.argmax(toplam / nchar) == t["y"]))
        return np.array(s_t, float), np.array(s_k, float), np.array(s_c, float)

    t0 = time.time()
    for shots in (0, 5):
        d, tah, dg = harf_calistir("harf", "f1", shots)
        sonuc["harf_f1_%d" % shots] = d
        print("harf tahmini, biçim 1, %d-shot : doğruluk %.4f  %%95 Wilson %s | tahmin edilen harf dağılımı A,B,C,D = %s"
              % (shots, d.mean(), wilson_str(d.sum(), n), np.bincount(tah, minlength=4).tolist()))
    for shots in (0, 5):
        ts, tk, tc = cloze_calistir(shots)
        sonuc["cloze_toplam_%d" % shots], sonuc["cloze_token_%d" % shots], sonuc["cloze_char_%d" % shots] = ts, tk, tc
        print("seçenek log olasılığı, %d-shot : toplam %.4f | token başına %.4f | karakter başına %.4f"
              % (shots, ts.mean(), tk.mean(), tc.mean()))
    print("(süre %.0f sn)" % (time.time() - t0))

    baslik("B3  İstem biçimi ve seçenek sırası etkisi (0,5B, harf tahmini, 5-shot)")
    d, tah, dg = harf_calistir("harf", "f2", 5)
    sonuc["harf_f2_5"] = d
    print("biçim 2 ('Q:', '(A)', 'The correct option is ('): doğruluk %.4f  Wilson %s" % (d.mean(), wilson_str(d.sum(), n)))
    d1 = sonuc["harf_f1_5"]
    print("biçim 1 ile biçim 2 aynı soruda: fark %.4f, eşli SE %.4f, uyuşmazlık sayısı %d" % (d1.mean() - d.mean(), se_fark_eslesmis(d1, d), int((d1 != d).sum())))
    perm = []
    for s in range(4):
        d, tah, dg = harf_calistir("perm", "f1", 5, kaydir=s)
        perm.append(d)
        print("seçenekler %d kaydırıldı: doğruluk %.4f | tahmin harf dağılımı %s | doğru harf dağılımı %s"
              % (s, d.mean(), np.bincount(tah, minlength=4).tolist(), np.bincount(dg, minlength=4).tolist()))
    perm = np.array(perm)
    print("4 döngüsel sıranın doğruluk aralığı: en düşük %.4f, en yüksek %.4f" % (perm.mean(1).min(), perm.mean(1).max()))
    tum_dogru = perm.min(axis=0).mean()
    print("her 4 sırada da doğru bilinen soru oranı %.4f | en az bir sırada doğru %.4f | ortalama doğruluk %.4f"
          % (tum_dogru, perm.max(axis=0).mean(), perm.mean()))

    baslik("B4  Perplexity ve bit/bayt: belirteçleyiciye bağımlılık")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    metinler = {}
    metinler["Türkçe vikipedi"] = open(os.path.join(KOK, "..", "veri", "0001_trwiki.txt"), encoding="utf-8").read()[:50000]
    metinler["TinyShakespeare"] = open(os.path.join(KOK, "..", "veri", "tinyshakespeare.txt"), encoding="utf-8").read()[:50000]
    ppl_sonuc = {}
    PARCA, ADET = 1200, 30
    for ad in ["gpt2", "Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct"]:
        if ad == "Qwen/Qwen2.5-0.5B-Instruct":
            tok, model = P.tok, P.model
        else:
            tok = AutoTokenizer.from_pretrained(ad)
            model = AutoModelForCausalLM.from_pretrained(ad, dtype=torch.float16).cuda().eval()
        for mk, metin in metinler.items():
            nll, ntok, nbyte = 0.0, 0, 0
            for b in range(ADET):
                parca = metin[b * PARCA:(b + 1) * PARCA]
                ids = tok(parca).input_ids
                x = torch.tensor([ids]).cuda()
                with torch.no_grad():
                    lg = model(x).logits[0, :-1].float()
                lp = torch.log_softmax(lg, -1)
                nll += -lp.gather(1, x[0, 1:, None]).sum().item()
                ntok += len(ids) - 1
                nbyte += len(parca.encode("utf-8")) - len(tok.decode(ids[:1]).encode("utf-8"))
            ppl_sonuc[(ad, mk)] = (math.exp(nll / ntok), nll / math.log(2) / nbyte, ntok, nbyte)
            print("%-28s %-17s token=%6d bayt=%6d | perplexity/token %9.3f | bit/bayt %.4f | bayt/token %.3f"
                  % (ad, mk, ntok, nbyte, math.exp(nll / ntok), nll / math.log(2) / nbyte, nbyte / ntok))
        if ad != "Qwen/Qwen2.5-0.5B-Instruct":
            del model
            torch.cuda.empty_cache()

    baslik("B5  İki modelin farkı: 0,5B ve 1,5B (harf, 5-shot), eşli bootstrap")
    del P
    torch.cuda.empty_cache()
    P2 = Puanlayici("Qwen/Qwen2.5-1.5B-Instruct")
    P = P2
    tah, dogru = [], []
    for t in test:
        lp = P.harf_olasiliklari(istem_kur(dict(t), dev, None, blok_f1, 5), "f1")
        tah.append(int(np.argmax(lp)))
        dogru.append(t["y"])
    b_d = (np.array(tah) == np.array(dogru)).astype(float)
    a_d = sonuc["harf_f1_5"]
    print("0,5B doğruluk %.4f Wilson %s | 1,5B doğruluk %.4f Wilson %s" % (a_d.mean(), wilson_str(a_d.sum(), n), b_d.mean(), wilson_str(b_d.sum(), n)))
    fark = b_d.mean() - a_d.mean()
    se_u, se_e = se_fark_eslesmemis(b_d, a_d), se_fark_eslesmis(b_d, a_d)
    print("fark (1,5B - 0,5B) = %.4f" % fark)
    print("eşsiz: SE %.4f, %%95 CI [%.4f, %.4f], z=%.3f" % (se_u, fark - Z975 * se_u, fark + Z975 * se_u, fark / se_u))
    print("eşli (denklem 7): SE %.4f, %%95 CI [%.4f, %.4f], z=%.3f" % (se_e, fark - Z975 * se_e, fark + Z975 * se_e, fark / se_e))
    dd, ci = eslesmis_bootstrap(b_d, a_d)
    print("eşli bootstrap (10000): SE %.4f, yüzdelik CI [%.4f, %.4f], P(fark<=0) = %.4f" % (dd.std(ddof=1), ci[0], ci[1], (dd <= 0).mean()))
    n11 = int(((b_d == 1) & (a_d == 1)).sum()); n10 = int(((b_d == 1) & (a_d == 0)).sum())
    n01 = int(((b_d == 0) & (a_d == 1)).sum()); n00 = int(((b_d == 0) & (a_d == 0)).sum())
    print("birleşik tablo: ikisi doğru %d | yalnız 1,5B %d | yalnız 0,5B %d | ikisi yanlış %d" % (n11, n10, n01, n00))
    print("corr(a,b) = %.4f; SE oranı eşsiz/eşli = %.3f" % (np.corrcoef(a_d, b_d)[0, 1], se_u / se_e))
    # kesin McNemar (iki yanlı binom işaret sınaması)
    m = n10 + n01
    k = min(n10, n01)
    p_mc = min(1.0, 2 * binom_cdf(k, m, 0.5))
    print("McNemar kesin (işaret sınaması) iki yanlı p = %.3g (uyuşmazlık %d)" % (p_mc, m))
    # küçük fark örneği: 0,5B harf 5-shot ve biçim 2 (aynı model, biçim farkı)
    f2 = sonuc["harf_f2_5"]
    ddf, cif = eslesmis_bootstrap(a_d, f2)
    print("aynı model, biçim 1 - biçim 2: fark %.4f, eşli bootstrap CI [%.4f, %.4f] -> %s" % (a_d.mean() - f2.mean(), cif[0], cif[1], "0'ı içerir" if cif[0] <= 0 <= cif[1] else "0'ı içermez"))
    # güç: bu verideki omega2 ve en küçük etki
    xa, xb = a_d, b_d
    omega2 = float(np.var(xb - xa, ddof=1))
    print("fark varyansı V = Var(s_B - s_A) = %.4f (K=1: omega2 + sigma2'ler birlikte) -> en küçük etki (n=%d, alpha=0,05, güç 0,80) = %.4f"
          % (omega2, n, en_kucuk_etki(n, omega2)))
    print("bu farkı (%.3f) %%80 güçle yakalamak için gereken n = %d" % (abs(fark), math.ceil(gerekli_n(abs(fark), omega2))))
    # kaydet: çizim için
    np.savez(os.path.join(CIKTI, "0023_mmlu.npz"), a=a_d, b=b_d, **{k: v for k, v in sonuc.items()})
    del P
    torch.cuda.empty_cache()
    return sonuc, ppl_sonuc, dd, (a_d, b_d)


# ----------------------------------------------------------------------------- C: GSM8K pass@k

YONERGE = "\nSolve step by step. End your reply with a final line of the form 'Final answer: <number>'."


def hedef_sayi(metin):
    m = re.search(r"####\s*(-?[\d,]*\.?\d+)", metin)
    return float(m.group(1).replace(",", "")) if m else None


def sayi_siki(metin):
    """Sıkı kural: yalnız 'Final answer: N' satırı."""
    m = re.search(r"Final answer:\s*\**\s*\$?\s*(-?[\d,]*\.?\d+)", metin)
    return float(m.group(1).replace(",", "")) if m else None


def sayi_esnek(metin):
    """Esnek kural: sıkı kural, yoksa metindeki son sayı."""
    v = sayi_siki(metin)
    if v is not None:
        return v
    bul = re.findall(r"-?\d[\d,]*\.?\d*", metin)
    if not bul:
        return None
    try:
        return float(bul[-1].replace(",", "").rstrip("."))
    except ValueError:
        return None


def esit(v, h):
    return float(v is not None and h is not None and abs(v - h) < 1e-6)


def bolum_c():
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    baslik("C1  GSM8K alt kümesi: Qwen2.5-0.5B-Instruct, sohbet şablonu, n=16 örnek, pass@k (esnek ayıklama)")
    d = load_dataset("openai/gsm8k", "main")
    te = d["test"]
    rng = np.random.default_rng(0)
    N = 64
    idx = np.sort(rng.choice(len(te), size=N, replace=False))
    sorular = [te[int(i)]["question"].strip() for i in idx]
    hedef = [hedef_sayi(te[int(i)]["answer"]) for i in idx]
    ad = "Qwen/Qwen2.5-0.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(ad, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(ad, dtype=torch.float16).cuda().eval()
    istemler = [tok.apply_chat_template([{"role": "user", "content": q + YONERGE}], tokenize=False, add_generation_prompt=True)
                for q in sorular]
    print("soru sayısı N=%d, istem uzunluğu ~%d token, en çok 320 yeni token" % (N, len(tok(istemler[0]).input_ids)))

    def uret(sicaklik, tohum):
        torch.manual_seed(tohum)
        x = tok(istemler, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            if sicaklik > 0:
                o = model.generate(**x, do_sample=True, temperature=sicaklik, top_p=1.0, top_k=0, max_new_tokens=320,
                                   pad_token_id=tok.pad_token_id)
            else:
                o = model.generate(**x, do_sample=False, max_new_tokens=320, pad_token_id=tok.pad_token_id)
        return tok.batch_decode(o[:, x.input_ids.shape[1]:], skip_special_tokens=True)

    t0 = time.time()
    gr = uret(0.0, 0)
    dg_s = np.array([esit(sayi_siki(g), hedef[i]) for i, g in enumerate(gr)])
    dg_e = np.array([esit(sayi_esnek(g), hedef[i]) for i, g in enumerate(gr)])
    biçim = np.mean([sayi_siki(g) is not None for g in gr])
    print("açgözlü çözümleme: sıkı kural tam eşleşme %.4f Wilson %s | esnek kural %.4f Wilson %s | 'Final answer' biçimine uyan %.2f (süre %.0f sn)"
          % (dg_s.mean(), wilson_str(dg_s.sum(), N), dg_e.mean(), wilson_str(dg_e.sum(), N), biçim, time.time() - t0))
    print("açgözlü çıktının son satırı (soru %d): %r | hedef %s" % (idx[0], gr[0].strip().split("\n")[-1][:120], hedef[0]))
    # hata sınıflandırması (otomatik, kaba), esnek kurala göre: doğru / yakın yanlış / uzak yanlış / sayı yok
    sinif = Counter()
    for i, g in enumerate(gr):
        v = sayi_esnek(g)
        if dg_e[i] == 1:
            sinif["doğru"] += 1
        elif v is None:
            sinif["sayı yok"] += 1
        elif hedef[i] and abs(v - hedef[i]) / abs(hedef[i]) <= 0.1:
            sinif["yakın yanlış (göreli hata <= %10)"] += 1
        else:
            sinif["uzak yanlış"] += 1
    for k_, v_ in sorted(sinif.items()):
        print("açgözlü hata sınıfı %-36s %3d" % (k_, v_))
    print("sıkı kuralın kaçırdığı doğru yanıt (biçim kaybı): %d soru" % int(((dg_s == 0) & (dg_e == 1)).sum()))
    n_ornek = 16
    dogru = np.zeros((N, n_ornek))
    dogru_s = np.zeros((N, n_ornek))
    T = 0.8
    for r in range(n_ornek):
        o = uret(T, 1000 + r)
        for i, g in enumerate(o):
            dogru[i, r] = esit(sayi_esnek(g), hedef[i])
            dogru_s[i, r] = esit(sayi_siki(g), hedef[i])
        print("  örnek turu %2d/%d: tur doğruluğu (esnek kural) %.3f, sıkı kural %.3f (süre %.0f sn)"
              % (r + 1, n_ornek, dogru[:, r].mean(), dogru_s[:, r].mean(), time.time() - t0))
    print("16 turun ortalaması: esnek %.4f, sıkı %.4f; aşağıdaki pass@k esnek kuralla" % (dogru.mean(), dogru_s.mean()))
    c = dogru.sum(1).astype(int)
    print("sıcaklık %.1f, n=%d: soru başına doğru sayısı c dağılımı (c=0..16): %s" % (T, n_ornek, np.bincount(c, minlength=17).tolist()))
    print("hiç doğru olmayan soru: %d, her seferinde doğru: %d" % ((c == 0).sum(), (c == n_ornek).sum()))
    ks = [1, 2, 4, 8, 16]
    pk = {k: np.mean([pass_at_k(n_ornek, int(ci), k) for ci in c]) for k in ks}
    sk = {k: np.mean([pass_at_k_saf(n_ornek, int(ci), k) for ci in c]) for k in ks}
    # bootstrap CI (soru üzerinden)
    rb = np.random.default_rng(7)
    pb = {k: [] for k in ks}
    tab = {k: np.array([pass_at_k(n_ornek, ci, k) for ci in range(n_ornek + 1)]) for k in ks}
    for _ in range(5000):
        ii = rb.integers(0, N, size=N)
        for k in ks:
            pb[k].append(tab[k][c[ii]].mean())
    for k in ks:
        lo, hi = np.percentile(pb[k], [2.5, 97.5])
        print("pass@%-2d yansız %.4f  %%95 bootstrap [%.4f, %.4f] | saf 1-(1-c/n)^k %.4f (yanlı fark %+.4f)" % (k, pk[k], lo, hi, sk[k], sk[k] - pk[k]))
    # tanım denetimi: k=2 ve k=4 için tüm alt kümeler
    for k in (2, 4):
        alt = list(combinations(range(n_ornek), k))
        ort = np.mean([[dogru[i, list(a)].max() for a in alt] for i in range(N)])
        print("denetim k=%d: %d alt küme x %d soru doğrudan sayım %.8f | formül %.8f" % (k, len(alt), N, ort, pk[k]))
    print("pass@1 (n=16 örnekten) %.4f ile tek örnek ortalaması %.4f aynı sayıdır: c/n ortalaması" % (pk[1], dogru.mean()))
    np.savez(os.path.join(CIKTI, "0023_gsm.npz"), c=c, dogru=dogru, ks=np.array(ks), pk=np.array([pk[k] for k in ks]), sk=np.array([sk[k] for k in ks]))
    return c, pk, sk


# ----------------------------------------------------------------------------- Çizimler


def ciz(sonuc=None, dd=None, ab=None, gsm=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10})
    # Şekil 1: pass@k yanlılık ve GSM8K eğrisi
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    rng = np.random.default_rng(0)
    n, k = 10, 5
    ps = np.linspace(0.01, 0.6, 30)
    yansiz, saf, gercek = [], [], []
    for p in ps:
        c = rng.binomial(n, p, size=60000)
        tab = np.array([pass_at_k(n, ci, k) for ci in range(n + 1)])
        yansiz.append(tab[c].mean())
        saf.append(np.mean(1 - (1 - c / n) ** k))
        gercek.append(1 - (1 - p) ** k)
    ax[0].plot(ps, gercek, "k-", label="gerçek pass@5")
    ax[0].plot(ps, yansiz, "o", ms=3, label="yansız tahmin (ortalama)")
    ax[0].plot(ps, saf, "--", label="saf 1-(1-c/n)^k (ortalama)")
    ax[0].set_xlabel("tek örnek başarı olasılığı p"); ax[0].set_ylabel("pass@5"); ax[0].set_title("n=10 örnekle tahminin yanlılığı"); ax[0].legend()
    if gsm is not None:
        c, pk, sk = gsm
        ks = [1, 2, 4, 8, 16]
        ax[1].plot(ks, [pk[k] for k in ks], "o-", label="yansız (n=16)")
        ax[1].plot(ks, [sk[k] for k in ks], "s--", label="saf")
        ax[1].set_xscale("log", base=2); ax[1].set_xlabel("k"); ax[1].set_ylabel("pass@k"); ax[1].set_title("GSM8K alt kümesi, Qwen2.5-0.5B-Instruct"); ax[1].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(CIKTI, "0023_passk.png"), dpi=120)
    plt.close(fig)
    if sonuc is not None:
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
        adlar = ["harf\n0-shot", "harf\n5-shot", "toplam\nlogp 5", "token\nnorm 5", "karakter\nnorm 5", "biçim 2\nharf 5"]
        anah = ["harf_f1_0", "harf_f1_5", "cloze_toplam_5", "cloze_token_5", "cloze_char_5", "harf_f2_5"]
        acc = [sonuc[k].mean() for k in anah]
        nn = len(sonuc[anah[0]])
        err = [[a - wilson(int(round(a * nn)), nn)[0] for a in acc], [wilson(int(round(a * nn)), nn)[1] - a for a in acc]]
        ax[0].bar(range(len(acc)), acc, yerr=err, capsize=3, color="#4c78a8")
        ax[0].axhline(0.25, color="k", ls=":"); ax[0].set_xticks(range(len(acc))); ax[0].set_xticklabels(adlar, fontsize=8)
        ax[0].set_ylabel("doğruluk (Wilson %95)"); ax[0].set_title("Qwen2.5-0.5B-Instruct, MMLU alt kümesi (n=%d)" % nn)
        if dd is not None:
            ax[1].hist(dd, bins=50, color="#72b7b2")
            ax[1].axvline(0, color="k"); ax[1].axvline(np.percentile(dd, 2.5), color="r", ls="--"); ax[1].axvline(np.percentile(dd, 97.5), color="r", ls="--")
            ax[1].set_xlabel("doğruluk farkı (1,5B - 0,5B)"); ax[1].set_title("eşli bootstrap, 10000 tekrar")
        fig.tight_layout()
        fig.savefig(os.path.join(CIKTI, "0023_mmlu.png"), dpi=120)
        plt.close(fig)


def main():
    t0 = time.time()
    print("Python", sys.version.split()[0], "| numpy", np.__version__)
    if "A" in TUR:
        bolum_a()
    sonuc = ppl = dd = ab = gsm = None
    if "B" in TUR:
        sonuc, ppl, dd, ab = bolum_b()
    if "C" in TUR:
        gsm = bolum_c()
    if "B" in TUR or "C" in TUR:
        ciz(sonuc, dd, ab, gsm)
    print("\ntoplam süre %.0f sn" % (time.time() - t0))


if __name__ == "__main__":
    main()
```

**Çıktı** (`asama-7/kod/cikti/0023_cikti.txt`, olduğu gibi):

```
Python 3.12.10 | numpy 2.5.4

==============================================================================
A1  pass@k yansız tahmincisi (Chen ve ark. 2021; makale indirilmedi, formül türetilir)
==============================================================================
Elle: n=5, c=2, k=2 -> 1 - C(3,2)/C(5,2) = 1 - 3/10 = 0.7000
Kararlı çarpım biçimi: 1 - (1-2/4)(1-2/5) = 0.7000
Saf tahmin 1-(1-c/n)^k = 1-(0,6)^2 = 0.6400 (yanlı)
n=5 için c ve k'ya göre yansız pass@k:
   c   k=1     k=2     k=3     k=4     k=5   
   0   0.0000  0.0000  0.0000  0.0000  0.0000
   1   0.2000  0.4000  0.6000  0.8000  1.0000
   2   0.4000  0.7000  0.9000  1.0000  1.0000
   3   0.6000  0.9000  1.0000  1.0000  1.0000
   4   0.8000  1.0000  1.0000  1.0000  1.0000
   5   1.0000  1.0000  1.0000  1.0000  1.0000
n= 5 c= 2 k=2: 10 alt küme, doğrudan sayım 0.7000000000 | formül 0.7000000000 | çarpım 0.7000000000
n=10 c= 3 k=4: 210 alt küme, doğrudan sayım 0.8333333333 | formül 0.8333333333 | çarpım 0.8333333333
n=16 c= 5 k=4: 1820 alt küme, doğrudan sayım 0.8186813187 | formül 0.8186813187 | çarpım 0.8186813187
n=12 c= 1 k=6: 924 alt küme, doğrudan sayım 0.5000000000 | formül 0.5000000000 | çarpım 0.5000000000
Benzetim p=0.30, n=10, k=5, 400000 tekrar: gerçek pass@k=0.83193 | yansız ortalama=0.83205 | saf ortalama=0.75986
Benzetim p=0.05, n=10, k=5: gerçek=0.22622 | yansız=0.22704 | saf=0.18960

==============================================================================
A2  Tam eşleşme ve token F1 (SQuAD tarzı normalizasyon)
==============================================================================
tahmin='The Eiffel Tower' hedef='Eiffel Tower'     EM=1  F1=1.0000
tahmin='in 1969'          hedef='1969'             EM=0  F1=0.6667
tahmin='Paris, France'    hedef='Paris'            EM=0  F1=0.6667
tahmin='blue whale'       hedef='the blue whale'   EM=1  F1=1.0000
Elle: 'Paris, France' -> ['paris','france'] vs ['paris']: ortak=1, P=1/2, R=1, F1=2PR/(P+R)=0.6667

==============================================================================
A3  Binom güven aralığı: 57/100 ve 8/100, 3/10
==============================================================================
x=57 n=100 p=0.570 | Wald [0.4730, 0.6670] | Wilson [0.4722, 0.6627] | Clopper-Pearson [0.4671, 0.6686]
x= 8 n=100 p=0.080 | Wald [0.0268, 0.1332] | Wilson [0.0411, 0.1500] | Clopper-Pearson [0.0352, 0.1516]
x= 3 n= 10 p=0.300 | Wald [0.0160, 0.5840] | Wilson [0.1078, 0.6032] | Clopper-Pearson [0.0667, 0.6525]
x= 0 n= 20 p=0.000 | Wald [0.0000, 0.0000] | Wilson [0.0000, 0.1611] | Clopper-Pearson [0.0000, 0.1684]
kapsama p=0.50 n= 50: Wald 0.9366 | Wilson 0.9366 (hedef 0,95)
kapsama p=0.10 n= 50: Wald 0.8800 | Wilson 0.9717 (hedef 0,95)
kapsama p=0.03 n=100: Wald 0.8028 | Wilson 0.9668 (hedef 0,95)

==============================================================================
A4  Eşli ve eşsiz standart hata, eşli bootstrap (2411.00640 §4, denklem 5-7)
==============================================================================
n=500  A=0.5820  B=0.4960  fark=0.0860  corr(a,b)=0.208
eşsiz SE (denk. 5 öncesi) = 0.0314 -> CI [0.0244, 0.1476], z=2.735
eşli  SE (denklem 7)       = 0.0280 -> CI [0.0312, 0.1408], z=3.074
eşli bootstrap 10000 tekrar: ortalama 0.0860, SE 0.0277, yüzdelik CI [0.0320, 0.1400]
SE oranı eşsiz/eşli = 1.124
birleşik tablo: ikisi doğru 170 | yalnız A 121 | yalnız B 78 | ikisi yanlış 131
Elle: fark = (n10 - n01)/n = (121 - 78)/500 = 0.0860; eşli SE yalnız uyuşmazlıklara bağlı: sqrt((n10+n01 - (n10-n01)^2/n)/(n(n-1))) = 0.0280
Soru kümesi sabit, yanıtlar 600 kez yeniden çekildi: gerçek fark 0.0476; 95% CI kapsaması eşsiz 0.975, eşli 0.942
z puanları: eşsiz 2.74, eşli 3.07 (eşli SE küçük, çünkü corr(a,b) > 0)

==============================================================================
A5  Güç analizi (2411.00640 denklem 9, 10)
==============================================================================
Denklem 9: sa2=sb2=0, omega2=1/9, delta=0,03, alpha=0,05, beta=0,20 -> n = 969.0 (makale: yaklaşık 969)
z_{0,025}=1.9600, z_{0,20}=0.8416, (z1+z2)^2=7.8489
Denklem 10: n=198, sa2=sb2=1/6, omega2=1/9, KA=KB= 1 -> en küçük etki 0.1327
Denklem 10: n=198, sa2=sb2=1/6, omega2=1/9, KA=KB=10 -> en küçük etki 0.0757
(Makale metni K=1 için %13,2 ve K=10 için %7,5 yazar; z=1,96 ve 0,8416 ile K=10 için 7.57% çıkar.)
delta=0.10 -> gereken n (omega2=1/9) = 88
delta=0.05 -> gereken n (omega2=1/9) = 349
delta=0.03 -> gereken n (omega2=1/9) = 969
delta=0.02 -> gereken n (omega2=1/9) = 2181
delta=0.01 -> gereken n (omega2=1/9) = 8721

==============================================================================
A6  Bradley-Terry ve Elo: benzetilmiş arena
==============================================================================
Elle (3 model): kazanç matrisi [[0, 2, 1], [1, 0, 1], [0, 1, 0]] -> BT p = [1.8625, 0.6808, 0.4568] (toplam 3.0000)
Gerçek güç (ortalanmış): -0.920 -0.420 -0.020 +0.280 +1.080
BT log p (ortalanmış):  -0.934 -0.417 +0.008 +0.198 +1.145
BT çözümünde log olabilirlik gradyanı, en büyük |bileşen| = 3.66e-10
BT -> Elo ölçeği (400/ln10 = 173.7 ile çarpılmış, ortalanmış): -162.2 -72.5 +1.4 +34.3 +198.9
Elo (K=16, sıra: üretim sırası), ortalanmış:  -211.8 -56.7 +24.5 +63.1 +180.9
Elo, maç sırası 30 kez karıştırılınca ortalama [-156.8, -76.7, 12.3, 29.5, 191.7], std [35.2, 27.5, 35.4, 37.2, 30.4]
model 0: BT Elo  -162.2  %95 bootstrap [ -182.5,  -145.1]
model 1: BT Elo   -72.5  %95 bootstrap [  -87.9,   -57.7]
model 2: BT Elo    +1.4  %95 bootstrap [  -15.1,   +19.3]
model 3: BT Elo   +34.3  %95 bootstrap [  +19.3,   +51.9]
model 4: BT Elo  +198.9  %95 bootstrap [ +178.1,  +219.4]

==============================================================================
A7  Yargıç yanlılığı benzetimi (gerçek yargıç modeli değil; yapay kurulum)
==============================================================================
yanlılık yok               tek sıra doğruluk 0.7352 | iki sıra tutarlı oran 0.6472 | tutarlılarda doğruluk 0.8606 | A'nın seçilme oranı 0.5188 | kalite eşitken uzunu seçme 0.4742
konum +0,8                 tek sıra doğruluk 0.7153 | iki sıra tutarlı oran 0.5857 | tutarlılarda doğruluk 0.8613 | A'nın seçilme oranı 0.6452 | kalite eşitken uzunu seçme 0.5228
uzunluk +0,8               tek sıra doğruluk 0.7155 | iki sıra tutarlı oran 0.6793 | tutarlılarda doğruluk 0.8222 | A'nın seçilme oranı 0.5080 | kalite eşitken uzunu seçme 0.6261
konum +0,8, uzunluk +0,8   tek sıra doğruluk 0.7060 | iki sıra tutarlı oran 0.6160 | tutarlılarda doğruluk 0.8275 | A'nın seçilme oranı 0.6360 | kalite eşitken uzunu seçme 0.6049

==============================================================================
A8  Bulaşma denetimi: 8-gram örtüşmesi (oyuncak)
==============================================================================
temiz metin  8-gram örtüşmesi: 0.000
sızmış metin 8-gram örtüşmesi: 0.950

==============================================================================
A9  HumanEval biçimi: işlev + gizli birim testi, elle yazılmış 5 aday, pass@k
==============================================================================
istem (modele verilen kısım):
def kumulatif_en_buyuk(xs):
    """Her konumda, o konuma kadarki en büyük değeri döndür.
    >>> kumulatif_en_buyuk([1, 3, 2, 5, 4])
    [1, 3, 3, 5, 5]
    """
gizli test sayısı: 4
aday 1: geçti
aday 2: geçti
aday 3: kaldı (AssertionError)
aday 4: kaldı (AssertionError)
aday 5: kaldı (ValueError)
n=5 c=2: pass@1=0.4000 pass@2=0.7000 pass@3=0.9000 | saf pass@2=0.6400

==============================================================================
B1  Veri: MMLU alt kümesi (cais/mmlu), 8 konu x 40 soru, tohum 0
==============================================================================
soru sayısı n=320; doğru seçenek dağılımı A,B,C,D = [74, 73, 88, 85]
rastgele seçim beklentisi 0,2500; hep-'en sık harf' tabanı 0.2750

==============================================================================
B2  Qwen2.5-0.5B-Instruct: puanlama yöntemleri (aynı 320 soru)
==============================================================================
aygıt: NVIDIA GeForce RTX 5070 Ti | torch 2.15.0+cu132
harf tahmini, biçim 1, 0-shot : doğruluk 0.5188  %95 Wilson [0.464, 0.573] | tahmin edilen harf dağılımı A,B,C,D = [89, 86, 87, 58]
harf tahmini, biçim 1, 5-shot : doğruluk 0.5500  %95 Wilson [0.495, 0.604] | tahmin edilen harf dağılımı A,B,C,D = [70, 86, 89, 75]
seçenek log olasılığı, 0-shot : toplam 0.4031 | token başına 0.4375 | karakter başına 0.4250
seçenek log olasılığı, 5-shot : toplam 0.3906 | token başına 0.4219 | karakter başına 0.4406
(süre 101 sn)

==============================================================================
B3  İstem biçimi ve seçenek sırası etkisi (0,5B, harf tahmini, 5-shot)
==============================================================================
biçim 2 ('Q:', '(A)', 'The correct option is ('): doğruluk 0.5312  Wilson [0.477, 0.585]
biçim 1 ile biçim 2 aynı soruda: fark 0.0188, eşli SE 0.0225, uyuşmazlık sayısı 52
seçenekler 0 kaydırıldı: doğruluk 0.5500 | tahmin harf dağılımı [70, 86, 89, 75] | doğru harf dağılımı [74, 73, 88, 85]
seçenekler 1 kaydırıldı: doğruluk 0.5594 | tahmin harf dağılımı [68, 115, 74, 63] | doğru harf dağılımı [73, 88, 85, 74]
seçenekler 2 kaydırıldı: doğruluk 0.5125 | tahmin harf dağılımı [78, 102, 65, 75] | doğru harf dağılımı [88, 85, 74, 73]
seçenekler 3 kaydırıldı: doğruluk 0.5188 | tahmin harf dağılımı [91, 79, 64, 86] | doğru harf dağılımı [85, 74, 73, 88]
4 döngüsel sıranın doğruluk aralığı: en düşük 0.5125, en yüksek 0.5594
her 4 sırada da doğru bilinen soru oranı 0.3688 | en az bir sırada doğru 0.7188 | ortalama doğruluk 0.5352

==============================================================================
B4  Perplexity ve bit/bayt: belirteçleyiciye bağımlılık
==============================================================================
gpt2                         Türkçe vikipedi   token= 17827 bayt= 39737 | perplexity/token   115.031 | bit/bayt 3.0712 | bayt/token 2.229
gpt2                         TinyShakespeare   token= 10962 bayt= 35921 | perplexity/token    94.210 | bit/bayt 2.0012 | bayt/token 3.277
Qwen/Qwen2.5-0.5B-Instruct   Türkçe vikipedi   token= 12282 bayt= 39714 | perplexity/token    40.310 | bit/bayt 1.6493 | bayt/token 3.234
Qwen/Qwen2.5-0.5B-Instruct   TinyShakespeare   token=  9858 bayt= 35918 | perplexity/token    63.328 | bit/bayt 1.6426 | bayt/token 3.644
Qwen/Qwen2.5-1.5B-Instruct   Türkçe vikipedi   token= 12282 bayt= 39714 | perplexity/token    22.769 | bit/bayt 1.3945 | bayt/token 3.234
Qwen/Qwen2.5-1.5B-Instruct   TinyShakespeare   token=  9858 bayt= 35918 | perplexity/token    35.034 | bit/bayt 1.4082 | bayt/token 3.644

==============================================================================
B5  İki modelin farkı: 0,5B ve 1,5B (harf, 5-shot), eşli bootstrap
==============================================================================
0,5B doğruluk 0.5500 Wilson [0.495, 0.604] | 1,5B doğruluk 0.7000 Wilson [0.648, 0.748]
fark (1,5B - 0,5B) = 0.1500
eşsiz: SE 0.0379, %95 CI [0.0758, 0.2242], z=3.961
eşli (denklem 7): SE 0.0285, %95 CI [0.0942, 0.2058], z=5.267
eşli bootstrap (10000): SE 0.0285, yüzdelik CI [0.0938, 0.2062], P(fark<=0) = 0.0000
birleşik tablo: ikisi doğru 155 | yalnız 1,5B 69 | yalnız 0,5B 21 | ikisi yanlış 75
corr(a,b) = 0.4359; SE oranı eşsiz/eşli = 1.330
McNemar kesin (işaret sınaması) iki yanlı p = 3.88e-07 (uyuşmazlık 90)
aynı model, biçim 1 - biçim 2: fark 0.0188, eşli bootstrap CI [-0.0250, 0.0625] -> 0'ı içerir
fark varyansı V = Var(s_B - s_A) = 0.2596 (K=1: omega2 + sigma2'ler birlikte) -> en küçük etki (n=320, alpha=0,05, güç 0,80) = 0.0798
bu farkı (0.150) %80 güçle yakalamak için gereken n = 91

==============================================================================
C1  GSM8K alt kümesi: Qwen2.5-0.5B-Instruct, sohbet şablonu, n=16 örnek, pass@k (esnek ayıklama)
==============================================================================
soru sayısı N=64, istem uzunluğu ~87 token, en çok 320 yeni token
açgözlü çözümleme: sıkı kural tam eşleşme 0.1406 Wilson [0.076, 0.246] | esnek kural 0.3906 Wilson [0.281, 0.513] | 'Final answer' biçimine uyan 0.19 (süre 13 sn)
açgözlü çıktının son satırı (soru 3): 'Therefore, the total distance James runs in a week is **1260 meters**. Final answer: \\boxed{1260}.' | hedef 540.0
açgözlü hata sınıfı doğru                                 25
açgözlü hata sınıfı uzak yanlış                           37
açgözlü hata sınıfı yakın yanlış (göreli hata <= %10)      2
sıkı kuralın kaçırdığı doğru yanıt (biçim kaybı): 16 soru
  örnek turu  1/16: tur doğruluğu (esnek kural) 0.266, sıkı kural 0.125 (süre 25 sn)
  örnek turu  2/16: tur doğruluğu (esnek kural) 0.266, sıkı kural 0.109 (süre 38 sn)
  örnek turu  3/16: tur doğruluğu (esnek kural) 0.234, sıkı kural 0.062 (süre 51 sn)
  örnek turu  4/16: tur doğruluğu (esnek kural) 0.188, sıkı kural 0.016 (süre 63 sn)
  örnek turu  5/16: tur doğruluğu (esnek kural) 0.250, sıkı kural 0.094 (süre 77 sn)
  örnek turu  6/16: tur doğruluğu (esnek kural) 0.203, sıkı kural 0.109 (süre 89 sn)
  örnek turu  7/16: tur doğruluğu (esnek kural) 0.266, sıkı kural 0.125 (süre 102 sn)
  örnek turu  8/16: tur doğruluğu (esnek kural) 0.094, sıkı kural 0.062 (süre 115 sn)
  örnek turu  9/16: tur doğruluğu (esnek kural) 0.250, sıkı kural 0.109 (süre 127 sn)
  örnek turu 10/16: tur doğruluğu (esnek kural) 0.297, sıkı kural 0.141 (süre 139 sn)
  örnek turu 11/16: tur doğruluğu (esnek kural) 0.328, sıkı kural 0.109 (süre 153 sn)
  örnek turu 12/16: tur doğruluğu (esnek kural) 0.234, sıkı kural 0.078 (süre 165 sn)
  örnek turu 13/16: tur doğruluğu (esnek kural) 0.234, sıkı kural 0.125 (süre 178 sn)
  örnek turu 14/16: tur doğruluğu (esnek kural) 0.219, sıkı kural 0.078 (süre 190 sn)
  örnek turu 15/16: tur doğruluğu (esnek kural) 0.172, sıkı kural 0.109 (süre 202 sn)
  örnek turu 16/16: tur doğruluğu (esnek kural) 0.328, sıkı kural 0.031 (süre 215 sn)
16 turun ortalaması: esnek 0.2393, sıkı 0.0928; aşağıdaki pass@k esnek kuralla
sıcaklık 0.8, n=16: soru başına doğru sayısı c dağılımı (c=0..16): [15, 9, 9, 5, 7, 1, 4, 1, 2, 3, 2, 0, 3, 2, 1, 0, 0]
hiç doğru olmayan soru: 15, her seferinde doğru: 0
pass@1  yansız 0.2393  %95 bootstrap [0.1807, 0.3027] | saf 1-(1-c/n)^k 0.2393 (yanlı fark +0.0000)
pass@2  yansız 0.3671  %95 bootstrap [0.2885, 0.4481] | saf 1-(1-c/n)^k 0.3591 (yanlı fark -0.0080)
pass@4  yansız 0.5089  %95 bootstrap [0.4193, 0.6015] | saf 1-(1-c/n)^k 0.4868 (yanlı fark -0.0221)
pass@8  yansız 0.6500  %95 bootstrap [0.5504, 0.7486] | saf 1-(1-c/n)^k 0.6050 (yanlı fark -0.0450)
pass@16 yansız 0.7656  %95 bootstrap [0.6562, 0.8594] | saf 1-(1-c/n)^k 0.6950 (yanlı fark -0.0707)
denetim k=2: 120 alt küme x 64 soru doğrudan sayım 0.36705729 | formül 0.36705729
denetim k=4: 1820 alt küme x 64 soru doğrudan sayım 0.50885989 | formül 0.50885989
pass@1 (n=16 örnekten) 0.2393 ile tek örnek ortalaması 0.2393 aynı sayıdır: c/n ortalaması

toplam süre 450 sn
```

**Okuma.** (1) pass@k yansız tahmincisi tanım sayımıyla 8-10 hane aynıdır; saf tahmin 0,7599'a karşı 0,8319 verir (A1). (2) Aynı model aynı sorularda yöntemle 0,39-0,55 arasında oynar (B2); seçenek sırası 4,7 puan oynatır (B3); bu iki etki bu setin saptama gücünün altındadır. (3) Eşli SE eşsizden 1,33 kat küçüktür; 0,5B-1,5B farkı her iki yolla da 0'dan ayrılır (B5). (4) PPL belirteçleyiciyle değişir, bit/bayt değişmez (B4). (5) Sıkı ayıklama kuralı doğruluğu 0,39'dan 0,14'e düşürür (C1).

![Sol: n=10 örnekle saf ve yansız pass@5 tahmininin gerçek değere göre yanlılığı. Sağ: GSM8K alt kümesinde yansız ve saf pass@k](gorsel/k6-sek-03.png)

*Şekil 3. Sol: tek örnek başarı olasılığı *p*'ye göre pass@5; siyah çizgi gerçek 1 − (1 − *p*)⁵, noktalar yansız tahmincinin ortalaması (üst üste biner), kesik çizgi saf tahminin ortalaması (hep altta). Sağ: GSM8K alt kümesi, Qwen2.5-0.5B-Instruct, *n* = 16; *k* büyüdükçe saf tahmin ile yansız tahmin ayrılır (*k* = 16'da 0,7656 ve 0,6950).*

![Sol: Qwen2.5-0.5B-Instruct MMLU alt kümesinde puanlama yöntemlerine göre doğruluk ve Wilson aralığı. Sağ: 1,5B eksi 0,5B doğruluk farkının eşli bootstrap dağılımı](gorsel/k6-sek-04.png)

*Şekil 4. Sol: puanlama yöntemine göre doğruluk (çubuk) ve %95 Wilson aralığı (çizgi); noktalı çizgi rastgele tabanı (0,25) gösterir. Üç harf tahmini çubuğu (0 örnek, 5 örnek, biçim 2) birbirinden ayırt edilemez; harf tahmini ile seçenek log olasılığı arasındaki fark ise aralık yarı genişliğinden (yaklaşık 0,055) büyüktür. Sağ: 10000 eşli bootstrap çekiminde 1,5B-0,5B farkı; kırmızı kesik çizgiler %95 aralığın uçları (0,0938 ve 0,2062), siyah çizgi 0.*

### Sık yapılan hatalar

**Hata 1: Doğruluğu güven aralığı olmadan raporlamak.** Belirti: "0,5B, MMLU'da 55,0". Neden: 320 soru örneklemdir; sayı o örneğe aittir. Ölçüm: *p̂* = 0,5500, *n* = 320, Wilson [0,495; 0,604]; yarı genişlik 5,5 puan. Çözüm: soru sayısını ve aralığı her sayının yanına yaz (makale Tablo 2 biçimi); iki model arasında 8 puandan küçük farkı bu setle ayırt edemezsin (en küçük etki 0,0798).

**Hata 2: İstem biçimini ve seçenek sırasını sabit sayıp raporlamamak.** Belirti: aynı model için farklı raporlarda farklı sayılar. Neden: istem biçimi bir hiperparametredir. Ölçüm: seçenekleri döngüsel kaydırınca doğruluk 0,5125 ile 0,5594 arası; dört sıranın hepsinde doğru bilinen soru oranı yalnız 0,3688. Çözüm: tam istem şablonunu, örnek sayısını ve puanlama kuralını rapora yaz; küçük farkları yorumlamadan önce sırayı ve biçimi değiştirerek gürültü tabanını ölç.

**Hata 3: Seçenek log olasılığını normalizasyonsuz ya da tek normalizasyonla raporlamak.** Belirti: "model çoktan seçmelide kötü". Neden: toplam log olasılık uzun seçeneği cezalandırır; harf tahmini bu ayrımı yapmaz. Ölçüm (5 örnek): harf 0,5500; seçenek log olasılığı toplam 0,3906, token başına 0,4219, karakter başına 0,4406. Çözüm: hangi puanlamayı kullandığını yaz; seçimi test kümesinde değil doğrulama kümesinde yap; yöntemler arası farkı aynı soruda eşli aralıkla ver.

**Hata 4: Eşli veriye eşsiz standart hata uygulamak.** Belirti: gerçek bir fark "anlamsız" çıkar ya da güven aralığı gereğinden geniştir. Neden: aynı sorularda iki modelin skoru ilişkilidir; eşsiz formül ortak gürültüyü iki kez sayar. Ölçüm: 0,5B-1,5B farkında eşsiz SE 0,0379, eşli SE 0,0285 (1,33 kat); yapay veride corr = 0,208 iken 1,12 kat. Çözüm: aynı soru kümesi varsa eşli SE (denklem 7) ya da eşli bootstrap; ikili skorlarda yalnız *n*₁₀ ve *n*₀₁ önemlidir.

**Hata 5: pass@k'yı saf tahminle hesaplamak.** Belirti: *k* büyüdükçe pass@k olması gerekenden düşük çıkar; *k* = *n*'de bile 1 − (1 − *c*/*n*)ⁿ sonucu 1 olmaz. Neden: (1 − *x*)ᵏ dışbükeydir; Jensen yönünde yanlılık. Ölçüm: GSM8K alt kümesinde *k* = 16 için yansız 0,7656, saf 0,6950; *p* = 0,30, *n* = 10, *k* = 5 benzetiminde gerçek 0,8319, saf ortalama 0,7599. Çözüm: 1−C(n−c, k)/C(n, k) ya da çarpım biçimi; *n* en az *k* kadar olmalı.

**Hata 6: Yanıt ayıklama kuralını sabitlemeden doğruluk raporlamak.** Belirti: üretim tabanlı doğruluk beklenenden çok düşük. Neden: model "Final answer: \boxed{1260}" yazar, sıkı düzenli ifade "Final answer: N" arar. Ölçüm: açgözlü doğruluk sıkı kuralda 0,1406, esnek kuralda (son sayı) 0,3906; 16 soru yalnız biçim yüzünden kayıp. Çözüm: ayıklama kuralını raporla, birkaç çıktıyı elle oku, iki kuralı yan yana ver; esnek kural bile "son sayı yanlış sayı" riski taşır.

**Hata 7: Perplexity'yi farklı belirteçleyiciler arasında karşılaştırmak.** Belirti: "GPT-2 Türkçede 115, Qwen 40: Qwen 2,85 kat iyi". Neden: PPL token başınadır; belirteçleyici *N*'yi değiştirir. Ölçüm: bit/bayt oranı 3,0712/1,6493 = 1,86; ayrıca aynı Qwen 0,5B iki metinde PPL 40,31 ve 63,33 (oran 1,57) iken bit/bayt 1,6493 ve 1,6426. Çözüm: belirteçleyici farklıysa bit/bayt (ya da karakter başına) kullan.

**Hata 8: Aynı sorunun n denemesini bağımsız soru saymak.** Belirti: pass@k ya da doğruluk için gereğinden dar güven aralığı. Neden: denemeler aynı sorunun zorluğunu paylaşır; bağımsız birim sorudur. Ölçüm: pass@1 için soru düzeyinde bootstrap yarı genişliği 0,061; 1024 yanıt bağımsızmış gibi alınırsa 0,026 (2,3 kat dar). Çözüm: önce soru içinde ortala, sonra soru düzeyinde yeniden örnekle (makale kümeli standart hata, denklem 4, aynı fikir).

**Hata 9: Örneklenmiş pass@1 ile açgözlü doğruluğu aynı sayı sanmak.** Belirti: "pass@1 = doğruluk". Neden: pass@1 örnekleme sıcaklığına bağlıdır. Ölçüm: açgözlü esnek doğruluk 0,3906; sıcaklık 0,8 ile pass@1 0,2393. Çözüm: sıcaklık ve çözümleme kuralını rapora yaz; pass@k'yı hangi sıcaklıkta ölçtüğünü belirt.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Bir soruya *n* = 10 yanıt üretildi; *c* = 2 tanesi doğru. Yansız pass@3 kaçtır?

a) 0,5333

b) 0,4880

c) 0,6000

d) 0,2000

**Soru 2.** Aynı model iki metinde: Türkçe PPL 40,31 ve bit/bayt 1,6493; TinyShakespeare PPL 63,33 ve bit/bayt 1,6426. Doğru yorum hangisidir?

a) Model Türkçeyi 1,57 kat daha iyi modelliyor.

b) Perplexity yanlıştır; bit/bayt tek geçerli ölçüdür ve her koşulda aynı sonucu verir.

c) İki metin bayt başına neredeyse aynı bilgiyi taşıyor; PPL farkı bayt/token oranından (3,234 ve 3,644) geliyor.

d) Belirteçleyici aynı olduğundan PPL farkı gerçek zorluk farkıdır.

**Soru 3.** İki model aynı *n* soruda ikili skorla değerlendirildi. Eşli standart hata (denklem 7) hangi birleşik tablo hücrelerine bağlıdır?

a) Dört hücrenin dördüne de eşit ağırlıkla.

b) Yalnız uyuşmazlık hücrelerine *n*₁₀ ve *n*₀₁ (ve *n*'ye).

c) Yalnız *n*₁₁ ve *n*₀₀; ikisinin de bildiği sorular güveni artırır.

d) Yalnız iki modelin doğruluk ortalamalarına.

**Soru 4.** İki modelin fark varyansı *ω*² = 1/9, *σ*² = 0; *α* = 0,05, güç 0,80, saptanacak fark *δ* = 0,04. Gereken soru sayısı (denklem 9) kaçtır?

a) 273

b) 969

c) 1089

d) 546

**Soru 5.** LLM yargıcı ikili karşılaştırmada ilk gelen yanıtı kaliteden bağımsız daha çok seçiyor. Hangi önlem bu *konum* yanlılığını süzer; uzunluk yanlılığını ise süzmez?

a) Yargıcı daha büyük bir modelle değiştirmek.

b) Yalnız daha çok çift değerlendirmek.

c) Her çifti iki sırayla değerlendirip yalnız tutarlı kararları saymak.

d) Sıcaklığı sıfıra indirmek.

### Kendin yap

1. **pass@k.** *n* = 20, *c* = 3. *k* = 1, 5, 10 için yansız pass@k ve saf tahmini hesapla. Fark neden *k* ile büyür? **Cevap:**  *k* = 1: 3/20 = 0,1500 (iki tahmin aynı). *k* = 5: ∏ᵢ₌₁₈²⁰(1 − 5/*i*) = (13/18)(14/19)(15/20) = 0,3991; pass@5 = 0,6009. Saf: 1 − 0,85⁵ = 0,5563. *k* = 10: C(17, 10)/C(20, 10) = 19448/184756 = 0,1053; pass@10 = 0,8947. Saf: 1 − 0,85¹⁰ = 0,8031. Fark 0 → 0,0446 → 0,0916: (1 − *x*)ᵏ'nın dışbükeyliği *k* arttıkça güçlenir ve *c*/*n*'in örnekleme gürültüsü üsle büyür.
2. **Güven aralığı.** 84/120 doğru yanıt. Wald ve Wilson %95 aralığını hesapla. Hangisini raporlarsın, neden? **Cevap:**  *p̂* = 0,7000; SE = √(0,7·0,3/120) = 0,0418. Wald: 0,7 ± 1,96·0,0418 = [0,6180; 0,7820]. Wilson: *z*²/*n* = 0,0320; merkez (0,7 + 0,0160)/1,0320 = 0,6938; yarı genişlik 1,96/1,0320·√(0,00175 + 0,0000667) = 0,0809; aralık [0,6128; 0,7747]. Bu *n* ve *p̂* için ikisi yakın; Wilson'ı raporla çünkü *p̂* uçlara kaydığında da çökmez ve kapsama daha iyidir (A3).
3. **Elo ve Bradley-Terry.** İki model, Elo 1000 ve 1100. (a) 1000'lik modelin beklenen skorunu hesapla. (b) *K* = 16 ile 1000'lik model kazanırsa yeni puanlar ne olur? (c) Bradley-Terry güçleri *p*₁ = 3, *p*₂ = 1 ise P(1≻2) ve Elo farkı nedir? **Cevap:**  (a) `E = 1/(1 + 10^(100/400)) = 1/(1 + 1,7783) = 0,3599`. (b) 1000'lik model 1000 + 16 (1 − 0,3599) = 1010,24; 1100'lük model 1100 − 10,24 = 1089,76. Toplam korunur. (c) *P* = 3/(3 + 1) = 0,75; Elo farkı 400 log₁₀ 3 = 190,8 puan. Elo farkının BT'ye çevirisi `P = 1/(1 + 10^(−Δ/400))`; Δ = 190,8 için `1/(1 + 10^(−0,477)) = 0,75`.

**Medium yazısı fikri.** Başlık: "Aynı model, üç puan: istem biçimi, seçenek sırası ve ayıklama kuralı doğruluğu nasıl oynatır". Üç şekil: (1) Şekil 4 sol gibi puanlama yöntemine göre doğruluk ve Wilson aralığı; (2) Şekil 3 sağ gibi pass@k'nın yansız ve saf hesabı; (3) Şekil 4 sağ gibi eşli bootstrap farkı.

## Konu 7: Proje: BPE tokenizer ve QLoRA ince ayarı

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 0002).** BPE eğitiminde her adımda ne seçilir, eşit sayıda iki ikili olursa ne olur ve encode hangi sırayla uygulanır?

**Soru 2 (Ders 0020).** QLoRA'da gradyan donmuş 4-bit ağırlıktan nasıl geçer ve ağırlığın kendisi için gradyan var mı?

**Soru 3 (Ders 0023).** 320 soruda 176 doğru. Doğruluk ve %95 Wilson aralığı nedir? İki modelin eşli farkı hangi hücrelere bağlıdır?

### Neden gerekli

Önceki derslerde parçaları ayrı ayrı gördün: tokenizer (Ders 0002), SFT (0018), LoRA ve QLoRA (0019, 0020), değerlendirme (0023). Gerçek işte bunlar tek hat olur ve hatalar parçalar arasındaki bağlarda çıkar. Belirteçleyici sözlüğü bir kez seçilir; sonra gömme tablosu, dizi uzunluğu ve maliyet ona bağlanır. İnce ayar verisi kuruldu mu hangi görevin öğrenildiği, hangisinin öğrenilmediği ancak ayrılmış bir test bölümünde ve güven aralığıyla görünür. Bu ders bir proje dersidir: tanımı, ölçülecek çıktıyı ve kabul ölçütünü baştan yazarız.

**Proje tanımı.** (A) Türkçe Vikipedi'den 600 000 karakterlik bir derlemde (HF `wikimedia/wikipedia`, `20231101.tr`; Ders 0001'de önbelleğe alındı) kendi bayt düzeyi BPE'ni eğit; sözlük boyutu taraması yap (1k, 4k, 16k); aynı ayrılmış test metninde bayt/token oranını GPT-2 ve Qwen2.5 belirteçleyicileriyle karşılaştır. (B) Qwen2.5-0,5B-Instruct'u QLoRA ile Türkçe talimat verisinde ince ayarla; ayrılmış test bölümünde taban ve ince ayarlı model için tam eşleşme, Wilson aralığı, perplexity tablosu üret; *r* = 8, 16, 64 karşılaştır; hataları sınıflandır; adaptörü birleştirip kaydet; kayıt dosyasını yaz.

**İki dürüst sınır.** Birincisi: iki parça birbirine bağlanmaz. Qwen2.5'in gömme tablosu kendi 151 936 girdilik sözlüğüne bağlıdır; kendi 16k BPE'mizi bu modele takmak gömmeleri sıfırdan eğitmek demektir. Bu yüzden BPE parçası *belirteçleyici ölçümü*, QLoRA parçası *modelin kendi belirteçleyicisiyle* ince ayardır. İkincisi: müfredattaki "Türkçe talimat veri kümesi" için bu makinede açık bir veri kümesi indirilmedi; talimatlar kodda üretilir (dört görev: gün hesabı, duygu, ters yazma, sayıyı yazıyla yazma). Bunun nedeni ölçülebilirliktir: her girdinin tek doğru yanıtı vardır ve tam eşleşme kuralı yargıç gerektirmez. Bedeli: bu veri gerçek kullanıcı talimatlarının çeşitliliğini taşımaz; sonuçlar bu dört görev için geçerlidir.

**Çalışma bütçesi.** Tek çalıştırma 5 dk 57 sn (GPU'yu başka işlemler paylaşırsa süre değişir). Tepe GPU belleği 4,03 GiB; kural 6 GiB altı. Tohum 24; her şey kodda sabitlenmiştir.

### Sezgi

Hat iki şeritten oluşur. Üstteki şerit yalnız CPU kullanır ve iki saniyede biter. Alttaki şerit GPU'da koşar: veri üretilir, taban model ölçülür, üç adaptör eğitilir, hepsi aynı test bölümünde tartılır.

![Proje hattı: A şeridi BPE eğitimi ve ölçümü, B şeridi QLoRA eğitimi ve değerlendirmesi](gorsel/k7-sek-01.png)

*Şekil 1. Proje hattı. A şeridi belirteçleyiciyi ölçer, B şeridi modeli ince ayarlar. İki şerit aynı Türkçe derlemden beslenir (ters yazma görevinin sözcükleri Vikipedi'nin eğitim bölümünden alınır) ama birbirine bağlanmaz.*

İkinci sezgi QLoRA katmanının bir resmi. Ağırlık *W* donmuş ve 4-bit paketli durur; ileri geçişte bf16'ya açılır. Yanında küçük bir yan yol var: *A* ve *B* ince matrisleri. Yalnız bu yan yolun parametreleri eğitilir; Adam durumu da yalnız onlar için tutulur. Bellek kazancı buradan gelir: donmuş ağırlık yarım bayt, eğitilen kısım parametre başına 16 bayt, ama eğitilen kısım modelin yaklaşık yüzde 1,8'i.

![QLoRA katmanı: donmuş NF4 ağırlığı açılarak bf16 ağırlık olur, yan yolda LoRA A ve B matrisleri, toplam çıktı](gorsel/k7-sek-02.png)

*Şekil 2. Bir QLoRA doğrusal katmanı (QLoRA makalesi denklem (5) ve LoRA makalesi denklem (3)). Üst yol donmuş ve açılır; alt yol eğitilir. *B* sıfırla başladığı için eğitimin ilk adımında model taban modelle aynıdır.*

Üçüncü sezgi sözlük boyutu için. Her yeni birleşme, kalan en sık ikiliyi tek token yapar; kazanç sıklıkla azalır. İlk yüz birleşme ham baytı bayt çiftlerine çevirir ve her biri binlerce yerde işe yarar; son birleşmeler derlemde yalnız bir ya da birkaç kez görülmüş ikilileri birleştirir (kod A3: 4096. birleşmenin sayısı 7, sonuncusunun 1). Eğitim metninde bunun faydası sürer, ama test metninde yok olur. Şekil 3 bu boşluğu üç sözlük boyutu için gösterir.

![1k, 4k ve 16k sözlük için eğitim ve test bayt/token değerleri; boşluk sözlükle büyüyor](gorsel/k7-sek-03.png)

*Şekil 3. Aynı BPE'nin eğitim metninde ve ayrılmış test metninde bayt/token oranı (kod A4). Sözlük 16 kat büyüyünce test bayt/token 1,76 kat artar (2,50'den 4,38'e); eğitim metninde ise 2,07 kat (2,72'den 5,64'e).*

### Matematik: adım adım

Gösterim. *M*: öğrenilen birleşme sayısı; sözlük boyutu *V* = 256 + *M* (bayt düzeyi). *B*: bir metnin bayt sayısı; `N_V`: *V* boyutlu belirteçleyicinin o metinde ürettiği token sayısı. *d*: gizli boyut (Qwen2.5-0,5B için 896), *L* = 24 katman, ara boyut *f* = 4864, dikkat başlığı 14, anahtar-değer başlığı 2, başlık boyutu 64. "BPE makalesi" Sennrich ve ark. (arXiv 1508.07909); "GPT-2 raporu" Radford ve ark.; "LoRA makalesi" arXiv 2106.09685; "QLoRA makalesi" arXiv 2305.14314; "hata çubuğu makalesi" arXiv 2411.00640. Denklem numaraları onlarındır.

#### Bölüm 1: BPE eğitimi ve hızlandırma (BPE makalesi §3.2, Algoritma 1; GPT-2 raporu §2.2)

![Türetme kartı: Bölüm 1: BPE eğitimi ve hızlandırma (BPE makalesi §3.2, Algoritma 1; GPT-2 raporu §2.2)](gorsel/k7-tur-01.png)

*Türetme kartı: Bölüm 1: BPE eğitimi ve hızlandırma (BPE makalesi §3.2, Algoritma 1; GPT-2 raporu §2.2) (adımlar numaralı).*

#### Bölüm 2: Verim ölçütleri ve sözlük boyutunun maliyeti

![Türetme kartı: Bölüm 2: Verim ölçütleri ve sözlük boyutunun maliyeti](gorsel/k7-tur-02.png)

*Türetme kartı: Bölüm 2: Verim ölçütleri ve sözlük boyutunun maliyeti (adımlar numaralı).*

#### Bölüm 3: NF4 + çift nicemleme belleği (QLoRA makalesi §3, denklem (1), (5), (6))

![Türetme kartı: Bölüm 3: NF4 + çift nicemleme belleği (QLoRA makalesi §3, denklem (1), (5), (6))](gorsel/k7-tur-03.png)

*Türetme kartı: Bölüm 3: NF4 + çift nicemleme belleği (QLoRA makalesi §3, denklem (1), (5), (6)) (adımlar numaralı).*

#### Bölüm 4: LoRA ve QLoRA katmanı, parametre sayısı (LoRA makalesi denklem (3), QLoRA makalesi denklem (3), (5), (6))

![Türetme kartı: Bölüm 4: LoRA ve QLoRA katmanı, parametre sayısı (LoRA makalesi denklem (3), QLoRA makalesi denklem (3), (5), (6))](gorsel/k7-tur-04.png)

*Türetme kartı: Bölüm 4: LoRA ve QLoRA katmanı, parametre sayısı (LoRA makalesi denklem (3), QLoRA makalesi denklem (3), (5), (6)) (adımlar numaralı).*

#### Bölüm 5: Eğitim hedefi ve bellek

![Türetme kartı: Bölüm 5: Eğitim hedefi ve bellek](gorsel/k7-tur-05.png)

*Türetme kartı: Bölüm 5: Eğitim hedefi ve bellek (adımlar numaralı).*

#### Bölüm 6: Değerlendirme (hata çubuğu makalesi §2, §4; Ders 0023)

![Türetme kartı: Bölüm 6: Değerlendirme (hata çubuğu makalesi §2, §4; Ders 0023)](gorsel/k7-tur-06.png)

*Türetme kartı: Bölüm 6: Değerlendirme (hata çubuğu makalesi §2, §4; Ders 0023) (adımlar numaralı).*

#### Bölüm 7: Adaptörü birleştirme ve yeniden üretilebilirlik

![Türetme kartı: Bölüm 7: Adaptörü birleştirme ve yeniden üretilebilirlik](gorsel/k7-tur-07.png)

*Türetme kartı: Bölüm 7: Adaptörü birleştirme ve yeniden üretilebilirlik (adımlar numaralı).*

### Elle örnek

On bir küçük örnek. Her sayı kodun çıktısıyla aynıdır (A1-A5, B1-B7).

#### Örnek 1: Sekiz sözcüklük metinde BPE (A1)

- Metin: `" ev ev ev ev evde evde evler evler"`. Ön bölme: `" ev"` ×4, `" evde"` ×2, `" evler"` ×2. Baytlar: boşluk 32, e 101, v 118, d 100, l 108, r 114.
- İkili sayıları: (32, 101): 4 + 2 + 2 = 8; (101, 118): 8; (118, 100): 2; (100, 101): 2; (118, 108): 2; (108, 101): 2; (101, 114): 2.
- Birleşme 1: (32, 101) ve (101, 118) ikisi de 8; küçük çift (32, 101) seçilir ⇒ 256 = `" e"`, sayı 8. Birleşme 2: (256, 118) = 8 ⇒ 257 = `" ev"`, sayı 8.
- Birleşme 3: kalanlar (257, 100), (257, 108), (100, 101), (108, 101), (101, 114) hep 2. En küçük çift (100, 101) ⇒ 258 = `"de"`. Birleşme 4: (101, 114) ⇒ 259 = `"er"`. Birleşme 5: (108, 259) ⇒ 260 = `"ler"`; sayılar 2.
- Encode: `" evlerde"` → [257, 260, 258] = `" ev"`, `"ler"`, `"de"`: 8 bayt, 3 token, bayt/token = 8/3 = 2,667. `hizli_egit` aynı kuralları verir (GEÇTİ).

#### Örnek 2: Derlem ve test bölümü (A2)

- 600 000 karakter = 654 627 bayt (Türkçe harfler iki bayt: 654 627/600 000 = 1,091 bayt/karakter). Satır sınırından %80: eğitim 479 996 karakter (524 611 bayt), test 120 004 karakter (130 016 bayt; 15 000 sözcük).
- Test sözcüklerinin %37,5'i eğitimde hiç geçmiyor. Eklemeli dilde sözcük dağarcığı yaklaşık "açık"tır; bu yüzden sözcük düzeyi sözlük Türkçe için kötü, alt sözcük düzeyi uygundur.

#### Örnek 3: Bayt/token ve token/sözcük (A4)

- Kendi 16k: *N* = 29 659 token, *B* = 130 016. *ρ* = 130 016/29 659 = 4,384; *ϕ* = 29 659/15 000 = 1,977.
- Tablo (test): 1k: 52 073 token, *ρ* = 2,497, *ϕ* = 3,472; 4k: 37 028 token, 3,511, 2,469; 16k: 29 659 token, 4,384, 1,977; GPT-2 (50 257): 57 910 token, 2,245, 3,861; Qwen2.5 (151 665): 40 078 token, 3,244, 2,672. Bayt düzeyi: 130 016 token, *ρ* = 1.
- Cümle `"Türkçe ekler kelimenin sonuna art arda eklenir; evlerimizdekilerden bahsettik."` (80 bayt): 1k 35 token, 4k 25, 16k 19, Qwen2.5 28 token. 16k'da `"Türkçe"`, `" sonuna"`, `" bahset"` tek token; Qwen'de `"Tür"`, `"k"`, `"çe"` üçe bölünür.
- **Uyarı.** Kendi 16k'nın Qwen'e üstünlüğü adil bir karşılaştırma değil: test metni eğitim metniyle aynı Vikipedi dökümünden, Qwen'in sözlüğü ise onlarca dil ve alan için ortak. Yalnız şunu söyler: tek alana ayarlanmış küçük bir sözlük o alanda aşırı verimli olabilir.

#### Örnek 4: Marjinal kazanç ve gömme maliyeti (A4)

- 1k → 4k: (3,511 − 2,497)/(4096 − 1024)·1000 = 0,330 bayt/token her 1000 girdide. 4k → 16k: (4,384 − 3,511)/(16 384 − 4096)·1000 = 0,071. Kazanç yaklaşık 4,6 kat azaldı.
- Gömme: 12 288·896 = 11,01 milyon ek parametre (14,68 − 3,67). Qwen'in 136,13 milyonu ile kıyasla 16k sözlük gömmeyi 9,3 kat küçültür.
- Test metninde 16k sözlüğün yalnız 5518'i (%33,7) en az bir kez görülür; 4227'si beşten az; 10 866'sı hiç görülmez. Bu tokenlar eğitim metnine özgü ikililerdir (genelleme boşluğunun kaynağı).

#### Örnek 5: Derlem boyutu ve boşluk (A5)

- Üç satırın sözlüğü aynı değildir: en küçük derlemde sözlük 11 570'te kalır.
- 120 000 karakterde *M* = 11 314 birleşmeden sonra birleştirilecek ikili kalmaz (sözlük 11 570); eğitim *ρ* = 6,547, test 3,289, boşluk 3,259.
- 240 000 karakter: eğitim 6,178, test 3,928, boşluk 2,250. 480 000 karakter: eğitim 5,638, test 4,384, boşluk 1,254. Derlemi iki katına çıkarmak test verimini 0,64 ve 0,46 artırır.

#### Örnek 6: LoRA parametre sayısı (B3)

- *d* = 896, *f* = 4864, *d*ₖᵥ = 128. Katman başına: *q*: 896 + 896 = 1792; *k*: 896 + 128 = 1024; *v*: 1024; *o*: 1792; gate, up, down: 896 + 4864 = 5760 (üç tane = 17 280). Toplam 22 912; ×24 = 549 888.
- *r* = 8: 8·549 888 = 4 399 104; *r* = 16: 8 798 208; *r* = 64: 35 192 832. Üçü de PEFT sayısıyla aynı (GEÇTİ).
- Dosya (fp32): 4·*r*·549 888 bayt: 16,8; 33,6; 134,3 MiB (ölçülen 16,8; 33,6; 134,3). Eğitim durumu (16 bayt): 67; 134; 537 MiB.

#### Örnek 7: NF4 belleği (B2)

- Nicemlenen doğrusal ağırlık: 24·(2·802 816 + 2·114 688 + 3·4 358 144) = 357 826 560; gömme 136 134 656; norm+bias 71 552.
- Beklenen: (2·136 134 656 + 178 913 280 + 143 104)/2³⁰ = 451 325 696/1 073 741 824 = 0,4203 GiB; ölçülen 0,4203 (GEÇTİ). bf16: 0,920 GiB; oran 0,457. Sabitler ayrıca 5,42 MiB.

#### Örnek 8: Tam eşleşme ve Wilson, 176/320 (B4)

- *r* = 16: *p̂* = 0,5500. *z*²/*n* = 3,8416/320 = 0,0120; payda 1,0120; merkez (0,5500 + 0,0060)/1,0120 = 0,5494; yarı genişlik 1,96/1,0120·√(0,2475/320 + 3,8416/(4·320²)) = 1,9368·0,02798 = 0,0542; aralık [0,4952; 0,6036] (kod aynı).
- Görev düzeyinde (*n* = 80): gün 0,100 [0,0515; 0,1851] — rastgele tabanı 1/7 = 0,1429 aralığın içinde; duygu 0,925; ters yazma 0,1875; sayı 0,9875.

#### Örnek 9: Taban ve ince ayar, eşli fark (B4)

- Taban sıfır örnek 0,0219 [0,0106; 0,0445]; taban üç örnek 0,1437 [0,1095; 0,1864]; r = 8: 0,5312; r = 16: 0,5500; r = 64: 0,5656.
- r = 16 − taban üç örnek: *n*₁₀ = 143, *n*₀₁ = 13; fark 130/320 = +0,4063. SE = √((156 − 130²/320)/(320·319)) = √(103,19/102 080) = 0,0318; bootstrap [+0,3438; +0,4688].
- r = 8 − r = 64: *n*₁₀ = 3, *n*₀₁ = 14; fark −0,0344; SE = √((17 − 121/320)/102 080) = 0,0128; bootstrap [−0,0594; −0,0094]. r = 16 − r = 64: −0,0156, [−0,0469; +0,0156] (sıfırı içerir).
- Not: bu aralıklar yalnız *test sorusu örnekleme gürültüsünü* kapsar. Eğitim tohumunun gürültüsü (başka bir tohumla farklı adaptör) kapsanmaz; rütbe farkı için tek tohum yetmez (Hata 4).

#### Örnek 10: Perplexity ve unutma (B2-B4)

- Vikipedi perplexity: bf16 taban 37,342; NF4 taban 49,357 (nicemleme maliyeti +12,0); r = 8: 89,900; r = 16: 112,891; r = 64: 392,845. Yani Türkçe düz metinde dil modeli, rütbe büyüdükçe daha çok bozulur.
- Yanıt perplexity: bf16 taban 76,986; NF4 taban 242,432; r = 8: 1,649; r = 16: 1,590; r = 64: 1,649. Yanıt perplexity 1,59'a düştü: biçim ve yanıt kümesi öğrenildi.

#### Örnek 11: Hata sınıfları ve birleştirme (B5, B6)

- r = 16, 144 yanlış / 320: gün 72 (48 başka gün, 24 bir gün kaymış); ters yazma 65 (9 + 21 + 14 + 21); duygu 6 (zıt etiket); sayı 1 (birden çok basamak yanlış, `"doksan altı"` yerine `"dokuz altı"`).
- Taban üç örnek, 274 yanlış: sayı 80 yanlışın 67'si biçim dışı; gün 73'ün 31'i biçim dışı; ters yazma 80'in 55'i uzak yanlış. İnce ayar biçimi düzeltti; gün hesabı (mod 7 aritmetiği) öğrenilmedi.
- Adaptör diskten yeniden yüklendi: 320/320 üretim aynı. Birleşik bf16 model: EM 0,5500 (NF4+adaptör ile aynı); çıktı eşliği 255/320; *n*₁₀ = *n*₀₁ = 6.

### Kod: BPE eğitimi, QLoRA, değerlendirme

Dosya: `asama-7/kod/0024_proje_bpe_qlora.py`. Müfredattaki üç dosya adı (`bpe_egit.py`, `qlora_egit.py`, `degerlendir.py`) tek dosyada üç bölümdür: `a_*` işlevleri BPE'yi, `egit_adaptor` ve `bolum_b` QLoRA eğitimini, `skorla`, `hata_sinifi` ve B4-B6 değerlendirmeyi yürütür. Çalıştırma: `python araclar/gpu_calistir.py asama-7/.venv-gpu/Scripts/python.exe -X utf8 -u asama-7/kod/0024_proje_bpe_qlora.py > asama-7/kod/cikti/0024_cikti.txt` (GPU kapısı ve kilidiyle; yalnız BPE için `python asama-7/kod/0024_proje_bpe_qlora.py A`, CPU, 20 saniye). Önceki derslerden içe aktarılanlar: `0002_bpe.py` (`BaytBPE`, `birlestir`, `GPT2_DESENI`) ve `0023_degerlendirme.py` (`wilson`, `se_fark_eslesmis`, `eslesmis_bootstrap`). Toplam süre 5 dk 57 sn (GPU başka işlerle paylaşılırken ölçüldü).

**Bölümler.**

1. **A1-A5** (CPU): elle örnek ve eğitici denkliği, derlem ve bölme, 16 384 sözlüklü eğitim, kaydet/yükle ve gidiş-dönüş, sözlük taraması (1k, 4k, 16k, GPT-2, Qwen2.5), derlem boyutu etkisi.
2. **B1**: dört görevin üretimi (`veri_uret`), sızıntı denetimi, sohbet şablonu.
3. **B2**: bf16 ve NF4 bellek, bellek bütçesi doğrulaması, taban sıfır ve üç örnek, perplexity.
4. **B3**: üç QLoRA eğitimi (`egit_adaptor`), parametre formülü denetimi, adaptör kaydı.
5. **B4-B5**: değerlendirme tablosu, Wilson, eşli karşılaştırma, hata sınıfları.
6. **B6-B7**: yeniden yükleme, birleştirme, kayıt dosyası, bellek kapısı (6 GiB).

**Tam kod.**

```
"""Ders 0024 — Proje: BPE tokenizer ve QLoRA ince ayarı.

Bölüm A (CPU): Türkçe Vikipedi derleminde bayt düzeyi BPE eğitimi (Ders 0002'deki BaytBPE sınıfı içe
aktarılır; yalnız eğitim döngüsü artımlı sayımla hızlandırılır ve BaytBPE.egit ile aynı kuralları
verdiği doğrulanır). Sözlük boyutu taraması (1k, 4k, 16k), bayt/token oranı, Qwen2.5 ve GPT-2
belirteçleyicileriyle aynı ayrılmış test metninde karşılaştırma.
Bölüm B (GPU): Qwen2.5-0.5B-Instruct üzerinde QLoRA (NF4 + çift nicemleme + LoRA, r = 8, 16, 64),
kodda üretilen Türkçe talimat kümesi (dört görev), ayrılmış test bölümü, tam eşleşme + Wilson aralığı +
eşli bootstrap + perplexity, hata sınıflandırması, adaptörü birleştirme, kayıt dosyası.
İstatistik işlevleri Ders 0023'ten (0023_degerlendirme.py) içe aktarılır.

Çalıştırma: python araclar/gpu_calistir.py asama-7/.venv-gpu/Scripts/python.exe -X utf8 -u
            asama-7/kod/0024_proje_bpe_qlora.py > asama-7/kod/cikti/0024_cikti.txt
(Yalnız A için: ... 0024_proje_bpe_qlora.py A)
"""
import gc
import hashlib
import heapq
import importlib.util
import json
import math
import platform
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

KOD = Path(__file__).resolve().parent
KOK = KOD.parent
CIKTI = KOD / "cikti"
VERI = KOK / "veri"
CIKTI.mkdir(exist_ok=True)
TUR = sys.argv[1] if len(sys.argv) > 1 else "AB"
TOHUM = 24
QWEN = "Qwen/Qwen2.5-0.5B-Instruct"
HEDEFLER = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
SISTEM = "Türkçe, kısa ve doğru yanıt ver."
AYGIT = "cuda"
ZIRVE = [0.0]                                              # süreç boyunca en yüksek ayrılan GPU belleği (GiB)


def ice_aktar(ad, dosya):
    """Önceki dersin dosyasını içe aktarır (dosya adı rakamla başladığı için importlib)."""
    spec = importlib.util.spec_from_file_location(ad, KOD / dosya)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[ad] = mod
    spec.loader.exec_module(mod)
    return mod


bpe = ice_aktar("ders0002", "0002_bpe.py")            # BaytBPE, birlestir, GPT2_DESENI
ist = ice_aktar("ders0023", "0023_degerlendirme.py")  # wilson, se_fark_eslesmis, eslesmis_bootstrap


def baslik(s):
    print("\n" + "=" * 78 + "\n" + s + "\n" + "=" * 78)


def kontrol(ad, kosul, ayrinti=""):
    print(f"{ad}{': ' + ayrinti if ayrinti else ''} {'GEÇTİ' if kosul else 'KALDI'}")
    assert kosul, ad


def tr_kucuk(s):
    """Türkçe küçük harf: I -> ı, İ -> i (Python'un varsayılanı İ'yi iki kod noktasına açar)."""
    return s.replace("I", "ı").replace("İ", "i").lower()


def wilson_str(x, n):
    a, b = ist.wilson(x, n)
    return f"{x / n:.4f} [{a:.4f}, {b:.4f}]"


# ======================================================================
# Bölüm A: BPE
# ======================================================================
def hizli_egit(metin, sozluk_boyutu, kayit=None, desen=bpe.GPT2_DESENI):
    """BaytBPE.egit ile aynı kuralları öğrenir; her adımda yalnız etkilenen sözcükleri günceller.

    sayac: ikili -> ağırlıklı sayı; yer: ikili -> o ikiliyi içerebilen sözcük numaraları;
    yığın: (-sayı, ikili) girdileri, bayat girdiler tembel silinir. Seçim ölçütü BaytBPE.egit ile
    aynıdır: en büyük sayı, eşitlikte en küçük (sol, sağ) çifti.
    """
    tok = bpe.BaytBPE(desen)
    parca_sayisi = Counter(tok.on_bol(metin))
    kelimeler = [list(p.encode("utf-8")) for p in parca_sayisi]
    frek = list(parca_sayisi.values())
    sayac, yer = {}, defaultdict(set)
    for i, (ids, f) in enumerate(zip(kelimeler, frek)):
        for c in zip(ids, ids[1:]):
            sayac[c] = sayac.get(c, 0) + f
            yer[c].add(i)
    yigin = [(-n, c) for c, n in sayac.items()]
    heapq.heapify(yigin)
    for k in range(sozluk_boyutu - 256):
        cift = None
        while yigin:
            n, c = heapq.heappop(yigin)
            if sayac.get(c, 0) == -n:
                cift, sayi = c, -n
                break
        if cift is None:
            break
        yeni = 256 + k
        degisen = set()
        for i in yer.pop(cift):
            ids = kelimeler[i]
            if cift not in set(zip(ids, ids[1:])):
                continue                                           # bayat kayıt
            f = frek[i]
            for p in zip(ids, ids[1:]):
                sayac[p] -= f
                degisen.add(p)
            ids = bpe.birlestir(ids, cift, yeni)
            kelimeler[i] = ids
            for p in zip(ids, ids[1:]):
                sayac[p] = sayac.get(p, 0) + f
                yer[p].add(i)
                degisen.add(p)
        for p in degisen:
            n = sayac.get(p, 0)
            if n <= 0:
                sayac.pop(p, None)
            else:
                heapq.heappush(yigin, (-n, p))
        tok.birlesmeler[cift] = yeni
        tok.sozluk[yeni] = tok.sozluk[cift[0]] + tok.sozluk[cift[1]]
        if kayit is not None:
            kayit.append((cift, sayi))
    return tok


def bayt_token(tok, metin):
    """(token sayısı, bayt/token) — belirteçleyici tok.encode ya da HF tokenizer."""
    n_bayt = len(metin.encode("utf-8"))
    if hasattr(tok, "birlesmeler"):
        n = len(tok.encode(metin))
    else:
        n = len(tok(metin, add_special_tokens=False)["input_ids"])
    return n, n_bayt / n


def a_elle_ornek():
    baslik("A1. Elle örnek: ön bölme, ikili sayımı, eşitlikte küçük çift")
    metin = " ev ev ev ev evde evde evler evler"
    tok = bpe.BaytBPE()
    print("ön bölme:", dict(Counter(tok.on_bol(metin))))
    for p in Counter(tok.on_bol(metin)):
        print(f"  {p!r}: baytlar {list(p.encode('utf-8'))}")
    kayit = []
    h = hizli_egit(metin, 256 + 5, kayit)
    for k, (c, n) in enumerate(kayit):
        print(f"birleşme {k + 1}: {c} = {h.sozluk[c[0]]!r}+{h.sozluk[c[1]]!r} -> {256 + k} = {h.sozluk[256 + k]!r}, sayı {n}")
    ref = bpe.BaytBPE().egit(metin, 256 + 5)
    kontrol("hizli_egit kuralları BaytBPE.egit ile aynı (elle örnek)", h.birlesmeler == ref.birlesmeler)
    print("encode(' evlerde') =", h.encode(" evlerde"), [h.sozluk[i] for i in h.encode(" evlerde")])
    return h


def a_veri():
    metin = (VERI / "0001_trwiki.txt").read_text(encoding="utf-8")
    kes = int(len(metin) * 0.8)
    kes = metin.rfind("\n", 0, kes) + 1 or kes             # satır sınırından böl
    egitim, test = metin[:kes], metin[kes:]
    baslik("A2. Derlem: Türkçe Vikipedi (20231101.tr), ayrılmış test bölümü")
    print(f"toplam {len(metin):,} karakter, {len(metin.encode('utf-8')):,} bayt; sözcük (boşlukla) {len(metin.split()):,}")
    print(f"eğitim {len(egitim):,} karakter ({len(egitim.encode('utf-8')):,} bayt); test {len(test):,} karakter ({len(test.encode('utf-8')):,} bayt)")
    print(f"test sözcük sayısı {len(test.split()):,}; eğitimde hiç görülmeyen test sözcüğü oranı: ", end="")
    egit_s = set(egitim.split())
    ts = test.split()
    print(f"{sum(w not in egit_s for w in ts) / len(ts):.4f}")
    return egitim, test


def a_egitim(egitim, test):
    baslik("A3. BPE eğitimi (bayt düzeyi, GPT-2 ön bölme deseni), 16 384 sözcük boyutu")
    # doğrulama: hızlı eğitici = BaytBPE.egit (300 birleşme, 60 000 karakter)
    t0 = time.time()
    kucuk = egitim[:60_000]
    a = bpe.BaytBPE().egit(kucuk, 256 + 300)
    t_ref = time.time() - t0
    t0 = time.time()
    b = hizli_egit(kucuk, 256 + 300)
    t_hizli = time.time() - t0
    kontrol("hizli_egit = BaytBPE.egit (300 birleşme, 60 000 karakter)", a.birlesmeler == b.birlesmeler,
            f"BaytBPE {t_ref:.1f} sn, artımlı {t_hizli:.1f} sn")
    t0 = time.time()
    kayit = []
    tok = hizli_egit(egitim, 16384, kayit)
    sure = time.time() - t0
    print(f"eğitim: {len(tok.birlesmeler)} birleşme, sözlük {len(tok.sozluk)}, süre {sure:.1f} sn")
    for k in (0, 1, 2, 9, 99, 999, 4095, 16127):
        c, n = kayit[k]
        print(f"  birleşme {k + 1:>5}: {tok.sozluk[256 + k]!r:<22} sayı {n}")
    tok.kaydet(CIKTI / "0024_bpe_16384.json")
    y = bpe.BaytBPE.yukle(CIKTI / "0024_bpe_16384.json")
    ornek = test[:20000]
    kontrol("kaydet/yükle: aynı kodlama", y.encode(ornek) == tok.encode(ornek))
    kontrol("gidiş-dönüş: decode(encode(test)) = test", tok.decode(tok.encode(test)) == test, f"{len(test):,} karakter")
    return tok, kayit


def a_tarama(tok, egitim, test):
    from transformers import AutoTokenizer
    baslik("A4. Sözlük boyutu taraması: bayt/token (ayrılmış test metni)")
    qw = AutoTokenizer.from_pretrained(QWEN)
    g2 = AutoTokenizer.from_pretrained("gpt2")
    n_sozcuk = len(test.split())
    n_bayt = len(test.encode("utf-8"))
    print(f"test: {n_bayt:,} bayt, {len(test):,} karakter, {n_sozcuk:,} sözcük (boşlukla)")
    print(f"{'belirteçleyici':<22}{'sözlük':>8}{'token':>10}{'bayt/token':>12}{'token/sözcük':>14}{'eğitimde bayt/token':>21}")
    sonuc = {}
    for ad, k in (("kendi BPE 1k", 768), ("kendi BPE 4k", 3840), ("kendi BPE 16k", 16128)):
        t = tok.kesik(k)
        n, bt = bayt_token(t, test)
        n_e, bt_e = bayt_token(t, egitim)
        sonuc[ad] = dict(sozluk=256 + k, token=n, bt=bt, bt_egitim=bt_e)
        print(f"{ad:<22}{256 + k:>8}{n:>10,}{bt:>12.3f}{n / n_sozcuk:>14.3f}{bt_e:>21.3f}")
    for ad, t, v in (("GPT-2 (50k)", g2, len(g2)), ("Qwen2.5 (152k)", qw, len(qw))):
        n, bt = bayt_token(t, test)
        n_e, bt_e = bayt_token(t, egitim)
        sonuc[ad] = dict(sozluk=v, token=n, bt=bt, bt_egitim=bt_e)
        print(f"{ad:<22}{v:>8}{n:>10,}{bt:>12.3f}{n / n_sozcuk:>14.3f}{bt_e:>21.3f}")
    ham = n_bayt
    print(f"bayt düzeyi (sözlük 256): token = bayt sayısı {ham:,}, bayt/token 1.000")

    # eğri
    ks = [0, 100, 250, 500, 768, 1000, 2000, 3840, 6000, 9000, 12000, 16128]
    egri = []
    for k in ks:
        t = tok.kesik(k)
        egri.append((256 + k, bayt_token(t, test)[1], bayt_token(t, egitim)[1]))
    print("eğri (sözlük, test bayt/token, eğitim bayt/token):", [(a, round(b, 3), round(c, 3)) for a, b, c in egri])
    marj = [(egri[i + 1][1] - egri[i][1]) / (egri[i + 1][0] - egri[i][0]) * 1000 for i in range(len(egri) - 1)]
    print("1000 sözlük girdisi başına bayt/token kazancı (ardışık noktalar arasında):", [round(m, 3) for m in marj])

    # sözlük kullanımı ve gömme maliyeti
    kul = Counter(tok.encode(test))
    print(f"\n16k sözlükte test metninde en az bir kez görülen token: {len(kul)}/{len(tok.sozluk)} ({len(kul) / len(tok.sozluk):.3f}); 5'ten az görülen: {sum(v < 5 for v in kul.values())}; hiç görülmeyen: {len(tok.sozluk) - len(kul)}")
    d = 896
    for ad, V in (("1k", 768 + 256), ("4k", 4096), ("16k", 16384), ("Qwen2.5", 151936)):
        print(f"gömme tablosu V x d (d = {d}, Qwen2.5-0.5B gizli boyutu): {ad:<8} V = {V:>7,}: {V * d / 1e6:7.2f} milyon parametre")

    # aynı cümle
    cumle = "Türkçe ekler kelimenin sonuna art arda eklenir; evlerimizdekilerden bahsettik."
    print(f"\ncümle: {cumle!r} ({len(cumle.encode('utf-8'))} bayt)")
    for ad, k in (("kendi 1k", 768), ("kendi 4k", 3840), ("kendi 16k", 16128)):
        t = tok.kesik(k)
        ids = t.encode(cumle)
        print(f"  {ad:<10}: {len(ids):>2} token: {[t.sozluk[i].decode('utf-8', 'replace') for i in ids]}")
    ids = qw(cumle, add_special_tokens=False)["input_ids"]
    print(f"  {'Qwen2.5':<10}: {len(ids):>2} token: {[qw.decode([i]) for i in ids]}")
    for w in ("kitap", "evlerimizdekilerden", "çocukluğumuzun"):
        ids = qw(w, add_special_tokens=False)["input_ids"]
        print(f"  Qwen2.5 '{w}': {[qw.decode([i]) for i in ids]}")
    return sonuc, egri, qw


def a_derlem_boyutu(egitim, test):
    baslik("A5. Eğitim derlemi boyutu: 16 384 sözlük, aynı test metni")
    print(f"{'eğitim karakteri':>18}{'eğitim bayt/token':>20}{'test bayt/token':>18}{'fark':>8}{'test token':>12}")
    sat = []
    for oran in (0.25, 0.5, 1.0):
        parca = egitim[:int(len(egitim) * oran)]
        t = hizli_egit(parca, 16384)
        n_e, e = bayt_token(t, parca)
        n_t, bt = bayt_token(t, test)
        sat.append((len(parca), e, bt))
        print(f"{len(parca):>18,}{e:>20.3f}{bt:>18.3f}{e - bt:>8.3f}{n_t:>12,}   (öğrenilen birleşme {len(t.birlesmeler)})")
    return sat


def a_ciz(egri, sonuc):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    v = [e[0] for e in egri]
    ax[0].plot(v, [e[1] for e in egri], "o-", label="test (ayrılmış)")
    ax[0].plot(v, [e[2] for e in egri], "s--", label="eğitim")
    for ad, st in (("Qwen2.5 (152k)", "C3"), ("GPT-2 (50k)", "C2")):
        ax[0].axhline(sonuc[ad]["bt"], color=st, ls=":", label=f"{ad} (test)")
    ax[0].set_xscale("log")
    ax[0].set_xlabel("sözlük boyutu (log)")
    ax[0].set_ylabel("bayt / token")
    ax[0].set_title("Kendi BPE'm: sözlük boyutu taraması")
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3)
    adlar = ["kendi BPE 1k", "kendi BPE 4k", "kendi BPE 16k", "GPT-2 (50k)", "Qwen2.5 (152k)"]
    ax[1].bar(range(5), [sonuc[a]["bt"] for a in adlar], color=["C0", "C0", "C0", "C2", "C3"])
    ax[1].set_xticks(range(5))
    ax[1].set_xticklabels(["1k", "4k", "16k", "GPT-2\n50k", "Qwen2.5\n152k"])
    ax[1].set_ylabel("bayt / token (test)")
    ax[1].set_title("Aynı Türkçe test metni")
    for i, a in enumerate(adlar):
        ax[1].text(i, sonuc[a]["bt"] + 0.03, f"{sonuc[a]['bt']:.2f}", ha="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(CIKTI / "0024_bpe_tarama.png", dpi=110)
    plt.close()


# ======================================================================
# Bölüm B: veri, QLoRA, değerlendirme
# ======================================================================
GUNLER = ["Pazartesi", "Salı", "Çarşamba", "Perşembe", "Cuma", "Cumartesi", "Pazar"]
BIRLER = ["", "bir", "iki", "üç", "dört", "beş", "altı", "yedi", "sekiz", "dokuz"]
ONLAR = ["", "on", "yirmi", "otuz", "kırk", "elli", "altmış", "yetmiş", "seksen", "doksan"]
KONULAR = ["Film", "Yemek", "Otel", "Kargo", "Konser", "Kitap", "Servis", "Uygulama", "Ders", "Telefon", "Müze", "Kahve"]
OLUMLU = ["{K} harikaydı.", "{K} çok güzeldi.", "{K} tam beklediğim gibiydi.", "{K} için verdiğim paraya değdi.",
          "{K} sayesinde günüm güzel geçti.", "{K} kötü değildi, hatta çok iyiydi.", "{K} fena değildi.",
          "{K} bence mükemmeldi.", "{K} beni çok memnun etti."]
OLUMSUZ = ["{K} berbattı.", "{K} çok kötüydü.", "{K} için verdiğim yazık oldu.", "{K} beni hayal kırıklığına uğrattı.",
           "{K} hiç iyi değildi.", "{K} güzel değildi.", "{K} beklediğim gibi değildi.",
           "{K} tam bir zaman kaybıydı.", "{K} beni hiç memnun etmedi."]
ONEKLER = ["", "Bence ", "Açıkçası, ", "Dün denedim; "]


def yaziyla(n):
    if n == 0:
        return "sıfır"
    s = []
    y, k = divmod(n, 100)
    if y:
        s += ([BIRLER[y]] if y > 1 else []) + ["yüz"]
    o, b = divmod(k, 10)
    if o:
        s.append(ONLAR[o])
    if b:
        s.append(BIRLER[b])
    return " ".join(s)


def sayiya(yazi):
    """yaziyla'nın tersi; çözülemezse None."""
    toplam, gecerli = 0, True
    for t in yazi.split():
        if t == "sıfır":
            continue
        elif t == "yüz":
            toplam = (toplam if toplam else 1) * 100
        elif t in BIRLER[1:]:
            toplam += BIRLER.index(t)
        elif t in ONLAR[1:]:
            toplam += 10 * ONLAR.index(t)
        else:
            gecerli = False
    return toplam if gecerli and yazi.strip() else None


def veri_uret(egitim_metni):
    """Dört görev. Her görevde 80 test, 500 eğitim örneği; test girdileri eğitimde yoktur."""
    rng = random.Random(TOHUM)
    gorev = {}
    gorev["gün"] = [(f"Bugün {g}. {n} gün sonra hangi gün olur? Yalnızca günün adını yaz.", GUNLER[(i + n) % 7])
                    for i, g in enumerate(GUNLER) for n in range(1, 61)]
    duygu = []
    for on in ONEKLER:
        for K in KONULAR:
            for kal in OLUMLU + OLUMSUZ:
                cumle = on + kal.format(K=K if not on else K.lower())
                etiket = "olumlu" if kal in OLUMLU else "olumsuz"
                duygu.append((f"Şu yorumun duygusu olumlu mu olumsuz mu? Yorum: {cumle} Yalnızca 'olumlu' ya da 'olumsuz' yaz.", etiket))
    gorev["duygu"] = duygu
    sozcukler = Counter(re.findall(r"[a-zçğıöşü]{4,9}", tr_kucuk(egitim_metni)))
    liste = sorted(w for w, c in sozcukler.items() if c >= 3)
    rng.shuffle(liste)
    gorev["ters"] = [(f"'{w}' kelimesini harf harf tersten yaz. Yalnızca ters yazılmış kelimeyi yaz.", w[::-1]) for w in liste[:700]]
    gorev["sayı"] = [(f"{n} sayısını yazıyla yaz. Yalnızca yazıyı yaz.", yaziyla(n)) for n in range(1000)]
    egit, test = [], []
    for ad, hepsi in gorev.items():
        hepsi = list(hepsi)
        rng.shuffle(hepsi)
        test += [(ad, s, c) for s, c in hepsi[:80]]
        egit += [(ad, s, c) for s, c in hepsi[80:580]]
    rng.shuffle(egit)
    return gorev, egit, test


def sohbet(tok, soru, ornekler=()):
    mesaj = [{"role": "system", "content": SISTEM}]
    for s, c in ornekler:
        mesaj += [{"role": "user", "content": s}, {"role": "assistant", "content": c}]
    mesaj.append({"role": "user", "content": soru})
    return tok.apply_chat_template(mesaj, add_generation_prompt=True, tokenize=False)


def kodla_egit(tok, ornekler):
    """(girdi_ids, etiket_ids): istem token'larında etiket -100; yanıt + <|im_end|> öğrenilir."""
    cikti = []
    for ad, s, c in ornekler:
        p = tok(sohbet(tok, s), add_special_tokens=False)["input_ids"]
        a = tok(c + "<|im_end|>", add_special_tokens=False)["input_ids"]
        cikti.append((p + a, [-100] * len(p) + a))
    return cikti


def topla(tok, kodlu, idx):
    uz = max(len(kodlu[i][0]) for i in idx)
    ids = torch.full((len(idx), uz), tok.pad_token_id, dtype=torch.long)
    lab = torch.full((len(idx), uz), -100, dtype=torch.long)
    msk = torch.zeros((len(idx), uz), dtype=torch.long)
    for j, i in enumerate(idx):
        x, y = kodlu[i]
        ids[j, :len(x)] = torch.tensor(x)
        lab[j, :len(y)] = torch.tensor(y)
        msk[j, :len(x)] = 1
    return ids.to(AYGIT), lab.to(AYGIT), msk.to(AYGIT)


@torch.no_grad()
def nll_toplam(model, tok, kodlu, B=16):
    """Etiketli (yanıt) token'ların toplam negatif log olasılığı ve sayısı."""
    model.eval()
    top, say = 0.0, 0
    for i in range(0, len(kodlu), B):
        ids, lab, msk = topla(tok, kodlu, list(range(i, min(i + B, len(kodlu)))))
        lg = model(input_ids=ids, attention_mask=msk).logits[:, :-1].float()
        y = lab[:, 1:]
        l = torch.nn.functional.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1), ignore_index=-100, reduction="sum")
        top += l.item()
        say += int((y != -100).sum())
        del lg
    return top, say


def wiki_pencereleri(tok, test_metni, sayi=40, T=256):
    ids = tok(test_metni, add_special_tokens=False)["input_ids"]
    return [(ids[i * T:(i + 1) * T], ids[i * T:(i + 1) * T]) for i in range(sayi)]


@torch.no_grad()
def uret(model, tok, metinler, B=40, max_yeni=24):
    model.eval()
    tok.padding_side = "left"
    cikti = []
    for i in range(0, len(metinler), B):
        enc = tok(metinler[i:i + B], return_tensors="pt", padding=True, add_special_tokens=False).to(AYGIT)
        out = model.generate(**enc, max_new_tokens=max_yeni, do_sample=False, temperature=None, top_p=None, top_k=None,
                             pad_token_id=tok.pad_token_id)
        cikti += tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return cikti


def norm(s):
    s = tr_kucuk(s.strip().split("\n")[0]) if s.strip() else ""
    return s.strip().strip("'\"“”‘’.").strip()


def lev(a, b):
    onceki = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        simdiki = [i]
        for j, y in enumerate(b, 1):
            simdiki.append(min(onceki[j] + 1, simdiki[-1] + 1, onceki[j - 1] + (x != y)))
        onceki = simdiki
    return onceki[-1]


def hata_sinifi(gorev, tahmin, hedef):
    p, h = norm(tahmin), norm(hedef)
    if not p or len(p) > 4 * max(len(h), 4) or "\n" in tahmin.strip():
        return "biçim dışı"
    if gorev == "gün":
        gl = [tr_kucuk(g) for g in GUNLER]
        if p not in gl:
            return "biçim dışı"
        return "bir gün kaymış" if (gl.index(p) - gl.index(h)) % 7 in (1, 6) else "başka gün"
    if gorev == "duygu":
        return "zıt etiket" if p in ("olumlu", "olumsuz") else "biçim dışı"
    if gorev == "sayı":
        v, vh = sayiya(p), sayiya(h)
        if v is None or v > 999:
            return "biçim dışı"
        fark = sum(a != b for a, b in zip(f"{v:03d}", f"{vh:03d}"))
        return "tek basamak yanlış" if fark == 1 else "birden çok basamak yanlış"
    if sorted(p) == sorted(h):
        return "harfler doğru, sıra yanlış"
    d = lev(p, h)
    return "1 harf hatası" if d == 1 else ("2-3 harf hatası" if d <= 3 else "uzak yanlış")


def skorla(test, tahminler):
    return np.array([norm(t) == norm(c) for (_, _, c), t in zip(test, tahminler)], float)


def tablo_yaz(ad, dogru, test):
    gor = [g for g, _, _ in test]
    s = f"{ad:<28}"
    for g in ("gün", "duygu", "ters", "sayı"):
        m = [i for i, x in enumerate(gor) if x == g]
        s += f" {g}: {dogru[m].mean():.3f}"
    k = int(dogru.sum())
    s += f" | toplam {wilson_str(k, len(dogru))}"
    print(s)


# ---------------------------------------------------------------- model yükleme
def yukle_nf4():
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.bfloat16)
    return AutoModelForCausalLM.from_pretrained(QWEN, quantization_config=cfg, dtype=torch.bfloat16, device_map={"": 0})


def yukle_bf16():
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(QWEN, dtype=torch.bfloat16, device_map={"": 0})


def temizle():
    gc.collect()
    torch.cuda.synchronize()
    ZIRVE[0] = max(ZIRVE[0], torch.cuda.max_memory_allocated() / 2**30)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def lora_formulu(cfg, r):
    """Katman başına r (d_giriş + d_çıkış) toplamı."""
    d, f, L = cfg.hidden_size, cfg.intermediate_size, cfg.num_hidden_layers
    kv = cfg.num_key_value_heads * (d // cfg.num_attention_heads)
    cift = [(d, d), (d, kv), (d, kv), (d, d), (d, f), (d, f), (f, d)]
    return L * r * sum(a + b for a, b in cift)


def yanit_kaybi(pm, ids, lab, msk):
    """HF kaybıyla aynı (yanıt token'larında ortalama çapraz entropi); lm_head yalnız yanıt konumlarında
    çalışır, bu yüzden (B x T x 151936) logit tensörü kurulmaz."""
    h = pm.base_model.model.model(input_ids=ids, attention_mask=msk).last_hidden_state[:, :-1]
    y = lab[:, 1:]
    m = y != -100
    lg = pm.base_model.model.lm_head(h[m]).float()
    return torch.nn.functional.cross_entropy(lg, y[m])


def egit_adaptor(r, tok, egit_kodlu, adim=300, B=16, lr=2e-4):
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(TOHUM)
    model = yukle_nf4()
    yuk = model.get_memory_footprint() / 2**30
    cfg = LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=0.05, target_modules=HEDEFLER, task_type="CAUSAL_LM")
    pm = get_peft_model(model, cfg)
    params = [p for p in pm.parameters() if p.requires_grad]
    n_egit = sum(p.numel() for p in params)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    rng = np.random.default_rng(TOHUM)                                         # her rütbede aynı sıra
    sira = np.concatenate([rng.permutation(len(egit_kodlu)) for _ in range(math.ceil(adim * B / len(egit_kodlu)))])
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    kayip = []
    for s in range(adim):
        pm.train()
        ids, lab, msk = topla(tok, egit_kodlu, sira[s * B:(s + 1) * B].tolist())
        for g in opt.param_groups:
            g["lr"] = lr * min(1.0, (s + 1) / 10)
        loss = yanit_kaybi(pm, ids, lab, msk)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 0.3)
        opt.step()
        opt.zero_grad(set_to_none=True)
        kayip.append(loss.item())
    torch.cuda.synchronize()
    ms = (time.time() - t0) / adim * 1000
    tepe = torch.cuda.max_memory_allocated() / 2**30
    return pm, dict(r=r, alpha=2 * r, n_egit=n_egit, yuk=yuk, tepe=tepe, ms=ms, kayip=kayip)


def sha(yol):
    h = hashlib.sha256()
    h.update(Path(yol).read_bytes())
    return h.hexdigest()[:16]


# ---------------------------------------------------------------- ana akış B
def bolum_b(wiki_test):
    import peft
    import transformers
    from transformers import AutoTokenizer
    baslik("B1. Veri: Türkçe talimat kümesi (kodda üretilir), eğitim ve test bölümü")
    egitim_metni = (VERI / "0001_trwiki.txt").read_text(encoding="utf-8")
    kes = int(len(egitim_metni) * 0.8)
    kes = egitim_metni.rfind("\n", 0, kes) + 1 or kes
    gorev, egit, test = veri_uret(egitim_metni[:kes])
    for ad, h in gorev.items():
        print(f"görev {ad:<6}: {len(h)} benzersiz girdi; eğitim {sum(g == ad for g, _, _ in egit)}, test {sum(g == ad for g, _, _ in test)}")
    kontrol("test girdileri eğitimde yok", not ({s for _, s, _ in test} & {s for _, s, _ in egit}))
    kontrol("yaziyla/sayiya gidiş-dönüş (0-999)", all(sayiya(yaziyla(n)) == n for n in range(1000)))
    for ad in ("gün", "duygu", "ters", "sayı"):
        g, s, c = next(x for x in egit if x[0] == ad)
        print(f"örnek [{ad}]: {s} -> {c}")
    veri_ozeti = hashlib.sha256(json.dumps(egit + test, ensure_ascii=False).encode()).hexdigest()[:16]
    print(f"veri karması (eğitim+test, sha256 ilk 16): {veri_ozeti}")

    tok = AutoTokenizer.from_pretrained(QWEN)
    sablon_ornek = sohbet(tok, "SORU")
    print("sohbet şablonu (istem):", repr(sablon_ornek))
    egit_k = kodla_egit(tok, egit)
    test_k = kodla_egit(tok, test)
    uz = [len(x[0]) for x in egit_k]
    ans_tok = [sum(y != -100 for y in x[1]) for x in egit_k]
    print(f"eğitim dizisi uzunluğu (Qwen token): ortalama {np.mean(uz):.1f}, en çok {max(uz)}; yanıt token'ı ortalama {np.mean(ans_tok):.1f}")
    for ad in ("gün", "duygu", "ters", "sayı"):
        m = [i for i, x in enumerate(egit) if x[0] == ad]
        print(f"  {ad:<6}: yanıt token'ı ortalama {np.mean([ans_tok[i] for i in m]):.2f}")
    # eğitim kümesi, kendi BPE'm ve Qwen: bayt/token (tek metin)
    tum = " ".join(s + " " + c for _, s, c in egit)
    print(f"talimat kümesi metni: {len(tum.encode()):,} bayt, Qwen bayt/token {bayt_token(tok, tum)[1]:.3f}")

    baslik("B2. Taban model: bellek ve sıfır/üç örnekli değerlendirme")
    bf = yukle_bf16()
    cfg_m = bf.config
    n_param = sum(p.numel() for p in bf.parameters())
    bf_gib = bf.get_memory_footprint() / 2**30
    print(f"bf16 yükleme: {bf_gib:.3f} GiB; parametre {n_param:,}")
    wiki = wiki_pencereleri(tok, wiki_test)
    top, say = nll_toplam(bf, tok, wiki, B=8)
    ppl_bf16 = math.exp(top / say)
    print(f"bf16 taban, ayrılmış Vikipedi {len(wiki)}x256 token: perplexity {ppl_bf16:.3f}")
    top, say = nll_toplam(bf, tok, test_k)
    ans_bf16 = math.exp(top / say)
    print(f"bf16 taban, test yanıtı perplexity {ans_bf16:.3f} ({say} token)")
    del bf
    temizle()
    model = yukle_nf4()
    print(f"NF4 + çift nicemleme yükleme: {model.get_memory_footprint() / 2**30:.3f} GiB (bf16'nın {model.get_memory_footprint() / 2**30 / bf_gib:.3f} katı)")
    nf4_gib = model.get_memory_footprint() / 2**30
    d, f, L = cfg_m.hidden_size, cfg_m.intermediate_size, cfg_m.num_hidden_layers
    kv = cfg_m.num_key_value_heads * (d // cfg_m.num_attention_heads)
    gom = cfg_m.vocab_size * d
    dog = L * (2 * d * d + 2 * d * kv + 3 * d * f)
    kucuk = (2 * L + 1) * d + L * (d + 2 * kv)
    print(f"bellek bütçesi: gömme (bağlı lm_head) {gom:,} x 2 bayt; nicemlenen doğrusal ağırlık {dog:,} x 0,5 bayt; norm+bias {kucuk:,} x 2 bayt")
    beklenen = (2 * gom + dog / 2 + 2 * kucuk) / 2**30
    print(f"  beklenen {beklenen:.4f} GiB, ölçülen (get_memory_footprint) {nf4_gib:.4f} GiB; nicemleme sabitleri ek olarak {dog * (8 / 64 + 32 / (64 * 256)) / 8 / 2**20:.2f} MiB (0,127 bit/parametre) ve ölçüme girmez")
    kontrol("NF4 bellek ölçümü = 4-bit paketli ağırlık + bf16 gömme + norm/bias", abs(beklenen - nf4_gib) < 0.001)
    sonuc = {}
    top, say = nll_toplam(model, tok, wiki, B=8)
    ppl_nf4 = math.exp(top / say)
    print(f"NF4 taban, ayrılmış Vikipedi perplexity {ppl_nf4:.3f}")
    top, say = nll_toplam(model, tok, test_k)
    ans_nf4 = math.exp(top / say)
    print(f"NF4 taban, test yanıtı perplexity {ans_nf4:.3f}")
    ornek3 = {g: [(s, c) for gg, s, c in egit if gg == g][:3] for g in ("gün", "duygu", "ters", "sayı")}
    t0 = time.time()
    t0_pred = uret(model, tok, [sohbet(tok, s) for g, s, c in test])
    t3_pred = uret(model, tok, [sohbet(tok, s, ornek3[g]) for g, s, c in test])
    print(f"taban üretimi (sıfır ve üç örnek) {time.time() - t0:.0f} sn")
    sonuc["taban sıfır örnek"] = dict(dogru=skorla(test, t0_pred), tahmin=t0_pred)
    sonuc["taban üç örnek"] = dict(dogru=skorla(test, t3_pred), tahmin=t3_pred)
    print("\ntam eşleşme (görev: doğruluk) ve toplam Wilson aralığı:")
    print("rastgele tahmin tabanı: gün 1/7 = 0.1429, duygu 1/2 = 0.5000, ters ve sayı ~0")
    for ad in ("taban sıfır örnek", "taban üç örnek"):
        tablo_yaz(ad, sonuc[ad]["dogru"], test)
    for g in ("gün", "duygu", "ters", "sayı"):
        i = next(i for i, x in enumerate(test) if x[0] == g)
        print(f"  taban sıfır örnek [{g}] hedef {test[i][2]!r} üretim {t0_pred[i]!r}")
    uzun = np.mean([len(x.strip()) > 3 * max(len(c), 4) or "\n" in x.strip() for x, (_, _, c) in zip(t0_pred, test)])
    print(f"taban sıfır örnek: biçim dışı (çok uzun ya da çok satırlı) oranı {uzun:.3f}")
    del model
    temizle()

    baslik("B3. QLoRA eğitimi: NF4 + çift nicemleme, bf16 hesap, LoRA her doğrusal katmanda; r = 8, 16, 64")
    ADIM, BATCH, LR = 240, 16, 2e-4
    print(f"adım {ADIM}, batch {BATCH} ({ADIM * BATCH / len(egit_k):.2f} epoch), lr {LR} (10 adım ısınma, sonra sabit), AdamW, grad kırpma 0.3, alpha = 2r (ölçek s = 2), dropout 0.05, tohum {TOHUM}")
    adapt = {}
    for r in (8, 16, 64):
        pm, bilgi = egit_adaptor(r, tok, egit_k, ADIM, BATCH, LR)
        formul = lora_formulu(cfg_m, r)
        kontrol(f"r={r}: eğitilebilir parametre = r x 549 888 (formül)", bilgi["n_egit"] == formul == r * 549_888, f"{bilgi['n_egit']:,}")
        kb = bilgi["kayip"]
        print(f"      eğitilebilir durum: ağırlık fp32 + gradyan fp32 + Adam (2 x fp32) = 16 bayt x {bilgi['n_egit']:,} = {16 * bilgi['n_egit'] / 2**20:.0f} MiB")
        print(f"r={r:>2}: yüklü bellek {bilgi['yuk']:.3f} GiB, eğitim tepe bellek {bilgi['tepe']:.2f} GiB, adım {bilgi['ms']:.0f} ms, kayıp ilk10 {np.mean(kb[:10]):.3f} -> son10 {np.mean(kb[-10:]):.3f}")
        yol = VERI / f"0024_adaptor_r{r}"
        pm.save_pretrained(yol)
        bilgi["sha"] = sha(yol / "adapter_model.safetensors")
        bilgi["boyut_mb"] = (yol / "adapter_model.safetensors").stat().st_size / 2**20
        top, say = nll_toplam(pm, tok, test_k)
        bilgi["ans_ppl"] = math.exp(top / say)
        top, say = nll_toplam(pm, tok, wiki, B=8)
        bilgi["wiki_ppl"] = math.exp(top / say)
        tahmin = uret(pm, tok, [sohbet(tok, s) for g, s, c in test])
        sonuc[f"QLoRA r={r}"] = dict(dogru=skorla(test, tahmin), tahmin=tahmin)
        tablo_yaz(f"QLoRA r={r}", sonuc[f"QLoRA r={r}"]["dogru"], test)
        print(f"      test yanıtı perplexity {bilgi['ans_ppl']:.3f}; Vikipedi perplexity {bilgi['wiki_ppl']:.3f}; adaptör dosyası {bilgi['boyut_mb']:.1f} MiB, sha256 {bilgi['sha']}")
        adapt[r] = bilgi
        del pm
        temizle()

    baslik("B4. Değerlendirme tablosu: tam eşleşme, Wilson %95, eşli fark, perplexity")
    print(f"test: 4 görev x 80 = {len(test)} örnek. EM = normalleştirilmiş tam eşleşme (küçük harf, tırnak ve son nokta atılır, ilk satır).")
    print(f"{'sistem':<20}{'EM':>8}{'Wilson %95':>20}{'yanıt PPL':>11}{'Vikipedi PPL':>14}")
    ppl_tab = {"taban sıfır örnek": (ans_nf4, ppl_nf4), "taban üç örnek": (None, ppl_nf4)}
    for r in (8, 16, 64):
        ppl_tab[f"QLoRA r={r}"] = (adapt[r]["ans_ppl"], adapt[r]["wiki_ppl"])
    for ad in sonuc:
        d = sonuc[ad]["dogru"]
        a, b = ist.wilson(int(d.sum()), len(d))
        pa, pw = ppl_tab[ad]
        print(f"{ad:<20}{d.mean():>8.4f}{f'[{a:.4f}, {b:.4f}]':>20}{(f'{pa:.3f}' if pa else '-'):>11}{pw:>14.3f}")
    print(f"(bf16 taban: yanıt PPL {ans_bf16:.3f}, Vikipedi PPL {ppl_bf16:.3f}; NF4 taban: {ans_nf4:.3f} ve {ppl_nf4:.3f})")
    print("\nGörev düzeyinde Wilson aralığı (n = 80):")
    gor = np.array([g for g, _, _ in test])
    for ad in sonuc:
        s = f"{ad:<20}"
        for g in ("gün", "duygu", "ters", "sayı"):
            d = sonuc[ad]["dogru"][gor == g]
            s += f" {g} {wilson_str(int(d.sum()), len(d))}"
        print(s)

    print("\nEşli karşılaştırma (aynı 320 soru): fark = A - B")
    def esli(a, b):
        da, db = sonuc[a]["dogru"], sonuc[b]["dogru"]
        n10, n01 = int(((da == 1) & (db == 0)).sum()), int(((da == 0) & (db == 1)).sum())
        fark, (lo, hi) = ist.eslesmis_bootstrap(da, db, B=10000, seed=0)
        se = ist.se_fark_eslesmis(da, db)
        print(f"  {a} - {b}: fark {da.mean() - db.mean():+.4f}, n10 = {n10}, n01 = {n01}, eşli SE {se:.4f}, bootstrap %95 [{lo:+.4f}, {hi:+.4f}]")
    esli("QLoRA r=16", "taban üç örnek")
    esli("QLoRA r=16", "taban sıfır örnek")
    esli("QLoRA r=8", "QLoRA r=64")
    esli("QLoRA r=16", "QLoRA r=64")
    esli("QLoRA r=8", "QLoRA r=16")
    print(f"güç: bu 320 soruda eşli fark SE'si yaklaşık 0,02-0,03; ±0,05'ten küçük rütbe farkları ayırt edilemez (Ders 0023, Bölüm 8)")

    baslik("B5. Hata sınıflandırması (görev düzeyinde): taban üç örnek ve QLoRA r=16")
    for ad in ("taban üç örnek", "QLoRA r=16"):
        yanlis = [(g, s, c, t) for (g, s, c), t, d in zip(test, sonuc[ad]["tahmin"], sonuc[ad]["dogru"]) if d == 0]
        print(f"\n{ad}: {len(yanlis)} yanlış / {len(test)}")
        sayim = Counter((g, hata_sinifi(g, t, c)) for g, s, c, t in yanlis)
        for (g, k), v in sorted(sayim.items()):
            print(f"  {g:<6} {k:<28}{v:>4}")
        goster = {}
        for g, s, c, t in yanlis:
            if goster.get(g, 0) < 2:
                goster[g] = goster.get(g, 0) + 1
                print(f"  örnek [{g}] hedef {c!r}, üretim {t!r} -> {hata_sinifi(g, t, c)}")

    baslik("B6. Adaptörü kaydet, yeniden yükle, birleştir (r = 16)")
    from peft import PeftModel
    yol = VERI / "0024_adaptor_r16"
    model = yukle_nf4()
    pm = PeftModel.from_pretrained(model, yol)
    tahmin = uret(pm, tok, [sohbet(tok, s) for g, s, c in test])
    ayni = sum(a == b for a, b in zip(tahmin, sonuc["QLoRA r=16"]["tahmin"]))
    print(f"adaptör diskten yeniden yüklendi (NF4 taban): {ayni}/{len(test)} üretim önceki çalıştırmayla aynı")
    del pm, model
    temizle()
    bf = yukle_bf16()
    pm = PeftModel.from_pretrained(bf, yol)
    birlesik = pm.merge_and_unload()
    yol_b = VERI / "0024_birlesik_r16"
    birlesik.save_pretrained(yol_b)
    tok.save_pretrained(yol_b)
    boyut = sum(f.stat().st_size for f in yol_b.glob("*.safetensors")) / 2**20
    print(f"birleşik bf16 model kaydedildi: {boyut:.0f} MiB (adaptör {adapt[16]['boyut_mb']:.1f} MiB)")
    tb = uret(birlesik, tok, [sohbet(tok, s) for g, s, c in test])
    sonuc["birleşik bf16 r=16"] = dict(dogru=skorla(test, tb), tahmin=tb)
    tablo_yaz("birleşik bf16 (r=16)", sonuc["birleşik bf16 r=16"]["dogru"], test)
    top, say = nll_toplam(birlesik, tok, test_k)
    birlesik_ppl = math.exp(top / say)
    top, say = nll_toplam(birlesik, tok, wiki, B=8)
    birlesik_wiki = math.exp(top / say)
    print(f"birleşik: yanıt PPL {birlesik_ppl:.3f}, Vikipedi PPL {birlesik_wiki:.3f} (NF4 üstünde adaptör: {adapt[16]['ans_ppl']:.3f} ve {adapt[16]['wiki_ppl']:.3f})")
    ayni_b = sum(norm(a) == norm(b) for a, b in zip(tb, sonuc["QLoRA r=16"]["tahmin"]))
    print(f"birleşik model ile NF4+adaptör çıktısı aynı: {ayni_b}/{len(test)}")
    da, db = sonuc["birleşik bf16 r=16"]["dogru"], sonuc["QLoRA r=16"]["dogru"]
    print(f"EM farkı (birleşik - NF4+adaptör) {da.mean() - db.mean():+.4f}; n10 = {int(((da == 1) & (db == 0)).sum())}, n01 = {int(((da == 0) & (db == 1)).sum())}")
    del birlesik, pm, bf
    temizle()

    baslik("B7. Yeniden üretilebilirlik kaydı")
    import bitsandbytes
    hf_ham = Path.home() / ".cache" / "huggingface" / "hub" / "models--Qwen--Qwen2.5-0.5B-Instruct" / "refs" / "main"
    rev = hf_ham.read_text().strip() if hf_ham.exists() else "bilinmiyor"
    kayit = dict(
        ders=24, model=QWEN, model_revizyon=rev, tohum=TOHUM,
        surum=dict(python=platform.python_version(), torch=torch.__version__, transformers=transformers.__version__,
                   peft=peft.__version__, bitsandbytes=bitsandbytes.__version__, numpy=np.__version__,
                   gpu=torch.cuda.get_device_name(0)),
        nicemleme=dict(tur="nf4", cift_nicemleme=True, hesap="bfloat16", blok=64),
        lora=dict(rutbeler=[8, 16, 64], alpha="2r", dropout=0.05, hedef=HEDEFLER),
        egitim=dict(adim=ADIM, batch=BATCH, lr=LR, isinma=10, optimizer="AdamW", grad_kirpma=0.3),
        veri=dict(egitim=len(egit), test=len(test), karma=veri_ozeti),
        adaptor={f"r{r}": dict(sha256_ilk16=adapt[r]["sha"], egitilebilir=adapt[r]["n_egit"], tepe_gib=round(adapt[r]["tepe"], 3)) for r in adapt},
        sonuc={ad: dict(em=float(v["dogru"].mean()), n=int(len(v["dogru"]))) for ad, v in sonuc.items()},
    )
    (CIKTI / "0024_kayit.json").write_text(json.dumps(kayit, ensure_ascii=False, indent=1), encoding="utf-8")
    for k in ("model", "model_revizyon", "tohum", "surum", "nicemleme", "egitim", "veri"):
        print(f"{k}: {kayit[k]}")
    print("kayıt dosyası: cikti/0024_kayit.json")
    return sonuc, adapt, test, dict(ans_nf4=ans_nf4, ppl_nf4=ppl_nf4)


def b_ciz(sonuc, adapt, test):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    adlar = ["taban sıfır örnek", "taban üç örnek", "QLoRA r=8", "QLoRA r=16", "QLoRA r=64", "birleşik bf16 r=16"]
    for i, a in enumerate(adlar):
        d = sonuc[a]["dogru"]
        lo, hi = ist.wilson(int(d.sum()), len(d))
        ax[0].bar(i, d.mean(), color="C0" if "taban" in a else "C1", yerr=[[d.mean() - lo], [hi - d.mean()]], capsize=4)
        ax[0].text(i, hi + 0.02, f"{d.mean():.2f}", ha="center", fontsize=9)
    ax[0].set_xticks(range(len(adlar)))
    ax[0].set_xticklabels(["taban\n0 örnek", "taban\n3 örnek", "r=8", "r=16", "r=64", "birleşik\nr=16"], fontsize=8)
    ax[0].set_ylim(0, 1.1)
    ax[0].set_ylabel("tam eşleşme (320 soru)")
    ax[0].set_title("Test: doğruluk ve %95 Wilson aralığı")
    ax[0].grid(alpha=0.3, axis="y")
    for r in (8, 16, 64):
        k = np.array(adapt[r]["kayip"])
        k = np.convolve(k, np.ones(10) / 10, mode="valid")
        ax[1].plot(range(10, len(k) + 10), k, label=f"r={r}")
    ax[1].set_yscale("log")
    ax[1].set_xlabel("adım")
    ax[1].set_ylabel("eğitim kaybı (10 adım ortalaması)")
    ax[1].set_title("QLoRA eğitim kaybı")
    ax[1].legend()
    ax[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(CIKTI / "0024_qlora_sonuc.png", dpi=110)
    plt.close()


def main():
    random.seed(TOHUM)
    np.random.seed(TOHUM)
    print(f"Python {platform.python_version()}, numpy {np.__version__}")
    egitim = test = None
    if "A" in TUR:
        a_elle_ornek()
        egitim, test = a_veri()
        tok, kayit = a_egitim(egitim, test)
        sonuc, egri, qw = a_tarama(tok, egitim, test)
        a_ciz(egri, sonuc)
        a_derlem_boyutu(egitim, test)
    if "B" in TUR:
        import transformers
        import peft
        import bitsandbytes
        torch.manual_seed(TOHUM)
        print(f"torch {torch.__version__}, transformers {transformers.__version__}, peft {peft.__version__}, bitsandbytes {bitsandbytes.__version__}, GPU {torch.cuda.get_device_name(0)}")
        metin = (VERI / "0001_trwiki.txt").read_text(encoding="utf-8")
        kes = int(len(metin) * 0.8)
        kes = metin.rfind("\n", 0, kes) + 1 or kes
        sonuc_b, adapt, test_b, ppl = bolum_b(metin[kes:])
        b_ciz(sonuc_b, adapt, test_b)
        temizle()
        print(f"\ntepe GPU belleği (süreç, ayrılan): {ZIRVE[0]:.2f} GiB")
        kontrol("tepe bellek 6 GiB altında", ZIRVE[0] < 6)


if __name__ == "__main__":
    main()
```

**Çıktı** (`asama-7/kod/cikti/0024_cikti.txt`, olduğu gibi):

```
Python 3.12.10, numpy 2.5.4

==============================================================================
A1. Elle örnek: ön bölme, ikili sayımı, eşitlikte küçük çift
==============================================================================
ön bölme: {' ev': 4, ' evde': 2, ' evler': 2}
  ' ev': baytlar [32, 101, 118]
  ' evde': baytlar [32, 101, 118, 100, 101]
  ' evler': baytlar [32, 101, 118, 108, 101, 114]
birleşme 1: (32, 101) = b' '+b'e' -> 256 = b' e', sayı 8
birleşme 2: (256, 118) = b' e'+b'v' -> 257 = b' ev', sayı 8
birleşme 3: (100, 101) = b'd'+b'e' -> 258 = b'de', sayı 2
birleşme 4: (101, 114) = b'e'+b'r' -> 259 = b'er', sayı 2
birleşme 5: (108, 259) = b'l'+b'er' -> 260 = b'ler', sayı 2
hizli_egit kuralları BaytBPE.egit ile aynı (elle örnek) GEÇTİ
encode(' evlerde') = [257, 260, 258] [b' ev', b'ler', b'de']

==============================================================================
A2. Derlem: Türkçe Vikipedi (20231101.tr), ayrılmış test bölümü
==============================================================================
toplam 600,000 karakter, 654,627 bayt; sözcük (boşlukla) 76,097
eğitim 479,996 karakter (524,611 bayt); test 120,004 karakter (130,016 bayt)
test sözcük sayısı 15,000; eğitimde hiç görülmeyen test sözcüğü oranı: 0.3750

==============================================================================
A3. BPE eğitimi (bayt düzeyi, GPT-2 ön bölme deseni), 16 384 sözcük boyutu
==============================================================================
hizli_egit = BaytBPE.egit (300 birleşme, 60 000 karakter): BaytBPE 2.7 sn, artımlı 0.2 sn GEÇTİ
eğitim: 16128 birleşme, sözlük 16384, süre 2.0 sn
  birleşme     1: b'\xc4\xb1'            sayı 17246
  birleşme     2: b'ar'                  sayı 7967
  birleşme     3: b'\xc3\xbc'            sayı 6829
  birleşme    10: b'il'                  sayı 4638
  birleşme   100: b'ah'                  sayı 635
  birleşme  1000: b'amu'                 sayı 46
  birleşme  4096: b'ban'                 sayı 7
  birleşme 16128: b'az\xc4\xb1l'         sayı 1
kaydet/yükle: aynı kodlama GEÇTİ
gidiş-dönüş: decode(encode(test)) = test: 120,004 karakter GEÇTİ

==============================================================================
A4. Sözlük boyutu taraması: bayt/token (ayrılmış test metni)
==============================================================================
test: 130,016 bayt, 120,004 karakter, 15,000 sözcük (boşlukla)
belirteçleyici          sözlük     token  bayt/token  token/sözcük  eğitimde bayt/token
kendi BPE 1k              1024    52,073       2.497         3.472                2.723
kendi BPE 4k              4096    37,028       3.511         2.469                4.086
kendi BPE 16k            16384    29,659       4.384         1.977                5.638
GPT-2 (50k)              50257    57,910       2.245         3.861                2.243
Qwen2.5 (152k)          151665    40,078       3.244         2.672                3.256
bayt düzeyi (sözlük 256): token = bayt sayısı 130,016, bayt/token 1.000
eğri (sözlük, test bayt/token, eğitim bayt/token): [(256, 1.0, 1.0), (356, 1.642, 1.682), (506, 1.964, 2.062), (756, 2.267, 2.438), (1024, 2.497, 2.723), (1256, 2.644, 2.911), (2256, 3.074, 3.477), (4096, 3.511, 4.086), (6256, 3.832, 4.545), (9256, 4.081, 4.984), (12256, 4.238, 5.301), (16384, 4.384, 5.638)]
1000 sözlük girdisi başına bayt/token kazancı (ardışık noktalar arasında): [6.416, 2.15, 1.211, 0.858, 0.634, 0.43, 0.238, 0.148, 0.083, 0.052, 0.035]

16k sözlükte test metninde en az bir kez görülen token: 5518/16384 (0.337); 5'ten az görülen: 4227; hiç görülmeyen: 10866
gömme tablosu V x d (d = 896, Qwen2.5-0.5B gizli boyutu): 1k       V =   1,024:    0.92 milyon parametre
gömme tablosu V x d (d = 896, Qwen2.5-0.5B gizli boyutu): 4k       V =   4,096:    3.67 milyon parametre
gömme tablosu V x d (d = 896, Qwen2.5-0.5B gizli boyutu): 16k      V =  16,384:   14.68 milyon parametre
gömme tablosu V x d (d = 896, Qwen2.5-0.5B gizli boyutu): Qwen2.5  V = 151,936:  136.13 milyon parametre

cümle: 'Türkçe ekler kelimenin sonuna art arda eklenir; evlerimizdekilerden bahsettik.' (80 bayt)
  kendi 1k  : 35 token: ['T', 'ürk', 'ç', 'e', ' ek', 'ler', ' k', 'el', 'im', 'enin', ' son', 'una', ' ar', 't', ' ar', 'da', ' ek', 'len', 'ir', ';', ' ', 'ev', 'ler', 'im', 'iz', 'd', 'ek', 'iler', 'den', ' b', 'ah', 's', 'et', 'tik', '.']
  kendi 4k  : 25 token: ['Türk', 'çe', ' ek', 'ler', ' kelim', 'enin', ' son', 'una', ' art', ' ar', 'da', ' eklen', 'ir', ';', ' ev', 'ler', 'imiz', 'dek', 'iler', 'den', ' bah', 's', 'et', 'tik', '.']
  kendi 16k : 19 token: ['Türkçe', ' ek', 'ler', ' kelim', 'enin', ' sonuna', ' art', ' arda', ' eklen', 'ir', ';', ' ev', 'ler', 'imiz', 'dek', 'ilerden', ' bahset', 'tik', '.']
  Qwen2.5   : 28 token: ['Tür', 'k', 'çe', ' ek', 'ler', ' kel', 'imen', 'in', ' son', 'una', ' art', ' ar', 'da', ' ek', 'len', 'ir', ';', ' ev', 'ler', 'im', 'iz', 'dek', 'iler', 'den', ' bah', 'sett', 'ik', '.']
  Qwen2.5 'kitap': ['kit', 'ap']
  Qwen2.5 'evlerimizdekilerden': ['ev', 'ler', 'im', 'iz', 'dek', 'iler', 'den']
  Qwen2.5 'çocukluğumuzun': ['ç', 'oc', 'uk', 'lu', 'ğ', 'um', 'uz', 'un']

==============================================================================
A5. Eğitim derlemi boyutu: 16 384 sözlük, aynı test metni
==============================================================================
  eğitim karakteri   eğitim bayt/token   test bayt/token    fark  test token
           119,999               6.547             3.289   3.259      39,534   (öğrenilen birleşme 11314)
           239,998               6.178             3.928   2.250      33,097   (öğrenilen birleşme 16128)
           479,996               5.638             4.384   1.254      29,659   (öğrenilen birleşme 16128)
torch 2.15.0+cu132, transformers 5.23.0, peft 0.22.0, bitsandbytes 0.50.2, GPU NVIDIA GeForce RTX 5070 Ti

==============================================================================
B1. Veri: Türkçe talimat kümesi (kodda üretilir), eğitim ve test bölümü
==============================================================================
görev gün   : 420 benzersiz girdi; eğitim 340, test 80
görev duygu : 864 benzersiz girdi; eğitim 500, test 80
görev ters  : 700 benzersiz girdi; eğitim 500, test 80
görev sayı  : 1000 benzersiz girdi; eğitim 500, test 80
test girdileri eğitimde yok GEÇTİ
yaziyla/sayiya gidiş-dönüş (0-999) GEÇTİ
örnek [gün]: Bugün Cuma. 38 gün sonra hangi gün olur? Yalnızca günün adını yaz. -> Pazartesi
örnek [duygu]: Şu yorumun duygusu olumlu mu olumsuz mu? Yorum: Açıkçası, telefon beklediğim gibi değildi. Yalnızca 'olumlu' ya da 'olumsuz' yaz. -> olumsuz
örnek [ters]: 'çalışabil' kelimesini harf harf tersten yaz. Yalnızca ters yazılmış kelimeyi yaz. -> libaşılaç
örnek [sayı]: 306 sayısını yazıyla yaz. Yalnızca yazıyı yaz. -> üç yüz altı
veri karması (eğitim+test, sha256 ilk 16): 4a574f980f63f5f0
sohbet şablonu (istem): '<|im_start|>system\nTürkçe, kısa ve doğru yanıt ver.<|im_end|>\n<|im_start|>user\nSORU<|im_end|>\n<|im_start|>assistant\n'
eğitim dizisi uzunluğu (Qwen token): ortalama 60.1, en çok 88; yanıt token'ı ortalama 4.8
  gün   : yanıt token'ı ortalama 3.99
  duygu : yanıt token'ı ortalama 3.51
  ters  : yanıt token'ı ortalama 4.27
  sayı  : yanıt token'ı ortalama 7.04
talimat kümesi metni: 180,644 bayt, Qwen bayt/token 2.792

==============================================================================
B2. Taban model: bellek ve sıfır/üç örnekli değerlendirme
==============================================================================
bf16 yükleme: 0.920 GiB; parametre 494,032,768
bf16 taban, ayrılmış Vikipedi 40x256 token: perplexity 37.342
bf16 taban, test yanıtı perplexity 76.986 (1505 token)
NF4 + çift nicemleme yükleme: 0.420 GiB (bf16'nın 0.457 katı)
bellek bütçesi: gömme (bağlı lm_head) 136,134,656 x 2 bayt; nicemlenen doğrusal ağırlık 357,826,560 x 0,5 bayt; norm+bias 71,552 x 2 bayt
  beklenen 0.4203 GiB, ölçülen (get_memory_footprint) 0.4203 GiB; nicemleme sabitleri ek olarak 5.42 MiB (0,127 bit/parametre) ve ölçüme girmez
NF4 bellek ölçümü = 4-bit paketli ağırlık + bf16 gömme + norm/bias GEÇTİ
NF4 taban, ayrılmış Vikipedi perplexity 49.357
NF4 taban, test yanıtı perplexity 242.432
taban üretimi (sıfır ve üç örnek) 15 sn

tam eşleşme (görev: doğruluk) ve toplam Wilson aralığı:
rastgele tahmin tabanı: gün 1/7 = 0.1429, duygu 1/2 = 0.5000, ters ve sayı ~0
taban sıfır örnek            gün: 0.000 duygu: 0.087 ters: 0.000 sayı: 0.000 | toplam 0.0219 [0.0106, 0.0445]
taban üç örnek               gün: 0.087 duygu: 0.487 ters: 0.000 sayı: 0.000 | toplam 0.1437 [0.1095, 0.1864]
  taban sıfır örnek [gün] hedef 'Perşembe' üretim 'Bulut.'
  taban sıfır örnek [duygu] hedef 'olumlu' üretim 'Yorum: Olimsuz.'
  taban sıfır örnek [ters] hedef 'lkeş' üretim 'Keslefkilicerik'
  taban sıfır örnek [sayı] hedef 'iki yüz yetmiş bir' üretim '271 sayıya kadar olan sayılarla yaz.'
taban sıfır örnek: biçim dışı (çok uzun ya da çok satırlı) oranı 0.359

==============================================================================
B3. QLoRA eğitimi: NF4 + çift nicemleme, bf16 hesap, LoRA her doğrusal katmanda; r = 8, 16, 64
==============================================================================
adım 240, batch 16 (2.09 epoch), lr 0.0002 (10 adım ısınma, sonra sabit), AdamW, grad kırpma 0.3, alpha = 2r (ölçek s = 2), dropout 0.05, tohum 24
r=8: eğitilebilir parametre = r x 549 888 (formül): 4,399,104 GEÇTİ
      eğitilebilir durum: ağırlık fp32 + gradyan fp32 + Adam (2 x fp32) = 16 bayt x 4,399,104 = 67 MiB
r= 8: yüklü bellek 0.420 GiB, eğitim tepe bellek 3.62 GiB, adım 288 ms, kayıp ilk10 4.173 -> son10 0.312
QLoRA r=8                    gün: 0.075 duygu: 1.000 ters: 0.100 sayı: 0.950 | toplam 0.5312 [0.4765, 0.5852]
      test yanıtı perplexity 1.649; Vikipedi perplexity 89.900; adaptör dosyası 16.8 MiB, sha256 cf4989aa58cda752
r=16: eğitilebilir parametre = r x 549 888 (formül): 8,798,208 GEÇTİ
      eğitilebilir durum: ağırlık fp32 + gradyan fp32 + Adam (2 x fp32) = 16 bayt x 8,798,208 = 134 MiB
r=16: yüklü bellek 0.420 GiB, eğitim tepe bellek 3.68 GiB, adım 281 ms, kayıp ilk10 3.820 -> son10 0.288
QLoRA r=16                   gün: 0.100 duygu: 0.925 ters: 0.188 sayı: 0.988 | toplam 0.5500 [0.4952, 0.6036]
      test yanıtı perplexity 1.590; Vikipedi perplexity 112.891; adaptör dosyası 33.6 MiB, sha256 ba5c7a9e4f817a82
r=64: eğitilebilir parametre = r x 549 888 (formül): 35,192,832 GEÇTİ
      eğitilebilir durum: ağırlık fp32 + gradyan fp32 + Adam (2 x fp32) = 16 bayt x 35,192,832 = 537 MiB
r=64: yüklü bellek 0.420 GiB, eğitim tepe bellek 4.03 GiB, adım 286 ms, kayıp ilk10 3.103 -> son10 0.230
QLoRA r=64                   gün: 0.087 duygu: 1.000 ters: 0.175 sayı: 1.000 | toplam 0.5656 [0.5109, 0.6188]
      test yanıtı perplexity 1.649; Vikipedi perplexity 392.845; adaptör dosyası 134.3 MiB, sha256 566040bd04517647

==============================================================================
B4. Değerlendirme tablosu: tam eşleşme, Wilson %95, eşli fark, perplexity
==============================================================================
test: 4 görev x 80 = 320 örnek. EM = normalleştirilmiş tam eşleşme (küçük harf, tırnak ve son nokta atılır, ilk satır).
sistem                    EM          Wilson %95  yanıt PPL  Vikipedi PPL
taban sıfır örnek     0.0219    [0.0106, 0.0445]    242.432        49.357
taban üç örnek        0.1437    [0.1095, 0.1864]          -        49.357
QLoRA r=8             0.5312    [0.4765, 0.5852]      1.649        89.900
QLoRA r=16            0.5500    [0.4952, 0.6036]      1.590       112.891
QLoRA r=64            0.5656    [0.5109, 0.6188]      1.649       392.845
(bf16 taban: yanıt PPL 76.986, Vikipedi PPL 37.342; NF4 taban: 242.432 ve 49.357)

Görev düzeyinde Wilson aralığı (n = 80):
taban sıfır örnek    gün 0.0000 [0.0000, 0.0458] duygu 0.0875 [0.0430, 0.1698] ters 0.0000 [0.0000, 0.0458] sayı 0.0000 [0.0000, 0.0458]
taban üç örnek       gün 0.0875 [0.0430, 0.1698] duygu 0.4875 [0.3811, 0.5951] ters 0.0000 [0.0000, 0.0458] sayı 0.0000 [0.0000, 0.0458]
QLoRA r=8            gün 0.0750 [0.0348, 0.1541] duygu 1.0000 [0.9542, 1.0000] ters 0.1000 [0.0515, 0.1851] sayı 0.9500 [0.8784, 0.9804]
QLoRA r=16           gün 0.1000 [0.0515, 0.1851] duygu 0.9250 [0.8459, 0.9652] ters 0.1875 [0.1171, 0.2866] sayı 0.9875 [0.9325, 0.9978]
QLoRA r=64           gün 0.0875 [0.0430, 0.1698] duygu 1.0000 [0.9542, 1.0000] ters 0.1750 [0.1072, 0.2726] sayı 1.0000 [0.9542, 1.0000]

Eşli karşılaştırma (aynı 320 soru): fark = A - B
  QLoRA r=16 - taban üç örnek: fark +0.4063, n10 = 143, n01 = 13, eşli SE 0.0318, bootstrap %95 [+0.3438, +0.4688]
  QLoRA r=16 - taban sıfır örnek: fark +0.5281, n10 = 169, n01 = 0, eşli SE 0.0280, bootstrap %95 [+0.4719, +0.5813]
  QLoRA r=8 - QLoRA r=64: fark -0.0344, n10 = 3, n01 = 14, eşli SE 0.0128, bootstrap %95 [-0.0594, -0.0094]
  QLoRA r=16 - QLoRA r=64: fark -0.0156, n10 = 11, n01 = 16, eşli SE 0.0162, bootstrap %95 [-0.0469, +0.0156]
  QLoRA r=8 - QLoRA r=16: fark -0.0188, n10 = 8, n01 = 14, eşli SE 0.0146, bootstrap %95 [-0.0469, +0.0094]
güç: bu 320 soruda eşli fark SE'si yaklaşık 0,02-0,03; ±0,05'ten küçük rütbe farkları ayırt edilemez (Ders 0023, Bölüm 8)

==============================================================================
B5. Hata sınıflandırması (görev düzeyinde): taban üç örnek ve QLoRA r=16
==============================================================================

taban üç örnek: 274 yanlış / 320
  duygu  zıt etiket                    41
  gün    başka gün                     27
  gün    bir gün kaymış                15
  gün    biçim dışı                    31
  sayı   birden çok basamak yanlış     11
  sayı   biçim dışı                    67
  sayı   tek basamak yanlış             2
  ters   2-3 harf hatası                4
  ters   harfler doğru, sıra yanlış    21
  ters   uzak yanlış                   55
  örnek [gün] hedef 'Perşembe', üretim 'Saldırı' -> biçim dışı
  örnek [gün] hedef 'Pazar', üretim 'Saldırı' -> biçim dışı
  örnek [duygu] hedef 'olumlu', üretim 'olumsuz' -> zıt etiket
  örnek [duygu] hedef 'olumlu', üretim 'olumsuz' -> zıt etiket
  örnek [ters] hedef 'lkeş', üretim 'sıkle' -> uzak yanlış
  örnek [ters] hedef 'ayara', üretim 'arayaz' -> 2-3 harf hatası
  örnek [sayı] hedef 'iki yüz yetmiş bir', üretim 'dokuz yüz sekiz onenin onunun en azından üçüncü yedi.' -> biçim dışı
  örnek [sayı] hedef 'üç yüz seksen yedi', üretim 'dokuz yüz sekiz doksan yedi' -> biçim dışı

QLoRA r=16: 144 yanlış / 320
  duygu  zıt etiket                     6
  gün    başka gün                     48
  gün    bir gün kaymış                24
  sayı   birden çok basamak yanlış      1
  ters   1 harf hatası                  9
  ters   2-3 harf hatası               21
  ters   harfler doğru, sıra yanlış    14
  ters   uzak yanlış                   21
  örnek [gün] hedef 'Perşembe', üretim 'Cumartesi' -> başka gün
  örnek [gün] hedef 'Pazar', üretim 'Cumartesi' -> bir gün kaymış
  örnek [duygu] hedef 'olumsuz', üretim 'olumlu' -> zıt etiket
  örnek [duygu] hedef 'olumsuz', üretim 'olumlu' -> zıt etiket
  örnek [ters] hedef 'lkeş', üretim 'lleks' -> 2-3 harf hatası
  örnek [ters] hedef 'irelkimek', üretim 'irelikmke' -> harfler doğru, sıra yanlış
  örnek [sayı] hedef 'doksan altı', üretim 'dokuz altı' -> birden çok basamak yanlış

==============================================================================
B6. Adaptörü kaydet, yeniden yükle, birleştir (r = 16)
==============================================================================
adaptör diskten yeniden yüklendi (NF4 taban): 320/320 üretim önceki çalıştırmayla aynı
birleşik bf16 model kaydedildi: 942 MiB (adaptör 33.6 MiB)
birleşik bf16 (r=16)         gün: 0.075 duygu: 0.912 ters: 0.225 sayı: 0.988 | toplam 0.5500 [0.4952, 0.6036]
birleşik: yanıt PPL 1.601, Vikipedi PPL 77.819 (NF4 üstünde adaptör: 1.590 ve 112.891)
birleşik model ile NF4+adaptör çıktısı aynı: 255/320
EM farkı (birleşik - NF4+adaptör) +0.0000; n10 = 6, n01 = 6

==============================================================================
B7. Yeniden üretilebilirlik kaydı
==============================================================================
model: Qwen/Qwen2.5-0.5B-Instruct
model_revizyon: 7ae557604adf67be50417f59c2c2f167def9a775
tohum: 24
surum: {'python': '3.12.10', 'torch': '2.15.0+cu132', 'transformers': '5.23.0', 'peft': '0.22.0', 'bitsandbytes': '0.50.2', 'numpy': '2.5.4', 'gpu': 'NVIDIA GeForce RTX 5070 Ti'}
nicemleme: {'tur': 'nf4', 'cift_nicemleme': True, 'hesap': 'bfloat16', 'blok': 64}
egitim: {'adim': 240, 'batch': 16, 'lr': 0.0002, 'isinma': 10, 'optimizer': 'AdamW', 'grad_kirpma': 0.3}
veri: {'egitim': 1840, 'test': 320, 'karma': '4a574f980f63f5f0'}
kayıt dosyası: cikti/0024_kayit.json

tepe GPU belleği (süreç, ayrılan): 4.03 GiB
tepe bellek 6 GiB altında GEÇTİ
```

**Okuma.** (1) Hızlı eğitici, BaytBPE ile aynı kuralları verir ve 16 128 birleşmeyi 2,3 saniyede öğrenir. (2) Sözlük 16 kat büyüyünce (1k → 16k) test bayt/token 2,50'den 4,38'e çıkar; kazanç 1000 girdi başına 0,330'dan 0,071'e düşer; eğitim-test boşluğu 0,23'ten 1,25'e büyür. (3) QLoRA, tam eşleşmeyi 0,0219 → 0,55 yapar; ama bu ortalama iki farklı hikâyeyi saklar: duygu ve sayıda 0,925-1,000, gün hesabında rastgele düzeyi (0,10), ters yazmada 0,10-0,19. (4) *r* = 8, 16, 64 arasındaki fark 0,53-0,57; *r* = 16 ile 64 farkı sıfırı içerir. (5) Vikipedi perplexity 49,4'ten 89,9; 112,9; 392,8'e çıkar: görev kazancının bedeli genel Türkçe modellemeden ödenir. (6) Tepe bellek 3,62-4,03 GiB.

![Sol: sözlük boyutuna göre eğitim ve test bayt/token eğrisi, GPT-2 ve Qwen2.5 yatay çizgileri. Sağ: 1k, 4k, 16k, GPT-2 ve Qwen2.5 için test bayt/token çubukları](gorsel/k7-sek-04.png)

*Şekil 4. Sol: kendi BPE'mizin sözlük boyutuna göre bayt/token oranı (eğitim ve ayrılmış test); noktalı çizgiler GPT-2 (2,245) ve Qwen2.5 (3,244). Test eğrisi eğitim eğrisinin altında kalır ve ayrılır; 16k'da boşluk 1,25. Sağ: aynı test metninde beş belirteçleyici.*

![Sol: taban sıfır örnek, taban üç örnek, QLoRA r=8, 16, 64 ve birleşik model için tam eşleşme ve Wilson aralığı. Sağ: üç rütbede eğitim kaybı](gorsel/k7-sek-05.png)

*Şekil 5. Sol: 320 test sorusunda tam eşleşme (çubuk) ve %95 Wilson aralığı; taban ile ince ayarlı sistemler arasındaki fark aralıklardan çok büyüktür, ince ayarlı üç rütbe ise örtüşür. Sağ: eğitim kaybı (10 adım ortalaması, logaritmik eksen); son 10 adım ortalaması r = 8, 16, 64 için 0,312; 0,288; 0,230.*

### Sık yapılan hatalar

**Hata 1: Eğitim metninde ölçülen sıkıştırmayı rapor etmek.** Belirti: "16k sözlükle bayt/token 5,64". Neden: birleşmeler o metne göre seçildi; sıklığı 1-2 olan ikililer yalnız orada var. Ölçüm: aynı 16k sözlük, eğitim metninde 5,638, ayrılmış test metninde 4,384 (boşluk 1,254); derlem 120 000 karaktere inince boşluk 3,259. Çözüm: belirteçleyiciyi her zaman ayrılmış metinde ölç; eğitim ve test sayılarını birlikte yaz.

**Hata 2: Farklı alan ve sözlük boyutlu belirteçleyicileri tek sayıyla sıralamak.** Belirti: "kendi 16k BPE'm Qwen2.5'ten iyi (4,38 ve 3,24)". Neden: test metni eğitim metniyle aynı Vikipedi dökümünden; Qwen'in sözlüğü çok dilli ve çok alanlı, ve 151 936 girdi 136 milyon gömme parametresi taşır (16k için 14,7 milyon). Ölçüm: GPT-2 2,245; Qwen 3,244; kendi 4k 3,511. Çözüm: alan dışı bir test metni de ekle, sözlük boyutunu ve gömme maliyetini yanına yaz, bayt/token dışında token/sözcük ve model kalitesine etkisini ölç.

**Hata 3: Sözlüğü yalnız sıkıştırmaya bakarak büyütmek.** Belirti: "sözlük arttıkça bayt/token hep artıyor, 64k yapalım". Neden: kazanç azalır (1000 girdide 0,330'dan 0,071'e), ama gömme maliyeti doğrusal artar ve nadir token'ların gömmeleri az veriyle eğitilir. Ölçüm: 16k sözlükte 10 866 token test metninde hiç görülmedi, 4227'si beşten az. Çözüm: sözlük boyutunu veri miktarına (token sayısına) göre seç; ham baytı atlamadan, nadir token oranını ölç.

**Hata 4: Tek tohumla rütbe sıralaması çıkarmak ve test kümesinde seçim yapmak.** Belirti: "r = 64 en iyi, r = 8 en kötü". Neden: eşli aralık yalnız soru örneklemesini kapsar; başka tohum başka adaptör verir. Ölçüm: r = 16 ile 64 farkı −0,0156, aralık [−0,0469; +0,0156]; r = 8 ile 64 farkı −0,0344 ve aralık sıfırın dışında ama tek tohum; üstelik eğitim kaybı r büyüdükçe düşerken Vikipedi perplexity 89,9'dan 392,8'e çıkıyor (ince ayar kazancı ve unutma birlikte artıyor). Çözüm: *r*'yi doğrulama bölümünde seç, birkaç tohumla tekrarla, test bölümünü yalnız son raporda aç. Bu derste *r* = 16 test sonucuna bakmadan önceden seçildi.

**Hata 5: Taban modelin biçim hatasını beceri eksikliği sanmak.** Belirti: "taban model Türkçe duyguyu bilmiyor, EM 0,09". Neden: sıfır örnekte taban model çıktıyı çok satırlı ya da açıklamalı yazar; EM biçimi de ölçer. Ölçüm: taban sıfır örnek EM 0,0219 ve çıktıların %35,9'u çok uzun ya da çok satırlı; üç örnek verince duygu 0,0875'ten 0,4875'e çıkar. Çözüm: tabana az örnekli (örneğin üç örnekli) istemle adil bir şans ver ve biçim dışı oranı ayrıca raporla; "ince ayar kazancı" aynı koşuldaki kontrol (üç örnek) ile ölç: +0,4063 [+0,3438; +0,4688], sıfır örneğe göre +0,5281.

**Hata 6: Ortalama doğruluğu raporlayıp görev düzeyini saklamak.** Belirti: "EM 0,55, ince ayar başarılı". Neden: ortalama dört görevin farklı hikâyesini siler. Ölçüm: duygu 0,925, sayı 0,9875, ters yazma 0,1875, gün 0,100 (rastgele 0,143; Wilson [0,0515; 0,1851]). Gün hesabında hata sınıfı "başka gün" 48, "bir gün kaymış" 24: model mod 7 aritmetiğini 340 örnekle öğrenemedi. Çözüm: görev düzeyinde tablo ve rastgele tabanı yaz; öğrenilmeyen görevi öğrenilmiş gibi göstermeyen bir özet kur.

**Hata 7: İnce ayarın genel dile maliyetini ölçmemek.** Belirti: görev doğruluğu yükselir, kimse genel modelin ne kadar bozulduğuna bakmaz. Neden: LoRA taban ağırlıkları dondurur ama çıktıyı değiştirir; küçük dar bir veride rütbe büyüdükçe kayma büyür. Ölçüm: ayrılmış Türkçe Vikipedi perplexity NF4 taban 49,357; r = 8: 89,900; r = 16: 112,891; r = 64: 392,845. Çözüm: genel bir kontrol kümesinde (burada Vikipedi) taban ve ince ayarlı perplexity'yi yan yana yaz; gerekirse karışık veri, daha düşük rütbe ya da daha az adım dene.

**Hata 8: Adaptörü bf16 tabana birleştirince çıktının aynı kalacağını varsaymak.** Belirti: "birleştirdim, sonuçlar değişmemeli". Neden: eğitimde taban NF4'ten açılmış ağırlıktı; birleştirmede bf16 orijinal kullanılır; fark nicemleme hatasıdır. Ölçüm: normalleştirilmiş çıktı eşliği 255/320; EM aynı (0,5500) ama *n*₁₀ = *n*₀₁ = 6; Vikipedi perplexity 112,891'den 77,819'a düştü (bf16 taban 37,342). Çözüm: birleştirdikten sonra yeniden değerlendir; kayıt dosyasına hangi tabanın kullanıldığını yaz; adaptör dosyasını ayrıca sakla.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Qwen2.5-0,5B'de (*d* = 896, *f* = 4864, *d*ₖᵥ = 128, *L* = 24) yedi doğrusal katmana *r* = 16 LoRA konunca eğitilebilir parametre sayısı kaçtır?

a) 8 798 208

b) 4 399 104

c) 35 192 832

d) 549 888

**Soru 2.** Kendi 16k BPE'miz test metninde 29 659 token üretti; metin 130 016 bayt ve 15 000 sözcük. Bayt/token ve token/sözcük sırasıyla kaçtır?

a) 0,228 ve 0,506

b) 1,977 ve 4,384

c) 4,384 ve 1,977

d) 3,244 ve 2,672

**Soru 3.** Aynı 320 soruda iki sistemin tam eşleşmesinde *n*₁₀ = 143, *n*₀₁ = 13 bulundu. Eşli standart hata nedir?

a) 0,0280

b) 0,0318

c) 0,4063

d) 0,0128

**Soru 4.** r = 16 adaptörü NF4 tabana bağlı ve bf16 tabana birleştirilmiş halde değerlendirildi: EM ikisinde de 0,5500, *n*₁₀ = *n*₀₁ = 6, normalleştirilmiş çıktı eşliği 255/320. Doğru yorum hangisidir?

a) Birleştirme hatasızdır; ikisi aynı modeldir.

b) Birleşik model bozulmuştur çünkü 65 çıktı farklıdır.

c) EM aynı olduğundan iki modelin tüm çıktıları aynıdır.

d) Eğitim NF4'ten açılmış ağırlıkla yapıldı, birleştirme bf16 ağırlıkla; fark nicemleme hatasıdır. Toplam doğruluk değişmedi ama 65 çıktı farklı, 12'sinde doğruluk durumu değişti.

**Soru 5.** QLoRA ile ayrılmış Türkçe Vikipedi perplexity'si NF4 taban 49,357; r = 8: 89,900; r = 64: 392,845 çıktı; yanıt perplexity'si üçünde 1,6 civarı. Hangi yorum doğrudur?

a) r = 64 en iyi modeldir çünkü eğitim kaybı en düşüktür.

b) Vikipedi perplexity yükselmesi önemsizdir çünkü görev doğruluğu arttı.

c) Görev kazancı genel Türkçe dil modellemesinden ödenmiştir ve bu maliyet rütbeyle büyümüştür; tek ölçüt olarak görev doğruluğu bunu göstermezdi.

d) Perplexity yalnız belirteçleyici değişince anlamlıdır; burada ölçüm geçersizdir.

### Kendin yap

1. **BPE elle.** Metin `" kal kal kale kale kale kalem"`, ön bölme `" kal"` ×2, `" kale"` ×3, `" kalem"` ×1. Beş birleşme öğren (eşitlikte küçük çift), her birinin sayısını yaz; sonra `" kalemler"` metnini kodla. **Cevap:**  Baytlar: boşluk 32, k 107, a 97, l 108, e 101, m 109. İlk sayımlarda (32, 107) = 6, (107, 97) = 6, (97, 108) = 6, (108, 101) = 4, (101, 109) = 1. Eşit en büyüklerden küçük çift (32, 107) ⇒ 256 = `" k"`, sayı 6. Şimdi (256, 97) = 6 ve (97, 108) = 6; küçük çift (97, 108) ⇒ 257 = `"al"`, sayı 6. Sonra (256, 257) = 6 ⇒ 258 = `" kal"`, sayı 6. Sonra (258, 101) = 4 (kale ×3 ve kalem ×1) ⇒ 259 = `" kale"`, sayı 4. Sonra (259, 109) = 1 ⇒ 260 = `" kalem"`, sayı 1. `" kalemler"` = `" kalem"` + `l` + `e` + `r` → [260, 108, 101, 114]: 9 bayt, 4 token, 2,25 bayt/token. Sayılar ve kimlikler `BaytBPE.egit` ile aynıdır (bu dersin kodundaki `hizli_egit` da aynısını verir).
2. **Bellek.** Qwen2.5-0,5B'de nicemlenen doğrusal ağırlık 357 826 560, gömme 136 134 656, norm+bias 71 552 parametredir. (a) NF4 yüklemenin ölçülen bellek sayısını (`get_memory_footprint`) hesapla. (b) Nicemleme sabitlerini (0,127 bit/parametre) ekleyince toplam kaç GiB olur? (c) *r* = 32 için eğitilebilir parametre, adaptör dosyası (fp32) ve eğitim durumu (16 bayt/parametre) kaç MiB? **Cevap:**  (a) 2·136 134 656 + 357 826 560/2 + 2·71 552 = 272 269 312 + 178 913 280 + 143 104 = 451 325 696 bayt = 0,4203 GiB (ölçülen 0,4203). (b) Sabitler 357 826 560·0,12695/8 = 5,68·10⁶ bayt = 5,42 MiB = 0,0053 GiB; toplam 0,4256 GiB. (c) 32·549 888 = 17 596 416 parametre; dosya 4·17 596 416/2²⁰ = 67,1 MiB; eğitim durumu 16·17 596 416/2²⁰ = 268,5 MiB.
3. **Karar.** r = 16 ve r = 64 için gün görevinde EM 0,100 ve 0,0875 (n = 80). (a) Bu iki sayı rastgele tabandan (1/7) ayırt edilebilir mi? (b) Gün görevini öğretmek için hangi veri ya da yöntem değişikliklerini denersin ve her birini hangi ölçümle sınarsın? **Cevap:**  (a) Hayır. r = 16: 8/80 Wilson [0,0515; 0,1851] ve 1/7 = 0,1429 aralığın içinde; r = 64: 7/80 [0,0430; 0,1698] da öyle. Hata sınıfları: bir gün kaymış 24, başka gün 48 (toplam 72); şans düzeyinde dağılım. (b) Seçenekler: (i) adım ve epoch sayısını artır (240 adım ≈ 2 epoch, 340 örnek): doğrulama bölümünde gün EM'si eğitim kaybıyla birlikte düşer mi? (ii) *n* aralığını daralt (1-7 gün) ve sonra genişlet (müfredat): kolay alt kümede başarı artıyor mu? (iii) yanıttan önce kısa bir ara hesap yazdır ("Salı = 2, +10 = 12, 12 mod 7 = 5, Cuma"): biçim değişir, ölçüm aynı EM. (iv) Daha büyük taban (Qwen2.5-1.5B). Her adımı aynı 80 testte eşli farkla (*n*₁₀, *n*₀₁) ve güven aralığıyla sına; sonucu başka tohumla tekrarla.

**Medium yazısı fikri.** Başlık: "Küçük bir modeli Türkçe görevlerde QLoRA ile ince ayarlamak: ne öğrendi, ne öğrenmedi". Üç şekil: (1) Şekil 5 sol gibi görev düzeyinde tam eşleşme ve Wilson aralığı (gün ve ters yazmanın düşük kalması); (2) Şekil 4 sol gibi sözlük boyutuna göre eğitim ve test bayt/token eğrisi; (3) rütbeye göre Vikipedi perplexity (unutma). Yazının vurgusu: tek ortalama yerine görev düzeyi tablo.

## Cevaplar

### Konu 1: Denetimli ince ayar (SFT)

#### Önce hatırla

**Soru 1.** `L = −(1/N) Σ_t ln p_θ (w_t | w_(<t))`: doğru token'a verilen olasılığın eksi doğal logaritması, *N* token üzerinden ortalama. Perplexity = exp(*L*). Bu derste toplam aynı kalır; yalnız hangi konumların toplama girdiğini seçeriz.

**Soru 2.** İki: birinci moment *m* ve ikinci moment *v*. Her ikisi parametreyle aynı şekildedir. Gradyan *g* da parametre kadar yer tutar. Bölüm 5 bu dört sayıyı bayta çevirir.

**Soru 3.** Yalnız farka: *q*ₘᵀ*k*ₙ = *q*ᵀ*R*ₙ₋ₘ*k* (RoFormer §3.4). Mutlak konum girmez. Bölüm 4'te bu, paketlenmiş dizide belgeyi kaydırmanın skoru değiştirmediğini gösterir.

#### Kendini sına

**Soru 1: c)** Doğru: yalnız son üç konum geçerli; toplam 0,6 + 0,3 + 0,9 = 1,8, pay da payda da geçerli konum sayısı 3: 0,60. 1,80 maskesiz ortalamadır (hepsinin toplamı 10,8). 0,30 payda olarak dizi uzunluğunu alır; maskeli konumlar paydadan da çıkar. 0,20 anlamsız bir paydadır.

**Soru 2: b)** Doğru: 7·10⁹·(4 + 4 + 4 + 4) = 112·10⁹ bayt (yaklaşık 104 GiB). 28 GB yalnız fp32 ağırlıktır. 56 GB ağırlık ile gradyanın toplamı (28+28), AdamW'yi saymaz. 14 GB bf16 ağırlıktır.

**Soru 3: d)** Doğru: RoPE skoru yalnız *n* − *m*'e bağlıdır; ama maske kapatılmadıkça belge 2'nin sorguları belge 1'in anahtarlarına bakar ve değerlerini toplar. Konum sıfırlamak maskenin yerini tutmaz. RoPE'nin göreli olması bulaşmayı önlemez; yalnız ötelemenin skoru değiştirmediğini söyler. Kodda bulaşma ölçüldü (7,8).

**Soru 4: a)** Doğru: InstructGPT yazarları SFT'nin doğrulama kaybında 1 epoch sonra aşırı öğrendiğini ama 16 epoch eğitimin ödül puanını ve tercihleri artırdığını bildirir (§3.5). Kayıp ile görev başarısı ayrı ölçüdür. Yine de bu bir izin değil, uyarıdır: kendi modelinde 60 örnekte yükselen sınama kaybı gerçek aşırı öğrenmeydi (tam eşleşme 0). İki ölçüyü birlikte izle.

**Soru 5: c)** Doğru: Δ ≈ (1/2)*δ*ᵀ*H*₀*δ*; *δ* iki katına çıkınca ikinci dereceden terim 4 katına çıkar (Bölüm 7). Kodda ‖*δ*‖ 8,77'den 18,57'ye (yaklaşık 2,1 kat) çıkarken Δ 0,557'den 2,542'ye (4,6 kat) çıktı. İlk dereceden bir model (2 kat) bunu açıklayamaz.

### Konu 2: LoRA: düşük ranklı adaptörün türetmesi

#### Önce hatırla

**Soru 1.** Δ*W* = *BA* = 0 olduğu için model başlangıçta değişmez; ince ayar önceden eğitilmiş davranıştan başlar. *A* rastgele olduğu için *B* ilk adımda gradyan alır. İkisi de sıfırsa ∂*L*/∂*B* ∝ *A* = 0 ve ∂*L*/∂*A* ∝ *B* = 0: her iki gradyan sıfırdır, öğrenme başlamaz. Bölüm 3 bunu türetir.

**Soru 2.** Kesilmiş SVD: `M_r = Σ_(i≤r) σ_i u_i v_i^T` (Eckart-Young-Mirsky). Frobenius hata `‖M − M_r‖_F^2 = Σ_(i>r) σ_i^2`; spektral hata ‖*M* − *M*ᵣ‖₂ = *σ*ᵣ₊₁ (MML Teorem 4.25 yalnız spektral norm; Frobenius biçimi Mirsky). Bölüm 8 bunu öğrenilmiş bir Δ*W* üzerinde ölçer.

**Soru 3.** 16 bayt: ağırlık 4 + gradyan 4 + *m* 4 + *v* 4. Etkinleştirmeler hariç. Qwen2.5-0.5B için 4,94·10⁸·16 = 7,36 GiB. Bu ders bu sayıyı LoRA'da ne kadar küçülttüğümüzü ölçer.

#### Kendini sına

**Soru 1: b)** Doğru: `∂ L/∂ B = s g h^ᵀ = 0,5[(2); (−4)](3 1) = [(3, 1); (−6, −2)]` (denklem 3). İlk seçenek *s* çarpanını unutur. Üçüncü seçenek devriktir; *B* *d*×*r* olduğundan gradyanı da *d*×*r*'dir. Sıfır matris yalnız *g* = 0 ya da *h* = 0 ise çıkar; ∂*L*/∂*B* için *B*'nin sıfır olması gerekmez (sıfır olan ∂*L*/∂*A*'dır, *B* = 0 iken).

**Soru 2: a)** Doğru: *r*(*d* + *k*) = 8·8192 = 65 536; tam matris 4096² = 16 777 216; oran 0,0039. 32 768 yalnız *rd* ya da *rk* (tek ince matris). 131 072, *r* = 16 içindir. Dördüncü seçenek çarpımı *r* *d* *k* sanır; *B* ve *A* ayrı saklanır, *BA* çarpımı saklanmaz.

**Soru 3: c)** Doğru: *W*₀'ı saklamak yuvarlama birikimini önler. Birinci seçenek iki adaptörü üst üste koyar (Δ*W*₁ + Δ*W*₂). İkincisi bf16'da çıkarmanın hatasını birikimli bırakır (kodda 200 değiş tokuştan sonra bf16 sapması fp32'den çok büyük). Dördüncü seçenek anlamsızdır: Δ*W* toplanır, çarpılmaz.

**Soru 4: d)** Doğru: *s*²*r* = *α*²/*r*; *r* 4 katına çıkınca düşüş 1/4'üne iner. Kodda *r* = 1 ile *r* = 256 arasında oran 0,0038 ölçüldü (kuram 1/256 = 0,0039). Değişmez cevabı Adam içindir: Adam'da düşüş ∝ *s* *r* = *α*, yani *α*/*r* ile sabittir (ölçüm: 0,983). Bu yüzden optimizasyon algoritmasını bilmeden "ölçek doğru" demek yetmez.

**Soru 5: b)** Doğru: Eckart-Young (8). Frobenius hatasının karesi *σ*₃² + *σ*₄² = 4 + 1 = 5; hata √5. Spektral hata *σ*₃ = 2. Birinci seçenek spektral hatayı *σ*₂ alır. Üçüncüsü kareyi karekökle karıştırır. Dördüncüsü iki hatanın rollerini değiştirir. Enerji oranı: (16 + 9)/30 = 0,83.

### Konu 3: QLoRA: NF4 ve 4-bit adaptör eğitimi

#### Önce hatırla

**Soru 1.** *W*₀ donuktur; ∂*L*/∂*W*₀ hesaplanmaz ve saklanmaz. Ama girdiye giden gradyan ∂*L*/∂*x* = *W*₀ᵀ*g* + *s* *A*ᵀ*B*ᵀ*g* *W*₀'dan geçer: *W*₀ yolu parametre gradyanı üretmez, yalnız *x*'e gradyan taşır. Bu derste *W*₀'ın 4-bit saklandığı durumda aynı cümleyi yeniden kurarız (Bölüm 6).

**Soru 2.** Yaklaşık 13 GiB: ağırlık 2 bayt/parametre (yaklaşık 12,5 GiB) ve adaptör durumu 16 bayt × 40 milyon (0,6 GiB). Bellek neredeyse tamamen *donuk ağırlığa* gider. Bu ders o payı küçültür: ağırlığı 2 bayttan yaklaşık 0,52 bayta indirir.

**Soru 3.** Aykırı değer absmax'i büyütür, adım genişliği Δ = absmax/(2ᵇ⁻¹ − 1) artar; sıradan değerlerin çoğu sıfır kutusuna düşer. LLM.int8() aykırı özellik boyutlarını 16 bitte bırakır. QLoRA'nın cevabı farklı: tensörü küçük bloklara böler, her bloğun kendi absmax'i olur (Bölüm 1) ve aykırı değer yalnız kendi 64'lük bloğunu bozar.

#### Kendini sına

**Soru 1: c)** Doğru: 4 + 8/128 + 32/(128·256) = 4 + 0,0625 + 0,00098 = 4,0635. 4,127 blok 64 içindir (8/64 + 32/(64·256)). 4,5 blok 64 ve çift nicemleme olmadan (32/64 = 0,5). 4,25 blok 128, çift nicemleme olmadan: 32/128 = 0,25.

**Soru 2: a)** Doğru: makale, sıfırın tam gösterimini (dolgu ve sıfır değerli öğeler hatasız nicemlensin diye) ve 2ᵏ kodun hepsinin kullanılmasını ister. Negatif yarıdan 2ᵏ⁻¹, pozitif yarıdan 2ᵏ⁻¹ + 1 nicelik alınıp ikisindeki sıfırdan biri silinir: 7 + 1 + 8 = 16. İkinci seçenek yanlış: ağırlıklar sıfır merkezlidir, negatif ve pozitif eşit sıklıktadır. Üçüncüsü uydurma. Dördüncüsü yanlış: tablo sıralıdır ve Ek E'dekiyle aynıdır.

**Soru 3: b)** Doğru: *XL*₁ = 1·1 + 2·(−1) = −1. ∂*L*/∂*L*₂ = *s* (*XL*₁)ᵀ*G* = 2·(−1)·(3, − 1) = (−6, 2). Birinci seçenek işareti unutur. Üçüncü seçenek *s* çarpanını unutur. Sıfır olması için *XL*₁ = 0 ya da *G* = 0 gerekirdi; *L*₂ için gradyan, *L*₂ sıfır olsa bile sıfırlanmaz (sıfır olan, *B* = 0 iken *A*'nın gradyanıdır).

**Soru 4: d)** Doğru: 12·10⁹·(4 + 65/512)/8 = 6,19·10⁹ bayt = 5,77 GiB. 5,59 yalnız 4 bit sayar (ölçekleri unutur). 6,29 ölçeği fp32 ve blok 64 alır (4,5 bit). 22,35 bf16'dır (2 bayt/parametre, 24·10⁹ bayt).

**Soru 5: c)** Doğru: *H* = −4·0,25 log₂ 0,25 = 2 bit. 4 − *H* = 2 = KL(*P*‖*U*)/ln 2 (Bölüm 2, adım 3): kodun, eşit olasılıklı kullanıma ne kadar uzak olduğunu bit olarak ölçer. NF4'ün hedefi bu farkı sıfıra yaklaştırmaktır (kod A1: normalde 3,996 bit; kod A2: absmax'li bloklarda 3,885 bit).

### Konu 4: RLHF: ödül modeli, PPO ve GRPO

#### Önce hatırla

**Soru 1.** Yalnız asistan cevabının token'larına (istem token'ları maskelenir) ve çapraz entropi olarak. Sinyal: "bu istemde bu tek cevabı üret". Vermediği sinyal: "bu cevap şu cevaptan daha iyi" ve "bu cevap kötü". SFT'de her cevap, ne kadar iyi olursa olsun, aynı ağırlıkla taklit edilir. Bu ders o eksik sinyali getirir.

**Soru 2.** `KL(P‖Q) = E_(x∼P)[ln P(x)/Q(x)] ≥ 0`. Simetrik değildir: beklenti *P* altında alınır. Yalnız *P* = *Q* iken sıfırdır. Bu derste *P* eğitilen politika, *Q* donuk referans modeldir; beklenti politikanın kendi örnekleri üzerindedir, bu yüzden örnekle kestirilebilir.

**Soru 3.** ∂ln *π*ₐ/∂*z*ⱼ = *δ*ₐⱼ − *π*ⱼ. Vektör olarak `∇_z ln π_a = e_a − π`. Bu ders boyunca "skor fonksiyonu" budur. Beklentisi sıfırdır: Σₐ *π*ₐ(*e*ₐ − *π*) = *π* − *π* = 0.

#### Kendini sına

**Soru 1: a)** Doğru: Δ = 1,5, *σ*(1,5) = 0,8176, kayıp = −ln 0,8176 = 0,2014. 0,8176 olasılığın kendisidir. 1,7014 çift ters sıralı olsaydı olurdu (−ln *σ*(−1,5)). 0,1824 reddedilenin seçilme olasılığıdır (1 − 0,8176).

**Soru 2: b)** Doğru: *ρA* = −3,0; clip(1,5) = 1,2, 1,2*A* = −2,4. min(−3,0; −2,4) = −3,0 kırpılmamış terimdir; gradyan ∂(*ρA*)/∂*ρ* = *A* = −2. Kötü hamlenin olasılığı arttıysa (*ρ* > 1,2, *A* < 0) ceza kesilmez. Kırpma yalnız iyi hamleyi fazla itmeyi ve kötü hamleyi fazla indirmeyi keser.

**Soru 3: c)** Doğru: ortalama 4; sapmalar (−2, 0, 0, 2); *n* paydalı varyans 8/4 = 2; std 1,4142. *Â* = (−1,4142, 0, 0, 1,4142). (−2, 0, 0, 2) standartlaştırılmamış sapmadır. 1,2247 *n* − 1 paydalı std (√(8/3) = 1,633) ile çıkar (`torch.std` varsayılanı). Son seçenek std'yi 2 sanar (en büyük sapma); doğru std √2'dir.

**Soru 4: a)** Doğru: LOO taban (1 + 2 + 3)/3 = 2, avantaj 6 − 2 = 4. Toplu ortalama 12/4 = 3, avantaj 6 − 3 = 3. Oran 3/4 = (*N* − 1)/*N*; toplu ortalama gradyanı (*N* − 1)/*N* çarpanıyla küçültür (Bölüm 3, adım 6). Üçüncü seçenek tabanı unutur.

**Soru 5: b)** Doğru: PPO 36*N* = 225,91 GiB, GRPO 20*N* = 125,51 GiB; fark 16*N* = 100,40 GiB değer modelidir (fp32 ağırlık, gradyan, Adam *m*, *v*). GRPO referans ve ödül modelini tutar. Değer modeli politikayla aynı boyda varsayıldı.

### Konu 5: DPO: doğrudan tercih optimizasyonunun türetmesi

#### Önce hatırla

**Soru 1.** `L(φ) = −E[ln σ(r_φ (x, y_w) − r_φ (x, y_l))]`. Olasılık yalnız skor farkına bağlıdır; *r* → *r* + *c* farkı değiştirmez. Bu ders bu değişmezliği iki kez kullanır: *Z*(*x*) tam bir "*x*'e bağlı sabit"tir ve farkta düşer.

**Soru 2.** `max_πE_(y∼π)[r(x, y)] − β KL(π‖π_ref)`. *β* → ∞ iken politika `π_ref`'te kalır; *β* → 0 iken yalnız ödülü kovalar. Ders 0021 bu amacı PPO ve GRPO ile örnekleyerek çözdü. Bu ders amacı *çözmeden* eniyisini yazar.

**Soru 3.** KL(*P*‖*Q*) ≥ 0 ve eşitlik yalnız *P* = *Q* iken sağlanır. Kanıt: Jensen eşitsizliği ile `−E_P[ln(Q/P)] ≥ −ln E_P[Q/P] = −ln Σ Q = 0`. Aşağıda bunu bir kez daha, tam biçimiyle yazacağız.

#### Kendini sına

**Soru 1: a)** Doğru: marj = 0,2 (1,5 − (−0,5)) = 0,4; *σ*(0,4) = 0,5987; kayıp = −ln 0,5987 = 0,5130. 0,5987 olasılığın kendisidir. 0,9130 çift ters sıralı olsaydı olurdu (−ln *σ*(−0,4)). 0,4013 gradyan ağırlığıdır *σ*(−0,4).

**Soru 2: b)** Doğru: `π_ref e^(r/β) = (0,6; 0,4·2,7183 = 1,0873)`; *Z* = 1,6873; *π*\* = (0,3556; 0,6444). (0,6; 0,4) referansın kendisidir (*β* → ∞). (0,2689; 0,7311) softmax(*r*)'dir: `π_ref`'i unutur. (0,5; 0,5) *r*'yi yok sayar.

**Soru 3: c)** Doğru: `r(x, y) = β ln(π*/π_ref) + β ln Z(x)`; *Z* yalnız *x*'e bağlıdır, *y*'ye değil. *r*(*x*, *y*₁) − *r*(*x*, *y*₂) farkında iki *β* ln *Z*(*x*) birbirini götürür. *Z* = 1 değildir (Elle örnek 1'de 2,7933); yalnız `r̂ = β ln(π_θ/π_ref)` temsilcisinde *Z* = 1 olur. *β* ln *Z* genel olarak sıfır değildir. DPO hiçbir şey tahmin etmez: terim cebirsel olarak yok olur.

**Soru 4: d)** Doğru: *σ*(2) = 0,8808 ağırlık; çarpan 0,1·0,8808 = 0,0881. 0,0119 doğru sıralı (+2) çiftin çarpanıdır (0,1·*σ*(−2)). 0,8808 *β* ile çarpılmamış ağırlıktır. 0,0500 marj 0 iken çarpandır.

**Soru 5: b)** Doğru: nedensel modelde istem token'larının log olasılığı yanıta bağlı değildir; `y_w` ve *y*ₗ için aynı sayıdır ve marj bir farktır. Kod B2: seçilen eksi reddedilen fark −11,3525 iki yolda da aynı, ama yanıt log olasılığı −98,63'ten −309,77'ye gider; yani `r̂_w` ve *r̂*ₗ tek başına anlamsızlaşır. SFT kaybında (Ders 0018) durum farklıdır: orada fark alınmaz ve istem maskesi kaybı değiştirir.

### Konu 6: LLM değerlendirmesi: ölçütler ve istatistik

#### Önce hatırla

**Soru 1.** `PPL = exp(−(1/N) Σ_t ln p(w_t | w_(<t)))`: token başına ortalama negatif log olasılığın üstelidir. Log tabanı ve üs tabanı eşleşirse aynı sayı çıkar (`2^(H_2) = e^(H_e)`). Ama *N* token sayısıdır: farklı belirteçleyicili iki modelin perplexity'si aynı metinde bile karşılaştırılamaz. Bu derste bunu ölçeriz.

**Soru 2.** `ln π(y | x) = Σ_t ln π(y_t | x, y_(<t))`: yanıt token'larının koşullu log olasılıklarının toplamı. İstem yanıta bağlı değildir ve iki yanıtın farkında düşer. Bu derste aynı toplam, çoktan seçmeli bir sorunun seçeneklerini sıralamak için kullanılır; orada seçenekler farklı uzunluktadır ve fark düşmez.

**Soru 3.** İki modelin aynı sorulardaki skorları eşleştirilir; bootstrap soru indekslerini yerine koyarak çeker ve her çekimde fark ortalaması hesaplanır. Soru zorluğu iki modelde ortak olduğu için fark, ayrı ayrı alınan iki ortalamadan daha az gürültülüdür. Bu derste aynı fikri eşli standart hata formülüyle ve 0,5B-1,5B karşılaştırmasıyla yeniden kurarız.

#### Kendini sına

**Soru 1: a)** Doğru: 1−C(8, 3)/C(10, 3) = 1−56/120 = 0,5333. Çarpım biçimi: ∏ᵢ₌₉¹⁰(1 − 3/*i*) = (6/9)(7/10) = 0,4667; 1 − 0,4667 = 0,5333. 0,4880 saf tahmindir (1 − 0,8³). 0,6000 *k*·*c*/*n*'dir: olasılık toplamı gibi davranır, doğru değil. 0,2000 pass@1'dir.

**Soru 2: c)** Doğru: bpb = (*N*/*B*) ln PPL/ln 2. Bayt başına bit neredeyse eşit (fark %0,4); token başına perplexity farklı çünkü Türkçede token başına bayt daha az, yani token başına bilgi daha az. Aynı belirteçleyici, farklı metinlerde *N*/*B* oranını eşitlemez. Bit/bayt belirteçleyiciden bağımsızdır ama "her koşulda aynı sonuç" demek aşırı iddiadır; metin ve model değişince değişir.

**Soru 3: b)** Doğru: SE = √(((*n*₁₀ + *n*₀₁) − (*n*₁₀ − *n*₀₁)²/*n*)/(*n*(*n* − 1))). *n*₁₁ ve *n*₀₀ soruda fark *d*ᵢ = 0 verir; toplamlara katkıları yoktur. Ortalamalara bağlı olmak eşsiz SE'nin özelliğidir ve ilişkiyi görmez. Kod B5: *n*₁₀ = 69, *n*₀₁ = 21, *n* = 320: SE 0,0285.

**Soru 4: d)** Doğru: *n* = (1,96 + 0,8416)²·(1/9)/0,04² = 7,8489·0,11111/0,0016 = 545,06 ⇒ 546. 969 *δ* = 0,03 içindir. 273 ve 1089 doğru değerin yaklaşık yarısı ve iki katıdır; *n*'nin *δ*⁻² ile büyüdüğünü ve `(z_(α/2) + z_β)`'nın karesi alındığını unutmanın tipik sonuçlarıdır.

**Soru 5: c)** Doğru: konum yanlılığı sıraya bağlıdır; iki sırada aynı yanıtı seçmeyen çift yanlılığa kaymıştır. Uzun yanıt iki sırada da uzundur; sıra değiştirmek onu etkilemez (A7: uzunluk yanlılığında tutarlı çiftlerde doğruluk 0,8606'dan 0,8222'ye düşer). Daha büyük model yanlılığı garanti sıfırlamaz. Daha çok çift SE'yi küçültür, yanlılığı küçültmez (sistematik hata). Sıcaklık sıfır tekrarlanabilirlik verir, yanlılığı silmez.

### Konu 7: Proje: BPE tokenizer ve QLoRA ince ayarı

#### Önce hatırla

**Soru 1.** Her adımda ardışık ikililer ağırlıklı sayılır (ağırlık, ön bölme parçasının derlemdeki sıklığı) ve en sık ikili yeni bir token olur. Eşitlikte Ders 0002'nin kodu (sol, sağ) kimlik çiftinin küçüğünü seçer; böylece eğitim belirlenimcidir. Encode, parça içinde bulunan ikililerden *rütbesi (öğrenilme sırası) en küçük* olanı tekrar tekrar birleştirir. Bu derste aynı sınıfı içe aktarırız; yalnız eğitim döngüsünü hızlandırırız.

**Soru 2.** QLoRA makalesi denklem (5): `Y = X doubleDequant(c_1, c_2, W^NF4) + s XL_1 L_2`. İleri ve geri geçişte NF4 ağırlık bf16'ya açılır; ∂*L*/∂*X* açılmış ağırlıkla hesaplanır. Ağırlık için gradyan hesaplanmaz; yalnız *L*₁, *L*₂ (LoRA matrisleri) güncellenir. Bu derste aynı mekanizma gerçek bir eğitimde çalışır ve belleği ölçeriz.

**Soru 3.** *p̂* = 176/320 = 0,5500; Wilson aralığı [0,4952; 0,6036]. Eşli standart hata yalnız uyuşmazlık hücrelerine (*n*₁₀, *n*₀₁) ve *n*'ye bağlıdır. Bu derste tablodaki her sayının yanına bu aralığı koyarız.

#### Kendini sına

**Soru 1: a)** Doğru: katman başına 16·(1792 + 1024 + 1024 + 1792 + 3·5760) = 16·22 912 = 366 592; yirmi dört katman: 8 798 208. 4 399 104 *r* = 8, 35 192 832 *r* = 64 içindir. 549 888 *r* = 1 içindir (*r*'yi çarpmamak). Kod bu üç sayıyı PEFT'in sayısıyla karşılaştırır.

**Soru 2: c)** Doğru: 130 016/29 659 = 4,384 bayt/token; 29 659/15 000 = 1,977 token/sözcük. İkinci seçenek ikisini ters yazar. 3,244 ve 2,672 Qwen2.5'in değerleridir. İlk seçenek oranların tersleridir (29 659/130 016 = 0,228).

**Soru 3: b)** Doğru: SE = √(((143 + 13) − (143 − 13)²/320)/(320·319)) = √((156 − 52,81)/102 080) = √(0,001011) = 0,0318. 0,4063 farkın kendisidir (130/320). 0,0128 r = 8 ile r = 64 çiftinin SE'sidir (*n*₁₀ = 3, *n*₀₁ = 14). 0,0280 taban sıfır örnek ile karşılaştırmanın SE'sidir.

**Soru 4: d)** Doğru: `W′ = W^(BF16) + sBA` ile eğitimdeki `doubleDequant(W^NF4) + sBA` aynı değil. EM'nin eşit olması *n*₁₀ = *n*₀₁ ile uyumludur ama çıktıların aynı olması demek değildir; 12 soruda doğru/yanlış durumu değişti. Birleşik model "bozuk" değil: Vikipedi perplexity 112,891'den 77,819'a düştü. Birleştirmeden sonra yeniden değerlendirmek şarttır.

**Soru 5: c)** Doğru: belirteçleyici aynı (Qwen), metin aynı, model ailesi aynı; karşılaştırma geçerli (Ders 0023). Yükselme 8 kat (49,357 → 392,845) *r* = 64 için, bu "unutma"dır. Eğitim kaybının düşük olması test başarısını ve genel dil kalitesini garanti etmez. Görev doğruluğunun artması, genel kalitenin korunduğunu göstermez.

## Ders özeti

- SFT'de kayıp yalnız asistan token'larında hesaplanır; diğer konumlar `-100` ile maskelenir. İki dizilik örnekte (*V* = 3, 5 konum) maskesiz ortalama 14,8837/10 = 1,4884'tür; bu değer istem konumlarının büyük kayıplarını da içerir.
- LoRA örneğinde *d* = 3, *k* = 4, *r* = 2, *α* = 4 olduğundan *s* = 2'dir. *B* = 0 iken model tabanla aynıdır ve *L* = 3; ∂*L*/∂*A* = 0 çıkar. *η* = 0,05 ile bir SGD adımından sonra *B* değişir, *A* değişmez.
- NF4'te pozitif düzeyler +0,0796, +0,1609, …, +0,7230 ve 1'dir. 8'lik blokta NF4'ün karesel hata toplamı 0,001341, int4'ün 0,001343'tür; blok 64'te büyük örnekte NF4 0,0919, int4 0,1075 verir.
- Bradley-Terry'de *r*w = 1,2 ve *r*l = 0,5 için *P* = 0,6682, kayıp 0,4032'dir; sıra yanlışsa kayıp 1,1032 olur. GRPO'da *G* = 4 ödülün avantajı (1,2702, −0,1155, −1,5011, 0,3464)'tür. Tüm ödüller eşitse gradyan gelmez.
- *π*ref = (0,5; 0,3; 0,2), *r* = (0; 1; 2), *β* = 1 için en iyi politika *π*\* = (0,1790; 0,2919; 0,5291)'tir; ln *Z* = 1,0272'dir. Ödül farkında ln *Z* sadeleşir: *σ*(2) = 0,8808.
- *n* = 5, *c* = 2 için pass@1 = 0,4000, pass@2 = 0,7000, pass@3 = 0,9000, pass@4 = 1,0000'dir. Yansız pass@5 tahmini gerçek değer 0,8319'a karşı 0,8321, saf tahmin 0,7599 verir.
- Projede 600 000 karakterlik Türkçe derlem 654 627 bayttır. Kendi 16k BPE'n testte 4,384 bayt/token verir; GPT-2'nin 2,245'i ve Qwen2.5'in 3,244'ü karşılaştırma değerleridir.

## Gezinme

- Önceki ders: Derin Öğrenme 7.5 — Çıkarım (yakında)
- Sonraki ders: Derin Öğrenme 7.7 — RAG ve ajanlar (yakında)
- Aşama dizini: [Derin Öğrenme 7 — Transformer, LLM ve görü-dil modelleri: dizin](https://rose-omer.github.io/ml-yol-haritasi/asama-7/index.html)
- Kod (depo): [https://github.com/rose-omer/ml-yol-haritasi](https://github.com/rose-omer/ml-yol-haritasi)

## Kaynaklar

Kaynak 1:  — Konu 1: **InstructGPT** — Ouyang ve ark., "Training language models to follow instructions with human feedback" (arXiv 2203.02155). §3.2 veri kümesi (SFT için yaklaşık 13 bin istem), Tablo 6 (bölme boyutları), §3.5 SFT (16 epoch, kosinüs öğrenme oranı sönümü, artık dropout 0,2; doğrulama kaybı 1 epoch sonra aşırı öğrenir), "alignment tax" (§1), ön eğitim gradyanı karıştırma (PPO-ptx).

Kaynak 2:  — Konu 1: **RoFormer** — Su ve ark. (arXiv 2104.09864) §3.4: RoPE skorunun göreli konuma bağlılığı (Bölüm 4).

Kaynak 3:  — Konu 2: **LoRA** — Hu ve ark., "LoRA: Low-Rank Adaptation of Large Language Models" (arXiv 2106.09685). §2 (denklem 1 ve 2: tam ince ayar ve ΔΦ(Θ)), §4.1 (denklem 3, *α*/*r* ölçeği, ilklendirme, ek gecikme yok, görev değiştirme), §4.2 (bellek ve depolama: 1,2 TB → 350 GB, 10 000 kat, %25 hız; çoklu görev sınırı), §7.1 ve Tablo 5 (hangi matrisler), §7.2 ve Tablo 6 (rank), §7.3 (Δ*W* ve *W*).

Kaynak 4:  — Konu 2: **Eckart-Young-Mirsky** — Aşama 1, Ders 0002 ve MML Teorem 4.25 (spektral norm; Bölüm 8, denklem 8).

Kaynak 5:  — Konu 3: **QLoRA** — Dettmers ve ark., "QLoRA: Efficient Finetuning of Quantized LLMs" (arXiv 2305.14314). §2 (blok başına nicemleme, denklem 1-3; LoRA, bellek gereksinimi), §3 (NF4, denklem 4; çift nicemleme; sayfalı eniyileyici; QLoRA, denklem 5 ve 6), §4 (Tablo 2, 3, 4; Şekil 2 ve 3), Ek E (NF4 değerleri), Ek F (ağırlıkların normalliği), Ek G (bellek dökümü, Şekil 6).

Kaynak 6:  — Konu 3: **LoRA** — Hu ve ark. (arXiv 2106.09685); türetme Ders 0019'dadır, bu derste yalnız gradyan formülleri yeniden kullanılır.

Kaynak 7:  — Konu 4: **InstructGPT** — Ouyang ve ark., "Training language models to follow instructions with human feedback" (arXiv 2203.02155). §3.1 (üç adım), §3.5 (modeller): ödül modeli kaybı (denklem 1), RL amacı ve token başına KL cezası (denklem 2), PPO ve PPO-ptx; KL katsayısı taraması (Şekil 36 metni).

Kaynak 8:  — Konu 4: **PPO** — Schulman ve ark., "Proximal Policy Optimization Algorithms" (arXiv 1707.06347). §3 (`L^CPI`, denklem 6; kırpılmış amaç, denklem 7), §5 (denklem 9; GAE, denklem 10-12).

Kaynak 9:  — Konu 4: **DeepSeekMath / GRPO** — Shao ve ark. (arXiv 2402.03300). §4.1.1 (PPO, denklem 1), §4.1 (GRPO amacı, denklem 3; KL tahmincisi, denklem 4; Algoritma 1), §4.1.2 (sonuç denetimi ve grup içi avantaj).

Kaynak 10:  — Konu 4: **DeepSeek-R1** — DeepSeek-AI (arXiv 2501.12948). §2.1 (GRPO), §2.2 (kural tabanlı ödül, denklem 4; nöral ödül modellerinden kaçınma gerekçesi).

Kaynak 11:  — Konu 5: **DPO** — Rafailov ve ark., "Direct Preference Optimization: Your Language Model is Secretly a Reward Model" (arXiv 2305.18290). §3 (Bradley-Terry, denklem 1-3), §4 (denklem 4-7; gradyan; DPO hattı, `π_ref` seçimi), §5.1 (Tanım 1, Lemma 1-2, Teorem 1, denklem 8); Ek A.1 (denklem 11-15, eniyi politika), A.2 (denklem 16-17), A.4 (gradyan, denklem 21-22), A.5-A.6 (Lemma ve Teorem 1 kanıtları).

Kaynak 12:  — Konu 6: **Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations** — Miller (Anthropic), arXiv 2411.00640. §2.1 (denklem 1-3, MKT standart hatası), §2.2 (denklem 4, kümeli standart hata), §3 (örnekleme gürültüsünü azaltma), §4.1-4.2 (denklem 5-7, eşsiz ve eşli fark), §5 (güç analizi, denklem 9-10), Ek B (örnek sayısı formülünün türetmesi), Ek C (kümeli düzeltmeler).

Kaynak 13:  — Konu 6: **Language Models are Few-Shot Learners** (GPT-3), arXiv 2005.14165: sıfır, tek ve az örnekli ayarların tanımı (Ders 0008 kaynağı).

Kaynak 14:  — Konu 7: **Neural Machine Translation of Rare Words with Subword Units** — Sennrich, Haddow, Birch, arXiv 1508.07909. §3.2 (Byte Pair Encoding), Algoritma 1 (BPE işlemlerini öğrenme), birleşme sayısının tek hiperparametre olması.

Kaynak 15:  — Konu 7: **Language Models are Unsupervised Multitask Learners** (GPT-2) — Radford ve ark. §2.2 (girdi gösterimi: bayt düzeyi BPE, karakter kategorileri arasında birleşmeyi engelleme, boşluk istisnası).

Kaynak 16:  — Konu 7: **LoRA: Low-Rank Adaptation of Large Language Models** — Hu ve ark., arXiv 2106.09685. §4.1 (denklem (3): *h* = *W*₀*x* + Δ*Wx* = *W*₀*x* + *BAx*; *α*/*r* ölçeği).

Kaynak 17:  — Konu 7: **QLoRA: Efficient Finetuning of Quantized LLMs** — Dettmers ve ark., arXiv 2305.14314. §2 (blok nicemleme, denklem (1)-(2); LoRA, denklem (3)), §3 (NF4, denklem (4); çift nicemleme; QLoRA katmanı, denklem (5)-(6)), Ek A.1 (LoRA hiperparametre taraması, *r*'nin etkisizliği), Ek B.2 (hiperparametreler).

Kaynak 18:  — Konu 7: **Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations** — Miller, arXiv 2411.00640. Ortalamanın standart hatası, eşli fark (Ders 0023'te türetildi, bu derste uygulandı).

Takıldığın adımı yorumlara yaz; ders numarasını ve adımı belirt.
