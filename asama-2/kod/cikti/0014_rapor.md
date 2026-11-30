# Ders 0014 — Kalibrasyon projesi raporu

Veri: `make_classification(n_samples=30000, n_features=20, n_informative=6, n_redundant=4, weights=[0.7], flip_y=0.05, class_sep=0.8, random_state=0)`. Bölme: eğitim 10000, kalibrasyon 10000, test 10000 (tabakalı).

## Çıktı 1: test ölçüleri (model × yöntem)

| model | yöntem | ECE (eşit genişlik) | ECE (eşit kütle) | Brier | log-kayıp | AUC |
|---|---|---|---|---|---|---|
| LR | önce | 0.0198 | 0.0201 | 0.1446 | 0.4510 | 0.8380 |
| LR | sıcaklık | 0.0204 | 0.0214 | 0.1446 | 0.4511 | 0.8380 |
| LR | Platt | 0.0207 | 0.0211 | 0.1446 | 0.4511 | 0.8380 |
| LR | isotonic | 0.0100 | 0.0109 | 0.1440 | 0.4520 | 0.8373 |
| RF | önce | 0.0616 | 0.0643 | 0.0977 | 0.3314 | 0.9222 |
| RF | sıcaklık | 0.0278 | 0.0285 | 0.0932 | 0.3179 | 0.9222 |
| RF | Platt | 0.0258 | 0.0285 | 0.0929 | 0.3170 | 0.9222 |
| RF | isotonic | 0.0103 | 0.0104 | 0.0922 | 0.3132 | 0.9217 |
| GB | önce | 0.0258 | 0.0232 | 0.0921 | 0.3210 | 0.9237 |
| GB | sıcaklık | 0.0150 | 0.0183 | 0.0917 | 0.3106 | 0.9237 |
| GB | Platt | 0.0154 | 0.0177 | 0.0917 | 0.3105 | 0.9237 |
| GB | isotonic | 0.0129 | 0.0121 | 0.0920 | 0.3201 | 0.9229 |

Parametreler: LR: T = 1.0186, a = 0.9753, b = -0.0183; RF: T = 0.7313, a = 1.4071, b = 0.1516; GB: T = 1.2950, a = 0.7819, b = 0.0762

## Çıktı 2: reliability diyagramları

![](0014_guvenilirlik.png)

## Çıktı 3: AUC değişimi

| model | AUC önce | Δ sıcaklık | Δ Platt | Δ isotonic | benzersiz (önce → iso) | iyi→bağ | kötü→bağ |
|---|---|---|---|---|---|---|---|
| LR | 0.838015 | +0.0e+00 | +0.0e+00 | -0.000719 | 10000 → 83 | 309322 | 278559 |
| RF | 0.922163 | +0.0e+00 | +0.0e+00 | -0.000441 | 201 → 39 | 182034 | 163157 |
| GB | 0.923716 | +0.0e+00 | +0.0e+00 | -0.000782 | 10000 → 87 | 181038 | 147583 |

## Çıktı 4: kalibrasyon kümesi boyutu

![](0014_kalibrasyon_boyutu.png)

| model | yöntem | 50 | 100 | 200 | 500 | 1000 | 2000 | 5000 | 10000 |
|---|---|---|---|---|---|---|---|---|---|
| LR | sıcaklık | 0.0426 | 0.0361 | 0.0272 | 0.0240 | 0.0243 | 0.0219 | 0.0210 | 0.0204 |
| LR | Platt | 0.0723 | 0.0499 | 0.0359 | 0.0294 | 0.0252 | 0.0227 | 0.0211 | 0.0207 |
| LR | isotonic | 0.0917 | 0.0659 | 0.0430 | 0.0304 | 0.0239 | 0.0173 | 0.0129 | 0.0100 |
| RF | sıcaklık | 0.0446 | 0.0373 | 0.0265 | 0.0285 | 0.0276 | 0.0274 | 0.0282 | 0.0278 |
| RF | Platt | 0.0702 | 0.0484 | 0.0362 | 0.0301 | 0.0275 | 0.0262 | 0.0268 | 0.0258 |
| RF | isotonic | 0.0622 | 0.0498 | 0.0401 | 0.0274 | 0.0204 | 0.0162 | 0.0117 | 0.0103 |
| GB | sıcaklık | 0.0446 | 0.0276 | 0.0198 | 0.0170 | 0.0180 | 0.0162 | 0.0155 | 0.0150 |
| GB | Platt | 0.0495 | 0.0470 | 0.0265 | 0.0218 | 0.0204 | 0.0176 | 0.0170 | 0.0154 |
| GB | isotonic | 0.0715 | 0.0527 | 0.0378 | 0.0270 | 0.0197 | 0.0178 | 0.0151 | 0.0129 |

## Çıktı 5: ECE bootstrap %95 aralığı (B = 1000)

![](0014_bootstrap.png)

| model | yöntem | ECE | %95 alt | %95 üst | bootstrap ortalaması | gürültü tabanı (benzetim) |
|---|---|---|---|---|---|---|
| LR | önce | 0.0198 | 0.0161 | 0.0282 | 0.0220 | 0.0111 |
| LR | sıcaklık | 0.0204 | 0.0171 | 0.0290 | 0.0229 | 0.0113 |
| LR | Platt | 0.0207 | 0.0168 | 0.0289 | 0.0228 | 0.0111 |
| LR | isotonic | 0.0100 | 0.0100 | 0.0206 | 0.0149 | 0.0108 |
| RF | önce | 0.0616 | 0.0567 | 0.0676 | 0.0621 | 0.0108 |
| RF | sıcaklık | 0.0278 | 0.0237 | 0.0345 | 0.0289 | 0.0096 |
| RF | Platt | 0.0258 | 0.0216 | 0.0327 | 0.0269 | 0.0095 |
| RF | isotonic | 0.0103 | 0.0092 | 0.0184 | 0.0136 | 0.0089 |
| GB | önce | 0.0258 | 0.0228 | 0.0338 | 0.0280 | 0.0082 |
| GB | sıcaklık | 0.0150 | 0.0133 | 0.0228 | 0.0179 | 0.0094 |
| GB | Platt | 0.0154 | 0.0140 | 0.0237 | 0.0187 | 0.0094 |
| GB | isotonic | 0.0129 | 0.0105 | 0.0200 | 0.0150 | 0.0083 |

Eşli bootstrap (aynı yeniden örnekler) ECE farkı:

| model | fark | değer | bootstrap ort. | yüzdelik %95 | temel %95 |
|---|---|---|---|---|---|
| LR | ECE(önce) − ECE(sıcaklık) | -0.0006 | -0.0009 | [-0.0027; +0.0013] | [-0.0025; +0.0015] |
| LR | ECE(sıcaklık) − ECE(isotonic) | +0.0104 | +0.0080 | [-0.0005; +0.0159] | [+0.0049; +0.0213] |
| RF | ECE(önce) − ECE(sıcaklık) | +0.0338 | +0.0331 | [+0.0282; +0.0383] | [+0.0292; +0.0393] |
| RF | ECE(sıcaklık) − ECE(isotonic) | +0.0175 | +0.0154 | [+0.0097; +0.0201] | [+0.0149; +0.0254] |
| GB | ECE(önce) − ECE(sıcaklık) | +0.0108 | +0.0102 | [+0.0028; +0.0169] | [+0.0046; +0.0187] |
| GB | ECE(sıcaklık) − ECE(isotonic) | +0.0021 | +0.0028 | [-0.0037; +0.0094] | [-0.0052; +0.0078] |

## Yazı taslağı

**Başlık:** Modelin %90 dediği gerçekten %90 mı? Üç sınıflandırıcıda kalibrasyon ölçümü

1. Sorun: AUC sıralamayı ölçer, olasılığın doğruluğunu ölçmez. Kalibrasyondan önce test ECE: LR 0.0198, RF 0.0616, GB 0.0258.
2. Üç düzeltme, ayrı kalibrasyon kümesinde: sıcaklık (1 parametre), Platt (2), isotonic (adım fonksiyonu). En düşük test ECE: LR isotonic, RF isotonic, GB isotonic. Farkın anlamlı olup olmadığını eşli bootstrap tablosu söyler.
3. Sıcaklık ve Platt monoton olduğu için AUC hiç değişmez; isotonic bağ üretir, AUC çok az oynar.
4. 200 ve daha az kalibrasyon örneğinde isotonic her modelde sıcaklıktan kötüdür (aşırı öğrenme); binlerce örnekte öne geçer.
5. ECE'nin de hata payı var: bootstrap aralığı ve mükemmel kalibrasyonun gürültü tabanı olmadan iki ECE'yi karşılaştırma. Bootstrap ECE'yi yukarı kaydırır ve kayma yönteme göre değişir; eşli farkta yüzdelik aralıkla temel aralığı birlikte ver. İkisi ayrışıyorsa sonucu sınırda say.

Şekiller: reliability diyagramı (çıktı 2), boyut eğrisi (çıktı 4), bootstrap aralıkları (çıktı 5).
